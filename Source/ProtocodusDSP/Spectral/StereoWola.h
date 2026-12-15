#pragma once

// Ring-buffered stereo weighted overlap-add (WOLA) STFT framing engine built
// over `RealPairFft<MaxFftSize>`.
//
// Features:
//   - Power-of-two FFT sizes in [64, MaxFftSize] with 2x, 4x, or 8x overlap
//     using exact COLA periodic sqrt-Hann analysis/synthesis windows:
//       w[n] = sqrt(2 / overlap) * sin(pi * n / N),
//     which satisfies sum_{m=0..overlap-1} w[n + m * hop]^2 == 1.0 identically.
//   - Unity fast path: when the hop callback leaves `frame.isUnity = true`,
//     skips `InversePair` and overlap-adds `in * w^2` directly.
//   - Silent fast path: tracks consecutive silent samples (`silenceRun_`) and
//     optionally skips FFTs once both input and OLA tail have drained.
//   - Sub-frame transient pre-echo guard: computes 32 sub-window high-pass
//     (first-difference) energies during window packing, exposes
//     `lookaheadOnset` in [0, 1], and optionally blends wet synthesis back to
//     dry windowed input before a sharp sub-frame onset hit (`iHit`), cosine-
//     ramping wet back in after the hit to suppress linear-phase pre-echo.
//   - O(1) audio-thread-safe `Reset()`: tracks input fill and output validity
//     horizons without scanning or zeroing the circular sample buffers.
//
// Zero heap allocations (heap-allocate large `MaxFftSize` instances), zero
// banned headers, `alignof <= 8`.
// Unifies Unrest's SpectralEngine.{h,cpp} and Reform's MorphEngine.{h,cpp}.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"
#include "ProtocodusDSP/Spectral/Fft.h"

#include <array>
#include <cstddef>

namespace protocodus::dsp::spectral {

template <std::size_t MaxFftSize = 8192>
class StereoWola
{
    static_assert(MaxFftSize >= 64 && (MaxFftSize & (MaxFftSize - 1)) == 0,
                  "StereoWola MaxFftSize must be a power of two >= 64");

public:
    static constexpr std::size_t kMaxFftSize = MaxFftSize;
    static constexpr std::size_t kMaxBins = MaxFftSize / 2 + 1;
    static constexpr std::size_t kSubBlocks = 32;
    static constexpr double kSilenceThreshold = 1.0e-10; // [estimate] Unrest silent fast-path floor

    // Per-hop frame passed to the caller's spectral processor callback.
    struct HopFrame
    {
        double* x0Re = nullptr;
        double* x0Im = nullptr;
        double* x1Re = nullptr;
        double* x1Im = nullptr;
        std::size_t fftSize = 0;
        std::size_t halfBins = 0;
        std::size_t hopSize = 0;
        const double* sub32 = nullptr; // 32 sub-window high-pass energies
        double earlyLead = 0.0;        // leading high-pass energy in first max(8, N/256) samples
        double lookaheadOnset = 0.0;   // [0, 1] sub-frame transient onset strength
        bool isSilent = false;         // true when input has been silent >= fftSize samples
        bool isUnity = false;          // callback sets true to skip IFFT and take unity w^2 path
        bool enablePreEchoGuard = false; // callback sets true to apply sub-frame dry pre-echo guard
        double heldPreKeep = 0.0;      // [0, 1] fraction of wet synthesis preserved before onset hit
    };

    // Configure active FFT size (power of two in [64, MaxFftSize]) and overlap
    // factor (2, 4, or 8; default 8). Setup-time only.
    void Prepare(std::size_t fftSize = 2048, std::size_t overlapFactor = 8) noexcept
    {
        std::size_t n = math::Clamp<std::size_t>(fftSize, 64, MaxFftSize);
        if ((n & (n - 1)) != 0)
            n = 2048 <= MaxFftSize ? 2048 : MaxFftSize;

        std::size_t ov = 8;
        if (overlapFactor <= 2)
            ov = 2;
        else if (overlapFactor <= 4)
            ov = 4;

        fftSize_ = n;
        overlap_ = ov;
        hopSize_ = n / ov;
        halfBins_ = (n >> 1) + 1;
        mask_ = n - 1;

        fft_.Prepare(n);

        // Exact COLA periodic sqrt-Hann window:
        //   w[k] = sqrt(2 / overlap) * sin(pi * k / N)
        // satisfies sum_{m=0..overlap-1} w[k + m * hop]^2 == 1.0 identically.
        const double amp = math::Sqrt(2.0 / static_cast<double>(ov));
        BuildSqrtHannWindow(win_.data(), n, amp, true);

        Reset();
    }

    // O(1) audio-thread-safe reset: invalidates circular input and output rings
    // via horizon counters without zeroing sample buffers.
    void Reset() noexcept
    {
        inWr_ = 0;
        outRd_ = 0;
        hopCounter_ = 0;
        inFilled_ = 0;
        outValid_ = 0;
        silenceRun_ = fftSize_ * 2;
        silentOutputHops_ = overlap_;
    }

    // Optional setup-time zero-fill of all internal sample rings.
    void Clear() noexcept
    {
        Reset();
        if (fftSize_ > 0)
        {
            const std::size_t bytes = fftSize_ * sizeof(double);
            math::MemSet(inRing0_.data(), 0, bytes);
            math::MemSet(inRing1_.data(), 0, bytes);
            math::MemSet(outRing0_.data(), 0, bytes);
            math::MemSet(outRing1_.data(), 0, bytes);
        }
    }

    // When enabled, completely silent hops (input silent >= 2*N and OLA output
    // drained) bypass both analysis and synthesis FFTs without invoking `onHop`.
    void SetSkipSilentHops(bool skip) noexcept { skipSilentHops_ = skip; }
    bool SkipSilentHops() const noexcept { return skipSilentHops_; }

    // Process a stereo block of `Double2` frames with a caller-supplied hop
    // callback `onHop(HopFrame&)`. Output lags input by exactly `LatencySamples()`.
    template <typename HopFn>
    void ProcessBlock(const math::Double2* in, math::Double2* out, std::size_t count,
                      HopFn&& onHop) noexcept
    {
        if (count == 0 || out == nullptr)
            return;
        if (fftSize_ == 0 || in == nullptr)
        {
            for (std::size_t i = 0; i < count; ++i)
                out[i] = math::Double2::Splat(0.0);
            return;
        }

        const std::size_t n = fftSize_;
        const std::size_t silMax = n * 4;
        std::size_t pos = 0;

        while (pos < count)
        {
            const std::size_t rem = count - pos;
            const std::size_t hopLeft = hopSize_ - hopCounter_;
            const std::size_t step = rem < hopLeft ? rem : hopLeft;

            for (std::size_t i = 0; i < step; ++i)
            {
                const math::Double2 raw = in[pos + i];
                const double s0 = math::IsFinite(raw[0]) ? raw[0] : 0.0;
                const double s1 = math::IsFinite(raw[1]) ? raw[1] : 0.0;

                double o0 = 0.0;
                double o1 = 0.0;
                if (outValid_ > 0)
                {
                    o0 = outRing0_[outRd_];
                    o1 = outRing1_[outRd_];
                    --outValid_;
                }
                outRing0_[outRd_] = 0.0;
                outRing1_[outRd_] = 0.0;
                outRd_ = (outRd_ + 1) & mask_;

                inRing0_[inWr_] = s0;
                inRing1_[inWr_] = s1;
                inWr_ = (inWr_ + 1) & mask_;
                if (inFilled_ < n)
                    ++inFilled_;

                const double mag = math::Abs(s0) + math::Abs(s1);
                if (mag > kSilenceThreshold)
                    silenceRun_ = 0;
                else if (silenceRun_ < silMax)
                    ++silenceRun_;

                out[pos + i] = math::Double2::Of(o0, o1);
            }

            hopCounter_ += step;
            if (hopCounter_ >= hopSize_)
            {
                hopCounter_ = 0;
                RunHop(onHop);
            }
            pos += step;
        }
    }

    template <typename HopFn>
    math::Double2 ProcessSample(math::Double2 in, HopFn&& onHop) noexcept
    {
        math::Double2 out = math::Double2::Splat(0.0);
        ProcessBlock(&in, &out, 1, onHop);
        return out;
    }

    // Zero-FFT unity COLA pass-through (exact latency = FftSize()).
    void ProcessBlockUnity(const math::Double2* in, math::Double2* out, std::size_t count) noexcept
    {
        if (count == 0 || out == nullptr)
            return;
        if (fftSize_ == 0 || in == nullptr)
        {
            for (std::size_t i = 0; i < count; ++i)
                out[i] = math::Double2::Splat(0.0);
            return;
        }

        const std::size_t n = fftSize_;
        const std::size_t silMax = n * 4;
        std::size_t pos = 0;

        while (pos < count)
        {
            const std::size_t rem = count - pos;
            const std::size_t hopLeft = hopSize_ - hopCounter_;
            const std::size_t step = rem < hopLeft ? rem : hopLeft;

            for (std::size_t i = 0; i < step; ++i)
            {
                const math::Double2 raw = in[pos + i];
                const double s0 = math::IsFinite(raw[0]) ? raw[0] : 0.0;
                const double s1 = math::IsFinite(raw[1]) ? raw[1] : 0.0;

                double o0 = 0.0;
                double o1 = 0.0;
                if (outValid_ > 0)
                {
                    o0 = outRing0_[outRd_];
                    o1 = outRing1_[outRd_];
                    --outValid_;
                }
                outRing0_[outRd_] = 0.0;
                outRing1_[outRd_] = 0.0;
                outRd_ = (outRd_ + 1) & mask_;

                inRing0_[inWr_] = s0;
                inRing1_[inWr_] = s1;
                inWr_ = (inWr_ + 1) & mask_;
                if (inFilled_ < n)
                    ++inFilled_;

                const double mag = math::Abs(s0) + math::Abs(s1);
                if (mag > kSilenceThreshold)
                    silenceRun_ = 0;
                else if (silenceRun_ < silMax)
                    ++silenceRun_;

                out[pos + i] = math::Double2::Of(o0, o1);
            }

            hopCounter_ += step;
            if (hopCounter_ >= hopSize_)
            {
                hopCounter_ = 0;
                if (skipSilentHops_ && IsSilent())
                {
                    outValid_ = 0;
                }
                else
                {
                    AccumulateUnity();
                }
            }
            pos += step;
        }
    }

    std::size_t FftSize() const noexcept { return fftSize_; }
    std::size_t HalfBins() const noexcept { return halfBins_; }
    std::size_t HopSize() const noexcept { return hopSize_; }
    std::size_t OverlapFactor() const noexcept { return overlap_; }
    std::size_t LatencySamples() const noexcept { return fftSize_; }
    bool IsSilent() const noexcept
    {
        return silenceRun_ >= fftSize_ * 2 && (outValid_ == 0 || silentOutputHops_ >= overlap_);
    }
    const RealPairFft<MaxFftSize>& Fft() const noexcept { return fft_; }

private:
    double ReadIn0(std::size_t chronoIndex) const noexcept
    {
        const std::size_t zeroPrefix = fftSize_ - inFilled_;
        if (chronoIndex < zeroPrefix)
            return 0.0;
        return inRing0_[(inWr_ + chronoIndex) & mask_];
    }

    double ReadIn1(std::size_t chronoIndex) const noexcept
    {
        const std::size_t zeroPrefix = fftSize_ - inFilled_;
        if (chronoIndex < zeroPrefix)
            return 0.0;
        return inRing1_[(inWr_ + chronoIndex) & mask_];
    }

    // Pack chronological windowed samples into workRe_/workIm_ and compute
    // 32 sub-window high-pass energies plus earlyLead. Rescales only if raw
    // squared differences overflow (keeping normal inputs bit-exact).
    double PackWindowAndSub32(double* sub32, double& energyScaleOut) noexcept
    {
        const std::size_t n = fftSize_;
        const std::size_t subSize = n >> 5;
        const std::size_t earlyLen = math::Max<std::size_t>(2, math::Min<std::size_t>(subSize, math::Max<std::size_t>(8, n >> 8)));
        double earlyLead = 0.0;
        double prev0 = 0.0;
        double prev1 = 0.0;
        double maxSample = 0.0;
        double totalEnergy = 0.0;

        for (std::size_t m = 0; m < kSubBlocks; ++m)
        {
            const std::size_t base = m * subSize;
            double eSum = 0.0;
            for (std::size_t j = 0; j < subSize; ++j)
            {
                const std::size_t i = base + j;
                const double s0 = ReadIn0(i);
                const double s1 = ReadIn1(i);
                const double w = win_[i];
                workRe_[i] = s0 * w;
                workIm_[i] = s1 * w;
                const double am = math::Max(math::Abs(s0), math::Abs(s1));
                if (am > maxSample)
                    maxSample = am;
                if (i > 0)
                {
                    const double d0 = s0 - prev0;
                    const double d1 = s1 - prev1;
                    const double e = d0 * d0 + d1 * d1;
                    eSum += e;
                    if (i < earlyLen)
                        earlyLead += e;
                }
                prev0 = s0;
                prev1 = s1;
            }
            sub32[m] = eSum;
            totalEnergy += eSum;
        }
        energyScaleOut = 1.0;
        if (!math::IsFinite(totalEnergy) || !math::IsFinite(earlyLead))
        {
            const double invScale = (math::IsFinite(maxSample) && maxSample > 0.0) ? (0.5 / maxSample) : 0.0;
            energyScaleOut = invScale;
            earlyLead = 0.0;
            prev0 = 0.0;
            prev1 = 0.0;
            for (std::size_t m = 0; m < kSubBlocks; ++m)
            {
                const std::size_t base = m * subSize;
                double eSum = 0.0;
                for (std::size_t j = 0; j < subSize; ++j)
                {
                    const std::size_t i = base + j;
                    const double s0 = ReadIn0(i);
                    const double s1 = ReadIn1(i);
                    if (i > 0)
                    {
                        const double d0 = s0 * invScale - prev0 * invScale;
                        const double d1 = s1 * invScale - prev1 * invScale;
                        const double e = d0 * d0 + d1 * d1;
                        eSum += e;
                        if (i < earlyLen)
                            earlyLead += e;
                    }
                    prev0 = s0;
                    prev1 = s1;
                }
                sub32[m] = eSum;
            }
        }
        return earlyLead;
    }

    void AccumulateUnity() noexcept
    {
        const std::size_t n = fftSize_;
        const std::size_t oldValid = outValid_;
        double maxAbs = 0.0;
        for (std::size_t i = 0; i < n; ++i)
        {
            const double w2 = win_[i] * win_[i];
            const double v0 = ReadIn0(i) * w2;
            const double v1 = ReadIn1(i) * w2;
            const double mag = math::Abs(v0) + math::Abs(v1);
            if (mag > maxAbs)
                maxAbs = mag;
            const std::size_t oIdx = (outRd_ + i) & mask_;
            if (i < oldValid)
            {
                outRing0_[oIdx] += v0;
                outRing1_[oIdx] += v1;
            }
            else
            {
                outRing0_[oIdx] = v0;
                outRing1_[oIdx] = v1;
            }
        }
        outValid_ = n;
        if (maxAbs > kSilenceThreshold)
            silentOutputHops_ = 0;
        else if (silentOutputHops_ < overlap_)
            ++silentOutputHops_;
    }

    template <typename HopFn>
    void RunHop(HopFn&& onHop) noexcept
    {
        const std::size_t n = fftSize_;
        if (skipSilentHops_ && IsSilent())
        {
            outValid_ = 0;
            return;
        }

        double sub32[kSubBlocks]{};
        double energyScale = 1.0;
        const double earlyLead = PackWindowAndSub32(sub32, energyScale);

        // Compute sub-frame lookahead onset strength in [0, 1] (Unrest formula).
        double subE[8]{};
        for (std::size_t b = 0; b < 8; ++b)
            subE[b] = sub32[4 * b] + sub32[4 * b + 1] + sub32[4 * b + 2] + sub32[4 * b + 3];
        const double earlyE = math::Min(subE[0], 4.0 * sub32[0]) + 1.0e-14;
        const double lateE = math::Max(
            math::Max(subE[2], subE[3]),
            math::Max(math::Max(subE[4], subE[5]), math::Max(subE[6], subE[7])));
        const double ratio = (lateE + 1.0e-14) / earlyE;
        const double onsetDb = (math::IsFinite(ratio) && ratio > 0.0)
            ? (10.0 * math::Log10(ratio))
            : (lateE > earlyE ? 100.0 : 0.0);
        const double lookaheadOnset = math::IsFinite(onsetDb)
            ? math::Clamp((onsetDb - 5.5) * (1.0 / 8.5), 0.0, 1.0)
            : 0.0;

        fft_.ForwardPair(workRe_.data(), workIm_.data(),
                         x0Re_.data(), x0Im_.data(),
                         x1Re_.data(), x1Im_.data());

        HopFrame frame;
        frame.x0Re = x0Re_.data();
        frame.x0Im = x0Im_.data();
        frame.x1Re = x1Re_.data();
        frame.x1Im = x1Im_.data();
        frame.fftSize = n;
        frame.halfBins = halfBins_;
        frame.hopSize = hopSize_;
        frame.sub32 = sub32;
        frame.earlyLead = earlyLead;
        frame.lookaheadOnset = lookaheadOnset;
        frame.isSilent = (silenceRun_ >= n);
        frame.isUnity = false;
        frame.enablePreEchoGuard = false;
        frame.heldPreKeep = 0.0;

        onHop(frame);

        if (frame.isUnity)
        {
            AccumulateUnity();
            return;
        }

        fft_.InversePair(x0Re_.data(), x0Im_.data(),
                         x1Re_.data(), x1Im_.data(),
                         workRe_.data(), workIm_.data());

        // Optional sub-frame transient pre-echo guard (Unrest).
        const double heldKeep = math::IsFinite(frame.heldPreKeep)
                                    ? math::Clamp(frame.heldPreKeep, 0.0, 1.0)
                                    : 0.0;
        int iHit = -1;
        double preMaxForHit = 0.0;
        double maxSub32ForHit = 0.0;
        if (frame.enablePreEchoGuard && heldKeep < 0.999)
        {
            const std::size_t subSize = n >> 5;
            const std::size_t earlyLen = math::Max<std::size_t>(2, math::Min<std::size_t>(subSize, math::Max<std::size_t>(8, n >> 8)));
            double maxSub = 0.0;
            for (std::size_t m = 0; m < kSubBlocks; ++m)
                maxSub = math::Max(maxSub, sub32[m]);
            double preMax = earlyLead * (static_cast<double>(subSize) /
                                         static_cast<double>(math::Max<std::size_t>(1, earlyLen - 1)));
            int hitBlock = -1;
            for (std::size_t m = 0; m < kSubBlocks; ++m)
            {
                if (sub32[m] > 25.0 * preMax + 1.0e-11 && sub32[m] >= 0.05 * maxSub)
                {
                    hitBlock = static_cast<int>(m);
                    break;
                }
                if (sub32[m] > preMax)
                    preMax = sub32[m];
            }
            if (hitBlock >= 0)
            {
                preMaxForHit = preMax;
                maxSub32ForHit = maxSub;
                const std::size_t blkStart = (hitBlock == 0) ? earlyLen : (static_cast<std::size_t>(hitBlock) * subSize);
                const std::size_t blkEnd = (static_cast<std::size_t>(hitBlock) + 1) * subSize;
                const double thresh = (16.0 * preMax / static_cast<double>(subSize)) + 1.0e-12;
                double p0 = blkStart > 0 ? ReadIn0(blkStart - 1) : 0.0;
                double p1 = blkStart > 0 ? ReadIn1(blkStart - 1) : 0.0;
                iHit = static_cast<int>(blkStart);
                for (std::size_t i = blkStart; i < blkEnd; ++i)
                {
                    const double s0 = ReadIn0(i);
                    const double s1 = ReadIn1(i);
                    const double d0 = s0 * energyScale - p0 * energyScale;
                    const double d1 = s1 * energyScale - p1 * energyScale;
                    p0 = s0;
                    p1 = s1;
                    if (d0 * d0 + d1 * d1 > thresh)
                    {
                        iHit = static_cast<int>(i);
                        break;
                    }
                }
            }
        }

        const std::size_t oldValid = outValid_;
        double maxAbs = 0.0;
        if (iHit >= 0)
        {
            const double gateDenom = 1.0e-3 * maxSub32ForHit + 1.0e-18;
            const double gateRatio = (math::IsFinite(preMaxForHit) && math::IsFinite(gateDenom) && gateDenom > 0.0)
                ? (preMaxForHit / gateDenom)
                : 1.0;
            const double preEnergyGate = math::IsFinite(gateRatio)
                ? math::Clamp(gateRatio, 0.0, 1.0)
                : 1.0;
            const double effPreKeep = heldKeep * preEnergyGate;
            const std::size_t hitIdx = static_cast<std::size_t>(iHit);
            const std::size_t postRamp = math::Min<std::size_t>(
                math::Max<std::size_t>(8, n >> 5),
                math::Max<std::size_t>(1, n - hitIdx));
            const std::size_t rampEnd = hitIdx + postRamp;
            const double invRamp = 1.0 / static_cast<double>(postRamp);

            for (std::size_t i = 0; i < n; ++i)
            {
                double blend = 1.0;
                if (i <= hitIdx)
                {
                    blend = effPreKeep;
                }
                else if (i < rampEnd)
                {
                    const double u = static_cast<double>(i - hitIdx) * invRamp;
                    blend = effPreKeep + (1.0 - effPreKeep) * (0.5 - 0.5 * math::Cos(math::kPi * u));
                }
                const double w = win_[i];
                const double dryW0 = ReadIn0(i) * w;
                const double dryW1 = ReadIn1(i) * w;
                const double syn0 = (dryW0 + blend * (workRe_[i] - dryW0)) * w;
                const double syn1 = (dryW1 + blend * (workIm_[i] - dryW1)) * w;
                const double mag = math::Abs(syn0) + math::Abs(syn1);
                if (mag > maxAbs)
                    maxAbs = mag;
                const std::size_t oIdx = (outRd_ + i) & mask_;
                if (i < oldValid)
                {
                    outRing0_[oIdx] += syn0;
                    outRing1_[oIdx] += syn1;
                }
                else
                {
                    outRing0_[oIdx] = syn0;
                    outRing1_[oIdx] = syn1;
                }
            }
        }
        else
        {
            for (std::size_t i = 0; i < n; ++i)
            {
                const double w = win_[i];
                const double syn0 = workRe_[i] * w;
                const double syn1 = workIm_[i] * w;
                const double mag = math::Abs(syn0) + math::Abs(syn1);
                if (mag > maxAbs)
                    maxAbs = mag;
                const std::size_t oIdx = (outRd_ + i) & mask_;
                if (i < oldValid)
                {
                    outRing0_[oIdx] += syn0;
                    outRing1_[oIdx] += syn1;
                }
                else
                {
                    outRing0_[oIdx] = syn0;
                    outRing1_[oIdx] = syn1;
                }
            }
        }
        outValid_ = n;
        if (maxAbs > kSilenceThreshold)
            silentOutputHops_ = 0;
        else if (silentOutputHops_ < overlap_)
            ++silentOutputHops_;
    }

    std::size_t fftSize_ = 0;
    std::size_t overlap_ = 8;
    std::size_t hopSize_ = 0;
    std::size_t halfBins_ = 0;
    std::size_t mask_ = 0;

    std::size_t inWr_ = 0;
    std::size_t outRd_ = 0;
    std::size_t hopCounter_ = 0;
    std::size_t inFilled_ = 0;
    std::size_t outValid_ = 0;
    std::size_t silenceRun_ = 0;
    std::size_t silentOutputHops_ = 0;
    bool skipSilentHops_ = false;

    RealPairFft<MaxFftSize> fft_{};
    std::array<double, MaxFftSize> win_{};
    std::array<double, MaxFftSize> inRing0_{};
    std::array<double, MaxFftSize> inRing1_{};
    std::array<double, MaxFftSize> outRing0_{};
    std::array<double, MaxFftSize> outRing1_{};
    std::array<double, MaxFftSize> workRe_{};
    std::array<double, MaxFftSize> workIm_{};
    std::array<double, kMaxBins> x0Re_{};
    std::array<double, kMaxBins> x0Im_{};
    std::array<double, kMaxBins> x1Re_{};
    std::array<double, kMaxBins> x1Im_{};
};

static_assert(alignof(StereoWola<256>) <= 8, "StereoWola alignment must stay <= 8 bytes");

} // namespace protocodus::dsp::spectral
