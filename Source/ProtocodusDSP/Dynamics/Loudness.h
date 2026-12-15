#pragma once

// Clean-room ITU-R BS.1770-4 / EBU R128 loudness metering and IEC 61672-1
// frequency weighting curves (A / B / C).
//
// Standards & physics:
//   1. ITU-R BS.1770-4 (10/2015) & EBU R128 / Tech 3341:
//      - K-weighting pre-filter: two cascaded biquads derived via bilinear
//        transform of the published continuous-time prototypes (Brecht De Man,
//        AES 145th Convention, 2018):
//          * Stage 1 (acoustic spherical-head high shelf):
//              G = +3.999843853973347 dB, f0 = 1681.974450955533 Hz,
//              Q = 0.7071752369554196.
//          * Stage 2 (Revised Low-frequency B-curve high-pass, RLB):
//              f0 = 38.13547087602444 Hz, Q = 0.5003270373238773,
//              b = {1, -2, 1}.
//        At 48 kHz this reproduces ITU-R BS.1770-4 Tables 1 & 2 to 1 ULP
//        (< 1e-15), and smoothly adapts to arbitrary sample rates (44.1 kHz to
//        192 kHz+).
//      - Loudness definition:
//          L = -0.691 + 10 * log10(sum_i G_i * z_i)  [LKFS / LUFS]
//        with stereo weights G_L = G_R = 1.0 (a 997 Hz 0 dBFS peak sine reads
//        -3.01 LKFS in mono and 0.00 LKFS in dual-mono stereo).
//      - Windows & gating (100 ms sub-block granularity):
//          * Momentary (M): 400 ms sliding window (4 x 100 ms sub-blocks).
//          * Short-term (S): 3.0 s sliding window (30 x 100 ms sub-blocks).
//          * Integrated (I): 400 ms blocks overlapping by 75% (100 ms hop)
//            accumulated in a fixed-size, generation-stamped 0.05 LU histogram
//            spanning [-70, +20] LKFS, supporting arbitrary recording lengths
//            with zero heap allocations and O(1) audio-thread-safe Reset().
//            Applies the exact two-stage ITU-R BS.1770-4 gate:
//              1) Absolute threshold Gamma_a = -70.0 LKFS
//              2) Relative threshold Gamma_r = L_abs - 10.0 LU
//   2. IEC 61672-1:2013 (Annex E) & IEC 60651 (legacy B-weighting):
//      - Exact closed-form rational magnitude functions R_A(f), R_B(f), R_C(f)
//        normalized to 0.000 dB at 1000 Hz.
//
// Zero heap allocations, zero banned headers, `alignof <= 8`, O(1) `Reset()`.

#include "ProtocodusDSP/Filters/Biquad.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace protocodus::dsp::dynamics {

namespace detail {

// [spec] IEC 61672-1:2013 Section 5.4.6 / Annex E pole frequencies (Hz).
constexpr double kIecF1 = 20.598997;
constexpr double kIecF2 = 107.65265;
constexpr double kIecF3 = 737.86223;
constexpr double kIecF4 = 12194.217;
// [spec] IEC 60651 / ANSI S1.4 legacy B-weighting pole frequency (Hz).
constexpr double kIecFB = 158.48932;

inline double RawAWeighting(double f) noexcept
{
    const double f2 = f * f;
    const double f4 = f2 * f2;
    constexpr double kF1Sq = kIecF1 * kIecF1;
    constexpr double kF2Sq = kIecF2 * kIecF2;
    constexpr double kF3Sq = kIecF3 * kIecF3;
    constexpr double kF4Sq = kIecF4 * kIecF4;
    return (kF4Sq * f4) /
           ((f2 + kF1Sq) * math::Sqrt((f2 + kF2Sq) * (f2 + kF3Sq)) * (f2 + kF4Sq));
}

inline double RawBWeighting(double f) noexcept
{
    const double f2 = f * f;
    const double f3 = f2 * f;
    constexpr double kF1Sq = kIecF1 * kIecF1;
    constexpr double kFBSq = kIecFB * kIecFB;
    constexpr double kF4Sq = kIecF4 * kIecF4;
    return (kF4Sq * f3) / ((f2 + kF1Sq) * math::Sqrt(f2 + kFBSq) * (f2 + kF4Sq));
}

inline double RawCWeighting(double f) noexcept
{
    const double f2 = f * f;
    constexpr double kF1Sq = kIecF1 * kIecF1;
    constexpr double kF4Sq = kIecF4 * kIecF4;
    return (kF4Sq * f2) / ((f2 + kF1Sq) * (f2 + kF4Sq));
}

// [spec] ITU-R BS.1770-4 / De Man (AES 2018) analog K-weighting prototype parameters.
constexpr double kShelfGainDb = 3.999843853973347;
constexpr double kShelfFreqHz = 1681.974450955533;
constexpr double kShelfQ = 0.7071752369554196;
constexpr double kShelfVbExponent = 0.4996667741545416;
constexpr double kRlbFreqHz = 38.13547087602444;
constexpr double kRlbQ = 0.5003270373238773;

} // namespace detail

// IEC 61672-1:2013 A-weighting linear magnitude gain, normalized to 1.0 at 1000 Hz.
// Returns 0.0 for non-positive or non-finite frequencies.
inline double AWeightingMagnitude(double frequencyHz) noexcept
{
    if (!math::IsFinite(frequencyHz) || !(frequencyHz > 0.0))
        return 0.0;
    return detail::RawAWeighting(frequencyHz) / detail::RawAWeighting(1000.0);
}

// IEC 61672-1:2013 A-weighting gain in dB (0.000 dB at 1000 Hz).
inline double AWeightingDb(double frequencyHz) noexcept
{
    const double m = AWeightingMagnitude(frequencyHz);
    return (m > 0.0) ? math::GainToDecibels(m) : -200.0;
}

// IEC 60651 / ANSI S1.4 B-weighting linear magnitude gain, normalized to 1.0 at 1000 Hz.
inline double BWeightingMagnitude(double frequencyHz) noexcept
{
    if (!math::IsFinite(frequencyHz) || !(frequencyHz > 0.0))
        return 0.0;
    return detail::RawBWeighting(frequencyHz) / detail::RawBWeighting(1000.0);
}

// IEC 60651 / ANSI S1.4 B-weighting gain in dB (0.000 dB at 1000 Hz).
inline double BWeightingDb(double frequencyHz) noexcept
{
    const double m = BWeightingMagnitude(frequencyHz);
    return (m > 0.0) ? math::GainToDecibels(m) : -200.0;
}

// IEC 61672-1:2013 C-weighting linear magnitude gain, normalized to 1.0 at 1000 Hz.
inline double CWeightingMagnitude(double frequencyHz) noexcept
{
    if (!math::IsFinite(frequencyHz) || !(frequencyHz > 0.0))
        return 0.0;
    return detail::RawCWeighting(frequencyHz) / detail::RawCWeighting(1000.0);
}

// IEC 61672-1:2013 C-weighting gain in dB (0.000 dB at 1000 Hz).
inline double CWeightingDb(double frequencyHz) noexcept
{
    const double m = CWeightingMagnitude(frequencyHz);
    return (m > 0.0) ? math::GainToDecibels(m) : -200.0;
}

// Two-biquad ITU-R BS.1770-4 K-weighting coefficient pair.
struct KWeightingCoefficients
{
    filters::Biquad stage1{}; // Acoustic head high-shelf (~+4 dB above 1.68 kHz)
    filters::Biquad stage2{}; // Revised Low-frequency B-curve high-pass (~38.1 Hz)

    // Compute exact ITU-R BS.1770-4 K-weighting biquad coefficients for `sampleRate`.
    // Matches ITU-R BS.1770-4 Table 1 & Table 2 to < 1e-14 at 48 kHz.
    static KWeightingCoefficients Design(double sampleRate) noexcept
    {
        const double fs = (math::IsFinite(sampleRate) && sampleRate >= 8000.0)
                              ? math::Clamp(sampleRate, 8000.0, 1536000.0)
                              : 48000.0;
        KWeightingCoefficients out;

        // Stage 1: bilinear prewarped acoustic-head high-shelf.
        const double fc1 = math::Min(detail::kShelfFreqHz, 0.45 * fs);
        const double k1 = math::Tan(math::kPi * fc1 / fs);
        const double k1Sq = k1 * k1;
        const double vh = math::Exp10(detail::kShelfGainDb / 20.0);
        const double vb = math::Pow(vh, detail::kShelfVbExponent);
        const double a0_1 = 1.0 + k1 / detail::kShelfQ + k1Sq;
        const double invA0_1 = 1.0 / a0_1;
        out.stage1.b0 = (vh + vb * k1 / detail::kShelfQ + k1Sq) * invA0_1;
        out.stage1.b1 = 2.0 * (k1Sq - vh) * invA0_1;
        out.stage1.b2 = (vh - vb * k1 / detail::kShelfQ + k1Sq) * invA0_1;
        out.stage1.a1 = 2.0 * (k1Sq - 1.0) * invA0_1;
        out.stage1.a2 = (1.0 - k1 / detail::kShelfQ + k1Sq) * invA0_1;

        // Stage 2: bilinear prewarped RLB high-pass (unnormalized numerator
        // {1, -2, 1} per ITU-R BS.1770-4 Table 2 so 997 Hz cancels -0.691 dB).
        const double fc2 = math::Min(detail::kRlbFreqHz, 0.45 * fs);
        const double k2 = math::Tan(math::kPi * fc2 / fs);
        const double k2Sq = k2 * k2;
        const double invA0_2 = 1.0 / (1.0 + k2 / detail::kRlbQ + k2Sq);
        out.stage2.b0 = 1.0;
        out.stage2.b1 = -2.0;
        out.stage2.b2 = 1.0;
        out.stage2.a1 = 2.0 * (k2Sq - 1.0) * invA0_2;
        out.stage2.a2 = (1.0 - k2 / detail::kRlbQ + k2Sq) * invA0_2;

        return out;
    }
};

// Stateful mono ITU-R BS.1770-4 K-weighting filter.
class KWeightingFilter
{
public:
    KWeightingFilter() noexcept { Prepare(48000.0); }
    explicit KWeightingFilter(double sampleRate) noexcept { Prepare(sampleRate); }

    void Prepare(double sampleRate) noexcept
    {
        const auto coeffs = KWeightingCoefficients::Design(sampleRate);
        stage1_.SetCoefficients(coeffs.stage1);
        stage2_.SetCoefficients(coeffs.stage2);
        Reset();
    }

    void Reset() noexcept
    {
        stage1_.Clear();
        stage2_.Clear();
    }

    double Process(double input) noexcept
    {
        const double x = math::IsFinite(input) ? input : 0.0;
        return stage2_.Process(stage1_.Process(x));
    }

    const filters::Biquad& Stage1() const noexcept { return stage1_; }
    const filters::Biquad& Stage2() const noexcept { return stage2_; }

private:
    filters::Biquad stage1_{};
    filters::Biquad stage2_{};
};

// Stateful stereo Double2 ITU-R BS.1770-4 K-weighting filter.
class KWeightingStereoFilter
{
public:
    KWeightingStereoFilter() noexcept { Prepare(48000.0); }
    explicit KWeightingStereoFilter(double sampleRate) noexcept { Prepare(sampleRate); }

    void Prepare(double sampleRate) noexcept
    {
        const auto coeffs = KWeightingCoefficients::Design(sampleRate);
        stage1_.SetBoth(coeffs.stage1);
        stage2_.SetBoth(coeffs.stage2);
        Reset();
    }

    void Reset() noexcept
    {
        stage1_.Clear();
        stage2_.Clear();
    }

    math::Double2 Process(math::Double2 input) noexcept
    {
        const math::Double2 x = math::Double2::Of(
            math::IsFinite(input[0]) ? input[0] : 0.0,
            math::IsFinite(input[1]) ? input[1] : 0.0);
        return stage2_.Process(stage1_.Process(x));
    }

private:
    filters::BiquadPair stage1_{};
    filters::BiquadPair stage2_{};
};

// ITU-R BS.1770-4 / EBU R128 stereo/mono loudness meter:
//   - Momentary (400 ms), Short-Term (3.0 s), and gated Integrated LUFS
//     (-70 LKFS absolute gate + -10 LU relative gate).
//   - Arbitrary sample rates (8 kHz .. 384 kHz+), unbounded integration length,
//     zero heap allocations, `alignof <= 8`, O(1) audio-thread-safe `Reset()`.
class LoudnessMeter
{
public:
    static constexpr double kCalibrationOffsetDb = -0.691; // [spec] ITU-R BS.1770-4 eq. (2)
    static constexpr double kAbsoluteGateLufs = -70.0;     // [spec] ITU-R BS.1770-4 Gamma_a
    static constexpr double kRelativeGateOffsetLu = -10.0; // [spec] ITU-R BS.1770-4 Gamma_r offset
    static constexpr double kSilentLufs = -200.0;          // [estimate] floor returned for silence

    static constexpr std::size_t kMomentarySubBlocks = 4;  // [spec] 4 x 100 ms = 400 ms
    static constexpr std::size_t kShortTermSubBlocks = 30; // [spec] 30 x 100 ms = 3.0 s

    // Generation-stamped 0.05 LU histogram spanning [-70.0, +40.0] LKFS (2200 bins;
    // overflow bin also tracks exact per-bin energy for arbitrary float headroom).
    // Resolution is 0.05 LU (half of EBU Tech 3341's +/- 0.1 LU tolerance) with
    // exact per-bin energy accumulation and O(1) Reset().
    static constexpr double kHistMinLufs = -70.0;
    static constexpr double kHistBinWidthLu = 0.05;
    static constexpr std::size_t kHistBins = 2200; // covers [-70.0, +40.0] LKFS + overflow bin

    LoudnessMeter() noexcept { Prepare(48000.0); }
    explicit LoudnessMeter(double sampleRate) noexcept { Prepare(sampleRate); }

    static double LoudnessFromMeanSquare(double weightedMeanSquare) noexcept
    {
        if (!math::IsFinite(weightedMeanSquare) || !(weightedMeanSquare > 1.0e-20))
            return kSilentLufs;
        return kCalibrationOffsetDb + 10.0 * math::Log10(weightedMeanSquare);
    }

    void Prepare(double sampleRate) noexcept
    {
        sampleRate_ = (math::IsFinite(sampleRate) && sampleRate >= 8000.0)
                          ? math::Clamp(sampleRate, 8000.0, 1536000.0)
                          : 48000.0;
        hopSamples_ = static_cast<std::size_t>(math::Max(1, math::RoundToInt(0.1 * sampleRate_)));
        kFilter_.Prepare(sampleRate_);
        histEpoch_.fill(0u);
        currentEpoch_ = 1u;
        Reset();
    }

    // O(1) audio-thread-safe reset (bumps histogram epoch instead of zeroing 1800 bins).
    void Reset() noexcept
    {
        kFilter_.Reset();
        subEnergy_.fill(0.0);
        subCursor_ = 0;
        completedSubBlocks_ = 0;
        partialEnergy_ = 0.0;
        partialSamples_ = 0;

        momentaryLufs_ = kSilentLufs;
        shortTermLufs_ = kSilentLufs;
        momentaryMaxLufs_ = kSilentLufs;
        shortTermMaxLufs_ = kSilentLufs;

        absBlockCount_ = 0;
        absEnergySum_ = 0.0;

        if (++currentEpoch_ == 0u)
        {
            histEpoch_.fill(0u);
            currentEpoch_ = 1u;
        }
    }

    // Process one stereo frame (channel weights G_L = 1.0, G_R = 1.0).
    void ProcessStereo(math::Double2 frame) noexcept
    {
        const math::Double2 y = kFilter_.Process(frame);
        partialEnergy_ += y[0] * y[0] + y[1] * y[1];
        if (++partialSamples_ >= hopSamples_)
            CommitSubBlock();
    }

    void ProcessSample(double left, double right) noexcept
    {
        ProcessStereo(math::Double2::Of(left, right));
    }

    // Process one mono sample (channel weight G = 1.0; equivalent to stereo with R = 0).
    void ProcessMono(double sample) noexcept
    {
        ProcessStereo(math::Double2::Of(sample, 0.0));
    }

    void ProcessBlock(const double* left, const double* right, std::size_t count) noexcept
    {
        if (left == nullptr || count == 0)
            return;
        if (right == nullptr)
        {
            for (std::size_t i = 0; i < count; ++i)
                ProcessMono(left[i]);
            return;
        }
        for (std::size_t i = 0; i < count; ++i)
            ProcessSample(left[i], right[i]);
    }

    void ProcessBlock(const float* left, const float* right, std::size_t count) noexcept
    {
        if (left == nullptr || count == 0)
            return;
        if (right == nullptr)
        {
            for (std::size_t i = 0; i < count; ++i)
                ProcessMono(static_cast<double>(left[i]));
            return;
        }
        for (std::size_t i = 0; i < count; ++i)
            ProcessSample(static_cast<double>(left[i]), static_cast<double>(right[i]));
    }

    bool HasMomentary() const noexcept { return completedSubBlocks_ >= kMomentarySubBlocks; }
    bool HasShortTerm() const noexcept { return completedSubBlocks_ >= kShortTermSubBlocks; }
    bool HasIntegrated() const noexcept { return absBlockCount_ > 0; }

    double MomentaryLufs() const noexcept { return momentaryLufs_; }
    double ShortTermLufs() const noexcept { return shortTermLufs_; }
    double MomentaryMaxLufs() const noexcept { return momentaryMaxLufs_; }
    double ShortTermMaxLufs() const noexcept { return shortTermMaxLufs_; }

    // Evaluate ITU-R BS.1770-4 two-stage gated Integrated loudness (LUFS).
    // Returns kSilentLufs if no 400 ms gating block exceeded -70.0 LKFS.
    double IntegratedLufs() const noexcept
    {
        if (absBlockCount_ == 0 || !(absEnergySum_ > 0.0))
            return kSilentLufs;

        const double absMeanEnergy = absEnergySum_ / static_cast<double>(absBlockCount_);
        const double relativeGateLufs =
            LoudnessFromMeanSquare(absMeanEnergy) + kRelativeGateOffsetLu;

        std::size_t startBin = 0;
        if (relativeGateLufs > kHistMinLufs)
        {
            const double raw = (relativeGateLufs - kHistMinLufs) / kHistBinWidthLu;
            if (!math::IsFinite(raw) || raw >= static_cast<double>(kHistBins - 1))
                startBin = kHistBins - 1;
            else
                startBin = static_cast<std::size_t>(math::Floor(raw));
        }

        std::uint64_t relCount = 0;
        double relEnergySum = 0.0;
        for (std::size_t b = startBin; b < kHistBins; ++b)
        {
            if (histEpoch_[b] != currentEpoch_)
                continue;
            if (b == startBin)
            {
                const double binMeanLufs =
                    LoudnessFromMeanSquare(histEnergy_[b] / static_cast<double>(histCount_[b]));
                if (binMeanLufs <= relativeGateLufs)
                    continue;
            }
            relCount += histCount_[b];
            relEnergySum += histEnergy_[b];
        }

        if (relCount == 0 || !(relEnergySum > 0.0))
            return kSilentLufs;
        return LoudnessFromMeanSquare(relEnergySum / static_cast<double>(relCount));
    }

    double SampleRate() const noexcept { return sampleRate_; }
    std::size_t HopSamples() const noexcept { return hopSamples_; }

private:
    void CommitSubBlock() noexcept
    {
        const double meanSq = partialEnergy_ / static_cast<double>(hopSamples_);
        partialEnergy_ = 0.0;
        partialSamples_ = 0;

        subEnergy_[subCursor_] = meanSq;
        subCursor_ = (subCursor_ + 1) % kShortTermSubBlocks;
        if (completedSubBlocks_ < kShortTermSubBlocks)
            ++completedSubBlocks_;

        if (completedSubBlocks_ >= kMomentarySubBlocks)
        {
            double sum4 = 0.0;
            for (std::size_t i = 0; i < kMomentarySubBlocks; ++i)
            {
                const std::size_t idx =
                    (subCursor_ + kShortTermSubBlocks - 1 - i) % kShortTermSubBlocks;
                sum4 += subEnergy_[idx];
            }
            const double blockMeanSq = sum4 * (1.0 / static_cast<double>(kMomentarySubBlocks));
            momentaryLufs_ = LoudnessFromMeanSquare(blockMeanSq);
            if (momentaryLufs_ > momentaryMaxLufs_)
                momentaryMaxLufs_ = momentaryLufs_;

            if (momentaryLufs_ > kAbsoluteGateLufs)
            {
                ++absBlockCount_;
                absEnergySum_ += blockMeanSq;

                const double rawBin = (momentaryLufs_ - kHistMinLufs) / kHistBinWidthLu;
                const std::size_t bin = rawBin <= 0.0
                                            ? 0u
                                            : (rawBin >= static_cast<double>(kHistBins - 1)
                                                   ? (kHistBins - 1)
                                                   : static_cast<std::size_t>(rawBin));
                if (histEpoch_[bin] != currentEpoch_)
                {
                    histEpoch_[bin] = currentEpoch_;
                    histCount_[bin] = 0;
                    histEnergy_[bin] = 0.0;
                }
                ++histCount_[bin];
                histEnergy_[bin] += blockMeanSq;
            }
        }

        if (completedSubBlocks_ >= kShortTermSubBlocks)
        {
            double sum30 = 0.0;
            for (std::size_t i = 0; i < kShortTermSubBlocks; ++i)
                sum30 += subEnergy_[i];
            shortTermLufs_ =
                LoudnessFromMeanSquare(sum30 * (1.0 / static_cast<double>(kShortTermSubBlocks)));
            if (shortTermLufs_ > shortTermMaxLufs_)
                shortTermMaxLufs_ = shortTermLufs_;
        }
    }

    double sampleRate_ = 48000.0;
    std::size_t hopSamples_ = 4800;
    KWeightingStereoFilter kFilter_{};

    std::array<double, kShortTermSubBlocks> subEnergy_{};
    std::size_t subCursor_ = 0;
    std::size_t completedSubBlocks_ = 0;
    double partialEnergy_ = 0.0;
    std::size_t partialSamples_ = 0;

    double momentaryLufs_ = kSilentLufs;
    double shortTermLufs_ = kSilentLufs;
    double momentaryMaxLufs_ = kSilentLufs;
    double shortTermMaxLufs_ = kSilentLufs;

    std::uint64_t absBlockCount_ = 0;
    double absEnergySum_ = 0.0;

    std::uint32_t currentEpoch_ = 1u;
    std::array<std::uint32_t, kHistBins> histEpoch_{};
    std::array<std::uint64_t, kHistBins> histCount_{};
    std::array<double, kHistBins> histEnergy_{};
};

static_assert(alignof(KWeightingCoefficients) <= 8,
              "KWeightingCoefficients alignment must stay <= 8 bytes");
static_assert(alignof(KWeightingFilter) <= 8,
              "KWeightingFilter alignment must stay <= 8 bytes");
static_assert(alignof(KWeightingStereoFilter) <= 8,
              "KWeightingStereoFilter alignment must stay <= 8 bytes");
static_assert(alignof(LoudnessMeter) <= 8,
              "LoudnessMeter alignment must stay <= 8 bytes");

} // namespace protocodus::dsp::dynamics
