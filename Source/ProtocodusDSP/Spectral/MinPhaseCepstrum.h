#pragma once

// Packed-stereo real-cepstrum minimum-phase causal FIR synthesizer
// (Oppenheim & Schafer real-cepstrum Hilbert relation).
//
// Algorithm:
//   Given target linear magnitude spectra |H0[k]| and |H1[k]| over
//   k = 0..N/2:
//     1. Pack even-symmetric log-magnitudes ln(|H0[k]|) + j * ln(|H1[k]|)
//        into a single complex buffer of length N.
//     2. One complex IDFT yields both real cepstra c0[m] + j * c1[m].
//     3. Causal liftering: keep m = 0, scale m = 1..N/2-1 by 2 * taper[m]
//        (smooth upper cosine taper near N/2 to suppress time-aliasing),
//        zero m = N/2..N-1.
//     4. `ForwardPair` produces the exact Hilbert minimum-phase angles
//        phi0[k] = Im(DFT(c0_causal)) and phi1[k] = Im(DFT(c1_causal)).
//     5. Combine H[k] = |H[k]| * exp(j * phi[k]), optionally inverse-transform,
//        cosine-taper & truncate the causal impulse response to `irLength < N`
//        so overlap-add linear convolution with a block of length `N - irLength`
//        never wraps around, and transform back to the frequency domain.
//
// Zero heap allocations (allocate large `MaxFftSize` instances on the heap),
// zero banned headers, `alignof <= 8`.
// Extracted from Unrest's SpectralEngine.cpp (`runHopMinPhase`).

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"
#include "ProtocodusDSP/Spectral/Fft.h"

#include <array>
#include <cstddef>

namespace protocodus::dsp::spectral {

template <std::size_t MaxFftSize = 8192>
class MinPhaseCepstrum
{
    static_assert(MaxFftSize >= 32 && (MaxFftSize & (MaxFftSize - 1)) == 0,
                  "MinPhaseCepstrum MaxFftSize must be a power of two >= 32");

public:
    static constexpr std::size_t kMaxFftSize = MaxFftSize;
    static constexpr std::size_t kMaxBins = MaxFftSize / 2 + 1;
    static constexpr std::size_t kMaxIrTaper = 256;
    static constexpr double kMinMagnitude = 1.0e-6; // [estimate] -120 dB floor preventing log(0)
    static constexpr double kMaxMagnitude = 1.0e6;  // [estimate] +120 dB ceiling

    // Prepare tapers for active `fftSize` (power of two in [32, MaxFftSize]).
    // `irLength` defaults to `3 * fftSize / 4` (matching 2x COLA synthesis
    // block length `N / 4`); pass `fftSize` to disable IR truncation.
    void Prepare(std::size_t fftSize, std::size_t irLength = 0, std::size_t irTaperLen = 64) noexcept
    {
        std::size_t n = math::Clamp<std::size_t>(fftSize, 32, MaxFftSize);
        if ((n & (n - 1)) != 0)
            n = 32;
        fftSize_ = n;
        halfBins_ = (n >> 1) + 1;

        if (irLength == 0 || irLength > n)
            irLength_ = n - (n >> 2);
        else
            irLength_ = math::Max<std::size_t>(8, irLength);

        irTaperLen_ = math::Min<std::size_t>(
            math::Min<std::size_t>(irTaperLen, kMaxIrTaper),
            irLength_ / 2);

        // Smooth cosine taper on upper causal cepstrum bins near Nyquist.
        const std::size_t cepTaperLen = math::Max<std::size_t>(4, n >> 4);
        const std::size_t halfN = n >> 1;
        const std::size_t fadeStart = (halfN > cepTaperLen + 1) ? (halfN - cepTaperLen) : 1;
        for (std::size_t m = 0; m < halfBins_; ++m)
        {
            if (m < fadeStart)
            {
                cepTaper_[m] = 1.0;
            }
            else
            {
                const double u = static_cast<double>(m - fadeStart) / static_cast<double>(cepTaperLen);
                cepTaper_[m] = (u >= 1.0) ? 0.0 : (0.5 * (1.0 + math::Cos(math::kPi * u)));
            }
        }

        // Smooth cosine taper at the end of the truncated causal IR.
        for (std::size_t i = 0; i < irTaperLen_; ++i)
        {
            const double u = (static_cast<double>(i) + 0.5) / static_cast<double>(irTaperLen_);
            irTaper_[i] = 0.5 * (1.0 + math::Cos(math::kPi * u));
        }
    }

    // Synthesize stereo minimum-phase complex frequency responses `H0` and `H1`
    // (each length `HalfBins()`) from target linear magnitudes `mag0` and `mag1`.
    // When `truncateIr` is true and `IrLength() < FftSize()`, truncates & tapers
    // the causal time-domain IR to `IrLength()` before transforming back.
    // Optionally writes the causal time-domain IRs to `outIr0` / `outIr1` (each length `FftSize()`).
    void SynthesizeStereo(const RealPairFft<MaxFftSize>& fft,
                          const double* mag0, const double* mag1,
                          double* outH0Re, double* outH0Im,
                          double* outH1Re, double* outH1Im,
                          bool truncateIr = true,
                          double* outIr0 = nullptr,
                          double* outIr1 = nullptr) noexcept
    {
        if (fftSize_ == 0 || fft.Size() != fftSize_ ||
            mag0 == nullptr || mag1 == nullptr ||
            outH0Re == nullptr || outH0Im == nullptr ||
            outH1Re == nullptr || outH1Im == nullptr)
        {
            return;
        }

        const std::size_t n = fftSize_;
        const std::size_t half = halfBins_;

        auto sanitizeMag = [](double v) noexcept -> double {
            return math::IsFinite(v) ? math::Clamp(v, kMinMagnitude, kMaxMagnitude) : 1.0;
        };

        const double m0Dc = sanitizeMag(mag0[0]);
        const double m1Dc = sanitizeMag(mag1[0]);
        const double m0Nyq = sanitizeMag(mag0[half - 1]);
        const double m1Nyq = sanitizeMag(mag1[half - 1]);

        const math::Double2 logDc = math::Log(math::Double2::Of(m0Dc, m1Dc));
        const math::Double2 logNyq = math::Log(math::Double2::Of(m0Nyq, m1Nyq));
        cepRe_[0] = logDc[0];
        cepIm_[0] = logDc[1];
        cepRe_[half - 1] = logNyq[0];
        cepIm_[half - 1] = logNyq[1];

        for (std::size_t k = 1; k < half - 1; ++k)
        {
            const math::Double2 lm = math::Log(math::Double2::Of(sanitizeMag(mag0[k]), sanitizeMag(mag1[k])));
            cepRe_[k] = lm[0];
            cepRe_[n - k] = lm[0];
            cepIm_[k] = lm[1];
            cepIm_[n - k] = lm[1];
        }

        // Packed real cepstrum via single complex IDFT of even-symmetric log magnitudes.
        fft.Inverse(cepRe_.data(), cepIm_.data());

        // Causal cepstral liftering: m = 0 kept, 1..N/2-1 doubled & tapered, N/2..N-1 zeroed.
        for (std::size_t m = 1; m < half - 1; ++m)
        {
            const double scale = 2.0 * cepTaper_[m];
            cepRe_[m] *= scale;
            cepIm_[m] *= scale;
        }
        for (std::size_t m = half - 1; m < n; ++m)
        {
            cepRe_[m] = 0.0;
            cepIm_[m] = 0.0;
        }

        // Minimum-phase angles phi[k] = Im(DFT(causal_cepstrum)) land in phase0Im_ / phase1Im_.
        fft.ForwardPair(cepRe_.data(), cepIm_.data(),
                        phase0Re_.data(), phase0Im_.data(),
                        phase1Re_.data(), phase1Im_.data());

        outH0Re[0] = m0Dc;
        outH0Im[0] = 0.0;
        outH0Re[half - 1] = m0Nyq;
        outH0Im[half - 1] = 0.0;
        outH1Re[0] = m1Dc;
        outH1Im[0] = 0.0;
        outH1Re[half - 1] = m1Nyq;
        outH1Im[half - 1] = 0.0;

        for (std::size_t k = 1; k < half - 1; ++k)
        {
            const math::Double2 mag = math::Double2::Of(sanitizeMag(mag0[k]), sanitizeMag(mag1[k]));
            math::Double2 s = math::Double2::Splat(0.0);
            math::Double2 c = math::Double2::Splat(1.0);
            math::SinCos(math::Double2::Of(phase0Im_[k], phase1Im_[k]), s, c);
            const math::Double2 re = mag * c;
            const math::Double2 im = mag * s;
            outH0Re[k] = re[0];
            outH0Im[k] = im[0];
            outH1Re[k] = re[1];
            outH1Im[k] = im[1];
        }

        const bool wantIr = (outIr0 != nullptr || outIr1 != nullptr);
        const bool doTruncate = truncateIr && (irLength_ < n);
        if (doTruncate || wantIr)
        {
            fft.InversePair(outH0Re, outH0Im, outH1Re, outH1Im, cepRe_.data(), cepIm_.data());
            if (doTruncate)
            {
                const std::size_t tapStart = irLength_ - irTaperLen_;
                for (std::size_t m = 0; m < irTaperLen_; ++m)
                {
                    const double tw = irTaper_[m];
                    cepRe_[tapStart + m] *= tw;
                    cepIm_[tapStart + m] *= tw;
                }
                for (std::size_t m = irLength_; m < n; ++m)
                {
                    cepRe_[m] = 0.0;
                    cepIm_[m] = 0.0;
                }
            }
            if (outIr0 != nullptr)
                math::MemCopy(outIr0, cepRe_.data(), n * sizeof(double));
            if (outIr1 != nullptr)
                math::MemCopy(outIr1, cepIm_.data(), n * sizeof(double));
            if (doTruncate)
            {
                fft.ForwardPair(cepRe_.data(), cepIm_.data(),
                                outH0Re, outH0Im, outH1Re, outH1Im);
            }
        }
    }

    // Convenience mono minimum-phase synthesis (duplicates spectrum cleanly
    // into internal stereo scratch without touching caller's second channel).
    void SynthesizeMono(const RealPairFft<MaxFftSize>& fft,
                        const double* mag,
                        double* outHRe, double* outHIm,
                        bool truncateIr = true,
                        double* outIr = nullptr) noexcept
    {
        SynthesizeStereo(fft, mag, mag, outHRe, outHIm,
                         dummyHRe_.data(), dummyHIm_.data(),
                         truncateIr, outIr, nullptr);
    }

    std::size_t FftSize() const noexcept { return fftSize_; }
    std::size_t HalfBins() const noexcept { return halfBins_; }
    std::size_t IrLength() const noexcept { return irLength_; }

private:
    std::size_t fftSize_ = 0;
    std::size_t halfBins_ = 0;
    std::size_t irLength_ = 0;
    std::size_t irTaperLen_ = 0;

    std::array<double, kMaxBins> cepTaper_{};
    std::array<double, kMaxIrTaper> irTaper_{};
    std::array<double, MaxFftSize> cepRe_{};
    std::array<double, MaxFftSize> cepIm_{};
    std::array<double, kMaxBins> phase0Re_{};
    std::array<double, kMaxBins> phase0Im_{};
    std::array<double, kMaxBins> phase1Re_{};
    std::array<double, kMaxBins> phase1Im_{};
    std::array<double, kMaxBins> dummyHRe_{};
    std::array<double, kMaxBins> dummyHIm_{};
};

static_assert(alignof(MinPhaseCepstrum<256>) <= 8,
              "MinPhaseCepstrum alignment must stay <= 8 bytes");

} // namespace protocodus::dsp::spectral
