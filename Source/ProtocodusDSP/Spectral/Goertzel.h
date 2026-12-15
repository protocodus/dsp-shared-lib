#pragma once

// Generalized Goertzel single-frequency complex DFT detector supporting both
// integer and arbitrary non-integer (fractional) DFT bins, with Reinsch /
// Gentleman (1969) conditioning for full double-precision accuracy near DC
// and Nyquist, in scalar (`GoertzelDetector`) and 2-lane SIMD
// (`GoertzelDetectorPair` in `Double2`) forms.
//
// References:
//   - G. Goertzel, "An Algorithm for the Evaluation of Finite Trigonometric
//     Series", American Mathematical Monthly, Vol. 65, No. 1, Jan. 1958,
//     pp. 34-35.
//   - W. M. Gentleman, "An error analysis of Goertzel's (Watt's) method for
//     computing Fourier coefficients", The Computer Journal, Vol. 12, No. 2,
//     May 1969, pp. 160-165 (Reinsch conditioned recurrence).
//   - P. Sysel and P. Rajmic, "Goertzel algorithm generalized to non-integer
//     multiples of fundamental frequency", EURASIP Journal on Advances in
//     Signal Processing, 2012:56.
//
// Algorithm:
//   For normalized frequency f_norm = f / fs (in cycles/sample, w = 2*pi*f_norm),
//   let sigma = (cos(w) >= 0) ? +1 : -1 and:
//       k = -4 * sin^2(w/2)   when sigma = +1
//       k = +4 * cos^2(w/2)   when sigma = -1.
//   The unified branchless Reinsch recurrence:
//       d[n] = x[n] + sigma * d[n-1] + k * s[n-1]
//       s[n] = sigma * s[n-1] + d[n]
//   avoids catastrophic cancellation in (2*cos(w)) near DC and Nyquist. After
//   N samples, the generalized non-integer-bin phase correction yields the
//   exact DTFT sum_{n=0..N-1} x[n] * exp(-j * w * n):
//       u = (sigma * d[N-1] + 0.5 * k * s[N-1]) + j * (s[N-1] * sin(w))
//       X(w) = exp(-j * w * N) * u.
//
// Zero heap allocations, O(1) Reset(), NaN/Inf and sample-rate guards,
// zero banned headers (<cmath>/<cstring>/<complex>/<vector>), alignof <= 8.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/Complex.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <cstddef>
#include <cstdint>

namespace protocodus::dsp::spectral {

namespace detail {

inline void ComputeReinschGoertzelCoeffs(double normFreq, double& sigma, double& k,
                                         double& sinW) noexcept
{
    double cosW = 1.0;
    math::SinCosTurns(normFreq, sinW, cosW);

    double sinHalf = 0.0;
    double cosHalf = 1.0;
    math::SinCosTurns(0.5 * normFreq, sinHalf, cosHalf);

    if (cosW >= 0.0)
    {
        sigma = 1.0;
        k = -4.0 * sinHalf * sinHalf;
    }
    else
    {
        sigma = -1.0;
        k = 4.0 * cosHalf * cosHalf;
    }
}

} // namespace detail

class GoertzelDetector
{
public:
    static constexpr double kSilenceThreshold = 1.0e-12; // [estimate] idle detector state floor

    // Configure sample rate (Hz) while preserving any previously set frequency.
    // Resets state in O(1).
    void Prepare(double sampleRate) noexcept
    {
        sampleRate_ = (math::IsFinite(sampleRate) && sampleRate >= 1.0e-300) ? sampleRate : 0.0;
        if (hasTargetHz_)
            UpdateCoefficientsFromHz();
        else if (sampleRate_ > 0.0)
            targetFreqHz_ = normFreq_ * sampleRate_;
        UpdateTrig();
        Reset();
    }

    // Configure sample rate (Hz) and target frequency (Hz). Resets state in O(1).
    void Prepare(double sampleRate, double targetFreqHz) noexcept
    {
        sampleRate_ = (math::IsFinite(sampleRate) && sampleRate >= 1.0e-300) ? sampleRate : 0.0;
        hasTargetHz_ = true;
        targetFreqHz_ = math::IsFinite(targetFreqHz) ? targetFreqHz : 0.0;
        UpdateCoefficientsFromHz();
        Reset();
    }

    // Set target frequency in Hz. Safe to call before Prepare(): stored and
    // applied once Prepare(sampleRate) is called, or applied immediately if
    // sampleRate > 0.
    void SetTargetFrequency(double targetFreqHz) noexcept
    {
        hasTargetHz_ = true;
        targetFreqHz_ = math::IsFinite(targetFreqHz) ? targetFreqHz : 0.0;
        UpdateCoefficientsFromHz();
    }

    // Set normalized frequency directly in cycles/sample (e.g. k / N for
    // arbitrary integer or fractional bin k). Wrapped to [-0.5, 0.5] so
    // SinCosTurns(normFreq * N) never loses phase precision.
    void SetNormalizedFrequency(double cyclesPerSample) noexcept
    {
        hasTargetHz_ = false;
        const double raw = math::IsFinite(cyclesPerSample) ? cyclesPerSample : 0.0;
        normFreq_ = raw - math::Round(raw);
        if (sampleRate_ > 0.0)
            targetFreqHz_ = normFreq_ * sampleRate_;
        UpdateTrig();
    }

    // O(1) audio-thread-safe reset.
    void Reset() noexcept
    {
        s_ = 0.0;
        d_ = 0.0;
        sampleCount_ = 0;
    }

    // Feed a single sample. Non-finite inputs are sanitized to 0.0.
    void ProcessSample(double sample) noexcept
    {
        const double x = math::IsFinite(sample) ? sample : 0.0;
        const double dNext = x + sigma_ * d_ + k_ * s_;
        const double sNext = sigma_ * s_ + dNext;
        d_ = math::IsFinite(dNext) ? dNext : 0.0;
        s_ = math::IsFinite(sNext) ? sNext : 0.0;
        ++sampleCount_;
    }

    // Feed a contiguous block of samples.
    template <typename T>
    void ProcessBlock(const T* samples, std::size_t count) noexcept
    {
        if (samples == nullptr || count == 0)
            return;
        double s = s_;
        double d = d_;
        const double sigma = sigma_;
        const double k = k_;
        for (std::size_t i = 0; i < count; ++i)
        {
            const double raw = static_cast<double>(samples[i]);
            const double x = math::IsFinite(raw) ? raw : 0.0;
            const double dNext = x + sigma * d + k * s;
            const double sNext = sigma * s + dNext;
            d = math::IsFinite(dNext) ? dNext : 0.0;
            s = math::IsFinite(sNext) ? sNext : 0.0;
        }
        s_ = s;
        d_ = d;
        sampleCount_ += static_cast<std::uint64_t>(count);
    }

    // Exact generalized Goertzel complex DTFT: sum_{n=0..N-1} x[n] * exp(-j*w*n).
    math::Complex Result() const noexcept
    {
        if (sampleCount_ == 0)
            return {0.0, 0.0};

        const double uRe = sigma_ * d_ + 0.5 * k_ * s_;
        const double uIm = s_ * sinW_;

        // Generalized non-integer-bin phase factor exp(-j * 2*pi * normFreq * N).
        double sinN = 0.0;
        double cosN = 1.0;
        math::SinCosTurns(normFreq_ * static_cast<double>(sampleCount_), sinN, cosN);

        return {uRe * cosN + uIm * sinN, uIm * cosN - uRe * sinN};
    }

    // Power |X(w)|^2. Strictly non-negative and cancellation-free near DC & Nyquist.
    double Power() const noexcept
    {
        if (sampleCount_ == 0)
            return 0.0;
        const double uRe = sigma_ * d_ + 0.5 * k_ * s_;
        const double uIm = s_ * sinW_;
        const double p = uRe * uRe + uIm * uIm;
        return math::IsFinite(p) ? p : 0.0;
    }

    // Magnitude |X(w)|.
    double Magnitude() const noexcept
    {
        const double p = Power();
        return p > 0.0 ? math::Sqrt(p) : 0.0;
    }

    // Normalized amplitude |X(w)| / N (0.0 if no samples processed).
    double NormalizedMagnitude() const noexcept
    {
        if (sampleCount_ == 0)
            return 0.0;
        return Magnitude() / static_cast<double>(sampleCount_);
    }

    // Convenience one-shot evaluation: Reset() -> ProcessBlock() -> Result().
    template <typename T>
    math::Complex EvaluateBlock(const T* samples, std::size_t count) noexcept
    {
        Reset();
        ProcessBlock(samples, count);
        return Result();
    }

    // True when accumulator resonator state (s_, d_) is within kSilenceThreshold
    // (immediately after Reset() or all-zero input; because Goertzel is an undamped
    // block accumulator, call Reset() between analysis blocks to clear stored energy).
    bool IsSilent() const noexcept
    {
        return math::Abs(s_) <= kSilenceThreshold && math::Abs(d_) <= kSilenceThreshold;
    }

    std::uint64_t SampleCount() const noexcept { return sampleCount_; }
    double SampleRate() const noexcept { return sampleRate_; }
    double TargetFrequencyHz() const noexcept { return targetFreqHz_; }
    double NormalizedFrequency() const noexcept { return normFreq_; }

private:
    void UpdateCoefficientsFromHz() noexcept
    {
        if (sampleRate_ >= 1.0e-300)
        {
            const double raw = targetFreqHz_ / sampleRate_;
            normFreq_ = math::IsFinite(raw) ? (raw - math::Round(raw)) : 0.0;
        }
        else
        {
            normFreq_ = 0.0;
        }
        UpdateTrig();
    }

    void UpdateTrig() noexcept
    {
        detail::ComputeReinschGoertzelCoeffs(normFreq_, sigma_, k_, sinW_);
    }

    double sampleRate_ = 0.0;
    double targetFreqHz_ = 0.0;
    double normFreq_ = 0.0;
    double sigma_ = 1.0;
    double k_ = 0.0;
    double sinW_ = 0.0;
    double s_ = 0.0;
    double d_ = 0.0;
    std::uint64_t sampleCount_ = 0;
    bool hasTargetHz_ = false;
};

static_assert(alignof(GoertzelDetector) <= 8,
              "GoertzelDetector alignment must stay <= 8 bytes for Rack heap");

// Two-lane SIMD (`Double2`) generalized Reinsch-conditioned Goertzel detector.
// Evaluates either two stereo channels at the same frequency or two independent
// target frequencies simultaneously (e.g., dual-tone / harmonic pair detection).
class GoertzelDetectorPair
{
public:
    static constexpr double kSilenceThreshold = 1.0e-12; // [estimate] idle detector state floor

    // Configure sample rate while preserving any previously set frequencies.
    void Prepare(double sampleRate) noexcept
    {
        sampleRate_ = (math::IsFinite(sampleRate) && sampleRate >= 1.0e-300) ? sampleRate : 0.0;
        if (hasTargetHz_)
            UpdateCoefficientsFromHz();
        else if (sampleRate_ > 0.0)
            targetFreqHz_ = normFreq_ * math::Double2::Splat(sampleRate_);
        UpdateTrig();
        Reset();
    }

    // Configure sample rate and independent target frequencies for lane 0 & 1.
    void Prepare(double sampleRate, double freq0Hz, double freq1Hz) noexcept
    {
        sampleRate_ = (math::IsFinite(sampleRate) && sampleRate >= 1.0e-300) ? sampleRate : 0.0;
        hasTargetHz_ = true;
        targetFreqHz_ = math::Double2::Of(
            math::IsFinite(freq0Hz) ? freq0Hz : 0.0,
            math::IsFinite(freq1Hz) ? freq1Hz : 0.0);
        UpdateCoefficientsFromHz();
        Reset();
    }

    // Configure sample rate with the same target frequency on both lanes.
    void Prepare(double sampleRate, double freqHz) noexcept
    {
        Prepare(sampleRate, freqHz, freqHz);
    }

    // Set target frequencies in Hz (safe before Prepare()).
    void SetTargetFrequencies(double freq0Hz, double freq1Hz) noexcept
    {
        hasTargetHz_ = true;
        targetFreqHz_ = math::Double2::Of(
            math::IsFinite(freq0Hz) ? freq0Hz : 0.0,
            math::IsFinite(freq1Hz) ? freq1Hz : 0.0);
        UpdateCoefficientsFromHz();
    }

    // Set normalized frequencies directly in cycles/sample for lanes 0 and 1
    // (wrapped to [-0.5, 0.5] to preserve SinCosTurns phase precision).
    void SetNormalizedFrequencies(double normFreq0, double normFreq1) noexcept
    {
        hasTargetHz_ = false;
        const double r0 = math::IsFinite(normFreq0) ? normFreq0 : 0.0;
        const double r1 = math::IsFinite(normFreq1) ? normFreq1 : 0.0;
        normFreq_ = math::Double2::Of(r0 - math::Round(r0), r1 - math::Round(r1));
        if (sampleRate_ > 0.0)
            targetFreqHz_ = normFreq_ * math::Double2::Splat(sampleRate_);
        UpdateTrig();
    }

    // O(1) audio-thread-safe reset.
    void Reset() noexcept
    {
        s_ = math::Double2::Splat(0.0);
        d_ = math::Double2::Splat(0.0);
        sampleCount_ = 0;
    }

    // Feed a 2-lane sample (sanitizes non-finite lanes independently).
    void ProcessSample(math::Double2 input) noexcept
    {
        const math::Double2 x = math::Double2::Of(
            math::IsFinite(input[0]) ? input[0] : 0.0,
            math::IsFinite(input[1]) ? input[1] : 0.0);
        const math::Double2 dNext = math::MulAdd(math::MulAdd(x, sigma_, d_), k_, s_);
        const math::Double2 sNext = math::MulAdd(dNext, sigma_, s_);
        d_ = math::Double2::Of(
            math::IsFinite(dNext[0]) ? dNext[0] : 0.0,
            math::IsFinite(dNext[1]) ? dNext[1] : 0.0);
        s_ = math::Double2::Of(
            math::IsFinite(sNext[0]) ? sNext[0] : 0.0,
            math::IsFinite(sNext[1]) ? sNext[1] : 0.0);
        ++sampleCount_;
    }

    // Feed a single mono sample to both lanes simultaneously.
    void ProcessSample(double monoInput) noexcept
    {
        const double x = math::IsFinite(monoInput) ? monoInput : 0.0;
        ProcessSample(math::Double2::Splat(x));
    }

    // Process a block of 2-lane frames.
    void ProcessBlock(const math::Double2* samples, std::size_t count) noexcept
    {
        if (samples == nullptr || count == 0)
            return;
        math::Double2 s = s_;
        math::Double2 d = d_;
        const math::Double2 sigma = sigma_;
        const math::Double2 k = k_;
        for (std::size_t i = 0; i < count; ++i)
        {
            const math::Double2 raw = samples[i];
            const math::Double2 x = math::Double2::Of(
                math::IsFinite(raw[0]) ? raw[0] : 0.0,
                math::IsFinite(raw[1]) ? raw[1] : 0.0);
            const math::Double2 dNext = math::MulAdd(math::MulAdd(x, sigma, d), k, s);
            const math::Double2 sNext = math::MulAdd(dNext, sigma, s);
            d = math::Double2::Of(
                math::IsFinite(dNext[0]) ? dNext[0] : 0.0,
                math::IsFinite(dNext[1]) ? dNext[1] : 0.0);
            s = math::Double2::Of(
                math::IsFinite(sNext[0]) ? sNext[0] : 0.0,
                math::IsFinite(sNext[1]) ? sNext[1] : 0.0);
        }
        s_ = s;
        d_ = d;
        sampleCount_ += static_cast<std::uint64_t>(count);
    }

    // Process a mono block through both frequency lanes simultaneously.
    template <typename T>
    void ProcessBlock(const T* monoSamples, std::size_t count) noexcept
    {
        if (monoSamples == nullptr || count == 0)
            return;
        math::Double2 s = s_;
        math::Double2 d = d_;
        const math::Double2 sigma = sigma_;
        const math::Double2 k = k_;
        for (std::size_t i = 0; i < count; ++i)
        {
            const double raw = static_cast<double>(monoSamples[i]);
            const math::Double2 x = math::Double2::Splat(math::IsFinite(raw) ? raw : 0.0);
            const math::Double2 dNext = math::MulAdd(math::MulAdd(x, sigma, d), k, s);
            const math::Double2 sNext = math::MulAdd(dNext, sigma, s);
            d = math::Double2::Of(
                math::IsFinite(dNext[0]) ? dNext[0] : 0.0,
                math::IsFinite(dNext[1]) ? dNext[1] : 0.0);
            s = math::Double2::Of(
                math::IsFinite(sNext[0]) ? sNext[0] : 0.0,
                math::IsFinite(sNext[1]) ? sNext[1] : 0.0);
        }
        s_ = s;
        d_ = d;
        sampleCount_ += static_cast<std::uint64_t>(count);
    }

    // Exact generalized Goertzel complex DTFT for `lane` (0 or 1).
    math::Complex Result(int lane) const noexcept
    {
        if (sampleCount_ == 0 || (lane != 0 && lane != 1))
            return {0.0, 0.0};

        const double uRe = sigma_[lane] * d_[lane] + 0.5 * k_[lane] * s_[lane];
        const double uIm = s_[lane] * sinW_[lane];
        double sinN = 0.0;
        double cosN = 1.0;
        math::SinCosTurns(normFreq_[lane] * static_cast<double>(sampleCount_), sinN, cosN);
        return {uRe * cosN + uIm * sinN, uIm * cosN - uRe * sinN};
    }

    void ResultPair(math::Complex& out0, math::Complex& out1) const noexcept
    {
        out0 = Result(0);
        out1 = Result(1);
    }

    math::Double2 Power() const noexcept
    {
        if (sampleCount_ == 0)
            return math::Double2::Splat(0.0);
        const math::Double2 halfK = k_ * math::Double2::Splat(0.5);
        const math::Double2 uRe = math::MulAdd(sigma_ * d_, halfK, s_);
        const math::Double2 uIm = s_ * sinW_;
        const math::Double2 p = uRe * uRe + uIm * uIm;
        return math::Double2::Of(
            math::IsFinite(p[0]) ? p[0] : 0.0,
            math::IsFinite(p[1]) ? p[1] : 0.0);
    }

    math::Double2 Magnitude() const noexcept
    {
        const math::Double2 p = Power();
        return math::Double2::Of(
            p[0] > 0.0 ? math::Sqrt(p[0]) : 0.0,
            p[1] > 0.0 ? math::Sqrt(p[1]) : 0.0);
    }

    // True when both lanes' undamped accumulator states are within kSilenceThreshold
    // (after Reset() or zero input; call Reset() between analysis blocks).
    bool IsSilent() const noexcept
    {
        return math::Abs(s_[0]) <= kSilenceThreshold && math::Abs(s_[1]) <= kSilenceThreshold &&
               math::Abs(d_[0]) <= kSilenceThreshold && math::Abs(d_[1]) <= kSilenceThreshold;
    }

    std::uint64_t SampleCount() const noexcept { return sampleCount_; }
    double SampleRate() const noexcept { return sampleRate_; }
    math::Double2 TargetFrequenciesHz() const noexcept { return targetFreqHz_; }
    math::Double2 NormalizedFrequencies() const noexcept { return normFreq_; }

private:
    void UpdateCoefficientsFromHz() noexcept
    {
        if (sampleRate_ >= 1.0e-300)
        {
            const double invFs = 1.0 / sampleRate_;
            const double r0 = targetFreqHz_[0] * invFs;
            const double r1 = targetFreqHz_[1] * invFs;
            normFreq_ = math::Double2::Of(
                math::IsFinite(r0) ? (r0 - math::Round(r0)) : 0.0,
                math::IsFinite(r1) ? (r1 - math::Round(r1)) : 0.0);
        }
        else
        {
            normFreq_ = math::Double2::Splat(0.0);
        }
        UpdateTrig();
    }

    void UpdateTrig() noexcept
    {
        double sig0 = 1.0, k0 = 0.0, s0 = 0.0;
        double sig1 = 1.0, k1 = 0.0, s1 = 0.0;
        detail::ComputeReinschGoertzelCoeffs(normFreq_[0], sig0, k0, s0);
        detail::ComputeReinschGoertzelCoeffs(normFreq_[1], sig1, k1, s1);
        sigma_ = math::Double2::Of(sig0, sig1);
        k_ = math::Double2::Of(k0, k1);
        sinW_ = math::Double2::Of(s0, s1);
    }

    double sampleRate_ = 0.0;
    math::Double2 targetFreqHz_ = math::Double2::Splat(0.0);
    math::Double2 normFreq_ = math::Double2::Splat(0.0);
    math::Double2 sigma_ = math::Double2::Splat(1.0);
    math::Double2 k_ = math::Double2::Splat(0.0);
    math::Double2 sinW_ = math::Double2::Splat(0.0);
    math::Double2 s_ = math::Double2::Splat(0.0);
    math::Double2 d_ = math::Double2::Splat(0.0);
    std::uint64_t sampleCount_ = 0;
    bool hasTargetHz_ = false;
};

static_assert(alignof(GoertzelDetectorPair) <= 8,
              "GoertzelDetectorPair alignment must stay <= 8 bytes for Rack heap");

} // namespace protocodus::dsp::spectral
