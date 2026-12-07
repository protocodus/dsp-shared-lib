#pragma once

// Band-limited step and slope-discontinuity antialiasing primitives:
//   - PolyBlep / PolyBlamp: 2-sample analytic polynomial step and corner
//     corrections for phase-wrapping oscillators (Ceres).
//   - EdgeLevel: minimum-phase 3-tap FIR compensator for sinc^2(f/fs) droop
//     caused by 2-sample PolyBlep / PolyBlamp (Ceres).
//   - PolyBlep4: 4-point integrated 3rd-order Lagrange BLEP residual over
//     distance in [0, 2) samples (YouKnow BBD / Gabrielli-D'Angelo-Squartini).
//   - SincStepBuffer<HalfWidth, Phases>: fixed-ring Kaiser-windowed sinc
//     step integrator for arbitrary sub-sample step trains (Reboot).
//
// Zero cmath/cstring/vector, alignof <= 8.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"

#include <array>
#include <cstddef>

namespace protocodus::dsp::oscillators {

// Two-sample analytic PolyBLEP step residual for phase in [0, 1) and
// normalized frequency step in (0, 0.5). Add to a rising +1 step; subtract
// for a falling -1 step.
template <typename T = double>
inline T PolyBlep(T phase, T step) noexcept
{
    if (phase < step)
    {
        const T t = phase / step;
        return T(2) * t - t * t - T(1);
    }
    if (phase > T(1) - step)
    {
        const T t = (phase - T(1)) / step;
        return t * t + T(2) * t + T(1);
    }
    return T(0);
}

// Two-sample analytic PolyBLAMP corner residual for phase in [0, 1) and
// normalized frequency step in (0, 0.5). Scales by the normalized slope change
// (d_after - d_before) / step.
template <typename T = double>
inline T PolyBlamp(T phase, T step) noexcept
{
    if (phase < step)
    {
        const T t = T(1) - phase / step;
        return step * t * t * t / T(3);
    }
    if (phase > T(1) - step)
    {
        const T t = T(1) + (phase - T(1)) / step;
        return step * t * t * t / T(3);
    }
    return T(0);
}

// Minimum-phase 3-tap FIR compensator for 2-sample PolyBLEP/PolyBLAMP
// sinc^2(f/fs) high-frequency roll-off: minimum-phase factorization of
// (-1/8, 5/4, -1/8) = 1 + 0.5 * sin^2(pi*f/fs), within 0.25 dB of 1/sinc^2
// up to 0.27*fs with exact unity DC gain.
struct EdgeLevel
{
    // estimate: minimum-phase root 5 - sqrt(24) of (-1/8, 5/4, -1/8) (Ceres).
    static constexpr double kZero = 0.10102051443364381;

    double x1 = 0.0;
    double x2 = 0.0;

    void Reset() noexcept
    {
        x1 = 0.0;
        x2 = 0.0;
    }

    double Process(double x) noexcept
    {
        const double y = x / (8.0 * kZero) - 0.25 * x1 + (kZero / 8.0) * x2;
        x2 = x1;
        x1 = x;
        return y;
    }
};

// Integrated 3rd-order Lagrange (4-point) BLEP residual over distanceInSamples
// in [0, 2) (Gabrielli, D'Angelo & Squartini; YouKnow BBD).
inline double PolyBlep4(double distanceInSamples) noexcept
{
    if (!(distanceInSamples >= 0.0) || distanceInSamples >= 2.0)
        return 0.0;
    const double d = distanceInSamples;
    if (d < 1.0)
        return ((((0.125 * d - 1.0 / 3.0) * d - 0.25) * d + 1.0) * d - 0.5);
    return ((((-1.0 / 24.0 * d + 1.0 / 3.0) * d - 11.0 / 12.0) * d + 1.0) * d - 1.0 / 3.0);
}

namespace detail {

constexpr std::size_t NextPowerOfTwo(std::size_t v) noexcept
{
    std::size_t p = 8;
    while (p < v)
        p <<= 1;
    return p;
}

} // namespace detail

// Fixed-ring Kaiser-windowed sinc step integrator: accumulates band-limited
// step deltas at arbitrary sub-sample offsets into a circular difference
// buffer and integrates out a drift-free band-limited staircase signal with
// exact group delay HalfWidth samples.
template <std::size_t HalfWidth = 16, std::size_t Phases = 256>
class SincStepBuffer
{
    static_assert(HalfWidth >= 4, "HalfWidth must be >= 4");
    static_assert(Phases >= 4, "Phases must be >= 4");

public:
    static constexpr std::size_t kHalfWidth = HalfWidth;
    static constexpr std::size_t kTaps = 2 * HalfWidth + 1;
    static constexpr std::size_t kDelay = HalfWidth;
    static constexpr std::size_t kPhases = Phases;
    static constexpr std::size_t kRingSize = detail::NextPowerOfTwo(kTaps + 64);
    static constexpr std::size_t kMask = kRingSize - 1;

    explicit SincStepBuffer(double beta = 10.0) noexcept { Prepare(beta); }

    void Prepare(double beta = 10.0) noexcept
    {
        const double norm = BesselI0(beta);
        const double half = static_cast<double>(HalfWidth);
        for (std::size_t p = 0; p <= Phases; ++p)
        {
            const double frac = static_cast<double>(p) / static_cast<double>(Phases);
            double sum = 0.0;
            for (std::size_t k = 0; k < kTaps; ++k)
            {
                const double x = static_cast<double>(static_cast<std::ptrdiff_t>(k) - static_cast<std::ptrdiff_t>(HalfWidth))
                               - frac;
                const double r = x / half;
                const double r2 = r * r;
                const double window = r2 >= 1.0 ? 0.0 : BesselI0(beta * math::Sqrt(1.0 - r2)) / norm;
                const double sinc = math::Abs(x) < 1.0e-12 ? 1.0 : math::SinTurns(0.5 * x) / (math::kPi * x);
                const double coeff = sinc * window;
                table_[p][k] = coeff;
                sum += coeff;
            }
            const double invSum = sum != 0.0 ? (1.0 / sum) : 1.0;
            for (std::size_t k = 0; k < kTaps; ++k)
                table_[p][k] *= invSum;
        }
        Reset();
    }

    void Reset(double initialLevel = 0.0) noexcept
    {
        diff_.fill(0.0);
        sum_ = initialLevel;
        cursor_ = 0;
    }

    // Adds a step of magnitude `delta` at `sampleOffset` samples from the current
    // sample (0 <= sampleOffset < kRingSize - kTaps).
    void AddStep(double sampleOffset, double delta) noexcept
    {
        if (delta == 0.0 || !math::IsFinite(sampleOffset) || !math::IsFinite(delta))
            return;
        const double maxOffset = static_cast<double>(kRingSize - kTaps - 1);
        const double clamped = math::Clamp(sampleOffset, 0.0, maxOffset);
        const std::size_t whole = static_cast<std::size_t>(clamped);
        const double frac = clamped - static_cast<double>(whole);

        const double scaled = frac * static_cast<double>(Phases);
        const std::size_t phase = math::Min(static_cast<std::size_t>(scaled), Phases - 1);
        const double blend = scaled - static_cast<double>(phase);
        const double wA = 1.0 - blend;

        const double* rowA = table_[phase].data();
        const double* rowB = table_[phase + 1].data();
        const std::size_t base = cursor_ + whole;
        for (std::size_t k = 0; k < kTaps; ++k)
        {
            const double coeff = wA * rowA[k] + blend * rowB[k];
            diff_[(base + k) & kMask] += delta * coeff;
        }
    }

    // Integrates and pops the next band-limited sample from the ring.
    double ProcessSample() noexcept
    {
        sum_ += diff_[cursor_];
        diff_[cursor_] = 0.0;
        cursor_ = (cursor_ + 1) & kMask;
        return sum_;
    }

    // Integrates `frames` samples into `out` (overwriting `out[i]`).
    void Read(double* out, std::size_t frames) noexcept
    {
        if (out == nullptr)
            return;
        for (std::size_t i = 0; i < frames; ++i)
            out[i] = ProcessSample();
    }

    // Pops the next band-limited impulse delta without integrating into sum_.
    double ProcessDelta() noexcept
    {
        const double d = diff_[cursor_];
        diff_[cursor_] = 0.0;
        cursor_ = (cursor_ + 1) & kMask;
        return d;
    }

    double CurrentLevel() const noexcept { return sum_; }

private:
    static double BesselI0(double x) noexcept
    {
        double term = 1.0;
        double sum = 1.0;
        for (int k = 1; k < 40; ++k)
        {
            const double halfXOverK = x / (2.0 * static_cast<double>(k));
            term *= halfXOverK * halfXOverK;
            sum += term;
            if (term < sum * 1.0e-16)
                break;
        }
        return sum;
    }

    std::array<std::array<double, kTaps>, Phases + 1> table_ {};
    std::array<double, kRingSize> diff_ {};
    double sum_ = 0.0;
    std::size_t cursor_ = 0;
};

} // namespace protocodus::dsp::oscillators
