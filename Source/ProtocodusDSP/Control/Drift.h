#pragma once

// Smooth aperiodic control-rate drift & modulation generators (zero allocation,
// zero libm, alignof <= 8):
// - OuProcess & LeakyIntegral: Gillespie's exact rate-independent Ornstein-
//   Uhlenbeck process and its leaky integral (from Tape/TapeTransport.h).
// - UnitDrift2 & PhysiologicalTremor: 2-pole CascadeVariance-normalized unit-RMS
//   smooth drift and bandpass variance-normalized tremor (from Respira's Life.h).
// - Wander & WanderPair: deterministic xorshift32 sample-and-hold 2-pole smooth
//   modulators in scalar and Double2 lanes (from Remit's Blocks.h).
// - CubicSplineDrift: C^2 non-overshooting 3-axis uniform cubic B-spline
//   modulator with cascaded 20 ms rate smoothing (from Binaurel's SpatialVariation).

#include "ProtocodusDSP/Filters/Biquad.h"
#include "ProtocodusDSP/Filters/OnePole.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Random.h"
#include "ProtocodusDSP/Math/RandomBits.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace protocodus::dsp::control {

// An Ornstein-Uhlenbeck process stepped by a fixed interval T with Gillespie's
// exact update, so its statistics do not depend on the interval:
//
//   e <- e exp(-T / tau) + sigma sqrt(1 - exp(-2 T / tau)) N(0, 1)
//
// Stationary standard deviation is sigma; correlation time tau = 1 / (2 pi cornerHz).
struct OuProcess
{
    double value = 0.0;
    double decay = 0.0;
    double diffusion = 1.0;
    double tau = 1.0;

    void Prepare(double intervalSeconds, double cornerHz) noexcept
    {
        tau = 1.0 / (math::kTwoPi * math::Max(1.0e-3, cornerHz));
        decay = math::Exp(-intervalSeconds / tau);
        diffusion = math::Sqrt(-math::Expm1(-2.0 * intervalSeconds / tau));
    }

    void Reset() noexcept { value = 0.0; }

    double Next(double sigma, math::Random& rng) noexcept
    {
        value = math::FlushTiny(value * decay + sigma * diffusion * rng.Gaussian(), 1.0e-30);
        return value;
    }
};

// The leaky integral of a deviation signal:
//
//   d <- d exp(-T / T_l) + T_l (1 - exp(-T / T_l)) e
//
// Driven by an OuProcess of deviation sigma and correlation time tau, its
// stationary deviation is sigma * T_l * sqrt(tau / (tau + T_l)).
struct LeakyIntegral
{
    double value = 0.0;
    double decay = 0.0;
    double gain = 0.0;
    double leakSeconds = 1.0;

    void Prepare(double intervalSeconds, double leakCornerHz) noexcept
    {
        leakSeconds = 1.0 / (math::kTwoPi * math::Max(1.0e-3, leakCornerHz));
        decay = math::Exp(-intervalSeconds / leakSeconds);
        gain = -leakSeconds * math::Expm1(-intervalSeconds / leakSeconds);
    }

    void Reset() noexcept { value = 0.0; }

    double Next(double e) noexcept
    {
        value = math::FlushTiny(value * decay + gain * e, 1.0e-30);
        return value;
    }

    double StationarySigma(double sigma, double tau) const noexcept
    {
        return sigma * leakSeconds * math::Sqrt(tau / (tau + leakSeconds));
    }
};

// Two-pole CascadeVariance-normalized smooth drift with unit RMS for
// unit-variance white noise input (optional symmetric clamp, default +-1.5).
struct UnitDrift2
{
    double a = 0.0;
    double b = 0.0;
    double step = 0.0;
    double scale = 0.0;

    void Prepare(double cornerHz, double controlRate) noexcept
    {
        if (!(controlRate > 0.0) || !(cornerHz > 0.0))
        {
            step = 0.0;
            scale = 0.0;
            return;
        }
        step = 1.0 - math::Exp(-math::kTwoPi * cornerHz / controlRate);
        const double var = filters::CascadeVariance(step);
        scale = var > 0.0 ? 1.0 / math::Sqrt(var) : 0.0;
    }

    void Reset() noexcept
    {
        a = 0.0;
        b = 0.0;
    }

    double Process(double unitWhiteDraw, double clampLimit = 1.5) noexcept
    {
        a = math::FlushDenormal(a + step * (unitWhiteDraw - a));
        b = math::FlushDenormal(b + step * (a - b));
        const double out = b * scale;
        return clampLimit > 0.0 ? math::Clamp(out, -clampLimit, clampLimit) : out;
    }
};

// Zero-DC bandpass variance-normalized physiological tremor (unit RMS for
// unit-variance white input: variance of b0*(1 - z^-2)/(1 + a1 z^-1 + a2 z^-2)
// is 2 * b0^2 / (1 - a2), so scale = sqrt((1 - a2) * 0.5) / b0).
struct PhysiologicalTremor
{
    filters::Biquad filter {};
    double scale = 0.0;

    void Prepare(double centerHz, double q, double controlRate) noexcept
    {
        if (!(controlRate > 0.0) || !(centerHz > 0.0) || !(q > 0.0))
        {
            filter.SetCoefficients({});
            scale = 0.0;
            return;
        }
        filter.SetCoefficients(filters::Design(
            filters::Shape::BandPass, centerHz, q, 0.0, controlRate));
        const double denom = 1.0 - filter.a2;
        scale = (denom > 0.0 && filter.b0 > 0.0)
            ? (math::Sqrt(denom * 0.5) / filter.b0)
            : 0.0;
    }

    void Reset() noexcept { filter.Clear(); }

    double Process(double unitWhiteDraw, double clampLimit = 1.5) noexcept
    {
        const double out = filter.Process(unitWhiteDraw) * scale;
        return clampLimit > 0.0 ? math::Clamp(out, -clampLimit, clampLimit) : out;
    }
};

// Deterministic xorshift32 smooth 2-pole random modulator (~[-1, +1]).
class Wander
{
public:
    void Init(std::uint32_t seed, int hold, double coefficient) noexcept
    {
        seed_ = seed ? seed : 1u;
        hold_ = hold > 1 ? hold : 1;
        k_ = coefficient;
        Reset();
    }

    void Reset() noexcept
    {
        state_ = seed_;
        count_ = 0;
        target_ = a_ = b_ = 0.0;
    }

    double Next() noexcept
    {
        if (--count_ <= 0)
        {
            count_ = hold_;
            state_ = math::XorShift32(state_);
            const double u = static_cast<double>(state_) * (2.0 / 4294967296.0) - 1.0;
            target_ = 1.7 * u;
        }
        a_ += k_ * (target_ - a_);
        b_ += k_ * (a_ - b_);
        return b_;
    }

    int Count() const noexcept { return count_; }
    void AdvanceCount(int n) noexcept { count_ -= n; }

    double NextNoReload() noexcept
    {
        a_ += k_ * (target_ - a_);
        b_ += k_ * (a_ - b_);
        return b_;
    }

private:
    std::uint32_t seed_ = 1u;
    std::uint32_t state_ = 1u;
    int hold_ = 1;
    int count_ = 0;
    double k_ = 0.0;
    double target_ = 0.0;
    double a_ = 0.0;
    double b_ = 0.0;
};

// Paired Double2 non-periodic 2-pole random modulator matching two independent
// Wander lanes bit-for-bit on their RNG trajectories (alignof <= 8).
class WanderPair
{
public:
    void Init(std::uint32_t seed0, int hold0, double coeff0,
              std::uint32_t seed1, int hold1, double coeff1) noexcept
    {
        seed_[0] = seed0 ? seed0 : 1u;
        seed_[1] = seed1 ? seed1 : 1u;
        hold_[0] = hold0 > 1 ? hold0 : 1;
        hold_[1] = hold1 > 1 ? hold1 : 1;
        k_ = math::Double2::Of(coeff0, coeff1);
        Reset();
    }

    void Reset() noexcept
    {
        state_[0] = seed_[0];
        state_[1] = seed_[1];
        count_[0] = count_[1] = 0;
        target_ = a_ = b_ = math::Double2::Splat(0.0);
    }

    math::Double2 Next() noexcept
    {
        double t0 = target_[0], t1 = target_[1];
        bool updated = false;
        if (--count_[0] <= 0)
        {
            count_[0] = hold_[0];
            state_[0] = math::XorShift32(state_[0]);
            t0 = 1.7 * (static_cast<double>(state_[0]) * (2.0 / 4294967296.0) - 1.0);
            updated = true;
        }
        if (--count_[1] <= 0)
        {
            count_[1] = hold_[1];
            state_[1] = math::XorShift32(state_[1]);
            t1 = 1.7 * (static_cast<double>(state_[1]) * (2.0 / 4294967296.0) - 1.0);
            updated = true;
        }
        if (updated)
            target_ = math::Double2::Of(t0, t1);
        a_ = math::MulAdd(a_, k_, target_ - a_);
        b_ = math::MulAdd(b_, k_, a_ - b_);
        return b_;
    }

    int Count0() const noexcept { return count_[0]; }
    int Count1() const noexcept { return count_[1]; }
    void AdvanceCounts(int n) noexcept
    {
        count_[0] -= n;
        count_[1] -= n;
    }

    math::Double2 NextNoReload() noexcept
    {
        a_ = math::MulAdd(a_, k_, target_ - a_);
        b_ = math::MulAdd(b_, k_, a_ - b_);
        return b_;
    }

private:
    std::uint32_t seed_[2] = { 1u, 1u };
    std::uint32_t state_[2] = { 1u, 1u };
    int hold_[2] = { 1, 1 };
    int count_[2] = { 0, 0 };
    math::Double2 k_ = math::Double2::Splat(0.0);
    math::Double2 target_ = math::Double2::Splat(0.0);
    math::Double2 a_ = math::Double2::Splat(0.0);
    math::Double2 b_ = math::Double2::Splat(0.0);
};

// C^2 non-overshooting 3-axis uniform cubic B-spline control modulator on one
// phase clock. Each axis is a convex combination of four knots in [-1, 1), so
// values strictly remain in [-1, 1] with continuous value, 1st, and 2nd phase
// derivatives across wraps. Rate changes pass through two cascaded 20 ms
// one-pole smoothers. Block-size invariant.
template <std::size_t Streams = 3>
class CubicSplineDriftT
{
    static_assert(Streams >= 1, "CubicSplineDriftT requires Streams >= 1");

public:
    explicit CubicSplineDriftT(double sampleRate = 48000.0) noexcept
    {
        Prepare(sampleRate);
    }

    void Prepare(double sampleRate) noexcept
    {
        if (!math::IsFinite(sampleRate) || sampleRate < 1.0)
            sampleRate = 48000.0;
        inverseSampleRate_ = 1.0 / sampleRate;
        smoothing_ = 1.0 - math::Exp(-inverseSampleRate_ / 0.020);
        Reset(seed_);
    }

    // Retain target rate and current seed, clear phase, snap rate smoothing,
    // and regenerate the initial four knots.
    void Reset() noexcept
    {
        Reset(seed_);
    }

    // Retain target rate, clear phase, snap rate smoothing, and regenerate the
    // initial four knots for `seed`.
    void Reset(unsigned seed) noexcept
    {
        SeedGenerators(seed);
        phase_ = 0.0;
        leadRate_ = targetRate_;
        rate_ = targetRate_;
        for (std::size_t stream = 0; stream < Streams; ++stream)
            for (float& point : points_[stream])
                point = NextPoint(stream);
    }

    // Preserve current knots and phase; reasserting the same seed is a no-op.
    void SetSeed(unsigned seed) noexcept
    {
        if (seed != seed_)
            SeedGenerators(seed);
    }

    // Segment rate in Hz, clamped to [0.02, 2.0]. Non-finite values select 0.2 Hz.
    void SetRate(double hz) noexcept
    {
        if (!math::IsFinite(hz))
            hz = 0.2;
        targetRate_ = math::Clamp(hz, 0.02, 2.0);
    }

    // Advance in sample order (splitting calls yields identical trajectories).
    void Advance(std::size_t frames) noexcept
    {
        for (std::size_t frame = 0; frame < frames; ++frame)
        {
            leadRate_ += smoothing_ * (targetRate_ - leadRate_);
            rate_ += smoothing_ * (leadRate_ - rate_);
            phase_ += rate_ * inverseSampleRate_;
            while (phase_ >= 1.0)
            {
                phase_ -= 1.0;
                for (std::size_t stream = 0; stream < Streams; ++stream)
                {
                    auto& point = points_[stream];
                    point[0] = point[1];
                    point[1] = point[2];
                    point[2] = point[3];
                    point[3] = NextPoint(stream);
                }
            }
        }
    }

    // Evaluate all axes without advancing state.
    std::array<float, Streams> Value() const noexcept
    {
        const double t = phase_;
        const double u = 1.0 - t;
        const double t2 = t * t;
        const double t3 = t2 * t;
        const std::array<double, 4> weights { {
            u * u * u / 6.0,
            (4.0 - 6.0 * t2 + 3.0 * t3) / 6.0,
            (1.0 + 3.0 * t + 3.0 * t2 - 3.0 * t3) / 6.0,
            t3 / 6.0
        } };
        std::array<float, Streams> result {};
        for (std::size_t stream = 0; stream < Streams; ++stream)
        {
            double sample = 0.0;
            for (std::size_t point = 0; point < 4; ++point)
                sample += weights[point] * static_cast<double>(points_[stream][point]);
            result[stream] = static_cast<float>(sample);
        }
        return result;
    }

private:
    void SeedGenerators(unsigned seed) noexcept
    {
        seed_ = seed;
        for (std::size_t stream = 0; stream < Streams; ++stream)
        {
            std::uint32_t x = static_cast<std::uint32_t>(seed)
                            + 0x9e3779b9u * static_cast<std::uint32_t>(stream + 1);
            x = (x ^ (x >> 16)) * 0x85ebca6bu;
            x = (x ^ (x >> 13)) * 0xc2b2ae35u;
            x ^= x >> 16;
            random_[stream] = x ? x : 0x6d2b79f5u;
        }
    }

    float NextPoint(std::size_t stream) noexcept
    {
        std::uint32_t& x = random_[stream];
        x = math::XorShift32(x);
        return static_cast<float>(x >> 8) * (1.0f / 8388608.0f) - 1.0f;
    }

    double inverseSampleRate_ = 1.0 / 48000.0;
    double smoothing_ = 0.0;
    double phase_ = 0.0;
    double leadRate_ = 0.2;
    double rate_ = 0.2;
    double targetRate_ = 0.2;
    unsigned seed_ = 42u;
    std::array<std::uint32_t, Streams> random_ {};
    std::array<std::array<float, 4>, Streams> points_ {};
};

using CubicSplineDrift = CubicSplineDriftT<3>;

} // namespace protocodus::dsp::control
