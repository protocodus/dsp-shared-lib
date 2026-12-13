#pragma once

// A resistive contact on both planes of a bidirectional velocity waveguide.
// Place at control rate. The model chooses when to ramp the force, when to
// correct the tuning and where in the sample loop to scatter the two rails.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/Complex.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <array>
#include <cstddef>
#include <limits>

namespace protocodus::dsp::filters {

struct WaveguideDamper
{
    double metres = 0.0;     // Distance from the bridge
    double resistance = 0.0; // kg/s
    double width = 0.0;      // Metres, zero for a point contact
    int position = 0;
    int count = 1;
    float absorption = 0.0f;
    float targetAbsorption = 0.0f;
    float absorptionStep = 0.0f;
    int absorptionRamp = 0;
    float next = 0.0f; // Fraction of a point contact on the following sample

    // Set the footprint and return the desired absorption. Repositioning
    // alone leaves the live gain and any in-flight ramp untouched. Use finite
    // physical values and a last usable position within the rail, in samples.
    [[nodiscard]] float Place(double samplesPerMetre, double lastUsable, double impedance,
                              double fundamental, double sampleRate) noexcept
    {
        next = 0.0f;
        // An unprepared guide has no physical contact. Keep a safe point
        // footprint while a caller ramps any old absorption down to zero.
        if (!math::IsFinite(lastUsable) || lastUsable > std::numeric_limits<int>::max() - 1
            || !(samplesPerMetre > 0.0 && impedance > 0.0 && fundamental > 0.0 && sampleRate > 0.0)
            || !math::IsFinite(metres * samplesPerMetre) || !math::IsFinite(width * samplesPerMetre)
            || !math::IsFinite(resistance) || !math::IsFinite(fundamental) || !math::IsFinite(sampleRate))
        {
            position = count = 1;
            return 0.0f;
        }
        const double usable = math::Max(1.0, lastUsable);
        const int last = static_cast<int>(usable);
        const double at = math::Clamp(metres * samplesPerMetre, 1.0, usable);
        const double span = width * samplesPerMetre;
        count = static_cast<int>(math::Lround(math::Clamp(span, 1.0, static_cast<double>(last))));
        const double kd = 2.0 * math::kPi * 2.0 * fundamental / sampleRate;
        if (count > 1)
        {
            position = math::Clamp(static_cast<int>(math::Lround(at - 0.5 * (count - 1))), 1, last - count + 1);
            // Share the resistance over the footprint. Near the saddle a
            // light contact dissipates energy as sin^2(kx). Match the mean
            // over the actual span at the second partial to suppress grid
            // dependence as pitch and sample rate change.
            double r = resistance / (impedance * count);
            const double from = at - 0.5 * span;
            if (kd * math::Max(from + span, static_cast<double>(position + count - 1)) < 0.5 * math::kPi)
            {
                const double spread = 0.5 - (math::Sin(2.0 * kd * (from + span))
                                           - math::Sin(2.0 * kd * from)) / (4.0 * kd * span);
                double sampled = 0.0;
                for (int i = 0; i < count; ++i)
                {
                    const double v = math::Sin(kd * (position + i));
                    sampled += v * v / count;
                }
                r *= sampled > 0.0 ? spread / sampled : 1.0;
            }
            return static_cast<float>(r / (2.0 + r));
        }

        // The short stretch behind a near-saddle contact acts as a spring
        // in parallel with the dashpot. Match its loss at the rounded point
        // on the lighter root. Heavy contacts stay on that grid point.
        position = static_cast<int>(math::Lround(at));
        double r = resistance / impedance;
        if (kd * math::Max(at, static_cast<double>(position)) < 0.5 * math::kPi)
        {
            if (!(r > 0.0)) return 0.0f;
            const double spring = 1.0 / math::Tan(kd * at);
            if (r * r < 1.0 + spring * spring)
            {
                const double rounded = 1.0 / math::Tan(kd * position);
                const double loss = 4.0 * r / ((1.0 + r) * (1.0 + r) + spring * spring);
                const double b = 4.0 - 2.0 * loss;
                const double disc = b * b - 4.0 * loss * loss * (1.0 + rounded * rounded);
                r = disc <= 0.0 ? math::Sqrt(1.0 + rounded * rounded)
                                : (b - math::Sqrt(disc)) / (2.0 * loss);
            }
        }
        else
        {
            position = static_cast<int>(at);
            next = static_cast<float>(at - position);
        }
        // A harmonic touch reads and loads the same two points with weights
        // w. The midpoint velocity changes by (w dot w) F/(2Z). Solving
        // F = R v keeps the effective resistance independent of the grid.
        const double nearWeight = 1.0 - static_cast<double>(next);
        const double share = nearWeight * nearWeight + static_cast<double>(next) * next;
        return r > 0.0 ? static_cast<float>(r / (2.0 + r * share)) : 0.0f;
    }

    void SetTarget(float target, int samples = 0) noexcept
    {
        targetAbsorption = target;
        absorptionRamp = math::Max(0, samples);
        if (absorptionRamp == 0)
        {
            absorption = target;
            absorptionStep = 0.0f;
        }
        else
            absorptionStep = (target - absorption) / static_cast<float>(absorptionRamp);
    }

    void Advance() noexcept
    {
        if (absorptionRamp <= 0) return;
        absorption += absorptionStep;
        if (--absorptionRamp == 0)
            absorption = targetAbsorption;
    }

    // Signed loop delay correction in samples. Choose the current
    // or target absorption according to the host's delay smoothing policy.
    double PhaseDelay(double omega, float amount) const noexcept
    {
        if (amount <= 0.0f || next > 0.0f || omega <= 0.0)
            return 0.0;
        const int last = position + count - 1;
        // Only within the bridge fifth of the speaking length is the
        // phase advance in [0, 0.4 pi) with no wrap.
        if (2.0 * omega * last >= 0.4 * math::kPi)
            return 0.0;
        // Solve the waveguide's damped fundamental pole z = exp(-sigma + j omega)
        // where |z^-T * Gamma(z) / Gamma_undamped(z)| = 1, then take the phase
        // advance at that true damped pole rather than on the unit circle.
        const double a = static_cast<double>(amount);
        const double period = 2.0 * math::kPi / omega;
        const double maxSigma = 0.5 * omega;
        double sigma = 0.0;
        double phase = 0.0;
        for (int iter = 0; iter < 8; ++iter)
        {
            const math::Complex step
                = math::Exp(math::Complex(2.0 * sigma, -2.0 * omega));
            math::Complex gamma = -math::Exp(
                math::Complex(2.0 * sigma * position, -2.0 * omega * position));
            bool valid = true;
            for (int i = 0; i < count; ++i)
            {
                if (i > 0)
                    gamma *= step;
                const math::Complex denom = 1.0 + a * gamma;
                if (math::Norm(denom) <= 1e-18)
                {
                    valid = false;
                    break;
                }
                gamma = ((1.0 - 2.0 * a) * gamma - a) / denom;
            }
            if (!valid)
                break;
            const math::Complex undamped
                = -math::Exp(math::Complex(2.0 * sigma * last, -2.0 * omega * last));
            const math::Complex ratio = gamma / undamped;
            const double mag = math::Abs(ratio);
            const double nextPhase = math::Arg(ratio);
            if (!(mag > 1e-12) || !math::IsFinite(nextPhase))
                break;
            phase = nextPhase;
            const double loopSamples = period + phase / omega;
            if (!(loopSamples > 0.0))
                break;
            const double nextSigma = math::Clamp(-math::Log(mag) / loopSamples, 0.0, maxSigma);
            if (math::Abs(nextSigma - sigma) < 1e-11)
                break;
            sigma = nextSigma;
        }
        return math::Clamp(-phase / omega, -2.0 * static_cast<double>(last), 0.0);
    }

    // Two orthogonal planes, each with a separate right- and left-going
    // circular rail. The origins are the ring indices at the bridge.
    template <std::size_t Size>
    void Scatter(int rightOrigin, int leftOrigin,
                 std::array<float, Size>& rightA, std::array<float, Size>& leftA,
                 std::array<float, Size>& rightB, std::array<float, Size>& leftB) const noexcept
    {
        static_assert(Size >= 2 && (Size & (Size - 1)) == 0, "power-of-two rails required");
        constexpr int mask = static_cast<int>(Size - 1);
        if (absorption == 0.0f) return;
        const int r = (rightOrigin - position) & mask;
        const int l = (leftOrigin + position) & mask;
        if (next > 0.0f)
        {
            // Collocate the read and force so a node at the contact is lossless.
            const auto r0 = static_cast<std::size_t>(r);
            const auto l0 = static_cast<std::size_t>(l);
            const auto r1 = static_cast<std::size_t>((r - 1) & mask);
            const auto l1 = static_cast<std::size_t>((l + 1) & mask);
            const auto a = Pair::Splat(1.0f - next);
            const auto b = Pair::Splat(next);
            const auto v0 = Pair::Of(rightA[r0], rightB[r0]) + Pair::Of(leftA[l0], leftB[l0]);
            const auto v1 = Pair::Of(rightA[r1], rightB[r1]) + Pair::Of(leftA[l1], leftB[l1]);
            const auto force = Pair::Splat(absorption) * (a * v0 + b * v1);
            Apply(rightA[r0], leftA[l0], rightB[r0], leftB[l0], a * force);
            Apply(rightA[r1], leftA[l1], rightB[r1], leftB[l1], b * force);
            return;
        }
        if (r >= count - 1 && l <= mask - (count - 1))
        {
            Span(rightA.data() + r, leftA.data() + l, rightB.data() + r, leftB.data() + l,
                 count, absorption);
            return;
        }
        for (int i = 0; i < count; ++i)
        {
            const auto ri = static_cast<std::size_t>((r - i) & mask);
            const auto li = static_cast<std::size_t>((l + i) & mask);
            const auto v = Pair::Of(rightA[ri], rightB[ri]) + Pair::Of(leftA[li], leftB[li]);
            Apply(rightA[ri], leftA[li], rightB[ri], leftB[li], Pair::Splat(absorption) * v);
        }
    }

private:
    using Pair = math::Float2Fast;

    static void Apply(float& rightA, float& leftA, float& rightB, float& leftB, Pair force) noexcept
    {
        rightA -= force[0];
        rightB -= force[1];
        leftA -= force[0];
        leftB -= force[1];
    }

    // Opposite strides on disjoint rails allow independent points to run
    // in parallel. There is no horizontal reduction across contacts.
    static void Span(float* __restrict rightA, float* __restrict leftA,
                     float* __restrict rightB, float* __restrict leftB,
                     int length, float gain) noexcept
    {
        using Four = math::Float4;
        const auto reverse = [](Four x) { return Four::Of(x[3], x[2], x[1], x[0]); };
        const auto scatterFour = [&](float* right, float* left) {
            const auto r = reverse(Four::Load(right - 3));
            const auto l = Four::Load(left);
            const auto force = Four::Splat(gain) * (r + l);
            reverse(r - force).Store(right - 3);
            (l - force).Store(left);
        };
        int i = 0;
        for (; i <= length - 4; i += 4)
        {
            scatterFour(rightA - i, leftA + i);
            scatterFour(rightB - i, leftB + i);
        }
        const auto scale = Pair::Splat(gain);
        for (; i < length; ++i)
        {
            const auto v = Pair::Of(rightA[-i], rightB[-i]) + Pair::Of(leftA[i], leftB[i]);
            Apply(rightA[-i], leftA[i], rightB[-i], leftB[i], scale * v);
        }
    }
};

} // namespace protocodus::dsp::filters
