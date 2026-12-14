#pragma once

// Continuous-time one-pole pluck slip release and analytical O(N) stiff-string
// point-pluck bending profile.
//
// 1. `ReleasedTriangle` (from Acustra `PluckRelease.h`): exact analytical
//    periodic steady-state displacement S(t) of a unit-height triangle anchored
//    at zero at the bridge after the continuous one-pole slip ODE
//    `tau dy/dt + y = ideal_velocity(t)`, `S(t) = int_0^t y(u) du`.
// 2. `ReleasedStart`, `ReleasedPluck`, `ReleaseUnloading`, and
//    `ComputeReleaseUnloading` (from Aculyre `PluckRelease.h`): exact sample-
//    cell integrals of the periodic continuous-time one-pole slip wave and its
//    single-pass causal unloading transient.
// 3. `ApplyPointPluckBending` (from Aculyre `PickBendingProfile.h`): closed-
//    form O(N) analytical sigma = 0 periodic Laplace-kernel stiff-string static
//    compliance correction (`q_n / q_{n,flex} = 1 / (1 + B n^2)`, Woodhouse,
//    Acta Acustica 90 (2004), §3.1 [reported]).
//
// Header-only C++17, zero <cmath>/<cstring>/<vector>, no load-time globals,
// alignof <= 8, NaN/Inf-sanitized.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"

#include <array>
#include <cstddef>

namespace protocodus::dsp::pickups {

// Exact analytical periodic steady-state displacement of a unit-height triangle
// anchored at zero at the bridge (t = 0) with apex at `position * period`,
// after the continuous one-pole slip ODE:
//   tau dy/dt + y = ideal_velocity(t),   S(t) = \int_0^t y(u) du.
//
// In the bridge frame the ideal velocity wave is piecewise constant:
//   high =  1 / (position * period)        on [0, apex)
//   low  = -1 / ((1 - position) * period)  on [apex, period)
// with zero mean over [0, period). Evaluating S(t) directly in the bridge
// frame avoids any fractional-sample shift or linear interpolation, so high
// partials keep their exact continuous-time 1 / (1 + j omega tau) rolloff
// with zero grid-dependent treble cut, and tau -> 0 converges continuously to
// the exact unslipped triangle.
class ReleasedTriangle
{
public:
    ReleasedTriangle(double period, double position, double tau) noexcept
        : period_(math::IsFinite(period) ? math::Max(period, 1.0) : 1.0)
        , position_(math::IsFinite(position) ? math::Clamp(position, 0.01, 0.95) : 0.5)
        , tau_(math::IsFinite(tau) ? math::Max(tau, 0.0) : 0.0)
        , apex_(position_ * period_)
        , high_(1.0 / apex_)
        , low_(-1.0 / (period_ - apex_))
    {
        if (tau_ > 0.0)
        {
            const double negExpm1Period = -math::Expm1(-period_ / tau_);
            const double negExpm1Tail = -math::Expm1(-(period_ - apex_) / tau_);
            y0_ = negExpm1Period > 0.0
                ? high_ + (low_ - high_) * negExpm1Tail / negExpm1Period
                : 0.0;
            ya_ = high_ + (y0_ - high_) * math::Exp(-apex_ / tau_);
            sa_ = 1.0 + (y0_ - high_) * tau_ * (-math::Expm1(-apex_ / tau_));
        }
        else
        {
            y0_ = low_;
            ya_ = high_;
            sa_ = 1.0;
        }
    }

    [[nodiscard]] double InitialVelocity() const noexcept { return y0_; }
    [[nodiscard]] double ApexVelocity() const noexcept { return ya_; }
    [[nodiscard]] double Period() const noexcept { return period_; }
    [[nodiscard]] double Position() const noexcept { return position_; }
    [[nodiscard]] double Tau() const noexcept { return tau_; }

    // Evaluate S(t) for t in [0, period] (clamped & NaN-safe).
    [[nodiscard]] double AtTime(double t) const noexcept
    {
        if (!math::IsFinite(t))
            return 0.0;
        const double ct = math::Clamp(t, 0.0, period_);
        if (tau_ <= 0.0)
        {
            if (ct <= apex_)
                return ct * high_;
            return 1.0 + (ct - apex_) * low_;
        }
        if (ct <= apex_)
            return high_ * ct + (y0_ - high_) * tau_ * (-math::Expm1(-ct / tau_));
        const double dt = ct - apex_;
        return sa_ + low_ * dt + (ya_ - low_) * tau_ * (-math::Expm1(-dt / tau_));
    }

    // Evaluate S at arbitrary normalized phase (wrapped to [0, 1)).
    [[nodiscard]] double AtPhase(double phase) const noexcept
    {
        if (!math::IsFinite(phase))
            return 0.0;
        const double wrapped = phase - math::Floor(phase);
        return AtTime(wrapped * period_);
    }

private:
    double period_ = 1.0;
    double position_ = 0.5;
    double tau_ = 0.0;
    double apex_ = 0.5;
    double high_ = 2.0;
    double low_ = -2.0;
    double y0_ = 0.0;
    double ya_ = 0.0;
    double sa_ = 1.0;
};

// Periodic steady-state value at t = 0 of the continuous one-pole slip ODE
// driven by a symmetric two-level ideal wave (`high` on [0, x*P/2) and
// [(1 - x/2)*P, P), `low` in between).
[[nodiscard]] inline double ReleasedStart(double period, double position,
                                          double high, double low, double tau) noexcept
{
    if (!math::IsFinite(period) || !math::IsFinite(position) || !math::IsFinite(high)
        || !math::IsFinite(low) || !math::IsFinite(tau))
        return 0.0;
    if (!(tau > 0.0) || !(period > 0.0))
        return high;
    const double pos = math::Clamp(position, 0.0, 1.0);
    const double first = 0.5 * pos * period;
    const double second = period - first;
    const double denom = -math::Expm1(-period / tau);
    if (!(denom > 0.0))
        return high;
    return high + (low - high) * (-math::Expm1(-(second - first) / tau))
        * math::Exp(-first / tau) / denom;
}

// Cell integrals of the released triangular displacement's velocity wave.
// The ideal wave is `high` on [0, x*P/2) and [(1 - x/2)*P, P), and `low` in
// between. Integrates the periodic steady-state solution of the continuous
// one-pole ODE `tau dy/dt + y = ideal` over each sample cell [cell, min(cell+1, P))
// so the attack is completely independent of sample-grid phase.
//
// Time is in samples; each returned value is an integral over a unit cell
// (the final partial cell is zero-padded). Setup cost only.
template <std::size_t Capacity>
inline int ReleasedPluck(std::array<double, Capacity>& wave, double period, double position,
                         double high, double low, double tau) noexcept
{
    static_assert(Capacity >= 1, "ReleasedPluck requires Capacity >= 1");
    if (!math::IsFinite(period) || !math::IsFinite(position) || !math::IsFinite(high)
        || !math::IsFinite(low) || !math::IsFinite(tau))
    {
        wave[0] = 0.0;
        return 0;
    }
    period = math::Clamp(period, 1.0, static_cast<double>(Capacity));
    position = math::Clamp(position, 0.0, 1.0);
    tau = math::Max(tau, 0.0);

    const int count = math::Min(static_cast<int>(Capacity), math::CeilToInt(period));
    const double first = 0.5 * position * period;
    const double second = period - first;
    double state = ReleasedStart(period, position, high, low, tau);
    const double fullCell = tau > 0.0 ? -math::Expm1(-1.0 / tau) : 1.0;

    for (int cell = 0; cell < count; ++cell)
    {
        double time = static_cast<double>(cell);
        const double end = math::Min(static_cast<double>(cell) + 1.0, period);
        double integral = 0.0;
        while (time < end)
        {
            const bool middle = time >= first && time < second;
            const double target = middle ? low : high;
            const double boundary = time < first ? first : (middle ? second : period);
            const double next = math::Min(end, boundary);
            const double duration = next - time;
            if (tau > 0.0)
            {
                const double advance = duration == 1.0 ? fullCell : -math::Expm1(-duration / tau);
                integral += target * duration + (state - target) * tau * advance;
                state += (target - state) * advance;
            }
            else
            {
                integral += target * duration;
            }
            time = next;
        }
        wave[static_cast<std::size_t>(cell)] = integral;
    }
    return count;
}

namespace detail {

struct PointPluckStepCoefficients
{
    double stepU = 1.0;
    double stepTau = 1.0;
    double coeffA = 0.0;
    double coeffB = 0.0;
    double intHom = 0.0;
    double intA = 0.0;
    double intB = 0.0;
};

[[nodiscard]] inline PointPluckStepCoefficients MakePointPluckStepCoefficients(
    double duration, double lengthSamples, double tau) noexcept
{
    PointPluckStepCoefficients c;
    c.stepU = math::Exp(-duration / lengthSamples);
    const double intV = -lengthSamples * math::Expm1(-duration / lengthSamples);
    if (!(tau > 0.0))
    {
        c.intA = intV;
        c.intB = intV;
        return c;
    }

    c.stepTau = math::Exp(-duration / tau);
    c.intHom = tau * (-math::Expm1(-duration / tau));

    const double ratio = tau / lengthSamples;
    const double delta = (duration / tau) * (1.0 - ratio);
    if (math::Abs(delta) < 1.0e-4)
    {
        const double taylor = 1.0 + delta * (0.5 + delta * (1.0 / 6.0 + delta * (1.0 / 24.0 + delta / 120.0)));
        c.coeffA = (duration / tau) * c.stepTau * taylor;
    }
    else if (delta > 0.0)
    {
        c.coeffA = c.stepU * (-math::Expm1(-delta)) / (1.0 - ratio);
    }
    else
    {
        c.coeffA = c.stepTau * (-math::Expm1(delta)) / (ratio - 1.0);
    }

    c.coeffB = (-math::Expm1(-duration * (1.0 / lengthSamples + 1.0 / tau))) / (1.0 + ratio);
    c.intA = intV - tau * c.coeffA;
    c.intB = intV - tau * c.coeffB;
    return c;
}

} // namespace detail

// Static, pinned stiff string: q_n / q_{n,flex} = 1 / (1 + B n^2) at the same
// applied force (Woodhouse, Acta Acustica 90 (2004), §3.1 [reported]).
//
// In unit round-trip phase, the screening operator is (1 - w^2 d^2/dphase^2)^-1
// with w = sqrt(B) / (2 pi). For a point release (sigma = 0), the periodic
// screened Green response is the exact periodic Laplace kernel, so the bending
// correction v_bend = v_stiff - v_flex on each piecewise-constant interval
// [0, t1], [t1, t2], [t2, P] is a sum of two exponentials exp(-(t - a)/u) and
// exp(-(b - t)/u) with u = w P. Both the periodic steady-state one-pole offset
// y0 and the cell integrals evaluate in closed form in O(count) without
// substepping or erfc evaluation.
//
// Adds the bending correction in-place onto `wave[0..ceil(period)-1]` and
// returns the periodic steady-state offset y0 at t = 0 for ComputeReleaseUnloading.
template <std::size_t Capacity>
inline double ApplyPointPluckBending(std::array<double, Capacity>& wave, double period, double position,
                                     double high, double low, double tau, double inharmonicity) noexcept
{
    static_assert(Capacity >= 1, "ApplyPointPluckBending requires Capacity >= 1");
    if (!math::IsFinite(inharmonicity) || !(inharmonicity > 0.0)
        || !math::IsFinite(period) || !math::IsFinite(position)
        || !math::IsFinite(high) || !math::IsFinite(low) || !math::IsFinite(tau))
        return 0.0;

    const double width = math::Sqrt(inharmonicity) / math::kTwoPi;
    if (!(width > 0.0))
        return 0.0;

    period = math::Clamp(period, 1.0, static_cast<double>(Capacity));
    position = math::Clamp(position, 0.0, 1.0);
    tau = math::Max(tau, 0.0);

    const int count = math::Min(static_cast<int>(Capacity), math::CeilToInt(period));
    const double lengthSamples = width * period;
    const double t1 = 0.5 * position * period;
    const double t2 = period - t1;
    if (!(t1 > 0.0) || !(t2 > t1))
        return 0.0;

    const double denomPeriod = -math::Expm1(-period / lengthSamples);
    if (!(denomPeriod > 0.0))
        return 0.0;

    const double delta = high - low;
    const double invTwoD = 0.5 / denomPeriod;
    const double c0Minus = delta * invTwoD
        * (math::Exp(-t2 / lengthSamples) - math::Exp(-t1 / lengthSamples));
    const double c0Plus = -delta * invTwoD * (-math::Expm1(-(t2 - t1) / lengthSamples));
    const double c1 = delta * invTwoD * (-math::Expm1(-2.0 * t1 / lengthSamples));

    struct Segment
    {
        double start;
        double end;
        double cMinus;
        double cPlus;
    };
    const std::array<Segment, 3> segments {{
        { 0.0, t1, c0Minus, c0Plus },
        { t1, t2, c1, c1 },
        { t2, period, c0Plus, c0Minus }
    }};

    // Find the periodic steady-state y(0) in 3 exact segment steps (O(1)).
    double y0 = 0.0;
    if (tau > 0.0)
    {
        double state = 0.0;
        for (const Segment& seg : segments)
        {
            const double span = seg.end - seg.start;
            const auto step = detail::MakePointPluckStepCoefficients(span, lengthSamples, tau);
            state = state * step.stepTau + seg.cMinus * step.coeffA + seg.cPlus * step.coeffB;
        }
        const double denomTau = -math::Expm1(-period / tau);
        y0 = denomTau > 0.0 ? (state / denomTau) : 0.0;
    }

    const detail::PointPluckStepCoefficients unitStep =
        detail::MakePointPluckStepCoefficients(1.0, lengthSamples, tau);
    const double growCutoff = 40.0 * lengthSamples;

    double state = y0;
    std::size_t segIndex = 0;
    double decaying = segments[0].cMinus;
    for (int cell = 0; cell < count; ++cell)
    {
        double time = static_cast<double>(cell);
        const double cellEnd = math::Min(static_cast<double>(cell) + 1.0, period);
        double integral = 0.0;
        while (time < cellEnd)
        {
            while (segIndex < 2 && time >= segments[segIndex].end)
            {
                ++segIndex;
                decaying = segments[segIndex].cMinus
                    * math::Exp(-(time - segments[segIndex].start) / lengthSamples);
            }
            const Segment& seg = segments[segIndex];
            const double next = math::Min(cellEnd, seg.end);
            const double duration = next - time;
            const bool fullCell = (duration == 1.0);
            const auto step = fullCell
                ? unitStep
                : detail::MakePointPluckStepCoefficients(duration, lengthSamples, tau);

            const double remainingToEnd = seg.end - next;
            const double growingAtNext = remainingToEnd < growCutoff
                ? seg.cPlus * math::Exp(-remainingToEnd / lengthSamples)
                : 0.0;

            integral += state * step.intHom + decaying * step.intA + growingAtNext * step.intB;
            if (tau > 0.0)
                state = state * step.stepTau + decaying * step.coeffA + growingAtNext * step.coeffB;

            decaying *= step.stepU;
            time = next;
        }
        wave[static_cast<std::size_t>(cell)] += integral;
    }

    return y0;
}

// Before the pluck the string was held at `high`, not playing the periodic wave:
// the causal one-pole is the periodic solution plus
//   (high - (ReleasedStart(...) + stiffStartOffset)) * e^(-t / tau),
// which arrives at the bridge once and does not come round again.
// `first` is the first cell's integral; each later cell multiplies by `decay`.
struct ReleaseUnloading
{
    double first = 0.0;
    double decay = 0.0;

    [[nodiscard]] static ReleaseUnloading Compute(double period, double position,
                                                  double high, double low, double tau,
                                                  double stiffStartOffset = 0.0) noexcept
    {
        if (!math::IsFinite(period) || !math::IsFinite(position) || !math::IsFinite(high)
            || !math::IsFinite(low) || !math::IsFinite(tau) || !math::IsFinite(stiffStartOffset)
            || !(tau > 0.0) || !(period > 0.0))
            return {};
        const double start = ReleasedStart(period, position, high, low, tau) + stiffStartOffset;
        return {
            (high - start) * tau * (-math::Expm1(-1.0 / tau)),
            math::Exp(-1.0 / tau)
        };
    }
};

[[nodiscard]] inline ReleaseUnloading ComputeReleaseUnloading(
    double period, double position, double high, double low,
    double tau, double stiffStartOffset = 0.0) noexcept
{
    return ReleaseUnloading::Compute(period, position, high, low, tau, stiffStartOffset);
}

} // namespace protocodus::dsp::pickups
