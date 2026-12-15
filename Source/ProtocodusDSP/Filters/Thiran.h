#pragma once

// First- and second-order Thiran maximally-flat fractional-delay allpasses.
// Thiran1 and Thiran2 use difference form to preserve exact DC across live
// retuning. The fixed taps below keep direct-form feedback in double.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <array>
#include <limits>

namespace protocodus::dsp::filters {

// First-order Thiran allpass coefficient for fractional delay `d > 0`
// (canonical stable operating band: [0.5, 1.5)).
inline double Thiran1Coefficient(double fractionalDelay) noexcept
{
    const double d = (math::IsFinite(fractionalDelay) && fractionalDelay > 1.0e-6)
        ? math::Min(fractionalDelay, 1.0e12) : 1.0e-6;
    return (1.0 - d) / (1.0 + d);
}

// Canonical integer tap offset placing residual delay in [0.5, 1.5).
inline int Thiran1DelayAnchor(double samples) noexcept
{
    if (!math::IsFinite(samples))
        return 0;
    const double shifted = math::Clamp(samples - 0.5, -2147483520.0, 2147483520.0);
    return math::FloorToInt(shifted);
}

// Second-order Thiran allpass coefficients (Laakso et al., 1996, Eq. 86) for
// fractional delay `d > 1` (canonical band: [1.1, 2.1) or [1.1, 2.3)).
// H(z) = (a2 + a1 z^-1 + z^-2) / (1 + a1 z^-1 + a2 z^-2).
inline void Thiran2Coefficients(double fractionalDelay, double& a1, double& a2) noexcept
{
    const double d = (math::IsFinite(fractionalDelay) && fractionalDelay > 1.0001)
        ? math::Min(fractionalDelay, 1.0e12) : 1.0001;
    a1 = -2.0 * (d - 2.0) / (d + 1.0);
    a2 = (d - 2.0) * (d - 1.0) / ((d + 1.0) * (d + 2.0));
}

// Canonical integer tap offset placing residual delay in [minFraction, minFraction + 1).
inline int Thiran2DelayAnchor(double samples, double minFraction = 1.1) noexcept
{
    if (!math::IsFinite(samples) || !math::IsFinite(minFraction))
        return 0;
    const double shifted = math::Clamp(samples - minFraction, -2147483520.0, 2147483520.0);
    return math::FloorToInt(shifted);
}

// Exact phase lag (in radians, wrapped to [0, 2*pi)) of a 2nd-order allpass
// z^-2 A(z^-1) / A(z) at normalized angular frequency `omega`.
inline double Thiran2PhaseLag(double a1, double a2, double omega) noexcept
{
    double s1 = 0.0, c1 = 1.0;
    double s2 = 0.0, c2 = 1.0;
    math::SinCos(omega, s1, c1);
    math::SinCos(2.0 * omega, s2, c2);
    const double numPhase = math::Atan2(-a1 * s1 - s2, a2 + a1 * c1 + c2);
    const double denPhase = math::Atan2(-a1 * s1 - a2 * s2, 1.0 + a1 * c1 + a2 * c2);
    double lag = denPhase - numPhase;
    if (lag < 0.0)
        lag += math::kTwoPi;
    else if (lag >= math::kTwoPi)
        lag -= math::kTwoPi;
    return lag;
}

template <typename Coeff>
inline math::Double2 ThiranCoeffDouble2(const Coeff& c) noexcept
{
    if constexpr (std::is_same<Coeff, math::Double2>::value)
        return c;
    else
        return math::Double2::Splat(static_cast<double>(c));
}

namespace detail {

template <typename T>
inline T FlushFiniteThiran(T v) noexcept
{
    if constexpr (std::is_same_v<T, double>)
        return math::IsFinite(v) ? math::FlushTiny(v, 1.0e-100) : 0.0;
    else if constexpr (std::is_same_v<T, float>)
        return math::IsFinite(v) ? math::FlushTiny(v, 1.0e-20f) : 0.0f;
    else if constexpr (std::is_same_v<T, math::Double2>)
        return math::Double2::Of(math::IsFinite(v[0]) ? math::FlushTiny(v[0], 1.0e-100) : 0.0,
                                 math::IsFinite(v[1]) ? math::FlushTiny(v[1], 1.0e-100) : 0.0);
    else if constexpr (std::is_same_v<T, math::Float2>)
        return math::Float2::Of(math::IsFinite(v[0]) ? math::FlushTiny(v[0], 1.0e-20f) : 0.0f,
                                math::IsFinite(v[1]) ? math::FlushTiny(v[1], 1.0e-20f) : 0.0f);
    else if constexpr (std::is_same_v<T, math::Float2Fast>)
        return math::Float2Fast::Of(math::IsFinite(v[0]) ? math::FlushTiny(v[0], 1.0e-20f) : 0.0f,
                                    math::IsFinite(v[1]) ? math::FlushTiny(v[1], 1.0e-20f) : 0.0f);
    else
        return math::Float4::Of(math::IsFinite(v[0]) ? math::FlushTiny(v[0], 1.0e-20f) : 0.0f,
                                math::IsFinite(v[1]) ? math::FlushTiny(v[1], 1.0e-20f) : 0.0f,
                                math::IsFinite(v[2]) ? math::FlushTiny(v[2], 1.0e-20f) : 0.0f,
                                math::IsFinite(v[3]) ? math::FlushTiny(v[3], 1.0e-20f) : 0.0f);
}

} // namespace detail

// First-order Thiran allpass in difference form:
//   y = x_{n-1} + eta * (x_n - y_{n-1})
// Exact H(1) = 1 in float, double, Float2, and Double2.
template <typename T = double>
struct Thiran1
{
    T x1 = math::detail::Splat<T>(0.0);
    T y1 = math::detail::Splat<T>(0.0);

    void Reset() noexcept
    {
        x1 = math::detail::Splat<T>(0.0);
        y1 = math::detail::Splat<T>(0.0);
    }

    void Flush() noexcept
    {
        x1 = detail::FlushFiniteThiran(x1);
        y1 = detail::FlushFiniteThiran(y1);
    }

    // Delay-line reader form: `x0` is tap(whole), `x1Tap` is tap(whole + 1).
    template <typename Coeff = T>
    T ProcessTap(T x0, T x1Tap, Coeff eta) noexcept
    {
        T y {};
        if constexpr (std::is_same<T, math::Double2>::value)
        {
            const math::Double2 k = ThiranCoeffDouble2(eta);
            y = math::MulAdd(x1Tap, k, x0 - y1);
        }
        else
        {
            y = x1Tap + eta * (x0 - y1);
        }
        x1 = detail::FlushFiniteThiran(x0);
        y1 = detail::FlushFiniteThiran(y);
        return y1;
    }

    // Self-contained standalone form using stored previous input.
    template <typename Coeff = T>
    T Process(T x, Coeff eta) noexcept
    {
        T y {};
        if constexpr (std::is_same<T, math::Double2>::value)
        {
            const math::Double2 k = ThiranCoeffDouble2(eta);
            y = math::MulAdd(x1, k, x - y1);
        }
        else
        {
            y = x1 + eta * (x - y1);
        }
        x1 = detail::FlushFiniteThiran(x);
        y1 = detail::FlushFiniteThiran(y);
        return y1;
    }
};

// Second-order Thiran allpass in difference form:
//   y = x_{n-2} + a1 * (x_{n-1} - y_{n-1}) + a2 * (x_n - y_{n-2})
// Exact H(1) = 1 in float, double, Float2, and Double2, eliminating retune
// impulses when fractional coefficients or integer taps shift together.
template <typename T = float>
struct Thiran2
{
    T x1 = math::detail::Splat<T>(0.0);
    T x2 = math::detail::Splat<T>(0.0);
    T y1 = math::detail::Splat<T>(0.0);
    T y2 = math::detail::Splat<T>(0.0);

    void Reset() noexcept
    {
        x1 = math::detail::Splat<T>(0.0);
        x2 = math::detail::Splat<T>(0.0);
        y1 = math::detail::Splat<T>(0.0);
        y2 = math::detail::Splat<T>(0.0);
    }

    void Flush() noexcept
    {
        x1 = detail::FlushFiniteThiran(x1);
        x2 = detail::FlushFiniteThiran(x2);
        y1 = detail::FlushFiniteThiran(y1);
        y2 = detail::FlushFiniteThiran(y2);
    }

    // Delay-line reader form: `s0` = tap(whole), `s1` = tap(whole + 1), `s2` = tap(whole + 2).
    template <typename Coeff = T>
    T ProcessTap(T s0, T s1, T s2, Coeff a1, Coeff a2) noexcept
    {
        T y {};
        if constexpr (std::is_same<T, math::Double2>::value)
        {
            const math::Double2 k1 = ThiranCoeffDouble2(a1);
            const math::Double2 k2 = ThiranCoeffDouble2(a2);
            y = math::MulAdd(math::MulAdd(s2, k1, s1 - y1), k2, s0 - y2);
        }
        else
        {
            y = s2 + a1 * (s1 - y1) + a2 * (s0 - y2);
        }
        y2 = y1;
        y1 = detail::FlushFiniteThiran(y);
        return y1;
    }

    // Self-contained standalone form using stored input history.
    template <typename Coeff = T>
    T Process(T x, Coeff a1, Coeff a2) noexcept
    {
        T y {};
        if constexpr (std::is_same<T, math::Double2>::value)
        {
            const math::Double2 k1 = ThiranCoeffDouble2(a1);
            const math::Double2 k2 = ThiranCoeffDouble2(a2);
            y = math::MulAdd(math::MulAdd(x2, k1, x1 - y1), k2, x - y2);
        }
        else
        {
            y = x2 + a1 * (x1 - y1) + a2 * (x - y2);
        }
        x2 = x1;
        x1 = detail::FlushFiniteThiran(x);
        y2 = y1;
        y1 = detail::FlushFiniteThiran(y);
        return y1;
    }
};

// Split a fixed delay into a whole-sample offset and a causal allpass.
// The external delay line or arrival queue has capacity samples. Reserve
// room for the current sample and two predecessors at the longest tap.
struct ThiranDelayTap
{
    int whole = 0, order = 0;
    double a1 = 0.0, a2 = 0.0;
    double y1 = 0.0, y2 = 0.0;

    void Reset(double delay, int capacity) noexcept
    {
        *this = {};
        if (capacity <= 3 || !math::IsFinite(delay) || !(delay > 1.0e-8))
            return;
        delay = math::Min(delay, static_cast<double>(capacity - 3));
        if (delay >= 1.1)
        {
            whole = Thiran2DelayAnchor(delay);
            order = 2;
            Thiran2Coefficients(delay - whole, a1, a2);
        }
        else
        {
            order = 1;
            a1 = Thiran1Coefficient(delay);
        }
    }

    // Apply the integer offset either before reading x0, x1, x2 or when
    // queueing the returned sample. Preserve the direct-form rounding.
    float Process(double x0, double x1, double x2) noexcept
    {
        if (!math::IsFinite(x0))
            x0 = 0.0;
        if (!math::IsFinite(x1))
            x1 = 0.0;
        if (!math::IsFinite(x2))
            x2 = 0.0;
        if (!math::IsFinite(y1))
            y1 = 0.0;
        if (!math::IsFinite(y2))
            y2 = 0.0;
        double value = x0;
        if (order == 2)
            value = a2 * value + a1 * x1 + x2 - a1 * y1 - a2 * y2;
        else if (order == 1)
            value = a1 * value + x1 - a1 * y1;
        if (!math::IsFinite(value))
        {
            y2 = 0.0;
            y1 = 0.0;
            return 0.0f;
        }
        y2 = y1;
        y1 = value;
        return static_cast<float>(value);
    }
};

// Two paths share an input. Run only the fractional sections here and
// queue each output at taps[i].whole. Only two previous inputs are needed
// regardless of how far into the future the two outputs will arrive.
struct ThiranFractionalPair
{
    std::array<ThiranDelayTap, 2> taps {};
    bool active = false;

    void Reset(float first, float second, int capacity) noexcept
    {
        taps[0].Reset(first, capacity);
        taps[1].Reset(second, capacity);
        active = false;
        remaining_ = 0;
        x1_ = x2_ = 0.0f;
    }

    bool Quiet(double bound) const noexcept
    {
        if (remaining_ != 0)
            return false;
        for (const auto& tap : taps)
            if (!(math::Abs(tap.y1) <= bound && math::Abs(tap.y2) <= bound))
                return false;
        return true;
    }

    std::array<float, 2> Process(float source) noexcept
    {
        // Once the last input has passed, the absolute feedback sum is
        // below one in both operating bands. Neither state can grow back
        // into a nonzero float after the pair has crossed this bound.
        constexpr double silent = 0.25 * std::numeric_limits<float>::denorm_min();
        return ProcessUntilQuiet(source, silent);
    }

    // A caller flushing into a queue with a higher noise floor can stop
    // both paths at that floor, without a second pass over their histories.
    std::array<float, 2> ProcessUntilQuiet(float source, double bound) noexcept
    {
        if (!math::IsFinite(source))
            source = 0.0f;
        if (source != 0.0f)
        {
            active = true;
            remaining_ = 3;
        }
        if (!active)
            return {};
        const std::array<float, 2> paths { taps[0].Process(source, x1_, x2_),
                                           taps[1].Process(source, x1_, x2_) };
        x2_ = x1_;
        x1_ = source;
        if (remaining_ > 0)
            --remaining_;
        if (Quiet(bound))
            active = false;
        return paths;
    }

private:
    int remaining_ = 0;
    float x1_ = 0.0f, x2_ = 0.0f;
};

} // namespace protocodus::dsp::filters
