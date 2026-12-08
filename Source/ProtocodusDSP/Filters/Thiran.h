#pragma once

// First- and second-order Thiran maximally-flat fractional-delay allpass
// filters in difference form so H(1) = 1 (exact DC preservation) holds even
// in single-precision float and across live delay retuning. Supports scalar
// (float, double) and packed SIMD (Float2, Double2) lanes at alignof <= 8.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"

namespace protocodus::dsp::filters {

namespace detail {

template <typename T>
inline T ThiranZero() noexcept
{
    return T {};
}

template <>
inline math::Double2 ThiranZero<math::Double2>() noexcept
{
    return math::Double2::Splat(0.0);
}

template <>
inline math::Float2 ThiranZero<math::Float2>() noexcept
{
    return math::Float2::Splat(0.0f);
}

} // namespace detail

// First-order Thiran allpass coefficient for fractional delay `d > 0`
// (canonical stable operating band: [0.5, 1.5)).
inline double Thiran1Coefficient(double fractionalDelay) noexcept
{
    const double d = fractionalDelay > 1.0e-6 ? fractionalDelay : 1.0e-6;
    return (1.0 - d) / (1.0 + d);
}

// Canonical integer tap offset placing residual delay in [0.5, 1.5).
inline int Thiran1DelayAnchor(double samples) noexcept
{
    return math::FloorToInt(samples - 0.5);
}

// Second-order Thiran allpass coefficients (Laakso et al., 1996, Eq. 86) for
// fractional delay `d > 1` (canonical band: [1.1, 2.1) or [1.1, 2.3)).
// H(z) = (a2 + a1 z^-1 + z^-2) / (1 + a1 z^-1 + a2 z^-2).
inline void Thiran2Coefficients(double fractionalDelay, double& a1, double& a2) noexcept
{
    const double d = fractionalDelay > 1.0001 ? fractionalDelay : 1.0001;
    a1 = -2.0 * (d - 2.0) / (d + 1.0);
    a2 = (d - 2.0) * (d - 1.0) / ((d + 1.0) * (d + 2.0));
}

// Canonical integer tap offset placing residual delay in [minFraction, minFraction + 1).
inline int Thiran2DelayAnchor(double samples, double minFraction = 1.1) noexcept
{
    return math::FloorToInt(samples - minFraction);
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

// First-order Thiran allpass in difference form:
//   y = x_{n-1} + eta * (x_n - y_{n-1})
// Exact H(1) = 1 in float, double, Float2, and Double2.
template <typename T = double>
struct Thiran1
{
    T x1 = detail::ThiranZero<T>();
    T y1 = detail::ThiranZero<T>();

    void Reset() noexcept
    {
        x1 = detail::ThiranZero<T>();
        y1 = detail::ThiranZero<T>();
    }

    void Flush() noexcept
    {
        x1 = math::FlushDenormal(x1);
        y1 = math::FlushDenormal(y1);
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
        x1 = x0;
        y1 = math::FlushDenormal(y);
        return y;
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
        x1 = x;
        y1 = math::FlushDenormal(y);
        return y;
    }
};

// Second-order Thiran allpass in difference form:
//   y = x_{n-2} + a1 * (x_{n-1} - y_{n-1}) + a2 * (x_n - y_{n-2})
// Exact H(1) = 1 in float, double, Float2, and Double2, eliminating retune
// impulses when fractional coefficients or integer taps shift together.
template <typename T = float>
struct Thiran2
{
    T x1 = detail::ThiranZero<T>();
    T x2 = detail::ThiranZero<T>();
    T y1 = detail::ThiranZero<T>();
    T y2 = detail::ThiranZero<T>();

    void Reset() noexcept
    {
        x1 = detail::ThiranZero<T>();
        x2 = detail::ThiranZero<T>();
        y1 = detail::ThiranZero<T>();
        y2 = detail::ThiranZero<T>();
    }

    void Flush() noexcept
    {
        x1 = math::FlushDenormal(x1);
        x2 = math::FlushDenormal(x2);
        y1 = math::FlushDenormal(y1);
        y2 = math::FlushDenormal(y2);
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
        y1 = math::FlushDenormal(y);
        return y;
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
        x1 = x;
        y2 = y1;
        y1 = math::FlushDenormal(y);
        return y;
    }
};

} // namespace protocodus::dsp::filters
