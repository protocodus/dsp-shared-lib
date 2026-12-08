#pragma once

// Difference-form second-order allpass dispersion section:
//   H(z) = (a2 + a1 z^-1 + z^-2) / (1 + a1 z^-1 + a2 z^-2)
//   y = x_{n-2} + a1 * (x_{n-1} - y_{n-1}) + a2 * (x_n - y_{n-2})
// Preserves exact H(1) = 1 in single-precision float and double even across
// live dispersion retuning. Supports scalar (float, double) and packed SIMD
// (Float2, Double2) lanes at alignof <= 8.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"

namespace protocodus::dsp::filters {

namespace detail {

template <typename T>
inline T AllpassZero() noexcept
{
    return T {};
}

template <>
inline math::Double2 AllpassZero<math::Double2>() noexcept
{
    return math::Double2::Splat(0.0);
}

template <>
inline math::Float2 AllpassZero<math::Float2>() noexcept
{
    return math::Float2::Splat(0.0f);
}

} // namespace detail

// Complex-conjugate pole-pair allpass coefficients from normalized angular
// frequency `omega` (rad/sample), `decayRatio`, and `poleRatio`.
// A non-positive `decayRatio` yields a1 = a2 = 0 (a pure 2-sample delay).
inline void SecondOrderAllpassCoefficients(double omega, double decayRatio,
                                           double poleRatio,
                                           double& a1, double& a2) noexcept
{
    if (!(decayRatio > 0.0) || !(omega >= 0.0))
    {
        a1 = 0.0;
        a2 = 0.0;
        return;
    }
    const double radius = math::Exp(-omega * decayRatio);
    const double angle = omega * poleRatio;
    a1 = -2.0 * radius * math::Cos(angle);
    a2 = radius * radius;
}

// Phase lag (radians in [0, 2*pi)) of H(z) = (a2 + a1 z^-1 + z^-2) / (1 + a1 z^-1 + a2 z^-2).
inline double SecondOrderAllpassPhase(double a1, double a2, double omega) noexcept
{
    double s1 = 0.0, c1 = 1.0;
    double s2 = 0.0, c2 = 1.0;
    math::SinCos(omega, s1, c1);
    math::SinCos(2.0 * omega, s2, c2);
    const double numeratorPhase = math::Atan2(-a1 * s1 - s2, a2 + a1 * c1 + c2);
    const double denominatorPhase = math::Atan2(-a1 * s1 - a2 * s2, 1.0 + a1 * c1 + a2 * c2);
    double lag = denominatorPhase - numeratorPhase;
    while (lag < 0.0)
        lag += math::kTwoPi;
    while (lag >= math::kTwoPi)
        lag -= math::kTwoPi;
    return lag;
}

template <typename T = float>
struct SecondOrderAllpass
{
    T x1 = detail::AllpassZero<T>();
    T x2 = detail::AllpassZero<T>();
    T y1 = detail::AllpassZero<T>();
    T y2 = detail::AllpassZero<T>();

    void Reset() noexcept
    {
        x1 = detail::AllpassZero<T>();
        x2 = detail::AllpassZero<T>();
        y1 = detail::AllpassZero<T>();
        y2 = detail::AllpassZero<T>();
    }

    void Flush() noexcept
    {
        x1 = math::FlushDenormal(x1);
        x2 = math::FlushDenormal(x2);
        y1 = math::FlushDenormal(y1);
        y2 = math::FlushDenormal(y2);
    }

    template <typename Coeff = T>
    T Process(T input, Coeff a1, Coeff a2) noexcept
    {
        const T output = x2 + a1 * (x1 - y1) + a2 * (input - y2);
        x2 = x1;
        x1 = input;
        y2 = y1;
        y1 = math::FlushDenormal(output);
        return output;
    }
};

// Steps two scalar SecondOrderAllpass<double> filters side by side in Double2 via MulAdd
// (preserving exact arm64 FMA contraction parity with explicit MulAdd loops).
inline math::Double2 ProcessPair(SecondOrderAllpass<double>& a, SecondOrderAllpass<double>& b,
                                 math::Double2 input, math::Double2 a1, math::Double2 a2) noexcept
{
    const math::Double2 x1 = math::Double2::Of(a.x1, b.x1);
    const math::Double2 x2 = math::Double2::Of(a.x2, b.x2);
    const math::Double2 y1 = math::Double2::Of(a.y1, b.y1);
    const math::Double2 y2 = math::Double2::Of(a.y2, b.y2);
    const math::Double2 out = math::MulAdd(math::MulAdd(x2, a1, x1 - y1), a2, input - y2);
    const math::Double2 cleanOut = math::FlushDenormal(out);
    a.x2 = a.x1;
    a.x1 = input[0];
    a.y2 = a.y1;
    a.y1 = cleanOut[0];
    b.x2 = b.x1;
    b.x1 = input[1];
    b.y2 = b.y1;
    b.y1 = cleanOut[1];
    return out;
}

} // namespace protocodus::dsp::filters
