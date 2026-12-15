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

// Complex-conjugate pole-pair allpass coefficients from normalized angular
// frequency `omega` (rad/sample), `decayRatio`, and `poleRatio`.
// A non-positive `decayRatio` yields a1 = a2 = 0 (a pure 2-sample delay).
inline void SecondOrderAllpassCoefficients(double omega, double decayRatio,
                                           double poleRatio,
                                           double& a1, double& a2) noexcept
{
    if (!math::IsFinite(omega) || !math::IsFinite(decayRatio) || !math::IsFinite(poleRatio)
        || !(decayRatio > 0.0) || !(omega >= 0.0))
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

// Cache the unit-circle samples when testing many pole pairs at one frequency.
class SecondOrderAllpassBasis
{
public:
    explicit SecondOrderAllpassBasis(double omega) noexcept
    {
        if (!math::IsFinite(omega))
        {
            s1 = 0.0;
            c1 = 1.0;
            s2 = 0.0;
            c2 = 1.0;
            return;
        }
        math::SinCos(omega, s1, c1);
        math::SinCos(2.0 * omega, s2, c2);
    }

    // Phase lag in radians in [0, 2*pi).
    double Phase(double a1, double a2) const noexcept
    {
        if (!math::IsFinite(a1) || !math::IsFinite(a2))
            return 0.0;
        const double numeratorPhase = math::Atan2(-a1 * s1 - s2, a2 + a1 * c1 + c2);
        const double denominatorPhase = math::Atan2(-a1 * s1 - a2 * s2, 1.0 + a1 * c1 + a2 * c2);
        double lag = denominatorPhase - numeratorPhase;
        if (!math::IsFinite(lag))
            return 0.0;
        while (lag < 0.0)
            lag += math::kTwoPi;
        while (lag >= math::kTwoPi)
            lag -= math::kTwoPi;
        return lag;
    }

private:
    double s1, c1, s2, c2;
};

namespace detail {

template <typename T>
inline T FlushFiniteAllpass(T v) noexcept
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

inline double SecondOrderAllpassPhase(double a1, double a2, double omega) noexcept
{
    return SecondOrderAllpassBasis(omega).Phase(a1, a2);
}

template <typename Coeff>
inline math::Double2 AllpassCoeffDouble2(const Coeff& c) noexcept
{
    if constexpr (std::is_same<Coeff, math::Double2>::value)
        return c;
    else
        return math::Double2::Splat(static_cast<double>(c));
}

template <typename T = float>
struct SecondOrderAllpass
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
        x1 = detail::FlushFiniteAllpass(x1);
        x2 = detail::FlushFiniteAllpass(x2);
        y1 = detail::FlushFiniteAllpass(y1);
        y2 = detail::FlushFiniteAllpass(y2);
    }

    template <typename Coeff = T>
    T Process(T input, Coeff a1, Coeff a2) noexcept
    {
        T output {};
        if constexpr (std::is_same<T, math::Double2>::value)
        {
            const math::Double2 k1 = AllpassCoeffDouble2(a1);
            const math::Double2 k2 = AllpassCoeffDouble2(a2);
            output = math::MulAdd(math::MulAdd(x2, k1, x1 - y1), k2, input - y2);
        }
        else
        {
            output = x2 + a1 * (x1 - y1) + a2 * (input - y2);
        }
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
