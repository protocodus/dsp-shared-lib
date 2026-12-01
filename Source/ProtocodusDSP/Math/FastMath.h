#pragma once

// Elementary functions for the per-sample path: no libm call, no table, no
// branch on anything but range. Each states the error Tests/MathTests.cpp
// holds it to against the C library, measured as a relative error unless
// it says absolute. Tools/Benchmark.cpp times each against the C library.
//
// Where an accurate and a cheaper form both earn a place, the cheaper one is
// named for what it gives up (TanhFast). A new implementation replaces one
// here when it is at least as accurate and at least as fast in the
// benchmark, and every product that uses it then gains it when it advances
// its pin.
//
// Sources: the Exp2 kernel is Cephes exp2 (S. L. Moshier), as Press78's
// FastMath.h carried it; Tanh and Atan are Cephes tanh and atan; TanhFast's
// inner polynomial is YouKnow's PolyZoned kernel (a Chebyshev fit of
// tanh(sqrt(u))/sqrt(u) on [0, 1], max error 4.31e-7).

#include "ProtocodusDSP/Math/Builtins.h"

#include <cstdint>
#include <limits>

namespace protocodus::dsp::math {

namespace detail {

// 2^f for |f| <= 1/2: Cephes exp2's rational, within 2 ulp.
inline double Exp2Kernel(double f) noexcept
{
    const double f2 = f * f;
    const double p = f * ((2.30933477057345225087e-2 * f2 + 2.02020656693165307700e1) * f2
                          + 1.51390680115615096133e3);
    const double q = (f2 + 2.33184211722314911771e2) * f2 + 4.36821166879210612817e3;
    return 1.0 + 2.0 * (p / (q - p));
}

// 2 atanh(s) = log((1 + s)/(1 - s)) for |s| <= 0.1716, by its series to
// s^21: the first term left out, 2 |s|^23 / 23, is below 3e-19, so the
// result is as good as its rounding.
inline double TwiceAtanh(double s) noexcept
{
    const double z = s * s;
    return 2.0 * s * (1.0 + z * (1.0 / 3.0 + z * (1.0 / 5.0 + z * (1.0 / 7.0 + z * (1.0 / 9.0
                     + z * (1.0 / 11.0 + z * (1.0 / 13.0 + z * (1.0 / 15.0 + z * (1.0 / 17.0
                     + z * (1.0 / 19.0 + z * (1.0 / 21.0)))))))))));
}

// log(m) for sqrt(1/2) <= m <= sqrt(2).
inline double LogNearOne(double m) noexcept { return TwiceAtanh((m - 1.0) / (m + 1.0)); }

// x = m 2^e with sqrt(1/2) <= m <= sqrt(2), for finite x > 0.
inline double Decompose(double x, int& e) noexcept
{
    int bias = 0;
    if (x < 2.2250738585072014e-308) // subnormal: make it normal first
    {
        x *= 18014398509481984.0; // 2^54
        bias = -54;
    }
    const std::uint64_t bits = BitsOf(x);
    e = static_cast<int>((bits >> 52) & 0x7ffu) - 1023 + bias;
    double m = DoubleFromBits((bits & 0x000fffffffffffffull) | 0x3ff0000000000000ull);
    if (m > kSqrt2)
    {
        m *= 0.5;
        ++e;
    }
    return m;
}

constexpr double kInfinity = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

} // namespace detail

// 2^x. Within 2 ulp (Tests: 4.5e-16); 0 below 2^-1022 rather than a
// subnormal, and infinity from 2^1023.5.
inline double Exp2(double x) noexcept
{
    if (!(x > -1022.0))
        return x == x ? 0.0 : x;
    if (x >= 1023.5)
        return detail::kInfinity;
    const int n = RoundToInt(x);
    return detail::Exp2Kernel(x - static_cast<double>(n)) * PowerOfTwo(n);
}

// e^x, as 2^(x log2 e). The product's rounding grows with |x|: 1e-15 near
// zero, 8e-14 at |x| = 700.
inline double Exp(double x) noexcept { return Exp2(x * kLog2e); }

// Natural logarithm, within 2 ulp. -infinity at 0, NaN below it.
inline double Log(double x) noexcept
{
    if (!(x > 0.0))
        return x == 0.0 ? -detail::kInfinity : detail::kNaN;
    if (x == detail::kInfinity)
        return x;
    int e = 0;
    const double m = detail::Decompose(x, e);
    return static_cast<double>(e) * kLn2 + detail::LogNearOne(m);
}

// Base-2 logarithm, within 2 ulp.
inline double Log2(double x) noexcept
{
    if (!(x > 0.0))
        return x == 0.0 ? -detail::kInfinity : detail::kNaN;
    if (x == detail::kInfinity)
        return x;
    int e = 0;
    const double m = detail::Decompose(x, e);
    return static_cast<double>(e) + detail::LogNearOne(m) * kLog2e;
}

// log(1 + u) for u > -1, accurate for small u where Log(1 + u) is not:
// u / (2 + u) carries u's own precision into the series.
inline double Log1p(double u) noexcept
{
    if (Abs(u) < 0.25)
        return detail::TwiceAtanh(u / (2.0 + u)); // |s| < 0.1429
    return Log(1.0 + u);
}

// x^y for x >= 0, as 2^(y log2 x): the exponent's rounding, scaled by
// |y log2 x|, sets the error (4e-15 for x^1.5 up to x = 1000).
inline double Pow(double x, double y) noexcept
{
    if (x == 0.0)
        return y > 0.0 ? 0.0 : (y == 0.0 ? 1.0 : detail::kInfinity);
    return Exp2(y * Log2(x));
}

// log(1 + e^x), the smooth ramp the tube models use for their cutoff.
// Exp's error at -|x| sets its own (6e-15 at |x| = 60).
inline double Softplus(double x) noexcept
{
    return Max(x, 0.0) + Log1p(Exp(-Abs(x)));
}

// Hyperbolic tangent, within 2 ulp (Cephes tanh).
inline double Tanh(double x) noexcept
{
    const double a = Abs(x);
    if (a > 22.0)
        return Copysign(1.0, x);
    if (a >= 0.625)
        return Copysign(1.0 - 2.0 / (Exp2(2.0 * kLog2e * a) + 1.0), x);
    const double z = x * x;
    const double p = (-9.64399179425052238628e-1 * z - 9.92877231001918586564e1) * z
                   - 1.61468768441708447952e3;
    const double q = ((z + 1.12811678491632931402e2) * z + 2.23548839060100448583e3) * z
                   + 4.84406305325125486048e3;
    return x + x * z * (p / q);
}

// Hyperbolic tangent without a divide where most audio arguments fall:
// |x| < 1 is YouKnow's degree-ten polynomial in Estrin form, absolute error
// at most 4.31e-7; beyond it, Tanh.
inline double TanhFast(double x) noexcept
{
    const double u = x * x;
    if (u >= 1.0)
        return Tanh(x);
    const double u2 = u * u;
    const double top = -0.00305822903759879 * u + 0.016720855179576926;
    const double high = -0.051585988404218436 * u + 0.1328072064598552;
    const double low = -0.3332895137021704 * u + 0.9999993948006496;
    return x * ((top * u2 + high) * u2 + low);
}

// Arctangent, within 2 ulp (Cephes atan).
inline double Atan(double x) noexcept
{
    const double a = Abs(x);
    double base = 0.0;
    double t = a;
    double extra = 0.0;
    if (a > 2.41421356237309504880) // tan(3 pi / 8)
    {
        base = kHalfPi;
        t = -1.0 / a;
        extra = 6.123233995736765886130e-17;
    }
    else if (a > 0.66)
    {
        base = 0.25 * kPi;
        t = (a - 1.0) / (a + 1.0);
        extra = 0.5 * 6.123233995736765886130e-17;
    }
    const double z = t * t;
    const double p = (((-8.750608600031904122785e-1 * z - 1.615753718733365076637e1) * z
                       - 7.500855792314704667340e1) * z - 1.228866684490136173410e2) * z
                   - 6.485021904942025371773e1;
    const double q = ((((z + 2.485846490142306297962e1) * z + 1.650270098316988542046e2) * z
                       + 4.328810604912902668951e2) * z + 4.853903996359136964868e2) * z
                   + 1.945506571482613964425e2;
    const double result = base + (t * z * (p / q) + t + extra);
    return Copysign(result, x);
}

// Decibels to gain and back.
inline double DecibelsToGain(double decibels) noexcept
{
    return Exp2(decibels * 0.16609640474436811739); // log2(10) / 20
}
inline double GainToDecibels(double gain) noexcept
{
    return Log2(gain) * 6.0205999132796239042; // 20 / log2(10)
}

} // namespace protocodus::dsp::math
