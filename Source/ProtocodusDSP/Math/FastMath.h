#pragma once

// Elementary functions for the per-sample path: no libm call, no branch on
// anything but range, and no table but FastMathTables.h's (generated; each
// function reads at most 6 KB of them).
// Each states the error Tests/MathTests.cpp holds it to against the C
// library, measured as a relative error unless it says absolute.
// Tools/Benchmark.cpp times each against the C library.
//
// Where an accurate and a cheaper form both earn a place, the cheaper one is
// named for what it gives up (TanhFast). A new implementation replaces one
// here when it is at least as accurate and at least as fast in the
// benchmark, and every product that uses it then gains it when it advances
// its pin.
//
// Sources: Exp2 and Exp grew from Ceres's table kernel (2^(i/32) and a
// short series), here on 128 entries, the shape of ARM's optimized-routines
// exp; Log and Log2 reduce by a table the same way, after ARM's log. Sin and
// Cos are fdlibm's kernels and reduction (Press78 carried the kernels; Maremba
// and Ceres had Cephes's); Tan is Cephes tan.c's (as Ceres's prewarp carried
// it). Tanh and Atan are Cephes tanh and atan (S. L. Moshier); TanhFast is
// YouKnow's PolyZoned form (a Chebyshev fit of tanh(sqrt(u))/sqrt(u) on
// [0, 1], max error 4.31e-7, then Hermite pieces).

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMathTables.h"

#include <cstdint>
#include <limits>

namespace protocodus::dsp::math {

namespace detail {

constexpr double kInfinity = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

// k = round(y 2^s) for |y| < 2^(50 - s), halves to even, by adding 1.5
// 2^(52 - s): the sum keeps no bits below 2^-s, and its low bits hold k.
// rint would take one instruction from SSE4.1, which the Rack's baseline
// x86-64 lacks, and the conversion to an integer is not needed at all.
template <int s>
inline std::int64_t RoundScaled(double y, double& rounded) noexcept
{
    constexpr double shifter = 6755399441055744.0 / (1 << s); // 1.5 2^52 / 2^s
    const double sum = y + shifter;
    rounded = sum - shifter;
    return static_cast<std::int64_t>(BitsOf(sum) - BitsOf(shifter));
}

// 2^(k/128) (1 + p): the table's 2^((k mod 128)/128) as hi + lo, so that its
// rounding does not reach the result, scaled by 2^(k div 128). Normal for
// -130816 <= k < 131072.
inline double FromExp2Table(std::int64_t k, double p) noexcept
{
    const Exp2Entry& t = kExp2Table[k & 127];
    return (t.hi + (t.hi * p + t.lo)) * PowerOfTwo(static_cast<int>(k >> 7));
}

// For finite x > 0: x = 2^e z with z in [0.6875, 1.375), z in the table's
// bin of centre c, and u = (z - c)/c, |u| <= 2^-7. z - c is exact (Sterbenz)
// and the table's 1/c nearly so, so u rounds once; in the bins either side
// of 1, where c = 1, it is exact.
struct LogParts
{
    double e, u, hi, lo; // hi + lo = the logarithm of c
};

inline LogParts ReduceLog(double x, const LogEntry* table) noexcept
{
    int bias = 0;
    if (x < 2.2250738585072014e-308) // subnormal: make it normal first
    {
        x *= 4503599627370496.0; // 2^52
        bias = -52;
    }
    const std::uint64_t bits = BitsOf(x);
    const std::uint64_t offset = bits - 0x3fe6000000000000ull; // 0.6875, where bin 0 starts
    const LogEntry& t = table[(offset >> 45) & 127u];
    const double z = DoubleFromBits(bits - (offset & 0xfff0000000000000ull));
    const int e = static_cast<int>(static_cast<std::int64_t>(offset) >> 52) + bias;
    return {static_cast<double>(e), (z - t.centre) * t.inverse, t.hi, t.lo};
}

// log(1 + u) - u for |u| <= 2^-7, by its series to u^8: the first term left
// out, u^9/9, is below 2^-59 |u|.
inline double Log1pTail(double u) noexcept
{
    const double u2 = u * u;
    return u2 * ((-0.5 + u * (1.0 / 3.0)) + u2 * ((-0.25 + u * 0.2)
                 + u2 * ((-1.0 / 6.0 + u * (1.0 / 7.0)) - u2 * 0.125)));
}

// Log and Log2 at 0, below it, at infinity and at NaN.
inline double LogEdge(double x) noexcept { return x == 0.0 ? -kInfinity : (x > 0.0 ? x : kNaN); }

// x = n pi/2 + r + rLo with |r| <= pi/4 and rLo below r's last bit: fdlibm's
// medium reduction, pi/2 in 33-bit parts whose products with n are exact
// while |n| < 2^20, that is |x| < 1.6e6, and r + rLo good to 118 bits
// there however close x comes to a multiple of pi/2. Beyond that the result
// degrades, and from 2^51 n means nothing.
inline double ReduceHalfPi(double x, std::int64_t& n, double& rLo) noexcept
{
    double nf = 0.0;
    n = RoundScaled<0>(x * 0.63661977236758134308, nf); // 2 / pi
    const double t = x - nf * 1.57079632673412561417e+00; // exact
    const double w0 = nf * 6.07710050630396597660e-11; // exact
    const double r = t - w0;
    const double w = nf * 2.02226624879595063154e-21 - ((t - r) - w0);
    const double y = r - w;
    rLo = (r - y) - w;
    return y;
}

// sin(x + y) and cos(x + y) for |x| <= pi/4 and y below x's last bit:
// fdlibm's __kernel_sin and __kernel_cos (FreeBSD's, as Press78 carried
// them), within 0.5 ulp of their own and 1 ulp with the reduction.
inline double SinKernel(double x, double y) noexcept
{
    const double z = x * x;
    const double v = z * x;
    const double r = 8.33333333332248946124e-03 + z * (-1.98412698298579493134e-04
                   + z * (2.75573137070700676789e-06 + z * (-2.50507602534068634195e-08
                   + z * 1.58969099521155010221e-10)));
    return x - ((z * (0.5 * y - v * r) - y) - v * -1.66666666666666324348e-01);
}

inline double CosKernel(double x, double y) noexcept
{
    const double z = x * x;
    const double r = z * (4.16666666666666019037e-02 + z * (-1.38888888888741095749e-03
                   + z * (2.48015872894767294178e-05 + z * (-2.75573143513906633035e-07
                   + z * (2.08757232129817482790e-09 + z * -1.13596475577881948265e-11)))));
    const double hz = 0.5 * z;
    const double w = 1.0 - hz;
    return w + (((1.0 - w) - hz) + (z * r - x * y)); // recovers 1 - hz's rounding
}

// sin and cos of n pi/2 + r + rLo from both kernels, with no branch on the
// quadrant.
inline void SinCosQuadrant(std::int64_t n, double r, double rLo, double& s, double& c) noexcept
{
    const double sine = SinKernel(r, rLo);
    const double cosine = CosKernel(r, rLo);
    const double a = (n & 1) ? cosine : sine;
    const double b = (n & 1) ? sine : cosine;
    s = (n & 2) ? -a : a;
    c = ((n + 1) & 2) ? -b : b;
}

// tan(r) for |r| <= pi/4: Cephes tan.c's rational.
inline double TanKernel(double r) noexcept
{
    const double z = r * r;
    const double p = (-1.30936939181383777646e4 * z + 1.15351664838587416140e6) * z
                   - 1.79565251976484877988e7;
    const double q = (((z + 1.36812963470692954678e4) * z - 1.32089234440210967447e6) * z
                      + 2.50083801823357915839e7) * z - 5.38695755929454629881e7;
    return r + r * z * (p / q);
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

} // namespace detail

// 2^x, within 0.52 ulp. 0 below 2^-1022 rather than a subnormal, and infinity
// from x = 1023.99609375, where the result is within 0.3% of the largest
// double.
inline double Exp2(double x) noexcept
{
    if (!(x >= -1022.0))
        return x == x ? 0.0 : x;
    if (!(x < 1023.99609375)) // k would reach 2^17, whose scale overflows
        return detail::kInfinity;
    double kf = 0.0;
    const std::int64_t k = detail::RoundScaled<7>(x, kf); // k = round(128 x), kf = k / 128
    const double r = x - kf; // exact, |r| <= 1/256
    // 2^r - 1 by its series to r^5 (Ceres's coefficients): the first term
    // left out is below 5.5e-19.
    const double r2 = r * r;
    const double p = r * ((6.93147180559945309417e-01 + r * 2.40226506959100710066e-01)
                          + r2 * ((5.55041086648215799531e-02 + r * 9.61812910762847723198e-03)
                                  + r2 * 1.33335581464284434234e-03));
    return detail::FromExp2Table(k, p);
}

// e^x, within 0.52 ulp: reduced by ln 2 / 128 in two parts (Cody and Waite), so
// unlike 2^(x log2 e) its error does not grow with |x|. 0 below e^-708.39
// (2^-1022) and infinity from 709.78, as Exp2.
inline double Exp(double x) noexcept
{
    if (!(x > -708.39))
        return x == x ? 0.0 : x;
    if (!(x < 709.78))
        return detail::kInfinity;
    double kf = 0.0;
    const std::int64_t k = detail::RoundScaled<0>(x * (128.0 * kLog2e), kf);
    // kf ln2_hi / 128 is exact, and so is x less it; |r| <= 0.0028.
    const double r = (x - kf * (detail::kLn2Hi / 128.0)) - kf * (detail::kLn2Lo / 128.0);
    // e^r - 1 by its series to r^5: the first term left out is below 5.4e-19.
    const double r2 = r * r;
    const double p = r + r2 * ((0.5 + r * (1.0 / 6.0)) + r2 * (1.0 / 24.0 + r * (1.0 / 120.0)));
    return detail::FromExp2Table(k, p);
}

// Natural logarithm, within 0.75 ulp: log(x) = e ln 2 + log(c) + log(1 + u),
// summed so that only the last addition rounds. -infinity at 0, NaN below.
inline double Log(double x) noexcept
{
    if (!(x > 0.0 && x < detail::kInfinity))
        return detail::LogEdge(x);
    const detail::LogParts r = detail::ReduceLog(x, detail::kLogTable);
    const double hi = r.e * detail::kLn2Hi + r.hi; // exact: both on a grid of 2^-42
    const double sum = hi + r.u;
    const double carry = (hi - sum) + r.u; // exact: |hi| >= |u| wherever hi != 0
    return sum + (carry + (r.e * detail::kLn2Lo + r.lo + detail::Log1pTail(r.u)));
}

// Base-2 logarithm, within 0.85 ulp, as Log with the table's log2(c) and
// u log2(e) taken in two parts so that its rounding does not reach the sum.
inline double Log2(double x) noexcept
{
    if (!(x > 0.0 && x < detail::kInfinity))
        return detail::LogEdge(x);
    const detail::LogParts r = detail::ReduceLog(x, detail::kLog2Table);
    const double hi = r.e + r.hi; // exact
    const double uHi = DoubleFromBits(BitsOf(r.u) & 0xffffffff00000000ull); // u's first 21 bits
    const double v = uHi * detail::kLog2eHi; // exact: 21 bits by 32
    const double vLo = (r.u - uHi) * detail::kLog2eHi + r.u * detail::kLog2eLo;
    const double sum = hi + v;
    const double carry = (hi - sum) + v;
    return sum + (carry + (vLo + r.lo + detail::Log1pTail(r.u) * kLog2e));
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
// Log1p's error sets its own (6e-16).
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

// Hyperbolic tangent with no divide and no exponential, absolute error at
// most 4.31e-7: YouKnow's PolyZoned form. |x| < 1, where most audio
// arguments fall, is a degree-ten polynomial in Estrin form; up to 19 it is
// cubic Hermite pieces (FastMathTables.h), and beyond, +-1.
inline double TanhFast(double x) noexcept
{
    const double u = x * x;
    if (u < 1.0)
    {
        const double u2 = u * u;
        const double top = -0.00305822903759879 * u + 0.016720855179576926;
        const double high = -0.051585988404218436 * u + 0.1328072064598552;
        const double low = -0.3332895137021704 * u + 0.9999993948006496;
        return x * ((top * u2 + high) * u2 + low);
    }
    const double a = Abs(x);
    if (!(a < 19.0))
        return a == a ? Copysign(1.0, x) : x;
    const bool fine = a < 5.0;
    const double position = fine ? a * 32.0 : (a - 5.0) * 4.0;
    const int i = static_cast<int>(position);
    const double t = position - static_cast<double>(i);
    const detail::CubicPiece& c = fine ? detail::kTanhFastFine[i - 32] : detail::kTanhFastTail[i];
    return Copysign(((c.c3 * t + c.c2) * t + c.c1) * t + c.c0, x);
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

// Four-quadrant arctangent, within 3 ulp of atan2. Reduce to the octant
// whose tangent is at most one, then restore the quadrant and sign.
inline double Atan2(double y, double x) noexcept
{
    if (x != x || y != y)
        return detail::kNaN;
    const double ax = Abs(x), ay = Abs(y);
    const int gap = static_cast<int>(BitsOf(ay) >> 52) - static_cast<int>(BitsOf(ax) >> 52);
    // At a gap above 60 bits the smaller component cannot move pi/2 or pi
    // by half an ulp. Only an angle near zero needs the tiny quotient.
    if (gap > 60)
        return Copysign(kHalfPi, y);
    if (gap < -60)
    {
        if (x < 0.0)
            return Copysign(kPi, y);
        return gap < -1075 ? Copysign(0.0, y) : y / ax;
    }
    if (ay > ax)
        return Copysign(kHalfPi - Copysign(Atan(ax / ay), x), y);

    // Equal magnitudes include both infinities and both signed zeros.
    const double angle = ax == ay ? (ax == 0.0 ? 0.0 : 0.25 * kPi) : Atan(ay / ax);
    return Copysign(Copysign(1.0, x) < 0.0 ? kPi - angle : angle, y);
}

// Sine and cosine in radians, within 0.8 ulp for |x| < 1.6e6 (see
// ReduceHalfPi); NaN at infinity. SinCos gives both for one reduction.
inline void SinCos(double x, double& s, double& c) noexcept
{
    std::int64_t n = 0;
    double rLo = 0.0;
    const double r = detail::ReduceHalfPi(x, n, rLo);
    detail::SinCosQuadrant(n, r, rLo, s, c);
}
inline double Sin(double x) noexcept
{
    double s = 0.0, c = 0.0;
    SinCos(x, s, c);
    return s;
}
inline double Cos(double x) noexcept
{
    double s = 0.0, c = 0.0;
    SinCos(x, s, c);
    return c;
}

// sin(2 pi p) and cos(2 pi p) for a phase p in turns, |p| < 2^49. Splitting
// off whole quarter turns is exact, so a phase that keeps counting up loses
// nothing to pi's rounding, and a quarter or a half turn gives exactly 1, 0
// or -1. Within 0.8 ulp.
inline void SinCosTurns(double p, double& s, double& c) noexcept
{
    double nf = 0.0;
    const std::int64_t n = detail::RoundScaled<0>(4.0 * p, nf);
    const double f = 4.0 * p - nf; // exact, |f| <= 1/2
    // r + rLo = f pi/2: f's first 26 bits times pi/2's first 27 are exact.
    const double fHi = DoubleFromBits(BitsOf(f) & 0xfffffffff8000000ull);
    constexpr double halfPiHi = 0x1.921fb54p+0; // pi/2's first 27 bits
    constexpr double halfPiLo = 0x1.10b4611a62633p-30; // pi/2 - halfPiHi, rounded
    const double r = f * kHalfPi;
    const double rLo = (fHi * halfPiHi - r) + ((f - fHi) * halfPiHi + f * halfPiLo);
    detail::SinCosQuadrant(n, r, rLo, s, c);
}
inline double SinTurns(double p) noexcept
{
    double s = 0.0, c = 0.0;
    SinCosTurns(p, s, c);
    return s;
}
inline double CosTurns(double p) noexcept
{
    double s = 0.0, c = 0.0;
    SinCosTurns(p, s, c);
    return c;
}

// sin(2 pi p) and cos(2 pi p) for a phase in turns, |p| < 2^50, about twice
// as fast as SinTurns and within 7e-9 absolute (-163 dB): the phase folded
// to |t| <= pi/2 and a Chebyshev fit of sin(t)/t in t^2
// (Tools/fit_fast_math.py). For oscillators and LFOs, not for maths that
// needs every bit.
inline double SinTurnsFast(double p) noexcept
{
    double nf = 0.0;
    detail::RoundScaled<0>(p, nf);
    const double x = p - nf; // exact, |x| <= 1/2
    const double a = Abs(x);
    const double t = kTwoPi * Copysign(Min(a, 0.5 - a), x); // sin(2 pi (1/2 - a)) = sin(2 pi a)
    const double u = t * t;
    const double u2 = u * u;
    return t * ((0.99999999569880901928 + u * -0.16666657947846011436)
                + u2 * ((0.0083330501706717732483 + u * -0.000198090174086780038)
                        + u2 * 2.6051076353347881272e-6));
}
inline double CosTurnsFast(double p) noexcept { return SinTurnsFast(p + 0.25); }

// Tangent in radians, within 1.4 ulp below pi/4, where a filter's prewarp
// tan(pi fc / fs) mostly falls and there is no reduction, and 2.5 ulp beyond
// for |x| < 1.6e6.
inline double Tan(double x) noexcept
{
    if (Abs(x) <= 0.78539816339744830962) // pi/4
        return detail::TanKernel(x);
    std::int64_t n = 0;
    double rLo = 0.0;
    const double r = detail::ReduceHalfPi(x, n, rLo);
    const double tr = detail::TanKernel(r);
    const double t = tr + rLo * (1.0 + tr * tr); // tan' = 1 + tan^2
    return (n & 1) ? -1.0 / t : t;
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
