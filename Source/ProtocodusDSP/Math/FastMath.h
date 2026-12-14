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
constexpr float kInfinityF = std::numeric_limits<float>::infinity();
constexpr float kNaNF = std::numeric_limits<float>::quiet_NaN();
constexpr float kPiF = 3.14159265358979323846f;
constexpr float kHalfPiF = 1.57079632679489661923f;
constexpr double kLog10_2Hi = 0x1.3441350000000p-2;
constexpr double kLog10_2Lo = 0x1.3ef3fde623e25p-31;
constexpr double kLog10_2_128Hi = 0x1.3441350a00000p-9;
constexpr double kLog10_2_128Lo = -0x1.0c0219dc1da99p-46;
constexpr double kLog2_10 = 0x1.a934f0979a371p+1;
constexpr double kInvSqrtPi = 0.56418958354775628695;

// Degree-23 odd polynomial (degree-10 in s = x^2) for tanh(x) on |x| < 0.625,
// evaluated in Estrin form (4 fused steps deep, no division).
constexpr double kTanhEstrin0  = -3.33333333333333148e-01;
constexpr double kTanhEstrin1  =  1.33333333333261500e-01;
constexpr double kTanhEstrin2  = -5.39682539613069168e-02;
constexpr double kTanhEstrin3  =  2.18694882598293727e-02;
constexpr double kTanhEstrin4  = -8.86322982774347123e-03;
constexpr double kTanhEstrin5  =  3.59205896987225019e-03;
constexpr double kTanhEstrin6  = -1.45530928769224970e-03;
constexpr double kTanhEstrin7  =  5.87437278861239988e-04;
constexpr double kTanhEstrin8  = -2.30776158678562397e-04;
constexpr double kTanhEstrin9  =  7.95995556195767229e-05;
constexpr double kTanhEstrin10 = -1.72448740671528368e-05;

// Table-free minimax polynomial Q_5(t) for log2(1 + t) = t + t*(t - 1)*Q_5(t)
// on [0, 1), keeping endpoints exact (f(0) = 0, f(1) = 1), strictly monotonic,
// and within 5.0e-7 without division.
constexpr double kLog2FastQ0 = -4.42657077559841239e-01;
constexpr double kLog2FastQ1 =  2.77754439722133539e-01;
constexpr double kLog2FastQ2 = -1.94803602738011367e-01;
constexpr double kLog2FastQ3 =  1.28389038388351362e-01;
constexpr double kLog2FastQ4 = -6.20931989145069724e-02;
constexpr double kLog2FastQ5 =  1.47837789075615077e-02;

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
// while |n| < 2^20, that is |x| < 1.6e6, and r + rLo within 2^-100 of
// x - n pi/2 there, which is near r's last bit only where x comes within
// 1e-12 of a multiple of pi/2. Beyond that the result degrades, and from
// 2^51 n means nothing.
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

// Single-precision atan(|x|) on [0, +inf), within 3 ulp.
inline float AtanPositiveF(float a) noexcept
{
    float base = 0.0f;
    float t = a;
    if (a > 2.41421356f)
    {
        base = kHalfPiF;
        t = -1.0f / a;
    }
    else if (a > 0.41421356f)
    {
        base = 0.25f * kPiF;
        t = (a - 1.0f) / (a + 1.0f);
    }
    const float u = t * t;
    const float poly = 0.9999999993712282f + u * (-0.33333306893048514f + u * (0.19998183041083206f
                     + u * (-0.14239532669648974f + u * (0.10569828806414448f + u * -0.06026305227658459f))));
    return base + t * poly;
}

inline float LogEdgeF(float x) noexcept { return x == 0.0f ? -kInfinityF : (x > 0.0f ? x : kNaNF); }

inline int LogNaturalPartsF(float x, float& logM) noexcept
{
    int e = 0;
    if (x < 1.17549435e-38f)
    {
        x *= 16777216.0f;
        e = -24;
    }
    const std::uint32_t bits = BitsOf(x);
    e += static_cast<int>(bits >> 23) - 127;
    float m = FloatFromBits((bits & 0x007fffffu) | 0x3f800000u);
    if (m >= 1.41421356f)
    {
        m *= 0.5f;
        ++e;
    }
    const float u = (m - 1.0f) / (m + 1.0f);
    const float z = u * u;
    logM = 2.0f * u * (1.0f + z * ((1.0f / 3.0f) + z * (0.2f + z * ((1.0f / 7.0f) + z * (1.0f / 9.0f)))));
    return e;
}

// Table-free positive log2(x) via [1/sqrt(2), sqrt(2)] mantissa reduction and
// odd minimax polynomial in u = (m - 1) / (m + 1) (max error < 3e-9 for finite x > 0).
inline double Log2FastPos(double x) noexcept
{
    int bias = 0;
    if (x < 2.2250738585072014e-308)
    {
        x *= 4503599627370496.0;
        bias = -52;
    }
    const std::uint64_t bits = BitsOf(x);
    int e = static_cast<int>(bits >> 52) - 1023 + bias;
    std::uint64_t mant = bits & 0x000fffffffffffffull;
    if (mant >= 0x0006a09e667f3bcdull) // sqrt(2) - 1
    {
        ++e;
        mant |= 0x3fe0000000000000ull; // [1/sqrt(2), 1)
    }
    else
    {
        mant |= 0x3ff0000000000000ull; // [1, sqrt(2))
    }
    const double m = DoubleFromBits(mant);
    const double u = (m - 1.0) / (m + 1.0);
    const double u2 = u * u;
    return static_cast<double>(e)
         + u * (2.8853900798033369 + u2 * (0.96179883880138539
                + u2 * (0.57671518608320949 + u2 * 0.43171769614164396)));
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
// (2^-1022), and infinity only above ln of the largest double.
inline double Exp(double x) noexcept
{
    if (!(x > -708.39))
        return x == x ? 0.0 : x;
    if (!(x <= 709.782712893384)) // ln(DBL_MAX) rounded down: e^x is still finite
        return detail::kInfinity;
    double kf = 0.0;
    const std::int64_t k = detail::RoundScaled<0>(x * (128.0 * kLog2e), kf);
    // kf ln2_hi / 128 is exact, and so is x less it; |r| <= 0.0028.
    const double r = (x - kf * (detail::kLn2Hi / 128.0)) - kf * (detail::kLn2Lo / 128.0);
    // e^r - 1 by its series to r^5: the first term left out is below 5.4e-19.
    const double r2 = r * r;
    const double p = r + r2 * ((0.5 + r * (1.0 / 6.0)) + r2 * (1.0 / 24.0 + r * (1.0 / 120.0)));
    if (k >= 131072) // x from 709.78: 2^(k/128) alone overflows, e^x does not
        return 2.0 * detail::FromExp2Table(k - 128, p);
    return detail::FromExp2Table(k, p);
}

// Natural logarithm, within 0.76 ulp: log(x) = e ln 2 + log(c) + log(1 + u),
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

// Base-2 logarithm, within 0.9 ulp, as Log with the table's log2(c) and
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
// |y log2 x|, sets the error (4e-15 for x^1.5 up to x = 1000). x^0 is 1 for
// every x, infinity and NaN included, as in C.
inline double Pow(double x, double y) noexcept
{
    if (y == 0.0 || x == 1.0)
        return 1.0;
    if (x == 0.0)
    {
        if (y != y)
            return y;
        return y > 0.0 ? 0.0 : detail::kInfinity;
    }
    return Exp2(y * Log2(x));
}

// Table-free 2^y via IEEE-754 exponent scaling + degree-6 minimax polynomial on
// [-0.5, 0.5] (measured worst relative error 2.53e-9 near y = 560.5, bound 3e-9 on [-1022, 1023.99]).
// Returns 0 below -1022 (and NaN for NaN), +inf from 1023.99609375.
inline double Exp2Fast(double y) noexcept
{
    if (!(y > -1022.0))
        return y == y ? 0.0 : y;
    if (!(y < 1023.99609375))
        return detail::kInfinity;
    if (y > 1023.0)
        return 2.0 * Exp2Fast(y - 1.0);
    const double rounded = (y + 6755399441055744.0) - 6755399441055744.0;
    const double f = y - rounded;
    const std::int64_t k = static_cast<std::int64_t>(rounded);
    const double scale = DoubleFromBits(static_cast<std::uint64_t>(k + 1023) << 52);
    const double p = 1.0000000000000002 + f * (0.69314720670283336
                   + f * (0.2402265092228959 + f * (0.055503272266699183
                   + f * (0.0096180566784577273 + f * (0.0013400428177711935
                   + f * 0.00015461444721026165)))));
    return p * scale;
}

// Table-free positive power x^exp via IEEE-754 decomposition + minimax
// log2/exp2 (max relative error < 5e-9 for x > 1e-30, |exp| < 4). Returns 0 for
// x <= 1e-30 (except exp == 0 -> 1) and handles +inf/NaN cleanly.
inline double PowFast(double x, double exp) noexcept
{
    if (x > 1.0e-30 && x < detail::kInfinity)
        return Exp2Fast(exp * detail::Log2FastPos(x));
    if (exp == 0.0)
        return 1.0;
    if (x == detail::kInfinity)
        return exp > 0.0 ? detail::kInfinity : 0.0;
    return 0.0;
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

// Division-free Estrin hyperbolic tangent on |x| < 0.625 (from Ceres),
// falling back to Tanh(x) beyond. Ideal for Newton/RK4 inner loops where
// floating-point division stalls the serial dependency chain.
inline double TanhEstrin(double x) noexcept
{
    if (Abs(x) < 0.625)
    {
        const double s = x * x;
        const double s2 = s * s;
        const double s4 = s2 * s2;
        const double p01 = detail::kTanhEstrin0 + s * detail::kTanhEstrin1;
        const double p23 = detail::kTanhEstrin2 + s * detail::kTanhEstrin3;
        const double p45 = detail::kTanhEstrin4 + s * detail::kTanhEstrin5;
        const double p67 = detail::kTanhEstrin6 + s * detail::kTanhEstrin7;
        const double p89 = detail::kTanhEstrin8 + s * detail::kTanhEstrin9;
        const double p03 = p01 + s2 * p23;
        const double p47 = p45 + s2 * p67;
        const double p8a = p89 + s2 * detail::kTanhEstrin10;
        const double r = (p03 + s4 * p47) + (s4 * s4) * p8a;
        return x * (1.0 + s * r);
    }
    return Tanh(x);
}

// Table-free log2(x) without libm calls or division, within 5.0e-7 error for
// positive x, strictly monotonic, and exact at powers of two (Log2Fast(2^k) == k).
inline double Log2Fast(double x) noexcept
{
    if (!(x > 0.0 && x < detail::kInfinity))
        return detail::LogEdge(x);
    int bias = 0;
    if (x < 2.2250738585072014e-308)
    {
        x *= 4503599627370496.0;
        bias = -52;
    }
    const std::uint64_t bits = BitsOf(x);
    const int exponent = static_cast<int>((bits >> 52) & 0x7ffull) - 1023 + bias;
    const double m = DoubleFromBits((bits & 0x000fffffffffffffull) | 0x3ff0000000000000ull);
    const double t = m - 1.0;
    const double q = detail::kLog2FastQ0 + t * (detail::kLog2FastQ1 + t * (detail::kLog2FastQ2
        + t * (detail::kLog2FastQ3 + t * (detail::kLog2FastQ4 + t * detail::kLog2FastQ5))));
    const double poly = t + (t * (t - 1.0)) * q;
    return static_cast<double>(exponent) + poly;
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

// Sine and cosine in radians, within 0.8 ulp for |x| < 1.6e6, and 1.1 ulp
// where the result is below 1e-12 and the reduction's last bits reach it
// (see ReduceHalfPi); NaN at infinity. SinCos gives both for one reduction.
// Outside that domain the error grows (6.6e-10 from 2^23, 0.125 at 2^50),
// and from 2^52 the result is meaningless and can leave [-1, 1]
// (Sin(1e20) = 2.7e27): reduce a growing phase first, or use SinTurns.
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

// Tangent in radians, within 1.6 ulp below pi/4, where a filter's prewarp
// tan(pi fc / fs) mostly falls and there is no reduction, and 2.5 ulp beyond
// for |x| < 1.6e6. Beyond that it degrades as Sin does, and from 2^52 the
// result is meaningless.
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

// Decibels to amplitude/power gain and back.
inline double DecibelsToGain(double decibels) noexcept
{
    return Exp2(decibels * 0.16609640474436811739); // log2(10) / 20
}
inline double GainToDecibels(double gain) noexcept
{
    return Log2(gain) * 6.0205999132796239042; // 20 / log2(10)
}
inline double GainToDecibelsFast(double gain) noexcept
{
    return Log2Fast(gain) * 6.0205999132796239042; // 20 / log2(10), < 3e-6 dB error
}
inline double DecibelsToPower(double decibels) noexcept
{
    return Exp2(decibels * 0.33219280948873623479); // log2(10) / 10
}
inline double PowerToDecibels(double power) noexcept
{
    return Log2(power) * 3.0102999566398119521; // 10 / log2(10)
}
inline double PowerToDecibelsFast(double power) noexcept
{
    return Log2Fast(power) * 3.0102999566398119521; // 10 / log2(10), < 1.5e-6 dB error
}

// e^x - 1, preserving precision near 0 (within 2 ulp everywhere).
inline double Expm1(double x) noexcept
{
    if (x != x || x == 0.0)
        return x;
    if (x <= -40.0)
        return -1.0;
    if (x > 709.782712893384) // where Exp(x) is infinite
        return detail::kInfinity;
    const double a = Abs(x);
    // The series to 0.01 (the first term left out, x^8/8!, is below 3e-19 x),
    // then the table to 0.69, where 2^(k/128) s - 1 is exact (Sterbenz). Each
    // would lose up to 2.5 ulp in the other's place: the table cancels at
    // k = +-1 and +-2, and from 0.22 Exp(x) - 1 rounds e^x in a binade two
    // above its result's.
    if (a < 0.01)
    {
        const double x2 = x * x;
        return x + x2 * (0.5 + x * ((1.0 / 6.0) + x * ((1.0 / 24.0)
               + x * ((1.0 / 120.0) + x * ((1.0 / 720.0) + x * (1.0 / 5040.0))))));
    }
    if (a < 0.69)
    {
        double kf = 0.0;
        const std::int64_t k = detail::RoundScaled<0>(x * (128.0 * kLog2e), kf);
        const double r = (x - kf * (detail::kLn2Hi / 128.0)) - kf * (detail::kLn2Lo / 128.0);
        const double r2 = r * r;
        const double p = r + r2 * ((0.5 + r * (1.0 / 6.0)) + r2 * (1.0 / 24.0 + r * (1.0 / 120.0)));
        const detail::Exp2Entry& t = detail::kExp2Table[k & 127];
        const double s = PowerOfTwo(static_cast<int>(k >> 7));
        return (t.hi * s - 1.0) + (t.hi * p + t.lo) * s;
    }
    return Exp(x) - 1.0;
}

// Base-10 logarithm, within 1.6 ulp across the normal range: Log2's error,
// scaled by log10(2), can span up to two of the result's ulps.
inline double Log10(double x) noexcept
{
    if (!(x > 0.0 && x < detail::kInfinity))
        return detail::LogEdge(x);
    const double y = Log2(x);
    const double yHi = DoubleFromBits(BitsOf(y) & 0xfffffffff8000000ull);
    return yHi * detail::kLog10_2Hi + ((y - yHi) * detail::kLog10_2Hi + y * detail::kLog10_2Lo);
}

// 10^x, within 1 ulp across the normal range.
inline double Exp10(double x) noexcept
{
    if (!(x > -307.65265556858878))
        return x == x ? 0.0 : x;
    if (!(x < 308.2535))
        return detail::kInfinity;
    double kf = 0.0;
    const std::int64_t k = detail::RoundScaled<0>(x * (128.0 * detail::kLog2_10), kf);
    const double r = ((x - kf * detail::kLog10_2_128Hi) - kf * detail::kLog10_2_128Lo) * detail::kLog2_10;
    const double r2 = r * r;
    const double p = r * ((6.93147180559945309417e-01 + r * 2.40226506959100710066e-01)
                          + r2 * ((5.55041086648215799531e-02 + r * 9.61812910762847723198e-03)
                                  + r2 * 1.33335581464284434234e-03));
    return detail::FromExp2Table(k, p);
}

// Hyperbolic sine, within 2.4 ulp across the finite range.
inline double Sinh(double x) noexcept
{
    if (x != x || x == 0.0)
        return x;
    const double a = Abs(x);
    if (a < 1.0e-4)
    {
        const double z = x * x;
        return x + x * z * ((1.0 / 6.0) + z * ((1.0 / 120.0) + z * (1.0 / 5040.0)));
    }
    if (a < 20.0)
    {
        const double t = Expm1(a);
        return Copysign(0.5 * (t + t / (1.0 + t)), x);
    }
    if (a <= 709.0)
        return Copysign(0.5 * Exp(a), x);
    const double half = Exp(0.5 * a);
    return Copysign((0.5 * half) * half, x);
}

// Hyperbolic cosine, within 2 ulp across the finite range.
inline double Cosh(double x) noexcept
{
    if (x != x)
        return x;
    const double a = Abs(x);
    if (a < 1.0e-4)
    {
        const double z = x * x;
        return 1.0 + z * (0.5 + z * ((1.0 / 24.0) + z * (1.0 / 720.0)));
    }
    if (a < 22.0)
    {
        const double e = Exp(a);
        return 0.5 * (e + 1.0 / e);
    }
    if (a <= 709.0)
        return 0.5 * Exp(a);
    const double half = Exp(0.5 * a);
    return (0.5 * half) * half;
}

// Inverse hyperbolic sine, within 5 ulp: Log1p's error, largest where
// its argument nears 0.25 (|x| near 0.22).
inline double Asinh(double x) noexcept
{
    if (x != x || x == 0.0)
        return x;
    const double a = Abs(x);
    if (a < 3.725290298461914e-9) // 2^-28
        return x;
    double result = 0.0;
    if (a < 0.5)
        result = Log1p(a + (a * a) / (1.0 + Sqrt(1.0 + a * a)));
    else if (a < 268435456.0) // 2^28
        result = Log(a + Sqrt(a * a + 1.0));
    else
        result = Log(a) + kLn2;
    return Copysign(result, x);
}

// Inverse hyperbolic tangent for |x| <= 1, within 3.1 ulp: Log1p's error,
// largest just above 0.1716, where Log1p takes over from the series.
inline double Atanh(double x) noexcept
{
    if (x != x || x == 0.0)
        return x;
    const double a = Abs(x);
    if (a > 1.0)
        return detail::kNaN;
    if (a == 1.0)
        return Copysign(detail::kInfinity, x);
    if (a <= 0.1716)
        return 0.5 * detail::TwiceAtanh(x);
    return Copysign(0.5 * Log1p((2.0 * a) / (1.0 - a)), x);
}

// Arcsine on [-1, 1], within 3.5 ulp, most just above |x| = 0.5, where the
// result, pi/2 - 2 atan(...), is half of 2 atan(...) and carries its error.
inline double Asin(double x) noexcept
{
    if (x != x || x == 0.0)
        return x;
    const double a = Abs(x);
    if (a > 1.0)
        return detail::kNaN;
    if (a < 7.450580596923828e-9) // 2^-27
        return x;
    if (a <= 0.5)
        return Copysign(Atan(a / Sqrt((1.0 - a) * (1.0 + a))), x);
    return Copysign(kHalfPi - 2.0 * Atan(Sqrt((1.0 - a) / (1.0 + a))), x);
}

// Arccosine on [-1, 1], within 3 ulp.
inline double Acos(double x) noexcept
{
    if (x != x)
        return x;
    const double a = Abs(x);
    if (a > 1.0)
        return detail::kNaN;
    if (x > 0.5)
        return 2.0 * Atan(Sqrt((1.0 - x) / (1.0 + x)));
    if (x < -0.5)
        return kPi - 2.0 * Atan(Sqrt((1.0 + x) / (1.0 - x)));
    return kHalfPi - Asin(x);
}

// Cube root, within 1 ulp across subnormals, normals, +-0, +-inf, and NaN.
inline double Cbrt(double x) noexcept
{
    if (x == 0.0 || !IsFinite(x))
        return x;
    double a = Abs(x);
    double scale = 1.0;
    // The last step's y (a - y^3), about a^(4/3) 2^-52, overflows from
    // a = 2^806 and loses bits to underflow below 2^-727, so the ends are
    // scaled from 2^768 and 2^-700. Scaling by 2^(3k) moves the first guess
    // and every step by exactly 2^k, so the result is the same bits either way.
    if (a < 0x1.0p-700)
    {
        a *= 0x1.0p900;
        scale = 0x1.0p-300;
    }
    else if (a > 0x1.0p768)
    {
        a *= 0x1.0p-900;
        scale = 0x1.0p300;
    }
    double y = DoubleFromBits(BitsOf(a) / 3u + 0x2a9f7893e2e3d000ull);
    for (int i = 0; i < 2; ++i)
    {
        const double y3 = y * y * y;
        y *= (y3 + 2.0 * a) / (2.0 * y3 + a);
    }
    const double y3 = y * y * y;
    y += y * (a - y3) / (2.0 * y3 + a);
    return Copysign(y * scale, x);
}

// Euclidean hypotenuse sqrt(x^2 + y^2) without intermediate overflow or underflow.
inline double Hypot(double x, double y) noexcept
{
    const double ax = Abs(x), ay = Abs(y);
    if (ax == detail::kInfinity || ay == detail::kInfinity)
        return detail::kInfinity;
    if (ax != ax || ay != ay)
        return detail::kNaN;
    double hi = Max(ax, ay);
    double lo = Min(ax, ay);
    if (hi == 0.0)
        return 0.0;
    if (hi > 0x1.0p500)
    {
        hi *= 0x1.0p-600;
        lo *= 0x1.0p-600;
        return Sqrt(hi * hi + lo * lo) * 0x1.0p600;
    }
    if (hi < 0x1.0p-500)
    {
        hi *= 0x1.0p600;
        lo *= 0x1.0p600;
        return Sqrt(hi * hi + lo * lo) * 0x1.0p-600;
    }
    return Sqrt(hi * hi + lo * lo);
}

// Complementary error function erfc(x), within ~1e-15 relative error across
// (-inf, +inf) via centered Chebyshev fits (mpmath 50-digit precision).
inline double Erfc(double x) noexcept
{
    if (x != x)
        return x;
    if (x <= -6.0)
        return 2.0;
    if (x >= 28.0)
        return 0.0;
    const double a = Abs(x);
    if (a < 0.875)
    {
        const double u = a * a;
        const double erfVal = a * (1.1283791670955126 + u * (-0.3761263890318374 + u * (0.11283791670954353
                            + u * (-0.026866170644942594 + u * (0.005223977623059443 + u * (-0.0008548326845690305
                            + u * (0.00012055324561705379 + u * (-1.492538720169797e-05 + u * (1.6456607597388118e-06
                            + u * (-1.6289242608284092e-07 + u * (1.4122777660357666e-08 + u * -8.666276629203472e-10)))))))))));
        return x < 0.0 ? 1.0 + erfVal : 1.0 - erfVal;
    }
    const double z = DoubleFromBits(BitsOf(a) & 0xffffffff00000000ull);
    const double h = Exp(-0.5 * z * z);
    const double e = Exp((z - a) * (z + a));
    double pos = 0.0;
    if (a < 1.6)
    {
        const double s = (a - 1.2375) * 2.7586206896551726;
        const double scaled = 0.37044997533270424 + s * (-0.07667436082831279 + s * (0.014283803018232968
                            + s * (-0.0024452436449216406 + s * (0.00039002998708096207 + s * (-5.854211329864226e-05
                            + s * (8.33025020809414e-06 + s * (-1.1302574469722234e-06 + s * (1.4690629913255248e-07
                            + s * (-1.8360603423143687e-08 + s * (2.211873077414064e-09 + s * (-2.5794849508611704e-10
                            + s * (3.040653860419037e-11 + s * -3.332002928944344e-12))))))))))));
        pos = h * (h * (e * scaled));
    }
    else
    {
        const double t = 1.0 / a;
        double asym = 0.0;
        if (a < 3.2)
        {
            const double s = (t - 0.46875) * 6.4;
            asym = 0.9145457513872228 + s * (-0.04557406356023333 + s * (-0.0020959432092700183
                 + s * (0.0008988801469603235 + s * (-0.00012115472892805729 + s * (5.3695070648046e-06
                 + s * (1.7277716796459338e-06 + s * (-5.55868791108653e-07 + s * (9.127471993200305e-08
                 + s * (-7.216547600689812e-09 + s * (-9.720058403461202e-10 + s * (5.303163322801884e-10
                 + s * (-1.2541810004951879e-10 + s * (1.884562139003724e-11 + s * (-3.5141584904533826e-13
                 + s * -5.519099519638651e-13))))))))))))));
        }
        else if (a < 7.0)
        {
            const double s = (t - 0.22767857142857142) * 11.789473684210526;
            asym = 0.9758741159872013 + s * (-0.016782303950790355 + s * (-0.0023277639361166903
                 + s * (0.0002385818279387702 + s * (5.003322973175708e-07 + s * (-2.5553466577655912e-06
                 + s * (2.739996705198798e-07 + s * (3.149610793870297e-09 + s * (-4.8616193457248694e-09
                 + s * (6.587489347247596e-10 + s * (-9.759894570634912e-12 + s * (-1.2054167371351775e-11
                 + s * (2.2375597581998792e-12 + s * -1.2108334028652766e-13))))))))))));
        }
        else
        {
            const double s = (t - 0.08928571428571429) * 18.666666666666668;
            asym = 0.9960607701284331 + s * (-0.004672067969835649 + s * (-0.0013368720007246324
                 + s * (3.7375641935525746e-05 + s * (4.547561061956972e-06 + s * (-3.44146020629588e-07
                 + s * (-1.7474798928519047e-08 + s * (3.4932113819349964e-09 + s * (-1.3013360896531422e-11
                 + s * (-3.547414521141251e-11 + s * (2.1666264080731624e-12 + s * 2.943533110107007e-13))))))))));
        }
        pos = h * (h * (e * asym * t * detail::kInvSqrtPi));
    }
    return x < 0.0 ? 2.0 - pos : pos;
}

// Single-precision fast overloads, each within the float ulps beside it.

// 2^x, within 1.5 ulp.
inline float Exp2(float x) noexcept
{
    if (!(x >= -150.0f))
        return x == x ? 0.0f : x;
    if (!(x < 128.0f))
        return detail::kInfinityF;
    const float shifted = x + 12582912.0f; // 1.5 * 2^23
    const float kf = shifted - 12582912.0f;
    const int k = static_cast<int>(kf);
    const float r = x - kf;
    const float p = 1.0f + r * (0.6931472067028326f + r * (0.24022650922288757f + r * (0.05550327226670302f
                  + r * (0.009618056678524637f + r * (0.0013400428177615838f + r * 0.0001546144469856913f)))));
    const int k1 = k >> 1;
    const int k2 = k - k1;
    const float s1 = FloatFromBits(static_cast<std::uint32_t>(k1 + 127) << 23);
    const float s2 = FloatFromBits(static_cast<std::uint32_t>(k2 + 127) << 23);
    return (p * s1) * s2;
}

// e^x, within 1.5 ulp.
inline float Exp(float x) noexcept
{
    if (!(x > -104.0f))
        return x == x ? 0.0f : x;
    if (!(x < 88.722839f))
        return detail::kInfinityF;
    const float shifted = x * 1.4426950408889634f + 12582912.0f;
    const float kf = shifted - 12582912.0f;
    const int k = static_cast<int>(kf);
    const float r = (x - kf * 0.693145751953125f) - kf * 1.4286068203094173e-06f;
    const float p = 1.0f + r * (1.000000037716214f + r * (0.5000000047117757f + r * (0.16666415514653277f
                  + r * (0.04166635289677516f + r * (0.008375126398153335f + r * 0.0013941108433972674f)))));
    const int k1 = k >> 1;
    const int k2 = k - k1;
    const float s1 = FloatFromBits(static_cast<std::uint32_t>(k1 + 127) << 23);
    const float s2 = FloatFromBits(static_cast<std::uint32_t>(k2 + 127) << 23);
    return (p * s1) * s2;
}

// Natural logarithm, within 2.9 ulp, most for x from 0.71 to 1.41, where
// the series' float rounding is the whole result.
inline float Log(float x) noexcept
{
    if (!(x > 0.0f && x < detail::kInfinityF))
        return detail::LogEdgeF(x);
    float logM = 0.0f;
    const float ef = static_cast<float>(detail::LogNaturalPartsF(x, logM));
    return ef * 0.693145751953125f + (ef * 1.4286068203094173e-06f + logM);
}

// Base-2 logarithm, within 4 ulp: Log's error and log2(e)'s rounding.
inline float Log2(float x) noexcept
{
    if (!(x > 0.0f && x < detail::kInfinityF))
        return detail::LogEdgeF(x);
    float logM = 0.0f;
    const float ef = static_cast<float>(detail::LogNaturalPartsF(x, logM));
    return ef + logM * static_cast<float>(kLog2e);
}

// Sine and cosine for |x| < 1.6e6 (beyond, as the double SinCos), within
// 2.1 ulp where the result is at least 1/1024 and 8.9e-8 absolute
// everywhere: near a zero the reduction's float rounding is more than a
// small result's ulp.
inline void SinCos(float x, float& s, float& c) noexcept
{
    if (!IsFinite(x))
    {
        s = detail::kNaNF;
        c = detail::kNaNF;
        return;
    }
    if (x == 0.0f)
    {
        s = x;
        c = 1.0f;
        return;
    }
    if (Abs(x) > 1024.0f)
    {
        double ds = 0.0, dc = 0.0;
        SinCos(static_cast<double>(x), ds, dc);
        s = static_cast<float>(ds);
        c = static_cast<float>(dc);
        return;
    }
    const float shifted = x * 0.63661977236758134308f + 12582912.0f;
    const float nf = shifted - 12582912.0f;
    const int n = static_cast<int>(nf);
    const float r = ((x - nf * 1.57080078125f) - nf * -4.410743713378906e-06f) - nf * -4.3711390001862426e-08f;
    const float z = r * r;
    const float sine = r * (0.9999999969177036f + z * (-0.16666650673996775f
                     + z * (0.00833203578559731f + z * -0.000195039042508408f)));
    const float cosine = 0.9999999999524894f + z * (-0.4999999961485761f + z * (0.041666616692532826f
                       + z * (-0.0013886617999647076f + z * 2.4379831251175367e-05f)));
    const float a = (n & 1) ? cosine : sine;
    const float b = (n & 1) ? sine : cosine;
    s = (n & 2) ? -a : a;
    c = ((n + 1) & 2) ? -b : b;
}

// Modified Bessel function of the first kind, order zero: I_0(x), within
// 5e-15 up to 60 and 5e-14 (the terms' rounding adding up) to 713.98, where
// it overflows to infinity. Used by
// Kaiser-windowed FIR/interpolation table design at setup time. The series
// needs about x/1.5 terms for large x (480 at 713), so the cap is set where
// it never binds: 64 terms would cut it short from x = 55.6 (-0.4% at 100).
inline double BesselI0(double x) noexcept
{
    const double halfSquare = 0.25 * x * x;
    double term = 1.0;
    double sum = 1.0;
    for (int k = 1; k < 512 && term >= 1.0e-18 * sum; ++k)
    {
        term *= halfSquare / (static_cast<double>(k) * static_cast<double>(k));
        sum += term;
    }
    return sum;
}

// Four-quadrant arctangent, within 3.5 ulp.
inline float Atan2(float y, float x) noexcept
{
    if (x != x || y != y)
        return detail::kNaNF;
    const float ax = Abs(x), ay = Abs(y);
    const int gap = static_cast<int>(BitsOf(ay) >> 23) - static_cast<int>(BitsOf(ax) >> 23);
    if (gap > 30)
        return Copysign(detail::kHalfPiF, y);
    if (gap < -30)
    {
        if (x < 0.0f)
            return Copysign(detail::kPiF, y);
        return gap < -150 ? Copysign(0.0f, y) : y / ax;
    }
    if (ay > ax)
        return Copysign(detail::kHalfPiF - Copysign(detail::AtanPositiveF(ax / ay), x), y);
    const float angle = ax == ay ? (ax == 0.0f ? 0.0f : 0.25f * detail::kPiF) : detail::AtanPositiveF(ay / ax);
    return Copysign(Copysign(1.0f, x) < 0.0f ? detail::kPiF - angle : angle, y);
}

} // namespace protocodus::dsp::math
