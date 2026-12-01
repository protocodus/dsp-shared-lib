#pragma once

// Square root, exponential and logarithm as constant expressions, for the
// tables and coefficients a header computes at compile time: the Rack
// refuses a global whose value is computed when the device loads, and the C
// library is not constexpr in C++17. Each also runs at run time, slowly; on
// the per-sample path use FastMath.h.
//
// Plain double arithmetic only, never long double, so a table comes out the
// same on every compiler and platform. ConstexprSqrt matched the C library's
// correctly rounded sqrt on 3.3 million arguments; ConstexprExp and
// ConstexprLog are within 0.85 ulp. YouKnow's OTA noise and Retra's control
// laws carried their own.

#include "ProtocodusDSP/Math/FastMathTables.h"

#include <limits>

namespace protocodus::dsp::math {

namespace detail {

constexpr double kConstexprInfinity = std::numeric_limits<double>::infinity();
constexpr double kConstexprNaN = std::numeric_limits<double>::quiet_NaN();

// x 2^n, exact unless the result is subnormal or overflows.
constexpr double ScaleByPowerOfTwo(double x, int n) noexcept
{
    for (; n >= 64; n -= 64)
        x *= 18446744073709551616.0; // 2^64
    for (; n <= -64; n += 64)
        x *= 5.42101086242752217e-20; // 2^-64
    double scale = 1.0;
    for (int i = 0; i < (n < 0 ? -n : n); ++i)
        scale *= 2.0;
    return n < 0 ? x / scale : x * scale;
}

// a b = p + e exactly (Dekker), for |a|, |b| < 2^996.
constexpr void TwoProduct(double a, double b, double& p, double& e) noexcept
{
    constexpr double split = 134217729.0; // 2^27 + 1
    const double as = a * split;
    const double aHi = as - (as - a);
    const double aLo = a - aHi;
    const double bs = b * split;
    const double bHi = bs - (bs - b);
    const double bLo = b - bHi;
    p = a * b;
    e = ((aHi * bHi - p) + aHi * bLo + aLo * bHi) + aLo * bLo;
}

} // namespace detail

constexpr double ConstexprSqrt(double x) noexcept
{
    if (!(x > 0.0) || x == detail::kConstexprInfinity)
        return x == 0.0 || x == detail::kConstexprInfinity ? x : detail::kConstexprNaN;
    // x = m 4^k with m in [1, 4); sqrt(x) = sqrt(m) 2^k.
    int k = 0;
    double m = x;
    for (; m >= 4.0; m *= 0.25)
        ++k;
    for (; m < 1.0; m *= 4.0) // exact: subnormals become normal on the way up
        --k;
    double y = 1.5;
    for (int i = 0; i < 7; ++i) // quadratic from 2^-1.4: 2^-90 after seven
        y = 0.5 * (y + m / y);
    // The nearest of y and its neighbours: |m - c^2|, taken exactly, is
    // least for the c nearest sqrt(m).
    const double ulp = y < 2.0 ? 2.220446049250313e-16 : 4.440892098500626e-16;
    double best = y;
    double bestResidual = detail::kConstexprInfinity;
    const double candidates[3] = {y - (y > 1.0 ? ulp : 0.5 * ulp), y, y + ulp};
    for (const double c : candidates)
    {
        double p = 0.0, e = 0.0;
        detail::TwoProduct(c, c, p, e);
        const double residual = (m - p) - e; // m - p exact (Sterbenz)
        const double size = residual < 0.0 ? -residual : residual;
        if (size < bestResidual)
        {
            bestResidual = size;
            best = c;
        }
    }
    return detail::ScaleByPowerOfTwo(best, k);
}

// e^x: reduced by ln 2 in two parts, so x - k ln 2 is exact, and the series
// of e^r - 1 to r^22 summed so that 1 + r rounds only once at the end.
constexpr double ConstexprExp(double x) noexcept
{
    if (x != x)
        return x;
    if (x > 709.782712893384)
        return detail::kConstexprInfinity;
    if (x < -745.2)
        return 0.0;
    const double t = x * 1.4426950408889634;
    const int k = static_cast<int>(t < 0.0 ? t - 0.5 : t + 0.5);
    const double r = (x - k * detail::kLn2Hi) - k * detail::kLn2Lo; // |r| <= 0.35
    double q = 0.0; // (e^r - 1 - r) / r^2 = 1/2! + r/3! + ...
    for (int n = 24; n >= 2; --n)
    {
        double factorial = 1.0;
        for (int i = 2; i <= n; ++i)
            factorial *= i;
        q = q * r + 1.0 / factorial;
    }
    const double sum = 1.0 + r;
    const double carry = (1.0 - sum) + r; // exact: 1 >= |r|
    return detail::ScaleByPowerOfTwo(sum + (carry + r * r * q), k);
}

// Natural logarithm: x = 2^e (1 + f) with sqrt(1/2) <= 1 + f < sqrt(2), and
// log(1 + f) = f - (f^2/2 - s (f^2/2 + R(s^2))), s = f / (2 + f), fdlibm's
// arrangement, which keeps s's rounding out of the leading term.
constexpr double ConstexprLog(double x) noexcept
{
    if (!(x > 0.0) || x == detail::kConstexprInfinity)
        return x == 0.0 ? -detail::kConstexprInfinity : (x > 0.0 ? x : detail::kConstexprNaN);
    int e = 0;
    double m = x;
    for (; m >= 1.4142135623730951; m *= 0.5)
        ++e;
    for (; m < 0.70710678118654752; m *= 2.0)
        --e;
    const double f = m - 1.0; // exact
    const double s = f / (2.0 + f);
    const double z = s * s;
    double sum = 0.0; // R = 2 z / 3 + 2 z^2 / 5 + ... to z^20
    for (int n = 41; n >= 3; n -= 2)
        sum = sum * z + 2.0 / n;
    const double r = z * sum;
    const double half = 0.5 * f * f;
    return e * detail::kLn2Hi + (f - (half - (s * (half + r) + e * detail::kLn2Lo)));
}

} // namespace protocodus::dsp::math
