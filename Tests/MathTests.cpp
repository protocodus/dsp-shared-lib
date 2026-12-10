// ProtocodusDSP.Math: each function in Math/ against the C library over its
// working range, with the error bound its header states.

#include "Check.h"

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/Complex.h"
#include "ProtocodusDSP/Math/ConstexprMath.h"
#include "ProtocodusDSP/Math/CpuFeatures.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/LinearAlgebra.h"
#include "ProtocodusDSP/Math/Random.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <memory>
#include <new>

namespace m = protocodus::dsp::math;

namespace {

struct Sweep
{
    double from, to;
    int steps;
};

// Largest relative error of `fast` against `reference` over the sweep, with
// an absolute floor so a zero crossing does not divide by zero.
double WorstError(const char* name, double (*fast)(double), double (*reference)(double), Sweep sweep,
                  double absoluteFloor, double bound)
{
    double worst = 0.0;
    double where = sweep.from;
    for (int i = 0; i <= sweep.steps; ++i)
    {
        const double x = sweep.from + (sweep.to - sweep.from) * i / sweep.steps;
        const long double exact = reference(x);
        const long double got = fast(x);
        const long double scale = std::fabs(exact) > absoluteFloor ? std::fabs(exact) : absoluteFloor;
        const double error = static_cast<double>(std::fabs(got - exact) / scale);
        if (!(error <= worst))
        {
            worst = error;
            where = x;
        }
    }
    std::printf("%-10s [%g, %g]  worst %.3g at %.17g  (bound %.3g)\n", name, sweep.from, sweep.to, worst, where, bound);
    return worst;
}

double LibExp2(double x) { return std::exp2(x); }
double LibExp(double x) { return std::exp(x); }
double LibLog(double x) { return std::log(x); }
double LibLog2(double x) { return std::log2(x); }
double LibLog1p(double x) { return std::log1p(x); }
double LibTanh(double x) { return std::tanh(x); }
double LibAtan(double x) { return std::atan(x); }
double LibSoftplus(double x) { return x > 0 ? x + std::log1p(std::exp(-x)) : std::log1p(std::exp(x)); }
double LibPow15(double x) { return std::pow(x, 1.5); }
double LibSin(double x) { return std::sin(x); }
double LibCos(double x) { return std::cos(x); }
double LibTan(double x) { return std::tan(x); }
double LibExpm1(double x) { return std::expm1(x); }
double LibLog10(double x) { return std::log10(x); }
double LibExp10(double x) { return std::pow(10.0, x); }
double LibSinh(double x) { return std::sinh(x); }
double LibAsinh(double x) { return std::asinh(x); }
double LibAtanh(double x) { return std::atanh(x); }
double LibAsin(double x) { return std::asin(x); }
double LibAcos(double x) { return std::acos(x); }
// In long double: glibc 2.39's double cbrt is itself up to 3.2 ulp off (-380.5493097253451), more than
// the bound it is the reference for. Where long double is 64-bit the C library's cbrt is the reference.
double LibCbrt(double x) { return static_cast<double>(std::cbrt(static_cast<long double>(x))); }
double LibErfc(double x) { return std::erfc(x); }
// In long double, with exact quarter-turn reduction first so 2 pi p's rounding
// stays below the bounds even on platforms where long double is 64-bit.
double LibSinTurns(double p)
{
    const long long q = std::llround(4.0 * p);
    const double f = 4.0 * p - static_cast<double>(q);
    const long double x = 1.5707963267948966192313216916398L * f;
    switch (q & 3)
    {
        case 0: return static_cast<double>(std::sin(x));
        case 1: return static_cast<double>(std::cos(x));
        case 2: return static_cast<double>(-std::sin(x));
        default: return static_cast<double>(-std::cos(x));
    }
}
double LibCosTurns(double p)
{
    const long long q = std::llround(4.0 * p);
    const double f = 4.0 * p - static_cast<double>(q);
    const long double x = 1.5707963267948966192313216916398L * f;
    switch (q & 3)
    {
        case 0: return static_cast<double>(std::cos(x));
        case 1: return static_cast<double>(-std::sin(x));
        case 2: return static_cast<double>(-std::cos(x));
        default: return static_cast<double>(std::sin(x));
    }
}
double SinCosSine(double x) { double s, c; m::SinCos(x, s, c); return s; }
double SinCosCosine(double x) { double s, c; m::SinCos(x, s, c); return c; }
double FastPow15(double x) { return m::Pow(x, 1.5); }

// The headers state errors in ulp of the exact result; against the C
// library, itself within about 0.5 ulp, a relative error of 2.5e-16 is 1.1
// ulp of 2^-52 and 3e-16 is 1.35.
void Accuracy()
{
    CHECK(WorstError("Exp2", m::Exp2, LibExp2, {-1000.0, 1000.0, 400003}, 0.0, 2.5e-16) <= 2.5e-16);
    CHECK(WorstError("Exp2", m::Exp2, LibExp2, {-1.0, 1.0, 400003}, 0.0, 2.5e-16) <= 2.5e-16);
    CHECK(WorstError("Exp", m::Exp, LibExp, {-700.0, 700.0, 400003}, 0.0, 2.5e-16) <= 2.5e-16);
    CHECK(WorstError("Exp", m::Exp, LibExp, {-2.0, 2.0, 400003}, 0.0, 2.5e-16) <= 2.5e-16);
    CHECK(WorstError("Log", m::Log, LibLog, {1.0e-6, 1.0e6, 400003}, 1.0e-300, 3.0e-16) <= 3.0e-16);
    CHECK(WorstError("Log", m::Log, LibLog, {0.5, 2.0, 400003}, 1.0e-300, 3.0e-16) <= 3.0e-16);
    CHECK(WorstError("Log", m::Log, LibLog, {0.98, 1.02, 400003}, 1.0e-300, 3.0e-16) <= 3.0e-16);
    CHECK(WorstError("Log2", m::Log2, LibLog2, {1.0e-6, 1.0e6, 400003}, 1.0e-300, 3.0e-16) <= 3.0e-16);
    CHECK(WorstError("Log2", m::Log2, LibLog2, {0.98, 1.02, 400003}, 1.0e-300, 3.0e-16) <= 3.0e-16);
    CHECK(WorstError("Log1p", m::Log1p, LibLog1p, {-0.9, 4.0, 400003}, 1.0e-300, 1.0e-15) <= 1.0e-15);
    CHECK(WorstError("Log1p", m::Log1p, LibLog1p, {-1.0e-9, 1.0e-9, 4003}, 1.0e-300, 1.0e-15) <= 1.0e-15);
    CHECK(WorstError("Pow^1.5", FastPow15, LibPow15, {1.0e-3, 1.0e3, 400003}, 1.0e-300, 4.0e-15) <= 4.0e-15);
    // Softplus's error is Exp's at -|x|, which grows with |x|.
    CHECK(WorstError("Softplus", m::Softplus, LibSoftplus, {-60.0, 60.0, 400003}, 1.0e-300, 1.0e-14) <= 1.0e-14);
    CHECK(WorstError("Tanh", m::Tanh, LibTanh, {-25.0, 25.0, 400003}, 1.0e-300, 4.5e-16) <= 4.5e-16);
    CHECK(WorstError("TanhEst", m::TanhEstrin, LibTanh, {-25.0, 25.0, 400003}, 1.0e-300, 1.0e-15) <= 1.0e-15);
    CHECK(WorstError("TanhEst", m::TanhEstrin, LibTanh, {-0.625, 0.625, 400003}, 1.0e-300, 1.0e-15) <= 1.0e-15);
    CHECK(WorstError("Log2Fast", m::Log2Fast, LibLog2, {1.0e-6, 1.0e6, 400003}, 1.0, 5.0e-7) <= 5.0e-7);
    CHECK(WorstError("Log2Fast", m::Log2Fast, LibLog2, {0.5, 2.0, 400003}, 1.0, 5.0e-7) <= 5.0e-7);
    CHECK(WorstError("TanhFast", m::TanhFast, LibTanh, {-25.0, 25.0, 400003}, 1.0, 4.31e-7) <= 4.31e-7);
    CHECK(WorstError("TanhFast", m::TanhFast, LibTanh, {1.0, 20.0, 400003}, 1.0, 1.2e-8) <= 1.2e-8); // the Hermite tail
    CHECK(WorstError("Sin", m::Sin, LibSin, {-10.0, 10.0, 400003}, 1.0e-300, 3.0e-16) <= 3.0e-16);
    CHECK(WorstError("Sin", m::Sin, LibSin, {-1.0e6, 1.0e6, 400003}, 1.0e-300, 3.0e-16) <= 3.0e-16);
    CHECK(WorstError("Cos", m::Cos, LibCos, {-10.0, 10.0, 400003}, 1.0e-300, 3.0e-16) <= 3.0e-16);
    // The whole documented domain, |x| < 1.6e6; beyond it the header promises nothing.
    CHECK(WorstError("Sin", m::Sin, LibSin, {-1.6e6, 1.6e6, 400003}, 1.0e-300, 3.0e-16) <= 3.0e-16);
    CHECK(WorstError("Cos", m::Cos, LibCos, {-1.6e6, 1.6e6, 400003}, 1.0e-300, 3.0e-16) <= 3.0e-16);
    CHECK(WorstError("Tan", m::Tan, LibTan, {-1.6e6, 1.6e6, 400003}, 1.0e-300, 6.7e-16) <= 6.7e-16);
    CHECK(WorstError("SinCos.s", SinCosSine, LibSin, {-100.0, 100.0, 400003}, 1.0e-300, 3.0e-16) <= 3.0e-16);
    CHECK(WorstError("SinCos.c", SinCosCosine, LibCos, {-100.0, 100.0, 400003}, 1.0e-300, 3.0e-16) <= 3.0e-16);
    // Tan: 1.4 ulp of its own below pi/4, 2.5 beyond, and the C library's 0.5.
    CHECK(WorstError("Tan", m::Tan, LibTan, {-0.785, 0.785, 400003}, 1.0e-300, 4.3e-16) <= 4.3e-16);
    CHECK(WorstError("Tan", m::Tan, LibTan, {-10.0, 10.0, 400003}, 1.0e-300, 6.7e-16) <= 6.7e-16);
    // The turns forms as absolute errors: the long double reference's own
    // rounding of 2 pi p would swamp a relative one at the zeros.
    CHECK(WorstError("SinTurns", m::SinTurns, LibSinTurns, {-1.0, 1.0, 400003}, 1.0, 2.5e-16) <= 2.5e-16);
    CHECK(WorstError("CosTurns", m::CosTurns, LibCosTurns, {-1.0, 1.0, 400003}, 1.0, 2.5e-16) <= 2.5e-16);
    CHECK(WorstError("SinTurnsF", m::SinTurnsFast, LibSinTurns, {-3.0, 3.0, 400003}, 1.0, 7.0e-9) <= 7.0e-9);
    CHECK(WorstError("CosTurnsF", m::CosTurnsFast, LibCosTurns, {-3.0, 3.0, 400003}, 1.0, 7.0e-9) <= 7.0e-9);
    CHECK(WorstError("Atan", m::Atan, LibAtan, {-50.0, 50.0, 400003}, 1.0e-300, 4.5e-16) <= 4.5e-16);
    CHECK(WorstError("Expm1", m::Expm1, LibExpm1, {-45.0, 45.0, 400003}, 1.0e-300, 6.0e-16) <= 6.0e-16);
    CHECK(WorstError("Expm1", m::Expm1, LibExpm1, {-0.35, 0.35, 400003}, 1.0e-300, 6.0e-16) <= 6.0e-16);
    CHECK(WorstError("Expm1", m::Expm1, LibExpm1, {-1.0e-9, 1.0e-9, 4003}, 1.0e-300, 6.0e-16) <= 6.0e-16);
    CHECK(WorstError("Log10", m::Log10, LibLog10, {1.0e-6, 1.0e6, 400003}, 1.0e-300, 4.0e-16) <= 4.0e-16);
    CHECK(WorstError("Log10", m::Log10, LibLog10, {0.5, 2.0, 400003}, 1.0e-300, 4.0e-16) <= 4.0e-16);
    CHECK(WorstError("Exp10", m::Exp10, LibExp10, {-300.0, 300.0, 400003}, 0.0, 5.0e-16) <= 5.0e-16);
    CHECK(WorstError("Exp10", m::Exp10, LibExp10, {-1.0, 1.0, 400003}, 0.0, 5.0e-16) <= 5.0e-16);
    CHECK(WorstError("Sinh", m::Sinh, LibSinh, {-25.0, 25.0, 400003}, 1.0e-300, 8.0e-16) <= 8.0e-16);
    CHECK(WorstError("Sinh", m::Sinh, LibSinh, {-1.0e-9, 1.0e-9, 4003}, 1.0e-300, 6.0e-16) <= 6.0e-16);
    CHECK(WorstError("Asinh", m::Asinh, LibAsinh, {-50.0, 50.0, 400003}, 1.0e-300, 8.0e-16) <= 8.0e-16);
    CHECK(WorstError("Asinh", m::Asinh, LibAsinh, {-1.0e-9, 1.0e-9, 4003}, 1.0e-300, 6.0e-16) <= 6.0e-16);
    CHECK(WorstError("Atanh", m::Atanh, LibAtanh, {-0.999, 0.999, 400003}, 1.0e-300, 1.0e-15) <= 1.0e-15);
    CHECK(WorstError("Atanh", m::Atanh, LibAtanh, {-0.2, 0.2, 400003}, 1.0e-300, 6.0e-16) <= 6.0e-16);
    CHECK(WorstError("Asin", m::Asin, LibAsin, {-1.0, 1.0, 400003}, 1.0e-300, 1.0e-15) <= 1.0e-15);
    CHECK(WorstError("Asin", m::Asin, LibAsin, {-1.0e-9, 1.0e-9, 4003}, 1.0e-300, 6.0e-16) <= 6.0e-16);
    CHECK(WorstError("Acos", m::Acos, LibAcos, {-1.0, 1.0, 400003}, 1.0e-300, 1.0e-15) <= 1.0e-15);
    CHECK(WorstError("Acos", m::Acos, LibAcos, {0.99, 1.0, 40003}, 1.0e-300, 1.0e-15) <= 1.0e-15);
    CHECK(WorstError("Cbrt", m::Cbrt, LibCbrt, {-1000.0, 1000.0, 400003}, 1.0e-300, 4.0e-16) <= 4.0e-16);
    CHECK(WorstError("Erfc", m::Erfc, LibErfc, {-7.0, 7.0, 400003}, 1.0e-300, 2.0e-15) <= 2.0e-15);
    CHECK(WorstError("Erfc", m::Erfc, LibErfc, {0.0, 26.5, 400003}, 1.0e-300, 3.0e-15) <= 3.0e-15);
}

void EdgeCases()
{
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    CHECK(m::Exp2(-2000.0) == 0.0);
    CHECK(m::Exp2(2000.0) == inf);
    CHECK(m::Exp2(0.0) == 1.0);
    CHECK(m::Exp2(10.0) == 1024.0);
    CHECK(m::Exp2(-1022.0) == std::ldexp(1.0, -1022) && m::Exp2(1023.0) == std::ldexp(1.0, 1023));
    CHECK(m::Exp2(1023.99) == std::exp2(1023.99)); // near the top, still finite
    CHECK(m::Exp2(1023.997) == inf);
    CHECK(std::isnan(m::Exp2(nan)));
    CHECK(m::Exp(0.0) == 1.0 && m::Exp(-800.0) == 0.0 && m::Exp(710.0) == inf);
    CHECK(std::fabs(m::Exp(709.7) / std::exp(709.7) - 1.0) < 2.5e-16);
    CHECK(std::fabs(m::Exp(-708.3) / std::exp(-708.3) - 1.0) < 2.5e-16);
    CHECK(std::isnan(m::Exp(nan)));
    {
        // Finite up to ln(DBL_MAX); 2^(k/128) once overflowed on its own from 709.78.
        const double top = 709.782712893384;
        CHECK(m::Exp(top) == std::exp(top) && m::Exp(std::nextafter(top, 800.0)) == inf);
        double worst = 0.0;
        for (int i = 0; i <= 10000; ++i)
        {
            const double x = 709.77 + (top - 709.77) * i / 10000;
            worst = std::max(worst, std::fabs(m::Exp(x) / std::exp(x) - 1.0));
        }
        std::printf("Exp [709.77, ln max]: worst %.3g (bound 2.5e-16)\n", worst);
        CHECK(worst < 2.5e-16);
    }
    CHECK(m::Log(0.0) == -inf);
    CHECK(std::isnan(m::Log(-1.0)));
    CHECK(m::Log(inf) == inf);
    CHECK(m::Log(1.0) == 0.0);
    CHECK(std::fabs(m::Log(4.9e-320) - std::log(4.9e-320)) < 1.0e-12); // subnormal
    CHECK(m::Log2(8.0) == 3.0 && m::Log2(0.5) == -1.0 && m::Log2(inf) == inf && m::Log2(0.0) == -inf);
    CHECK(std::fabs(m::Log2(4.9e-320) - std::log2(4.9e-320)) < 1.0e-12); // subnormal
    CHECK(m::Log(std::numeric_limits<double>::max()) == std::log(std::numeric_limits<double>::max()));
    CHECK(std::isnan(m::Log(nan)) && std::isnan(m::Log2(-1.0)));
    CHECK(m::Log1p(0.0) == 0.0);
    CHECK(m::Log1p(1.0e-300) == 1.0e-300);
    CHECK(m::Pow(0.0, 2.0) == 0.0);
    CHECK(m::Pow(inf, 0.0) == 1.0 && m::Pow(nan, 0.0) == 1.0 && m::Pow(0.0, 0.0) == 1.0 && m::Pow(3.0, -0.0) == 1.0);
    CHECK(m::Pow(inf, 2.0) == inf && m::Pow(inf, -2.0) == 0.0);
    CHECK(m::Tanh(0.0) == 0.0);
    CHECK(m::TanhFast(19.0) == 1.0 && m::TanhFast(-1.0e300) == -1.0 && std::isnan(m::TanhFast(nan)));
    CHECK(m::Sin(0.0) == 0.0 && std::signbit(m::Sin(-0.0)) && m::Cos(0.0) == 1.0 && std::isnan(m::Sin(inf)));
    CHECK(m::SinTurns(0.25) == 1.0 && m::SinTurns(0.5) == 0.0 && m::CosTurns(0.5) == -1.0 && m::CosTurns(1.0) == 1.0);
    CHECK(m::SinTurns(1.0e6 + 0.25) == 1.0); // whole turns split off exactly
    CHECK(m::Tan(0.0) == 0.0 && std::fabs(m::Tan(1.5) / std::tan(1.5) - 1.0) < 1.0e-15);
    CHECK(m::Tanh(30.0) == 1.0 && m::Tanh(-30.0) == -1.0);
    CHECK(m::TanhEstrin(0.0) == 0.0 && m::TanhEstrin(-0.0) == 0.0 && std::signbit(m::TanhEstrin(-0.0)));
    CHECK(m::TanhEstrin(30.0) == 1.0 && m::TanhEstrin(-30.0) == -1.0);
    CHECK(m::TanhEstrin(inf) == 1.0 && m::TanhEstrin(-inf) == -1.0 && std::isnan(m::TanhEstrin(nan)));
    {
        double prev = -2.0;
        for (int i = -1000; i <= 1000; ++i)
        {
            const double x = 0.01 * i;
            const double y = m::TanhEstrin(x);
            CHECK(y >= -1.0 && y <= 1.0 && y >= prev);
            prev = y;
        }
    }
    CHECK(m::Log2Fast(1.0) == 0.0 && m::Log2Fast(8.0) == 3.0 && m::Log2Fast(0.25) == -2.0);
    CHECK(m::Log2Fast(std::nextafter(1.0, 0.0)) < 0.0);
    for (double p2 : { 0.25, 0.5, 1.0, 2.0, 8.0, 1024.0 })
    {
        const double below = std::nextafter(p2, 0.0);
        const double above = std::nextafter(p2, 2.0 * p2);
        CHECK(m::Log2Fast(below) <= m::Log2Fast(p2));
        CHECK(m::Log2Fast(p2 * (1.0 - 1.0e-12)) < m::Log2Fast(p2));
        CHECK(m::Log2Fast(p2) <= m::Log2Fast(above));
    }
    CHECK(m::Log2Fast(0.0) == -inf && m::Log2Fast(inf) == inf && std::isnan(m::Log2Fast(-1.0))
          && std::isnan(m::Log2Fast(nan)));
    CHECK(std::fabs(m::Log2Fast(4.9e-320) - std::log2(4.9e-320)) < 1.0e-6);
    CHECK(m::TanhFast(0.0) == 0.0);
    CHECK(std::fabs(m::Atan(inf) - m::kHalfPi) < 1.0e-16);
    CHECK(m::Softplus(-800.0) == 0.0 && m::Softplus(800.0) == 800.0);
    CHECK(std::fabs(m::DecibelsToGain(-6.0205999132796239) - 0.5) < 1.0e-15);
    CHECK(std::fabs(m::GainToDecibels(10.0) - 20.0) < 1.0e-13);

    // Expm1, Log10, Exp10, Sinh, Asinh, Atanh, Asin, Acos, Cbrt, Hypot, Erfc edges
    CHECK(m::Expm1(0.0) == 0.0 && std::signbit(m::Expm1(-0.0)));
    CHECK(m::Expm1(-50.0) == -1.0 && m::Expm1(-800.0) == -1.0 && m::Expm1(710.0) == inf && std::isnan(m::Expm1(nan)));
    CHECK(m::Log10(0.0) == -inf && std::isnan(m::Log10(-1.0)) && m::Log10(inf) == inf && std::isnan(m::Log10(nan)));
    CHECK(std::fabs(m::Log10(1000.0) - 3.0) < 1.0e-15 && std::fabs(m::Log10(4.9e-320) - std::log10(4.9e-320)) < 1.0e-12);
    CHECK(m::Exp10(0.0) == 1.0 && m::Exp10(-400.0) == 0.0 && m::Exp10(400.0) == inf && std::isnan(m::Exp10(nan)));
    CHECK(std::fabs(m::Exp10(308.0) / std::pow(10.0, 308.0) - 1.0) < 5.0e-16);
    CHECK(m::Sinh(0.0) == 0.0 && std::signbit(m::Sinh(-0.0)) && m::Sinh(inf) == inf && m::Sinh(-inf) == -inf && std::isnan(m::Sinh(nan)));
    CHECK(std::fabs(m::Sinh(710.4) / std::sinh(710.4) - 1.0) < 1.0e-15 && m::Sinh(711.0) == inf && m::Sinh(-711.0) == -inf);
    CHECK(m::Asinh(0.0) == 0.0 && std::signbit(m::Asinh(-0.0)) && m::Asinh(inf) == inf && m::Asinh(-inf) == -inf && std::isnan(m::Asinh(nan)));
    CHECK(std::fabs(m::Asinh(1.0e200) / std::asinh(1.0e200) - 1.0) < 1.0e-15 && std::fabs(m::Asinh(-1.0e200) / std::asinh(-1.0e200) - 1.0) < 1.0e-15);
    CHECK(m::Atanh(0.0) == 0.0 && std::signbit(m::Atanh(-0.0)) && m::Atanh(1.0) == inf && m::Atanh(-1.0) == -inf);
    CHECK(std::isnan(m::Atanh(1.5)) && std::isnan(m::Atanh(-1.5)) && std::isnan(m::Atanh(nan)));
    CHECK(m::Asin(0.0) == 0.0 && std::signbit(m::Asin(-0.0)) && std::fabs(m::Asin(1.0) - m::kHalfPi) < 1.0e-16);
    CHECK(std::fabs(m::Asin(-1.0) + m::kHalfPi) < 1.0e-16 && std::isnan(m::Asin(1.1)) && std::isnan(m::Asin(-1.1)) && std::isnan(m::Asin(nan)));
    CHECK(m::Acos(1.0) == 0.0 && std::fabs(m::Acos(-1.0) - m::kPi) < 1.0e-16 && m::Acos(0.0) == m::kHalfPi);
    CHECK(std::isnan(m::Acos(1.1)) && std::isnan(m::Acos(-1.1)) && std::isnan(m::Acos(nan)));
    CHECK(m::Cbrt(0.0) == 0.0 && std::signbit(m::Cbrt(-0.0)) && m::Cbrt(inf) == inf && m::Cbrt(-inf) == -inf && std::isnan(m::Cbrt(nan)));
    CHECK(std::fabs(m::Cbrt(27.0) - 3.0) < 1.0e-15 && std::fabs(m::Cbrt(-8.0) + 2.0) < 1.0e-15);
    CHECK(std::fabs(m::Cbrt(std::numeric_limits<double>::denorm_min()) / std::cbrt(std::numeric_limits<double>::denorm_min()) - 1.0) < 1.0e-15);
    CHECK(std::fabs(m::Cbrt(std::numeric_limits<double>::max()) / std::cbrt(std::numeric_limits<double>::max()) - 1.0) < 1.0e-15);
    {
        // Every binade, both signs: the last step once overflowed on [2^806, 2^900)
        // and lost bits on [2^-900, 2^-769).
        double worst = 0.0;
        for (int e = -1074; e <= 1023; ++e)
            for (double f : { 1.0, 1.2345678901234567, 1.7320508075688772, 1.9999999999999998 })
            {
                const double x = std::ldexp(f, e);
                const double got = m::Cbrt(-x);
                worst = std::max(worst, std::fabs(-got / LibCbrt(x) - 1.0));
            }
        std::printf("Cbrt every binade: worst %.3g (bound 4e-16)\n", worst);
        CHECK(worst <= 4.0e-16);
    }
    CHECK(m::Hypot(0.0, 0.0) == 0.0 && m::Hypot(-0.0, 0.0) == 0.0 && m::Hypot(3.0, -4.0) == 5.0);
    CHECK(m::Hypot(inf, nan) == inf && m::Hypot(nan, -inf) == inf && std::isnan(m::Hypot(1.0, nan)));
    CHECK(std::fabs(m::Hypot(1.0e300, 1.0e300) / std::hypot(1.0e300, 1.0e300) - 1.0) < 1.0e-15);
    CHECK(std::fabs(m::Hypot(1.0e-300, 1.0e-300) / std::hypot(1.0e-300, 1.0e-300) - 1.0) < 1.0e-15);
    CHECK(std::fabs(m::Hypot(std::numeric_limits<double>::denorm_min(), std::numeric_limits<double>::denorm_min())
                    / std::hypot(std::numeric_limits<double>::denorm_min(), std::numeric_limits<double>::denorm_min()) - 1.0) < 1.0e-15);
    CHECK(m::Hypot(std::numeric_limits<double>::max(), std::numeric_limits<double>::max()) == inf);
    CHECK(m::Erfc(0.0) == 1.0 && m::Erfc(-10.0) == 2.0 && m::Erfc(30.0) == 0.0);
    CHECK(m::Erfc(-inf) == 2.0 && m::Erfc(inf) == 0.0 && std::isnan(m::Erfc(nan)));
    CHECK(std::fabs(m::Erfc(27.0) / std::erfc(27.0) - 1.0) < 1.0e-12); // subnormal erfc tail
}

bool SameBits(double a, double b) { return (a != a && b != b) || m::BitsOf(a) == m::BitsOf(b); }

void Atan2Accuracy()
{
    const double inf = std::numeric_limits<double>::infinity(), nan = std::numeric_limits<double>::quiet_NaN();
    const double axes[] = {-inf, -1.0, -0.0, 0.0, 1.0, inf, nan};
    for (double y : axes)
        for (double x : axes)
            CHECK(SameBits(m::Atan2(y, x), std::atan2(y, x)));

    std::uint64_t worst = 0;
    double worstY = 0.0, worstX = 0.0;
    const auto check = [&](double y, double x) {
        const auto got = m::BitsOf(m::Atan2(y, x)), want = m::BitsOf(std::atan2(y, x));
        // For results of the same sign, adjacent doubles have adjacent encodings.
        const auto distance = got > want ? got - want : want - got;
        if (distance > worst)
        {
            worst = distance;
            worstY = y;
            worstX = x;
        }
    };
    const double magnitudes[] = {std::numeric_limits<double>::denorm_min(), std::numeric_limits<double>::min(),
                                 1.0e-300, 0x1p-61, 0.66, std::nextafter(0.66, 1.0), 1.0,
                                 std::nextafter(1.0, 2.0), 2.0, 1.0e300, std::numeric_limits<double>::max()};
    for (double y : magnitudes)
        for (double x : magnitudes)
        {
            check(y, x);
            check(y, -x);
            check(-y, x);
            check(-y, -x);
        }

    m::Random random(29);
    for (int i = 0; i < 200000; ++i)
    {
        const double y = random.Bipolar(), x = random.Bipolar();
        check(y, x);
        const int ey = static_cast<int>(random.Next() % 2098) - 1074;
        const int ex = static_cast<int>(random.Next() % 2098) - 1074;
        check(std::ldexp(y, ey), std::ldexp(x, ex));
    }
    std::printf("Atan2 worst %llu ulp from atan2 at (%.17g, %.17g)\n",
                static_cast<unsigned long long>(worst), worstY, worstX);
    CHECK(worst <= 3);
}

// Trunc, Floor, Ceil and Round against the C library bit for bit, signed
// zeros included: the awkward values, then random doubles of every sign and
// of magnitudes from 2^-60 to 2^60, where the fraction runs out.
void Rounding()
{
    const double inf = std::numeric_limits<double>::infinity();
    const double awkward[] = {0.0, -0.0, 0.5, -0.5, 0.49999999999999994, -0.49999999999999994, 1.5, -2.5,
                              2.5000000000000004, 4503599627370495.5, -4503599627370495.5, 4503599627370496.0,
                              -4503599627370497.0, 1.0e300, -1.0e300, 5.0e-324, -5.0e-324, inf, -inf,
                              std::numeric_limits<double>::quiet_NaN()};
    int mismatches = 0;
    const auto check = [&](double x) {
        mismatches += !SameBits(m::Trunc(x), std::trunc(x)) + !SameBits(m::Floor(x), std::floor(x))
                    + !SameBits(m::Ceil(x), std::ceil(x)) + !SameBits(m::Round(x), std::round(x));
    };
    for (const double x : awkward)
        check(x);
    std::uint64_t state = 0x9e3779b97f4a7c15ull;
    for (int i = 0; i < 2000000; ++i)
    {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        const std::uint64_t exponent = 1023 - 60 + (state >> 57) % 121; // 2^-60 to 2^60
        check(m::DoubleFromBits((state & 0x800fffffffffffffull) | exponent << 52));
    }
    CHECK(mismatches == 0);

    int intMismatches = 0;
    for (int i = 0; i < 2000000; ++i)
    {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        const double x = (static_cast<double>(state >> 11) / 9007199254740992.0 - 0.5) * 4.0e9 / (1 + i % 1000);
        intMismatches += m::FloorToInt(x) != static_cast<int>(std::floor(x));
        intMismatches += m::RoundToInt(x) != static_cast<int>(std::lround(x));
    }
    CHECK(intMismatches == 0);
    CHECK(m::RoundToInt(0.49999999999999994) == 0 && m::RoundToInt(-0.49999999999999994) == 0);
}

// The constexpr forms at compile time, then against the C library at run
// time: ConstexprSqrt bit for bit, Exp and Log within their 0.85 ulp and the
// C library's 0.5.
static_assert(m::ConstexprSqrt(2.25) == 1.5 && m::ConstexprExp(0.0) == 1.0 && m::ConstexprLog(1.0) == 0.0,
              "the constexpr maths run at compile time");
constexpr double kAtCompileTime[3] = {m::ConstexprSqrt(2.0), m::ConstexprExp(-3.5), m::ConstexprLog(1234.5)};

double ConstexprExpAt(double x) { return m::ConstexprExp(x); }
double ConstexprLogAt(double x) { return m::ConstexprLog(x); }

void ConstexprMaths()
{
    CHECK(kAtCompileTime[0] == std::sqrt(2.0));
    CHECK(std::fabs(kAtCompileTime[1] / std::exp(-3.5) - 1.0) < 3.0e-16);
    CHECK(std::fabs(kAtCompileTime[2] / std::log(1234.5) - 1.0) < 3.0e-16);
    int sqrtMismatches = 0;
    std::uint64_t state = 0x2545f4914f6cdd1dull;
    for (int i = 0; i < 1000000; ++i)
    {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        const std::uint64_t exponent = (state >> 53) % 2047; // every binade, subnormals too
        const double x = m::DoubleFromBits((state & 0x000fffffffffffffull) | exponent << 52);
        sqrtMismatches += m::ConstexprSqrt(x) != std::sqrt(x);
    }
    CHECK(sqrtMismatches == 0);
    CHECK(WorstError("CxExp", ConstexprExpAt, LibExp, {-700.0, 700.0, 400003}, 0.0, 3.0e-16) <= 3.0e-16);
    CHECK(WorstError("CxLog", ConstexprLogAt, LibLog, {1.0e-6, 1.0e6, 400003}, 1.0e-300, 3.0e-16) <= 3.0e-16);
    CHECK(WorstError("CxLog", ConstexprLogAt, LibLog, {0.5, 2.0, 400003}, 1.0e-300, 3.0e-16) <= 3.0e-16);
    const double inf = std::numeric_limits<double>::infinity();
    CHECK(m::ConstexprSqrt(0.0) == 0.0 && m::ConstexprSqrt(inf) == inf && std::isnan(m::ConstexprSqrt(-1.0)));
    CHECK(m::ConstexprExp(800.0) == inf && m::ConstexprExp(-800.0) == 0.0 && m::ConstexprExp(-745.0) == std::exp(-745.0));
    CHECK(m::ConstexprLog(0.0) == -inf && std::isnan(m::ConstexprLog(-1.0)) && m::ConstexprLog(4.9e-324) == std::log(4.9e-324));
}

// Random against the published SplitMix64 and against the normal law by
// the C library's erfc. The seed is mixed and SplitMix(0) is 0, so seed 0
// starts the published generator at x = 0.
double NormalBelow(double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); }

void Randomness()
{
    m::Random published(0);
    CHECK(published.Next() == 0xe220a8397b1dcdafull && published.Next() == 0x6e789e6aa1b965f4ull
          && published.Next() == 0x06c45d188009454full);

    // Skip(i) lands on the i-th draw, and each Gaussian takes exactly one.
    m::Random walked(42);
    bool skipped = true;
    for (std::uint64_t i = 0; i < 2000; ++i)
    {
        m::Random direct(42);
        direct.Skip(i);
        skipped = skipped && direct.Next() == walked.Next();
    }
    CHECK(skipped);
    m::Random gaussians(9), jumped(9);
    for (int i = 0; i < 100000; ++i)
        (void)gaussians.Gaussian();
    jumped.Skip(100000);
    CHECK(gaussians.Next() == jumped.Next());

    // GaussianOf is Gaussian on a word from any stream: the same word, the
    // same value, bit for bit.
    m::Random viaWords(11), viaGaussian(11);
    bool same = true;
    for (int i = 0; i < 100000; ++i)
    {
        const double a = m::GaussianOf(viaWords.Next()), b = viaGaussian.Gaussian();
        same = same && m::MemCmp(&a, &b, sizeof a) == 0;
    }
    CHECK(same);

    // Uniform and Bipolar: open ranges, mean and variance within 5 sigma.
    constexpr int kUniforms = 1000000;
    m::Random uniforms(3);
    double sum = 0.0, squares = 0.0;
    bool open = true;
    for (int i = 0; i < kUniforms; ++i)
    {
        const double u = uniforms.Uniform();
        const double b = uniforms.Bipolar();
        open = open && u > 0.0 && u < 1.0 && b > -1.0 && b < 1.0;
        sum += b;
        squares += b * b;
    }
    CHECK(open);
    CHECK(std::fabs(sum / kUniforms) < 5.0 * std::sqrt(1.0 / 3.0 / kUniforms));
    CHECK(std::fabs(squares / kUniforms - 1.0 / 3.0) < 5.0 * std::sqrt(4.0 / 45.0 / kUniforms));

    // The ziggurat's layers against the same recurrence in the C library.
    const auto& z = m::detail::kZiggurat;
    double worstEdge = 0.0;
    double edge = z.kTail;
    for (int i = 2; i < z.kLayers; ++i)
    {
        edge = std::sqrt(-2.0 * std::log(z.kArea / edge + std::exp(-0.5 * edge * edge)));
        worstEdge = std::fmax(worstEdge, std::fabs(z.edge[i] / edge - 1.0));
    }
    CHECK(worstEdge < 1.0e-14);

    // Gaussian: chi-square over 90 bins of 0.1 from -4.5 to 4.5 and the two
    // tails beyond, against erfc. 91 degrees of freedom: mean 91, sigma 13.5;
    // the bound is about 6 sigma, where a wrong wedge or tail gives
    // thousands. The bins straddle the ziggurat's layer edges and its tail
    // start, 3.44.
    constexpr int kGaussians = 4000000;
    constexpr int kBins = 92;
    double counts[kBins] = {};
    double moments[4] = {};
    m::Random normal(2026);
    for (int i = 0; i < kGaussians; ++i)
    {
        const double x = normal.Gaussian();
        const int inner = 1 + std::min(89, static_cast<int>(std::floor((x + 4.5) * 10.0)));
        counts[x < -4.5 ? 0 : (x >= 4.5 ? kBins - 1 : inner)] += 1.0;
        moments[0] += x;
        moments[1] += x * x;
        moments[2] += x * x * x;
        moments[3] += x * x * x * x;
    }
    double chiSquare = 0.0;
    for (int bin = 0; bin < kBins; ++bin)
    {
        const double below = bin == 0 ? 0.0 : NormalBelow(-4.5 + 0.1 * (bin - 1));
        const double above = bin == kBins - 1 ? 1.0 : NormalBelow(-4.5 + 0.1 * bin);
        const double expected = kGaussians * (above - below);
        chiSquare += (counts[bin] - expected) * (counts[bin] - expected) / expected;
    }
    std::printf("Gaussian  chi-square %.1f over %d bins, mean %.2e, variance %.5f, skew %.2e, kurtosis %.4f\n",
                chiSquare, kBins, moments[0] / kGaussians, moments[1] / kGaussians, moments[2] / kGaussians,
                moments[3] / kGaussians);
    CHECK(chiSquare < 170.0);
    CHECK(std::fabs(moments[0] / kGaussians) < 5.0 / std::sqrt(static_cast<double>(kGaussians)));
    CHECK(std::fabs(moments[1] / kGaussians - 1.0) < 5.0 * std::sqrt(2.0 / kGaussians));
    CHECK(std::fabs(moments[3] / kGaussians - 3.0) < 5.0 * std::sqrt(96.0 / kGaussians));

    // Decoupled Ziggurat::Gaussian with an independent xorshift64* generator.
    std::uint64_t xsState = 0x123456789abcdef0ull;
    const auto xorshift64Star = [&xsState]() noexcept {
        xsState ^= xsState >> 12;
        xsState ^= xsState << 25;
        xsState ^= xsState >> 27;
        return xsState * 0x2545f4914f6cdd1dull;
    };
    double zigCounts[kBins] = {};
    double zigMoments[2] = {};
    for (int i = 0; i < kGaussians; ++i)
    {
        const double x = m::Ziggurat::Gaussian(xorshift64Star);
        const int inner = 1 + std::min(89, static_cast<int>(std::floor((x + 4.5) * 10.0)));
        zigCounts[x < -4.5 ? 0 : (x >= 4.5 ? kBins - 1 : inner)] += 1.0;
        zigMoments[0] += x;
        zigMoments[1] += x * x;
    }
    double zigChiSquare = 0.0;
    for (int bin = 0; bin < kBins; ++bin)
    {
        const double below = bin == 0 ? 0.0 : NormalBelow(-4.5 + 0.1 * (bin - 1));
        const double above = bin == kBins - 1 ? 1.0 : NormalBelow(-4.5 + 0.1 * bin);
        const double expected = kGaussians * (above - below);
        zigChiSquare += (zigCounts[bin] - expected) * (zigCounts[bin] - expected) / expected;
    }
    CHECK(zigChiSquare < 170.0);
    CHECK(std::fabs(zigMoments[0] / kGaussians) < 5.0 / std::sqrt(static_cast<double>(kGaussians)));
    CHECK(std::fabs(zigMoments[1] / kGaussians - 1.0) < 5.0 * std::sqrt(2.0 / kGaussians));

    // A 32-bit generator (xorshift32) takes two draws a word; cast to 64 bits
    // alone, its words once gave variance 8e-20, silence.
    std::uint32_t x32 = 2463534242u;
    const auto xorshift32 = [&x32]() noexcept {
        x32 ^= x32 << 13;
        x32 ^= x32 >> 17;
        x32 ^= x32 << 5;
        return x32;
    };
    double narrowMoments[2] = {};
    for (int i = 0; i < kGaussians; ++i)
    {
        const double x = m::Ziggurat::Gaussian(xorshift32);
        narrowMoments[0] += x;
        narrowMoments[1] += x * x;
    }
    std::printf("Gaussian from xorshift32: mean %.2e, variance %.5f\n", narrowMoments[0] / kGaussians,
                narrowMoments[1] / kGaussians);
    CHECK(std::fabs(narrowMoments[0] / kGaussians) < 5.0 / std::sqrt(static_cast<double>(kGaussians)));
    CHECK(std::fabs(narrowMoments[1] / kGaussians - 1.0) < 5.0 * std::sqrt(2.0 / kGaussians));

    // Random::Gaussian deterministic reproduction.
    m::Random g1(12345), g2(12345);
    for (int i = 0; i < 64; ++i)
        CHECK(m::BitsOf(g1.Gaussian()) == m::BitsOf(g2.Gaussian()));
}

// Simd: every lane bit for bit the scalar operation, infinities and signed
// zeros included, through references at the 8-byte (and, for floats,
// 4-byte) boundaries the Rack's heap gives. A NaN need only meet a NaN:
// which of two NaN operands comes through depends on the operand order the
// compiler picks for a commutative operation, in scalar code as in vector.
bool Same(double a, double b) { return m::BitsOf(a) == m::BitsOf(b) || (a != a && b != b); }
bool Same(float a, float b) { return m::BitsOf(a) == m::BitsOf(b) || (a != a && b != b); }

// Keep scalar reference and lane MulAdd/MulSub across the same call boundary so GVN cannot
// reuse product[lane] or x * y on only one side under -ffp-contract=fast.
template <typename Scalar>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
Scalar RefMulAdd(Scalar c, Scalar a, Scalar b) noexcept { return c + a * b; }

template <typename Scalar>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
Scalar RefMulSub(Scalar c, Scalar a, Scalar b) noexcept { return c - a * b; }

template <typename Lanes>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
Lanes LaneMulAdd(Lanes c, Lanes a, Lanes b) noexcept { return m::MulAdd(c, a, b); }

template <typename Lanes>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
Lanes LaneMulSub(Lanes c, Lanes a, Lanes b) noexcept { return m::MulSub(c, a, b); }

template <typename Lanes, typename Scalar, int kCount>
bool LanesMatch(Lanes got, const Scalar (&want)[kCount])
{
    bool same = true;
    for (int lane = 0; lane < kCount; ++lane)
        same = same && Same(got[lane], want[lane]);
    return same;
}

template <typename Lanes, typename Scalar, int kCount>
bool LaneOperations(m::Random& random, const Scalar* specials, int specialCount)
{
    bool same = true;
    for (int round = 0; round < 20000; ++round)
    {
        Scalar a[kCount], b[kCount], c[kCount];
        for (int lane = 0; lane < kCount; ++lane)
        {
            const auto pick = [&]() {
                return random.Uniform() < 0.1 ? specials[random.Next() % specialCount]
                                              : static_cast<Scalar>(100.0 * random.Bipolar());
            };
            a[lane] = pick();
            b[lane] = pick();
            c[lane] = pick();
        }
        const Lanes x = Lanes::Load(a), y = Lanes::Load(b), z = Lanes::Load(c);
        Scalar sum[kCount], difference[kCount], product[kCount], quotient[kCount], negated[kCount];
        Scalar mulAdd[kCount], mulSub[kCount], low[kCount], high[kCount], magnitude[kCount], root[kCount];
        Scalar clamped[kCount], clampedScalar[kCount], flushed[kCount];
        for (int lane = 0; lane < kCount; ++lane)
        {
            sum[lane] = a[lane] + b[lane];
            difference[lane] = a[lane] - b[lane];
            product[lane] = a[lane] * b[lane];
            quotient[lane] = a[lane] / b[lane];
            negated[lane] = -a[lane];
            mulAdd[lane] = RefMulAdd(c[lane], a[lane], b[lane]);
            mulSub[lane] = RefMulSub(c[lane], a[lane], b[lane]);
            low[lane] = m::Min(a[lane], b[lane]);
            high[lane] = m::Max(a[lane], b[lane]);
            magnitude[lane] = m::Abs(a[lane]);
            root[lane] = m::Sqrt(a[lane]);
            clamped[lane] = m::Clamp(a[lane], b[lane], c[lane]);
            clampedScalar[lane] = m::Clamp(a[lane], Scalar(-1), Scalar(2));
            flushed[lane] = m::FlushDenormal(a[lane]);
        }
        Lanes accumulated = x;
        accumulated += y;
        accumulated -= z;
        accumulated *= y;
        accumulated /= z;
        Scalar steps[kCount];
        for (int lane = 0; lane < kCount; ++lane)
            steps[lane] = (a[lane] + b[lane] - c[lane]) * b[lane] / c[lane];
        same = same && LanesMatch(x + y, sum) && LanesMatch(x - y, difference) && LanesMatch(x * y, product)
               && LanesMatch(x / y, quotient) && LanesMatch(-x, negated) && LanesMatch(LaneMulAdd(z, x, y), mulAdd)
               && LanesMatch(LaneMulSub(z, x, y), mulSub) && LanesMatch(m::Min(x, y), low)
               && LanesMatch(m::Max(x, y), high) && LanesMatch(m::Abs(x), magnitude) && LanesMatch(m::Sqrt(x), root)
               && LanesMatch(m::Clamp(x, y, z), clamped) && LanesMatch(m::Clamp(x, Scalar(-1), Scalar(2)), clampedScalar)
               && LanesMatch(m::FlushDenormal(x), flushed) && LanesMatch(accumulated, steps);
        if constexpr (kCount == 2)
        {
            const Scalar lows[] = {a[0], b[0]}, highs[] = {a[1], b[1]}, swapped[] = {a[1], a[0]};
            same = same && LanesMatch(m::Low(x, y), lows) && LanesMatch(m::High(x, y), highs)
                   && LanesMatch(m::Swapped(x), swapped) && Same(m::Sum(x), a[0] + a[1]);
        }
        Scalar stored[kCount];
        x.Store(stored);
        Scalar first[kCount];
        for (int lane = 0; lane < kCount; ++lane)
            first[lane] = a[0];
        same = same && LanesMatch(Lanes::Load(stored), a) && LanesMatch(Lanes::Splat(a[0]), first);
    }
    return same;
}

struct alignas(8) Float2Storage { float before; m::Float2 pair; float samples[2]; float after; };
struct alignas(8) Float2FastStorage { float before; m::Float2Fast pair; float samples[2]; float after; };

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
void AddMisalignedFloat2(Float2Storage* storage)
{
    storage->pair = m::Float2::Load(storage->samples);
    storage->pair += m::Float2::Of(0.25f, 0.5f);
    storage->pair.Store(storage->samples);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
void AddMisalignedFloat2Fast(Float2FastStorage* storage)
{
    storage->pair = m::Float2Fast::Load(storage->samples);
    storage->pair += m::Float2Fast::Of(0.25f, 0.5f);
    storage->pair.Store(storage->samples);
}

// Exercise the division with ordinary Release settings even though the
// caller below observes the floating-point environment.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
void DivideFloat2(const float* x, const float* y, float* out, bool compound)
{
    auto quotient = m::Float2::Load(x);
    if (compound)
        quotient /= m::Float2::Load(y);
    else
        quotient = quotient / m::Float2::Load(y);
    quotient.Store(out);
}

void Float2DivisionExceptions()
{
#if defined(__clang__)
#pragma STDC FENV_ACCESS ON
#endif
    volatile float inputs[] = {8.0f, -3.0f, 2.0f, 6.0f};
    for (bool compound : {false, true})
    {
        const float x[] = {inputs[0], inputs[1]}, y[] = {inputs[2], inputs[3]};
        float quotient[2];
        std::feclearexcept(FE_INVALID);
        DivideFloat2(x, y, quotient, compound);
        CHECK(std::fetestexcept(FE_INVALID) == 0);
        CHECK(quotient[0] == 4.0f && quotient[1] == -0.5f);
    }
}

// Keep the full register at the call boundary and use ordinary Release arithmetic.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
void RootAndDoubleLowLanes(m::Float4 input, float* roots, float* sums)
{
    const m::Float2 low = m::Float2::Of(input[0], input[1]);
    m::Sqrt(low).Store(roots);
    (low + low).Store(sums);

    // Two inlined calls can also be widened together when only their first
    // lanes survive. Both sums still come from the low half of input.
    const m::Float2 a = m::Float2::Splat(input[0]), b = m::Float2::Splat(input[1]);
    m::Low(a + a, b + b).Store(sums + 2);
    sums[4] = m::Sum(a);
    sums[5] = m::Sum(b);
}

void Float2DiscardedLaneExceptions()
{
#if defined(__clang__)
#pragma STDC FENV_ACCESS ON
#endif
    const volatile float lanes[] = {4.0f, 9.0f, -1.0f, 3.0e38f};
    const m::Float4 input = m::Float4::Of(lanes[0], lanes[1], lanes[2], lanes[3]);
    float roots[2], sums[6];
    std::feclearexcept(FE_INVALID | FE_OVERFLOW);
    RootAndDoubleLowLanes(input, roots, sums);
    CHECK(std::fetestexcept(FE_INVALID) == 0);
    CHECK(std::fetestexcept(FE_OVERFLOW) == 0);
    CHECK(roots[0] == 2.0f && roots[1] == 3.0f);
    CHECK(sums[0] == 8.0f && sums[1] == 18.0f);
    CHECK(sums[2] == 8.0f && sums[3] == 18.0f);
    CHECK(sums[4] == 8.0f && sums[5] == 18.0f);
}

void Lanes()
{
    const double inf = std::numeric_limits<double>::infinity(), nan = std::numeric_limits<double>::quiet_NaN();
    const double doubles[] = {0.0, -0.0, 1.0, -1.0, inf, -inf, nan, -nan, 4.9e-324, 1.0e300};
    const float floats[] = {0.0f, -0.0f, 1.0f, -1.0f, static_cast<float>(inf), static_cast<float>(-inf),
                            static_cast<float>(nan), static_cast<float>(-nan), 1.4e-45f, 3.0e38f};
    m::Random random(11);
    CHECK((LaneOperations<m::Double2, double, 2>(random, doubles, 10)));
    CHECK((LaneOperations<m::Float4, float, 4>(random, floats, 10)));
    CHECK((LaneOperations<m::Float2, float, 2>(random, floats, 10)));
    CHECK((LaneOperations<m::Float2Fast, float, 2>(random, floats, 10)));
    static_assert(alignof(m::Float2Fast) == 4 && alignof(m::Float2Fast) <= 8 && sizeof(m::Float2Fast) == 8);

    const m::Double2 p = m::Double2::Of(1.0, 2.0), q = m::Double2::Of(3.0, 4.0);
    CHECK(m::Sum(p) == 3.0 && m::Low(p, q)[0] == 1.0 && m::Low(p, q)[1] == 3.0 && m::High(p, q)[0] == 2.0
          && m::High(p, q)[1] == 4.0);
    CHECK(m::Sum(m::Float4::Of(1.0f, 1.0e8f, -1.0e8f, 1.0f)) == (1.0f + 1.0e8f) + (-1.0e8f + 1.0f));

    // Members off a 16-byte boundary, read and written through references:
    // an aligned 16-byte move there faults on x86.
    alignas(16) unsigned char heap[96];
    m::Double2& d0 = *new (heap + 8) m::Double2(m::Double2::Of(1.0, 2.0));
    m::Double2& d1 = *new (heap + 40) m::Double2(m::Double2::Of(0.5, 0.25));
    m::Float4& f0 = *new (heap + 60) m::Float4(m::Float4::Splat(2.0f));
    d0 = m::MulAdd(d0, d1, d1);
    d0 += d1;
    f0 *= f0;
    CHECK(d0[0] == 1.75 && d0[1] == 2.3125 && f0[3] == 4.0f);

    // Both the packed member and the load/store address are four bytes off
    // an eight-byte boundary. The guards catch a store wider than two floats.
    const auto storage = std::make_unique<Float2Storage>();
    CHECK(reinterpret_cast<std::uintptr_t>(&storage->pair) % 8 == 4);
    CHECK(reinterpret_cast<std::uintptr_t>(storage->samples) % 8 == 4);
    storage->before = 10.0f;
    storage->after = 20.0f;
    storage->samples[0] = 4.0f;
    storage->samples[1] = -2.0f;
    AddMisalignedFloat2(storage.get());
    CHECK(storage->samples[0] == 4.25f && storage->samples[1] == -1.5f);
    CHECK(storage->before == 10.0f && storage->after == 20.0f);

    const m::Float2 tiny = m::Float2::Of(std::nextafter(-1.0e-20f, 0.0f), -1.0e-20f);
    CHECK(Same(m::FlushDenormal(tiny)[0], 0.0f) && Same(m::FlushDenormal(tiny)[1], -1.0e-20f));

    const auto fastStorage = std::make_unique<Float2FastStorage>();
    CHECK(reinterpret_cast<std::uintptr_t>(&fastStorage->pair) % 8 == 4);
    fastStorage->before = 10.0f;
    fastStorage->after = 20.0f;
    fastStorage->samples[0] = 4.0f;
    fastStorage->samples[1] = -2.0f;
    AddMisalignedFloat2Fast(fastStorage.get());
    CHECK(fastStorage->samples[0] == 4.25f && fastStorage->samples[1] == -1.5f);
    CHECK(fastStorage->before == 10.0f && fastStorage->after == 20.0f);
    const m::Float2Fast f2fTiny = m::FlushTiny(m::Float2Fast::Of(1.0e-19f, static_cast<float>(nan)));
    CHECK(f2fTiny[0] == 0.0f && f2fTiny[1] == 0.0f);
    const m::Float2Fast f2fKeep = m::FlushTiny(m::Float2Fast::Of(-1.0e-18f, static_cast<float>(inf)));
    CHECK(f2fKeep[0] == -1.0e-18f && f2fKeep[1] == static_cast<float>(inf));

    // Clamp and FlushDenormal match scalar Builtins bit-for-bit across normal and special values.
    const float fDenormTest[] = {0.0f, -0.0f, 1.4e-45f, -1.0e-25f, 1.0e-20f, -1.0e-20f, 0.5f, -3.5f};
    for (int i = 0; i < 8; i += 4)
    {
        const m::Float4 v = m::Float4::Load(fDenormTest + i);
        float flushed[4], clampedVec[4], clampedScalar[4];
        for (int k = 0; k < 4; ++k)
        {
            flushed[k] = m::FlushDenormal(fDenormTest[i + k]);
            clampedVec[k] = m::Clamp(fDenormTest[i + k], -0.25f, 0.25f);
            clampedScalar[k] = m::Clamp(fDenormTest[i + k], -0.25f, 0.25f);
        }
        CHECK((LanesMatch<m::Float4, float, 4>(m::FlushDenormal(v), flushed)));
        CHECK((LanesMatch<m::Float4, float, 4>(m::Clamp(v, -0.25f, 0.25f), clampedScalar)));
        CHECK((LanesMatch<m::Float4, float, 4>(m::Clamp(v, m::Float4::Splat(-0.25f), m::Float4::Splat(0.25f)), clampedVec)));
    }
    const m::Double2 dClamp = m::Clamp(m::Double2::Of(-3.0, 4.0), -1.5, 2.5);
    const m::Double2 dClampVec = m::Clamp(m::Double2::Of(-3.0, 4.0), m::Double2::Of(-2.0, -1.0), m::Double2::Of(1.0, 3.5));
    CHECK(dClamp[0] == -1.5 && dClamp[1] == 2.5 && dClampVec[0] == -2.0 && dClampVec[1] == 3.5);
    const m::Float4 nanClamped = m::Clamp(m::Float4::Splat(static_cast<float>(nan)), -1.0f, 1.0f);
    CHECK(nanClamped[0] != nanClamped[0] && nanClamped[3] != nanClamped[3]);

    // Transpose4x4: transpose matches columns and is an involution.
    m::Float4 r0 = m::Float4::Of(1.0f, 2.0f, 3.0f, 4.0f);
    m::Float4 r1 = m::Float4::Of(5.0f, 6.0f, 7.0f, 8.0f);
    m::Float4 r2 = m::Float4::Of(9.0f, 10.0f, 11.0f, 12.0f);
    m::Float4 r3 = m::Float4::Of(13.0f, 14.0f, 15.0f, 16.0f);
    m::Transpose4x4(r0, r1, r2, r3);
    CHECK(r0[0] == 1.0f && r0[1] == 5.0f && r0[2] == 9.0f && r0[3] == 13.0f);
    CHECK(r3[0] == 4.0f && r3[1] == 8.0f && r3[2] == 12.0f && r3[3] == 16.0f);
    m::Transpose4x4(r0, r1, r2, r3);
    CHECK(r0[3] == 4.0f && r1[2] == 7.0f && r2[1] == 10.0f && r3[0] == 13.0f);

    // Hadamard4 & Hadamard16: orthonormal, involution, and exact matrix match.
    const m::Float4 h4In = m::Float4::Of(1.5f, -2.0f, 0.75f, 3.25f);
    const m::Float4 h4Out = m::Hadamard4(h4In);
    const m::Float4 h4Back = m::Hadamard4(h4Out);
    float eIn4 = 0.0f, eOut4 = 0.0f;
    for (int k = 0; k < 4; ++k)
    {
        eIn4 += h4In[k] * h4In[k];
        eOut4 += h4Out[k] * h4Out[k];
        CHECK(m::Abs(h4Back[k] - h4In[k]) < 1.0e-6f);
    }
    CHECK(m::Abs(eOut4 - eIn4) < 1.0e-5f);
    m::Float4 hv0 = m::Float4::Of(1.0f, 0.5f, -1.0f, 2.0f);
    m::Float4 hv1 = m::Float4::Of(-0.5f, 1.5f, 0.25f, -1.0f);
    m::Float4 hv2 = m::Float4::Of(0.25f, -0.75f, 1.5f, 0.5f);
    m::Float4 hv3 = m::Float4::Of(2.0f, 0.0f, -0.5f, 1.25f);
    const m::Float4 hv0Orig = hv0, hv1Orig = hv1, hv2Orig = hv2, hv3Orig = hv3;
    m::Hadamard4(hv0, hv1, hv2, hv3);
    m::Hadamard4(hv0, hv1, hv2, hv3);
    for (int k = 0; k < 4; ++k)
        CHECK(m::Abs(hv0[k] - hv0Orig[k]) < 1.0e-6f && m::Abs(hv1[k] - hv1Orig[k]) < 1.0e-6f
              && m::Abs(hv2[k] - hv2Orig[k]) < 1.0e-6f && m::Abs(hv3[k] - hv3Orig[k]) < 1.0e-6f);

    float h16[16], h16Ref[16];
    for (int i = 0; i < 16; ++i)
        h16[i] = h16Ref[i] = static_cast<float>(random.Bipolar() * 2.0);
    float h16Expected[16] {};
    for (int r = 0; r < 16; ++r)
    {
        double acc = 0.0;
        for (int c = 0; c < 16; ++c)
        {
            unsigned bits = static_cast<unsigned>(r & c);
            int parity = 0;
            while (bits) { parity ^= (bits & 1u); bits >>= 1u; }
            acc += parity ? -h16Ref[c] : h16Ref[c];
        }
        h16Expected[r] = static_cast<float>(0.25 * acc);
    }
    m::Hadamard16(h16);
    double eIn16 = 0.0, eOut16 = 0.0;
    for (int i = 0; i < 16; ++i)
    {
        eIn16 += h16Ref[i] * h16Ref[i];
        eOut16 += h16[i] * h16[i];
        CHECK(m::Abs(h16[i] - h16Expected[i]) < 1.0e-5f);
    }
    CHECK(m::Abs(eOut16 - eIn16) < 1.0e-4);
    m::Hadamard16(h16);
    for (int i = 0; i < 16; ++i)
        CHECK(m::Abs(h16[i] - h16Ref[i]) < 1.0e-5f);

    // CatmullRom: exact endpoints, quadratic reproduction, and Float4 bit-parity with scalar.
    CHECK(m::CatmullRom(1.0, 2.0, 5.0, 10.0, 0.0) == 2.0);
    CHECK(m::CatmullRom(1.0, 2.0, 5.0, 10.0, 1.0) == 5.0);
    for (double t : {0.0, 0.25, 0.5, 0.75, 1.0})
    {
        const double ym1 = 1.0, y0 = 0.0, y1 = 1.0, y2 = 4.0; // f(x) = x^2 at -1, 0, 1, 2
        CHECK(m::Abs(m::CatmullRom(ym1, y0, y1, y2, t) - t * t) < 1.0e-14);
    }
    const m::Float4 cmM1 = m::Float4::Of(0.2f, -1.1f, 0.5f, 2.3f);
    const m::Float4 cm0  = m::Float4::Of(0.7f, -0.4f, 1.2f, -0.8f);
    const m::Float4 cm1  = m::Float4::Of(-0.3f, 0.9f, 0.1f, 1.4f);
    const m::Float4 cm2  = m::Float4::Of(1.5f, 0.2f, -0.6f, 0.3f);
    const m::Float4 cmT  = m::Float4::Of(0.15f, 0.5f, 0.83f, 0.0f);
    float cmWant[4];
    for (int k = 0; k < 4; ++k)
        cmWant[k] = m::CatmullRom(cmM1[k], cm0[k], cm1[k], cm2[k], cmT[k]);
    const m::Float4 cmGot = m::CatmullRom(cmM1, cm0, cm1, cm2, cmT);
    for (int k = 0; k < 4; ++k)
        CHECK(m::Abs(cmGot[k] - cmWant[k]) < 1.0e-6f);
}

template <typename Scalar, typename Transform>
void CheckHadamard8(Transform transform, bool normalized = true)
{
    const Scalar scale = normalized ? std::sqrt(Scalar(0.125)) : Scalar(1);
    // Each basis vector reads out an entire matrix column. Sylvester's
    // entry (r, c) is negative exactly when r & c has odd parity.
    for (int c = 0; c < 8; ++c)
    {
        Scalar x[8] {};
        x[c] = 1;
        transform(x);
        for (int r = 0; r < 8; ++r)
        {
            const int bits = r & c;
            const bool negative = ((bits ^ (bits >> 1) ^ (bits >> 2)) & 1) != 0;
            CHECK(x[r] == (negative ? -scale : scale));
        }
    }

    const Scalar input[8] = {1.5, -2.0, 0.75, 3.25, -0.5, 0.125, 1.0, -1.75};
    Scalar x[8];
    std::copy_n(input, 8, x);
    transform(x);
    double energyIn = 0.0, energyOut = 0.0;
    for (int i = 0; i < 8; ++i)
    {
        energyIn += double(input[i]) * input[i];
        energyOut += double(x[i]) * x[i];
    }
    // H^T H = I with normalization and 8I without it. H is symmetric.
    const double factor = normalized ? 1.0 : 8.0;
    const double tolerance = 8.0 * std::numeric_limits<Scalar>::epsilon();
    CHECK(std::fabs(energyOut - factor * energyIn) <= tolerance * factor * energyIn);
    transform(x);
    for (int i = 0; i < 8; ++i)
        CHECK(std::fabs(x[i] - factor * input[i]) <= tolerance * factor);
}

void Hadamard8Transforms()
{
    using PairTransform = void (*)(m::Double2&, m::Double2&, m::Double2&, m::Double2&) noexcept;
    const auto checkPairs = [](PairTransform transform, bool normalized) {
        CheckHadamard8<double>([&](double (&x)[8]) {
            m::Double2 p[4];
            for (int i = 0; i < 4; ++i)
                p[i] = m::Double2::Of(x[i], x[i + 4]);
            transform(p[0], p[1], p[2], p[3]);
            for (int i = 0; i < 4; ++i)
            {
                x[i] = p[i][0];
                x[i + 4] = p[i][1];
            }
        }, normalized);
    };
    checkPairs(m::Hadamard8Unscaled, false);
    checkPairs(m::Hadamard8, true);
    CheckHadamard8<float>([](float (&x)[8]) {
        m::Float4 lo = m::Float4::Load(x), hi = m::Float4::Load(x + 4);
        m::Hadamard8(lo, hi);
        lo.Store(x);
        hi.Store(x + 4);
    });
    const auto array = [](auto& x) { m::Hadamard8(x); };
    CheckHadamard8<double>(array);
    CheckHadamard8<float>(array);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
float CallNarrowAbove(double x, float threshold) noexcept
{
// Clang takes a quiet compare for a signalling one unless the code that holds
// it is compiled to keep the flags, as GCC compiles everything.
#if defined(__clang__)
#pragma STDC FENV_ACCESS ON
#endif
    return m::NarrowAbove(x, threshold);
}

void SimdExtensions()
{
    static_assert(alignof(m::Int4) == 4 && alignof(m::Int4) <= 8);
    static_assert(alignof(m::UInt4) == 4 && alignof(m::UInt4) <= 8);

    // Int4 / UInt4 load, store, arithmetic, bitwise, shifts, misaligned heap access
    alignas(16) unsigned char rawHeap[48] {};
    m::Int4& iRef = *new (rawHeap + 4) m::Int4(m::Int4::Of(-3, 4, -1, 7));
    m::UInt4& uRef = *new (rawHeap + 20) m::UInt4(m::UInt4::Of(1u, 2u, 3u, 4u));
    const m::Int4 iB = m::Int4::Of(5, -2, 6, 3);
    const m::Int4 iSum = iRef + iB;
    CHECK(iSum[0] == 2 && iSum[1] == 2 && iSum[2] == 5 && iSum[3] == 10);
    const m::Int4 iDiff = iRef - iB;
    CHECK(iDiff[0] == -8 && iDiff[1] == 6 && iDiff[2] == -7 && iDiff[3] == 4);
    const m::Int4 iProd = iRef * iB;
    CHECK(iProd[0] == -15 && iProd[1] == -8 && iProd[2] == -6 && iProd[3] == 21);
    const m::Int4 iNeg = -iRef;
    CHECK(iNeg[0] == 3 && iNeg[1] == -4 && iNeg[2] == 1 && iNeg[3] == -7);
    std::int32_t iBuf[4] {};
    iSum.Store(iBuf);
    const m::Int4 iLoaded = m::Int4::Load(iBuf);
    CHECK(iLoaded[0] == 2 && iLoaded[3] == 10);

    const m::UInt4 uShifted = (uRef << 2) ^ m::UInt4::Splat(1u);
    CHECK(uShifted[0] == 5u && uShifted[1] == 9u && uShifted[2] == 13u && uShifted[3] == 17u);
    const m::UInt4 uMasked = (uShifted >> 1) & m::UInt4::Splat(0xfu);
    CHECK(uMasked[0] == 2u && uMasked[1] == 4u && uMasked[2] == 6u && uMasked[3] == 8u);
    std::uint32_t uBuf[4] {};
    (uRef + 10u).Store(uBuf);
    CHECK(uBuf[0] == 11u && uBuf[3] == 14u);

    // Comparisons, Select, Float4 <-> Int4 truncating conversions
    const m::Float4 fA = m::Float4::Of(-2.9f, 0.0f, 3.7f, -0.0f);
    const m::Float4 fB = m::Float4::Of(-1.0f, 0.0f, 2.0f, 1.0f);
    const m::Int4 ltMask = fA < fB;
    CHECK(ltMask[0] == -1 && ltMask[1] == 0 && ltMask[2] == 0 && ltMask[3] == -1);
    const m::Int4 eqMask = fA == fB;
    CHECK(eqMask[0] == 0 && eqMask[1] == -1 && eqMask[2] == 0 && eqMask[3] == 0);
    const m::Float4 selected = m::Select(fA >= fB, fA, fB);
    CHECK(selected[0] == -1.0f && selected[1] == 0.0f && selected[2] == 3.7f && selected[3] == 1.0f);
    const m::Int4 selInt = m::Select(iRef < iB, iRef, iB);
    CHECK(selInt[0] == -3 && selInt[1] == -2 && selInt[2] == -1 && selInt[3] == 3);
    const m::UInt4 selUInt = m::Select(uRef >= m::UInt4::Splat(3u), uRef, m::UInt4::Splat(99u));
    CHECK(selUInt[0] == 99u && selUInt[1] == 99u && selUInt[2] == 3u && selUInt[3] == 4u);

    const m::Int4 trunc = m::ToInt4(m::Float4::Of(-2.9f, -0.1f, 0.9f, 42.75f));
    CHECK(trunc[0] == -2 && trunc[1] == 0 && trunc[2] == 0 && trunc[3] == 42);
    const m::Float4 back = m::ToFloat4(trunc);
    CHECK(back[0] == -2.0f && back[1] == 0.0f && back[2] == 0.0f && back[3] == 42.0f);

    // Scalar-broadcast arithmetic (incl. integer literals to verify zero ambiguity)
    m::Double2 dV = m::Double2::Of(2.0, -4.0);
    const m::Double2 dMul = 3.0 * dV;
    const m::Double2 dDiv = 12.0 / dV;
    CHECK(dMul[0] == 6.0 && dMul[1] == -12.0 && dDiv[0] == 6.0 && dDiv[1] == -3.0);
    dV += 2;
    dV *= 0.5;
    dV -= 1.0;
    dV /= 2.0;
    CHECK(dV[0] == 0.5 && dV[1] == -1.0);
    m::Float4 fV = m::Float4::Of(1.0f, -2.0f, 3.0f, -4.0f);
    const m::Float4 fRes = 2.0f * (fV + 1.0f) - 1.0f;
    CHECK(fRes[0] == 3.0f && fRes[1] == -3.0f && fRes[2] == 7.0f && fRes[3] == -7.0f);
    const m::Float2 f2Res = 4.0f / (m::Float2::Of(1.0f, 2.0f) * 2.0f);
    CHECK(f2Res[0] == 2.0f && f2Res[1] == 1.0f);
    const m::Float2Fast f2fRes = 4.0f / (m::Float2Fast::Of(1.0f, 2.0f) * 2.0f);
    CHECK(f2fRes[0] == 2.0f && f2fRes[1] == 1.0f);

    // Vectorized math against scalar FastMath
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double dSamples[] = {-30.0, -5.0, -2.5, -0.9, -0.67, -0.25, -0.0, 0.0, 0.25, 0.66, 0.67, 0.9, 2.4142, 2.5, 5.0, 30.0, 120.0, inf, -inf, nan, 1.0e-310};
    for (double a : dSamples)
    {
        for (double b : dSamples)
        {
            const m::Double2 x = m::Double2::Of(a, b);
            const m::Double2 th = m::Tanh(x);
            const m::Double2 the = m::TanhEstrin(x);
            const m::Double2 thf = m::TanhFast(x);
            const m::Double2 ex = m::Exp(x);
            const m::Double2 ex2 = m::Exp2(x);
            const m::Double2 lg = m::Log(x);
            const m::Double2 lg2 = m::Log2(x);
            const m::Double2 lg2f = m::Log2Fast(x);
            const m::Double2 at = m::Atan(x);
            const m::Double2 dbg = m::DecibelsToGain(x);
            const m::Double2 gdb = m::GainToDecibels(x);
            CHECK(SameBits(th[0], m::Tanh(a)) && SameBits(th[1], m::Tanh(b)));
            CHECK(SameBits(the[0], m::TanhEstrin(a)) && SameBits(the[1], m::TanhEstrin(b)));
            CHECK(SameBits(thf[0], m::TanhFast(a)) && SameBits(thf[1], m::TanhFast(b)));
            CHECK(SameBits(ex[0], m::Exp(a)) && SameBits(ex[1], m::Exp(b)));
            CHECK(SameBits(ex2[0], m::Exp2(a)) && SameBits(ex2[1], m::Exp2(b)));
            CHECK(SameBits(lg[0], m::Log(a)) && SameBits(lg[1], m::Log(b)));
            CHECK(SameBits(lg2[0], m::Log2(a)) && SameBits(lg2[1], m::Log2(b)));
            CHECK(SameBits(lg2f[0], m::Log2Fast(a)) && SameBits(lg2f[1], m::Log2Fast(b)));
            CHECK(SameBits(at[0], m::Atan(a)) && SameBits(at[1], m::Atan(b)));
            CHECK(SameBits(dbg[0], m::DecibelsToGain(a)) && SameBits(dbg[1], m::DecibelsToGain(b)));
            CHECK(SameBits(gdb[0], m::GainToDecibels(a)) && SameBits(gdb[1], m::GainToDecibels(b)));
        }
    }

    const float fInf = std::numeric_limits<float>::infinity();
    const float fNan = std::numeric_limits<float>::quiet_NaN();
    const m::Float4 fTanhInputs[] = {
        m::Float4::Of(-0.95f, -0.2f, 0.0f, 0.75f),
        m::Float4::Of(-25.0f, -1.5f, 1.5f, 25.0f),
        m::Float4::Of(-fInf, fInf, fNan, -0.0f),
    };
    for (const auto& x : fTanhInputs)
    {
        const m::Float4 got = m::TanhFast(x);
        for (int k = 0; k < 4; ++k)
        {
            const float want = static_cast<float>(m::TanhFast(static_cast<double>(x[k])));
            if (std::isnan(want))
                CHECK(std::isnan(got[k]));
            else
                CHECK(std::fabs(got[k] - want) < 2.0e-7f);
        }
    }

    // CatmullRom(Double2)
    const m::Double2 dm1 = m::Double2::Of(0.2, -1.1), d0 = m::Double2::Of(0.7, -0.4);
    const m::Double2 d1 = m::Double2::Of(-0.3, 0.9), d2 = m::Double2::Of(1.5, 0.2);
    const m::Double2 dt = m::Double2::Of(0.15, 0.83);
    const m::Double2 cmD = m::CatmullRom(dm1, d0, d1, d2, dt);
    CHECK(m::Abs(cmD[0] - m::CatmullRom(dm1[0], d0[0], d1[0], d2[0], dt[0])) < 1.0e-14);
    CHECK(m::Abs(cmD[1] - m::CatmullRom(dm1[1], d0[1], d1[1], d2[1], dt[1])) < 1.0e-14);
    const m::Double2 cmDs = m::CatmullRom(dm1, d0, d1, d2, 0.5);
    CHECK(m::Abs(cmDs[0] - m::CatmullRom(dm1[0], d0[0], d1[0], d2[0], 0.5)) < 1.0e-14);
    CHECK(m::Abs(cmDs[1] - m::CatmullRom(dm1[1], d0[1], d1[1], d2[1], 0.5)) < 1.0e-14);

    // AnyMagBitsExceed / FlushTiny / Sanitize
    const std::uint32_t limit1f = m::BitsOf(1.0f);
    CHECK(!m::AnyMagBitsExceed(m::Float4::Of(-1.0f, 0.5f, -0.0f, 1.0f), limit1f));
    CHECK(m::AnyMagBitsExceed(m::Float4::Of(0.0f, 1.0001f, 0.0f, 0.0f), limit1f));
    CHECK(m::AnyMagBitsExceed(m::Float4::Of(0.0f, 0.0f, fNan, 0.0f), limit1f));
    CHECK(m::AnyMagBitsExceed(m::Float4::Splat(0.0f), m::Float4::Splat(0.5f),
                              m::Float4::Of(0.0f, 0.0f, -2.0f, 0.0f), m::Float4::Splat(0.0f), limit1f));
    CHECK(!m::AnyMagBitsExceed(m::Double2::Of(-1.0, 0.5), m::BitsOf(1.0)));
    CHECK(m::AnyMagBitsExceed(m::Double2::Of(0.5, nan), m::BitsOf(1.0)));

    const m::Double2 dTiny = m::FlushTiny(m::Double2::Of(1.0e-19, -1.0e-17), 1.0e-18);
    CHECK(dTiny[0] == 0.0 && dTiny[1] == -1.0e-17);
    const m::Double2 dTinyEdge = m::FlushTiny(m::Double2::Of(1.0e-18, -1.0e-18), 1.0e-18);
    CHECK(dTinyEdge[0] == 1.0e-18 && dTinyEdge[1] == -1.0e-18);
    const m::Double2 dTinyNan = m::FlushTiny(m::Double2::Of(nan, -nan), 1.0e-18);
    CHECK(m::BitsOf(dTinyNan[0]) == 0ull && m::BitsOf(dTinyNan[1]) == 0ull);
    const m::Double2 dTinyInf = m::FlushTiny(m::Double2::Of(inf, -inf), 1.0e-18);
    CHECK(dTinyInf[0] == inf && dTinyInf[1] == -inf);

    const m::Float4 fTiny = m::FlushTiny(m::Float4::Of(1.0e-19f, -1.0e-19f, 1.0e-17f, fNan));
    CHECK(fTiny[0] == 0.0f && fTiny[1] == 0.0f && fTiny[2] == 1.0e-17f && m::BitsOf(fTiny[3]) == 0u);
    const m::Float4 fTinyEdge = m::FlushTiny(
        m::Float4::Of(1.0e-18f, -1.0e-18f, std::nextafter(1.0e-18f, 0.0f), -fNan));
    CHECK(fTinyEdge[0] == 1.0e-18f && fTinyEdge[1] == -1.0e-18f
          && m::BitsOf(fTinyEdge[2]) == 0u && m::BitsOf(fTinyEdge[3]) == 0u);
    const m::Float4 fTinyInf = m::FlushTiny(m::Float4::Of(fInf, -fInf, -0.0f, 1.0f));
    CHECK(fTinyInf[0] == fInf && fTinyInf[1] == -fInf && m::BitsOf(fTinyInf[2]) == 0u && fTinyInf[3] == 1.0f);

    // Scalar double, scalar float, and Float2 FlushTiny match vector NaN-zeroing parity.
    CHECK(m::BitsOf(m::FlushTiny(nan, 1.0e-18)) == 0ull);
    CHECK(m::BitsOf(m::FlushTiny(-nan, 1.0e-18)) == 0ull);
    CHECK(m::BitsOf(m::FlushTiny(-0.0, 1.0e-18)) == 0ull);
    CHECK(m::FlushTiny(1.0e-19, 1.0e-18) == 0.0 && m::FlushTiny(-1.0e-18, 1.0e-18) == -1.0e-18);
    CHECK(m::FlushTiny(inf, 1.0e-18) == inf && m::FlushTiny(-inf, 1.0e-18) == -inf);
    CHECK(m::BitsOf(m::FlushTiny(fNan)) == 0u && m::BitsOf(m::FlushTiny(-fNan)) == 0u);
    CHECK(m::BitsOf(m::FlushTiny(-0.0f)) == 0u && m::FlushTiny(1.0e-19f) == 0.0f);
    CHECK(m::FlushTiny(-1.0e-18f) == -1.0e-18f && m::FlushTiny(fInf) == fInf && m::FlushTiny(-fInf) == -fInf);
    const m::Float2 f2Tiny = m::FlushTiny(m::Float2::Of(1.0e-19f, fNan));
    CHECK(m::BitsOf(f2Tiny[0]) == 0u && m::BitsOf(f2Tiny[1]) == 0u);
    const m::Float2 f2Keep = m::FlushTiny(m::Float2::Of(-1.0e-18f, -fInf));
    CHECK(f2Keep[0] == -1.0e-18f && f2Keep[1] == -fInf);

    const float fDen = std::numeric_limits<float>::denorm_min();
    const double dDen = std::numeric_limits<double>::denorm_min();
    const m::Float4 fSan = m::Sanitize(m::Float4::Of(fNan, fInf, fDen, -5.0f), 2.0f);
    CHECK(fSan[0] == 0.0f && fSan[1] == 0.0f && fSan[2] == 0.0f && fSan[3] == -2.0f);
    const m::Float4 fSan2 = m::Sanitize(m::Float4::Of(-fInf, -fDen, 1.5f, 3.0f), 2.0f);
    CHECK(fSan2[0] == 0.0f && fSan2[1] == 0.0f && fSan2[2] == 1.5f && fSan2[3] == 2.0f);
    const m::Double2 dSan = m::Sanitize(m::Double2::Of(nan, -5.0), 2.0);
    CHECK(dSan[0] == 0.0 && dSan[1] == -2.0);
    const m::Double2 dSan2 = m::Sanitize(m::Double2::Of(inf, dDen), 2.0);
    CHECK(dSan2[0] == 0.0 && dSan2[1] == 0.0);
    CHECK(m::Sanitize(m::Double2::Of(1.0, 2.0), -1.0)[0] == 0.0);
    CHECK(m::Sanitize(m::Float4::Splat(1.0f), -1.0f)[0] == 0.0f);
}

void Builtins()
{
    CHECK(m::FloorToInt(-1.5) == -2 && m::FloorToInt(-1.0) == -1 && m::FloorToInt(1.5) == 1);
    CHECK(m::CeilToInt(-1.5) == -1 && m::CeilToInt(-1.0) == -1 && m::CeilToInt(1.5) == 2 && m::CeilToInt(-0.5) == 0);
    CHECK(m::RoundToInt(2.5) == 3 && m::RoundToInt(-2.5) == -3 && m::RoundToInt(0.49) == 0);
    CHECK(m::PowerOfTwo(-1022) == std::ldexp(1.0, -1022) && m::PowerOfTwo(1023) == std::ldexp(1.0, 1023));
    CHECK(m::Sqrt(2.0) == std::sqrt(2.0) && m::Abs(-3.0f) == 3.0f);
    CHECK(m::DoubleFromBits(m::BitsOf(1.25)) == 1.25);
    CHECK(m::Clamp(5, 0, 3) == 3 && m::Min(2.0, 1.0) == 1.0);

    // MemCopy, MemMove, MemSet, MemCmp
    unsigned char buf[16] {};
    m::MemSet(buf, 0x5a, sizeof(buf));
    for (unsigned char byte : buf)
        CHECK(byte == 0x5a);
    const unsigned char src[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    m::MemCopy(buf, src, sizeof(src));
    CHECK(m::MemCmp(buf, src, sizeof(src)) == 0);
    CHECK(m::MemCmp(buf, src, 0) == 0);
    unsigned char overlap[10] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    m::MemMove(overlap + 2, overlap, 6);
    const unsigned char movedRight[10] = {0, 1, 0, 1, 2, 3, 4, 5, 8, 9};
    CHECK(m::MemCmp(overlap, movedRight, sizeof(overlap)) == 0);
    m::MemMove(overlap, overlap + 2, 6);
    const unsigned char movedLeft[6] = {0, 1, 2, 3, 4, 5};
    CHECK(m::MemCmp(overlap, movedLeft, sizeof(movedLeft)) == 0);
    const unsigned char lo[2] = {1, 2}, hi[2] = {1, 3};
    CHECK(m::MemCmp(lo, hi, 2) < 0 && m::MemCmp(hi, lo, 2) > 0);

    // IsSubnormal
    const float fInf = std::numeric_limits<float>::infinity();
    const float fNan = std::numeric_limits<float>::quiet_NaN();
    const float fMin = std::numeric_limits<float>::min();
    const float fDenorm = std::numeric_limits<float>::denorm_min();
    CHECK(!m::IsSubnormal(0.0f) && !m::IsSubnormal(-0.0f));
    CHECK(m::IsSubnormal(fDenorm) && m::IsSubnormal(-fDenorm));
    CHECK(m::IsSubnormal(std::nextafter(fMin, 0.0f)) && m::IsSubnormal(-std::nextafter(fMin, 0.0f)));
    CHECK(!m::IsSubnormal(fMin) && !m::IsSubnormal(-fMin) && !m::IsSubnormal(1.0f));
    CHECK(!m::IsSubnormal(fInf) && !m::IsSubnormal(-fInf) && !m::IsSubnormal(fNan));

    const double dInf = std::numeric_limits<double>::infinity();
    const double dNan = std::numeric_limits<double>::quiet_NaN();
    const double dMin = std::numeric_limits<double>::min();
    const double dDenorm = std::numeric_limits<double>::denorm_min();
    CHECK(!m::IsSubnormal(0.0) && !m::IsSubnormal(-0.0));
    CHECK(m::IsSubnormal(dDenorm) && m::IsSubnormal(-dDenorm));
    CHECK(m::IsSubnormal(std::nextafter(dMin, 0.0)) && m::IsSubnormal(-std::nextafter(dMin, 0.0)));
    CHECK(!m::IsSubnormal(dMin) && !m::IsSubnormal(-dMin) && !m::IsSubnormal(1.0));
    CHECK(!m::IsSubnormal(dInf) && !m::IsSubnormal(-dInf) && !m::IsSubnormal(dNan));

    // NextAfter bit-for-bit against std::nextafter
    const float fCases[] = {0.0f, -0.0f, fDenorm, -fDenorm, std::nextafter(fMin, 0.0f), fMin,
                            1.0f, -1.0f, std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(),
                            fInf, -fInf, fNan};
    for (float from : fCases)
        for (float to : fCases)
            CHECK(Same(m::NextAfter(from, to), std::nextafter(from, to)));

    const double dCases[] = {0.0, -0.0, dDenorm, -dDenorm, std::nextafter(dMin, 0.0), dMin,
                             1.0, -1.0, std::numeric_limits<double>::max(), -std::numeric_limits<double>::max(),
                             dInf, -dInf, dNan};
    for (double from : dCases)
        for (double to : dCases)
            CHECK(SameBits(m::NextAfter(from, to), std::nextafter(from, to)));

    // RoundToInt64 / Lround
    CHECK(m::RoundToInt64(0.0) == 0 && m::RoundToInt64(-0.0) == 0);
    CHECK(m::RoundToInt64(0.49999999999999994) == 0 && m::RoundToInt64(-0.49999999999999994) == 0);
    CHECK(m::RoundToInt64(0.5) == 1 && m::RoundToInt64(-0.5) == -1);
    CHECK(m::RoundToInt64(4503599627370495.5) == 4503599627370496LL);
    CHECK(m::RoundToInt64(-4503599627370495.5) == -4503599627370496LL);
    CHECK(m::RoundToInt64(1.0e16) == 10000000000000000LL);
    CHECK(m::RoundToInt64(1.0e20) == std::numeric_limits<std::int64_t>::max());
    CHECK(m::RoundToInt64(-1.0e20) == std::numeric_limits<std::int64_t>::min());
    CHECK(m::RoundToInt64(dInf) == std::numeric_limits<std::int64_t>::max());
    CHECK(m::RoundToInt64(-dInf) == std::numeric_limits<std::int64_t>::min());
    CHECK(m::RoundToInt64(dNan) == 0);
    CHECK(m::Lround(2.5) == std::lround(2.5) && m::Lround(-2.5) == std::lround(-2.5));
    CHECK(m::Lround(123456.49) == std::lround(123456.49));

    // NarrowAbove: FE_UNDERFLOW/FE_OVERFLOW/FE_INVALID-free on float-subnormal doubles
    {
#if defined(__clang__)
#pragma STDC FENV_ACCESS ON
#endif
        const volatile double subFloat = 1.0e-50;
        const volatile double negSubFloat = -1.0e-100;
        const volatile double tinyDenorm = dDenorm;
        const volatile double nanInput = dNan;
        std::feclearexcept(FE_UNDERFLOW | FE_OVERFLOW | FE_INVALID);
        CHECK(CallNarrowAbove(subFloat, 1.0e-20f) == 0.0f);
        CHECK(CallNarrowAbove(negSubFloat, 1.0e-20f) == 0.0f);
        CHECK(CallNarrowAbove(tinyDenorm, 1.0e-20f) == 0.0f);
        CHECK(CallNarrowAbove(nanInput, 1.0e-20f) == 0.0f);
        CHECK(std::fetestexcept(FE_UNDERFLOW | FE_OVERFLOW | FE_INVALID) == 0);
        CHECK(CallNarrowAbove(1.0e-10, 1.0e-20f) == 1.0e-10f);
        CHECK(CallNarrowAbove(-0.25, 1.0e-20f) == -0.25f);
    }

    // IsFinite: the C library's answer for every class, and no flag on any NaN,
    // a signalling one included.
    {
        const volatile float fs[] = { 0.0f, -0.0f, 1.0f, -fDenorm, std::numeric_limits<float>::max(), fInf, -fInf,
                                      fNan, -fNan, std::numeric_limits<float>::signaling_NaN() };
        const volatile double ds[] = { 0.0, -0.0, 1.0, -dDenorm, std::numeric_limits<double>::max(), dInf, -dInf,
                                       dNan, -dNan, std::numeric_limits<double>::signaling_NaN() };
        std::feclearexcept(FE_INVALID);
        bool agree = true;
        for (int i = 0; i < 10; ++i)
            agree = agree && m::IsFinite(fs[i]) == (i < 5) && m::IsFinite(ds[i]) == (i < 5);
        CHECK(agree);
        CHECK(std::fetestexcept(FE_INVALID) == 0);
        for (int i = 0; i < 9; ++i)
            CHECK(m::IsFinite(fs[i]) == std::isfinite(fs[i]) && m::IsFinite(ds[i]) == std::isfinite(ds[i]));
    }

    // FlushTiny(double) compares as a double; it must give the bits of the integer
    // compare of magnitudes it replaced, for every class of x and of threshold, and
    // raise nothing on a NaN.
    {
        const auto byBits = [](double x, double threshold) {
            const std::uint64_t tBits = threshold > 0.0 ? m::BitsOf(threshold) : 0ull;
            const std::uint64_t mag = m::BitsOf(x) & 0x7fffffffffffffffull;
            return (mag >= tBits && mag <= 0x7ff0000000000000ull) ? x : 0.0;
        };
        const double dMin = std::numeric_limits<double>::min(), dMax = std::numeric_limits<double>::max();
        const double xs[] = { 0.0, -0.0, 1.0, -1.0, 1.0e-100, -1.0e-100, std::nextafter(1.0e-100, 0.0),
                              -std::nextafter(1.0e-100, 0.0), 1.0e-30, -1.0e-300, dDenorm, -dDenorm, dMin, -dMin,
                              dMax, -dMax, dInf, -dInf, dNan, -dNan };
        const double thresholds[] = { 1.0e-100, 1.0e-30, 0.0, -0.0, -1.0, dNan, dInf, dDenorm, dMin, 1.0 };
        for (double x : xs)
            for (double threshold : thresholds)
                CHECK(m::BitsOf(m::FlushTiny(x, threshold)) == m::BitsOf(byBits(x, threshold)));
        std::feclearexcept(FE_INVALID); // a NaN x (not a NaN threshold) raises nothing
        for (double x : xs)
        {
            const volatile double atRunTime = x;
            CHECK(m::BitsOf(m::FlushTiny(atRunTime)) == m::BitsOf(byBits(x, 1.0e-100)));
        }
        CHECK(std::fetestexcept(FE_INVALID) == 0);
        m::Random bits(404);
        int differ = 0;
        for (int i = 0; i < 1000000; ++i)
        {
            const double x = m::DoubleFromBits(bits.Next());
            const double threshold = (i & 1) ? 1.0e-100 : m::DoubleFromBits(bits.Next());
            differ += m::BitsOf(m::FlushTiny(x, threshold)) != m::BitsOf(byBits(x, threshold));
        }
        CHECK(differ == 0);
    }

    // Sanitize
    CHECK(m::Sanitize(fNan, 1.0f) == 0.0f && m::Sanitize(fInf, 1.0f) == 0.0f && m::Sanitize(-fInf, 1.0f) == 0.0f);
    CHECK(m::Sanitize(fDenorm, 1.0f) == 0.0f && m::Sanitize(-fDenorm, 1.0f) == 0.0f);
    CHECK(m::Sanitize(2.5f, 1.5f) == 1.5f && m::Sanitize(-2.5f, 1.5f) == -1.5f && m::Sanitize(0.5f, 1.5f) == 0.5f);
    CHECK(m::Sanitize(1.0f, -1.0f) == 0.0f);
    CHECK(m::Sanitize(dNan, 1.0) == 0.0 && m::Sanitize(dInf, 1.0) == 0.0 && m::Sanitize(-dInf, 1.0) == 0.0);
    CHECK(m::Sanitize(dDenorm, 1.0) == 0.0 && m::Sanitize(-dDenorm, 1.0) == 0.0);
    CHECK(m::Sanitize(2.5, 1.5) == 1.5 && m::Sanitize(-2.5, 1.5) == -1.5 && m::Sanitize(0.5, 1.5) == 0.5);
    CHECK(m::Sanitize(1.0, -1.0) == 0.0);
    // -0 becomes +0 in the scalar forms, as in the vector ones; the smallest normals are kept.
    CHECK(!std::signbit(m::Sanitize(-0.0, 1.0)) && !std::signbit(m::Sanitize(-0.0f, 1.0f)));
    CHECK(!std::signbit(m::Sanitize(m::Double2::Splat(-0.0), 1.0)[0]) && !std::signbit(m::Sanitize(m::Float4::Splat(-0.0f), 1.0f)[0]));
    CHECK(m::Sanitize(-std::numeric_limits<double>::min(), 1.0) == -std::numeric_limits<double>::min());
    CHECK(m::Sanitize(std::numeric_limits<float>::min(), 1.0f) == std::numeric_limits<float>::min());
}

void FloatOverloads()
{
    const float fInf = std::numeric_limits<float>::infinity();
    const float fNan = std::numeric_limits<float>::quiet_NaN();
    const auto checkRel = [](float got, float want, float tol) {
        const float scale = std::fabs(want) > 1.0e-35f ? std::fabs(want) : 1.0f;
        return std::fabs(got - want) <= tol * scale;
    };

    for (int i = 0; i <= 10000; ++i)
    {
        const float xExp2 = -145.0f + (272.5f * i) / 10000.0f;
        CHECK(checkRel(m::Exp2(xExp2), std::exp2(xExp2), 1.0e-6f));
        const float xExp = -100.0f + (188.5f * i) / 10000.0f;
        CHECK(checkRel(m::Exp(xExp), std::exp(xExp), 1.0e-6f));
        const float xLog = std::exp(-80.0f + (160.0f * i) / 10000.0f);
        CHECK(checkRel(m::Log(xLog), std::log(xLog), 1.0e-6f));
        CHECK(checkRel(m::Log2(xLog), std::log2(xLog), 1.0e-6f));
        const float xTrig = -2000.0f + (4000.0f * i) / 10000.0f;
        float s = 0.0f, c = 0.0f;
        m::SinCos(xTrig, s, c);
        CHECK(std::fabs(s - std::sin(xTrig)) < 5.0e-7f && std::fabs(c - std::cos(xTrig)) < 5.0e-7f);
    }
    CHECK(m::Exp2(0.0f) == 1.0f && m::Exp2(-200.0f) == 0.0f && m::Exp2(200.0f) == fInf && std::isnan(m::Exp2(fNan)));
    CHECK(m::Exp(0.0f) == 1.0f && m::Exp(-120.0f) == 0.0f && m::Exp(100.0f) == fInf && std::isnan(m::Exp(fNan)));
    CHECK(m::Log(1.0f) == 0.0f && m::Log(0.0f) == -fInf && m::Log(fInf) == fInf && std::isnan(m::Log(-1.0f)) && std::isnan(m::Log(fNan)));
    CHECK(m::Log2(1.0f) == 0.0f && m::Log2(8.0f) == 3.0f && m::Log2(0.0f) == -fInf && std::isnan(m::Log2(-1.0f)));
    CHECK(checkRel(m::Log(1.4e-44f), std::log(1.4e-44f), 1.0e-6f));
    CHECK(checkRel(m::Log2(1.4e-44f), std::log2(1.4e-44f), 1.0e-6f));

    float s0 = 0.0f, c0 = 0.0f;
    m::SinCos(-0.0f, s0, c0);
    CHECK(s0 == 0.0f && std::signbit(s0) && c0 == 1.0f);
    m::SinCos(fInf, s0, c0);
    CHECK(std::isnan(s0) && std::isnan(c0));

    const float axes[] = {-fInf, -1.0f, -0.0f, 0.0f, 1.0f, fInf, fNan};
    for (float y : axes)
        for (float x : axes)
        {
            const float got = m::Atan2(y, x), want = std::atan2(y, x);
            if (std::isnan(want))
                CHECK(std::isnan(got));
            else if (want == 0.0f)
                CHECK(Same(got, want));
            else
                CHECK(std::fabs(got - want) <= 2.5e-7f && std::signbit(got) == std::signbit(want));
        }
    m::Random rng(77);
    for (int i = 0; i < 20000; ++i)
    {
        const float y = static_cast<float>(rng.Bipolar());
        const float x = static_cast<float>(rng.Bipolar());
        CHECK(std::fabs(m::Atan2(y, x) - std::atan2(y, x)) < 1.0e-6f);
    }
}

void CpuFeatures()
{
    const bool avx2 = m::HasAvx2();
    const bool fma = m::HasAvx2Fma();
    if (fma)
        CHECK(avx2);
#if !defined(__x86_64__) && !defined(_M_X64)
    CHECK(!avx2 && !fma);
#endif
}

void BesselI0AndComplex()
{
    // BesselI0 matches series reference values at key beta arguments.
    CHECK(std::fabs(m::BesselI0(0.0) - 1.0) < 1.0e-15);
    CHECK(std::fabs(m::BesselI0(5.0) - 27.239871823604442) < 1.0e-12);
    CHECK(std::fabs(m::BesselI0(8.6) - 750.46115956316612) < 1.0e-10);
    CHECK(std::fabs(m::BesselI0(-7.5) - m::BesselI0(7.5)) < 1.0e-12);
    {
        // Up to where I_0 overflows: 64 terms would cut the series short from
        // 55.6 (-4.6e-7 at 80, -0.97 at 150). The reference is tabulated (mpmath,
        // 40 digits, rounded to 17) because libc++ has no std::cyl_bessel_i and
        // a long double is a double on arm64.
        struct Reference { double x, i0; };
        static constexpr Reference kReference[] = {
        { 0.0, 1.0 },
        { 10.0, 2.8157166284662545e+3 },
        { 20.0, 4.3558282559553533e+7 },
        { 30.0, 7.8167229782397749e+11 },
        { 40.0, 1.48947747934199e+16 },
        { 50.0, 2.9325537838493363e+20 },
        { 55.6, 7.5184998437236852e+22 },
        { 60.0, 5.8940770556098012e+24 },
        { 70.0, 1.2015889579125464e+29 },
        { 80.0, 2.4751784043341705e+33 },
        { 90.0, 5.1392383455086638e+37 },
        { 100.0, 1.0737517071310738e+42 },
        { 110.0, 2.2547713811192935e+46 },
        { 120.0, 4.7545734710170909e+50 },
        { 130.0, 1.0060979105941709e+55 },
        { 140.0, 2.1353185488401204e+59 },
        { 150.0, 4.543597466270579e+63 },
        { 160.0, 9.6896376989571936e+67 },
        { 170.0, 2.0704645923040491e+72 },
        { 180.0, 4.4318289683236449e+76 },
        { 190.0, 9.5010434251434839e+80 },
        { 200.0, 2.0396871734097246e+85 },
        { 210.0, 4.3843048640179733e+89 },
        { 220.0, 9.4347862586369825e+93 },
        { 230.0, 2.0324203308140248e+98 },
        { 240.0, 4.3823470756005236e+102 },
        { 250.0, 9.4575385598495502e+106 },
        { 260.0, 2.0426684697126789e+111 },
        { 270.0, 4.4150917559277729e+115 },
        { 280.0, 9.5494907423935246e+119 },
        { 290.0, 2.0667994563118791e+124 },
        { 300.0, 4.4758473679350521e+128 },
        { 310.0, 9.6982642016123103e+132 },
        { 320.0, 2.1025154601542671e+137 },
        { 330.0, 4.5603363921998744e+141 },
        { 340.0, 9.8958785584556909e+145 },
        { 350.0, 2.148325271319876e+150 },
        { 360.0, 4.6657697958063608e+154 },
        { 370.0, 1.0137116273911049e+159 },
        { 380.0, 2.2032533506904055e+163 },
        { 390.0, 4.790326117373096e+167 },
        { 400.0, 1.0418584503521463e+172 },
        { 410.0, 2.2666699471696267e+176 },
        { 420.0, 4.9328422659735852e+180 },
        { 430.0, 1.0738149646493065e+185 },
        { 440.0, 2.3381872320146424e+189 },
        { 450.0, 5.0926219443271458e+193 },
        { 460.0, 1.1094582625183163e+198 },
        { 470.0, 2.4175933833258651e+202 },
        { 480.0, 5.2693127527179762e+206 },
        { 490.0, 1.1487329041031912e+211 },
        { 500.0, 2.5048094765700781e+215 },
        { 510.0, 5.4628251193325961e+219 },
        { 520.0, 1.1916356349771795e+224 },
        { 530.0, 2.5998606121378921e+228 },
        { 540.0, 5.6732776450249664e+232 },
        { 550.0, 1.2382050218045621e+237 },
        { 560.0, 2.7028562313274827e+241 },
        { 570.0, 5.9009596711094447e+245 },
        { 580.0, 1.2885143266148851e+250 },
        { 590.0, 2.8139765410077208e+254 },
        { 600.0, 6.1463054039368448e+258 },
        { 610.0, 1.3426665738553438e+263 },
        { 620.0, 2.9334631107358377e+267 },
        { 630.0, 6.4098760011172757e+271 },
        { 640.0, 1.4007911408213892e+276 },
        { 650.0, 3.0616123926081447e+280 },
        { 660.0, 6.6923472803005392e+284 },
        { 670.0, 1.4630414325945381e+289 },
        { 680.0, 3.1987713384983701e+293 },
        { 690.0, 6.9945014949180024e+297 },
        { 700.0, 1.5295933476718737e+302 },
        { 710.0, 3.345334558619656e+306 },
        { 713.0, 6.7051282636709967e+307 },
        };
        double worstLow = 0.0, worst = 0.0;
        for (const Reference& r : kReference)
        {
            const double error = std::fabs((m::BesselI0(r.x) - r.i0) / r.i0);
            worst = std::max(worst, error);
            if (r.x <= 60.0)
                worstLow = std::max(worstLow, error);
        }
        std::printf("BesselI0 [0, 60]: worst %.3g (bound 3e-15); [0, 713]: worst %.3g (bound 5e-14)\n", worstLow, worst);
        CHECK(worstLow <= 3.0e-15 && worst <= 5.0e-14);
        CHECK(m::BesselI0(714.0) == std::numeric_limits<double>::infinity());
    }

    static_assert(alignof(m::Complex) <= 8, "Complex alignment > 8");
    constexpr m::Complex z1(3.0, -4.0);
    constexpr m::Complex z2(-1.5, 2.25);
    constexpr m::Complex sum = z1 + z2;
    constexpr m::Complex diff = z1 - z2;
    constexpr m::Complex prod = z1 * z2;
    constexpr m::Complex quot = z1 / z2;
    CHECK(sum.re == 1.5 && sum.im == -1.75);
    CHECK(diff.re == 4.5 && diff.im == -6.25);
    CHECK(std::fabs(prod.re - 4.5) < 1.0e-14 && std::fabs(prod.im - 12.75) < 1.0e-14);
    const m::Complex back = quot * z2;
    CHECK(std::fabs(back.re - z1.re) < 1.0e-14 && std::fabs(back.im - z1.im) < 1.0e-14);

    // Overflow-safe Smith's division at huge magnitudes where naive (a*conj(b))/(b*conj(b)) overflows.
    const m::Complex huge(1.0e200, -2.0e200);
    const m::Complex hugeQuot = (huge * m::Complex(2.0, 1.0)) / huge;
    CHECK(m::IsFinite(hugeQuot));
    CHECK(std::fabs(hugeQuot.re - 2.0) < 1.0e-14 && std::fabs(hugeQuot.im - 1.0) < 1.0e-14);

    CHECK(std::fabs(m::Abs(z1) - 5.0) < 1.0e-14);
    CHECK(std::fabs(m::Norm(z1) - 25.0) < 1.0e-14);
    CHECK(std::fabs(m::Arg(m::Complex(-1.0, 1.0)) - 0.75 * std::acos(-1.0)) < 1.0e-14);

    const m::Complex p = m::Polar(2.5, 1.1);
    CHECK(std::fabs(m::Abs(p) - 2.5) < 1.0e-14);
    CHECK(std::fabs(m::Arg(p) - 1.1) < 1.0e-14);

    const m::Complex e = m::Exp(m::Complex(0.3, -0.7));
    CHECK(std::fabs(e.re - std::exp(0.3) * std::cos(-0.7)) < 1.0e-14);
    CHECK(std::fabs(e.im - std::exp(0.3) * std::sin(-0.7)) < 1.0e-14);

    for (m::Complex w : {m::Complex(3.0, 4.0), m::Complex(-3.0, 4.0), m::Complex(-3.0, -4.0), m::Complex(0.0, 0.0)})
    {
        const m::Complex s = m::Sqrt(w);
        const m::Complex sq = s * s;
        CHECK(std::fabs(sq.re - w.re) < 1.0e-13 && std::fabs(sq.im - w.im) < 1.0e-13);
        CHECK(s.re >= 0.0);
    }
}

void Wave1MathExtensions()
{
    CHECK(m::Abs(0) == 0 && m::Abs(42) == 42 && m::Abs(-42) == 42);

    const m::Float4 v = m::Float4::Of(1.5f, -2.25f, 3.75f, 4.0f);
    const m::Float4 sw = m::SwapPairs(v);
    CHECK(sw[0] == -2.25f && sw[1] == 1.5f && sw[2] == 4.0f && sw[3] == 3.75f);

    m::Random rng(20260101ULL);
    for (int i = 0; i < 10000; ++i)
    {
        const double g = rng.BoundedGaussian(2.5);
        CHECK(g >= -2.5 && g <= 2.5);
    }
    CHECK(m::BoundedGaussianOf(12345ULL, 0.0) == 0.0);
    CHECK(m::BoundedGaussianOf(12345ULL, -1.0) == 0.0);
    CHECK(m::BoundedGaussianOf(12345ULL, std::numeric_limits<double>::quiet_NaN()) == 0.0);

    static_assert(alignof(m::GivensQrSolver<6>) <= 8, "GivensQrSolver alignment > 8");
    m::GivensQrSolver<6> qr;
    CHECK(qr.Reset(3));
    const double rows[5][3] {
        { 1.0,  2.0, -1.0 },
        { 3.0, -1.0,  2.0 },
        { 2.0,  1.0,  1.0 },
        { 1.0,  1.0,  1.0 },
        { 0.5, -2.0,  3.0 }
    };
    const double truth[3] { 1.25, -0.5, 2.0 };
    for (int r = 0; r < 5; ++r)
    {
        const double rhs = rows[r][0] * truth[0] + rows[r][1] * truth[1] + rows[r][2] * truth[2];
        CHECK(qr.AddRow(rows[r], rhs, (r == 2) ? 4.0 : 1.0));
    }
    double solved[3] {};
    CHECK(qr.Solve(solved));
    for (int c = 0; c < 3; ++c)
        CHECK(std::fabs(solved[c] - truth[c]) < 1.0e-12);
    CHECK(qr.ResidualRms() < 1.0e-12);

    // Rank-deficient matrix fails gracefully with zeroed output.
    CHECK(qr.Reset(2));
    const double depA[2] { 1.0, 2.0 };
    const double depB[2] { 2.0, 4.0 };
    CHECK(qr.AddRow(depA, 3.0));
    CHECK(qr.AddRow(depB, 6.0));
    CHECK(!qr.Solve(solved));
    CHECK(solved[0] == 0.0 && solved[1] == 0.0);

    // Ridge regularizes rank-deficient system cleanly against closed-form (A^T A + lam^2 I) x = A^T b.
    CHECK(qr.AddRidge(0.5));
    CHECK(qr.Solve(solved));
    // A = [[1,2],[2,4]], b = [3,6] => A^T A = [[5,10],[10,20]], A^T b = [15,30].
    // (A^T A + 0.25 I) x = [15, 30] => x = [300/505, 600/505] = [60/101, 120/101].
    CHECK(std::fabs(solved[0] - (60.0 / 101.0)) < 1.0e-13);
    CHECK(std::fabs(solved[1] - (120.0 / 101.0)) < 1.0e-13);

    // Scale-relative pivot threshold succeeds on small SI-unit columns (~1e-15).
    CHECK(qr.Reset(2));
    const double siR0[2] { 1.0e-15, 2.0e-15 };
    const double siR1[2] { 2.0e-15, -1.0e-15 };
    CHECK(qr.AddRow(siR0, 5.0e-15));
    CHECK(qr.AddRow(siR1, 0.0));
    CHECK(qr.Solve(solved));
    CHECK(std::fabs(solved[0] - 1.0) < 1.0e-12 && std::fabs(solved[1] - 2.0) < 1.0e-12);

    // Input validation: Reset bounds, NaN rows/targets, underdetermined Solve.
    CHECK(!qr.Reset(0));
    CHECK(!qr.Reset(7));
    CHECK(qr.Reset(2));
    const double nanRow[2] { std::numeric_limits<double>::quiet_NaN(), 1.0 };
    const double okRow[2] { 1.0, 1.0 };
    CHECK(!qr.AddRow(nanRow, 1.0));
    CHECK(!qr.AddRow(okRow, std::numeric_limits<double>::quiet_NaN()));
    CHECK(qr.AddRow(okRow, 2.0));
    CHECK(!qr.Solve(solved)); // fewer rows (1) than columns (2)
}

} // namespace

int main()
{
    Accuracy();
    EdgeCases();
    Atan2Accuracy();
    Rounding();
    ConstexprMaths();
    Randomness();
    Lanes();
    Float2DivisionExceptions();
    Float2DiscardedLaneExceptions();
    Hadamard8Transforms();
    SimdExtensions();
    Builtins();
    CpuFeatures();
    FloatOverloads();
    BesselI0AndComplex();
    Wave1MathExtensions();
    return protocodus::dsp::testing::Finish("ProtocodusDSP.Math");
}
