// ProtocodusDSP.Math: each function in Math/ against the C library over its
// working range, with the error bound its header states.

#include "Check.h"

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/ColoredNoise.h"
#include "ProtocodusDSP/Math/Complex.h"
#include "ProtocodusDSP/Math/ConstexprMath.h"
#include "ProtocodusDSP/Math/ContractiveBalance.h"
#include "ProtocodusDSP/Math/CpuFeatures.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Lfsr.h"
#include "ProtocodusDSP/Math/LinearAlgebra.h"
#include "ProtocodusDSP/Math/NoiseCurve.h"
#include "ProtocodusDSP/Math/Random.h"
#include "ProtocodusDSP/Math/RandomBits.h"
#include "ProtocodusDSP/Math/SignBalance.h"
#include "ProtocodusDSP/Math/Simd.h"
#include "ProtocodusDSP/Math/ThorpShuffle.h"
#include "ProtocodusDSP/Math/UnitaryMixers.h"
#include "ProtocodusDSP/Math/WrightOmega.h"

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <memory>
#include <new>
#include <utility>
#include <vector>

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

void SeekableNoiseCurve()
{
    constexpr auto seed = 0x7f4a7c15u;
    for (auto axis : { 0u, 0x68e31da4u })
        for (int knot = -128; knot < 128; ++knot)
        {
            const double t = knot;
            const auto bits = static_cast<std::uint64_t>(knot);
            const auto word = m::Mix32(seed ^ axis ^ static_cast<std::uint32_t>(bits)
                ^ (0x9e3779b9u * static_cast<std::uint32_t>(bits >> 32)));
            const float a = m::NoiseCurve(seed, t).Sample(axis);
            const float b = m::NoiseCurve(seed, t + 1).Sample(axis);
            CHECK(a == static_cast<float>(2.0 * word / 4294967295.0 - 1.0));
            float previous = a;
            for (int i = 1; i < 128; ++i)
            {
                const auto curve = m::NoiseCurve(seed, t + i / 128.0);
                const float v = curve.Sample(axis);
                CHECK(v >= std::min(a, b) && v <= std::max(a, b));
                CHECK(a <= b ? v >= previous : v <= previous);
                CHECK(curve.Sample(axis) == v);
                previous = v;
            }
            constexpr double h = 1.0 / 2048.0;
            const double left = (a - m::NoiseCurve(seed, t - h).Sample(axis)) / h;
            const double right = (m::NoiseCurve(seed, t + h).Sample(axis) - a) / h;
            CHECK(std::abs(left - right) < 0.006);
        }
    CHECK(m::NoiseCurve(seed, 0.5).Sample() != m::NoiseCurve(seed, 0.5).Sample(12));
    CHECK(m::NoiseCurve(seed, 0x1p32).Sample() != m::NoiseCurve(seed, 0).Sample());
    CHECK(m::NoiseCurve(seed, -0x1p63).Sample() != m::NoiseCurve(seed, 0).Sample());
    for (double t : { -0x1p64, 0x1p63, std::numeric_limits<double>::quiet_NaN() })
        CHECK(m::NoiseCurve(seed, t).Sample() == m::NoiseCurve(seed, 0).Sample());
}

void ReproducibleNoise()
{
    // Fixed word vectors exercise high-bit shifts and unsigned wrap.
    static_assert(m::Mix32(0) == 0 && m::Mix32(1) == 0x688990c0u);
    static_assert(m::Mix32(0xdeadbeefu) == 0xe628c683u && m::Mix32(0xffffffffu) == 0x6768824au);
    static_assert(m::XorShift32(0) == 0 && m::XorShift32(1) == 0x42021u);
    static_assert(m::XorShift32(0xffffffffu) == 0x3e01fu && m::XorShift32(0x80000000u) == 0x80084000u);
    static_assert(m::Lcg32(std::uint32_t{0xffffffffu}) == 0x3c558d52u);

    // Signed contact noise uses all the bits of the word, a post-step
    // zero repair, and a distinct rounding convention from Bipolar().
    constexpr auto signedDraw = [](std::uint32_t word) { return m::SignedXorShift32(word); };
    static_assert(signedDraw(0x88004000u) == -1.0f);
    static_assert(signedDraw(0xd66cbce7u) == 1.0f);
    static_assert(signedDraw(0x5e6cfce7u) == -0x1p-31f);
    static_assert(signedDraw(0xf2b58529u) == 0x1p-31f);
    for (std::uint32_t seed : { 0u, 1u, 0x80000000u, 0xffffffffu, 0xd1b54a35u })
    {
        std::uint32_t state = seed;
        const auto next = [&seed] {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            if (seed == 0)
                seed = 0x6d2b79f5u;
            const double signedWord = seed > 0x7fffffffu ? double(seed) - 4294967296.0 : double(seed);
            return static_cast<float>(signedWord / 2147483648.0);
        };
        for (int i = 0; i < 4096; ++i)
        {
            CHECK(m::SignedXorShift32(state) == next());
            CHECK(state == seed);
            const float a = next();
            const float b = next();
            const float c = next();
            CHECK(m::SignedXorShift32Sum3(state) == (a + b) + c);
            CHECK(state == seed);
        }
    }

    // Compare interleaved draws with the original integer recurrence and
    // scaling, including reseeding and the three draws consumed per sum.
    static_assert(sizeof(m::XorShift32Noise) == sizeof(std::uint32_t));
    m::XorShift32Noise stream;
    for (const std::uint32_t seed : { 0u, 1u, 0x80000000u, 0xffffffffu, 0x9e3779b9u })
    {
        stream.Seed(seed);
        m::XorShift32Noise fresh(seed);
        std::uint32_t word = seed ? seed : 1u;
        const auto next = [&word] {
            word ^= word << 13;
            word ^= word >> 17;
            word ^= word << 5;
            return word;
        };
        CHECK(stream.Next() == next());
        CHECK(fresh.Next() == word);
        for (int i = 0; i < 4096; ++i)
        {
            CHECK(stream.Unit() == static_cast<double>(next()) / 4294967296.0);
            CHECK(stream.Bipolar() == static_cast<double>(next()) / 2147483648.0 - 1.0);
            const double a = next(), b = next(), c = next();
            CHECK(stream.BipolarSum3() == (a + b + c) / 2147483648.0 - 3.0);
            CHECK(stream.Next() == next());
        }
    }

    // Check both scalar and vector transitions against widened arithmetic.
    std::uint32_t words[4] = { 0u, 1u, 0x80000000u, 0xffffffffu };
    auto lanes = m::UInt4::Load(words);
    for (int step = 0; step < 4096; ++step)
    {
        lanes = m::Lcg32(lanes);
        for (int i = 0; i < 4; ++i)
        {
            const auto next = static_cast<std::uint32_t>(1664525ull * words[i] + 1013904223ull);
            CHECK(m::Lcg32(words[i]) == next && lanes[i] == next);
            words[i] = next;
        }
    }

    auto resumed = m::Random::FromState(0x9e3779b97f4a7c15ull);
    CHECK(resumed.Next() == 0x6e789e6aa1b965f4ull);
    resumed = m::Random::FromState(0);
    resumed.Skip(2);
    CHECK(resumed.Next() == 0x06c45d188009454full);

    // The first normal clips. The next one uses words 3 and 4, then
    // bipolar uses word 5, even when the previous draw clipped.
    m::BoxMullerNoise noise;
    noise.Seed(1);
    CHECK(noise.ClippedGaussian() == -3.0);
    const double radius = std::sqrt(-2.0 * std::log((double(0x9b1e842f6e862629ull >> 11) + 1.0) * 0x1.0p-53));
    const double angle = std::acos(-1.0) * (double(0xf554f503555d8025ull >> 11) * 0x1.0p-52 - 1.0);
    CHECK(std::fabs(noise.ClippedGaussian() - radius * std::cos(angle)) < 1.0e-14);
    CHECK(noise.Bipolar() == double(0x860c1fb090599265ull >> 11) * 0x1.0p-52 - 1.0);
    noise.Seed(0);
    m::BoxMullerNoise fresh;
    const double first = noise.Bipolar();
    CHECK(first == fresh.Bipolar() && first > -1.0 && first < 1.0);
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

    // Counters immediately before the words 0 and UINT64_MAX. A random
    // sample would need about 2^53 draws to hit the top midpoint.
    for (const auto counter : { 0x61c8864680b583ebull, 0x31628af67b2131abull })
    {
        const auto start = m::Random::FromState(counter);
        auto raw = start, uniform = start, bipolar = start;
        const auto word = raw.Next();
        CHECK(word == (counter == 0x61c8864680b583ebull ? 0ull : 0xffffffffffffffffull));
        const double u = uniform.Uniform(), b = bipolar.Bipolar();
        CHECK(u == (word == 0 ? 0x1p-54 : 0x1.fffffffffffffp-1));
        CHECK(u > 0.0 && u < 1.0 && b > -1.0 && b < 1.0 && b == 2.0 * u - 1.0);
        const auto next = raw.Next();
        CHECK(uniform.Next() == next && bipolar.Next() == next);
    }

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
    for (int i = 0; i <= 6; ++i)
    {
        const auto v = m::Float4::Load(floats + i);
        const auto lo = m::WidenLow(v), hi = m::WidenHigh(v);
        alignas(16) float out[5] {};
        m::ToFloat4(lo, hi).Store(out + 1);
        for (int j = 0; j < 4; ++j)
        {
            const double x = j < 2 ? lo[j] : hi[j - 2];
            if (std::isnan(v[j]))
                CHECK(std::isnan(x) && std::isnan(out[j + 1]));
            else
            {
                CHECK(x == static_cast<double>(v[j]));
                CHECK(m::BitsOf(out[j + 1]) == m::BitsOf(v[j]));
            }
        }
        CHECK(out[0] == 0.0f);
    }
    const auto rounded = m::ToFloat4(m::Double2::Of(0.1, -0.1), m::Double2::Of(3.14, 1.01));
    CHECK(rounded[0] == 0.1f && rounded[1] == -0.1f && rounded[2] == 3.14f && rounded[3] == 1.01f);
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

    // SelectGreater: each lane is the scalar a > b ? ifTrue : ifFalse, bit
    // for bit, so an equal pair, a signed zero pair and a NaN on either side
    // all take ifFalse.
    {
        const double edges[] = {-inf, -2.5, -0.0, 0.0, 1.0e-310, 1.0, 1.0 + 0x1.0p-52, inf, nan, -nan};
        const double ifTrue = -0.0, ifFalse = nan;
        for (double a : edges)
            for (double b : edges)
            {
                const m::Double2 got = m::SelectGreater(m::Double2::Of(a, b), m::Double2::Of(b, a),
                                                        m::Double2::Of(ifTrue, 3.0), m::Double2::Of(ifFalse, 4.0));
                CHECK(m::BitsOf(got[0]) == m::BitsOf(a > b ? ifTrue : ifFalse));
                CHECK(got[1] == (b > a ? 3.0 : 4.0));
            }
    }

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

    // IsFinite: the C library's answer for every class, and no flag on a quiet
    // NaN. The signalling NaN is asked after the flag is read: GCC and clang 18
    // raise nothing on it, but clang 19 and 20 compile the bit test to a compare
    // that raises FE_INVALID, on x86-64 and arm64 alike. Nothing reads that flag.
    {
        const volatile float fs[] = { 0.0f, -0.0f, 1.0f, -fDenorm, std::numeric_limits<float>::max(), fInf, -fInf,
                                      fNan, -fNan, std::numeric_limits<float>::signaling_NaN() };
        const volatile double ds[] = { 0.0, -0.0, 1.0, -dDenorm, std::numeric_limits<double>::max(), dInf, -dInf,
                                       dNan, -dNan, std::numeric_limits<double>::signaling_NaN() };
        std::feclearexcept(FE_INVALID);
        bool agree = true;
        for (int i = 0; i < 9; ++i)
            agree = agree && m::IsFinite(fs[i]) == (i < 5) && m::IsFinite(ds[i]) == (i < 5);
        CHECK(agree);
        CHECK(std::fetestexcept(FE_INVALID) == 0);
        CHECK(!m::IsFinite(fs[9]) && !m::IsFinite(ds[9]));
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

// The ulp bounds FastMath.h states. First at the inputs where measuring
// found each function's error largest (L15 audit, 2026-12-10: at least 2e6
// points per function over its domain and around each branch and zero,
// 1e8 more in the worst region, against 80-bit long double, with and without
// fused multiply-adds), against mpmath at 300 bits given as hi + lo, so the
// bound is held to a fraction of an ulp on any platform. Then over seeded
// sweeps against the C library, with a margin for its own error.
struct UlpReference { double x, hi, lo; };
struct UlpReference2 { double y, x, hi, lo; };

constexpr UlpReference kExp2Worst[] = {
    {-140.02746327246587, 7.039362629387266e-43, -3.905027692240368e-59},
    {-0.37893425420125193, 0.7690054595804895, -5.447509910627999e-17},
    {0.925692865017588, 1.8995963181201467, -1.0878509358310927e-16},
    {386.9257210461258, 2.9939747185888117e+116, -1.7183130861028882e+100},
    {1023.996093749604, 1.7928322729580408e+308, -9.786823769453783e+291},
};
constexpr UlpReference kExpWorst[] = {
    {-419.64922896601547, 5.606031388935628e-183, -4.101109943724325e-199},
    {-0.22466900762397302, 0.7987805652858494, -5.458053122009045e-17},
    {1.2156586777706075, 3.3725147333745693, -2.1844104778022754e-16},
    {664.617159035353, 4.3607857240719395e+288, -2.6619125404206524e+272},
    {708.9081957398334, 7.497519186279947e+307, -4.9311519378874466e+291},
    {709.0817852767751, 8.918802846961849e+307, -4.929309164764313e+291},
    {709.7149965105563, 1.679990045987528e+308, -9.816955095727049e+291},
};
constexpr UlpReference kLogWorst[] = {
    {2.225681361160925e-308, -708.3961455436913, -5.681251579166981e-14},
    {0.6869873513744903, -0.37543939832012324, -2.756894109971308e-17},
    {0.987529503594527, -0.012548905595421699, -8.535179958744785e-19},
    {0.9960876851376458, -0.003919987985800364, -2.931022741218783e-19},
    {0.9991167504909116, -0.0008836398037713249, 5.413573782087974e-20},
    {1.0078162566148907, 0.007785867928952912, -2.2963297033755132e-19},
    {1.0078175355539105, 0.007787136948181275, -2.171108191076302e-19},
    {1.0078247516907586, 0.0077942970845742855, -2.1651796320085328e-19},
    {1.015965844342098, 0.01583973081767457, -1.6362675119935908e-18},
    {1.3739218956563852, 0.31766934768400035, -2.7550389092204523e-17},
};
constexpr UlpReference kLog2Worst[] = {
    {2.225073858506237e-308, -1022.0000000000007, 5.681217278488873e-14},
    {0.6874979887498909, -0.5405726019078703, -5.5219281632766695e-17},
    {0.9958780510988421, -0.005959005050279862, 4.247511563351512e-19},
    {0.9960853691436578, -0.0056587016278546775, -1.28378379471134e-19},
    {0.9960876851376458, -0.0056553472274585015, -1.7892312311633824e-19},
    {0.9960895835226772, -0.0056525976823115125, -1.282950729001309e-19},
    {0.9960923382086445, -0.005648607914368206, -1.2380055018235117e-19},
    {0.9991474345589135, -0.0012305165564011338, 1.08273995696784e-19},
    {1.0388155192055362, 0.05493947218404351, 3.2345376592480845e-18},
    {1.374171930353369, 0.4585625191127141, 2.7459788432655184e-17},
};
constexpr UlpReference kTanhWorst[] = {
    {-0.6882928167660118, -0.5968841563835742, -5.1737451458057547e-17},
    {-0.6591501699674499, -0.577797576780737, 4.291281193869342e-17},
    {-0.6361050576588052, -0.5622416969063627, -4.03253776890582e-17},
    {-0.6252458626320704, -0.5547699391302, -4.4166089000808593e-17},
    {-0.6250842316014814, -0.5546580431985262, 4.627676286102061e-17},
    {0.6250097302711025, 0.5546064597390508, -4.70672698408931e-17},
    {0.625061213057326, 0.5546421060034558, 4.4023315412709666e-17},
    {0.6255800486760933, 0.5550012299515122, 4.398834429850619e-17},
    {0.6315394868549096, 0.559111361151806, 3.7768694544378867e-17},
    {0.6321051050012108, 0.5595000409877261, 2.9436226052649175e-17},
    {0.632575111172768, 0.5598228313808153, -4.2895111729616753e-17},
    {0.6385564720363945, 0.5639158698039065, 5.3202102701209966e-17},
    {21.999999999985448, 1.0, -1.5562264482720514e-19},
};
constexpr UlpReference kAtanWorst[] = {
    {-2.4139212688211464, -1.1780544352725382, -2.62090441992398e-17},
    {-2.4128170047165383, -1.177892622931615, -2.8852379301028815e-17},
    {-2.2906070763551085, -1.159170530156871, -3.431749146108949e-17},
    {-1.5244826400358702, -0.9902425347468681, 2.057036345828623e-17},
    {0.6603805884247392, 0.5836380681777108, -1.2589477671549013e-17},
    {1.6883007224174105, 1.036049286485558, 2.1365268741532568e-17},
    {1.8142130681287116, 1.0670298437904189, 3.2888108599110074e-17},
    {2.4137793854516327, 1.1780336515963248, 2.92053787739624e-17},
};
constexpr UlpReference2 kAtan2Worst[] = {
    {-7.474875434817456e-19, -0.0033635563157434767, -3.141592653589793, 9.976663519155622e-17},
    {-5.153907962740462e-175, 3.699970292017576e-175, -0.9481602770831342, -4.8704718675171695e-17},
    {0.993503190001732, 0.41152235807679993, 1.1780973632125116, 9.814244512245596e-18},
    {-0.7590266979627667, 0.520153554612139, -0.9700110857178701, 3.611979630821521e-17},
    {-2.6654203037160737, 1.1040539015678217, -1.178097032992316, -8.850350122440474e-18},
    {2.380964771711645, 1.5714378722423339, 0.9874229912828214, -3.501273671560691e-17},
    {1.5491976024835072e+16, 1.721794633312101, 1.5707963267948966, -4.990871981137358e-17},
    {-1.7391398149214763, 1.739139485537292, -0.7853982580948995, -3.3057607343216835e-17},
    {1.1112973866542675, 2.6829082365750807, 0.392699211648914, -5.0133427009536945e-18},
    {1.8782063441512664, 2.8457657895279462, 0.5833732329366997, 2.315368850509553e-17},
    {-5.051940179666868, 3.334277463643285, -0.9874237410227136, 3.114597139401604e-17},
    {1.439234954506715, 3.4746176724970095, 0.39269937414897577, -4.075920988395022e-18},
    {-3.3942469859814686e+275, 2.473248132917774e+275, -0.9410940335143565, 3.921922789734495e-17},
};
constexpr UlpReference kSinWorst[] = {
    {-502008.4917853154, -0.741496213303572, -2.562631020910316e-17},
    {-158197.23499374953, 0.7206021669337971, 2.612808095551198e-17},
    {-4755.577386352068, 0.7130866785170902, 2.969326003865069e-17},
    {-0.8108174402019248, -0.7248505560582279, -2.590051760958526e-17},
    {0.7854895025031962, 0.7071713647378829, 2.3534579785959343e-17},
    {0.786265461064291, 0.7077197872264974, 2.297204953622398e-17},
    {3.1426683889231355, -0.0010757351258676106, -1.0840449189154629e-19},
    {3.9519013114872004, -0.7244999590020339, -2.5934757476860704e-17},
    {6.284545039874357, 0.0013597322757748036, 1.0840076565517299e-19},
    {9.432258193544836, -0.007480163017640825, -4.3352889856801997e-19},
    {47.88946325478511, -0.6929505620614117, 2.974515430719512e-17},
    {313.85611867801776, -0.29852487778223374, 2.600744897862071e-17},
    {314.4726006721329, 0.3082332644541626, -2.6085602302668607e-17},
    {3140.7391275942396, -0.7536028277598769, 2.671570036876842e-17},
    {3140.7480450531893, -0.7477112283688035, 2.6508085018736446e-17},
    {31423.004676532775, 0.7138323208658385, -2.6279032442078764e-17},
    {314455.37570247025, 0.7177976959902783, 2.8624893214109374e-17},
    {413441.44719405076, 1.0, -2.5893005528851475e-32},
    {897259.2822174933, 1.0, -1.6066831571029749e-24},
    {3139314.1473616264, 0.7523053184329714, -2.7086973440109887e-17},
};
constexpr UlpReference kCosWorst[] = {
    {-291116.4593746818, -0.7136300505138905, -2.484964050865404e-17},
    {-51218.12610380764, -0.7377450729440898, -2.9318088606301517e-17},
    {-3.9147196999566702, -0.7157303159770253, -2.7727887999296707e-17},
    {1.5721027730554291, -0.0013064458888917153, -1.083881862463316e-19},
    {4.708905671123754, -0.003483302216851255, -2.1669904139888372e-19},
    {7.055740454083173, 0.7161296002093805, 2.588609129132647e-17},
    {7.846368430537143, 0.007613129892908618, 4.3345097664517946e-19},
    {18.12109664049054, 0.7462009761705167, 2.850726790394013e-17},
    {315.607388697003, 0.12236554280064109, 6.5243396963399674e-18},
    {316.0414009077309, -0.30633374852544887, 2.5769641312142032e-17},
    {3145.4489306074684, -0.7553001399976428, -2.892874477357762e-17},
    {31410.428176159807, 0.7075115505900506, 2.785054580345489e-17},
    {313946.42079441826, 0.7082812134293669, 2.546966712630908e-17},
    {314406.6675331049, -0.7083450090039168, -2.8773690699366397e-17},
    {413441.44719405076, -2.2756539951781544e-16, 3.109935946163732e-33},
    {897259.2822174933, 1.7925864872317737e-12, -1.0084189853368305e-28},
    {3138649.6934695877, -0.7569284856121151, -2.6184195806545414e-17},
    {3143839.6285863835, -0.7409924279111865, -2.527049010657527e-17},
};
constexpr UlpReference kSinTurnsWorst[] = {
    {0.12501895019568782, 0.7071909696750861, -2.4611052042438993e-17},
    {0.12511871568003063, 0.7076340242949202, -2.4427394270215986e-17},
    {0.1266238406217275, 0.7142843855751994, -2.3999059925406772e-17},
    {0.12777884005443496, 0.7193444368067822, -2.3328370264026583e-17},
    {0.49999999999984546, 9.71022589845603e-13, 1.0096100134984864e-28},
    {0.9997101189783104, -0.0018213751692681029, -1.084066021742726e-19},
    {999.6313644295143, -0.7348103650061736, 2.7044746042914842e-17},
    {16814.369370114833, 0.7316721333066051, -2.772558671862244e-17},
    {28826.87208624969, -0.7199330126115594, 2.5105056596826856e-17},
    {999816.6268274811, -0.7151792733772554, 2.6749659304900763e-17},
};
constexpr UlpReference kCosTurnsWorst[] = {
    {-300436.6227252776, -0.7171405412740267, -2.8421926327259385e-17},
    {-68.38004725702599, -0.7291718541947195, 2.914024112890637e-17},
    {-0.3856634169929445, -0.7528611387438348, 2.5883913210240173e-17},
    {0.24999999999992273, 4.855112949228015e-13, 5.0480500732146975e-29},
    {0.3754525989277189, -0.7091147633500962, 2.6111839524198917e-17},
    {0.7499999999996909, -1.942045179691206e-12, -2.0192200178413477e-28},
    {1000.8809999384313, 0.7332550831840913, -2.866538970216932e-17},
    {999782.3789661922, -0.7245067320337455, 2.5471917382664247e-17},
};
constexpr UlpReference kTanWorst[] = {
    {-0.7853791612224595, -0.9999619963721694, -5.302512186788188e-17},
    {-0.7851476022273888, -0.999499003179746, -1.6531116353891767e-17},
    {-0.7850398339750015, -0.9992835978324194, -3.173843805001516e-17},
    {-0.7841789550672401, -0.9975645514520014, -4.7971214153433725e-17},
    {-0.7832666070293525, -0.9957459485714122, 5.2865460236357365e-17},
    {-0.7274232531791863, -0.8902877899920811, 5.383020230246904e-18},
    {0.7739484340894279, 0.9773587877339032, 2.2988054217246937e-17},
    {0.7847416473592348, 0.9986878291962294, 4.164299997413423e-17},
    {0.7852802860461502, 0.9997642730831765, 2.689243990574793e-17},
    {1.6335258047037153, -15.920553248741061, -5.286565595339294e-16},
    {3.140802492581415, -0.0007901611728250346, -4.049074741053543e-21},
    {4.743685214490332, -31.94229345769498, -1.370528179153607e-15},
    {6.282168549556636, -0.0010167579733237923, -8.177952602085218e-21},
    {3142.661113081542, 1.8203641733662297, -6.328314249060154e-17},
    {3143.289059289984, -7.9192754062579045, -2.465229417037446e-16},
    {327629.1003683156, -3.8126482514841284, -1.4219135464589834e-16},
    {413441.44719405076, -4394341152560466.0, -0.08293540933769941},
    {566405.4670544065, 7.866513608304178, -2.947168536365039e-16},
    {1569311.8602241208, 15.593410716546263, 3.3734180617185257e-16},
};
constexpr UlpReference kLog10Worst[] = {
    {1.0869563586450089e-195, -194.96378789250997, 2.8609505287289127e-15},
    {0.995924288917768, -0.0017736757881677198, -5.384084916872513e-20},
    {0.9960839033818256, -0.0017040780009813983, 6.53368745296792e-20},
    {0.9960888911712317, -0.0017019033207308985, -1.0682421490374759e-19},
    {1.000194067950335, 8.427446272308878e-05, 1.3097205945822438e-21},
    {9.992223062993634, 0.9996621205167938, 1.07431730177895e-17},
};
constexpr UlpReference kExp10Worst[] = {
    {-151.4380805736738, 3.6468628122723828e-152, -2.071893929007858e-168},
    {-0.6055947688578531, 0.24797347673958645, -1.3581742288431669e-17},
    {0.24087092577089098, 1.7412892776518192, -1.0852032318665369e-16},
    {290.4810058787248, 3.0269544014779688e+290, -1.6960594363452197e+274},
    {308.2534999997992, 1.7926685515366843e+308, -9.725110133603593e+291},
    {308.2534999998999, 1.7926685519522258e+308, -9.812027182943367e+291},
};
constexpr UlpReference kAsinhWorst[] = {
    {-0.500191994143168, -0.4813835432473976, 2.321951816501332e-17},
    {-0.5000612760878879, -0.48126663138708575, -2.5990056470089358e-17},
    {-0.2460492212813447, -0.243631869465207, 7.378359390263533e-18},
    {-0.232506602990619, -0.23046112399960153, -8.45141611595215e-18},
    {-0.23166172520418815, -0.22963812029406844, -3.467407351424239e-18},
    {3.728714381547402e-09, 3.728714381547402e-09, -8.640245908327555e-27},
    {0.2318922896131412, 0.22986273052593842, 8.995339418543148e-18},
    {0.23582368111289087, 0.2336908346972333, 9.687974574881875e-18},
    {0.5002333809128806, 0.4814205575500474, 2.2078501259176793e-17},
    {0.5002490210191174, 0.4814345451365476, -2.5529560420344627e-17},
    {268539407.1961968, 20.101655409659816, -8.584301544909886e-17},
};
constexpr UlpReference kAtanhWorst[] = {
    {-0.20291281992783144, -0.20576859318382548, 6.934462542365931e-18},
    {-0.20164364080763444, -0.20444526804585506, 8.848587634187579e-18},
    {-0.20006769604211705, -0.20280307175927298, -1.2822207467872661e-17},
    {-0.1717388484444518, -0.17345780733095342, 1.0842066041639729e-17},
    {0.17166631277116612, 0.17338306821576452, 1.0949720122346246e-17},
    {0.20082387131467277, 0.20359090087748796, 2.6451205592729087e-18},
    {0.20112097482381724, 0.20390050945330243, -2.5099869831571563e-18},
    {0.49964254466261143, 0.5488296507315871, 3.619050172409969e-17},
    {0.9990239274615252, 3.812316338633721, -1.6854378160754515e-16},
    {0.9990242553405673, 3.8124844071974975, -1.452684381868142e-16},
};
constexpr UlpReference kAcosWorst[] = {
    {-0.9993594529359148, 3.105798367476171, -9.089960764613396e-17},
    {-0.50014075773949, 2.0945576430581245, 1.6632230448180342e-16},
    {-0.5000200413493584, 2.094418244304691, 1.4893197408862394e-16},
    {0.4999522214675695, 1.0472527202151285, 1.0133334110615242e-16},
    {0.5631894886515423, 0.9725557462664699, -5.05196205270342e-17},
    {0.5825469774721818, 0.9489375461002224, 1.586582769941181e-17},
    {0.8793799745416822, 0.4962379410258213, 9.468901011280885e-18},
    {0.9997158446122129, 0.023839834151591816, -1.5400189640733585e-18},
};
constexpr UlpReference kAsinWorst[] = {
    {-0.540117228535006, -0.5705763973249168, 1.6891960015089538e-17},
    {-0.500208202458739, -0.523839203778884, -8.993626856216813e-18},
    {7.455014437515133e-09, 7.455014437515133e-09, 6.905485476034671e-26},
    {0.5001300953109978, 0.5237490032394335, 1.1203888122583228e-17},
    {0.5048779577939416, 0.5292405744935368, 3.2302566137285935e-17},
    {0.5093653360033038, 0.534447119759791, 2.296405461019995e-17},
    {0.528931599955211, 0.557341151457417, -4.600612125299536e-17},
    {0.9992572759695318, 1.5322524300403393, -4.1453414994569933e-17},
};
constexpr UlpReference kExpm1Worst[] = {
    {-39.96047390487715, -1.0, 4.419637897166435e-18},
    {-0.35003623678672274, -0.2953374454506407, 3.56133195906744e-19},
    {-0.34966102105953, -0.2950729953679975, -2.7340887037266175e-17},
    {-0.003134401248047601, -0.003129494140742353, 7.698922783784067e-20},
    {-0.003086946376499533, -0.0030821866564603277, 1.5707234358436045e-19},
    {-0.0030001131003439385, -0.002995617258171997, 2.1592655827602185e-19},
    {-0.003000106995544924, -0.002995611171660605, -2.0624264503785462e-19},
    {-0.0030000000000006055, -0.0029955044966276274, -2.1641314779624476e-19},
    {0.0029992986513649516, 0.003003801047783529, 2.1576533583382016e-19},
    {0.0030018349830966446, 0.003006345001377289, -1.1785587438662e-19},
    {0.003002286913508884, 0.0030067982905506913, 2.1615524068006366e-19},
    {0.013543467272074006, 0.013635595466848541, 6.745143789364188e-20},
    {0.013563418406518535, 0.013655818848630494, 5.382818538944507e-20},
    {0.3498447384520808, 0.418847239072302, -2.7145677173720384e-17},
    {0.3500052231539304, 0.41907496062085825, 4.453854086383257e-19},
    {0.3598275109453084, 0.43308220224588323, 2.25726891331077e-18},
    {0.7463121079808822, 1.1092071276457445, -4.708198872637216e-19},
    {0.8366680875005484, 1.3086618881666292, 2.0100793297780745e-18},
    {0.8748949694876984, 1.3986233520970484, -8.212239833194407e-20},
    {0.9779044861964263, 1.6588786830622386, 2.1954163597718947e-18},
    {1.5612013783928036, 3.7645418257599066, 1.0359116534446085e-18},
    {709.7149965105563, 1.679990045987528e+308, -9.816955095727049e+291},
};
constexpr UlpReference kSinhWorst[] = {
    {-19.989779305893425, -240115862.52445993, -1.3791389049200872e-08},
    {-19.9806620071847, -237936604.05225775, -1.3796620846084284e-08},
    {-0.7414251410386208, -0.8112451012435884, -1.2274205752309398e-17},
    {-0.715252310861274, -0.7778169094752727, 7.116892163436372e-18},
    {-0.3973743587893068, -0.4079152302325212, 7.041305492674797e-18},
    {-0.06236114949234728, -0.06240157686627959, -1.0671532295977325e-18},
    {-0.06223493525611939, -0.062275117629111226, -1.847696831103517e-18},
    {-0.06212905263006485, -0.06216903023413936, -1.4660778488160203e-18},
    {-0.00010007485410759944, -0.00010007485427464066, -4.8388810191618244e-21},
    {0.00010007903613233827, 0.00010007903629940043, -5.053368148603954e-21},
    {0.003266609427279654, 0.0032666152368045157, -1.009229781848762e-19},
    {0.0077963242840903835, 0.007796403264567821, 3.9032876777123047e-19},
    {0.03077823932974111, 0.030783098931013227, 2.9532162866593e-19},
    {0.8225901495131764, 0.9185480238071935, -1.0893675171052597e-17},
    {19.985801691380274, 239162671.1554927, 1.3814375271550735e-08},
    {20.01779241736111, 246937354.47120097, 1.3806697470065874e-08},
    {709.076521910752, 4.435991622763615e+307, -5.341652013022804e+290},
    {709.0820364134174, 4.4605214832192415e+307, 6.399353353337843e+290},
};
constexpr UlpReference kCbrtWorst[] = {
    {-6.676861386740479e-232, -8.740255333608299e-78, 4.798775795280133e-94},
    {-8.559236200811528e-236, -4.4070198208353506e-79, 2.9463735437330673e-96},
    {6.4360263016579924e-232, 8.633878579060353e-78, -3.214467364609883e-94},
    {6.445046606485626e-232, 8.637910252092658e-78, -6.236001429454851e-94},
    {4.005883914728322, 1.5881790150062374, -6.750758513958362e-18},
    {4.366824373818476, 1.6345137382928867, 1.1381106778722624e-17},
    {1.536557745058517e+219, 1.1539392934380098e+73, -7.39418533361348e+55},
    {1.5518667089496479e+231, 1.157758928420248e+77, -4.29241246012006e+60},
};

// Error in ulp of the exact hi + lo: got - hi is exact (Sterbenz) within a
// few ulp, so only the division rounds.
double UlpsFromExact(double got, double hi, double lo)
{
    return std::fabs((got - hi) - lo) / std::ldexp(1.0, std::max(std::ilogb(hi), -1022) - 52);
}

template <std::size_t N, class Fast, class Bound>
void CheckWorstCases(const char* name, const UlpReference (&cases)[N], Fast fast, Bound bound)
{
    double worst = 0.0, where = 0.0;
    for (const UlpReference& c : cases)
    {
        const double error = UlpsFromExact(fast(c.x), c.hi, c.lo);
        CHECK(error <= bound(c));
        if (error > worst)
        {
            worst = error;
            where = c.x;
        }
    }
    std::printf("%-8s at its worst inputs: %.3f ulp at %.17g\n", name, worst, where);
}

// Largest error in ulp of the C library's result over 100000 seeded points
// from `from` to `to`, or with |x| log-uniform and both signs.
double WorstUlpsAgainstLibrary(double (*fast)(double), double (*reference)(double), double from, double to,
                               bool logarithmic, std::uint64_t seed)
{
    m::Random random(seed);
    double worst = 0.0;
    for (int i = 0; i < 100000; ++i)
    {
        const double u = random.Uniform();
        const double x = logarithmic ? (i & 1 ? -1.0 : 1.0) * std::exp(std::log(from) + (std::log(to) - std::log(from)) * u)
                                     : from + (to - from) * u;
        const double want = reference(x);
        if (want == 0.0 || !std::isfinite(want))
            continue;
        worst = std::max(worst, std::fabs(fast(x) - want) / std::ldexp(1.0, std::max(std::ilogb(want), -1022) - 52));
    }
    return worst;
}

double FastLogAbs(double x) { return m::Log(std::fabs(x)); }
double LibLogAbs(double x) { return std::log(std::fabs(x)); }
double FastLog2Abs(double x) { return m::Log2(std::fabs(x)); }
double LibLog2Abs(double x) { return std::log2(std::fabs(x)); }
double FastLog10Abs(double x) { return m::Log10(std::fabs(x)); }
double LibLog10Abs(double x) { return std::log10(std::fabs(x)); }

// A float result in float ulps of the C library's double result, whose own
// error is below 1e-8 of a float ulp.
double FloatUlps(float got, double want)
{
    return std::fabs(static_cast<double>(got) - want) / std::ldexp(1.0, std::max(std::ilogb(want), -126) - 23);
}

void UlpBounds()
{
    const auto bound = [](double ulps) { return [ulps](const UlpReference&) { return ulps; }; };
    CheckWorstCases("Exp2", kExp2Worst, [](double x) { return m::Exp2(x); }, bound(0.52));
    CheckWorstCases("Exp", kExpWorst, [](double x) { return m::Exp(x); }, bound(0.52));
    CheckWorstCases("Log", kLogWorst, [](double x) { return m::Log(x); }, bound(0.76));
    CheckWorstCases("Log2", kLog2Worst, [](double x) { return m::Log2(x); }, bound(0.9));
    CheckWorstCases("Tanh", kTanhWorst, [](double x) { return m::Tanh(x); }, bound(2.0));
    CheckWorstCases("Atan", kAtanWorst, [](double x) { return m::Atan(x); }, bound(2.0));
    // 1.1 ulp where the result is below 1e-12, 0.8 elsewhere.
    const auto nearZero = [](const UlpReference& c) { return std::fabs(c.hi) < 1.0e-12 ? 1.1 : 0.8; };
    CheckWorstCases("Sin", kSinWorst, [](double x) { return m::Sin(x); }, nearZero);
    CheckWorstCases("Cos", kCosWorst, [](double x) { return m::Cos(x); }, nearZero);
    CheckWorstCases("SinTurns", kSinTurnsWorst, [](double p) { return m::SinTurns(p); }, bound(0.8));
    CheckWorstCases("CosTurns", kCosTurnsWorst, [](double p) { return m::CosTurns(p); }, bound(0.8));
    CheckWorstCases("Tan", kTanWorst, [](double x) { return m::Tan(x); },
                    [](const UlpReference& c) { return std::fabs(c.x) <= 0.78539816339744830962 ? 1.6 : 2.5; });
    CheckWorstCases("Expm1", kExpm1Worst, [](double x) { return m::Expm1(x); }, bound(2.0));
    CheckWorstCases("Sinh", kSinhWorst, [](double x) { return m::Sinh(x); }, bound(2.4));
    CheckWorstCases("Log10", kLog10Worst, [](double x) { return m::Log10(x); }, bound(1.6));
    CheckWorstCases("Exp10", kExp10Worst, [](double x) { return m::Exp10(x); }, bound(1.0));
    CheckWorstCases("Asinh", kAsinhWorst, [](double x) { return m::Asinh(x); }, bound(5.0));
    CheckWorstCases("Atanh", kAtanhWorst, [](double x) { return m::Atanh(x); }, bound(3.1));
    CheckWorstCases("Asin", kAsinWorst, [](double x) { return m::Asin(x); }, bound(3.5));
    CheckWorstCases("Acos", kAcosWorst, [](double x) { return m::Acos(x); }, bound(3.0));
    CheckWorstCases("Cbrt", kCbrtWorst, [](double x) { return m::Cbrt(x); }, bound(1.0));
    {
        double worst = 0.0;
        for (const UlpReference2& c : kAtan2Worst)
            worst = std::max(worst, UlpsFromExact(m::Atan2(c.y, c.x), c.hi, c.lo));
        std::printf("Atan2    at its worst inputs: %.3f ulp\n", worst);
        CHECK(worst <= 3.0);
    }

    // The C library is within 1 ulp for these (glibc 2.39: 0.83 at most) and
    // within 2.5 for tanh, log10, sinh, asinh and atanh (glibc: 2.1). Apple's
    // tan is the exception, 3.53 ulp at its worst known input (Gladman,
    // Innocente, Mather and Zimmermann, "Accuracy of Mathematical Functions in
    // Single, Double, Double Extended, and Quadruple Precision", August 2025,
    // table 3, Apple Math Library 15.3.2), so the sweeps against it allow that
    // much there; Tan's own bound is held at its worst inputs above.
#if defined(__APPLE__)
    const double tanMargin = 3.6;
#else
    const double tanMargin = 1.0;
#endif
    struct Sweep1
    {
        const char* name;
        double (*fast)(double);
        double (*reference)(double);
        double from, to;
        bool logarithmic;
        double bound, margin;
    };
    const Sweep1 sweeps[] = {
        {"Exp2", m::Exp2, LibExp2, -1022.0, 1023.99, false, 0.52, 1.0},
        {"Exp", m::Exp, LibExp, -708.0, 709.78, false, 0.52, 1.0},
        {"Log", FastLogAbs, LibLogAbs, 1.0e-300, 1.0e300, true, 0.76, 1.0},
        {"Log", m::Log, LibLog, 0.98, 1.02, false, 0.76, 1.0},
        {"Log2", FastLog2Abs, LibLog2Abs, 1.0e-300, 1.0e300, true, 0.9, 1.0},
        {"Log2", m::Log2, LibLog2, 0.98, 1.02, false, 0.9, 1.0},
        {"Tanh", m::Tanh, LibTanh, -25.0, 25.0, false, 2.0, 2.5},
        {"Atan", m::Atan, LibAtan, 1.0e-300, 1.0e300, true, 2.0, 1.0},
        {"Sin", m::Sin, LibSin, -1.6e6, 1.6e6, false, 0.8, 1.0},
        {"Cos", m::Cos, LibCos, -1.6e6, 1.6e6, false, 0.8, 1.0},
        {"Tan", m::Tan, LibTan, -0.785, 0.785, false, 1.6, tanMargin},
        {"Tan", m::Tan, LibTan, -1.6e6, 1.6e6, false, 2.5, tanMargin},
        {"Expm1", m::Expm1, LibExpm1, -1.0, 1.0, false, 2.0, 1.0},
        {"Expm1", m::Expm1, LibExpm1, 1.0e-300, 700.0, true, 2.0, 1.0},
        {"Sinh", m::Sinh, LibSinh, -1.0, 1.0, false, 2.4, 2.5},
        {"Sinh", m::Sinh, LibSinh, 1.0e-300, 710.0, true, 2.4, 2.5},
        {"Log10", FastLog10Abs, LibLog10Abs, 1.0e-300, 1.0e300, true, 1.6, 2.5},
        {"Log10", m::Log10, LibLog10, 0.5, 2.0, false, 1.6, 2.5},
        {"Exp10", m::Exp10, LibExp10, -307.0, 308.0, false, 1.0, 1.0},
        {"Asinh", m::Asinh, LibAsinh, -2.0, 2.0, false, 5.0, 2.5},
        {"Asinh", m::Asinh, LibAsinh, 1.0e-300, 1.0e300, true, 5.0, 2.5},
        {"Atanh", m::Atanh, LibAtanh, -1.0, 1.0, false, 3.1, 2.5},
        {"Atanh", m::Atanh, LibAtanh, 1.0e-300, 1.0, true, 3.1, 2.5},
        {"Asin", m::Asin, LibAsin, -1.0, 1.0, false, 3.5, 1.0},
        {"Acos", m::Acos, LibAcos, -1.0, 1.0, false, 3.0, 1.0},
    };
    std::uint64_t seed = 101;
    for (const Sweep1& s : sweeps)
    {
        const double worst = WorstUlpsAgainstLibrary(s.fast, s.reference, s.from, s.to, s.logarithmic, ++seed);
        std::printf("%-6s [%g, %g] against the C library: %.3f ulp (bound %g + %g)\n", s.name, s.from, s.to,
                    worst, s.bound, s.margin);
        CHECK(worst <= s.bound + s.margin);
    }

    // The float overloads: each function's worst inputs over every float (the
    // first of each pair without fused multiply-adds, the second with), then
    // seeded floats of every binade of its domain.
    m::Random random(103);
    const auto anyFloat = [&random](float from, float to) {
        // A random bit pattern between two positive floats: every binade alike.
        const std::uint32_t low = m::BitsOf(from), high = m::BitsOf(to);
        return m::FloatFromBits(low + static_cast<std::uint32_t>(random.Next() % (high - low)));
    };
    double worstExp2 = 0.0, worstExp = 0.0, worstLog = 0.0, worstLog2 = 0.0, worstAtan = 0.0;
    for (const float x : {-0.4959549f, -0.49865904f, -126.356415f})
        worstExp2 = std::max(worstExp2, FloatUlps(m::Exp2(x), std::exp2(static_cast<double>(x))));
    for (const float x : {-5.195791f, 5.1991153f, -87.595345f})
        worstExp = std::max(worstExp, FloatUlps(m::Exp(x), std::exp(static_cast<double>(x))));
    worstLog = FloatUlps(m::Log(1.1317979f), std::log(static_cast<double>(1.1317979f)));
    worstLog2 = FloatUlps(m::Log2(1.0901316f), std::log2(static_cast<double>(1.0901316f)));
    for (const float x : {0.44434485f, 0.41440412f})
        worstAtan = std::max(worstAtan, FloatUlps(m::detail::AtanPositiveF(x), std::atan(static_cast<double>(x))));
    for (int i = 0; i < 200000; ++i)
    {
        const float e = anyFloat(1.0e-45f, 150.0f) * (i & 1 ? -1.0f : 1.0f);
        if (e < 128.0f)
            worstExp2 = std::max(worstExp2, FloatUlps(m::Exp2(e), std::exp2(static_cast<double>(e))));
        const float ex = anyFloat(1.0e-45f, 104.0f) * (i & 1 ? -1.0f : 1.0f);
        if (ex < 88.72f)
            worstExp = std::max(worstExp, FloatUlps(m::Exp(ex), std::exp(static_cast<double>(ex))));
        const float x = anyFloat(1.0e-45f, 3.0e38f);
        worstLog = std::max(worstLog, FloatUlps(m::Log(x), std::log(static_cast<double>(x))));
        worstLog2 = std::max(worstLog2, FloatUlps(m::Log2(x), std::log2(static_cast<double>(x))));
        worstAtan = std::max(worstAtan, FloatUlps(m::detail::AtanPositiveF(x), std::atan(static_cast<double>(x))));
    }
    std::printf("float Exp2 %.3f (bound 1.5), Exp %.3f (1.5), Log %.3f (2.9), Log2 %.3f (4), atan %.3f (3) ulp\n",
                worstExp2, worstExp, worstLog, worstLog2, worstAtan);
    CHECK(worstExp2 <= 1.5 && worstExp <= 1.5 && worstLog <= 2.9 && worstLog2 <= 4.0 && worstAtan <= 3.0);

    // SinCos: 2.1 ulp where the result is at least 1/1024, 8.9e-8 absolute.
    double worstSinCos = 0.0, worstAbsolute = 0.0;
    const auto sinCos = [&](float x) {
        float s = 0.0f, c = 0.0f;
        m::SinCos(x, s, c);
        const double want[2] = {std::sin(static_cast<double>(x)), std::cos(static_cast<double>(x))};
        const float got[2] = {s, c};
        for (int k = 0; k < 2; ++k)
        {
            worstAbsolute = std::max(worstAbsolute, std::fabs(static_cast<double>(got[k]) - want[k]));
            if (std::fabs(want[k]) >= 1.0 / 1024.0)
                worstSinCos = std::max(worstSinCos, FloatUlps(got[k], want[k]));
        }
    };
    for (const float x : {637.491f, 755.3018f, 147.71739f, 171.1543f, 120.19711f, 2.357761f, 505.79642f, 252.89821f})
    {
        sinCos(x);
        sinCos(-x);
    }
    for (int i = 0; i < 400000; ++i)
        sinCos(anyFloat(1.0e-45f, 1.6e6f) * (i & 1 ? -1.0f : 1.0f));
    std::printf("float SinCos %.3f ulp (bound 2.1), %.3g absolute (bound 8.9e-8)\n", worstSinCos, worstAbsolute);
    CHECK(worstSinCos <= 2.1 && worstAbsolute <= 8.9e-8);

    double worstAtan2 = 0.0;
    const auto atan2 = [&worstAtan2](float y, float x) {
        worstAtan2 = std::max(worstAtan2, FloatUlps(m::Atan2(y, x), std::atan2(static_cast<double>(y), static_cast<double>(x))));
    };
    atan2(-0.38428795f, 0.9114117f);
    atan2(0.4282708f, 0.9638253f);
    for (int i = 0; i < 400000; ++i)
    {
        atan2(static_cast<float>(random.Bipolar()), static_cast<float>(random.Bipolar()));
        atan2(anyFloat(1.0e-45f, 3.0e38f) * (i & 1 ? -1.0f : 1.0f), anyFloat(1.0e-45f, 3.0e38f) * (i & 2 ? -1.0f : 1.0f));
    }
    std::printf("float Atan2 %.3f ulp (bound 3.5)\n", worstAtan2);
    CHECK(worstAtan2 <= 3.5);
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
        // The worst of 2e7 points on [30, 60] against long double, its exact
        // value as hi + lo (mpmath, 300 bits).
        static constexpr double kWorst[][3] = {
            { 47.21634162100998, 1.8656179845683057e+19, 39.61326184398201 },
            { 48.68436358737503, 7.974299821779907e+19, -5555.4170017706165 },
        };
        for (const auto& w : kWorst)
            worstLow = std::max(worstLow, std::fabs(((m::BesselI0(w[0]) - w[1]) - w[2]) / w[1]));
        std::printf("BesselI0 [0, 60]: worst %.3g (bound 5e-15); [0, 713]: worst %.3g (bound 5e-14)\n", worstLow, worst);
        CHECK(worstLow <= 5.0e-15 && worst <= 5.0e-14);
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

    // W4 regression: Complex::Sqrt must not overflow for |z| > DBL_MAX / 2.
    {
        const m::Complex sPos = m::Sqrt(m::Complex(1.0e308, 0.0));
        CHECK(m::IsFinite(sPos) && std::fabs(sPos.re / 1.0e154 - 1.0) < 1.0e-14 && sPos.im == 0.0);
        const m::Complex sNeg = m::Sqrt(m::Complex(-1.0e308, 0.0));
        CHECK(m::IsFinite(sNeg) && sNeg.re == 0.0 && std::fabs(sNeg.im / 1.0e154 - 1.0) < 1.0e-14);
        const m::Complex sDiag = m::Sqrt(m::Complex(1.0e308, -1.0e307));
        CHECK(m::IsFinite(sDiag) && sDiag.re > 0.9e154 && sDiag.im < 0.0);
    }
}

// A row permutation forces successive pivots. Before permutation the matrix
// differs from I by less than 1/2 in max row sum, so it is well conditioned.
template <std::size_t N, typename T>
void CheckInverseResidual(T coupling)
{
    std::array<std::array<T, N>, N> a {};
    for (std::size_t i = 0; i < N; ++i)
        for (std::size_t j = 0; j < N; ++j)
        {
            const double weight = (static_cast<double>((7 * i + 3 * j) % 17) - 8.0) / (16.0 * N);
            a[(i + 1) % N][j] = (i == j ? 1.0 : 0.0) + coupling * weight;
        }
    const auto inverse = m::Inverse(a);
    constexpr double tolerance = 8.0 * N * std::numeric_limits<double>::epsilon();
    for (std::size_t i = 0; i < N; ++i)
        for (std::size_t j = 0; j < N; ++j)
        {
            T left {}, right {};
            for (std::size_t k = 0; k < N; ++k)
            {
                left += inverse[i][k] * a[k][j];
                right += a[i][k] * inverse[k][j];
            }
            const T expected = i == j ? 1.0 : 0.0;
            CHECK(m::Abs(left - expected) < tolerance);
            CHECK(m::Abs(right - expected) < tolerance);
        }
}

void MatrixInverse()
{
    // A small but well-scaled pivot must survive without an absolute cutoff.
    const std::array<std::array<float, 1>, 1> tiny {{ { -0x1p-90f } }};
    CHECK(m::Inverse(tiny)[0][0] == -0x1p90f);

    // First row wins a tie. Its off-diagonal entry is computed as -1/10
    // directly. Swapping the rows would round 1 - 11 * (1/10) differently.
    const std::array<std::array<double, 2>, 2> tied {{ { 1.0, 1.0 }, { 1.0, 11.0 } }};
    CHECK(m::Inverse(tied)[0][1] == -0.1);

    // Only the imaginary part of the second row supplies a nonzero pivot.
    const std::array<std::array<m::Complex, 2>, 2> imaginary {{
        { 0.0, 1.0 }, { m::Complex(0.0, 2.0), 1.0 }
    }};
    const auto z = m::Inverse(imaginary);
    CHECK(z[0][0] == m::Complex(0.0, 0.5) && z[0][1] == m::Complex(0.0, -0.5));
    CHECK(z[1][0] == 1.0 && z[1][1] == 0.0);

    // Permuting the rows of an upper bidiagonal matrix permutes the
    // columns of its inverse. Cover every pivot order, including cycles
    // that would fail if the final permutation were applied backwards.
    std::array<std::size_t, 4> rows { 0, 1, 2, 3 };
    do
    {
        std::array<std::array<double, 4>, 4> a {};
        for (std::size_t i = 0; i < rows.size(); ++i)
        {
            a[rows[i]][i] = 1.0;
            if (i + 1 < rows.size())
                a[rows[i]][i + 1] = 2.0;
        }
        const auto inverse = m::Inverse(a);
        for (std::size_t i = 0; i < rows.size(); ++i)
        {
            double entry = 1.0;
            for (std::size_t j = 0; j < rows.size(); ++j)
            {
                CHECK(inverse[i][rows[j]] == (j < i ? 0.0 : entry));
                if (j >= i)
                    entry *= -2.0;
            }
        }
    } while (std::next_permutation(rows.begin(), rows.end()));

    // Real junctions and complex mobility systems at both setup sizes.
    CheckInverseResidual<10>(1.0);
    CheckInverseResidual<26>(1.0);
    CheckInverseResidual<10>(m::Complex(0.75, -0.5));
    CheckInverseResidual<26>(m::Complex(0.75, -0.5));
}

// Rotate a diagonally dominant tridiagonal system to force successive
// row swaps. Check both its known solution and the original equations.
template <std::size_t N>
void CheckSolveResidual()
{
    double matrix[N][N] {}, rhs[N] {}, x[N] {};
    for (std::size_t i = 0; i < N; ++i)
    {
        const std::size_t row = (i + 1) % N;
        matrix[row][i] = 4.0;
        if (i > 0)
            matrix[row][i - 1] = -1.0;
        if (i + 1 < N)
            matrix[row][i + 1] = -1.0;
        rhs[row] = 2.0 * (i + 1) + (i + 1 == N ? N + 1 : 0);
    }
    CHECK(m::SolveLinearSystem(matrix, rhs, x, 1.0e-13));
    constexpr double tolerance = 16.0 * N * std::numeric_limits<double>::epsilon();
    for (std::size_t i = 0; i < N; ++i)
    {
        CHECK(std::fabs(x[i] - (i + 1)) < tolerance);
        double sum = 0.0;
        for (std::size_t j = 0; j < N; ++j)
            sum += matrix[i][j] * x[j];
        CHECK(std::fabs(sum - rhs[i]) < tolerance);
    }
}

void LinearSystem()
{
    CheckSolveResidual<3>();
    CheckSolveResidual<9>();

    // Swapping tied pivots would give 2 * (1/3) instead of 1 - (1/3).
    const double tied[2][2] { { 1, 1 }, { 1, -2 } };
    double inPlace[2] { 1, 0 };
    CHECK(m::SolveLinearSystem(tied, inPlace, inPlace, 0.0));
    CHECK(inPlace[0] == 1.0 - 1.0 / 3.0 && inPlace[1] == 1.0 / 3.0);

    constexpr double floor = 1.0e-13;
    double matrix[2][2] { { 1, 0 }, { 0, -floor } };
    const double rhs[2] { 3, floor };
    double x[2] {};
    CHECK(m::SolveLinearSystem(matrix, rhs, x, floor));
    CHECK(x[0] == 3 && x[1] == -1);
    matrix[1][1] = -std::nextafter(floor, 0.0);
    CHECK(!m::SolveLinearSystem(matrix, rhs, x, floor));
    matrix[1][1] = 0.0;
    CHECK(!m::SolveLinearSystem(matrix, rhs, x, 0.0));
    matrix[1][1] = std::numeric_limits<double>::infinity();
    CHECK(!m::SolveLinearSystem(matrix, rhs, x, floor));
    matrix[1][1] = std::numeric_limits<double>::quiet_NaN();
    CHECK(!m::SolveLinearSystem(matrix, rhs, x, floor));
    CHECK(!m::SolveLinearSystem(tied, rhs, x, -1.0));
    CHECK(!m::SolveLinearSystem(tied, rhs, x, std::numeric_limits<double>::quiet_NaN()));

    // Back substitution solves the last row before the first overflows.
    const double small[2][2] { { 0.25, 0 }, { 0, 1 } };
    const double huge[2] { std::numeric_limits<double>::max(), 2 };
    CHECK(!m::SolveLinearSystem(small, huge, x, floor));
    CHECK(x[0] == 3 && x[1] == -1);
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

void WrightOmegaChecks()
{
    // Exact closed-form values: omega(1) = 1, omega(0) = Omega (~0.56714329040978387).
    CHECK(std::fabs(m::WrightOmega(1.0) - 1.0) <= 1.0e-15);
    constexpr double kOmegaConst = 0.5671432904097838729999686622;
    CHECK(std::fabs(m::WrightOmega(0.0) - kOmegaConst) <= 1.0e-15);

    // Inversion identity: omega(y + ln(y)) == y across 450 decades.
    double worstInvRel = 0.0;
    double worstCondInv = 0.0;
    for (int exp10 = -280; exp10 <= 150; exp10 += 5)
    {
        for (double mant : { 1.0, 2.3, 7.1 })
        {
            const double y = mant * std::pow(10.0, static_cast<double>(exp10));
            const double v = y + std::log(y);
            const double got = m::WrightOmega(v);
            const double rel = std::fabs(got - y) / y;
            worstInvRel = std::fmax(worstInvRel, rel);
            worstCondInv = std::fmax(worstCondInv, rel / (1.0 + std::fabs(v) / (1.0 + y)));
        }
    }
    std::printf("WrightOmega inversion: worst raw rel %.3g, conditioned %.3g\n", worstInvRel, worstCondInv);
    CHECK(worstCondInv <= 2.0e-15);

    // Residual |w + ln(w) - v| <= 2e-15 * (1 + |v|) and strict monotonicity.
    double prevW = -1.0;
    double worstRes = 0.0;
    for (int i = -700; i <= 500; ++i)
    {
        const double v = static_cast<double>(i);
        const double w = m::WrightOmega(v);
        CHECK(w > 0.0 && std::isfinite(w));
        CHECK(w > prevW);
        prevW = w;
        const double res = std::fabs(w + std::log(w) - v) / (1.0 + std::fabs(v));
        worstRes = std::fmax(worstRes, res);
    }
    CHECK(worstRes <= 2.0e-15);

    // Large finite v without overflow.
    const double hugeV = 1.0e300;
    const double hugeW = m::WrightOmega(hugeV);
    CHECK(std::isfinite(hugeW) && std::fabs(hugeW - hugeV) / hugeV < 1.0e-14);

    // Underflow, infinities, and NaN.
    CHECK(m::WrightOmega(-709.0) == 0.0);
    CHECK(m::WrightOmega(-1.0e6) == 0.0);
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    CHECK(m::WrightOmega(-inf) == 0.0);
    CHECK(std::isinf(m::WrightOmega(inf)) && m::WrightOmega(inf) > 0.0);
    CHECK(std::isnan(m::WrightOmega(nan)));
}

void MonotonicLerpAndLowestBit()
{
    static_assert(m::MonotonicLerp(2.0, 10.0, 0.0) == 2.0, "MonotonicLerp constexpr t=0");
    static_assert(m::MonotonicLerp(2.0, 10.0, 1.0) == 10.0, "MonotonicLerp constexpr t=1");
    static_assert(m::MonotonicLerp(-4.0, 4.0, 0.5) == 0.0, "MonotonicLerp constexpr midpoint");

    // Exact endpoint guarantees including large magnitude mismatch.
    CHECK(m::MonotonicLerp(1.0e8f, 1.0f, 0.0f) == 1.0e8f);
    CHECK(m::MonotonicLerp(1.0e8f, 1.0f, 1.0f) == 1.0f);
    CHECK(m::MonotonicLerp(1.0f, 1.0e8f, 1.0f) == 1.0e8f);
    CHECK(m::MonotonicLerp(-3.5, 7.25, 0.0) == -3.5);
    CHECK(m::MonotonicLerp(-3.5, 7.25, 1.0) == 7.25);

    // Monotonicity on [0, 1] and extrapolation on [-1, 2].
    const double pairs[][2] = { { 1.0, 1.0 + 3.0e-15 }, { -5.0, 3.0 }, { 10.0, 2.0 }, { -10.0, -2.0 } };
    for (const auto& ab : pairs)
    {
        const double a = ab[0], b = ab[1];
        double prev = m::MonotonicLerp(a, b, -1.0);
        for (int i = -99; i <= 200; ++i)
        {
            const double t = static_cast<double>(i) / 100.0;
            const double cur = m::MonotonicLerp(a, b, t);
            if (b >= a)
                CHECK(cur >= prev);
            else
                CHECK(cur <= prev);
            prev = cur;
        }
    }

    // LowestBit across all 64 bit positions, combinations, and zero.
    for (int bit = 0; bit < 64; ++bit)
    {
        const std::uint64_t mask = 1ull << bit;
        CHECK(m::LowestBit(mask) == bit);
        if (bit < 63)
            CHECK(m::LowestBit(mask | (1ull << 63)) == bit);
    }
    CHECK(m::LowestBit(~0ull) == 0);
    CHECK(m::LowestBit(0ull) == 64);
}

void VectorPowAndDecibelHelpers()
{
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();

    // Exp2Fast scalar & Double2 accuracy vs std::exp2.
    double worstExp2Fast = 0.0;
    for (int i = -1000; i <= 1000; i += 3)
    {
        const double y0 = static_cast<double>(i) * 0.997 + 0.13;
        const double y1 = static_cast<double>(-i) * 0.991 - 0.27;
        const double r0 = m::Exp2Fast(y0);
        const double r1 = m::Exp2Fast(y1);
        const m::Double2 v = m::Exp2Fast(m::Double2::Of(y0, y1));
        const double ref0 = std::exp2(y0);
        const double ref1 = std::exp2(y1);
        worstExp2Fast = std::fmax(worstExp2Fast, std::fabs(r0 - ref0) / ref0);
        worstExp2Fast = std::fmax(worstExp2Fast, std::fabs(r1 - ref1) / ref1);
        CHECK(std::fabs(v[0] - r0) <= 2.0e-15 * ref0);
        CHECK(std::fabs(v[1] - r1) <= 2.0e-15 * ref1);
    }
    std::printf("Exp2Fast worst rel %.3g\n", worstExp2Fast);
    // Degree-6 minimax polynomial on [-0.5, 0.5] has measured worst rel error 2.46e-9.
    CHECK(worstExp2Fast < 3.0e-9);
    CHECK(std::fabs(m::Exp2Fast(1023.5) - std::exp2(1023.5)) / std::exp2(1023.5) < 3.0e-9);
    CHECK(m::Exp2Fast(-1025.0) == 0.0);
    CHECK(m::Exp2Fast(-inf) == 0.0);
    CHECK(std::isinf(m::Exp2Fast(1025.0)) && m::Exp2Fast(1025.0) > 0.0);
    CHECK(std::isnan(m::Exp2Fast(nan)));

    // PowFast scalar & Double2 accuracy vs std::pow on Keyra's domain (x > 1e-30, |p| < 4).
    double worstPowFast = 0.0;
    const double xs[] = { 1.0e-29, 1.0e-12, 1.0e-6, 0.001, 0.25, 0.7071, 1.0, 1.4142, 3.14159, 42.0, 1.0e6 };
    const double ps[] = { -3.5, -1.5, -0.25, 0.25, 0.5, 1.0, 1.5, 2.35, 3.0, 3.9 };
    for (double x0 : xs)
    {
        for (double p : ps)
        {
            const double x1 = x0 * 1.37;
            const double s0 = m::PowFast(x0, p);
            const double s1 = m::PowFast(x1, p);
            const m::Double2 v = m::PowFast(m::Double2::Of(x0, x1), p);
            const double ref0 = std::pow(x0, p);
            const double ref1 = std::pow(x1, p);
            worstPowFast = std::fmax(worstPowFast, std::fabs(s0 - ref0) / ref0);
            worstPowFast = std::fmax(worstPowFast, std::fabs(s1 - ref1) / ref1);
            CHECK(std::fabs(v[0] - s0) <= 5.0e-15 * ref0);
            CHECK(std::fabs(v[1] - s1) <= 5.0e-15 * ref1);
        }
    }
    CHECK(worstPowFast < 5.0e-9);

    // PowFast edge cases and mixed valid/invalid lanes.
    CHECK(m::PowFast(0.0, 2.5) == 0.0);
    CHECK(m::PowFast(-1.0, 2.5) == 0.0);
    CHECK(m::PowFast(1.0e-35, 2.5) == 0.0);
    CHECK(m::PowFast(0.0, 0.0) == 1.0);
    CHECK(std::isinf(m::PowFast(inf, 2.0)));
    CHECK(m::PowFast(inf, -2.0) == 0.0);
    const m::Double2 mixed = m::PowFast(m::Double2::Of(0.0, 4.0), 2.5);
    CHECK(mixed[0] == 0.0 && std::fabs(mixed[1] - 32.0) < 1.0e-7);
    const m::Double2 mixed2 = m::PowFast(m::Double2::Of(4.0, -2.0), m::Double2::Of(1.5, 2.5));
    CHECK(std::fabs(mixed2[0] - 8.0) < 1.0e-7 && mixed2[1] == 0.0);

    // Full-precision Pow(Double2, ...) parity with scalar m::Pow and std::pow.
    const double powPairs[][4] = {
        { 2.0, 3.0, 1.5, 0.5 },
        { 0.125, 100.0, -2.0, 1.25 },
        { 0.0, 5.0, 2.0, 0.0 },
        { 0.0, inf, -1.0, 0.0 },
        { nan, 4.0, 0.0, 2.0 },
    };
    for (const auto& c : powPairs)
    {
        const m::Double2 x = m::Double2::Of(c[0], c[1]);
        const m::Double2 y = m::Double2::Of(c[2], c[3]);
        const m::Double2 got = m::Pow(x, y);
        CHECK(SameBits(got[0], m::Pow(c[0], c[2])));
        CHECK(SameBits(got[1], m::Pow(c[1], c[3])));
        const m::Double2 gotS = m::Pow(x, c[2]);
        CHECK(SameBits(gotS[0], m::Pow(c[0], c[2])));
        CHECK(SameBits(gotS[1], m::Pow(c[1], c[2])));
    }

    // Log10(Double2) and power/amplitude dB helpers (scalar & Double2).
    const double dbs[] = { -96.0, -24.0, -6.0, -3.0, 0.0, 3.0, 6.0, 12.0, 40.0 };
    for (double db : dbs)
    {
        const double pwr = m::DecibelsToPower(db);
        const double refPwr = std::pow(10.0, db * 0.1);
        CHECK(std::fabs(pwr - refPwr) / refPwr < 1.0e-14);
        CHECK(std::fabs(m::PowerToDecibels(pwr) - db) < 1.0e-12);
        CHECK(std::fabs(m::PowerToDecibelsFast(pwr) - db) < 2.0e-6);

        const double amp = m::DecibelsToGain(db);
        CHECK(std::fabs(m::GainToDecibelsFast(amp) - db) < 4.0e-6);

        const m::Double2 dbPair = m::Double2::Of(db, -db);
        const m::Double2 pwrPair = m::DecibelsToPower(dbPair);
        CHECK(SameBits(pwrPair[0], m::DecibelsToPower(db)));
        CHECK(SameBits(pwrPair[1], m::DecibelsToPower(-db)));

        const m::Double2 p2db = m::PowerToDecibels(pwrPair);
        CHECK(SameBits(p2db[0], m::PowerToDecibels(pwrPair[0])));
        CHECK(SameBits(p2db[1], m::PowerToDecibels(pwrPair[1])));

        const m::Double2 p2dbf = m::PowerToDecibelsFast(pwrPair);
        CHECK(SameBits(p2dbf[0], m::PowerToDecibelsFast(pwrPair[0])));
        CHECK(SameBits(p2dbf[1], m::PowerToDecibelsFast(pwrPair[1])));

        const m::Double2 g2dbf = m::GainToDecibelsFast(m::Double2::Of(amp, 1.0 / amp));
        CHECK(SameBits(g2dbf[0], m::GainToDecibelsFast(amp)));
        CHECK(SameBits(g2dbf[1], m::GainToDecibelsFast(1.0 / amp)));

        const m::Double2 l10 = m::Log10(pwrPair);
        CHECK(std::fabs(l10[0] - std::log10(pwrPair[0])) <= 1.0e-14 * (1.0 + std::fabs(db)));
        CHECK(std::fabs(l10[1] - std::log10(pwrPair[1])) <= 1.0e-14 * (1.0 + std::fabs(db)));
    }
    const m::Double2 l10Edge = m::Log10(m::Double2::Of(0.0, -1.0));
    CHECK(std::isinf(l10Edge[0]) && l10Edge[0] < 0.0 && std::isnan(l10Edge[1]));
}

constexpr std::uint32_t Step2a03Long(std::uint32_t s) noexcept
{
    const std::uint32_t fb = (s ^ (s >> 1)) & 1u;
    return (s >> 1) | (fb << 14);
}

constexpr std::uint32_t Step2a03Short(std::uint32_t s) noexcept
{
    const std::uint32_t fb = (s ^ (s >> 6)) & 1u;
    return (s >> 1) | (fb << 14);
}

// Affine (XNOR) 16-bit LFSR: step(0) != 0, exercising homogeneous bit-31 constant handling.
constexpr std::uint32_t StepAffineXnor16(std::uint32_t s) noexcept
{
    const std::uint32_t fb = (~(s ^ (s >> 2) ^ (s >> 3) ^ (s >> 5))) & 1u;
    return ((s >> 1) | (fb << 15)) & 0xffffu;
}

// Maximal-length 31-bit LFSR: x^31 + x^28 + 1 (period 2^31 - 1).
constexpr std::uint32_t StepMaximal31(std::uint32_t s) noexcept
{
    const std::uint32_t fb = (s ^ (s >> 3)) & 1u;
    return (s >> 1) | (fb << 30);
}

void LfsrJumpChecks()
{
    static_assert(alignof(m::LfsrJump) <= 8, "LfsrJump alignment > 8");

    // Compile-time construction proves constexpr / zero load-time globals.
    static constexpr m::LfsrJump kJumpLong(Step2a03Long);
    static constexpr m::LfsrJump kJumpShort(Step2a03Short);
    static constexpr m::LfsrJump kJumpXnor(StepAffineXnor16);
    static constexpr m::LfsrJump kJump31(StepMaximal31);
    static constexpr m::LfsrJumpT<8> kJump31Small(StepMaximal31);

    // 1. 15-bit NES 2A03 long mode (period 32767 = 2^15 - 1).
    {
        std::uint32_t s = 1u;
        for (std::uint64_t k = 0; k <= 4096; ++k)
        {
            CHECK(kJumpLong.Advance(1u, k) == s);
            s = Step2a03Long(s);
        }
        // Full maximal period returns to starting state; 2^31 - 1 jumps stay exact.
        CHECK(kJumpLong.Advance(1u, 32767ull) == 1u);
        CHECK(kJumpLong.Advance(0x5a3du, 32767ull * 1000000ull) == 0x5a3du);
        CHECK(kJumpLong.StepOnce(0x1234u) == Step2a03Long(0x1234u));
    }

    // 2. 15-bit NES 2A03 short mode (93-step cycle containing seed 1).
    {
        std::uint32_t s = 1u;
        for (std::uint64_t k = 0; k <= 500; ++k)
        {
            CHECK(kJumpShort.Advance(1u, k) == s);
            s = Step2a03Short(s);
        }
        CHECK(kJumpShort.Advance(1u, 93ull) == 1u);
        CHECK(kJumpShort.Advance(1u, 93ull * 999999999ull + 17ull) == kJumpShort.Advance(1u, 17ull));
    }

    // 3. Affine XNOR 16-bit register (nonzero step(0) exercises bit 31).
    {
        CHECK(StepAffineXnor16(0u) != 0u);
        std::uint32_t s = 0u;
        for (std::uint64_t k = 0; k <= 4096; ++k)
        {
            CHECK(kJumpXnor.Advance(0u, k) == s);
            s = StepAffineXnor16(s);
        }
        // Full maximal XNOR period 2^16 - 1 = 65535 (all-ones is fixed point).
        CHECK(kJumpXnor.Advance(0u, 65535ull) == 0u);
        CHECK(kJumpXnor.Advance(0xffffu, 1234567ull) == 0xffffu);
    }

    // 4. 31-bit maximal LFSR (period 2^31 - 1) + dynamic squaring past 2^kPowers.
    {
        constexpr std::uint32_t kSeed = 0x54321abcu;
        std::uint32_t s = kSeed;
        for (std::uint64_t k = 0; k <= 2048; ++k)
        {
            CHECK(kJump31.Advance(kSeed, k) == s);
            CHECK(kJump31Small.Advance(kSeed, k) == s);
            s = StepMaximal31(s);
        }
        constexpr std::uint64_t kPeriod31 = (1ull << 31) - 1ull;
        CHECK(kJump31.Advance(kSeed, kPeriod31) == kSeed);
        CHECK(kJump31Small.Advance(kSeed, kPeriod31) == kSeed);
        // Huge 64-bit jump well past 2^40 (2^50 * kPeriod31 wraps to exact seed).
        CHECK(kJump31.Advance(kSeed, kPeriod31 * 1000000000ull + 1234ull) == kJump31.Advance(kSeed, 1234ull));
        CHECK(kJump31Small.Advance(kSeed, kPeriod31 * 1000000000ull + 1234ull) == kJump31.Advance(kSeed, 1234ull));
    }
}

void PowAndBuiltinsAdversarial()
{
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const float fNan = std::numeric_limits<float>::quiet_NaN();
    const float fInf = std::numeric_limits<float>::infinity();

    // IEEE-754 Pow edge cases: Pow(0, NaN) -> NaN, Pow(1, +-Inf/NaN) -> 1.0, Pow(NaN, 0) -> 1.0.
    CHECK(std::isnan(m::Pow(0.0, nan)));
    CHECK(std::isnan(m::Pow(0.0, -nan)));
    CHECK(m::Pow(0.0, 2.0) == 0.0);
    CHECK(m::Pow(0.0, -2.0) == inf);
    CHECK(m::Pow(0.0, inf) == 0.0);
    CHECK(m::Pow(0.0, -inf) == inf);
    CHECK(m::Pow(0.0, 0.0) == 1.0);
    CHECK(m::Pow(1.0, inf) == 1.0);
    CHECK(m::Pow(1.0, -inf) == 1.0);
    CHECK(m::Pow(1.0, nan) == 1.0);
    CHECK(m::Pow(nan, 0.0) == 1.0);
    CHECK(m::Pow(inf, 0.0) == 1.0);
    CHECK(m::Pow(2.0, inf) == inf);
    CHECK(m::Pow(2.0, -inf) == 0.0);
    CHECK(m::Pow(0.5, inf) == 0.0);
    CHECK(m::Pow(0.5, -inf) == inf);
    CHECK(std::isnan(m::Pow(2.0, nan)));
    CHECK(std::isnan(m::Pow(nan, 2.0)));

    // Double2::Pow edge cases must match scalar Pow lane-for-lane.
    {
        const m::Double2 r0 = m::Pow(m::Double2::Of(1.0, 0.0), m::Double2::Of(inf, nan));
        CHECK(r0[0] == 1.0 && std::isnan(r0[1]));
        const m::Double2 r1 = m::Pow(m::Double2::Of(1.0, 1.0), m::Double2::Of(-inf, nan));
        CHECK(r1[0] == 1.0 && r1[1] == 1.0);
        const m::Double2 r2 = m::Pow(m::Double2::Of(2.0, 0.5), m::Double2::Of(inf, inf));
        CHECK(r2[0] == inf && r2[1] == 0.0);
        const m::Double2 r3 = m::Pow(m::Double2::Of(0.0, 1.0), m::Double2::Of(-nan, -inf));
        CHECK(std::isnan(r3[0]) && r3[1] == 1.0);
        const m::Double2 r4 = m::Pow(m::Double2::Of(1.0, 2.5), m::Double2::Of(3.0, -1.5));
        CHECK(r4[0] == 1.0 && std::fabs(r4[1] - m::Pow(2.5, -1.5)) < 1.0e-14);
    }

    // FlushTiny & NarrowAbove NaN / Inf / negative threshold parity, including
    // bit-for-bit verification of the always-compiled portable MSVC fallbacks.
    CHECK(m::BitsOf(m::FlushTiny(nan, 1.0e-18)) == 0ull);
    CHECK(m::FlushTiny(inf, 1.0e-18) == inf && m::FlushTiny(-inf, 1.0e-18) == -inf);
    CHECK(m::NarrowAbove(nan, 1.0e-20f) == 0.0f);
    CHECK(m::NarrowAbove(1.0, fNan) == 0.0f);
    CHECK(m::NarrowAbove(inf, 1.0e-20f) == fInf);
    CHECK(m::NarrowAbove(-inf, 1.0e-20f) == -fInf);
    CHECK(m::NarrowAbove(inf, fInf) == 0.0f);
    CHECK(m::NarrowAbove(0.25, -1.0f) == 0.25f);

    {
        const double dDenorm = std::numeric_limits<double>::denorm_min();
        const double dMin = std::numeric_limits<double>::min();
        const float fDenorm = std::numeric_limits<float>::denorm_min();
        const double vals[] = { 0.0, -0.0, 1.0, -1.0, 1.0e-100, -1.0e-100, 1.0e-20, -1.0e-20,
                                1.0e-40, -1.0e-40, dDenorm, -dDenorm, dMin, -dMin, inf, -inf, nan, -nan };
        const double dThresh[] = { 1.0e-100, 1.0e-20, 0.0, -0.0, -1.0, dDenorm, inf, nan };
        for (double x : vals)
            for (double t : dThresh)
                CHECK(m::BitsOf(m::detail::FlushTinyPortable(x, t)) == m::BitsOf(m::FlushTiny(x, t)));

        const float fThresh[] = { 1.0e-20f, 1.0e-10f, 0.0f, -0.0f, -1.0f, fDenorm, fInf, fNan };
        for (double x : vals)
            for (float t : fThresh)
                CHECK(m::BitsOf(m::detail::NarrowAbovePortable(x, t)) == m::BitsOf(m::NarrowAbove(x, t)));
    }
}

void SimdTranscendentals()
{
    const auto DoubleUlps = [](double got, double want) -> double {
        if (got == want)
            return 0.0;
        if (std::isnan(got) || std::isnan(want) || std::isinf(got) || std::isinf(want))
            return 1.0e9;
        const double unit = std::fabs(std::nextafter(want, std::numeric_limits<double>::infinity()) - want);
        return unit > 0.0 ? std::fabs(got - want) / unit : std::fabs(got - want);
    };
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const float fNan = std::numeric_limits<float>::quiet_NaN();
    const float fInf = std::numeric_limits<float>::infinity();
    const float fDenorm = std::numeric_limits<float>::denorm_min();
    const double dDenorm = std::numeric_limits<double>::denorm_min();

    // 1. Scalar Cosh(double) accuracy & edges vs std::cosh
    {
        double worstCoshUlp = 0.0;
        const double pts[] = {
            -710.4, -709.5, -700.0, -50.0, -22.0, -21.999, -5.0, -1.0, -1.0e-3, -5.0e-5, -1.0e-12,
            0.0, 1.0e-12, 5.0e-5, 1.0e-3, 0.5, 1.0, 5.0, 21.999, 22.0, 50.0, 700.0, 709.5, 710.4
        };
        for (double x : pts)
            worstCoshUlp = std::max(worstCoshUlp, DoubleUlps(m::Cosh(x), std::cosh(x)));
        for (int i = -4000; i <= 4000; ++i)
        {
            const double x = static_cast<double>(i) * 0.01;
            worstCoshUlp = std::max(worstCoshUlp, DoubleUlps(m::Cosh(x), std::cosh(x)));
        }
        std::printf("double Cosh worst %.3f ulp (bound 3.0)\n", worstCoshUlp);
        CHECK(worstCoshUlp <= 3.0);
        CHECK(m::Cosh(0.0) == 1.0 && m::Cosh(-0.0) == 1.0);
        CHECK(std::isinf(m::Cosh(inf)) && m::Cosh(inf) > 0.0);
        CHECK(std::isinf(m::Cosh(-inf)) && m::Cosh(-inf) > 0.0);
        CHECK(std::isinf(m::Cosh(800.0)) && std::isinf(m::Cosh(-800.0)));
        CHECK(std::isnan(m::Cosh(nan)));
    }

    // 2. Double2 full transcendental parity & independent <cmath> error bounds
    {
        double worstExpm1 = 0.0, worstLog1p = 0.0, worstSinh = 0.0, worstCosh = 0.0;
        double worstSin = 0.0, worstCos = 0.0, worstSinT = 0.0, worstCosT = 0.0;
        double worstTan = 0.0, worstAtan2 = 0.0;
        double worstSinAbs = 0.0, worstCosAbs = 0.0;

        for (int i = 0; i < 2000; ++i)
        {
            const double t = -1.0 + 2.0 * static_cast<double>(i) / 1999.0;
            const m::Double2 xSmall = m::Double2::Of(t * 0.009, -t * 0.0045);
            const m::Double2 xMid = m::Double2::Of(t * 0.65, -t * 0.35);
            const m::Double2 xWide = m::Double2::Of(t * 25.0, -t * 12.5);
            const m::Double2 xTrig = m::Double2::Of(t * 100.0, -t * 50.0 + 0.1234567);

            for (const m::Double2& x : {xSmall, xMid, xWide})
            {
                const m::Double2 em1 = m::Expm1(x);
                const m::Double2 sh = m::Sinh(x);
                const m::Double2 ch = m::Cosh(x);
                for (int k = 0; k < 2; ++k)
                {
                    worstExpm1 = std::max(worstExpm1, DoubleUlps(em1[k], std::expm1(x[k])));
                    worstSinh = std::max(worstSinh, DoubleUlps(sh[k], std::sinh(x[k])));
                    worstCosh = std::max(worstCosh, DoubleUlps(ch[k], std::cosh(x[k])));
                    CHECK(DoubleUlps(em1[k], m::Expm1(x[k])) <= 1.0);
                    CHECK(DoubleUlps(sh[k], m::Sinh(x[k])) <= 1.0);
                    CHECK(DoubleUlps(ch[k], m::Cosh(x[k])) <= 1.0);
                }
            }

            const m::Double2 uLog = m::Double2::Of(t * 0.24, t * 0.95);
            const m::Double2 lp = m::Log1p(uLog);
            for (int k = 0; k < 2; ++k)
            {
                worstLog1p = std::max(worstLog1p, DoubleUlps(lp[k], std::log1p(uLog[k])));
                CHECK(DoubleUlps(lp[k], m::Log1p(uLog[k])) <= 1.0);
            }

            m::Double2 sv = m::Double2::Splat(0.0), cv = m::Double2::Splat(0.0);
            m::SinCos(xTrig, sv, cv);
            const m::Double2 sv1 = m::Sin(xTrig);
            const m::Double2 cv1 = m::Cos(xTrig);
            CHECK(SameBits(sv[0], sv1[0]) && SameBits(sv[1], sv1[1]));
            CHECK(SameBits(cv[0], cv1[0]) && SameBits(cv[1], cv1[1]));
            for (int k = 0; k < 2; ++k)
            {
                const double rs = std::sin(xTrig[k]), rc = std::cos(xTrig[k]);
                if (std::fabs(rs) >= 1.0e-12)
                    worstSin = std::max(worstSin, DoubleUlps(sv[k], rs));
                else
                    worstSinAbs = std::max(worstSinAbs, std::fabs(sv[k] - rs));
                if (std::fabs(rc) >= 1.0e-12)
                    worstCos = std::max(worstCos, DoubleUlps(cv[k], rc));
                else
                    worstCosAbs = std::max(worstCosAbs, std::fabs(cv[k] - rc));
                CHECK(DoubleUlps(sv[k], m::Sin(xTrig[k])) <= 1.0);
                CHECK(DoubleUlps(cv[k], m::Cos(xTrig[k])) <= 1.0);
            }

            const m::Double2 turns = m::Double2::Of(t * 17.3, -t * 4.125 + 0.1);
            m::Double2 st = m::Double2::Splat(0.0), ct = m::Double2::Splat(0.0);
            m::SinCosTurns(turns, st, ct);
            const m::Double2 st1 = m::SinTurns(turns);
            const m::Double2 ct1 = m::CosTurns(turns);
            CHECK(SameBits(st[0], st1[0]) && SameBits(st[1], st1[1]));
            CHECK(SameBits(ct[0], ct1[0]) && SameBits(ct[1], ct1[1]));
            for (int k = 0; k < 2; ++k)
            {
                const double refS = m::SinTurns(turns[k]);
                const double refC = m::CosTurns(turns[k]);
                CHECK(DoubleUlps(st[k], refS) <= 1.0);
                CHECK(DoubleUlps(ct[k], refC) <= 1.0);
                if (std::fabs(std::sin(m::kTwoPi * turns[k])) >= 1.0e-6)
                    worstSinT = std::max(worstSinT, DoubleUlps(st[k], std::sin(m::kTwoPi * turns[k])));
                if (std::fabs(std::cos(m::kTwoPi * turns[k])) >= 1.0e-6)
                    worstCosT = std::max(worstCosT, DoubleUlps(ct[k], std::cos(m::kTwoPi * turns[k])));
            }

            const m::Double2 tanIn = m::Double2::Of(t * 0.75, t * 12.0 + 0.2);
            const m::Double2 tv = m::Tan(tanIn);
            for (int k = 0; k < 2; ++k)
            {
                const double refT = std::tan(tanIn[k]);
                if (std::fabs(refT) < 1.0e6)
                    worstTan = std::max(worstTan, DoubleUlps(tv[k], refT));
                CHECK(DoubleUlps(tv[k], m::Tan(tanIn[k])) <= 2.0);
            }

            const m::Double2 ay = m::Double2::Of(std::sin(t * 3.1), std::cos(t * 5.7));
            const m::Double2 ax = m::Double2::Of(std::cos(t * 3.1), -std::sin(t * 5.7));
            const m::Double2 a2 = m::Atan2(ay, ax);
            for (int k = 0; k < 2; ++k)
            {
                worstAtan2 = std::max(worstAtan2, DoubleUlps(a2[k], std::atan2(ay[k], ax[k])));
                CHECK(DoubleUlps(a2[k], m::Atan2(ay[k], ax[k])) <= 1.0);
            }
        }
        std::printf("Double2 ulps: Expm1 %.2f, Log1p %.2f, Sinh %.2f, Cosh %.2f, Sin %.2f, Cos %.2f, Tan %.2f, Atan2 %.2f\n",
                    worstExpm1, worstLog1p, worstSinh, worstCosh, worstSin, worstCos, worstTan, worstAtan2);
        CHECK(worstExpm1 <= 2.5 && worstLog1p <= 3.0 && worstSinh <= 3.0 && worstCosh <= 3.0);
        CHECK(worstSin <= 2.0 && worstCos <= 2.0 && worstSinAbs < 1.0e-15 && worstCosAbs < 1.0e-15);
        CHECK(worstTan <= 4.0 && worstAtan2 <= 3.5);

        // Exact quarter-turns for Double2 SinCosTurns
        {
            m::Double2 s = m::Double2::Splat(0.0), c = m::Double2::Splat(0.0);
            m::SinCosTurns(m::Double2::Of(0.0, 0.25), s, c);
            CHECK(s[0] == 0.0 && c[0] == 1.0 && s[1] == 1.0 && c[1] == 0.0);
            m::SinCosTurns(m::Double2::Of(0.5, 0.75), s, c);
            CHECK(s[0] == 0.0 && c[0] == -1.0 && s[1] == -1.0 && c[1] == 0.0);
            m::SinCosTurns(m::Double2::Of(-0.25, 1000.25), s, c);
            CHECK(s[0] == -1.0 && c[0] == 0.0 && s[1] == 1.0 && c[1] == 0.0);
        }

        // Edge-case matrix (NaN, +-Inf, +-0, subnormal, large) for Double2
        const double edges[] = {
            -1.0e20, -710.0, -45.0, -1.0, -0.5, -1.0e-5, -dDenorm, -0.0, 0.0, dDenorm,
            1.0e-5, 0.5, 1.0, 45.0, 710.0, 1.0e20, inf, -inf, nan
        };
        for (double a : edges)
        {
            for (double b : edges)
            {
                const m::Double2 v = m::Double2::Of(a, b);
                const auto checkCloseOrSame = [&](double got, double want) {
                    if (std::isnan(want))
                        CHECK(std::isnan(got));
                    else if (std::isinf(want) || want == 0.0)
                        CHECK(SameBits(got, want));
                    else
                        CHECK(DoubleUlps(got, want) <= 2.0);
                };
                const m::Double2 em1 = m::Expm1(v);
                const m::Double2 lp = m::Log1p(v);
                const m::Double2 sh = m::Sinh(v);
                const m::Double2 ch = m::Cosh(v);
                const m::Double2 tn = m::Tan(v);
                const m::Double2 th = m::Tanh(v);
                const m::Double2 thf = m::TanhFast(v);
                m::Double2 s = m::Double2::Splat(0.0), c = m::Double2::Splat(0.0);
                m::SinCos(v, s, c);
                m::Double2 st = m::Double2::Splat(0.0), ct = m::Double2::Splat(0.0);
                m::SinCosTurns(v, st, ct);
                const m::Double2 a2 = m::Atan2(v, m::Double2::Of(b, a));
                for (int k = 0; k < 2; ++k)
                {
                    const double xk = v[k];
                    const double yk = k == 0 ? b : a;
                    checkCloseOrSame(em1[k], m::Expm1(xk));
                    checkCloseOrSame(lp[k], m::Log1p(xk));
                    checkCloseOrSame(sh[k], m::Sinh(xk));
                    checkCloseOrSame(ch[k], m::Cosh(xk));
                    checkCloseOrSame(tn[k], m::Tan(xk));
                    checkCloseOrSame(th[k], m::Tanh(xk));
                    checkCloseOrSame(thf[k], m::TanhFast(xk));
                    double rs = 0.0, rc = 0.0, rst = 0.0, rct = 0.0;
                    m::SinCos(xk, rs, rc);
                    m::SinCosTurns(xk, rst, rct);
                    checkCloseOrSame(s[k], rs);
                    checkCloseOrSame(c[k], rc);
                    checkCloseOrSame(st[k], rst);
                    checkCloseOrSame(ct[k], rct);
                    checkCloseOrSame(a2[k], m::Atan2(xk, yk));
                }
            }
        }
    }

    // 3. Float4 full transcendental accuracy vs <cmath> & IEEE edge cases
    {
        double worstExp2 = 0.0, worstExp = 0.0, worstLog = 0.0, worstLog2 = 0.0;
        double worstPowRel = 0.0, worstTanh = 0.0, worstTanhFastAbs = 0.0;
        double worstSinUlp = 0.0, worstCosUlp = 0.0, worstSinAbs = 0.0, worstCosAbs = 0.0;
        double worstSinTUlp = 0.0, worstCosTUlp = 0.0, worstSinTAbs = 0.0, worstCosTAbs = 0.0;
        double worstTanRel = 0.0, worstAtan = 0.0, worstAtan2 = 0.0;
        double worstDb2G = 0.0, worstG2Db = 0.0;

        for (int i = 0; i < 1024; ++i)
        {
            const float u0 = -1.0f + 2.0f * static_cast<float>(4 * i + 0) / 4095.0f;
            const float u1 = -1.0f + 2.0f * static_cast<float>(4 * i + 1) / 4095.0f;
            const float u2 = -1.0f + 2.0f * static_cast<float>(4 * i + 2) / 4095.0f;
            const float u3 = -1.0f + 2.0f * static_cast<float>(4 * i + 3) / 4095.0f;

            // Exp2 & Exp
            const m::Float4 ex2In = m::Float4::Of(u0 * 120.0f, u1 * 120.0f, u2 * 120.0f, u3 * 120.0f);
            const m::Float4 ex2Out = m::Exp2(ex2In);
            const m::Float4 exIn = m::Float4::Of(u0 * 80.0f, u1 * 80.0f, u2 * 80.0f, u3 * 80.0f);
            const m::Float4 exOut = m::Exp(exIn);
            for (int k = 0; k < 4; ++k)
            {
                worstExp2 = std::max(worstExp2, FloatUlps(ex2Out[k], std::exp2(static_cast<double>(ex2In[k]))));
                worstExp = std::max(worstExp, FloatUlps(exOut[k], std::exp(static_cast<double>(exIn[k]))));
            }

            // Log & Log2
            const m::Float4 lgIn = m::Float4::Of(std::exp2(u0 * 40.0f), std::exp2(u1 * 40.0f),
                                                 std::exp2(u2 * 40.0f), std::exp2(u3 * 40.0f));
            const m::Float4 lgOut = m::Log(lgIn);
            const m::Float4 lg2Out = m::Log2(lgIn);
            for (int k = 0; k < 4; ++k)
            {
                worstLog = std::max(worstLog, FloatUlps(lgOut[k], std::log(static_cast<double>(lgIn[k]))));
                worstLog2 = std::max(worstLog2, FloatUlps(lg2Out[k], std::log2(static_cast<double>(lgIn[k]))));
            }

            // Pow (vector & scalar exponent)
            const m::Float4 px = m::Float4::Of(0.01f + (u0 + 1.0f) * 5.0f, 0.01f + (u1 + 1.0f) * 5.0f,
                                               0.01f + (u2 + 1.0f) * 5.0f, 0.01f + (u3 + 1.0f) * 5.0f);
            const m::Float4 py = m::Float4::Of(u0 * 2.5f, u1 * 2.5f, u2 * 2.5f, u3 * 2.5f);
            const m::Float4 pv = m::Pow(px, py);
            const m::Float4 ps = m::Pow(px, 1.35f);
            for (int k = 0; k < 4; ++k)
            {
                const double refV = std::pow(static_cast<double>(px[k]), static_cast<double>(py[k]));
                const double refS = std::pow(static_cast<double>(px[k]), 1.35);
                worstPowRel = std::max(worstPowRel, std::fabs(static_cast<double>(pv[k]) - refV) / refV);
                worstPowRel = std::max(worstPowRel, std::fabs(static_cast<double>(ps[k]) - refS) / refS);
            }

            // Tanh & TanhFast (both small and wide regimes)
            const m::Float4 thIn = m::Float4::Of(u0 * 10.0f, u1 * 0.6f, u2 * 4.5f, u3 * 18.0f);
            const m::Float4 thOut = m::Tanh(thIn);
            const m::Float4 thfOut = m::TanhFast(thIn);
            for (int k = 0; k < 4; ++k)
            {
                const double ref = std::tanh(static_cast<double>(thIn[k]));
                worstTanh = std::max(worstTanh, FloatUlps(thOut[k], ref));
                worstTanhFastAbs = std::max(worstTanhFastAbs, std::fabs(static_cast<double>(thfOut[k]) - ref));
            }

            // Sin, Cos, SinCos
            const m::Float4 scIn = m::Float4::Of(u0 * 500.0f, u1 * 500.0f, u2 * 500.0f, u3 * 500.0f);
            m::Float4 s4 = m::Float4::Splat(0.0f), c4 = m::Float4::Splat(0.0f);
            m::SinCos(scIn, s4, c4);
            const m::Float4 sOnly = m::Sin(scIn);
            const m::Float4 cOnly = m::Cos(scIn);
            for (int k = 0; k < 4; ++k)
            {
                CHECK(SameBits(s4[k], sOnly[k]) && SameBits(c4[k], cOnly[k]));
                const double rs = std::sin(static_cast<double>(scIn[k]));
                const double rc = std::cos(static_cast<double>(scIn[k]));
                if (std::fabs(rs) >= 1.0 / 1024.0)
                    worstSinUlp = std::max(worstSinUlp, FloatUlps(s4[k], rs));
                worstSinAbs = std::max(worstSinAbs, std::fabs(static_cast<double>(s4[k]) - rs));
                if (std::fabs(rc) >= 1.0 / 1024.0)
                    worstCosUlp = std::max(worstCosUlp, FloatUlps(c4[k], rc));
                worstCosAbs = std::max(worstCosAbs, std::fabs(static_cast<double>(c4[k]) - rc));
            }

            // SinTurns, CosTurns, SinCosTurns
            const m::Float4 tIn = m::Float4::Of(u0 * 250.0f, u1 * 250.0f, u2 * 250.0f, u3 * 250.0f);
            m::Float4 st4 = m::Float4::Splat(0.0f), ct4 = m::Float4::Splat(0.0f);
            m::SinCosTurns(tIn, st4, ct4);
            const m::Float4 stOnly = m::SinTurns(tIn);
            const m::Float4 ctOnly = m::CosTurns(tIn);
            for (int k = 0; k < 4; ++k)
            {
                CHECK(SameBits(st4[k], stOnly[k]) && SameBits(ct4[k], ctOnly[k]));
                const double rs = std::sin(m::kTwoPi * static_cast<double>(tIn[k]));
                const double rc = std::cos(m::kTwoPi * static_cast<double>(tIn[k]));
                if (std::fabs(rs) >= 1.0 / 1024.0)
                    worstSinTUlp = std::max(worstSinTUlp, FloatUlps(st4[k], rs));
                worstSinTAbs = std::max(worstSinTAbs, std::fabs(static_cast<double>(st4[k]) - rs));
                if (std::fabs(rc) >= 1.0 / 1024.0)
                    worstCosTUlp = std::max(worstCosTUlp, FloatUlps(ct4[k], rc));
                worstCosTAbs = std::max(worstCosTAbs, std::fabs(static_cast<double>(ct4[k]) - rc));
            }

            // Tan (both prewarp |x| < pi/4 and wider)
            const m::Float4 tanPre = m::Float4::Of(u0 * 0.78f, u1 * 0.78f, u2 * 0.78f, u3 * 0.78f);
            const m::Float4 tanWide = m::Float4::Of(u0 * 20.0f + 0.05f, u1 * 20.0f - 0.05f,
                                                    u2 * 20.0f + 0.1f, u3 * 20.0f - 0.1f);
            const m::Float4 tpOut = m::Tan(tanPre);
            const m::Float4 twOut = m::Tan(tanWide);
            for (int k = 0; k < 4; ++k)
            {
                const double rp = std::tan(static_cast<double>(tanPre[k]));
                if (std::fabs(rp) > 1.0e-5)
                    worstTanRel = std::max(worstTanRel, std::fabs(static_cast<double>(tpOut[k]) - rp) / std::fabs(rp));
                const double rw = std::tan(static_cast<double>(tanWide[k]));
                if (std::fabs(rw) > 1.0e-3 && std::fabs(rw) < 100.0)
                    worstTanRel = std::max(worstTanRel, std::fabs(static_cast<double>(twOut[k]) - rw) / std::fabs(rw));
            }

            // Atan & Atan2
            const m::Float4 atIn = m::Float4::Of(u0 * 10.0f, u1 * 0.5f, u2 * 2.0f, u3 * 50.0f);
            const m::Float4 atOut = m::Atan(atIn);
            for (int k = 0; k < 4; ++k)
                worstAtan = std::max(worstAtan, FloatUlps(atOut[k], std::atan(static_cast<double>(atIn[k]))));

            const m::Float4 ay4 = m::Float4::Of(std::sin(u0 * 3.1f), std::cos(u1 * 3.1f), -u2, u3 * 0.1f);
            const m::Float4 ax4 = m::Float4::Of(std::cos(u0 * 3.1f), -std::sin(u1 * 3.1f), u2 * 0.3f, -u3);
            const m::Float4 a2Out = m::Atan2(ay4, ax4);
            for (int k = 0; k < 4; ++k)
                worstAtan2 = std::max(worstAtan2, FloatUlps(a2Out[k], std::atan2(static_cast<double>(ay4[k]), static_cast<double>(ax4[k]))));

            // DecibelsToGain & GainToDecibels
            const m::Float4 dbIn = m::Float4::Of(u0 * 60.0f, u1 * 60.0f, u2 * 60.0f, u3 * 60.0f);
            const m::Float4 gOut = m::DecibelsToGain(dbIn);
            const m::Float4 dbBack = m::GainToDecibels(gOut);
            for (int k = 0; k < 4; ++k)
            {
                const double refG = std::pow(10.0, static_cast<double>(dbIn[k]) / 20.0);
                worstDb2G = std::max(worstDb2G, std::fabs(static_cast<double>(gOut[k]) - refG) / refG);
                worstG2Db = std::max(worstG2Db, std::fabs(static_cast<double>(dbBack[k]) - static_cast<double>(dbIn[k])));
            }
        }

        std::printf("Float4 ulps: Exp2 %.2f, Exp %.2f, Log %.2f, Log2 %.2f, Tanh %.2f, Sin %.2f, Cos %.2f, Atan %.2f, Atan2 %.2f; PowRel %.2g, TanRel %.2g\n",
                    worstExp2, worstExp, worstLog, worstLog2, worstTanh, worstSinUlp, worstCosUlp, worstAtan, worstAtan2, worstPowRel, worstTanRel);
        CHECK(worstExp2 <= 2.0 && worstExp <= 2.0 && worstLog <= 3.5 && worstLog2 <= 4.5);
        CHECK(worstPowRel < 5.0e-6 && worstTanh <= 3.5 && worstTanhFastAbs < 6.0e-7);
        CHECK(worstSinUlp <= 2.5 && worstCosUlp <= 2.5 && worstSinAbs < 1.5e-7 && worstCosAbs < 1.5e-7);
        CHECK(worstSinTUlp <= 3.0 && worstCosTUlp <= 3.0 && worstSinTAbs < 2.0e-7 && worstCosTAbs < 2.0e-7);
        CHECK(worstTanRel < 2.0e-5 && worstAtan <= 3.5 && worstAtan2 <= 4.0);
        CHECK(worstDb2G < 2.0e-6 && worstG2Db < 2.0e-4);

        // Exact quarter-turns for Float4 SinCosTurns
        {
            m::Float4 s = m::Float4::Splat(0.0f), c = m::Float4::Splat(0.0f);
            m::SinCosTurns(m::Float4::Of(0.0f, 0.25f, 0.5f, 0.75f), s, c);
            CHECK(s[0] == 0.0f && c[0] == 1.0f);
            CHECK(s[1] == 1.0f && c[1] == 0.0f);
            CHECK(s[2] == 0.0f && c[2] == -1.0f);
            CHECK(s[3] == -1.0f && c[3] == 0.0f);
        }

        // Float4 IEEE edge cases: +-0, subnormals, NaN, +-Inf, large inputs, Pow contracts
        {
            const m::Float4 pEdgeX = m::Float4::Of(0.0f, 1.0f, 1.0f, fNan);
            const m::Float4 pEdgeY = m::Float4::Of(fNan, fInf, -fInf, 0.0f);
            const m::Float4 pRes = m::Pow(pEdgeX, pEdgeY);
            CHECK(std::isnan(pRes[0]) && pRes[1] == 1.0f && pRes[2] == 1.0f && pRes[3] == 1.0f);

            const m::Float4 pEdge2 = m::Pow(m::Float4::Of(0.0f, 0.0f, 0.0f, -2.0f),
                                            m::Float4::Of(0.0f, 2.0f, -2.0f, 1.5f));
            CHECK(pEdge2[0] == 1.0f && pEdge2[1] == 0.0f && pEdge2[2] == fInf && std::isnan(pEdge2[3]));

            const m::Float4 pEdge3 = m::Pow(m::Float4::Of(1.0f, 2.0f, 0.5f, fInf),
                                            m::Float4::Of(fNan, fInf, fInf, 0.0f));
            CHECK(pEdge3[0] == 1.0f && pEdge3[1] == fInf && pEdge3[2] == 0.0f && pEdge3[3] == 1.0f);

            // Exp2 / Exp / Log / Log2 edges & subnormals
            const m::Float4 exEdge = m::Exp2(m::Float4::Of(-200.0f, 200.0f, -fInf, fNan));
            CHECK(exEdge[0] == 0.0f && exEdge[1] == fInf && exEdge[2] == 0.0f && std::isnan(exEdge[3]));
            const m::Float4 eEdge = m::Exp(m::Float4::Of(-150.0f, 100.0f, fInf, fNan));
            CHECK(eEdge[0] == 0.0f && eEdge[1] == fInf && eEdge[2] == fInf && std::isnan(eEdge[3]));

            const m::Float4 lgEdge = m::Log(m::Float4::Of(0.0f, -1.0f, fInf, fNan));
            CHECK(lgEdge[0] == -fInf && std::isnan(lgEdge[1]) && lgEdge[2] == fInf && std::isnan(lgEdge[3]));
            const m::Float4 lgSub = m::Log2(m::Float4::Of(fDenorm, 1.0e-42f, 1.0f, 2.0f));
            CHECK(FloatUlps(lgSub[0], std::log2(static_cast<double>(fDenorm))) <= 4.5);
            CHECK(FloatUlps(lgSub[1], std::log2(static_cast<double>(1.0e-42f))) <= 4.5);
            CHECK(lgSub[2] == 0.0f && lgSub[3] == 1.0f);

            // Tanh / TanhFast edges (all-small -0.0f sign preservation + mixed small/large/Inf/NaN)
            const m::Float4 thSmall = m::Tanh(m::Float4::Of(-0.0f, 0.0f, -0.25f, 0.25f));
            CHECK(SameBits(thSmall[0], -0.0f) && SameBits(thSmall[1], 0.0f));
            CHECK(FloatUlps(thSmall[2], std::tanh(-0.25)) <= 2.5 && FloatUlps(thSmall[3], std::tanh(0.25)) <= 2.5);
            const m::Float4 thMix = m::Tanh(m::Float4::Of(-0.0f, 0.25f, fInf, fNan));
            CHECK(SameBits(thMix[0], -0.0f) && FloatUlps(thMix[1], std::tanh(0.25)) <= 3.0);
            CHECK(thMix[2] == 1.0f && std::isnan(thMix[3]));
            const m::Float4 thNeg = m::Tanh(m::Float4::Of(-fInf, -12.0f, 12.0f, 0.0f));
            CHECK(thNeg[0] == -1.0f && thNeg[1] == -1.0f && thNeg[2] == 1.0f && SameBits(thNeg[3], 0.0f));
            const m::Float4 thfMix = m::TanhFast(m::Float4::Of(-fInf, fInf, fNan, -0.0f));
            CHECK(thfMix[0] == -1.0f && thfMix[1] == 1.0f && std::isnan(thfMix[2]) && SameBits(thfMix[3], -0.0f));
            const m::Float4 thfMed = m::TanhFast(m::Float4::Of(1.5f, -2.5f, 3.5f, -4.5f));
            const m::Float4 thfMedIn = m::Float4::Of(1.5f, -2.5f, 3.5f, -4.5f);
            for (int k = 0; k < 4; ++k)
                CHECK(std::fabs(static_cast<double>(thfMed[k]) - std::tanh(static_cast<double>(thfMedIn[k]))) < 1.0e-6);

            // SinCos / SinCosTurns / Tan large & non-finite edges
            m::Float4 sE = m::Float4::Splat(0.0f), cE = m::Float4::Splat(0.0f);
            m::SinCos(m::Float4::Of(-0.0f, 0.0f, 5000.0f, fInf), sE, cE);
            CHECK(SameBits(sE[0], -0.0f) && cE[0] == 1.0f);
            CHECK(SameBits(sE[1], 0.0f) && cE[1] == 1.0f);
            CHECK(std::fabs(static_cast<double>(sE[2]) - std::sin(5000.0)) < 1.0e-6);
            CHECK(std::fabs(static_cast<double>(cE[2]) - std::cos(5000.0)) < 1.0e-6);
            CHECK(std::isnan(sE[3]) && std::isnan(cE[3]));

            m::SinCosTurns(m::Float4::Of(-0.0f, 2.0e6f, -fInf, fNan), sE, cE);
            CHECK(SameBits(sE[0], -0.0f) && cE[0] == 1.0f);
            CHECK(sE[1] == 0.0f && cE[1] == 1.0f);
            CHECK(std::isnan(sE[2]) && std::isnan(cE[2]) && std::isnan(sE[3]) && std::isnan(cE[3]));

            const m::Float4 tanE = m::Tan(m::Float4::Of(-0.0f, 0.0f, 5000.0f, fNan));
            CHECK(SameBits(tanE[0], -0.0f) && SameBits(tanE[1], 0.0f));
            CHECK(std::fabs(static_cast<double>(tanE[2]) - std::tan(5000.0)) / std::fabs(std::tan(5000.0)) < 1.0e-5);
            CHECK(std::isnan(tanE[3]));
            const m::Float4 tanInf = m::Tan(m::Float4::Of(fInf, -fInf, 0.5f, -0.5f));
            CHECK(std::isnan(tanInf[0]) && std::isnan(tanInf[1]));

            // Atan & Atan2 edges
            const m::Float4 atE = m::Atan(m::Float4::Of(-0.0f, fInf, -fInf, fNan));
            CHECK(SameBits(atE[0], -0.0f) && std::fabs(atE[1] - m::detail::kHalfPiF) < 1.0e-6f);
            CHECK(std::fabs(atE[2] + m::detail::kHalfPiF) < 1.0e-6f && std::isnan(atE[3]));

            const m::Float4 a2E = m::Atan2(m::Float4::Of(0.0f, -0.0f, fInf, fNan),
                                           m::Float4::Of(-0.0f, -0.0f, fInf, 1.0f));
            CHECK(std::fabs(a2E[0] - m::detail::kPiF) < 1.0e-6f);
            CHECK(std::fabs(a2E[1] + m::detail::kPiF) < 1.0e-6f);
            CHECK(std::fabs(a2E[2] - 0.25f * m::detail::kPiF) < 1.0e-6f);
            CHECK(std::isnan(a2E[3]));

            // Float4 Atan2 subnormals must never produce NaN (safe under FTZ/DAZ too)
            const m::Float4 a2SubY = m::Float4::Of(1.0e-40f, 0.0f, -fDenorm, fDenorm);
            const m::Float4 a2SubX = m::Float4::Of(1.0e-40f, 1.0e-40f, -fDenorm, 0.0f);
            const m::Float4 a2Sub = m::Atan2(a2SubY, a2SubX);
            for (int k = 0; k < 4; ++k)
            {
                CHECK(std::isfinite(a2Sub[k]));
                CHECK(std::fabs(a2Sub[k] - m::Atan2(a2SubY[k], a2SubX[k])) < 1.0e-5f);
            }

            // Decibels / Power helpers
            const m::Float4 dbP = m::DecibelsToPower(m::Float4::Of(0.0f, 10.0f, -10.0f, 20.0f));
            CHECK(std::fabs(dbP[0] - 1.0f) < 1.0e-6f && std::fabs(dbP[1] - 10.0f) < 1.0e-5f);
            CHECK(std::fabs(dbP[2] - 0.1f) < 1.0e-6f && std::fabs(dbP[3] - 100.0f) < 1.0e-4f);
            const m::Float4 pDb = m::PowerToDecibels(dbP);
            CHECK(std::fabs(pDb[0]) < 1.0e-4f && std::fabs(pDb[1] - 10.0f) < 1.0e-4f);
            CHECK(std::fabs(pDb[2] + 10.0f) < 1.0e-4f && std::fabs(pDb[3] - 20.0f) < 1.0e-4f);
        }
    }
}


// SignBalance.h against independent arithmetic: the returned peak recomputed
// in double from the signs, exhaustive search on small sets, and the property
// the sweeps promise (no single flip lowers the peak).
void CheckSignBalance()
{
    const auto peakOf = [](const std::vector<float>& rows, int count, int dims, const std::int8_t* signs)
    {
        double peak = 0.0;
        for (int d = 0; d < dims; ++d)
        {
            double sum = 0.0;
            for (int i = 0; i < count; ++i)
            {
                const float v = rows[static_cast<std::size_t>(i) * static_cast<std::size_t>(dims) + static_cast<std::size_t>(d)];
                sum += static_cast<double>(signs[i]) * (std::isfinite(v) ? static_cast<double>(v) : 0.0);
            }
            peak = std::max(peak, std::abs(sum));
        }
        return peak;
    };

    // A modal bank's attack: 96 decaying cosines all struck in phase, loudest
    // first, a quarter of a second seen at 12 kHz.
    {
        constexpr int count = 96;
        constexpr int dims = 3000;
        std::uint64_t seed = 0x5EEDBA1Aull;
        const auto unit = [&seed]()
        {
            seed = seed * 6364136223846793005ull + 1442695040888963407ull;
            return static_cast<double>(seed >> 11) * (1.0 / 9007199254740992.0);
        };
        std::vector<float> rows(static_cast<std::size_t>(count) * dims);
        for (int i = 0; i < count; ++i)
        {
            const double hz = 80.0 * std::pow(100.0, unit());
            const double t60 = 0.2 + 1.8 * unit();
            const double level = 1.0 - 0.5 * static_cast<double>(i) / count;
            for (int d = 0; d < dims; ++d)
            {
                const double t = static_cast<double>(d) / 12000.0;
                rows[static_cast<std::size_t>(i) * dims + static_cast<std::size_t>(d)] = static_cast<float>(
                    level * std::exp(-6.907755 * t / t60) * std::cos(6.283185307179586 * hz * t));
            }
        }
        std::vector<std::int8_t> signs(count, 0);
        std::vector<float> sum(dims);
        const float balanced = m::BalanceSigns(rows.data(), count, dims, signs.data(), sum.data(), 64);

        for (const std::int8_t s : signs)
            CHECK(s == 1 || s == -1);
        const double recomputed = peakOf(rows, count, dims, signs.data());
        CHECK(std::abs(static_cast<double>(balanced) - recomputed) <= 1.0e-4 * recomputed);

        std::vector<std::int8_t> trial(count, 1);
        const double allPositive = peakOf(rows, count, dims, trial.data());
        CHECK(std::abs(allPositive - 72.25) < 0.5); // every cosine starts at its level: sum of 1 - i/192
        CHECK(recomputed <= allPositive);

        // No single flip does better (1e-4 covers the float running sum).
        for (int i = 0; i < count; ++i)
        {
            trial = signs;
            trial[static_cast<std::size_t>(i)] = static_cast<std::int8_t>(-trial[static_cast<std::size_t>(i)]);
            CHECK(peakOf(rows, count, dims, trial.data()) >= recomputed * (1.0 - 1.0e-4));
        }

        // Against signs drawn at random, which is what an unplanned bank gets.
        std::vector<double> random;
        for (int draw = 0; draw < 101; ++draw)
        {
            for (auto& s : trial)
                s = unit() < 0.5 ? std::int8_t { -1 } : std::int8_t { 1 };
            random.push_back(peakOf(rows, count, dims, trial.data()));
        }
        std::sort(random.begin(), random.end());
        const double gainDb = 20.0 * std::log10(random[50] / recomputed);
        const double inPhaseDb = 20.0 * std::log10(allPositive / recomputed);
        std::printf("BalanceSigns: 96 in-phase modes peak %.2f, random signs %.2f (median of 101), balanced %.2f "
                    "(%.1f dB under random, %.1f dB under in-phase)\n",
                    allPositive, random[50], recomputed, gainDb, inPhaseDb);
        // 2 dB is the floor for this fixed bank: lower than what it measures,
        // above what rounding or a reordered sweep could move it by.
        CHECK(gainDb > 2.0);
        CHECK(recomputed < random.front()); // better than the best of 101 random draws
    }

    // Exhaustive search on small sets: never below the true optimum, never
    // above every-sign-positive, and a single-flip optimum every time.
    {
        constexpr int count = 12;
        constexpr int dims = 16;
        std::uint64_t seed = 0xC0FFEEull;
        double worstRatio = 1.0;
        for (int round = 0; round < 60; ++round)
        {
            std::vector<float> rows(static_cast<std::size_t>(count) * dims);
            for (auto& v : rows)
            {
                seed = seed * 6364136223846793005ull + 1442695040888963407ull;
                v = static_cast<float>(static_cast<double>(seed >> 11) * (2.0 / 9007199254740992.0) - 1.0);
            }
            std::int8_t signs[count] {};
            float sum[dims] {};
            const double got = static_cast<double>(m::BalanceSigns(rows.data(), count, dims, signs, sum, 64));

            std::int8_t trial[count];
            double best = 1.0e30;
            for (int mask = 0; mask < (1 << (count - 1)); ++mask) // the last sign is free: the peak is even in it
            {
                for (int i = 0; i < count; ++i)
                    trial[i] = ((mask >> i) & 1) ? std::int8_t { -1 } : std::int8_t { 1 };
                best = std::min(best, peakOf(rows, count, dims, trial));
            }
            for (int i = 0; i < count; ++i)
                trial[i] = 1;
            CHECK(got >= best * (1.0 - 1.0e-5));
            CHECK(got <= peakOf(rows, count, dims, trial) * (1.0 + 1.0e-5));
            CHECK(std::abs(got - peakOf(rows, count, dims, signs)) <= 1.0e-5 * got);
            worstRatio = std::max(worstRatio, got / best);
        }
        std::printf("BalanceSigns: worst peak over the exhaustive optimum on 60 sets of 12: %.3f\n", worstRatio);
    }

    // Non-finite samples count as silence: the same answer as the row with
    // them zeroed, bit for bit, and a hot bus stays finite.
    {
        constexpr int count = 5;
        constexpr int dims = 4;
        const float inf = std::numeric_limits<float>::infinity();
        const float nan = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> dirty { 1.0f, nan, 0.5f, -0.25f,
                                   inf, 0.75f, -inf, 0.5f,
                                   -0.5f, 0.25f, 1.0f, nan,
                                   0.9f, 0.9f, 0.9f, 0.9f,
                                   nan, nan, nan, nan };
        std::vector<float> clean = dirty;
        for (auto& v : clean)
            v = std::isfinite(v) ? v : 0.0f;
        std::int8_t a[count] {}, b[count] {};
        float sa[dims] {}, sb[dims] {};
        const float pa = m::BalanceSigns(dirty.data(), count, dims, a, sa);
        const float pb = m::BalanceSigns(clean.data(), count, dims, b, sb);
        CHECK(m::BitsOf(pa) == m::BitsOf(pb) && std::isfinite(pa));
        for (int i = 0; i < count; ++i)
            CHECK(a[i] == b[i] && (a[i] == 1 || a[i] == -1));

        std::vector<float> hot(static_cast<std::size_t>(count) * dims, 1.0e20f);
        const float ph = m::BalanceSigns(hot.data(), count, dims, a, sa);
        CHECK(std::isfinite(ph) && ph == 1.0e20f); // five equal rows cancel down to one

        // Nothing to balance, and missing arguments.
        CHECK(m::BalanceSigns(nullptr, count, dims, a, sa) == 0.0f);
        CHECK(m::BalanceSigns(clean.data(), 0, dims, a, sa) == 0.0f);
        CHECK(m::BalanceSigns(clean.data(), count, dims, nullptr, sa) == 0.0f);
        a[0] = a[1] = 0;
        CHECK(m::BalanceSigns(clean.data(), count, 0, a, sa) == 0.0f && a[0] == 1 && a[1] == 1);
        a[0] = a[1] = 0;
        CHECK(m::BalanceSigns(clean.data(), count, dims, a, nullptr) == 0.0f && a[0] == 1 && a[1] == 1);
    }
}

} // namespace

int main()
{
    Accuracy();
    EdgeCases();
    Atan2Accuracy();
    Rounding();
    ConstexprMaths();
    SeekableNoiseCurve();
    ReproducibleNoise();
    Randomness();
    Lanes();
    Float2DivisionExceptions();
    Float2DiscardedLaneExceptions();
    Hadamard8Transforms();
    SimdExtensions();
    Builtins();
    CpuFeatures();
    FloatOverloads();
    UlpBounds();
    BesselI0AndComplex();
    MatrixInverse();
    LinearSystem();
    Wave1MathExtensions();
    WrightOmegaChecks();
    MonotonicLerpAndLowestBit();
    VectorPowAndDecibelHelpers();
    LfsrJumpChecks();
    PowAndBuiltinsAdversarial();
    SimdTranscendentals();
    // Colored noise checks (PinkNoise, BrownNoise, VelvetNoise)
    {
        const auto fftRadix2 = [](std::vector<double>& re, std::vector<double>& im) {
            const std::size_t n = re.size();
            for (std::size_t i = 1, j = 0; i < n; ++i)
            {
                std::size_t bit = n >> 1;
                for (; j & bit; bit >>= 1)
                    j ^= bit;
                j ^= bit;
                if (i < j)
                {
                    std::swap(re[i], re[j]);
                    std::swap(im[i], im[j]);
                }
            }
            for (std::size_t len = 2; len <= n; len <<= 1)
            {
                const double ang = -2.0 * 3.14159265358979323846 / static_cast<double>(len);
                const double wRe = std::cos(ang), wIm = std::sin(ang);
                for (std::size_t i = 0; i < n; i += len)
                {
                    double curRe = 1.0, curIm = 0.0;
                    for (std::size_t j = 0; j < len / 2; ++j)
                    {
                        const double ur = re[i + j], ui = im[i + j];
                        const double vr = re[i + j + len / 2] * curRe - im[i + j + len / 2] * curIm;
                        const double vi = re[i + j + len / 2] * curIm + im[i + j + len / 2] * curRe;
                        re[i + j] = ur + vr;
                        im[i + j] = ui + vi;
                        re[i + j + len / 2] = ur - vr;
                        im[i + j + len / 2] = ui - vi;
                        const double nextRe = curRe * wRe - curIm * wIm;
                        curIm = curRe * wIm + curIm * wRe;
                        curRe = nextRe;
                    }
                }
            }
        };

        const auto measureSlopeDbPerOct = [&](const std::vector<double>& x, double fs, double fLo, double fHi) {
            constexpr std::size_t kN = 4096;
            constexpr std::size_t kHop = 2048;
            std::vector<double> psd(kN / 2 + 1, 0.0);
            std::vector<double> win(kN);
            for (std::size_t i = 0; i < kN; ++i)
                win[i] = 0.5 * (1.0 - std::cos(2.0 * 3.14159265358979323846 * static_cast<double>(i) / static_cast<double>(kN - 1)));
            std::vector<double> re(kN), im(kN);
            int frames = 0;
            for (std::size_t off = 0; off + kN <= x.size(); off += kHop)
            {
                for (std::size_t i = 0; i < kN; ++i)
                {
                    re[i] = x[off + i] * win[i];
                    im[i] = 0.0;
                }
                fftRadix2(re, im);
                for (std::size_t k = 1; k <= kN / 2; ++k)
                    psd[k] += re[k] * re[k] + im[k] * im[k];
                ++frames;
            }
            // Linear regression of 10*log10(psd) vs log2(f) over log-spaced bins
            double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0, sw = 0.0;
            const std::size_t kMin = static_cast<std::size_t>(std::ceil(fLo * kN / fs));
            const std::size_t kMax = static_cast<std::size_t>(std::floor(fHi * kN / fs));
            for (std::size_t k = kMin; k <= kMax; ++k)
            {
                const double f = static_cast<double>(k) * fs / static_cast<double>(kN);
                const double lx = std::log2(f);
                const double ly = 10.0 * std::log10(psd[k] / static_cast<double>(frames) + 1.0e-30);
                // Weight by 1/k so every octave carries equal regression weight
                const double w = 1.0 / static_cast<double>(k);
                sx += w * lx;
                sy += w * ly;
                sxx += w * lx * lx;
                sxy += w * lx * ly;
                sw += w;
            }
            return (sw * sxy - sx * sy) / (sw * sxx - sx * sx);
        };

        const double fs = 48000.0;
        constexpr std::size_t kLen = 131072;
        std::vector<double> buf(kLen);

        // PinkNoise Accurate & Economy: -3 dB/oct slope and unit RMS
        for (m::PinkMode mode : {m::PinkMode::Accurate, m::PinkMode::Economy})
        {
            m::PinkNoise pink(12345u, mode, m::NoisePrng::SplitMix64);
            pink.SetMode(mode); // safe before Prepare
            pink.Prepare(fs);
            pink.ProcessBlock(buf.data(), kLen);
            double sumSq = 0.0;
            for (double v : buf)
                sumSq += v * v;
            const double rms = std::sqrt(sumSq / static_cast<double>(kLen));
            const double slope = measureSlopeDbPerOct(buf, fs, 200.0, 10000.0);
            std::printf("PinkNoise (%s): RMS %.3f, PSD slope %.2f dB/oct\n",
                        mode == m::PinkMode::Accurate ? "Accurate" : "Economy", rms, slope);
            CHECK(rms > 0.90 && rms < 1.10);
            if (mode == m::PinkMode::Accurate)
                CHECK(slope > -3.4 && slope < -2.6);
            else
                CHECK(slope > -3.8 && slope < -2.2);

            // Reset bit-exactness
            pink.Reset();
            m::PinkNoise fresh(12345u, mode, m::NoisePrng::SplitMix64);
            fresh.Prepare(fs);
            for (int i = 0; i < 64; ++i)
                CHECK(SameBits(pink.Next(), fresh.Next()));

            // XorShift32 PRNG mode & NaN/Inf/1e20 recovery
            pink.SeedXorShift32(0x13579bdfu);
            double xsSq = 0.0;
            for (int i = 0; i < 32768; ++i)
            {
                const double s = pink.Next();
                CHECK(std::isfinite(s));
                xsSq += s * s;
            }
            const double xsRms = std::sqrt(xsSq / 32768.0);
            CHECK(xsRms > 0.88 && xsRms < 1.12);

            const double nan = std::numeric_limits<double>::quiet_NaN();
            const double inf = std::numeric_limits<double>::infinity();
            CHECK(std::isfinite(pink.Process(nan)));
            CHECK(std::isfinite(pink.Process(inf)));
            CHECK(std::isfinite(pink.Process(-inf)));
            CHECK(std::isfinite(pink.Process(1.0e20)));
            for (int i = 0; i < 64; ++i)
                CHECK(std::isfinite(pink.Next()));
        }

        // BrownNoise: -6 dB/oct slope, rate-invariant unit RMS across 8k..192k, low bleed Hz
        {
            m::BrownNoise brown(42u, 10.0);
            brown.SetDcBleedHz(10.0); // before Prepare
            brown.Prepare(fs);
            brown.ProcessBlock(buf.data(), kLen);
            const double slope = measureSlopeDbPerOct(buf, fs, 200.0, 8000.0);
            double sumSq = 0.0;
            for (double v : buf)
                sumSq += v * v;
            const double rms48 = std::sqrt(sumSq / static_cast<double>(kLen));
            std::printf("BrownNoise (48k): RMS %.3f, PSD slope %.2f dB/oct\n", rms48, slope);
            CHECK(slope > -6.5 && slope < -5.5);
            CHECK(rms48 > 0.80 && rms48 < 1.25);

            // Rate invariance at 8 kHz and 192 kHz + sub-5Hz bleed (0.5 Hz, no arbitrary 5 Hz clamp)
            for (double rate : {8000.0, 192000.0})
            {
                m::BrownNoise br(99u, 20.0);
                br.Prepare(rate);
                // Warm up 5 time constants before measuring RMS
                for (int i = 0; i < static_cast<int>(rate * 0.25); ++i)
                    (void)br.Next();
                const int nSamples = static_cast<int>(rate * 2.0);
                double sq = 0.0;
                for (int i = 0; i < nSamples; ++i)
                {
                    const double s = br.Next();
                    CHECK(std::isfinite(s));
                    sq += s * s;
                }
                const double rms = std::sqrt(sq / static_cast<double>(nSamples));
                CHECK(rms > 0.80 && rms < 1.25);
            }
            m::BrownNoise lowBleed(7u, 0.5);
            lowBleed.Prepare(48000.0);
            CHECK(lowBleed.DcBleedHz() == 0.5 && lowBleed.Pole() > 0.9999 && lowBleed.Pole() < 1.0);
            CHECK(std::isfinite(lowBleed.Gain()) && lowBleed.Gain() > 0.0);

            // Reset parity + NaN/Inf/1e20 recovery + block sizes 1, 64, 4096
            brown.Reset();
            m::BrownNoise fresh(42u, 10.0);
            fresh.Prepare(fs);
            for (int i = 0; i < 64; ++i)
                CHECK(SameBits(brown.Next(), fresh.Next()));
            const double nan = std::numeric_limits<double>::quiet_NaN();
            const double inf = std::numeric_limits<double>::infinity();
            CHECK(std::isfinite(brown.Process(nan)));
            CHECK(std::isfinite(brown.Process(inf)));
            CHECK(std::isfinite(brown.Process(-inf)));
            CHECK(std::isfinite(brown.Process(1.0e20)));
            double b1[1] {}, b64[64] {}, b4096[4096] {};
            brown.ProcessBlock(b1, 1);
            brown.ProcessBlock(b64, 64);
            brown.ProcessBlock(b4096, 4096);
            CHECK(std::isfinite(b1[0]) && std::isfinite(b64[63]) && std::isfinite(b4096[4095]));
        }

        // VelvetNoise: exact impulse density (integer & fractional grid) & flat whiteness
        {
            for (double density : {2000.0, 2205.0})
            {
                m::VelvetNoise velvet(777u, density);
                velvet.SetDensity(density); // before Prepare
                velvet.Prepare(fs);
                const std::size_t n2s = 96000;
                std::vector<double> vbuf(n2s);
                velvet.ProcessBlock(vbuf.data(), n2s);
                int posCount = 0, negCount = 0;
                for (double s : vbuf)
                {
                    CHECK(s == 0.0 || s == 1.0 || s == -1.0);
                    if (s > 0.0) ++posCount;
                    if (s < 0.0) ++negCount;
                }
                const int totalImpulses = posCount + negCount;
                const int expectedImpulses = static_cast<int>(std::round(density * 2.0));
                std::printf("VelvetNoise (%.0f imp/s): %d impulses (+%d/-%d, expected %d)\n",
                            density, totalImpulses, posCount, negCount, expectedImpulses);
                CHECK(std::abs(totalImpulses - expectedImpulses) <= 2);
                CHECK(std::abs(posCount - negCount) < expectedImpulses / 10);

                // Whiteness: PSD slope should be ~0 dB/oct
                const double vSlope = measureSlopeDbPerOct(vbuf, fs, 200.0, 10000.0);
                std::printf("VelvetNoise (%.0f imp/s): PSD slope %.2f dB/oct\n", density, vSlope);
                CHECK(std::fabs(vSlope) < 0.6);

                // Reset bit-exact parity
                velvet.Reset();
                m::VelvetNoise fresh(777u, density);
                fresh.Prepare(fs);
                for (int i = 0; i < 256; ++i)
                    CHECK(SameBits(velvet.Next(), fresh.Next()));
            }
            // Edge densities (0, -5, NaN, > fs) and XorShift32 mode must stay UB-free
            m::VelvetNoise edge(5u, 1000.0);
            edge.Prepare(8000.0);
            edge.SetDensity(0.0);
            edge.SetDensity(-5.0);
            edge.SetDensity(std::numeric_limits<double>::quiet_NaN());
            edge.SetDensity(1.0e9);
            edge.SeedXorShift32(0u);
            for (int i = 0; i < 128; ++i)
            {
                const double s = edge.Next();
                CHECK(s == 0.0 || s == 1.0 || s == -1.0);
            }
        }

        // WrightOmegaFast, WrightOmegaCache, and WrightOmegaTable<2048> (Eval + EvalPair):
        // accuracy vs exact WrightOmega + NaN / +-Inf / overflow safety.
        {
            static_assert(alignof(m::WrightOmegaCache) <= 8);
            static_assert(alignof(m::WrightOmegaTable<2048>) <= 8);

            const double dNan = std::numeric_limits<double>::quiet_NaN();
            const double dInf = std::numeric_limits<double>::infinity();

            // 1. WrightOmegaFast accuracy across full domain (low tail, middle, mid-high, high tail, huge).
            double worstFastRel = 0.0;
            const double probes[] = {
                -750.0, -709.5, -708.0, -500.0, -100.0, -32.0, -16.5, -16.0, -15.5,
                -4.0, -1.0, 0.0, 1.0, 10.0, 39.5, 40.0, 40.5, 100.0, 179.5, 180.0,
                180.5, 240.0, 240.5, 500.0, 1.0e4, 1.0e12, 1.0e50, 1.0e99, 1.0e100, 1.0e300
            };
            for (double v : probes)
            {
                const double ref = m::WrightOmega(v);
                const double got = m::WrightOmegaFast(v);
                CHECK(std::isfinite(got) && got >= 0.0);
                if (ref > 0.0)
                {
                    const double rel = std::fabs(got - ref) / ref;
                    worstFastRel = std::max(worstFastRel, rel);
                }
                else
                {
                    CHECK(got == 0.0);
                }
            }
            CHECK(worstFastRel < 1.0e-13);

            // Sweep fine grid across [-30, 300]
            double worstSweepFast = 0.0;
            for (int i = 0; i <= 3300; ++i)
            {
                const double v = -30.0 + 0.1 * static_cast<double>(i);
                const double ref = m::WrightOmega(v);
                const double got = m::WrightOmegaFast(v);
                const double rel = std::fabs(got - ref) / std::max(ref, 1.0e-300);
                worstSweepFast = std::max(worstSweepFast, rel);
            }
            CHECK(worstSweepFast < 1.0e-13);

            // 2. WrightOmegaCache with WrightOmegaFast on slowly varying low & high tails + Reset.
            m::WrightOmegaCache cache;
            double worstCachedFast = 0.0;
            for (int i = 0; i < 400; ++i)
            {
                const double vLow = -25.0 + 0.01 * static_cast<double>(i); // hits <= 0.05 Taylor patch
                const double refL = m::WrightOmega(vLow);
                const double gotL = m::WrightOmegaFast(vLow, cache);
                worstCachedFast = std::max(worstCachedFast, std::fabs(gotL - refL) / std::max(refL, 1.0e-300));

                const double vHigh = 185.0 + 0.04 * static_cast<double>(i); // hits <= 0.25 Taylor patch
                const double refH = m::WrightOmega(vHigh);
                const double gotH = m::WrightOmegaFast(vHigh, cache);
                worstCachedFast = std::max(worstCachedFast, std::fabs(gotH - refH) / refH);
            }
            CHECK(worstCachedFast < 1.0e-11);
            cache.Reset();
            CHECK(cache.lastHighV == 0.0 && cache.lastLowV == 0.0);

            // 3. WrightOmegaTable<2048> Prepare, Create, constexpr node-array ctor, Eval & EvalPair.
            auto table = std::make_unique<m::WrightOmegaTable<2048>>();
            table->Prepare();
            auto tableCopy = std::make_unique<m::WrightOmegaTable<2048>>(table->Nodes());

            double worstTableRel = 0.0;
            m::WrightOmegaCache tblCache;
            for (int i = 0; i <= 6000; ++i)
            {
                const double v = -30.0 + 0.05 * static_cast<double>(i); // [-30, 270]: low tail, LUT, high tail
                const double ref = m::WrightOmega(v);
                const double e0 = table->Eval(v);
                const double e1 = tableCopy->Eval(v, &tblCache);
                CHECK(std::isfinite(e0) && std::isfinite(e1));
                const double rel0 = std::fabs(e0 - ref) / std::max(ref, 1.0e-300);
                const double rel1 = std::fabs(e1 - ref) / std::max(ref, 1.0e-300);
                worstTableRel = std::max(worstTableRel, std::max(rel0, rel1));
            }
            // Theoretical cubic Hermite bound on step h = 256/2048 = 0.125 near v = -16 is h^4/384 = 6.36e-7.
            CHECK(worstTableRel < 7.0e-7);

            // EvalPair: in-table SIMD, cached high-tail Double2 hit, miss, and mixed-region lanes.
            m::WrightOmegaCache c0, c1;
            double worstPairRel = 0.0;
            double worstPairVsScalar = 0.0;
            for (int i = 0; i < 400; ++i)
            {
                const double a = -15.5 + 0.62 * static_cast<double>(i);
                const double b = 235.0 - 0.58 * static_cast<double>(i);
                const m::Double2 v = m::Double2::Of(a, b);
                const m::Double2 pNoCache = table->EvalPair(v);
                const m::Double2 pCached = table->EvalPair(v, c0, c1);
                const double s0 = table->Eval(a);
                const double s1 = table->Eval(b);
                const double r0 = m::WrightOmega(a);
                const double r1 = m::WrightOmega(b);
                worstPairVsScalar = std::max(worstPairVsScalar, std::fabs(pNoCache[0] - s0) / std::max(r0, 1.0e-300));
                worstPairVsScalar = std::max(worstPairVsScalar, std::fabs(pNoCache[1] - s1) / std::max(r1, 1.0e-300));
                worstPairRel = std::max(worstPairRel, std::fabs(pNoCache[0] - r0) / std::max(r0, 1.0e-300));
                worstPairRel = std::max(worstPairRel, std::fabs(pNoCache[1] - r1) / std::max(r1, 1.0e-300));
                worstPairRel = std::max(worstPairRel, std::fabs(pCached[0] - r0) / std::max(r0, 1.0e-300));
                worstPairRel = std::max(worstPairRel, std::fabs(pCached[1] - r1) / std::max(r1, 1.0e-300));
            }
            // High-tail EvalPair cache-hit path (both lanes > 240, step <= 0.25).
            double worstHighTailPairRel = 0.0;
            for (int i = 0; i < 200; ++i)
            {
                const double a = 245.0 + 0.03 * static_cast<double>(i);
                const double b = 310.0 + 0.05 * static_cast<double>(i);
                const m::Double2 p = table->EvalPair(m::Double2::Of(a, b), c0, c1);
                worstHighTailPairRel = std::max(worstHighTailPairRel, std::fabs(p[0] - m::WrightOmega(a)) / m::WrightOmega(a));
                worstHighTailPairRel = std::max(worstHighTailPairRel, std::fabs(p[1] - m::WrightOmega(b)) / m::WrightOmega(b));
            }
            CHECK(worstPairVsScalar < 1.0e-14);
            CHECK(worstPairRel < 7.0e-7);
            CHECK(worstHighTailPairRel < 1.0e-11);

            // 4. NaN / +-Inf / overflow safety across all overloads (never poisons caches!).
            CHECK(std::isnan(m::WrightOmegaFast(dNan)));
            CHECK(std::isinf(m::WrightOmegaFast(dInf)) && m::WrightOmegaFast(dInf) > 0.0);
            CHECK(m::WrightOmegaFast(-dInf) == 0.0);
            CHECK(std::isnan(m::WrightOmegaFast(dNan, cache)));
            CHECK(std::isinf(m::WrightOmegaFast(dInf, cache)) && m::WrightOmegaFast(dInf, cache) > 0.0);
            CHECK(m::WrightOmegaFast(-dInf, cache) == 0.0);

            CHECK(std::isnan(table->Eval(dNan, &tblCache)));
            CHECK(std::isinf(table->Eval(dInf, &tblCache)) && table->Eval(dInf, &tblCache) > 0.0);
            CHECK(table->Eval(-dInf, &tblCache) == 0.0);
            CHECK(std::isfinite(table->Eval(1.0e300, &tblCache)));
            CHECK(table->Eval(-1.0e300, &tblCache) == 0.0);

            // EvalPair with primed high-tail caches receiving NaN / +-Inf must bypass Taylor fast path safely.
            const m::Double2 pNan = table->EvalPair(m::Double2::Of(dNan, -dInf), c0, c1);
            CHECK(std::isnan(pNan[0]) && pNan[1] == 0.0);
            const m::Double2 pInf = table->EvalPair(m::Double2::Of(dInf, 1.0e300), c0, c1);
            CHECK(std::isinf(pInf[0]) && pInf[0] > 0.0 && std::isfinite(pInf[1]));
            // Subsequent finite evaluation remains accurate after non-finite probes.
            const m::Double2 pRec = table->EvalPair(m::Double2::Of(250.0, 2.5), c0, c1);
            CHECK(std::isfinite(pRec[0]) && std::isfinite(pRec[1]));
            CHECK(std::fabs(pRec[0] - m::WrightOmega(250.0)) / m::WrightOmega(250.0) < 1.0e-10);
            CHECK(std::fabs(pRec[1] - m::WrightOmega(2.5)) / m::WrightOmega(2.5) < 1.0e-10);
        }
    }
    // Portfolio audit regressions: FlushTiny(Sanitize(x), t), XorShift32 zero-seed finite bounds,
    // 8x8 Inverse & SolveLinearSystem singular/near-singular (pivot < 1e-18), Double2 Turns + Hadamard8Unscaled.
    {
        const double dNan = std::numeric_limits<double>::quiet_NaN();
        const double dInf = std::numeric_limits<double>::infinity();
        const float fNan = std::numeric_limits<float>::quiet_NaN();
        const float fInf = std::numeric_limits<float>::infinity();

        // 1. FlushTiny(Sanitize(x, limit), t) zeroes tiny, NaN, AND +-Inf across float/double/Float4/Double2.
        const float fThresh = 1.0e-18f;
        const double dThresh = 1.0e-18;
        for (float badF : { 0.0f, -0.0f, 1.0e-20f, -1.0e-20f, std::numeric_limits<float>::denorm_min(), fNan, -fNan, fInf, -fInf })
        {
            const float outF = m::FlushTiny(m::Sanitize(badF, 4.0f), fThresh);
            CHECK(m::BitsOf(outF) == 0u);
        }
        CHECK(m::FlushTiny(m::Sanitize(0.5f, 4.0f), fThresh) == 0.5f);
        CHECK(m::FlushTiny(m::Sanitize(-9.0f, 4.0f), fThresh) == -4.0f);

        for (double badD : { 0.0, -0.0, 1.0e-20, -1.0e-20, std::numeric_limits<double>::denorm_min(), dNan, -dNan, dInf, -dInf })
        {
            const double outD = m::FlushTiny(m::Sanitize(badD, 4.0), dThresh);
            CHECK(m::BitsOf(outD) == 0ull);
        }
        CHECK(m::FlushTiny(m::Sanitize(0.5, 4.0), dThresh) == 0.5);
        CHECK(m::FlushTiny(m::Sanitize(-9.0, 4.0), dThresh) == -4.0);

        const m::Float4 f4Out = m::FlushTiny(m::Sanitize(m::Float4::Of(1.0e-20f, fNan, fInf, -9.0f), 4.0f), fThresh);
        CHECK(m::BitsOf(f4Out[0]) == 0u && m::BitsOf(f4Out[1]) == 0u && m::BitsOf(f4Out[2]) == 0u && f4Out[3] == -4.0f);
        const m::Float4 f4NegInf = m::FlushTiny(m::Sanitize(m::Float4::Of(-fInf, -fNan, -0.0f, 0.25f), 4.0f), fThresh);
        CHECK(m::BitsOf(f4NegInf[0]) == 0u && m::BitsOf(f4NegInf[1]) == 0u && m::BitsOf(f4NegInf[2]) == 0u && f4NegInf[3] == 0.25f);

        const m::Double2 d2OutA = m::FlushTiny(m::Sanitize(m::Double2::Of(1.0e-20, dNan), 4.0), dThresh);
        const m::Double2 d2OutB = m::FlushTiny(m::Sanitize(m::Double2::Of(dInf, -dInf), 4.0), dThresh);
        const m::Double2 d2OutC = m::FlushTiny(m::Sanitize(m::Double2::Of(-0.0, 9.0), 4.0), dThresh);
        CHECK(m::BitsOf(d2OutA[0]) == 0ull && m::BitsOf(d2OutA[1]) == 0ull);
        CHECK(m::BitsOf(d2OutB[0]) == 0ull && m::BitsOf(d2OutB[1]) == 0ull);
        CHECK(m::BitsOf(d2OutC[0]) == 0ull && d2OutC[1] == 4.0);

        // 2. XorShift32Noise & SignedXorShift32: zero state repair and uniform finite bounds.
        {
            std::uint32_t s = 0u;
            const float firstSigned = m::SignedXorShift32(s);
            CHECK(s != 0u && std::isfinite(firstSigned) && firstSigned >= -1.0f && firstSigned <= 1.0f);
            for (int i = 0; i < 4096; ++i)
            {
                const float draw = m::SignedXorShift32(s);
                CHECK(s != 0u && std::isfinite(draw) && draw >= -1.0f && draw <= 1.0f);
            }
            m::XorShift32Noise rngZero(0u);
            for (int i = 0; i < 4096; ++i)
            {
                const double u = rngZero.Unit();
                const double b = rngZero.Bipolar();
                CHECK(std::isfinite(u) && u >= 0.0 && u < 1.0);
                CHECK(std::isfinite(b) && b >= -1.0 && b < 1.0);
            }
        }

        // 3. Inverse<double, 8> & SolveLinearSystem<8>: singular & near-singular (pivot < 1e-18) fail cleanly.
        {
            CheckInverseResidual<8>(1.0);

            std::array<std::array<double, 8>, 8> valid8 {};
            double sys8[8][8] {};
            double rhs8[8] {};
            for (std::size_t i = 0; i < 8; ++i)
            {
                valid8[i][i] = 4.0;
                sys8[i][i] = 4.0;
                if (i > 0)
                {
                    valid8[i][i - 1] = -1.0;
                    sys8[i][i - 1] = -1.0;
                }
                if (i + 1 < 8)
                {
                    valid8[i][i + 1] = -1.0;
                    sys8[i][i + 1] = -1.0;
                }
                rhs8[i] = static_cast<double>(i + 1);
            }

            std::array<std::array<double, 8>, 8> invOut {};
            const auto invRef = m::Inverse(valid8);
            CHECK((m::Inverse<double, 8>(valid8, invOut, 1.0e-18)));
            for (std::size_t i = 0; i < 8; ++i)
                for (std::size_t j = 0; j < 8; ++j)
                    CHECK(m::BitsOf(invOut[i][j]) == m::BitsOf(invRef[i][j]));

            double x8[8] {};
            CHECK(m::SolveLinearSystem<8>(sys8, rhs8, x8, 1.0e-18));
            for (double v : x8)
                CHECK(std::isfinite(v));

            // Singular 8x8 (row 7 == row 0): must return false and leave outputs untouched.
            auto singularA = valid8;
            double singularSys[8][8] {};
            for (std::size_t i = 0; i < 8; ++i)
                for (std::size_t j = 0; j < 8; ++j)
                    singularSys[i][j] = valid8[i][j];
            for (std::size_t j = 0; j < 8; ++j)
            {
                singularA[7][j] = singularA[0][j];
                singularSys[7][j] = singularSys[0][j];
            }
            const auto savedInv = invOut;
            double savedX[8] {};
            for (std::size_t i = 0; i < 8; ++i)
                savedX[i] = x8[i];

            CHECK(!(m::Inverse<double, 8>(singularA, invOut, 1.0e-18)));
            CHECK(!m::SolveLinearSystem<8>(singularSys, rhs8, x8, 1.0e-18));
            for (std::size_t i = 0; i < 8; ++i)
            {
                CHECK(m::BitsOf(x8[i]) == m::BitsOf(savedX[i]));
                for (std::size_t j = 0; j < 8; ++j)
                    CHECK(m::BitsOf(invOut[i][j]) == m::BitsOf(savedInv[i][j]));
            }

            // Near-singular 8x8 (diagonal pivot 5e-19 < 1e-18) returns false cleanly; 2e-18 succeeds.
            std::array<std::array<double, 8>, 8> nearSingA {};
            double nearSingSys[8][8] {};
            for (std::size_t i = 0; i < 8; ++i)
            {
                nearSingA[i][i] = (i == 7) ? 5.0e-19 : 1.0;
                nearSingSys[i][i] = (i == 7) ? 5.0e-19 : 1.0;
            }
            CHECK(!(m::Inverse<double, 8>(nearSingA, invOut, 1.0e-18)));
            CHECK(!m::SolveLinearSystem<8>(nearSingSys, rhs8, x8, 1.0e-18));
            for (std::size_t i = 0; i < 8; ++i)
            {
                CHECK(std::isfinite(x8[i]));
                for (std::size_t j = 0; j < 8; ++j)
                    CHECK(std::isfinite(invOut[i][j]));
            }

            nearSingA[7][7] = 2.0e-18;
            nearSingSys[7][7] = 2.0e-18;
            CHECK((m::Inverse<double, 8>(nearSingA, invOut, 1.0e-18)));
            CHECK(m::SolveLinearSystem<8>(nearSingSys, rhs8, x8, 1.0e-18));
            CHECK(std::fabs(x8[7] - rhs8[7] / 2.0e-18) <= 1.0e-12 * std::fabs(x8[7]));

            // Non-finite matrix elements and NaN/negative minPivot return false cleanly without modifying out.
            const auto savedBeforeEdge = invOut;
            auto nanA = valid8;
            nanA[3][4] = dNan;
            auto infA = valid8;
            infA[1][6] = dInf;
            auto ninfA = valid8;
            ninfA[5][2] = -dInf;
            double infSys[8][8] {};
            for (std::size_t i = 0; i < 8; ++i)
                for (std::size_t j = 0; j < 8; ++j)
                    infSys[i][j] = valid8[i][j];
            infSys[2][5] = dInf;
            CHECK(!(m::Inverse<double, 8>(nanA, invOut, 1.0e-18)));
            CHECK(!(m::Inverse<double, 8>(infA, invOut, 1.0e-18)));
            CHECK(!(m::Inverse<double, 8>(ninfA, invOut, 1.0e-18)));
            CHECK(!(m::Inverse<double, 8>(valid8, invOut, dNan)));
            CHECK(!(m::Inverse<double, 8>(valid8, invOut, -1.0e-18)));
            CHECK(!(m::Inverse<double, 8>(valid8, invOut, -dInf)));
            CHECK(!m::SolveLinearSystem<8>(infSys, rhs8, x8, 1.0e-18));
            for (std::size_t i = 0; i < 8; ++i)
                for (std::size_t j = 0; j < 8; ++j)
                    CHECK(m::BitsOf(invOut[i][j]) == m::BitsOf(savedBeforeEdge[i][j]));

            // Inverse(m, m) aliasing: succeeds on invertible matrix, leaves m untouched on failure.
            auto aliasValid = valid8;
            CHECK((m::Inverse<double, 8>(aliasValid, aliasValid, 1.0e-18)));
            for (std::size_t i = 0; i < 8; ++i)
                for (std::size_t j = 0; j < 8; ++j)
                    CHECK(m::BitsOf(aliasValid[i][j]) == m::BitsOf(invRef[i][j]));
            auto aliasSing = singularA;
            CHECK(!(m::Inverse<double, 8>(aliasSing, aliasSing, 1.0e-18)));
            for (std::size_t i = 0; i < 8; ++i)
                for (std::size_t j = 0; j < 8; ++j)
                    CHECK(m::BitsOf(aliasSing[i][j]) == m::BitsOf(singularA[i][j]));

            // float and Complex bool Inverse instantiations (valid, singular, NaN/Inf).
            std::array<std::array<float, 4>, 4> matF {};
            std::array<std::array<m::Complex, 4>, 4> matC {};
            for (std::size_t i = 0; i < 4; ++i)
            {
                matF[i][i] = 3.0f;
                matC[i][i] = m::Complex(3.0, -0.5);
                if (i + 1 < 4)
                {
                    matF[i][i + 1] = -0.5f;
                    matF[i + 1][i] = -0.5f;
                    matC[i][i + 1] = m::Complex(-0.4, 0.2);
                    matC[i + 1][i] = m::Complex(-0.4, -0.2);
                }
            }
            std::array<std::array<float, 4>, 4> outF {};
            std::array<std::array<m::Complex, 4>, 4> outC {};
            CHECK((m::Inverse<float, 4>(matF, outF, 1.0e-6)));
            CHECK((m::Inverse<m::Complex, 4>(matC, outC, 1.0e-12)));
            for (std::size_t i = 0; i < 4; ++i)
            {
                for (std::size_t j = 0; j < 4; ++j)
                {
                    float pf = 0.0f;
                    m::Complex pc(0.0, 0.0);
                    for (std::size_t k = 0; k < 4; ++k)
                    {
                        pf += matF[i][k] * outF[k][j];
                        pc += matC[i][k] * outC[k][j];
                    }
                    CHECK(std::fabs(pf - (i == j ? 1.0f : 0.0f)) < 1.0e-5f);
                    CHECK(m::Abs(pc - m::Complex(i == j ? 1.0 : 0.0, 0.0)) < 1.0e-12);
                }
            }
            auto badF = matF;
            badF[1][2] = std::numeric_limits<float>::quiet_NaN();
            auto badC = matC;
            badC[2][1] = m::Complex(0.0, dInf);
            const auto savedF = outF;
            const auto savedC = outC;
            CHECK(!(m::Inverse<float, 4>(badF, outF, 1.0e-6)));
            CHECK(!(m::Inverse<m::Complex, 4>(badC, outC, 1.0e-12)));
            for (std::size_t i = 0; i < 4; ++i)
                for (std::size_t j = 0; j < 4; ++j)
                {
                    CHECK(m::BitsOf(outF[i][j]) == m::BitsOf(savedF[i][j]));
                    CHECK(outC[i][j].re == savedC[i][j].re && outC[i][j].im == savedC[i][j].im);
                }
        }

        // 4. Double2 CosTurns/SinTurns/SinCosTurns edge phases & Hadamard8Unscaled scalar parity.
        {
            const double edgePhases[] = { -0.0, 0.0, -0.25, 0.25, 0.5, -0.5, 0.75, 1.0e6 + 0.25, -2.0e6, dInf, -dInf, dNan };
            for (double a : edgePhases)
            {
                for (double b : edgePhases)
                {
                    const m::Double2 p = m::Double2::Of(a, b);
                    const m::Double2 s = m::SinTurns(p);
                    const m::Double2 c = m::CosTurns(p);
                    m::Double2 scS = m::Double2::Splat(0.0), scC = m::Double2::Splat(0.0);
                    m::SinCosTurns(p, scS, scC);
                    for (int k = 0; k < 2; ++k)
                    {
                        const double rs = m::SinTurns(p[k]);
                        const double rc = m::CosTurns(p[k]);
                        if (std::isnan(rs))
                            CHECK(std::isnan(s[k]) && std::isnan(scS[k]));
                        else
                            CHECK(m::BitsOf(s[k]) == m::BitsOf(rs) && m::BitsOf(scS[k]) == m::BitsOf(rs));
                        if (std::isnan(rc))
                            CHECK(std::isnan(c[k]) && std::isnan(scC[k]));
                        else
                            CHECK(m::BitsOf(c[k]) == m::BitsOf(rc) && m::BitsOf(scC[k]) == m::BitsOf(rc));
                    }
                }
            }

            const double in8[8] = { 1.25, -0.5, 0.125, -2.75, 3.5, 0.0, -1.0, 0.625 };
            m::Double2 p[4];
            for (int i = 0; i < 4; ++i)
                p[i] = m::Double2::Of(in8[i], in8[i + 4]);
            m::Hadamard8Unscaled(p[0], p[1], p[2], p[3]);
            // Exact scalar Sylvester H8 unscaled reference: H[r][c] = (-1)^parity(r & c).
            double ref8[8] {};
            for (int r = 0; r < 8; ++r)
            {
                for (int c = 0; c < 8; ++c)
                {
                    const int bits = r & c;
                    const bool negative = ((bits ^ (bits >> 1) ^ (bits >> 2)) & 1) != 0;
                    ref8[r] += negative ? -in8[c] : in8[c];
                }
            }
            for (int i = 0; i < 4; ++i)
            {
                CHECK(m::BitsOf(p[i][0]) == m::BitsOf(ref8[i]));
                CHECK(m::BitsOf(p[i][1]) == m::BitsOf(ref8[i + 4]));
            }
        }
    }
    CheckSignBalance();

    // 5. ThorpShuffle: bijection, exact inverse, mixing, and boundary guards.
    {
        for (int log2N : { 1, 2, 3, 4, 8, 10 })
        {
            const std::uint32_t n = 1u << log2N;
            const int passes = m::ThorpRecommendedPasses(log2N);
            const std::uint64_t seed = 0xfeedfacecafebeefull ^ static_cast<std::uint64_t>(log2N);
            std::vector<std::uint32_t> seen(n, 0u);
            for (std::uint32_t i = 0u; i < n; ++i)
            {
                const std::uint32_t j = m::ThorpPermuteIndex(i, log2N, passes, seed);
                CHECK(j < n);
                seen[j] += 1u;
                CHECK(m::ThorpInverseIndex(j, log2N, passes, seed) == i);
            }
            for (std::uint32_t count : seen)
                CHECK(count == 1u);

            // Bit-exact array shuffle + unshuffle.
            std::vector<float> src(n), dst(n), rec(n);
            for (std::uint32_t i = 0u; i < n; ++i)
                src[i] = static_cast<float>(i) * 0.125f - 3.5f;
            m::ThorpShuffle(src.data(), dst.data(), log2N, passes, seed);
            m::ThorpUnshuffle(dst.data(), rec.data(), log2N, passes, seed);
            for (std::uint32_t i = 0u; i < n; ++i)
                CHECK(m::BitsOf(rec[i]) == m::BitsOf(src[i]));

            // passes == 0 acts as identity (masked).
            CHECK(m::ThorpPermuteIndex(n + 1u, log2N, 0, seed) == 1u);
        }

        // Statistical mixing sanity: for N = 256 (d=8), passes = 32 moves >= 95% of items.
        std::uint32_t fixedPoints = 0u;
        for (std::uint32_t i = 0u; i < 256u; ++i)
        {
            if (m::ThorpPermuteIndex(i, 8, m::ThorpRecommendedPasses(8), 42ull) == i)
                ++fixedPoints;
        }
        CHECK(fixedPoints <= 12u);

        // Edge / alias / null guards must be safe no-ops.
        float buf[8] { 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f };
        m::ThorpShuffle(buf, buf, 3, 8, 1ull);
        m::ThorpUnshuffle(buf, buf, 3, 8, 1ull);
        m::ThorpShuffle<float>(nullptr, buf, 3, 8, 1ull);
        m::ThorpShuffle<float>(buf, nullptr, 3, 8, 1ull);
        m::ThorpShuffle(buf, buf + 4, 0, 8, 1ull);
        CHECK(buf[0] == 1.0f && buf[7] == 8.0f);
        CHECK(m::ThorpForwardPass(17u, 0, 0u, 1ull) == 17u);
        CHECK(m::ThorpInversePass(17u, 31, 0u, 1ull) == 17u);
    }

    // 6. UnitaryMixers: TaoCubic6, TaoCubic12, and 3-MUB unitary & unbiased properties.
    {
        auto checkUnitary6 = [](auto fn, auto adjFn, bool requireFlatModulus) {
            double maxGramErr = 0.0;
            double maxAdjErr = 0.0;
            const double expectedMag = 1.0 / std::sqrt(6.0);
            for (int col = 0; col < 6; ++col)
            {
                m::Double2 u[6] {};
                for (int k = 0; k < 6; ++k)
                    u[k] = m::Double2::Of(k == col ? 1.0 : 0.0, 0.0);
                fn(u);
                if (requireFlatModulus)
                {
                    for (int r = 0; r < 6; ++r)
                    {
                        const double mag = std::hypot(u[r][0], u[r][1]);
                        CHECK(std::abs(mag - expectedMag) < 1.0e-14);
                    }
                }
                for (int col2 = 0; col2 < 6; ++col2)
                {
                    m::Double2 v[6] {};
                    for (int k = 0; k < 6; ++k)
                        v[k] = m::Double2::Of(k == col2 ? 1.0 : 0.0, 0.0);
                    fn(v);
                    double re = 0.0, im = 0.0;
                    for (int r = 0; r < 6; ++r)
                    {
                        re += u[r][0] * v[r][0] + u[r][1] * v[r][1];
                        im += u[r][0] * v[r][1] - u[r][1] * v[r][0];
                    }
                    const double targetRe = (col == col2) ? 1.0 : 0.0;
                    maxGramErr = std::max(maxGramErr, std::hypot(re - targetRe, im));
                }
                adjFn(u);
                for (int r = 0; r < 6; ++r)
                {
                    const double target = (r == col) ? 1.0 : 0.0;
                    maxAdjErr = std::max(maxAdjErr, std::hypot(u[r][0] - target, u[r][1]));
                }
            }
            CHECK(maxGramErr < 1.0e-14);
            CHECK(maxAdjErr < 1.0e-14);
        };

        checkUnitary6([](m::Double2 (&z)[6]) { m::TaoCubic6(z); },
                      [](m::Double2 (&z)[6]) { m::TaoCubic6Adjoint(z); }, true);
        for (auto b : { m::Mub6Basis::Standard, m::Mub6Basis::Fourier, m::Mub6Basis::Quadratic })
        {
            checkUnitary6([b](m::Double2 (&z)[6]) { m::Mub6Transform(b, z); },
                          [b](m::Double2 (&z)[6]) { m::Mub6Adjoint(b, z); },
                          b != m::Mub6Basis::Standard);
        }

        // Verify pairwise mutual unbiasedness |<u_i, v_j>| == 1/sqrt(6) across distinct bases.
        const double mubMag = 1.0 / std::sqrt(6.0);
        const m::Mub6Basis bases[3] { m::Mub6Basis::Standard, m::Mub6Basis::Fourier, m::Mub6Basis::Quadratic };
        for (int a = 0; a < 3; ++a)
        {
            for (int b = a + 1; b < 3; ++b)
            {
                for (int col = 0; col < 6; ++col)
                {
                    m::Double2 z[6] {};
                    for (int k = 0; k < 6; ++k)
                        z[k] = m::Double2::Of(k == col ? 1.0 : 0.0, 0.0);
                    m::Mub6Transition(bases[a], bases[b], z);
                    for (int r = 0; r < 6; ++r)
                        CHECK(std::abs(std::hypot(z[r][0], z[r][1]) - mubMag) < 1.0e-14);
                }
            }
        }

        // TaoCubic12 real orthogonality + Complex overload parity.
        double x12[12] { 1.0, -0.5, 0.25, 0.75, -1.2, 0.3, 0.8, -0.9, 0.1, 0.2, -0.4, 0.6 };
        double orig12[12] {};
        double energyIn = 0.0;
        for (int i = 0; i < 12; ++i)
        {
            orig12[i] = x12[i];
            energyIn += x12[i] * x12[i];
        }
        m::TaoCubic12(x12);
        double energyOut = 0.0;
        for (double v : x12)
            energyOut += v * v;
        CHECK(std::abs(energyOut - energyIn) < 1.0e-13);
        m::TaoCubic12Adjoint(x12);
        for (int i = 0; i < 12; ++i)
            CHECK(std::abs(x12[i] - orig12[i]) < 1.0e-14);

        m::Complex cz[6];
        m::Double2 dz[6];
        for (int i = 0; i < 6; ++i)
        {
            cz[i] = m::Complex(orig12[2 * i], orig12[2 * i + 1]);
            dz[i] = m::Double2::Of(orig12[2 * i], orig12[2 * i + 1]);
        }
        m::TaoCubic6(cz);
        m::TaoCubic6(dz);
        for (int i = 0; i < 6; ++i)
            CHECK(std::abs(cz[i].re - dz[i][0]) < 1.0e-15 && std::abs(cz[i].im - dz[i][1]) < 1.0e-15);
    }

    // 7. ContractiveBalance: Crouzeix / Lyapunov balancing and adversarial rejection.
    {
        // Non-normal stable 3x3 Jordan-like upper triangular matrix: rho = 0.75, ||A||_2 > 2.5.
        const double a[9] {
            0.75, 2.20, 1.40,
            0.00, 0.75, 2.20,
            0.00, 0.00, 0.75
        };
        const double b[3] { 0.1, -0.3, 1.2 };
        const double c[3] { 1.0, 0.5, -0.25 };
        double s[9] {}, sInv[9] {}, aOut[9] {}, bOut[3] {}, cOut[3] {};
        m::ContractiveBalanceReport rep {};
        CHECK(m::ComputeContractiveBasis<4>(a, 3u, s, sInv, &rep));
        CHECK(rep.converged);
        CHECK(rep.originalSpectralNorm > 2.5);
        CHECK(rep.balancedSpectralNorm < 1.0);
        CHECK(m::ApplyStateSimilarity<4>(a, b, c, 3u, 1u, 1u, s, sInv, aOut, bOut, cOut));

        // Verify exact impulse-response invariance: C A^k B == C_tilde A_tilde^k B_tilde for k = 0..20.
        double xOrig[3] { b[0], b[1], b[2] };
        double xBal[3] { bOut[0], bOut[1], bOut[2] };
        for (int k = 0; k <= 20; ++k)
        {
            const double yOrig = c[0] * xOrig[0] + c[1] * xOrig[1] + c[2] * xOrig[2];
            const double yBal = cOut[0] * xBal[0] + cOut[1] * xBal[1] + cOut[2] * xBal[2];
            CHECK(std::abs(yOrig - yBal) < 1.0e-11);
            double nxOrig[3] {}, nxBal[3] {};
            for (int i = 0; i < 3; ++i)
            {
                for (int j = 0; j < 3; ++j)
                {
                    nxOrig[i] += a[i * 3 + j] * xOrig[j];
                    nxBal[i] += aOut[i * 3 + j] * xBal[j];
                }
            }
            for (int i = 0; i < 3; ++i)
            {
                xOrig[i] = nxOrig[i];
                xBal[i] = nxBal[i];
            }
        }

        // Numerical radius < 1 case: A = [0.2, 0.7; 0, 0.2] has w(A) = 0.2 + 0.35 = 0.55 < 1.
        const double wMat[4] { 0.2, 0.7, 0.0, 0.2 };
        double wS[4] {}, wSInv[4] {};
        m::ContractiveBalanceReport wRep {};
        CHECK(m::ComputeContractiveBasis<4>(wMat, 2u, wS, wSInv, &wRep));
        CHECK(wRep.numericalRadius > 0.54 && wRep.numericalRadius < 0.56);
        CHECK(wRep.balancedSpectralNorm < 1.0);
        CHECK(wRep.conditionNumber <= 2.01);

        // Adversarial failures must return false cleanly without corrupting outputs.
        const double unstable[4] { 1.05, 0.2, 0.0, 0.5 };
        CHECK(!m::ComputeContractiveBasis<4>(unstable, 2u, wS, wSInv, &wRep));
        CHECK(!wRep.converged);
        const double nanMat[4] { std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0, 0.5 };
        CHECK(!m::ComputeContractiveBasis<4>(nanMat, 2u, wS, wSInv, &wRep));
        CHECK(!m::ComputeContractiveBasis<4>(wMat, 0u, wS, wSInv, &wRep));
        CHECK(!m::ComputeContractiveBasis<4>(wMat, 5u, wS, wSInv, &wRep));

        // Independent power-iteration spectral-norm verifier across 6x6, 9x9, and 16x16 random matrices
        // (and 16x16 numerical radius 32x32 lift + extreme scale invariance).
        const auto powerSpectralNorm = [](const double* mat, std::size_t n) {
            double bestNorm = 0.0;
            std::uint64_t seed = 0x9e3779b97f4a7c15ULL ^ static_cast<std::uint64_t>(n);
            auto nextUnit = [&]() {
                seed ^= seed >> 12;
                seed ^= seed << 25;
                seed ^= seed >> 27;
                return static_cast<double>((seed * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0) * 2.0 - 1.0;
            };
            for (int trial = 0; trial < 4; ++trial)
            {
                std::vector<double> v(n, 0.0), y(n, 0.0), z(n, 0.0);
                double nrm = 0.0;
                for (std::size_t i = 0; i < n; ++i)
                {
                    v[i] = nextUnit();
                    nrm += v[i] * v[i];
                }
                nrm = std::sqrt(nrm);
                if (nrm == 0.0)
                    continue;
                for (std::size_t i = 0; i < n; ++i)
                    v[i] /= nrm;

                double sigma = 0.0;
                for (int iter = 0; iter < 500; ++iter)
                {
                    double ySq = 0.0;
                    for (std::size_t i = 0; i < n; ++i)
                    {
                        double sum = 0.0;
                        for (std::size_t j = 0; j < n; ++j)
                            sum += mat[i * n + j] * v[j];
                        y[i] = sum;
                        ySq += sum * sum;
                    }
                    sigma = std::sqrt(ySq);
                    double zSq = 0.0;
                    for (std::size_t j = 0; j < n; ++j)
                    {
                        double sum = 0.0;
                        for (std::size_t i = 0; i < n; ++i)
                            sum += mat[i * n + j] * y[i];
                        z[j] = sum;
                        zSq += sum * sum;
                    }
                    const double zNorm = std::sqrt(zSq);
                    if (zNorm == 0.0)
                    {
                        sigma = 0.0;
                        break;
                    }
                    for (std::size_t j = 0; j < n; ++j)
                        v[j] = z[j] / zNorm;
                }
                if (sigma > bestNorm)
                    bestNorm = sigma;
            }
            return bestNorm;
        };

        std::uint64_t matRng = 0x123456789abcdef0ULL;
        auto nextRand = [&]() {
            matRng = matRng * 6364136223846793005ULL + 1442695040888963407ULL;
            return static_cast<double>(static_cast<std::int64_t>(matRng >> 11)) * (1.0 / 4503599627370496.0);
        };
        for (const std::size_t dim : { std::size_t {6}, std::size_t {9}, std::size_t {16} })
        {
            for (int sample = 0; sample < 5; ++sample)
            {
                std::vector<double> mat(dim * dim, 0.0);
                for (std::size_t i = 0; i < dim; ++i)
                {
                    for (std::size_t j = 0; j < dim; ++j)
                    {
                        const double scale = (sample == 4 && j >= i) ? 2.5 : 0.7;
                        mat[i * dim + j] = scale * nextRand();
                    }
                }
                const double jacobiNorm = m::detail::SpectralNorm2<16>(mat.data(), dim);
                const double powerNorm = powerSpectralNorm(mat.data(), dim);
                CHECK(std::abs(jacobiNorm - powerNorm) <= 1.0e-10 * std::max(1.0, powerNorm));
            }
        }

        // Verify 16x16 numerical radius (32x32 symmetric lift) obeys 0.5*||A||_2 <= w(A) <= ||A||_2.
        std::vector<double> mat16(16 * 16, 0.0);
        for (std::size_t i = 0; i < 16; ++i)
        {
            mat16[i * 16 + i] = 0.35;
            if (i + 1 < 16)
                mat16[i * 16 + (i + 1)] = 0.6;
        }
        const double norm16 = m::detail::SpectralNorm2<16>(mat16.data(), 16);
        const double numRad16 = m::EstimateNumericalRadius<16>(mat16.data(), 16, 32);
        CHECK(numRad16 >= 0.5 * norm16 - 1.0e-12);
        CHECK(numRad16 <= norm16 + 1.0e-12);
        CHECK(numRad16 > 0.90 && numRad16 < 0.96);

        // Extreme scaling: 1e-200 and 1e200 symmetric matrices must not underflow/overflow SymmetricJacobiEigen.
        std::vector<double> tinySym(9 * 9, 0.0), hugeSym(9 * 9, 0.0);
        for (std::size_t i = 0; i < 9; ++i)
        {
            for (std::size_t j = i; j < 9; ++j)
            {
                const double v = 0.25 * nextRand();
                tinySym[i * 9 + j] = tinySym[j * 9 + i] = 1.0e-200 * v;
                hugeSym[i * 9 + j] = hugeSym[j * 9 + i] = 1.0e200 * v;
            }
        }
        std::array<double, 9> tinyEvals {}, hugeEvals {};
        std::array<double, 81> tinyEvecs {}, hugeEvecs {};
        std::vector<double> tinyCopy = tinySym, hugeCopy = hugeSym;
        CHECK(m::detail::SymmetricJacobiEigen<9>(tinyCopy.data(), 9, tinyEvals.data(), tinyEvecs.data()));
        CHECK(m::detail::SymmetricJacobiEigen<9>(hugeCopy.data(), 9, hugeEvals.data(), hugeEvecs.data()));
        double tinyMaxEig = 0.0, hugeMaxEig = 0.0;
        for (std::size_t i = 0; i < 9; ++i)
        {
            tinyMaxEig = std::max(tinyMaxEig, std::abs(tinyEvals[i]));
            hugeMaxEig = std::max(hugeMaxEig, std::abs(hugeEvals[i]));
        }
        std::vector<double> unitTiny(9 * 9, 0.0), unitHuge(9 * 9, 0.0);
        for (std::size_t i = 0; i < 81; ++i)
        {
            unitTiny[i] = tinySym[i] * 1.0e200;
            unitHuge[i] = hugeSym[i] * 1.0e-200;
        }
        const double tinyPower = 1.0e-200 * powerSpectralNorm(unitTiny.data(), 9);
        CHECK(std::abs(tinyMaxEig - tinyPower) <= 1.0e-10 * tinyPower);
        const double hugePower = 1.0e200 * powerSpectralNorm(unitHuge.data(), 9);
        CHECK(std::abs(hugeMaxEig - hugePower) <= 1.0e-10 * hugePower);
    }

    // PopCount32 / PopCount64 + PopCount*Portable + subnormal FastMath checks
    {
        auto brute32 = [](std::uint32_t v) {
            int c = 0;
            while (v != 0u) { c += static_cast<int>(v & 1u); v >>= 1; }
            return c;
        };
        auto brute64 = [](std::uint64_t v) {
            int c = 0;
            while (v != 0ull) { c += static_cast<int>(v & 1ull); v >>= 1; }
            return c;
        };

        const std::uint32_t edges32[] = {
            0u, 1u, 0x80000000u, 0xffffffffu, 0x55555555u, 0xaaaaaaaau, 0x0f0f0f0fu, 0x12345678u
        };
        for (std::uint32_t v : edges32)
        {
            const int expected = brute32(v);
            CHECK(m::PopCount32(v) == expected);
            CHECK(m::detail::PopCount32Portable(v) == expected);
        }

        const std::uint64_t edges64[] = {
            0ull, 1ull, 0x8000000000000000ull, 0xffffffffffffffffull,
            0x5555555555555555ull, 0xaaaaaaaaaaaaaaaaull, 0x0123456789abcdefull, 0xfedcba9876543210ull
        };
        for (std::uint64_t v : edges64)
        {
            const int expected = brute64(v);
            CHECK(m::PopCount64(v) == expected);
            CHECK(m::detail::PopCount64Portable(v) == expected);
        }

        std::uint64_t prng = 0x9e3779b97f4a7c15ull;
        for (int i = 0; i < 1000; ++i)
        {
            prng ^= prng >> 12;
            prng ^= prng << 25;
            prng ^= prng >> 27;
            const std::uint64_t w = prng * 0x2545F4914F6CDD1Dull;
            CHECK(m::PopCount64(w) == m::detail::PopCount64Portable(w));
            CHECK(m::PopCount64(w) == brute64(w));
            const std::uint32_t w32 = static_cast<std::uint32_t>(w ^ (w >> 32));
            CHECK(m::PopCount32(w32) == m::detail::PopCount32Portable(w32));
            CHECK(m::PopCount32(w32) == brute32(w32));
        }

        // Subnormal FastMath Log / Log2 / Exp verification
        for (double sd : { 1.0e-315, 5.0e-324, 1.0e-309 })
        {
            const double ld = m::Log(sd);
            const double l2d = m::Log2(sd);
            CHECK(std::isfinite(ld) && std::abs(ld - std::log(sd)) <= 1.0e-12 * std::abs(std::log(sd)));
            CHECK(std::isfinite(l2d) && std::abs(l2d - std::log2(sd)) <= 1.0e-12 * std::abs(std::log2(sd)));
        }
        for (float sf : { 1.0e-42f, 1.4e-45f, 5.0e-39f })
        {
            const float lf = m::Log(sf);
            const float l2f = m::Log2(sf);
            CHECK(std::isfinite(lf) && std::abs(lf - std::log(sf)) <= 1.0e-5f * std::abs(std::log(sf)));
            CHECK(std::isfinite(l2f) && std::abs(l2f - std::log2(sf)) <= 1.0e-5f * std::abs(std::log2(sf)));
        }
        CHECK(m::Exp(-750.0) == 0.0);
        CHECK(m::Exp(-110.0f) == 0.0f);
    }

    return protocodus::dsp::testing::Finish("ProtocodusDSP.Math");
}
