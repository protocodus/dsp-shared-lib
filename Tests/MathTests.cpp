// ProtocodusDSP.Math: each function in Math/ against the C library over its
// working range, with the error bound its header states.

#include "Check.h"

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"

#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>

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
double FastPow15(double x) { return m::Pow(x, 1.5); }

void Accuracy()
{
    CHECK(WorstError("Exp2", m::Exp2, LibExp2, {-60.0, 60.0, 400003}, 0.0, 4.5e-16) <= 4.5e-16);
    CHECK(WorstError("Exp", m::Exp, LibExp, {-700.0, 700.0, 400003}, 0.0, 1.0e-13) <= 1.0e-13);
    CHECK(WorstError("Exp", m::Exp, LibExp, {-2.0, 2.0, 400003}, 0.0, 1.0e-15) <= 1.0e-15);
    CHECK(WorstError("Log", m::Log, LibLog, {1.0e-6, 1.0e6, 400003}, 1.0e-300, 1.0e-15) <= 1.0e-15);
    CHECK(WorstError("Log", m::Log, LibLog, {0.5, 2.0, 400003}, 1.0e-300, 1.0e-15) <= 1.0e-15);
    CHECK(WorstError("Log2", m::Log2, LibLog2, {1.0e-6, 1.0e6, 400003}, 1.0e-300, 1.0e-15) <= 1.0e-15);
    CHECK(WorstError("Log1p", m::Log1p, LibLog1p, {-0.9, 4.0, 400003}, 1.0e-300, 1.0e-15) <= 1.0e-15);
    CHECK(WorstError("Log1p", m::Log1p, LibLog1p, {-1.0e-9, 1.0e-9, 4003}, 1.0e-300, 1.0e-15) <= 1.0e-15);
    CHECK(WorstError("Pow^1.5", FastPow15, LibPow15, {1.0e-3, 1.0e3, 400003}, 1.0e-300, 4.0e-15) <= 4.0e-15);
    // Softplus's error is Exp's at -|x|, which grows with |x|.
    CHECK(WorstError("Softplus", m::Softplus, LibSoftplus, {-60.0, 60.0, 400003}, 1.0e-300, 1.0e-14) <= 1.0e-14);
    CHECK(WorstError("Tanh", m::Tanh, LibTanh, {-25.0, 25.0, 400003}, 1.0e-300, 4.5e-16) <= 4.5e-16);
    CHECK(WorstError("TanhFast", m::TanhFast, LibTanh, {-25.0, 25.0, 400003}, 1.0, 4.31e-7) <= 4.31e-7);
    CHECK(WorstError("Atan", m::Atan, LibAtan, {-50.0, 50.0, 400003}, 1.0e-300, 4.5e-16) <= 4.5e-16);
}

void EdgeCases()
{
    const double inf = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    CHECK(m::Exp2(-2000.0) == 0.0);
    CHECK(m::Exp2(2000.0) == inf);
    CHECK(m::Exp2(0.0) == 1.0);
    CHECK(m::Exp2(10.0) == 1024.0);
    CHECK(std::isnan(m::Exp2(nan)));
    CHECK(m::Log(0.0) == -inf);
    CHECK(std::isnan(m::Log(-1.0)));
    CHECK(m::Log(inf) == inf);
    CHECK(m::Log(1.0) == 0.0);
    CHECK(std::fabs(m::Log(4.9e-320) - std::log(4.9e-320)) < 1.0e-12); // subnormal
    CHECK(m::Log2(8.0) == 3.0);
    CHECK(m::Log1p(0.0) == 0.0);
    CHECK(m::Log1p(1.0e-300) == 1.0e-300);
    CHECK(m::Pow(0.0, 2.0) == 0.0);
    CHECK(m::Tanh(0.0) == 0.0);
    CHECK(m::Tanh(30.0) == 1.0 && m::Tanh(-30.0) == -1.0);
    CHECK(m::TanhFast(0.0) == 0.0);
    CHECK(std::fabs(m::Atan(inf) - m::kHalfPi) < 1.0e-16);
    CHECK(m::Softplus(-800.0) == 0.0 && m::Softplus(800.0) == 800.0);
    CHECK(std::fabs(m::DecibelsToGain(-6.0205999132796239) - 0.5) < 1.0e-15);
    CHECK(std::fabs(m::GainToDecibels(10.0) - 20.0) < 1.0e-13);
}

void Builtins()
{
    CHECK(m::FloorToInt(-1.5) == -2 && m::FloorToInt(-1.0) == -1 && m::FloorToInt(1.5) == 1);
    CHECK(m::RoundToInt(2.5) == 3 && m::RoundToInt(-2.5) == -3 && m::RoundToInt(0.49) == 0);
    CHECK(m::PowerOfTwo(-1022) == std::ldexp(1.0, -1022) && m::PowerOfTwo(1023) == std::ldexp(1.0, 1023));
    CHECK(m::Sqrt(2.0) == std::sqrt(2.0) && m::Abs(-3.0f) == 3.0f);
    CHECK(m::DoubleFromBits(m::BitsOf(1.25)) == 1.25);
    CHECK(m::Clamp(5, 0, 3) == 3 && m::Min(2.0, 1.0) == 1.0);
}

} // namespace

int main()
{
    Accuracy();
    EdgeCases();
    Builtins();
    return protocodus::dsp::testing::Finish("ProtocodusDSP.Math");
}
