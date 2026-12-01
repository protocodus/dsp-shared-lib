// ProtocodusDSP.Math: each function in Math/ against the C library over its
// working range, with the error bound its header states.

#include "Check.h"

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/ConstexprMath.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Random.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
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
double LibSin(double x) { return std::sin(x); }
double LibCos(double x) { return std::cos(x); }
double LibTan(double x) { return std::tan(x); }
// In long double, so that 2 pi p's rounding stays below the bounds.
double LibSinTurns(double p) { return static_cast<double>(std::sin(6.283185307179586476925286766559L * p)); }
double LibCosTurns(double p) { return static_cast<double>(std::cos(6.283185307179586476925286766559L * p)); }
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
    CHECK(WorstError("TanhFast", m::TanhFast, LibTanh, {-25.0, 25.0, 400003}, 1.0, 4.31e-7) <= 4.31e-7);
    CHECK(WorstError("TanhFast", m::TanhFast, LibTanh, {1.0, 20.0, 400003}, 1.0, 1.2e-8) <= 1.2e-8); // the Hermite tail
    CHECK(WorstError("Sin", m::Sin, LibSin, {-10.0, 10.0, 400003}, 1.0e-300, 3.0e-16) <= 3.0e-16);
    CHECK(WorstError("Sin", m::Sin, LibSin, {-1.0e6, 1.0e6, 400003}, 1.0e-300, 3.0e-16) <= 3.0e-16);
    CHECK(WorstError("Cos", m::Cos, LibCos, {-10.0, 10.0, 400003}, 1.0e-300, 3.0e-16) <= 3.0e-16);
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
    CHECK(m::Tanh(0.0) == 0.0);
    CHECK(m::TanhFast(19.0) == 1.0 && m::TanhFast(-1.0e300) == -1.0 && std::isnan(m::TanhFast(nan)));
    CHECK(m::Sin(0.0) == 0.0 && std::signbit(m::Sin(-0.0)) && m::Cos(0.0) == 1.0 && std::isnan(m::Sin(inf)));
    CHECK(m::SinTurns(0.25) == 1.0 && m::SinTurns(0.5) == 0.0 && m::CosTurns(0.5) == -1.0 && m::CosTurns(1.0) == 1.0);
    CHECK(m::SinTurns(1.0e6 + 0.25) == 1.0); // whole turns split off exactly
    CHECK(m::Tan(0.0) == 0.0 && std::fabs(m::Tan(1.5) / std::tan(1.5) - 1.0) < 1.0e-15);
    CHECK(m::Tanh(30.0) == 1.0 && m::Tanh(-30.0) == -1.0);
    CHECK(m::TanhFast(0.0) == 0.0);
    CHECK(std::fabs(m::Atan(inf) - m::kHalfPi) < 1.0e-16);
    CHECK(m::Softplus(-800.0) == 0.0 && m::Softplus(800.0) == 800.0);
    CHECK(std::fabs(m::DecibelsToGain(-6.0205999132796239) - 0.5) < 1.0e-15);
    CHECK(std::fabs(m::GainToDecibels(10.0) - 20.0) < 1.0e-13);
}

bool SameBits(double a, double b) { return (a != a && b != b) || m::BitsOf(a) == m::BitsOf(b); }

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
    Rounding();
    ConstexprMaths();
    Randomness();
    Builtins();
    return protocodus::dsp::testing::Finish("ProtocodusDSP.Math");
}
