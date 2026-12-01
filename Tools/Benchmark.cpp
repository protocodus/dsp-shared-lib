// Nanoseconds per call of each Math/ function against the C library's, on
// arguments in the range the function is used over, and of Random against
// the forms the products carried. A development-machine figure for choosing
// between implementations, never a pass or fail.

#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Random.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace m = protocodus::dsp::math;

namespace {

volatile double sink = 0.0;

template <typename F>
double NanosecondsPerCall(F f, const std::vector<double>& arguments)
{
    double best = 1.0e30;
    for (int round = 0; round < 7; ++round)
    {
        const auto start = std::chrono::steady_clock::now();
        double sum = 0.0;
        for (double x : arguments)
            sum += f(x);
        const auto stop = std::chrono::steady_clock::now();
        sink = sink + sum;
        const double ns = std::chrono::duration<double, std::nano>(stop - start).count() / arguments.size();
        best = ns < best ? ns : best;
    }
    return best;
}

std::vector<double> Range(double from, double to)
{
    std::vector<double> v(1 << 20);
    for (std::size_t i = 0; i < v.size(); ++i)
        v[i] = from + (to - from) * static_cast<double>((i * 2654435761u) % v.size()) / v.size();
    return v;
}

template <typename Fast, typename Lib>
void Row(const char* name, Fast fast, Lib lib, double from, double to)
{
    const auto arguments = Range(from, to);
    const double a = NanosecondsPerCall(fast, arguments);
    const double b = NanosecondsPerCall(lib, arguments);
    std::printf("%-13s %7.2f ns   libm %7.2f ns   %5.2fx\n", name, a, b, b / a);
}

template <typename Ours, typename Theirs>
void Versus(const char* name, Ours ours, const char* theirName, Theirs theirs)
{
    const auto arguments = Range(0.0, 1.0);
    const double a = NanosecondsPerCall([&](double) { return ours(); }, arguments);
    const double b = NanosecondsPerCall([&](double) { return theirs(); }, arguments);
    std::printf("%-13s %7.2f ns   %s %7.2f ns   %5.2fx\n", name, a, theirName, b, b / a);
}

} // namespace

int main()
{
    Row("Exp2", [](double x) { return m::Exp2(x); }, [](double x) { return std::exp2(x); }, -20.0, 20.0);
    Row("Exp", [](double x) { return m::Exp(x); }, [](double x) { return std::exp(x); }, -20.0, 20.0);
    Row("Log", [](double x) { return m::Log(x); }, [](double x) { return std::log(x); }, 1.0e-3, 1.0e3);
    Row("Log2", [](double x) { return m::Log2(x); }, [](double x) { return std::log2(x); }, 1.0e-3, 1.0e3);
    Row("Log1p", [](double x) { return m::Log1p(x); }, [](double x) { return std::log1p(x); }, -0.5, 4.0);
    Row("Pow", [](double x) { return m::Pow(x, 1.4); }, [](double x) { return std::pow(x, 1.4); }, 1.0e-3, 1.0e3);
    Row("Softplus", [](double x) { return m::Softplus(x); },
        [](double x) { return x > 0 ? x + std::log1p(std::exp(-x)) : std::log1p(std::exp(x)); }, -20.0, 20.0);
    Row("Tanh", [](double x) { return m::Tanh(x); }, [](double x) { return std::tanh(x); }, -4.0, 4.0);
    Row("TanhFast", [](double x) { return m::TanhFast(x); }, [](double x) { return std::tanh(x); }, -4.0, 4.0);
    Row("Atan", [](double x) { return m::Atan(x); }, [](double x) { return std::atan(x); }, -10.0, 10.0);
    Row("Sin", [](double x) { return m::Sin(x); }, [](double x) { return std::sin(x); }, -10.0, 10.0);
    Row("Cos", [](double x) { return m::Cos(x); }, [](double x) { return std::cos(x); }, -10.0, 10.0);
    Row("SinTurns", [](double p) { return m::SinTurns(p); }, [](double p) { return std::sin(m::kTwoPi * p); }, 0.0, 1.0);
    Row("SinTurnsFast", [](double p) { return m::SinTurnsFast(p); }, [](double p) { return std::sin(m::kTwoPi * p); }, 0.0, 1.0);
    Row("Tan", [](double x) { return m::Tan(x); }, [](double x) { return std::tan(x); }, 0.0, 0.7);

    m::Random random(1);
    std::uint32_t xorshift = 1;
    Versus("Bipolar", [&] { return random.Bipolar(); }, "xorshift32", [&] {
        xorshift ^= xorshift << 13;
        xorshift ^= xorshift >> 17;
        xorshift ^= xorshift << 5;
        return xorshift * (2.0 / 4294967296.0) - 1.0;
    });
    Versus("Gaussian", [&] { return random.Gaussian(); }, "Box-Muller", [&] {
        const double radius = std::sqrt(-2.0 * std::log(random.Uniform()));
        return radius * std::cos(m::kTwoPi * random.Uniform());
    });
    return 0;
}
