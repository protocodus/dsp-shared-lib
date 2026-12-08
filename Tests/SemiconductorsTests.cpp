// ProtocodusDSP.Semiconductors: the diode's table against its own law solved
// independently by Newton's method, and the R3000 against its maker's curve.

#include "Check.h"

#include "ProtocodusDSP/Semiconductors/Diode.h"

#include <cmath>
#include <cstdio>

using namespace protocodus::dsp;
using semiconductors::DiodeModel;
using semiconductors::DiodeParameters;

namespace {

// I R + n Vt log(1 + I / Is) = V, by Newton's method on V(I) from below,
// where the left side is convex in log space: from -Is up for a reverse
// voltage, from the resistor's line down for a forward one.
double Current(const DiodeParameters& p, double v)
{
    if (v <= 0.0)
        return -p.saturation * -std::expm1(v / p.emission); // I R is under a picovolt here
    double i = v / p.resistance;
    for (int n = 0; n < 200; ++n)
        i -= (i * p.resistance + p.emission * std::log1p(i / p.saturation) - v) /
             (p.resistance + p.emission / (p.saturation + i));
    return i;
}

// Within 1e-6 of the law across the table (relative, with a floor at the
// saturation current), and on the straight-line ends a current that never
// runs against the voltage: a diode is passive.
void TableFollowsTheLaw()
{
    const DiodeParameters& p = semiconductors::kR3000;
    DiodeModel model;
    model.Prepare(p, -4.0, 4.0);
    double worst = 0.0, worstSlope = 0.0;
    for (int n = 0; n <= 80000; ++n)
    {
        const double v = -4.0 + 8.0 * n / 80000.0;
        const auto got = model.Evaluate(v);
        const double exact = Current(p, v);
        worst = std::fmax(worst, std::fabs(got.current - exact) / std::fmax(std::fabs(exact), p.saturation));
        const double h = 1.0e-6;
        const double slope = (Current(p, v + h) - Current(p, v - h)) / (2.0 * h);
        worstSlope = std::fmax(worstSlope, std::fabs(got.slope - slope) / std::fmax(slope, 1.0e-9));
    }
    bool passive = true;
    for (double v : {-3000.0, -100.0, -4.5, 4.5, 10.0, 100.0})
    {
        const auto got = model.Evaluate(v);
        passive = passive && got.current * v >= 0.0 && got.slope >= 0.0;
    }
    std::printf("Diode table: worst %.3g of the law (relative, Is floor), slope %.3g; passive on its ends %s\n", worst,
                worstSlope, passive ? "yes" : "no");
    CHECK(worst < 1.0e-6);
    CHECK(worstSlope < 1.0e-4);
    CHECK(passive);
}

// MCC's R3000FGP sheet (rev. 3-2, 2020), Fig. 3, typical at 25 C: 10 mA at
// 1.36 V, 100 mA at 1.62 V and 1 A at 2.06 V. Read from a log graph, so
// held to 5 % in current, about 15 mV.
void R3000MeetsItsCurve()
{
    DiodeModel model;
    model.Prepare(semiconductors::kR3000, -4.0, 4.0);
    struct Point
    {
        double volts, amps;
    };
    double worst = 0.0;
    for (const Point point : {Point {1.36, 0.01}, Point {1.62, 0.1}, Point {2.06, 1.0}})
    {
        const double got = model.Evaluate(point.volts).current;
        std::printf("R3000 at %.2f V: %.4g A (sheet %g A)\n", point.volts, got, point.amps);
        worst = std::fmax(worst, std::fabs(got / point.amps - 1.0));
    }
    CHECK(worst < 0.05);
}

void EvaluatePairMatchesScalar()
{
    DiodeModel model;
    model.Prepare(semiconductors::k1N4148, -1.0, 10.0);
    for (int i = -20; i <= 110; ++i)
    {
        const double v0 = i * 0.11, v1 = (110 - i) * 0.11;
        const auto s0 = model.Evaluate(v0), s1 = model.Evaluate(v1);
        const auto pair = model.EvaluatePair(math::Double2::Of(v0, v1));
        CHECK(math::BitsOf(pair.current[0]) == math::BitsOf(s0.current));
        CHECK(math::BitsOf(pair.current[1]) == math::BitsOf(s1.current));
        CHECK(math::BitsOf(pair.slope[0]) == math::BitsOf(s0.slope));
        CHECK(math::BitsOf(pair.slope[1]) == math::BitsOf(s1.slope));
    }
}

} // namespace

int main()
{
    TableFollowsTheLaw();
    R3000MeetsItsCurve();
    EvaluatePairMatchesScalar();
    return protocodus::dsp::testing::Finish("ProtocodusDSP.Semiconductors");
}
