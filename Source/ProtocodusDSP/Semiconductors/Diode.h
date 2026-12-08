#pragma once

// A junction diode's current and its slope, for a Newton solver.
//
// Shockley's law behind the bulk's series resistance R:
//
//   I R + n Vt log(1 + I / Is) = V
//
// with n Vt the emission voltage of all the junctions in series (a
// high-voltage rectifier stacks several). The left side rises with I, so
// I(V) is solved by bisection at setup and tabulated with its slope; beyond
// the table it continues as a straight line, which below it is the
// saturation current and above it the resistance's slope, to within what
// the caller's top allows.

#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/HermiteTable.h"

namespace protocodus::dsp::semiconductors {

struct DiodeParameters
{
    double saturation; // Is, amps
    double emission;   // n Vt, volts
    double resistance; // R, ohms
};

// R3000, a 3 kV 200 mA rectifier: MCC's R3000FGP sheet (rev. 3-2, 2020),
// Fig. 3, typical at 25 C: 10 mA at 1.36 V, 100 mA at 1.62 V and 1 A at
// 2.06 V (spec, read from the graph). The three points fix the three
// parameters: n Vt 0.104 V, four junctions' worth, R 0.22 ohm, Is 21 nA.
constexpr DiodeParameters kR3000 {2.1e-8, 0.104, 0.22};

// 1N4148, the small-signal silicon diode: the SPICE model NXP publishes,
// IS 2.52 nA, N 1.752, RS 0.568 ohm (reported), at 25 C (Vt 25.69 mV). It
// stands in for the forward junction of a small zener, whose sheets give
// only a maximum forward drop (sibling: the same small silicon junction).
constexpr DiodeParameters k1N4148 {2.52e-9, 1.752 * 0.025693, 0.568};

struct DiodeCurrent
{
    double current = 0.0, slope = 0.0;
};

struct DiodeCurrentPair
{
    math::Double2 current {}, slope {};
};

class DiodeModel
{
public:
    // Tabulates the law from `from` volts, well below the knee, to `to`.
    void Prepare(const DiodeParameters& p, double from, double to) noexcept
    {
        table.Build([&](double v) {
            const double r = p.resistance, is = p.saturation;
            double lo = v < 0.0 ? -is : 0.0, hi = v < 0.0 ? 0.0 : v / r;
            for (int n = 0; n < 100; ++n)
            {
                const double mid = 0.5 * (lo + hi);
                (mid * r + p.emission * math::Log1p(mid / is) > v ? hi : lo) = mid;
            }
            const double i = 0.5 * (lo + hi);
            return Table::Sample {i, 1.0 / (r + p.emission / (is + i))};
        }, from, to);
    }

    DiodeCurrent Evaluate(double v) const noexcept
    {
        const auto s = table.Evaluate(v);
        return {s.value, s.slope};
    }

    DiodeCurrentPair EvaluatePair(math::Double2 v) const noexcept
    {
        const auto s = table.EvaluatePair(v);
        return {s.value, s.slope};
    }

private:
    using Table = math::HermiteTable<4096>;
    Table table;
};

} // namespace protocodus::dsp::semiconductors
