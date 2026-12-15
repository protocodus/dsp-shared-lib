#pragma once

// A junction diode's current and its slope, for a Newton solver.
//
// Shockley's law behind the bulk's series resistance R:
//
//   I R + n Vt log(1 + I / Is) = V
//
// with n Vt the emission voltage of all the junctions in series (a
// high-voltage rectifier stacks several). Setting w = R (I + Is) / (n Vt)
// transforms this to w + log(w) = (V + Is R) / (n Vt) + log(Is R / (n Vt)),
// solved analytically via Math/WrightOmega.h at setup and tabulated with its
// exact slope w / (R (1 + w)); beyond the table it continues as a straight
// line, which below it is the saturation current and above it the resistance's
// slope, to within what the caller's top allows.

#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/HermiteTable.h"
#include "ProtocodusDSP/Math/WrightOmega.h"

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
    // Rejects non-positive/non-finite diode parameters or invalid `from >= to` ranges.
    void Prepare(const DiodeParameters& p, double from, double to) noexcept
    {
        const double r = p.resistance, is = p.saturation, nvt = p.emission;
        if (!math::IsFinite(r) || !(r > 0.0)
            || !math::IsFinite(is) || !(is > 0.0)
            || !math::IsFinite(nvt) || !(nvt > 0.0)
            || !math::IsFinite(from) || !math::IsFinite(to) || !(from < to))
            return;
        const double span = to - from;
        if (!math::IsFinite(span) || !(span / 4096.0 > 0.0) || !math::IsFinite(4096.0 / span))
            return;
        const double ratio = is * r / nvt;
        const double nvtOverR = nvt / r;
        const double isR = is * r;
        if (!math::IsFinite(ratio) || !(ratio > 0.0) || !math::IsFinite(nvtOverR) || !math::IsFinite(isR))
            return;
        const double logIsROverNvt = math::Log(ratio);
        if (!math::IsFinite(logIsROverNvt))
            return;
        const double argLo = (from + isR) / nvt + logIsROverNvt;
        const double argHi = (to + isR) / nvt + logIsROverNvt;
        if (!math::IsFinite(argLo) || !math::IsFinite(argHi))
            return;
        const double wHi = math::WrightOmega(argHi);
        if (!math::IsFinite(wHi) || !math::IsFinite(nvtOverR * wHi - is))
            return;

        table.Build([&](double v) {
            if (v == 0.0)
                return Table::Sample {0.0, 1.0 / (r + nvt / is)};
            const double w = math::WrightOmega((v + isR) / nvt + logIsROverNvt);
            const double i = nvtOverR * w - is;
            const double slope = (w > 1.0 ? 1.0 / (1.0 + 1.0 / w) : w / (1.0 + w)) / r;
            return Table::Sample {i, slope};
        }, from, to);
        prepared_ = true;
    }

    bool IsPrepared() const noexcept { return prepared_; }

    DiodeCurrent Evaluate(double v) const noexcept
    {
        if (!prepared_ || !math::IsFinite(v))
            return {0.0, 0.0};
        const auto s = table.Evaluate(v);
        return {s.value, s.slope};
    }

    DiodeCurrentPair EvaluatePair(math::Double2 v) const noexcept
    {
        if (!prepared_)
            return {math::Double2::Splat(0.0), math::Double2::Splat(0.0)};
        if (!math::IsFinite(v[0]) || !math::IsFinite(v[1]))
        {
            const auto s0 = Evaluate(v[0]);
            const auto s1 = Evaluate(v[1]);
            return {math::Double2::Of(s0.current, s1.current), math::Double2::Of(s0.slope, s1.slope)};
        }
        const auto s = table.EvaluatePair(v);
        return {s.value, s.slope};
    }

private:
    using Table = math::HermiteTable<4096>;
    Table table;
    bool prepared_ = false;
};

} // namespace protocodus::dsp::semiconductors
