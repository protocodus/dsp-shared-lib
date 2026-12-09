#pragma once

// A beam tetrode's or pentode's plate, screen and control-grid currents,
// with the slopes a Newton solver needs.
//
// Koren, "Improved VT models for Spice simulations" (1996, 2003), the
// pentode model:
//
//   E1  = (Vg2k / Kp) log(1 + exp(Kp (1/mu + Vg1k / Vg2k)))
//   Ip  = 2 E1^Ex / Kg1 atan(Vpk / Kvb)
//   Ig2 = (Vg2k / mu + Vg1k)^Ex / Kg2
//
// and Koren's grid diode for control-grid current: 1 nA saturation current
// behind RGI = 1 kohm (his model DX and resistor R1). E1 / Vg2k is a
// function of Vg1k / Vg2k alone, and the grid diode of Vg1k alone, so a
// PentodeModel tabulates both at setup; a sample costs two table reads, two
// powers and an arctangent. The screen law is computed, not tabulated: its
// curvature is unbounded where the screen current starts, which no table
// of cubics follows.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/HermiteTable.h"
#include "ProtocodusDSP/Math/Simd.h"
#include "ProtocodusDSP/Semiconductors/Diode.h"

namespace protocodus::dsp::tubes {

struct PentodeParameters
{
    double mu, ex, kg1, kg2, kp, kvb;
    double gridResistance;   // RGI, ohms
    double cg1k, cpg1, cpk;  // interelectrode capacitances, farads
};

// Reported: Koren's tube library, as it is widely reproduced (the 6550 is
// also on his page). Capacitances: the 6L6GC's are SED's (Svetlana's) data
// sheet, grid No. 1 to the other electrodes 10 pF, to the plate 0.6 pF, and
// plate to the others 6.5 pF (spec); the EL34's are Philips' data sheet
// (spec); the 6550's are Koren's (reported).
constexpr PentodeParameters k6L6GC {8.7, 1.35, 1460.0, 4500.0, 48.0, 12.0, 1000.0, 10e-12, 0.6e-12, 6.5e-12};
constexpr PentodeParameters kEL34 {11.0, 1.35, 650.0, 4200.0, 60.0, 24.0, 1000.0, 15.2e-12, 1.1e-12, 8.4e-12};
constexpr PentodeParameters k6550 {7.9, 1.35, 890.0, 4200.0, 60.0, 24.0, 1000.0, 14e-12, 0.85e-12, 12e-12};

// `count` identical tubes wired in parallel, as one: the plate and screen
// currents scale with the count (Kg1 and Kg2 fall by it), the grid
// resistance falls by it and the capacitances add. Their grid diodes'
// saturation currents would add too, which moves the knee by Vt ln(count),
// 18 mV for a pair: left out.
constexpr PentodeParameters InParallel(PentodeParameters p, int count) noexcept
{
    p.kg1 /= count;
    p.kg2 /= count;
    p.gridResistance /= count;
    p.cg1k *= count;
    p.cpg1 *= count;
    p.cpk *= count;
    return p;
}

struct PentodeCurrents
{
    double plate = 0.0, screen = 0.0, grid = 0.0;
    double plateByGrid = 0.0, plateByPlate = 0.0, plateByScreen = 0.0;
    double screenByGrid = 0.0, screenByScreen = 0.0;
    double gridByGrid = 0.0;
};

struct PentodeCurrentsPair
{
    math::Double2 plate {}, screen {}, grid {};
    math::Double2 plateByGrid {}, plateByPlate {}, plateByScreen {};
    math::Double2 screenByGrid {}, screenByScreen {};
    math::Double2 gridByGrid {};
};

class PentodeModel
{
public:
    void Prepare(const PentodeParameters& p) noexcept
    {
        parameters = p;
        invMu = 1.0 / p.mu;
        invKvb = 1.0 / p.kvb;
        twoOverKg1 = 2.0 / p.kg1;
        invKg2 = 1.0 / p.kg2;
        // h(t) = softplus(Kp (1/mu + t))/Kp for t = Vg1k / Vg2k, then h^Ex.
        drive.Build([&](double t) {
            const double a = p.kp * (1.0 / p.mu + t);
            const double h = math::Softplus(a) / p.kp;
            if (h <= 0.0)
                return Table::Sample {0.0, 0.0};
            const double sigmoid = 1.0 / (1.0 + math::Exp(-a));
            const double value = math::Pow(h, p.ex);
            return Table::Sample {value, p.ex * value / h * sigmoid};
        }, -0.6, 0.3);
        // The grid diode: below -1 V the current is -Is; above 16 V, more
        // than a power stage's grid reaches through its stopper, it is a
        // straight line of slope 1/R to within 1e-4.
        grid.Prepare({kGridSaturation, kThermalVoltage, p.gridResistance}, -1.0, 16.0);
        screenPowTable.Build([&](double v) {
            const double y = math::Pow(v, p.ex);
            return Table256::Sample {y, p.ex * y / v};
        }, 1.0, 750.0);
        atanTable.Build([](double w) {
            if (w >= 1.0)
                return Table256::Sample {math::kHalfPi, 1.0};
            const double omw = 1.0 - w;
            const double u = w / omw;
            return Table256::Sample {math::Atan(u), 1.0 / (omw * omw + w * w)};
        }, 0.0, 1.0);
        mantissaPowTable.Build([&](double m) {
            const double y = math::Pow(m, p.ex);
            return Table256::Sample {y, p.ex * y / m};
        }, 1.0, 2.0);
        for (int k = 0; k < 64; ++k)
            exp2PowTable[k] = math::Exp2(static_cast<double>(k - 40) * p.ex);
    }

    // Vg2k is the screen's voltage over the cathode, at least a few volts.
    PentodeCurrents Evaluate(double vg1k, double vpk, double vg2k) const noexcept
    {
        const double screenVolts = math::Max(vg2k, 1.0);
        const double z = screenVolts * invMu + vg1k;
        const double screenPower = vpk > 0.0 ? FastScreenPow(screenVolts) : 0.0;
        const double zPower = z > 0.0 ? FastZPow(z) : 0.0;
        // A plate below its cathode collects no electrons. Koren fitted the
        // arctangent to plates above it; below, it would run the current
        // backwards and make the tube a source of power.
        PentodeCurrents out;
        if (vpk > 0.0)
            EvaluatePlate(vg1k, vpk, screenVolts, screenPower, out);
        if (z > 0.0)
            EvaluateScreen(z, zPower, out);
        const auto g = grid.Evaluate(vg1k);
        out.grid = g.current;
        out.gridByGrid = g.slope;
        return out;
    }

    PentodeCurrentsPair EvaluatePair(math::Double2 vg1k, math::Double2 vpk, math::Double2 vg2k) const noexcept
    {
        const PentodeParameters& p = parameters;
        const math::Double2 screenVolts = math::Max(vg2k, math::Double2::Splat(1.0));
        PentodeCurrentsPair out;
        if (vpk[0] > 0.0 && vpk[1] > 0.0)
        {
            const math::Double2 invScreen = 1.0 / screenVolts;
            const math::Double2 t = vg1k * invScreen;
            const auto h = drive.EvaluatePair(t);
            const math::Double2 screenPower = FastScreenPowPair(screenVolts);
            const math::Double2 e1Power = math::Max(h.value, math::Double2::Splat(0.0)) * screenPower;
            const math::Double2 u = vpk * invKvb;
            const math::Double2 w = u / (math::Double2::Splat(1.0) + u);
            const math::Double2 angle = atanTable.EvaluatePair(w).value;
            const math::Double2 angleSlope = invKvb / math::MulAdd(math::Double2::Splat(1.0), u, u);
            const math::Double2 scale = twoOverKg1 * e1Power;
            out.plate = scale * angle;
            out.plateByPlate = scale * angleSlope;
            const math::Double2 byGrid = screenPower * h.slope * invScreen;
            const math::Double2 byScreen = math::MulAdd(-(byGrid * t), p.ex * e1Power, invScreen);
            const math::Double2 twoOverKg1Angle = twoOverKg1 * angle;
            out.plateByGrid = twoOverKg1Angle * byGrid;
            out.plateByScreen = twoOverKg1Angle * byScreen;
        }
        else
        {
            for (int lane = 0; lane < 2; ++lane)
                if (vpk[lane] > 0.0)
                {
                    PentodeCurrents s;
                    EvaluatePlate(vg1k[lane], vpk[lane], screenVolts[lane], FastScreenPow(screenVolts[lane]), s);
                    out.plate.v[lane] = s.plate;
                    out.plateByGrid.v[lane] = s.plateByGrid;
                    out.plateByPlate.v[lane] = s.plateByPlate;
                    out.plateByScreen.v[lane] = s.plateByScreen;
                }
        }

        const math::Double2 z = math::MulAdd(vg1k, screenVolts, math::Double2::Splat(invMu));
        if (z[0] > 0.0 && z[1] > 0.0)
        {
            const math::Double2 zPower = FastZPowPair(z);
            out.screen = zPower * invKg2;
            out.screenByGrid = p.ex * out.screen / z;
            out.screenByScreen = out.screenByGrid * invMu;
        }
        else
        {
            for (int lane = 0; lane < 2; ++lane)
                if (z[lane] > 0.0)
                {
                    PentodeCurrents s;
                    EvaluateScreen(z[lane], FastZPow(z[lane]), s);
                    out.screen.v[lane] = s.screen;
                    out.screenByGrid.v[lane] = s.screenByGrid;
                    out.screenByScreen.v[lane] = s.screenByScreen;
                }
        }

        const auto g = grid.EvaluatePair(vg1k);
        out.grid = g.current;
        out.gridByGrid = g.slope;
        return out;
    }

    const PentodeParameters& Parameters() const noexcept { return parameters; }
    const semiconductors::DiodeModel& GridDiode() const noexcept { return grid; }

private:
    void EvaluatePlate(double vg1k, double vpk, double screenVolts, double screenPower,
                       PentodeCurrents& out) const noexcept
    {
        const PentodeParameters& p = parameters;
        const double invScreen = 1.0 / screenVolts;
        const double t = vg1k * invScreen;
        const auto h = drive.Evaluate(t);
        const double e1Power = math::Max(h.value, 0.0) * screenPower; // E1^Ex
        const double u = vpk * invKvb;
        const double angle = atanTable.Value(u / (1.0 + u));
        const double angleSlope = invKvb / (1.0 + u * u);
        const double scale = twoOverKg1 * e1Power;
        out.plate = scale * angle;
        out.plateByPlate = scale * angleSlope;
        // dE1^Ex/dVg1k = Vg2k^Ex h'(t) / Vg2k; dE1^Ex/dVg2k = Ex E1^Ex / Vg2k - Vg2k^Ex h'(t) t / Vg2k
        const double byGrid = screenPower * h.slope * invScreen;
        const double byScreen = p.ex * e1Power * invScreen - byGrid * t;
        const double twoOverKg1Angle = twoOverKg1 * angle;
        out.plateByGrid = twoOverKg1Angle * byGrid;
        out.plateByScreen = twoOverKg1Angle * byScreen;
    }

    double FastScreenPow(double screenVolts) const noexcept
    {
        if (screenVolts <= 750.0)
            return screenPowTable.Value(screenVolts);
        return math::Exp(parameters.ex * math::Log(screenVolts));
    }

    math::Double2 FastScreenPowPair(math::Double2 screenVolts) const noexcept
    {
        if (screenVolts[0] <= 750.0 && screenVolts[1] <= 750.0)
            return screenPowTable.EvaluatePair(screenVolts).value;
        return math::Double2::Of(FastScreenPow(screenVolts[0]), FastScreenPow(screenVolts[1]));
    }

    double FastZPow(double z) const noexcept
    {
        const std::uint64_t bits = math::BitsOf(z);
        const int idx = static_cast<int>((bits >> 52) & 0x7ffu) - 1023 + 40;
        if (static_cast<unsigned>(idx) < 64u)
        {
            const double mantissa = math::DoubleFromBits((bits & 0x000fffffffffffffull) | 0x3ff0000000000000ull);
            return exp2PowTable[idx] * mantissaPowTable.Value(mantissa);
        }
        return math::Exp(parameters.ex * math::Log(z));
    }

    math::Double2 FastZPowPair(math::Double2 z) const noexcept
    {
        const std::uint64_t b0 = math::BitsOf(z[0]);
        const std::uint64_t b1 = math::BitsOf(z[1]);
        const int i0 = static_cast<int>((b0 >> 52) & 0x7ffu) - 1023 + 40;
        const int i1 = static_cast<int>((b1 >> 52) & 0x7ffu) - 1023 + 40;
        if (static_cast<unsigned>(i0) < 64u && static_cast<unsigned>(i1) < 64u)
        {
            const double m0 = math::DoubleFromBits((b0 & 0x000fffffffffffffull) | 0x3ff0000000000000ull);
            const double m1 = math::DoubleFromBits((b1 & 0x000fffffffffffffull) | 0x3ff0000000000000ull);
            const auto mp = mantissaPowTable.EvaluatePair(math::Double2::Of(m0, m1));
            return math::Double2::Of(exp2PowTable[i0], exp2PowTable[i1]) * mp.value;
        }
        return math::Double2::Of(FastZPow(z[0]), FastZPow(z[1]));
    }

    void EvaluateScreen(double z, double zPower, PentodeCurrents& out) const noexcept
    {
        out.screen = zPower * invKg2;
        out.screenByGrid = parameters.ex * out.screen / z;
        out.screenByScreen = out.screenByGrid * invMu;
    }
    using Table = math::HermiteTable<1024>;
    using Table256 = math::HermiteTable<256>;
    // Koren's grid diode: Is 1 nA (reported, his DX model), at room
    // temperature (kT/q at 300 K).
    static constexpr double kGridSaturation = 1.0e-9;
    static constexpr double kThermalVoltage = 0.025852;
    PentodeParameters parameters {};
    double invMu = 1.0 / 8.7, invKvb = 1.0 / 12.0, twoOverKg1 = 2.0 / 1460.0, invKg2 = 1.0 / 4500.0;
    Table drive;
    Table256 screenPowTable;
    Table256 atanTable;
    Table256 mantissaPowTable;
    std::array<double, 64> exp2PowTable {};
    semiconductors::DiodeModel grid;
};

} // namespace protocodus::dsp::tubes
