#pragma once

// A triode's plate and grid currents from its grid and plate voltages, with
// the slopes a Newton solver needs.
//
// Dempwolf and Zölzer, "A physically-motivated triode model for circuit
// simulations", DAFx-11 (2011), equations (10)-(12):
//
//   Ik = G (log(1 + exp(C (Vpk / mu + Vgk))) / C)^gamma
//   Ig = Gg (log(1 + exp(Cg Vgk)) / Cg)^xi + Ig0
//   Ip = Ik - Ig
//
// Child's law smoothed through cutoff, with a grid current that is the same
// law for the grid's own diode. Both are functions of one variable each
// (Vpk / mu + Vgk, and Vgk), so a TriodeModel tabulates them at setup and a
// sample costs two table reads. One TriodeModel serves every stage built
// with the same tube.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/HermiteTable.h"
#include "ProtocodusDSP/Math/Simd.h"

namespace protocodus::dsp::tubes {

struct TriodeParameters
{
    double g, mu, gamma, c;  // cathode current
    double gg, xi, cg, ig0;  // grid current
    double cgk, cgp, cpk;    // interelectrode capacitances, farads
};

// 12AX7 (ECC83): reported, Dempwolf and Zölzer's fit to an RSD 12AX7 (their
// Table 1, RSD-1). Capacitances reported from Koren's 12AX7 model, which
// adds 0.7 pF between adjacent pins and 0.5 pF to the others for the socket
// and wiring a built amplifier has.
constexpr TriodeParameters k12AX7 {2.242e-3, 103.2, 1.26, 3.40, 6.177e-4, 1.314, 9.901, 8.025e-8,
                                   2.3e-12, 2.4e-12, 0.9e-12};

// 12AX7 from another maker: reported, the same paper's fit to an
// Electro-Harmonix 12AX7 (Table 1, EHX-1), with the same capacitances. Tubes
// of one type differ: at 1.1 mA this one's transconductance is 1.7 mA/V
// against RSD-1's 2.1 and the RCA sheet's 1.6, and its mu 87 against 103
// and 100. An amplifier takes for each socket the fit its drawing's own
// readings bear out.
constexpr TriodeParameters k12AX7EHX {1.371e-3, 86.9, 1.349, 4.56, 3.263e-4, 1.156, 11.99, 3.917e-8,
                                      2.3e-12, 2.4e-12, 0.9e-12};

// 6SL7GT octal high-mu dual triode: RCA 6SL7GT data sheet (mu = 70, gm =
// 1.6 mA/V, rp = 44 kohm at 250 V / -2 V, 2.3 mA), fitted with octal
// interelectrode capacitances (estimate from datasheet Cgp 2.8 pF, Cin 3.2 pF).
constexpr TriodeParameters k6SL7 {1.25e-3, 70.0, 1.38, 3.20, 3.5e-4, 1.30, 9.0, 5.0e-8,
                                  3.2e-12, 2.8e-12, 3.8e-12};

// 12AU7A (ECC82) medium-mu dual triode for cathode followers and drivers:
// RCA 12AU7A data sheet (mu = 17, gm = 2.2 mA/V, rp = 7.7 kohm at 250 V /
// -8.5 V, 10.5 mA), fitted with Noval socket capacitances (sibling).
constexpr TriodeParameters k12AU7 {0.98e-3, 17.5, 1.35, 2.80, 6.0e-4, 1.35, 9.0, 8.0e-8,
                                   2.1e-12, 2.0e-12, 0.8e-12};

struct TriodeGridCurrent
{
    double grid = 0.0;
    double gridByGrid = 0.0;
};

struct TriodeGridCurrentPair
{
    math::Double2 grid {};
    math::Double2 gridByGrid {};
};

struct TriodeCurrents
{
    double plate = 0.0, grid = 0.0;
    double plateByGrid = 0.0;  // dIp/dVgk
    double plateByPlate = 0.0; // dIp/dVpk
    double gridByGrid = 0.0;   // dIg/dVgk
};

struct TriodeCurrentsPair
{
    math::Double2 plate {}, grid {};
    math::Double2 plateByGrid {};
    math::Double2 plateByPlate {};
    math::Double2 gridByGrid {};
};

class TriodeModel
{
public:
    void Prepare(const TriodeParameters& p) noexcept
    {
        parameters = p;
        invMu = 1.0 / p.mu;
        // (softplus(C x)/C)^gamma and its slope, for x = Vpk/mu + Vgk. Below
        // -20/C the softplus is under 2e-9 and a 12AX7's currents under
        // 1e-14 A, so the table's straight-line start, clamped at zero, is
        // exact enough; above 12 V the law is a pure power and Direct takes
        // over from the table's straight-line end.
        cathode.Build([&](double x) { return PowerOfSoftplus(x, p.c, p.gamma); }, -20.0 / p.c, kCathodeTop);
        grid.Build([&](double v) { return PowerOfSoftplus(v, p.cg, p.xi); }, -20.0 / p.cg, kGridTop);
    }

    TriodeGridCurrent EvaluateGrid(double vgk) const noexcept
    {
        const TriodeParameters& p = parameters;
        const auto g = vgk < kGridTop ? grid.Evaluate(vgk) : Direct(vgk, p.cg, p.xi);
        const double ig = math::Max(p.gg * g.value, 0.0) + p.ig0;
        const double dig = g.value > 0.0 ? p.gg * g.slope : 0.0;
        return {ig, dig};
    }

    TriodeGridCurrentPair EvaluateGridPair(math::Double2 vgk) const noexcept
    {
        const TriodeParameters& p = parameters;
        Table::PairSample g;
        if (vgk[0] < kGridTop && vgk[1] < kGridTop)
            g = grid.EvaluatePair(vgk);
        else
        {
            const auto g0 = vgk[0] < kGridTop ? grid.Evaluate(vgk[0]) : Direct(vgk[0], p.cg, p.xi);
            const auto g1 = vgk[1] < kGridTop ? grid.Evaluate(vgk[1]) : Direct(vgk[1], p.cg, p.xi);
            g = {math::Double2::Of(g0.value, g1.value), math::Double2::Of(g0.slope, g1.slope)};
        }
        const math::Double2 ig = math::Max(p.gg * g.value, math::Double2::Splat(0.0)) + p.ig0;
        const math::Double2 dig = math::Double2::Of(g.value[0] > 0.0 ? p.gg * g.slope[0] : 0.0,
                                                    g.value[1] > 0.0 ? p.gg * g.slope[1] : 0.0);
        return {ig, dig};
    }

    TriodeCurrents Evaluate(double vgk, double vpk) const noexcept
    {
        const TriodeParameters& p = parameters;
        const double x = vpk * invMu + vgk;
        const auto k = x < kCathodeTop ? cathode.Evaluate(x) : Direct(x, p.c, p.gamma);
        const auto g = EvaluateGrid(vgk);
        const double ik = math::Max(p.g * k.value, 0.0);
        const double dik = ik > 0.0 ? p.g * k.slope : 0.0;
        TriodeCurrents out;
        out.grid = g.grid;
        out.gridByGrid = g.gridByGrid;
        out.plate = ik - g.grid;
        out.plateByGrid = dik - g.gridByGrid;
        out.plateByPlate = dik * invMu;
        return out;
    }

    TriodeCurrentsPair EvaluatePair(math::Double2 vgk, math::Double2 vpk) const noexcept
    {
        const TriodeParameters& p = parameters;
        const math::Double2 x = math::MulAdd(vgk, vpk, math::Double2::Splat(invMu));
        Table::PairSample k;
        if (x[0] < kCathodeTop && x[1] < kCathodeTop)
            k = cathode.EvaluatePair(x);
        else
        {
            const auto k0 = x[0] < kCathodeTop ? cathode.Evaluate(x[0]) : Direct(x[0], p.c, p.gamma);
            const auto k1 = x[1] < kCathodeTop ? cathode.Evaluate(x[1]) : Direct(x[1], p.c, p.gamma);
            k = {math::Double2::Of(k0.value, k1.value), math::Double2::Of(k0.slope, k1.slope)};
        }
        const auto g = EvaluateGridPair(vgk);
        const math::Double2 ik = math::Max(p.g * k.value, math::Double2::Splat(0.0));
        const math::Double2 dik = math::Double2::Of(ik[0] > 0.0 ? p.g * k.slope[0] : 0.0,
                                                    ik[1] > 0.0 ? p.g * k.slope[1] : 0.0);
        TriodeCurrentsPair out;
        out.grid = g.grid;
        out.gridByGrid = g.gridByGrid;
        out.plate = ik - g.grid;
        out.plateByGrid = dik - g.gridByGrid;
        out.plateByPlate = dik * invMu;
        return out;
    }

    const TriodeParameters& Parameters() const noexcept { return parameters; }

private:
    using Table = math::HermiteTable<1024>;
    static constexpr double kCathodeTop = 12.0;
    static constexpr double kGridTop = 12.0;

    // (softplus(c x)/c)^e and its slope.
    static Table::Sample PowerOfSoftplus(double x, double c, double e) noexcept
    {
        const double a = c * x;
        const double softplus = math::Softplus(a);
        const double s = softplus / c;
        if (s <= 0.0)
            return {0.0, 0.0};
        const double sigmoid = 1.0 / (1.0 + math::Exp(-a));
        const double value = math::Pow(s, e);
        return {value, e * value / s * sigmoid};
    }

    // Beyond the table the softplus is its argument: x^e, per sample only on
    // overdrive far past anything a stage reaches.
    static Table::Sample Direct(double x, double, double e) noexcept
    {
        const double value = math::Exp2(e * math::Log2(x));
        return {value, e * value / x};
    }

    TriodeParameters parameters {};
    double invMu = 1.0 / 103.2;
    Table cathode, grid;
};

} // namespace protocodus::dsp::tubes
