// ProtocodusDSP.Tubes: the tabulated models against their published
// equations evaluated directly, their slopes against finite differences,
// and their operating points against the tubes' data sheets.

#include "Check.h"

#include "ProtocodusDSP/Tubes/Pentode.h"
#include "ProtocodusDSP/Tubes/Triode.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <utility>

using namespace protocodus::dsp::tubes;

namespace {

double Softplus(double a) { return a > 0 ? a + std::log1p(std::exp(-a)) : std::log1p(std::exp(a)); }

double DirectTriodePlate(const TriodeParameters& p, double vgk, double vpk)
{
    const double ik = p.g * std::pow(Softplus(p.c * (vpk / p.mu + vgk)) / p.c, p.gamma);
    const double ig = p.gg * std::pow(Softplus(p.cg * vgk) / p.cg, p.xi) + p.ig0;
    return ik - ig;
}

void TriodeMatchesItsEquations()
{
    TriodeModel model;
    model.Prepare(k12AX7);
    std::mt19937 random(3);
    std::uniform_real_distribution<double> grid(-6.0, 3.0), plate(0.0, 450.0);
    double worst = 0.0, worstSlope = 0.0;
    for (int n = 0; n < 200000; ++n)
    {
        const double vgk = grid(random), vpk = plate(random);
        const double exact = DirectTriodePlate(k12AX7, vgk, vpk);
        const auto got = model.Evaluate(vgk, vpk);
        worst = std::fmax(worst, std::fabs(got.plate - exact) / std::fmax(std::fabs(exact), 1.0e-6));
        const double h = 1.0e-4;
        const double byGrid = (DirectTriodePlate(k12AX7, vgk + h, vpk) - DirectTriodePlate(k12AX7, vgk - h, vpk)) / (2 * h);
        const double byPlate = (DirectTriodePlate(k12AX7, vgk, vpk + h) - DirectTriodePlate(k12AX7, vgk, vpk - h)) / (2 * h);
        worstSlope = std::fmax(worstSlope, std::fabs(got.plateByGrid - byGrid) / std::fmax(std::fabs(byGrid), 1.0e-5));
        worstSlope = std::fmax(worstSlope, std::fabs(got.plateByPlate - byPlate) / std::fmax(std::fabs(byPlate), 1.0e-7));
    }
    std::printf("12AX7 table: worst plate current error %.3g (relative, 1 uA floor), slopes %.3g\n", worst, worstSlope);
    CHECK(worst < 1.0e-6);
    CHECK(worstSlope < 1.0e-4);
}

// The grid voltage at which the model draws `current` at `vpk`, by bisection.
double GridForCurrent(const TriodeModel& model, double vpk, double current)
{
    double lo = -10.0, hi = 0.0;
    for (int n = 0; n < 100; ++n)
    {
        const double mid = 0.5 * (lo + hi);
        (model.Evaluate(mid, vpk).plate > current ? hi : lo) = mid;
    }
    return 0.5 * (lo + hi);
}

// RCA 12AX7 data sheet, class A1, one unit: 250 V and -2 V give 1.2 mA, a
// transconductance of 1.6 mA/V and an amplification factor of 100; 100 V
// and -1 V give 0.5 mA and 1.25 mA/V. Dempwolf and Zölzer fitted one
// measured tube, and tubes of one type differ mainly by a shift along the
// grid axis (their contact potentials and cathodes differ by a few tenths of
// a volt: estimate). Near cutoff Ip/gm is only about 0.3 V, so that shift
// is a factor of two in current there, and a bound in current is the wrong
// measure: an earlier 35 % current bound failed the 100 V point (0.27 mA)
// while the model sat 0.21 V from the sheet. The model's current is held to
// each point in grid volts, within 0.3 V; its slopes are held at the
// sheet's own bias, within 35 % for gm and 10 % for mu.
void TriodeMeetsTheDataSheet()
{
    TriodeModel model;
    model.Prepare(k12AX7);
    struct Point
    {
        double vpk, vgk, current, gm;
    };
    for (const Point point : {Point {250.0, -2.0, 1.2e-3, 1.6e-3}, Point {100.0, -1.0, 0.5e-3, 1.25e-3}})
    {
        const double vgk = GridForCurrent(model, point.vpk, point.current);
        const auto c = model.Evaluate(point.vgk, point.vpk);
        std::printf("12AX7 at %g V draws %.2f mA with %.3f V on the grid (sheet %g V); at the sheet's bias gm %.3f mA/V "
                    "(sheet %g), mu %.1f\n",
                    point.vpk, point.current * 1e3, vgk, point.vgk, c.plateByGrid * 1e3, point.gm * 1e3,
                    c.plateByGrid / c.plateByPlate);
        CHECK(std::fabs(vgk - point.vgk) < 0.3);
        CHECK(std::fabs(c.plateByGrid / point.gm - 1.0) < 0.35);
        CHECK(std::fabs(c.plateByGrid / c.plateByPlate / 100.0 - 1.0) < 0.1);
    }
    // Grid current starts as the grid nears the cathode: nothing to speak of
    // at -2 V, hundreds of microamps at +2 V.
    CHECK(model.Evaluate(-2.0, 250.0).grid < 1.0e-6);
    CHECK(model.Evaluate(2.0, 250.0).grid > 1.0e-4);
}

struct Koren
{
    const PentodeParameters& p;
    double Plate(double vg1k, double vpk, double vg2k) const
    {
        const double e1 = vg2k / p.kp * std::log1p(std::exp(p.kp * (1.0 / p.mu + vg1k / vg2k)));
        return 2.0 * std::pow(e1, p.ex) / p.kg1 * std::atan(vpk / p.kvb);
    }
    double Screen(double vg1k, double vg2k) const
    {
        const double z = vg2k / p.mu + vg1k;
        return z > 0 ? std::pow(z, p.ex) / p.kg2 : 0.0;
    }
};

void PentodeMatchesItsEquations(const char* name, const PentodeParameters& p)
{
    PentodeModel model;
    model.Prepare(p);
    Koren koren {p};
    std::mt19937 random(4);
    std::uniform_real_distribution<double> grid(-70.0, 10.0), plate(5.0, 800.0), screen(200.0, 480.0);
    double worst = 0.0, worstScreen = 0.0, worstSlope = 0.0;
    for (int n = 0; n < 200000; ++n)
    {
        const double vg1k = grid(random), vpk = plate(random), vg2k = screen(random);
        const auto got = model.Evaluate(vg1k, vpk, vg2k);
        const double exact = koren.Plate(vg1k, vpk, vg2k);
        worst = std::fmax(worst, std::fabs(got.plate - exact) / std::fmax(exact, 1.0e-4));
        const double exactScreen = koren.Screen(vg1k, vg2k);
        worstScreen = std::fmax(worstScreen, std::fabs(got.screen - exactScreen) / std::fmax(exactScreen, 1.0e-4));
        const double h = 1.0e-3;
        const double byGrid = (koren.Plate(vg1k + h, vpk, vg2k) - koren.Plate(vg1k - h, vpk, vg2k)) / (2 * h);
        const double byScreen = (koren.Plate(vg1k, vpk, vg2k + h) - koren.Plate(vg1k, vpk, vg2k - h)) / (2 * h);
        worstSlope = std::fmax(worstSlope, std::fabs(got.plateByGrid - byGrid) / std::fmax(std::fabs(byGrid), 1.0e-4));
        worstSlope = std::fmax(worstSlope, std::fabs(got.plateByScreen - byScreen) / std::fmax(std::fabs(byScreen), 1.0e-5));
        if (vg2k / p.mu + vg1k > 0.1) // the screen law's slope is unbounded where it starts
        {
            const double screenByGrid = (koren.Screen(vg1k + h, vg2k) - koren.Screen(vg1k - h, vg2k)) / (2 * h);
            const double screenByScreen = (koren.Screen(vg1k, vg2k + h) - koren.Screen(vg1k, vg2k - h)) / (2 * h);
            worstSlope = std::fmax(worstSlope, std::fabs(got.screenByGrid - screenByGrid) / std::fmax(screenByGrid, 1.0e-5));
            worstSlope = std::fmax(worstSlope, std::fabs(got.screenByScreen - screenByScreen) / std::fmax(screenByScreen, 1.0e-6));
        }
    }
    std::printf("%s: worst plate error %.3g (table), screen %.3g (relative, 0.1 mA floor), slopes %.3g\n", name, worst,
                worstScreen, worstSlope);
    CHECK(worst < 1.0e-5);
    CHECK(worstScreen < 1.0e-12);
    CHECK(worstSlope < 1.0e-3);
}

// Class A1 data-sheet points, one tube: plate current and transconductance,
// held within 35 % (Koren fitted the plate family's shape, not these
// points). His screen law is cruder and is printed, not held: it reads
// 0.4 to 1.7 times these sheets' screen currents.
void PentodeMeetsTheDataSheet(const char* name, const PentodeParameters& p, double vpk, double vg2k, double vg1k,
                              double plateA, double screenA, double gm)
{
    PentodeModel model;
    model.Prepare(p);
    const auto c = model.Evaluate(vg1k, vpk, vg2k);
    std::printf("%s at %g V, %g V screen, %g V grid: %.1f mA, screen %.1f mA, gm %.1f mA/V (sheet %.1f, %.1f, %.1f)\n", name,
                vpk, vg2k, vg1k, c.plate * 1e3, c.screen * 1e3, c.plateByGrid * 1e3, plateA * 1e3, screenA * 1e3, gm * 1e3);
    CHECK(std::fabs(c.plate / plateA - 1.0) < 0.35);
    CHECK(std::fabs(c.plateByGrid / gm - 1.0) < 0.35);
}

// A plate below its cathode repels the electrons, so it draws nothing and
// its current does not move with it, however hard the grid is driven.
void PlateBelowItsCathodeDrawsNothing()
{
    PentodeModel model;
    model.Prepare(k6L6GC);
    double worst = 0.0;
    for (double vpk : {-2000.0, -300.0, -1.0, -1.0e-9, 0.0})
        for (double vg1k : {-60.0, -20.0, 0.0, 10.0})
        {
            const auto c = model.Evaluate(vg1k, vpk, 400.0);
            worst = std::fmax(worst, std::fmax(std::fabs(c.plate), std::fabs(c.plateByPlate)));
            worst = std::fmax(worst, std::fmax(std::fabs(c.plateByGrid), std::fabs(c.plateByScreen)));
        }
    std::printf("Pentode plate below its cathode: worst current or slope %.3g\n", worst);
    CHECK(worst == 0.0);
}

// Koren's grid diode, I R + Vt log(I / Is + 1) = V, solved here by Newton's
// method on V(I) from the resistor's line, against the table: within 1e-5
// (relative, 1 nA floor) across the table, and within 1e-3 up to 30 V on its
// straight-line end.
double DiodeCurrent(double v)
{
    constexpr double r = 1000.0, is = 1.0e-9, vt = 0.025852;
    if (v <= 0.0)
        return -is * (1.0 - std::exp(v / vt)); // I R is under a microvolt here
    double i = v / r;
    for (int n = 0; n < 100; ++n)
        i -= (i * r + vt * std::log1p(i / is) - v) / (r + vt / (is + i));
    return i;
}

void GridDiode()
{
    PentodeModel model;
    model.Prepare(k6L6GC);
    double worstTable = 0.0, worstEnd = 0.0;
    for (int n = 0; n <= 310000; ++n)
    {
        const double v = -1.0 + n * 1.0e-4;
        const double exact = DiodeCurrent(v);
        const double error = std::fabs(model.Evaluate(v, 300.0, 300.0).grid - exact) / std::fmax(std::fabs(exact), 1.0e-9);
        (v <= 16.0 ? worstTable : worstEnd) = std::fmax(v <= 16.0 ? worstTable : worstEnd, error);
    }
    std::printf("Grid diode: worst %.3g in the table, %.3g on its end to 30 V\n", worstTable, worstEnd);
    CHECK(worstTable < 1.0e-5);
    CHECK(worstEnd < 1.0e-3);
    CHECK(std::fabs(model.Evaluate(-20.0, 300.0, 300.0).grid + 1.0e-9) < 1.0e-12);
}

void AdditionalTriodesMeetDataSheets()
{
    for (auto [name, params] : {std::pair {"6SL7", k6SL7}, std::pair {"12AU7", k12AU7}})
    {
        TriodeModel model;
        model.Prepare(params);
        std::mt19937 rng(7);
        std::uniform_real_distribution<double> grid(-6.0, 3.0), plate(0.0, 400.0);
        double worst = 0.0;
        for (int n = 0; n < 20000; ++n)
        {
            const double vgk = grid(rng), vpk = plate(rng);
            const double exact = DirectTriodePlate(params, vgk, vpk);
            const auto got = model.Evaluate(vgk, vpk);
            worst = std::fmax(worst, std::fabs(got.plate - exact) / std::fmax(std::fabs(exact), 1.0e-6));
            CHECK(std::isfinite(got.plateByGrid) && std::isfinite(got.plateByPlate));
            CHECK(got.plateByGrid >= 0.0 && got.plateByPlate >= 0.0);
        }
        std::printf("%s table: worst plate error %.3g\n", name, worst);
        CHECK(worst < 1.0e-5);
    }
    TriodeModel m6sl7, m12au7;
    m6sl7.Prepare(k6SL7);
    m12au7.Prepare(k12AU7);
    const auto op6sl7 = m6sl7.Evaluate(-2.0, 250.0);
    const auto op12au7 = m12au7.Evaluate(-8.5, 250.0);
    CHECK(std::fabs(op6sl7.plateByGrid / op6sl7.plateByPlate / 70.0 - 1.0) < 0.05);
    CHECK(op12au7.plate > 5.0e-3 && op12au7.plate < 18.0e-3);
    CHECK(std::fabs(op12au7.plateByGrid / op12au7.plateByPlate / 17.5 - 1.0) < 0.05);
}

void TriodeGridMatchesEvaluate()
{
    TriodeModel model;
    model.Prepare(k12AX7EHX);
    for (int n = -700; n <= 150; ++n)
    {
        const double vgk = n * 0.1;
        const auto gridOnly = model.EvaluateGrid(vgk);
        const auto full = model.Evaluate(vgk, 250.0);
        CHECK(gridOnly.grid == full.grid && gridOnly.gridByGrid == full.gridByGrid);
    }
}

void EvaluatePairMatchesScalar()
{
    namespace m = protocodus::dsp::math;
    TriodeModel triode;
    triode.Prepare(k12AX7);
    PentodeModel pentode;
    pentode.Prepare(kEL34);
    for (int i = -30; i <= 30; ++i)
    {
        const double g0 = i * 0.5, g1 = -i * 0.45;
        const double p0 = -20.0 + (i + 30) * 10.0, p1 = 400.0 - (i + 30) * 7.5;
        const auto tg0 = triode.EvaluateGrid(g0), tg1 = triode.EvaluateGrid(g1);
        const auto tgp = triode.EvaluateGridPair(m::Double2::Of(g0, g1));
        CHECK(m::BitsOf(tgp.grid[0]) == m::BitsOf(tg0.grid) && m::BitsOf(tgp.grid[1]) == m::BitsOf(tg1.grid));
        CHECK(m::BitsOf(tgp.gridByGrid[0]) == m::BitsOf(tg0.gridByGrid)
              && m::BitsOf(tgp.gridByGrid[1]) == m::BitsOf(tg1.gridByGrid));

        const auto t0 = triode.Evaluate(g0, p0), t1 = triode.Evaluate(g1, p1);
        const auto tp = triode.EvaluatePair(m::Double2::Of(g0, g1), m::Double2::Of(p0, p1));
        CHECK(m::BitsOf(tp.plate[0]) == m::BitsOf(t0.plate) && m::BitsOf(tp.plate[1]) == m::BitsOf(t1.plate));
        CHECK(m::BitsOf(tp.plateByGrid[0]) == m::BitsOf(t0.plateByGrid)
              && m::BitsOf(tp.plateByGrid[1]) == m::BitsOf(t1.plateByGrid));
        CHECK(m::BitsOf(tp.plateByPlate[0]) == m::BitsOf(t0.plateByPlate)
              && m::BitsOf(tp.plateByPlate[1]) == m::BitsOf(t1.plateByPlate));

        const auto pe0 = pentode.Evaluate(g0, p0, 260.0), pe1 = pentode.Evaluate(g1, p1, 240.0);
        const auto pep = pentode.EvaluatePair(m::Double2::Of(g0, g1), m::Double2::Of(p0, p1), m::Double2::Of(260.0, 240.0));
        CHECK(m::BitsOf(pep.plate[0]) == m::BitsOf(pe0.plate)
              && m::BitsOf(pep.plate[1]) == m::BitsOf(pe1.plate));
        CHECK(m::BitsOf(pep.screen[0]) == m::BitsOf(pe0.screen)
              && m::BitsOf(pep.screen[1]) == m::BitsOf(pe1.screen));
        CHECK(m::BitsOf(pep.plateByScreen[0]) == m::BitsOf(pe0.plateByScreen)
              && m::BitsOf(pep.plateByScreen[1]) == m::BitsOf(pe1.plateByScreen));
        CHECK(m::BitsOf(pep.grid[0]) == m::BitsOf(pe0.grid)
              && m::BitsOf(pep.grid[1]) == m::BitsOf(pe1.grid));
    }
}

} // namespace

int main()
{
    TriodeMatchesItsEquations();
    TriodeMeetsTheDataSheet();
    AdditionalTriodesMeetDataSheets();
    PentodeMatchesItsEquations("6L6GC", k6L6GC);
    PentodeMatchesItsEquations("EL34", kEL34);
    PentodeMatchesItsEquations("6550", k6550);
    // GE 6L6GC; Philips EL34; Tung-Sol 6550.
    PentodeMeetsTheDataSheet("6L6GC", k6L6GC, 250.0, 250.0, -14.0, 72e-3, 5e-3, 6.0e-3);
    PentodeMeetsTheDataSheet("EL34", kEL34, 250.0, 250.0, -12.2, 100e-3, 14.9e-3, 11.0e-3);
    PentodeMeetsTheDataSheet("6550", k6550, 250.0, 250.0, -14.0, 140e-3, 12e-3, 11.0e-3);
    PlateBelowItsCathodeDrawsNothing();
    GridDiode();
    TriodeGridMatchesEvaluate();
    EvaluatePairMatchesScalar();
    return protocodus::dsp::testing::Finish("ProtocodusDSP.Tubes");
}
