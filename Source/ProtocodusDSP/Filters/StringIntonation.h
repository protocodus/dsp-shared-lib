#pragma once

// Fretted string mechanics, linear action geometry, geometric fretting stretch,
// and Varieschi & Gower (2010) least-squares 2-parameter compensated nut +
// saddle setback intonation solver.
//
// Physics & references:
// - Rest tension (Mersenne's law [spec]): T0 = mu * (2 * L * f0)^2.
// - Axial stiffness (Hooke's law [spec]): k = E * (pi * d^2 / 4) / L_run,
//   with steel Young's modulus E = 207 GPa [reported].
// - Linear string action height over fret crowns from two reference frets
//   (e.g., 1st and 17th fret) and exact geometric fretting stretch
//   `Hypot(x, h_nut) + Hypot(L - x, h_saddle) - Hypot(L, h_saddle - h_nut)`.
// - Varieschi & Gower, "Intonation and compensation of fretted string
//   instruments", Am. J. Phys. 78(1), 2010 [reported]: setting the saddle back
//   lengthens every fretted string by the same distance (flattening high frets
//   most), while moving the nut toward the bridge (compensated nut) shortens
//   only the open string. Solving `openMetres - setback * (2^(n/12)/sharp) = L/sharp`
//   by least squares over frets 1..N places the entire fingerboard in tune.
//
// Header-only C++17, zero <cmath>/<cstring>/<vector>, no load-time globals,
// alignof <= 8, NaN/Inf-sanitized.
//
// Extracted from Electry (`StratEngine.cpp`, `StratBridge.cpp`) and Basstra
// (`BasstraEngine.cpp`, `BassBridge.cpp`).

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"

namespace protocodus::dsp::filters {

// Steel music-wire Young's modulus in Pascals [reported].
inline constexpr double kSteelYoungsModulusPa = 207.0e9;

// Open-string rest tension in Newtons from Mersenne's law:
//   T0 = linearDensityKgPerM * (2 * scaleMetres * openHz)^2 [spec].
[[nodiscard]] inline double RestTension(double scaleMetres, double openHz, double linearDensityKgPerM) noexcept
{
    if (!math::IsFinite(scaleMetres) || !(scaleMetres > 0.0)
        || !math::IsFinite(openHz) || !(openHz > 0.0)
        || !math::IsFinite(linearDensityKgPerM) || !(linearDensityKgPerM > 0.0))
        return 0.0;
    const double waveSpeed = 2.0 * scaleMetres * openHz;
    return linearDensityKgPerM * waveSpeed * waveSpeed;
}

// Axial string stiffness k = E * A / L_run in N/m for a circular load-bearing
// core of diameter `coreDiameterMetres` over total stretched run `totalRunMetres`
// (tuner post to ball end) [spec].
[[nodiscard]] inline double AxialStiffness(double coreDiameterMetres, double totalRunMetres,
                                           double youngsModulusPa = kSteelYoungsModulusPa) noexcept
{
    if (!math::IsFinite(coreDiameterMetres) || !(coreDiameterMetres > 0.0)
        || !math::IsFinite(totalRunMetres) || !(totalRunMetres > 0.0)
        || !math::IsFinite(youngsModulusPa) || !(youngsModulusPa > 0.0))
        return 0.0;
    const double area = math::kPi * coreDiameterMetres * coreDiameterMetres * 0.25;
    return youngsModulusPa * area / totalRunMetres;
}

// Specification for a linear open-string action height profile above the fret
// crowns, anchored at two reference frets (commonly fret 1 and fret 17).
struct ActionSpec
{
    double scaleMetres = 0.6477;      // Nominal scale length (e.g., 25.5 in = 0.6477 m)
    double heightAtLowFret = 0.0005;  // Height over `lowFret` crown (m)
    double heightAtHighFret = 0.001984375; // Height over `highFret` crown (m) (e.g., 5/64 in)
    double lowFret = 1.0;
    double highFret = 17.0;
};

// Precomputed linear action geometry (setup-time) for fast O(1) evaluation of
// `ActionMetres` and `ActionStretchMetres`.
struct PreparedActionGeometry
{
    double scaleMetres = 0.6477;
    double heightAtLowFret = 0.0005;
    double heightAtHighFret = 0.001984375;
    double fromNutLow = 0.0;
    double fromNutHigh = 0.0;
    double nutHeightMetres = 0.0;
    double saddleHeightMetres = 0.0;
    double baseHypotMetres = 0.6477;
    double slope = 0.0;
};

[[nodiscard]] inline PreparedActionGeometry PrepareActionGeometry(const ActionSpec& spec) noexcept
{
    PreparedActionGeometry g;
    const double scale = (math::IsFinite(spec.scaleMetres) && spec.scaleMetres > 0.0) ? spec.scaleMetres : 0.6477;
    const double lowF = (math::IsFinite(spec.lowFret) && spec.lowFret > 0.0) ? spec.lowFret : 1.0;
    const double highF = (math::IsFinite(spec.highFret) && spec.highFret > lowF) ? spec.highFret : (lowF + 16.0);
    const double hLow = (math::IsFinite(spec.heightAtLowFret) && spec.heightAtLowFret >= 0.0) ? spec.heightAtLowFret : 0.0;
    const double hHigh = (math::IsFinite(spec.heightAtHighFret) && spec.heightAtHighFret >= 0.0) ? spec.heightAtHighFret : hLow;

    g.scaleMetres = scale;
    g.heightAtLowFret = hLow;
    g.heightAtHighFret = hHigh;
    g.fromNutLow = scale * (1.0 - math::Pow(2.0, -lowF / 12.0));
    g.fromNutHigh = scale * (1.0 - math::Pow(2.0, -highF / 12.0));
    const double span = g.fromNutHigh - g.fromNutLow;
    g.slope = span > 0.0 ? (hHigh - hLow) / span : 0.0;
    g.nutHeightMetres = math::Max(0.0, hLow + g.slope * (0.0 - g.fromNutLow));
    g.saddleHeightMetres = math::Max(0.0, hLow + g.slope * (scale - g.fromNutLow));
    g.baseHypotMetres = math::Hypot(scale, g.saddleHeightMetres - g.nutHeightMetres);
    return g;
}

// Open-string height (m) above the crown of `fret` (0 = nut, >= 1e8 = saddle).
[[nodiscard]] inline double ActionMetres(const PreparedActionGeometry& g, double fret) noexcept
{
    if (!math::IsFinite(fret))
        return g.nutHeightMetres;
    if (fret <= 0.0)
        return g.nutHeightMetres;
    if (fret >= 1.0e8)
        return g.saddleHeightMetres;
    const double fromNut = g.scaleMetres * (1.0 - math::Pow(2.0, -fret / 12.0));
    return math::Max(0.0, g.heightAtLowFret + g.slope * (fromNut - g.fromNutLow));
}

// Geometric string elongation (m) when pulled straight down from its open line
// onto the crown of `fret` (0 at fret <= 0).
[[nodiscard]] inline double ActionStretchMetres(const PreparedActionGeometry& g, double fret) noexcept
{
    if (!math::IsFinite(fret) || fret <= 0.0)
        return 0.0;
    const double toFret = g.scaleMetres * (1.0 - math::Pow(2.0, -fret / 12.0));
    const double stretch = math::Hypot(toFret, g.nutHeightMetres)
        + math::Hypot(g.scaleMetres - toFret, g.saddleHeightMetres)
        - g.baseHypotMetres;
    return math::Max(0.0, stretch);
}

// Result of the Varieschi & Gower (2010) 2-parameter intonation fit.
struct IntonationSolution
{
    double openMetres = 0.0;       // Compensated open speaking length (nut to saddle)
    double setbackMetres = 0.0;    // Saddle setback past nominal scale position
    double nutForwardMetres = 0.0; // Compensated nut shift toward bridge: (L + setback) - openMetres
    double maxResidualCents = 0.0; // Peak absolute pitch error across solved frets (cents)
};

// Speaking length (m) from the compensated saddle to `fret` (0 = open string).
[[nodiscard]] inline double SpeakingLengthMetres(const IntonationSolution& sol, double scaleMetres,
                                                 double fret) noexcept
{
    if (!math::IsFinite(fret) || fret <= 0.0)
        return (math::IsFinite(sol.openMetres) && sol.openMetres > 0.0) ? sol.openMetres : 0.0;
    if (!math::IsFinite(scaleMetres) || !(scaleMetres > 0.0) || !math::IsFinite(sol.setbackMetres))
        return 0.0;
    return math::Max(0.0, scaleMetres * math::Pow(2.0, -fret / 12.0) + sol.setbackMetres);
}

// Pitch error in cents of `fret` relative to its 12-TET target above the open
// string, given `tensionRatio = T_fretted / T_open`.
[[nodiscard]] inline double IntonationErrorCents(const IntonationSolution& sol, double scaleMetres,
                                                 double fret, double tensionRatio) noexcept
{
    if (!math::IsFinite(fret) || fret <= 0.0 || !math::IsFinite(tensionRatio) || !(tensionRatio > 0.0))
        return 0.0;
    const double speaking = SpeakingLengthMetres(sol, scaleMetres, fret);
    if (!(speaking > 0.0) || !(sol.openMetres > 0.0))
        return 0.0;
    const double actualRatio = (sol.openMetres / speaking) * math::Sqrt(tensionRatio);
    const double temperedRatio = math::Pow(2.0, fret / 12.0);
    return 1200.0 * math::Log2(actualRatio / temperedRatio);
}

// General Varieschi & Gower (2010) least-squares 2-parameter compensated nut +
// saddle setback solver over frets 1..`fretCount`.
//
// `tensionRatioAtFret(int fret)` returns `T_fretted / T_open > 0` for fret in
// `[1, fretCount]` (allowing fixed bridges, floating tremolo bridges, or any
// custom stretch model).
template <typename TensionRatioFn>
[[nodiscard]] inline IntonationSolution SolveCompensatedIntonation(
    double scaleMetres, int fretCount, TensionRatioFn&& tensionRatioAtFret) noexcept
{
    if (!math::IsFinite(scaleMetres) || !(scaleMetres > 0.0) || fretCount < 2)
    {
        const double safeScale = (math::IsFinite(scaleMetres) && scaleMetres > 0.0) ? scaleMetres : 0.0;
        return { safeScale, 0.0, 0.0, 0.0 };
    }

    double n = 0.0;
    double sw = 0.0;
    double sww = 0.0;
    double sy = 0.0;
    double swy = 0.0;

    for (int fret = 1; fret <= fretCount; ++fret)
    {
        const double tr = static_cast<double>(tensionRatioAtFret(fret));
        if (!math::IsFinite(tr) || !(tr > 0.0))
            continue;
        const double sharp = math::Sqrt(tr);
        // openMetres - setback * w = y puts this fret on its tempered pitch.
        const double w = math::Pow(2.0, static_cast<double>(fret) / 12.0) / sharp;
        const double y = scaleMetres / sharp;
        n += 1.0;
        sw += w;
        sww += w * w;
        sy += y;
        swy += w * y;
    }

    const double det = n * sww - sw * sw;
    if (!(n >= 2.0) || !(math::Abs(det) > 1.0e-18))
        return { scaleMetres, 0.0, 0.0, 0.0 };

    IntonationSolution sol;
    sol.openMetres = (sy * sww - sw * swy) / det;
    sol.setbackMetres = (sw * sy - n * swy) / det;
    sol.nutForwardMetres = (scaleMetres + sol.setbackMetres) - sol.openMetres;

    double maxErr = 0.0;
    for (int fret = 1; fret <= fretCount; ++fret)
    {
        const double tr = static_cast<double>(tensionRatioAtFret(fret));
        if (!math::IsFinite(tr) || !(tr > 0.0))
            continue;
        const double err = math::Abs(IntonationErrorCents(sol, scaleMetres, static_cast<double>(fret), tr));
        maxErr = math::Max(maxErr, err);
    }
    sol.maxResidualCents = maxErr;
    return sol;
}

// Rigid-bridge convenience overload: computes tension ratio per fret as
// `1 + (axialStiffness / restTension) * (fretPressMetres + ActionStretchMetres(action, fret))`.
[[nodiscard]] inline IntonationSolution SolveCompensatedIntonation(
    const PreparedActionGeometry& action, double restTensionN, double axialStiffnessNPerM,
    double fretPressMetres, int fretCount) noexcept
{
    const double safeScale = (math::IsFinite(action.scaleMetres) && action.scaleMetres > 0.0)
        ? action.scaleMetres : 0.0;
    if (!(safeScale > 0.0) || !math::IsFinite(restTensionN) || !(restTensionN > 0.0)
        || !math::IsFinite(axialStiffnessNPerM) || !(axialStiffnessNPerM >= 0.0))
        return { safeScale, 0.0, 0.0, 0.0 };

    const double press = (math::IsFinite(fretPressMetres) && fretPressMetres > 0.0) ? fretPressMetres : 0.0;
    const double stiffnessOverTension = axialStiffnessNPerM / restTensionN;
    return SolveCompensatedIntonation(action.scaleMetres, fretCount, [&](int fret) noexcept {
        const double totalStretch = press + ActionStretchMetres(action, static_cast<double>(fret));
        return 1.0 + stiffnessOverTension * totalStretch;
    });
}

} // namespace protocodus::dsp::filters
