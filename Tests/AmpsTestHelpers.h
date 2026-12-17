#pragma once

#include "Check.h"

#include "ProtocodusDSP/Amps/BassAmp.h"
#include "ProtocodusDSP/Amps/BritishPreamp.h"
#include "ProtocodusDSP/Amps/CaliforniaPreamp.h"
#include "ProtocodusDSP/Amps/HotRodPreamp.h"
#include "ProtocodusDSP/Amps/PowerAmp.h"
#include "ProtocodusDSP/Amps/TubeCircuit.h"
#include "ProtocodusDSP/Spectral/Fft.h"
#include "ProtocodusDSP/Waveshapers/AdaaShaper.h"

#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <limits>
#include <memory>

namespace protocodus::dsp::amps_testing {

constexpr double kRate = 192000.0;
constexpr double kAmpRate = 96000.0;
constexpr int kAmpPeriod = 96; // 1 kHz
constexpr double kDrawnTolerance = 0.2;
// The preamp's draw from X: 47 V across R75's 10 k between Y and X.
constexpr double kPreampAmps = (392.0 - 345.0) / 10e3;
constexpr double kPi = 3.14159265358979323846;

inline bool Near(double got, double drawn, double tolerance) { return std::fabs(got / drawn - 1.0) < tolerance; }

inline double Softplus(double a) { return a > 0 ? a + std::log1p(std::exp(-a)) : std::log1p(std::exp(a)); }

// Dempwolf and Zölzer's 12AX7, straight from the equations.
inline double CathodeCurrent(double vgk, double vpk)
{
    const auto& p = tubes::k12AX7;
    return p.g * std::pow(Softplus(p.c * (vpk / p.mu + vgk)) / p.c, p.gamma);
}
inline double GridCurrent(double vgk)
{
    const auto& p = tubes::k12AX7;
    return p.gg * std::pow(Softplus(p.cg * vgk) / p.cg, p.xi) + p.ig0;
}

// Early exit once the bracket collapses to adjacent IEEE-754 doubles (~54 steps,
// within 1 ULP of 200 fixed steps) to keep GridClipsIntoItsStopper fast.
template <typename F>
inline double Bisect(F f, double lo, double hi)
{
    for (int n = 0; n < 200; ++n)
    {
        const double mid = 0.5 * (lo + hi);
        if (mid == lo || mid == hi)
            break;
        (f(mid) > 0 ? hi : lo) = mid;
    }
    return 0.5 * (lo + hi);
}

// A 12AX7 common-cathode stage: 300 V through 100 k to the plate, 1.5 k
// and 22 uF from cathode to ground, the grid held by a voltage input.
struct Stage
{
    static constexpr double kSupply = 300.0, kPlate = 100e3, kCathode = 1500.0, kBypass = 22e-6;
    tubes::TriodeModel tube;
    amps::TubeCircuit<4, 1, 2, 2> circuit;
    int supply = 0, grid = 0, plateOut = 0, cathodeOut = 0;

    Stage()
    {
        tube.Prepare(tubes::k12AX7);
        auto& c = circuit.Circuit();
        supply = c.AddVoltageInput(1);
        grid = c.AddVoltageInput(4);
        c.AddResistor(1, 2, kPlate);
        c.AddResistor(3, 0, kCathode);
        c.AddCapacitor(3, 0, kBypass);
        circuit.AddTriode(tube, 4, 2, 3);
        plateOut = c.AddVoltageOutput(2);
        cathodeOut = c.AddVoltageOutput(3);
        circuit.SetInput(supply, kSupply);
        circuit.SetInput(grid, 0.0);
        circuit.Prepare(kRate);
    }
};

} // namespace protocodus::dsp::amps_testing
