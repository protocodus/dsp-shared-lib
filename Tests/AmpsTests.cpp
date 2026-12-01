// ProtocodusDSP.Amps: TubeCircuit against operating points found here by
// bisection on the tube equations, small-signal gains from the tubes'
// slopes in closed form, and a grid clipping into its stopper integrated
// here by Runge-Kutta at 64 times the rate.

#include "Check.h"

#include "ProtocodusDSP/Amps/TubeCircuit.h"

#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>

using namespace protocodus::dsp;

namespace {

constexpr double kRate = 192000.0;
constexpr double kPi = 3.14159265358979323846;

double Softplus(double a) { return a > 0 ? a + std::log1p(std::exp(-a)) : std::log1p(std::exp(a)); }

// Dempwolf and Zölzer's 12AX7, straight from the equations.
double CathodeCurrent(double vgk, double vpk)
{
    const auto& p = tubes::k12AX7;
    return p.g * std::pow(Softplus(p.c * (vpk / p.mu + vgk)) / p.c, p.gamma);
}
double GridCurrent(double vgk)
{
    const auto& p = tubes::k12AX7;
    return p.gg * std::pow(Softplus(p.cg * vgk) / p.cg, p.xi) + p.ig0;
}

template <typename F>
double Bisect(F f, double lo, double hi)
{
    for (int n = 0; n < 200; ++n)
    {
        const double mid = 0.5 * (lo + hi);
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

// The stage's operating point, by nested bisection: for a cathode voltage
// the plate current that agrees with the plate resistor, then the cathode
// voltage that agrees with the cathode resistor.
void StageSettlesAtItsOperatingPoint()
{
    Stage stage;
    double plateCurrent = 0.0;
    const auto at = [&](double vk) {
        plateCurrent = Bisect([&](double ip) { return ip - (CathodeCurrent(-vk, Stage::kSupply - ip * Stage::kPlate - vk) - GridCurrent(-vk)); },
                              0.0, Stage::kSupply / Stage::kPlate);
        return plateCurrent;
    };
    const double vk = Bisect([&](double v) { return v - (at(v) + GridCurrent(-v)) * Stage::kCathode; }, 0.0, 10.0);
    const double vp = Stage::kSupply - at(vk) * Stage::kPlate;
    stage.circuit.Process();
    const double gotPlate = stage.circuit.Output(stage.plateOut), gotCathode = stage.circuit.Output(stage.cathodeOut);
    std::printf("12AX7 stage: plate %.4f V, cathode %.5f V (bisection %.4f, %.5f)\n", gotPlate, gotCathode, vp, vk);
    CHECK(std::fabs(gotPlate - vp) < 1e-4);
    CHECK(std::fabs(gotCathode - vk) < 1e-6);
}

// Small-signal gain: ip = gm vgk + gp vpk, vk = ip Zk, vp = -ip Ra, so
//   vp / vg = -gm Ra / (1 + gp Ra + (gm + gp) Zk),  Zk = Rk || 1/(s Ck),
// with gm and gp the slopes at the operating point. The trapezoidal rule is
// the bilinear transform, so the digital stage at f matches the analog one
// at 2 fs tan(pi f / fs)/(2 pi).
void StageGainMatchesItsSlopes()
{
    Stage stage;
    stage.circuit.Process();
    const auto slopes = stage.tube.Evaluate(stage.circuit.Sensed(0, 0), stage.circuit.Sensed(0, 1));
    const double gm = slopes.plateByGrid, gp = slopes.plateByPlate;
    const auto analog = [&](double f) {
        const std::complex<double> s(0.0, 2.0 * kRate * std::tan(kPi * f / kRate));
        const std::complex<double> zk = 1.0 / (1.0 / Stage::kCathode + s * Stage::kBypass);
        return -gm * Stage::kPlate / (1.0 + gp * Stage::kPlate + (gm + gp) * zk);
    };
    const double rest = stage.circuit.Output(stage.plateOut);
    for (double f : {30.0, 1000.0})
    {
        // 1 mV: the second harmonic is some 80 dB down.
        const double amplitude = 1e-3;
        const int period = static_cast<int>(kRate / f + 0.5);
        const double fExact = kRate / period;
        std::complex<double> sum = 0.0;
        for (int n = 0; n < 40 * period; ++n)
        {
            const double phase = 2.0 * kPi * fExact * n / kRate;
            stage.circuit.SetInput(stage.grid, amplitude * std::sin(phase));
            stage.circuit.Process();
            if (n >= 30 * period)
                sum += (stage.circuit.Output(stage.plateOut) - rest) * std::polar(1.0, -phase);
        }
        // sum = (10 periods) * A/2 * H * (-j)
        const std::complex<double> got = sum / (10.0 * period * amplitude * 0.5) * std::complex<double>(0.0, 1.0);
        const std::complex<double> want = analog(fExact);
        std::printf("12AX7 stage at %g Hz: gain %.4f at %.2f deg (closed form %.4f at %.2f deg)\n", fExact, std::abs(got),
                    std::arg(got) * 180 / kPi, std::abs(want), std::arg(want) * 180 / kPi);
        CHECK(std::abs(got - want) < 2e-3 * std::abs(want));
    }
    // The instantaneous gain, with the bypass capacitor as its companion
    // conductance 2C/T: the same formula at s = 2 fs.
    const double zk = 1.0 / (1.0 / Stage::kCathode + 2.0 * kRate * Stage::kBypass);
    const double instant = -gm * Stage::kPlate / (1.0 + gp * Stage::kPlate + (gm + gp) * zk);
    const double got = stage.circuit.IncrementalGain(stage.grid, stage.plateOut);
    std::printf("Incremental gain %.4f (closed form %.4f)\n", got, instant);
    CHECK(std::fabs(got / instant - 1.0) < 1e-2);
}

// A 20 V, 400 Hz sine through 22 nF and a 1 M leak, then 470 k to a 12AX7
// grid whose cathode sits at 1 V: the grid conducts on the positive peaks,
// clamps near the cathode and charges the capacitor, so the grid's mean
// falls (blocking). Reference: the same circuit integrated by classical
// Runge-Kutta at 64 times the rate, the grid solved by bisection.
void GridClipsIntoItsStopper()
{
    constexpr double kC = 22e-9, kLeak = 1e6, kStopper = 470e3, kCathode = 1.0, kAmplitude = 20.0, kF = 400.0;
    tubes::TriodeModel tube;
    tube.Prepare(tubes::k12AX7);
    amps::TubeCircuit<3, 1, 1, 1> circuit;
    auto& c = circuit.Circuit();
    const int source = c.AddVoltageInput(1);
    c.AddCapacitor(1, 2, kC);
    c.AddResistor(2, 0, kLeak);
    c.AddResistor(2, 3, kStopper);
    const int load = circuit.AddTriodeGrid(tube, 3);
    const int gridOut = c.AddVoltageOutput(3);
    circuit.SetCathode(load, kCathode);
    circuit.SetInput(source, 0.0);
    circuit.Prepare(kRate);

    const auto gridVoltage = [&](double va) {
        return Bisect([&](double vg) { return GridCurrent(vg - kCathode) - (va - vg) / kStopper; }, -100.0, 100.0);
    };
    const auto derivative = [&](double t, double vc) {
        const double va = kAmplitude * std::sin(2 * kPi * kF * t) - vc;
        const double vg = gridVoltage(va);
        return (va / kLeak + (va - vg) / kStopper) / kC;
    };
    // Both start settled: the grid's 80 nA of leakage through the 1 M leak
    // holds the capacitor at some 80 mV.
    double vc = Bisect([&](double v) { return -derivative(0.0, v); }, -1.0, 1.0);
    double worst = 0.0, peak = -1e9, mean = 0.0;
    constexpr int kSub = 64;
    const int samples = static_cast<int>(0.05 * kRate);
    for (int n = 0; n < samples; ++n)
    {
        const double t0 = n / kRate;
        circuit.SetInput(source, kAmplitude * std::sin(2 * kPi * kF * t0));
        circuit.Process();
        const double got = circuit.Output(gridOut);
        const double want = gridVoltage(kAmplitude * std::sin(2 * kPi * kF * t0) - vc);
        worst = std::fmax(worst, std::fabs(got - want));
        if (n >= samples / 2)
        {
            peak = std::fmax(peak, got);
            mean += got / (samples - samples / 2);
        }
        const double h = 1.0 / (kRate * kSub);
        for (int k = 0; k < kSub; ++k)
        {
            const double t = t0 + k * h;
            const double k1 = derivative(t, vc), k2 = derivative(t + h / 2, vc + h / 2 * k1);
            const double k3 = derivative(t + h / 2, vc + h / 2 * k2), k4 = derivative(t + h, vc + h * k3);
            vc += h / 6 * (k1 + 2 * k2 + 2 * k3 + k4);
        }
    }
    std::printf("Grid into 470 k: worst %.3g V from Runge-Kutta over a 40 V swing; peak %.3f V, mean %.2f V\n", worst,
                peak, mean);
    CHECK(worst < 1e-4);
    CHECK(peak < kCathode + 0.2);
    CHECK(mean < -1.0);
}

// Development-machine figure, never a pass or fail: one stage's sample.
void StageCost()
{
    Stage stage;
    const int n = 2000000;
    const auto start = std::chrono::steady_clock::now();
    double sink = 0.0;
    for (int i = 0; i < n; ++i)
    {
        stage.circuit.SetInput(stage.grid, 2.0 * std::sin(i * 0.01));
        stage.circuit.Process();
        sink += stage.circuit.Output(stage.plateOut);
    }
    const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count() / n;
    std::printf("A driven 12AX7 stage costs %.1f ns a sample here (%g)\n", ns, sink * 0.0);
}

} // namespace

int main()
{
    StageSettlesAtItsOperatingPoint();
    StageGainMatchesItsSlopes();
    GridClipsIntoItsStopper();
    StageCost();
    return protocodus::dsp::testing::Finish("ProtocodusDSP.Amps");
}
