// ProtocodusDSP.Amps: TubeCircuit against operating points found here by
// bisection on the tube equations, small-signal gains from the tubes'
// slopes in closed form, and a grid clipping into its stopper integrated
// here by Runge-Kutta at 64 times the rate; the Hot Rod Deluxe's power amp
// against the voltages its schematic prints and its output test.

#include "Check.h"

#include "ProtocodusDSP/Amps/PowerAmp.h"
#include "ProtocodusDSP/Amps/TubeCircuit.h"

#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <memory>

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

// ---- The Hot Rod Deluxe's power amp ------------------------------------
//
// Schematic 050397 rev B prints its voltages with no signal (B+, Z, Y, X
// and the inverter's tail at TP26), its AC readings with a 1 kHz sine and
// the controls at half (TP23 into the inverter, TP24 on its plate, TP27 on
// a power tube's plate, TP29 on the speaker), and its output test: 16.3 V
// into 8 ohms at 5% distortion with presence at its lowest. Note 4 lets
// every reading vary 20%.

constexpr double kAmpRate = 96000.0;
constexpr int kAmpPeriod = 96; // 1 kHz
constexpr double kDrawnTolerance = 0.2;
// The preamp's draw from X: 47 V across R75's 10 k between Y and X.
constexpr double kPreampAmps = (392.0 - 345.0) / 10e3;

struct HotRod
{
    tubes::TriodeModel inverterTube;
    tubes::PentodeModel powerTube;
    amps::PushPullAmp amp;

    explicit HotRod(const speakers::DriverParameters* driver = nullptr)
    {
        inverterTube.Prepare(tubes::k12AX7);
        powerTube.Prepare(tubes::k6L6GC);
        amp.Build(inverterTube, powerTube, amps::HotRodDeluxe(), driver, speakers::Cabinet {});
        amp.Prepare(kAmpRate, kPreampAmps);
    }
};

bool Near(double got, double drawn, double tolerance) { return std::fabs(got / drawn - 1.0) < tolerance; }

void PowerAmpIdlesAsDrawn()
{
    const auto rod = std::make_unique<HotRod>();
    const auto& amp = rod->amp;
    const double cathode = amp.PlateCurrent(0) + amp.ScreenCurrent(0);
    std::printf("Hot Rod Deluxe idle: %.2f mA a tube at %.2f V bias; B+ %.1f V (431), Z %.1f (430), Y %.1f (392), "
                "X %.1f (345), tail %.2f (37.2)\n",
                cathode * 1e3, amp.BiasVolts(), amp.BPlus(), amp.ScreenSupply(), amp.InverterSupply(),
                amp.PreampSupply(), amp.InverterTail());
    // The secant sets the bias for side A; side B, with its own plate
    // resistor upstream, idles at the same grid voltage and so the same
    // current, to the secant's precision.
    CHECK(std::fabs(cathode - 0.030) < 1e-9);
    CHECK(std::fabs(amp.PlateCurrent(1) + amp.ScreenCurrent(1) - 0.030) < 1e-9);
    // The bias pot's wiper reads -50 V "for reference only".
    CHECK(Near(amp.BiasVolts(), -50.0, kDrawnTolerance));
    // 290UX's no-load voltage is good to 2%, and the leakage the model
    // leaves out only lowers the real B+: within 3% of the drawn figure.
    CHECK(Near(amp.BPlus(), 431.0, 0.03));
    CHECK(Near(amp.ScreenSupply(), 430.0, kDrawnTolerance));
    CHECK(Near(amp.InverterSupply(), 392.0, kDrawnTolerance));
    CHECK(Near(amp.PreampSupply(), 345.0, kDrawnTolerance));
    CHECK(Near(amp.InverterTail(), 37.2, kDrawnTolerance));
}

// Fundamental amplitudes by correlation over whole periods, after the
// supply and the coupling capacitors have settled.
struct Tone
{
    double in, inverterPlate, powerPlate, speaker, distortion;
};

Tone PlayTone(amps::PushPullAmp& amp, double peak)
{
    amp.Settle();
    const int settle = static_cast<int>(0.3 * kAmpRate) / kAmpPeriod * kAmpPeriod, measured = 20 * kAmpPeriod;
    std::complex<double> in = 0.0, inverterPlate = 0.0, powerPlate = 0.0, speaker = 0.0;
    double sum = 0.0, squares = 0.0;
    for (int n = 0; n < settle + measured; ++n)
    {
        const double phase = 2.0 * kPi * n / kAmpPeriod;
        const double drive = peak * std::sin(phase);
        const double out = amp.Process(drive, kPreampAmps);
        if (n < settle)
            continue;
        const std::complex<double> turn = std::polar(1.0, -phase);
        in += drive * turn;
        inverterPlate += amp.InverterPlate(0) * turn;
        powerPlate += amp.PowerPlate(0) * turn;
        speaker += out * turn;
        sum += out;
        squares += out * out;
    }
    const auto rms = [&](std::complex<double> z) { return std::abs(z) * 2.0 / measured / std::sqrt(2.0); };
    const double mean = sum / measured, total = std::sqrt(squares / measured - mean * mean);
    const double fundamental = rms(speaker);
    return {rms(in), rms(inverterPlate), rms(powerPlate), fundamental,
            std::sqrt(std::fmax(total * total - fundamental * fundamental, 0.0)) / fundamental};
}

void PowerAmpGainsAsDrawn()
{
    const auto rod = std::make_unique<HotRod>();
    rod->amp.SetPresence(0.5);
    const Tone t = PlayTone(rod->amp, 0.744 * std::sqrt(2.0));
    std::printf("Hot Rod Deluxe at 1 kHz: %.3f V in (TP23 0.744) gives %.2f V on the inverter's plate (TP24 11.5), "
                "%.2f V on a power plate (TP27 66.5), %.3f V on the speaker (TP29 5.34)\n",
                t.in, t.inverterPlate, t.powerPlate, t.speaker);
    CHECK(Near(t.inverterPlate, 11.5, kDrawnTolerance));
    CHECK(Near(t.powerPlate, 66.5, kDrawnTolerance));
    CHECK(Near(t.speaker, 5.34, kDrawnTolerance));
}

// The output test: the drive raised in 5% steps until distortion reaches
// 5%, with presence at its lowest, into 8 ohms.
void PowerAmpMeetsItsOutputTest()
{
    const auto rod = std::make_unique<HotRod>();
    rod->amp.SetPresence(0.0);
    Tone t {};
    for (double peak = 2.0; peak < 20.0; peak *= 1.05)
    {
        t = PlayTone(rod->amp, peak);
        if (t.distortion >= 0.05)
            break;
    }
    std::printf("Hot Rod Deluxe output test: %.2f V into 8 ohms (%.1f W) at %.2f%% distortion (16.3 V at 5%%)\n",
                t.speaker, t.speaker * t.speaker / 8.0, 100.0 * t.distortion);
    CHECK(t.distortion >= 0.05 && t.distortion < 0.08);
    CHECK(Near(t.speaker, 16.3, kDrawnTolerance));
}

// Into a speaker, settled silence stays still, and a second of hard
// clipping comes back to rest without ringing on. The rest is read as it
// stands: the solve's rounding leaves the speaker a constant 0.1 mV or so
// off zero, 80 dB below the 1 kHz reading above.
void PowerAmpRestsIntoASpeaker()
{
    const auto rod = std::make_unique<HotRod>(&speakers::kCelestionVintage30);
    auto& amp = rod->amp;
    const double idle = amp.BPlus();
    const double rest = amp.Process(0.0, kPreampAmps);
    double still = 0.0;
    for (int n = 0; n < static_cast<int>(kAmpRate); ++n)
        still = std::fmax(still, std::fabs(amp.Process(0.0, kPreampAmps) - rest));
    bool finite = true;
    for (int n = 0; n < static_cast<int>(kAmpRate); ++n)
        finite = finite && std::isfinite(amp.Process(20.0 * std::sin(2.0 * kPi * 110.0 * n / kAmpRate), kPreampAmps));
    double tail = 0.0;
    for (int n = 0; n < static_cast<int>(2.0 * kAmpRate); ++n)
    {
        const double out = amp.Process(0.0, kPreampAmps);
        finite = finite && std::isfinite(out);
        if (n >= static_cast<int>(1.5 * kAmpRate))
            tail = std::fmax(tail, std::fabs(out - rest));
    }
    std::printf("Hot Rod Deluxe into a Vintage 30: rest at %.2g V moves %.2g V in a second, and %.2g V half a second "
                "after a second of clipping; B+ back to %.2f V (%.2f)\n",
                rest, still, tail, amp.BPlus(), idle);
    CHECK(std::fabs(rest) < 1e-3);
    CHECK(still < 1e-9);
    CHECK(finite);
    CHECK(tail < 1e-3);
    CHECK(std::fabs(amp.BPlus() - idle) < 0.1);
}

// Development-machine figure, never a pass or fail.
void PowerAmpCost()
{
    const auto rod = std::make_unique<HotRod>(&speakers::kCelestionVintage30);
    const int n = static_cast<int>(kAmpRate);
    double sink = 0.0;
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i)
        sink += rod->amp.Process(3.0 * std::sin(2.0 * kPi * 220.0 * i / kAmpRate), kPreampAmps);
    const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count() / n;
    std::printf("The Hot Rod Deluxe's power amp costs %.0f ns a sample here (%g)\n", ns, sink * 0.0);
}

} // namespace

int main()
{
    StageSettlesAtItsOperatingPoint();
    StageGainMatchesItsSlopes();
    GridClipsIntoItsStopper();
    StageCost();
    PowerAmpIdlesAsDrawn();
    PowerAmpGainsAsDrawn();
    PowerAmpMeetsItsOutputTest();
    PowerAmpRestsIntoASpeaker();
    PowerAmpCost();
    return protocodus::dsp::testing::Finish("ProtocodusDSP.Amps");
}
