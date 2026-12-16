// ProtocodusDSP.Amps: TubeCircuit against operating points found here by
// bisection on the tube equations, small-signal gains from the tubes'
// slopes in closed form, and a grid clipping into its stopper integrated
// here by Runge-Kutta at 64 times the rate; the Hot Rod Deluxe's power amp
// against the voltages its schematic prints and its output test, and its
// preamp against the readings the same drawing prints for it.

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

// A 6L6 into a transformer's primary, solved for its voltages and for its
// currents: two forms of the same equations, each run to its own
// tolerance, agree. 400 V through the primary's 20 H and 100 ohms, with the
// 5 k its load reflects across it; the screen through 470 ohms; the grid
// through a 1.5 k stopper from -40 V and a 60 V, 440 Hz sine, so the tube
// cuts off, the inductance flies the plate far above the supply, and the
// grid conducts.
template <int Capacity>
struct SingleEndedStage
{
    static constexpr double kRate = 96000.0, kSupply = 400.0, kBias = -40.0, kSwing = 60.0, kHz = 440.0;
    amps::TubeCircuit<6, 1, 2, 1, Capacity> circuit;
    int supply = 0, drive = 0, plateOut = 0;

    SingleEndedStage(const tubes::PentodeModel& tube, bool forVoltages)
    {
        auto& c = circuit.Circuit();
        supply = c.AddVoltageInput(1);
        drive = c.AddVoltageInput(5);
        c.AddResistor(1, 6, 100.0);
        c.AddInductor(6, 2, 20.0);
        c.AddResistor(1, 2, 5e3);
        c.AddResistor(1, 3, 470.0);
        c.AddResistor(5, 4, 1.5e3);
        circuit.AddPentode(tube, 4, 2, 3, 0);
        plateOut = c.AddVoltageOutput(2);
        if (forVoltages)
            circuit.SolveForVoltages();
        circuit.SetInput(supply, kSupply);
        circuit.SetInput(drive, kBias);
        circuit.Prepare(kRate);
    }

    double Process(int n)
    {
        circuit.SetInput(drive, kBias + kSwing * std::sin(2.0 * kPi * kHz * n / kRate));
        circuit.Process();
        return circuit.Output(plateOut);
    }
};

void VoltagesSolveAsCurrents()
{
    tubes::PentodeModel tube;
    tube.Prepare(tubes::k6L6GC);
    using SingleEnded = SingleEndedStage<3>;
    SingleEnded currents(tube, false), voltages(tube, true);
    // One unused current slot forces the general solver on the identical
    // circuit. Compare throughout conduction, cutoff and grid clipping.
    SingleEndedStage<4> spare(tube, false);
    double worst = 0.0, low = 1e9, high = -1e9;
    const int samples = static_cast<int>(0.1 * SingleEnded::kRate);
    for (int n = 0; n < samples; ++n)
    {
        const double a = currents.Process(n), b = voltages.Process(n);
        const double s = spare.Process(n);
#if defined(PROTOCODUSDSP_SCALAR_LANES)
        // Scalar-lane arrays can contract FMA differently between fixed-bound
        // SolveCurrents<true> and runtime-bound SolveCurrents<false> (~1 ULP).
        CHECK(std::fabs(a - s) <= 1.0e-11);
#else
        CHECK(a == s);
#endif
        worst = std::fmax(worst, std::fabs(a - b));
        low = std::fmin(low, a);
        high = std::fmax(high, a);
    }
    std::printf("A 6L6 into 20 H: plate %.0f to %.0f V; solved for voltages, worst %.3g V from its currents\n", low,
                high, worst);
    CHECK(high > 1.5 * SingleEnded::kSupply); // the inductance flies the plate
    CHECK(worst < 1e-6 * (high - low));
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

// ---- The Hot Rod Deluxe's preamp ---------------------------------------
//
// Note 4 of the same drawing: Drive selected, every control at half, 4.0 mV
// at 1 kHz into input 1, readings with a 1 Mohm AC meter, each good to
// 20 %. The meter loads what it reads, about 5 % at a plate and 10 to 15 %
// at V2A's grid behind the tone stack and at the inverter's input behind
// 220 k (estimate, from those points' source impedances), so a reading
// alone would hold the model to the meter. A stage's gain, the ratio of
// the readings either side of it, cancels most of that: each is held to
// the drawn ratio within the note's 20 %. With no signal the drawing puts
// every cathode at 1.72 V.

struct HotRodFront
{
    tubes::TriodeModel tube;
    amps::HotRodPreamp preamp;

    explicit HotRodFront(amps::HotRodPreamp::Channel channel)
    {
        tube.Prepare(tubes::k12AX7EHX);
        preamp.Build(tube);
        preamp.SetChannel(channel);
        preamp.Prepare(kAmpRate, 345.0);
    }
};

struct TestPoint
{
    const char* name;
    double drawn, read;
};

void PreampMeetsNote4()
{
    const auto front = std::make_unique<HotRodFront>(amps::HotRodPreamp::Channel::Drive);
    auto& pre = front->preamp;
    double cathodes[4];
    for (int t = 0; t < 4; ++t)
        cathodes[t] = pre.Cathode(t);
    const int settle = static_cast<int>(0.5 * kAmpRate) / kAmpPeriod * kAmpPeriod, measured = 50 * kAmpPeriod;
    std::complex<double> sums[10] {};
    for (int n = 0; n < settle + measured; ++n)
    {
        const double phase = 2.0 * kPi * n / kAmpPeriod;
        const double in = 0.004 * std::sqrt(2.0) * std::sin(phase);
        const double out = pre.Process(in);
        if (n < settle)
            continue;
        const double v[10] = {in, pre.V1APlate(), pre.V1BGrid(), pre.V1BPlate(), pre.V2AGrid(),
                              pre.V2APlate(), pre.V2BGrid(), pre.V2BPlate(), pre.Send(), out};
        for (int k = 0; k < 10; ++k)
            sums[k] += v[k] * std::polar(1.0, -phase);
    }
    TestPoint points[10] = {{"TP1", 0.004}, {"TP2", 0.180}, {"TP4", 0.013}, {"TP5", 0.252},   {"TP7", 0.033},
                            {"TP8", 0.850}, {"TP10", 0.580}, {"TP11", 13.3}, {"TP13", 1.20}, {"TP23", 0.744}};
    for (int k = 0; k < 10; ++k)
        points[k].read = std::abs(sums[k]) * 2.0 / measured / std::sqrt(2.0);
    std::printf("Hot Rod Deluxe preamp, Note 4 (drawn):");
    for (const TestPoint& p : points)
        std::printf(" %s %.3g V (%.3g)", p.name, p.read, p.drawn);
    std::printf("\n  stage gains against the drawn:");
    for (int k = 1; k < 10; ++k)
    {
        const double ratio = (points[k].read / points[k - 1].read) / (points[k].drawn / points[k - 1].drawn);
        std::printf(" %s %.3f", points[k].name, ratio);
        CHECK(Near(ratio, 1.0, kDrawnTolerance));
    }
    std::printf("; cathodes %.2f %.2f %.2f %.2f V (1.72)\n", cathodes[0], cathodes[1], cathodes[2], cathodes[3]);
    for (double cathode : cathodes)
        CHECK(Near(cathode, 1.72, kDrawnTolerance));
}

// The fundamental at the inverter's input for a sine at input 1.
double PreampGain(amps::HotRodPreamp& pre, double peak)
{
    pre.Settle();
    const int settle = static_cast<int>(0.3 * kAmpRate) / kAmpPeriod * kAmpPeriod, measured = 20 * kAmpPeriod;
    std::complex<double> sum = 0.0;
    for (int n = 0; n < settle + measured; ++n)
    {
        const double phase = 2.0 * kPi * n / kAmpPeriod;
        const double out = pre.Process(peak * std::sin(phase));
        if (n >= settle)
            sum += out * std::polar(1.0, -phase);
    }
    return std::abs(sum) * 2.0 / measured / peak;
}

// Normal, Drive and More Drive each add gain to the one before, and the
// zeners hold K2A's common within their 15 V (spec: 1N5245B) and a
// junction's forward drop, however hard the guitar.
void PreampChannelsAndZeners()
{
    using Channel = amps::HotRodPreamp::Channel;
    double gains[3];
    for (int c = 0; c < 3; ++c)
    {
        const auto front = std::make_unique<HotRodFront>(static_cast<Channel>(c));
        gains[c] = PreampGain(front->preamp, 0.5e-3);
    }
    const auto front = std::make_unique<HotRodFront>(Channel::MoreDrive);
    auto& pre = front->preamp;
    amps::HotRodPreamp::Controls loud;
    loud.drive = loud.master = 1.0;
    pre.SetControls(loud);
    pre.Settle();
    double peak = 0.0;
    bool finite = true;
    for (int n = 0; n < static_cast<int>(kAmpRate); ++n)
    {
        const double out = pre.Process(2.0 * std::sin(2.0 * kPi * 82.4 * n / kAmpRate));
        finite = finite && std::isfinite(out);
        peak = std::fmax(peak, std::fabs(pre.Send()));
    }
    std::printf("Hot Rod Deluxe preamp at 1 kHz: Normal %.1f, Drive %.0f, More Drive %.0f times; "
                "K2A's common peaks at %.2f V with 2 V of guitar\n",
                gains[0], gains[1], gains[2], peak);
    CHECK(gains[0] < gains[1] && gains[1] < gains[2]);
    CHECK(finite);
    CHECK(peak > 15.0 && peak < 15.8);
}

// Development-machine figure, never a pass or fail.
void PreampCost()
{
    const auto front = std::make_unique<HotRodFront>(amps::HotRodPreamp::Channel::MoreDrive);
    const int n = static_cast<int>(kAmpRate);
    double sink = 0.0;
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i)
        sink += front->preamp.Process(0.2 * std::sin(2.0 * kPi * 220.0 * i / kAmpRate));
    const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count() / n;
    std::printf("The Hot Rod Deluxe's preamp costs %.0f ns a sample here (%g)\n", ns, sink * 0.0);
}

void BassAmplifierModelsAndChannels()
{
    static_assert(alignof(amps::BassAmplifier) <= 8, "Rack heap alignment");
    tubes::TriodeModel preampTube, inverterTube, studioPreampTube, rockDriverTube;
    tubes::PentodeModel tube6L6, tube6550;
    preampTube.Prepare(tubes::k12AX7EHX);
    inverterTube.Prepare(tubes::k12AX7);
    studioPreampTube.Prepare(tubes::k6SL7);
    rockDriverTube.Prepare(tubes::k12AU7);
    tube6L6.Prepare(tubes::k6L6GC);
    tube6550.Prepare(tubes::InParallel(tubes::k6550, 3));

    double studioIdleBPlus = 0.0, rockIdleBPlus = 0.0;
    double studioIdleScreen = 0.0, rockIdleScreen = 0.0;
    {
        auto amp = std::make_unique<amps::BassAmplifier>();
        amp->Build(preampTube, inverterTube, tube6L6, tube6550, speakers::kBass15Driver, {1, 1, 0.14},
                   &studioPreampTube, &rockDriverTube);
        amp->Prepare(96000.0);

        amp->SetModel(amps::BassModel::TubeStudio);
        const auto& studioPwr = amp->ActivePowerAmp();
        studioIdleBPlus = studioPwr.BPlus();
        studioIdleScreen = studioPwr.ScreenSupply();
        const double studioCathode = studioPwr.PlateCurrent(0) + studioPwr.ScreenCurrent(0);
        CHECK(std::fabs(studioCathode - 0.035) < 1.0e-9);
        CHECK(std::isfinite(studioPwr.BiasVolts()) && studioIdleBPlus > 350.0 && studioIdleBPlus < 450.0);

        amp->SetModel(amps::BassModel::RockStack);
        const auto& rockPwr = amp->ActivePowerAmp();
        rockIdleBPlus = rockPwr.BPlus();
        rockIdleScreen = rockPwr.ScreenSupply();
        const double rockPerTubeCathode = (rockPwr.PlateCurrent(0) + rockPwr.ScreenCurrent(0)) / 3.0;
        CHECK(std::fabs(rockPerTubeCathode - 0.035) < 1.0e-9);
        CHECK(std::isfinite(rockPwr.BiasVolts()) && rockIdleBPlus > 500.0 && rockIdleBPlus < 600.0);
        std::printf("Bass power idle: TubeStudio B+ %.1f V (35 mA/tube, bias %.2f V); "
                    "RockStack B+ %.1f V (35 mA/tube x6, bias %.2f V)\n",
                    studioIdleBPlus, studioPwr.BiasVolts(), rockIdleBPlus, rockPwr.BiasVolts());
    }

    auto measureThd = [](amps::BassAmplifier& amp, double driveVolts) {
        const int period = 960; // 100 Hz at 96 kHz
        const int settle = 10 * period, measure = 8 * period;
        std::complex<double> fund = 0.0;
        double sum = 0.0, squares = 0.0;
        for (int n = 0; n < settle + measure; ++n)
        {
            const double phase = 2.0 * kPi * n / period;
            const double v = amp.Process(driveVolts * std::sin(phase));
            CHECK(std::isfinite(v));
            if (n < settle)
                continue;
            fund += v * std::polar(1.0, -phase);
            sum += v;
            squares += v * v;
        }
        const double mean = sum / measure;
        const double totalRms = std::sqrt(std::fmax(squares / measure - mean * mean, 0.0));
        const double fundRms = std::abs(fund) * 2.0 / measure / std::sqrt(2.0);
        return std::sqrt(std::fmax(totalRms * totalRms - fundRms * fundRms, 0.0)) / std::fmax(fundRms, 1.0e-12);
    };

    double studioSagDrop = 0.0, rockSagDrop = 0.0;
    for (auto model : {amps::BassModel::TubeStudio, amps::BassModel::RockStack, amps::BassModel::SolidPunch})
    {
        auto amp = std::make_unique<amps::BassAmplifier>();
        amp->Build(preampTube, inverterTube, tube6L6, tube6550, speakers::kBass15Driver, {1, 1, 0.14},
                   &studioPreampTube, &rockDriverTube);
        amp->Prepare(96000.0);
        amp->SetModel(model);
        double cleanRms = 0.0, odRms = 0.0, distRms = 0.0;
        const int n = 9600;
        auto runChannel = [&](amps::BassChannel ch, double gain) {
            amp->Reset();
            amp->SetChannel(ch);
            amp->SetControls({gain, 0.5, 0.5, 0.5, 0.5, 0.5});
            double sum = 0.0;
            bool finite = true;
            for (int i = 0; i < n; ++i)
            {
                const double v = amp->Process(0.32 * std::sin(2.0 * kPi * 82.4 * i / 96000.0));
                finite = finite && std::isfinite(v);
                if (i >= n / 2)
                    sum += v * v;
            }
            CHECK(finite);
            return std::sqrt(sum / (n / 2));
        };
        cleanRms = runChannel(amps::BassChannel::Clean, 0.5);
        odRms = runChannel(amps::BassChannel::Overdrive, 0.7);
        distRms = runChannel(amps::BassChannel::Distortion, 0.8);
        CHECK(cleanRms > 1.0e-4 && odRms > 1.0e-4 && distRms > 1.0e-4);

        // Harmonic distortion progression: Clean < Overdrive < Distortion.
        amp->Reset();
        amp->SetChannel(amps::BassChannel::Clean);
        amp->SetControls({0.5, 0.5, 0.5, 0.5, 0.5, 0.5});
        const double thdClean = measureThd(*amp, 0.35);
        amp->SetChannel(amps::BassChannel::Overdrive);
        amp->SetControls({0.7, 0.5, 0.5, 0.5, 0.5, 0.5});
        const double thdOd = measureThd(*amp, 0.35);
        amp->SetChannel(amps::BassChannel::Distortion);
        amp->SetControls({0.9, 0.5, 0.5, 0.5, 0.5, 0.65});
        const double thdDist = measureThd(*amp, 0.55);
        std::printf("  BassAmp THD (model %d): Clean %.2f%%, OD %.2f%%, Dist %.2f%%\n",
                    static_cast<int>(model), 100.0 * thdClean, 100.0 * thdOd, 100.0 * thdDist);
        CHECK(thdClean < thdOd && thdOd < thdDist);

        if (model == amps::BassModel::TubeStudio)
            studioSagDrop = studioIdleScreen - amp->ActivePowerAmp().ScreenSupply();
        else if (model == amps::BassModel::RockStack)
            rockSagDrop = rockIdleScreen - amp->ActivePowerAmp().ScreenSupply();

        // Contour scoops ~400 Hz when turned up.
        auto run400 = [&](double contour) {
            amp->Reset();
            amp->SetChannel(amps::BassChannel::Clean);
            amp->SetControls({0.3, 0.5, 0.5, 0.5, contour, 0.5});
            double sum = 0.0;
            for (int i = 0; i < n; ++i)
            {
                const double v = amp->Process(0.1 * std::sin(2.0 * kPi * 400.0 * i / 96000.0));
                if (i >= n / 2)
                    sum += v * v;
            }
            return std::sqrt(sum / (n / 2));
        };
        CHECK(run400(1.0) < run400(0.0));

        if (model == amps::BassModel::SolidPunch)
        {
            // A sealed 8x10 has two cones in series per branch. At the
            // terminals V/2 = Bl u + (Re + jw Le) i, with Bl i = Zm u.
            // Test the complex ratio so preamp gain, sag and distortion
            // cancel. The 0.25 ohm source resistor is outside this load.
            constexpr auto d = speakers::kBass10SealedDriver;
            constexpr speakers::Cabinet cab {2, 4, 0.028};
            amp->SetLoad(d, cab);
            amp->Reset();
            constexpr int period = 240; // 400 Hz at 96 kHz
            std::complex<double> volts {}, velocity {};
            for (int i = 0; i < 96000; ++i)
            {
                const double phase = 2.0 * kPi * i / period;
                double terminal = 0.0;
                const double u = amp->Process(0.1 * std::sin(phase), &terminal);
                if (i >= 86400)
                {
                    const auto basis = std::polar(1.0, -phase);
                    volts += terminal * basis;
                    velocity += u * basis;
                }
            }
            const std::complex<double> jw(0.0, 2.0 * 96000.0 * std::tan(kPi / period));
            const double stiffness = 1.0 / d.Cms() + speakers::kAirDensity * speakers::kSoundSpeed
                * speakers::kSoundSpeed * d.sd * d.sd / cab.volumePerDriver;
            const auto zm = jw * d.mms + d.Rms() + stiffness / jw;
            const auto expected = double(cab.series) * (d.bl + (d.re + jw * d.le) * zm / d.bl);
            const double error = std::abs(volts / velocity / expected - 1.0);
            std::printf("SolidPunch terminal voltage relative error %.3g\n", error);
            CHECK(std::abs(velocity) > 1e-3);
            CHECK(error < 1e-6);
        }
        else
        {
            amp->Settle();
            amp->Reset();
            amp->SetChannel(amps::BassChannel::Clean);
            amp->SetControls({0.5, 0.5, 0.5, 0.5, 0.5, 0.5});
            double sink = 0.0;
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < 48000; ++i)
                sink += amp->Process(0.3 * std::sin(2.0 * kPi * 82.4 * i / 96000.0));
            const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count() / 48000.0;
            std::printf("  BassAmp model %d costs %.0f ns/sample at 96 kHz (%g)\n",
                        static_cast<int>(model), ns, sink * 0.0);
        }
    }
    std::printf("Bass B+ screen sag under heavy drive: TubeStudio -%.2f V vs RockStack -%.2f V\n",
                studioSagDrop, rockSagDrop);
    CHECK(studioSagDrop > 1.0 && rockSagDrop > 0.1 && studioSagDrop > rockSagDrop);
    std::printf("BassAmplifier: TubeStudio/RockStack/SolidPunch Clean/OD/Dist and Contour verified\n");
}

void HotRodPreampResetRestoresSettledIdle()
{
    tubes::TriodeModel triode;
    triode.Prepare(tubes::k12AX7EHX);
    auto preamp = std::make_unique<amps::HotRodPreamp>();
    preamp->Build(triode);
    preamp->Prepare(96000.0, 345.0);
    preamp->SetChannel(amps::HotRodPreamp::Channel::MoreDrive);
    preamp->SetControls({0.9, 0.8, 0.6, 0.4, 0.7, 0.5});
    preamp->Settle();
    preamp->Settle();

    // Fresh idle reference at the active controls.
    auto fresh = std::make_unique<amps::HotRodPreamp>();
    fresh->Build(triode);
    fresh->Prepare(96000.0, 345.0);
    fresh->SetChannel(amps::HotRodPreamp::Channel::MoreDrive);
    fresh->SetControls({0.9, 0.8, 0.6, 0.4, 0.7, 0.5});
    fresh->Settle();

    // Drive preamp hard into grid/zener clipping, charging coupling capacitors.
    for (int i = 0; i < 4000; ++i)
        (void)preamp->Process(1.5 * std::sin(2.0 * kPi * 220.0 * i / 96000.0));

    // O(1) Reset restores the settled operating point cleanly.
    preamp->Reset();
    const double got = preamp->Process(0.0);
    const double want = fresh->Process(0.0);
    CHECK(std::fabs(got - want) < 1.0e-6);
    CHECK(std::fabs(preamp->V1APlate() - fresh->V1APlate()) < 1.0e-5);
    CHECK(std::fabs(preamp->V2BPlate() - fresh->V2BPlate()) < 1.0e-5);
}

template <typename PreampType, typename ChannelType>
void VerifyAmpDesign(const char* label, const tubes::TriodeModel& preampTube, const tubes::TriodeModel& invTube,
                     const tubes::PentodeModel& pwrTubes, const amps::PushPullDesign& design, double minBPlus,
                     double maxBPlus)
{
    auto preamp = std::make_unique<PreampType>();
    auto power = std::make_unique<amps::PushPullAmp>();
    preamp->Build(preampTube);
    power->Build(invTube, pwrTubes, design, &speakers::kCelestionG12T75, {2, 2, 0.03});
    power->Prepare(96000.0, 3.0e-3);
    preamp->Prepare(96000.0, power->PreampSupply());
    power->SetPresence(0.5);
    CHECK(power->BPlus() > minBPlus && power->BPlus() < maxBPlus);

    double thd[3] {};
    int chIdx = 0;
    for (ChannelType ch : {ChannelType::Normal, ChannelType::Drive, ChannelType::MoreDrive})
    {
        preamp->Reset();
        power->Reset();
        preamp->SetChannel(ch);
        preamp->SetControls({0.7, 0.7, 0.5, 0.5, 0.5, 0.5});
        const int period = 960;
        const int settle = 8 * period, measure = 6 * period;
        std::complex<double> fund = 0.0;
        double sum = 0.0, sq = 0.0;
        for (int n = 0; n < settle + measure; ++n)
        {
            const double ph = 2.0 * kPi * n / period;
            preamp->SetSupply(power->PreampSupply());
            const double drv = preamp->Process(0.28 * std::sin(ph));
            const double v = power->Process(drv, preamp->SupplyCurrent());
            CHECK(std::isfinite(v));
            if (n < settle)
                continue;
            fund += v * std::polar(1.0, -ph);
            sum += v;
            sq += v * v;
        }
        const double mean = sum / measure;
        const double totalRms = std::sqrt(std::fmax(sq / measure - mean * mean, 0.0));
        const double fundRms = std::abs(fund) * 2.0 / measure / std::sqrt(2.0);
        thd[chIdx++] = std::sqrt(std::fmax(totalRms * totalRms - fundRms * fundRms, 0.0)) / std::fmax(fundRms, 1.0e-12);
    }
    std::printf("%s THD: Normal %.2f%%, Drive %.2f%%, MoreDrive %.2f%%\n",
                label, 100.0 * thd[0], 100.0 * thd[1], 100.0 * thd[2]);
    CHECK(thd[0] < thd[1] && thd[1] < thd[2]);

    // Tone stack response: boosting treble lifts 2.5 kHz relative to 0 treble.
    auto runTone = [&](double f, double bass, double treble) {
        preamp->Reset();
        power->Reset();
        preamp->SetChannel(ChannelType::Normal);
        preamp->SetControls({0.35, 0.35, treble, bass, 0.5, 0.5});
        double rms = 0.0;
        for (int n = 0; n < 9600; ++n)
        {
            preamp->SetSupply(power->PreampSupply());
            const double drv = preamp->Process(0.08 * std::sin(2.0 * kPi * f * n / 96000.0));
            const double v = power->Process(drv, preamp->SupplyCurrent());
            if (n >= 4800)
                rms += v * v;
        }
        return std::sqrt(rms / 4800);
    };
    CHECK(runTone(2500.0, 0.5, 1.0) > runTone(2500.0, 0.5, 0.0));
    CHECK(runTone(80.0, 1.0, 0.5) > runTone(80.0, 0.0, 0.5));

    // O(1) Reset determinism.
    preamp->Reset();
    power->Reset();
    const double a = preamp->Process(0.0);
    preamp->Reset();
    power->Reset();
    const double b = preamp->Process(0.0);
    CHECK(std::fabs(a - b) < 1.0e-12);
}

void BritishAndCaliforniaAmpsWork()
{
    tubes::TriodeModel preampTube, invTube;
    preampTube.Prepare(tubes::k12AX7EHX);
    invTube.Prepare(tubes::k12AX7);
    tubes::PentodeModel el34, l6x2;
    el34.Prepare(tubes::kEL34);
    l6x2.Prepare(tubes::InParallel(tubes::k6L6GC, 2));

    VerifyAmpDesign<amps::BritishPreamp, amps::BritishPreamp::Channel>(
        "British50", preampTube, invTube, el34, amps::British50(), 400.0, 470.0);
    VerifyAmpDesign<amps::CaliforniaPreamp, amps::CaliforniaPreamp::Channel>(
        "California100", preampTube, invTube, l6x2, amps::California100(), 450.0, 520.0);
}

void BassAmpEqSlewIsClickFree()
{
    tubes::TriodeModel preampTube, invTube, t6sl7, t12au7;
    preampTube.Prepare(tubes::k12AX7EHX);
    invTube.Prepare(tubes::k12AX7);
    t6sl7.Prepare(tubes::k6SL7);
    t12au7.Prepare(tubes::k12AU7);
    tubes::PentodeModel p6l6, p6550;
    p6l6.Prepare(tubes::k6L6GC);
    p6550.Prepare(tubes::InParallel(tubes::k6550, 3));

    auto amp = std::make_unique<amps::BassAmplifier>();
    amp->Build(preampTube, invTube, p6l6, p6550, speakers::kBass15Driver, {1, 1, 0.16, 42.0, 5.5}, &t6sl7, &t12au7);
    amp->Prepare(96000.0);

    for (auto model : {amps::BassModel::TubeStudio, amps::BassModel::RockStack, amps::BassModel::SolidPunch})
    {
        amp->SetModel(model);
        amp->Reset();
        double prev = 0.0, maxDiff = 0.0;
        for (int n = 0; n < 4800; ++n)
        {
            const double t = static_cast<double>(n) / 4800.0;
            if ((n % 16) == 0)
                amp->SetControls({0.5, t, 1.0 - t, t, 0.5, 0.5});
            const double y = amp->Process(0.2 * std::sin(2.0 * kPi * 110.0 * n / 96000.0));
            CHECK(std::isfinite(y));
            if (n > 200)
                maxDiff = std::fmax(maxDiff, std::fabs(y - prev));
            prev = y;
        }
        CHECK(maxDiff < 0.08);
    }

    // Switching TubeStudio -> RockStack -> TubeStudio preserves exact TubeStudio idle point.
    amp->SetModel(amps::BassModel::TubeStudio);
    amp->Reset();
    const double s0 = amp->Process(0.0);
    amp->SetModel(amps::BassModel::RockStack);
    for (int i = 0; i < 64; ++i)
        (void)amp->Process(0.3 * std::sin(2.0 * kPi * 100.0 * i / 96000.0));
    amp->SetModel(amps::BassModel::TubeStudio);
    amp->Reset();
    const double s1 = amp->Process(0.0);
    CHECK(std::fabs(s0 - s1) < 1.0e-12);
}

void PowerAmpFastImplicitAndModeSwitch()
{
    static_assert(alignof(amps::PushPullAmp) <= 8, "Rack heap alignment");
    tubes::TriodeModel inv;
    inv.Prepare(tubes::k12AX7);
    tubes::PentodeModel p6l6, pEl34, pQuad;
    p6l6.Prepare(tubes::k6L6GC);
    pEl34.Prepare(tubes::kEL34);
    pQuad.Prepare(tubes::InParallel(tubes::k6L6GC, 2));

    struct DesignCase
    {
        const tubes::PentodeModel* tubes;
        amps::PushPullDesign design;
        const speakers::DriverParameters* driver;
        speakers::Cabinet cab;
    };
    const DesignCase cases[3] = {
        {&p6l6, amps::HotRodDeluxe(), &speakers::kCelestionAType, {}},
        {&pEl34, amps::British50(), &speakers::kCelestionG12T75, {2, 2, 0.03}},
        {&pQuad, amps::California100(), &speakers::kCelestionVintage30, {2, 2, 0.03}},
    };

    for (const auto& c : cases)
    {
        auto full = std::make_unique<amps::PushPullAmp>();
        auto fast = std::make_unique<amps::PushPullAmp>();
        CHECK(full->Mode() == amps::PowerAmpMode::FullCircuit);
        full->Build(inv, *c.tubes, c.design, c.driver, c.cab);
        fast->Build(inv, *c.tubes, c.design, c.driver, c.cab);
        fast->SetMode(amps::PowerAmpMode::FastImplicit);
        CHECK(fast->Mode() == amps::PowerAmpMode::FastImplicit);
        full->Prepare(48000.0, 3.5e-3);
        fast->Prepare(48000.0, 3.5e-3);
        full->SetPresence(0.5);
        fast->SetPresence(0.5);

        CHECK(std::fabs(fast->BPlus() - full->BPlus()) < 2.0);
        CHECK(std::fabs(fast->BiasVolts() - full->BiasVolts()) < 0.5);

        // 1 kHz gain match within tolerance
        constexpr int period = 48;
        constexpr int settle = 10 * period;
        constexpr int measure = 10 * period;
        std::complex<double> fundFull = 0.0, fundFast = 0.0;
        for (int n = 0; n < settle + measure; ++n)
        {
            const double ph = 2.0 * kPi * n / period;
            const double drv = 1.0 * std::sin(ph);
            const double vFull = full->Process(drv, 3.5e-3);
            const double vFast = fast->Process(drv, 3.5e-3);
            CHECK(std::isfinite(vFull) && std::isfinite(vFast));
            if (n >= settle)
            {
                const auto turn = std::polar(1.0, -ph);
                fundFull += vFull * turn;
                fundFast += vFast * turn;
            }
        }
        const double gainFull = std::abs(fundFull);
        const double gainFast = std::abs(fundFast);
        CHECK(gainFull > 1.0 && Near(gainFast, gainFull, 0.10));

        // Heavy-drive stability + O(1) Reset determinism
        for (int n = 0; n < 2400; ++n)
        {
            const double v = fast->Process(35.0 * std::sin(2.0 * kPi * 110.0 * n / 48000.0), 4.0e-3);
            CHECK(std::isfinite(v));
        }
        fast->Reset();
        const double r0 = fast->Process(0.0, 3.5e-3);
        fast->Reset();
        const double r1 = fast->Process(0.0, 3.5e-3);
        CHECK(std::fabs(r0 - r1) < 1.0e-12);

        // NaN recovery on drive and preampAmps
        const double nanVal = std::numeric_limits<double>::quiet_NaN();
        (void)fast->Process(nanVal, nanVal);
        for (int n = 0; n < 128; ++n)
        {
            const double rec = fast->Process(0.5 * std::sin(2.0 * kPi * 220.0 * n / 48000.0), 3.5e-3);
            CHECK(std::isfinite(rec));
        }
    }

    // Switching FastImplicit -> update load & presence -> SetMode(FullCircuit) syncs dirty full circuit cleanly.
    auto sw = std::make_unique<amps::PushPullAmp>();
    sw->Build(inv, p6l6, amps::HotRodDeluxe(), &speakers::kCelestionAType, {});
    sw->SetMode(amps::PowerAmpMode::FastImplicit);
    sw->Prepare(48000.0, 3.5e-3);
    sw->SetPresence(0.9);
    sw->SetLoad(speakers::kCelestionVintage30, {2, 2, 0.03});
    for (int n = 0; n < 256; ++n)
        CHECK(std::isfinite(sw->Process(2.0 * std::sin(2.0 * kPi * 220.0 * n / 48000.0), 3.5e-3)));
    sw->SetMode(amps::PowerAmpMode::FullCircuit);
    CHECK(sw->Mode() == amps::PowerAmpMode::FullCircuit);
    for (int n = 0; n < 256; ++n)
        CHECK(std::isfinite(sw->Process(2.0 * std::sin(2.0 * kPi * 220.0 * n / 48000.0), 3.5e-3)));
    std::printf("PowerAmp FastImplicit & FullCircuit mode switching verified\n");
}

void AdversarialAmpsRecoveryAndLifecycle()
{
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double pinf = std::numeric_limits<double>::infinity();
    const double ninf = -pinf;

    // 1. TubeCircuit: NaN / +-Inf / 1e20 injection + clean recovery.
    {
        Stage stage;
        for (double bad : {qnan, pinf, ninf, 1.0e20, -1.0e20})
        {
            stage.circuit.SetInput(stage.grid, bad);
            stage.circuit.Process();
            CHECK(std::isfinite(stage.circuit.Output(stage.plateOut)));
            CHECK(std::isfinite(stage.circuit.Output(stage.cathodeOut)));
        }
        double peak = 0.0;
        for (int n = 0; n < 4096; ++n)
        {
            stage.circuit.SetInput(stage.grid, 0.2 * std::sin(2.0 * kPi * 440.0 * n / Stage::kSupply));
            stage.circuit.Process();
            const double vp = stage.circuit.Output(stage.plateOut);
            CHECK(std::isfinite(vp));
            peak = std::fmax(peak, std::fabs(vp));
        }
        CHECK(peak > 100.0 && peak < 400.0);
    }

    tubes::TriodeModel preampTube, invTube, t6sl7, t12au7;
    preampTube.Prepare(tubes::k12AX7EHX);
    invTube.Prepare(tubes::k12AX7);
    t6sl7.Prepare(tubes::k6SL7);
    t12au7.Prepare(tubes::k12AU7);
    tubes::PentodeModel p6l6, p6550;
    p6l6.Prepare(tubes::k6L6GC);
    p6550.Prepare(tubes::InParallel(tubes::k6550, 3));

    // 2. HotRodPreamp / BritishPreamp / CaliforniaPreamp: NaN / Inf / 1e20 recovery & re-Prepare bit-exactness.
    {
        auto hot = std::make_unique<amps::HotRodPreamp>();
        hot->Build(preampTube);
        hot->Prepare(48000.0, 345.0);
        for (double bad : {qnan, pinf, ninf, 1.0e20, -1.0e20})
        {
            CHECK(std::isfinite(hot->Process(bad)));
            CHECK(std::isfinite(hot->SupplyCurrent()));
        }
        double tailPeak = 0.0;
        for (int n = 0; n < 48000; ++n)
        {
            const double y = hot->Process(0.0);
            CHECK(std::isfinite(y));
            if (n >= 47000)
                tailPeak = std::fmax(tailPeak, std::fabs(y));
        }
        CHECK(tailPeak < 1.0);

        // W5: re-Prepare(96k -> 48k) matches fresh Prepare(48k) bit-for-bit.
        auto reprep = std::make_unique<amps::HotRodPreamp>();
        auto fresh = std::make_unique<amps::HotRodPreamp>();
        reprep->Build(preampTube);
        fresh->Build(preampTube);
        reprep->Prepare(96000.0, 345.0);
        for (int n = 0; n < 256; ++n)
            (void)reprep->Process(0.5 * std::sin(2.0 * kPi * 440.0 * n / 96000.0));
        reprep->Prepare(48000.0, 345.0);
        fresh->Prepare(48000.0, 345.0);
        for (int n = 0; n < 64; ++n)
        {
            const double x = 0.1 * std::sin(2.0 * kPi * 330.0 * n / 48000.0);
            CHECK(reprep->Process(x) == fresh->Process(x));
        }

        auto brit = std::make_unique<amps::BritishPreamp>();
        brit->Build(preampTube);
        brit->Prepare(48000.0, 345.0);
        auto cali = std::make_unique<amps::CaliforniaPreamp>();
        cali->Build(preampTube);
        cali->Prepare(48000.0, 345.0);
        for (double bad : {qnan, pinf, ninf, 1.0e20, -1.0e20})
        {
            CHECK(std::isfinite(brit->Process(bad)));
            CHECK(std::isfinite(cali->Process(bad)));
        }
        double britTail = 0.0, caliTail = 0.0;
        for (int n = 0; n < 48000; ++n)
        {
            const double yb = brit->Process(0.0);
            const double yc = cali->Process(0.0);
            CHECK(std::isfinite(yb) && std::isfinite(yc));
            if (n >= 47000)
            {
                britTail = std::fmax(britTail, std::fabs(yb));
                caliTail = std::fmax(caliTail, std::fabs(yc));
            }
        }
        CHECK(britTail < 1.0 && caliTail < 1.0);
    }

    // 3. PushPullAmp FullCircuit & FastImplicit: NaN / Inf / 1e8 / 1e20 recovery, Reset bit-exact, SetPresence before Prepare.
    {
        for (auto mode : {amps::PowerAmpMode::FullCircuit, amps::PowerAmpMode::FastImplicit})
        {
            auto amp = std::make_unique<amps::PushPullAmp>();
            amp->Build(invTube, p6l6, amps::HotRodDeluxe(), &speakers::kCelestionAType, {});
            amp->SetMode(mode);
            amp->Prepare(48000.0, kPreampAmps);
            for (double bad : {qnan, pinf, ninf, 1.0e8, 1.0e20, -1.0e20})
            {
                CHECK(std::isfinite(amp->Process(bad, kPreampAmps)));
                CHECK(std::isfinite(amp->Process(0.0, bad)));
                CHECK(std::isfinite(amp->ConeVelocity()));
            }
            double peak = 0.0;
            for (int n = 0; n < 2048; ++n)
            {
                const double v = amp->Process(1.0 * std::sin(2.0 * kPi * 220.0 * n / 48000.0), kPreampAmps);
                CHECK(std::isfinite(v));
                if (n >= 1024)
                    peak = std::fmax(peak, std::fabs(v));
            }
            CHECK(peak > 0.5 && peak < 100.0);
        }

        // W5: FullCircuit Reset() is bit-exact vs fresh instance (RestoreIdle clears factored).
        auto a = std::make_unique<amps::PushPullAmp>();
        auto b = std::make_unique<amps::PushPullAmp>();
        a->Build(invTube, p6l6, amps::HotRodDeluxe(), &speakers::kCelestionAType, {});
        b->Build(invTube, p6l6, amps::HotRodDeluxe(), &speakers::kCelestionAType, {});
        a->Prepare(48000.0, kPreampAmps);
        b->Prepare(48000.0, kPreampAmps);
        for (int n = 0; n < 256; ++n)
            (void)a->Process(4.0 * std::sin(2.0 * kPi * 440.0 * n / 48000.0), kPreampAmps);
        a->Reset();
        for (int n = 0; n < 128; ++n)
        {
            const double x = 0.5 * std::sin(2.0 * kPi * 330.0 * n / 48000.0);
            CHECK(a->Process(x, kPreampAmps) == b->Process(x, kPreampAmps));
        }

        // W5: SetPresence called before Build/Prepare is preserved after Prepare (not stuck at 0).
        auto preBefore = std::make_unique<amps::PushPullAmp>();
        auto preAfter = std::make_unique<amps::PushPullAmp>();
        preBefore->SetPresence(0.95);
        preBefore->Build(invTube, p6l6, amps::HotRodDeluxe(), nullptr, {});
        preBefore->Prepare(48000.0, kPreampAmps);
        preBefore->SetPresence(0.95); // same value again must not stay stuck at 0

        preAfter->Build(invTube, p6l6, amps::HotRodDeluxe(), nullptr, {});
        preAfter->Prepare(48000.0, kPreampAmps);
        preAfter->SetPresence(0.95);
        preAfter->Settle();
        for (int n = 0; n < 256; ++n)
        {
            const double x = 0.5 * std::sin(2.0 * kPi * 4000.0 * n / 48000.0);
            CHECK(std::fabs(preBefore->Process(x, kPreampAmps) - preAfter->Process(x, kPreampAmps)) < 1.0e-12);
        }
    }

    // 4. BassAmplifier (TubeStudio, RockStack, SolidPunch): pre-Build/pre-Prepare guards, NaN / Inf / 1e7 / 1e15 / 1e20 recovery.
    {
        auto preBass = std::make_unique<amps::BassAmplifier>();
        const amps::BassAmplifier::Controls preCtrl {0.7, 0.6, 0.4, 0.7, 0.3, 0.8};
        preBass->SetModel(amps::BassModel::RockStack);
        preBass->SetChannel(amps::BassChannel::Overdrive);
        preBass->SetControls(preCtrl);
        preBass->Reset();
        double vSpkUnbuilt = 1.0;
        CHECK(preBass->Process(0.5, &vSpkUnbuilt) == 0.0 && vSpkUnbuilt == 0.0);
        preBass->Build(preampTube, invTube, p6l6, p6550, speakers::kBass15Driver, {1, 1, 0.16, 42.0, 5.5}, &t6sl7, &t12au7);
        vSpkUnbuilt = 1.0;
        CHECK(preBass->Process(0.5, &vSpkUnbuilt) == 0.0 && vSpkUnbuilt == 0.0);
        preBass->Prepare(48000.0);

        auto refBass = std::make_unique<amps::BassAmplifier>();
        refBass->Build(preampTube, invTube, p6l6, p6550, speakers::kBass15Driver, {1, 1, 0.16, 42.0, 5.5}, &t6sl7, &t12au7);
        refBass->Prepare(48000.0);
        refBass->SetModel(amps::BassModel::RockStack);
        refBass->SetChannel(amps::BassChannel::Overdrive);
        refBass->SetControls(preCtrl);
        for (int n = 0; n < 256; ++n)
        {
            const double x = 0.15 * std::sin(2.0 * kPi * 110.0 * n / 48000.0);
            double vPre = 0.0, vRef = 0.0;
            const double yPre = preBass->Process(x, &vPre);
            const double yRef = refBass->Process(x, &vRef);
            CHECK(yPre == yRef && vPre == vRef);
        }

        auto bass = std::make_unique<amps::BassAmplifier>();
        bass->Build(preampTube, invTube, p6l6, p6550, speakers::kBass15Driver, {1, 1, 0.16, 42.0, 5.5}, &t6sl7, &t12au7);
        bass->Prepare(48000.0);
        for (auto model : {amps::BassModel::TubeStudio, amps::BassModel::RockStack, amps::BassModel::SolidPunch})
        {
            bass->SetModel(model);
            bass->Reset();
            for (double bad : {qnan, pinf, ninf, 1.0e7, 1.0e15, 1.0e20, -1.0e20})
            {
                double vSpk = 0.0;
                const double vel = bass->Process(bad, &vSpk);
                CHECK(std::isfinite(vel) && std::isfinite(vSpk));
            }
            double peak = 0.0;
            for (int n = 0; n < 2048; ++n)
            {
                double vSpk = 0.0;
                const double vel = bass->Process(0.2 * std::sin(2.0 * kPi * 110.0 * n / 48000.0), &vSpk);
                CHECK(std::isfinite(vel) && std::isfinite(vSpk));
                if (n >= 1024)
                    peak = std::fmax(peak, std::fabs(vel));
            }
            CHECK(peak > 1.0e-4 && peak < 100.0);
        }
    }
    std::printf("Adversarial amps NaN/Inf/1e20 recovery and lifecycle checks passed\n");
}

void SolidPunchPolyAdaaAndProcessBlockParity()
{
    static_assert(alignof(amps::BassAmplifier) <= 8, "Rack heap alignment");
    tubes::TriodeModel preampTube, inverterTube, t6sl7, t12au7;
    preampTube.Prepare(tubes::k12AX7EHX);
    inverterTube.Prepare(tubes::k12AX7);
    t6sl7.Prepare(tubes::k6SL7);
    t12au7.Prepare(tubes::k12AU7);
    tubes::PentodeModel p6l6, p6550;
    p6l6.Prepare(tubes::k6L6GC);
    p6550.Prepare(tubes::InParallel(tubes::k6550, 3));

    // 1. LatencySamples() per model + O(1) Reset() bit-exact equivalence.
    auto amp = std::make_unique<amps::BassAmplifier>();
    auto fresh = std::make_unique<amps::BassAmplifier>();
    amp->Build(preampTube, inverterTube, p6l6, p6550, speakers::kBass10StudioDriver, {2, 2, 0.042, 44.0, 3.5},
               &t6sl7, &t12au7);
    fresh->Build(preampTube, inverterTube, p6l6, p6550, speakers::kBass10StudioDriver, {2, 2, 0.042, 44.0, 3.5},
                 &t6sl7, &t12au7);
    amp->Prepare(96000.0);
    fresh->Prepare(96000.0);

    amp->SetModel(amps::BassModel::TubeStudio);
    CHECK(amp->LatencySamples() == 0);
    amp->SetModel(amps::BassModel::RockStack);
    CHECK(amp->LatencySamples() == 0);
    amp->SetModel(amps::BassModel::SolidPunch);
    fresh->SetModel(amps::BassModel::SolidPunch);
    CHECK(amp->LatencySamples() == 8);

    // True wet-path impulse delay on SolidPunch: 4 (preamp FIR5) + 4 (power FIR5) = 8 samples.
    {
        auto imp = std::make_unique<amps::BassAmplifier>();
        imp->Build(preampTube, inverterTube, p6l6, p6550, speakers::kBass10StudioDriver, {2, 2, 0.042, 44.0, 3.5},
                   &t6sl7, &t12au7);
        imp->Prepare(48000.0);
        imp->SetModel(amps::BassModel::SolidPunch);
        imp->SetChannel(amps::BassChannel::Clean);
        imp->SetControls({0.5, 0.5, 0.5, 0.5, 0.5, 0.5});
        imp->Reset();
        double peakTerm = -1.0;
        double preMax = 0.0;
        int peakIdx = -1;
        for (int i = 0; i < 20; ++i)
        {
            double vTerm = 0.0;
            (void)imp->Process(i == 0 ? 1.0e-6 : 0.0, &vTerm);
            if (i < 8)
                preMax = std::fmax(preMax, std::fabs(vTerm));
            if (std::fabs(vTerm) > peakTerm)
            {
                peakTerm = std::fabs(vTerm);
                peakIdx = i;
            }
        }
        CHECK(peakIdx == imp->LatencySamples());
        CHECK(preMax < 0.4 * peakTerm);
    }

    // SetModel into SolidPunch clears stale PolyADAA / dry / sub-blend / speaker histories (no spike on re-entry).
    {
        auto sw = std::make_unique<amps::BassAmplifier>();
        auto ref = std::make_unique<amps::BassAmplifier>();
        for (auto* a : { sw.get(), ref.get() })
        {
            a->Build(preampTube, inverterTube, p6l6, p6550, speakers::kBass10StudioDriver, {2, 2, 0.042, 44.0, 3.5},
                     &t6sl7, &t12au7);
            a->Prepare(48000.0);
        }
        sw->SetModel(amps::BassModel::SolidPunch);
        sw->SetChannel(amps::BassChannel::Distortion);
        sw->SetControls({0.9, 0.5, 0.5, 0.5, 0.5, 0.8});
        ref->SetModel(amps::BassModel::SolidPunch);
        ref->SetChannel(amps::BassChannel::Distortion);
        ref->SetControls({0.9, 0.5, 0.5, 0.5, 0.5, 0.8});
        for (int i = 0; i < 64; ++i)
            (void)sw->Process(0.5 * std::sin(2.0 * kPi * 110.0 * i / 48000.0));
        sw->SetModel(amps::BassModel::TubeStudio);
        ref->SetModel(amps::BassModel::TubeStudio);
        for (int i = 0; i < 96000; ++i)
        {
            (void)sw->Process(0.0);
            (void)ref->Process(0.0);
        }
        sw->SetModel(amps::BassModel::SolidPunch);
        ref->SetModel(amps::BassModel::SolidPunch);
        for (int i = 0; i < 8; ++i)
        {
            double vSw = 0.0, vRef = 0.0;
            const double velSw = sw->Process(0.0, &vSw);
            const double velRef = ref->Process(0.0, &vRef);
            CHECK(std::fabs(vSw - vRef) < 1.0e-4 && std::fabs(velSw - velRef) < 1.0e-5);
        }
    }

    // Small-signal 48 kHz vs 192 kHz magnitude flatness on SolidPunch (LinearPhaseFir5 PolyADAA: <= 0.45 dB up to 16 kHz),
    // plus bounded heavy-drive 5 kHz & 10 kHz output (zero residual HF bypass overshoot).
    {
        auto measureDb = [&](double fs, double f) {
            auto m = std::make_unique<amps::BassAmplifier>();
            m->Build(preampTube, inverterTube, p6l6, p6550, speakers::kBass10StudioDriver, {2, 2, 0.042, 44.0, 3.5},
                     &t6sl7, &t12au7);
            m->Prepare(fs);
            m->SetModel(amps::BassModel::SolidPunch);
            m->SetChannel(amps::BassChannel::Clean);
            m->SetControls({0.5, 0.5, 0.5, 0.5, 0.5, 0.5});
            const int settle = static_cast<int>(0.2 * fs);
            const int win = static_cast<int>(0.05 * fs);
            const double w = 2.0 * kPi * f / fs;
            std::complex<double> acc { 0.0, 0.0 };
            for (int i = 0; i < settle + win; ++i)
            {
                double vT = 0.0;
                (void)m->Process(1.0e-4 * std::sin(w * static_cast<double>(i)), &vT);
                if (i >= settle)
                    acc += vT * std::polar(1.0, -w * static_cast<double>(i));
            }
            return 20.0 * std::log10(std::abs(acc) * (2.0 / static_cast<double>(win)) / 1.0e-4);
        };
        double maxFlatErr = 0.0;
        for (double f : { 1000.0, 5000.0, 10000.0, 16000.0 })
            maxFlatErr = std::fmax(maxFlatErr, std::fabs(measureDb(48000.0, f) - measureDb(192000.0, f)));
        std::printf("SolidPunch small-signal 48k vs 192k max magnitude diff (1..16 kHz): %.4f dB\n", maxFlatErr);
        CHECK(maxFlatErr < 0.45);

        for (double freqHz : { 5000.0, 10000.0 })
        {
            auto hot48 = std::make_unique<amps::BassAmplifier>();
            hot48->Build(preampTube, inverterTube, p6l6, p6550, speakers::kBass10StudioDriver, {2, 2, 0.042, 44.0, 3.5},
                         &t6sl7, &t12au7);
            hot48->Prepare(48000.0);
            hot48->SetModel(amps::BassModel::SolidPunch);
            hot48->SetChannel(amps::BassChannel::Distortion);
            hot48->SetControls({1.0, 0.5, 0.5, 0.5, 0.0, 1.0});
            hot48->Reset();

            double peakV = 0.0;
            for (int i = 0; i < 4800; ++i)
            {
                double vT = 0.0;
                (void)hot48->Process(15.0 * std::sin(2.0 * kPi * freqHz * i / 48000.0), &vT);
                if (i >= 2400)
                    peakV = std::fmax(peakV, std::fabs(vT));
            }
            CHECK(std::isfinite(peakV) && peakV < 40.0);
        }
    }

    amp->SetChannel(amps::BassChannel::Distortion);
    fresh->SetChannel(amps::BassChannel::Distortion);
    amp->SetControls({0.9, 0.6, 0.4, 0.7, 0.5, 0.8});
    fresh->SetControls({0.9, 0.6, 0.4, 0.7, 0.5, 0.8});
    for (int i = 0; i < 1024; ++i)
        (void)amp->Process(0.6 * std::sin(2.0 * kPi * 110.0 * i / 96000.0));
    amp->Reset();
    for (int i = 0; i < 256; ++i)
    {
        const double x = 0.4 * std::sin(2.0 * kPi * 220.0 * i / 96000.0);
        double vA = 0.0, vF = 0.0;
        const double yA = amp->Process(x, &vA);
        const double yF = fresh->Process(x, &vF);
        CHECK(yA == yF && vA == vF);
    }

    // 2. Bare SolidPunch waveshaper aliasing reduction (without tone-stack/speaker filtering masking it):
    //    PolyADAA residual (Cubic4/Gauss4, Bartlett, no droop) vs legacy (Adaa1 + raw) vs naive at 96 kHz.
    {
        constexpr std::size_t kM = 4096;
        constexpr std::size_t kSettle = 2048;
        constexpr int kBin = 298; // 298 * 96000 / 4096 = 6984.375 Hz
        constexpr double fs = 96000.0;
        const double w = 2.0 * kPi * static_cast<double>(kBin) / static_cast<double>(kM);

        auto algebraicClip = [](double u) noexcept {
            const double au = std::fabs(u);
            const double d = (au > 1.0e10) ? au : std::sqrt(1.0 + u * u);
            return u / d;
        };

        waveshapers::PolyAdaaShaper polyPre, polyPwr;
        const waveshapers::PolyAdaaConfig pCfg {
            waveshapers::PolyAdaaOrder::Cubic4,
            waveshapers::PolyAdaaQuadrature::Gauss4,
            true,
            false
        };
        polyPre.Configure(pCfg);
        polyPwr.Configure(pCfg);
        polyPre.Reset();
        polyPwr.Reset();
        double preDry1 = 0.0, preDry2 = 0.0, pwrDry1 = 0.0, pwrDry2 = 0.0;

        waveshapers::Adaa1Algebraic<double> legacyJfet {}, legacyPower {};
        legacyJfet.Reset();
        legacyPower.Reset();
        const double taper = 0.6 * (0.28 + 0.72 * 0.6 * 0.6);
        const double driveScale = 2.3 + 33.0 * taper;
        const double masterDrive = (0.35 + 2.6 * 0.7 * 0.7) * 0.96;

        std::vector<double> sigPoly(kM), sigLegacy(kM), sigNaive(kM);
        for (std::size_t i = 0; i < kSettle + kM; ++i)
        {
            const double xIn = 0.35 * std::sin(w * static_cast<double>(i));
            const double x = xIn * driveScale;

            const double preDelayed = preDry2;
            preDry2 = preDry1;
            preDry1 = x;
            const double preRes = polyPre.Process(x, [&](double u) noexcept {
                const double asym = u + 0.28 * u * u / (1.0 + math::Abs(u));
                const double s1 = algebraicClip(asym);
                return algebraicClip(s1 * 2.1) - 2.1 * u;
            });
            const double s2Poly = 2.1 * preDelayed + preRes;
            const double pwrInPoly = s2Poly * 0.88 * masterDrive * 0.25;
            const double pwrDelayed = pwrDry2;
            pwrDry2 = pwrDry1;
            pwrDry1 = pwrInPoly;
            const double pwrRes = polyPwr.Process(pwrInPoly, [&](double d) noexcept {
                const double asymPwr = d + 0.04 * d * d / (1.0 + math::Abs(d));
                return algebraicClip(asymPwr) - d;
            });
            const double vPoly = 14.0 * (pwrDelayed + pwrRes);

            const double asym = x + 0.28 * x * x / (1.0 + std::fabs(x));
            const double s1 = legacyJfet.Process(asym);
            const double s2 = legacyPower.Process(s1 * 2.1);
            const double pwrDrive = s2 * 0.88 * masterDrive * 0.25;
            const double asymPwr = pwrDrive + 0.04 * pwrDrive * pwrDrive / (1.0 + std::fabs(pwrDrive));
            const double vLeg = 14.0 * algebraicClip(asymPwr);

            const double n1 = algebraicClip(asym);
            const double n2 = algebraicClip(n1 * 2.1);
            const double np = n2 * 0.88 * masterDrive * 0.25;
            const double vNaive = 14.0 * algebraicClip(np + 0.04 * np * np / (1.0 + std::fabs(np)));

            if (i >= kSettle)
            {
                sigPoly[i - kSettle] = vPoly;
                sigLegacy[i - kSettle] = vLeg;
                sigNaive[i - kSettle] = vNaive;
            }
        }

        auto measureAudioAliasDb = [&](const std::vector<double>& sig) -> double {
            spectral::RealFft<double, kM> fft;
            std::vector<double> timeBuf(kM, 0.0), re(kM, 0.0), im(kM, 0.0);
            for (std::size_t i = 0; i < kM; ++i)
            {
                const double win = 0.5 * (1.0 - std::cos(2.0 * kPi * static_cast<double>(i) / static_cast<double>(kM)));
                timeBuf[i] = sig[i] * win;
            }
            fft.Forward(timeBuf.data(), re.data(), im.data());
            double fundP = 0.0, aliasP = 0.0;
            for (std::size_t b = 1; b < kM / 2; ++b)
            {
                const double f = static_cast<double>(b) * fs / static_cast<double>(kM);
                if (f < 20.0 || f > 20000.0)
                    continue;
                const double p = re[b] * re[b] + im[b] * im[b];
                if (std::abs(static_cast<int>(b) - kBin) <= 3)
                {
                    fundP += p;
                    continue;
                }
                bool isHarm = false;
                for (int h = 2; h * kBin < static_cast<int>(kM / 2); ++h)
                {
                    if (std::abs(static_cast<int>(b) - h * kBin) <= 3)
                    {
                        isHarm = true;
                        break;
                    }
                }
                if (!isHarm)
                    aliasP += p;
            }
            return 10.0 * std::log10((aliasP + 1.0e-30) / (fundP + 1.0e-30));
        };

        const double polyAliasDb = measureAudioAliasDb(sigPoly);
        const double legacyAliasDb = measureAudioAliasDb(sigLegacy);
        const double naiveAliasDb = measureAudioAliasDb(sigNaive);
        std::printf("Bare SolidPunch @ 6.98 kHz/96 kHz audio-band (<=20k) alias-to-fund: PolyADAA=%.1f dB vs legacy(Adaa1+raw)=%.1f dB vs naive=%.1f dB\n",
                    polyAliasDb, legacyAliasDb, naiveAliasDb);
        CHECK(polyAliasDb < legacyAliasDb - 6.0);
        CHECK(polyAliasDb < naiveAliasDb - 15.0);
        CHECK(polyAliasDb < -38.0);
    }

    // 3. ProcessBlock vs Process parity across all 3 models (variable block sizes, in-place, NaN recovery).
    for (auto model : {amps::BassModel::TubeStudio, amps::BassModel::RockStack, amps::BassModel::SolidPunch})
    {
        auto single = std::make_unique<amps::BassAmplifier>();
        auto block = std::make_unique<amps::BassAmplifier>();
        auto inplace = std::make_unique<amps::BassAmplifier>();
        for (auto* a : {single.get(), block.get(), inplace.get()})
        {
            a->Build(preampTube, inverterTube, p6l6, p6550, speakers::kBass15Driver, {1, 1, 0.14},
                     &t6sl7, &t12au7);
            a->Prepare(96000.0);
            a->SetModel(model);
            a->SetChannel(amps::BassChannel::Overdrive);
            a->SetControls({0.75, 0.65, 0.35, 0.7, 0.8, 0.6});
        }

        constexpr int kTotal = 600;
        std::vector<double> in(kTotal), velSingle(kTotal), spkSingle(kTotal);
        std::vector<double> velBlock(kTotal), spkBlock(kTotal), bufInplace(kTotal);
        for (int i = 0; i < kTotal; ++i)
            in[static_cast<std::size_t>(i)] = 0.35 * std::sin(2.0 * kPi * 123.4 * i / 96000.0)
                                            + 0.12 * std::cos(2.0 * kPi * 987.6 * i / 96000.0);
        bufInplace = in;

        for (int i = 0; i < kTotal; ++i)
            velSingle[static_cast<std::size_t>(i)] =
                single->Process(in[static_cast<std::size_t>(i)], &spkSingle[static_cast<std::size_t>(i)]);

        const int chunks[] = { 1, 7, 64, 512, 16 };
        int pos = 0;
        int chunkIdx = 0;
        while (pos < kTotal)
        {
            const int n = std::min(chunks[chunkIdx++ % 5], kTotal - pos);
            block->ProcessBlock(in.data() + pos, velBlock.data() + pos, n, spkBlock.data() + pos);
            inplace->ProcessBlock(bufInplace.data() + pos, bufInplace.data() + pos, n, nullptr);
            pos += n;
        }

        double maxVelErr = 0.0, maxSpkErr = 0.0, maxInplaceErr = 0.0;
        for (int i = 0; i < kTotal; ++i)
        {
            const auto k = static_cast<std::size_t>(i);
            maxVelErr = std::fmax(maxVelErr, std::fabs(velBlock[k] - velSingle[k]));
            maxSpkErr = std::fmax(maxSpkErr, std::fabs(spkBlock[k] - spkSingle[k]));
            maxInplaceErr = std::fmax(maxInplaceErr, std::fabs(bufInplace[k] - velSingle[k]));
        }
        CHECK(maxVelErr < 1.0e-12);
        CHECK(maxSpkErr < 1.0e-12);
        CHECK(maxInplaceErr < 1.0e-12);

        // NaN / Inf / 1e20 recovery in ProcessBlock
        std::vector<double> bad(128, 0.0), outV(128, 0.0), outS(128, 0.0);
        bad[0] = std::numeric_limits<double>::quiet_NaN();
        bad[1] = std::numeric_limits<double>::infinity();
        bad[2] = -std::numeric_limits<double>::infinity();
        bad[3] = 1.0e20;
        for (int i = 16; i < 128; ++i)
            bad[static_cast<std::size_t>(i)] = 0.2 * std::sin(2.0 * kPi * 110.0 * i / 96000.0);
        block->ProcessBlock(bad.data(), outV.data(), 128, outS.data());
        for (int i = 0; i < 128; ++i)
            CHECK(std::isfinite(outV[static_cast<std::size_t>(i)]) && std::isfinite(outS[static_cast<std::size_t>(i)]));
    }
    std::printf("SolidPunch PolyADAA aliasing & BassAmplifier ProcessBlock parity verified\n");
}

} // namespace

int main()
{
    StageSettlesAtItsOperatingPoint();
    StageGainMatchesItsSlopes();
    GridClipsIntoItsStopper();
    VoltagesSolveAsCurrents();
    StageCost();
    PowerAmpIdlesAsDrawn();
    PowerAmpGainsAsDrawn();
    PowerAmpMeetsItsOutputTest();
    PowerAmpRestsIntoASpeaker();
    PowerAmpCost();
    PreampMeetsNote4();
    PreampChannelsAndZeners();
    PreampCost();
    BassAmplifierModelsAndChannels();
    HotRodPreampResetRestoresSettledIdle();
    BritishAndCaliforniaAmpsWork();
    BassAmpEqSlewIsClickFree();
    SolidPunchPolyAdaaAndProcessBlockParity();
    PowerAmpFastImplicitAndModeSwitch();
    AdversarialAmpsRecoveryAndLifecycle();
    return protocodus::dsp::testing::Finish("ProtocodusDSP.Amps");
}
