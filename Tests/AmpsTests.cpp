// ProtocodusDSP.Amps: TubeCircuit against operating points found here by
// bisection on the tube equations, small-signal gains from the tubes'
// slopes in closed form, and a grid clipping into its stopper integrated
// here by Runge-Kutta at 64 times the rate; the Hot Rod Deluxe's power amp
// against the voltages its schematic prints and its output test, and its
// preamp against the readings the same drawing prints for it.


#include "AmpsTestHelpers.h"

using namespace protocodus::dsp;
using namespace protocodus::dsp::amps_testing;

namespace {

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

} // namespace

int main()
{
    StageSettlesAtItsOperatingPoint();
    StageGainMatchesItsSlopes();
    GridClipsIntoItsStopper();
    VoltagesSolveAsCurrents();
    StageCost();
    PreampMeetsNote4();
    PreampChannelsAndZeners();
    PreampCost();
    HotRodPreampResetRestoresSettledIdle();
    AdversarialAmpsRecoveryAndLifecycle();
    return protocodus::dsp::testing::Finish("ProtocodusDSP.Amps");
}
