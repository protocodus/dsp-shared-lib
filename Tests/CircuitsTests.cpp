// ProtocodusDSP.Circuits: LinearCircuit against the bilinear transform of
// each circuit's transfer function, worked out here by hand, and against DC
// solutions by Ohm's law.

#include "Check.h"

#include "ProtocodusDSP/Circuits/LinearCircuit.h"
#include "PiezoPreampTestAccess.h"

#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <random>

using protocodus::dsp::circuits::LinearCircuit;
using protocodus::dsp::circuits::Taper;
using protocodus::dsp::circuits::TaperFraction;

namespace {

constexpr double kRate = 96000.0;

// A second-order section y = (b0 x + b1 x1 + b2 x2 - a1 y1 - a2 y2).
struct Biquad
{
    double b0, b1, b2, a1, a2;
    double x1 = 0, x2 = 0, y1 = 0, y2 = 0;
    double operator()(double x)
    {
        const double y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
        x2 = x1;
        x1 = x;
        y2 = y1;
        y1 = y;
        return y;
    }
};

// RC low-pass, out across C: H(s) = 1 / (1 + s RC). Trapezoidal companions
// are the bilinear transform, s = K (1 - z^-1)/(1 + z^-1) with K = 2/T.
void LowPassMatchesBilinear()
{
    const double r = 4700.0, c = 22e-9, k = 2.0 * kRate * r * c;
    Biquad reference {1.0 / (1.0 + k), 1.0 / (1.0 + k), 0.0, (1.0 - k) / (1.0 + k), 0.0};

    LinearCircuit<2, 1, 1, 1> circuit;
    const int in = circuit.AddVoltageInput(1);
    circuit.AddResistor(1, 2, r);
    circuit.AddCapacitor(2, 0, c);
    const int out = circuit.AddVoltageOutput(2);
    circuit.Prepare(kRate);

    std::mt19937 random(1);
    std::uniform_real_distribution<double> noise(-1.0, 1.0);
    double worst = 0.0;
    for (int n = 0; n < 4000; ++n)
    {
        double u[1] = {noise(random)};
        double y[1] = {};
        circuit.Process(u, y);
        worst = std::fmax(worst, std::fabs(y[out] - reference(u[in])));
    }
    std::printf("RC low-pass: worst difference from the bilinear filter %.3g\n", worst);
    CHECK(worst < 1.0e-12);
}

// Series R, L, C driven by a voltage, out across C:
// H(s) = 1 / (LC s^2 + RC s + 1).
void SeriesRlcMatchesBilinear()
{
    const double r = 220.0, l = 0.1, c = 1.0e-6, k = 2.0 * kRate;
    const double a = l * c * k * k, bb = r * c * k;
    const double norm = a + bb + 1.0;
    Biquad reference {1.0 / norm, 2.0 / norm, 1.0 / norm, (2.0 - 2.0 * a) / norm, (a - bb + 1.0) / norm};

    LinearCircuit<3, 2, 1, 2> circuit;
    circuit.AddVoltageInput(1);
    circuit.AddResistor(1, 2, r);
    circuit.AddInductor(2, 3, l);
    circuit.AddCapacitor(3, 0, c);
    const int out = circuit.AddVoltageOutput(3);
    const int drawn = circuit.AddSourceCurrentOutput(0);
    circuit.Prepare(kRate);

    std::mt19937 random(2);
    std::uniform_real_distribution<double> noise(-1.0, 1.0);
    double worst = 0.0;
    double charge = 0.0, capacitorVoltage = 0.0;
    for (int n = 0; n < 4000; ++n)
    {
        double u[1] = {noise(random)};
        double y[2] = {};
        circuit.Process(u, y);
        worst = std::fmax(worst, std::fabs(y[out] - reference(u[0])));
        charge += y[drawn] / kRate;
        capacitorVoltage = y[out];
    }
    std::printf("series RLC: worst difference from the bilinear filter %.3g\n", worst);
    CHECK(worst < 1.0e-11);
    // The source's current all ends up on the capacitor: q = C v, to the
    // rectangle rule's error.
    CHECK(std::fabs(charge - c * capacitorVoltage) < 2.0e-8);
}

void DividersAndPots()
{
    // A 100k pot as a volume control, audio taper: a tenth of the input at
    // half rotation.
    LinearCircuit<2, 1, 1, 2> circuit;
    const int in = circuit.AddVoltageInput(1);
    const int pot = circuit.AddPot(0, 2, 1, 100e3, Taper::Audio, 0.5);
    circuit.AddCapacitor(2, 0, 1e-12);
    const int out = circuit.AddVoltageOutput(2);
    const int drawn = circuit.AddSourceCurrentOutput(in);
    circuit.Prepare(kRate);
    double u[1] = {1.0}, y[2] = {};
    circuit.Settle(u);
    circuit.Process(u, y);
    CHECK(std::fabs(y[out] - 0.1) < 1.0e-6);
    CHECK(std::fabs(y[drawn] - 1.0 / 100e3) < 1.0e-12);
    circuit.SetPot(pot, 1.0);
    circuit.Update();
    circuit.Settle(u);
    circuit.Process(u, y);
    CHECK(std::fabs(y[out] - (1.0 - 1.0 / 100e3)) < 1.0e-6);
    CHECK(std::fabs(TaperFraction(Taper::Audio, 0.0)) < 1.0e-15 && std::fabs(TaperFraction(Taper::Audio, 1.0) - 1.0) < 1.0e-15);
    CHECK(std::fabs(TaperFraction(Taper::ReverseAudio, 0.5) - 0.9) < 1.0e-12);
}

// A coupling capacitor into a grid leak: DC never reaches the output once
// settled, and a current input's drop follows Ohm's law.
void SettleAndCurrentInputs()
{
    LinearCircuit<3, 1, 2, 2> circuit;
    circuit.AddVoltageInput(1);
    circuit.AddCapacitor(1, 2, 22e-9);
    circuit.AddResistor(2, 0, 1e6);
    const int grid = circuit.AddVoltageOutput(2);
    const int current = circuit.AddCurrentInput(3);
    circuit.AddResistor(3, 0, 1500.0);
    const int cathode = circuit.AddVoltageOutput(3);
    circuit.Prepare(kRate);
    double u[2] = {250.0, 1.0e-3}, y[2] = {};
    circuit.Settle(u);
    circuit.Process(u, y);
    CHECK(std::fabs(y[grid]) < 1.0e-9);
    CHECK(std::fabs(y[cathode] - 1.5) < 1.0e-12);
    CHECK(std::fabs(circuit.D(cathode, current) - 1500.0) < 1.0e-9);
}

// Moving a pot keeps the capacitors' charge: no step at the output.
void PotMovesKeepTheCharge()
{
    LinearCircuit<3, 1, 1, 1> circuit;
    circuit.AddVoltageInput(1);
    const int pot = circuit.AddPot(1, 2, 3, 50e3, Taper::Linear, 0.2);
    circuit.AddResistor(3, 0, 1e9);
    circuit.AddCapacitor(2, 0, 100e-9);
    const int out = circuit.AddVoltageOutput(2);
    circuit.Prepare(kRate);
    double u[1] = {1.0}, y[1] = {};
    for (int n = 0; n < 200; ++n)
        circuit.Process(u, y);
    const double before = y[out];
    circuit.SetPot(pot, 0.8);
    circuit.Update();
    circuit.Process(u, y);
    CHECK(std::fabs(y[out] - before) < 0.02);
    CHECK(before > 0.05 && before < 0.99);
}

// An ideal 20:1 transformer between a 2 kohm source and an 8 ohm load: the
// load reflects as 20^2 * 8 = 3.2 kohm, so the primary takes 3.2/5.2 of the
// source and the secondary 1/20 of that; the source delivers V / 5.2 kohm.
void TransformerReflectsItsLoad()
{
    LinearCircuit<4, 1, 1, 3> circuit;
    const int source = circuit.AddVoltageInput(1);
    circuit.AddResistor(1, 2, 2000.0);
    circuit.AddTransformer(2, 0, 3, 0, 20.0);
    circuit.AddResistor(3, 0, 8.0);
    const int primary = circuit.AddVoltageOutput(2);
    const int secondary = circuit.AddVoltageOutput(3);
    const int drawn = circuit.AddSourceCurrentOutput(source);
    circuit.Prepare(kRate);
    const double u[1] = {10.0};
    double y[3] = {};
    circuit.Process(u, y);
    CHECK(std::fabs(y[primary] - 10.0 * 3200.0 / 5200.0) < 1e-9);
    CHECK(std::fabs(y[secondary] - 10.0 * 3200.0 / 5200.0 / 20.0) < 1e-9);
    CHECK(std::fabs(y[drawn] - 10.0 / 5200.0) < 1e-12);

    // A centre-tapped primary as two 10:1 halves on one secondary: equal and
    // opposite plate swings of 50 mA put 10 * 0.05 + 10 * 0.05 = 1 A, 8 V,
    // into the 8 ohm load, and nothing flows in the tap.
    LinearCircuit<5, 1, 3, 3> pushPull;
    const int supply = pushPull.AddVoltageInput(1);           // the tap at B+
    const int plateA = pushPull.AddCurrentInput(0, 2);        // drawn from plate A
    const int plateB = pushPull.AddCurrentInput(0, 3);        // drawn from plate B
    pushPull.AddTransformer(1, 2, 4, 0, 10.0);                // tap to plate A
    pushPull.AddTransformer(3, 1, 4, 0, 10.0);                // plate B to tap
    pushPull.AddResistor(4, 0, 8.0);
    const int load = pushPull.AddVoltageOutput(4);
    const int tap = pushPull.AddSourceCurrentOutput(supply);
    const int a = pushPull.AddVoltageOutput(2);
    pushPull.Prepare(kRate);
    double v[3] = {400.0, 0.05, -0.05};
    double w[3] = {};
    pushPull.Process(v, w);
    std::printf("Push-pull: load %.6f V, tap %.3g A, plate A %.3f V\n", w[load], w[tap], w[a]);
    CHECK(std::fabs(w[load] - 8.0) < 1e-9);
    CHECK(std::fabs(w[tap]) < 1e-12);
    CHECK(std::fabs(w[a] - (400.0 - 80.0)) < 1e-9);
    (void)plateA;
    (void)plateB;
}

// Steady gains: an RC low-pass passes DC whole, a coupling capacitor none,
// and a divider behind an inductor its ratio.
void SteadyGainsAreDc()
{
    LinearCircuit<4, 3, 1, 3> circuit;
    circuit.AddVoltageInput(1);
    circuit.AddResistor(1, 2, 1000.0);
    circuit.AddCapacitor(2, 0, 1e-6);
    circuit.AddCapacitor(1, 3, 1e-6);
    circuit.AddResistor(3, 0, 1000.0);
    circuit.AddInductor(1, 4, 0.1);
    circuit.AddResistor(4, 0, 1000.0);
    circuit.AddVoltageOutput(2);
    circuit.AddVoltageOutput(3);
    circuit.AddVoltageOutput(4);
    circuit.Prepare(kRate);
    std::array<std::array<double, 1>, 3> gains {};
    circuit.SteadyGains(gains);
    CHECK(std::fabs(gains[0][0] - 1.0) < 1e-9);
    CHECK(std::fabs(gains[1][0]) < 1e-9);
    CHECK(std::fabs(gains[2][0] - 1.0) < 1e-9);
}

// A capacitor changed at setup takes effect once settled: from 1 V held,
// the input dropped to 0 discharges 2 uF through 1 kohm, one trapezoidal
// step v1 = v0 (1 - k)/(1 + k) after the first, k = T / 2RC.
void ReactanceChanges()
{
    LinearCircuit<2, 1, 1, 1> circuit;
    circuit.AddVoltageInput(1);
    circuit.AddResistor(1, 2, 1000.0);
    const int cap = circuit.AddCapacitor(2, 0, 1e-6);
    circuit.AddVoltageOutput(2);
    circuit.Prepare(kRate);
    circuit.SetReactance(cap, 2e-6);
    circuit.Update();
    const double held[1] = {1.0}, zero[1] = {0.0};
    circuit.Settle(held);
    double first[1] = {}, second[1] = {};
    circuit.Process(zero, first);
    circuit.Process(zero, second);
    const double k = 1.0 / (2.0 * kRate * 1000.0 * 2e-6);
    CHECK(std::fabs(first[0] - 1.0 / (1.0 + k)) < 1e-12);
    CHECK(std::fabs(second[0] - first[0] * (1.0 - k) / (1.0 + k)) < 1e-12);
}

void PiezoLoadedFrequencyResponse()
{
    using protocodus::dsp::circuits::PiezoPreamp;
    // Independent component/node solver in Aculyre's piezo-reference-ac.csv.
    // The source impulse is the 0.2 V open-circuit output of a one-newton force.
    struct Point { double hz; std::complex<double> output; };
    const Point points[] = {
        {90.98495834, {0.223094735142, 0.0829214499658}},
        {983.4305766, {0.251014718630, 0.00843027942622}},
    };
    constexpr int rate = 48000;
    constexpr double pi = 3.14159265358979323846;
    for (const Point& point : points)
    {
        PiezoPreamp circuit;
        circuit.Prepare(rate);
        const double omega = 2.0 * pi * point.hz / rate;
        const auto rotation = std::polar(1.0, -omega);
        auto phase = std::polar(1.0, PiezoPreamp::latencySamples * omega);
        std::complex<double> response {};
        for (int n = 0; n < 4 * rate; ++n)
        {
            response += circuit.Process(n == 0 ? 0.2 : 0.0) * phase;
            phase *= rotation;
        }
        const auto ratio = response / point.output;
        CHECK(std::fabs(20.0 * std::log10(std::abs(ratio))) < 0.05);
        CHECK(std::fabs(std::arg(ratio)) < 0.5 * pi / 180.0);
    }
}

void PiezoOverloadAndRecovery()
{
    using protocodus::dsp::circuits::PiezoPreamp;
    using protocodus::dsp::circuits::PiezoPreampTestAccess;
    PiezoPreamp circuit;
    circuit.Prepare(48000.0);
    CHECK(circuit.IsQuiet());
    CHECK(PiezoPreamp::latencySamples == 7);
    // Measured at DI, jack and gain-stage input on Aculyre before extraction.
    // The asymmetric overloads cross both rails and the diode table's 8 V limit.
    struct Point { int sample; double output, jack, drive; };
    constexpr Point reference[] = {
        {7, 0.31344921298464523, 0.1960316039488581, 0.30757636290726303},
        {15, 3.9866809796804703, 5.952636410707669, 3.919632364228967},
        {22, 3.2135095459281033, -6.950322857352014, -4.241101362122453},
        {28, -4.4366087338118705, -6.839932177020708, -4.140251415184105},
        {35, -1.5021174747374932, 1.9701676632044796, 3.866101443989095},
        {44, 3.2128990172566136, 1.923356712745377, 3.727879267110080},
    };
    std::size_t index = 0;
    for (int n = 0; n <= 44; ++n)
    {
        const double open = n < 8 ? 0.25 : n < 21 ? 18.0 : n < 29 ? -22.0 : 0.0;
        const double output = circuit.Process(open);
        if (n < PiezoPreamp::latencySamples)
            CHECK(output == 0.0);
        if (n == reference[index].sample)
        {
            const auto probe = circuit.GetProbe();
            CHECK(std::fabs(output - reference[index].output) < 1e-10);
            CHECK(std::fabs(probe.jack - reference[index].jack) < 1e-10);
            CHECK(std::fabs(probe.gainStageDrive - reference[index].drive) < 1e-10);
            ++index;
        }
    }
    CHECK(!circuit.IsQuiet());
    circuit.Reset();
    for (double voltage : PiezoPreampTestAccess::States(circuit))
        CHECK(voltage == 0.0);
    circuit.AddRestingVoltage(0.5);
    for (int n = 0; n < 256; ++n)
        CHECK(std::fabs(circuit.Process(0.5)) < 1e-12);
}

} // namespace

int main()
{
    LowPassMatchesBilinear();
    SeriesRlcMatchesBilinear();
    DividersAndPots();
    SettleAndCurrentInputs();
    PotMovesKeepTheCharge();
    TransformerReflectsItsLoad();
    SteadyGainsAreDc();
    ReactanceChanges();
    PiezoLoadedFrequencyResponse();
    PiezoOverloadAndRecovery();
    return protocodus::dsp::testing::Finish("ProtocodusDSP.Circuits");
}
