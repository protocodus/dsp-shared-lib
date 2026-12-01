// ProtocodusDSP.Circuits: LinearCircuit against the bilinear transform of
// each circuit's transfer function, worked out here by hand, and against DC
// solutions by Ohm's law.

#include "Check.h"

#include "ProtocodusDSP/Circuits/LinearCircuit.h"

#include <cmath>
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

} // namespace

int main()
{
    LowPassMatchesBilinear();
    SeriesRlcMatchesBilinear();
    DividersAndPots();
    SettleAndCurrentInputs();
    PotMovesKeepTheCharge();
    return protocodus::dsp::testing::Finish("ProtocodusDSP.Circuits");
}
