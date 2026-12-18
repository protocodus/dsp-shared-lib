// ProtocodusDSP.Circuits: LinearCircuit against the bilinear transform of
// each circuit's transfer function, worked out here by hand, and against DC
// solutions by Ohm's law.

#include "Check.h"

#include "ProtocodusDSP/Circuits/Compander.h"
#include "ProtocodusDSP/Circuits/DacQuantizer.h"
#include "ProtocodusDSP/Circuits/LinearCircuit.h"
#include "ProtocodusDSP/Circuits/PickupNetwork.h"
#include "ProtocodusDSP/Circuits/PiezoChargeAmp.h"
#include "ProtocodusDSP/Circuits/PiezoSaddle.h"
#include "ProtocodusDSP/Circuits/RosenbrockSolver.h"
#include "ProtocodusDSP/Circuits/StateSpaceCircuit.h"
#include "ProtocodusDSP/Circuits/Transformer.h"
#include "ProtocodusDSP/Math/ContractiveBalance.h"
#include "PiezoPreampTestAccess.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <limits>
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

// Compare the fitted transfer to the series/parallel mechanical impedances.
// This reference uses neither the polynomial coefficients nor the fit grid.
using Saddle = protocodus::dsp::circuits::PiezoSaddle;
template <class Filter>
void CheckSaddleResponse(const Saddle& parts, const Filter& filter, double rate, double load)
{
    constexpr double pi = 3.14159265358979323846;
    const double omega = 2.0 * pi * parts.elementHz;
    const double spring = parts.saddleMass * omega * omega;
    const double top = std::min(20000.0, 0.45 * rate);
    for (int i = 0; i <= 192; ++i)
    {
        const double hz = 20.0 * std::pow(top / 20.0, i / 192.0);
        const std::complex<double> s(0.0, 2.0 * pi * hz);
        const auto element = spring / s + parts.elementLoss * spring / omega;
        const auto mobility = parts.bridgeConductance + 1.0 / (load + s * parts.saddleMass);
        const auto reference = element / (element + 1.0 / mobility);
        const auto z = std::exp(-s / rate);
        std::complex<double> numerator {};
        for (auto tap = filter.b.rbegin(); tap != filter.b.rend(); ++tap)
            numerator = numerator * z + double(*tap);
        const auto digital = numerator / (1.0 + z * (double(filter.a1) + z * double(filter.a2)));
        const auto ratio = digital / (reference * std::pow(z, Filter::latencySamples));
        const bool lowBand = rate >= 88200.0 || hz <= 12000.0;
        CHECK(std::abs(20.0 * std::log10(std::abs(ratio))) < (lowBand ? 0.35 : 0.6));
        if (lowBand || Filter::latencySamples > 0)
            CHECK(std::abs(std::arg(ratio)) < 2.0 * pi / 180.0);
    }
}

template <class Filter>
void CheckSaddleBounds(const Filter& filter, double rate)
{
    CHECK(1.0 + filter.a1 + filter.a2 > 0.0);
    CHECK(1.0 - filter.a1 + filter.a2 > 0.0);
    CHECK(1.0 - filter.a2 > 0.0);
    double sum = 0.0;
    for (float coefficient : filter.b)
        sum += coefficient;
    CHECK(std::abs(sum - (1.0 + filter.a1 + filter.a2)) < 1e-6);
    if (rate < 16000.0)
        CHECK(filter.a1 == 0.0f && filter.a2 == 0.0f);
    if (rate < 16000.0 || rate >= 88200.0 || Filter::latencySamples == 0)
    {
        const int first = Filter::latencySamples;
        const int end = first + (rate >= 88200.0 ? 5 : 4);
        for (int i = 0; i < Filter::taps; ++i)
            if (i < first || i >= end)
                CHECK(filter.b[std::size_t(i)] == 0.0f);
    }
}

void PiezoSaddleTransmission()
{
    constexpr Saddle steel { 0.0038, 6000.0, 1.0 / 18.0, 0.00159 };
    constexpr Saddle light { 0.0038, 6000.0, 1.0 / 18.0, 0.009 };
    static_assert(Saddle::Direct::latencySamples == 0 && Saddle::Delayed::latencySamples == 7);
    for (double rate : { 8000., 15999., 16000., 32000., 44100., 48000., 88199., 88200.,
                         96000., 192000., 384000., 768000. })
    {
        const auto direct = steel.DesignDirect(rate, 4.0);
        const auto delayed = light.DesignDelayed(rate, 1.0);
        CheckSaddleBounds(direct, rate);
        CheckSaddleBounds(delayed, rate);
        if (rate >= 44100.0 && rate <= 192000.0)
            CheckSaddleResponse(steel, direct, rate, 4.0);
        if (rate >= 16000.0 && rate <= 192000.0)
            CheckSaddleResponse(light, delayed, rate, 1.0);

        const auto a = light.DesignDelayed(rate, 0.0);
        const auto b = light.DesignDelayed(rate, 3.0);
        for (float t : { 0.0f, 0.25f, 0.75f, 1.0f })
        {
            Saddle::Delayed mixed;
            mixed.Interpolate(a, b, t);
            CheckSaddleBounds(mixed, rate);
            for (std::size_t k = 0; k < mixed.b.size(); ++k)
                CHECK(std::abs(mixed.b[k] - ((1.0 - t) * a.b[k] + t * b.b[k])) < 2e-7);
            CHECK(std::abs(mixed.a1 - ((1.0 - t) * a.a1 + t * b.a1)) < 2e-7);
            CHECK(std::abs(mixed.a2 - ((1.0 - t) * a.a2 + t * b.a2)) < 2e-7);
        }
    }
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

void MatrixExpPade13Identities()
{
    using protocodus::dsp::circuits::MatrixExpPade13;
    static_assert(alignof(MatrixExpPade13<6>) <= 8, "MatrixExpPade13 alignment > 8");

    MatrixExpPade13<6> expm;
    constexpr std::size_t kN = 4;
    const std::array<double, kN * kN> a {
        -1.5,  2.2, -0.7,  0.3,
        -0.4, -3.1,  1.8, -0.9,
         0.6, -1.3, -2.4,  2.1,
         0.2,  0.5, -1.1, -4.0
    };
    std::array<double, kN * kN> negA {};
    for (std::size_t i = 0; i < kN * kN; ++i)
        negA[i] = -a[i];

    std::array<double, kN * kN> expA {};
    std::array<double, kN * kN> expNegA {};
    CHECK(expm.Compute(a.data(), kN, expA.data()));
    CHECK(expm.Compute(negA.data(), kN, expNegA.data()));

    for (std::size_t r = 0; r < kN; ++r)
    {
        for (std::size_t c = 0; c < kN; ++c)
        {
            double prod = 0.0;
            for (std::size_t k = 0; k < kN; ++k)
                prod += expA[r * kN + k] * expNegA[k * kN + c];
            const double expected = (r == c) ? 1.0 : 0.0;
            CHECK(std::fabs(prod - expected) < 1.0e-12);
        }
    }

    // Stiff scaling-and-squaring check (norm >> theta13): scaled nilpotent + diagonal.
    const std::array<double, 4> stiff {
        -1200.0, 400.0,
            0.0, -50.0
    };
    std::array<double, 4> expStiff {};
    CHECK(expm.Compute(stiff.data(), 2, expStiff.data()));
    CHECK(std::fabs(expStiff[0] - std::exp(-1200.0)) < 1.0e-12);
    CHECK(std::fabs(expStiff[2]) < 1.0e-15);
    CHECK(std::fabs(expStiff[3] - std::exp(-50.0)) < 1.0e-15);
}

void StateSpaceRcStepAndRampExact()
{
    using protocodus::dsp::circuits::StateSpaceCircuit;
    static_assert(alignof(StateSpaceCircuit<4, 2, 2>) <= 8, "StateSpaceCircuit alignment > 8");

    // RC low-pass: dx/dt = -(1/(RC)) x + (1/(RC)) u.
    constexpr double r = 4700.0;
    constexpr double c = 22.0e-9;
    constexpr double tau = r * c;
    constexpr double invTau = 1.0 / tau;
    constexpr double fs = 48000.0;
    constexpr double h = 1.0 / fs;

    StateSpaceCircuit<1, 1, 1> rc;
    const double a[1] = { -invTau };
    const double b[1] = { invTau };
    CHECK(rc.Discretize(fs, a, b, 1, 1, 1));

    // 1. Step response: u[n] = 1 for n >= 0 (note linear ramp from u[-1]=0 to u[0]=1 on step 0,
    //    then constant u = 1 from n >= 1; or set u[0]=1 -> exact integral of ramp + step).
    //    Test pure constant step by setting initial state = 0 and starting u[-1] = 1 via ramp-then-hold:
    //    At n = 0 (u: 0 -> 1), x(h) = 1 - (tau/h) * (1 - exp(-h/tau)).
    const double x0 = rc.Process(1.0);
    const double exactRamp0 = 1.0 - (tau / h) * (1.0 - std::exp(-h / tau));
    CHECK(std::fabs(x0 - exactRamp0) < 1.0e-13);

    // Subsequent samples hold u = 1.0: x(t) = 1 - (1 - x0) * exp(-(t - h) / tau).
    for (int n = 1; n <= 32; ++n)
    {
        const double xn = rc.Process(1.0);
        const double tFromFirst = static_cast<double>(n) * h;
        const double exact = 1.0 - (1.0 - x0) * std::exp(-tFromFirst / tau);
        CHECK(std::fabs(xn - exact) < 1.0e-13);
    }

    // 2. Pure continuous linear ramp u(t) = slope * t from u(0) = 0:
    //    exact solution x(t) = slope * (t - tau * (1 - exp(-t / tau))).
    rc.Reset();
    constexpr double slope = 1200.0;
    for (int n = 1; n <= 40; ++n)
    {
        const double t = static_cast<double>(n) * h;
        const double xn = rc.Process(slope * t);
        const double exact = slope * (t - tau * (1.0 - std::exp(-t / tau)));
        CHECK(std::fabs(xn - exact) < 1.0e-12);
    }
}

void StateSpaceRlcDampedOscillation()
{
    using protocodus::dsp::circuits::StateSpaceCircuit;

    // Series RLC driven by voltage u, states [i * sqrt(L/C), v_C]:
    //   di/dt = -(R/L) i - (1/L) v_C + (1/L) u
    //   dv_C/dt = (1/C) i
    constexpr double r = 120.0;
    constexpr double l = 0.05;
    constexpr double c = 1.0e-7;
    const double z0 = std::sqrt(l / c);
    constexpr double fs = 48000.0;
    constexpr double h = 1.0 / fs;

    const double a[4] = {
        -r / l, -z0 / l,
        1.0 / (z0 * c), 0.0
    };
    const double b[2] = { z0 / l, 0.0 };
    const double cMat[2] = { 0.0, 1.0 };

    StateSpaceCircuit<2, 1, 1> rlc;
    CHECK(rlc.Discretize(fs, a, b, 2, 1, 1));
    rlc.SetOutputMatrices(cMat);

    // Zero-input natural response from v_C(0) = 1.0, i(0) = 0.0:
    // v_C(t) = e^(-alpha t) * (cos(wd t) + (alpha / wd) sin(wd t)).
    rlc.SetState(1, 1.0);
    const double alpha = r / (2.0 * l);
    const double w0Sq = 1.0 / (l * c);
    const double wd = std::sqrt(w0Sq - alpha * alpha);

    for (int n = 1; n <= 400; ++n)
    {
        const double y = rlc.Process(0.0);
        const double t = static_cast<double>(n) * h;
        const double exact = std::exp(-alpha * t) * (std::cos(wd * t) + (alpha / wd) * std::sin(wd * t));
        CHECK(std::fabs(y - exact) < 1.0e-12);
    }
}

void StateSpaceStiffSwitchPoleAndSubspace()
{
    using protocodus::dsp::circuits::StateSpaceCircuit;

    // Stiff 1-ohm switch contact into C = 100 pF (tau = 1e-10 s -> h/tau ~ 208 at 48 kHz)
    // coupled to a slower 100k / 10nF load node (tau2 = 1e-3 s).
    // Under bilinear transform, the fast pole rings at -0.981 (Nyquist oscillation);
    // under Pade-13 ramp-invariant discretization it decays cleanly to zero with zero ringing.
    constexpr double cFast = 100.0e-12;
    constexpr double rSwitch = 1.0;
    constexpr double cLoad = 10.0e-9;
    constexpr double rLoad = 100.0e3;
    constexpr double fs = 48000.0;

    // dx0/dt = -(1/(rSwitch*cFast)) x0 + (1/(rSwitch*cFast)) u0
    // dx1/dt = (1/(rSwitch*cLoad)) x0 - (1/(rSwitch*cLoad) + 1/(rLoad*cLoad)) x1 + ...
    // Or uncoupled stiff + slow test + coupled stiff network:
    const double a[4] = {
        -1.0 / (rSwitch * cFast), 0.0,
        0.0, -1.0 / (rLoad * cLoad)
    };
    const double b[4] = {
        1.0 / (rSwitch * cFast), 0.0,
        0.0, 1.0 / (rLoad * cLoad)
    };

    StateSpaceCircuit<3, 2, 2> circuit;
    CHECK(circuit.Discretize(fs, a, b, 2, 2, 2));
    // Fast pole phi(0,0) = exp(-208.33) ~ 0, no negative ringing pole!
    CHECK(circuit.Phi(0, 0) >= 0.0 && circuit.Phi(0, 0) < 1.0e-15);

    // Charge stiff node to 1.0 V, drive with 0 V: must settle to 0 immediately in 1 sample without alternating sign.
    circuit.SetState(0, 1.0);
    double in[2] = { 0.0, 0.0 };
    double out[2] = {};
    circuit.Process(in, out);
    CHECK(out[0] >= 0.0 && out[0] < 1.0e-15);

    // Verify active-subspace restriction updates only selected state/input while leaving inactive untouched.
    circuit.Reset();
    circuit.SetState(0, 0.5);
    circuit.SetState(1, 0.75);
    const std::size_t activeRows[1] = { 1 };
    const std::size_t activeIns[1] = { 1 };
    CHECK(circuit.SetActiveSubspace(activeRows, 1, activeIns, 1));
    in[0] = 2.0;
    in[1] = 2.0;
    circuit.Process(in, out);
    CHECK(out[0] == 0.5); // inactive state 0 held untouched
    const double tauLoad = rLoad * cLoad;
    const double hLoad = 1.0 / fs;
    const double exactLoad = 0.75 * std::exp(-hLoad / tauLoad)
                           + 2.0 * (1.0 - (tauLoad / hLoad) * (1.0 - std::exp(-hLoad / tauLoad)));
    CHECK(out[1] > 0.75 && std::fabs(out[1] - exactLoad) < 1.0e-11);
}

void GatedPiezoPreampQuietGateAndParity()
{
    using protocodus::dsp::circuits::GatedPiezoPreamp;
    using protocodus::dsp::circuits::PiezoPreamp;

    static_assert(alignof(GatedPiezoPreamp) <= 8, "GatedPiezoPreamp alignment > 8");

    GatedPiezoPreamp gated;
    PiezoPreamp ref;
    gated.Prepare(48000.0);
    ref.Prepare(48000.0);

    CHECK(gated.IsQuiet());
    CHECK(gated.Process(1.0e-13, 1.0e-10) == 0.0);
    CHECK(gated.IsQuiet());

    for (int n = 0; n < 64; ++n)
    {
        const double v = (n < 16) ? 0.05 * std::sin(0.4 * n) : 0.0;
        const double got = gated.Process(v, 1.0e-10);
        ref.Process(v);
        CHECK(std::fabs(got - ref.OutputVolts()) < 1.0e-14);
    }
    CHECK(!gated.IsQuiet());

    for (int n = 0; n < 48000 * 3; ++n)
        (void)gated.Process(0.0, 1.0e-10);
    CHECK(gated.IsQuiet());
    CHECK(gated.Process(0.0, 1.0e-10) == 0.0);
}

void DirtyGuardSkipsRedundantDiscretise()
{
    LinearCircuit<2, 1, 1, 1> circuit;
    circuit.AddVoltageInput(1);
    const int r = circuit.AddResistor(1, 2, 4700.0);
    const int pot = circuit.AddPot(0, 2, 1, 100e3, Taper::Audio, 0.5);
    circuit.AddCapacitor(2, 0, 22e-9);
    circuit.AddVoltageOutput(2);
    circuit.Prepare(kRate);
    const int v0 = circuit.Version();
    circuit.SetResistance(r, 4700.0);
    circuit.SetPot(pot, 0.5);
    circuit.Update();
    CHECK(circuit.Version() == v0);
    circuit.SetPot(pot, 0.75);
    circuit.Update();
    CHECK(circuit.Version() == v0 + 1);
}

void PartialReadyKeepsLazyDiagnosticOutputExact()
{
    LinearCircuit<4, 2, 1, 3> ref, partial;
    for (auto* c : {&ref, &partial})
    {
        c->AddVoltageInput(1);
        c->AddResistor(1, 2, 10e3);
        c->AddCapacitor(2, 0, 22e-9);
        c->AddResistor(2, 3, 22e3);
        c->AddCapacitor(3, 0, 10e-9);
        c->AddVoltageOutput(2);
        c->AddVoltageOutput(3);
        c->AddVoltageOutput(1, 3);
        c->Prepare(kRate);
    }
    for (int n = 0; n < 32; ++n)
    {
        const double u = std::sin(0.27 * n);
        ref.Ready();
        partial.ReadyFirst(1);
        const auto saved = partial.SaveState();
        ref.Advance(&u);
        partial.Advance(&u);
        CHECK(protocodus::dsp::math::BitsOf(partial.Output(0, &u))
              == protocodus::dsp::math::BitsOf(ref.Output(0, &u)));
        for (int o = 1; o < 3; ++o)
            CHECK(protocodus::dsp::math::BitsOf(partial.OutputFrom(o, &u, saved))
                  == protocodus::dsp::math::BitsOf(ref.Output(o, &u)));
    }
}

void TransformerCoreAndHysteresisChecks()
{
    namespace cir = protocodus::dsp::circuits;
    namespace m = protocodus::dsp::math;
    static_assert(alignof(cir::Langevin) <= 8, "Langevin alignment <= 8");
    static_assert(alignof(cir::HysteresisPair) <= 8, "HysteresisPair alignment <= 8");
    static_assert(alignof(cir::IronPair) <= 8, "IronPair alignment <= 8");

    // 1. Langevin L, L', L'' against independent closed-form coth(q) - 1/q and odd/even symmetries.
    for (double q : { 1.0e-9, 0.05, 0.5, 1.5, 1.99, 2.01, 5.0, 20.0, 400.0 })
    {
        m::Double2 l {}, d1 {}, d2 {};
        cir::Langevin::Evaluate(m::Double2::Of(q, -q), l, d1, d2);
        CHECK(std::fabs(l[0] + l[1]) < 1.0e-13);
        CHECK(std::fabs(d1[0] - d1[1]) < 1.0e-13);
        CHECK(std::fabs(d2[0] + d2[1]) < 1.0e-11);
        if (q >= 0.05 && q <= 20.0)
        {
            const double sh = std::sinh(q);
            const double ch = std::cosh(q);
            const double cth = ch / sh;
            const double refL = cth - 1.0 / q;
            const double refD1 = 1.0 / (q * q) - 1.0 / (sh * sh);
            const double refD2 = 2.0 * ch / (sh * sh * sh) - 2.0 / (q * q * q);
            CHECK(std::fabs(l[0] - refL) < 1.0e-12);
            CHECK(std::fabs(d1[0] - refD1) < 1.0e-11);
            CHECK(std::fabs(d2[0] - refD2) < 1.0e-10);
        }
        else if (q > 100.0)
        {
            CHECK(std::fabs(l[0] - (1.0 - 1.0 / q)) < 1.0e-14);
            CHECK(std::fabs(d1[0] - 1.0 / (q * q)) < 1.0e-14);
        }
    }

    // 2. HysteresisPair: odd symmetry, zero rest, lane independence, bounded magnetization across solvers.
    const cir::HysteresisCoreSpec core {};
    for (cir::HysteresisSolver s : { cir::HysteresisSolver::Rk2, cir::HysteresisSolver::Rk4,
                                     cir::HysteresisSolver::Nr4, cir::HysteresisSolver::Nr8 })
    {
        cir::HysteresisPair pPos, pNeg, pIndep;
        pPos.solver = pNeg.solver = pIndep.solver = s;
        pPos.Configure(core, 0.0, 0.0);
        pNeg.Configure(core, 0.0, 0.0);
        pIndep.Configure(core, 0.0, 0.0);
        pPos.Reset();
        pNeg.Reset();
        pIndep.Reset();

        const m::Double2 zeroOut = pPos.Process(m::Double2::Splat(0.0));
        CHECK(zeroOut[0] == 0.0 && zeroOut[1] == 0.0);

        for (int n = 0; n < 512; ++n)
        {
            const double x0 = 0.6 * std::sin(2.0 * 3.14159265358979323846 * 400.0 * n / 192000.0);
            const double x1 = 0.9 * std::cos(2.0 * 3.14159265358979323846 * 900.0 * n / 192000.0);
            const m::Double2 yPos = pPos.Process(m::Double2::Of(x0, x1));
            const m::Double2 yNeg = pNeg.Process(m::Double2::Of(-x0, -x1));
            const m::Double2 yInd = pIndep.Process(m::Double2::Of(x0, 0.0));
            CHECK(std::isfinite(yPos[0]) && std::isfinite(yPos[1]));
            CHECK(std::fabs(yPos[0]) <= 1.25 * core.saturationMs + 1.0e-12);
            CHECK(std::fabs(yPos[0] + yNeg[0]) < 1.0e-11);
            CHECK(std::fabs(yPos[1] + yNeg[1]) < 1.0e-11);
            CHECK(std::fabs(yPos[0] - yInd[0]) < 1.0e-12);
        }
    }

    // 3. IronPair: exact zero at rest, small-signal HPF corner, odd vs even harmonics, ProcessBlock parity.
    const cir::IronSpec symSpec { true, 10.0, 12.0, 1.0 / 3.0, 0.0, 0.0, 0.0 };
    const cir::IronSpec asymSpec { true, 10.0, 12.0, 1.0 / 3.0, 0.08, 0.0, 0.0 };
    cir::IronPair ironSym, ironAsym, ironBlk;
    ironSym.Configure(symSpec, 48000.0, 0.0, 3);
    ironAsym.Configure(asymSpec, 48000.0, 0.0, 3);
    ironBlk.Configure(symSpec, 48000.0, 0.0, 3);
    ironSym.Reset();
    ironAsym.Reset();
    ironBlk.Reset();

    const m::Double2 rest = ironSym.Process(m::Double2::Splat(0.0));
    CHECK(rest[0] == 0.0 && rest[1] == 0.0 && ironSym.FluxMagnitude() == 0.0);

    // Small-signal 1st-order HPF corner verification at cornerHz = 10 Hz vs 1000 Hz.
    {
        auto measureSmallSignalGain = [&](double freqHz) {
            cir::IronPair probe;
            probe.Configure(symSpec, 48000.0, 0.0, 3);
            probe.Reset();
            const double amp = 1.0e-4;
            const int cyclesSettle = 6;
            const int cyclesMeas = 4;
            const int samplesPerCycle = static_cast<int>(48000.0 / freqHz);
            const int settleN = cyclesSettle * samplesPerCycle;
            const int measN = cyclesMeas * samplesPerCycle;
            double re = 0.0, im = 0.0;
            for (int n = 0; n < settleN + measN; ++n)
            {
                const double w = 2.0 * 3.14159265358979323846 * freqHz * n / 48000.0;
                const double y = probe.Process(m::Double2::Splat(amp * std::sin(w)))[0];
                if (n >= settleN)
                {
                    re += y * std::cos(w);
                    im += y * std::sin(w);
                }
            }
            return std::hypot(re, im) / (0.5 * measN * amp);
        };
        const double gainCorner = measureSmallSignalGain(10.0);
        const double gainPass = measureSmallSignalGain(1000.0);
        const double expectedCorner = 1.0 / std::sqrt(2.0); // |H(j wc)| = -3.0103 dB
        CHECK(std::fabs(gainCorner - expectedCorner) < 1.0e-3);
        CHECK(std::fabs(gainPass - 1.0) < 1.0e-3);
    }

    // Measure 2nd & 3rd harmonic at 30 Hz driven near knee, and verify ProcessBlock parity.
    constexpr int kN = 16000; // 10 full cycles of 30 Hz at 48 kHz
    std::array<m::Double2, 256> blk {};
    std::array<m::Double2, 256> ref {};
    double symH2Re = 0.0, symH2Im = 0.0, symH3Re = 0.0, symH3Im = 0.0;
    double asymH2Re = 0.0, asymH2Im = 0.0;
    double peakFlux = 0.0;
    double maxBlkDiff = 0.0;
    for (int i = 0; i < kN; i += 256)
    {
        const int count = (i + 256 <= kN) ? 256 : (kN - i);
        for (int j = 0; j < count; ++j)
        {
            const int n = i + j;
            const double amp = 0.5;
            const double x = amp * std::sin(2.0 * 3.14159265358979323846 * 30.0 * n / 48000.0);
            blk[static_cast<std::size_t>(j)] = m::Double2::Splat(x);
            const m::Double2 ys = ironSym.Process(m::Double2::Splat(x));
            ref[static_cast<std::size_t>(j)] = ys;
            const m::Double2 ya = ironAsym.Process(m::Double2::Splat(x));
            if (n >= kN / 2)
            {
                const double w2 = 2.0 * 3.14159265358979323846 * 60.0 * n / 48000.0;
                const double w3 = 2.0 * 3.14159265358979323846 * 90.0 * n / 48000.0;
                symH2Re += ys[0] * std::cos(w2);
                symH2Im += ys[0] * std::sin(w2);
                symH3Re += ys[0] * std::cos(w3);
                symH3Im += ys[0] * std::sin(w3);
                asymH2Re += ya[0] * std::cos(w2);
                asymH2Im += ya[0] * std::sin(w2);
            }
        }
        ironBlk.ProcessBlock(blk.data(), count, peakFlux);
        for (int j = 0; j < count; ++j)
        {
            maxBlkDiff = std::fmax(maxBlkDiff, std::fabs(blk[static_cast<std::size_t>(j)][0] - ref[static_cast<std::size_t>(j)][0]));
            maxBlkDiff = std::fmax(maxBlkDiff, std::fabs(blk[static_cast<std::size_t>(j)][1] - ref[static_cast<std::size_t>(j)][1]));
        }
    }
    CHECK(maxBlkDiff < 1.0e-12);
    const double symH2 = std::hypot(symH2Re, symH2Im) / (kN / 4.0);
    const double symH3 = std::hypot(symH3Re, symH3Im) / (kN / 4.0);
    const double asymH2 = std::hypot(asymH2Re, asymH2Im) / (kN / 4.0);
    CHECK(symH2 < 1.0e-6);       // Symmetric core cancels even harmonics
    CHECK(symH3 > 1.0e-4);       // Cubic magnetisation produces 3rd harmonic
    CHECK(asymH2 > 1.0e-4);      // Standing offset u0 produces 2nd harmonic
    CHECK(peakFlux > 0.1);
}

void PickupNetworkResponseAndBackgroundTracking()
{
    using namespace protocodus::dsp::circuits;
    CHECK(alignof(SwitchBusPickupNetwork<>) <= 8);
    CHECK(alignof(DualVolumePickupNetwork) <= 8);
    CHECK(alignof(CoverEddyFilter) <= 8);

    // 1. SwitchBusPickupNetwork: DC Ohm's law, parallel coils, tone roll-off, volume mute.
    SwitchBusPickupNetwork<3, 2> net;
    SwitchBusPickupNetwork<3, 2>::Configuration cfg {};
    cfg.coilConnected = { true, false, false };
    cfg.toneConnected = { true, false };
    cfg.volumeRotation = 1.0;
    cfg.toneRotation = { 1.0, 1.0 };
    CHECK(net.Prepare(48000.0, cfg));

    // Exact DC voltage divider: coil R (5950) in series with contact (1) into
    // (eddy 1M || volPot 250k+1 || amp 1M). Tone cap is open at DC.
    const double rLoad = 1.0 / (1.0 / cfg.coils[0].eddyOhms
                                + 1.0 / (cfg.load.potOhms + cfg.load.potEndOhms)
                                + 1.0 / cfg.load.ampInputOhms);
    const double expectedDc1 = rLoad / (cfg.coils[0].ohms + rLoad);
    double dcOut = 0.0;
    const double emf1[3] = { 1.0, 0.0, 0.0 };
    for (int i = 0; i < 16000; ++i)
        dcOut = net.Process(emf1);
    CHECK(std::fabs(dcOut - expectedDc1) < 5.0e-5);

    // Volume = 0 gives ~ -108 dB isolation.
    cfg.volumeRotation = 0.0;
    CHECK(net.Configure(cfg));
    for (int i = 0; i < 2000; ++i)
        dcOut = net.Process(emf1);
    CHECK(std::fabs(dcOut) < 1.0e-5);

    // Loaded single-coil resonance and tone roll-off at 3 kHz.
    cfg.volumeRotation = 1.0;
    auto measureGain = [&](double toneRot, double freqHz) {
        cfg.toneRotation[0] = toneRot;
        CHECK(net.Prepare(96000.0, cfg));
        const int n = 4800;
        double re = 0.0, im = 0.0;
        for (int i = 0; i < n; ++i)
        {
            const double ph = 2.0 * 3.14159265358979323846 * freqHz * i / 96000.0;
            const double in[3] = { std::sin(ph), 0.0, 0.0 };
            const double y = net.Process(in);
            if (i >= n / 2)
            {
                re += y * std::cos(ph);
                im += y * std::sin(ph);
            }
        }
        return std::hypot(re, im) / (n / 4.0);
    };
    const double bright3k = measureGain(1.0, 3000.0);
    const double dark3k = measureGain(0.0, 3000.0);
    const double bright100 = measureGain(1.0, 100.0);
    // Loaded Strat neck peaks above 100 Hz level near 3-4 kHz; tone 0 cuts >12 dB at 3 kHz.
    CHECK(bright3k > bright100 * 1.15);
    CHECK(dark3k < bright3k * 0.25);

    // Disconnected-coil background tank tracking: drive coil 1 while only coil 0 is connected.
    cfg.coilConnected = { true, false, false };
    cfg.toneRotation[0] = 1.0;
    CHECK(net.Prepare(48000.0, cfg));
    for (int i = 0; i < 200; ++i)
    {
        const double s = std::sin(2.0 * 3.14159265358979323846 * 440.0 * i / 48000.0);
        const double in[3] = { 0.0, s, 0.0 };
        const double y = net.Process(in);
        CHECK(std::fabs(y) < 1.0e-12); // Disconnected coil must not leak to jack
    }
    // Disconnected coil 1's internal voltage state must have tracked the drive!
    CHECK(std::fabs(net.State(4)) > 0.2);

    // 2. DualVolumePickupNetwork (Jazz Bass interaction).
    DualVolumePickupNetwork jazz;
    DualVolumePickupNetwork::Configuration jcfg {};
    jcfg.neckVolume = 0.0;
    jcfg.bridgeVolume = 1.0;
    CHECK(jazz.Prepare(48000.0, jcfg));
    double neckBleed = 0.0;
    for (int i = 0; i < 2000; ++i)
        neckBleed = jazz.Process(1.0, 0.0);
    CHECK(std::fabs(neckBleed) < 1.0e-4); // Neck muted at vol 0

    jazz.Reset();
    double bridgeSolo = 0.0;
    for (int i = 0; i < 4000; ++i)
        bridgeSolo = jazz.Process(0.0, 1.0);
    CHECK(bridgeSolo > 0.90 && bridgeSolo < 0.99); // Bridge still sounds cleanly

    // 3. CoverEddyFilter: exact FOH transfer magnitude at 13 kHz across 48/96/192 kHz + NaN guard.
    for (double fs : { 48000.0, 96000.0, 192000.0 })
    {
        CoverEddyFilter cover;
        cover.Prepare(fs, CoverEddyFilter::kDefaultCornerHz);
        const double step = 2.0 * 3.14159265358979323846 * CoverEddyFilter::kDefaultCornerHz / fs;
        const double pole = std::exp(-step);
        const double a = -std::expm1(-step) / step;
        const double b0 = 1.0 - a;
        const double b1 = a - pole;
        const std::complex<double> zInv = std::polar(1.0, -step);
        const double expectedMag = std::abs((b0 + b1 * zInv) / (1.0 - pole * zInv));
        const int n = static_cast<int>(0.05 * fs);
        double re = 0.0, im = 0.0;
        for (int i = 0; i < n; ++i)
        {
            const double ph = step * i;
            const double y = cover.Process(std::sin(ph));
            if (i >= n / 2)
            {
                re += y * std::cos(ph);
                im += y * std::sin(ph);
            }
        }
        const double mag = std::hypot(re, im) / (n / 4.0);
        CHECK(std::fabs(mag - expectedMag) < 2.0e-3);
        if (fs >= 192000.0)
            CHECK(std::fabs(mag - 0.70710678) < 0.02);
        CHECK(std::isfinite(cover.Process(std::numeric_limits<double>::quiet_NaN())));
    }

    // 4. PickupNetwork edge cases: NaN/Inf sanitization, all coils disconnected, mid-note switch continuity.
    {
        SwitchBusPickupNetwork<3, 2> swNet;
        SwitchBusPickupNetwork<3, 2>::Configuration swCfg {};
        swCfg.coilConnected = { true, false, false };
        swCfg.toneConnected = { true, false };
        swCfg.volumeRotation = 1.0;
        CHECK(swNet.Prepare(48000.0, swCfg));
        for (int i = 0; i < 200; ++i)
        {
            const double e = std::sin(2.0 * 3.14159265358979323846 * 440.0 * i / 48000.0);
            const double emf[3] = { e, e, e };
            CHECK(std::isfinite(swNet.Process(emf)));
        }
        // Switch mid-note to neck+middle without spikes or non-finite output.
        swCfg.coilConnected = { true, true, false };
        CHECK(swNet.Configure(swCfg));
        for (int i = 200; i < 400; ++i)
        {
            const double e = std::sin(2.0 * 3.14159265358979323846 * 440.0 * i / 48000.0);
            const double emf[3] = { e, e, e };
            const double y = swNet.Process(emf);
            CHECK(std::isfinite(y) && std::fabs(y) < 10.0);
        }
        // All coils disconnected: 0.1 uF tone cap + cable decay cleanly to silence (tau ~ 45 ms).
        swCfg.coilConnected = { false, false, false };
        CHECK(swNet.Configure(swCfg));
        double yMute = 0.0;
        for (int i = 0; i < 30000; ++i)
        {
            const double emf[3] = { 1.0, 1.0, 1.0 };
            yMute = swNet.Process(emf);
        }
        CHECK(std::isfinite(yMute) && std::fabs(yMute) < 1.0e-6);
        // NaN/Inf inputs stay finite.
        swCfg.coilConnected = { true, false, false };
        CHECK(swNet.Configure(swCfg));
        const double badEmf[3] = {
            std::numeric_limits<double>::quiet_NaN(),
            std::numeric_limits<double>::infinity(),
            -std::numeric_limits<double>::infinity()
        };
        CHECK(std::isfinite(swNet.Process(badEmf)));
    }
}

void PiezoChargeAmpExactResponseAndOverload()
{
    using namespace protocodus::dsp::circuits;
    CHECK(alignof(ReferenceChargeAmp) <= 8);

    // 1. PVDF film physical constants: 28 um film -> 380 pF / cm^2.
    ReferencePVDFPatch patch { 0.01, 0.01 }; // 1 cm^2
    CHECK(std::fabs(patch.Capacitance() - 380.0e-12) < 1.0e-12);
    CHECK(patch.FilmMass() > 0.0 && patch.LeakageResistance() > 1.0e11);

    // 2. Midband gain V_out = -Q / Cf across 44.1 / 48 / 96 / 192 kHz.
    ReferenceChargeAmp::Components parts {};
    const double expectedGain = 1.0 / parts.feedbackCapacitance;
    for (double fs : { 44100.0, 48000.0, 96000.0, 192000.0 })
    {
        ReferenceChargeAmp amp;
        CHECK(amp.Configure(fs, patch, parts));
        const double f = 500.0;
        const double qPeak = 100.0e-9; // 100 nC
        const int n = static_cast<int>(0.04 * fs);
        double re = 0.0, im = 0.0;
        for (int i = 0; i < n; ++i)
        {
            const double ph = 2.0 * 3.14159265358979323846 * f * i / fs;
            const double y = amp.ProcessCharge(qPeak * std::sin(ph));
            if (i >= n / 2)
            {
                re += y * std::cos(ph);
                im += y * std::sin(ph);
            }
        }
        const double measuredGain = std::hypot(re, im) / (n / 4.0) / qPeak;
        CHECK(std::fabs(measuredGain - expectedGain) < 5.0e-3 * expectedGain);
    }

    // 3. Step-charge exponential recovery time constant tau = Rf * Cf = 31.96 ms.
    {
        ReferenceChargeAmp amp;
        const double fs = 48000.0;
        CHECK(amp.Configure(fs, patch, parts));
        const double qStep = 100.0e-9;
        const double tau = parts.feedbackResistance * parts.feedbackCapacitance;
        const int steps = static_cast<int>(std::llround(tau * fs));
        double y0 = amp.ProcessCharge(qStep);
        CHECK(std::fabs(y0 + qStep / parts.feedbackCapacitance) < 5.0e-3 * std::fabs(y0));
        double yTau = y0;
        for (int i = 1; i <= steps; ++i)
            yTau = amp.ProcessCharge(qStep);
        const double expectedAtTau = -(qStep / parts.feedbackCapacitance) * std::exp(-1.0);
        CHECK(std::fabs(yTau - expectedAtTau) < 5.0e-3 * std::fabs(expectedAtTau));
    }

    // 4. Rail/slew overload KCL recovery + invalid Configure rejections + FlushTiny.
    {
        ReferenceChargeAmp amp;
        CHECK(!amp.Configure(1000.0, patch, parts)); // below 8 kHz
        CHECK(!amp.Configure(48000.0, ReferencePVDFPatch { -1.0, 0.01 }, parts));
        CHECK(amp.Configure(48000.0, patch, parts));

        // Drive huge charge to saturate +/-14 V rail.
        double y = amp.ProcessCharge(50.0e-6);
        CHECK(std::fabs(y) <= parts.outputRailVolts + 1.0e-12);
        CHECK(std::fabs(y) >= parts.outputRailVolts - 1.0e-6);
        // Remove charge and let it recover smoothly without NaN or sticking at rail.
        for (int i = 0; i < 20000; ++i)
            y = amp.ProcessCharge(0.0);
        CHECK(std::isfinite(y));
        CHECK(std::fabs(y) < 1.0e-3);
        CHECK(std::isfinite(amp.ProcessCharge(std::numeric_limits<double>::quiet_NaN())));
        amp.Reset();
        amp.FlushTiny();
        CHECK(amp.HasNoSubnormalState());

        // Slew-rate overload (below +/-14 V rail) enforces |dv/dt| <= slewRate and recovers cleanly.
        ReferenceChargeAmp::Components slewParts = parts;
        slewParts.slewVoltsPerSecond = 2.0e4; // 20 V/ms -> 0.417 V/sample at 48 kHz
        CHECK(amp.Configure(48000.0, patch, slewParts));
        const double maxStep = slewParts.slewVoltsPerSecond / 48000.0;
        // 4 uC step would jump to -4 V without slew limit (< 14 V rail), hitting slew cap instead.
        const double ySlew0 = amp.ProcessCharge(4.0e-6);
        CHECK(std::isfinite(ySlew0));
        CHECK(std::fabs(ySlew0) <= maxStep + 1.0e-9);
        CHECK(std::fabs(ySlew0) >= maxStep * 0.99);
        // Release charge and confirm smooth recovery back to 0.
        double yRec = ySlew0;
        for (int i = 0; i < 20000; ++i)
            yRec = amp.ProcessCharge(0.0);
        CHECK(std::isfinite(yRec) && std::fabs(yRec) < 1.0e-3);
    }
}

void DacQuantizerChecks()
{
    namespace cir = protocodus::dsp::circuits;
    namespace m = protocodus::dsp::math;

    static_assert(alignof(cir::R2rLadderTable) <= 8, "R2rLadderTable alignment > 8");
    static_assert(cir::GuardQuantBits(16, 2) == 18);
    static_assert(cir::GuardQuantBits(0, 2) == 0);

    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    // 1. StoreTruncated & StoreTruncatedPair: truncation toward zero + clamping + NaN guard.
    {
        constexpr double kScale = 256.0;
        constexpr double kInv = 1.0 / kScale;
        CHECK(cir::StoreTruncated(3.9 * kInv, kScale) == 3.0 * kInv);
        CHECK(cir::StoreTruncated(-3.9 * kInv, kScale) == -3.0 * kInv);
        CHECK(cir::StoreTruncated(-0.9 * kInv, kScale) == 0.0); // never sticks at -1 LSB
        CHECK(cir::StoreTruncated(5.0, kScale) == 1.0 - kInv);
        CHECK(cir::StoreTruncated(-5.0, kScale) == -1.0);
        CHECK(cir::StoreTruncated(nan, kScale) == 0.0);
        CHECK(cir::StoreTruncated(inf, kScale) == 0.0);

        const m::Double2 pair = cir::StoreTruncatedPair(
            m::Double2::Of(2.75 * kInv, -4.9 * kInv), kScale, kInv, -1.0, 1.0 - kInv);
        CHECK(pair[0] == 2.0 * kInv && pair[1] == -4.0 * kInv);
    }

    // 2. StoreStochasticZeroDeadzone: absorbing 0.5-LSB zero deadzone + unbiased mean.
    {
        constexpr double kScale = 256.0;
        constexpr double kInv = 1.0 / kScale;
        std::uint32_t rng = 0x12345678u;

        // Inside 0.5-LSB deadzone: exact zero for all draws.
        for (int i = 0; i < 1000; ++i)
        {
            CHECK(cir::StoreStochasticZeroDeadzone(0.49 * kInv, kScale, rng) == 0.0);
            CHECK(cir::StoreStochasticZeroDeadzone(-0.49 * kInv, kScale, rng) == 0.0);
        }

        // Outside deadzone: unbiased expected value E[Q(x)] == x on both + and - sides.
        constexpr int kDraws = 65536;
        for (double target : { 3.37 * kInv, -7.81 * kInv, 0.75 * kInv, -0.75 * kInv })
        {
            double sum = 0.0;
            for (int i = 0; i < kDraws; ++i)
            {
                const double q = cir::StoreStochasticZeroDeadzone(target, kScale, rng);
                CHECK(q >= -1.0 && q <= 1.0 - kInv);
                sum += q;
            }
            const double mean = sum / static_cast<double>(kDraws);
            CHECK(std::fabs(mean - target) < 0.015 * kInv);
        }

        // Endpoint safety: at hi with u near 1, never exceeds hi (including scale >= 2^29, S11).
        CHECK(cir::StoreStochasticZeroDeadzone(1.0 - kInv, kScale, kInv, -1.0, 1.0 - kInv, 0.999999) <= 1.0 - kInv);
        const double bigScale = static_cast<double>(1u << 30);
        const double bigInv = 1.0 / bigScale;
        const double bigHi = 1.0 - bigInv;
        CHECK(cir::StoreStochasticZeroDeadzone(bigHi, bigScale, bigInv, -1.0, bigHi, 1.0) <= bigHi);
        CHECK(cir::StoreStochasticZeroDeadzone(nan, kScale, rng) == 0.0);

        // Paired Double2 stochastic rounding matches scalar contract.
        std::uint32_t rngPair = 0x9e3779b9u;
        const m::Double2 deadPair = cir::StoreStochasticZeroDeadzonePair(
            m::Double2::Of(0.25 * kInv, -0.25 * kInv), kScale, kInv, -1.0, 1.0 - kInv, rngPair);
        CHECK(deadPair[0] == 0.0 && deadPair[1] == 0.0);
    }

    // 3. Uniform & Gain-Ranging PGA quantizers (+6 dB/step).
    {
        constexpr double kScale = 2048.0; // 12-bit signed
        constexpr double kInv = 1.0 / kScale;

        bool clipped = false;
        CHECK(cir::QuantizeUniform(0.5, kScale, kInv, clipped) == 0.5 && !clipped);
        CHECK(cir::QuantizeUniform(1.5, kScale, kInv, clipped) == (kScale - 1.0) * kInv && clipped);
        CHECK(cir::QuantizeUniform(-1.5, kScale, kInv, clipped) == -1.0 && clipped);
        CHECK(cir::QuantizeUniform(nan, kScale, kInv, clipped) == 0.0 && !clipped);

        // Gain-ranging 3 ranges: thresholds 0.5, 0.25, 0.125 -> ranges 0, 1, 2, 3.
        int range = -1;
        CHECK(std::fabs(cir::QuantizeGainRanging(0.75, kScale, kInv, 3, range, clipped) - 0.75) < kInv);
        CHECK(range == 0 && !clipped);
        (void)cir::QuantizeGainRanging(0.35, kScale, kInv, 3, range, clipped);
        CHECK(range == 1 && !clipped);
        (void)cir::QuantizeGainRanging(0.18, kScale, kInv, 3, range, clipped);
        CHECK(range == 2 && !clipped);

        // At low amplitude (< 0.125), 3-range PGA gives 8x finer quantization step (range 3).
        const double lowX = 0.05 + 0.375 * kInv; // between 12-bit uniform codes
        const double qUni = cir::QuantizeUniform(lowX, kScale, kInv);
        const double qPga = cir::QuantizeGainRanging(lowX, kScale, kInv, 3, range, clipped);
        CHECK(range == 3 && !clipped);
        CHECK(std::fabs(qPga - lowX) < std::fabs(qUni - lowX));
        CHECK(std::fabs(qPga - lowX) <= 0.5 * kInv / 8.0 + 1.0e-15);

        // General loop (ranges == 4) engages range 4 below 0.0625.
        (void)cir::QuantizeGainRanging(0.03, kScale, kInv, 4, range, clipped);
        CHECK(range == 4);

        // PGA resistor tolerance shifts ranges 1..3 slightly (~0.02%) and leaves range 0 exact.
        const double q0Clean = cir::QuantizeGainRanging(0.75, kScale, kInv, 3, false);
        const double q0Tol = cir::QuantizeGainRanging(0.75, kScale, kInv, 3, true);
        CHECK(q0Clean == q0Tol);
        const double q2Clean = cir::QuantizeGainRanging(0.20, kScale, kInv, 3, false);
        const double q2Tol = cir::QuantizeGainRanging(0.20, kScale, kInv, 3, true);
        CHECK(std::fabs(q2Tol - q2Clean) < 1.0e-3);

        // Signed 8-bit coefficient quantization (1/512 below 0.25, 1/128 at/above 0.25).
        CHECK(cir::QuantizeCoeff8(0.125 + 1.0 / 512.0) == 0.125 + 1.0 / 512.0);
        CHECK(cir::QuantizeCoeff8(0.5 + 1.0 / 128.0) == 0.5 + 1.0 / 128.0);
        CHECK(cir::QuantizeCoeff8(nan) == 0.0);
    }

    // 4. R-2R MSB DNL ladder table + Clean / Colored 18-bit & Q23 DAC converters.
    {
        for (int bits : { 12, 16, 18, 24 })
        {
            cir::R2rLadderTable ladder;
            const double dnlLsb = 0.75;
            ladder.Build(0xA5A55A5Au, dnlLsb, bits);
            CHECK(ladder.error[128] == 0.0); // exact zero error at code zero
            double sum = 0.0;
            double peak = 0.0;
            for (double e : ladder.error)
            {
                sum += e;
                peak = std::fmax(peak, std::fabs(e));
            }
            const double fullScale = static_cast<double>(1u << (bits - 1));
            CHECK(std::fabs(sum / 256.0) < 1.0e-16); // exact zero mean across all 256 segments
            CHECK(std::fabs(peak - dnlLsb / fullScale) < 1.0e-15);
        }

        // Zero DNL or NaN produces exact zero table.
        cir::R2rLadderTable flat;
        flat.Build(42u, 0.0, 18);
        for (double e : flat.error)
            CHECK(e == 0.0);
        flat.Build(42u, nan, 18);
        for (double e : flat.error)
            CHECK(e == 0.0);

        // Clean 18-bit round-halves-to-even + clamping + NaN safety.
        constexpr double kLsb18 = 1.0 / 131072.0;
        CHECK(cir::ConvertDacClean18(0.0) == 0.0);
        CHECK(cir::ConvertDacClean18(0.5 * kLsb18) == 0.0);         // tie to even (0)
        CHECK(cir::ConvertDacClean18(1.5 * kLsb18) == 2.0 * kLsb18); // tie to even (2)
        CHECK(cir::ConvertDacClean18(-1.5 * kLsb18) == -2.0 * kLsb18);
        CHECK(cir::ConvertDacClean18(2.0) == 131071.0 * kLsb18);
        CHECK(cir::ConvertDacClean18(-2.0) == -1.0);
        CHECK(cir::ConvertDacClean18(nan) == 0.0);
        CHECK(cir::ConvertDacClean18(inf) == 0.0);

        // Colored 18-bit: symmetric 1-LSB absorbing zero deadzone + ladder DNL.
        cir::R2rLadderTable ladder;
        ladder.Build(0x13579BDFu, 0.5, 18);
        CHECK(cir::ConvertDacColored18(0.99 * kLsb18, ladder) == 0.0);
        CHECK(cir::ConvertDacColored18(-0.99 * kLsb18, ladder) == 0.0);
        CHECK(cir::ConvertDacColored18(nan, ladder) == 0.0);
        const double colPos = cir::ConvertDacColored18(0.5, ladder);
        const int segPos = (65536 + 131072) >> 10;
        CHECK(std::fabs(colPos - (0.5 + ladder.Lookup(segPos))) < 1.0e-15);

        // Q23 fixed-point framing (including INT32_MIN UB-free safety).
        CHECK(cir::ConvertDacCleanQ23To18(0) == 0.0);
        CHECK(cir::ConvertDacCleanQ23To18(64) == kLsb18);
        CHECK(cir::ConvertDacCleanQ23To18(-64) == -kLsb18);
        CHECK(cir::ConvertDacCleanQ23To18(std::numeric_limits<std::int32_t>::min()) == -1.0);
        CHECK(cir::ConvertDacColoredQ23To18(63, ladder) == 0.0);
        CHECK(cir::ConvertDacColoredQ23To18(-63, ladder) == 0.0);
        CHECK(std::fabs(cir::ConvertDacColoredQ23To18(std::numeric_limits<std::int32_t>::min(), ladder)
                        - (-1.0 + ladder.Lookup(0))) < 1.0e-15);
    }
}

void CompanderG711Checks()
{
    namespace cir = protocodus::dsp::circuits;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const float fNan = std::numeric_limits<float>::quiet_NaN();
    const float fInf = std::numeric_limits<float>::infinity();

    // 1. Exact ITU-T G.711 Table 2a/2b mu-law reference codepoints (14-bit linear)
    CHECK(cir::MuLawEncode(0) == 0xFFu);
    CHECK(cir::MuLawDecode(0xFFu) == 0);
    CHECK(cir::MuLawDecode(0x7Fu) == 0);
    CHECK(cir::MuLawEncode(1) == 0xFEu && cir::MuLawDecode(0xFEu) == 2);
    CHECK(cir::MuLawEncode(-1) == 0x7Eu && cir::MuLawDecode(0x7Eu) == -2);
    CHECK(cir::MuLawEncode(30) == 0xF0u && cir::MuLawDecode(0xF0u) == 30);
    CHECK(cir::MuLawEncode(31) == 0xEFu && cir::MuLawDecode(0xEFu) == 33);
    CHECK(cir::MuLawEncode(95) == 0xDFu && cir::MuLawDecode(0xDFu) == 99);
    CHECK(cir::MuLawEncode(8158) == 0x80u && cir::MuLawDecode(0x80u) == 8031);
    CHECK(cir::MuLawEncode(-8158) == 0x00u && cir::MuLawDecode(0x00u) == -8031);
    CHECK(cir::MuLawEncode(std::numeric_limits<std::int16_t>::max()) == 0x80u);
    CHECK(cir::MuLawEncode(std::numeric_limits<std::int16_t>::min()) == 0x00u);

    // Exhaustive 256-codepoint mu-law roundtrip & monotonicity
    for (int c = 0; c < 256; ++c)
    {
        const std::uint8_t code = static_cast<std::uint8_t>(c);
        const std::int16_t lin = cir::MuLawDecode(code);
        if (code != 0x7Fu) // -0 decodes to 0, re-encodes to +0 (0xFF)
            CHECK(cir::MuLawEncode(lin) == code);
    }
    // Positive codes 0xFF down to 0x80 strictly increase 0..8031
    for (int c = 0xFF; c > 0x80; --c)
        CHECK(cir::MuLawDecode(static_cast<std::uint8_t>(c - 1)) > cir::MuLawDecode(static_cast<std::uint8_t>(c)));
    // Negative codes 0x7F down to 0x00 strictly decrease 0..-8031
    for (int c = 0x7F; c > 0x00; --c)
        CHECK(cir::MuLawDecode(static_cast<std::uint8_t>(c - 1)) < cir::MuLawDecode(static_cast<std::uint8_t>(c)));

    // 2. Exact ITU-T G.711 Table 1a/1b A-law reference codepoints (13-bit linear,
    //    one's-complement negative magnitude matching ITU-T G.191 / Sun g711.c)
    CHECK(cir::ALawEncode(0) == 0xD5u && cir::ALawDecode(0xD5u) == 1);
    CHECK(cir::ALawEncode(-1) == 0x55u && cir::ALawDecode(0x55u) == -1);
    CHECK(cir::ALawEncode(-2) == 0x55u && cir::ALawEncode(-3) == 0x54u);
    CHECK(cir::ALawEncode(31) == 0xDAu && cir::ALawDecode(0xDAu) == 31);
    CHECK(cir::ALawEncode(-32) == 0x5Au && cir::ALawDecode(0x5Au) == -31);
    CHECK(cir::ALawEncode(32) == 0xC5u && cir::ALawDecode(0xC5u) == 33);
    CHECK(cir::ALawEncode(-33) == 0x45u && cir::ALawDecode(0x45u) == -33);
    CHECK(cir::ALawEncode(64) == 0xF5u && cir::ALawDecode(0xF5u) == 66);
    CHECK(cir::ALawEncode(4095) == 0xAAu && cir::ALawDecode(0xAAu) == 4032);
    CHECK(cir::ALawEncode(-4095) == 0x2Au && cir::ALawDecode(0x2Au) == -4032);
    CHECK(cir::ALawEncode(-4096) == 0x2Au);
    CHECK(cir::ALawEncode(std::numeric_limits<std::int16_t>::max()) == 0xAAu);
    CHECK(cir::ALawEncode(std::numeric_limits<std::int16_t>::min()) == 0x2Au);

    // Exhaustive 256-codepoint A-law bijection & odd symmetry
    for (int c = 0; c < 256; ++c)
    {
        const std::uint8_t code = static_cast<std::uint8_t>(c);
        const std::int16_t lin = cir::ALawDecode(code);
        CHECK(cir::ALawEncode(lin) == code);
        CHECK(cir::ALawDecode(static_cast<std::uint8_t>(code ^ 0x80u)) == -lin);
    }

    // 3. Roundtrip SNR on 1 kHz sine at -6 dBFS and -30 dBFS (G.711 spec ~38 dB)
    for (double amp : {0.5, 0.0316227766})
    {
        double sigMu = 0.0, errMu = 0.0, sigA = 0.0, errA = 0.0;
        for (int n = 0; n < 4096; ++n)
        {
            const double s = amp * std::sin(2.0 * 3.14159265358979323846 * 1000.0 * static_cast<double>(n) / 48000.0);
            const std::int16_t in14 = static_cast<std::int16_t>(std::lround(s * 8158.0));
            const std::int16_t out14 = cir::MuLawDecode(cir::MuLawEncode(in14));
            sigMu += static_cast<double>(in14) * static_cast<double>(in14);
            const double dMu = static_cast<double>(out14 - in14);
            errMu += dMu * dMu;

            const std::int16_t in13 = static_cast<std::int16_t>(std::lround(s * 4095.0));
            const std::int16_t out13 = cir::ALawDecode(cir::ALawEncode(in13));
            sigA += static_cast<double>(in13) * static_cast<double>(in13);
            const double dA = static_cast<double>(out13 - in13);
            errA += dA * dA;
        }
        const double snrMu = 10.0 * std::log10(sigMu / errMu);
        const double snrA = 10.0 * std::log10(sigA / errA);
        std::printf("G.711 SNR (amp=%.3f): mu-law %.2f dB, A-law %.2f dB\n", amp, snrMu, snrA);
        // ITU-T G.711/G.712 piecewise-linear SNR: ~37-38 dB on the logarithmic
        // plateau (-6 dBFS) and ~33-34 dB near the chord-0 knee (-30 dBFS).
        const double minSnr = amp > 0.1 ? 36.5 : 32.5;
        CHECK(snrMu > minSnr && snrA > minSnr);
    }

    // 4. Continuous MuLawCompress/Expand (mu=255) & ALawCompress/Expand (A=87.6) vs <cmath>
    const double testVals[] = {
        -1.0, -0.75, -0.25, -0.05, -1.0 / 87.6, -0.005, -1.0e-6, -1.0e-12,
        0.0, 1.0e-12, 1.0e-6, 0.005, 1.0 / 87.6, 0.05, 0.25, 0.75, 1.0
    };
    const double mu = 255.0;
    const double A = 87.6;
    const double lnA1 = 1.0 + std::log(A);
    for (double x : testVals)
    {
        const double ax = std::fabs(x);
        const double refMuC = std::copysign(std::log1p(mu * ax) / std::log1p(mu), x);
        const double gotMuC = cir::MuLawCompress(x);
        CHECK(std::fabs(gotMuC - refMuC) < 1.0e-14);
        const double gotMuE = cir::MuLawExpand(gotMuC);
        CHECK(std::fabs(gotMuE - x) < 1.0e-13 * (1.0 + ax));

        const double refAC = std::copysign(ax < 1.0 / A ? (A * ax / lnA1) : ((1.0 + std::log(A * ax)) / lnA1), x);
        const double gotAC = cir::ALawCompress(x);
        CHECK(std::fabs(gotAC - refAC) < 1.0e-14);
        const double gotAE = cir::ALawExpand(gotAC);
        CHECK(std::fabs(gotAE - x) < 1.0e-13 * (1.0 + ax));

        // Float overloads
        const float xf = static_cast<float>(x);
        const float gotMuCf = cir::MuLawCompress(xf);
        const float gotMuEf = cir::MuLawExpand(gotMuCf);
        CHECK(std::fabs(gotMuEf - xf) < 2.0e-6f * (1.0f + std::fabs(xf)));
        const float gotACf = cir::ALawCompress(xf);
        const float gotAEf = cir::ALawExpand(gotACf);
        CHECK(std::fabs(gotAEf - xf) < 2.0e-6f * (1.0f + std::fabs(xf)));
    }

    // NaN / +-Inf / out-of-range clamping safety
    CHECK(cir::MuLawCompress(nan) == 0.0 && cir::MuLawExpand(nan) == 0.0);
    CHECK(cir::ALawCompress(nan) == 0.0 && cir::ALawExpand(nan) == 0.0);
    CHECK(cir::MuLawCompress(fNan) == 0.0f && cir::MuLawExpand(fNan) == 0.0f);
    CHECK(cir::ALawCompress(fNan) == 0.0f && cir::ALawExpand(fNan) == 0.0f);
    CHECK(cir::MuLawCompress(inf) == 1.0 && cir::MuLawCompress(-inf) == -1.0);
    CHECK(cir::MuLawExpand(inf) == 1.0 && cir::MuLawExpand(-inf) == -1.0);
    CHECK(cir::ALawCompress(inf) == 1.0 && cir::ALawCompress(-inf) == -1.0);
    CHECK(cir::ALawExpand(inf) == 1.0 && cir::ALawExpand(-inf) == -1.0);
    CHECK(cir::MuLawCompress(fInf) == 1.0f && cir::MuLawCompress(-fInf) == -1.0f);
    CHECK(cir::ALawCompress(10.0) == 1.0 && cir::ALawExpand(-10.0) == -1.0);
    CHECK(cir::MuLawCompress(0.5, 0.0) == 0.5 && cir::ALawCompress(0.5, 0.5) == 0.5);
    CHECK(cir::MuLawExpand(0.5, nan) == 0.5 && cir::ALawExpand(0.5, nan) == 0.5);
}

void PiezoPreampHotInputAndNonFiniteSafety()
{
    using protocodus::dsp::circuits::PiezoPreamp;
    using protocodus::dsp::circuits::GatedPiezoPreamp;
    static_assert(alignof(PiezoPreamp) <= 8, "PiezoPreamp alignment > 8");

    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double pinf = std::numeric_limits<double>::infinity();

    PiezoPreamp circuit;
    circuit.Prepare(48000.0);
    circuit.AddRestingVoltage(qnan);
    circuit.AddRestingVoltage(1.0e20);
    circuit.Reset();

    for (double bad : {qnan, pinf, -pinf, 1.0e20, -1.0e20})
    {
        const double y = circuit.Process(bad);
        CHECK(std::isfinite(y) && std::fabs(y) < 100.0);
    }
    // Feed silence after 1e20 spikes: output stays bounded and IsQuiet() recovers promptly.
    bool recoveredQuiet = false;
    for (int n = 0; n < 48000 * 12; ++n)
    {
        const double y = circuit.Process(0.0);
        CHECK(std::isfinite(y) && std::fabs(y) < 100.0);
        if (circuit.IsQuiet())
        {
            recoveredQuiet = true;
            break;
        }
    }
    CHECK(recoveredQuiet);

    // GatedPiezoPreamp also recovers cleanly from 1e20 spikes.
    GatedPiezoPreamp gated;
    gated.Prepare(48000.0);
    CHECK(std::isfinite(gated.Process(1.0e20)));
    CHECK(std::isfinite(gated.Process(-1.0e20)));
    bool gatedQuiet = false;
    for (int n = 0; n < 48000 * 12; ++n)
    {
        const double y = gated.Process(0.0);
        CHECK(std::isfinite(y) && std::fabs(y) < 100.0);
        if (gated.IsQuiet())
        {
            gatedQuiet = true;
            break;
        }
    }
    CHECK(gatedQuiet);
    std::printf("PiezoPreamp hot-input (1e20) & non-finite containment verified\n");
}

void PassACircuitsHardeningRegressions()
{
    const double dNan = std::numeric_limits<double>::quiet_NaN();
    const double dInf = std::numeric_limits<double>::infinity();

    // 1. PickupNetwork::Prepare failure must roll back sampleRate_ atomically (no mismatched rate/coeffs).
    {
        using protocodus::dsp::circuits::SwitchBusPickupNetwork;
        using protocodus::dsp::circuits::DualVolumePickupNetwork;

        SwitchBusPickupNetwork<3, 2> sw;
        SwitchBusPickupNetwork<3, 2>::Configuration good {};
        SwitchBusPickupNetwork<3, 2>::Configuration bad {};
        bad.coils[0].henries = -1.0;

        // Fresh unprepared instance stays unprepared on failed Prepare.
        CHECK(!sw.Prepare(96000.0, bad));
        CHECK(!sw.IsPrepared());
        CHECK(sw.SampleRate() == 48000.0);

        // Prepared instance at 48 kHz keeps 48 kHz rate & valid response on failed Prepare(96 kHz, bad).
        CHECK(sw.Prepare(48000.0, good));
        CHECK(sw.IsPrepared() && sw.SampleRate() == 48000.0);
        CHECK(!sw.Prepare(96000.0, bad));
        CHECK(sw.IsPrepared() && sw.SampleRate() == 48000.0);
        const double emf[3] = { 0.5, 0.0, 0.0 };
        for (int i = 0; i < 64; ++i)
            CHECK(std::isfinite(sw.Process(emf)));

        DualVolumePickupNetwork dv;
        DualVolumePickupNetwork::Configuration dvGood {};
        DualVolumePickupNetwork::Configuration dvBad {};
        dvBad.load.potOhms = 0.0;

        CHECK(!dv.Prepare(96000.0, dvBad));
        CHECK(!dv.IsPrepared());
        CHECK(dv.SampleRate() == 48000.0);

        CHECK(dv.Prepare(48000.0, dvGood));
        CHECK(dv.IsPrepared() && dv.SampleRate() == 48000.0);
        CHECK(!dv.Prepare(96000.0, dvBad));
        CHECK(dv.IsPrepared() && dv.SampleRate() == 48000.0);
        for (int i = 0; i < 64; ++i)
            CHECK(std::isfinite(dv.Process(0.5, 0.25)));
    }

    // 2. LinearCircuit: setup bounds/capacity validation and SetResistance(i, 0/neg/NaN) pivot safety.
    {
        LinearCircuit<2, 1, 1, 1> c;
        const int rIdx = c.AddResistor(1, 2, 1000.0);
        const int cIdx = c.AddCapacitor(2, 0, 1.0e-6);
        const int inIdx = c.AddVoltageInput(1, 0);
        const int outIdx = c.AddVoltageOutput(2, 0);
        CHECK(rIdx == 0 && cIdx == 0 && inIdx == 0 && outIdx == 0);

        // Out-of-bounds nodes & invalid component values rejected with -1.
        CHECK(c.AddResistor(-1, 1, 1000.0) == -1);
        CHECK(c.AddResistor(1, 99, 1000.0) == -1);
        CHECK(c.AddResistor(1, 2, 0.0) == -1);
        CHECK(c.AddResistor(1, 2, -10.0) == -1);
        CHECK(c.AddResistor(1, 2, dNan) == -1);
        CHECK(c.AddCapacitor(1, 0, 0.0) == -1);
        CHECK(c.AddVoltageInput(1, 0) == -1); // MaxInputs == 1 full
        CHECK(c.AddVoltageOutput(1, 0) == -1); // MaxOutputs == 1 full
        CHECK(c.AddSourceCurrentOutput(99) == -1);

        // Fill remaining resistor slots to capacity (kMaxResistors = 4 * 2 = 8); 9th returns -1.
        for (int k = 1; k < LinearCircuit<2, 1, 1, 1>::kMaxResistors; ++k)
            CHECK(c.AddResistor(2, 0, 1.0e6) == k);
        CHECK(c.AddResistor(2, 0, 1.0e6) == -1);

        c.Prepare(48000.0);
        const double u = 1.0;
        double yBefore = 0.0;
        c.Process(&u, &yBefore);
        CHECK(std::isfinite(yBefore) && yBefore > 0.0);

        // Bad resistance / reactance / out-of-range indices must be ignored (no NaN pivot).
        c.SetResistance(rIdx, 0.0);
        c.SetResistance(rIdx, -100.0);
        c.SetResistance(rIdx, dNan);
        c.SetResistance(rIdx, dInf);
        c.SetResistance(-1, 100.0);
        c.SetResistance(999, 100.0);
        c.SetReactance(cIdx, 0.0);
        c.SetReactance(cIdx, -1.0e-6);
        c.SetReactance(cIdx, dNan);
        c.SetPot(-1, 0.5);
        c.SetPot(99, 0.5);
        c.Update();

        double yAfter = 0.0;
        c.Process(&u, &yAfter);
        CHECK(std::isfinite(yAfter) && yAfter > 0.0);

        // Bad sampleRate in Prepare falls back safely instead of dividing by 0.
        c.Prepare(0.0);
        c.Prepare(dNan);
        double ySafe = 0.0;
        c.Process(&u, &ySafe);
        CHECK(std::isfinite(ySafe));

        // TaperFraction(taper, NaN) stays finite.
        CHECK(std::isfinite(protocodus::dsp::circuits::TaperFraction(protocodus::dsp::circuits::Taper::Audio, dNan)));
    }
}

} // namespace

void RosenbrockAndExponentialSolverChecks()
{
    namespace circuits = protocodus::dsp::circuits;
    // 1. 2nd-order convergence on nonlinear logistic ODE dx/dt = -x - x^2, x(0) = 1.
    //    Exact solution: x(t) = 1 / (2*exp(t) - 1).
    auto rhs = [](const double* s, double* f) noexcept {
        f[0] = -s[0] - s[0] * s[0];
    };
    auto jac = [](const double* s, double* j) noexcept {
        j[0] = -1.0 - 2.0 * s[0];
    };
    const double exactT1 = 1.0 / (2.0 * std::exp(1.0) - 1.0);

    auto runRow2 = [&](int steps) -> double {
        circuits::Rosenbrock23<2> solver;
        double x[1] { 1.0 };
        const double h = 1.0 / static_cast<double>(steps);
        for (int s = 0; s < steps; ++s)
            CHECK(solver.Step(x, 1, h, rhs, jac));
        return std::fabs(x[0] - exactT1);
    };
    const double err20 = runRow2(20);
    const double err40 = runRow2(40);
    CHECK(err20 < 5.0e-4);
    CHECK(err40 < err20 * 0.30); // ~4x reduction for 2nd order

    // 2. Extreme stiffness L-stability: dx/dt = -1e7 * x, h = 0.01 (lambda*h = -1e5).
    {
        circuits::Rosenbrock23<2> solver;
        double x[1] { 1.0 };
        auto stiffRhs = [](const double* s, double* f) noexcept { f[0] = -1.0e7 * s[0]; };
        auto stiffJac = [](const double*, double* j) noexcept { j[0] = -1.0e7; };
        CHECK(solver.Step(x, 1, 0.01, stiffRhs, stiffJac));
        CHECK(std::isfinite(x[0]) && std::fabs(x[0]) < 1.0e-3);
    }

    // 3. ExponentialRosenbrockStep: exact on linear 2x2 stiff system dx/dt = A x.
    {
        double x[2] { 1.0, -0.5 };
        auto linRhs = [](const double* s, double* f) noexcept {
            f[0] = -500.0 * s[0] + 10.0 * s[1];
            f[1] = -2.0 * s[1];
        };
        auto linJac = [](const double*, double* j) noexcept {
            j[0] = -500.0; j[1] = 10.0;
            j[2] = 0.0;    j[3] = -2.0;
        };
        CHECK(circuits::ExponentialRosenbrockStep<2>(x, 2, 0.01, linRhs, linJac));
        const double x1Exact = -0.5 * std::exp(-0.02);
        CHECK(std::fabs(x[1] - x1Exact) < 1.0e-12);
        CHECK(std::isfinite(x[0]) && std::fabs(x[0]) < 0.02);
    }

    // 4. StepAdaptive triggers substepping on sharp nonlinear transients and rejects NaN cleanly.
    {
        circuits::Rosenbrock23<2> solver;
        double x[1] { 2.5 };
        const int sub = solver.StepAdaptive(x, 1, 0.1, 1.0e-5, 8, rhs, jac);
        CHECK(sub >= 2 && sub <= 8);
        double bad[1] { std::numeric_limits<double>::quiet_NaN() };
        CHECK(!solver.Step(bad, 1, 0.01, rhs, jac));
    }

    std::printf("Circuits: Rosenbrock23 & ExponentialRosenbrockStep verified\n");
}

void ContractiveBalanceStateSpaceAndPickupTests()
{
    namespace circuits = protocodus::dsp::circuits;
    namespace math = protocodus::dsp::math;

    static_assert(alignof(circuits::StateSpaceCircuit<6, 2, 1>) <= 8, "Rack alignment");
    static_assert(alignof(circuits::StateSpaceCircuit<9, 3, 1>) <= 8, "Rack alignment");
    static_assert(alignof(circuits::StateSpaceCircuit<20, 1, 1>) <= 8, "Rack alignment");
    static_assert(alignof(circuits::SwitchBusPickupNetwork<>) <= 8, "Rack alignment");
    static_assert(alignof(circuits::DualVolumePickupNetwork) <= 8, "Rack alignment");

    // Independent power-iteration spectral-norm verifier (non-circular against ContractiveBalance Jacobi).
    const auto powerSpectralNorm = [](const double* mat, std::size_t n) {
        double bestNorm = 0.0;
        std::uint64_t seed = 0x517cc1b727220a95ULL ^ static_cast<std::uint64_t>(n);
        auto nextUnit = [&]() {
            seed ^= seed >> 12;
            seed ^= seed << 25;
            seed ^= seed >> 27;
            return static_cast<double>((seed * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0) * 2.0 - 1.0;
        };
        for (int trial = 0; trial < 4; ++trial)
        {
            std::array<double, 16> v {}, y {}, z {};
            double nrm = 0.0;
            for (std::size_t i = 0; i < n; ++i)
            {
                v[i] = nextUnit();
                nrm += v[i] * v[i];
            }
            nrm = std::sqrt(nrm);
            if (nrm == 0.0)
                continue;
            for (std::size_t i = 0; i < n; ++i)
                v[i] /= nrm;

            double sigma = 0.0;
            double prevSigma = -1.0;
            for (int iter = 0; iter < 4000; ++iter)
            {
                double ySq = 0.0;
                for (std::size_t i = 0; i < n; ++i)
                {
                    double sum = 0.0;
                    for (std::size_t j = 0; j < n; ++j)
                        sum += mat[i * n + j] * v[j];
                    y[i] = sum;
                    ySq += sum * sum;
                }
                sigma = std::sqrt(ySq);
                if (iter > 10 && std::fabs(sigma - prevSigma) <= 1.0e-15 * std::max(1.0, sigma))
                    break;
                prevSigma = sigma;
                double zSq = 0.0;
                for (std::size_t j = 0; j < n; ++j)
                {
                    double sum = 0.0;
                    for (std::size_t i = 0; i < n; ++i)
                        sum += mat[i * n + j] * y[i];
                    z[j] = sum;
                    zSq += sum * sum;
                }
                const double zNorm = std::sqrt(zSq);
                if (zNorm == 0.0)
                {
                    sigma = 0.0;
                    break;
                }
                for (std::size_t j = 0; j < n; ++j)
                    v[j] = z[j] / zNorm;
            }
            if (sigma > bestNorm)
                bestNorm = sigma;
        }
        return bestNorm;
    };

    const auto packPhiNorm = [&](const auto& solver, std::size_t n) {
        std::array<double, 16 * 16> phi {};
        for (std::size_t r = 0; r < n; ++r)
            for (std::size_t c = 0; c < n; ++c)
                phi[r * n + c] = solver.Phi(r, c);
        return powerSpectralNorm(phi.data(), n);
    };

    // 0. Non-circular 6x6, 9x9, and 16x16 random matrix norm check against independent power iteration.
    {
        std::mt19937_64 rng(0x7a129f33ULL);
        std::uniform_real_distribution<double> dist(-1.0, 1.0);
        for (const std::size_t dim : { std::size_t {6}, std::size_t {9}, std::size_t {16} })
        {
            for (int sample = 0; sample < 4; ++sample)
            {
                std::array<double, 16 * 16> mat {};
                for (std::size_t i = 0; i < dim; ++i)
                    for (std::size_t j = 0; j < dim; ++j)
                        mat[i * dim + j] = ((sample == 3 && j >= i) ? 2.0 : 0.6) * dist(rng);
                const double jacobiNorm = math::detail::SpectralNorm2<16>(mat.data(), dim);
                const double powerNorm = powerSpectralNorm(mat.data(), dim);
                CHECK(std::fabs(jacobiNorm - powerNorm) <= 1.0e-10 * std::max(1.0, powerNorm));
            }
        }
    }

    // 1. Non-normal Schur-stable StateSpaceCircuit: ||Phi||_2 > 1 -> ||Phi_tilde||_2 < 1,
    //    impulse + multi-tone transfer-function equivalence (< 1e-11), D preserved,
    //    and MaxStates > 16 guard.
    {
        constexpr double fs = 48000.0;
        const double a[9] = {
            -1200.0, 24000.0, 0.0,
            0.0,    -1500.0,  24000.0,
            0.0,     0.0,   -1800.0
        };
        const double b[3] = { 10.0, -5.0, 40.0 };
        const double c[3] = { 0.8, -0.35, 0.6 };
        const double d[1] = { 0.25 };

        circuits::StateSpaceCircuit<3, 1, 1> ref;
        circuits::StateSpaceCircuit<3, 1, 1> bal;
        CHECK(ref.Discretize(fs, a, b, 3, 1, 1));
        CHECK(bal.Discretize(fs, a, b, 3, 1, 1));
        ref.SetOutputMatrices(c, d);
        bal.SetOutputMatrices(c, d);

        const double origNorm = packPhiNorm(ref, 3);
        CHECK(origNorm > 1.0);

        math::ContractiveBalanceReport rep {};
        CHECK(bal.BalanceContractive(&rep));
        CHECK(bal.IsContractiveBalanced());
        CHECK(rep.converged);
        CHECK(rep.originalSpectralNorm > 1.0);
        CHECK(rep.balancedSpectralNorm < 1.0);
        const double measuredPowerNorm = packPhiNorm(bal, 3);
        std::array<double, 9> balPhi {};
        for (std::size_t r = 0; r < 3; ++r)
            for (std::size_t c = 0; c < 3; ++c)
                balPhi[r * 3 + c] = bal.Phi(r, c);
        const double measuredJacobiNorm = math::detail::SpectralNorm2<16>(balPhi.data(), 3);
        CHECK(measuredJacobiNorm < 1.0);
        CHECK(measuredPowerNorm < 1.0);
        CHECK(std::fabs(measuredJacobiNorm - rep.balancedSpectralNorm) < 1.0e-12);
        CHECK(std::fabs(measuredPowerNorm - rep.balancedSpectralNorm) < 1.0e-6);

        double maxErr = 0.0;
        for (int n = 0; n < 1024; ++n)
        {
            const double u = (n == 0) ? 1.0
                : 0.4 * std::sin(2.0 * 3.14159265358979323846 * 620.0 * n / fs)
                + 0.2 * std::cos(2.0 * 3.14159265358979323846 * 3100.0 * n / fs);
            const double yRef = ref.Process(u);
            const double yBal = bal.Process(u);
            maxErr = std::max(maxErr, std::fabs(yRef - yBal));
        }
        CHECK(maxErr < 1.0e-11);

        // SetOutputMatrices called AFTER BalanceContractive preserves equivalence.
        const double c2[3] = { -0.2, 1.1, 0.4 };
        const double d2[1] = { -0.15 };
        ref.SetOutputMatrices(c2, d2);
        bal.SetOutputMatrices(c2, d2);
        double maxAfterC = 0.0;
        for (int n = 0; n < 256; ++n)
        {
            const double u = std::sin(2.0 * 3.14159265358979323846 * 880.0 * n / fs);
            maxAfterC = std::max(maxAfterC, std::fabs(ref.Process(u) - bal.Process(u)));
        }
        CHECK(maxAfterC < 1.0e-11);

        // UnbalanceContractive restores physical matrices and preserves state seamlessly.
        CHECK(bal.UnbalanceContractive());
        CHECK(!bal.IsContractiveBalanced());
        double maxUnbal = 0.0;
        for (int n = 0; n < 256; ++n)
        {
            const double u = std::sin(2.0 * 3.14159265358979323846 * 440.0 * n / fs);
            maxUnbal = std::max(maxUnbal, std::fabs(ref.Process(u) - bal.Process(u)));
        }
        CHECK(maxUnbal < 1.0e-11);

        // Adversarial guards:
        // (a) Partial active subspace rejects BalanceContractive(), and balanced mode rejects SetActiveSubspace().
        const std::size_t subRows[2] = { 0, 1 };
        const std::size_t subIn[1] = { 0 };
        CHECK(bal.SetActiveSubspace(subRows, 2, subIn, 1));
        CHECK(!bal.BalanceContractive());
        CHECK(!bal.IsContractiveBalanced());
        const std::size_t fullRows[3] = { 0, 1, 2 };
        CHECK(bal.SetActiveSubspace(fullRows, 3, subIn, 1));
        CHECK(bal.BalanceContractive());
        CHECK(bal.IsContractiveBalanced());
        CHECK(!bal.SetActiveSubspace(subRows, 2, subIn, 1));
        CHECK(bal.ActiveStateCount() == 3);

        // (b) ApplySimilarityTransform rejects non-inverse (S, S_inv) without corrupting state.
        const double badS[9] = { 2.0, 0.0, 0.0,  0.0, 1.0, 0.0,  0.0, 0.0, 1.0 };
        const double badSInv[9] = { 1.0, 0.0, 0.0,  0.0, 1.0, 0.0,  0.0, 0.0, 1.0 };
        const double yBeforeBad = bal.Process(0.1);
        const double yRefBefore = ref.Process(0.1);
        CHECK(std::fabs(yBeforeBad - yRefBefore) < 1.0e-11);
        CHECK(!bal.ApplySimilarityTransform(badS, badSInv));
        CHECK(bal.IsContractiveBalanced());
        CHECK(std::fabs(bal.Process(0.1) - ref.Process(0.1)) < 1.0e-11);

        // (c) PhysicalSetState sets physical coordinates accurately in both balanced and unbalanced modes.
        CHECK(ref.PhysicalSetState(0, 1.25));
        CHECK(ref.PhysicalSetState(1, -0.5));
        CHECK(ref.PhysicalSetState(2, 0.75));
        CHECK(bal.PhysicalSetState(0, 1.25));
        CHECK(bal.PhysicalSetState(1, -0.5));
        CHECK(bal.PhysicalSetState(2, 0.75));
        CHECK(!bal.PhysicalSetState(3, 1.0));
        CHECK(!bal.PhysicalSetState(0, std::numeric_limits<double>::quiet_NaN()));
        CHECK(!bal.PhysicalSetState(0, std::numeric_limits<double>::infinity()));
        for (std::size_t idx = 0; idx < 3; ++idx)
            CHECK(std::fabs(bal.PhysicalState(idx) - ref.PhysicalState(idx)) < 1.0e-12);
        for (int n = 0; n < 64; ++n)
        {
            const double u = 0.25 * std::sin(2.0 * 3.14159265358979323846 * 550.0 * n / fs);
            CHECK(std::fabs(ref.Process(u) - bal.Process(u)) < 1.0e-11);
        }

        // numStates > 16 is rejected cleanly without mutating circuit state.
        circuits::StateSpaceCircuit<20, 1, 1> big;
        std::array<double, 18 * 18> bigA {};
        std::array<double, 18> bigB {};
        for (std::size_t i = 0; i < 18; ++i)
        {
            bigA[i * 18 + i] = -500.0;
            bigB[i] = 500.0;
        }
        CHECK(big.Discretize(fs, bigA.data(), bigB.data(), 18, 1, 1));
        math::ContractiveBalanceReport bigRep {};
        CHECK(!big.BalanceContractive(&bigRep));
        CHECK(!big.IsContractiveBalanced());
        CHECK(!bigRep.converged);
        CHECK(std::isfinite(big.Process(1.0)));
    }

    // 2. Click-free live pot sweeps across repeated Discretize() + BalanceContractive().
    {
        constexpr double fs = 48000.0;
        circuits::StateSpaceCircuit<4, 1, 1> ref;
        circuits::StateSpaceCircuit<4, 1, 1> bal;

        auto configurePot = [&](double potAlpha, bool rebalance) {
            const double damping = 80.0 + 900.0 * potAlpha;
            const double coupling = 18000.0 + 12000.0 * (1.0 - potAlpha);
            const double a[16] = {
                -damping,  coupling, 0.0,      0.0,
                -200.0,   -140.0,    coupling, 0.0,
                0.0,      -180.0,   -160.0,    coupling * 0.5,
                0.0,       0.0,     -120.0,   -220.0 - 400.0 * potAlpha
            };
            const double b[4] = { 200.0 + 100.0 * potAlpha, 0.0, 50.0, 0.0 };
            const double c[4] = { 0.4, 0.3, -0.2, 0.7 };
            const double d[1] = { 0.05 };
            CHECK(ref.Discretize(fs, a, b, 4, 1, 1));
            CHECK(bal.Discretize(fs, a, b, 4, 1, 1));
            ref.SetOutputMatrices(c, d);
            bal.SetOutputMatrices(c, d);
            if (rebalance)
            {
                math::ContractiveBalanceReport rep {};
                CHECK(bal.BalanceContractive(&rep));
                CHECK(rep.balancedSpectralNorm < 1.0);
            }
        };

        configurePot(0.0, true);
        // Repeated BalanceContractive() without Discretize() is also seamless.
        CHECK(bal.BalanceContractive());

        double maxSweepErr = 0.0;
        double maxBoundaryStepDiff = 0.0;
        double prevRefY = 0.0;
        double prevBalY = 0.0;
        int sample = 0;
        for (int step = 0; step < 8; ++step)
        {
            const double alpha = static_cast<double>(step) / 7.0;
            if (step > 0)
                configurePot(alpha, true);

            for (int i = 0; i < 128; ++i, ++sample)
            {
                const double u = std::sin(2.0 * 3.14159265358979323846 * 440.0 * sample / fs);
                const double yRef = ref.Process(u);
                const double yBal = bal.Process(u);
                maxSweepErr = std::max(maxSweepErr, std::fabs(yRef - yBal));
                if (i == 0 && step > 0)
                    maxBoundaryStepDiff = std::max(maxBoundaryStepDiff, std::fabs((yBal - prevBalY) - (yRef - prevRefY)));
                prevRefY = yRef;
                prevBalY = yBal;
            }
        }
        CHECK(maxSweepErr < 1.0e-11);
        CHECK(maxBoundaryStepDiff < 1.0e-11);
    }

    // 3. DualVolumePickupNetwork: ||Phi_tilde||_2 < 1.0, output & state parity, live pot sweeps.
    {
        constexpr double fs = 48000.0;
        circuits::DualVolumePickupNetwork ref;
        circuits::DualVolumePickupNetwork bal;
        circuits::DualVolumePickupNetwork::Configuration cfg {};
        cfg.neckVolume = 0.85;
        cfg.bridgeVolume = 0.65;
        cfg.toneRotation = 0.75;

        CHECK(bal.SetContractiveBalanced(true));
        CHECK(ref.Prepare(fs, cfg));
        CHECK(bal.Prepare(fs, cfg));
        CHECK(bal.IsContractiveBalanced());
        CHECK(bal.ContractiveReport().converged);
        CHECK(bal.ContractiveReport().balancedSpectralNorm < 1.0);
        CHECK(packPhiNorm(bal.Solver(), 6) < 1.0);

        double maxDualErr = 0.0;
        int sample = 0;
        for (int seg = 0; seg < 6; ++seg)
        {
            if (seg > 0)
            {
                cfg.neckVolume = 0.2 + 0.15 * seg;
                cfg.bridgeVolume = 1.0 - 0.12 * seg;
                cfg.toneRotation = 0.1 + 0.15 * seg;
                CHECK(ref.Configure(cfg));
                CHECK(bal.Configure(cfg));
                CHECK(bal.IsContractiveBalanced());
                CHECK(packPhiNorm(bal.Solver(), 6) < 1.0);
            }
            for (int i = 0; i < 256; ++i, ++sample)
            {
                const double e0 = (sample == 0) ? 1.0
                    : 0.5 * std::sin(2.0 * 3.14159265358979323846 * 330.0 * sample / fs);
                const double e1 = 0.35 * std::sin(2.0 * 3.14159265358979323846 * 1760.0 * sample / fs);
                const double yRef = ref.Process(e0, e1);
                const double yBal = bal.Process(e0, e1);
                maxDualErr = std::max(maxDualErr, std::fabs(yRef - yBal));
            }
        }
        CHECK(maxDualErr < 1.0e-11);
        for (std::size_t s = 0; s < 6; ++s)
            CHECK(std::fabs(ref.Solver().State(s) - bal.State(s)) < 1.0e-11);

        // Runtime toggle false -> true stays matched.
        CHECK(bal.SetContractiveBalanced(false));
        CHECK(!bal.IsContractiveBalanced());
        for (int i = 0; i < 128; ++i, ++sample)
        {
            const double e0 = 0.4 * std::sin(2.0 * 3.14159265358979323846 * 440.0 * sample / fs);
            CHECK(std::fabs(ref.Process(e0, -0.5 * e0) - bal.Process(e0, -0.5 * e0)) < 1.0e-11);
        }
        CHECK(bal.BalanceContractive());
        CHECK(bal.IsContractiveBalanced());
        for (int i = 0; i < 128; ++i, ++sample)
        {
            const double e0 = 0.4 * std::sin(2.0 * 3.14159265358979323846 * 440.0 * sample / fs);
            CHECK(std::fabs(ref.Process(e0, -0.5 * e0) - bal.Process(e0, -0.5 * e0)) < 1.0e-11);
        }
    }

    // 4. SwitchBusPickupNetwork: disconnected coil tracking, selector switching, all-connected norm < 1.0.
    {
        constexpr double fs = 48000.0;
        circuits::SwitchBusPickupNetwork<3, 2> ref;
        circuits::SwitchBusPickupNetwork<3, 2> bal;
        circuits::SwitchBusPickupNetwork<3, 2>::Configuration cfg {};
        cfg.coilConnected = { true, false, false };
        cfg.toneConnected = { true, false };
        cfg.volumeRotation = 0.9;
        cfg.toneRotation = { 0.8, 0.5 };

        CHECK(bal.SetContractiveBalanced(true));
        CHECK(ref.Prepare(fs, cfg));
        CHECK(bal.Prepare(fs, cfg));
        CHECK(bal.IsContractiveBalanced());
        CHECK(bal.ContractiveReport().converged);
        CHECK(bal.ContractiveReport().balancedSpectralNorm < 1.0);

        // Drive disconnected coil 1 while coil 0 is active.
        double maxSwErr = 0.0;
        for (int i = 0; i < 200; ++i)
        {
            const double s = std::sin(2.0 * 3.14159265358979323846 * 440.0 * i / fs);
            const double emf[3] = { 0.25 * s, s, -0.4 * s };
            const double yRef = ref.Process(emf);
            const double yBal = bal.Process(emf);
            maxSwErr = std::max(maxSwErr, std::fabs(yRef - yBal));
        }
        CHECK(maxSwErr < 1.0e-11);
        CHECK(std::fabs(bal.State(4)) > 0.2);
        CHECK(std::fabs(ref.State(4) - bal.State(4)) < 1.0e-11);

        // Switch mid-note across selector positions & tone pots, ending with all coils + tones active.
        const std::array<std::array<bool, 3>, 4> positions {{
            {{ true, true, false }},
            {{ false, true, true }},
            {{ false, false, false }},
            {{ true, true, true }}
        }};
        int sample = 200;
        for (std::size_t p = 0; p < positions.size(); ++p)
        {
            cfg.coilConnected = positions[p];
            cfg.toneConnected = { true, p == 3 };
            cfg.toneRotation = { 0.3 + 0.2 * static_cast<double>(p), 0.7 };
            CHECK(ref.Configure(cfg));
            CHECK(bal.Configure(cfg));
            CHECK(bal.IsContractiveBalanced());
            CHECK(bal.ContractiveReport().balancedSpectralNorm < 1.0);
            if (p == 3)
                CHECK(packPhiNorm(bal.Solver(), 9) < 1.0);

            for (int i = 0; i < 256; ++i, ++sample)
            {
                const double e0 = 0.4 * std::sin(2.0 * 3.14159265358979323846 * 329.63 * sample / fs);
                const double e1 = 0.3 * std::sin(2.0 * 3.14159265358979323846 * 659.25 * sample / fs);
                const double e2 = 0.2 * std::sin(2.0 * 3.14159265358979323846 * 1318.5 * sample / fs);
                const double emf[3] = { e0, e1, e2 };
                maxSwErr = std::max(maxSwErr, std::fabs(ref.Process(emf) - bal.Process(emf)));
            }
        }
        CHECK(maxSwErr < 1.0e-11);

        // O(1) Reset & NaN recovery on balanced SwitchBusPickupNetwork.
        bal.Reset();
        const double bad[3] = { std::numeric_limits<double>::quiet_NaN(),
                                std::numeric_limits<double>::infinity(),
                                -std::numeric_limits<double>::infinity() };
        CHECK(std::isfinite(bal.Process(bad)));
    }

    // 5. Pot-sweep micro-benchmark & full-range contractiveness check (< 25 us on host in Release).
    {
        constexpr double fs = 48000.0;
        constexpr int kSteps = 200;
        constexpr int kTrials = 5;

        const auto threadCpuUs = []() noexcept {
#if defined(CLOCK_THREAD_CPUTIME_ID)
            timespec ts {};
            if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) == 0)
                return 1.0e6 * static_cast<double>(ts.tv_sec) + 1.0e-3 * static_cast<double>(ts.tv_nsec);
#endif
            return std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        };

        const auto medianOf = [](auto&& fn) {
            std::array<double, kTrials> samples {};
            for (int tr = 0; tr < kTrials; ++tr)
                samples[static_cast<std::size_t>(tr)] = fn();
            std::sort(samples.begin(), samples.end());
            return samples[kTrials / 2];
        };

        // 5a. SwitchBusPickupNetwork standard 1-coil + 1-tone sweep (< 25 us total Configure()).
        circuits::SwitchBusPickupNetwork<3, 2> sw;
        circuits::SwitchBusPickupNetwork<3, 2>::Configuration swCfg {};
        swCfg.coilConnected = { true, false, false };
        swCfg.toneConnected = { true, false };
        CHECK(sw.SetContractiveBalanced(true));
        CHECK(sw.Prepare(fs, swCfg));

        const double swUs = medianOf([&]() {
            const double t0 = threadCpuUs();
            for (int i = 0; i < kSteps; ++i)
            {
                const double t = static_cast<double>(i) / static_cast<double>(kSteps - 1);
                swCfg.volumeRotation = 1.0 - t;
                swCfg.toneRotation = { t, 0.5 };
                CHECK(sw.Configure(swCfg));
                CHECK(sw.IsContractiveBalanced());
            }
            return (threadCpuUs() - t0) / kSteps;
        });
        for (int i = 0; i < 11; ++i)
        {
            const double t = static_cast<double>(i) / 10.0;
            swCfg.volumeRotation = t;
            swCfg.toneRotation = { 1.0 - t, 0.5 };
            CHECK(sw.Configure(swCfg));
            CHECK(sw.IsContractiveBalanced());
            CHECK(sw.ContractiveReport().balancedSpectralNorm < 1.0);
        }

        // 5b. SwitchBusPickupNetwork 3-coil + 2-tone sweep (balancing overhead < 25 us & full 9x9 norm < 1.0).
        circuits::SwitchBusPickupNetwork<3, 2> sw3Unbal;
        circuits::SwitchBusPickupNetwork<3, 2> sw3Bal;
        circuits::SwitchBusPickupNetwork<3, 2>::Configuration sw3Cfg {};
        sw3Cfg.coilConnected = { true, true, true };
        sw3Cfg.toneConnected = { true, true };
        CHECK(sw3Unbal.Prepare(fs, sw3Cfg));
        CHECK(sw3Bal.SetContractiveBalanced(true));
        CHECK(sw3Bal.Prepare(fs, sw3Cfg));

        const double sw3UnbalUs = medianOf([&]() {
            const double t0 = threadCpuUs();
            for (int i = 0; i < kSteps; ++i)
            {
                const double t = static_cast<double>(i) / static_cast<double>(kSteps - 1);
                sw3Cfg.volumeRotation = 1.0 - t;
                sw3Cfg.toneRotation = { t, 1.0 - 0.5 * t };
                CHECK(sw3Unbal.Configure(sw3Cfg));
            }
            return (threadCpuUs() - t0) / kSteps;
        });

        const double sw3BalUs = medianOf([&]() {
            const double t0 = threadCpuUs();
            for (int i = 0; i < kSteps; ++i)
            {
                const double t = static_cast<double>(i) / static_cast<double>(kSteps - 1);
                sw3Cfg.volumeRotation = 1.0 - t;
                sw3Cfg.toneRotation = { t, 1.0 - 0.5 * t };
                CHECK(sw3Bal.Configure(sw3Cfg));
                CHECK(sw3Bal.IsContractiveBalanced());
            }
            return (threadCpuUs() - t0) / kSteps;
        });
        const double sw3OverheadUs = sw3BalUs - sw3UnbalUs;

        for (int i = 0; i < 11; ++i)
        {
            const double t = static_cast<double>(i) / 10.0;
            sw3Cfg.volumeRotation = t;
            sw3Cfg.toneRotation = { 1.0 - t, t };
            CHECK(sw3Bal.Configure(sw3Cfg));
            CHECK(sw3Bal.IsContractiveBalanced());
            CHECK(packPhiNorm(sw3Bal.Solver(), 9) < 1.0);
        }

        // 5c. DualVolumePickupNetwork sweep (< 25 us total Configure() & full 6x6 norm < 1.0).
        circuits::DualVolumePickupNetwork dv;
        circuits::DualVolumePickupNetwork::Configuration dvCfg {};
        CHECK(dv.SetContractiveBalanced(true));
        CHECK(dv.Prepare(fs, dvCfg));

        const double dvUs = medianOf([&]() {
            const double t0 = threadCpuUs();
            for (int i = 0; i < kSteps; ++i)
            {
                const double t = static_cast<double>(i) / static_cast<double>(kSteps - 1);
                dvCfg.neckVolume = 1.0 - t;
                dvCfg.bridgeVolume = 0.1 + 0.9 * t;
                dvCfg.toneRotation = t;
                CHECK(dv.Configure(dvCfg));
                CHECK(dv.IsContractiveBalanced());
            }
            return (threadCpuUs() - t0) / kSteps;
        });
        CHECK(packPhiNorm(dv.Solver(), 6) < 1.0);
        for (int i = 0; i < 11; ++i)
        {
            const double t = static_cast<double>(i) / 10.0;
            dvCfg.neckVolume = t;
            dvCfg.bridgeVolume = 1.0 - t;
            dvCfg.toneRotation = 1.0 - t;
            CHECK(dv.Configure(dvCfg));
            CHECK(dv.IsContractiveBalanced());
            CHECK(packPhiNorm(dv.Solver(), 6) < 1.0);
        }

        // 5d. Already-contractive physical Phi (||Phi||_2 < 1.0) keeps S = I (kappa == 1.0)
        //     and remaps running state seamlessly back to physical coordinates.
        {
            circuits::DualVolumePickupNetwork eqRef;
            circuits::DualVolumePickupNetwork eqBal;
            circuits::DualVolumePickupNetwork::Configuration eqCfg {};
            eqCfg.neckCoil = { 12000.0, 0.25, 100.0e-12, 50.0e3 };
            eqCfg.bridgeCoil = { 12000.0, 0.25, 100.0e-12, 50.0e3 };
            eqCfg.load.toneFarads = 100.0e-12;
            eqCfg.load.cableFarads = 100.0e-12;
            eqCfg.load.potOhms = 25.0e3;
            eqCfg.load.ampInputOhms = 50.0e3;
            eqCfg.load.contactOhms = 500.0;
            eqCfg.load.potEndOhms = 500.0;
            CHECK(eqBal.SetContractiveBalanced(true));
            CHECK(eqRef.Prepare(fs, eqCfg));
            CHECK(eqBal.Prepare(fs, eqCfg));
            CHECK(eqBal.IsContractiveBalanced());
            CHECK(eqBal.ContractiveReport().converged);
            CHECK(std::fabs(eqBal.ContractiveReport().conditionNumber - 1.0) < 1.0e-12);
            CHECK(eqBal.ContractiveReport().balancedSpectralNorm < 1.0);
            for (int n = 0; n < 64; ++n)
            {
                const double e = std::sin(2.0 * 3.14159265358979323846 * 440.0 * n / fs);
                CHECK(std::fabs(eqRef.Process(e, -0.5 * e) - eqBal.Process(e, -0.5 * e)) < 1.0e-12);
            }
        }

        // 5e. SymmetricJacobiEigen returns false when maxSweeps exhausts without converging.
        {
            std::array<double, 16> denseSym {
                4.0, 1.5, -1.2, 0.8,
                1.5, 3.0,  1.1, -0.9,
               -1.2, 1.1,  2.5,  1.3,
                0.8, -0.9, 1.3,  1.5
            };
            std::array<double, 4> evals {};
            std::array<double, 16> evecs {};
            std::array<double, 16> copy1 = denseSym;
            CHECK(!math::detail::SymmetricJacobiEigen<4>(copy1.data(), 4, evals.data(), evecs.data(), 1));
            std::array<double, 16> copy24 = denseSym;
            CHECK(math::detail::SymmetricJacobiEigen<4>(copy24.data(), 4, evals.data(), evecs.data(), 24));
        }

        std::printf("PickupNetwork::Configure() pot-move median: SwitchBus(1-coil)=%.2f us, "
                    "SwitchBus(3-coil)=%.2f us (bal overhead=%.2f us), DualVolume=%.2f us\n",
                    swUs, sw3BalUs, sw3OverheadUs, dvUs);
#if defined(NDEBUG) && !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_UNDEFINED__)
        bool isSanitized = false;
#if defined(__has_feature)
        if (__has_feature(address_sanitizer) || __has_feature(undefined_behavior_sanitizer))
            isSanitized = true;
#endif
        if (!isSanitized)
        {
            CHECK(swUs < 25.0);
            CHECK(sw3OverheadUs < 25.0);
            CHECK(dvUs < 25.0);
        }
#endif
    }

    // 6. Disconnected tone capacitor does not trap SwitchBusPickupNetwork out of IsIdle().
    {
        circuits::SwitchBusPickupNetwork<3, 2> net;
        circuits::SwitchBusPickupNetwork<3, 2>::Configuration cfg {};
        for (int k = 0; k < 3; ++k)
            cfg.coils[k] = { 5950.0, 2.47, 100.0e-12, 1.0e6 };
        cfg.load = { 250.0e3, 0.1e-6, 470.0e-12, 1.0e6, 1.0, 1.0 };
        cfg.coilConnected = { false, true, true };
        cfg.toneConnected = { true, true };
        cfg.volumeRotation = 1.0;
        cfg.toneRotation = { 0.8, 0.4 };
        CHECK(net.SetContractiveBalanced(true));
        CHECK(net.Prepare(48000.0, cfg));

        const double emf[3] { 0.5, 0.5, 0.5 };
        for (int n = 0; n < 256; ++n)
            (void)net.Process(emf);
        CHECK(std::fabs(net.State(7)) > 1.0e-4);

        // Switch to Bridge only (both tones disconnected), then drain with zero input.
        cfg.coilConnected = { false, false, true };
        cfg.toneConnected = { false, false };
        CHECK(net.Configure(cfg));
        const double zero[3] {};
        for (int n = 0; n < 16384; ++n)
            (void)net.Process(zero);
        CHECK(net.Solver().IsIdle());

        // Reconnecting Tone 2 while idle must wake solver_ and discharge the held tone cap.
        cfg.coilConnected = { false, true, true };
        cfg.toneConnected = { true, true };
        CHECK(net.Configure(cfg));
        CHECK(!net.Solver().IsIdle());
        double maxDischarge = 0.0;
        for (int n = 0; n < 128; ++n)
            maxDischarge = std::max(maxDischarge, std::fabs(net.Process(zero)));
        CHECK(maxDischarge > 1.0e-5);
    }

    std::printf("Circuits: ContractiveBalance StateSpaceCircuit & PickupNetwork parity verified\n");
}

void HysteresisQuadParityAndSafetyChecks()
{
    using namespace protocodus::dsp;
    static_assert(alignof(circuits::HysteresisQuad) <= 8, "HysteresisQuad alignment <= 8");
    const circuits::HysteresisCoreSpec core { 1.0, 0.46, 0.85, 0.72 };
    circuits::HysteresisPair p0, p1;
    circuits::HysteresisQuad quad;
    p0.solver = p1.solver = circuits::HysteresisSolver::Nr4;
    p0.driveScale = p1.driveScale = quad.driveScale = 2.4;
    p0.alpha = p1.alpha = quad.alpha = 0.015;
    p0.Configure(core, -0.06, -0.02);
    p1.Configure(core, 0.02, 0.06);
    quad.Configure(core, -0.06f, -0.02f, 0.02f, 0.06f);
    p0.Reset();
    p1.Reset();
    quad.Reset();

    CHECK(quad.Process(math::Float4::Splat(0.0f))[0] == 0.0f);

    // Compare small-signal, 0 VU, +12 VU, and heavy 20 kHz multi-second audio vs HysteresisPair.
    double sigSq = 0.0, diffSq = 0.0;
    for (int n = 0; n < 48000; ++n)
    {
        const double amp = (n < 12000) ? 0.01 : ((n < 24000) ? 0.15 : ((n < 36000) ? 0.75 : 3.2));
        const double ds = 1.6 + 0.08 * static_cast<double>(n / 12000);
        p0.driveScale = p1.driveScale = quad.driveScale = ds;
        const double x0 = amp * std::sin(2.0 * 3.14159265358979323846 * 440.0 * n / 48000.0);
        const double x1 = amp * std::cos(2.0 * 3.14159265358979323846 * 1230.0 * n / 48000.0);
        const double x2 = amp * std::sin(2.0 * 3.14159265358979323846 * 3100.0 * n / 48000.0);
        const double x3 = amp * std::cos(2.0 * 3.14159265358979323846 * 14000.0 * n / 48000.0);

        const math::Double2 r0 = p0.Process(math::Double2::Of(x0, x1));
        const math::Double2 r1 = p1.Process(math::Double2::Of(x2, x3));
        const math::Float4 qy = quad.Process(math::Float4::Of(
            static_cast<float>(x0), static_cast<float>(x1),
            static_cast<float>(x2), static_cast<float>(x3)));

        const double ref[4] = { r0[0] * p0.outScale[0], r0[1] * p0.outScale[1],
                                r1[0] * p1.outScale[0], r1[1] * p1.outScale[1] };
        for (int l = 0; l < 4; ++l)
        {
            const double got = static_cast<double>(qy[l] * quad.outScale[l]);
            CHECK(std::isfinite(got));
            sigSq += ref[l] * ref[l];
            diffSq += (got - ref[l]) * (got - ref[l]);
        }
    }
    const double relDb = 10.0 * std::log10((diffSq + 1.0e-30) / (sigSq + 1.0e-30));
    std::printf("Circuits: HysteresisQuad vs HysteresisPair residual = %.2f dB\n", relDb);
    CHECK(relDb <= -95.0);

    // Odd symmetry & O(1) Reset equivalence
    circuits::HysteresisQuad qPos, qNeg;
    qPos.Configure(core, 0.0f, 0.0f, 0.0f, 0.0f);
    qNeg.Configure(core, 0.0f, 0.0f, 0.0f, 0.0f);
    qPos.Reset();
    qNeg.Reset();
    for (int n = 0; n < 512; ++n)
    {
        const float v = static_cast<float>(0.8 * std::sin(0.07 * n));
        const math::Float4 yp = qPos.Process(math::Float4::Splat(v));
        const math::Float4 yn = qNeg.Process(math::Float4::Splat(-v));
        CHECK(std::fabs(yp[0] + yn[0]) < 1.0e-4);
    }
    qPos.Reset();
    CHECK(qPos.Process(math::Float4::Splat(0.0f))[0] == 0.0f);

    // NaN / Inf resilience & recovery
    const float nanVal = std::numeric_limits<float>::quiet_NaN();
    const float infVal = std::numeric_limits<float>::infinity();
    const math::Float4 badIn = math::Float4::Of(nanVal, infVal, -infVal, 0.4f);
    const math::Float4 badOut = qPos.Process(badIn);
    for (int l = 0; l < 4; ++l)
        CHECK(std::isfinite(badOut[l]));
    for (int n = 0; n < 32; ++n)
    {
        const math::Float4 rec = qPos.Process(math::Float4::Splat(0.25f));
        for (int l = 0; l < 4; ++l)
            CHECK(std::isfinite(rec[l]));
    }
}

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
    PiezoSaddleTransmission();
    PiezoLoadedFrequencyResponse();
    PiezoOverloadAndRecovery();
    PiezoPreampHotInputAndNonFiniteSafety();
    MatrixExpPade13Identities();
    StateSpaceRcStepAndRampExact();
    StateSpaceRlcDampedOscillation();
    StateSpaceStiffSwitchPoleAndSubspace();
    GatedPiezoPreampQuietGateAndParity();
    DirtyGuardSkipsRedundantDiscretise();
    PartialReadyKeepsLazyDiagnosticOutputExact();
    TransformerCoreAndHysteresisChecks();
    PickupNetworkResponseAndBackgroundTracking();
    PiezoChargeAmpExactResponseAndOverload();
    DacQuantizerChecks();
    CompanderG711Checks();
    PassACircuitsHardeningRegressions();
    RosenbrockAndExponentialSolverChecks();
    ContractiveBalanceStateSpaceAndPickupTests();
    HysteresisQuadParityAndSafetyChecks();
    return protocodus::dsp::testing::Finish("ProtocodusDSP.Circuits");
}
