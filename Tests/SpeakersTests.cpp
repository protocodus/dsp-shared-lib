// ProtocodusDSP.Speakers: the conversions against Celestion's published
// table, and the stamped speaker against Small's impedance, his closed-box
// resonance and the cone's own equation of motion, all in closed form.

#include "Check.h"

#include "ProtocodusDSP/Circuits/LinearCircuit.h"
#include "ProtocodusDSP/Speakers/Loudspeaker.h"

#include <cmath>
#include <complex>
#include <cstdio>

using namespace protocodus::dsp;
using speakers::Cabinet;
using speakers::DriverParameters;

namespace {

constexpr double kRate = 96000.0;
constexpr double kPi = 3.14159265358979323846;
using Complex = std::complex<double>;

// Celestion 2020 catalogue, p. 34, F12-X200: Qes 0.831, Qts 0.777,
// Cms 0.103 mm/N, Rms 1.834 kg/s, all printed to three or four figures.
void ConversionsMatchThePublishedTable()
{
    const DriverParameters& p = speakers::kCelestionF12X200;
    std::printf("F12-X200 from Fs, Mms, Qms, Bl, Re: Qes %.4f, Qts %.4f, Cms %.4f mm/N, Rms %.4f kg/s\n", p.Qes(),
                p.Qts(), p.Cms() * 1e3, p.Rms());
    CHECK(std::fabs(p.Qes() / 0.831 - 1.0) < 2e-3);
    CHECK(std::fabs(p.Qts() / 0.777 - 1.0) < 2e-3);
    CHECK(std::fabs(p.Cms() / 0.103e-3 - 1.0) < 6e-3);
    CHECK(std::fabs(p.Rms() / 1.834 - 1.0) < 2e-3);
}

// The phasors of the drive voltage, the current it delivers and the voltage
// across the resonator, at a whole number of samples per period, after the
// start has died away.
struct Phasors
{
    Complex volts, amps, motional;
    double velocityPerVolt;
    double prewarped; // the analog frequency the trapezoidal rule maps f to
};

Phasors Measure(const DriverParameters& driver, const Cabinet& cabinet, double f)
{
    circuits::LinearCircuit<3, 3, 1, 2> circuit;
    const int source = circuit.AddVoltageInput(1);
    const auto load = speakers::Load(driver, cabinet);
    const int motional = speakers::AddLoudspeaker(circuit, 1, 0, 2, 3, load);
    const int current = circuit.AddSourceCurrentOutput(source);
    circuit.Prepare(kRate);
    const int period = static_cast<int>(kRate / f + 0.5);
    const double exact = kRate / period;
    Phasors out {};
    out.velocityPerVolt = load.velocityPerVolt;
    out.prewarped = kRate / kPi * std::tan(kPi * exact / kRate);
    double u[1] = {0.0}, y[2] = {0.0, 0.0};
    // Half a second settles the slowest part, the cone's resonance, whatever
    // the frequency measured.
    const int measured = 10, periods = measured + static_cast<int>(0.5 * kRate) / period;
    for (int n = 0; n < periods * period; ++n)
    {
        const double phase = 2.0 * kPi * n / period;
        u[0] = std::sin(phase);
        circuit.Process(u, y);
        if (n >= (periods - measured) * period)
        {
            const Complex turn = std::polar(1.0, -phase);
            out.volts += u[0] * turn;
            out.amps += y[current] * turn;
            out.motional += y[motional] * turn;
        }
    }
    return out;
}

// Small's impedance: Re + j w Le + 1 / (1/Res + j w Cmes + 1/(j w Lces)).
Complex Impedance(const DriverParameters& driver, const Cabinet& cabinet, double f)
{
    const auto e = speakers::Load(driver, cabinet);
    const Complex jw(0.0, 2.0 * kPi * f);
    return e.re + jw * e.le + 1.0 / (1.0 / e.res + jw * e.cmes + 1.0 / (jw * e.lces));
}

constexpr Cabinet kClosedFourByTwelve {2, 2, 0.028};
constexpr Cabinet kOpenOneByTwelve {1, 1, 0.0};

void ImpedanceMatchesSmall()
{
    double worst = 0.0;
    for (const DriverParameters* driver : {&speakers::kCelestionVintage30, &speakers::kCelestionG12T75})
        for (const Cabinet& cabinet : {kClosedFourByTwelve, kOpenOneByTwelve})
            for (double f : {20.0, 75.0, 110.0, 400.0, 2000.0, 9000.0})
            {
                const Phasors m = Measure(*driver, cabinet, f);
                const Complex got = m.volts / m.amps;
                const Complex want = Impedance(*driver, cabinet, m.prewarped);
                worst = std::fmax(worst, std::abs(got - want) / std::abs(want));
            }
    const Phasors peak = Measure(speakers::kCelestionVintage30, kOpenOneByTwelve, 75.0);
    std::printf("Speaker impedance: worst %.3g of Small's closed form; Vintage 30 in free air %.1f ohms at 75 Hz\n",
                worst, std::abs(peak.volts / peak.amps));
    CHECK(worst < 1e-9);
}

// Small's closed box: the air's compliance raises the resonance to
// fs sqrt(1 + Vas/Vb). In a box of Vas the resonator at fs sqrt(2) is a
// pure resistance, so the impedance there is Re + Res + j w Le.
void ClosedBoxRaisesTheResonance()
{
    const DriverParameters& driver = speakers::kCelestionVintage30;
    const double vas = speakers::kAirDensity * speakers::kSoundSpeed * speakers::kSoundSpeed * driver.sd * driver.sd *
                       driver.Cms();
    const Cabinet box {1, 1, vas};
    const double fc = driver.fs * std::sqrt(2.0);
    // Measure at the digital frequency whose prewarped image is fc.
    const double digital = kRate / kPi * std::atan(kPi * fc / kRate);
    circuits::LinearCircuit<3, 3, 1, 2> circuit;
    const int source = circuit.AddVoltageInput(1);
    const auto load = speakers::Load(driver, box);
    speakers::AddLoudspeaker(circuit, 1, 0, 2, 3, load);
    const int current = circuit.AddSourceCurrentOutput(source);
    circuit.Prepare(kRate);
    // The period is not a whole number of samples, so the phasors are taken
    // under a Hann window, whose leakage from the other side of the spectrum
    // is negligible over a second.
    Complex volts = 0.0, amps = 0.0;
    double u[1], y[2];
    const int start = static_cast<int>(kRate), length = static_cast<int>(kRate);
    for (int n = 0; n < start + length; ++n)
    {
        const double phase = 2.0 * kPi * digital * n / kRate;
        u[0] = std::sin(phase);
        circuit.Process(u, y);
        if (n >= start)
        {
            const double w = 0.5 - 0.5 * std::cos(2.0 * kPi * (n - start) / length);
            volts += w * u[0] * std::polar(1.0, -phase);
            amps += w * y[current] * std::polar(1.0, -phase);
        }
    }
    const Complex z = volts / amps;
    const Complex want(load.re + load.res, 2.0 * kPi * fc * load.le);
    std::printf("Vintage 30 in a box of its Vas (%.1f l), at fs sqrt 2: %.4f%+.4fj ohms (closed form %.4f%+.4fj)\n",
                vas * 1e3, z.real(), z.imag(), want.real(), want.imag());
    CHECK(std::abs(z - want) < 1e-9 * std::abs(want));
}

// The cone's equation of motion: Bl i = (j w Mms + Rms + 1/(j w Cmt)) u, with
// i each driver's share of the current and Cmt the suspension and the box's
// air in series. The velocity read from the resonator must agree.
void VelocityFollowsTheForce()
{
    double worst = 0.0;
    for (const Cabinet& cabinet : {kClosedFourByTwelve, kOpenOneByTwelve})
        for (double f : {40.0, 75.0, 150.0, 1000.0, 6000.0})
        {
            const DriverParameters& d = speakers::kCelestionVintage30;
            const Phasors m = Measure(d, cabinet, f);
            double cmt = d.Cms();
            if (cabinet.volumePerDriver > 0.0)
            {
                const double cmb = cabinet.volumePerDriver /
                                   (speakers::kAirDensity * speakers::kSoundSpeed * speakers::kSoundSpeed * d.sd * d.sd);
                cmt = cmt * cmb / (cmt + cmb);
            }
            const Complex jw(0.0, 2.0 * kPi * m.prewarped);
            const Complex want = d.bl * (m.amps / static_cast<double>(cabinet.parallel)) /
                                 (jw * d.mms + d.Rms() + 1.0 / (jw * cmt));
            const Complex got = m.motional * m.velocityPerVolt;
            worst = std::fmax(worst, std::abs(got - want) / std::abs(want));
        }
    std::printf("Cone velocity: worst %.3g of the equation of motion\n", worst);
    CHECK(worst < 1e-9);
}

} // namespace

int main()
{
    ConversionsMatchThePublishedTable();
    ImpedanceMatchesSmall();
    ClosedBoxRaisesTheResonance();
    VelocityFollowsTheForce();
    return protocodus::dsp::testing::Finish("ProtocodusDSP.Speakers");
}
