// ProtocodusDSP.Speakers: the conversions against Celestion's published
// table, and the stamped speaker against Small's impedance, his closed-box
// resonance and the cone's own equation of motion, all in closed form; the
// cones' sound against Celestion's charts, and its paths against the baffled
// piston's closed forms.

#include "Check.h"

#include "ProtocodusDSP/Circuits/LinearCircuit.h"
#include "ProtocodusDSP/Speakers/Loudspeaker.h"
#include "ProtocodusDSP/Speakers/NonlinearSpeaker.h"
#include "ProtocodusDSP/Speakers/Radiation.h"

#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <limits>
#include <memory>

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
    const int motional = speakers::AddLoudspeaker(circuit, 1, 0, 2, 3, load).motional;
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


// ---- Radiation -----------------------------------------------------------

// Celestion's charts (each speaker's 8-ohm frequency response on
// celestion.com), read at these points: dB SPL at 2.83 V, 1 m, on axis.
struct ChartPoint
{
    double hertz, decibels;
};

constexpr ChartPoint kATypeChart[] = {{50, 88.4},    {100, 95.3},   {200, 97.7},   {400, 96.9},
                                      {700, 99.9},   {1000, 97.3},  {1500, 101.6}, {2000, 102.8},
                                      {2500, 102.7}, {3000, 103.4}, {3500, 101.6}, {4000, 99.9},
                                      {5000, 87.6},  {6000, 81.1},  {8000, 80.4},  {10000, 75.4}};
constexpr ChartPoint kVintage30Chart[] = {{50, 87.8},    {100, 94.5},   {200, 98.1},   {400, 98.1},
                                          {700, 100.7},  {1000, 100.9}, {1500, 101.3}, {2000, 103.6},
                                          {2500, 103.9}, {3000, 104.3}, {3500, 104.2}, {4000, 102.4},
                                          {5000, 96.6},  {6000, 86.1},  {8000, 78.5},  {10000, 80.1}};
constexpr ChartPoint kG12T75Chart[] = {{50, 87.6},    {100, 94.9},   {200, 97.7},   {400, 96.9},
                                       {700, 99.3},   {1000, 99.1},  {1500, 99.3},  {2000, 103.0},
                                       {2500, 105.7}, {3000, 104.5}, {3500, 99.8},  {4000, 96.5},
                                       {5000, 95.6},  {6000, 81.8},  {8000, 80.6},  {10000, 72.5}};

constexpr double kChartRate = 48000.0;

// The pressure phasor a path gives, the cone in free air driven at 2.83 V by
// a sine of f, at 48 kHz. Half a second settles the cone's resonance; the
// next half second holds a whole number of periods of any even f, so the
// demodulation is exact.
Complex ConePressure(const DriverParameters& driver, const speakers::ConeParameters& parameters, double f,
                     double distance, double sine)
{
    circuits::LinearCircuit<3, 3, 1, 2> circuit;
    circuit.AddVoltageInput(1);
    const auto load = speakers::Load(driver, Cabinet {});
    const int motional = speakers::AddLoudspeaker(circuit, 1, 0, 2, 3, load).motional;
    circuit.Prepare(kChartRate);
    auto cone = std::make_unique<speakers::Cone>();
    cone->Prepare(parameters, driver, kChartRate);
    speakers::ConePath path;
    path.Aim(*cone, distance, sine, 1.0);
    const int settle = 24000, measured = 24000;
    Complex sum;
    double u[1] = {0.0}, y[1] = {0.0};
    for (int n = 0; n < settle + measured; ++n)
    {
        const double phase = 2.0 * kPi * f * n / kChartRate;
        u[0] = 2.83 * std::sin(phase);
        circuit.Process(u, y);
        cone->Process(y[motional] * load.velocityPerVolt);
        const double p = path.Process(*cone);
        if (n >= settle)
            sum += p * std::polar(1.0, -phase);
    }
    // sin(phase) demodulates to amplitude / (2 j): the phasor of the sine.
    return sum * Complex(0.0, 2.0 / measured);
}

// Each cone 1 m along its axis against its chart, to the figures its
// constants promise: below 6 kHz, and from there up, where the cones are
// 20 dB down and the fit weighed them half.
void ConesMeetTheirCharts()
{
    struct Case
    {
        const char* name;
        const DriverParameters& driver;
        const speakers::ConeParameters& cone;
        const ChartPoint* chart;
        double below, above;
    };
    const Case cases[] = {
        {"A-Type", speakers::kCelestionAType, speakers::kATypeCone, kATypeChart, 2.3, 4.8},
        {"Vintage 30", speakers::kCelestionVintage30, speakers::kVintage30Cone, kVintage30Chart, 1.6, 6.5},
        {"G12T-75", speakers::kCelestionG12T75, speakers::kG12T75Cone, kG12T75Chart, 2.4, 5.2},
    };
    for (const Case& c : cases)
    {
        double worstBelow = 0.0, worstAbove = 0.0;
        for (int i = 0; i < 16; ++i)
        {
            const ChartPoint& point = c.chart[i];
            const double spl = 20.0 * std::log10(std::abs(ConePressure(c.driver, c.cone, point.hertz, 1.0, 0.0)) / 20e-6);
            double& worst = point.hertz < 6000.0 ? worstBelow : worstAbove;
            worst = std::fmax(worst, std::fabs(spl - point.decibels));
        }
        std::printf("%s against its chart: within %.2f dB below 6 kHz, %.2f above\n", c.name, worstBelow, worstAbove);
        CHECK(worstBelow <= c.below);
        CHECK(worstAbove <= c.above);
    }
}

// Far along the axis a path falls as the piston's level and arrives R / c
// later: its phasor against the 1 m path's, at 100 Hz, where the inner cone
// carries a hundredth of the sound and both parts' levels agree to 0.3%.
void PathsTakeTheirTimeAndLevel()
{
    const double f = 100.0;
    const Complex reference = ConePressure(speakers::kCelestionVintage30, speakers::kVintage30Cone, f, 1.0, 0.0);
    double worstLevel = 0.0, worstPhase = 0.0;
    for (double distance : {2.0, 4.0, 8.0})
    {
        const Complex got = ConePressure(speakers::kCelestionVintage30, speakers::kVintage30Cone, f, distance, 0.0);
        const double a = 0.13, want = (std::sqrt(distance * distance + a * a) - distance) / (std::sqrt(1.0 + a * a) - 1.0);
        const Complex ratio = got / reference;
        const double lag = 2.0 * kPi * f * (distance - 1.0) / speakers::kSoundSpeed;
        worstLevel = std::fmax(worstLevel, std::fabs(std::abs(ratio) / want - 1.0));
        worstPhase = std::fmax(worstPhase, std::fabs(std::arg(ratio * std::polar(1.0, lag))));
    }
    std::printf("Paths at 2, 4 and 8 m: level within %.2g, time within %.2g rad of the piston at 100 Hz\n", worstLevel,
                worstPhase);
    CHECK(worstLevel < 1e-3);
    CHECK(worstPhase < 1e-3);
}

// The level law is the baffled piston's exact on-axis pressure,
// |2 sin(k (sqrt(z^2 + a^2) - z) / 2)|, in its low-frequency limit: at 20 Hz,
// from touching the cone to 4 m, for the whole cone and the inner one.
void PistonLevelMatchesTheClosedForm()
{
    const double k = 2.0 * kPi * 20.0 / speakers::kSoundSpeed;
    double worst = 0.0;
    for (double a : {0.13, 0.04})
    {
        auto exact = [&](double z) { return std::fabs(2.0 * std::sin(k * (std::sqrt(z * z + a * a) - z) / 2.0)); };
        for (double z = 0.0; z <= 4.0; z += 0.005)
            worst = std::fmax(worst, std::fabs(speakers::PistonLevel(z, a) / (exact(z) / exact(1.0)) - 1.0));
    }
    std::printf("Piston level: within %.2g of the exact piston at 20 Hz\n", worst);
    CHECK(worst < 1e-3);
}

// J1 by its power series, which holds to 1e-12 up to the arguments used here.
double BesselJ1(double v)
{
    double term = v / 2.0, sum = term;
    for (int m = 1; m < 60; ++m)
    {
        term *= -(v * v / 4.0) / (m * (m + 1.0));
        sum += term;
    }
    return sum;
}

// The angle's low-pass against the envelope of the piston's 2 J1(v) / v: the
// pattern itself over the main lobe, and beyond it the larger of the pattern
// and its sidelobes' envelope sqrt(8 / pi) v^-1.5 (from J1's large-argument
// form), which runs through the nulls. The low-pass is the analog prototype
// of the section, for two radii and three angles.
void PistonAngleFollowsTheEnvelope()
{
    double worst = 0.0;
    for (double a : {0.13, 0.04})
        for (double sine : {0.25, 0.5, 1.0})
        {
            const filters::Section s = speakers::PistonAngle(a, sine);
            for (double v = 0.01; v <= 12.0; v += 0.01)
            {
                const double pattern = std::fabs(2.0 * BesselJ1(v) / v);
                const double envelope = v < 2.0 ? pattern : std::fmax(pattern, std::sqrt(8.0 / kPi) * std::pow(v, -1.5));
                const double x = v * speakers::kSoundSpeed / (2.0 * kPi * a * sine) / s.hertz;
                const double lowPass = 1.0 / std::sqrt((1.0 - x * x) * (1.0 - x * x) + (x / s.q) * (x / s.q));
                worst = std::fmax(worst, std::fabs(20.0 * std::log10(lowPass / envelope)));
            }
        }
    std::printf("Piston angle: within %.2f dB of 2 J1(v) / v's envelope up to v = 12\n", worst);
    CHECK(worst <= 1.6);
}

// The power each part radiates against a baffled piston's,
// 1 / sqrt(Q), Q = (ka)^2 / (1 - J1(2ka) / (ka)), from ka = 0.05 to 6, at
// 96 kHz. A cone whose breakup is at a thousandth of a hertz sends
// everything through its inner part, so its radius alone is measured: the
// power against the path 1 m along the axis, both reading the same cone.
void PowerFollowsThePiston()
{
    const double rate = 96000.0;
    double worst = 0.0;
    for (double radius : {0.13, 0.04})
    {
        speakers::ConeParameters parameters {};
        parameters.sections = 0;
        parameters.innerRadius = radius;
        parameters.breakupHz = 1e-3;
        auto cone = std::make_unique<speakers::Cone>();
        cone->Prepare(parameters, speakers::kCelestionVintage30, rate);
        for (double ka = 0.05; ka <= 6.0; ka *= 1.25)
        {
            const double f = ka * speakers::kSoundSpeed / (2.0 * kPi * radius);
            cone->Clear();
            speakers::ConePath path;
            speakers::ConePower power;
            path.Aim(*cone, 1.0, 0.0, 1.0);
            power.Aim(*cone, path.DelaySamples());
            const int settle = static_cast<int>(rate / 2), measured = static_cast<int>(rate);
            Complex onAxis, all;
            for (int n = 0; n < settle + measured; ++n)
            {
                const double phase = 2.0 * kPi * f * n / rate;
                cone->Process(std::sin(phase));
                const double p = path.Process(*cone), w = power.Process(*cone);
                if (n >= settle)
                {
                    onAxis += p * std::polar(1.0, -phase);
                    all += w * std::polar(1.0, -phase);
                }
            }
            const double q = ka * ka / (1.0 - 2.0 * BesselJ1(2.0 * ka) / (2.0 * ka));
            worst = std::fmax(worst, std::fabs(20.0 * std::log10(std::abs(all / onAxis) * std::sqrt(q))));
        }
    }
    std::printf("Cone power: within %.2f dB of the baffled piston's from ka = 0.05 to 6\n", worst);
    CHECK(worst <= 1.3);
}

// A microphone 1 cm and 30 cm off the cone, moved from the cap to the edge
// (13 cm across): how much more of the inner cone's level it loses than of
// the whole cone's, as Radiation.h's header says.
void CloseMicrophoneLosesTheInnerConeFirst()
{
    auto loss = [](double distance, double radius) {
        const double edge = std::sqrt(distance * distance + 0.13 * 0.13);
        return 20.0 * std::log10(speakers::PistonLevel(distance, radius) / speakers::PistonLevel(edge, radius));
    };
    const double close = loss(0.01, 0.04) - loss(0.01, 0.13), far = loss(0.3, 0.04) - loss(0.3, 0.13);
    std::printf("Cap to edge: the inner cone loses %.2f dB more at 1 cm, %.3f at 30 cm\n", close, far);
    CHECK(std::fabs(close - 7.3) < 0.05);
    CHECK(std::fabs(far - 0.05) < 0.005);
}

void VentedBoxModelsSmallImpedanceAndHorizonClear()
{
    const DriverParameters& driver = speakers::kBass15Driver;
    const Cabinet ported {1, 1, 0.16, 42.0, 5.5};
    auto measureZ = [&](double f) {
        circuits::LinearCircuit<4, 5, 1, 2> circuit;
        const int source = circuit.AddVoltageInput(1);
        const auto load = speakers::Load(driver, ported);
        CHECK(load.ported);
        speakers::AddLoudspeaker(circuit, 1, 0, 2, 3, load, 4);
        const int current = circuit.AddSourceCurrentOutput(source);
        circuit.Prepare(kRate);
        Complex volts = 0.0, amps = 0.0;
        double u[1], y[2];
        const int start = static_cast<int>(kRate), length = static_cast<int>(kRate);
        for (int n = 0; n < start + length; ++n)
        {
            const double phase = 2.0 * kPi * f * n / kRate;
            u[0] = std::sin(phase);
            circuit.Process(u, y);
            if (n >= start)
            {
                const double w = 0.5 - 0.5 * std::cos(2.0 * kPi * (n - start) / length);
                volts += w * u[0] * std::polar(1.0, -phase);
                amps += w * y[current] * std::polar(1.0, -phase);
            }
        }
        return std::abs(volts / amps);
    };
    const double zLowPeak = measureZ(24.0);
    const double zDip = measureZ(42.0);
    const double zHighPeak = measureZ(72.0);
    std::printf("Vented Bass115 impedance: 24Hz=%.1f, 42Hz(fb)=%.1f, 72Hz=%.1f ohms\n", zLowPeak, zDip, zHighPeak);
    CHECK(zDip < zLowPeak && zDip < zHighPeak && zDip < 12.0);

    // O(1) Cone::Clear() horizon check: impulse followed by Clear() must yield exact 0.
    auto cone = std::make_unique<speakers::Cone>();
    cone->Prepare(speakers::kBass115Cone, driver, kRate);
    for (int i = 0; i < 64; ++i)
        cone->Process(i == 0 ? 1.0 : 0.25);
    cone->Clear();
    cone->Process(0.0);
    CHECK(cone->Low(8.0) == 0.0 && cone->High(8.0) == 0.0);
}

void NonlinearSpeakerPhysicsChecks()
{
    CHECK(alignof(speakers::KlippelDriverPair) <= 8);
    CHECK(alignof(speakers::ConeDopplerCascade) <= 8);
    CHECK(alignof(speakers::HornThroatShock) <= 8);
    CHECK(alignof(speakers::NonlinearSpeakerPair) <= 8);

    // 1. Small-signal linear transfer function: unity above resonance, 12 dB/oct rolloff below.
    {
        speakers::KlippelDriverConfig cfg {};
        cfg.resonanceHz = 100.0;
        cfg.qe = 1.2;
        cfg.qm = 6.0;
        cfg.coilHz = 20000.0; // push coil rolloff far above test frequencies
        cfg.pairSpread = 0.0;
        speakers::KlippelDriverPair drv;
        drv.Prepare(96000.0, cfg);

        auto measureGain = [&](double f) {
            drv.Reset();
            const int n = 19200;
            double re = 0.0, im = 0.0;
            const double amp = 1.0e-4;
            for (int i = 0; i < n; ++i)
            {
                const double ph = 2.0 * kPi * f * i / 96000.0;
                const auto y = drv.ProcessSample(math::Double2::Splat(amp * std::sin(ph)));
                if (i >= n / 2)
                {
                    re += y[0] * std::cos(ph);
                    im += y[0] * std::sin(ph);
                }
            }
            return std::hypot(re, im) / (n / 4.0) / amp;
        };
        const double gLow = measureGain(25.0);   // 2 octaves below -> ~1/16 = 0.0625
        const double gHigh = measureGain(500.0); // > 2 octaves above -> ~1.0
        CHECK(std::fabs(gHigh - 1.0) < 0.06);
        CHECK(std::fabs(gLow - 0.066) < 0.015);
    }

    // 2. Large-signal Klippel harmonics (2nd from forceOffset, 3rd from Bl/K) & energy passivity.
    {
        auto measureHarmonics = [](double offset, double relCoeff, double coilMod) {
            speakers::KlippelDriverConfig cfg {};
            cfg.resonanceHz = 100.0;
            cfg.qe = 1.1;
            cfg.qm = 6.0;
            cfg.forceOffset = offset;
            cfg.reluctanceCoeff = relCoeff;
            cfg.coilExcursionMod = coilMod;
            cfg.pairSpread = 0.0;
            speakers::KlippelDriverPair drv;
            drv.Prepare(96000.0, cfg);
            const int n = 19200;
            double h1Re = 0, h1Im = 0, h2Re = 0, h2Im = 0, h3Re = 0, h3Im = 0;
            for (int i = 0; i < n; ++i)
            {
                const double ph = 2.0 * kPi * 100.0 * i / 96000.0;
                const auto y = drv.ProcessSample(math::Double2::Splat(10.0 * std::sin(ph)));
                if (i >= n / 2)
                {
                    h1Re += y[0] * std::cos(ph);
                    h1Im += y[0] * std::sin(ph);
                    h2Re += y[0] * std::cos(2.0 * ph);
                    h2Im += y[0] * std::sin(2.0 * ph);
                    h3Re += y[0] * std::cos(3.0 * ph);
                    h3Im += y[0] * std::sin(3.0 * ph);
                }
            }
            const double h1 = std::hypot(h1Re, h1Im);
            return std::array<double, 2> { std::hypot(h2Re, h2Im) / h1, std::hypot(h3Re, h3Im) / h1 };
        };
        const auto asym = measureHarmonics(0.2, 0.015, 0.28);
        const auto sym = measureHarmonics(0.0, 0.0, 0.0);
        CHECK(asym[0] > 0.02);    // Asymmetric rest offset creates 2nd harmonic
        CHECK(asym[1] > 0.02);    // Bl(x) & K(x) create 3rd harmonic
        CHECK(sym[0] < 1.0e-4);   // Symmetric driver cancels even harmonics
        CHECK(sym[1] > 0.02);     // Symmetric driver retains 3rd harmonic

        // Extreme rail drive remains finite and strictly passive (decays to 0 after release).
        speakers::KlippelDriverPair drv;
        drv.Prepare(48000.0);
        for (int i = 0; i < 2000; ++i)
        {
            const auto y = drv.ProcessSample(math::Double2::Splat(100.0 * std::sin(2.0 * kPi * 95.0 * i / 48000.0)));
            CHECK(std::isfinite(y[0]) && std::isfinite(y[1]));
        }
        double tail = 0.0;
        for (int i = 0; i < 24000; ++i)
            tail = std::fabs(drv.ProcessSample(math::Double2::Splat(0.0))[0]);
        CHECK(tail < 1.0e-6);

        // Lossless midpoint-potential energy conservation (coilDirectShare = 1, qe = qm = 1e14).
        speakers::KlippelDriverConfig lossless {};
        lossless.resonanceHz = 90.0;
        lossless.qe = 1.0e14;
        lossless.qm = 1.0e14;
        lossless.coilDirectShare = 1.0;
        lossless.forceReach = 1.0e9;
        lossless.stiffReach = 1.3;
        lossless.forceOffset = 0.0;
        lossless.coilExcursionMod = 0.0;
        lossless.reluctanceCoeff = 0.0;
        speakers::KlippelDriverPair losslessDrv;
        losslessDrv.Prepare(96000.0, lossless);
        // Kick once (need 2 steps so midpoint u_ returns to 0), then let ring freely with zero input.
        (void)losslessDrv.ProcessSample(math::Double2::Splat(200.0));
        (void)losslessDrv.ProcessSample(math::Double2::Splat(0.0));
        const double invR2 = 1.0 / (lossless.stiffReach * lossless.stiffReach);
        auto mechanicalEnergy = [&]() {
            const double x = losslessDrv.Displacement()[0];
            const double v = losslessDrv.Velocity()[0];
            const double x2 = x * x;
            // Potential U(x) = w0^2 * (0.5 * x^2 + 0.25 * x^4 / R^2) matching
            // restoring force w0^2 * x * (1 + x^2 / R^2).
            const double omega = 2.0 * kPi * lossless.resonanceHz;
            return 0.5 * v * v + omega * omega * (0.5 * x2 + 0.25 * x2 * x2 * invR2);
        };
        const double e0 = mechanicalEnergy();
        CHECK(e0 > 1.0e-6);
        for (int i = 0; i < 2000; ++i)
            (void)losslessDrv.ProcessSample(math::Double2::Splat(0.0));
        const double e1 = mechanicalEnergy();
        CHECK(std::fabs(e1 - e0) < 1.0e-9 * e0);
    }

    // 3. ConeDopplerCascade: unit allpass magnitude, physical delay invariance, & NaN recovery.
    {
        double measuredDelayUs[3] {};
        const double rates[3] = { 48000.0, 96000.0, 192000.0 };
        for (int r = 0; r < 3; ++r)
        {
            const double fs = rates[r];
            speakers::ConeDopplerCascade dop;
            dop.Prepare(fs, 0.0025, 1.6);
            CHECK(dop.Stages() == static_cast<int>(fs / 48000.0 + 0.5));
            const int n = static_cast<int>(0.02 * fs);
            double re = 0.0, im = 0.0;
            for (int i = 0; i < n; ++i)
            {
                const double ph = 2.0 * kPi * 3000.0 * i / fs;
                const auto y = dop.ProcessSample(math::Double2::Splat(std::sin(ph)), math::Double2::Splat(0.8));
                if (i >= n / 2)
                {
                    re += y[0] * std::cos(ph);
                    im += y[0] * std::sin(ph);
                }
            }
            const double mag = std::hypot(re, im) / (n / 4.0);
            CHECK(std::fabs(mag - 1.0) < 1.0e-3);

            // Physical group delay shift between coneDisplacement = -0.8 and +0.8:
            // Delta_t = 2 * 0.8 * (0.0025 / 343) / 1.6 = 7.2886 us across rates.
            auto measurePhaseDelayUs = [&](double disp) {
                dop.Reset();
                const double fTest = 1000.0;
                const int m = static_cast<int>(0.02 * fs);
                double pRe = 0.0, pIm = 0.0;
                for (int i = 0; i < m; ++i)
                {
                    const double ph = 2.0 * kPi * fTest * i / fs;
                    const auto y = dop.ProcessSample(math::Double2::Splat(std::cos(ph)), math::Double2::Splat(disp));
                    if (i >= m / 2)
                    {
                        pRe += y[0] * std::cos(ph);
                        pIm -= y[0] * std::sin(ph);
                    }
                }
                const double phaseRad = std::atan2(pIm, pRe);
                return (-phaseRad / (2.0 * kPi * fTest)) * 1.0e6;
            };
            measuredDelayUs[r] = measurePhaseDelayUs(-0.8) - measurePhaseDelayUs(0.8);
            const double expectedShiftUs = (2.0 * 0.8 * 0.0025 / 343.0 / 1.6) * 1.0e6;
            CHECK(std::fabs(measuredDelayUs[r] - expectedShiftUs) < 0.15);
        }
        CHECK(std::fabs(measuredDelayUs[0] - measuredDelayUs[2]) < 0.1);

        // NaN/Inf on either input or coneDisplacement must not poison filter state.
        speakers::ConeDopplerCascade dopNan;
        dopNan.Prepare(48000.0, 0.0025, 1.6);
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        const double pinf = std::numeric_limits<double>::infinity();
        const auto bad1 = dopNan.ProcessSample(math::Double2::Of(qnan, pinf), math::Double2::Of(0.5, qnan));
        CHECK(std::isfinite(bad1[0]) && std::isfinite(bad1[1]));
        const auto after1 = dopNan.ProcessSample(math::Double2::Splat(0.25), math::Double2::Splat(0.0));
        const auto after2 = dopNan.ProcessSample(math::Double2::Splat(0.25), math::Double2::Splat(0.0));
        CHECK(std::isfinite(after1[0]) && std::isfinite(after1[1]));
        CHECK(std::isfinite(after2[0]) && std::isfinite(after2[1]));
    }

    // 4. HornThroatShock: zero DC, Beranek 2nd harmonic scaling across 48/96/192 kHz, shock cap.
    {
        double h2Ratios[3] {};
        const double rates[3] = { 48000.0, 96000.0, 192000.0 };
        const double f = 1500.0;
        const double fc = 450.0;
        const double amp = 2.0;
        // Analytical Beranek 2nd harmonic ratio: 0.5 * kLean * amp * (f / fc).
        const double expectedH2 = 0.5 * speakers::HornThroatShock::kDefaultLean * amp * (f / fc);
        for (int r = 0; r < 3; ++r)
        {
            speakers::HornThroatShock horn;
            horn.Prepare(rates[r], fc);
            const int periods = 30;
            const int n = static_cast<int>(std::llround(periods * rates[r] / f));
            double dc = 0.0, h1Re = 0.0, h1Im = 0.0, h2Re = 0.0, h2Im = 0.0;
            for (int i = 0; i < n; ++i)
            {
                const double ph = 2.0 * kPi * f * i / rates[r];
                const auto y = horn.ProcessSample(math::Double2::Splat(amp * std::sin(ph)));
                if (i >= n / 3)
                {
                    dc += y[0];
                    h1Re += y[0] * std::cos(ph);
                    h1Im += y[0] * std::sin(ph);
                    h2Re += y[0] * std::cos(2.0 * ph);
                    h2Im += y[0] * std::sin(2.0 * ph);
                }
            }
            CHECK(std::fabs(dc / (2.0 * n / 3.0)) < 1.0e-3); // Zero-DC chain rule
            h2Ratios[r] = std::hypot(h2Re, h2Im) / std::hypot(h1Re, h1Im);
            CHECK(std::fabs(h2Ratios[r] - expectedH2) < 0.12 * expectedH2);
        }
        // Rate-invariant across 48 / 96 / 192 kHz.
        CHECK(std::fabs(h2Ratios[0] - h2Ratios[2]) < 0.05 * h2Ratios[2]);
    }

    // 5. NonlinearSpeakerPair: NaN sanitization and O(1) Reset.
    {
        speakers::NonlinearSpeakerPair spk;
        speakers::NonlinearSpeakerPair::Config cfg {};
        cfg.hornFlareHz = 450.0;
        spk.Prepare(48000.0, cfg);
        const auto bad = spk.ProcessSample(math::Double2::Of(
            std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()));
        CHECK(std::isfinite(bad[0]) && std::isfinite(bad[1]));
        spk.Reset();
        const auto z = spk.ProcessSample(math::Double2::Splat(0.0));
        CHECK(z[0] == 0.0 && z[1] == 0.0);

        // Disabled HornThroatShock passthrough still sanitizes NaN/Inf.
        speakers::HornThroatShock disabledHorn;
        disabledHorn.Prepare(48000.0, 0.0);
        CHECK(!disabledHorn.Enabled());
        const auto dBad = disabledHorn.ProcessSample(math::Double2::Of(
            std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()));
        CHECK(dBad[0] == 0.0 && dBad[1] == 0.0);
    }

    // 6. HornThroatShock::SetFlareCutoff: state preservation, pre-Prepare safety, NaN/extreme cutoffs, & Prepare parity.
    {
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        const double pinf = std::numeric_limits<double>::infinity();
        const double ninf = -pinf;

        // Pre-Prepare SetFlareCutoff safety & bit-exact parity with Prepare().
        speakers::HornThroatShock preHorn;
        CHECK(!preHorn.Enabled());
        CHECK(preHorn.ProcessSample(math::Double2::Splat(0.5))[0] == 0.5);
        preHorn.SetFlareCutoff(96000.0, 450.0);
        CHECK(preHorn.Enabled());

        speakers::HornThroatShock prepHorn;
        prepHorn.Prepare(96000.0, 450.0);
        CHECK(preHorn.LeanFactor() == prepHorn.LeanFactor());
        for (int i = 0; i < 64; ++i)
        {
            const auto in = math::Double2::Of(0.8 * std::sin(2.0 * kPi * 1200.0 * i / 96000.0),
                                              0.6 * std::cos(2.0 * kPi * 900.0 * i / 96000.0));
            const auto a = preHorn.ProcessSample(in);
            const auto b = prepHorn.ProcessSample(in);
            CHECK(a[0] == b[0] && a[1] == b[1]);
        }

        // State preservation across SetFlareCutoff during live Size automation:
        // Feed a non-zero sample so prev_ == {0.75, -0.4}, then change flare cutoff without Reset.
        speakers::HornThroatShock autoHorn;
        autoHorn.Prepare(48000.0, 400.0);
        (void)autoHorn.ProcessSample(math::Double2::Of(0.75, -0.4));
        autoHorn.SetFlareCutoff(48000.0, 800.0);
        // Parity of LeanFactor with Prepare(48000.0, 800.0).
        speakers::HornThroatShock refHorn;
        refHorn.Prepare(48000.0, 800.0);
        CHECK(autoHorn.LeanFactor() == refHorn.LeanFactor());
        // If prev_ was preserved, repeating {0.75, -0.4} yields zero slope (output == input exactly).
        const auto flatOut = autoHorn.ProcessSample(math::Double2::Of(0.75, -0.4));
        CHECK(std::fabs(flatOut[0] - 0.75) < 1.0e-15);
        CHECK(std::fabs(flatOut[1] - (-0.4)) < 1.0e-15);

        // Next changing sample must match the closed-form Beranek update using preserved prev_ = {0.75, -0.4}.
        const math::Double2 nextIn = math::Double2::Of(1.25, -0.9);
        const auto stepOut = autoHorn.ProcessSample(nextIn);
        const double lf = refHorn.LeanFactor();
        const double invShock = 1.0 / speakers::HornThroatShock::kDefaultShock;
        for (int ch = 0; ch < 2; ++ch)
        {
            const double prevVal = (ch == 0) ? 0.75 : -0.4;
            const double rawSlope = (nextIn[ch] - prevVal) * lf;
            const double slope = rawSlope / (1.0 + std::fabs(rawSlope) * invShock);
            const double expected = nextIn[ch] + 0.5 * (nextIn[ch] + prevVal) * slope;
            CHECK(std::fabs(stepOut[ch] - expected) < 1.0e-14);
        }

        // Custom lean & shock configured in Prepare() are retained by SetFlareCutoff().
        speakers::HornThroatShock customHorn;
        customHorn.Prepare(48000.0, 450.0, 0.015, 0.25);
        customHorn.SetFlareCutoff(192000.0, 620.0);
        speakers::HornThroatShock customRef;
        customRef.Prepare(192000.0, 620.0, 0.015, 0.25);
        CHECK(customHorn.LeanFactor() == customRef.LeanFactor());

        // NaN / +-Inf / extreme cutoffs & sample rates stay finite and recover cleanly.
        const double badCutoffs[] = { qnan, pinf, ninf, -500.0, 0.0, 1.0, 1.0e300, 1.0e308 };
        const double testRates[] = { qnan, pinf, ninf, -48000.0, 0.0, 8000.0, 192000.0, 1.0e9 };
        for (double badFc : badCutoffs)
        {
            for (double sr : testRates)
            {
                autoHorn.SetFlareCutoff(sr, badFc);
                CHECK(std::isfinite(autoHorn.LeanFactor()));
                const auto y = autoHorn.ProcessSample(math::Double2::Of(qnan, 0.3));
                CHECK(std::isfinite(y[0]) && std::isfinite(y[1]));
            }
        }
        // Recover to valid automation state and process clean audio.
        autoHorn.SetFlareCutoff(48000.0, 450.0);
        CHECK(autoHorn.Enabled());
        for (int i = 0; i < 64; ++i)
        {
            const auto y = autoHorn.ProcessSample(math::Double2::Splat(0.5 * std::sin(2.0 * kPi * 1000.0 * i / 48000.0)));
            CHECK(std::isfinite(y[0]) && std::isfinite(y[1]));
        }
    }
}

void AdversarialRadiationSafety()
{
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double pinf = std::numeric_limits<double>::infinity();

    // 1. Out-of-bounds ConeParameters::sections must be clamped to [0, 7] without stack overflow.
    {
        speakers::ConeParameters badHigh = speakers::kATypeCone;
        badHigh.sections = 10;
        auto cone = std::make_unique<speakers::Cone>();
        cone->Prepare(badHigh, speakers::kCelestionAType, 48000.0);
        for (int n = 0; n < 32; ++n)
        {
            cone->Process(0.01 * std::sin(2.0 * kPi * 440.0 * n / 48000.0));
            CHECK(std::isfinite(cone->Low(4.0)) && std::isfinite(cone->High(4.0)));
        }

        speakers::ConeParameters badNeg = speakers::kATypeCone;
        badNeg.sections = -3;
        cone->Prepare(badNeg, speakers::kCelestionAType, 48000.0);
        cone->Process(0.01);
        CHECK(std::isfinite(cone->Low(4.0)) && std::isfinite(cone->High(4.0)));
    }

    // 2. MakeTap(NaN / Inf / huge) must never trigger float-cast-overflow.
    for (double d : {qnan, pinf, -pinf, 1.0e20, -1.0e20})
    {
        const auto tap = speakers::Cone::MakeTap(d);
        CHECK(tap.whole >= 1 && tap.whole <= speakers::Cone::kHistory - 3);
        CHECK(std::isfinite(tap.w0) && std::isfinite(tap.w1) && std::isfinite(tap.w2) && std::isfinite(tap.w3));
    }

    // 3. Cone::Process NaN / +-Inf / 1e20 injection must not latch.
    {
        auto cone = std::make_unique<speakers::Cone>();
        cone->Prepare(speakers::kVintage30Cone, speakers::kCelestionVintage30, 48000.0);
        for (double bad : {qnan, pinf, -pinf, 1.0e20, -1.0e20})
        {
            cone->Process(bad);
            CHECK(std::isfinite(cone->Low(2.5)) && std::isfinite(cone->High(2.5)));
        }
        double peak = 0.0;
        for (int n = 0; n < 2048; ++n)
        {
            cone->Process(0.05 * std::sin(2.0 * kPi * 500.0 * n / 48000.0));
            const double lo = cone->Low(2.5), hi = cone->High(2.5);
            CHECK(std::isfinite(lo) && std::isfinite(hi));
            if (n >= 1024)
                peak = std::fmax(peak, std::fabs(lo + hi));
        }
        CHECK(peak > 1.0e-3 && peak < 1.0e5);
    }
    std::printf("Adversarial Radiation safety checks passed\n");
}

} // namespace

int main()
{
    ConversionsMatchThePublishedTable();
    ImpedanceMatchesSmall();
    ClosedBoxRaisesTheResonance();
    VelocityFollowsTheForce();
    ConesMeetTheirCharts();
    PathsTakeTheirTimeAndLevel();
    PistonLevelMatchesTheClosedForm();
    PistonAngleFollowsTheEnvelope();
    CloseMicrophoneLosesTheInnerConeFirst();
    PowerFollowsThePiston();
    VentedBoxModelsSmallImpedanceAndHorizonClear();
    NonlinearSpeakerPhysicsChecks();
    AdversarialRadiationSafety();
    return protocodus::dsp::testing::Finish("ProtocodusDSP.Speakers");
}
