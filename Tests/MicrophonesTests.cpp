// ProtocodusDSP.Microphones: each microphone against its maker's published
// curve, polar plot and distortion, and the near field's lift against a
// point source's closed form.

#include "Check.h"

#include "ProtocodusDSP/Math/Random.h"
#include "ProtocodusDSP/Microphones/Microphone.h"
#include "ProtocodusDSP/Microphones/ProximityMotion.h"

#include <cmath>
#include <complex>
#include <cstdio>
#include <limits>

using namespace protocodus::dsp;
using microphones::Microphone;
using microphones::MicrophoneParameters;

namespace {

constexpr double kRate = 48000.0;
constexpr double kPi = 3.14159265358979323846;

// A settled sine of `amplitude` pascals through the microphone: the
// fundamental's and the second harmonic's amplitudes.
struct Heard
{
    double fundamental, second;
};

Heard Hear(Microphone& mic, double hertz, double amplitude)
{
    mic.Clear();
    const int settle = 96000, length = 4800; // whole periods of every tone here
    std::complex<double> first = 0.0, second = 0.0;
    for (int n = 0; n < settle + length; ++n)
    {
        const double phase = 2.0 * kPi * hertz * n / kRate;
        const double y = mic.Process(amplitude * std::sin(phase));
        if (n >= settle)
        {
            first += y * std::polar(1.0, -phase);
            second += y * std::polar(1.0, -2.0 * phase);
        }
    }
    return {2.0 * std::abs(first) / length, 2.0 * std::abs(second) / length};
}

double Decibels(double gain) { return 20.0 * std::log10(gain); }

struct Point
{
    double hertz, decibels;
};

// The low cut under hearing, a one-pole high-pass at 10 Hz (Microphone.h):
// its gain at `hertz`, from its transfer function.
double LowCutDecibels(double hertz)
{
    const double pole = std::exp(-2.0 * kPi * 10.0 / kRate);
    const std::complex<double> z1 = std::polar(1.0, -2.0 * kPi * hertz / kRate);
    return Decibels(std::abs(pole * (1.0 - z1) / (1.0 - pole * z1)));
}

// The on-axis curve, far from the source and quiet, at the points its
// maker publishes (as Microphone.h quotes them), within the fit it claims.
// The fit is of the curve alone, so the low cut's own loss, 0.17 dB at 50
// Hz, is taken out first.
template <int N>
void MeetsItsCurve(const char* name, const MicrophoneParameters& p, const Point (&points)[N], double within)
{
    Microphone mic;
    mic.Prepare(p, kRate);
    double worst = 0.0;
    for (const Point& point : points)
    {
        const double got = Decibels(Hear(mic, point.hertz, 1.0e-3).fundamental / 1.0e-3) - LowCutDecibels(point.hertz);
        worst = std::fmax(worst, std::fabs(got - point.decibels));
    }
    std::printf("%s: worst %.2f dB off its maker's curve (fitted within %.1f)\n", name, worst, within);
    CHECK(worst <= within);
}

// The second harmonic at the SPL its data sheet states, at 1 kHz, and the
// same when the input is scaled.
void MeetsItsDistortion(const char* name, const MicrophoneParameters& p)
{
    Microphone mic;
    mic.Prepare(p, kRate);
    const double amplitude = 20e-6 * std::pow(10.0, p.atDecibels / 20.0) * std::sqrt(2.0);
    const Heard plain = Hear(mic, 1000.0, amplitude);
    mic.SetInputScale(8.0);
    const Heard scaled = Hear(mic, 1000.0, 8.0 * amplitude);
    const double got = plain.second / plain.fundamental, again = scaled.second / scaled.fundamental;
    std::printf("%s: %.3f %% second harmonic at %.0f dB SPL (sheet %.1f %%), %.3f %% with the input scaled\n", name,
                100.0 * got, p.atDecibels, 100.0 * p.distortion, 100.0 * again);
    // At 1 kHz each curve is within 0.2 dB of flat, which moves the
    // harmonic by as much again.
    CHECK(std::fabs(got / p.distortion - 1.0) < 0.06);
    CHECK(std::fabs(again / got - 1.0) < 1.0e-9);
}

// A cardioid 5 and 30 cm from a point source, against the same microphone
// without the near field: a point source gives 1 + g c / (j w r), and with
// the lift leaking through a pole at w_l = 20 Hz, 1 + g c / ((j w + w_l) r)
// (which still adds 0.2 dB to the point source's at 5 cm and 200 Hz). An
// omni has no lift. A figure of eight turned 60 degrees gives the cosine of
// all of it, cos(60) (1 + c / ((j w + w_l) r)), against itself on axis and
// far.
void NearFieldLiftsTheGradient()
{
    const double c = 343.2;
    double worst = 0.0, omni = 0.0, turned = 0.0;
    for (double distance : {0.05, 0.3})
        for (double hertz : {200.0, 500.0, 2000.0})
        {
            Microphone far, near, pressure, ribbon, eight;
            far.Prepare(microphones::kSchoepsMk4, kRate);
            near.Prepare(microphones::kSchoepsMk4, kRate);
            near.SetNearField(distance, c);
            pressure.Prepare(microphones::kDpa4006A, kRate);
            const double gotDb = Decibels(Hear(near, hertz, 1.0e-3).fundamental / Hear(far, hertz, 1.0e-3).fundamental);
            const double g = microphones::kSchoepsMk4.gradient;
            const std::complex<double> leaking(2.0 * kPi * 20.0, 2.0 * kPi * hertz);
            const double wantDb = Decibels(std::abs(1.0 + g * c / (leaking * distance)));
            worst = std::fmax(worst, std::fabs(gotDb - wantDb));
            const double before = Hear(pressure, hertz, 1.0e-3).fundamental;
            pressure.SetNearField(distance, c);
            omni = std::fmax(omni, std::fabs(Decibels(Hear(pressure, hertz, 1.0e-3).fundamental / before)));
            ribbon.Prepare(microphones::kRoyerR121, kRate);
            eight.Prepare(microphones::kRoyerR121, kRate);
            eight.SetNearField(distance, c);
            eight.SetAngle(0.5);
            const double eightDb = Decibels(Hear(eight, hertz, 1.0e-3).fundamental / Hear(ribbon, hertz, 1.0e-3).fundamental);
            turned = std::fmax(turned, std::fabs(eightDb - Decibels(0.5 * std::abs(1.0 + c / (leaking * distance)))));
        }
    std::printf("Near field: a cardioid's lift worst %.3f dB off the leaking point source's closed form, an omni's %.3g dB, "
                "a figure of eight turned 60 degrees %.3f dB off\n",
                worst, omni, turned);
    CHECK(worst < 0.05);
    CHECK(omni == 0.0);
    CHECK(turned < 0.05);
}

struct Reading
{
    double degrees, hertz, decibels;
};

// The level off axis against on axis, far from the source and quiet, at
// the readings of its maker's polar plot (as Microphone.h quotes them),
// within the fit it claims.
template <int N>
void MeetsItsPolarPlot(const char* name, const MicrophoneParameters& p, const Reading (&readings)[N], double within)
{
    Microphone on, off;
    on.Prepare(p, kRate);
    off.Prepare(p, kRate);
    double worst = 0.0;
    for (const Reading& r : readings)
    {
        off.SetAngle(std::cos(r.degrees * kPi / 180.0));
        const double got = Decibels(Hear(off, r.hertz, 1.0e-3).fundamental / Hear(on, r.hertz, 1.0e-3).fundamental);
        worst = std::fmax(worst, std::fabs(got - r.decibels));
    }
    std::printf("%s: worst %.2f dB off its polar plot (fitted within %.1f)\n", name, worst, within);
    CHECK(worst <= within);
}

// On its axis a microphone's shelf passes the input unchanged, to the bit,
// so a caller that never turns it hears what it heard before the shelf.
void OnAxisTheShelfPassesUnchanged()
{
    bool same = true;
    for (const MicrophoneParameters* p : {&microphones::kDpa4006A, &microphones::kSchoepsMk4, &microphones::kSchoepsMk2S,
                                         &microphones::kNeumannM150, &microphones::kShureSm57, &microphones::kNeumannU87Ai})
    {
        MicrophoneParameters bare = *p;
        bare.offAxis = {};
        Microphone with, without;
        with.Prepare(*p, kRate);
        without.Prepare(bare, kRate);
        unsigned noise = 1;
        for (int n = 0; n < 48000; ++n)
        {
            noise = noise * 1664525u + 1013904223u;
            const double x = static_cast<double>(noise >> 8) / 8388608.0 - 1.0;
            same = same && with.Process(x) == without.Process(x);
        }
    }
    std::printf("On axis the off-axis shelf %s\n", same ? "passes the input bit for bit" : "changes the output");
    CHECK(same);
}


// A diffuse field's share: the pattern's mean square over the sphere, by the
// midpoint rule in the cosine (the sphere's area is even in it).
void DiffuseIsThePatternsMeanSquare()
{
    double worst = 0.0;
    for (double g : {0.0, 0.25, 0.4, 0.5, 1.0})
    {
        const int steps = 100000;
        double sum = 0.0;
        for (int n = 0; n < steps; ++n)
        {
            const double c = -1.0 + (n + 0.5) * 2.0 / steps, p = 1.0 - g + g * c;
            sum += p * p;
        }
        worst = std::fmax(worst, std::fabs(Microphone::Diffuse(g) - std::sqrt(sum / steps)));
    }
    std::printf("Diffuse field: within %.2g of the pattern's mean square over the sphere\n", worst);
    CHECK(worst < 1e-9);
}

// Arrivals from elsewhere, weighed by the caller, against a microphone of
// their own for each: a ribbon (the strongest lift, and no loss off its axis
// beyond its pattern, nor any distortion, so the two are the same sum) with
// its source 5 cm away on the axis and a second one 40 cm away at 120
// degrees.
void ArrivalsAddAsTheirOwnMicrophones()
{
    const MicrophoneParameters& p = microphones::kRoyerR121;
    CHECK(p.offAxis.decibels == 0.0 && p.distortion == 0.0);
    const double c = 343.2, near = 0.05, far = 0.4, cosine = std::cos(120.0 * kPi / 180.0);
    Microphone together, first, second;
    together.Prepare(p, kRate);
    first.Prepare(p, kRate);
    second.Prepare(p, kRate);
    together.SetNearField(near, c);
    first.SetNearField(near, c);
    second.SetNearField(far, c);
    second.SetAngle(cosine);
    protocodus::dsp::math::Random noise(7);
    double worst = 0.0, peak = 0.0;
    for (int n = 0; n < 48000; ++n)
    {
        const double a = noise.Bipolar(), b = noise.Bipolar();
        const double got =
            together.Process(a, Microphone::Pattern(p.gradient, cosine) * b, cosine * c / far * b);
        const double want = first.Process(a) + second.Process(b);
        worst = std::fmax(worst, std::fabs(got - want));
        peak = std::fmax(peak, std::fabs(want));
    }
    std::printf("Arrivals beside the source: within %.2g of their own microphones (peak %.3g)\n", worst, peak);
    // The same linear map summed in another order: rounding alone, carried
    // through the curve's sections.
    CHECK(worst < 1e-10 * peak);
}

void FlushTinyClearsSubThresholdTail()
{
    Microphone quietMic;
    quietMic.Prepare(microphones::kSchoepsMk4, kRate);
    quietMic.SetNearField(0.15, 343.2);
    quietMic.SetAngle(0.5);
    quietMic.Process(1e-22, 1e-22, 1e-22);
    quietMic.Process(0.0, 0.0, 0.0);
    quietMic.FlushTiny(1e-18);
    CHECK(quietMic.Process(0.0) == 0.0);

    Microphone activeMic;
    activeMic.Prepare(microphones::kSchoepsMk4, kRate);
    activeMic.SetNearField(0.15, 343.2);
    activeMic.SetAngle(0.5);
    activeMic.Process(1e-3, 1e-3, 1e-3);
    activeMic.FlushTiny(1e-18);
    CHECK(activeMic.Process(0.0) != 0.0);
}

// Zadvitskiy (DAGA 2024) relative proximity shelf: exact bit-for-bit unity at
// reference pose, exact bilinear transfer function across frequencies & rates,
// +6 dB low-frequency boost on halving distance, and rear-null / NaN safety.
void ProximityMotionRelativeTransfer()
{
    static_assert(alignof(microphones::ProximityMotion) <= 8);

    for (double sr : {44100.0, 48000.0, 96000.0, 192000.0})
    {
        microphones::ProximityMotion prox;
        prox.Prepare(sr);

        // Zero delta at reference pose: exact unity bypass.
        prox.Configure(0.5, 1.0, 0.5, 1.0);
        CHECK(prox.IsBypass());
        for (int n = 0; n < 64; ++n)
        {
            const double x = 0.25 * std::sin(0.17 * n);
            CHECK(prox.Process(x) == x);
        }

        // Halving distance (0.6 m -> 0.3 m on axis): exact bilinear H(z) = (b0 + b1 z^-1) / (1 + a1 z^-1).
        prox.Configure(0.3, 1.0, 0.6, 1.0);
        CHECK(!prox.IsBypass());
        CHECK(std::fabs(prox.A1()) < 1.0);

        const double wCur = 343.0 / (2.0 * 0.3);
        const double wRef = 343.0 / (2.0 * 0.6);
        for (double f : {30.0, 100.0, 500.0, 5000.0})
        {
            prox.Reset();
            const int settle = static_cast<int>(sr * 0.25);
            const int len = static_cast<int>(sr * 0.1);
            std::complex<double> acc = 0.0;
            for (int n = 0; n < settle + len; ++n)
            {
                const double ph = 2.0 * kPi * f * n / sr;
                const double y = prox.Process(std::sin(ph));
                if (n >= settle)
                    acc += y * std::polar(1.0, -ph);
            }
            const double gotMag = 2.0 * std::abs(acc) / len;
            // Exact bilinear-warped analog frequency: w_a = 2*fs*tan(pi*f/fs).
            const double wa = 2.0 * sr * std::tan(kPi * f / sr);
            const double wantMag = std::abs(std::complex<double>(wCur, wa) / std::complex<double>(wRef, wa));
            CHECK(std::fabs(gotMag - wantMag) < 1e-3);
        }

        // DC gain of (s + wCur)/(s + wRef) is exactly wCur/wRef = 2.0 (+6.02 dB).
        const double dcGain = (prox.B0() + prox.B1()) / (1.0 + prox.A1());
        CHECK(std::fabs(dcGain - 2.0) < 1e-12);

        // Moving farther (0.3 m -> 0.6 m) gives reciprocal -6.02 dB LF cut (DC gain = 0.5).
        prox.Configure(0.6, 1.0, 0.3, 1.0);
        CHECK(!prox.IsBypass());
        CHECK(std::fabs((prox.B0() + prox.B1()) / (1.0 + prox.A1()) - 0.5) < 1e-12);

        // Figure-8 rear lobe (cosTheta = -1, gradient = 1.0) retains full bidirectional proximity.
        prox.Configure(0.3, -1.0, 0.6, -1.0, 1.0);
        CHECK(!prox.IsBypass());
        CHECK(std::fabs((prox.B0() + prox.B1()) / (1.0 + prox.A1()) - 2.0) < 1e-12);

        // Rear null (cosTheta = -1) & omni (gradient = 0) safely bypass.
        prox.Configure(0.2, -1.0, 0.5, 1.0, 0.5);
        CHECK(prox.IsBypass());
        prox.Configure(0.2, 1.0, 0.5, 1.0, 0.0);
        CHECK(prox.IsBypass());
        CHECK(std::isfinite(prox.Process(std::numeric_limits<double>::quiet_NaN())));
    }
    std::printf("ProximityMotion: exact Zadvitskiy relative shelf verified across 44.1..192 kHz\n");
}

} // namespace

int main()
{
    // DPA 4006A: flat to 10 kHz, about 1 dB up from there to 20 kHz.
    const Point dpa[] = {{100.0, 0.0}, {1000.0, 0.0}, {5000.0, 0.0}, {15000.0, 1.0}, {20000.0, 1.0}};
    MeetsItsCurve("DPA 4006A", microphones::kDpa4006A, dpa, 0.3);
    // MK 4: -3.2 dB at 50 Hz, -1.3 at 100, flat from 200 Hz, +0.5 at 7.5 kHz.
    const Point mk4[] = {{50.0, -3.2}, {100.0, -1.3}, {200.0, 0.0}, {1000.0, 0.0}, {7500.0, 0.5}};
    MeetsItsCurve("Schoeps MK 4", microphones::kSchoepsMk4, mk4, 0.3);
    // MK 2S: flat to 3.7 kHz, +1 dB at 5, +3 at 10, +3.9 at 15 to 18 kHz.
    const Point mk2s[] = {{1000.0, 0.0}, {3700.0, 0.0}, {5000.0, 1.0}, {10000.0, 3.0}, {15000.0, 3.9}, {18000.0, 3.9}};
    MeetsItsCurve("Schoeps MK 2S", microphones::kSchoepsMk2S, mk2s, 0.6);
    // M 150: flat to 1 kHz, +3.7 at 3.2 kHz, +2.5 at 5, +4.4 at 9, 0 at 16, -4 at 20.
    const Point m150[] = {{1000.0, 0.0}, {3200.0, 3.7}, {5000.0, 2.5}, {9000.0, 4.4}, {16000.0, 0.0}, {20000.0, -4.0}};
    MeetsItsCurve("Neumann M 150", microphones::kNeumannM150, m150, 0.7);
    // ELA M 251E: -3 dB at 30 Hz, peaks of 2.5 and 3 dB at 5 and 12 kHz.
    const Point ela[] = {{30.0, -3.0}, {1000.0, 0.0}, {5000.0, 2.5}, {12000.0, 3.0}};
    MeetsItsCurve("Telefunken ELA M 251E", microphones::kTelefunkenElaM251E, ela, 1.0);
    // SM57: -9.9 at 50 Hz, -4.7 at 100, -0.5 at 200, -1.5 at 400, +1.8 at
    // 3 kHz, +6.3 at 6, +3.3 at 7.5, +3.7 at 9, +2.0 at 12, -4.0 at 15.
    const Point sm57[] = {{50.0, -9.9}, {100.0, -4.7}, {200.0, -0.5}, {400.0, -1.5}, {1000.0, 0.0}, {3000.0, 1.8},
                          {6000.0, 6.3}, {7500.0, 3.3}, {9000.0, 3.7}, {12000.0, 2.0}, {15000.0, -4.0}};
    MeetsItsCurve("Shure SM57", microphones::kShureSm57, sm57, 0.8);
    // R-121: -1.8 at 25 Hz, +2.2 at 40, -0.5 at 100, -1.6 at 600, +2.2 at
    // 2 kHz, +2.3 at 4, +0.5 at 10, -2.0 at 16.
    const Point r121[] = {{25.0, -1.8}, {40.0, 2.2}, {100.0, -0.5}, {600.0, -1.6}, {1000.0, 0.0},
                          {2000.0, 2.2}, {4000.0, 2.3}, {10000.0, 0.5}, {16000.0, -2.0}};
    MeetsItsCurve("Royer R-121", microphones::kRoyerR121, r121, 0.6);
    // U 87 Ai: -7.9 at 20 Hz, -3.0 at 40, flat from 80 Hz to 5 kHz, +2.4 at
    // 9 kHz, -4.4 at 16, -9.3 at 19.5.
    const Point u87[] = {{20.0, -7.9}, {40.0, -3.0}, {100.0, 0.0}, {1000.0, 0.0}, {5000.0, 0.0},
                         {9000.0, 2.4}, {16000.0, -4.4}, {19500.0, -9.3}};
    MeetsItsCurve("Neumann U 87 Ai", microphones::kNeumannU87Ai, u87, 0.6);

    // SM57 at 90 degrees: -4.6 dB at 1 kHz, -4.8 at 2, -5.9 at 4, -7.2 at 8.
    const Reading sm57Polar[] = {{90.0, 1000.0, -4.6}, {90.0, 2000.0, -4.8}, {90.0, 4000.0, -5.9}, {90.0, 8000.0, -7.2}};
    MeetsItsPolarPlot("Shure SM57", microphones::kShureSm57, sm57Polar, 0.1);
    // R-121 at 45 degrees, 10 kHz: -3.2 dB.
    const Reading r121Polar[] = {{45.0, 10000.0, -3.2}};
    MeetsItsPolarPlot("Royer R-121", microphones::kRoyerR121, r121Polar, 0.2);
    // U 87 Ai at 30, 45, 60 and 90 degrees, from 1 to 16 kHz.
    const Reading u87Polar[] = {
        {30.0, 1000.0, -0.7},  {45.0, 1000.0, -1.6},  {60.0, 1000.0, -2.9},   {90.0, 1000.0, -6.5},
        {30.0, 2000.0, -0.9},  {45.0, 2000.0, -1.9},  {60.0, 2000.0, -2.9},   {90.0, 2000.0, -5.4},
        {30.0, 4000.0, -0.8},  {45.0, 4000.0, -1.8},  {60.0, 4000.0, -3.1},   {90.0, 4000.0, -5.6},
        {30.0, 8000.0, -0.6},  {45.0, 8000.0, -1.3},  {60.0, 8000.0, -1.8},   {90.0, 8000.0, -2.0},
        {30.0, 16000.0, -3.9}, {45.0, 16000.0, -9.0}, {60.0, 16000.0, -16.3}, {90.0, 16000.0, -24.0}};
    MeetsItsPolarPlot("Neumann U 87 Ai", microphones::kNeumannU87Ai, u87Polar, 0.9);
    // DPA 4006A on its free-field grid, both sides averaged.
    const Reading dpaPolar[] = {
        {30.0, 1000.0, 0.0},   {45.0, 1000.0, -0.1},  {60.0, 1000.0, 0.0},   {90.0, 1000.0, 0.0},
        {90.0, 2000.0, -1.55}, {90.0, 4000.0, -1.9},  {30.0, 8000.0, -0.6},  {45.0, 8000.0, -1.25},
        {60.0, 8000.0, -2.5},  {90.0, 8000.0, -4.05}, {30.0, 16000.0, -1.35}, {45.0, 16000.0, -3.35},
        {60.0, 16000.0, -5.5}, {90.0, 16000.0, -9.85}, {30.0, 20000.0, -2.3}, {45.0, 20000.0, -4.85},
        {60.0, 20000.0, -7.65}, {90.0, 20000.0, -13.15}};
    MeetsItsPolarPlot("DPA 4006A", microphones::kDpa4006A, dpaPolar, 1.1);
    // Schoeps MK 4: 2 kHz lies under the other curves and is not read.
    const Reading mk4Polar[] = {
        {30.0, 1000.0, -0.6}, {45.0, 1000.0, -1.5}, {60.0, 1000.0, -2.8},   {90.0, 1000.0, -6.7},
        {30.0, 4000.0, -0.8}, {45.0, 4000.0, -1.8}, {60.0, 4000.0, -3.2},   {90.0, 4000.0, -7.5},
        {30.0, 8000.0, -0.5}, {45.0, 8000.0, -1.2}, {60.0, 8000.0, -2.4},   {90.0, 8000.0, -6.3},
        {45.0, 16000.0, -3.7}, {60.0, 16000.0, -5.3}, {90.0, 16000.0, -8.8}};
    MeetsItsPolarPlot("Schoeps MK 4", microphones::kSchoepsMk4, mk4Polar, 1.4);
    // Schoeps MK 2 family, where the curves can be told apart.
    const Reading mk2sPolar[] = {
        {30.0, 1000.0, 0.0},  {45.0, 1000.0, 0.0},  {60.0, 1000.0, 0.0},   {90.0, 1000.0, -0.2},
        {60.0, 2000.0, -0.6}, {90.0, 2000.0, -1.1}, {30.0, 4000.0, -0.6},  {45.0, 4000.0, -0.8},
        {60.0, 4000.0, -1.3}, {90.0, 4000.0, -2.3}, {45.0, 8000.0, -1.9},  {60.0, 8000.0, -3.2},
        {90.0, 8000.0, -5.7}, {30.0, 16000.0, -2.1}, {60.0, 16000.0, -7.0}, {90.0, 16000.0, -11.6}};
    MeetsItsPolarPlot("Schoeps MK 2S", microphones::kSchoepsMk2S, mk2sPolar, 1.0);
    // Neumann M 150 Tube.
    const Reading m150Polar[] = {
        {30.0, 1000.0, -0.1},  {45.0, 1000.0, -0.3},  {60.0, 1000.0, -0.5},  {90.0, 1000.0, -0.8},
        {30.0, 2000.0, -0.4},  {45.0, 2000.0, -0.9},  {60.0, 2000.0, -1.6},  {90.0, 2000.0, -3.6},
        {30.0, 4000.0, -0.3},  {45.0, 4000.0, -0.6},  {60.0, 4000.0, -1.0},  {90.0, 4000.0, -2.0},
        {30.0, 8000.0, -0.5},  {45.0, 8000.0, -1.0},  {60.0, 8000.0, -1.8},  {90.0, 8000.0, -3.6},
        {30.0, 16000.0, -1.1}, {45.0, 16000.0, -2.0}, {60.0, 16000.0, -3.2}, {90.0, 16000.0, -8.4}};
    MeetsItsPolarPlot("Neumann M 150", microphones::kNeumannM150, m150Polar, 1.7);

    MeetsItsDistortion("DPA 4006A", microphones::kDpa4006A);
    MeetsItsDistortion("Schoeps MK 4", microphones::kSchoepsMk4);
    MeetsItsDistortion("Neumann M 150", microphones::kNeumannM150);
    MeetsItsDistortion("Telefunken ELA M 251E", microphones::kTelefunkenElaM251E);
    MeetsItsDistortion("Neumann U 87 Ai", microphones::kNeumannU87Ai);
    NearFieldLiftsTheGradient();
    OnAxisTheShelfPassesUnchanged();
    DiffuseIsThePatternsMeanSquare();
    ArrivalsAddAsTheirOwnMicrophones();
    FlushTinyClearsSubThresholdTail();
    ProximityMotionRelativeTransfer();

    // New wave 1 mic presets & monotonic high-SPL protection.
    MeetsItsDistortion("High-SPL FET Condenser", microphones::kHighSplFetCondenser);
    {
        Microphone bassDyn;
        bassDyn.Prepare(microphones::kLargeBassDynamic, kRate);
        const double g65 = Hear(bassDyn, 65.0, 1.0).fundamental;
        const double g380 = Hear(bassDyn, 380.0, 1.0).fundamental;
        const double g14k = Hear(bassDyn, 14000.0, 1.0).fundamental;
        CHECK(g65 > g380 && g14k < g65);
    }
    for (const MicrophoneParameters* mp : {&microphones::kNeumannU87Ai, &microphones::kRoyerR121,
                                            &microphones::kLargeBassDynamic, &microphones::kHighSplFetCondenser})
    {
        Microphone mic;
        mic.Prepare(*mp, kRate);
        double prevPeak = 0.0;
        for (double pa : {1.0, 20.0, 120.0, 450.0})
        {
            mic.Clear();
            double peak = 0.0;
            for (int n = 0; n < 4096; ++n)
            {
                const double y = mic.Process(pa * std::sin(2.0 * kPi * 120.0 * n / kRate));
                CHECK(std::isfinite(y));
                peak = std::fmax(peak, std::fabs(y));
            }
            CHECK(peak > prevPeak);
            prevPeak = peak;
        }
    }
    // Adversarial Microphone safety: OOB sections, SetNearField(0/NaN), SetAngle(NaN), NaN/Inf/1e20 recovery.
    {
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        const double pinf = std::numeric_limits<double>::infinity();

        // 1. OOB sections clamped to [0, 7] without stack-buffer-overflow.
        MicrophoneParameters badHigh = microphones::kShureSm57;
        badHigh.sections = 10;
        Microphone micOob;
        micOob.Prepare(badHigh, kRate);
        for (int n = 0; n < 32; ++n)
            CHECK(std::isfinite(micOob.Process(0.1 * std::sin(2.0 * kPi * 440.0 * n / kRate))));

        MicrophoneParameters badNeg = microphones::kShureSm57;
        badNeg.sections = -2;
        micOob.Prepare(badNeg, kRate);
        CHECK(std::isfinite(micOob.Process(0.1)));

        // 2. SetNearField(0 / -1 / NaN) and SetAngle(NaN / Inf) keep coefficients and outputs finite.
        Microphone micParam;
        micParam.Prepare(microphones::kSchoepsMk4, kRate);
        micParam.SetNearField(0.0, 343.2);
        micParam.SetNearField(-0.5, 343.2);
        micParam.SetNearField(qnan, 343.2);
        micParam.SetAngle(qnan);
        micParam.SetAngle(pinf);
        for (int n = 0; n < 64; ++n)
            CHECK(std::isfinite(micParam.Process(0.1 * std::sin(2.0 * kPi * 1000.0 * n / kRate))));

        // 3. NaN / +-Inf immediate recovery + extreme finite (1e20 / 1e160) finiteness across presets.
        // Note: a finite 1e20/1e160 spike naturally takes >2000 samples to decay through the
        // 10 Hz lowCut / 20 Hz proximity / 160 Hz lfState poles once lfWarp stays finite on
        // overflow (instead of accidentally overflowing dl*ul^2 to Inf -> Clear()), so test
        // NaN/+-Inf level recovery separately from extreme-finite containment.
        for (const MicrophoneParameters* mp : {&microphones::kDpa4006A, &microphones::kShureSm57,
                                               &microphones::kRoyerR121, &microphones::kNeumannU87Ai,
                                               &microphones::kHighSplFetCondenser})
        {
            Microphone mic;
            mic.Prepare(*mp, kRate);
            mic.SetNearField(0.05, 343.2);
            mic.SetAngle(0.7);
            for (double bad : {qnan, pinf, -pinf})
            {
                CHECK(std::isfinite(mic.Process(bad, 0.0, 0.0)));
                CHECK(std::isfinite(mic.Process(0.0, bad, bad)));
            }
            double peak = 0.0;
            for (int n = 0; n < 2048; ++n)
            {
                const double y = mic.Process(0.5 * std::sin(2.0 * kPi * 500.0 * n / kRate));
                CHECK(std::isfinite(y));
                if (n >= 1024)
                    peak = std::fmax(peak, std::fabs(y));
            }
            CHECK(peak > 1.0e-3 && peak < 1.0e4);

            for (double big : {1.0e20, -1.0e20, 1.0e160})
            {
                CHECK(std::isfinite(mic.Process(big, 0.0, 0.0)));
                CHECK(std::isfinite(mic.Process(0.0, big, big)));
            }
            for (int n = 0; n < 4096; ++n)
                CHECK(std::isfinite(mic.Process(0.0)));
            mic.FlushTiny(1.0e-12);
            CHECK(std::isfinite(mic.Process(0.0)));
        }

        // 4. CR-2: Close-miked >10 Pa LF-warp path (~15 Pa) AND lfState ~ 1e120 overflow limit recovery.
        {
            // Preset with overloadKnee == 10 Pa (overloadSpl = 120 dB => overloadRefPa ~ 28.28 Pa)
            // and active lfWarp so 15 Pa close-miked guitar cab SPL exercises the LF-warp formula.
            MicrophoneParameters cabMic = microphones::kRoyerR121;
            cabMic.overloadSpl = 120.0;
            cabMic.lfWarp = 0.08;
            Microphone mic15;
            mic15.Prepare(cabMic, kRate);
            double peak15 = 0.0;
            for (int n = 0; n < 4096; ++n)
            {
                const double y = mic15.Process(15.0 * std::sin(2.0 * kPi * 80.0 * n / kRate));
                CHECK(std::isfinite(y));
                peak15 = std::fmax(peak15, std::fabs(y));
            }
            CHECK(peak15 > 10.0 && peak15 < 25.0);

            // Drive lfState into ~1e120 regime where dl * ul * ul overflows double (~1e100) while
            // lfWarpAmt * dl remains finite (exact ul^2/(1+ul^2) -> 1 limit, never NaN/Inf).
            Microphone micOverflow;
            micOverflow.Prepare(microphones::kRoyerR121, kRate);
            double overflowPeak = 0.0;
            for (int n = 0; n < 64; ++n)
            {
                const double y = micOverflow.Process(1.0e122);
                CHECK(std::isfinite(y));
                overflowPeak = std::fmax(overflowPeak, std::fabs(y));
            }
            CHECK(overflowPeak > 1.0e118); // finite asymptotic limit, not wiped to 0 by Inf->Clear
            double earlyPeak = 0.0, latePeak = 0.0;
            for (int n = 0; n < 4096; ++n)
            {
                const double y = micOverflow.Process(15.0 * std::sin(2.0 * kPi * 120.0 * n / kRate));
                CHECK(std::isfinite(y));
                if (n < 512)
                    earlyPeak = std::fmax(earlyPeak, std::fabs(y));
                if (n >= 3584)
                    latePeak = std::fmax(latePeak, std::fabs(y));
            }
            CHECK(latePeak < earlyPeak);
            micOverflow.Clear();
            double cleanPeak = 0.0;
            for (int n = 0; n < 2048; ++n)
            {
                const double y = micOverflow.Process(15.0 * std::sin(2.0 * kPi * 120.0 * n / kRate));
                CHECK(std::isfinite(y));
                if (n >= 1024)
                    cleanPeak = std::fmax(cleanPeak, std::fabs(y));
            }
            CHECK(cleanPeak > 1.0 && cleanPeak < 50.0);
        }
        std::printf("Adversarial Microphone safety checks passed\n");
    }
    return protocodus::dsp::testing::Finish("ProtocodusDSP.Microphones");
}
