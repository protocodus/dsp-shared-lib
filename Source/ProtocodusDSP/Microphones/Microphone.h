#pragma once

// A microphone's own response after what its capsule hears, as one channel:
// the gradient's lift near a source, the loss off its axis, the on-axis
// curve its maker publishes, its amplifier's curvature, and the low cut
// under hearing.
//
// The pattern is first order, (1 - g) + g cos(angle), with g the share of
// the capsule that answers the pressure's gradient: 0 an omni, 0.5 a
// cardioid, 1 a figure of eight. One source takes SetAngle and
// SetNearField; sound arriving from elsewhere, such as a room's reflections,
// comes in beside it, weighed by the caller (Process). A diffuse field, from
// every direction at once, reaches the capsule with the root of the
// pattern's mean square over the sphere, (1 - g)^2 + g^2 / 3 (Diffuse).
//
// Near a source the gradient grows in the bass: a point source r away gives
// a gradient capsule 1 + c / (j w r) of what it gives in the far field, so
// the whole capsule (1 - g) + g (1 + c / (j w r)) = 1 + g c / (j w r). That
// lift is added as an integrator leaking at w_l = 20 Hz, so that it ends:
// 1 + g c / ((j w + w_l) r), by the trapezoidal rule. (A one-pole low-pass
// in place of the integrator, as Keyra had it, keeps the phase of a lag
// short of -90 degrees in the treble: 0.3 dB too much lift at 2 kHz 5 cm
// from a source.) Off the axis the gradient turns with the cosine, lift and
// all: (1 - g) + g cos(angle) (1 + c / (j w r)).
//
// A capsule is not first order in the treble: its size and housing narrow
// or widen it there. Each microphone carries one section, fitted to its
// polar plot as the loss at 90 degrees beyond the pattern, whose decibels
// scale with 1 - cos(angle). That law is an estimate: it holds the five
// plots read here at 30, 45, 60 and 90 degrees to within 1.7 dB, where
// sin^2 of the angle held them to within 2.9. Behind the microphone no plot
// checks it. A microphone whose plot has not been read carries none.
//
// The on-axis curve is the maker's typical one, fitted with cookbook
// sections at 48 kHz, and the curvature gives the distortion its data sheet
// states, all of it the second harmonic, as a condenser's amplifier gives
// mostly. These are makers' typical curves, not measurements of one
// microphone, and a chart that does not say how far its source stood is
// taken as the far field.

#include "ProtocodusDSP/Filters/Biquad.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"

namespace protocodus::dsp::microphones {

struct MicrophoneParameters
{
    double gradient;           // the pattern's gradient share
    filters::Section curve[7]; // the on-axis curve, as fitted
    int sections;
    filters::Section offAxis;  // at 90 degrees, beyond the pattern
    double distortion;           // the second harmonic's share of a sine
    double atDecibels;           // at this SPL, RMS
    double proximityScale = 1.0; // capsule leak-corner scale (1.0 = 20 Hz standard)
    double overloadSpl = 0.0;    // 0 = none; RMS SPL for transformer/core soft compression (inactive <= 10 Pa)
    double lfWarp = 0.0;         // low-frequency transformer core saturation weight at high SPL
};

// DPA 4006A, a pressure omni, with its free-field grid: flat to 10 kHz and
// about 1 dB up from there to 20 kHz (the grid's published response), 20 Hz
// to 20 kHz within 2 dB; under 1 % THD to 139 dB SPL peak, 136 RMS (spec).
// Fitted within 0.2 dB. Its polar plot with that grid, at 90 degrees: 0 dB
// at 1 kHz, -1.6 at 2, -1.9 at 4, -4.1 at 8, -9.9 at 16 and -13.2 at 20
// (spec: dpa.com, read); the shelf is fitted to it from 30 to 90 degrees
// within 1.1 dB.
constexpr MicrophoneParameters kDpa4006A {0.0,
                                          {{filters::Shape::HighPass, 8.0, 0.73, 0.0},
                                           {filters::Shape::HighShelf, 12934.0, 0.84, 1.11}},
                                          2,
                                          {filters::Shape::HighShelf, 13467.0, 0.39, -16.64},
                                          0.01,
                                          136.0};

// Schoeps CMC 6 MK 4, a cardioid: in the far field -3.2 dB at 50 Hz, -1.3
// at 100, flat from 200 Hz, a 0.5 dB rise at 7.5 kHz (schoeps.de, MK 4 +
// CMC 6); THD under 0.5 % to 131 dB SPL (spec). Fitted within 0.3 dB. Its
// polar plot (schoeps.de, read) is a little narrower than a cardioid, -6.7
// dB at 90 degrees at 1 kHz and -7.5 at 4, while 16 kHz falls to -3.7 at
// 45 and -8.8 at 90; the shelf is fitted to 1 to 16 kHz from 30 to 90
// degrees within 1.4 dB.
constexpr MicrophoneParameters kSchoepsMk4 {0.5,
                                            {{filters::Shape::HighPass, 27.0, 0.42, 0.0},
                                             {filters::Shape::Peak, 7494.0, 2.62, 0.51}},
                                            2,
                                            {filters::Shape::HighShelf, 15703.0, 0.57, -6.87},
                                            0.005,
                                            131.0};

// Schoeps CMC 6 MK 2S, an omni with a moderate lift for the diffuse field
// at the reverberation radius: flat to 3.7 kHz, +1 dB at 5, +3 at 10 and
// +3.9 at 15 to 18 kHz (schoeps.de, MK 2S + CMC 6); THD under 0.5 % to 131
// dB SPL (spec). Fitted within 0.6 dB. The polar plot Schoeps draws for its
// MK 2 family, at 90 degrees: -0.2 dB at 1 kHz, -1.1 at 2, -2.3 at 4, -5.7
// at 8 and -11.6 at 16 (schoeps.de, read); the shelf is fitted to it from
// 30 to 90 degrees within 1.0 dB.
constexpr MicrophoneParameters kSchoepsMk2S {0.0,
                                             {{filters::Shape::Peak, 11530.0, 0.62, 2.13},
                                              {filters::Shape::Peak, 20108.0, 0.3, 3.34}},
                                             2,
                                             {filters::Shape::HighShelf, 10575.0, 0.42, -16.15},
                                             0.005,
                                             131.0};

// Neumann M 150 Tube, a pressure omni flush in a 40 mm sphere, filter at
// LIN: flat to 1 kHz, +3.7 dB at 3.2 kHz, +2.5 at 5, +4.4 at 9, 0 at 16 and
// -4 at 20 kHz (neumann.com, its frequency diagram); the valve gives 0.5 %
// THD at 114 dB SPL and 5 % at 134, which one second-order term gives both
// (spec). Fitted within 0.7 dB. Its polar plot at 90 degrees: -0.8 dB at
// 1 kHz, -3.6 at 2, -2.0 at 4, -3.6 at 8 and -8.4 at 16 (neumann.com, its
// SVG, read). The sphere narrows 2 kHz more than 4, which one shelf cannot
// follow: it is fitted from 30 to 90 degrees within 1.7 dB.
constexpr MicrophoneParameters kNeumannM150 {0.0,
                                             {{filters::Shape::Peak, 3136.0, 0.96, 3.39},
                                              {filters::Shape::Peak, 8948.0, 1.22, 4.07},
                                              {filters::Shape::LowPass, 19203.0, 0.73, 0.0}},
                                             3,
                                             {filters::Shape::HighShelf, 5119.0, 0.29, -7.87},
                                             0.005,
                                             114.0};

// Telefunken ELA M 251E, the valve cardioid (CK12 capsule, 6072A, output
// transformer): its brochure shows a broad rise from 3 to 15 kHz with peaks
// at 5 and 12 kHz, within its rated 3 dB from 20 Hz to 20 kHz, and the bass
// easing below 100 Hz (spec). Those peaks' heights are not published: they
// are set at 2.5 and 3 dB, inside the rated tolerance, and -3 dB at 30 Hz
// (estimate). Under 1 % THD to 138 dB SPL (spec: Telefunken USA). Fitted
// within 1 dB. No polar plot is published, so it loses nothing off axis
// beyond its cardioid.
constexpr MicrophoneParameters kTelefunkenElaM251E {0.5,
                                                    {{filters::Shape::HighPass, 23.0, 0.57, 0.0},
                                                     {filters::Shape::Peak, 5037.0, 1.22, 2.36},
                                                     {filters::Shape::Peak, 11833.0, 1.93, 2.63},
                                                     {filters::Shape::LowPass, 19169.0, 0.86, 0.0}},
                                                    4,
                                                    {},
                                                    0.01,
                                                    138.0};

// Shure SM57, a dynamic cardioid. Its chart, relative to 1 kHz: -9.9 dB at
// 50 Hz, -4.7 at 100, -0.5 at 200, -1.5 at 400, +1.8 at 3 kHz, +6.3 at 6,
// +3.3 at 7.5, +3.7 at 9, +2.0 at 12 and -4.0 at 15 kHz (spec: shure.com,
// SM57 user guide, read from its chart). Its polar plot at 90 degrees:
// -3.9 dB at 500 Hz, -4.6 at 1 kHz, -4.8 at 2, -5.9 at 4 and -7.2 at 8
// (spec, read), so a gradient share of 0.40 from 500 Hz to 2 kHz and a
// shelf of the rest above. (Its 180-degree reading, -20 dB at 1 kHz, would
// make the share 0.45, and at 125 Hz it is wider, -2.2 dB at 90: one first
// order share cannot hold all three.) A capsule with no amplifier, for which
// Shure states no distortion. Fitted within 0.8 dB, off axis within 0.1.
constexpr MicrophoneParameters kShureSm57 {0.40,
                                           {{filters::Shape::HighPass, 56.0, 0.35, 0.0},
                                            {filters::Shape::Peak, 189.0, 1.56, 1.49},
                                            {filters::Shape::Peak, 439.0, 1.37, -1.28},
                                            {filters::Shape::Peak, 6027.0, 1.06, 6.31},
                                            {filters::Shape::Peak, 8207.0, 2.78, -3.82},
                                            {filters::Shape::Peak, 9006.0, 3.98, 2.66},
                                            {filters::Shape::LowPass, 12788.0, 0.97, 0.0}},
                                           7,
                                           {filters::Shape::HighShelf, 4306.0, 0.57, -3.24},
                                           0.0,
                                           0.0,
                                           1.0,
                                           150.0,
                                           0.05};

// Royer R-121, a passive ribbon, a figure of eight. Its chart, relative to
// 1 kHz: -1.8 dB at 25 Hz, +2.2 at 40, -0.5 at 100, -1.6 at 600, +2.2 at
// 2 kHz, +2.3 at 4, +0.5 at 10 and -2.0 at 16 kHz (spec: royerlabs.com,
// R-121 cut sheet, read; its frequency axis is not logarithmic between its
// labels, so it is read by log interpolation between them). Its polar plot
// at 200 Hz, 1 and 10 kHz is a figure of eight, 10 kHz on the cosine within
// 0.2 dB at 45 degrees; it draws 200 Hz and 1 kHz a little wider, which the
// first-order cosine its type gives leaves out, with no loss beyond it. No
// distortion stated (only its 135 dB SPL limit). Fitted within 0.6 dB.
constexpr MicrophoneParameters kRoyerR121 {1.0,
                                           {{filters::Shape::HighPass, 22.0, 0.59, 0.0},
                                            {filters::Shape::Peak, 39.0, 1.31, 3.74},
                                            {filters::Shape::Peak, 581.0, 0.42, -1.87},
                                            {filters::Shape::Peak, 2964.0, 0.32, 2.7},
                                            {filters::Shape::Peak, 16439.0, 0.81, -3.6},
                                            {filters::Shape::LowPass, 20002.0, 1.32, 0.0}},
                                           6,
                                           {},
                                           0.0,
                                           0.0,
                                           1.0,
                                           135.0,
                                           0.08};

// Neumann U 87 Ai, cardioid. Its frequency diagram (free field, within
// 2 dB): -7.9 dB at 20 Hz, -3.0 at 40, flat from 80 Hz to 5 kHz, +2.4 at
// 9 kHz, -4.4 at 16 and -9.3 at 19.5 kHz; its polar plot is a cardioid
// within 1 dB from 500 Hz to 4 kHz out to 90 degrees, while at 90 degrees
// 8 kHz widens to -2 dB and 16 kHz narrows to -24 (spec: neumann.com, the
// diagrams' SVGs, read). The shelf is fitted to its 30 to 90 degrees from
// 1 to 16 kHz within 0.9 dB. 0.5 % THD at 117 dB SPL (spec). Fitted
// within 0.6 dB.
constexpr MicrophoneParameters kNeumannU87Ai {0.5,
                                              {{filters::Shape::HighPass, 18.0, 0.35, 0.0},
                                               {filters::Shape::Peak, 69.0, 0.97, 1.41},
                                               {filters::Shape::Peak, 9831.0, 1.16, 4.01},
                                               {filters::Shape::LowPass, 17969.0, 0.4, 0.0},
                                               {filters::Shape::LowPass, 21004.0, 1.07, 0.0}},
                                              5,
                                              {filters::Shape::HighShelf, 14229.0, 3.78, -13.13},
                                              0.005,
                                              117.0};

// Large-diaphragm dynamic bass/instrument microphone (estimate: AKG D112 / EV
// RE20 heritage): controlled cardioid proximity, 65 Hz weight lift, clean
// 380 Hz low-mid scoop for mix separation, 3.2 kHz attack definition, smooth
// 11.5 kHz dynamic rolloff, and high-SPL transformer headroom (148 dB SPL).
constexpr MicrophoneParameters kLargeBassDynamic {0.5,
                                                  {{filters::Shape::HighPass, 24.0, 0.58, 0.0},
                                                   {filters::Shape::Peak, 65.0, 0.85, 2.8},
                                                   {filters::Shape::Peak, 380.0, 0.80, -2.2},
                                                   {filters::Shape::Peak, 3200.0, 1.05, 2.5},
                                                   {filters::Shape::LowPass, 11500.0, 0.72, 0.0}},
                                                  5,
                                                  {filters::Shape::HighShelf, 5000.0, 0.70, -6.5},
                                                  0.0,
                                                  0.0,
                                                  0.85,
                                                  148.0,
                                                  0.12};

// High-SPL FET large-diaphragm condenser (estimate: Neumann FET 47 heritage):
// authoritative 30-100 Hz bottom end, neutral muscular low-mids, gentle
// 5.5 kHz presence lift, and padded FET + transformer saturation handling up to
// 136 dB SPL at 0.5% THD.
constexpr MicrophoneParameters kHighSplFetCondenser {0.5,
                                                     {{filters::Shape::HighPass, 18.0, 0.50, 0.0},
                                                      {filters::Shape::Peak, 85.0, 0.75, 1.6},
                                                      {filters::Shape::Peak, 5500.0, 0.90, 1.5},
                                                      {filters::Shape::LowPass, 18000.0, 0.65, 0.0}},
                                                     4,
                                                     {filters::Shape::HighShelf, 8000.0, 0.80, -9.0},
                                                     0.005,
                                                     136.0,
                                                     1.0,
                                                     148.0,
                                                     0.08};

class Microphone
{
public:
    // The pattern's response to sound arriving at `cosine` of the angle off
    // its axis.
    static constexpr double Pattern(double gradient, double cosine) noexcept
    {
        return 1.0 - gradient + gradient * cosine;
    }

    // The pattern's response to a diffuse field, against an omni's.
    static double Diffuse(double gradient) noexcept
    {
        return math::Sqrt((1.0 - gradient) * (1.0 - gradient) + gradient * gradient / 3.0);
    }

    // Designs its curve at the rate, on axis with no near field, input in
    // pascals.
    void Prepare(const MicrophoneParameters& p, double sampleRate) noexcept
    {
        parameters = p;
        sections = math::Clamp(p.sections, 0, kMaxSections);
        parameters.sections = sections;
        if (!math::IsFinite(parameters.gradient))
            parameters.gradient = 0.0;
        rate = (math::IsFinite(sampleRate) && sampleRate > 0.0) ? sampleRate : 48000.0;
        for (int n = 0; n < sections; ++n)
            curve[n] = filters::Design(p.curve[n], rate);
        // At 0 dB the section passes its input unchanged, so it runs on
        // axis too, and turning back to the axis keeps its state.
        tilted = math::IsFinite(p.offAxis.decibels) && p.offAxis.decibels != 0.0;
        // A sine of amplitude A gives curvature * A / 2 of the second
        // harmonic: `distortion` of it at `atDecibels`.
        curvature = (math::IsFinite(p.distortion) && p.distortion != 0.0 && math::IsFinite(p.atDecibels))
            ? (2.0 * p.distortion / (20e-6 * math::DecibelsToGain(p.atDecibels) * math::kSqrt2))
            : 0.0;
        overloadRefPa = (math::IsFinite(p.overloadSpl) && p.overloadSpl > 0.0)
            ? (20e-6 * math::DecibelsToGain(p.overloadSpl) * math::kSqrt2)
            : 0.0;
        inputScale = 1.0;
        UpdateScale();
        leakRad = kLeak * ((math::IsFinite(p.proximityScale) && p.proximityScale > 0.0) ? p.proximityScale : 1.0);
        const double twice = 2.0 * rate;
        leakPole = (twice - leakRad) / (twice + leakRad);
        leakGain = leakRad / (twice + leakRad);
        nearLift = 0.0;
        aroundLift = parameters.gradient / leakRad;
        // Sub-bass transformer low-frequency state (~160 Hz).
        const double lfRad = math::kTwoPi * 160.0;
        lfPole = math::Exp(-lfRad / rate);
        // Nothing under 10 Hz is sound, and the curvature leaves a little DC.
        lowCut = math::Exp(-2.0 * math::kPi * 10.0 / rate);
        Clear();
        SetAngle(1.0);
    }

    // A point source `distance` metres away, in air where sound travels at
    // `soundSpeed`: the gradient's near-field lift.
    void SetNearField(double distance, double soundSpeed) noexcept
    {
        if (!math::IsFinite(distance) || !math::IsFinite(soundSpeed) || distance <= 0.0 || soundSpeed <= 0.0)
        {
            nearLift = 0.0;
            lift = 0.0;
            return;
        }
        const double candidate = parameters.gradient * soundSpeed / distance / leakRad;
        nearLift = math::IsFinite(candidate) ? candidate : 0.0;
        lift = nearLift * cosine;
    }

    // The source at `angleCosine` of the angle off the axis: 1 on it. A
    // change keeps the filters' state, so it can follow a control.
    void SetAngle(double angleCosine) noexcept
    {
        if (!math::IsFinite(angleCosine))
            return;
        cosine = math::Clamp(angleCosine, -1.0, 1.0);
        axis = Pattern(parameters.gradient, cosine);
        lift = nearLift * cosine;
        filters::Section s = parameters.offAxis;
        s.decibels *= 1.0 - cosine;
        const filters::Biquad d = filters::Design(s, rate);
        tilt.b0 = d.b0;
        tilt.b1 = d.b1;
        tilt.b2 = d.b2;
        tilt.a1 = d.a1;
        tilt.a2 = d.a2;
    }

    // The input's units per pascal, so the curvature bends at the pressure
    // the capsule stands in.
    void SetInputScale(double unitsPerPascal) noexcept
    {
        inputScale = (math::IsFinite(unitsPerPascal) && unitsPerPascal > 0.0) ? unitsPerPascal : 1.0;
        UpdateScale();
    }

    void Clear() noexcept
    {
        for (auto& s : curve)
            s.Clear();
        tilt.Clear();
        leaked = lastIn = leakedAround = lastAround = lfState = lowCutIn = lowCutOut = 0.0;
    }

    void FlushTiny(double threshold) noexcept
    {
        const auto zeroIfTiny = [threshold](double& x) noexcept {
            x = math::FlushTiny(x, threshold);
        };
        for (int n = 0; n < sections; ++n)
        {
            zeroIfTiny(curve[n].z1);
            zeroIfTiny(curve[n].z2);
        }
        zeroIfTiny(tilt.z1);
        zeroIfTiny(tilt.z2);
        zeroIfTiny(leaked);
        zeroIfTiny(lastIn);
        zeroIfTiny(leakedAround);
        zeroIfTiny(lastAround);
        zeroIfTiny(lfState);
        zeroIfTiny(lowCutIn);
        zeroIfTiny(lowCutOut);
    }

    // The source, and what arrives from elsewhere: `around`, each arrival
    // weighed by Pattern at its own angle, and `aroundNear`, each weighed by
    // the cosine of its angle and the speed of sound over its distance, from
    // which the gradient takes its lift near them as it does near the
    // source. Their loss off the axis is left out (estimate: a room's
    // reflections are weaker than the source and spread round the capsule).
    double Process(double x, double around = 0.0, double aroundNear = 0.0) noexcept
    {
        if (!math::IsFinite(x))
            x = 0.0;
        if (!math::IsFinite(around))
            around = 0.0;
        if (!math::IsFinite(aroundNear))
            aroundNear = 0.0;
        leaked = math::FlushDenormal(leakPole * leaked + leakGain * (x + lastIn));
        lastIn = x;
        x = axis * x + lift * leaked;
        if (tilted)
            x = tilt.Process(x);
        leakedAround = math::FlushDenormal(leakPole * leakedAround + leakGain * (aroundNear + lastAround));
        lastAround = aroundNear;
        x += around + aroundLift * leakedAround;
        for (int n = 0; n < sections; ++n)
            x = curve[n].Process(x);
        if (bend != 0.0)
        {
            // Monotonic bounded 2nd-harmonic curvature (df/dx >= 0.54 for all x).
            const double u = bend * x;
            const double denom = 1.0 + 2.0 * u * u;
            if (math::IsFinite(denom))
                x += (u * x) / denom;
        }
        if (overloadKnee > 0.0)
        {
            lfState = math::FlushDenormal(lfPole * lfState + (1.0 - lfPole) * x);
            const double lfWarpAmt = parameters.lfWarp;
            const double ax = math::Abs(x);
            if (ax > overloadKnee)
            {
                // C^2 smooth odd-symmetric soft saturation above 10 Pa (~114 dB SPL),
                // strictly linear (error == 0.0) for ordinary pressures <= 10 Pa.
                const double d = ax - overloadKnee;
                const double rad = 1.0 + overloadInvSq * d * d;
                const double sat = math::IsFinite(rad) ? (d / math::Sqrt(rad)) : (1.0 / overloadInv);
                x = (x >= 0.0) ? (overloadKnee + sat) : -(overloadKnee + sat);
            }
            if (lfWarpAmt > 0.0 && math::Abs(lfState) > overloadKnee)
            {
                const double dl = lfState - (lfState >= 0.0 ? overloadKnee : -overloadKnee);
                const double ul = dl * overloadInv;
                const double num = lfWarpAmt * (dl * ul * ul);
                const double den = 1.0 + ul * ul;
                if (math::IsFinite(num) && math::IsFinite(den))
                    x -= num / den;
                else
                    x -= lfWarpAmt * dl;
            }
        }
        const double y = math::FlushDenormal(lowCut * (lowCutOut + x - lowCutIn));
        if (!math::IsFinite(y) || !math::IsFinite(leaked) || !math::IsFinite(leakedAround))
        {
            Clear();
            return 0.0;
        }
        lowCutIn = x;
        lowCutOut = y;
        return y;
    }

    const MicrophoneParameters& Parameters() const noexcept { return parameters; }

private:
    static constexpr int kMaxSections = 7;
    static constexpr double kLeak = 2.0 * math::kPi * 20.0;

    void UpdateScale() noexcept
    {
        bend = curvature / inputScale;
        if (overloadRefPa > 0.0)
        {
            // Keep <= 10 Pa (~114 dB SPL) strictly linear so low-level superposition holds.
            overloadKnee = math::Max(10.0, 0.25 * overloadRefPa) * inputScale;
            overloadInv = 1.0 / (overloadRefPa * inputScale);
            overloadInvSq = overloadInv * overloadInv;
        }
        else
        {
            overloadKnee = 0.0;
            overloadInv = 0.0;
            overloadInvSq = 0.0;
        }
    }

    MicrophoneParameters parameters {};
    double rate = 48000.0;
    filters::Biquad curve[kMaxSections], tilt;
    int sections = 0;
    bool tilted = false;
    double curvature = 0.0, bend = 0.0, inputScale = 1.0;
    double overloadRefPa = 0.0, overloadKnee = 0.0, overloadInv = 0.0, overloadInvSq = 0.0;
    double leakRad = kLeak, cosine = 1.0, axis = 1.0, nearLift = 0.0, lift = 0.0, aroundLift = 0.0;
    double leakPole = 0.0, leakGain = 0.0, leaked = 0.0, lastIn = 0.0, leakedAround = 0.0, lastAround = 0.0;
    double lfPole = 0.0, lfState = 0.0;
    double lowCut = 0.0, lowCutIn = 0.0, lowCutOut = 0.0;
};

} // namespace protocodus::dsp::microphones
