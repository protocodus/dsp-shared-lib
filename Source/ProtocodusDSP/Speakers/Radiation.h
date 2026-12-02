#pragma once

// A cone's sound: what it sends along its axis, and how that changes beside
// it and close to it.
//
// Along the axis. A rigid piston of the cone's area Sd in an infinite baffle
// sends p = rho Sd a / (2 pi r) along its axis at every frequency, a the
// cone's acceleration. A real cone is not rigid: from about a kilohertz it
// breaks up into rings that ring, and its coil's inductance is lossy, not the
// plain Le the load in Loudspeaker.h has. So each cone carries sections
// fitted at 48 kHz to the difference between its maker's chart (2.83 V, 1 m,
// on axis) and that piston driven through Loudspeaker.h's load as the library
// computes it: the load by the trapezoidal rule, the acceleration by a
// backward difference of the velocity.
//
// Beside it and close to it. Below its breakup the whole cone moves as one;
// above it, the treble comes from the inner cone and the dust cap. So the
// pressure splits at breakupHz, by a second-order low-pass and what it leaves,
// into a low part the whole cone radiates (radius a, from Sd) and a high part
// the inner cone does (innerRadius). Each part reaches a point R from its
// centre at an angle t off its axis as a baffled piston of its radius would:
//
//   level   the piston's on-axis pressure in its low-frequency limit,
//           k (sqrt(z^2 + a^2) - z), against its value 1 m along the axis,
//           where the chart was measured: it falls as 1/R far away and
//           stays finite touching the cone. Off the axis it is taken at the
//           distance R (estimate).
//   angle   the piston's 2 J1(v) / v, v = k a sin t, whose envelope through
//           its nulls a cookbook low-pass at v = 2.27 with Q 0.44 follows
//           within 1.6 dB up to v = 12 (fitted to the closed form). A real
//           cone has no nulls, so the envelope is the better model of it.
//   time    R / c, read from a delay line by four-point Lagrange.
//
// So a close microphone moved from the cap to the cone's edge loses the
// inner cone's treble faster than the whole cone's body: by level alone, 7.3
// dB more of it 1 cm from the cone, 0.05 dB more 30 cm away, where both are
// far; the angle then takes more of the treble.

#include "ProtocodusDSP/Filters/Biquad.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Speakers/Loudspeaker.h"

#include <cmath>

namespace protocodus::dsp::speakers {

struct ConeParameters
{
    filters::Section breakup[7]; // the chart over the rigid piston, as fitted
    int sections;
    double innerRadius;          // the cone that radiates the treble, m
    double breakupHz;            // where the whole cone stops moving as one
};

// The inner cone and the breakup are estimates shared by the three: their
// 1.75-inch coils under paper dust caps about 3 inches across (Celestion's
// drawings), so a radiating inner cone of 4 cm; a 12-inch paper cone breaks
// up from about 1 kHz, where its first ring's resonance shows on the charts
// below.
constexpr double kInnerRadius = 0.04;
constexpr double kBreakupHz = 1000.0;

// Celestion's charts (celestion.com, each speaker's 8-ohm frequency response,
// read): 1 W at 1 m in a baffle, on axis. Fitted from 40 Hz to 16 kHz, the
// treble above 6 kHz at half weight, where the cones are 20 dB down; each
// one's worst errors below are on a grid of 4000 points a band.

// A-Type: 88.4 dB at 50 Hz, 97.7 at 200, 99.9 at 700, 103.4 at 3 kHz, 87.6
// at 5 and 75.4 at 10. Within 2.3 dB to 6 kHz, 4.8 above.
constexpr ConeParameters kATypeCone {{{filters::Shape::Peak, 82.0, 1.93, -1.93},
                                      {filters::Shape::Peak, 627.0, 2.51, 2.88},
                                      {filters::Shape::Peak, 1958.0, 1.34, 6.15},
                                      {filters::Shape::Peak, 3398.0, 1.03, 16.08},
                                      {filters::Shape::Peak, 4642.0, 3.33, 12.12},
                                      {filters::Shape::Peak, 5260.0, 2.48, -15.0},
                                      {filters::Shape::LowPass, 14784.0, 2.0, 0.0}},
                                     7,
                                     kInnerRadius,
                                     kBreakupHz};

// Vintage 30: 87.8 dB at 50 Hz, 98.1 at 200, 100.7 at 700, 104.3 at 3 kHz,
// 96.6 at 5 and 80.1 at 10. Within 1.6 dB to 6 kHz, 6.5 above.
constexpr ConeParameters kVintage30Cone {{{filters::Shape::Peak, 81.0, 0.42, -2.16},
                                          {filters::Shape::Peak, 802.0, 1.33, 2.26},
                                          {filters::Shape::Peak, 2211.0, 2.18, 8.32},
                                          {filters::Shape::Peak, 3316.0, 3.34, 6.16},
                                          {filters::Shape::Peak, 4551.0, 1.16, 20.0},
                                          {filters::Shape::Peak, 6288.0, 1.04, -11.46},
                                          {filters::Shape::LowPass, 16212.0, 2.0, 0.0}},
                                         7,
                                         kInnerRadius,
                                         kBreakupHz};

// G12T-75: 87.6 dB at 50 Hz, 97.7 at 200, 99.3 at 700, 105.7 at 2.5 kHz,
// 95.6 at 5 and 72.5 at 10. Within 2.4 dB to 6 kHz, 5.2 above.
constexpr ConeParameters kG12T75Cone {{{filters::Shape::Peak, 90.0, 2.87, -2.53},
                                       {filters::Shape::Peak, 770.0, 0.95, 4.28},
                                       {filters::Shape::Peak, 2280.0, 2.03, 15.26},
                                       {filters::Shape::Peak, 3193.0, 2.93, 10.46},
                                       {filters::Shape::Peak, 4828.0, 2.62, 12.65},
                                       {filters::Shape::Peak, 6431.0, 5.0, -6.87},
                                       {filters::Shape::LowPass, 17198.0, 2.0, 0.0}},
                                      7,
                                      kInnerRadius,
                                      kBreakupHz};

// The level a piston of radius a gives R from its centre, against what it
// gives 1 m along its axis: (sqrt(R^2 + a^2) - R) / (sqrt(1 + a^2) - 1),
// with both differences written as a^2 over sums, which do not cancel.
inline double PistonLevel(double distance, double radius) noexcept
{
    return (math::Sqrt(1.0 + radius * radius) + 1.0) / (math::Sqrt(distance * distance + radius * radius) + distance);
}

// The low-pass that follows a piston of radius a seen at `sine` of the angle
// off its axis; at the axis it passes everything.
inline filters::Section PistonAngle(double radius, double sine) noexcept
{
    const double v = 2.27, hertz = v * kSoundSpeed / (math::kTwoPi * radius * math::Max(sine, 1e-6));
    return {filters::Shape::LowPass, hertz, 0.44, 0.0};
}

// The pressure 1 m along the cone's axis, split into the whole cone's part
// and the inner cone's, and kept long enough for every path the caller reads.
class Cone
{
public:
    // Kept samples: 85 ms at 96 kHz, a room's first reflections and more.
    static constexpr int kHistory = 8192;

    void Prepare(const ConeParameters& cone, const DriverParameters& driver, double sampleRate) noexcept
    {
        parameters = cone;
        rate = sampleRate;
        radius = math::Sqrt(driver.sd / math::kPi);
        pressurePerAcceleration = kAirDensity * driver.sd / math::kTwoPi;
        for (int n = 0; n < cone.sections; ++n)
            breakup[n] = filters::Design(cone.breakup[n], sampleRate);
        split = filters::Design(filters::Shape::LowPass, cone.breakupHz, 0.5, 0.0, sampleRate);
        Clear();
    }

    void Clear() noexcept
    {
        for (auto& b : breakup)
            b.Clear();
        split.Clear();
        lastVelocity = 0.0;
        for (int n = 0; n < kHistory; ++n)
            low[n] = high[n] = 0.0;
        head = 0;
    }

    // One sample of the cone's velocity, m/s.
    void Process(double velocity) noexcept
    {
        double p = pressurePerAcceleration * (velocity - lastVelocity) * rate;
        lastVelocity = velocity;
        for (int n = 0; n < parameters.sections; ++n)
            p = breakup[n].Process(p);
        const double whole = split.Process(p);
        head = (head + 1) & (kHistory - 1);
        low[head] = whole;
        high[head] = p - whole;
    }

    // The two parts `delay` samples ago, by four-point Lagrange; the delay
    // is held between 1 and kHistory - 3.
    double Low(double delay) const noexcept { return Read(low, delay); }
    double High(double delay) const noexcept { return Read(high, delay); }

    double Radius() const noexcept { return radius; }
    double InnerRadius() const noexcept { return parameters.innerRadius; }
    double Rate() const noexcept { return rate; }

private:
    double Read(const double* line, double delay) const noexcept
    {
        delay = math::Clamp(delay, 1.0, static_cast<double>(kHistory - 3));
        const int whole = static_cast<int>(delay);
        const double d = delay - whole;
        // Taps at delay - 1 .. delay + 2 around the fractional point d.
        const double a = line[(head - whole + 1) & (kHistory - 1)];
        const double b = line[(head - whole) & (kHistory - 1)];
        const double c = line[(head - whole - 1) & (kHistory - 1)];
        const double e = line[(head - whole - 2) & (kHistory - 1)];
        const double dm1 = d - 1.0, dm2 = d - 2.0, dp1 = d + 1.0;
        return -a * d * dm1 * dm2 / 6.0 + b * dp1 * dm1 * dm2 / 2.0 - c * dp1 * d * dm2 / 2.0 + e * dp1 * d * dm1 / 6.0;
    }

    ConeParameters parameters {};
    double rate = 48000.0, radius = 0.13, pressurePerAcceleration = 0.0, lastVelocity = 0.0;
    filters::Biquad breakup[7];
    filters::Biquad split;
    double low[kHistory] {}, high[kHistory] {};
    int head = 0;
};

// One way from a cone to a point: its delay, and each part's level and
// low-pass for the point's distance and angle. Re-aimed whenever the point
// moves; the low-passes keep their state.
class ConePath
{
public:
    // `distance` from the cone's centre, `sine` of the angle off its axis,
    // `gain` anything else on the way (a reflection, a sign).
    void Aim(const Cone& cone, double distance, double sine, double gain) noexcept
    {
        delay = distance / kSoundSpeed * cone.Rate();
        lowGain = gain * PistonLevel(distance, cone.Radius());
        highGain = gain * PistonLevel(distance, cone.InnerRadius());
        Retune(lowAngle, PistonAngle(cone.Radius(), sine), cone.Rate());
        Retune(highAngle, PistonAngle(cone.InnerRadius(), sine), cone.Rate());
    }

    void Clear() noexcept
    {
        lowAngle.Clear();
        highAngle.Clear();
    }

    // The pressure arriving now, Pa.
    double Process(const Cone& cone) noexcept
    {
        return lowGain * lowAngle.Process(cone.Low(delay)) + highGain * highAngle.Process(cone.High(delay));
    }

    double DelaySamples() const noexcept { return delay; }

private:
    // A corner past 0.45 of the rate would be designed there and dull the
    // top a little, so it passes everything instead.
    static void Retune(filters::Biquad& f, const filters::Section& s, double rate) noexcept
    {
        if (s.hertz >= 0.45 * rate)
        {
            f.b0 = 1.0;
            f.b1 = f.b2 = f.a1 = f.a2 = 0.0;
            return;
        }
        const filters::Biquad d = filters::Design(s, rate);
        f.b0 = d.b0;
        f.b1 = d.b1;
        f.b2 = d.b2;
        f.a1 = d.a1;
        f.a2 = d.a2;
    }

    double delay = 1.0, lowGain = 0.0, highGain = 0.0;
    filters::Biquad lowAngle, highAngle;
};

// What the cone radiates in every direction, for a room's diffuse field: the
// pressure an omni of the same power gives 1 m away. A baffled piston's
// power is its on-axis pressure over the root of its directivity factor,
// Q = (ka)^2 / (1 - J1(2ka) / (ka)), which is 2 in the bass and (ka)^2 in
// the treble; 1 / sqrt(Q) is then 1 / sqrt(2) under a one-pole low-pass at
// ka = 1.62, which follows it within 1.2 dB from ka = 0.01 to 40 (the corner
// set to the least worst error). Each part takes its own radius.
//
// Cones side by side in one cabinet, moving together: in the bass, where
// they are close against the wavelength, they radiate as one source of
// their summed pressure; above the breakup, where their paths to any point
// differ by wavelengths, their powers add (estimate: the two limits, split
// where the cone's own parts are).
class ConePower
{
public:
    // `delay` samples after the cone moves, for `cones` of them.
    void Aim(const Cone& cone, double delaySamples, int cones = 1) noexcept
    {
        delay = delaySamples;
        low.Design(cone.Radius(), cone.Rate(), cones);
        high.Design(cone.InnerRadius(), cone.Rate(), math::Sqrt(static_cast<double>(cones)));
    }

    void Clear() noexcept
    {
        low.Clear();
        high.Clear();
    }

    double Process(const Cone& cone) noexcept
    {
        return low.Process(cone.Low(delay)) + high.Process(cone.High(delay));
    }

private:
    // A one-pole low-pass by the trapezoidal rule, its corner prewarped,
    // with the bass's 1 / sqrt(2) in its gain.
    struct OnePole
    {
        void Design(double radius, double rate, double scale) noexcept
        {
            const double hertz = 1.62 * kSoundSpeed / (math::kTwoPi * radius);
            const double k = std::tan(math::kPi * math::Min(hertz, 0.45 * rate) / rate);
            gain = scale * k / (1.0 + k) / math::kSqrt2;
            pole = (1.0 - k) / (1.0 + k);
        }

        void Clear() noexcept { last = state = 0.0; }

        double Process(double x) noexcept
        {
            const double y = gain * (x + last) + pole * state;
            last = x;
            state = y;
            return y;
        }

        double gain = 0.0, pole = 0.0, last = 0.0, state = 0.0;
    };

    double delay = 1.0;
    OnePole low, high;
};

} // namespace protocodus::dsp::speakers
