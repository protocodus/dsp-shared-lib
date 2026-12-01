#pragma once

// A second-order section and R. Bristow-Johnson's cookbook designs
// ("Cookbook formulae for audio EQ biquad filter coefficients"): the
// bilinear transform of the analog prototypes, with the corner prewarped,
// so that a high- or low-pass gives |H| = Q at its corner, a peak gives
// its full gain at its centre, a high shelf its full gain at Nyquist, and
// a band-pass 0 dB at its centre.
//
// Designing calls the C library (setup, or a control's change at most);
// Process does not.

#include "ProtocodusDSP/Math/Builtins.h"

#include <cmath>

namespace protocodus::dsp::filters {

// Transposed direct form II.
struct Biquad
{
    double b0 = 1.0, b1 = 0.0, b2 = 0.0, a1 = 0.0, a2 = 0.0;
    double z1 = 0.0, z2 = 0.0;

    double Process(double x) noexcept
    {
        const double y = b0 * x + z1;
        z1 = b1 * x - a1 * y + z2;
        z2 = b2 * x - a2 * y;
        return y;
    }

    void Clear() noexcept { z1 = z2 = 0.0; }
};

enum class Shape
{
    HighPass,
    LowPass,
    Peak,      // its gain at the centre, Q its width
    HighShelf, // its gain above the corner, Q its slope
    BandPass,  // 0 dB at the centre
};

// One section as a design: what a fitted curve is written as.
struct Section
{
    Shape shape = Shape::Peak;
    double hertz = 1000.0, q = 0.7071067811865476, decibels = 0.0;
};

// A corner above 0.45 of the rate is designed at 0.45, where the bilinear
// transform still holds a section's shape.
inline Biquad Design(Shape shape, double hertz, double q, double decibels, double sampleRate) noexcept
{
    const double w = math::kTwoPi * math::Min(hertz, 0.45 * sampleRate) / sampleRate;
    const double c = std::cos(w), alpha = std::sin(w) / (2.0 * q), a = std::pow(10.0, decibels / 40.0);
    double b0, b1, b2, a0, a1, a2;
    switch (shape)
    {
    case Shape::HighPass:
        b0 = (1.0 + c) / 2.0;
        b1 = -(1.0 + c);
        b2 = b0;
        a0 = 1.0 + alpha;
        a1 = -2.0 * c;
        a2 = 1.0 - alpha;
        break;
    case Shape::LowPass:
        b0 = (1.0 - c) / 2.0;
        b1 = 1.0 - c;
        b2 = b0;
        a0 = 1.0 + alpha;
        a1 = -2.0 * c;
        a2 = 1.0 - alpha;
        break;
    case Shape::Peak:
        b0 = 1.0 + alpha * a;
        b1 = -2.0 * c;
        b2 = 1.0 - alpha * a;
        a0 = 1.0 + alpha / a;
        a1 = -2.0 * c;
        a2 = 1.0 - alpha / a;
        break;
    case Shape::HighShelf:
    {
        const double r = 2.0 * math::Sqrt(a) * alpha;
        b0 = a * ((a + 1.0) + (a - 1.0) * c + r);
        b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * c);
        b2 = a * ((a + 1.0) + (a - 1.0) * c - r);
        a0 = (a + 1.0) - (a - 1.0) * c + r;
        a1 = 2.0 * ((a - 1.0) - (a + 1.0) * c);
        a2 = (a + 1.0) - (a - 1.0) * c - r;
        break;
    }
    default: // BandPass
        b0 = alpha;
        b1 = 0.0;
        b2 = -alpha;
        a0 = 1.0 + alpha;
        a1 = -2.0 * c;
        a2 = 1.0 - alpha;
    }
    Biquad f;
    f.b0 = b0 / a0;
    f.b1 = b1 / a0;
    f.b2 = b2 / a0;
    f.a1 = a1 / a0;
    f.a2 = a2 / a0;
    return f;
}

inline Biquad Design(const Section& s, double sampleRate) noexcept
{
    return Design(s.shape, s.hertz, s.q, s.decibels, sampleRate);
}

} // namespace protocodus::dsp::filters
