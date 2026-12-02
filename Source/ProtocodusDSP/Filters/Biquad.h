#pragma once

// A second-order section and R. Bristow-Johnson's cookbook designs
// ("Cookbook formulae for audio EQ biquad filter coefficients"): the
// bilinear transform of the analog prototypes, with the corner prewarped,
// so that a high- or low-pass gives |H| = Q at its corner, a peak gives
// its full gain at its centre, a high shelf its full gain at Nyquist, and
// a band-pass 0 dB at its centre.
//
// Designing uses FastMath (no libm calls even at control rate);
// Process does not.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"

namespace protocodus::dsp::filters {

// Transposed direct form II.
struct Biquad
{
    double b0 = 1.0, b1 = 0.0, b2 = 0.0, a1 = 0.0, a2 = 0.0;
    double z1 = 0.0, z2 = 0.0;

    double Process(double x) noexcept
    {
        const double y = b0 * x + z1;
        z1 = math::FlushDenormal((b1 * x + z2) - a1 * y);
        z2 = math::FlushDenormal(b2 * x - a2 * y);
        return y;
    }

    void FlushDenormals() noexcept
    {
        if (math::Abs(z1) < 1.0e-100)
            z1 = 0.0;
        if (math::Abs(z2) < 1.0e-100)
            z2 = 0.0;
    }

    void Clear() noexcept { z1 = z2 = 0.0; }
};

// Two biquads stepped together in Double2 (alignof 8, Rack-safe).
struct BiquadPair
{
    math::Double2 b0 = math::Double2::Splat(1.0);
    math::Double2 b1 = math::Double2::Splat(0.0);
    math::Double2 b2 = math::Double2::Splat(0.0);
    math::Double2 a1 = math::Double2::Splat(0.0);
    math::Double2 a2 = math::Double2::Splat(0.0);
    math::Double2 z1 = math::Double2::Splat(0.0);
    math::Double2 z2 = math::Double2::Splat(0.0);

    void Set(int lane, const Biquad& f) noexcept
    {
        b0.v[lane] = f.b0;
        b1.v[lane] = f.b1;
        b2.v[lane] = f.b2;
        a1.v[lane] = f.a1;
        a2.v[lane] = f.a2;
    }

    math::Double2 Process(math::Double2 x) noexcept
    {
        const math::Double2 y = math::MulAdd(z1, b0, x);
        z1 = math::FlushDenormal(math::MulSub(math::MulAdd(z2, b1, x), a1, y));
        z2 = math::FlushDenormal(math::MulSub(b2 * x, a2, y));
        return y;
    }

    void FlushDenormals() noexcept
    {
        for (int lane = 0; lane < 2; ++lane)
        {
            if (math::Abs(z1.v[lane]) < 1.0e-100)
                z1.v[lane] = 0.0;
            if (math::Abs(z2.v[lane]) < 1.0e-100)
                z2.v[lane] = 0.0;
        }
    }

    void Clear() noexcept
    {
        z1 = math::Double2::Splat(0.0);
        z2 = math::Double2::Splat(0.0);
    }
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
    if ((shape == Shape::Peak || shape == Shape::HighShelf) && decibels == 0.0)
        return {};
    const double w = math::kTwoPi * math::Min(hertz, 0.45 * sampleRate) / sampleRate;
    double s = 0.0, c = 0.0;
    math::SinCos(w, s, c);
    const double alpha = s / (2.0 * q);
    double b0, b1, b2, a0, a1, a2;
    switch (shape)
    {
    case Shape::HighPass:
        b0 = (1.0 + c) * 0.5;
        b1 = -(1.0 + c);
        b2 = b0;
        a0 = 1.0 + alpha;
        a1 = -2.0 * c;
        a2 = 1.0 - alpha;
        break;
    case Shape::LowPass:
        b0 = (1.0 - c) * 0.5;
        b1 = 1.0 - c;
        b2 = b0;
        a0 = 1.0 + alpha;
        a1 = -2.0 * c;
        a2 = 1.0 - alpha;
        break;
    case Shape::Peak:
    {
        const double a = math::Exp2(decibels * 0.08304820237218405870); // log2(10) / 40
        b0 = 1.0 + alpha * a;
        b1 = -2.0 * c;
        b2 = 1.0 - alpha * a;
        a0 = 1.0 + alpha / a;
        a1 = -2.0 * c;
        a2 = 1.0 - alpha / a;
        break;
    }
    case Shape::HighShelf:
    {
        const double a = math::Exp2(decibels * 0.08304820237218405870); // log2(10) / 40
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
    const double invA0 = 1.0 / a0;
    f.b0 = b0 * invA0;
    f.b1 = b1 * invA0;
    f.b2 = b2 * invA0;
    f.a1 = a1 * invA0;
    f.a2 = a2 * invA0;
    return f;
}

inline Biquad Design(const Section& s, double sampleRate) noexcept
{
    return Design(s.shape, s.hertz, s.q, s.decibels, sampleRate);
}

} // namespace protocodus::dsp::filters
