#pragma once

// Rotate a unit phasor by a unit step, then apply one Newton correction
// for drift in its squared magnitude. Both inputs must already be close
// to the unit circle. No trigonometry, division or phase wrapping per tick.

#include "ProtocodusDSP/Math/Simd.h"

namespace protocodus::dsp::oscillators {

template <typename Sample>
struct Quadrature
{
    Sample cosine, sine;
};

inline Quadrature<double> RotateQuadrature(double cosine, double sine, double dc, double ds) noexcept
{
    const double c = cosine * dc - sine * ds;
    const double s = sine * dc + cosine * ds;
    const double norm = 1.5 - 0.5 * (c * c + s * s);
    return { c * norm, s * norm };
}

// Match the scalar expression's multiply-add opportunities. The older
// paired room instead rounded the products before the sums. These choices
// can diverge after many turns, so keep that order available at compile time.
enum class RotationOrder { Scalar, SeparateProducts };

template <RotationOrder Order = RotationOrder::Scalar>
inline Quadrature<math::Double2> RotateQuadrature(math::Double2 cosine, math::Double2 sine,
                                                  math::Double2 dc, math::Double2 ds) noexcept
{
    const auto half = math::Double2::Splat(0.5);
    const auto threeHalf = math::Double2::Splat(1.5);
    if constexpr (Order == RotationOrder::SeparateProducts)
    {
        const auto c = cosine * dc - sine * ds;
        const auto s = sine * dc + cosine * ds;
        const auto norm = threeHalf - half * (c * c + s * s);
        return { c * norm, s * norm };
    }
    else
    {
        const auto c = math::MulAdd(-(sine * ds), cosine, dc);
        const auto s = math::MulAdd(cosine * ds, sine, dc);
        const auto norm = math::MulSub(threeHalf, half, math::MulAdd(s * s, c, c));
        return { c * norm, s * norm };
    }
}

} // namespace protocodus::dsp::oscillators
