#pragma once

// The Wright omega function omega(v): the unique y > 0 solving y + ln(y) = v.
//
// In circuit modelling this gives the exact current of a series resistor and
// ideal exponential junction (Shockley diode) without ever exponentiating the
// applied voltage.
//
// Newton's method in double precision: from y0 = exp(v) (v <= 1) or
// y0 = v - ln(v) (v > 1), the first step lands at or below the root and every
// later step climbs monotonically toward it, staying strictly in y > 0.
// Quadratic convergence reaches relative accuracy <= 1e-15 well within 12
// iterations. Below v ~= -708.39, exp(v) underflows to 0, which is the root
// to double precision, avoiding ln(0) -> NaN.
//
// Ported from YouKnow's YouKnowWrightOmega.h.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"

namespace protocodus::dsp::math {

[[nodiscard]] inline double WrightOmega(double v) noexcept
{
    if (v != v)
        return v;
    if (!IsFinite(v))
        return v > 0.0 ? v : 0.0;

    double y = v > 1.0 ? v - Log(v) : Exp(v);
    if (y == 0.0)
        return 0.0;

    for (int iteration = 0; iteration < 12; ++iteration)
    {
        // Rewrite y / (y + 1) as 1 / (1 + 1/y) for large y so huge v (up to
        // DBL_MAX) never overflows the numerator or y + 1.
        const double factor = y > 1.0 ? 1.0 / (1.0 + 1.0 / y) : y / (y + 1.0);
        const double delta = (y + Log(y) - v) * factor;
        y -= delta;
        if (Abs(delta) <= 1.0e-15 * y)
            break;
    }
    return y;
}

} // namespace protocodus::dsp::math
