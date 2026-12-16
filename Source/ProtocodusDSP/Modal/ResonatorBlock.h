#pragma once

#include "ProtocodusDSP/Math/Simd.h"

namespace protocodus::dsp::modal {

// A transposed DF-II bandpass with numerator (1 - z^-2). The caller
// supplies the already scaled drive, so the same update works for split
// input/output gains and for b0 applied after force accumulation.
//
// MulSub permits the compiler to contract within a single expression.
// Separate keeps the product in its own expression through the lane
// operators. As elsewhere in Simd.h, fast FP modes can still reassociate.
enum class ModeProducts { MulSub, Separate };

struct ModePair
{
    math::Double2 output;
    math::Double2 next;
};

// All four arrays have at least two elements, with disjoint state and
// coefficients. Only ordinary scalar alignment is required.
template <ModeProducts Products = ModeProducts::MulSub>
inline ModePair AdvanceModePair(math::Double2 drive, const double* a1, const double* a2,
                                double* s1, double* s2) noexcept
{
    using math::Double2;
    const auto subtract = [](Double2 base, Double2 a, Double2 y) noexcept
    {
        if constexpr (Products == ModeProducts::Separate)
            return base - a * y;
        else
            return math::MulSub(base, a, y);
    };
    const Double2 y = drive + Double2::Load(s1);
    const Double2 next = subtract(Double2::Load(s2), Double2::Load(a1), y);
    subtract(-drive, Double2::Load(a2), y).Store(s2);
    next.Store(s1);
    return {y, next};
}

struct ModeOutputs4
{
    math::Double2 low;
    math::Double2 high;
};

// Four consecutive modes. Keep the rounded copy of the new s1 for
// next-sample coupling. Radiation uses the current FP64 outputs instead.
template <ModeProducts Products = ModeProducts::MulSub>
inline ModeOutputs4 AdvanceModes4(math::Double2 low, math::Double2 high,
                                  const double* a1, const double* a2,
                                  double* s1, double* s2, float* pull) noexcept
{
    const auto lo = AdvanceModePair<Products>(low, a1, a2, s1, s2);
    const auto hi = AdvanceModePair<Products>(high, a1 + 2, a2 + 2, s1 + 2, s2 + 2);
    math::ToFloat4Clamped(lo.next, hi.next).Store(pull);
    return {lo.output, hi.output};
}

} // namespace protocodus::dsp::modal
