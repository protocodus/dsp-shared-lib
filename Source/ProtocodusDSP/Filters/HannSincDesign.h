#pragma once

// Normalized Hann-windowed sinc fractional-delay FIR tap designer.
//
// Extracted from Maremba (HannSincDesign.h). Designs an even-length linear
// fractional-delay FIR kernel normalized to exact unit DC gain, returning the
// integer part of `delaySamples`.
//
// Header-only C++17, zero <cmath>/<cstring>/<vector>, constexpr constants,
// alignof <= 8, NaN/Inf-sanitized.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"

namespace protocodus::dsp::filters {

// Normalized cardinal sine sin(pi * x) / (pi * x), with Sinc(0) = 1 and
// non-finite arguments sanitized to 0.
[[nodiscard]] inline double NormalizedSinc(double x) noexcept
{
    if (!math::IsFinite(x))
        return 0.0;
    if (math::Abs(x) < 1.0e-12)
        return 1.0;
    const double arg = math::kPi * x;
    return math::Sin(arg) / arg;
}

// Designs `TapCount` (even >= 2) Hann-windowed sinc fractional-delay taps for
// `delaySamples`, normalized to unit DC sum, and returns `FloorToInt(delaySamples)`.
//
// For integer delays (`fraction == 0`), tap `TapCount / 2 - 1` is exact 1 and
// all other taps are exact 0. For non-finite `delaySamples`, falls back to 0.0
// (unit impulse at tap `TapCount / 2 - 1`) and returns 0.
template <int TapCount, typename Sample = float>
inline int DesignHannSincTaps(double delaySamples, Sample* taps) noexcept
{
    static_assert(TapCount >= 2 && (TapCount % 2) == 0,
                  "DesignHannSincTaps requires an even TapCount >= 2");
    if (taps == nullptr)
        return 0;

    constexpr int kCenter = TapCount / 2 - 1;
    if (!math::IsFinite(delaySamples))
    {
        for (int tap = 0; tap < TapCount; ++tap)
            taps[tap] = (tap == kCenter) ? Sample(1) : Sample(0);
        return 0;
    }

    // Clamp away from int32 limits so FloorToInt never overflows.
    const double safeDelay = math::Clamp(delaySamples, -1.0e9, 1.0e9);
    const int integerDelay = math::FloorToInt(safeDelay);
    const double fraction = safeDelay - static_cast<double>(integerDelay);

    if (fraction == 0.0)
    {
        for (int tap = 0; tap < TapCount; ++tap)
            taps[tap] = (tap == kCenter) ? Sample(1) : Sample(0);
        return integerDelay;
    }

    constexpr double kHalfWidth = static_cast<double>(TapCount) * 0.5;
    double sum = 0.0;
    for (int tap = 0; tap < TapCount; ++tap)
    {
        const double offset = static_cast<double>(tap - kCenter);
        const double delta = offset - fraction;
        const double window = 0.5 * (1.0 + math::Cos(math::kPi * delta / kHalfWidth));
        const Sample weight = static_cast<Sample>(NormalizedSinc(delta) * window);
        taps[tap] = weight;
        sum += static_cast<double>(weight);
    }

    if (sum > 0.0)
    {
        for (int tap = 0; tap < TapCount; ++tap)
            taps[tap] = static_cast<Sample>(static_cast<double>(taps[tap]) / sum);
    }
    return integerDelay;
}

} // namespace protocodus::dsp::filters
