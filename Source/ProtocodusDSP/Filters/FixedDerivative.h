#pragma once

#include "ProtocodusDSP/Filters/DelayLine.h"
#include "ProtocodusDSP/Math/Builtins.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace protocodus::dsp::filters {

// Finite difference over a fixed reference period. Pass the sample rate
// divided by the reference rate as delaySamples. The output is the change
// over that period, with linear interpolation for fractional delays.
// The smallest supported delay is 0.1 sample, also used for nonfinite delays.
template <unsigned MaxDelaySamples>
struct FixedDerivative
{
    static_assert(MaxDelaySamples >= 2 && (MaxDelaySamples & (MaxDelaySamples - 1)) == 0,
                  "MaxDelaySamples must be a power of two >= 2");

    // Include the current sample and both interpolation taps at maximum delay.
    static constexpr unsigned historyMask = 2 * MaxDelaySamples - 1;
    static_assert(historyMask + 1 > MaxDelaySamples, "Delay history length overflows unsigned");
    std::array<float, historyMask + 1> history {};
    int index = 0;
    float fillValue = 0.0f;
    unsigned filled = 0;
    std::uint32_t geometryRateBits = 0;
    int geometryWhole = 0;
    float geometryFraction = 0.0f;
    bool geometryValid = false;

    // O(1) audio-thread-safe reset: logically fills history with `value` via a
    // horizon counter, bit-equivalent to physically filling the ring.
    void Reset(float value = 0.0f) noexcept
    {
        // Only the signal history changes. The delay geometry is still valid.
        fillValue = value;
        filled = 0;
        index = 0;
    }

    // Setup-time O(N) physical fill.
    void Clear(float value = 0.0f) noexcept
    {
        history.fill(value);
        Reset(value);
    }

#if defined(_MSC_VER)
    __forceinline
#elif defined(__clang__) || defined(__GNUC__)
    __attribute__((always_inline))
#endif
    float Process(float input, float delaySamples) noexcept
    {
        history[static_cast<std::size_t>(index)] = input;
        const auto bits = math::BitsOf(delaySamples);
        if (!geometryValid || bits != geometryRateBits)
        {
            const float delay = math::IsFinite(delaySamples)
                ? math::Clamp(delaySamples, 0.1f, static_cast<float>(MaxDelaySamples)) : 0.1f;
            geometryWhole = static_cast<int>(delay);
            geometryFraction = delay - static_cast<float>(geometryWhole);
            geometryRateBits = bits;
            geometryValid = true;
        }
        const float delayed = InterpolateLinear(Past(geometryWhole), Past(geometryWhole + 1),
                                                geometryFraction);
        index = static_cast<int>((static_cast<unsigned>(index) + 1) & historyMask);
        if (filled <= historyMask)
            ++filled;
        return input - delayed;
    }

    // A release changes the signal's level without adding motion. At one
    // sample of delay the current difference is zero apart from rounding.
    float ProcessAcrossRelease(float input, float delaySamples) noexcept
    {
        ShiftHistory(input - Past(1));
        return Process(input, delaySamples);
    }

    // A step changes the baseline while motion continues. Extrapolate the
    // last slope so that the level jump contributes no impulse to the output.
    float ProcessAcrossStep(float input, float delaySamples) noexcept
    {
        const float extrapolated = 2.0f * Past(1) - Past(2);
        ShiftHistory(input - extrapolated);
        return Process(input, delaySamples);
    }

private:
    float Past(int samplesAgo) const noexcept
    {
        if (static_cast<unsigned>(samplesAgo) > filled)
            return fillValue;
        return history[(static_cast<unsigned>(index) - static_cast<unsigned>(samplesAgo)) & historyMask];
    }

    void ShiftHistory(float shift) noexcept
    {
        fillValue += shift;
        for (unsigned k = 1; k <= filled; ++k)
            history[(static_cast<unsigned>(index) - k) & historyMask] += shift;
    }
};

} // namespace protocodus::dsp::filters
