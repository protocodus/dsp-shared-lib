#pragma once

// A relaxing hand contact on a folded travelling-wave string. Scatter
// displacement increments so landing on a vibrating string preserves its
// instantaneous shape. The same spatial basis gathers and returns the waves.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"

#include <algorithm>
#include <array>
#include <cstddef>

namespace protocodus::dsp::filters {

struct WaveguideContact
{
    bool active { false }, seeded { false };
    int firstAge { 0 }, secondAge { 0 };
    std::array<float, 4> spatialWeights { 1.0f, 0.0f, 1.0f, 0.0f };
    float firstFraction { 0.0f }, secondFraction { 0.0f };
    float coupling { 0.0f }, memoryGain { 0.0f }, offsetScale { 0.0f };
    float memory { 0.0f };
    int withdrawalSamples { 1 };
    float withdrawalInverseSamples { 1.0f }, withdrawalScale { 1.0f };
    std::array<float, 2> previousIncoming {};

    // Place two disjoint pairs of taps on a power-of-two delay line.
    // The period is the full round trip in samples. The position is a
    // fraction of the speaking length. Starting a contact resets its memory.
    void Begin(std::size_t capacity, float period, float position,
               float strength, int relaxationSamples) noexcept
    {
        *this = WaveguideContact {};
        if (capacity < 16 || capacity > (1u << 24) || (capacity & (capacity - 1)) != 0)
            return;
        const float length = Clamp(period, 8.0f, static_cast<float>(capacity) - 2.0f);
        const float first = Clamp(0.5f * length * Clamp(position, 0.02f, 0.98f),
                                  1.0f, 0.5f * length - 1.0f);
        const float second = length - first;
        firstAge = static_cast<int>(first);
        secondAge = static_cast<int>(second);
        const float a = first - static_cast<float>(firstAge);
        const float b = second - static_cast<float>(secondAge);
        firstFraction = a;
        secondFraction = b;

        // Squared norm two preserves the two-port energy bound when the
        // fractional phases differ. Compensate strength for normalization.
        const float power = 0.5f * ((1.0f - a) * (1.0f - a) + a * a
                                 + (1.0f - b) * (1.0f - b) + b * b);
        const float scale = 1.0f / math::Sqrt(power);
        spatialWeights = { (1.0f - a) * scale, a * scale,
                           (1.0f - b) * scale, b * scale };
        configure(Clamp(strength, 0.0f, 0.22f) * power, relaxationSamples);
    }

    // Retune a held contact without throwing away its stored velocity.
    void configure(float strength, int relaxationSamples) noexcept
    {
        withdrawalSamples = std::max(1, relaxationSamples);
        const double r = Clamp(strength, 0.0f, 0.22f);
        const double c = -math::Exp(-1.0 / withdrawalSamples);
        coupling = static_cast<float>(math::Sqrt(r * (1.0 - c * c)));
        memoryGain = static_cast<float>(-c);
        offsetScale = static_cast<float>(0.5 * math::Sqrt(r * (1.0 - c) / (1.0 + c)));
        withdrawalInverseSamples = 1.0f / static_cast<float>(withdrawalSamples);
        withdrawalScale = 1.0f;
        active = r > 0.0;
    }

    // Smoothly reach zero offset on the final sample before release.
    void withdraw(int remainingSamples) noexcept
    {
        const float x = std::min(1.0f, static_cast<float>(std::max(1, remainingSamples) - 1)
                                * withdrawalInverseSamples);
        withdrawalScale = x * x * (3.0f - 2.0f * x);
    }

    void scatter(float& first, float& second) noexcept
    {
        if (!seeded)
        {
            previousIncoming = { first, second };
            seeded = true;
            return;
        }
        // The folded nut reflection reverses the second wave. In the
        // velocity-difference and memory coordinates the fixed contact has
        // eigenvalues 1 and -r-(1-r)c, both bounded by one. Moving the hand
        // can also do work through its change of offset.
        const float incomingFirst = first - previousIncoming[0];
        const float incomingSecond = second - previousIncoming[1];
        memory = (coupling * withdrawalScale) * (incomingFirst - incomingSecond)
               + memoryGain * memory;
        previousIncoming = { first, second };
        const float offset = (offsetScale * withdrawalScale) * memory;
        first -= offset;
        second += offset;
    }

    // writeIndex addresses the next write, not the newest sample.
    template <class History>
    void Apply(History& delay, int writeIndex) noexcept
    {
        if (!active)
            return;
        const std::size_t mask = delay.size() - 1;
        const auto newest = static_cast<std::size_t>(writeIndex) - 1;
        const auto a = newest - static_cast<std::size_t>(firstAge);
        const auto b = newest - static_cast<std::size_t>(secondAge);
        auto& first = delay[a & mask];
        auto& firstNext = delay[(a - 1) & mask];
        auto& second = delay[b & mask];
        auto& secondNext = delay[(b - 1) & mask];

        const auto& w = spatialWeights;
        float x = w[0] * first + w[1] * firstNext;
        float y = w[2] * second + w[3] * secondNext;
        const float oldX = x, oldY = y;
        scatter(x, y);
        // Preserve the displacement rounding of both returning ports.
        const float dx = x - oldX, dy = y - oldY;
        first += w[0] * dx;
        firstNext += w[1] * dx;
        second += w[2] * dy;
        secondNext += w[3] * dy;
    }

private:
    static float Clamp(float x, float lo, float hi) noexcept
    {
        return math::IsFinite(x) ? std::clamp(x, lo, hi) : lo;
    }
};

} // namespace protocodus::dsp::filters
