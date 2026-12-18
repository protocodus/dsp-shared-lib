#pragma once

#include "ProtocodusDSP/Math/FastMath.h"
#include <array>
#include <cstddef>

namespace protocodus::dsp::pickups
{
// A field shared by every sensing point. Each (string, coil) pair has its
// own integrated velocities, owned by the caller so that plucks can add
// a static deflection and a disconnected coil can be reset independently.
class MagneticPickup
{
public:
    // Reported: Novak et al., "Experimental study of guitar pickup
    // nonlinearity", DAFx-18, Eq. 6. The equivalent length and radius
    // describe the measured SSL-5. Its slope is normalized at a reference
    // gap, leaving absolute sensitivity and pole balance to the caller.
    static double FluxSlope(double gapMetres) noexcept
    {
        constexpr double length = 0.01298, radius = 0.00277;
        const auto term = [](double x) {
            const double base = radius * radius + x * x;
            return (x * x + 3.0 * radius * radius) / (3.0 * base * math::Cbrt(base));
        };
        return term(gapMetres + length) - term(gapMetres);
    }

    // One table spans 256 intervals. The caller chooses their width and
    // supplies the rate at which the string moves, including oversampling.
    // A positive leak prevents DC drift. Invalid settings leave the
    // sensor silent with no memory of the preceding sample. Clear both
    // histories at each sensing point when changing the processing rate.
    void Prepare(double sampleRate, double referenceGapMetres, double stepMetres,
                 double leakHz, double displacementScale, float inPlaneWeight) noexcept
    {
        const double reference = FluxSlope(referenceGapMetres);
        if (!(sampleRate > 0.0 && referenceGapMetres > 0.0 && stepMetres > 0.0
              && leakHz > 0.0 && 2.0 * math::kPi * leakHz < sampleRate
              && math::IsFinite(sampleRate) && math::IsFinite(stepMetres)
              && math::IsFinite(displacementScale) && math::IsFinite(inPlaneWeight)
              && math::IsFinite(reference) && reference < 0.0))
        {
            *this = {};
            return;
        }

        for (std::size_t i = 0; i < table.size(); ++i)
            table[i] = static_cast<float>(FluxSlope(static_cast<double>(i) * stepMetres) / reference);
        leak = static_cast<float>(1.0 - 2.0 * math::kPi * leakHz / sampleRate);
        steps = static_cast<float>(displacementScale / (sampleRate * stepMetres));
        inPlane = inPlaneWeight;
        if (!(leak >= 0.0f && leak < 1.0f && math::IsFinite(steps)
              && math::IsFinite(table.front()) && math::IsFinite(table.back())))
            *this = {};
    }

    // Both velocity (m/s) and displacement use the same fixed axis.
    // The bend offset is a quasi-static gap estimate in table steps.
    // Pass the running coil sum to preserve the original multiply-add.
    float Process(float velocity, float alongTop, float gapSteps, float bendOffsetSteps,
                  float coupling, float& swing, float& swingTop, float sum = 0.0f) const noexcept
    {
        if (!math::IsFinite(velocity))
            velocity = 0.0f;
        if (!math::IsFinite(alongTop))
            alongTop = 0.0f;
        if (!math::IsFinite(swing))
            swing = 0.0f;
        if (!math::IsFinite(swingTop))
            swingTop = 0.0f;
        swing = swing * leak + velocity;
        swingTop = swingTop * leak + alongTop;
        if (!math::IsFinite(swing))
            swing = 0.0f;
        if (!math::IsFinite(swingTop))
            swingTop = 0.0f;
        const float dy = steps * swing;
        const float dx = steps * swingTop;
        float d = gapSteps - dy - inPlane * dx + bendOffsetSteps;
        // Clamp before integer conversion, including a non-finite gap.
        // Leave the last interpolation pair addressable at the upper edge.
        constexpr float last = static_cast<float>(tableSize) - 1.001f;
        d = !(d >= 0.0f) ? 0.0f : (d > last ? last : d);
        const auto i = static_cast<std::size_t>(static_cast<int>(d));
        const float t = d - static_cast<float>(i);
        const float slope = table[i] + t * (table[i + 1] - table[i]);
        const float safeCoupling = math::IsFinite(coupling) ? coupling : 0.0f;
        const float safeSum = math::IsFinite(sum) ? sum : 0.0f;
        return safeSum + safeCoupling * slope * (velocity + inPlane * alongTop);
    }

    // Fast path for callers (such as StratEngine) that supply finite inputs
    // and check accumulated output finiteness at the coil sum boundary.
    float ProcessTrusted(float velocity, float alongTop, float gapSteps, float bendOffsetSteps,
                         float coupling, float& swing, float& swingTop, float sum = 0.0f) const noexcept
    {
        swing = swing * leak + velocity;
        swingTop = swingTop * leak + alongTop;
        const float dy = steps * swing;
        const float dx = steps * swingTop;
        float d = gapSteps - dy - inPlane * dx + bendOffsetSteps;
        constexpr float last = static_cast<float>(tableSize) - 1.001f;
        d = !(d >= 0.0f) ? 0.0f : (d > last ? last : d);
        const auto i = static_cast<std::size_t>(static_cast<int>(d));
        const float t = d - static_cast<float>(i);
        const float slope = table[i] + t * (table[i + 1] - table[i]);
        return sum + coupling * slope * (velocity + inPlane * alongTop);
    }

private:
    static constexpr std::size_t tableSize = 257;
    std::array<float, tableSize> table {};
    float leak = 0.0f, steps = 0.0f, inPlane = 0.0f;
};
} // namespace protocodus::dsp::pickups
