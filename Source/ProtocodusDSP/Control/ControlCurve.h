#pragma once

// Normalized 0..1 <-> physical unit parameter curve mappings shared across
// front ends and engines (Linear, Log, Stepped, and cubic-rational Sigmoid).
// Header-only, libm/vector/cstring-free, no load-time globals, alignof <= 8.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"

namespace protocodus::dsp::control {

enum class ControlCurve
{
    Linear = 0,
    Log,
    Stepped,
    Sigmoid
};

struct ControlRange
{
    double min = 0.0;
    double max = 1.0;
    double initial = 0.0;
    int steps = 0; // > 0 for ControlCurve::Stepped (values min .. min + steps - 1)
    ControlCurve curve = ControlCurve::Linear;
};

// Cubic rational S-curve on [0, 1] with exact endpoints (0 -> 0, 0.5 -> 0.5, 1 -> 1)
// and zero slope at both ends for fine adjustment near 0 and 1.
inline double Sigmoid(double n) noexcept
{
    const double t = math::Clamp(n, 0.0, 1.0);
    const double a = t * t * t;
    const double om = 1.0 - t;
    const double b = om * om * om;
    return a / (a + b);
}

// Exact inverse of Sigmoid on [0, 1] via 52-step bisection.
inline double InverseSigmoid(double value) noexcept
{
    if (!(value > 0.0))
        return 0.0;
    if (value >= 1.0)
        return 1.0;
    double low = 0.0;
    double high = 1.0;
    for (int i = 0; i < 52; ++i)
    {
        const double mid = 0.5 * (low + high);
        if (Sigmoid(mid) < value)
            low = mid;
        else
            high = mid;
    }
    return 0.5 * (low + high);
}

// Physical value at normalized position `normalized` in [0, 1].
inline double FromNormalized(ControlCurve curve, double min, double max,
                             int steps, double normalized) noexcept
{
    const double n = math::IsFinite(normalized) ? math::Clamp(normalized, 0.0, 1.0) : 0.0;
    switch (curve)
    {
        case ControlCurve::Stepped:
        {
            if (steps <= 1)
                return min;
            return min + math::Floor(n * static_cast<double>(steps - 1) + 0.5);
        }
        case ControlCurve::Log:
        {
            if (min > 0.0 && max > 0.0)
                return min * math::Pow(max / min, n);
            return min + (max - min) * n;
        }
        case ControlCurve::Sigmoid:
            return min + (max - min) * Sigmoid(n);
        case ControlCurve::Linear:
        default:
            return min + (max - min) * n;
    }
}

inline double FromNormalized(const ControlRange& range, double normalized) noexcept
{
    return FromNormalized(range.curve, range.min, range.max, range.steps, normalized);
}

// Normalized position in [0, 1] for a physical value.
inline double ToNormalized(ControlCurve curve, double min, double max,
                           int steps, double value, double initial = 0.0) noexcept
{
    const double lo = math::Min(min, max);
    const double hi = math::Max(min, max);
    const double fallback = math::Clamp(initial, lo, hi);
    const double v = math::IsFinite(value) ? math::Clamp(value, lo, hi) : fallback;

    if (curve == ControlCurve::Stepped && steps > 1)
    {
        const double clampedStep = math::Clamp(math::Floor((v - min) + 0.5), 0.0, static_cast<double>(steps - 1));
        return clampedStep / static_cast<double>(steps - 1);
    }

    const double span = max - min;
    if (span == 0.0)
        return 0.0;

    if (curve == ControlCurve::Log && min > 0.0 && max > 0.0)
        return math::Clamp(math::Log(v / min) / math::Log(max / min), 0.0, 1.0);

    if (curve == ControlCurve::Sigmoid)
        return InverseSigmoid((v - min) / span);

    return math::Clamp((v - min) / span, 0.0, 1.0);
}

inline double ToNormalized(const ControlRange& range, double value) noexcept
{
    return ToNormalized(range.curve, range.min, range.max, range.steps, value, range.initial);
}

} // namespace protocodus::dsp::control
