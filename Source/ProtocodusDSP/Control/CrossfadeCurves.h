#pragma once

// Symmetrical, C1-monotone-interpolated, and shaped crossfade curve laws.
//
// Provides canonical crossfade laws (Shaped exponential/logarithmic, Linear,
// EqualPower, RaisedCosine, PowerS, DjPlateau), skew and tension warps,
// constant-power / constant-gain / blended normalization, sigmoid blending,
// and Fritsch-Carlson monotone piecewise cubic Hermite (PCHIP) morphing across
// the 5 ordered symmetrical curves.
//
// Extracted from Remix 2.0 (CrossfadeCurves.h). Header-only C++17, zero
// <cmath>/<cstring>/<vector>, constexpr constants, alignof <= 8.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"

#include <array>
#include <cstddef>

namespace protocodus::dsp::control {

struct CrossfadeGains
{
    double a = 1.0;
    double b = 0.0;
};

enum class CrossfadeMixMode : int
{
    Normal = 0,
    ConstantPower = 1,
    ConstantGain = 2
};

enum class CrossfadeCurveType : int
{
    Shaped = 0,       // Continuous exponential/linear/logarithmic curve
    Linear = 1,       // Straight line: t
    EqualPower = 2,   // Quarter-sine: sin(pi * t / 2), gA^2 + gB^2 = 1
    RaisedCosine = 3, // Hann S-curve: 0.5 * (1 - cos(pi * t)), gA + gB = 1
    PowerS = 4,       // Quintic-sine: sin(pi/2 * quintic(t)), C^2 zero-slope ends & gA^2 + gB^2 = 1
    DjPlateau = 5     // DJ overlap plateau: rises via C^2 S-curve to middle then holds at 1
};

inline constexpr std::size_t kCrossfadeCurveTypeCount = 6;
inline constexpr std::size_t kCrossfadeSelectableCurveCount = 5;

// Ordered curves for Fritsch-Carlson monotone piecewise cubic Hermite interpolation.
inline constexpr std::array<CrossfadeCurveType, kCrossfadeSelectableCurveCount> kCrossfadeMorphOrder {{
    CrossfadeCurveType::Linear,
    CrossfadeCurveType::EqualPower,
    CrossfadeCurveType::PowerS,
    CrossfadeCurveType::RaisedCosine,
    CrossfadeCurveType::DjPlateau
}};

// Sensitivity near linear matches the 1.2.0 curve while a cubic extension gives
// steeper extremes (centre gains 95.26% / 4.74% in Normal mode).
inline constexpr double kCrossfadeShapeRange = 6.0;
// Full skew moves the equal-gain crossover point to 25% or 75%: ln(3).
inline constexpr double kCrossfadeSkewRange = 1.09861228866810969140;

namespace detail {

[[nodiscard]] inline double BoundedFinite(double value, double low, double high, double fallback) noexcept
{
    if (!math::IsFinite(value))
        return fallback;
    return math::Clamp(value, low, high);
}

[[nodiscard]] constexpr double Smoothstep3(double t) noexcept
{
    return t * t * (3.0 - 2.0 * t);
}

[[nodiscard]] constexpr double Smoothstep5(double t) noexcept
{
    return t * t * t * (10.0 + t * (-15.0 + 6.0 * t));
}

} // namespace detail

// Maps shape in [-1, 1] to the exponential law exponent in [-kCrossfadeShapeRange, +kCrossfadeShapeRange].
[[nodiscard]] inline double CrossfadeShapeExponent(double shape) noexcept
{
    constexpr double kCentreSlope = 1.76274717403908605046;
    const double s = detail::BoundedFinite(shape, -1.0, 1.0, 1.0);
    return kCentreSlope * s + (kCrossfadeShapeRange - kCentreSlope) * s * s * s;
}

// Skew warp: maps crossfade position x in [0, 1] to warped (tA, tB) in [0, 1].
// When skew is disabled or zero, returns exact {1 - x, x} with zero roundoff.
[[nodiscard]] inline CrossfadeGains ApplySkewWarp(double x, double skew, bool skewEnabled = true) noexcept
{
    const double pos = detail::BoundedFinite(x, 0.0, 1.0, 0.0);
    if (pos <= 0.0)
        return { 1.0, 0.0 };
    if (pos >= 1.0)
        return { 0.0, 1.0 };
    const double sk = skewEnabled ? detail::BoundedFinite(skew, -1.0, 1.0, 0.0) : 0.0;
    if (sk == 0.0)
        return { 1.0 - pos, pos };
    const double r = math::Exp(-kCrossfadeSkewRange * sk);
    const double heldA = r * (1.0 - pos);
    const double total = pos + heldA;
    return { heldA / total, pos / total };
}

// Evaluates one canonical symmetrical curve primitive for single-source travel t in [0, 1].
// Every curve satisfies f(0) = 0, f(1) = 1, and monotonic non-decreasing travel.
[[nodiscard]] inline double SymmetricalCrossfadeCurve(CrossfadeCurveType type, double t) noexcept
{
    const double u = detail::BoundedFinite(t, 0.0, 1.0, 0.0);
    if (u <= 0.0)
        return 0.0;
    if (u >= 1.0)
        return 1.0;
    switch (type)
    {
        case CrossfadeCurveType::Linear:
            return u;
        case CrossfadeCurveType::EqualPower:
            return math::Sin(math::kHalfPi * u);
        case CrossfadeCurveType::RaisedCosine:
            return 0.5 * (1.0 - math::Cos(math::kPi * u));
        case CrossfadeCurveType::PowerS:
            return math::Sin(math::kHalfPi * detail::Smoothstep5(u));
        case CrossfadeCurveType::DjPlateau:
            return u >= 0.5 ? 1.0 : detail::Smoothstep5(2.0 * u);
        case CrossfadeCurveType::Shaped:
        default:
            return u;
    }
}

// Symmetric continuous tension warp: tension in [-1, 1], 0 is exact identity.
// Preserves endpoints {0, 1} and strict monotonicity.
[[nodiscard]] inline double ApplyTension(double y, double tension) noexcept
{
    const double v = detail::BoundedFinite(y, 0.0, 1.0, 0.0);
    if (v <= 0.0)
        return 0.0;
    if (v >= 1.0)
        return 1.0;
    const double t = detail::BoundedFinite(tension, -1.0, 1.0, 0.0);
    const double k = 3.5 * t;
    if (math::Abs(k) < 1.0e-12)
        return v;
    return math::Expm1(-k * v) / math::Expm1(-k);
}

// Fritsch-Carlson monotone piecewise cubic Hermite interpolation (PCHIP) across
// the 5 ordered symmetrical curves for morphPos in [0, 4]. Zero overshoot,
// C1 smooth in morphPos, exact anchor matching at integer indices, exact symmetry.
[[nodiscard]] inline double InterpolateMorphCurve(double morphPos, double t, double tension = 0.0) noexcept
{
    const double tv = detail::BoundedFinite(t, 0.0, 1.0, 0.0);
    if (tv <= 0.0)
        return 0.0;
    if (tv >= 1.0)
        return 1.0;
    const double mPos = detail::BoundedFinite(
        morphPos, 0.0, static_cast<double>(kCrossfadeSelectableCurveCount - 1), 2.0);
    const int lo = math::FloorToInt(mPos);
    if (lo >= static_cast<int>(kCrossfadeSelectableCurveCount - 1))
        return ApplyTension(SymmetricalCrossfadeCurve(kCrossfadeMorphOrder[kCrossfadeSelectableCurveCount - 1], tv), tension);
    const double u = mPos - static_cast<double>(lo);
    if (u == 0.0)
        return ApplyTension(SymmetricalCrossfadeCurve(kCrossfadeMorphOrder[static_cast<std::size_t>(lo)], tv), tension);

    std::array<double, kCrossfadeSelectableCurveCount> y {};
    for (std::size_t i = 0; i < kCrossfadeSelectableCurveCount; ++i)
        y[i] = ApplyTension(SymmetricalCrossfadeCurve(kCrossfadeMorphOrder[i], tv), tension);

    constexpr std::size_t kN = kCrossfadeSelectableCurveCount;
    std::array<double, kN - 1> d {};
    for (std::size_t i = 0; i < kN - 1; ++i)
        d[i] = y[i + 1] - y[i];

    std::array<double, kN> m {};
    for (std::size_t i = 1; i < kN - 1; ++i)
    {
        if (d[i - 1] * d[i] > 0.0)
        {
            // Standard PCHIP harmonic mean (uniform unit knot spacing h_i = h_{i-1} = 1).
            const double denom = d[i - 1] + d[i];
            m[i] = denom != 0.0 ? (2.0 * d[i - 1] * d[i]) / denom : 0.0;
        }
        else
        {
            m[i] = 0.0;
        }
    }
    const auto edgeSlope = [](double d0, double d1) noexcept {
        const double s = 1.5 * d0 - 0.5 * d1;
        if (s * d0 <= 0.0)
            return 0.0;
        if ((d0 * d1 <= 0.0) && (math::Abs(s) > 3.0 * math::Abs(d0)))
            return 3.0 * d0;
        return s;
    };
    m[0] = edgeSlope(d[0], d[1]);
    m[kN - 1] = edgeSlope(d[kN - 2], d[kN - 3]);

    const std::size_t idx = static_cast<std::size_t>(lo);
    const double u2 = u * u;
    const double u3 = u2 * u;
    const double h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
    const double h10 = u3 - 2.0 * u2 + u;
    const double h01 = -2.0 * u3 + 3.0 * u2;
    const double h11 = u3 - u2;
    const double val = h00 * y[idx] + h10 * m[idx] + h01 * y[idx + 1] + h11 * m[idx + 1];
    return math::Clamp(val, 0.0, 1.0);
}

// Normalization shared by all curve families, supporting smooth mode glides.
// Weights are clamped non-negative and normalized when powerWeight + gainWeight > 1.
[[nodiscard]] inline CrossfadeGains NormalizeCrossfadeGains(CrossfadeGains raw,
                                                            double powerWeight,
                                                            double gainWeight) noexcept
{
    const double rawA = detail::BoundedFinite(raw.a, 0.0, 1.0e6, 0.0);
    const double rawB = detail::BoundedFinite(raw.b, 0.0, 1.0e6, 0.0);
    double pw = detail::BoundedFinite(powerWeight, 0.0, 1.0, 0.0);
    double gw = detail::BoundedFinite(gainWeight, 0.0, 1.0, 0.0);
    if (pw == 0.0 && gw == 0.0)
        return { rawA, rawB };
    const double total = pw + gw;
    if (total > 1.0)
    {
        pw /= total;
        gw /= total;
    }
    const double norm2 = math::Sqrt(rawA * rawA + rawB * rawB);
    const double norm1 = rawA + rawB;
    const double pTerm = norm2 > 1.0e-30 ? pw / norm2 : 0.0;
    const double gTerm = norm1 > 1.0e-30 ? gw / norm1 : 0.0;
    const double scale = (1.0 - pw - gw) + pTerm + gTerm;
    return { rawA * scale, rawB * scale };
}

// Single-travel shaped exponential law raw gains for CrossfadeCurveType::Shaped.
[[nodiscard]] inline CrossfadeGains ShapedCrossfadeRaw(CrossfadeGains travel,
                                                       double exponent,
                                                       double normalizer) noexcept
{
    if (!math::IsFinite(exponent) || exponent == 0.0 || !math::IsFinite(normalizer) || normalizer == 0.0)
        return travel;
    return {
        math::Expm1(-exponent * travel.a) / normalizer,
        math::Expm1(-exponent * travel.b) / normalizer
    };
}

// Blend pre-normalization raw gains toward a cubic smoothstep curve.
[[nodiscard]] inline CrossfadeGains ApplySigmoidBlend(CrossfadeGains raw,
                                                      CrossfadeGains travel,
                                                      double sigmoid) noexcept
{
    const double s = detail::BoundedFinite(sigmoid, 0.0, 1.0, 0.0);
    if (s <= 0.0)
        return raw;
    return {
        (1.0 - s) * raw.a + s * detail::Smoothstep3(travel.a),
        (1.0 - s) * raw.b + s * detail::Smoothstep3(travel.b)
    };
}

// Classic continuous shaped crossfade curve (position in [0, 1], shape/skew in [-1, 1]).
[[nodiscard]] inline CrossfadeGains EvaluateShapedCrossfade(double position,
                                                            double shape,
                                                            double skew,
                                                            CrossfadeMixMode mode = CrossfadeMixMode::Normal,
                                                            double sigmoid = 0.0) noexcept
{
    const double x = detail::BoundedFinite(position, 0.0, 1.0, 0.0);
    if (x <= 0.0)
        return { 1.0, 0.0 };
    if (x >= 1.0)
        return { 0.0, 1.0 };
    const CrossfadeGains travel = ApplySkewWarp(x, skew, true);
    const double exponent = CrossfadeShapeExponent(shape);
    const double norm = exponent == 0.0 ? 0.0 : math::Expm1(-exponent);
    const CrossfadeGains shaped = ShapedCrossfadeRaw(travel, exponent, norm);
    const CrossfadeGains morphed = ApplySigmoidBlend(shaped, travel, detail::BoundedFinite(sigmoid, 0.0, 1.0, 0.0));
    return NormalizeCrossfadeGains(morphed,
                                   mode == CrossfadeMixMode::ConstantPower ? 1.0 : 0.0,
                                   mode == CrossfadeMixMode::ConstantGain ? 1.0 : 0.0);
}

// Full crossfade evaluator supporting discrete symmetrical CrossfadeCurveType,
// continuous PCHIP morph (curveMorph in [0..4], pass < 0 to select curveType),
// tension/shape, optional skew, sigmoid blend, and constant-power/gain normalization.
[[nodiscard]] inline CrossfadeGains EvaluateCrossfade(double position,
                                                      CrossfadeCurveType curveType,
                                                      double curveMorph,
                                                      double shape,
                                                      double skew,
                                                      bool skewEnabled,
                                                      CrossfadeMixMode mode = CrossfadeMixMode::Normal,
                                                      double sigmoid = 0.0) noexcept
{
    const double x = detail::BoundedFinite(position, 0.0, 1.0, 0.0);
    if (x <= 0.0)
        return { 1.0, 0.0 };
    if (x >= 1.0)
        return { 0.0, 1.0 };
    const CrossfadeGains travel = ApplySkewWarp(x, skew, skewEnabled);
    CrossfadeGains raw {};
    if (math::IsFinite(curveMorph) && curveMorph >= 0.0)
    {
        raw = {
            InterpolateMorphCurve(curveMorph, travel.a, shape),
            InterpolateMorphCurve(curveMorph, travel.b, shape)
        };
    }
    else if (curveType == CrossfadeCurveType::Shaped)
    {
        const double exponent = CrossfadeShapeExponent(shape);
        const double norm = exponent == 0.0 ? 0.0 : math::Expm1(-exponent);
        raw = ShapedCrossfadeRaw(travel, exponent, norm);
    }
    else
    {
        raw = {
            ApplyTension(SymmetricalCrossfadeCurve(curveType, travel.a), shape),
            ApplyTension(SymmetricalCrossfadeCurve(curveType, travel.b), shape)
        };
    }
    const CrossfadeGains morphed = ApplySigmoidBlend(raw, travel, detail::BoundedFinite(sigmoid, 0.0, 1.0, 0.0));
    return NormalizeCrossfadeGains(morphed,
                                   mode == CrossfadeMixMode::ConstantPower ? 1.0 : 0.0,
                                   mode == CrossfadeMixMode::ConstantGain ? 1.0 : 0.0);
}

} // namespace protocodus::dsp::control
