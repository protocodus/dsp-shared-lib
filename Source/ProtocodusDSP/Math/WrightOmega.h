#pragma once

// The Wright omega function omega(v): the unique y > 0 solving y + ln(y) = v.
//
// In circuit modelling this gives the exact current of a series resistor and
// ideal exponential junction (Shockley diode) without ever exponentiating the
// applied voltage.
//
// Three tiers share one freestanding implementation (zero libm, alignof <= 8):
//   - WrightOmega(v):      exact Newton solver (~2e-15 relative error on
//                          [-708.4, +Inf); underflows cleanly to 0 below -708.4).
//   - WrightOmegaFast(v):  closed-form Maclaurin (v <= -16) and asymptotic
//                          (v >= 40) tails with exact middle (~1e-14 rel on
//                          [-708.4, +Inf); underflows cleanly to 0 below -708.4).
//   - WrightOmegaTable<>:  constexpr-initializable Hermite LUT on [-16, 240]
//                          with per-voice WrightOmegaCache Taylor patches and
//                          Double2 EvalPair SIMD evaluation.
//
// Extracted from virtual-instrument-youknow (YouKnowWrightOmega.h,
// YouKnowEvidenceVca.h, YouKnowSubLevel.h).

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <array>
#include <cstddef>

namespace protocodus::dsp::math {

namespace detail {

[[nodiscard]] inline double WrightOmegaAsymptotic(double v, double logV) noexcept
{
    const double lOverV = logV / v;
    const double y0 = v - logV + lOverV;
    const double t = (logV - lOverV) / v;
    const double t2 = t * t;
    const double t4 = t2 * t2;
    const double p01 = 1.0 + 0.5 * t;
    const double p23 = (1.0 / 3.0) + 0.25 * t;
    const double p45 = 0.2 + (1.0 / 6.0) * t;
    const double p67 = (1.0 / 7.0) + 0.125 * t;
    const double ln1mt = -t * ((p01 + t2 * p23) + t4 * (p45 + t2 * p67));
    const double res = (y0 - v) + logV + ln1mt;
    return y0 - res * (y0 / (y0 + 1.0));
}

[[nodiscard]] inline double WrightOmegaLowTaylorExp(double baseExp, double d) noexcept
{
    return baseExp * (1.0 + d * (1.0 + d * (0.5 + d * ((1.0 / 6.0)
        + d * ((1.0 / 24.0) + d * ((1.0 / 120.0) + d * ((1.0 / 720.0)
        + d * ((1.0 / 5040.0) + d * (1.0 / 40320.0)))))))));
}

[[nodiscard]] inline double WrightOmegaMaclaurinFromExp(double e) noexcept
{
    if (e == 0.0)
        return 0.0;
    return e * (1.0 - e * (1.0 - 1.5 * e));
}

} // namespace detail

// Newton's method in double precision: from y0 = exp(v) (v <= 1) or
// y0 = v - ln(v) (v > 1), the first step lands at or below the root and every
// later step climbs monotonically toward it, staying strictly in y > 0.
// Quadratic convergence reaches ~2e-15 relative accuracy well within 12
// iterations. Below v ~= -708.4, exp(v) underflows cleanly to 0, which is the
// root to double precision, avoiding ln(0) -> NaN.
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

// Per-voice cached Taylor expansion state for audio-rate Wright-omega tails.
// Default zero-initialization acts as an unprimed miss sentinel for both tails
// (high tail v > 180 / 240, low tail v <= -16).
struct WrightOmegaCache
{
    double lastHighV = 0.0;
    double lastHighW = 0.0;
    double lastHighD1 = 0.0;
    double lastHighD2 = 0.0;
    double lastHighD3 = 0.0;
    double lastLowV = 0.0;
    double lastLowExpV = 0.0;

    void Reset() noexcept { *this = {}; }
};

static_assert(alignof(WrightOmegaCache) <= 8, "WrightOmegaCache must stay 8-byte aligned");

// Closed-form tail-accelerated Wright omega (~1e-14 relative error on
// [-708.4, +Inf), underflowing cleanly to 0 below v ~= -708.4 and preserving
// NaN / +Inf / -Inf -> 0 semantics).
[[nodiscard]] inline double WrightOmegaFast(double v) noexcept
{
    if (v != v)
        return v;
    if (!IsFinite(v))
        return v > 0.0 ? v : 0.0;

    if (v <= -16.0)
    {
        if (v < -709.0)
            return 0.0;
        return detail::WrightOmegaMaclaurinFromExp(Exp(v));
    }

    if (v >= 40.0 && v < 1.0e100)
    {
        double y = detail::WrightOmegaAsymptotic(v, Log(v));
        if (v < 180.0)
        {
            const double res2 = y + Log(y) - v;
            y -= res2 * (y / (y + 1.0));
        }
        return y;
    }

    return WrightOmega(v);
}

// Tail-cached variant of WrightOmegaFast: avoids Log/Exp on slowly varying
// high (v >= 180) and low (v <= -16) audio-rate trajectories via local Taylor
// patches stored in `cache`.
[[nodiscard]] inline double WrightOmegaFast(double v, WrightOmegaCache& cache) noexcept
{
    if (v != v)
        return v;
    if (!IsFinite(v))
        return v > 0.0 ? v : 0.0;

    if (v <= -16.0)
    {
        if (v < -709.0)
            return 0.0;
        double e = 0.0;
        if (cache.lastLowV <= -16.0 && cache.lastLowV >= -708.0
            && Abs(v - cache.lastLowV) <= 0.05)
        {
            e = detail::WrightOmegaLowTaylorExp(cache.lastLowExpV, v - cache.lastLowV);
        }
        else
        {
            e = Exp(v);
            cache.lastLowV = v;
            cache.lastLowExpV = e;
        }
        return detail::WrightOmegaMaclaurinFromExp(e);
    }

    if (v >= 180.0 && v < 1.0e100)
    {
        if (cache.lastHighV >= 180.0 && Abs(v - cache.lastHighV) <= 0.25)
        {
            const double d = v - cache.lastHighV;
            return cache.lastHighW + d * (cache.lastHighD1
                + d * (cache.lastHighD2 + d * cache.lastHighD3));
        }
        const double w = detail::WrightOmegaAsymptotic(v, Log(v));
        const double u = 1.0 / (1.0 + w);
        const double d1 = w * u;
        const double u2 = u * u;
        cache.lastHighV = v;
        cache.lastHighW = w;
        cache.lastHighD1 = d1;
        cache.lastHighD2 = 0.5 * d1 * u2;
        cache.lastHighD3 = (1.0 / 6.0) * d1 * (1.0 - 2.0 * w) * (u2 * u2);
        return w;
    }

    return WrightOmegaFast(v);
}

// Constexpr-initializable Hermite lookup table for omega(v) on [-16, 240]
// combined with asymptotic high-tail (v > 240) and Maclaurin low-tail (v < -16)
// cached Taylor patches and Double2 pair SIMD evaluation.
template <int Steps = 2048>
class WrightOmegaTable
{
    static_assert(Steps >= 64, "WrightOmegaTable requires at least 64 intervals");

public:
    static constexpr int kSteps = Steps;
    static constexpr std::size_t kTableSize = static_cast<std::size_t>(Steps) + 1u;
    static constexpr double kMin = -16.0;
    static constexpr double kMax = 240.0;
    static constexpr double kStep = (kMax - kMin) / static_cast<double>(Steps);
    static constexpr double kInvStep = static_cast<double>(Steps) / (kMax - kMin);

    struct Node
    {
        double value {};
        double scaledSlope {};
    };

    // Zero-initialized constexpr constructor; call Prepare() before Eval unless
    // constructed from an offline constexpr node array.
    constexpr WrightOmegaTable() noexcept = default;

    // Offline-generated immutable table constructor for Rack targets without
    // load-time global constructors.
    constexpr explicit WrightOmegaTable(const std::array<Node, kTableSize>& nodes) noexcept
        : table_(nodes)
    {
    }

    void Prepare() noexcept
    {
        for (int index = 0; index <= kSteps; ++index)
        {
            const double v = kMin + static_cast<double>(index) * kStep;
            const double y = WrightOmega(v);
            table_[static_cast<std::size_t>(index)] = {
                y, kStep * y / (1.0 + y)
            };
        }
    }

    [[nodiscard]] static WrightOmegaTable Create() noexcept
    {
        WrightOmegaTable table;
        table.Prepare();
        return table;
    }

    [[nodiscard]] const std::array<Node, kTableSize>& Nodes() const noexcept
    {
        return table_;
    }

    [[nodiscard]] double Eval(double v, WrightOmegaCache* cache = nullptr) const noexcept
    {
        if (v >= kMin && v <= kMax)
        {
            const double u = (v - kMin) * kInvStep;
            const int cell = Clamp(static_cast<int>(u), 0, kSteps - 1);
            const auto index = static_cast<std::size_t>(cell);
            const double f = u - static_cast<double>(cell);
            const double oneMinusF = 1.0 - f;
            const Node& a = table_[index];
            const Node& b = table_[index + 1u];
            const double diff = b.value - a.value;
            return a.value + f * diff
                + (f * oneMinusF) * (oneMinusF * a.scaledSlope - f * b.scaledSlope + (2.0 * f - 1.0) * diff);
        }
        if (v > kMax && v < 1.0e100)
        {
            if (cache != nullptr && cache->lastHighV > kMax
                && Abs(v - cache->lastHighV) <= 0.25)
            {
                const double d = v - cache->lastHighV;
                return cache->lastHighW + d * (cache->lastHighD1
                    + d * (cache->lastHighD2 + d * cache->lastHighD3));
            }
            return EvalHighMiss(v, cache);
        }
        return EvalLowOrFallback(v, cache);
    }

    [[nodiscard]] Double2 EvalPair(Double2 v,
                                   WrightOmegaCache& cache0,
                                   WrightOmegaCache& cache1) const noexcept
    {
        if (cache0.lastHighV > kMax && cache1.lastHighV > kMax)
        {
            const Double2 d = v - Double2::Of(cache0.lastHighV, cache1.lastHighV);
            // 0x3fd0000000000000ull == bits of 0.25; NaN / ±Inf exceed this limit.
            if (!AnyMagBitsExceed(d, 0x3fd0000000000000ull))
            {
                const Double2 w = Double2::Of(cache0.lastHighW, cache1.lastHighW);
                const Double2 d1 = Double2::Of(cache0.lastHighD1, cache1.lastHighD1);
                const Double2 d2 = Double2::Of(cache0.lastHighD2, cache1.lastHighD2);
                const Double2 d3 = Double2::Of(cache0.lastHighD3, cache1.lastHighD3);
                return MulAdd(w, d, MulAdd(d1, d, MulAdd(d2, d, d3)));
            }
        }
        const double v0 = v[0];
        const double v1 = v[1];
        if (v0 >= kMin && v0 <= kMax && v1 >= kMin && v1 <= kMax)
            return EvalPairTable(v);
        return Double2::Of(Eval(v0, &cache0), Eval(v1, &cache1));
    }

    [[nodiscard]] Double2 EvalPair(Double2 v) const noexcept
    {
        const double v0 = v[0];
        const double v1 = v[1];
        if (v0 >= kMin && v0 <= kMax && v1 >= kMin && v1 <= kMax)
            return EvalPairTable(v);
        return Double2::Of(Eval(v0), Eval(v1));
    }

private:
    [[nodiscard]] Double2 EvalPairTable(Double2 v) const noexcept
    {
        const Double2 u = (v - Double2::Splat(kMin)) * kInvStep;
        const int cell0 = Clamp(static_cast<int>(u[0]), 0, kSteps - 1);
        const int cell1 = Clamp(static_cast<int>(u[1]), 0, kSteps - 1);
        const Double2 f = u - Double2::Of(static_cast<double>(cell0), static_cast<double>(cell1));
        const Double2 oneMinusF = Double2::Splat(1.0) - f;
        const Node& a0 = table_[static_cast<std::size_t>(cell0)];
        const Node& b0 = table_[static_cast<std::size_t>(cell0) + 1u];
        const Node& a1 = table_[static_cast<std::size_t>(cell1)];
        const Node& b1 = table_[static_cast<std::size_t>(cell1) + 1u];
        const Double2 av = Double2::Of(a0.value, a1.value);
        const Double2 diff = Double2::Of(b0.value, b1.value) - av;
        const Double2 sa = Double2::Of(a0.scaledSlope, a1.scaledSlope);
        const Double2 sb = Double2::Of(b0.scaledSlope, b1.scaledSlope);
        const Double2 hermite = oneMinusF * sa - f * sb + (2.0 * f - 1.0) * diff;
        return MulAdd(av, f, diff) + (f * oneMinusF) * hermite;
    }

    [[nodiscard]] static double EvalHighMiss(double v, WrightOmegaCache* cache) noexcept
    {
        const double w = detail::WrightOmegaAsymptotic(v, Log(v));
        if (cache != nullptr)
        {
            const double u = 1.0 / (1.0 + w);
            const double d1 = w * u;
            const double u2 = u * u;
            cache->lastHighV = v;
            cache->lastHighW = w;
            cache->lastHighD1 = d1;
            cache->lastHighD2 = 0.5 * d1 * u2;
            cache->lastHighD3 = (1.0 / 6.0) * d1 * (1.0 - 2.0 * w) * (u2 * u2);
        }
        return w;
    }

    [[nodiscard]] static double EvalLowOrFallback(double v, WrightOmegaCache* cache) noexcept
    {
        if (v < kMin)
        {
            if (v < -709.0)
                return 0.0;
            double e = 0.0;
            if (cache != nullptr && cache->lastLowV < kMin && cache->lastLowV >= -708.0
                && Abs(v - cache->lastLowV) <= 0.05)
            {
                e = detail::WrightOmegaLowTaylorExp(cache->lastLowExpV, v - cache->lastLowV);
            }
            else
            {
                e = Exp(v);
                if (cache != nullptr)
                {
                    cache->lastLowV = v;
                    cache->lastLowExpV = e;
                }
            }
            return detail::WrightOmegaMaclaurinFromExp(e);
        }
        return WrightOmega(v);
    }

    std::array<Node, kTableSize> table_ {};
};

static_assert(alignof(WrightOmegaTable<>) <= 8, "WrightOmegaTable must stay 8-byte aligned");

} // namespace protocodus::dsp::math
