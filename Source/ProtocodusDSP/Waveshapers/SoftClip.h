#pragma once

// Neutral soft-clipping and antiderivative-antialiased (ADAA) waveshapers:
//
// - Generalized algebraic p-norm soft limiters:
//     y = x / (1 + |x / L|^p)^(1 / p)
//   Strictly linear near zero, C^infinity (for even p), asymptotic to +/-L,
//   evaluated in double so extreme finite inputs approach +/-L instead of
//   overflowing intermediate powers. Includes fast fixed-power specializations
//   (p = 2, 4, 8 via Sqrt chains, scalar + Double2; and asymmetric p = 10 with
//   exact < 1e-21 binomial series on ordinary playing).
//   Extracted from virtual-instrument-youknow (YouKnowChorus.h) &
//   virtual-instrument-press78 (AmplifierCircuit.h).
//
// - CubicRailAdaa2: closed-form polynomial-expanded 2nd-order ADAA clipper for
//   the C^1 cubic rail curve f(x) = x - x^3 / 3 (|x| <= 1), +/-2/3 beyond,
//   using expanded Beta integrals inside [-1, 1] to avoid cancellation near
//   tiny samples, zero-latency clean bypass with warm history tracking, and
//   continuous DC blocking.
//   Extracted from virtual-instrument-maremba (AnalogPreamp.h).
//
// - ResidualAdaa1Algebraic: branchless Double2 ADAA1 algebraic saturator
//   returning ONLY the phase-aligned nonlinear deviation (sat - linearRef)
//   after a 2-tap (1.32, -0.32) cosine-droop compensator, preserving exact
//   small-signal linear transparency when summed back or run as a shunt.
//   Extracted from reason-rack-extension/Examples/Unrest (AnalogStage.h/.cpp).

#include "ProtocodusDSP/Filters/OnePole.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"
#include "ProtocodusDSP/Waveshapers/AdaaShaper.h"

namespace protocodus::dsp::waveshapers {

// -----------------------------------------------------------------------------
// 1. Generalized algebraic p-norm soft limiters
// -----------------------------------------------------------------------------

// Generalized algebraic soft-clip denominator (1 + u^p)^(1/p) for u >= 0, p > 0.
// Evaluated in double so an extreme finite float still approaches the bound
// instead of overflowing an intermediate power and folding back to zero.
inline double AlgebraicSoftClipDenominator(double normalisedMagnitude, double exponent) noexcept
{
    if (!(normalisedMagnitude > 0.0) || !(exponent > 0.0))
        return 1.0;
    const double logTerm = exponent * math::Log(normalisedMagnitude);
    // Above logTerm ~ 40, (1 + exp(logTerm))^(1/p) equals u to full double precision.
    if (logTerm > 40.0)
        return normalisedMagnitude;
    return math::Pow(1.0 + math::Pow(normalisedMagnitude, exponent), 1.0 / exponent);
}

// Generalized symmetric algebraic soft limiter: x / (1 + |x / limit|^exponent)^(1/exponent).
inline double AlgebraicSoftClip(double x, double limit, double exponent) noexcept
{
    if (!math::IsFinite(x) || x == 0.0)
        return 0.0;
    if (!(limit > 0.0) || !math::IsFinite(limit))
        return 0.0;
    if (!(exponent > 0.0) || !math::IsFinite(exponent))
        return math::Clamp(x, -limit, limit);
    const double u = math::Abs(x) / limit;
    if (u <= 0.0)
        return x;
    const double denom = AlgebraicSoftClipDenominator(u, exponent);
    return x / denom;
}

// Fast p = 2 algebraic soft limiter: x / sqrt(1 + (x / limit)^2).
// Guarded above |x / limit| > 1e100 so extreme inputs approach +/-limit cleanly
// instead of overflowing u*u to +inf and folding back to 0.
inline double AlgebraicSoftClip2(double x, double limit) noexcept
{
    if (!(limit > 0.0) || !math::IsFinite(limit) || !math::IsFinite(x))
        return 0.0;
    const double u = x / limit;
    if (math::Abs(u) > 1.0e100)
        return math::Copysign(limit, x);
    return x / math::Sqrt(1.0 + u * u);
}

inline math::Double2 AlgebraicSoftClip2(math::Double2 x, double limit) noexcept
{
    if (!(limit > 0.0) || !math::IsFinite(limit))
        return math::Double2::Splat(0.0);
    const bool f0 = math::IsFinite(x[0]);
    const bool f1 = math::IsFinite(x[1]);
    if (!f0 || !f1)
        return math::Double2::Of(f0 ? AlgebraicSoftClip2(x[0], limit) : 0.0,
                                 f1 ? AlgebraicSoftClip2(x[1], limit) : 0.0);
    const math::Double2 u = x * (1.0 / limit);
    const math::Double2 clamped = math::Copysign(math::Double2::Splat(limit), x);
    const math::Double2 shaped = x / math::Sqrt(math::MulAdd(math::Double2::Splat(1.0), u, u));
    return math::SelectGreater(math::Abs(u), math::Double2::Splat(1.0e100), clamped, shaped);
}

// Fast p = 4 algebraic soft limiter: x / (1 + (x / limit)^4)^(1/4).
inline double AlgebraicSoftClip4(double x, double limit) noexcept
{
    if (!(limit > 0.0) || !math::IsFinite(limit) || !math::IsFinite(x))
        return 0.0;
    const double u = x / limit;
    const double u2 = u * u;
    if (u2 > 1.0e10)
        return math::Copysign(limit, x);
    return x / math::Sqrt(math::Sqrt(1.0 + u2 * u2));
}

inline math::Double2 AlgebraicSoftClip4(math::Double2 x, double limit) noexcept
{
    if (!(limit > 0.0) || !math::IsFinite(limit))
        return math::Double2::Splat(0.0);
    const bool f0 = math::IsFinite(x[0]);
    const bool f1 = math::IsFinite(x[1]);
    if (!f0 || !f1)
        return math::Double2::Of(f0 ? AlgebraicSoftClip4(x[0], limit) : 0.0,
                                 f1 ? AlgebraicSoftClip4(x[1], limit) : 0.0);
    const math::Double2 invL = math::Double2::Splat(1.0 / limit);
    const math::Double2 u = x * invL;
    const math::Double2 u2 = u * u;
    const math::Double2 clamped = math::Copysign(math::Double2::Splat(limit), x);
    const math::Double2 shaped = x / math::Sqrt(math::Sqrt(math::MulAdd(math::Double2::Splat(1.0), u2, u2)));
    return math::SelectGreater(u2, math::Double2::Splat(1.0e10), clamped, shaped);
}

// Fast p = 8 algebraic soft limiter: x / (1 + (x / limit)^8)^(1/8) via 3 Sqrts.
inline double AlgebraicSoftClip8(double x, double limit) noexcept
{
    if (!(limit > 0.0) || !math::IsFinite(limit) || !math::IsFinite(x))
        return 0.0;
    const double u = x / limit;
    const double u2 = u * u;
    if (u2 > 1.0e5)
        return math::Copysign(limit, x);
    const double u4 = u2 * u2;
    return x / math::Sqrt(math::Sqrt(math::Sqrt(1.0 + u4 * u4)));
}

inline math::Double2 AlgebraicSoftClip8(math::Double2 x, double limit) noexcept
{
    if (!(limit > 0.0) || !math::IsFinite(limit))
        return math::Double2::Splat(0.0);
    const bool f0 = math::IsFinite(x[0]);
    const bool f1 = math::IsFinite(x[1]);
    if (!f0 || !f1)
        return math::Double2::Of(f0 ? AlgebraicSoftClip8(x[0], limit) : 0.0,
                                 f1 ? AlgebraicSoftClip8(x[1], limit) : 0.0);
    const math::Double2 u = x * (1.0 / limit);
    const math::Double2 u2 = u * u;
    const math::Double2 u4 = u2 * u2;
    const math::Double2 clamped = math::Copysign(math::Double2::Splat(limit), x);
    const math::Double2 shaped = x / math::Sqrt(math::Sqrt(math::Sqrt(math::MulAdd(math::Double2::Splat(1.0), u4, u4))));
    return math::SelectGreater(u2, math::Double2::Splat(1.0e5), clamped, shaped);
}

// Asymmetric p = 10 swing share: (1 + |v / L|^10)^(-1/10) using `above` for
// v > 0 and `below` for v <= 0. Ordinary playing keeps t = s - 1 below 1e-5 on
// almost every sample, where the 3rd-order binomial series is off by under
// 1e-21 (< 0.5 ulp), avoiding a Pow call completely.
inline double AlgebraicSoftClipAsym10Share(double v, double above, double below) noexcept
{
    const double lim = v > 0.0 ? above : below;
    if (!(lim > 0.0) || !math::IsFinite(lim) || !math::IsFinite(v))
        return 0.0;
    const double u = math::Abs(v) / lim;
    if (u > 1.0e4)
        return 1.0 / u;
    const double u2 = u * u;
    const double u4 = u2 * u2;
    const double t = u4 * u4 * u2;
    const double s = 1.0 + t;
    if (s == 1.0)
        return 1.0;
    if (t < 1.0e-5)
        return 1.0 + t * (-0.1 + t * (0.055 - 0.0385 * t));
    return math::Pow(s, -0.1);
}

inline double AlgebraicSoftClipAsym10(double v, double above, double below) noexcept
{
    if (!math::IsFinite(v))
        return 0.0;
    return v * AlgebraicSoftClipAsym10Share(v, above, below);
}

// -----------------------------------------------------------------------------
// 2. Closed-form polynomial-expanded ADAA2 cubic rail clipper
// -----------------------------------------------------------------------------

// Second-order antiderivative antialiased (ADAA2) C^1 cubic rail clipper:
//   f(x) = x - x^3 / 3  for |x| <= 1,  +/- 2/3 outside.
// Inside [-1, 1] the rising and falling triangular-kernel halves are expanded
// analytically (Beta integrals of the cubic), avoiding divided-difference
// cancellation near tiny samples. Across the +/-1 rail edge, steps with
// |delta| < 1e-4 switch to the centroid rule (error O(delta^2) vs 1e-16/delta^2).
//
// Centred on the prior sample: active shaping has 1 sample of group delay;
// clean bypass has zero latency while continuing to advance input history so
// toggling active Drive is click-free.
class CubicRailAdaa2
{
public:
    static constexpr double kDefaultDcBlockHz = 20.0;
    static constexpr double kTinyState = 1.0e-20;
    static constexpr double kMaxEval = 1.0e100; // Keeps Primitive2(x) ~ x^2/3 << DBL_MAX

    static double BoundInput(double x) noexcept
    {
        return math::IsFinite(x) ? math::Clamp(x, -kMaxEval, kMaxEval) : 0.0;
    }

    static double Curve(double x) noexcept
    {
        if (x >= 1.0) return 2.0 / 3.0;
        if (x <= -1.0) return -2.0 / 3.0;
        return x - x * x * x / 3.0;
    }

    // First antiderivative F1(x) = integral_0^x f(t) dt.
    static double Primitive1(double x) noexcept
    {
        const double ax = math::Abs(x);
        if (ax >= 1.0) return (2.0 / 3.0) * ax - 0.25;
        const double sq = x * x;
        return sq * (0.5 - sq / 12.0);
    }

    // Second antiderivative F2(x) = integral_0^x F1(t) dt, zero at the origin.
    static double Primitive2(double x) noexcept
    {
        if (x >= 1.0) return x * ((1.0 / 3.0) * x - 0.25) + 1.0 / 15.0;
        if (x <= -1.0) return -(x * ((1.0 / 3.0) * x + 0.25) + 1.0 / 15.0);
        return x * x * x * (1.0 / 6.0 - x * x / 60.0);
    }

    // Falling triangular-kernel half over [p, q] weighting f(p + t(q - p)) by (1 - t).
    static double FallingHalf(double p, double q) noexcept
    {
        p = BoundInput(p);
        q = BoundInput(q);
        if (p >= -1.0 && p <= 1.0 && q >= -1.0 && q <= 1.0)
        {
            return (2.0 * p + q) / 6.0
                 - (p * p * (4.0 * p + 3.0 * q) + q * q * (2.0 * p + q)) / 60.0;
        }
        if (p >= 1.0 && q >= 1.0) return 1.0 / 3.0;
        if (p <= -1.0 && q <= -1.0) return -1.0 / 3.0;
        const double delta = q - p;
        // Below 1e-4, divided differences lose more to rounding (~1e-16/delta^2)
        // than the centroid rule's O(delta^2) error.
        if (delta > -1.0e-4 && delta < 1.0e-4)
            return 0.5 * Curve(p + delta / 3.0);
        return ((Primitive2(q) - Primitive2(p)) / delta - Primitive1(p)) / delta;
    }

    // Rising triangular-kernel half over [p, q] weighting f(p + t(q - p)) by t.
    static double RisingHalf(double p, double q) noexcept
    {
        p = BoundInput(p);
        q = BoundInput(q);
        if (p >= -1.0 && p <= 1.0 && q >= -1.0 && q <= 1.0)
        {
            return (p + 2.0 * q) / 6.0
                 - (p * p * (p + 2.0 * q) + q * q * (3.0 * p + 4.0 * q)) / 60.0;
        }
        if (p >= 1.0 && q >= 1.0) return 1.0 / 3.0;
        if (p <= -1.0 && q <= -1.0) return -1.0 / 3.0;
        const double delta = q - p;
        if (delta > -1.0e-4 && delta < 1.0e-4)
            return 0.5 * Curve(q - delta / 3.0);
        return (Primitive1(q) - (Primitive2(q) - Primitive2(p)) / delta) / delta;
    }

    void Prepare(double sampleRate, double dcBlockHz = kDefaultDcBlockHz) noexcept
    {
        const double safeRate = (math::IsFinite(sampleRate) && sampleRate > 0.0) ? math::Max(1.0, sampleRate) : 48000.0;
        dcBlocker_.Set(safeRate, dcBlockHz);
        Reset();
    }

    void Reset() noexcept
    {
        dcBlocker_.Reset();
        prev_ = 0.0;
        prev2_ = 0.0;
    }

    void FlushTiny(double threshold = kTinyState) noexcept
    {
        dcBlocker_.Flush(threshold);
        prev_ = math::IsFinite(prev_) ? math::FlushTiny(prev_, threshold) : 0.0;
        prev2_ = math::IsFinite(prev2_) ? math::FlushTiny(prev2_, threshold) : 0.0;
    }

    // Pure ADAA2 evaluation of Curve(x) (no bias, blend, or DC blocker).
    double ProcessRaw(double x) noexcept
    {
        const double safe = BoundInput(x);
        const double b = prev_;
        const double c = prev2_;
        prev2_ = b;
        prev_ = safe;
        return RisingHalf(c, b) + FallingHalf(b, safe);
    }

    // Full preamp rail stage with optional asymmetry bias, wet/clean blend,
    // zero-latency clean bypass, and continuous DC blocker.
    //
    // Note on latency and droop: active ADAA2 is centred on the prior sample
    // (1-sample delay), and its small-signal linear response (1 + 4z^-1 + z^-2)/6
    // is intentionally left uncompensated (a droop compensator would restore the
    // top octave but lift aliases near Nyquist with it; Maremba AnalogPreamp.h).
    // When `alignCleanDelay == false` (Maremba's zero-host-latency bypass
    // convention), fractional `wetBlend` mixes un-delayed `x` with 1-sample-delayed
    // `wet`; set `alignCleanDelay = true` to mix against `prior` for comb-free
    // fractional dry/wet blending. Default `bias = 0.08` is [estimate] (Maremba
    // kDriveBias = 0.08).
    double Process(double sample,
                   double inputGain,
                   double compensation,
                   double cleanGain,
                   double wetBlend,
                   bool bypass,
                   double bias = 0.08,
                   bool enableDcBlock = true,
                   bool alignCleanDelay = false) noexcept
    {
        const double x = math::IsFinite(sample) ? sample : 0.0;
        const double prior = prev_;
        const double prior2 = prev2_;
        prev2_ = prior;
        prev_ = x; // Advance even in bypass so live engagement starts warm.

        double shaped = 0.0;
        if (bypass)
        {
            shaped = (alignCleanDelay ? prior : x) * cleanGain;
        }
        else if (x != 0.0 || prior != 0.0 || prior2 != 0.0)
        {
            const double biasOut = Curve(bias);
            const double a = x * inputGain + bias;
            const double b = prior * inputGain + bias;
            const double c = prior2 * inputGain + bias;
            const double wet = (RisingHalf(c, b) + FallingHalf(b, a) - biasOut) * compensation;
            const double clean = (alignCleanDelay ? prior : x) * cleanGain;
            shaped = clean + wetBlend * (wet - clean);
        }
        return enableDcBlock ? dcBlocker_.Process(shaped) : shaped;
    }

private:
    filters::DcBlocker dcBlocker_ {};
    double prev_ = 0.0;
    double prev2_ = 0.0;
};

// -----------------------------------------------------------------------------
// 3. Residual Double2 ADAA1 algebraic saturator + 2-tap (1.32, -0.32) droop comp
// -----------------------------------------------------------------------------

// Branchless cancellation-free Double2 ADAA1 returning ONLY the exact
// phase-aligned nonlinear deviation (sat - linearRef) of u / sqrt(1 + u^2)
// after the 2-tap (1.32, -0.32) cosine-droop compensator.
// Because both the nonlinear path and the half-sample linear reference pass
// through the same compensator, the small-signal linear component cancels
// identically to zero (leaving pure harmonics for shunt/parallel saturation).
class ResidualAdaa1Algebraic
{
public:
    static constexpr double kCompCurrent = 1.32;
    static constexpr double kCompPrev = 0.32;

    void Reset(math::Double2 initialX = math::Double2::Splat(0.0)) noexcept
    {
        prevX_ = initialX;
        prevSat_ = math::Double2::Splat(0.0);
        prevLin_ = math::Double2::Splat(0.0);
        bias_ = -1.0;
        gain_ = -1.0;
        fOff_ = 0.0;
        invSlope_ = 1.0;
        shaper_.Reset(math::Double2::Splat(0.0));
    }

    // Returns only the nonlinear residual (sat - linearRef) normalized to unit
    // small-signal slope at `bias`. `gain` > 0 controls drive into u/sqrt(1+u^2).
    math::Double2 Process(math::Double2 x, double bias, double gain) noexcept
    {
        const double safeBias = math::IsFinite(bias) ? bias : 0.0;
        const double safeGain = (math::IsFinite(gain) && gain > 1.0e-9) ? gain : 1.0e-9;

        if (safeBias != bias_ || safeGain != gain_)
        {
            const double normFactor = math::Sqrt(1.0 + safeBias * safeBias);
            const double slopeAtZero = 1.0 / (normFactor * normFactor * normFactor);
            fOff_ = safeBias / normFactor;
            invSlope_ = 1.0 / (safeGain * slopeAtZero);
            bias_ = safeBias;
            gain_ = safeGain;
            shaper_.Reset(math::MulAdd(math::Double2::Splat(safeBias), prevX_, math::Double2::Splat(safeGain)));
        }

        const math::Double2 fOff = math::Double2::Splat(fOff_);
        const math::Double2 invSlope = math::Double2::Splat(invSlope_);
        const math::Double2 gVec = math::Double2::Splat(safeGain);
        const math::Double2 bVec = math::Double2::Splat(safeBias);

        const math::Double2 un = math::MulAdd(bVec, x, gVec);
        const math::Double2 rawLin = (x + prevX_) * 0.5;
        prevX_ = x;

        const math::Double2 rawSat = (shaper_.Process(un, 0.0) - fOff) * invSlope;
        const math::Double2 compSat = math::MulSub(rawSat * kCompCurrent, prevSat_, math::Double2::Splat(kCompPrev));
        const math::Double2 compLin = math::MulSub(rawLin * kCompCurrent, prevLin_, math::Double2::Splat(kCompPrev));
        prevSat_ = rawSat;
        prevLin_ = rawLin;
        return compSat - compLin;
    }

    bool IsQuiet(double threshold = 1.0e-11) const noexcept
    {
        auto q2 = [&](math::Double2 v) noexcept {
            return math::Abs(v[0]) < threshold && math::Abs(v[1]) < threshold;
        };
        return q2(prevX_) && q2(prevSat_) && q2(prevLin_);
    }

private:
    math::Double2 prevX_ = math::Double2::Splat(0.0);
    math::Double2 prevSat_ = math::Double2::Splat(0.0);
    math::Double2 prevLin_ = math::Double2::Splat(0.0);
    Adaa1Algebraic<math::Double2> shaper_ {};
    double bias_ = -1.0;
    double gain_ = -1.0;
    double fOff_ = 0.0;
    double invSlope_ = 1.0;
};

} // namespace protocodus::dsp::waveshapers
