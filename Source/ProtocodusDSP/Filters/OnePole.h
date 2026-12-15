#pragma once

// First-order filters, smoothers, and rate-scaling utilities in double/float
// precision (and Double2 stereo pairs, alignof <= 8):
// - OnePoleT<T> / OnePole / OnePolePair: Zavalishin TPT 1-pole (low, high,
//   allpass, shelf) for modulation-safe live corners and DC/coupling poles.
// - OnePoleSection / OnePoleSectionPair: transposed DF-II 1st-order IIR for
//   arbitrary pole-zero designs, prewarped emphasis, and exact reciprocals.
// - MatchedPole / MatchedPolePair / MatchedPoleZero: Nyquist-matched
//   1st-order magnitude fits following the analog prototype up to Nyquist.
// - VicanekOnePole: Vicanek difference-form 1-pole low-pass preserving exact
//   DC and zero small-gain subtraction noise when corner changes.
// - DcBlocker: symmetric zero-DC / unity-Nyquist blocking filter.
// - PoleAtRate / SmootherAtRate / CascadeVariance: sample-rate invariance and
//   2-pole noise variance normalization.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <type_traits>

namespace protocodus::dsp::filters {

// Zavalishin topology-preserving trapezoidal first-order filter (float or double).
template <typename T>
struct OnePoleT
{
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
                  "OnePoleT supports float and double");

    T G = T(0);
    T s = T(0);

    static T ComputeGain(double hz, double rate,
                         double minHz = 0.01, double maxRateFraction = 0.49) noexcept
    {
        if (!(rate > 0.0) || !math::IsFinite(rate) || !math::IsFinite(hz))
            return T(0);
        const double maxFrac = math::IsFinite(maxRateFraction)
            ? math::Clamp(maxRateFraction, 1.0e-6, 0.495) : 0.49;
        const double hiHz = rate * maxFrac;
        if (!(hiHz > 0.0) || !math::IsFinite(hiHz))
            return T(0);
        const double loHz = (math::IsFinite(minHz) && minHz > 0.0) ? math::Min(minHz, hiHz) : 0.0;
        const double clampedHz = math::Clamp(hz, loHz, hiHz);
        const double g = math::Tan(math::kPi * clampedHz / rate);
        return static_cast<T>(g / (1.0 + g));
    }

    void Set(double hz, double rate, double minHz = 0.01, double maxRateFraction = 0.49) noexcept
    {
        G = ComputeGain(hz, rate, minHz, maxRateFraction);
    }

    void SetPrewarped(T g) noexcept
    {
        G = (math::IsFinite(g) && g >= T(0)) ? (g / (T(1) + g)) : T(0);
    }

    void SetStep(T bigG) noexcept
    {
        G = math::IsFinite(bigG) ? math::Clamp(bigG, T(0), T(1)) : T(0);
    }

    void Reset() noexcept { s = T(0); }

    void Flush(T threshold = std::is_same_v<T, float> ? static_cast<T>(1.0e-20f)
                                                      : static_cast<T>(1.0e-100)) noexcept
    {
        s = math::IsFinite(s) ? math::FlushTiny(s, threshold) : T(0);
    }

    static T StepLow(T x, T bigG, T& state) noexcept
    {
        if (!math::IsFinite(x))
            x = T(0);
        if (!math::IsFinite(state))
            state = T(0);
        const T v = (x - state) * bigG;
        const T y = v + state;
        const T next = y + v;
        state = math::IsFinite(next) ? math::FlushDenormal(next) : T(0);
        return math::IsFinite(y) ? y : T(0);
    }

    static T StepHigh(T x, T bigG, T& state) noexcept
    {
        if (!math::IsFinite(x))
            x = T(0);
        return x - StepLow(x, bigG, state);
    }

    static T StepShelf(T x, T bigG, T& state, T lowGain, T highGain) noexcept
    {
        if (!math::IsFinite(x))
            x = T(0);
        const T low = StepLow(x, bigG, state);
        const T high = x - low;
        return highGain * high + lowGain * low;
    }

    // TPT shelf stepped directly from prewarped tan(pi*fc/rate) with non-finite recovery.
    static T ProcessShelfFromTan(T x, T& state, T g, T lowGain, T highGain) noexcept
    {
        if (!math::IsFinite(state))
            state = T(0);
        const T v = (x - state) * g / (T(1) + g);
        const T low = v + state;
        const T nextState = low + v;
        if (!math::IsFinite(nextState))
        {
            state = T(0);
            return T(0);
        }
        state = math::FlushDenormal(nextState);
        const T high = x - low;
        return highGain * high + lowGain * low;
    }

    T Low(T x) noexcept { return StepLow(x, G, s); }
    T Low(T x, T bigG) noexcept { return StepLow(x, bigG, s); }
    T High(T x) noexcept { return StepHigh(x, G, s); }
    T High(T x, T bigG) noexcept { return StepHigh(x, bigG, s); }
    T Allpass(T x) noexcept
    {
        if (!math::IsFinite(x))
            x = T(0);
        return T(2) * Low(x) - x;
    }
    T Shelf(T x, T lowGain, T highGain) noexcept
    {
        return StepShelf(x, G, s, lowGain, highGain);
    }
    T Process(T x) noexcept { return Low(x); }
};

using OnePole = OnePoleT<double>;

// Two TPT one-pole channels stepped side by side in Double2 (alignof <= 8).
struct OnePolePair
{
    math::Double2 G = math::Double2::Splat(0.0);
    math::Double2 s = math::Double2::Splat(0.0);

    void Set(double leftHz, double rightHz, double rate,
             double minHz = 0.01, double maxRateFraction = 0.49) noexcept
    {
        OnePole a;
        OnePole b;
        a.Set(leftHz, rate, minHz, maxRateFraction);
        b.Set(rightHz, rate, minHz, maxRateFraction);
        G = math::Double2::Of(a.G, b.G);
    }

    void Set(double hz, double rate) noexcept
    {
        Set(hz, hz, rate);
    }

    void SetPrewarped(math::Double2 g) noexcept
    {
        const double g0 = (math::IsFinite(g[0]) && g[0] >= 0.0) ? (g[0] / (1.0 + g[0])) : 0.0;
        const double g1 = (math::IsFinite(g[1]) && g[1] >= 0.0) ? (g[1] / (1.0 + g[1])) : 0.0;
        G = math::Double2::Of(g0, g1);
    }

    void SetStep(math::Double2 bigG) noexcept
    {
        const double g0 = math::IsFinite(bigG[0]) ? math::Clamp(bigG[0], 0.0, 1.0) : 0.0;
        const double g1 = math::IsFinite(bigG[1]) ? math::Clamp(bigG[1], 0.0, 1.0) : 0.0;
        G = math::Double2::Of(g0, g1);
    }

    void Reset() noexcept { s = math::Double2::Splat(0.0); }

    void Flush(double threshold = 1.0e-100) noexcept
    {
        s = math::Double2::Of(math::IsFinite(s[0]) ? math::FlushTiny(s[0], threshold) : 0.0,
                              math::IsFinite(s[1]) ? math::FlushTiny(s[1], threshold) : 0.0);
    }

    math::Double2 Low(math::Double2 x) noexcept
    {
        if (!math::IsFinite(x[0]) || !math::IsFinite(x[1]))
            x = math::Double2::Of(math::IsFinite(x[0]) ? x[0] : 0.0,
                                  math::IsFinite(x[1]) ? x[1] : 0.0);
        if (!math::IsFinite(s[0]) || !math::IsFinite(s[1]))
            s = math::Double2::Of(math::IsFinite(s[0]) ? s[0] : 0.0,
                                  math::IsFinite(s[1]) ? s[1] : 0.0);
        const math::Double2 v = (x - s) * G;
        const math::Double2 y = v + s;
        const math::Double2 next = y + v;
        if (!math::IsFinite(next[0]) || !math::IsFinite(next[1]))
        {
            s = math::Double2::Of(math::IsFinite(next[0]) ? math::FlushDenormal(next[0]) : 0.0,
                                  math::IsFinite(next[1]) ? math::FlushDenormal(next[1]) : 0.0);
            return math::Double2::Of(math::IsFinite(y[0]) ? y[0] : 0.0,
                                     math::IsFinite(y[1]) ? y[1] : 0.0);
        }
        s = math::FlushDenormal(next);
        return y;
    }

    math::Double2 High(math::Double2 x) noexcept
    {
        if (!math::IsFinite(x[0]) || !math::IsFinite(x[1]))
            x = math::Double2::Of(math::IsFinite(x[0]) ? x[0] : 0.0,
                                  math::IsFinite(x[1]) ? x[1] : 0.0);
        return x - Low(x);
    }

    math::Double2 Allpass(math::Double2 x) noexcept
    {
        if (!math::IsFinite(x[0]) || !math::IsFinite(x[1]))
            x = math::Double2::Of(math::IsFinite(x[0]) ? x[0] : 0.0,
                                  math::IsFinite(x[1]) ? x[1] : 0.0);
        return Low(x) * 2.0 - x;
    }

    math::Double2 Shelf(math::Double2 x, math::Double2 lowGain, math::Double2 highGain) noexcept
    {
        if (!math::IsFinite(x[0]) || !math::IsFinite(x[1]))
            x = math::Double2::Of(math::IsFinite(x[0]) ? x[0] : 0.0,
                                  math::IsFinite(x[1]) ? x[1] : 0.0);
        const math::Double2 low = Low(x);
        const math::Double2 high = x - low;
        return highGain * high + lowGain * low;
    }

    math::Double2 Process(math::Double2 x) noexcept { return Low(x); }
};

// Transposed direct-form II first-order IIR section for bilinear shelves,
// prewarped pole-zero emphasis curves, and exact algebraic reciprocals.
struct OnePoleSection
{
    double b0 = 1.0, b1 = 0.0, a1 = 0.0;
    double z1 = 0.0;

    void Reset() noexcept { z1 = 0.0; }

    void Flush(double threshold = 1.0e-100) noexcept
    {
        z1 = math::IsFinite(z1) ? math::FlushTiny(z1, threshold) : 0.0;
    }

    void SetUnity() noexcept
    {
        b0 = 1.0;
        b1 = 0.0;
        a1 = 0.0;
    }

    void SetCoefficients(double b0In, double b1In, double a1In) noexcept
    {
        b0 = b0In;
        b1 = b1In;
        a1 = a1In;
    }

    double Process(double x) noexcept
    {
        const double y = b0 * x + z1;
        z1 = math::FlushDenormal(b1 * x - a1 * y);
        return y;
    }

    void SetHighShelf(double fs, double freq, double gainDb) noexcept
    {
        if (!(fs > 0.0) || !math::IsFinite(fs) || !(freq == freq) || !math::IsFinite(gainDb))
        {
            SetUnity();
            return;
        }
        const double a = math::DecibelsToGain(gainDb);
        if (!math::IsFinite(a) || !(a > 0.0))
        {
            SetUnity();
            return;
        }
        const double hi = fs * 0.45;
        const double lo = math::Min(0.05, hi);
        const double wc = math::Tan(math::kPi * math::Clamp(freq, lo, hi) / fs);
        const double sqrtA = math::Sqrt(a);
        const double denom = 1.0 + sqrtA * wc;
        b0 = (a + sqrtA * wc) / denom;
        b1 = (sqrtA * wc - a) / denom;
        a1 = (sqrtA * wc - 1.0) / denom;
    }

    void SetLowShelf(double fs, double freq, double gainDb) noexcept
    {
        if (!(fs > 0.0) || !math::IsFinite(fs) || !(freq == freq) || !math::IsFinite(gainDb))
        {
            SetUnity();
            return;
        }
        const double a = math::DecibelsToGain(gainDb);
        if (!math::IsFinite(a) || !(a > 0.0))
        {
            SetUnity();
            return;
        }
        const double hi = fs * 0.45;
        const double lo = math::Min(0.05, hi);
        const double wc = math::Tan(math::kPi * math::Clamp(freq, lo, hi) / fs);
        const double sqrtA = math::Sqrt(a);
        const double denom = sqrtA + wc;
        b0 = (sqrtA + a * wc) / denom;
        b1 = (a * wc - sqrtA) / denom;
        a1 = (wc - sqrtA) / denom;
    }

    void SetLowPass(double fs, double freq) noexcept
    {
        if (!(fs > 0.0) || !math::IsFinite(fs) || !(freq == freq))
        {
            SetUnity();
            return;
        }
        const double hi = fs * 0.45;
        const double lo = math::Min(0.05, hi);
        const double wc = math::Tan(math::kPi * math::Clamp(freq, lo, hi) / fs);
        const double d = 1.0 + wc;
        b0 = wc / d;
        b1 = b0;
        a1 = (wc - 1.0) / d;
    }

    void SetHighPass(double fs, double freq) noexcept
    {
        if (!(fs > 0.0) || !math::IsFinite(fs) || !(freq == freq))
        {
            SetUnity();
            return;
        }
        const double hi = fs * 0.45;
        const double lo = math::Min(0.05, hi);
        const double wc = math::Tan(math::kPi * math::Clamp(freq, lo, hi) / fs);
        const double d = 1.0 + wc;
        b0 = 1.0 / d;
        b1 = -b0;
        a1 = (wc - 1.0) / d;
    }

    void SetDcBlocker(double fs, double cutoffHz = 5.0) noexcept
    {
        if (!(fs > 0.0) || !math::IsFinite(fs) || !(cutoffHz > 0.0) || !math::IsFinite(cutoffHz))
        {
            SetUnity();
            return;
        }
        const double hi = fs * 0.45;
        const double lo = math::Min(0.05, hi);
        const double clampedHz = math::Clamp(cutoffHz, lo, hi);
        const double r = math::Clamp(math::Exp(-math::kTwoPi * clampedHz / fs), 0.0, 1.0 - 1.0e-12);
        b0 = (1.0 + r) * 0.5;
        b1 = -b0;
        a1 = -r;
    }

    // H(s) = (1 + s / wz) / (1 + s / wp), prewarped at geometric mean sqrt(fz * fp),
    // or at warpHz where one is given: a section whose corners stand above the
    // band that matters follows the analog curve closer when warped inside it.
    void SetPreEmphasisPoleZero(double fs, double fz, double fp, double warpHz = 0.0) noexcept
    {
        if (!(fs > 0.0) || !math::IsFinite(fs) || !(fz > 0.0) || !math::IsFinite(fz)
            || !(fp > 0.0) || !math::IsFinite(fp))
        {
            SetUnity();
            return;
        }
        const double f0 = (warpHz > 0.0 && math::IsFinite(warpHz))
                        ? warpHz : math::Sqrt(math::Max(1.0, fz) * math::Max(1.0, fp));
        const double hi = fs * 0.45;
        const double lo = math::Min(0.05, hi);
        const double fClamped = math::Clamp(f0, lo, hi);
        const double alpha = (math::kTwoPi * fClamped) / math::Tan(math::kPi * fClamped / fs);
        const double wz = math::kTwoPi * fz;
        const double wp = math::kTwoPi * fp;
        const double denom = 1.0 + alpha / wp;
        b0 = (1.0 + alpha / wz) / denom;
        b1 = (1.0 - alpha / wz) / denom;
        a1 = (1.0 - alpha / wp) / denom;
    }

    // Exact algebraic inverse of another OnePoleSection (H_inv(z) * H(z) = 1).
    void SetReciprocalOf(const OnePoleSection& other) noexcept
    {
        if (other.b0 == 0.0)
        {
            SetUnity();
            return;
        }
        const double invB0 = 1.0 / other.b0;
        b0 = invB0;
        b1 = other.a1 * invB0;
        a1 = other.b1 * invB0;
    }

    // Steady-state TDF-II delay register for constant DC input `x`.
    void Settle(double x) noexcept
    {
        const double denom = 1.0 + a1;
        const double ySs = math::Abs(denom) > 1.0e-15 ? ((b0 + b1) / denom) * x : 0.0;
        z1 = math::FlushDenormal(b1 * x - a1 * ySs);
    }
};

// Two transposed direct-form II first-order IIR sections stepped side by side
// in Double2 with independent per-lane coefficients (alignof <= 8).
struct OnePoleSectionPair
{
    math::Double2 b0 = math::Double2::Splat(1.0);
    math::Double2 b1 = math::Double2::Splat(0.0);
    math::Double2 a1 = math::Double2::Splat(0.0);
    math::Double2 z1 = math::Double2::Splat(0.0);

    void Reset() noexcept { z1 = math::Double2::Splat(0.0); }

    void Flush(double threshold = 1.0e-100) noexcept
    {
        z1 = math::FlushTiny(z1, threshold);
    }

    void SetUnity() noexcept
    {
        b0 = math::Double2::Splat(1.0);
        b1 = math::Double2::Splat(0.0);
        a1 = math::Double2::Splat(0.0);
    }

    void SetCoefficients(const OnePoleSection& left, const OnePoleSection& right) noexcept
    {
        b0 = math::Double2::Of(left.b0, right.b0);
        b1 = math::Double2::Of(left.b1, right.b1);
        a1 = math::Double2::Of(left.a1, right.a1);
    }

    void SetCoefficients(const OnePoleSection& shared) noexcept
    {
        b0 = math::Double2::Splat(shared.b0);
        b1 = math::Double2::Splat(shared.b1);
        a1 = math::Double2::Splat(shared.a1);
    }

    void SetCoefficients(math::Double2 b0In, math::Double2 b1In, math::Double2 a1In) noexcept
    {
        b0 = b0In;
        b1 = b1In;
        a1 = a1In;
    }

    void SetLowPass(double fs, double leftFreq, double rightFreq) noexcept
    {
        OnePoleSection a, b;
        a.SetLowPass(fs, leftFreq);
        b.SetLowPass(fs, rightFreq);
        SetCoefficients(a, b);
    }

    void SetLowPass(double fs, double freq) noexcept { SetLowPass(fs, freq, freq); }

    void SetHighPass(double fs, double leftFreq, double rightFreq) noexcept
    {
        OnePoleSection a, b;
        a.SetHighPass(fs, leftFreq);
        b.SetHighPass(fs, rightFreq);
        SetCoefficients(a, b);
    }

    void SetHighPass(double fs, double freq) noexcept { SetHighPass(fs, freq, freq); }

    void SetLowShelf(double fs, double leftFreq, double leftGainDb,
                     double rightFreq, double rightGainDb) noexcept
    {
        OnePoleSection a, b;
        a.SetLowShelf(fs, leftFreq, leftGainDb);
        b.SetLowShelf(fs, rightFreq, rightGainDb);
        SetCoefficients(a, b);
    }

    void SetLowShelf(double fs, double freq, double gainDb) noexcept
    {
        SetLowShelf(fs, freq, gainDb, freq, gainDb);
    }

    void SetHighShelf(double fs, double leftFreq, double leftGainDb,
                      double rightFreq, double rightGainDb) noexcept
    {
        OnePoleSection a, b;
        a.SetHighShelf(fs, leftFreq, leftGainDb);
        b.SetHighShelf(fs, rightFreq, rightGainDb);
        SetCoefficients(a, b);
    }

    void SetHighShelf(double fs, double freq, double gainDb) noexcept
    {
        SetHighShelf(fs, freq, gainDb, freq, gainDb);
    }

    void SetDcBlocker(double fs, double cutoffHz = 5.0) noexcept
    {
        OnePoleSection s;
        s.SetDcBlocker(fs, cutoffHz);
        SetCoefficients(s);
    }

    // Steady-state TDF-II delay register for constant DC input `x`.
    void Settle(math::Double2 x) noexcept
    {
        const math::Double2 denom = math::Double2::Splat(1.0) + a1;
        const double y0 = math::Abs(denom[0]) > 1.0e-15 ? ((b0[0] + b1[0]) / denom[0]) * x[0] : 0.0;
        const double y1 = math::Abs(denom[1]) > 1.0e-15 ? ((b0[1] + b1[1]) / denom[1]) * x[1] : 0.0;
        z1 = math::FlushDenormal(math::MulSub(b1 * x, a1, math::Double2::Of(y0, y1)));
    }

    math::Double2 Process(math::Double2 x) noexcept
    {
        const math::Double2 y = math::MulAdd(z1, b0, x);
        z1 = math::FlushDenormal(math::MulSub(b1 * x, a1, y));
        return y;
    }

    math::Double2 ProcessNoFlush(math::Double2 x) noexcept
    {
        const math::Double2 y = math::MulAdd(z1, b0, x);
        z1 = math::MulSub(b1 * x, a1, y);
        return y;
    }
};

// One-pole low-pass matching the analog prototype at DC, Nyquist, and the
// corner (or quarter-rate when the corner exceeds half-Nyquist). Uses direct
// signal history (x1, y1) so retuning between blocks does not click.
struct MatchedPole
{
    double b0 = 1.0, b1 = 0.0, a1 = 0.0;
    double x1 = 0.0, y1 = 0.0;

    void Set(double hz, double rate) noexcept
    {
        if (!(rate > 0.0) || !math::IsFinite(rate) || !math::IsFinite(hz))
        {
            b0 = 1.0;
            b1 = 0.0;
            a1 = 0.0;
            return;
        }
        const double minHz = math::Min(0.05, 0.25 * rate);
        hz = hz < minHz ? minHz : hz;
        if (hz >= 100.0 * rate)
        {
            b0 = 1.0;
            b1 = 0.0;
            a1 = 0.0;
            return;
        }
        const double nyquist = 0.5 * rate;
        const double match = hz < 0.5 * nyquist ? hz : 0.5 * nyquist;
        const double rn = nyquist / hz;
        const double rm = match / hz;
        const double top = 1.0 / (1.0 + rn * rn);
        const double sine = math::Sin(math::kPi * match / rate);
        const double phi = sine * sine;
        const double q = math::Sqrt((1.0 - phi) * rm * rm * (1.0 + rn * rn) / (phi * (rn * rn - rm * rm)));
        a1 = (1.0 - q) / (1.0 + q);
        const double sum = 1.0 + a1;
        const double difference = math::Sqrt(top) * (1.0 - a1);
        b0 = 0.5 * (sum + difference);
        b1 = 0.5 * (sum - difference);
    }

    void Reset() noexcept
    {
        x1 = 0.0;
        y1 = 0.0;
    }

    void Flush(double threshold = 1.0e-100) noexcept
    {
        x1 = math::IsFinite(x1) ? math::FlushTiny(x1, threshold) : 0.0;
        y1 = math::IsFinite(y1) ? math::FlushTiny(y1, threshold) : 0.0;
    }

    double Low(double x) noexcept
    {
        if (!math::IsFinite(x))
            x = 0.0;
        if (!math::IsFinite(x1))
            x1 = 0.0;
        if (!math::IsFinite(y1))
            y1 = 0.0;
        const double y = b0 * x + b1 * x1 - a1 * y1;
        x1 = x;
        y1 = math::IsFinite(y) ? math::FlushDenormal(y) : 0.0;
        return y1;
    }

    double Process(double x) noexcept { return Low(x); }
};

// Two MatchedPole filters stepped side by side in Double2 (alignof <= 8).
struct MatchedPolePair
{
    math::Double2 b0 = math::Double2::Splat(1.0);
    math::Double2 b1 = math::Double2::Splat(0.0);
    math::Double2 a1 = math::Double2::Splat(0.0);
    math::Double2 x1 = math::Double2::Splat(0.0);
    math::Double2 y1 = math::Double2::Splat(0.0);

    void Set(double leftHz, double rightHz, double rate) noexcept
    {
        MatchedPole a;
        MatchedPole b;
        a.Set(leftHz, rate);
        b.Set(rightHz, rate);
        b0 = math::Double2::Of(a.b0, b.b0);
        b1 = math::Double2::Of(a.b1, b.b1);
        a1 = math::Double2::Of(a.a1, b.a1);
    }

    void Set(double hz, double rate) noexcept { Set(hz, hz, rate); }

    void Reset() noexcept
    {
        x1 = math::Double2::Splat(0.0);
        y1 = math::Double2::Splat(0.0);
    }

    void Flush(double threshold = 1.0e-100) noexcept
    {
        x1 = math::Double2::Of(math::IsFinite(x1[0]) ? math::FlushTiny(x1[0], threshold) : 0.0,
                               math::IsFinite(x1[1]) ? math::FlushTiny(x1[1], threshold) : 0.0);
        y1 = math::Double2::Of(math::IsFinite(y1[0]) ? math::FlushTiny(y1[0], threshold) : 0.0,
                               math::IsFinite(y1[1]) ? math::FlushTiny(y1[1], threshold) : 0.0);
    }

    math::Double2 Low(math::Double2 x) noexcept
    {
        if (!math::IsFinite(x[0]) || !math::IsFinite(x[1]))
            x = math::Double2::Of(math::IsFinite(x[0]) ? x[0] : 0.0,
                                  math::IsFinite(x[1]) ? x[1] : 0.0);
        if (!math::IsFinite(x1[0]) || !math::IsFinite(x1[1]))
            x1 = math::Double2::Of(math::IsFinite(x1[0]) ? x1[0] : 0.0,
                                   math::IsFinite(x1[1]) ? x1[1] : 0.0);
        if (!math::IsFinite(y1[0]) || !math::IsFinite(y1[1]))
            y1 = math::Double2::Of(math::IsFinite(y1[0]) ? y1[0] : 0.0,
                                   math::IsFinite(y1[1]) ? y1[1] : 0.0);
        const math::Double2 y = math::MulSub(math::MulAdd(b1 * x1, b0, x), a1, y1);
        x1 = x;
        if (!math::IsFinite(y[0]) || !math::IsFinite(y[1]))
        {
            y1 = math::Double2::Of(math::IsFinite(y[0]) ? math::FlushDenormal(y[0]) : 0.0,
                                   math::IsFinite(y[1]) ? math::FlushDenormal(y[1]) : 0.0);
            return y1;
        }
        y1 = math::FlushDenormal(y);
        return y1;
    }

    math::Double2 Process(math::Double2 x) noexcept { return Low(x); }
};

// Closed-form first-order section matching |(1 + s tz) / (1 + s tp)|^2 at DC
// (unity) and at two frequencies f1, f2 (0 < f1 < f2 < rate/2).
inline void MatchedPoleZero(double tz, double tp, double f1, double f2, double rate,
                            double& b0, double& b1, double& a1) noexcept
{
    if (!(rate > 0.0) || !(f1 > 0.0) || !(f2 > f1) || !(f2 < 0.5 * rate))
    {
        b0 = 1.0;
        b1 = 0.0;
        a1 = 0.0;
        return;
    }
    const double s1 = math::Sin(math::kPi * f1 / rate);
    const double phi1 = s1 * s1;
    const double s2 = math::Sin(math::kPi * f2 / rate);
    const double phi2 = s2 * s2;
    const double w1 = math::kTwoPi * f1;
    const double w2 = math::kTwoPi * f2;
    const double g1 = (1.0 + (w1 * tz) * (w1 * tz)) / (1.0 + (w1 * tp) * (w1 * tp));
    const double g2 = (1.0 + (w2 * tz) * (w2 * tz)) / (1.0 + (w2 * tp) * (w2 * tp));
    if (math::Abs(g1 - g2) < 1.0e-15)
    {
        b0 = 1.0;
        b1 = 0.0;
        a1 = 0.0;
        return;
    }
    const double r1 = (g1 - 1.0) / phi1;
    const double r2 = (g2 - 1.0) / phi2;
    const double v = (r1 - r2) / (g1 - g2);
    const double u = v * g1 - r1;
    const auto rootFrom = [](double x) noexcept {
        const double q = math::Sqrt(1.0 - x > 1.0e-15 ? 1.0 - x : 1.0e-15);
        return (1.0 - q) / (1.0 + q);
    };
    a1 = rootFrom(v);
    const double zRatio = rootFrom(u);
    b0 = (1.0 + a1) / (1.0 + zRatio);
    b1 = b0 * zRatio;
}

// Ramp-invariant first-order hold lowpass: H_dc = 1, y[n] = pole*y[n-1] + b1*x[n-1] + b0*x[n].
// Uses -Expm1(-step)/step for accuracy at low normalized corners and parameterizes FTZ threshold.
struct OnePoleFoh
{
    double pole = 0.0;
    double b0 = 1.0;
    double b1 = 0.0;
    double x1 = 0.0;
    double y1 = 0.0;

    void ConfigureStep(double step) noexcept
    {
        if (!math::IsFinite(step) || !(step > 0.0))
        {
            pole = 1.0;
            b0 = 0.0;
            b1 = 0.0;
            return;
        }
        pole = math::Exp(-step);
        const double a = step > 1.0e-8
            ? -math::Expm1(-step) / step
            : 1.0 - 0.5 * step * (1.0 - step / 3.0);
        b0 = 1.0 - a;
        b1 = a - pole;
    }

    void SetCutoff(double hertz, double sampleRate) noexcept
    {
        if (!(sampleRate > 0.0) || !(hertz > 0.0) || !math::IsFinite(hertz) || !math::IsFinite(sampleRate))
        {
            ConfigureStep(0.0);
            return;
        }
        ConfigureStep(math::kTwoPi * hertz / sampleRate);
    }

    void Reset() noexcept
    {
        x1 = 0.0;
        y1 = 0.0;
    }

    void Flush(double threshold = 1.0e-30) noexcept
    {
        x1 = math::FlushTiny(x1, threshold);
        y1 = math::FlushTiny(y1, threshold);
    }

    double Process(double x, double flushThreshold = 1.0e-30) noexcept
    {
        if (!math::IsFinite(x))
        {
            const double y = pole * y1 + b1 * x1;
            x1 = 0.0;
            y1 = math::FlushTiny(y, flushThreshold);
            return y1;
        }
        const double y = pole * y1 + b0 * x + b1 * x1;
        x1 = x;
        y1 = math::FlushTiny(y, flushThreshold);
        return y1;
    }
};

// Mobius bilinear pole remap preserving the analog bilinear-warped corner frequency across rates.
inline double BilinearPoleRemap(double poleAtRef, double sampleRate, double refRate = 48000.0) noexcept
{
    if (!math::IsFinite(poleAtRef) || !(sampleRate > 0.0) || !(refRate > 0.0)
        || !math::IsFinite(sampleRate) || !math::IsFinite(refRate) || sampleRate == refRate)
    {
        return poleAtRef;
    }
    const double denom = 1.0 + poleAtRef;
    if (!(denom > 1.0e-15))
        return -1.0;
    const double sigma = ((1.0 - poleAtRef) / denom) * (refRate / sampleRate);
    return (1.0 - sigma) / (1.0 + sigma);
}

// Restores TPT/ZDF one-pole integrator state after a cutoff step: s = y + g * (x - y).
inline double RestoreOnePoleState(double lowOutput, double lastInput, double g) noexcept
{
    return lowOutput + g * (lastInput - lowOutput);
}

// Closed-form zero-free single-pole damping coefficient matching a target
// per-sample attenuation `ratio` at normalized radian frequency `omega`.
inline double DesignZeroFreeMatchedPole(double ratio, double omega) noexcept
{
    if (!(ratio < 1.0) || !math::IsFinite(omega))
        return 0.0;
    const double r = math::Max(ratio, 1.0e-12);
    const double rSq = r * r;
    const double a = math::Max(1.0 - rSq, 1.0e-12);
    const double b = 1.0 - rSq * math::Cos(omega);
    const double disc = math::Sqrt(math::Max(0.0, b * b - a * a));
    return math::Clamp((b - disc) / a, 0.0, 1.0 - 1.0e-12);
}


// Vicanek (2019) magnitude-matched one-pole low-pass in difference form:
// y = x + d, d = (b0 - 1)*(x - x_prev) - a1*d_prev.
// Exact unity DC, exact low-frequency curvature, matched at min(maxMatchHz, 0.9*Nyquist).
struct VicanekOnePole
{
    struct Coefficients
    {
        double a1 = 0.0;
        double correction = 0.0; // b0 - 1
    };

    Coefficients coeffs {};
    double previousInput = 0.0;
    double difference = 0.0;

    static Coefficients DesignLowPass(double cornerHz, double sampleRate,
                                      double maxMatchHz = 20000.0) noexcept
    {
        if (!math::IsFinite(cornerHz) || !math::IsFinite(sampleRate) || !math::IsFinite(maxMatchHz)
            || !(cornerHz > 0.0) || !(sampleRate > 0.0) || !(maxMatchHz > 0.0))
            return {};
        const double wm = math::Min(0.9 * math::kPi, math::kTwoPi * maxMatchHz / sampleRate);
        const double oneMinusCos = 1.0 - math::Cos(wm);
        if (!(wm > 0.0) || !(oneMinusCos > 0.0))
            return {};
        const double beta = 2.0 / (wm * wm) - 1.0 / oneMinusCos;
        const double wc = math::kTwoPi * cornerHz / sampleRate;
        const double alpha = beta + 2.0 / (wc * wc);
        if (!math::IsFinite(beta) || !math::IsFinite(alpha) || !(1.0 + 2.0 * alpha >= 0.0) || !(1.0 + 2.0 * beta >= 0.0))
            return {};
        const auto root = [](double value) noexcept {
            return -value / (1.0 + value + math::Sqrt(1.0 + 2.0 * value));
        };
        const double a1 = root(alpha);
        const double b = root(beta);
        const double corr = (a1 - b) / (1.0 + b);
        if (!math::IsFinite(a1) || !math::IsFinite(corr))
            return {};
        return { a1, corr };
    }

    void SetLowPass(double cornerHz, double sampleRate, double maxMatchHz = 20000.0) noexcept
    {
        coeffs = DesignLowPass(cornerHz, sampleRate, maxMatchHz);
    }

    void Set(double cornerHz, double sampleRate, double maxMatchHz = 20000.0) noexcept
    {
        SetLowPass(cornerHz, sampleRate, maxMatchHz);
    }

    void Reset() noexcept
    {
        previousInput = 0.0;
        difference = 0.0;
    }

    void Flush(double threshold = 1.0e-100) noexcept
    {
        previousInput = math::IsFinite(previousInput) ? math::FlushTiny(previousInput, threshold) : 0.0;
        difference = math::IsFinite(difference) ? math::FlushTiny(difference, threshold) : 0.0;
    }

    double Process(double input, const Coefficients& c) noexcept
    {
        if (!math::IsFinite(input))
            input = 0.0;
        if (!math::IsFinite(previousInput))
            previousInput = 0.0;
        if (!math::IsFinite(difference))
            difference = 0.0;
        const double nextDiff = c.correction * (input - previousInput) - c.a1 * difference;
        difference = math::IsFinite(nextDiff) ? math::FlushDenormal(nextDiff) : 0.0;
        previousInput = input;
        const double out = input + difference;
        return math::IsFinite(out) ? out : 0.0;
    }

    double Process(double input) noexcept { return Process(input, coeffs); }
};

// Symmetric DC-blocking high-pass filter: H(z) = ((1 + r) / 2) * (1 - z^-1) / (1 - r * z^-1).
// Zero gain at DC, exact unity magnitude at Nyquist.
// Default-constructed or invalidly configured instances pass audio through at unity gain.
struct DcBlocker
{
    double r = 0.0;
    double gain = 0.0;
    double x1 = 0.0;
    double y1 = 0.0;

    void Set(double sampleRate, double cutoffHz = 5.0) noexcept
    {
        if (!(sampleRate > 0.0) || !(cutoffHz > 0.0) || !math::IsFinite(sampleRate) || !math::IsFinite(cutoffHz))
        {
            r = 0.0;
            gain = 0.0;
            return;
        }
        const double maxHz = sampleRate * 0.45;
        const double minHz = math::Min(0.05, maxHz);
        const double clampedHz = math::Clamp(cutoffHz, minHz, maxHz);
        r = math::Exp(-math::kTwoPi * clampedHz / sampleRate);
        gain = 0.5 * (1.0 + r);
    }

    void SetCutoff(double sampleRate, double cutoffHz = 5.0) noexcept
    {
        Set(sampleRate, cutoffHz);
    }

    void Reset() noexcept
    {
        x1 = 0.0;
        y1 = 0.0;
    }

    void Flush(double threshold = 1.0e-100) noexcept
    {
        x1 = math::IsFinite(x1) ? math::FlushTiny(x1, threshold) : 0.0;
        y1 = math::IsFinite(y1) ? math::FlushTiny(y1, threshold) : 0.0;
    }

    double Process(double x) noexcept
    {
        if (!math::IsFinite(x))
            x = 0.0;
        if (gain == 0.0)
        {
            x1 = x;
            y1 = x;
            return x;
        }
        const double y = gain * (x - x1) + r * y1;
        x1 = x;
        y1 = math::IsFinite(y) ? math::FlushTiny(y, 1.0e-100) : 0.0;
        return math::IsFinite(y) ? y : 0.0;
    }
};

// Per-sample decay multiplier (y *= pole) voiced at refRate, converted to sampleRate
// with the same exponential time constant.
inline double PoleAtRate(double poleAtRef, double sampleRate, double refRate = 88200.0) noexcept
{
    if (!(sampleRate > 0.0) || !(refRate > 0.0) || !(poleAtRef > 0.0))
        return 0.0;
    return math::Pow(poleAtRef, refRate / sampleRate);
}

// One-pole smoother coefficient (y += alpha * (x - y)) voiced at refRate,
// converted to sampleRate with the same exponential time constant.
inline double SmootherAtRate(double alphaAtRef, double sampleRate, double refRate = 88200.0) noexcept
{
    if (!(sampleRate > 0.0) || !(refRate > 0.0))
        return 1.0;
    const double oneMinusAlpha = 1.0 - alphaAtRef;
    if (!(oneMinusAlpha > 0.0))
        return 1.0;
    return 1.0 - math::Pow(oneMinusAlpha, refRate / sampleRate);
}

// Variance left by two cascaded one-pole low-passes y += c * (x - y) driven
// by unit-variance white noise: c^4 * (1 + r^2) / (1 - r^2)^3, r = 1 - c.
inline double CascadeVariance(double c) noexcept
{
    const double r = 1.0 - c;
    const double d = 1.0 - r * r;
    if (!(d > 0.0))
        return 0.0;
    return (c * c * c * c) * (1.0 + r * r) / (d * d * d);
}

// Two VicanekOnePole filters stepped side by side in Double2 (alignof <= 8), using MulSub
// for arm64 FMA contraction parity with separate scalar streams on finite non-denormals.
struct VicanekOnePolePair
{
    math::Double2 a1 = math::Double2::Splat(0.0);
    math::Double2 correction = math::Double2::Splat(0.0);
    math::Double2 previousInput = math::Double2::Splat(0.0);
    math::Double2 difference = math::Double2::Splat(0.0);

    void Set(const VicanekOnePole::Coefficients& shared) noexcept
    {
        a1 = math::Double2::Splat(shared.a1);
        correction = math::Double2::Splat(shared.correction);
    }

    void Set(const VicanekOnePole::Coefficients& left,
             const VicanekOnePole::Coefficients& right) noexcept
    {
        a1 = math::Double2::Of(left.a1, right.a1);
        correction = math::Double2::Of(left.correction, right.correction);
    }

    void Reset() noexcept
    {
        previousInput = math::Double2::Splat(0.0);
        difference = math::Double2::Splat(0.0);
    }

    void Flush(double threshold = 1.0e-100) noexcept
    {
        previousInput = math::Double2::Of(
            math::IsFinite(previousInput[0]) ? math::FlushTiny(previousInput[0], threshold) : 0.0,
            math::IsFinite(previousInput[1]) ? math::FlushTiny(previousInput[1], threshold) : 0.0);
        difference = math::Double2::Of(
            math::IsFinite(difference[0]) ? math::FlushTiny(difference[0], threshold) : 0.0,
            math::IsFinite(difference[1]) ? math::FlushTiny(difference[1], threshold) : 0.0);
    }

    math::Double2 Process(math::Double2 x) noexcept
    {
        if (!math::IsFinite(x[0]) || !math::IsFinite(x[1]))
            x = math::Double2::Of(math::IsFinite(x[0]) ? x[0] : 0.0,
                                  math::IsFinite(x[1]) ? x[1] : 0.0);
        if (!math::IsFinite(previousInput[0]) || !math::IsFinite(previousInput[1]))
            previousInput = math::Double2::Of(math::IsFinite(previousInput[0]) ? previousInput[0] : 0.0,
                                              math::IsFinite(previousInput[1]) ? previousInput[1] : 0.0);
        if (!math::IsFinite(difference[0]) || !math::IsFinite(difference[1]))
            difference = math::Double2::Of(math::IsFinite(difference[0]) ? difference[0] : 0.0,
                                           math::IsFinite(difference[1]) ? difference[1] : 0.0);
        const math::Double2 nextDiff = math::MulAdd(-(a1 * difference), correction, x - previousInput);
        if (!math::IsFinite(nextDiff[0]) || !math::IsFinite(nextDiff[1]))
            difference = math::Double2::Of(math::IsFinite(nextDiff[0]) ? math::FlushDenormal(nextDiff[0]) : 0.0,
                                           math::IsFinite(nextDiff[1]) ? math::FlushDenormal(nextDiff[1]) : 0.0);
        else
            difference = math::FlushDenormal(nextDiff);
        previousInput = x;
        const math::Double2 out = x + difference;
        if (!math::IsFinite(out[0]) || !math::IsFinite(out[1]))
            return math::Double2::Of(math::IsFinite(out[0]) ? out[0] : 0.0,
                                     math::IsFinite(out[1]) ? out[1] : 0.0);
        return out;
    }
};

} // namespace protocodus::dsp::filters
