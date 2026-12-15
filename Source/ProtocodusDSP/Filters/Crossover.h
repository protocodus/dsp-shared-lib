#pragma once

// Phase-coherent 3-band Linkwitz-Riley crossover and zero-latency dynamic
// 3-band shelf EQ in stereo Double2, built on Filters/TptStateVariable.h.
//
// Components:
//   - Lr4ThreeBandSplitter: 24 dB/oct (4th-order Linkwitz-Riley) stereo 3-band
//     splitter using cascaded Butterworth (Q = 1/sqrt(2)) TPT SVF sections plus
//     a 2nd-order Butterworth allpass on the low band at fHigh so the band sum
//     (low + mid + high) equals A_low(z) * A_high(z) with exact 0.000 dB flat
//     magnitude from DC to Nyquist, -6.02 dB at each crossover point, and
//     zero-transient DC steady-state Prime().
//   - DynamicThreeBandEq: 12 dB/oct zero-latency 3-band dynamic EQ using TPT
//     SVF LowShelf + HighShelf sections with gain-ratio caching; reduces to
//     exact unity H(z) == 1 (0 dB, 0 deg phase) when all band gains match.
//
// Provenance:
//   Promoted from Remix 2.0 MixingAlgorithms.h (Lr4ThreeBandSplitter and
//   DynamicThreeBandEq).
//
// Invariants:
//   - Header-only C++17, JUCE-free, zero <cmath>/<cstring>/<complex>/<vector>.
//   - Compiles with -Wall -Wextra -Werror -fno-builtin -fno-exceptions -fno-rtti.
//   - Zero load-time globals, alignof <= 8, O(1) audio-thread-safe Reset/Clear.

#include "ProtocodusDSP/Filters/TptStateVariable.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"

namespace protocodus::dsp::filters {

// Phase-coherent 4th-order Linkwitz-Riley (24 dB/oct) 3-band stereo splitter.
//
// Topology:
//   LP4_low(x)  = LP2(fLow)  -> LP2(fLow)  -> AP2(fHigh)  ==> low
//   HP4_low(x)  = HP2(fLow)  -> HP2(fLow)                 ==> midHigh
//   LP4_high    = LP2(fHigh) -> LP2(fHigh) on midHigh     ==> mid
//   HP4_high    = HP2(fHigh) -> HP2(fHigh) on midHigh     ==> high
//
// Because LP4 + HP4 at each split sums to a 2nd-order Butterworth allpass A(z)
// (|A(e^{jw})| == 1 everywhere), aligning `low` with AP2(fHigh) makes:
//   low + mid + high = (LP4_low + HP4_low) * AP2_high = A_low(z) * A_high(z),
// giving exact 0.000 dB flat summed magnitude across [0, Nyquist].
class Lr4ThreeBandSplitter
{
public:
    static constexpr double kButterworthQ = 0.5 * math::kSqrt2;      // [spec] 1 / sqrt(2), maximally flat 2nd-order LP/HP
    static constexpr double kButterworthDamping = math::kSqrt2;      // [spec] 1 / Q = sqrt(2)
    // Crossover range clamps matching Remix 2.0 MixingAlgorithms.h (prevents sub-audio
    // integrator stalling and Nyquist prewarp crowding while keeping low/high well separated).
    static constexpr double kMinLowHz = 40.0;                        // [estimate] Remix 2.0 MixingAlgorithms.h L78
    static constexpr double kMaxLowSampleRateRatio = 0.15;           // [estimate] Remix 2.0 MixingAlgorithms.h L78
    static constexpr double kMinHighToLowRatio = 2.0;                // [estimate] Remix 2.0 MixingAlgorithms.h L79
    static constexpr double kMaxHighSampleRateRatio = 0.40;          // [estimate] Remix 2.0 MixingAlgorithms.h L79
    // Remix 2.0 normalized character macro mapping (0..1 -> 80..400 Hz low, 12x high).
    static constexpr double kRemixCharacterMinLowHz = 80.0;          // [estimate] Remix 2.0 MixingAlgorithms.h L114
    static constexpr double kRemixCharacterLowSpan = 5.0;            // [estimate] Remix 2.0 MixingAlgorithms.h L114
    static constexpr double kRemixCharacterHighToLowRatio = 12.0;    // [estimate] Remix 2.0 MixingAlgorithms.h L115

    struct Bands
    {
        math::Double2 low {};
        math::Double2 mid {};
        math::Double2 high {};
    };

    void Prepare(double sampleRate, double fLowHz, double fHighHz) noexcept
    {
        sampleRate_ = (math::IsFinite(sampleRate) && sampleRate > 0.0) ? sampleRate : 44100.0;
        lastCharacter_ = -1.0;
        SetCrossoverFrequencies(fLowHz, fHighHz);
        Clear();
    }

    // Convenience preparation using Remix 2.0's normalized character macro in [0, 1]:
    // low split sweeps 80..400 Hz (character 0.5 -> ~178.9 Hz), high split = 12 * fLow.
    void PrepareCharacter(double sampleRate, double character) noexcept
    {
        sampleRate_ = (math::IsFinite(sampleRate) && sampleRate > 0.0) ? sampleRate : 44100.0;
        lastCharacter_ = -1.0;
        UpdateCrossovers(character);
        Clear();
    }

    void Clear() noexcept
    {
        const math::Double2 zero = math::Double2::Splat(0.0);
        lp1Ic1_ = lp1Ic2_ = lp2Ic1_ = lp2Ic2_ = zero;
        hp1Ic1_ = hp1Ic2_ = zero;
        midLp1Ic1_ = midLp1Ic2_ = midLp2Ic1_ = midLp2Ic2_ = zero;
        hpHigh2Ic1_ = hpHigh2Ic2_ = zero;
        apLowIc1_ = apLowIc2_ = zero;
    }

    void Reset() noexcept { Clear(); }

    // Initialize TPT integrators at exact DC steady state for constant input `x`
    // so a newly activated splitter produces {low = x, mid = 0, high = 0} with
    // zero startup transient on DC / slow signals.
    void Prime(math::Double2 x) noexcept
    {
        const math::Double2 safe = math::Double2::Of(
            math::IsFinite(x[0]) ? x[0] : 0.0,
            math::IsFinite(x[1]) ? x[1] : 0.0);
        const math::Double2 zero = math::Double2::Splat(0.0);
        lp1Ic1_ = zero;
        lp1Ic2_ = safe;
        lp2Ic1_ = zero;
        lp2Ic2_ = safe;
        hp1Ic1_ = zero;
        hp1Ic2_ = zero;
        midLp1Ic1_ = midLp1Ic2_ = midLp2Ic1_ = midLp2Ic2_ = zero;
        hpHigh2Ic1_ = hpHigh2Ic2_ = zero;
        apLowIc1_ = zero;
        apLowIc2_ = safe;
    }

    void UpdateCrossovers(double character) noexcept
    {
        const double c = math::IsFinite(character) ? math::Clamp(character, 0.0, 1.0) : 0.5;
        if (c == lastCharacter_)
            return;
        lastCharacter_ = c;
        const double maxLow = kMaxLowSampleRateRatio * sampleRate_;
        const double minLow = math::Min(kMinLowHz, maxLow);
        const double fLow = math::Clamp(
            kRemixCharacterMinLowHz * math::Pow(kRemixCharacterLowSpan, c),
            minLow, maxLow);
        const double maxHigh = kMaxHighSampleRateRatio * sampleRate_;
        const double minHigh = math::Min(fLow * kMinHighToLowRatio, maxHigh);
        const double fHigh = math::Clamp(
            fLow * kRemixCharacterHighToLowRatio,
            minHigh, maxHigh);
        ApplyCrossoverFrequencies(fLow, fHigh);
    }

    void SetCrossoverFrequencies(double fLowHz, double fHighHz) noexcept
    {
        lastCharacter_ = -1.0;
        ApplyCrossoverFrequencies(fLowHz, fHighHz);
    }

    Bands Process(math::Double2 x) noexcept
    {
        const math::Double2 safeX = math::Double2::Of(
            math::IsFinite(x[0]) ? x[0] : 0.0,
            math::IsFinite(x[1]) ? x[1] : 0.0);
        auto flush = [](math::Double2 v) noexcept { return math::FlushTiny(v, 1.0e-100); };

        // Low split: cascaded 2nd-order Butterworth LP (LP4) and HP (HP4) at fLow.
        const auto lp1 = cLow_.Process(safeX, lp1Ic1_, lp1Ic2_, flush);
        const auto lp2 = cLow_.Process(lp1.low, lp2Ic1_, lp2Ic2_, flush);
        const auto hp1 = cLow_.Process(lp1.high, hp1Ic1_, hp1Ic2_, flush);
        const math::Double2 midHigh = hp1.high;

        // High split: split midHigh at fHigh into LR4 mid and LR4 high.
        const auto m1 = cHigh_.Process(midHigh, midLp1Ic1_, midLp1Ic2_, flush);
        const auto m2 = cHigh_.Process(m1.low, midLp2Ic1_, midLp2Ic2_, flush);
        const auto h2 = cHigh_.Process(m1.high, hpHigh2Ic1_, hpHigh2Ic2_, flush);

        // Phase-align low band with 2nd-order Butterworth allpass at fHigh so
        // lowAligned + mid + high has exact 0.000 dB flat summed magnitude.
        const math::Double2 lowAligned = apHigh_.Process(lp2.low, apLowIc1_, apLowIc2_, flush);
        return {lowAligned, m2.low, h2.high};
    }

    void Settle() noexcept
    {
        auto rest = [](math::Double2& v) noexcept { v = math::FlushTiny(v, 1.0e-80); };
        rest(lp1Ic1_); rest(lp1Ic2_); rest(lp2Ic1_); rest(lp2Ic2_);
        rest(hp1Ic1_); rest(hp1Ic2_);
        rest(midLp1Ic1_); rest(midLp1Ic2_); rest(midLp2Ic1_); rest(midLp2Ic2_);
        rest(hpHigh2Ic1_); rest(hpHigh2Ic2_);
        rest(apLowIc1_); rest(apLowIc2_);
    }

    double SampleRate() const noexcept { return sampleRate_; }
    double LowCutoffHz() const noexcept { return fLowHz_; }
    double HighCutoffHz() const noexcept { return fHighHz_; }

private:
    void ApplyCrossoverFrequencies(double fLowHz, double fHighHz) noexcept
    {
        const double rawLow = math::IsFinite(fLowHz) ? fLowHz : 180.0;
        const double rawHigh = math::IsFinite(fHighHz) ? fHighHz : 2200.0;
        const double maxLow = kMaxLowSampleRateRatio * sampleRate_;
        const double minLow = math::Min(kMinLowHz, maxLow);
        fLowHz_ = math::Clamp(rawLow, minLow, maxLow);
        const double maxHigh = kMaxHighSampleRateRatio * sampleRate_;
        const double minHigh = math::Min(fLowHz_ * kMinHighToLowRatio, maxHigh);
        fHighHz_ = math::Clamp(rawHigh, minHigh, maxHigh);

        const math::Double2 g = math::Tan(math::Double2::Of(fLowHz_, fHighHz_) * (math::kPi / sampleRate_));
        const double gLow = g[0];
        const double gHigh = g[1];
        cLow_ = TptSvfCoefficients<math::Double2>::FromPrewarped(gLow, kButterworthDamping);
        cHigh_ = TptSvfCoefficients<math::Double2>::FromPrewarped(gHigh, kButterworthDamping);
        apHigh_ = TptSvfSection<math::Double2>::FromPrewarped(
            TptSvfMode::AllPass,
            math::Double2::Splat(gHigh),
            math::Double2::Splat(kButterworthQ));
    }

    double sampleRate_ = 44100.0;
    double fLowHz_ = 180.0;
    double fHighHz_ = 2200.0;
    double lastCharacter_ = -1.0;
    TptSvfCoefficients<math::Double2> cLow_ {};
    TptSvfCoefficients<math::Double2> cHigh_ {};
    TptSvfSection<math::Double2> apHigh_ {};
    math::Double2 lp1Ic1_ {}, lp1Ic2_ {}, lp2Ic1_ {}, lp2Ic2_ {};
    math::Double2 hp1Ic1_ {}, hp1Ic2_ {};
    math::Double2 midLp1Ic1_ {}, midLp1Ic2_ {}, midLp2Ic1_ {}, midLp2Ic2_ {};
    math::Double2 hpHigh2Ic1_ {}, hpHigh2Ic2_ {};
    math::Double2 apLowIc1_ {}, apLowIc2_ {};
};

static_assert(alignof(Lr4ThreeBandSplitter) <= 8,
              "Lr4ThreeBandSplitter alignment must stay <= 8 bytes for Rack heap");

// 12 dB/oct zero-latency 3-band dynamic EQ using TPT SVF LowShelf + HighShelf
// in stereo Double2. Reduces to exact unity H(z) == 1 (0 dB, 0 deg phase) when
// gLow == gMid == gHigh == 1, and tracks unity state while muted (maxG <= 0)
// so re-opening gains produces no discontinuity.
class DynamicThreeBandEq
{
public:
    static constexpr double kShelfQ = 0.5 * math::kSqrt2;        // [spec] Butterworth shelf Q = 1 / sqrt(2)
    static constexpr double kMinLowHz = 40.0;                    // [estimate] Remix 2.0 MixingAlgorithms.h L186
    static constexpr double kMaxLowSampleRateRatio = 0.15;       // [estimate] Remix 2.0 MixingAlgorithms.h L186
    static constexpr double kMinHighToLowRatio = 2.0;            // [estimate] Remix 2.0 MixingAlgorithms.h L187
    static constexpr double kMaxHighSampleRateRatio = 0.40;      // [estimate] Remix 2.0 MixingAlgorithms.h L187
    // Relative shelf ratio bounds (-20 dB .. +20 dB) around the mid base gain,
    // matching Remix 2.0 MixingAlgorithms.h L224-226 to avoid extreme Q/pole crowding.
    static constexpr double kMinBaseToMaxRatio = 0.1;            // [estimate] Remix 2.0 MixingAlgorithms.h L224
    static constexpr double kMinShelfRatio = 0.1;                // [estimate] Remix 2.0 MixingAlgorithms.h L225 (-20 dB)
    static constexpr double kMaxShelfRatio = 10.0;               // [estimate] Remix 2.0 MixingAlgorithms.h L225 (+20 dB)

    void Prepare(double sampleRate, double fLowHz, double fHighHz) noexcept
    {
        sampleRate_ = (math::IsFinite(sampleRate) && sampleRate > 0.0) ? sampleRate : 44100.0;
        SetCrossoverFrequencies(fLowHz, fHighHz);
        Clear();
    }

    void SetCrossoverFrequencies(double fLowHz, double fHighHz) noexcept
    {
        const double rawLow = math::IsFinite(fLowHz) ? fLowHz : 180.0;
        const double rawHigh = math::IsFinite(fHighHz) ? fHighHz : 2200.0;
        const double maxLow = kMaxLowSampleRateRatio * sampleRate_;
        const double minLow = math::Min(kMinLowHz, maxLow);
        fLowHz_ = math::Clamp(rawLow, minLow, maxLow);
        const double maxHigh = kMaxHighSampleRateRatio * sampleRate_;
        const double minHigh = math::Min(fLowHz_ * kMinHighToLowRatio, maxHigh);
        fHighHz_ = math::Clamp(rawHigh, minHigh, maxHigh);
        const math::Double2 g = math::Tan(math::Double2::Of(fLowHz_, fHighHz_) * (math::kPi / sampleRate_));
        gLow_ = g[0];
        gHigh_ = g[1];
        unityLow_ = BroadcastSection(
            TptSvfSection<double>::FromPrewarped(TptSvfMode::LowShelf, gLow_, kShelfQ, 1.0));
        unityHigh_ = BroadcastSection(
            TptSvfSection<double>::FromPrewarped(TptSvfMode::HighShelf, gHigh_, kShelfQ, 1.0));
        // Invalidate cached dynamic sections so next Process recomputes at new corners.
        lastRatioLow_ = -1.0;
        lastRatioHigh_ = -1.0;
    }

    void Clear() noexcept
    {
        const math::Double2 zero = math::Double2::Splat(0.0);
        lowIc1_ = lowIc2_ = highIc1_ = highIc2_ = zero;
        secLow_ = unityLow_;
        secHigh_ = unityHigh_;
        lastRatioLow_ = 1.0;
        lastRatioHigh_ = 1.0;
    }

    void Reset() noexcept { Clear(); }

    void Prime(math::Double2 x) noexcept
    {
        const math::Double2 safe = math::Double2::Of(
            math::IsFinite(x[0]) ? x[0] : 0.0,
            math::IsFinite(x[1]) ? x[1] : 0.0);
        const math::Double2 zero = math::Double2::Splat(0.0);
        lowIc1_ = zero;
        lowIc2_ = safe;
        highIc1_ = zero;
        highIc2_ = safe;
        secLow_ = unityLow_;
        secHigh_ = unityHigh_;
        lastRatioLow_ = 1.0;
        lastRatioHigh_ = 1.0;
    }

    // Apply linear band gains (gLow, gMid, gHigh >= 0). Relative shelf ratios
    // are bounded to [kMinShelfRatio, kMaxShelfRatio] (-20 dB .. +20 dB) around
    // the mid base gain.
    math::Double2 Process(math::Double2 x, double gLow, double gMid, double gHigh) noexcept
    {
        const math::Double2 safeX = math::Double2::Of(
            math::IsFinite(x[0]) ? x[0] : 0.0,
            math::IsFinite(x[1]) ? x[1] : 0.0);
        const double lGain = (math::IsFinite(gLow) && gLow > 0.0) ? gLow : 0.0;
        const double mGain = (math::IsFinite(gMid) && gMid > 0.0) ? gMid : 0.0;
        const double hGain = (math::IsFinite(gHigh) && gHigh > 0.0) ? gHigh : 0.0;
        const double maxG = math::Max(lGain, math::Max(mGain, hGain));
        auto flush = [](math::Double2 v) noexcept { return math::FlushTiny(v, 1.0e-100); };

        if (maxG <= 0.0)
        {
            const math::Double2 y1 = unityLow_.Process(safeX, lowIc1_, lowIc2_, flush);
            (void)unityHigh_.Process(y1, highIc1_, highIc2_, flush);
            return math::Double2::Splat(0.0);
        }

        const double base = math::Max(mGain, kMinBaseToMaxRatio * maxG);
        const double ratioLow = math::Clamp(lGain / base, kMinShelfRatio, kMaxShelfRatio);
        const double ratioHigh = math::Clamp(hGain / base, kMinShelfRatio, kMaxShelfRatio);

        const TptSvfSection<math::Double2>& activeLow = (ratioLow == 1.0)
            ? unityLow_
            : (ratioLow == lastRatioLow_
                  ? secLow_
                  : (lastRatioLow_ = ratioLow,
                     secLow_ = BroadcastSection(TptSvfSection<double>::FromPrewarped(
                         TptSvfMode::LowShelf, gLow_, kShelfQ, math::Sqrt(ratioLow)))));

        const TptSvfSection<math::Double2>& activeHigh = (ratioHigh == 1.0)
            ? unityHigh_
            : (ratioHigh == lastRatioHigh_
                  ? secHigh_
                  : (lastRatioHigh_ = ratioHigh,
                     secHigh_ = BroadcastSection(TptSvfSection<double>::FromPrewarped(
                         TptSvfMode::HighShelf, gHigh_, kShelfQ, math::Sqrt(ratioHigh)))));

        const math::Double2 y1 = activeLow.Process(safeX, lowIc1_, lowIc2_, flush);
        const math::Double2 y2 = activeHigh.Process(y1, highIc1_, highIc2_, flush);
        return y2 * base;
    }

    void Settle() noexcept
    {
        auto rest = [](math::Double2& v) noexcept { v = math::FlushTiny(v, 1.0e-80); };
        rest(lowIc1_);
        rest(lowIc2_);
        rest(highIc1_);
        rest(highIc2_);
    }

    double SampleRate() const noexcept { return sampleRate_; }
    double LowCutoffHz() const noexcept { return fLowHz_; }
    double HighCutoffHz() const noexcept { return fHighHz_; }

private:
    static TptSvfSection<math::Double2> BroadcastSection(const TptSvfSection<double>& s) noexcept
    {
        return {
            math::Double2::Splat(s.a1), math::Double2::Splat(s.a2), math::Double2::Splat(s.a3),
            math::Double2::Splat(s.m0), math::Double2::Splat(s.m1), math::Double2::Splat(s.m2),
        };
    }

    double sampleRate_ = 44100.0;
    double fLowHz_ = 180.0;
    double fHighHz_ = 2200.0;
    double gLow_ = 0.01;
    double gHigh_ = 0.15;
    double lastRatioLow_ = 1.0;
    double lastRatioHigh_ = 1.0;
    TptSvfSection<math::Double2> unityLow_ {};
    TptSvfSection<math::Double2> unityHigh_ {};
    TptSvfSection<math::Double2> secLow_ {};
    TptSvfSection<math::Double2> secHigh_ {};
    math::Double2 lowIc1_ {}, lowIc2_ {}, highIc1_ {}, highIc2_ {};
};

static_assert(alignof(DynamicThreeBandEq) <= 8,
              "DynamicThreeBandEq alignment must stay <= 8 bytes for Rack heap");

} // namespace protocodus::dsp::filters
