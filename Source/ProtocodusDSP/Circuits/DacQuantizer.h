#pragma once

// Fixed-point converter quantizers, gain-ranging PGAs, branchless stochastic
// rounding with zero-deadzone absorption, and deterministic R-2R ladder DNL.
//
// 1. Truncation, uniform rounding, branchless unbiased stochastic rounding
//    with 0.5-LSB absorbing zero deadzone (`StoreStochasticZeroDeadzone`),
//    +6 dB/step gain-ranging PGA quantization (`QuantizeGainRanging`),
//    `GuardQuantBits`, and signed 8-bit multiplier coefficient quantization
//    (`QuantizeCoeff8`) from Remit (`DSP/Blocks.h`).
// 2. Deterministic zero-mean R-2R upper-8-bit MSB differential-nonlinearity
//    (DNL) ladder table (`R2rLadderTable`) and clean/colored 18-bit DAC
//    converters (float and Q23) from Trancera (`DSP/AnalogOutput.h` L491-586).
//
// Header-only C++17, zero <cmath>/<cstring>/<vector>, constexpr constants,
// alignof <= 8, NaN/Inf-sanitized.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace protocodus::dsp::circuits {

// ---------------------------------------------------------------------------
// Deterministic LCG dither stream (Numerical Recipes 32-bit LCG)
// ---------------------------------------------------------------------------

[[nodiscard]] inline std::uint32_t NextDitherU32(std::uint32_t& state) noexcept
{
    state = state * 1664525u + 1013904223u;
    return state;
}

[[nodiscard]] inline double NextDitherUnit(std::uint32_t& state) noexcept
{
    return static_cast<double>(NextDitherU32(state) >> 16) * (1.0 / 65536.0);
}

// ---------------------------------------------------------------------------
// Fixed-point storage truncation & unbiased zero-deadzone stochastic rounding
// ---------------------------------------------------------------------------

// Fixed-point storage with saturation and truncation toward zero. Truncating
// toward zero leaves silence at exact 0 (never a stuck -1 LSB limit cycle).
[[nodiscard]] inline double StoreTruncated(double x, double scale, double invScale,
                                           double lo, double hi) noexcept
{
    if (!math::IsFinite(x) || !math::IsFinite(scale) || !(scale > 0.0) || !math::IsFinite(invScale))
        return 0.0;
    const double clamped = math::Clamp(x, lo, hi);
    return math::Trunc(clamped * scale) * invScale;
}

[[nodiscard]] inline double StoreTruncated(double x, double scale) noexcept
{
    if (!math::IsFinite(scale) || !(scale > 0.0))
        return 0.0;
    const double invScale = 1.0 / scale;
    return StoreTruncated(x, scale, invScale, -1.0, 1.0 - invScale);
}

[[nodiscard]] inline math::Double2 StoreTruncatedPair(math::Double2 x, double scale, double invScale,
                                                      double lo, double hi) noexcept
{
    return math::Double2::Of(
        StoreTruncated(x[0], scale, invScale, lo, hi),
        StoreTruncated(x[1], scale, invScale, lo, hi));
}

// Unbiased stochastic rounding to the fixed-point grid, with a 0.5-LSB
// absorbing deadzone around zero (Remit `storeStochasticLimitInvR`).
//
// For |s| >= 0.5 (where s = clamped * scale): E[trunc(s + sign(s) * u)] == s
// for u ~ Uniform[0, 1), preventing premature low-level RT60 collapse while
// breaking deterministic limit cycles. For |s| < 0.5, the offset collapses to
// 0 so trunc(s) == 0 and idle/decaying tails settle to exact zero rather than
// chattering at +/- 1 LSB.
[[nodiscard]] inline double StoreStochasticZeroDeadzone(double x, double scale, double invScale,
                                                        double lo, double hi, double u) noexcept
{
    if (!math::IsFinite(x) || !math::IsFinite(scale) || !(scale > 0.0) || !math::IsFinite(invScale))
        return 0.0;
    const double clamped = math::Clamp(x, lo, hi);
    const double s = clamped * scale;
    const double uu = math::IsFinite(u) ? math::Clamp(u, 0.0, 1.0 - 1.0 / 16777216.0) : 0.0;
    const double off = (math::Abs(s) < 0.5) ? 0.0 : (s >= 0.0 ? uu : -uu);
    return math::Clamp(math::Trunc(s + off) * invScale, lo, hi);
}

[[nodiscard]] inline double StoreStochasticZeroDeadzone(double x, double scale, double invScale,
                                                        double lo, double hi, std::uint32_t& rng) noexcept
{
    return StoreStochasticZeroDeadzone(x, scale, invScale, lo, hi, NextDitherUnit(rng));
}

[[nodiscard]] inline double StoreStochasticZeroDeadzone(double x, double scale, std::uint32_t& rng) noexcept
{
    if (!math::IsFinite(scale) || !(scale > 0.0))
        return 0.0;
    const double invScale = 1.0 / scale;
    return StoreStochasticZeroDeadzone(x, scale, invScale, -1.0, 1.0 - invScale, NextDitherUnit(rng));
}

// Paired Double2 branchless unbiased stochastic rounding with 0.5-LSB zero deadzone.
[[nodiscard]] inline math::Double2 StoreStochasticZeroDeadzonePair(math::Double2 x,
                                                                   math::Double2 scale,
                                                                   math::Double2 invScale,
                                                                   math::Double2 lo,
                                                                   math::Double2 hi,
                                                                   math::Double2 u) noexcept
{
    return math::Double2::Of(
        StoreStochasticZeroDeadzone(x[0], scale[0], invScale[0], lo[0], hi[0], u[0]),
        StoreStochasticZeroDeadzone(x[1], scale[1], invScale[1], lo[1], hi[1], u[1]));
}

[[nodiscard]] inline math::Double2 StoreStochasticZeroDeadzonePair(math::Double2 x,
                                                                   double scale,
                                                                   double invScale,
                                                                   double lo,
                                                                   double hi,
                                                                   std::uint32_t& rng) noexcept
{
    const double u0 = NextDitherUnit(rng);
    const double u1 = NextDitherUnit(rng);
    return math::Double2::Of(
        StoreStochasticZeroDeadzone(x[0], scale, invScale, lo, hi, u0),
        StoreStochasticZeroDeadzone(x[1], scale, invScale, lo, hi, u1));
}

// ---------------------------------------------------------------------------
// Uniform & gain-ranging PGA converter quantizers
// ---------------------------------------------------------------------------

// Uniform two's-complement quantizer on [-scale, scale - 1] * invScale with
// nearest-integer rounding (halves away from zero) and clip reporting.
[[nodiscard]] inline double QuantizeUniform(double x, double scale, double invScale, bool& clipped) noexcept
{
    if (!math::IsFinite(x) || !math::IsFinite(scale) || !(scale > 0.0) || !math::IsFinite(invScale))
    {
        clipped = false;
        return 0.0;
    }
    clipped = (x > 1.0 || x < -1.0);
    const double v = math::Clamp(x * scale, -scale, scale - 1.0);
    return math::Trunc(v < 0.0 ? v - 0.5 : v + 0.5) * invScale;
}

[[nodiscard]] inline double QuantizeUniform(double x, double scale, double invScale) noexcept
{
    bool clipped = false;
    return QuantizeUniform(x, scale, invScale, clipped);
}

// Gain-ranging floating-point ADC/DAC quantizer (e.g., 12-bit mantissa +
// 3-range +6 dB/step programmable-gain amplifier from Remit `Blocks.h`).
//
// Each range step doubles pre-gain (+6.02 dB): range r in [0, ranges] applies
// pre-gain 2^r before uniform quantization and divides by 2^r afterward.
// Optional `pgaTolerance` models +/- 0.025% discrete resistor trim mismatch
// across the 4 PGA taps ([estimate] for 1976 vintage EMT-7 discrete ladder).
[[nodiscard]] inline double QuantizeGainRanging(double x, double scale, double invScale, int ranges,
                                                int& activeRange, bool& clipped,
                                                bool pgaTolerance = false) noexcept
{
    if (!math::IsFinite(x) || !math::IsFinite(scale) || !(scale > 0.0) || !math::IsFinite(invScale))
    {
        activeRange = 0;
        clipped = false;
        return 0.0;
    }
    // [estimate] 1976 discrete PGA resistor network tolerance (+/- 0.025% per +6 dB tap).
    constexpr double kPgaTrim[4] = { 1.0, 1.00018, 0.99980, 1.00025 };

    clipped = (x > 1.0 || x < -1.0);
    const double clamped = math::Clamp(x, -1.0, 1.0);
    const double ax = math::Abs(clamped);

    double gain = 1.0;
    double invGain = 1.0;
    int step = 0;

    if (ranges == 3)
    {
        step = (ax < 0.5 ? 1 : 0) + (ax < 0.25 ? 1 : 0) + (ax < 0.125 ? 1 : 0);
        constexpr double kGain[4] = { 1.0, 2.0, 4.0, 8.0 };
        constexpr double kInvGain[4] = { 1.0, 0.5, 0.25, 0.125 };
        gain = kGain[step];
        invGain = kInvGain[step];
    }
    else if (ranges > 0)
    {
        const int maxRanges = math::Min(ranges, 30);
        while (step < maxRanges && ax * gain < 0.5)
        {
            gain *= 2.0;
            invGain *= 0.5;
            ++step;
        }
    }

    activeRange = step;
    if (pgaTolerance)
        gain *= kPgaTrim[step & 3];

    const double v = math::Clamp(clamped * gain * scale, -scale, scale - 1.0);
    return (math::Trunc(v < 0.0 ? v - 0.5 : v + 0.5) * invScale) * invGain;
}

[[nodiscard]] inline double QuantizeGainRanging(double x, double scale, double invScale, int ranges,
                                                bool pgaTolerance = false) noexcept
{
    int activeRange = 0;
    bool clipped = false;
    return QuantizeGainRanging(x, scale, invScale, ranges, activeRange, clipped, pgaTolerance);
}

// Preserves the fractional LSB step of `bits` while adding `guardBits` of
// integer headroom (returns 0 when unquantized, `bits <= 0`).
[[nodiscard]] constexpr int GuardQuantBits(int bits, int guardBits) noexcept
{
    return bits > 0 ? bits + (guardBits > 0 ? guardBits : 0) : 0;
}

// Signed 8-bit two's-complement hardware multiplier coefficient quantization
// (1/128 grid normally; 1/512 precision below 0.25 via 4x pre-shift) [spec].
[[nodiscard]] inline double QuantizeCoeff8(double x) noexcept
{
    if (!math::IsFinite(x) || x == 0.0)
        return 0.0;
    const double scale = math::Abs(x) < 0.25 ? 512.0 : 128.0;
    const double clamped = math::Clamp(x, -128.0 / scale, 127.0 / scale);
    const double q = math::Trunc(clamped >= 0.0 ? clamped * scale + 0.5 : clamped * scale - 0.5);
    return q / scale;
}

// ---------------------------------------------------------------------------
// Deterministic zero-mean R-2R MSB DNL ladder table & 18-bit DAC converters
// ---------------------------------------------------------------------------

// Binary-weighted upper-8-bit R-2R resistor ladder differential-nonlinearity
// (DNL) lookup table (Trancera `AnalogOutput.h` L491-529).
//
// Properties guaranteed for any `seed`, `dnlLsb > 0`, and `dacBits` in [8, 24]:
//   1. Code 128 (bipolar zero) has exact 0.0 error (no standing DC offset).
//   2. The mean error across all 256 segments is exact 0.0.
//   3. The peak segment error equals `dnlLsb / 2^(dacBits - 1)`.
//   4. Bit-weights scale as 1 / sqrt(2^(7 - b)) (matching binary-weighted
//      current-source variance across the upper 8 MSBs) [estimate].
struct R2rLadderTable
{
    static constexpr std::size_t kSegments = 256;
    static constexpr int kDefaultDacBits = 18;

    std::array<double, kSegments> error {};

    // Setup-time construction from a deterministic unit seed and peak DNL in LSBs.
    void Build(std::uint32_t seed, double dnlLsb, int dacBits = kDefaultDacBits) noexcept
    {
        error.fill(0.0);
        if (!math::IsFinite(dnlLsb) || !(dnlLsb > 0.0))
            return;

        const int bits = math::Clamp(dacBits, 8, 24);
        const double fullScale = static_cast<double>(std::uint64_t { 1 } << static_cast<unsigned>(bits - 1));

        std::array<double, 8> w {};
        std::uint32_t state = seed != 0u ? seed : 1u;
        for (std::size_t b = 0; b < 8; ++b)
        {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            const double u = static_cast<double>(state & 0xffffu) / 32767.5 - 1.0;
            w[b] = u / math::Sqrt(static_cast<double>(1u << (7u - b)));
        }

        for (std::size_t s = 0; s < kSegments; ++s)
        {
            double sum = 0.0;
            for (std::size_t b = 0; b < 8; ++b)
                sum += ((s >> b) & 1u) != 0u ? w[b] : -w[b];
            error[s] = sum;
        }

        // Pin zero code (segment 128) to exact 0.0 while preserving zero mean
        // across all 256 segments (raw sum is 0, so zeroing error[128] leaves
        // sum = -error[128], compensated by +error[128]/255 on the other 255).
        const double zeroShift = error[128] / 255.0;
        double peak = 0.0;
        for (std::size_t s = 0; s < kSegments; ++s)
        {
            error[s] = (s == 128u) ? 0.0 : (error[s] + zeroShift);
            peak = math::Max(peak, math::Abs(error[s]));
        }

        if (!(peak > 0.0))
        {
            error.fill(0.0);
            return;
        }
        const double scale = (dnlLsb / fullScale) / peak;
        for (double& e : error)
            e *= scale;
    }

    // O(1) lookup by upper-8-bit offset-binary segment index (0..255).
    [[nodiscard]] double Lookup(int segment) const noexcept
    {
        return error[static_cast<std::size_t>(math::Clamp(segment, 0, 255))];
    }
};

// Clean 18-bit two's-complement DAC conversion (round halves to even via IEEE
// double shifter trick), mapping [-1, 1) onto [-131072, 131071] / 131072.
[[nodiscard]] inline double ConvertDacClean18(double x) noexcept
{
    if (!math::IsFinite(x))
        return 0.0;
    constexpr double kScale = 131072.0; // 2^17
    constexpr double kShifter = 6755399441055744.0; // 1.5 * 2^52: rounds halves to even [spec]
    const double y = x * kScale;
    if (!(math::Abs(y) < 131073.0))
        return y > 0.0 ? (131071.0 / kScale) : -1.0;
    const double r = math::Copysign((y + kShifter) - kShifter, y);
    return math::Clamp(r, -131072.0, 131071.0) / kScale;
}

// Colored 18-bit DAC conversion with floor framing, symmetric 1-LSB absorbing
// zero deadzone (so decaying floating-point tails settle to exact zero instead
// of holding at -1 LSB), and upper-8-bit R-2R resistor ladder DNL.
[[nodiscard]] inline double ConvertDacColored18(double x, const R2rLadderTable& ladder) noexcept
{
    if (!math::IsFinite(x))
        return 0.0;
    constexpr double kScale = 131072.0; // 2^17
    const double scaled = x * kScale;
    if (math::Abs(scaled) < 1.0)
        return 0.0;
    const double code = math::Clamp(math::Floor(scaled), -131072.0, 131071.0);
    const int seg = (static_cast<std::int32_t>(code) + 131072) >> 10;
    return code / kScale + ladder.Lookup(seg);
}

// Fixed-point 24-bit Q23 word to clean 18-bit DAC output (symmetric rounding
// of the 6 dropped LSBs, overflow-safe for INT32_MIN).
[[nodiscard]] inline double ConvertDacCleanQ23To18(std::int32_t word) noexcept
{
    const std::int64_t w = static_cast<std::int64_t>(word);
    const std::int64_t rounded = w >= 0 ? (w + 32) / 64 : -((-w + 32) / 64);
    const std::int64_t clamped = math::Clamp<std::int64_t>(rounded, -131072, 131071);
    return static_cast<double>(clamped) * (1.0 / 131072.0);
}

// Fixed-point 24-bit Q23 word to colored 18-bit R-2R DAC output with symmetric
// 1-LSB absorbing zero deadzone and symmetric truncation toward zero.
[[nodiscard]] inline double ConvertDacColoredQ23To18(std::int32_t word, const R2rLadderTable& ladder) noexcept
{
    if (word > -64 && word < 64)
        return 0.0;
    const std::int64_t w = static_cast<std::int64_t>(word);
    const std::int64_t trunc = w >= 0 ? (w >> 6) : -((-w) >> 6);
    const std::int64_t code = math::Clamp<std::int64_t>(trunc, -131072, 131071);
    const int seg = static_cast<int>((code + 131072) >> 10);
    return static_cast<double>(code) * (1.0 / 131072.0) + ladder.Lookup(seg);
}

} // namespace protocodus::dsp::circuits
