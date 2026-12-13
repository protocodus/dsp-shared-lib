#pragma once

// Word operations for repeatable noise. Use the raw functions for
// caller-managed state or XorShift32Noise for a seeded stream.
#include <cstdint>
#include <type_traits>

namespace protocodus::dsp::math {

// A bijection of 32-bit words. Mixes a counter or a seed without advancing
// any stream. Zero maps to zero.
[[nodiscard]] constexpr std::uint32_t Mix32(std::uint32_t value) noexcept
{
    value ^= value >> 16;
    value *= 0x7feb352du;
    value ^= value >> 15;
    value *= 0x846ca68bu;
    return value ^ (value >> 16);
}

// Marsaglia's (13, 17, 5) transition. Supply a nonzero state for a stream.
// Return the next state verbatim, including the absorbing zero.
[[nodiscard]] constexpr std::uint32_t XorShift32(std::uint32_t state) noexcept
{
    state ^= state << 13;
    state ^= state >> 17;
    return state ^ (state << 5);
}

// Signed-word float draws for string contacts and gestures. Recover a
// stalled stream *after* advancing. Preserve the word as the caller's
// state and interpret the high bit as a sign without narrowing an
// out-of-range unsigned value to int32_t. Rounding can reach both endpoints.
[[nodiscard]] constexpr float SignedXorShift32(std::uint32_t& state) noexcept
{
    const std::uint32_t word = XorShift32(state);
    state = word == 0 ? 0x6d2b79f5u : word;
    const auto sample = state < 0x80000000u ? static_cast<std::int32_t>(state)
                                            : -1 - static_cast<std::int32_t>(~state);
    return static_cast<float>(sample) * 0x1p-31f;
}

// Three independent draws with unit total variance. Sequence the state
// changes explicitly and retain the left-to-right float sum.
[[nodiscard]] constexpr float SignedXorShift32Sum3(std::uint32_t& state) noexcept
{
    const float a = SignedXorShift32(state);
    const float b = SignedXorShift32(state);
    const float c = SignedXorShift32(state);
    return (a + b) + c;
}

// Calibrated one-word streams. Unlike the raw transition, the stream
// remaps a zero seed to one. Keep all 32 bits for the double-precision
// samples so adjacent words remain distinguishable.
class XorShift32Noise
{
public:
    constexpr explicit XorShift32Noise(std::uint32_t seed = 1u) noexcept { Seed(seed); }

    constexpr void Seed(std::uint32_t seed) noexcept { state_ = seed ? seed : 1u; }

    constexpr std::uint32_t Next() noexcept { return state_ = XorShift32(state_); }
    constexpr double Unit() noexcept { return static_cast<double>(Next()) * 0x1.0p-32; }
    constexpr double Bipolar() noexcept { return static_cast<double>(Next()) * 0x1.0p-31 - 1.0; }

    // Sum three consecutive draws. The theoretical variance for three
    // independent uniform draws is one. Callers set their own scale.
    constexpr double BipolarSum3() noexcept
    {
        const double a = Bipolar();
        const double b = Bipolar();
        return (a + b) + Bipolar();
    }

private:
    std::uint32_t state_ = 1u;
};

struct UInt4;

// Numerical Recipes LCG, modulo 2^32 in each lane. Use the high bits
// for noise. The low bits have short periods.
template <class Word>
[[nodiscard]] constexpr Word Lcg32(Word state) noexcept
{
    static_assert(std::is_same_v<Word, std::uint32_t> || std::is_same_v<Word, UInt4>,
                  "Lcg32 requires uint32_t or UInt4");
    return state * 1664525u + 1013904223u;
}

} // namespace protocodus::dsp::math
