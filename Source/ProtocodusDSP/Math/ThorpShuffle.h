#pragma once

// Thorp butterfly permutation over power-of-two domains N = 2^d (d in [1, 30]).
//
// Each pass splits the N = 2^d indices into two halves, pairs element i with
// i + N/2, flips each pair conditionally on a stateless seeded hash bit, and
// riffle-interleaves the pairs:
//
//   forward(index) = ((index & (N/2 - 1)) << 1) | ((index >> (d - 1)) ^ bit)
//   inverse(index) = (((index & 1) ^ bit) << (d - 1)) | (index >> 1)
//
// Every pass is an exact bijection on {0, ..., 2^d - 1} with zero modulo or
// division operations, zero heap allocation, and exact algebraic invertibility
// (replaying the passes in reverse order with the same seed recovers the exact
// input index).
//
// [reported] Source: https://github.com/openai/math (family 238:
// https://github.com/openai/math/blob/main/CONTENTS.md#family-238).
// E. O. Thorp (1973), "Nonrandom shuffling with applications to the game of
// Faro", J. Amer. Statist. Assoc. 68(344); optimal O(log N) full-permutation
// total-variation mixing (lower bound 2d - O(1), upper bound O(d) passes;
// ThorpRecommendedPasses(d) returns 4 * d).
//
// Header-only C++17, zero <cmath>/<cstring>, zero load-time globals, alignof <= 8.

#include "ProtocodusDSP/Math/Builtins.h"

#include <cstddef>
#include <cstdint>

namespace protocodus::dsp::math {

namespace detail {

// Stateless SplitMix64 bit extractor returning 0u or 1u for (seed, pass, pair).
[[nodiscard]] constexpr std::uint32_t ThorpHashBit(std::uint64_t seed,
                                                   std::uint32_t pass,
                                                   std::uint32_t pair) noexcept
{
    std::uint64_t x = seed ^ (static_cast<std::uint64_t>(pass) * 0x9e3779b97f4a7c15ull)
                           ^ (static_cast<std::uint64_t>(pair) * 0xbf58476d1ce4e5b9ull);
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    x ^= (x >> 31);
    return static_cast<std::uint32_t>((x >> 63) & 1ull);
}

} // namespace detail

inline constexpr int kThorpMinLog2Size = 1;
inline constexpr int kThorpMaxLog2Size = 30;
inline constexpr int kThorpMaxArrayLog2Size = 24;

// Recommended number of butterfly passes for strong full-permutation mixing.
[[nodiscard]] constexpr int ThorpRecommendedPasses(int log2Size) noexcept
{
    return Clamp(log2Size, kThorpMinLog2Size, kThorpMaxLog2Size) * 4;
}

// Single forward Thorp butterfly pass on an index in [0, 2^log2Size).
// Out-of-range log2Size returns index unmodified.
[[nodiscard]] constexpr std::uint32_t ThorpForwardPass(std::uint32_t index,
                                                       int log2Size,
                                                       std::uint32_t pass,
                                                       std::uint64_t seed) noexcept
{
    if (log2Size < kThorpMinLog2Size || log2Size > kThorpMaxLog2Size)
        return index;
    const std::uint32_t mask = (1u << log2Size) - 1u;
    const std::uint32_t masked = index & mask;
    const int halfShift = log2Size - 1;
    const std::uint32_t halfMask = (1u << halfShift) - 1u;
    const std::uint32_t pair = masked & halfMask;
    const std::uint32_t side = masked >> halfShift;
    const std::uint32_t bit = detail::ThorpHashBit(seed, pass, pair);
    return (pair << 1) | (side ^ bit);
}

// Single inverse Thorp butterfly pass undoing ThorpForwardPass for the same pass and seed.
// Out-of-range log2Size returns index unmodified.
[[nodiscard]] constexpr std::uint32_t ThorpInversePass(std::uint32_t index,
                                                       int log2Size,
                                                       std::uint32_t pass,
                                                       std::uint64_t seed) noexcept
{
    if (log2Size < kThorpMinLog2Size || log2Size > kThorpMaxLog2Size)
        return index;
    const std::uint32_t mask = (1u << log2Size) - 1u;
    const std::uint32_t masked = index & mask;
    const int halfShift = log2Size - 1;
    const std::uint32_t pair = masked >> 1;
    const std::uint32_t lsb = masked & 1u;
    const std::uint32_t bit = detail::ThorpHashBit(seed, pass, pair);
    return ((lsb ^ bit) << halfShift) | pair;
}

// Composes `passes` forward Thorp passes (pass = 0 .. passes - 1).
// When passes <= 0 and log2Size is valid, returns index masked to [0, 2^log2Size).
[[nodiscard]] constexpr std::uint32_t ThorpPermuteIndex(std::uint32_t index,
                                                        int log2Size,
                                                        int passes,
                                                        std::uint64_t seed) noexcept
{
    if (log2Size < kThorpMinLog2Size || log2Size > kThorpMaxLog2Size)
        return index;
    std::uint32_t current = index & ((1u << log2Size) - 1u);
    if (passes <= 0)
        return current;
    for (int p = 0; p < passes; ++p)
        current = ThorpForwardPass(current, log2Size, static_cast<std::uint32_t>(p), seed);
    return current;
}

// Exact inverse of ThorpPermuteIndex: applies inverse passes in reverse order.
[[nodiscard]] constexpr std::uint32_t ThorpInverseIndex(std::uint32_t index,
                                                        int log2Size,
                                                        int passes,
                                                        std::uint64_t seed) noexcept
{
    if (log2Size < kThorpMinLog2Size || log2Size > kThorpMaxLog2Size)
        return index;
    std::uint32_t current = index & ((1u << log2Size) - 1u);
    if (passes <= 0)
        return current;
    for (int p = passes - 1; p >= 0; --p)
        current = ThorpInversePass(current, log2Size, static_cast<std::uint32_t>(p), seed);
    return current;
}

// Out-of-place forward shuffle of N = 2^log2Size elements from `src` to `dst`.
// No-op when pointers are null, aliased (src == dst), or log2Size outside [1, 24].
template <typename T>
inline void ThorpShuffle(const T* src,
                         T* dst,
                         int log2Size,
                         int passes,
                         std::uint64_t seed) noexcept
{
    if (src == nullptr || dst == nullptr || src == dst
        || log2Size < kThorpMinLog2Size || log2Size > kThorpMaxArrayLog2Size)
        return;
    const std::uint32_t count = 1u << log2Size;
    for (std::uint32_t i = 0u; i < count; ++i)
        dst[ThorpPermuteIndex(i, log2Size, passes, seed)] = src[i];
}

// Exact inverse of ThorpShuffle: recovers `dst[i] = src[ThorpPermuteIndex(i, ...)]`.
// No-op when pointers are null, aliased (src == dst), or log2Size outside [1, 24].
template <typename T>
inline void ThorpUnshuffle(const T* src,
                           T* dst,
                           int log2Size,
                           int passes,
                           std::uint64_t seed) noexcept
{
    if (src == nullptr || dst == nullptr || src == dst
        || log2Size < kThorpMinLog2Size || log2Size > kThorpMaxArrayLog2Size)
        return;
    const std::uint32_t count = 1u << log2Size;
    for (std::uint32_t i = 0u; i < count; ++i)
        dst[i] = src[ThorpPermuteIndex(i, log2Size, passes, seed)];
}

} // namespace protocodus::dsp::math
