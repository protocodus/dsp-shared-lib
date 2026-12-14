#pragma once

// ITU-T G.711 logarithmic PCM companding codecs and continuous mu-law / A-law
// transfer functions:
//
// 1. Exact ITU-T G.711 Table 2a/2b mu-law (`MuLawEncode` / `MuLawDecode`):
//    14-bit signed linear PCM ([-8159, +8158], bias 33) <-> 8-bit bit-inverted
//    codeword (`0xFF` = +0, `0x7F` = -0, `0x80` = +8031, `0x00` = -8031).
// 2. Exact ITU-T G.711 Table 1a/1b A-law (`ALawEncode` / `ALawDecode`):
//    13-bit signed linear PCM ([-4096, +4095]) <-> 8-bit even-bit-inverted
//    (`^ 0x55`) codeword (`0xD5` = +1, `0x55` = -1, `0xAA` = +4032, `0x2A` = -4032).
// 3. Continuous float/double mu-law (`MuLawCompress` / `MuLawExpand`, mu = 255)
//    and A-law (`ALawCompress` / `ALawExpand`, A = 87.6) with NaN->0 and
//    [-1, 1] clamping safety and zero libm calls.
//
// Header-only C++17, zero <cmath>/<cstring>/<vector>, constexpr constants,
// alignof <= 8.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"

#include <cstdint>

namespace protocodus::dsp::circuits {

// ITU-T G.711 standard parameters (spec: ITU-T Recommendation G.711, 1988).
constexpr int kMuLawBias = 33;          // spec: 14-bit linear bias (Tables 2a/2b)
constexpr int kMuLawClip = 8158;        // spec: max biased magnitude 8158 + 33 = 8191
constexpr int kALawClip = 4095;         // spec: 13-bit max positive magnitude (Tables 1a/1b)
constexpr double kMuLawDefaultMu = 255.0; // spec: ITU-T G.711 continuous mu
constexpr double kALawDefaultA = 87.6;    // spec: ITU-T G.711 continuous A

// ---------------------------------------------------------------------------
// ITU-T G.711 mu-law (14-bit signed linear <-> 8-bit bit-inverted uint8_t)
// ---------------------------------------------------------------------------

[[nodiscard]] constexpr std::uint8_t MuLawEncode(std::int16_t pcm14) noexcept
{
    const bool negative = pcm14 < 0;
    // Follows Sun/CCITT reference g711.c two's-complement magnitude (-pcm14),
    // distinct from ALawEncode below which follows ITU-T G.191 / Sun g711.c
    // one's-complement magnitude (-pcm13 - 1). Unsigned negation avoids signed
    // overflow UB on INT16_MIN.
    std::uint32_t mag = negative
        ? (0u - static_cast<std::uint32_t>(static_cast<std::int32_t>(pcm14)))
        : static_cast<std::uint32_t>(static_cast<std::int32_t>(pcm14));
    if (mag > static_cast<std::uint32_t>(kMuLawClip))
        mag = static_cast<std::uint32_t>(kMuLawClip);

    const std::uint32_t biased = mag + static_cast<std::uint32_t>(kMuLawBias); // in [33, 8191]
    std::uint32_t chord = 0u;
    std::uint32_t shifted = biased >> 6; // >= 1 for chord >= 1
    while (shifted != 0u && chord < 7u)
    {
        shifted >>= 1;
        ++chord;
    }
    const std::uint32_t mantissa = (biased >> (chord + 1u)) & 0x0Fu;
    const std::uint32_t signBit = negative ? 0x80u : 0x00u;
    return static_cast<std::uint8_t>(~(signBit | (chord << 4) | mantissa));
}

[[nodiscard]] constexpr std::int16_t MuLawDecode(std::uint8_t code) noexcept
{
    const std::uint32_t inv = static_cast<std::uint8_t>(~code);
    const bool negative = (inv & 0x80u) != 0u;
    const std::uint32_t chord = (inv >> 4) & 0x07u;
    const std::uint32_t mantissa = inv & 0x0Fu;
    const std::int32_t mag = static_cast<std::int32_t>((((mantissa << 1) | 0x21u) << chord)) - kMuLawBias;
    return static_cast<std::int16_t>(negative ? -mag : mag);
}

// ---------------------------------------------------------------------------
// ITU-T G.711 A-law (13-bit signed linear <-> 8-bit 0x55-XOR uint8_t)
// ---------------------------------------------------------------------------

[[nodiscard]] constexpr std::uint8_t ALawEncode(std::int16_t pcm13) noexcept
{
    const bool positive = pcm13 >= 0;
    // ITU-T G.711 Table 1b / G.191 one's-complement magnitude for negative 13-bit
    // PCM (-1 -> 0, -2 -> 1, ..., -4096 -> 4095); unsigned negation avoids UB on INT16_MIN.
    std::uint32_t mag = positive
        ? static_cast<std::uint32_t>(static_cast<std::int32_t>(pcm13))
        : ((0u - static_cast<std::uint32_t>(static_cast<std::int32_t>(pcm13))) - 1u);
    if (mag > static_cast<std::uint32_t>(kALawClip))
        mag = static_cast<std::uint32_t>(kALawClip);

    std::uint32_t chord = 0u;
    std::uint32_t mantissa = 0u;
    if (mag < 32u)
    {
        chord = 0u;
        mantissa = (mag >> 1) & 0x0Fu;
    }
    else
    {
        chord = 1u;
        std::uint32_t shifted = mag >> 6;
        while (shifted != 0u && chord < 7u)
        {
            shifted >>= 1;
            ++chord;
        }
        mantissa = (mag >> chord) & 0x0Fu;
    }
    const std::uint32_t signBit = positive ? 0x80u : 0x00u;
    return static_cast<std::uint8_t>((signBit | (chord << 4) | mantissa) ^ 0x55u);
}

[[nodiscard]] constexpr std::int16_t ALawDecode(std::uint8_t code) noexcept
{
    const std::uint32_t raw = static_cast<std::uint32_t>(code ^ 0x55u);
    const bool positive = (raw & 0x80u) != 0u;
    const std::uint32_t chord = (raw >> 4) & 0x07u;
    const std::uint32_t mantissa = raw & 0x0Fu;
    const std::int32_t mag = (chord == 0u)
        ? static_cast<std::int32_t>((mantissa << 1) | 1u)
        : static_cast<std::int32_t>(((mantissa << 1) | 0x21u) << (chord - 1u));
    return static_cast<std::int16_t>(positive ? mag : -mag);
}

// ---------------------------------------------------------------------------
// Continuous mu-law & A-law companding (double & float, NaN/clamp safe)
// ---------------------------------------------------------------------------

[[nodiscard]] inline double MuLawCompress(double x, double mu = kMuLawDefaultMu) noexcept
{
    if (x != x)
        return 0.0;
    const double clamped = math::Clamp(x, -1.0, 1.0);
    if (!math::IsFinite(mu) || !(mu > 0.0))
        return clamped;
    const double a = math::Abs(clamped);
    if (a == 1.0)
        return clamped;
    const double y = math::Log1p(mu * a) / math::Log1p(mu);
    return math::Copysign(y, clamped);
}

[[nodiscard]] inline double MuLawExpand(double y, double mu = kMuLawDefaultMu) noexcept
{
    if (y != y)
        return 0.0;
    const double clamped = math::Clamp(y, -1.0, 1.0);
    if (!math::IsFinite(mu) || !(mu > 0.0))
        return clamped;
    const double a = math::Abs(clamped);
    if (a == 1.0)
        return clamped;
    const double x = math::Expm1(a * math::Log1p(mu)) / mu;
    return math::Copysign(x, clamped);
}

[[nodiscard]] inline float MuLawCompress(float x, float mu = static_cast<float>(kMuLawDefaultMu)) noexcept
{
    return static_cast<float>(MuLawCompress(static_cast<double>(x), static_cast<double>(mu)));
}

[[nodiscard]] inline float MuLawExpand(float y, float mu = static_cast<float>(kMuLawDefaultMu)) noexcept
{
    return static_cast<float>(MuLawExpand(static_cast<double>(y), static_cast<double>(mu)));
}

[[nodiscard]] inline double ALawCompress(double x, double aParam = kALawDefaultA) noexcept
{
    if (x != x)
        return 0.0;
    const double clamped = math::Clamp(x, -1.0, 1.0);
    if (!math::IsFinite(aParam) || !(aParam >= 1.0))
        return clamped;
    const double ax = math::Abs(clamped);
    if (ax == 1.0)
        return clamped;
    const double invDenom = 1.0 / (1.0 + math::Log(aParam));
    const double y = (ax * aParam < 1.0)
        ? (aParam * ax * invDenom)
        : ((1.0 + math::Log(aParam * ax)) * invDenom);
    return math::Copysign(y, clamped);
}

[[nodiscard]] inline double ALawExpand(double y, double aParam = kALawDefaultA) noexcept
{
    if (y != y)
        return 0.0;
    const double clamped = math::Clamp(y, -1.0, 1.0);
    if (!math::IsFinite(aParam) || !(aParam >= 1.0))
        return clamped;
    const double ay = math::Abs(clamped);
    if (ay == 1.0)
        return clamped;
    const double denom = 1.0 + math::Log(aParam);
    const double threshold = 1.0 / denom;
    const double x = (ay < threshold)
        ? (ay * denom / aParam)
        : (math::Exp(ay * denom - 1.0) / aParam);
    return math::Copysign(x, clamped);
}

[[nodiscard]] inline float ALawCompress(float x, float aParam = static_cast<float>(kALawDefaultA)) noexcept
{
    return static_cast<float>(ALawCompress(static_cast<double>(x), static_cast<double>(aParam)));
}

[[nodiscard]] inline float ALawExpand(float y, float aParam = static_cast<float>(kALawDefaultA)) noexcept
{
    return static_cast<float>(ALawExpand(static_cast<double>(y), static_cast<double>(aParam)));
}

} // namespace protocodus::dsp::circuits
