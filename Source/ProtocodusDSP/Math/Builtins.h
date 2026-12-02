#pragma once

// Arithmetic that stays one instruction in every build.
//
// The Rack Extension toolchain compiles with -fno-builtin, under which the
// SDK's libc++ turns std::sqrt, std::fabs and friends into calls into its own
// libc bitcode (its sqrt is a bit-serial software routine). The __builtin_
// forms are the same correctly rounded IEEE operations in line. Where math
// errno is on (clang's default on Linux), clang still calls libm for
// __builtin_sqrt to set errno on a negative argument, so the elementwise
// builtin, the bare instruction, is preferred where it exists. memcpy is a
// library call under -fno-builtin too, so bits move with __builtin_bit_cast.
//
// Floor and round are not the builtins: below SSE4.1, the baseline x86-64 the
// Rack builds for, clang lowers __builtin_floor, __builtin_round and their
// kin to calls into the C library (checked with clang 18, -fno-builtin). The
// ones here use the truncating conversion, which is one instruction
// everywhere, and give the C library's results bit for bit.
//
// Gathered from Oregana's, Respira's and Aculyre's DspMath.h, Binaurel's
// Builtins.h and Retra's RetraMath.h, which all carried the same rule.

#include <cmath>
#include <cstdint>
#include <cstring>

namespace protocodus::dsp::math {

#if defined(__clang__) && defined(__has_builtin)
#if __has_builtin(__builtin_elementwise_sqrt)
#define PROTOCODUSDSP_ELEMENTWISE_SQRT 1
#endif
#endif

#if defined(__GNUC__) || defined(__clang__)
#if defined(PROTOCODUSDSP_ELEMENTWISE_SQRT)
inline float Sqrt(float x) noexcept { return __builtin_elementwise_sqrt(x); }
inline double Sqrt(double x) noexcept { return __builtin_elementwise_sqrt(x); }
#else
inline float Sqrt(float x) noexcept { return __builtin_sqrtf(x); }
inline double Sqrt(double x) noexcept { return __builtin_sqrt(x); }
#endif
inline float Abs(float x) noexcept { return __builtin_fabsf(x); }
inline double Abs(double x) noexcept { return __builtin_fabs(x); }
inline float Copysign(float magnitude, float sign) noexcept { return __builtin_copysignf(magnitude, sign); }
inline double Copysign(double magnitude, double sign) noexcept { return __builtin_copysign(magnitude, sign); }
inline bool IsFinite(float x) noexcept { return __builtin_isfinite(x); }
inline bool IsFinite(double x) noexcept { return __builtin_isfinite(x); }
inline std::uint64_t BitsOf(double x) noexcept { return __builtin_bit_cast(std::uint64_t, x); }
inline double DoubleFromBits(std::uint64_t bits) noexcept { return __builtin_bit_cast(double, bits); }
inline std::uint32_t BitsOf(float x) noexcept { return __builtin_bit_cast(std::uint32_t, x); }
inline float FloatFromBits(std::uint32_t bits) noexcept { return __builtin_bit_cast(float, bits); }
#else
inline float Sqrt(float x) noexcept { return std::sqrt(x); }
inline double Sqrt(double x) noexcept { return std::sqrt(x); }
inline float Abs(float x) noexcept { return std::fabs(x); }
inline double Abs(double x) noexcept { return std::fabs(x); }
inline float Copysign(float magnitude, float sign) noexcept { return std::copysign(magnitude, sign); }
inline double Copysign(double magnitude, double sign) noexcept { return std::copysign(magnitude, sign); }
inline bool IsFinite(float x) noexcept { return std::isfinite(x); }
inline bool IsFinite(double x) noexcept { return std::isfinite(x); }
inline std::uint64_t BitsOf(double x) noexcept { std::uint64_t b; std::memcpy(&b, &x, sizeof b); return b; }
inline double DoubleFromBits(std::uint64_t bits) noexcept { double x; std::memcpy(&x, &bits, sizeof x); return x; }
inline std::uint32_t BitsOf(float x) noexcept { std::uint32_t b; std::memcpy(&b, &x, sizeof b); return b; }
inline float FloatFromBits(std::uint32_t bits) noexcept { float x; std::memcpy(&x, &bits, sizeof x); return x; }
#endif

template <typename T> constexpr T Min(T a, T b) noexcept { return a < b ? a : b; }
template <typename T> constexpr T Max(T a, T b) noexcept { return a > b ? a : b; }
template <typename T> constexpr T Clamp(T x, T low, T high) noexcept { return x < low ? low : (x > high ? high : x); }

// The largest integer not above x, for |x| < 2^31.
inline int FloorToInt(double x) noexcept
{
    const int truncated = static_cast<int>(x);
    return truncated - (x < static_cast<double>(truncated) ? 1 : 0);
}

// The nearest integer, halves away from zero, for |x| < 2^31. Not x + 0.5
// truncated: that sum rounds 0.49999999999999994 up to 1.
inline int RoundToInt(double x) noexcept
{
    const int t = static_cast<int>(x);
    const double fraction = x - static_cast<double>(t); // exact
    return t + (fraction >= 0.5 ? 1 : 0) - (fraction <= -0.5 ? 1 : 0);
}

// trunc, floor, ceil and round (halves away from zero) of any double, bit
// for bit the C library's, signed zeros, infinities and NaN included. A
// double of magnitude 2^52 or more has no fraction and comes back as it is;
// below that the 64-bit conversion drops the fraction exactly, and the sign
// is put back so that -0.5 truncates to -0. On arm64, where the builtins are
// one instruction, these are about four.
inline double Trunc(double x) noexcept
{
    if (!(Abs(x) < 4503599627370496.0)) // 2^52; also NaN
        return x;
    return Copysign(static_cast<double>(static_cast<std::int64_t>(x)), x);
}

inline double Floor(double x) noexcept
{
    const double t = Trunc(x);
    return t > x ? t - 1.0 : t;
}

inline double Ceil(double x) noexcept
{
    const double t = Trunc(x);
    return t < x ? t + 1.0 : t;
}

// After Press78's round, which was checked against std::round on 150M values.
// x - t is exact: t is x with its fraction bits cleared.
inline double Round(double x) noexcept
{
    double t = Trunc(x);
    if (Abs(x - t) >= 0.5)
        t += Copysign(1.0, x);
    return Copysign(t, x);
}

// Flush tiny magnitudes well before IEEE-754 subnormals (< 2.225e-308) to
// avoid denormal slowdowns on silent tails. 1e-100 is -2000 dBFS.
inline double FlushDenormal(double x) noexcept { return Abs(x) < 1.0e-100 ? 0.0 : x; }
inline float FlushDenormal(float x) noexcept { return Abs(x) < 1.0e-20f ? 0.0f : x; }

// 2^n exactly, for -1022 <= n <= 1023 (the normal range).
inline double PowerOfTwo(int n) noexcept
{
    return DoubleFromBits(static_cast<std::uint64_t>(n + 1023) << 52);
}

constexpr double kPi = 3.14159265358979323846;
constexpr double kTwoPi = 6.28318530717958647693;
constexpr double kHalfPi = 1.57079632679489661923;
constexpr double kLn2 = 0.69314718055994530942;
constexpr double kLog2e = 1.44269504088896340736;
constexpr double kSqrt2 = 1.41421356237309504880;

} // namespace protocodus::dsp::math
