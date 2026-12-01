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
// Floor and round are left out on purpose: below SSE4.1 an x86 compiler
// lowers __builtin_floor to a libm call. FloorToInt and RoundToInt use the
// truncating conversion, which is one instruction everywhere.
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

// The nearest integer, halves away from zero, for |x| < 2^31.
inline int RoundToInt(double x) noexcept { return static_cast<int>(x >= 0.0 ? x + 0.5 : x - 0.5); }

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
