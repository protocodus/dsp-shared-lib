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

#include <cstddef>
#include <cstdint>
#if !defined(__GNUC__) && !defined(__clang__)
#include <math.h>
#include <string.h>
#endif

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
inline constexpr int Abs(int x) noexcept
{
    return x < 0 ? static_cast<int>(0u - static_cast<unsigned>(x)) : x;
}
inline float Copysign(float magnitude, float sign) noexcept { return __builtin_copysignf(magnitude, sign); }
inline double Copysign(double magnitude, double sign) noexcept { return __builtin_copysign(magnitude, sign); }
inline std::uint64_t BitsOf(double x) noexcept { return __builtin_bit_cast(std::uint64_t, x); }
inline double DoubleFromBits(std::uint64_t bits) noexcept { return __builtin_bit_cast(double, bits); }
inline std::uint32_t BitsOf(float x) noexcept { return __builtin_bit_cast(std::uint32_t, x); }
inline float FloatFromBits(std::uint32_t bits) noexcept { return __builtin_bit_cast(float, bits); }
inline void* MemCopy(void* dst, const void* src, std::size_t bytes) noexcept
{
    return bytes == 0 ? dst : __builtin_memcpy(dst, src, bytes);
}
inline void* MemMove(void* dst, const void* src, std::size_t bytes) noexcept
{
    return bytes == 0 ? dst : __builtin_memmove(dst, src, bytes);
}
inline void* MemSet(void* dst, int value, std::size_t bytes) noexcept
{
    return bytes == 0 ? dst : __builtin_memset(dst, value, bytes);
}
inline int MemCmp(const void* a, const void* b, std::size_t bytes) noexcept
{
    return bytes == 0 ? 0 : __builtin_memcmp(a, b, bytes);
}
#else
inline float Sqrt(float x) noexcept { return ::sqrtf(x); }
inline double Sqrt(double x) noexcept { return ::sqrt(x); }
inline float Abs(float x) noexcept { return ::fabsf(x); }
inline double Abs(double x) noexcept { return ::fabs(x); }
inline constexpr int Abs(int x) noexcept
{
    return x < 0 ? static_cast<int>(0u - static_cast<unsigned>(x)) : x;
}
inline float Copysign(float magnitude, float sign) noexcept { return ::copysignf(magnitude, sign); }
inline double Copysign(double magnitude, double sign) noexcept { return ::copysign(magnitude, sign); }
inline std::uint64_t BitsOf(double x) noexcept { std::uint64_t b; ::memcpy(&b, &x, sizeof b); return b; }
inline double DoubleFromBits(std::uint64_t bits) noexcept { double x; ::memcpy(&x, &bits, sizeof x); return x; }
inline std::uint32_t BitsOf(float x) noexcept { std::uint32_t b; ::memcpy(&b, &x, sizeof b); return b; }
inline float FloatFromBits(std::uint32_t bits) noexcept { float x; ::memcpy(&x, &bits, sizeof x); return x; }
inline void* MemCopy(void* dst, const void* src, std::size_t bytes) noexcept
{
    return bytes == 0 ? dst : ::memcpy(dst, src, bytes);
}
inline void* MemMove(void* dst, const void* src, std::size_t bytes) noexcept
{
    return bytes == 0 ? dst : ::memmove(dst, src, bytes);
}
inline void* MemSet(void* dst, int value, std::size_t bytes) noexcept
{
    return bytes == 0 ? dst : ::memset(dst, value, bytes);
}
inline int MemCmp(const void* a, const void* b, std::size_t bytes) noexcept
{
    return bytes == 0 ? 0 : ::memcmp(a, b, bytes);
}
#endif

// By the exponent's bits, which is faster than the compare in GCC and in clang
// up to 18 and raises nothing there. Clang 19 and later compile the bit test
// back to a quiet compare, which raises FE_INVALID on a signalling NaN.
inline bool IsFinite(float x) noexcept { return (BitsOf(x) & 0x7f800000u) != 0x7f800000u; }
inline bool IsFinite(double x) noexcept
{
    return (BitsOf(x) & 0x7ff0000000000000ull) != 0x7ff0000000000000ull;
}

template <typename T> constexpr T Min(T a, T b) noexcept { return a < b ? a : b; }
template <typename T> constexpr T Max(T a, T b) noexcept { return a > b ? a : b; }
template <typename T> constexpr T Clamp(T x, T low, T high) noexcept { return x < low ? low : (x > high ? high : x); }

// C++20 std::lerp endpoint and monotonicity guarantees, including extrapolation.
template <typename T>
[[nodiscard]] constexpr T MonotonicLerp(T a, T b, T t) noexcept
{
    if ((a <= T(0) && b >= T(0)) || (a >= T(0) && b <= T(0)))
        return t * b + (T(1) - t) * a;
    if (t == T(1))
        return b;
    const T value = a + t * (b - a);
    return ((t > T(1)) == (b > a))
        ? (b < value ? value : b) : (value < b ? value : b);
}

// Index of the lowest set bit (0..63) for non-zero `bits`; returns 64 for 0.
inline int LowestBit(std::uint64_t bits) noexcept
{
    if (bits == 0ull)
        return 64;
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(bits);
#else
    int i = 0;
    while ((bits & 1ull) == 0ull)
    {
        bits >>= 1;
        ++i;
    }
    return i;
#endif
}

namespace detail {

// Always-compiled portable SWAR popcount fallbacks used on non-GCC/Clang
// toolchains (e.g. MSVC) and verified bit-for-bit against the builtin paths.
inline constexpr int PopCount32Portable(std::uint32_t x) noexcept
{
    x -= (x >> 1) & 0x55555555u;
    x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
    x = (x + (x >> 4)) & 0x0f0f0f0fu;
    return static_cast<int>((x * 0x01010101u) >> 24);
}

inline constexpr int PopCount64Portable(std::uint64_t x) noexcept
{
    x -= (x >> 1) & 0x5555555555555555ull;
    x = (x & 0x3333333333333333ull) + ((x >> 2) & 0x3333333333333333ull);
    x = (x + (x >> 4)) & 0x0f0f0f0f0f0f0f0full;
    return static_cast<int>((x * 0x0101010101010101ull) >> 56);
}

} // namespace detail

// Number of set bits in a 32-bit or 64-bit unsigned word.
inline int PopCount32(std::uint32_t x) noexcept
{
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcount(x);
#else
    return detail::PopCount32Portable(x);
#endif
}

inline int PopCount64(std::uint64_t x) noexcept
{
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_popcountll(x);
#else
    return detail::PopCount64Portable(x);
#endif
}

// The largest integer not above x, for |x| < 2^31.
inline int FloorToInt(double x) noexcept
{
    const int truncated = static_cast<int>(x);
    return truncated - (x < static_cast<double>(truncated) ? 1 : 0);
}

// The smallest integer not below x, for |x| < 2^31.
inline int CeilToInt(double x) noexcept
{
    const int truncated = static_cast<int>(x);
    return truncated + (x > static_cast<double>(truncated) ? 1 : 0);
}

// The nearest integer, halves away from zero, for |x| < 2^31. Not x + 0.5
// truncated: that sum rounds 0.49999999999999994 up to 1.
inline int RoundToInt(double x) noexcept
{
    const int t = static_cast<int>(x);
    const double fraction = x - static_cast<double>(t); // exact
    return t + (fraction >= 0.5 ? 1 : 0) - (fraction <= -0.5 ? 1 : 0);
}

// The nearest 64-bit integer, halves away from zero, saturated outside [-2^63, 2^63).
inline std::int64_t RoundToInt64(double x) noexcept
{
    if (x != x)
        return 0;
    if (!(Abs(x) < 4503599627370496.0)) // |x| >= 2^52 has no fraction
    {
        if (x >= 9223372036854775808.0)
            return static_cast<std::int64_t>(0x7fffffffffffffffLL);
        if (x <= -9223372036854775808.0)
            return static_cast<std::int64_t>(-0x7fffffffffffffffLL - 1LL);
        return static_cast<std::int64_t>(x);
    }
    const std::int64_t t = static_cast<std::int64_t>(x);
    const double fraction = x - static_cast<double>(t); // exact
    return t + (fraction >= 0.5 ? 1 : 0) - (fraction <= -0.5 ? 1 : 0);
}

inline long Lround(double x) noexcept
{
    if constexpr (sizeof(long) >= sizeof(std::int64_t))
        return static_cast<long>(RoundToInt64(x));
    else
        return static_cast<long>(Clamp<std::int64_t>(RoundToInt64(x), -0x7fffffffL - 1L, 0x7fffffffL));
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

// Flush magnitudes strictly below threshold, -0.0, and NaN to +0.0 while
// preserving +-Inf and values with |x| >= threshold bit-for-bit.
// The double form compares the magnitude as a double: the same bits as an
// integer compare of the magnitudes for every x and threshold (with
// denormals-are-zero on, a subnormal threshold reads as 0), and 3.9 times
// faster in an SSE2 build, where a 64-bit integer compare of a double's
// bits costs a move out of the vector register. The quiet compare raises
// nothing on a NaN.
namespace detail {

// Always-compiled portable IEEE-754 bit fallbacks used on non-GCC/Clang
// toolchains (e.g. MSVC) and verified bit-for-bit against the builtin paths.
inline double FlushTinyPortable(double x, double threshold) noexcept
{
    const std::uint64_t tBits = threshold > 0.0 ? BitsOf(threshold) : 0ull;
    const std::uint64_t mag = BitsOf(x) & 0x7fffffffffffffffull;
    return (mag >= tBits && mag <= 0x7ff0000000000000ull) ? x : 0.0;
}

inline float NarrowAbovePortable(double value, float threshold) noexcept
{
    const bool validValue = (BitsOf(value) & 0x7fffffffffffffffull) <= 0x7ff0000000000000ull;
    const bool validThreshold = (BitsOf(threshold) & 0x7fffffffu) <= 0x7f800000u;
    const bool keep = validValue && validThreshold && (Abs(value) > static_cast<double>(threshold));
    return keep ? static_cast<float>(value) : 0.0f;
}

} // namespace detail

inline double FlushTiny(double x, double threshold = 1.0e-100) noexcept
{
#if defined(__GNUC__) || defined(__clang__)
    const double t = threshold > 0.0 ? threshold : 0.0;
    return __builtin_isgreaterequal(Abs(x), t) ? x : 0.0;
#else
    return detail::FlushTinyPortable(x, threshold);
#endif
}

inline float FlushTiny(float x, float threshold = 1.0e-18f) noexcept
{
    const std::uint32_t tBits = threshold > 0.0f ? BitsOf(threshold) : 0u;
    const std::uint32_t mag = BitsOf(x) & 0x7fffffffu;
    return (mag >= tBits && mag <= 0x7f800000u) ? x : 0.0f;
}

// IEEE-754 subnormal predicates via bit inspection (safe under FTZ/DAZ).
inline bool IsSubnormal(float x) noexcept
{
    const std::uint32_t mag = BitsOf(x) & 0x7fffffffu;
    return mag != 0u && mag < 0x00800000u;
}

inline bool IsSubnormal(double x) noexcept
{
    const std::uint64_t mag = BitsOf(x) & 0x7fffffffffffffffull;
    return mag != 0ull && mag < 0x0010000000000000ull;
}

// Portable IEEE-754 next representable value from `from` toward `to`.
inline float NextAfter(float from, float to) noexcept
{
    if (from != from || to != to)
        return from != from ? from : to;
    if (from == to)
        return to;
    if (from == 0.0f)
        return FloatFromBits((to < 0.0f ? 0x80000000u : 0u) | 1u);
    std::uint32_t bits = BitsOf(from);
    if ((from > 0.0f) == (to > from))
        ++bits;
    else
        --bits;
    return FloatFromBits(bits);
}

inline double NextAfter(double from, double to) noexcept
{
    if (from != from || to != to)
        return from != from ? from : to;
    if (from == to)
        return to;
    if (from == 0.0)
        return DoubleFromBits((to < 0.0 ? 0x8000000000000000ull : 0ull) | 1ull);
    std::uint64_t bits = BitsOf(from);
    if ((from > 0.0) == (to > from))
        ++bits;
    else
        --bits;
    return DoubleFromBits(bits);
}

// Narrow `value` to float when |value| > threshold, returning 0.0f otherwise.
// Masks the discarded candidate to +0.0 in a 64-bit vector lane before the
// float narrowing conversion so branchless `fcvt + fcsel` codegen on AArch64
// never converts a float-subnormal double and raises FE_UNDERFLOW. The comparison
// is the quiet one: `>` on a NaN raises FE_INVALID where the compiler emits a
// signalling compare, as GCC does on x86-64. Clang on x86-64 emits one for the
// quiet compare too, unless the caller is compiled with FENV_ACCESS: there a
// NaN still gives 0 and sets a flag nothing reads.
inline float NarrowAbove(double value, float threshold) noexcept
{
#if defined(__GNUC__) || defined(__clang__)
    const bool keep = __builtin_isgreater(Abs(value), static_cast<double>(threshold));
    typedef std::uint64_t Bits64 __attribute__((vector_size(8), aligned(8)));
    Bits64 bits;
    __builtin_memcpy(&bits, &value, sizeof(bits));
    bits &= keep ? Bits64{~0ull} : Bits64{0ull};
    double safe;
    __builtin_memcpy(&safe, &bits, sizeof(safe));
    return static_cast<float>(safe);
#else
    return detail::NarrowAbovePortable(value, threshold);
#endif
}

// Zero NaN, Inf, subnormals and -0 (to +0, as the Double2 and Float4 forms
// do); clamp finite normal values to [-limit, limit].
inline float Sanitize(float x, float limit) noexcept
{
    if (!IsFinite(x) || !(Abs(x) >= 1.17549435e-38f) || !(limit >= 0.0f)) // the smallest normal
        return 0.0f;
    return Clamp(x, -limit, limit);
}

inline double Sanitize(double x, double limit) noexcept
{
    if (!IsFinite(x) || !(Abs(x) >= 2.2250738585072014e-308) || !(limit >= 0.0)) // the smallest normal
        return 0.0;
    return Clamp(x, -limit, limit);
}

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
