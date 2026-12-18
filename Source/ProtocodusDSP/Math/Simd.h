#pragma once

// Two doubles or four floats to an instruction, for loops the Rack's toolchain
// would otherwise run one value at a time. GNU vector types survive it as
// SSE2 and NEON. Float2 uses two-lane NEON on native AArch64. Each lane
// does the scalar code's arithmetic in the scalar code's order, so a kernel
// written with these gives the bits of the scalar loop it replaces.
//
// The three rules every product learnt separately:
//
// - A packed struct aligned as its lane, never a typedef with a lowered
//   alignment: the SDK's Clang 15 forgets a typedef's alignment behind a
//   reference or pointer and emits aligned 16-byte moves, which fault on x86
//   at the 8-byte boundaries the Rack's heap gives (Retra 0.7.0f1 on
//   Reason's servers, 2026-11-11; never on arm64 or under Rosetta). As a
//   struct it can be a member anywhere a double or a float can.
// - Loads and stores through __builtin_memcpy: std::memcpy is a library call
//   under -fno-builtin.
// - A multiply-add inside one vector expression (MulAdd): where the compiler
//   contracts a scalar a + b * c into a fused multiply-add (arm64 natively),
//   it does the same to the vector form only within one expression, never
//   across operator* and operator+.
//
// Other compilers get arrays with the same interface and the same results.
// Gathered from Keyra's Four.h, Maremba's SimdLanes.h, Aculyre's Pair.h,
// Oregana's DspMath.h, YouKnow's Double2, and Binaurel's, Remit's and
// Unrest's Simd.h.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"

#include <cstdint>
#include <type_traits>

// PROTOCODUSDSP_SCALAR_LANES selects the arrays here too, so this build
// can compile and test what other compilers get.
#if (defined(__GNUC__) || defined(__clang__)) && !defined(PROTOCODUSDSP_SCALAR_LANES)
#define PROTOCODUSDSP_VECTOR_LANES 1
#endif

namespace protocodus::dsp::math {

#if defined(PROTOCODUSDSP_VECTOR_LANES)

struct Double2
{
    typedef double Lanes __attribute__((vector_size(16)));
    Lanes v; // v[lane] reads and writes a lane

    static Double2 Of(double lane0, double lane1) noexcept { return {Lanes{lane0, lane1}}; }
    static Double2 Splat(double x) noexcept { return Of(x, x); }
    static Double2 Load(const double* p) noexcept
    {
        Double2 out;
        __builtin_memcpy(&out, p, sizeof out);
        return out;
    }
    void Store(double* p) const noexcept { __builtin_memcpy(p, this, sizeof *this); }
    double operator[](int lane) const noexcept { return v[lane]; }

    Double2 operator+(Double2 o) const noexcept { return {v + o.v}; }
    Double2 operator-(Double2 o) const noexcept { return {v - o.v}; }
    Double2 operator*(Double2 o) const noexcept { return {v * o.v}; }
    Double2 operator/(Double2 o) const noexcept { return {v / o.v}; }
    Double2 operator-() const noexcept { return {-v}; }
    Double2& operator+=(Double2 o) noexcept { v += o.v; return *this; }
    Double2& operator-=(Double2 o) noexcept { v -= o.v; return *this; }
    Double2& operator*=(Double2 o) noexcept { v *= o.v; return *this; }
    Double2& operator/=(Double2 o) noexcept { v /= o.v; return *this; }
} __attribute__((packed, aligned(8)));

struct Float4
{
    typedef float Lanes __attribute__((vector_size(16)));
    Lanes v;

    static Float4 Of(float lane0, float lane1, float lane2, float lane3) noexcept
    {
        return {Lanes{lane0, lane1, lane2, lane3}};
    }
    static Float4 Splat(float x) noexcept { return Of(x, x, x, x); }
    static Float4 Load(const float* p) noexcept
    {
        Float4 out;
        __builtin_memcpy(&out, p, sizeof out);
        return out;
    }
    void Store(float* p) const noexcept { __builtin_memcpy(p, this, sizeof *this); }
    float operator[](int lane) const noexcept { return v[lane]; }

    Float4 operator+(Float4 o) const noexcept { return {v + o.v}; }
    Float4 operator-(Float4 o) const noexcept { return {v - o.v}; }
    Float4 operator*(Float4 o) const noexcept { return {v * o.v}; }
    Float4 operator/(Float4 o) const noexcept { return {v / o.v}; }
    Float4 operator-() const noexcept { return {-v}; }
    Float4& operator+=(Float4 o) noexcept { v += o.v; return *this; }
    Float4& operator-=(Float4 o) noexcept { v -= o.v; return *this; }
    Float4& operator*=(Float4 o) noexcept { v *= o.v; return *this; }
    Float4& operator/=(Float4 o) noexcept { v /= o.v; return *this; }
} __attribute__((packed, aligned(4)));

// Barrier-free 2-float lane pair (alignof == 4). Unlike Float2, operations omit
// KeepFloat2Width inline-asm barriers, allowing FMA contraction and avoiding
// register-width masking; this gives up cross-target rounding identity and
// upper-lane scrubbing on x86-64 in exchange for higher throughput in long
// dependent float2 recurrences (e.g., dual-polarization waveguide strings).
struct Float2Fast
{
    typedef float Lanes __attribute__((vector_size(8)));
    Lanes v;

    static Float2Fast Of(float lane0, float lane1) noexcept { return {Lanes{lane0, lane1}}; }
    static Float2Fast Splat(float x) noexcept { return Of(x, x); }
    static Float2Fast Load(const float* p) noexcept
    {
        Float2Fast out;
        __builtin_memcpy(&out, p, sizeof out);
        return out;
    }
    void Store(float* p) const noexcept { __builtin_memcpy(p, this, sizeof *this); }
    float operator[](int lane) const noexcept { return v[lane]; }

    Float2Fast operator+(Float2Fast o) const noexcept { return {v + o.v}; }
    Float2Fast operator-(Float2Fast o) const noexcept { return {v - o.v}; }
    Float2Fast operator*(Float2Fast o) const noexcept { return {v * o.v}; }
    Float2Fast operator/(Float2Fast o) const noexcept { return {v / o.v}; }
    Float2Fast operator-() const noexcept { return {-v}; }
    Float2Fast& operator+=(Float2Fast o) noexcept { v += o.v; return *this; }
    Float2Fast& operator-=(Float2Fast o) noexcept { v -= o.v; return *this; }
    Float2Fast& operator*=(Float2Fast o) noexcept { v *= o.v; return *this; }
    Float2Fast& operator/=(Float2Fast o) noexcept { v /= o.v; return *this; }
} __attribute__((packed, aligned(4)));

struct Int4
{
    typedef std::int32_t Lanes __attribute__((vector_size(16)));
    Lanes v;

    static Int4 Of(std::int32_t lane0, std::int32_t lane1, std::int32_t lane2, std::int32_t lane3) noexcept
    {
        return {Lanes{lane0, lane1, lane2, lane3}};
    }
    static Int4 Splat(std::int32_t x) noexcept { return Of(x, x, x, x); }
    static Int4 Load(const std::int32_t* p) noexcept
    {
        Int4 out;
        __builtin_memcpy(&out, p, sizeof out);
        return out;
    }
    void Store(std::int32_t* p) const noexcept { __builtin_memcpy(p, this, sizeof *this); }
    std::int32_t operator[](int lane) const noexcept { return v[lane]; }

    Int4 operator+(Int4 o) const noexcept { return {v + o.v}; }
    Int4 operator-(Int4 o) const noexcept { return {v - o.v}; }
    Int4 operator*(Int4 o) const noexcept { return {v * o.v}; }
    Int4 operator-() const noexcept { return {-v}; }
    Int4 operator&(Int4 o) const noexcept { return {v & o.v}; }
    Int4 operator|(Int4 o) const noexcept { return {v | o.v}; }
    Int4 operator^(Int4 o) const noexcept { return {v ^ o.v}; }
    Int4 operator~() const noexcept { return {~v}; }
    Int4 operator<<(int shift) const noexcept { return {v << shift}; }
    Int4 operator>>(int shift) const noexcept { return {v >> shift}; }
    Int4& operator+=(Int4 o) noexcept { v += o.v; return *this; }
    Int4& operator-=(Int4 o) noexcept { v -= o.v; return *this; }
    Int4& operator*=(Int4 o) noexcept { v *= o.v; return *this; }
    Int4& operator&=(Int4 o) noexcept { v &= o.v; return *this; }
    Int4& operator|=(Int4 o) noexcept { v |= o.v; return *this; }
    Int4& operator^=(Int4 o) noexcept { v ^= o.v; return *this; }
} __attribute__((packed, aligned(4)));

struct UInt4
{
    typedef std::uint32_t Lanes __attribute__((vector_size(16)));
    Lanes v;

    static UInt4 Of(std::uint32_t lane0, std::uint32_t lane1, std::uint32_t lane2, std::uint32_t lane3) noexcept
    {
        return {Lanes{lane0, lane1, lane2, lane3}};
    }
    static UInt4 Splat(std::uint32_t x) noexcept { return Of(x, x, x, x); }
    static UInt4 Load(const std::uint32_t* p) noexcept
    {
        UInt4 out;
        __builtin_memcpy(&out, p, sizeof out);
        return out;
    }
    void Store(std::uint32_t* p) const noexcept { __builtin_memcpy(p, this, sizeof *this); }
    std::uint32_t operator[](int lane) const noexcept { return v[lane]; }

    UInt4 operator+(UInt4 o) const noexcept { return {v + o.v}; }
    UInt4 operator-(UInt4 o) const noexcept { return {v - o.v}; }
    UInt4 operator*(UInt4 o) const noexcept { return {v * o.v}; }
    UInt4 operator&(UInt4 o) const noexcept { return {v & o.v}; }
    UInt4 operator|(UInt4 o) const noexcept { return {v | o.v}; }
    UInt4 operator^(UInt4 o) const noexcept { return {v ^ o.v}; }
    UInt4 operator~() const noexcept { return {~v}; }
    UInt4 operator<<(int shift) const noexcept { return {v << shift}; }
    UInt4 operator>>(int shift) const noexcept { return {v >> shift}; }
    UInt4& operator+=(UInt4 o) noexcept { v += o.v; return *this; }
    UInt4& operator-=(UInt4 o) noexcept { v -= o.v; return *this; }
    UInt4& operator*=(UInt4 o) noexcept { v *= o.v; return *this; }
    UInt4& operator&=(UInt4 o) noexcept { v &= o.v; return *this; }
    UInt4& operator|=(UInt4 o) noexcept { v |= o.v; return *this; }
    UInt4& operator^=(UInt4 o) noexcept { v ^= o.v; return *this; }
} __attribute__((packed, aligned(4)));

inline Int4 operator==(Float4 a, Float4 b) noexcept { return {a.v == b.v}; }
inline Int4 operator!=(Float4 a, Float4 b) noexcept { return {a.v != b.v}; }
inline Int4 operator<(Float4 a, Float4 b) noexcept { return {a.v < b.v}; }
inline Int4 operator<=(Float4 a, Float4 b) noexcept { return {a.v <= b.v}; }
inline Int4 operator>(Float4 a, Float4 b) noexcept { return {a.v > b.v}; }
inline Int4 operator>=(Float4 a, Float4 b) noexcept { return {a.v >= b.v}; }

inline Int4 operator==(Int4 a, Int4 b) noexcept { return {a.v == b.v}; }
inline Int4 operator!=(Int4 a, Int4 b) noexcept { return {a.v != b.v}; }
inline Int4 operator<(Int4 a, Int4 b) noexcept { return {a.v < b.v}; }
inline Int4 operator<=(Int4 a, Int4 b) noexcept { return {a.v <= b.v}; }
inline Int4 operator>(Int4 a, Int4 b) noexcept { return {a.v > b.v}; }
inline Int4 operator>=(Int4 a, Int4 b) noexcept { return {a.v >= b.v}; }

inline Int4 operator==(UInt4 a, UInt4 b) noexcept { return {(Int4::Lanes)(a.v == b.v)}; }
inline Int4 operator!=(UInt4 a, UInt4 b) noexcept { return {(Int4::Lanes)(a.v != b.v)}; }
inline Int4 operator<(UInt4 a, UInt4 b) noexcept { return {(Int4::Lanes)(a.v < b.v)}; }
inline Int4 operator<=(UInt4 a, UInt4 b) noexcept { return {(Int4::Lanes)(a.v <= b.v)}; }
inline Int4 operator>(UInt4 a, UInt4 b) noexcept { return {(Int4::Lanes)(a.v > b.v)}; }
inline Int4 operator>=(UInt4 a, UInt4 b) noexcept { return {(Int4::Lanes)(a.v >= b.v)}; }

inline Float4 Select(Int4 mask, Float4 a, Float4 b) noexcept
{
    return {(Float4::Lanes)((mask.v & (Int4::Lanes)a.v) | (~mask.v & (Int4::Lanes)b.v))};
}
inline Int4 Select(Int4 mask, Int4 a, Int4 b) noexcept
{
    return {(mask.v & a.v) | (~mask.v & b.v)};
}
inline UInt4 Select(Int4 mask, UInt4 a, UInt4 b) noexcept
{
    return {(UInt4::Lanes)((mask.v & (Int4::Lanes)a.v) | (~mask.v & (Int4::Lanes)b.v))};
}

inline Int4 ToInt4(Float4 x) noexcept
{
#if defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 9)
    return {__builtin_convertvector(x.v, Int4::Lanes)};
#else
    return Int4::Of(static_cast<std::int32_t>(x.v[0]), static_cast<std::int32_t>(x.v[1]),
                    static_cast<std::int32_t>(x.v[2]), static_cast<std::int32_t>(x.v[3]));
#endif
}

inline Float4 ToFloat4(Int4 x) noexcept
{
#if defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 9)
    return {__builtin_convertvector(x.v, Float4::Lanes)};
#else
    return Float4::Of(static_cast<float>(x.v[0]), static_cast<float>(x.v[1]),
                      static_cast<float>(x.v[2]), static_cast<float>(x.v[3]));
#endif
}

inline Double2 MulAdd(Double2 addend, Double2 a, Double2 b) noexcept { return {addend.v + a.v * b.v}; }
inline Double2 MulSub(Double2 minuend, Double2 a, Double2 b) noexcept { return {minuend.v - a.v * b.v}; }
inline Float2Fast MulAdd(Float2Fast addend, Float2Fast a, Float2Fast b) noexcept { return {addend.v + a.v * b.v}; }
inline Float2Fast MulSub(Float2Fast minuend, Float2Fast a, Float2Fast b) noexcept { return {minuend.v - a.v * b.v}; }
inline Float4 MulAdd(Float4 addend, Float4 a, Float4 b) noexcept { return {addend.v + a.v * b.v}; }
inline Float4 MulSub(Float4 minuend, Float4 a, Float4 b) noexcept { return {minuend.v - a.v * b.v}; }

// Each lane as Builtins.h's Min and Max: a < b ? a : b and a > b ? a : b.
inline Double2 Min(Double2 a, Double2 b) noexcept { return {a.v < b.v ? a.v : b.v}; }
inline Double2 Max(Double2 a, Double2 b) noexcept { return {a.v > b.v ? a.v : b.v}; }
inline Float2Fast Min(Float2Fast a, Float2Fast b) noexcept { return {a.v < b.v ? a.v : b.v}; }
inline Float2Fast Max(Float2Fast a, Float2Fast b) noexcept { return {a.v > b.v ? a.v : b.v}; }
inline Float4 Min(Float4 a, Float4 b) noexcept { return {a.v < b.v ? a.v : b.v}; }
inline Float4 Max(Float4 a, Float4 b) noexcept { return {a.v > b.v ? a.v : b.v}; }
inline Double2 Clamp(Double2 x, Double2 low, Double2 high) noexcept
{
    return {x.v < low.v ? low.v : (x.v > high.v ? high.v : x.v)};
}
inline Float2Fast Clamp(Float2Fast x, Float2Fast low, Float2Fast high) noexcept
{
    return {x.v < low.v ? low.v : (x.v > high.v ? high.v : x.v)};
}
inline Float4 Clamp(Float4 x, Float4 low, Float4 high) noexcept
{
    return {x.v < low.v ? low.v : (x.v > high.v ? high.v : x.v)};
}

// Each lane as the scalar a > b ? ifTrue : ifFalse: a NaN on either side
// compares false and takes ifFalse, as Max above does. Swap a and b for a
// less-than; swap the last two for the complement (which takes NaN the other
// way).
inline Double2 SelectGreater(Double2 a, Double2 b, Double2 ifTrue, Double2 ifFalse) noexcept
{
    return {a.v > b.v ? ifTrue.v : ifFalse.v};
}

inline Double2 Abs(Double2 x) noexcept
{
    typedef std::uint64_t Bits __attribute__((vector_size(16)));
    return {(Double2::Lanes)((Bits)x.v & Bits{0x7fffffffffffffffu, 0x7fffffffffffffffu})};
}

inline Double2 Copysign(Double2 mag, Double2 sgn) noexcept
{
    typedef std::uint64_t Bits __attribute__((vector_size(16)));
    return {(Double2::Lanes)(((Bits)mag.v & Bits{0x7fffffffffffffffull, 0x7fffffffffffffffull})
                             | ((Bits)sgn.v & Bits{0x8000000000000000ull, 0x8000000000000000ull}))};
}

inline Double2 FlushDenormal(Double2 x) noexcept
{
    const Double2 threshold = Double2::Splat(1.0e-100);
    const Double2 zero = Double2::Splat(0.0);
    return {Abs(x).v < threshold.v ? zero.v : x.v};
}

inline Float4 Abs(Float4 x) noexcept
{
    typedef std::uint32_t Bits __attribute__((vector_size(16)));
    return {(Float4::Lanes)((Bits)x.v & Bits{0x7fffffffu, 0x7fffffffu, 0x7fffffffu, 0x7fffffffu})};
}

inline Float4 FlushDenormal(Float4 x) noexcept
{
    const Float4 threshold = Float4::Splat(1.0e-20f);
    const Float4 zero = Float4::Splat(0.0f);
    return {Abs(x).v < threshold.v ? zero.v : x.v};
}

inline Float2Fast Abs(Float2Fast x) noexcept
{
    typedef std::uint32_t Bits __attribute__((vector_size(8)));
    Bits bits;
    MemCopy(&bits, &x, sizeof bits);
    bits &= Bits{0x7fffffffu, 0x7fffffffu};
    Float2Fast out;
    MemCopy(&out, &bits, sizeof out);
    return out;
}

inline Float2Fast FlushDenormal(Float2Fast x) noexcept
{
    const Float2Fast threshold = Float2Fast::Splat(1.0e-20f);
    const Float2Fast zero = Float2Fast::Splat(0.0f);
    return {Abs(x).v < threshold.v ? zero.v : x.v};
}

#if defined(PROTOCODUSDSP_ELEMENTWISE_SQRT)
inline Double2 Sqrt(Double2 x) noexcept { return {__builtin_elementwise_sqrt(x.v)}; }
inline Float2Fast Sqrt(Float2Fast x) noexcept { return {__builtin_elementwise_sqrt(x.v)}; }
inline Float4 Sqrt(Float4 x) noexcept { return {__builtin_elementwise_sqrt(x.v)}; }
#else
inline Double2 Sqrt(Double2 x) noexcept { return Double2::Of(Sqrt(x.v[0]), Sqrt(x.v[1])); }
inline Float2Fast Sqrt(Float2Fast x) noexcept { return Float2Fast::Of(Sqrt(x.v[0]), Sqrt(x.v[1])); }
inline Float4 Sqrt(Float4 x) noexcept { return Float4::Of(Sqrt(x.v[0]), Sqrt(x.v[1]), Sqrt(x.v[2]), Sqrt(x.v[3])); }
#endif

#else

// i686 can align a double member to four bytes. Keep the packed ABI here too.
struct alignas(8) Double2
{
    double v[2];

    static Double2 Of(double lane0, double lane1) noexcept { return {{lane0, lane1}}; }
    static Double2 Splat(double x) noexcept { return Of(x, x); }
    static Double2 Load(const double* p) noexcept { return {{p[0], p[1]}}; }
    void Store(double* p) const noexcept { p[0] = v[0]; p[1] = v[1]; }
    double operator[](int lane) const noexcept { return v[lane]; }

    Double2 operator+(Double2 o) const noexcept { return {{v[0] + o.v[0], v[1] + o.v[1]}}; }
    Double2 operator-(Double2 o) const noexcept { return {{v[0] - o.v[0], v[1] - o.v[1]}}; }
    Double2 operator*(Double2 o) const noexcept { return {{v[0] * o.v[0], v[1] * o.v[1]}}; }
    Double2 operator/(Double2 o) const noexcept { return {{v[0] / o.v[0], v[1] / o.v[1]}}; }
    Double2 operator-() const noexcept { return {{-v[0], -v[1]}}; }
    Double2& operator+=(Double2 o) noexcept { return *this = *this + o; }
    Double2& operator-=(Double2 o) noexcept { return *this = *this - o; }
    Double2& operator*=(Double2 o) noexcept { return *this = *this * o; }
    Double2& operator/=(Double2 o) noexcept { return *this = *this / o; }
};

struct Float4
{
    float v[4];

    static Float4 Of(float lane0, float lane1, float lane2, float lane3) noexcept
    {
        return {{lane0, lane1, lane2, lane3}};
    }
    static Float4 Splat(float x) noexcept { return Of(x, x, x, x); }
    static Float4 Load(const float* p) noexcept { return {{p[0], p[1], p[2], p[3]}}; }
    void Store(float* p) const noexcept { p[0] = v[0]; p[1] = v[1]; p[2] = v[2]; p[3] = v[3]; }
    float operator[](int lane) const noexcept { return v[lane]; }

    Float4 operator+(Float4 o) const noexcept { return {{v[0] + o.v[0], v[1] + o.v[1], v[2] + o.v[2], v[3] + o.v[3]}}; }
    Float4 operator-(Float4 o) const noexcept { return {{v[0] - o.v[0], v[1] - o.v[1], v[2] - o.v[2], v[3] - o.v[3]}}; }
    Float4 operator*(Float4 o) const noexcept { return {{v[0] * o.v[0], v[1] * o.v[1], v[2] * o.v[2], v[3] * o.v[3]}}; }
    Float4 operator/(Float4 o) const noexcept { return {{v[0] / o.v[0], v[1] / o.v[1], v[2] / o.v[2], v[3] / o.v[3]}}; }
    Float4 operator-() const noexcept { return {{-v[0], -v[1], -v[2], -v[3]}}; }
    Float4& operator+=(Float4 o) noexcept { return *this = *this + o; }
    Float4& operator-=(Float4 o) noexcept { return *this = *this - o; }
    Float4& operator*=(Float4 o) noexcept { return *this = *this * o; }
    Float4& operator/=(Float4 o) noexcept { return *this = *this / o; }
};

// Barrier-free 2-float lane pair (alignof == 4). Unlike Float2, operations omit
// KeepFloat2Width inline-asm barriers, allowing FMA contraction and avoiding
// register-width masking; this gives up cross-target rounding identity and
// upper-lane scrubbing on x86-64 in exchange for higher throughput in long
// dependent float2 recurrences (e.g., dual-polarization waveguide strings).
struct Float2Fast
{
    float v[2];

    static Float2Fast Of(float lane0, float lane1) noexcept { return {{lane0, lane1}}; }
    static Float2Fast Splat(float x) noexcept { return Of(x, x); }
    static Float2Fast Load(const float* p) noexcept { return {{p[0], p[1]}}; }
    void Store(float* p) const noexcept { p[0] = v[0]; p[1] = v[1]; }
    float operator[](int lane) const noexcept { return v[lane]; }

    Float2Fast operator+(Float2Fast o) const noexcept { return {{v[0] + o.v[0], v[1] + o.v[1]}}; }
    Float2Fast operator-(Float2Fast o) const noexcept { return {{v[0] - o.v[0], v[1] - o.v[1]}}; }
    Float2Fast operator*(Float2Fast o) const noexcept { return {{v[0] * o.v[0], v[1] * o.v[1]}}; }
    Float2Fast operator/(Float2Fast o) const noexcept { return {{v[0] / o.v[0], v[1] / o.v[1]}}; }
    Float2Fast operator-() const noexcept { return {{-v[0], -v[1]}}; }
    Float2Fast& operator+=(Float2Fast o) noexcept { return *this = *this + o; }
    Float2Fast& operator-=(Float2Fast o) noexcept { return *this = *this - o; }
    Float2Fast& operator*=(Float2Fast o) noexcept { return *this = *this * o; }
    Float2Fast& operator/=(Float2Fast o) noexcept { return *this = *this / o; }
};

struct Int4
{
    std::int32_t v[4];

    static Int4 Of(std::int32_t lane0, std::int32_t lane1, std::int32_t lane2, std::int32_t lane3) noexcept
    {
        return {{lane0, lane1, lane2, lane3}};
    }
    static Int4 Splat(std::int32_t x) noexcept { return Of(x, x, x, x); }
    static Int4 Load(const std::int32_t* p) noexcept { return {{p[0], p[1], p[2], p[3]}}; }
    void Store(std::int32_t* p) const noexcept { p[0] = v[0]; p[1] = v[1]; p[2] = v[2]; p[3] = v[3]; }
    std::int32_t operator[](int lane) const noexcept { return v[lane]; }

    Int4 operator+(Int4 o) const noexcept { return {{v[0] + o.v[0], v[1] + o.v[1], v[2] + o.v[2], v[3] + o.v[3]}}; }
    Int4 operator-(Int4 o) const noexcept { return {{v[0] - o.v[0], v[1] - o.v[1], v[2] - o.v[2], v[3] - o.v[3]}}; }
    Int4 operator*(Int4 o) const noexcept { return {{v[0] * o.v[0], v[1] * o.v[1], v[2] * o.v[2], v[3] * o.v[3]}}; }
    Int4 operator-() const noexcept { return {{-v[0], -v[1], -v[2], -v[3]}}; }
    Int4 operator&(Int4 o) const noexcept { return {{v[0] & o.v[0], v[1] & o.v[1], v[2] & o.v[2], v[3] & o.v[3]}}; }
    Int4 operator|(Int4 o) const noexcept { return {{v[0] | o.v[0], v[1] | o.v[1], v[2] | o.v[2], v[3] | o.v[3]}}; }
    Int4 operator^(Int4 o) const noexcept { return {{v[0] ^ o.v[0], v[1] ^ o.v[1], v[2] ^ o.v[2], v[3] ^ o.v[3]}}; }
    Int4 operator~() const noexcept { return {{~v[0], ~v[1], ~v[2], ~v[3]}}; }
    Int4 operator<<(int shift) const noexcept { return {{v[0] << shift, v[1] << shift, v[2] << shift, v[3] << shift}}; }
    Int4 operator>>(int shift) const noexcept { return {{v[0] >> shift, v[1] >> shift, v[2] >> shift, v[3] >> shift}}; }
    Int4& operator+=(Int4 o) noexcept { return *this = *this + o; }
    Int4& operator-=(Int4 o) noexcept { return *this = *this - o; }
    Int4& operator*=(Int4 o) noexcept { return *this = *this * o; }
    Int4& operator&=(Int4 o) noexcept { return *this = *this & o; }
    Int4& operator|=(Int4 o) noexcept { return *this = *this | o; }
    Int4& operator^=(Int4 o) noexcept { return *this = *this ^ o; }
};

struct UInt4
{
    std::uint32_t v[4];

    static UInt4 Of(std::uint32_t lane0, std::uint32_t lane1, std::uint32_t lane2, std::uint32_t lane3) noexcept
    {
        return {{lane0, lane1, lane2, lane3}};
    }
    static UInt4 Splat(std::uint32_t x) noexcept { return Of(x, x, x, x); }
    static UInt4 Load(const std::uint32_t* p) noexcept { return {{p[0], p[1], p[2], p[3]}}; }
    void Store(std::uint32_t* p) const noexcept { p[0] = v[0]; p[1] = v[1]; p[2] = v[2]; p[3] = v[3]; }
    std::uint32_t operator[](int lane) const noexcept { return v[lane]; }

    UInt4 operator+(UInt4 o) const noexcept { return {{v[0] + o.v[0], v[1] + o.v[1], v[2] + o.v[2], v[3] + o.v[3]}}; }
    UInt4 operator-(UInt4 o) const noexcept { return {{v[0] - o.v[0], v[1] - o.v[1], v[2] - o.v[2], v[3] - o.v[3]}}; }
    UInt4 operator*(UInt4 o) const noexcept { return {{v[0] * o.v[0], v[1] * o.v[1], v[2] * o.v[2], v[3] * o.v[3]}}; }
    UInt4 operator&(UInt4 o) const noexcept { return {{v[0] & o.v[0], v[1] & o.v[1], v[2] & o.v[2], v[3] & o.v[3]}}; }
    UInt4 operator|(UInt4 o) const noexcept { return {{v[0] | o.v[0], v[1] | o.v[1], v[2] | o.v[2], v[3] | o.v[3]}}; }
    UInt4 operator^(UInt4 o) const noexcept { return {{v[0] ^ o.v[0], v[1] ^ o.v[1], v[2] ^ o.v[2], v[3] ^ o.v[3]}}; }
    UInt4 operator~() const noexcept { return {{~v[0], ~v[1], ~v[2], ~v[3]}}; }
    UInt4 operator<<(int shift) const noexcept { return {{v[0] << shift, v[1] << shift, v[2] << shift, v[3] << shift}}; }
    UInt4 operator>>(int shift) const noexcept { return {{v[0] >> shift, v[1] >> shift, v[2] >> shift, v[3] >> shift}}; }
    UInt4& operator+=(UInt4 o) noexcept { return *this = *this + o; }
    UInt4& operator-=(UInt4 o) noexcept { return *this = *this - o; }
    UInt4& operator*=(UInt4 o) noexcept { return *this = *this * o; }
    UInt4& operator&=(UInt4 o) noexcept { return *this = *this & o; }
    UInt4& operator|=(UInt4 o) noexcept { return *this = *this | o; }
    UInt4& operator^=(UInt4 o) noexcept { return *this = *this ^ o; }
};

inline Int4 operator==(Float4 a, Float4 b) noexcept { return Int4::Of(a.v[0] == b.v[0] ? -1 : 0, a.v[1] == b.v[1] ? -1 : 0, a.v[2] == b.v[2] ? -1 : 0, a.v[3] == b.v[3] ? -1 : 0); }
inline Int4 operator!=(Float4 a, Float4 b) noexcept { return Int4::Of(a.v[0] != b.v[0] ? -1 : 0, a.v[1] != b.v[1] ? -1 : 0, a.v[2] != b.v[2] ? -1 : 0, a.v[3] != b.v[3] ? -1 : 0); }
inline Int4 operator<(Float4 a, Float4 b) noexcept { return Int4::Of(a.v[0] < b.v[0] ? -1 : 0, a.v[1] < b.v[1] ? -1 : 0, a.v[2] < b.v[2] ? -1 : 0, a.v[3] < b.v[3] ? -1 : 0); }
inline Int4 operator<=(Float4 a, Float4 b) noexcept { return Int4::Of(a.v[0] <= b.v[0] ? -1 : 0, a.v[1] <= b.v[1] ? -1 : 0, a.v[2] <= b.v[2] ? -1 : 0, a.v[3] <= b.v[3] ? -1 : 0); }
inline Int4 operator>(Float4 a, Float4 b) noexcept { return Int4::Of(a.v[0] > b.v[0] ? -1 : 0, a.v[1] > b.v[1] ? -1 : 0, a.v[2] > b.v[2] ? -1 : 0, a.v[3] > b.v[3] ? -1 : 0); }
inline Int4 operator>=(Float4 a, Float4 b) noexcept { return Int4::Of(a.v[0] >= b.v[0] ? -1 : 0, a.v[1] >= b.v[1] ? -1 : 0, a.v[2] >= b.v[2] ? -1 : 0, a.v[3] >= b.v[3] ? -1 : 0); }

inline Int4 operator==(Int4 a, Int4 b) noexcept { return Int4::Of(a.v[0] == b.v[0] ? -1 : 0, a.v[1] == b.v[1] ? -1 : 0, a.v[2] == b.v[2] ? -1 : 0, a.v[3] == b.v[3] ? -1 : 0); }
inline Int4 operator!=(Int4 a, Int4 b) noexcept { return Int4::Of(a.v[0] != b.v[0] ? -1 : 0, a.v[1] != b.v[1] ? -1 : 0, a.v[2] != b.v[2] ? -1 : 0, a.v[3] != b.v[3] ? -1 : 0); }
inline Int4 operator<(Int4 a, Int4 b) noexcept { return Int4::Of(a.v[0] < b.v[0] ? -1 : 0, a.v[1] < b.v[1] ? -1 : 0, a.v[2] < b.v[2] ? -1 : 0, a.v[3] < b.v[3] ? -1 : 0); }
inline Int4 operator<=(Int4 a, Int4 b) noexcept { return Int4::Of(a.v[0] <= b.v[0] ? -1 : 0, a.v[1] <= b.v[1] ? -1 : 0, a.v[2] <= b.v[2] ? -1 : 0, a.v[3] <= b.v[3] ? -1 : 0); }
inline Int4 operator>(Int4 a, Int4 b) noexcept { return Int4::Of(a.v[0] > b.v[0] ? -1 : 0, a.v[1] > b.v[1] ? -1 : 0, a.v[2] > b.v[2] ? -1 : 0, a.v[3] > b.v[3] ? -1 : 0); }
inline Int4 operator>=(Int4 a, Int4 b) noexcept { return Int4::Of(a.v[0] >= b.v[0] ? -1 : 0, a.v[1] >= b.v[1] ? -1 : 0, a.v[2] >= b.v[2] ? -1 : 0, a.v[3] >= b.v[3] ? -1 : 0); }

inline Int4 operator==(UInt4 a, UInt4 b) noexcept { return Int4::Of(a.v[0] == b.v[0] ? -1 : 0, a.v[1] == b.v[1] ? -1 : 0, a.v[2] == b.v[2] ? -1 : 0, a.v[3] == b.v[3] ? -1 : 0); }
inline Int4 operator!=(UInt4 a, UInt4 b) noexcept { return Int4::Of(a.v[0] != b.v[0] ? -1 : 0, a.v[1] != b.v[1] ? -1 : 0, a.v[2] != b.v[2] ? -1 : 0, a.v[3] != b.v[3] ? -1 : 0); }
inline Int4 operator<(UInt4 a, UInt4 b) noexcept { return Int4::Of(a.v[0] < b.v[0] ? -1 : 0, a.v[1] < b.v[1] ? -1 : 0, a.v[2] < b.v[2] ? -1 : 0, a.v[3] < b.v[3] ? -1 : 0); }
inline Int4 operator<=(UInt4 a, UInt4 b) noexcept { return Int4::Of(a.v[0] <= b.v[0] ? -1 : 0, a.v[1] <= b.v[1] ? -1 : 0, a.v[2] <= b.v[2] ? -1 : 0, a.v[3] <= b.v[3] ? -1 : 0); }
inline Int4 operator>(UInt4 a, UInt4 b) noexcept { return Int4::Of(a.v[0] > b.v[0] ? -1 : 0, a.v[1] > b.v[1] ? -1 : 0, a.v[2] > b.v[2] ? -1 : 0, a.v[3] > b.v[3] ? -1 : 0); }
inline Int4 operator>=(UInt4 a, UInt4 b) noexcept { return Int4::Of(a.v[0] >= b.v[0] ? -1 : 0, a.v[1] >= b.v[1] ? -1 : 0, a.v[2] >= b.v[2] ? -1 : 0, a.v[3] >= b.v[3] ? -1 : 0); }

inline Float4 Select(Int4 mask, Float4 a, Float4 b) noexcept
{
    const auto pick = [](std::int32_t m, float x, float y) noexcept {
        const std::uint32_t um = static_cast<std::uint32_t>(m);
        return FloatFromBits((um & BitsOf(x)) | (~um & BitsOf(y)));
    };
    return Float4::Of(pick(mask.v[0], a.v[0], b.v[0]), pick(mask.v[1], a.v[1], b.v[1]),
                      pick(mask.v[2], a.v[2], b.v[2]), pick(mask.v[3], a.v[3], b.v[3]));
}
inline Int4 Select(Int4 mask, Int4 a, Int4 b) noexcept { return (mask & a) | (~mask & b); }
inline UInt4 Select(Int4 mask, UInt4 a, UInt4 b) noexcept
{
    const UInt4 um = UInt4::Of(static_cast<std::uint32_t>(mask.v[0]), static_cast<std::uint32_t>(mask.v[1]),
                               static_cast<std::uint32_t>(mask.v[2]), static_cast<std::uint32_t>(mask.v[3]));
    return (um & a) | (~um & b);
}

inline Int4 ToInt4(Float4 x) noexcept
{
    return Int4::Of(static_cast<std::int32_t>(x.v[0]), static_cast<std::int32_t>(x.v[1]),
                    static_cast<std::int32_t>(x.v[2]), static_cast<std::int32_t>(x.v[3]));
}
inline Float4 ToFloat4(Int4 x) noexcept
{
    return Float4::Of(static_cast<float>(x.v[0]), static_cast<float>(x.v[1]),
                      static_cast<float>(x.v[2]), static_cast<float>(x.v[3]));
}

inline Double2 MulAdd(Double2 addend, Double2 a, Double2 b) noexcept
{
    return {{addend.v[0] + a.v[0] * b.v[0], addend.v[1] + a.v[1] * b.v[1]}};
}
inline Double2 MulSub(Double2 minuend, Double2 a, Double2 b) noexcept
{
    return {{minuend.v[0] - a.v[0] * b.v[0], minuend.v[1] - a.v[1] * b.v[1]}};
}
inline Float2Fast MulAdd(Float2Fast addend, Float2Fast a, Float2Fast b) noexcept
{
    return {{addend.v[0] + a.v[0] * b.v[0], addend.v[1] + a.v[1] * b.v[1]}};
}
inline Float2Fast MulSub(Float2Fast minuend, Float2Fast a, Float2Fast b) noexcept
{
    return {{minuend.v[0] - a.v[0] * b.v[0], minuend.v[1] - a.v[1] * b.v[1]}};
}
inline Float4 MulAdd(Float4 addend, Float4 a, Float4 b) noexcept
{
    return {{addend.v[0] + a.v[0] * b.v[0], addend.v[1] + a.v[1] * b.v[1], addend.v[2] + a.v[2] * b.v[2],
             addend.v[3] + a.v[3] * b.v[3]}};
}
inline Float4 MulSub(Float4 minuend, Float4 a, Float4 b) noexcept
{
    return {{minuend.v[0] - a.v[0] * b.v[0], minuend.v[1] - a.v[1] * b.v[1], minuend.v[2] - a.v[2] * b.v[2],
             minuend.v[3] - a.v[3] * b.v[3]}};
}

inline Double2 Min(Double2 a, Double2 b) noexcept { return {{Min(a.v[0], b.v[0]), Min(a.v[1], b.v[1])}}; }
inline Double2 Max(Double2 a, Double2 b) noexcept { return {{Max(a.v[0], b.v[0]), Max(a.v[1], b.v[1])}}; }
inline Float2Fast Min(Float2Fast a, Float2Fast b) noexcept { return {{Min(a.v[0], b.v[0]), Min(a.v[1], b.v[1])}}; }
inline Float2Fast Max(Float2Fast a, Float2Fast b) noexcept { return {{Max(a.v[0], b.v[0]), Max(a.v[1], b.v[1])}}; }
inline Float4 Min(Float4 a, Float4 b) noexcept
{
    return {{Min(a.v[0], b.v[0]), Min(a.v[1], b.v[1]), Min(a.v[2], b.v[2]), Min(a.v[3], b.v[3])}};
}
inline Float4 Max(Float4 a, Float4 b) noexcept
{
    return {{Max(a.v[0], b.v[0]), Max(a.v[1], b.v[1]), Max(a.v[2], b.v[2]), Max(a.v[3], b.v[3])}};
}
inline Double2 Clamp(Double2 x, Double2 low, Double2 high) noexcept
{
    return {{Clamp(x.v[0], low.v[0], high.v[0]), Clamp(x.v[1], low.v[1], high.v[1])}};
}
inline Float2Fast Clamp(Float2Fast x, Float2Fast low, Float2Fast high) noexcept
{
    return {{Clamp(x.v[0], low.v[0], high.v[0]), Clamp(x.v[1], low.v[1], high.v[1])}};
}
inline Float4 Clamp(Float4 x, Float4 low, Float4 high) noexcept
{
    return {{Clamp(x.v[0], low.v[0], high.v[0]), Clamp(x.v[1], low.v[1], high.v[1]),
             Clamp(x.v[2], low.v[2], high.v[2]), Clamp(x.v[3], low.v[3], high.v[3])}};
}
inline Double2 SelectGreater(Double2 a, Double2 b, Double2 ifTrue, Double2 ifFalse) noexcept
{
    return {{a.v[0] > b.v[0] ? ifTrue.v[0] : ifFalse.v[0], a.v[1] > b.v[1] ? ifTrue.v[1] : ifFalse.v[1]}};
}
inline Double2 Abs(Double2 x) noexcept { return {{Abs(x.v[0]), Abs(x.v[1])}}; }
inline Double2 Copysign(Double2 mag, Double2 sgn) noexcept
{
    return {{Copysign(mag.v[0], sgn.v[0]), Copysign(mag.v[1], sgn.v[1])}};
}
inline Double2 FlushDenormal(Double2 x) noexcept
{
    return {{FlushDenormal(x.v[0]), FlushDenormal(x.v[1])}};
}
inline Float2Fast Abs(Float2Fast x) noexcept { return {{Abs(x.v[0]), Abs(x.v[1])}}; }
inline Float2Fast FlushDenormal(Float2Fast x) noexcept
{
    return {{FlushDenormal(x.v[0]), FlushDenormal(x.v[1])}};
}
inline Float4 Abs(Float4 x) noexcept { return {{Abs(x.v[0]), Abs(x.v[1]), Abs(x.v[2]), Abs(x.v[3])}}; }
inline Float4 FlushDenormal(Float4 x) noexcept
{
    return {{FlushDenormal(x.v[0]), FlushDenormal(x.v[1]), FlushDenormal(x.v[2]), FlushDenormal(x.v[3])}};
}
inline Double2 Sqrt(Double2 x) noexcept { return {{Sqrt(x.v[0]), Sqrt(x.v[1])}}; }
inline Float2Fast Sqrt(Float2Fast x) noexcept { return {{Sqrt(x.v[0]), Sqrt(x.v[1])}}; }
inline Float4 Sqrt(Float4 x) noexcept { return {{Sqrt(x.v[0]), Sqrt(x.v[1]), Sqrt(x.v[2]), Sqrt(x.v[3])}}; }

#endif

#if defined(PROTOCODUSDSP_VECTOR_LANES) && defined(__aarch64__) \
    && !defined(__phdsp64__) && !defined(__phdsp32__)
#define PROTOCODUSDSP_NEON_FLOAT2 1
struct __attribute__((packed, aligned(4))) Float2
{
    typedef float Lanes __attribute__((vector_size(8)));
    Lanes v;
#else
struct Float2
{
    float v[2];
#endif

    static Float2 Of(float lane0, float lane1) noexcept { return {{lane0, lane1}}; }
    static Float2 Splat(float x) noexcept { return Of(x, x); }
    static Float2 Load(const float* p) noexcept { return Of(p[0], p[1]); }
    void Store(float* p) const noexcept { p[0] = v[0]; p[1] = v[1]; }
    float operator[](int lane) const noexcept { return v[lane]; }

    Float2 operator+(Float2 o) const noexcept;
    Float2 operator-(Float2 o) const noexcept;
    Float2 operator*(Float2 o) const noexcept;
    Float2 operator/(Float2 o) const noexcept;
    Float2 operator-() const noexcept { return Of(-v[0], -v[1]); }
    Float2& operator+=(Float2 o) noexcept { return *this = *this + o; }
    Float2& operator-=(Float2 o) noexcept { return *this = *this - o; }
    Float2& operator*=(Float2 o) noexcept { return *this = *this * o; }
    Float2& operator/=(Float2 o) noexcept { return *this = *this / o; }
};

namespace detail {

// A Float4 can still occupy the register from which the caller took two lanes.
// Keep each operand and result at its arithmetic width, even across adjacent
// inlined operations. The empty assembly constrains the native register width.
// The Jukebox frontend already leaves scalar operations scalar.
template <typename T>
inline T KeepFloat2Width(T value) noexcept
{
#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
    __asm__ volatile("" : "+w"(value));
#elif defined(__SSE__) && (defined(__GNUC__) || defined(__clang__))
    __asm__ volatile("" : "+x"(value));
#elif !defined(__phdsp__)
    const volatile T lane = value;
    value = lane;
#endif
    return value;
}

template <typename Operation, typename... Inputs>
inline Float2 ApplyFloat2(Operation op, Inputs... inputs) noexcept
{
#if defined(PROTOCODUSDSP_NEON_FLOAT2)
    return {KeepFloat2Width(op(KeepFloat2Width(inputs.v)...))};
#else
    const auto lane = [&](int i) { return KeepFloat2Width(op(KeepFloat2Width(inputs.v[i])...)); };
    return {{lane(0), lane(1)}};
#endif
}

} // namespace detail

inline Float2 Float2::operator+(Float2 o) const noexcept
{
    return detail::ApplyFloat2([](auto a, auto b) { return a + b; }, *this, o);
}
inline Float2 Float2::operator-(Float2 o) const noexcept
{
    return detail::ApplyFloat2([](auto a, auto b) { return a - b; }, *this, o);
}
inline Float2 Float2::operator*(Float2 o) const noexcept
{
    return detail::ApplyFloat2([](auto a, auto b) { return a * b; }, *this, o);
}
inline Float2 Float2::operator/(Float2 o) const noexcept
{
    return detail::ApplyFloat2([](auto a, auto b) { return a / b; }, *this, o);
}
inline Float2 MulAdd(Float2 addend, Float2 a, Float2 b) noexcept
{
    return detail::ApplyFloat2([](auto c, auto x, auto y) { return c + x * y; }, addend, a, b);
}
inline Float2 MulSub(Float2 minuend, Float2 a, Float2 b) noexcept
{
    return detail::ApplyFloat2([](auto c, auto x, auto y) { return c - x * y; }, minuend, a, b);
}
inline Float2 Min(Float2 a, Float2 b) noexcept
{
    return detail::ApplyFloat2([](auto x, auto y) { return Min(x, y); }, a, b);
}
inline Float2 Max(Float2 a, Float2 b) noexcept
{
    return detail::ApplyFloat2([](auto x, auto y) { return Max(x, y); }, a, b);
}
inline Float2 Clamp(Float2 x, Float2 low, Float2 high) noexcept
{
    return detail::ApplyFloat2([](auto v, auto lo, auto hi) { return Clamp(v, lo, hi); }, x, low, high);
}
inline Float2 Abs(Float2 x) noexcept { return Float2::Of(Abs(x[0]), Abs(x[1])); }
inline Float2 FlushDenormal(Float2 x) noexcept
{
    return detail::ApplyFloat2([](auto v, auto mag) { return mag < 1.0e-20f ? decltype(v){} : v; }, x, Abs(x));
}
inline Float2 Sqrt(Float2 x) noexcept
{
#if defined(PROTOCODUSDSP_ELEMENTWISE_SQRT)
    return detail::ApplyFloat2([](auto v) { return __builtin_elementwise_sqrt(v); }, x);
#elif defined(PROTOCODUSDSP_NEON_FLOAT2)
    return detail::ApplyFloat2([](Float2::Lanes v) { return Float2::Lanes{Sqrt(v[0]), Sqrt(v[1])}; }, x);
#else
    return detail::ApplyFloat2([](float v) { return Sqrt(v); }, x);
#endif
}

// The numbers, not alignof(double): the SDK also builds for targets where a
// double inside a struct is aligned to 4.
static_assert(sizeof(Double2) == 16 && alignof(Double2) == 8, "two doubles, aligned as one");
static_assert(sizeof(Float2) == 8 && alignof(Float2) == 4, "two floats, aligned as one");
static_assert(sizeof(Float2Fast) == 8 && alignof(Float2Fast) == 4, "two floats, aligned as one, barrier-free");
static_assert(sizeof(Float4) == 16 && alignof(Float4) == 4, "four floats, aligned as one");
static_assert(sizeof(Int4) == 16 && alignof(Int4) == 4 && alignof(Int4) <= 8, "four ints, aligned as one");
static_assert(sizeof(UInt4) == 16 && alignof(UInt4) == 4 && alignof(UInt4) <= 8, "four uints, aligned as one");

namespace detail {

// One value in every lane of T, or the value itself when T is a scalar, so a
// template over double, float and the lane types names its constants once.
template <typename T>
inline T Splat(double x) noexcept
{
    if constexpr (std::is_same<T, Double2>::value)
        return Double2::Splat(x);
    else if constexpr (std::is_same<T, Float2>::value)
        return Float2::Splat(static_cast<float>(x));
    else if constexpr (std::is_same<T, Float2Fast>::value)
        return Float2Fast::Splat(static_cast<float>(x));
    else if constexpr (std::is_same<T, Float4>::value)
        return Float4::Splat(static_cast<float>(x));
    else
        return static_cast<T>(x);
}

} // namespace detail

// Scalar-broadcast arithmetic operators (zero ambiguity with vector-vector ops).
inline Double2 operator+(Double2 a, double b) noexcept { return a + Double2::Splat(b); }
inline Double2 operator+(double a, Double2 b) noexcept { return Double2::Splat(a) + b; }
inline Double2 operator-(Double2 a, double b) noexcept { return a - Double2::Splat(b); }
inline Double2 operator-(double a, Double2 b) noexcept { return Double2::Splat(a) - b; }
inline Double2 operator*(Double2 a, double b) noexcept { return a * Double2::Splat(b); }
inline Double2 operator*(double a, Double2 b) noexcept { return Double2::Splat(a) * b; }
inline Double2 operator/(Double2 a, double b) noexcept { return a / Double2::Splat(b); }
inline Double2 operator/(double a, Double2 b) noexcept { return Double2::Splat(a) / b; }
inline Double2& operator+=(Double2& a, double b) noexcept { return a += Double2::Splat(b); }
inline Double2& operator-=(Double2& a, double b) noexcept { return a -= Double2::Splat(b); }
inline Double2& operator*=(Double2& a, double b) noexcept { return a *= Double2::Splat(b); }
inline Double2& operator/=(Double2& a, double b) noexcept { return a /= Double2::Splat(b); }

inline Float4 operator+(Float4 a, float b) noexcept { return a + Float4::Splat(b); }
inline Float4 operator+(float a, Float4 b) noexcept { return Float4::Splat(a) + b; }
inline Float4 operator-(Float4 a, float b) noexcept { return a - Float4::Splat(b); }
inline Float4 operator-(float a, Float4 b) noexcept { return Float4::Splat(a) - b; }
inline Float4 operator*(Float4 a, float b) noexcept { return a * Float4::Splat(b); }
inline Float4 operator*(float a, Float4 b) noexcept { return Float4::Splat(a) * b; }
inline Float4 operator/(Float4 a, float b) noexcept { return a / Float4::Splat(b); }
inline Float4 operator/(float a, Float4 b) noexcept { return Float4::Splat(a) / b; }
inline Float4& operator+=(Float4& a, float b) noexcept { return a += Float4::Splat(b); }
inline Float4& operator-=(Float4& a, float b) noexcept { return a -= Float4::Splat(b); }
inline Float4& operator*=(Float4& a, float b) noexcept { return a *= Float4::Splat(b); }
inline Float4& operator/=(Float4& a, float b) noexcept { return a /= Float4::Splat(b); }

inline Float2 operator+(Float2 a, float b) noexcept { return a + Float2::Splat(b); }
inline Float2 operator+(float a, Float2 b) noexcept { return Float2::Splat(a) + b; }
inline Float2 operator-(Float2 a, float b) noexcept { return a - Float2::Splat(b); }
inline Float2 operator-(float a, Float2 b) noexcept { return Float2::Splat(a) - b; }
inline Float2 operator*(Float2 a, float b) noexcept { return a * Float2::Splat(b); }
inline Float2 operator*(float a, Float2 b) noexcept { return Float2::Splat(a) * b; }
inline Float2 operator/(Float2 a, float b) noexcept { return a / Float2::Splat(b); }
inline Float2 operator/(float a, Float2 b) noexcept { return Float2::Splat(a) / b; }
inline Float2& operator+=(Float2& a, float b) noexcept { return a += Float2::Splat(b); }
inline Float2& operator-=(Float2& a, float b) noexcept { return a -= Float2::Splat(b); }
inline Float2& operator*=(Float2& a, float b) noexcept { return a *= Float2::Splat(b); }
inline Float2& operator/=(Float2& a, float b) noexcept { return a /= Float2::Splat(b); }

inline Float2Fast operator+(Float2Fast a, float b) noexcept { return a + Float2Fast::Splat(b); }
inline Float2Fast operator+(float a, Float2Fast b) noexcept { return Float2Fast::Splat(a) + b; }
inline Float2Fast operator-(Float2Fast a, float b) noexcept { return a - Float2Fast::Splat(b); }
inline Float2Fast operator-(float a, Float2Fast b) noexcept { return Float2Fast::Splat(a) - b; }
inline Float2Fast operator*(Float2Fast a, float b) noexcept { return a * Float2Fast::Splat(b); }
inline Float2Fast operator*(float a, Float2Fast b) noexcept { return Float2Fast::Splat(a) * b; }
inline Float2Fast operator/(Float2Fast a, float b) noexcept { return a / Float2Fast::Splat(b); }
inline Float2Fast operator/(float a, Float2Fast b) noexcept { return Float2Fast::Splat(a) / b; }
inline Float2Fast& operator+=(Float2Fast& a, float b) noexcept { return a += Float2Fast::Splat(b); }
inline Float2Fast& operator-=(Float2Fast& a, float b) noexcept { return a -= Float2Fast::Splat(b); }
inline Float2Fast& operator*=(Float2Fast& a, float b) noexcept { return a *= Float2Fast::Splat(b); }
inline Float2Fast& operator/=(Float2Fast& a, float b) noexcept { return a /= Float2Fast::Splat(b); }

inline Int4 operator+(Int4 a, std::int32_t b) noexcept { return a + Int4::Splat(b); }
inline Int4 operator+(std::int32_t a, Int4 b) noexcept { return Int4::Splat(a) + b; }
inline Int4 operator-(Int4 a, std::int32_t b) noexcept { return a - Int4::Splat(b); }
inline Int4 operator-(std::int32_t a, Int4 b) noexcept { return Int4::Splat(a) - b; }
inline Int4 operator*(Int4 a, std::int32_t b) noexcept { return a * Int4::Splat(b); }
inline Int4 operator*(std::int32_t a, Int4 b) noexcept { return Int4::Splat(a) * b; }
inline Int4 operator&(Int4 a, std::int32_t b) noexcept { return a & Int4::Splat(b); }
inline Int4 operator&(std::int32_t a, Int4 b) noexcept { return Int4::Splat(a) & b; }
inline Int4 operator|(Int4 a, std::int32_t b) noexcept { return a | Int4::Splat(b); }
inline Int4 operator|(std::int32_t a, Int4 b) noexcept { return Int4::Splat(a) | b; }
inline Int4 operator^(Int4 a, std::int32_t b) noexcept { return a ^ Int4::Splat(b); }
inline Int4 operator^(std::int32_t a, Int4 b) noexcept { return Int4::Splat(a) ^ b; }

inline UInt4 operator+(UInt4 a, std::uint32_t b) noexcept { return a + UInt4::Splat(b); }
inline UInt4 operator+(std::uint32_t a, UInt4 b) noexcept { return UInt4::Splat(a) + b; }
inline UInt4 operator-(UInt4 a, std::uint32_t b) noexcept { return a - UInt4::Splat(b); }
inline UInt4 operator-(std::uint32_t a, UInt4 b) noexcept { return UInt4::Splat(a) - b; }
inline UInt4 operator*(UInt4 a, std::uint32_t b) noexcept { return a * UInt4::Splat(b); }
inline UInt4 operator*(std::uint32_t a, UInt4 b) noexcept { return UInt4::Splat(a) * b; }
inline UInt4 operator&(UInt4 a, std::uint32_t b) noexcept { return a & UInt4::Splat(b); }
inline UInt4 operator&(std::uint32_t a, UInt4 b) noexcept { return UInt4::Splat(a) & b; }
inline UInt4 operator|(UInt4 a, std::uint32_t b) noexcept { return a | UInt4::Splat(b); }
inline UInt4 operator|(std::uint32_t a, UInt4 b) noexcept { return UInt4::Splat(a) | b; }
inline UInt4 operator^(UInt4 a, std::uint32_t b) noexcept { return a ^ UInt4::Splat(b); }
inline UInt4 operator^(std::uint32_t a, UInt4 b) noexcept { return UInt4::Splat(a) ^ b; }

// Bit-cast helpers for Float4 <-> UInt4/Int4 and magnitude bit guards.
inline UInt4 BitsOf(Float4 x) noexcept
{
    UInt4 out;
    MemCopy(&out, &x, sizeof out);
    return out;
}
inline Float4 Float4FromBits(UInt4 bits) noexcept
{
    Float4 out;
    MemCopy(&out, &bits, sizeof out);
    return out;
}
inline Float4 Float4FromBits(Int4 bits) noexcept
{
    Float4 out;
    MemCopy(&out, &bits, sizeof out);
    return out;
}
inline UInt4 AsUInt4(Int4 x) noexcept
{
    UInt4 out;
    MemCopy(&out, &x, sizeof out);
    return out;
}
inline Int4 AsInt4(UInt4 x) noexcept
{
    Int4 out;
    MemCopy(&out, &x, sizeof out);
    return out;
}
inline Float4 Copysign(Float4 mag, Float4 sgn) noexcept
{
    return Float4FromBits((BitsOf(mag) & 0x7fffffffu) | (BitsOf(sgn) & 0x80000000u));
}
inline bool AnyTrue(Int4 mask) noexcept
{
    std::uint64_t lanes[2] {};
    MemCopy(lanes, &mask, sizeof lanes);
    return (lanes[0] | lanes[1]) != 0;
}
inline bool AllTrue(Int4 mask) noexcept
{
    std::uint64_t lanes[2] {};
    MemCopy(lanes, &mask, sizeof lanes);
    return (lanes[0] & lanes[1]) == ~0ull;
}

inline UInt4 Select(UInt4 mask, UInt4 a, UInt4 b) noexcept { return (mask & a) | (~mask & b); }
inline Float4 Select(UInt4 mask, Float4 a, Float4 b) noexcept
{
    return Float4FromBits((mask & BitsOf(a)) | (~mask & BitsOf(b)));
}

inline bool AnyMagBitsExceed(Float4 x, std::uint32_t limitBits) noexcept
{
    const Int4 exceeded = (BitsOf(x) & 0x7fffffffu) > UInt4::Splat(limitBits);
    std::uint64_t lanes[2] {};
    MemCopy(lanes, &exceeded, sizeof lanes);
    return (lanes[0] | lanes[1]) != 0;
}

inline bool AnyMagBitsExceed(Float4 a, Float4 b, Float4 c, Float4 d, std::uint32_t limitBits) noexcept
{
    const UInt4 mask = UInt4::Splat(0x7fffffffu);
    const UInt4 limit = UInt4::Splat(limitBits);
    const Int4 any = ((BitsOf(a) & mask) > limit) | ((BitsOf(b) & mask) > limit)
                   | ((BitsOf(c) & mask) > limit) | ((BitsOf(d) & mask) > limit);
    std::uint64_t lanes[2] {};
    MemCopy(lanes, &any, sizeof lanes);
    return (lanes[0] | lanes[1]) != 0;
}

inline bool AnyMagBitsExceed(Double2 x, std::uint64_t limitBits) noexcept
{
#if defined(PROTOCODUSDSP_VECTOR_LANES)
    typedef std::uint64_t U2 __attribute__((vector_size(16)));
    typedef std::int64_t I2 __attribute__((vector_size(16)));
    U2 bits;
    MemCopy(&bits, &x, sizeof bits);
    const I2 exceeded = (bits & U2{0x7fffffffffffffffull, 0x7fffffffffffffffull}) > U2{limitBits, limitBits};
    std::uint64_t lanes[2] {};
    MemCopy(lanes, &exceeded, sizeof lanes);
    return (lanes[0] | lanes[1]) != 0;
#else
    return ((BitsOf(x.v[0]) & 0x7fffffffffffffffull) > limitBits)
        || ((BitsOf(x.v[1]) & 0x7fffffffffffffffull) > limitBits);
#endif
}

inline Double2 FlushTiny(Double2 x, double threshold = 1.0e-100) noexcept
{
    const std::uint64_t tBits = threshold > 0.0 ? BitsOf(threshold) : 0ull;
#if defined(PROTOCODUSDSP_VECTOR_LANES)
    typedef std::uint64_t U2 __attribute__((vector_size(16)));
    typedef std::int64_t I2 __attribute__((vector_size(16)));
    U2 bits;
    MemCopy(&bits, &x, sizeof bits);
    const U2 mag = bits & U2{0x7fffffffffffffffull, 0x7fffffffffffffffull};
    const I2 keep = (mag >= U2{tBits, tBits}) & (mag <= U2{0x7ff0000000000000ull, 0x7ff0000000000000ull});
    bits &= (U2)keep;
    Double2 out;
    MemCopy(&out, &bits, sizeof out);
    return out;
#else
    const auto clean = [tBits](double v) noexcept {
        const std::uint64_t mag = BitsOf(v) & 0x7fffffffffffffffull;
        return (mag >= tBits && mag <= 0x7ff0000000000000ull) ? v : 0.0;
    };
    return Double2::Of(clean(x.v[0]), clean(x.v[1]));
#endif
}

inline Float4 FlushTiny(Float4 x, float threshold = 1.0e-18f) noexcept
{
    const std::uint32_t tBits = threshold > 0.0f ? BitsOf(threshold) : 0u;
    const UInt4 mag = BitsOf(x) & 0x7fffffffu;
    const Int4 keep = (mag >= UInt4::Splat(tBits)) & (mag <= UInt4::Splat(0x7f800000u));
    return Select(keep, x, Float4::Splat(0.0f));
}

inline Float2 FlushTiny(Float2 x, float threshold = 1.0e-18f) noexcept
{
    return Float2::Of(FlushTiny(x[0], threshold), FlushTiny(x[1], threshold));
}

inline Float2Fast FlushTiny(Float2Fast x, float threshold = 1.0e-18f) noexcept
{
    const std::uint32_t tBits = threshold > 0.0f ? BitsOf(threshold) : 0u;
#if defined(PROTOCODUSDSP_VECTOR_LANES)
    typedef std::uint32_t U2 __attribute__((vector_size(8)));
    typedef std::int32_t I2 __attribute__((vector_size(8)));
    U2 bits;
    MemCopy(&bits, &x, sizeof bits);
    const U2 mag = bits & U2{0x7fffffffu, 0x7fffffffu};
    const I2 keep = (mag >= U2{tBits, tBits}) & (mag <= U2{0x7f800000u, 0x7f800000u});
    bits &= (U2)keep;
    Float2Fast out;
    MemCopy(&out, &bits, sizeof out);
    return out;
#else
    const auto clean = [tBits](float v) noexcept {
        const std::uint32_t mag = BitsOf(v) & 0x7fffffffu;
        return (mag >= tBits && mag <= 0x7f800000u) ? v : 0.0f;
    };
    return Float2Fast::Of(clean(x.v[0]), clean(x.v[1]));
#endif
}

inline Double2 Sanitize(Double2 x, double limit) noexcept
{
    if (!(limit >= 0.0))
        return Double2::Splat(0.0);
#if defined(PROTOCODUSDSP_VECTOR_LANES)
    typedef std::uint64_t U2 __attribute__((vector_size(16)));
    typedef std::int64_t I2 __attribute__((vector_size(16)));
    U2 bits;
    MemCopy(&bits, &x, sizeof bits);
    const U2 mag = bits & U2{0x7fffffffffffffffull, 0x7fffffffffffffffull};
    const I2 keep = (mag >= U2{0x0010000000000000ull, 0x0010000000000000ull})
                  & (mag < U2{0x7ff0000000000000ull, 0x7ff0000000000000ull});
    bits &= (U2)keep;
    Double2 clean;
    MemCopy(&clean, &bits, sizeof clean);
    return Clamp(clean, Double2::Splat(-limit), Double2::Splat(limit));
#else
    return Double2::Of(Sanitize(x.v[0], limit), Sanitize(x.v[1], limit));
#endif
}

inline Float4 Sanitize(Float4 x, float limit) noexcept
{
    if (!(limit >= 0.0f))
        return Float4::Splat(0.0f);
    const UInt4 mag = BitsOf(x) & 0x7fffffffu;
    const Int4 keep = (mag >= UInt4::Splat(0x00800000u)) & (mag < UInt4::Splat(0x7f800000u));
    return Clamp(Select(keep, x, Float4::Splat(0.0f)), Float4::Splat(-limit), Float4::Splat(limit));
}

// The lanes added in a fixed order, the same in every build: v0 + v1, and
// (v0 + v1) + (v2 + v3).
inline double Sum(Double2 x) noexcept { return x.v[0] + x.v[1]; }
inline float Sum(Float2 x) noexcept
{
#if defined(PROTOCODUSDSP_NEON_FLOAT2)
    const Float2::Lanes lanes = detail::KeepFloat2Width(x.v);
    return lanes[0] + lanes[1];
#else
    return detail::KeepFloat2Width(detail::KeepFloat2Width(x.v[0]) + detail::KeepFloat2Width(x.v[1]));
#endif
}
#undef PROTOCODUSDSP_NEON_FLOAT2
inline float Sum(Float4 x) noexcept { return (x.v[0] + x.v[1]) + (x.v[2] + x.v[3]); }
inline float Sum(Float2Fast x) noexcept { return x.v[0] + x.v[1]; }

// Keep lane order when crossing a float table / double feedback boundary.
// Load and Store on the packed types also work at scalar-aligned addresses.
inline Double2 WidenLow(Float4 x) noexcept { return Double2::Of(x[0], x[1]); }
inline Double2 WidenHigh(Float4 x) noexcept { return Double2::Of(x[2], x[3]); }
inline Float4 ToFloat4(Double2 low, Double2 high) noexcept
{
    return Float4::Of(static_cast<float>(low[0]), static_cast<float>(low[1]),
                      static_cast<float>(high[0]), static_cast<float>(high[1]));
}

// Lane 0 of each, and lane 1 of each: two two-lane results gathered for a
// store or a further step.
inline Double2 Low(Double2 a, Double2 b) noexcept { return Double2::Of(a.v[0], b.v[0]); }
inline Double2 High(Double2 a, Double2 b) noexcept { return Double2::Of(a.v[1], b.v[1]); }
inline Float2 Low(Float2 a, Float2 b) noexcept { return Float2::Of(a.v[0], b.v[0]); }
inline Float2 High(Float2 a, Float2 b) noexcept { return Float2::Of(a.v[1], b.v[1]); }
inline Float2Fast Low(Float2Fast a, Float2Fast b) noexcept { return Float2Fast::Of(a.v[0], b.v[0]); }
inline Float2Fast High(Float2Fast a, Float2Fast b) noexcept { return Float2Fast::Of(a.v[1], b.v[1]); }

inline Double2 Swapped(Double2 x) noexcept { return Double2::Of(x.v[1], x.v[0]); }
inline Float2 Swapped(Float2 x) noexcept { return Float2::Of(x.v[1], x.v[0]); }
inline Float2Fast Swapped(Float2Fast x) noexcept { return Float2Fast::Of(x.v[1], x.v[0]); }

inline Double2 Clamp(Double2 x, double low, double high) noexcept
{
    return Clamp(x, Double2::Splat(low), Double2::Splat(high));
}

inline Float4 ToFloat4Clamped(Double2 low, Double2 high, double limit = 1.0e30) noexcept
{
    return ToFloat4(Clamp(low, -limit, limit), Clamp(high, -limit, limit));
}

inline Float2 Clamp(Float2 x, float low, float high) noexcept
{
    return Clamp(x, Float2::Splat(low), Float2::Splat(high));
}

inline Float2Fast Clamp(Float2Fast x, float low, float high) noexcept
{
    return Clamp(x, Float2Fast::Splat(low), Float2Fast::Splat(high));
}

inline Float4 Clamp(Float4 x, float low, float high) noexcept
{
    return Clamp(x, Float4::Splat(low), Float4::Splat(high));
}

inline void Transpose4x4(Float4& r0, Float4& r1, Float4& r2, Float4& r3) noexcept
{
#if defined(PROTOCODUSDSP_VECTOR_LANES) && defined(__clang__)
    const Float4::Lanes t0 = __builtin_shufflevector(r0.v, r1.v, 0, 4, 1, 5);
    const Float4::Lanes t1 = __builtin_shufflevector(r2.v, r3.v, 0, 4, 1, 5);
    const Float4::Lanes t2 = __builtin_shufflevector(r0.v, r1.v, 2, 6, 3, 7);
    const Float4::Lanes t3 = __builtin_shufflevector(r2.v, r3.v, 2, 6, 3, 7);
    r0 = {__builtin_shufflevector(t0, t1, 0, 1, 4, 5)};
    r1 = {__builtin_shufflevector(t0, t1, 2, 3, 6, 7)};
    r2 = {__builtin_shufflevector(t2, t3, 0, 1, 4, 5)};
    r3 = {__builtin_shufflevector(t2, t3, 2, 3, 6, 7)};
#else
    const Float4 c0 = Float4::Of(r0.v[0], r1.v[0], r2.v[0], r3.v[0]);
    const Float4 c1 = Float4::Of(r0.v[1], r1.v[1], r2.v[1], r3.v[1]);
    const Float4 c2 = Float4::Of(r0.v[2], r1.v[2], r2.v[2], r3.v[2]);
    const Float4 c3 = Float4::Of(r0.v[3], r1.v[3], r2.v[3], r3.v[3]);
    r0 = c0;
    r1 = c1;
    r2 = c2;
    r3 = c3;
#endif
}

// Orthonormal 4-point Walsh-Hadamard transform across four Float4 vectors (lane-wise, 0.5x scale).
inline void Hadamard4(Float4& x0, Float4& x1, Float4& x2, Float4& x3) noexcept
{
    const Float4 s0 = x0 + x1, d0 = x0 - x1;
    const Float4 s1 = x2 + x3, d1 = x2 - x3;
    const Float4 half = Float4::Splat(0.5f);
    x0 = half * (s0 + s1);
    x1 = half * (d0 + d1);
    x2 = half * (s0 - s1);
    x3 = half * (d0 - d1);
}

namespace detail {

inline Float4 Hadamard4Unscaled(Float4 x) noexcept
{
#if defined(PROTOCODUSDSP_VECTOR_LANES) && defined(__clang__)
    const Float4::Lanes u = __builtin_shufflevector(x.v, x.v, 0, 0, 2, 2)
                          + __builtin_shufflevector(x.v, -x.v, 1, 5, 3, 7);
    return {__builtin_shufflevector(u, u, 0, 1, 0, 1)
          + __builtin_shufflevector(u, -u, 2, 3, 6, 7)};
#else
    const float s0 = x.v[0] + x.v[1], d0 = x.v[0] - x.v[1];
    const float s1 = x.v[2] + x.v[3], d1 = x.v[2] - x.v[3];
    return Float4::Of(s0 + s1, d0 + d1, s0 - s1, d0 - d1);
#endif
}

} // namespace detail

// Orthonormal 4-point Walsh-Hadamard transform of the 4 lanes of a single Float4 (0.5x scale).
inline Float4 Hadamard4(Float4 x) noexcept
{
    return Float4::Splat(0.5f) * detail::Hadamard4Unscaled(x);
}

// Swaps adjacent lane pairs: [x0, x1, x2, x3] -> [x1, x0, x3, x2].
inline Float4 SwapPairs(Float4 x) noexcept
{
#if defined(PROTOCODUSDSP_VECTOR_LANES) && defined(__clang__)
    return {__builtin_shufflevector(x.v, x.v, 1, 0, 3, 2)};
#else
    return Float4::Of(x.v[1], x.v[0], x.v[3], x.v[2]);
#endif
}

// Reverses all 4 lanes: [x0, x1, x2, x3] -> [x3, x2, x1, x0].
inline Float4 Reverse(Float4 x) noexcept
{
#if defined(PROTOCODUSDSP_VECTOR_LANES) && defined(__clang__)
    return {__builtin_shufflevector(x.v, x.v, 3, 2, 1, 0)};
#else
    return Float4::Of(x.v[3], x.v[2], x.v[1], x.v[0]);
#endif
}

// H2 (across lanes) times H4 (across pairs). Pair i holds x[i] and x[i+4]
// on both input and output, as in StudioRoom's eight delay lines.
inline void Hadamard8Unscaled(Double2& p0, Double2& p1, Double2& p2, Double2& p3) noexcept
{
    const Double2 s0 = p0 + p1, d0 = p0 - p1;
    const Double2 s1 = p2 + p3, d1 = p2 - p3;
    const auto butterfly = [](Double2 x) { return Double2::Of(x[0] + x[1], x[0] - x[1]); };
    p0 = butterfly(s0 + s1);
    p1 = butterfly(d0 + d1);
    p2 = butterfly(s0 - s1);
    p3 = butterfly(d0 - d1);
}

inline void Hadamard8(Double2& p0, Double2& p1, Double2& p2, Double2& p3) noexcept
{
    Hadamard8Unscaled(p0, p1, p2, p3);
    const Double2 scale = Double2::Splat(0.35355339059327376); // 1 / sqrt(8)
    p0 *= scale;
    p1 *= scale;
    p2 *= scale;
    p3 *= scale;
}

inline void Hadamard8(double (&x)[8]) noexcept
{
    Double2 p0 = Double2::Of(x[0], x[4]), p1 = Double2::Of(x[1], x[5]);
    Double2 p2 = Double2::Of(x[2], x[6]), p3 = Double2::Of(x[3], x[7]);
    Hadamard8(p0, p1, p2, p3);
    Low(p0, p1).Store(x);
    Low(p2, p3).Store(x + 2);
    High(p0, p1).Store(x + 4);
    High(p2, p3).Store(x + 6);
}

inline void Hadamard8(Float4& lo, Float4& hi) noexcept
{
    const Float4 a = detail::Hadamard4Unscaled(lo), b = detail::Hadamard4Unscaled(hi);
    const Float4 scale = Float4::Splat(0.35355339f); // 1 / sqrt(8)
    lo = (a + b) * scale;
    hi = (a - b) * scale;
}

inline void Hadamard8(float (&x)[8]) noexcept
{
    Float4 lo = Float4::Load(x), hi = Float4::Load(x + 4);
    Hadamard8(lo, hi);
    lo.Store(x);
    hi.Store(x + 4);
}

// Unscaled 16-point fast Walsh-Hadamard transform across four Float4 rows (pure SIMD via Transpose4x4).
inline void Hadamard16Unscaled(Float4& r0, Float4& r1, Float4& r2, Float4& r3) noexcept
{
    Transpose4x4(r0, r1, r2, r3);
    const Float4 s0 = r0 + r1, d0 = r0 - r1;
    const Float4 s1 = r2 + r3, d1 = r2 - r3;
    Float4 c0 = s0 + s1, c1 = d0 + d1, c2 = s0 - s1, c3 = d0 - d1;
    Transpose4x4(c0, c1, c2, c3);
    const Float4 a0 = c0 + c1, a1 = c0 - c1;
    const Float4 a2 = c2 + c3, a3 = c2 - c3;
    r0 = a0 + a2;
    r1 = a1 + a3;
    r2 = a0 - a2;
    r3 = a1 - a3;
}

// Orthonormal 16-point fast Walsh-Hadamard transform across four Float4 rows (0.25x scale).
inline void Hadamard16(Float4& r0, Float4& r1, Float4& r2, Float4& r3) noexcept
{
    Hadamard16Unscaled(r0, r1, r2, r3);
    const Float4 quarter = Float4::Splat(0.25f);
    r0 *= quarter;
    r1 *= quarter;
    r2 *= quarter;
    r3 *= quarter;
}

inline void Hadamard16(float (&x)[16]) noexcept
{
    Float4 r0 = Float4::Load(x + 0), r1 = Float4::Load(x + 4), r2 = Float4::Load(x + 8), r3 = Float4::Load(x + 12);
    Hadamard16(r0, r1, r2, r3);
    r0.Store(x + 0);
    r1.Store(x + 4);
    r2.Store(x + 8);
    r3.Store(x + 12);
}

// 4-point Catmull-Rom cubic Hermite interpolation for fractional delay t in [0, 1].
inline float CatmullRom(float ym1, float y0, float y1, float y2, float t) noexcept
{
    const float c1 = 0.5f * (y1 - ym1);
    const float c2 = ym1 - 2.5f * y0 + 2.0f * y1 - 0.5f * y2;
    const float c3 = 0.5f * (y2 - ym1) + 1.5f * (y0 - y1);
    return y0 + t * (c1 + t * (c2 + t * c3));
}

inline double CatmullRom(double ym1, double y0, double y1, double y2, double t) noexcept
{
    const double c1 = 0.5 * (y1 - ym1);
    const double c2 = ym1 - 2.5 * y0 + 2.0 * y1 - 0.5 * y2;
    const double c3 = 0.5 * (y2 - ym1) + 1.5 * (y0 - y1);
    return y0 + t * (c1 + t * (c2 + t * c3));
}

inline Float4 CatmullRom(Float4 ym1, Float4 y0, Float4 y1, Float4 y2, Float4 t) noexcept
{
    const Float4 half = Float4::Splat(0.5f);
    const Float4 c1 = half * (y1 - ym1);
    const Float4 c2 = MulSub(MulAdd(MulSub(ym1, Float4::Splat(2.5f), y0), Float4::Splat(2.0f), y1), half, y2);
    const Float4 c3 = MulAdd(half * (y2 - ym1), Float4::Splat(1.5f), y0 - y1);
    return MulAdd(y0, t, MulAdd(c1, t, MulAdd(c2, t, c3)));
}

inline Float4 CatmullRom(Float4 ym1, Float4 y0, Float4 y1, Float4 y2, float t) noexcept
{
    return CatmullRom(ym1, y0, y1, y2, Float4::Splat(t));
}

inline Double2 CatmullRom(Double2 ym1, Double2 y0, Double2 y1, Double2 y2, Double2 t) noexcept
{
    const Double2 half = Double2::Splat(0.5);
    const Double2 c1 = half * (y1 - ym1);
    const Double2 c2 = MulSub(MulAdd(MulSub(ym1, Double2::Splat(2.5), y0), Double2::Splat(2.0), y1), half, y2);
    const Double2 c3 = MulAdd(half * (y2 - ym1), Double2::Splat(1.5), y0 - y1);
    return MulAdd(y0, t, MulAdd(c1, t, MulAdd(c2, t, c3)));
}

inline Double2 CatmullRom(Double2 ym1, Double2 y0, Double2 y1, Double2 y2, double t) noexcept
{
    return CatmullRom(ym1, y0, y1, y2, Double2::Splat(t));
}

inline Double2 Exp2(Double2 x) noexcept;
inline Double2 Log(Double2 x) noexcept;

namespace detail {

inline Double2 FromExp2Table(std::int64_t k0, std::int64_t k1, Double2 p) noexcept
{
    const Exp2Entry& t0 = kExp2Table[k0 & 127];
    const Exp2Entry& t1 = kExp2Table[k1 & 127];
    const Double2 hi = Double2::Of(t0.hi, t1.hi);
    const Double2 lo = Double2::Of(t0.lo, t1.lo);
    const Double2 scale = Double2::Of(PowerOfTwo(static_cast<int>(k0 >> 7)), PowerOfTwo(static_cast<int>(k1 >> 7)));
    return (hi + MulAdd(lo, hi, p)) * scale;
}

#if defined(__GNUC__) || defined(__clang__)
#define PROTOCODUSDSP_COLD_FALLBACK __attribute__((noinline))
#else
#define PROTOCODUSDSP_COLD_FALLBACK
#endif

PROTOCODUSDSP_COLD_FALLBACK inline Double2 Exp2Fallback(Double2 x) noexcept
{
    return Double2::Of(Exp2(x.v[0]), Exp2(x.v[1]));
}
PROTOCODUSDSP_COLD_FALLBACK inline Double2 ExpFallback(Double2 x) noexcept
{
    return Double2::Of(Exp(x.v[0]), Exp(x.v[1]));
}
PROTOCODUSDSP_COLD_FALLBACK inline Double2 Log2Fallback(Double2 x) noexcept
{
    return Double2::Of(Log2(x.v[0]), Log2(x.v[1]));
}
PROTOCODUSDSP_COLD_FALLBACK inline Double2 LogFallback(Double2 x) noexcept
{
    return Double2::Of(Log(x.v[0]), Log(x.v[1]));
}
PROTOCODUSDSP_COLD_FALLBACK inline Double2 Log1pLarge(Double2 u) noexcept
{
    const Double2 a = Abs(u);
    if (a.v[0] >= 0.25 && u.v[0] > -1.0 && u.v[0] < kInfinity
        && a.v[1] >= 0.25 && u.v[1] > -1.0 && u.v[1] < kInfinity)
    {
        return Log(Double2::Splat(1.0) + u);
    }
    return Double2::Of(Log1p(u.v[0]), Log1p(u.v[1]));
}
PROTOCODUSDSP_COLD_FALLBACK inline Double2 TanhLarge(Double2 x) noexcept
{
    const Double2 a = Abs(x);
    if (a.v[0] >= 0.625 && a.v[0] <= 22.0 && a.v[1] >= 0.625 && a.v[1] <= 22.0)
        return Copysign(Double2::Splat(1.0) - Double2::Splat(2.0) / (Exp2(Double2::Splat(2.0 * kLog2e) * a) + Double2::Splat(1.0)), x);
    if (a.v[0] > 22.0 && a.v[1] > 22.0)
        return Copysign(Double2::Splat(1.0), x);
    return Double2::Of(Tanh(x.v[0]), Tanh(x.v[1]));
}
PROTOCODUSDSP_COLD_FALLBACK inline Double2 TanhFastFallback(Double2 x) noexcept
{
    return Double2::Of(TanhFast(x.v[0]), TanhFast(x.v[1]));
}
PROTOCODUSDSP_COLD_FALLBACK inline Double2 TanhEstrinFallback(Double2 x) noexcept
{
    return Double2::Of(TanhEstrin(x.v[0]), TanhEstrin(x.v[1]));
}

#undef PROTOCODUSDSP_COLD_FALLBACK

} // namespace detail

// Vectorized transcendental & dynamics helpers (Double2 / Float4).
inline Double2 Exp2(Double2 x) noexcept
{
    if (x.v[0] >= -1022.0 && x.v[0] < 1023.99609375 && x.v[1] >= -1022.0 && x.v[1] < 1023.99609375)
    {
        constexpr double kShifter = 6755399441055744.0 / 128.0;
        const Double2 shifter = Double2::Splat(kShifter);
        const Double2 sum = x + shifter;
        const Double2 kf = sum - shifter;
        std::uint64_t sumBits[2] {};
        MemCopy(sumBits, &sum, sizeof sumBits);
        const std::uint64_t shifterBits = BitsOf(kShifter);
        const std::int64_t k0 = static_cast<std::int64_t>(sumBits[0] - shifterBits);
        const std::int64_t k1 = static_cast<std::int64_t>(sumBits[1] - shifterBits);
        const Double2 r = x - kf;
        const Double2 r2 = r * r;
        const Double2 p = r * (MulAdd(Double2::Splat(6.93147180559945309417e-01), r, Double2::Splat(2.40226506959100710066e-01))
                               + r2 * (MulAdd(Double2::Splat(5.55041086648215799531e-02), r, Double2::Splat(9.61812910762847723198e-03))
                                       + r2 * 1.33335581464284434234e-03));
        return detail::FromExp2Table(k0, k1, p);
    }
    return detail::Exp2Fallback(x);
}

inline Double2 Exp(Double2 x) noexcept
{
    if (x.v[0] > -708.39 && x.v[0] < 709.78 && x.v[1] > -708.39 && x.v[1] < 709.78)
    {
        constexpr double kShifter = 6755399441055744.0;
        const Double2 shifter = Double2::Splat(kShifter);
        const Double2 sum = MulAdd(shifter, x, Double2::Splat(128.0 * kLog2e));
        const Double2 kf = sum - shifter;
        std::uint64_t sumBits[2] {};
        MemCopy(sumBits, &sum, sizeof sumBits);
        const std::uint64_t shifterBits = BitsOf(kShifter);
        const std::int64_t k0 = static_cast<std::int64_t>(sumBits[0] - shifterBits);
        const std::int64_t k1 = static_cast<std::int64_t>(sumBits[1] - shifterBits);
        const Double2 r = MulSub(MulSub(x, kf, Double2::Splat(detail::kLn2Hi / 128.0)),
                                 kf, Double2::Splat(detail::kLn2Lo / 128.0));
        const Double2 r2 = r * r;
        const Double2 p = MulAdd(r, r2, MulAdd(Double2::Splat(0.5), r, Double2::Splat(1.0 / 6.0))
                                        + r2 * MulAdd(Double2::Splat(1.0 / 24.0), r, Double2::Splat(1.0 / 120.0)));
        return detail::FromExp2Table(k0, k1, p);
    }
    return detail::ExpFallback(x);
}

inline Double2 Log2(Double2 x) noexcept
{
    if (x.v[0] >= 2.2250738585072014e-308 && x.v[0] < detail::kInfinity
        && x.v[1] >= 2.2250738585072014e-308 && x.v[1] < detail::kInfinity)
    {
        const detail::LogParts r0 = detail::ReduceLog(x.v[0], detail::kLog2Table);
        const detail::LogParts r1 = detail::ReduceLog(x.v[1], detail::kLog2Table);
        const Double2 hi = Double2::Of(r0.e + r0.hi, r1.e + r1.hi);
        const Double2 u = Double2::Of(r0.u, r1.u);
        const Double2 lo = Double2::Of(r0.lo, r1.lo);
        const Double2 uHi = Double2::Of(DoubleFromBits(BitsOf(r0.u) & 0xffffffff00000000ull),
                                        DoubleFromBits(BitsOf(r1.u) & 0xffffffff00000000ull));
        const Double2 v = uHi * detail::kLog2eHi;
        const Double2 vLo = MulAdd((u - uHi) * detail::kLog2eHi, u, Double2::Splat(detail::kLog2eLo));
        const Double2 sum = hi + v;
        const Double2 carry = (hi - sum) + v;
        const Double2 u2 = u * u;
        const Double2 t0 = MulAdd(Double2::Splat(-0.5), u, Double2::Splat(1.0 / 3.0));
        const Double2 t1 = MulAdd(Double2::Splat(-0.25), u, Double2::Splat(0.2));
        const Double2 t2 = MulSub(MulAdd(Double2::Splat(-1.0 / 6.0), u, Double2::Splat(1.0 / 7.0)),
                                  u2, Double2::Splat(0.125));
        const Double2 tail = u2 * MulAdd(t0, u2, MulAdd(t1, u2, t2));
        return sum + (carry + MulAdd(vLo + lo, tail, Double2::Splat(kLog2e)));
    }
    return detail::Log2Fallback(x);
}

inline Double2 Log(Double2 x) noexcept
{
    if (x.v[0] > 0.0 && x.v[0] < detail::kInfinity && x.v[1] > 0.0 && x.v[1] < detail::kInfinity)
    {
        const detail::LogParts r0 = detail::ReduceLog(x.v[0], detail::kLogTable);
        const detail::LogParts r1 = detail::ReduceLog(x.v[1], detail::kLogTable);
        const Double2 e = Double2::Of(r0.e, r1.e);
        const Double2 hi = MulAdd(Double2::Of(r0.hi, r1.hi), e, Double2::Splat(detail::kLn2Hi));
        const Double2 u = Double2::Of(r0.u, r1.u);
        const Double2 lo = Double2::Of(r0.lo, r1.lo);
        const Double2 sum = hi + u;
        const Double2 carry = (hi - sum) + u;
        const Double2 u2 = u * u;
        const Double2 t0 = MulAdd(Double2::Splat(-0.5), u, Double2::Splat(1.0 / 3.0));
        const Double2 t1 = MulAdd(Double2::Splat(-0.25), u, Double2::Splat(0.2));
        const Double2 t2 = MulSub(MulAdd(Double2::Splat(-1.0 / 6.0), u, Double2::Splat(1.0 / 7.0)),
                                  u2, Double2::Splat(0.125));
        const Double2 tail = u2 * MulAdd(t0, u2, MulAdd(t1, u2, t2));
        return sum + (carry + (MulAdd(lo, e, Double2::Splat(detail::kLn2Lo)) + tail));
    }
    return detail::LogFallback(x);
}

inline Double2 Atan(Double2 x) noexcept
{
    const auto prep = [](double a, double& base, double& t, double& extra) noexcept {
        if (a > 2.41421356237309504880)
        {
            base = kHalfPi;
            t = -1.0 / a;
            extra = 6.123233995736765886130e-17;
        }
        else if (a > 0.66)
        {
            base = 0.25 * kPi;
            t = (a - 1.0) / (a + 1.0);
            extra = 0.5 * 6.123233995736765886130e-17;
        }
        else
        {
            base = 0.0;
            t = a;
            extra = 0.0;
        }
    };
    const Double2 ax = Abs(x);
    double b0 = 0.0, b1 = 0.0, t0 = 0.0, t1 = 0.0, e0 = 0.0, e1 = 0.0;
    prep(ax.v[0], b0, t0, e0);
    prep(ax.v[1], b1, t1, e1);
    const Double2 base = Double2::Of(b0, b1);
    const Double2 t = Double2::Of(t0, t1);
    const Double2 extra = Double2::Of(e0, e1);
    const Double2 z = t * t;
    Double2 p = MulAdd(Double2::Splat(-1.615753718733365076637e1), z, Double2::Splat(-8.750608600031904122785e-1));
    p = MulAdd(Double2::Splat(-7.500855792314704667340e1), p, z);
    p = MulAdd(Double2::Splat(-1.228866684490136173410e2), p, z);
    p = MulAdd(Double2::Splat(-6.485021904942025371773e1), p, z);
    Double2 q = z + 2.485846490142306297962e1;
    q = MulAdd(Double2::Splat(1.650270098316988542046e2), q, z);
    q = MulAdd(Double2::Splat(4.328810604912902668951e2), q, z);
    q = MulAdd(Double2::Splat(4.853903996359136964868e2), q, z);
    q = MulAdd(Double2::Splat(1.945506571482613964425e2), q, z);
    const Double2 result = base + (MulAdd(t, t * z, p / q) + extra);
    return Copysign(result, x);
}

inline Double2 TanhFast(Double2 x) noexcept
{
    if (!AnyMagBitsExceed(x, 0x3fefffffffffffffull)) // both lanes |x| < 1.0
    {
        const Double2 u = x * x;
        const Double2 u2 = u * u;
        const Double2 top = MulAdd(Double2::Splat(0.016720855179576926), u, Double2::Splat(-0.00305822903759879));
        const Double2 high = MulAdd(Double2::Splat(0.1328072064598552), u, Double2::Splat(-0.051585988404218436));
        const Double2 low = MulAdd(Double2::Splat(0.9999993948006496), u, Double2::Splat(-0.3332895137021704));
        return x * MulAdd(low, u2, MulAdd(high, u2, top));
    }
    const Double2 a = Abs(x);
    if (a.v[0] >= 1.0 && a.v[0] < 5.0 && a.v[1] >= 1.0 && a.v[1] < 5.0)
    {
        const Double2 pos = a * 32.0;
        const int i0 = static_cast<int>(pos.v[0]);
        const int i1 = static_cast<int>(pos.v[1]);
        const Double2 t = pos - Double2::Of(static_cast<double>(i0), static_cast<double>(i1));
        const detail::CubicPiece& p0 = detail::kTanhFastFine[i0 - 32];
        const detail::CubicPiece& p1 = detail::kTanhFastFine[i1 - 32];
        const Double2 c3 = Double2::Of(p0.c3, p1.c3);
        const Double2 c2 = Double2::Of(p0.c2, p1.c2);
        const Double2 c1 = Double2::Of(p0.c1, p1.c1);
        const Double2 c0 = Double2::Of(p0.c0, p1.c0);
        return Copysign(MulAdd(c0, t, MulAdd(c1, t, MulAdd(c2, t, c3))), x);
    }
    if (a.v[0] >= 19.0 && a.v[1] >= 19.0)
        return Copysign(Double2::Splat(1.0), x);
    return detail::TanhFastFallback(x);
}

inline Float4 TanhFast(Float4 x) noexcept
{
    if (!AnyMagBitsExceed(x, 0x3f7fffffu)) // all lanes |x| < 1.0f
    {
        const Float4 u = x * x;
        const Float4 u2 = u * u;
        const Float4 top = MulAdd(Float4::Splat(0.016720855f), u, Float4::Splat(-0.003058229f));
        const Float4 high = MulAdd(Float4::Splat(0.132807206f), u, Float4::Splat(-0.051585988f));
        const Float4 low = MulAdd(Float4::Splat(0.999999395f), u, Float4::Splat(-0.333289514f));
        return x * MulAdd(low, u2, MulAdd(high, u2, top));
    }
    const Float4 a = Abs(x);
    if (AllTrue((a >= Float4::Splat(1.0f)) & (a < Float4::Splat(5.0f))))
    {
        const Float4 pos = a * 32.0f;
        const Int4 idx = ToInt4(pos);
        const Float4 t = pos - ToFloat4(idx);
        const detail::CubicPiece& p0 = detail::kTanhFastFine[idx.v[0] - 32];
        const detail::CubicPiece& p1 = detail::kTanhFastFine[idx.v[1] - 32];
        const detail::CubicPiece& p2 = detail::kTanhFastFine[idx.v[2] - 32];
        const detail::CubicPiece& p3 = detail::kTanhFastFine[idx.v[3] - 32];
        const Float4 c3 = Float4::Of(static_cast<float>(p0.c3), static_cast<float>(p1.c3),
                                     static_cast<float>(p2.c3), static_cast<float>(p3.c3));
        const Float4 c2 = Float4::Of(static_cast<float>(p0.c2), static_cast<float>(p1.c2),
                                     static_cast<float>(p2.c2), static_cast<float>(p3.c2));
        const Float4 c1 = Float4::Of(static_cast<float>(p0.c1), static_cast<float>(p1.c1),
                                     static_cast<float>(p2.c1), static_cast<float>(p3.c1));
        const Float4 c0 = Float4::Of(static_cast<float>(p0.c0), static_cast<float>(p1.c0),
                                     static_cast<float>(p2.c0), static_cast<float>(p3.c0));
        return Copysign(MulAdd(c0, t, MulAdd(c1, t, MulAdd(c2, t, c3))), x);
    }
    if (AllTrue(a >= Float4::Splat(19.0f)))
        return Copysign(Float4::Splat(1.0f), x);
    return Float4::Of(static_cast<float>(TanhFast(static_cast<double>(x.v[0]))),
                      static_cast<float>(TanhFast(static_cast<double>(x.v[1]))),
                      static_cast<float>(TanhFast(static_cast<double>(x.v[2]))),
                      static_cast<float>(TanhFast(static_cast<double>(x.v[3]))));
}

inline Double2 Tanh(Double2 x) noexcept
{
    if (!AnyMagBitsExceed(x, 0x3fe3ffffffffffffull)) // both lanes |x| < 0.625
    {
        const Double2 z = x * x;
        const Double2 p = MulAdd(Double2::Splat(-1.61468768441708447952e3), z,
                                 MulAdd(Double2::Splat(-9.92877231001918586564e1), z,
                                        Double2::Splat(-9.64399179425052238628e-1)));
        Double2 q = z + 1.12811678491632931402e2;
        q = MulAdd(Double2::Splat(2.23548839060100448583e3), q, z);
        q = MulAdd(Double2::Splat(4.84406305325125486048e3), q, z);
        return MulAdd(x, x * z, p / q);
    }
    return detail::TanhLarge(x);
}

inline Double2 TanhEstrin(Double2 x) noexcept
{
    if (!AnyMagBitsExceed(x, 0x3fe3ffffffffffffull)) // both lanes |x| < 0.625
    {
        const Double2 s = x * x;
        const Double2 s2 = s * s;
        const Double2 s4 = s2 * s2;
        const Double2 p01 = MulAdd(Double2::Splat(detail::kTanhEstrin0), s, Double2::Splat(detail::kTanhEstrin1));
        const Double2 p23 = MulAdd(Double2::Splat(detail::kTanhEstrin2), s, Double2::Splat(detail::kTanhEstrin3));
        const Double2 p45 = MulAdd(Double2::Splat(detail::kTanhEstrin4), s, Double2::Splat(detail::kTanhEstrin5));
        const Double2 p67 = MulAdd(Double2::Splat(detail::kTanhEstrin6), s, Double2::Splat(detail::kTanhEstrin7));
        const Double2 p89 = MulAdd(Double2::Splat(detail::kTanhEstrin8), s, Double2::Splat(detail::kTanhEstrin9));
        const Double2 p03 = MulAdd(p01, s2, p23);
        const Double2 p47 = MulAdd(p45, s2, p67);
        const Double2 p8a = MulAdd(p89, s2, Double2::Splat(detail::kTanhEstrin10));
        const Double2 r = MulAdd(MulAdd(p03, s4, p47), s4 * s4, p8a);
        return x * MulAdd(Double2::Splat(1.0), s, r);
    }
    return detail::TanhEstrinFallback(x);
}

inline Double2 Log2Fast(Double2 x) noexcept
{
    if (x.v[0] >= 2.2250738585072014e-308 && x.v[0] < detail::kInfinity
        && x.v[1] >= 2.2250738585072014e-308 && x.v[1] < detail::kInfinity)
    {
        const std::uint64_t b0 = BitsOf(x.v[0]);
        const std::uint64_t b1 = BitsOf(x.v[1]);
        const Double2 e = Double2::Of(static_cast<double>(static_cast<int>((b0 >> 52) & 0x7ffull) - 1023),
                                      static_cast<double>(static_cast<int>((b1 >> 52) & 0x7ffull) - 1023));
        const Double2 m = Double2::Of(DoubleFromBits((b0 & 0x000fffffffffffffull) | 0x3ff0000000000000ull),
                                      DoubleFromBits((b1 & 0x000fffffffffffffull) | 0x3ff0000000000000ull));
        const Double2 t = m - Double2::Splat(1.0);
        const Double2 q = MulAdd(Double2::Splat(detail::kLog2FastQ0), t,
            MulAdd(Double2::Splat(detail::kLog2FastQ1), t,
                MulAdd(Double2::Splat(detail::kLog2FastQ2), t,
                    MulAdd(Double2::Splat(detail::kLog2FastQ3), t,
                        MulAdd(Double2::Splat(detail::kLog2FastQ4), t, Double2::Splat(detail::kLog2FastQ5))))));
        const Double2 poly = MulAdd(t, t * (t - Double2::Splat(1.0)), q);
        return e + poly;
    }
    return Double2::Of(Log2Fast(x.v[0]), Log2Fast(x.v[1]));
}

namespace detail {

inline Double2 Log2FastPos(Double2 x) noexcept
{
    std::uint64_t bits[2] {};
    MemCopy(bits, &x, sizeof bits);
    int e0 = static_cast<int>(bits[0] >> 52) - 1023;
    int e1 = static_cast<int>(bits[1] >> 52) - 1023;
    std::uint64_t m0 = bits[0] & 0x000fffffffffffffull;
    std::uint64_t m1 = bits[1] & 0x000fffffffffffffull;
    if (m0 >= 0x0006a09e667f3bcdull) { ++e0; m0 |= 0x3fe0000000000000ull; } else { m0 |= 0x3ff0000000000000ull; }
    if (m1 >= 0x0006a09e667f3bcdull) { ++e1; m1 |= 0x3fe0000000000000ull; } else { m1 |= 0x3ff0000000000000ull; }
    const Double2 m = Double2::Of(DoubleFromBits(m0), DoubleFromBits(m1));
    const Double2 one = Double2::Splat(1.0);
    const Double2 u = (m - one) / (m + one);
    const Double2 u2 = u * u;
    const Double2 poly = MulAdd(Double2::Splat(0.57671518608320949), u2, Double2::Splat(0.43171769614164396));
    const Double2 poly2 = MulAdd(Double2::Splat(0.96179883880138539), u2, poly);
    const Double2 poly3 = MulAdd(Double2::Splat(2.8853900798033369), u2, poly2);
    return MulAdd(Double2::Of(static_cast<double>(e0), static_cast<double>(e1)), u, poly3);
}

} // namespace detail

inline Double2 Exp2Fast(Double2 y) noexcept
{
    if (y.v[0] > -1022.0 && y.v[0] <= 1023.0 && y.v[1] > -1022.0 && y.v[1] <= 1023.0)
    {
        const Double2 magic = Double2::Splat(6755399441055744.0);
        const Double2 rounded = (y + magic) - magic;
        const Double2 f = y - rounded;
        const std::int64_t k0 = static_cast<std::int64_t>(rounded.v[0]);
        const std::int64_t k1 = static_cast<std::int64_t>(rounded.v[1]);
        const Double2 scale = Double2::Of(DoubleFromBits(static_cast<std::uint64_t>(k0 + 1023) << 52),
                                          DoubleFromBits(static_cast<std::uint64_t>(k1 + 1023) << 52));
        const Double2 p = MulAdd(Double2::Splat(1.0000000000000002), f,
                          MulAdd(Double2::Splat(0.69314720670283336), f,
                          MulAdd(Double2::Splat(0.2402265092228959), f,
                          MulAdd(Double2::Splat(0.055503272266699183), f,
                          MulAdd(Double2::Splat(0.0096180566784577273), f,
                          MulAdd(Double2::Splat(0.0013400428177711935), f, Double2::Splat(0.00015461444721026165)))))));
        return p * scale;
    }
    return Double2::Of(Exp2Fast(y.v[0]), Exp2Fast(y.v[1]));
}

inline Double2 Pow(Double2 x, Double2 y) noexcept
{
    if (x.v[0] > 0.0 && x.v[0] < detail::kInfinity && IsFinite(y.v[0]) && y.v[0] != 0.0
        && x.v[1] > 0.0 && x.v[1] < detail::kInfinity && IsFinite(y.v[1]) && y.v[1] != 0.0)
    {
        return Exp2(y * Log2(x));
    }
    return Double2::Of(Pow(x.v[0], y.v[0]), Pow(x.v[1], y.v[1]));
}

inline Double2 Pow(Double2 x, double y) noexcept
{
    return Pow(x, Double2::Splat(y));
}

// Table-free 2-lane positive power x^exp (ported from Keyra's fastPowPos2,
// max relative error < 5e-9 for x > 1e-30, |exp| < 4).
inline Double2 PowFast(Double2 x, Double2 exp) noexcept
{
    const bool ok0 = x.v[0] > 1.0e-30 && x.v[0] < detail::kInfinity;
    const bool ok1 = x.v[1] > 1.0e-30 && x.v[1] < detail::kInfinity;
    if (ok0 && ok1)
        return Exp2Fast(exp * detail::Log2FastPos(x));
    if (!ok0 && !ok1)
        return Double2::Of(PowFast(x.v[0], exp.v[0]), PowFast(x.v[1], exp.v[1]));
    const Double2 r = Exp2Fast(exp * detail::Log2FastPos(Double2::Of(ok0 ? x.v[0] : 1.0, ok1 ? x.v[1] : 1.0)));
    return Double2::Of(ok0 ? r.v[0] : PowFast(x.v[0], exp.v[0]),
                       ok1 ? r.v[1] : PowFast(x.v[1], exp.v[1]));
}

inline Double2 PowFast(Double2 x, double exp) noexcept
{
    return PowFast(x, Double2::Splat(exp));
}

inline Double2 Log10(Double2 x) noexcept
{
    if (x.v[0] >= 2.2250738585072014e-308 && x.v[0] < detail::kInfinity
        && x.v[1] >= 2.2250738585072014e-308 && x.v[1] < detail::kInfinity)
    {
        const Double2 y = Log2(x);
        const Double2 yHi = Double2::Of(DoubleFromBits(BitsOf(y.v[0]) & 0xfffffffff8000000ull),
                                        DoubleFromBits(BitsOf(y.v[1]) & 0xfffffffff8000000ull));
        return MulAdd(MulAdd(y * detail::kLog10_2Lo, y - yHi, Double2::Splat(detail::kLog10_2Hi)),
                      yHi, Double2::Splat(detail::kLog10_2Hi));
    }
    return Double2::Of(Log10(x.v[0]), Log10(x.v[1]));
}

inline Double2 DecibelsToGain(Double2 decibels) noexcept
{
    return Exp2(decibels * 0.16609640474436811739);
}

inline Double2 GainToDecibels(Double2 gain) noexcept
{
    return Log2(gain) * 6.0205999132796239042;
}

inline Double2 GainToDecibelsFast(Double2 gain) noexcept
{
    return Log2Fast(gain) * 6.0205999132796239042;
}

inline Double2 DecibelsToPower(Double2 decibels) noexcept
{
    return Exp2(decibels * 0.33219280948873623479);
}

inline Double2 PowerToDecibels(Double2 power) noexcept
{
    return Log2(power) * 3.0102999566398119521;
}

inline Double2 PowerToDecibelsFast(Double2 power) noexcept
{
    return Log2Fast(power) * 3.0102999566398119521;
}

// --- Additional Double2 transcendentals ---

namespace detail {

inline Double2 SelectNegSign(Double2 sgn, Double2 ifNeg, Double2 ifPos) noexcept
{
#if defined(PROTOCODUSDSP_VECTOR_LANES)
    typedef std::int64_t I2 __attribute__((vector_size(16)));
    typedef std::uint64_t U2 __attribute__((vector_size(16)));
    const I2 mask = ((I2)sgn.v) < I2{0, 0};
    return {(Double2::Lanes)(((U2)mask & (U2)ifNeg.v) | (~(U2)mask & (U2)ifPos.v))};
#else
    return Double2::Of(Copysign(1.0, sgn.v[0]) < 0.0 ? ifNeg.v[0] : ifPos.v[0],
                       Copysign(1.0, sgn.v[1]) < 0.0 ? ifNeg.v[1] : ifPos.v[1]);
#endif
}

inline Double2 TwiceAtanh(Double2 s) noexcept
{
    const Double2 z = s * s;
    Double2 poly = MulAdd(Double2::Splat(1.0 / 19.0), z, Double2::Splat(1.0 / 21.0));
    poly = MulAdd(Double2::Splat(1.0 / 17.0), z, poly);
    poly = MulAdd(Double2::Splat(1.0 / 15.0), z, poly);
    poly = MulAdd(Double2::Splat(1.0 / 13.0), z, poly);
    poly = MulAdd(Double2::Splat(1.0 / 11.0), z, poly);
    poly = MulAdd(Double2::Splat(1.0 / 9.0), z, poly);
    poly = MulAdd(Double2::Splat(1.0 / 7.0), z, poly);
    poly = MulAdd(Double2::Splat(1.0 / 5.0), z, poly);
    poly = MulAdd(Double2::Splat(1.0 / 3.0), z, poly);
    return (2.0 * s) * MulAdd(Double2::Splat(1.0), z, poly);
}

inline Double2 SinKernel(Double2 x, Double2 y) noexcept
{
    const Double2 z = x * x;
    const Double2 v = z * x;
    Double2 r = MulAdd(Double2::Splat(-2.50507602534068634195e-08), z, Double2::Splat(1.58969099521155010221e-10));
    r = MulAdd(Double2::Splat(2.75573137070700676789e-06), z, r);
    r = MulAdd(Double2::Splat(-1.98412698298579493134e-04), z, r);
    r = MulAdd(Double2::Splat(8.33333333332248946124e-03), z, r);
    const Double2 inner = MulSub(0.5 * y, v, r);
    return x - (MulSub(z * inner - y, v, Double2::Splat(-1.66666666666666324348e-01)));
}

inline Double2 CosKernel(Double2 x, Double2 y) noexcept
{
    const Double2 z = x * x;
    Double2 r = MulAdd(Double2::Splat(2.08757232129817482790e-09), z, Double2::Splat(-1.13596475577881948265e-11));
    r = MulAdd(Double2::Splat(-2.75573143513906633035e-07), z, r);
    r = MulAdd(Double2::Splat(2.48015872894767294178e-05), z, r);
    r = MulAdd(Double2::Splat(-1.38888888888741095749e-03), z, r);
    r = z * MulAdd(Double2::Splat(4.16666666666666019037e-02), z, r);
    const Double2 hz = 0.5 * z;
    const Double2 w = Double2::Splat(1.0) - hz;
    return w + (((Double2::Splat(1.0) - w) - hz) + MulSub(z * r, x, y));
}

inline void SinCosQuadrantFromSum(Double2 sum, std::uint64_t shifterBits, Double2 r, Double2 rLo, Double2& s, Double2& c) noexcept
{
    const Double2 sine = SinKernel(r, rLo);
    const Double2 cosine = CosKernel(r, rLo);
#if defined(PROTOCODUSDSP_VECTOR_LANES)
    typedef std::uint64_t U2 __attribute__((vector_size(16)));
    typedef std::int64_t I2 __attribute__((vector_size(16)));
    const U2 n = (U2)sum.v - U2{shifterBits, shifterBits};
    const I2 swap = ((I2)(n & U2{1ull, 1ull})) != I2{0, 0};
    const U2 a = ((U2)swap & (U2)cosine.v) | (~(U2)swap & (U2)sine.v);
    const U2 b = ((U2)swap & (U2)sine.v) | (~(U2)swap & (U2)cosine.v);
    const U2 sFlip = (n & U2{2ull, 2ull}) << 62;
    const U2 cFlip = ((n + U2{1ull, 1ull}) & U2{2ull, 2ull}) << 62;
    s = {(Double2::Lanes)(a ^ sFlip)};
    c = {(Double2::Lanes)(b ^ cFlip)};
#else
    const std::int64_t n0 = static_cast<std::int64_t>(BitsOf(sum.v[0]) - shifterBits);
    const std::int64_t n1 = static_cast<std::int64_t>(BitsOf(sum.v[1]) - shifterBits);
    const Double2 a = Double2::Of((n0 & 1) ? cosine.v[0] : sine.v[0], (n1 & 1) ? cosine.v[1] : sine.v[1]);
    const Double2 b = Double2::Of((n0 & 1) ? sine.v[0] : cosine.v[0], (n1 & 1) ? sine.v[1] : cosine.v[1]);
    s = Double2::Of((n0 & 2) ? -a.v[0] : a.v[0], (n1 & 2) ? -a.v[1] : a.v[1]);
    c = Double2::Of(((n0 + 1) & 2) ? -b.v[0] : b.v[0], ((n1 + 1) & 2) ? -b.v[1] : b.v[1]);
#endif
}

inline Double2 ReduceHalfPi(Double2 x, std::int64_t& n0, std::int64_t& n1, Double2& rLo) noexcept
{
    constexpr double kShifter = 6755399441055744.0;
    const Double2 shifter = Double2::Splat(kShifter);
    const Double2 sum = x * Double2::Splat(0.63661977236758134308) + shifter;
    const Double2 nf = sum - shifter;
    std::uint64_t sumBits[2] {};
    MemCopy(sumBits, &sum, sizeof sumBits);
    const std::uint64_t shifterBits = BitsOf(kShifter);
    n0 = static_cast<std::int64_t>(sumBits[0] - shifterBits);
    n1 = static_cast<std::int64_t>(sumBits[1] - shifterBits);
    const Double2 t = x - nf * Double2::Splat(1.57079632673412561417e+00);
    const Double2 w0 = nf * Double2::Splat(6.07710050630396597660e-11);
    const Double2 r = t - w0;
    const Double2 w = nf * Double2::Splat(2.02226624879595063154e-21) - ((t - r) - w0);
    const Double2 y = r - w;
    rLo = (r - y) - w;
    return y;
}

inline Double2 TanKernel(Double2 r) noexcept
{
    const Double2 z = r * r;
    const Double2 p = MulAdd(Double2::Splat(-1.79565251976484877988e7), z,
                             MulAdd(Double2::Splat(1.15351664838587416140e6), z,
                                    Double2::Splat(-1.30936939181383777646e4)));
    Double2 q = z + 1.36812963470692954678e4;
    q = MulAdd(Double2::Splat(-1.32089234440210967447e6), q, z);
    q = MulAdd(Double2::Splat(2.50083801823357915839e7), q, z);
    q = MulAdd(Double2::Splat(-5.38695755929454629881e7), q, z);
    return MulAdd(r, r * z, p / q);
}

inline Float4 LogNaturalPartsF4(Float4 x, Float4& logM) noexcept
{
    const UInt4 bits = BitsOf(x);
    Int4 e = AsInt4(bits >> 23) - 127;
    Float4 m = Float4FromBits((bits & 0x007fffffu) | 0x3f800000u);
    const Int4 big = m >= Float4::Splat(1.41421356f);
    m = Select(big, m * 0.5f, m);
    e = e - big;
    const Float4 u = (m - 1.0f) / (m + 1.0f);
    const Float4 z = u * u;
    const Float4 poly = MulAdd(Float4::Splat(1.0f), z,
                        MulAdd(Float4::Splat(1.0f / 3.0f), z,
                        MulAdd(Float4::Splat(0.2f), z,
                        MulAdd(Float4::Splat(1.0f / 7.0f), z, Float4::Splat(1.0f / 9.0f)))));
    logM = (2.0f * u) * poly;
    return ToFloat4(e);
}

inline float PowScalarF(float x, float y) noexcept
{
    if (y == 0.0f || x == 1.0f)
        return 1.0f;
    if (x == 0.0f)
    {
        if (y != y)
            return y;
        return y > 0.0f ? 0.0f : kInfinityF;
    }
    return Exp2(y * Log2(x));
}

inline Float4 TanKernelF4(Float4 r) noexcept
{
    const Float4 z = r * r;
    const Float4 p = MulAdd(Float4::Splat(-1.79565251976484877988e7f), z,
                            MulAdd(Float4::Splat(1.15351664838587416140e6f), z,
                                   Float4::Splat(-1.30936939181383777646e4f)));
    Float4 q = z + 1.36812963470692954678e4f;
    q = MulAdd(Float4::Splat(-1.32089234440210967447e6f), q, z);
    q = MulAdd(Float4::Splat(2.50083801823357915839e7f), q, z);
    q = MulAdd(Float4::Splat(-5.38695755929454629881e7f), q, z);
    return MulAdd(r, r * z, p / q);
}

inline Float4 AtanUnitF4(Float4 a) noexcept
{
    const Int4 gtMid = a > Float4::Splat(0.41421356f);
    const Float4 base = Select(gtMid, Float4::Splat(0.25f * kPiF), Float4::Splat(0.0f));
    const Float4 t = Select(gtMid, (a - 1.0f) / (a + 1.0f), a);
    const Float4 u = t * t;
    const Float4 poly = MulAdd(Float4::Splat(0.9999999993712282f), u,
                        MulAdd(Float4::Splat(-0.33333306893048514f), u,
                        MulAdd(Float4::Splat(0.19998183041083206f), u,
                        MulAdd(Float4::Splat(-0.14239532669648974f), u,
                        MulAdd(Float4::Splat(0.10569828806414448f), u, Float4::Splat(-0.06026305227658459f))))));
    return MulAdd(base, t, poly);
}

} // namespace detail

inline Double2 Expm1(Double2 x) noexcept
{
    const Double2 a = Abs(x);
    if (a.v[0] > 0.0 && a.v[0] < 0.01 && a.v[1] > 0.0 && a.v[1] < 0.01)
    {
        const Double2 x2 = x * x;
        Double2 p = MulAdd(Double2::Splat(1.0 / 720.0), x, Double2::Splat(1.0 / 5040.0));
        p = MulAdd(Double2::Splat(1.0 / 120.0), x, p);
        p = MulAdd(Double2::Splat(1.0 / 24.0), x, p);
        p = MulAdd(Double2::Splat(1.0 / 6.0), x, p);
        p = MulAdd(Double2::Splat(0.5), x, p);
        return MulAdd(x, x2, p);
    }
    if (a.v[0] >= 0.01 && a.v[0] < 0.69 && a.v[1] >= 0.01 && a.v[1] < 0.69)
    {
        constexpr double kShifter = 6755399441055744.0;
        const Double2 shifter = Double2::Splat(kShifter);
        const Double2 sum = MulAdd(shifter, x, Double2::Splat(128.0 * kLog2e));
        const Double2 kf = sum - shifter;
        std::uint64_t sumBits[2] {};
        MemCopy(sumBits, &sum, sizeof sumBits);
        const std::uint64_t shifterBits = BitsOf(kShifter);
        const std::int64_t k0 = static_cast<std::int64_t>(sumBits[0] - shifterBits);
        const std::int64_t k1 = static_cast<std::int64_t>(sumBits[1] - shifterBits);
        const Double2 r = MulSub(MulSub(x, kf, Double2::Splat(detail::kLn2Hi / 128.0)),
                                 kf, Double2::Splat(detail::kLn2Lo / 128.0));
        const Double2 r2 = r * r;
        const Double2 p = MulAdd(r, r2, MulAdd(Double2::Splat(0.5), r, Double2::Splat(1.0 / 6.0))
                                        + r2 * MulAdd(Double2::Splat(1.0 / 24.0), r, Double2::Splat(1.0 / 120.0)));
        const detail::Exp2Entry& t0 = detail::kExp2Table[k0 & 127];
        const detail::Exp2Entry& t1 = detail::kExp2Table[k1 & 127];
        const Double2 hi = Double2::Of(t0.hi, t1.hi);
        const Double2 lo = Double2::Of(t0.lo, t1.lo);
        const Double2 s = Double2::Of(PowerOfTwo(static_cast<int>(k0 >> 7)), PowerOfTwo(static_cast<int>(k1 >> 7)));
        return (hi * s - Double2::Splat(1.0)) + MulAdd(lo, hi, p) * s;
    }
    if (a.v[0] >= 0.69 && x.v[0] > -40.0 && x.v[0] < 709.78
        && a.v[1] >= 0.69 && x.v[1] > -40.0 && x.v[1] < 709.78)
    {
        return Exp(x) - Double2::Splat(1.0);
    }
    if (x.v[0] <= -40.0 && x.v[1] <= -40.0)
        return Double2::Splat(-1.0);
    return Double2::Of(Expm1(x.v[0]), Expm1(x.v[1]));
}

inline Double2 Log1p(Double2 u) noexcept
{
    if (!AnyMagBitsExceed(u, 0x3fcfffffffffffffull)) // both lanes finite and |u| < 0.25
        return detail::TwiceAtanh(u / (Double2::Splat(2.0) + u));
    return detail::Log1pLarge(u);
}

inline Double2 Sinh(Double2 x) noexcept
{
    const Double2 a = Abs(x);
    if (a.v[0] < 1.0e-4 && a.v[1] < 1.0e-4)
    {
        const Double2 z = x * x;
        const Double2 poly = MulAdd(Double2::Splat(1.0 / 6.0), z,
                             MulAdd(Double2::Splat(1.0 / 120.0), z, Double2::Splat(1.0 / 5040.0)));
        return MulAdd(x, x * z, poly);
    }
    if (a.v[0] >= 1.0e-4 && a.v[0] < 20.0 && a.v[1] >= 1.0e-4 && a.v[1] < 20.0)
    {
        const Double2 t = Expm1(a);
        return Copysign(0.5 * (t + t / (Double2::Splat(1.0) + t)), x);
    }
    if (a.v[0] >= 20.0 && a.v[0] <= 709.0 && a.v[1] >= 20.0 && a.v[1] <= 709.0)
        return Copysign(0.5 * Exp(a), x);
    return Double2::Of(Sinh(x.v[0]), Sinh(x.v[1]));
}

inline Double2 Cosh(Double2 x) noexcept
{
    const Double2 a = Abs(x);
    if (a.v[0] < 22.0 && a.v[1] < 22.0)
    {
        const Double2 e = Exp(a);
        return 0.5 * (e + Double2::Splat(1.0) / e);
    }
    if (a.v[0] >= 22.0 && a.v[0] <= 709.0 && a.v[1] >= 22.0 && a.v[1] <= 709.0)
        return 0.5 * Exp(a);
    return Double2::Of(Cosh(x.v[0]), Cosh(x.v[1]));
}

inline void SinCos(Double2 x, Double2& s, Double2& c) noexcept
{
    constexpr double kShifter = 6755399441055744.0;
    const Double2 shifter = Double2::Splat(kShifter);
    const Double2 sum = MulAdd(shifter, x, Double2::Splat(0.63661977236758134308));
    const Double2 nf = sum - shifter;
    const Double2 t = MulSub(x, nf, Double2::Splat(1.57079632673412561417e+00));
    const Double2 w0 = nf * Double2::Splat(6.07710050630396597660e-11);
    const Double2 r = t - w0;
    const Double2 w = MulAdd(-((t - r) - w0), nf, Double2::Splat(2.02226624879595063154e-21));
    const Double2 y = r - w;
    const Double2 rLo = (r - y) - w;
    detail::SinCosQuadrantFromSum(sum, BitsOf(kShifter), y, rLo, s, c);
}

inline Double2 Sin(Double2 x) noexcept
{
    Double2 s = Double2::Splat(0.0), c = Double2::Splat(0.0);
    SinCos(x, s, c);
    return s;
}

inline Double2 Cos(Double2 x) noexcept
{
    Double2 s = Double2::Splat(0.0), c = Double2::Splat(0.0);
    SinCos(x, s, c);
    return c;
}

inline void SinCosTurns(Double2 p, Double2& s, Double2& c) noexcept
{
    constexpr double kShifter = 6755399441055744.0;
    const Double2 shifter = Double2::Splat(kShifter);
    const Double2 p4 = 4.0 * p;
    const Double2 sum = p4 + shifter;
    const Double2 nf = sum - shifter;
    const Double2 f = p4 - nf;
#if defined(PROTOCODUSDSP_VECTOR_LANES)
    typedef std::uint64_t U2 __attribute__((vector_size(16)));
    const Double2 fHi = {(Double2::Lanes)((U2)f.v & U2{0xfffffffff8000000ull, 0xfffffffff8000000ull})};
#else
    const Double2 fHi = Double2::Of(DoubleFromBits(BitsOf(f.v[0]) & 0xfffffffff8000000ull),
                                    DoubleFromBits(BitsOf(f.v[1]) & 0xfffffffff8000000ull));
#endif
    constexpr double halfPiHi = 0x1.921fb54p+0;
    constexpr double halfPiLo = 0x1.10b4611a62633p-30;
    const Double2 r = f * kHalfPi;
    const Double2 rLo = MulSub(-r, fHi, Double2::Splat(-halfPiHi))
                      + MulAdd((f - fHi) * halfPiHi, f, Double2::Splat(halfPiLo));
    detail::SinCosQuadrantFromSum(sum, BitsOf(kShifter), r, rLo, s, c);
}

inline Double2 SinTurns(Double2 p) noexcept
{
    Double2 s = Double2::Splat(0.0), c = Double2::Splat(0.0);
    SinCosTurns(p, s, c);
    return s;
}

inline Double2 CosTurns(Double2 p) noexcept
{
    Double2 s = Double2::Splat(0.0), c = Double2::Splat(0.0);
    SinCosTurns(p, s, c);
    return c;
}

inline Double2 Tan(Double2 x) noexcept
{
    if (!AnyMagBitsExceed(x, 0x3fe921fb54442d18ull)) // both lanes finite and |x| <= pi/4
        return detail::TanKernel(x);
    if (!AnyMagBitsExceed(x, 0x430c6bf526340000ull)) // both lanes finite and |x| <= 1e15
    {
        std::int64_t n0 = 0, n1 = 0;
        Double2 rLo = Double2::Splat(0.0);
        const Double2 r = detail::ReduceHalfPi(x, n0, n1, rLo);
        const Double2 tr = detail::TanKernel(r);
        const Double2 t = Copysign(MulAdd(tr, rLo, MulAdd(Double2::Splat(1.0), tr, tr)), tr);
        if ((n0 & 1) && (n1 & 1))
            return Double2::Splat(-1.0) / t;
        if (!(n0 & 1) && !(n1 & 1))
            return t;
        return Double2::Of((n0 & 1) ? -1.0 / t.v[0] : t.v[0],
                           (n1 & 1) ? -1.0 / t.v[1] : t.v[1]);
    }
    return Double2::Of(Tan(x.v[0]), Tan(x.v[1]));
}

inline Double2 Atan2(Double2 y, Double2 x) noexcept
{
    if (IsFinite(x.v[0]) && IsFinite(y.v[0]) && IsFinite(x.v[1]) && IsFinite(y.v[1]))
    {
        const Double2 ax = Abs(x);
        const Double2 ay = Abs(y);
        const int gap0 = static_cast<int>(BitsOf(ay.v[0]) >> 52) - static_cast<int>(BitsOf(ax.v[0]) >> 52);
        const int gap1 = static_cast<int>(BitsOf(ay.v[1]) >> 52) - static_cast<int>(BitsOf(ax.v[1]) >> 52);
        const bool nz0 = (ax.v[0] > 0.0 || ay.v[0] > 0.0);
        const bool nz1 = (ax.v[1] > 0.0 || ay.v[1] > 0.0);
        if (nz0 && nz1 && gap0 >= -60 && gap0 <= 60 && gap1 >= -60 && gap1 <= 60)
        {
            const Double2 num = Min(ax, ay);
            const Double2 den = Max(ax, ay);
            const Double2 a = Atan(num / den);
            const Double2 angleSwap = Double2::Splat(kHalfPi) - Copysign(a, x);
            const Double2 angleNoSwap = detail::SelectNegSign(x, Double2::Splat(kPi) - a, a);
            return Copysign(SelectGreater(ay, ax, angleSwap, angleNoSwap), y);
        }
    }
    return Double2::Of(Atan2(y.v[0], x.v[0]), Atan2(y.v[1], x.v[1]));
}

// --- Float4 SIMD transcendentals ---

inline Float4 Exp2(Float4 x) noexcept
{
    const Int4 inRange = (x >= Float4::Splat(-150.0f)) & (x < Float4::Splat(128.0f));
    if (AllTrue(inRange))
    {
        const Float4 magic = Float4::Splat(12582912.0f); // 1.5 * 2^23
        const Float4 kf = (x + magic) - magic;
        const Int4 k = ToInt4(kf);
        const Float4 r = x - kf;
        const Float4 p = MulAdd(Float4::Splat(1.0f), r,
                         MulAdd(Float4::Splat(0.6931472067028326f), r,
                         MulAdd(Float4::Splat(0.24022650922288757f), r,
                         MulAdd(Float4::Splat(0.05550327226670302f), r,
                         MulAdd(Float4::Splat(0.009618056678524637f), r,
                         MulAdd(Float4::Splat(0.0013400428177615838f), r, Float4::Splat(0.0001546144469856913f)))))));
        const Int4 k1 = k >> 1;
        const Int4 k2 = k - k1;
        const Float4 s1 = Float4FromBits(AsUInt4(k1 + 127) << 23);
        const Float4 s2 = Float4FromBits(AsUInt4(k2 + 127) << 23);
        return (p * s1) * s2;
    }
    return Float4::Of(Exp2(x.v[0]), Exp2(x.v[1]), Exp2(x.v[2]), Exp2(x.v[3]));
}

inline Float4 Exp(Float4 x) noexcept
{
    const Int4 inRange = (x > Float4::Splat(-104.0f)) & (x < Float4::Splat(88.722839f));
    if (AllTrue(inRange))
    {
        const Float4 magic = Float4::Splat(12582912.0f);
        const Float4 kf = MulAdd(magic, x, Float4::Splat(1.4426950408889634f)) - magic;
        const Int4 k = ToInt4(kf);
        const Float4 r = MulSub(MulSub(x, kf, Float4::Splat(0.693145751953125f)),
                                kf, Float4::Splat(1.4286068203094173e-06f));
        const Float4 p = MulAdd(Float4::Splat(1.0f), r,
                         MulAdd(Float4::Splat(1.000000037716214f), r,
                         MulAdd(Float4::Splat(0.5000000047117757f), r,
                         MulAdd(Float4::Splat(0.16666415514653277f), r,
                         MulAdd(Float4::Splat(0.04166635289677516f), r,
                         MulAdd(Float4::Splat(0.008375126398153335f), r, Float4::Splat(0.0013941108433972674f)))))));
        const Int4 k1 = k >> 1;
        const Int4 k2 = k - k1;
        const Float4 s1 = Float4FromBits(AsUInt4(k1 + 127) << 23);
        const Float4 s2 = Float4FromBits(AsUInt4(k2 + 127) << 23);
        return (p * s1) * s2;
    }
    return Float4::Of(Exp(x.v[0]), Exp(x.v[1]), Exp(x.v[2]), Exp(x.v[3]));
}

inline Float4 Log(Float4 x) noexcept
{
    const Int4 normalPos = (x >= Float4::Splat(1.17549435e-38f)) & (x < Float4::Splat(detail::kInfinityF));
    if (AllTrue(normalPos))
    {
        Float4 logM = Float4::Splat(0.0f);
        const Float4 ef = detail::LogNaturalPartsF4(x, logM);
        return MulAdd(MulAdd(logM, ef, Float4::Splat(1.4286068203094173e-06f)),
                      ef, Float4::Splat(0.693145751953125f));
    }
    return Float4::Of(Log(x.v[0]), Log(x.v[1]), Log(x.v[2]), Log(x.v[3]));
}

inline Float4 Log2(Float4 x) noexcept
{
    const Int4 normalPos = (x >= Float4::Splat(1.17549435e-38f)) & (x < Float4::Splat(detail::kInfinityF));
    if (AllTrue(normalPos))
    {
        Float4 logM = Float4::Splat(0.0f);
        const Float4 ef = detail::LogNaturalPartsF4(x, logM);
        return MulAdd(ef, logM, Float4::Splat(static_cast<float>(kLog2e)));
    }
    return Float4::Of(Log2(x.v[0]), Log2(x.v[1]), Log2(x.v[2]), Log2(x.v[3]));
}

inline Float4 Pow(Float4 x, Float4 y) noexcept
{
    const Int4 xOk = (x >= Float4::Splat(1.17549435e-38f)) & (x < Float4::Splat(detail::kInfinityF));
    const Int4 yFin = (BitsOf(y) & 0x7fffffffu) < UInt4::Splat(0x7f800000u);
    const Int4 yNz = y != Float4::Splat(0.0f);
    if (AllTrue(xOk & yFin & yNz))
    {
        Float4 logM = Float4::Splat(0.0f);
        const Float4 ef = detail::LogNaturalPartsF4(x, logM);
        return Exp2(y * MulAdd(ef, logM, Float4::Splat(static_cast<float>(kLog2e))));
    }
    return Float4::Of(detail::PowScalarF(x.v[0], y.v[0]), detail::PowScalarF(x.v[1], y.v[1]),
                      detail::PowScalarF(x.v[2], y.v[2]), detail::PowScalarF(x.v[3], y.v[3]));
}

inline Float4 Pow(Float4 x, float y) noexcept
{
    return Pow(x, Float4::Splat(y));
}

inline Float4 Tanh(Float4 x) noexcept
{
    if (!AnyMagBitsExceed(x, 0x3f1fffffu)) // all lanes |x| < 0.625f
    {
        const Float4 z = x * x;
        const Float4 p = MulAdd(Float4::Splat(-1.61468768441708447952e3f), z,
                                MulAdd(Float4::Splat(-9.92877231001918586564e1f), z,
                                       Float4::Splat(-9.64399179425052238628e-1f)));
        Float4 q = z + 1.12811678491632931402e2f;
        q = MulAdd(Float4::Splat(2.23548839060100448583e3f), q, z);
        q = MulAdd(Float4::Splat(4.84406305325125486048e3f), q, z);
        return Copysign(MulAdd(x, x * z, p / q), x);
    }
    const Int4 isNan = x != x;
    const Float4 a = Abs(x);
    const Float4 aClamp = Min(a, Float4::Splat(9.5f));
    const Float4 large = Float4::Splat(1.0f)
                       - Float4::Splat(2.0f) / (Exp2(aClamp * Float4::Splat(2.0f * static_cast<float>(kLog2e))) + 1.0f);
    const Int4 isSmall = a < Float4::Splat(0.625f);
    Float4 mag = Select(a >= Float4::Splat(9.5f), Float4::Splat(1.0f), large);
    if (AnyTrue(isSmall))
    {
        const Float4 xs = Min(a, Float4::Splat(0.625f));
        const Float4 z = xs * xs;
        const Float4 p = MulAdd(Float4::Splat(-1.61468768441708447952e3f), z,
                                MulAdd(Float4::Splat(-9.92877231001918586564e1f), z,
                                       Float4::Splat(-9.64399179425052238628e-1f)));
        Float4 q = z + 1.12811678491632931402e2f;
        q = MulAdd(Float4::Splat(2.23548839060100448583e3f), q, z);
        q = MulAdd(Float4::Splat(4.84406305325125486048e3f), q, z);
        const Float4 small = MulAdd(xs, xs * z, p / q);
        mag = Select(isSmall, small, mag);
    }
    return Select(isNan, x, Copysign(mag, x));
}

inline void SinCos(Float4 x, Float4& s, Float4& c) noexcept
{
    if (!AnyMagBitsExceed(x, 0x44800000u)) // all lanes finite and |x| <= 1024.0f
    {
        const Float4 magic = Float4::Splat(12582912.0f);
        const Float4 nf = MulAdd(magic, x, Float4::Splat(0.63661977236758134308f)) - magic;
        const Int4 n = ToInt4(nf);
        const Float4 r = MulSub(MulSub(MulSub(x, nf, Float4::Splat(1.57080078125f)),
                                       nf, Float4::Splat(-4.410743713378906e-06f)),
                                nf, Float4::Splat(-4.3711390001862426e-08f));
        const Float4 z = r * r;
        const Float4 sine = r * MulAdd(Float4::Splat(0.9999999969177036f), z,
                                MulAdd(Float4::Splat(-0.16666650673996775f), z,
                                MulAdd(Float4::Splat(0.00833203578559731f), z, Float4::Splat(-0.000195039042508408f))));
        const Float4 cosine = MulAdd(Float4::Splat(0.9999999999524894f), z,
                              MulAdd(Float4::Splat(-0.4999999961485761f), z,
                              MulAdd(Float4::Splat(0.041666616692532826f), z,
                              MulAdd(Float4::Splat(-0.0013886617999647076f), z, Float4::Splat(2.4379831251175367e-05f)))));
        const Int4 swap = (n & 1) != Int4::Splat(0);
        const Float4 a = Select(swap, cosine, sine);
        const Float4 b = Select(swap, sine, cosine);
        const UInt4 sFlip = AsUInt4(n & 2) << 30;
        const UInt4 cFlip = AsUInt4((n + 1) & 2) << 30;
        const Int4 isZero = x == Float4::Splat(0.0f);
        s = Select(isZero, x, Float4FromBits(BitsOf(a) ^ sFlip));
        c = Select(isZero, Float4::Splat(1.0f), Float4FromBits(BitsOf(b) ^ cFlip));
        return;
    }
    float sv[4] {}, cv[4] {};
    for (int i = 0; i < 4; ++i)
        SinCos(x.v[i], sv[i], cv[i]);
    s = Float4::Load(sv);
    c = Float4::Load(cv);
}

inline Float4 Sin(Float4 x) noexcept
{
    Float4 s = Float4::Splat(0.0f), c = Float4::Splat(0.0f);
    SinCos(x, s, c);
    return s;
}

inline Float4 Cos(Float4 x) noexcept
{
    Float4 s = Float4::Splat(0.0f), c = Float4::Splat(0.0f);
    SinCos(x, s, c);
    return c;
}

inline void SinCosTurns(Float4 p, Float4& s, Float4& c) noexcept
{
    if (!AnyMagBitsExceed(p, 0x49800000u)) // all lanes finite and |p| <= 1048576.0f
    {
        const Float4 p4 = 4.0f * p;
        const Float4 magic = Float4::Splat(12582912.0f);
        const Float4 nf = (p4 + magic) - magic;
        const Int4 n = ToInt4(nf);
        const Float4 f = p4 - nf;
        const Float4 r = f * detail::kHalfPiF;
        const Float4 z = r * r;
        const Float4 sine = r * MulAdd(Float4::Splat(0.9999999969177036f), z,
                                MulAdd(Float4::Splat(-0.16666650673996775f), z,
                                MulAdd(Float4::Splat(0.00833203578559731f), z, Float4::Splat(-0.000195039042508408f))));
        const Float4 cosine = MulAdd(Float4::Splat(0.9999999999524894f), z,
                              MulAdd(Float4::Splat(-0.4999999961485761f), z,
                              MulAdd(Float4::Splat(0.041666616692532826f), z,
                              MulAdd(Float4::Splat(-0.0013886617999647076f), z, Float4::Splat(2.4379831251175367e-05f)))));
        const Int4 swap = (n & 1) != Int4::Splat(0);
        const Float4 a = Select(swap, cosine, sine);
        const Float4 b = Select(swap, sine, cosine);
        const UInt4 sFlip = AsUInt4(n & 2) << 30;
        const UInt4 cFlip = AsUInt4((n + 1) & 2) << 30;
        s = Float4FromBits(BitsOf(a) ^ sFlip);
        c = Float4FromBits(BitsOf(b) ^ cFlip);
        return;
    }
    float sv[4] {}, cv[4] {};
    for (int i = 0; i < 4; ++i)
    {
        double ds = 0.0, dc = 0.0;
        SinCosTurns(static_cast<double>(p.v[i]), ds, dc);
        sv[i] = static_cast<float>(ds);
        cv[i] = static_cast<float>(dc);
    }
    s = Float4::Load(sv);
    c = Float4::Load(cv);
}

inline Float4 SinTurns(Float4 p) noexcept
{
    Float4 s = Float4::Splat(0.0f), c = Float4::Splat(0.0f);
    SinCosTurns(p, s, c);
    return s;
}

inline Float4 CosTurns(Float4 p) noexcept
{
    Float4 s = Float4::Splat(0.0f), c = Float4::Splat(0.0f);
    SinCosTurns(p, s, c);
    return c;
}

inline Float4 Tan(Float4 x) noexcept
{
    if (!AnyMagBitsExceed(x, 0x3f490fdau)) // all lanes |x| < pi/4
        return detail::TanKernelF4(x);
    if (!AnyMagBitsExceed(x, 0x44800000u)) // all lanes finite and |x| <= 1024.0f
    {
        const Float4 magic = Float4::Splat(12582912.0f);
        const Float4 nf = MulAdd(magic, x, Float4::Splat(0.63661977236758134308f)) - magic;
        const Int4 n = ToInt4(nf);
        const Float4 r = MulSub(MulSub(MulSub(x, nf, Float4::Splat(1.57080078125f)),
                                       nf, Float4::Splat(-4.410743713378906e-06f)),
                                nf, Float4::Splat(-4.3711390001862426e-08f));
        const Float4 t = detail::TanKernelF4(r);
        const Int4 isOdd = (n & 1) != Int4::Splat(0);
        const Float4 safeT = Select(isOdd, t, Float4::Splat(1.0f));
        return Select(isOdd, Float4::Splat(-1.0f) / safeT, t);
    }
    return Float4::Of(static_cast<float>(Tan(static_cast<double>(x.v[0]))),
                      static_cast<float>(Tan(static_cast<double>(x.v[1]))),
                      static_cast<float>(Tan(static_cast<double>(x.v[2]))),
                      static_cast<float>(Tan(static_cast<double>(x.v[3]))));
}

inline Float4 Atan(Float4 x) noexcept
{
    const Float4 a = Abs(x);
    const Int4 gtBig = a > Float4::Splat(2.41421356f);
    const Int4 gtMid = (a > Float4::Splat(0.41421356f)) & ~gtBig;
    const Float4 base = Select(gtBig, Float4::Splat(detail::kHalfPiF),
                               Select(gtMid, Float4::Splat(0.25f * detail::kPiF), Float4::Splat(0.0f)));
    const Float4 safeA = Select(gtBig, a, Float4::Splat(1.0f));
    const Float4 t = Select(gtBig, Float4::Splat(-1.0f) / safeA,
                            Select(gtMid, (a - 1.0f) / (a + 1.0f), a));
    const Float4 u = t * t;
    const Float4 poly = MulAdd(Float4::Splat(0.9999999993712282f), u,
                        MulAdd(Float4::Splat(-0.33333306893048514f), u,
                        MulAdd(Float4::Splat(0.19998183041083206f), u,
                        MulAdd(Float4::Splat(-0.14239532669648974f), u,
                        MulAdd(Float4::Splat(0.10569828806414448f), u, Float4::Splat(-0.06026305227658459f))))));
    return Copysign(MulAdd(base, t, poly), x);
}

inline Float4 Atan2(Float4 y, Float4 x) noexcept
{
    const Float4 ax = Abs(x);
    const Float4 ay = Abs(y);
    const UInt4 bx = BitsOf(ax);
    const UInt4 by = BitsOf(ay);
    const Int4 finX = bx < UInt4::Splat(0x7f800000u);
    const Int4 finY = by < UInt4::Splat(0x7f800000u);
    // Use floating-point compares so subnormals flushed to zero under FTZ/DAZ
    // take the scalar edge path instead of dividing 0/0 -> NaN.
    const Int4 nz = (ax > Float4::Splat(0.0f)) | (ay > Float4::Splat(0.0f));
    const Int4 gap = AsInt4(by >> 23) - AsInt4(bx >> 23);
    const Int4 fast = finX & finY & nz & (gap >= Int4::Splat(-30)) & (gap <= Int4::Splat(30));
    if (AllTrue(fast))
    {
        const Int4 swap = ay > ax;
        const Float4 num = Select(swap, ax, ay);
        const Float4 den = Select(swap, ay, ax);
        const Float4 a = detail::AtanUnitF4(num / den);
        const Float4 angleSwap = Float4::Splat(detail::kHalfPiF) - Copysign(a, x);
        const Int4 negX = AsInt4(BitsOf(x)) < Int4::Splat(0);
        const Float4 angleNoSwap = Select(negX, Float4::Splat(detail::kPiF) - a, a);
        return Copysign(Select(swap, angleSwap, angleNoSwap), y);
    }
    return Float4::Of(Atan2(y.v[0], x.v[0]), Atan2(y.v[1], x.v[1]),
                      Atan2(y.v[2], x.v[2]), Atan2(y.v[3], x.v[3]));
}

inline Float4 DecibelsToGain(Float4 decibels) noexcept
{
    return Exp2(decibels * 0.16609640474436811739f);
}

inline Float4 GainToDecibels(Float4 gain) noexcept
{
    return Log2(gain) * 6.0205999132796239042f;
}

inline Float4 DecibelsToPower(Float4 decibels) noexcept
{
    return Exp2(decibels * 0.33219280948873623479f);
}

inline Float4 PowerToDecibels(Float4 power) noexcept
{
    return Log2(power) * 3.0102999566398119521f;
}

} // namespace protocodus::dsp::math
