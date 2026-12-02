#pragma once

// Two doubles or four floats to an instruction, for loops the Rack's
// toolchain would otherwise run one value at a time: it vectorizes nothing
// by itself, but GNU vector types survive it as SSE2 and NEON. Each lane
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

#include <cstdint>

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

inline Double2 MulAdd(Double2 addend, Double2 a, Double2 b) noexcept { return {addend.v + a.v * b.v}; }
inline Double2 MulSub(Double2 minuend, Double2 a, Double2 b) noexcept { return {minuend.v - a.v * b.v}; }
inline Float4 MulAdd(Float4 addend, Float4 a, Float4 b) noexcept { return {addend.v + a.v * b.v}; }
inline Float4 MulSub(Float4 minuend, Float4 a, Float4 b) noexcept { return {minuend.v - a.v * b.v}; }

// Each lane as Builtins.h's Min and Max: a < b ? a : b and a > b ? a : b.
inline Double2 Min(Double2 a, Double2 b) noexcept { return {a.v < b.v ? a.v : b.v}; }
inline Double2 Max(Double2 a, Double2 b) noexcept { return {a.v > b.v ? a.v : b.v}; }
inline Float4 Min(Float4 a, Float4 b) noexcept { return {a.v < b.v ? a.v : b.v}; }
inline Float4 Max(Float4 a, Float4 b) noexcept { return {a.v > b.v ? a.v : b.v}; }

inline Double2 Abs(Double2 x) noexcept
{
    typedef std::uint64_t Bits __attribute__((vector_size(16)));
    return {(Double2::Lanes)((Bits)x.v & Bits{0x7fffffffffffffffu, 0x7fffffffffffffffu})};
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

#if defined(PROTOCODUSDSP_ELEMENTWISE_SQRT)
inline Double2 Sqrt(Double2 x) noexcept { return {__builtin_elementwise_sqrt(x.v)}; }
inline Float4 Sqrt(Float4 x) noexcept { return {__builtin_elementwise_sqrt(x.v)}; }
#else
inline Double2 Sqrt(Double2 x) noexcept { return Double2::Of(Sqrt(x.v[0]), Sqrt(x.v[1])); }
inline Float4 Sqrt(Float4 x) noexcept { return Float4::Of(Sqrt(x.v[0]), Sqrt(x.v[1]), Sqrt(x.v[2]), Sqrt(x.v[3])); }
#endif

#else

struct Double2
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

inline Double2 MulAdd(Double2 addend, Double2 a, Double2 b) noexcept
{
    return {{addend.v[0] + a.v[0] * b.v[0], addend.v[1] + a.v[1] * b.v[1]}};
}
inline Double2 MulSub(Double2 minuend, Double2 a, Double2 b) noexcept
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
inline Float4 Min(Float4 a, Float4 b) noexcept
{
    return {{Min(a.v[0], b.v[0]), Min(a.v[1], b.v[1]), Min(a.v[2], b.v[2]), Min(a.v[3], b.v[3])}};
}
inline Float4 Max(Float4 a, Float4 b) noexcept
{
    return {{Max(a.v[0], b.v[0]), Max(a.v[1], b.v[1]), Max(a.v[2], b.v[2]), Max(a.v[3], b.v[3])}};
}
inline Double2 Abs(Double2 x) noexcept { return {{Abs(x.v[0]), Abs(x.v[1])}}; }
inline Double2 FlushDenormal(Double2 x) noexcept
{
    return {{FlushDenormal(x.v[0]), FlushDenormal(x.v[1])}};
}
inline Float4 Abs(Float4 x) noexcept { return {{Abs(x.v[0]), Abs(x.v[1]), Abs(x.v[2]), Abs(x.v[3])}}; }
inline Double2 Sqrt(Double2 x) noexcept { return {{Sqrt(x.v[0]), Sqrt(x.v[1])}}; }
inline Float4 Sqrt(Float4 x) noexcept { return {{Sqrt(x.v[0]), Sqrt(x.v[1]), Sqrt(x.v[2]), Sqrt(x.v[3])}}; }

#endif

// The numbers, not alignof(double): the SDK also builds for targets where a
// double inside a struct is aligned to 4.
static_assert(sizeof(Double2) == 16 && alignof(Double2) == 8, "two doubles, aligned as one");
static_assert(sizeof(Float4) == 16 && alignof(Float4) == 4, "four floats, aligned as one");

// The lanes added in a fixed order, the same in every build: v0 + v1, and
// (v0 + v1) + (v2 + v3).
inline double Sum(Double2 x) noexcept { return x.v[0] + x.v[1]; }
inline float Sum(Float4 x) noexcept { return (x.v[0] + x.v[1]) + (x.v[2] + x.v[3]); }

// Lane 0 of each, and lane 1 of each: two two-lane results gathered for a
// store or a further step.
inline Double2 Low(Double2 a, Double2 b) noexcept { return Double2::Of(a.v[0], b.v[0]); }
inline Double2 High(Double2 a, Double2 b) noexcept { return Double2::Of(a.v[1], b.v[1]); }

} // namespace protocodus::dsp::math
