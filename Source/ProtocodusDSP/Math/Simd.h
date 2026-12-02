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
inline Double2 Clamp(Double2 x, Double2 low, Double2 high) noexcept
{
    return {x.v < low.v ? low.v : (x.v > high.v ? high.v : x.v)};
}
inline Float4 Clamp(Float4 x, Float4 low, Float4 high) noexcept
{
    return {x.v < low.v ? low.v : (x.v > high.v ? high.v : x.v)};
}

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

inline Float4 FlushDenormal(Float4 x) noexcept
{
    const Float4 threshold = Float4::Splat(1.0e-20f);
    const Float4 zero = Float4::Splat(0.0f);
    return {Abs(x).v < threshold.v ? zero.v : x.v};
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
inline Double2 Clamp(Double2 x, Double2 low, Double2 high) noexcept
{
    return {{Clamp(x.v[0], low.v[0], high.v[0]), Clamp(x.v[1], low.v[1], high.v[1])}};
}
inline Float4 Clamp(Float4 x, Float4 low, Float4 high) noexcept
{
    return {{Clamp(x.v[0], low.v[0], high.v[0]), Clamp(x.v[1], low.v[1], high.v[1]),
             Clamp(x.v[2], low.v[2], high.v[2]), Clamp(x.v[3], low.v[3], high.v[3])}};
}
inline Double2 Abs(Double2 x) noexcept { return {{Abs(x.v[0]), Abs(x.v[1])}}; }
inline Double2 FlushDenormal(Double2 x) noexcept
{
    return {{FlushDenormal(x.v[0]), FlushDenormal(x.v[1])}};
}
inline Float4 Abs(Float4 x) noexcept { return {{Abs(x.v[0]), Abs(x.v[1]), Abs(x.v[2]), Abs(x.v[3])}}; }
inline Float4 FlushDenormal(Float4 x) noexcept
{
    return {{FlushDenormal(x.v[0]), FlushDenormal(x.v[1]), FlushDenormal(x.v[2]), FlushDenormal(x.v[3])}};
}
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

inline Double2 Clamp(Double2 x, double low, double high) noexcept
{
    return Clamp(x, Double2::Splat(low), Double2::Splat(high));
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

// Orthonormal 4-point Walsh-Hadamard transform of the 4 lanes of a single Float4 (0.5x scale).
inline Float4 Hadamard4(Float4 x) noexcept
{
    const float s0 = x.v[0] + x.v[1], d0 = x.v[0] - x.v[1];
    const float s1 = x.v[2] + x.v[3], d1 = x.v[2] - x.v[3];
    return Float4::Of(0.5f * (s0 + s1), 0.5f * (d0 + d1), 0.5f * (s0 - s1), 0.5f * (d0 - d1));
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

} // namespace protocodus::dsp::math
