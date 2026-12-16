#pragma once

// Exact order-6 complex Hadamard (Tao's cubic matrix T_6) and the maximal N(6)=3
// Mutually Unbiased Bases (MUBs) in C^6, packed as Double2 complex lanes (re, im)
// or 12 real channels, with zero trigonometry calls and zero lookup tables.
//
// Unlike power-of-two real Sylvester Hadamards (Hadamard4/8/16 in Simd.h), no
// real orthogonal +/-1 Hadamard matrix exists in order 6. In C^6:
//   - TaoCubic6 applies U = (1 / sqrt(6)) * T_6 where T_6 has entries in
//     {1, w, w^2} (w = exp(2*pi*i/3) = -1/2 + i*sqrt(3)/2), achieving exact
//     flat-modulus unitary scattering |U_{ij}| = 1/sqrt(6) across 6 complex /
//     12 real channels using only a single irrational constant sqrt(3)/2.
//   - Mub6Transform / Mub6Adjoint / Mub6Transition implement the 3 maximal
//     mutually unbiased bases in C^6: M_0 = I_6, M_1 = H_2 (x) F_3, and
//     M_2 = (S H_2) (x) (D_1 F_3), satisfying |<u_i, v_j>| = 1/sqrt(6) for
//     every basis pair from distinct bases.
//
// [reported] Source: https://github.com/openai/math (family 266:
// https://github.com/openai/math/blob/main/CONTENTS.md#family-266).
// T. Tao (2004), Math. Res. Lett. 11; G. E. Moorhouse (2001); G. Zauner (1999) /
// M. Matolcsi, I. Z. Ruzsa, M. Weiner (N(6) = 3 MUBs in C^6).
//
// Contract: raw SIMD unitary mixer primitive (caller-sanitized on audio streams,
// matching Hadamard4/Hadamard8/Hadamard16 in Math/Simd.h).
//
// Header-only C++17, zero <cmath>/<cstring>, zero load-time globals, alignof <= 8.

#include "ProtocodusDSP/Math/Complex.h"
#include "ProtocodusDSP/Math/Simd.h"

namespace protocodus::dsp::math {

inline constexpr double kInvSqrt6 = 0.40824829046386301637;   // 1 / sqrt(6)
inline constexpr double kInvSqrt3 = 0.57735026918962576451;   // 1 / sqrt(3)
inline constexpr double kInvSqrt2 = 0.70710678118654752440;   // 1 / sqrt(2)
inline constexpr double kSqrt3Over2 = 0.86602540378443864676; // sqrt(3) / 2

enum class Mub6Basis : int
{
    Standard = 0,
    Fourier = 1,
    Quadratic = 2
};

namespace detail {

// Multiplies complex Double2 (re, im) by w = -1/2 + i * sqrt(3)/2.
inline Double2 Rotate120(Double2 z) noexcept
{
    const double re = z[0];
    const double im = z[1];
    return Double2::Of(-0.5 * re - kSqrt3Over2 * im, kSqrt3Over2 * re - 0.5 * im);
}

// Multiplies complex Double2 (re, im) by w^2 = -1/2 - i * sqrt(3)/2.
inline Double2 Rotate240(Double2 z) noexcept
{
    const double re = z[0];
    const double im = z[1];
    return Double2::Of(-0.5 * re + kSqrt3Over2 * im, -kSqrt3Over2 * re - 0.5 * im);
}

// Multiplies complex Double2 (re, im) by i.
inline Double2 Rotate90(Double2 z) noexcept { return Double2::Of(-z[1], z[0]); }

// Multiplies complex Double2 (re, im) by -i.
inline Double2 RotateMinus90(Double2 z) noexcept { return Double2::Of(z[1], -z[0]); }

// Unitary 3-point DFT: F_3(a, b, c) using w = exp(2*pi*i/3).
inline void Dft3Forward(Double2& a, Double2& b, Double2& c) noexcept
{
    const Double2 scale = Double2::Splat(kInvSqrt3);
    const Double2 x0 = a;
    const Double2 x1 = b;
    const Double2 x2 = c;
    a = (x0 + x1 + x2) * scale;
    b = (x0 + Rotate120(x1) + Rotate240(x2)) * scale;
    c = (x0 + Rotate240(x1) + Rotate120(x2)) * scale;
}

// Adjoint 3-point DFT: F_3^*(a, b, c) using w^2.
inline void Dft3Adjoint(Double2& a, Double2& b, Double2& c) noexcept
{
    const Double2 scale = Double2::Splat(kInvSqrt3);
    const Double2 x0 = a;
    const Double2 x1 = b;
    const Double2 x2 = c;
    a = (x0 + x1 + x2) * scale;
    b = (x0 + Rotate240(x1) + Rotate120(x2)) * scale;
    c = (x0 + Rotate120(x1) + Rotate240(x2)) * scale;
}

// Unitary 2-point Hadamard on a pair of complex Double2 lanes.
inline void Hadamard2Pair(Double2& a, Double2& b) noexcept
{
    const Double2 scale = Double2::Splat(kInvSqrt2);
    const Double2 sum = (a + b) * scale;
    const Double2 diff = (a - b) * scale;
    a = sum;
    b = diff;
}

} // namespace detail

// Forward unitary Tao cubic order-6 complex Hadamard transform: z <- (1/sqrt(6)) T_6 z.
// Note T_6 is symmetric: rows 1..5 assign exponent 0 to {0, i}, +1 to cyclic
// neighbors i +/- 1 mod 5, and -1 to non-adjacent indices i +/- 2 mod 5.
inline void TaoCubic6(Double2 (&z)[6]) noexcept
{
    const Double2 scale = Double2::Splat(kInvSqrt6);
    const Double2 x0 = z[0];
    const Double2 x1 = z[1];
    const Double2 x2 = z[2];
    const Double2 x3 = z[3];
    const Double2 x4 = z[4];
    const Double2 x5 = z[5];

    z[0] = (x0 + x1 + x2 + x3 + x4 + x5) * scale;
    z[1] = (x0 + x1 + detail::Rotate120(x2 + x5) + detail::Rotate240(x3 + x4)) * scale;
    z[2] = (x0 + x2 + detail::Rotate120(x1 + x3) + detail::Rotate240(x4 + x5)) * scale;
    z[3] = (x0 + x3 + detail::Rotate120(x2 + x4) + detail::Rotate240(x1 + x5)) * scale;
    z[4] = (x0 + x4 + detail::Rotate120(x3 + x5) + detail::Rotate240(x1 + x2)) * scale;
    z[5] = (x0 + x5 + detail::Rotate120(x1 + x4) + detail::Rotate240(x2 + x3)) * scale;
}

// Exact inverse / adjoint of TaoCubic6: z <- (1/sqrt(6)) T_6^* z.
inline void TaoCubic6Adjoint(Double2 (&z)[6]) noexcept
{
    const Double2 scale = Double2::Splat(kInvSqrt6);
    const Double2 x0 = z[0];
    const Double2 x1 = z[1];
    const Double2 x2 = z[2];
    const Double2 x3 = z[3];
    const Double2 x4 = z[4];
    const Double2 x5 = z[5];

    z[0] = (x0 + x1 + x2 + x3 + x4 + x5) * scale;
    z[1] = (x0 + x1 + detail::Rotate240(x2 + x5) + detail::Rotate120(x3 + x4)) * scale;
    z[2] = (x0 + x2 + detail::Rotate240(x1 + x3) + detail::Rotate120(x4 + x5)) * scale;
    z[3] = (x0 + x3 + detail::Rotate240(x2 + x4) + detail::Rotate120(x1 + x5)) * scale;
    z[4] = (x0 + x4 + detail::Rotate240(x3 + x5) + detail::Rotate120(x1 + x2)) * scale;
    z[5] = (x0 + x5 + detail::Rotate240(x1 + x4) + detail::Rotate120(x2 + x3)) * scale;
}

inline void TaoCubic6(Complex (&z)[6]) noexcept
{
    Double2 v[6];
    for (int i = 0; i < 6; ++i)
        v[i] = Double2::Of(z[i].re, z[i].im);
    TaoCubic6(v);
    for (int i = 0; i < 6; ++i)
        z[i] = Complex(v[i][0], v[i][1]);
}

inline void TaoCubic6Adjoint(Complex (&z)[6]) noexcept
{
    Double2 v[6];
    for (int i = 0; i < 6; ++i)
        v[i] = Double2::Of(z[i].re, z[i].im);
    TaoCubic6Adjoint(v);
    for (int i = 0; i < 6; ++i)
        z[i] = Complex(v[i][0], v[i][1]);
}

// Real 12x12 orthogonal scatter treating adjacent scalar pairs as 6 complex lanes.
inline void TaoCubic12(double (&x)[12]) noexcept
{
    Double2 v[6];
    for (int i = 0; i < 6; ++i)
        v[i] = Double2::Of(x[2 * i], x[2 * i + 1]);
    TaoCubic6(v);
    for (int i = 0; i < 6; ++i)
    {
        x[2 * i] = v[i][0];
        x[2 * i + 1] = v[i][1];
    }
}

// Exact transpose (inverse) of TaoCubic12.
inline void TaoCubic12Adjoint(double (&x)[12]) noexcept
{
    Double2 v[6];
    for (int i = 0; i < 6; ++i)
        v[i] = Double2::Of(x[2 * i], x[2 * i + 1]);
    TaoCubic6Adjoint(v);
    for (int i = 0; i < 6; ++i)
    {
        x[2 * i] = v[i][0];
        x[2 * i + 1] = v[i][1];
    }
}

// Applies M_basis * z for one of the 3 mutually unbiased bases in C^6:
//   Standard  : I_6
//   Fourier   : H_2 (x) F_3
//   Quadratic : (S H_2) (x) (D_1 F_3),  S = diag(1, i), D_1 = diag(1, w, w)
inline void Mub6Transform(Mub6Basis basis, Double2 (&z)[6]) noexcept
{
    if (basis == Mub6Basis::Standard)
        return;

    detail::Dft3Forward(z[0], z[1], z[2]);
    detail::Dft3Forward(z[3], z[4], z[5]);

    if (basis == Mub6Basis::Quadratic)
    {
        z[1] = detail::Rotate120(z[1]);
        z[2] = detail::Rotate120(z[2]);
        z[4] = detail::Rotate120(z[4]);
        z[5] = detail::Rotate120(z[5]);
    }

    detail::Hadamard2Pair(z[0], z[3]);
    detail::Hadamard2Pair(z[1], z[4]);
    detail::Hadamard2Pair(z[2], z[5]);

    if (basis == Mub6Basis::Quadratic)
    {
        z[3] = detail::Rotate90(z[3]);
        z[4] = detail::Rotate90(z[4]);
        z[5] = detail::Rotate90(z[5]);
    }
}

// Exact inverse / adjoint M_basis^* * z.
inline void Mub6Adjoint(Mub6Basis basis, Double2 (&z)[6]) noexcept
{
    if (basis == Mub6Basis::Standard)
        return;

    if (basis == Mub6Basis::Quadratic)
    {
        z[3] = detail::RotateMinus90(z[3]);
        z[4] = detail::RotateMinus90(z[4]);
        z[5] = detail::RotateMinus90(z[5]);
    }

    detail::Hadamard2Pair(z[0], z[3]);
    detail::Hadamard2Pair(z[1], z[4]);
    detail::Hadamard2Pair(z[2], z[5]);

    if (basis == Mub6Basis::Quadratic)
    {
        z[1] = detail::Rotate240(z[1]);
        z[2] = detail::Rotate240(z[2]);
        z[4] = detail::Rotate240(z[4]);
        z[5] = detail::Rotate240(z[5]);
    }

    detail::Dft3Adjoint(z[0], z[1], z[2]);
    detail::Dft3Adjoint(z[3], z[4], z[5]);
}

// Unitary transition M_to^* * M_from * z. When from != to, every entry of the
// effective 6x6 matrix has exact modulus 1/sqrt(6) (maximal inter-basis spread).
inline void Mub6Transition(Mub6Basis from, Mub6Basis to, Double2 (&z)[6]) noexcept
{
    if (from == to)
        return;
    Mub6Transform(from, z);
    Mub6Adjoint(to, z);
}

} // namespace protocodus::dsp::math
