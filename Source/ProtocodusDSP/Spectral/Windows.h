#pragma once

// Standard spectral analysis and FIR window functions in periodic (DFT-even)
// and symmetric modes, plus coherent gain and equivalent noise bandwidth
// (ENBW) metrics.
//
// References:
//   - F. J. Harris, "On the Use of Windows for Harmonic Analysis with the
//     Discrete Fourier Transform", Proc. IEEE, Vol. 66, No. 1, Jan. 1978,
//     pp. 51-83.
//   - A. H. Nuttall, "Some Windows with Very Good Sidelobe Behavior", IEEE
//     Trans. ASSP, Vol. 29, No. 1, Feb. 1981, pp. 84-91.
//   - G. Heinzel, A. Rudiger, and R. Schilling, "Spectrum and spectral
//     density estimation by the Discrete Fourier transform (DFT), including
//     a comprehensive list of window functions and some new flat-top
//     windows", Max-Planck-Institut fur Gravitationsphysik, Feb. 2002.
//
// Zero heap allocations, zero banned headers (<cmath>/<cstring>/<vector>),
// zero load-time globals, alignof <= 8.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <cstddef>
#include <type_traits>

namespace protocodus::dsp::spectral {

enum class WindowType
{
    Rectangular,
    Bartlett,
    Hann,
    SqrtHann,
    Hamming,
    Blackman,
    BlackmanHarris4,  // Minimum 4-term Blackman-Harris (-92 dB peak sidelobe)
    BlackmanNuttall4, // 4-term Blackman-Nuttall (-98 dB peak sidelobe)
    FlatTop,          // 5-term flat-top for exact amplitude calibration (< 0.015 dB scalloping)
    Kaiser,           // Parameterized by beta >= 0 (default beta = 8.6)
    Tukey             // Tapered cosine parameterized by alpha in [0, 1] (default alpha = 0.5)
};

namespace detail {

// [estimate] Maximum safe Kaiser beta so Math/FastMath.h::BesselI0(beta) stays
// strictly finite (BesselI0 overflows to +Inf at ~713.98).
constexpr double kMaxKaiserBeta = 700.0;
constexpr double kDefaultKaiserBeta = 8.6; // [estimate] ~-62 dB sidelobe default
constexpr double kDefaultTukeyAlpha = 0.5; // [estimate] 50% cosine taper default

// Mirrors the computed unique half [0, fillCount) into the upper half of `out`,
// guaranteeing bit-exact symmetry (w[i] == w[N-1-i] for symmetric, w[i] == w[N-i]
// for periodic) for both float and double while halving transcendental evaluations.
template <typename T>
inline double MirrorWindowAndSum(T* out, std::size_t size, bool periodic, double halfSum) noexcept
{
    if (!periodic)
    {
        const std::size_t pairs = size / 2;
        for (std::size_t k = 0; k < pairs; ++k)
            out[size - 1 - k] = out[k];
        return (size & 1u) != 0u
            ? (2.0 * halfSum - static_cast<double>(out[size / 2]))
            : (2.0 * halfSum);
    }
    const std::size_t limit = (size + 1) / 2;
    for (std::size_t k = 1; k < limit; ++k)
        out[size - k] = out[k];
    return (size & 1u) != 0u
        ? (2.0 * halfSum - static_cast<double>(out[0]))
        : (2.0 * halfSum - static_cast<double>(out[0]) - static_cast<double>(out[size / 2]));
}

template <typename T>
inline double BuildCosineSum3(T* out, std::size_t size, bool periodic,
                              double a0, double a1, double a2) noexcept
{
    if (out == nullptr || size == 0)
        return 0.0;
    if (size == 1)
    {
        out[0] = static_cast<T>(1.0);
        return 1.0;
    }
    const double invDenom = 1.0 / static_cast<double>(periodic ? size : (size - 1));
    const std::size_t fillCount = periodic ? (size / 2 + 1) : ((size + 1) / 2);
    double sum = 0.0;
    std::size_t i = 0;
    if constexpr (std::is_same<T, float>::value)
    {
        const float invF = static_cast<float>(invDenom);
        const math::Float4 va0 = math::Float4::Splat(static_cast<float>(a0));
        const math::Float4 va1 = math::Float4::Splat(static_cast<float>(a1));
        const math::Float4 va2 = math::Float4::Splat(static_cast<float>(a2));
        const math::Float4 vTwo = math::Float4::Splat(2.0f);
        const math::Float4 vNegOne = math::Float4::Splat(-1.0f);
        for (; i + 4 <= fillCount; i += 4)
        {
            const float base = static_cast<float>(i);
            const math::Float4 phi = math::Float4::Of(base, base + 1.0f, base + 2.0f, base + 3.0f) * invF;
            const math::Float4 c1 = math::CosTurns(phi);
            const math::Float4 c2 = math::MulAdd(vNegOne, vTwo * c1, c1);
            const math::Float4 w = math::MulAdd(math::MulSub(va0, va1, c1), va2, c2);
            w.Store(out + i);
            sum += static_cast<double>(w[0]) + static_cast<double>(w[1])
                 + static_cast<double>(w[2]) + static_cast<double>(w[3]);
        }
    }
    else
    {
        const math::Double2 va0 = math::Double2::Splat(a0);
        const math::Double2 va1 = math::Double2::Splat(a1);
        const math::Double2 va2 = math::Double2::Splat(a2);
        const math::Double2 vTwo = math::Double2::Splat(2.0);
        const math::Double2 vNegOne = math::Double2::Splat(-1.0);
        for (; i + 2 <= fillCount; i += 2)
        {
            const double base = static_cast<double>(i);
            const math::Double2 phi = math::Double2::Of(base, base + 1.0) * invDenom;
            const math::Double2 c1 = math::CosTurns(phi);
            const math::Double2 c2 = math::MulAdd(vNegOne, vTwo * c1, c1);
            const math::Double2 w = math::MulAdd(math::MulSub(va0, va1, c1), va2, c2);
            out[i] = static_cast<T>(w[0]);
            out[i + 1] = static_cast<T>(w[1]);
            sum += w[0] + w[1];
        }
    }
    for (; i < fillCount; ++i)
    {
        const double phi = static_cast<double>(i) * invDenom;
        const double c1 = math::CosTurns(phi);
        const double c2 = 2.0 * c1 * c1 - 1.0;
        const double w = a0 - a1 * c1 + a2 * c2;
        out[i] = static_cast<T>(w);
        sum += static_cast<double>(out[i]);
    }
    return MirrorWindowAndSum(out, size, periodic, sum);
}

template <typename T>
inline double BuildCosineSum4(T* out, std::size_t size, bool periodic,
                              double a0, double a1, double a2, double a3) noexcept
{
    if (out == nullptr || size == 0)
        return 0.0;
    if (size == 1)
    {
        out[0] = static_cast<T>(1.0);
        return 1.0;
    }
    const double invDenom = 1.0 / static_cast<double>(periodic ? size : (size - 1));
    const std::size_t fillCount = periodic ? (size / 2 + 1) : ((size + 1) / 2);
    double sum = 0.0;
    std::size_t i = 0;
    if constexpr (std::is_same<T, float>::value)
    {
        const float invF = static_cast<float>(invDenom);
        const math::Float4 va0 = math::Float4::Splat(static_cast<float>(a0));
        const math::Float4 va1 = math::Float4::Splat(static_cast<float>(a1));
        const math::Float4 va2 = math::Float4::Splat(static_cast<float>(a2));
        const math::Float4 va3 = math::Float4::Splat(static_cast<float>(a3));
        const math::Float4 vTwo = math::Float4::Splat(2.0f);
        const math::Float4 vNegOne = math::Float4::Splat(-1.0f);
        for (; i + 4 <= fillCount; i += 4)
        {
            const float base = static_cast<float>(i);
            const math::Float4 phi = math::Float4::Of(base, base + 1.0f, base + 2.0f, base + 3.0f) * invF;
            const math::Float4 c1 = math::CosTurns(phi);
            const math::Float4 c2 = math::MulAdd(vNegOne, vTwo * c1, c1);
            const math::Float4 c3 = c1 * math::MulAdd(vNegOne, vTwo, c2);
            const math::Float4 w = math::MulSub(math::MulAdd(math::MulSub(va0, va1, c1), va2, c2), va3, c3);
            w.Store(out + i);
            sum += static_cast<double>(w[0]) + static_cast<double>(w[1])
                 + static_cast<double>(w[2]) + static_cast<double>(w[3]);
        }
    }
    else
    {
        const math::Double2 va0 = math::Double2::Splat(a0);
        const math::Double2 va1 = math::Double2::Splat(a1);
        const math::Double2 va2 = math::Double2::Splat(a2);
        const math::Double2 va3 = math::Double2::Splat(a3);
        const math::Double2 vTwo = math::Double2::Splat(2.0);
        const math::Double2 vNegOne = math::Double2::Splat(-1.0);
        for (; i + 2 <= fillCount; i += 2)
        {
            const double base = static_cast<double>(i);
            const math::Double2 phi = math::Double2::Of(base, base + 1.0) * invDenom;
            const math::Double2 c1 = math::CosTurns(phi);
            const math::Double2 c2 = math::MulAdd(vNegOne, vTwo * c1, c1);
            const math::Double2 c3 = c1 * math::MulAdd(vNegOne, vTwo, c2);
            const math::Double2 w = math::MulSub(math::MulAdd(math::MulSub(va0, va1, c1), va2, c2), va3, c3);
            out[i] = static_cast<T>(w[0]);
            out[i + 1] = static_cast<T>(w[1]);
            sum += w[0] + w[1];
        }
    }
    for (; i < fillCount; ++i)
    {
        const double phi = static_cast<double>(i) * invDenom;
        const double c1 = math::CosTurns(phi);
        const double c2 = 2.0 * c1 * c1 - 1.0;
        const double c3 = c1 * (2.0 * c2 - 1.0);
        const double w = a0 - a1 * c1 + a2 * c2 - a3 * c3;
        out[i] = static_cast<T>(w);
        sum += static_cast<double>(out[i]);
    }
    return MirrorWindowAndSum(out, size, periodic, sum);
}

template <typename T>
inline double BuildCosineSum5(T* out, std::size_t size, bool periodic,
                              double a0, double a1, double a2, double a3, double a4) noexcept
{
    if (out == nullptr || size == 0)
        return 0.0;
    if (size == 1)
    {
        out[0] = static_cast<T>(1.0);
        return 1.0;
    }
    const double invDenom = 1.0 / static_cast<double>(periodic ? size : (size - 1));
    const std::size_t fillCount = periodic ? (size / 2 + 1) : ((size + 1) / 2);
    double sum = 0.0;
    std::size_t i = 0;
    if constexpr (std::is_same<T, float>::value)
    {
        const float invF = static_cast<float>(invDenom);
        const math::Float4 va0 = math::Float4::Splat(static_cast<float>(a0));
        const math::Float4 va1 = math::Float4::Splat(static_cast<float>(a1));
        const math::Float4 va2 = math::Float4::Splat(static_cast<float>(a2));
        const math::Float4 va3 = math::Float4::Splat(static_cast<float>(a3));
        const math::Float4 va4 = math::Float4::Splat(static_cast<float>(a4));
        const math::Float4 vTwo = math::Float4::Splat(2.0f);
        const math::Float4 vNegOne = math::Float4::Splat(-1.0f);
        for (; i + 4 <= fillCount; i += 4)
        {
            const float base = static_cast<float>(i);
            const math::Float4 phi = math::Float4::Of(base, base + 1.0f, base + 2.0f, base + 3.0f) * invF;
            const math::Float4 c1 = math::CosTurns(phi);
            const math::Float4 c2 = math::MulAdd(vNegOne, vTwo * c1, c1);
            const math::Float4 c3 = c1 * math::MulAdd(vNegOne, vTwo, c2);
            const math::Float4 c4 = math::MulAdd(vNegOne, vTwo * c2, c2);
            const math::Float4 w = math::MulAdd(
                math::MulSub(math::MulAdd(math::MulSub(va0, va1, c1), va2, c2), va3, c3), va4, c4);
            w.Store(out + i);
            sum += static_cast<double>(w[0]) + static_cast<double>(w[1])
                 + static_cast<double>(w[2]) + static_cast<double>(w[3]);
        }
    }
    else
    {
        const math::Double2 va0 = math::Double2::Splat(a0);
        const math::Double2 va1 = math::Double2::Splat(a1);
        const math::Double2 va2 = math::Double2::Splat(a2);
        const math::Double2 va3 = math::Double2::Splat(a3);
        const math::Double2 va4 = math::Double2::Splat(a4);
        const math::Double2 vTwo = math::Double2::Splat(2.0);
        const math::Double2 vNegOne = math::Double2::Splat(-1.0);
        for (; i + 2 <= fillCount; i += 2)
        {
            const double base = static_cast<double>(i);
            const math::Double2 phi = math::Double2::Of(base, base + 1.0) * invDenom;
            const math::Double2 c1 = math::CosTurns(phi);
            const math::Double2 c2 = math::MulAdd(vNegOne, vTwo * c1, c1);
            const math::Double2 c3 = c1 * math::MulAdd(vNegOne, vTwo, c2);
            const math::Double2 c4 = math::MulAdd(vNegOne, vTwo * c2, c2);
            const math::Double2 w = math::MulAdd(
                math::MulSub(math::MulAdd(math::MulSub(va0, va1, c1), va2, c2), va3, c3), va4, c4);
            out[i] = static_cast<T>(w[0]);
            out[i + 1] = static_cast<T>(w[1]);
            sum += w[0] + w[1];
        }
    }
    for (; i < fillCount; ++i)
    {
        const double phi = static_cast<double>(i) * invDenom;
        const double c1 = math::CosTurns(phi);
        const double c2 = 2.0 * c1 * c1 - 1.0;
        const double c3 = c1 * (2.0 * c2 - 1.0);
        const double c4 = 2.0 * c2 * c2 - 1.0;
        const double w = a0 - a1 * c1 + a2 * c2 - a3 * c3 + a4 * c4;
        out[i] = static_cast<T>(w);
        sum += static_cast<double>(out[i]);
    }
    return MirrorWindowAndSum(out, size, periodic, sum);
}

} // namespace detail

// Rectangular (boxcar) window: w[i] = 1. Returns sum of samples.
template <typename T>
inline double BuildRectangularWindow(T* out, std::size_t size) noexcept
{
    if (out == nullptr || size == 0)
        return 0.0;
    for (std::size_t i = 0; i < size; ++i)
        out[i] = static_cast<T>(1.0);
    return static_cast<double>(size);
}

// Bartlett (triangular) window (Harris 1978, Eq. 22): w[i] = 1 - |2*i/D - 1|.
// Returns sum of samples.
template <typename T>
inline double BuildBartlettWindow(T* out, std::size_t size, bool periodic = true) noexcept
{
    if (out == nullptr || size == 0)
        return 0.0;
    if (size == 1)
    {
        out[0] = static_cast<T>(1.0);
        return 1.0;
    }
    const double invDenom = 1.0 / static_cast<double>(periodic ? size : (size - 1));
    const std::size_t fillCount = periodic ? (size / 2 + 1) : ((size + 1) / 2);
    double sum = 0.0;
    for (std::size_t i = 0; i < fillCount; ++i)
    {
        const double phi = static_cast<double>(i) * invDenom;
        const double w = math::Max(0.0, 1.0 - math::Abs(2.0 * phi - 1.0));
        out[i] = static_cast<T>(w);
        sum += static_cast<double>(out[i]);
    }
    return detail::MirrorWindowAndSum(out, size, periodic, sum);
}

// Periodic or symmetric Hann window: 0.5 * (1 - cos(2*pi*i / denom)).
// Canonical implementation shared by Fft.h and BuildWindow(WindowType::Hann).
// Returns the sum of the window samples.
template <typename T>
inline double BuildHannWindow(T* out, std::size_t size, bool periodic = true) noexcept
{
    if (out == nullptr || size == 0)
        return 0.0;
    if (size == 1)
    {
        out[0] = static_cast<T>(1.0);
        return 1.0;
    }
    const double invDenom = 1.0 / static_cast<double>(periodic ? size : (size - 1));
    const std::size_t fillCount = periodic ? (size / 2 + 1) : ((size + 1) / 2);
    double sum = 0.0;
    std::size_t i = 0;
    if constexpr (std::is_same<T, float>::value)
    {
        const float invF = static_cast<float>(invDenom);
        const math::Float4 vHalf = math::Float4::Splat(0.5f);
        const math::Float4 vOne = math::Float4::Splat(1.0f);
        for (; i + 4 <= fillCount; i += 4)
        {
            const float base = static_cast<float>(i);
            const math::Float4 c = math::CosTurns(
                math::Float4::Of(base, base + 1.0f, base + 2.0f, base + 3.0f) * invF);
            const math::Float4 w = vHalf * (vOne - c);
            w.Store(out + i);
            sum += static_cast<double>(w[0]) + static_cast<double>(w[1])
                 + static_cast<double>(w[2]) + static_cast<double>(w[3]);
        }
    }
    else
    {
        const math::Double2 vHalf = math::Double2::Splat(0.5);
        const math::Double2 vOne = math::Double2::Splat(1.0);
        for (; i + 2 <= fillCount; i += 2)
        {
            const double base = static_cast<double>(i);
            const math::Double2 c = math::CosTurns(math::Double2::Of(base, base + 1.0) * invDenom);
            const math::Double2 w = vHalf * (vOne - c);
            out[i] = static_cast<T>(w[0]);
            out[i + 1] = static_cast<T>(w[1]);
            sum += w[0] + w[1];
        }
    }
    for (; i < fillCount; ++i)
    {
        const double w = 0.5 * (1.0 - math::CosTurns(static_cast<double>(i) * invDenom));
        out[i] = static_cast<T>(w);
        sum += static_cast<double>(out[i]);
    }
    return detail::MirrorWindowAndSum(out, size, periodic, sum);
}

// Square-root Hann window: amplitude * sin(pi * i / denom).
// For 8x WOLA COLA (sum_{m=0..7} w[n + m*N/8]^2 == 1.0), pass amplitude = 0.5 and periodic = true.
// Canonical implementation shared by Fft.h and BuildWindow(WindowType::SqrtHann).
// Returns the sum of the window samples.
template <typename T>
inline double BuildSqrtHannWindow(T* out, std::size_t size, double amplitude = 1.0, bool periodic = true) noexcept
{
    if (out == nullptr || size == 0)
        return 0.0;
    if (size == 1)
    {
        out[0] = static_cast<T>(amplitude);
        return amplitude;
    }
    const double halfInvDenom = 0.5 / static_cast<double>(periodic ? size : (size - 1));
    const std::size_t fillCount = periodic ? (size / 2 + 1) : ((size + 1) / 2);
    double sum = 0.0;
    std::size_t i = 0;
    if constexpr (std::is_same<T, float>::value)
    {
        const float stepF = static_cast<float>(halfInvDenom);
        const math::Float4 vAmp = math::Float4::Splat(static_cast<float>(amplitude));
        for (; i + 4 <= fillCount; i += 4)
        {
            const float base = static_cast<float>(i);
            const math::Float4 w = vAmp * math::SinTurns(
                math::Float4::Of(base, base + 1.0f, base + 2.0f, base + 3.0f) * stepF);
            w.Store(out + i);
            sum += static_cast<double>(w[0]) + static_cast<double>(w[1])
                 + static_cast<double>(w[2]) + static_cast<double>(w[3]);
        }
    }
    else
    {
        const math::Double2 vAmp = math::Double2::Splat(amplitude);
        for (; i + 2 <= fillCount; i += 2)
        {
            const double base = static_cast<double>(i);
            const math::Double2 w = vAmp * math::SinTurns(math::Double2::Of(base, base + 1.0) * halfInvDenom);
            out[i] = static_cast<T>(w[0]);
            out[i + 1] = static_cast<T>(w[1]);
            sum += w[0] + w[1];
        }
    }
    for (; i < fillCount; ++i)
    {
        const double w = amplitude * math::SinTurns(static_cast<double>(i) * halfInvDenom);
        out[i] = static_cast<T>(w);
        sum += static_cast<double>(out[i]);
    }
    return detail::MirrorWindowAndSum(out, size, periodic, sum);
}

// Causal-skewed Hann window: sin(pi * u^(ln(0.5)/ln(uPeak)))^exponent with u = (i + 0.5)/N.
// Peaking near recent samples (e.g. uPeak = 0.76, exponent = 2.0) lowers detection latency
// while retaining Hann sidelobe rejection. Returns the sum of the window samples.
template <typename T>
inline double BuildSkewedHannWindow(T* out, std::size_t size, double uPeak = 0.76, double exponent = 2.0) noexcept
{
    if (out == nullptr || size == 0)
        return 0.0;
    if (size == 1)
    {
        out[0] = static_cast<T>(1.0);
        return 1.0;
    }
    const double peak = math::IsFinite(uPeak) ? math::Clamp(uPeak, 1.0e-6, 1.0 - 1.0e-6) : 0.76;
    const double safeExp = (math::IsFinite(exponent) && exponent >= 0.0) ? exponent : 2.0;
    const double skewPow = math::Log(0.5) / math::Log(peak);
    const double invSize = 1.0 / static_cast<double>(size);
    double sum = 0.0;
    std::size_t i = 0;
    const math::Double2 vZero = math::Double2::Splat(0.0);
    for (; i + 2 <= size; i += 2)
    {
        const double base = static_cast<double>(i);
        const math::Double2 u = math::Double2::Of(base + 0.5, base + 1.5) * invSize;
        const math::Double2 s = math::Max(vZero, math::SinTurns(0.5 * math::Pow(u, skewPow)));
        const math::Double2 w = (safeExp == 2.0)
            ? (s * s)
            : math::Double2::Of(s[0] > 0.0 ? math::Pow(s[0], safeExp) : 0.0,
                                s[1] > 0.0 ? math::Pow(s[1], safeExp) : 0.0);
        out[i] = static_cast<T>(w[0]);
        out[i + 1] = static_cast<T>(w[1]);
        sum += w[0] + w[1];
    }
    for (; i < size; ++i)
    {
        const double u = (static_cast<double>(i) + 0.5) * invSize;
        const double s = math::Max(0.0, math::SinTurns(0.5 * math::Pow(u, skewPow)));
        const double w = (safeExp == 2.0) ? (s * s) : (s > 0.0 ? math::Pow(s, safeExp) : 0.0);
        out[i] = static_cast<T>(w);
        sum += w;
    }
    return sum;
}

// Hamming window (Harris 1978, Eq. 30a): 0.54 - 0.46 * cos(2*pi*i/D).
// Peak sidelobe ~-42.7 dB. Returns sum of samples.
template <typename T>
inline double BuildHammingWindow(T* out, std::size_t size, bool periodic = true) noexcept
{
    // [spec] Harris (1978), Eq. 30a: a0 = 0.54, a1 = 0.46.
    return detail::BuildCosineSum3(out, size, periodic, 0.54, 0.46, 0.0);
}

// Classic 3-term Blackman window (Harris 1978, Eq. 32):
// 0.42 - 0.50*cos(2*pi*i/D) + 0.08*cos(4*pi*i/D). Peak sidelobe ~-58.1 dB.
// Returns sum of samples.
template <typename T>
inline double BuildBlackmanWindow(T* out, std::size_t size, bool periodic = true) noexcept
{
    // [spec] Harris (1978), Eq. 32: a0 = 0.42, a1 = 0.50, a2 = 0.08.
    return detail::BuildCosineSum3(out, size, periodic, 0.42, 0.50, 0.08);
}

// Minimum 4-term Blackman-Harris window (Harris 1978, Table 1): -92.0 dB peak
// sidelobe. Returns sum of samples.
template <typename T>
inline double BuildBlackmanHarris4Window(T* out, std::size_t size, bool periodic = true) noexcept
{
    // [spec] Harris (1978), Table 1 (4-term Blackman-Harris, -92 dB sidelobes).
    return detail::BuildCosineSum4(out, size, periodic, 0.35875, 0.48829, 0.14128, 0.01168);
}

// 4-term Blackman-Nuttall window (Nuttall 1981, Table 1 / Eq. 34, minimum
// 4-term sidelobe window with w(0) = 3.6e-4 and -98.17 dB peak sidelobe).
// Returns sum of samples.
template <typename T>
inline double BuildBlackmanNuttall4Window(T* out, std::size_t size, bool periodic = true) noexcept
{
    // [spec] Nuttall (1981), Table 1 (minimum 4-term Blackman-Nuttall, -98.17 dB peak sidelobe).
    return detail::BuildCosineSum4(out, size, periodic, 0.3635819, 0.4891775, 0.1365995, 0.0106411);
}

// 5-term Flat-Top window for exact sinusoidal amplitude measurement
// (ISO 18431-2 / MATLAB `flattopwin`, normalized to peak = 1.0, coherent gain
// ~0.21558): scalloping loss < 0.015 dB, peak sidelobe ~-93 dB. Returns sum of samples.
template <typename T>
inline double BuildFlatTopWindow(T* out, std::size_t size, bool periodic = true) noexcept
{
    // [spec] ISO 18431-2 / MATLAB flattopwin 5-term coefficients (peak = 1.0).
    return detail::BuildCosineSum5(out, size, periodic,
                                   0.21557895, 0.41663158, 0.277263158, 0.083578947, 0.006947368);
}

// Kaiser-Bessel window (Kaiser 1974 / Harris 1978, Eq. 47) using
// Math/FastMath.h::BesselI0. `beta` is clamped to [0, 700] (non-finite or < 0
// defaults to 8.6, matching BuildWindow(WindowType::Kaiser)). Returns sum of samples.
template <typename T>
inline double BuildKaiserWindow(T* out, std::size_t size, double beta, bool periodic = true) noexcept
{
    if (out == nullptr || size == 0)
        return 0.0;
    const double safeBeta = (math::IsFinite(beta) && beta >= 0.0)
        ? math::Min(beta, detail::kMaxKaiserBeta)
        : detail::kDefaultKaiserBeta;
    if (size == 1)
    {
        out[0] = static_cast<T>(1.0);
        return 1.0;
    }
    const double invDenom = 1.0 / static_cast<double>(periodic ? size : (size - 1));
    const std::size_t fillCount = periodic ? (size / 2 + 1) : ((size + 1) / 2);
    const double invI0Beta = 1.0 / math::BesselI0(safeBeta);
    double sum = 0.0;
    for (std::size_t i = 0; i < fillCount; ++i)
    {
        const double u = 2.0 * static_cast<double>(i) * invDenom - 1.0;
        const double rad = math::Max(0.0, 1.0 - u * u);
        const double w = math::BesselI0(safeBeta * math::Sqrt(rad)) * invI0Beta;
        out[i] = static_cast<T>(w);
        sum += static_cast<double>(out[i]);
    }
    return detail::MirrorWindowAndSum(out, size, periodic, sum);
}

// Tukey (tapered cosine) window (Harris 1978, Eq. 38).
// `alpha` in [0, 1] is the fraction of the window inside the cosine tapers:
// alpha == 0 -> Rectangular, alpha == 1 -> Hann. Non-finite -> 0.5.
// Returns sum of samples.
template <typename T>
inline double BuildTukeyWindow(T* out, std::size_t size, double alpha, bool periodic = true) noexcept
{
    if (out == nullptr || size == 0)
        return 0.0;
    const double safeAlpha = math::IsFinite(alpha) ? math::Clamp(alpha, 0.0, 1.0) : detail::kDefaultTukeyAlpha;
    if (safeAlpha <= 0.0)
        return BuildRectangularWindow(out, size);
    if (size == 1)
    {
        out[0] = static_cast<T>(1.0);
        return 1.0;
    }
    if (safeAlpha >= 1.0)
        return BuildHannWindow(out, size, periodic);

    const double invDenom = 1.0 / static_cast<double>(periodic ? size : (size - 1));
    const std::size_t fillCount = periodic ? (size / 2 + 1) : ((size + 1) / 2);
    const double halfAlpha = 0.5 * safeAlpha;
    const double invAlpha = 1.0 / safeAlpha;
    double sum = 0.0;
    for (std::size_t i = 0; i < fillCount; ++i)
    {
        const double phi = static_cast<double>(i) * invDenom;
        double w = 1.0;
        if (phi < halfAlpha)
            w = 0.5 * (1.0 - math::CosTurns(phi * invAlpha));
        else if (phi > 1.0 - halfAlpha)
            w = 0.5 * (1.0 - math::CosTurns((1.0 - phi) * invAlpha));
        out[i] = static_cast<T>(w);
        sum += static_cast<double>(out[i]);
    }
    return detail::MirrorWindowAndSum(out, size, periodic, sum);
}

// Unified window builder for all standard `WindowType` curves.
// `param` supplies `beta` for `WindowType::Kaiser` (default 8.6 when < 0 or
// non-finite) or `alpha` for `WindowType::Tukey` (default 0.5 when < 0 or
// non-finite). Returns the sum of generated window samples.
template <typename T>
inline double BuildWindow(WindowType type, T* out, std::size_t size,
                          bool periodic = true, double param = -1.0) noexcept
{
    if (out == nullptr || size == 0)
        return 0.0;

    switch (type)
    {
    case WindowType::Rectangular:
        return BuildRectangularWindow(out, size);
    case WindowType::Bartlett:
        return BuildBartlettWindow(out, size, periodic);
    case WindowType::Hann:
        return BuildHannWindow(out, size, periodic);
    case WindowType::SqrtHann:
        return BuildSqrtHannWindow(out, size, 1.0, periodic);
    case WindowType::Hamming:
        return BuildHammingWindow(out, size, periodic);
    case WindowType::Blackman:
        return BuildBlackmanWindow(out, size, periodic);
    case WindowType::BlackmanHarris4:
        return BuildBlackmanHarris4Window(out, size, periodic);
    case WindowType::BlackmanNuttall4:
        return BuildBlackmanNuttall4Window(out, size, periodic);
    case WindowType::FlatTop:
        return BuildFlatTopWindow(out, size, periodic);
    case WindowType::Kaiser:
    {
        const double beta = (math::IsFinite(param) && param >= 0.0) ? param : detail::kDefaultKaiserBeta;
        return BuildKaiserWindow(out, size, beta, periodic);
    }
    case WindowType::Tukey:
    {
        const double alpha = (math::IsFinite(param) && param >= 0.0) ? param : detail::kDefaultTukeyAlpha;
        return BuildTukeyWindow(out, size, alpha, periodic);
    }
    }
    return 0.0;
}

// Coherent gain (DC amplitude processing gain, Harris 1978 Eq. 11):
//   CG = (1 / N) * sum_{i=0..N-1} w[i].
// Non-finite samples are treated as zero.
template <typename T>
inline double CoherentGain(const T* window, std::size_t size) noexcept
{
    if (window == nullptr || size == 0)
        return 0.0;
    double sum = 0.0;
    for (std::size_t i = 0; i < size; ++i)
    {
        const double v = static_cast<double>(window[i]);
        if (math::IsFinite(v))
            sum += v;
    }
    return sum / static_cast<double>(size);
}

// Incoherent (power) gain: (1 / N) * sum_{i=0..N-1} w[i]^2.
template <typename T>
inline double WindowPowerGain(const T* window, std::size_t size) noexcept
{
    if (window == nullptr || size == 0)
        return 0.0;
    double sumSq = 0.0;
    for (std::size_t i = 0; i < size; ++i)
    {
        const double v = static_cast<double>(window[i]);
        if (math::IsFinite(v))
            sumSq += v * v;
    }
    return sumSq / static_cast<double>(size);
}

// Equivalent Noise Bandwidth in DFT bins (Harris 1978, Eq. 11):
//   ENBW = N * sum(w[i]^2) / (sum(w[i]))^2.
// Returns 0.0 when the window sum is zero or inputs are empty.
template <typename T>
inline double EquivalentNoiseBandwidth(const T* window, std::size_t size) noexcept
{
    if (window == nullptr || size == 0)
        return 0.0;
    double sum = 0.0;
    double sumSq = 0.0;
    for (std::size_t i = 0; i < size; ++i)
    {
        const double v = static_cast<double>(window[i]);
        if (math::IsFinite(v))
        {
            sum += v;
            sumSq += v * v;
        }
    }
    const double denom = sum * sum;
    if (!(denom > 0.0) || !math::IsFinite(denom) || !math::IsFinite(sumSq))
        return 0.0;
    return static_cast<double>(size) * sumSq / denom;
}

// Multiply `in[0..size-1]` by `window[0..size-1]` into `out[0..size-1]`.
// Aliasing `in == out` is safe.
template <typename T, typename W>
inline void ApplyWindow(const T* in, const W* window, T* out, std::size_t size) noexcept
{
    if (in == nullptr || window == nullptr || out == nullptr || size == 0)
        return;
    for (std::size_t i = 0; i < size; ++i)
        out[i] = static_cast<T>(static_cast<double>(in[i]) * static_cast<double>(window[i]));
}

// Compute Kaiser shape parameter beta from main-lobe bandwidth (in bins).
// When `heuristicOptimal` is true, applies Signalsmith Audio DSP's numerical
// bandwidth adjustment (MIT) to minimize combined peak & total sidelobe energy.
inline double KaiserBetaForBandwidth(double bandwidth, bool heuristicOptimal = false) noexcept
{
    if (!math::IsFinite(bandwidth))
        return 0.0;
    double b = bandwidth;
    if (heuristicOptimal)
    {
        const double bClamped = math::Max(b, 0.0);
        const double denom = bClamped + 3.0;
        b = bClamped + 8.0 / (denom * denom) + 0.25 * math::Max(3.0 - bClamped, 0.0);
    }
    b = math::Max(b, 2.0);
    const double alpha = math::Sqrt(math::Max(0.0, b * b * 0.25 - 1.0));
    return math::Clamp(alpha * math::kPi, 0.0, detail::kMaxKaiserBeta);
}

// Normalize a periodic window `window[0..size-1]` in-place so overlapping frames
// spaced by `hopSize` satisfy exact Constant Overlap-Add (COLA) unity sum at
// every sample offset. When `forSynthesisPair` is true, normalizes sum(w^2) == 1
// (for matched analysis+synthesis sqrt-window pairs).
// Returns false without modifying `window` if inputs are invalid, non-finite,
// or any residue sum is zero.
template <typename T>
inline bool ForcePerfectReconstruction(T* window, std::size_t size, std::size_t hopSize,
                                       bool forSynthesisPair = false) noexcept
{
    if (window == nullptr || size == 0 || hopSize == 0 || hopSize > size)
        return false;
    for (std::size_t r = 0; r < hopSize; ++r)
    {
        double acc = 0.0;
        for (std::size_t i = r; i < size; i += hopSize)
        {
            const double v = static_cast<double>(window[i]);
            if (!math::IsFinite(v))
                return false;
            acc += forSynthesisPair ? (v * v) : v;
        }
        if (!(acc > 1.0e-30) || !math::IsFinite(acc))
            return false;
    }
    for (std::size_t r = 0; r < hopSize; ++r)
    {
        double acc = 0.0;
        for (std::size_t i = r; i < size; i += hopSize)
        {
            const double v = static_cast<double>(window[i]);
            acc += forSynthesisPair ? (v * v) : v;
        }
        const double inv = 1.0 / (forSynthesisPair ? math::Sqrt(acc) : acc);
        for (std::size_t i = r; i < size; i += hopSize)
            window[i] = static_cast<T>(static_cast<double>(window[i]) * inv);
    }
    return true;
}

} // namespace protocodus::dsp::spectral
