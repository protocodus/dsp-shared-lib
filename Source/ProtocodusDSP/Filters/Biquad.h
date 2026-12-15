#pragma once

// A second-order section and R. Bristow-Johnson's cookbook designs
// ("Cookbook formulae for audio EQ biquad filter coefficients"): the
// bilinear transform of the analog prototypes, with the corner prewarped,
// so that a high- or low-pass gives |H| = Q at its corner, a peak gives
// its full gain at its centre, low and high shelves their full gain at DC
// and Nyquist respectively, and a band-pass 0 dB at its centre.
//
// Designing uses FastMath (no libm calls even at control rate);
// Process does not.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <cstddef>
#include <cstdint>
#include <limits>

namespace protocodus::dsp::filters {

namespace detail {

// Cancellation-safe, Sterbenz-exact Jury stability check for 1 + a1 z^-1 + a2 z^-2.
inline bool IsJuryStable(double a1, double a2) noexcept
{
    if (!(math::Abs(a2) < 1.0))
        return false;
    const double absA1 = math::Abs(a1);
    if (!(absA1 < 2.0))
        return false;
    if (absA1 >= 0.5)
        return a2 > absA1 - 1.0;
    return a2 > -0.5 || absA1 < 1.0 + a2;
}

#if defined(_MSC_VER)
#define PROTOCODUSDSP_BIQUAD_FORCE_INLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define PROTOCODUSDSP_BIQUAD_FORCE_INLINE __attribute__((always_inline)) inline
#else
#define PROTOCODUSDSP_BIQUAD_FORCE_INLINE inline
#endif

inline bool IsNotNaN(double x) noexcept
{
    return (math::BitsOf(x) & 0x7fffffffffffffffULL) <= 0x7ff0000000000000ULL;
}

// Cascaded TwoSum evaluation of 1 + s + a2 across the Jury triangle (s = +a1 for DC, -a1 for Nyquist).
// Branchless so fixed-shape filter banks keep vectorizing cleanly.
inline double DenomSum(double s, double a2) noexcept
{
    const double s1 = 1.0 + a2;
    const double v1 = s1 - 1.0;
    const double e1 = (1.0 - (s1 - v1)) + (a2 - v1);
    const double s2 = s1 + s;
    const double v2 = s2 - s1;
    const double e2 = (s1 - (s2 - v2)) + (s - v2);
    return s2 + (e1 + e2);
}

// 106-bit TwoSum evaluation of b0 + s + b2 (s = +b1 for DC, -b1 for Nyquist).
inline double NumSum(double b0, double s, double b2) noexcept
{
    const double sum = b0 + b2;
    const double v = sum - b0;
    const double err = (b0 - (sum - v)) + (b2 - v);
    return (sum + s) + err;
}

inline bool Unlikely(bool condition) noexcept
{
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_expect(condition, 0) != 0;
#else
    return condition;
#endif
}

} // namespace detail

// Transposed direct form II.
struct Biquad
{
    double b0 = 1.0, b1 = 0.0, b2 = 0.0, a1 = 0.0, a2 = 0.0;
    double z1 = 0.0, z2 = 0.0;

    // Preserves DF-II delay state for smooth or fixed-corner updates.
    void SetCoefficients(const Biquad& coeffs) noexcept
    {
        b0 = coeffs.b0;
        b1 = coeffs.b1;
        b2 = coeffs.b2;
        a1 = coeffs.a1;
        a2 = coeffs.a2;
    }

    // Install coefficients for a discontinuous cutoff change, remapping the
    // delay state onto the new poles' bounded natural decay (|y[n]| <= |z1|).
    // States below 1e-80 are cleared to zero so the bound holds even across
    // the 1e-100 denormal floor. Rejects coefficients that violate strict Jury
    // stability by installing a pole-free unity bypass section.
    void Retune(const Biquad& coeffs) noexcept
    {
        if (!math::IsFinite(z1) || math::Abs(z1) < 1.0e-80)
        {
            z1 = 0.0;
            z2 = 0.0;
        }
        const bool finite = math::IsFinite(coeffs.b0) && math::IsFinite(coeffs.b1) && math::IsFinite(coeffs.b2)
                            && math::IsFinite(coeffs.a1) && math::IsFinite(coeffs.a2);
        const bool stable = (coeffs.a1 == 0.0 && coeffs.a2 == 0.0)
                            || detail::IsJuryStable(coeffs.a1, coeffs.a2);
        if (!finite || !stable)
        {
            SetCoefficients({});
            z2 = 0.0;
            return;
        }
        SetCoefficients(coeffs);
        z2 = z1 == 0.0 ? 0.0 : 0.5 * a1 * z1;
    }

    double Process(double x) noexcept
    {
        const double y = b0 * x + z1;
        z1 = math::FlushDenormal((b1 * x + z2) - a1 * y);
        z2 = math::FlushDenormal(b2 * x - a2 * y);
        return y;
    }

    void FlushDenormals() noexcept
    {
        z1 = math::FlushDenormal(z1);
        z2 = math::FlushDenormal(z2);
    }

    void Clear() noexcept { z1 = z2 = 0.0; }
};

// Two biquads stepped together in Double2 (alignof 8, Rack-safe).
struct BiquadPair
{
    math::Double2 b0 = math::Double2::Splat(1.0);
    math::Double2 b1 = math::Double2::Splat(0.0);
    math::Double2 b2 = math::Double2::Splat(0.0);
    math::Double2 a1 = math::Double2::Splat(0.0);
    math::Double2 a2 = math::Double2::Splat(0.0);
    math::Double2 z1 = math::Double2::Splat(0.0);
    math::Double2 z2 = math::Double2::Splat(0.0);

    void Set(int lane, const Biquad& f) noexcept
    {
        b0.v[lane] = f.b0;
        b1.v[lane] = f.b1;
        b2.v[lane] = f.b2;
        a1.v[lane] = f.a1;
        a2.v[lane] = f.a2;
    }

    // A compact coefficient bank can load both lanes directly without
    // materialising a temporary section and its unused delays.
    void SetBoth(double b0In, double b1In, double b2In, double a1In, double a2In) noexcept
    {
        b0 = math::Double2::Splat(b0In);
        b1 = math::Double2::Splat(b1In);
        b2 = math::Double2::Splat(b2In);
        a1 = math::Double2::Splat(a1In);
        a2 = math::Double2::Splat(a2In);
    }

    void SetBoth(const Biquad& f) noexcept
    {
        SetBoth(f.b0, f.b1, f.b2, f.a1, f.a2);
    }

    void Retune(int lane, const Biquad& f) noexcept
    {
        if (lane < 0 || lane > 1)
            return;
        if (!math::IsFinite(z1.v[lane]) || math::Abs(z1.v[lane]) < 1.0e-80)
        {
            z1.v[lane] = 0.0;
            z2.v[lane] = 0.0;
        }
        const bool finite = math::IsFinite(f.b0) && math::IsFinite(f.b1) && math::IsFinite(f.b2)
                            && math::IsFinite(f.a1) && math::IsFinite(f.a2);
        const bool stable = (f.a1 == 0.0 && f.a2 == 0.0) || detail::IsJuryStable(f.a1, f.a2);
        if (!finite || !stable)
        {
            Set(lane, {});
            z2.v[lane] = 0.0;
            return;
        }
        Set(lane, f);
        z2.v[lane] = z1.v[lane] == 0.0 ? 0.0 : 0.5 * a1.v[lane] * z1.v[lane];
    }

    void RetuneBoth(const Biquad& f) noexcept
    {
        if (!math::IsFinite(z1.v[0]) || math::Abs(z1.v[0]) < 1.0e-80)
        {
            z1.v[0] = 0.0;
            z2.v[0] = 0.0;
        }
        if (!math::IsFinite(z1.v[1]) || math::Abs(z1.v[1]) < 1.0e-80)
        {
            z1.v[1] = 0.0;
            z2.v[1] = 0.0;
        }
        const bool finite = math::IsFinite(f.b0) && math::IsFinite(f.b1) && math::IsFinite(f.b2)
                            && math::IsFinite(f.a1) && math::IsFinite(f.a2);
        const bool stable = (f.a1 == 0.0 && f.a2 == 0.0) || detail::IsJuryStable(f.a1, f.a2);
        if (!finite || !stable)
        {
            SetBoth({});
            z2 = math::Double2::Splat(0.0);
            return;
        }
        SetBoth(f);
        z2.v[0] = z1.v[0] == 0.0 ? 0.0 : 0.5 * a1.v[0] * z1.v[0];
        z2.v[1] = z1.v[1] == 0.0 ? 0.0 : 0.5 * a1.v[1] * z1.v[1];
    }

    math::Double2 Process(math::Double2 x) noexcept
    {
        const math::Double2 y = Advance(x);
        FlushDenormals();
        return y;
    }

    // Some cascades have a higher state floor at their float boundaries.
    // Apply it once, after both new states have been computed.
    math::Double2 ProcessWithFloor(math::Double2 x, double floor) noexcept
    {
        const math::Double2 y = Advance(x);
        z1 = math::FlushTiny(z1, floor);
        z2 = math::FlushTiny(z2, floor);
        return y;
    }

    void FlushDenormals() noexcept
    {
        z1 = math::FlushDenormal(z1);
        z2 = math::FlushDenormal(z2);
    }

    void Clear() noexcept
    {
        z1 = math::Double2::Splat(0.0);
        z2 = math::Double2::Splat(0.0);
    }

private:
    math::Double2 Advance(math::Double2 x) noexcept
    {
        const math::Double2 y = math::MulAdd(z1, b0, x);
        z1 = math::MulSub(math::MulAdd(z2, b1, x), a1, y);
        z2 = math::MulSub(b2 * x, a2, y);
        return y;
    }
};

// Two serial double-precision transposed DF-II biquads processed together via
// a 1-sample staggered diagonal wavefront across Double2 lanes (alignof 8,
// zero added latency, safe for in-place buffers).
struct BiquadCascade2
{
    math::Double2 b0 = math::Double2::Splat(1.0);
    math::Double2 b1 = math::Double2::Splat(0.0);
    math::Double2 b2 = math::Double2::Splat(0.0);
    math::Double2 a1 = math::Double2::Splat(0.0);
    math::Double2 a2 = math::Double2::Splat(0.0);
    math::Double2 z1 = math::Double2::Splat(0.0);
    math::Double2 z2 = math::Double2::Splat(0.0);

    void Set(int stage, const Biquad& f) noexcept
    {
        if (stage < 0 || stage > 1)
            return;
        b0.v[stage] = f.b0;
        b1.v[stage] = f.b1;
        b2.v[stage] = f.b2;
        a1.v[stage] = f.a1;
        a2.v[stage] = f.a2;
    }

    void SetIdentity(int stage) noexcept { Set(stage, {}); }

    void Retune(int stage, const Biquad& f) noexcept
    {
        if (stage < 0 || stage > 1)
            return;
        if (!math::IsFinite(z1.v[stage]) || math::Abs(z1.v[stage]) < 1.0e-80)
        {
            z1.v[stage] = 0.0;
            z2.v[stage] = 0.0;
        }
        const bool finite = math::IsFinite(f.b0) && math::IsFinite(f.b1) && math::IsFinite(f.b2)
                            && math::IsFinite(f.a1) && math::IsFinite(f.a2);
        const bool stable = (f.a1 == 0.0 && f.a2 == 0.0) || detail::IsJuryStable(f.a1, f.a2);
        if (!finite || !stable)
        {
            SetIdentity(stage);
            z2.v[stage] = 0.0;
            return;
        }
        Set(stage, f);
        z2.v[stage] = z1.v[stage] == 0.0 ? 0.0 : 0.5 * a1.v[stage] * z1.v[stage];
    }

    void FlushDenormals() noexcept
    {
        z1 = math::FlushDenormal(z1);
        z2 = math::FlushDenormal(z2);
    }

    void Clear() noexcept
    {
        z1 = math::Double2::Splat(0.0);
        z2 = math::Double2::Splat(0.0);
    }

    double Process(double x) noexcept { return StepStage(1, StepStage(0, x)); }

    void ProcessBlock(const double* in, double* out, std::size_t count) noexcept
    {
        if (count == 0)
            return;
        if (count == 1)
        {
            out[0] = Process(in[0]);
            return;
        }
        double carry = StepStage(0, in[0]);
        const math::Double2 lb0 = b0;
        const math::Double2 lb1 = b1;
        const math::Double2 lb2 = b2;
        const math::Double2 la1 = a1;
        const math::Double2 la2 = a2;
        math::Double2 lz1 = z1;
        math::Double2 lz2 = z2;
        std::size_t n = 1;
        while (n < count)
        {
            const std::size_t end = (n + 32 < count) ? (n + 32) : count;
            for (; n < end; ++n)
            {
                const math::Double2 x = math::Double2::Of(in[n], carry);
                const math::Double2 y = math::MulAdd(lz1, lb0, x);
                lz1 = math::MulSub(math::MulAdd(lz2, lb1, x), la1, y);
                lz2 = math::MulSub(lb2 * x, la2, y);
                out[n - 1] = y.v[1];
                carry = y.v[0];
            }
            lz1 = math::FlushDenormal(lz1);
            lz2 = math::FlushDenormal(lz2);
        }
        z1 = lz1;
        z2 = lz2;
        out[count - 1] = StepStage(1, carry);
    }

private:
    double StepStage(int stage, double x) noexcept
    {
        const double y = b0.v[stage] * x + z1.v[stage];
        z1.v[stage] = math::FlushDenormal((b1.v[stage] * x + z2.v[stage]) - a1.v[stage] * y);
        z2.v[stage] = math::FlushDenormal(b2.v[stage] * x - a2.v[stage] * y);
        return y;
    }
};

// Four serial single-precision transposed DF-II biquads processed together via
// a 1-sample staggered diagonal wavefront across Float4 lanes (alignof 4,
// zero added latency, safe for in-place buffers).
struct BiquadCascade4
{
    math::Float4 b0 = math::Float4::Splat(1.0f);
    math::Float4 b1 = math::Float4::Splat(0.0f);
    math::Float4 b2 = math::Float4::Splat(0.0f);
    math::Float4 a1 = math::Float4::Splat(0.0f);
    math::Float4 a2 = math::Float4::Splat(0.0f);
    math::Float4 z1 = math::Float4::Splat(0.0f);
    math::Float4 z2 = math::Float4::Splat(0.0f);

    void Set(int stage, const Biquad& f) noexcept
    {
        if (stage < 0 || stage > 3)
            return;
        b0.v[stage] = static_cast<float>(f.b0);
        b1.v[stage] = static_cast<float>(f.b1);
        b2.v[stage] = static_cast<float>(f.b2);
        a1.v[stage] = static_cast<float>(f.a1);
        a2.v[stage] = static_cast<float>(f.a2);
    }

    void SetIdentity(int stage) noexcept { Set(stage, {}); }

    void Retune(int stage, const Biquad& f) noexcept
    {
        if (stage < 0 || stage > 3)
            return;
        if (!math::IsFinite(z1.v[stage]) || math::Abs(z1.v[stage]) < 1.0e-20f)
        {
            z1.v[stage] = 0.0f;
            z2.v[stage] = 0.0f;
        }
        const float b0f = static_cast<float>(f.b0);
        const float b1f = static_cast<float>(f.b1);
        const float b2f = static_cast<float>(f.b2);
        const float a1f = static_cast<float>(f.a1);
        const float a2f = static_cast<float>(f.a2);
        const bool finite = math::IsFinite(b0f) && math::IsFinite(b1f) && math::IsFinite(b2f)
                            && math::IsFinite(a1f) && math::IsFinite(a2f);
        const bool stable = (a1f == 0.0f && a2f == 0.0f)
                            || detail::IsJuryStable(static_cast<double>(a1f), static_cast<double>(a2f));
        if (!finite || !stable)
        {
            SetIdentity(stage);
            z2.v[stage] = 0.0f;
            return;
        }
        b0.v[stage] = b0f;
        b1.v[stage] = b1f;
        b2.v[stage] = b2f;
        a1.v[stage] = a1f;
        a2.v[stage] = a2f;
        z2.v[stage] = z1.v[stage] == 0.0f ? 0.0f : 0.5f * a1f * z1.v[stage];
    }

    void FlushDenormals() noexcept
    {
        z1 = math::FlushDenormal(z1);
        z2 = math::FlushDenormal(z2);
    }

    void Clear() noexcept
    {
        z1 = math::Float4::Splat(0.0f);
        z2 = math::Float4::Splat(0.0f);
    }

    float Process(float x) noexcept { return StepStage(3, StepStage(2, StepStage(1, StepStage(0, x)))); }

    void ProcessBlock(const float* in, float* out, std::size_t count) noexcept
    {
        if (count < 4)
        {
            for (std::size_t n = 0; n < count; ++n)
                out[n] = Process(in[n]);
            return;
        }
        float t0 = StepStage(0, in[0]);
        float t1 = StepStage(1, t0);
        t0 = StepStage(0, in[1]);
        float t2 = StepStage(2, t1);
        t1 = StepStage(1, t0);
        t0 = StepStage(0, in[2]);

        const math::Float4 lb0 = b0;
        const math::Float4 lb1 = b1;
        const math::Float4 lb2 = b2;
        const math::Float4 la1 = a1;
        const math::Float4 la2 = a2;
        math::Float4 lz1 = z1;
        math::Float4 lz2 = z2;
        math::Float4 prevY = math::Float4::Of(t0, t1, t2, 0.0f);

        std::size_t n = 3;
        while (n < count)
        {
            const std::size_t end = (n + 16 < count) ? (n + 16) : count;
            for (; n < end; ++n)
            {
                math::Float4 x;
#if defined(PROTOCODUSDSP_VECTOR_LANES) && defined(__clang__)
                const math::Float4 inSplat = math::Float4::Splat(in[n]);
                x.v = __builtin_shufflevector(prevY.v, inSplat.v, 4, 0, 1, 2);
#else
                x = math::Float4::Of(in[n], prevY.v[0], prevY.v[1], prevY.v[2]);
#endif
                const math::Float4 y = math::MulAdd(lz1, lb0, x);
                lz1 = math::MulSub(math::MulAdd(lz2, lb1, x), la1, y);
                lz2 = math::MulSub(lb2 * x, la2, y);
                out[n - 3] = y.v[3];
                prevY = y;
            }
            lz1 = math::FlushDenormal(lz1);
            lz2 = math::FlushDenormal(lz2);
        }

        z1 = lz1;
        z2 = lz2;
        t0 = prevY.v[0];
        t1 = prevY.v[1];
        t2 = prevY.v[2];
        out[count - 3] = StepStage(3, t2);
        t2 = StepStage(2, t1);
        out[count - 2] = StepStage(3, t2);
        t1 = StepStage(1, t0);
        t2 = StepStage(2, t1);
        out[count - 1] = StepStage(3, t2);
    }

private:
    float StepStage(int stage, float x) noexcept
    {
        const float y = b0.v[stage] * x + z1.v[stage];
        z1.v[stage] = math::FlushDenormal((b1.v[stage] * x + z2.v[stage]) - a1.v[stage] * y);
        z2.v[stage] = math::FlushDenormal(b2.v[stage] * x - a2.v[stage] * y);
        return y;
    }
};

enum class Shape
{
    HighPass,
    LowPass,
    Peak,               // its gain at the centre, Q its width
    HighShelf,          // its gain above the corner, Q its slope
    BandPass,           // 0 dB at the centre
    LowShelf,           // its gain below the corner, Q its slope
    BandPassConstSkirt, // constant skirt gain, Q at the centre
};

// One section as a design: what a fitted curve is written as.
struct Section
{
    Shape shape = Shape::Peak;
    double hertz = 1000.0, q = 0.7071067811865476, decibels = 0.0;
};

namespace detail {

inline void HalfAngleCorner(double hertz, double q, double sampleRate, double& sinHalfSq, double& cosHalfSq,
                            double& cosine, double& alpha) noexcept
{
    const double clampedHz = hertz > 0.45 * sampleRate ? 0.45 * sampleRate : hertz;
    const double ratio = clampedHz / sampleRate;
    const double halfW = math::kPi * ratio;
    double s, c;
    math::SinCos(halfW, s, c);
    sinHalfSq = s * s;
    cosHalfSq = c * c;
    cosine = ratio == 0.25 ? 0.0 : (ratio <= 0.25 ? (1.0 - 2.0 * sinHalfSq) : (2.0 * cosHalfSq - 1.0));
    const double sc = s * c;
    alpha = q < 1.0e-300 * sc ? std::numeric_limits<double>::infinity() : (sc / q);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((cold, noinline))
#endif
inline Biquad DesignPeakExtreme(double hertz, double q, double amplitudeSqrt, double sampleRate) noexcept
{
    if (!IsNotNaN(hertz) || !IsNotNaN(q) || !IsNotNaN(sampleRate) || !IsNotNaN(amplitudeSqrt)
        || !(hertz > 0.0 && sampleRate > 0.0 && math::IsFinite(sampleRate) && q > 0.0))
        return {};
    const double a = amplitudeSqrt > 0.0 ? math::Min(amplitudeSqrt, 1.0e150) : 0.0;
    if (a == 0.0)
        return {0.0, 0.0, 0.0, 0.0, 0.0};
    double s2, c2, cosW, alpha;
    HalfAngleCorner(hertz, q, sampleRate, s2, c2, cosW, alpha);
    Biquad f;
    if (!math::IsFinite(alpha))
    {
        const double gain = a == 1.0 ? 1.0 : a * a;
        f = {gain, 0.0, -gain, 0.0, -1.0};
    }
    else if (alpha >= a)
    {
        const double k = a / alpha;
        const double inv = 1.0 / (k + 1.0);
        const double gain = a * a;
        f.b0 = a == 1.0 ? 1.0 : (k + gain) * inv;
        f.b1 = -2.0 * cosW * k * inv;
        f.b2 = (k - gain) * inv;
        f.a1 = f.b1;
        f.a2 = (k - 1.0) * inv;
    }
    else
    {
        const double t = alpha / a;
        const double inv = 1.0 / (1.0 + t);
        const double alphaA = alpha * a;
        f.b0 = a == 1.0 ? 1.0 : (1.0 + alphaA) * inv;
        f.b1 = -2.0 * cosW * inv;
        f.b2 = (1.0 - alphaA) * inv;
        f.a1 = f.b1;
        f.a2 = (1.0 - t) * inv;
    }
    if (math::IsFinite(f.a1) && math::IsFinite(f.a2) && IsJuryStable(f.a1, f.a2))
    {
        if (a == 1.0)
            return f;
        const double dDc = DenomSum(f.a1, f.a2);
        const double dNyq = DenomSum(-f.a1, f.a2);
        const double bDc = NumSum(f.b0, f.b1, f.b2);
        const double bNyq = NumSum(f.b0, -f.b1, f.b2);
        if (dDc > 0.0 && dNyq > 0.0
            && math::Abs(bDc - dDc) <= 1.0e-3 * dDc
            && math::Abs(bNyq - dNyq) <= 1.0e-3 * dNyq)
            return f;
    }
    const double gScale = a > 1.0 ? (a * a) : 1.0;
    const double minMargin = math::Min(math::Max(2.0e-12, 1.6e-13 * gScale), 0.25);
    const double denomScale = math::Max(1.0e-4, 1.0 - math::Abs(cosW));
    const double minOnePlusA2 = math::Min(minMargin / denomScale, 0.5);
    const bool polesWellInside = math::IsFinite(f.a2)
                              && f.a2 > -1.0 + minOnePlusA2
                              && f.a2 < 1.0 - 1.0e-11;
    const bool tinyAlphaGain = math::IsFinite(alpha)
                            && (a >= 1.0 ? (alpha <= 1.0e-6 / a) : (alpha <= 1.0e-6 * a));
    if (polesWellInside)
    {
        const double maxAbsA1 = math::Max(0.0, (1.0 + f.a2) - minMargin);
        if (math::Abs(f.a1) > maxAbsA1)
            f.a1 = math::Copysign(maxAbsA1, f.a1);
    }
    else if (s2 < 1.0e-12
             && (!math::IsFinite(alpha) || tinyAlphaGain)
             && (!math::IsFinite(f.a2) || f.a2 >= 1.0 - 1.0e-11))
    {
        return {};
    }
    else
    {
        if (!math::IsFinite(alpha) || alpha > a)
        {
            const double k = math::Min(math::Max(1.0e-12, 0.5 * minOnePlusA2), 0.25);
            const double inv = 1.0 / (1.0 + k);
            f.a1 = -2.0 * cosW * k * inv;
            f.a2 = (k - 1.0) * inv;
        }
        else
        {
            constexpr double t = 1.0e-11;
            constexpr double inv = 1.0 / (1.0 + t);
            f.a1 = -2.0 * cosW * inv;
            f.a2 = (1.0 - t) * inv;
        }
        const double maxAbsA1 = math::Max(0.0, (1.0 + f.a2) - math::Min(minMargin, 0.25 * (1.0 + f.a2)));
        if (!IsJuryStable(f.a1, f.a2) || math::Abs(f.a1) > maxAbsA1)
            f.a1 = math::Copysign(maxAbsA1, f.a1);
    }
    if (a == 1.0)
    {
        f.b0 = 1.0;
        f.b1 = f.a1;
        f.b2 = f.a2;
    }
    else
    {
        const double halfSum = 0.5 * (1.0 + f.a2);
        const double halfDiff = ((0.5 * (1.0 - f.a2)) * a) * a;
        f.b0 = halfSum + halfDiff;
        f.b1 = f.a1;
        f.b2 = halfSum - halfDiff;
        const double dSum = 1.0 + f.a2;
        const double rem = dSum - (f.b0 + f.b2);
        if (math::Abs(f.b2) <= math::Abs(f.b0))
            f.b2 += rem;
        else
            f.b0 += rem;
    }
    return f;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((cold, noinline))
#endif
inline Biquad DesignShelfExtreme(Shape shape, double hertz, double q, double amplitudeSqrt, double sampleRate) noexcept
{
    const bool low = shape == Shape::LowShelf;
    const double a = (IsNotNaN(amplitudeSqrt) && amplitudeSqrt > 0.0) ? math::Min(amplitudeSqrt, 1.0e150) : 0.0;
    if (!IsNotNaN(hertz) || !IsNotNaN(q) || !IsNotNaN(sampleRate)
        || !(hertz > 0.0 && sampleRate > 0.0 && math::IsFinite(sampleRate) && q > 0.0))
        return {low ? 1.0 : a * a, 0.0, 0.0, 0.0, 0.0};
    if (a == 0.0)
        return {0.0, 0.0, 0.0, 0.0, 0.0};
    double s2, c2, cosW, alpha;
    HalfAngleCorner(hertz, q, sampleRate, s2, c2, cosW, alpha);
    const double p = low ? c2 : s2;
    const double t = low ? s2 : c2;
    const double u = a * p;
    const double v = t;
    const double sign = low ? 1.0 : -1.0;
    const double twoSqrtA = 2.0 * math::Sqrt(a);
    const double r = (!math::IsFinite(alpha) || alpha > 1.0e300 / math::Max(twoSqrtA, 1.0))
        ? std::numeric_limits<double>::infinity()
        : twoSqrtA * alpha;
    const double base = 2.0 * (u + v);
    const double a0 = base + r;
    const double a0SafeFloor = 1.0e-290 * math::Max(1.0, a);
    Biquad f;
    bool builtFinite = false;
    if (!math::IsFinite(r) || !math::IsFinite(a0) || !(a0 >= a0SafeFloor))
    {
        if (a0 == 0.0)
            return {low ? 1.0 : a * a, 0.0, 0.0, 0.0, 0.0};
    }
    else
    {
        const double numCommon = 2.0 * (p + a * t);
        const double numMid = -4.0 * (p - a * t);
        if (a0 < 1.0)
        {
            const double aOverA0 = a / a0;
            f.b0 = a == 1.0 ? 1.0 : aOverA0 * (numCommon + r);
            f.b1 = sign * aOverA0 * numMid;
            f.b2 = aOverA0 * (numCommon - r);
            // Direct division avoids reciprocal overflow when a0 is small.
            f.a1 = (sign * 4.0 * (v - u)) / a0;
            f.a2 = (base - r) / a0;
        }
        else
        {
            const double invA0 = 1.0 / a0;
            f.b0 = a == 1.0 ? 1.0 : ((numCommon + r) * invA0) * a;
            f.b1 = sign * (numMid * invA0) * a;
            f.b2 = ((numCommon - r) * invA0) * a;
            f.a1 = sign * 4.0 * (v - u) * invA0;
            f.a2 = (base - r) * invA0;
        }
        builtFinite = math::IsFinite(f.b0) && math::IsFinite(f.b1) && math::IsFinite(f.b2)
                   && math::IsFinite(f.a1) && math::IsFinite(f.a2);
    }
    bool polesOk = builtFinite && IsJuryStable(f.a1, f.a2);
    if (polesOk)
    {
        const double dp = DenomSum(f.a1, f.a2);
        const double dm = DenomSum(-f.a1, f.a2);
        const double dPass0 = low ? dm : dp;
        const double dStop0 = low ? dp : dm;
        const double bMag = math::Max(1.0, math::Max(math::Abs(f.b0), math::Abs(f.b2)));
        const double dPassMin = math::Min(1.0e-12 * bMag, 0.1);
        const double dStopMin = math::Min(1.0e-12 * bMag / math::Max(a * a, 1.0), 0.1);
        const double zetaMin = 0.995 * (0.5 / math::Max(q, 0.5));
        polesOk = dp > 0.0 && dm > 0.0
               && dPass0 >= dPassMin && dStop0 >= dStopMin
               && (1.0 - f.a2) >= zetaMin * math::Sqrt(dp * dm);
    }
    bool repaired = false;
    if (!polesOk)
    {
        repaired = true;
        const double mx = math::Max(u, v);
        if (!(mx > 0.0 && math::IsFinite(mx)))
        {
            f.a1 = 0.0;
            f.a2 = -(1.0 - 1.0e-11);
        }
        else
        {
            const double un = u / mx;
            const double vn = v / mx;
            double us = math::Max(un, 1.0e-13);
            double vs = math::Max(vn, 1.0e-13);
            const double rOrig = (!math::IsFinite(r) || mx < 1.0e-300 * r)
                ? std::numeric_limits<double>::infinity()
                : (r / mx);
            const double rFloor = (2.0 / math::Max(q, 0.5)) * math::Sqrt(us * vs);
            const double rTarget = rOrig > rFloor ? rOrig : rFloor;
            const double base0 = 2.0 * (us + vs);
            const double bScale = math::Max(1.0, a);
            const double rMin = 1.0e-11 * base0;
            const double rMax = math::Max(1.0, 1.0e10 / bScale) * base0;
            double rS = (!math::IsFinite(rTarget) || rTarget > rMax) ? rMax : (rTarget < rMin ? rMin : rTarget);
            const double passScale = math::Max(1.0, a * a);
            const double stopScale = math::Max(1.0, a);
            const double termPassMin = math::Min(1.0e-12 * passScale * (2.0 + rS), 0.1);
            const double termStopMin = math::Min(1.0e-12 * stopScale * (2.0 + rS), 0.1);
            us = math::Max(un, termPassMin);
            vs = math::Max(vn, termStopMin);
            const double rFloor2 = (2.0 / math::Max(q, 0.5)) * math::Sqrt(us * vs);
            if (rFloor2 > rS)
                rS = rFloor2;
            const double baseS = 2.0 * (us + vs);
            const double a0S = baseS + rS;
            f.a1 = (sign * 4.0 * (vs - us)) / a0S;
            f.a2 = (baseS - rS) / a0S;
        }
    }
    if (a == 1.0 && repaired)
    {
        f.b0 = 1.0;
        f.b1 = f.a1;
        f.b2 = f.a2;
        return f;
    }
    const double dPass = low ? DenomSum(-f.a1, f.a2) : DenomSum(f.a1, f.a2);
    const double dStop = low ? DenomSum(f.a1, f.a2) : DenomSum(-f.a1, f.a2);
    const double targetStop = (dStop * a) * a;
    bool needRebuild = repaired;
    if (!needRebuild && a != 1.0)
    {
        const double bPass = low ? NumSum(f.b0, -f.b1, f.b2) : NumSum(f.b0, f.b1, f.b2);
        const double bStop = low ? NumSum(f.b0, f.b1, f.b2) : NumSum(f.b0, -f.b1, f.b2);
        const bool passBad = math::Abs(bPass - dPass) > 1.0e-6 * dPass;
        const bool stopBad = math::Abs(bStop - targetStop) > 1.0e-6 * targetStop;
        needRebuild = passBad || stopBad;
    }
    if (a != 1.0 && needRebuild)
    {
        const double stopHalf = ((0.25 * dStop) * a) * a;
        const double passHalf = 0.25 * dPass;
        const double halfSum = passHalf + stopHalf;
        const double halfDiff = (0.5 * a) * (1.0 - f.a2);
        f.b0 = halfSum + halfDiff;
        f.b1 = sign * 2.0 * (stopHalf - passHalf);
        f.b2 = halfSum - halfDiff;
        for (int iter = 0; iter < 2; ++iter)
        {
            const double curPass = low ? NumSum(f.b0, -f.b1, f.b2) : NumSum(f.b0, f.b1, f.b2);
            const double curStop = low ? NumSum(f.b0, f.b1, f.b2) : NumSum(f.b0, -f.b1, f.b2);
            const double ePass = dPass - curPass;
            const double eStop = targetStop - curStop;
            if (math::Abs(ePass) <= 1.0e-6 * dPass && math::Abs(eStop) <= 1.0e-6 * targetStop)
                break;
            const double db02 = 0.25 * (ePass + eStop);
            const double db1 = sign * 0.5 * (eStop - ePass);
            f.b0 += db02;
            f.b2 += db02;
            f.b1 += db1;
        }
    }
    return f;
}

// Estrin sin(pi*t) and cos(pi*t) folded to t in [0, 0.25] for ratio in [0, 0.45]:
// sub-ULP accuracy, no range reduction, auto-vectorizes cleanly in fixed-shape banks.
inline void SinCosPiRatioFast(double ratio, double& s2, double& c2, double& sc, double& cosW) noexcept
{
    const bool flip = ratio > 0.25;
    const double t = flip ? (0.5 - ratio) : ratio;
    const double r = math::kPi * t;
    const double z = r * r;
    const double z2 = z * z;
    const double s01 = -1.66666666666666324348e-01 + z * 8.33333333332248946124e-03;
    const double s23 = -1.98412698298579493134e-04 + z * 2.75573137070700676789e-06;
    const double s45 = -2.50507602534068634195e-08 + z * 1.58969099521155010221e-10;
    const double sr = r + (r * z) * (s01 + z2 * (s23 + z2 * s45));
    const double c01 = 4.16666666666666019037e-02 + z * -1.38888888888741095749e-03;
    const double c23 = 2.48015872894767294178e-05 + z * -2.75573143513906633035e-07;
    const double c45 = 2.08757232129817482790e-09 + z * -1.13596475577881948265e-11;
    const double cr = (1.0 - 0.5 * z) + z2 * (c01 + z2 * (c23 + z2 * c45));
    const double sr2 = sr * sr;
    const double cr2 = 1.0 - sr2;
    s2 = flip ? cr2 : sr2;
    c2 = flip ? sr2 : cr2;
    sc = sr * cr;
    const double cosRaw = 1.0 - 2.0 * sr2;
    cosW = ratio == 0.25 ? 0.0 : (flip ? -cosRaw : cosRaw);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((cold, noinline))
#endif
inline Biquad DesignExtreme(Shape shape, double hertz, double q, double decibels, double sampleRate) noexcept
{
    double amplitudeSqrt = math::detail::kNaN;
    if (IsNotNaN(decibels))
    {
        if (decibels <= -12000.0)
            amplitudeSqrt = 0.0;
        else if (decibels >= 6000.0)
            amplitudeSqrt = 1.0e150;
        else
            amplitudeSqrt = math::DecibelsToGain(decibels * 0.5);
    }
    if (shape == Shape::Peak)
        return DesignPeakExtreme(hertz, q, amplitudeSqrt, sampleRate);
    return DesignShelfExtreme(shape, hertz, q, amplitudeSqrt, sampleRate);
}

inline std::uint32_t PositiveFiniteBit(double x) noexcept
{
    return (math::BitsOf(x) - 1ULL) < 0x7fefffffffffffffULL ? 1u : 0u;
}

inline double DenomSumFast(double s, double a2) noexcept
{
    return a2 <= -0.5 ? ((1.0 + a2) + s) : ((1.0 + s) + a2);
}

template <Shape S>
PROTOCODUSDSP_BIQUAD_FORCE_INLINE Biquad DesignFilter(double hertz, double q, double sampleRate) noexcept
{
    const bool valid = (PositiveFiniteBit(hertz) & PositiveFiniteBit(sampleRate) & PositiveFiniteBit(q)) != 0u;
    const double hzClean = valid ? hertz : 1.0;
    const double safeSr = valid ? sampleRate : 1.0;
    const double qClean = valid ? q : 1.0;
    const double clampedHz = hzClean > 0.45 * safeSr ? 0.45 * safeSr : hzClean;
    const double ratio = clampedHz / safeSr;
    const double invQ = 1.0 / math::Max(qClean, 1.0e-300);
    double s2 = 0.0, c2 = 1.0, sc = 0.0, cosW = 1.0;
    SinCosPiRatioFast(ratio, s2, c2, sc, cosW);
    const double invA0 = 1.0 / (1.0 + sc * invQ);
    const double a2Raw = 2.0 * invA0 - 1.0;
    // Clamp damping only when raw poles actually reach +-1 (a2 >= 1.0 or a2 <= -1.0).
    const bool a2Bad = !(math::Abs(a2Raw) < 1.0);
    constexpr double kInvFloor = 1.0 / (1.0 + 1.0e-11);
    constexpr double kInvCeil = 1.0 / (1.0 + 1.0e11);
    const double inv = a2Bad ? (a2Raw < 0.0 ? kInvCeil : kInvFloor) : invA0;
    double a1 = -2.0 * cosW * inv;
    double a2 = 2.0 * inv - 1.0;

    const double dMin = DenomSumFast(-math::Abs(a1), a2);
    const bool marginBad = !(dMin > 0.0);
    const bool nudge = marginBad & (a2 < 1.0 - 1.0e-6) & (a2 > -1.0);
    const double eps = math::Min(1.0e-14, 0.25 * (1.0 + a2));
    a1 = nudge ? math::Copysign(math::Max(0.0, (1.0 + a2) - eps), a1) : a1;
    const bool alive = valid & ((!marginBad) | nudge);
    a1 = alive ? a1 : 0.0;
    a2 = alive ? a2 : 0.0;

    Biquad f;
    f.a1 = a1;
    f.a2 = a2;
    const bool poleMoved = a2Bad | nudge;
    if constexpr (S == Shape::LowPass)
    {
        const double b0 = alive ? ((poleMoved | (dMin < 1.0e-10)) ? 0.25 * DenomSumFast(a1, a2) : s2 * inv) : 0.0;
        f.b0 = b0;
        f.b1 = 2.0 * b0;
        f.b2 = b0;
    }
    else if constexpr (S == Shape::HighPass)
    {
        const double b0 = alive ? ((poleMoved | (dMin < 1.0e-10)) ? 0.25 * DenomSumFast(-a1, a2) : c2 * inv) : 1.0;
        f.b0 = b0;
        f.b1 = alive ? (-2.0 * b0) : 0.0;
        f.b2 = alive ? b0 : 0.0;
    }
    else if constexpr (S == Shape::BandPassConstSkirt)
    {
        const double b0 = alive ? (poleMoved ? math::Min(0.5, qClean * 0.5 * (1.0 - a2)) : sc * inv) : 0.0;
        f.b0 = b0;
        f.b1 = 0.0;
        f.b2 = -b0;
    }
    else // BandPass
    {
        const double b0 = alive ? (0.5 * (1.0 - a2)) : 0.0;
        f.b0 = b0;
        f.b1 = 0.0;
        f.b2 = -b0;
    }
    return f;
}

inline Biquad DesignPeak(double hertz, double q, double decibels, double sampleRate) noexcept
{
    if (decibels == 0.0)
        return {};
    const std::uint64_t srRaw = math::BitsOf(sampleRate) >> 52;
    const std::uint64_t hzRaw = math::BitsOf(hertz) >> 52;
    const std::uint64_t srExp = srRaw - (1023u - 20u);
    const std::uint64_t rExp = (hzRaw - srRaw) + 14u;
    const std::uint64_t qExp = (math::BitsOf(q) >> 52) - (1023u - 13u);
    const std::uint64_t dbAbs = math::BitsOf(decibels) & 0x7fffffffffffffffULL;
    const std::uint32_t bad = static_cast<std::uint32_t>(rExp >= 40u)
                            | static_cast<std::uint32_t>(qExp >= 26u)
                            | static_cast<std::uint32_t>(srExp >= 50u)
                            | static_cast<std::uint32_t>(dbAbs > 0x4064000000000000ULL);
    if (Unlikely(bad != 0u))
        return DesignExtreme(Shape::Peak, hertz, q, decibels, sampleRate);
    const double ratio = math::Min(hertz / sampleRate, 0.45);
    const double invQ = 1.0 / q;
    const double a = math::Exp2(decibels * 0.08304820237218405870); // log2(10) / 40
    double s2 = 0.0, c2 = 1.0, sc = 0.0, c = 1.0;
    SinCosPiRatioFast(ratio, s2, c2, sc, c);
    const double alpha = sc * invQ;
    const double invA0 = 1.0 / (1.0 + alpha / a);
    Biquad f;
    f.b0 = (1.0 + alpha * a) * invA0;
    f.b1 = -2.0 * c * invA0;
    f.b2 = (1.0 - alpha * a) * invA0;
    f.a1 = f.b1;
    f.a2 = (1.0 - alpha / a) * invA0;
    return f;
}

template <Shape S>
inline Biquad DesignShelf(double hertz, double q, double decibels, double sampleRate) noexcept
{
    if (decibels == 0.0)
        return {};
    const std::uint64_t srRaw = math::BitsOf(sampleRate) >> 52;
    const std::uint64_t hzRaw = math::BitsOf(hertz) >> 52;
    const std::uint64_t srExp = srRaw - (1023u - 20u);
    const std::uint64_t rExp = (hzRaw - srRaw) + 14u;
    const std::uint64_t qExp = (math::BitsOf(q) >> 52) - (1023u - 13u);
    const std::uint64_t dbAbs = math::BitsOf(decibels) & 0x7fffffffffffffffULL;
    const std::uint32_t bad = static_cast<std::uint32_t>(rExp >= 40u)
                            | static_cast<std::uint32_t>(qExp >= 26u)
                            | static_cast<std::uint32_t>(srExp >= 50u)
                            | static_cast<std::uint32_t>(dbAbs > 0x4064000000000000ULL);
    if (Unlikely(bad != 0u))
        return DesignExtreme(S, hertz, q, decibels, sampleRate);
    const double ratio = math::Min(hertz / sampleRate, 0.45);
    const double invQ = 1.0 / q;
    const double sqrtA = math::Exp2(decibels * 0.04152410118609202935); // log2(10) / 80
    const double a = sqrtA * sqrtA;
    double s2 = 0.0, c2 = 1.0, sc = 0.0, c = 1.0;
    SinCosPiRatioFast(ratio, s2, c2, sc, c);
    const double r = 2.0 * sqrtA * sc * invQ;
    const double sum = a + 1.0;
    const double diff = S == Shape::LowShelf ? 1.0 - a : a - 1.0;
    const double invA0 = 1.0 / (sum - diff * c + r);
    Biquad f;
    f.b0 = a * (sum + diff * c + r) * invA0;
    f.b1 = -2.0 * a * (diff + sum * c) * invA0;
    f.b2 = a * (sum + diff * c - r) * invA0;
    f.a1 = 2.0 * (diff - sum * c) * invA0;
    f.a2 = (sum - diff * c - r) * invA0;
    return f;
}

} // namespace detail

// A = 10^(dB/40). At unity the numerator matches the denominator, so
// a running peak's delay state can decay at its designed frequency and Q.
inline Biquad DesignPeakFromAmplitude(double hertz, double q, double amplitudeSqrt, double sampleRate) noexcept
{
    const double a = amplitudeSqrt;
    const std::uint64_t srRaw = math::BitsOf(sampleRate) >> 52;
    const std::uint64_t hzRaw = math::BitsOf(hertz) >> 52;
    const std::uint64_t srExp = srRaw - (1023u - 20u);
    const std::uint64_t rExp = (hzRaw - srRaw) + 14u;
    const std::uint64_t qExp = (math::BitsOf(q) >> 52) - (1023u - 13u);
    const std::uint64_t aExp = (math::BitsOf(a) >> 52) - (1023u - 13u);
    const std::uint32_t bad = static_cast<std::uint32_t>(rExp >= 40u)
                            | static_cast<std::uint32_t>(qExp >= 26u)
                            | static_cast<std::uint32_t>(aExp >= 26u)
                            | static_cast<std::uint32_t>(srExp >= 50u);
    if (detail::Unlikely(bad != 0u))
        return detail::DesignPeakExtreme(hertz, q, amplitudeSqrt, sampleRate);
    const double ratio = math::Min(hertz / sampleRate, 0.45);
    const double invQ = 1.0 / q;
    double s2 = 0.0, c2 = 1.0, sc = 0.0, c = 1.0;
    detail::SinCosPiRatioFast(ratio, s2, c2, sc, c);
    const double alpha = sc * invQ;
    const double invA0 = 1.0 / (1.0 + alpha / a);
    Biquad f;
    f.b0 = a == 1.0 ? 1.0 : (1.0 + alpha * a) * invA0;
    f.b1 = -2.0 * c * invA0;
    f.b2 = (1.0 - alpha * a) * invA0;
    f.a1 = f.b1;
    f.a2 = (1.0 - alpha / a) * invA0;
    return f;
}

// LowShelf or HighShelf with A = 10^(dB/40). At unity, the poles still
// govern the decay of the delay state carried over from a running shelf.
inline Biquad DesignShelfFromAmplitude(Shape shape, double hertz, double q, double amplitudeSqrt,
                                      double sampleRate) noexcept
{
    const double a = amplitudeSqrt;
    const std::uint64_t srRaw = math::BitsOf(sampleRate) >> 52;
    const std::uint64_t hzRaw = math::BitsOf(hertz) >> 52;
    const std::uint64_t srExp = srRaw - (1023u - 20u);
    const std::uint64_t rExp = (hzRaw - srRaw) + 14u;
    const std::uint64_t qExp = (math::BitsOf(q) >> 52) - (1023u - 13u);
    const std::uint64_t aExp = (math::BitsOf(a) >> 52) - (1023u - 13u);
    const std::uint32_t bad = static_cast<std::uint32_t>(rExp >= 40u)
                            | static_cast<std::uint32_t>(qExp >= 26u)
                            | static_cast<std::uint32_t>(aExp >= 26u)
                            | static_cast<std::uint32_t>(srExp >= 50u);
    if (detail::Unlikely(bad != 0u))
        return detail::DesignShelfExtreme(shape, hertz, q, amplitudeSqrt, sampleRate);
    const double ratio = math::Min(hertz / sampleRate, 0.45);
    const double invQ = 1.0 / q;
    double s2 = 0.0, c2 = 1.0, sc = 0.0, c = 1.0;
    detail::SinCosPiRatioFast(ratio, s2, c2, sc, c);
    const double r = 2.0 * math::Sqrt(a) * (sc * invQ);
    const double sum = a + 1.0;
    const double difference = shape == Shape::LowShelf ? 1.0 - a : a - 1.0;
    const double invA0 = 1.0 / (sum - difference * c + r);
    Biquad f;
    f.b0 = a == 1.0 ? 1.0 : a * (sum + difference * c + r) * invA0;
    f.b1 = -2.0 * a * (difference + sum * c) * invA0;
    f.b2 = a * (sum + difference * c - r) * invA0;
    f.a1 = 2.0 * (difference - sum * c) * invA0;
    f.a2 = (sum - difference * c - r) * invA0;
    return f;
}

PROTOCODUSDSP_BIQUAD_FORCE_INLINE Biquad Design(Shape shape, double hertz, double q, double decibels, double sampleRate) noexcept
{
    switch (shape)
    {
    case Shape::HighPass:           return detail::DesignFilter<Shape::HighPass>(hertz, q, sampleRate);
    case Shape::LowPass:            return detail::DesignFilter<Shape::LowPass>(hertz, q, sampleRate);
    case Shape::Peak:               return detail::DesignPeak(hertz, q, decibels, sampleRate);
    case Shape::HighShelf:          return detail::DesignShelf<Shape::HighShelf>(hertz, q, decibels, sampleRate);
    case Shape::LowShelf:           return detail::DesignShelf<Shape::LowShelf>(hertz, q, decibels, sampleRate);
    case Shape::BandPassConstSkirt: return detail::DesignFilter<Shape::BandPassConstSkirt>(hertz, q, sampleRate);
    default:                        return detail::DesignFilter<Shape::BandPass>(hertz, q, sampleRate);
    }
}

// Bilinear-prewarped constant-peak modal resonator biquad: |H(hertz)| = peakGain,
// zero at DC and Nyquist, with poles matching Shape::BandPass at (hertz, q).
inline Biquad DesignResonator(double hertz, double q, double peakGain, double sampleRate) noexcept
{
    Biquad f = detail::DesignFilter<Shape::BandPass>(hertz, q, sampleRate);
    const double g = detail::IsNotNaN(peakGain) && math::IsFinite(peakGain) ? peakGain : 0.0;
    f.b0 *= g;
    f.b2 = -f.b0;
    return f;
}

inline Biquad Design(const Section& s, double sampleRate) noexcept
{
    return Design(s.shape, s.hertz, s.q, s.decibels, sampleRate);
}

#undef PROTOCODUSDSP_BIQUAD_FORCE_INLINE

} // namespace protocodus::dsp::filters
