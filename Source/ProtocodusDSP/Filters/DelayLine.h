#pragma once

// Fixed-storage power-of-two delay line with fractional-delay polynomial
// interpolators (linear, cubic Hermite, cubic B-spline, and 3rd/5th/7th-order
// Lagrange), packed Double2 interpolation, Kaiser-windowed sinc
// table (KaiserSincTable<Taps, Phases>), and smoothstep integer CrossfadeTap.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <array>
#include <cstddef>
#include <type_traits>

namespace protocodus::dsp::filters {

namespace detail {

template <typename T>
struct DelayScalarTrait
{
    using Type = T;
};

template <>
struct DelayScalarTrait<math::Double2>
{
    using Type = double;
};

} // namespace detail

template <typename T>
inline T InterpolateLinear(T y0, T y1, T t) noexcept
{
    return y0 + t * (y1 - y0);
}

template <typename T>
inline T InterpolateHermite3(T ym1, T y0, T y1, T y2, T t) noexcept
{
    const T c0 = y0;
    const T c1 = math::detail::Splat<T>(0.5) * (y1 - ym1);
    const T c2 = ym1 - math::detail::Splat<T>(2.5) * y0 + math::detail::Splat<T>(2.0) * y1
               - math::detail::Splat<T>(0.5) * y2;
    const T c3 = math::detail::Splat<T>(0.5) * (y2 - ym1) + math::detail::Splat<T>(1.5) * (y0 - y1);
    return ((c3 * t + c2) * t + c1) * t + c0;
}

template <typename T>
inline T InterpolateBSpline3(T ym1, T y0, T y1, T y2, T t) noexcept
{
    const T oneSixth = math::detail::Splat<T>(1.0 / 6.0);
    const T c0 = (ym1 + math::detail::Splat<T>(4.0) * y0 + y1) * oneSixth;
    const T c1 = math::detail::Splat<T>(0.5) * (y1 - ym1);
    const T c2 = math::detail::Splat<T>(0.5) * (ym1 - math::detail::Splat<T>(2.0) * y0 + y1);
    const T c3 = (y2 - math::detail::Splat<T>(3.0) * y1 + math::detail::Splat<T>(3.0) * y0 - ym1) * oneSixth;
    return ((c3 * t + c2) * t + c1) * t + c0;
}

inline void Lagrange3Weights(double t, double (&w)[4]) noexcept
{
    const double dm1 = t + 1.0;
    const double d0 = t;
    const double d1 = t - 1.0;
    const double d2 = t - 2.0;
    w[0] = (-1.0 / 6.0) * d0 * d1 * d2;
    w[1] = 0.5 * dm1 * d1 * d2;
    w[2] = -0.5 * dm1 * d0 * d2;
    w[3] = (1.0 / 6.0) * dm1 * d0 * d1;
}

template <typename T>
inline T InterpolateLagrange3(T ym1, T y0, T y1, T y2, T t) noexcept
{
    const T dm1 = t + math::detail::Splat<T>(1.0);
    const T d1 = t - math::detail::Splat<T>(1.0);
    const T d2 = t - math::detail::Splat<T>(2.0);
    const T d1d2 = d1 * d2;
    const T dm1t = dm1 * t;
    const T wm1 = math::detail::Splat<T>(-1.0 / 6.0) * t * d1d2;
    const T w0 = math::detail::Splat<T>(0.5) * dm1 * d1d2;
    const T w1 = math::detail::Splat<T>(-0.5) * dm1t * d2;
    const T w2 = math::detail::Splat<T>(1.0 / 6.0) * dm1t * d1;
    return (wm1 * ym1 + w0 * y0) + (w1 * y1 + w2 * y2);
}

template <typename T>
inline T InterpolateLagrange5(T ym2, T ym1, T y0, T y1, T y2, T y3, T t) noexcept
{
    const T dm2 = t + math::detail::Splat<T>(2.0);
    const T dm1 = t + math::detail::Splat<T>(1.0);
    const T d0 = t;
    const T d1 = t - math::detail::Splat<T>(1.0);
    const T d2 = t - math::detail::Splat<T>(2.0);
    const T d3 = t - math::detail::Splat<T>(3.0);

    const T wm2 = math::detail::Splat<T>(-1.0 / 120.0) * dm1 * d0 * d1 * d2 * d3;
    const T wm1 = math::detail::Splat<T>(1.0 / 24.0) * dm2 * d0 * d1 * d2 * d3;
    const T w0 = math::detail::Splat<T>(-1.0 / 12.0) * dm2 * dm1 * d1 * d2 * d3;
    const T w1 = math::detail::Splat<T>(1.0 / 12.0) * dm2 * dm1 * d0 * d2 * d3;
    const T w2 = math::detail::Splat<T>(-1.0 / 24.0) * dm2 * dm1 * d0 * d1 * d3;
    const T w3 = math::detail::Splat<T>(1.0 / 120.0) * dm2 * dm1 * d0 * d1 * d2;

    return wm2 * ym2 + wm1 * ym1 + w0 * y0 + w1 * y1 + w2 * y2 + w3 * y3;
}

// Seventh-order (8-point) Lagrange interpolation weights for t in [0, 1] inside
// the middle interval [y3, y4] (equivalent to u = 3 + t over indices 0..7).
namespace detail {
template <typename T>
inline void Lagrange7Coefficients(T t, T (&w)[8]) noexcept
{
    constexpr double kInvFact[8] {
        -1.0 / 5040.0, 1.0 / 720.0, -1.0 / 240.0, 1.0 / 144.0,
        -1.0 / 144.0,  1.0 / 240.0, -1.0 / 720.0,  1.0 / 5040.0
    };
    const T u = math::detail::Splat<T>(3.0) + t;
    T left[8] {};
    T right[8] {};
    left[0] = math::detail::Splat<T>(1.0);
    for (int k = 1; k < 8; ++k)
        left[k] = left[k - 1] * (u - math::detail::Splat<T>(static_cast<double>(k - 1)));
    right[7] = math::detail::Splat<T>(1.0);
    for (int k = 6; k >= 0; --k)
        right[k] = right[k + 1] * (u - math::detail::Splat<T>(static_cast<double>(k + 1)));
    for (int k = 0; k < 8; ++k)
        w[k] = left[k] * right[k] * math::detail::Splat<T>(kInvFact[k]);
}
} // namespace detail

inline void Lagrange7Weights(double t, double (&w)[8]) noexcept
{
    detail::Lagrange7Coefficients(t, w);
}

template <typename T>
inline T InterpolateLagrange7(T y0, T y1, T y2, T y3, T y4, T y5, T y6, T y7, T t) noexcept
{
    T w[8];
    detail::Lagrange7Coefficients(t, w);
    return w[0] * y0 + w[1] * y1 + w[2] * y2 + w[3] * y3
         + w[4] * y4 + w[5] * y5 + w[6] * y6 + w[7] * y7;
}

// Two independent fractional delays from separate float rings with a common
// write cursor. Design a pair of seventh-order stencils in double precision
// and keep each pair of weights together all the way through the read.
// The newest index is the just-written sample, unlike DelayLine's next-free
// cursor. Delays are bounded to [3, N - 5] so all
// eight neighbours are in the history. No ring padding is needed.
class Lagrange7TapPair
{
public:
    template <std::size_t N>
    math::Float2Fast Read(const std::array<float, N>& a, const std::array<float, N>& b,
                          int newest, double delayA, double delayB) noexcept
    {
        static_assert(N >= 8 && (N & (N - 1)) == 0, "power-of-two ring required");
        using Pair = math::Float2Fast;
        constexpr int mask = static_cast<int>(N - 1);
        const auto bound = [](double d) {
            return d >= 3.0 ? math::Min(d, static_cast<double>(N - 5)) : 3.0;
        };
        delayA = bound(delayA);
        delayB = bound(delayB);
        if (delayA != previousA || delayB != previousB)
        {
            previousA = delayA;
            previousB = delayB;
            const int wholeA = static_cast<int>(delayA);
            const int wholeB = static_cast<int>(delayB);
            baseA = wholeA - 3;
            baseB = wholeB - 3;
            math::Double2 w[8];
            detail::Lagrange7Coefficients(math::Double2::Of(delayA - wholeA, delayB - wholeB), w);
            for (int k = 0; k < 8; ++k)
                weights[k] = Pair::Of(static_cast<float>(w[k][0]), static_cast<float>(w[k][1]));
        }
        newest &= mask;
        const int i = (newest - baseA) & mask, j = (newest - baseB) & mask;
        // Start with tap 1, then multiply-add 0 and 2..7. The order and
        // float rounding matter in long recirculating delays.
        if (i >= 7 && j >= 7)
        {
            const float* const pa = a.data() + i;
            const float* const pb = b.data() + j;
            const auto sample = [&](int k) {
                return Pair::Of(pa[-k], pb[-k]);
            };
            Pair sum = weights[1] * sample(1);
            sum = math::MulAdd(sum, weights[0], sample(0));
            for (int k = 2; k < 8; ++k)
                sum = math::MulAdd(sum, weights[k], sample(k));
            return sum;
        }
        const auto sample = [&](int k) {
            return Pair::Of(a[static_cast<std::size_t>((i - k) & mask)],
                            b[static_cast<std::size_t>((j - k) & mask)]);
        };
        Pair sum = weights[1] * sample(1);
        sum = math::MulAdd(sum, weights[0], sample(0));
        for (int k = 2; k < 8; ++k)
            sum = math::MulAdd(sum, weights[k], sample(k));
        return sum;
    }

private:
    double previousA = -1.0, previousB = -1.0;
    int baseA = 0, baseB = 0;
    math::Float2Fast weights[8] {};
};

enum class DelayInterpolation
{
    Linear,
    Hermite3,
    BSpline3,
    Lagrange3,
    Lagrange5,
    Lagrange7
};

// Kaiser-windowed sinc fractional interpolation table (default 16 taps x 256 phases,
// beta = 5.0), using zero libm calls and Double2 SIMD accumulation.
template <std::size_t Taps = 16, std::size_t Phases = 256>
class KaiserSincTable
{
    static_assert(Taps >= 4 && (Taps & 1u) == 0, "Taps must be an even integer >= 4");
    static_assert(Phases >= 1, "Phases must be >= 1");

public:
    static constexpr std::size_t kTaps = Taps;
    static constexpr std::size_t kPhases = Phases;
    static constexpr std::size_t kBefore = Taps / 2 - 1;

    explicit KaiserSincTable(double beta = 5.0) noexcept { Prepare(beta); }

    void Prepare(double beta = 5.0) noexcept
    {
        const double safeBeta = math::IsFinite(beta) ? math::Clamp(beta, 0.0, 700.0) : 5.0;
        const double besselBeta = math::BesselI0(safeBeta);
        const double halfSpan = static_cast<double>(Taps / 2);
        for (std::size_t p = 0; p <= Phases; ++p)
        {
            const double fraction = static_cast<double>(p) / static_cast<double>(Phases);
            double total = 0.0;
            for (std::size_t t = 0; t < Taps; ++t)
            {
                const double x = static_cast<double>(static_cast<std::ptrdiff_t>(t) - static_cast<std::ptrdiff_t>(kBefore))
                               - fraction;
                const double r = x / halfSpan;
                const double r2 = r * r;
                const double window = r2 >= 1.0 ? 0.0 : math::BesselI0(safeBeta * math::Sqrt(1.0 - r2)) / besselBeta;
                const double sinc = math::Abs(x) < 1.0e-12 ? 1.0 : math::SinTurns(0.5 * x) / (math::kPi * x);
                const double coeff = sinc * window;
                rows_[p][t] = coeff;
                total += coeff;
            }
            const double invTotal = (math::IsFinite(total) && total != 0.0) ? (1.0 / total) : 1.0;
            for (std::size_t t = 0; t < Taps; ++t)
                rows_[p][t] *= invTotal;
        }
        for (std::size_t p = 0; p <= Phases; ++p)
        {
            const std::size_t nextP = p < Phases ? (p + 1) : p;
            for (std::size_t t = 0; t < Taps; ++t)
                delta_[p][t] = rows_[nextP][t] - rows_[p][t];
        }
    }

    void TapsOut(double fraction, double* out) const noexcept
    {
        if (out == nullptr)
            return;
        const double f = math::IsFinite(fraction) ? math::Clamp(fraction, 0.0, 1.0) : 0.0;
        const double p = f * static_cast<double>(Phases);
        const std::size_t i = math::Min(static_cast<std::size_t>(p), Phases);
        const double t = p - static_cast<double>(i);
        const double* a = rows_[i].data();
        const double* d = delta_[i].data();
        for (std::size_t k = 0; k < Taps; ++k)
            out[k] = a[k] + d[k] * t;
    }

    // Convolve `Taps` chronological samples (samples[kBefore] is just before read point)
    // at fractional offset `fraction` in [0, 1].
    double Read(double fraction, const double* samples) const noexcept
    {
        const double f = math::IsFinite(fraction) ? math::Clamp(fraction, 0.0, 1.0) : 0.0;
        const double p = f * static_cast<double>(Phases);
        const std::size_t i = math::Min(static_cast<std::size_t>(p), Phases);
        const math::Double2 t = math::Double2::Splat(p - static_cast<double>(i));
        const double* a = rows_[i].data();
        const double* d = delta_[i].data();
        double sum = 0.0;
        for (std::size_t k = 0; k < Taps; k += 2)
        {
            const math::Double2 tap = math::Double2::Load(a + k) + math::Double2::Load(d + k) * t;
            sum += tap[0] * samples[k];
            sum += tap[1] * samples[k + 1];
        }
        return sum;
    }

    // Two independent reads in Double2 lanes.
    math::Double2 ReadPair(double fractionLeft, const double* left,
                           double fractionRight, const double* right) const noexcept
    {
        const double fl = math::IsFinite(fractionLeft) ? math::Clamp(fractionLeft, 0.0, 1.0) : 0.0;
        const double fr = math::IsFinite(fractionRight) ? math::Clamp(fractionRight, 0.0, 1.0) : 0.0;
        const double p = fl * static_cast<double>(Phases);
        const double q = fr * static_cast<double>(Phases);
        const std::size_t i = math::Min(static_cast<std::size_t>(p), Phases);
        const std::size_t j = math::Min(static_cast<std::size_t>(q), Phases);
        const math::Double2 t = math::Double2::Splat(p - static_cast<double>(i));
        const math::Double2 u = math::Double2::Splat(q - static_cast<double>(j));
        const double* a = rows_[i].data();
        const double* b = delta_[i].data();
        const double* c = rows_[j].data();
        const double* d = delta_[j].data();
        math::Double2 sum = math::Double2::Splat(0.0);
        for (std::size_t k = 0; k < Taps; k += 2)
        {
            const math::Double2 tapL = math::Double2::Load(a + k) + math::Double2::Load(b + k) * t;
            const math::Double2 tapR = math::Double2::Load(c + k) + math::Double2::Load(d + k) * u;
            const math::Double2 sL = math::Double2::Load(left + k);
            const math::Double2 sR = math::Double2::Load(right + k);
            sum += math::Low(tapL, tapR) * math::Low(sL, sR);
            sum += math::High(tapL, tapR) * math::High(sL, sR);
        }
        return sum;
    }

    // Two channels read at the same fractional offset: interpolates taps once.
    math::Double2 ReadBoth(double fraction, const double* left, const double* right) const noexcept
    {
        const double f = math::IsFinite(fraction) ? math::Clamp(fraction, 0.0, 1.0) : 0.0;
        const double p = f * static_cast<double>(Phases);
        const std::size_t i = math::Min(static_cast<std::size_t>(p), Phases);
        const math::Double2 t = math::Double2::Splat(p - static_cast<double>(i));
        const double* a = rows_[i].data();
        const double* b = delta_[i].data();
        math::Double2 sum = math::Double2::Splat(0.0);
        for (std::size_t k = 0; k < Taps; k += 2)
        {
            const math::Double2 tap = math::Double2::Load(a + k) + math::Double2::Load(b + k) * t;
            const math::Double2 sL = math::Double2::Load(left + k);
            const math::Double2 sR = math::Double2::Load(right + k);
            sum += math::Double2::Splat(tap[0]) * math::Low(sL, sR);
            sum += math::Double2::Splat(tap[1]) * math::High(sL, sR);
        }
        return sum;
    }

private:
    std::array<std::array<double, Taps>, Phases + 1> rows_ {};
    std::array<std::array<double, Taps>, Phases + 1> delta_ {};
};

template <typename T, std::size_t Capacity>
class DelayLine
{
    static_assert(Capacity >= 8 && (Capacity & (Capacity - 1)) == 0, "Capacity must be a power of two >= 8");

public:
    using ScalarDelay = typename detail::DelayScalarTrait<T>::Type;
    static constexpr std::size_t kCapacity = Capacity;
    static constexpr std::size_t kMask = Capacity - 1;

    void Clear() noexcept
    {
        buffer_.fill(math::detail::Splat<T>(0.0));
        writeIndex_ = 0;
    }

    void Write(T sample) noexcept
    {
        buffer_[writeIndex_] = sample;
        writeIndex_ = (writeIndex_ + 1) & kMask;
    }

    // ReadTap(0) returns the sample most recently passed to Write().
    T ReadTap(std::size_t delaySamples) const noexcept
    {
        const std::size_t clamped = math::Min(delaySamples, kMask);
        return buffer_[(writeIndex_ - 1 - clamped) & kMask];
    }

    T ReadLinear(ScalarDelay delaySamples) const noexcept
    {
        constexpr std::size_t maxBase = Capacity - 2;
        const ScalarDelay safe = ClampDelay(delaySamples, ScalarDelay(0), static_cast<ScalarDelay>(maxBase));
        const std::size_t base = math::Min(static_cast<std::size_t>(safe), maxBase);
        const ScalarDelay frac = safe - static_cast<ScalarDelay>(base);
        return InterpolateLinear(ReadTap(base), ReadTap(base + 1), math::detail::Splat<T>(static_cast<double>(frac)));
    }

    T ReadHermite3(ScalarDelay delaySamples) const noexcept
    {
        constexpr std::size_t maxBase = Capacity - 3;
        const ScalarDelay safe = ClampDelay(delaySamples, ScalarDelay(1), static_cast<ScalarDelay>(maxBase));
        const std::size_t base = math::Clamp(static_cast<std::size_t>(safe), std::size_t(1), maxBase);
        const ScalarDelay frac = safe - static_cast<ScalarDelay>(base);
        return InterpolateHermite3(ReadTap(base - 1), ReadTap(base), ReadTap(base + 1), ReadTap(base + 2),
                                   math::detail::Splat<T>(static_cast<double>(frac)));
    }

    T ReadBSpline3(ScalarDelay delaySamples) const noexcept
    {
        constexpr std::size_t maxBase = Capacity - 3;
        const ScalarDelay safe = ClampDelay(delaySamples, ScalarDelay(1), static_cast<ScalarDelay>(maxBase));
        const std::size_t base = math::Clamp(static_cast<std::size_t>(safe), std::size_t(1), maxBase);
        const ScalarDelay frac = safe - static_cast<ScalarDelay>(base);
        return InterpolateBSpline3(ReadTap(base - 1), ReadTap(base), ReadTap(base + 1), ReadTap(base + 2),
                                   math::detail::Splat<T>(static_cast<double>(frac)));
    }

    T ReadLagrange3(ScalarDelay delaySamples) const noexcept
    {
        constexpr std::size_t maxBase = Capacity - 3;
        const ScalarDelay safe = ClampDelay(delaySamples, ScalarDelay(1), static_cast<ScalarDelay>(maxBase));
        const std::size_t base = math::Clamp(static_cast<std::size_t>(safe), std::size_t(1), maxBase);
        const ScalarDelay frac = safe - static_cast<ScalarDelay>(base);
        return InterpolateLagrange3(ReadTap(base - 1), ReadTap(base), ReadTap(base + 1), ReadTap(base + 2),
                                    math::detail::Splat<T>(static_cast<double>(frac)));
    }

    T ReadLagrange5(ScalarDelay delaySamples) const noexcept
    {
        constexpr std::size_t maxBase = Capacity - 4;
        const ScalarDelay safe = ClampDelay(delaySamples, ScalarDelay(2), static_cast<ScalarDelay>(maxBase));
        const std::size_t base = math::Clamp(static_cast<std::size_t>(safe), std::size_t(2), maxBase);
        const ScalarDelay frac = safe - static_cast<ScalarDelay>(base);
        return InterpolateLagrange5(ReadTap(base - 2), ReadTap(base - 1), ReadTap(base), ReadTap(base + 1),
                                    ReadTap(base + 2), ReadTap(base + 3),
                                    math::detail::Splat<T>(static_cast<double>(frac)));
    }

    T ReadLagrange7(ScalarDelay delaySamples) const noexcept
    {
        constexpr std::size_t maxBase = Capacity - 5;
        const ScalarDelay safe = ClampDelay(delaySamples, ScalarDelay(3), static_cast<ScalarDelay>(maxBase));
        const std::size_t base = math::Clamp(static_cast<std::size_t>(safe), std::size_t(3), maxBase);
        const ScalarDelay frac = safe - static_cast<ScalarDelay>(base);
        return InterpolateLagrange7(ReadTap(base - 3), ReadTap(base - 2), ReadTap(base - 1), ReadTap(base),
                                    ReadTap(base + 1), ReadTap(base + 2), ReadTap(base + 3), ReadTap(base + 4),
                                    math::detail::Splat<T>(static_cast<double>(frac)));
    }

    T Read(ScalarDelay delaySamples, DelayInterpolation mode = DelayInterpolation::Hermite3) const noexcept
    {
        switch (mode)
        {
            case DelayInterpolation::Linear:
                return ReadLinear(delaySamples);
            case DelayInterpolation::Hermite3:
                return ReadHermite3(delaySamples);
            case DelayInterpolation::BSpline3:
                return ReadBSpline3(delaySamples);
            case DelayInterpolation::Lagrange3:
                return ReadLagrange3(delaySamples);
            case DelayInterpolation::Lagrange5:
                return ReadLagrange5(delaySamples);
            case DelayInterpolation::Lagrange7:
                return ReadLagrange7(delaySamples);
        }
        return ReadHermite3(delaySamples);
    }

    // Per-lane independent delays on a packed Double2 stereo DelayLine.
    template <typename U = T, typename std::enable_if<std::is_same<U, math::Double2>::value, int>::type = 0>
    math::Double2 ReadLinear(math::Double2 delaySamples) const noexcept
    {
        constexpr std::size_t maxBase = Capacity - 2;
        const double s0 = ClampDelay(delaySamples[0], 0.0, static_cast<double>(maxBase));
        const double s1 = ClampDelay(delaySamples[1], 0.0, static_cast<double>(maxBase));
        const std::size_t b0 = math::Min(static_cast<std::size_t>(s0), maxBase);
        const std::size_t b1 = math::Min(static_cast<std::size_t>(s1), maxBase);
        const math::Double2 frac = math::Double2::Of(s0 - static_cast<double>(b0), s1 - static_cast<double>(b1));
        return InterpolateLinear(math::Double2::Of(ReadTap(b0)[0], ReadTap(b1)[1]),
                                 math::Double2::Of(ReadTap(b0 + 1)[0], ReadTap(b1 + 1)[1]), frac);
    }

    template <typename U = T, typename std::enable_if<std::is_same<U, math::Double2>::value, int>::type = 0>
    math::Double2 ReadHermite3(math::Double2 delaySamples) const noexcept
    {
        constexpr std::size_t maxBase = Capacity - 3;
        const double s0 = ClampDelay(delaySamples[0], 1.0, static_cast<double>(maxBase));
        const double s1 = ClampDelay(delaySamples[1], 1.0, static_cast<double>(maxBase));
        const std::size_t b0 = math::Clamp(static_cast<std::size_t>(s0), std::size_t(1), maxBase);
        const std::size_t b1 = math::Clamp(static_cast<std::size_t>(s1), std::size_t(1), maxBase);
        const math::Double2 frac = math::Double2::Of(s0 - static_cast<double>(b0), s1 - static_cast<double>(b1));
        return InterpolateHermite3(
            math::Double2::Of(ReadTap(b0 - 1)[0], ReadTap(b1 - 1)[1]),
            math::Double2::Of(ReadTap(b0)[0], ReadTap(b1)[1]),
            math::Double2::Of(ReadTap(b0 + 1)[0], ReadTap(b1 + 1)[1]),
            math::Double2::Of(ReadTap(b0 + 2)[0], ReadTap(b1 + 2)[1]),
            frac);
    }

    template <typename U = T, typename std::enable_if<std::is_same<U, math::Double2>::value, int>::type = 0>
    math::Double2 ReadBSpline3(math::Double2 delaySamples) const noexcept
    {
        constexpr std::size_t maxBase = Capacity - 3;
        const double s0 = ClampDelay(delaySamples[0], 1.0, static_cast<double>(maxBase));
        const double s1 = ClampDelay(delaySamples[1], 1.0, static_cast<double>(maxBase));
        const std::size_t b0 = math::Clamp(static_cast<std::size_t>(s0), std::size_t(1), maxBase);
        const std::size_t b1 = math::Clamp(static_cast<std::size_t>(s1), std::size_t(1), maxBase);
        const math::Double2 frac = math::Double2::Of(s0 - static_cast<double>(b0), s1 - static_cast<double>(b1));
        return InterpolateBSpline3(
            math::Double2::Of(ReadTap(b0 - 1)[0], ReadTap(b1 - 1)[1]),
            math::Double2::Of(ReadTap(b0)[0], ReadTap(b1)[1]),
            math::Double2::Of(ReadTap(b0 + 1)[0], ReadTap(b1 + 1)[1]),
            math::Double2::Of(ReadTap(b0 + 2)[0], ReadTap(b1 + 2)[1]),
            frac);
    }

    template <typename U = T, typename std::enable_if<std::is_same<U, math::Double2>::value, int>::type = 0>
    math::Double2 ReadLagrange3(math::Double2 delaySamples) const noexcept
    {
        constexpr std::size_t maxBase = Capacity - 3;
        const double s0 = ClampDelay(delaySamples[0], 1.0, static_cast<double>(maxBase));
        const double s1 = ClampDelay(delaySamples[1], 1.0, static_cast<double>(maxBase));
        const std::size_t b0 = math::Clamp(static_cast<std::size_t>(s0), std::size_t(1), maxBase);
        const std::size_t b1 = math::Clamp(static_cast<std::size_t>(s1), std::size_t(1), maxBase);
        const math::Double2 frac = math::Double2::Of(s0 - static_cast<double>(b0), s1 - static_cast<double>(b1));
        return InterpolateLagrange3(
            math::Double2::Of(ReadTap(b0 - 1)[0], ReadTap(b1 - 1)[1]),
            math::Double2::Of(ReadTap(b0)[0], ReadTap(b1)[1]),
            math::Double2::Of(ReadTap(b0 + 1)[0], ReadTap(b1 + 1)[1]),
            math::Double2::Of(ReadTap(b0 + 2)[0], ReadTap(b1 + 2)[1]),
            frac);
    }

    template <typename U = T, typename std::enable_if<std::is_same<U, math::Double2>::value, int>::type = 0>
    math::Double2 ReadLagrange5(math::Double2 delaySamples) const noexcept
    {
        constexpr std::size_t maxBase = Capacity - 4;
        const double s0 = ClampDelay(delaySamples[0], 2.0, static_cast<double>(maxBase));
        const double s1 = ClampDelay(delaySamples[1], 2.0, static_cast<double>(maxBase));
        const std::size_t b0 = math::Clamp(static_cast<std::size_t>(s0), std::size_t(2), maxBase);
        const std::size_t b1 = math::Clamp(static_cast<std::size_t>(s1), std::size_t(2), maxBase);
        const math::Double2 frac = math::Double2::Of(s0 - static_cast<double>(b0), s1 - static_cast<double>(b1));
        return InterpolateLagrange5(
            math::Double2::Of(ReadTap(b0 - 2)[0], ReadTap(b1 - 2)[1]),
            math::Double2::Of(ReadTap(b0 - 1)[0], ReadTap(b1 - 1)[1]),
            math::Double2::Of(ReadTap(b0)[0], ReadTap(b1)[1]),
            math::Double2::Of(ReadTap(b0 + 1)[0], ReadTap(b1 + 1)[1]),
            math::Double2::Of(ReadTap(b0 + 2)[0], ReadTap(b1 + 2)[1]),
            math::Double2::Of(ReadTap(b0 + 3)[0], ReadTap(b1 + 3)[1]),
            frac);
    }

    template <typename U = T, typename std::enable_if<std::is_same<U, math::Double2>::value, int>::type = 0>
    math::Double2 ReadLagrange7(math::Double2 delaySamples) const noexcept
    {
        constexpr std::size_t maxBase = Capacity - 5;
        const double s0 = ClampDelay(delaySamples[0], 3.0, static_cast<double>(maxBase));
        const double s1 = ClampDelay(delaySamples[1], 3.0, static_cast<double>(maxBase));
        const std::size_t b0 = math::Clamp(static_cast<std::size_t>(s0), std::size_t(3), maxBase);
        const std::size_t b1 = math::Clamp(static_cast<std::size_t>(s1), std::size_t(3), maxBase);
        const math::Double2 frac = math::Double2::Of(s0 - static_cast<double>(b0), s1 - static_cast<double>(b1));
        return InterpolateLagrange7(
            math::Double2::Of(ReadTap(b0 - 3)[0], ReadTap(b1 - 3)[1]),
            math::Double2::Of(ReadTap(b0 - 2)[0], ReadTap(b1 - 2)[1]),
            math::Double2::Of(ReadTap(b0 - 1)[0], ReadTap(b1 - 1)[1]),
            math::Double2::Of(ReadTap(b0)[0], ReadTap(b1)[1]),
            math::Double2::Of(ReadTap(b0 + 1)[0], ReadTap(b1 + 1)[1]),
            math::Double2::Of(ReadTap(b0 + 2)[0], ReadTap(b1 + 2)[1]),
            math::Double2::Of(ReadTap(b0 + 3)[0], ReadTap(b1 + 3)[1]),
            math::Double2::Of(ReadTap(b0 + 4)[0], ReadTap(b1 + 4)[1]),
            frac);
    }

    template <typename U = T, typename std::enable_if<std::is_same<U, math::Double2>::value, int>::type = 0>
    math::Double2 Read(math::Double2 delaySamples, DelayInterpolation mode = DelayInterpolation::Hermite3) const noexcept
    {
        switch (mode)
        {
            case DelayInterpolation::Linear:
                return ReadLinear(delaySamples);
            case DelayInterpolation::Hermite3:
                return ReadHermite3(delaySamples);
            case DelayInterpolation::BSpline3:
                return ReadBSpline3(delaySamples);
            case DelayInterpolation::Lagrange3:
                return ReadLagrange3(delaySamples);
            case DelayInterpolation::Lagrange5:
                return ReadLagrange5(delaySamples);
            case DelayInterpolation::Lagrange7:
                return ReadLagrange7(delaySamples);
        }
        return ReadHermite3(delaySamples);
    }

    // Windowed-sinc read on a scalar DelayLine using a KaiserSincTable.
    // Requires Capacity >= Taps + 2.
    template <std::size_t Taps, std::size_t Phases,
              typename U = T, typename std::enable_if<!std::is_same<U, math::Double2>::value, int>::type = 0>
    double ReadKaiser(const KaiserSincTable<Taps, Phases>& table, double delaySamples) const noexcept
    {
        static_assert(Capacity >= Taps + 2, "DelayLine Capacity must exceed KaiserSincTable Taps");
        constexpr std::size_t kBefore = KaiserSincTable<Taps, Phases>::kBefore;
        constexpr std::size_t maxBase = Capacity - 2 - kBefore;
        const double safe = ClampDelayDouble(delaySamples, static_cast<double>(kBefore), static_cast<double>(maxBase));
        const std::size_t whole = math::Clamp(static_cast<std::size_t>(safe), kBefore, maxBase);
        const double fraction = 1.0 - (safe - static_cast<double>(whole));
        double window[Taps] {};
        for (std::size_t t = 0; t < Taps; ++t)
            window[t] = static_cast<double>(ReadTap(whole + 1 + kBefore - t));
        return table.Read(fraction, window);
    }

    // Dual-channel windowed-sinc read on a packed Double2 DelayLine.
    template <std::size_t Taps, std::size_t Phases,
              typename U = T, typename std::enable_if<std::is_same<U, math::Double2>::value, int>::type = 0>
    math::Double2 ReadKaiser(const KaiserSincTable<Taps, Phases>& table, math::Double2 delaySamples) const noexcept
    {
        static_assert(Capacity >= Taps + 2, "DelayLine Capacity must exceed KaiserSincTable Taps");
        constexpr std::size_t kBefore = KaiserSincTable<Taps, Phases>::kBefore;
        constexpr std::size_t maxBase = Capacity - 2 - kBefore;
        const double s0 = ClampDelayDouble(delaySamples[0], static_cast<double>(kBefore), static_cast<double>(maxBase));
        const double s1 = ClampDelayDouble(delaySamples[1], static_cast<double>(kBefore), static_cast<double>(maxBase));
        const std::size_t w0 = math::Clamp(static_cast<std::size_t>(s0), kBefore, maxBase);
        const std::size_t w1 = math::Clamp(static_cast<std::size_t>(s1), kBefore, maxBase);
        double left[Taps] {};
        double right[Taps] {};
        for (std::size_t t = 0; t < Taps; ++t)
        {
            left[t] = ReadTap(w0 + 1 + kBefore - t)[0];
            right[t] = ReadTap(w1 + 1 + kBefore - t)[1];
        }
        return table.ReadPair(1.0 - (s0 - static_cast<double>(w0)), left,
                              1.0 - (s1 - static_cast<double>(w1)), right);
    }

private:
    static double ClampDelayDouble(double delaySamples, double minDelay, double maxDelay) noexcept
    {
        if (!math::IsFinite(delaySamples))
            return delaySamples > 0.0 ? maxDelay : minDelay;
        return math::Clamp(delaySamples, minDelay, maxDelay);
    }

    static ScalarDelay ClampDelay(ScalarDelay delaySamples, ScalarDelay minDelay, ScalarDelay maxDelay) noexcept
    {
        if (!math::IsFinite(delaySamples))
            return delaySamples > ScalarDelay(0) ? maxDelay : minDelay;
        return math::Clamp(delaySamples, minDelay, maxDelay);
    }

    std::array<T, Capacity> buffer_ {};
    std::size_t writeIndex_ = 0;
};

// A power-of-two ring buffer whose Reset() is O(1) (zeroes two counters rather
// than clearing the array). Until the ring has been filled, any tap older than
// the samples written since Reset() reads as T{}. Tap(0) is the latest write.
// Promoted from Tape/TapeTransport.h::detail::LazyRing.
template <typename T, int Capacity>
class LazyRing
{
    static_assert(Capacity >= 8 && (Capacity & (Capacity - 1)) == 0, "Capacity must be a power of two >= 8");

public:
    static constexpr int kCapacity = Capacity;
    static constexpr int kMask = Capacity - 1;

    void Reset() noexcept
    {
        write_ = 0;
        filled_ = 0;
    }

    void Write(T x) noexcept
    {
        data_[static_cast<std::size_t>(write_)] = x;
        write_ = (write_ + 1) & kMask;
        filled_ += filled_ < Capacity ? 1 : 0;
    }

    int Filled() const noexcept { return filled_; }

    T Tap(int ago) const noexcept
    {
        return ago < filled_ ? data_[static_cast<std::size_t>((write_ - 1 - ago) & kMask)] : T {};
    }

    // `count` samples in chronological write order starting from tap `oldest`:
    // returns a direct pointer into ring storage when contiguous and filled,
    // otherwise copies into caller-supplied `scratch`.
    const T* Window(int oldest, int count, T* scratch) const noexcept
    {
        const int start = (write_ - 1 - oldest) & kMask;
        if (oldest < filled_ && start + count <= Capacity)
            return data_.data() + start;
        for (int t = 0; t < count; ++t)
            scratch[t] = Tap(oldest - t);
        return scratch;
    }

private:
    std::array<T, static_cast<std::size_t>(Capacity)> data_ {};
    int write_ = 0;
    int filled_ = 0;
};

// Smoothstep integer delay tap crossfader: changing delay crossfades cleanly
// between old and new integer tap positions without pitch-shifting. A retarget
// arriving mid-fade is queued as pending and starts once the current fade ends.
struct CrossfadeTap
{
    std::size_t from = 1;
    std::size_t to = 1;
    std::size_t pending = 1;
    double mix = 1.0;
    bool hasPending = false;

    void Jump(std::size_t delay) noexcept
    {
        from = delay;
        to = delay;
        pending = delay;
        mix = 1.0;
        hasPending = false;
    }

    void Retarget(std::size_t delay) noexcept
    {
        if (mix < 1.0)
        {
            pending = delay;
            hasPending = (delay != to);
        }
        else if (delay != to)
        {
            from = to;
            to = delay;
            mix = 0.0;
        }
    }

    template <typename T, std::size_t Capacity>
    T Read(const DelayLine<T, Capacity>& line, double fadeStep) noexcept
    {
        return ReadWith<T>([&](std::size_t delay) noexcept { return line.ReadTap(delay); }, fadeStep);
    }

    template <typename T, int Capacity>
    T Read(const LazyRing<T, Capacity>& ring, double fadeStep) noexcept
    {
        return ReadWith<T>([&](std::size_t delay) noexcept {
            const int clamped = static_cast<int>(math::Min(delay, static_cast<std::size_t>(LazyRing<T, Capacity>::kMask)));
            return ring.Tap(clamped);
        }, fadeStep);
    }

private:
    template <typename T, typename TapReader>
    T ReadWith(TapReader readTap, double fadeStep) noexcept
    {
        if (mix >= 1.0)
            return readTap(to);
        const T a = readTap(from);
        const double w = mix * mix * (3.0 - 2.0 * mix);
        const T y = a + (readTap(to) - a) * math::detail::Splat<T>(w);
        const double step = (fadeStep > 0.0 && math::IsFinite(fadeStep)) ? fadeStep : 1.0;
        mix = math::Min(1.0, mix + step);
        if (mix >= 1.0 && hasPending)
        {
            from = to;
            to = pending;
            mix = 0.0;
            hasPending = false;
        }
        return y;
    }
};

// Two-lane modulated fractional delay with O(1) LazyRing reset, bit-exact
// integer tap path at rest (`ProcessInteger`), and three selectable
// interpolators: 4-point Hermite, and Kaiser-windowed sinc of 16 and 32 taps
// (~420 KB: heap-allocate).
//
// The 16-tap table has 128 phases and the 32-tap one 256: with linear
// interpolation between phases that puts the table's own error near -80 and
// -92 dB, under each window's stopband, and keeps the two tables to 164 KB.
// Kaiser beta 6 (16 taps: 63 dB, flat to 0.37 fs) and 8 (32 taps: 81 dB,
// flat to 0.42 fs) trade passband for image rejection [estimate].
//
// Promoted from Tape/TapeTransport.h::TransportDelay.
class TransportDelay
{
public:
    static constexpr int kCapacity = 16384;

    void Prepare(double fs) noexcept
    {
        // Reserve >2 ms headroom so negative excursion never hits zero delay,
        // clamped inside kCapacity so extreme sample rates never wrap or mute.
        const double safeFs = math::IsFinite(fs) ? math::Clamp(fs, 1.0, 1.0e8) : 48000.0;
        const double rawBase = math::Ceil(0.002 * safeFs) + 4.0;
        base_ = static_cast<int>(math::Clamp(rawBase, 4.0, static_cast<double>(kCapacity - 40)));
        Reset();
    }

    void Reset() noexcept
    {
        ring_[0].Reset();
        ring_[1].Reset();
    }

    // 4 (Hermite), 16 or 32 (Kaiser sinc).
    void SetInterpolatorTaps(int taps) noexcept { taps_ = taps >= 32 ? 32 : (taps >= 16 ? 16 : 4); }
    int InterpolatorTaps() const noexcept { return taps_; }

    int LatencySamples() const noexcept { return base_; }

    // Write a frame and read back at exactly the base delay, bit for bit.
    inline math::Double2 ProcessInteger(math::Double2 x) noexcept
    {
        ring_[0].Write(x[0]);
        ring_[1].Write(x[1]);
        return math::Double2::Of(ring_[0].Tap(base_), ring_[1].Tap(base_));
    }

    // Write a frame and read each lane `delay` samples behind it.
    inline math::Double2 Process(math::Double2 x, math::Double2 delay) noexcept
    {
        ring_[0].Write(x[0]);
        ring_[1].Write(x[1]);
        if (taps_ == 16)
            return ReadSinc(sinc16_, delay);
        if (taps_ == 32)
            return ReadSinc(sinc32_, delay);
        return ReadHermite(delay);
    }

private:
    static double Held(double delay, double low) noexcept
    {
        return (math::IsFinite(delay) && delay > low)
            ? math::Min(delay, static_cast<double>(kCapacity - 40)) : low;
    }

    math::Double2 ReadHermite(math::Double2 delay) const noexcept
    {
        math::Double2 taps[4] {};
        double fraction[2] {};
        double lane[2][4] {};
        for (int ch = 0; ch < 2; ++ch)
        {
            const double d = Held(delay[ch], 1.0);
            const int whole = static_cast<int>(d);
            fraction[ch] = d - static_cast<double>(whole);
            for (int t = 0; t < 4; ++t)
                lane[ch][t] = ring_[ch].Tap(whole - 1 + t);
        }
        for (int t = 0; t < 4; ++t)
            taps[t] = math::Double2::Of(lane[0][t], lane[1][t]);
        return InterpolateHermite3(taps[0], taps[1], taps[2], taps[3],
                                   math::Double2::Of(fraction[0], fraction[1]));
    }

    template <std::size_t Taps, std::size_t Phases>
    math::Double2 ReadSinc(const KaiserSincTable<Taps, Phases>& table, math::Double2 delay) const noexcept
    {
        constexpr int before = static_cast<int>(Taps / 2 - 1);
        double scratch[2][Taps] {};
        const double* window[2] {};
        double fraction[2] {};
        for (int ch = 0; ch < 2; ++ch)
        {
            const double d = Held(delay[ch], static_cast<double>(before));
            const int whole = static_cast<int>(d);
            fraction[ch] = 1.0 - (d - static_cast<double>(whole));
            window[ch] = ring_[ch].Window(whole + 1 + before, static_cast<int>(Taps), scratch[ch]);
        }
        return table.ReadPair(fraction[0], window[0], fraction[1], window[1]);
    }

    LazyRing<double, kCapacity> ring_[2];
    KaiserSincTable<16, 128> sinc16_ { 6.0 };
    KaiserSincTable<32, 256> sinc32_ { 8.0 };
    int base_ = 100;
    int taps_ = 16;
};

} // namespace protocodus::dsp::filters
