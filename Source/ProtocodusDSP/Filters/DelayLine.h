#pragma once

// Fixed-storage power-of-two delay line with fractional-delay polynomial
// interpolators (linear, cubic Hermite, cubic B-spline, and 5th-order
// six-point Lagrange).

#include "ProtocodusDSP/Math/Builtins.h"

#include <array>
#include <cstddef>

namespace protocodus::dsp::filters {

template <typename T>
inline T InterpolateLinear(T y0, T y1, T t) noexcept
{
    return y0 + t * (y1 - y0);
}

template <typename T>
inline T InterpolateHermite3(T ym1, T y0, T y1, T y2, T t) noexcept
{
    const T c0 = y0;
    const T c1 = T(0.5) * (y1 - ym1);
    const T c2 = ym1 - T(2.5) * y0 + T(2.0) * y1 - T(0.5) * y2;
    const T c3 = T(0.5) * (y2 - ym1) + T(1.5) * (y0 - y1);
    return ((c3 * t + c2) * t + c1) * t + c0;
}

template <typename T>
inline T InterpolateBSpline3(T ym1, T y0, T y1, T y2, T t) noexcept
{
    const T c0 = (ym1 + T(4.0) * y0 + y1) * (T(1.0) / T(6.0));
    const T c1 = T(0.5) * (y1 - ym1);
    const T c2 = T(0.5) * (ym1 - T(2.0) * y0 + y1);
    const T c3 = (y2 - T(3.0) * y1 + T(3.0) * y0 - ym1) * (T(1.0) / T(6.0));
    return ((c3 * t + c2) * t + c1) * t + c0;
}

template <typename T>
inline T InterpolateLagrange5(T ym2, T ym1, T y0, T y1, T y2, T y3, T t) noexcept
{
    const T dm2 = t + T(2.0);
    const T dm1 = t + T(1.0);
    const T d0 = t;
    const T d1 = t - T(1.0);
    const T d2 = t - T(2.0);
    const T d3 = t - T(3.0);

    const T wm2 = (T(-1.0) / T(120.0)) * dm1 * d0 * d1 * d2 * d3;
    const T wm1 = (T(1.0) / T(24.0)) * dm2 * d0 * d1 * d2 * d3;
    const T w0 = (T(-1.0) / T(12.0)) * dm2 * dm1 * d1 * d2 * d3;
    const T w1 = (T(1.0) / T(12.0)) * dm2 * dm1 * d0 * d2 * d3;
    const T w2 = (T(-1.0) / T(24.0)) * dm2 * dm1 * d0 * d1 * d3;
    const T w3 = (T(1.0) / T(120.0)) * dm2 * dm1 * d0 * d1 * d2;

    return wm2 * ym2 + wm1 * ym1 + w0 * y0 + w1 * y1 + w2 * y2 + w3 * y3;
}

enum class DelayInterpolation
{
    Linear,
    Hermite3,
    BSpline3,
    Lagrange5
};

template <typename T, std::size_t Capacity>
class DelayLine
{
    static_assert(Capacity >= 8 && (Capacity & (Capacity - 1)) == 0, "Capacity must be a power of two >= 8");

public:
    static constexpr std::size_t kCapacity = Capacity;
    static constexpr std::size_t kMask = Capacity - 1;

    void Clear() noexcept
    {
        buffer_.fill(T(0));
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

    T ReadLinear(T delaySamples) const noexcept
    {
        constexpr std::size_t maxBase = Capacity - 2;
        const T safe = ClampDelay(delaySamples, T(0), static_cast<T>(maxBase));
        const std::size_t base = math::Min(static_cast<std::size_t>(safe), maxBase);
        const T frac = safe - static_cast<T>(base);
        return InterpolateLinear(ReadTap(base), ReadTap(base + 1), frac);
    }

    T ReadHermite3(T delaySamples) const noexcept
    {
        constexpr std::size_t maxBase = Capacity - 3;
        const T safe = ClampDelay(delaySamples, T(1), static_cast<T>(maxBase));
        const std::size_t base = math::Clamp(static_cast<std::size_t>(safe), std::size_t(1), maxBase);
        const T frac = safe - static_cast<T>(base);
        return InterpolateHermite3(ReadTap(base - 1), ReadTap(base), ReadTap(base + 1), ReadTap(base + 2), frac);
    }

    T ReadBSpline3(T delaySamples) const noexcept
    {
        constexpr std::size_t maxBase = Capacity - 3;
        const T safe = ClampDelay(delaySamples, T(1), static_cast<T>(maxBase));
        const std::size_t base = math::Clamp(static_cast<std::size_t>(safe), std::size_t(1), maxBase);
        const T frac = safe - static_cast<T>(base);
        return InterpolateBSpline3(ReadTap(base - 1), ReadTap(base), ReadTap(base + 1), ReadTap(base + 2), frac);
    }

    T ReadLagrange5(T delaySamples) const noexcept
    {
        constexpr std::size_t maxBase = Capacity - 4;
        const T safe = ClampDelay(delaySamples, T(2), static_cast<T>(maxBase));
        const std::size_t base = math::Clamp(static_cast<std::size_t>(safe), std::size_t(2), maxBase);
        const T frac = safe - static_cast<T>(base);
        return InterpolateLagrange5(ReadTap(base - 2), ReadTap(base - 1), ReadTap(base), ReadTap(base + 1),
                                    ReadTap(base + 2), ReadTap(base + 3), frac);
    }

    T Read(T delaySamples, DelayInterpolation mode = DelayInterpolation::Hermite3) const noexcept
    {
        switch (mode)
        {
            case DelayInterpolation::Linear:
                return ReadLinear(delaySamples);
            case DelayInterpolation::Hermite3:
                return ReadHermite3(delaySamples);
            case DelayInterpolation::BSpline3:
                return ReadBSpline3(delaySamples);
            case DelayInterpolation::Lagrange5:
                return ReadLagrange5(delaySamples);
        }
        return ReadHermite3(delaySamples);
    }

private:
    static T ClampDelay(T delaySamples, T minDelay, T maxDelay) noexcept
    {
        if (!math::IsFinite(delaySamples))
            return delaySamples > T(0) ? maxDelay : minDelay;
        return math::Clamp(delaySamples, minDelay, maxDelay);
    }

    std::array<T, Capacity> buffer_ {};
    std::size_t writeIndex_ = 0;
};

} // namespace protocodus::dsp::filters
