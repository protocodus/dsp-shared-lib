#pragma once

// A spatial tap on counter-propagating circular rails. Right-going waves
// use decreasing indices, left-going waves increasing ones. A point force
// uses the same four coefficients for injection and readout. A pickup can
// supply a wider aperture by setting base and all eight weights directly.

#include "ProtocodusDSP/Filters/DelayLine.h"

#include <array>
#include <cstddef>

namespace protocodus::dsp::filters {

template <int Width = 4>
struct WaveguideTap
{
    static_assert(Width == 4 || Width == 8, "four or eight sample footprint required");
    using Pair = math::Float2Fast;

    int base = Width / 2 - 1;
    float weight[Width] {};

    constexpr WaveguideTap() noexcept { weight[Width / 2 - 1] = 1.0f; }

    // Position in samples along the string, within the usable rail.
    static WaveguideTap Lagrange3(double position) noexcept
    {
        static_assert(Width == 4, "a cubic point contact spans four samples");
        WaveguideTap tap;
        if (!math::IsFinite(position))
            return tap;
        const double clamped = math::Clamp(position, -2147483500.0, 2147483500.0);
        const int whole = math::FloorToInt(clamped);
        tap.base = whole - 1;
        double w[4] {};
        Lagrange3Weights(clamped - static_cast<double>(whole), w);
        for (int i = 0; i < 4; ++i)
            tap.weight[i] = static_cast<float>(w[i]);
        return tap;
    }

    template <std::size_t Size>
    float ReadRight(const std::array<float, Size>& rail, int origin) const noexcept
    {
        return Read<-1>(rail, origin - base);
    }

    template <std::size_t Size>
    float ReadLeft(const std::array<float, Size>& rail, int origin) const noexcept
    {
        return Read<1>(rail, origin + base);
    }

    template <std::size_t Size>
    void Inject(std::array<float, Size>& right, std::array<float, Size>& left,
                int rightOrigin, int leftOrigin, float velocity) const noexcept
    {
        constexpr int mask = Mask<Size>();
        const int r = (rightOrigin - base) & mask;
        const int l = (leftOrigin + base) & mask;
        if (r >= Width - 1 && l <= mask - (Width - 1))
        {
            float* const pr = right.data() + r;
            float* const pl = left.data() + l;
            // The same impulse enters the two disjoint rails in opposite
            // directions. Load and add four adjacent samples at a time.
            using Four = math::Float4;
            for (int j = 0; j < Width; j += 4)
            {
                const auto w = Four::Load(weight + j);
                const auto reverse = Four::Of(w[3], w[2], w[1], w[0]);
                const auto v = Four::Splat(velocity);
                math::MulAdd(Four::Load(pr - j - 3), reverse, v).Store(pr - j - 3);
                math::MulAdd(Four::Load(pl + j), w, v).Store(pl + j);
            }
            return;
        }
        for (int j = 0; j < Width; ++j)
        {
            right[static_cast<std::size_t>((r - j) & mask)] += weight[j] * velocity;
            left[static_cast<std::size_t>((l + j) & mask)] += weight[j] * velocity;
        }
    }

    // Both planes share a spatial kernel. Sum each rail in tap order and
    // combine the two directions only at the end.
    template <std::size_t Size>
#if defined(__clang__) || defined(__GNUC__)
    __attribute__((always_inline))
#elif defined(_MSC_VER)
    __forceinline
#endif
    Pair ReadPair(int rightOrigin, int leftOrigin,
                  const std::array<float, Size>& rightA, const std::array<float, Size>& leftA,
                  const std::array<float, Size>& rightB, const std::array<float, Size>& leftB) const noexcept
    {
        constexpr int mask = Mask<Size>();
        const int r = (rightOrigin - base) & mask;
        const int l = (leftOrigin + base) & mask;
        if (r >= Width - 1 && l <= mask - (Width - 1))
        {
            // Load four contiguous samples on each rail. Transpose the
            // products before summing so each lane accumulates one rail
            // left to right, even across the two halves of a wide pickup.
            using Four = math::Float4;
            const auto group = [&](int offset, Four previous) {
                const auto w = Four::Load(weight + offset);
                const auto* a = rightA.data() + r - offset;
                const auto* b = rightB.data() + r - offset;
                auto t0 = Four::Of(a[0], a[-1], a[-2], a[-3]) * w;
                auto t1 = Four::Of(b[0], b[-1], b[-2], b[-3]) * w;
                auto t2 = Four::Load(leftA.data() + l + offset) * w;
                auto t3 = Four::Load(leftB.data() + l + offset) * w;
                math::Transpose4x4(t0, t1, t2, t3);
                if (offset > 0) t0 = previous + t0;
                return t0 + t1 + t2 + t3;
            };
            auto result = group(0, Four{});
            if constexpr (Width == 8) result = group(4, result);
            return Pair::Of(result[0] + result[2], result[1] + result[3]);
        }
        return Sum<-1>(rightA, rightB, r) + Sum<1>(leftA, leftB, l);
    }

private:
    template <std::size_t Size>
    static constexpr int Mask() noexcept
    {
        static_assert(Size >= Width && (Size & (Size - 1)) == 0, "power-of-two rail required");
        return static_cast<int>(Size - 1);
    }

    template <int Step, std::size_t Size>
    float Read(const std::array<float, Size>& rail, int origin) const noexcept
    {
        static_assert(Width == 4, "a cubic point contact spans four samples");
        constexpr int mask = Mask<Size>();
        const int index = origin & mask;
        if (Step < 0 ? index >= 3 : index <= mask - 3)
        {
            const float* ptr = rail.data() + index;
            return weight[0] * ptr[0] + weight[1] * ptr[Step]
                 + weight[2] * ptr[2 * Step] + weight[3] * ptr[3 * Step];
        }
        return weight[0] * rail[static_cast<std::size_t>(index)]
             + weight[1] * rail[static_cast<std::size_t>((index + Step) & mask)]
             + weight[2] * rail[static_cast<std::size_t>((index + 2 * Step) & mask)]
             + weight[3] * rail[static_cast<std::size_t>((index + 3 * Step) & mask)];
    }

    template <int Step, std::size_t Size>
    Pair Sum(const std::array<float, Size>& a, const std::array<float, Size>& b, int origin) const noexcept
    {
        const auto first = static_cast<std::size_t>(origin);
        Pair result = Pair::Splat(weight[0]) * Pair::Of(a[first], b[first]);
        for (int j = 1; j < Width; ++j)
        {
            const int pos = origin + j * Step;
            const auto idx = static_cast<std::size_t>(pos & Mask<Size>());
            result += Pair::Splat(weight[j]) * Pair::Of(a[idx], b[idx]);
        }
        return result;
    }
};

} // namespace protocodus::dsp::filters
