#pragma once

// Exact piecewise-linear dyadic homeomorphisms on [0, 1] from Thompson's
// group F: strictly monotone bijections whose breakpoints are dyadic rationals
// k / 2^m and whose segment slopes are exact powers of two (..., 1/4, 1/2, 1,
// 2, 4, ...).
//
// Evaluating phi(phase) warps a periodic bar/cycle buffer or oscillator phase
// so every slice runs at an exact musical octave ratio while keeping exact
// boundary lock phi(0) = 0 and phi(1) = 1 (zero tempo drift). Because elements
// form a group under composition and inversion, Invert(phi) or Inverse(y)
// algebraically un-warps any signal or trajectory back to its original timeline.
//
// [reported] Source: https://github.com/openai/math (family 248:
// https://github.com/openai/math/blob/main/CONTENTS.md#family-248).
// R. J. Thompson (1965); J. W. Cannon, W. J. Floyd, W. R. Parry (1996),
// "Introductory notes on Richard Thompson's groups", Enseign. Math. 42
// (non-amenability established in family 248, exponential word diversity).
//
// Header-only C++17, zero <cmath>/<cstring>, zero RT allocations, alignof <= 8.

#include "ProtocodusDSP/Math/Builtins.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace protocodus::dsp::control {

template <int MaxKnots = 64>
class DyadicWarp
{
    static_assert(MaxKnots >= 5 && MaxKnots <= 256, "DyadicWarp MaxKnots must lie in [5, 256]");

public:
    static constexpr int kMaxKnots = MaxKnots;

    DyadicWarp() noexcept { SetIdentity(); }

    void SetIdentity() noexcept
    {
        count_ = 2;
        x_[0] = 0.0;
        y_[0] = 0.0;
        x_[1] = 1.0;
        y_[1] = 1.0;
        slope_[0] = 1.0;
    }

    static DyadicWarp Identity() noexcept
    {
        DyadicWarp w;
        return w;
    }

    // Standard Thompson F generator x_0:
    //   [0, 1/2] -> [0, 1/4]   (slope 1/2)
    //   [1/2, 3/4] -> [1/4, 1/2] (slope 1)
    //   [3/4, 1] -> [1/2, 1]   (slope 2)
    static DyadicWarp GeneratorX0() noexcept
    {
        DyadicWarp w;
        w.count_ = 4;
        w.x_[0] = 0.0;   w.y_[0] = 0.0;
        w.x_[1] = 0.5;   w.y_[1] = 0.25;
        w.x_[2] = 0.75;  w.y_[2] = 0.5;
        w.x_[3] = 1.0;   w.y_[3] = 1.0;
        w.RecomputeSlopes();
        return w;
    }

    // Standard Thompson F generator x_1 (acts as identity on [0, 1/2]):
    //   [0, 1/2]   -> [0, 1/2]   (slope 1)
    //   [1/2, 3/4] -> [1/2, 5/8] (slope 1/2)
    //   [3/4, 7/8] -> [5/8, 3/4] (slope 1)
    //   [7/8, 1]   -> [3/4, 1]   (slope 2)
    static DyadicWarp GeneratorX1() noexcept
    {
        DyadicWarp w;
        w.count_ = 5;
        w.x_[0] = 0.0;   w.y_[0] = 0.0;
        w.x_[1] = 0.5;   w.y_[1] = 0.5;
        w.x_[2] = 0.75;  w.y_[2] = 0.625;
        w.x_[3] = 0.875; w.y_[3] = 0.75;
        w.x_[4] = 1.0;   w.y_[4] = 1.0;
        w.RecomputeSlopes();
        return w;
    }

    // Algebraic inverse phi^{-1}: swaps x and y coordinates and inverts segment slopes.
    static bool Invert(const DyadicWarp& in, DyadicWarp& out) noexcept
    {
        if (in.count_ < 2 || in.count_ > kMaxKnots)
            return false;
        DyadicWarp tmp;
        tmp.count_ = in.count_;
        for (int i = 0; i < in.count_; ++i)
        {
            const std::size_t idx = static_cast<std::size_t>(i);
            tmp.x_[idx] = in.y_[idx];
            tmp.y_[idx] = in.x_[idx];
        }
        tmp.RecomputeSlopes();
        out = tmp;
        return true;
    }

    // Exact composition out(x) = outer(inner(x)). Returns false without touching `out`
    // if the simplified merged knot count exceeds kMaxKnots.
    static bool Compose(const DyadicWarp& outer, const DyadicWarp& inner, DyadicWarp& out) noexcept
    {
        constexpr int kScratchCap = 2 * kMaxKnots;
        std::array<double, static_cast<std::size_t>(kScratchCap)> mergedX {};
        int mergedCount = 0;

        int ia = 0;
        int ib = 0;
        const int na = inner.count_;
        const int nb = outer.count_;

        auto pushUnique = [&](double xVal) noexcept {
            const double xc = math::Clamp(xVal, 0.0, 1.0);
            if (mergedCount > 0 && math::Abs(xc - mergedX[static_cast<std::size_t>(mergedCount - 1)]) <= 1.0e-13)
                return;
            if (mergedCount < kScratchCap)
                mergedX[static_cast<std::size_t>(mergedCount++)] = xc;
        };

        while (ia < na || ib < nb)
        {
            const double xa = (ia < na) ? inner.x_[static_cast<std::size_t>(ia)] : 2.0;
            const double xb = (ib < nb) ? inner.Inverse(outer.x_[static_cast<std::size_t>(ib)]) : 2.0;
            if (xa <= xb)
            {
                pushUnique(xa);
                ++ia;
            }
            else
            {
                pushUnique(xb);
                ++ib;
            }
        }

        if (mergedCount < 2)
            return false;
        mergedX[0] = 0.0;
        mergedX[static_cast<std::size_t>(mergedCount - 1)] = 1.0;

        std::array<double, static_cast<std::size_t>(kScratchCap)> mergedY {};
        mergedY[0] = 0.0;
        mergedY[static_cast<std::size_t>(mergedCount - 1)] = 1.0;
        for (int i = 1; i + 1 < mergedCount; ++i)
        {
            const std::size_t idx = static_cast<std::size_t>(i);
            mergedY[idx] = outer.Evaluate(inner.Evaluate(mergedX[idx]));
        }

        // Prune collinear interior knots where left and right segment slopes match.
        DyadicWarp compact;
        compact.x_[0] = 0.0;
        compact.y_[0] = 0.0;
        int outCount = 1;
        for (int i = 1; i + 1 < mergedCount; ++i)
        {
            const std::size_t prevIdx = static_cast<std::size_t>(outCount - 1);
            const std::size_t curIdx = static_cast<std::size_t>(i);
            const std::size_t nextIdx = static_cast<std::size_t>(i + 1);
            const double dxL = mergedX[curIdx] - compact.x_[prevIdx];
            const double dxR = mergedX[nextIdx] - mergedX[curIdx];
            if (dxL <= 1.0e-13 || dxR <= 1.0e-13)
                continue;
            const double sL = (mergedY[curIdx] - compact.y_[prevIdx]) / dxL;
            const double sR = (mergedY[nextIdx] - mergedY[curIdx]) / dxR;
            if (math::Abs(sL - sR) <= 1.0e-10 * math::Max(1.0, math::Max(sL, sR)))
                continue;
            if (outCount + 1 >= kMaxKnots)
                return false;
            compact.x_[static_cast<std::size_t>(outCount)] = mergedX[curIdx];
            compact.y_[static_cast<std::size_t>(outCount)] = mergedY[curIdx];
            ++outCount;
        }
        compact.x_[static_cast<std::size_t>(outCount)] = 1.0;
        compact.y_[static_cast<std::size_t>(outCount)] = 1.0;
        compact.count_ = outCount + 1;
        compact.RecomputeSlopes();
        out = compact;
        return true;
    }

    // Raises `base` to integer `exponent` (negative exponents invert first, 0 gives Identity).
    static bool Power(const DyadicWarp& base, int exponent, DyadicWarp& out) noexcept
    {
        if (exponent == 0)
        {
            out = Identity();
            return true;
        }
        DyadicWarp step;
        int count = exponent;
        if (exponent < 0)
        {
            if (!Invert(base, step))
                return false;
            const unsigned absExp = 0u - static_cast<unsigned>(exponent);
            if (absExp > 4096u)
                return false;
            count = static_cast<int>(absExp);
        }
        else
        {
            step = base;
        }

        DyadicWarp acc = Identity();
        DyadicWarp next;
        for (int i = 0; i < count; ++i)
        {
            if (!Compose(step, acc, next))
                return false;
            acc = next;
        }
        out = acc;
        return true;
    }

    // Builds a composition from generator tokens (left-to-right application order,
    // i.e., tokens[0] applied first, tokens[length - 1] last):
    //   +1 = x_0, -1 = x_0^{-1}, +2 = x_1, -2 = x_1^{-1}, 0 = identity.
    static bool FromWord(const std::int8_t* tokens, int length, DyadicWarp& out) noexcept
    {
        if (length < 0 || (length > 0 && tokens == nullptr))
            return false;
        const DyadicWarp x0 = GeneratorX0();
        const DyadicWarp x1 = GeneratorX1();
        DyadicWarp x0Inv;
        DyadicWarp x1Inv;
        Invert(x0, x0Inv);
        Invert(x1, x1Inv);

        DyadicWarp acc = Identity();
        DyadicWarp next;
        for (int i = 0; i < length; ++i)
        {
            const int tok = static_cast<int>(tokens[i]);
            const DyadicWarp* gen = nullptr;
            if (tok == 0)
                continue;
            if (tok == 1)
                gen = &x0;
            else if (tok == -1)
                gen = &x0Inv;
            else if (tok == 2)
                gen = &x1;
            else if (tok == -2)
                gen = &x1Inv;
            else
                return false;
            if (!Compose(*gen, acc, next))
                return false;
            acc = next;
        }
        out = acc;
        return true;
    }

    // Evaluates phi(x) on [0, 1]. Non-finite returns 0.0; values outside [0, 1] clamp.
    [[nodiscard]] double Evaluate(double x) const noexcept
    {
        if (!math::IsFinite(x))
            return 0.0;
        if (x <= 0.0)
            return 0.0;
        if (x >= 1.0)
            return 1.0;
        const int seg = FindSegment(x_, x);
        const std::size_t idx = static_cast<std::size_t>(seg);
        return y_[idx] + (x - x_[idx]) * slope_[idx];
    }

    // Evaluates phi^{-1}(y) on [0, 1]. Exact inverse of Evaluate(x).
    [[nodiscard]] double Inverse(double y) const noexcept
    {
        if (!math::IsFinite(y))
            return 0.0;
        if (y <= 0.0)
            return 0.0;
        if (y >= 1.0)
            return 1.0;
        const int seg = FindSegment(y_, y);
        const std::size_t idx = static_cast<std::size_t>(seg);
        const double dy = y_[idx + 1u] - y_[idx];
        const double dx = x_[idx + 1u] - x_[idx];
        return (dy > 0.0) ? (x_[idx] + (y - y_[idx]) * (dx / dy)) : x_[idx];
    }

    // Returns the local derivative (playback rate multiplier, an exact power of two)
    // at phase x in [0, 1]. Non-finite returns 1.0.
    [[nodiscard]] double SlopeAt(double x) const noexcept
    {
        if (!math::IsFinite(x))
            return 1.0;
        const double xc = math::Clamp(x, 0.0, 1.0);
        return slope_[static_cast<std::size_t>(FindSegment(x_, xc))];
    }

    int KnotCount() const noexcept { return count_; }
    double KnotX(int index) const noexcept
    {
        return (index >= 0 && index < count_) ? x_[static_cast<std::size_t>(index)] : 0.0;
    }
    double KnotY(int index) const noexcept
    {
        return (index >= 0 && index < count_) ? y_[static_cast<std::size_t>(index)] : 0.0;
    }

private:
    int FindSegment(const std::array<double, static_cast<std::size_t>(kMaxKnots)>& coords,
                    double value) const noexcept
    {
        int lo = 0;
        int hi = count_ - 2;
        while (lo < hi)
        {
            const int mid = lo + ((hi - lo + 1) >> 1);
            if (coords[static_cast<std::size_t>(mid)] <= value)
                lo = mid;
            else
                hi = mid - 1;
        }
        return lo;
    }

    void RecomputeSlopes() noexcept
    {
        for (int i = 0; i + 1 < count_; ++i)
        {
            const std::size_t idx = static_cast<std::size_t>(i);
            const double dx = x_[idx + 1u] - x_[idx];
            slope_[idx] = (dx > 0.0) ? ((y_[idx + 1u] - y_[idx]) / dx) : 1.0;
        }
    }

    int count_ = 2;
    std::array<double, static_cast<std::size_t>(kMaxKnots)> x_ {};
    std::array<double, static_cast<std::size_t>(kMaxKnots)> y_ {};
    std::array<double, static_cast<std::size_t>(kMaxKnots)> slope_ {};
};

static_assert(alignof(DyadicWarp<64>) <= 8, "DyadicWarp alignment must stay <= 8 bytes for Rack heap");

} // namespace protocodus::dsp::control
