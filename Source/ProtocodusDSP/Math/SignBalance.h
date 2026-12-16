#pragma once

// Chooses a polarity (+1 or -1) for each of a set of signals so that their sum
// peaks as low as it can: a modal bank's modes, a chord's partials, a
// reverb's input taps, the voices of a unison. Polarity is inaudible on one
// component and free at run time; it only decides how the components stack.
// Summed in phase, N components peak N times one of them; with the signs
// chosen here the same bank keeps its energy and loses the stacked peak, so a
// limiter after it works less and a strike can be louder before it clips.
//
// Setup-time only (O(count * dims) a sweep). Nothing is allocated: the caller
// owns the rows, the signs and one row of scratch.
//
// Method: [reported] the vector-balancing problem. Steinitz-type lemmas
// (Barany and Grinberg 1981; a bound of this kind is machine-checked in
// openai/math family 097, 2026) prove that signs with a sum bounded by the
// dimension alone exist, but give no fast way to find them. This is the
// practical form: a greedy pass that gives each row the sign that leaves the
// lower running peak, then sweeps that flip any single sign that lowers the
// peak further, until none does. It finds a single-flip local optimum, not
// the global one, and is never worse than every sign positive.
//
// Header-only C++17, zero <cmath>/<cstring>, alignof <= 8.

#include "ProtocodusDSP/Math/Builtins.h"

#include <cstddef>
#include <cstdint>

namespace protocodus::dsp::math {

namespace detail {

// A non-finite sample carries no usable level, so it counts as silence.
inline float BalanceEntry(float v) noexcept { return IsFinite(v) ? v : 0.0f; }

// Peak of sum + scale * row.
inline float BalancePeak(const float* sum, const float* row, float scale, int dims) noexcept
{
    float peak = 0.0f;
    for (int d = 0; d < dims; ++d)
    {
        const float a = Abs(sum[d] + scale * BalanceEntry(row[d]));
        if (a > peak)
            peak = a;
    }
    return peak;
}

inline void BalanceAdd(float* sum, const float* row, float scale, int dims) noexcept
{
    for (int d = 0; d < dims; ++d)
        sum[d] += scale * BalanceEntry(row[d]);
}

} // namespace detail

// `rows` holds `count` signals of `dims` samples each, row after row: each
// component as it reaches the output (its level and phase applied), sampled
// over the stretch where the peak matters, usually the attack. Writes +1 or
// -1 for each row to `signs`, leaves the balanced sum in `sum` (`dims`
// floats of caller scratch) and returns its peak. `maxSweeps` bounds the
// refinement; it stops sooner when a sweep flips nothing. Rows given loudest
// first balance best, because the greedy pass then places the small ones
// into the gaps the large ones leave.
inline float BalanceSigns(const float* rows, int count, int dims,
                          std::int8_t* signs, float* sum, int maxSweeps = 4) noexcept
{
    if (rows == nullptr || signs == nullptr || count <= 0)
        return 0.0f;
    if (sum == nullptr || dims <= 0)
    {
        for (int i = 0; i < count; ++i)
            signs[i] = 1;
        return 0.0f;
    }
    const std::size_t stride = static_cast<std::size_t>(dims);

    // The bar to beat: every sign positive.
    for (int d = 0; d < dims; ++d)
        sum[d] = 0.0f;
    for (int i = 0; i < count; ++i)
        detail::BalanceAdd(sum, rows + static_cast<std::size_t>(i) * stride, 1.0f, dims);
    const float allPositive = detail::BalancePeak(sum, rows, 0.0f, dims);

    for (int d = 0; d < dims; ++d)
        sum[d] = 0.0f;
    for (int i = 0; i < count; ++i)
    {
        const float* row = rows + static_cast<std::size_t>(i) * stride;
        const bool plus = detail::BalancePeak(sum, row, 1.0f, dims) <= detail::BalancePeak(sum, row, -1.0f, dims);
        signs[i] = plus ? std::int8_t { 1 } : std::int8_t { -1 };
        detail::BalanceAdd(sum, row, plus ? 1.0f : -1.0f, dims);
    }
    float peak = detail::BalancePeak(sum, rows, 0.0f, dims);

    if (!(peak <= allPositive))
    {
        for (int d = 0; d < dims; ++d)
            sum[d] = 0.0f;
        for (int i = 0; i < count; ++i)
        {
            signs[i] = 1;
            detail::BalanceAdd(sum, rows + static_cast<std::size_t>(i) * stride, 1.0f, dims);
        }
        peak = allPositive;
    }

    for (int sweep = 0; sweep < maxSweeps; ++sweep)
    {
        bool flipped = false;
        for (int i = 0; i < count; ++i)
        {
            const float* row = rows + static_cast<std::size_t>(i) * stride;
            const float away = -2.0f * static_cast<float>(signs[i]);
            const float trial = detail::BalancePeak(sum, row, away, dims);
            if (trial < peak)
            {
                detail::BalanceAdd(sum, row, away, dims);
                signs[i] = static_cast<std::int8_t>(-signs[i]);
                // The running sum is the truth from here on, rounding included.
                peak = detail::BalancePeak(sum, row, 0.0f, dims);
                flipped = true;
            }
        }
        if (!flipped)
            break;
    }
    return peak;
}

} // namespace protocodus::dsp::math
