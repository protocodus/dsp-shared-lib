#pragma once

// Tuning and history operations for a string with one explicit delay line
// and a separate first trip from the pluck to the bridge.
#include "ProtocodusDSP/Filters/Thiran.h"

#include <algorithm>
#include <cstddef>

namespace protocodus::dsp::filters {

// Keep the section close to a pure two-sample delay. On short loops a
// phase jump between taps would leave a gap in the tuning solve. Use the
// same first/second-order crossover for the design and the live reader.
// samples is a positive, finite delay within the line's integer range.
inline int WaveguideLineTap(double samples, double firstOrderLimit) noexcept
{
    if (!math::IsFinite(samples) || !math::IsFinite(firstOrderLimit))
        return 1;
    if (samples < 8.0)
    {
        const double shifted = math::Clamp(samples - firstOrderLimit, 0.0, 2147483520.0);
        return std::max(1, math::CeilToInt(shifted));
    }
    return Thiran2DelayAnchor(samples, 1.3);
}

// Phase terms for one frequency, all in radians. A change of line length
// affects only the tap and the Thiran section. Keep the two fixed offsets
// separate to preserve rounding in the one-cycle comparison.
struct WaveguideLineTuning
{
    double omega; // radians/sample
    double filterLag;
    double reflectionLead;
    double firstOrderLimit; // total delay in samples at the order change

    // phase(order, a1, a2, omega) supplies the instrument's phase convention.
    template <class Phase>
    double Lag(double samples, const Phase& phase) const noexcept
    {
        const int whole = WaveguideLineTap(samples, firstOrderLimit);
        const double fraction = samples - whole;
        const int order = samples <= firstOrderLimit ? 1 : 2;
        double a1 = 0.0, a2 = 0.0;
        if (order == 1)
            a1 = Thiran1Coefficient(fraction);
        else
            Thiran2Coefficients(fraction, a1, a2);
        return omega * whole + phase(order, a1, a2, omega) + filterLag - reflectionLead;
    }

    // One round trip at the fundamental. Choose a monotone interval with
    // 1 < lower <= upper. Out-of-range solutions saturate at an endpoint.
    template <class Phase>
    double Solve(double lower, double upper, const Phase& phase) const noexcept
    {
        for (int i = 0; i < 60; ++i)
        {
            const double middle = 0.5 * (lower + upper);
            if (middle == lower || middle == upper)
                return middle;
            if (Lag(middle, phase) < math::kTwoPi)
                lower = middle;
            else
                upper = middle;
        }
        return 0.5 * (lower + upper);
    }
};

// Non-owning operations on equal-length float rings. Capacity is the
// logical size, independent of padding or how the instrument stores them.
// Cursors and lengths are in samples. No state is added to a voice.
template <int Capacity>
struct WaveguideHistory
{
    static_assert(Capacity > 0 && (Capacity & (Capacity - 1)) == 0,
                  "Waveguide ring capacity must be a power of two");

    static void ClearSpan(float* ring, int start, int count) noexcept
    {
        start &= Capacity - 1;
        count = std::clamp(count, 0, Capacity);
        const int first = std::min(count, Capacity - start);
        std::fill_n(ring + start, first, 0.0f);
        std::fill_n(ring, count - first, 0.0f);
    }

    // Pending writes lie ahead of the old cursor. Only history behind
    // the destination cursor can be read after a stop or reset. The caller
    // must cover the longest tap including its past inputs in reach.
    static void Clear(float* line, float* pending, int& write, int& pendingAhead,
                      int reach, bool rewind) noexcept
    {
        ClearSpan(pending, write, pendingAhead);
        pendingAhead = 0;
        if (rewind)
            write = 0;
        reach = std::clamp(reach, 0, Capacity);
        ClearSpan(line, write - reach, reach);
    }

    // Add a centred first trip, preserving any overlapping excitation.
    // Energy uses the double wave before float storage. A zero window
    // skips energy accounting. Returns the first centred sample for preload.
    // wave contains count samples, count and window are in [0, Capacity],
    // and both write cursors are in [0, Capacity).
    template <class Energy>
    static double AddFirstTrip(const double* wave, int count, double mean,
                               float* pending, int write, int& pendingAhead,
                               float* squares, int squaresWrite, int window,
                               const Energy& energy) noexcept
    {
        for (int i = 0; i < count; ++i)
        {
            const double value = wave[i] - mean;
            pending[(write + i) & (Capacity - 1)] += static_cast<float>(value);
            if (i < window)
                squares[(squaresWrite - window + i) & (Capacity - 1)] += energy(value);
        }
        pendingAhead = std::max(pendingAhead, count);
        return count > 0 ? wave[0] - mean : 0.0;
    }

    // One period of squared wave velocity, newest sample first. The next
    // write is in [0, Capacity), both window lengths in [1, Capacity].
    // Rebuild after a pluck or any other direct edits to the history.
    static double EnergySum(const float* squares, int write, int window) noexcept
    {
        double sum = 0.0;
        for (int k = 1; k <= window; ++k)
            sum += squares[(write - k) & (Capacity - 1)];
        return sum;
    }

    // Follow pitch changes by updating only the trailing edge. The caller
    // keeps history valid through the longest period it may request.
    static void ResizeEnergyWindow(const float* squares, int write, int target,
                                   int& window, double& sum) noexcept
    {
        while (window < target)
        {
            ++window;
            sum += squares[(write - window) & (Capacity - 1)];
        }
        while (window > target)
        {
            sum = std::max(0.0, sum - squares[(write - window) & (Capacity - 1)]);
            --window;
        }
    }

    // The instrument applies its own silence floor before passing square.
    // Read before replacing the slot, including at a full-ring period.
    static void PushEnergy(float* squares, int& write, int window, double& sum, float square) noexcept
    {
        const float leaving = squares[(write - window) & (Capacity - 1)];
        sum = std::max(0.0, sum + static_cast<double>(square) - leaving);
        squares[write] = square;
        write = (write + 1) & (Capacity - 1);
    }

    // The line writer advances the shared cursor after both reads.
    static float Consume(float* pending, int write, int& pendingAhead) noexcept
    {
        if (pendingAhead <= 0)
            return 0.0f;
        --pendingAhead;
        const float value = pending[write];
        pending[write] = 0.0f;
        return value;
    }
};

} // namespace protocodus::dsp::filters
