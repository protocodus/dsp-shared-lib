#pragma once

// A fixed upper bound on storage with a sample-rate dependent working set.
// No allocations. The active prefix of each history is a power-of-two ring.
#include "ProtocodusDSP/Filters/Thiran.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <type_traits>

namespace protocodus::dsp::filters {

template <std::size_t Capacity, std::size_t Initial = Capacity / 4>
class ActiveDelayHistory
{
    static_assert(Capacity && (Capacity & (Capacity - 1)) == 0, "Power-of-two capacity required");
    static_assert(Initial && Initial <= Capacity && (Initial & (Initial - 1)) == 0,
                  "Initial length must be a power of two within capacity");

public:
    ActiveDelayHistory() noexcept : values_ {} {}
    ActiveDelayHistory(const ActiveDelayHistory& other) noexcept : mask_(other.mask_)
    {
        std::copy_n(other.begin(), size(), begin());
    }

    ActiveDelayHistory& operator=(const ActiveDelayHistory& other) noexcept
    {
        if (this != &other)
        {
            mask_ = other.mask_;
            std::copy_n(other.begin(), size(), begin());
        }
        return *this;
    }

    // Reject invalid sizes without touching the old history. A valid
    // change clears the full new span before a larger ring can expose it.
    bool prepareSize(std::size_t samples) noexcept
    {
        if (!samples || samples > Capacity || (samples & (samples - 1)) != 0)
            return false;
        mask_ = samples - 1;
        fill(0.0f);
        return true;
    }

    std::size_t size() const noexcept { return mask_ + 1; }
    float& operator[](std::size_t index) noexcept { return values_[index & mask_]; }
    const float& operator[](std::size_t index) const noexcept { return values_[index & mask_]; }
    float* data() noexcept { return values_.data(); }
    const float* data() const noexcept { return values_.data(); }
    float* begin() noexcept { return data(); }
    const float* begin() const noexcept { return data(); }
    float* end() noexcept { return begin() + size(); }
    const float* end() const noexcept { return begin() + size(); }
    void fill(float value) noexcept { std::fill_n(begin(), size(), value); }

private:
    // A copy must not zero the dormant suffix. Only the default constructor
    // initializes the full allocation.
    std::array<float, Capacity> values_;
    std::size_t mask_ = Initial - 1;
};

// Fixed direct and reflected paths from a contact to the bridge. Apply the
// integer delays before the allpasses. Retuning starts a fresh packet.
template <int Capacity, bool RateSized = false>
struct WaveguideTravel
{
    static_assert(Capacity >= 4 && (Capacity & (Capacity - 1)) == 0,
                  "Power-of-two capacity of at least four required");
    using History = std::conditional_t<RateSized, ActiveDelayHistory<Capacity>, std::array<float, Capacity>>;
    History history {};
    std::array<ThiranDelayTap, 2> taps {};
    int writeIndex = 0, historyLength = 0, historyRemaining = 0;
    bool active = false;

    void reset(float directDelay, float reflectedDelay) noexcept
    {
        writeIndex = historyRemaining = 0;
        active = false;
        const int length = static_cast<int>(history.size());
        taps[0].Reset(directDelay, length);
        taps[1].Reset(reflectedDelay, length);
        historyLength = 1 + std::max(taps[0].whole + taps[0].order, taps[1].whole + taps[1].order);

        // Only the suffix behind the write head can be read before it is
        // overwritten. Include both predecessors, even for lower orders.
        const int clear = std::min(length, 2 + std::max(taps[0].whole, taps[1].whole));
        std::fill_n(history.data() + (length - clear), clear, 0.0f);
    }

    std::array<float, 2> process(float source) noexcept
    {
        if (source != 0.0f)
        {
            active = true;
            historyRemaining = historyLength;
        }
        if (!active)
            return {};

        // The active history folds physical offsets to the selected rate.
        const auto write = static_cast<std::size_t>(writeIndex);
        constexpr auto mask = static_cast<std::size_t>(Capacity - 1);
        history[write] = source;
        std::array<float, 2> result {};
        for (std::size_t i = 0; i < taps.size(); ++i)
        {
            auto& tap = taps[i];
            const auto read = write - static_cast<std::size_t>(tap.whole);
            result[i] = tap.Process(history[read & mask], history[(read - 1) & mask],
                                    history[(read - 2) & mask]);
        }
        writeIndex = (writeIndex + 1) & (Capacity - 1);
        if (historyRemaining > 0)
            --historyRemaining;
        if (historyRemaining == 0)
        {
            // Fixed taps have an absolute feedback sum below one. Once all
            // input has passed, these states can never produce a nonzero float.
            constexpr double silent = 0.25 * std::numeric_limits<float>::denorm_min();
            bool quiet = true;
            for (const auto& tap : taps)
                quiet = quiet && math::Abs(tap.y1) <= silent && math::Abs(tap.y2) <= silent;
            if (quiet)
                active = false;
        }
        return result;
    }
};

// Contact packets already travelling toward the bridge survive a repluck
// or a handoff to a retiring voice. Each plane is either a fixed array or
// an ActiveDelayHistory of the same physical capacity. The cursor wraps at
// physical capacity, with active histories folding it to their shorter size.
template <int Capacity, bool RateSized = false>
struct WaveguideArrivals
{
    static_assert(Capacity > 0 && (Capacity & (Capacity - 1)) == 0, "Power-of-two capacity required");
    static constexpr int capacity = Capacity;
    using History = std::conditional_t<RateSized, ActiveDelayHistory<Capacity>, std::array<float, Capacity>>;
    std::array<History, 2> wave {};
    int readIndex = 0, remaining = 0;
    bool overflow = false;

    WaveguideArrivals() noexcept = default;
    WaveguideArrivals(const WaveguideArrivals& other) noexcept { *this = other; }

    WaveguideArrivals& operator=(const WaveguideArrivals& other) noexcept
    {
        if (this != &other)
            Assign<false>(other);
        return *this;
    }

    void moveTo(WaveguideArrivals& retained) noexcept
    {
        if (this != &retained)
            retained.template Assign<true>(*this);
    }

    // Resize the two planes as a unit. Even a shrink while packets are
    // pending must leave a valid (empty) span.
    bool prepareSize(std::size_t samples) noexcept
    {
        if constexpr (RateSized)
        {
            if (!wave[0].prepareSize(samples))
                return false;
            wave[1].prepareSize(samples);
            ResetCursor();
        }
        else
        {
            if (samples != Capacity)
                return false;
            clear();
        }
        return true;
    }

    // Every sample outside the pending span is zero. At most two contiguous
    // spans need clearing per plane, even when the active prefix wraps.
    void clear() noexcept
    {
        if (remaining)
            ClearSamples();
        ResetCursor();
    }

    void add(int offset, float normal, float parallel) noexcept
    {
        if (offset < 0 || static_cast<std::size_t>(offset) >= wave[0].size())
        {
            overflow = true;
            return;
        }
        if (normal == 0.0f && parallel == 0.0f)
            return;
        const auto slot = static_cast<std::size_t>((readIndex + offset) & (Capacity - 1));
        wave[0][slot] += normal;
        wave[1][slot] += parallel;
        remaining = std::max(remaining, offset + 1);
    }

    std::array<float, 2> process() noexcept
    {
        if (!remaining)
            return {};
        const auto slot = static_cast<std::size_t>(readIndex);
        const std::array<float, 2> out { wave[0][slot], wave[1][slot] };
        wave[0][slot] = wave[1][slot] = 0.0f;
        readIndex = (readIndex + 1) & (Capacity - 1);
        --remaining;
        return out;
    }

private:
    // Tiny contacts are cheaper as one direct pass than several bulk
    // calls. A longer pending wave can use contiguous copies on each side
    // of the wrap, without computing a ring index for every sample.
    static constexpr int directLimit = 64;

    void ResetCursor() noexcept
    {
        readIndex = remaining = 0;
        overflow = false;
    }

    void ClearSamples() noexcept
    {
        if (remaining <= directLimit)
        {
            for (int i = 0; i < remaining; ++i)
            {
                const auto slot = static_cast<std::size_t>((readIndex + i) & (Capacity - 1));
                wave[0][slot] = wave[1][slot] = 0.0f;
            }
        }
        else
            Spans([&](std::size_t start, std::size_t count) {
                for (auto& plane : wave)
                    std::fill_n(plane.data() + start, count, 0.0f);
            });
    }

    template <bool Transfer, class Source>
    void Assign(Source& source) noexcept
    {
        if (wave[0].size() != source.wave[0].size())
        {
            // Copying histories also adopts their active size.
            wave = source.wave;
            if constexpr (Transfer)
                source.ClearSamples();
        }
        else
        {
            if (remaining)
                ClearSamples();
            if (source.remaining <= directLimit)
            {
                for (int i = 0; i < source.remaining; ++i)
                {
                    const auto slot = static_cast<std::size_t>((source.readIndex + i) & (Capacity - 1));
                    for (std::size_t p = 0; p < wave.size(); ++p)
                    {
                        wave[p][slot] = source.wave[p][slot];
                        if constexpr (Transfer)
                            source.wave[p][slot] = 0.0f;
                    }
                }
            }
            else
            {
                source.Spans([&](std::size_t start, std::size_t count) {
                    for (std::size_t p = 0; p < wave.size(); ++p)
                        std::copy_n(source.wave[p].data() + start, count, wave[p].data() + start);
                });
                if constexpr (Transfer)
                    source.ClearSamples();
            }
        }
        readIndex = source.readIndex;
        remaining = source.remaining;
        overflow = source.overflow;
        if constexpr (Transfer)
            source.ResetCursor();
    }

    template <class Visit>
    void Spans(Visit visit) const noexcept
    {
        const auto length = wave[0].size();
        const auto start = static_cast<std::size_t>(readIndex) & (length - 1);
        const auto count = static_cast<std::size_t>(remaining);
        const auto first = std::min(count, length - start);
        visit(start, first);
        if (first < count)
            visit(0, count - first);
    }
};

} // namespace protocodus::dsp::filters
