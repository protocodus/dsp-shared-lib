#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace protocodus::dsp::dynamics {

struct LessCompare
{
    template <class T>
    constexpr bool operator()(const T& a, const T& b) const noexcept
    {
        return a < b;
    }
};

struct GreaterCompare
{
    template <class T>
    constexpr bool operator()(const T& a, const T& b) const noexcept
    {
        return a > b;
    }
};

// Monotonic deque tracking the optimal value (minimum under LessCompare,
// maximum under GreaterCompare) during the last `window` frames, including the
// current frame, or across variable-width monotonic index intervals via
// PushAt(index, value) + ExpireBefore(minIndex). Push once per frame with
// `window` in [1, Capacity]; for PushAt/ExpireBefore, callers must keep at most
// `Capacity` active elements in [minIndex, index]. Reset when the window
// changes. Unsigned frame ages work across counter wrap.
template <class Sample, std::size_t Capacity, class Compare = LessCompare>
class SlidingExtrema : private Compare
{
    static_assert(Capacity > 0);

public:
    constexpr SlidingExtrema() noexcept = default;
    constexpr explicit SlidingExtrema(Compare comp) noexcept : Compare(comp) {}

    void Reset() noexcept { first_ = count_ = 0; }

    Sample Push(Sample value, std::uint64_t frame, std::size_t window) noexcept
    {
        if (window == 0)
            return value == value ? value : Sample{};
        while (count_ && frame - entries_[first_].frame >= window)
        {
            first_ = Wrap(first_ + 1);
            --count_;
        }
        return PushEntry(value, frame);
    }

    // Pushes a sample at a monotonic signed 64-bit index without fixed-window
    // auto-expiry; pair with ExpireBefore(minIndex) for variable-width windows
    // (bounding active un-expired entries to at most Capacity).
    Sample PushAt(std::int64_t index, Sample value) noexcept
    {
        return PushEntry(value, static_cast<std::uint64_t>(index));
    }

    // Drops any front entries whose signed 64-bit index is strictly less than minIndex.
    void ExpireBefore(std::int64_t minIndex) noexcept
    {
        while (count_ && static_cast<std::int64_t>(entries_[first_].frame) < minIndex)
        {
            first_ = Wrap(first_ + 1);
            --count_;
        }
    }

    bool Empty() const noexcept { return count_ == 0; }
    std::size_t Count() const noexcept { return count_; }
    Sample Current() const noexcept { return count_ ? entries_[first_].value : Sample{}; }

    // Returns the index/frame stored at the deque front (in Push() mode, the
    // unsigned frame cast to std::int64_t). Callers must check !Empty() first,
    // as an empty deque also returns 0.
    std::int64_t CurrentIndex() const noexcept
    {
        return count_ ? static_cast<std::int64_t>(entries_[first_].frame) : 0;
    }

private:
    Sample PushEntry(Sample value, std::uint64_t frame) noexcept
    {
        // Ignore NaN inputs so a single NaN cannot evict valid entries or seat NaN at front.
        if (!(value == value))
            return Current();
        // A newer equal or better value outlives each entry it displaces.
        const Compare& comp = *this;
        while (count_ && !comp(entries_[Wrap(first_ + count_ - 1)].value, value))
            --count_;
        if (count_ == Capacity)
        {
            first_ = Wrap(first_ + 1);
            --count_;
        }
        entries_[Wrap(first_ + count_)] = {value, frame};
        ++count_;
        return entries_[first_].value;
    }
    static constexpr std::size_t Wrap(std::size_t i) noexcept
    {
        if constexpr ((Capacity & (Capacity - 1)) == 0)
            return i & (Capacity - 1);
        return i < Capacity ? i : i - Capacity;
    }

    struct Entry
    {
        Sample value;
        std::uint64_t frame;
    };
    std::array<Entry, Capacity> entries_ {};
    std::size_t first_ = 0;
    std::size_t count_ = 0;
};

template <class Sample, std::size_t Capacity>
using SlidingMinimum = SlidingExtrema<Sample, Capacity, LessCompare>;

template <class Sample, std::size_t Capacity>
using SlidingMaximum = SlidingExtrema<Sample, Capacity, GreaterCompare>;

} // namespace protocodus::dsp::dynamics
