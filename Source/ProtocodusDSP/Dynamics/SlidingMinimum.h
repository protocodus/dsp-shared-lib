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
// current frame. Push once per frame with `window` in [1, Capacity]. Reset
// when the window changes. Unsigned frame ages work across counter wrap.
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
            return value;
        if (count_ && frame - entries_[first_].frame >= window)
        {
            first_ = Wrap(first_ + 1);
            --count_;
        }
        // A newer equal or better value outlives each entry it displaces.
        const Compare& comp = *this;
        while (count_ && !comp(entries_[Wrap(first_ + count_ - 1)].value, value))
            --count_;
        entries_[Wrap(first_ + count_)] = {value, frame};
        ++count_;
        return entries_[first_].value;
    }

    bool Empty() const noexcept { return count_ == 0; }
    std::size_t Count() const noexcept { return count_; }
    Sample Current() const noexcept { return count_ ? entries_[first_].value : Sample{}; }

private:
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
