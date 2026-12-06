#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace protocodus::dsp::dynamics {

// Minimum gain requested during the last window frames, including this one.
// Push once per audio frame with a fixed window in [1, Capacity]. Reset when
// the window changes. Unsigned frame ages also work across counter wrap.
template <class Sample, std::size_t Capacity>
class SlidingMinimum {
    static_assert(Capacity > 0);
public:
    void Reset() noexcept { first_ = count_ = 0; }

    Sample Push(Sample value, std::uint64_t frame, std::size_t window) noexcept {
        if (count_ && frame - entries_[first_].frame >= window) {
            first_ = Wrap(first_ + 1);
            --count_;
        }
        // A newer equal or smaller value outlives each one it displaces.
        while (count_ && entries_[Wrap(first_ + count_ - 1)].value >= value)
            --count_;
        entries_[Wrap(first_ + count_)] = { value, frame };
        ++count_;
        return entries_[first_].value;
    }

private:
    static constexpr std::size_t Wrap(std::size_t i) noexcept {
        if constexpr ((Capacity & (Capacity - 1)) == 0)
            return i & (Capacity - 1);
        return i < Capacity ? i : i - Capacity;
    }

    struct Entry { Sample value; std::uint64_t frame; };
    std::array<Entry, Capacity> entries_{};
    std::size_t first_ = 0, count_ = 0;
};

} // namespace protocodus::dsp::dynamics
