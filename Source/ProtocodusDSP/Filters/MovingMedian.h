#pragma once

// Zero-allocation fixed-capacity sliding median filter for impulse/click
// rejection and robust envelope/pitch smoothing.
//
// Maintains a circular sample ring alongside an incrementally sorted window
// (O(W) insertion/eviction via binary search + shift, zero heap allocation).
// Supports odd and even window lengths up to MaxWindow (with overflow-safe
// even-window midpoint averaging), ignores non-finite inputs (NaN / +-Inf) so
// a corrupt sample cannot poison the window, and provides O(1) audio-thread
// Reset() that is bit-equivalent to a freshly prepared instance.
//
// Header-only C++17, zero <cmath>/<cstring>/<vector>, alignof <= 8.

#include "ProtocodusDSP/Math/Builtins.h"

#include <array>
#include <cstddef>
#include <type_traits>

namespace protocodus::dsp::filters {

template <typename T = double, std::size_t MaxWindow = 63>
class MovingMedian
{
    static_assert(std::is_floating_point<T>::value, "MovingMedian requires float or double");
    static_assert(MaxWindow >= 1 && MaxWindow <= 1024, "MaxWindow must be in [1, 1024]");

public:
    static constexpr std::size_t kMaxWindow = MaxWindow;

    explicit MovingMedian(std::size_t windowSize = MaxWindow) noexcept
    {
        SetWindowSize(windowSize);
    }

    // Setup-time configuration; safe if SetWindowSize() is called before or after.
    void Prepare(std::size_t windowSize) noexcept
    {
        SetWindowSize(windowSize);
        Reset();
    }

    // Set active window length in [1, MaxWindow]. Resets window state if changed.
    void SetWindowSize(std::size_t windowSize) noexcept
    {
        const std::size_t clamped = windowSize < 1 ? 1 : (windowSize > MaxWindow ? MaxWindow : windowSize);
        if (clamped != windowSize_)
        {
            windowSize_ = clamped;
            Reset();
        }
    }

    // O(1) audio-thread-safe reset; bit-equivalent to a freshly prepared instance.
    void Reset() noexcept
    {
        count_ = 0;
        writeIndex_ = 0;
    }

    // Push one sample and return the current sliding median. Non-finite inputs
    // (NaN, +-Inf) are ignored so they cannot poison the sorted window.
    [[nodiscard]] T Process(T input) noexcept
    {
        if (!math::IsFinite(input))
            return CurrentMedian();

        if (count_ < windowSize_)
        {
            ring_[count_] = input;
            std::size_t pos = count_;
            while (pos > 0 && sorted_[pos - 1] > input)
            {
                sorted_[pos] = sorted_[pos - 1];
                --pos;
            }
            sorted_[pos] = input;
            ++count_;
            writeIndex_ = (count_ == windowSize_) ? 0 : count_;
        }
        else
        {
            const T evicted = ring_[writeIndex_];
            ring_[writeIndex_] = input;
            writeIndex_ = (writeIndex_ + 1 < windowSize_) ? (writeIndex_ + 1) : 0;

            std::size_t lo = 0;
            std::size_t hi = windowSize_ - 1;
            while (lo < hi)
            {
                const std::size_t mid = lo + ((hi - lo) >> 1);
                if (sorted_[mid] < evicted)
                    lo = mid + 1;
                else
                    hi = mid;
            }

            std::size_t idx = lo;
            while (idx > 0 && sorted_[idx - 1] > input)
            {
                sorted_[idx] = sorted_[idx - 1];
                --idx;
            }
            while (idx + 1 < windowSize_ && sorted_[idx + 1] < input)
            {
                sorted_[idx] = sorted_[idx + 1];
                ++idx;
            }
            sorted_[idx] = input;
        }

        return CurrentMedian();
    }

    // Process a block of samples (safe for in-place input == output).
    void ProcessBlock(const T* input, T* output, std::size_t numSamples) noexcept
    {
        if (input == nullptr || output == nullptr)
            return;
        for (std::size_t i = 0; i < numSamples; ++i)
            output[i] = Process(input[i]);
    }

    [[nodiscard]] T CurrentMedian() const noexcept
    {
        if (count_ == 0)
            return T(0);
        const std::size_t mid = count_ >> 1;
        if ((count_ & 1u) != 0u)
            return sorted_[mid];
        // Overflow-safe midpoint across the full finite range of T.
        return T(0.5) * sorted_[mid - 1] + T(0.5) * sorted_[mid];
    }

    [[nodiscard]] std::size_t WindowSize() const noexcept { return windowSize_; }
    [[nodiscard]] std::size_t Count() const noexcept { return count_; }
    [[nodiscard]] bool IsFull() const noexcept { return count_ == windowSize_; }

private:
    std::array<T, MaxWindow> ring_{};
    std::array<T, MaxWindow> sorted_{};
    std::size_t windowSize_ = MaxWindow;
    std::size_t count_ = 0;
    std::size_t writeIndex_ = 0;
};

static_assert(alignof(MovingMedian<float, 63>) <= 8, "MovingMedian<float> must obey Rack 8-byte alignment limit");
static_assert(alignof(MovingMedian<double, 63>) <= 8, "MovingMedian<double> must obey Rack 8-byte alignment limit");

} // namespace protocodus::dsp::filters
