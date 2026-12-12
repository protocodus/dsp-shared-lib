#pragma once

// A string with an integer left-going delay and a fractional right-going
// read. A bend first moves the read, a glide follows the midpoint. The
// integer end walks one cell per sample. On growth it must write both the
// skipped cell and the new one or the old contents will be heard later.
#include "ProtocodusDSP/Control/Smoother.h"
#include "ProtocodusDSP/Math/Builtins.h"

#include <array>
#include <cstddef>

namespace protocodus::dsp::filters {

template <int Capacity, int LeftOffset>
class WaveguideSplit
{
    static_assert(Capacity > 0 && (Capacity & (Capacity - 1)) == 0,
                  "Power-of-two rail capacity required");
    static_assert(LeftOffset >= 0 && Capacity - 2 * LeftOffset >= 12,
                  "Leave space for both interpolation footprints");

public:
    // Reserve room on either side of the left rail and for all eight
    // samples of the right read. A four-point tap needs at least four cells.
    static double Bound(double delay) noexcept
    {
        constexpr double longest = 2.0 * (Capacity - 2 * LeftOffset - 8);
        return delay >= 8.0 ? math::Min(delay, longest) : 8.0;
    }

    int Left() const noexcept { return left_; }
    int TargetLeft() const noexcept { return target_; }
    double Total() const noexcept { return total_.value; }
    double TargetTotal() const noexcept { return total_.target; }
    int StableLeft() const noexcept { return left_ == target_ ? left_ : -1; }
    bool SettledAt(int left) const noexcept
    {
        return total_.Settled() && left_ == left && target_ == left;
    }

    // Both rails must still have room for the entire four-point tap
    // when the moving end reaches the nearer of its two positions.
    double LastTap() const noexcept
    {
        const double left = math::Min(left_, target_);
        return math::Min(total_.target - left, left) - 3.0;
    }

    // A pitch jump can shorten the loop faster than the left end walks.
    // Test the eight-point read before choosing a ramp or a hard refret.
    bool NeedsRelocation(double delay, double stretch, double topShortfall, double neckDelay) const noexcept
    {
        const double right = Bound(delay) - left_;
        const double minimum = 3.0 + stretch + math::Max(0.0, topShortfall - neckDelay);
        return right < minimum || right > Capacity - 5.0;
    }

    void Reset() noexcept { *this = WaveguideSplit {}; }

    // Clear or taper newly exposed history before snapping. A snap between
    // Advance and Reflect must still fill any cell skipped on this tick.
    void Snap(double delay) noexcept
    {
        total_.Snap(Bound(delay));
        left_ = target_ = static_cast<int>(0.5 * total_.value);
    }

    void Aim(double delay, int samples, bool glide = false) noexcept
    {
        const double total = Bound(delay);
        const double half = 0.5 * total;
        // A reversed bend inside the deadband must not keep walking toward
        // a stale target and exhaust the opposite rail.
        if (glide || left_ != target_ || math::Abs((total - left_) - half) > 0.1 * half + 2.0)
            target_ = static_cast<int>(half);
        total_.AimNext(total, samples);
    }

    void Advance() noexcept
    {
        total_.Next();
        skipped_ = -1;
        if (left_ < target_)
            skipped_ = left_++;
        else if (left_ > target_)
            --left_;
    }

    // Advance once per sample. Reflect once per plane using the same write
    // cursor that the right-going rail uses at the bridge.
    void Reflect(std::array<float, Capacity>& rail, int write, float reflected) const noexcept
    {
        rail[Index(write, left_)] = reflected;
        if (skipped_ >= 0)
            rail[Index(write, skipped_)] = reflected;
    }

private:
    static std::size_t Index(int write, int position) noexcept
    {
        return (static_cast<std::size_t>(write) + LeftOffset + static_cast<std::size_t>(position))
             & (Capacity - 1);
    }

    control::LinearRamp total_;
    int left_ = 0, target_ = 0, skipped_ = -1;
};

} // namespace protocodus::dsp::filters
