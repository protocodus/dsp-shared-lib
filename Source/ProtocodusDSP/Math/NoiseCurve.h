#pragma once

// A seekable noise curve for continuous performance variation. Each integer
// time is a deterministic bipolar target. The interpolant is monotone between
// knots, with matching velocities on both sides of each knot.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/RandomBits.h"

#include <algorithm>
#include <cstdint>

namespace protocodus::dsp::math {

class NoiseCurve
{
public:
    // The caller chooses the interval in samples or seconds. Invalid times
    // and values outside the signed 64-bit knot range map to the origin.
    NoiseCurve(std::uint32_t seed, double time) noexcept : seed_(seed)
    {
        if (!(time >= -0x1p63 && time < 0x1p63))
            time = 0.0;
        const double knot = Floor(time);
        index_ = static_cast<std::uint64_t>(static_cast<std::int64_t>(knot));
        phase_ = time - knot;
    }

    // Different axes share time without consuming one another's draws.
    float Sample(std::uint32_t axis = 0) const noexcept
    {
        const auto target = [this, axis](std::uint64_t counter) noexcept
        {
            const auto word = Mix32(seed_ ^ axis ^ static_cast<std::uint32_t>(counter)
                ^ (0x9e3779b9u * static_cast<std::uint32_t>(counter >> 32)));
            return 2.0 * static_cast<double>(word) / 4294967295.0 - 1.0;
        };
        // Unsigned offsets also handle the predecessor of knot zero.
        const double before = target(index_ - 1);
        const double from = target(index_);
        const double to = target(index_ + 1);
        const double after = target(index_ + 2);
        // The harmonic mean of adjacent secants vanishes at a reversal.
        const auto tangent = [](double left, double right) noexcept
        {
            return left * right > 0.0 ? 2.0 * left * right / (left + right) : 0.0;
        };
        const double entry = tangent(from - before, to - from);
        const double exit = tangent(to - from, after - to);
        const double square = phase_ * phase_;
        const double cube = square * phase_;
        return static_cast<float>(std::clamp(
            (2.0 * cube - 3.0 * square + 1.0) * from
            + (cube - 2.0 * square + phase_) * entry
            + (-2.0 * cube + 3.0 * square) * to
            + (cube - square) * exit, -1.0, 1.0));
    }

private:
    std::uint64_t index_;
    double phase_;
    std::uint32_t seed_;
};

} // namespace protocodus::dsp::math
