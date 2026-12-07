#pragma once

#include "ProtocodusDSP/Math/Builtins.h"

#include <algorithm>
#include <cstdint>

namespace protocodus::dsp::dynamics {

// Instantaneous stereo-linked sample-peak protection. The two forms preserve
// the original products' rounding during release. Pass the pole to Decay,
// or one minus the pole to Increment.
enum class PeakRecovery { Decay, Increment };

template <PeakRecovery Recovery>
class StereoPeakGuard {
public:
    void Reset() noexcept { gain_ = minimum_ = 1.0; limitedFrames_ = 0; }
    void ResetGain() noexcept { gain_ = 1.0; }

    // Both samples must be finite. The caller owns trim, bypass, fault
    // handling, final rounding and the output buffers.
    double GainFor(double left, double right, double ceiling, double release) noexcept {
        const double peak = std::max(math::Abs(left), math::Abs(right));
        const double required = peak > ceiling ? ceiling / peak : 1.0;
        if constexpr (Recovery == PeakRecovery::Decay)
            gain_ = std::min(required, 1.0 - (1.0 - gain_) * release);
        else
            gain_ = std::min(required, gain_ + (1.0 - gain_) * release);
        minimum_ = std::min(minimum_, gain_);
        if (gain_ < .999999)
            ++limitedFrames_;
        return gain_;
    }

    double MinimumGain() const noexcept { return minimum_; }
    std::uint64_t LimitedFrames() const noexcept { return limitedFrames_; }

private:
    double gain_ = 1.0, minimum_ = 1.0;
    std::uint64_t limitedFrames_ = 0;
};

} // namespace protocodus::dsp::dynamics
