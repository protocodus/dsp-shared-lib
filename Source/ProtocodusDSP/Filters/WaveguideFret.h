#pragma once

// Round-trip loss and dispersion for the two transverse planes of a
// vibrating string. Store the two planes together so a section reads and
// writes one pair instead of gathering states from opposite ends of a rail.
#include "ProtocodusDSP/Filters/WaveguideDesign.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/Complex.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <array>
#include <cstddef>

namespace protocodus::dsp::filters {

// Track the signal during bypass for continuously variable winding loss,
// or retain the last active state for a fixed winding model.
enum class WrapBypass { Track, Hold };

template <std::size_t Sections, WrapBypass Bypass>
class WaveguideFret
{
    using Pair = math::Float2Fast;

public:
    void Reset() noexcept { *this = WaveguideFret {}; }

    void Flush(float threshold = 1.0e-20f) noexcept
    {
        const auto clean = [threshold](Pair v) noexcept {
            return Pair::Of(math::IsFinite(v[0]) ? math::FlushTiny(v[0], threshold) : 0.0f,
                            math::IsFinite(v[1]) ? math::FlushTiny(v[1], threshold) : 0.0f);
        };
        input_ = clean(input_);
        loss_ = clean(loss_);
        wrap_ = clean(wrap_);
        for (auto& state : dispersion_)
            state = clean(state);
    }

    void Scale(float gain) noexcept
    {
        const auto g = Pair::Splat(gain);
        input_ *= g;
        loss_ *= g;
        wrap_ *= g;
        ScaleDispersion(gain);
    }

    // Each allpass stores w = x - a w[-1]. A large increase in a releases
    // energy stored as x/(1+a). Preserve steady velocity on jumps, never
    // boost the return, and leave the first two ordinary refits untouched
    // so vibrato does not drain a sustained note. Coefficients are in (-1,1).
    void Refit(float previous, float next, double relativeStep) noexcept
    {
        if (!(next > previous && relativeStep > 0.0))
            return;
        const double ratio = (1.0 + next) / (1.0 + previous);
        if (ratio > 1.0 + 2.0 * relativeStep)
        {
            const double amount = math::Min(1.0, (ratio - 1.0 - 2.0 * relativeStep) / (2.0 * relativeStep));
            ScaleDispersion(static_cast<float>(1.0 + amount * (1.0 / ratio - 1.0)));
        }
    }

    // In samples at positive angular frequency omega. Supply its sine
    // and cosine so tuning and any body response can share one rotation.
    static double PhaseDelay(double omega, double sine, double cosine,
                             const WaveguideLoss& loss, float allpass) noexcept
    {
        const double wrap = loss.wrapPole != 0.0f
            ? math::Arg(WaveguideWrapResponse(sine, cosine, loss.wrapPole)) / omega : 0.0;
        return WaveguideLossDelay(omega, sine, cosine, loss.zero, loss.pole) - wrap
             + static_cast<double>(Sections) * WaveguideAllpassDelay(omega, sine, cosine, allpass);
    }

    Pair Process(Pair input, const WaveguideLoss& loss, float allpass) noexcept
    {
        loss_ = Pair::Splat(loss.gain) * (input + Pair::Splat(loss.zero) * input_)
              - Pair::Splat(loss.pole) * loss_;
        input_ = input;
        Pair y = loss_;
        if (loss.wrapPole != 0.0f)
        {
            y = Pair::Splat(1.0f - loss.wrapPole) * y + Pair::Splat(loss.wrapPole) * wrap_;
            wrap_ = y;
        }
        else if constexpr (Bypass == WrapBypass::Track)
            wrap_ = y;

        const auto a = Pair::Splat(allpass);
        for (auto& state : dispersion_)
        {
            const auto w = y - a * state;
            y = a * w + state;
            state = w;
        }
        return y;
    }

private:
    void ScaleDispersion(float gain) noexcept
    {
        for (auto& state : dispersion_)
            state *= Pair::Splat(gain);
    }

    Pair input_ {}, loss_ {}, wrap_ {};
    std::array<Pair, Sections> dispersion_ {};
};

} // namespace protocodus::dsp::filters
