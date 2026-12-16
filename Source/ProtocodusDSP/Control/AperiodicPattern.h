#pragma once

// A pattern that never repeats and is never random: step n's place in a
// hierarchy read off its digits in a small base.
//
//   level = how many times the base divides n (the "ruler" sequence), and
//   digit = the last nonzero digit of n in that base (1 .. base - 1).
//
// In base 3 the digits run 1 2 1 1 2 2 1 2 1 1 2 1 1 2 2 ... The sequence has
// no period at all, yet every base-th step repeats the whole pattern one
// level up (digit(base * n) == digit(n)), so it sounds organised the way a
// metre does: bars inside phrases inside sections, with no loop point.
//
// What it is for: accents, round-robin sample choice, strum direction,
// humanising offsets or arpeggio order that must not loop audibly, without a
// random generator. It is stateless and a pure function of the step index,
// so a host that jumps the transport lands on the same pattern, nothing has
// to be saved in a session, and two renders always agree.
//
// [reported] The last-nonzero-digit function is the structured aperiodic
// sequence behind the counterexample to the periodic tiling conjecture that
// openai/math family 155 (2026) machine-checks; its lack of any period is
// elementary and ControlTests.cpp checks it directly.
//
// AperiodicLfo turns the pattern into a bank of control outputs (eight by
// default), each the same sequence at a slower scale: output k steps once
// every base^k steps, and because the pattern is self-similar every output
// is an exact slowed copy of the first, a canon that never comes round.
// Each output has a weight and an invert switch; Glide rounds the steps into
// slopes. It keeps no clock: the outputs are a pure function of the position
// handed in, so it locks to the transport like the pattern itself.
//
// Header-only C++17, constexpr pattern, no state, zero <cmath>/<cstring>.

#include "ProtocodusDSP/Math/Builtins.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace protocodus::dsp::control {

struct AperiodicStep
{
    int level = 0;           // trailing zero digits of the step: 0 on most steps, higher on rarer ones
    std::uint32_t digit = 0; // last nonzero digit, 1 .. base - 1; 0 only for step 0 or a base below 2
};

// O(log n). Step 0 has no nonzero digit and returns {0, 0}, as does any base
// below 2. A prime base keeps the digit multiplicative
// (digit(m * n) == digit(m) * digit(n) mod base); a composite base is still
// aperiodic and self-similar.
[[nodiscard]] constexpr AperiodicStep AperiodicPattern(std::uint64_t step, std::uint32_t base) noexcept
{
    AperiodicStep out {};
    if (step == 0u || base < 2u)
        return out;
    while (step % base == 0u)
    {
        step /= base;
        ++out.level;
    }
    out.digit = static_cast<std::uint32_t>(step % base);
    return out;
}

template <int Outputs = 8>
class AperiodicLfo
{
    static_assert(Outputs >= 1 && Outputs <= 16, "AperiodicLfo Outputs must lie in [1, 16]");

public:
    static constexpr int kOutputs = Outputs;
    static constexpr std::uint32_t kMinBase = 3u;  // base 2 has the single digit 1: nothing to output
    static constexpr std::uint32_t kMaxBase = 16u; // [estimate] 15 levels an output; past that it reads as noise
    // Positions are exact step counts up to 2^53; beyond it the outputs hold.
    static constexpr double kMaxPosition = 9007199254740992.0;

    // Digits an output steps through: 3 gives two levels (-1, +1), 5 gives four.
    void SetBase(std::uint32_t base) noexcept { base_ = math::Clamp(base, kMinBase, kMaxBase); }

    // Share of each output's own step spent sliding from the last value:
    // 0 steps, 1 never rests. Anything else, NaN included, is kept in [0, 1].
    void SetGlide(float glide) noexcept { glide_ = math::IsFinite(glide) ? math::Clamp(glide, 0.0f, 1.0f) : 0.0f; }

    // Output level, 0 to 1 (NaN is 0).
    void SetWeight(int output, float weight) noexcept
    {
        if (output >= 0 && output < kOutputs)
            weights_[static_cast<std::size_t>(output)] = math::IsFinite(weight) ? math::Clamp(weight, 0.0f, 1.0f) : 0.0f;
    }

    void SetInvert(int output, bool invert) noexcept
    {
        if (output >= 0 && output < kOutputs)
            inverts_[static_cast<std::size_t>(output)] = invert;
    }

    std::uint32_t Base() const noexcept { return base_; }
    float Glide() const noexcept { return glide_; }
    float Weight(int output) const noexcept
    {
        return (output >= 0 && output < kOutputs) ? weights_[static_cast<std::size_t>(output)] : 0.0f;
    }
    bool Invert(int output) const noexcept
    {
        return output >= 0 && output < kOutputs && inverts_[static_cast<std::size_t>(output)];
    }

    // An output's value before weight and invert: the digits spread evenly
    // over -1 .. +1, and 0 before the first step.
    float Raw(int output, double position) const noexcept
    {
        if (output < 0 || output >= kOutputs)
            return 0.0f;
        double scaled = (math::IsFinite(position) && position > 0.0) ? math::Min(position, kMaxPosition) : 0.0;
        for (int k = 0; k < output; ++k)
            scaled /= static_cast<double>(base_);
        const double whole = math::Floor(scaled);
        const std::uint64_t step = static_cast<std::uint64_t>(whole);
        const float now = Level(step);
        const float along = static_cast<float>(scaled - whole);
        if (!(along < glide_) || step == 0u)
            return now;
        const float before = Level(step - 1u);
        const float t = along / glide_;
        return before + (now - before) * (t * t * (3.0f - 2.0f * t)); // smoothstep: no corner at either end
    }

    // All outputs at `position`, counted in steps of the first output (a host
    // gives beats times steps per beat). Writes kOutputs floats in [-1, 1].
    void Evaluate(double position, float* out) const noexcept
    {
        if (out == nullptr)
            return;
        for (int k = 0; k < kOutputs; ++k)
        {
            const std::size_t idx = static_cast<std::size_t>(k);
            const float value = Raw(k, position) * weights_[idx];
            out[k] = inverts_[idx] ? -value : value;
        }
    }

private:
    float Level(std::uint64_t step) const noexcept
    {
        const std::uint32_t digit = AperiodicPattern(step, base_).digit;
        if (digit == 0u)
            return 0.0f;
        // (2d - base) / (base - 2): one division, so the levels are exactly
        // symmetric about 0 (digit d and digit base - d are negatives).
        return static_cast<float>(2 * static_cast<int>(digit) - static_cast<int>(base_))
             / static_cast<float>(base_ - 2u);
    }

    std::uint32_t base_ = 3u;
    float glide_ = 0.0f;
    std::array<float, static_cast<std::size_t>(kOutputs)> weights_ = Ones();
    std::array<bool, static_cast<std::size_t>(kOutputs)> inverts_ {};

    static constexpr std::array<float, static_cast<std::size_t>(kOutputs)> Ones() noexcept
    {
        std::array<float, static_cast<std::size_t>(kOutputs)> ones {};
        for (auto& w : ones)
            w = 1.0f;
        return ones;
    }
};

static_assert(alignof(AperiodicLfo<8>) <= 8, "AperiodicLfo alignment must stay <= 8 bytes");

} // namespace protocodus::dsp::control
