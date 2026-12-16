#pragma once

// A lossless two-channel lattice: each stage delays one branch and then takes
// the sum and the difference of the two, scaled by 1/sqrt(2).
//
//   a' = (a + z^-d b) / sqrt(2)        b' = (a - z^-d b) / sqrt(2)
//
// K stages turn one impulse into 2^K echoes of equal size on each output, for
// K delay reads and 2K additions a sample: ten stages give 1,024 echoes where
// a tapped line or a velvet-noise FIR pays for every tap. Whatever the
// delays, the two outputs are exactly power-complementary,
//
//   |A(w)|^2 + |B(w)|^2 = |input(w)|^2   at every frequency,
//
// so as a mono-to-stereo spreader, a diffuser in front of a reverb or a
// decorrelator it cannot colour the total, cannot ring (it is FIR and falls
// silent after Span() samples) and neither output can exceed the input at
// any frequency. As a two-in, two-out block it is energy-preserving.
//
// The delay ratio sets the character (SetGeometric). At 1/2 the echoes are
// evenly spaced and their signs are the Rudin-Shapiro sequence, the two
// outputs a Golay complementary pair, each flat to within 3 dB. Ratios
// between 1/2 and 1 give uneven, non-repeating spacing; at the reciprocal of
// a Pisot number (the golden ratio's 0.618...) many echoes land on the same
// sample and merge into fewer, unequal ones (about a quarter as many at ten
// stages), so avoid those ratios where an even spread is wanted.
//
// [reported] Golay (1961) and Rudin (1959) / Shapiro (1951) for the pair;
// the echo positions sum(+-d r^k) are a Bernoulli convolution, whose
// clustering at Pisot ratios is Erdos (1939) (openai/math families 076, 148
// and 153, 2026, are the recent results on these objects).
//
// Real-time invariants:
//   - Caller-supplied flat float storage (zero heap allocations).
//   - O(1) audio-thread-safe Reset(): write positions and validity horizons
//     only, so stale memory is never read back.
//   - Non-finite input counts as silence; state cannot latch a NaN.
//
// Header-only C++17, zero <cmath>/<cstring>, alignof <= 8.

#include "ProtocodusDSP/Math/Builtins.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace protocodus::dsp::filters {

template <int MaxStages = 12>
class ComplementaryLattice
{
    // A full-scale-flat input can stack to 2^(K/2) on one sample; 20 stages
    // keep that under 1,024 and the echo count within an int.
    static_assert(MaxStages >= 1 && MaxStages <= 20, "ComplementaryLattice MaxStages must lie in [1, 20]");

public:
    static constexpr int kMaxStages = MaxStages;
    static constexpr int kMaxStageDelay = 1 << 24; // [estimate] 5.8 minutes at 48 kHz; keeps Span() within an int64 with room

    // Floats of caller storage needed for these stage delays (in samples).
    static std::size_t RequiredSamples(const int* delays, int stages) noexcept
    {
        std::size_t total = 0;
        if (delays == nullptr)
            return total;
        const int n = math::Clamp(stages, 0, kMaxStages);
        for (int i = 0; i < n; ++i)
            total += static_cast<std::size_t>(math::Clamp(delays[i], 1, kMaxStageDelay));
        return total;
    }

    // Stage delays longest * ratio^k, k = 0 .. stages - 1, each at least one
    // sample. `ratio` is kept in (0, 1]; anything else, NaN included, becomes
    // 1/2. Writes `stages` (at most kMaxStages) ints and returns the count.
    static int GeometricDelays(double longestSamples, double ratio, int stages, int* delays) noexcept
    {
        if (delays == nullptr)
            return 0;
        const int n = math::Clamp(stages, 0, kMaxStages);
        const double r = (math::IsFinite(ratio) && ratio > 0.0 && ratio <= 1.0) ? ratio : 0.5;
        double d = (math::IsFinite(longestSamples) && longestSamples >= 1.0)
            ? math::Min(longestSamples, static_cast<double>(kMaxStageDelay))
            : 1.0;
        for (int i = 0; i < n; ++i)
        {
            delays[i] = math::Max(1, math::RoundToInt(d));
            d *= r;
        }
        return n;
    }

    // Setup: takes the stage delays in samples (each kept in
    // [1, kMaxStageDelay]) and lays the stages out in the caller's storage,
    // which must hold RequiredSamples(delays, stages) floats.
    void Prepare(const int* delays, int stages) noexcept
    {
        stages_ = (delays != nullptr) ? math::Clamp(stages, 0, kMaxStages) : 0;
        std::size_t offset = 0;
        for (int i = 0; i < stages_; ++i)
        {
            const std::size_t idx = static_cast<std::size_t>(i);
            lengths_[idx] = math::Clamp(delays[i], 1, kMaxStageDelay);
            offsets_[idx] = offset;
            offset += static_cast<std::size_t>(lengths_[idx]);
        }
        totalSamples_ = offset;
        Reset();
    }

    void SetGeometric(double longestSamples, double ratio, int stages) noexcept
    {
        std::array<int, static_cast<std::size_t>(kMaxStages)> delays {};
        const int n = GeometricDelays(longestSamples, ratio, stages, delays.data());
        Prepare(delays.data(), n);
    }

    // O(1) audio-thread-safe reset: discards prior state without scanning memory.
    void Reset() noexcept
    {
        write_.fill(0);
        filled_.fill(0);
        quiet_ = Span();
    }

    // Optional setup-time zero-fill of caller storage.
    void Clear(float* memory) noexcept
    {
        Reset();
        if (memory != nullptr && totalSamples_ > 0)
            math::MemSet(memory, 0, totalSamples_ * sizeof(float));
    }

    // Two in, two out, in place. Energy-preserving: over any signal,
    // sum(a_out^2 + b_out^2) == sum(a_in^2 + b_in^2).
    void Process(float& a, float& b, float* memory) noexcept
    {
        float x = math::IsFinite(a) ? a : 0.0f;
        float y = math::IsFinite(b) ? b : 0.0f;
        if (memory == nullptr)
        {
            a = x;
            b = y;
            return;
        }

        const std::int64_t span = Span();
        if (x == 0.0f && y == 0.0f)
        {
            if (quiet_ < span)
                ++quiet_;
        }
        else
        {
            quiet_ = 0;
        }

        constexpr float kHalfPower = 0.70710678118654752440f;
        for (int i = 0; i < stages_; ++i)
        {
            const std::size_t idx = static_cast<std::size_t>(i);
            const int len = lengths_[idx];
            const int w = write_[idx];
            float* buf = memory + offsets_[idx];

            // Until the ring has wrapped once since Reset(), unread slots act as 0.
            const float delayed = (filled_[idx] >= len) ? buf[w] : 0.0f;
            buf[w] = y;
            const int next = w + 1;
            write_[idx] = (next >= len) ? 0 : next;
            if (filled_[idx] < len)
                ++filled_[idx];

            const float sum = x + delayed;
            const float difference = x - delayed;
            x = sum * kHalfPower;
            y = difference * kHalfPower;
        }
        a = x;
        b = y;
    }

    // One in, two out: the input split equally over both branches, so that
    // |A|^2 + |B|^2 equals the input's power at every frequency.
    void ProcessMono(float input, float& a, float& b, float* memory) noexcept
    {
        constexpr float kHalfPower = 0.70710678118654752440f;
        a = (math::IsFinite(input) ? input : 0.0f) * kHalfPower;
        b = a;
        Process(a, b, memory);
    }

    // True once every echo of the last nonzero input has left: exact, because
    // the lattice is FIR. True after Prepare() and Reset().
    bool IsSilent() const noexcept { return quiet_ >= Span(); }

    int Stages() const noexcept { return stages_; }
    int StageDelay(int stage) const noexcept
    {
        return (stage >= 0 && stage < stages_) ? lengths_[static_cast<std::size_t>(stage)] : 0;
    }
    std::size_t TotalSamples() const noexcept { return totalSamples_; }

    // Samples from an input to its last echo: the sum of the stage delays.
    std::int64_t Span() const noexcept { return static_cast<std::int64_t>(totalSamples_); }

private:
    int stages_ = 0;
    std::size_t totalSamples_ = 0;
    std::int64_t quiet_ = 0;
    std::array<std::size_t, static_cast<std::size_t>(kMaxStages)> offsets_ {};
    std::array<int, static_cast<std::size_t>(kMaxStages)> lengths_ {};
    std::array<int, static_cast<std::size_t>(kMaxStages)> write_ {};
    std::array<int, static_cast<std::size_t>(kMaxStages)> filled_ {};
};

static_assert(alignof(ComplementaryLattice<12>) <= 8, "ComplementaryLattice alignment must stay <= 8 bytes");

} // namespace protocodus::dsp::filters
