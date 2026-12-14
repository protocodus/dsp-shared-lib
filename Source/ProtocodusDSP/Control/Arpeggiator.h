#pragma once

// Zero-allocation fractional-tick tempo-synced arpeggiator.
//
// Supports Up, Down, UpDown, Random, and Played orderings across 1-4 octaves,
// 8 beat divisions (1/4, 1/8D, 1/4T, 1/8, 1/8T, 1/16, 1/16T, 1/32), hold and
// sustain pedal latching, configurable gate length (10-100%), and sample-exact
// lookahead via TicksUntilEvent() with drift-free fractional tick carry.
//
// Extracted from Trancera (Arpeggiator.h). Header-only C++17, zero
// <cmath>/<cstring>/<vector>, constexpr constants, O(1) Reset(), alignof <= 8.

#include "ProtocodusDSP/Math/Builtins.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace protocodus::dsp::control {

enum class ArpMode : std::uint8_t
{
    Up = 0,
    Down = 1,
    UpDown = 2,
    Random = 3,
    Played = 4
};

struct ArpParams
{
    bool on = false;
    ArpMode mode = ArpMode::Up;
    int range = 0;     // 0..3 -> 1..4 octaves
    int rate = 5;      // 0..7 -> 1/4, 1/8D, 1/4T, 1/8, 1/8T, 1/16, 1/16T, 1/32
    int gate = 75;     // 10..100 %
    bool hold = false;
};

struct ArpEvent
{
    int offNote = -1;
    int onNote = -1;
    int onVel = 0;
};

class Arpeggiator
{
public:
    static constexpr int kMaxHeldNotes = 32;
    static constexpr int kMaxSequenceLength = 128;
    static constexpr int kRateCount = 8;
    static constexpr double kMinBpm = 20.0;
    static constexpr double kMaxBpm = 300.0;
    static constexpr double kMinStepTicks = 64.0;

    // Beat lengths per rate division: 1/4, 1/8D, 1/4T, 1/8, 1/8T, 1/16, 1/16T, 1/32.
    static constexpr double kRateBeats[kRateCount] = {
        1.0, 0.75, 2.0 / 3.0, 0.5, 1.0 / 3.0, 0.25, 1.0 / 6.0, 0.125
    };

    void Prepare(double sampleRate) noexcept
    {
        sampleRate_ = math::IsFinite(sampleRate) ? math::Clamp(sampleRate, 8000.0, 384000.0) : 48000.0;
        stepTicksD_ = ComputeExactStepTicks();
        ClampRemainingToStep();
    }

    // O(1) audio-thread-safe reset (lazily invalidates pool_ via count_ = 0).
    void Reset(std::uint32_t seed = 1u) noexcept
    {
        count_ = 0;
        playingNote_ = -1;
        stepIndex_ = 0u;
        stepRemainD_ = 0.0;
        gateRemainD_ = 0.0;
        order_ = 0u;
        rng_ = seed != 0u ? seed : 1u;
        stepTicksD_ = ComputeExactStepTicks();
    }

    void Clear() noexcept
    {
        count_ = 0;
        playingNote_ = -1;
        stepIndex_ = 0u;
        stepRemainD_ = 0.0;
        gateRemainD_ = 0.0;
    }

    void SetTempo(double bpm) noexcept
    {
        bpm_ = math::IsFinite(bpm) ? math::Clamp(bpm, kMinBpm, kMaxBpm) : 120.0;
        stepTicksD_ = ComputeExactStepTicks();
        ClampRemainingToStep();
    }

    void Configure(const ArpParams& params, bool sustainDown = false) noexcept
    {
        params_ = params;
        const std::uint8_t modeIdx = static_cast<std::uint8_t>(params_.mode);
        if (modeIdx > static_cast<std::uint8_t>(ArpMode::Played))
            params_.mode = ArpMode::Up;
        params_.range = math::Clamp(params_.range, 0, 3);
        params_.rate = math::Clamp(params_.rate, 0, kRateCount - 1);
        params_.gate = math::Clamp(params_.gate, 10, 100);
        stepTicksD_ = ComputeExactStepTicks();
        if (!params_.hold && !sustainDown)
            RemoveUnheld();
        ClampRemainingToStep();
    }

    void NoteOn(int note, int velocity, bool sustainDown = false) noexcept
    {
        if (note < 0 || note > 127 || velocity <= 0)
            return;
        if (!HasPhysicalHeld() && !sustainDown && count_ > 0)
        {
            count_ = 0;
            stepIndex_ = 0u;
            stepRemainD_ = 0.0;
        }
        const bool wasEmpty = count_ == 0;
        InsertOrUpdate(note, velocity);
        if (wasEmpty)
        {
            stepIndex_ = 0u;
            stepRemainD_ = 0.0;
            gateRemainD_ = 0.0;
        }
    }

    void NoteOff(int note, bool sustainDown = false) noexcept
    {
        for (int i = 0; i < count_; ++i)
        {
            if (pool_[static_cast<std::size_t>(i)].note != note)
                continue;
            pool_[static_cast<std::size_t>(i)].held = false;
            if (sustainDown)
                pool_[static_cast<std::size_t>(i)].sustained = true;
            else if (!params_.hold)
                EraseAt(i);
            break;
        }
    }

    void SetSustain(bool down) noexcept
    {
        if (down)
            return;
        for (int i = 0; i < count_; ++i)
            pool_[static_cast<std::size_t>(i)].sustained = false;
        if (!params_.hold)
            RemoveUnheld();
    }

    void SeedHeld(int note, int velocity) noexcept
    {
        if (note < 0 || note > 127 || velocity <= 0)
            return;
        const bool wasEmpty = count_ == 0;
        InsertOrUpdate(note, velocity);
        if (wasEmpty)
        {
            stepIndex_ = 0u;
            stepRemainD_ = 0.0;
            gateRemainD_ = 0.0;
        }
    }

    // Release latched Hold notes without dropping physically held or sustained
    // keys (e.g., on DAW transport stop). Returns the note turned off, or -1.
    [[nodiscard]] int ReleaseHold() noexcept
    {
        RemoveUnheld();
        if (count_ == 0 && playingNote_ >= 0)
        {
            const int note = playingNote_;
            playingNote_ = -1;
            gateRemainD_ = 0.0;
            stepRemainD_ = 0.0;
            return note;
        }
        return -1;
    }

    [[nodiscard]] int Count() const noexcept { return count_; }
    [[nodiscard]] bool Active() const noexcept { return params_.on && (count_ > 0 || playingNote_ >= 0); }
    [[nodiscard]] int PlayingNote() const noexcept { return playingNote_; }
    void ClearPlayingNote() noexcept { playingNote_ = -1; }
    [[nodiscard]] double SampleRate() const noexcept { return sampleRate_; }
    [[nodiscard]] double Tempo() const noexcept { return bpm_; }
    [[nodiscard]] double StepTicks() const noexcept { return stepTicksD_; }

    // Samples until the next gate-off or step-on event, or INT_MAX when inactive.
    [[nodiscard]] int TicksUntilEvent() const noexcept
    {
        if (!Active())
            return std::numeric_limits<int>::max();
        if (count_ == 0 && playingNote_ >= 0)
            return 0;
        double next = stepRemainD_;
        if (playingNote_ >= 0)
            next = math::Min(next, gateRemainD_);
        if (next <= 0.0)
            return 0;
        return math::Max(1, math::FloorToInt(next));
    }

    // Advance the arpeggiator clock by `ticks` samples (>= 0) and emit any
    // gate-off and/or next step note-on event occurring at or before this tick.
    ArpEvent Advance(int ticks) noexcept
    {
        ArpEvent ev;
        if (!Active())
            return ev;
        if (ticks < 0)
            ticks = 0;
        if (count_ == 0)
        {
            if (playingNote_ >= 0)
            {
                ev.offNote = playingNote_;
                playingNote_ = -1;
            }
            gateRemainD_ = 0.0;
            stepRemainD_ = 0.0;
            return ev;
        }
        stepRemainD_ -= static_cast<double>(ticks);
        if (playingNote_ >= 0)
        {
            gateRemainD_ -= static_cast<double>(ticks);
            if (gateRemainD_ <= 0.0)
            {
                ev.offNote = playingNote_;
                playingNote_ = -1;
                gateRemainD_ = 0.0;
            }
        }
        if (stepRemainD_ <= 0.0)
        {
            std::array<SeqNote, kMaxSequenceLength> seq {};
            const int seqLen = BuildSequence(seq);
            if (seqLen > 0)
            {
                const int idx = PickIndex(seqLen);
                if (playingNote_ >= 0)
                    ev.offNote = playingNote_;
                playingNote_ = seq[static_cast<std::size_t>(idx)].note;
                ev.onNote = playingNote_;
                ev.onVel = seq[static_cast<std::size_t>(idx)].velocity;
                ++stepIndex_;
                // Carry fractional sub-sample overshoot so long-term tempo stays drift-free.
                const double carry = math::Max(-stepTicksD_ * 0.5, stepRemainD_);
                stepRemainD_ = math::Max(1.0, stepTicksD_ + carry);
                gateRemainD_ = ComputeExactGateTicks();
            }
        }
        return ev;
    }

private:
    struct Entry
    {
        int note = 0;
        int velocity = 0;
        std::uint64_t order = 0u;
        bool held = false;
        bool sustained = false;
    };

    struct SeqNote
    {
        int note = 0;
        int velocity = 0;
    };

    void ClampRemainingToStep() noexcept
    {
        if (Active() && stepRemainD_ > stepTicksD_)
            stepRemainD_ = stepTicksD_;
        if (playingNote_ >= 0 && gateRemainD_ > stepTicksD_)
            gateRemainD_ = params_.gate >= 100 ? stepTicksD_ : math::Max(1.0, stepTicksD_ - 1.0);
    }

    [[nodiscard]] double ComputeExactStepTicks() const noexcept
    {
        const std::size_t idx = static_cast<std::size_t>(math::Clamp(params_.rate, 0, kRateCount - 1));
        return math::Max(kMinStepTicks, sampleRate_ * (60.0 / bpm_) * kRateBeats[idx]);
    }

    [[nodiscard]] double ComputeExactGateTicks() const noexcept
    {
        const int gatePct = math::Clamp(params_.gate, 10, 100);
        if (gatePct >= 100)
            return stepRemainD_;
        return math::Clamp(stepTicksD_ * (static_cast<double>(gatePct) / 100.0),
                           1.0,
                           math::Max(1.0, stepRemainD_ - 1.0));
    }

    [[nodiscard]] bool HasPhysicalHeld() const noexcept
    {
        for (int i = 0; i < count_; ++i)
        {
            if (pool_[static_cast<std::size_t>(i)].held)
                return true;
        }
        return false;
    }

    void EraseAt(int index) noexcept
    {
        for (int j = index + 1; j < count_; ++j)
            pool_[static_cast<std::size_t>(j - 1)] = pool_[static_cast<std::size_t>(j)];
        if (count_ > 0)
            --count_;
    }

    void RemoveUnheld() noexcept
    {
        int kept = 0;
        for (int i = 0; i < count_; ++i)
        {
            const Entry& e = pool_[static_cast<std::size_t>(i)];
            if (e.held || e.sustained)
                pool_[static_cast<std::size_t>(kept++)] = e;
        }
        count_ = kept;
    }

    void InsertOrUpdate(int note, int velocity) noexcept
    {
        for (int i = 0; i < count_; ++i)
        {
            Entry& e = pool_[static_cast<std::size_t>(i)];
            if (e.note == note)
            {
                e.velocity = velocity;
                e.order = ++order_;
                e.held = true;
                e.sustained = false;
                return;
            }
        }
        if (count_ >= kMaxHeldNotes)
        {
            int oldest = 0;
            for (int i = 1; i < count_; ++i)
            {
                if (pool_[static_cast<std::size_t>(i)].order < pool_[static_cast<std::size_t>(oldest)].order)
                    oldest = i;
            }
            EraseAt(oldest);
        }
        pool_[static_cast<std::size_t>(count_++)] = { note, velocity, ++order_, true, false };
    }

    [[nodiscard]] int BuildSequence(std::array<SeqNote, kMaxSequenceLength>& out) const noexcept
    {
        std::array<Entry, kMaxHeldNotes> base {};
        for (int i = 0; i < count_; ++i)
            base[static_cast<std::size_t>(i)] = pool_[static_cast<std::size_t>(i)];

        const bool asPlayed = (params_.mode == ArpMode::Played);
        // Insertion sort: zero allocations, optimal for <= 32 entries.
        for (int i = 1; i < count_; ++i)
        {
            const Entry key = base[static_cast<std::size_t>(i)];
            int j = i - 1;
            while (j >= 0)
            {
                const Entry& cur = base[static_cast<std::size_t>(j)];
                const bool after = asPlayed ? (key.order < cur.order) : (key.note < cur.note);
                if (!after)
                    break;
                base[static_cast<std::size_t>(j + 1)] = cur;
                --j;
            }
            base[static_cast<std::size_t>(j + 1)] = key;
        }

        const int octaves = math::Clamp(params_.range, 0, 3) + 1;
        int len = 0;
        for (int oct = 0; oct < octaves && len < kMaxSequenceLength; ++oct)
        {
            for (int i = 0; i < count_ && len < kMaxSequenceLength; ++i)
            {
                const int shifted = base[static_cast<std::size_t>(i)].note + oct * 12;
                if (shifted >= 0 && shifted <= 127)
                    out[static_cast<std::size_t>(len++)] = { shifted, base[static_cast<std::size_t>(i)].velocity };
            }
        }
        return len;
    }

    [[nodiscard]] int PickIndex(int n) noexcept
    {
        const std::uint64_t un = static_cast<std::uint64_t>(n);
        const int pos = static_cast<int>(stepIndex_ % un);
        switch (params_.mode)
        {
            case ArpMode::Up:
            case ArpMode::Played:
                return pos;
            case ArpMode::Down:
                return n - 1 - pos;
            case ArpMode::UpDown:
            {
                const std::uint64_t spanLen = n <= 2 ? un : (2u * un - 2u);
                const int p = static_cast<int>(stepIndex_ % spanLen);
                return p < n ? p : static_cast<int>(spanLen) - p;
            }
            case ArpMode::Random:
                rng_ = rng_ * 1664525u + 1013904223u;
                return static_cast<int>((rng_ >> 16) % static_cast<std::uint32_t>(n));
        }
        return pos;
    }

    std::array<Entry, kMaxHeldNotes> pool_ {};
    int count_ = 0;
    ArpParams params_ {};
    double sampleRate_ = 48000.0;
    double bpm_ = 120.0;
    double stepTicksD_ = 6000.0;
    int playingNote_ = -1;
    std::uint64_t stepIndex_ = 0u;
    double stepRemainD_ = 0.0;
    double gateRemainD_ = 0.0;
    std::uint64_t order_ = 0u;
    std::uint32_t rng_ = 1u;
};

} // namespace protocodus::dsp::control
