#pragma once

// Click-free dual-slot stereo routing wrapper (Linked / DualLR / Mid / Side /
// DualMS) with latency-matched warmup crossfade and exact dry-delta M/S nulling.
//
// Extracted from Recut (StereoRouter.h / StereoRouter.cpp).
//
// Processor contract:
//   void Prepare(double sampleRate);
//   void Reset();
//   void ProcessLinked(const float* inL, const float* inR,
//                      const float* keyL, const float* keyR,
//                      float* outL, float* outR, int frames, const Params& params);
//   void ProcessDual(const float* in0, const float* in1,
//                    const float* key0, const float* key1,
//                    float* out0, float* out1, int frames, const Params& params,
//                    bool active0, bool active1);
//
// Invariants:
//   - Header-only C++17, zero <cmath>/<cstring>/<vector>, alignof <= 8 (when
//     alignof(Processor) <= 8).
//   - O(1) audio-thread-safe Reset() via lazy dry-ring fill counter (never
//     zero-fills the delay ring on Reset()).
//   - Safe for in-place processing (outL == inL || outR == inR) and NaN/Inf
//     inputs (sanitized to +0.0f before entering the processor or delay ring).
//   - When a processor passes Mid/Side channels through at unity latency,
//     preserveDryDelta == true reconstructs output as dry + (wetM - dryM) +/-
//     (wetS - dryS) so dry nulling is bit-exact in float.

#include "ProtocodusDSP/Math/Builtins.h"

#include <cstddef>

namespace protocodus::dsp::control {

enum class StereoRoutingMode : int
{
    Linked = 0,
    DualLR = 1,
    Mid = 2,
    Side = 3,
    DualMS = 4
};

inline constexpr int kStereoRoutingModeCount = 5;

[[nodiscard]] constexpr StereoRoutingMode SanitizeStereoRoutingMode(StereoRoutingMode mode) noexcept
{
    const int idx = static_cast<int>(mode);
    return (idx < 0 || idx >= kStereoRoutingModeCount) ? StereoRoutingMode::Linked : mode;
}

template <typename Processor, int MaxLatency = 0, int BlockSize = 64>
class StereoRouter
{
    static_assert(MaxLatency >= 0, "StereoRouter MaxLatency must be non-negative");
    static_assert(BlockSize > 0, "StereoRouter BlockSize must be positive");

public:
    static constexpr int kMaxLatency = MaxLatency;
    static constexpr int kBlockSize = BlockSize;

    // Setup-time initialization. Configures both processor slots, runtime dry
    // delay length (clamped to [0, MaxLatency]), and crossfade duration.
    void Prepare(double sampleRate, int latencySamples = MaxLatency, double fadeSeconds = 0.020) noexcept
    {
        sampleRate_ = math::IsFinite(sampleRate) ? math::Clamp(sampleRate, 8000.0, 384000.0) : 48000.0;
        latency_ = math::Clamp(latencySamples, 0, MaxLatency);
        const double fadeSec = math::IsFinite(fadeSeconds) ? math::Clamp(fadeSeconds, 0.0, 10.0) : 0.020;
        fadeLength_ = fadeSec <= 0.0 ? 0 : math::Max(1, math::RoundToInt(fadeSec * sampleRate_));
        slots_[0].Prepare(sampleRate_);
        slots_[1].Prepare(sampleRate_);
        Reset();
    }

    // O(1) audio-thread-safe reset: resets both slots and lazily invalidates
    // the dry delay ring without writing across MaxLatency samples.
    void Reset() noexcept
    {
        slots_[0].Reset();
        slots_[1].Reset();
        slotMode_[0] = StereoRoutingMode::Linked;
        slotMode_[1] = StereoRoutingMode::Linked;
        queuedMode_ = StereoRoutingMode::Linked;
        active_ = 0;
        first_ = true;
        hasQueued_ = false;
        fade_ = 0;
        warm_ = 0;
        dryPos_ = 0;
        dryFilled_ = 0;
    }

    // Process a stereo block with optional sidechain key inputs (pass nullptr
    // for keyL/keyR to reuse inL/inR as keys). Safe for in-place buffers.
    template <typename Params>
    void Process(const float* inL, const float* inR,
                 const float* keyL, const float* keyR,
                 float* outL, float* outR,
                 int frames,
                 const Params& params,
                 StereoRoutingMode mode = StereoRoutingMode::Linked,
                 bool preserveDryDelta = true) noexcept
    {
        if (frames <= 0 || inL == nullptr || inR == nullptr || outL == nullptr || outR == nullptr)
            return;

        const float* kL = keyL != nullptr ? keyL : inL;
        const float* kR = keyR != nullptr ? keyR : inR;

        SelectMode(mode);

        while (frames > 0)
        {
            int count = frames < BlockSize ? frames : BlockSize;
            if (warm_ > 0 && count > warm_)
                count = warm_;
            else if (warm_ == 0 && fade_ > 0 && count > fade_)
                count = fade_;

            float cleanL[BlockSize];
            float cleanR[BlockSize];
            float cleanKL[BlockSize];
            float cleanKR[BlockSize];
            for (int i = 0; i < count; ++i)
            {
                cleanL[i] = CleanSample(inL[i]);
                cleanR[i] = CleanSample(inR[i]);
                cleanKL[i] = CleanSample(kL[i]);
                cleanKR[i] = CleanSample(kR[i]);
            }

            RouteBlock(cleanL, cleanR, cleanKL, cleanKR, outL, outR, count, params, preserveDryDelta);

            inL += count;
            inR += count;
            kL += count;
            kR += count;
            outL += count;
            outR += count;
            frames -= count;
        }
    }

    // Convenience overload without external sidechain keys.
    template <typename Params>
    void Process(const float* inL, const float* inR,
                 float* outL, float* outR,
                 int frames,
                 const Params& params,
                 StereoRoutingMode mode = StereoRoutingMode::Linked,
                 bool preserveDryDelta = true) noexcept
    {
        Process(inL, inR, inL, inR, outL, outR, frames, params, mode, preserveDryDelta);
    }

    [[nodiscard]] Processor& Slot(int index) noexcept { return slots_[index & 1]; }
    [[nodiscard]] const Processor& Slot(int index) const noexcept { return slots_[index & 1]; }
    [[nodiscard]] Processor& ActiveProcessor() noexcept { return slots_[active_]; }
    [[nodiscard]] const Processor& ActiveProcessor() const noexcept { return slots_[active_]; }
    [[nodiscard]] int ActiveSlot() const noexcept { return active_; }
    [[nodiscard]] StereoRoutingMode ActiveMode() const noexcept { return slotMode_[active_]; }
    [[nodiscard]] StereoRoutingMode StandbyMode() const noexcept { return slotMode_[1 - active_]; }
    [[nodiscard]] bool IsWarming() const noexcept { return warm_ > 0; }
    [[nodiscard]] bool IsFading() const noexcept { return fade_ > 0; }
    [[nodiscard]] bool IsTransitioning() const noexcept { return warm_ > 0 || fade_ > 0; }
    [[nodiscard]] double FadeBlend() const noexcept
    {
        return (fade_ > 0 && fadeLength_ > 0)
            ? (1.0 - static_cast<double>(fade_) / static_cast<double>(fadeLength_))
            : 0.0;
    }
    [[nodiscard]] int LatencySamples() const noexcept { return latency_; }
    [[nodiscard]] int FadeLengthSamples() const noexcept { return fadeLength_; }

private:
    static constexpr int kRingStorage = MaxLatency > 0 ? MaxLatency : 1;

    [[nodiscard]] static float CleanSample(float x) noexcept
    {
        return math::IsFinite(x) ? math::FlushDenormal(x) : 0.0f;
    }

    void StartStandby(StereoRoutingMode next) noexcept
    {
        slots_[1 - active_].Reset();
        slotMode_[1 - active_] = next;
        hasQueued_ = false;
        if (latency_ > 0)
        {
            warm_ = latency_;
            fade_ = 0;
        }
        else if (fadeLength_ > 0)
        {
            warm_ = 0;
            fade_ = fadeLength_;
        }
        else
        {
            warm_ = 0;
            fade_ = 0;
            active_ = 1 - active_;
        }
    }

    void SelectMode(StereoRoutingMode next) noexcept
    {
        next = SanitizeStereoRoutingMode(next);
        if (first_)
        {
            slotMode_[active_] = next;
            first_ = false;
            return;
        }
        if (warm_ == 0 && fade_ == 0)
        {
            if (next == slotMode_[active_])
                return;
            StartStandby(next);
            return;
        }
        if (warm_ > 0)
        {
            if (next == slotMode_[active_])
            {
                warm_ = 0;
                hasQueued_ = false;
            }
            else if (next != slotMode_[1 - active_])
            {
                StartStandby(next);
            }
            return;
        }
        // Crossfade in progress: let the active crossfade complete cleanly
        // without dropping a partially blended wet stream, then transition.
        if (next == slotMode_[1 - active_])
        {
            hasQueued_ = false;
        }
        else
        {
            queuedMode_ = next;
            hasQueued_ = true;
        }
    }

    void ReadAndPushDryBlock(const float* inL, const float* inR,
                             float (&dry)[2][BlockSize], int n) noexcept
    {
        if (latency_ == 0)
        {
            for (int i = 0; i < n; ++i)
            {
                dry[0][i] = inL[i];
                dry[1][i] = inR[i];
            }
            return;
        }
        for (int i = 0; i < n; ++i)
        {
            if (dryFilled_ < latency_)
            {
                dry[0][i] = 0.0f;
                dry[1][i] = 0.0f;
                ++dryFilled_;
            }
            else
            {
                dry[0][i] = delay_[0][dryPos_];
                dry[1][i] = delay_[1][dryPos_];
            }
            delay_[0][dryPos_] = inL[i];
            delay_[1][dryPos_] = inR[i];
            if (++dryPos_ == latency_)
                dryPos_ = 0;
        }
    }

    template <typename Params>
    void RunSlot(int slot,
                 const float* inL, const float* inR,
                 const float* keyL, const float* keyR,
                 const float (&dry)[2][BlockSize],
                 float* outL, float* outR,
                 int n,
                 const Params& params,
                 bool preserveDryDelta) noexcept
    {
        const StereoRoutingMode m = slotMode_[slot];
        if (m == StereoRoutingMode::Linked)
        {
            slots_[slot].ProcessLinked(inL, inR, keyL, keyR, outL, outR, n, params);
            return;
        }
        if (m == StereoRoutingMode::DualLR)
        {
            slots_[slot].ProcessDual(inL, inR, keyL, keyR, outL, outR, n, params, true, true);
            return;
        }

        float in0[BlockSize];
        float in1[BlockSize];
        float k0[BlockSize];
        float k1[BlockSize];
        float wet0[BlockSize];
        float wet1[BlockSize];
        for (int i = 0; i < n; ++i)
        {
            in0[i] = 0.5f * (inL[i] + inR[i]);
            in1[i] = 0.5f * (inL[i] - inR[i]);
            k0[i] = 0.5f * (keyL[i] + keyR[i]);
            k1[i] = 0.5f * (keyL[i] - keyR[i]);
        }
        const bool active0 = (m != StereoRoutingMode::Side);
        const bool active1 = (m != StereoRoutingMode::Mid);
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
        slots_[slot].ProcessDual(in0, in1, k0, k1, wet0, wet1, n, params, active0, active1);
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
        if (preserveDryDelta)
        {
            // Reconstruct wet delta relative to delayed float M/S so unity
            // passthrough (dm == ds == 0) is bit-exact in float.
            for (int i = 0; i < n; ++i)
            {
                const double mDry = static_cast<double>(0.5f * (dry[0][i] + dry[1][i]));
                const double sDry = static_cast<double>(0.5f * (dry[0][i] - dry[1][i]));
                const double dm = static_cast<double>(wet0[i]) - mDry;
                const double ds = static_cast<double>(wet1[i]) - sDry;
                outL[i] = static_cast<float>(static_cast<double>(dry[0][i]) + dm + ds);
                outR[i] = static_cast<float>(static_cast<double>(dry[1][i]) + dm - ds);
            }
        }
        else
        {
            for (int i = 0; i < n; ++i)
            {
                outL[i] = static_cast<float>(static_cast<double>(wet0[i]) + static_cast<double>(wet1[i]));
                outR[i] = static_cast<float>(static_cast<double>(wet0[i]) - static_cast<double>(wet1[i]));
            }
        }
    }

    template <typename Params>
    void RouteBlock(const float* inL, const float* inR,
                    const float* keyL, const float* keyR,
                    float* outL, float* outR,
                    int n,
                    const Params& params,
                    bool preserveDryDelta) noexcept
    {
        float dry[2][BlockSize];
        ReadAndPushDryBlock(inL, inR, dry, n);

        const bool wasFading = fade_ > 0;
        if (warm_ == 0 && fade_ == 0)
        {
            RunSlot(active_, inL, inR, keyL, keyR, dry, outL, outR, n, params, preserveDryDelta);
        }
        else
        {
            float wetL[2][BlockSize];
            float wetR[2][BlockSize];
            RunSlot(active_, inL, inR, keyL, keyR, dry, wetL[0], wetR[0], n, params, preserveDryDelta);
            RunSlot(1 - active_, inL, inR, keyL, keyR, dry, wetL[1], wetR[1], n, params, preserveDryDelta);
            if (warm_ > 0)
            {
                math::MemCopy(outL, wetL[0], static_cast<std::size_t>(n) * sizeof(float));
                math::MemCopy(outR, wetR[0], static_cast<std::size_t>(n) * sizeof(float));
                warm_ -= n;
                if (warm_ == 0)
                {
                    if (fadeLength_ > 0)
                        fade_ = fadeLength_;
                    else
                        active_ = 1 - active_;
                }
            }
            else
            {
                const double invFade = 1.0 / static_cast<double>(fadeLength_);
                for (int i = 0; i < n; ++i)
                {
                    --fade_;
                    const double w = 1.0 - static_cast<double>(fade_) * invFade;
                    outL[i] = static_cast<float>(
                        static_cast<double>(wetL[0][i]) + w * (static_cast<double>(wetL[1][i]) - static_cast<double>(wetL[0][i])));
                    outR[i] = static_cast<float>(
                        static_cast<double>(wetR[0][i]) + w * (static_cast<double>(wetR[1][i]) - static_cast<double>(wetR[0][i])));
                }
            }
        }

        const bool fadeDone = wasFading && fade_ == 0;
        if (fadeDone)
            active_ = 1 - active_;

        if ((fadeDone || (warm_ == 0 && fade_ == 0)) && hasQueued_)
        {
            const StereoRoutingMode q = queuedMode_;
            hasQueued_ = false;
            if (q != slotMode_[active_])
                StartStandby(q);
        }
    }

    Processor slots_[2] {};
    StereoRoutingMode slotMode_[2] { StereoRoutingMode::Linked, StereoRoutingMode::Linked };
    StereoRoutingMode queuedMode_ = StereoRoutingMode::Linked;
    int active_ = 0;
    bool first_ = true;
    bool hasQueued_ = false;
    int fade_ = 0;
    int warm_ = 0;
    int fadeLength_ = 960;
    int latency_ = MaxLatency;
    double sampleRate_ = 48000.0;
    float delay_[2][kRingStorage] {};
    int dryPos_ = 0;
    int dryFilled_ = 0;
};

} // namespace protocodus::dsp::control
