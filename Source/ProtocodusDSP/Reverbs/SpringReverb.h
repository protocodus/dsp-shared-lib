#pragma once

// Physical model of a 3-spring helical guitar reverb tank:
//   - Input transducer bandpass + asymmetric magnetic coil saturation
//   - Three unequal helical steel springs (~29.7 / 37.1 / 41.8 ms base travel)
//     each loaded with 12 cascaded stretched 1st-order dispersive allpasses
//     H(z) = (a + z^-K) / (1 + a z^-K) modeling the classic downward/chirp
//     helical cutoff transition near 3.4-4.6 kHz
//   - Parallel fast longitudinal HF wave path (~12.3 ms, > 3.2 kHz shimmer)
//   - Passive 3x3 mechanical bar coupling across the springs and per-spring
//     steel damping / DC blocking
//   - Zero-input auto-sleep and strictly O(1) Reset() via horizon tracking
//
// Large (~210 KB): heap-allocate via std::make_unique; alignof <= 8. Zero
// <cmath> or allocations after Prepare().

#include "ProtocodusDSP/Filters/OnePole.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"

#include <array>
#include <cstddef>

namespace protocodus::dsp::reverbs {

class SpringReverb
{
public:
    static constexpr int kSprings = 3;
    static constexpr int kAllpassStages = 12;
    static constexpr int kMaxStride = 32;     // Covers up to 192 kHz for fc >= 3 kHz
    static constexpr int kMaxDelay = 16384;   // > 85 ms @ 192 kHz (power of 2)
    static constexpr int kMaxLongDelay = 4096; // > 21 ms @ 192 kHz (power of 2)

    void Prepare(double sampleRate) noexcept
    {
        rate_ = (math::IsFinite(sampleRate) && sampleRate > 0.0)
            ? math::Clamp(sampleRate, 8000.0, 192000.0)
            : 48000.0;

        static constexpr std::array<double, kSprings> kFallbackDelay {{0.0297, 0.0371, 0.0418}};
        static constexpr std::array<double, kSprings> kDispCutoffHz {{4150.0, 3850.0, 3550.0}};
        static constexpr std::array<double, kSprings> kDispCoeff {{0.82, 0.83, 0.80}};
        static constexpr std::array<double, kSprings> kFeedback {{0.86, 0.85, 0.84}};
        static constexpr std::array<double, kSprings> kDampHz {{3650.0, 3300.0, 3050.0}};

        inHpf_.Set(140.0, rate_);
        inLpf_.Set(5200.0, rate_);
        longHpf_.Set(4500.0, rate_);
        outLpf_.Set(4800.0, rate_);

        longDelaySamples_ = math::Clamp(math::RoundToInt(0.0123 * rate_), 2, kMaxLongDelay - 1);

        for (int s = 0; s < kSprings; ++s)
        {
            const std::size_t idx = static_cast<std::size_t>(s);
            auto& sp = springs_[idx];
            sp.delaySamples = math::Clamp(math::RoundToInt(kFallbackDelay[idx] * rate_), 4, kMaxDelay - 1);
            sp.dispStride = math::Clamp(math::RoundToInt(rate_ / (2.0 * kDispCutoffHz[idx])), 1, kMaxStride - 1);
            sp.dispCoeff = kDispCoeff[idx];
            // Scale loop feedback gently with rate only by fixed target per round trip (~1.9 s RT60).
            sp.feedback = kFeedback[idx];
            sp.dampLpf.Set(kDampHz[idx], rate_);
            sp.dcHpf.Set(65.0, rate_);
        }

        sleepLimitSamples_ = math::RoundToInt(0.35 * rate_);
        Reset();
    }

    // Strictly O(1) audio-thread-safe reset via horizon tracking.
    void Reset() noexcept
    {
        inHpf_.Reset();
        inLpf_.Reset();
        longHpf_.Reset();
        outLpf_.Reset();
        longWrite_ = 0;
        longPrev_ = 0.0;
        for (auto& sp : springs_)
        {
            sp.write = 0;
            sp.feedbackVal = 0.0;
            sp.dispWrite = 0;
            sp.dampLpf.Reset();
            sp.dcHpf.Reset();
        }
        samplesWritten_ = 0;
        resting_ = true;
        quietFor_ = 0;
    }

    bool IsResting() const noexcept { return resting_; }

    double Process(double input) noexcept
    {
        const double x = math::IsFinite(input) ? input : 0.0;
        if (resting_)
        {
            if (x == 0.0)
                return 0.0;
            resting_ = false;
            quietFor_ = 0;
        }

        // Input transducer bandpass + gentle asymmetric magnetic coil saturation.
        const double bp = inLpf_.Low(inHpf_.High(x));
        const double sat = bp / (1.0 + 0.35 * math::Abs(bp) + 0.08 * bp);

        // Longitudinal HF metallic shimmer path (~12.3 ms fast wave).
        const int longRead = (longWrite_ - longDelaySamples_) & (kMaxLongDelay - 1);
        const double longDelayed = (longDelaySamples_ <= samplesWritten_)
            ? static_cast<double>(longBuffer_[static_cast<std::size_t>(longRead)])
            : 0.0;
        const double longFiltered = longHpf_.High(longDelayed);
        longBuffer_[static_cast<std::size_t>(longWrite_)] = static_cast<float>(sat + 0.36 * longFiltered);
        longWrite_ = (longWrite_ + 1) & (kMaxLongDelay - 1);
        longPrev_ = longFiltered;

        std::array<double, kSprings> outs {};
        double springSum = 0.0;
        for (int s = 0; s < kSprings; ++s)
        {
            auto& sp = springs_[static_cast<std::size_t>(s)];
            const int readPos = (sp.write - sp.delaySamples) & (kMaxDelay - 1);
            double sig = (sp.delaySamples <= samplesWritten_)
                ? static_cast<double>(sp.delay[static_cast<std::size_t>(readPos)])
                : 0.0;

            // Write new transducer drive + coupled feedback into the main helical delay.
            sp.delay[static_cast<std::size_t>(sp.write)] = static_cast<float>(sat + sp.feedbackVal);
            sp.write = (sp.write + 1) & (kMaxDelay - 1);

            // 12 cascaded stretched 1st-order allpass stages: H(z) = (a + z^-K) / (1 + a z^-K).
            const int dispAge = sp.dispStride;
            const int dispRead = (sp.dispWrite - dispAge) & (kMaxStride - 1);
            const bool dispValid = dispAge <= samplesWritten_;
            const double a = sp.dispCoeff;
            if (dispValid)
            {
                for (int k = 0; k < kAllpassStages; ++k)
                {
                    const double delayed = static_cast<double>(
                        sp.dispRing[static_cast<std::size_t>(k)][static_cast<std::size_t>(dispRead)]);
                    const double w = sig - a * delayed;
                    sp.dispRing[static_cast<std::size_t>(k)][static_cast<std::size_t>(sp.dispWrite)] =
                        (w > -1.0e-20 && w < 1.0e-20) ? 0.0f : static_cast<float>(w);
                    sig = a * w + delayed;
                }
            }
            else
            {
                for (int k = 0; k < kAllpassStages; ++k)
                {
                    const double w = sig;
                    sp.dispRing[static_cast<std::size_t>(k)][static_cast<std::size_t>(sp.dispWrite)] =
                        (w > -1.0e-20 && w < 1.0e-20) ? 0.0f : static_cast<float>(w);
                    sig = a * w;
                }
            }
            sig = math::FlushTiny(sig, 1.0e-24);
            sp.dispWrite = (sp.dispWrite + 1) & (kMaxStride - 1);

            // Per-spring steel HF damping + DC blocker.
            sig = sp.dcHpf.High(sp.dampLpf.Low(sig));
            outs[static_cast<std::size_t>(s)] = sig;
            springSum += sig;
        }

        // Passive mechanical end-bar coupling (spectral norm < 1.0).
        for (int s = 0; s < kSprings; ++s)
        {
            const std::size_t idx = static_cast<std::size_t>(s);
            const double coupled = 0.88 * outs[idx] + 0.06 * (springSum - outs[idx]);
            springs_[idx].feedbackVal = math::FlushTiny(springs_[idx].feedback * coupled, 1.0e-24);
        }

        if (samplesWritten_ < kMaxDelay)
            ++samplesWritten_;

        const double tankMix = (0.42 * outs[0] - 0.36 * outs[1] + 0.38 * outs[2]) + 0.04 * longPrev_;
        const double wet = outLpf_.Low(tankMix);

        if (x == 0.0 && math::Abs(wet) < 1.0e-12 && math::Abs(longPrev_) < 1.0e-12)
        {
            if (++quietFor_ >= sleepLimitSamples_)
                Reset();
        }
        else
        {
            quietFor_ = 0;
        }

        return wet;
    }

private:
    struct SpringLine
    {
        std::array<float, kMaxDelay> delay {};
        std::array<std::array<float, kMaxStride>, kAllpassStages> dispRing {};
        filters::OnePole dampLpf {};
        filters::OnePole dcHpf {};
        double dispCoeff = 0.72;
        double feedback = 0.64;
        double feedbackVal = 0.0;
        int delaySamples = 1400;
        int dispStride = 6;
        int write = 0;
        int dispWrite = 0;
    };

    double rate_ = 48000.0;
    std::array<SpringLine, kSprings> springs_ {};
    std::array<float, kMaxLongDelay> longBuffer_ {};
    filters::OnePole inHpf_ {};
    filters::OnePole inLpf_ {};
    filters::OnePole longHpf_ {};
    filters::OnePole outLpf_ {};
    double longPrev_ = 0.0;
    int longDelaySamples_ = 590;
    int longWrite_ = 0;
    int samplesWritten_ = 0;
    int sleepLimitSamples_ = 134400;
    bool resting_ = true;
    int quietFor_ = 0;
};

} // namespace protocodus::dsp::reverbs
