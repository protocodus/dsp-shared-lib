#pragma once

// Energy-preserving Nonlinear / Shimmer Feedback Delay Network (FDN).
//
// Acoustic & mathematical basis [reported]:
//   Dal Santo, G., Pi, X., Prawda, K., Schlecht, S. J., and Valimaki, V.,
//   "Shimmer Reverberation with Nonlinear Feedback Delay Networks", Proc. 29th
//   Int. Conf. on Digital Audio Effects (DAFx26), Cambridge, MA, Sept. 2026
//   (Best Paper Award).
//   URL: https://dafx.de/paper-archive/2026/papers/DAFx26_paper_05.pdf
//
//   Classical shimmer reverbs place pitch shifters outside the feedback loop or
//   ad-hoc inside an FDN where uncalibrated nonlinear gain causes runaway
//   buildup or uneven frequency decay. Here:
//     1) An N-line delay tank with coprime prime delays and slow quadrature
//        LFO modulation feeds a lossless ParaunitaryScatter matrix U(z) and
//        RT60-calibrated one-pole damping filters.
//     2) Inside the loop, harmonic expansion runs through one of three
//        energy-preserving operators:
//        - PitchShift: dual-head Hann-windowed fractional-delay pitch shifter
//          per line (staggered grain phases across lines to suppress AM ripple)
//          with exact RMS-normalized overlap weights and power-preserving
//          sqrt(1 - m^2) / m wet blend.
//        - HarmonicFold: smooth odd+even saturator + DC blocker normalized by
//          a fast smoothed input/output RMS ratio so nonlinear overtones bloom
//          without exceeding the target RT60 decay envelope.
//        - Hybrid: combines both operators under the same energy bound.
//
// Placement & real-time invariants:
//   - Large object (heap-allocate with std::make_unique). alignof <= 8.
//   - Header-only C++17, zero <cmath>/<cstring>/<vector>.
//   - O(1) audio-thread-safe Reset() via horizon tracking; Clear() for setup.
//   - Non-finite inputs sanitize cleanly; IsSilent() re-enters true after tail decay.

#include "ProtocodusDSP/Filters/DelayLine.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Oscillators/Quadrature.h"
#include "ProtocodusDSP/Reverbs/ParaunitaryScatter.h"

#include <array>
#include <cstddef>

namespace protocodus::dsp::reverbs {

enum class ShimmerMode
{
    PitchShift,
    HarmonicFold,
    Hybrid
};

struct ShimmerFdnConfig
{
    double rt60Seconds = 4.5;          // [estimate] target low-band decay time (s)
    double dampingHz = 6500.0;         // [estimate] one-pole HF rolloff inside feedback loop (Hz)
    double shimmerMix = 0.45;          // [estimate] 0..1 loop fraction routed through pitch/harmonic expansion
    double pitchSemitones = 12.0;      // [estimate] loop pitch shift (-24..+24 semitones)
    double harmonicDrive = 2.0;        // [estimate] harmonic fold drive in [0.1, 8.0]
    double stereoWidth = 0.85;         // [estimate] 0..1 stereo decorrelation width
    double modRateHz = 0.35;           // [estimate] tank LFO modulation rate (Hz)
    double modDepthMs = 0.65;          // [estimate] tank LFO excursion (ms)
    int diffusionStages = 3;           // [estimate] 1..4 paraunitary scattering stages
    ShimmerMode mode = ShimmerMode::PitchShift;
};

template <std::size_t Lines = 8, std::size_t MaxDelaySamples = 16384>
class ShimmerFdn
{
    static_assert(Lines == 4 || Lines == 8 || Lines == 16,
                  "ShimmerFdn Lines must be 4, 8, or 16");
    static_assert(MaxDelaySamples >= 1024,
                  "ShimmerFdn MaxDelaySamples must be >= 1024");

public:
    static constexpr std::size_t kLines = Lines;
    static constexpr std::size_t kMaxDelaySamples = MaxDelaySamples;
    static constexpr std::size_t kScatterStorageFloats = Lines * 1024u;

    void Prepare(double sampleRate) noexcept
    {
        sampleRate_ = (math::IsFinite(sampleRate) && sampleRate > 0.0)
            ? math::Clamp(sampleRate, 8000.0, 1536000.0)
            : 48000.0;

        // [estimate] Coprime base delay times (~29 ms .. ~79 ms) scaled cleanly to sampleRate_.
        static constexpr std::array<double, 16> kBaseMs {
            29.3, 34.7, 41.9, 47.3, 54.1, 61.7, 68.3, 76.9,
            31.7, 38.9, 44.3, 50.9, 58.7, 64.1, 72.7, 81.1
        };

        maxBaseDelay_ = 16;
        for (std::size_t i = 0; i < Lines; ++i)
        {
            const int target = math::RoundToInt(kBaseMs[i] * 0.001 * sampleRate_);
            // Reserve headroom for pitch-shifter grain + modulation excursion.
            const int capped = math::Clamp(target, 32, static_cast<int>(MaxDelaySamples) - 256);
            baseDelay_[i] = capped;
            if (capped > maxBaseDelay_)
                maxBaseDelay_ = capped;
        }

        // Grain length ~44 ms clamped to fit comfortably within every line.
        const int desiredGrain = math::RoundToInt(0.044 * sampleRate_);
        int minDelay = baseDelay_[0];
        for (std::size_t i = 1; i < Lines; ++i)
            minDelay = math::Min(minDelay, baseDelay_[i]);
        grainSamples_ = static_cast<double>(math::Clamp(desiredGrain, 64, math::Max(64, minDelay - 64)));

        // Smooth RMS follower (~8 ms time constant) for energy-preserving HarmonicFold.
        rmsAlpha_ = 1.0 - math::Exp(-1.0 / (0.008 * sampleRate_));
        dcAlpha_ = math::Exp(-math::kTwoPi * 15.0 / sampleRate_);

        prepared_ = true;
        UpdateDerivedConfig();
        Reset();
    }

    // Safe to call before Prepare().
    void SetConfig(const ShimmerFdnConfig& cfg) noexcept
    {
        config_.rt60Seconds = (math::IsFinite(cfg.rt60Seconds) && cfg.rt60Seconds > 0.05)
            ? math::Clamp(cfg.rt60Seconds, 0.05, 60.0)
            : 4.5;
        config_.dampingHz = (math::IsFinite(cfg.dampingHz) && cfg.dampingHz > 20.0)
            ? math::Clamp(cfg.dampingHz, 20.0, 20000.0)
            : 6500.0;
        config_.shimmerMix = math::IsFinite(cfg.shimmerMix)
            ? math::Clamp(cfg.shimmerMix, 0.0, 1.0)
            : 0.45;
        config_.pitchSemitones = math::IsFinite(cfg.pitchSemitones)
            ? math::Clamp(cfg.pitchSemitones, -24.0, 24.0)
            : 12.0;
        config_.harmonicDrive = math::IsFinite(cfg.harmonicDrive)
            ? math::Clamp(cfg.harmonicDrive, 0.1, 10.0)
            : 2.0;
        config_.stereoWidth = math::IsFinite(cfg.stereoWidth)
            ? math::Clamp(cfg.stereoWidth, 0.0, 1.0)
            : 0.85;
        config_.modRateHz = (math::IsFinite(cfg.modRateHz) && cfg.modRateHz >= 0.0)
            ? math::Clamp(cfg.modRateHz, 0.0, 10.0)
            : 0.35;
        config_.modDepthMs = (math::IsFinite(cfg.modDepthMs) && cfg.modDepthMs >= 0.0)
            ? math::Clamp(cfg.modDepthMs, 0.0, 5.0)
            : 0.65;
        config_.diffusionStages = math::Clamp(cfg.diffusionStages, 1, 4);
        config_.mode = cfg.mode;

        if (prepared_)
            UpdateDerivedConfig();
    }

    // O(1) audio-thread-safe reset using horizon tracking.
    void Reset() noexcept
    {
        for (std::size_t i = 0; i < Lines; ++i)
        {
            writePos_[i] = 0;
            validSamples_[i] = 0;
            lpState_[i] = 0.0;
            dcPrevIn_[i] = 0.0;
            dcPrevOut_[i] = 0.0;
            grainPhase_[i] = static_cast<double>(i) / static_cast<double>(Lines);
            // Distinct golden-angle initial LFO phases per line.
            const double phi = static_cast<double>(i) * 2.39996322972865332;
            math::SinCos(phi, lfoSin_[i], lfoCos_[i]);
        }
        rmsPreSq_ = 0.0;
        rmsShapedSq_ = 0.0;
        rmsPostSq_ = 0.0;
        scatter_.Reset();
        silentTicks_ = maxBaseDelay_ + 64;
        silent_ = true;
    }

    // Setup-time zero-fill of all line storage.
    void Clear() noexcept
    {
        for (std::size_t i = 0; i < Lines; ++i)
        {
            for (std::size_t s = 0; s < MaxDelaySamples; ++s)
                lines_[i][s] = 0.0f;
        }
        scatterStorage_.fill(0.0f);
        Reset();
    }

    void Process(float inL, float inR, float& outL, float& outR) noexcept
    {
        const float safeL = math::FlushTiny(inL, 1.0e-24f);
        const float safeR = math::FlushTiny(inR, 1.0e-24f);
        if (!prepared_)
        {
            outL = 0.0f;
            outR = 0.0f;
            return;
        }

        const bool inputActive = (math::Abs(safeL) > 1.0e-18f) || (math::Abs(safeR) > 1.0e-18f);
        if (silent_ && !inputActive)
        {
            outL = 0.0f;
            outR = 0.0f;
            return;
        }

        // Advance LFO quadratures & read modulated + pitch-shifted delay taps.
        double loopPreEnergy = 0.0;
        double loopInEnergy = 0.0;
        double loopShapedEnergy = 0.0;
        float shapedTmp[Lines] {};
        float dryTap[Lines] {};

        const double mix = config_.shimmerMix;
        const double dryMix = math::Sqrt(math::Max(0.0, 1.0 - mix * mix));
        const double invLines = 1.0 / static_cast<double>(Lines);

        for (std::size_t i = 0; i < Lines; ++i)
        {
            const auto q = oscillators::RotateQuadrature(lfoCos_[i], lfoSin_[i], lfoDc_, lfoDs_);
            lfoCos_[i] = q.cosine;
            lfoSin_[i] = q.sine;

            const double modOffset = q.sine * modDepthSamples_;
            const double readDelay = static_cast<double>(baseDelay_[i]) + modOffset;
            const double tap = ReadLineInterpolated(i, readDelay);
            dryTap[i] = static_cast<float>(tap);
            loopPreEnergy += tap * tap;

            if (config_.mode == ShimmerMode::PitchShift || config_.mode == ShimmerMode::Hybrid)
            {
                const double p0 = grainPhase_[i];
                double p1 = p0 + 0.5;
                if (p1 >= 1.0)
                    p1 -= 1.0;

                const double d0 = p0 * grainSamples_;
                const double d1 = p1 * grainSamples_;

                const double grainBase = math::Max(8.0, static_cast<double>(baseDelay_[i]) - grainSamples_);
                const double s0 = ReadLineInterpolated(i, grainBase + d0);
                const double s1 = ReadLineInterpolated(i, grainBase + d1);

                // Hann weights normalized to exact unit RMS sum (w0^2 + w1^2 = 1).
                double sinP0 = 0.0, cosP0 = 1.0;
                math::SinCos(math::kPi * p0, sinP0, cosP0);
                const double w0Raw = sinP0 * sinP0;
                const double w1Raw = 1.0 - w0Raw;
                const double invNorm = 1.0 / math::Sqrt(math::Max(0.25, w0Raw * w0Raw + w1Raw * w1Raw));

                const double shifted = (w0Raw * s0 + w1Raw * s1) * invNorm;

                double nextP = p0 + grainStep_;
                nextP -= static_cast<double>(math::FloorToInt(nextP));
                if (nextP < 0.0)
                    nextP += 1.0;
                grainPhase_[i] = nextP;

                if (config_.mode == ShimmerMode::PitchShift)
                {
                    shapedTmp[i] = static_cast<float>(dryMix * tap + mix * shifted);
                }
                else
                {
                    const double blend = 0.65 * shifted + 0.35 * tap;
                    shapedTmp[i] = static_cast<float>(blend);
                }
            }
            else
            {
                shapedTmp[i] = dryTap[i];
            }

            if (config_.mode == ShimmerMode::HarmonicFold || config_.mode == ShimmerMode::Hybrid)
            {
                const double x = static_cast<double>(shapedTmp[i]);
                loopInEnergy += x * x;

                const double d = config_.harmonicDrive;
                const double odd = math::TanhFast(d * x);
                const double even = (x * x) / (1.0 + math::Abs(x));
                const double rawNonlin = odd + 0.30 * d * even;

                // Per-line DC blocker so asymmetric fold never shifts bias.
                const double dcOut = rawNonlin - dcPrevIn_[i] + dcAlpha_ * dcPrevOut_[i];
                dcPrevIn_[i] = rawNonlin;
                dcPrevOut_[i] = math::FlushTiny(dcOut);

                shapedTmp[i] = static_cast<float>(dcOut);
                loopShapedEnergy += dcOut * dcOut;
            }
        }

        const double meanPreSq = loopPreEnergy * invLines;
        rmsPreSq_ += rmsAlpha_ * (meanPreSq - rmsPreSq_);

        if (config_.mode == ShimmerMode::HarmonicFold || config_.mode == ShimmerMode::Hybrid)
        {
            const double meanShapedSq = loopShapedEnergy * invLines;
            rmsShapedSq_ += rmsAlpha_ * (meanShapedSq - rmsShapedSq_);

            // Match folded harmonic branch RMS to input loop RMS before wet/dry blend.
            const double normGain = (rmsShapedSq_ > 1.0e-24)
                ? math::Min(2.0, math::Sqrt((loopInEnergy * invLines + rmsPreSq_ * 0.5 + 1.0e-24) / (rmsShapedSq_ + 1.0e-24)))
                : 0.0;
            const double wet = mix;
            const double dry = dryMix;
            for (std::size_t i = 0; i < Lines; ++i)
            {
                const double nl = static_cast<double>(shapedTmp[i]) * normGain;
                shapedTmp[i] = static_cast<float>(dry * static_cast<double>(dryTap[i]) + wet * nl);
            }
        }

        // Strict passive loop energy cap across all modes so coherent harmonics never amplify feedback.
        double loopPostEnergy = 0.0;
        for (std::size_t i = 0; i < Lines; ++i)
        {
            const double v = static_cast<double>(shapedTmp[i]);
            loopPostEnergy += v * v;
        }
        rmsPostSq_ += rmsAlpha_ * ((loopPostEnergy * invLines) - rmsPostSq_);

        double passiveScale = (rmsPostSq_ > rmsPreSq_ && rmsPostSq_ > 1.0e-24)
            ? math::Min(1.0, math::Sqrt((rmsPreSq_ + 1.0e-24) / (rmsPostSq_ + 1.0e-24)))
            : 1.0;
        if (loopPostEnergy > 1.2 * loopPreEnergy + 1.0e-18)
        {
            const double instCap = math::Sqrt((1.2 * loopPreEnergy + 1.0e-18) / (loopPostEnergy + 1.0e-24));
            passiveScale = math::Min(passiveScale, instCap);
        }
        if (passiveScale < 1.0)
        {
            const float ps = static_cast<float>(passiveScale);
            for (std::size_t i = 0; i < Lines; ++i)
                shapedTmp[i] *= ps;
        }

        // Lossless paraunitary scattering matrix mixes across all lines.
        float scattered[Lines] {};
        scatter_.Process(shapedTmp, scattered);

        // Input injection + RT60 damping filter + write back to delay lines.
        const double inScale = 1.0 / math::Sqrt(static_cast<double>(Lines));
        const double mid = 0.5 * (static_cast<double>(safeL) + static_cast<double>(safeR));
        const double side = 0.5 * (static_cast<double>(safeL) - static_cast<double>(safeR));

        double sumL = 0.0;
        double sumR = 0.0;
        float maxLoopAbs = 0.0f;

        for (std::size_t i = 0; i < Lines; ++i)
        {
            const double sign = (i & 1u) ? -1.0 : 1.0;
            const double inj = (mid + sign * side) * inScale;

            // One-pole lowpass + target RT60 attenuation per line.
            const double sVal = static_cast<double>(scattered[i]) * lineGain_[i];
            lpState_[i] = math::FlushTiny(lpB0_ * sVal + lpA1_ * lpState_[i]);
            const double writeSample = inj + lpState_[i];

            const float wf = math::FlushTiny(static_cast<float>(writeSample), 1.0e-24f);
            const int wp = writePos_[i];
            lines_[i][wp] = wf;
            writePos_[i] = (wp + 1 >= static_cast<int>(MaxDelaySamples)) ? 0 : (wp + 1);
            if (validSamples_[i] < static_cast<int>(MaxDelaySamples))
                ++validSamples_[i];

            const float tapAbs = math::Abs(dryTap[i]);
            if (tapAbs > maxLoopAbs)
                maxLoopAbs = tapAbs;
            const float wAbs = math::Abs(wf);
            if (wAbs > maxLoopAbs)
                maxLoopAbs = wAbs;

            // Balanced stereo output matrix with configurable width.
            const double wPos = (i & 1u) ? -1.0 : 1.0;
            const double lTap = static_cast<double>(dryTap[i]);
            const double pan = 0.5 * (1.0 + config_.stereoWidth * wPos);
            sumL += lTap * pan;
            sumR += lTap * (1.0 - pan);
        }

        const double outNorm = math::Sqrt(2.0 / static_cast<double>(Lines));
        outL = math::FlushTiny(static_cast<float>(sumL * outNorm), 1.0e-24f);
        outR = math::FlushTiny(static_cast<float>(sumR * outNorm), 1.0e-24f);

        const float peak = math::Max(maxLoopAbs, math::Max(math::Abs(outL), math::Abs(outR)));
        if (inputActive || peak > 1.0e-13f)
        {
            silentTicks_ = 0;
            silent_ = false;
        }
        else
        {
            if (silentTicks_ <= maxBaseDelay_ + 64)
                ++silentTicks_;
            if (silentTicks_ > maxBaseDelay_ + 64)
                silent_ = true;
        }
    }

    void ProcessBlock(const float* inL, const float* inR,
                      float* outL, float* outR, int numSamples) noexcept
    {
        if (inL == nullptr || inR == nullptr || outL == nullptr || outR == nullptr || numSamples <= 0)
            return;
        for (int n = 0; n < numSamples; ++n)
            Process(inL[n], inR[n], outL[n], outR[n]);
    }

    bool IsPrepared() const noexcept { return prepared_; }
    bool IsSilent() const noexcept { return silent_; }

private:
    void UpdateDerivedConfig() noexcept
    {
        const int stages = math::Clamp(config_.diffusionStages, 1, 4);
        if (stages != activeStages_ || !scatter_.IsPrepared())
        {
            activeStages_ = stages;
            scatter_.PrepareColorless(scatterStorage_.data(), scatterStorage_.size(),
                                      sampleRate_, static_cast<std::size_t>(stages));
        }

        // g_i = 10^(-3 * delaySeconds_i / RT60)
        for (std::size_t i = 0; i < Lines; ++i)
        {
            const double delaySec = static_cast<double>(baseDelay_[i]) / sampleRate_;
            const double expArg = -6.907755278982137 * delaySec / config_.rt60Seconds; // -3 * ln(10)
            lineGain_[i] = math::Exp(expArg);
        }

        // One-pole damping filter inside feedback loop.
        const double wc = math::kTwoPi * math::Min(config_.dampingHz, 0.45 * sampleRate_) / sampleRate_;
        lpA1_ = math::Exp(-wc);
        lpB0_ = 1.0 - lpA1_;

        // LFO step.
        const double lfoStepRad = math::kTwoPi * config_.modRateHz / sampleRate_;
        math::SinCos(lfoStepRad, lfoDs_, lfoDc_);
        modDepthSamples_ = config_.modDepthMs * 0.001 * sampleRate_;

        // Grain phase step: rate = 1 - 2^(semitones / 12) so upward shift reads faster (advances delay backward).
        const double pitchRatio = math::Exp2(config_.pitchSemitones / 12.0);
        grainStep_ = (1.0 - pitchRatio) / grainSamples_;
    }

    double ReadLineInterpolated(std::size_t lineIdx, double delaySamples) const noexcept
    {
        const double d = math::Clamp(delaySamples, 1.0, static_cast<double>(MaxDelaySamples) - 3.0);
        const int i0 = math::FloorToInt(d);
        const double frac = d - static_cast<double>(i0);
        const int valid = validSamples_[lineIdx];
        if (i0 + 1 >= valid)
            return 0.0;

        const int wp = writePos_[lineIdx];
        int idx0 = wp - i0;
        if (idx0 < 0)
            idx0 += static_cast<int>(MaxDelaySamples);
        int idx1 = idx0 - 1;
        if (idx1 < 0)
            idx1 += static_cast<int>(MaxDelaySamples);

        const double s0 = static_cast<double>(lines_[lineIdx][idx0]);
        const double s1 = static_cast<double>(lines_[lineIdx][idx1]);
        return s0 + frac * (s1 - s0);
    }

    ShimmerFdnConfig config_ {};
    double sampleRate_ = 48000.0;
    double grainSamples_ = 2048.0;
    double grainStep_ = 0.0;
    double rmsAlpha_ = 0.003;
    double dcAlpha_ = 0.998;
    double lpB0_ = 0.5;
    double lpA1_ = 0.5;
    double lfoDc_ = 1.0;
    double lfoDs_ = 0.0;
    double modDepthSamples_ = 0.0;
    double rmsPreSq_ = 0.0;
    double rmsShapedSq_ = 0.0;
    double rmsPostSq_ = 0.0;

    int activeStages_ = 0;
    int maxBaseDelay_ = 16;
    int silentTicks_ = 1;
    bool prepared_ = false;
    bool silent_ = true;

    std::array<int, Lines> baseDelay_ {};
    std::array<int, Lines> writePos_ {};
    std::array<int, Lines> validSamples_ {};
    std::array<double, Lines> lineGain_ {};
    std::array<double, Lines> lpState_ {};
    std::array<double, Lines> dcPrevIn_ {};
    std::array<double, Lines> dcPrevOut_ {};
    std::array<double, Lines> grainPhase_ {};
    std::array<double, Lines> lfoCos_ {};
    std::array<double, Lines> lfoSin_ {};

    ParaunitaryScatter<Lines, 4> scatter_ {};
    std::array<float, kScatterStorageFloats> scatterStorage_ {};
    std::array<std::array<float, MaxDelaySamples>, Lines> lines_ {};
};

} // namespace protocodus::dsp::reverbs
