#pragma once

// The portfolio's output stage: an optional guard compressor, then a
// linked look-ahead peak limiter with a configurable ceiling (nominal -1.5 dBFS)
// and optional multi-bus channel link groups. While neither processor needs to
// act, the delayed input passes bit for bit. When limiting acts, inward gain
// rounding and output clamping guarantee |sample| <= ceiling (never 1 ULP over).
//
// From reason-rack-extensions, Tools/portfolio/Source/DSP/OutputStage.h
// at 2f700bd06. Types live in `protocodus::dsp::dynamics` and are re-exported
// into `protocodus` for backward compatibility.
//
// The limiter: each frame's needed gain (ceiling over its peak, or 1) is held
// at the lowest within the window, released exponentially toward 1, then
// averaged over the same window, and the input is delayed by one sample less
// than the window. The gain therefore ramps down across the window before a
// peak and has reached that peak's gain, or less, as the peak leaves the
// delay (Signalsmith Audio, "Designing a straightforward limiter", 2022),
// with no gain step anywhere: no distortion beyond the slow gain change.
//
// The compressor keeps the hardest playing out of the red of a VU meter,
// which a peak limiter alone cannot do for an instrument whose loud chords
// are dense: it acts on power over tens of milliseconds, not on peaks. Its
// soft knee is Giannoulis, Massberg and Reiss, "Digital Dynamic Range
// Compressor Design", JAES 60(6), 2012.
//
// Header-only, JUCE-free C++17, zero allocation, libm-free (uses
// Math/Builtins.h and Math/FastMath.h).

#include "ProtocodusDSP/Dynamics/SlidingMinimum.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace protocodus::dsp::dynamics {

namespace detail {

// Four-times Kaiser (beta 8.6) polyphase true-peak detector kernel (Maremba):
// three fractional phases (0.25, 0.50, 0.75) plus actual samples, 32 taps per
// phase. Detector only; the delayed audio never passes through this FIR.
inline constexpr int kTruePeakTaps = 32;
inline constexpr double kTruePeakMaximumL1 = 2.366697;
inline constexpr float kTruePeakPhases[3][kTruePeakTaps] = {
    {-7.00001474e-05f, 0.000220266113f, -0.000525522802f, 0.00107626955f, -0.00199127034f, 0.0034211427f, -0.00555404229f, 0.00862740539f, -0.0129540749f, 0.0189812593f, -0.027427651f, 0.0396273099f, -0.0585226417f, 0.0923178345f, -0.17567198f, 0.899440885f, 0.297454894f, -0.122530997f, 0.0725760162f, -0.0479313731f, 0.0329323784f, -0.0228396431f, 0.0157190468f, -0.0106103271f, 0.00695584388f, -0.00438623596f, 0.00263106194f, -0.00147962093f, 0.00076348742f, -0.000348489208f, 0.000130399872f, -3.16281512e-05f},
    {-6.85502091e-05f, 0.000242014372f, -0.000608378963f, 0.0012863545f, -0.00243347371f, 0.0042509078f, -0.00699039409f, 0.0109679177f, -0.0165939108f, 0.0244411789f, -0.0354011506f, 0.05106638f, -0.0747888237f, 0.115296774f, -0.204789385f, 0.63412255f, 0.63412255f, -0.204789385f, 0.115296774f, -0.0747888237f, 0.05106638f, -0.0354011506f, 0.0244411789f, -0.0165939108f, 0.0109679177f, -0.00699039409f, 0.0042509078f, -0.00243347371f, 0.0012863545f, -0.000608378963f, 0.000242014372f, -6.85502091e-05f},
    {-3.16281512e-05f, 0.000130399872f, -0.000348489208f, 0.00076348742f, -0.00147962093f, 0.00263106194f, -0.00438623596f, 0.00695584388f, -0.0106103271f, 0.0157190468f, -0.0228396431f, 0.0329323784f, -0.0479313731f, 0.0725760162f, -0.122530997f, 0.297454894f, 0.899440885f, -0.17567198f, 0.0923178345f, -0.0585226417f, 0.0396273099f, -0.027427651f, 0.0189812593f, -0.0129540749f, 0.00862740539f, -0.00555404229f, 0.0034211427f, -0.00199127034f, 0.00107626955f, -0.000525522802f, 0.000220266113f, -7.00001474e-05f}
};

} // namespace detail

struct LimiterSettings {
    float ceiling = 0.84139514f;     // -1.5 dBFS (OutputStage::kCeiling)
    double releaseSeconds = 0.08;    // exponential release time constant
    double holdSeconds = 0.0;        // 0 = no hold; e.g. 0.030 for 30 ms LF hold
    bool truePeak = false;           // L1-guarded 4x polyphase FIR + sinusoidal inter-sample estimator
};

inline constexpr LimiterSettings kTruePeakLimiter { 0.84139514f, 0.06, 0.03, true };

// The compressor in front of the limiter; the default is none. It reads the
// louder channel's power, as Reason's channel meter does, smoothed over
// averageSeconds, then follows it with attackSeconds and releaseSeconds (0
// is unsmoothed or instant). The knee, kneeDb wide, is centred at
// thresholdDb of mean square (dBFS; 0 VU is -12 dBFS on Reason's default
// meter). A ratio of 1 is no compressor.
struct CompressorSettings {
    double thresholdDb = 0.0;
    double kneeDb = 0.0;
    double ratio = 1.0;
    double averageSeconds = 0.0;
    double attackSeconds = 0.0;
    double releaseSeconds = 0.0;
};

// The guard for a plucked instrument calibrated to -9 VU typical: power read
// over the meter's own 300 ms, and a knee 16 dB wide, from -11 to +5 VU on
// Reason's meter, at 10:1. Typical playing loses about 0.1 dB, every step in
// velocity still plays louder, and on Aculele and Aculyre the hardest chords
// stay at or under -1.4 VU, out of the red. A detector of 100 ms or less reads
// each pluck's attack louder than the meter does: with one, Aculele's
// velocity-127 chords read at most 0.5 dB over its 110 ones.
inline constexpr CompressorSettings kVuGuard { -15.0, 16.0, 10.0, 0.3, 0.01, 0.3 };

template <std::size_t Channels>
class OutputStage {
    static_assert(Channels >= 1 && Channels <= 64, "OutputStage channel count must be in [1, 64]");

public:
    static constexpr float kCeiling = 0.84139514f; // -1.5 dBFS
    static constexpr double kReleaseSeconds = 0.08;
    // The longest delay: 2 ms at 768 kHz, the 4x rate of a 192 kHz host.
    static constexpr int kMaximumDelay = 1536;
    // Frames between compressor gain updates; the gain ramps linearly
    // between them.
    static constexpr int kControlPeriod = 16;

    // The look-ahead at a rate: 2 ms, rounded down to a multiple of 4
    // samples. Rounded down, it is the host rate's look-ahead times the
    // factor at 2x and 4x of every standard rate (each 44.1 kHz multiple's
    // 2 ms is under a quarter sample past a whole one), so the latency a
    // wrapper reports, DelayFor(rate * factor) / factor, is the same at every
    // factor.
    [[nodiscard]] static int DelayFor(double sampleRate) noexcept {
        if (!math::IsFinite(sampleRate) || !(sampleRate > 0.0))
            return 4;
        const double scaled = math::Clamp(sampleRate / 2000.0, 1.0, static_cast<double>(kMaximumDelay / 4));
        return math::Clamp(4 * static_cast<int>(scaled), 4, kMaximumDelay);
    }

    void Prepare(double sampleRate, const CompressorSettings& compressor = {}) noexcept {
        Prepare(sampleRate, compressor, {});
    }

    void Prepare(double sampleRate, const CompressorSettings& compressor,
                 const LimiterSettings& limiter) noexcept {
        const double safeRate = (math::IsFinite(sampleRate) && sampleRate > 0.0)
            ? math::Clamp(sampleRate, 1.0, 1.0e7) : 48000.0;
        delay_ = DelayFor(safeRate);
        window_ = delay_ + 1;
        ceiling_ = math::IsFinite(limiter.ceiling) ? math::Max(limiter.ceiling, 1.0e-6f) : kCeiling;
        const double releaseSeconds = math::IsFinite(limiter.releaseSeconds)
            ? math::Max(limiter.releaseSeconds, 1.0e-6) : kReleaseSeconds;
        decay_ = static_cast<float>(math::Exp(-1.0 / (releaseSeconds * safeRate)));
        holdFrames_ = (math::IsFinite(limiter.holdSeconds) && limiter.holdSeconds > 0.0)
            ? static_cast<int>(math::Min(math::Ceil(limiter.holdSeconds * safeRate), 1.0e8)) : 0;
        truePeak_ = limiter.truePeak;
        gainWindow_ = truePeak_ ? math::Max(1, window_ - (detail::kTruePeakTaps - 1)) : window_;
        firSkipThreshold_ = static_cast<float>(static_cast<double>(ceiling_) / detail::kTruePeakMaximumL1);
        const double ratio = math::IsFinite(compressor.ratio) ? math::Max(compressor.ratio, 1.0) : 1.0;
        compressing_ = ratio > 1.0;
        slope_ = 1.0 - 1.0 / ratio;
        thresholdDb_ = math::IsFinite(compressor.thresholdDb) ? compressor.thresholdDb : 0.0;
        kneeDb_ = math::IsFinite(compressor.kneeDb) ? math::Max(compressor.kneeDb, 0.0) : 0.0;
        kneeStart_ = static_cast<float>(math::Exp10((thresholdDb_ - 0.5 * kneeDb_) / 10.0));
        const auto follow = [safeRate](double seconds) {
            return (math::IsFinite(seconds) && seconds > 0.0)
                ? static_cast<float>(1.0 - math::Exp(-1.0 / (seconds * safeRate))) : 1.0f;
        };
        average_ = follow(compressor.averageSeconds);
        attack_ = follow(compressor.attackSeconds);
        release_ = follow(compressor.releaseSeconds);

        groupCount_ = 1;
        channelGroup_.fill(0);
        for (auto& group : groups_) {
            group.ceiling = ceiling_;
            group.firSkipThreshold = firSkipThreshold_;
        }
        Reset();
    }

    template <std::size_t Groups>
    void Prepare(double sampleRate, const CompressorSettings& compressor,
                 const LimiterSettings& limiter,
                 const std::array<std::uint64_t, Groups>& linkMasks) noexcept {
        Prepare(sampleRate, compressor, limiter);
        SetLinkMasks(linkMasks.data(), linkMasks.size());
    }

    // Configures independent limiter link groups from channel bitmasks (bit c
    // assigns channel c to that group; unassigned channels fall back to group 0).
    void SetLinkMasks(const std::uint64_t* linkMasks, std::size_t groupCount) noexcept {
        if (linkMasks == nullptr || groupCount == 0) {
            groupCount_ = 1;
            channelGroup_.fill(0);
        } else {
            groupCount_ = math::Clamp<std::size_t>(groupCount, 1, Channels);
            channelGroup_.fill(0);
            for (std::size_t ch = 0; ch < Channels; ++ch) {
                const std::uint64_t bit = 1ull << ch;
                for (std::size_t g = 0; g < groupCount_; ++g) {
                    if ((linkMasks[g] & bit) != 0ull) {
                        channelGroup_[ch] = g;
                        break;
                    }
                }
            }
        }
        for (std::size_t g = 0; g < Channels; ++g)
            ResetGroupState(groups_[g]);
    }

    template <std::size_t Groups>
    void SetLinkMasks(const std::array<std::uint64_t, Groups>& linkMasks) noexcept {
        SetLinkMasks(linkMasks.data(), linkMasks.size());
    }

    void SetGroupCeiling(std::size_t group, float ceiling) noexcept {
        if (group >= groupCount_)
            return;
        const float clamped = math::IsFinite(ceiling) ? math::Max(ceiling, 1.0e-6f) : kCeiling;
        groups_[group].ceiling = clamped;
        groups_[group].firSkipThreshold = static_cast<float>(static_cast<double>(clamped) / detail::kTruePeakMaximumL1);
    }

    // Resets a single channel's delay and detector history in O(1) via horizon
    // tracking while preserving its link group's queued gain reduction.
    void ResetChannel(std::size_t channel) noexcept {
        if (channel >= Channels)
            return;
        channelDelayValid_[channel] = 0;
        channelFirValid_[channel] = 0;
        previous1_[channel] = 0.0;
        previous2_[channel] = 0.0;
        firHotFrames_[channel] = 0;
    }

    // Resets one link group's limiter gain state and all channels assigned to it in O(1).
    void ResetGroup(std::size_t group) noexcept {
        if (group >= groupCount_)
            return;
        ResetGroupState(groups_[group]);
        for (std::size_t ch = 0; ch < Channels; ++ch) {
            if (channelGroup_[ch] == group)
                ResetChannel(ch);
        }
    }

    // Strictly O(1) audio-thread-safe reset via lookahead/FIR/gain-window horizon tracking.
    void Reset() noexcept {
        averaged_ = envelope_ = 0.0f;
        from_ = to_ = 1.0f;
        phase_ = 0;
        for (std::size_t ch = 0; ch < Channels; ++ch)
            ResetChannel(ch);
        for (std::size_t g = 0; g < Channels; ++g)
            ResetGroupState(groups_[g]);
        frame_ = 0;
        delayIndex_ = windowIndex_ = firWrite_ = 0;
    }

    // Setup-time full zeroing of all lookahead, FIR, and gain-window rings.
    void Clear() noexcept {
        for (std::size_t ch = 0; ch < Channels; ++ch) {
            delayed_[ch].fill(0.0f);
            firHistory_[ch].fill(0.0f);
        }
        for (std::size_t g = 0; g < Channels; ++g)
            groups_[g].gains.fill(1.0f);
        Reset();
    }

    [[nodiscard]] int DelaySamples() const noexcept { return delay_; }
    [[nodiscard]] std::size_t GroupCount() const noexcept { return groupCount_; }
    [[nodiscard]] float Ceiling() const noexcept { return ceiling_; }

    // Processes one frame in place, returning it DelaySamples() late.
    void Process(std::array<float, Channels>& frame) noexcept {
        if (compressing_)
            Compress(frame);
        Limit(frame);
    }

private:
    struct LimiterGroup {
        SlidingMinimum<float, 2048> held; // power of two above kMaximumDelay
        std::array<float, kMaximumDelay + 1> gains {};
        float ceiling = kCeiling;
        float firSkipThreshold = 0.3555145f;
        float reduction = 0.0f;
        double sum = 2.0;
        int reduced = 0;
        int holdRemaining = 0;
        int validGains = 0;
    };

    void ResetGroupState(LimiterGroup& group) noexcept {
        group.held.Reset();
        group.reduction = 0.0f;
        group.sum = static_cast<double>(gainWindow_);
        group.reduced = 0;
        group.holdRemaining = 0;
        group.validGains = 0;
    }

    void Compress(std::array<float, Channels>& frame) noexcept {
        float power = 0.0f;
        for (const float sample : frame) {
            // Reject non-finite or extreme (> 1e15f, whose square overflows float) spikes
            // before squaring, and place the new term first so Max(x, power) never latches NaN.
            if (math::IsFinite(sample) && math::Abs(sample) <= 1.0e15f)
                power = math::Max(sample * sample, power);
        }
        averaged_ += (power - averaged_) * average_;
        envelope_ += (averaged_ - envelope_) * (averaged_ > envelope_ ? attack_ : release_);
        // After the input stops both decay toward 0 through subnormals,
        // which are slow without flush-to-zero; 1e-30 is 300 dB down.
        if (!(averaged_ >= 1.0e-30f) || !math::IsFinite(averaged_))
            averaged_ = 0.0f;
        if (!(envelope_ >= 1.0e-30f) || !math::IsFinite(envelope_))
            envelope_ = 0.0f;
        if (phase_ == 0) {
            from_ = to_;
            to_ = envelope_ > kneeStart_ ? Gain(envelope_) : 1.0f;
        }
        ++phase_;
        const float gain = phase_ == kControlPeriod
            ? to_ : from_ + (to_ - from_) * (static_cast<float>(phase_) / static_cast<float>(kControlPeriod));
        if (phase_ == kControlPeriod)
            phase_ = 0;
        if (gain != 1.0f)
            for (float& sample : frame)
                sample *= gain;
    }

    [[nodiscard]] float Gain(float power) const noexcept {
        const double over = 10.0 * math::Log10(static_cast<double>(power)) - thresholdDb_;
        const double reduction = kneeDb_ > 0.0 && over < 0.5 * kneeDb_
            ? slope_ * (over + 0.5 * kneeDb_) * (over + 0.5 * kneeDb_) / (2.0 * kneeDb_)
            : slope_ * over;
        return static_cast<float>(math::Exp10(-0.05 * math::Max(reduction, 0.0)));
    }

    float AdvanceGroupGain(LimiterGroup& group, float need) noexcept {
        const float hold = group.held.Push(need, frame_, static_cast<std::size_t>(window_));

        // Immediate attack, optional LF hold, exponential release on reduction (1 - gain).
        const float neededReduction = 1.0f - hold;
        if (holdFrames_ == 0) {
            float released = group.reduction * decay_;
            if (released < 1.0e-6f)
                released = 0.0f;
            group.reduction = math::Max(neededReduction, released);
        } else {
            if (hold < 1.0f && neededReduction >= group.reduction) {
                group.reduction = neededReduction;
                group.holdRemaining = holdFrames_;
            } else if (hold < 1.0f && hold <= (1.0f - group.reduction) * 1.001f) {
                group.holdRemaining = holdFrames_;
            } else if (group.holdRemaining > 0) {
                --group.holdRemaining;
            } else {
                float released = group.reduction * decay_;
                if (released < 1.0e-6f)
                    released = 0.0f;
                group.reduction = math::Max(neededReduction, released);
            }
        }
        const float gain = 1.0f - group.reduction;

        // The window's mean, exactly 1 while every gain in it is.
        const float leaving = (group.validGains >= gainWindow_)
            ? group.gains[static_cast<std::size_t>(windowIndex_)] : 1.0f;
        group.gains[static_cast<std::size_t>(windowIndex_)] = gain;
        if (group.validGains < gainWindow_)
            ++group.validGains;
        group.reduced += (gain < 1.0f ? 1 : 0) - (leaving < 1.0f ? 1 : 0);
        group.sum += static_cast<double>(gain) - static_cast<double>(leaving);
        if (group.reduced == 0)
            group.sum = static_cast<double>(gainWindow_);
        return group.reduced == 0
            ? 1.0f : math::Min(1.0f, static_cast<float>(group.sum / static_cast<double>(gainWindow_)));
    }

    void Limit(std::array<float, Channels>& frame) noexcept {
        std::array<double, Channels> groupPeak {};
        if (!truePeak_) {
            for (std::size_t ch = 0; ch < Channels; ++ch) {
                const double absSample = math::IsFinite(frame[ch])
                    ? static_cast<double>(math::Abs(frame[ch])) : 0.0;
                const std::size_t g = channelGroup_[ch];
                // The new value first: Max(a, b) is a > b ? a : b, so a NaN here
                // is passed over. The other way round it replaced the peak, and
                // a NaN in a later channel hid a finite over in an earlier one.
                groupPeak[g] = math::Max(absSample, groupPeak[g]);
            }
        } else {
            const std::size_t write = static_cast<std::size_t>(firWrite_);
            for (std::size_t ch = 0; ch < Channels; ++ch) {
                const float sampleF = math::IsFinite(frame[ch]) ? frame[ch] : 0.0f;
                const double c = static_cast<double>(sampleF);
                const double absC = math::Abs(c);
                double chPeak = absC;
                const double a = previous2_[ch];
                const double b = previous1_[ch];
                const double absA = math::Abs(a);
                const double absB = math::Abs(b);
                if (absB > 1.0e-12 && absB >= absA && absB >= absC) {
                    const double cosw = (a + c) / (2.0 * b);
                    const double denom = 1.0 - cosw * cosw;
                    if (denom > 1.0e-12) {
                        const double diff = c - a;
                        const double ampSq = b * b + (diff * diff) / (4.0 * denom);
                        const double interpPeak = math::Sqrt(math::Min(2.0 * b * b, ampSq));
                        if (math::IsFinite(interpPeak))
                            chPeak = math::Max(interpPeak, chPeak);
                    }
                }
                previous2_[ch] = b;
                previous1_[ch] = c;

                const std::size_t g = channelGroup_[ch];
                auto& history = firHistory_[ch];
                history[write] = history[write + detail::kTruePeakTaps] = sampleF;
                if (channelFirValid_[ch] < detail::kTruePeakTaps)
                    ++channelFirValid_[ch];
                if (math::Abs(sampleF) > groups_[g].firSkipThreshold)
                    firHotFrames_[ch] = detail::kTruePeakTaps;
                if (firHotFrames_[ch] > 0) {
                    --firHotFrames_[ch];
                    const float* samples = history.data() + write + 1;
                    const int firstTap = detail::kTruePeakTaps - channelFirValid_[ch];
                    for (const auto& phase : detail::kTruePeakPhases) {
                        float sum = 0.0f;
                        for (int tap = firstTap; tap < detail::kTruePeakTaps; ++tap)
                            sum += phase[tap] * samples[tap];
                        if (math::IsFinite(sum))
                            chPeak = math::Max(math::Abs(static_cast<double>(sum)), chPeak);
                    }
                }
                groupPeak[g] = math::Max(chPeak, groupPeak[g]); // a NaN passed over, as above
            }
            firWrite_ = firWrite_ + 1 == detail::kTruePeakTaps ? 0 : firWrite_ + 1;
        }

        std::array<float, Channels> groupApplied {};
        for (std::size_t g = 0; g < groupCount_; ++g) {
            const float groupCeiling = groups_[g].ceiling;
            const double peak = groupPeak[g];
            float need = 1.0f;
            if (peak > static_cast<double>(groupCeiling)) {
                need = static_cast<float>(static_cast<double>(groupCeiling) / peak);
                // Round gain inward so post-limit samples never exceed groupCeiling by 1 ULP.
                if (need > 0.0f && static_cast<double>(need) * peak > static_cast<double>(groupCeiling))
                    need = math::NextAfter(need, 0.0f);
                if (!truePeak_ && need > 0.0f && need * static_cast<float>(peak) > groupCeiling)
                    need = math::NextAfter(need, 0.0f);
            }
            groupApplied[g] = AdvanceGroupGain(groups_[g], need);
        }

        windowIndex_ = windowIndex_ + 1 == gainWindow_ ? 0 : windowIndex_ + 1;

        for (std::size_t channel = 0; channel < Channels; ++channel) {
            const float out = (channelDelayValid_[channel] >= delay_)
                ? delayed_[channel][static_cast<std::size_t>(delayIndex_)] : 0.0f;
            delayed_[channel][static_cast<std::size_t>(delayIndex_)] =
                math::IsFinite(frame[channel]) ? frame[channel] : 0.0f;
            if (channelDelayValid_[channel] < delay_)
                ++channelDelayValid_[channel];
            const std::size_t g = channelGroup_[channel];
            const float applied = groupApplied[g];
            const float groupCeiling = groups_[g].ceiling;
            frame[channel] = applied == 1.0f ? out : math::Clamp(applied * out, -groupCeiling, groupCeiling);
        }
        delayIndex_ = delayIndex_ + 1 == delay_ ? 0 : delayIndex_ + 1;
        ++frame_;
    }

    // The compressor.
    bool compressing_ = false;
    double slope_ = 0.0, thresholdDb_ = 0.0, kneeDb_ = 0.0;
    float kneeStart_ = 1.0f, average_ = 1.0f, attack_ = 1.0f, release_ = 1.0f;
    float averaged_ = 0.0f, envelope_ = 0.0f, from_ = 1.0f, to_ = 1.0f;
    int phase_ = 0;

    // The limiter.
    std::array<std::array<float, kMaximumDelay>, Channels> delayed_ {};
    std::array<double, Channels> previous1_ {}, previous2_ {};
    std::array<std::array<float, detail::kTruePeakTaps * 2>, Channels> firHistory_ {};
    std::array<int, Channels> firHotFrames_ {};
    std::array<int, Channels> channelDelayValid_ {};
    std::array<int, Channels> channelFirValid_ {};
    std::array<LimiterGroup, Channels> groups_ {};
    std::array<std::size_t, Channels> channelGroup_ {};
    std::size_t groupCount_ = 1;
    float ceiling_ = kCeiling;
    float firSkipThreshold_ = 0.3555145f;
    std::uint64_t frame_ = 0;
    int delayIndex_ = 0, windowIndex_ = 0, firWrite_ = 0;
    int delay_ = 1, window_ = 2, gainWindow_ = 2;
    int holdFrames_ = 0;
    bool truePeak_ = false;
    float decay_ = 0.0f;
};

} // namespace protocodus::dsp::dynamics

namespace protocodus {
namespace detail {
using dsp::dynamics::detail::kTruePeakMaximumL1;
using dsp::dynamics::detail::kTruePeakPhases;
using dsp::dynamics::detail::kTruePeakTaps;
} // namespace detail
using dsp::dynamics::CompressorSettings;
using dsp::dynamics::kTruePeakLimiter;
using dsp::dynamics::kVuGuard;
using dsp::dynamics::LimiterSettings;
using dsp::dynamics::OutputStage;
} // namespace protocodus
