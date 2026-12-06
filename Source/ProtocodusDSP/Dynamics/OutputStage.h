#pragma once

// The portfolio's output stage: an optional guard compressor, then a
// linked look-ahead peak limiter with a nominal ceiling of -1.5 dBFS.
// Float rounding can take a limited peak one ULP above kCeiling. While
// neither processor needs to act, the delayed input passes bit for bit.
//
// From reason-rack-extensions, Tools/portfolio/Source/DSP/OutputStage.h
// at 2f700bd06. The original public names keep their type identity for
// products that include this shared implementation.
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
// JUCE-free C++17 with no allocation. Process() calls the maths library only
// once every kControlPeriod frames, and only while the compressor is over its
// knee, so it suits the Rack toolchain's -fno-builtin; Prepare() calls it.

#include "ProtocodusDSP/Dynamics/SlidingMinimum.h"
#include "ProtocodusDSP/Math/Builtins.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace protocodus {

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
        return std::clamp(4 * static_cast<int>(sampleRate / 2000.0), 4, kMaximumDelay);
    }

    void Prepare(double sampleRate, const CompressorSettings& compressor = {}) noexcept {
        Prepare(sampleRate, compressor, {});
    }

    void Prepare(double sampleRate, const CompressorSettings& compressor,
                 const LimiterSettings& limiter) noexcept {
        delay_ = DelayFor(sampleRate);
        window_ = delay_ + 1;
        ceiling_ = std::max(limiter.ceiling, 1.0e-6f);
        const double releaseSeconds = std::max(limiter.releaseSeconds, 1.0e-6);
        decay_ = static_cast<float>(std::exp(-1.0 / (releaseSeconds * sampleRate)));
        holdFrames_ = limiter.holdSeconds > 0.0 ? static_cast<int>(std::ceil(limiter.holdSeconds * sampleRate)) : 0;
        truePeak_ = limiter.truePeak;
        gainWindow_ = truePeak_ ? std::max(1, window_ - (detail::kTruePeakTaps - 1)) : window_;
        firSkipThreshold_ = static_cast<float>(static_cast<double>(ceiling_) / detail::kTruePeakMaximumL1);
        compressing_ = compressor.ratio > 1.0;
        slope_ = 1.0 - 1.0 / std::max(compressor.ratio, 1.0);
        thresholdDb_ = compressor.thresholdDb;
        kneeDb_ = std::max(compressor.kneeDb, 0.0);
        kneeStart_ = static_cast<float>(std::pow(10.0, (thresholdDb_ - 0.5 * kneeDb_) / 10.0));
        const auto follow = [sampleRate](double seconds) {
            return seconds > 0.0 ? static_cast<float>(1.0 - std::exp(-1.0 / (seconds * sampleRate))) : 1.0f;
        };
        average_ = follow(compressor.averageSeconds);
        attack_ = follow(compressor.attackSeconds);
        release_ = follow(compressor.releaseSeconds);
        Reset();
    }

    void Reset() noexcept {
        averaged_ = envelope_ = 0.0f;
        from_ = to_ = 1.0f;
        phase_ = 0;
        for (auto& channel : delayed_)
            channel.fill(0.0f);
        gains_.fill(1.0f);
        held_.Reset();
        reduction_ = 0.0f;
        sum_ = static_cast<double>(gainWindow_);
        reduced_ = 0;
        frame_ = 0;
        delayIndex_ = windowIndex_ = firWrite_ = 0;
        holdRemaining_ = 0;
        previous1_.fill(0.0);
        previous2_.fill(0.0);
        for (auto& channel : firHistory_)
            channel.fill(0.0f);
        firHotFrames_.fill(0);
    }

    [[nodiscard]] int DelaySamples() const noexcept { return delay_; }

    // Processes one frame in place, returning it DelaySamples() late.
    void Process(std::array<float, Channels>& frame) noexcept {
        if (compressing_)
            Compress(frame);
        Limit(frame);
    }

private:
    void Compress(std::array<float, Channels>& frame) noexcept {
        float power = 0.0f;
        for (const float sample : frame)
            power = std::max(power, sample * sample);
        averaged_ += (power - averaged_) * average_;
        envelope_ += (averaged_ - envelope_) * (averaged_ > envelope_ ? attack_ : release_);
        // After the input stops both decay toward 0 through subnormals,
        // which are slow without flush-to-zero; 1e-30 is 300 dB down.
        if (averaged_ < 1.0e-30f)
            averaged_ = 0.0f;
        if (envelope_ < 1.0e-30f)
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
        const double over = 10.0 * std::log10(static_cast<double>(power)) - thresholdDb_;
        const double reduction = kneeDb_ > 0.0 && over < 0.5 * kneeDb_
            ? slope_ * (over + 0.5 * kneeDb_) * (over + 0.5 * kneeDb_) / (2.0 * kneeDb_)
            : slope_ * over;
        return static_cast<float>(std::pow(10.0, -0.05 * std::max(reduction, 0.0)));
    }

    void Limit(std::array<float, Channels>& frame) noexcept {
        float need = 1.0f;
        if (!truePeak_) {
            float peak = 0.0f;
            for (const float sample : frame)
                peak = std::max(peak, sample < 0.0f ? -sample : sample);
            need = peak > ceiling_ ? ceiling_ / peak : 1.0f;
        } else {
            double peak = 0.0;
            const std::size_t write = static_cast<std::size_t>(firWrite_);
            for (std::size_t ch = 0; ch < Channels; ++ch) {
                const float sampleF = frame[ch];
                const double c = static_cast<double>(sampleF);
                const double absC = dsp::math::Abs(c);
                double chPeak = absC;
                const double a = previous2_[ch];
                const double b = previous1_[ch];
                const double absA = dsp::math::Abs(a);
                const double absB = dsp::math::Abs(b);
                if (absB > 1.0e-12 && absB >= absA && absB >= absC) {
                    const double cosw = (a + c) / (2.0 * b);
                    const double denom = 1.0 - cosw * cosw;
                    if (denom > 1.0e-12) {
                        const double diff = c - a;
                        const double ampSq = b * b + (diff * diff) / (4.0 * denom);
                        chPeak = dsp::math::Max(chPeak, dsp::math::Sqrt(dsp::math::Min(2.0 * b * b, ampSq)));
                    }
                }
                previous2_[ch] = b;
                previous1_[ch] = c;

                auto& history = firHistory_[ch];
                history[write] = history[write + detail::kTruePeakTaps] = sampleF;
                if (dsp::math::Abs(sampleF) > firSkipThreshold_)
                    firHotFrames_[ch] = detail::kTruePeakTaps;
                if (firHotFrames_[ch] > 0) {
                    --firHotFrames_[ch];
                    const float* samples = history.data() + write + 1;
                    for (const auto& phase : detail::kTruePeakPhases) {
                        float sum = 0.0f;
                        for (int tap = 0; tap < detail::kTruePeakTaps; ++tap)
                            sum += phase[tap] * samples[tap];
                        chPeak = dsp::math::Max(chPeak, dsp::math::Abs(static_cast<double>(sum)));
                    }
                }
                peak = dsp::math::Max(peak, chPeak);
            }
            firWrite_ = firWrite_ + 1 == detail::kTruePeakTaps ? 0 : firWrite_ + 1;
            need = peak > static_cast<double>(ceiling_)
                ? static_cast<float>(static_cast<double>(ceiling_) / peak)
                : 1.0f;
        }

        const float hold = held_.Push(need, frame_, static_cast<std::size_t>(window_));

        // Immediate attack, optional LF hold, exponential release on reduction (1 - gain).
        const float neededReduction = 1.0f - hold;
        if (holdFrames_ == 0) {
            float released = reduction_ * decay_;
            if (released < 1.0e-6f)
                released = 0.0f;
            reduction_ = std::max(neededReduction, released);
        } else {
            if (hold < 1.0f && neededReduction >= reduction_) {
                reduction_ = neededReduction;
                holdRemaining_ = holdFrames_;
            } else if (hold < 1.0f && hold <= (1.0f - reduction_) * 1.001f) {
                holdRemaining_ = holdFrames_;
            } else if (holdRemaining_ > 0) {
                --holdRemaining_;
            } else {
                float released = reduction_ * decay_;
                if (released < 1.0e-6f)
                    released = 0.0f;
                reduction_ = std::max(neededReduction, released);
            }
        }
        const float gain = 1.0f - reduction_;

        // The window's mean, exactly 1 while every gain in it is.
        const float leaving = gains_[static_cast<std::size_t>(windowIndex_)];
        gains_[static_cast<std::size_t>(windowIndex_)] = gain;
        windowIndex_ = windowIndex_ + 1 == gainWindow_ ? 0 : windowIndex_ + 1;
        reduced_ += (gain < 1.0f ? 1 : 0) - (leaving < 1.0f ? 1 : 0);
        sum_ += static_cast<double>(gain) - static_cast<double>(leaving);
        if (reduced_ == 0)
            sum_ = static_cast<double>(gainWindow_);
        const float applied = reduced_ == 0
            ? 1.0f : std::min(1.0f, static_cast<float>(sum_ / static_cast<double>(gainWindow_)));

        for (std::size_t channel = 0; channel < Channels; ++channel) {
            const float out = delayed_[channel][static_cast<std::size_t>(delayIndex_)];
            delayed_[channel][static_cast<std::size_t>(delayIndex_)] = frame[channel];
            frame[channel] = applied == 1.0f ? out : applied * out;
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
    dsp::dynamics::SlidingMinimum<float, 2048> held_; // power of two above kMaximumDelay
    std::array<float, kMaximumDelay + 1> gains_ {};
    std::array<double, Channels> previous1_ {}, previous2_ {};
    std::array<std::array<float, detail::kTruePeakTaps * 2>, Channels> firHistory_ {};
    std::array<int, Channels> firHotFrames_ {};
    float ceiling_ = kCeiling;
    float firSkipThreshold_ = 0.3555145f;
    float reduction_ = 0.0f;
    double sum_ = 2.0;
    int reduced_ = 0;
    std::uint64_t frame_ = 0;
    int delayIndex_ = 0, windowIndex_ = 0, firWrite_ = 0;
    int delay_ = 1, window_ = 2, gainWindow_ = 2;
    int holdFrames_ = 0, holdRemaining_ = 0;
    bool truePeak_ = false;
    float decay_ = 0.0f;
};
} // namespace protocodus

namespace protocodus::dsp::dynamics {
using ::protocodus::CompressorSettings;
using ::protocodus::kTruePeakLimiter;
using ::protocodus::kVuGuard;
using ::protocodus::LimiterSettings;
using ::protocodus::OutputStage;
} // namespace protocodus::dsp::dynamics
