#pragma once

// Physical model of a vintage 3-spring helical guitar combo reverb tank:
//   - Tube/transformer input conditioning: 2nd-order Butterworth HPF (140 Hz),
//     bright-cap coil emphasis (+3 dB @ 2.4 kHz), low-pass rolloff, and
//     asymmetric magnetic driver saturation
//   - Three unequal helical steel springs (~33.1 / 37.9 / 43.3 ms @ tankScale=1),
//     each loaded with:
//       * 12 cascaded 2nd-order dispersive allpass sections (`SecondOrderAllpass`)
//         staggered near the helical cutoff transition (~3.5-4.3 kHz), yielding
//         sample-rate-invariant downward laser/drip chirp across 8-192 kHz
//       * 4 cascaded 1st-order LF spring splash allpasses (~0.3 ms LF smear)
//       * Per-spring steel HF damping, DC blocker, and rate-normalized RT60 feedback
//   - Parallel fast longitudinal HF metallic shimmer wave (~11.7 ms, > 3.8 kHz)
//   - Passive 3x3 mechanical end-bar coupling (spectral norm = 1.0)
//   - Output recovery pickup coil shaping (+2 dB @ 2.2 kHz, 2nd-order LPF @ 4.6 kHz)
//   - Zero-input auto-sleep and strictly O(1) Reset() via horizon tracking
//
// Large (~200 KB): heap-allocate via std::make_unique; alignof <= 8. Zero
// <cmath> or allocations after Prepare().

#include "ProtocodusDSP/Filters/Biquad.h"
#include "ProtocodusDSP/Filters/OnePole.h"
#include "ProtocodusDSP/Filters/SecondOrderAllpass.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"

#include <array>
#include <cstddef>

namespace protocodus::dsp::reverbs {

struct SpringReverbConfig
{
    double decaySeconds = 2.0; // Classic 17" vintage combo long-tank RT60 [0.4, 6.0] s
    double drip = 0.78;        // Helical dispersion / chirp intensity [0.0, 1.0]
    double toneHz = 3600.0;    // Per-spring steel HF damping corner [1200.0, 6500.0] Hz
    double drive = 0.35;       // Driver tube / input coil saturation [0.0, 1.0]
    double tankScale = 1.0;    // Tank length scaling [0.65, 1.35] (0.75 short .. 1.0 classic 17")
    double shimmer = 0.055;    // Fast longitudinal HF metallic splash share [0.0, 0.25]
};

// The storage multiplier preserves the physical tank length at host rates
// through 384 kHz without growing ordinary 192 kHz tanks.
template <int Capacity>
class SpringReverbSized
{
public:
    static_assert(Capacity == 1 || Capacity == 2, "192 or 384 kHz delay storage");
    static constexpr int kSprings = 3;
    static constexpr int kDispSections = 12;
    static constexpr int kLfDispSections = 4;
    static constexpr int kMaxDelay = 16384 * Capacity;
    static constexpr int kMaxLongDelay = 4096 * Capacity;

    void Prepare(double sampleRate) noexcept
    {
        Prepare(SpringReverbConfig {}, sampleRate);
    }

    void Prepare(const SpringReverbConfig& config, double sampleRate) noexcept
    {
        rate_ = (math::IsFinite(sampleRate) && sampleRate > 0.0)
            ? math::Clamp(sampleRate, 8000.0, 192000.0 * Capacity)
            : 48000.0;
        config_ = SanitizeConfig(config);

        const double maxCorner = 0.42 * rate_;
        inHpf_.SetCoefficients(
            filters::Design(filters::Shape::HighPass, math::Min(140.0, maxCorner), 0.7071067811865475, 0.0, rate_));
        inPeak_.SetCoefficients(
            filters::Design(filters::Shape::Peak, math::Min(2400.0, maxCorner), 0.75, 3.0, rate_));
        inLpf_.Set(math::Min(5400.0, maxCorner), rate_);

        longHpf_.Set(math::Min(3800.0, maxCorner), rate_);

        outPeak_.SetCoefficients(
            filters::Design(filters::Shape::Peak, math::Min(2200.0, maxCorner), 1.0, 2.0, rate_));
        outLpf_.SetCoefficients(
            filters::Design(filters::Shape::LowPass, math::Min(4600.0, maxCorner), 0.7071067811865475, 0.0, rate_));

        ApplyConfigCoefficients();
        sleepLimitSamples_ = math::RoundToInt(0.35 * rate_);
        Reset();
    }

    // Live control-rate parameter update: preserves running delay tails cleanly.
    void SetConfig(const SpringReverbConfig& config) noexcept
    {
        config_ = SanitizeConfig(config);
        ApplyConfigCoefficients();
    }

    const SpringReverbConfig& Config() const noexcept { return config_; }

    // Strictly O(1) audio-thread-safe reset via horizon tracking.
    void Reset() noexcept
    {
        inHpf_.Clear();
        inPeak_.Clear();
        inLpf_.Reset();
        longHpf_.Reset();
        outPeak_.Clear();
        outLpf_.Clear();
        longWrite_ = 0;
        longPrev_ = 0.0;
        for (auto& sp : springs_)
        {
            sp.write = 0;
            sp.feedbackVal = 0.0;
            for (auto& sec : sp.disp)
                sec.Reset();
            sp.lfState.fill(0.0);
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
        const double x = math::IsFinite(input) ? math::Clamp(input, -1.0e100, 1.0e100) : 0.0;
        if (resting_)
        {
            if (x == 0.0)
                return 0.0;
            resting_ = false;
            quietFor_ = 0;
        }

        // Input driver: 140 Hz transformer HPF + 2.4 kHz bright-cap peak + coil saturation.
        const double bp = inLpf_.Low(inPeak_.Process(inHpf_.Process(x)));
        const double driveAmt = config_.drive;
        const double sat = BoundDelayWrite(bp / (1.0 + driveAmt * (0.95 * math::Abs(bp) + 0.24 * bp)));

        // Parallel fast longitudinal HF metallic shimmer path (~11.7 ms * tankScale).
        const int longRead = (longWrite_ - longDelaySamples_) & (kMaxLongDelay - 1);
        const double longDelayed = (longDelaySamples_ <= samplesWritten_)
            ? static_cast<double>(longBuffer_[static_cast<std::size_t>(longRead)])
            : 0.0;
        const double longFiltered = longHpf_.High(longDelayed);
        longBuffer_[static_cast<std::size_t>(longWrite_)] = static_cast<float>(BoundDelayWrite(sat + 0.38 * longFiltered));
        longWrite_ = (longWrite_ + 1) & (kMaxLongDelay - 1);
        longPrev_ = longFiltered;

        std::array<double, kSprings> outs {};
        double springSum = 0.0;
        const double lfA = lfDispCoeff_;
        for (int s = 0; s < kSprings; ++s)
        {
            auto& sp = springs_[static_cast<std::size_t>(s)];
            const int readPos = (sp.write - sp.delaySamples) & (kMaxDelay - 1);
            double sig = (sp.delaySamples <= samplesWritten_)
                ? static_cast<double>(sp.delay[static_cast<std::size_t>(readPos)])
                : 0.0;

            // Write new coil drive + end-bar coupled feedback into the spring loop.
            sp.delay[static_cast<std::size_t>(sp.write)] = static_cast<float>(BoundDelayWrite(sat + sp.feedbackVal));
            sp.write = (sp.write + 1) & (kMaxDelay - 1);

            // Sample-rate-invariant LF spring splash dispersion (4 1st-order allpasses).
            for (int k = 0; k < kLfDispSections; ++k)
            {
                const std::size_t ki = static_cast<std::size_t>(k);
                const double z = sp.lfState[ki];
                const double y = lfA * sig + z;
                sp.lfState[ki] = math::FlushTiny(sig - lfA * y, 1.0e-24);
                sig = y;
            }

            // Sample-rate-invariant helical cutoff dispersion (12 2nd-order allpasses).
            for (int k = 0; k < kDispSections; ++k)
            {
                const std::size_t ki = static_cast<std::size_t>(k);
                sig = sp.disp[ki].Process(sig, sp.dispA1[ki], sp.dispA2[ki]);
            }
            sig = math::FlushTiny(sig, 1.0e-24);

            // Per-spring steel HF damping + DC blocker.
            sig = sp.dcHpf.High(sp.dampLpf.Low(sig));
            outs[static_cast<std::size_t>(s)] = sig;
            springSum += sig;
        }

        // Passive mechanical end-bar coupling (row sum = 1.0, strictly non-expansive).
        for (int s = 0; s < kSprings; ++s)
        {
            const std::size_t idx = static_cast<std::size_t>(s);
            const double coupled = 0.86 * outs[idx] + 0.07 * (springSum - outs[idx]);
            springs_[idx].feedbackVal = math::FlushTiny(springs_[idx].feedback * coupled, 1.0e-24);
        }

        if (samplesWritten_ < kMaxDelay)
            ++samplesWritten_;

        const double tankMix = (0.40 * outs[0] - 0.35 * outs[1] + 0.37 * outs[2]) + config_.shimmer * longPrev_;
        const double wet = kOutputTrim * outLpf_.Process(outPeak_.Process(tankMix));

        if (x == 0.0 && !(math::Abs(wet) >= 1.0e-8) && !(math::Abs(longPrev_) >= 1.0e-8))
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

    void ProcessBlock(const float* input, float* output, int samples) noexcept
    {
        if (!input || !output || samples <= 0)
            return;
        for (int i = 0; i < samples; ++i)
            output[i] = static_cast<float>(Process(static_cast<double>(input[i])));
    }

private:
    static constexpr double kOutputTrim = 1.65;
    static constexpr double kMaxDelayWrite = 1.0e18;

    static double BoundDelayWrite(double v) noexcept
    {
        return math::IsFinite(v) ? math::Clamp(v, -kMaxDelayWrite, kMaxDelayWrite) : 0.0;
    }

    static SpringReverbConfig SanitizeConfig(const SpringReverbConfig& raw) noexcept
    {
        SpringReverbConfig c = raw;
        c.decaySeconds = math::IsFinite(c.decaySeconds) ? math::Clamp(c.decaySeconds, 0.4, 6.0) : 2.0;
        c.drip = math::IsFinite(c.drip) ? math::Clamp(c.drip, 0.0, 1.0) : 0.78;
        c.toneHz = math::IsFinite(c.toneHz) ? math::Clamp(c.toneHz, 1200.0, 6500.0) : 3600.0;
        c.drive = math::IsFinite(c.drive) ? math::Clamp(c.drive, 0.0, 1.0) : 0.35;
        c.tankScale = math::IsFinite(c.tankScale) ? math::Clamp(c.tankScale, 0.65, 1.35) : 1.0;
        c.shimmer = math::IsFinite(c.shimmer) ? math::Clamp(c.shimmer, 0.0, 0.25) : 0.055;
        return c;
    }

    void ApplyConfigCoefficients() noexcept
    {
        static constexpr std::array<double, kSprings> kBaseDelaySec {{0.0331, 0.0379, 0.0433}};
        static constexpr std::array<double, kSprings> kDispCutoffHz {{4020.0, 3820.0, 3620.0}};
        static constexpr std::array<double, kSprings> kToneRatio {{1.06, 0.98, 0.90}};

        const double maxCorner = 0.43 * rate_;
        longDelaySamples_ = math::Clamp(
            math::RoundToInt(0.0117 * config_.tankScale * rate_), 2, kMaxLongDelay - 1);

        // Helical dispersion transition bandwidth narrows as `drip` rises (~1.15 kHz down to ~200 Hz),
        // producing ~3.4-4.0 ms group-delay chirp across the 3.4-4.2 kHz band at default `drip = 0.78`.
        const double bwHz = 1150.0 - 950.0 * config_.drip;
        const double r = math::Exp(-math::kPi * bwHz / rate_);
        const double r2 = r * r;

        // Subtle negative allpass coefficient adds warm LF splash lag (~0.2 ms total) without blurring 3.8 kHz chirp.
        const double lfBase = math::Exp(-math::kTwoPi * 480.0 / rate_);
        lfDispCoeff_ = -lfBase * (0.20 + 0.35 * config_.drip);

        for (int s = 0; s < kSprings; ++s)
        {
            const std::size_t idx = static_cast<std::size_t>(s);
            auto& sp = springs_[idx];

            sp.delaySamples = math::Clamp(
                math::RoundToInt(kBaseDelaySec[idx] * config_.tankScale * rate_), 4, kMaxDelay - 1);

            // Stagger the 12 sections smoothly across [0.92*fc, 1.06*fc] around the helical cutoff.
            const double fc = kDispCutoffHz[idx];
            for (int k = 0; k < kDispSections; ++k)
            {
                const std::size_t ki = static_cast<std::size_t>(k);
                const double t = static_cast<double>(k) / static_cast<double>(kDispSections - 1);
                const double fk = math::Clamp(fc * (0.92 + 0.14 * t), 300.0, maxCorner);
                const double omega = math::kTwoPi * fk / rate_;
                sp.dispA1[ki] = -2.0 * r * math::Cos(omega);
                sp.dispA2[ki] = r2;
            }

            const double roundTripSec = static_cast<double>(sp.delaySamples) / rate_;
            sp.feedback = math::Clamp(math::Pow(10.0, -3.0 * roundTripSec / config_.decaySeconds), 0.25, 0.955);

            sp.dampLpf.Set(math::Clamp(config_.toneHz * kToneRatio[idx], 400.0, maxCorner), rate_);
            sp.dcHpf.Set(math::Min(75.0, maxCorner), rate_);
        }
    }

    struct SpringLine
    {
        std::array<float, kMaxDelay> delay {};
        std::array<filters::SecondOrderAllpass<double>, kDispSections> disp {};
        std::array<double, kDispSections> dispA1 {};
        std::array<double, kDispSections> dispA2 {};
        std::array<double, kLfDispSections> lfState {};
        filters::OnePole dampLpf {};
        filters::OnePole dcHpf {};
        double feedback = 0.85;
        double feedbackVal = 0.0;
        int delaySamples = 1600;
        int write = 0;
    };

    double rate_ = 48000.0;
    SpringReverbConfig config_ {};
    std::array<SpringLine, kSprings> springs_ {};
    std::array<float, kMaxLongDelay> longBuffer_ {};
    filters::Biquad inHpf_ {};
    filters::Biquad inPeak_ {};
    filters::OnePole inLpf_ {};
    filters::OnePole longHpf_ {};
    filters::Biquad outPeak_ {};
    filters::Biquad outLpf_ {};
    double lfDispCoeff_ = -0.35;
    double longPrev_ = 0.0;
    int longDelaySamples_ = 562;
    int longWrite_ = 0;
    int samplesWritten_ = 0;
    int sleepLimitSamples_ = 16800;
    bool resting_ = true;
    int quietFor_ = 0;
};

class SpringReverb : public SpringReverbSized<1> {};

} // namespace protocodus::dsp::reverbs
