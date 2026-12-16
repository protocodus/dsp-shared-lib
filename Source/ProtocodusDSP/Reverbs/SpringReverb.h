#pragma once

// Physical model of a vintage 3-spring helical guitar combo reverb tank:
//   - Tube/transformer input conditioning: 2nd-order Butterworth HPF (140 Hz),
//     bright-cap coil emphasis (+3 dB @ 2.4 kHz), low-pass rolloff, and
//     asymmetric magnetic driver saturation
//   - Three unequal helical steel springs (~33.1 / 37.9 / 43.3 ms @ tankScale=1),
//     each loaded with:
//       * 12 cascaded 2nd-order dispersive allpass sections (`BiquadCascade2`)
//         staggered near the helical cutoff transition (~3.5-4.3 kHz), yielding
//         sample-rate-invariant downward laser/drip chirp across 8-192 kHz
//       * 4 cascaded 1st-order LF spring splash allpasses (~0.3 ms LF smear)
//       * Per-spring steel HF damping, DC blocker, and rate-normalized RT60 feedback
//   - Parallel fast longitudinal HF metallic shimmer wave (~11.7 ms, > 3.8 kHz)
//   - Passive 3x3 mechanical end-bar coupling (spectral norm = 1.0)
//   - Output recovery pickup coil shaping (+2 dB @ 2.2 kHz, 2nd-order LPF @ 4.6 kHz)
//   - Zero-input auto-sleep and strictly O(1) Reset() via horizon tracking
//   - Live SetConfig() semantics: updates coefficients in place without resetting
//     delay rings or DF-IIT dispersion states (`BiquadCascade2` z1/z2). Because
//     every 1st/2nd-order dispersion allpass has unit magnitude gain and pole
//     radius r < 1 (bwHz >= 200 Hz, |lfDispCoeff_| <= 0.55) and `tankScale`
//     clamps read offsets inside the preallocated rings, changing `drip` or
//     `tankScale` mid-tail stays strictly bounded and non-explosive (with at
//     most a brief step-proportional phase/delay jump, no runaway or heap ops).
//
// Large (~200 KB): heap-allocate via std::make_unique; alignof <= 8. Zero
// <cmath> or allocations after Prepare().

#include "ProtocodusDSP/Filters/Biquad.h"
#include "ProtocodusDSP/Filters/OnePole.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"

#include <array>
#include <cstddef>
#include <cstdint>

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
    static constexpr int kTotalDispSections = kLfDispSections + kDispSections;
    static constexpr int kDispStages = (kTotalDispSections + 1) / 2;
    static constexpr int kMaxDelay = 16384 * Capacity;
    static constexpr int kMaxLongDelay = 4096 * Capacity;
    static constexpr int kMaxChunk = 64;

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
        inBiquads_.Set(
            0, filters::Design(filters::Shape::HighPass, math::Min(140.0, maxCorner), 0.7071067811865475, 0.0, rate_));
        inBiquads_.Set(
            1, filters::Design(filters::Shape::Peak, math::Min(2400.0, maxCorner), 0.75, 3.0, rate_));
        inLpf_.Set(math::Min(5400.0, maxCorner), rate_);

        longHpf_.Set(math::Min(3800.0, maxCorner), rate_);

        outBiquads_.Set(
            0, filters::Design(filters::Shape::Peak, math::Min(2200.0, maxCorner), 1.0, 2.0, rate_));
        outBiquads_.Set(
            1, filters::Design(filters::Shape::LowPass, math::Min(4600.0, maxCorner), 0.7071067811865475, 0.0, rate_));

        ApplyConfigCoefficients();
        sleepLimitSamples_ = math::RoundToInt(0.35 * rate_);
        Reset();
    }

    // Live control-rate parameter update: preserves running delay tails and
    // DF-IIT dispersion allpass states cleanly (pole radii stay strictly < 1).
    void SetConfig(const SpringReverbConfig& config) noexcept
    {
        config_ = SanitizeConfig(config);
        ApplyConfigCoefficients();
    }

    const SpringReverbConfig& Config() const noexcept { return config_; }

    // Strictly O(1) audio-thread-safe reset via horizon tracking.
    void Reset() noexcept
    {
        inBiquads_.Clear();
        inLpf_.Reset();
        longHpf_.Reset();
        outBiquads_.Clear();
        longWrite_ = 0;
        longPrev_ = 0.0;
        for (auto& sp : springs_)
        {
            sp.write = 0;
            sp.feedbackVal = 0.0;
            for (auto& stage : sp.dispCascade)
                stage.Clear();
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
        const double bp = inLpf_.Low(inBiquads_.Process(x));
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

            // Sample-rate-invariant LF spring splash (4 1st-order allpasses) +
            // helical cutoff dispersion (12 2nd-order allpasses) as 8 BiquadCascade2 stages.
            for (int k = 0; k < kDispStages; ++k)
                sig = sp.dispCascade[static_cast<std::size_t>(k)].Process(sig);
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
        const double wet = kOutputTrim * outBiquads_.Process(tankMix);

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

        int minSpringDelay = springs_[0].delaySamples;
        for (int s = 1; s < kSprings; ++s)
            minSpringDelay = math::Min(minSpringDelay, springs_[static_cast<std::size_t>(s)].delaySamples);
        const int maxChunk = math::Clamp(minSpringDelay, 1, kMaxChunk);

        int pos = 0;
        while (pos < samples)
        {
            if (resting_)
            {
                int silentCount = 0;
                while (pos + silentCount < samples)
                {
                    const double raw = static_cast<double>(input[pos + silentCount]);
                    const double x = math::IsFinite(raw) ? math::Clamp(raw, -1.0e100, 1.0e100) : 0.0;
                    if (x != 0.0)
                        break;
                    output[pos + silentCount] = 0.0f;
                    ++silentCount;
                }
                pos += silentCount;
                if (pos >= samples)
                    break;
                resting_ = false;
                quietFor_ = 0;
            }

            const int n = math::Min(maxChunk, samples - pos);
            std::array<double, kMaxChunk> driveBuf;
            std::uint64_t zeroMask = 0;
            for (int i = 0; i < n; ++i)
            {
                const double raw = static_cast<double>(input[pos + i]);
                const double x = math::IsFinite(raw) ? math::Clamp(raw, -1.0e100, 1.0e100) : 0.0;
                driveBuf[static_cast<std::size_t>(i)] = x;
                if (x == 0.0)
                    zeroMask |= (std::uint64_t {1} << i);
            }

            inBiquads_.ProcessBlock(driveBuf.data(), driveBuf.data(), static_cast<std::size_t>(n));

            std::array<double, kMaxChunk> satBuf;
            std::array<double, kMaxChunk> longBuf;
            const double driveAmt = config_.drive;
            for (int i = 0; i < n; ++i)
            {
                const std::size_t ui = static_cast<std::size_t>(i);
                const double bp = inLpf_.Low(driveBuf[ui]);
                const double sat = BoundDelayWrite(bp / (1.0 + driveAmt * (0.95 * math::Abs(bp) + 0.24 * bp)));
                satBuf[ui] = sat;

                const int written = samplesWritten_ + i;
                const int longRead = (longWrite_ - longDelaySamples_) & (kMaxLongDelay - 1);
                const double longDelayed = (longDelaySamples_ <= written)
                    ? static_cast<double>(longBuffer_[static_cast<std::size_t>(longRead)])
                    : 0.0;
                const double longFiltered = longHpf_.High(longDelayed);
                longBuffer_[static_cast<std::size_t>(longWrite_)] =
                    static_cast<float>(BoundDelayWrite(sat + 0.38 * longFiltered));
                longWrite_ = (longWrite_ + 1) & (kMaxLongDelay - 1);
                longPrev_ = longFiltered;
                longBuf[ui] = longFiltered;
            }

            std::array<std::array<double, kMaxChunk>, kSprings> springOuts;
            for (int s = 0; s < kSprings; ++s)
            {
                auto& sp = springs_[static_cast<std::size_t>(s)];
                auto& outArr = springOuts[static_cast<std::size_t>(s)];
                for (int i = 0; i < n; ++i)
                {
                    const int written = samplesWritten_ + i;
                    const int readPos = (sp.write + i - sp.delaySamples) & (kMaxDelay - 1);
                    outArr[static_cast<std::size_t>(i)] = (sp.delaySamples <= written)
                        ? static_cast<double>(sp.delay[static_cast<std::size_t>(readPos)])
                        : 0.0;
                }

                filters::ProcessCascade(sp.dispCascade.data(), static_cast<std::size_t>(kTotalDispSections),
                                        outArr.data(), outArr.data(), static_cast<std::size_t>(n));

                for (int i = 0; i < n; ++i)
                {
                    const std::size_t ui = static_cast<std::size_t>(i);
                    const double sig = math::FlushTiny(outArr[ui], 1.0e-24);
                    outArr[ui] = sp.dcHpf.High(sp.dampLpf.Low(sig));
                }
            }

            std::array<double, kMaxChunk> wetBuf;
            const double shimmer = config_.shimmer;
            for (int i = 0; i < n; ++i)
            {
                const std::size_t ui = static_cast<std::size_t>(i);
                const double o0 = springOuts[0][ui];
                const double o1 = springOuts[1][ui];
                const double o2 = springOuts[2][ui];
                const double springSum = o0 + o1 + o2;
                const std::array<double, kSprings> outs {{ o0, o1, o2 }};
                for (int s = 0; s < kSprings; ++s)
                {
                    const std::size_t idx = static_cast<std::size_t>(s);
                    auto& sp = springs_[idx];
                    sp.delay[static_cast<std::size_t>(sp.write)] =
                        static_cast<float>(BoundDelayWrite(satBuf[ui] + sp.feedbackVal));
                    sp.write = (sp.write + 1) & (kMaxDelay - 1);
                    const double coupled = 0.86 * outs[idx] + 0.07 * (springSum - outs[idx]);
                    sp.feedbackVal = math::FlushTiny(sp.feedback * coupled, 1.0e-24);
                }
                wetBuf[ui] = (0.40 * o0 - 0.35 * o1 + 0.37 * o2) + shimmer * longBuf[ui];
            }

            samplesWritten_ = math::Min(kMaxDelay, samplesWritten_ + n);

            outBiquads_.ProcessBlock(wetBuf.data(), wetBuf.data(), static_cast<std::size_t>(n));

            bool sleptEarly = false;
            for (int i = 0; i < n; ++i)
            {
                const std::size_t ui = static_cast<std::size_t>(i);
                const double wet = kOutputTrim * wetBuf[ui];
                output[pos + i] = static_cast<float>(wet);

                const bool zeroIn = ((zeroMask >> i) & std::uint64_t {1}) != 0ULL;
                if (zeroIn && !(math::Abs(wet) >= 1.0e-8) && !(math::Abs(longBuf[ui]) >= 1.0e-8))
                {
                    if (++quietFor_ >= sleepLimitSamples_)
                    {
                        Reset();
                        pos += (i + 1);
                        sleptEarly = true;
                        break;
                    }
                }
                else
                {
                    quietFor_ = 0;
                }
            }
            if (!sleptEarly)
                pos += n;
        }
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

        // DF-II transposed equivalent of y = lfA*x + z, z = x - lfA*y:
        // b0 = lfA, b1 = 1, b2 = 0, a1 = lfA, a2 = 0.
        filters::Biquad lfBiquad {};
        lfBiquad.b0 = lfDispCoeff_;
        lfBiquad.b1 = 1.0;
        lfBiquad.b2 = 0.0;
        lfBiquad.a1 = lfDispCoeff_;
        lfBiquad.a2 = 0.0;

        for (int s = 0; s < kSprings; ++s)
        {
            const std::size_t idx = static_cast<std::size_t>(s);
            auto& sp = springs_[idx];

            sp.delaySamples = math::Clamp(
                math::RoundToInt(kBaseDelaySec[idx] * config_.tankScale * rate_), 4, kMaxDelay - 1);

            for (int k = 0; k < kLfDispSections; ++k)
                sp.dispCascade[static_cast<std::size_t>(k / 2)].Set(k & 1, lfBiquad);

            // Stagger the 12 sections smoothly across [0.92*fc, 1.06*fc] around the helical cutoff.
            // DF-II transposed equivalent of H(z) = (a2 + a1 z^-1 + z^-2) / (1 + a1 z^-1 + a2 z^-2).
            const double fc = kDispCutoffHz[idx];
            for (int k = 0; k < kDispSections; ++k)
            {
                const double t = static_cast<double>(k) / static_cast<double>(kDispSections - 1);
                const double fk = math::Clamp(fc * (0.92 + 0.14 * t), 300.0, maxCorner);
                const double omega = math::kTwoPi * fk / rate_;
                const double a1 = -2.0 * r * math::Cos(omega);
                const double a2 = r2;
                filters::Biquad dispBiquad {};
                dispBiquad.b0 = a2;
                dispBiquad.b1 = a1;
                dispBiquad.b2 = 1.0;
                dispBiquad.a1 = a1;
                dispBiquad.a2 = a2;
                const int sec = kLfDispSections + k;
                sp.dispCascade[static_cast<std::size_t>(sec / 2)].Set(sec & 1, dispBiquad);
            }

            const double roundTripSec = static_cast<double>(sp.delaySamples) / rate_;
            sp.feedback = math::Clamp(math::Pow(10.0, -3.0 * roundTripSec / config_.decaySeconds), 0.25, 0.955);

            sp.dampLpf.Set(math::Clamp(config_.toneHz * kToneRatio[idx], 400.0, maxCorner), rate_);
            sp.dcHpf.Set(math::Min(75.0, maxCorner), rate_);
        }
    }

    struct SpringLine
    {
        std::array<filters::BiquadCascade2, kDispStages> dispCascade {};
        filters::OnePole dampLpf {};
        filters::OnePole dcHpf {};
        double feedback = 0.85;
        double feedbackVal = 0.0;
        int delaySamples = 1600;
        int write = 0;
        std::array<float, kMaxDelay> delay {};
    };

    double rate_ = 48000.0;
    SpringReverbConfig config_ {};
    filters::BiquadCascade2 inBiquads_ {};
    filters::OnePole inLpf_ {};
    filters::OnePole longHpf_ {};
    filters::BiquadCascade2 outBiquads_ {};
    double lfDispCoeff_ = -0.35;
    double longPrev_ = 0.0;
    int longDelaySamples_ = 562;
    int longWrite_ = 0;
    int samplesWritten_ = 0;
    int sleepLimitSamples_ = 16800;
    bool resting_ = true;
    int quietFor_ = 0;
    std::array<SpringLine, kSprings> springs_ {};
    std::array<float, kMaxLongDelay> longBuffer_ {};
};

class SpringReverb : public SpringReverbSized<1> {};

} // namespace protocodus::dsp::reverbs
