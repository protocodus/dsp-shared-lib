#pragma once

// Dual-capacitor stereo-linked musical rectifier limiter with C^1 quadratic
// knee, automatic threshold makeup gain, 2 ms smoothstep engagement crossfade,
// and exact unity bypass.
//
// Circuit-inspired behaviour:
//   - A common peak rectifier charges a fast control capacitor (`control_`)
//     while a slower secondary reservoir (`reservoir_`, 80 ms charge / 4x
//     release) prolongs recovery after sustained overload without slowing
//     down recovery after isolated transients.
//   - A narrow C^1 quadratic knee (`halfKnee = 0.10`) eliminates slope
//     discontinuities at threshold onset.
//   - Conductance-style shunt attenuation `wetGain = (kMakeupRef / threshold)
//     / (1 + control)` tends asymptotically to `kMakeupRef / peak` under
//     constant overload, holding sustained output near -3 dBFS while lifting
//     quieter material proportionally.
//   - Normalized `amount` in [0, 0.30] selects exact unity bypass with zero
//     capacitor charge; [0.30, 1.0] maps threshold from -3 to -18 dBFS and
//     smoothly crossfades engagement over 2 ms on live changes.
//
// Zero heap allocations, zero banned headers, `alignof <= 8`, O(1) `Reset()`.
// Extracted from Maremba's AnalogLimiter.h.

#include "ProtocodusDSP/Control/Smoother.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"

namespace protocodus::dsp::dynamics {

class AnalogLimiter
{
public:
    static constexpr double kDefaultSampleRate = 48000.0;
    static constexpr float kBypassCeilingAmount = 0.30f;  // [estimate] Maremba clean travel region
    static constexpr float kMakeupReference = 0.70794578f; // [spec] -3.0 dBFS reference level (10^(-3/20))

    AnalogLimiter() noexcept
    {
        Prepare(kDefaultSampleRate);
        SetAmount(0.25f);
        Reset();
    }

    explicit AnalogLimiter(double sampleRate) noexcept
    {
        Prepare(sampleRate);
        SetAmount(0.25f);
        Reset();
    }

    void Prepare(double sampleRate) noexcept
    {
        sampleRate_ = (math::IsFinite(sampleRate) && sampleRate >= 8000.0)
                          ? sampleRate
                          : kDefaultSampleRate;
        // [estimate] 2 ms linear engagement ramp for click-free bypass transitions.
        engagementStep_ = static_cast<float>(1.0 / (0.002 * sampleRate_));
        // [estimate] 5 ms threshold glide and 80 ms secondary reservoir charge time.
        parameterAlpha_ = Alpha(5.0);
        reservoirChargeAlpha_ = Alpha(80.0);
        UpdateBallistics();
    }

    // Alias preserving Maremba's naming for drop-in migration.
    void SetSampleRate(double sampleRate) noexcept { Prepare(sampleRate); }

    // O(1) audio-thread-safe reset: clears capacitors and snaps smoothed targets.
    void Reset() noexcept
    {
        control_ = 0.0f;
        reservoir_ = 0.0f;
        threshold_ = thresholdTarget_;
        engagement_ = engagementTarget_;
        hasProcessed_ = false;
    }

    // Main control capacitor attack [1, 50] ms and release [20, 500] ms.
    // Reservoir release tracks 4x the main release time.
    void SetTimes(float attackMs, float releaseMs) noexcept
    {
        attackMs = FiniteRange(attackMs, 1.0f, 50.0f, 10.0f);
        releaseMs = FiniteRange(releaseMs, 20.0f, 500.0f, 120.0f);
        if (attackMs == attackMs_ && releaseMs == releaseMs_)
            return;
        attackMs_ = attackMs;
        releaseMs_ = releaseMs;
        UpdateBallistics();
    }

    // Normalized limiter amount in [0, 1]:
    //   - [0.00, 0.30]: exact unity bypass (no makeup, no reduction).
    //   - [0.30, 1.00]: threshold sweeps -3 to -18 dBFS (power 1.4 curve) with
    //     automatic makeup gain and smoothstep engagement over [0.30, 0.37].
    void SetAmount(float amount) noexcept
    {
        amount = FiniteRange(amount, 0.0f, 1.0f, 0.25f);
        if (amount == amount_)
            return;
        amount_ = amount;
        const double activeAmount = math::Max(
            0.0, (static_cast<double>(amount) - static_cast<double>(kBypassCeilingAmount)) /
                     (1.0 - static_cast<double>(kBypassCeilingAmount)));
        const double thresholdDb = -3.0 - 15.0 * math::Pow(activeAmount, 1.4);
        thresholdTarget_ = static_cast<float>(math::Exp10(thresholdDb / 20.0));

        const double engagement = math::Min(1.0, activeAmount * 10.0);
        engagementTarget_ =
            static_cast<float>(engagement * engagement * (3.0 - 2.0 * engagement));

        if (!hasProcessed_)
        {
            threshold_ = thresholdTarget_;
            engagement_ = engagementTarget_;
        }
    }

    // Process one stereo pair with common linked gain (preserves stereo balance,
    // polarity, and antiphase). Non-finite inputs are sanitized to 0.0f.
    void Process(float inL, float inR, float& outL, float& outR) noexcept
    {
        hasProcessed_ = true;
        const float xL = math::IsFinite(inL) ? inL : 0.0f;
        const float xR = math::IsFinite(inR) ? inR : 0.0f;

        if (engagement_ < engagementTarget_)
            engagement_ = math::Min(engagementTarget_, engagement_ + engagementStep_);
        else if (engagement_ > engagementTarget_)
            engagement_ = math::Max(engagementTarget_, engagement_ - engagementStep_);

        if (engagement_ == 0.0f)
        {
            control_ = 0.0f;
            reservoir_ = 0.0f;
            threshold_ = thresholdTarget_;
            outL = xL;
            outR = xR;
            return;
        }

        threshold_ = control::SettlingGlide(
            threshold_, thresholdTarget_, parameterAlpha_, 1.0e-3f * thresholdTarget_);
        const float peak = math::Max(math::Abs(xL), math::Abs(xR));
        const float normalizedPeak = math::Min(peak / threshold_, 1.0e6f);
        const float demand = RectifiedOverdrive(normalizedPeak - 1.0f);

        const float reservoirAlpha =
            demand > reservoir_ ? reservoirChargeAlpha_ : reservoirReleaseAlpha_;
        reservoir_ = math::FlushDenormal(reservoir_ + reservoirAlpha * (demand - reservoir_));

        // [estimate] 0.30 secondary reservoir floor weight for dual-stage release.
        const float target = math::Max(demand, 0.30f * reservoir_);
        const float controlAlpha = target > control_ ? attackAlpha_ : releaseAlpha_;
        control_ = math::FlushDenormal(control_ + controlAlpha * (target - control_));

        const float wetGain = (kMakeupReference / threshold_) / (1.0f + control_);
        const float gain = (1.0f - engagement_) + engagement_ * wetGain;
        outL = xL * gain;
        outR = xR * gain;
    }

    // Convenience Double2 stereo overload.
    math::Double2 Process(math::Double2 input) noexcept
    {
        float oL = 0.0f;
        float oR = 0.0f;
        Process(static_cast<float>(input[0]), static_cast<float>(input[1]), oL, oR);
        return math::Double2::Of(static_cast<double>(oL), static_cast<double>(oR));
    }

    void FlushTiny() noexcept
    {
        if (control_ < 1.0e-20f)
            control_ = 0.0f;
        if (reservoir_ < 1.0e-20f)
            reservoir_ = 0.0f;
    }

    bool HasNoSubnormalState() const noexcept
    {
        for (float x : {control_, reservoir_, threshold_, engagement_})
            if (!math::IsFinite(x) || math::IsSubnormal(x))
                return false;
        return true;
    }

    float Amount() const noexcept { return amount_; }
    float Threshold() const noexcept { return threshold_; }
    float Engagement() const noexcept { return engagement_; }
    float ControlVoltage() const noexcept { return control_; }
    float ReservoirVoltage() const noexcept { return reservoir_; }

    // C^1 quadratic soft knee over [-halfKnee, +halfKnee] around overdrive = 0.
    static float RectifiedOverdrive(float x) noexcept
    {
        constexpr float kHalfKnee = 0.10f; // [estimate] Maremba C^1 knee half-width
        if (!math::IsFinite(x) || x <= -kHalfKnee)
            return 0.0f;
        if (x >= kHalfKnee)
            return x;
        const float knee = x + kHalfKnee;
        return knee * knee / (4.0f * kHalfKnee);
    }

private:
    static float FiniteRange(float x, float low, float high, float fallback) noexcept
    {
        return math::IsFinite(x) ? math::Clamp(x, low, high) : fallback;
    }

    float Alpha(double milliseconds) const noexcept
    {
        return static_cast<float>(1.0 - math::Exp(-1000.0 / (milliseconds * sampleRate_)));
    }

    void UpdateBallistics() noexcept
    {
        attackAlpha_ = Alpha(attackMs_);
        releaseAlpha_ = Alpha(releaseMs_);
        reservoirReleaseAlpha_ = Alpha(4.0 * releaseMs_);
    }

    double sampleRate_ = kDefaultSampleRate;
    float amount_ = -1.0f;
    float attackMs_ = 10.0f;
    float releaseMs_ = 120.0f;
    float attackAlpha_ = 0.0f;
    float releaseAlpha_ = 0.0f;
    float reservoirChargeAlpha_ = 0.0f;
    float reservoirReleaseAlpha_ = 0.0f;
    float parameterAlpha_ = 0.0f;
    float engagementStep_ = 0.0f;
    float thresholdTarget_ = 1.0f;
    float threshold_ = 1.0f;
    float engagementTarget_ = 0.0f;
    float engagement_ = 0.0f;
    float control_ = 0.0f;
    float reservoir_ = 0.0f;
    bool hasProcessed_ = false;
};

static_assert(alignof(AnalogLimiter) <= 8, "AnalogLimiter alignment must stay <= 8 bytes");

} // namespace protocodus::dsp::dynamics
