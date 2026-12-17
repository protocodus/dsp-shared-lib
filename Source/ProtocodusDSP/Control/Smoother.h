#pragma once

// Control-rate and per-sample parameter smoothers, glides, and crossfaders.
// Header-only, libm/vector/cstring-free, no load-time globals, alignof <= 8.
//
// - LinearRamp: fixed-duration sample ramp with exact endpoint snapping.
// - Slew and ApplySlewedGain: fixed step per sample, including mid-fade reversals.
// - OnePoleSmoother: exponential 1-pole parameter smoother (Prepare/SetTarget/
//   Snap/Next) with denormal flush.
// - SettlingGlide: float/double 1-pole step that snaps at 1 ULP or tolerance
//   so float controls never stall one cell short of target.
// - BatchGlide: 1-batch linear ramp feeding 3 cascaded one-poles (overshoot-free
//   S-curve, preserves history across mid-glide retargets).
// - TriangularSmoother<MaxHalfLength>: finite triangular FIR (two cascaded
//   boxcar moving averages) reaching exact endpoints with zero slope jumps.
// - QuinticGlide: minimum-jerk quintic C^2 trajectory u^3*(10 - 15*u + 6*u^2).
// - PendingCrossfader<T>: smoothstep crossfader with single-entry pending queue
//   so coefficient/settings transitions never step or click mid-fade.
// - BoxSum<Sample, MaxLength> & BoxStackFilter<Sample, MaxLength, MaxLayers>:
//   O(1) per-sample drift-free moving sum and cascaded non-negative-impulse
//   boxcar smoother with numerically optimized stopband attenuation (Signalsmith).

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"

#include <array>
#include <cstddef>
#include <type_traits>

namespace protocodus::dsp::control {

// Linear ramp from current value to target over an integer number of samples,
// snapping to the exact target on the final sample.
template <typename Sample>
struct LinearRampT
{
    static_assert(std::is_floating_point_v<Sample>, "Expected a floating-point sample");

    Sample value = Sample(0);
    Sample target = Sample(0);
    Sample step = Sample(0);
    int remaining = 0;

    void Snap(Sample v) noexcept
    {
        value = v;
        target = v;
        step = Sample(0);
        remaining = 0;
    }

    void Aim(Sample newTarget, int samples) noexcept
    {
        if (samples <= 1)
            Snap(newTarget);
        else
            AimNext(newTarget, samples);
    }

    // A one-frame event takes effect on the next tick. Several events can
    // arrive before a tick, so retain the current value until then.
    void AimNext(Sample newTarget, int samples) noexcept
    {
        if (samples <= 0)
        {
            Snap(newTarget);
            return;
        }
        target = newTarget;
        remaining = samples;
        step = (newTarget - value) / static_cast<Sample>(samples);
    }

    Sample Next() noexcept
    {
        if (remaining <= 0)
            return value;
        if (--remaining == 0)
        {
            value = target;
            step = Sample(0);
        }
        else
        {
            value += step;
        }
        return value;
    }

    bool Settled() const noexcept { return remaining <= 0; }
};

using LinearRamp = LinearRampT<double>;

// Move toward target at a fixed rate. Reversing a partial fade takes only
// the steps back from its current value. Use finite values and a nonnegative
// maxDelta large enough to advance the control at its working precision.
template <typename T>
constexpr T Slew(T value, T target, T maxDelta) noexcept
{
    static_assert(std::is_floating_point_v<T>, "Slew requires floating-point values");
    const T delta = target - value;
    if (delta > maxDelta)
        return value + maxDelta;
    if (delta < -maxDelta)
        return value - maxDelta;
    return target;
}

// Each planar channel has at least frames samples. Advance once before
// each frame, keeping the final gain for the next block. Even after a fade
// reaches zero, the rest of the block must still receive the gain.
template <std::size_t N>
inline void ApplySlewedGain(float* const (&channels)[N], std::size_t frames,
                            float& gain, float target, float step) noexcept
{
    float current = gain;
    for (std::size_t i = 0; i < frames; ++i)
    {
        current = Slew(current, target, step);
        for (auto* channel : channels)
            channel[i] *= current;
    }
    gain = current;
}

// Exponential one-pole parameter smoother.
struct OnePoleSmoother
{
    double current = 0.0;
    double target = 0.0;
    double coeff = 0.0;

    void Prepare(double sampleRate, double timeMs, double initialVal) noexcept
    {
        const double sr = (math::IsFinite(sampleRate) && sampleRate > 0.0) ? math::Max(1.0, sampleRate) : 48000.0;
        const double tMs = (math::IsFinite(timeMs) && timeMs > 0.0) ? timeMs : 0.0;
        const double prod = (tMs * 0.001) * sr;
        const double samples = (math::IsFinite(prod) && prod > 1.0) ? prod : 1.0;
        coeff = math::Exp(-1.0 / samples);
        const double safeInit = math::IsFinite(initialVal) ? initialVal : 0.0;
        current = safeInit;
        target = safeInit;
    }

    void SetTarget(double t) noexcept
    {
        if (math::IsFinite(t))
            target = t;
    }

    void Snap(double v) noexcept
    {
        if (!math::IsFinite(v))
            return;
        current = v;
        target = v;
    }

    double Next() noexcept
    {
        current = math::FlushDenormal(target + coeff * (current - target));
        return current;
    }

    bool Settled(double tolerance = 1.0e-12) const noexcept
    {
        return math::Abs(current - target) <= tolerance;
    }
};

// One-pole step that snaps to exact target once the step stalls or falls
// inside `tolerance`, preventing float followers from stopping one ULP short.
// Non-finite targets hold a finite `value` (or recover to 0); non-finite values
// or steps snap to target.
inline float SettlingGlide(float value, float target, float smoothing, float tolerance = 1.0e-4f) noexcept
{
    if (!math::IsFinite(target))
        return math::IsFinite(value) ? value : 0.0f;
    if (!math::IsFinite(value) || !math::IsFinite(smoothing))
        return target;
    if (value == target)
        return target;
    const float safeTolerance = (math::IsFinite(tolerance) && tolerance >= 0.0f) ? tolerance : 0.0f;
    const float next = value + smoothing * (target - value);
    return (!math::IsFinite(next) || next == value || math::Abs(target - next) < safeTolerance) ? target : next;
}

inline double SettlingGlide(double value, double target, double smoothing, double tolerance = 1.0e-12) noexcept
{
    if (!math::IsFinite(target))
        return math::IsFinite(value) ? value : 0.0;
    if (!math::IsFinite(value) || !math::IsFinite(smoothing))
        return target;
    if (value == target)
        return target;
    const double safeTolerance = (math::IsFinite(tolerance) && tolerance >= 0.0) ? tolerance : 0.0;
    const double next = value + smoothing * (target - value);
    return (!math::IsFinite(next) || next == value || math::Abs(target - next) < safeTolerance) ? target : next;
}

// Straight linear ramp over one host batch feeding three identical one-poles in
// series: produces a monotonic S-curve with zero overshoot and preserves state
// when retargeted mid-glide.
struct BatchGlide
{
    double value = 0.0;
    double target = 0.0;
    double line = 0.0;
    double step = 0.0;
    int lineFrames = 0;
    std::array<double, 3> stages {};
    bool moving = false;

    static double CoefficientForSamples(double tauSamples) noexcept
    {
        if (!math::IsFinite(tauSamples))
            return 1.0;
        return tauSamples > 0.0 ? -math::Expm1(-1.0 / tauSamples) : 1.0;
    }

    void Retarget(double next, int frames) noexcept
    {
        if (!math::IsFinite(next) || next == target)
            return;
        target = next;
        moving = true;
        lineFrames = frames > 1 ? frames : 0;
        if (lineFrames > 0)
            step = (next - line) / static_cast<double>(lineFrames);
        else
            line = next;
    }

    void Snap() noexcept
    {
        if (!math::IsFinite(target))
            target = math::IsFinite(value) ? value : 0.0;
        value = line = target;
        lineFrames = 0;
        stages.fill(target);
        moving = false;
    }

    void Snap(double v) noexcept
    {
        if (!math::IsFinite(v))
            return;
        target = v;
        Snap();
    }

    double Advance(double coefficient, double settleTolerance = 1.0e-12) noexcept
    {
        if (!moving)
            return value;
        if (lineFrames > 0 && --lineFrames == 0)
            line = target;
        else if (lineFrames > 0)
            line += step;

        // A stage stops moving once coefficient * (input - state) is below half
        // its ulp: about 6e-11 short of 1000 for a 48-sample time constant,
        // outside an absolute tolerance. When the line is done and no stage
        // moved, none ever will again, so the glide lands there too. That stall
        // is final, so a glide that meets the tolerance meets it no later, and
        // its path is unchanged.
        bool settled = (lineFrames == 0);
        bool stalled = settled;
        double input = line;
        for (double& state : stages)
        {
            const double previous = state;
            state += coefficient * (input - state);
            input = state;
            settled = settled && (math::Abs(state - target) <= settleTolerance);
            stalled = stalled && state == previous;
        }
        if (settled || stalled)
            Snap();
        else
            value = stages[2];
        return value;
    }

    bool Settled() const noexcept { return !moving; }
};

// Two cascaded boxcar moving averages giving control steps a finite triangular
// impulse response of length (2 * L - 1) samples with zero slope jumps and
// exact endpoint settling. Default MaxHalfLength = 960 covers 5 ms at 192 kHz
// (10 ms total triangular smoothing window).
template <std::size_t MaxHalfLength = 960>
class TriangularSmoother
{
    static_assert(MaxHalfLength >= 1, "TriangularSmoother requires MaxHalfLength >= 1");

public:
    explicit TriangularSmoother(double sampleRate = 48000.0, double halfWindowSeconds = 0.005,
                                float initialValue = 1.0f) noexcept
    {
        Prepare(sampleRate, halfWindowSeconds, initialValue);
    }

    void Prepare(double sampleRate, double halfWindowSeconds = 0.005, float initialValue = 1.0f) noexcept
    {
        double raw = 1.0;
        if (math::IsFinite(sampleRate) && sampleRate > 0.0
            && math::IsFinite(halfWindowSeconds) && halfWindowSeconds > 0.0)
        {
            const double prod = halfWindowSeconds * sampleRate;
            raw = math::IsFinite(prod)
                ? math::Ceil(math::Min(prod, static_cast<double>(MaxHalfLength)))
                : static_cast<double>(MaxHalfLength);
        }
        length_ = static_cast<std::size_t>(math::Clamp(raw, 1.0, static_cast<double>(MaxHalfLength)));
        inverseLength_ = 1.0 / static_cast<double>(length_);
        Reset(initialValue);
    }

    void Reset(float value) noexcept
    {
        const float safe = math::IsFinite(value) ? value : 0.0f;
        value_ = safe;
        target_ = safe;
        remaining_ = 0;
        first_.Reset(safe, length_);
        second_.Reset(safe, length_);
    }

    bool SettledAt(float target) const noexcept
    {
        return remaining_ == 0 && target_ == target;
    }

    float Next(float target) noexcept
    {
        const float safeTarget = math::IsFinite(target) ? target : target_;
        if (safeTarget != target_)
        {
            target_ = safeTarget;
            remaining_ = 2 * length_ - 1;
        }
        if (remaining_ == 0)
            return value_;
        value_ = second_.Next(first_.Next(safeTarget, length_, inverseLength_), length_, inverseLength_);
        if (--remaining_ == 0)
            Reset(safeTarget);
        return value_;
    }

    std::size_t HalfLength() const noexcept { return length_; }
    std::size_t WindowSamples() const noexcept { return 2 * length_ - 1; }
    float Value() const noexcept { return value_; }

private:
    struct Average
    {
        std::array<float, MaxHalfLength> history {};
        double sum = 0.0;
        float initial = 0.0f;
        std::size_t head = 0;
        std::size_t written = 0;

        void Reset(float value, std::size_t length) noexcept
        {
            sum = static_cast<double>(value) * static_cast<double>(length);
            initial = value;
            head = 0;
            written = 0;
        }

        float Next(float value, std::size_t length, double inverseLength) noexcept
        {
            const float expired = written < length ? initial : history[head];
            if (written < length)
                ++written;
            history[head] = value;
            if (++head == length)
                head = 0;
            sum += static_cast<double>(value) - static_cast<double>(expired);
            return static_cast<float>(sum * inverseLength);
        }
    };

    std::size_t length_ = 1;
    double inverseLength_ = 1.0;
    Average first_ {};
    Average second_ {};
    float value_ = 1.0f;
    float target_ = 1.0f;
    std::size_t remaining_ = 0;
};

// Minimum-jerk C^2 quintic ease: u^3 * (10 - 15*u + 6*u^2), u in [0, 1].
inline double QuinticStep(double u) noexcept
{
    const double t = math::Clamp(u, 0.0, 1.0);
    return t * t * t * (10.0 - 15.0 * t + 6.0 * t * t);
}

// Derivative of QuinticStep(u): 30 * u^2 * (1 - u)^2, u in [0, 1].
inline double QuinticDerivative(double u) noexcept
{
    const double t = math::Clamp(u, 0.0, 1.0);
    const double om = 1.0 - t;
    return 30.0 * t * t * om * om;
}

// Stateful quintic transition between endpoints over an integer sample count:
// after Retarget(target, n), the n-th Next() returns target exactly.
struct QuinticGlide
{
    double from = 0.0;
    double to = 0.0;
    double value = 0.0;
    double phase = 1.0;
    double step = 0.0;

    void Snap(double v) noexcept
    {
        from = v;
        to = v;
        value = v;
        phase = 1.0;
        step = 0.0;
    }

    void Retarget(double newTarget, int samples) noexcept
    {
        if (samples <= 1)
        {
            Snap(newTarget);
            return;
        }
        from = value;
        to = newTarget;
        phase = 0.0;
        step = 1.0 / static_cast<double>(samples);
    }

    double Next() noexcept
    {
        if (phase >= 1.0)
            return value;
        phase += step;
        // n steps of 1/n add up to just under 1 for most n (7, 10, 30, 480);
        // the drift is far below half a step.
        if (phase >= 1.0 - 0.5 * step)
        {
            phase = 1.0;
            value = to;
            step = 0.0;
        }
        else
        {
            value = from + (to - from) * QuinticStep(phase);
        }
        return value;
    }

    bool Settled() const noexcept { return phase >= 1.0; }
};

// Smoothstep crossfader for parameter/settings bundles with a single-entry
// pending queue: requests arriving mid-fade start cleanly when the active fade
// finishes, guaranteeing monotonic C^1 transitions without step discontinuities.
template <typename Settings>
class PendingCrossfader
{
public:
    static constexpr double kDefaultFadeSeconds = 0.020;

    Settings next {};

    void Prepare(double sampleRate, double fadeSeconds = kDefaultFadeSeconds) noexcept
    {
        constexpr double kMaxFadeSamples = 1.0e9; // [estimate] < INT_MAX so step_ > 0 and StepsLeftInFade cannot overflow
        double fadeSamples = 1.0;
        if (math::IsFinite(sampleRate) && sampleRate > 0.0
            && math::IsFinite(fadeSeconds) && fadeSeconds > 0.0)
        {
            const double raw = fadeSeconds * sampleRate;
            fadeSamples = math::IsFinite(raw) ? math::Min(raw, kMaxFadeSamples) : kMaxFadeSamples;
        }
        step_ = fadeSamples > 1.0 ? (1.0 / fadeSamples) : 1.0;
        Settle();
    }

    void Request() noexcept { pending_ = true; }

    void Settle() noexcept
    {
        from_ = next;
        to_ = next;
        pending_ = false;
        started_ = false;
        at_ = 1.0;
        weight_ = 1.0;
    }

    bool Tick() noexcept
    {
        started_ = false;
        if (at_ >= 1.0)
        {
            if (!pending_)
                return false;
            from_ = to_;
            to_ = next;
            pending_ = false;
            started_ = true;
            at_ = 0.0;
        }
        at_ += step_;
        if (at_ >= 1.0 - 1.0e-6 * step_)
            at_ = 1.0;
        weight_ = at_ >= 1.0 ? 1.0 : (at_ * at_ * (3.0 - 2.0 * at_));
        return true;
    }

    bool Settled() const noexcept { return at_ >= 1.0 && !pending_; }
    bool ReadyToStart() const noexcept { return at_ >= 1.0 && pending_; }
    bool Fading() const noexcept { return at_ < 1.0; }
    bool Started() const noexcept { return started_; }

    int StepsLeftInFade() const noexcept
    {
        if (at_ >= 1.0 || !(step_ > 0.0) || !math::IsFinite(step_) || !math::IsFinite(at_))
            return 0;
        const double raw = (1.0 - at_) / step_;
        if (!math::IsFinite(raw) || !(raw > 0.0))
            return 0;
        if (raw >= 2147483647.0)
            return 2147483647;
        const int rem = static_cast<int>(raw);
        return rem > 0 ? rem : 0;
    }

    double Weight() const noexcept { return weight_; }
    const Settings& From() const noexcept { return from_; }
    const Settings& To() const noexcept { return to_; }

private:
    Settings from_ {};
    Settings to_ {};
    double step_ = 0.002;
    double at_ = 1.0;
    double weight_ = 1.0;
    bool pending_ = false;
    bool started_ = false;
};

// Keep both signal paths live through a coefficient change. Snapshot the
// outgoing state before editing the caller's processor. During a fade a
// second edit preserves the current destination until the next fade can
// begin. Later edits coalesce. At most two paths run per sample, and no
// copies are needed in steady state. State must own its history by value.
template <typename State>
class StateCrossfade
{
public:
    void Prepare(double rate, double seconds) noexcept
    {
        fade.Prepare(rate, seconds);
        Reset();
    }

    void Reset() noexcept
    {
        fade.Settle();
        queued = active = false;
    }

    void BeforeChange(const State& live) noexcept
    {
        if (!active)
            return;
        if (fade.Settled())
            outgoing = live;
        else if (fade.Fading() && !queued)
        {
            destination = live;
            queued = true;
        }
        fade.Request();
    }

    template <typename Render>
    double Process(State& live, Render render) noexcept
    {
        if (fade.Settled())
        {
            const double sample = render(live);
            active = active || sample != 0.0;
            return sample;
        }
        if (fade.ReadyToStart() && queued)
        {
            outgoing = destination;
            queued = false;
        }
        fade.Tick();
        const double a = render(outgoing);
        const double b = render(queued ? destination : live);
        return fade.Fading() ? a + (b - a) * fade.Weight() : b;
    }

private:
    PendingCrossfader<int> fade;
    State outgoing {}, destination {};
    bool active = false, queued = false;
};

// A topology switch can remove the old source altogether. In that case
// bridge from its last sample, including when another switch interrupts it.
// Use only for discrete changes, never for a continuous knob.
class SourceSwitch
{
public:
    void Reset() noexcept
    {
        glide.Snap(1.0);
        last = 0.0;
        active = false;
    }

    void Start(int samples) noexcept
    {
        if (!active)
            return;
        from = last;
        glide.Snap(0.0);
        glide.Retarget(1.0, samples);
    }

    double Process(double sample) noexcept
    {
        active = active || sample != 0.0;
        if (!glide.Settled())
        {
            const double w = glide.Next();
            if (!glide.Settled())
                sample = from + (sample - from) * w;
        }
        last = sample;
        return sample;
    }

private:
    QuinticGlide glide;
    double from = 0.0, last = 0.0;
    bool active = false;
};

// Drift-free O(1) variable-width rectangular moving sum over fixed storage
// (adapted from Signalsmith Audio DSP `envelopes.h`, MIT).
// Reset(fill) is O(1) via a filled-slot horizon and bit-exact to setup-time Clear(fill).
template <typename Sample = double, std::size_t MaxLength = 256>
class BoxSum
{
    static_assert(std::is_floating_point_v<Sample>, "BoxSum requires float or double");
    static_assert(MaxLength >= 1, "BoxSum MaxLength must be >= 1");

public:
    static constexpr std::size_t kMaxLength = MaxLength;
    static constexpr std::size_t kRingSize = MaxLength + 1;
    static constexpr Sample kSafeCeiling = std::is_same_v<Sample, float> ? Sample(1.0e30) : Sample(1.0e290);

    BoxSum() noexcept { Reset(); }

    // O(1) audio-thread-safe reset using a filled-slot horizon.
    void Reset(Sample fill = Sample(0)) noexcept
    {
        const Sample safeFill = math::IsFinite(fill)
            ? math::Clamp(fill, -kSafeCeiling, kSafeCeiling)
            : Sample(0);
        index_ = 0;
        sum_ = Sample(0);
        buffer_[0] = Sample(0);
        wrapJump_ = safeFill * static_cast<Sample>(kRingSize);
        fillValue_ = safeFill;
        lastValid_ = safeFill;
        filledCount_ = 1;
    }

    // Setup-time physical zero/constant fill, bit-exact to Reset(fill).
    void Clear(Sample fill = Sample(0)) noexcept
    {
        const Sample safeFill = math::IsFinite(fill)
            ? math::Clamp(fill, -kSafeCeiling, kSafeCeiling)
            : Sample(0);
        index_ = 0;
        sum_ = Sample(0);
        for (std::size_t i = 0; i < kRingSize; ++i)
            buffer_[i] = safeFill * static_cast<Sample>(i);
        wrapJump_ = safeFill * static_cast<Sample>(kRingSize);
        fillValue_ = safeFill;
        lastValid_ = safeFill;
        filledCount_ = kRingSize;
    }

    void Write(Sample value) noexcept
    {
        const Sample safeVal = math::IsFinite(value)
            ? math::Clamp(value, -kSafeCeiling, kSafeCeiling)
            : lastValid_;
        lastValid_ = safeVal;
        ++index_;
        if (index_ == kRingSize)
        {
            index_ = 0;
            wrapJump_ = sum_;
            sum_ = Sample(0);
        }
        sum_ += safeVal;
        buffer_[index_] = sum_;
        if (filledCount_ < kRingSize)
            ++filledCount_;
    }

    Sample Read(std::size_t width) const noexcept
    {
        const std::size_t w = width < 1 ? 1 : (width > MaxLength ? MaxLength : width);
        Sample result = sum_;
        std::size_t readIdx = 0;
        if (index_ >= w)
        {
            readIdx = index_ - w;
        }
        else
        {
            result += wrapJump_;
            readIdx = index_ + kRingSize - w;
        }
        const Sample base = (readIdx < filledCount_)
            ? buffer_[readIdx]
            : (fillValue_ * static_cast<Sample>(readIdx));
        return result - base;
    }

    Sample ReadWrite(Sample value, std::size_t width) noexcept
    {
        Write(value);
        return Read(width);
    }

private:
    std::array<Sample, kRingSize> buffer_ {};
    std::size_t index_ = 0;
    std::size_t filledCount_ = 1;
    Sample sum_ = Sample(0);
    Sample wrapJump_ = Sample(0);
    Sample fillValue_ = Sample(0);
    Sample lastValid_ = Sample(0);
};

// O(1) per-sample monotonic FIR smoother built from cascaded BoxSums with
// numerically optimized unequal widths (Signalsmith Audio DSP `BoxStackFilter`, MIT).
// Non-negative impulse response (zero step overshoot) and ~18 dB/layer stopband rejection.
template <typename Sample = double, std::size_t MaxLength = 256, std::size_t MaxLayers = 4>
class BoxStackFilter
{
    static_assert(std::is_floating_point_v<Sample>, "BoxStackFilter requires float or double");
    static_assert(MaxLength >= 1 && MaxLayers >= 1, "BoxStackFilter bounds must be >= 1");

public:
    static constexpr std::size_t kMaxLength = MaxLength;
    static constexpr std::size_t kMaxLayers = MaxLayers;

    BoxStackFilter() noexcept
    {
        lengths_[0] = 1;
        invLengths_[0] = Sample(1);
    }

    void Prepare(std::size_t totalLength, std::size_t layers = MaxLayers) noexcept
    {
        const std::size_t clampedLayers = layers < 1 ? 1 : (layers > MaxLayers ? MaxLayers : layers);
        const std::size_t clampedSize = totalLength < 1 ? 1 : (totalLength > MaxLength ? MaxLength : totalLength);
        layerCount_ = clampedLayers;
        totalLength_ = clampedSize;

        std::array<double, MaxLayers> ratios {};
        ComputeOptimalRatios(clampedLayers, ratios);

        const std::size_t order = clampedSize - 1;
        std::size_t totalOrder = 0;
        std::array<double, MaxLayers> errors {};
        for (std::size_t i = 0; i < clampedLayers; ++i)
        {
            const double frac = ratios[i] * static_cast<double>(order);
            const std::size_t lo = static_cast<std::size_t>(frac);
            lengths_[i] = lo + 1;
            errors[i] = static_cast<double>(lo) - frac;
            totalOrder += lo;
        }
        while (totalOrder < order)
        {
            std::size_t minIdx = 0;
            double minErr = errors[0];
            for (std::size_t i = 1; i < clampedLayers; ++i)
            {
                if (errors[i] < minErr)
                {
                    minErr = errors[i];
                    minIdx = i;
                }
            }
            ++lengths_[minIdx];
            errors[minIdx] += 1.0;
            ++totalOrder;
        }
        for (std::size_t i = 0; i < clampedLayers; ++i)
            invLengths_[i] = Sample(1) / static_cast<Sample>(lengths_[i]);

        prepared_ = true;
        Reset(Sample(0));
    }

    void Reset(Sample fill = Sample(0)) noexcept
    {
        const Sample safeFill = math::IsFinite(fill)
            ? math::Clamp(fill, -BoxSum<Sample, MaxLength>::kSafeCeiling, BoxSum<Sample, MaxLength>::kSafeCeiling)
            : Sample(0);
        for (std::size_t i = 0; i < layerCount_; ++i)
            boxes_[i].Reset(safeFill);
        lastValid_ = safeFill;
        quietCount_ = 0;
        silent_ = (safeFill == Sample(0));
    }

    void Clear(Sample fill = Sample(0)) noexcept
    {
        const Sample safeFill = math::IsFinite(fill)
            ? math::Clamp(fill, -BoxSum<Sample, MaxLength>::kSafeCeiling, BoxSum<Sample, MaxLength>::kSafeCeiling)
            : Sample(0);
        for (std::size_t i = 0; i < layerCount_; ++i)
            boxes_[i].Clear(safeFill);
        lastValid_ = safeFill;
        quietCount_ = 0;
        silent_ = (safeFill == Sample(0));
    }

    Sample Process(Sample x) noexcept
    {
        if (!prepared_)
            return math::IsFinite(x) ? x : Sample(0);
        if (!math::IsFinite(x))
            x = lastValid_;
        else
            lastValid_ = x;

        const bool inZero = math::Abs(x) <= Sample(1.0e-18);
        if (silent_ && inZero)
            return Sample(0);

        Sample v = x;
        for (std::size_t i = 0; i < layerCount_; ++i)
            v = boxes_[i].ReadWrite(v, lengths_[i]) * invLengths_[i];

        if (!math::IsFinite(v))
        {
            Reset(Sample(0));
            return Sample(0);
        }

        if (inZero)
        {
            if (quietCount_ < totalLength_)
                ++quietCount_;
            if (quietCount_ >= totalLength_ && math::Abs(v) <= Sample(1.0e-14))
            {
                Reset(Sample(0));
                return Sample(0);
            }
        }
        else
        {
            quietCount_ = 0;
            silent_ = false;
        }
        return v;
    }

    std::size_t TotalLength() const noexcept { return totalLength_; }
    std::size_t LayerCount() const noexcept { return layerCount_; }
    std::size_t LayerLength(std::size_t layer) const noexcept
    {
        return layer < layerCount_ ? lengths_[layer] : 0;
    }
    double GroupDelaySamples() const noexcept
    {
        double sum = 0.0;
        for (std::size_t i = 0; i < layerCount_; ++i)
            sum += static_cast<double>(lengths_[i] - 1);
        return 0.5 * sum;
    }
    bool IsPrepared() const noexcept { return prepared_; }
    bool IsSilent() const noexcept { return silent_; }

private:
    static void ComputeOptimalRatios(std::size_t count, std::array<double, MaxLayers>& out) noexcept
    {
        static constexpr double kTable1[1] { 1.0 };
        static constexpr double kTable2[2] { 0.58224186169, 0.41775813831 };
        static constexpr double kTable3[3] { 0.404078562416, 0.334851475794, 0.261069961789 };
        static constexpr double kTable4[4] { 0.307944914938, 0.27369945234, 0.22913263601, 0.189222996712 };
        static constexpr double kTable5[5] { 0.248329349789, 0.229253789144, 0.201191468123, 0.173033035122, 0.148192357821 };
        static constexpr double kTable6[6] { 0.205275202874, 0.198413552119, 0.178256637764, 0.157821404506, 0.138663023387, 0.121570179349 };
        const double* src = nullptr;
        switch (count)
        {
        case 1: src = kTable1; break;
        case 2: src = kTable2; break;
        case 3: src = kTable3; break;
        case 4: src = kTable4; break;
        case 5: src = kTable5; break;
        case 6: src = kTable6; break;
        default: break;
        }
        if (src != nullptr)
        {
            for (std::size_t i = 0; i < count; ++i)
                out[i] = src[i];
            return;
        }
        const double invN = 1.0 / static_cast<double>(count);
        const double sqrtN = math::Sqrt(static_cast<double>(count));
        const double p = 1.0 - invN;
        const double k = 1.0 + 4.5 / sqrtN + 0.08 * sqrtN;
        double sum = 0.0;
        for (std::size_t i = 0; i < count; ++i)
        {
            const double x = static_cast<double>(i) * invN;
            const double power = -x * (1.0 - p * math::Exp(-x * k));
            out[i] = math::Exp2(power);
            sum += out[i];
        }
        const double invSum = 1.0 / sum;
        for (std::size_t i = 0; i < count; ++i)
            out[i] *= invSum;
    }

    std::array<BoxSum<Sample, MaxLength>, MaxLayers> boxes_ {};
    std::array<std::size_t, MaxLayers> lengths_ {};
    std::array<Sample, MaxLayers> invLengths_ {};
    std::size_t layerCount_ = 1;
    std::size_t totalLength_ = 1;
    std::size_t quietCount_ = 0;
    Sample lastValid_ = Sample(0);
    bool prepared_ = false;
    bool silent_ = true;
};

} // namespace protocodus::dsp::control
