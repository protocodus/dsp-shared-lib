#pragma once

// Stereo modulated delay, ping-pong stereo delay, and 16-bit companded delay
// RAM codec (14-bit mantissa + 2-bit shift exponent for 24-bit Q23 audio):
//
// - PackDelay16 / UnpackDelay16 (plus double helpers PackDelay16Sample /
//   UnpackDelay16Sample): compands signed 24-bit Q23 [-2^23, 2^23 - 1] into
//   16-bit floating-point-like storage (shifts 4, 6, 8, 10) with ~84 dB
//   small-signal dynamic range and 2x memory savings over 32-bit float.
// - CompandedDelayRing<Capacity, Storage>: fixed-capacity power-of-two delay
//   buffer supporting either crisp `float` storage or authentic 16-bit
//   companded `std::uint16_t` RAM, with linear fractional tap reads.
// - StereoModDelay<Capacity, Storage>: click-free dual-tap stereo modulated
//   delay (chorus / flanger / vibrato) with anti-phase triangle LFO, input HPF,
//   damped feedback LPF, DC blocker, stereo cross-mix width, and click-free
//   mode-change fade-out / clear / fade-in.
// - PingPongDelay<Capacity, Storage>: click-free stereo / ping-pong / mono
//   dual-tap delay (full tap D and half tap D/2) with slew-limited fractional
//   delay position (<= 0.5 samples/sample), smoothed feedback/level/routing
//   crossfades, damped feedback LPF, and DC blocker.
//
// Extracted from virtual-instrument-trancera (Core.h, Effects.h).

#include "ProtocodusDSP/Control/Smoother.h"
#include "ProtocodusDSP/Filters/OnePole.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace protocodus::dsp::effects {

// Signed 24-bit Q23 range [-2^23, 2^23 - 1] used by PackDelay16 / UnpackDelay16.
inline constexpr std::int32_t kDelayQ23One = 1 << 23;
inline constexpr std::int32_t kDelayQ23Max = kDelayQ23One - 1;
inline constexpr std::int32_t kDelayQ23Min = -kDelayQ23One;

inline constexpr std::int32_t SatQ23(std::int64_t x) noexcept
{
    return x > kDelayQ23Max ? kDelayQ23Max
         : (x < kDelayQ23Min ? kDelayQ23Min : static_cast<std::int32_t>(x));
}

// Compands a signed 24-bit Q23 sample into a 14-bit signed mantissa + 2-bit
// shift exponent word (shifts 4, 6, 8, 10 bits). Preserves 14 bits of precision
// down to -36 dBFS (effective ~20-bit quiet floor in 16 bits of delay RAM).
inline constexpr std::uint16_t PackDelay16(std::int32_t v) noexcept
{
    v = SatQ23(v);
    if (static_cast<std::uint32_t>(v + 131072) < 262144u)
        return static_cast<std::uint16_t>(static_cast<std::uint32_t>(v >> 4) & 0x3FFFu);
    if (static_cast<std::uint32_t>(v + 524288) < 1048576u)
        return static_cast<std::uint16_t>((static_cast<std::uint32_t>(v >> 6) & 0x3FFFu) | 0x4000u);
    if (static_cast<std::uint32_t>(v + 2097152) < 4194304u)
        return static_cast<std::uint16_t>((static_cast<std::uint32_t>(v >> 8) & 0x3FFFu) | 0x8000u);
    const std::int32_t mRaw = v >> 10;
    const std::int32_t mantissa = mRaw > 8191 ? 8191 : (mRaw < -8192 ? -8192 : mRaw);
    return static_cast<std::uint16_t>((static_cast<std::uint32_t>(mantissa) & 0x3FFFu) | 0xC000u);
}

inline constexpr std::int32_t UnpackDelay16(std::uint16_t code) noexcept
{
    const std::int32_t raw = static_cast<std::int32_t>(code & 0x3FFFu);
    const std::int32_t mantissa = (raw ^ 0x2000) - 0x2000;
    const int shift = 4 + 2 * static_cast<int>(code >> 14);
    return static_cast<std::int32_t>(static_cast<std::uint32_t>(mantissa) << shift);
}

// Normalized double [-1, 1] convenience wrappers for 16-bit companded delay RAM.
// Uses round-toward-zero per companding region (|Unpack(PackSample(x))| <= |x|
// strictly) so feedback loops decay to exact 0.0 without negative-floor DC bias
// or quantization limit cycles.
inline std::uint16_t PackDelay16Sample(double x) noexcept
{
    if (!math::IsFinite(x) || math::Abs(x) < 1.0e-12)
        return 0u;
    const double clamped = math::Clamp(x, -1.0, 1.0);
    const std::int32_t v = SatQ23(static_cast<std::int64_t>(math::Trunc(clamped * static_cast<double>(kDelayQ23One))));
    if (v > -131072 && v < 131072)
        return static_cast<std::uint16_t>(static_cast<std::uint32_t>(v / 16) & 0x3FFFu);
    if (v > -524288 && v < 524288)
        return static_cast<std::uint16_t>((static_cast<std::uint32_t>(v / 64) & 0x3FFFu) | 0x4000u);
    if (v > -2097152 && v < 2097152)
        return static_cast<std::uint16_t>((static_cast<std::uint32_t>(v / 256) & 0x3FFFu) | 0x8000u);
    const std::int32_t mRaw = v / 1024;
    const std::int32_t mantissa = mRaw > 8191 ? 8191 : (mRaw < -8192 ? -8192 : mRaw);
    return static_cast<std::uint16_t>((static_cast<std::uint32_t>(mantissa) & 0x3FFFu) | 0xC000u);
}

inline double UnpackDelay16Sample(std::uint16_t code) noexcept
{
    return static_cast<double>(UnpackDelay16(code)) * (1.0 / static_cast<double>(kDelayQ23One));
}

// Fixed-capacity power-of-two ring supporting float or 16-bit companded RAM
// with O(1) audio-thread-safe Reset() via valid-horizon tracking (LazyRing
// pattern: taps older than `filled_` read as exact 0.0). Use Clear() only at
// setup time if physical memory zeroing is desired.
template <std::size_t Capacity, typename Storage = float>
class CompandedDelayRing
{
    static_assert(Capacity >= 8 && (Capacity & (Capacity - 1u)) == 0u,
                  "CompandedDelayRing Capacity must be a power of two >= 8");
    static_assert(std::is_same_v<Storage, float> || std::is_same_v<Storage, std::uint16_t>,
                  "CompandedDelayRing Storage must be float or std::uint16_t");

public:
    static constexpr std::size_t kCapacity = Capacity;
    static constexpr std::size_t kMask = Capacity - 1u;

    // O(1) audio-thread-safe logical reset (zeroes two counters, no array fill).
    void Reset() noexcept
    {
        write_ = 0u;
        filled_ = 0u;
    }

    // Setup-time O(Capacity) physical clear.
    void Clear() noexcept
    {
        buffer_.fill(Storage {});
        write_ = 0u;
        filled_ = 0u;
    }

    void Write(double x) noexcept
    {
        const double safe = math::IsFinite(x) ? x : 0.0;
        if constexpr (std::is_same_v<Storage, std::uint16_t>)
        {
            buffer_[write_] = PackDelay16Sample(safe);
        }
        else
        {
            // Flush tiny magnitudes before narrowing to float so feedback loops
            // reach exact zero rather than lingering in float denormals.
            buffer_[write_] = math::Abs(safe) < 1.0e-20 ? 0.0f : static_cast<float>(safe);
        }
        write_ = (write_ + 1u) & kMask;
        if (filled_ < Capacity)
            ++filled_;
    }

    // Read `delaySamples` behind the next write cursor (delay == 1.0 reads the
    // most recent sample, ago == 0). Samples beyond `filled_` read as exact 0.0.
    double ReadLinear(double delaySamples) const noexcept
    {
        const double maxDelay = static_cast<double>(Capacity - 2u);
        const double d = math::IsFinite(delaySamples) ? math::Clamp(delaySamples, 1.0, maxDelay) : 1.0;
        const std::size_t whole = static_cast<std::size_t>(d);
        const double frac = d - static_cast<double>(whole);
        const std::size_t agoA = whole - 1u;
        const std::size_t agoB = whole;
        const double a = agoA < filled_ ? Decode(buffer_[(write_ - whole) & kMask]) : 0.0;
        const double b = agoB < filled_ ? Decode(buffer_[(write_ - whole - 1u) & kMask]) : 0.0;
        return a + (b - a) * frac;
    }

private:
    static double Decode(Storage s) noexcept
    {
        if constexpr (std::is_same_v<Storage, std::uint16_t>)
            return UnpackDelay16Sample(s);
        else
            return static_cast<double>(s);
    }

    std::array<Storage, Capacity> buffer_ {};
    std::size_t write_ = 0u;
    std::size_t filled_ = 0u;
};

// Click-free dual-tap stereo modulated delay (chorus / flanger / vibrato).
// Uses an anti-phase triangle LFO driving left/right taps on a shared ring,
// with input HPF, damped feedback LPF, DC blocker, stereo cross-mix, and
// click-free mode-switch fade-out -> buffer clear -> fade-in.
template <std::size_t Capacity = 8192, typename Storage = float>
class StereoModDelay
{
public:
    static constexpr std::size_t kCapacity = Capacity;

    struct Settings
    {
        double baseDelayMs = 12.0;    // [estimate] default chorus base delay (ms)
        double modDepthMs = 4.0;      // [estimate] peak-to-peak LFO sweep (ms)
        double rightOffsetMs = 0.05;  // [estimate] static right-tap offset (ms)
        double rateHz = 0.5;          // [estimate] triangle LFO rate (Hz)
        double feedback = 0.0;        // signed feedback gain in [-0.95, 0.95]
        double level = 0.5;           // wet output level in [0, 1]
        double inputHpfHz = 120.0;    // [estimate] input high-pass corner (Hz)
        double feedbackLpfHz = 6000.0;// [estimate] feedback low-pass corner (Hz)
        double outputLpfHz = 9000.0;  // [estimate] wet output low-pass corner (Hz)
        double crossMix = -0.703125;  // [estimate] Trancera preset stereo cross-tap (-90/128)
        bool monoOutput = false;
    };

    // [estimate] 15 Hz feedback DC blocker, 10 ms wet level glide, 6 ms mode-switch fade.
    static constexpr double kDcBlockHz = 15.0;

    void Prepare(double sampleRate) noexcept
    {
        fs_ = (math::IsFinite(sampleRate) && sampleRate >= 1000.0) ? sampleRate : 48000.0;
        dcBlocker_.Set(fs_, kDcBlockHz);
        levelAlpha_ = 1.0 - math::Exp(-1.0 / (0.010 * fs_));
        fadeStep_ = 1.0 / math::Max(1.0, 0.006 * fs_);
        UpdateFilters();
        Reset();
    }

    void Reset() noexcept
    {
        ring_.Reset();
        dcBlocker_.Reset();
        inputHpf_.Reset();
        fbLpf_.Reset();
        outLpf_.Reset();
        phase_ = 0.0;
        outFade_ = 1.0;
        inFade_ = 1.0;
        fadeState_ = FadeState::Idle;
        level_ = active_.level;
    }

    void Configure(const Settings& s, bool triggerFadeReset = false) noexcept
    {
        Settings clean = s;
        clean.baseDelayMs = math::Clamp(math::IsFinite(s.baseDelayMs) ? s.baseDelayMs : 12.0, 0.05, MaxDelayMs() * 0.8);
        clean.modDepthMs = math::Clamp(math::IsFinite(s.modDepthMs) ? s.modDepthMs : 0.0, 0.0, MaxDelayMs() * 0.8);
        clean.rightOffsetMs = math::Clamp(math::IsFinite(s.rightOffsetMs) ? s.rightOffsetMs : 0.0, 0.0, MaxDelayMs() * 0.25);
        clean.rateHz = math::Clamp(math::IsFinite(s.rateHz) ? s.rateHz : 0.5, 0.0, 40.0);
        clean.feedback = math::Clamp(math::IsFinite(s.feedback) ? s.feedback : 0.0, -0.95, 0.95);
        clean.level = math::Clamp(math::IsFinite(s.level) ? s.level : 0.0, 0.0, 1.0);
        clean.inputHpfHz = math::Clamp(math::IsFinite(s.inputHpfHz) ? s.inputHpfHz : 120.0, 5.0, 0.45 * fs_);
        clean.feedbackLpfHz = math::Clamp(math::IsFinite(s.feedbackLpfHz) ? s.feedbackLpfHz : 6000.0, 50.0, 0.45 * fs_);
        clean.outputLpfHz = math::Clamp(math::IsFinite(s.outputLpfHz) ? s.outputLpfHz : 9000.0, 50.0, 0.45 * fs_);
        clean.crossMix = math::Clamp(math::IsFinite(s.crossMix) ? s.crossMix : 0.0, -1.0, 1.0);

        if (triggerFadeReset)
        {
            pending_ = clean;
            fadeState_ = FadeState::FadeOut;
            return;
        }
        active_ = clean;
        pending_ = clean;
        UpdateFilters();
    }

    void Snap() noexcept
    {
        if (fadeState_ != FadeState::Idle)
        {
            ring_.Reset();
            active_ = pending_;
            outFade_ = 1.0;
            inFade_ = 1.0;
            fadeState_ = FadeState::Idle;
        }
        level_ = active_.level;
        UpdateFilters();
    }

    void AdvanceIdlePhase(int frames) noexcept
    {
        if (frames <= 0 || active_.rateHz <= 0.0)
            return;
        phase_ += static_cast<double>(frames) * (2.0 * active_.rateHz / fs_);
        phase_ -= 2.0 * math::Floor(0.5 * (phase_ + 1.0));
    }

    // Returns wet stereo output for stereo input `dry`.
    math::Double2 ProcessWet(math::Double2 dry) noexcept
    {
        level_ = control::SettlingGlide(level_, active_.level, levelAlpha_, 1.0e-7);

        if (fadeState_ == FadeState::FadeOut)
        {
            outFade_ -= fadeStep_;
            if (outFade_ <= 0.0)
            {
                outFade_ = 1.0;
                inFade_ = 0.0;
                ring_.Reset();
                dcBlocker_.Reset();
                inputHpf_.Reset();
                fbLpf_.Reset();
                outLpf_.Reset();
                phase_ = 0.0;
                active_ = pending_;
                UpdateFilters();
                fadeState_ = FadeState::FadeIn;
            }
        }
        else if (fadeState_ == FadeState::FadeIn)
        {
            inFade_ += fadeStep_;
            if (inFade_ >= 1.0)
            {
                inFade_ = 1.0;
                fadeState_ = FadeState::Idle;
            }
        }

        // Triangle phase in [-1, 1); |phase| sweeps [0, 1] smoothly.
        phase_ += 2.0 * active_.rateHz / fs_;
        if (phase_ >= 1.0)
            phase_ -= 2.0;
        const double triL = math::Abs(phase_);
        const double triR = 1.0 - triL;

        const double msToSamples = fs_ * 1.0e-3;
        const double dL = math::Max(1.0, (active_.baseDelayMs + active_.modDepthMs * triL) * msToSamples);
        const double dR = math::Max(1.0, (active_.baseDelayMs + active_.rightOffsetMs + active_.modDepthMs * triR) * msToSamples);

        const double tapL = ring_.ReadLinear(dL);
        const double tapR = ring_.ReadLinear(dR);

        // Fade in at the ring input after a reset so the emerging wavefront
        // always ramps smoothly from zero regardless of baseDelayMs.
        const double d0 = math::IsFinite(dry[0]) ? dry[0] : 0.0;
        const double d1 = math::IsFinite(dry[1]) ? dry[1] : 0.0;
        const double monoIn = 0.5 * (d0 + d1) * inFade_;
        const double hpIn = inputHpf_.High(monoIn);
        const double fbFiltered = fbLpf_.Low(tapR * active_.feedback);
        const double sumIn = hpIn + fbFiltered;
        double toRing = dcBlocker_.Process(math::IsFinite(sumIn) ? math::Clamp(sumIn, -1.0, 1.0) : 0.0);
        toRing = math::IsFinite(toRing) ? math::FlushTiny(toRing, 1.0e-20) : 0.0;
        ring_.Write(toRing);
        dcBlocker_.Flush(1.0e-20);
        fbLpf_.s = math::IsFinite(fbLpf_.s) ? math::FlushTiny(fbLpf_.s, 1.0e-20) : 0.0;
        inputHpf_.s = math::IsFinite(inputHpf_.s) ? math::FlushTiny(inputHpf_.s, 1.0e-20) : 0.0;

        const double wL = tapL * level_;
        const double wR = tapR * level_;
        const math::Double2 comb = active_.monoOutput
            ? math::Double2::Of(wL, wR)
            : math::Double2::Of(wL + active_.crossMix * wR, wR + active_.crossMix * wL);
        const math::Double2 wet = outLpf_.Low(comb);
        outLpf_.s = math::FlushTiny(outLpf_.s, 1.0e-20);
        return math::FlushTiny(wet * outFade_, 1.0e-20);
    }

    math::Double2 ProcessMix(math::Double2 dry, double dryGain = 1.0) noexcept
    {
        return dry * dryGain + ProcessWet(dry);
    }

    double MaxDelayMs() const noexcept
    {
        return static_cast<double>(Capacity - 4u) * 1.0e3 / fs_;
    }

private:
    enum class FadeState : std::uint8_t { Idle = 0, FadeOut, FadeIn };

    void UpdateFilters() noexcept
    {
        inputHpf_.Set(math::Clamp(active_.inputHpfHz, 5.0, 0.45 * fs_), fs_);
        fbLpf_.Set(math::Clamp(active_.feedbackLpfHz, 50.0, 0.45 * fs_), fs_);
        const double outHz = math::Clamp(active_.outputLpfHz, 50.0, 0.45 * fs_);
        outLpf_.Set(outHz, outHz, fs_);
    }

    CompandedDelayRing<Capacity, Storage> ring_ {};
    filters::DcBlocker dcBlocker_ {};
    filters::OnePole inputHpf_ {};
    filters::OnePole fbLpf_ {};
    filters::OnePolePair outLpf_ {};
    Settings active_ {};
    Settings pending_ {};
    double fs_ = 48000.0;
    double phase_ = 0.0;
    double level_ = 0.5;
    double levelAlpha_ = 0.002;
    double outFade_ = 1.0;
    double inFade_ = 1.0;
    double fadeStep_ = 1.0 / 256.0;
    FadeState fadeState_ = FadeState::Idle;
};

// Click-free stereo / ping-pong dual-tap delay (primary tap D and half tap D/2).
// Smoothly slews delay time (clamped <= 0.5 samples/sample for alias-safe glide),
// feedback, wet level, and routing crossfades (PingPongLR / PingPongRL / Mono),
// with feedback damping LPF and DC blocker.
template <std::size_t Capacity = 65536, typename Storage = float>
class PingPongDelay
{
public:
    static constexpr std::size_t kCapacity = Capacity;

    enum class Routing : std::uint8_t
    {
        PingPongLR = 0, // Left = half tap (D/2), Right = full tap (D)
        PingPongRL,     // Left = full tap (D),   Right = half tap (D/2)
        Mono            // Left = full tap (D),   Right = full tap (D)
    };

    // [estimate] 15 Hz feedback DC blocker, 10 ms parameter glide, 50 ms delay glide, 6 kHz default LPF.
    static constexpr double kDcBlockHz = 15.0;

    void Prepare(double sampleRate) noexcept
    {
        fs_ = (math::IsFinite(sampleRate) && sampleRate >= 1000.0) ? sampleRate : 48000.0;
        dcBlocker_.Set(fs_, kDcBlockHz);
        fbLpf_.Set(math::Clamp(lpfHz_, 80.0, 0.45 * fs_), fs_);
        paramAlpha_ = 1.0 - math::Exp(-1.0 / (0.010 * fs_));
        delayAlpha_ = 1.0 - math::Exp(-1.0 / (0.050 * fs_));
        const double maxSmp = static_cast<double>(Capacity - 4u);
        delayTarget_ = math::Clamp(delaySeconds_ * fs_, 2.0, maxSmp);
        Reset();
    }

    void Reset() noexcept
    {
        ring_.Reset();
        dcBlocker_.Reset();
        fbLpf_.Reset();
        Snap();
    }

    void Configure(Routing routing,
                   double delaySeconds,
                   double feedback,
                   double level,
                   double feedbackLpfHz = 6000.0) noexcept
    {
        routing_ = routing;
        delaySeconds_ = (math::IsFinite(delaySeconds) && delaySeconds > 0.0) ? delaySeconds : 0.25;
        const double maxSmp = static_cast<double>(Capacity - 4u);
        delayTarget_ = math::Clamp(delaySeconds_ * fs_, 2.0, maxSmp);
        fbTarget_ = math::Clamp(math::IsFinite(feedback) ? feedback : 0.0, 0.0, 0.98);
        lvlTarget_ = math::Clamp(math::IsFinite(level) ? level : 0.0, 0.0, 1.0);
        lpfHz_ = math::Clamp(math::IsFinite(feedbackLpfHz) ? feedbackLpfHz : 6000.0, 80.0, 0.45 * fs_);
        fbLpf_.Set(lpfHz_, fs_);

        if (routing == Routing::PingPongLR)
        {
            gL1Target_ = 0.0; gL2Target_ = 1.0;
            gR1Target_ = 1.0; gR2Target_ = 0.0;
        }
        else if (routing == Routing::PingPongRL)
        {
            gL1Target_ = 1.0; gL2Target_ = 0.0;
            gR1Target_ = 0.0; gR2Target_ = 1.0;
        }
        else
        {
            gL1Target_ = 1.0; gL2Target_ = 0.0;
            gR1Target_ = 1.0; gR2Target_ = 0.0;
        }
    }

    void Snap() noexcept
    {
        delay_ = delayTarget_;
        fb_ = fbTarget_;
        lvl_ = lvlTarget_;
        gL1_ = gL1Target_; gL2_ = gL2Target_;
        gR1_ = gR1Target_; gR2_ = gR2Target_;
    }

    // Returns wet stereo delay signal for mono/stereo input.
    math::Double2 ProcessWet(math::Double2 input) noexcept
    {
        // Slew-limited exponential glide toward target delay (<= 0.5 samples/sample).
        const double diff = delayTarget_ - delay_;
        if (math::Abs(diff) < 1.0e-5)
            delay_ = delayTarget_;
        else
            delay_ += math::Clamp(diff * delayAlpha_, -0.5, 0.5);

        fb_ = control::SettlingGlide(fb_, fbTarget_, paramAlpha_, 1.0e-7);
        lvl_ = control::SettlingGlide(lvl_, lvlTarget_, paramAlpha_, 1.0e-7);
        gL1_ = control::SettlingGlide(gL1_, gL1Target_, paramAlpha_, 1.0e-7);
        gL2_ = control::SettlingGlide(gL2_, gL2Target_, paramAlpha_, 1.0e-7);
        gR1_ = control::SettlingGlide(gR1_, gR1Target_, paramAlpha_, 1.0e-7);
        gR2_ = control::SettlingGlide(gR2_, gR2Target_, paramAlpha_, 1.0e-7);

        const double tap1 = ring_.ReadLinear(delay_);
        const double tap2 = ring_.ReadLinear(math::Max(1.0, 0.5 * delay_));

        const double in0 = math::IsFinite(input[0]) ? input[0] : 0.0;
        const double in1 = math::IsFinite(input[1]) ? input[1] : 0.0;
        const double mono = 0.5 * (in0 + in1);
        const double sumIn = mono + tap1 * fb_;
        const double sIn = math::IsFinite(sumIn) ? math::Clamp(sumIn, -1.0, 1.0) : 0.0;
        double damped = dcBlocker_.Process(fbLpf_.Low(sIn));
        damped = math::IsFinite(damped) ? math::FlushTiny(damped, 1.0e-20) : 0.0;
        ring_.Write(damped);
        dcBlocker_.Flush(1.0e-20);
        fbLpf_.s = math::IsFinite(fbLpf_.s) ? math::FlushTiny(fbLpf_.s, 1.0e-20) : 0.0;

        const double w1 = tap1 * lvl_;
        const double w2 = tap2 * lvl_;
        return math::FlushTiny(math::Double2::Of(w1 * gL1_ + w2 * gL2_, w1 * gR1_ + w2 * gR2_), 1.0e-20);
    }

    math::Double2 ProcessMix(math::Double2 dry, double dryGain = 1.0) noexcept
    {
        return dry * dryGain + ProcessWet(dry);
    }

    double CurrentDelaySamples() const noexcept { return delay_; }

private:
    CompandedDelayRing<Capacity, Storage> ring_ {};
    filters::DcBlocker dcBlocker_ {};
    filters::OnePole fbLpf_ {};
    double fs_ = 48000.0;
    double lpfHz_ = 6000.0;
    double delaySeconds_ = 0.25;
    Routing routing_ = Routing::PingPongLR;
    double delay_ = 12000.0, delayTarget_ = 12000.0;
    double fb_ = 0.0, fbTarget_ = 0.0;
    double lvl_ = 0.5, lvlTarget_ = 0.5;
    double gL1_ = 0.0, gL1Target_ = 0.0, gL2_ = 1.0, gL2Target_ = 1.0;
    double gR1_ = 1.0, gR1Target_ = 1.0, gR2_ = 0.0, gR2Target_ = 0.0;
    double paramAlpha_ = 0.002;
    double delayAlpha_ = 0.0004;
};

} // namespace protocodus::dsp::effects
