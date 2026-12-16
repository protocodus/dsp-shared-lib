#pragma once

// The tape machine's magnetic nonlinearities.
//
// - Langevin, HysteresisPair: Jiles-Atherton hysteresis of the oxide, two
//   lanes in one Double2, integrated over the field (dM = g dH) with a choice
//   of four solvers. SelfErasure is the level-dependent HF loss that follows
//   it. JilesAthertonCore is the single-channel form 0.27.1 exposed, now a
//   facade over lane 0 of the pair.
// - IronPair: a coupling transformer's magnetising branch.
// - The Behavioral engine's parts: allpass band splits, the p-norm soft
//   clipper, the atan shaper, and BehavioralSaturator, which chains them.
//
// The physics is written from the papers: Jiles and Atherton, "Theory of
// ferromagnetic hysteresis", J. Magn. Magn. Mater. 61 (1986), in the
// arrangement of Chowdhury, "Real-time physical modelling for analog tape
// machines", DAFx-19 (2019). No AC bias carrier is modelled: bias acts
// through the hysteresis parameters.

#include "ProtocodusDSP/Circuits/Transformer.h"
#include "ProtocodusDSP/Filters/OnePole.h"
#include "ProtocodusDSP/Math/Simd.h"
#include "ProtocodusDSP/Tape/TapeLoss.h"
#include "ProtocodusDSP/Tape/TapeSpecs.h"
#include "ProtocodusDSP/Waveshapers/PolyAdaa.h"

namespace protocodus::dsp::tape {

// Promoted to Circuits/Transformer.h; re-exported here for backward compatibility.
using Langevin = circuits::Langevin;
using HysteresisPair = circuits::HysteresisPair;
using IronPair = circuits::IronPair;

// Self-erasure: at short wavelengths and high level the recording erases
// itself. A one-pole low-pass whose corner falls with an HF-weighted
// record envelope (high-passed at ~2.5 kHz scaled by speed so low-end
// kicks do not unduly duck high frequencies):
//
//   det = |HP_hf(drive)| * hfWeight + |drive| * (1 - hfWeight)
//   env = follower(det), attack 2.5 ms, release 45 ms
//   f_0 = Clamp(solCorner15IpsHz - 4500 bias, 7500, 28000) * (v / 0.381)
//   f_c = Min(0.45 fsN, Max(f_0 * 4500 / 16500, f_0 / sqrt(1 + (sensitivity env)^2)))
//
// The corner leaves f_0 as the square of the level and then falls in
// proportion to it. Until 0.32.0 it was f_0 / (1 + sensitivity env), which
// reaches the same slope but starts falling at once: with the sensitivity
// the tape makers' treble ceilings ask (FormulationSpec::solSensitivity) it
// took 0.9 dB at 16 kHz from a tone 12 dB under the alignment level, where
// a tape is still linear.
//
// The filter is trapezoidal (its state is the integrator's own, so moving
// the corner does not click), and its coefficient is refreshed every 16
// samples with an exact prewarp and ramped between.
struct SelfErasure
{
    static constexpr int kControlInterval = 16;

    EnvelopeFollowerT<math::Double2> envelope;
    filters::OnePolePair hfDetect;
    filters::OnePolePair lowpass;

    void Configure(double sampleRateOs, double biasLane0, double biasLane1, double speedMetresPerSecond,
                   double solCorner15IpsHz = 16500.0, double solSensitivity = 1.2, double hfWeight = 0.0) noexcept
    {
        fsOs_ = math::Max(1.0, sampleRateOs);
        const math::Double2 env = envelope.env;
        envelope.Prepare(fsOs_, 2.5, 45.0);
        envelope.env = env;
        const double speedScale = speedMetresPerSecond / 0.381;
        hfDetect.Set(math::Min(2500.0 * speedScale, 0.42 * fsOs_), fsOs_);
        solSensitivity_ = math::Max(0.05, solSensitivity);
        hfWeight_ = math::Clamp(hfWeight, 0.0, 1.0);
        baseHz_[0] = RestCornerHz(solCorner15IpsHz, biasLane0, speedMetresPerSecond);
        baseHz_[1] = RestCornerHz(solCorner15IpsHz, biasLane1, speedMetresPerSecond);
        if (!running_)
            Snap();
    }

    void Reset() noexcept
    {
        envelope.Reset();
        hfDetect.Reset();
        lowpass.Reset();
        Snap();
    }

    // The corner at rest, in Hz, for lane 0.
    double IdleCornerHz() const noexcept { return CornerHz(0, 0.0); }

    // f_0: the corner at rest for a formulation, a bias and a speed.
    static double RestCornerHz(double solCorner15IpsHz, double bias, double speedMetresPerSecond) noexcept
    {
        return math::Clamp(solCorner15IpsHz - 4500.0 * bias, 7500.0, 28000.0) * (speedMetresPerSecond / 0.381);
    }

    double EnvelopePeak() const noexcept { return math::Max(envelope.env[0], envelope.env[1]); }

    // drive is the record signal the envelope follows; y is filtered.
    inline math::Double2 Process(math::Double2 drive, math::Double2 y) noexcept
    {
        running_ = true;
        math::Double2 det = math::Abs(drive);
        if (hfWeight_ > 0.0)
        {
            const math::Double2 hf = math::Abs(hfDetect.High(drive));
            det = hf * hfWeight_ + det * (1.0 - hfWeight_);
        }
        const math::Double2 env = envelope.Process(det);
        if (--countdown_ <= 0)
        {
            countdown_ = kControlInterval;
            const math::Double2 target = StepFor(env[0], env[1]);
            step_ = (target - gain_) * (1.0 / kControlInterval);
        }
        gain_ += step_;
        lowpass.SetStep(gain_);
        return lowpass.Low(y);
    }

private:
    double CornerHz(int lane, double env) const noexcept
    {
        const double f0 = baseHz_[lane];
        const double drive = solSensitivity_ * env;
        return math::Min(0.45 * fsOs_, math::Max(f0 * (4500.0 / 16500.0), f0 / math::Sqrt(1.0 + drive * drive)));
    }

    math::Double2 StepFor(double env0, double env1) const noexcept
    {
        const double g0 = math::Tan(math::kPi * CornerHz(0, env0) / fsOs_);
        const double g1 = math::Tan(math::kPi * CornerHz(1, env1) / fsOs_);
        return math::Double2::Of(g0 / (1.0 + g0), g1 / (1.0 + g1));
    }

    void Snap() noexcept
    {
        gain_ = StepFor(0.0, 0.0);
        step_ = math::Double2::Splat(0.0);
        countdown_ = 0;
        running_ = false;
    }

    double fsOs_ = 192000.0;
    double baseHz_[2] = { 16500.0, 16500.0 };
    double solSensitivity_ = 1.2;
    double hfWeight_ = 0.0;
    math::Double2 gain_ = math::Double2::Splat(0.5);
    math::Double2 step_ = math::Double2::Splat(0.0);
    int countdown_ = 0;
    bool running_ = false;
};

// Overbias high-frequency contour: models the published 10 kHz small-signal
// drop when bias is set above peak sensitivity ("overbias", typically 2 to
// 4 dB at 15 in/s, 1.25 to 1.5 dB at 30 in/s). Bypassed bit-for-bit at
// nominal bias = 0, with click-free transient preservation when stepped.
struct OverbiasShelf
{
    filters::OnePoleSection coeff;
    math::Double2 z1 = math::Double2::Splat(0.0);
    math::Double2 lastX = math::Double2::Splat(0.0);
    bool active = false;

    void Configure(double fsOs, double bias, double overbiasDrop15IpsDb, TapeSpeed speed) noexcept
    {
        double speedScale = 1.0;
        switch (speed)
        {
            case TapeSpeed::Ips3_75: speedScale = 1.60; break;
            case TapeSpeed::Ips7_5:  speedScale = 1.35; break;
            case TapeSpeed::Ips15:   speedScale = 1.00; break;
            case TapeSpeed::Ips30:   speedScale = 0.45; break;
        }
        const double gainDb = math::Clamp(-bias * overbiasDrop15IpsDb * speedScale * 1.24, -12.0, 12.0);
        const double oldB0 = active ? coeff.b0 : 1.0;
        active = gainDb != 0.0;
        if (!active)
        {
            coeff.SetUnity();
            z1 = math::Double2::Splat(0.0);
            return;
        }
        coeff.SetHighShelf(fsOs, math::Min(4800.0, fsOs * 0.40), gainDb);
        // Carry low-frequency step across b0 change: y = b0 * x + z1.
        z1 = math::FlushTiny(z1 + (oldB0 - coeff.b0) * lastX, detail::kDenormalFloor);
    }

    void Reset() noexcept
    {
        z1 = math::Double2::Splat(0.0);
        lastX = math::Double2::Splat(0.0);
    }

    inline math::Double2 ProcessNoFlush(math::Double2 x) noexcept
    {
        lastX = x;
        if (!active)
            return x;
        const math::Double2 y = math::MulAdd(z1, math::Double2::Splat(coeff.b0), x);
        z1 = math::MulSub(math::Double2::Splat(coeff.b1) * x, math::Double2::Splat(coeff.a1), y);
        return y;
    }

    void Flush() noexcept
    {
        z1 = math::FlushTiny(z1, detail::kDenormalFloor);
    }

    inline math::Double2 Process(math::Double2 x) noexcept
    {
        const math::Double2 y = ProcessNoFlush(x);
        if (active)
            Flush();
        return y;
    }
};

// AC-biased Jiles-Atherton hysteresis with its 3 Hz DC blocker and dynamic HF
// self-erasure, for one channel: 0.27.1's interface over lane 0 of
// HysteresisPair and SelfErasure, at 15 in/s.
struct JilesAthertonCore
{
    double msBase = 1.00, aBase = 0.48, kBase = 0.22, cBase = 0.75;
    double alpha  = 0.015;   // [estimate] see HysteresisPair::alpha

    double ms = 1.00, a = 0.48, k = 0.22, c = 0.75;
    double driveScale = 2.8; // [estimate] aligns 0 VU (-18 dBFS) into the linear-to-warm knee
    double outScale   = 1.0;

    double m     = 0.0;
    double hPrev = 0.0;
    filters::OnePoleSection dcBlock;
    double fsOs        = 192000.0;
    double baseHfCutHz = 14000.0;

    HysteresisPair pair;
    SelfErasure    erasure;

    void Prepare(double sampleRateOs, const FormulationSpec& spec, double biasNorm) noexcept
    {
        Reset();
        Configure(sampleRateOs, spec, biasNorm);
    }

    // Prepare without clearing the magnetisation and the filters' state, for a
    // parameter change while playing.
    void Configure(double sampleRateOs, const FormulationSpec& spec, double biasNorm) noexcept
    {
        fsOs   = sampleRateOs;
        msBase = spec.saturationMs;
        aBase  = spec.anhystereticA;
        kBase  = spec.coercivityK;
        cBase  = spec.reversibilityC;
        dcBlock.SetDcBlocker(fsOs, 3.0);
        UpdateBias(biasNorm);
    }

    void Reset() noexcept
    {
        m = 0.0;
        hPrev = 0.0;
        dcBlock.Reset();
        pair.Reset();
        erasure.Reset();
    }

    void UpdateBias(double biasNorm) noexcept
    {
        FormulationSpec spec {};
        spec.saturationMs = msBase;
        spec.anhystereticA = aBase;
        spec.coercivityK = kBase;
        spec.reversibilityC = cBase;
        pair.alpha = alpha;
        pair.driveScale = driveScale;
        pair.Configure(spec, biasNorm, biasNorm);
        erasure.Configure(fsOs, biasNorm, biasNorm, 0.381);
        ms = pair.ms[0];
        a = pair.a[0];
        k = pair.k[0];
        c = pair.c[0];
        outScale = pair.outScale[0];
        baseHfCutHz = erasure.IdleCornerHz();
    }

    inline double Process(double x) noexcept
    {
        const math::Double2 drive = math::Double2::Splat(detail::Gate(x));
        const double magnetisation = pair.Process(drive)[0];
        m = magnetisation;
        hPrev = pair.hPrev[0];
        const double y = dcBlock.Process(magnetisation) * outScale;
        return erasure.Process(drive, math::Double2::Splat(y))[0];
    }
};

template <typename T>
struct Allpass1T
{
    double a = 0.0;
    T x1 {};
    T y1 {};

    void Reset() noexcept { x1 = T {}; y1 = T {}; }

    inline T Process(T x) noexcept
    {
        const T y = a * (x - y1) + x1;
        x1 = x;
        y1 = detail::FlushDenormal(y);
        return y;
    }
};

template <typename T>
struct Allpass2T
{
    double c1 = 0.0, c2 = 0.0;
    T x1 {}, x2 {}, y1 {}, y2 {};

    void Reset() noexcept { x1 = T {}; x2 = T {}; y1 = T {}; y2 = T {}; }

    void SetFreqQ(double fs, double freq, double q) noexcept
    {
        const double w0 = math::kTwoPi * math::Clamp(freq, 20.0, fs * 0.45) / fs;
        double sw = 0.0, cw = 1.0;
        math::SinCos(w0, sw, cw);
        const double alpha = sw / (2.0 * math::Max(0.2, q));
        const double a0 = 1.0 + alpha;
        c1 = (-2.0 * cw) / a0;
        c2 = (1.0 - alpha) / a0;
    }

    inline T Process(T x) noexcept
    {
        const T y = c2 * (x - y2) + c1 * (x1 - y1) + x2;
        x2 = x1;
        x1 = x;
        y2 = y1;
        y1 = detail::FlushDenormal(y);
        return y;
    }
};

using Allpass1 = Allpass1T<double>;
using Allpass2 = Allpass2T<double>;

// Parallel 3rd-order Butterworth allpass complementary splitter (low + high = A1(x)).
template <typename T>
struct ComplementarySplit3T
{
    Allpass1T<T> ap1;
    Allpass2T<T> ap2;

    // Coefficients only, as EmphasisFilter::Configure; Reset() clears the state.
    void Prepare(double fsOs, double fc) noexcept
    {
        const double t = math::Tan(math::kPi * math::Clamp(fc, 20.0, fsOs * 0.45) / fsOs);
        ap1.a = (t - 1.0) / (t + 1.0);
        ap2.SetFreqQ(fsOs, fc, 1.0);
    }

    void Reset() noexcept { ap1.Reset(); ap2.Reset(); }

    inline void Process(T x, T& low, T& high) noexcept
    {
        const T y1 = ap1.Process(x);
        const T y2 = ap2.Process(x);
        low  = 0.5 * (y1 + y2);
        high = 0.5 * (y1 - y2);
    }
};

// 2nd-order allpass BandPass/Notch complementary splitter (bp + notch = x).
template <typename T>
struct BandPassSplit2T
{
    Allpass2T<T> ap2;

    void Prepare(double fsOs, double fc, double q) noexcept
    {
        ap2.Reset();
        ap2.SetFreqQ(fsOs, fc, q);
    }

    // Coefficients only.
    void Configure(double fsOs, double fc, double q) noexcept { ap2.SetFreqQ(fsOs, fc, q); }

    void Reset() noexcept { ap2.Reset(); }

    inline void Process(T x, T& bp, T& notch) noexcept
    {
        const T y = ap2.Process(x);
        bp    = 0.5 * (x - y);
        notch = 0.5 * (x + y);
    }
};

using ComplementarySplit3 = ComplementarySplit3T<double>;
using BandPassSplit2 = BandPassSplit2T<double>;

// Fast p=4 asymmetric algebraic soft-clipper (two Sqrt calls, zero Pow).
inline double SoftClipP4(double x, double threshold, double asym) noexcept
{
    // Below |x| = 1e-12, u = env/t <= 1e-7 so u^4 <= 1e-28 and 1 + u^4 rounds
    // to 1 exactly; returning early avoids subnormal u^4 underflow without
    // stalling the env -> u -> u^4 -> sqrt chain on active samples.
    if (math::Abs(x) < 1.0e-12)
        return x;
    const double env = math::Abs((1.0 - asym) * x + asym * math::Abs(x));
    const double u = env / math::Max(1.0e-5, threshold);
    const double u2 = u * u;
    const double denom = math::Sqrt(math::Sqrt(1.0 + u2 * u2));
    return x / denom;
}

// The same by lane. The early return is a select: below 1e-12 the lane's u
// is taken as 0, so the result is x itself and nothing underflows.
inline math::Double2 SoftClipP4(math::Double2 x, double threshold, double asym) noexcept
{
    const math::Double2 ax = math::Abs(x);
    const math::Double2 env = math::Abs(math::MulAdd(x * (1.0 - asym), math::Double2::Splat(asym), ax));
    const math::Double2 u = math::SelectGreater(math::Double2::Splat(1.0e-12), ax, math::Double2::Splat(0.0),
                                                env * (1.0 / math::Max(1.0e-5, threshold)));
    const math::Double2 u2 = u * u;
    return x / math::Sqrt(math::Sqrt(math::MulAdd(math::Double2::Splat(1.0), u2, u2)));
}

// Branchless symmetrical form (asym == 0); below 1e-12 the lane's u is zeroed
// so 1 + u^4 is exact 1.0 without subnormal underflow or branch misprediction.
inline math::Double2 SoftClipP4Sym(math::Double2 x, double invThreshold) noexcept
{
    const math::Double2 ax = math::Abs(x);
    const math::Double2 u = math::SelectGreater(math::Double2::Splat(1.0e-12), ax,
                                                math::Double2::Splat(0.0), ax * invThreshold);
    const math::Double2 u2 = u * u;
    return x / math::Sqrt(math::Sqrt(math::MulAdd(math::Double2::Splat(1.0), u2, u2)));
}

inline double SoftClipP4Sym(double x, double invThreshold) noexcept
{
    if (math::Abs(x) < 1.0e-12)
        return x;
    const double u = math::Abs(x) * invThreshold;
    const double u2 = u * u;
    return x / math::Sqrt(math::Sqrt(1.0 + u2 * u2));
}

// Odd-polynomial atan waveshaper with unity small-signal slope.
// Clamps |u| <= 1e30 (preserving the exact polynomial on |x| <= 1e26 for
// threshold >= 1e-4) and zeroes NaN lanes inline without branches or out-of-line
// calls so scalar map loops auto-vectorize cleanly.
inline double PolyAtanClip(double x, double threshold, double c3, double c5) noexcept
{
    const double invT = 1.0 / math::Max(1.0e-4, threshold);
    const double uRaw = x * invT;
    const double u = math::Min(math::Max(uRaw, -1.0e30), 1.0e30);
    const double u2 = u * u;
    const double arg = u * (1.0 + u2 * (c3 + c5 * u2));
    const double res = threshold * math::Atan(arg);
    return (x == x) ? res : 0.0;
}

inline math::Double2 PolyAtanClip(math::Double2 x, double threshold, double c3, double c5) noexcept
{
    const math::Double2 uRaw = x * (1.0 / math::Max(1.0e-4, threshold));
    const math::Double2 u = math::Min(math::Max(uRaw, math::Double2::Splat(-1.0e30)),
                                      math::Double2::Splat(1.0e30));
    const math::Double2 u2 = u * u;
    const math::Double2 arg = u * (1.0 + u2 * (c3 + c5 * u2));
    const math::Double2 res = math::Atan(arg) * threshold;
#if defined(PROTOCODUSDSP_VECTOR_LANES)
    const math::Double2 zero = math::Double2::Splat(0.0);
    return {x.v == x.v ? res.v : zero.v};
#else
    return math::Double2::Of(x[0] == x[0] ? res[0] : 0.0,
                             x[1] == x[1] ? res[1] : 0.0);
#endif
}

// The Behavioral engine's saturation (the Eco tier): an HF band and two mid
// bands each through the p-norm clipper, then the atan shaper. It has no
// hysteresis, so it has no memory of the field's direction.
struct BehavioralSaturator
{
    ComplementarySplit3T<math::Double2> hfSplit;
    BandPassSplit2T<math::Double2>      bpSplit1;
    BandPassSplit2T<math::Double2>      bpSplit2;
    filters::OnePolePair                restPole;
    waveshapers::PolyAdaaShaper         hfPolyShaper;
    waveshapers::PolyAdaaShaper         polyAtanShaper;
    math::Double2                       lfPrev1 = math::Double2::Splat(0.0);
    math::Double2                       lfPrev2 = math::Double2::Splat(0.0);
    math::Double2                       hfDroopY1 = math::Double2::Splat(0.0);
    math::Double2                       hfApX1 = math::Double2::Splat(0.0);
    math::Double2                       hfApY1 = math::Double2::Splat(0.0);
    math::Double2                       atanPrev1 = math::Double2::Splat(0.0);
    math::Double2                       atanPrev2 = math::Double2::Splat(0.0);
    bool                                polyAdaaActive = true;
    double hfClipThreshold = 0.85;
    double saturationMs = 1.0;
    double polyC3 = 0.12;
    double polyC5 = 0.0;
    double driveScale = 1.0;
    double outScale = 1.0;

    // [estimate] The HF band's corner and ceiling against speed: 0.27.1's
    // 0.72, 1 and 1.35 at 7.5, 15 and 30 in/s, continued at the same ratio
    // to 3.75 in/s.
    static constexpr double SpeedFactor(TapeSpeed speed) noexcept
    {
        switch (speed)
        {
            case TapeSpeed::Ips3_75: return 0.52;
            case TapeSpeed::Ips7_5:  return 0.72;
            case TapeSpeed::Ips15:   return 1.0;
            case TapeSpeed::Ips30:   return 1.35;
        }
        return 1.0;
    }

    // [fit to the Jiles-Atherton engine, 0.32.0] The HF band's ceiling
    // against speed, over the drive's own speed term (SpeedMolDb). It
    // centres the most a treble tone plays back at, for inputs to +18 VU,
    // on that engine's: 10 kHz and the next tone the sheets give (16 kHz,
    // 12.5 kHz at 7.5 in/s; 5 and 8 kHz at 3.75) come within 1.5 dB on the
    // four higher-output formulations and 1.8 dB on all six. The spread
    // between the two tones is the engine's: its ceiling is one level for
    // the whole band, where the self-erasure pole takes more the higher
    // the tone.
    static constexpr double HfCeiling(TapeSpeed speed) noexcept
    {
        switch (speed)
        {
            case TapeSpeed::Ips3_75: return 0.358;
            case TapeSpeed::Ips7_5:  return 0.365;
            case TapeSpeed::Ips15:   return 0.346;
            case TapeSpeed::Ips30:   return 0.500;
        }
        return 0.346;
    }

    static constexpr int HostLatencySamples(int oversamplingFactor) noexcept
    {
        return (oversamplingFactor >= 1 && oversamplingFactor <= 2) ? (4 / oversamplingFactor) : 0;
    }

    int LatencySamples() const noexcept
    {
        return polyAdaaActive ? 4 : 0;
    }

    // Coefficients only; Reset() clears the state.
    void Configure(double fsOs, const FormulationSpec& spec, double bias, TapeSpeed speed,
                   int oversamplingFactor = 2) noexcept
    {
        polyAdaaActive = (oversamplingFactor <= 2);
        const waveshapers::PolyAdaaConfig cfg {
            waveshapers::PolyAdaaOrder::Cubic4,
            waveshapers::PolyAdaaQuadrature::Gauss4,
            true,
            false
        };
        hfPolyShaper.Configure(cfg);
        polyAtanShaper.Configure(cfg);
        const double speedFactor = SpeedFactor(speed);
        hfSplit.Prepare(fsOs, math::Clamp(3800.0 * speedFactor * (1.0 - 0.18 * bias), 1800.0, 8500.0));
        bpSplit1.Configure(fsOs, 950.0, 1.1);
        bpSplit2.Configure(fsOs, 2800.0, 1.2);
        hfClipThreshold = spec.hfClipThreshold * (1.0 - 0.22 * bias) * HfCeiling(speed);
        saturationMs = spec.saturationMs;
        polyC3 = spec.polyC3;
        polyC5 = spec.polyC5;
        // [fit to the Jiles-Atherton engine, 0.32.0] The level into the
        // shapers that puts 3 % THD at 1 kHz where that engine has it on
        // each formulation and at each speed (T88 and T91: within 0.4 dB),
        // undone at the output.
        driveScale = 0.2825 * math::Pow(spec.saturationMs, 0.112) * math::DecibelsToGain(-SpeedMolDb(speed));
        outScale = 1.0 / driveScale;
        // SelfErasure's pole where it rests (its f_0): the Jiles-Atherton
        // engine plays every signal through it, so without it Eco was the
        // brighter tier (1.0 dB at 10 kHz and 2.5 dB at 16 kHz at 15 in/s).
        // Its coefficient matches the analogue pole at 10 kHz and not at
        // the corner: at 30 in/s the corner is near Eco's Nyquist, where
        // matching it there would leave the audio band untouched.
        const double cornerHz = math::Clamp(spec.solCorner15IpsHz - 4500.0 * bias, 7500.0, 28000.0)
                              * SpeedMetresPerSecond(speed) / 0.381;
        const double g = math::Tan(math::kPi * math::Min(10000.0, 0.45 * fsOs) / fsOs) * cornerHz / 10000.0;
        restPole.SetPrewarped(math::Double2::Splat(g));
    }

    void Reset() noexcept
    {
        hfSplit.Reset();
        bpSplit1.Reset();
        bpSplit2.Reset();
        restPole.Reset();
        hfPolyShaper.Reset();
        polyAtanShaper.Reset();
        lfPrev1 = math::Double2::Splat(0.0);
        lfPrev2 = math::Double2::Splat(0.0);
        hfDroopY1 = math::Double2::Splat(0.0);
        hfApX1 = math::Double2::Splat(0.0);
        hfApY1 = math::Double2::Splat(0.0);
        atanPrev1 = math::Double2::Splat(0.0);
        atanPrev2 = math::Double2::Splat(0.0);
    }

    inline math::Double2 Process(math::Double2 x) noexcept
    {
#if defined(PROTOCODUSDSP_VECTOR_LANES)
        const math::Double2 diff = x - x;
        const math::Double2 zero = math::Double2::Splat(0.0);
        x = {diff.v == diff.v ? x.v : zero.v};
#else
        x = math::Double2::Of(math::IsFinite(x[0]) ? x[0] : 0.0,
                              math::IsFinite(x[1]) ? x[1] : 0.0);
#endif
        math::Double2 lf, hf;
        hfSplit.Process(x * driveScale, lf, hf);
        // [fit, as driveScale] 1.10 puts a 10 kHz tone's squash at +3 and
        // +9 VU within 1.3 dB of the self-erasure pole's at 7.5 to 30 in/s.
        const double hfThr = hfClipThreshold * 1.10;
        math::Double2 y;
        if (polyAdaaActive)
        {
            // Delay lf by exact 2 samples; compensate hfPolyShaper's Bartlett droop with a
            // 1-pole boost (r = 0.384) phase-matched back to exact 2.0-sample group delay
            // via a 1st-order allpass (a = 0.630), avoiding unclipped HF bypass at +18 VU.
            const math::Double2 lfDelayed = lfPrev2;
            lfPrev2 = lfPrev1;
            lfPrev1 = lf;
            const math::Double2 hfRaw = hfPolyShaper.ProcessPair(
                hf, [hfThr](math::Double2 v) noexcept { return SoftClipP4(v, hfThr, 0.10); });
            constexpr double r = 0.384;
            constexpr double a = 0.630;
            hfDroopY1 = math::FlushDenormal((1.0 + r) * hfRaw - r * hfDroopY1);
            const math::Double2 hfComp = math::FlushDenormal(a * (hfDroopY1 - hfApY1) + hfApX1);
            hfApX1 = hfDroopY1;
            hfApY1 = hfComp;
            y = lfDelayed + hfComp;
        }
        else
        {
            y = lf + SoftClipP4(hf, hfThr, 0.10);
        }

        math::Double2 bp1, n1;
        bpSplit1.Process(y, bp1, n1);
        y = n1 + SoftClipP4(bp1, saturationMs * 0.90, 0.06);

        math::Double2 bp2, n2;
        bpSplit2.Process(y, bp2, n2);
        y = n2 + SoftClipP4(bp2, saturationMs * 0.85, 0.08);

        const double atanThr = saturationMs * 1.15;
        math::Double2 shaped;
        if (polyAdaaActive)
        {
            const math::Double2 yDelayed = atanPrev2;
            atanPrev2 = atanPrev1;
            atanPrev1 = y;
            const math::Double2 atanResidual = polyAtanShaper.ProcessPair(
                y, [atanThr, c3 = polyC3, c5 = polyC5](math::Double2 v) noexcept {
                    return PolyAtanClip(v, atanThr, c3, c5) - v;
                });
            shaped = yDelayed + atanResidual;
        }
        else
        {
            shaped = PolyAtanClip(y, atanThr, polyC3, polyC5);
        }
        return restPole.Low(shaped * outScale);
    }
};

} // namespace protocodus::dsp::tape
