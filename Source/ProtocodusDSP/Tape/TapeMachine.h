#pragma once

// Analog magnetic tape machine: one machine for mastering (sweetening, glue,
// low-order harmonics, micro-fluctuation that is felt and not heard) and for
// degrading (audible wow and flutter, hiss, hum, hard hysteresis saturation,
// slow-speed HF loss, azimuth error, dropouts, tape stop). Five generic
// machine archetypes, four speeds, four formulations, three quality tiers,
// three stereo modes. Docs/TAPE_MODEL.md is the specification.
//
//   in --+--------------------------> dry ring -> phase twin --------------+
//   1x   sanitize, stereo encode, line gain                                |
//        input transformer, [T] pre-tilt, [T] compressor, [T] record gain  |
//   Nx   record amplifier, [T] pre-emphasis, [T] oxide grain               |
//        [T] Jiles-Atherton pair, self-erasure | allpass-split p-norm chain|
//        [T] de-emphasis, repro amplifier                                  |
//   1x   [T] loss FIR, head bump, calibration EQ, dropouts, brake          |
//        [T] transport delay and AM flutter, hiss and modulation noise     |
//        hum, crosstalk, [T] post-tilt, output gain, output transformer    |
//        stereo decode, VU, out = mix * wet + (1 - mix) * dry <------------+
//
// [T] runs only with tape in the path (Sync, Repro); Input is the
// electronics alone, and Thru bypasses everything and feeds the meters.
// Every optional stage is left out of the chain when it is off.
//
// This header holds the electronics and the orchestration and includes the
// other four: TapeSpecs.h (enums, Parameters, tables), TapeLoss.h (linear
// response), TapeHysteresis.h (magnetic nonlinearities) and TapeTransport.h
// (everything that moves).
//
// Header-only, no allocation after Prepare(), no libm calls on the audio
// path, no load-time globals, members aligned to at most 8 bytes. The object
// is about 1.46 MB (the brake's ring is 1 MB of it): allocate it on the heap.

#include "ProtocodusDSP/Control/Smoother.h"
#include "ProtocodusDSP/Filters/Biquad.h"
#include "ProtocodusDSP/Filters/OnePole.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Random.h"
#include "ProtocodusDSP/Math/Simd.h"
#include "ProtocodusDSP/Oversampling/LinearPhaseHalfband.h"
#include "ProtocodusDSP/Oversampling/PolyphaseHalfband.h"
#include "ProtocodusDSP/Tape/TapeHysteresis.h"
#include "ProtocodusDSP/Tape/TapeLoss.h"
#include "ProtocodusDSP/Tape/TapeSpecs.h"
#include "ProtocodusDSP/Tape/TapeTransport.h"

#include <array>
#include <cstdint>

namespace protocodus::dsp::tape {

using HalfBand2x = oversampling::Elliptic12Halfband2x<double>;
using AdaptiveOversampler = oversampling::AdaptivePolyphaseOversampler<double, HalfBand2x>;

// The pair the machine runs: both lanes through one filter.
using HalfBandPair2x = oversampling::Elliptic12Halfband2x<math::Double2>;
using PairOversampler = oversampling::AdaptivePolyphaseOversampler<math::Double2, HalfBandPair2x>;

// 3-band shelf-weighted parallel asymmetric harmonic exciter with linear-term cancellation.
template <typename T>
struct ParallelHarmonicExciterT
{
    detail::Section<T> subShelf;
    detail::Section<T> lowShelf;
    detail::Section<T> hfShelf;
    detail::Section<T> dcBlock;

    double threshold = 0.75;
    double asymmetry = 0.25; // [-0.5, +0.5]: 0 = odd harmonics, !=0 = adds even harmonics
    double wetGain   = 0.08;

    void Prepare(double fsOs, double subHz, double subDb,
                 double lowHz, double lowDb,
                 double hfHz,  double hfDb) noexcept
    {
        Reset();
        subShelf.c.SetLowShelf(fsOs, subHz, subDb);
        lowShelf.c.SetLowShelf(fsOs, lowHz, lowDb);
        hfShelf.c.SetHighShelf(fsOs, hfHz, hfDb);
        dcBlock.c.SetDcBlocker(fsOs, 5.0);
    }

    void Reset() noexcept
    {
        subShelf.Reset(); lowShelf.Reset(); hfShelf.Reset(); dcBlock.Reset();
    }

    void Flush() noexcept
    {
        subShelf.Flush(); lowShelf.Flush(); hfShelf.Flush(); dcBlock.Flush();
    }

    // The shaped signal's gain is wPos / (1 + pos)^2 + wNeg / (1 + neg)^2
    // with pos and neg its two half-waves over the threshold. Only one of
    // them is ever non-zero, so gain - 1 is w (1 / (1 + u)^2 - 1) =
    // -w u (u + 2) / (1 + u)^2 for that half-wave's weight w and u = |s| /
    // threshold: one division, and no cancellation at small signals.
    inline T Process(T x) noexcept
    {
        const T zero = detail::Splat<T>(0.0), one = detail::Splat<T>(1.0);
        const T s = detail::Gate(hfShelf.Process(lowShelf.Process(subShelf.Process(x))));
        const double wNeg = math::Clamp(0.5 + asymmetry, 0.0, 1.0);
        const T weight = detail::SelectGreater(s, zero, detail::Splat<T>(1.0 - wNeg), detail::Splat<T>(wNeg));
        const T u = math::Abs(s) * detail::Splat<T>(1.0 / math::Max(1.0e-4, threshold));
        const T t = one + u;
        const T gainLessOne = -(weight * u * (u + detail::Splat<T>(2.0))) / (t * t);
        const T residual = dcBlock.Process(s * gainLessOne);
        return detail::MulAdd(x, detail::Splat<T>(wetGain), residual);
    }
};

using ParallelHarmonicExciter = ParallelHarmonicExciterT<double>;

// Analytic C^infinity asymmetric stage reusing an exciter's shelf filters:
// eliminates the |s| zero-crossing cusp so high harmonics decay smoothly
// without aliasing at extreme oversampling factors.
template <typename T>
inline T ProcessAnalyticExciterNoFlush(ParallelHarmonicExciterT<T>& ex, T x) noexcept
{
    const T s = detail::Gate(ex.hfShelf.ProcessNoFlush(ex.lowShelf.ProcessNoFlush(ex.subShelf.ProcessNoFlush(x))));
    const T ax = math::Abs(s);
    const T gate = detail::Splat<T>(1.0e-12);
    const T u = detail::SelectGreater(gate, ax, detail::Splat<T>(0.0),
                                      s * detail::Splat<T>(1.0 / math::Max(1.0e-4, ex.threshold)));
    const T u2 = u * u;
    const T gainLessOne = -(u * (detail::Splat<T>(ex.asymmetry * 1.4) + u)) / (detail::Splat<T>(1.0) + u2);
    const T residual = ex.dcBlock.ProcessNoFlush(s * gainLessOne);
    return detail::MulAdd(x, detail::Splat<T>(ex.wetGain), residual);
}

template <typename T>
inline T ProcessAnalyticExciter(ParallelHarmonicExciterT<T>& ex, T x) noexcept
{
    const T y = ProcessAnalyticExciterNoFlush(ex, x);
    ex.Flush();
    return y;
}

// The record amplifier: subsonic high-pass, circuit-topology nonlinearity
// (DiscreteTransformer exciter, VintageTubeClassA triode asymmetry, or
// CleanOpAmp transparent headroom), soft clip, and ultrasonic low-pass.
template <typename T>
struct InputCircuitStageT
{
    detail::Section<T> subsonicHpf;
    detail::Section<T> ultrasonicLpf;
    detail::Section<T> tubeDcBlock;
    ParallelHarmonicExciterT<T> exciter;
    AmpTopology topology = AmpTopology::DiscreteTransformer;
    double clipThreshold = 1.35; // [estimate] soft headroom above +18 VU
    double tubeDrive = 0.55;
    double tubeAsym = 0.35;

    void Prepare(double fsOs, double bwHz = 42000.0) noexcept
    {
        subsonicHpf.Reset();
        ultrasonicLpf.Reset();
        tubeDcBlock.Reset();
        subsonicHpf.c.SetHighPass(fsOs, 12.0);
        ultrasonicLpf.c.SetLowPass(fsOs, math::Min(bwHz, fsOs * 0.44));
        tubeDcBlock.c.SetDcBlocker(fsOs, 5.0);
        exciter.Prepare(fsOs, 85.0, 2.0, 250.0, 1.0, 7500.0, 3.0);
        exciter.threshold = 0.65;
        exciter.asymmetry = 0.22;
        exciter.wetGain   = 0.06;
    }

    void SetBandwidth(double fsOs, double bwHz) noexcept
    {
        ultrasonicLpf.c.SetLowPass(fsOs, math::Min(bwHz, fsOs * 0.44));
    }

    void Reset() noexcept
    {
        subsonicHpf.Reset();
        ultrasonicLpf.Reset();
        tubeDcBlock.Reset();
        exciter.Reset();
    }

    void Flush() noexcept
    {
        subsonicHpf.Flush();
        ultrasonicLpf.Flush();
        tubeDcBlock.Flush();
        exciter.Flush();
    }

    inline T ProcessNoFlush(T x) noexcept
    {
        const double invClip = 1.0 / math::Max(1.0e-5, clipThreshold);
        T y = subsonicHpf.ProcessNoFlush(x);
        if (topology == AmpTopology::DiscreteTransformer)
        {
            y = ProcessAnalyticExciterNoFlush(exciter, y);
            y = SoftClipP4Sym(y, invClip);
        }
        else if (topology == AmpTopology::VintageTubeClassA)
        {
            // Smooth analytic C^infinity triode curve: u / sqrt(1 + u^2) stays
            // infinitely differentiable at 0 while producing strong H2 + H3 warmth.
            const T ax = math::Abs(y);
            const T gate = detail::Splat<T>(1.0e-12);
            const T invT = detail::Splat<T>(1.0 / math::Max(1.0e-4, tubeDrive));
            const T u = detail::SelectGreater(gate, ax, detail::Splat<T>(0.0), y * invT);
            const T u2 = u * u;
            const T one = detail::Splat<T>(1.0);
            const T quad = -detail::Splat<T>(0.18 * tubeAsym) * y * (u / math::Sqrt(one + u2))
                           - detail::Splat<T>(0.08) * y * (u2 / (one + u2));
            y = SoftClipP4Sym(y + tubeDcBlock.ProcessNoFlush(quad), invClip);
        }
        else // CleanOpAmp: transparent below rails, strictly symmetrical clipping
        {
            y = SoftClipP4Sym(y, invClip);
        }
        return ultrasonicLpf.ProcessNoFlush(y);
    }

    void ProcessBlockNoFlush(T* work, int count) noexcept
    {
        const double invClip = 1.0 / math::Max(1.0e-5, clipThreshold);
        if (topology == AmpTopology::DiscreteTransformer)
        {
            for (int i = 0; i < count; ++i)
            {
                T y = subsonicHpf.ProcessNoFlush(work[i]);
                y = ProcessAnalyticExciterNoFlush(exciter, y);
                y = SoftClipP4Sym(y, invClip);
                work[i] = ultrasonicLpf.ProcessNoFlush(y);
            }
        }
        else if (topology == AmpTopology::VintageTubeClassA)
        {
            const T gate = detail::Splat<T>(1.0e-12);
            const T zero = detail::Splat<T>(0.0);
            const T invT = detail::Splat<T>(1.0 / math::Max(1.0e-4, tubeDrive));
            const T one = detail::Splat<T>(1.0);
            const T g1 = detail::Splat<T>(-0.18 * tubeAsym);
            const T g2 = detail::Splat<T>(-0.08);
            for (int i = 0; i < count; ++i)
            {
                T y = subsonicHpf.ProcessNoFlush(work[i]);
                const T ax = math::Abs(y);
                const T u = detail::SelectGreater(gate, ax, zero, y * invT);
                const T u2 = u * u;
                const T quad = g1 * y * (u / math::Sqrt(one + u2))
                             + g2 * y * (u2 / (one + u2));
                y = SoftClipP4Sym(y + tubeDcBlock.ProcessNoFlush(quad), invClip);
                work[i] = ultrasonicLpf.ProcessNoFlush(y);
            }
        }
        else
        {
            for (int i = 0; i < count; ++i)
            {
                const T y = SoftClipP4Sym(subsonicHpf.ProcessNoFlush(work[i]), invClip);
                work[i] = ultrasonicLpf.ProcessNoFlush(y);
            }
        }
    }

    inline T Process(T x) noexcept
    {
        const T y = ProcessNoFlush(x);
        Flush();
        return y;
    }
};

// Repro electronics stage matching the machine's AmpTopology.
template <typename T>
struct ReproCircuitStageT
{
    ParallelHarmonicExciterT<T> exciter;
    detail::Section<T> tubeDcBlock;
    AmpTopology topology = AmpTopology::DiscreteTransformer;
    double clipThreshold = 1.45;
    double tubeDrive = 0.75;
    double tubeAsym = -0.28;

    void Prepare(double fsOs) noexcept
    {
        exciter.Prepare(fsOs, 110.0, 2.5, 240.0, 1.2, 6500.0, -1.5);
        tubeDcBlock.Reset();
        tubeDcBlock.c.SetDcBlocker(fsOs, 5.0);
    }

    void Reset() noexcept
    {
        exciter.Reset();
        tubeDcBlock.Reset();
    }

    void Flush() noexcept
    {
        exciter.Flush();
        tubeDcBlock.Flush();
    }

    inline T ProcessNoFlush(T x) noexcept
    {
        const double invClip = 1.0 / math::Max(1.0e-5, clipThreshold);
        if (topology == AmpTopology::DiscreteTransformer)
        {
            return SoftClipP4Sym(ProcessAnalyticExciterNoFlush(exciter, x), invClip);
        }
        if (topology == AmpTopology::VintageTubeClassA)
        {
            const T ax = math::Abs(x);
            const T gate = detail::Splat<T>(1.0e-12);
            const T invT = detail::Splat<T>(1.0 / math::Max(1.0e-4, tubeDrive));
            const T u = detail::SelectGreater(gate, ax, detail::Splat<T>(0.0), x * invT);
            const T u2 = u * u;
            const T one = detail::Splat<T>(1.0);
            const T quad = detail::Splat<T>(0.12 * math::Abs(tubeAsym)) * x * (u / math::Sqrt(one + u2))
                         - detail::Splat<T>(0.05) * x * (u2 / (one + u2));
            return SoftClipP4Sym(x + tubeDcBlock.ProcessNoFlush(quad), invClip);
        }
        return SoftClipP4Sym(x, invClip);
    }

    void ProcessBlockNoFlush(T* work, int count) noexcept
    {
        const double invClip = 1.0 / math::Max(1.0e-5, clipThreshold);
        if (topology == AmpTopology::DiscreteTransformer)
        {
            for (int i = 0; i < count; ++i)
                work[i] = SoftClipP4Sym(ProcessAnalyticExciterNoFlush(exciter, work[i]), invClip);
        }
        else if (topology == AmpTopology::VintageTubeClassA)
        {
            const T gate = detail::Splat<T>(1.0e-12);
            const T zero = detail::Splat<T>(0.0);
            const T invT = detail::Splat<T>(1.0 / math::Max(1.0e-4, tubeDrive));
            const T one = detail::Splat<T>(1.0);
            const T g1 = detail::Splat<T>(0.12 * math::Abs(tubeAsym));
            const T g2 = detail::Splat<T>(-0.05);
            for (int i = 0; i < count; ++i)
            {
                const T x = work[i];
                const T ax = math::Abs(x);
                const T u = detail::SelectGreater(gate, ax, zero, x * invT);
                const T u2 = u * u;
                const T quad = g1 * x * (u / math::Sqrt(one + u2))
                             + g2 * x * (u2 / (one + u2));
                work[i] = SoftClipP4Sym(x + tubeDcBlock.ProcessNoFlush(quad), invClip);
            }
        }
        else
        {
            for (int i = 0; i < count; ++i)
                work[i] = SoftClipP4Sym(work[i], invClip);
        }
    }

    inline T Process(T x) noexcept
    {
        const T y = ProcessNoFlush(x);
        Flush();
        return y;
    }
};

using InputCircuitStage = InputCircuitStageT<double>;

// Feed-forward compressor in the log domain, for the glue a hot tape gives.
// The gain computer runs every 16 samples on the peak of the 16 before
// (lanes apart in TrueStereo, the larger lane for both otherwise) and the
// gain is ramped across the next 16:
//
//   static curve (Giannoulis, Massberg, Reiss, "Digital dynamic range
//   compressor design", JAES 60(6), 2012), threshold T, ratio R, knee W:
//       2 (x - T) < -W     y = x
//       2 |x - T| <= W     y = x + (1/R - 1) (x - T + W/2)^2 / (2 W)
//       otherwise          y = T + (x - T) / R
//   c    = x - y                                   wanted reduction, dB
//   fast = one-pole of c, attack and release as set
//   slow = one-pole of fast, attack 150 ms, release 6 x the release
//   GR   = Max(fast, 0.7 slow)
//   gain = dB(makeup - GR),  makeup = half the static reduction at +6 dB VU
//
// The slow follower makes the release programme dependent: after a
// sustained passage the gain recovers on the slow time constant, after a
// transient on the fast one. Knee 12 dB, the 0.7 weight and the 150 ms slow
// attack are [estimate]s: a wide knee and a low ratio are how tape
// compresses, and the dual release follows the "auto release" of bus
// compressors.
class TapeCompressor
{
public:
    static constexpr int kControlInterval = 16;
    static constexpr double kDbPerOctave = 6.020599913279624;

    void Prepare(double fs) noexcept
    {
        interval_ = static_cast<double>(kControlInterval) / math::Max(1.0, fs);
        Configure(0.0, 5.0, 200.0, false);
        Reset();
    }

    void Configure(double compression, double attackMs, double releaseMs, bool linked) noexcept
    {
        amount_ = detail::Unit(compression);
        linked_ = linked;
        thresholdDb_ = detail::kZeroVuDbfs + CompressionThresholdVu(amount_);
        slope_ = 1.0 / CompressionRatio(amount_) - 1.0;
        attack_ = math::Exp(-interval_ / (math::Max(0.05, attackMs) * 1.0e-3));
        release_ = math::Exp(-interval_ / (math::Max(1.0, releaseMs) * 1.0e-3));
        slowAttack_ = math::Exp(-interval_ / 0.150);
        slowRelease_ = math::Exp(-interval_ / (6.0 * math::Max(1.0, releaseMs) * 1.0e-3));
        makeupTarget_ = 0.5 * Reduction(detail::kZeroVuDbfs + 6.0);
        makeupGlide_ = -math::Expm1(-interval_ / 0.025);
    }

    void Reset() noexcept
    {
        peak_ = math::Double2::Splat(0.0);
        fast_[0] = fast_[1] = slow_[0] = slow_[1] = 0.0;
        reduction_[0] = reduction_[1] = 0.0;
        makeupDb_ = makeupTarget_;
        const double rest = Gain(0.0);
        gain_ = math::Double2::Splat(rest);
        step_ = math::Double2::Splat(0.0);
        active_ = amount_ > 0.0;
    }

    // The static curve's gain reduction in dB (>= 0) at a level in dBFS.
    double Reduction(double levelDb) const noexcept
    {
        const double d = levelDb - thresholdDb_, w = kCompressionKneeDb;
        if (2.0 * d < -w)
            return 0.0;
        if (2.0 * math::Abs(d) <= w)
            return -slope_ * (d + 0.5 * w) * (d + 0.5 * w) / (2.0 * w);
        return -slope_ * d;
    }

    // False while the control is at 0 and the gain has settled at unity: the
    // stage is then left out of the chain.
    bool Active() const noexcept { return active_; }

    // The larger lane's gain reduction at the last control step, dB (>= 0).
    double GainReductionDb() const noexcept { return math::Max(reduction_[0], reduction_[1]); }

    // One control step: the peak gathered since the last one sets the gain
    // the next 16 samples ramp to.
    void Tick() noexcept
    {
        double peak[2] = { peak_[0], peak_[1] };
        peak_ = math::Double2::Splat(0.0);
        if (linked_)
            peak[0] = peak[1] = math::Max(peak[0], peak[1]);
        // The make-up follows the control on a 25 ms glide, so turning the
        // compressor up or down does not step the level.
        makeupDb_ = detail::Approach(makeupDb_, makeupTarget_, makeupGlide_);
        double aim[2];
        for (int lane = 0; lane < 2; ++lane)
        {
            const double levelDb = kDbPerOctave * math::Log2(math::Max(peak[lane], 1.0e-10));
            const double want = Reduction(levelDb);
            double fast = want + (want > fast_[lane] ? attack_ : release_) * (fast_[lane] - want);
            fast = fast < 1.0e-9 ? 0.0 : fast;
            double slow = fast + (fast > slow_[lane] ? slowAttack_ : slowRelease_) * (slow_[lane] - fast);
            slow = slow < 1.0e-9 ? 0.0 : slow;
            double reduction = math::Max(fast, 0.7 * slow);
            if (amount_ == 0.0 && reduction < 1.0e-6)
                fast = slow = reduction = 0.0;
            fast_[lane] = fast;
            slow_[lane] = slow;
            reduction_[lane] = reduction;
            aim[lane] = Gain(reduction);
        }
        const math::Double2 gap = math::Double2::Of(aim[0], aim[1]) - gain_;
        if (math::Abs(gap[0]) < 1.0e-12 && math::Abs(gap[1]) < 1.0e-12)
        {
            gain_ = math::Double2::Of(aim[0], aim[1]);
            step_ = math::Double2::Splat(0.0);
        }
        else
        {
            step_ = gap * (1.0 / kControlInterval);
        }
        active_ = amount_ > 0.0 || makeupDb_ != 0.0 || gain_[0] != 1.0 || gain_[1] != 1.0
               || step_[0] != 0.0 || step_[1] != 0.0;
    }

    void Process(math::Double2* io, int count) noexcept
    {
        for (int i = 0; i < count; ++i)
        {
            peak_ = math::Max(peak_, math::Abs(io[i]));
            gain_ += step_;
            io[i] *= gain_;
        }
    }

private:
    double Gain(double reductionDb) const noexcept
    {
        const double db = makeupDb_ - reductionDb;
        return db == 0.0 ? 1.0 : math::Exp2(db / kDbPerOctave);
    }

    double interval_ = 16.0 / 48000.0;
    double amount_ = 0.0;
    bool linked_ = false;
    bool active_ = false;
    double thresholdDb_ = -12.0;
    double slope_ = 0.0; // 1 / ratio - 1
    double attack_ = 0.0, release_ = 0.0, slowAttack_ = 0.0, slowRelease_ = 0.0;
    double makeupDb_ = 0.0;
    double makeupTarget_ = 0.0;
    double makeupGlide_ = 0.0125;
    double fast_[2] = { 0.0, 0.0 };
    double slow_[2] = { 0.0, 0.0 };
    double reduction_[2] = { 0.0, 0.0 };
    math::Double2 peak_ = math::Double2::Splat(0.0);
    math::Double2 gain_ = math::Double2::Splat(1.0);
    math::Double2 step_ = math::Double2::Splat(0.0);
};

// Pre-tape cubic oxide grain, post-tape shaped hiss, 2-band modulation noise,
// and mains hum, for both lanes, each lane with its own random streams.
// Gains glide at the control rate. A gain at zero leaves its source out,
// draws included, so with the noise off silence in gives exact zeros out.
struct TapeNoiseAndHum
{
    math::Random rngOxide[2] { math::Random { 0 }, math::Random { 0 } };
    math::Random rngHiss[2] { math::Random { 0 }, math::Random { 0 } };
    math::Random rngMod1[2] { math::Random { 0 }, math::Random { 0 } };
    math::Random rngMod2[2] { math::Random { 0 }, math::Random { 0 } };
    detail::BiquadState<math::Double2> hissShape, mod1Pre, mod2Pre, mod1Post, mod2Post;
    QuadratureOsc humOsc;

    // Targets, set from the parameters.
    double oxideGain = 0.0;
    double hissGain  = 0.0;
    double mod1Gain  = 0.0;
    double mod2Gain  = 0.0;
    double humGain   = 0.0;
    double hum2Gain  = 0.35; // [estimate] 2nd mains harmonic weight
    double hum3Gain  = 0.10; // [estimate] 3rd
    double hum4Gain  = 0.12; // [estimate] 4th mains harmonic weight

    // [estimate] The second lane's hum sits 0.35 rad behind the first, as two
    // channels' supplies and grounds do not share a phase.
    static constexpr double kLanePhaseCos = 0.9393727128473789;  // cos(0.35)
    static constexpr double kLanePhaseSin = 0.34289780745545134; // sin(0.35)

    void Prepare(double fs1x, std::uint64_t seed, double mainsHz = 60.0) noexcept
    {
        fs_ = math::Max(1.0, fs1x);
        hissShape.c.SetLowPass(fs_, 9000.0, 0.707);
        mod1Pre.c.SetBandPass(fs_, 180.0, 0.75);
        mod2Pre.c.SetBandPass(fs_, 2400.0, 0.55);
        mod1Post.c.SetLowPass(fs_, 1200.0, 0.707);
        mod2Post.c.SetLowPass(fs_, 9000.0, 0.707);
        mains_ = mainsHz;
        smooth_ = -math::Expm1(-(16.0 / fs_) / 0.025);
        Reset(seed);
    }

    // O(1). Seeds and the hum's phase are restored and the gains jump to
    // their targets, so what follows a Reset repeats.
    void Reset(std::uint64_t seed) noexcept
    {
        for (int lane = 0; lane < 2; ++lane)
        {
            // 0.27.1's seeds per channel.
            const std::uint64_t channel = static_cast<std::uint64_t>(lane + 1) * 0x9E3779B9ull;
            rngOxide[lane] = math::Random(detail::MixSeed(0x517CC1B727220A95ull ^ (channel * 11ull), seed));
            rngHiss[lane]  = math::Random(detail::MixSeed(0x9E3779B97F4A7C15ull ^ channel, seed));
            rngMod1[lane]  = math::Random(detail::MixSeed(0x85EBCA6B133111EBull ^ (channel * 3ull), seed));
            rngMod2[lane]  = math::Random(detail::MixSeed(0xC2B2AE3594D049BBull ^ (channel * 7ull), seed));
        }
        hissShape.Reset(); mod1Pre.Reset(); mod2Pre.Reset(); mod1Post.Reset(); mod2Post.Reset();
        humOsc.Prepare(fs_, mains_, 0.0);
        Snap();
    }

    // A mains change keeps the oscillator's phase.
    void SetMains(double mainsHz) noexcept
    {
        mains_ = mainsHz;
        humOsc.SetFrequency(fs_, mainsHz);
    }

    void Snap() noexcept
    {
        oxideNow_ = oxideGain;
        hissNow_ = hissGain;
        mod1Now_ = mod1Gain;
        mod2Now_ = mod2Gain;
        humNow_ = humGain;
    }

    // One control step of every gain's glide.
    void Tick() noexcept
    {
        oxideNow_ = detail::Approach(oxideNow_, oxideGain, smooth_);
        hissNow_ = detail::Approach(hissNow_, hissGain, smooth_);
        mod1Now_ = detail::Approach(mod1Now_, mod1Gain, smooth_);
        mod2Now_ = detail::Approach(mod2Now_, mod2Gain, smooth_);
        humNow_ = detail::Approach(humNow_, humGain, smooth_);
    }

    bool OxideLive() const noexcept { return oxideNow_ > 0.0; }

    inline math::Double2 NextPreTapeOxideNoise() noexcept
    {
        const double r0 = rngOxide[0].Bipolar(), r1 = rngOxide[1].Bipolar();
        return math::Double2::Of(r0 * r0 * r0, r1 * r1 * r1) * oxideNow_;
    }

    // Hiss and modulation noise, added to the frames: `lanes` is 1 for a
    // lane that sounds and 0 for one that does not, `speed` the transport's
    // (tape noise stops with the tape).
    void AddTapeNoise(math::Double2* io, int count, double speed, math::Double2 lanes) noexcept
    {
        const bool hiss = hissNow_ > 0.0;
        const bool modulation = mod1Now_ > 0.0 || mod2Now_ > 0.0;
        if (!hiss && !modulation)
            return;
        const math::Double2 scale = lanes * speed;
        for (int i = 0; i < count; ++i)
        {
            const math::Double2 audio = io[i];
            math::Double2 added = math::Double2::Splat(0.0);
            if (hiss)
                added = hissShape.Process(math::Double2::Of(rngHiss[0].Bipolar(), rngHiss[1].Bipolar())) * hissNow_;
            if (modulation)
            {
                const math::Double2 m1 = mod1Post.Process(
                    audio * mod1Pre.Process(math::Double2::Of(rngMod1[0].Bipolar(), rngMod1[1].Bipolar())));
                const math::Double2 m2 = mod2Post.Process(
                    audio * mod2Pre.Process(math::Double2::Of(rngMod2[0].Bipolar(), rngMod2[1].Bipolar())));
                added = math::MulAdd(math::MulAdd(added, m1, math::Double2::Splat(mod1Now_)),
                                     m2, math::Double2::Splat(mod2Now_));
            }
            io[i] = math::MulAdd(audio, added, scale);
        }
    }

    // Mains hum: s1 + h2 s2 + h3 s3 + h4 s4, the harmonics from the
    // fundamental's quadrature pair.
    void AddHum(math::Double2* io, int count, math::Double2 lanes) noexcept
    {
        if (!(humNow_ > 0.0))
            return;
        const math::Double2 gain = lanes * humNow_;
        for (int i = 0; i < count; ++i)
        {
            humOsc.Tick();
            const double s = humOsc.s, c = humOsc.c;
            const math::Double2 s1 = math::Double2::Of(s, s * kLanePhaseCos - c * kLanePhaseSin);
            const math::Double2 c1 = math::Double2::Of(c, c * kLanePhaseCos + s * kLanePhaseSin);
            const math::Double2 s2 = s1 * c1 * 2.0;
            const math::Double2 s3 = s1 * (3.0 - s1 * s1 * 4.0);
            const math::Double2 s4 = s2 * (c1 * c1 * 2.0 - 1.0) * 2.0;
            io[i] = math::MulAdd(io[i], gain, s1 + s2 * hum2Gain + s3 * hum3Gain + s4 * hum4Gain);
        }
    }

private:
    double fs_ = 48000.0;
    double mains_ = 60.0;
    double smooth_ = 0.0125;
    double oxideNow_ = 0.0, hissNow_ = 0.0, mod1Now_ = 0.0, mod2Now_ = 0.0, humNow_ = 0.0;
};

// Adjacent-track bleed: each lane takes the other's signal above 1.2 kHz at
// crosstalkDb. Off at -119 dB and below.
struct StereoCrosstalk
{
    detail::Section<math::Double2> hp;
    double bleedGain = 0.0;

    // Coefficients only, as EmphasisFilter::Configure; Reset() clears the state.
    void Prepare(double fs1x, double crosstalkDb = -58.0) noexcept
    {
        hp.c.SetHighPass(fs1x, 1200.0);
        bleedGain = (crosstalkDb <= -119.0) ? 0.0 : math::DecibelsToGain(crosstalkDb);
    }

    void Reset() noexcept { hp.Reset(); }

    inline math::Double2 Process(math::Double2 x) noexcept
    {
        return x + math::Swapped(hp.Process(x)) * bleedGain;
    }

    inline void Process(double& l, double& r) noexcept
    {
        if (bleedGain <= 0.0)
            return;
        const math::Double2 y = Process(math::Double2::Of(l, r));
        l = y[0];
        r = y[1];
    }
};

// One lane's share of the analog tolerance spread.
struct ChannelOffsets
{
    double gainLinear    = 1.0;
    double headBumpScale = 1.0;
    double biasDelta     = 0.0;
    double spacingDeltaM = 0.0;
};

// VU ballistics. Decibels() converts on request, so the meter costs one
// filter step a sample.
template <typename T>
struct VuMeterT
{
    detail::BiquadState<T> ballistics;
    T      level {};
    double calOffsetDb = 18.0;

    void Prepare(double fs1x, double zeroVuDbfs = detail::kZeroVuDbfs) noexcept
    {
        ballistics.Reset();
        // [spec] The VU standard (ANSI C16.5, IEC 60268-17): 99 % of a step
        // in 0.3 s, overshooting by 1 to 1.5 %. A 2nd-order low-pass at
        // 2.15 Hz, Q 0.615 gives 0.300 s and 1.24 % (until 0.31.0: 1.85 Hz,
        // Q 0.78, which reached it in 0.25 s and overshot by 7 %).
        ballistics.c.SetLowPass(fs1x, 2.15, 0.615);
        calOffsetDb = -zeroVuDbfs;
        level = T {};
    }

    void Reset() noexcept
    {
        ballistics.Reset();
        level = T {};
    }

    inline void Push(T x) noexcept
    {
        // pi / (2 * sqrt(2)) scales full-wave average rectifier to RMS for sine waves
        level = ballistics.Process(math::Abs(x) * detail::Splat<T>(1.1107207345395915));
    }

    // dB VU, floored at -122.
    double Decibels(int lane = 0) const noexcept
    {
        double value = 0.0;
        if constexpr (std::is_same_v<T, math::Double2>)
            value = level[lane];
        else
            value = (void(lane), static_cast<double>(level));
        return math::GainToDecibels(math::Max(1.0e-7, value)) + calOffsetDb;
    }
};

using VuMeter = VuMeterT<double>;

// The dry signal for `mix`, aligned with the wet path: an integer delay and,
// behind an IIR oversampler, a phase twin. An IIR half-band's delay rises
// toward the band edge (at 44.1 kHz and 4x: 8.25 samples at low frequency,
// 19.4 at 18 kHz), so an integer delay alone would comb the top octave when
// mixed. The twin is the same oversampler run around an identity, which
// gives the dry signal the wet path's small-signal phase. Behind the FIR
// oversampler the delay is an exact integer and no twin is needed.
//
// The Behavioral engine adds one more allpass to the wet path: its HF band
// split recombines to a first-order allpass at the split frequency, a half
// turn of phase across it. The twin carries the same allpass at the same
// rate while that engine runs. What is left between wet and dry is the
// phase of the machine's own filters (the record and repro amplifiers'
// corners, self-erasure, the head bump), as it is beside a real machine.
struct DryPath
{
    static constexpr int kCapacity = 1024;

    detail::LazyRing<math::Double2, kCapacity> ring;
    PairOversampler twin;
    Allpass1T<math::Double2> split;
    bool hasSplit = false;
    int delay = 0;

    // twinFactor 1 is no twin.
    void Configure(int delaySamples, int twinFactor) noexcept
    {
        delay = math::Clamp(delaySamples, 0, kCapacity - 1);
        twin.factor = twinFactor;
        twin.Reset();
        split.Reset();
    }

    // Coefficient only.
    void SetSplit(bool present, double allpassCoefficient) noexcept
    {
        if (present && !hasSplit)
            split.Reset();
        hasSplit = present;
        split.a = allpassCoefficient;
    }

    void Reset() noexcept
    {
        ring.Reset();
        ResetTwin();
    }

    void ResetTwin() noexcept
    {
        twin.Reset();
        split.Reset();
    }

    inline void Write(math::Double2 x) noexcept { ring.Write(x); }

    // The frame `delay` behind the one just written, through the twin.
    inline math::Double2 Read() noexcept
    {
        const math::Double2 x = ring.Tap(delay);
        if (hasSplit)
            return twin.ProcessSample(x, [this](math::Double2 v) noexcept { return split.Process(v); });
        return twin.ProcessSample(x, [](math::Double2 v) noexcept { return v; });
    }
};

namespace detail {

// Two lanes of gain gliding to their targets on one pole, landing exactly.
struct GainGlide
{
    math::Double2 current = math::Double2::Splat(1.0);
    math::Double2 target = math::Double2::Splat(1.0);
    double coeff = 0.0;
    bool settled = true;

    void Prepare(double fs, double timeMs) noexcept
    {
        coeff = math::Exp(-1.0 / math::Max(1.0, timeMs * 0.001 * math::Max(1.0, fs)));
    }

    void SetTarget(math::Double2 t) noexcept
    {
        if (t[0] == target[0] && t[1] == target[1])
            return;
        target = t;
        settled = false;
    }

    void Snap() noexcept
    {
        current = target;
        settled = true;
    }

    inline math::Double2 Next() noexcept
    {
        if (settled)
            return current;
        current = math::MulAdd(target, current - target, math::Double2::Splat(coeff));
        if (math::Abs(current[0] - target[0]) < 1.0e-9 && math::Abs(current[1] - target[1]) < 1.0e-9)
            Snap();
        return current;
    }
};

struct ValueGlide
{
    double current = 1.0;
    double target = 1.0;
    double coeff = 0.0;

    void Prepare(double fs, double timeMs) noexcept
    {
        coeff = math::Exp(-1.0 / math::Max(1.0, timeMs * 0.001 * math::Max(1.0, fs)));
    }

    void Snap() noexcept { current = target; }
    bool Settled() const noexcept { return current == target; }

    inline double Next() noexcept
    {
        if (current != target)
        {
            const double next = target + coeff * (current - target);
            current = math::Abs(next - target) < 1.0e-9 ? target : next;
        }
        return current;
    }
};

} // namespace detail

// Complete dual-channel analog tape machine processor.
//
// Prepare() runs at setup time. SetParameters(), Reset() and the Process
// calls are safe on the audio thread: no allocation, no locks, and Reset()
// touches a bounded amount of state whatever the sample rate.
//
// How a parameter change takes effect:
// - Levels, mix, the modulation depths, tilt, transformer drive, azimuth and
//   the noise trims glide.
// - Bias, formulation, head bump, calibration trims, crosstalk and mains
//   retune in place and keep their state.
// - The record equaliser's HF corners (speed, emphasis, coating) glide over
//   20 ms, the playback equaliser with them.
// - Everything that shapes the playback losses (speed, alignment, spacing,
//   gap, coating, azimuth aperture, age, Sync or Repro) fades in over 20 ms.
// - A change of topology (quality, engine, solver, machine, stereo mode,
//   Input against Sync or Repro) fades the output to silence in 5 ms,
//   reconfigures behind it, and fades back in. Before any audio has been
//   processed it is applied at once.
// - To or from Thru is immediate.
// Setting the same parameters again changes nothing, bit for bit.
class TapeMachine
{
public:
    static constexpr int kMaxLatencySamples = 39 + 64 + 772; // Master at 384 kHz

    // Setup thread: fills tables and resolves the quality plan.
    void Prepare(double hostSampleRate) noexcept
    {
        fs_ = math::Max(8000.0, hostSampleRate);
        prepared_ = true;

        loss_.Prepare(fs_, ResolveQualityPlan(EngineMode::Physical, QualityMode::Studio,
                                              HysteresisSolver::Auto, fs_).lossTaps);
        transport_.Prepare(fs_);
        modulator_.Prepare(fs_, transport_.LatencySamples(), TransportDelay::kCapacity);
        dropouts_.Prepare(fs_);
        brake_.Prepare(fs_);
        compressor_.Prepare(fs_);
        noise_.Prepare(fs_, 0, params_.mainsHz);
        contour_.Prepare(fs_);
        vu_.Prepare(fs_, detail::kZeroVuDbfs);
        lineGain_.Prepare(fs_, 15.0);
        recordGain_.Prepare(fs_, 15.0);
        outputGain_.Prepare(fs_, 15.0);
        mix_.Prepare(fs_, 15.0);
        glide_ = -math::Expm1(-(static_cast<double>(kControlInterval) / fs_) / 0.025);
        fadeSamples_ = math::Max(8, static_cast<int>(0.005 * fs_));
        rampTicks_ = math::Max(1, static_cast<int>(0.020 * fs_) / kControlInterval);
        tiltTailTicks_ = math::Max(1, static_cast<int>(0.050 * fs_) / kControlInterval);

        Parameters p = params_;
        thru_ = p.path == SignalPath::Thru;
        if (thru_)
            p.path = applied_.path == SignalPath::Thru ? SignalPath::Repro : applied_.path;
        hasPending_ = false;
        fadeState_ = Fade::Steady;
        fadeGain_.Snap(1.0);
        ApplyAll(p);
        pristine_ = true;
    }

    // O(1), audio-thread safe. The machine is left as Prepare() and
    // SetParameters() would leave it: state cleared, rings forgotten, noise
    // seeds and oscillator phases restored, every glide at its target, and
    // the transport running or at rest as transportRun says. A render after
    // Reset() repeats the render after Prepare() bit for bit.
    void Reset() noexcept
    {
        if (!prepared_)
            return;
        fadeState_ = Fade::Steady;
        fadeGain_.Snap(1.0);
        if (hasPending_)
        {
            hasPending_ = false;
            ApplyAll(pending_);
        }
        else
        {
            ClearState();
            SnapGlides();
        }
        pristine_ = true;
    }

    // Audio-thread safe and click-free. Every field is held to its range
    // and a NaN is replaced by its default.
    void SetParameters(const Parameters& p) noexcept
    {
        const Parameters clean = SanitizeParameters(p);
        if (prepared_ && !pristine_ && !hasPending_ && ParametersEqual(clean, params_))
            return;
        params_ = clean;
        if (!prepared_)
            return;

        Parameters next = params_;
        thru_ = next.path == SignalPath::Thru;
        if (thru_)
            next.path = hasPending_ ? pending_.path : applied_.path;

        if (pristine_)
        {
            // No audio yet: nothing to glide from, so everything lands at once.
            hasPending_ = false;
            ApplyAll(next);
            return;
        }
        if (hasPending_)
        {
            // A topology change is fading out: it takes the latest values
            // with it. Nothing is heard in Thru, so there it is applied now.
            pending_ = next;
            if (thru_)
                FinishPending();
            return;
        }
        if (!SameTopology(next))
        {
            if (thru_)
            {
                ApplyAll(next);
            }
            else
            {
                pending_ = next;
                hasPending_ = true;
                fadeState_ = Fade::Out;
                fadeGain_.Aim(0.0, math::Max(2, static_cast<int>(fadeGain_.value * fadeSamples_)));
            }
            return;
        }
        ApplyLive(next, false);
    }

    // The parameters as set, held to their ranges.
    const Parameters& GetParameters() const noexcept { return params_; }

    // A function of path, quality tier and host rate only; no continuous
    // parameter moves it. It follows SetParameters at once, ahead of the
    // 5 ms a topology change takes to be heard.
    //
    // It is the delay of the oversampler, the loss FIR and the transport.
    // The machine's own filters add their group delay on top, as a real
    // machine's do: a fraction of a sample from the amplifiers' corners and
    // the self-erasure pole, and in the Behavioral engine the HF split's
    // allpass, which holds the band below the split back by 1 / (pi f_split)
    // (84 us at 15 in/s).
    int LatencySamples() const noexcept { return LatencySamples(params_, fs_); }

    // The same figure for settings no machine holds yet: what a host is told
    // before the change is made, and what a bypass delays its dry signal by.
    static int LatencySamples(const Parameters& p, double fs) noexcept
    {
        if (p.path == SignalPath::Thru)
            return 0;
        fs = math::Max(8000.0, fs); // as Prepare holds it
        const QualityPlan plan = ResolveQualityPlan(p.engine, p.quality, p.solver, fs);
        const int oversampler = OversamplerLatency(plan);
        if (p.path == SignalPath::Input)
            return oversampler;
        return oversampler + (plan.lossTaps - 1) / 2 + TransportLatency(fs);
    }

    double VuDecibelsLeft() const noexcept { return vu_.Decibels(0); }
    double VuDecibelsRight() const noexcept { return vu_.Decibels(1); }

    // dB, >= 0: the larger lane's, the largest since the last Process call
    // began. 0 when the compressor is off.
    double GainReductionDb() const noexcept { return reductionHeld_; }

    // 1 running, 0 stopped, the ramp between.
    double TransportSpeed() const noexcept { return brake_.Speed(); }

    // Normalized transformer flux against the saturation knee (>= 0, peak held per Process call).
    double IronFlux() const noexcept { return ironFluxHeld_; }

    // Instantaneous signed fractional tape velocity deviation (delta v / v).
    double SpeedDeviation() const noexcept { return speedDev_; }

    // Dropout / chew spacing event activity in [0, 1] (peak held per Process call).
    double DropoutActivity() const noexcept { return dropoutHeld_; }

    // Last chunk magnetic field H and magnetisation M in [-1, 1] for live B-H scope telemetry.
    double HysteresisH() const noexcept { return bhH_; }
    double HysteresisM() const noexcept { return bhM_; }

    int OversamplingFactor() const noexcept { return plan_.factor; }

    // The plan in effect (a topology change replaces it once its fade-out ends).
    const QualityPlan& Plan() const noexcept { return plan_; }

    void ProcessStereo(double* left, double* right, int numSamples) noexcept
    {
        if (numSamples <= 0)
            return;
        if (thru_ || !prepared_)
        {
            ClearLiveTelemetry();
            if (prepared_)
                for (int i = 0; i < numSamples; ++i)
                    vu_.Push(math::Double2::Of(left[i], right[i]));
            return;
        }
        Run(numSamples, false,
            [=](int i) noexcept { return math::Double2::Of(left[i], right[i]); },
            [=](int i, math::Double2 y) noexcept { left[i] = y[0]; right[i] = y[1]; });
    }

    void ProcessStereo(float* left, float* right, int numSamples) noexcept
    {
        if (numSamples <= 0)
            return;
        if (thru_ || !prepared_)
        {
            ClearLiveTelemetry();
            if (prepared_)
                for (int i = 0; i < numSamples; ++i)
                    vu_.Push(math::Double2::Of(static_cast<double>(left[i]), static_cast<double>(right[i])));
            return;
        }
        Run(numSamples, false,
            [=](int i) noexcept {
                return math::Double2::Of(static_cast<double>(left[i]), static_cast<double>(right[i]));
            },
            [=](int i, math::Double2 y) noexcept {
                left[i] = detail::NarrowToFloat(y[0]);
                right[i] = detail::NarrowToFloat(y[1]);
            });
    }

    // One channel through lane 0: the second lane is fed silence and makes
    // no noise, and crosstalk, the stereo matrix and the transport's
    // differential terms are left out.
    void ProcessMono(float* samples, int numSamples) noexcept
    {
        if (numSamples <= 0)
            return;
        if (thru_ || !prepared_)
        {
            ClearLiveTelemetry();
            if (prepared_)
                for (int i = 0; i < numSamples; ++i)
                    vu_.Push(math::Double2::Of(static_cast<double>(samples[i]), 0.0));
            return;
        }
        Run(numSamples, true,
            [=](int i) noexcept { return math::Double2::Of(static_cast<double>(samples[i]), 0.0); },
            [=](int i, math::Double2 y) noexcept { samples[i] = detail::NarrowToFloat(y[0]); });
    }

private:
    static constexpr int kControlInterval = TransportModulator::kControlInterval;
    static constexpr int kMaxFactor = 8;

    // [estimate, as 0.27.1] The repro amplifier's soft ceiling.
    static constexpr double kReproClip = 1.45;

    // [estimate] Input beyond +36 dBFS is held there: nothing downstream is
    // meant to see more, and an infinity must not reach a filter.
    static constexpr double kInputLimit = 64.0;

    enum class Fade { Steady, Out, In };

    static int TransportLatency(double fs) noexcept
    {
        return static_cast<int>(math::Ceil(0.002 * fs)) + 4;
    }

    // IIR: the low-frequency group delay, rounded (5.50 at 2x, 8.25 at 4x).
    // FIR: exact.
    static int OversamplerLatency(const QualityPlan& plan) noexcept
    {
        if (plan.linearPhase)
            return oversampling::StereoFirOversampler::LatencySamples(plan.factor);
        return plan.factor >= 4 ? 8 : (plan.factor == 2 ? 6 : 0);
    }

    static bool TapeInPath(const Parameters& p) noexcept
    {
        return p.path == SignalPath::Sync || p.path == SignalPath::Repro;
    }

    bool SameTopology(const Parameters& p) const noexcept
    {
        const QualityPlan plan = ResolveQualityPlan(p.engine, p.quality, p.solver, fs_);
        return plan.engine == plan_.engine && plan.tier == plan_.tier && plan.solver == plan_.solver
            && plan.factor == plan_.factor && plan.linearPhase == plan_.linearPhase
            && p.machine == applied_.machine && p.stereo == applied_.stereo
            && TapeInPath(p) == tapeInPath_;
    }

    void FinishPending() noexcept
    {
        hasPending_ = false;
        fadeState_ = Fade::Steady;
        fadeGain_.Snap(1.0);
        ApplyAll(pending_);
    }

    // A new topology: everything rate- and structure-dependent is rebuilt,
    // the state cleared, and every glide lands on its target.
    void ApplyAll(const Parameters& p) noexcept
    {
        plan_ = ResolveQualityPlan(p.engine, p.quality, p.solver, fs_);
        machine_ = GetMachineSpec(p.machine);
        tapeInPath_ = TapeInPath(p);
        applied_ = p;

        const double fsOs = fs_ * static_cast<double>(plan_.factor);
        oversampler_.factor = plan_.linearPhase ? 1 : plan_.factor;
        recordAmp_.Prepare(fsOs, machine_.ampBandwidthHz);
        reproAmp_.Prepare(fsOs);
        transport_.SetInterpolatorTaps(plan_.transportTaps);
        modulator_.SetInterpolatorTaps(plan_.transportTaps);

        const int tapeDelay = tapeInPath_ ? (plan_.lossTaps - 1) / 2 + transport_.LatencySamples() : 0;
        if (plan_.linearPhase)
            dry_.Configure(OversamplerLatency(plan_) + tapeDelay, 1);
        else
            dry_.Configure(tapeDelay, plan_.factor);

        calDials_[0] = calDials_[1] = calDials_[2] = calDials_[3] = 5.0;
        for (int i = 0; i < 4; ++i)
            calRamps_[i].Snap(5.0);
        bump_.bumpHz[0] = bump_.bumpHz[1] = 0.0;
        // Configure, then clear, then land the glides: the order Reset()
        // leaves the machine in, so both give the same first render.
        ApplyLive(p, true);
        ClearState();
        SnapGlides();
    }

    // Targets and coefficients from the parameters, for the topology in
    // effect. Every call with the same parameters leaves every state as it
    // was. `snap` takes the playback losses at once.
    void ApplyLive(const Parameters& p, bool snap) noexcept
    {
        const bool pathChanged = p.path != applied_.path;
        applied_ = p;

        const MachineSpec& mc = machine_;
        const FormulationSpec form = GetFormulationSpec(p.formulation);
        const double fsOs = fs_ * static_cast<double>(plan_.factor);
        const double nominalSpeed = SpeedMetresPerSecond(p.speed);
        const double speed = nominalSpeed * p.varispeed;
        const bool tape = tapeInPath_;
        const bool isSync = p.path == SignalPath::Sync;
        // Component spread: TrueStereo between left and right, MidSide
        // between mid and side, none when the lanes are linked.
        const double dev = p.stereo == StereoMode::Linked ? 0.0 : p.stereoDeviation;
        for (int lane = 0; lane < 2; ++lane)
        {
            const double sign = lane == 0 ? -1.0 : 1.0;
            // [estimate, as 0.27.1] +/-0.12 dB of gain, 1.5 % of bump
            // frequency and 0.03 of bias at full deviation; 0.05 um of
            // spacing is new.
            offsets_[lane].gainLinear    = math::DecibelsToGain(sign * 0.12 * dev);
            offsets_[lane].headBumpScale = 1.0 + sign * 0.015 * dev;
            offsets_[lane].biasDelta     = sign * 0.03 * dev;
            offsets_[lane].spacingDeltaM = sign * 0.05e-6 * dev;
        }

        // Levels. inputDb is the line level into the machine, so it drives
        // the input transformer and the record amplifier; flux and the
        // calibration level form the record gain and drive the tape only.
        // linkIo takes the input and 0.65 of the drive back out [estimate,
        // as 0.27.1].
        const double driveDb = tape ? FluxDriveDb(p.flux) : 0.0;
        const double calGain = tape ? math::DecibelsToGain(-detail::kZeroVuDbfs - p.calibrationLevelDb) : 1.0;
        const double lineGain = math::DecibelsToGain(p.inputDb);
        const double linkDb = p.linkIo ? (-p.inputDb - 0.65 * driveDb) : 0.0;
        lineGain_.SetTarget(math::Double2::Of(lineGain * offsets_[0].gainLinear, lineGain * offsets_[1].gainLinear));
        recordGain_.SetTarget(math::Double2::Splat(math::DecibelsToGain(driveDb) * calGain));
        outputGain_.SetTarget(math::Double2::Splat(math::DecibelsToGain(p.outputDb + linkDb) / calGain));
        mix_.target = p.mix;

        // Iron and tilt glide at the control rate.
        const double ironDb = TransformerDriveDb(p.transformerDrive);
        if (ironDb != ironRamp_.target)
            ironRamp_.Aim(ironDb, rampTicks_);
        ConfigureIron();
        if (p.tiltDb != tiltRamp_.target)
            tiltRamp_.Aim(p.tiltDb, rampTicks_);
        if (p.tiltPivotHz != tiltPivot_)
        {
            tiltPivot_ = p.tiltPivotHz;
            tilt_.Configure(fs_, tiltRamp_.value, tiltPivot_);
        }
        if (p.tiltDb != 0.0)
            tiltLive_ = true;

        compressor_.Configure(p.compression, p.compressionAttackMs, p.compressionReleaseMs,
                              p.stereo != StereoMode::TrueStereo);

        // Electronics. Record & repro amp thresholds track calGain when tape
        // is in circuit so calibrating for hotter flux (+3..+9 dB) preserves
        // amplifier headroom and lets the oxide itself set the MOL ceiling.
        const double ampHeadroomScale = tape ? calGain : 1.0;
        recordAmp_.topology          = mc.ampTopology;
        recordAmp_.exciter.threshold = mc.recThreshold * ampHeadroomScale;
        recordAmp_.exciter.asymmetry = mc.recAsymmetry;
        recordAmp_.exciter.wetGain   = mc.recWet;
        recordAmp_.tubeDrive         = mc.recThreshold * ampHeadroomScale;
        recordAmp_.tubeAsym          = mc.recAsymmetry;
        recordAmp_.clipThreshold     = mc.recClip * ampHeadroomScale;
        recordAmp_.SetBandwidth(fsOs, mc.ampBandwidthHz);

        reproAmp_.topology           = mc.ampTopology;
        reproAmp_.exciter.threshold  = mc.reproThreshold * ampHeadroomScale;
        reproAmp_.exciter.asymmetry  = mc.reproAsymmetry;
        reproAmp_.exciter.wetGain    = mc.reproWetBase + mc.reproWetPerFlux * p.flux;
        reproAmp_.tubeDrive          = mc.reproThreshold * ampHeadroomScale;
        reproAmp_.tubeAsym           = mc.reproAsymmetry;
        reproAmp_.clipThreshold      = (mc.ampTopology == AmpTopology::CleanOpAmp ? 1.80 : kReproClip) * ampHeadroomScale;

        // Record EQ. An aligned machine has its trims at 0 dB.
        const bool hadLf = emphasis_.hasLf, hadTrim = emphasis_.hasTrim;
        emphasis_.ConfigureLf(fsOs, p.speed, p.emphasis, p.autoCal ? 5.0 : p.hfRecordTrim);
        // The HF sections glide to their corners at the control rate
        // (ControlTick), from wherever they are.
        const EmphasisHfCorners hf = EmphasisFilter::CornersFor(
            p.speed, p.emphasis, form.coatingThicknessM,
            SelfErasure::RestCornerHz(form.solCorner15IpsHz, 0.0, SpeedMetresPerSecond(p.speed)));
        if (hf != emphHfTo_)
        {
            emphHfFrom_ = EmphasisHfNow();
            emphHfTo_ = hf;
            emphHfRamp_.Snap(0.0);
            emphHfRamp_.Aim(1.0, rampTicks_);
        }
        const EmphasisSpec emphSpec = GetEmphasisSpec(p.emphasis, p.speed);
        emphMidGain_ = emphSpec.hasLf ? (emphSpec.lfZeroHz / emphSpec.lfPoleHz) : 1.0;
        emphMidInv_  = 1.0 / emphMidGain_;
        if (emphasis_.hasLf && !hadLf)
        {
            // Sections coming into circuit start clean.
            emphasis_.preLF.Reset();
            emphasis_.deLF.Reset();
        }
        if (emphasis_.hasTrim && !hadTrim)
            emphasis_.hfRecordTrim.Reset();

        // Oxide.
        const double bias0 = math::Clamp(p.bias + offsets_[0].biasDelta, -1.0, 1.0);
        const double bias1 = math::Clamp(p.bias + offsets_[1].biasDelta, -1.0, 1.0);
        hysteresis_.alpha = -kOxideDemagnetising * form.anhystereticA / form.saturationMs;
        hysteresis_.driveScale = kCalibratedOxideDriveScale * math::DecibelsToGain(-SpeedMolDb(p.speed));
        hysteresis_.solver = plan_.solver;
        hysteresis_.Configure(form, bias0, bias1);
        hysteresisDc_.c.SetDcBlocker(fsOs, 3.0);
        erasure_.Configure(fsOs, bias0, bias1, speed, form.solCorner15IpsHz, form.solSensitivity, 0.85);
        overbias_.Configure(fsOs, p.bias, form.overbiasDrop15IpsDb, p.speed);
        behavioral_.Configure(fsOs, form, p.bias, p.speed);
        // The Behavioral engine's HF split recombines to a first-order
        // allpass; the dry path takes the same one, so `mix` does not notch
        // at the split.
        dry_.SetSplit(tape && plan_.engine == EngineMode::Behavioral, behavioral_.hfSplit.ap1.a);

        // Playback losses: the machine as it is against the geometry its
        // equaliser was aligned to. autoCal realigns to the present speed,
        // tape and head; without it the alignment is the machine's repro
        // head on Flux250 at 15 in/s, and the trim dials act.
        LossGeometry g;
        const double pathGap = isSync ? mc.syncGapM : mc.reproGapM;
        const double spacing = mc.nominalSpacingM + p.headSpacingMicrons * 1.0e-6 + AgeSpacingMetres(p.age);
        g.spacingM[0] = math::Max(0.0, spacing + offsets_[0].spacingDeltaM);
        g.spacingM[1] = math::Max(0.0, spacing + offsets_[1].spacingDeltaM);
        g.coatingM = p.coatingMicrons > 0.0 ? p.coatingMicrons * 1.0e-6 : form.coatingThicknessM;
        g.gapM = p.headGapMicrons > 0.0 ? p.headGapMicrons * 1.0e-6 : pathGap;
        g.speed = speed;
        const double azimuth = p.azimuthDegrees * (math::kPi / 180.0);
        g.apertureM = mc.trackWidthM * math::Abs(math::Sin(azimuth));
        g.refSpacingM = mc.nominalSpacingM;
        if (p.autoCal)
        {
            g.refCoatingM = form.coatingThicknessM;
            g.refGapM = pathGap;
            g.refSpeed = nominalSpeed;
        }
        else
        {
            g.refCoatingM = GetFormulationSpec(TapeFormulation::Flux250).coatingThicknessM;
            g.refGapM = mc.reproGapM;
            g.refSpeed = SpeedMetresPerSecond(TapeSpeed::Ips15);
        }
        if (snap)
            loss_.Snap(g);
        else
            loss_.Retune(g);

        const double bumpHz = speed / mc.bumpWavelengthM * (isSync ? HeadBump::kSyncRatio : 1.0);
        bump_.Configure(fs_, bumpHz * offsets_[0].headBumpScale, bumpHz * offsets_[1].headBumpScale, mc);

        // Calibration trims. The path now in circuit starts clean; targets glide
        // smoothly at control rate so engaging trims never clicks at any phase.
        if (pathChanged)
            calEq_.Reset();
        const double dials[4] = { p.autoCal ? 5.0 : p.syncLfTrim, p.autoCal ? 5.0 : p.syncHfTrim,
                                  p.autoCal ? 5.0 : p.reproLfTrim, p.autoCal ? 5.0 : p.reproHfTrim };
        for (int i = 0; i < 4; ++i)
        {
            if (dials[i] != calRamps_[i].target)
                calRamps_[i].Aim(dials[i], rampTicks_);
        }
        calNeutral_ = isSync ? (dials[0] == 5.0 && dials[1] == 5.0) : (dials[2] == 5.0 && dials[3] == 5.0);
        if (!calNeutral_)
            calLive_ = true;

        // Transport.
        dropouts_.Configure(p.age, p.chew, speed);
        brake_.SetTimes(p.stopSeconds, p.startSeconds);
        brake_.SetRunning(p.transportRun);
        modulator_.Configure(mc, speed);
        TransportModulator::Settings s;
        // Slower tape flutters more [estimate: data sheets quote 1.4 to 2
        // times the figure per halving of speed].
        s.depth = WowFlutterMultiplier(p.wowFlutterDepth) * math::Sqrt(0.381 / speed);
        s.wowGain = math::Min(1.0, 1.0 - p.wowFlutterBalance);
        s.flutterGain = math::Min(1.0, 1.0 + p.wowFlutterBalance);
        s.scrape = 2.0 * p.scrapeDepth;
        s.amPeak = AmFlutterPeak(p.amFlutterDepth);
        s.azimuth = azimuth;
        s.differential = p.stereo == StereoMode::TrueStereo ? p.stereoDeviation : 0.0;
        modulator_.SetTargets(s);

        // Noise. Oxide grain enters before the hysteresis; hiss follows the
        // formulation, the machine's electronics, the track width (noise
        // power is inversely proportional to it, 3 dB a doubling: the
        // particles' noise adds in power while the signal adds in amplitude)
        // and the speed (1.5 dB per halving [estimate]).
        const double on = p.noiseEnabled ? 1.0 : 0.0;
        const double hissDb = -74.0 + p.hissDb + form.hissOffsetDb + AgeHissDb(p.age)
                            - 10.0 * math::Log10(mc.trackWidthM / 1.09e-3) + mc.electronicsNoiseDb
                            + 1.5 * math::Log2(0.381 / speed);
        // [estimate] The grain is the oxide's own and does not follow the
        // standard; the playback equaliser shapes it, as it does a tape's
        // noise. -73.0 dB keeps its A-weighted level after playback where
        // 0.31 had it on the default machine (456 at 15 in/s, NAB): that
        // was -66.9 dB under a playback equaliser that cut 10 dB at 10 kHz
        // and now lifts 2 dB there (EmphasisFilterT).
        noise_.oxideGain = on * math::DecibelsToGain(-73.0 + form.hissOffsetDb);
        noise_.hissGain  = on * math::DecibelsToGain(hissDb);
        noise_.mod1Gain  = on * math::DecibelsToGain(-34.0 + p.modulationNoiseDb);
        noise_.mod2Gain  = on * math::DecibelsToGain(-30.0 + p.modulationNoiseDb);
        noise_.humGain   = on * math::DecibelsToGain(-78.0 + p.humDb + mc.humOffsetDb);
        noise_.hum2Gain  = mc.hum2;
        noise_.hum3Gain  = mc.hum3;
        noise_.hum4Gain  = mc.hum4;
        if (p.mainsHz != mains_)
        {
            mains_ = p.mainsHz;
            noise_.SetMains(mains_);
        }

        crosstalk_.hp.c.SetHighPass(fs_, 1200.0);
        crosstalkTarget_ = p.crosstalkDb <= -119.0 ? 0.0 : math::DecibelsToGain(p.crosstalkDb);
    }

    void ConfigureIron() noexcept
    {
        inputIron_.Configure(machine_.inputIron, fs_, ironRamp_.value, plan_.ironIterations);
        outputIron_.Configure(machine_.outputIron, fs_, ironRamp_.value, plan_.ironIterations);

        if (machine_.inputIron.present && machine_.inputIron.hfSilkHz > 0.0 && machine_.inputIron.hfSilkDb != 0.0)
        {
            inputSilk_.c.SetHighShelf(fs_, machine_.inputIron.hfSilkHz, machine_.inputIron.hfSilkDb, 0.707);
            hasInputSilk_ = true;
        }
        else
        {
            hasInputSilk_ = false;
            inputSilk_.Reset();
        }

        if (machine_.outputIron.present && machine_.outputIron.hfSilkHz > 0.0 && machine_.outputIron.hfSilkDb != 0.0)
        {
            outputSilk_.c.SetHighShelf(fs_, machine_.outputIron.hfSilkHz, machine_.outputIron.hfSilkDb, 0.707);
            hasOutputSilk_ = true;
        }
        else
        {
            hasOutputSilk_ = false;
            outputSilk_.Reset();
        }
    }

    void SnapGlides() noexcept
    {
        lineGain_.Snap();
        recordGain_.Snap();
        outputGain_.Snap();
        mix_.Snap();
        ironRamp_.Snap(ironRamp_.target);
        ConfigureIron();
        tiltRamp_.Snap(tiltRamp_.target);
        tilt_.Configure(fs_, tiltRamp_.value, tiltPivot_);
        tiltLive_ = tiltRamp_.value != 0.0;
        tiltTail_ = 0;
        emphHfRamp_.Snap(1.0);
        emphasis_.ConfigureHf(fs_ * static_cast<double>(plan_.factor), emphHfTo_);
        calLive_ = !calNeutral_;
        for (int i = 0; i < 4; ++i)
        {
            calRamps_[i].Snap(calRamps_[i].target);
            calDials_[i] = calRamps_[i].value;
        }
        calEq_.Configure(fs_, calDials_[0], calDials_[1], calDials_[2], calDials_[3]);
        modulator_.Snap();
        noise_.Snap();
        crosstalk_.bleedGain = crosstalkTarget_;
        loss_.Settle();
    }

    // Bounded, whatever the sample rate: filter and solver state, the short
    // rings of the oversamplers and the loss FIR, and the write positions of
    // the long ones.
    void ClearState() noexcept
    {
        const std::uint64_t seed = applied_.seed;
        oversampler_.Reset();
        firOversampler_.Reset();
        dry_.Reset();
        recordAmp_.Reset();
        emphasis_.Reset();
        hysteresis_.Reset();
        hysteresisDc_.Reset();
        erasure_.Reset();
        overbias_.Reset();
        behavioral_.Reset();
        reproAmp_.Reset();
        inputIron_.Reset();
        outputIron_.Reset();
        inputSilk_.Reset();
        outputSilk_.Reset();
        tilt_.Reset();
        compressor_.Reset();
        loss_.Reset();
        bump_.Reset();
        calEq_.Reset();
        contour_.Reset();
        dropouts_.Reset(seed);
        brake_.Reset();
        if (!applied_.transportRun)
            brake_.Halt();
        transport_.Reset();
        modulator_.Reset(seed);
        noise_.Reset(seed);
        crosstalk_.Reset();
        vu_.Reset();
        controlPhase_ = 0;
        reductionHeld_ = 0.0;
        ClearLiveTelemetry();
        mixWasLive_ = false;
    }

    void ClearLiveTelemetry() noexcept
    {
        ironFluxHeld_ = 0.0;
        dropoutHeld_ = 0.0;
        bhH_ = 0.0;
        bhM_ = 0.0;
        speedDev_ = 0.0;
    }

    bool MixLive() const noexcept { return mix_.target != 1.0 || mix_.current != 1.0; }

    // The record equaliser's HF corners where their glide is now: each moves
    // by equal ratios, and lands on its target exactly.
    EmphasisHfCorners EmphasisHfNow() const noexcept
    {
        const double t = emphHfRamp_.value;
        if (t >= 1.0)
            return emphHfTo_;
        const auto at = [t](double from, double to) { return from * math::Pow(to / from, t); };
        return { at(emphHfFrom_.thicknessHz, emphHfTo_.thicknessHz), at(emphHfFrom_.turnoverHz, emphHfTo_.turnoverHz),
                 at(emphHfFrom_.erasureRestHz, emphHfTo_.erasureRestHz) };
    }

    // The control step, every 16 samples.
    void ControlTick(bool mono) noexcept
    {
        if (!ironRamp_.Settled())
        {
            ironRamp_.Next();
            ConfigureIron();
        }
        noise_.Tick();
        crosstalk_.bleedGain = detail::Approach(crosstalk_.bleedGain, crosstalkTarget_, glide_);
        if (!tapeInPath_)
            return;

        modulator_.SetMono(mono);
        modulator_.Tick();
        if (compressor_.Active() || applied_.compression > 0.0)
        {
            compressor_.Tick();
            reductionHeld_ = math::Max(reductionHeld_, compressor_.GainReductionDb());
        }
        if (!tiltRamp_.Settled())
        {
            tilt_.Configure(fs_, tiltRamp_.Next(), tiltPivot_);
            tiltLive_ = true;
            tiltTail_ = tiltTailTicks_;
        }
        else if (tiltLive_ && tiltRamp_.value == 0.0 && --tiltTail_ <= 0)
        {
            // At 0 dB both filters are the identity; 50 ms on, what their
            // states still hold is far below anything.
            tiltLive_ = false;
            tilt_.Reset();
        }
        if (!emphHfRamp_.Settled())
        {
            emphHfRamp_.Next();
            emphasis_.ConfigureHf(fs_ * static_cast<double>(plan_.factor), EmphasisHfNow());
        }
        bool calMoved = false;
        for (int i = 0; i < 4; ++i)
        {
            if (!calRamps_[i].Settled())
            {
                calDials_[i] = calRamps_[i].Next();
                calMoved = true;
            }
        }
        if (calMoved)
        {
            calEq_.Configure(fs_, calDials_[0], calDials_[1], calDials_[2], calDials_[3]);
            calLive_ = true;
        }
        if (calLive_ && calNeutral_ && !calMoved && calEq_.Quiet(applied_.path))
        {
            calLive_ = false;
            calEq_.Reset();
        }
    }

    template <typename Load, typename Store>
    void Run(int numSamples, bool mono, Load&& load, Store&& store) noexcept
    {
        pristine_ = false;
        reductionHeld_ = compressor_.Active() ? compressor_.GainReductionDb() : 0.0;
        ironFluxHeld_ = 0.0;
        dropoutHeld_ = 0.0;
        int done = 0;
        while (done < numSamples)
        {
            int count = math::Min(numSamples - done, kControlInterval - controlPhase_);
            if (fadeState_ == Fade::Out)
                count = math::Min(count, math::Max(1, fadeGain_.remaining));
            if (controlPhase_ == 0)
                ControlTick(mono);

            math::Double2 frames[kControlInterval];
            for (int i = 0; i < count; ++i)
                frames[i] = load(done + i);
            ProcessChunk(frames, count, mono);
            for (int i = 0; i < count; ++i)
                store(done + i, frames[i]);

            done += count;
            controlPhase_ = (controlPhase_ + count) & (kControlInterval - 1);
            if (fadeState_ == Fade::Out && fadeGain_.Settled())
            {
                // Silent now: the new topology comes in behind the fade.
                hasPending_ = false;
                ApplyAll(pending_);
                fadeState_ = Fade::In;
                fadeGain_.Aim(1.0, fadeSamples_);
            }
            else if (fadeState_ == Fade::In && fadeGain_.Settled())
            {
                fadeState_ = Fade::Steady;
            }
        }
    }

    // `frames` holds the input lanes on entry and the output on return.
    void ProcessChunk(math::Double2* frames, int count, bool mono) noexcept
    {
        const bool tape = tapeInPath_;
        const bool matrix = applied_.stereo == StereoMode::MidSide && !mono;
        const math::Double2 lanes = math::Double2::Of(1.0, mono ? 0.0 : 1.0);

        // Dry path: always written, read only while it is mixed in.
        math::Double2 dry[kControlInterval] {};
        const bool mixing = MixLive();
        if (mixWasLive_ && !mixing)
            dry_.ResetTwin();
        mixWasLive_ = mixing;

        // Sanitise, stereo encode, line gain.
        for (int i = 0; i < count; ++i)
        {
            math::Double2 x = math::Clamp(detail::Gate(frames[i]), -kInputLimit, kInputLimit);
            dry_.Write(x);
            if (mixing)
                dry[i] = dry_.Read();
            if (matrix)
                x = math::Double2::Of(0.5 * (x[0] + x[1]), 0.5 * (x[0] - x[1]));
            frames[i] = x * lineGain_.Next();
        }

        if (inputIron_.Present())
        {
            inputIron_.ProcessBlock(frames, count, ironFluxHeld_);
            if (hasInputSilk_)
                for (int i = 0; i < count; ++i)
                    frames[i] = inputSilk_.Process(frames[i]);
        }

        if (tape)
        {
            if (tiltLive_)
                for (int i = 0; i < count; ++i)
                    frames[i] = tilt_.pre.Process(frames[i]);
            if (compressor_.Active())
                compressor_.Process(frames, count);
            for (int i = 0; i < count; ++i)
                frames[i] *= recordGain_.Next();
        }

        const math::Double2 tapeDriveSample = frames[count - 1];
        Oversampled(frames, count, tape);

        if (tape)
        {
            if (plan_.engine == EngineMode::Physical)
            {
                bhH_ = hysteresis_.FieldNormalized();
                bhM_ = hysteresis_.MagnetizationNormalized();
            }
            else
            {
                const math::Double2 tapeOutSample = frames[count - 1];
                bhH_ = math::Tanh(0.5 * (tapeDriveSample[0] + tapeDriveSample[1]) * 1.5);
                bhM_ = math::Tanh(0.5 * (tapeOutSample[0] + tapeOutSample[1]) * 1.5);
            }
            loss_.Process(frames, count);
            for (int i = 0; i < count; ++i)
                frames[i] = bump_.Process(frames[i]);
            if (plan_.engine == EngineMode::Behavioral)
                for (int i = 0; i < count; ++i)
                    frames[i] = contour_.Process(frames[i]);
            if (calLive_)
                for (int i = 0; i < count; ++i)
                    frames[i] = calEq_.Process(frames[i], applied_.path);
            if (dropouts_.Active())
                dropouts_.Process(frames, count);
            dropoutHeld_ = math::Max(dropoutHeld_, dropouts_.Activity());
            if (brake_.Engaged())
                brake_.Process(frames, count);
            Transport(frames, count);
            speedDev_ = modulator_.SpeedDeviation();
            noise_.AddTapeNoise(frames, count, brake_.Speed(), lanes);
        }
        else
        {
            bhH_ = 0.0;
            bhM_ = 0.0;
            speedDev_ = 0.0;
            dropoutHeld_ = 0.0;
        }

        // Hum enters at the repro and line amplifier, after the tape.
        noise_.AddHum(frames, count, lanes);
        if (!mono && crosstalk_.bleedGain > 0.0)
            for (int i = 0; i < count; ++i)
                frames[i] = crosstalk_.Process(frames[i]);
        if (tape && tiltLive_)
            for (int i = 0; i < count; ++i)
                frames[i] = tilt_.post.Process(frames[i]);

        // Output gain, output transformer, stereo decode, meters, mix.
        const bool iron = outputIron_.Present();
        const bool fading = fadeState_ != Fade::Steady;
        if (iron)
        {
            for (int i = 0; i < count; ++i)
                frames[i] *= outputGain_.Next();
            outputIron_.ProcessBlock(frames, count, ironFluxHeld_);
            if (hasOutputSilk_)
                for (int i = 0; i < count; ++i)
                    frames[i] = outputSilk_.Process(frames[i]);
            for (int i = 0; i < count; ++i)
            {
                math::Double2 y = frames[i];
                if (matrix)
                    y = math::Double2::Of(y[0] + y[1], y[0] - y[1]);
                vu_.Push(y);
                if (mixing)
                    y = math::MulAdd(dry[i], math::Double2::Splat(mix_.Next()), y - dry[i]);
                if (fading)
                    y *= fadeGain_.Next();
                // Under 1e-20 the output is zero, as a float's would be.
                frames[i] = math::FlushTiny(y, 1.0e-20);
            }
        }
        else
        {
            for (int i = 0; i < count; ++i)
            {
                math::Double2 y = frames[i] * outputGain_.Next();
                if (matrix)
                    y = math::Double2::Of(y[0] + y[1], y[0] - y[1]);
                vu_.Push(y);
                if (mixing)
                    y = math::MulAdd(dry[i], math::Double2::Splat(mix_.Next()), y - dry[i]);
                if (fading)
                    y *= fadeGain_.Next();
                // Under 1e-20 the output is zero, as a float's would be.
                frames[i] = math::FlushTiny(y, 1.0e-20);
            }
        }
        ironFluxHeld_ = math::Max(ironFluxHeld_, outputIron_.FluxMagnitude());
    }

    // The oversampled block: record amplifier, record EQ, the saturation
    // engine, de-emphasis, repro amplifier.
    void Oversampled(math::Double2* frames, int count, bool tape) noexcept
    {
        const int factor = plan_.factor;
        const int total = count * factor;
        math::Double2 high[kControlInterval * kMaxFactor];
        math::Double2* work = factor == 1 ? frames : high;

        if (factor > 1)
        {
            if (plan_.linearPhase)
            {
                firOversampler_.UpsampleBlock(frames, high, count, factor);
            }
            else if (factor == 2)
            {
                oversampler_.stage1.UpsampleBlock(frames, high, count);
            }
            else
            {
                math::Double2 mid[kControlInterval * 2];
                oversampler_.stage1.UpsampleBlock(frames, mid, count);
                oversampler_.stage2.UpsampleBlock(mid, high, 2 * count);
            }
        }

        if (!tape)
        {
            recordAmp_.ProcessBlockNoFlush(work, total);
            reproAmp_.ProcessBlockNoFlush(work, total);
            recordAmp_.Flush();
            reproAmp_.Flush();
        }
        else
        {
            const bool lf = emphasis_.hasLf;
            const bool trim = emphasis_.hasTrim;
            const bool grain = noise_.OxideLive();
            const bool physical = plan_.engine == EngineMode::Physical;
            const math::Double2 midGain = math::Double2::Splat(emphMidGain_);
            const math::Double2 midInv  = math::Double2::Splat(emphMidInv_);

            recordAmp_.ProcessBlockNoFlush(work, total);
            recordAmp_.Flush();

            if (physical)
            {
                for (int i = 0; i < total; ++i)
                {
                    math::Double2 y = work[i];
                    if (lf)
                        y = emphasis_.preLF.ProcessNoFlush(y) * midGain;
                    y = emphasis_.eraseMakeUp.ProcessNoFlush(emphasis_.preHF.ProcessNoFlush(y));
                    if (trim)
                        y = emphasis_.hfRecordTrim.ProcessNoFlush(y);
                    if (grain)
                        y += noise_.NextPreTapeOxideNoise();
                    y = detail::Gate(y);

                    math::Double2 z = hysteresisDc_.ProcessNoFlush(hysteresis_.Process(y)) * hysteresis_.outScale;
                    z = erasure_.Process(y, z);
                    z = overbias_.ProcessNoFlush(z);

                    z = emphasis_.deHF.ProcessNoFlush(z);
                    if (lf)
                        z = emphasis_.deLF.ProcessNoFlush(z * midInv);
                    work[i] = z;
                }
                hysteresisDc_.Flush();
                overbias_.Flush();
            }
            else
            {
                for (int i = 0; i < total; ++i)
                {
                    math::Double2 y = work[i];
                    if (lf)
                        y = emphasis_.preLF.ProcessNoFlush(y) * midGain;
                    y = emphasis_.eraseMakeUp.ProcessNoFlush(emphasis_.preHF.ProcessNoFlush(y));
                    if (trim)
                        y = emphasis_.hfRecordTrim.ProcessNoFlush(y);
                    if (grain)
                        y += noise_.NextPreTapeOxideNoise();
                    y = detail::Gate(y);

                    math::Double2 z = behavioral_.Process(y);
                    z = overbias_.ProcessNoFlush(z);

                    z = emphasis_.deHF.ProcessNoFlush(z);
                    if (lf)
                        z = emphasis_.deLF.ProcessNoFlush(z * midInv);
                    work[i] = z;
                }
                overbias_.Flush();
            }
            emphasis_.preHF.Flush();
            emphasis_.eraseMakeUp.Flush();
            emphasis_.deHF.Flush();
            if (lf)
            {
                emphasis_.preLF.Flush();
                emphasis_.deLF.Flush();
            }
            if (trim)
                emphasis_.hfRecordTrim.Flush();

            reproAmp_.ProcessBlockNoFlush(work, total);
            reproAmp_.Flush();
        }

        if (factor > 1)
        {
            if (plan_.linearPhase)
            {
                firOversampler_.DownsampleBlock(high, frames, count, factor);
            }
            else if (factor == 2)
            {
                oversampler_.stage1.DownsampleBlock(high, frames, count);
            }
            else
            {
                math::Double2 mid[kControlInterval * 2];
                oversampler_.stage2.DownsampleBlock(high, mid, 2 * count);
                oversampler_.stage1.DownsampleBlock(mid, frames, count);
            }
        }
    }

    // Transport delay with AM flutter: an integer tap while nothing moves.
    void Transport(math::Double2* frames, int count) noexcept
    {
        if (modulator_.Still())
        {
            for (int i = 0; i < count; ++i)
                frames[i] = transport_.ProcessInteger(frames[i]);
            return;
        }
        const bool scrape = modulator_.ScrapeLive();
        for (int i = 0; i < count; ++i)
        {
            modulator_.Advance();
            math::Double2 delay = modulator_.Delay();
            if (scrape)
                delay += modulator_.NextScrape();
            frames[i] = transport_.Process(frames[i] * modulator_.AmGain(), delay);
        }
    }

    double fs_ = 48000.0;
    bool prepared_ = false;
    bool pristine_ = true;   // no audio since Prepare() or Reset()
    bool thru_ = false;
    bool tapeInPath_ = true;
    bool hasPending_ = false;
    Parameters params_ {};   // as set
    Parameters applied_ {};  // in effect; its path is never Thru
    Parameters pending_ {};  // waiting behind a topology fade
    QualityPlan plan_ = ResolveQualityPlan(EngineMode::Physical, QualityMode::Studio, HysteresisSolver::Auto, 48000.0);
    MachineSpec machine_ = GetMachineSpec(MachineModel::Swiss24);
    ChannelOffsets offsets_[2];

    Fade fadeState_ = Fade::Steady;
    control::LinearRamp fadeGain_ { 1.0, 1.0, 0.0, 0 };
    int fadeSamples_ = 240;
    int rampTicks_ = 60;
    int tiltTailTicks_ = 150;
    int controlPhase_ = 0;
    double glide_ = 0.0125;  // the control-rate one-pole of the small gains

    // 1x, before the tape.
    detail::GainGlide lineGain_, recordGain_, outputGain_;
    detail::ValueGlide mix_;
    IronPair inputIron_, outputIron_;
    detail::BiquadState<math::Double2> inputSilk_, outputSilk_;
    bool hasInputSilk_ = false, hasOutputSilk_ = false;
    control::LinearRamp ironRamp_;
    TiltPair tilt_;
    control::LinearRamp tiltRamp_;
    control::LinearRamp emphHfRamp_ { 1.0, 1.0, 0.0, 0 };
    EmphasisHfCorners emphHfFrom_ {}, emphHfTo_ {};
    double tiltPivot_ = 800.0;
    bool tiltLive_ = false;
    int tiltTail_ = 0;
    TapeCompressor compressor_;
    double reductionHeld_ = 0.0;
    double ironFluxHeld_ = 0.0;
    double dropoutHeld_ = 0.0;
    double bhH_ = 0.0;
    double bhM_ = 0.0;
    double speedDev_ = 0.0;

    // Nx.
    PairOversampler oversampler_;
    oversampling::StereoFirOversampler firOversampler_;
    InputCircuitStageT<math::Double2> recordAmp_;
    EmphasisFilterT<math::Double2> emphasis_;
    double emphMidGain_ = 1.0, emphMidInv_ = 1.0;
    HysteresisPair hysteresis_;
    detail::Section<math::Double2> hysteresisDc_;
    SelfErasure erasure_;
    OverbiasShelf overbias_;
    BehavioralSaturator behavioral_;
    ReproCircuitStageT<math::Double2> reproAmp_;

    // 1x, after the tape.
    LossFir loss_;
    HeadBump bump_;
    DualContourMorphT<math::Double2> contour_;
    CalibrationEqT<math::Double2> calEq_;
    control::LinearRamp calRamps_[4];
    double calDials_[4] = { 5.0, 5.0, 5.0, 5.0 };
    bool calNeutral_ = true;
    bool calLive_ = false;
    Dropouts dropouts_;
    TransportModulator modulator_;
    TapeNoiseAndHum noise_;
    double mains_ = 60.0;
    StereoCrosstalk crosstalk_;
    double crosstalkTarget_ = 0.0;
    VuMeterT<math::Double2> vu_;
    bool mixWasLive_ = false;

    // The large members last: the dry ring, the transport's rings and sinc
    // tables, the brake's rings.
    DryPath dry_;
    TransportDelay transport_;
    TapeBrake brake_;
};

} // namespace protocodus::dsp::tape
