#pragma once

// The tape machine's linear frequency response: the record pre-emphasis and
// its exact reciprocal, the calibration trims, the pre/post tilt pair, the
// playback losses (Wallace's spacing, thickness and gap factors with the
// azimuth aperture, realised as a zero-phase FIR whose retune is an exact
// crossfade), the head bump, and the Behavioral engine's level contour.
//
// Stages whose two lanes share coefficients are templates on the sample
// type: double is the single channel 0.27.1 exposed (EmphasisFilter,
// CalibrationEq, DualContourMorph, EnvelopeFollower keep those names), and
// math::Double2 is the pair the machine runs. The envelope follower lives
// here, below TapeHysteresis.h, because both headers need it.
//
// Sources: Wallace, "The reproduction of magnetically recorded signals",
// Bell Syst. Tech. J. 30 (1951), for the spacing and thickness losses;
// Westmijze, "Studies on magnetic recording", Philips Res. Rep. 8 (1953), for
// the gap function; Zavalishin, "The Art of VA Filter Design", for the
// trapezoidal one-pole.

#include "ProtocodusDSP/Control/Smoother.h"
#include "ProtocodusDSP/Filters/Biquad.h"
#include "ProtocodusDSP/Filters/OnePole.h"
#include "ProtocodusDSP/Math/Simd.h"
#include "ProtocodusDSP/Tape/TapeSpecs.h"

#include <type_traits>

namespace protocodus::dsp::tape {

// Tape's frequency, Q and shelf-slope controls on the shared section.
struct Biquad : filters::Biquad
{
    void Reset() noexcept { Clear(); }

    void SetPeakingEq(double fs, double freq, double q, double gainDb) noexcept
    {
        const double a = math::DecibelsToGain(gainDb * 0.5);
        SetCoefficients(filters::DesignPeakFromAmplitude(math::Clamp(freq, 5.0, fs * 0.45),
                                                         math::Max(0.05, q), a, fs));
    }

    void SetLowPass(double fs, double freq, double q) noexcept
    {
        Configure(filters::Shape::LowPass, fs, freq, math::Max(0.1, q), 0.0);
    }

    void SetBandPass(double fs, double freq, double q) noexcept
    {
        Configure(filters::Shape::BandPass, fs, freq, math::Max(0.1, q), 0.0);
    }

    void SetLowShelf(double fs, double freq, double gainDb, double slope = 0.707) noexcept
    {
        SetShelf(filters::Shape::LowShelf, fs, freq, gainDb, slope);
    }

    void SetHighShelf(double fs, double freq, double gainDb, double slope = 0.707) noexcept
    {
        SetShelf(filters::Shape::HighShelf, fs, freq, gainDb, slope);
    }

private:
    void Configure(filters::Shape shape, double fs, double freq, double q, double gainDb) noexcept
    {
        SetCoefficients(filters::Design(shape, math::Clamp(freq, 5.0, fs * 0.45), q, gainDb, fs));
    }

    void SetShelf(filters::Shape shape, double fs, double freq, double gainDb, double slope) noexcept
    {
        if (!(fs > 0.0) || !math::IsFinite(fs) || !(freq == freq) || !math::IsFinite(gainDb))
        {
            SetCoefficients({});
            return;
        }
        const double a = math::DecibelsToGain(gainDb * 0.5);
        if (!math::IsFinite(a) || !(a > 0.0))
        {
            SetCoefficients({});
            return;
        }
        slope = math::Max(slope, 0.1);
        // Bound extreme slope > 1 + high gain to a physically damped shelf (Q <= 5.0)
        // instead of letting a negative/tiny radicand produce NaN or an undamped resonator.
        constexpr double kMaxShelfQ = 5.0;
        constexpr double kMinRadicand = 1.0 / (kMaxShelfQ * kMaxShelfQ);
        const double radicand = (a + 1.0 / a) * (1.0 / slope - 1.0) + 2.0;
        const double q = 1.0 / math::Sqrt(math::Max(radicand, kMinRadicand));
        const double hi = fs * 0.45;
        const double lo = math::Min(0.05, hi);
        SetCoefficients(filters::DesignShelfFromAmplitude(shape, math::Clamp(freq, lo, hi), q, a, fs));
    }
};

namespace detail {

using math::Double2;

template <typename T>
inline T Splat(double x) noexcept
{
    if constexpr (std::is_same_v<T, Double2>)
        return Double2::Splat(x);
    else
        return static_cast<T>(x);
}

// The scalar forms of Simd.h's MulAdd and MulSub, so one template serves a
// double and a Double2.
using math::MulAdd;
using math::MulSub;
inline double MulAdd(double addend, double a, double b) noexcept { return addend + a * b; }
inline double MulSub(double minuend, double a, double b) noexcept { return minuend - a * b; }

inline double SelectGreater(double a, double b, double ifTrue, double ifFalse) noexcept
{
    return a > b ? ifTrue : ifFalse;
}
inline Double2 SelectGreater(Double2 a, Double2 b, Double2 ifTrue, Double2 ifFalse) noexcept
{
    return math::SelectGreater(a, b, ifTrue, ifFalse);
}

// The pair's form of FlushDenormal(double) in TapeSpecs.h. It also zeroes a
// NaN, which the scalar keeps.
inline Double2 FlushDenormal(Double2 x) noexcept { return math::FlushTiny(x, kDenormalFloor); }

// The signal gate in front of every power chain: below 1e-30 (-600 dB) a
// sample is zero, and so is a NaN. A decaying tail then reaches exact zero
// long before x^4 or x^3 could leave the normal range and raise underflow.
constexpr double kSignalFloor = 1.0e-30;
inline double Gate(double x) noexcept { return math::FlushTiny(x, kSignalFloor); }
inline Double2 Gate(Double2 x) noexcept { return math::FlushTiny(x, kSignalFloor); }

// filters::OnePoleSection's coefficients and designs (c), with its state as
// a T: one channel, or two lanes sharing the coefficients.
template <typename T>
struct Section
{
    filters::OnePoleSection c;
    T z1 {};

    void Reset() noexcept { z1 = T {}; }

    T Process(T x) noexcept
    {
        const T y = MulAdd(z1, Splat<T>(c.b0), x);
        z1 = math::FlushDenormal(MulSub(Splat<T>(c.b1) * x, Splat<T>(c.a1), y));
        return y;
    }

    inline T ProcessNoFlush(T x) noexcept
    {
        const T y = MulAdd(z1, Splat<T>(c.b0), x);
        z1 = MulSub(Splat<T>(c.b1) * x, Splat<T>(c.a1), y);
        return y;
    }

    void Flush() noexcept
    {
        z1 = math::FlushDenormal(z1);
    }
};

// tape::Biquad's coefficients and designs (c), with its state as a T.
template <typename T>
struct BiquadState
{
    Biquad c;
    T z1 {};
    T z2 {};

    void Reset() noexcept
    {
        z1 = T {};
        z2 = T {};
    }

    T Process(T x) noexcept
    {
        const T y = MulAdd(z1, Splat<T>(c.b0), x);
        z1 = math::FlushDenormal(MulSub(MulAdd(z2, Splat<T>(c.b1), x), Splat<T>(c.a1), y));
        z2 = math::FlushDenormal(MulSub(Splat<T>(c.b2) * x, Splat<T>(c.a2), y));
        return y;
    }

    inline T ProcessNoFlush(T x) noexcept
    {
        const T y = MulAdd(z1, Splat<T>(c.b0), x);
        z1 = MulSub(MulAdd(z2, Splat<T>(c.b1), x), Splat<T>(c.a1), y);
        z2 = MulSub(Splat<T>(c.b2) * x, Splat<T>(c.a2), y);
        return y;
    }

    void Flush() noexcept
    {
        z1 = math::FlushDenormal(z1);
        z2 = math::FlushDenormal(z2);
    }
};

inline bool BothBelow(double x, double limit) noexcept { return math::Abs(x) < limit; }
inline bool BothBelow(Double2 x, double limit) noexcept
{
    return math::Abs(x[0]) < limit && math::Abs(x[1]) < limit;
}

} // namespace detail

// Peak follower with separate attack and release.
template <typename T>
struct EnvelopeFollowerT
{
    T      env {};
    double attackCoeff  = 0.0;
    double releaseCoeff = 0.0;

    void Prepare(double fs, double attackMs, double releaseMs) noexcept
    {
        attackCoeff  = math::Exp(-1.0 / math::Max(1.0, attackMs  * 0.001 * fs));
        releaseCoeff = math::Exp(-1.0 / math::Max(1.0, releaseMs * 0.001 * fs));
        env = T {};
    }

    void Reset() noexcept { env = T {}; }

    inline T Process(T x) noexcept
    {
        const T ax = math::Abs(x);
        const T c = detail::SelectGreater(ax, env, detail::Splat<T>(attackCoeff), detail::Splat<T>(releaseCoeff));
        env = detail::FlushDenormal(ax + c * (env - ax));
        return env;
    }
};

using EnvelopeFollower = EnvelopeFollowerT<double>;

// The three corners of the record equaliser's HF sections: the coating's
// thickness loss, the standard's turnover and the self-erasure pole at rest.
struct EmphasisHfCorners
{
    double thicknessHz = 0.0, turnoverHz = 0.0, erasureRestHz = 0.0;

    bool operator==(const EmphasisHfCorners& o) const noexcept
    {
        return thicknessHz == o.thicknessHz && turnoverHz == o.turnoverHz && erasureRestHz == o.erasureRestHz;
    }
    bool operator!=(const EmphasisHfCorners& o) const noexcept { return !(*this == o); }
};

// The record equaliser and the playback equaliser, from GetEmphasisSpec's
// time constants: NAB, IEC1 and IEC2 at four speeds.
//
// A standard fixes the flux on the tape for a flat input: flat to its
// turnover f_std and falling above it. The flux a coating leaves is its
// magnetisation less the thickness loss, which Wallace's (1 - e^-kd) / kd is
// within 1 dB of a pole at f_T = v / (2 pi d). So the magnetisation an
// aligned machine asks of the oxide, and the drive it gives it, is
//
//   E(f) = (1 + j f / f_T) / (1 + j f / f_std)        preHF
//
// and what plays back from that magnetisation is 1 / E, deHF: the two
// cancel, and between them the oxide works at the level the standard and
// the coating put it at. At 15 in/s on a 14 um coating f_T is 4.3 kHz and
// NAB's f_std 3.2 kHz, so the oxide is driven 2.2 dB less at 10 kHz than at
// 1 kHz; at 7.5 in/s f_T halves and it is driven 2.7 dB more, which is why
// the slow speeds run out of treble first. Until 0.32.0 the zero sat at the
// standard's own turnover with a pole at 38 kHz, 10.4 dB more at 10 kHz at
// 15 in/s, and the treble saturated about 4 dB early against the tape
// makers' sheets (T91).
//
// eraseMakeUp is the rest of the record equaliser: it makes up what the
// oxide's self-erasure takes at rest (SelfErasure's pole at f_se), so an
// aligned machine plays back flat. [estimate, bounded by a spec] It makes up
// 9.5 dB at most, a pole at kEraseMakeUpRatio f_se (or 0.42 of the
// oversampled rate where that is lower): that leaves 7.5 in/s 1.0 dB down at
// 16 kHz and 15 in/s 0.3 dB. Until 0.33.0 the pole stood an octave above
// f_se (2.1 and 0.7 dB), which with its electronics left Classic60s outside
// the +/-2 dB to 15 kHz at 7.5 in/s Ampex specified for the AG-440B (T92);
// at 2.5 it would sit on that limit. Nothing on playback undoes it; the
// oxide does.
template <typename T>
struct EmphasisFilterT
{
    static constexpr double kEraseMakeUpRatio = 3.0;

    detail::Section<T>     preLF, preHF, eraseMakeUp, deLF, deHF;
    detail::BiquadState<T> hfRecordTrim;
    bool                   hasLf   = false; // the 3180 us section is in circuit
    bool                   hasTrim = false; // the HF record trim is off 0 dB

    static EmphasisHfCorners CornersFor(TapeSpeed speed, EmphasisStandard std, double coatingThicknessM,
                                double erasureRestHz) noexcept
    {
        return { ThicknessCornerHz(speed, coatingThicknessM), GetEmphasisSpec(std, speed).hfTurnoverHz, erasureRestHz };
    }

    // Coefficients only: the filters keep their state, so a change while
    // playing does not click. Reset() clears it.
    void Configure(double fsOs, TapeSpeed speed, EmphasisStandard std, double hfRecordDial,
                   double coatingThicknessM, double erasureRestHz) noexcept
    {
        ConfigureLf(fsOs, speed, std, hfRecordDial);
        ConfigureHf(fsOs, CornersFor(speed, std, coatingThicknessM, erasureRestHz));
    }

    // The 3180 us section and the HF record trim.
    void ConfigureLf(double fsOs, TapeSpeed speed, EmphasisStandard std, double hfRecordDial) noexcept
    {
        // [estimate] +/-4 dB HF record EQ calibration trim around 6.5 kHz
        const double recGainDb = (hfRecordDial - 5.0) * 0.8;
        hfRecordTrim.c.SetHighShelf(fsOs, 6500.0, recGainDb, 0.707);
        hasTrim = recGainDb != 0.0;

        const EmphasisSpec spec = GetEmphasisSpec(std, speed);
        hasLf = spec.hasLf;
        if (spec.hasLf)
            preLF.c.SetPreEmphasisPoleZero(fsOs, spec.lfZeroHz, spec.lfPoleHz);
        else
            preLF.c.SetUnity();
        deLF.c.SetReciprocalOf(preLF.c);
    }

    // preHF, its reciprocal and the make-up. A step of these corners under
    // signal is heard: the sections between preHF and deHF delay the tape,
    // so for that long the two do not cancel. The machine glides them.
    void ConfigureHf(double fsOs, const EmphasisHfCorners& hf) noexcept
    {
        preHF.c.SetPreEmphasisPoleZero(fsOs, hf.thicknessHz, hf.turnoverHz);
        // Warped inside the audio band: at the corners' geometric mean, 36 kHz
        // at 15 in/s, the section was 0.3 dB off its analog form at 20 kHz at 4x.
        const double makeUpHz = math::Min(kEraseMakeUpRatio * hf.erasureRestHz, 0.42 * fsOs);
        eraseMakeUp.c.SetPreEmphasisPoleZero(fsOs, hf.erasureRestHz, makeUpHz,
                                             math::Min(math::Sqrt(hf.erasureRestHz * makeUpHz), 14000.0));
        deHF.c.SetReciprocalOf(preHF.c);
    }

    void Reset() noexcept
    {
        preLF.Reset(); preHF.Reset(); eraseMakeUp.Reset(); deLF.Reset(); deHF.Reset(); hfRecordTrim.Reset();
    }

    // The pole that stands for the thickness loss of a coating d thick.
    static double ThicknessCornerHz(TapeSpeed speed, double coatingThicknessM) noexcept
    {
        return SpeedMetresPerSecond(speed) / (math::kTwoPi * coatingThicknessM);
    }

    inline T ProcessPre(T x) noexcept
    {
        return hfRecordTrim.Process(eraseMakeUp.Process(preHF.Process(preLF.Process(x))));
    }

    inline T ProcessDe(T x) noexcept
    {
        return deLF.Process(deHF.Process(x));
    }
};

using EmphasisFilter = EmphasisFilterT<double>;

// The sync and repro calibration trims: a low shelf at 100 Hz and a high
// shelf at 8.5 kHz each, +/-4 dB over the dial [estimate, as 0.27.1].
template <typename T>
struct CalibrationEqT
{
    detail::BiquadState<T> syncLf, syncHf, reproLf, reproHf;
    T syncHfInput {};
    T reproHfInput {};

    void Configure(double fs1x, double syncLfDial, double syncHfDial,
                   double reproLfDial, double reproHfDial) noexcept
    {
        syncLf.c.SetLowShelf(fs1x,   100.0, (syncLfDial  - 5.0) * 0.8, 0.707);
        SetHighTrim(syncHf, fs1x, syncHfDial, syncHfInput);
        reproLf.c.SetLowShelf(fs1x,  100.0, (reproLfDial - 5.0) * 0.8, 0.707);
        SetHighTrim(reproHf, fs1x, reproHfDial, reproHfInput);
    }

    void Reset() noexcept
    {
        syncLf.Reset(); syncHf.Reset(); reproLf.Reset(); reproHf.Reset();
        syncHfInput = T {};
        reproHfInput = T {};
    }

    inline T Process(T x, SignalPath path) noexcept
    {
        if (path == SignalPath::Sync)
        {
            syncHfInput = syncLf.Process(x);
            return syncHf.Process(syncHfInput);
        }
        if (path == SignalPath::Repro)
        {
            reproHfInput = reproLf.Process(x);
            return reproHf.Process(reproHfInput);
        }
        return x;
    }

    // True when the path's two filters hold no more than `limit` of state,
    // so a pair of 0 dB trims can be left out of the chain without a step.
    bool Quiet(SignalPath path, double limit = 1.0e-12) const noexcept
    {
        const auto& lf = path == SignalPath::Sync ? syncLf : reproLf;
        const auto& hf = path == SignalPath::Sync ? syncHf : reproHf;
        return detail::BothBelow(lf.z1, limit) && detail::BothBelow(lf.z2, limit)
            && detail::BothBelow(hf.z1, limit) && detail::BothBelow(hf.z2, limit);
    }

private:
    static void SetHighTrim(detail::BiquadState<T>& shelf, double fs, double dial, T lastInput) noexcept
    {
        // A high shelf passes DC at unity. At a held input x its delay state
        // is ((1 - b0) * x, (b2 - a2) * x). Carry the transient relative to
        // that state so changing b0 cannot make the held input jump.
        const double oldB0 = shelf.c.b0, oldB2MinusA2 = shelf.c.b2 - shelf.c.a2;
        shelf.c.SetHighShelf(fs, 8500.0, (dial - 5.0) * 0.8, 0.707);
        shelf.z1 = math::FlushDenormal(shelf.z1 + (oldB0 - shelf.c.b0) * lastInput);
        shelf.z2 = math::FlushDenormal(shelf.z2 + ((shelf.c.b2 - shelf.c.a2) - oldB2MinusA2) * lastInput);
    }
};

using CalibrationEq = CalibrationEqT<double>;

// Pre-tilt and its exact reciprocal:
//   H_pre(s) = (G s + w_p) / (s + G w_p),  G = dB(tiltDb),  w_p = 2 pi pivotHz
// 1/G at DC, G at high frequency, exactly 1 at the pivot. Bilinear with
// prewarp at the pivot; the post filter is the algebraic inverse, so pre
// times post is 1 to rounding. A positive tilt pushes HF into the tape and
// takes it back afterwards: flat small-signal response, more HF saturation,
// less hiss.
struct TiltPair
{
    detail::Section<math::Double2> pre, post;

    void Configure(double fs, double tiltDb, double pivotHz) noexcept
    {
        const double g = math::DecibelsToGain(tiltDb);
        const double fp = math::Clamp(pivotHz, 20.0, fs * 0.45);
        const double wp = math::kTwoPi * fp;
        const double kappa = wp / math::Tan(math::kPi * fp / fs);
        const double inv = 1.0 / (kappa + g * wp);
        pre.c.SetCoefficients((g * kappa + wp) * inv, (wp - g * kappa) * inv, (g * wp - kappa) * inv);
        post.c.SetReciprocalOf(pre.c);
    }

    void Reset() noexcept
    {
        pre.Reset();
        post.Reset();
    }
};

// Wallace's playback losses and the azimuth aperture, each zero-phase and
// real. f in Hz, lengths in metres, v in metres per second.
struct WallaceLoss
{
    // [estimate] The gap that sets the null is longer than the mechanical
    // gap. Westmijze's analysis is the usual source for the factor, quoted
    // between 1.12 and 1.14; the figure was not checked against the paper.
    static constexpr double kEffectiveGapFactor = 1.12;

    static double Sinc(double x) noexcept
    {
        return math::Abs(x) < 1.0e-8 ? 1.0 : math::SinTurns(0.5 * x) / (math::kPi * x);
    }

    // Spacing d: exp(-2 pi d / lambda), 54.6 dB per wavelength of separation
    // [reported: Wallace 1951; 20 log10(e^(2 pi)) = 54.58 dB].
    static double Spacing(double f, double d, double v) noexcept
    {
        return math::Exp(-math::kTwoPi * f * d / v);
    }

    // Coating thickness t: (1 - e^(-kt)) / (kt), 1 as kt goes to 0
    // [reported: Wallace 1951].
    static double ThicknessOf(double kt) noexcept
    {
        return kt < 1.0e-6 ? 1.0 - 0.5 * kt : -math::Expm1(-kt) / kt;
    }

    static double Thickness(double f, double t, double v) noexcept
    {
        return ThicknessOf(math::kTwoPi * f * t / v);
    }

    // Gap g: nulls where the wavelength equals the effective gap.
    static double Gap(double f, double g, double v) noexcept
    {
        return Sinc(kEffectiveGapFactor * g * f / v);
    }

    // A gap tilted by theta spans aperture = w sin|theta| along the tape
    // across a track of width w: first null at f = v / aperture.
    static double Azimuth(double f, double aperture, double v) noexcept
    {
        return Sinc(aperture * f / v);
    }

    static double Response(double f, double d, double t, double g, double v) noexcept
    {
        return Spacing(f, d, v) * Thickness(f, t, v) * Gap(f, g, v);
    }
};

// What the loss FIR realises: the machine as it is, and the geometry its
// playback equaliser was aligned to.
struct LossGeometry
{
    double spacingM[2] = { 0.3e-6, 0.3e-6 }; // per lane
    double coatingM    = 14.0e-6;
    double gapM        = 3.0e-6;
    double speed       = 0.381;
    double apertureM   = 0.0;                // trackWidth * sin|azimuth|
    double refSpacingM = 0.3e-6;
    double refCoatingM = 14.0e-6;
    double refGapM     = 3.0e-6;
    double refSpeed    = 0.381;

    bool Equals(const LossGeometry& o) const noexcept
    {
        return spacingM[0] == o.spacingM[0] && spacingM[1] == o.spacingM[1] && coatingM == o.coatingM
            && gapM == o.gapM && speed == o.speed && apertureM == o.apertureM
            && refSpacingM == o.refSpacingM && refCoatingM == o.refCoatingM
            && refGapM == o.refGapM && refSpeed == o.refSpeed;
    }
};

// The playback losses as a type-I linear-phase FIR of 2L + 1 taps (L = 16,
// 32 or 64, following the host rate so its span in time stays constant):
//
//   A(f) = W(f; d, t, g, v) * S_az(f) * C(f),   C(f) = Min(1 / W(f; reference), dB(24))
//
// A machine's playback equaliser cancels its own nominal losses, so what is
// heard is the deviation from the aligned state. When A is 1 at every design
// point the filter is a pure delay of L samples, read bit for bit.
//
// The taps are the truncated cosine series of A on a grid of K = 8L
// intervals, the least-squares fit for the length. A new geometry fades in
// over 20 ms; a FIR is linear in its taps, so blending the two outputs is
// the tap crossfade c_old + w (c_new - c_old), exactly.
class LossFir
{
public:
    static constexpr int kMaxHalf = 64;
    static constexpr int kRing = 256;

    // [estimate] The lift a playback equaliser has at the top of the band,
    // the standard's shelf plus its trimmer: a 50 us shelf alone is 16 dB at
    // 20 kHz. 24 dB as a gain.
    static constexpr double kAlignmentCeiling = 15.848931924611133;

    // [estimate] Long enough that a retune is a fade and not a step, short
    // enough to follow a control.
    static constexpr double kRetuneSeconds = 0.020;

    // Setup time: the designer's cosine table, an identity filter, cleared history.
    void Prepare(double fs, int taps) noexcept
    {
        fs_ = math::IsFinite(fs) ? math::Max(1.0, fs) : 48000.0;
        half_ = math::Clamp((taps - 1) / 2, 4, kMaxHalf);
        half_ &= ~1; // the runner sums the taps in pairs
        grid_ = 8 * half_;
        for (int i = 0; i < 2 * grid_; ++i)
            cos_[static_cast<std::size_t>(i)] = math::CosTurns(static_cast<double>(i) / static_cast<double>(2 * grid_));
        fader_.Prepare(fs_, kRetuneSeconds);
        fader_.next = LossGeometry {};
        fader_.Settle();
        active_ = 0;
        fadeLive_ = false;
        SetIdentity(taps_[0]);
        SetIdentity(taps_[1]);
        identity_[0] = identity_[1] = true;
        for (auto& x : ring_)
            x = math::Double2::Splat(0.0);
        write_ = 0;
    }

    // Audio thread, O(1): the history a read can reach before it is written
    // again is the last 2 * kMaxHalf slots of the ring's first copy.
    void Reset() noexcept
    {
        for (int i = kRing - 2 * kMaxHalf; i < kRing; ++i)
            ring_[static_cast<std::size_t>(i)] = math::Double2::Splat(0.0);
        write_ = 0;
    }

    // Take a geometry at once, with no fade: at setup, or behind a muted output.
    void Snap(const LossGeometry& g) noexcept
    {
        fader_.next = g;
        fader_.Settle();
        fadeLive_ = false;
        identity_[active_] = Design(g, taps_[active_]);
    }

    // Finish a retune that is fading or waiting, at once.
    void Settle() noexcept
    {
        if (Steady())
            return;
        const LossGeometry g = fader_.next;
        Snap(g);
    }

    // Fade to a geometry. One request is held while a fade runs; the design
    // itself happens in Process, when its fade starts.
    void Retune(const LossGeometry& g) noexcept
    {
        if (g.Equals(fader_.next))
            return;
        fader_.next = g;
        fader_.Request();
    }

    int  HalfLength() const noexcept { return half_; }
    int  Taps() const noexcept { return 2 * half_ + 1; }
    bool IsIdentity() const noexcept { return identity_[active_] && Steady(); }
    bool Steady() const noexcept { return !fadeLive_ && !fader_.ReadyToStart(); }

    // The settled filter's taps c[0..L] (c[m] weighs x[n - L - m] and
    // x[n - L + m]), as lane 0 and lane 1.
    const math::Double2* Coefficients() const noexcept { return taps_[active_]; }

    void Process(math::Double2* io, int count) noexcept
    {
        int i = 0;
        while (i < count)
        {
            if (Steady())
            {
                ProcessSteady(io + i, count - i);
                return;
            }
            const bool fading = fader_.Tick();
            if (!fading)
            {
                // The fade's last sample was all the new filter.
                active_ = 1 - active_;
                fadeLive_ = false;
                continue;
            }
            if (fader_.Started())
            {
                if (fadeLive_)
                    active_ = 1 - active_;
                fadeLive_ = true;
                identity_[1 - active_] = Design(fader_.To(), taps_[1 - active_]);
            }
            const math::Double2* p = Push(io[i]);
            const math::Double2 from = Convolve(p, taps_[active_]);
            const math::Double2 to = Convolve(p, taps_[1 - active_]);
            io[i] = math::MulAdd(from, math::Double2::Splat(fader_.Weight()), to - from);
            ++i;
        }
    }

private:
    static void SetIdentity(math::Double2* taps) noexcept
    {
        taps[0] = math::Double2::Splat(1.0);
        for (int m = 1; m <= kMaxHalf; ++m)
            taps[m] = math::Double2::Splat(0.0);
    }

    // The newest sample's slot in the ring's second copy: p[-k] is the sample
    // k frames ago, contiguous for k < kRing.
    const math::Double2* Push(math::Double2 x) noexcept
    {
        ring_[static_cast<std::size_t>(write_)] = x;
        ring_[static_cast<std::size_t>(write_ + kRing)] = x;
        const math::Double2* p = ring_ + write_ + kRing;
        write_ = (write_ + 1) & (kRing - 1);
        return p;
    }

    math::Double2 Convolve(const math::Double2* p, const math::Double2* c) const noexcept
    {
        const math::Double2* centre = p - half_;
        math::Double2 even = c[0] * centre[0];
        math::Double2 odd = math::Double2::Splat(0.0);
        for (int m = 1; m < half_; m += 2)
        {
            odd = math::MulAdd(odd, c[m], centre[-m] + centre[m]);
            even = math::MulAdd(even, c[m + 1], centre[-(m + 1)] + centre[m + 1]);
        }
        return even + odd;
    }

    void ProcessSteady(math::Double2* io, int count) noexcept
    {
        if (identity_[active_])
        {
            for (int i = 0; i < count; ++i)
                io[i] = Push(io[i])[-half_];
            return;
        }
        const math::Double2* c = taps_[active_];
        for (int i = 0; i < count; ++i)
            io[i] = Convolve(Push(io[i]), c);
    }

    // Fills taps[0..L]; true when the response is 1 at every design point,
    // in which case the taps are the identity exactly.
    bool Design(const LossGeometry& g, math::Double2* taps) noexcept
    {
        const int half = half_, grid = grid_;
        const double df = fs_ / static_cast<double>(2 * grid);
        const double v = math::Max(1.0e-3, g.speed), vRef = math::Max(1.0e-3, g.refSpeed);
        // An aligned machine shares its coating and head with its reference.
        const bool sameCoating = g.refCoatingM == g.coatingM && vRef == v;
        const bool sameGap = g.refGapM == g.gapM && vRef == v;
        bool identity = true;
        for (int j = 0; j <= grid; ++j)
        {
            const double f = df * static_cast<double>(j);
            const double k = math::kTwoPi * f / v;
            const double thickness = WallaceLoss::ThicknessOf(k * g.coatingM);
            const double gap = WallaceLoss::Gap(f, g.gapM, v);
            const double common = thickness * gap * WallaceLoss::Azimuth(f, g.apertureM, v);
            const double reference = WallaceLoss::Spacing(f, g.refSpacingM, vRef)
                                   * (sameCoating ? thickness : WallaceLoss::Thickness(f, g.refCoatingM, vRef))
                                   * (sameGap ? gap : WallaceLoss::Gap(f, g.refGapM, vRef));
            // Past the ceiling, and past the reference head's gap null where
            // the response changes sign, the equaliser holds its ceiling.
            const double align = reference * kAlignmentCeiling > 1.0 ? 1.0 / reference : kAlignmentCeiling;
            const math::Double2 a = math::Exp(math::Double2::Of(-k * g.spacingM[0], -k * g.spacingM[1]))
                                  * (common * align);
            response_[static_cast<std::size_t>(j)] = a;
            identity = identity && math::Abs(a[0] - 1.0) <= 1.0e-9 && math::Abs(a[1] - 1.0) <= 1.0e-9;
        }
        if (identity)
        {
            SetIdentity(taps);
            return true;
        }

        // h_m = (1/K) (A_0 / 2 + sum_{j=1}^{K-1} A_j cos(m w_j) + A_K (-1)^m / 2).
        // cos(m w_{K-j}) = (-1)^m cos(m w_j), so the sum folds about K / 2:
        // even m take A_j + A_{K-j}, odd m take A_j - A_{K-j}, left here in
        // slots j and K - j.
        const int mid = grid / 2;
        for (int j = 1; j < mid; ++j)
        {
            const math::Double2 low = response_[static_cast<std::size_t>(j)];
            const math::Double2 high = response_[static_cast<std::size_t>(grid - j)];
            response_[static_cast<std::size_t>(j)] = low + high;
            response_[static_cast<std::size_t>(grid - j)] = low - high;
        }
        const int period = 2 * grid;
        const double invGrid = 1.0 / static_cast<double>(grid);
        const double quarter[4] = { 1.0, 0.0, -1.0, 0.0 }; // cos(m pi / 2)
        math::Double2 dc = math::Double2::Splat(0.0);
        for (int m = 0; m <= half; ++m)
        {
            const bool odd = (m & 1) != 0;
            math::Double2 acc = response_[0] * 0.5 + response_[static_cast<std::size_t>(grid)] * (odd ? -0.5 : 0.5)
                              + response_[static_cast<std::size_t>(mid)] * quarter[m & 3];
            int index = 0;
            for (int j = 1; j < mid; ++j)
            {
                index += m;
                if (index >= period)
                    index -= period;
                acc = math::MulAdd(acc, response_[static_cast<std::size_t>(odd ? grid - j : j)],
                                   math::Double2::Splat(cos_[static_cast<std::size_t>(index)]));
            }
            taps[m] = acc * invGrid;
            dc += m == 0 ? taps[m] : taps[m] * 2.0;
        }
        // A(0) is 1, but the spacing and thickness losses meet DC in a cusp
        // (their impulse responses have 1 / t^2 tails), which a filter this
        // short rounds off: the series sums to 1 - e at DC, e about
        // 2 a / (pi L) for an excess loss of a samples of tape travel.
        // Scaled to 1 at DC the whole band above the cusp would sit e high;
        // left alone the bottom of the band sits e low. Scaling to 1 - e / 2
        // splits the error, e / 2 either way.
        const auto split = [](double sum) noexcept { return math::Abs(sum) > 0.1 ? 0.5 * (1.0 + sum) / sum : 1.0; };
        const math::Double2 scale = math::Double2::Of(split(dc[0]), split(dc[1]));
        for (int m = 0; m <= half; ++m)
            taps[m] *= scale;
        for (int m = half + 1; m <= kMaxHalf; ++m)
            taps[m] = math::Double2::Splat(0.0);
        return false;
    }

    double fs_ = 48000.0;
    int half_ = 16;
    int grid_ = 128;
    int write_ = 0;
    int active_ = 0;
    bool fadeLive_ = false;
    bool identity_[2] = { true, true };
    control::PendingCrossfader<LossGeometry> fader_;
    math::Double2 taps_[2][kMaxHalf + 1] {};
    math::Double2 ring_[2 * kRing] {};
    math::Double2 response_[8 * kMaxHalf + 1] {};
    double cos_[16 * kMaxHalf] {};
};

// The contour effect of the head's pole face, a wavelength effect, so every
// frequency scales exactly with speed:
//   peak    peaking EQ at f_b = v / bumpWavelength
//   dip     peaking EQ at 2.25 f_b            [estimate, as 0.27.1]
//   rolloff first-order high-pass at 0.3 f_b  [estimate: output falls once the
//           wavelength exceeds the head, giving the 40 Hz corner 30 in/s
//           machines are known for and 20 Hz at 15 in/s]
struct HeadBump
{
    static constexpr double kDipRatio = 2.25;
    static constexpr double kRolloffRatio = 0.3;
    // [estimate] A sync (record) head's shorter pole face raises the bump:
    // the mean of 0.27.1's table (82/68, 135/115, 50/42).
    static constexpr double kSyncRatio = 1.2;

    filters::BiquadPair  peak, dip;
    filters::OnePolePair rolloff;
    double bumpHz[2] = { 0.0, 0.0 };

    // Coefficients only. A frequency that moves by more than 2 % (a speed or
    // path change) remaps the state onto the new poles; a smaller move keeps
    // it as it is.
    void Configure(double fs, double bumpHz0, double bumpHz1, const MachineSpec& m) noexcept
    {
        const double hz[2] = { bumpHz0, bumpHz1 };
        for (int lane = 0; lane < 2; ++lane)
        {
            const double f = math::Clamp(hz[lane], 2.0, fs * 0.2);
            Biquad p, d;
            p.SetPeakingEq(fs, f, m.bumpQ, m.bumpGainDb);
            d.SetPeakingEq(fs, f * kDipRatio, m.dipQ, m.dipGainDb);
            const bool moved = bumpHz[lane] > 0.0 && math::Abs(f / bumpHz[lane] - 1.0) > 0.02;
            if (moved)
            {
                peak.Retune(lane, p);
                dip.Retune(lane, d);
            }
            else
            {
                peak.Set(lane, p);
                dip.Set(lane, d);
            }
            bumpHz[lane] = f;
        }
        rolloff.Set(bumpHz[0] * kRolloffRatio, bumpHz[1] * kRolloffRatio, fs, 0.5, 0.45);
    }

    void Reset() noexcept
    {
        peak.Clear();
        dip.Clear();
        rolloff.Reset();
    }

    inline math::Double2 Process(math::Double2 x) noexcept
    {
        return rolloff.High(dip.Process(peak.Process(x)));
    }
};

// 0.27.1's speed-dependent head bump contour and gap/spacing HF loss, kept
// for its callers. TapeMachine uses HeadBump and LossFir.
struct HeadContourFilter
{
    Biquad  bumpPrimary;
    Biquad  bumpDip;
    filters::OnePoleSection gapLoss;

    // Coefficients only, as EmphasisFilter::Configure; Reset() clears the state.
    void Configure(double fsOs, TapeSpeed speed, bool isSync, double bumpFreqScale = 1.0) noexcept
    {
        // [estimate] Head contour frequencies of a 2 in multitrack, one row a speed.
        double fBump = 68.0, gainBump = 1.6, qBump = 1.4;
        double fDip  = 153.0, gainDip = -0.5, qDip = 1.7;
        double fLoss = 19500.0;

        if (speed == TapeSpeed::Ips7_5 || speed == TapeSpeed::Ips3_75)
        {
            fBump = isSync ? 50.0 : 42.0;   gainBump = 2.2; qBump = 1.6;
            fDip  = fBump * 2.25;           gainDip  = -0.8; qDip = 1.8;
            fLoss = isSync ? 11000.0 : 13500.0;
            if (speed == TapeSpeed::Ips3_75)
            {
                fBump *= 0.5;
                fDip *= 0.5;
                fLoss *= 0.5;
            }
        }
        else if (speed == TapeSpeed::Ips15)
        {
            fBump = isSync ? 82.0 : 68.0;   gainBump = 1.6; qBump = 1.4;
            fDip  = fBump * 2.25;           gainDip  = -0.5; qDip = 1.7;
            fLoss = isSync ? 16000.0 : 19500.0;
        }
        else
        {
            fBump = isSync ? 135.0 : 115.0; gainBump = 0.9; qBump = 1.2;
            fDip  = fBump * 2.25;           gainDip  = -0.3; qDip = 1.5;
            fLoss = isSync ? 23000.0 : 28000.0;
        }

        bumpPrimary.SetPeakingEq(fsOs, fBump * bumpFreqScale, qBump, gainBump);
        bumpDip.SetPeakingEq(fsOs, fDip * bumpFreqScale, qDip, gainDip);
        gapLoss.SetLowPass(fsOs, math::Min(fLoss, fsOs * 0.44));
    }

    void Reset() noexcept { bumpPrimary.Reset(); bumpDip.Reset(); gapLoss.Reset(); }

    inline double Process(double x) noexcept
    {
        return gapLoss.Process(bumpDip.Process(bumpPrimary.Process(x)));
    }
};

// Level-dependent low/high spectral contour morphing (the Behavioral engine).
template <typename T>
struct DualContourMorphT
{
    EnvelopeFollowerT<T>   env;
    detail::BiquadState<T> lowContourShelf;
    detail::BiquadState<T> highContourShelf;
    double morphThreshold = 0.35; // [estimate] transition between low-level air and hot-level warmth

    void Prepare(double fs1x) noexcept
    {
        env.Prepare(fs1x, 5.0, 60.0);
        lowContourShelf.Reset();
        highContourShelf.Reset();
        lowContourShelf.c.SetHighShelf(fs1x, 8000.0, +0.4, 0.707);
        highContourShelf.c.SetLowShelf(fs1x, 140.0, -0.6, 0.707);
    }

    void Reset() noexcept
    {
        env.Reset();
        lowContourShelf.Reset();
        highContourShelf.Reset();
    }

    inline T Process(T x) noexcept
    {
        const T e = env.Process(x);
        const T alpha = math::Clamp(e * detail::Splat<T>(1.0 / morphThreshold),
                                    detail::Splat<T>(0.0), detail::Splat<T>(1.0));
        const T lowPath  = lowContourShelf.Process(x);
        const T highPath = highContourShelf.Process(lowPath);
        return lowPath + alpha * (highPath - lowPath);
    }
};

using DualContourMorph = DualContourMorphT<double>;

} // namespace protocodus::dsp::tape
