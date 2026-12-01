#pragma once

// Hybrid analog magnetic tape machine model: separated electronic and magnetic
// signal paths (Thru, Input, Sync, Repro), adaptive polyphase elliptic
// oversampling around nonlinear stages, prewarped NAB/IEC1/IEC2 emphasis and
// exact reciprocal de-emphasis, dual saturation engines (AC-biased
// Jiles-Atherton hysteresis with dynamic HF self-erasure, plus a low-CPU
// allpass-split p-norm behavioral engine), speed-dependent head contour,
// signal-dependent modulation noise, cubic pre-tape oxide grain, stabilized
// quadrature hum, Hermite wow/flutter, AM contact flutter, stereo crosstalk,
// and VU ballistics.
//
// Header-only, zero heap allocations, no libm calls on the audio path, and no
// load-time globals. Members align to at most 8 bytes.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Random.h"

#include <array>
#include <cstdint>

namespace protocodus::dsp::tape {

enum class SignalPath
{
    Thru = 0,
    Input,
    Sync,
    Repro
};

enum class EngineMode
{
    Physical = 0,
    Behavioral
};

enum class TapeSpeed
{
    Ips7_5 = 0,
    Ips15,
    Ips30
};

// Reference fluxivity grades in nWb/m at operating level.
enum class TapeFormulation
{
    Flux185 = 0, // Vintage low-output formulation
    Flux250,     // Classic medium-high-output studio formulation
    Flux355,     // High-output modern formulation
    Flux510      // Ultra-high-output mastering formulation
};

// Equalisation time-constant standards (30 IPS always selects IEC2 / AES 17.5 us).
enum class EmphasisStandard
{
    Nab = 0,
    Iec1
};

struct Parameters
{
    SignalPath       path               = SignalPath::Repro;
    EngineMode       engine             = EngineMode::Physical;
    TapeSpeed        speed              = TapeSpeed::Ips15;
    TapeFormulation  formulation        = TapeFormulation::Flux250;
    EmphasisStandard emphasis           = EmphasisStandard::Nab;

    double           calibrationLevelDb = 6.0;   // +3, +6, +7.5, +9 dB relative to 0 VU = -18 dBFS
    double           inputDb            = 0.0;   // [-18, +24] dB
    double           outputDb           = 0.0;   // [-24, +18] dB
    bool             linkIo             = true;

    double           flux               = 0.35;  // [0, 1] tape drive macro
    double           bias               = 0.0;   // [-1, +1], 0 = nominal AC bias
    bool             autoCal            = true;
    double           hfRecordTrim       = 5.0;   // [0, 10], 5 = 0 dB
    double           syncLfTrim         = 5.0;   // [0, 10], 5 = 0 dB
    double           syncHfTrim         = 5.0;   // [0, 10], 5 = 0 dB
    double           reproLfTrim        = 5.0;   // [0, 10], 5 = 0 dB
    double           reproHfTrim        = 5.0;   // [0, 10], 5 = 0 dB

    bool             noiseEnabled       = true;
    double           hissDb             = 0.0;   // Trim around formulation hiss floor
    double           modulationNoiseDb  = 0.0;   // Trim around signal-dependent asperity noise
    double           humDb              = -12.0; // Trim around mains hum floor
    double           mainsHz            = 60.0;  // 50 or 60 Hz

    double           wowFlutterDepth    = 0.12;  // [0, 1]
    double           amFlutterDepth     = 0.08;  // [0, 1]
    double           stereoDeviation    = 0.35;  // [0, 1] L/R analog tolerance spread
    double           crosstalkDb        = -58.0; // [-120, -35] dB adjacent-track HF bleed
};

struct FormulationSpec
{
    double saturationMs;
    double anhystereticA;
    double coercivityK;
    double reversibilityC;
    double hfClipThreshold;
    double polyC3;
    double polyC5;
    double hissOffsetDb;
};

// Formulation archetypes fitted for AC-biased tape behaviour:
// [estimate] High reversibility (0.70..0.84) and moderate pinning (0.18..0.24)
// represent ultrasonic AC bias linearising the zero-crossing dead zone.
constexpr FormulationSpec GetFormulationSpec(TapeFormulation f) noexcept
{
    switch (f)
    {
        case TapeFormulation::Flux185: return { 0.78, 0.44, 0.24, 0.70, 0.65, 0.00, 0.00, +3.0 };
        case TapeFormulation::Flux250: return { 1.00, 0.48, 0.22, 0.75, 0.85, 0.22, 0.00,  0.0 };
        case TapeFormulation::Flux355: return { 1.22, 0.52, 0.20, 0.80, 1.08, 0.30, 0.08, -2.0 };
        case TapeFormulation::Flux510: return { 1.38, 0.56, 0.18, 0.84, 1.25, 0.34, 0.10, -3.5 };
    }
    return { 1.00, 0.48, 0.22, 0.75, 0.85, 0.22, 0.00, 0.0 };
}

namespace detail {

constexpr double kDenormalFloor = 1.0e-18;

inline double FlushDenormal(double x) noexcept
{
    return (math::Abs(x) < kDenormalFloor) ? 0.0 : x;
}

} // namespace detail

struct ParamSmoother
{
    double current = 0.0;
    double target  = 0.0;
    double coeff   = 0.0;

    void Prepare(double fs, double timeMs, double initialVal) noexcept
    {
        const double samples = math::Max(1.0, (timeMs * 0.001) * fs);
        coeff = math::Exp(-1.0 / samples);
        current = initialVal;
        target = initialVal;
    }

    void SetTarget(double t) noexcept { target = t; }

    void Snap(double v) noexcept
    {
        current = v;
        target = v;
    }

    inline double Next() noexcept
    {
        current = detail::FlushDenormal(target + coeff * (current - target));
        return current;
    }
};

// Direct-Form II Transposed double-precision biquad using FastMath.
struct Biquad
{
    double b0 = 1.0, b1 = 0.0, b2 = 0.0;
    double a1 = 0.0, a2 = 0.0;
    double z1 = 0.0, z2 = 0.0;

    void Reset() noexcept { z1 = 0.0; z2 = 0.0; }

    inline double Process(double x) noexcept
    {
        const double y = b0 * x + z1;
        z1 = detail::FlushDenormal(b1 * x - a1 * y + z2);
        z2 = detail::FlushDenormal(b2 * x - a2 * y);
        return y;
    }

    void SetPeakingEq(double fs, double freq, double q, double gainDb) noexcept
    {
        const double a = math::DecibelsToGain(gainDb * 0.5);
        const double w0 = math::kTwoPi * math::Clamp(freq, 5.0, fs * 0.45) / fs;
        double sw = 0.0, cw = 1.0;
        math::SinCos(w0, sw, cw);
        const double alpha = sw / (2.0 * math::Max(0.05, q));
        const double a0 = 1.0 + alpha / a;
        b0 = (1.0 + alpha * a) / a0;
        b1 = (-2.0 * cw) / a0;
        b2 = (1.0 - alpha * a) / a0;
        a1 = (-2.0 * cw) / a0;
        a2 = (1.0 - alpha / a) / a0;
    }

    void SetLowPass(double fs, double freq, double q) noexcept
    {
        const double w0 = math::kTwoPi * math::Clamp(freq, 5.0, fs * 0.45) / fs;
        double sw = 0.0, cw = 1.0;
        math::SinCos(w0, sw, cw);
        const double alpha = sw / (2.0 * math::Max(0.1, q));
        const double a0 = 1.0 + alpha;
        b0 = ((1.0 - cw) * 0.5) / a0;
        b1 = (1.0 - cw) / a0;
        b2 = b0;
        a1 = (-2.0 * cw) / a0;
        a2 = (1.0 - alpha) / a0;
    }

    void SetBandPass(double fs, double freq, double q) noexcept
    {
        const double w0 = math::kTwoPi * math::Clamp(freq, 5.0, fs * 0.45) / fs;
        double sw = 0.0, cw = 1.0;
        math::SinCos(w0, sw, cw);
        const double alpha = sw / (2.0 * math::Max(0.1, q));
        const double a0 = 1.0 + alpha;
        b0 = alpha / a0;
        b1 = 0.0;
        b2 = -alpha / a0;
        a1 = (-2.0 * cw) / a0;
        a2 = (1.0 - alpha) / a0;
    }

    void SetLowShelf(double fs, double freq, double gainDb, double slope = 0.707) noexcept
    {
        const double a = math::DecibelsToGain(gainDb * 0.5);
        const double w0 = math::kTwoPi * math::Clamp(freq, 5.0, fs * 0.45) / fs;
        double sw = 0.0, cw = 1.0;
        math::SinCos(w0, sw, cw);
        const double alpha = sw * 0.5 * math::Sqrt((a + 1.0 / a) * (1.0 / math::Max(0.1, slope) - 1.0) + 2.0);
        const double twoSqrtAAlpha = 2.0 * math::Sqrt(a) * alpha;
        const double a0 = (a + 1.0) + (a - 1.0) * cw + twoSqrtAAlpha;
        b0 = (a * ((a + 1.0) - (a - 1.0) * cw + twoSqrtAAlpha)) / a0;
        b1 = (2.0 * a * ((a - 1.0) - (a + 1.0) * cw)) / a0;
        b2 = (a * ((a + 1.0) - (a - 1.0) * cw - twoSqrtAAlpha)) / a0;
        a1 = (-2.0 * ((a - 1.0) + (a + 1.0) * cw)) / a0;
        a2 = ((a + 1.0) + (a - 1.0) * cw - twoSqrtAAlpha) / a0;
    }

    void SetHighShelf(double fs, double freq, double gainDb, double slope = 0.707) noexcept
    {
        const double a = math::DecibelsToGain(gainDb * 0.5);
        const double w0 = math::kTwoPi * math::Clamp(freq, 5.0, fs * 0.45) / fs;
        double sw = 0.0, cw = 1.0;
        math::SinCos(w0, sw, cw);
        const double alpha = sw * 0.5 * math::Sqrt((a + 1.0 / a) * (1.0 / math::Max(0.1, slope) - 1.0) + 2.0);
        const double twoSqrtAAlpha = 2.0 * math::Sqrt(a) * alpha;
        const double a0 = (a + 1.0) - (a - 1.0) * cw + twoSqrtAAlpha;
        b0 = (a * ((a + 1.0) + (a - 1.0) * cw + twoSqrtAAlpha)) / a0;
        b1 = (-2.0 * a * ((a - 1.0) + (a + 1.0) * cw)) / a0;
        b2 = (a * ((a + 1.0) + (a - 1.0) * cw - twoSqrtAAlpha)) / a0;
        a1 = (2.0 * ((a - 1.0) - (a + 1.0) * cw)) / a0;
        a2 = ((a + 1.0) - (a - 1.0) * cw - twoSqrtAAlpha) / a0;
    }
};

// 1st-order IIR filter for shelving, DC blocking, and exact reciprocal emphasis curves.
struct OnePole
{
    double b0 = 1.0, b1 = 0.0, a1 = 0.0;
    double z1 = 0.0;

    void Reset() noexcept { z1 = 0.0; }
    void SetUnity() noexcept { b0 = 1.0; b1 = 0.0; a1 = 0.0; }

    inline double Process(double x) noexcept
    {
        const double y = b0 * x + z1;
        z1 = detail::FlushDenormal(b1 * x - a1 * y);
        return y;
    }

    void SetHighShelf(double fs, double freq, double gainDb) noexcept
    {
        const double a = math::DecibelsToGain(gainDb);
        const double wc = math::Tan(math::kPi * math::Clamp(freq, 5.0, fs * 0.45) / fs);
        const double sqrtA = math::Sqrt(a);
        const double denom = 1.0 + sqrtA * wc;
        b0 = (a + sqrtA * wc) / denom;
        b1 = (sqrtA * wc - a) / denom;
        a1 = (sqrtA * wc - 1.0) / denom;
    }

    void SetLowShelf(double fs, double freq, double gainDb) noexcept
    {
        const double a = math::DecibelsToGain(gainDb);
        const double wc = math::Tan(math::kPi * math::Clamp(freq, 5.0, fs * 0.45) / fs);
        const double sqrtA = math::Sqrt(a);
        const double denom = sqrtA + wc;
        b0 = (sqrtA + a * wc) / denom;
        b1 = (a * wc - sqrtA) / denom;
        a1 = (wc - sqrtA) / denom;
    }

    void SetLowPass(double fs, double freq) noexcept
    {
        const double wc = math::Tan(math::kPi * math::Clamp(freq, 5.0, fs * 0.45) / fs);
        const double d = 1.0 + wc;
        b0 = wc / d;
        b1 = b0;
        a1 = (wc - 1.0) / d;
    }

    void SetHighPass(double fs, double freq) noexcept
    {
        const double wc = math::Tan(math::kPi * math::Clamp(freq, 5.0, fs * 0.45) / fs);
        const double d = 1.0 + wc;
        b0 = 1.0 / d;
        b1 = -b0;
        a1 = (wc - 1.0) / d;
    }

    void SetDcBlocker(double fs, double cutoffHz = 5.0) noexcept
    {
        const double r = math::Exp(-math::kTwoPi * cutoffHz / fs);
        b0 = (1.0 + r) * 0.5;
        b1 = -b0;
        a1 = -r;
    }

    // H(s) = (1 + s / wz) / (1 + s / wp), prewarped at geometric mean sqrt(fz * fp).
    void SetPreEmphasisPoleZero(double fs, double fz, double fp) noexcept
    {
        const double f0 = math::Sqrt(math::Max(1.0, fz) * math::Max(1.0, fp));
        const double fClamped = math::Clamp(f0, 5.0, fs * 0.45);
        const double alpha = (math::kTwoPi * fClamped) / math::Tan(math::kPi * fClamped / fs);
        const double wz = math::kTwoPi * fz;
        const double wp = math::kTwoPi * fp;
        const double denom = 1.0 + alpha / wp;
        b0 = (1.0 + alpha / wz) / denom;
        b1 = (1.0 - alpha / wz) / denom;
        a1 = (1.0 - alpha / wp) / denom;
    }

    // Exact algebraic inverse of another OnePole (guarantees Pre * De = 1.000000).
    void SetReciprocalOf(const OnePole& other) noexcept
    {
        const double invB0 = 1.0 / other.b0;
        b0 = invB0;
        b1 = other.a1 * invB0;
        a1 = other.b1 * invB0;
    }
};

struct Allpass1
{
    double a  = 0.0;
    double x1 = 0.0;
    double y1 = 0.0;

    void Reset() noexcept { x1 = 0.0; y1 = 0.0; }

    inline double Process(double x) noexcept
    {
        const double y = a * (x - y1) + x1;
        x1 = x;
        y1 = detail::FlushDenormal(y);
        return y;
    }
};

struct Allpass2
{
    double c1 = 0.0, c2 = 0.0;
    double x1 = 0.0, x2 = 0.0, y1 = 0.0, y2 = 0.0;

    void Reset() noexcept { x1 = 0.0; x2 = 0.0; y1 = 0.0; y2 = 0.0; }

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

    inline double Process(double x) noexcept
    {
        const double y = c2 * (x - y2) + c1 * (x1 - y1) + x2;
        x2 = x1;
        x1 = x;
        y2 = y1;
        y1 = detail::FlushDenormal(y);
        return y;
    }
};

// Quadrature oscillator with quadratic-convergence Newton-Raphson unit-circle lock.
struct QuadratureOsc
{
    double c = 1.0, s = 0.0;
    double dC = 1.0, dS = 0.0;

    void Prepare(double fs, double freqHz, double phaseRad = 0.0) noexcept
    {
        const double w = math::kTwoPi * freqHz / fs;
        math::SinCos(w, dS, dC);
        math::SinCos(phaseRad, s, c);
    }

    inline void Tick() noexcept
    {
        const double nc = c * dC - s * dS;
        const double ns = c * dS + s * dC;
        const double norm = 1.5 - 0.5 * (nc * nc + ns * ns);
        c = nc * norm;
        s = ns * norm;
    }
};

struct EnvelopeFollower
{
    double env          = 0.0;
    double attackCoeff  = 0.0;
    double releaseCoeff = 0.0;

    void Prepare(double fs, double attackMs, double releaseMs) noexcept
    {
        attackCoeff  = math::Exp(-1.0 / math::Max(1.0, attackMs  * 0.001 * fs));
        releaseCoeff = math::Exp(-1.0 / math::Max(1.0, releaseMs * 0.001 * fs));
        env = 0.0;
    }

    void Reset() noexcept { env = 0.0; }

    inline double Process(double x) noexcept
    {
        const double ax = math::Abs(x);
        const double c = (ax > env) ? attackCoeff : releaseCoeff;
        env = detail::FlushDenormal(ax + c * (env - ax));
        return env;
    }
};

// 12-pole elliptic polyphase half-band upsampler/downsampler.
// [spec] Elliptic pole design (passband edge 0.225 * Fs_2x = 21.6 kHz @ 48 kHz,
// stopband rejection > 159 dB from 0.275 * Fs_2x to Nyquist, round-trip delay ~5.51 samples @ 1x).
class HalfBand2x
{
public:
    HalfBand2x() noexcept
    {
        constexpr double kCoeffsA[6] = {
            0.0167746667772356, 0.1390214881971781, 0.3325011117394730,
            0.5376610531448797, 0.7214184024215798, 0.8821858402078163
        };
        constexpr double kCoeffsB[6] = {
            0.0650131927444596, 0.2309412999084093, 0.4364942348420355,
            0.6329609551399350, 0.8037808679111226, 0.9599687404800676
        };
        for (int i = 0; i < 6; ++i)
        {
            upA[i].a = kCoeffsA[i];
            dnA[i].a = kCoeffsA[i];
            upB[i].a = kCoeffsB[i];
            dnB[i].a = kCoeffsB[i];
        }
    }

    void Reset() noexcept
    {
        for (auto& st : upA) st.Reset();
        for (auto& st : upB) st.Reset();
        for (auto& st : dnA) st.Reset();
        for (auto& st : dnB) st.Reset();
        dnDelay = 0.0;
    }

    inline void Upsample(double x, double& out0, double& out1) noexcept
    {
        double a = x;
        double b = x;
        for (int i = 0; i < 6; ++i)
        {
            a = upA[i].Process(a);
            b = upB[i].Process(b);
        }
        out0 = a;
        out1 = b;
    }

    inline double Downsample(double in0, double in1) noexcept
    {
        double a = in0;
        double b = dnDelay;
        dnDelay = in1;
        for (int i = 0; i < 6; ++i)
        {
            a = dnA[i].Process(a);
            b = dnB[i].Process(b);
        }
        return 0.5 * (a + b);
    }

private:
    Allpass1 upA[6];
    Allpass1 upB[6];
    Allpass1 dnA[6];
    Allpass1 dnB[6];
    double dnDelay = 0.0;
};

// Sample-rate-adaptive oversampler (4x @ <=50 kHz, 2x @ <=100 kHz, 1x @ >100 kHz in Physical mode).
struct AdaptiveOversampler
{
    HalfBand2x stage1;
    HalfBand2x stage2;
    int factor = 2;

    void Prepare(double hostFs, bool highQuality) noexcept
    {
        stage1.Reset();
        stage2.Reset();
        if (highQuality)
        {
            if (hostFs <= 50000.0)       factor = 4;
            else if (hostFs <= 100000.0) factor = 2;
            else                         factor = 1;
        }
        else
        {
            factor = (hostFs <= 60000.0) ? 2 : 1;
        }
    }

    void Reset() noexcept
    {
        stage1.Reset();
        stage2.Reset();
    }

    double InternalSampleRate(double hostFs) const noexcept
    {
        return hostFs * static_cast<double>(factor);
    }

    int LatencySamples() const noexcept
    {
        if (factor == 4) return 8;
        if (factor == 2) return 6;
        return 0;
    }

    template <typename SampleFn>
    inline double ProcessSample(double x, SampleFn&& fn) noexcept
    {
        if (factor == 1)
            return fn(x);

        if (factor == 2)
        {
            double u0 = 0.0, u1 = 0.0;
            stage1.Upsample(x, u0, u1);
            return stage1.Downsample(fn(u0), fn(u1));
        }

        double u0 = 0.0, u1 = 0.0;
        stage1.Upsample(x, u0, u1);
        double q0 = 0.0, q1 = 0.0, q2 = 0.0, q3 = 0.0;
        stage2.Upsample(u0, q0, q1);
        stage2.Upsample(u1, q2, q3);
        const double d0 = stage2.Downsample(fn(q0), fn(q1));
        const double d1 = stage2.Downsample(fn(q2), fn(q3));
        return stage1.Downsample(d0, d1);
    }
};

// Fast p=4 asymmetric algebraic soft-clipper (two Sqrt calls, zero Pow).
inline double SoftClipP4(double x, double threshold, double asym) noexcept
{
    const double env = math::Abs((1.0 - asym) * x + asym * math::Abs(x));
    const double u = env / math::Max(1.0e-5, threshold);
    const double u2 = u * u;
    const double denom = math::Sqrt(math::Sqrt(1.0 + u2 * u2));
    return x / denom;
}

// Odd-polynomial atan waveshaper with unity small-signal slope.
inline double PolyAtanClip(double x, double threshold, double c3, double c5) noexcept
{
    const double invT = 1.0 / math::Max(1.0e-4, threshold);
    const double u = x * invT;
    const double u2 = u * u;
    const double arg = u * (1.0 + u2 * (c3 + c5 * u2));
    return threshold * math::Atan(arg);
}

// 3-band shelf-weighted parallel asymmetric harmonic exciter with linear-term cancellation.
struct ParallelHarmonicExciter
{
    OnePole subShelf;
    OnePole lowShelf;
    OnePole hfShelf;
    OnePole dcBlock;

    double threshold = 0.75;
    double asymmetry = 0.25; // [-0.5, +0.5]: 0 = odd harmonics, !=0 = adds even harmonics
    double wetGain   = 0.08;

    void Prepare(double fsOs, double subHz, double subDb,
                 double lowHz, double lowDb,
                 double hfHz,  double hfDb) noexcept
    {
        subShelf.Reset(); lowShelf.Reset(); hfShelf.Reset(); dcBlock.Reset();
        subShelf.SetLowShelf(fsOs, subHz, subDb);
        lowShelf.SetLowShelf(fsOs, lowHz, lowDb);
        hfShelf.SetHighShelf(fsOs, hfHz, hfDb);
        dcBlock.SetDcBlocker(fsOs, 5.0);
    }

    void Reset() noexcept
    {
        subShelf.Reset(); lowShelf.Reset(); hfShelf.Reset(); dcBlock.Reset();
    }

    inline double Process(double x) noexcept
    {
        const double s = hfShelf.Process(lowShelf.Process(subShelf.Process(x)));
        const double invT = 1.0 / math::Max(1.0e-4, threshold);
        const double pos = math::Max(s, 0.0) * invT;
        const double neg = math::Max(-s, 0.0) * invT;

        const double pTerm = 1.0 + pos;
        const double nTerm = 1.0 + neg;

        const double wNeg = math::Clamp(0.5 + asymmetry, 0.0, 1.0);
        const double wPos = 1.0 - wNeg;

        const double gainCurve = (wPos / (pTerm * pTerm)) + (wNeg / (nTerm * nTerm));
        const double residual = dcBlock.Process(s * (gainCurve - 1.0));
        return x + wetGain * residual;
    }
};

// Discrete input electronics stage (transformer HPF -> harmonic exciter -> soft clip -> ultrasonic LPF).
struct InputCircuitStage
{
    OnePole subsonicHpf;
    OnePole ultrasonicLpf;
    ParallelHarmonicExciter exciter;
    double clipThreshold = 1.35; // [estimate] soft headroom above +18 VU

    void Prepare(double fsOs) noexcept
    {
        subsonicHpf.Reset();
        ultrasonicLpf.Reset();
        subsonicHpf.SetHighPass(fsOs, 12.0);
        ultrasonicLpf.SetLowPass(fsOs, math::Min(42000.0, fsOs * 0.44));
        exciter.Prepare(fsOs, 85.0, 2.0, 250.0, 1.0, 7500.0, 3.0);
        exciter.threshold = 0.65;
        exciter.asymmetry = 0.22;
        exciter.wetGain   = 0.06;
    }

    void Reset() noexcept
    {
        subsonicHpf.Reset();
        ultrasonicLpf.Reset();
        exciter.Reset();
    }

    inline double Process(double x) noexcept
    {
        double y = subsonicHpf.Process(x);
        y = exciter.Process(y);
        y = SoftClipP4(y, clipThreshold, 0.06);
        return ultrasonicLpf.Process(y);
    }
};

// Standard NAB (3180 us / 50 us), IEC1 (70 us @ 7.5 IPS, 35 us @ 15 IPS), and AES/IEC2 (17.5 us @ 30 IPS).
struct EmphasisFilter
{
    OnePole preLF, preHF, deLF, deHF;
    Biquad  hfRecordTrim;

    void Configure(double fsOs, TapeSpeed speed, EmphasisStandard std, double hfRecordDial) noexcept
    {
        preLF.Reset(); preHF.Reset(); deLF.Reset(); deHF.Reset(); hfRecordTrim.Reset();

        // [estimate] +/-4 dB HF record EQ calibration trim around 6.5 kHz
        const double recGainDb = (hfRecordDial - 5.0) * 0.8;
        hfRecordTrim.SetHighShelf(fsOs, 6500.0, recGainDb, 0.707);

        const double fPole = math::Min(38000.0, fsOs * 0.42);
        if (speed == TapeSpeed::Ips30)
        {
            // [spec] AES / IEC2 17.5 us = 1 / (2*pi*17.5e-6) = 9094.57 Hz
            preLF.SetUnity();
            preHF.SetPreEmphasisPoleZero(fsOs, 9094.57, fPole);
        }
        else if (std == EmphasisStandard::Nab)
        {
            // [spec] NAB: 3180 us (50.05 Hz) LF turnover and 50 us (3183.1 Hz) HF turnover
            preLF.SetPreEmphasisPoleZero(fsOs, 18.0, 50.05);
            preHF.SetPreEmphasisPoleZero(fsOs, 3183.1, fPole);
        }
        else
        {
            // [spec] IEC1 / CCIR: 70 us (2273.64 Hz) at 7.5 IPS, 35 us (4547.28 Hz) at 15 IPS
            preLF.SetUnity();
            const double fz = (speed == TapeSpeed::Ips7_5) ? 2273.64 : 4547.28;
            preHF.SetPreEmphasisPoleZero(fsOs, fz, fPole);
        }

        deLF.SetReciprocalOf(preLF);
        deHF.SetReciprocalOf(preHF);
    }

    void Reset() noexcept
    {
        preLF.Reset(); preHF.Reset(); deLF.Reset(); deHF.Reset(); hfRecordTrim.Reset();
    }

    inline double ProcessPre(double x) noexcept
    {
        return hfRecordTrim.Process(preHF.Process(preLF.Process(x)));
    }

    inline double ProcessDe(double x) noexcept
    {
        return deLF.Process(deHF.Process(x));
    }
};

// Parallel 3rd-order Butterworth allpass complementary splitter (low + high = A1(x)).
struct ComplementarySplit3
{
    Allpass1 ap1;
    Allpass2 ap2;

    void Prepare(double fsOs, double fc) noexcept
    {
        ap1.Reset();
        ap2.Reset();
        const double t = math::Tan(math::kPi * math::Clamp(fc, 20.0, fsOs * 0.45) / fsOs);
        ap1.a = (t - 1.0) / (t + 1.0);
        ap2.SetFreqQ(fsOs, fc, 1.0);
    }

    void Reset() noexcept { ap1.Reset(); ap2.Reset(); }

    inline void Process(double x, double& low, double& high) noexcept
    {
        const double y1 = ap1.Process(x);
        const double y2 = ap2.Process(x);
        low  = 0.5 * (y1 + y2);
        high = 0.5 * (y1 - y2);
    }
};

// 2nd-order allpass BandPass/Notch complementary splitter (bp + notch = x).
struct BandPassSplit2
{
    Allpass2 ap2;

    void Prepare(double fsOs, double fc, double q) noexcept
    {
        ap2.Reset();
        ap2.SetFreqQ(fsOs, fc, q);
    }

    void Reset() noexcept { ap2.Reset(); }

    inline void Process(double x, double& bp, double& notch) noexcept
    {
        const double y = ap2.Process(x);
        bp    = 0.5 * (x - y);
        notch = 0.5 * (x + y);
    }
};

// AC-biased Jiles-Atherton ferromagnetic hysteresis ODE with envelope-driven dynamic HF self-erasure.
struct JilesAthertonCore
{
    double msBase = 1.00, aBase = 0.48, kBase = 0.22, cBase = 0.75;
    double alpha  = 0.015; // [reported] mean-field domain coupling parameter

    double ms = 1.00, a = 0.48, k = 0.22, c = 0.75;
    double driveScale = 2.8; // [estimate] aligns 0 VU (-18 dBFS) into the linear-to-warm knee
    double outScale   = 1.0;

    double m     = 0.0;
    double hPrev = 0.0;
    OnePole dcBlock;
    EnvelopeFollower envFollower;
    OnePole dynHfShelf;
    double fsOs        = 192000.0;
    double baseHfCutHz = 14000.0;

    void Prepare(double sampleRateOs, const FormulationSpec& spec, double biasNorm) noexcept
    {
        fsOs   = sampleRateOs;
        msBase = spec.saturationMs;
        aBase  = spec.anhystereticA;
        kBase  = spec.coercivityK;
        cBase  = spec.reversibilityC;
        m      = 0.0;
        hPrev  = 0.0;
        dcBlock.Reset();
        envFollower.Prepare(fsOs, 2.5, 45.0);
        dynHfShelf.Reset();
        dcBlock.SetDcBlocker(fsOs, 3.0);
        UpdateBias(biasNorm);
        dynHfShelf.SetLowPass(fsOs, baseHfCutHz);
    }

    void Reset() noexcept
    {
        m = 0.0;
        hPrev = 0.0;
        dcBlock.Reset();
        envFollower.Reset();
        dynHfShelf.Reset();
    }

    void UpdateBias(double biasNorm) noexcept
    {
        ms = msBase;
        a  = aBase * math::Max(0.3, 1.0 + 0.30 * biasNorm);
        k  = kBase * math::Max(0.2, 1.0 - 0.25 * biasNorm);
        c  = math::Clamp(cBase + 0.08 * biasNorm, 0.45, 0.92);
        baseHfCutHz = math::Clamp(16500.0 - 4500.0 * biasNorm, 7500.0, 26000.0);

        const double chi0 = (c * ms) / (3.0 * a);
        const double smallSigSlope = chi0 / math::Max(0.1, 1.0 - alpha * chi0);
        outScale = 1.0 / (driveScale * smallSigSlope);
    }

    static inline void LangevinAndDeriv(double x, double& l, double& dl) noexcept
    {
        if (math::Abs(x) < 0.05)
        {
            const double x2 = x * x;
            l  = x * (1.0 / 3.0 - x2 * (1.0 / 45.0 - x2 * (2.0 / 945.0 - x2 * (1.0 / 4725.0))));
            dl = (1.0 / 3.0) - x2 * (1.0 / 15.0 - x2 * (2.0 / 189.0 - x2 * (1.0 / 675.0)));
        }
        else
        {
            const double th = math::Tanh(x);
            const double coth = 1.0 / th;
            const double invX = 1.0 / x;
            const double cschSq = coth * coth - 1.0; // csch^2(x) = coth^2(x) - 1, avoids sinh overflow
            l  = coth - invX;
            dl = (invX * invX) - cschSq;
        }
    }

    inline double EvalDeriv(double h, double mVal, double dh) const noexcept
    {
        const double he = h + alpha * mVal;
        const double invA = 1.0 / math::Max(1.0e-4, a);
        double l = 0.0, dl = 0.0;
        LangevinAndDeriv(he * invA, l, dl);

        const double man = ms * l;
        const double dManDHe = ms * invA * dl;

        const double delta = (dh >= 0.0) ? 1.0 : -1.0;
        const double diff = man - mVal;
        const double deltaM = ((diff * delta) > 0.0) ? 1.0 : 0.0;

        const double num = (1.0 - c) * deltaM * diff + c * k * delta * dManDHe;
        double den = delta * k - alpha * (1.0 - c) * deltaM * diff;
        if (math::Abs(den) < 1.0e-6)
            den = (den >= 0.0) ? 1.0e-6 : -1.0e-6;
        return math::Clamp(num / den, 0.0, 4.0 * ms / math::Max(1.0e-4, a));
    }

    inline double Process(double x) noexcept
    {
        const double h = driveScale * x;
        const double dh = h - hPrev;
        if (math::Abs(dh) > 1.0e-15)
        {
            const double k1 = EvalDeriv(hPrev, m, dh) * dh;
            const double k2 = EvalDeriv(hPrev + 0.5 * dh, m + 0.5 * k1, dh) * dh;
            m = detail::FlushDenormal(math::Clamp(m + k2, -1.25 * ms, 1.25 * ms));
        }
        hPrev = h;

        const double env = envFollower.Process(x);
        const double dynCut = math::Max(4500.0, baseHfCutHz / (1.0 + 1.2 * env));
        dynHfShelf.SetLowPass(fsOs, dynCut);

        const double y = dcBlock.Process(m) * outScale;
        return dynHfShelf.Process(y);
    }
};

// Speed-dependent head bump contour and gap/spacing HF loss.
struct HeadContourFilter
{
    Biquad  bumpPrimary;
    Biquad  bumpDip;
    OnePole gapLoss;

    void Configure(double fsOs, TapeSpeed speed, bool isSync, double bumpFreqScale = 1.0) noexcept
    {
        bumpPrimary.Reset(); bumpDip.Reset(); gapLoss.Reset();

        // [reported] Multi-track 2-inch head contour frequencies scale linearly with tape speed.
        double fBump = 68.0, gainBump = 1.6, qBump = 1.4;
        double fDip  = 153.0, gainDip = -0.5, qDip = 1.7;
        double fLoss = 19500.0;

        if (speed == TapeSpeed::Ips7_5)
        {
            fBump = isSync ? 50.0 : 42.0;   gainBump = 2.2; qBump = 1.6;
            fDip  = fBump * 2.25;           gainDip  = -0.8; qDip = 1.8;
            fLoss = isSync ? 11000.0 : 13500.0;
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

// Level-dependent low/high spectral contour morphing.
struct DualContourMorph
{
    EnvelopeFollower env;
    Biquad lowContourShelf;
    Biquad highContourShelf;
    double morphThreshold = 0.35; // [estimate] transition between low-level air and hot-level warmth

    void Prepare(double fs1x) noexcept
    {
        env.Prepare(fs1x, 5.0, 60.0);
        lowContourShelf.Reset();
        highContourShelf.Reset();
        lowContourShelf.SetHighShelf(fs1x, 8000.0, +0.4, 0.707);
        highContourShelf.SetLowShelf(fs1x, 140.0, -0.6, 0.707);
    }

    void Reset() noexcept
    {
        env.Reset();
        lowContourShelf.Reset();
        highContourShelf.Reset();
    }

    inline double Process(double x) noexcept
    {
        const double e = env.Process(x);
        const double alpha = math::Clamp(e / morphThreshold, 0.0, 1.0);
        const double lowPath  = lowContourShelf.Process(x);
        const double highPath = highContourShelf.Process(lowPath);
        return (1.0 - alpha) * lowPath + alpha * highPath;
    }
};

struct CalibrationEq
{
    Biquad syncLf, syncHf, reproLf, reproHf;

    void Configure(double fs1x, double syncLfDial, double syncHfDial,
                   double reproLfDial, double reproHfDial) noexcept
    {
        syncLf.Reset(); syncHf.Reset(); reproLf.Reset(); reproHf.Reset();
        syncLf.SetLowShelf(fs1x,   100.0, (syncLfDial  - 5.0) * 0.8, 0.707);
        syncHf.SetHighShelf(fs1x, 8500.0, (syncHfDial  - 5.0) * 0.8, 0.707);
        reproLf.SetLowShelf(fs1x,  100.0, (reproLfDial - 5.0) * 0.8, 0.707);
        reproHf.SetHighShelf(fs1x,8500.0, (reproHfDial - 5.0) * 0.8, 0.707);
    }

    void Reset() noexcept { syncLf.Reset(); syncHf.Reset(); reproLf.Reset(); reproHf.Reset(); }

    inline double Process(double x, SignalPath path) noexcept
    {
        if (path == SignalPath::Sync)  return syncHf.Process(syncLf.Process(x));
        if (path == SignalPath::Repro) return reproHf.Process(reproLf.Process(x));
        return x;
    }
};

// Pre-tape cubic oxide grain, post-tape shaped hiss, 2-band modulation noise, and mains hum.
struct TapeNoiseAndHum
{
    math::Random rngOxide{0};
    math::Random rngHiss{0};
    math::Random rngMod1{0};
    math::Random rngMod2{0};
    Biquad hissShape, mod1Pre, mod2Pre, mod1Post, mod2Post;
    QuadratureOsc humOsc;

    double oxideGain = 0.0;
    double hissGain  = 0.0;
    double mod1Gain  = 0.0;
    double mod2Gain  = 0.0;
    double humGain   = 0.0;
    double hum2Gain  = 0.35; // [estimate] 2nd mains harmonic weight
    double hum4Gain  = 0.12; // [estimate] 4th mains harmonic weight

    void Prepare(double fs1x, std::uint64_t channelSeed, double mainsHz = 60.0) noexcept
    {
        rngOxide = math::Random(0x517CC1B727220A95ull ^ (channelSeed * 11ull));
        rngHiss  = math::Random(0x9E3779B97F4A7C15ull ^ channelSeed);
        rngMod1  = math::Random(0x85EBCA6B133111EBull ^ (channelSeed * 3ull));
        rngMod2  = math::Random(0xC2B2AE3594D049BBull ^ (channelSeed * 7ull));

        hissShape.Reset(); hissShape.SetLowPass(fs1x, 8500.0, 0.707);
        mod1Pre.Reset();   mod1Pre.SetBandPass(fs1x, 210.0, 0.70);
        mod2Pre.Reset();   mod2Pre.SetBandPass(fs1x, 2000.0, 0.45);
        mod1Post.Reset();  mod1Post.SetLowPass(fs1x, 1200.0, 0.707);
        mod2Post.Reset();  mod2Post.SetLowPass(fs1x, 9000.0, 0.707);
        humOsc.Prepare(fs1x, mainsHz, (channelSeed & 1ull) ? 0.35 : 0.0);
    }

    void Reset() noexcept
    {
        hissShape.Reset(); mod1Pre.Reset(); mod2Pre.Reset(); mod1Post.Reset(); mod2Post.Reset();
    }

    inline double NextPreTapeOxideNoise() noexcept
    {
        const double r = rngOxide.Bipolar();
        return oxideGain * (r * r * r);
    }

    inline double ProcessHum() noexcept
    {
        humOsc.Tick();
        const double s1 = humOsc.s;
        const double c1 = humOsc.c;
        const double s2 = 2.0 * s1 * c1;
        const double c2 = 2.0 * c1 * c1 - 1.0;
        const double s4 = 2.0 * s2 * c2;
        return humGain * (s1 + hum2Gain * s2 + hum4Gain * s4);
    }

    inline double ProcessPostNoise(double audio) noexcept
    {
        const double hiss = hissGain * hissShape.Process(rngHiss.Bipolar());
        const double m1 = mod1Post.Process(audio * mod1Pre.Process(rngMod1.Bipolar()));
        const double m2 = mod2Post.Process(audio * mod2Pre.Process(rngMod2.Bipolar()));
        return hiss + mod1Gain * m1 + mod2Gain * m2;
    }
};

// Dual-oscillator + filtered random drift wow/flutter (4-pt Hermite) and AM contact flutter.
class WowFlutterAndAm
{
public:
    static constexpr std::size_t kMaxDelaySamples = 8192;
    static constexpr std::size_t kMask = kMaxDelaySamples - 1;

    void Prepare(double fs, double phaseOffsetRad = 0.0, std::uint64_t seedVal = 0xA5A55A5A12345678ull) noexcept
    {
        sampleRate = fs;
        buffer.fill(0.0);
        writeIdx = 0;
        // [estimate] Non-harmonic capstan wow (0.43 Hz), pinch-roller flutter (3.17 Hz), and contact AM (5.71 Hz)
        wowOsc.Prepare(fs, 0.43, phaseOffsetRad);
        flutterOsc.Prepare(fs, 3.17, phaseOffsetRad * 1.7);
        amOsc.Prepare(fs, 5.71, phaseOffsetRad * 0.9);
        driftState = 0.0;
        driftCoeff = math::Exp(-math::kTwoPi * 1.4 / fs);
        rng = math::Random(seedVal);
        // Reserve >2 ms headroom so negative wow excursion never hits zero delay.
        baseDelaySamples = math::Ceil(0.002 * fs) + 4.0;
    }

    void Reset() noexcept
    {
        buffer.fill(0.0);
        writeIdx = 0;
        driftState = 0.0;
    }

    int LatencySamples() const noexcept
    {
        return static_cast<int>(baseDelaySamples);
    }

    inline double ReadHermite(double delaySamples) const noexcept
    {
        const double d = math::Clamp(delaySamples, 1.0, static_cast<double>(kMaxDelaySamples - 4));
        const double readPos = static_cast<double>(writeIdx) - d;
        const double idxFloor = math::Floor(readPos);
        const double frac = readPos - idxFloor;
        const int i0 = static_cast<int>(idxFloor);

        const double ym1 = buffer[static_cast<std::size_t>(i0 - 1) & kMask];
        const double y0  = buffer[static_cast<std::size_t>(i0)     & kMask];
        const double y1  = buffer[static_cast<std::size_t>(i0 + 1) & kMask];
        const double y2  = buffer[static_cast<std::size_t>(i0 + 2) & kMask];

        const double c0 = y0;
        const double c1 = 0.5 * (y1 - ym1);
        const double c2 = ym1 - 2.5 * y0 + 2.0 * y1 - 0.5 * y2;
        const double c3 = 0.5 * (y2 - ym1) + 1.5 * (y0 - y1);
        return ((c3 * frac + c2) * frac + c1) * frac + c0;
    }

    inline double Process(double x, double wowDepth, double amDepth) noexcept
    {
        amOsc.Tick();
        const double amGain = 1.0 + (amDepth * 0.015) * amOsc.s;
        buffer[writeIdx & kMask] = x * amGain;

        wowOsc.Tick();
        flutterOsc.Tick();
        driftState = detail::FlushDenormal(driftState * driftCoeff + (1.0 - driftCoeff) * rng.Bipolar());

        const double modMs = wowDepth * (0.45 * wowOsc.s + 0.14 * flutterOsc.s + 0.35 * driftState);
        const double delaySamps = baseDelaySamples + (modMs * 0.001 * sampleRate);
        const double out = ReadHermite(delaySamps);
        ++writeIdx;
        return out;
    }

private:
    std::array<double, kMaxDelaySamples> buffer{};
    std::size_t writeIdx = 0;
    double sampleRate = 48000.0;
    double baseDelaySamples = 100.0;
    QuadratureOsc wowOsc;
    QuadratureOsc flutterOsc;
    QuadratureOsc amOsc;
    math::Random rng{0};
    double driftState = 0.0;
    double driftCoeff = 0.99;
};

struct StereoCrosstalk
{
    OnePole hpL, hpR;
    double bleedGain = 0.0;

    void Prepare(double fs1x, double crosstalkDb = -58.0) noexcept
    {
        hpL.Reset(); hpR.Reset();
        hpL.SetHighPass(fs1x, 1200.0);
        hpR.SetHighPass(fs1x, 1200.0);
        bleedGain = (crosstalkDb <= -119.0) ? 0.0 : math::DecibelsToGain(crosstalkDb);
    }

    void Reset() noexcept { hpL.Reset(); hpR.Reset(); }

    inline void Process(double& l, double& r) noexcept
    {
        if (bleedGain <= 0.0)
            return;
        const double bleedFromL = bleedGain * hpL.Process(l);
        const double bleedFromR = bleedGain * hpR.Process(r);
        l += bleedFromR;
        r += bleedFromL;
    }
};

struct ChannelOffsets
{
    double gainLinear    = 1.0;
    double headBumpScale = 1.0;
    double biasDelta     = 0.0;
};

struct VuMeter
{
    Biquad ballistics;
    double vuDb        = -60.0;
    double calOffsetDb = 18.0;

    void Prepare(double fs1x, double zeroVuDbfs = -18.0) noexcept
    {
        ballistics.Reset();
        // [spec] 2nd-order LPF ~1.85 Hz, Q = 0.78 approximates standard 300 ms VU integration
        ballistics.SetLowPass(fs1x, 1.85, 0.78);
        calOffsetDb = -zeroVuDbfs;
        vuDb = -60.0;
    }

    void Reset() noexcept { ballistics.Reset(); vuDb = -60.0; }

    inline void Push(double x) noexcept
    {
        // pi / (2 * sqrt(2)) scales full-wave average rectifier to RMS for sine waves
        const double rect = math::Abs(x) * 1.1107207345395915;
        const double env = math::Max(1.0e-7, ballistics.Process(rect));
        vuDb = math::GainToDecibels(env) + calOffsetDb;
    }
};

// Complete dual-channel analog tape machine processor.
class TapeMachine
{
public:
    void Prepare(double hostSampleRate) noexcept
    {
        fs1x = math::Max(8000.0, hostSampleRate);

        for (int ch = 0; ch < 2; ++ch)
        {
            auto& c = channels[static_cast<std::size_t>(ch)];
            c.oversampler.Prepare(fs1x, currentParams.engine == EngineMode::Physical);
            const double fsOs = c.oversampler.InternalSampleRate(fs1x);

            c.inputCircuit.Prepare(fsOs);
            c.postExciter.Prepare(fsOs, 110.0, 2.5, 240.0, 1.2, 6500.0, -1.5);
            c.postExciter.threshold = 0.85;
            c.postExciter.asymmetry = -0.18;
            c.postExciter.wetGain   = 0.05;

            c.hfSplit.Prepare(fsOs, 3800.0);
            c.bpSplit1.Prepare(fsOs, 950.0, 1.1);
            c.bpSplit2.Prepare(fsOs, 2800.0, 1.2);

            c.dualMorph.Prepare(fs1x);
            c.noiseHum.Prepare(fs1x, static_cast<std::uint64_t>(ch + 1) * 0x9E3779B9ull, currentParams.mainsHz);
            c.wowAm.Prepare(fs1x, (ch == 1) ? 1.17 : 0.0, (ch == 1) ? 0x5A5AA5A598765432ull : 0xA5A55A5A12345678ull);
            c.vu.Prepare(fs1x, -18.0);
        }

        crosstalk.Prepare(fs1x, currentParams.crosstalkDb);
        inGainSmooth.Prepare(fs1x, 15.0, 1.0);
        outGainSmooth.Prepare(fs1x, 15.0, 1.0);
        wowSmooth.Prepare(fs1x, 25.0, currentParams.wowFlutterDepth);
        amSmooth.Prepare(fs1x, 25.0, currentParams.amFlutterDepth);

        SetParameters(currentParams);
        inGainSmooth.Snap(inGainSmooth.target);
        outGainSmooth.Snap(outGainSmooth.target);
    }

    void Reset() noexcept
    {
        for (auto& c : channels)
        {
            c.oversampler.Reset();
            c.inputCircuit.Reset();
            c.postExciter.Reset();
            c.emphasis.Reset();
            c.jaCore.Reset();
            c.hfSplit.Reset();
            c.bpSplit1.Reset();
            c.bpSplit2.Reset();
            c.headContour.Reset();
            c.calEq.Reset();
            c.dualMorph.Reset();
            c.noiseHum.Reset();
            c.wowAm.Reset();
            c.vu.Reset();
        }
        crosstalk.Reset();
    }

    void SetParameters(const Parameters& p) noexcept
    {
        const bool osChanged = (p.engine != currentParams.engine);
        const bool mainsChanged = (p.mainsHz != currentParams.mainsHz);
        currentParams = p;

        if (osChanged)
        {
            for (auto& c : channels)
                c.oversampler.Prepare(fs1x, p.engine == EngineMode::Physical);
        }

        const FormulationSpec spec = GetFormulationSpec(p.formulation);

        double hfRec = p.hfRecordTrim;
        double sLf = p.syncLfTrim, sHf = p.syncHfTrim;
        double rLf = p.reproLfTrim, rHf = p.reproHfTrim;
        if (p.autoCal)
        {
            if (p.speed == TapeSpeed::Ips7_5)      { hfRec = 6.2; sLf = 4.4; sHf = 5.8; rLf = 4.6; rHf = 5.6; }
            else if (p.speed == TapeSpeed::Ips15)  { hfRec = 5.4; sLf = 4.8; sHf = 5.3; rLf = 4.9; rHf = 5.2; }
            else                                   { hfRec = 5.0; sLf = 5.0; sHf = 5.0; rLf = 5.0; rHf = 5.0; }
        }

        const double calGainIn = math::DecibelsToGain(18.0 - p.calibrationLevelDb);
        const double fluxDriveDb = math::Clamp(p.flux, 0.0, 1.0) * 9.0;
        const double inGain = math::DecibelsToGain(p.inputDb + fluxDriveDb) * calGainIn;

        const double linkCompDb = p.linkIo ? (-p.inputDb - fluxDriveDb * 0.65) : 0.0;
        const double outGain = math::DecibelsToGain(p.outputDb + linkCompDb) / calGainIn;

        inGainSmooth.SetTarget(inGain);
        outGainSmooth.SetTarget(outGain);
        wowSmooth.SetTarget(math::Clamp(p.wowFlutterDepth, 0.0, 1.0));
        amSmooth.SetTarget(math::Clamp(p.amFlutterDepth, 0.0, 1.0));

        const bool isSync = (p.path == SignalPath::Sync);
        const double dev = math::Clamp(p.stereoDeviation, 0.0, 1.0);
        const double speedFactor = (p.speed == TapeSpeed::Ips7_5) ? 0.72 : ((p.speed == TapeSpeed::Ips15) ? 1.0 : 1.35);

        for (int ch = 0; ch < 2; ++ch)
        {
            auto& c = channels[static_cast<std::size_t>(ch)];
            const double sign = (ch == 0) ? -1.0 : 1.0;
            c.offsets.gainLinear    = math::DecibelsToGain(sign * 0.12 * dev);
            c.offsets.headBumpScale = 1.0 + sign * 0.015 * dev;
            c.offsets.biasDelta     = sign * 0.03 * dev;

            const double fsOs = c.oversampler.InternalSampleRate(fs1x);
            if (osChanged)
            {
                c.inputCircuit.Prepare(fsOs);
                c.postExciter.Prepare(fsOs, 110.0, 2.5, 240.0, 1.2, 6500.0, -1.5);
                c.postExciter.threshold = 0.85;
                c.postExciter.asymmetry = -0.18;
                c.bpSplit1.Prepare(fsOs, 950.0, 1.1);
                c.bpSplit2.Prepare(fsOs, 2800.0, 1.2);
            }
            if (mainsChanged)
            {
                c.noiseHum.humOsc.Prepare(fs1x, math::Clamp(p.mainsHz, 40.0, 70.0), (ch & 1) ? 0.35 : 0.0);
            }

            c.emphasis.Configure(fsOs, p.speed, p.emphasis, hfRec);
            c.jaCore.Prepare(fsOs, spec, math::Clamp(p.bias + c.offsets.biasDelta, -1.0, 1.0));
            c.headContour.Configure(fsOs, p.speed, isSync, c.offsets.headBumpScale);
            c.calEq.Configure(fs1x, sLf, sHf, rLf, rHf);

            const double hfCrossHz = math::Clamp(3800.0 * speedFactor * (1.0 - 0.18 * p.bias), 1800.0, 8500.0);
            c.hfSplit.Prepare(fsOs, hfCrossHz);
            c.hfClipThresh = spec.hfClipThreshold * (1.0 - 0.22 * p.bias) * speedFactor;

            c.formulaSpec = spec;
            c.postExciter.wetGain = 0.04 + 0.05 * math::Clamp(p.flux, 0.0, 1.0);

            const double noiseScale = p.noiseEnabled ? 1.0 : 0.0;
            c.noiseHum.oxideGain = noiseScale * math::DecibelsToGain(-58.0 + spec.hissOffsetDb);
            c.noiseHum.hissGain  = noiseScale * math::DecibelsToGain(-74.0 + p.hissDb + spec.hissOffsetDb);
            c.noiseHum.mod1Gain  = noiseScale * math::DecibelsToGain(-34.0 + p.modulationNoiseDb);
            c.noiseHum.mod2Gain  = noiseScale * math::DecibelsToGain(-30.0 + p.modulationNoiseDb);
            c.noiseHum.humGain   = noiseScale * math::DecibelsToGain(-78.0 + p.humDb);
        }

        crosstalk.Prepare(fs1x, p.crosstalkDb);
    }

    const Parameters& GetParameters() const noexcept { return currentParams; }

    int LatencySamples() const noexcept
    {
        if (currentParams.path == SignalPath::Thru)
            return 0;
        if (currentParams.path == SignalPath::Input)
            return channels[0].oversampler.LatencySamples();
        return channels[0].oversampler.LatencySamples() + channels[0].wowAm.LatencySamples();
    }

    double VuDecibelsLeft() const noexcept { return channels[0].vu.vuDb; }
    double VuDecibelsRight() const noexcept { return channels[1].vu.vuDb; }

    void ProcessStereo(double* left, double* right, int numSamples) noexcept
    {
        if (numSamples <= 0)
            return;

        if (currentParams.path == SignalPath::Thru)
        {
            for (int i = 0; i < numSamples; ++i)
            {
                channels[0].vu.Push(left[i]);
                channels[1].vu.Push(right[i]);
            }
            return;
        }

        const bool isInputOnly = (currentParams.path == SignalPath::Input);
        const bool isPhysical  = (currentParams.engine == EngineMode::Physical);

        for (int i = 0; i < numSamples; ++i)
        {
            const double gIn  = inGainSmooth.Next();
            const double gOut = outGainSmooth.Next();
            const double dWow = wowSmooth.Next();
            const double dAm  = amSmooth.Next();

            double s[2] = { left[i], right[i] };

            for (int ch = 0; ch < 2; ++ch)
            {
                auto& c = channels[static_cast<std::size_t>(ch)];
                double x = s[ch] * gIn * c.offsets.gainLinear + c.noiseHum.ProcessHum();
                x = ProcessChannelOversampled(c, x, isInputOnly, isPhysical);

                if (!isInputOnly)
                {
                    x = c.dualMorph.Process(x);
                    x = c.calEq.Process(x, currentParams.path);
                    x += c.noiseHum.ProcessPostNoise(x);
                }
                s[ch] = x;
            }

            if (!isInputOnly)
                crosstalk.Process(s[0], s[1]);

            for (int ch = 0; ch < 2; ++ch)
            {
                auto& c = channels[static_cast<std::size_t>(ch)];
                double y = isInputOnly ? s[ch] : c.wowAm.Process(s[ch], dWow, dAm);
                y *= gOut;
                c.vu.Push(y);
                if (ch == 0) left[i]  = y;
                else         right[i] = y;
            }
        }
    }

    void ProcessStereo(float* left, float* right, int numSamples) noexcept
    {
        if (numSamples <= 0)
            return;

        if (currentParams.path == SignalPath::Thru)
        {
            for (int i = 0; i < numSamples; ++i)
            {
                channels[0].vu.Push(static_cast<double>(left[i]));
                channels[1].vu.Push(static_cast<double>(right[i]));
            }
            return;
        }

        constexpr int kChunk = 64;
        double bufL[kChunk]{};
        double bufR[kChunk]{};
        int offset = 0;
        while (offset < numSamples)
        {
            const int n = math::Min(kChunk, numSamples - offset);
            for (int i = 0; i < n; ++i)
            {
                bufL[i] = static_cast<double>(left[offset + i]);
                bufR[i] = static_cast<double>(right[offset + i]);
            }
            ProcessStereo(bufL, bufR, n);
            for (int i = 0; i < n; ++i)
            {
                left[offset + i]  = static_cast<float>(bufL[i]);
                right[offset + i] = static_cast<float>(bufR[i]);
            }
            offset += n;
        }
    }

    void ProcessMono(float* samples, int numSamples) noexcept
    {
        if (numSamples <= 0)
            return;

        if (currentParams.path == SignalPath::Thru)
        {
            for (int i = 0; i < numSamples; ++i)
                channels[0].vu.Push(static_cast<double>(samples[i]));
            return;
        }

        const bool isInputOnly = (currentParams.path == SignalPath::Input);
        const bool isPhysical  = (currentParams.engine == EngineMode::Physical);
        auto& c = channels[0];

        for (int i = 0; i < numSamples; ++i)
        {
            const double gIn  = inGainSmooth.Next();
            const double gOut = outGainSmooth.Next();
            const double dWow = wowSmooth.Next();
            const double dAm  = amSmooth.Next();

            double x = static_cast<double>(samples[i]) * gIn + c.noiseHum.ProcessHum();
            x = ProcessChannelOversampled(c, x, isInputOnly, isPhysical);

            if (!isInputOnly)
            {
                x = c.dualMorph.Process(x);
                x = c.calEq.Process(x, currentParams.path);
                x += c.noiseHum.ProcessPostNoise(x);
                x = c.wowAm.Process(x, dWow, dAm);
            }

            const double y = x * gOut;
            c.vu.Push(y);
            samples[i] = static_cast<float>(y);
        }
    }

private:
    struct ChannelState
    {
        AdaptiveOversampler     oversampler;
        InputCircuitStage       inputCircuit;
        ParallelHarmonicExciter postExciter;
        EmphasisFilter          emphasis;
        JilesAthertonCore       jaCore;
        ComplementarySplit3     hfSplit;
        BandPassSplit2          bpSplit1;
        BandPassSplit2          bpSplit2;
        HeadContourFilter       headContour;
        CalibrationEq           calEq;
        DualContourMorph        dualMorph;
        TapeNoiseAndHum         noiseHum;
        WowFlutterAndAm         wowAm;
        VuMeter                 vu;
        ChannelOffsets          offsets;
        FormulationSpec         formulaSpec{};
        double                  hfClipThresh = 0.85;
    };

    inline double ProcessChannelOversampled(ChannelState& c, double x,
                                            bool isInputOnly, bool isPhysical) noexcept
    {
        return c.oversampler.ProcessSample(x, [&](double osSample) noexcept {
            double y = c.inputCircuit.Process(osSample);
            if (!isInputOnly)
            {
                y = c.emphasis.ProcessPre(y);
                y += c.noiseHum.NextPreTapeOxideNoise();

                if (isPhysical)
                {
                    y = c.jaCore.Process(y);
                    double lf = 0.0, hf = 0.0;
                    c.hfSplit.Process(y, lf, hf);
                    y = lf + SoftClipP4(hf, c.hfClipThresh, 0.08);
                }
                else
                {
                    double lf = 0.0, hf = 0.0;
                    c.hfSplit.Process(y, lf, hf);
                    y = lf + SoftClipP4(hf, c.hfClipThresh * 0.75, 0.10);

                    double bp1 = 0.0, n1 = 0.0;
                    c.bpSplit1.Process(y, bp1, n1);
                    y = n1 + SoftClipP4(bp1, c.formulaSpec.saturationMs * 0.90, 0.06);

                    double bp2 = 0.0, n2 = 0.0;
                    c.bpSplit2.Process(y, bp2, n2);
                    y = n2 + SoftClipP4(bp2, c.formulaSpec.saturationMs * 0.85, 0.08);

                    y = PolyAtanClip(y, c.formulaSpec.saturationMs * 1.15,
                                     c.formulaSpec.polyC3, c.formulaSpec.polyC5);
                }

                y = c.emphasis.ProcessDe(y);
                y = c.headContour.Process(y);
            }
            y = c.postExciter.Process(y);
            return SoftClipP4(y, 1.45, 0.05);
        });
    }

    double fs1x = 48000.0;
    Parameters currentParams{};
    std::array<ChannelState, 2> channels;
    StereoCrosstalk crosstalk;
    ParamSmoother inGainSmooth;
    ParamSmoother outGainSmooth;
    ParamSmoother wowSmooth;
    ParamSmoother amSmooth;
};

} // namespace protocodus::dsp::tape
