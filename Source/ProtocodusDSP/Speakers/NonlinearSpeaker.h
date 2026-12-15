#pragma once

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <array>

namespace protocodus::dsp::speakers {

// -----------------------------------------------------------------------------
// Nonlinear moving-coil loudspeaker driver, cone Doppler & horn throat shock
// -----------------------------------------------------------------------------
// Physical lumped-parameter Klippel nonlinear loudspeaker below cone breakup:
//
//   x'' = w0^2 b(x) u - (w0 / Qe) b(x)^2 x' - (w0 / Qm) x' - w0^2 k(x) x
//
// where:
//   b(x) = (1 + x0^2) / (1 + (x / forceReach - x0)^2)  is Bl(x) / Bl(0),
//   k(x) = 1 + (x / stiffReach)^2                      is K(x) / K(0),
//   u    is the voice-coil drive after semi-inductive Le(x) modulation and
//        quadratic reluctance nonlinearity.
//
// The suspension spring force is evaluated as the exact potential difference
// (V(x_{n+1}) - V(x_n)) / (x_{n+1} - x_n) inside a 3-step midpoint Newton
// solver on mid-step velocity m = (v_n + v_{n+1}) / 2. This conserves stored
// spring + kinetic energy exactly over each step, remaining strictly passive
// at any drive level up to `rail`.
//
// Also includes:
//   - ConeDopplerCascade: rate-consistent 1..8-stage allpass cascade applying
//     physical acoustic propagation-time modulation (x / c) from cone excursion.
//   - HornThroatShock: Beranek / Thuras-Jenkins-O'Neil (1935) nonlinear air
//     propagation in a horn throat (zero-DC discrete chain rule with smooth
//     C1 shock saturation).
//
// Ported from Retra's Speaker.{h,cpp} (with zero heap allocations and O(1) Reset).

struct KlippelDriverConfig
{
    double resonanceHz = 95.0;        // [estimate] driver-in-enclosure resonance f0 (Hz)
    double qe = 1.1;                  // [estimate] electrical Q at resonance
    double qm = 6.0;                  // [estimate] mechanical Q at resonance
    double coilHz = 3200.0;           // [estimate] semi-inductive voice-coil corner frequency (Hz)
    double forceReach = 1.6;          // [estimate] normalized excursion where Bl(x) halves (Retra)
    double stiffReach = 1.3;          // [estimate] normalized excursion where K(x) doubles (Retra)
    double forceOffset = 0.2;         // [estimate] coil rest offset / forceReach (even harmonics, Retra)
    double coilExcursionMod = 0.28;   // [estimate] Le(x) inductance modulation depth (Retra)
    double coilDirectShare = 0.35;    // [estimate] semi-inductive direct bypass share (Retra)
    double reluctanceCoeff = 0.015;   // [estimate] quadratic reluctance nonlinearity weight (Retra)
    double pairSpread = 0.0;          // optional stereo production tolerance spread (Retra uses 0.04)
    double rail = 100.0;              // [estimate] input drive clamp (full scales, Retra)
};

// Two-channel (Double2) Klippel nonlinear moving-coil driver.
class KlippelDriverPair
{
public:
    void Prepare(double sampleRate, const KlippelDriverConfig& config = {}) noexcept
    {
        rate_ = (math::IsFinite(sampleRate) && sampleRate > 1.0)
            ? math::Clamp(sampleRate, 8000.0, 1536000.0)
            : 48000.0;
        SetConfig(config);
        Reset();
    }

    void SetConfig(const KlippelDriverConfig& config) noexcept
    {
        const double f0 = (math::IsFinite(config.resonanceHz) && config.resonanceHz > 1.0)
            ? math::Clamp(config.resonanceHz, 1.0, rate_ * 0.25)
            : 95.0;
        const double qe = (math::IsFinite(config.qe) && config.qe > 0.05) ? config.qe : 1.1;
        const double qm = (math::IsFinite(config.qm) && config.qm > 0.05) ? config.qm : 6.0;
        const double coilHz = (math::IsFinite(config.coilHz) && config.coilHz > 1.0)
            ? config.coilHz
            : 3200.0;
        forceReach_ = (math::IsFinite(config.forceReach) && config.forceReach > 1.0e-3)
            ? config.forceReach
            : 1.6;
        stiffReach_ = (math::IsFinite(config.stiffReach) && config.stiffReach > 1.0e-3)
            ? config.stiffReach
            : 1.3;
        forceOffset_ = math::IsFinite(config.forceOffset) ? math::Clamp(config.forceOffset, -0.9, 0.9) : 0.2;
        coilExcursionMod_ = math::IsFinite(config.coilExcursionMod)
            ? math::Clamp(config.coilExcursionMod, 0.0, 0.9)
            : 0.28;
        coilDirectShare_ = math::IsFinite(config.coilDirectShare)
            ? math::Clamp(config.coilDirectShare, 0.0, 1.0)
            : 0.35;
        reluctanceCoeff_ = math::IsFinite(config.reluctanceCoeff)
            ? math::Clamp(config.reluctanceCoeff, 0.0, 0.25)
            : 0.015;
        pairSpread_ = math::IsFinite(config.pairSpread) ? math::Clamp(config.pairSpread, 0.0, 0.25) : 0.0;
        rail_ = (math::IsFinite(config.rail) && config.rail > 0.0) ? config.rail : 100.0;

        electrical_ = 1.0 / qe;
        mechanical_ = 1.0 / qm;

        const double leftScale = 1.0 + pairSpread_;
        const double rightScale = 1.0 - pairSpread_;
        w0_ = math::Double2::Of(math::kTwoPi * f0 * leftScale, math::kTwoPi * f0 * rightScale);
        w2_ = w0_ * w0_;
        invW2_ = math::Double2::Splat(1.0) / w2_;

        const math::Double2 clampedCoil = math::Clamp(
            math::Double2::Of(coilHz * leftScale, coilHz * rightScale), 1.0, rate_ * 0.49);
        coilG0_ = math::Tan(clampedCoil * (math::kPi / rate_));
    }

    // O(1) audio-thread-safe reset.
    void Reset() noexcept
    {
        x_ = math::Double2::Splat(0.0);
        v_ = math::Double2::Splat(0.0);
        u_ = math::Double2::Splat(0.0);
        coilS_ = math::Double2::Splat(0.0);
    }

    // Advance one stereo sample. Returns normalized cone acceleration (a / w0^2),
    // which has unity gain above resonance for small signals.
    math::Double2 ProcessSample(math::Double2 input) noexcept
    {
        const math::Double2 one = math::Double2::Splat(1.0);
        const double h = 1.0 / rate_;
        const math::Double2 step = math::Double2::Splat(h);
        const double stiffen = 1.0 / (stiffReach_ * stiffReach_);
        const math::Double2 stiff = math::Double2::Splat(stiffen);
        const math::Double2 halfStiff = math::Double2::Splat(0.5 * stiffen);
        const math::Double2 spring = math::Double2::Splat(0.25 * h) * w2_;

        const math::Double2 safeIn = math::Double2::Of(
            math::IsFinite(input[0]) ? input[0] : 0.0,
            math::IsFinite(input[1]) ? input[1] : 0.0);
        const math::Double2 uIn = math::Clamp(safeIn, math::Double2::Splat(-rail_), math::Double2::Splat(rail_));

        // 1. Klippel semi-inductive voice-coil Le(x) modulation + reluctance nonlinearity.
        const math::Double2 invForceReach = math::Double2::Splat(1.0 / forceReach_);
        const math::Double2 coilMod = one + math::Double2::Splat(coilExcursionMod_)
            * math::Clamp(x_ * invForceReach, math::Double2::Splat(-0.5), math::Double2::Splat(0.7));
        const math::Double2 gCoil = coilG0_ * coilMod;
        const math::Double2 GCoil = gCoil / (one + gCoil);
        const math::Double2 vCoil = (uIn - coilS_) * GCoil;
        const math::Double2 yCoil = vCoil + coilS_;
        coilS_ = yCoil + vCoil;
        const math::Double2 uCoil = math::Double2::Splat(coilDirectShare_) * uIn
            + math::Double2::Splat(1.0 - coilDirectShare_) * yCoil;
        const math::Double2 u = uCoil + math::Double2::Splat(reluctanceCoeff_)
            * math::Clamp(uCoil * uCoil, math::Double2::Splat(0.0), math::Double2::Splat(2.5));

        // 2. Bl(x) force factor and damping evaluated at current cone position,
        //    combined with exact potential-difference midpoint Newton solve for K(x).
        const math::Double2 r = x_ * invForceReach - math::Double2::Splat(forceOffset_);
        const math::Double2 b = math::Double2::Splat(1.0 + forceOffset_ * forceOffset_) / (one + r * r);
        const math::Double2 force = w2_ * b;
        const math::Double2 damping = w0_ * (math::Double2::Splat(electrical_) * b * b
                                             + math::Double2::Splat(mechanical_));
        const math::Double2 known = v_ + math::Double2::Splat(0.25 * h) * force * (u_ + u);
        const math::Double2 lead = one + math::Double2::Splat(0.5 * h) * damping;
        const math::Double2 xx = x_ * x_;

        math::Double2 m = v_;
        math::Double2 invJ = math::Double2::Splat(0.0);
        for (int n = 0; n < 3; ++n)
        {
            const math::Double2 xNext = x_ + step * m;
            const math::Double2 sum = x_ + xNext;
            const math::Double2 f = lead * m - known
                + spring * sum * (one + halfStiff * (xx + xNext * xNext));
            if (n < 2)
            {
                invJ = one / (lead + spring * step * (one + halfStiff * (sum * sum + math::Double2::Splat(2.0) * xNext * xNext)));
            }
            m = m - f * invJ;
        }

        x_ = x_ + step * m;
        v_ = math::Double2::Splat(2.0) * m - v_;
        u_ = u;

        const math::Double2 accel = force * u - damping * v_ - w2_ * x_ * (one + stiff * x_ * x_);
        return accel * invW2_;
    }

    void FlushDenormals() noexcept
    {
        x_ = math::FlushTiny(x_);
        v_ = math::FlushTiny(v_);
        coilS_ = math::FlushTiny(coilS_);
    }

    math::Double2 Displacement() const noexcept { return x_; }
    math::Double2 Velocity() const noexcept { return v_; }
    double ForceReach() const noexcept { return forceReach_; }
    double SampleRate() const noexcept { return rate_; }

private:
    double rate_ = 48000.0;
    double electrical_ = 1.0 / 1.1;
    double mechanical_ = 1.0 / 6.0;
    double forceReach_ = 1.6;
    double stiffReach_ = 1.3;
    double forceOffset_ = 0.2;
    double coilExcursionMod_ = 0.28;
    double coilDirectShare_ = 0.35;
    double reluctanceCoeff_ = 0.015;
    double pairSpread_ = 0.0;
    double rail_ = 100.0;
    math::Double2 w0_ = math::Double2::Splat(math::kTwoPi * 95.0);
    math::Double2 w2_ = math::Double2::Splat(math::kTwoPi * 95.0 * math::kTwoPi * 95.0);
    math::Double2 invW2_ = math::Double2::Splat(1.0 / (math::kTwoPi * 95.0 * math::kTwoPi * 95.0));
    math::Double2 coilG0_ = math::Double2::Splat(0.2);
    math::Double2 x_ = math::Double2::Splat(0.0);
    math::Double2 v_ = math::Double2::Splat(0.0);
    math::Double2 u_ = math::Double2::Splat(0.0);
    math::Double2 coilS_ = math::Double2::Splat(0.0);
};

// Rate-consistent 1..8-stage allpass cascade modelling acoustic Doppler pitch
// modulation caused by cone excursion x (peak physical excursion `peakMeters`
// at normalized displacement `forceReach`, divided across stages so the
// propagation-time shift in microseconds is invariant across 44.1-192 kHz).
class ConeDopplerCascade
{
public:
    static constexpr int kMaxStages = 8;
    static constexpr double kSoundSpeedMps = 343.0;     // [spec] speed of sound in air at 20 C (m/s)
    static constexpr double kDefaultPeakMeters = 0.0025; // [estimate] 2.5 mm peak cone excursion at forceReach (Retra)

    void Prepare(double sampleRate,
                 double peakMeters = kDefaultPeakMeters,
                 double forceReach = 1.6) noexcept
    {
        const double fs = (math::IsFinite(sampleRate) && sampleRate > 1.0)
            ? math::Clamp(sampleRate, 8000.0, 1536000.0)
            : 48000.0;
        const double peak = (math::IsFinite(peakMeters) && peakMeters >= 0.0) ? peakMeters : kDefaultPeakMeters;
        const double reach = (math::IsFinite(forceReach) && forceReach > 1.0e-3) ? forceReach : 1.6;
        stages_ = math::Clamp(math::RoundToInt(fs / 48000.0), 1, kMaxStages);
        coeff_ = (peak / kSoundSpeedMps) * fs / (reach * static_cast<double>(stages_));
        Reset();
    }

    // O(1) audio-thread-safe reset (kMaxStages == 8 fixed).
    void Reset() noexcept
    {
        for (int s = 0; s < kMaxStages; ++s)
        {
            x_[s] = math::Double2::Splat(0.0);
            y_[s] = math::Double2::Splat(0.0);
        }
    }

    math::Double2 ProcessSample(math::Double2 input, math::Double2 coneDisplacement) noexcept
    {
        const math::Double2 safeIn = math::Double2::Of(
            math::IsFinite(input[0]) ? input[0] : 0.0,
            math::IsFinite(input[1]) ? input[1] : 0.0);
        const math::Double2 safeDisp = math::Double2::Of(
            math::IsFinite(coneDisplacement[0]) ? coneDisplacement[0] : 0.0,
            math::IsFinite(coneDisplacement[1]) ? coneDisplacement[1] : 0.0);
        const math::Double2 one = math::Double2::Splat(1.0);
        const math::Double2 d = math::Clamp(
            math::Double2::Splat(0.5) - math::Double2::Splat(coeff_) * safeDisp,
            math::Double2::Splat(0.12),
            math::Double2::Splat(0.88));
        const math::Double2 a = (one - d) / (one + d);
        math::Double2 out = safeIn;
        for (int s = 0; s < stages_; ++s)
        {
            const math::Double2 y = a * (out - y_[s]) + x_[s];
            x_[s] = out;
            y_[s] = y;
            out = y;
        }
        return out;
    }

    void FlushDenormals() noexcept
    {
        for (int s = 0; s < stages_; ++s)
        {
            x_[s] = math::FlushTiny(x_[s]);
            y_[s] = math::FlushTiny(y_[s]);
        }
    }

    int Stages() const noexcept { return stages_; }
    double Coefficient() const noexcept { return coeff_; }

private:
    int stages_ = 1;
    double coeff_ = 0.0;
    std::array<math::Double2, kMaxStages> x_ {};
    std::array<math::Double2, kMaxStages> y_ {};
};

// Beranek / Thuras-Jenkins-O'Neil (1935) nonlinear acoustic wave steepening in
// a horn throat:
//   p_out = p + 0.5 * (p + p_prev) * slope
//   slope = raw / (1 + |raw| / shock),  raw = lean * (p - p_prev)
// where lean = kLean * fs / (2 * pi * flareCutoffHz). Uses the zero-DC
// discrete chain rule (mid * diff) and C1 shock saturation so crests never
// overtake troughs.
class HornThroatShock
{
public:
    // [reported] Beranek: 1.73 * (f / fc) * sqrt(I) % second harmonic at throat
    // intensity I (W/cm^2); [estimate] 1 W/cm^2 at 5 full scales (Retra Speaker.cpp).
    static constexpr double kDefaultLean = 2.0 * 0.0173 / 5.0;
    static constexpr double kDefaultShock = 0.5; // [estimate] shock-slope saturation cap (Retra)

    void Prepare(double sampleRate,
                 double flareCutoffHz,
                 double lean = kDefaultLean,
                 double shock = kDefaultShock) noexcept
    {
        lean_ = (math::IsFinite(lean) && lean > 0.0) ? lean : kDefaultLean;
        const double safeShock = (math::IsFinite(shock) && shock > 1.0e-3) ? shock : kDefaultShock;
        invShock_ = 1.0 / safeShock;
        SetFlareCutoff(sampleRate, flareCutoffHz);
        Reset();
    }

    // Non-resetting flare cutoff update for live Size automation: updates
    // leanFactor_ while preserving prev_. Safe to call before Prepare().
    void SetFlareCutoff(double sampleRate, double flareCutoffHz) noexcept
    {
        const double fs = (math::IsFinite(sampleRate) && sampleRate > 1.0)
            ? math::Clamp(sampleRate, 8000.0, 1536000.0)
            : 48000.0;
        if (math::IsFinite(flareCutoffHz) && flareCutoffHz > 1.0)
        {
            const double next = lean_ * fs / (math::kTwoPi * flareCutoffHz);
            leanFactor_ = math::IsFinite(next) ? next : 0.0;
        }
        else
        {
            leanFactor_ = 0.0;
        }
    }

    // O(1) audio-thread-safe reset.
    void Reset() noexcept { prev_ = math::Double2::Splat(0.0); }

    math::Double2 ProcessSample(math::Double2 input) noexcept
    {
        const math::Double2 safeIn = math::Double2::Of(
            math::IsFinite(input[0]) ? input[0] : 0.0,
            math::IsFinite(input[1]) ? input[1] : 0.0);
        if (leanFactor_ <= 0.0)
            return safeIn;
        const math::Double2 rawSlope = (safeIn - prev_) * math::Double2::Splat(leanFactor_);
        const math::Double2 slope = rawSlope / (math::Double2::Splat(1.0)
            + math::Abs(rawSlope) * math::Double2::Splat(invShock_));
        const math::Double2 mid = math::Double2::Splat(0.5) * (safeIn + prev_);
        prev_ = safeIn;
        return safeIn + mid * slope;
    }

    bool Enabled() const noexcept { return leanFactor_ > 0.0; }
    double LeanFactor() const noexcept { return leanFactor_; }

private:
    double lean_ = kDefaultLean;
    double leanFactor_ = 0.0;
    double invShock_ = 1.0 / kDefaultShock;
    math::Double2 prev_ = math::Double2::Splat(0.0);
};

struct NonlinearSpeakerConfig
{
    KlippelDriverConfig driver {};
    double dopplerPeakMeters = ConeDopplerCascade::kDefaultPeakMeters;
    double hornFlareHz = 0.0; // 0 disables horn throat nonlinearity
};

// Convenience stereo nonlinear loudspeaker stage combining KlippelDriverPair,
// ConeDopplerCascade, and optional HornThroatShock (flareCutoffHz > 0).
class NonlinearSpeakerPair
{
public:
    using Config = NonlinearSpeakerConfig;

    void Prepare(double sampleRate, const Config& config = {}) noexcept
    {
        driver_.Prepare(sampleRate, config.driver);
        doppler_.Prepare(sampleRate, config.dopplerPeakMeters, driver_.ForceReach());
        horn_.Prepare(sampleRate, config.hornFlareHz);
    }

    // O(1) audio-thread-safe reset.
    void Reset() noexcept
    {
        driver_.Reset();
        doppler_.Reset();
        horn_.Reset();
    }

    math::Double2 ProcessSample(math::Double2 input) noexcept
    {
        math::Double2 out = driver_.ProcessSample(input);
        out = doppler_.ProcessSample(out, driver_.Displacement());
        if (horn_.Enabled())
            out = horn_.ProcessSample(out);
        return out;
    }

    void ProcessBlock(double* left, double* right, int frames) noexcept
    {
        if (left == nullptr || right == nullptr || frames <= 0)
            return;
        for (int i = 0; i < frames; ++i)
        {
            const math::Double2 y = ProcessSample(math::Double2::Of(left[i], right[i]));
            left[i] = y[0];
            right[i] = y[1];
        }
        driver_.FlushDenormals();
        doppler_.FlushDenormals();
    }

    const KlippelDriverPair& Driver() const noexcept { return driver_; }
    const ConeDopplerCascade& Doppler() const noexcept { return doppler_; }
    const HornThroatShock& Horn() const noexcept { return horn_; }

private:
    KlippelDriverPair driver_;
    ConeDopplerCascade doppler_;
    HornThroatShock horn_;
};

} // namespace protocodus::dsp::speakers
