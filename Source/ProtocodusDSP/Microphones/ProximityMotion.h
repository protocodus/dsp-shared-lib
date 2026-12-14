#pragma once

// Exact relative cardioid/first-order proximity filter for a moving microphone
// relative to a reference calibration distance (Zadvitskiy, DAGA 2024).
//
// Acoustic physics:
//   A first-order directional microphone with pressure-gradient weight g in [0, 1]
//   (g = 0 omni, g = 0.5 cardioid, g = 1 figure-8) at angle theta and distance r
//   from a point source has spherical-wave transfer function:
//
//       H(s, r, theta) = (1 - g) + g * cos(theta) * (1 + c / (s * r))
//
//   Factoring out the far-field directional gain P = (1 - g) + g * cos(theta)
//   (for P != 0) leaves a single-pole/single-zero low-frequency proximity factor:
//
//       H_prox(s, r) = 1 + omega_p(r) / s = (s + omega_p(r)) / s
//       where omega_p(r) = (c / r) * (g * cos(theta)) / ((1 - g) + g * cos(theta)).
//
//   For a standard cardioid (g = 0.5):
//       omega_p(r, theta) = (c / r) * cos(theta) / (1 + cos(theta)),
//   which reduces on-axis (cos(theta) = 1) to omega_p = c / (2 * r).
//
//   When the microphone's reference recording is already calibrated at r_ref,
//   moving to distance r applies the exact relative first-order shelf:
//
//       H_rel(s) = H_prox(s, r) / H_prox(s, r_ref) = (s + w_cur) / (s + w_ref)
//
//   Properties:
//   - At r == r_ref: w_cur == w_ref -> H_rel(z) == 1 identically (zero delta).
//   - High-frequency asymptote (s -> inf): unity gain (0 dB).
//   - DC / low-frequency asymptote (s -> 0): gain = w_cur / w_ref = r_ref / r
//     (+6 dB per halving of distance on axis).
//   - Discretized with bilinear transform (Tustin):
//       a0 = 2 * fs + w_ref
//       b0 = (2 * fs + w_cur) / a0
//       b1 = (w_cur - 2 * fs) / a0
//       a1 = (w_ref - 2 * fs) / a0
//     Always minimum-phase and strictly stable (|a1| < 1) for w_ref > 0, fs > 0.
//
// Extracted from Respira's MicrophoneMotion.h.

#include "ProtocodusDSP/Math/Builtins.h"

namespace protocodus::dsp::microphones {

// Relative proximity first-order shelf filter (Zadvitskiy, DAGA 2024).
class ProximityMotion
{
public:
    static constexpr double kDefaultSoundSpeed = 343.0; // [spec] dry air at ~20 C (m/s)
    static constexpr double kMinDistanceMetres = 0.02;  // [estimate] 2 cm near-field safety clamp

    // Compute proximity corner angular frequency omega_p (rad/s) for a cardioid
    // (g = 0.5) at distance `metres` and incidence cosine `cosTheta`.
    // Guards the rear null (cosTheta <= -1) by clamping cosTheta >= -0.999
    // and distance >= kMinDistanceMetres.
    static double CardioidPole(double metres, double cosTheta,
                               double soundSpeed = kDefaultSoundSpeed) noexcept
    {
        return Pole(metres, cosTheta, 0.5, soundSpeed);
    }

    // Generalized first-order directional proximity corner angular frequency
    // omega_p (rad/s) for gradient weight `gradient` in [0, 1] (0 = omni,
    // 0.5 = cardioid, 1 = figure-8). Returns 0 for omni or when the far-field
    // pattern vanishes or flips sign relative to the gradient term.
    static double Pole(double metres, double cosTheta, double gradient = 0.5,
                       double soundSpeed = kDefaultSoundSpeed) noexcept
    {
        if (!math::IsFinite(metres) || !math::IsFinite(cosTheta) ||
            !math::IsFinite(gradient) || !math::IsFinite(soundSpeed) ||
            !(soundSpeed > 0.0))
        {
            return 0.0;
        }
        const double g = math::Clamp(gradient, 0.0, 1.0);
        const double c = math::Clamp(cosTheta, -1.0, 1.0);
        const double r = math::Max(metres, kMinDistanceMetres);
        const double pattern = (1.0 - g) + g * c;
        if (math::Abs(pattern) < 1.0e-3)
            return 0.0;
        const double ratio = (g * c) / pattern;
        return ratio > 0.0 ? (soundSpeed / r) * ratio : 0.0;
    }

    void Prepare(double sampleRate, double soundSpeed = kDefaultSoundSpeed) noexcept
    {
        sampleRate_ = (math::IsFinite(sampleRate) && sampleRate > 0.0) ? sampleRate : 48000.0;
        soundSpeed_ = (math::IsFinite(soundSpeed) && soundSpeed > 0.0) ? soundSpeed : kDefaultSoundSpeed;
        SetBypass();
        Reset();
    }

    void Reset() noexcept
    {
        x1_ = 0.0;
        y1_ = 0.0;
    }

    void SetBypass() noexcept
    {
        b0_ = 1.0;
        b1_ = 0.0;
        a1_ = 0.0;
        isBypass_ = true;
    }

    // Configure exact relative proximity shelf moving from reference pose
    // (refDistance, refCosTheta) to current pose (curDistance, curCosTheta).
    // When curDistance == refDistance and curCosTheta == refCosTheta (or when
    // either pole is zero), sets exact unity bypass (b0=1, b1=0, a1=0).
    void Configure(double curDistanceMetres, double curCosTheta,
                   double refDistanceMetres, double refCosTheta,
                   double gradient = 0.5) noexcept
    {
        const double wCur = Pole(curDistanceMetres, curCosTheta, gradient, soundSpeed_);
        const double wRef = Pole(refDistanceMetres, refCosTheta, gradient, soundSpeed_);
        ConfigureFromPoles(wCur, wRef);
    }

    // Configure directly from precomputed angular frequencies (rad/s).
    void ConfigureFromPoles(double wCur, double wRef) noexcept
    {
        if (!math::IsFinite(wCur) || !math::IsFinite(wRef) || !(wCur > 0.0) || !(wRef > 0.0))
        {
            SetBypass();
            return;
        }
        if (wCur == wRef)
        {
            SetBypass();
            return;
        }
        // Bilinear discretization of H(s) = (s + wCur) / (s + wRef):
        //   s = 2 * fs * (1 - z^-1) / (1 + z^-1)
        const double k = 2.0 * sampleRate_;
        const double invA0 = 1.0 / (k + wRef);
        b0_ = (k + wCur) * invA0;
        b1_ = (wCur - k) * invA0;
        a1_ = (wRef - k) * invA0;
        isBypass_ = false;
    }

    double Process(double input) noexcept
    {
        const double x = math::IsFinite(input) ? input : 0.0;
        if (isBypass_)
        {
            x1_ = x;
            y1_ = x;
            return x;
        }
        const double y = math::FlushDenormal(b0_ * x + b1_ * x1_ - a1_ * y1_);
        x1_ = x;
        y1_ = y;
        return y;
    }

    bool IsBypass() const noexcept { return isBypass_; }
    double B0() const noexcept { return b0_; }
    double B1() const noexcept { return b1_; }
    double A1() const noexcept { return a1_; }

private:
    double sampleRate_ = 48000.0;
    double soundSpeed_ = kDefaultSoundSpeed;
    double b0_ = 1.0;
    double b1_ = 0.0;
    double a1_ = 0.0;
    double x1_ = 0.0;
    double y1_ = 0.0;
    bool isBypass_ = true;
};

static_assert(alignof(ProximityMotion) <= 8, "ProximityMotion alignment must stay <= 8 bytes");

} // namespace protocodus::dsp::microphones
