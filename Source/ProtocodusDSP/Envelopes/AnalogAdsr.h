#pragma once

// Exact analog RC capacitor envelope generator and RC sample-and-hold trajectory:
//
// - AnalogAdsr / AnalogAdsrCoefficients: exact exponential RC capacitor ADSR
//   v(t + dt) = target + (v(t) - target) * exp(-dt / RC) with retrigger charge
//   continuity (NoteOn never zeroes capacitor voltage), configurable attack
//   headroom (1% default), optional finite-time silence floor (e.g. -0.02 so
//   release reaches 0 in finite time ln((v + f) / f) * RC), and optional
//   current-limited tanh differential-pair attack dv/dt = k * Vs * tanh((target - v) / Vs)
//   integrated analytically via LogSinh / AsinhExp.
//   Extracted from virtual-instrument-ceres (ceres.cpp::Envelope).
//
// - RcHoldTrajectory / RcSampleHold: exact analytical switched-capacitor
//   sample-and-hold trajectory v(t) = constant + exponential * exp(-t / tau) + slope * t
//   (on-resistance charging, bias/off-leakage droop, turn-off charge injection)
//   with cancellation-free closed-form convolution ThroughOnePole().
//   Extracted from virtual-instrument-youknow (YouKnowEnvelopeHold.h).

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"

#include <cstdint>

namespace protocodus::dsp::envelopes {

// Overflow- and cancellation-safe ln(sinh(x)) for x > 0.
inline double LogSinh(double x) noexcept
{
    if (x > 20.0)
        return x - math::kLn2 + math::Log1p(-math::Exp(-2.0 * x));
    if (x < 0.001)
    {
        const double safeX = math::Max(x, 1.0e-300);
        const double x2 = safeX * safeX;
        return math::Log(safeX) + math::Log1p(x2 / 6.0 + x2 * x2 / 120.0);
    }
    return math::Log(math::Sinh(x));
}

// Overflow- and underflow-safe asinh(exp(x)).
inline double AsinhExp(double x) noexcept
{
    if (x > 20.0)
        return x + math::kLn2;
    if (x < -20.0)
        return math::Exp(x);
    return math::Asinh(math::Exp(x));
}

struct AnalogAdsrCoefficients
{
    // Attack incremental fraction (1 - exp(-dt/RC)) via -Expm1 to preserve the
    // near-linear large-headroom limit without cancellation.
    double attackIncrement = 1.0;
    // Decay and release per-sample poles exp(-ln(1000) / (fs * duration)) (60 dB settling).
    double decayCoefficient = 0.0;
    double releaseCoefficient = 0.0;
    // Normalized step k * dt for optional current-limited tanh attack (0 when saturation <= 0).
    double currentStep = 0.0;

    // Design exact per-sample coefficients for an RC ADSR.
    // `headroom` > 0 is the overshoot fraction above peak (default 0.01 = 1% [estimate],
    // so attack reaches nominal peak from initial level in `attackSeconds` for any headroom).
    // `decaySeconds` and `releaseSeconds` denote 60 dB settling times (ln(1000) * RC).
    // `saturation` > 0 enables the optional differential-pair current-limited attack law
    // normalized so a full initial->peak attack retains its requested `attackSeconds`.
    static AnalogAdsrCoefficients Design(double sampleRate,
                                         double attackSeconds,
                                         double decaySeconds,
                                         double releaseSeconds,
                                         double headroom = 0.01,
                                         double saturation = 0.0) noexcept
    {
        const double fs = math::Max(1.0, math::IsFinite(sampleRate) ? sampleRate : 48000.0);
        const double safeHeadroom = math::Max(1.0e-6, math::IsFinite(headroom) ? headroom : 0.01);
        const double safeAttack = math::Max(1.0e-9, math::IsFinite(attackSeconds) ? attackSeconds : 1.0e-3);
        const double safeDecay = math::Max(1.0e-9, math::IsFinite(decaySeconds) ? decaySeconds : 1.0e-3);
        const double safeRelease = math::Max(1.0e-9, math::IsFinite(releaseSeconds) ? releaseSeconds : 1.0e-3);
        const double safeSat = (math::IsFinite(saturation) && saturation > 0.0) ? saturation : 0.0;

        constexpr double kLn1000 = 6.90775527898213705205; // ln(1000) for 60 dB settling
        double step = 0.0;
        if (safeSat > 0.0)
        {
            const double end = safeHeadroom / safeSat;
            // For large arguments both log(sinh) terms carry the same -ln(2) offset;
            // subtract their known separation directly to avoid cancellation.
            const double normalizedRate = end > 20.0
                ? (1.0 / safeSat)
                : (LogSinh((1.0 + safeHeadroom) / safeSat) - LogSinh(end));
            step = normalizedRate / (fs * safeAttack);
        }

        return {
            -math::Expm1(-math::Log1p(1.0 / safeHeadroom) / (fs * safeAttack)),
            math::Exp(-kLn1000 / (fs * safeDecay)),
            math::Exp(-kLn1000 / (fs * safeRelease)),
            step
        };
    }
};

// Exact RC capacitor ADSR envelope generator with continuous retriggering.
// NoteOn() starts an Attack from whatever charge the capacitor currently holds
// (never resets voltage to zero). Key-off keeps the release RC connected even
// after Idle settles, so moving `initial` continues charging smoothly.
struct AnalogAdsr
{
    enum class Stage : std::uint8_t
    {
        Idle = 0,
        Attack,
        Decay,
        Sustain,
        Release
    };

    // [sibling] Shared-board VCA-EG negative floor (-0.2 V / 10 V = -0.02):
    // placing `initial` below zero makes a linear-in-positive-voltage VCA reach
    // true silence in finite time ln((v + 0.02) / 0.02) * RC instead of an
    // asymptotic exponential tail.
    static constexpr double kDefaultSilenceFloor = -0.02;

    Stage stage = Stage::Idle;
    double voltage = 0.0;
    bool gate = false;

    void Reset(double initialVoltage = 0.0) noexcept
    {
        stage = Stage::Idle;
        voltage = math::IsFinite(initialVoltage) ? initialVoltage : 0.0;
        gate = false;
    }

    // Retrigger without discharging the integrating capacitor.
    void NoteOn() noexcept
    {
        gate = true;
        stage = Stage::Attack;
    }

    void NoteOff() noexcept
    {
        gate = false;
        if (stage != Stage::Idle)
            stage = Stage::Release;
    }

    bool IsActive() const noexcept { return stage != Stage::Idle; }

    // Advance one sample with explicit initial, peak, and sustain voltage levels.
    // Returns the raw capacitor voltage (may be negative when a silence floor
    // < 0 is used; clamp with math::Max(0.0, v) when driving a linear VCA).
    inline double Advance(double initial,
                          double peak,
                          double sustained,
                          double headroom,
                          double saturation,
                          const AnalogAdsrCoefficients& coeffs,
                          double settleTolerance = 1.0e-7) noexcept
    {
        if (stage == Stage::Attack)
            return AdvanceAttack(initial, peak, headroom, saturation,
                                 coeffs.attackIncrement, coeffs.currentStep);

        if (stage == Stage::Decay || stage == Stage::Sustain)
        {
            if (voltage == sustained)
            {
                stage = Stage::Sustain;
                return voltage;
            }
            voltage = sustained + (voltage - sustained) * coeffs.decayCoefficient;
            if (math::Abs(voltage - sustained) < settleTolerance)
            {
                voltage = sustained;
                stage = Stage::Sustain;
            }
        }
        else
        {
            if (voltage == initial)
            {
                stage = Stage::Idle;
                return voltage;
            }
            voltage = initial + (voltage - initial) * coeffs.releaseCoefficient;
            if (math::Abs(voltage - initial) < settleTolerance)
            {
                voltage = initial;
                stage = Stage::Idle;
            }
        }
        return voltage;
    }

private:
    double AdvanceAttack(double initial,
                         double peak,
                         double headroom,
                         double saturation,
                         double attackIncrement,
                         double currentStep) noexcept
    {
        const double span = math::Max(1.0e-9, math::Abs(peak - initial));
        const double target = peak + headroom * span;
        if (saturation > 0.0 && voltage < peak)
        {
            // Optional differential-pair / current-limited attack law:
            //   dv/dt = k * Vs * tanh((target - v) / Vs)
            // Integrating analytically gives:
            //   log(sinh(y_next)) = log(sinh(y)) - k * dt,  y = (target - v) / Vs.
            const double vs = saturation * span;
            const double y = (target - voltage) / vs;
            const double nextLog = LogSinh(y) - currentStep;
            const double increment = (y > 20.0 && nextLog > 20.0)
                ? currentStep
                : (y - AsinhExp(nextLog));
            voltage += vs * increment;
        }
        else
        {
            voltage += (target - voltage) * attackIncrement;
        }
        if (voltage >= peak)
        {
            voltage = peak;
            stage = gate ? Stage::Decay : Stage::Release;
        }
        return voltage;
    }
};

// Analytical RC sample-and-hold voltage trajectory over an interval:
//   v(t) = constant + exponential * exp(-t / tau) + slope * t.
// Keeping the full continuous trajectory lets downstream filters consume the
// actual charging/drooping waveform instead of zero-order endpoint sampling.
struct RcHoldTrajectory
{
    double constant = 0.0;
    double exponential = 0.0;
    double slope = 0.0;
    double tau = 1.0;

    double At(double seconds) const noexcept
    {
        return constant + exponential * math::Exp(-seconds / tau) + slope * seconds;
    }

    // Exact response at `seconds` of a unit-gain one-pole low-pass with time
    // constant `poleSeconds` starting from `initial`, driven by this trajectory.
    // Cancellation-free across tau ~= poleSeconds (l'Hopital removable singularity)
    // and both tau < poleSeconds and tau > poleSeconds regimes via math::Expm1.
    double ThroughOnePole(double initial, double seconds, double poleSeconds) const noexcept
    {
        const double decay = math::Exp(-seconds / poleSeconds);
        double transfer = 0.0;
        if (math::Abs(tau - poleSeconds) <= 1.0e-5 * poleSeconds)
        {
            const double d = seconds * (1.0 / poleSeconds - 1.0 / tau);
            transfer = (seconds / poleSeconds) * decay * (1.0 + d * (0.5 + d * (1.0 / 6.0)));
        }
        else if (tau < poleSeconds)
        {
            transfer = decay * math::Expm1(seconds * (1.0 / poleSeconds - 1.0 / tau))
                     / (1.0 - poleSeconds / tau);
        }
        else
        {
            transfer = -math::Exp(-seconds / tau)
                     * math::Expm1(seconds * (1.0 / tau - 1.0 / poleSeconds))
                     / (1.0 - poleSeconds / tau);
        }
        return constant + (initial - constant) * decay
             + exponential * transfer
             + slope * (seconds + poleSeconds * math::Expm1(-seconds / poleSeconds));
    }
};

// Switched-capacitor sample-and-hold physical circuit parameters.
struct RcHoldConfig
{
    double capacitanceFarads = 10.0e-9;     // hold capacitor C (e.g. 10 nF)
    double onResistanceOhms = 100.0;        // switch on-resistance R_ON (> 0)
    double inputBiasAmps = 0.0;             // signed buffer input bias current leaving cap
    double offLeakageAmps = 0.0;            // additional leakage current while inhibited
    double turnOffChargeCoulombs = 0.0;     // signed charge injected on switch turn-off

    bool Valid() const noexcept
    {
        // Engineering sanity bounds keeping explicit configurations finite.
        return math::IsFinite(capacitanceFarads)
            && capacitanceFarads >= 1.0e-12 && capacitanceFarads <= 1.0e-2
            && math::IsFinite(onResistanceOhms)
            && onResistanceOhms >= 1.0 && onResistanceOhms <= 1.0e9
            && math::IsFinite(inputBiasAmps) && math::Abs(inputBiasAmps) <= 1.0e-6
            && math::IsFinite(offLeakageAmps) && math::Abs(offLeakageAmps) <= 1.0e-6
            && math::IsFinite(turnOffChargeCoulombs)
            && math::Abs(turnOffChargeCoulombs) <= 1.0e-9;
    }
};

// Switched-capacitor analog sample-and-hold stage (Select -> charge through R_ON,
// Inhibit -> inject turn-off charge & droop under bias + leakage currents).
class RcSampleHold
{
public:
    void Reset(double volts = 0.0) noexcept
    {
        const double v = math::IsFinite(volts) ? volts : 0.0;
        volts_ = v;
        bus_ = v;
        selected_ = false;
    }

    void Select(double busVolts) noexcept
    {
        bus_ = math::IsFinite(busVolts) ? busVolts : 0.0;
        selected_ = true;
    }

    void Inhibit(const RcHoldConfig& config) noexcept
    {
        if (selected_ && config.capacitanceFarads > 0.0)
            volts_ += config.turnOffChargeCoulombs / config.capacitanceFarads;
        selected_ = false;
    }

    RcHoldTrajectory Trajectory(const RcHoldConfig& config) const noexcept
    {
        const double cap = math::Max(1.0e-12, config.capacitanceFarads);
        if (!selected_)
            return { volts_, 0.0, -(config.inputBiasAmps + config.offLeakageAmps) / cap, 1.0 };
        const double asymptote = bus_ - config.inputBiasAmps * config.onResistanceOhms;
        return { asymptote, volts_ - asymptote, 0.0, math::Max(1.0e-15, config.onResistanceOhms * cap) };
    }

    void Advance(const RcHoldTrajectory& trajectory, double seconds) noexcept
    {
        volts_ = trajectory.At(seconds);
    }

    double Volts() const noexcept { return volts_; }
    bool Selected() const noexcept { return selected_; }

private:
    double volts_ = 0.0;
    double bus_ = 0.0;
    bool selected_ = false;
};

} // namespace protocodus::dsp::envelopes
