// ProtocodusDSP.Envelopes: independent mathematical verification for
// AnalogAdsr (exact RC segments, retrigger continuity, finite silence floor,
// current-limited tanh attack ODE) and RcHoldTrajectory / RcSampleHold
// (exact analytical charging/droop and ThroughOnePole convolution).

#include "Check.h"

#include "ProtocodusDSP/Envelopes/AnalogAdsr.h"

#include <cmath>
#include <initializer_list>
#include <limits>

using namespace protocodus::dsp;

namespace {

void CheckAlignment()
{
    static_assert(alignof(envelopes::AnalogAdsrCoefficients) <= 8, "AnalogAdsrCoefficients alignment > 8");
    static_assert(alignof(envelopes::AnalogAdsr) <= 8, "AnalogAdsr alignment > 8");
    static_assert(alignof(envelopes::RcHoldTrajectory) <= 8, "RcHoldTrajectory alignment > 8");
    static_assert(alignof(envelopes::RcHoldConfig) <= 8, "RcHoldConfig alignment > 8");
    static_assert(alignof(envelopes::RcSampleHold) <= 8, "RcSampleHold alignment > 8");
}

void CheckLogSinhAndAsinhExp()
{
    for (double x : { 1.0e-6, 1.0e-4, 5.0e-4, 1.0e-3, 0.1, 1.0, 5.0, 19.9, 20.1, 50.0, 200.0 })
    {
        const double got = envelopes::LogSinh(x);
        const double ref = x > 30.0 ? (x - std::log(2.0)) : std::log(std::sinh(x));
        CHECK(std::isfinite(got));
        CHECK(std::fabs(got - ref) <= 1.0e-12 * (1.0 + std::fabs(ref)));
    }
    for (double x : { -100.0, -25.0, -19.9, -1.0, 0.0, 1.0, 19.9, 20.1, 50.0, 200.0 })
    {
        const double got = envelopes::AsinhExp(x);
        const double ref = x > 30.0 ? (x + std::log(2.0)) : std::asinh(std::exp(x));
        CHECK(std::isfinite(got));
        CHECK(std::fabs(got - ref) <= 1.0e-12 * (1.0 + std::fabs(ref)));
    }
    // Exact identity: sinh(asinh(exp(z))) = exp(z) => LogSinh(AsinhExp(z)) == z.
    for (double z : { -15.0, -2.0, 0.0, 2.0, 15.0, 40.0 })
    {
        const double y = envelopes::AsinhExp(z);
        CHECK(std::fabs(envelopes::LogSinh(y) - z) < 1.0e-11);
    }
}

void CheckAnalogAdsr()
{
    const double fs = 48000.0;

    // 1. Exact RC attack timing across varied headroom fractions (0.001 to 10.0)
    //    and sample rates (44.1 kHz, 48 kHz, 96 kHz, 192 kHz):
    //    starting from initial = 0, attack reaches peak = 1.0 at exact attackSec.
    for (double rate : { 44100.0, 48000.0, 96000.0, 192000.0 })
    {
        for (double headroom : { 0.001, 0.01, 0.25, 2.0, 10.0 })
        {
            const double attackSec = 0.025;
            const int expectedSamples = static_cast<int>(std::lround(attackSec * rate));
            const auto c = envelopes::AnalogAdsrCoefficients::Design(rate, attackSec, 0.05, 0.1, headroom, 0.0);
            envelopes::AnalogAdsr env;
            env.Reset(0.0);
            env.NoteOn();
            int peakSample = -1;
            for (int n = 1; n <= expectedSamples + 100; ++n)
            {
                const double v = env.Advance(0.0, 1.0, 0.4, c);
                if (peakSample < 0 && env.stage == envelopes::AnalogAdsr::Stage::Decay)
                {
                    peakSample = n;
                    CHECK(v == 1.0);
                }
            }
            CHECK(peakSample >= expectedSamples - 1 && peakSample <= expectedSamples + 1);
        }
    }

    // 2. Exact 60 dB decay & release settling (v(t) = target + (v0 - target) * 10^(-3 * t / dur)).
    {
        const double decaySec = 0.08;
        const double releaseSec = 0.12;
        const auto c = envelopes::AnalogAdsrCoefficients::Design(fs, 0.005, decaySec, releaseSec, 0.01, 0.0);
        envelopes::AnalogAdsr env;
        env.Reset(0.0);
        env.NoteOn();
        // Run to peak.
        for (int n = 0; n < 300 && env.stage == envelopes::AnalogAdsr::Stage::Attack; ++n)
            env.Advance(0.0, 1.0, 0.25, c);
        CHECK(env.stage == envelopes::AnalogAdsr::Stage::Decay);
        const int decaySamples = static_cast<int>(std::lround(decaySec * fs));
        for (int n = 0; n < decaySamples; ++n)
            env.Advance(0.0, 1.0, 0.25, c);
        // After exactly decaySec, remaining distance to sustain 0.25 is (1.0 - 0.25) / 1000 = 0.00075.
        CHECK(std::fabs((env.voltage - 0.25) - 0.75 * 1.0e-3) < 1.0e-6);

        // Retrigger continuity: NoteOn() does NOT reset voltage to 0!
        const double beforeRetrig = env.voltage;
        env.NoteOn();
        CHECK(env.stage == envelopes::AnalogAdsr::Stage::Attack);
        CHECK(env.voltage == beforeRetrig);
        const double firstStep = env.Advance(0.0, 1.0, 0.25, c);
        CHECK(firstStep > beforeRetrig);

        // Retrigger continuity when current voltage is ALREADY >= new peak:
        // must transition smoothly to Decay without snapping down to peak!
        env.voltage = 0.8;
        env.stage = envelopes::AnalogAdsr::Stage::Sustain;
        env.NoteOn();
        const double vAbovePeak = env.Advance(0.0, 0.5, 0.3, c);
        CHECK(env.stage == envelopes::AnalogAdsr::Stage::Decay);
        CHECK(vAbovePeak < 0.8 && vAbovePeak > 0.79); // smooth 1-sample decay step, zero snap!

        // Hostile NaN peak / initial / sustained never latches NaN into capacitor state.
        const double nan = std::numeric_limits<double>::quiet_NaN();
        env.NoteOn();
        const double vNan = env.Advance(nan, nan, nan, c);
        CHECK(std::isfinite(vNan));
        const double vRec = env.Advance(0.0, 1.0, 0.4, c);
        CHECK(std::isfinite(vRec));

        // Release to negative silence floor reaches true zero in finite time:
        // t_zero = ln((v0 + floor) / floor) * (releaseSec / ln(1000)).
        env.voltage = 0.5;
        env.stage = envelopes::AnalogAdsr::Stage::Sustain;
        env.NoteOff();
        CHECK(env.stage == envelopes::AnalogAdsr::Stage::Release);
        const double floor = envelopes::AnalogAdsr::kDefaultSilenceFloor; // -0.02
        const double expectedZeroSec = std::log((0.5 - floor) / (-floor)) * (releaseSec / std::log(1000.0));
        int zeroCrossSample = -1;
        for (int n = 1; n <= 40000; ++n)
        {
            const double v = env.Advance(floor, 1.0, 0.25, c);
            if (zeroCrossSample < 0 && v <= 0.0)
                zeroCrossSample = n;
        }
        CHECK(zeroCrossSample > 0);
        CHECK(std::fabs(static_cast<double>(zeroCrossSample) / fs - expectedZeroSec) < 2.0 / fs);
        CHECK(env.stage == envelopes::AnalogAdsr::Stage::Idle);
        CHECK(env.voltage == floor);
    }

    // 3. Current-limited tanh differential-pair attack:
    //    matches fine-grid RK4 integration of dv/dt = k * Vs * tanh((target - v) / Vs)
    //    AND preserves the exact requested attack duration!
    for (double saturation : { 0.05, 0.25, 1.0 })
    {
        const double headroom = 0.02;
        const double attackSec = 0.020; // 960 samples at 48 kHz
        const auto c = envelopes::AnalogAdsrCoefficients::Design(fs, attackSec, 0.05, 0.05, headroom, saturation);
        envelopes::AnalogAdsr env;
        env.Reset(0.0);
        env.NoteOn();

        const double target = 1.0 + headroom;
        const double vs = saturation;
        const double kDt = c.currentStep;
        double vRef = 0.0;
        double maxOdeErr = 0.0;
        int peakSample = -1;
        for (int n = 1; n <= 1200; ++n)
        {
            const double vGot = env.Advance(0.0, 1.0, 0.5, c);
            // Advance fine-grid RK4 (16 substeps) while below peak.
            if (peakSample < 0)
            {
                const double h = kDt / 16.0;
                for (int s = 0; s < 16; ++s)
                {
                    auto rhs = [&](double v) { return vs * std::tanh((target - v) / vs); };
                    const double k1 = rhs(vRef);
                    const double k2 = rhs(vRef + 0.5 * h * k1);
                    const double k3 = rhs(vRef + 0.5 * h * k2);
                    const double k4 = rhs(vRef + h * k3);
                    vRef += (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
                }
                if (env.stage == envelopes::AnalogAdsr::Stage::Decay)
                    peakSample = n;
                else
                    maxOdeErr = std::fmax(maxOdeErr, std::fabs(vGot - vRef));
            }
        }
        CHECK(peakSample >= 959 && peakSample <= 961);
        CHECK(maxOdeErr < 1.0e-11);
    }
}

void CheckRcHoldTrajectory()
{
    envelopes::RcHoldConfig cfg {};
    cfg.capacitanceFarads = 10.0e-9;
    cfg.onResistanceOhms = 250.0;
    cfg.inputBiasAmps = 2.0e-9;
    cfg.offLeakageAmps = 5.0e-9;
    cfg.turnOffChargeCoulombs = -1.5e-12;
    CHECK(cfg.Valid());

    envelopes::RcSampleHold sh;
    sh.Reset(0.0);
    CHECK(!sh.Selected() && sh.Volts() == 0.0);

    // Charging phase: tau = R * C = 2.5 us, asymptote = bus - I_bias * R_ON.
    sh.Select(5.0);
    CHECK(sh.Selected());
    const auto chargeTraj = sh.Trajectory(cfg);
    CHECK(std::fabs(chargeTraj.tau - 2.5e-6) < 1.0e-15);
    const double expectedAsym = 5.0 - 2.0e-9 * 250.0;
    CHECK(std::fabs(chargeTraj.constant - expectedAsym) < 1.0e-15);
    sh.Advance(chargeTraj, 2.5e-6);
    CHECK(std::fabs(sh.Volts() - expectedAsym * (1.0 - std::exp(-1.0))) < 1.0e-12);

    // Turn-off charge injection & droop phase.
    const double beforeInhibit = sh.Volts();
    sh.Inhibit(cfg);
    CHECK(!sh.Selected());
    CHECK(std::fabs(sh.Volts() - (beforeInhibit + cfg.turnOffChargeCoulombs / cfg.capacitanceFarads)) < 1.0e-15);
    const auto holdTraj = sh.Trajectory(cfg);
    const double expectedSlope = -(cfg.inputBiasAmps + cfg.offLeakageAmps) / cfg.capacitanceFarads;
    CHECK(std::fabs(holdTraj.slope - expectedSlope) < 1.0e-15);
    sh.Advance(holdTraj, 0.01);
    CHECK(std::fabs(sh.Volts() - (beforeInhibit + cfg.turnOffChargeCoulombs / cfg.capacitanceFarads + expectedSlope * 0.01)) < 1.0e-12);

    // ThroughOnePole exact analytical verification across all tau/poleSeconds regimes
    // including inside and just outside the |x| = 1e-4 series boundary.
    for (double tau : { 0.0005, 0.002 * (1.0 - 1.0e-4), 0.002 * (1.0 - 5.0e-5), 0.002, 0.002 * (1.0 + 1.0e-10), 0.002 * (1.0 + 5.0e-5), 0.002 * (1.0 + 1.0e-4), 0.008 })
    {
        const envelopes::RcHoldTrajectory traj { 1.25, -0.85, -3.5, tau };
        const double pole = 0.002;
        const double duration = 0.003;
        const double initial = 0.4;
        const double exact = traj.ThroughOnePole(initial, duration, pole);

        // Independent 4000-step RK4 integration of dy/dt = (v(t) - y) / pole.
        constexpr int kSteps = 4000;
        const double dt = duration / kSteps;
        double y = initial;
        for (int i = 0; i < kSteps; ++i)
        {
            const double t = i * dt;
            auto rhs = [&](double tt, double yy) { return (traj.At(tt) - yy) / pole; };
            const double k1 = rhs(t, y);
            const double k2 = rhs(t + 0.5 * dt, y + 0.5 * dt * k1);
            const double k3 = rhs(t + 0.5 * dt, y + 0.5 * dt * k2);
            const double k4 = rhs(t + dt, y + dt * k3);
            y += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        }
        CHECK(std::fabs(exact - y) < 1.0e-12);
    }
    // Default RcHoldConfig requires explicit R_ON > 0.
    envelopes::RcHoldConfig defaultCfg {};
    CHECK(!defaultCfg.Valid());
}

} // namespace

int main()
{
    CheckAlignment();
    CheckLogSinhAndAsinhExp();
    CheckAnalogAdsr();
    CheckRcHoldTrajectory();
    return protocodus::dsp::testing::Finish("ProtocodusDSP.Envelopes");
}
