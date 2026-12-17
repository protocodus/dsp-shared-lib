// ProtocodusDSP.Control: independent mathematical checks for LinearRamp, Slew,
// ApplySlewedGain, OnePoleSmoother, SettlingGlide, BatchGlide, TriangularSmoother, QuinticGlide,
// PendingCrossfader, and ControlCurve (Linear/Log/Stepped/Sigmoid).

#include "Check.h"

#include "ProtocodusDSP/Control/AperiodicPattern.h"
#include "ProtocodusDSP/Control/Arpeggiator.h"
#include "ProtocodusDSP/Control/ControlCurve.h"
#include "ProtocodusDSP/Control/CrossfadeCurves.h"
#include "ProtocodusDSP/Control/Drift.h"
#include "ProtocodusDSP/Control/DyadicWarp.h"
#include "ProtocodusDSP/Control/Smoother.h"
#include "ProtocodusDSP/Control/StereoRouter.h"
#include "ProtocodusDSP/Control/Temperament.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

using namespace protocodus::dsp;

namespace {

void CheckAlignment()
{
    static_assert(alignof(control::LinearRamp) <= 8, "LinearRamp alignment > 8");
    static_assert(alignof(control::OnePoleSmoother) <= 8, "OnePoleSmoother alignment > 8");
    static_assert(alignof(control::BatchGlide) <= 8, "BatchGlide alignment > 8");
    static_assert(alignof(control::TriangularSmoother<>) <= 8, "TriangularSmoother alignment > 8");
    static_assert(alignof(control::QuinticGlide) <= 8, "QuinticGlide alignment > 8");
    static_assert(alignof(control::PendingCrossfader<double>) <= 8, "PendingCrossfader alignment > 8");
    static_assert(alignof(control::OuProcess) <= 8, "OuProcess alignment > 8");
    static_assert(alignof(control::LeakyIntegral) <= 8, "LeakyIntegral alignment > 8");
    static_assert(alignof(control::UnitDrift2) <= 8, "UnitDrift2 alignment > 8");
    static_assert(alignof(control::PhysiologicalTremor) <= 8, "PhysiologicalTremor alignment > 8");
    static_assert(alignof(control::Wander) <= 8, "Wander alignment > 8");
    static_assert(alignof(control::WanderPair) <= 8, "WanderPair alignment > 8");
    static_assert(alignof(control::CubicSplineDrift) <= 8, "CubicSplineDrift alignment > 8");
    static_assert(alignof(control::TemperamentSpec) <= 8, "TemperamentSpec alignment > 8");
    static_assert(alignof(control::CrossfadeGains) <= 8, "CrossfadeGains alignment > 8");
    static_assert(alignof(control::Arpeggiator) <= 8, "Arpeggiator alignment > 8");
    static_assert(alignof(control::DyadicWarp<64>) <= 8, "DyadicWarp alignment > 8");
    static_assert(alignof(control::BoxSum<double, 64>) <= 8, "BoxSum alignment > 8");
    static_assert(alignof(control::BoxStackFilter<double, 64, 4>) <= 8, "BoxStackFilter alignment > 8");
}

void CheckLinearRamp()
{
    static_assert(sizeof(control::LinearRampT<float>) == 4 * sizeof(float));
    control::LinearRampT<float> speed;
    speed.AimNext(1.0f, 1);
    CHECK(speed.value == 0.0f && speed.target == 1.0f && !speed.Settled());
    speed.AimNext(0.7f, 13);
    float reference = 0.0f;
    for (int i = 0; i < 7; ++i)
    {
        reference += 0.7f / 13.0f;
        CHECK(speed.Next() == reference);
    }
    const float step = -reference / 7.0f;
    speed.AimNext(0.0f, 7);
    for (int i = 0; i < 6; ++i)
    {
        reference += step;
        CHECK(speed.Next() == reference);
    }
    CHECK(speed.Next() == 0.0f && speed.Settled());
    speed.AimNext(0.1f, 1);
    CHECK(speed.Next() == 0.1f && speed.Settled());
    speed.AimNext(0.4f, 0);
    CHECK(speed.value == 0.4f && speed.Settled());

    control::LinearRamp ramp;
    ramp.Aim(1.0, 1);
    CHECK(ramp.value == 1.0 && ramp.Settled());
    ramp.Snap(0.25);
    CHECK(ramp.Settled() && ramp.Next() == 0.25);

    ramp.Aim(1.25, 10);
    CHECK(!ramp.Settled());
    double prev = 0.25;
    for (int i = 1; i <= 10; ++i)
    {
        const double v = ramp.Next();
        const double expected = 0.25 + 0.1 * static_cast<double>(i);
        CHECK(std::fabs(v - expected) < 1.0e-12);
        CHECK(v > prev);
        prev = v;
    }
    CHECK(ramp.Settled() && ramp.Next() == 1.25);
}

void CheckSlew()
{
    CHECK(control::Slew(0.75, 0.0, 0.125) == 0.625);
    CHECK(control::Slew(0.75, 1.0, 0.0) == 0.75);
    CHECK(control::Slew(1.0f, 0.001f, 1.0f) == 0.001f);

    // Three steps down, two back up, then down to silence. Landing on
    // zero in the last call must silence its remaining frames.
    float left[15], right[15];
    std::fill_n(left, 15, 2.0f);
    std::fill_n(right, 15, -3.0f);
    float gain = 1.0f;
    const auto fade = [&](int start, std::size_t count, float target) {
        float* channels[] { left + start, right + start };
        control::ApplySlewedGain(channels, count, gain, target, 0.125f);
    };
    fade(0, 0, 0.0f);
    CHECK(gain == 1.0f);
    fade(0, 3, 0.0f);
    fade(3, 2, 1.0f);
    fade(5, 10, 0.0f);
    CHECK(gain == 0.0f);
    constexpr int eighths[] { 7, 6, 5, 6, 7, 6, 5, 4, 3, 2, 1, 0, 0, 0, 0 };
    for (int i = 0; i < 15; ++i)
    {
        const float expected = static_cast<float>(eighths[i]) / 8.0f;
        CHECK(left[i] == 2.0f * expected);
        CHECK(right[i] == -3.0f * expected);
    }

    // Compare against the original per-sample gate across irregular host
    // ranges, including 64-frame switches and 5 ms fades at 44.1 and 192 kHz.
    for (float step : { 1.0f / 64, 1.0f / 220.5f, 1.0f / 960 })
    {
        float actual = 1.0f, reference = 1.0f;
        for (int batch = 0; batch < 41; ++batch)
        {
            const float target = (batch == 1 || batch >= 21) ? 1.0f : 0.0f;
            for (std::size_t frames : { 1u, 13u, 50u })
            {
                float audio[4][50];
                for (auto& channel : audio)
                    std::fill_n(channel, frames, 1.0f);
                float* channels[] { audio[0], audio[1], audio[2], audio[3] };
                control::ApplySlewedGain(channels, frames, actual, target, step);
                for (std::size_t i = 0; i < frames; ++i)
                {
                    reference += std::clamp(target - reference, -step, step);
                    for (auto& channel : audio)
                        CHECK(channel[i] == reference);
                }
                CHECK(actual == reference);
            }
        }
        CHECK(actual == 1.0f);
    }
}

void CheckOnePoleSmootherAndSettlingGlide()
{
    const double fs = 48000.0;
    const double tauMs = 15.0;
    control::OnePoleSmoother sm;
    sm.Prepare(fs, tauMs, 0.0);
    sm.SetTarget(1.0);

    // Closed-form step response: 1 - exp(-n / tauSamples).
    const double tauSamples = tauMs * 0.001 * fs;
    const double expectedCoeff = std::exp(-1.0 / tauSamples);
    CHECK(std::fabs(sm.coeff - expectedCoeff) < 1.0e-15);
    for (int n = 1; n <= 1000; ++n)
    {
        const double got = sm.Next();
        const double want = 1.0 - std::exp(-static_cast<double>(n) / tauSamples);
        CHECK(std::fabs(got - want) < 1.0e-12);
    }

    // Denormal floor flush when decaying toward 0.
    sm.SetTarget(0.0);
    for (int n = 0; n < 200000; ++n)
        (void)sm.Next();
    CHECK(sm.Next() == 0.0);

    // SettlingGlide snaps float followers even when step < 1 ULP.
    float fVal = 0.0f;
    const float fTarget = 1.0f;
    const float fSmooth = 1.0e-7f; // Too small to move 0.9f by 1 ULP near target
    fVal = 0.99999f;
    for (int i = 0; i < 16; ++i)
        fVal = control::SettlingGlide(fVal, fTarget, fSmooth);
    CHECK(fVal == fTarget);

    // Monotonic approach from above and below.
    float v = 0.0f;
    for (int i = 0; i < 4000; ++i)
        v = control::SettlingGlide(v, 1.0f, 0.01f);
    CHECK(v == 1.0f);
}

void CheckBatchGlide()
{
    control::BatchGlide glide;
    glide.Snap(0.0);
    CHECK(glide.Settled());

    const double coeff = control::BatchGlide::CoefficientForSamples(240.0);
    CHECK(std::fabs(coeff - (1.0 - std::exp(-1.0 / 240.0))) < 1.0e-15);

    // Monotonic S-curve with zero overshoot and exact target snap.
    glide.Retarget(1.0, 64);
    CHECK(!glide.Settled());
    double prev = 0.0;
    double maxSlope = 0.0;
    for (int i = 0; i < 10000; ++i)
    {
        const double v = glide.Advance(coeff);
        CHECK(v >= prev - 1.0e-15);
        CHECK(v <= 1.0 + 1.0e-15);
        maxSlope = std::fmax(maxSlope, v - prev);
        prev = v;
    }
    CHECK(glide.Settled() && glide.value == 1.0);
    CHECK(maxSlope > 0.0);

    // Mid-glide retarget preserves current output without jump discontinuity.
    glide.Snap(0.0);
    glide.Retarget(1.0, 32);
    for (int i = 0; i < 100; ++i)
        (void)glide.Advance(coeff);
    const double before = glide.value;
    glide.Retarget(0.25, 32);
    const double after = glide.Advance(coeff);
    CHECK(std::fabs(after - before) < 0.02);

    // Large targets land exactly. The stages once stalled about 6e-11 short of
    // 1000 (more than the 1e-12 tolerance) and the glide kept moving forever.
    for (double target : { 100.0, 1000.0, 4500.0, 1.0e6, -2.0e4 })
    {
        control::BatchGlide big;
        big.Snap(0.0);
        big.Retarget(target, 64);
        const double c48 = control::BatchGlide::CoefficientForSamples(48.0);
        int n = 0;
        for (; n < 48000 && !big.Settled(); ++n)
            (void)big.Advance(c48);
        CHECK(big.Settled() && big.value == target);
        CHECK(big.stages[0] == target && big.stages[1] == target && big.stages[2] == target);
        CHECK(big.Advance(c48) == target);
    }
}

void CheckTriangularSmoother()
{
    const double fs = 48000.0;
    control::TriangularSmoother<> sm(fs, 0.005, 0.0f);
    CHECK(sm.HalfLength() == 240);
    CHECK(sm.WindowSamples() == 479);
    CHECK(sm.SettledAt(0.0f));

    // Step from 0 to 1: impulse response of two length-L boxcars is a triangle;
    // step response is monotonic S-curve reaching exact 1.0f at WindowSamples().
    std::vector<double> diffs;
    float prev = 0.0f;
    for (std::size_t i = 0; i < sm.WindowSamples(); ++i)
    {
        const float v = sm.Next(1.0f);
        CHECK(v >= prev);
        diffs.push_back(static_cast<double>(v - prev));
        prev = v;
    }
    CHECK(sm.SettledAt(1.0f));
    CHECK(sm.Next(1.0f) == 1.0f);

    // Slope starts near 0, peaks at center, returns near 0 at end (zero slope jump).
    CHECK(diffs.front() < 1.0e-4);
    CHECK(diffs.back() < 1.0e-4);
    const double midDiff = diffs[sm.HalfLength() - 1];
    CHECK(std::fabs(midDiff - 1.0 / static_cast<double>(sm.HalfLength())) < 1.0e-5);
}

void CheckQuinticGlide()
{
    // Boundary conditions of quintic polynomial & derivative.
    CHECK(control::QuinticStep(0.0) == 0.0);
    CHECK(control::QuinticStep(0.5) == 0.5);
    CHECK(control::QuinticStep(1.0) == 1.0);
    CHECK(control::QuinticDerivative(0.0) == 0.0);
    CHECK(control::QuinticDerivative(1.0) == 0.0);
    CHECK(std::fabs(control::QuinticDerivative(0.5) - 1.875) < 1.0e-14);

    // Finite-difference check of QuinticDerivative vs QuinticStep.
    const double eps = 1.0e-6;
    for (double u : { 0.1, 0.25, 0.5, 0.75, 0.9 })
    {
        const double fd = (control::QuinticStep(u + eps) - control::QuinticStep(u - eps)) / (2.0 * eps);
        CHECK(std::fabs(fd - control::QuinticDerivative(u)) < 1.0e-9);
    }

    control::QuinticGlide qg;
    qg.Snap(-1.0);
    qg.Retarget(3.0, 100);
    double prev = -1.0;
    for (int i = 0; i < 100; ++i)
    {
        const double v = qg.Next();
        CHECK(v >= prev);
        prev = v;
    }
    CHECK(qg.Settled() && qg.Next() == 3.0);

    // The n-th sample lands, for every n: n steps of 1/n once fell just short
    // of 1 (n = 7, 10, 30, 480) and took n + 1.
    for (int n = 2; n <= 4096; ++n)
    {
        qg.Snap(0.0);
        qg.Retarget(1.0, n);
        for (int i = 1; i < n; ++i)
        {
            const double v = qg.Next();
            CHECK(!qg.Settled() && v < 1.0);
        }
        CHECK(qg.Next() == 1.0 && qg.Settled());
    }
}

void CheckLiveChanges()
{
    control::StateCrossfade<double> path;
    path.Prepare(1000, 0.004);
    double live = 1.0;
    auto read = [&]() { return path.Process(live, [](double& s) { return s; }); };
    auto change = [&](double s) { path.BeforeChange(live); live = s; };
    change(2.0);
    CHECK(read() == 2.0);
    change(3.0);
    change(4.0);
    CHECK(read() == 2.3125);
    change(5.0);
    CHECK(read() == 3.0);
    change(6.0);
    CHECK(read() == 3.6875);
    CHECK(read() == 4.0);
    change(8.0);
    CHECK(read() == 4.625);
    path.Reset();
    CHECK(read() == 8.0);

    control::SourceSwitch source;
    source.Reset();
    source.Start(4);
    CHECK(source.Process(1.0) == 1.0);
    source.Start(4);
    CHECK(source.Process(-1.0) > 0.7);
    CHECK(source.Process(-1.0) == 0.0);
    source.Start(2);
    CHECK(source.Process(1.0) == 0.5);
    CHECK(source.Process(1.0) == 1.0);
}

void CheckPendingCrossfader()
{
    struct Settings { double gain = 1.0; int mode = 0; };
    control::PendingCrossfader<Settings> xf;
    xf.next = { 0.5, 1 };
    xf.Prepare(48000.0, 0.010); // 480 samples
    CHECK(xf.Settled() && !xf.Fading() && xf.From().gain == 0.5 && xf.To().gain == 0.5);

    // Start first fade to gain = 1.0, mode = 2.
    xf.next = { 1.0, 2 };
    xf.Request();
    CHECK(xf.ReadyToStart());

    CHECK(xf.Tick());
    CHECK(xf.Started() && xf.Fading());
    CHECK(xf.From().gain == 0.5 && xf.To().gain == 1.0);

    // Queue a second change mid-fade: must NOT disturb the active fade!
    xf.next = { 0.25, 3 };
    xf.Request();
    CHECK(xf.To().gain == 1.0 && xf.To().mode == 2);

    double prevW = xf.Weight();
    int ticks = 1;
    while (xf.Fading())
    {
        CHECK(xf.Tick());
        ++ticks;
        CHECK(xf.Weight() >= prevW);
        prevW = xf.Weight();
    }
    CHECK(ticks == 480);
    CHECK(xf.Weight() == 1.0);
    CHECK(xf.ReadyToStart()); // Pending change starts on next Tick().

    CHECK(xf.Tick());
    CHECK(xf.Started());
    CHECK(xf.From().gain == 1.0 && xf.To().gain == 0.25 && xf.To().mode == 3);
    while (xf.Fading())
        (void)xf.Tick();
    CHECK(xf.Settled() && xf.Weight() == 1.0 && xf.To().gain == 0.25);
    CHECK(!xf.Tick());
}

void CheckControlCurves()
{
    using control::ControlCurve;
    using control::ControlRange;

    // Linear round-trip.
    {
        const ControlRange r { -24.0, 24.0, 0.0, 0, ControlCurve::Linear };
        for (double n : { 0.0, 0.25, 0.5, 0.75, 1.0 })
        {
            const double phys = control::FromNormalized(r, n);
            CHECK(std::fabs(phys - (-24.0 + 48.0 * n)) < 1.0e-12);
            CHECK(std::fabs(control::ToNormalized(r, phys) - n) < 1.0e-12);
        }
    }

    // Log round-trip against std::pow / std::log.
    {
        const ControlRange r { 500.0, 16000.0, 1000.0, 0, ControlCurve::Log };
        for (double n : { 0.0, 0.1, 0.37, 0.5, 0.85, 1.0 })
        {
            const double phys = control::FromNormalized(r, n);
            const double expected = 500.0 * std::pow(16000.0 / 500.0, n);
            CHECK(std::fabs(phys - expected) < 1.0e-9);
            CHECK(std::fabs(control::ToNormalized(r, phys) - n) < 1.0e-12);
        }
    }

    // Stepped round-trip.
    {
        const ControlRange r { 0.0, 7.0, 0.0, 8, ControlCurve::Stepped };
        for (int s = 0; s < 8; ++s)
        {
            const double n = static_cast<double>(s) / 7.0;
            CHECK(control::FromNormalized(r, n) == static_cast<double>(s));
            CHECK(std::fabs(control::ToNormalized(r, static_cast<double>(s)) - n) < 1.0e-12);
        }
    }

    // Sigmoid endpoints, midpoint, symmetry, and InverseSigmoid round-trip.
    {
        CHECK(control::Sigmoid(0.0) == 0.0);
        CHECK(control::Sigmoid(0.5) == 0.5);
        CHECK(control::Sigmoid(1.0) == 1.0);
        const ControlRange r { 0.0, 1.0, 0.005, 0, ControlCurve::Sigmoid };
        for (double n : { 0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0 })
        {
            const double phys = control::FromNormalized(r, n);
            CHECK(std::fabs(control::Sigmoid(n) + control::Sigmoid(1.0 - n) - 1.0) < 1.0e-14);
            CHECK(std::fabs(control::ToNormalized(r, phys) - n) < 1.0e-12);
        }
        // NaN clamping to fallback/0.
        const double nan = std::numeric_limits<double>::quiet_NaN();
        CHECK(control::FromNormalized(r, nan) == 0.0);
        CHECK(std::fabs(control::ToNormalized(r, nan) - control::ToNormalized(r, 0.005)) < 1.0e-12);
    }
}

void CheckDriftSuite()
{
    // 1. OuProcess & LeakyIntegral: stationary RMS matches analytical predictions.
    {
        control::OuProcess ou;
        control::LeakyIntegral leak;
        const double dt = 16.0 / 48000.0;
        const double sigma = 0.02;
        ou.Prepare(dt, 4.0);
        leak.Prepare(dt, 0.5);
        math::Random rng(0x123456789abcdef0ull);
        double ouSq = 0.0, leakSq = 0.0;
        constexpr int kWarm = 10000;
        constexpr int kMeas = 120000;
        for (int i = 0; i < kWarm + kMeas; ++i)
        {
            const double e = ou.Next(sigma, rng);
            const double d = leak.Next(e);
            if (i >= kWarm)
            {
                ouSq += e * e;
                leakSq += d * d;
            }
        }
        const double ouRms = std::sqrt(ouSq / kMeas);
        const double leakRms = std::sqrt(leakSq / kMeas);
        const double expectedLeak = leak.StationarySigma(sigma, ou.tau);
        CHECK(std::fabs(ouRms / sigma - 1.0) < 0.12);
        CHECK(std::fabs(leakRms / expectedLeak - 1.0) < 0.20);
        ou.Reset();
        leak.Reset();
        CHECK(ou.value == 0.0 && leak.value == 0.0);
    }

    // 2. UnitDrift2 & PhysiologicalTremor: unit RMS for unit-variance white input + clamping.
    {
        control::UnitDrift2 drift;
        control::PhysiologicalTremor tremor;
        drift.Prepare(0.65, 200.0);
        tremor.Prepare(6.5, 3.5, 200.0);
        math::Random rng(0x6c696665u);
        double dSq = 0.0, tSq = 0.0, tMean = 0.0;
        constexpr int kWarm = 5000;
        constexpr int kMeas = 150000;
        const double sqrt3 = std::sqrt(3.0);
        for (int i = 0; i < kWarm + kMeas; ++i)
        {
            const double draw = sqrt3 * rng.Bipolar(); // exact unit variance
            const double d = drift.Process(draw, 0.0);
            const double t = tremor.Process(draw, 0.0);
            if (i >= kWarm)
            {
                dSq += d * d;
                tSq += t * t;
                tMean += t;
            }
        }
        CHECK(std::fabs(std::sqrt(dSq / kMeas) - 1.0) < 0.12);
        CHECK(std::fabs(std::sqrt(tSq / kMeas) - 1.0) < 0.10);
        CHECK(std::fabs(tMean / kMeas) < 0.02);

        // Symmetric clamp guarantee.
        drift.Reset();
        tremor.Reset();
        for (int i = 0; i < 4000; ++i)
        {
            const double draw = 10.0 * rng.Bipolar();
            const double d = drift.Process(draw, 1.5);
            const double t = tremor.Process(draw, 1.5);
            CHECK(d >= -1.5 && d <= 1.5);
            CHECK(t >= -1.5 && t <= 1.5);
        }
    }

    // 3. Wander & WanderPair: exact bit-for-bit lane parity and Reset() determinism.
    {
        control::Wander w0, w1;
        control::WanderPair wp;
        w0.Init(0x13579bdfu, 17, 0.04);
        w1.Init(0x2468ace0u, 29, 0.025);
        wp.Init(0x13579bdfu, 17, 0.04, 0x2468ace0u, 29, 0.025);
        std::vector<math::Double2> firstRun;
        firstRun.reserve(2000);
        for (int i = 0; i < 2000; ++i)
        {
            const double s0 = w0.Next();
            const double s1 = w1.Next();
            const math::Double2 p = wp.Next();
            CHECK(std::fabs(p[0] - s0) < 1.0e-14);
            CHECK(std::fabs(p[1] - s1) < 1.0e-14);
            CHECK(p[0] >= -2.0 && p[0] <= 2.0 && p[1] >= -2.0 && p[1] <= 2.0);
            firstRun.push_back(p);
        }
        wp.Reset();
        for (int i = 0; i < 2000; ++i)
        {
            const math::Double2 p = wp.Next();
            CHECK(p[0] == firstRun[static_cast<std::size_t>(i)][0]);
            CHECK(p[1] == firstRun[static_cast<std::size_t>(i)][1]);
        }
    }

    // 4. CubicSplineDrift: convex-hull non-overshoot [-1, 1], C^2 continuity, block-size invariance.
    {
        control::CubicSplineDrift a(48000.0);
        control::CubicSplineDrift b(48000.0);
        a.Reset(99u);
        b.Reset(99u);
        a.SetRate(2.0);
        b.SetRate(2.0);

        // SetSeed with same seed is exact no-op; Value() is const and repeatable.
        const auto v0 = a.Value();
        a.SetSeed(99u);
        CHECK(a.Value() == v0);

        // Block-size invariance across irregular chunks + strict [-1, 1] bounds + C^2 smoothness.
        const std::size_t chunks[] = { 1, 7, 13, 64, 257, 1000, 3001 };
        std::size_t totalFrames = 0;
        double prev = static_cast<double>(a.Value()[0]);
        double prevSlope = 0.0;
        bool havePrevSlope = false;
        double maxSecondDiff = 0.0;
        for (int rep = 0; rep < 30; ++rep)
        {
            if (rep == 10)
            {
                a.SetRate(0.5);
                b.SetRate(0.5);
            }
            if (rep == 20)
            {
                a.SetRate(std::numeric_limits<double>::quiet_NaN()); // falls back to 0.2 Hz
                b.SetRate(0.2);
            }
            for (std::size_t chunk : chunks)
            {
                a.Advance(chunk);
                for (std::size_t f = 0; f < chunk; ++f)
                {
                    b.Advance(1);
                    const auto vb = b.Value();
                    for (float axis : vb)
                        CHECK(axis >= -1.0f && axis <= 1.0f && std::isfinite(axis));
                    const double cur = static_cast<double>(vb[0]);
                    const double slope = cur - prev;
                    if (havePrevSlope)
                        maxSecondDiff = std::fmax(maxSecondDiff, std::fabs(slope - prevSlope));
                    prevSlope = slope;
                    prev = cur;
                    havePrevSlope = true;
                }
                const auto va = a.Value();
                const auto vb = b.Value();
                for (std::size_t s = 0; s < 3; ++s)
                    CHECK(va[s] == vb[s]);
                totalFrames += chunk;
            }
        }
        CHECK(totalFrames > 100000);
        CHECK(maxSecondDiff < 1.0e-5); // smooth C^2 trajectory across many wraps

        // Reset reproduces initial values exactly, and default Reset() preserves current seed_.
        a.Reset(99u);
        CHECK(a.Value() == v0);
        a.Advance(500);
        a.Reset();
        CHECK(a.Value() == v0);

        control::CubicSplineDrift c(48000.0);
        c.SetSeed(12345u);
        c.Reset();
        control::CubicSplineDrift d(48000.0);
        d.Reset(12345u);
        CHECK(c.Value() == d.Value());
        control::CubicSplineDrift def(48000.0);
        def.Reset(42u);
        CHECK(c.Value() != def.Value());
    }
}

void CheckTemperaments()
{
    // Compile-time constexpr evaluation check.
    constexpr double pythG = control::TemperamentCentsForPitchClass(control::HistoricalTemperament::Pythagorean, 7);
    constexpr double scatter0 = control::KeyScatter(1, 60);
    constexpr double equalOff = control::MalletOffsetCents(control::MalletScale::Equal, 60);
    static_assert(pythG < 0.0, "Pythagorean G re A=0 must be flat vs 12-TET");
    static_assert(scatter0 >= -3.0 && scatter0 < 3.0, "KeyScatter must lie in [-3, 3)");
    static_assert(equalOff == 0.0, "Equal mallet scale must be 0 cents");

    const double pythFifthCents = 1200.0 * std::log2(1.5) - 700.0;
    const double syntonicComma = 1200.0 * std::log2(81.0 / 80.0);
    const double pythComma = 12.0 * pythFifthCents;
    CHECK(std::fabs(control::kPythagoreanFifthCents - pythFifthCents) < 1.0e-12);
    CHECK(std::fabs(control::kSyntonicCommaCents - syntonicComma) < 1.0e-12);

    // Every historical temperament keeps A (pc 9, MIDI 69, piano key 48) at 0.0 cents.
    for (int t = 0; t < control::kHistoricalTemperamentCount; ++t)
    {
        const auto temp = static_cast<control::HistoricalTemperament>(t);
        CHECK(control::TemperamentCentsForPitchClass(temp, 9) == 0.0);
        CHECK(control::TemperamentCentsForMidiNote(temp, 69) == 0.0);
        CHECK(control::TemperamentCentsForPianoKey(temp, 48) == 0.0);
        CHECK(control::TemperamentFrequencyRatio(temp, 69) == 1.0);
        // Piano key 0 is A0 == MIDI 21; check wrap and negative pitch classes.
        for (int key = 0; key < 88; ++key)
        {
            CHECK(control::TemperamentCentsForPianoKey(temp, key)
                  == control::TemperamentCentsForMidiNote(temp, key + 21));
        }
        for (int pc = -24; pc <= 24; ++pc)
        {
            const int norm = ((pc % 12) + 12) % 12;
            CHECK(control::TemperamentCentsForPitchClass(temp, pc)
                  == control::TemperamentCentsForPitchClass(temp, norm));
        }
    }

    // Out-of-range enum falls back to Equal (0 cents).
    CHECK(control::TemperamentCentsForPitchClass(static_cast<control::HistoricalTemperament>(-1), 0) == 0.0);
    CHECK(control::TemperamentCentsForPitchClass(static_cast<control::HistoricalTemperament>(99), 0) == 0.0);

    // Independent ratio verification for 5-limit Just Intonation (relative to C).
    const double justRatios[12] = {
        1.0, 16.0 / 15.0, 9.0 / 8.0, 6.0 / 5.0, 5.0 / 4.0, 4.0 / 3.0,
        45.0 / 32.0, 3.0 / 2.0, 8.0 / 5.0, 5.0 / 3.0, 9.0 / 5.0, 15.0 / 8.0
    };
    const double aShift = 1200.0 * std::log2(5.0 / 3.0) - 900.0;
    for (int pc = 0; pc < 12; ++pc)
    {
        const double expected = (1200.0 * std::log2(justRatios[pc]) - 100.0 * pc) - aShift;
        const double actual = control::TemperamentCentsForPitchClass(control::HistoricalTemperament::Just, pc);
        CHECK(std::fabs(actual - expected) < 1.0e-11);
        const double ratio = control::TemperamentFrequencyRatio(control::HistoricalTemperament::Just, 60 + pc);
        CHECK(std::fabs(ratio - std::pow(2.0, actual / 1200.0)) < 1.0e-13);
    }

    // Helper: size of tempered fifth (pc -> (pc + 7) % 12) relative to 700 cents.
    const auto fifthDev = [](control::HistoricalTemperament temp, int pc) {
        return control::TemperamentCentsForPitchClass(temp, pc + 7)
            - control::TemperamentCentsForPitchClass(temp, pc);
    };
    const auto majorThirdDev = [](control::HistoricalTemperament temp, int pc) {
        return control::TemperamentCentsForPitchClass(temp, pc + 4)
            - control::TemperamentCentsForPitchClass(temp, pc);
    };

    // Quarter-comma meantone: 8 pure 5:4 major thirds (C, G, D, A, E, F, Bb, Eb).
    const double pureMajorThirdDev = 1200.0 * std::log2(5.0 / 4.0) - 400.0;
    for (int pc : { 0, 7, 2, 9, 4, 5, 10, 3 })
    {
        CHECK(std::fabs(majorThirdDev(control::HistoricalTemperament::QuarterCommaMeantone, pc)
                        - pureMajorThirdDev) < 1.0e-11);
    }
    // Pythagorean: 11 pure fifths (all except G#->Eb wolf).
    for (int pc = 0; pc < 12; ++pc)
    {
        if (pc == 8) // G# -> Eb wolf
            CHECK(std::fabs(fifthDev(control::HistoricalTemperament::Pythagorean, pc) - (-11.0 * pythFifthCents)) < 1.0e-11);
        else
            CHECK(std::fabs(fifthDev(control::HistoricalTemperament::Pythagorean, pc) - pythFifthCents) < 1.0e-11);
    }
    // Werckmeister III: C-G, G-D, D-A, B-F# narrowed by 1/4 PC; others pure.
    for (int pc = 0; pc < 12; ++pc)
    {
        const bool narrowed = (pc == 0 || pc == 7 || pc == 2 || pc == 11);
        const double expected = narrowed ? (pythFifthCents - 0.25 * pythComma) : pythFifthCents;
        CHECK(std::fabs(fifthDev(control::HistoricalTemperament::WerckmeisterIII, pc) - expected) < 1.0e-11);
    }
    // Kirnberger III: pure C-E major third and schisma F#-C# fifth.
    CHECK(std::fabs(majorThirdDev(control::HistoricalTemperament::KirnbergerIII, 0) - pureMajorThirdDev) < 1.0e-11);
    const double schisma = pythComma - syntonicComma;
    CHECK(std::fabs(fifthDev(control::HistoricalTemperament::KirnbergerIII, 6) - (pythFifthCents - schisma)) < 1.0e-11);
    // Vallotti: 6 fifths F-C-G-D-A-E-B narrowed by 1/6 PC; 6 pure.
    for (int pc = 0; pc < 12; ++pc)
    {
        const bool narrowed = (pc == 5 || pc == 0 || pc == 7 || pc == 2 || pc == 9 || pc == 4);
        const double expected = narrowed ? (pythFifthCents - pythComma / 6.0) : pythFifthCents;
        CHECK(std::fabs(fifthDev(control::HistoricalTemperament::Vallotti, pc) - expected) < 1.0e-11);
    }
    // Kellner: 5 fifths C-G-D-A-E and B-F# narrowed by 1/5 PC; 7 pure.
    for (int pc = 0; pc < 12; ++pc)
    {
        const bool narrowed = (pc == 0 || pc == 7 || pc == 2 || pc == 9 || pc == 11);
        const double expected = narrowed ? (pythFifthCents - pythComma / 5.0) : pythFifthCents;
        CHECK(std::fabs(fifthDev(control::HistoricalTemperament::Kellner, pc) - expected) < 1.0e-11);
    }
    // Young No. 2: 6 fifths C-G-D-A-E-B-F# narrowed by 1/6 PC; 6 pure.
    for (int pc = 0; pc < 12; ++pc)
    {
        const bool narrowed = (pc == 0 || pc == 7 || pc == 2 || pc == 9 || pc == 4 || pc == 11);
        const double expected = narrowed ? (pythFifthCents - pythComma / 6.0) : pythFifthCents;
        CHECK(std::fabs(fifthDev(control::HistoricalTemperament::Young, pc) - expected) < 1.0e-11);
    }

    // Traditional mallet scales: verify Equal, Timbila Hz measurements, Valimba Hz measurements,
    // octave repetition outside measured range, monotonic chromatic runs, and KeyScatter stats.
    for (int n = 0; n < 128; ++n)
    {
        CHECK(control::MalletOffsetCents(control::MalletScale::Equal, n) == 0.0);
        CHECK(control::MalletFrequencyRatio(control::MalletScale::Equal, n) == 1.0);
    }

    // Chopi timbila (Tracey 1948): 252, 276, 304, 336, 368, 408, 456, 504 Hz on white keys C..B.
    const double timbilaHz[7] = { 252.0, 276.0, 304.0, 336.0, 368.0, 408.0, 456.0 };
    const int whitePcs[7] = { 0, 2, 4, 5, 7, 9, 11 };
    for (int i = 0; i < 7; ++i)
    {
        const double measuredCents = 1200.0 * std::log2(timbilaHz[i] / 252.0);
        const double tableCents = control::MalletPitchClassCents(control::MalletScale::ChopiTimbila)[static_cast<std::size_t>(whitePcs[i])];
        CHECK(std::fabs(tableCents - measuredCents) < 0.25); // table matches Tracey's published rounded cents within 0.25 c
    }

    // Sena valimba (Tracey 1991): verify 21 measured degree keys on C3..B5 (MIDI 48..83) and octave repeat.
    const double valimbaHz[21] = {
        128, 146, 162, 178, 194, 220, 240, 267, 295, 328, 356,
        388, 420, 480, 524, 584, 640, 712, 776, 864, 912
    };
    int valIdx = 0;
    for (int n = 48; n <= 83; ++n)
    {
        if (control::IsMalletDegreeKey(control::MalletScale::Valimba, n))
        {
            const double expected = 1200.0 * std::log2(valimbaHz[valIdx] / 128.0) - 100.0 * (n - 48);
            const double actual = control::MalletOffsetCents(control::MalletScale::Valimba, n);
            CHECK(std::fabs(actual - expected) < 0.15);
            ++valIdx;
        }
    }
    CHECK(valIdx == 21);
    // Beyond measured range, exact octave repetition holds.
    CHECK(control::MalletOffsetCents(control::MalletScale::Valimba, 48 - 12)
          == control::MalletOffsetCents(control::MalletScale::Valimba, 48));

    // Godsey (1980) averaged Birifor kogyil 14-key Hz verification (with scatter subtracted).
    const double gyilHz[14] = {
        102.75, 116.88, 134.26, 154.67, 179.42, 204.79, 231.61,
        267.74, 305.96, 352.47, 404.65, 463.03, 537.03, 611.92
    };
    int gyilIdx = 0;
    for (int n = 48; n <= 79; ++n)
    {
        if (control::IsMalletDegreeKey(control::MalletScale::Gyil, n))
        {
            const double expected = 1200.0 * std::log2(gyilHz[gyilIdx] / 102.75) - 100.0 * (n - 48);
            const double scatter = control::MalletKeyScatterCents(control::MalletScale::Gyil)
                * control::KeyScatter(static_cast<int>(control::MalletScale::Gyil), n);
            const double actual = control::MalletOffsetCents(control::MalletScale::Gyil, n) - scatter;
            CHECK(std::fabs(actual - expected) < 0.15);
            ++gyilIdx;
        }
    }
    CHECK(gyilIdx == 14);

    // Regression S12: KeyScatter with INT_MAX scaleIndex must not trigger signed overflow UB.
    const double maxScatter = control::KeyScatter(std::numeric_limits<int>::max(), 60);
    CHECK(std::isfinite(maxScatter) && maxScatter >= -3.0 && maxScatter < 3.0);
    CHECK(control::MalletOffsetCents(control::MalletScale::Valimba, 83 + 24)
          == control::MalletOffsetCents(control::MalletScale::Valimba, 83));

    // Monotonicity on chromatic runs across all 7 scales (including non-degree linear interpolation).
    for (int s = 0; s < control::kMalletScaleCount; ++s)
    {
        const auto scale = static_cast<control::MalletScale>(s);
        double prevPitch = -1.0e9;
        for (int n = 24; n <= 96; ++n)
        {
            const double pitch = 100.0 * n + control::MalletOffsetCents(scale, n);
            CHECK(std::isfinite(pitch));
            CHECK(pitch > prevPitch);
            prevPitch = pitch;
        }
        // Guard extreme note numbers against overflow/infinite loops.
        CHECK(std::isfinite(control::MalletOffsetCents(scale, std::numeric_limits<int>::min())));
        CHECK(std::isfinite(control::MalletOffsetCents(scale, std::numeric_limits<int>::max())));
    }

    // KeyScatter statistical properties (sum of 3 uniforms on [-1, 1) -> mean 0, SD 1, range [-3, 3)).
    double sum = 0.0;
    double sumSq = 0.0;
    int count = 0;
    for (int s = 0; s < 16; ++s)
    {
        for (int n = 0; n < 128; ++n)
        {
            const double v = control::KeyScatter(s, n);
            CHECK(v >= -3.0 && v < 3.0);
            CHECK(v == control::KeyScatter(s, n)); // deterministic
            sum += v;
            sumSq += v * v;
            ++count;
        }
    }
    const double mean = sum / count;
    const double sd = std::sqrt(sumSq / count - mean * mean);
    CHECK(std::fabs(mean) < 0.08);
    CHECK(std::fabs(sd - 1.0) < 0.08);
}

void CheckCrossfadeCurves()
{
    using control::CrossfadeCurveType;
    using control::CrossfadeGains;
    using control::CrossfadeMixMode;

    // Exact endpoints and symmetry across all curves and mix modes.
    for (int c = 0; c < static_cast<int>(control::kCrossfadeCurveTypeCount); ++c)
    {
        const auto type = static_cast<CrossfadeCurveType>(c);
        for (auto mode : { CrossfadeMixMode::Normal, CrossfadeMixMode::ConstantPower, CrossfadeMixMode::ConstantGain })
        {
            const CrossfadeGains g0 = control::EvaluateCrossfade(0.0, type, -1.0, 0.25, 0.0, false, mode, 0.0);
            const CrossfadeGains g1 = control::EvaluateCrossfade(1.0, type, -1.0, 0.25, 0.0, false, mode, 0.0);
            CHECK(g0.a == 1.0 && g0.b == 0.0);
            CHECK(g1.a == 0.0 && g1.b == 1.0);

            for (int i = 1; i < 20; ++i)
            {
                const double x = static_cast<double>(i) / 20.0;
                const CrossfadeGains ga = control::EvaluateCrossfade(x, type, -1.0, 0.25, 0.0, false, mode, 0.0);
                const CrossfadeGains gb = control::EvaluateCrossfade(1.0 - x, type, -1.0, 0.25, 0.0, false, mode, 0.0);
                CHECK(std::fabs(ga.a - gb.b) < 1.0e-12);
                CHECK(std::fabs(ga.b - gb.a) < 1.0e-12);
                if (mode == CrossfadeMixMode::ConstantPower)
                    CHECK(std::fabs(ga.a * ga.a + ga.b * ga.b - 1.0) < 1.0e-12);
                if (mode == CrossfadeMixMode::ConstantGain)
                    CHECK(std::fabs(ga.a + ga.b - 1.0) < 1.0e-12);
            }
        }
    }

    // Closed-form canonical laws.
    for (int i = 0; i <= 100; ++i)
    {
        const double x = static_cast<double>(i) / 100.0;
        const CrossfadeGains ep = control::EvaluateCrossfade(x, CrossfadeCurveType::EqualPower, -1.0, 0.0, 0.0, false);
        CHECK(std::fabs(ep.a * ep.a + ep.b * ep.b - 1.0) < 1.0e-12);
        const CrossfadeGains rc = control::EvaluateCrossfade(x, CrossfadeCurveType::RaisedCosine, -1.0, 0.0, 0.0, false);
        CHECK(std::fabs(rc.a + rc.b - 1.0) < 1.0e-12);
        const CrossfadeGains ps = control::EvaluateCrossfade(x, CrossfadeCurveType::PowerS, -1.0, 0.0, 0.0, false);
        CHECK(std::fabs(ps.a * ps.a + ps.b * ps.b - 1.0) < 1.0e-12);
        const double dj = control::SymmetricalCrossfadeCurve(CrossfadeCurveType::DjPlateau, x);
        if (x >= 0.5)
            CHECK(dj == 1.0);
    }

    // Skew warp: skew == 0 is exact, skew == +1 puts midpoint at x = 0.25 (r = 1/3),
    // skew == -1 puts midpoint at x = 0.75 (r = 3).
    const CrossfadeGains noSkew = control::ApplySkewWarp(0.3, 0.0, true);
    CHECK(noSkew.a == 0.7 && noSkew.b == 0.3);
    const CrossfadeGains posSkew = control::ApplySkewWarp(0.25, 1.0, true);
    CHECK(std::fabs(posSkew.a - 0.5) < 1.0e-12 && std::fabs(posSkew.b - 0.5) < 1.0e-12);
    const CrossfadeGains negSkew = control::ApplySkewWarp(0.75, -1.0, true);
    CHECK(std::fabs(negSkew.a - 0.5) < 1.0e-12 && std::fabs(negSkew.b - 0.5) < 1.0e-12);

    // Tension warp identity: ApplyTension(y, k) + ApplyTension(1 - y, -k) == 1.
    CHECK(control::ApplyTension(0.37, 0.0) == 0.37);
    for (double k : { -1.0, -0.5, 0.25, 0.85, 1.0 })
    {
        double prev = -1.0;
        for (int i = 0; i <= 50; ++i)
        {
            const double y = static_cast<double>(i) / 50.0;
            const double v = control::ApplyTension(y, k);
            CHECK(v >= prev);
            prev = v;
            CHECK(std::fabs(v + control::ApplyTension(1.0 - y, -k) - 1.0) < 1.0e-12);
        }
    }

    // Fritsch-Carlson PCHIP morph: exact integer anchors, zero overshoot, C1 smooth across knots.
    for (int tIdx = 1; tIdx < 20; ++tIdx)
    {
        const double t = static_cast<double>(tIdx) / 20.0;
        double anchors[control::kCrossfadeSelectableCurveCount];
        for (std::size_t k = 0; k < control::kCrossfadeSelectableCurveCount; ++k)
        {
            anchors[k] = control::ApplyTension(control::SymmetricalCrossfadeCurve(control::kCrossfadeMorphOrder[k], t), 0.15);
            const double atKnot = control::InterpolateMorphCurve(static_cast<double>(k), t, 0.15);
            CHECK(std::fabs(atKnot - anchors[k]) < 1.0e-14);
        }
        for (std::size_t seg = 0; seg + 1 < control::kCrossfadeSelectableCurveCount; ++seg)
        {
            const double lo = std::fmin(anchors[seg], anchors[seg + 1]);
            const double hi = std::fmax(anchors[seg], anchors[seg + 1]);
            for (int j = 1; j < 10; ++j)
            {
                const double mp = static_cast<double>(seg) + static_cast<double>(j) / 10.0;
                const double val = control::InterpolateMorphCurve(mp, t, 0.15);
                CHECK(val >= lo - 1.0e-12 && val <= hi + 1.0e-12);
            }
        }
        // C1 continuity across interior knots m = 1, 2, 3.
        const double h = 1.0e-6;
        for (int knot = 1; knot <= 3; ++knot)
        {
            const double y0 = control::InterpolateMorphCurve(knot, t, 0.15);
            const double leftSlope = (y0 - control::InterpolateMorphCurve(knot - h, t, 0.15)) / h;
            const double rightSlope = (control::InterpolateMorphCurve(knot + h, t, 0.15) - y0) / h;
            CHECK(std::fabs(leftSlope - rightSlope) < 1.0e-4);
        }
    }

    // Shaped crossfade parity with EvaluateCrossfade(curveMorph < 0, Shaped).
    for (double x : { 0.15, 0.5, 0.85 })
    {
        const CrossfadeGains a = control::EvaluateShapedCrossfade(x, 0.6, -0.3, CrossfadeMixMode::ConstantPower, 0.2);
        const CrossfadeGains b = control::EvaluateCrossfade(
            x, CrossfadeCurveType::Shaped, -1.0, 0.6, -0.3, true, CrossfadeMixMode::ConstantPower, 0.2);
        CHECK(a.a == b.a && a.b == b.b);
    }

    // NaN / Inf sanitization.
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const CrossfadeGains gNan = control::EvaluateCrossfade(qnan, CrossfadeCurveType::EqualPower, qnan, qnan, qnan, true, CrossfadeMixMode::ConstantPower, qnan);
    CHECK(std::isfinite(gNan.a) && std::isfinite(gNan.b));
    const CrossfadeGains gInf = control::EvaluateCrossfade(inf, CrossfadeCurveType::PowerS, inf, inf, -inf, true, CrossfadeMixMode::ConstantGain, inf);
    CHECK(gInf.a == 1.0 && gInf.b == 0.0); // non-finite position falls back to 0.0
    const CrossfadeGains gClampHi = control::EvaluateCrossfade(2.5, CrossfadeCurveType::PowerS, -1.0, 0.0, 0.0, false);
    CHECK(gClampHi.a == 0.0 && gClampHi.b == 1.0);
    CHECK(std::isfinite(control::InterpolateMorphCurve(qnan, 0.5, qnan)));
    const CrossfadeGains normBlend = control::NormalizeCrossfadeGains({ 0.5, 0.5 }, 0.8, 0.8);
    CHECK(std::isfinite(normBlend.a) && std::isfinite(normBlend.b) && normBlend.a > 0.0);
}

struct MockDelayParams
{
    float gain0 = 1.0f;
    float gain1 = 1.0f;
    int latency = 0;
};

template <int MaxLatency>
class MockStereoProcessor
{
public:
    void Prepare(double /*sampleRate*/) noexcept { Reset(); }

    void Reset() noexcept
    {
        pos_ = 0;
        filled_ = 0;
        ++resetCount;
    }

    void ProcessLinked(const float* inL, const float* inR,
                       const float* /*keyL*/, const float* /*keyR*/,
                       float* outL, float* outR, int frames, const MockDelayParams& p) noexcept
    {
        ++linkedCalls;
        Run(inL, inR, outL, outR, frames, p.gain0, p.gain0, p.latency);
    }

    void ProcessDual(const float* in0, const float* in1,
                     const float* /*key0*/, const float* /*key1*/,
                     float* out0, float* out1, int frames, const MockDelayParams& p,
                     bool active0, bool active1) noexcept
    {
        ++dualCalls;
        Run(in0, in1, out0, out1, frames, active0 ? p.gain0 : 1.0f, active1 ? p.gain1 : 1.0f, p.latency);
    }

    int resetCount = 0;
    int linkedCalls = 0;
    int dualCalls = 0;

private:
    static constexpr int kCap = MaxLatency > 0 ? MaxLatency : 1;

    void Run(const float* in0, const float* in1, float* out0, float* out1,
             int frames, float g0, float g1, int lat) noexcept
    {
        if (lat <= 0)
        {
            for (int i = 0; i < frames; ++i)
            {
                out0[i] = in0[i] * g0;
                out1[i] = in1[i] * g1;
            }
            return;
        }
        for (int i = 0; i < frames; ++i)
        {
            float d0 = 0.0f;
            float d1 = 0.0f;
            if (filled_ < lat)
                ++filled_;
            else
            {
                d0 = ring_[0][pos_];
                d1 = ring_[1][pos_];
            }
            ring_[0][pos_] = in0[i];
            ring_[1][pos_] = in1[i];
            if (++pos_ == lat)
                pos_ = 0;
            out0[i] = d0 * g0;
            out1[i] = d1 * g1;
        }
    }

    float ring_[2][kCap] {};
    int pos_ = 0;
    int filled_ = 0;
};

void CheckStereoRouter()
{
    using Router = control::StereoRouter<MockStereoProcessor<32>, 32, 64>;
    static_assert(alignof(Router) <= 8, "StereoRouter alignment > 8");

    // 1. Exact bit-for-bit dry-delta M/S nulling with latency == 32.
    {
        Router router;
        router.Prepare(48000.0, 32, 0.002); // 96-sample fade
        constexpr int kN = 256;
        float inL[kN], inR[kN], outL[kN], outR[kN];
        for (int i = 0; i < kN; ++i)
        {
            // Non-power-of-two float values that expose 0.5 ULP M/S roundoff without dry-delta.
            inL[i] = std::sin(0.11f * static_cast<float>(i)) * 0.731f + 0.1234567f;
            inR[i] = std::cos(0.17f * static_cast<float>(i)) * 0.419f - 0.0987654f;
        }
        MockDelayParams unity { 1.0f, 1.0f, 32 };
        for (auto mode : { control::StereoRoutingMode::Mid, control::StereoRoutingMode::Side, control::StereoRoutingMode::DualMS })
        {
            router.Reset();
            router.Process(inL, inR, outL, outR, kN, unity, mode, true);
            for (int i = 0; i < 32; ++i)
                CHECK(outL[i] == 0.0f && outR[i] == 0.0f);
            for (int i = 32; i < kN; ++i)
            {
                CHECK(outL[i] == inL[i - 32]);
                CHECK(outR[i] == inR[i - 32]);
            }
        }
    }

    // 2. Mode isolation: Mid modifies only M, Side modifies only S.
    {
        Router router;
        router.Prepare(48000.0, 0, 0.0);
        constexpr int kN = 64;
        float inL[kN], inR[kN], outL[kN], outR[kN];
        for (int i = 0; i < kN; ++i)
        {
            inL[i] = 0.8f;
            inR[i] = 0.2f; // M = 0.5, S = 0.3
        }
        MockDelayParams halve { 0.5f, 0.5f, 0 };
        router.Process(inL, inR, outL, outR, kN, halve, control::StereoRoutingMode::Mid, true);
        for (int i = 0; i < kN; ++i)
        {
            // New M = 0.25, S = 0.3 -> L = 0.55, R = -0.05
            CHECK(std::fabs(outL[i] - 0.55f) < 1.0e-6f);
            CHECK(std::fabs(outR[i] - (-0.05f)) < 1.0e-6f);
        }
        router.Reset();
        router.Process(inL, inR, outL, outR, kN, halve, control::StereoRoutingMode::Side, true);
        for (int i = 0; i < kN; ++i)
        {
            // M = 0.5, New S = 0.15 -> L = 0.65, R = 0.35
            CHECK(std::fabs(outL[i] - 0.65f) < 1.0e-6f);
            CHECK(std::fabs(outR[i] - 0.35f) < 1.0e-6f);
        }
    }

    // 3. Latency-matched warmup + linear click-free crossfade + queued mode switch.
    {
        Router router;
        router.Prepare(48000.0, 16, 0.001); // latency = 16, fadeLength = 48
        CHECK(router.LatencySamples() == 16);
        CHECK(router.FadeLengthSamples() == 48);

        MockDelayParams p { 0.5f, 0.25f, 16 };
        constexpr int kStep = 16;
        constexpr int kFade = 48;
        float inL[kFade], inR[kFade], outL[kFade], outR[kFade];
        for (int i = 0; i < kFade; ++i)
        {
            inL[i] = 1.0f;
            inR[i] = 0.0f;
        }
        // Prime Linked mode (gain0 = 0.5 -> L=0.5, R=0.0).
        router.Process(inL, inR, outL, outR, kStep, p, control::StereoRoutingMode::Linked);
        router.Process(inL, inR, outL, outR, kStep, p, control::StereoRoutingMode::Linked);
        CHECK(std::fabs(outL[15] - 0.5f) < 1.0e-6f && std::fabs(outR[15] - 0.0f) < 1.0e-6f);

        // Request DualMS (M = 0.5*0.5=0.25, S = 0.5*0.25=0.125 -> L = 0.375, R = 0.125).
        // First 16 samples are warmup: output remains exact Linked (0.5, 0.0), then fade starts.
        router.Process(inL, inR, outL, outR, kStep, p, control::StereoRoutingMode::DualMS);
        CHECK(router.IsFading() && !router.IsWarming());
        for (int i = 0; i < kStep; ++i)
            CHECK(std::fabs(outL[i] - 0.5f) < 1.0e-6f && std::fabs(outR[i] - 0.0f) < 1.0e-6f);

        // Queue Side mode mid-fade; verify active fade finishes smoothly, then Side starts warming.
        float prevL = 0.5f;
        router.Process(inL, inR, outL, outR, kFade, p, control::StereoRoutingMode::Side);
        for (int i = 0; i < kFade; ++i)
        {
            CHECK(std::fabs(outL[i] - prevL) < 0.01f); // monotonic linear step, no click
            prevL = outL[i];
        }
        CHECK(std::fabs(outL[kFade - 1] - 0.375f) < 1.0e-5f);
        CHECK(std::fabs(outR[kFade - 1] - 0.125f) < 1.0e-5f);
        CHECK(router.ActiveMode() == control::StereoRoutingMode::DualMS);
        CHECK(router.IsWarming() && router.StandbyMode() == control::StereoRoutingMode::Side);
    }

    // 4. In-place safety, NaN sanitization, and O(1) Reset() equivalence.
    {
        Router outOfPlace;
        Router inPlace;
        outOfPlace.Prepare(48000.0, 8, 0.001);
        inPlace.Prepare(48000.0, 8, 0.001);
        constexpr int kN = 128;
        float srcL[kN], srcR[kN], oL[kN], oR[kN], ipL[kN], ipR[kN];
        for (int i = 0; i < kN; ++i)
        {
            srcL[i] = (i == 10) ? std::numeric_limits<float>::quiet_NaN() : 0.3f * std::sin(0.2f * i);
            srcR[i] = (i == 20) ? std::numeric_limits<float>::infinity() : 0.4f * std::cos(0.15f * i);
            ipL[i] = srcL[i];
            ipR[i] = srcR[i];
        }
        MockDelayParams p { 0.8f, 0.6f, 8 };
        outOfPlace.Process(srcL, srcR, oL, oR, 40, p, control::StereoRoutingMode::Linked);
        outOfPlace.Process(srcL + 40, srcR + 40, oL + 40, oR + 40, kN - 40, p, control::StereoRoutingMode::DualMS);
        inPlace.Process(ipL, ipR, ipL, ipR, 40, p, control::StereoRoutingMode::Linked);
        inPlace.Process(ipL + 40, ipR + 40, ipL + 40, ipR + 40, kN - 40, p, control::StereoRoutingMode::DualMS);
        for (int i = 0; i < kN; ++i)
        {
            CHECK(std::isfinite(oL[i]) && std::isfinite(oR[i]));
            CHECK(oL[i] == ipL[i] && oR[i] == ipR[i]);
        }

        // O(1) Reset clears dry ring lazily without reading stale samples.
        outOfPlace.Reset();
        float zeros[16] {};
        float rL[16] {}, rR[16] {};
        outOfPlace.Process(zeros, zeros, rL, rR, 16, MockDelayParams { 1.0f, 1.0f, 8 }, control::StereoRoutingMode::DualMS);
        for (int i = 0; i < 16; ++i)
            CHECK(rL[i] == 0.0f && rR[i] == 0.0f);

        // Warmup cancel (switch away from Linked, then immediately back during warmup),
        // external sidechain key passthrough, and preserveDryDelta = false M/S reconstruction.
        {
            control::StereoRouter<MockStereoProcessor<8>, 8, 16> ext;
            ext.Prepare(48000.0, 8, 0.005);
            float inL[16], inR[16], kL[16], kR[16], extOL[16], extOR[16];
            for (int i = 0; i < 16; ++i)
            {
                inL[i] = 0.5f;
                inR[i] = -0.25f;
                kL[i] = 0.25f;
                kR[i] = 0.75f;
            }
            ext.Process(inL, inR, kL, kR, extOL, extOR, 16, MockDelayParams { 1.0f, 1.0f, 8 }, control::StereoRoutingMode::Linked);
            ext.Process(inL, inR, kL, kR, extOL, extOR, 4, MockDelayParams { 1.0f, 1.0f, 8 }, control::StereoRoutingMode::DualMS);
            CHECK(ext.IsWarming());
            ext.Process(inL, inR, kL, kR, extOL, extOR, 4, MockDelayParams { 1.0f, 1.0f, 8 }, control::StereoRoutingMode::Linked);
            CHECK(!ext.IsWarming() && !ext.IsFading() && ext.ActiveMode() == control::StereoRoutingMode::Linked);

            // preserveDryDelta = false in DualMS with 0.5 gain on M and 0.5 gain on S -> 0.5 * dry.
            control::StereoRouter<MockStereoProcessor<8>, 8, 16> rawMs;
            rawMs.Prepare(48000.0, 8, 0.005);
            for (int b = 0; b < 3; ++b)
                rawMs.Process(inL, inR, kL, kR, extOL, extOR, 16, MockDelayParams { 0.5f, 0.5f, 8 },
                              control::StereoRoutingMode::DualMS, false);
            CHECK(std::fabs(extOL[15] - 0.25f) < 1.0e-6f && std::fabs(extOR[15] - (-0.125f)) < 1.0e-6f);
        }
    }
}

void CheckArpeggiator()
{
    using control::ArpEvent;
    using control::Arpeggiator;
    using control::ArpMode;
    using control::ArpParams;

    // 1. Verify Up, Down, UpDown, Played, and multi-octave sequencing.
    const auto collectSteps = [](ArpMode mode, int range, int steps) {
        Arpeggiator arp;
        arp.Prepare(48000.0);
        arp.Reset(42u);
        arp.SetTempo(120.0);
        ArpParams p;
        p.on = true;
        p.mode = mode;
        p.range = range;
        p.rate = 5; // 1/16 -> 6000 samples at 48 kHz, 120 BPM
        p.gate = 50;
        arp.Configure(p);
        // Play chord out of pitch order: E4 (64), C4 (60), G4 (67).
        arp.NoteOn(64, 90);
        arp.NoteOn(60, 100);
        arp.NoteOn(67, 80);

        std::vector<int> notes;
        while (static_cast<int>(notes.size()) < steps)
        {
            const int wait = arp.TicksUntilEvent();
            CHECK(wait >= 0 && wait <= 6000);
            const ArpEvent ev = arp.Advance(wait);
            if (ev.onNote >= 0)
                notes.push_back(ev.onNote);
        }
        return notes;
    };

    CHECK((collectSteps(ArpMode::Up, 0, 6) == std::vector<int>{ 60, 64, 67, 60, 64, 67 }));
    CHECK((collectSteps(ArpMode::Down, 0, 6) == std::vector<int>{ 67, 64, 60, 67, 64, 60 }));
    CHECK((collectSteps(ArpMode::UpDown, 0, 8) == std::vector<int>{ 60, 64, 67, 64, 60, 64, 67, 64 }));
    CHECK((collectSteps(ArpMode::Played, 0, 6) == std::vector<int>{ 64, 60, 67, 64, 60, 67 }));
    CHECK((collectSteps(ArpMode::Up, 1, 6) == std::vector<int>{ 60, 64, 67, 72, 76, 79 }));

    // Deterministic Random mode across Reset(seed).
    {
        const auto r1 = collectSteps(ArpMode::Random, 2, 16);
        const auto r2 = collectSteps(ArpMode::Random, 2, 16);
        CHECK(r1 == r2);
        bool allSame = true;
        for (std::size_t i = 1; i < r1.size(); ++i)
            if (r1[i] != r1[0])
                allSame = false;
        CHECK(!allSame);
    }

    // 2. Drift-free fractional-tick tempo accuracy across sample rates and awkward BPM.
    for (double sr : { 44100.0, 48000.0, 88200.0, 96000.0, 192000.0 })
    {
        Arpeggiator arp;
        arp.Prepare(sr);
        arp.Reset(1u);
        const double bpm = 127.3;
        arp.SetTempo(bpm);
        ArpParams p;
        p.on = true;
        p.mode = ArpMode::Up;
        p.rate = 4; // 1/8T (1/3 beat) -> non-integer ticks at every rate
        p.gate = 75;
        arp.Configure(p);
        arp.NoteOn(60, 100);

        const double exactStep = sr * (60.0 / bpm) * (1.0 / 3.0);
        CHECK(std::fabs(arp.StepTicks() - exactStep) < 1.0e-9);

        std::int64_t elapsed = 0;
        int onEvents = 0;
        int offEvents = 0;
        constexpr int kTargetSteps = 400;
        while (onEvents < kTargetSteps)
        {
            const int wait = arp.TicksUntilEvent();
            CHECK(wait >= 0);
            const ArpEvent ev = arp.Advance(wait);
            elapsed += wait;
            if (ev.offNote >= 0)
                ++offEvents;
            if (ev.onNote >= 0)
                ++onEvents;
        }
        // Step 0 fires at t = 0, step (kTargetSteps - 1) fires at (kTargetSteps - 1) * exactStep.
        const double expectedSamples = static_cast<double>(kTargetSteps - 1) * exactStep;
        CHECK(std::fabs(static_cast<double>(elapsed) - expectedSamples) <= 1.5);
        CHECK(offEvents == kTargetSteps - 1);
    }

    // 3. Hold, sustain, ReleaseHold, gate == 100% legato, pool overflow, and sanitization.
    {
        Arpeggiator arp;
        arp.Prepare(std::numeric_limits<double>::quiet_NaN());
        CHECK(arp.SampleRate() == 48000.0);
        arp.SetTempo(std::numeric_limits<double>::infinity());
        CHECK(arp.Tempo() == 120.0);

        ArpParams p;
        p.on = true;
        p.hold = true;
        p.gate = 100;
        p.rate = 5;
        arp.Configure(p);
        arp.NoteOn(60, 100, false);
        arp.NoteOff(60, false); // latched by hold
        CHECK(arp.Count() == 1 && arp.Active());

        const ArpEvent first = arp.Advance(0);
        CHECK(first.onNote == 60 && first.onVel == 100 && arp.PlayingNote() == 60);
        // Gate == 100%: next event is the next step (no earlier gate-off).
        const int stepWait = arp.TicksUntilEvent();
        CHECK(stepWait == 6000);
        const ArpEvent next = arp.Advance(stepWait);
        CHECK(next.offNote == 60 && next.onNote == 60);

        // ReleaseHold drops unheld latched note and returns playingNote.
        CHECK(arp.ReleaseHold() == 60);
        CHECK(arp.Count() == 0 && !arp.Active());

        // Sustain holds notes while down, releases when lifted (hold off).
        p.hold = false;
        arp.Configure(p, true);
        arp.NoteOn(62, 110, true);
        arp.NoteOff(62, true);
        CHECK(arp.Count() == 1);
        arp.SetSustain(false);
        CHECK(arp.Count() == 0);

        // Pool overflow: inserting 34 distinct notes evicts oldest and keeps kMaxHeldNotes (32).
        for (int i = 0; i < 34; ++i)
            arp.NoteOn(30 + i, 100, false);
        CHECK(arp.Count() == Arpeggiator::kMaxHeldNotes);

        // Negative advance ticks guarded cleanly.
        const ArpEvent negEv = arp.Advance(-10);
        CHECK(negEv.onNote == 32); // oldest two (30, 31) evicted, lowest remaining is 32
    }
}

void CheckPassAHardeningRegressions()
{
    using namespace protocodus::dsp::control;
    const double dNan = std::numeric_limits<double>::quiet_NaN();
    const double dInf = std::numeric_limits<double>::infinity();
    const float fNan = std::numeric_limits<float>::quiet_NaN();
    const float fInf = std::numeric_limits<float>::infinity();

    // 1. OnePoleSmoother: NaN/Inf in Prepare, SetTarget, Snap never poisons output.
    {
        OnePoleSmoother s;
        s.Prepare(dNan, dInf, dNan);
        CHECK(std::isfinite(s.Next()));
        s.Prepare(48000.0, 5.0, 0.25);
        s.SetTarget(dNan);
        s.SetTarget(dInf);
        s.Snap(dNan);
        CHECK(std::isfinite(s.Next()) && std::fabs(s.current - 0.25) < 1.0e-12);
        s.SetTarget(1.0);
        for (int i = 0; i < 4096; ++i)
            CHECK(std::isfinite(s.Next()));
        CHECK(std::fabs(s.current - 1.0) < 1.0e-6);
    }

    // 2. BatchGlide: NaN/Inf targets & tau guarded.
    {
        CHECK(std::isfinite(BatchGlide::CoefficientForSamples(dNan)));
        CHECK(std::isfinite(BatchGlide::CoefficientForSamples(dInf)));
        BatchGlide g;
        g.Snap(0.5);
        g.Retarget(dNan, 16);
        g.Retarget(dInf, 16);
        g.Snap(dNan);
        CHECK(g.Settled() && g.value == 0.5);
        g.Retarget(1.0, 16);
        const double coeff = BatchGlide::CoefficientForSamples(8.0);
        for (int i = 0; i < 512; ++i)
            CHECK(std::isfinite(g.Advance(coeff)));
        CHECK(g.Settled() && g.value == 1.0);
    }

    // 3. TriangularSmoother: Next(NaN/Inf) & extreme Prepare must never poison or latch NaN.
    {
        TriangularSmoother<64> tri;
        tri.Prepare(1.0e20, 1.0e20, fNan);
        CHECK(tri.HalfLength() == 64 && std::isfinite(tri.Value()));
        tri.Prepare(48000.0, 0.001, 0.25f);
        CHECK(std::isfinite(tri.Next(fNan)));
        CHECK(std::isfinite(tri.Next(fInf)));
        CHECK(std::isfinite(tri.Next(-fInf)));
        float last = 0.0f;
        for (int i = 0; i < 256; ++i)
        {
            last = tri.Next(0.75f);
            CHECK(std::isfinite(last));
        }
        CHECK(tri.SettledAt(0.75f) && std::fabs(last - 0.75f) < 1.0e-6f);
    }

    // 4. PendingCrossfader: Prepare(sr, +Inf / 1e12 / NaN) + StepsLeftInFade() no float-cast-overflow.
    {
        PendingCrossfader<double> cf;
        for (double badSec : { dInf, -dInf, dNan, 1.0e12, 0.0, -1.0 })
        {
            cf.Prepare(48000.0, badSec);
            cf.next = 1.0;
            cf.Request();
            CHECK(cf.Tick());
            const int left = cf.StepsLeftInFade();
            CHECK(left >= 0);
            CHECK(std::isfinite(cf.Weight()));
        }
        // Prepare(48000, +Inf) falls back safely and completes in 1 tick (never stuck at step_ == 0).
        cf.Prepare(48000.0, dInf);
        cf.next = 2.0;
        cf.Request();
        CHECK(cf.Tick());
        CHECK(cf.Settled() && cf.StepsLeftInFade() == 0);
    }

    // 5. TemperamentCentsForPianoKey: INT_MAX / INT_MIN no signed overflow UB.
    {
        const int intMax = std::numeric_limits<int>::max();
        const int intMin = std::numeric_limits<int>::min();
        for (int key : { intMax, intMax - 1, intMax - 8, intMin, intMin + 1 })
        {
            const double c = TemperamentCentsForPianoKey(HistoricalTemperament::Vallotti, key);
            const int expectedPc = ((key % 12) + 21) % 12;
            CHECK(std::isfinite(c));
            CHECK(c == TemperamentCentsForPitchClass(HistoricalTemperament::Vallotti, expectedPc));
        }
    }

    // 6. SettlingGlide: float ULP stalls, double subnormal decay, and NaN/Inf safety.
    {
        // Float ULP stall from both below and above with zero explicit tolerance.
        float up = 0.999999f;
        for (int i = 0; i < 32; ++i)
            up = SettlingGlide(up, 1.0f, 1.0e-7f, 0.0f);
        CHECK(up == 1.0f);

        float down = 1.000001f;
        for (int i = 0; i < 32; ++i)
            down = SettlingGlide(down, 1.0f, 1.0e-7f, 0.0f);
        CHECK(down == 1.0f);

        // Double subnormal decay toward 0.0 snaps to exact +0.0 with both default and 0.0 tolerance.
        double subDefault = 1.0e-310;
        subDefault = SettlingGlide(subDefault, 0.0, 0.01);
        CHECK(math::BitsOf(subDefault) == 0ull);

        double subZeroTol = 1.0e-310;
        for (int i = 0; i < 4096 && subZeroTol != 0.0; ++i)
            subZeroTol = SettlingGlide(subZeroTol, 0.0, 0.01, 0.0);
        CHECK(math::BitsOf(subZeroTol) == 0ull);

        // Non-finite value, target, smoothing, and tolerance never propagate NaN/Inf.
        // Non-finite target holds a finite value (recovering to 0 only if value is also non-finite).
        CHECK(SettlingGlide(fNan, 0.5f, 0.1f) == 0.5f);
        CHECK(SettlingGlide(fInf, 0.5f, 0.1f) == 0.5f);
        CHECK(SettlingGlide(-fInf, 0.5f, 0.1f) == 0.5f);
        CHECK(SettlingGlide(0.25f, fNan, 0.1f) == 0.25f);
        CHECK(SettlingGlide(0.25f, fInf, 0.1f) == 0.25f);
        CHECK(SettlingGlide(0.25f, -fInf, 0.1f) == 0.25f);
        CHECK(SettlingGlide(fNan, fNan, 0.1f) == 0.0f);
        CHECK(SettlingGlide(fInf, -fInf, 0.1f) == 0.0f);
        CHECK(SettlingGlide(0.25f, 0.5f, fNan) == 0.5f);
        CHECK(SettlingGlide(0.25f, 0.5f, fInf) == 0.5f);
        CHECK(std::isfinite(SettlingGlide(0.25f, 0.5f, 0.1f, fNan)));

        CHECK(SettlingGlide(dNan, 0.5, 0.1) == 0.5);
        CHECK(SettlingGlide(dInf, 0.5, 0.1) == 0.5);
        CHECK(SettlingGlide(-dInf, 0.5, 0.1) == 0.5);
        CHECK(SettlingGlide(0.25, dNan, 0.1) == 0.25);
        CHECK(SettlingGlide(0.25, dInf, 0.1) == 0.25);
        CHECK(SettlingGlide(0.25, -dInf, 0.1) == 0.25);
        CHECK(SettlingGlide(dNan, dNan, 0.1) == 0.0);
        CHECK(SettlingGlide(dInf, -dInf, 0.1) == 0.0);
        CHECK(SettlingGlide(0.25, 0.5, dNan) == 0.5);
        CHECK(SettlingGlide(0.25, 0.5, dInf) == 0.5);
        CHECK(std::isfinite(SettlingGlide(0.25, 0.5, 0.1, dNan)));
    }
}


// AperiodicPattern.h against the digits written out the long way, and the
// three properties it is used for: self-similar, evenly spread, never periodic.
void CheckAperiodicPattern()
{
    static_assert(control::AperiodicPattern(0u, 3u).digit == 0u && control::AperiodicPattern(0u, 3u).level == 0);
    static_assert(control::AperiodicPattern(7u, 1u).digit == 0u && control::AperiodicPattern(7u, 0u).level == 0);
    static_assert(control::AperiodicPattern(1u, 3u).digit == 1u && control::AperiodicPattern(1u, 3u).level == 0);
    static_assert(control::AperiodicPattern(6u, 3u).digit == 2u && control::AperiodicPattern(6u, 3u).level == 1);
    static_assert(control::AperiodicPattern(54u, 3u).digit == 2u && control::AperiodicPattern(54u, 3u).level == 3);
    static_assert(control::AperiodicPattern(1ull << 63, 2u).digit == 1u && control::AperiodicPattern(1ull << 63, 2u).level == 63);
    // 2^64 - 1 = (2^32 - 1) * (2^32 + 1), and 2^32 + 1 leaves 2.
    static_assert(control::AperiodicPattern(0xffffffffffffffffull, 0xffffffffu).digit == 2u
                  && control::AperiodicPattern(0xffffffffffffffffull, 0xffffffffu).level == 1);

    // The opening of base 3, as the header quotes it.
    const std::uint32_t opening[15] { 1, 2, 1, 1, 2, 2, 1, 2, 1, 1, 2, 1, 1, 2, 2 };
    for (std::uint64_t n = 1; n <= 15; ++n)
        CHECK(control::AperiodicPattern(n, 3u).digit == opening[n - 1]);

    for (const std::uint32_t base : { 2u, 3u, 5u, 7u, 10u, 12u })
    {
        std::vector<std::uint64_t> seen(base, 0);
        std::uint64_t span = 1;
        for (int k = 0; k < 4; ++k)
            span *= base;
        for (std::uint64_t n = 1; n < span * 3u; ++n)
        {
            // The long way: every digit, least significant first.
            std::vector<std::uint32_t> digits;
            for (std::uint64_t rest = n; rest != 0u; rest /= base)
                digits.push_back(static_cast<std::uint32_t>(rest % base));
            int zeros = 0;
            while (digits[static_cast<std::size_t>(zeros)] == 0u)
                ++zeros;
            const control::AperiodicStep step = control::AperiodicPattern(n, base);
            CHECK(step.level == zeros);
            CHECK(step.digit == digits[static_cast<std::size_t>(zeros)]);
            CHECK(step.digit >= 1u && step.digit < base);

            // One level up, the same pattern.
            const control::AperiodicStep up = control::AperiodicPattern(n * base, base);
            CHECK(up.digit == step.digit && up.level == step.level + 1);
            if (n < span)
                ++seen[step.digit];
        }
        // Over 1 .. base^4 - 1 every digit turns up equally often.
        for (std::uint32_t d = 1; d < base; ++d)
            CHECK(seen[d] == (span - 1u) / (base - 1u));
    }

    // A prime base keeps the digit multiplicative.
    for (const std::uint32_t prime : { 3u, 5u, 7u })
        for (std::uint64_t a = 1; a < 200; ++a)
            for (std::uint64_t b = 1; b < 200; b += 7)
                CHECK(control::AperiodicPattern(a * b, prime).digit
                      == (control::AperiodicPattern(a, prime).digit * control::AperiodicPattern(b, prime).digit) % prime);

    // No period: for every candidate period there is a step it breaks. The
    // digit breaks it in base 3 and up; base 2 has the one digit, so its
    // level (the ruler sequence) is what never repeats.
    for (const std::uint32_t base : { 2u, 3u, 5u, 12u })
    {
        for (std::uint64_t period = 1; period <= 3000; ++period)
        {
            bool broken = false;
            for (std::uint64_t n = 1; n <= 4u * period + 64u && !broken; ++n)
            {
                const control::AperiodicStep here = control::AperiodicPattern(n, base);
                const control::AperiodicStep there = control::AperiodicPattern(n + period, base);
                broken = (base == 2u) ? (here.level != there.level) : (here.digit != there.digit);
            }
            CHECK(broken);
        }
    }
}


// AperiodicLfo: every output is the first one slowed by a power of the base,
// weight and invert act on each output alone, Glide joins the steps without
// a jump, and the whole thing is a function of the position and nothing else.
void CheckAperiodicLfo()
{
    static_assert(alignof(control::AperiodicLfo<8>) <= 8 && alignof(control::AperiodicLfo<16>) <= 8);
    control::AperiodicLfo<8> lfo;
    CHECK(lfo.Base() == 3u && lfo.Glide() == 0.0f && lfo.Weight(0) == 1.0f && !lfo.Invert(7));

    for (const std::uint32_t base : { 3u, 5u, 8u })
    {
        lfo.SetBase(base);
        std::uint64_t scale[8];
        scale[0] = 1;
        for (int k = 1; k < 8; ++k)
            scale[k] = scale[k - 1] * base;
        for (std::uint64_t n = 0; n < 5000; ++n)
        {
            float out[8] {};
            lfo.Evaluate(static_cast<double>(n) + 0.5, out);
            for (int k = 0; k < 8; ++k)
            {
                const std::uint32_t digit = control::AperiodicPattern(n / scale[k], base).digit;
                const float expected = digit == 0u
                    ? 0.0f
                    : static_cast<float>((2.0 * static_cast<double>(digit) - static_cast<double>(base)) / (static_cast<double>(base) - 2.0));
                CHECK(out[k] == expected);
                CHECK(out[k] >= -1.0f && out[k] <= 1.0f);
            }
        }
        // The canon: output k at step n * base^k is output 0 at step n.
        for (std::uint64_t n = 1; n < 400; ++n)
            for (int k = 1; k < 8; ++k)
                CHECK(lfo.Raw(k, static_cast<double>(n * scale[k])) == lfo.Raw(0, static_cast<double>(n)));
    }

    // Base 3 has two levels, base 5 four, evenly spread.
    lfo.SetBase(5u);
    CHECK(lfo.Raw(0, 1.0) == -1.0f && std::abs(lfo.Raw(0, 2.0) + 1.0f / 3.0f) < 1.0e-7f
          && std::abs(lfo.Raw(0, 3.0) - 1.0f / 3.0f) < 1.0e-7f && lfo.Raw(0, 4.0) == 1.0f);
    lfo.SetBase(2u);
    CHECK(lfo.Base() == 3u);
    lfo.SetBase(99u);
    CHECK(lfo.Base() == 16u);
    lfo.SetBase(3u);

    // Weight and invert, each output on its own.
    {
        float plain[8] {}, shaped[8] {};
        lfo.Evaluate(1234.25, plain);
        lfo.SetWeight(2, 0.25f);
        lfo.SetInvert(2, true);
        lfo.SetInvert(5, true);
        lfo.SetWeight(6, std::numeric_limits<float>::quiet_NaN());
        lfo.SetWeight(7, 9.0f);
        lfo.SetWeight(8, 0.5f); // no such output
        lfo.SetWeight(-1, 0.5f);
        lfo.SetInvert(8, true);
        lfo.Evaluate(1234.25, shaped);
        for (int k = 0; k < 8; ++k)
        {
            const float expected = k == 2 ? -0.25f * plain[k] : (k == 5 ? -plain[k] : (k == 6 ? 0.0f : plain[k]));
            CHECK(shaped[k] == expected);
        }
        CHECK(lfo.Weight(7) == 1.0f && lfo.Weight(6) == 0.0f && lfo.Weight(8) == 0.0f && !lfo.Invert(8));
        float again[8] {};
        lfo.Evaluate(1234.25, again);
        for (int k = 0; k < 8; ++k)
            CHECK(math::BitsOf(again[k]) == math::BitsOf(shaped[k]));
        lfo.Evaluate(1234.25, nullptr);
    }

    // Glide: no jump anywhere (smoothstep between levels 2 apart climbs at
    // most 3 a step at full glide), and with half the step gliding the second
    // half rests on the step's own level.
    {
        control::AperiodicLfo<4> smooth;
        smooth.SetBase(5u);
        smooth.SetGlide(1.0f);
        const double dt = 1.0 / 256.0;
        float worst = 0.0f;
        for (int k = 0; k < 4; ++k)
        {
            float last = smooth.Raw(k, 1.0);
            for (int i = 1; i < 256 * 700; ++i)
            {
                const float now = smooth.Raw(k, 1.0 + dt * i);
                worst = std::max(worst, std::abs(now - last));
                last = now;
            }
        }
        CHECK(worst <= 3.0f / 256.0f + 1.0e-5f);
        smooth.SetGlide(0.5f);
        for (std::uint64_t n = 1; n < 300; ++n)
        {
            control::AperiodicLfo<4> stepped;
            stepped.SetBase(5u);
            CHECK(smooth.Raw(0, static_cast<double>(n) + 0.75) == stepped.Raw(0, static_cast<double>(n)));
            CHECK(std::abs(smooth.Raw(0, static_cast<double>(n)) - stepped.Raw(0, static_cast<double>(n - 1))) < 1.0e-6f);
        }
        smooth.SetGlide(std::numeric_limits<float>::quiet_NaN());
        CHECK(smooth.Glide() == 0.0f);
        smooth.SetGlide(7.0f);
        CHECK(smooth.Glide() == 1.0f);
    }

    // Positions that are not positions.
    {
        control::AperiodicLfo<8> wild;
        const double inf = std::numeric_limits<double>::infinity();
        for (const double position : { -5.0, 0.0, 0.999, std::numeric_limits<double>::quiet_NaN(), -inf })
        {
            float out[8] { 9, 9, 9, 9, 9, 9, 9, 9 };
            wild.Evaluate(position, out);
            for (float v : out)
                CHECK(v == 0.0f);
        }
        wild.SetGlide(0.3f);
        for (const double position : { 1.0e300, 9007199254740992.0, 4.0e15 + 0.5 })
        {
            float out[8] {};
            wild.Evaluate(position, out);
            for (float v : out)
                CHECK(std::isfinite(v) && v >= -1.0f && v <= 1.0f);
        }
    }
}

void CheckDyadicWarp()
{
    using Warp = control::DyadicWarp<64>;
    const Warp id = Warp::Identity();
    const Warp x0 = Warp::GeneratorX0();
    const Warp x1 = Warp::GeneratorX1();

    CHECK(id.Evaluate(0.0) == 0.0 && id.Evaluate(1.0) == 1.0 && id.Evaluate(0.375) == 0.375);
    CHECK(x0.Evaluate(0.0) == 0.0 && x0.Evaluate(0.5) == 0.25 && x0.Evaluate(0.75) == 0.5 && x0.Evaluate(1.0) == 1.0);
    CHECK(x1.Evaluate(0.5) == 0.5 && x1.Evaluate(0.75) == 0.625 && x1.Evaluate(0.875) == 0.75);

    // Exact inverse round-trip and composition with inverse == Identity.
    Warp x0Inv, x1Inv, prod, roundTrip;
    CHECK(Warp::Invert(x0, x0Inv));
    CHECK(Warp::Invert(x1, x1Inv));
    CHECK(Warp::Compose(x0, x0Inv, roundTrip) && roundTrip.KnotCount() == 2);
    CHECK(Warp::Compose(x1Inv, x1, roundTrip) && roundTrip.KnotCount() == 2);

    // Non-commutativity: x0(x1) != x1(x0).
    Warp x01, x10;
    CHECK(Warp::Compose(x0, x1, x01));
    CHECK(Warp::Compose(x1, x0, x10));
    CHECK(std::abs(x01.Evaluate(0.625) - x10.Evaluate(0.625)) > 0.01);

    // Defining Thompson F group relation: x0^{-1} x1 x0 == x2 (acts as identity on [0, 3/4]).
    const std::int8_t relTokens[3] { 1, 2, -1 }; // applied first-to-last: x0 then x1 then x0^{-1}
    Warp x2ViaConjugation;
    CHECK(Warp::FromWord(relTokens, 3, x2ViaConjugation));
    for (double p : { 0.0, 0.25, 0.5, 0.75 })
        CHECK(std::abs(x2ViaConjugation.Evaluate(p) - p) < 1.0e-13);

    // Verify slopes are exact powers of 2 and Evaluate/Inverse are exact inverses across grid.
    const std::int8_t word[5] { 1, 2, 1, -2, 1 };
    Warp complexWarp, complexInv;
    CHECK(Warp::FromWord(word, 5, complexWarp));
    CHECK(Warp::Invert(complexWarp, complexInv));
    for (int i = 0; i <= 256; ++i)
    {
        const double p = static_cast<double>(i) / 256.0;
        const double y = complexWarp.Evaluate(p);
        CHECK(y >= 0.0 && y <= 1.0);
        CHECK(std::abs(complexWarp.Inverse(y) - p) < 1.0e-12);
        CHECK(std::abs(complexInv.Evaluate(y) - p) < 1.0e-12);
        const double slope = complexWarp.SlopeAt(p);
        const double log2Slope = std::log2(slope);
        CHECK(std::abs(log2Slope - std::round(log2Slope)) < 1.0e-12);
    }

    // Power(x0, 3) * Power(x0, -3) == Identity.
    Warp pPos, pNeg, pId;
    CHECK(Warp::Power(x0, 3, pPos));
    CHECK(Warp::Power(x0, -3, pNeg));
    CHECK(Warp::Compose(pPos, pNeg, pId));
    CHECK(pId.KnotCount() == 2);

    // Knot-overflow guard preserves `out` unchanged; NaN/Inf/out-of-range inputs are safe.
    control::DyadicWarp<5> tiny = control::DyadicWarp<5>::GeneratorX0();
    control::DyadicWarp<5> tinyCheck = tiny;
    CHECK(!control::DyadicWarp<5>::Power(tiny, 3, tinyCheck));
    CHECK(tinyCheck.KnotCount() == tiny.KnotCount());

    CHECK(complexWarp.Evaluate(std::numeric_limits<double>::quiet_NaN()) == 0.0);
    CHECK(complexWarp.Evaluate(-std::numeric_limits<double>::infinity()) == 0.0);
    CHECK(complexWarp.Evaluate(2.5) == 1.0);
    CHECK(complexWarp.Inverse(std::numeric_limits<double>::quiet_NaN()) == 0.0);
    CHECK(complexWarp.SlopeAt(std::numeric_limits<double>::quiet_NaN()) == 1.0);
}

void CheckBoxSumAndStack()
{
    using control::BoxSum;
    using control::BoxStackFilter;

    // 1. BoxSum: O(1) Reset(fill) is bit-exact to setup-time Clear(fill) and exact sliding sum.
    {
        BoxSum<double, 16> a, b;
        a.Reset(0.75);
        b.Clear(0.75);
        for (int n = 0; n < 64; ++n)
        {
            const double x = (n == 5) ? 2.5 : (n == 12 ? -1.25 : 0.5 * std::sin(0.2 * n));
            const std::size_t w = static_cast<std::size_t>(1 + (n % 16));
            const double va = a.ReadWrite(x, w);
            const double vb = b.ReadWrite(x, w);
            CHECK(protocodus::dsp::math::BitsOf(va) == protocodus::dsp::math::BitsOf(vb));
        }

        // Long-run 100,000-sample drift test (alternating +/-1 + DC).
        BoxSum<double, 32> drift;
        for (int n = 0; n < 100000; ++n)
        {
            const double x = (n & 1) ? 1.25 : -0.75;
            const double s = drift.ReadWrite(x, 32);
            if (n >= 32)
                CHECK(std::abs(s - 8.0) < 1.0e-10);
        }

        // NaN / Inf rejection without poisoning prefix sum.
        drift.Reset(0.0);
        CHECK(std::abs(drift.ReadWrite(2.0, 4) - 2.0) < 1.0e-12);
        CHECK(std::abs(drift.ReadWrite(std::numeric_limits<double>::quiet_NaN(), 4) - 4.0) < 1.0e-12);
        CHECK(std::abs(drift.ReadWrite(std::numeric_limits<double>::infinity(), 4) - 6.0) < 1.0e-12);
    }

    // 2. BoxStackFilter: pre-Prepare passthrough, non-negative symmetric unit impulse,
    //    zero overshoot on step, superior stopband attenuation vs single boxcar,
    //    Reset(fill) bit-exactness, NaN recovery, and IsSilent() re-entry.
    {
        BoxStackFilter<double, 64, 4> unprep;
        CHECK(!unprep.IsPrepared());
        CHECK(unprep.Process(0.42) == 0.42);
        CHECK(unprep.Process(std::numeric_limits<double>::quiet_NaN()) == 0.0);

        BoxStackFilter<double, 64, 4> stack;
        stack.Prepare(41, 4);
        CHECK(stack.IsPrepared());
        CHECK(stack.TotalLength() == 41 && stack.LayerCount() == 4);
        CHECK(stack.IsSilent());

        std::vector<double> ir(41, 0.0);
        double irSum = 0.0;
        for (std::size_t n = 0; n < 41; ++n)
        {
            ir[n] = stack.Process(n == 0 ? 1.0 : 0.0);
            CHECK(ir[n] >= 0.0);
            irSum += ir[n];
        }
        CHECK(std::abs(irSum - 1.0) < 1.0e-12);
        for (std::size_t n = 0; n < 41; ++n)
            CHECK(std::abs(ir[n] - ir[40 - n]) < 1.0e-12);
        // After full FIR drain + silence, IsSilent() re-enters true.
        for (int n = 0; n < 10; ++n)
            CHECK(stack.Process(0.0) == 0.0);
        CHECK(stack.IsSilent());

        // Stopband rejection: at f = 0.25 * fs (well above main lobe), 4-layer stack
        // beats a single 41-tap boxcar by > 30 dB.
        BoxSum<double, 64> singleBox;
        double stackPower = 0.0, boxPower = 0.0;
        stack.Reset();
        singleBox.Reset();
        for (int n = 0; n < 256; ++n)
        {
            const double x = std::sin(0.5 * 3.14159265358979323846 * n);
            const double ys = stack.Process(x);
            const double yb = singleBox.ReadWrite(x, 41) / 41.0;
            if (n >= 64)
            {
                stackPower += ys * ys;
                boxPower += yb * yb;
            }
        }
        CHECK(stackPower < 1.0e-4 * boxPower);

        // Step response: strictly monotonic in [0, 1] (zero overshoot).
        stack.Reset(0.0);
        double prev = 0.0;
        for (int n = 0; n < 64; ++n)
        {
            const double y = stack.Process(1.0);
            CHECK(y >= prev - 1.0e-14 && y <= 1.0 + 1.0e-14);
            prev = y;
        }
        CHECK(std::abs(prev - 1.0) < 1.0e-12);

        // Reset(fill) bit-exactness vs fresh Clear(fill) and 8-layer heuristic branch.
        BoxStackFilter<double, 128, 8> eightA, eightB;
        eightA.Prepare(96, 8);
        eightB.Prepare(96, 8);
        for (int n = 0; n < 50; ++n)
            (void)eightA.Process(0.3 * n);
        eightA.Reset(0.75);
        eightB.Clear(0.75);
        for (int n = 0; n < 128; ++n)
        {
            const double x = (n == 10) ? std::numeric_limits<double>::quiet_NaN() : (0.5 + 0.25 * std::cos(0.13 * n));
            CHECK(protocodus::dsp::math::BitsOf(eightA.Process(x))
                  == protocodus::dsp::math::BitsOf(eightB.Process(x)));
        }

        // BoxSum<float> / BoxStackFilter<float> extreme overflow guard
        BoxSum<float, 64> sumF;
        sumF.Reset(1.0e37f);
        CHECK(std::isfinite(sumF.ReadWrite(1.0e37f, 64)));
        BoxStackFilter<float, 64, 4> stackF;
        stackF.Prepare(32, 4);
        CHECK(std::isfinite(stackF.Process(1.0e37f)));
    }
}

} // namespace

int main()
{
    CheckAlignment();
    CheckLinearRamp();
    CheckSlew();
    CheckOnePoleSmootherAndSettlingGlide();
    CheckBatchGlide();
    CheckTriangularSmoother();
    CheckQuinticGlide();
    CheckLiveChanges();
    CheckPendingCrossfader();
    CheckControlCurves();
    CheckDriftSuite();
    CheckTemperaments();
    CheckCrossfadeCurves();
    CheckStereoRouter();
    CheckArpeggiator();
    CheckPassAHardeningRegressions();
    CheckAperiodicPattern();
    CheckAperiodicLfo();
    CheckDyadicWarp();
    CheckBoxSumAndStack();
    return protocodus::dsp::testing::Finish("ProtocodusDSP.Control");
}
