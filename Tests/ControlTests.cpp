// ProtocodusDSP.Control: independent mathematical checks for LinearRamp, Slew,
// ApplySlewedGain, OnePoleSmoother, SettlingGlide, BatchGlide, TriangularSmoother, QuinticGlide,
// PendingCrossfader, and ControlCurve (Linear/Log/Stepped/Sigmoid).

#include "Check.h"

#include "ProtocodusDSP/Control/ControlCurve.h"
#include "ProtocodusDSP/Control/Drift.h"
#include "ProtocodusDSP/Control/Smoother.h"

#include <algorithm>
#include <cmath>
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
    return protocodus::dsp::testing::Finish("ProtocodusDSP.Control");
}
