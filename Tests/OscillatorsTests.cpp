// ProtocodusDSP.Oscillators: PolyBlep/PolyBlamp analytic antialiasing, EdgeLevel
// sinc^2 droop compensation, 4-point Lagrange PolyBlep4, and fixed-ring
// SincStepBuffer step integration.

#include "Check.h"

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Oscillators/Blep.h"
#include "ProtocodusDSP/Oscillators/ContactGestures.h"
#include "ProtocodusDSP/Oscillators/Quadrature.h"
#include "ProtocodusDSP/Oscillators/StringRub.h"
#include "ProtocodusDSP/Spectral/Fft.h"

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <vector>

using namespace protocodus::dsp::oscillators;

namespace {

constexpr double kPi = 3.14159265358979323846;

void StringRubKeepsTextureOnItsOwnClock()
{
    static_assert(alignof(StringRub) <= 8);
    // Compare the signed noise and one-pole recurrence independently, then
    // sample the same trajectory at half, double and non-integer rates.
    float draws[2049] {};
    std::uint32_t word = 0x2545F491u;
    const auto pole = static_cast<float>(1.0 - std::exp(-2.0 * kPi * 2000.0 / 96000.0));
    for (int i = 1; i < 2049; ++i)
    {
        word ^= word << 13;
        word ^= word >> 17;
        word ^= word << 5;
        const double signedWord = word >= 0x80000000u ? word - 4294967296.0 : word;
        const float white = static_cast<float>(signedWord / 2147483648.0);
        draws[i] = draws[i - 1] + pole * (white - draws[i - 1]);
    }

    StringRub rub;
    for (double rate : { 8000.0, 44100.0, 48000.0, 88200.0, 96000.0, 192000.0, 384000.0 })
    {
        rub.Prepare(rate);
        for (int pass = 0; pass < 2; ++pass)
        {
            rub.Reset();
            for (int i = 1; i < 2048 * rate / 96000.0; ++i)
            {
                const double t = i * 96000.0 / rate;
                const int n = static_cast<int>(t);
                const double expected = draws[n] + (t - n) * (draws[n + 1] - draws[n]);
                CHECK(std::fabs(rub.Process(0.25f, 0.0, 1.0, 1.0) - expected) < 3.0e-7);
            }
        }
    }

    // One wrap at 1 m/s lasts one sample. The first step ends outside
    // the BLEP tail. Check both edges of the fade and re-entry below it.
    rub.Prepare(96000.0);
    constexpr double spacing = 1.0 / 96000.0;
    for (float speed : { 0.125f, 0.35f, 0.425f, 0.49f, 0.5f, 1.125f })
    {
        rub.Reset();
        const float ridge = rub.Process(speed, spacing, 0.75, 0.0);
        const double gain = speed <= 0.35 ? 1.0 : speed >= 0.49 ? 0.0 : (0.49 - speed) / 0.14;
        CHECK(std::fabs(ridge - gain * 0.75 * (2.0 * speed - 1.0)) < 1.0e-7);
    }
    CHECK(rub.Process(0.125f, spacing, 1.0, 0.0) == -0.5f);
    rub.Reset();
    for (int i = 0; i < 7; ++i)
        rub.Process(0.125f, spacing, 1.0, 0.0);
    CHECK(rub.Process(0.125f, spacing, 1.0, 0.0) == 0.0f); // corrected crest

    for (double rate : { 0.0, -1.0, 1.0e-300, std::numeric_limits<double>::quiet_NaN() })
    {
        rub.Prepare(rate);
        rub.Reset();
        CHECK(std::fabs(rub.Process(0.25f, 0.0, 0.0, 1.0) - draws[1]) < 1.0e-7f);
    }
}

void QuadratureStaysOnTheUnitCircle()
{
    using protocodus::dsp::math::Double2;
    static_assert(alignof(Quadrature<Double2>) <= 8);
    // Opposite signs and unrelated frequencies exercise both lanes. Also
    // verify phase after long runs, where a gain test alone can miss drift.
    const double rates[] { 0.000018375, -0.03519 };
    const auto dc = Double2::Of(std::cos(rates[0]), std::cos(rates[1]));
    const auto ds = Double2::Of(std::sin(rates[0]), std::sin(rates[1]));
    Quadrature<double> scalar[2] { { 1.0, 0.0 }, { 1.0, 0.0 } };
    Quadrature<Double2> pair { Double2::Splat(1.0), Double2::Splat(0.0) };
    auto separate = pair;
    for (int i = 1; i <= 500000; ++i)
    {
        pair = RotateQuadrature(pair.cosine, pair.sine, dc, ds);
        separate = RotateQuadrature<RotationOrder::SeparateProducts>(separate.cosine, separate.sine, dc, ds);
        for (int lane = 0; lane < 2; ++lane)
        {
            auto& phasor = scalar[lane];
            phasor = RotateQuadrature(phasor.cosine, phasor.sine, dc[lane], ds[lane]);
            if (i % 1000 != 0) continue;
            const auto check = [i, step = rates[lane]](double c, double s) {
                CHECK(std::fabs(c * c + s * s - 1.0) < 1.0e-15);
                CHECK(std::fabs(c - std::cos(i * step)) < 1.0e-10);
                CHECK(std::fabs(s - std::sin(i * step)) < 1.0e-10);
            };
            check(phasor.cosine, phasor.sine);
            check(pair.cosine[lane], pair.sine[lane]);
            check(separate.cosine[lane], separate.sine[lane]);
        }
    }
}

double BesselI0Ref(double x) noexcept
{
    double sum = 1.0;
    double term = 1.0;
    const double y = 0.25 * x * x;
    for (int k = 1; term > 1.0e-16 * sum; ++k)
    {
        term *= y / static_cast<double>(k * k);
        sum += term;
    }
    return sum;
}

void PolyBlepSawtoothSuppressesAliasing()
{
    // Prime bin 73 in N = 1024 (~3.42 kHz at 48 kHz): compare alias power of naive vs PolyBLEP sawtooth.
    constexpr std::size_t kN = 1024;
    constexpr std::size_t kFundBin = 73;
    constexpr double step = static_cast<double>(kFundBin) / static_cast<double>(kN);

    auto measureAliasRatio = [&](bool useBlep) {
        std::vector<double> buf(kN);
        double phase = 0.0;
        for (std::size_t n = 0; n < kN; ++n)
        {
            double saw = 2.0 * phase - 1.0;
            if (useBlep)
                saw -= PolyBlep(phase, step);
            buf[n] = saw;
            phase += step;
            if (phase >= 1.0)
                phase -= 1.0;
        }
        double harmPower = 0.0;
        double aliasPower = 0.0;
        for (std::size_t k = 1; k <= kN / 2; ++k)
        {
            std::complex<double> dft(0.0, 0.0);
            for (std::size_t n = 0; n < kN; ++n)
                dft += buf[n] * std::polar(1.0, -2.0 * kPi * static_cast<double>(k * n) / static_cast<double>(kN));
            const double p = std::norm(dft);
            if (k % kFundBin == 0)
                harmPower += p;
            else
                aliasPower += p;
        }
        return aliasPower / harmPower;
    };

    const double naiveAlias = measureAliasRatio(false);
    const double blepAlias = measureAliasRatio(true);
    CHECK(blepAlias < 0.02 * naiveAlias);
}

void PolyBlampTriangleSmoothsCorner()
{
    // Unit-triangle wave slope changes at phase 0 (+4/period) and 0.5 (-4/period).
    constexpr std::size_t kN = 1024;
    constexpr std::size_t kFundBin = 97;
    constexpr double step = static_cast<double>(kFundBin) / static_cast<double>(kN);

    auto measureAliasRatio = [&](bool useBlamp) {
        std::vector<double> buf(kN);
        double phase = 0.0;
        for (std::size_t n = 0; n < kN; ++n)
        {
            double tri = phase < 0.5 ? (4.0 * phase - 1.0) : (3.0 - 4.0 * phase);
            if (useBlamp)
            {
                const double halfPhase = phase >= 0.5 ? (phase - 0.5) : (phase + 0.5);
                tri += 4.0 * PolyBlamp(phase, step) - 4.0 * PolyBlamp(halfPhase, step);
            }
            buf[n] = tri;
            phase += step;
            if (phase >= 1.0)
                phase -= 1.0;
        }
        double harmPower = 0.0;
        double aliasPower = 0.0;
        for (std::size_t k = 1; k <= kN / 2; ++k)
        {
            std::complex<double> dft(0.0, 0.0);
            for (std::size_t n = 0; n < kN; ++n)
                dft += buf[n] * std::polar(1.0, -2.0 * kPi * static_cast<double>(k * n) / static_cast<double>(kN));
            const double p = std::norm(dft);
            if (k % kFundBin == 0 && (k / kFundBin) % 2 == 1)
                harmPower += p;
            else
                aliasPower += p;
        }
        return aliasPower / harmPower;
    };

    const double naiveAlias = measureAliasRatio(false);
    const double blampAlias = measureAliasRatio(true);
    CHECK(blampAlias < 0.025 * naiveAlias);
}

void EdgeLevelMatchesInverseSincSquaredTarget()
{
    static_assert(alignof(EdgeLevel) <= 8, "EdgeLevel alignment > 8");
    EdgeLevel edge;
    constexpr double fs = 48000.0;

    // Exact unity DC gain.
    double dcOut = 0.0;
    for (int n = 0; n < 16; ++n)
        dcOut = edge.Process(1.0);
    CHECK(std::fabs(dcOut - 1.0) < 1.0e-14);

    // Matches 1 + 0.5*sin^2(pi*f/fs) and stays within 0.25 dB of 1/sinc^2(f/fs) up to 0.27*fs.
    for (double f : { 1000.0, 6000.0, 12000.0 })
    {
        edge.Reset();
        const int settle = 64;
        const int len = 512;
        double inSq = 0.0;
        double outSq = 0.0;
        for (int n = 0; n < settle + len; ++n)
        {
            const double x = std::sin(2.0 * kPi * f * static_cast<double>(n) / fs);
            const double y = edge.Process(x);
            if (n >= settle)
            {
                inSq += x * x;
                outSq += y * y;
            }
        }
        const double mag = std::sqrt(outSq / inSq);
        const double x = f / fs;
        const double sinc = std::sin(kPi * x) / (kPi * x);
        const double invSincSq = 1.0 / (sinc * sinc);
        const double dbErr = std::fabs(20.0 * std::log10(mag / invSincSq));
        CHECK(dbErr < 0.25);
    }
}

void PolyBlep4EndpointsAndContinuity()
{
    CHECK(PolyBlep4(-0.01) == 0.0);
    CHECK(PolyBlep4(2.0) == 0.0);
    CHECK(std::fabs(PolyBlep4(0.0) - (-0.5)) < 1.0e-15);
    // Continuous across d = 1.0 and zero at d = 2.0.
    CHECK(std::fabs(PolyBlep4(1.0 - 1.0e-12) - PolyBlep4(1.0)) < 1.0e-11);
    CHECK(std::fabs(PolyBlep4(1.0) - (1.0 / 24.0)) < 1.0e-15);
    CHECK(std::fabs(PolyBlep4(2.0 - 1.0e-12)) < 1.0e-11);
}

void SincStepBufferIntegratesWithoutDrift()
{
    static_assert(alignof(SincStepBuffer<16, 256>) <= 8, "SincStepBuffer alignment > 8");
    SincStepBuffer<16, 256> buf;

    // 1. Single fractional step settles cleanly to exact step height.
    buf.AddStep(0.37, 1.5);
    double out = 0.0;
    for (int n = 0; n < 48; ++n)
        out = buf.ProcessSample();
    CHECK(std::fabs(out - 1.5) < 1.0e-13);

    // 2. Integer step at offset 0.0 produces exact Kronecker-delayed step at kDelay = 16.
    buf.Reset();
    buf.AddStep(0.0, -0.75);
    for (int n = 0; n < 40; ++n)
    {
        const double y = buf.ProcessSample();
        const double want = (n >= static_cast<int>(SincStepBuffer<16, 256>::kDelay)) ? -0.75 : 0.0;
        CHECK(std::fabs(y - want) < 1.0e-12);
    }

    // 3. Long train of up/down steps returns cleanly to exact 0.0 without cumulative drift.
    buf.Reset();
    for (int k = 0; k < 200; ++k)
    {
        buf.AddStep(0.15 + 0.003 * (k % 100), 1.0);
        for (int s = 0; s < 5; ++s)
            (void)buf.ProcessSample();
        buf.AddStep(0.65, -1.0);
        for (int s = 0; s < 5; ++s)
            (void)buf.ProcessSample();
    }
    for (int s = 0; s < 64; ++s)
        out = buf.ProcessSample();
    CHECK(std::fabs(out) < 1.0e-12);
}

void FixedPointSincStepBufferInvariantsAndExactSum()
{
    static_assert(alignof(FixedPointSincStepBuffer) <= 8, "FixedPointSincStepBuffer alignment > 8");
    static_assert(FixedPointSincStepBuffer::kMaxFrames == 256);
    static_assert(FixedPointSincStepBuffer::kSubBits == 14);
    static_assert(FixedPointSincStepBuffer::kPhaseBits == 8);
    static_assert(FixedPointSincStepBuffer::kFracBits == 6);
    static_assert(FixedPointSincStepBuffer::kUnitBits == 20);
    static_assert(FixedPointSincStepBuffer::kLevelBits == 16);

    FixedPointSincStepBuffer buf;
    CHECK(!buf.Pending());
    CHECK(buf.Settled() == 0);

    // Zero delta leaves buffer idle.
    buf.Add(1234, 0);
    CHECK(!buf.Pending());
    CHECK(buf.Settled() == 0);

    // 0. Verify every tap of kFixedBlepTable (257x33) against an independent
    //    integral: tap j is the Kaiser-windowed sinc (beta = 10.0, cutoff =
    //    0.5*fs, half-span kFixedBlepDelay, centred kFixedBlepDelay - 1 + frac
    //    samples after tap 0) integrated over [j - 1, j] by Simpson's rule, as
    //    a share of the whole impulse in Q20; and every row sums to exactly
    //    2^kUnitBits (1048576).
    const double invI0 = 1.0 / BesselI0Ref(10.0);
    const double span = static_cast<double>(detail::kFixedBlepDelay);
    const auto impulse = [&](double t) {
        if (std::fabs(t) >= span)
            return 0.0;
        const double u = t / span;
        const double w = BesselI0Ref(10.0 * std::sqrt(std::fmax(0.0, 1.0 - u * u))) * invI0;
        return w * (std::fabs(t) < 1.0e-12 ? 1.0 : std::sin(kPi * t) / (kPi * t));
    };
    const auto integral = [&](double a, double b) {
        a = std::fmax(a, -span);
        b = std::fmin(b, span);
        if (a >= b)
            return 0.0;
        constexpr int kPanels = 64;
        const double h = (b - a) / kPanels;
        double sum = impulse(a) + impulse(b);
        for (int i = 1; i < kPanels; ++i)
            sum += (i % 2 == 1 ? 4.0 : 2.0) * impulse(a + i * h);
        return sum * h / 3.0;
    };
    double whole = 0.0;
    for (int k = -detail::kFixedBlepDelay; k < detail::kFixedBlepDelay; ++k)
        whole += integral(static_cast<double>(k), static_cast<double>(k + 1));
    for (int phase = 0; phase <= detail::kFixedBlepPhases; ++phase)
    {
        const double frac = static_cast<double>(phase) / static_cast<double>(detail::kFixedBlepPhases);
        const double centre = static_cast<double>(detail::kFixedBlepDelay - 1) + frac;
        double raw[detail::kFixedBlepTaps] {};
        for (int tap = 0; tap < detail::kFixedBlepTaps; ++tap)
            raw[tap] = integral(static_cast<double>(tap - 1) - centre, static_cast<double>(tap) - centre);
        const double scale = static_cast<double>(1 << detail::kFixedBlepUnitBits) / whole;
        std::int32_t expected[detail::kFixedBlepTaps] {};
        std::int64_t expSum = 0;
        int maxTap = 0;
        for (int tap = 0; tap < detail::kFixedBlepTaps; ++tap)
        {
            expected[tap] = static_cast<std::int32_t>(std::llround(raw[tap] * scale));
            expSum += expected[tap];
            if (std::fabs(raw[tap]) > std::fabs(raw[maxTap]))
                maxTap = tap;
        }
        expected[maxTap] += static_cast<std::int32_t>((1 << detail::kFixedBlepUnitBits) - expSum);

        std::int64_t rowSum = 0;
        for (int tap = 0; tap < detail::kFixedBlepTaps; ++tap)
        {
            const std::int32_t got = detail::kFixedBlepTable[phase][tap];
            rowSum += got;
            CHECK(std::abs(got - expected[tap]) <= 1);
        }
        CHECK(rowSum == (std::int64_t{1} << detail::kFixedBlepUnitBits));
    }

    // QuantizeLevel saturates cleanly without UB on NaN, Inf, or out-of-range magnitudes.
    CHECK(FixedPointSincStepBuffer::QuantizeLevel(std::numeric_limits<float>::quiet_NaN()) == 0);
    CHECK(FixedPointSincStepBuffer::QuantizeLevel(1.0e20f) == 2147483647);
    CHECK(FixedPointSincStepBuffer::QuantizeLevel(-1.0e20f) == -2147483647);

    // 1. Single fractional Q14 step (exercises both 8-bit phase and 6-bit frac interp).
    const std::int32_t oneQ16 = FixedPointSincStepBuffer::QuantizeLevel(1.0f);
    CHECK(oneQ16 == (1 << FixedPointSincStepBuffer::kLevelBits));
    const std::int64_t fracPos = (static_cast<std::int64_t>(20) << FixedPointSincStepBuffer::kSubBits) + 4123;
    buf.Add(fracPos, oneQ16);
    CHECK(buf.Pending());
    CHECK(buf.Settled() == oneQ16);

    float out[64] {};
    buf.Read(out, 10, 1.0); // still in flight (sample 20 + 33 taps)
    CHECK(buf.Pending());
    CHECK(buf.Settled() == oneQ16);
    buf.Read(out + 10, 54, 1.0);
    CHECK(!buf.Pending());
    CHECK(buf.Settled() == oneQ16);
    CHECK(out[63] == 1.0f);

    // Reading with Pending() == false still emits settled level.
    float tail[16] {};
    buf.Read(tail, 16, 0.5);
    for (float s : tail)
        CHECK(s == 0.5f);

    // 2. A step at position 0 is the band-limited step about sample
    //    kDelay - 1: half its level there, mirrored either side of it (the
    //    taps are rounded to Q20, hence the 1e-5), nothing before it starts
    //    and its exact level once it has passed.
    buf.Reset();
    CHECK(!buf.Pending() && buf.Settled() == 0);
    buf.Add(0, FixedPointSincStepBuffer::QuantizeLevel(-0.75f));
    float boundary[40] {};
    buf.Read(boundary, 40, 1.0);
    const int middle = FixedPointSincStepBuffer::kDelay - 1;
    CHECK(std::fabs(boundary[middle] + 0.375f) < 1.0e-5f);
    for (int k = 1; k <= middle; ++k)
        CHECK(std::fabs(boundary[middle - k] + boundary[middle + k] + 0.75f) < 1.0e-5f);
    // The step's own overshoot beside the edge: Si(pi)/pi - 1/2 = 8.95% of an
    // ideal one, a little less through the window.
    CHECK(boundary[middle + 1] < -0.75f && boundary[middle + 1] > -0.75f * 1.0895f);
    for (int n = 2 * middle + 1; n < 40; ++n)
        CHECK(boundary[n] == -0.75f);
    CHECK(!buf.Pending());

    // 3. Long train of sub-sample up/down steps returns to exact 0 with zero drift.
    buf.Reset();
    for (int k = 0; k < 500; ++k)
    {
        const std::int64_t upPos = 100 + ((k * 37) % 16000);
        const std::int64_t downPos = (5 << FixedPointSincStepBuffer::kSubBits) + ((k * 53) % 16000);
        buf.Add(upPos, oneQ16);
        buf.Add(downPos, -oneQ16);
        float block[16] {};
        buf.Read(block, 16, 1.0);
    }
    float drain[64] {};
    buf.Read(drain, 64, 1.0);
    CHECK(!buf.Pending());
    CHECK(buf.Settled() == 0);
    CHECK(drain[63] == 0.0f);
    CHECK(buf.Land() == 0.0);

    // 4. Land() settles all steps in flight immediately and clears Pending().
    buf.Reset();
    buf.Add((12 << FixedPointSincStepBuffer::kSubBits) + 777, FixedPointSincStepBuffer::QuantizeLevel(0.25f));
    buf.Add((30 << FixedPointSincStepBuffer::kSubBits) + 999, FixedPointSincStepBuffer::QuantizeLevel(0.5f));
    CHECK(buf.Pending());
    CHECK(buf.Settled() == FixedPointSincStepBuffer::QuantizeLevel(0.75f));
    const double landed = buf.Land();
    CHECK(!buf.Pending());
    CHECK(std::fabs(landed - 0.75) < 1.0e-15);
    CHECK(buf.Settled() == FixedPointSincStepBuffer::QuantizeLevel(0.75f));

    // 5. ReadDelta() yields exact step impulse sum without integrating into sum_.
    buf.Reset();
    buf.Add((2 << FixedPointSincStepBuffer::kSubBits) + 2713, oneQ16);
    float deltas[64] {};
    for (float& d : deltas)
        d = 99.0f; // verify overwrite
    buf.ReadDelta(deltas, 64, 1.0);
    CHECK(!buf.Pending());
    double deltaSum = 0.0;
    for (float d : deltas)
        deltaSum += static_cast<double>(d);
    CHECK(std::fabs(deltaSum - 1.0) < 1.0e-6);
    CHECK(buf.Land() == 0.0);
    CHECK(buf.Settled() == 0);
}

void FixedPointSincStepBufferSuppressesAliasing()
{
    // Band-limited square wave at prime bin 73 in N = 1024 (~3.42 kHz at 48 kHz).
    constexpr int kN = 1024;
    constexpr int kWarmup = 1024;
    constexpr int kFundBin = 73;
    constexpr double kHalfPeriodSamples = static_cast<double>(kN) / (2.0 * static_cast<double>(kFundBin));
    const std::int32_t levelQ16 = FixedPointSincStepBuffer::QuantizeLevel(1.0f);

    // 1. Naive zero-order-hold square wave sampled at host rate.
    std::vector<double> naive(kN);
    for (int n = 0; n < kN; ++n)
    {
        const double phase = std::fmod(static_cast<double>(n) * static_cast<double>(kFundBin) / static_cast<double>(kN), 1.0);
        naive[static_cast<std::size_t>(n)] = phase < 0.5 ? 1.0 : -1.0;
    }

    // 2. FixedPointSincStepBuffer square wave rendered in 256-sample blocks.
    FixedPointSincStepBuffer buf;
    std::vector<float> rendered(kWarmup + kN, 0.0f);
    double nextEdge = 0.0;
    int sign = 1;
    std::int32_t currentQ16 = 0;
    for (int blockStart = 0; blockStart < kWarmup + kN; blockStart += FixedPointSincStepBuffer::kMaxFrames)
    {
        const int blockEnd = blockStart + FixedPointSincStepBuffer::kMaxFrames;
        while (nextEdge < static_cast<double>(blockEnd))
        {
            const double localSample = nextEdge - static_cast<double>(blockStart);
            const auto subPos = static_cast<std::int64_t>(std::llround(localSample * static_cast<double>(FixedPointSincStepBuffer::kSamples)));
            if (subPos < (static_cast<std::int64_t>(FixedPointSincStepBuffer::kMaxFrames) << FixedPointSincStepBuffer::kSubBits))
            {
                const std::int32_t targetQ16 = sign * levelQ16;
                buf.Add(subPos, targetQ16 - currentQ16);
                currentQ16 = targetQ16;
                sign = -sign;
                nextEdge += kHalfPeriodSamples;
            }
            else
            {
                break;
            }
        }
        buf.Read(rendered.data() + blockStart, FixedPointSincStepBuffer::kMaxFrames, 1.0);
    }

    auto measureAliasRatio = [&](const std::vector<double>& sig) {
        double harmPower = 0.0;
        double aliasPower = 0.0;
        for (int k = 1; k <= kN / 2; ++k)
        {
            std::complex<double> dft(0.0, 0.0);
            for (int n = 0; n < kN; ++n)
                dft += sig[static_cast<std::size_t>(n)]
                     * std::polar(1.0, -2.0 * kPi * static_cast<double>(k * n) / static_cast<double>(kN));
            const double p = std::norm(dft);
            if (k % kFundBin == 0 && (k / kFundBin) % 2 == 1)
                harmPower += p;
            else
                aliasPower += p;
        }
        return aliasPower / harmPower;
    };

    std::vector<double> blepWindow(kN);
    for (int n = 0; n < kN; ++n)
        blepWindow[static_cast<std::size_t>(n)] = static_cast<double>(rendered[static_cast<std::size_t>(kWarmup + n)]);

    const double naiveAlias = measureAliasRatio(naive);
    const double blepAlias = measureAliasRatio(blepWindow);
    CHECK(blepAlias < 1.0e-4 * naiveAlias);
}

void ContactGesturesChecks()
{
    static_assert(alignof(ContactGestures<>) <= 8, "ContactGestures alignment > 8");
    static_assert(alignof(ContactGestureProfile) <= 8, "ContactGestureProfile alignment > 8");
    static_assert(alignof(ContactGestureDrive) <= 8, "ContactGestureDrive alignment > 8");

    // 1. QuarticPulse shape invariants: 0 at endpoints, 1 at midpoint, non-negative, symmetric.
    CHECK(ContactGestures<>::QuarticPulse(-1, 11) == 0.0f);
    CHECK(ContactGestures<>::QuarticPulse(0, 11) == 0.0f);
    CHECK(ContactGestures<>::QuarticPulse(10, 11) == 0.0f);
    CHECK(ContactGestures<>::QuarticPulse(11, 11) == 0.0f);
    CHECK(std::fabs(ContactGestures<>::QuarticPulse(5, 11) - 1.0f) < 1.0e-6f);
    for (int i = 0; i < 11; ++i)
    {
        const float p = ContactGestures<>::QuarticPulse(i, 11);
        CHECK(p >= 0.0f && p <= 1.0f + 1.0e-6f);
        CHECK(std::fabs(p - ContactGestures<>::QuarticPulse(10 - i, 11)) < 1.0e-6f);
    }

    // 2. Impact + rebound + staggered multi-finger contacts: finite, bounded, deterministic,
    //    auto-deactivates cleanly, StopChannels works, and voice stealing stays bounded.
    constexpr ContactGestureProfile kKnock { 0.004f, 1800.0f, 0.012f, 0.003f, 0.004f, 0.04f, 0.30f, false, 0, 0.0f, 0.25f };
    constexpr ContactGestureProfile kSlap  { 0.002f, 3600.0f, 0.008f, 0.002f, 0.003f, -0.05f, 0.0f, false, 3, 0.0025f, 0.40f };
    constexpr ContactGestureProfile kSlide { 0.120f, 3000.0f, 0.0005f, 0.0007f, 0.0009f, -0.03f, 0.0f, true, 0, 0.0f, 0.18f };

    ContactGestures<8> gA;
    ContactGestures<8> gB;
    gA.Restart(0x123456789abcdef0ULL);
    gB.Restart(0x123456789abcdef0ULL);
    CHECK(gA.Trigger(kKnock, 0.8f, 1, 48000.0));
    CHECK(gA.Trigger(kSlap, 0.7f, 2, 48000.0));
    CHECK(gB.Trigger(kKnock, 0.8f, 1, 48000.0));
    CHECK(gB.Trigger(kSlap, 0.7f, 2, 48000.0));
    CHECK(gA.Active() && gA.ActiveCount() == 2);

    double energyForce = 0.0, energyAir = 0.0;
    int ticks = 0;
    while (gA.Active() && ticks < 48000)
    {
        const ContactGestureDrive dA = gA.Render();
        const ContactGestureDrive dB = gB.Render();
        CHECK(std::isfinite(dA.force) && std::isfinite(dA.moment) && std::isfinite(dA.pickup)
              && std::isfinite(dA.air) && std::isfinite(dA.airSide));
        CHECK(dA.force == dB.force && dA.moment == dB.moment && dA.pickup == dB.pickup
              && dA.air == dB.air && dA.airSide == dB.airSide);
        energyForce += static_cast<double>(dA.force) * static_cast<double>(dA.force);
        energyAir += static_cast<double>(dA.air) * static_cast<double>(dA.air);
        ++ticks;
    }
    CHECK(!gA.Active() && gA.ActiveCount() == 0);
    CHECK(energyForce > 1.0e-5 && energyAir > 1.0e-7);
    const ContactGestureDrive idle = gA.Render();
    CHECK(idle.force == 0.0f && idle.air == 0.0f);

    // StopChannels removes only targeted channels.
    CHECK(gA.Trigger(kKnock, 0.9f, 1, 48000.0));
    CHECK(gA.Trigger(kSlap, 0.9f, 5, 48000.0));
    CHECK(gA.ActiveCount() == 2);
    gA.StopChannels(1, 2);
    CHECK(gA.ActiveCount() == 1);
    gA.Reset();
    CHECK(!gA.Active() && gA.ActiveCount() == 0);

    // Voice stealing stays <= MaxVoices.
    for (int i = 0; i < 20; ++i)
        CHECK(gA.Trigger(kKnock, 0.6f, i, 48000.0));
    CHECK(gA.ActiveCount() == 8);

    // 3. Rate-invariant bandpass noise RMS normalization across 44.1..192 kHz.
    constexpr ContactGestureProfile kNoiseOnly { 0.040f, 1200.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, false, 0, 0.0f, 0.0f };
    double rmsAtRates[4] {};
    const double rates[4] = { 44100.0, 48000.0, 96000.0, 192000.0 };
    for (int r = 0; r < 4; ++r)
    {
        ContactGestures<4> g;
        g.Restart(0x9e3779b97f4a7c15ULL);
        double sumSq = 0.0;
        int totalSamples = 0;
        for (int hit = 0; hit < 16; ++hit)
        {
            CHECK(g.Trigger(kNoiseOnly, 0.8f, 0, rates[r]));
            while (g.Active())
            {
                const ContactGestureDrive d = g.Render();
                sumSq += static_cast<double>(d.air) * static_cast<double>(d.air);
                ++totalSamples;
            }
        }
        rmsAtRates[r] = std::sqrt(sumSq / static_cast<double>(totalSamples));
        CHECK(rmsAtRates[r] > 0.1);
    }
    for (int r = 1; r < 4; ++r)
    {
        const double ratio = rmsAtRates[r] / rmsAtRates[0];
        CHECK(ratio > 0.85 && ratio < 1.15);
    }

    // 4. Winding-ridge slide profile + Nyquist fade at low sample rate + NaN/Inf rejection.
    {
        ContactGestures<4> g;
        CHECK(g.Trigger(kSlide, 0.75f, 0, 16000.0));
        double slideEnergy = 0.0;
        int steps = 0;
        while (g.Active() && steps < 48000)
        {
            const ContactGestureDrive d = g.Render();
            CHECK(std::isfinite(d.force) && std::isfinite(d.air) && std::isfinite(d.pickup));
            slideEnergy += static_cast<double>(d.air) * static_cast<double>(d.air);
            ++steps;
        }
        CHECK(!g.Active() && slideEnergy > 0.0);

        // Regression S10: Slide profile combined with rebound & extraContacts (voice.end > voice.contact)
        // must clamp sweep age to [0, contact] and wrap phase cleanly without negative drift or NaN.
        constexpr ContactGestureProfile kSlideRebound {
            0.020f, 3200.0f, 0.002f, 0.002f, 0.003f, 0.02f, 0.35f, true, 2, 0.015f, 0.20f
        };
        CHECK(g.Trigger(kSlideRebound, 0.9f, 0, 48000.0));
        double reboundEnergy = 0.0;
        int reboundSteps = 0;
        while (g.Active() && reboundSteps < 48000)
        {
            const ContactGestureDrive d = g.Render();
            CHECK(std::isfinite(d.force) && std::isfinite(d.moment)
                  && std::isfinite(d.pickup) && std::isfinite(d.air) && std::isfinite(d.airSide));
            reboundEnergy += static_cast<double>(d.air) * static_cast<double>(d.air);
            ++reboundSteps;
        }
        CHECK(!g.Active() && reboundSteps > 960 && reboundEnergy > 0.0);

        const float nanF = std::numeric_limits<float>::quiet_NaN();
        const double nanD = std::numeric_limits<double>::quiet_NaN();
        CHECK(!g.Trigger(kKnock, nanF, 0, 48000.0));
        CHECK(!g.Trigger(kKnock, 0.0f, 0, 48000.0));
        CHECK(!g.Trigger(kKnock, -0.5f, 0, 48000.0));
        CHECK(!g.Trigger(kKnock, 0.5f, 0, nanD));
        CHECK(!g.Trigger(kKnock, 0.5f, 0, 4000.0));
        CHECK(!g.Active());
    }

    // 5. Default mode regression-invariance, Aculele equal-pulse impact mode,
    //    O(1) Clear()/Reset(), sample rates 8k/192k, and NaN/Inf/1e20f guards.
    {
        // Aggregate initialization omitting trailing fields matches explicit defaults bit-for-bit.
        constexpr ContactGestureProfile kAggregate12 {
            0.0082f, 620.0f, 0.0110f, 0.0038f, 0.0015f, 0.036f, 0.00f, false, 0, 0.0f, 0.18f, 0.098f
        };
        constexpr ContactGestureProfile kExplicitDefault {
            0.0082f, 620.0f, 0.0110f, 0.0038f, 0.0015f, 0.036f, 0.00f, false, 0, 0.0f, 0.18f, 0.098f, -1.0f, false,
            1.27f, 0.42f, 0.56f, 0.65f, 0.08f, 0.16f, 0.008f, true
        };
        ContactGestures<8> defA, defB;
        CHECK(defA.Trigger(kAggregate12, 0.75f, 0, 48000.0));
        CHECK(defB.Trigger(kExplicitDefault, 0.75f, 0, 48000.0));
        while (defA.Active() || defB.Active())
        {
            const ContactGestureDrive a = defA.Render();
            const ContactGestureDrive b = defB.Render();
            CHECK(a.force == b.force && a.moment == b.moment && a.pickup == b.pickup
                  && a.air == b.air && a.airSide == b.airSide);
        }

        // Custom Aculele trigger-law fields: durationBase/durationVelScale, colourBase/colourVelScale,
        // levelJitter, airJitter (0.0 disables independent air jitter), armJitter, roundContactLength=false.
        {
            ContactGestureProfile aculeleBase {};
            aculeleBase.seconds = 0.010f;
            aculeleBase.colourHz = 1200.0f;
            aculeleBase.body = 1.0f;
            aculeleBase.pickup = 1.0f;
            aculeleBase.air = 1.0f;
            aculeleBase.arm = 0.0f;
            aculeleBase.impact = 0.0f;
            aculeleBase.equalPulses = true;
            aculeleBase.durationBase = 1.15f;
            aculeleBase.durationVelScale = 0.25f;
            aculeleBase.colourBase = 0.65f;
            aculeleBase.colourVelScale = 0.50f;
            aculeleBase.levelJitter = 0.15f;
            aculeleBase.airJitter = 0.0f;
            aculeleBase.armJitter = 0.0f;
            aculeleBase.roundContactLength = false;

            ContactGestures<4> gZeroJitter;
            CHECK(gZeroJitter.Trigger(aculeleBase, 0.8f, 0, 48000.0));
            bool anyAirEqualsForce = false;
            while (gZeroJitter.Active())
            {
                const ContactGestureDrive d = gZeroJitter.Render();
                CHECK(d.force == d.air);
                CHECK(d.moment == 0.0f && d.airSide == 0.0f);
                if (d.force != 0.0f)
                    anyAirEqualsForce = true;
            }
            CHECK(anyAirEqualsForce);

            // Non-zero Acustra airJitter & Aculele armJitter decouple air from force and produce nonzero moment/side.
            ContactGestureProfile withJitters = aculeleBase;
            withJitters.airJitter = 0.16f;
            withJitters.armJitter = 0.014f;
            ContactGestures<4> gWithJitter;
            CHECK(gWithJitter.Trigger(withJitters, 0.8f, 0, 48000.0));
            bool sawAirDiff = false, sawMoment = false;
            while (gWithJitter.Active())
            {
                const ContactGestureDrive d = gWithJitter.Render();
                if (d.air != d.force)
                    sawAirDiff = true;
                if (d.moment != 0.0f && d.airSide != 0.0f)
                    sawMoment = true;
            }
            CHECK(sawAirDiff && sawMoment);

            // Duration law & rounding vs truncation: shorter durationBase produces fewer samples,
            // and roundContactLength=true is >= roundContactLength=false (diff <= 1).
            ContactGestureProfile shortDur = aculeleBase;
            shortDur.durationBase = 0.5f;
            shortDur.durationVelScale = 0.0f;
            ContactGestureProfile longDur = aculeleBase;
            longDur.durationBase = 2.0f;
            longDur.durationVelScale = 0.0f;
            ContactGestures<4> gShort, gLong;
            CHECK(gShort.Trigger(shortDur, 0.5f, 0, 48000.0));
            CHECK(gLong.Trigger(longDur, 0.5f, 0, 48000.0));
            int lenShort = 0, lenLong = 0;
            while (gShort.Active()) { (void)gShort.Render(); ++lenShort; }
            while (gLong.Active()) { (void)gLong.Render(); ++lenLong; }
            CHECK(lenLong > 2 * lenShort);

            ContactGestureProfile truncProf = aculeleBase;
            truncProf.seconds = 0.002f;
            truncProf.durationBase = 1.0f;
            truncProf.durationVelScale = 0.0f;
            truncProf.roundContactLength = false;
            ContactGestureProfile roundProf = truncProf;
            roundProf.roundContactLength = true;
            bool sawOneSampleDiff = false;
            for (int trial = 0; trial < 16; ++trial)
            {
                ContactGestures<4> gT, gR;
                gT.Restart(0x100ULL + static_cast<std::uint64_t>(trial));
                gR.Restart(0x100ULL + static_cast<std::uint64_t>(trial));
                CHECK(gT.Trigger(truncProf, 1.0f, 0, 48000.0));
                CHECK(gR.Trigger(roundProf, 1.0f, 0, 48000.0));
                int lenT = 0, lenR = 0;
                while (gT.Active()) { (void)gT.Render(); ++lenT; }
                while (gR.Active()) { (void)gR.Render(); ++lenR; }
                CHECK(lenR >= lenT && (lenR - lenT) <= 1);
                if (lenR == lenT + 1)
                    sawOneSampleDiff = true;
            }
            CHECK(sawOneSampleDiff);

            // Colour law: higher colourBase increases bandpass zero-crossing rate.
            ContactGestureProfile lowCol = aculeleBase;
            lowCol.seconds = 0.040f;
            lowCol.colourHz = 1000.0f;
            lowCol.colourBase = 0.4f;
            lowCol.colourVelScale = 0.0f;
            ContactGestureProfile highCol = lowCol;
            highCol.colourBase = 3.0f;
            ContactGestures<4> gLowC, gHighC;
            CHECK(gLowC.Trigger(lowCol, 0.5f, 0, 48000.0));
            CHECK(gHighC.Trigger(highCol, 0.5f, 0, 48000.0));
            auto countZcr = [](ContactGestures<4>& g) {
                int zc = 0;
                float prev = 0.0f;
                while (g.Active())
                {
                    const float a = g.Render().air;
                    if ((prev < 0.0f && a > 0.0f) || (prev > 0.0f && a < 0.0f))
                        ++zc;
                    if (a != 0.0f)
                        prev = a;
                }
                return zc;
            };
            CHECK(countZcr(gHighC) > countZcr(gLowC));
        }

        // Impact blend mode: impact=0.0f yields pure friction (force == pickup when body==pickup),
        // impact=0.82f yields strong pulse envelope + attenuated friction, and pickup == body*force.
        constexpr ContactGestureProfile kFretShift {
            0.075f, 1100.0f, 0.0010f, 0.0010f, 0.00028f, -0.046f, 0.0f, false, 0, 0.0f, 0.18f, 0.098f, 0.0f, false
        };
        constexpr ContactGestureProfile kBodyTap {
            0.005f, 1900.0f, 0.0020f, 0.0020f, 0.00029f, 0.024f, 0.0f, false, 0, 0.0f, 0.18f, 0.098f, 0.82f, false
        };
        {
            ContactGestures<8> gFriction, gImpact;
            CHECK(gFriction.Trigger(kFretShift, 0.8f, 0, 48000.0));
            double sumForce = 0.0, sumSqForce = 0.0;
            while (gFriction.Active())
            {
                const ContactGestureDrive d = gFriction.Render();
                CHECK(std::fabs(d.pickup - d.force) < 1.0e-7f);
                sumForce += static_cast<double>(d.force);
                sumSqForce += static_cast<double>(d.force) * static_cast<double>(d.force);
            }
            CHECK(sumSqForce > 1.0e-6);
            // Zero-mean bandpass friction has small DC bias relative to RMS.
            CHECK(std::fabs(sumForce) < 0.25 * std::sqrt(sumSqForce * 4000.0));

            CHECK(gImpact.Trigger(kBodyTap, 0.8f, 0, 48000.0));
            double tapMean = 0.0;
            while (gImpact.Active())
            {
                const ContactGestureDrive d = gImpact.Render();
                CHECK(std::fabs(d.pickup - d.force) < 1.0e-7f);
                tapMean += static_cast<double>(d.force);
            }
            CHECK(tapMean > 0.05);
        }

        // Equal-pulse mode: 4 equally spaced pulses of equal gain (0.25 each) vs 1 single pulse.
        // With spreadSeconds == 0.0f, 4 stacked pulses of 0.25x equal 1 pulse of 1.0x (after same RNG draws).
        constexpr ContactGestureProfile kSinglePulse {
            0.009f, 1850.0f, 0.0014f, 0.0008f, 0.00095f, 0.031f, 0.0f, false, 0, 0.004f, 0.18f, 0.098f, 1.0f, true
        };
        constexpr ContactGestureProfile kFourEqualZeroSpread {
            0.009f, 1850.0f, 0.0014f, 0.0008f, 0.00095f, 0.031f, 0.0f, false, 3, 0.000f, 0.18f, 0.098f, 1.0f, true
        };
        constexpr ContactGestureProfile kFourEqualBrush {
            0.009f, 1850.0f, 0.0014f, 0.0008f, 0.00095f, 0.031f, 0.0f, false, 3, 0.004f, 0.18f, 0.098f, 0.12f, true
        };
        constexpr ContactGestureProfile kFourEqualMute {
            0.011f,  720.0f, 0.0007f, 0.0005f, 0.00022f, 0.029f, 0.0f, false, 3, 0.002f, 0.18f, 0.098f, 0.58f, true
        };
        {
            ContactGestures<8> gBrush, gMute;
            for (double fs : { 8000.0, 48000.0, 192000.0 })
            {
                CHECK(gBrush.Trigger(kFourEqualBrush, 0.85f, 1, fs));
                CHECK(gMute.Trigger(kFourEqualMute, 0.85f, 2, fs));
                int steps = 0;
                double eBrush = 0.0, eMute = 0.0;
                while ((gBrush.Active() || gMute.Active()) && steps < 20000)
                {
                    const ContactGestureDrive db = gBrush.Render();
                    const ContactGestureDrive dm = gMute.Render();
                    CHECK(std::isfinite(db.force) && std::isfinite(db.air) && std::isfinite(db.pickup));
                    CHECK(std::isfinite(dm.force) && std::isfinite(dm.air) && std::isfinite(dm.pickup));
                    eBrush += static_cast<double>(db.force) * static_cast<double>(db.force);
                    eMute += static_cast<double>(dm.force) * static_cast<double>(dm.force);
                    ++steps;
                }
                CHECK(!gBrush.Active() && !gMute.Active());
                CHECK(eBrush > 0.0 && eMute > 0.0);
            }

            // Equal pulses with 4 pulses at spread=0 matches single-pulse peak order (0.25 * 4 == 1.0).
            ContactGestures<8> gOne, gFour0;
            CHECK(gOne.Trigger(kSinglePulse, 1.0f, 0, 48000.0));
            CHECK(gFour0.Trigger(kFourEqualZeroSpread, 1.0f, 0, 48000.0));
            double sumOne = 0.0, sumFour0 = 0.0;
            while (gOne.Active())
                sumOne += static_cast<double>(gOne.Render().force);
            while (gFour0.Active())
                sumFour0 += static_cast<double>(gFour0.Render().force);
            CHECK(std::fabs(sumFour0 - sumOne) < 0.25 * sumOne);

            // Separated equal pulses (long spread) produce 4 distinct equal-gain peaks.
            constexpr ContactGestureProfile kFourDistinct {
                0.002f, 1000.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f, false, 3, 0.010f, 0.0f, 0.098f, 1.0f, true
            };
            ContactGestures<8> gDist;
            CHECK(gDist.Trigger(kFourDistinct, 1.0f, 0, 48000.0));
            std::vector<float> trace;
            while (gDist.Active() && trace.size() < 4000)
                trace.push_back(gDist.Render().force);
            CHECK(!gDist.Active() && trace.size() > 1000);
            // Measure max in each 400-sample pulse window around the 4 pulses: each should be nonzero and similar.
            float peaks[4] {};
            for (int p = 0; p < 4; ++p)
            {
                const std::size_t lo = static_cast<std::size_t>(p * 360);
                const std::size_t hi = std::min(trace.size(), lo + 480);
                for (std::size_t k = lo; k < hi; ++k)
                    peaks[p] = std::max(peaks[p], trace[k]);
                CHECK(peaks[p] > 0.05f);
            }

            // Rebound + equalPulses: secondGain must be scaled by primaryGain (1 / (1 + extraContacts)).
            constexpr ContactGestureProfile kReboundOne {
                0.002f, 1000.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.5f, false, 0, 0.0f, 0.0f, 0.098f, 1.0f, true
            };
            constexpr ContactGestureProfile kReboundFour {
                0.002f, 1000.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.5f, false, 3, 0.0f, 0.0f, 0.098f, 1.0f, true
            };
            ContactGestures<8> gReb1, gReb4;
            CHECK(gReb1.Trigger(kReboundOne, 1.0f, 0, 48000.0));
            CHECK(gReb4.Trigger(kReboundFour, 1.0f, 0, 48000.0));
            float rebPeak1 = 0.0f, rebPeak4 = 0.0f;
            for (int n = 0; (gReb1.Active() || gReb4.Active()) && n < 2000; ++n)
            {
                const float f1 = gReb1.Active() ? gReb1.Render().force : 0.0f;
                const float f4 = gReb4.Active() ? gReb4.Render().force : 0.0f;
                if (n >= 130)
                {
                    rebPeak1 = std::max(rebPeak1, f1);
                    rebPeak4 = std::max(rebPeak4, f4);
                }
            }
            CHECK(rebPeak1 > 0.25f && rebPeak4 > 0.05f);
            CHECK(rebPeak4 < 0.45f * rebPeak1);
        }

        // O(1) Clear() & Reset() equivalence and post-Clear() re-trigger safety.
        {
            ContactGestures<8> g1, g2;
            CHECK(g1.Trigger(kFourEqualBrush, 0.9f, 0, 48000.0));
            CHECK(g1.Trigger(kBodyTap, 0.7f, 1, 48000.0));
            CHECK(g1.ActiveCount() == 2);
            for (int i = 0; i < 20; ++i)
                (void)g1.Render();
            g1.Clear();
            CHECK(!g1.Active() && g1.ActiveCount() == 0);
            const ContactGestureDrive zeroed = g1.Render();
            CHECK(zeroed.force == 0.0f && zeroed.moment == 0.0f && zeroed.pickup == 0.0f
                  && zeroed.air == 0.0f && zeroed.airSide == 0.0f);
            g1.StopChannels(0, 1);
            CHECK(g1.ActiveCount() == 0);

            // Reset() restores seed so output is bit-exact with a fresh instance.
            g1.Reset();
            CHECK(g1.Trigger(kFourEqualMute, 0.8f, 3, 48000.0));
            CHECK(g2.Trigger(kFourEqualMute, 0.8f, 3, 48000.0));
            while (g1.Active() || g2.Active())
            {
                const ContactGestureDrive d1 = g1.Render();
                const ContactGestureDrive d2 = g2.Render();
                CHECK(d1.force == d2.force && d1.moment == d2.moment && d1.pickup == d2.pickup
                      && d1.air == d2.air && d1.airSide == d2.airSide);
            }
        }

        // NaN / +-Inf / hot-float guards on all optional profile fields.
        {
            const float fNan = std::numeric_limits<float>::quiet_NaN();
            const float fInf = std::numeric_limits<float>::infinity();
            const double dInf = std::numeric_limits<double>::infinity();

            ContactGestures<4> g;
            CHECK(!g.Trigger(kFourEqualBrush, fInf, 0, 48000.0));
            CHECK(!g.Trigger(kFourEqualBrush, -fInf, 0, 48000.0));
            CHECK(!g.Trigger(kFourEqualBrush, 0.5f, 0, dInf));
            CHECK(!g.Trigger(kFourEqualBrush, 0.5f, 0, -dInf));
            CHECK(!g.Trigger(kFourEqualBrush, 0.5f, 0, 900000.0));

            ContactGestureProfile badSeconds = kFourEqualBrush;
            badSeconds.seconds = fNan;
            CHECK(!g.Trigger(badSeconds, 0.5f, 0, 48000.0));
            badSeconds.seconds = fInf;
            CHECK(!g.Trigger(badSeconds, 0.5f, 0, 48000.0));

            ContactGestureProfile badOptional {};
            badOptional.seconds = 0.004f;
            badOptional.colourHz = 1.0e20f;
            badOptional.body = fNan;
            badOptional.pickup = fInf;
            badOptional.air = -fInf;
            badOptional.arm = fNan;
            badOptional.rebound = fNan;
            badOptional.extraContacts = 99;
            badOptional.spreadSeconds = 1.0e20f;
            badOptional.roughness = fNan;
            badOptional.referenceSlideSeconds = fNan;
            badOptional.impact = fNan;
            badOptional.equalPulses = true;
            badOptional.durationBase = fNan;
            badOptional.durationVelScale = fInf;
            badOptional.colourBase = -1.0f;
            badOptional.colourVelScale = fNan;
            badOptional.levelJitter = 1.0e20f;
            badOptional.airJitter = fNan;
            badOptional.armJitter = fInf;
            CHECK(g.Trigger(badOptional, 1.0e20f, 0, 48000.0));
            int steps = 0;
            while (g.Active() && steps < 2000)
            {
                const ContactGestureDrive d = g.Render();
                CHECK(std::isfinite(d.force) && std::isfinite(d.moment)
                      && std::isfinite(d.pickup) && std::isfinite(d.air) && std::isfinite(d.airSide));
                ++steps;
            }
            g.Clear();

            badOptional.impact = fInf;
            badOptional.spreadSeconds = fNan;
            badOptional.extraContacts = -5;
            badOptional.body = 1.0f;
            badOptional.pickup = 1.0f;
            badOptional.air = 1.0f;
            badOptional.arm = 0.02f;
            CHECK(g.Trigger(badOptional, 0.5f, 0, 48000.0));
            while (g.Active())
            {
                const ContactGestureDrive d = g.Render();
                CHECK(std::isfinite(d.force) && std::isfinite(d.moment)
                      && std::isfinite(d.pickup) && std::isfinite(d.air) && std::isfinite(d.airSide));
            }
        }
    }
}

void PassAOscillatorsHardeningRegressions()
{
    const double dNan = std::numeric_limits<double>::quiet_NaN();
    const double dInf = std::numeric_limits<double>::infinity();
    const float fNan = std::numeric_limits<float>::quiet_NaN();
    const float fInf = std::numeric_limits<float>::infinity();

    // 1. SincStepBuffer::Prepare(NaN / +Inf / negative / > 700) produces finite step response.
    {
        SincStepBuffer<8, 16> buf;
        for (double badBeta : { dNan, dInf, -dInf, -5.0, 700.0, 1000.0 })
        {
            buf.Prepare(badBeta);
            buf.Reset(dNan);
            buf.AddStep(0.0, 1.0);
            double last = 0.0;
            for (int i = 0; i < 64; ++i)
            {
                last = buf.ProcessSample();
                CHECK(std::isfinite(last));
            }
            CHECK(std::fabs(last - 1.0) < 1.0e-6);
        }
    }

    // 2. StringRub::Process with negative or non-finite speed must stay bounded (never drift to -Inf).
    {
        StringRub rub;
        rub.Prepare(48000.0);
        rub.Reset();
        for (float badSpeed : { -1.0f, -100.0f, fNan, fInf, -fInf })
        {
            for (int i = 0; i < 4096; ++i)
            {
                const float y = rub.Process(badSpeed, 0.0005, 1.0, 0.25);
                CHECK(std::isfinite(y));
                CHECK(std::fabs(y) < 10.0f);
            }
        }
        // Non-finite wrap/gains also stay finite.
        CHECK(std::isfinite(rub.Process(0.5f, dNan, 1.0, 1.0)));
        CHECK(std::isfinite(rub.Process(0.5f, dInf, 1.0, 1.0)));
        CHECK(std::isfinite(rub.Process(0.5f, 0.001, dNan, dInf)));
    }
}

// BandlimitedTrack's residuals, rebuilt independently: the same
// Blackman-windowed sinc (cutoff 0.985 of Nyquist over -24..+24 samples)
// integrated in long double by Simpson's rule on a grid eight times finer than
// the table's, with the C library's sin and cos. Step(t) is the band-limited
// step and Ramp(t) its integral, t in samples from the event.
//
// The tables integrate by the trapezoid rule at h = 1/64, whose error is the
// Euler-Maclaurin term h^2/12 (g'(t) - g'(-24)) for an integrand g: for the
// step h^2/12 f'(t) (up to 2.7e-5), and for the ramp, which integrates the
// trapezoid step by the trapezoid rule again, h^2/12 f(t) twice over. That
// term is the tables' definition, not an error to hide, so the reference adds
// it (f' by a long double central difference) and the tables must then agree
// to float rounding; without it they would be compared to a different curve.
struct ReferenceEdges
{
    static constexpr int kPerSample = 512;
    static constexpr int kHalf = 24;
    static constexpr int kCount = 2 * kHalf * kPerSample + 1;
    std::vector<long double> step = std::vector<long double>(kCount);
    std::vector<long double> ramp = std::vector<long double>(kCount);
    std::vector<long double> stepTrapezoid = std::vector<long double>(kCount);
    std::vector<long double> rampTrapezoid = std::vector<long double>(kCount);
    long double steepest = 0.0L; // max |f'| / total, the step's largest curvature

    static long double Impulse(long double t)
    {
        const long double pi = 3.141592653589793238462643383279502884L;
        const long double sinc = t == 0.0L ? 0.985L : std::sin(pi * 0.985L * t) / (pi * t);
        const long double phase = (t + kHalf) / (2.0L * kHalf);
        return sinc * (0.42L - 0.5L * std::cos(2.0L * pi * phase) + 0.08L * std::cos(4.0L * pi * phase));
    }

    ReferenceEdges()
    {
        const long double h = 1.0L / kPerSample;
        // Simpson over each grid interval, with its midpoint.
        for (int i = 1; i < kCount; ++i)
        {
            const long double a = -kHalf + (i - 1) * h;
            const long double b = a + h;
            step[static_cast<std::size_t>(i)] = step[static_cast<std::size_t>(i - 1)]
                + h / 6.0L * (Impulse(a) + 4.0L * Impulse(0.5L * (a + b)) + Impulse(b));
        }
        const long double total = step.back();
        for (auto& v : step)
            v /= total;
        // The ramp by the end-corrected trapezoid rule (the step's derivative
        // is f / total), accurate to O(h^4) like Simpson's.
        for (int i = 1; i < kCount; ++i)
        {
            const long double a = -kHalf + (i - 1) * h;
            ramp[static_cast<std::size_t>(i)] = ramp[static_cast<std::size_t>(i - 1)]
                + 0.5L * h * (step[static_cast<std::size_t>(i - 1)] + step[static_cast<std::size_t>(i)])
                - h * h / 12.0L * (Impulse(a + h) - Impulse(a)) / total;
        }
        // The window's slope is zero at both ends, so f'(-24) = 0 and the
        // trapezoid total equals the exact one to O(h^4).
        const long double table = 1.0L / 64.0L;
        const long double d = 1.0e-6L;
        for (int i = 0; i < kCount; ++i)
        {
            const long double t = -kHalf + i * h;
            const long double slope = (Impulse(t + d) - Impulse(t - d)) / (2.0L * d) / total;
            steepest = std::max(steepest, std::fabs(slope));
            stepTrapezoid[static_cast<std::size_t>(i)] = step[static_cast<std::size_t>(i)] + table * table / 12.0L * slope;
            rampTrapezoid[static_cast<std::size_t>(i)] = ramp[static_cast<std::size_t>(i)] + table * table / 6.0L * Impulse(t) / total;
        }
    }

    // Linear between grid points, which are 1/512 sample apart.
    long double At(const std::vector<long double>& table, long double t) const
    {
        if (t <= -kHalf)
            return 0.0L;
        if (t >= kHalf)
            return &table == &step || &table == &stepTrapezoid ? 1.0L : table.back() + (t - kHalf);
        const long double x = (t + kHalf) * kPerSample;
        const int i = static_cast<int>(x);
        const long double f = x - i;
        return table[static_cast<std::size_t>(i)] * (1.0L - f) + table[static_cast<std::size_t>(i) + 1] * f;
    }
};

void BandlimitedTrackMatchesIntegratedSinc()
{
    static_assert(alignof(BandlimitedTrack) <= 8, "BandlimitedTrack alignment > 8");
    static_assert(BandlimitedTrack::kHalfWidth == 24 && BandlimitedTrack::kTableLength == 3073);
    const auto reference = std::make_unique<ReferenceEdges>();

    // Every table point against the reference, the slope residual as Ramp(t) - max(t, 0).
    double worstStepTable = 0.0;
    double worstSlopeTable = 0.0;
    double worstStepExact = 0.0;
    for (int i = 0; i < BandlimitedTrack::kTableLength; ++i)
    {
        const long double t = -24.0L + static_cast<long double>(i) / 64.0L;
        const long double ramp = reference->At(reference->rampTrapezoid, t) - (t > 0.0L ? t : 0.0L);
        const long double stepValue = BandlimitedTrack::StepResponse()[static_cast<std::size_t>(i)];
        worstStepTable = std::max(worstStepTable, static_cast<double>(std::fabs(stepValue - reference->At(reference->stepTrapezoid, t))));
        worstStepExact = std::max(worstStepExact, static_cast<double>(std::fabs(stepValue - reference->At(reference->step, t))));
        worstSlopeTable = std::max(worstSlopeTable, static_cast<double>(std::fabs(BandlimitedTrack::SlopeResidual()[static_cast<std::size_t>(i)] - ramp)));
    }

    // A step of -2 from 0.25 and a slope change of 0.01 a sample, each at
    // offsets across the sample, against the band-limited step and ramp at
    // every output sample's time from the event. At offset 1 the event falls
    // on the instant of the sample advanced last, which must take the half
    // step (0.25 - 1), not a spike.
    double worstStep = 0.0;
    double worstSlope = 0.0;
    for (const float offset : {0.0f, 0.1f, 0.37f, 0.5f, 0.75f, 0.999f, 1.0f})
    {
        BandlimitedTrack stepTrack;
        stepTrack.Prime(0.25f);
        stepTrack.AddStep(-2.0f, offset);
        BandlimitedTrack slopeTrack;
        slopeTrack.Prime(0.0f);
        slopeTrack.AddSlope(0.01f, offset);
        for (int k = 0; k < 80; ++k)
        {
            const long double q = static_cast<long double>(k - 24) + offset; // output time from the event
            const float stepOut = stepTrack.Advance(-1.75f);
            const float slopeOut = slopeTrack.Advance(0.01f * (static_cast<float>(k) + offset));
            worstStep = std::max(worstStep, static_cast<double>(std::fabs(stepOut - (0.25L - 2.0L * reference->At(reference->stepTrapezoid, q)))));
            worstSlope = std::max(worstSlope, static_cast<double>(std::fabs(slopeOut - 0.01L * reference->At(reference->rampTrapezoid, q))));
            if (offset == 1.0f && k == 23)
                CHECK(std::fabs(stepOut + 0.75f) < 1.0e-6f);
        }
    }
    std::printf("BandlimitedTrack: tables %.3g / %.3g from the trapezoid-integrated sinc (%.3g from the exact integral), "
                "step %.3g, slope %.3g\n",
                worstStepTable, worstSlopeTable, worstStepExact, worstStep, worstSlope);
    // Stored as floats: half a float ulp at 1 is 6e-8; one ulp (1.19e-7) leaves
    // room for the O(h^4) Euler-Maclaurin remainder and the 1/512 grid's
    // interpolation, both below 1e-9 here.
    CHECK(worstStepTable < 1.2e-7);
    CHECK(worstSlopeTable < 1.2e-7);
    // The trapezoid term itself is what the table differs from the exact
    // integral by: h^2/12 max|f'|, within the same float allowance.
    CHECK(std::fabs(worstStepExact - static_cast<double>(reference->steepest / (12.0L * 64.0L * 64.0L))) < 1.2e-7);
    // A read between table points adds linear interpolation's error, at most
    // h^2/8 times the curve's second derivative (|f'| for the step, |f| <= 0.985
    // for the ramp) times the height, plus the table's float allowance and the
    // float sum of up to 48 residuals and the naive sample (a few ulp of 1).
    const double interpolationStep = 2.0 * static_cast<double>(reference->steepest) / (8.0 * 64.0 * 64.0);
    const double interpolationSlope = 0.01 * 0.985 / (8.0 * 64.0 * 64.0);
    CHECK(worstStep < interpolationStep + 2.0 * 1.2e-7 + 4.0 * 1.2e-7);
    CHECK(worstSlope < interpolationSlope + 0.01 * 1.2e-7 + 4.0 * 6.0e-8);
}

void BandlimitedTrackSawIsFlatAndAliasFree()
{
    // A 1001 Hz saw at 48 kHz, its wrap a -2 step: every harmonic to 16 kHz at
    // 1/n within 0.02 dB (no 1/sinc tilt), every other component below 20 kHz
    // under -90 dB. 4-term Blackman-Harris window over 65536 samples.
    constexpr std::size_t kN = 1 << 16;
    constexpr double fs = 48000.0;
    constexpr double f0 = 1001.0;
    const double increment = f0 / fs;
    BandlimitedTrack track;
    std::vector<double> y(kN);
    double phase = 0.37;
    for (std::size_t n = 0; n < kN + 4096; ++n)
    {
        if (n > 0)
        {
            phase += increment;
            if (phase >= 1.0)
            {
                phase -= 1.0;
                track.AddStep(-2.0f, static_cast<float>(phase / increment));
            }
        }
        const float out = track.Advance(static_cast<float>(2.0 * phase - 1.0));
        if (n >= 4096)
            y[n - 4096] = out;
    }
    auto fft = std::make_unique<protocodus::dsp::spectral::RealFft<double, kN>>();
    std::vector<double> x(kN), re(kN / 2 + 1), im(kN / 2 + 1);
    for (std::size_t i = 0; i < kN; ++i)
    {
        const double a = 2.0 * kPi * static_cast<double>(i) / static_cast<double>(kN);
        x[i] = y[i] * (0.35875 - 0.48829 * std::cos(a) + 0.14128 * std::cos(2.0 * a) - 0.01168 * std::cos(3.0 * a));
    }
    fft->Forward(x.data(), re.data(), im.data());
    auto power = [&](std::size_t k) { return re[k] * re[k] + im[k] * im[k]; };
    auto band = [&](double f) {
        const long centre = std::lround(f / fs * static_cast<double>(kN));
        double p = 0.0;
        for (long k = centre - 4; k <= centre + 4; ++k)
            p += power(static_cast<std::size_t>(k));
        return p;
    };
    const double fundamental = band(f0);
    std::vector<char> harmonic(kN / 2 + 1, 0);
    double worstLevel = 0.0;
    for (int h = 1; h * f0 < 0.5 * fs; ++h)
    {
        const long centre = std::lround(h * f0 / fs * static_cast<double>(kN));
        for (long k = centre - 6; k <= centre + 6 && k <= static_cast<long>(kN / 2); ++k)
            harmonic[static_cast<std::size_t>(k)] = 1;
        if (h * f0 <= 16000.0)
            worstLevel = std::max(worstLevel, std::fabs(10.0 * std::log10(band(h * f0) / fundamental) + 20.0 * std::log10(h)));
    }
    double worstAlias = 0.0;
    for (std::size_t k = 8; k < static_cast<std::size_t>(20000.0 / fs * static_cast<double>(kN)); ++k)
        if (!harmonic[k])
            worstAlias = std::max(worstAlias, power(k));
    const double aliasDb = 10.0 * std::log10(worstAlias / fundamental);
    std::printf("BandlimitedTrack 1001 Hz saw: harmonic level error %.4f dB to 16 kHz, worst alias %.1f dB\n", worstLevel, aliasDb);
    CHECK(worstLevel < 0.02);
    CHECK(aliasDb < -90.0);
}

} // namespace

int main()
{
    StringRubKeepsTextureOnItsOwnClock();
    QuadratureStaysOnTheUnitCircle();
    PolyBlepSawtoothSuppressesAliasing();
    PolyBlampTriangleSmoothsCorner();
    EdgeLevelMatchesInverseSincSquaredTarget();
    PolyBlep4EndpointsAndContinuity();
    SincStepBufferIntegratesWithoutDrift();
    FixedPointSincStepBufferInvariantsAndExactSum();
    FixedPointSincStepBufferSuppressesAliasing();
    ContactGesturesChecks();
    PassAOscillatorsHardeningRegressions();
    BandlimitedTrackMatchesIntegratedSinc();
    BandlimitedTrackSawIsFlatAndAliasFree();
    return protocodus::dsp::testing::Finish("ProtocodusDSP.Oscillators");
}
