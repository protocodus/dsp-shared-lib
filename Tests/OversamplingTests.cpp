// ProtocodusDSP.Oversampling: independent mathematical checks for IIR polyphase
// half-bands (Elliptic12, Hiir19, Fast2, PolyphaseDecimator, Adaptive),
// linear-phase FIR half-bands (Kaiser, Remez 8x, StereoFirOversampler 0/31/37
// latency + ProcessDualIn), and RateBridge (128-bit IEEE-754 grid, 64-tap
// Float4 scatter/gather, and zero-vector WindowedSincResampler).

#include "Check.h"

#include "ProtocodusDSP/Oversampling/BinomialDecimator.h"
#include "ProtocodusDSP/Oversampling/LinearPhaseHalfband.h"
#include "ProtocodusDSP/Oversampling/PolyphaseHalfband.h"
#include "ProtocodusDSP/Oversampling/PolyphaseResampler.h"
#include "ProtocodusDSP/Oversampling/RateBridge.h"
#include "ProtocodusDSP/Oversampling/RateIsland.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

using namespace protocodus::dsp;

namespace {

constexpr double kPi = 3.14159265358979323846;

template <typename Fn>
double MeasureSineGainDb(double normFreq, int settleSamples, int measureSamples, Fn&& fn)
{
    double cc = 0.0, ss = 0.0, cs = 0.0, yc = 0.0, ys = 0.0;
    const double w = 2.0 * kPi * normFreq;
    for (int i = 0; i < settleSamples + measureSamples; ++i)
    {
        const double angle = w * static_cast<double>(i);
        const double x = std::sin(angle);
        const double y = fn(x);
        if (i >= settleSamples)
        {
            const double c = std::cos(angle);
            cc += c * c;
            ss += x * x;
            cs += c * x;
            yc += y * c;
            ys += y * x;
        }
    }
    const double det = cc * ss - cs * cs;
    const double a = (ss * yc - cs * ys) / det;
    const double b = (cc * ys - cs * yc) / det;
    return 20.0 * std::log10(std::fmax(1.0e-12, std::hypot(a, b)));
}

// Recover the complete high-rate impulse response, including the phases
// that a single impulse followed by host-rate reads would miss.
void CheckKaiser31()
{
    using Profile = oversampling::Kaiser31;
    Profile::Decimator<4> mono;
    Profile::Decimator<4, math::Double2> stereo;
    for (const int factor : { 2, 4 })
    {
        Profile::Prepare(mono, factor);
        Profile::Prepare(stereo, factor);
        const int centre = factor * 31;
        CHECK(mono.TotalTaps() == 2 * centre + 1);
        CHECK(mono.OutputDelaySamples() == 31.0);
        CHECK(stereo.OutputDelaySamples() == 31.0);
        std::vector<double> impulse(static_cast<std::size_t>(2 * centre + 1));
        for (int phase = 0; phase < factor; ++phase)
        {
            mono.Reset();
            stereo.Reset();
            for (int frame = 0; frame < 64; ++frame)
            {
                double input[4] {};
                for (int sub = 0; sub < factor; ++sub)
                {
                    const double x = (frame == 0 && sub == phase) ? 1.0 : 0.0;
                    input[sub] = x;
                    stereo.Push(math::Double2::Of(x, -0.5 * x));
                }
                const double tap = mono.Decimate(input);
                const auto pair = stereo.Output();
                CHECK(pair[0] == tap && pair[1] == -0.5 * tap);
                const int lag = frame * factor + factor - 1 - phase;
                if (lag <= 2 * centre)
                    impulse[static_cast<std::size_t>(lag)] = tap;
                else
                    CHECK(tap == 0.0);
            }
        }

        for (int i = 0; i < centre; ++i)
            CHECK(impulse[i] == impulse[2 * centre - i]);
        // Zero-phase frequency response at the narrowest design rate.
        const auto gain = [&](int hz) {
            const double w = (2.0 * kPi * hz) / (44100.0 * factor);
            double response = impulse[centre];
            for (int i = 1; i <= centre; ++i)
                response += 2.0 * impulse[centre + i] * std::cos(w * i);
            return std::abs(response);
        };
        CHECK(std::abs(gain(0) - 1.0) < 1.0e-14);
        for (int hz = 0; hz <= 20000; hz += 10)
            CHECK(std::abs(20.0 * std::log10(gain(hz))) < 0.001);
        for (int hz = 24100; hz <= 22050 * factor; hz += 10)
            CHECK(gain(hz) < std::pow(10.0, -90.0 / 20.0));
    }
    Profile::Prepare(mono, 1);
    const double sample = -0.375;
    CHECK(mono.OutputDelaySamples() == 0.0);
    CHECK(mono.Decimate(&sample) == sample);
}

void CheckAlignment()
{
    static_assert(alignof(oversampling::Fast2Halfband2x<float>) <= 8, "alignment > 8");
    static_assert(alignof(oversampling::Elliptic12Halfband2x<double>) <= 8, "alignment > 8");
    static_assert(alignof(oversampling::Hiir19Halfband2x<math::Double2>) <= 8, "alignment > 8");
    static_assert(alignof(oversampling::PolyphaseDecimator<float, 4>) <= 8, "alignment > 8");
    static_assert(alignof(oversampling::AdaptivePolyphaseOversampler<double>) <= 8, "alignment > 8");
    static_assert(alignof(oversampling::KaiserHalfband2x<6>) <= 8, "alignment > 8");
    static_assert(alignof(oversampling::KaiserHalfband2xN<32, float, 3>) <= 8, "alignment > 8");
    static_assert(alignof(oversampling::KaiserHalfbandUpsampler2xN<32, math::Double2, 2>) <= 8, "alignment > 8");
    static_assert(alignof(oversampling::IntegerFactorDecimator<32, 8, float, 2>) <= 8, "alignment > 8");
    static_assert(alignof(oversampling::IntegerFactorDecimator<62, 4, double, 1>) <= 8, "alignment > 8");
    static_assert(alignof(oversampling::IntegerFactorDecimator<62, 4, math::Double2, 1>) <= 8, "alignment > 8");
    static_assert(alignof(oversampling::LinearPhaseDownsampler8x<math::Double2>) <= 8, "alignment > 8");
    static_assert(alignof(oversampling::LinearPhaseOversampler8x<math::Double2>) <= 8, "alignment > 8");
    static_assert(alignof(oversampling::StereoFirOversampler) <= 8, "alignment > 8");
    static_assert(alignof(oversampling::RateBridge<2>) <= 8, "alignment > 8");
    static_assert(alignof(oversampling::WindowedSincResampler<64, 256>) <= 8, "alignment > 8");
}

// Exercise phase, rounding order and tail handling against the original
// two-register allpasses, including host-rate history on factor changes.
void CheckCompactDecimators()
{
    using namespace oversampling;
    static_assert(sizeof(Fast2Decimator2x) <= 6 * sizeof(float));
    static_assert(sizeof(Hiir19Decimator2x) == 12 * sizeof(float));

    PolyphaseDecimator<float, 4, Fast2Decimator2x> fast;
    PolyphaseDecimator<float, 4> reference;
    for (int stages : { 0, 4, 1, 3, 2, 0, 1, 4 })
    {
        fast.KeepStages(stages);
        reference.KeepStages(stages);
        for (int frame = 0; frame < 128; ++frame)
        {
            std::array<float, 16> a {};
            if (frame < 32)
                for (std::size_t i = 0; i < a.size(); ++i)
                    a[i] = static_cast<float>(std::sin(17.0 * frame + i));
            auto b = a;
            CHECK(fast.Process(a.data(), stages) == reference.Process(b.data(), stages));
            CHECK(a == b);
            if (frame == 64)
            {
                fast.FlushTiny();
                reference.FlushTiny();
            }
        }
    }

    struct Allpass
    {
        float x1 = 0.0f, y1 = 0.0f;
        float Process(float x, float a)
        {
            y1 = a * x + x1 - a * y1;
            x1 = x;
            return y1;
        }
    };
    Hiir19Decimator2x dec;
    for (int phase = 0; phase <= 1; ++phase)
    {
        dec.Reset();
        Allpass even[5] {}, odd[4] {};
        float delay = 0.0f;
        for (int i = 0; i < 2048; ++i)
        {
            const float x = i == 0 ? 1.0f : (i < 128 ? static_cast<float>(std::cos(i)) : 0.0f);
            float a = phase == 0 ? x : 0.0f;
            float b = delay;
            delay = phase == 1 ? x : 0.0f;
            const float actual = dec.Decimate(a, delay);
            for (std::size_t j = 0; j < 5; ++j)
                a = even[j].Process(a, static_cast<float>(Hiir19Halfband2x<float>::kCoeffsA[j]));
            for (std::size_t j = 0; j < 4; ++j)
                b = odd[j].Process(b, static_cast<float>(Hiir19Halfband2x<float>::kCoeffsB[j]));
            CHECK(actual == 0.5f * (a + b));
        }
        dec.FlushTiny();
        CHECK(dec.HasNoSubnormalState());
        CHECK(dec.Decimate(0.0f, 0.0f) == 0.0f);
    }

    const auto checkFlush = [](auto stage) {
        const float fNan = std::numeric_limits<float>::quiet_NaN();
        stage.Decimate(0.0f, std::numeric_limits<float>::denorm_min());
        CHECK(!stage.HasNoSubnormalState());
        stage.FlushTiny();
        CHECK(stage.HasNoSubnormalState());
        CHECK(stage.Decimate(0.0f, 0.0f) == 0.0f);
        stage.Decimate(fNan, fNan);
        stage.FlushTiny();
        CHECK(stage.Decimate(0.0f, 0.0f) == 0.0f);
        stage.Decimate(0.25f, 0.5f);
        stage.Reset();
        CHECK(stage.Decimate(0.0f, 0.0f) == 0.0f);
    };
    checkFlush(Fast2Decimator2x{});
    checkFlush(Hiir19Decimator2x{});
}

void CheckPolyphaseHalfband()
{
    // Elliptic12Halfband2x passband flatness and >120 dB stopband rejection.
    {
        oversampling::Elliptic12Halfband2x<double> hb;
        for (double nf : { 0.05, 0.15, 0.40 })
        {
            hb.Reset();
            const double gainDb = MeasureSineGainDb(nf, 256, 512, [&](double x) {
                double u0 = 0.0, u1 = 0.0;
                hb.Upsample(x, u0, u1);
                return hb.Downsample(u0, u1);
            });
            CHECK(std::fabs(gainDb) < 0.01);
        }

        hb.Reset();
        double sumSq = 0.0;
        const int settle = 512, meas = 1024;
        const double w = 2.0 * kPi * 0.35;
        for (int i = 0; i < settle + meas; ++i)
        {
            const double y = hb.Downsample(std::sin(w * (2 * i)), std::sin(w * (2 * i + 1)));
            if (i >= settle)
                sumSq += y * y;
        }
        const double stopDb = 20.0 * std::log10(std::fmax(1.0e-12, std::sqrt(sumSq / meas) * std::sqrt(2.0)));
        CHECK(stopDb < -120.0);
    }

    // Hiir19Halfband2x Double2 passband flatness, >100 dB stopband rejection, and lane independence.
    {
        oversampling::Hiir19Halfband2x<math::Double2> hiir;
        const double gainDb = MeasureSineGainDb(0.15, 256, 512, [&](double x) {
            math::Double2 u0 {}, u1 {};
            hiir.Upsample(math::Double2::Of(x, -0.5 * x), u0, u1);
            const math::Double2 y = hiir.Downsample(u0, u1);
            CHECK(std::fabs(y[1] + 0.5 * y[0]) < 1.0e-12);
            return y[0];
        });
        CHECK(std::fabs(gainDb) < 0.01);

        hiir.Reset();
        double sumSq = 0.0;
        const double w = 2.0 * kPi * 0.35;
        for (int i = 0; i < 1536; ++i)
        {
            const math::Double2 y = hiir.Downsample(
                math::Double2::Splat(std::sin(w * (2 * i))),
                math::Double2::Splat(std::sin(w * (2 * i + 1))));
            if (i >= 512)
                sumSq += y[0] * y[0];
        }
        const double stopDb = 20.0 * std::log10(std::fmax(1.0e-12, std::sqrt(sumSq / 1024) * std::sqrt(2.0)));
        CHECK(stopDb < -100.0);

        // ClearLane(0/1) zeroes only the target lane while preserving the other lane bit-for-bit.
        hiir.Reset();
        for (int i = 0; i < 32; ++i)
        {
            math::Double2 u0 {}, u1 {};
            hiir.Upsample(math::Double2::Of(0.4 * std::sin(0.2 * i), -0.3 * std::cos(0.17 * i)), u0, u1);
            (void)hiir.Downsample(u0, u1);
        }
        auto hiirRef0 = hiir;
        hiir.ClearLane(0);
        hiir.ClearLane(-1); // out-of-range lane is a safe no-op
        hiir.ClearLane(2);
        {
            math::Double2 u0 {}, u1 {}, r0 {}, r1 {};
            hiir.Upsample(math::Double2::Of(0.0, 0.25), u0, u1);
            hiirRef0.Upsample(math::Double2::Of(0.0, 0.25), r0, r1);
            CHECK(u0[0] == 0.0 && u1[0] == 0.0);
            CHECK(u0[1] == r0[1] && u1[1] == r1[1]);
            const math::Double2 d = hiir.Downsample(math::Double2::Of(0.0, 0.15), math::Double2::Of(0.0, -0.2));
            const math::Double2 dr = hiirRef0.Downsample(math::Double2::Of(0.0, 0.15), math::Double2::Of(0.0, -0.2));
            CHECK(d[0] == 0.0 && d[1] == dr[1]);
        }

        auto hiirRef1 = hiir;
        hiir.ClearLane(1);
        {
            math::Double2 u0 {}, u1 {}, r0 {}, r1 {};
            hiir.Upsample(math::Double2::Of(-0.35, 0.0), u0, u1);
            hiirRef1.Upsample(math::Double2::Of(-0.35, 0.0), r0, r1);
            CHECK(u0[1] == 0.0 && u1[1] == 0.0);
            CHECK(u0[0] == r0[0] && u1[0] == r1[0]);
            const math::Double2 d = hiir.Downsample(math::Double2::Of(0.1, 0.0), math::Double2::Of(-0.05, 0.0));
            const math::Double2 dr = hiirRef1.Downsample(math::Double2::Of(0.1, 0.0), math::Double2::Of(-0.05, 0.0));
            CHECK(d[1] == 0.0 && d[0] == dr[0]);
        }

        oversampling::Fast2Halfband2x<math::Float2> fastF2;
        math::Float2 fu0 {}, fu1 {};
        fastF2.Upsample(math::Float2::Of(0.5f, -0.5f), fu0, fu1);
        (void)fastF2.Downsample(fu0, fu1);
        auto fastRef = fastF2;
        fastF2.ClearLane(1);
        fastF2.Upsample(math::Float2::Of(0.25f, 0.0f), fu0, fu1);
        math::Float2 ru0 {}, ru1 {};
        fastRef.Upsample(math::Float2::Of(0.25f, 0.0f), ru0, ru1);
        CHECK(fu0[1] == 0.0f && fu1[1] == 0.0f && fu0[0] == ru0[0] && fu1[0] == ru1[0]);

        oversampling::Fast2Halfband2x<float> fastScalar;
        float su0 = 1.0f, su1 = 1.0f;
        fastScalar.Upsample(0.75f, su0, su1);
        fastScalar.ClearLane(0);
        fastScalar.Upsample(0.0f, su0, su1);
        CHECK(su0 == 0.0f && su1 == 0.0f);

        // FlushTiny zeroes NaN consistently across double, float, Float2, and Double2.
        const double dNan = std::numeric_limits<double>::quiet_NaN();
        const float fNan = std::numeric_limits<float>::quiet_NaN();
        oversampling::Fast2Halfband2x<double> nanD;
        double nd0 = 0.0, nd1 = 0.0;
        nanD.Upsample(dNan, nd0, nd1);
        nanD.FlushTiny();
        nanD.Upsample(0.0, nd0, nd1);
        CHECK(nd0 == 0.0 && nd1 == 0.0);

        oversampling::Fast2Halfband2x<math::Float2> nanF2;
        math::Float2 nf0 {}, nf1 {};
        nanF2.Upsample(math::Float2::Of(fNan, -fNan), nf0, nf1);
        nanF2.FlushTiny();
        nanF2.Upsample(math::Float2::Splat(0.0f), nf0, nf1);
        CHECK(nf0[0] == 0.0f && nf0[1] == 0.0f && nf1[0] == 0.0f && nf1[1] == 0.0f);
    }

    // PolyphaseDecimator 1x..16x DC unity, KeepStages retention, and FlushTiny.
    {
        oversampling::PolyphaseDecimator<float, 4> dec;
        for (int stages = 1; stages <= 4; ++stages)
        {
            dec.Reset();
            const int n = 1 << stages;
            std::array<float, 16> buf {};
            float out = 0.0f;
            for (int iter = 0; iter < 64; ++iter)
            {
                for (int k = 0; k < n; ++k)
                    buf[static_cast<std::size_t>(k)] = 1.0f;
                out = dec.Process(buf.data(), stages);
            }
            CHECK(std::fabs(out - 1.0f) < 1.0e-5f);
        }

        // KeepStages(2) preserves stages 0..1 while clearing stages 2..3.
        dec.Reset();
        std::array<float, 16> buf {};
        for (int iter = 0; iter < 16; ++iter)
        {
            buf.fill(0.5f);
            (void)dec.Process(buf.data(), 4);
        }
        auto decRef = dec;
        dec.KeepStages(2);
        std::array<float, 4> bufA { 0.2f, -0.1f, 0.3f, 0.4f };
        std::array<float, 4> bufB = bufA;
        CHECK(dec.Process(bufA.data(), 2) == decRef.Process(bufB.data(), 2));

        // Silent decay + FlushTiny clears sub-threshold state.
        for (int iter = 0; iter < 512; ++iter)
        {
            buf.fill(0.0f);
            (void)dec.Process(buf.data(), 4);
        }
        dec.FlushTiny();
        buf.fill(0.0f);
        CHECK(dec.Process(buf.data(), 4) == 0.0f);
    }

    // AdaptivePolyphaseOversampler rate tiers and round-trip flatness.
    {
        oversampling::AdaptivePolyphaseOversampler<double> os;
        os.Prepare(44100.0, true);
        CHECK(os.factor == 4 && os.LatencySamples() == 8 && os.InternalSampleRate(44100.0) == 176400.0);
        os.Prepare(88200.0, true);
        CHECK(os.factor == 2 && os.LatencySamples() == 6);
        os.Prepare(192000.0, true);
        CHECK(os.factor == 1 && os.LatencySamples() == 0);
        os.Prepare(48000.0, false);
        CHECK(os.factor == 2);

        // LatencySamples() is the low-frequency group delay, rounded: the
        // impulse response's centroid (the group delay at DC) is 5.50 at 2x
        // and 8.25 at 4x.
        for (const double fs : { 44100.0, 48000.0, 88200.0 })
        {
            os.Prepare(fs, true);
            double moment = 0.0, area = 0.0;
            for (int n = 0; n < 8192; ++n)
            {
                const double h = os.ProcessSample(n == 0 ? 1.0 : 0.0, [](double v) { return v; });
                moment += n * h;
                area += h;
            }
            CHECK(std::fabs(moment / area - os.LatencySamples()) < 0.51); // 5.498 rounds up to 6
        }

        os.Prepare(44100.0, true);
        const double gainDb = MeasureSineGainDb(0.10, 256, 512, [&](double x) {
            return os.ProcessSample(x, [](double s) { return s; });
        });
        CHECK(std::fabs(gainDb) < 0.01);
    }
}

void CheckLinearPhaseHalfband()
{
    // KaiserHalfband2x (23-tap beta=7.5, 63-tap beta=8.0, 111-tap beta=8.0).
    {
        auto checkKaiser = [](auto& up, auto& dn, double beta, double stopNormFreq, double minStopDb) {
            up.Design(beta);
            dn.Design(beta);
            const double passDb = MeasureSineGainDb(0.15, 256, 512, [&](double x) {
                double f0 = 0.0, f1 = 0.0;
                up.Upsample(x, f0, f1);
                return dn.Decimate(f0, f1);
            });
            CHECK(std::fabs(passDb) < 0.01);

            dn.Clear();
            double sumSq = 0.0;
            const double w = 2.0 * kPi * stopNormFreq;
            for (int i = 0; i < 1024; ++i)
            {
                const double y = dn.Decimate(std::sin(w * (2 * i)), std::sin(w * (2 * i + 1)));
                if (i >= 256)
                    sumSq += y * y;
            }
            const double stopDb = 20.0 * std::log10(std::fmax(1.0e-12, std::sqrt(sumSq / 768) * std::sqrt(2.0)));
            CHECK(stopDb < minStopDb);
        };
        oversampling::KaiserHalfband2x<6> k23Up, k23Dn;
        oversampling::KaiserHalfband2x<16> k63Up, k63Dn;
        oversampling::KaiserHalfband2x<28> k111Up, k111Dn;
        checkKaiser(k23Up, k23Dn, 7.5, 0.38, -70.0);
        checkKaiser(k63Up, k63Dn, 8.0, 0.35, -80.0);
        checkKaiser(k111Up, k111Dn, 8.0, 0.35, -80.0);
    }

    // StereoFirOversampler: exact 0/31/37/39 impulse delay, passband/stopband, ProcessDualIn, block parity.
    {
        CHECK(oversampling::StereoFirOversampler::LatencySamples(0) == 0);
        CHECK(oversampling::StereoFirOversampler::LatencySamples(1) == 0);
        CHECK(oversampling::StereoFirOversampler::LatencySamples(2) == 31);
        CHECK(oversampling::StereoFirOversampler::LatencySamples(3) == 37);
        CHECK(oversampling::StereoFirOversampler::LatencySamples(4) == 37);
        CHECK(oversampling::StereoFirOversampler::LatencySamples(5) == 39);
        CHECK(oversampling::StereoFirOversampler::LatencySamples(8) == 39);
        CHECK(oversampling::StereoFirOversampler::LatencySamples(16) == 39);
        auto os = std::make_unique<oversampling::StereoFirOversampler>();
        for (int factor : { 1, 2, 4, 8 })
        {
            os->Reset();
            const int expectedDelay = oversampling::StereoFirOversampler::LatencySamples(factor);
            CHECK((factor == 1 && expectedDelay == 0)
                  || (factor == 2 && expectedDelay == 31)
                  || (factor == 4 && expectedDelay == 37)
                  || (factor == 8 && expectedDelay == 39));

            double peak = 0.0;
            int peakIdx = -1;
            for (int i = 0; i < 96; ++i)
            {
                const math::Double2 in = (i == 0) ? math::Double2::Of(1.0, -0.5) : math::Double2::Splat(0.0);
                const math::Double2 out = os->Process(in, factor, [](math::Double2 s) { return s; });
                if (std::fabs(out[0]) > peak)
                {
                    peak = std::fabs(out[0]);
                    peakIdx = i;
                }
            }
            CHECK(peakIdx == expectedDelay);
            CHECK(peak > 0.85 && peak < 1.01);

            // Passband unity at 0.25 * fs, plus L == R stereo parity.
            os->Reset();
            const double passDb = MeasureSineGainDb(0.25, 128, 256, [&](double x) {
                const math::Double2 y = os->Process(math::Double2::Splat(x), factor, [](math::Double2 s) { return s; });
                CHECK(y[0] == y[1]);
                return y[0];
            });
            CHECK(std::fabs(passDb) < 0.002);

            // ProcessDualIn locks sidechain instants identically to mainIn.
            os->Reset();
            double maxDiff = 0.0;
            for (int i = 0; i < 128; ++i)
            {
                const math::Double2 sig = math::Double2::Of(std::sin(0.2 * i), std::cos(0.31 * i));
                const math::Double2 diff = os->ProcessDualIn(sig, sig, true, factor,
                    [](math::Double2 a, math::Double2 b) { return a - b; });
                maxDiff = std::fmax(maxDiff, std::fmax(std::fabs(diff[0]), std::fabs(diff[1])));
            }
            CHECK(maxDiff < 1.0e-14);
        }

        // 8x stopband attenuation above 0.5 * fs (e.g. 0.70 * fs_base = 0.0875 * fs_8x,
        // and high-rate 8x alias tone at 0.40 * fs_8x).
        os->Reset();
        constexpr int kStopFrames = 256;
        std::vector<math::Double2> up8Stop(kStopFrames * 8);
        std::vector<math::Double2> dn8Stop(kStopFrames);
        for (int s = 0; s < kStopFrames * 8; ++s)
        {
            const double tone = std::sin(2.0 * kPi * 0.15 * s) + std::sin(2.0 * kPi * 0.40 * s);
            up8Stop[static_cast<std::size_t>(s)] = math::Double2::Splat(tone);
        }
        os->DownsampleBlock(up8Stop.data(), dn8Stop.data(), kStopFrames, 8);
        double stopSq8 = 0.0;
        for (int i = 64; i < kStopFrames; ++i)
            stopSq8 += dn8Stop[static_cast<std::size_t>(i)][0] * dn8Stop[static_cast<std::size_t>(i)][0];
        const double stopDb8 = 20.0 * std::log10(std::fmax(1.0e-12, std::sqrt(stopSq8 / (kStopFrames - 64))));
        CHECK(stopDb8 < -80.0);

        // Block upsample/downsample matches sample-by-sample Process bit-for-bit across 2x, 4x, 8x.
        for (int factor : { 2, 4, 8 })
        {
            auto osSample = std::make_unique<oversampling::StereoFirOversampler>();
            auto osBlock = std::make_unique<oversampling::StereoFirOversampler>();
            constexpr int kFrames = 48;
            std::array<math::Double2, kFrames> in {};
            std::array<math::Double2, kFrames * 8> up {};
            std::array<math::Double2, kFrames * 8> upSc {};
            std::array<math::Double2, kFrames> outBlock {};
            for (int i = 0; i < kFrames; ++i)
                in[static_cast<std::size_t>(i)] = math::Double2::Of(std::sin(0.13 * i), std::cos(0.27 * i));

            osBlock->UpsampleBlock(in.data(), up.data(), kFrames, factor);
            osBlock->UpsampleScBlock(in.data(), upSc.data(), kFrames, factor);
            for (int k = 0; k < kFrames * factor; ++k)
            {
                CHECK(up[static_cast<std::size_t>(k)][0] == upSc[static_cast<std::size_t>(k)][0]);
                CHECK(up[static_cast<std::size_t>(k)][1] == upSc[static_cast<std::size_t>(k)][1]);
            }
            osBlock->DownsampleBlock(up.data(), outBlock.data(), kFrames, factor);
            for (int i = 0; i < kFrames; ++i)
            {
                const math::Double2 outSample = osSample->Process(
                    in[static_cast<std::size_t>(i)], factor, [](math::Double2 s) { return s; });
                CHECK(outBlock[static_cast<std::size_t>(i)][0] == outSample[0]);
                CHECK(outBlock[static_cast<std::size_t>(i)][1] == outSample[1]);
            }
        }

        // IsMonoEquivalent check.
        const double bufA[4] = { 1.0, 2.0, 3.0, 4.0 };
        const double bufB[4] = { 1.0, 2.0, 3.0, 4.0 };
        const double bufC[4] = { 1.0, 2.0, 3.1, 4.0 };
        CHECK(oversampling::StereoFirOversampler::IsMonoEquivalent(bufA, bufA, 4));
        CHECK(oversampling::StereoFirOversampler::IsMonoEquivalent(bufA, bufB, 4));
        CHECK(!oversampling::StereoFirOversampler::IsMonoEquivalent(bufA, bufC, 4));
    }

    // LinearPhaseOversampler8x & LinearPhaseDownsampler8x exact latency (74 / 37) and flatness.
    {
        auto os8 = std::make_unique<oversampling::LinearPhaseOversampler8x<math::Double2>>();
        os8->Reset();
        double peak = 0.0;
        int peakIdx = -1;
        for (int i = 0; i < 128; ++i)
        {
            const math::Double2 in = (i == 0) ? math::Double2::Of(1.0, 1.0) : math::Double2::Splat(0.0);
            const math::Double2 out = os8->Process(in, [](math::Double2 s) { return s; });
            if (std::fabs(out[0]) > peak)
            {
                peak = std::fabs(out[0]);
                peakIdx = i;
            }
        }
        CHECK(peakIdx == oversampling::LinearPhaseOversampler8x<math::Double2>::kLatencySamples);

        os8->Reset();
        const double passDb = MeasureSineGainDb(0.20, 128, 256, [&](double x) {
            return os8->Process(math::Double2::Splat(x), [](math::Double2 s) { return s; })[0];
        });
        CHECK(std::fabs(passDb) < 0.01);

        auto ds8 = std::make_unique<oversampling::LinearPhaseDownsampler8x<math::Double2>>();
        ds8->Reset();
        double dsPeak = 0.0;
        int dsPeakIdx = -1;
        for (int i = 0; i < 80; ++i)
        {
            const math::Double2 in = (i == 0) ? math::Double2::Splat(1.0) : math::Double2::Splat(0.0);
            const math::Double2 out = ds8->ProcessZeroOrderHold(in, [](math::Double2 s) { return s; });
            if (std::fabs(out[0]) > dsPeak)
            {
                dsPeak = std::fabs(out[0]);
                dsPeakIdx = i;
            }
        }
        CHECK(dsPeakIdx == oversampling::LinearPhaseDownsampler8x<math::Double2>::kLatencySamples);
    }
}

void CheckRateBridgeAndResampler()
{
    // ComputeGridPosition exact integer & binary64 rational grid tracking.
    {
        const std::uint64_t bigFrame = 1000000000ULL;
        const auto pos48 = oversampling::ComputeGridPosition(bigFrame, 48000.0, 48000ULL);
        CHECK(pos48.floor == bigFrame && pos48.ceil == bigFrame && pos48.fraction == 0.0);

        const auto pos96 = oversampling::ComputeGridPosition(bigFrame + 1ULL, 96000.0, 48000ULL);
        CHECK(pos96.floor == bigFrame / 2ULL);
        CHECK(pos96.ceil == bigFrame / 2ULL + 1ULL);
        CHECK(std::fabs(pos96.fraction - 0.5) < 1.0e-15);

        // Non-integer binary64 host rate: 44100.125 Hz (exact rational 352801 / 8).
        const double fracRate = 44100.125;
        const std::uint64_t f = 1234567ULL;
        const auto posFrac = oversampling::ComputeGridPosition(f, fracRate, 48000ULL);
        const std::uint64_t num = f * 48000ULL * 8ULL;
        const std::uint64_t den = 352801ULL;
        const std::uint64_t wantFloor = num / den;
        const double wantFrac = static_cast<double>(num % den) / static_cast<double>(den);
        CHECK(posFrac.floor == wantFloor);
        CHECK(posFrac.ceil == wantFloor + (wantFrac > 0.0 ? 1ULL : 0ULL));
        CHECK(std::fabs(posFrac.fraction - wantFrac) < 1.0e-15);

        CHECK(oversampling::ExactLatencySamples(48000.0, 48000ULL, 32) == 32);
        CHECK(oversampling::ExactLatencySamples(96000.0, 48000ULL, 32) == 64);
        CHECK(oversampling::ExactLatencySamples(44100.0, 48000ULL, 100) == 92);
        CHECK(oversampling::ExactLatencySamples(44100.0, 48000ULL, 4096) == 3764);
        CHECK(oversampling::ExactLatencySamples(44100.125, 48000ULL, 4096) == 3764);
        CHECK(oversampling::ExactLatencySamples(44100.0, 0ULL, 4096) == 0);
        const auto zeroRatePos = oversampling::ComputeGridPosition(100ULL, 44100.0, 0ULL);
        CHECK(zeroRatePos.floor == 0ULL && zeroRatePos.ceil == 0ULL && zeroRatePos.fraction == 0.0);
    }

    // RateBridge<2, 48000, 64>: direct passthrough + 44.1k/96k/192k/384k passband fidelity.
    {
        auto bridge = std::make_unique<oversampling::RateBridge<2, 48000U, 64>>();
        bridge->Prepare(48000.0);
        CHECK(bridge->Direct() && bridge->LatencySamples() == 0);

        // The last row is the top of the audio band where the two rates are
        // closest: in to 48 kHz and back out, 20 kHz stays whole at 44.1 kHz.
        struct Tone { double hostRate, fHz; };
        for (const Tone tone : { Tone { 44100.0, 1000.0 }, Tone { 96000.0, 1000.0 }, Tone { 192000.0, 1000.0 },
                                 Tone { 384000.0, 1000.0 }, Tone { 44100.0, 20000.0 } })
        {
            const double hostRate = tone.hostRate, fHz = tone.fHz;
            bridge->Prepare(hostRate);
            CHECK(!bridge->Direct() && bridge->LatencySamples() > 0);
            CHECK(bridge->Rate() == static_cast<std::uint32_t>(hostRate));
            constexpr int kFrames = 2048;
            std::vector<float> inL(kFrames), inR(kFrames), outL(kFrames), outR(kFrames);
            for (int i = 0; i < kFrames; ++i)
            {
                inL[static_cast<std::size_t>(i)] = static_cast<float>(std::sin(2.0 * kPi * fHz * i / hostRate));
                inR[static_cast<std::size_t>(i)] = static_cast<float>(std::cos(2.0 * kPi * fHz * i / hostRate));
            }
            const float* inPtrs[2] = { inL.data(), inR.data() };
            float* outPtrs[2] = { outL.data(), outR.data() };
            bridge->Render(inPtrs, outPtrs, 2, kFrames,
                [](const float* const* engIn, float* const* engOut, int n) {
                    for (int k = 0; k < n; ++k)
                    {
                        engOut[0][k] = engIn[0][k];
                        engOut[1][k] = engIn[1][k];
                    }
                });

            // Measure RMS over settled tail.
            double sumL = 0.0, sumR = 0.0;
            const int start = 512;
            for (int i = start; i < kFrames; ++i)
            {
                sumL += static_cast<double>(outL[static_cast<std::size_t>(i)]) * outL[static_cast<std::size_t>(i)];
                sumR += static_cast<double>(outR[static_cast<std::size_t>(i)]) * outR[static_cast<std::size_t>(i)];
            }
            const double rmsDbL = 20.0 * std::log10(std::sqrt(sumL / (kFrames - start)) * std::sqrt(2.0));
            const double rmsDbR = 20.0 * std::log10(std::sqrt(sumR / (kFrames - start)) * std::sqrt(2.0));
            CHECK(std::fabs(rmsDbL) < 0.05);
            CHECK(std::fabs(rmsDbR) < 0.05);
        }

        // The engine runs at 48 kHz in real time at every host rate: 1 s of host
        // frames asks for 48000 engine frames. The rate was once clamped to
        // 192 kHz, so at 384 kHz the engine ran twice as fast (a 1 kHz tone
        // came out at 2 kHz).
        for (double hostRate : { 44100.0, 192000.0, 384000.0 })
        {
            bridge->Prepare(hostRate);
            std::vector<float> outL(64), outR(64);
            float* outPtrs[2] = { outL.data(), outR.data() };
            long engineFrames = 0;
            for (int done = 0; done < static_cast<int>(hostRate); done += 64)
                bridge->Render(nullptr, outPtrs, 2, std::min(64, static_cast<int>(hostRate) - done),
                    [&engineFrames](const float* const*, float* const* engOut, int n) {
                        for (int k = 0; k < n; ++k)
                            engOut[0][k] = engOut[1][k] = 0.0f;
                        engineFrames += n;
                    });
            CHECK(engineFrames == 48000);
        }

        // Clamped outputs > Outputs and outputs <= 0 must never overrun.
        bridge->Prepare(96000.0);
        std::array<float, 16> zInL {}, zInR {}, zOutL {}, zOutR {};
        const float* zInPtrs[2] = { zInL.data(), zInR.data() };
        float* zOutPtrs[2] = { zOutL.data(), zOutR.data() };
        bridge->Render(zInPtrs, zOutPtrs, 0, 16, [](const float* const*, float* const*, int) {});
        bridge->Render(zInPtrs, zOutPtrs, 8, 16,
            [](const float* const*, float* const* engOut, int n) {
                for (int k = 0; k < n; ++k)
                {
                    engOut[0][k] = 0.0f;
                    engOut[1][k] = 0.0f;
                }
            });
        CHECK(zOutL[0] == 0.0f && zOutR[0] == 0.0f);
    }

    // WindowedSincResampler<64, 256>: rational fast-path, irrational path, tick count, silence skip.
    {
        auto resampler = std::make_unique<oversampling::WindowedSincResampler<64, 256>>();
        for (double hostRate : { 44100.0, 48000.0, 88200.0, 96000.0, 44100.5 })
        {
            resampler->Prepare(88200.0, hostRate);
            CHECK(resampler->IsPassthrough() == (hostRate == 88200.0));
            CHECK(resampler->IsSilent());

            constexpr int kFrames = 1024;
            const int needed = resampler->TicksNeededForFrames(kFrames);
            std::vector<float> tickL(static_cast<std::size_t>(needed + 4));
            std::vector<float> tickR(static_cast<std::size_t>(needed + 4));
            const double fHz = 2000.0;
            for (int t = 0; t < needed + 4; ++t)
            {
                tickL[static_cast<std::size_t>(t)] = static_cast<float>(std::sin(2.0 * kPi * fHz * t / 88200.0));
                tickR[static_cast<std::size_t>(t)] = static_cast<float>(std::cos(2.0 * fHz * kPi * t / 88200.0));
            }
            std::vector<float> outL(kFrames), outR(kFrames);
            resampler->ProcessBlockFromTicks(tickL.data(), tickR.data(), outL.data(), outR.data(), kFrames);

            // Check AdvanceIdle stays locked to TicksNeededForFrames.
            auto resIdle = std::make_unique<oversampling::WindowedSincResampler<64, 256>>();
            resIdle->Prepare(88200.0, hostRate);
            CHECK(resIdle->AdvanceIdle(kFrames) == needed);

            double sumSqL = 0.0;
            const int settle = 256;
            for (int f = settle; f < kFrames; ++f)
                sumSqL += static_cast<double>(outL[static_cast<std::size_t>(f)]) * outL[static_cast<std::size_t>(f)];
            const double gainDb = 20.0 * std::log10(std::sqrt(sumSqL / (kFrames - settle)) * std::sqrt(2.0));
            CHECK(std::fabs(gainDb) < 0.05);
        }

        // LatencySamples() is in engine samples: an engine impulse's centroid in
        // the host output, against the impulse's own host time, is within one
        // engine sample of it at every ratio, and ExactLatencySamples turns it
        // into host samples within about one host sample.
        for (const auto rates : { std::array<double, 2> { 48000.0, 44100.0 }, std::array<double, 2> { 48000.0, 96000.0 },
                                  std::array<double, 2> { 88200.0, 44100.0 }, std::array<double, 2> { 48000.0, 47123.4 } })
        {
            const double engine = rates[0], host = rates[1];
            resampler->Prepare(engine, host);
            constexpr long kImpulse = 1000;
            long tick = 0;
            double moment = 0.0, area = 0.0;
            for (int frame = 0; frame < static_cast<int>(2000.0 * host / engine); ++frame)
            {
                float l = 0.0f, r = 0.0f;
                resampler->Process([&tick](double& a, double& b) { a = b = (tick++ == kImpulse) ? 1.0 : 0.0; }, l, r);
                moment += frame * static_cast<double>(l);
                area += l;
            }
            const double hostDelay = moment / area - kImpulse * host / engine;
            CHECK(std::fabs(hostDelay * engine / host - resampler->LatencySamples()) <= 1.0);
            const int hostLatency = oversampling::ExactLatencySamples(host, static_cast<std::uint64_t>(engine),
                                                                      resampler->LatencySamples());
            CHECK(std::fabs(hostDelay - hostLatency) <= 1.01); // 65.0 against 64 at 48 -> 96 kHz
        }

        // Silence skip returns exact zeros once Taps zero samples have passed.
        resampler->Prepare(88200.0, 48000.0);
        resampler->Reset();
        CHECK(resampler->IsSilent());
        float outL = 1.0f, outR = 1.0f;
        resampler->Process([](double& l, double& r) { l = 0.0; r = 0.0; }, outL, outR);
        CHECK(outL == 0.0f && outR == 0.0f);
    }
}

void CheckGeneralKaiserDecimators()
{
    // 1. KaiserHalfband2xN<6, double, 1> matches KaiserHalfband2x<6> bit-for-bit.
    {
        oversampling::KaiserHalfband2x<6> ref;
        oversampling::KaiserHalfband2xN<6, double, 1> gen;
        ref.Design(7.5);
        gen.Design(7.5);
        for (int i = 0; i < 64; ++i)
        {
            const double a = std::sin(0.17 * i);
            const double b = std::sin(0.17 * (i + 0.5));
            CHECK(std::fabs(ref.Decimate(a, b) - gen.Decimate(a, b)) < 1.0e-15);
        }
    }

    // 2. KaiserHalfband2xN<32, float, 3> with kKaiser127Taps (Aculele/Acustra 3-channel case):
    //    exact impulse delay, block parity, and quiet-tail bypass.
    {
        auto dec3 = std::make_unique<oversampling::KaiserHalfband2xN<32, float, 3>>();
        dec3->LoadOuterToInnerTaps(oversampling::kKaiser127Taps, 0.5000013751398048);
        // The centre tap is 63 high-rate samples back: base frame 31 for an
        // impulse in the first of a pair. (This once also expected 32, the
        // old LatencySamples(), beside the peak at 31 checked below.)
        CHECK(dec3->LatencySamples() == 31);

        std::array<float, 3 * 128> hi {};
        std::array<float, 3 * 64> lo {};
        hi[0] = 1.0f;
        hi[1] = -0.5f;
        hi[2] = 0.25f;
        dec3->DecimateBlock(hi.data(), lo.data(), 64);
        int peakFrame = -1;
        float peakVal = 0.0f;
        for (int i = 0; i < 64; ++i)
        {
            if (std::fabs(lo[static_cast<std::size_t>(3 * i)]) > peakVal)
            {
                peakVal = std::fabs(lo[static_cast<std::size_t>(3 * i)]);
                peakFrame = i;
            }
        }
        // Centre tap sits at high-rate offset 63 -> base frame 31 (half-sample symmetric around 31.5).
        CHECK(peakFrame == 31 && peakVal > 0.45f && peakVal < 0.55f);
        CHECK(std::fabs(lo[static_cast<std::size_t>(3 * 31 + 1)] + 0.5f * lo[static_cast<std::size_t>(3 * 31)]) < 1.0e-6f);
        CHECK(std::fabs(lo[static_cast<std::size_t>(3 * 31 + 2)] - 0.25f * lo[static_cast<std::size_t>(3 * 31)]) < 1.0e-6f);

        // Quiet bypass wakes immediately on signal and returns to zero after > kTaps silent samples.
        dec3->SetQuietBypass(true, 1.0e-10);
        dec3->Reset();
        float f0[3] {}, f1[3] {}, out[3] { 1.0f, 1.0f, 1.0f };
        dec3->Decimate(f0, f1, out);
        CHECK(out[0] == 0.0f && out[1] == 0.0f && out[2] == 0.0f);
        f0[0] = 0.5f;
        dec3->Decimate(f0, f1, out); // wakes
        for (int n = 0; n < 80; ++n)
        {
            f0[0] = 0.0f;
            dec3->Decimate(f0, f1, out);
        }
        CHECK(out[0] == 0.0f && out[1] == 0.0f && out[2] == 0.0f);

        // Exact DC unity and stopband attenuation for KaiserHalfband2xN<32> with kKaiser127Taps.
        dec3->SetQuietBypass(false);
        dec3->Reset();
        std::array<float, 3> dcIn { 1.0f, -0.75f, 0.5f };
        std::array<float, 3> dcOut {};
        for (int n = 0; n < 128; ++n)
            dec3->Decimate(dcIn.data(), dcIn.data(), dcOut.data());
        CHECK(std::fabs(dcOut[0] - 1.0f) < 1.0e-6f);
        CHECK(std::fabs(dcOut[1] + 0.75f) < 1.0e-6f);
        CHECK(std::fabs(dcOut[2] - 0.5f) < 1.0e-6f);

        // Double-precision DC unity & stopband attenuation across [0.58 * fs_lo, fs_lo] (i.e. [0.29, 0.5] of high rate).
        auto decD = std::make_unique<oversampling::KaiserHalfband2xN<32, double, 1>>();
        decD->LoadOuterToInnerTaps(oversampling::kKaiser127Taps, 0.5000013751398048);
        double dcAcc = 0.0;
        for (int n = 0; n < 128; ++n)
        {
            const double x = 1.0;
            decD->Decimate(&x, &x, &dcAcc);
        }
        CHECK(std::fabs(dcAcc - 1.0) < 1.0e-12);

        double worstStop = 0.0;
        for (double normFreq : { 0.29, 0.32, 0.37, 0.43, 0.49 })
        {
            decD->Reset();
            const double w = 2.0 * kPi * normFreq;
            double peak = 0.0;
            for (int n = 0; n < 300; ++n)
            {
                const double x0 = std::sin(w * (2 * n));
                const double x1 = std::sin(w * (2 * n + 1));
                double y = 0.0;
                decD->Decimate(&x0, &x1, &y);
                if (n >= 120)
                    peak = std::max(peak, std::fabs(y));
            }
            worstStop = std::max(worstStop, peak);
        }
        const double stopDb = -20.0 * std::log10(std::max(worstStop, 1.0e-15));
        CHECK(stopDb >= 85.0);
    }

    // 3. IntegerFactorDecimator<32, 8, float, 2>: DC unity, passband/stopband for factor 3 & 4, and passthrough for 1.
    {
        auto dec = std::make_unique<oversampling::IntegerFactorDecimator<32, 8, float, 2>>();
        dec->Prepare(1, 16, 8.0);
        float in1[2] { 0.3f, -0.7f }, out1[2] {};
        dec->Decimate(in1, out1);
        CHECK(out1[0] == 0.3f && out1[1] == -0.7f);

        for (int factor : { 3, 4 })
        {
            dec->Prepare(factor, 16, 9.0, 0.45);
            // DC unity
            std::vector<float> dcIn(static_cast<std::size_t>(64 * factor * 2), 1.0f);
            std::vector<float> dcOut(64 * 2, 0.0f);
            dec->DecimateBlock(dcIn.data(), dcOut.data(), 64);
            CHECK(std::fabs(dcOut[static_cast<std::size_t>(63 * 2)] - 1.0f) < 1.0e-5f);
            CHECK(std::fabs(dcOut[static_cast<std::size_t>(63 * 2 + 1)] - 1.0f) < 1.0e-5f);

            // Planar block stopband attenuation above Nyquist/factor
            dec->Reset();
            const int frames = 128;
            std::vector<float> pInL(static_cast<std::size_t>(frames * factor));
            std::vector<float> pInR(static_cast<std::size_t>(frames * factor));
            const double wStop = 2.0 * kPi * (0.70 / static_cast<double>(factor));
            const double wPass = 2.0 * kPi * (0.10 / static_cast<double>(factor));
            for (int i = 0; i < frames * factor; ++i)
            {
                pInL[static_cast<std::size_t>(i)] = static_cast<float>(std::sin(wStop * i));
                pInR[static_cast<std::size_t>(i)] = static_cast<float>(std::sin(wPass * i));
            }
            std::vector<float> pOutL(frames), pOutR(frames);
            const float* inPtrs[2] { pInL.data(), pInR.data() };
            float* outPtrs[2] { pOutL.data(), pOutR.data() };
            dec->DecimatePlanar(inPtrs, outPtrs, frames);
            double stopSq = 0.0, passSq = 0.0;
            for (int i = 32; i < frames; ++i)
            {
                stopSq += static_cast<double>(pOutL[static_cast<std::size_t>(i)]) * pOutL[static_cast<std::size_t>(i)];
                passSq += static_cast<double>(pOutR[static_cast<std::size_t>(i)]) * pOutR[static_cast<std::size_t>(i)];
            }
            const double stopDb = 20.0 * std::log10(std::fmax(1.0e-12, std::sqrt(stopSq / (frames - 32)) * std::sqrt(2.0)));
            const double passDb = 20.0 * std::log10(std::fmax(1.0e-12, std::sqrt(passSq / (frames - 32)) * std::sqrt(2.0)));
            CHECK(stopDb < -70.0);
            CHECK(std::fabs(passDb) < 0.05);
        }
    }

    // 4. KaiserHalfbandUpsampler2xN: parity with KaiserHalfband2x, DC unity, image stopband,
    //    exact impulse delay, Float2/Double2 stereo parity, block/planar APIs, and zero bloat on KaiserHalfband2xN.
    {
        oversampling::KaiserHalfband2x<6> refUp;
        oversampling::KaiserHalfbandUpsampler2xN<6, double, 1> genUp;
        refUp.Design(7.5);
        genUp.Design(7.5);
        for (int i = 0; i < 64; ++i)
        {
            double rf0 = 0.0, rf1 = 0.0, gf0 = 0.0, gf1 = 0.0;
            const double x = std::sin(0.21 * i);
            refUp.Upsample(x, rf0, rf1);
            genUp.Upsample(x, gf0, gf1);
            CHECK(rf0 == gf0 && std::fabs(rf1 - gf1) < 1.0e-15);
        }

        // Double2 & Float2 stereo parity + DC unity + exact delay + image rejection.
        auto upD2 = std::make_unique<oversampling::KaiserHalfbandUpsampler2xN<16, math::Double2, 1>>();
        auto upF2 = std::make_unique<oversampling::KaiserHalfbandUpsampler2xN<16, math::Float2, 1>>();
        auto upScalarL = std::make_unique<oversampling::KaiserHalfbandUpsampler2xN<16, double, 1>>();
        auto upScalarR = std::make_unique<oversampling::KaiserHalfbandUpsampler2xN<16, double, 1>>();
        upD2->Design(8.0);
        upF2->Design(8.0);
        upScalarL->Design(8.0);
        upScalarR->Design(8.0);

        // Impulse delay == HighRateDelaySamples() == 32 high-rate samples (base frame 16, first phase).
        math::Double2 peakFirst {}, peakSecond {};
        int peakHiIdx = -1;
        double peakAmp = 0.0;
        for (int i = 0; i < 40; ++i)
        {
            const math::Double2 in = (i == 0) ? math::Double2::Of(1.0, -0.5) : math::Double2::Splat(0.0);
            upD2->Upsample(in, peakFirst, peakSecond);
            if (std::fabs(peakFirst[0]) > peakAmp)
            {
                peakAmp = std::fabs(peakFirst[0]);
                peakHiIdx = 2 * i;
            }
            if (std::fabs(peakSecond[0]) > peakAmp)
            {
                peakAmp = std::fabs(peakSecond[0]);
                peakHiIdx = 2 * i + 1;
            }
        }
        const int expectedUpHiDelay =
            oversampling::KaiserHalfbandUpsampler2xN<16, math::Double2, 1>::HighRateDelaySamples();
        CHECK(peakHiIdx == expectedUpHiDelay);
        CHECK(std::fabs(peakAmp - 1.0) < 1.0e-12);

        // A round trip through the pair takes the sum of their LatencySamples(),
        // 2K - 1 base samples: the decimator's impulse response is symmetric
        // about that frame. (The decimator once said K, a sum of 2K.)
        {
            oversampling::KaiserHalfbandUpsampler2xN<16, double, 1> up;
            oversampling::KaiserHalfband2xN<16, double, 1> down;
            up.Design(8.0);
            down.Design(8.0);
            const int expected = up.LatencySamples() + down.LatencySamples();
            CHECK(expected == 31);
            std::array<double, 96> trip {};
            for (int i = 0; i < 96; ++i)
            {
                double first = 0.0, second = 0.0;
                up.Upsample(i == 0 ? 1.0 : 0.0, first, second);
                trip[static_cast<std::size_t>(i)] = down.Decimate(first, second);
            }
            int peak = 0;
            for (int i = 1; i < 96; ++i)
                if (trip[static_cast<std::size_t>(i)] > trip[static_cast<std::size_t>(peak)])
                    peak = i;
            CHECK(peak == expected);
            for (int d = 1; d <= expected; ++d)
                CHECK(std::fabs(trip[static_cast<std::size_t>(expected + d)] - trip[static_cast<std::size_t>(expected - d)]) < 1.0e-12);
        }

        // DC gain == 1.0 and stereo parity against two scalar channels.
        upD2->Reset();
        upScalarL->Reset();
        upScalarR->Reset();
        math::Double2 dc0 {}, dc1 {};
        for (int i = 0; i < 64; ++i)
            upD2->Upsample(math::Double2::Splat(1.0), dc0, dc1);
        CHECK(std::fabs(dc0[0] - 1.0) < 1.0e-12 && std::fabs(dc1[0] - 1.0) < 1.0e-12);
        CHECK(std::fabs(dc0[1] - 1.0) < 1.0e-12 && std::fabs(dc1[1] - 1.0) < 1.0e-12);

        upD2->Reset();
        upF2->Reset();
        double maxStereoErr = 0.0;
        // Measure image rejection at 2x rate: input tone at 0.12*fs_1x -> signal at 0.06*fs_2x, image at 0.44*fs_2x.
        constexpr int kSettleHi = 128;
        constexpr int kMeasHi = 1000;
        double imgRe = 0.0, imgIm = 0.0, sigRe = 0.0, sigIm = 0.0;
        for (int i = 0; i < (kSettleHi + kMeasHi) / 2; ++i)
        {
            const double l = std::cos(2.0 * kPi * 0.12 * i);
            const double r = std::sin(2.0 * kPi * 0.19 * i);
            math::Double2 d0 {}, d1 {};
            math::Float2 f0 {}, f1 {};
            double sl0 = 0.0, sl1 = 0.0, sr0 = 0.0, sr1 = 0.0;
            upD2->Upsample(math::Double2::Of(l, r), d0, d1);
            upF2->Upsample(math::Float2::Of(static_cast<float>(l), static_cast<float>(r)), f0, f1);
            upScalarL->Upsample(l, sl0, sl1);
            upScalarR->Upsample(r, sr0, sr1);
            maxStereoErr = std::fmax(maxStereoErr, std::fabs(d0[0] - sl0));
            maxStereoErr = std::fmax(maxStereoErr, std::fabs(d1[0] - sl1));
            maxStereoErr = std::fmax(maxStereoErr, std::fabs(d0[1] - sr0));
            maxStereoErr = std::fmax(maxStereoErr, std::fabs(d1[1] - sr1));
            CHECK(std::fabs(f0[0] - static_cast<float>(sl0)) < 1.0e-6f);
            CHECK(std::fabs(f1[1] - static_cast<float>(sr1)) < 1.0e-6f);

            const int h0 = 2 * i;
            const int h1 = 2 * i + 1;
            if (h0 >= kSettleHi)
            {
                const double wSig0 = 2.0 * kPi * 0.06 * h0;
                const double wSig1 = 2.0 * kPi * 0.06 * h1;
                const double wImg0 = 2.0 * kPi * 0.44 * h0;
                const double wImg1 = 2.0 * kPi * 0.44 * h1;
                sigRe += d0[0] * std::cos(wSig0) + d1[0] * std::cos(wSig1);
                sigIm += d0[0] * std::sin(wSig0) + d1[0] * std::sin(wSig1);
                imgRe += d0[0] * std::cos(wImg0) + d1[0] * std::cos(wImg1);
                imgIm += d0[0] * std::sin(wImg0) + d1[0] * std::sin(wImg1);
            }
        }
        CHECK(maxStereoErr < 1.0e-14);
        const double sigMag = std::hypot(sigRe, sigIm);
        const double imgMag = std::hypot(imgRe, imgIm);
        const double imgDb = 20.0 * std::log10(std::fmax(1.0e-12, imgMag / std::fmax(1.0e-12, sigMag)));
        CHECK(imgDb < -80.0);

        // UpsampleBlock / UpsamplePlanar parity with kKaiser127Taps on 2 channels.
        auto upBlk = std::make_unique<oversampling::KaiserHalfbandUpsampler2xN<32, float, 2>>();
        auto upPln = std::make_unique<oversampling::KaiserHalfbandUpsampler2xN<32, float, 2>>();
        upBlk->LoadOuterToInnerTaps(oversampling::kKaiser127Taps, 0.5000013751398048);
        upPln->LoadOuterToInnerTaps(oversampling::kKaiser127Taps, 0.5000013751398048);
        constexpr int kUpFrames = 64;
        std::array<float, kUpFrames * 2> inInter {};
        std::array<float, kUpFrames> inL {}, inR {};
        for (int i = 0; i < kUpFrames; ++i)
        {
            inL[static_cast<std::size_t>(i)] = std::sin(0.11f * i);
            inR[static_cast<std::size_t>(i)] = std::cos(0.17f * i);
            inInter[static_cast<std::size_t>(2 * i)] = inL[static_cast<std::size_t>(i)];
            inInter[static_cast<std::size_t>(2 * i + 1)] = inR[static_cast<std::size_t>(i)];
        }
        std::array<float, kUpFrames * 4> outInter {};
        std::array<float, kUpFrames * 2> outL {}, outR {};
        const float* inPtrs[2] { inL.data(), inR.data() };
        float* outPtrs[2] { outL.data(), outR.data() };
        upBlk->UpsampleBlock(inInter.data(), outInter.data(), kUpFrames);
        upPln->UpsamplePlanar(inPtrs, outPtrs, kUpFrames);
        for (int i = 0; i < kUpFrames * 2; ++i)
        {
            CHECK(outInter[static_cast<std::size_t>(2 * i)] == outL[static_cast<std::size_t>(i)]);
            CHECK(outInter[static_cast<std::size_t>(2 * i + 1)] == outR[static_cast<std::size_t>(i)]);
        }
    }

    // 5. Odd-tap symmetric IntegerFactorDecimator (Ceres/Acukoto 31-sample exact host delay
    //    at 1x/2x/4x, 4-accumulator Double2 SIMD, Push/Output and Decimate/DecimateBlock).
    {
        auto decScalar = std::make_unique<oversampling::IntegerFactorDecimator<62, 4, double, 1>>();
        auto decD2 = std::make_unique<oversampling::IntegerFactorDecimator<62, 4, math::Double2, 1>>();

        for (int factor : { 1, 2, 4 })
        {
            decScalar->PrepareSymmetric(factor, 31, 10.0, 0.45, true);
            decD2->PrepareSymmetric(factor, 31, 10.0, 0.45, true);
            CHECK(decScalar->OutputDelaySamples() == 31.0);
            CHECK(decD2->OutputDelaySamples() == 31.0);
            if (factor > 1)
                CHECK(decScalar->TotalTaps() == 62 * factor + 1);

            // Impulse response: impulse at final subsample of host frame 0 hits exact centre tap
            // at host frame 31, with symmetric skirts out[31 - k] == out[31 + k].
            std::array<double, 64> impScalar {};
            std::array<math::Double2, 64> impD2 {};
            for (int frame = 0; frame < 64; ++frame)
            {
                for (int sub = 0; sub < factor; ++sub)
                {
                    const bool isImpulse = (frame == 0 && sub == factor - 1);
                    decScalar->Push(isImpulse ? 1.0 : 0.0);
                    decD2->Push(isImpulse ? math::Double2::Of(1.0, -0.5) : math::Double2::Splat(0.0));
                }
                impScalar[static_cast<std::size_t>(frame)] = decScalar->Output();
                impD2[static_cast<std::size_t>(frame)] = decD2->Output();
            }

            int peakS = -1, peakD = -1;
            double maxS = 0.0, maxD = 0.0;
            for (int frame = 0; frame < 64; ++frame)
            {
                if (std::fabs(impScalar[static_cast<std::size_t>(frame)]) > maxS)
                {
                    maxS = std::fabs(impScalar[static_cast<std::size_t>(frame)]);
                    peakS = frame;
                }
                if (std::fabs(impD2[static_cast<std::size_t>(frame)][0]) > maxD)
                {
                    maxD = std::fabs(impD2[static_cast<std::size_t>(frame)][0]);
                    peakD = frame;
                }
                CHECK(std::fabs(impD2[static_cast<std::size_t>(frame)][0]
                                - impScalar[static_cast<std::size_t>(frame)]) < 1.0e-15);
                CHECK(std::fabs(impD2[static_cast<std::size_t>(frame)][1]
                                + 0.5 * impScalar[static_cast<std::size_t>(frame)]) < 1.0e-15);
            }
            CHECK(peakS == 31 && peakD == 31);
            if (factor == 1)
            {
                for (int frame = 0; frame < 64; ++frame)
                    CHECK(impScalar[static_cast<std::size_t>(frame)] == (frame == 31 ? 1.0 : 0.0));
            }
            for (int k = 1; k <= 16; ++k)
            {
                CHECK(std::fabs(impScalar[static_cast<std::size_t>(31 - k)]
                                - impScalar[static_cast<std::size_t>(31 + k)]) < 1.0e-15);
            }

            // DC unity + stopband (>90 dB for 2x/4x) + passband flatness via DecimateBlock.
            decScalar->Reset();
            decD2->Reset();
            constexpr int kFrames = 224;
            std::vector<double> dcInS(static_cast<std::size_t>(kFrames * factor), 1.0);
            std::vector<double> dcOutS(kFrames, 0.0);
            std::vector<math::Double2> dcInD(static_cast<std::size_t>(kFrames * factor), math::Double2::Of(1.0, -0.75));
            std::vector<math::Double2> dcOutD(kFrames);
            decScalar->DecimateBlock(dcInS.data(), dcOutS.data(), kFrames);
            decD2->DecimateBlock(dcInD.data(), dcOutD.data(), kFrames);
            CHECK(std::fabs(dcOutS[kFrames - 1] - 1.0) < 1.0e-12);
            CHECK(std::fabs(dcOutD[kFrames - 1][0] - 1.0) < 1.0e-12);
            CHECK(std::fabs(dcOutD[kFrames - 1][1] + 0.75) < 1.0e-12);

            if (factor > 1)
            {
                decScalar->Reset();
                decD2->Reset();
                const double wPass = 2.0 * kPi * (0.10 / static_cast<double>(factor));
                const double wStop = 2.0 * kPi * (0.65 / static_cast<double>(factor));
                double passSq = 0.0, stopSq = 0.0;
                for (int frame = 0; frame < kFrames; ++frame)
                {
                    for (int sub = 0; sub < factor; ++sub)
                    {
                        const int hi = frame * factor + sub;
                        const double p = std::sin(wPass * hi);
                        const double s = std::sin(wStop * hi);
                        decScalar->Push(s);
                        decD2->Push(math::Double2::Of(p, s));
                    }
                    const double outS = decScalar->Output();
                    const math::Double2 outD = decD2->Output();
                    CHECK(std::fabs(outD[1] - outS) < 1.0e-14);
                    if (frame >= 64)
                    {
                        passSq += outD[0] * outD[0];
                        stopSq += outD[1] * outD[1];
                    }
                }
                const double passDb = 20.0 * std::log10(std::fmax(1.0e-12, std::sqrt(passSq / (kFrames - 64)) * std::sqrt(2.0)));
                const double stopDb = 20.0 * std::log10(std::fmax(1.0e-12, std::sqrt(stopSq / (kFrames - 64)) * std::sqrt(2.0)));
                CHECK(std::fabs(passDb) < 0.01);
                CHECK(stopDb < -90.0);
            }
        }
    }
}

} // namespace

int main()
{
    CheckAlignment();
    CheckKaiser31();
    CheckPolyphaseHalfband();
    CheckCompactDecimators();
    CheckLinearPhaseHalfband();
    CheckRateBridgeAndResampler();
    CheckGeneralKaiserDecimators();

    // Step 1.2b: UpsampleInterpolatedFirst (Lamer phase order), kKaiser67Beta10Taps,
    // and KaiserHalfbandDecimatorChain (N-stage decimator helper).
    {
        static_assert(alignof(oversampling::KaiserHalfbandDecimatorChain<17, 3, double, 1>) <= 8,
                      "KaiserHalfbandDecimatorChain<double> alignment <= 8");
        static_assert(alignof(oversampling::KaiserHalfbandDecimatorChain<17, 3, math::Double2, 1>) <= 8,
                      "KaiserHalfbandDecimatorChain<Double2> alignment <= 8");

        // 1. UpsampleInterpolatedFirst: exact impulse peak at 2*K - 1 (odd phase of frame K - 1),
        //    1 high-rate sample earlier than Upsample, exact symmetry, zero non-centre odd-phase
        //    taps, block/planar parity, and direct polyphase equation verification.
        {
            constexpr int kPairs = 16;
            oversampling::KaiserHalfbandUpsampler2xN<kPairs, float, 2> up;
            oversampling::KaiserHalfbandUpsampler2xN<kPairs, float, 2> upRef;
            up.Design(8.0);
            upRef.Design(8.0);
            CHECK(up.HighRateDelayInterpolatedFirstSamples() == 2 * kPairs - 1);

            std::array<float, 128> irL {};
            for (int frame = 0; frame < 64; ++frame)
            {
                const float in[2] = { frame == 0 ? 1.0f : 0.0f, frame == 0 ? -0.5f : 0.0f };
                float first[2] {}, second[2] {};
                up.UpsampleInterpolatedFirst(in, first, second);
                irL[static_cast<std::size_t>(2 * frame)] = first[0];
                irL[static_cast<std::size_t>(2 * frame + 1)] = second[0];
                CHECK(std::fabs(first[1] + 0.5f * first[0]) < 1.0e-7f);
                CHECK(std::fabs(second[1] + 0.5f * second[0]) < 1.0e-7f);
            }
            const int centre = 2 * kPairs - 1;
            CHECK(std::fabs(irL[static_cast<std::size_t>(centre)] - 1.0f) < 1.0e-6f);
            // Linear-phase symmetry around centre and halfband zero-crossings at every even offset != 0.
            for (int d = 1; d <= centre; ++d)
            {
                CHECK(std::fabs(irL[static_cast<std::size_t>(centre + d)]
                                - irL[static_cast<std::size_t>(centre - d)]) < 1.0e-6f);
                if ((d & 1) == 0)
                {
                    CHECK(irL[static_cast<std::size_t>(centre + d)] == 0.0f);
                    CHECK(irL[static_cast<std::size_t>(centre - d)] == 0.0f);
                }
            }

            // Independent direct polyphase equation verification (interpolated even first,
            // delayed centre sample second) and 1-sample phase shift vs Upsample().
            oversampling::KaiserHalfbandKernel<static_cast<std::size_t>(kPairs)> kernel;
            kernel.Design(8.0);
            up.Reset();
            upRef.Reset();
            std::vector<float> hiInterpFirst(128), hiCentreFirst(128);
            std::array<float, 64> srcL {};
            for (int i = 0; i < 64; ++i)
            {
                srcL[static_cast<std::size_t>(i)] = static_cast<float>(std::sin(0.19 * i));
                const float in[2] = { srcL[static_cast<std::size_t>(i)], static_cast<float>(std::cos(0.31 * i)) };
                float a0[2] {}, a1[2] {}, b0[2] {}, b1[2] {};
                up.UpsampleInterpolatedFirst(in, a0, a1);
                upRef.Upsample(in, b0, b1);
                hiInterpFirst[static_cast<std::size_t>(2 * i)] = a0[0];
                hiInterpFirst[static_cast<std::size_t>(2 * i + 1)] = a1[0];
                hiCentreFirst[static_cast<std::size_t>(2 * i)] = b0[0];
                hiCentreFirst[static_cast<std::size_t>(2 * i + 1)] = b1[0];

                // Direct polyphase sum: even = sum_{k=0}^{K-1} (2*h_k) * (x[i-(K-1-k)] + x[i-(K+k)]),
                // odd = x[i-(K-1)].
                auto sampleAt = [&](int idx) -> float {
                    return (idx >= 0 && idx < 64) ? srcL[static_cast<std::size_t>(idx)] : 0.0f;
                };
                float directEven = 0.0f;
                for (int k = 0; k < kPairs; ++k)
                {
                    const float tap = static_cast<float>(2.0 * kernel.taps[static_cast<std::size_t>(k)]);
                    directEven += tap * (sampleAt(i - (kPairs - 1 - k)) + sampleAt(i - (kPairs + k)));
                }
                const float directOdd = sampleAt(i - (kPairs - 1));
                CHECK(std::fabs(a0[0] - directEven) < 1.0e-6f);
                CHECK(a1[0] == directOdd);
            }
            for (int h = 0; h < 127; ++h)
                CHECK(std::fabs(hiInterpFirst[static_cast<std::size_t>(h)]
                                - hiCentreFirst[static_cast<std::size_t>(h + 1)]) < 1.0e-6f);

            // Block & planar parity (2 channels * 2x upsample * kN frames = kN * 4 floats).
            oversampling::KaiserHalfbandUpsampler2xN<kPairs, float, 2> upBlk, upPln;
            upBlk.Design(8.0);
            upPln.Design(8.0);
            constexpr int kN = 48;
            std::array<float, kN * 2> inInter {};
            std::array<float, kN * 4> outBlk {};
            std::array<float, kN> inL {}, inR {};
            std::array<float, kN * 2> outPlnL {}, outPlnR {};
            for (int i = 0; i < kN; ++i)
            {
                inL[static_cast<std::size_t>(i)] = static_cast<float>(std::sin(0.13 * i));
                inR[static_cast<std::size_t>(i)] = static_cast<float>(std::cos(0.27 * i));
                inInter[static_cast<std::size_t>(2 * i)] = inL[static_cast<std::size_t>(i)];
                inInter[static_cast<std::size_t>(2 * i + 1)] = inR[static_cast<std::size_t>(i)];
            }
            upBlk.UpsampleBlockInterpolatedFirst(inInter.data(), outBlk.data(), kN);
            const float* inPtrs[2] = { inL.data(), inR.data() };
            float* outPtrs[2] = { outPlnL.data(), outPlnR.data() };
            upPln.UpsamplePlanarInterpolatedFirst(inPtrs, outPtrs, kN);
            for (int i = 0; i < 2 * kN; ++i)
            {
                CHECK(outBlk[static_cast<std::size_t>(2 * i)] == outPlnL[static_cast<std::size_t>(i)]);
                CHECK(outBlk[static_cast<std::size_t>(2 * i + 1)] == outPlnR[static_cast<std::size_t>(i)]);
            }
        }

        // 2. kKaiser67Beta10Taps + KaiserHalfbandDecimatorChain (1x, 2x, 4x, 8x).
        {
            double tapSum = 0.0;
            for (double t : oversampling::kKaiser67Beta10Taps)
                tapSum += t;
            CHECK(std::fabs(tapSum - 0.25) < 1.0e-14);

            // Cross-check hardcoded outer-to-inner taps against KaiserHalfbandKernel<17>::Design(10.0).
            oversampling::KaiserHalfbandKernel<17> k67Ref;
            k67Ref.Design(10.0);
            for (std::size_t i = 0; i < 17; ++i)
                CHECK(std::fabs(oversampling::kKaiser67Beta10Taps[i] - k67Ref.taps[16 - i]) < 1.0e-15);

            using MonoChain = oversampling::KaiserHalfbandDecimatorChain<17, 3, double, 1>;
            using StereoChain = oversampling::KaiserHalfbandDecimatorChain<17, 3, math::Double2, 1>;
            static_assert(MonoChain::DelayFor(1) == 0);
            static_assert(MonoChain::DelayFor(2) == 16);
            static_assert(MonoChain::DelayFor(4) == 24);
            static_assert(MonoChain::DelayFor(8) == 28);

            auto monoInPlace = std::make_unique<MonoChain>();
            auto monoOutOfPlace = std::make_unique<MonoChain>();
            auto stereoChain = std::make_unique<StereoChain>();
            monoInPlace->LoadOuterToInnerTaps(oversampling::kKaiser67Beta10Taps, 0.5);
            monoOutOfPlace->LoadOuterToInnerTaps(oversampling::kKaiser67Beta10Taps, 0.5);
            stereoChain->LoadOuterToInnerTaps(oversampling::kKaiser67Beta10Taps, 0.5);

            for (int factor : { 1, 2, 4, 8 })
            {
                monoInPlace->Prepare(factor);
                monoOutOfPlace->Prepare(factor);
                stereoChain->Prepare(factor);
                CHECK(monoInPlace->Factor() == factor);

                // Impulse peak at exact DelayFor(factor) and in-place == out-of-place == Double2 parity.
                constexpr int kOut = 96;
                std::vector<double> hiSrc(static_cast<std::size_t>(kOut * factor), 0.0);
                hiSrc[0] = 1.0;
                std::vector<double> hiInPlace = hiSrc;
                std::vector<double> outRef(static_cast<std::size_t>(kOut), 0.0);
                std::vector<math::Double2> hiStereo(static_cast<std::size_t>(kOut * factor), math::Double2::Splat(0.0));
                hiStereo[0] = math::Double2::Of(1.0, -0.5);
                std::vector<math::Double2> outStereo(static_cast<std::size_t>(kOut));

                monoInPlace->ProcessInPlace(hiInPlace.data(), kOut);
                monoOutOfPlace->Process(hiSrc.data(), outRef.data(), kOut);
                stereoChain->Process(hiStereo.data(), outStereo.data(), kOut);

                int peakIdx = 0;
                double peakVal = -1.0;
                for (int i = 0; i < kOut; ++i)
                {
                    CHECK(hiInPlace[static_cast<std::size_t>(i)] == outRef[static_cast<std::size_t>(i)]);
                    CHECK(outStereo[static_cast<std::size_t>(i)][0] == outRef[static_cast<std::size_t>(i)]);
                    CHECK(std::fabs(outStereo[static_cast<std::size_t>(i)][1]
                                    + 0.5 * outRef[static_cast<std::size_t>(i)]) < 1.0e-15);
                    if (outRef[static_cast<std::size_t>(i)] > peakVal)
                    {
                        peakVal = outRef[static_cast<std::size_t>(i)];
                        peakIdx = i;
                    }
                }
                CHECK(peakIdx == MonoChain::DelayFor(factor));

                // DC unity and stopband attenuation (>95 dB for beta=10 67-tap).
                if (factor > 1)
                {
                    monoOutOfPlace->Reset();
                    constexpr int kFrames = 192;
                    std::vector<double> dcIn(static_cast<std::size_t>(kFrames * factor), 1.0);
                    std::vector<double> dcOut(static_cast<std::size_t>(kFrames), 0.0);
                    monoOutOfPlace->Process(dcIn.data(), dcOut.data(), kFrames);
                    CHECK(std::fabs(dcOut[kFrames - 1] - 1.0) < 1.0e-12);

                    monoOutOfPlace->Reset();
                    stereoChain->Reset();
                    // Exact 16 full cycles over the 128-frame measurement window (0.125 * fs_host).
                    const double wPass = 2.0 * kPi * (0.125 / static_cast<double>(factor));
                    const double wStop = 2.0 * kPi * (0.68 / static_cast<double>(factor));
                    std::vector<math::Double2> toneIn(static_cast<std::size_t>(kFrames * factor));
                    for (int i = 0; i < kFrames * factor; ++i)
                        toneIn[static_cast<std::size_t>(i)] = math::Double2::Of(std::sin(wPass * i), std::sin(wStop * i));
                    std::vector<math::Double2> toneOut(static_cast<std::size_t>(kFrames));
                    stereoChain->Process(toneIn.data(), toneOut.data(), kFrames);
                    double passSq = 0.0, stopSq = 0.0;
                    for (int i = 64; i < kFrames; ++i)
                    {
                        passSq += toneOut[static_cast<std::size_t>(i)][0] * toneOut[static_cast<std::size_t>(i)][0];
                        stopSq += toneOut[static_cast<std::size_t>(i)][1] * toneOut[static_cast<std::size_t>(i)][1];
                    }
                    const double passDb = 20.0 * std::log10(std::fmax(1.0e-12, std::sqrt(passSq / (kFrames - 64)) * std::sqrt(2.0)));
                    const double stopDb = 20.0 * std::log10(std::fmax(1.0e-12, std::sqrt(stopSq / (kFrames - 64)) * std::sqrt(2.0)));
                    CHECK(std::fabs(passDb) < 0.01);
                    CHECK(stopDb < -95.0);
                }
            }
        }
    }

    // Wave 2 Step 2.2b: Oversampling/RateIsland.h (mirrored-ring polyphase Kaiser-sinc local rate island
    // + synchronized ContextRing / ContextualRateIsland).
    {
        using MonoIsland = oversampling::RateIsland<double, 48, 4>;
        using StereoIsland = oversampling::RateIsland<math::Double2, 48, 4>;
        using Kernel = MonoIsland::Kernel;
        static_assert(alignof(Kernel) <= 8, "RateIslandKernel alignment <= 8");
        static_assert(alignof(MonoIsland) <= 8, "RateIsland<double> alignment <= 8");
        static_assert(alignof(StereoIsland) <= 8, "RateIsland<Double2> alignment <= 8");

        // 1. Factor schedule.
        CHECK(Kernel::FactorForRate(44100.0) == 4);
        CHECK(Kernel::FactorForRate(48000.0) == 4);
        CHECK(Kernel::FactorForRate(96000.0) == 2);
        CHECK(Kernel::FactorForRate(192000.0) == 1);
        CHECK(Kernel::FactorForRate(48000.0, true) == 2);
        CHECK(Kernel::FactorForRate(96000.0, true) == 1);

        // 2. Exact impulse latency (0 at 1x, 48 at 2x/4x), exact DC unity, and passband flatness (< 0.04 dB at 20 kHz / 44.1 kHz).
        for (int factor : { 1, 2, 4 })
        {
            const auto kernel = Kernel::PrepareFactor(factor);
            CHECK(kernel.factor == factor);
            auto mono = std::make_unique<MonoIsland>();
            mono->Reset();
            int peakIdx = 0;
            double peakVal = -1.0;
            double sumIr = 0.0;
            for (int n = 0; n < 160; ++n)
            {
                const double y = mono->Process(n == 0 ? 1.0 : 0.0, kernel,
                                               [](double s, int) noexcept { return s; });
                sumIr += y;
                if (y > peakVal)
                {
                    peakVal = y;
                    peakIdx = n;
                }
            }
            CHECK(peakIdx == MonoIsland::LatencySamples(kernel));
            CHECK(std::fabs(sumIr - 1.0) < 1.0e-12);

            if (factor == 4)
            {
                // Passband droop at 20 kHz / 44.1 kHz (< 0.04 dB) and 20 kHz / 48 kHz (< 0.01 dB).
                auto measurePassDb = [&](double fs, double fHz) {
                    mono->Reset();
                    const int settle = 160;
                    const int meas = 2048;
                    double re = 0.0, im = 0.0;
                    for (int n = 0; n < settle + meas; ++n)
                    {
                        const double w = 2.0 * kPi * fHz * n / fs;
                        const double y = mono->Process(std::sin(w), kernel,
                                                       [](double s, int) noexcept { return s; });
                        if (n >= settle)
                        {
                            re += y * std::cos(w);
                            im += y * std::sin(w);
                        }
                    }
                    const double mag = std::hypot(re, im) / (0.5 * meas);
                    return 20.0 * std::log10(std::fmax(1.0e-12, mag));
                };
                CHECK(std::fabs(measurePassDb(44100.0, 20000.0)) < 0.04);
                CHECK(std::fabs(measurePassDb(48000.0, 20000.0)) < 0.01);
            }
        }

        // 3. Nonlinear harmonic antialiasing inside 4x island vs 1x direct (cubic x^3 on high tone).
        {
            const auto k4 = Kernel::PrepareFactor(4);
            auto island = std::make_unique<MonoIsland>();
            island->Reset();
            constexpr int kN = 1024;
            constexpr int kBin = 221; // ~10.36 kHz at 48 kHz -> 3*f folds to 16.9 kHz at 1x, rejected at 4x!
            std::vector<double> out1x(kN), out4x(kN);
            for (int n = 0; n < 256 + kN; ++n)
            {
                const double x = std::sin(2.0 * kPi * static_cast<double>(kBin * n) / kN);
                const double y1 = x * x * x;
                const double y4 = island->Process(x, k4, [](double s, int) noexcept { return s * s * s; });
                if (n >= 256)
                {
                    out1x[static_cast<std::size_t>(n - 256)] = y1;
                    out4x[static_cast<std::size_t>(n - 256)] = y4;
                }
            }
            const int aliasBin = kN - 3 * kBin; // 361
            auto binMag = [&](const std::vector<double>& v, int bin) {
                double re = 0.0, im = 0.0;
                for (int n = 0; n < kN; ++n)
                {
                    const double w = 2.0 * kPi * static_cast<double>(bin * n) / kN;
                    re += v[static_cast<std::size_t>(n)] * std::cos(w);
                    im += v[static_cast<std::size_t>(n)] * std::sin(w);
                }
                return std::hypot(re, im) / (0.5 * kN);
            };
            const double alias1x = binMag(out1x, aliasBin);
            const double alias4x = binMag(out4x, aliasBin);
            CHECK(alias1x > 0.2);
            CHECK(alias4x < alias1x * 1.0e-3); // > 60 dB alias rejection
        }

        // 4. Stereo Double2 RateIsland parity with two independent mono islands + zero-output fast skip.
        {
            const auto k4 = Kernel::PrepareFactor(4);
            auto mL = std::make_unique<MonoIsland>();
            auto mR = std::make_unique<MonoIsland>();
            auto st = std::make_unique<StereoIsland>();
            mL->Reset(); mR->Reset(); st->Reset();
            for (int n = 0; n < 256; ++n)
            {
                const double xl = n < 120 ? std::sin(0.21 * n) : 0.0;
                const double xr = n < 120 ? std::cos(0.37 * n) : 0.0;
                const double yl = mL->Process(xl, k4, [](double s, int) noexcept { return math::TanhFast(1.5 * s); });
                const double yr = mR->Process(xr, k4, [](double s, int) noexcept { return math::TanhFast(1.5 * s); });
                const math::Double2 ys = st->Process(math::Double2::Of(xl, xr), k4,
                                                     [](math::Double2 s, int) noexcept { return math::TanhFast(s * 1.5); });
                CHECK(std::fabs(ys[0] - yl) < 1.0e-13);
                CHECK(std::fabs(ys[1] - yr) < 1.0e-13);
            }
            // Flush silence long enough to enter zero-output fast skip, then wake cleanly.
            for (int n = 0; n < 120; ++n)
                (void)st->Process(math::Double2::Splat(0.0), k4, [](math::Double2, int) noexcept { return math::Double2::Splat(0.0); });
            const math::Double2 silent = st->Process(math::Double2::Splat(0.0), k4, [](math::Double2 s, int) noexcept { return s; });
            CHECK(silent[0] == 0.0 && silent[1] == 0.0);
        }

        // 5. ContextualRateIsland exact delayed-midpoint chronology.
        {
            struct Ctrl { int id = -1; double level = 0.0; };
            using CtxIsland = oversampling::ContextualRateIsland<Ctrl, double, 48, 4>;
            static_assert(alignof(CtxIsland) <= 8, "ContextualRateIsland alignment <= 8");
            const auto k4 = CtxIsland::Kernel::PrepareFactor(4);
            auto ctxIsland = std::make_unique<CtxIsland>();
            ctxIsland->Reset({ -1, 0.0 });
            for (int frame = 0; frame < 60; ++frame)
            {
                const Ctrl c { frame, static_cast<double>(frame) };
                (void)ctxIsland->Process(static_cast<double>(frame), c, k4,
                    [&](double, const CtxIsland::Interval& iv) noexcept {
                        if (frame >= 30)
                        {
                            if (iv.phase == 0)
                            {
                                CHECK(iv.frame == frame - 24);
                                CHECK(iv.current.id == frame - 24);
                                CHECK(iv.previous.id == frame - 25);
                                CHECK(std::fabs(iv.begin - 0.75) < 1.0e-15);
                                CHECK(iv.end == 1.0);
                                CHECK(iv.Interpolate(iv.previous.level, iv.current.level) == static_cast<double>(frame - 24));
                            }
                            else
                            {
                                CHECK(iv.frame == frame - 23);
                                CHECK(iv.current.id == frame - 23);
                                CHECK(iv.previous.id == frame - 24);
                                CHECK(std::fabs(iv.begin - 0.25 * (iv.phase - 1)) < 1.0e-15);
                                CHECK(std::fabs(iv.end - 0.25 * iv.phase) < 1.0e-15);
                                const double interp = iv.Interpolate(iv.previous.level, iv.current.level);
                                CHECK(std::fabs(interp - (static_cast<double>(frame - 24) + 0.25 * iv.phase)) < 1.0e-12);
                            }
                        }
                        return 0.0;
                    });
            }
        }
    }

    // =========================================================================
    // PolyphaseResampler.h: arbitrary-ratio & varispeed Kaiser-sinc resampler
    // =========================================================================
    {
        static_assert(alignof(oversampling::PolyphaseResampler<double, 128, 512>) <= 8);
        static_assert(alignof(oversampling::PolyphaseResampler<float, 64, 256>) <= 8);
        static_assert(alignof(oversampling::PolyphaseResampler<math::Double2, 128, 512>) <= 8);

        auto fitSine = [](const std::vector<double>& y, std::size_t start, std::size_t end,
                          double normFreq, double& magOut, double& residRmsOut) {
            const double w = 2.0 * kPi * normFreq;
            double ss = 0.0, cc = 0.0, sc = 0.0, ys = 0.0, yc = 0.0;
            for (std::size_t n = start; n < end; ++n)
            {
                const double s = std::sin(w * static_cast<double>(n));
                const double c = std::cos(w * static_cast<double>(n));
                ss += s * s;
                cc += c * c;
                sc += s * c;
                ys += y[n] * s;
                yc += y[n] * c;
            }
            const double det = ss * cc - sc * sc;
            const double aS = (cc * ys - sc * yc) / det;
            const double aC = (-sc * ys + ss * yc) / det;
            magOut = std::hypot(aS, aC);
            double err2 = 0.0;
            for (std::size_t n = start; n < end; ++n)
            {
                const double pred = aS * std::sin(w * static_cast<double>(n))
                                  + aC * std::cos(w * static_cast<double>(n));
                const double d = y[n] - pred;
                err2 += d * d;
            }
            residRmsOut = std::sqrt(err2 / static_cast<double>(end - start));
        };

        auto measureToneAt = [](const std::vector<double>& y, std::size_t start, std::size_t end,
                                double normFreq) -> double {
            const double w = 2.0 * kPi * normFreq;
            double ss = 0.0, cc = 0.0, sc = 0.0, ys = 0.0, yc = 0.0;
            for (std::size_t n = start; n < end; ++n)
            {
                const double s = std::sin(w * static_cast<double>(n));
                const double c = std::cos(w * static_cast<double>(n));
                ss += s * s;
                cc += c * c;
                sc += s * c;
                ys += y[n] * s;
                yc += y[n] * c;
            }
            const double det = ss * cc - sc * sc;
            const double aS = (cc * ys - sc * yc) / det;
            const double aC = (-sc * ys + ss * yc) / det;
            return std::hypot(aS, aC);
        };

        // 1. DC unity across all phases & all 4 quality presets & key rate pairs.
        {
            auto src = std::make_unique<oversampling::PolyphaseResampler<double, 128, 512>>();
            const std::pair<double, double> ratePairs[] = {
                { 44100.0, 48000.0 },
                { 48000.0, 44100.0 },
                { 96000.0, 44100.0 },
                { 44100.0, 96000.0 },
                { 192000.0, 44100.0 },
                { 44100.0, 192000.0 }, // L=640 > 512 -> exercises uniform linear sub-phase interp
            };
            const oversampling::ResamplerQuality qualities[] = {
                oversampling::ResamplerQuality::Draft,
                oversampling::ResamplerQuality::Normal,
                oversampling::ResamplerQuality::High,
                oversampling::ResamplerQuality::Mastering,
            };
            for (const auto [inRate, outRate] : ratePairs)
            {
                for (const auto q : qualities)
                {
                    src->Prepare(inRate, outRate, q);
                    constexpr std::size_t kIn = 1024u;
                    std::vector<double> in(kIn, 1.0);
                    std::vector<double> out(src->MaxOutputFrames(kIn), 0.0);
                    const auto counts = src->Process(in.data(), kIn, out.data(), out.size());
                    CHECK(counts.consumed == kIn);
                    CHECK(counts.produced > 100u);
                    const std::size_t settledStart = static_cast<std::size_t>(
                        std::ceil(static_cast<double>(src->ActiveTaps()) * (outRate / inRate))) + 4u;
                    double maxDcErr = 0.0;
                    for (std::size_t i = settledStart; i < counts.produced; ++i)
                        maxDcErr = std::max(maxDcErr, std::fabs(out[i] - 1.0));
                    CHECK(maxDcErr < 1.0e-13);
                }
            }
        }

        // 2. Exact group delay verification (impulse centroid matches GroupDelayOutputSamples).
        {
            auto src = std::make_unique<oversampling::PolyphaseResampler<double, 128, 512>>();
            const std::pair<double, double> delayPairs[] = {
                { 48000.0, 48000.0 },
                { 44100.0, 48000.0 },
                { 48000.0, 44100.0 },
                { 44100.0, 96000.0 },
                { 96000.0, 44100.0 },
                { 192000.0, 44100.0 },
            };
            for (const auto [inRate, outRate] : delayPairs)
            {
                src->Prepare(inRate, outRate, oversampling::ResamplerQuality::High);
                const double expectedInDelay = 0.5 * static_cast<double>(src->ActiveTaps());
                if (outRate < inRate)
                    CHECK(src->ActiveTaps() > 64u);
                else
                    CHECK(src->ActiveTaps() == 64u);
                CHECK(src->GroupDelayInputSamples() == expectedInDelay);
                CHECK(std::fabs(src->GroupDelayOutputSamples() - expectedInDelay * (outRate / inRate)) < 1.0e-12);

                constexpr std::size_t kIn = 512u;
                constexpr std::size_t kImp = 160u;
                std::vector<double> in(kIn, 0.0);
                in[kImp] = 1.0;
                std::vector<double> out(src->MaxOutputFrames(kIn), 0.0);
                const auto counts = src->Process(in.data(), kIn, out.data(), out.size());
                double num = 0.0, den = 0.0;
                for (std::size_t m = 0; m < counts.produced; ++m)
                {
                    num += static_cast<double>(m) * out[m];
                    den += out[m];
                }
                const double centroid = num / den;
                const double expected = static_cast<double>(kImp) * (outRate / inRate) + src->GroupDelayOutputSamples();
                CHECK(std::fabs(centroid - expected) < 1.0e-3);
            }

            // Uncapped 192k -> 44.1k High (280 taps <= MaxTaps = 288) stays strictly < 1e-3 samples.
            {
                auto uncapped = std::make_unique<oversampling::PolyphaseResampler<double, 288, 256>>();
                uncapped->Prepare(192000.0, 44100.0, oversampling::ResamplerQuality::High);
                CHECK(!uncapped->IsKernelTruncated());
                CHECK(uncapped->ActiveTaps() == 280u);
                constexpr std::size_t kIn = 1024u;
                constexpr std::size_t kImp = 320u;
                std::vector<double> in(kIn, 0.0);
                in[kImp] = 1.0;
                std::vector<double> out(uncapped->MaxOutputFrames(kIn), 0.0);
                const auto counts = uncapped->Process(in.data(), kIn, out.data(), out.size());
                double num = 0.0, den = 0.0;
                for (std::size_t m = 0; m < counts.produced; ++m)
                {
                    num += static_cast<double>(m) * out[m];
                    den += out[m];
                }
                const double centroid = num / den;
                const double expected = static_cast<double>(kImp) * (44100.0 / 192000.0) + uncapped->GroupDelayOutputSamples();
                CHECK(std::fabs(centroid - expected) < 1.0e-3);
            }
        }

        // 3. Passband flatness & stopband alias/image rejection across all target rates & tiers.
        {
            auto src = std::make_unique<oversampling::PolyphaseResampler<double, 128, 512>>();

            // 3a. Quality tier SNR progression on 44.1k -> 48k with 5 kHz sine.
            struct TierCheck { oversampling::ResamplerQuality q; double minSnrDb; };
            const TierCheck tiers[] = {
                { oversampling::ResamplerQuality::Draft,     60.0 },
                { oversampling::ResamplerQuality::Normal,    85.0 },
                { oversampling::ResamplerQuality::High,     105.0 },
                { oversampling::ResamplerQuality::Mastering, 125.0 },
            };
            for (const auto tc : tiers)
            {
                src->Prepare(44100.0, 48000.0, tc.q);
                CHECK(src->IsExactRational());
                constexpr std::size_t kIn = 4096u;
                std::vector<double> in(kIn);
                for (std::size_t i = 0; i < kIn; ++i)
                    in[i] = std::sin(2.0 * kPi * (5000.0 / 44100.0) * static_cast<double>(i));
                std::vector<double> out(src->MaxOutputFrames(kIn), 0.0);
                const auto counts = src->Process(in.data(), kIn, out.data(), out.size());
                double mag = 0.0, resid = 0.0;
                fitSine(out, 512u, counts.produced - 256u, 5000.0 / 48000.0, mag, resid);
                const double gainErrDb = std::fabs(20.0 * std::log10(std::max(mag, 1.0e-15)));
                const double snrDb = 20.0 * std::log10((mag / std::sqrt(2.0)) / std::max(resid, 1.0e-16));
                CHECK(gainErrDb < 0.02);
                CHECK(snrDb >= tc.minSnrDb);
            }

            // 3b. Downsampling passband (18-20 kHz) & near-Nyquist alias rejection
            //     (22.05-26 kHz) across {48k, 96k, 192k} -> 44.1k for all 4 quality tiers.
            //     Instantiate with MaxTaps=560 so even 192k->44.1k Mastering gets the
            //     full stretched kernel (ceil(128 / (44100/192000)) = 558 taps).
            {
                auto downSrc = std::make_unique<oversampling::PolyphaseResampler<double, 560, 256>>();
                struct DownTierSpec
                {
                    oversampling::ResamplerQuality q;
                    double passHz;
                    double maxPassDropDb;
                    double stopHz;
                    double minStopRejDb;
                };
                const DownTierSpec downTiers[] = {
                    { oversampling::ResamplerQuality::Draft,     12000.0, 0.20, 22200.0,  50.0 },
                    { oversampling::ResamplerQuality::Normal,    14000.0, 0.15, 22200.0,  76.0 },
                    { oversampling::ResamplerQuality::High,      17000.0, 0.10, 22200.0,  98.0 },
                    // Mastering 18.5 kHz sits near the upper edge of the 128-tap (stretched) Kaiser passband
                    // (0.05 dB allows for the slight Kaiser window passband roll-off before the 19.5-22.05 kHz transition).
                    { oversampling::ResamplerQuality::Mastering, 18500.0, 0.05, 22200.0, 118.0 },
                };
                for (const double inRate : { 48000.0, 96000.0, 192000.0 })
                {
                    const double outRate = 44100.0;
                    for (const auto dt : downTiers)
                    {
                        downSrc->Prepare(inRate, outRate, dt.q);
                        CHECK(downSrc->IsExactRational());
                        CHECK(!downSrc->IsKernelTruncated());
                        CHECK(downSrc->DesiredTaps() == downSrc->ActiveTaps());
                        CHECK(downSrc->EffectiveBeta() == oversampling::QualitySpec(dt.q).beta);
                        const std::size_t kIn = (inRate >= 192000.0) ? 16384u : 8192u;
                        const std::size_t margin = static_cast<std::size_t>(
                            std::ceil(static_cast<double>(downSrc->ActiveTaps()) * (outRate / inRate))) + 32u;

                        std::vector<double> inPass(kIn), inStop(kIn), inStop2(kIn);
                        const double stop2Hz = std::min(26000.0, 0.48 * inRate);
                        for (std::size_t i = 0; i < kIn; ++i)
                        {
                            inPass[i] = std::sin(2.0 * kPi * (dt.passHz / inRate) * static_cast<double>(i));
                            inStop[i] = std::sin(2.0 * kPi * (dt.stopHz / inRate) * static_cast<double>(i));
                            inStop2[i] = std::sin(2.0 * kPi * (stop2Hz / inRate) * static_cast<double>(i));
                        }

                        std::vector<double> outBuf(downSrc->MaxOutputFrames(kIn), 0.0);
                        const auto cPass = downSrc->Process(inPass.data(), kIn, outBuf.data(), outBuf.size());
                        double mag = 0.0, resid = 0.0;
                        fitSine(outBuf, margin, cPass.produced - margin, dt.passHz / outRate, mag, resid);
                        CHECK(std::fabs(20.0 * std::log10(std::max(mag, 1.0e-15))) <= dt.maxPassDropDb);

                        // Also verify 19.5 kHz & 20 kHz passband on Mastering (previously collapsed to -18/-44 dB!)
                        if (dt.q == oversampling::ResamplerQuality::Mastering)
                        {
                            downSrc->Reset();
                            std::vector<double> in195(kIn);
                            for (std::size_t i = 0; i < kIn; ++i)
                                in195[i] = std::sin(2.0 * kPi * (19500.0 / inRate) * static_cast<double>(i));
                            const auto c195 = downSrc->Process(in195.data(), kIn, outBuf.data(), outBuf.size());
                            double m195 = 0.0, r195 = 0.0;
                            fitSine(outBuf, margin, c195.produced - margin, 19500.0 / outRate, m195, r195);
                            CHECK(std::fabs(20.0 * std::log10(std::max(m195, 1.0e-15))) < 0.25);
                        }

                        for (const auto& sIn : { inStop, inStop2 })
                        {
                            downSrc->Reset();
                            const auto cStop = downSrc->Process(sIn.data(), kIn, outBuf.data(), outBuf.size());
                            double sum2 = 0.0;
                            const std::size_t start = margin, end = cStop.produced - margin;
                            for (std::size_t i = start; i < end; ++i)
                                sum2 += outBuf[i] * outBuf[i];
                            const double rmsStop = std::sqrt(sum2 / static_cast<double>(end - start));
                            const double rejDb = -20.0 * std::log10(std::max(rmsStop / (1.0 / std::sqrt(2.0)), 1.0e-16));
                            CHECK(rejDb >= dt.minStopRejDb);
                        }
                    }
                }
            }

            // 3b2. Default template PolyphaseResampler<> (MaxTaps = 128) at {48k, 96k, 192k}->44.1k:
            //      verify IsKernelTruncated(), EffectiveBeta() saturation along the Kaiser curve,
            //      monotone non-degrading passband AND worst-case swept stopband across
            //      Draft <= Normal <= High <= Mastering (zero passband or stopband inversion).
            {
                auto defSrc = std::make_unique<oversampling::PolyphaseResampler<>>();
                const oversampling::ResamplerQuality allTiers[4] = {
                    oversampling::ResamplerQuality::Draft,
                    oversampling::ResamplerQuality::Normal,
                    oversampling::ResamplerQuality::High,
                    oversampling::ResamplerQuality::Mastering,
                };
                struct CappedRateCase
                {
                    double inRate;
                    std::size_t firstTruncatedTier;
                    double minMasteringStopDb;
                    double maxStopSweepHz;
                    double minPass15kDb;
                    double minPass18kDb;
                    double minPass20kDb;
                };
                // Capped MaxTaps = 128 trades extreme-top-end passband width to preserve
                // monotone stopband rejection (callers needing full 19.5 kHz Mastering
                // passband at 192k -> 44.1k instantiate MaxTaps >= 560, verified in 3b).
                // Passband floors below are derived directly from the saturated Kaiser
                // transition width at each rate:
                //   48k  (b=12.18): 15k ~0.00, 18k ~0.00, 20k ~-0.70 dB
                //   96k  (b=10.09): 15k ~0.00, 18k ~-0.10, 20k ~-10.17 dB
                //   192k (b=7.51):  15k ~-0.01, 18k ~-4.08, 20k ~-18.98 dB
                const CappedRateCase cappedCases[3] = {
                    {  48000.0, 3u, 110.0, 23700.0, -0.05, -0.10,  -2.50 },
                    {  96000.0, 2u,  90.0, 25500.0, -0.05, -0.30, -12.00 },
                    { 192000.0, 1u,  70.0, 25500.0, -0.05, -5.00, -21.00 },
                };
                for (const auto rc : cappedCases)
                {
                    const double inRate = rc.inRate;
                    const double outRate = 44100.0;
                    const std::size_t kIn = (inRate >= 192000.0) ? 8192u : 4096u;
                    const double passFreqs[3] = { 15000.0, 18000.0, 20000.0 };
                    double tierPassDb[4][3] {};
                    double tierWorstStopDb[4] {};
                    double tierBeta[4] {};
                    std::vector<double> tier18kOut[4];

                    for (std::size_t ti = 0u; ti < 4u; ++ti)
                    {
                        const auto q = allTiers[ti];
                        defSrc->Prepare(inRate, outRate, q);
                        const auto spec = oversampling::QualitySpec(q);
                        const bool expectTruncated = (ti >= rc.firstTruncatedTier);
                        CHECK(defSrc->IsKernelTruncated() == expectTruncated);
                        tierBeta[ti] = defSrc->EffectiveBeta();
                        if (expectTruncated)
                        {
                            CHECK(defSrc->ActiveTaps() == defSrc->kMaxTaps);
                            CHECK(defSrc->DesiredTaps() > defSrc->kMaxTaps);
                            CHECK(defSrc->EffectiveBeta() < spec.beta);
                            CHECK(defSrc->EffectiveBeta() > 0.0);
                        }
                        else
                        {
                            CHECK(defSrc->DesiredTaps() == defSrc->ActiveTaps());
                            CHECK(defSrc->EffectiveBeta() == spec.beta);
                        }

                        const std::size_t margin = static_cast<std::size_t>(
                            std::ceil(static_cast<double>(defSrc->ActiveTaps()) * (outRate / inRate))) + 32u;
                        std::vector<double> inBuf(kIn);
                        std::vector<double> outBuf(defSrc->MaxOutputFrames(kIn), 0.0);

                        for (std::size_t fi = 0u; fi < 3u; ++fi)
                        {
                            defSrc->Reset();
                            for (std::size_t i = 0; i < kIn; ++i)
                                inBuf[i] = std::sin(2.0 * kPi * (passFreqs[fi] / inRate) * static_cast<double>(i));
                            const auto c = defSrc->Process(inBuf.data(), kIn, outBuf.data(), outBuf.size());
                            double mag = 0.0, resid = 0.0;
                            fitSine(outBuf, margin, c.produced - margin, passFreqs[fi] / outRate, mag, resid);
                            tierPassDb[ti][fi] = 20.0 * std::log10(std::max(mag, 1.0e-15));
                            if (fi == 1u)
                                tier18kOut[ti].assign(outBuf.begin(), outBuf.begin() + static_cast<std::ptrdiff_t>(c.produced));
                        }

                        // Sweep stopband across [22.1 kHz, maxStopSweepHz] in 200 Hz steps so we
                        // catch actual sidelobe peaks rather than landing in a single-frequency null.
                        double worstRejDb = 1.0e9;
                        for (double stopHz = 22100.0; stopHz <= rc.maxStopSweepHz + 1.0; stopHz += 200.0)
                        {
                            defSrc->Reset();
                            for (std::size_t i = 0; i < kIn; ++i)
                                inBuf[i] = std::sin(2.0 * kPi * (stopHz / inRate) * static_cast<double>(i));
                            const auto cStop = defSrc->Process(inBuf.data(), kIn, outBuf.data(), outBuf.size());
                            double sum2 = 0.0;
                            const std::size_t start = margin, end = cStop.produced - margin;
                            for (std::size_t i = start; i < end; ++i)
                                sum2 += outBuf[i] * outBuf[i];
                            const double rmsStop = std::sqrt(sum2 / static_cast<double>(end - start));
                            const double rejDb = -20.0 * std::log10(std::max(rmsStop / (1.0 / std::sqrt(2.0)), 1.0e-16));
                            worstRejDb = std::min(worstRejDb, rejDb);
                        }
                        tierWorstStopDb[ti] = worstRejDb;
                    }

                    // BOTH passband AND worst-case stopband must be monotone non-degrading
                    // across Draft <= Normal <= High <= Mastering (0.05 dB passband / 0.5 dB
                    // sidelobe-sampling tolerance around equal saturated tiers).
                    for (std::size_t ti = 1u; ti < 4u; ++ti)
                    {
                        for (std::size_t fi = 0u; fi < 3u; ++fi)
                            CHECK(tierPassDb[ti][fi] >= tierPassDb[ti - 1u][fi] - 0.05);
                        CHECK(tierWorstStopDb[ti] >= tierWorstStopDb[ti - 1u] - 0.5);
                    }
                    // Saturated tiers at the same capped MaxTaps budget must match bit-for-bit
                    // (96k: High == Mastering; 192k: Normal == High == Mastering).
                    for (std::size_t ti = rc.firstTruncatedTier + 1u; ti < 4u; ++ti)
                    {
                        CHECK(tierBeta[ti] == tierBeta[rc.firstTruncatedTier]);
                        CHECK(tier18kOut[ti] == tier18kOut[rc.firstTruncatedTier]);
                    }
                    // Explicit absolute passband & stopband floors for Mastering on default MaxTaps = 128.
                    CHECK(tierWorstStopDb[3] >= rc.minMasteringStopDb);
                    CHECK(tierPassDb[3][0] >= rc.minPass15kDb && tierPassDb[3][0] <= 0.05);
                    CHECK(tierPassDb[3][1] >= rc.minPass18kDb && tierPassDb[3][1] <= 0.05);
                    CHECK(tierPassDb[3][2] >= rc.minPass20kDb && tierPassDb[3][2] <= 0.05);
                }
            }

            // 3c. Upsampling image rejection: 44.1k -> 96k (exact) and 44.1k -> 192k (interpolated).
            for (const double outRate : { 96000.0, 192000.0 })
            {
                src->Prepare(44100.0, outRate, oversampling::ResamplerQuality::Mastering);
                constexpr std::size_t kIn = 4096u;
                std::vector<double> in(kIn);
                const double fTone = 10000.0;
                for (std::size_t i = 0; i < kIn; ++i)
                    in[i] = std::sin(2.0 * kPi * (fTone / 44100.0) * static_cast<double>(i));
                std::vector<double> out(src->MaxOutputFrames(kIn), 0.0);
                const auto counts = src->Process(in.data(), kIn, out.data(), out.size());
                const std::size_t start = 600u, end = counts.produced - 400u;

                // Fit and subtract the fundamental before measuring stopband images so
                // rectangular-window leakage from the 0 dBFS fundamental doesn't mask -145 dB images.
                const double w0 = 2.0 * kPi * (fTone / outRate);
                double ss = 0.0, cc = 0.0, sc = 0.0, ys = 0.0, yc = 0.0;
                for (std::size_t n = start; n < end; ++n)
                {
                    const double s = std::sin(w0 * static_cast<double>(n));
                    const double c = std::cos(w0 * static_cast<double>(n));
                    ss += s * s;
                    cc += c * c;
                    sc += s * c;
                    ys += out[n] * s;
                    yc += out[n] * c;
                }
                const double det = ss * cc - sc * sc;
                const double aS = (cc * ys - sc * yc) / det;
                const double aC = (-sc * ys + ss * yc) / det;
                const double fundMag = std::hypot(aS, aC);
                std::vector<double> resid(counts.produced, 0.0);
                double err2 = 0.0;
                for (std::size_t n = start; n < end; ++n)
                {
                    const double r = out[n] - (aS * std::sin(w0 * static_cast<double>(n))
                                             + aC * std::cos(w0 * static_cast<double>(n)));
                    resid[n] = r;
                    err2 += r * r;
                }
                const double residRms = std::sqrt(err2 / static_cast<double>(end - start));
                const double snrDb = 20.0 * std::log10((fundMag / std::sqrt(2.0)) / std::max(residRms, 1.0e-16));
                const double img1Mag = measureToneAt(resid, start, end, (44100.0 - fTone) / outRate);
                const double img2Mag = measureToneAt(resid, start, end, (44100.0 + fTone) / outRate);
                CHECK(std::fabs(20.0 * std::log10(std::max(fundMag, 1.0e-15))) < 0.01);
                CHECK(snrDb >= (src->IsExactRational() ? 138.0 : 125.0));
                CHECK(-20.0 * std::log10(std::max(img1Mag, 1.0e-16)) >= 140.0);
                CHECK(-20.0 * std::log10(std::max(img2Mag, 1.0e-16)) >= 140.0);
            }
        }

        // 4. Streaming push/pull chunk-size invariance (bit-exact across chunk sizes 1, 7, 64).
        {
            auto refSrc = std::make_unique<oversampling::PolyphaseResampler<double, 128, 512>>();
            auto chunkSrc = std::make_unique<oversampling::PolyphaseResampler<double, 128, 512>>();
            for (const auto [inRate, outRate] : std::array<std::pair<double, double>, 2>{
                     std::pair<double, double>{ 44100.0, 48000.0 },
                     std::pair<double, double>{ 96000.0, 44100.0 } })
            {
                refSrc->Prepare(inRate, outRate, oversampling::ResamplerQuality::High);
                chunkSrc->Prepare(inRate, outRate, oversampling::ResamplerQuality::High);
                constexpr std::size_t kIn = 1024u;
                std::vector<double> in(kIn);
                for (std::size_t i = 0; i < kIn; ++i)
                    in[i] = 0.6 * std::sin(0.13 * static_cast<double>(i)) + 0.3 * std::cos(0.41 * static_cast<double>(i));

                std::vector<double> refOut(refSrc->MaxOutputFrames(kIn), 0.0);
                const auto refC = refSrc->Process(in.data(), kIn, refOut.data(), refOut.size());
                refOut.resize(refC.produced);

                for (const auto [inChunk, outChunk] : std::array<std::pair<std::size_t, std::size_t>, 3>{
                         std::pair<std::size_t, std::size_t>{ 1u, 1u },
                         std::pair<std::size_t, std::size_t>{ 7u, 13u },
                         std::pair<std::size_t, std::size_t>{ 64u, 64u } })
                {
                    chunkSrc->Reset();
                    std::vector<double> got;
                    got.reserve(refOut.size() + 16u);
                    std::vector<double> tmp(outChunk, 0.0);
                    std::size_t pos = 0u;
                    while (pos < kIn)
                    {
                        const std::size_t avail = std::min(inChunk, kIn - pos);
                        const auto c = chunkSrc->Process(in.data() + pos, avail, tmp.data(), outChunk);
                        pos += c.consumed;
                        for (std::size_t k = 0; k < c.produced; ++k)
                            got.push_back(tmp[k]);
                        // If output filled before consuming all input, continue draining.
                        CHECK(c.consumed > 0u || c.produced > 0u);
                    }
                    // Drain any remaining queued output phases for the last pushed input.
                    for (;;)
                    {
                        const auto c = chunkSrc->Process(nullptr, 0u, tmp.data(), outChunk);
                        if (c.produced == 0u)
                            break;
                        for (std::size_t k = 0; k < c.produced; ++k)
                            got.push_back(tmp[k]);
                    }
                    CHECK(got.size() == refOut.size());
                    for (std::size_t i = 0; i < std::min(got.size(), refOut.size()); ++i)
                        CHECK(got[i] == refOut[i]);
                }
            }
        }

        // 5. Smooth live varispeed sweep SetRatio(0.25 .. 4.0) without clicks or history reset.
        {
            auto src = std::make_unique<oversampling::PolyphaseResampler<double, 64, 256>>();
            src->PrepareVarispeed(oversampling::ResamplerQuality::High, 1.0, 0.25);
            const double inRate = 48000.0;
            const double fTone = 400.0;
            constexpr std::size_t kBlocks = 128u;
            constexpr std::size_t kBlockIn = 16u;
            std::vector<double> in(kBlockIn), out(256u);
            std::vector<double> stream;
            std::size_t sampleIdx = 0u;

            for (std::size_t b = 0; b < kBlocks; ++b)
            {
                // Smoothly sweep ratio across 0.25 .. 4.0 via log-cosine trajectory.
                const double t = static_cast<double>(b) / static_cast<double>(kBlocks - 1u);
                const double ratio = std::pow(2.0, 2.0 * std::sin(2.0 * kPi * t)); // [0.25, 4.0]
                CHECK(src->SetRatio(ratio));
                for (std::size_t i = 0; i < kBlockIn; ++i, ++sampleIdx)
                    in[i] = std::sin(2.0 * kPi * (fTone / inRate) * static_cast<double>(sampleIdx));
                const auto c = src->Process(in.data(), kBlockIn, out.data(), out.size());
                CHECK(c.consumed == kBlockIn);
                for (std::size_t i = 0; i < c.produced; ++i)
                    stream.push_back(out[i]);
            }
            CHECK(stream.size() > 1000u);
            // After initial filter warmup, verify bounded continuous waveform (zero clicks).
            double maxJump = 0.0;
            double maxAmp = 0.0;
            for (std::size_t i = 128u; i < stream.size(); ++i)
            {
                CHECK(std::isfinite(stream[i]));
                maxAmp = std::max(maxAmp, std::fabs(stream[i]));
                maxJump = std::max(maxJump, std::fabs(stream[i] - stream[i - 1u]));
            }
            // At min ratio 0.25, effective output rate = 12 kHz -> max slope of 400 Hz sine = 2*pi*400/12000 ≈ 0.21.
            CHECK(maxAmp <= 1.05);
            CHECK(maxJump < 0.26);

            // Exact-rational mode refuses SetRatio() (returns false, no audio-thread table rebuild).
            src->Prepare(44100.0, 48000.0, oversampling::ResamplerQuality::High);
            CHECK(src->IsExactRational());
            const double origRatio = src->Ratio();
            CHECK(!src->SetRatio(1.25));
            CHECK(src->IsExactRational());
            CHECK(src->Ratio() == origRatio);

            // Extreme rate pairs outside [kMinRatio, kMaxRatio] stay consistent with clamped Ratio().
            src->Prepare(1.0, 100.0, oversampling::ResamplerQuality::Draft);
            CHECK(!src->IsExactRational());
            CHECK(src->Ratio() == src->kMaxRatio);
        }

        // 6. Double2 stereo vs scalar parity + float resampler parity.
        {
            auto st = std::make_unique<oversampling::PolyphaseResampler<math::Double2, 128, 512>>();
            auto mL = std::make_unique<oversampling::PolyphaseResampler<double, 128, 512>>();
            auto mR = std::make_unique<oversampling::PolyphaseResampler<double, 128, 512>>();
            auto fl = std::make_unique<oversampling::PolyphaseResampler<float, 64, 256>>();

            for (int mode = 0; mode < 2; ++mode)
            {
                if (mode == 0)
                {
                    st->Prepare(44100.0, 48000.0, oversampling::ResamplerQuality::High);
                    mL->Prepare(44100.0, 48000.0, oversampling::ResamplerQuality::High);
                    mR->Prepare(44100.0, 48000.0, oversampling::ResamplerQuality::High);
                    fl->Prepare(44100.0, 48000.0, oversampling::ResamplerQuality::High);
                }
                else
                {
                    st->PrepareVarispeed(oversampling::ResamplerQuality::High, 1.37, 1.0);
                    mL->PrepareVarispeed(oversampling::ResamplerQuality::High, 1.37, 1.0);
                    mR->PrepareVarispeed(oversampling::ResamplerQuality::High, 1.37, 1.0);
                    fl->PrepareVarispeed(oversampling::ResamplerQuality::High, 1.37, 1.0);
                }
                constexpr std::size_t kIn = 512u;
                std::vector<double> inL(kIn), inR(kIn);
                std::vector<float> inF(kIn);
                std::vector<math::Double2> inS(kIn);
                for (std::size_t i = 0; i < kIn; ++i)
                {
                    inL[i] = 0.7 * std::sin(0.17 * static_cast<double>(i));
                    inR[i] = 0.5 * std::cos(0.29 * static_cast<double>(i));
                    inF[i] = static_cast<float>(inL[i]);
                    inS[i] = math::Double2::Of(inL[i], inR[i]);
                }
                const std::size_t cap = st->MaxOutputFrames(kIn);
                std::vector<math::Double2> outS(cap);
                std::vector<double> outL(cap), outR(cap);
                std::vector<float> outF(cap);

                const auto cS = st->Process(inS.data(), kIn, outS.data(), cap);
                const auto cL = mL->Process(inL.data(), kIn, outL.data(), cap);
                const auto cR = mR->Process(inR.data(), kIn, outR.data(), cap);
                const auto cF = fl->Process(inF.data(), kIn, outF.data(), cap);
                CHECK(cS.produced == cL.produced && cS.produced == cR.produced && cS.produced == cF.produced);

                double maxErrL = 0.0, maxErrR = 0.0;
                float maxErrF = 0.0f;
                for (std::size_t i = 0; i < cS.produced; ++i)
                {
                    maxErrL = std::max(maxErrL, std::fabs(outS[i].v[0] - outL[i]));
                    maxErrR = std::max(maxErrR, std::fabs(outS[i].v[1] - outR[i]));
                    maxErrF = std::max(maxErrF, std::fabs(outF[i] - static_cast<float>(outL[i])));
                }
                CHECK(maxErrL < 1.0e-14);
                CHECK(maxErrR < 1.0e-14);
                CHECK(maxErrF < 5.0e-5f);
            }
        }

        // 7. Adversarial matrix: SetRatio before Prepare, NaN/Inf/1e20 recovery,
        //    O(1) Reset() bit-equivalence, IsSilent() re-entry.
        {
            const double nan = std::numeric_limits<double>::quiet_NaN();
            const double inf = std::numeric_limits<double>::infinity();

            auto r = std::make_unique<oversampling::PolyphaseResampler<double, 64, 256>>();
            auto fresh = std::make_unique<oversampling::PolyphaseResampler<double, 64, 256>>();
            auto rPair = std::make_unique<oversampling::PolyphaseResampler<math::Double2, 64, 256>>();

            // SetRatio & Process before Prepare() must be safe (no div-by-zero or NaN).
            r->SetRatio(1.5);
            r->SetRatio(nan);
            r->SetRatio(-2.0);
            double preIn[4] = { 0.5, nan, inf, -0.25 };
            double preOut[4] = {};
            const auto preC = r->Process(preIn, 4u, preOut, 4u);
            CHECK(preC.consumed == 4u && preC.produced == 4u);
            for (double v : preOut)
                CHECK(std::isfinite(v));

            // Prepare with bad rates degrades safely.
            r->Prepare(nan, -100.0, oversampling::ResamplerQuality::Normal);
            CHECK(r->IsPrepared() && std::isfinite(r->Ratio()));

            // Prepare valid conversion & test silence re-entry.
            r->Prepare(44100.0, 48000.0, oversampling::ResamplerQuality::Normal);
            fresh->Prepare(44100.0, 48000.0, oversampling::ResamplerQuality::Normal);
            rPair->Prepare(44100.0, 48000.0, oversampling::ResamplerQuality::Normal);
            CHECK(r->IsSilent());
            CHECK(rPair->IsSilent());

            std::vector<double> imp(96u, 0.0);
            imp[0] = 1.0;
            std::vector<double> impOut(128u, 0.0);
            (void)r->Process(imp.data(), 1u, impOut.data(), 4u);
            CHECK(!r->IsSilent());
            (void)r->Process(imp.data() + 1u, 95u, impOut.data(), 128u);
            CHECK(r->IsSilent());

            // Inject NaN, +-Inf, 1e20 spikes then clean audio -> all outputs finite.
            std::vector<double> dirty(128u, 0.0);
            dirty[0] = nan;
            dirty[1] = inf;
            dirty[2] = -inf;
            dirty[3] = 1.0e20;
            for (std::size_t i = 4u; i < dirty.size(); ++i)
                dirty[i] = 0.5 * std::sin(0.1 * static_cast<double>(i));
            std::vector<double> dirtyOut(256u, 0.0);
            const auto cDirty = r->Process(dirty.data(), dirty.size(), dirtyOut.data(), dirtyOut.size());
            for (std::size_t i = 0; i < cDirty.produced; ++i)
                CHECK(std::isfinite(dirtyOut[i]));

            std::vector<math::Double2> dirtyPair(128u, math::Double2::Splat(0.0));
            dirtyPair[0] = math::Double2::Of(nan, inf);
            dirtyPair[1] = math::Double2::Of(-inf, 1.0e20);
            for (std::size_t i = 2u; i < dirtyPair.size(); ++i)
                dirtyPair[i] = math::Double2::Of(0.5 * std::sin(0.1 * static_cast<double>(i)),
                                                 -0.5 * std::cos(0.1 * static_cast<double>(i)));
            std::vector<math::Double2> dirtyPairOut(256u, math::Double2::Splat(0.0));
            const auto cDP = rPair->Process(dirtyPair.data(), dirtyPair.size(), dirtyPairOut.data(), dirtyPairOut.size());
            for (std::size_t i = 0; i < cDP.produced; ++i)
                CHECK(std::isfinite(dirtyPairOut[i].v[0]) && std::isfinite(dirtyPairOut[i].v[1]));

            // O(1) Reset() bit-exact equivalence against freshly prepared instance.
            r->Reset();
            CHECK(r->IsSilent());
            std::vector<double> cleanIn(256u), out1(512u), out2(512u);
            for (std::size_t i = 0; i < cleanIn.size(); ++i)
                cleanIn[i] = 0.5 * std::sin(0.21 * static_cast<double>(i));
            const auto c1 = r->Process(cleanIn.data(), cleanIn.size(), out1.data(), out1.size());
            const auto c2 = fresh->Process(cleanIn.data(), cleanIn.size(), out2.data(), out2.size());
            CHECK(c1.consumed == c2.consumed && c1.produced == c2.produced);
            for (std::size_t i = 0; i < c1.produced; ++i)
                CHECK(out1[i] == out2[i]);
        }

        // Wave 11 regressions: RateBridge negative-frame AdvanceIdle / extreme Prepare,
        // and PolyphaseHalfband2x / AdaptivePolyphaseOversampler NaN/Inf self-healing.
        {
            const double dNan = std::numeric_limits<double>::quiet_NaN();
            const double dInf = std::numeric_limits<double>::infinity();

            auto wsr = std::make_unique<oversampling::WindowedSincResampler<64, 256>>();
            wsr->Prepare(48000.0, 44100.0);
            CHECK(wsr->IsRational());
            CHECK(wsr->TicksNeededForFrames(-5) == 0);
            CHECK(wsr->TicksNeededForFrames(0) == 0);
            CHECK(wsr->AdvanceIdle(-2) == 0);
            CHECK(wsr->AdvanceIdle(0) == 0);
            for (int n = 0; n < 128; ++n)
            {
                float oL = 0.0f, oR = 0.0f;
                wsr->Process([](double& l, double& r) { l = 0.5; r = -0.5; }, oL, oR);
                CHECK(std::isfinite(oL) && std::isfinite(oR));
            }

            // Non-rational and extreme Prepare (no float-cast-overflow, no +Inf BesselI0).
            wsr->Prepare(1.0e25, 48000.0, 800.0, dNan);
            CHECK(wsr->TicksNeededForFrames(-1) == 0);
            CHECK(wsr->AdvanceIdle(-3) == 0);
            for (int n = 0; n < 32; ++n)
            {
                float oL = 0.0f, oR = 0.0f;
                wsr->Process([](double& l, double& r) { l = 0.25; r = 0.25; }, oL, oR);
                CHECK(std::isfinite(oL) && std::isfinite(oR));
            }
            wsr->Prepare(dNan, dNan, dNan, -10.0);
            {
                float oL = 0.0f, oR = 0.0f;
                wsr->Process([](double& l, double& r) { l = 0.25; r = 0.25; }, oL, oR);
                CHECK(std::isfinite(oL) && std::isfinite(oR));
            }

            // PolyphaseHalfband2x & AdaptivePolyphaseOversampler recover from NaN/Inf without FlushTiny.
            oversampling::Elliptic12Halfband2x<double> hb;
            double u0 = 0.0, u1 = 0.0;
            hb.Upsample(dNan, u0, u1);
            (void)hb.Downsample(u0, u1);
            hb.Upsample(dInf, u0, u1);
            (void)hb.Downsample(u0, u1);
            double last = 1.0;
            for (int n = 0; n < 64; ++n)
            {
                hb.Upsample(0.0, u0, u1);
                last = hb.Downsample(u0, u1);
            }
            CHECK(std::isfinite(last) && last == 0.0);

            oversampling::AdaptivePolyphaseOversampler<double> chain;
            chain.Prepare(48000.0, true);
            (void)chain.ProcessSample(dNan, [](double v) { return v; });
            (void)chain.ProcessSample(dInf, [](double v) { return v; });
            double chainOut = 1.0;
            for (int n = 0; n < 64; ++n)
                chainOut = chain.ProcessSample(0.0, [](double v) { return v; });
            CHECK(std::isfinite(chainOut) && chainOut == 0.0);

            // CR-1: Portable-vs-builtin bit-for-bit parity & NaN threshold sanitization.
            const float fNan = std::numeric_limits<float>::quiet_NaN();
            const float fInf = std::numeric_limits<float>::infinity();
            const float fEdges[] = {
                0.0f, -0.0f, std::numeric_limits<float>::denorm_min(), -std::numeric_limits<float>::denorm_min(),
                1.0e-21f, -1.0e-21f, 1.0e-20f, -1.0e-20f, 0.5f, -0.5f, 1.0e20f,
                oversampling::detail::kSafeInputF, -oversampling::detail::kSafeInputF,
                std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(),
                fInf, -fInf, fNan
            };
            for (float v : fEdges)
            {
                const float ftf = oversampling::detail::FlushTinyFinite(v, 1.0e-20f);
                const float ftfP = oversampling::detail::FlushTinyFinitePortable(v, 1.0e-20f);
                CHECK(math::BitsOf(ftf) == math::BitsOf(ftfP));
                CHECK(std::isfinite(ftf));

                const float fdf = oversampling::detail::FlushDenormFast(v);
                const float fdfP = oversampling::detail::FlushDenormFastPortable(v);
                CHECK(math::BitsOf(fdf) == math::BitsOf(fdfP));

                const float san = oversampling::detail::SanitizeInput(v);
                const float sanP = oversampling::detail::SanitizeInputPortable(v);
                CHECK(math::BitsOf(san) == math::BitsOf(sanP));
                CHECK(std::isfinite(san));
            }

            const double dEdges[] = {
                0.0, -0.0, std::numeric_limits<double>::denorm_min(), -std::numeric_limits<double>::denorm_min(),
                1.0e-101, -1.0e-101, 1.0e-100, -1.0e-100, 0.5, -0.5, 1.0e20,
                oversampling::detail::kSafeInputD, -oversampling::detail::kSafeInputD,
                std::numeric_limits<double>::max(), -std::numeric_limits<double>::max(),
                dInf, -dInf, dNan
            };
            for (double v : dEdges)
            {
                const double ftf = oversampling::detail::FlushTinyFinite(v, 1.0e-100);
                const double ftfP = oversampling::detail::FlushTinyFinitePortable(v, 1.0e-100);
                CHECK(math::BitsOf(ftf) == math::BitsOf(ftfP));
                CHECK(std::isfinite(ftf));

                const double fdf = oversampling::detail::FlushDenormFast(v);
                const double fdfP = oversampling::detail::FlushDenormFastPortable(v);
                CHECK(math::BitsOf(fdf) == math::BitsOf(fdfP));

                const double san = oversampling::detail::SanitizeInput(v);
                const double sanP = oversampling::detail::SanitizeInputPortable(v);
                CHECK(math::BitsOf(san) == math::BitsOf(sanP));
                CHECK(std::isfinite(san));
            }

            // Runtime-threshold FlushState must sanitize NaN/negative thresholds (never zero finite state).
            CHECK(oversampling::detail::FlushState(0.25f, fNan) == 0.25f);
            CHECK(oversampling::detail::FlushState(-0.25f, -1.0f) == -0.25f);
            CHECK(oversampling::detail::FlushState(fNan, fNan) == 0.0f);
            CHECK(oversampling::detail::FlushState(fInf, fNan) == 0.0f);
            CHECK(oversampling::detail::FlushState(-fInf, fNan) == 0.0f);
            CHECK(oversampling::detail::FlushState(0.25, dNan) == 0.25);
            CHECK(oversampling::detail::FlushState(-0.25, -1.0) == -0.25);
            CHECK(oversampling::detail::FlushState(dNan, dNan) == 0.0);
            CHECK(oversampling::detail::FlushState(dInf, dNan) == 0.0);
            CHECK(oversampling::detail::FlushState(-dInf, dNan) == 0.0);
            {
                const math::Double2 d2Keep = oversampling::detail::FlushState(math::Double2::Of(0.5, dInf), dNan);
                CHECK(d2Keep[0] == 0.5 && d2Keep[1] == 0.0);
                const math::Double2 d2Keep2 = oversampling::detail::FlushState(math::Double2::Of(dNan, -0.75), 1.0e-20);
                CHECK(d2Keep2[0] == 0.0 && d2Keep2[1] == -0.75);
                const math::Float2 f2Keep = oversampling::detail::FlushState(math::Float2::Of(0.5f, -fInf), fNan);
                CHECK(f2Keep[0] == 0.5f && f2Keep[1] == 0.0f);
            }

            // CR-1: NaN / +-Inf / overflow-imminent recovery for float, Float2, Double2, Hiir19, Fast2Dec, Allpass1.
            {
                oversampling::Hiir19Halfband2x<float> hiirF;
                float u0f = 0.0f, u1f = 0.0f;
                for (float bad : {fNan, fInf, fInf, -fInf, 3.0e38f})
                {
                    hiirF.Upsample(bad, u0f, u1f);
                    const float d = hiirF.Downsample(u0f, u1f);
                    CHECK(std::isfinite(u0f) && std::isfinite(u1f) && std::isfinite(d));
                }
                // NaN threshold in FlushTiny must preserve non-zero finite state.
                hiirF.Upsample(0.5f, u0f, u1f);
                (void)hiirF.Downsample(u0f, u1f);
                hiirF.FlushTiny(dNan);
                hiirF.Upsample(0.0f, u0f, u1f);
                const float afterNanFlush = hiirF.Downsample(u0f, u1f);
                CHECK(std::isfinite(afterNanFlush) && afterNanFlush != 0.0f);
                float drainF = 1.0f;
                for (int n = 0; n < 512; ++n)
                {
                    hiirF.Upsample(0.0f, u0f, u1f);
                    drainF = hiirF.Downsample(u0f, u1f);
                }
                CHECK(std::isfinite(drainF) && std::fabs(drainF) < 1.0e-6f);
            }

            {
                // Float2: poison lane 0 while lane 1 runs clean sine; lane 1 must stay bit-exact!
                oversampling::Hiir19Halfband2x<math::Float2> hiirF2;
                oversampling::Hiir19Halfband2x<math::Float2> refF2;
                const float badSeq[] = {fNan, fInf, fInf, -fInf, 3.0e38f};
                for (int n = 0; n < 128; ++n)
                {
                    const float clean = 0.25f * std::sin(0.17f * static_cast<float>(n));
                    const float lane0 = (n < 5) ? badSeq[n] : 0.0f;
                    math::Float2 u0 {}, u1 {}, ru0 {}, ru1 {};
                    hiirF2.Upsample(math::Float2::Of(lane0, clean), u0, u1);
                    const math::Float2 y = hiirF2.Downsample(u0, u1);
                    refF2.Upsample(math::Float2::Of(0.0f, clean), ru0, ru1);
                    const math::Float2 ry = refF2.Downsample(ru0, ru1);
                    CHECK(std::isfinite(y[0]) && std::isfinite(y[1]));
                    CHECK(math::BitsOf(y[1]) == math::BitsOf(ry[1]));
                }
            }

            {
                // Double2: poison lane 0 while lane 1 runs clean sine; lane 1 must stay bit-exact!
                oversampling::Hiir19Halfband2x<math::Double2> hiirD2;
                oversampling::Hiir19Halfband2x<math::Double2> refD2;
                const double badSeq[] = {dNan, dInf, dInf, -dInf, 1.0e308};
                for (int n = 0; n < 128; ++n)
                {
                    const double clean = 0.25 * std::sin(0.17 * static_cast<double>(n));
                    const double lane0 = (n < 5) ? badSeq[n] : 0.0;
                    math::Double2 u0 {}, u1 {}, ru0 {}, ru1 {};
                    hiirD2.Upsample(math::Double2::Of(lane0, clean), u0, u1);
                    const math::Double2 y = hiirD2.Downsample(u0, u1);
                    refD2.Upsample(math::Double2::Of(0.0, clean), ru0, ru1);
                    const math::Double2 ry = refD2.Downsample(ru0, ru1);
                    CHECK(std::isfinite(y[0]) && std::isfinite(y[1]));
                    CHECK(math::BitsOf(y[1]) == math::BitsOf(ry[1]));
                }
            }

            {
                // Fast2Decimator2x & direct PolyphaseAllpass1 recovery from NaN / consecutive +-Inf.
                oversampling::Fast2Decimator2x f2;
                for (float bad : {fNan, fInf, fInf, -fInf, 3.0e38f})
                    CHECK(std::isfinite(f2.Decimate(bad, bad)));
                float f2Out = 1.0f;
                for (int n = 0; n < 64; ++n)
                    f2Out = f2.Decimate(0.0f, 0.0f);
                CHECK(std::isfinite(f2Out) && f2Out == 0.0f);

                oversampling::PolyphaseAllpass1<float> apF;
                apF.a = 0.5;
                (void)apF.Process(fNan);
                (void)apF.Process(fInf);
                (void)apF.Process(fInf);
                (void)apF.Process(-fInf);
                float apOutF = 1.0f;
                for (int n = 0; n < 16; ++n)
                    apOutF = apF.Process(0.0f);
                CHECK(std::isfinite(apOutF) && apOutF == 0.0f);

                oversampling::PolyphaseAllpass1<math::Double2> apD2;
                apD2.a = 0.5;
                (void)apD2.Process(math::Double2::Of(dNan, 0.25));
                (void)apD2.Process(math::Double2::Of(dInf, 0.25));
                (void)apD2.Process(math::Double2::Of(dInf, 0.25));
                math::Double2 apOutD2 = math::Double2::Splat(1.0);
                for (int n = 0; n < 16; ++n)
                    apOutD2 = apD2.Process(math::Double2::Of(0.0, 0.25));
                CHECK(std::isfinite(apOutD2[0]) && apOutD2[0] == 0.0 && std::isfinite(apOutD2[1]));
            }
        }
    }

    // W8 & W2: O(1) Reset() bit-exactness on RateIsland / RateBridge / WindowedSincResampler
    // and non-finite / out-of-range kernel guards on LinearPhaseHalfband / RateBridge.
    {
        const double dNan = std::numeric_limits<double>::quiet_NaN();
        const double dInf = std::numeric_limits<double>::infinity();

        // RateIsland<double> & RateIsland<Double2> (2x and 4x) Reset() bit-exact vs fresh.
        for (int factor : { 2, 4 })
        {
            const auto kernel = oversampling::RateIsland<double>::Kernel::PrepareFactor(factor, 9.0);
            oversampling::RateIsland<double> island;
            oversampling::RateIsland<double> fresh;
            island.Reset();
            fresh.Reset();

            // Dirty both rings heavily, then feed silence to enter zeroLocalOutputs_ skip, then Reset().
            for (int n = 0; n < 256; ++n)
                (void)island.Process(std::sin(0.2 * n), kernel, [](double x, int) noexcept { return x * 0.9; });
            for (int n = 0; n < 512; ++n)
                (void)island.Process(0.0, kernel, [](double x, int) noexcept { return x * 0.9; });

            island.Reset();
            for (int n = 0; n < 512; ++n)
            {
                const double x = (n < 16) ? 0.0 : (n == 16 ? 1.0 : 0.4 * std::sin(0.17 * n));
                const double yr = island.Process(x, kernel, [](double s, int) noexcept { return s; });
                const double yf = fresh.Process(x, kernel, [](double s, int) noexcept { return s; });
                CHECK(math::BitsOf(yr) == math::BitsOf(yf));
            }

            oversampling::RateIsland<math::Double2> island2;
            oversampling::RateIsland<math::Double2> fresh2;
            island2.Reset();
            fresh2.Reset();
            for (int n = 0; n < 256; ++n)
                (void)island2.Process(math::Double2::Of(std::sin(0.2 * n), std::cos(0.3 * n)),
                                      kernel, [](math::Double2 x, int) noexcept { return x; });
            island2.Reset();
            for (int n = 0; n < 384; ++n)
            {
                const math::Double2 x = (n == 0)
                    ? math::Double2::Of(1.0, -0.5)
                    : math::Double2::Of(0.3 * std::sin(0.11 * n), 0.3 * std::cos(0.15 * n));
                const math::Double2 yr = island2.Process(x, kernel, [](math::Double2 s, int) noexcept { return s; });
                const math::Double2 yf = fresh2.Process(x, kernel, [](math::Double2 s, int) noexcept { return s; });
                CHECK(math::BitsOf(yr[0]) == math::BitsOf(yf[0]));
                CHECK(math::BitsOf(yr[1]) == math::BitsOf(yf[1]));
            }

            // ContextRing & ContextualRateIsland<Ctrl, double/Double2, 48, 4> O(1) Reset() vs fresh.
            struct Ctx
            {
                double gain = 1.0;
            };
            oversampling::ContextRing<Ctx, 48> ctxRing, ctxFresh;
            for (int n = 0; n < 128; ++n)
            {
                ctxRing.Write({ 10.0 + n });
                ctxRing.AdvanceFrame();
            }
            ctxRing.Reset({ 0.5 });
            ctxFresh.Reset({ 0.5 });
            CHECK(ctxRing.Frames() == 0 && ctxFresh.Frames() == 0);
            for (int n = 0; n < 64; ++n)
            {
                ctxRing.Write({ 0.25 * n });
                ctxFresh.Write({ 0.25 * n });
                for (int ph = 0; ph < factor; ++ph)
                {
                    const auto a = ctxRing.IntervalFor(factor, ph);
                    const auto b = ctxFresh.IntervalFor(factor, ph);
                    CHECK(a.frame == b.frame && a.phase == b.phase);
                    CHECK(math::BitsOf(a.Interpolate(a.previous.gain, a.current.gain))
                          == math::BitsOf(b.Interpolate(b.previous.gain, b.current.gain)));
                }
                ctxRing.AdvanceFrame();
                ctxFresh.AdvanceFrame();
            }

            oversampling::ContextualRateIsland<Ctx, double, 48, 4> cIsl, cFresh;
            oversampling::ContextualRateIsland<Ctx, math::Double2, 48, 4> cIsl2, cFresh2;
            cIsl.Reset({ 1.0 });
            cFresh.Reset({ 1.0 });
            cIsl2.Reset({ 1.0 });
            cFresh2.Reset({ 1.0 });
            for (int n = 0; n < 128; ++n)
            {
                (void)cIsl.Process(0.5 * std::sin(0.2 * n), { 0.8 }, kernel,
                                   [](double s, const auto& iv) noexcept { return s * iv.Interpolate(iv.previous.gain, iv.current.gain); });
                (void)cIsl2.Process(math::Double2::Of(0.5 * std::sin(0.2 * n), -0.4 * std::cos(0.3 * n)), { 0.8 }, kernel,
                                    [](math::Double2 s, const auto& iv) noexcept { return s * iv.Interpolate(iv.previous.gain, iv.current.gain); });
            }
            cIsl.Reset({ 1.0 });
            cIsl2.Reset({ 1.0 });
            for (int n = 0; n < 192; ++n)
            {
                const Ctx ctx { 0.5 + 0.01 * n };
                const double x = (n == 0) ? 1.0 : 0.3 * std::sin(0.15 * n);
                const double yA = cIsl.Process(x, ctx, kernel,
                    [](double s, const auto& iv) noexcept { return s * iv.Interpolate(iv.previous.gain, iv.current.gain); });
                const double yB = cFresh.Process(x, ctx, kernel,
                    [](double s, const auto& iv) noexcept { return s * iv.Interpolate(iv.previous.gain, iv.current.gain); });
                CHECK(math::BitsOf(yA) == math::BitsOf(yB));

                const math::Double2 x2 = math::Double2::Of(x, -0.5 * x);
                const math::Double2 y2A = cIsl2.Process(x2, ctx, kernel,
                    [](math::Double2 s, const auto& iv) noexcept { return s * iv.Interpolate(iv.previous.gain, iv.current.gain); });
                const math::Double2 y2B = cFresh2.Process(x2, ctx, kernel,
                    [](math::Double2 s, const auto& iv) noexcept { return s * iv.Interpolate(iv.previous.gain, iv.current.gain); });
                CHECK(math::BitsOf(y2A[0]) == math::BitsOf(y2B[0]));
                CHECK(math::BitsOf(y2A[1]) == math::BitsOf(y2B[1]));
            }
        }

        // RateBridge O(1) Reset() bit-exact vs fresh + NaN passbandMaxHz guard.
        {
            auto bridge = std::make_unique<oversampling::RateBridge<48000, 2>>();
            auto fresh = std::make_unique<oversampling::RateBridge<48000, 2>>();
            bridge->Prepare(44100.0, dNan);
            bridge->Prepare(44100.0);
            fresh->Prepare(44100.0);

            std::array<float, 128> inL {}, inR {}, outAL {}, outAR {}, outBL {}, outBR {};
            for (std::size_t i = 0; i < 128; ++i)
            {
                inL[i] = std::sin(0.13f * static_cast<float>(i));
                inR[i] = std::cos(0.19f * static_cast<float>(i));
            }
            const float* inPtrs[2] { inL.data(), inR.data() };
            float* outAPtrs[2] { outAL.data(), outAR.data() };
            float* outBPtrs[2] { outBL.data(), outBR.data() };
            auto passthrough = [](const float* const* in, float* const* out, int n) noexcept {
                for (int i = 0; i < n; ++i)
                {
                    out[0][i] = in[0][i];
                    out[1][i] = in[1][i];
                }
            };
            for (int b = 0; b < 8; ++b)
                bridge->Render(inPtrs, outAPtrs, 2, 128, passthrough);

            bridge->Reset();
            for (int b = 0; b < 4; ++b)
            {
                bridge->Render(inPtrs, outAPtrs, 2, 128, passthrough);
                fresh->Render(inPtrs, outBPtrs, 2, 128, passthrough);
                for (std::size_t i = 0; i < 128; ++i)
                {
                    CHECK(math::BitsOf(outAL[i]) == math::BitsOf(outBL[i]));
                    CHECK(math::BitsOf(outAR[i]) == math::BitsOf(outBR[i]));
                }
            }
        }

        // WindowedSincResampler (rational + interpolated) O(1) Reset() bit-exact vs fresh.
        for (double hostRate : { 44100.0, 44101.0 })
        {
            auto res = std::make_unique<oversampling::WindowedSincResampler<64, 256>>();
            auto fresh = std::make_unique<oversampling::WindowedSincResampler<64, 256>>();
            res->Prepare(48000.0, hostRate);
            fresh->Prepare(48000.0, hostRate);

            int tick = 0;
            for (int n = 0; n < 512; ++n)
            {
                float l = 0.0f, r = 0.0f;
                res->Process([&](double& dl, double& dr) noexcept {
                    dl = std::sin(0.11 * tick);
                    dr = std::cos(0.17 * tick);
                    ++tick;
                }, l, r);
            }
            res->Reset();
            int tA = 0, tB = 0;
            for (int n = 0; n < 256; ++n)
            {
                float lA = 0.0f, rA = 0.0f, lB = 0.0f, rB = 0.0f;
                res->Process([&](double& dl, double& dr) noexcept {
                    dl = std::sin(0.09 * tA);
                    dr = std::cos(0.13 * tA);
                    ++tA;
                }, lA, rA);
                fresh->Process([&](double& dl, double& dr) noexcept {
                    dl = std::sin(0.09 * tB);
                    dr = std::cos(0.13 * tB);
                    ++tB;
                }, lB, rB);
                CHECK(math::BitsOf(lA) == math::BitsOf(lB));
                CHECK(math::BitsOf(rA) == math::BitsOf(rB));
            }
        }

        // W2: LinearPhaseHalfband KaiserHalfbandKernel & IntegerFactorDecimator non-finite/huge beta guards.
        {
            oversampling::KaiserHalfbandKernel<6> k;
            for (double badBeta : { dNan, -5.0, 1000.0, dInf })
            {
                k.Design(badBeta);
                for (double tap : k.taps)
                    CHECK(std::isfinite(tap));
            }
            oversampling::IntegerFactorDecimator<16, 4, double, 1> dec;
            const double in4[4] { 1.0, 0.5, 0.25, 0.0 };
            for (double badBeta : { dNan, -5.0, 1000.0, dInf })
            {
                dec.Prepare(4, 16, badBeta, dNan);
                const double y = dec.Decimate(in4);
                CHECK(std::isfinite(y));
                dec.PrepareSymmetric(4, 8, badBeta, dNan);
                dec.Push(1.0);
                CHECK(std::isfinite(dec.Output()));
            }
        }
    }

    // BinomialDecimator2x & BinomialDecimatorChain: exact |H(w)| = cos^(Taps-1)(w/2),
    // zero passband ripple, exact group delay, Double2/Float4 parity, 8x chain parity,
    // O(1) Reset() bit parity, and NaN/Inf recovery.
    {
        static_assert(alignof(oversampling::BinomialDecimator2x<float, 4>) <= 8);
        static_assert(alignof(oversampling::BinomialDecimator2x<double, 5>) <= 8);
        static_assert(alignof(oversampling::BinomialDecimator2x<math::Double2, 4>) <= 8);
        static_assert(alignof(oversampling::BinomialDecimator2x<math::Float4, 4>) <= 8);
        static_assert(alignof(oversampling::BinomialDecimatorChain<double, 3, 4>) <= 8);

        auto measureBinomialGain = [](auto& dec, double normFreq) {
            using DecimatorType = std::decay_t<decltype(dec)>;
            DecimatorType decCos, decSin;
            const int settle = 32;
            const double w = 2.0 * kPi * normFreq;
            double magSum = 0.0;
            const int measure = 64;
            for (int m = 0; m < settle + measure; ++m)
            {
                const int i0 = 2 * m;
                const int i1 = i0 + 1;
                const double yc = decCos.Process(std::cos(w * i0), std::cos(w * i1));
                const double ys = decSin.Process(std::sin(w * i0), std::sin(w * i1));
                if (m >= settle)
                    magSum += std::sqrt(yc * yc + ys * ys);
            }
            return magSum / static_cast<double>(measure);
        };

        auto checkTaps = [&](auto tag) {
            constexpr std::size_t kTaps = decltype(tag)::value;
            oversampling::BinomialDecimator2x<double, kTaps> dec;
            CHECK(std::abs(dec.GroupDelayInputSamples() - 0.5 * static_cast<double>(kTaps - 1u)) < 1e-12);

            double prevGain = 2.0;
            for (double normFreq : { 0.0, 0.125, 0.25, 0.40 })
            {
                const double g = measureBinomialGain(dec, normFreq);
                const double expected = std::pow(std::cos(kPi * normFreq), static_cast<double>(kTaps - 1u));
                CHECK(std::abs(g - expected) < 1e-9);
                CHECK(g <= prevGain + 1e-12);
                prevGain = g;
            }
        };

        checkTaps(std::integral_constant<std::size_t, 2>{});
        checkTaps(std::integral_constant<std::size_t, 3>{});
        checkTaps(std::integral_constant<std::size_t, 4>{});
        checkTaps(std::integral_constant<std::size_t, 5>{});

        // Double2 & Float4 parity against scalar double/float
        {
            oversampling::BinomialDecimator2x<double, 4> d0, d1;
            oversampling::BinomialDecimator2x<math::Double2, 4> d2;
            oversampling::BinomialDecimator2x<float, 5> f0, f1, f2, f3;
            oversampling::BinomialDecimator2x<math::Float4, 5> f4;

            for (int m = 0; m < 64; ++m)
            {
                const double a0 = std::sin(0.19 * m);
                const double a1 = std::sin(0.19 * m + 0.095);
                const double b0 = std::cos(0.31 * m);
                const double b1 = std::cos(0.31 * m + 0.155);
                const math::Double2 vd = d2.Process(math::Double2::Of(a0, b0), math::Double2::Of(a1, b1));
                CHECK(std::abs(vd.v[0] - d0.Process(a0, a1)) < 1e-14);
                CHECK(std::abs(vd.v[1] - d1.Process(b0, b1)) < 1e-14);

                const float c0 = static_cast<float>(a0), c1 = static_cast<float>(a1);
                const float e0 = static_cast<float>(b0), e1 = static_cast<float>(b1);
                const float g0 = static_cast<float>(0.5 * a0), g1 = static_cast<float>(0.5 * a1);
                const float h0 = static_cast<float>(0.25 * b0), h1 = static_cast<float>(0.25 * b1);
                const math::Float4 vf = f4.Process(math::Float4::Of(c0, e0, g0, h0), math::Float4::Of(c1, e1, g1, h1));
                CHECK(std::abs(vf.v[0] - f0.Process(c0, c1)) < 1e-6f);
                CHECK(std::abs(vf.v[1] - f1.Process(e0, e1)) < 1e-6f);
                CHECK(std::abs(vf.v[2] - f2.Process(g0, g1)) < 1e-6f);
                CHECK(std::abs(vf.v[3] - f3.Process(h0, h1)) < 1e-6f);
            }
        }

        // 8x chain parity with 3 manual cascaded 2x stages + total group delay + Reset + NaN recovery
        {
            oversampling::BinomialDecimatorChain<double, 3, 4> chain;
            oversampling::BinomialDecimator2x<double, 4> s0, s1, s2;
            CHECK(chain.DecimationFactor() == 8u);
            CHECK(std::abs(chain.GroupDelayInputSamples() - 1.5 * 7.0) < 1e-12);

            constexpr int kOutFrames = 32;
            std::vector<double> in(static_cast<std::size_t>(kOutFrames) * 8u);
            std::vector<double> out(kOutFrames, 0.0);
            for (std::size_t i = 0; i < in.size(); ++i)
                in[i] = std::sin(0.073 * static_cast<double>(i));

            chain.ProcessBlock(in.data(), out.data(), kOutFrames);
            for (int f = 0; f < kOutFrames; ++f)
            {
                double st0[4];
                for (int k = 0; k < 4; ++k)
                    st0[k] = s0.Process(in[static_cast<std::size_t>(f * 8 + 2 * k)],
                                        in[static_cast<std::size_t>(f * 8 + 2 * k + 1)]);
                const double st1a = s1.Process(st0[0], st0[1]);
                const double st1b = s1.Process(st0[2], st0[3]);
                const double ref = s2.Process(st1a, st1b);
                CHECK(math::BitsOf(out[static_cast<std::size_t>(f)]) == math::BitsOf(ref));
            }

            // NaN / Inf poisoning + Reset() parity
            double poison[8] = {
                std::numeric_limits<double>::quiet_NaN(),
                std::numeric_limits<double>::infinity(),
                -std::numeric_limits<double>::infinity(),
                1e305, 0.5, -0.5, 0.25, -0.25
            };
            const double yPoison = chain.ProcessSample(poison);
            CHECK(std::isfinite(yPoison));
            double zero8[8]{};
            for (int k = 0; k < 8; ++k)
                CHECK(std::isfinite(chain.ProcessSample(zero8)));

            chain.Reset();
            oversampling::BinomialDecimatorChain<double, 3, 4> fresh;
            std::vector<double> outA(kOutFrames, 0.0), outB(kOutFrames, 0.0);
            chain.ProcessBlock(in.data(), outA.data(), kOutFrames);
            fresh.ProcessBlock(in.data(), outB.data(), kOutFrames);
            for (int f = 0; f < kOutFrames; ++f)
                CHECK(math::BitsOf(outA[static_cast<std::size_t>(f)]) == math::BitsOf(outB[static_cast<std::size_t>(f)]));
        }
    }

    return protocodus::dsp::testing::Finish("ProtocodusDSP.Oversampling");
}
