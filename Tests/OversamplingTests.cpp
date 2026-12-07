// ProtocodusDSP.Oversampling: independent mathematical checks for IIR polyphase
// half-bands (Elliptic12, Hiir19, Fast2, PolyphaseDecimator, Adaptive),
// linear-phase FIR half-bands (Kaiser, Remez 8x, StereoFirOversampler 0/31/37
// latency + ProcessDualIn), and RateBridge (128-bit IEEE-754 grid, 64-tap
// Float4 scatter/gather, and zero-vector WindowedSincResampler).

#include "Check.h"

#include "ProtocodusDSP/Oversampling/LinearPhaseHalfband.h"
#include "ProtocodusDSP/Oversampling/PolyphaseHalfband.h"
#include "ProtocodusDSP/Oversampling/RateBridge.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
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

void CheckAlignment()
{
    static_assert(alignof(oversampling::Fast2Halfband2x<float>) <= 8, "alignment > 8");
    static_assert(alignof(oversampling::Elliptic12Halfband2x<double>) <= 8, "alignment > 8");
    static_assert(alignof(oversampling::Hiir19Halfband2x<math::Double2>) <= 8, "alignment > 8");
    static_assert(alignof(oversampling::PolyphaseDecimator<float, 4>) <= 8, "alignment > 8");
    static_assert(alignof(oversampling::AdaptivePolyphaseOversampler<double>) <= 8, "alignment > 8");
    static_assert(alignof(oversampling::KaiserHalfband2x<6>) <= 8, "alignment > 8");
    static_assert(alignof(oversampling::KaiserHalfband2xN<32, float, 3>) <= 8, "alignment > 8");
    static_assert(alignof(oversampling::IntegerFactorDecimator<32, 8, float, 2>) <= 8, "alignment > 8");
    static_assert(alignof(oversampling::LinearPhaseDownsampler8x<math::Double2>) <= 8, "alignment > 8");
    static_assert(alignof(oversampling::LinearPhaseOversampler8x<math::Double2>) <= 8, "alignment > 8");
    static_assert(alignof(oversampling::StereoFirOversampler) <= 8, "alignment > 8");
    static_assert(alignof(oversampling::RateBridge<2>) <= 8, "alignment > 8");
    static_assert(alignof(oversampling::WindowedSincResampler<64, 256>) <= 8, "alignment > 8");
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

    // StereoFirOversampler: exact 0/31/37 impulse delay, passband/stopband, ProcessDualIn, block parity.
    {
        auto os = std::make_unique<oversampling::StereoFirOversampler>();
        for (int factor : { 1, 2, 4 })
        {
            os->Reset();
            const int expectedDelay = oversampling::StereoFirOversampler::LatencySamples(factor);
            CHECK((factor == 1 && expectedDelay == 0)
                  || (factor == 2 && expectedDelay == 31)
                  || (factor == 4 && expectedDelay == 37));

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

            // Passband unity at 0.25 * fs.
            os->Reset();
            const double passDb = MeasureSineGainDb(0.25, 128, 256, [&](double x) {
                return os->Process(math::Double2::Splat(x), factor, [](math::Double2 s) { return s; })[0];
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

        // Block upsample/downsample matches sample-by-sample Process bit-for-bit.
        for (int factor : { 2, 4 })
        {
            auto osSample = std::make_unique<oversampling::StereoFirOversampler>();
            auto osBlock = std::make_unique<oversampling::StereoFirOversampler>();
            constexpr int kFrames = 32;
            std::array<math::Double2, kFrames> in {};
            std::array<math::Double2, kFrames * 4> up {};
            std::array<math::Double2, kFrames> outBlock {};
            for (int i = 0; i < kFrames; ++i)
                in[static_cast<std::size_t>(i)] = math::Double2::Of(std::sin(0.13 * i), std::cos(0.27 * i));

            osBlock->UpsampleBlock(in.data(), up.data(), kFrames, factor);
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

    // RateBridge<2, 48000, 64>: direct passthrough + 44.1k/96k/192k passband fidelity.
    {
        auto bridge = std::make_unique<oversampling::RateBridge<2, 48000U, 64>>();
        bridge->Prepare(48000.0);
        CHECK(bridge->Direct() && bridge->LatencySamples() == 0);

        for (double hostRate : { 44100.0, 96000.0, 192000.0 })
        {
            bridge->Prepare(hostRate);
            CHECK(!bridge->Direct() && bridge->LatencySamples() > 0);
            constexpr int kFrames = 2048;
            std::vector<float> inL(kFrames), inR(kFrames), outL(kFrames), outR(kFrames);
            const double fHz = 1000.0;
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
        CHECK(dec3->LatencySamples() == 32);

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
}

} // namespace

int main()
{
    CheckAlignment();
    CheckPolyphaseHalfband();
    CheckLinearPhaseHalfband();
    CheckRateBridgeAndResampler();
    CheckGeneralKaiserDecimators();
    return protocodus::dsp::testing::Finish("ProtocodusDSP.Oversampling");
}
