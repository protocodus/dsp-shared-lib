// ProtocodusDSP.Effects: independent mathematical verification for
// Effects/BbdLine.h (BbdBucketNoise Thornber 1974 variance & autocorrelation,
// BbdAsymmetricTransfer, BbdLine<N> exact delay, clock-tracking CTI bandwidth,
// PolyBlep4 alias suppression, Retime) and Effects/ModDelay.h (PackDelay16/
// UnpackDelay16 dynamic range & monotonicity, StereoModDelay, PingPongDelay).

#include "Check.h"

#include "ProtocodusDSP/Effects/BbdLine.h"
#include "ProtocodusDSP/Effects/ModDelay.h"
#include "ProtocodusDSP/Math/Random.h"

#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <memory>
#include <vector>

using namespace protocodus::dsp;

namespace {

constexpr double kPi = 3.14159265358979323846;

void CheckAlignment()
{
    static_assert(alignof(effects::BbdBucketNoise::Coefficients) <= 8, "BbdBucketNoise alignment > 8");
    static_assert(alignof(effects::BbdAsymmetricTransfer) <= 8, "BbdAsymmetricTransfer alignment > 8");
    static_assert(alignof(effects::BbdLine<256>) <= 8, "BbdLine alignment > 8");
    static_assert(alignof(effects::CompandedDelayRing<64, std::uint16_t>) <= 8, "CompandedDelayRing alignment > 8");
    static_assert(alignof(effects::StereoModDelay<1024>) <= 8, "StereoModDelay alignment > 8");
    static_assert(alignof(effects::PingPongDelay<1024, std::uint16_t>) <= 8, "PingPongDelay alignment > 8");
}

void CheckBbdBucketNoise()
{
    // Exact Thornber (1974) variance = 1 and lag-1 autocorrelation = -eta / 2.
    for (double r : { 0.0, 0.4, 1.0 })
    {
        for (double c : { 0.5, 1.0 })
        {
            const auto coeffs = effects::BbdBucketNoise::Design(r, c);
            const double expectedEta = (2.0 * r * c) / (1.0 + c * c);
            CHECK(std::fabs(coeffs.eta - expectedEta) < 1.0e-14);

            math::Random rngS(0x1111222233334444ull);
            math::Random rngT(0x5555666677778888ull);
            constexpr int kN = 60000;
            double prevT = 0.0;
            double prevX = 0.0;
            double sumSq = 0.0;
            double sumLag1 = 0.0;
            for (int i = 0; i < kN; ++i)
            {
                const double s = rngS.Gaussian();
                const double t = rngT.Gaussian();
                const double x = effects::BbdBucketNoise::Step(s, t, prevT, coeffs);
                prevT = t;
                if (i >= 10)
                {
                    sumSq += x * x;
                    sumLag1 += x * prevX;
                }
                prevX = x;
            }
            const double var = sumSq / (kN - 10);
            const double lag1 = sumLag1 / (kN - 10);
            CHECK(std::fabs(var - 1.0) < 0.04);
            CHECK(std::fabs(lag1 - (-0.5 * expectedEta)) < 0.03);

            // Normalize scales variance by 1 / (1 - eta * m).
            auto normC = coeffs;
            effects::BbdBucketNoise::Normalize(normC, 0.4);
            const double expectedScale = 1.0 / std::sqrt(1.0 - expectedEta * 0.4);
            CHECK(std::fabs(normC.aWeightedScale - expectedScale) < 1.0e-14);
        }
    }
}

void CheckBbdTransferAndLine()
{
    // 1. Pluggable static MOSFET transfer curve.
    {
        effects::BbdAsymmetricTransfer sym {};
        effects::BbdAsymmetricTransfer asym { 1.1246614, 0.240, 0.300, 10.3 };
        CHECK(sym(0.0) == 0.0 && asym(0.0) == 0.0);
        // Unit tangent at origin.
        CHECK(std::fabs(sym(1.0e-5) / 1.0e-5 - 1.0) < 1.0e-6);
        CHECK(std::fabs(asym(1.0e-5) / 1.0e-5 - 1.0) < 1.0e-4);
        // Strict monotonicity and +/-level rail asymptote.
        double prevS = -10.0, prevA = -10.0;
        for (int i = -100; i <= 100; ++i)
        {
            const double x = 0.05 * i;
            const double ys = sym(x);
            const double ya = asym(x);
            CHECK(ys > prevS && ya > prevA);
            prevS = ys;
            prevA = ya;
        }
        CHECK(std::fabs(sym(1.0e6) - sym.level) < 1.0e-9);
        CHECK(std::fabs(sym(-1.0e6) + sym.level) < 1.0e-9);
        CHECK(std::fabs(asym(1.0e6) - asym.level) < 1.0e-9);
        CHECK(std::fabs(asym(-1.0e6) + asym.level) < 1.0e-9);
        // Odd symmetry vs asymmetric H2 breaking.
        CHECK(std::fabs(sym(0.7) + sym(-0.7)) < 1.0e-14);
        CHECK(std::fabs(asym(0.7) + asym(-0.7)) > 1.0e-3);
        // Closed-form reference check for overdriven |u| > 1 branch.
        for (double x : { -8.0, -2.5, -1.2, 1.2, 2.5, 8.0 })
        {
            const double u = x / asym.level;
            const double inv = 1.0 / std::fabs(u);
            const double sgn = u < 0.0 ? -1.0 : 1.0;
            const double term = 1.0
                + asym.linear * sgn * std::pow(inv, asym.exponent - 1.0)
                + asym.quadratic * std::pow(inv, asym.exponent - 2.0)
                + std::pow(inv, asym.exponent);
            const double ref = std::copysign(asym.level / std::pow(term, 1.0 / asym.exponent), x);
            CHECK(std::fabs(asym(x) - ref) < 1.0e-13);
        }

        // Tail continuity across |u| == 1 boundary, wide-range monotonicity, and extreme/non-finite bounds.
        for (const auto& curve : { sym, asym })
        {
            for (double sign : { -1.0, 1.0 })
            {
                const double boundary = sign * curve.level;
                const double yAt = curve(boundary);
                const double yBelow = curve(boundary * (1.0 - 1.0e-12));
                const double yAbove = curve(boundary * (1.0 + 1.0e-12));
                CHECK(std::fabs(yAt - yBelow) < 1.0e-10);
                CHECK(std::fabs(yAbove - yAt) < 1.0e-10);
            }
            double prevWide = -curve.level - 1.0;
            for (double x : { -1.0e6, -100.0, -10.0, -curve.level - 0.1, -curve.level, -curve.level + 0.1,
                              -1.0, 0.0, 1.0, curve.level - 0.1, curve.level, curve.level + 0.1, 10.0, 100.0, 1.0e6 })
            {
                const double y = curve(x);
                CHECK(std::isfinite(y) && std::fabs(y) <= curve.level + 1.0e-15);
                CHECK(y >= prevWide);
                prevWide = y;
            }
            for (double ext : { -1.0e300, -1.0e100, -1.0e20, 1.0e20, 1.0e100, 1.0e300 })
            {
                const double y = curve(ext);
                CHECK(std::isfinite(y));
                CHECK(std::fabs(std::fabs(y) - curve.level) < 1.0e-12);
                CHECK((ext > 0.0 ? y > 0.0 : y < 0.0));
            }
            CHECK(curve(std::numeric_limits<double>::quiet_NaN()) == 0.0);
            CHECK(curve(std::numeric_limits<double>::infinity()) == 0.0);
            CHECK(curve(-std::numeric_limits<double>::infinity()) == 0.0);
        }
    }

    // 2. Exact centre delay of 256-stage BBD (128 pairs): delay = 128 / f_CP = 192.0 samples.
    //    Use a short localized Gaussian burst so delay = 0 or 384 cannot falsely pass!
    {
        effects::BbdLine<256> bbd;
        bbd.Reset();
        const double fs = 48000.0;
        const double fcp = 32000.0; // exact delay = 128 / 32000 = 4.0 ms = 192.0 samples
        double num = 0.0, den = 0.0;
        for (int n = 0; n < 512; ++n)
        {
            const double d = static_cast<double>(n - 40) / 8.0;
            const double x = std::exp(-0.5 * d * d);
            const double y = bbd.Process(x, fcp, fs, 0.0, true);
            num += static_cast<double>(n) * y * y;
            den += y * y;
        }
        const double centroid = num / den;
        CHECK(std::fabs((centroid - 40.0) - 192.0) < 0.75);
    }

    // 2b. Small-Stages BBD (N = 16, default MaxBlepEvents = 7 < 8) never overruns cell ring.
    {
        effects::BbdLine<16> smallBbd;
        static_assert(effects::BbdLine<16>::kMaxBlepEvents == 7, "MaxBlepEvents auto-bounded < kCellPairs");
        smallBbd.Reset();
        for (int n = 0; n < 256; ++n)
        {
            const double x = 0.5 * std::sin(2.0 * kPi * 1000.0 * n / 44100.0);
            const double y = smallBbd.Process(x, 200000.0, 44100.0, 0.0, true);
            CHECK(std::isfinite(y) && std::fabs(y) < 1.0);
        }
    }

    // 3. Clock-tracking aggregate CTI pole (MN3009 anchor: -3.00 dB at 0.3 * f_CP).
    {
        effects::BbdLine<256> bbd;
        bbd.transferSmear = effects::BbdLine<256>::kMn3009TransferSmear;
        const double fs = 160000.0;
        const double fcp = 40000.0;
        auto measureDb = [&](double freqHz) {
            bbd.Reset();
            const int settle = 2400;
            const int meas = 3200; // exact integer cycles for 1 kHz & 12 kHz at 160 kHz
            double re = 0.0, im = 0.0;
            for (int n = 0; n < settle + meas; ++n)
            {
                const double ph = 2.0 * kPi * freqHz * n / fs;
                const double y = bbd.Process(std::sin(ph), fcp, fs, 0.0, true);
                if (n >= settle)
                {
                    re += y * std::cos(ph);
                    im += y * std::sin(ph);
                }
            }
            return 20.0 * std::log10(std::fmax(1.0e-12, std::hypot(re, im) / (0.5 * meas)));
        };
        const double db1k = measureDb(1000.0);
        const double db12k = measureDb(12000.0);
        CHECK(std::fabs((db12k - db1k) - (-2.972)) < 0.15);
    }

    // 4. PolyBlep4 suppresses out-of-band staircase clock aliasing vs raw ZOH held output.
    {
        effects::BbdLine<256> bbdRaw, bbdBlep;
        bbdRaw.Reset();
        bbdBlep.Reset();
        const double fs = 48000.0;
        const double fcp = 31337.0; // incommensurate clock
        const double fTone = 3000.0;
        constexpr int kSettle = 1024;
        constexpr int kN = 1024;
        double errRawSq = 0.0, errBlepSq = 0.0;
        // Measure energy at the folded host-rate alias of the staircase image (fcp - fTone = 28337 -> folds to 19663 Hz).
        const double fAlias = fs - (fcp - fTone);
        double rawRe = 0.0, rawIm = 0.0, blepRe = 0.0, blepIm = 0.0;
        for (int n = 0; n < kSettle + kN; ++n)
        {
            const double x = std::sin(2.0 * kPi * fTone * n / fs);
            const double yRaw = bbdRaw.Process(x, fcp, fs, 0.0, false);
            const double yBlep = bbdBlep.Process(x, fcp, fs, 0.0, true);
            if (n >= kSettle)
            {
                const double w = 2.0 * kPi * fAlias * n / fs;
                rawRe += yRaw * std::cos(w);
                rawIm += yRaw * std::sin(w);
                blepRe += yBlep * std::cos(w);
                blepIm += yBlep * std::sin(w);
                errRawSq += yRaw * yRaw;
                errBlepSq += yBlep * yBlep;
            }
        }
        const double aliasRaw = std::hypot(rawRe, rawIm);
        const double aliasBlep = std::hypot(blepRe, blepIm);
        CHECK(errRawSq > 100.0 && errBlepSq > 100.0);
        CHECK(aliasBlep < 0.25 * aliasRaw);
    }

    // 5. Bucket noise determinism: Reset(seed) reproduces after use, different seeds differ,
    //    and Retime() preserves stored bucket charge across a rate change.
    {
        effects::BbdLine<64> a, b;
        a.bucketNoise = effects::BbdBucketNoise::Design(0.7, 0.85);
        b.bucketNoise = a.bucketNoise;
        a.Reset(0xCAFEBABEu);
        b.Reset(0x13579BDFu);
        effects::BbdAsymmetricTransfer xfer { 1.1246614, 0.24, 0.30, 10.3 };
        std::vector<double> firstRun(256);
        double seedDiff = 0.0;
        for (int n = 0; n < 256; ++n)
        {
            const double x = 0.3 * std::sin(0.17 * n);
            firstRun[static_cast<std::size_t>(n)] = a.Process(x, 30000.0, 48000.0, 1.0e-3, true, xfer);
            const double yb = b.Process(x, 30000.0, 48000.0, 1.0e-3, true, xfer);
            seedDiff = std::fmax(seedDiff, std::fabs(firstRun[static_cast<std::size_t>(n)] - yb));
        }
        CHECK(seedDiff > 1.0e-4);
        // Resetting `a` after use reproduces firstRun bit-for-bit.
        a.Reset(0xCAFEBABEu);
        for (int n = 0; n < 256; ++n)
        {
            const double x = 0.3 * std::sin(0.17 * n);
            CHECK(a.Process(x, 30000.0, 48000.0, 1.0e-3, true, xfer) == firstRun[static_cast<std::size_t>(n)]);
        }
        // Retime preserves stored DC charge across 48 kHz -> 96 kHz.
        effects::BbdLine<64> rt;
        rt.Reset();
        for (int n = 0; n < 200; ++n)
            (void)rt.Process(0.5, 32000.0, 48000.0, 0.0, true);
        rt.Retime();
        const double afterRetime = rt.Process(0.5, 32000.0, 96000.0, 0.0, true);
        CHECK(std::fabs(afterRetime - 0.5) < 0.05);
    }
}

void CheckPackDelay16AndModDelay()
{
    // 1. PackDelay16 / UnpackDelay16: exact zero, monotonicity, small-signal & full-scale SNR.
    CHECK(effects::PackDelay16(0) == 0u);
    CHECK(effects::UnpackDelay16(0u) == 0);
    std::int32_t prevUnpacked = std::numeric_limits<std::int32_t>::min();
    double maxSmallErr = 0.0;
    double maxFullErr = 0.0;
    for (std::int32_t v = effects::kDelayQ23Min; v <= effects::kDelayQ23Max; v += 1023)
    {
        const std::uint16_t packed = effects::PackDelay16(v);
        const std::int32_t unpacked = effects::UnpackDelay16(packed);
        CHECK(unpacked >= prevUnpacked);
        prevUnpacked = unpacked;
        const double err = std::fabs(static_cast<double>(unpacked - v)) / static_cast<double>(effects::kDelayQ23One);
        if (std::abs(v) < 131072)
            maxSmallErr = std::fmax(maxSmallErr, err);
        maxFullErr = std::fmax(maxFullErr, err);
    }
    CHECK(maxSmallErr <= 16.0 / static_cast<double>(effects::kDelayQ23One));  // <= 2^-19
    CHECK(maxFullErr <= 1024.0 / static_cast<double>(effects::kDelayQ23One)); // <= 2^-13

    // 2. StereoModDelay (both float and 16-bit companded storage): anti-phase stereo decorrelation,
    //    click-free fade reset, and AdvanceIdlePhase equivalence.
    {
        auto modF = std::make_unique<effects::StereoModDelay<4096, float>>();
        auto mod16 = std::make_unique<effects::StereoModDelay<4096, std::uint16_t>>();
        modF->Prepare(48000.0);
        mod16->Prepare(48000.0);
        effects::StereoModDelay<4096, float>::Settings sF {};
        sF.baseDelayMs = 8.0;
        sF.modDepthMs = 4.0;
        sF.rateHz = 1.2;
        sF.feedback = 0.35;
        sF.level = 0.8;
        modF->Configure(sF);
        modF->Snap();

        effects::StereoModDelay<4096, std::uint16_t>::Settings s16 {};
        s16.baseDelayMs = 8.0;
        s16.modDepthMs = 4.0;
        s16.rateHz = 1.2;
        s16.feedback = 0.35;
        s16.level = 0.8;
        mod16->Configure(s16);
        mod16->Snap();

        double stereoDiffSq = 0.0;
        double codecDiffSq = 0.0;
        double sigSq = 0.0;
        for (int n = 0; n < 4096; ++n)
        {
            const double x = 0.5 * std::sin(2.0 * kPi * 440.0 * n / 48000.0);
            const math::Double2 yF = modF->ProcessWet(math::Double2::Splat(x));
            const math::Double2 y16 = mod16->ProcessWet(math::Double2::Splat(x));
            CHECK(std::isfinite(yF[0]) && std::isfinite(yF[1]));
            CHECK(std::isfinite(y16[0]) && std::isfinite(y16[1]));
            if (n >= 1024)
            {
                const double dLR = yF[0] - yF[1];
                stereoDiffSq += dLR * dLR;
                const double dc0 = yF[0] - y16[0];
                const double dc1 = yF[1] - y16[1];
                codecDiffSq += dc0 * dc0 + dc1 * dc1;
                sigSq += yF[0] * yF[0] + yF[1] * yF[1];
            }
        }
        CHECK(stereoDiffSq > 1.0);                  // genuine stereo width from anti-phase LFO
        CHECK(codecDiffSq / sigSq < 1.0e-5);        // > 50 dB fidelity on 16-bit companded RAM

        // Click-free mode-switch fade reset on a steady 300 Hz tone (natural slope ~0.025/sample;
        // an un-faded buffer clear would jump by >0.35).
        double prevL = 0.0;
        for (int n = 0; n < 1024; ++n)
        {
            const double x = 0.3 * std::sin(2.0 * kPi * 300.0 * n / 48000.0);
            prevL = modF->ProcessWet(math::Double2::Splat(x))[0];
        }
        sF.baseDelayMs = 15.0;
        modF->Configure(sF, true);
        double maxJump = 0.0;
        for (int n = 1024; n < 2048; ++n)
        {
            const double x = 0.3 * std::sin(2.0 * kPi * 300.0 * n / 48000.0);
            const math::Double2 y = modF->ProcessWet(math::Double2::Splat(x));
            maxJump = std::fmax(maxJump, std::fabs(y[0] - prevL));
            prevL = y[0];
        }
        CHECK(maxJump < 0.06);
    }

    // 3. PingPongDelay: exact half-tap / full-tap echo timing, routing modes, and slew-limited glide.
    {
        auto pp = std::make_unique<effects::PingPongDelay<8192, std::uint16_t>>();
        pp->Prepare(48000.0);
        // Delay = 1000 samples (half tap = 500 samples).
        pp->Configure(effects::PingPongDelay<8192, std::uint16_t>::Routing::PingPongLR,
                      1000.0 / 48000.0, 0.5, 1.0, 18000.0);
        pp->Snap();

        int peakL = -1, peakR = -1;
        double maxL = 0.0, maxR = 0.0;
        for (int n = 0; n < 1500; ++n)
        {
            const math::Double2 in = (n == 0) ? math::Double2::Splat(0.8) : math::Double2::Splat(0.0);
            const math::Double2 y = pp->ProcessWet(in);
            if (y[0] > maxL) { maxL = y[0]; peakL = n; }
            if (y[1] > maxR) { maxR = y[1]; peakR = n; }
        }
        // PingPongLR: Left receives half-tap (~500 samples), Right receives full-tap (~1000 samples).
        CHECK(peakL >= 499 && peakL <= 503);
        CHECK(peakR >= 999 && peakR <= 1003);

        // Mono routing yields identical L == R at full tap.
        pp->Reset();
        pp->Configure(effects::PingPongDelay<8192, std::uint16_t>::Routing::Mono,
                      600.0 / 48000.0, 0.0, 1.0, 18000.0);
        pp->Snap();
        double maxMonoDiff = 0.0;
        for (int n = 0; n < 800; ++n)
        {
            const math::Double2 in = (n == 0) ? math::Double2::Splat(0.7) : math::Double2::Splat(0.0);
            const math::Double2 y = pp->ProcessWet(in);
            maxMonoDiff = std::fmax(maxMonoDiff, std::fabs(y[0] - y[1]));
        }
        CHECK(maxMonoDiff == 0.0);

        // Slew-limited delay glide never steps more than 0.5 samples/sample.
        pp->Configure(effects::PingPongDelay<8192, std::uint16_t>::Routing::Mono,
                      3000.0 / 48000.0, 0.0, 1.0, 18000.0);
        double prevDelay = pp->CurrentDelaySamples();
        for (int n = 0; n < 200; ++n)
        {
            (void)pp->ProcessWet(math::Double2::Splat(0.0));
            const double curDelay = pp->CurrentDelaySamples();
            CHECK(std::fabs(curDelay - prevDelay) <= 0.5 + 1.0e-12);
            prevDelay = curDelay;
        }
        CHECK(prevDelay > 650.0);

        // B5: Prepare without Configure produces non-zero wet output on StereoModDelay,
        // and Prepare(96k) after Configure recomputes filter corners and PingPong delayTarget_.
        {
            auto modDef = std::make_unique<effects::StereoModDelay<2048, float>>();
            modDef->Prepare(48000.0);
            double energy = 0.0;
            for (int n = 0; n < 2048; ++n)
            {
                const math::Double2 y = modDef->ProcessWet(math::Double2::Splat(0.4 * std::sin(0.1 * n)));
                energy += y[0] * y[0] + y[1] * y[1];
            }
            CHECK(energy > 0.1);

            // Re-preparing PingPongDelay at 96 kHz scales delayTarget_ from 48k -> 96k (2x samples).
            auto ppRate = std::make_unique<effects::PingPongDelay<8192, float>>();
            ppRate->Prepare(48000.0);
            ppRate->Configure(effects::PingPongDelay<8192, float>::Routing::Mono, 0.010, 0.0, 1.0, 6000.0);
            ppRate->Snap();
            CHECK(std::fabs(ppRate->CurrentDelaySamples() - 480.0) < 1.0e-6);
            ppRate->Prepare(96000.0);
            CHECK(std::fabs(ppRate->CurrentDelaySamples() - 960.0) < 1.0e-6);
        }

        // B6: Feedback loops decay cleanly to exact 0.0 silence (no DC limit cycle in u16
        // and no persistent float denormals in float ring).
        {
            auto ppU16 = std::make_unique<effects::PingPongDelay<2048, std::uint16_t>>();
            auto ppF32 = std::make_unique<effects::PingPongDelay<2048, float>>();
            ppU16->Prepare(48000.0);
            ppF32->Prepare(48000.0);
            ppU16->Configure(effects::PingPongDelay<2048, std::uint16_t>::Routing::PingPongLR,
                             200.0 / 48000.0, 0.85, 1.0, 6000.0);
            ppF32->Configure(effects::PingPongDelay<2048, float>::Routing::PingPongLR,
                             200.0 / 48000.0, 0.85, 1.0, 6000.0);
            ppU16->Snap();
            ppF32->Snap();
            for (int n = 0; n < 512; ++n)
            {
                const math::Double2 x = math::Double2::Splat(0.6 * std::sin(2.0 * kPi * 300.0 * n / 48000.0));
                (void)ppU16->ProcessWet(x);
                (void)ppF32->ProcessWet(x);
            }
            math::Double2 tailU16 {}, tailF32 {};
            for (int n = 0; n < 120000; ++n)
            {
                tailU16 = ppU16->ProcessWet(math::Double2::Splat(0.0));
                tailF32 = ppF32->ProcessWet(math::Double2::Splat(0.0));
            }
            CHECK(tailU16[0] == 0.0 && tailU16[1] == 0.0);
            CHECK(tailF32[0] == 0.0 && tailF32[1] == 0.0);
        }
    }
}

void CheckModDelayAndDcBlockerNanRecovery()
{
    const double dNan = std::numeric_limits<double>::quiet_NaN();
    const double dInf = std::numeric_limits<double>::infinity();

    // Filters/OnePole.h: ComputeGain(NaN/tiny rate) and DcBlocker NaN/Inf recovery.
    CHECK(filters::OnePole::ComputeGain(dNan, 48000.0) == 0.0);
    CHECK(filters::OnePole::ComputeGain(1000.0, dNan) == 0.0);
    CHECK(std::isfinite(filters::OnePole::ComputeGain(100.0, 0.01)));
    {
        filters::DcBlocker dc;
        dc.Set(48000.0, 15.0);
        CHECK(std::isfinite(dc.Process(dNan)));
        CHECK(std::isfinite(dc.Process(dInf)));
        CHECK(std::isfinite(dc.Process(-dInf)));
        dc.Flush(1.0e-20);
        double out = 0.0;
        for (int n = 0; n < 64; ++n)
            out = dc.Process(0.5 * std::sin(2.0 * kPi * 440.0 * n / 48000.0));
        CHECK(std::isfinite(out) && std::fabs(out) > 0.01);
    }

    // StereoModDelay: NaN / +-Inf / 1e20 injection recovers cleanly without killing wet output.
    {
        auto mod = std::make_unique<effects::StereoModDelay<4096>>();
        mod->Prepare(48000.0);
        effects::StereoModDelay<4096>::Settings s {};
        s.baseDelayMs = 4.0;
        s.modDepthMs = 1.0;
        s.feedback = 0.5;
        s.level = 0.8;
        mod->Configure(s, false);
        mod->Snap();
        (void)mod->ProcessWet(math::Double2::Of(dNan, dInf));
        (void)mod->ProcessWet(math::Double2::Of(-dInf, 1.0e20));
        double maxWet = 0.0;
        for (int n = 0; n < 1024; ++n)
        {
            const double x = 0.5 * std::sin(2.0 * kPi * 440.0 * n / 48000.0);
            const math::Double2 y = mod->ProcessWet(math::Double2::Of(x, -x));
            CHECK(std::isfinite(y[0]) && std::isfinite(y[1]));
            if (n > 512)
                maxWet = std::fmax(maxWet, std::fmax(std::fabs(y[0]), std::fabs(y[1])));
        }
        CHECK(maxWet > 0.01);
    }

    // PingPongDelay: NaN / +-Inf / 1e20 injection recovers cleanly without killing wet output.
    {
        auto pp = std::make_unique<effects::PingPongDelay<4096>>();
        pp->Prepare(48000.0);
        pp->Configure(effects::PingPongDelay<4096>::Routing::PingPongLR, 0.01, 0.5, 0.8, 6000.0);
        pp->Snap();
        (void)pp->ProcessWet(math::Double2::Of(dNan, dInf));
        (void)pp->ProcessWet(math::Double2::Of(-dInf, 1.0e20));
        double maxWet = 0.0;
        for (int n = 0; n < 2048; ++n)
        {
            const double x = 0.5 * std::sin(2.0 * kPi * 440.0 * n / 48000.0);
            const math::Double2 y = pp->ProcessWet(math::Double2::Of(x, x));
            CHECK(std::isfinite(y[0]) && std::isfinite(y[1]));
            if (n > 1024)
                maxWet = std::fmax(maxWet, std::fmax(std::fabs(y[0]), std::fabs(y[1])));
        }
        CHECK(maxWet > 0.01);
    }
}

} // namespace

int main()
{
    CheckAlignment();
    CheckBbdBucketNoise();
    CheckBbdTransferAndLine();
    CheckPackDelay16AndModDelay();
    CheckModDelayAndDcBlockerNanRecovery();

    // W8: BbdLine O(1) Reset() bit-exact equivalence vs freshly constructed instance.
    {
        for (bool useBlep : { false, true })
        {
            effects::BbdLine<256> bbd;
            effects::BbdLine<256> fresh;
            bbd.transferSmear = effects::BbdLine<256>::kMn3009TransferSmear;
            fresh.transferSmear = effects::BbdLine<256>::kMn3009TransferSmear;
            bbd.bucketNoise = effects::BbdBucketNoise::Design(0.5, 0.8);
            fresh.bucketNoise = effects::BbdBucketNoise::Design(0.5, 0.8);
            bbd.Reset(0xCAFEBABEu);
            fresh.Reset(0xCAFEBABEu);

            // Dirty every bucket cell with hot audio before Reset().
            for (int n = 0; n < 2048; ++n)
                (void)bbd.Process(2.5 * std::sin(0.13 * n), 40000.0, 48000.0, 1.0e-3, useBlep);

            bbd.Reset(0xCAFEBABEu);
            for (int n = 0; n < 1024; ++n)
            {
                const double x = (n == 0) ? 0.9 : 0.4 * std::sin(2.0 * kPi * 700.0 * n / 48000.0);
                const double clk = 32000.0 + 8000.0 * std::sin(0.01 * n);
                const double yr = bbd.Process(x, clk, 48000.0, 1.0e-3, useBlep);
                const double yf = fresh.Process(x, clk, 48000.0, 1.0e-3, useBlep);
                CHECK(math::BitsOf(yr) == math::BitsOf(yf));
            }
        }
    }

    return protocodus::dsp::testing::Finish("ProtocodusDSP.Effects");
}
