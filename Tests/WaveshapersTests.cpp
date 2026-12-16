// ProtocodusDSP.Waveshapers: tabulated ADAA1/ADAA2 accuracy, aliasing suppression
// vs naive waveshaping, r = 2 - sqrt(3) linear-curve flat response to Nyquist,
// and Double2 lane parity.

#include "Check.h"

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Waveshapers/AdaaShaper.h"
#include "ProtocodusDSP/Waveshapers/PolyAdaa.h"
#include "ProtocodusDSP/Waveshapers/SoftClip.h"
#include "ProtocodusDSP/Spectral/Fft.h"

#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

using namespace protocodus::dsp;
using waveshapers::Adaa1;
using waveshapers::Adaa1Pair;
using waveshapers::Adaa2;
using waveshapers::Adaa2Pair;
using waveshapers::AdaaTable;
using waveshapers::DroopCompensator;

namespace {

constexpr double kPi = 3.14159265358979323846;

void TableIntegralsMatchClosedFormTanh()
{
    static_assert(alignof(AdaaTable<2048>) <= 8, "AdaaTable alignment > 8");
    auto table = std::make_unique<AdaaTable<2048>>();
    CHECK(table->Build([](double x) noexcept { return math::Tanh(x); }, -12.0, 12.0));

    // For tanh(x), F1(x) = ln(cosh(x)) (with F1(0) = 0).
    for (double x : { -15.0, -5.0, -1.25, -0.05, 0.0, 0.37, 2.5, 8.0, 14.0 })
    {
        CHECK(std::fabs(table->Value(x) - std::tanh(x)) < 1.0e-4);
        if (x >= -10.0 && x <= 10.0)
        {
            const double exactF1 = std::log(std::cosh(x));
            CHECK(std::fabs(table->Integral(x) - exactF1) < 1.0e-6);
        }
    }

    // Check F2 derivative matches F1 by finite difference inside the table.
    const double h = 1.0e-5;
    for (double x : { -3.0, -0.4, 0.25, 1.8, 6.0 })
    {
        const double numDeriv = (table->GetIntegrals(x + h).f2 - table->GetIntegrals(x - h).f2) / (2.0 * h);
        CHECK(std::fabs(numDeriv - table->Integral(x)) < 1.0e-6);
    }

    // A NaN position comes out NaN. It once failed both range tests and was cast
    // to an index (undefined; on x86-64 2^63, read far out of bounds).
    const volatile double nanInput = std::numeric_limits<double>::quiet_NaN();
    CHECK(std::isnan(table->Value(nanInput)) && std::isnan(table->Integral(nanInput)));
    CHECK(std::isnan(table->GetIntegrals(nanInput).f1) && std::isnan(table->GetIntegrals(nanInput).f2));
    const math::Double2 mixed = table->Value(math::Double2::Of(0.5, nanInput));
    CHECK(mixed[0] == table->Value(0.5) && std::isnan(mixed[1]));
}

void Adaa2LinearAllpassCompensatorIsFlatToNyquist()
{
    static_assert(alignof(Adaa2) <= 8, "Adaa2 alignment > 8");
    static_assert(alignof(DroopCompensator<double>) <= 8, "DroopCompensator alignment > 8");

    auto linearTable = std::make_unique<AdaaTable<256>>();
    CHECK(linearTable->Build([](double x) noexcept { return x; }, -4.0, 4.0));

    // Measure compensated ADAA2 transfer magnitude across DC..0.48*fs:
    // on f(x) = x, compensated ADAA2 is an allpass filter with |H| == 1.000!
    constexpr double fs = 48000.0;
    Adaa2 adaa2;
    for (double hz : { 100.0, 2000.0, 10000.0, 18000.0, 22500.0 })
    {
        adaa2.Reset(*linearTable);
        const int settle = 512;
        const int len = 4800; // whole cycles for all probe frequencies at 48 kHz
        double inSq = 0.0;
        double outSq = 0.0;
        for (int n = 0; n < settle + len; ++n)
        {
            const double x = std::sin(2.0 * kPi * hz * static_cast<double>(n) / fs);
            const double y = adaa2.Process(*linearTable, x, true);
            if (n >= settle)
            {
                inSq += x * x;
                outSq += y * y;
            }
        }
        const double mag = std::sqrt(outSq / inSq);
        CHECK(std::fabs(mag - 1.0) < 1.0e-4);
    }
}

void AdaaSuppressesAliasingAndMatchesPair()
{
    static_assert(alignof(Adaa1) <= 8, "Adaa1 alignment > 8");
    static_assert(alignof(Adaa1Pair) <= 8, "Adaa1Pair alignment > 8");
    static_assert(alignof(Adaa2Pair) <= 8, "Adaa2Pair alignment > 8");

    auto tanhTable = std::make_unique<AdaaTable<2048>>();
    CHECK(tanhTable->Build([](double x) noexcept { return math::Tanh(x); }, -10.0, 10.0));

    // High-frequency hard-driven tone: measure out-of-harmonic alias energy vs naive tanh.
    // Choose f0 = 3000 Hz at fs = 48000 Hz -> exact 16-sample period, all harmonics are integer multiples of 3 kHz.
    // Aliasing from harmonics > 24 kHz falls on non-harmonic bins? Wait: 3 kHz divides 48 kHz, so harmonics land back on 3 kHz multiples;
    // use f0 = 48000 * 73 / 1024 = 3421.875 Hz (prime bin 73 in N = 1024)!
    constexpr std::size_t kN = 1024;
    constexpr std::size_t kFundBin = 149;
    constexpr double drive = 10.0;

    auto measureAliasRatio = [&](auto&& processSample) {
        std::vector<double> buf(kN);
        for (std::size_t n = 0; n < 2048 + kN; ++n)
        {
            const double x = drive * std::sin(2.0 * kPi * static_cast<double>(kFundBin * n) / static_cast<double>(kN));
            const double y = processSample(x);
            if (n >= 2048)
                buf[n - 2048] = y;
        }
        double harmPower = 0.0;
        double aliasPower = 0.0;
        for (std::size_t k = 1; k <= kN / 2; ++k)
        {
            std::complex<double> dft(0.0, 0.0);
            for (std::size_t n = 0; n < kN; ++n)
                dft += buf[n] * std::polar(1.0, -2.0 * kPi * static_cast<double>(k * n) / static_cast<double>(kN));
            const double p = std::norm(dft);
            // Odd multiples of kFundBin up to Nyquist are true harmonics; other bins are aliases.
            bool isHarmonic = false;
            for (std::size_t m = 1; m * kFundBin <= kN / 2; m += 2)
            {
                if (k == m * kFundBin)
                    isHarmonic = true;
            }
            if (isHarmonic)
                harmPower += p;
            else
                aliasPower += p;
        }
        return aliasPower / harmPower;
    };

    const double naiveAlias = measureAliasRatio([&](double x) { return std::tanh(x); });
    Adaa1 adaa1;
    adaa1.Reset(*tanhTable);
    const double adaa1Alias = measureAliasRatio([&](double x) { return adaa1.Process(*tanhTable, x, 0.0); });
    Adaa2 adaa2;
    adaa2.Reset(*tanhTable);
    const double adaa2Alias = measureAliasRatio([&](double x) { return adaa2.Process(*tanhTable, x, true); });

    CHECK(adaa1Alias < 0.10 * naiveAlias);
    CHECK(adaa2Alias < 0.50 * adaa1Alias);

    // Double2 lane parity (including mixed active/fallback branch where one lane has |dx| < tol).
    Adaa1 s1L, s1R;
    Adaa1Pair p1;
    Adaa2 s2L, s2R;
    Adaa2Pair p2;
    s1L.Reset(*tanhTable);
    s1R.Reset(*tanhTable);
    p1.Reset(*tanhTable);
    s2L.Reset(*tanhTable);
    s2R.Reset(*tanhTable);
    p2.Reset(*tanhTable);

    for (int n = 0; n < 256; ++n)
    {
        const double xl = (n >= 100 && n < 120) ? 0.5 : 3.5 * std::sin(0.31 * n);
        const double xr = (n >= 110 && n < 130) ? -0.25 : 4.2 * std::cos(0.47 * n);

        const math::Double2 y1 = p1.Process(*tanhTable, math::Double2::Of(xl, xr));
        CHECK(std::fabs(y1[0] - s1L.Process(*tanhTable, xl)) < 1.0e-14);
        CHECK(std::fabs(y1[1] - s1R.Process(*tanhTable, xr)) < 1.0e-14);

        const math::Double2 y2 = p2.Process(*tanhTable, math::Double2::Of(xl, xr));
        CHECK(std::fabs(y2[0] - s2L.Process(*tanhTable, xl)) < 1.0e-13);
        CHECK(std::fabs(y2[1] - s2R.Process(*tanhTable, xr)) < 1.0e-13);
    }
}

void Adaa1AlgebraicCancellationFreeAndPairParity()
{
    using protocodus::dsp::waveshapers::Adaa1Algebraic;

    static_assert(alignof(Adaa1Algebraic<double>) <= 8, "Adaa1Algebraic<double> alignment > 8");
    static_assert(alignof(Adaa1Algebraic<math::Double2>) <= 8, "Adaa1Algebraic<Double2> alignment > 8");

    Adaa1Algebraic<double> scalar;
    scalar.Reset(0.5);
    // Tiny step around u = 0.5 has zero divide-by-zero cancellation glitch.
    const double tinyStep = scalar.Process(0.5 + 1.0e-12, 0.0);
    const double expected = (0.5 + 0.5e-12) / std::sqrt(1.0 + (0.5 + 0.5e-12) * (0.5 + 0.5e-12));
    CHECK(std::fabs(tinyStep - expected) < 1.0e-12);

    // gain <= 0, Inf/NaN recovery, and huge-magnitude overflow safety (u = 1e200).
    CHECK(scalar.ProcessGain(2.0, 0.0) == 0.0);
    CHECK(scalar.ProcessGain(2.0, -1.0) == 0.0);
    CHECK(scalar.Process(std::numeric_limits<double>::infinity()) == 0.0);
    CHECK(scalar.Process(0.5) > 0.0); // recovers cleanly after Inf without Reset()
    scalar.Reset();
    CHECK(std::fabs(scalar.Process(1.0e200, 0.0) - 1.0) < 1.0e-12);

    // Zero droop -> non-zero droop handoff tracks y1_ without stale jump.
    scalar.Reset(0.5);
    const double d0 = scalar.Process(0.5, 0.0);
    const double d1 = scalar.Process(0.5, DroopCompensator<double>::kPole);
    CHECK(std::fabs(d0 - d1) < 1.0e-14);

    // Bit-exact scalar vs Double2 parity, including mixed active/inactive lanes.
    Adaa1Algebraic<double> sL, sR;
    Adaa1Algebraic<math::Double2> pair;
    sL.Reset();
    sR.Reset();
    pair.Reset();
    for (int n = 0; n < 128; ++n)
    {
        const double xl = (n >= 40 && n < 50) ? 0.8 : 3.2 * std::sin(0.29 * n);
        const double xr = (n >= 45 && n < 55) ? -0.4 : 4.1 * std::cos(0.41 * n);
        const double gR = (n >= 80 && n < 96) ? 0.0 : 1.75;
        const math::Double2 yp = pair.ProcessGain(math::Double2::Of(xl, xr), math::Double2::Of(2.5, gR));
        CHECK(math::BitsOf(yp[0]) == math::BitsOf(sL.ProcessGain(xl, 2.5)));
        CHECK(math::BitsOf(yp[1]) == math::BitsOf(sR.ProcessGain(xr, gR)));
    }
}

void SoftClipSuite()
{
    using namespace protocodus::dsp::waveshapers;
    static_assert(alignof(CubicRailAdaa2) <= 8, "CubicRailAdaa2 alignment > 8");
    static_assert(alignof(ResidualAdaa1Algebraic) <= 8, "ResidualAdaa1Algebraic alignment > 8");

    // 1. Generalized algebraic p-norm soft limiters & fixed-power specializations.
    for (double limit : { 0.5, 1.0, 3.66 })
    {
        for (double x : { -100.0, -5.0, -1.2, -0.3, -1.0e-5, 0.0, 1.0e-5, 0.3, 1.2, 5.0, 100.0 })
        {
            CHECK(std::fabs(AlgebraicSoftClip2(x, limit) - AlgebraicSoftClip(x, limit, 2.0)) < 1.0e-13);
            CHECK(std::fabs(AlgebraicSoftClip4(x, limit) - AlgebraicSoftClip(x, limit, 4.0)) < 1.0e-13);
            CHECK(std::fabs(AlgebraicSoftClip8(x, limit) - AlgebraicSoftClip(x, limit, 8.0)) < 1.0e-13);
        }
        // Extreme overdrive approaches +/-limit cleanly without overflow or folding to zero.
        CHECK(std::fabs(AlgebraicSoftClip(1.0e12, limit, 8.0) - limit) < 1.0e-12);
        CHECK(std::fabs(AlgebraicSoftClip(-1.0e12, limit, 8.0) + limit) < 1.0e-12);
        CHECK(std::fabs(AlgebraicSoftClip2(1.0e155, limit) - limit) < 1.0e-12);
        CHECK(std::fabs(AlgebraicSoftClip2(-1.0e155, limit) + limit) < 1.0e-12);
        const math::Double2 huge2 = AlgebraicSoftClip2(math::Double2::Of(1.0e155, -1.0e155), limit);
        CHECK(std::fabs(huge2[0] - limit) < 1.0e-12 && std::fabs(huge2[1] + limit) < 1.0e-12);
        CHECK(std::fabs(AlgebraicSoftClip8(1.0e12, limit) - limit) < 1.0e-12);
        CHECK(std::fabs(AlgebraicSoftClip4(-1.0e12, limit) + limit) < 1.0e-12);
        // Double2 parity.
        const math::Double2 v = math::Double2::Of(0.85, -3.1);
        const math::Double2 y2 = AlgebraicSoftClip2(v, limit);
        const math::Double2 y4 = AlgebraicSoftClip4(v, limit);
        const math::Double2 y8 = AlgebraicSoftClip8(v, limit);
        CHECK(std::fabs(y2[0] - AlgebraicSoftClip2(v[0], limit)) < 1.0e-15);
        CHECK(std::fabs(y2[1] - AlgebraicSoftClip2(v[1], limit)) < 1.0e-15);
        CHECK(std::fabs(y4[0] - AlgebraicSoftClip4(v[0], limit)) < 1.0e-15);
        CHECK(std::fabs(y4[1] - AlgebraicSoftClip4(v[1], limit)) < 1.0e-15);
        CHECK(std::fabs(y8[0] - AlgebraicSoftClip8(v[0], limit)) < 1.0e-15);
        CHECK(std::fabs(y8[1] - AlgebraicSoftClip8(v[1], limit)) < 1.0e-15);
    }
    // Asymmetric p = 10 binomial series continuity across t = 1e-5 boundary.
    {
        const double above = 3.66, below = 2.40;
        const double vEdge = above * std::pow(1.0e-5, 0.1);
        const double sLo = AlgebraicSoftClipAsym10Share(vEdge * 0.999999, above, below);
        const double sHi = AlgebraicSoftClipAsym10Share(vEdge * 1.000001, above, below);
        const double sExact = std::pow(1.0 + std::pow(vEdge / above, 10.0), -0.1);
        CHECK(std::fabs(sLo - sExact) < 1.0e-11);
        CHECK(std::fabs(sHi - sExact) < 1.0e-11);
        CHECK(std::fabs(AlgebraicSoftClipAsym10(1.0e6, above, below) - above) < 1.0e-10);
        CHECK(std::fabs(AlgebraicSoftClipAsym10(-1.0e6, above, below) + below) < 1.0e-10);
    }

    // 2. CubicRailAdaa2: antiderivatives, Beta-integral halves, aliasing suppression, clean bypass.
    {
        const double h = 1.0e-6;
        for (double x : { -1.7, -1.0, -0.45, 0.0, 0.45, 1.0, 1.7 })
        {
            const double d1 = (CubicRailAdaa2::Primitive1(x + h) - CubicRailAdaa2::Primitive1(x - h)) / (2.0 * h);
            const double d2 = (CubicRailAdaa2::Primitive2(x + h) - CubicRailAdaa2::Primitive2(x - h)) / (2.0 * h);
            CHECK(std::fabs(d1 - CubicRailAdaa2::Curve(x)) < 1.0e-8);
            CHECK(std::fabs(d2 - CubicRailAdaa2::Primitive1(x)) < 1.0e-8);
        }
        // Check FallingHalf & RisingHalf against 200-panel trapezoidal quadrature across all regimes.
        const std::pair<double, double> spans[] = {
            { -0.4, 0.7 }, { 0.8, 1.3 }, { -1.4, -0.7 }, { 0.99999, 1.00001 }, { -1.2, 1.4 }
        };
        for (const auto& [p, q] : spans)
        {
            constexpr int kPanels = 400;
            double fallNum = 0.0, riseNum = 0.0;
            for (int i = 0; i <= kPanels; ++i)
            {
                const double t = static_cast<double>(i) / kPanels;
                const double w = (i == 0 || i == kPanels) ? 0.5 : 1.0;
                const double fv = CubicRailAdaa2::Curve(p + t * (q - p));
                fallNum += w * (1.0 - t) * fv;
                riseNum += w * t * fv;
            }
            fallNum /= kPanels;
            riseNum /= kPanels;
            CHECK(std::fabs(CubicRailAdaa2::FallingHalf(p, q) - fallNum) < 1.0e-5);
            CHECK(std::fabs(CubicRailAdaa2::RisingHalf(p, q) - riseNum) < 1.0e-5);
        }
        // Aliasing suppression vs naive Curve(x) on hard-driven high-frequency tone.
        constexpr std::size_t kN = 1024;
        constexpr std::size_t kFundBin = 149;
        auto measureAlias = [&](auto&& fn) {
            std::vector<double> buf(kN);
            for (std::size_t n = 0; n < 512 + kN; ++n)
            {
                const double x = 4.0 * std::sin(2.0 * kPi * static_cast<double>(kFundBin * n) / static_cast<double>(kN));
                const double y = fn(x);
                if (n >= 512) buf[n - 512] = y;
            }
            double harm = 0.0, alias = 0.0;
            for (std::size_t k = 1; k <= kN / 2; ++k)
            {
                std::complex<double> dft(0.0, 0.0);
                for (std::size_t n = 0; n < kN; ++n)
                    dft += buf[n] * std::polar(1.0, -2.0 * kPi * static_cast<double>(k * n) / static_cast<double>(kN));
                const double p = std::norm(dft);
                bool isH = false;
                for (std::size_t m = 1; m * kFundBin <= kN / 2; m += 2)
                    if (k == m * kFundBin) isH = true;
                (isH ? harm : alias) += p;
            }
            return alias / harm;
        };
        CubicRailAdaa2 clipper;
        clipper.Prepare(48000.0);
        const double naiveA = measureAlias([](double x) { return CubicRailAdaa2::Curve(x); });
        const double adaa2A = measureAlias([&](double x) { return clipper.ProcessRaw(x); });
        CHECK(adaa2A < 0.08 * naiveA);

        // Zero-latency clean bypass returns exact x * cleanGain when DC block is disabled,
        // and alignCleanDelay=true avoids Nyquist comb cancellation on fractional blends.
        clipper.Reset();
        CHECK(std::fabs(clipper.Process(0.35, 2.0, 0.5, 1.012, 0.0, true, 0.08, false) - 0.35 * 1.012) < 1.0e-15);
        clipper.Reset();
        double alignedNyq = 0.0;
        for (int n = 0; n < 16; ++n)
        {
            const double x = (n & 1) ? -1.0e-4 : 1.0e-4;
            alignedNyq = clipper.Process(x, 1.0, 1.0, 1.0, 0.5, false, 0.0, false, true);
        }
        // At Nyquist, linear ADAA2 (1 + 4z^-1 + z^-2)/6 has response (-1+4-1)/6 = 1/3,
        // so aligned 50/50 blend with prior clean gives (1 + 1/3)/2 = 2/3 (vs unaligned 1/3 comb).
        CHECK(std::fabs(std::fabs(alignedNyq) / 1.0e-4 - (2.0 / 3.0)) < 1.0e-3);
    }

    // 3. ResidualAdaa1Algebraic: exact small-signal linear cancellation + asymmetric harmonics.
    {
        ResidualAdaa1Algebraic res;
        res.Reset();
        // Small-signal cancellation: linear component cancels to < 1e-12 across tone.
        double maxSmall = 0.0;
        for (int n = 0; n < 256; ++n)
        {
            const double x = 1.0e-5 * std::sin(2.0 * kPi * 1000.0 * n / 48000.0);
            const math::Double2 y = res.Process(math::Double2::Of(x, -x), 0.0, 1.5);
            if (n > 8)
                maxSmall = std::fmax(maxSmall, std::fmax(std::fabs(y[0]), std::fabs(y[1])));
        }
        CHECK(maxSmall < 1.0e-12);

        // Large-signal symmetric (bias=0) keeps odd symmetry; bias=0.36 breaks it (even harmonics).
        ResidualAdaa1Algebraic sym, asym;
        sym.Reset();
        asym.Reset();
        double maxSymSum = 0.0, maxAsymSum = 0.0, maxSymMag = 0.0;
        for (int n = 0; n < 256; ++n)
        {
            const double x = 0.8 * std::sin(2.0 * kPi * 440.0 * n / 48000.0);
            const math::Double2 ys = sym.Process(math::Double2::Of(x, -x), 0.0, 1.5);
            const math::Double2 ya = asym.Process(math::Double2::Of(x, -x), 0.36, 1.5);
            maxSymSum = std::fmax(maxSymSum, std::fabs(ys[0] + ys[1]));
            maxAsymSum = std::fmax(maxAsymSum, std::fabs(ya[0] + ya[1]));
            maxSymMag = std::fmax(maxSymMag, std::fabs(ys[0]));
        }
        CHECK(maxSymMag > 0.05);
        CHECK(maxSymSum < 1.0e-12);
        CHECK(maxAsymSum > 0.02);

        // Silence settles to IsQuiet().
        for (int n = 0; n < 8; ++n)
            sym.Process(math::Double2::Splat(0.0), 0.0, 1.5);
        CHECK(sym.IsQuiet());
    }
}

void AdaaShaperAndSoftClipAdversarial()
{
    using namespace protocodus::dsp::waveshapers;
    const double dNan = std::numeric_limits<double>::quiet_NaN();
    const double dInf = std::numeric_limits<double>::infinity();

    // 1. B5: Adaa1, Adaa1Pair, Adaa2, Adaa2Pair, DroopCompensator NaN/Inf/1e20 recovery.
    {
        AdaaTable<256> table;
        CHECK(table.Build([](double x) { return std::tanh(x); }, -8.0, 8.0));

        Adaa1 a1;
        a1.Reset(table, 0.0);
        CHECK(a1.Process(table, dNan) == 0.0);
        CHECK(a1.Process(table, dInf) == 0.0);
        CHECK(a1.Process(table, -dInf) == 0.0);
        CHECK(std::isfinite(a1.Process(table, 1.0e20)));
        double last1 = 0.0;
        for (int n = 0; n < 32; ++n)
        {
            last1 = a1.Process(table, 0.5 * std::sin(0.2 * n));
            CHECK(std::isfinite(last1));
        }
        CHECK(std::fabs(last1) > 1.0e-3);

        Adaa1Pair a1p;
        a1p.Reset(table, 0.0);
        const math::Double2 r1 = a1p.Process(table, math::Double2::Of(dNan, 0.5));
        CHECK(r1[0] == 0.0 && std::isfinite(r1[1]) && std::fabs(r1[1]) > 0.01);
        const math::Double2 r1b = a1p.Process(table, math::Double2::Of(dInf, -dInf));
        CHECK(r1b[0] == 0.0 && r1b[1] == 0.0);
        for (int n = 0; n < 32; ++n)
        {
            const math::Double2 y = a1p.Process(table, math::Double2::Of(0.4, -0.4));
            CHECK(std::isfinite(y[0]) && std::isfinite(y[1]));
        }

        Adaa2 a2;
        a2.Reset(table, 0.0);
        CHECK(a2.Process(table, dNan) == 0.0);
        CHECK(a2.Process(table, dInf) == 0.0);
        CHECK(a2.Process(table, -dInf) == 0.0);
        CHECK(std::isfinite(a2.Process(table, 1.0e20)));
        CHECK(std::isfinite(a2.Process(table, 1.0e160)));
        double last2 = 0.0;
        for (int n = 0; n < 32; ++n)
        {
            last2 = a2.Process(table, 0.5 * std::sin(0.2 * n));
            CHECK(std::isfinite(last2));
        }
        CHECK(std::fabs(last2) > 1.0e-3);

        Adaa2Pair a2p;
        a2p.Reset(table, 0.0);
        const math::Double2 r2 = a2p.Process(table, math::Double2::Of(dNan, 0.5));
        CHECK(r2[0] == 0.0 && std::isfinite(r2[1]));
        const math::Double2 r2b = a2p.Process(table, math::Double2::Of(dInf, 1.0e160));
        CHECK(std::isfinite(r2b[0]) && std::isfinite(r2b[1]));
        for (int n = 0; n < 32; ++n)
        {
            const math::Double2 y = a2p.Process(table, math::Double2::Of(0.4, -0.4));
            CHECK(std::isfinite(y[0]) && std::isfinite(y[1]));
        }

        DroopCompensator<double> dc;
        CHECK(dc.Process(dNan) == 0.0);
        CHECK(dc.Process(dInf) == 0.0);
        CHECK(std::isfinite(dc.Process(0.5)));

        DroopCompensator<math::Double2> dcp;
        const math::Double2 dcOut = dcp.Process(math::Double2::Of(dNan, 0.5));
        CHECK(dcOut[0] == 0.0 && std::isfinite(dcOut[1]) && dcOut[1] > 0.1);
    }

    // 2. W4: SoftClip scalar vs Double2 parity on NaN/Inf/extreme, Asym10(+-Inf), CubicRailAdaa2(1e160).
    {
        for (double bad : { dNan, dInf, -dInf })
        {
            CHECK(AlgebraicSoftClip2(bad, 1.0) == 0.0);
            CHECK(AlgebraicSoftClip4(bad, 1.0) == 0.0);
            CHECK(AlgebraicSoftClip8(bad, 1.0) == 0.0);

            const math::Double2 p2 = AlgebraicSoftClip2(math::Double2::Of(bad, 0.5), 1.0);
            const math::Double2 p4 = AlgebraicSoftClip4(math::Double2::Of(bad, 0.5), 1.0);
            const math::Double2 p8 = AlgebraicSoftClip8(math::Double2::Of(bad, 0.5), 1.0);
            CHECK(p2[0] == 0.0 && std::fabs(p2[1] - AlgebraicSoftClip2(0.5, 1.0)) < 1.0e-15);
            CHECK(p4[0] == 0.0 && std::fabs(p4[1] - AlgebraicSoftClip4(0.5, 1.0)) < 1.0e-15);
            CHECK(p8[0] == 0.0 && std::fabs(p8[1] - AlgebraicSoftClip8(0.5, 1.0)) < 1.0e-15);

            CHECK(AlgebraicSoftClipAsym10(bad, 1.0, 1.0) == 0.0);
            CHECK(AlgebraicSoftClipAsym10Share(bad, 1.0, 1.0) == 0.0);
        }
        CHECK(AlgebraicSoftClip2(0.5, dNan) == 0.0);
        CHECK(AlgebraicSoftClip4(0.5, dNan) == 0.0);
        CHECK(AlgebraicSoftClip8(0.5, dNan) == 0.0);
        CHECK(AlgebraicSoftClip2(math::Double2::Splat(0.5), dNan)[0] == 0.0);
        CHECK(AlgebraicSoftClip4(math::Double2::Splat(0.5), dNan)[0] == 0.0);
        CHECK(AlgebraicSoftClip8(math::Double2::Splat(0.5), dNan)[0] == 0.0);

        CubicRailAdaa2 rail;
        rail.Prepare(48000.0);
        const double rPos = rail.ProcessRaw(1.0e160);
        const double rNeg = rail.ProcessRaw(-1.0e160);
        const double rZero = rail.ProcessRaw(0.0);
        CHECK(std::isfinite(rPos) && std::isfinite(rNeg) && std::isfinite(rZero));
        CHECK(std::fabs(CubicRailAdaa2::FallingHalf(0.0, 1.0e160) - (1.0 / 3.0)) < 1.0e-12);
        CHECK(std::fabs(CubicRailAdaa2::RisingHalf(-1.0e160, 1.0e160) - (1.0 / 6.0)) < 1.0e-12);
        CHECK(std::isfinite(rail.Process(1.0e160, 10.0, 1.0, 1.0, 1.0, false)));
        CHECK(std::isfinite(rail.Process(0.0, 10.0, 1.0, 1.0, 1.0, false)));
    }
}

} // namespace

void PolyAdaaSuppressesAliasingAndParity()
{
    // 1. ChebyshevPoly accuracy on tanh(3x) over [-1, 1] + Double2 parity.
    waveshapers::ChebyshevPoly<27> poly;
    poly.Fit([](double u) noexcept { return math::Tanh(3.0 * u); }, 1.0, 27u);
    CHECK(poly.IsPrepared());
    double maxPolyErr = 0.0;
    for (int i = -100; i <= 100; ++i)
    {
        const double x = 0.01 * static_cast<double>(i);
        const double y = poly.Evaluate(x);
        const double ref = std::tanh(3.0 * x);
        maxPolyErr = std::max(maxPolyErr, std::fabs(y - ref));
        const math::Double2 pairY = poly.EvaluatePair(math::Double2::Of(x, -x));
        CHECK(std::fabs(pairY[0] - y) < 1.0e-13);
        CHECK(std::fabs(pairY[1] + y) < 1.0e-13);
    }
    CHECK(maxPolyErr < 2.0e-5);

    // 2. Aliasing comparison: 2048-point FFT of a driven 6.98 kHz sine (tanh(5x))
    //    at 48 kHz (matching existing ADAA test frequency ~7 kHz); measure aliased
    //    non-harmonic floor vs naive, ADAA1, and ADAA2 (without droop boost on Nyquist).
    constexpr std::size_t kN = 4096;
    constexpr int kBin = 596; // 596 * 48000 / 4096 = 6984.375 Hz (even bin -> 298 in 2048 FFT)
    const double w = 2.0 * 3.14159265358979323846 * static_cast<double>(kBin) / static_cast<double>(kN);

    AdaaTable<2048> adaaTable;
    adaaTable.Build([](double u) noexcept { return math::Tanh(5.0 * u); }, -2.0, 2.0);
    Adaa1 adaa1;
    adaa1.Reset(adaaTable);
    Adaa2 adaa2;
    adaa2.Reset(adaaTable);

    waveshapers::PolyAdaaShaper polyAdaa;
    waveshapers::PolyAdaaConfig pCfg {};
    pCfg.order = waveshapers::PolyAdaaOrder::Cubic4;
    pCfg.quadrature = waveshapers::PolyAdaaQuadrature::Gauss8;
    pCfg.useBartlettKernel = true;
    pCfg.useDroopCompensation = true;
    polyAdaa.Configure(pCfg);

    std::vector<double> sigNaive(kN), sigAdaa1(kN), sigAdaa2(kN), sigPoly(kN);
    for (std::size_t n = 0; n < kN; ++n)
    {
        const double x = std::sin(w * static_cast<double>(n));
        sigNaive[n] = std::tanh(5.0 * x);
        sigAdaa1[n] = adaa1.Process(adaaTable, x, 0.0);
        sigAdaa2[n] = adaa2.Process(adaaTable, x, true);
        sigPoly[n] = polyAdaa.Process(x, [](double u) noexcept { return math::Tanh(5.0 * u); });
    }

    auto measureNonHarmonicRatioDb = [&](const std::vector<double>& sig) -> double {
        constexpr std::size_t kM = 2048;
        spectral::RealFft<double, kM> fft;
        std::vector<double> timeBuf(kM, 0.0), re(kM, 0.0), im(kM, 0.0);
        for (std::size_t i = 0; i < kM; ++i)
        {
            const double win = 0.5 * (1.0 - std::cos(2.0 * 3.14159265358979323846 * static_cast<double>(i) / static_cast<double>(kM)));
            timeBuf[i] = sig[kM + i] * win;
        }
        fft.Forward(timeBuf.data(), re.data(), im.data());
        double fundP = 0.0, aliasP = 0.0;
        const int fBin = kBin / 2;   // 298 -> 6.98 kHz
        for (std::size_t b = 1; b < kM / 2; ++b)
        {
            const double p = re[b] * re[b] + im[b] * im[b];
            const bool nearFund = std::abs(static_cast<int>(b) - fBin) <= 3;
            bool isOddHarmonic = false;
            for (int h = 3; h * fBin < static_cast<int>(kM / 2); h += 2)
            {
                if (std::abs(static_cast<int>(b) - h * fBin) <= 3)
                {
                    isOddHarmonic = true;
                    break;
                }
            }
            if (nearFund)
                fundP += p;
            else if (!isOddHarmonic)
                aliasP += p;
        }
        return 10.0 * std::log10((aliasP + 1.0e-30) / (fundP + 1.0e-30));
    };

    const double naiveAliasDb = measureNonHarmonicRatioDb(sigNaive);
    const double adaa1AliasDb = measureNonHarmonicRatioDb(sigAdaa1);
    const double adaa2AliasDb = measureNonHarmonicRatioDb(sigAdaa2);
    const double polyAliasDb = measureNonHarmonicRatioDb(sigPoly);
    std::printf("Waveshapers: tanh(5x) @ 7.0 kHz alias-to-fund dB: naive=%.1f, ADAA1=%.1f, ADAA2=%.1f, PolyADAA=%.1f\n",
                naiveAliasDb, adaa1AliasDb, adaa2AliasDb, polyAliasDb);
    CHECK(adaa1AliasDb < naiveAliasDb - 6.0);
    CHECK(polyAliasDb < adaa1AliasDb - 4.0);
    CHECK(polyAliasDb <= adaa2AliasDb + 0.5);

    // 3. Constant DC (x_n == x_{n-1}) singularity-free check, Double2 parity, Reset(), NaN safety.
    polyAdaa.Reset();
    CHECK(polyAdaa.IsSilent());
    for (int i = 0; i < 32; ++i)
    {
        const double dc = polyAdaa.Process(0.5, [](double u) noexcept { return math::Tanh(4.0 * u); });
        const math::Double2 dc2 = polyAdaa.ProcessPair(math::Double2::Of(0.5, -0.5),
            [](math::Double2 u) noexcept { return math::Tanh(math::Double2::Splat(4.0) * u); });
        CHECK(std::isfinite(dc) && std::fabs(dc2[0] - dc) < 1.0e-12 && std::fabs(dc2[1] + dc) < 1.0e-12);
    }
    const double afterNan = polyAdaa.Process(std::numeric_limits<double>::quiet_NaN(),
        [](double u) noexcept { return math::Tanh(u); });
    CHECK(std::isfinite(afterNan) && afterNan == 0.0);
    CHECK(polyAdaa.IsSilent());

    // 4. LatencySamples() and GroupDelaySamples() match actual Bartlett (2.0) / boxcar (1.5) delay.
    waveshapers::PolyAdaaShaper impulseShaper;
    impulseShaper.Configure({ waveshapers::PolyAdaaOrder::Cubic4,
                              waveshapers::PolyAdaaQuadrature::Gauss6,
                              true,
                              false });
    CHECK(impulseShaper.LatencySamples() == 2);
    CHECK(std::fabs(impulseShaper.GroupDelaySamples() - 2.0) < 1.0e-12);
    impulseShaper.Reset();
    double peakVal = -1.0;
    int peakIdx = -1;
    for (int i = 0; i < 8; ++i)
    {
        const double x = (i == 0) ? 1.0e-3 : 0.0;
        const double y = impulseShaper.Process(x, [](double u) noexcept { return u; });
        if (y > peakVal)
        {
            peakVal = y;
            peakIdx = i;
        }
    }
    CHECK(peakIdx == impulseShaper.LatencySamples());

    waveshapers::PolyAdaaShaper boxShaper;
    boxShaper.Configure({ waveshapers::PolyAdaaOrder::Cubic4,
                          waveshapers::PolyAdaaQuadrature::Gauss6,
                          false,
                          false });
    CHECK(boxShaper.LatencySamples() == 1);
    CHECK(std::fabs(boxShaper.GroupDelaySamples() - 1.5) < 1.0e-12);

    // 5. GroupDelaySamples() with useDroopCompensation == true matches measured DC phase delay,
    //    and ProcessPair silence check keeps pairXm2_ active through the full Bartlett stencil.
    const double expectedDroopShift = -2.0 * (2.0 - std::sqrt(3.0)) / (3.0 - std::sqrt(3.0));
    for (bool bartlett : { true, false })
    {
        waveshapers::PolyAdaaShaper droopShaper;
        droopShaper.Configure({ waveshapers::PolyAdaaOrder::Cubic4,
                                waveshapers::PolyAdaaQuadrature::Gauss8,
                                bartlett,
                                true });
        const double expectedGd = (bartlett ? 2.0 : 1.5) + expectedDroopShift;
        CHECK(std::fabs(droopShaper.GroupDelaySamples() - expectedGd) < 1.0e-12);

        droopShaper.Reset();
        constexpr int kSettle = 256;
        constexpr int kWin = 960;
        const double wLow = 2.0 * 3.14159265358979323846 * 200.0 / 48000.0;
        std::complex<double> acc { 0.0, 0.0 };
        for (int i = 0; i < kSettle + kWin; ++i)
        {
            const double x = 1.0e-3 * std::sin(wLow * i);
            const double y = droopShaper.Process(x, [](double u) noexcept { return u; });
            if (i >= kSettle)
                acc += y * std::polar(1.0, -wLow * i);
        }
        // Input sin(w*i) has phase -pi/2 relative to cos(w*i); output sin(w*(i-d)) has phase -pi/2 - w*d.
        const double measuredPhase = std::arg(acc);
        double lagRad = -0.5 * 3.14159265358979323846 - measuredPhase;
        while (lagRad < 0.0)
            lagRad += 2.0 * 3.14159265358979323846;
        const double measuredGd = lagRad / wLow;
        CHECK(std::fabs(measuredGd - droopShaper.GroupDelaySamples()) < 0.01);
    }

    {
        waveshapers::PolyAdaaShaper scalarShaper, pairShaper;
        const waveshapers::PolyAdaaConfig cfg {
            waveshapers::PolyAdaaOrder::Cubic4,
            waveshapers::PolyAdaaQuadrature::Gauss4,
            true,
            false
        };
        scalarShaper.Configure(cfg);
        pairShaper.Configure(cfg);
        scalarShaper.Reset();
        pairShaper.Reset();
        for (int i = 0; i < 8; ++i)
        {
            const double x = (i == 0) ? 1.0e-12 : 0.0;
            const double ys = scalarShaper.Process(x, [](double u) noexcept { return u; });
            const math::Double2 yp = pairShaper.ProcessPair(math::Double2::Of(x, 0.0),
                [](math::Double2 u) noexcept { return u; });
            CHECK(std::fabs(yp[0] - ys) < 1.0e-24);
            CHECK(yp[1] == 0.0);
            if (i == 3)
                CHECK(std::fabs(yp[0]) > 1.0e-14 && !pairShaper.IsSilent());
        }
        CHECK(scalarShaper.IsSilent() && pairShaper.IsSilent());
    }

    // 6. LinearPhaseFir5 droop mode: exact 4-sample latency/group delay, <= 0.25 dB small-signal
    //    flatness up to 16 kHz, IsSilent() FIR5 flush, and heavy-drive 5-10 kHz peak + fundamental
    //    parity against a 16x oversampled brickwall reference.
    {
        waveshapers::PolyAdaaShaper firShaper, firPair;
        const waveshapers::PolyAdaaConfig firCfg {
            waveshapers::PolyAdaaOrder::Cubic4,
            waveshapers::PolyAdaaQuadrature::Gauss6,
            true,
            false,
            waveshapers::PolyAdaaDroopMode::LinearPhaseFir5
        };
        firShaper.Configure(firCfg);
        firPair.Configure(firCfg);
        CHECK(firShaper.LatencySamples() == 4);
        CHECK(std::fabs(firShaper.GroupDelaySamples() - 4.0) < 1.0e-12);
        CHECK(firPair.LatencySamples() == 4);

        // Linear impulse peak at sample 4 and silence flush through the 5-tap FIR.
        firShaper.Reset();
        firPair.Reset();
        int peakIdx = -1;
        double peakVal = -1.0;
        for (int i = 0; i < 16; ++i)
        {
            const double x = (i == 0) ? 1.0e-12 : 0.0;
            const double ys = firShaper.Process(x, [](double u) noexcept { return u; });
            const math::Double2 yp = firPair.ProcessPair(math::Double2::Of(x, 0.0),
                [](math::Double2 u) noexcept { return u; });
            CHECK(std::fabs(yp[0] - ys) < 1.0e-24 && yp[1] == 0.0);
            if (ys > peakVal)
            {
                peakVal = ys;
                peakIdx = i;
            }
            if (i >= 1 && i <= 6)
                CHECK(!firShaper.IsSilent() && !firPair.IsSilent());
        }
        CHECK(peakIdx == firShaper.LatencySamples());
        CHECK(firShaper.IsSilent() && firPair.IsSilent());

        // Small-signal flatness across 1..16 kHz at 48 kHz and exact 4.0-sample phase delay.
        for (double f : { 1000.0, 5000.0, 10000.0, 16000.0 })
        {
            firShaper.Reset();
            const double w = 2.0 * kPi * f / 48000.0;
            const int settle = 256;
            const int win = 960;
            std::complex<double> acc { 0.0, 0.0 };
            for (int i = 0; i < settle + win; ++i)
            {
                const double x = 1.0e-4 * std::sin(w * i);
                const double y = firShaper.Process(x, [](double u) noexcept { return u; });
                if (i >= settle)
                    acc += y * std::polar(1.0, -w * i);
            }
            const std::complex<double> H = (acc * (2.0 / static_cast<double>(win)) / 1.0e-4)
                                         * std::complex<double>(0.0, 1.0); // sin(wt) phase compensation
            const double magDb = 20.0 * std::log10(std::abs(H));
            const double phaseErr = std::arg(H / std::polar(1.0, -4.0 * w));
            CHECK(std::fabs(magDb) < 0.25);
            CHECK(std::fabs(phaseErr / w) < 0.02);
        }

        // Heavy-drive 5-10 kHz test against 16x oversampled brickwall reference (Bounded direct form).
        constexpr int kOs = 16;
        constexpr int kHalf = 64;
        std::vector<double> kernel(2 * kHalf + 1);
        double kSum = 0.0;
        for (int i = -kHalf; i <= kHalf; ++i)
        {
            const double t = static_cast<double>(i) / static_cast<double>(kOs);
            const double sinc = (i == 0) ? 1.0 : std::sin(kPi * t) / (kPi * t);
            const double u = static_cast<double>(i + kHalf) / static_cast<double>(2 * kHalf);
            const double w = 0.35875 - 0.48829 * std::cos(2.0 * kPi * u)
                           + 0.14128 * std::cos(4.0 * kPi * u) - 0.01168 * std::cos(6.0 * kPi * u);
            kernel[static_cast<std::size_t>(i + kHalf)] = sinc * w;
            kSum += kernel[static_cast<std::size_t>(i + kHalf)];
        }
        for (double& v : kernel) v /= kSum;

        auto checkHeavyDrive = [&](double freqHz, double amp, double rail, auto fn) {
            firShaper.Reset();
            const double w = 2.0 * kPi * freqHz / 48000.0;
            constexpr int kN = 4096, kS = 1024;
            double pk = 0.0, cY = 0.0, sY = 0.0, cI = 0.0, sI = 0.0;
            for (int n = 0; n < kN; ++n)
            {
                const double x = amp * std::sin(w * n);
                const double y = firShaper.Process(x, fn);
                if (n >= kS)
                {
                    double yi = 0.0;
                    for (int k = -kHalf; k <= kHalf; ++k)
                        yi += kernel[static_cast<std::size_t>(k + kHalf)] * fn(amp * std::sin(w * (n + k / double(kOs))));
                    pk = std::fmax(pk, std::fabs(y));
                    const double c = std::cos(w * n), s = std::sin(w * n);
                    cY += y * c; sY += y * s;
                    cI += yi * c; sI += yi * s;
                }
            }
            const double fundDb = 20.0 * std::log10(std::hypot(cY, sY) / std::hypot(cI, sI));
            CHECK(pk <= rail * 1.25);
            CHECK(std::fabs(fundDb) < 1.0);
        };

        auto pressDrive = [](double u) noexcept { return math::Tanh(16.0 * u) / 16.0; };
        auto softAtan = [](double u) noexcept { return (2.0 / kPi) * math::Atan(0.5 * kPi * u); };
        for (double freqHz : { 5000.0, 10000.0 })
        {
            checkHeavyDrive(freqHz, 0.5, 1.0 / 16.0, pressDrive);
            checkHeavyDrive(freqHz, 5.0, 1.0, softAtan);
        }
    }
}

int main()
{
    TableIntegralsMatchClosedFormTanh();
    Adaa2LinearAllpassCompensatorIsFlatToNyquist();
    AdaaSuppressesAliasingAndMatchesPair();
    Adaa1AlgebraicCancellationFreeAndPairParity();
    SoftClipSuite();
    AdaaShaperAndSoftClipAdversarial();
    PolyAdaaSuppressesAliasingAndParity();
    return protocodus::dsp::testing::Finish("ProtocodusDSP.Waveshapers");
}
