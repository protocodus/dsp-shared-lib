// ProtocodusDSP.Waveshapers: tabulated ADAA1/ADAA2 accuracy, aliasing suppression
// vs naive waveshaping, r = 2 - sqrt(3) linear-curve flat response to Nyquist,
// and Double2 lane parity.

#include "Check.h"

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Waveshapers/AdaaShaper.h"

#include <cmath>
#include <complex>
#include <cstddef>
#include <memory>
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

} // namespace

int main()
{
    TableIntegralsMatchClosedFormTanh();
    Adaa2LinearAllpassCompensatorIsFlatToNyquist();
    AdaaSuppressesAliasingAndMatchesPair();
    return protocodus::dsp::testing::Finish("ProtocodusDSP.Waveshapers");
}
