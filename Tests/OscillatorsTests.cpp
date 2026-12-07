// ProtocodusDSP.Oscillators: PolyBlep/PolyBlamp analytic antialiasing, EdgeLevel
// sinc^2 droop compensation, 4-point Lagrange PolyBlep4, and fixed-ring
// SincStepBuffer step integration.

#include "Check.h"

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Oscillators/Blep.h"

#include <cmath>
#include <complex>
#include <cstddef>
#include <vector>

using namespace protocodus::dsp::oscillators;

namespace {

constexpr double kPi = 3.14159265358979323846;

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

} // namespace

int main()
{
    PolyBlepSawtoothSuppressesAliasing();
    PolyBlampTriangleSmoothsCorner();
    EdgeLevelMatchesInverseSincSquaredTarget();
    PolyBlep4EndpointsAndContinuity();
    SincStepBufferIntegratesWithoutDrift();
    return protocodus::dsp::testing::Finish("ProtocodusDSP.Oscillators");
}
