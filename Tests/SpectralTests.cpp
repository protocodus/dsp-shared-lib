// ProtocodusDSP.Spectral: ComplexFft, RealFft, Parseval energy, and
// unordered DIF/DIT convolution without bit-reversal permutations.

#include "Check.h"

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Spectral/Fft.h"
#include "ProtocodusDSP/Spectral/MinPhaseCepstrum.h"
#include "ProtocodusDSP/Spectral/PartitionedConvolver.h"
#include "ProtocodusDSP/Spectral/PrefixAverage.h"
#include "ProtocodusDSP/Spectral/RealFft4.h"
#include "ProtocodusDSP/Spectral/StereoWola.h"

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <memory>
#include <vector>

using namespace protocodus::dsp;
using spectral::BuildHannWindow;
using spectral::BuildSkewedHannWindow;
using spectral::BuildSqrtHannWindow;
using spectral::ComplexFft;
using spectral::PartitionedConvolver;
using spectral::RealFft;
using spectral::RealPairFft;

namespace {

constexpr double kTwoPi = 6.28318530717958647693;

template <typename T, std::size_t Size>
void ComplexFftMatchesDirectDft(double tolerance)
{
    static_assert(alignof(ComplexFft<T, Size>) <= 8, "ComplexFft alignment exceeds Rack heap alignment");
    auto fft = std::make_unique<ComplexFft<T, Size>>();

    std::array<T, Size> inRe {};
    std::array<T, Size> inIm {};
    for (std::size_t n = 0; n < Size; ++n)
    {
        const double t = static_cast<double>(n);
        inRe[n] = static_cast<T>(0.6 * std::sin(0.23 * t) + 0.4 * std::cos(1.17 * t));
        inIm[n] = static_cast<T>(-0.3 * std::cos(0.41 * t) + 0.25 * std::sin(0.89 * t));
    }

    std::array<T, Size> specRe = inRe;
    std::array<T, Size> specIm = inIm;
    fft->Forward(specRe.data(), specIm.data());

    double timeEnergy = 0.0;
    double freqEnergy = 0.0;
    for (std::size_t k = 0; k < Size; ++k)
    {
        std::complex<double> ref(0.0, 0.0);
        for (std::size_t n = 0; n < Size; ++n)
        {
            const double angle = -kTwoPi * static_cast<double>(k * n) / static_cast<double>(Size);
            ref += std::complex<double>(inRe[n], inIm[n]) * std::polar(1.0, angle);
        }
        CHECK(std::fabs(static_cast<double>(specRe[k]) - ref.real()) < tolerance);
        CHECK(std::fabs(static_cast<double>(specIm[k]) - ref.imag()) < tolerance);

        timeEnergy += static_cast<double>(inRe[k]) * inRe[k] + static_cast<double>(inIm[k]) * inIm[k];
        freqEnergy += static_cast<double>(specRe[k]) * specRe[k] + static_cast<double>(specIm[k]) * specIm[k];
    }
    CHECK(std::fabs(freqEnergy / static_cast<double>(Size) - timeEnergy) < tolerance * Size);

    fft->Inverse(specRe.data(), specIm.data());
    for (std::size_t n = 0; n < Size; ++n)
    {
        CHECK(std::fabs(static_cast<double>(specRe[n]) - static_cast<double>(inRe[n])) < tolerance);
        CHECK(std::fabs(static_cast<double>(specIm[n]) - static_cast<double>(inIm[n])) < tolerance);
    }
}

template <typename T, std::size_t Size>
void UnorderedDftConvolutionMatchesDirectLinearConvolution(double tolerance)
{
    auto fft = std::make_unique<ComplexFft<T, Size>>();
    constexpr std::size_t aLen = Size / 2;
    constexpr std::size_t bLen = Size / 2;

    std::array<T, Size> aRe {};
    std::array<T, Size> aIm {};
    std::array<T, Size> bRe {};
    std::array<T, Size> bIm {};
    for (std::size_t n = 0; n < aLen; ++n)
    {
        aRe[n] = static_cast<T>(std::sin(0.19 * n) * 0.7);
        aIm[n] = static_cast<T>(std::cos(0.37 * n) * 0.4);
    }
    for (std::size_t n = 0; n < bLen; ++n)
    {
        bRe[n] = static_cast<T>(std::cos(0.53 * n) * 0.5);
        bIm[n] = static_cast<T>(-std::sin(0.29 * n) * 0.3);
    }

    std::array<T, Size> refRe {};
    std::array<T, Size> refIm {};
    for (std::size_t n = 0; n < aLen; ++n)
    {
        for (std::size_t m = 0; m < bLen; ++m)
        {
            const std::size_t idx = n + m;
            if (idx < Size)
            {
                refRe[idx] += aRe[n] * bRe[m] - aIm[n] * bIm[m];
                refIm[idx] += aRe[n] * bIm[m] + aIm[n] * bRe[m];
            }
        }
    }

    fft->ForwardUnordered(aRe.data(), aIm.data());
    fft->ForwardUnordered(bRe.data(), bIm.data());
    ComplexFft<T, Size>::Multiply(aRe.data(), aIm.data(), bRe.data(), bIm.data(), aRe.data(), aIm.data());
    fft->InverseUnordered(aRe.data(), aIm.data());

    for (std::size_t n = 0; n < Size; ++n)
    {
        CHECK(std::fabs(static_cast<double>(aRe[n]) - static_cast<double>(refRe[n])) < tolerance);
        CHECK(std::fabs(static_cast<double>(aIm[n]) - static_cast<double>(refIm[n])) < tolerance);
    }

    // Verify MultiplyAccumulate aliases cleanly too.
    std::array<T, Size> accRe {};
    std::array<T, Size> accIm {};
    ComplexFft<T, Size>::MultiplyAccumulate(bRe.data(), bIm.data(), bRe.data(), bIm.data(), accRe.data(), accIm.data());
    fft->InverseUnordered(accRe.data(), accIm.data());
    CHECK(math::IsFinite(accRe[0]) && math::IsFinite(accIm[0]));
}

template <typename T, std::size_t Size>
void RealFftMatchesComplexAndRoundTrip(double tolerance)
{
    static_assert(alignof(RealFft<T, Size>) <= 8, "RealFft alignment exceeds Rack heap alignment");
    auto rfft = std::make_unique<RealFft<T, Size>>();
    auto cfft = std::make_unique<ComplexFft<T, Size>>();

    std::array<T, Size> time {};
    std::array<T, Size> cRe {};
    std::array<T, Size> cIm {};
    for (std::size_t n = 0; n < Size; ++n)
    {
        const T sample = static_cast<T>(0.5 * std::sin(0.31 * n) + 0.35 * std::cos(1.07 * n) + (n % 7 == 0 ? 0.2 : -0.1));
        time[n] = sample;
        cRe[n] = sample;
        cIm[n] = T(0);
    }

    constexpr std::size_t kBins = RealFft<T, Size>::kBins;
    std::array<T, kBins> re {};
    std::array<T, kBins> im {};
    rfft->Forward(time.data(), re.data(), im.data());
    cfft->Forward(cRe.data(), cIm.data());

    for (std::size_t k = 0; k < kBins; ++k)
    {
        CHECK(std::fabs(static_cast<double>(re[k]) - static_cast<double>(cRe[k])) < tolerance);
        CHECK(std::fabs(static_cast<double>(im[k]) - static_cast<double>(cIm[k])) < tolerance);
    }

    const std::array<T, kBins> savedRe = re;
    const std::array<T, kBins> savedIm = im;
    std::array<T, Size> roundTrip {};
    rfft->Inverse(re.data(), im.data(), roundTrip.data());

    const RealFft<T, Size>& constRef = *rfft;
    std::array<T, RealFft<T, Size>::kHalf> workRe {};
    std::array<T, RealFft<T, Size>::kHalf> workIm {};
    std::array<T, Size> constRoundTrip {};
    constRef.Inverse(re.data(), im.data(), constRoundTrip.data(), workRe.data(), workIm.data());

    for (std::size_t k = 0; k < kBins; ++k)
    {
        CHECK(re[k] == savedRe[k]);
        CHECK(im[k] == savedIm[k]);
    }
    for (std::size_t n = 0; n < Size; ++n)
    {
        CHECK(roundTrip[n] == constRoundTrip[n]);
        CHECK(std::fabs(static_cast<double>(roundTrip[n]) - static_cast<double>(time[n])) < tolerance);
    }

    // Linear real convolution via MultiplyBins on zero-padded halves.
    std::array<T, Size> aTime {};
    std::array<T, Size> bTime {};
    for (std::size_t n = 0; n < Size / 2; ++n)
    {
        aTime[n] = static_cast<T>(0.4 * std::cos(0.22 * n));
        bTime[n] = static_cast<T>(0.6 * std::sin(0.41 * n));
    }
    std::array<T, kBins> aRe {};
    std::array<T, kBins> aIm {};
    std::array<T, kBins> bRe {};
    std::array<T, kBins> bIm {};
    rfft->Forward(aTime.data(), aRe.data(), aIm.data());
    rfft->Forward(bTime.data(), bRe.data(), bIm.data());
    RealFft<T, Size>::MultiplyBins(aRe.data(), aIm.data(), bRe.data(), bIm.data(), aRe.data(), aIm.data());
    std::array<T, Size> convOut {};
    rfft->Inverse(aRe.data(), aIm.data(), convOut.data());

    for (std::size_t n = 0; n < Size; ++n)
    {
        double ref = 0.0;
        for (std::size_t m = 0; m <= n && m < Size / 2; ++m)
        {
            if (n - m < Size / 2)
                ref += static_cast<double>(aTime[m]) * static_cast<double>(bTime[n - m]);
        }
        CHECK(std::fabs(static_cast<double>(convOut[n]) - ref) < tolerance);
    }
}

void RealPairFftMatchesComplexDftAcrossRuntimeSizes()
{
    static_assert(alignof(RealPairFft<8192>) <= 8, "RealPairFft alignment exceeds Rack heap alignment");
    auto pairFft = std::make_unique<RealPairFft<512>>();
    CHECK(!pairFft->Prepare(0));
    CHECK(!pairFft->Prepare(4));
    CHECK(!pairFft->Prepare(12));
    CHECK(!pairFft->Prepare(1024));

    for (const std::size_t n : { std::size_t(16), std::size_t(32), std::size_t(64), std::size_t(128), std::size_t(256), std::size_t(512) })
    {
        CHECK(pairFft->Prepare(n));
        CHECK(pairFft->Size() == n);
        CHECK(pairFft->Bins() == n / 2 + 1);

        std::vector<double> ch0(n);
        std::vector<double> ch1(n);
        for (std::size_t i = 0; i < n; ++i)
        {
            const double t = static_cast<double>(i);
            ch0[i] = 0.65 * std::sin(0.21 * t) + 0.3 * std::cos(0.93 * t) + (i % 5 == 0 ? 0.15 : -0.05);
            ch1[i] = -0.4 * std::cos(0.37 * t) + 0.55 * std::sin(1.27 * t) - (i % 3 == 0 ? 0.1 : 0.08);
        }

        // Complex Forward / Inverse round-trip and DFT match.
        std::vector<double> cRe = ch0;
        std::vector<double> cIm = ch1;
        pairFft->Forward(cRe.data(), cIm.data());
        for (std::size_t k = 0; k < n; k += (n > 64 ? 7 : 1))
        {
            std::complex<double> ref(0.0, 0.0);
            for (std::size_t i = 0; i < n; ++i)
            {
                const double angle = -kTwoPi * static_cast<double>(k * i) / static_cast<double>(n);
                ref += std::complex<double>(ch0[i], ch1[i]) * std::polar(1.0, angle);
            }
            CHECK(std::fabs(cRe[k] - ref.real()) < 1.0e-9);
            CHECK(std::fabs(cIm[k] - ref.imag()) < 1.0e-9);
        }
        pairFft->Inverse(cRe.data(), cIm.data());
        for (std::size_t i = 0; i < n; ++i)
        {
            CHECK(std::fabs(cRe[i] - ch0[i]) < 1.0e-10);
            CHECK(std::fabs(cIm[i] - ch1[i]) < 1.0e-10);
        }

        // ForwardPair / InversePair against independent real DFTs.
        const std::size_t bins = pairFft->Bins();
        std::vector<double> workRe(n);
        std::vector<double> workIm(n);
        std::vector<double> x0Re(bins);
        std::vector<double> x0Im(bins);
        std::vector<double> x1Re(bins);
        std::vector<double> x1Im(bins);
        pairFft->ForwardPair(ch0.data(), ch1.data(), workRe.data(), workIm.data(),
                             x0Re.data(), x0Im.data(), x1Re.data(), x1Im.data());

        for (std::size_t k = 0; k < bins; k += (n > 64 ? 5 : 1))
        {
            std::complex<double> ref0(0.0, 0.0);
            std::complex<double> ref1(0.0, 0.0);
            for (std::size_t i = 0; i < n; ++i)
            {
                const double angle = -kTwoPi * static_cast<double>(k * i) / static_cast<double>(n);
                const std::complex<double> tw = std::polar(1.0, angle);
                ref0 += ch0[i] * tw;
                ref1 += ch1[i] * tw;
            }
            CHECK(std::fabs(x0Re[k] - ref0.real()) < 1.0e-9);
            CHECK(std::fabs(x0Im[k] - ref0.imag()) < 1.0e-9);
            CHECK(std::fabs(x1Re[k] - ref1.real()) < 1.0e-9);
            CHECK(std::fabs(x1Im[k] - ref1.imag()) < 1.0e-9);
        }

        std::vector<double> out0(n);
        std::vector<double> out1(n);
        pairFft->InversePair(x0Re.data(), x0Im.data(), x1Re.data(), x1Im.data(),
                             out0.data(), out1.data());
        for (std::size_t i = 0; i < n; ++i)
        {
            CHECK(std::fabs(out0[i] - ch0[i]) < 1.0e-10);
            CHECK(std::fabs(out1[i] - ch1[i]) < 1.0e-10);
        }
    }
}

void WolaWindowsSatisfyColaAndPeakProperties()
{
    constexpr std::size_t kN = 256;
    std::array<double, kN> hann {};
    const double hannSum = BuildHannWindow(hann.data(), kN, true);
    CHECK(std::fabs(hann[0]) < 1.0e-15);
    CHECK(std::fabs(hann[kN / 2] - 1.0) < 1.0e-12);
    CHECK(std::fabs(hannSum - 0.5 * static_cast<double>(kN)) < 1.0e-11);

    // 4x periodic Hann COLA sums to 2.0 everywhere.
    constexpr std::size_t kHop4 = kN / 4;
    for (std::size_t n = 0; n < kHop4; ++n)
    {
        double overlapSum = 0.0;
        for (std::size_t m = 0; m < 4; ++m)
            overlapSum += hann[n + m * kHop4];
        CHECK(std::fabs(overlapSum - 2.0) < 1.0e-12);
    }

    // 8x periodic sqrt-Hann (amplitude = 0.5) squared COLA sums to 1.0 everywhere.
    std::array<double, kN> sqrtHann {};
    BuildSqrtHannWindow(sqrtHann.data(), kN, 0.5, true);
    constexpr std::size_t kHop8 = kN / 8;
    for (std::size_t n = 0; n < kHop8; ++n)
    {
        double sqSum = 0.0;
        for (std::size_t m = 0; m < 8; ++m)
        {
            const double w = sqrtHann[n + m * kHop8];
            sqSum += w * w;
        }
        CHECK(std::fabs(sqSum - 1.0) < 1.0e-12);
    }

    // Causal-skewed Hann window peaking near uPeak = 0.76.
    std::array<double, kN> skewed {};
    const double skewedSum = BuildSkewedHannWindow(skewed.data(), kN, 0.76, 2.0);
    std::size_t peakIdx = 0;
    double manualSum = 0.0;
    for (std::size_t i = 0; i < kN; ++i)
    {
        CHECK(skewed[i] >= 0.0 && skewed[i] <= 1.0);
        manualSum += skewed[i];
        if (skewed[i] > skewed[peakIdx])
            peakIdx = i;
    }
    CHECK(std::fabs(skewedSum - manualSum) < 1.0e-11);
    const double peakU = (static_cast<double>(peakIdx) + 0.5) / static_cast<double>(kN);
    CHECK(std::fabs(peakU - 0.76) < 0.01);
}

template <typename T>
void PartitionedConvolverMatchesDirectConvolution(double tolerance)
{
    static_assert(alignof(PartitionedConvolver<T, 64, 8>) <= 8,
                  "PartitionedConvolver alignment exceeds Rack heap alignment");
    auto conv = std::make_unique<PartitionedConvolver<T, 64, 8>>();
    CHECK(!conv->Prepare(4));
    CHECK(!conv->Prepare(48));
    CHECK(!conv->Prepare(128));

    for (const std::size_t blockSize : { std::size_t(16), std::size_t(32), std::size_t(64) })
    {
        CHECK(conv->Prepare(blockSize));
        CHECK(conv->BlockSize() == blockSize);
        CHECK(conv->LatencySamples() == blockSize);

        // Multi-partition IR with non-block-multiple length.
        const std::size_t irLen = blockSize * 3 + blockSize / 2 + 3;
        std::vector<T> ir(irLen);
        for (std::size_t i = 0; i < irLen; ++i)
            ir[i] = static_cast<T>(std::exp(-0.025 * static_cast<double>(i))
                                   * std::cos(0.31 * static_cast<double>(i)));

        CHECK(conv->SetImpulseResponse(ir.data(), irLen));
        CHECK(conv->ImpulseLength() == irLen);
        CHECK(conv->PartitionCount() == 4);

        const std::size_t signalLen = blockSize * 7;
        std::vector<T> input(signalLen, T(0));
        for (std::size_t i = 0; i < blockSize * 4; ++i)
            input[i] = static_cast<T>(0.6 * std::sin(0.17 * static_cast<double>(i))
                                      + 0.35 * std::cos(0.71 * static_cast<double>(i)));

        std::vector<T> expected(signalLen, T(0));
        for (std::size_t n = 0; n < signalLen; ++n)
        {
            double acc = 0.0;
            for (std::size_t m = 0; m < irLen && m <= n; ++m)
                acc += static_cast<double>(input[n - m]) * static_cast<double>(ir[m]);
            expected[n] = static_cast<T>(acc);
        }

        // 1. Sample-by-sample path (latency == blockSize).
        std::vector<T> sampleOut(signalLen + blockSize, T(0));
        for (std::size_t n = 0; n < signalLen + blockSize; ++n)
        {
            const T x = n < signalLen ? input[n] : T(0);
            sampleOut[n] = conv->ProcessSample(x);
        }
        for (std::size_t n = 0; n < blockSize; ++n)
            CHECK(sampleOut[n] == T(0));
        for (std::size_t n = 0; n < signalLen; ++n)
            CHECK(std::fabs(static_cast<double>(sampleOut[n + blockSize]) - static_cast<double>(expected[n])) < tolerance);

        // 2. Irregular chunk sizes + in-place ProcessBlock bit-identical to ProcessSample.
        conv->Reset();
        std::vector<T> blockOut(signalLen + blockSize, T(0));
        for (std::size_t n = 0; n < signalLen; ++n)
            blockOut[n] = input[n];
        const std::array<std::size_t, 5> chunks { 1, 7, 13, blockSize, 19 };
        std::size_t cursor = 0;
        std::size_t chunkIdx = 0;
        while (cursor < blockOut.size())
        {
            const std::size_t take = std::min(chunks[chunkIdx % chunks.size()], blockOut.size() - cursor);
            conv->ProcessBlock(blockOut.data() + cursor, blockOut.data() + cursor, take);
            cursor += take;
            ++chunkIdx;
        }
        for (std::size_t n = 0; n < blockOut.size(); ++n)
            CHECK(blockOut[n] == sampleOut[n]);

        // 3. Zero-buffering-latency ProcessPartition path.
        conv->Reset();
        std::vector<T> partOut(signalLen, T(0));
        for (std::size_t off = 0; off < signalLen; off += blockSize)
            conv->ProcessPartition(input.data() + off, partOut.data() + off);
        for (std::size_t n = 0; n < signalLen; ++n)
            CHECK(std::fabs(static_cast<double>(partOut[n]) - static_cast<double>(expected[n])) < tolerance);
    }
}

void RealFft4MatchesScalarRealFft128()
{
    static_assert(alignof(spectral::RealFft4) <= 8);
    static_assert(alignof(spectral::RealFft4::Spectrum) <= 8);

    spectral::RealFft4 fft4;
    auto scalarFft = std::make_unique<RealFft<float, 128>>();

    std::array<math::Float4, 128> x{};
    std::array<std::array<float, 128>, 4> scalarIn{};
    for (std::size_t n = 0; n < 128; ++n)
    {
        const double t = static_cast<double>(n);
        const float v0 = static_cast<float>(0.6 * std::sin(0.21 * t) + 0.3 * std::cos(0.73 * t));
        const float v1 = static_cast<float>(-0.4 * std::cos(0.37 * t) + 0.5 * std::sin(1.11 * t));
        const float v2 = static_cast<float>((n < 32 ? 0.8 : -0.2) * std::sin(0.55 * t));
        const float v3 = static_cast<float>(0.25 * std::cos(0.13 * t) - 0.65 * std::sin(0.91 * t));
        x[n] = math::Float4::Of(v0, v1, v2, v3);
        scalarIn[0][n] = v0;
        scalarIn[1][n] = v1;
        scalarIn[2][n] = v2;
        scalarIn[3][n] = v3;
    }

    std::array<spectral::RealFft4::Spectrum, 4> spec4{};
    fft4.Forward(x.data(), spec4.data());

    for (std::size_t l = 0; l < 4; ++l)
    {
        std::array<float, 65> sRe{};
        std::array<float, 65> sIm{};
        scalarFft->Forward(scalarIn[l].data(), sRe.data(), sIm.data());
        for (std::size_t k = 0; k < 65; ++k)
        {
            const float gotRe = spec4[l].re[k >> 2][static_cast<int>(k & 3u)];
            const float gotIm = spec4[l].im[k >> 2][static_cast<int>(k & 3u)];
            CHECK(std::fabs(gotRe - sRe[k]) < 5.0e-5f);
            CHECK(std::fabs(gotIm - sIm[k]) < 5.0e-5f);
        }
        // Trailing 3 unused lanes past Nyquist bin 64 stay identically zero.
        for (int lane = 1; lane < 4; ++lane)
        {
            CHECK(spec4[l].re[spectral::RealFft4::kVectors - 1][lane] == 0.0f);
            CHECK(spec4[l].im[spectral::RealFft4::kVectors - 1][lane] == 0.0f);
        }
    }

    // Round-trip inverse recovers input within float tolerance.
    std::array<math::Float4, 128> roundTrip{};
    fft4.Inverse(spec4.data(), roundTrip.data());
    for (std::size_t n = 0; n < 128; ++n)
    {
        for (int l = 0; l < 4; ++l)
            CHECK(std::fabs(roundTrip[n][l] - x[n][l]) < 5.0e-5f);
    }

    // 64-sample linear convolution via MultiplyAccumulate matches direct convolution.
    std::array<math::Float4, 128> sig{};
    std::array<math::Float4, 128> ir{};
    for (std::size_t n = 0; n < 64; ++n)
    {
        const double t = static_cast<double>(n);
        sig[n] = math::Float4::Of(
            static_cast<float>(0.5 * std::sin(0.19 * t)),
            static_cast<float>(0.4 * std::cos(0.31 * t)),
            static_cast<float>(0.6 * std::sin(0.47 * t)),
            static_cast<float>(-0.3 * std::cos(0.23 * t)));
        ir[n] = math::Float4::Of(
            static_cast<float>(std::exp(-0.08 * t)),
            static_cast<float>(std::exp(-0.10 * t) * std::cos(0.2 * t)),
            static_cast<float>(n == 5 ? 1.0 : 0.0),
            static_cast<float>(std::exp(-0.06 * t) * std::sin(0.3 * t)));
    }
    std::array<spectral::RealFft4::Spectrum, 4> sSig{}, sIr{}, sAcc{};
    fft4.Forward(sig.data(), sSig.data());
    fft4.Forward(ir.data(), sIr.data());
    for (std::size_t l = 0; l < 4; ++l)
        spectral::RealFft4::MultiplyAccumulate(sSig[l], sIr[l], sAcc[l]);
    std::array<math::Float4, 128> convOut{};
    fft4.Inverse(sAcc.data(), convOut.data());

    for (std::size_t n = 0; n < 128; ++n)
    {
        for (int l = 0; l < 4; ++l)
        {
            double direct = 0.0;
            for (std::size_t m = 0; m < 64 && m <= n; ++m)
                if (n - m < 64)
                    direct += static_cast<double>(sig[n - m][l]) * static_cast<double>(ir[m][l]);
            CHECK(std::fabs(static_cast<double>(convOut[n][l]) - direct) < 1.0e-4);
        }
    }
}

void PrefixAverageAndFlatnessMatchDirectReference()
{
    static_assert(alignof(spectral::LogFrequencyAveragePlan<257>) <= 8);

    // Glasberg & Moore (1990) ERB reference values.
    CHECK(std::fabs(spectral::ErbBandwidthHz(0.0) - 24.7) < 1.0e-12);
    CHECK(std::fabs(spectral::ErbBandwidthHz(1000.0) - 132.639) < 1.0e-9);
    CHECK(std::fabs(spectral::ErbBandwidthHz(4000.0) - 456.456) < 1.0e-9);

    // Variable-width uniform box mean vs O(N^2) direct summation.
    constexpr std::size_t kN = 129;
    std::array<double, kN> src{};
    std::array<int, kN> lo{}, hi{};
    for (std::size_t k = 0; k < kN; ++k)
    {
        src[k] = 1.5 + std::sin(0.17 * static_cast<double>(k)) + 0.02 * static_cast<double>(k);
        const int hw = 1 + static_cast<int>(k / 12);
        lo[k] = static_cast<int>(k) > hw ? static_cast<int>(k) - hw : 0;
        hi[k] = (static_cast<int>(k) + hw + 1 < static_cast<int>(kN))
                    ? (static_cast<int>(k) + hw + 1)
                    : static_cast<int>(kN);
    }
    std::array<double, kN> boxOut{};
    std::array<double, kN + 1> prefix{};
    spectral::UniformBoxAverage(src.data(), boxOut.data(), prefix.data(), kN, lo.data(), hi.data());
    for (std::size_t k = 0; k < kN; ++k)
    {
        double direct = 0.0;
        for (int j = lo[k]; j < hi[k]; ++j)
            direct += src[static_cast<std::size_t>(j)];
        direct /= static_cast<double>(hi[k] - lo[k]);
        CHECK(std::fabs(boxOut[k] - direct) < 1.0e-12);
    }

    // LogFrequencyAveragePlan: constant-input invariance + stereo Double2 parity + direct check.
    auto plan = std::make_unique<spectral::LogFrequencyAveragePlan<257>>();
    plan->Prepare(kN, 48000.0, 256, 0.5, 1.5, 32.0, 0.2);
    CHECK(!plan->IsIdentity());

    std::array<double, kN> constIn{};
    constIn.fill(3.25);
    std::array<double, kN> constOut{};
    std::array<double, kN + 1> cum{};
    plan->Evaluate(constIn.data(), constOut.data(), cum.data(), false);
    for (std::size_t k = 0; k < kN; ++k)
        CHECK(std::fabs(constOut[k] - 3.25) < 1.0e-11);

    // Stereo Double2 path matches two independent scalar evaluations bit-for-bit/within 1e-13.
    std::array<double, kN> srcR{};
    std::array<math::Double2, kN> pairIn{}, pairOut{};
    std::array<math::Double2, kN + 1> pairCum{};
    for (std::size_t k = 0; k < kN; ++k)
    {
        srcR[k] = 2.0 + std::cos(0.29 * static_cast<double>(k));
        pairIn[k] = math::Double2::Of(src[k], srcR[k]);
    }
    std::array<double, kN> scalarOutL{}, scalarOutR{};
    plan->Evaluate(src.data(), scalarOutL.data(), cum.data(), false);
    plan->Evaluate(srcR.data(), scalarOutR.data(), cum.data(), false);
    plan->BuildWeightedPrefixPair(pairIn.data(), pairCum.data());
    plan->EvaluateFromPrefixPair(pairCum.data(), pairIn.data(), pairOut.data(), false);
    for (std::size_t k = 0; k < kN; ++k)
    {
        CHECK(std::fabs(pairOut[k][0] - scalarOutL[k]) < 1.0e-12);
        CHECK(std::fabs(pairOut[k][1] - scalarOutR[k]) < 1.0e-12);
    }

    // Sparse=true mode matches dense within tight interpolation tolerance on smooth input.
    std::array<double, kN> sparseOut{};
    std::array<math::Double2, kN> sparsePairOut{};
    plan->Evaluate(src.data(), sparseOut.data(), cum.data(), true);
    plan->EvaluateFromPrefixPair(pairCum.data(), pairIn.data(), sparsePairOut.data(), true);
    for (std::size_t k = 0; k < kN; ++k)
    {
        CHECK(std::isfinite(sparseOut[k]));
        CHECK(std::fabs(sparsePairOut[k][0] - sparseOut[k]) < 1.0e-12);
    }

    // S4 regression: NaN / +Inf in Double2 prefix builders must not poison downstream bins.
    {
        std::array<math::Double2, kN> dirtyPair = pairIn;
        dirtyPair[3] = math::Double2::Of(std::numeric_limits<double>::quiet_NaN(),
                                         std::numeric_limits<double>::infinity());
        plan->BuildWeightedPrefixPair(dirtyPair.data(), pairCum.data());
        plan->EvaluateFromPrefixPair(pairCum.data(), dirtyPair.data(), pairOut.data(), false);
        for (std::size_t k = 0; k < kN; ++k)
            CHECK(std::isfinite(pairOut[k][0]) && std::isfinite(pairOut[k][1]));
        CHECK(pairOut[50][0] > 0.5 && pairOut[50][1] > 0.5);

        std::array<math::Double2, kN + 1> pArith{}, pLog2{};
        spectral::BuildFlatnessPrefixesPair(dirtyPair.data(), pArith.data(), pLog2.data(), kN);
        const math::Double2 fl = spectral::EvaluateSpectralFlatnessPair(pArith.data(), pLog2.data(), 1, 80);
        CHECK(std::isfinite(fl[0]) && std::isfinite(fl[1]));
        CHECK(fl[0] >= 0.0 && fl[0] <= 1.0 && fl[1] >= 0.0 && fl[1] <= 1.0);
    }

    // Spectral flatness: white spectrum == 1.0, tonal spike << 0.05, arbitrary matches direct O(N^2).
    std::array<double, kN> flatPow{}, tonalPow{}, mixedPow{};
    flatPow.fill(2.5);
    tonalPow.fill(1.0e-6);
    tonalPow[40] = 100.0;
    for (std::size_t k = 0; k < kN; ++k)
        mixedPow[k] = 0.01 + std::pow(1.0 + std::sin(0.23 * static_cast<double>(k)), 4.0);

    std::array<double, kN + 1> aPre{}, lPre{};
    spectral::BuildFlatnessPrefixes(flatPow.data(), aPre.data(), lPre.data(), kN);
    CHECK(std::fabs(spectral::EvaluateSpectralFlatness(aPre.data(), lPre.data(), 10, 60) - 1.0) < 1.0e-12);

    spectral::BuildFlatnessPrefixes(tonalPow.data(), aPre.data(), lPre.data(), kN);
    CHECK(spectral::EvaluateSpectralFlatness(aPre.data(), lPre.data(), 20, 60) < 0.01);

    spectral::BuildFlatnessPrefixes(mixedPow.data(), aPre.data(), lPre.data(), kN);
    for (std::size_t a : { std::size_t(1), std::size_t(15), std::size_t(50) })
    {
        const std::size_t b = a + 35;
        const double got = spectral::EvaluateSpectralFlatness(aPre.data(), lPre.data(), a, b);
        double sumA = 0.0, sumLn = 0.0;
        for (std::size_t j = a; j < b; ++j)
        {
            const double v = mixedPow[j] + 1.0e-24;
            sumA += v;
            sumLn += std::log(v);
        }
        const double span = static_cast<double>(b - a);
        const double want = std::exp(sumLn / span) / (sumA / span + 1.0e-24);
        CHECK(std::fabs(got - want) < 1.0e-10);
    }

    // Stereo flatness matches scalar channels.
    std::array<math::Double2, kN> powPair{};
    for (std::size_t k = 0; k < kN; ++k)
        powPair[k] = math::Double2::Of(flatPow[k], tonalPow[k]);
    std::array<math::Double2, kN + 1> aPair{}, lPair{};
    spectral::BuildFlatnessPrefixesPair(powPair.data(), aPair.data(), lPair.data(), kN);
    const math::Double2 fl2 = spectral::EvaluateSpectralFlatnessPair(aPair.data(), lPair.data(), 20, 60);
    CHECK(std::fabs(fl2[0] - 1.0) < 1.0e-12);
    CHECK(fl2[1] < 0.01);
}

void MinPhaseCepstrumMatchesMagnitudeAndBeatsLinearPhaseGroupDelay()
{
    constexpr std::size_t kN = 512;
    constexpr std::size_t kBins = kN / 2 + 1;
    static_assert(alignof(spectral::MinPhaseCepstrum<kN>) <= 8);

    auto fft = std::make_unique<RealPairFft<kN>>();
    fft->Prepare(kN);
    auto cep = std::make_unique<spectral::MinPhaseCepstrum<kN>>();
    cep->Prepare(kN, 384, 32);

    // Channel 0: smooth resonant notch (-12 dB around bin 64).
    // Channel 1: smooth high-frequency rolloff shelf (-10 dB above bin 128).
    std::array<double, kBins> mag0{}, mag1{};
    for (std::size_t k = 0; k < kBins; ++k)
    {
        const double d = (static_cast<double>(k) - 64.0) / 14.0;
        const double notchDb = -12.0 * std::exp(-0.5 * d * d);
        mag0[k] = std::pow(10.0, notchDb / 20.0);

        const double x = static_cast<double>(k) / static_cast<double>(kBins - 1);
        const double shelfDb = -10.0 / (1.0 + std::exp(-10.0 * (x - 0.5)));
        mag1[k] = std::pow(10.0, shelfDb / 20.0);
    }

    // 1. Untruncated minimum-phase matches exact target magnitude to < 1e-12.
    std::array<double, kBins> h0Re{}, h0Im{}, h1Re{}, h1Im{};
    std::array<double, kN> ir0{}, ir1{};
    cep->SynthesizeStereo(*fft, mag0.data(), mag1.data(),
                          h0Re.data(), h0Im.data(), h1Re.data(), h1Im.data(),
                          false, ir0.data(), ir1.data());
    for (std::size_t k = 0; k < kBins; ++k)
    {
        const double got0 = std::hypot(h0Re[k], h0Im[k]);
        const double got1 = std::hypot(h1Re[k], h1Im[k]);
        CHECK(std::fabs(got0 - mag0[k]) < 1.0e-12);
        CHECK(std::fabs(got1 - mag1[k]) < 1.0e-12);
    }

    // 2. Truncated causal FIR: strictly zero for m >= 384, magnitude closely matches target.
    cep->SynthesizeStereo(*fft, mag0.data(), mag1.data(),
                          h0Re.data(), h0Im.data(), h1Re.data(), h1Im.data(),
                          true, ir0.data(), ir1.data());
    for (std::size_t m = 384; m < kN; ++m)
    {
        CHECK(ir0[m] == 0.0);
        CHECK(ir1[m] == 0.0);
    }
    double maxErrDb0 = 0.0;
    double maxErrDb1 = 0.0;
    for (std::size_t k = 0; k < kBins; ++k)
    {
        const double got0 = std::hypot(h0Re[k], h0Im[k]);
        const double got1 = std::hypot(h1Re[k], h1Im[k]);
        maxErrDb0 = std::fmax(maxErrDb0, std::fabs(20.0 * std::log10(got0 / mag0[k])));
        maxErrDb1 = std::fmax(maxErrDb1, std::fabs(20.0 * std::log10(got1 / mag1[k])));
    }
    CHECK(maxErrDb0 < 0.25);
    CHECK(maxErrDb1 < 0.25);

    // 3. Minimum-phase energy centroid is dramatically earlier than linear phase (centered at N/2 = 256).
    auto energyCentroid = [](const std::array<double, kN>& ir) {
        double num = 0.0, den = 0.0;
        for (std::size_t n = 0; n < kN; ++n)
        {
            const double e = ir[n] * ir[n];
            num += static_cast<double>(n) * e;
            den += e;
        }
        return num / den;
    };
    const double minCentroid0 = energyCentroid(ir0);
    const double minCentroid1 = energyCentroid(ir1);
    CHECK(minCentroid0 < 15.0);
    CHECK(minCentroid1 < 10.0);

    // Compare against linear-phase FIR of exact same magnitude (shifted to N/2 = 256).
    std::array<double, kBins> lpRe{}, lpIm{}, dummyRe{}, dummyIm{};
    for (std::size_t k = 0; k < kBins; ++k)
    {
        const double sign = (k & 1u) ? -1.0 : 1.0; // exp(-j * pi * k) = N/2 sample delay
        lpRe[k] = mag0[k] * sign;
        lpIm[k] = 0.0;
        dummyRe[k] = 1.0;
        dummyIm[k] = 0.0;
    }
    std::array<double, kN> lpIr{}, dummyIr{};
    fft->InversePair(lpRe.data(), lpIm.data(), dummyRe.data(), dummyIm.data(), lpIr.data(), dummyIr.data());
    const double linCentroid = energyCentroid(lpIr);
    CHECK(linCentroid > 240.0);
    CHECK(minCentroid0 * 15.0 < linCentroid);

    // 4. NaN / zero target magnitude sanitization remains finite.
    std::array<double, kBins> hostile{};
    hostile.fill(0.0);
    hostile[10] = std::numeric_limits<double>::quiet_NaN();
    cep->SynthesizeMono(*fft, hostile.data(), h0Re.data(), h0Im.data(), true, ir0.data());
    for (std::size_t k = 0; k < kBins; ++k)
        CHECK(std::isfinite(h0Re[k]) && std::isfinite(h0Im[k]));
}

void StereoWolaColaUnityPreEchoAndO1Reset()
{
    constexpr std::size_t kMaxN = 512;
    static_assert(alignof(spectral::StereoWola<kMaxN>) <= 8);
    auto wola = std::make_unique<spectral::StereoWola<kMaxN>>();

    // 1. Exact COLA unity reconstruction across 2x, 4x, and 8x overlap (both unity fast path and full FFT/IFFT).
    for (std::size_t overlap : { std::size_t(2), std::size_t(4), std::size_t(8) })
    {
        constexpr std::size_t kN = 256;
        wola->Prepare(kN, overlap);
        CHECK(wola->FftSize() == kN);
        CHECK(wola->OverlapFactor() == overlap);
        CHECK(wola->HopSize() == kN / overlap);
        CHECK(wola->LatencySamples() == kN);

        constexpr std::size_t kLen = 1600;
        std::vector<math::Double2> in(kLen);
        for (std::size_t n = 0; n < kLen; ++n)
        {
            const double t = static_cast<double>(n);
            in[n] = math::Double2::Of(
                0.5 * std::sin(0.11 * t) + 0.3 * std::cos(0.43 * t),
                -0.4 * std::cos(0.19 * t) + 0.35 * std::sin(0.67 * t));
        }

        // Full FFT -> IFFT identity across irregular chunks.
        std::vector<math::Double2> outFft(kLen + kN);
        const std::array<std::size_t, 5> chunks{ 1, 7, 31, 64, 137 };
        std::size_t cursor = 0;
        std::size_t cIdx = 0;
        while (cursor < kLen + kN)
        {
            const std::size_t take = std::min(chunks[cIdx % chunks.size()], (kLen + kN) - cursor);
            std::vector<math::Double2> blkIn(take, math::Double2::Splat(0.0));
            for (std::size_t i = 0; i < take; ++i)
                if (cursor + i < kLen)
                    blkIn[i] = in[cursor + i];
            wola->ProcessBlock(blkIn.data(), outFft.data() + cursor, take,
                               [](spectral::StereoWola<kMaxN>::HopFrame&) noexcept {});
            cursor += take;
            ++cIdx;
        }
        double maxErrFft = 0.0;
        for (std::size_t n = 0; n < kLen; ++n)
        {
            maxErrFft = std::fmax(maxErrFft, std::fabs(outFft[n + kN][0] - in[n][0]));
            maxErrFft = std::fmax(maxErrFft, std::fabs(outFft[n + kN][1] - in[n][1]));
        }
        CHECK(maxErrFft < 1.0e-12);

        // Unity fast path (zero IFFT).
        wola->Reset();
        std::vector<math::Double2> outUnity(kLen + kN);
        std::vector<math::Double2> padded(kLen + kN, math::Double2::Splat(0.0));
        for (std::size_t n = 0; n < kLen; ++n)
            padded[n] = in[n];
        wola->ProcessBlockUnity(padded.data(), outUnity.data(), padded.size());
        double maxErrUnity = 0.0;
        for (std::size_t n = 0; n < kLen; ++n)
        {
            maxErrUnity = std::fmax(maxErrUnity, std::fabs(outUnity[n + kN][0] - in[n][0]));
            maxErrUnity = std::fmax(maxErrUnity, std::fabs(outUnity[n + kN][1] - in[n][1]));
        }
        CHECK(maxErrUnity < 1.0e-12);
    }

    // 2. O(1) Reset() leaves zero stale leakage on immediate silence.
    wola->Prepare(256, 8);
    std::vector<math::Double2> loud(600, math::Double2::Of(0.9, -0.7));
    std::vector<math::Double2> tmp(600);
    wola->ProcessBlockUnity(loud.data(), tmp.data(), loud.size());
    wola->Reset();
    std::vector<math::Double2> zeros(600, math::Double2::Splat(0.0));
    std::vector<math::Double2> afterReset(600);
    wola->ProcessBlockUnity(zeros.data(), afterReset.data(), zeros.size());
    for (std::size_t n = 0; n < afterReset.size(); ++n)
        CHECK(afterReset[n][0] == 0.0 && afterReset[n][1] == 0.0);

    // 3. Silent fast path skips hops before pulse, wakes on pulse, AND re-enters silence after
    // trailing zeros so late hops are skipped (B3 regression).
    wola->Prepare(256, 8);
    wola->SetSkipSilentHops(true);
    int hopCalls = 0;
    wola->ProcessBlock(zeros.data(), tmp.data(), zeros.size(),
                       [&](spectral::StereoWola<kMaxN>::HopFrame&) noexcept { ++hopCalls; });
    CHECK(hopCalls == 0);
    CHECK(wola->IsSilent());
    std::vector<math::Double2> pulse(512, math::Double2::Splat(0.0));
    pulse[10] = math::Double2::Of(1.0, -0.5);
    std::vector<math::Double2> pulseOut(512);
    wola->ProcessBlock(pulse.data(), pulseOut.data(), pulse.size(),
                       [&](spectral::StereoWola<kMaxN>::HopFrame& f) noexcept {
                           ++hopCalls;
                           f.isUnity = true;
                       });
    CHECK(hopCalls > 0);
    CHECK(std::fabs(pulseOut[10 + 256][0] - 1.0) < 1.0e-12);
    CHECK(std::fabs(pulseOut[10 + 256][1] + 0.5) < 1.0e-12);

    // Feed trailing silence: WOLA must drain back to IsSilent() == true and skip late hops.
    std::vector<math::Double2> trail(2048, math::Double2::Splat(0.0));
    std::vector<math::Double2> trailOut(2048);
    wola->ProcessBlock(trail.data(), trailOut.data(), trail.size(),
                       [](spectral::StereoWola<kMaxN>::HopFrame& f) noexcept { f.isUnity = false; });
    CHECK(wola->IsSilent());
    int lateHops = 0;
    wola->ProcessBlock(trail.data(), trailOut.data(), trail.size(),
                       [&](spectral::StereoWola<kMaxN>::HopFrame&) noexcept { ++lateHops; });
    CHECK(lateHops == 0);
    CHECK(wola->IsSilent());

    // Wake cleanly again after silence re-entry.
    wola->ProcessBlock(pulse.data(), pulseOut.data(), pulse.size(),
                       [&](spectral::StereoWola<kMaxN>::HopFrame& f) noexcept {
                           ++lateHops;
                           f.isUnity = false;
                       });
    CHECK(lateHops > 0);
    CHECK(std::fabs(pulseOut[10 + 256][0] - 1.0) < 1.0e-12);
    CHECK(std::fabs(pulseOut[10 + 256][1] + 0.5) < 1.0e-12);

    // 4. Sub-frame transient pre-echo guard strongly suppresses pre-hit ringing
    // caused by a deep narrow spectral notch on a sharp impulse.
    constexpr std::size_t kPreN = 512;
    constexpr std::size_t kHitPos = 600;
    constexpr std::size_t kTotal = 1600;
    std::vector<math::Double2> transient(kTotal, math::Double2::Splat(0.0));
    transient[kHitPos] = math::Double2::Of(1.0, 1.0);
    for (std::size_t k = 1; k < 24; ++k)
        transient[kHitPos + k] = math::Double2::Splat(std::exp(-0.25 * static_cast<double>(k)) *
                                                      std::cos(0.7 * static_cast<double>(k)));

    auto runNotch = [&](bool enableGuard) {
        wola->Prepare(kPreN, 8);
        wola->SetSkipSilentHops(false);
        std::vector<math::Double2> out(kTotal);
        wola->ProcessBlock(transient.data(), out.data(), kTotal,
                           [&](spectral::StereoWola<kMaxN>::HopFrame& f) noexcept {
                               // Deep spectral notch spanning bins 40..90 creates strong linear-phase pre-ringing.
                               for (std::size_t k = 40; k <= 90 && k < f.halfBins; ++k)
                               {
                                   f.x0Re[k] *= 0.05;
                                   f.x0Im[k] *= 0.05;
                                   f.x1Re[k] *= 0.05;
                                   f.x1Im[k] *= 0.05;
                               }
                               f.enablePreEchoGuard = enableGuard;
                               f.heldPreKeep = 0.0;
                           });
        double preEnergy = 0.0;
        for (std::size_t n = kHitPos + kPreN - 128; n < kHitPos + kPreN - 2; ++n)
            preEnergy += out[n][0] * out[n][0];
        return preEnergy;
    };
    const double preUnguarded = runNotch(false);
    const double preGuarded = runNotch(true);
    CHECK(preUnguarded > 1.0e-3);
    CHECK(preGuarded < 0.05 * preUnguarded);

    // 5. NaN input sanitization stays finite.
    wola->Prepare(256, 4);
    std::vector<math::Double2> nanIn(512, math::Double2::Splat(std::numeric_limits<double>::quiet_NaN()));
    std::vector<math::Double2> nanOut(512);
    wola->ProcessBlockUnity(nanIn.data(), nanOut.data(), nanIn.size());
    for (const auto& s : nanOut)
        CHECK(std::isfinite(s[0]) && std::isfinite(s[1]));

    std::printf("Spectral: StereoWola, PrefixAverage, MinPhaseCepstrum & RealFft4 verified\n");
}

} // namespace

int main()
{
    ComplexFftMatchesDirectDft<float, 8>(1.0e-5);
    ComplexFftMatchesDirectDft<float, 64>(5.0e-5);
    ComplexFftMatchesDirectDft<double, 64>(1.0e-11);
    ComplexFftMatchesDirectDft<double, 256>(1.0e-11);

    UnorderedDftConvolutionMatchesDirectLinearConvolution<float, 128>(5.0e-5);
    UnorderedDftConvolutionMatchesDirectLinearConvolution<double, 128>(1.0e-11);

    RealFftMatchesComplexAndRoundTrip<float, 128>(5.0e-5);
    RealFftMatchesComplexAndRoundTrip<double, 256>(1.0e-11);

    RealPairFftMatchesComplexDftAcrossRuntimeSizes();
    WolaWindowsSatisfyColaAndPeakProperties();
    PartitionedConvolverMatchesDirectConvolution<float>(5.0e-5);
    PartitionedConvolverMatchesDirectConvolution<double>(1.0e-11);

    RealFft4MatchesScalarRealFft128();
    PrefixAverageAndFlatnessMatchDirectReference();
    MinPhaseCepstrumMatchesMagnitudeAndBeatsLinearPhaseGroupDelay();
    StereoWolaColaUnityPreEchoAndO1Reset();

    return protocodus::dsp::testing::Finish("ProtocodusDSP.Spectral");
}
