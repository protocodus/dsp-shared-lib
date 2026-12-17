// ProtocodusDSP.Spectral: ComplexFft, RealFft, Parseval energy, and
// unordered DIF/DIT convolution without bit-reversal permutations.

#include "Check.h"

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Spectral/ArbitraryFft.h"
#include "ProtocodusDSP/Spectral/Dct.h"
#include "ProtocodusDSP/Spectral/Descriptors.h"
#include "ProtocodusDSP/Spectral/Fft.h"
#include "ProtocodusDSP/Spectral/Goertzel.h"
#include "ProtocodusDSP/Spectral/MinPhaseCepstrum.h"
#include "ProtocodusDSP/Spectral/MixedRadixFft.h"
#include "ProtocodusDSP/Spectral/PitchDetector.h"
#include "ProtocodusDSP/Spectral/NonUniformConvolver.h"
#include "ProtocodusDSP/Spectral/PartitionedConvolver.h"
#include "ProtocodusDSP/Spectral/PrefixAverage.h"
#include "ProtocodusDSP/Spectral/RealFft4.h"
#include "ProtocodusDSP/Spectral/StereoWola.h"
#include "ProtocodusDSP/Spectral/UnbalancedTransport.h"
#include "ProtocodusDSP/Spectral/Windows.h"

#include <algorithm>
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

    // UniformBoxAveragePair: bit-exact / lane-exact parity with two scalar UniformBoxAverage calls,
    // including in-place aliasing, boundary clamping (hi <= lo / out-of-range), and NaN/Inf resilience.
    {
        std::array<double, kN> srcR{}, boxOutR{};
        std::array<math::Double2, kN> pairSrc{}, pairDst{};
        std::array<math::Double2, kN + 1> pairPrefix{};
        for (std::size_t k = 0; k < kN; ++k)
        {
            srcR[k] = 2.0 + std::cos(0.29 * static_cast<double>(k));
            pairSrc[k] = math::Double2::Of(src[k], srcR[k]);
        }
        spectral::UniformBoxAverage(srcR.data(), boxOutR.data(), prefix.data(), kN, lo.data(), hi.data());
        spectral::UniformBoxAveragePair(pairSrc.data(), pairDst.data(), pairPrefix.data(), kN, lo.data(), hi.data());
        for (std::size_t k = 0; k < kN; ++k)
        {
            CHECK(pairDst[k][0] == boxOut[k]);
            CHECK(pairDst[k][1] == boxOutR[k]);
        }

        // In-place aliasing + edge lo/hi bounds + non-finite inputs.
        std::array<math::Double2, kN> edgePair = pairSrc;
        edgePair[4] = math::Double2::Of(std::numeric_limits<double>::quiet_NaN(),
                                        std::numeric_limits<double>::infinity());
        std::array<double, kN> edgeL = src, edgeR = srcR;
        edgeL[4] = std::numeric_limits<double>::quiet_NaN();
        edgeR[4] = std::numeric_limits<double>::infinity();
        std::array<int, kN> edgeLo = lo, edgeHi = hi;
        edgeLo[0] = -5;
        edgeHi[0] = 3;
        edgeLo[1] = 10;
        edgeHi[1] = 10;
        edgeLo[kN - 1] = static_cast<int>(kN) - 2;
        edgeHi[kN - 1] = static_cast<int>(kN) + 20;
        spectral::UniformBoxAverage(edgeL.data(), edgeL.data(), prefix.data(), kN, edgeLo.data(), edgeHi.data());
        spectral::UniformBoxAverage(edgeR.data(), edgeR.data(), prefix.data(), kN, edgeLo.data(), edgeHi.data());
        spectral::UniformBoxAveragePair(edgePair.data(), edgePair.data(), pairPrefix.data(), kN, edgeLo.data(), edgeHi.data());
        for (std::size_t k = 0; k < kN; ++k)
        {
            CHECK(std::isfinite(edgePair[k][0]) && std::isfinite(edgePair[k][1]));
            CHECK(edgePair[k][0] == edgeL[k]);
            CHECK(edgePair[k][1] == edgeR[k]);
        }
        CHECK(edgePair[1][0] == 0.0 && edgePair[1][1] == 0.0);
        // Extreme 1e20 hot bin stays finite and does not poison subsequent clean passes.
        std::array<math::Double2, kN> hotPair = pairSrc;
        hotPair[2] = math::Double2::Of(1.0e20, -1.0e20);
        spectral::UniformBoxAveragePair(hotPair.data(), pairDst.data(), pairPrefix.data(), kN, lo.data(), hi.data());
        for (std::size_t k = 0; k < kN; ++k)
            CHECK(std::isfinite(pairDst[k][0]) && std::isfinite(pairDst[k][1]));
        spectral::UniformBoxAveragePair(pairSrc.data(), pairDst.data(), pairPrefix.data(), kN, lo.data(), hi.data());
        for (std::size_t k = 0; k < kN; ++k)
        {
            CHECK(pairDst[k][0] == boxOut[k]);
            CHECK(pairDst[k][1] == boxOutR[k]);
        }
        // count == 0 is a safe no-op.
        spectral::UniformBoxAveragePair(edgePair.data(), edgePair.data(), pairPrefix.data(), 0u, edgeLo.data(), edgeHi.data());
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

    // W6 regression: silence (64 zero bins, negative bins, or all-NaN bins) must report 0.0, not 0.5.
    {
        std::array<double, 64> zeroPow {};
        std::array<double, 65> zA {}, zL {};
        spectral::BuildFlatnessPrefixes(zeroPow.data(), zA.data(), zL.data(), 64);
        CHECK(spectral::EvaluateSpectralFlatness(zA.data(), zL.data(), 0, 64) == 0.0);

        std::array<math::Double2, 64> zeroPair {};
        for (std::size_t k = 0; k < 64; ++k)
            zeroPair[k] = math::Double2::Of(0.0, std::numeric_limits<double>::quiet_NaN());
        std::array<math::Double2, 65> zpA {}, zpL {};
        spectral::BuildFlatnessPrefixesPair(zeroPair.data(), zpA.data(), zpL.data(), 64);
        const math::Double2 zFl = spectral::EvaluateSpectralFlatnessPair(zpA.data(), zpL.data(), 0, 64);
        CHECK(zFl[0] == 0.0 && zFl[1] == 0.0);
    }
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

void WindowsMatchHarrisNuttallSidelobesAndMetrics()
{
    constexpr std::size_t kWinN = 256;
    constexpr std::size_t kPadN = 4096; // 16x zero-padding for accurate sidelobe measurement
    auto fft = std::make_unique<ComplexFft<double, kPadN>>();

    auto measurePeakSidelobeDb = [&](const std::array<double, kWinN>& win, double mainLobeBins) {
        std::array<double, kPadN> re {};
        std::array<double, kPadN> im {};
        for (std::size_t i = 0; i < kWinN; ++i)
            re[i] = win[i];
        fft->Forward(re.data(), im.data());
        const double dcMag = std::hypot(re[0], im[0]);
        CHECK(dcMag > 0.0);
        const std::size_t startBin = static_cast<std::size_t>(std::ceil(mainLobeBins * (kPadN / kWinN)));
        double maxSide = 0.0;
        for (std::size_t k = startBin; k <= kPadN / 2; ++k)
        {
            const double mag = std::hypot(re[k], im[k]);
            if (mag > maxSide)
                maxSide = mag;
        }
        return 20.0 * std::log10(std::max(maxSide / dcMag, 1.0e-15));
    };

    // Symmetry check (symmetric mode: w[i] == w[N-1-i]; periodic mode: w[i] == w[N-i] for i >= 1).
    const spectral::WindowType allTypes[] = {
        spectral::WindowType::Rectangular,
        spectral::WindowType::Bartlett,
        spectral::WindowType::Hann,
        spectral::WindowType::SqrtHann,
        spectral::WindowType::Hamming,
        spectral::WindowType::Blackman,
        spectral::WindowType::BlackmanHarris4,
        spectral::WindowType::BlackmanNuttall4,
        spectral::WindowType::FlatTop,
        spectral::WindowType::Kaiser,
        spectral::WindowType::Tukey,
    };
    for (auto type : allTypes)
    {
        std::array<double, kWinN> sym {};
        const double symSum = spectral::BuildWindow(type, sym.data(), kWinN, false);
        CHECK(std::isfinite(symSum));
        double checkSum = 0.0;
        for (std::size_t i = 0; i < kWinN; ++i)
        {
            CHECK(std::isfinite(sym[i]));
            checkSum += sym[i];
            CHECK(std::fabs(sym[i] - sym[kWinN - 1 - i]) < 1.0e-13);
        }
        CHECK(std::fabs(checkSum - symSum) < 1.0e-12);

        std::array<double, kWinN> per {};
        const double perSum = spectral::BuildWindow(type, per.data(), kWinN, true);
        CHECK(std::isfinite(perSum));
        for (std::size_t i = 1; i < kWinN; ++i)
            CHECK(std::fabs(per[i] - per[kWinN - i]) < 1.0e-13);
    }

    // Coherent gain, ENBW, and sidelobe checks against Harris (1978) / Nuttall (1981) / Heinzel (2002).
    std::array<double, kWinN> w {};

    spectral::BuildWindow(spectral::WindowType::Rectangular, w.data(), kWinN, true);
    CHECK(std::fabs(spectral::CoherentGain(w.data(), kWinN) - 1.0) < 1.0e-12);
    CHECK(std::fabs(spectral::EquivalentNoiseBandwidth(w.data(), kWinN) - 1.0) < 1.0e-12);

    spectral::BuildWindow(spectral::WindowType::Bartlett, w.data(), kWinN, true);
    CHECK(std::fabs(spectral::CoherentGain(w.data(), kWinN) - 0.5) < 1.0e-12);
    CHECK(std::fabs(spectral::EquivalentNoiseBandwidth(w.data(), kWinN) - (4.0 / 3.0)) < 1.0e-3);

    spectral::BuildWindow(spectral::WindowType::Hann, w.data(), kWinN, true);
    CHECK(std::fabs(spectral::CoherentGain(w.data(), kWinN) - 0.5) < 1.0e-12);
    CHECK(std::fabs(spectral::EquivalentNoiseBandwidth(w.data(), kWinN) - 1.5) < 1.0e-12);
    CHECK(measurePeakSidelobeDb(w, 2.0) < -31.0);

    spectral::BuildWindow(spectral::WindowType::SqrtHann, w.data(), kWinN, true);
    CHECK(std::fabs(spectral::CoherentGain(w.data(), kWinN) - (2.0 / math::kPi)) < 1.0e-4);
    CHECK(std::fabs(spectral::EquivalentNoiseBandwidth(w.data(), kWinN) - (math::kPi * math::kPi / 8.0)) < 1.0e-3);

    spectral::BuildWindow(spectral::WindowType::Hamming, w.data(), kWinN, true);
    CHECK(std::fabs(spectral::CoherentGain(w.data(), kWinN) - 0.54) < 1.0e-12);
    CHECK(std::fabs(spectral::EquivalentNoiseBandwidth(w.data(), kWinN) - 1.3628257887517147) < 1.0e-10);
    CHECK(measurePeakSidelobeDb(w, 2.0) < -42.0);

    spectral::BuildWindow(spectral::WindowType::Blackman, w.data(), kWinN, true);
    CHECK(std::fabs(spectral::CoherentGain(w.data(), kWinN) - 0.42) < 1.0e-12);
    CHECK(std::fabs(spectral::EquivalentNoiseBandwidth(w.data(), kWinN) - 1.7267573696145125) < 1.0e-10);
    CHECK(measurePeakSidelobeDb(w, 3.0) < -57.0);

    spectral::BuildWindow(spectral::WindowType::BlackmanHarris4, w.data(), kWinN, true);
    CHECK(std::fabs(spectral::CoherentGain(w.data(), kWinN) - 0.35875) < 1.0e-12);
    CHECK(std::fabs(spectral::EquivalentNoiseBandwidth(w.data(), kWinN) - 2.0043529329172295) < 1.0e-8);
    CHECK(measurePeakSidelobeDb(w, 4.0) < -91.0);

    spectral::BuildWindow(spectral::WindowType::BlackmanNuttall4, w.data(), kWinN, true);
    CHECK(std::fabs(spectral::CoherentGain(w.data(), kWinN) - 0.3635819) < 1.0e-12);
    // Exact ENBW = (a0^2 + 0.5*(a1^2 + a2^2 + a3^2)) / a0^2 = 1.9761092851647788.
    CHECK(std::fabs(spectral::EquivalentNoiseBandwidth(w.data(), kWinN) - 1.9761092851647788) < 1.0e-10);
    CHECK(measurePeakSidelobeDb(w, 4.0) < -97.0);

    // FlatTop: verify -93 dB sidelobes AND < 0.015 dB amplitude calibration across fractional bin offset.
    spectral::BuildWindow(spectral::WindowType::FlatTop, w.data(), kWinN, true);
    const double ftCg = spectral::CoherentGain(w.data(), kWinN);
    CHECK(std::fabs(ftCg - 0.21557895) < 1.0e-10);
    CHECK(std::fabs(spectral::EquivalentNoiseBandwidth(w.data(), kWinN) - 3.770241) < 1.0e-4);
    CHECK(measurePeakSidelobeDb(w, 5.0) < -92.0);
    {
        auto toneFft = std::make_unique<ComplexFft<double, kWinN>>();
        std::array<double, kWinN> re {};
        std::array<double, kWinN> im {};
        constexpr double kAmp = 1.75;
        constexpr double kFracBin = 24.5; // worst-case half-bin scalloping
        for (std::size_t n = 0; n < kWinN; ++n)
            re[n] = kAmp * std::cos(kTwoPi * kFracBin * static_cast<double>(n) / static_cast<double>(kWinN)) * w[n];
        toneFft->Forward(re.data(), im.data());
        const double peakBin = std::max(std::hypot(re[24], im[24]), std::hypot(re[25], im[25]));
        const double estAmp = 2.0 * peakBin / (static_cast<double>(kWinN) * ftCg);
        const double errDb = std::fabs(20.0 * std::log10(estAmp / kAmp));
        CHECK(errDb < 0.015);
    }

    // Kaiser: beta=0 -> Rectangular; beta=14 -> deep sidelobes < -105 dB; non-finite/huge beta stays finite.
    spectral::BuildKaiserWindow(w.data(), kWinN, 0.0, false);
    for (double v : w)
        CHECK(std::fabs(v - 1.0) < 1.0e-14);
    spectral::BuildKaiserWindow(w.data(), kWinN, 14.0, true);
    CHECK(measurePeakSidelobeDb(w, 5.5) < -105.0);
    spectral::BuildKaiserWindow(w.data(), kWinN, std::numeric_limits<double>::quiet_NaN(), true);
    for (double v : w)
        CHECK(std::isfinite(v));
    spectral::BuildKaiserWindow(w.data(), kWinN, 1.0e6, true);
    for (double v : w)
        CHECK(std::isfinite(v));

    // Tukey: alpha=0 -> Rectangular, alpha=1 -> Hann, alpha=0.5 flat plateau == 1.0.
    std::array<double, kWinN> hannRef {};
    spectral::BuildWindow(spectral::WindowType::Hann, hannRef.data(), kWinN, false);
    spectral::BuildTukeyWindow(w.data(), kWinN, 1.0, false);
    for (std::size_t i = 0; i < kWinN; ++i)
        CHECK(std::fabs(w[i] - hannRef[i]) < 1.0e-14);
    spectral::BuildTukeyWindow(w.data(), kWinN, 0.0, false);
    for (double v : w)
        CHECK(std::fabs(v - 1.0) < 1.0e-14);
    spectral::BuildTukeyWindow(w.data(), kWinN, 0.5, false);
    for (std::size_t i = kWinN / 3; i < (2 * kWinN) / 3; ++i)
        CHECK(std::fabs(w[i] - 1.0) < 1.0e-14);

    // ApplyWindow aliasing safety & edge cases (size 0/1, NaN in metrics).
    std::array<double, kWinN> buf {};
    for (std::size_t i = 0; i < kWinN; ++i)
        buf[i] = 2.0;
    spectral::ApplyWindow(buf.data(), w.data(), buf.data(), kWinN);
    for (std::size_t i = 0; i < kWinN; ++i)
        CHECK(std::fabs(buf[i] - 2.0 * w[i]) < 1.0e-14);

    // Canonical Hann/SqrtHann parity between BuildWindow and BuildHannWindow/BuildSqrtHannWindow
    std::array<double, kWinN> wDirect {};
    for (bool per : {true, false})
    {
        CHECK(spectral::BuildWindow(spectral::WindowType::Hann, w.data(), kWinN, per)
              == spectral::BuildHannWindow(wDirect.data(), kWinN, per));
        for (std::size_t i = 0; i < kWinN; ++i)
            CHECK(w[i] == wDirect[i]);
        CHECK(spectral::BuildWindow(spectral::WindowType::SqrtHann, w.data(), kWinN, per)
              == spectral::BuildSqrtHannWindow(wDirect.data(), kWinN, 1.0, per));
        for (std::size_t i = 0; i < kWinN; ++i)
            CHECK(w[i] == wDirect[i]);
    }
    // Aligned NaN beta handling between BuildKaiserWindow and BuildWindow(Kaiser)
    spectral::BuildKaiserWindow(w.data(), kWinN, std::numeric_limits<double>::quiet_NaN(), true);
    spectral::BuildWindow(spectral::WindowType::Kaiser, wDirect.data(), kWinN, true, std::numeric_limits<double>::quiet_NaN());
    for (std::size_t i = 0; i < kWinN; ++i)
        CHECK(w[i] == wDirect[i]);

    // All 11 window types return 1.0 (ENBW == 1.0) for size == 1 in both periodic & symmetric modes
    for (spectral::WindowType wt : allTypes)
    {
        for (bool per : {true, false})
        {
            double single = -1.0;
            CHECK(spectral::BuildWindow(wt, &single, 1, per) == 1.0);
            CHECK(single == 1.0);
            CHECK(std::fabs(spectral::EquivalentNoiseBandwidth(&single, 1) - 1.0) < 1.0e-14);
        }
    }
    CHECK(spectral::BuildWindow<double>(spectral::WindowType::Hann, nullptr, 16) == 0.0);
    const double nanBuf[2] = {std::numeric_limits<double>::quiet_NaN(), 1.0};
    CHECK(std::isfinite(spectral::CoherentGain(nanBuf, 2)));
    CHECK(std::isfinite(spectral::EquivalentNoiseBandwidth(nanBuf, 2)));

    // W6 regression: exact bit-for-bit mirror symmetry for float & double windows (including
    // BlackmanNuttall4 N=1024 periodic=false: 0/1024 mirror mismatches) and SkewedHann non-finite guards.
    {
        for (std::size_t n : { std::size_t(1024), std::size_t(1025) })
        {
            std::vector<float> wf(n);
            std::vector<double> wd(n);
            for (auto type : allTypes)
            {
                const double sfSym = spectral::BuildWindow(type, wf.data(), n, false);
                const double sdSym = spectral::BuildWindow(type, wd.data(), n, false);
                CHECK(std::isfinite(sfSym) && std::isfinite(sdSym));
                std::size_t floatMismatches = 0;
                std::size_t doubleMismatches = 0;
                for (std::size_t i = 0; i < n; ++i)
                {
                    if (wf[i] != wf[n - 1 - i]) ++floatMismatches;
                    if (wd[i] != wd[n - 1 - i]) ++doubleMismatches;
                }
                CHECK(floatMismatches == 0);
                CHECK(doubleMismatches == 0);

                const double sfPer = spectral::BuildWindow(type, wf.data(), n, true);
                const double sdPer = spectral::BuildWindow(type, wd.data(), n, true);
                CHECK(std::isfinite(sfPer) && std::isfinite(sdPer));
                for (std::size_t i = 1; i < n; ++i)
                {
                    CHECK(wf[i] == wf[n - i]);
                    CHECK(wd[i] == wd[n - i]);
                }
            }
        }
        const double dNan = std::numeric_limits<double>::quiet_NaN();
        const double dInf = std::numeric_limits<double>::infinity();
        std::array<float, 64> skf {};
        for (double badPeak : { dNan, dInf, -dInf })
            for (double badExp : { dNan, dInf, -dInf, -2.0 })
            {
                const double s = spectral::BuildSkewedHannWindow(skf.data(), skf.size(), badPeak, badExp);
                CHECK(std::isfinite(s) && s > 0.0);
                for (float v : skf)
                    CHECK(std::isfinite(v) && v >= 0.0f && v <= 1.0f);
            }
    }

    // Float4 SIMD window path parity vs double across all 11 types and non-multiple-of-4 sizes.
    for (std::size_t winLen : {std::size_t(17), std::size_t(64), std::size_t(255)})
    {
        std::vector<double> refD(winLen);
        std::vector<float> gotF(winLen);
        for (auto type : allTypes)
        {
            for (bool per : {true, false})
            {
                const double sumD = spectral::BuildWindow(type, refD.data(), winLen, per);
                const double sumF = spectral::BuildWindow(type, gotF.data(), winLen, per);
                CHECK(std::isfinite(sumF));
                CHECK(std::fabs(sumF - sumD) < 1.0e-4 * static_cast<double>(winLen));
                for (std::size_t i = 0; i < winLen; ++i)
                    CHECK(std::fabs(static_cast<double>(gotF[i]) - refD[i]) < 5.0e-6);
            }
        }
        const double skD = spectral::BuildSkewedHannWindow(refD.data(), winLen);
        const double skF = spectral::BuildSkewedHannWindow(gotF.data(), winLen);
        CHECK(std::fabs(skF - skD) < 1.0e-4 * static_cast<double>(winLen));
        for (std::size_t i = 0; i < winLen; ++i)
            CHECK(std::fabs(static_cast<double>(gotF[i]) - refD[i]) < 5.0e-6);
    }

    std::printf("Spectral: Windows (11 types, sidelobes, CG/ENBW) verified\n");
}

void GoertzelMatchesDirectDtftIntegerAndFractionalBins()
{
    auto directDtft = [](const std::vector<double>& x, double normFreq) {
        std::complex<double> acc(0.0, 0.0);
        for (std::size_t n = 0; n < x.size(); ++n)
        {
            const double angle = -kTwoPi * normFreq * static_cast<double>(n);
            acc += x[n] * std::polar(1.0, angle);
        }
        return acc;
    };

    // 1. Test integer bin, non-integer fractional bin, low-freq near DC, and near-Nyquist
    // across odd and even lengths and 8 kHz / 48 kHz / 192 kHz sample rates.
    struct Case
    {
        double sampleRate;
        double targetHz;
        std::size_t count;
    };
    const Case cases[] = {
        {48000.0, 48000.0 * 13.0 / 256.0, 256},  // exact integer bin
        {48000.0, 48000.0 * 13.37 / 257.0, 257}, // fractional bin, odd length
        {8000.0, 697.0, 205},                    // DTMF fractional bin at 8 kHz
        {192000.0, 12.5, 4096},                  // very low normalized freq (checks cancellation)
        {192000.0, 192000.0 * 0.495, 64},        // near Nyquist
        {48000.0, 1000.0, 1},                    // single sample
    };

    spectral::GoertzelDetector det;
    for (const auto& c : cases)
    {
        std::vector<double> x(c.count);
        for (std::size_t n = 0; n < c.count; ++n)
        {
            const double t = static_cast<double>(n);
            x[n] = 0.7 * std::cos(kTwoPi * (c.targetHz / c.sampleRate) * t + 0.35) +
                   0.3 * std::sin(0.41 * t) - 0.15 * std::cos(1.23 * t);
        }

        // Verify SetTargetFrequency BEFORE Prepare(sampleRate) works identically.
        det.SetTargetFrequency(c.targetHz);
        det.Prepare(c.sampleRate);
        det.ProcessBlock(x.data(), x.size());

        const math::Complex got = det.Result();
        const std::complex<double> ref = directDtft(x, c.targetHz / c.sampleRate);
        const double scale = std::max(1.0, std::abs(ref));
        CHECK(std::fabs(got.re - ref.real()) < 1.0e-12 * scale);
        CHECK(std::fabs(got.im - ref.imag()) < 1.0e-12 * scale);
        CHECK(std::fabs(det.Magnitude() - std::abs(ref)) < 1.0e-12 * scale);
        CHECK(std::fabs(det.Power() - std::norm(ref)) < 1.0e-11 * scale * scale);
        CHECK(std::fabs(det.NormalizedMagnitude() - std::abs(ref) / static_cast<double>(c.count)) < 1.0e-12 * scale);
    }

    // 2. GoertzelDetectorPair (Double2) matches two independent scalar detectors on
    // both dual-frequency mono and 2-channel stereo inputs.
    constexpr std::size_t kLen = 512;
    std::vector<double> mono(kLen);
    std::vector<math::Double2> stereo(kLen);
    for (std::size_t n = 0; n < kLen; ++n)
    {
        const double t = static_cast<double>(n);
        mono[n] = 0.6 * std::sin(kTwoPi * 697.0 * t / 48000.0) + 0.5 * std::cos(kTwoPi * 1209.0 * t / 48000.0);
        stereo[n] = math::Double2::Of(mono[n], 0.8 * std::sin(kTwoPi * 1209.0 * t / 48000.0 + 0.9));
    }

    spectral::GoertzelDetectorPair pair;
    pair.SetTargetFrequencies(697.0, 1209.0);
    pair.Prepare(48000.0);
    pair.ProcessBlock(mono.data(), kLen);

    const std::complex<double> ref0 = directDtft(mono, 697.0 / 48000.0);
    const std::complex<double> ref1 = directDtft(mono, 1209.0 / 48000.0);
    math::Complex p0, p1;
    pair.ResultPair(p0, p1);
    CHECK(std::fabs(p0.re - ref0.real()) < 1.0e-10 * std::abs(ref0));
    CHECK(std::fabs(p0.im - ref0.imag()) < 1.0e-10 * std::abs(ref0));
    CHECK(std::fabs(p1.re - ref1.real()) < 1.0e-10 * std::abs(ref1));
    CHECK(std::fabs(p1.im - ref1.imag()) < 1.0e-10 * std::abs(ref1));

    // Stereo 2-channel check
    pair.Reset();
    pair.ProcessBlock(stereo.data(), kLen);
    std::vector<double> ch1(kLen);
    for (std::size_t n = 0; n < kLen; ++n)
        ch1[n] = stereo[n][1];
    const std::complex<double> refStereo1 = directDtft(ch1, 1209.0 / 48000.0);
    CHECK(std::fabs(pair.Result(1).re - refStereo1.real()) < 1.0e-10 * std::abs(refStereo1));
    CHECK(std::fabs(pair.Result(1).im - refStereo1.imag()) < 1.0e-10 * std::abs(refStereo1));

    // Dual-frequency lane parity (one lane near DC, one lane near Nyquist -> tests mixed sigma signs).
    spectral::GoertzelDetectorPair mixedPair;
    mixedPair.Prepare(192000.0, 12.5, 192000.0 * 0.495);
    mixedPair.ProcessBlock(mono.data(), kLen);
    const std::complex<double> refLow = directDtft(mono, 12.5 / 192000.0);
    const std::complex<double> refHigh = directDtft(mono, 0.495);
    CHECK(std::fabs(mixedPair.Result(0).re - refLow.real()) < 1.0e-12 * std::max(1.0, std::abs(refLow)));
    CHECK(std::fabs(mixedPair.Result(0).im - refLow.imag()) < 1.0e-12 * std::max(1.0, std::abs(refLow)));
    CHECK(std::fabs(mixedPair.Result(1).re - refHigh.real()) < 1.0e-12 * std::max(1.0, std::abs(refHigh)));
    CHECK(std::fabs(mixedPair.Result(1).im - refHigh.imag()) < 1.0e-12 * std::max(1.0, std::abs(refHigh)));

    // 3. Adversarial: NaN / Inf / +36 dBFS / 1e20f / bad sample rates + O(1) Reset() equivalence.
    spectral::GoertzelDetector dirty;
    dirty.Prepare(0.0, std::numeric_limits<double>::quiet_NaN());
    dirty.ProcessSample(std::numeric_limits<double>::quiet_NaN());
    dirty.ProcessSample(std::numeric_limits<double>::infinity());
    dirty.ProcessSample(-std::numeric_limits<double>::infinity());
    dirty.ProcessSample(1.0e20);
    CHECK(math::IsFinite(dirty.Result()));
    CHECK(std::isfinite(dirty.Power()));

    dirty.Prepare(48000.0, 1000.0);
    dirty.ProcessSample(std::numeric_limits<double>::quiet_NaN());
    dirty.ProcessSample(64.0); // +36 dBFS
    dirty.Reset();
    CHECK(dirty.IsSilent());
    CHECK(dirty.SampleCount() == 0);

    spectral::GoertzelDetector fresh;
    fresh.Prepare(48000.0, 1000.0);
    dirty.ProcessBlock(mono.data(), kLen);
    fresh.ProcessBlock(mono.data(), kLen);
    CHECK(dirty.Result() == fresh.Result());

    pair.ProcessSample(math::Double2::Of(std::numeric_limits<double>::quiet_NaN(),
                                         std::numeric_limits<double>::infinity()));
    CHECK(math::IsFinite(pair.Result(0)) && math::IsFinite(pair.Result(1)));
    pair.Reset();
    CHECK(pair.IsSilent());

    // 4. Multiples of fs wrap normFreq into [-0.5, 0.5] so SinCosTurns(normFreq * N) stays accurate.
    spectral::GoertzelDetector baseDyadic, wrapped;
    baseDyadic.Prepare(48000.0, 1500.0); // 1500 / 48000 = 1/32 (exact dyadic fraction)
    wrapped.Prepare(48000.0, 1500.0 + 16.0 * 48000.0);
    CHECK(std::fabs(wrapped.NormalizedFrequency()) <= 0.5);
    CHECK(wrapped.NormalizedFrequency() == baseDyadic.NormalizedFrequency());
    baseDyadic.ProcessBlock(mono.data(), kLen);
    wrapped.ProcessBlock(mono.data(), kLen);
    CHECK(wrapped.Result() == baseDyadic.Result());
    wrapped.SetNormalizedFrequency(1000.0 / 48000.0 + 100000.0);
    CHECK(std::fabs(wrapped.NormalizedFrequency()) <= 0.5);
    CHECK(std::fabs(wrapped.NormalizedFrequency() - (1000.0 / 48000.0)) < 1.0e-10);

    std::printf("Spectral: GoertzelDetector & GoertzelDetectorPair verified\n");
}

template <typename T, std::size_t Size>
void DctMatchesDirectMatrixAndRoundTrips(double tolerance)
{
    auto dct = std::make_unique<spectral::Dct<T, Size>>();
    std::array<T, Size> input {};
    for (std::size_t n = 0; n < Size; ++n)
    {
        const double t = static_cast<double>(n);
        input[n] = static_cast<T>(0.65 * std::sin(0.29 * t) - 0.35 * std::cos(0.73 * t) + 0.2 * std::sin(1.41 * t));
    }

    // Independent O(N^2) direct DCT-II & DCT-III reference.
    std::array<double, Size> refUnscaled {};
    std::array<double, Size> refOrtho {};
    const double nD = static_cast<double>(Size);
    for (std::size_t k = 0; k < Size; ++k)
    {
        double sum = 0.0;
        for (std::size_t n = 0; n < Size; ++n)
        {
            const double angle = math::kPi * (2.0 * static_cast<double>(n) + 1.0) * static_cast<double>(k) / (2.0 * nD);
            sum += static_cast<double>(input[n]) * std::cos(angle);
        }
        refUnscaled[k] = sum;
        const double alpha = (k == 0) ? std::sqrt(1.0 / nD) : std::sqrt(2.0 / nD);
        refOrtho[k] = alpha * sum;
    }

    // 1. Unscaled forward + inverse roundtrip (including in-place aliasing).
    std::array<T, Size> coeffs = input;
    dct->Forward(coeffs.data(), coeffs.data(), spectral::DctNorm::Unscaled);
    for (std::size_t k = 0; k < Size; ++k)
        CHECK(std::fabs(static_cast<double>(coeffs[k]) - refUnscaled[k]) < tolerance * nD);

    std::array<T, Size> back = coeffs;
    dct->Inverse(back.data(), back.data(), spectral::DctNorm::Unscaled);
    for (std::size_t n = 0; n < Size; ++n)
        CHECK(std::fabs(static_cast<double>(back[n]) - static_cast<double>(input[n])) < tolerance);

    // 2. Orthonormal forward + Parseval energy + inverse roundtrip.
    dct->Forward(input.data(), coeffs.data(), spectral::DctNorm::Ortho);
    double timeE = 0.0;
    double dctE = 0.0;
    for (std::size_t k = 0; k < Size; ++k)
    {
        CHECK(std::fabs(static_cast<double>(coeffs[k]) - refOrtho[k]) < tolerance * std::sqrt(nD));
        timeE += static_cast<double>(input[k]) * static_cast<double>(input[k]);
        dctE += static_cast<double>(coeffs[k]) * static_cast<double>(coeffs[k]);
    }
    CHECK(std::fabs(dctE - timeE) < tolerance * nD);

    dct->Inverse(coeffs.data(), back.data(), spectral::DctNorm::Ortho);
    for (std::size_t n = 0; n < Size; ++n)
        CHECK(std::fabs(static_cast<double>(back[n]) - static_cast<double>(input[n])) < tolerance);

    // 3. NaN / Inf sanitization stays finite.
    std::array<T, Size> nanIn {};
    nanIn.fill(std::numeric_limits<T>::quiet_NaN());
    nanIn[0] = std::numeric_limits<T>::infinity();
    std::array<T, Size> nanOut {};
    dct->Forward(nanIn.data(), nanOut.data());
    for (T v : nanOut)
        CHECK(std::isfinite(static_cast<double>(v)));
    dct->Inverse(nanIn.data(), nanOut.data());
    for (T v : nanOut)
        CHECK(std::isfinite(static_cast<double>(v)));
}

template <typename T, std::size_t BlockSize>
void MdctMatchesDirectMatrixAndTdacPerfectReconstruction(double tolerance)
{
    constexpr std::size_t kHop = BlockSize / 2;
    auto mdct = std::make_unique<spectral::Mdct<T, BlockSize>>();

    for (auto winType : {spectral::MdctWindow::Sine, spectral::MdctWindow::Kbd})
    {
        mdct->Prepare(winType, 4.0);

        // 1. Verify Princen-Bradley window conditions: symmetry + w[n]^2 + w[n+M]^2 == 1.
        const T* w = mdct->Window();
        for (std::size_t n = 0; n < kHop; ++n)
        {
            CHECK(std::fabs(static_cast<double>(w[n]) - static_cast<double>(w[BlockSize - 1 - n])) < tolerance);
            const double pSum = static_cast<double>(w[n]) * static_cast<double>(w[n]) +
                                static_cast<double>(w[n + kHop]) * static_cast<double>(w[n + kHop]);
            CHECK(std::fabs(pSum - 1.0) < tolerance);
        }

        // 2. Verify block Forward & Inverse against independent O(N^2) direct cosine matrix.
        std::array<T, BlockSize> frame {};
        for (std::size_t n = 0; n < BlockSize; ++n)
            frame[n] = static_cast<T>(0.7 * std::sin(0.21 * static_cast<double>(n)) +
                                      0.3 * std::cos(0.83 * static_cast<double>(n)));

        std::array<T, kHop> spec {};
        mdct->Forward(frame.data(), spec.data(), true);

        const double mD = static_cast<double>(kHop);
        for (std::size_t k = 0; k < kHop; ++k)
        {
            double ref = 0.0;
            for (std::size_t n = 0; n < BlockSize; ++n)
            {
                const double angle = (math::kPi / mD) * (static_cast<double>(n) + 0.5 + 0.5 * mD) *
                                     (static_cast<double>(k) + 0.5);
                ref += static_cast<double>(frame[n]) * static_cast<double>(w[n]) * std::cos(angle);
            }
            CHECK(std::fabs(static_cast<double>(spec[k]) - ref) < tolerance * mD);
        }

        std::array<T, BlockSize> imdctOut {};
        mdct->Inverse(spec.data(), imdctOut.data(), false);
        for (std::size_t n = 0; n < BlockSize; ++n)
        {
            double ref = 0.0;
            for (std::size_t k = 0; k < kHop; ++k)
            {
                const double angle = (math::kPi / mD) * (static_cast<double>(n) + 0.5 + 0.5 * mD) *
                                     (static_cast<double>(k) + 0.5);
                ref += static_cast<double>(spec[k]) * std::cos(angle);
            }
            ref *= (2.0 / mD);
            CHECK(std::fabs(static_cast<double>(imdctOut[n]) - ref) < tolerance * mD);
        }

        // 3. Verify exact streaming TDAC perfect reconstruction across 12 consecutive hops.
        constexpr std::size_t kHops = 12;
        constexpr std::size_t kTotal = kHops * kHop;
        std::vector<T> signal(kTotal);
        for (std::size_t n = 0; n < kTotal; ++n)
        {
            const double t = static_cast<double>(n);
            signal[n] = static_cast<T>(0.55 * std::sin(0.13 * t) + 0.35 * std::cos(0.47 * t) -
                                       0.2 * std::sin(1.11 * t));
        }

        auto runStream = [&](spectral::Mdct<T, BlockSize>& m) {
            std::vector<T> reconstructed(kTotal, T(0));
            std::array<T, kHop> bins {};
            for (std::size_t h = 0; h < kHops; ++h)
            {
                m.ForwardHop(signal.data() + h * kHop, bins.data());
                m.InverseHop(bins.data(), reconstructed.data() + h * kHop);
            }
            return reconstructed;
        };

        const auto recon = runStream(*mdct);
        const std::size_t latency = mdct->LatencySamples();
        CHECK(latency == kHop);
        for (std::size_t n = latency; n < kTotal; ++n)
            CHECK(std::fabs(static_cast<double>(recon[n]) - static_cast<double>(signal[n - latency])) < tolerance);

        // 4. NaN / +Inf / 1e20 injection followed by O(1) Reset() matches fresh instance bit-for-bit.
        std::array<T, kHop> poison {};
        poison.fill(std::numeric_limits<T>::quiet_NaN());
        poison[0] = std::numeric_limits<T>::infinity();
        std::array<T, kHop> poisonBins {};
        std::array<T, kHop> poisonOut {};
        mdct->ForwardHop(poison.data(), poisonBins.data());
        mdct->InverseHop(poisonBins.data(), poisonOut.data());
        for (T v : poisonOut)
            CHECK(std::isfinite(static_cast<double>(v)));

        mdct->Reset();
        CHECK(mdct->IsSilent());
        const auto afterReset = runStream(*mdct);
        CHECK(!mdct->IsSilent());

        // Post-pulse silence re-entry: drains back to IsSilent() == true within 2 zero hops.
        std::array<T, kHop> zeroHop {};
        std::array<T, kHop> drainBins {};
        std::array<T, kHop> drainOut {};
        mdct->ForwardHop(zeroHop.data(), drainBins.data());
        mdct->InverseHop(drainBins.data(), drainOut.data());
        mdct->ForwardHop(zeroHop.data(), drainBins.data());
        mdct->InverseHop(drainBins.data(), drainOut.data());
        CHECK(mdct->IsSilent());
        // Subsequent zero hop produces exact zero output.
        mdct->ForwardHop(zeroHop.data(), drainBins.data());
        mdct->InverseHop(drainBins.data(), drainOut.data());
        for (T v : drainOut)
            CHECK(v == T(0));

        auto fresh = std::make_unique<spectral::Mdct<T, BlockSize>>();
        fresh->Prepare(winType, 4.0);
        CHECK(fresh->IsSilent());
        const auto fromFresh = runStream(*fresh);
        for (std::size_t n = 0; n < kTotal; ++n)
            CHECK(afterReset[n] == fromFresh[n]);
    }
}

template <typename T, std::size_t MaxSize>
void ArbitraryFftMatchesDirectDftAndRoundTrips(std::size_t size, double tolerance, bool fullDirectDft)
{
    auto fft = std::make_unique<spectral::ArbitraryFft<T, MaxSize>>();
    CHECK(!fft->Prepare(0));
    CHECK(!fft->Prepare(MaxSize + 1));
    CHECK(fft->Prepare(size));
    CHECK(fft->Size() == size);

    std::vector<T> inRe(size);
    std::vector<T> inIm(size);
    for (std::size_t n = 0; n < size; ++n)
    {
        const double t = static_cast<double>(n);
        inRe[n] = static_cast<T>(0.65 * std::sin(0.27 * t) + 0.35 * std::cos(1.09 * t));
        inIm[n] = static_cast<T>(-0.4 * std::cos(0.51 * t) + 0.25 * std::sin(0.83 * t));
    }

    std::vector<T> specRe = inRe;
    std::vector<T> specIm = inIm;
    fft->Forward(specRe.data(), specIm.data());

    // Verify Parseval energy & direct O(N^2) DFT (all bins for <= 512, strided spot bins for 3072).
    double timeEnergy = 0.0;
    double freqEnergy = 0.0;
    const std::size_t kStride = fullDirectDft ? 1 : std::max<std::size_t>(1, size / 24);
    for (std::size_t k = 0; k < size; ++k)
    {
        timeEnergy += static_cast<double>(inRe[k]) * inRe[k] + static_cast<double>(inIm[k]) * inIm[k];
        freqEnergy += static_cast<double>(specRe[k]) * specRe[k] + static_cast<double>(specIm[k]) * specIm[k];
        if (k % kStride == 0 || k + 1 == size)
        {
            std::complex<double> ref(0.0, 0.0);
            for (std::size_t n = 0; n < size; ++n)
            {
                const double angle = -kTwoPi * static_cast<double>(k * n) / static_cast<double>(size);
                ref += std::complex<double>(inRe[n], inIm[n]) * std::polar(1.0, angle);
            }
            CHECK(std::fabs(static_cast<double>(specRe[k]) - ref.real()) < tolerance * static_cast<double>(size));
            CHECK(std::fabs(static_cast<double>(specIm[k]) - ref.imag()) < tolerance * static_cast<double>(size));
        }
    }
    CHECK(std::fabs(freqEnergy / static_cast<double>(size) - timeEnergy) < tolerance * static_cast<double>(size) * 2.0);

    // Exact inverse roundtrip.
    fft->Inverse(specRe.data(), specIm.data());
    for (std::size_t n = 0; n < size; ++n)
    {
        CHECK(std::fabs(static_cast<double>(specRe[n]) - static_cast<double>(inRe[n])) < tolerance * 4.0);
        CHECK(std::fabs(static_cast<double>(specIm[n]) - static_cast<double>(inIm[n])) < tolerance * 4.0);
    }

    // Convenience real-input roundtrip + NaN sanitization.
    std::vector<T> realSpecRe(size), realSpecIm(size), realBack(size);
    fft->ForwardReal(inRe.data(), realSpecRe.data(), realSpecIm.data());
    fft->InverseReal(realSpecRe.data(), realSpecIm.data(), realBack.data());
    for (std::size_t n = 0; n < size; ++n)
        CHECK(std::fabs(static_cast<double>(realBack[n]) - static_cast<double>(inRe[n])) < tolerance * 4.0);

    std::vector<T> nanRe(size, std::numeric_limits<T>::quiet_NaN());
    std::vector<T> nanIm(size, std::numeric_limits<T>::infinity());
    fft->Forward(nanRe.data(), nanIm.data());
    for (std::size_t n = 0; n < size; ++n)
        CHECK(std::isfinite(static_cast<double>(nanRe[n])) && std::isfinite(static_cast<double>(nanIm[n])));
}

template <typename T>
void NonUniformConvolverMatchesDirectConvolution(double tolerance)
{
    // BaseBlock = 16 -> Head [0,16), Tier 0 [16,64), Tier 1 [64,256), Tier 2 [256, 1024).
    constexpr std::size_t kBase = 16;
    constexpr std::size_t kMaxIr = 1024;
    constexpr std::size_t kIrLen = 777; // Non-power-of-two spanning all 4 tiers!
    constexpr std::size_t kSignalLen = 1900;

    auto conv = std::make_unique<spectral::NonUniformConvolver<T, kBase, kMaxIr>>();
    static_assert(alignof(spectral::NonUniformConvolver<T, kBase, kMaxIr>) <= 8,
                  "NonUniformConvolver alignment exceeds Rack heap");
    CHECK(conv->LatencySamples() == 0);
    CHECK(conv->IsSilent());

    std::vector<T> ir(kIrLen);
    for (std::size_t i = 0; i < kIrLen; ++i)
    {
        const double t = static_cast<double>(i);
        ir[i] = static_cast<T>(std::exp(-0.004 * t) * (0.65 * std::cos(0.19 * t) - 0.35 * std::sin(0.53 * t)));
    }

    // Verify SetImpulseResponse before explicit Prepare() is preserved.
    CHECK(conv->SetImpulseResponse(ir.data(), ir.size()));
    conv->Prepare();
    CHECK(conv->ImpulseLength() == kIrLen);
    CHECK(conv->Tier0Partitions() == 3);
    CHECK(conv->Tier1Partitions() == 3);
    CHECK(conv->Tier2Partitions() == 3); // ceil((777 - 256) / 256) = 3

    std::vector<T> input(kSignalLen);
    for (std::size_t n = 0; n < kSignalLen; ++n)
    {
        const double t = static_cast<double>(n);
        input[n] = static_cast<T>(0.55 * std::sin(0.11 * t) + 0.35 * std::cos(0.37 * t) - 0.2 * std::sin(0.91 * t));
    }

    // Exact time-domain direct convolution reference (zero latency).
    std::vector<double> ref(kSignalLen, 0.0);
    for (std::size_t n = 0; n < kSignalLen; ++n)
    {
        const std::size_t maxK = std::min(n + 1, kIrLen);
        double acc = 0.0;
        for (std::size_t k = 0; k < maxK; ++k)
            acc += static_cast<double>(ir[k]) * static_cast<double>(input[n - k]);
        ref[n] = acc;
    }

    // 1. Variable DAW block sizes (1, 7, 64, 513) with in-place aliasing input == output.
    std::vector<T> out = input;
    const std::size_t chunks[] = {1, 7, 64, 513, 19, 128, 10000};
    std::size_t pos = 0;
    std::size_t cIdx = 0;
    while (pos < kSignalLen)
    {
        const std::size_t step = std::min(chunks[cIdx % 7], kSignalLen - pos);
        conv->ProcessBlock(out.data() + pos, out.data() + pos, step);
        pos += step;
        ++cIdx;
    }

    for (std::size_t n = 0; n < kSignalLen; ++n)
        CHECK(std::fabs(static_cast<double>(out[n]) - ref[n]) < tolerance);

    // 2. Adversarial NaN / Inf / +36 dBFS / 1e20 spike injection + full FDL drain -> exact 0.0 when IsSilent().
    CHECK(std::isfinite(static_cast<double>(conv->ProcessSample(std::numeric_limits<T>::quiet_NaN()))));
    CHECK(std::isfinite(static_cast<double>(conv->ProcessSample(std::numeric_limits<T>::infinity()))));
    CHECK(std::isfinite(static_cast<double>(conv->ProcessSample(-std::numeric_limits<T>::infinity()))));
    CHECK(std::isfinite(static_cast<double>(conv->ProcessSample(static_cast<T>(64.0))))); // +36 dBFS
    CHECK(std::isfinite(static_cast<double>(conv->ProcessSample(static_cast<T>(1.0e20)))));
    CHECK(!conv->IsSilent());
    // Must stay non-silent until full multi-tier FDL drain completes (>= (P_t + 2) * B_t).
    const std::size_t horizon = conv->SilenceHorizonSamples();
    CHECK(horizon >= kIrLen);
    for (std::size_t n = 0; n + 1 < horizon; ++n)
    {
        CHECK(std::isfinite(static_cast<double>(conv->ProcessSample(T(0)))));
        CHECK(!conv->IsSilent());
    }
    CHECK(conv->ProcessSample(T(0)) == T(0));
    CHECK(conv->IsSilent()); // Post-pulse silence re-entry!
    // Once IsSilent() is true, zero input must emit exact 0.0 (zero FFT FDL leakage!).
    for (std::size_t n = 0; n < 128; ++n)
        CHECK(conv->ProcessSample(T(0)) == T(0));

    // Reset() must be bit-identical to a freshly prepared instance.
    conv->Reset();
    CHECK(conv->IsSilent());
    std::vector<T> afterReset(kSignalLen, T(0));
    conv->ProcessBlock(input.data(), afterReset.data(), kSignalLen);

    auto fresh = std::make_unique<spectral::NonUniformConvolver<T, kBase, kMaxIr>>();
    fresh->SetImpulseResponse(ir.data(), ir.size());
    std::vector<T> fromFresh(kSignalLen, T(0));
    fresh->ProcessBlock(input.data(), fromFresh.data(), kSignalLen);
    for (std::size_t n = 0; n < kSignalLen; ++n)
        CHECK(afterReset[n] == fromFresh[n]);

    // 3. Short IR (< BaseBlock) uses direct head only and matches exact convolution.
    std::vector<T> shortIr(10);
    for (std::size_t i = 0; i < shortIr.size(); ++i)
        shortIr[i] = static_cast<T>(1.0 / static_cast<double>(i + 1));
    conv->SetImpulseResponse(shortIr.data(), shortIr.size());
    CHECK(conv->Tier0Partitions() == 0 && conv->Tier1Partitions() == 0 && conv->Tier2Partitions() == 0);
    for (std::size_t n = 0; n < 64; ++n)
    {
        const T y = conv->ProcessSample(input[n]);
        double expected = 0.0;
        for (std::size_t k = 0; k <= n && k < shortIr.size(); ++k)
            expected += static_cast<double>(shortIr[k]) * static_cast<double>(input[n - k]);
        CHECK(std::fabs(static_cast<double>(y) - expected) < tolerance);
    }
}

void PsychophysicalScalesAndSpectralDescriptorsMatchClosedForms()
{
    // 1. Bark (Traunmuller 1990): roundtrip across all 3 piecewise regions + published anchors.
    const double testFreqs[] = {20.0, 50.0, 100.0, 440.0, 1000.0, 3500.0, 8000.0, 15500.0, 20000.0};
    double prevBark = -1.0;
    for (double f : testFreqs)
    {
        const double b = spectral::HzToBark(f);
        CHECK(std::isfinite(b) && b > prevBark);
        prevBark = b;
        const double fBack = spectral::BarkToHz(b);
        CHECK(std::fabs(fBack - f) < 1.0e-10 * f);
    }
    CHECK(std::fabs(spectral::HzToBark(100.0) - 0.9557) < 1.0e-3);
    CHECK(std::fabs(spectral::HzToBark(1000.0) - 8.5274) < 1.0e-3);
    CHECK(std::fabs(spectral::HzToBark(15500.0) - 23.968) < 1.0e-2);

    // 2. ERB-rate (Glasberg & Moore 1990): exact formula + small-argument roundtrip.
    const double erbFreqs[] = {0.001, 1.0, 20.0, 100.0, 1000.0, 10000.0, 96000.0};
    for (double f : erbFreqs)
    {
        const double e = spectral::HzToErbRate(f);
        const double refE = 21.4 * std::log10(0.00437 * f + 1.0);
        CHECK(std::fabs(e - refE) < 1.0e-12 * std::max(1.0, refE));
        const double fBack = spectral::ErbRateToHz(e);
        CHECK(std::fabs(fBack - f) < 1.0e-11 * std::max(1.0, f));
    }

    // 3. Mel (HTK & Slaney): exact roundtrips + 1 kHz anchor + Slaney continuity.
    for (double f : erbFreqs)
    {
        const double mHtk = spectral::HzToMel(f, spectral::MelScale::Htk);
        const double refHtk = 2595.0 * std::log10(1.0 + f / 700.0);
        CHECK(std::fabs(mHtk - refHtk) < 1.0e-11 * std::max(1.0, refHtk));
        CHECK(std::fabs(spectral::MelToHz(mHtk, spectral::MelScale::Htk) - f) < 1.0e-11 * std::max(1.0, f));

        const double mSlaney = spectral::HzToMel(f, spectral::MelScale::Slaney);
        CHECK(std::fabs(spectral::MelToHz(mSlaney, spectral::MelScale::Slaney) - f) < 1.0e-11 * std::max(1.0, f));
    }
    CHECK(std::fabs(spectral::HzToMel(1000.0, spectral::MelScale::Htk) - 999.985) < 0.05);
    CHECK(std::fabs(spectral::HzToMel(1000.0, spectral::MelScale::Slaney) - 15.0) < 1.0e-13);
    CHECK(std::fabs(spectral::MelToHz(15.0, spectral::MelScale::Slaney) - 1000.0) < 1.0e-12);

    // Non-finite / negative / extreme scale guards.
    const double badVals[] = {
        -100.0, 0.0, std::numeric_limits<double>::quiet_NaN(),
        std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()};
    for (double v : badVals)
    {
        CHECK(spectral::HzToBark(v) == 0.0);
        CHECK(spectral::BarkToHz(v) == 0.0);
        CHECK(spectral::HzToErbRate(v) == 0.0);
        CHECK(spectral::ErbRateToHz(v) == 0.0);
        CHECK(spectral::HzToMel(v, spectral::MelScale::Htk) == 0.0);
        CHECK(spectral::MelToHz(v, spectral::MelScale::Htk) == 0.0);
        CHECK(spectral::HzToMel(v, spectral::MelScale::Slaney) == 0.0);
        CHECK(spectral::MelToHz(v, spectral::MelScale::Slaney) == 0.0);
    }
    CHECK(std::isfinite(spectral::BarkToHz(1000.0)) && spectral::BarkToHz(1000.0) > 0.0);
    CHECK(std::isfinite(spectral::ErbRateToHz(1000.0)) && spectral::ErbRateToHz(1000.0) > 0.0);
    CHECK(std::isfinite(spectral::MelToHz(100000.0, spectral::MelScale::Htk)));
    CHECK(std::isfinite(spectral::MelToHz(100000.0, spectral::MelScale::Slaney)));

    // 4. Spectral descriptors: pure tone, white spectrum, linear tilt, Gaussian, flux, silence, NaN.
    constexpr std::size_t kBins = 513;
    constexpr double kFs = 48000.0;
    const double binHz = (0.5 * kFs) / static_cast<double>(kBins - 1);

    // 4a. Pure tone at bin 50.
    std::array<double, kBins> tone {};
    tone[50] = 3.5;
    const auto toneM = spectral::ComputeSpectralMoments(tone.data(), kBins, kFs);
    CHECK(std::fabs(toneM.centroidHz - 50.0 * binHz) < 1.0e-11);
    CHECK(toneM.spreadHz == 0.0);
    CHECK(toneM.skewness == 0.0);
    CHECK(toneM.kurtosis == 0.0);
    CHECK(std::fabs(spectral::SpectralRolloff(tone.data(), kBins, kFs, 0.85) - 50.0 * binHz) < 1.0e-11);
    CHECK(std::fabs(spectral::SpectralCrest(tone.data(), kBins) - static_cast<double>(kBins)) < 1.0e-11);
    CHECK(spectral::SpectralFlatness(tone.data(), kBins) < 1.0e-10);

    // 4b. Flat white spectrum.
    std::array<double, kBins> white {};
    white.fill(2.0);
    const auto whiteM = spectral::ComputeSpectralMoments(white.data(), kBins, kFs);
    const double expectedSpread = (0.5 * kFs) / std::sqrt(12.0);
    CHECK(std::fabs(whiteM.centroidHz - 0.25 * kFs) < 1.0e-10);
    CHECK(std::fabs(whiteM.spreadHz - expectedSpread) < 15.0); // discrete uniform grid correction O(1/K)
    CHECK(std::fabs(whiteM.skewness) < 1.0e-12);
    CHECK(std::fabs(whiteM.kurtosis - 1.8) < 1.0e-2);
    CHECK(std::fabs(spectral::SpectralRolloff(white.data(), kBins, kFs, 0.85) - 0.85 * 0.5 * kFs) <= binHz);
    CHECK(std::fabs(spectral::SpectralSlope(white.data(), kBins, kFs)) < 1.0e-15);
    CHECK(std::fabs(spectral::SpectralCrest(white.data(), kBins) - 1.0) < 1.0e-13);
    CHECK(std::fabs(spectral::SpectralFlatness(white.data(), kBins) - 1.0) < 1.0e-13);

    // 4c. Linearly rising & falling spectra (level-invariant slope).
    std::array<double, kBins> rising {}, rising2x {}, falling {};
    for (std::size_t k = 0; k < kBins; ++k)
    {
        rising[k] = static_cast<double>(k + 1);
        rising2x[k] = 2.0 * rising[k];
        falling[k] = static_cast<double>(kBins - k);
    }
    const double sRise = spectral::SpectralSlope(rising.data(), kBins, kFs);
    const double sRise2x = spectral::SpectralSlope(rising2x.data(), kBins, kFs);
    const double sFall = spectral::SpectralSlope(falling.data(), kBins, kFs);
    CHECK(sRise > 0.0);
    CHECK(sFall < 0.0);
    CHECK(std::fabs(sRise - sRise2x) < 1.0e-15);
    CHECK(std::fabs(sRise + sFall) < 1.0e-15);

    // 4d. Gaussian-shaped spectrum -> kurtosis ~ 3.0, skewness ~ 0.0.
    std::array<double, kBins> gauss {};
    for (std::size_t k = 0; k < kBins; ++k)
    {
        const double z = (static_cast<double>(k) - 256.0) / 32.0;
        gauss[k] = std::exp(-0.5 * z * z);
    }
    const auto gaussM = spectral::ComputeSpectralMoments(gauss.data(), kBins, kFs);
    CHECK(std::fabs(gaussM.skewness) < 1.0e-11);
    CHECK(std::fabs(gaussM.kurtosis - 3.0) < 1.0e-3);

    // 4e. SpectralFlux L2 / L1 / half-wave rectification.
    const double frameA[4] = {1.0, 2.0, 5.0, 1.0};
    const double frameB[4] = {4.0, 2.0, 1.0, 5.0}; // diffs: +3, 0, -4, +4
    CHECK(spectral::SpectralFlux(frameA, frameA, 4) == 0.0);
    CHECK(std::fabs(spectral::SpectralFlux(frameB, frameA, 4, false, spectral::FluxNorm::L2) - std::sqrt(41.0)) < 1.0e-13);
    CHECK(std::fabs(spectral::SpectralFlux(frameB, frameA, 4, true, spectral::FluxNorm::L2) - 5.0) < 1.0e-13);
    CHECK(std::fabs(spectral::SpectralFlux(frameB, frameA, 4, true, spectral::FluxNorm::L1) - 7.0) < 1.0e-13);
    CHECK(spectral::SpectralFlux(frameA, frameB, 4, true) > 0.0);
    const double quietFrame[4] = {0.5, 1.0, 0.5, 0.5};
    CHECK(spectral::SpectralFlux(quietFrame, frameB, 4, true) == 0.0);

    // 4f. Silence and NaN / Inf safety (flatness on silence MUST be 0.0, not 1.0).
    std::array<double, kBins> silent {};
    const auto silM = spectral::ComputeSpectralMoments(silent.data(), kBins, kFs);
    CHECK(silM.centroidHz == 0.0 && silM.spreadHz == 0.0 && silM.skewness == 0.0 && silM.kurtosis == 0.0);
    CHECK(spectral::SpectralRolloff(silent.data(), kBins, kFs) == 0.0);
    CHECK(spectral::SpectralSlope(silent.data(), kBins, kFs) == 0.0);
    CHECK(spectral::SpectralCrest(silent.data(), kBins) == 0.0);
    CHECK(spectral::SpectralFlatness(silent.data(), kBins) == 0.0);

    std::array<double, 8> poisoned {};
    poisoned.fill(std::numeric_limits<double>::quiet_NaN());
    poisoned[0] = std::numeric_limits<double>::infinity();
    poisoned[1] = -5.0;
    const auto pM = spectral::ComputeSpectralMoments(poisoned.data(), 8, kFs);
    CHECK(pM.centroidHz == 0.0 && pM.spreadHz == 0.0 && pM.skewness == 0.0 && pM.kurtosis == 0.0);
    CHECK(spectral::SpectralRolloff(poisoned.data(), 8, kFs) == 0.0);
    CHECK(spectral::SpectralSlope(poisoned.data(), 8, kFs) == 0.0);
    CHECK(spectral::SpectralCrest(poisoned.data(), 8) == 0.0);
    CHECK(spectral::SpectralFlatness(poisoned.data(), 8) == 0.0);
    CHECK(spectral::SpectralFlux(poisoned.data(), poisoned.data(), 8) == 0.0);

    // Float4 SIMD SpectralFlatness parity vs double across odd/even sizes, subnormals, NaN/Inf, and tiny floor.
    for (std::size_t n : {std::size_t(17), std::size_t(255), std::size_t(257)})
    {
        std::vector<double> dSpec(n);
        std::vector<float> fSpec(n);
        for (std::size_t k = 0; k < n; ++k)
        {
            const float val = 0.01f + std::exp(-static_cast<float>(k) / 40.0f);
            fSpec[k] = val;
            dSpec[k] = static_cast<double>(val);
        }
        fSpec[3] = std::numeric_limits<float>::quiet_NaN();
        dSpec[3] = std::numeric_limits<double>::quiet_NaN();
        fSpec[5] = -2.0f;
        dSpec[5] = -2.0;
        fSpec[7] = std::numeric_limits<float>::infinity();
        dSpec[7] = std::numeric_limits<double>::infinity();
        const double sfF = spectral::SpectralFlatness(fSpec.data(), n);
        const double sfD = spectral::SpectralFlatness(dSpec.data(), n);
        CHECK(std::isfinite(sfF) && std::fabs(sfF - sfD) < 1.0e-5);
        // Tiny floor below 1e-30 exercises scalar fallback cleanly.
        const double sfTinyF = spectral::SpectralFlatness(fSpec.data(), n, 1.0e-35);
        const double sfTinyD = spectral::SpectralFlatness(dSpec.data(), n, 1.0e-35);
        CHECK(std::isfinite(sfTinyF) && std::fabs(sfTinyF - sfTinyD) < 1.0e-5);
    }

    std::printf("Spectral: Descriptors (Bark/ERB/Mel + MPEG-7) verified\n");
}

template <typename T>
void PartitionedConvolverO1ResetAndNanIr()
{
    constexpr std::size_t kBlock = 32;
    constexpr std::size_t kParts = 4;
    using Conv = PartitionedConvolver<T, kBlock, kParts>;

    auto fresh = std::make_unique<Conv>();
    auto reused = std::make_unique<Conv>();
    CHECK(fresh->Prepare(kBlock));
    CHECK(reused->Prepare(kBlock));

    std::vector<T> ir(kBlock * 3 + 7);
    for (std::size_t i = 0; i < ir.size(); ++i)
        ir[i] = static_cast<T>(std::exp(-0.04 * static_cast<double>(i)) * std::cos(0.37 * static_cast<double>(i)));

    CHECK(fresh->SetImpulseResponse(ir.data(), ir.size()));
    CHECK(reused->SetImpulseResponse(ir.data(), ir.size()));

    // Dirty all partitions of `reused` via ProcessSample + ProcessPartition.
    for (std::size_t i = 0; i < kBlock * 6; ++i)
        (void)reused->ProcessSample(static_cast<T>(0.8 * std::sin(0.29 * static_cast<double>(i))));

    // O(1) Reset() must be bit-exact vs fresh instance for ProcessSample / ProcessBlock.
    reused->Reset();
    for (std::size_t i = 0; i < kBlock * 5; ++i)
    {
        const T x = static_cast<T>((i == 0 ? 1.0 : 0.35 * std::sin(0.19 * static_cast<double>(i))));
        const T yf = fresh->ProcessSample(x);
        const T yr = reused->ProcessSample(x);
        CHECK(yf == yr);
    }

    // Also verify bit-exact O(1) Reset() for ProcessPartition.
    auto freshP = std::make_unique<Conv>();
    auto reusedP = std::make_unique<Conv>();
    CHECK(freshP->Prepare(kBlock));
    CHECK(reusedP->Prepare(kBlock));
    CHECK(freshP->SetImpulseResponse(ir.data(), ir.size()));
    CHECK(reusedP->SetImpulseResponse(ir.data(), ir.size()));

    std::array<T, kBlock> dirtyIn {}, dirtyOut {};
    for (std::size_t b = 0; b < 6; ++b)
    {
        for (std::size_t i = 0; i < kBlock; ++i)
            dirtyIn[i] = static_cast<T>(0.9 * std::cos(0.31 * static_cast<double>(b * kBlock + i)));
        reusedP->ProcessPartition(dirtyIn.data(), dirtyOut.data());
    }
    reusedP->Reset();
    for (std::size_t b = 0; b < 5; ++b)
    {
        std::array<T, kBlock> in {}, outF {}, outR {};
        for (std::size_t i = 0; i < kBlock; ++i)
            in[i] = static_cast<T>(0.4 * std::sin(0.13 * static_cast<double>(b * kBlock + i + 1)));
        freshP->ProcessPartition(in.data(), outF.data());
        reusedP->ProcessPartition(in.data(), outR.data());
        for (std::size_t i = 0; i < kBlock; ++i)
            CHECK(outF[i] == outR[i]);
    }

    // NaN / +-Inf taps in SetImpulseResponse are sanitized to 0, and non-finite inputs stay finite.
    const T tNan = std::numeric_limits<T>::quiet_NaN();
    const T tInf = std::numeric_limits<T>::infinity();
    std::vector<T> dirtyIr = ir;
    std::vector<T> cleanIr = ir;
    dirtyIr[0] = tNan;
    dirtyIr[kBlock + 3] = tInf;
    dirtyIr[2 * kBlock + 5] = -tInf;
    cleanIr[0] = T(0);
    cleanIr[kBlock + 3] = T(0);
    cleanIr[2 * kBlock + 5] = T(0);

    auto cDirty = std::make_unique<Conv>();
    auto cClean = std::make_unique<Conv>();
    CHECK(cDirty->Prepare(kBlock) && cClean->Prepare(kBlock));
    CHECK(cDirty->SetImpulseResponse(dirtyIr.data(), dirtyIr.size()));
    CHECK(cClean->SetImpulseResponse(cleanIr.data(), cleanIr.size()));
    for (std::size_t i = 0; i < kBlock * 4; ++i)
    {
        const T x = static_cast<T>(i == 0 ? 1.0 : 0.25 * std::sin(0.21 * static_cast<double>(i)));
        const T yd = cDirty->ProcessSample(x);
        const T yc = cClean->ProcessSample(x);
        CHECK(std::isfinite(yd) && yd == yc);
    }

    // Non-finite audio samples during ProcessSample & ProcessPartition never poison subsequent output.
    CHECK(std::isfinite(cDirty->ProcessSample(tNan)));
    CHECK(std::isfinite(cDirty->ProcessSample(tInf)));
    CHECK(std::isfinite(cDirty->ProcessSample(-tInf)));
    for (std::size_t i = 0; i < kBlock * 3; ++i)
        CHECK(std::isfinite(cDirty->ProcessSample(static_cast<T>(0.1))));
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
    PartitionedConvolverO1ResetAndNanIr<float>();
    PartitionedConvolverO1ResetAndNanIr<double>();

    RealFft4MatchesScalarRealFft128();
    PrefixAverageAndFlatnessMatchDirectReference();
    MinPhaseCepstrumMatchesMagnitudeAndBeatsLinearPhaseGroupDelay();
    StereoWolaColaUnityPreEchoAndO1Reset();

    WindowsMatchHarrisNuttallSidelobesAndMetrics();
    GoertzelMatchesDirectDtftIntegerAndFractionalBins();
    DctMatchesDirectMatrixAndRoundTrips<float, 64>(5.0e-5);
    DctMatchesDirectMatrixAndRoundTrips<double, 64>(1.0e-12);
    DctMatchesDirectMatrixAndRoundTrips<double, 256>(1.0e-12);
    MdctMatchesDirectMatrixAndTdacPerfectReconstruction<float, 128>(5.0e-5);
    MdctMatchesDirectMatrixAndTdacPerfectReconstruction<double, 64>(1.0e-12);
    MdctMatchesDirectMatrixAndTdacPerfectReconstruction<double, 256>(1.0e-12);
    std::printf("Spectral: Dct & Mdct (TDAC Sine/KBD) verified\n");

    ArbitraryFftMatchesDirectDftAndRoundTrips<double, 512>(1, 1.0e-12, true);
    ArbitraryFftMatchesDirectDftAndRoundTrips<double, 512>(7, 1.0e-11, true);
    ArbitraryFftMatchesDirectDftAndRoundTrips<double, 512>(13, 1.0e-11, true);
    ArbitraryFftMatchesDirectDftAndRoundTrips<double, 512>(64, 1.0e-11, true);
    ArbitraryFftMatchesDirectDftAndRoundTrips<double, 512>(127, 1.0e-11, true);
    ArbitraryFftMatchesDirectDftAndRoundTrips<double, 512>(257, 1.0e-11, true);
    ArbitraryFftMatchesDirectDftAndRoundTrips<double, 512>(480, 1.0e-11, true);
    ArbitraryFftMatchesDirectDftAndRoundTrips<float, 512>(127, 5.0e-4, true);
    ArbitraryFftMatchesDirectDftAndRoundTrips<float, 512>(480, 5.0e-4, true);
    ArbitraryFftMatchesDirectDftAndRoundTrips<double, 1536>(960, 1.0e-10, false);
    ArbitraryFftMatchesDirectDftAndRoundTrips<double, 1536>(1536, 1.0e-10, false);
    ArbitraryFftMatchesDirectDftAndRoundTrips<double, 3072>(3072, 1.0e-10, false);
    std::printf("Spectral: ArbitraryFft (Bluestein primes & 480/960/1536/3072) verified\n");

    NonUniformConvolverMatchesDirectConvolution<float>(1.0e-4);
    NonUniformConvolverMatchesDirectConvolution<double>(1.0e-11);
    std::printf("Spectral: NonUniformConvolver (Gardner multi-tier zero-latency) verified\n");

    PsychophysicalScalesAndSpectralDescriptorsMatchClosedForms();

    // UnbalancedTransport1D: endpoint identity, peak glide within reach, and
    // crossfade without ghost peak beyond reach.
    {
        constexpr int kBins = 64;
        spectral::UnbalancedTransport1D<kBins> uot;
        uot.Prepare(kBins, 0.002, 0.025, 24, 10);

        std::array<double, kBins> envA {}, envB {}, out {};
        for (int i = 0; i < kBins; ++i)
        {
            const double x = static_cast<double>(i) / static_cast<double>(kBins - 1);
            // Nearby Gaussian peaks (x=0.25 vs x=0.35, distance 0.10 < sqrt(0.025)~0.158).
            envA[static_cast<std::size_t>(i)] = std::exp(-((x - 0.25) * (x - 0.25)) / (2.0 * 0.025 * 0.025));
            envB[static_cast<std::size_t>(i)] = std::exp(-((x - 0.35) * (x - 0.35)) / (2.0 * 0.025 * 0.025));
        }

        // Exact endpoints.
        uot.Interpolate(envA.data(), envB.data(), 0.0, out.data());
        for (int i = 0; i < kBins; ++i)
            CHECK(std::fabs(out[static_cast<std::size_t>(i)] - envA[static_cast<std::size_t>(i)]) < 1.0e-12);
        uot.Interpolate(envA.data(), envB.data(), 1.0, out.data());
        for (int i = 0; i < kBins; ++i)
            CHECK(std::fabs(out[static_cast<std::size_t>(i)] - envB[static_cast<std::size_t>(i)]) < 1.0e-12);

        // Midpoint alpha=0.5: single gliding peak centered around x=0.30.
        uot.Interpolate(envA.data(), envB.data(), 0.5, out.data());
        double num = 0.0, den = 0.0;
        for (int i = 0; i < kBins; ++i)
        {
            const double x = static_cast<double>(i) / static_cast<double>(kBins - 1);
            CHECK(std::isfinite(out[static_cast<std::size_t>(i)]) && out[static_cast<std::size_t>(i)] >= 0.0);
            num += x * out[static_cast<std::size_t>(i)];
            den += out[static_cast<std::size_t>(i)];
        }
        CHECK(den > 0.0 && std::fabs((num / den) - 0.30) < 0.03);
        const int midBin = static_cast<int>(0.30 * (kBins - 1));
        CHECK(out[static_cast<std::size_t>(midBin)] > out[static_cast<std::size_t>(16)] && out[static_cast<std::size_t>(midBin)] > out[static_cast<std::size_t>(22)]);

        // Distant peaks (x=0.15 vs x=0.85, distance 0.70 >> sqrt(0.025)) -> fade in place, zero mid-gap ghost peak.
        for (int i = 0; i < kBins; ++i)
        {
            const double x = static_cast<double>(i) / static_cast<double>(kBins - 1);
            envA[static_cast<std::size_t>(i)] = std::exp(-((x - 0.15) * (x - 0.15)) / (2.0 * 0.02 * 0.02));
            envB[static_cast<std::size_t>(i)] = std::exp(-((x - 0.85) * (x - 0.85)) / (2.0 * 0.02 * 0.02));
        }
        uot.Interpolate(envA.data(), envB.data(), 0.5, out.data());
        CHECK(out[static_cast<std::size_t>(kBins / 2)] < 1.0e-4);

        // NaN / negative safety.
        envA[0] = std::numeric_limits<double>::quiet_NaN();
        envB[1] = -5.0;
        uot.Interpolate(envA.data(), envB.data(), 0.5, out.data());
        for (int i = 0; i < kBins; ++i)
            CHECK(std::isfinite(out[static_cast<std::size_t>(i)]) && out[static_cast<std::size_t>(i)] >= 0.0);
        std::printf("Spectral: UnbalancedTransport1D verified\n");
    }

    // MixedRadixFft, ModifiedRealFft, KaiserBetaForBandwidth, ForcePerfectReconstruction
    {
        static_assert(alignof(spectral::MixedRadixFft<double, 1536>) <= 8, "MixedRadixFft alignment > 8");
        static_assert(alignof(spectral::ModifiedRealFft<double, 768>) <= 8, "ModifiedRealFft alignment > 8");

        CHECK(!spectral::IsSmoothFftSize(0) && !spectral::IsSmoothFftSize(1));
        CHECK(spectral::IsSmoothFftSize(12) && spectral::IsSmoothFftSize(15) && spectral::IsSmoothFftSize(1536));
        CHECK(!spectral::IsSmoothFftSize(14) && !spectral::IsSmoothFftSize(769));
        CHECK(spectral::SmoothFftSizeAtLeast(470) == 480);
        CHECK(spectral::SmoothFftSizeAtMost(470) == 450);
        CHECK(spectral::SmoothFftSizeAtMost(1) == 0);
        CHECK(spectral::SmoothFftSizeAtMost(0) == 0);

        // 1. Direct O(N^2) DFT reference checks across 5-smooth sizes
        auto fftD = std::make_unique<spectral::MixedRadixFft<double, 1536>>();
        auto fftF = std::make_unique<spectral::MixedRadixFft<float, 1536>>();
        CHECK(!fftD->Prepare(14));
        CHECK(!fftD->IsPrepared());
        CHECK(!fftD->Prepare(2048));

        const std::size_t smoothSizes[] = { 12, 15, 24, 30, 48, 60, 96, 120, 192, 240, 384, 480, 768, 960, 1536 };
        for (const std::size_t N : smoothSizes)
        {
            CHECK(fftD->Prepare(N) && fftD->Size() == N && fftD->IsPrepared());
            CHECK(fftF->Prepare(N) && fftF->Size() == N && fftF->IsPrepared());

            std::vector<double> inRe(N), inIm(N);
            for (std::size_t n = 0; n < N; ++n)
            {
                const double t = static_cast<double>(n);
                inRe[n] = 0.65 * std::sin(0.21 * t) - 0.35 * std::cos(0.97 * t);
                inIm[n] = 0.40 * std::cos(0.33 * t) + 0.25 * std::sin(0.71 * t);
            }

            std::vector<double> reD = inRe, imD = inIm;
            fftD->Forward(reD.data(), imD.data());

            std::vector<float> reF(N), imF(N);
            for (std::size_t n = 0; n < N; ++n)
            {
                reF[n] = static_cast<float>(inRe[n]);
                imF[n] = static_cast<float>(inIm[n]);
            }
            fftF->Forward(reF.data(), imF.data());

            double timeE = 0.0, freqE = 0.0;
            for (std::size_t n = 0; n < N; ++n)
            {
                timeE += inRe[n] * inRe[n] + inIm[n] * inIm[n];
                freqE += reD[n] * reD[n] + imD[n] * imD[n];
            }
            CHECK(std::abs(freqE / static_cast<double>(N) - timeE) < 1.0e-10 * N);

            // Check a subset of bins (all bins for N <= 240, strided for larger) against direct DFT
            const std::size_t step = (N <= 240) ? 1 : 17;
            for (std::size_t k = 0; k < N; k += step)
            {
                std::complex<double> ref(0.0, 0.0);
                for (std::size_t n = 0; n < N; ++n)
                {
                    const double ang = -kTwoPi * static_cast<double>(k * n) / static_cast<double>(N);
                    ref += std::complex<double>(inRe[n], inIm[n]) * std::polar(1.0, ang);
                }
                CHECK(std::abs(reD[k] - ref.real()) < 1.0e-10 * std::sqrt(static_cast<double>(N)));
                CHECK(std::abs(imD[k] - ref.imag()) < 1.0e-10 * std::sqrt(static_cast<double>(N)));
                CHECK(std::abs(static_cast<double>(reF[k]) - ref.real()) < 5.0e-4 * std::sqrt(static_cast<double>(N)));
                CHECK(std::abs(static_cast<double>(imF[k]) - ref.imag()) < 5.0e-4 * std::sqrt(static_cast<double>(N)));
            }

            fftD->Inverse(reD.data(), imD.data());
            fftF->Inverse(reF.data(), imF.data());
            for (std::size_t n = 0; n < N; ++n)
            {
                CHECK(std::abs(reD[n] - inRe[n]) < 1.0e-11);
                CHECK(std::abs(imD[n] - inIm[n]) < 1.0e-11);
                CHECK(std::abs(static_cast<double>(reF[n]) - inRe[n]) < 1.0e-4);
                CHECK(std::abs(static_cast<double>(imF[n]) - inIm[n]) < 1.0e-4);
            }

            // Real forward/inverse round-trip
            std::vector<double> rSpecRe(N / 2 + 1), rSpecIm(N / 2 + 1), rOut(N);
            fftD->ForwardReal(inRe.data(), rSpecRe.data(), rSpecIm.data());
            fftD->InverseReal(rSpecRe.data(), rSpecIm.data(), rOut.data());
            for (std::size_t n = 0; n < N; ++n)
                CHECK(std::abs(rOut[n] - inRe[n]) < 1.0e-11);
        }

        // NaN safety in MixedRadixFft
        CHECK(fftD->Prepare(24));
        std::vector<double> nanRe(24, 1.0), nanIm(24, 0.0);
        nanRe[3] = std::numeric_limits<double>::quiet_NaN();
        nanIm[7] = std::numeric_limits<double>::infinity();
        fftD->Forward(nanRe.data(), nanIm.data());
        for (std::size_t i = 0; i < 24; ++i)
            CHECK(std::isfinite(nanRe[i]) && std::isfinite(nanIm[i]));

        // 2. ModifiedRealFft half-bin shifted DFT reference + round-trip
        auto mrD = std::make_unique<spectral::ModifiedRealFft<double, 768>>();
        auto mrF = std::make_unique<spectral::ModifiedRealFft<float, 768>>();
        CHECK(!mrD->Prepare(28)); // 14 is not smooth
        CHECK(!mrD->Prepare(2));  // < 4
        for (const std::size_t N : { std::size_t{24}, std::size_t{30}, std::size_t{48}, std::size_t{60},
                                     std::size_t{96}, std::size_t{192}, std::size_t{240}, std::size_t{384}, std::size_t{768} })
        {
            CHECK(mrD->Prepare(N) && mrD->Bins() == N / 2);
            CHECK(mrF->Prepare(N) && mrF->Bins() == N / 2);

            std::vector<double> xD(N), outD(N), specReD(N / 2), specImD(N / 2);
            std::vector<float> xF(N), outF(N), specReF(N / 2), specImF(N / 2);
            for (std::size_t n = 0; n < N; ++n)
            {
                xD[n] = 0.7 * std::sin(0.19 * n) + 0.3 * std::cos(0.83 * n);
                xF[n] = static_cast<float>(xD[n]);
            }

            mrD->Forward(xD.data(), specReD.data(), specImD.data());
            mrF->Forward(xF.data(), specReF.data(), specImF.data());

            const std::size_t step = (N <= 240) ? 1 : 13;
            for (std::size_t k = 0; k < N / 2; k += step)
            {
                std::complex<double> ref(0.0, 0.0);
                for (std::size_t n = 0; n < N; ++n)
                {
                    const double ang = -kTwoPi * (static_cast<double>(k) + 0.5) * static_cast<double>(n)
                                     / static_cast<double>(N);
                    ref += xD[n] * std::polar(1.0, ang);
                }
                CHECK(std::abs(specReD[k] - ref.real()) < 1.0e-10 * std::sqrt(static_cast<double>(N)));
                CHECK(std::abs(specImD[k] - ref.imag()) < 1.0e-10 * std::sqrt(static_cast<double>(N)));
                CHECK(std::abs(static_cast<double>(specReF[k]) - ref.real()) < 5.0e-4 * std::sqrt(static_cast<double>(N)));
                CHECK(std::abs(static_cast<double>(specImF[k]) - ref.imag()) < 5.0e-4 * std::sqrt(static_cast<double>(N)));
            }

            mrD->Inverse(specReD.data(), specImD.data(), outD.data());
            mrF->Inverse(specReF.data(), specImF.data(), outF.data());
            for (std::size_t n = 0; n < N; ++n)
            {
                CHECK(std::abs(outD[n] - xD[n]) < 1.0e-11);
                CHECK(std::abs(static_cast<double>(outF[n]) - xD[n]) < 1.0e-4);
            }
        }

        // 3. KaiserBetaForBandwidth and ForcePerfectReconstruction
        CHECK(spectral::KaiserBetaForBandwidth(2.0, false) == 0.0);
        CHECK(spectral::KaiserBetaForBandwidth(4.0, false) > 5.0);
        CHECK(spectral::KaiserBetaForBandwidth(4.0, true) > spectral::KaiserBetaForBandwidth(4.0, false));
        CHECK(spectral::KaiserBetaForBandwidth(std::numeric_limits<double>::quiet_NaN(), true) == 0.0);

        for (const std::size_t hop : { std::size_t{40}, std::size_t{30}, std::size_t{24}, std::size_t{45} })
        {
            const std::size_t N = 120;
            std::vector<double> win(N, 0.0);
            spectral::BuildKaiserWindow(win.data(), N, spectral::KaiserBetaForBandwidth(3.5, true), true);
            CHECK(spectral::ForcePerfectReconstruction(win.data(), N, hop, false));
            for (std::size_t r = 0; r < hop; ++r)
            {
                double sum = 0.0;
                for (std::size_t i = r; i < N; i += hop)
                    sum += win[i];
                CHECK(std::abs(sum - 1.0) < 1.0e-12);
            }

            std::vector<double> winPair(N, 0.0);
            spectral::BuildKaiserWindow(winPair.data(), N, spectral::KaiserBetaForBandwidth(3.5, true), true);
            CHECK(spectral::ForcePerfectReconstruction(winPair.data(), N, hop, true));
            for (std::size_t r = 0; r < hop; ++r)
            {
                double sumSq = 0.0;
                for (std::size_t i = r; i < N; i += hop)
                    sumSq += winPair[i] * winPair[i];
                CHECK(std::abs(sumSq - 1.0) < 1.0e-12);
            }
        }
        std::vector<double> badWin(16, 1.0);
        badWin[3] = std::numeric_limits<double>::quiet_NaN();
        CHECK(!spectral::ForcePerfectReconstruction(badWin.data(), 16, 4, false));
        std::printf("Spectral: MixedRadixFft, ModifiedRealFft, Windows PR verified\n");
    }

    // BitstreamPitchDetector: sine + rising/falling sawtooth (< 2 cents across 44.1k..192k),
    // noise rejection, silence IsSilent() re-entry, NaN/Inf/+36dBFS recovery, pre-Prepare & O(1) Reset().
    {
        static_assert(alignof(spectral::BitstreamPitchDetector<4096>) <= 8);
        static_assert(alignof(spectral::BitstreamPitchDetector<8192>) <= 8);

        // Pre-Prepare safety (no Prepare call before Reset/Process).
        {
            auto det = std::make_unique<spectral::BitstreamPitchDetector<4096>>();
            for (int n = 0; n < 4096; ++n)
                det->Process(0.25f * std::sin(2.0f * 3.14159265f * 220.0f * static_cast<float>(n) / 48000.0f));
            CHECK(std::isfinite(det->FrequencyHz()));
            CHECK(det->IsLocked());
            CHECK(!det->IsSilent());
        }

        const double rates[] = { 44100.0, 48000.0, 96000.0, 192000.0 };
        const double freqs[] = { 82.41, 110.0, 220.0, 440.0, 880.0 };

        auto centsError = [](double measuredHz, double trueHz) -> double {
            return std::abs(1200.0 * std::log2(measuredHz / trueHz));
        };

        auto runDetectorTests = [&](auto& det, double sr) {
            for (double f : freqs)
            {
                // Pure sine + rising sawtooth + falling sawtooth
                for (int mode = 0; mode < 3; ++mode)
                {
                    det.Prepare(sr, 50.0, 1200.0, -40.0);
                    const std::size_t feedSamples = std::max<std::size_t>(det.WindowSize() * 2u, 4096u);
                    double phase = 0.13;
                    const double dp = f / sr;
                    for (std::size_t n = 0; n < feedSamples; ++n)
                    {
                        float x = 0.0f;
                        if (mode == 0)
                            x = 0.5f * static_cast<float>(std::sin(2.0 * 3.14159265358979323846 * phase));
                        else if (mode == 1)
                            x = 0.5f * static_cast<float>(2.0 * phase - 1.0); // rising sawtooth
                        else
                            x = 0.5f * static_cast<float>(1.0 - 2.0 * phase); // falling sawtooth
                        det.Process(x);
                        phase += dp;
                        if (phase >= 1.0)
                            phase -= 1.0;
                    }
                    CHECK(det.IsLocked());
                    CHECK(!det.IsSilent());
                    CHECK(det.Confidence() > 0.75f);
                    CHECK(centsError(det.FrequencyHz(), f) < 2.0);
                    CHECK(std::abs(det.PeriodSamples() - static_cast<float>(sr / f)) < 0.5f);
                }
            }

            // Silence unlock and IsSilent() re-entry
            det.Prepare(sr, 50.0, 1200.0, -40.0);
            for (std::size_t n = 0; n < det.WindowSize() * 2u; ++n)
                det.Process(0.4f * static_cast<float>(std::sin(2.0 * 3.14159265358979323846 * 220.0 * static_cast<double>(n) / sr)));
            CHECK(det.IsLocked());
            CHECK(!det.IsSilent());

            for (std::size_t n = 0; n < det.WindowSize() * 2u; ++n)
                det.Process(0.0f);
            CHECK(det.IsSilent());
            CHECK(!det.IsLocked());
            CHECK(det.FrequencyHz() == 0.0f);

            // White noise unlock (LCG deterministic pseudo-random noise)
            det.Prepare(sr, 50.0, 1200.0, -40.0);
            std::uint64_t rng = 0x123456789abcdef0ull;
            for (std::size_t n = 0; n < det.WindowSize() * 2u; ++n)
            {
                rng = rng * 6364136223846793005ull + 1442695040888963407ull;
                const float r = static_cast<float>(static_cast<std::int32_t>(rng >> 32)) / 2147483648.0f;
                det.Process(0.5f * r);
            }
            CHECK(!det.IsLocked());
        };

        {
            auto det4k = std::make_unique<spectral::BitstreamPitchDetector<4096>>();
            for (double sr : { rates[0], rates[1], rates[2] })
                runDetectorTests(*det4k, sr);
        }
        {
            auto det8k = std::make_unique<spectral::BitstreamPitchDetector<8192>>();
            runDetectorTests(*det8k, rates[3]);
        }

        // NaN / Inf / +36 dBFS recovery & Reset() bit-for-bit parity vs fresh instance
        {
            auto a = std::make_unique<spectral::BitstreamPitchDetector<4096>>();
            auto b = std::make_unique<spectral::BitstreamPitchDetector<4096>>();
            a->Prepare(48000.0, 50.0, 1200.0, -40.0);
            b->Prepare(48000.0, 50.0, 1200.0, -40.0);

            for (int n = 0; n < 3000; ++n)
                a->Process(0.6f * std::sin(0.05f * static_cast<float>(n)));
            a->Process(std::numeric_limits<float>::quiet_NaN());
            a->Process(std::numeric_limits<float>::infinity());
            a->Process(1e20f);
            CHECK(std::isfinite(a->FrequencyHz()));
            CHECK(std::isfinite(a->PeriodSamples()));

            // After Reset(), a must recover cleanly and match fresh b bit-for-bit.
            a->Reset();
            for (std::size_t n = 0; n < a->WindowSize() * 2u; ++n)
            {
                const float x = 0.4f * std::sin(2.0f * 3.14159265f * 330.0f * static_cast<float>(n) / 48000.0f);
                const bool doneA = a->Process(x);
                const bool doneB = b->Process(x);
                CHECK(doneA == doneB);
            }
            CHECK(a->IsLocked());
            CHECK(math::BitsOf(a->FrequencyHz()) == math::BitsOf(b->FrequencyHz()));
            CHECK(math::BitsOf(a->PeriodSamples()) == math::BitsOf(b->PeriodSamples()));
            CHECK(math::BitsOf(a->Confidence()) == math::BitsOf(b->Confidence()));
        }

        // Adversarial regression checks:
        //   1. Short-period (1050 Hz @ 8 kHz) without subharmonic lock
        //   2. Sub-Nyquist high-frequency (14k/18k Hz @ 48 kHz) within kMaxEdges bounds
        //   3. Window-boundary armed_ persistence at low amplitude (0.05 amp @ 425/450 Hz)
        {
            auto detShort = std::make_unique<spectral::BitstreamPitchDetector<4096>>();
            detShort->Prepare(8000.0, 50.0, 1200.0, -40.0);
            for (std::size_t n = 0; n < detShort->WindowSize() * 2u; ++n)
                detShort->Process(0.5f * std::sin(2.0f * 3.14159265f * 1050.0f * static_cast<float>(n) / 8000.0f));
            CHECK(detShort->IsLocked());
            CHECK(std::abs(1200.0 * std::log2(detShort->FrequencyHz() / 1050.0)) < 2.0);
        }
        {
            auto detHf = std::make_unique<spectral::BitstreamPitchDetector<256>>();
            for (double hf : { 14000.0, 18000.0 })
            {
                detHf->Prepare(48000.0, 50.0, 21600.0, -40.0);
                for (std::size_t n = 0; n < 1024u; ++n)
                    detHf->Process(0.5f * static_cast<float>(std::sin(2.0 * 3.14159265358979323846 * hf * static_cast<double>(n) / 48000.0)));
                CHECK(detHf->IsLocked());
                CHECK(std::abs(1200.0 * std::log2(detHf->FrequencyHz() / hf)) < 3.0);
            }
        }
        {
            auto detCont = std::make_unique<spectral::BitstreamPitchDetector<256>>();
            for (double fCont : { 425.0, 450.0 })
            {
                detCont->Prepare(48000.0, 420.0, 2000.0, -40.0);
                bool seenLock = false;
                for (std::size_t n = 0; n < 8192u; ++n)
                {
                    const bool done = detCont->Process(
                        0.05f * static_cast<float>(std::sin(2.0 * 3.14159265358979323846 * fCont * static_cast<double>(n) / 48000.0)));
                    if (done)
                    {
                        CHECK(detCont->IsLocked());
                        seenLock = true;
                    }
                }
                CHECK(seenLock);
            }
        }

        std::printf("Spectral: BitstreamPitchDetector verified\n");
    }

    return protocodus::dsp::testing::Finish("ProtocodusDSP.Spectral");
}
