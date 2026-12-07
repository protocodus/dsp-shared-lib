// ProtocodusDSP.Spectral: ComplexFft, RealFft, Parseval energy, and
// unordered DIF/DIT convolution without bit-reversal permutations.

#include "Check.h"

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Spectral/Fft.h"
#include "ProtocodusDSP/Spectral/PartitionedConvolver.h"

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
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

    return protocodus::dsp::testing::Finish("ProtocodusDSP.Spectral");
}
