// ProtocodusDSP.Spectral: ComplexFft, RealFft, Parseval energy, and
// unordered DIF/DIT convolution without bit-reversal permutations.

#include "Check.h"

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Spectral/Fft.h"

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <memory>
#include <vector>

using namespace protocodus::dsp;
using spectral::ComplexFft;
using spectral::RealFft;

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

    return protocodus::dsp::testing::Finish("ProtocodusDSP.Spectral");
}
