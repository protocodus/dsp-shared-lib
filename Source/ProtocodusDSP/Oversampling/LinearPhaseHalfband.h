#pragma once

// Linear-phase FIR half-band upsamplers, decimators, and 1x/2x/4x/8x oversamplers:
// - Remez / Parks-McClellan folded half-band tap tables (N=129, N=33, N=17) and
//   Unrest equiripple tables (N=63, N=23).
// - Kaiser half-band kernel & 2x stages (`KaiserHalfband2x<OddTaps>`,
//   `KaiserHalfband2xN<OddTaps, Sample, Channels>`, `KaiserHalfbandUpsampler2xN`),
//   supporting AmpStage's 23-tap beta=7.5 stage as well as 63-tap and 111-tap
//   beta=8.0 / 127-tap beta=8.6 stages, libm-free.
// - `IntegerFactorDecimator`: arbitrary integer-factor Kaiser-windowed sinc FIR
//   decimator with standard `Prepare()` and odd-tap symmetric-folded `Double2`
//   `PrepareSymmetric()` (`Push`/`Output`/`Decimate`, exact integer host latency).
// - Mirrored-ring `LinearPhaseHalfbandStage<Pairs, Taps, Sample>` &
//   `LinearPhaseHalfbandDown<Pairs, Taps, Sample>` (zero index masking on reads),
//   plus `LinearPhaseOversampler8x<Sample>` / `LinearPhaseDownsampler8x<Sample>`.
// - `StereoFirOversampler` (`Double2` 1x/2x/4x/8x): exact integer base-rate latency
//   (0 / 31 / 37 / 39), dual-input sidechain lock `ProcessDualIn()`, block helpers,
//   and L==R mono-collapse helper `IsMonoEquivalent()`.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <array>
#include <cstddef>
#include <type_traits>

namespace protocodus::dsp::oversampling {

// Folded odd taps of DC-normalised Parks-McClellan half-band filters.
// N=129, edge=0.227: <0.00024 dB ripple, >91 dB stopband attenuation.
inline constexpr std::array<double, 32> kRemez129Taps {
    -1.538892892836719e-05, 2.5050850992617275e-05,
    -4.4762568448125e-05, 7.4030935096448862e-05,
    -0.00011585890895102736, 0.00017382487498333096,
    -0.0002521275827128851, 0.00035563811291140963,
    -0.00048992777601916866, 0.00066132425117102086,
    -0.0008769688919648132, 0.0011448816955751818,
    -0.0014740350513820126, 0.0018745238968436546,
    -0.0023577683098338319, 0.0029367956774011775,
    -0.0036267168808547406, 0.0044454650926277969,
    -0.0054147856830518756, 0.0065619725988216929,
    -0.0079223446361525087, 0.0095433895626549099,
    -0.011491481840524818, 0.013863449524886539,
    -0.016807460710853199, 0.020563199902335121,
    -0.025545913930314919, 0.032542489547400306,
    -0.043243621046925848, 0.062052964935443822,
    -0.1051326254064316, 0.31799278669420478
};

// N=33, edge=0.18: <0.00255 dB ripple, >70 dB stopband attenuation.
inline constexpr std::array<double, 8> kRemez33Taps {
    -0.0005509614757843159, 0.0020627687465320558,
    -0.0055179759817263361, 0.012256819385295844,
    -0.024444365442790196, 0.046709333516118633,
    -0.095074927306226714, 0.314559308558581
};

// N=17, edge=0.10: <0.00060 dB ripple, >83 dB stopband attenuation.
inline constexpr std::array<double, 4> kRemez17Taps {
    -0.0024718290140259523, 0.016959158839556787,
    -0.067673764721470173, 0.30318643489593938
};

// N=67 Kaiser(beta=10.0) unit-DC half-band outer-to-inner odd taps (centre = 0.5,
// kSideTaps = 17, half-length = 33; sum of taps = 0.25 -> exact unity DC gain).
inline constexpr std::array<double, 17> kKaiser67Beta10Taps {
    1.0504659003221069e-05, -4.521893593911909e-05,
    0.0001293267870037002,  -0.0003021840651943429,
    0.0006206439045440948,  -0.0011621873215216854,
    0.002027972301100649,   -0.0033466728007569267,
    0.005281299076718889,   -0.008043818455943862,
    0.011928218641806413,   -0.017387438989911904,
    0.025223348588358854,   -0.03711475556205441,
    0.05742511414348507,    -0.10224944762694267,
    0.317005295656244
};

// N=127 Kaiser(beta=8.6) unit-DC half-band outer-to-inner taps (centre = 0.5000013751398048).
inline constexpr std::array<double, 32> kKaiser127Taps {
    -6.732595961083596e-06, 1.7627479519058662e-05,
    -3.5533541531320986e-05, 6.3007450774235567e-05,
    -0.00010313990291225105, 0.00015960063286336724,
    -0.00023668002271196088, 0.00033932809024200599,
    -0.00047319275124698719, 0.00064466072982313338,
    -0.00086090646854563733, 0.0011299570587487186,
    -0.0014607848806774933, 0.0018634448198101138,
    -0.0023492804464780633, 0.0029312348230737814,
    -0.0036243190695759101, 0.0044463197728734785,
    -0.0054188725913703623, 0.0065691087111318424,
    -0.0079322219865523031, 0.0095555667013226143,
    -0.011505406356411641, 0.013878485099881281,
    -0.016822906527741457, 0.020578321194445109,
    -0.02555996900560685, 0.032554758623715471,
    -0.043253410739419247, 0.062059580664436724,
    -0.10513510060420532, 0.3179867680683845
};

namespace detail {

template <typename Sample>
struct SampleScalarTrait
{
    using Type = Sample;
};

template <>
struct SampleScalarTrait<math::Float2>
{
    using Type = float;
};

template <>
struct SampleScalarTrait<math::Double2>
{
    using Type = double;
};

template <typename Sample>
inline Sample ScaleScalar(double k, Sample s) noexcept
{
    if constexpr (std::is_same_v<Sample, float>)
        return static_cast<float>(k) * s;
    else if constexpr (std::is_same_v<Sample, math::Float2>)
        return math::Float2::Splat(static_cast<float>(k)) * s;
    else if constexpr (std::is_same_v<Sample, math::Double2>)
        return math::Double2::Splat(k) * s;
    else
        return k * s;
}

template <typename Sample, typename Scalar>
inline Sample ScaleByTap(Scalar k, Sample s) noexcept
{
    if constexpr (std::is_same_v<Sample, math::Float2> || std::is_same_v<Sample, math::Double2>)
        return Sample::Splat(k) * s;
    else
        return k * s;
}

template <typename Sample>
inline bool SampleExceeds(Sample s, double threshold) noexcept
{
    if constexpr (std::is_same_v<Sample, math::Float2>)
    {
        const float t = static_cast<float>(threshold);
        return math::Abs(s[0]) > t || math::Abs(s[1]) > t;
    }
    else if constexpr (std::is_same_v<Sample, math::Double2>)
    {
        return math::Abs(s[0]) > threshold || math::Abs(s[1]) > threshold;
    }
    else
    {
        return math::Abs(static_cast<double>(s)) > threshold;
    }
}

} // namespace detail

// Half-band kernel normalized to unit DC gain (folded odd-offset taps).
// Supports 23-tap (OddTaps=6, AmpStage), 63-tap (OddTaps=16), and 111-tap (OddTaps=28, Lamer).
template <std::size_t OddTaps>
struct KaiserHalfbandKernel
{
    static_assert(OddTaps >= 2, "KaiserHalfbandKernel requires OddTaps >= 2");
    static constexpr std::size_t kTaps = 4 * OddTaps - 1;
    static constexpr std::size_t kCentre = 2 * OddTaps - 1;

    std::array<double, OddTaps> taps {}; // inner-to-outer: m=1..OddTaps -> distance 2m-1

    void Design(double beta = 7.5) noexcept
    {
        const double safeBeta = (math::IsFinite(beta) && beta >= 0.0) ? math::Clamp(beta, 0.0, 700.0) : 7.5;
        const double edge = static_cast<double>(2 * OddTaps);
        const double denom = math::BesselI0(safeBeta);
        double sum = 0.0;
        for (std::size_t m = 1; m <= OddTaps; ++m)
        {
            const double distance = static_cast<double>(2 * m - 1);
            const double ratio = distance / edge;
            const double window = math::BesselI0(safeBeta * math::Sqrt(1.0 - ratio * ratio)) / denom;
            taps[m - 1] = window * ((m & 1u) ? 1.0 : -1.0) / (math::kPi * distance);
            sum += taps[m - 1];
        }
        const double scale = (math::IsFinite(sum) && sum != 0.0) ? (0.25 / sum) : 0.0;
        for (double& tap : taps)
            tap *= scale;
    }
};

// 2x Kaiser-windowed FIR half-band interpolator/decimator (default OddTaps=6 -> 23-tap beta=7.5).
// Matches Rigs/AmpStage.h KaiserHalfband2x arithmetic bit-for-bit.
template <int OddTaps = 6>
struct KaiserHalfband2x
{
    static_assert(OddTaps >= 2 && (4 * OddTaps) <= 256, "KaiserHalfband2x OddTaps out of range");

    static constexpr int kOddTaps = OddTaps;
    static constexpr int kSpan = 2 * kOddTaps - 1;
    static constexpr int kSize = (4 * kOddTaps <= 32) ? 32
                               : ((4 * kOddTaps <= 64) ? 64
                               : ((4 * kOddTaps <= 128) ? 128 : 256));

    std::array<double, kOddTaps> taps {};
    std::array<double, 2 * kSize> history {};
    int write = 0;

    void Design(double beta = 7.5) noexcept
    {
        KaiserHalfbandKernel<static_cast<std::size_t>(kOddTaps)> k;
        k.Design(beta);
        taps = k.taps;
        Clear();
    }

    void Clear() noexcept
    {
        history.fill(0.0);
        write = 0;
    }

    double At(int ago) const noexcept
    {
        return history[static_cast<std::size_t>(write - 1 - ago + kSize)];
    }

    void Push(double x) noexcept
    {
        history[static_cast<std::size_t>(write)] = history[static_cast<std::size_t>(write + kSize)] = x;
        write = (write + 1) & (kSize - 1);
    }

    void Upsample(double x, double& first, double& second) noexcept
    {
        Push(x);
        first = At(kOddTaps);
        double sum = 0.0;
        for (int m = 1; m <= kOddTaps; ++m)
            sum += taps[static_cast<std::size_t>(m - 1)] * (At(kOddTaps + m - 1) + At(kOddTaps - m));
        second = 2.0 * sum;
    }

    double Decimate(double first, double second) noexcept
    {
        Push(first);
        Push(second);
        double sum = 0.5 * At(kSpan);
        for (int m = 1; m <= kOddTaps; ++m)
            sum += taps[static_cast<std::size_t>(m - 1)] * (At(kSpan + 2 * m - 1) + At(kSpan - 2 * m + 1));
        return sum;
    }
};

// Multi-channel, float/double/Float2/Double2 Kaiser-windowed FIR 2x half-band
// decimator with mirrored ring buffers, optional precomputed outer-to-inner
// table loading (e.g. kKaiser127Taps), optional quiet-tail bypass, and block/planar
// decimation APIs.
template <int OddTaps = 6, typename Sample = double, int Channels = 1>
class KaiserHalfband2xN
{
    static_assert(OddTaps >= 2 && (4 * OddTaps) <= 256, "KaiserHalfband2xN OddTaps out of range");
    static_assert(Channels >= 1, "KaiserHalfband2xN requires Channels >= 1");
    static_assert(std::is_same_v<Sample, float> || std::is_same_v<Sample, double>
                      || std::is_same_v<Sample, math::Float2> || std::is_same_v<Sample, math::Double2>,
                  "KaiserHalfband2xN supports float, double, Float2, and Double2");

public:
    using Scalar = typename detail::SampleScalarTrait<Sample>::Type;
    static constexpr int kOddTaps = OddTaps;
    static constexpr int kChannels = Channels;
    static constexpr int kTaps = 4 * OddTaps - 1;
    static constexpr int kCentre = 2 * OddTaps - 1;
    static constexpr int kSpan = kCentre;
    static constexpr int kHighRateDelay = kCentre;
    static constexpr int kSize = (4 * OddTaps <= 32) ? 32
                               : ((4 * OddTaps <= 64) ? 64
                               : ((4 * OddTaps <= 128) ? 128 : 256));

    // The group delay in base-rate samples: the centre tap is 2K - 1
    // high-rate samples back, K - 0.5 base samples.
    static constexpr double BaseRateDelaySamples() noexcept
    {
        return 0.5 * static_cast<double>(kCentre);
    }

    // Whole base-rate samples from an input in the first of a pair (where
    // KaiserHalfbandUpsampler2xN and zero stuffing put a base sample) to the
    // output centred on it: K - 1. With the upsampler's K, a round trip is
    // 2K - 1.
    static constexpr int LatencySamples() noexcept
    {
        return OddTaps - 1;
    }

    void Design(double beta = 7.5) noexcept
    {
        KaiserHalfbandKernel<static_cast<std::size_t>(kOddTaps)> k;
        k.Design(beta);
        for (int m = 0; m < kOddTaps; ++m)
            taps_[static_cast<std::size_t>(m)] = static_cast<Scalar>(k.taps[static_cast<std::size_t>(m)]);
        centre_ = static_cast<Scalar>(0.5);
        Reset();
    }

    void LoadOuterToInnerTaps(const std::array<double, static_cast<std::size_t>(OddTaps)>& outerToInner,
                              double centre = 0.5) noexcept
    {
        for (int m = 0; m < kOddTaps; ++m)
        {
            taps_[static_cast<std::size_t>(m)] =
                static_cast<Scalar>(outerToInner[static_cast<std::size_t>(kOddTaps - 1 - m)]);
        }
        centre_ = static_cast<Scalar>(centre);
        Reset();
    }

    void SetQuietBypass(bool enable, double threshold = 1.0e-12) noexcept
    {
        quietBypassEnabled_ = enable;
        quietThreshold_ = threshold > 0.0 ? threshold : 0.0;
        if (!enable)
        {
            quietSamples_ = 0;
            sleeping_ = false;
        }
    }

    void Clear() noexcept { Reset(); }

    void Reset() noexcept
    {
        for (auto& ring : history_)
            ring.fill(Sample {});
        write_ = 0;
        quietSamples_ = quietBypassEnabled_ ? kTaps : 0;
        sleeping_ = quietBypassEnabled_;
    }

    template <int C = Channels, typename std::enable_if<C == 1, int>::type = 0>
    Sample Decimate(Sample first, Sample second) noexcept
    {
        Sample out {};
        Decimate(&first, &second, &out);
        return out;
    }

    void Decimate(const Sample* firstPerCh, const Sample* secondPerCh, Sample* outPerCh) noexcept
    {
        if (quietBypassEnabled_)
        {
            bool quiet = true;
            for (int c = 0; c < Channels; ++c)
            {
                if (detail::SampleExceeds(firstPerCh[c], quietThreshold_)
                    || detail::SampleExceeds(secondPerCh[c], quietThreshold_))
                {
                    quiet = false;
                    break;
                }
            }
            if (!quiet)
            {
                quietSamples_ = 0;
                sleeping_ = false;
            }
            else if (sleeping_)
            {
                for (int c = 0; c < Channels; ++c)
                    outPerCh[c] = Sample {};
                return;
            }
            else
            {
                quietSamples_ += 2;
                if (quietSamples_ >= kTaps)
                {
                    for (auto& ring : history_)
                        ring.fill(Sample {});
                    write_ = 0;
                    sleeping_ = true;
                    for (int c = 0; c < Channels; ++c)
                        outPerCh[c] = Sample {};
                    return;
                }
            }
        }

        const int w0 = write_;
        const int w1 = (w0 + 1) & (kSize - 1);
        const int wNext = (w1 + 1) & (kSize - 1);
        const int centreIdx = wNext - 1 - kSpan + kSize;
        for (int c = 0; c < Channels; ++c)
        {
            auto& ring = history_[static_cast<std::size_t>(c)];
            ring[static_cast<std::size_t>(w0)] = ring[static_cast<std::size_t>(w0 + kSize)] = firstPerCh[c];
            ring[static_cast<std::size_t>(w1)] = ring[static_cast<std::size_t>(w1 + kSize)] = secondPerCh[c];
            Sample sum = detail::ScaleByTap<Sample>(centre_, ring[static_cast<std::size_t>(centreIdx)]);
            for (int m = 1; m <= kOddTaps; ++m)
            {
                const int d = 2 * m - 1;
                const Sample pairSum = ring[static_cast<std::size_t>(centreIdx - d)]
                                     + ring[static_cast<std::size_t>(centreIdx + d)];
                sum += detail::ScaleByTap<Sample>(taps_[static_cast<std::size_t>(m - 1)], pairSum);
            }
            outPerCh[c] = sum;
        }
        write_ = wNext;
    }

    void DecimateBlock(const Sample* inInterleaved, Sample* outInterleaved, int outFrames) noexcept
    {
        if (inInterleaved == nullptr || outInterleaved == nullptr || outFrames <= 0)
            return;
        for (int i = 0; i < outFrames; ++i)
        {
            const Sample* first = inInterleaved + static_cast<std::size_t>(2 * i) * Channels;
            const Sample* second = first + Channels;
            Sample* out = outInterleaved + static_cast<std::size_t>(i) * Channels;
            Decimate(first, second, out);
        }
    }

    void DecimatePlanar(const Sample* const* inPerCh, Sample* const* outPerCh, int outFrames) noexcept
    {
        if (inPerCh == nullptr || outPerCh == nullptr || outFrames <= 0)
            return;
        Sample first[Channels] {};
        Sample second[Channels] {};
        Sample out[Channels] {};
        for (int i = 0; i < outFrames; ++i)
        {
            const std::size_t hi = static_cast<std::size_t>(2 * i);
            for (int c = 0; c < Channels; ++c)
            {
                first[c] = inPerCh[c][hi];
                second[c] = inPerCh[c][hi + 1];
            }
            Decimate(first, second, out);
            for (int c = 0; c < Channels; ++c)
                outPerCh[c][i] = out[c];
        }
    }

private:
    std::array<Scalar, kOddTaps> taps_ {};
    Scalar centre_ = static_cast<Scalar>(0.5);
    std::array<std::array<Sample, 2 * kSize>, Channels> history_ {};
    int write_ = 0;
    double quietThreshold_ = 1.0e-12;
    int quietSamples_ = 0;
    bool quietBypassEnabled_ = false;
    bool sleeping_ = false;
};

// Multi-channel, float/double/Float2/Double2 Kaiser-windowed FIR 2x half-band
// upsampler with mirrored ring buffers, optional precomputed outer-to-inner
// table loading (e.g. kKaiser127Taps), optional quiet-tail bypass, and
// sample/block/planar upsampling APIs. Kept separate from KaiserHalfband2xN so
// decimator-only callers pay zero memory overhead.
template <int OddTaps = 6, typename Sample = double, int Channels = 1>
class KaiserHalfbandUpsampler2xN
{
    static_assert(OddTaps >= 2 && (4 * OddTaps) <= 256, "KaiserHalfbandUpsampler2xN OddTaps out of range");
    static_assert(Channels >= 1, "KaiserHalfbandUpsampler2xN requires Channels >= 1");
    static_assert(std::is_same_v<Sample, float> || std::is_same_v<Sample, double>
                      || std::is_same_v<Sample, math::Float2> || std::is_same_v<Sample, math::Double2>,
                  "KaiserHalfbandUpsampler2xN supports float, double, Float2, and Double2");

public:
    using Scalar = typename detail::SampleScalarTrait<Sample>::Type;
    static constexpr int kOddTaps = OddTaps;
    static constexpr int kChannels = Channels;
    static constexpr int kTaps = 4 * OddTaps - 1;
    static constexpr int kCentre = 2 * OddTaps - 1;
    static constexpr int kSize = (2 * OddTaps <= 16) ? 16
                               : ((2 * OddTaps <= 32) ? 32
                               : ((2 * OddTaps <= 64) ? 64 : 128));

    static constexpr int HighRateDelaySamples() noexcept
    {
        return 2 * kOddTaps;
    }

    static constexpr int HighRateDelayInterpolatedFirstSamples() noexcept
    {
        return kCentre;
    }

    static constexpr int BaseRateDelaySamples() noexcept
    {
        return kOddTaps;
    }

    static constexpr int LatencySamples() noexcept
    {
        return kOddTaps;
    }

    void Design(double beta = 7.5) noexcept
    {
        KaiserHalfbandKernel<static_cast<std::size_t>(kOddTaps)> k;
        k.Design(beta);
        for (int m = 0; m < kOddTaps; ++m)
            taps_[static_cast<std::size_t>(m)] = static_cast<Scalar>(k.taps[static_cast<std::size_t>(m)]);
        centreScale_ = static_cast<Scalar>(1.0);
        Reset();
    }

    void LoadOuterToInnerTaps(const std::array<double, static_cast<std::size_t>(OddTaps)>& outerToInner,
                              double centre = 0.5) noexcept
    {
        for (int m = 0; m < kOddTaps; ++m)
        {
            taps_[static_cast<std::size_t>(m)] =
                static_cast<Scalar>(outerToInner[static_cast<std::size_t>(kOddTaps - 1 - m)]);
        }
        centreScale_ = static_cast<Scalar>(2.0 * centre);
        Reset();
    }

    void SetQuietBypass(bool enable, double threshold = 1.0e-12) noexcept
    {
        quietBypassEnabled_ = enable;
        quietThreshold_ = threshold > 0.0 ? threshold : 0.0;
        if (!enable)
        {
            quietFrames_ = 0;
            sleeping_ = false;
        }
    }

    void Clear() noexcept { Reset(); }

    void Reset() noexcept
    {
        for (auto& ring : history_)
            ring.fill(Sample {});
        write_ = 0;
        quietFrames_ = quietBypassEnabled_ ? (2 * kOddTaps) : 0;
        sleeping_ = quietBypassEnabled_;
    }

    template <int C = Channels, typename std::enable_if<C == 1, int>::type = 0>
    void Upsample(Sample in, Sample& first, Sample& second) noexcept
    {
        Upsample(&in, &first, &second);
    }

    void Upsample(const Sample* inPerCh, Sample* firstPerCh, Sample* secondPerCh) noexcept
    {
        UpsampleImpl<false>(inPerCh, firstPerCh, secondPerCh);
    }

    // Emits the interpolated (even-offset) sample first and the delayed centre
    // sample second, giving high-rate delay kCentre = 2*kOddTaps - 1 (1 sample
    // earlier than Upsample, matching Lamer's HalfbandInterpolator phase order).
    template <int C = Channels, typename std::enable_if<C == 1, int>::type = 0>
    void UpsampleInterpolatedFirst(Sample in, Sample& first, Sample& second) noexcept
    {
        UpsampleImpl<true>(&in, &first, &second);
    }

    void UpsampleInterpolatedFirst(const Sample* inPerCh, Sample* firstPerCh, Sample* secondPerCh) noexcept
    {
        UpsampleImpl<true>(inPerCh, firstPerCh, secondPerCh);
    }

    void UpsampleBlockInterpolatedFirst(const Sample* inInterleaved, Sample* outInterleaved, int inFrames) noexcept
    {
        if (inInterleaved == nullptr || outInterleaved == nullptr || inFrames <= 0)
            return;
        for (int i = 0; i < inFrames; ++i)
        {
            const Sample* in = inInterleaved + static_cast<std::size_t>(i) * Channels;
            Sample* first = outInterleaved + static_cast<std::size_t>(2 * i) * Channels;
            Sample* second = first + Channels;
            UpsampleImpl<true>(in, first, second);
        }
    }

    void UpsamplePlanarInterpolatedFirst(const Sample* const* inPerCh, Sample* const* outPerCh, int inFrames) noexcept
    {
        if (inPerCh == nullptr || outPerCh == nullptr || inFrames <= 0)
            return;
        Sample in[Channels] {};
        Sample first[Channels] {};
        Sample second[Channels] {};
        for (int i = 0; i < inFrames; ++i)
        {
            for (int c = 0; c < Channels; ++c)
                in[c] = inPerCh[c][i];
            UpsampleImpl<true>(in, first, second);
            const std::size_t hi = static_cast<std::size_t>(2 * i);
            for (int c = 0; c < Channels; ++c)
            {
                outPerCh[c][hi] = first[c];
                outPerCh[c][hi + 1] = second[c];
            }
        }
    }

    void UpsampleBlock(const Sample* inInterleaved, Sample* outInterleaved, int inFrames) noexcept
    {
        if (inInterleaved == nullptr || outInterleaved == nullptr || inFrames <= 0)
            return;
        for (int i = 0; i < inFrames; ++i)
        {
            const Sample* in = inInterleaved + static_cast<std::size_t>(i) * Channels;
            Sample* first = outInterleaved + static_cast<std::size_t>(2 * i) * Channels;
            Sample* second = first + Channels;
            Upsample(in, first, second);
        }
    }

    void UpsamplePlanar(const Sample* const* inPerCh, Sample* const* outPerCh, int inFrames) noexcept
    {
        if (inPerCh == nullptr || outPerCh == nullptr || inFrames <= 0)
            return;
        Sample in[Channels] {};
        Sample first[Channels] {};
        Sample second[Channels] {};
        for (int i = 0; i < inFrames; ++i)
        {
            for (int c = 0; c < Channels; ++c)
                in[c] = inPerCh[c][i];
            Upsample(in, first, second);
            const std::size_t hi = static_cast<std::size_t>(2 * i);
            for (int c = 0; c < Channels; ++c)
            {
                outPerCh[c][hi] = first[c];
                outPerCh[c][hi + 1] = second[c];
            }
        }
    }

private:
    template <bool InterpolatedFirst>
    void UpsampleImpl(const Sample* inPerCh, Sample* firstPerCh, Sample* secondPerCh) noexcept
    {
        if (quietBypassEnabled_)
        {
            bool quiet = true;
            for (int c = 0; c < Channels; ++c)
            {
                if (detail::SampleExceeds(inPerCh[c], quietThreshold_))
                {
                    quiet = false;
                    break;
                }
            }
            if (!quiet)
            {
                quietFrames_ = 0;
                sleeping_ = false;
            }
            else if (sleeping_)
            {
                for (int c = 0; c < Channels; ++c)
                {
                    firstPerCh[c] = Sample {};
                    secondPerCh[c] = Sample {};
                }
                return;
            }
            else
            {
                ++quietFrames_;
                if (quietFrames_ >= 2 * kOddTaps)
                {
                    for (auto& ring : history_)
                        ring.fill(Sample {});
                    write_ = 0;
                    sleeping_ = true;
                    for (int c = 0; c < Channels; ++c)
                    {
                        firstPerCh[c] = Sample {};
                        secondPerCh[c] = Sample {};
                    }
                    return;
                }
            }
        }

        const int w = write_;
        const int baseIdx = w + kSize;
        for (int c = 0; c < Channels; ++c)
        {
            auto& ring = history_[static_cast<std::size_t>(c)];
            ring[static_cast<std::size_t>(w)] = ring[static_cast<std::size_t>(w + kSize)] = inPerCh[c];
            Sample sum {};
            for (int m = 1; m <= kOddTaps; ++m)
            {
                const Sample pairSum = ring[static_cast<std::size_t>(baseIdx - (kOddTaps + m - 1))]
                                     + ring[static_cast<std::size_t>(baseIdx - (kOddTaps - m))];
                sum += detail::ScaleByTap<Sample>(taps_[static_cast<std::size_t>(m - 1)], pairSum);
            }
            const Sample interp = detail::ScaleScalar(2.0, sum);
            if constexpr (InterpolatedFirst)
            {
                firstPerCh[c] = interp;
                secondPerCh[c] = detail::ScaleByTap<Sample>(
                    centreScale_, ring[static_cast<std::size_t>(baseIdx - (kOddTaps - 1))]);
            }
            else
            {
                firstPerCh[c] = detail::ScaleByTap<Sample>(
                    centreScale_, ring[static_cast<std::size_t>(baseIdx - kOddTaps)]);
                secondPerCh[c] = interp;
            }
        }
        write_ = (w + 1) & (kSize - 1);
    }

    std::array<Scalar, kOddTaps> taps_ {};
    Scalar centreScale_ = static_cast<Scalar>(1.0);
    std::array<std::array<Sample, 2 * kSize>, Channels> history_ {};
    int write_ = 0;
    double quietThreshold_ = 1.0e-12;
    int quietFrames_ = 0;
    bool quietBypassEnabled_ = false;
    bool sleeping_ = false;
};

// Reusable N-stage (1x..2^MaxStages) linear-phase Kaiser halfband decimator chain
// backed by KaiserHalfband2xN<OddTaps, Sample, Channels> (zero heap allocation,
// alignof <= 8). For OddTaps = 17 (kKaiser67Beta10Taps), DelayFor(factor) gives
// exact integer host-sample delays 0 / 16 / 24 / 28 for 1x / 2x / 4x / 8x.
template <int OddTaps = 17, int MaxStages = 3, typename Sample = double, int Channels = 1>
class KaiserHalfbandDecimatorChain
{
    static_assert(MaxStages >= 1 && MaxStages <= 6, "KaiserHalfbandDecimatorChain supports 1..6 stages");

public:
    using StageType = KaiserHalfband2xN<OddTaps, Sample, Channels>;
    static constexpr int kOddTaps = OddTaps;
    static constexpr int kMaxStages = MaxStages;
    static constexpr int kChannels = Channels;

    // Number of 2x halfband stages for `factor`, floored to the highest power
    // of two (<= MaxStages): non-power-of-two factors round down (e.g. 6 -> 2
    // stages = 4x). Returns 0 for factor <= 1.
    static constexpr int StagesFor(int factor) noexcept
    {
        int s = 0;
        int f = 1;
        while (s < MaxStages && (f << 1) <= factor)
        {
            f <<= 1;
            ++s;
        }
        return s;
    }

    // Exact base-rate group delay in samples across `StagesFor(factor)` cascaded
    // 2x stages: sum_{i=0}^{s-1} (OddTaps - 1) / 2^i. May be fractional when
    // `StagesFor(factor)` exceeds `1 + ctz(OddTaps - 1)` (e.g. OddTaps=17,
    // 6 stages -> 31.5 samples).
    static constexpr double DelaySamples(int factor) noexcept
    {
        const int s = StagesFor(factor);
        if (s <= 0)
            return 0.0;
        const double d = static_cast<double>(OddTaps - 1);
        double total = 0.0;
        double scale = 1.0;
        for (int i = 0; i < s; ++i)
        {
            total += d * scale;
            scale *= 0.5;
        }
        return total;
    }

    // Integer base-rate delay; truncates toward zero if DelaySamples(factor) is
    // fractional (exact integer whenever StagesFor(factor) <= 1 + ctz(OddTaps - 1),
    // e.g. up to 5 stages for OddTaps = 17: 0, 16, 24, 28, 30, 31).
    static constexpr int DelayFor(int factor) noexcept
    {
        return static_cast<int>(DelaySamples(factor));
    }

    void Design(double beta = 10.0) noexcept
    {
        for (auto& stage : stages_)
            stage.Design(beta);
    }

    void LoadOuterToInnerTaps(const std::array<double, static_cast<std::size_t>(OddTaps)>& outerToInner,
                              double centre = 0.5) noexcept
    {
        for (auto& stage : stages_)
            stage.LoadOuterToInnerTaps(outerToInner, centre);
    }

    void Prepare(int factor) noexcept
    {
        activeStages_ = StagesFor(factor);
        Reset();
    }

    void Reset() noexcept
    {
        for (auto& stage : stages_)
            stage.Reset();
    }

    int ActiveStages() const noexcept { return activeStages_; }
    int Factor() const noexcept { return 1 << activeStages_; }

    StageType& Stage(int index) noexcept { return stages_[static_cast<std::size_t>(index)]; }
    const StageType& Stage(int index) const noexcept { return stages_[static_cast<std::size_t>(index)]; }

    // Decimate `outFrames * 2^activeStages` interleaved high-rate frames to
    // `outFrames` base-rate frames in place with zero scratch memory.
    void ProcessInPlace(Sample* bufferInterleaved, int outFrames) noexcept
    {
        if (activeStages_ <= 0 || bufferInterleaved == nullptr || outFrames <= 0)
            return;
        int hiFrames = outFrames << activeStages_;
        for (int s = 0; s < activeStages_; ++s)
        {
            const int nextFrames = hiFrames >> 1;
            stages_[static_cast<std::size_t>(s)].DecimateBlock(bufferInterleaved, bufferInterleaved, nextFrames);
            hiFrames = nextFrames;
        }
    }

    // Decimate `outFrames * 2^activeStages` interleaved high-rate frames from `in`
    // into `out` without modifying `in` (safe even when `in == out`).
    void Process(const Sample* inInterleaved, Sample* outInterleaved, int outFrames) noexcept
    {
        if (inInterleaved == nullptr || outInterleaved == nullptr || outFrames <= 0)
            return;
        if (activeStages_ <= 0)
        {
            if (inInterleaved != outInterleaved)
            {
                const std::size_t count = static_cast<std::size_t>(outFrames) * Channels;
                for (std::size_t i = 0; i < count; ++i)
                    outInterleaved[i] = inInterleaved[i];
            }
            return;
        }
        if (inInterleaved == outInterleaved)
        {
            ProcessInPlace(outInterleaved, outFrames);
            return;
        }
        const int factor = 1 << activeStages_;
        const std::size_t inStride = static_cast<std::size_t>(factor) * Channels;
        constexpr std::size_t kScratchSize = (std::size_t(1) << (MaxStages > 1 ? MaxStages - 1 : 0)) * Channels;
        Sample scratch[kScratchSize] {};
        for (int f = 0; f < outFrames; ++f)
        {
            const Sample* src = inInterleaved + static_cast<std::size_t>(f) * inStride;
            Sample* dst = outInterleaved + static_cast<std::size_t>(f) * Channels;
            if (activeStages_ == 1)
            {
                stages_[0].Decimate(src, src + Channels, dst);
            }
            else
            {
                int n = factor >> 1;
                stages_[0].DecimateBlock(src, scratch, n);
                for (int s = 1; s + 1 < activeStages_; ++s)
                {
                    n >>= 1;
                    stages_[static_cast<std::size_t>(s)].DecimateBlock(scratch, scratch, n);
                }
                stages_[static_cast<std::size_t>(activeStages_ - 1)].Decimate(scratch, scratch + Channels, dst);
            }
        }
    }

private:
    std::array<StageType, static_cast<std::size_t>(MaxStages)> stages_ {};
    int activeStages_ = 0;
};

// Arbitrary integer-factor Kaiser-windowed sinc FIR decimator (factor in 1..MaxFactor).
// Designs its unit-DC kernel in Prepare(factor, tapsPerPhase, beta, cutoffRatio) without
// libm calls and keeps zero heap allocations and alignof <= 8.
template <int MaxTapsPerPhase, int MaxFactor = 8, typename Sample = double, int Channels = 1>
class IntegerFactorDecimator
{
    static_assert(MaxTapsPerPhase >= 4, "IntegerFactorDecimator requires MaxTapsPerPhase >= 4");
    static_assert(MaxFactor >= 1, "IntegerFactorDecimator requires MaxFactor >= 1");
    static_assert(Channels >= 1, "IntegerFactorDecimator requires Channels >= 1");
    static_assert(std::is_same_v<Sample, float> || std::is_same_v<Sample, double>
                      || std::is_same_v<Sample, math::Float2> || std::is_same_v<Sample, math::Double2>,
                  "IntegerFactorDecimator supports float, double, Float2, and Double2");

public:
    using Scalar = typename detail::SampleScalarTrait<Sample>::Type;
    static constexpr int kMaxTotalTaps = MaxTapsPerPhase * MaxFactor;
    static constexpr int kMaxStorageTaps = kMaxTotalTaps + 1;

    void Prepare(int factor, int tapsPerPhase, double beta = 8.0, double cutoffRatio = 0.5) noexcept
    {
        factor_ = math::Clamp(factor, 1, MaxFactor);
        tapsPerPhase_ = math::Clamp(tapsPerPhase, 4, MaxTapsPerPhase);
        totalTaps_ = factor_ * tapsPerPhase_;
        hostDelay_ = 0;
        symmetric_ = false;
        delayAt1x_ = false;

        const double safeBeta = (math::IsFinite(beta) && beta >= 0.0) ? math::Clamp(beta, 0.0, 700.0) : 8.0;
        const double safeCutoffRatio = math::IsFinite(cutoffRatio) ? cutoffRatio : 0.5;
        const double half = 0.5 * static_cast<double>(totalTaps_ - 1);
        const double windowRadius = 0.5 * static_cast<double>(totalTaps_);
        const double cutoff = math::Clamp(safeCutoffRatio / static_cast<double>(factor_), 0.01, 0.49);
        const double denom = math::BesselI0(safeBeta);
        double raw[kMaxStorageTaps] {};
        double sum = 0.0;
        for (int k = 0; k < totalTaps_; ++k)
        {
            const double d = static_cast<double>(k) - half;
            const double r = d / windowRadius;
            const double r2 = r * r;
            const double window = (r2 < 1.0) ? (math::BesselI0(safeBeta * math::Sqrt(1.0 - r2)) / denom) : 0.0;
            const double angle = math::kTwoPi * cutoff * d;
            const double sinc = math::Abs(angle) < 1.0e-12 ? 1.0 : math::Sin(angle) / angle;
            const double tap = sinc * window;
            raw[static_cast<std::size_t>(k)] = tap;
            sum += tap;
        }
        const double invSum = (math::IsFinite(sum) && sum != 0.0) ? (1.0 / sum) : 1.0;
        for (int k = 0; k < totalTaps_; ++k)
            taps_[static_cast<std::size_t>(k)] = static_cast<Scalar>(raw[static_cast<std::size_t>(k)] * invSum);
        Reset();
    }

    // Configures an odd-tap (2 * hostDelaySamples * factor + 1) symmetric-folded
    // Kaiser-windowed sinc decimator with exact integer host-sample latency.
    // Set delayAt1x = true for matched integer delay at factor == 1 (pure delay line).
    void PrepareSymmetric(int factor, int hostDelaySamples, double beta = 10.0,
                          double cutoffRatio = 0.45, bool delayAt1x = false) noexcept
    {
        factor_ = math::Clamp(factor, 1, MaxFactor);
        symmetric_ = true;
        delayAt1x_ = delayAt1x;

        if (factor_ <= 1)
        {
            if (delayAt1x_)
            {
                hostDelay_ = math::Clamp(hostDelaySamples, 0, kMaxTotalTaps);
                totalTaps_ = hostDelay_ + 1;
                tapsPerPhase_ = totalTaps_;
            }
            else
            {
                hostDelay_ = 0;
                totalTaps_ = 1;
                tapsPerPhase_ = 1;
            }
            taps_[0] = static_cast<Scalar>(1.0);
            Reset();
            return;
        }

        const int maxDelay = math::Max(1, (kMaxStorageTaps - 1) / (2 * factor_));
        hostDelay_ = math::Clamp(hostDelaySamples, 1, maxDelay);
        tapsPerPhase_ = 2 * hostDelay_;
        totalTaps_ = 2 * hostDelay_ * factor_ + 1;

        const double safeBeta = (math::IsFinite(beta) && beta >= 0.0) ? math::Clamp(beta, 0.0, 700.0) : 10.0;
        const double safeCutoffRatio = math::IsFinite(cutoffRatio) ? cutoffRatio : 0.45;
        const int middle = totalTaps_ / 2;
        const double cutoff = math::Clamp(safeCutoffRatio / static_cast<double>(factor_), 0.01, 0.49);
        const double denom = math::BesselI0(safeBeta);
        // The convolution only reads through the centre tap. Design that
        // half once, retaining the full left-to-right normalization order.
        double raw[kMaxStorageTaps / 2 + 1] {};
        double sum = 0.0;
        for (int k = 0; k <= middle; ++k)
        {
            const double d = static_cast<double>(k) - middle;
            const double r = d / middle;
            const double window = math::BesselI0(safeBeta * math::Sqrt(math::Max(0.0, 1.0 - r * r))) / denom;
            const double sinc = (d == 0.0) ? (2.0 * cutoff) : (math::Sin(math::kTwoPi * cutoff * d) / (math::kPi * d));
            const double tap = sinc * window;
            raw[static_cast<std::size_t>(k)] = tap;
            sum += tap;
        }
        for (int k = middle - 1; k >= 0; --k)
            sum += raw[static_cast<std::size_t>(k)];
        const double invSum = (math::IsFinite(sum) && sum != 0.0) ? (1.0 / sum) : 1.0;
        for (int k = 0; k <= middle; ++k)
            taps_[static_cast<std::size_t>(k)] = static_cast<Scalar>(raw[static_cast<std::size_t>(k)] * invSum);
        Reset();
    }

    void Clear() noexcept { Reset(); }

    void Reset() noexcept
    {
        for (auto& ring : history_)
            ring.fill(Sample {});
        write_ = 0;
    }

    int Factor() const noexcept { return factor_; }
    int TapsPerPhase() const noexcept { return tapsPerPhase_; }
    int TotalTaps() const noexcept { return totalTaps_; }
    double HighRateDelaySamples() const noexcept
    {
        if (factor_ <= 1)
            return delayAt1x_ ? static_cast<double>(hostDelay_) : 0.0;
        return 0.5 * static_cast<double>(totalTaps_ - 1);
    }
    double OutputDelaySamples() const noexcept
    {
        if (factor_ <= 1)
            return delayAt1x_ ? static_cast<double>(hostDelay_) : 0.0;
        return HighRateDelaySamples() / static_cast<double>(factor_);
    }

    template <int C = Channels, typename std::enable_if<C == 1, int>::type = 0>
    void Push(Sample sample) noexcept
    {
        Push(&sample);
    }

    void Push(const Sample* samplePerCh) noexcept
    {
        const int n = totalTaps_;
        if (symmetric_)
        {
            write_ = (write_ == 0 ? n : write_) - 1;
            for (int c = 0; c < Channels; ++c)
            {
                auto& ring = history_[static_cast<std::size_t>(c)];
                ring[static_cast<std::size_t>(write_)] =
                    ring[static_cast<std::size_t>(write_ + n)] = samplePerCh[c];
            }
        }
        else
        {
            for (int c = 0; c < Channels; ++c)
            {
                auto& ring = history_[static_cast<std::size_t>(c)];
                ring[static_cast<std::size_t>(write_)] =
                    ring[static_cast<std::size_t>(write_ + n)] = samplePerCh[c];
            }
            write_ = (write_ + 1 == n) ? 0 : (write_ + 1);
        }
    }

    template <int C = Channels, typename std::enable_if<C == 1, int>::type = 0>
    Sample Output() const noexcept
    {
        Sample out {};
        Output(&out);
        return out;
    }

    void Output(Sample* outPerCh) const noexcept
    {
        if (symmetric_)
        {
            if (factor_ <= 1)
            {
                const int offset = delayAt1x_ ? hostDelay_ : 0;
                for (int c = 0; c < Channels; ++c)
                    outPerCh[c] = history_[static_cast<std::size_t>(c)][static_cast<std::size_t>(write_ + offset)];
                return;
            }
            const int n = totalTaps_;
            for (int c = 0; c < Channels; ++c)
            {
                const Sample* p = history_[static_cast<std::size_t>(c)].data() + write_;
                outPerCh[c] = SymmetricConvolve(p, n);
            }
            return;
        }

        const int n = totalTaps_;
        if (factor_ <= 1)
        {
            const int newest = (write_ == 0 ? n : write_) - 1;
            for (int c = 0; c < Channels; ++c)
                outPerCh[c] = history_[static_cast<std::size_t>(c)][static_cast<std::size_t>(newest)];
            return;
        }
        const int newest = (write_ == 0 ? n : write_) - 1;
        for (int c = 0; c < Channels; ++c)
        {
            const Sample* newestFirstBase = &history_[static_cast<std::size_t>(c)][static_cast<std::size_t>(newest + n)];
            Sample acc {};
            for (int k = 0; k < n; ++k)
                acc += detail::ScaleByTap<Sample>(taps_[static_cast<std::size_t>(k)], newestFirstBase[-k]);
            outPerCh[c] = acc;
        }
    }

    template <int C = Channels, typename std::enable_if<C == 1, int>::type = 0>
    Sample Decimate(const Sample* inFactorSamples) noexcept
    {
        Sample out {};
        Decimate(inFactorSamples, &out);
        return out;
    }

    void Decimate(const Sample* inFactorSamplesPerCh, Sample* outPerCh) noexcept
    {
        if (symmetric_)
        {
            if (factor_ <= 1)
            {
                if (!delayAt1x_)
                {
                    for (int c = 0; c < Channels; ++c)
                        outPerCh[c] = inFactorSamplesPerCh[c];
                    return;
                }
                Push(inFactorSamplesPerCh);
                Output(outPerCh);
                return;
            }
            for (int s = 0; s < factor_; ++s)
                Push(inFactorSamplesPerCh + static_cast<std::size_t>(s) * Channels);
            Output(outPerCh);
            return;
        }

        if (factor_ <= 1)
        {
            for (int c = 0; c < Channels; ++c)
                outPerCh[c] = inFactorSamplesPerCh[c];
            return;
        }

        const int n = totalTaps_;
        for (int c = 0; c < Channels; ++c)
        {
            auto& ring = history_[static_cast<std::size_t>(c)];
            int w = write_;
            for (int s = 0; s < factor_; ++s)
            {
                const Sample x = inFactorSamplesPerCh[static_cast<std::size_t>(s) * Channels + c];
                ring[static_cast<std::size_t>(w)] = ring[static_cast<std::size_t>(w + n)] = x;
                w = (w + 1 == n) ? 0 : (w + 1);
            }
            const Sample* newestFirstBase = &ring[static_cast<std::size_t>(w + n - 1)];
            Sample acc {};
            for (int k = 0; k < n; ++k)
                acc += detail::ScaleByTap<Sample>(taps_[static_cast<std::size_t>(k)], newestFirstBase[-k]);
            outPerCh[c] = acc;
        }
        write_ = (write_ + factor_) % n;
    }

    void DecimateBlock(const Sample* inInterleaved, Sample* outInterleaved, int outFrames) noexcept
    {
        if (inInterleaved == nullptr || outInterleaved == nullptr || outFrames <= 0)
            return;
        const std::size_t inStride = static_cast<std::size_t>(factor_) * Channels;
        for (int i = 0; i < outFrames; ++i)
        {
            Decimate(inInterleaved + static_cast<std::size_t>(i) * inStride,
                     outInterleaved + static_cast<std::size_t>(i) * Channels);
        }
    }

    void DecimatePlanar(const Sample* const* inPerCh, Sample* const* outPerCh, int outFrames) noexcept
    {
        if (inPerCh == nullptr || outPerCh == nullptr || outFrames <= 0)
            return;
        if (factor_ <= 1 && !delayAt1x_)
        {
            for (int c = 0; c < Channels; ++c)
                for (int i = 0; i < outFrames; ++i)
                    outPerCh[c][i] = inPerCh[c][i];
            return;
        }
        Sample chunk[MaxFactor * Channels] {};
        Sample out[Channels] {};
        for (int i = 0; i < outFrames; ++i)
        {
            const std::size_t base = static_cast<std::size_t>(i) * static_cast<std::size_t>(factor_);
            for (int s = 0; s < factor_; ++s)
                for (int c = 0; c < Channels; ++c)
                    chunk[static_cast<std::size_t>(s) * Channels + c] = inPerCh[c][base + s];
            Decimate(chunk, out);
            for (int c = 0; c < Channels; ++c)
                outPerCh[c][i] = out[c];
        }
    }

private:
    Sample SymmetricConvolve(const Sample* p, int n) const noexcept
    {
        const int half = n >> 1;
        if constexpr (std::is_same_v<Sample, double>)
        {
            int i = 0;
            math::Double2 low = math::Double2::Splat(0.0);
            math::Double2 high = math::Double2::Splat(0.0);
            for (; i + 4 <= half; i += 4)
            {
                const math::Double2 reverseLow = math::Double2::Of(p[n - 1 - i], p[n - 2 - i]);
                const math::Double2 reverseHigh = math::Double2::Of(p[n - 3 - i], p[n - 4 - i]);
                low = math::MulAdd(low, math::Double2::Load(&taps_[static_cast<std::size_t>(i)]),
                                   math::Double2::Load(p + i) + reverseLow);
                high = math::MulAdd(high, math::Double2::Load(&taps_[static_cast<std::size_t>(i + 2)]),
                                    math::Double2::Load(p + i + 2) + reverseHigh);
            }
            double s0 = low[0], s1 = low[1], s2 = high[0], s3 = high[1];
            for (; i < half; ++i)
                s0 += taps_[static_cast<std::size_t>(i)] * (p[i] + p[n - 1 - i]);
            if ((n & 1) != 0)
                s0 += taps_[static_cast<std::size_t>(half)] * p[half];
            return (s0 + s1) + (s2 + s3);
        }
        else if constexpr (std::is_same_v<Sample, math::Double2>)
        {
            int i = 0;
            math::Double2 a0 = math::Double2::Splat(0.0);
            math::Double2 a1 = math::Double2::Splat(0.0);
            math::Double2 a2 = math::Double2::Splat(0.0);
            math::Double2 a3 = math::Double2::Splat(0.0);
            for (; i + 4 <= half; i += 4)
            {
                a0 = math::MulAdd(a0, math::Double2::Splat(taps_[static_cast<std::size_t>(i)]),
                                  p[i] + p[n - 1 - i]);
                a1 = math::MulAdd(a1, math::Double2::Splat(taps_[static_cast<std::size_t>(i + 1)]),
                                  p[i + 1] + p[n - 2 - i]);
                a2 = math::MulAdd(a2, math::Double2::Splat(taps_[static_cast<std::size_t>(i + 2)]),
                                  p[i + 2] + p[n - 3 - i]);
                a3 = math::MulAdd(a3, math::Double2::Splat(taps_[static_cast<std::size_t>(i + 3)]),
                                  p[i + 3] + p[n - 4 - i]);
            }
            for (; i < half; ++i)
            {
                a0 = math::MulAdd(a0, math::Double2::Splat(taps_[static_cast<std::size_t>(i)]),
                                  p[i] + p[n - 1 - i]);
            }
            if ((n & 1) != 0)
            {
                a0 = math::MulAdd(a0, math::Double2::Splat(taps_[static_cast<std::size_t>(half)]),
                                  p[half]);
            }
            return (a0 + a1) + (a2 + a3);
        }
        else
        {
            int i = 0;
            Sample a0 {}, a1 {}, a2 {}, a3 {};
            for (; i + 4 <= half; i += 4)
            {
                a0 += detail::ScaleByTap<Sample>(taps_[static_cast<std::size_t>(i)], p[i] + p[n - 1 - i]);
                a1 += detail::ScaleByTap<Sample>(taps_[static_cast<std::size_t>(i + 1)], p[i + 1] + p[n - 2 - i]);
                a2 += detail::ScaleByTap<Sample>(taps_[static_cast<std::size_t>(i + 2)], p[i + 2] + p[n - 3 - i]);
                a3 += detail::ScaleByTap<Sample>(taps_[static_cast<std::size_t>(i + 3)], p[i + 3] + p[n - 4 - i]);
            }
            for (; i < half; ++i)
                a0 += detail::ScaleByTap<Sample>(taps_[static_cast<std::size_t>(i)], p[i] + p[n - 1 - i]);
            if ((n & 1) != 0)
                a0 += detail::ScaleByTap<Sample>(taps_[static_cast<std::size_t>(half)], p[half]);
            return (a0 + a1) + (a2 + a3);
        }
    }

    int factor_ = 1;
    int tapsPerPhase_ = 4;
    int totalTaps_ = 4;
    int hostDelay_ = 0;
    int write_ = 0;
    bool symmetric_ = false;
    bool delayAt1x_ = false;
    std::array<Scalar, kMaxStorageTaps> taps_ {};
    std::array<std::array<Sample, 2 * kMaxStorageTaps>, Channels> history_ {};
};

// Flat through 20 kHz at host rates >= 44.1 kHz. The transition from
// 20 to 24.1 kHz at 44.1 kHz is centred on the host Nyquist frequency.
// Kaiser (ISCAS 1974) gives ~90.8 dB attenuation for 62 taps per phase.
// At 1x this bypasses the FIR. The caller owns any alignment delay.
struct Kaiser31
{
    static constexpr int kHostDelay = 31;
    static constexpr int kTapsPerPhase = 2 * kHostDelay;
    static constexpr double kTransition = (44100.0 - 2.0 * 20000.0) / 44100.0;
    static constexpr double kAttenuation = 8.0 + 2.285 * (math::kTwoPi * kTransition) * kTapsPerPhase;
    static constexpr double kBeta = 0.1102 * (kAttenuation - 8.7);
    static constexpr double kCutoff = 0.5;

    template <int MaxFactor, typename Sample = double, int Channels = 1>
    using Decimator = IntegerFactorDecimator<kTapsPerPhase, MaxFactor, Sample, Channels>;

    template <int MaxFactor, typename Sample, int Channels>
    static void Prepare(Decimator<MaxFactor, Sample, Channels>& filter, int factor) noexcept
    {
        filter.PrepareSymmetric(factor, kHostDelay, kBeta, kCutoff);
    }
};

// Downsample-only mirrored-ring linear-phase FIR half-band stage generic over scalar or Double2.
template <std::size_t Pairs, const std::array<double, Pairs>& Taps, typename Sample>
class LinearPhaseHalfbandDown
{
public:
    void Reset() noexcept
    {
        even_.fill(Sample {});
        odd_.fill(Sample {});
        downWrite_ = 0;
    }

    Sample Downsample(Sample even, Sample odd) noexcept
    {
        even_[downWrite_] = even_[downWrite_ + kSize] = even;
        odd_[downWrite_] = odd_[downWrite_ + kSize] = odd;
        const Sample* evenHead = &even_[downWrite_ + kSize];
        const Sample* oddHead = &odd_[downWrite_ + kSize];
        Sample y = detail::ScaleScalar(0.5, evenHead[-static_cast<std::ptrdiff_t>(Pairs)]);

        if constexpr (Pairs == 4)
        {
            const Sample t0 = detail::ScaleScalar(Taps[0], *(oddHead - 1) + *(oddHead - 8));
            const Sample t1 = detail::ScaleScalar(Taps[1], *(oddHead - 2) + *(oddHead - 7));
            const Sample t2 = detail::ScaleScalar(Taps[2], *(oddHead - 3) + *(oddHead - 6));
            const Sample t3 = detail::ScaleScalar(Taps[3], *(oddHead - 4) + *(oddHead - 5));
            y += (t0 + t1) + (t2 + t3);
        }
        else if constexpr (Pairs >= 8 && (Pairs % 4) == 0)
        {
            Sample s0 {}, s1 {}, s2 {}, s3 {};
            for (std::size_t i = 0; i < Pairs; i += 4)
            {
                s0 += detail::ScaleScalar(Taps[i],     *(oddHead - 1 - i) + *(oddHead - (2 * Pairs - i)));
                s1 += detail::ScaleScalar(Taps[i + 1], *(oddHead - 2 - i) + *(oddHead - (2 * Pairs - 1 - i)));
                s2 += detail::ScaleScalar(Taps[i + 2], *(oddHead - 3 - i) + *(oddHead - (2 * Pairs - 2 - i)));
                s3 += detail::ScaleScalar(Taps[i + 3], *(oddHead - 4 - i) + *(oddHead - (2 * Pairs - 3 - i)));
            }
            y += (s0 + s1) + (s2 + s3);
        }
        else
        {
            for (std::size_t i = 0; i < Pairs; ++i)
                y += detail::ScaleScalar(Taps[i], *(oddHead - 1 - i) + *(oddHead - (2 * Pairs - i)));
        }

        downWrite_ = (downWrite_ + 1) & kMask;
        return y;
    }

private:
    static constexpr std::size_t kSize = 2 * Pairs + 1 <= 16 ? 16
                                       : 2 * Pairs + 1 <= 32 ? 32
                                       : 2 * Pairs + 1 <= 64 ? 64 : 128;
    static constexpr std::size_t kMask = kSize - 1;
    static_assert(2 * Pairs < kSize);

    std::array<Sample, 2 * kSize> even_ {};
    std::array<Sample, 2 * kSize> odd_ {};
    std::size_t downWrite_ = 0;
};

// Up- and down-sampling mirrored-ring linear-phase FIR half-band stage.
template <std::size_t Pairs, const std::array<double, Pairs>& Taps, typename Sample>
class LinearPhaseHalfbandStage
{
public:
    void Reset() noexcept
    {
        up_.fill(Sample {});
        upWrite_ = 0;
        down_.Reset();
    }

    std::array<Sample, 2> Upsample(Sample x) noexcept
    {
        up_[upWrite_] = up_[upWrite_ + kSize] = x;
        const Sample* head = &up_[upWrite_ + kSize];
        const Sample even = head[-static_cast<std::ptrdiff_t>(Pairs)];
        Sample odd {};
        for (std::size_t i = 0; i < Pairs; ++i)
            odd += detail::ScaleScalar(Taps[i], *(head - i) + *(head - (2 * Pairs - 1 - i)));
        upWrite_ = (upWrite_ + 1) & kMask;
        return { even, detail::ScaleScalar(2.0, odd) };
    }

    Sample Downsample(Sample even, Sample odd) noexcept
    {
        return down_.Downsample(even, odd);
    }

private:
    static constexpr std::size_t kSize = 2 * Pairs + 1 <= 16 ? 16
                                       : 2 * Pairs + 1 <= 32 ? 32
                                       : 2 * Pairs + 1 <= 64 ? 64 : 128;
    static constexpr std::size_t kMask = kSize - 1;
    static_assert(2 * Pairs < kSize);

    std::array<Sample, 2 * kSize> up_ {};
    std::size_t upWrite_ = 0;
    LinearPhaseHalfbandDown<Pairs, Taps, Sample> down_ {};
};

// 8x zero-order-hold staircase feed into 3-stage Remez half-band decimation (37-sample latency).
template <typename Sample = math::Double2>
class LinearPhaseDownsampler8x
{
public:
    static constexpr int kLatencySamples = 37;

    void Reset() noexcept
    {
        outer_.Reset();
        middle_.Reset();
        inner_.Reset();
    }

    template <typename Fn>
    Sample ProcessZeroOrderHold(Sample held, Fn&& fn) noexcept
    {
        std::array<Sample, 2> outerResults {};
        for (std::size_t i = 0; i < 2; ++i)
        {
            std::array<Sample, 2> middleResults {};
            for (std::size_t j = 0; j < 2; ++j)
            {
                const Sample first = fn(held);
                const Sample second = fn(held);
                middleResults[j] = inner_.Downsample(first, second);
            }
            outerResults[i] = middle_.Downsample(middleResults[0], middleResults[1]);
        }
        return outer_.Downsample(outerResults[0], outerResults[1]);
    }

    Sample DownsampleInner(Sample even, Sample odd) noexcept { return inner_.Downsample(even, odd); }
    Sample DownsampleMiddle(Sample even, Sample odd) noexcept { return middle_.Downsample(even, odd); }
    Sample DownsampleOuter(Sample even, Sample odd) noexcept { return outer_.Downsample(even, odd); }

private:
    LinearPhaseHalfbandDown<32, kRemez129Taps, Sample> outer_ {};
    LinearPhaseHalfbandDown<8, kRemez33Taps, Sample> middle_ {};
    LinearPhaseHalfbandDown<4, kRemez17Taps, Sample> inner_ {};
};

// Full linear-phase 8x Remez oversampler (74-sample round-trip latency).
template <typename Sample = math::Double2>
class LinearPhaseOversampler8x
{
public:
    static constexpr int kLatencySamples = 74;

    void Reset() noexcept
    {
        outer_.Reset();
        middle_.Reset();
        inner_.Reset();
    }

    template <typename Fn>
    Sample Process(Sample x, Fn&& fn) noexcept
    {
        const auto a = outer_.Upsample(x);
        std::array<Sample, 2> outerResults {};
        for (std::size_t i = 0; i < 2; ++i)
        {
            const auto b = middle_.Upsample(a[i]);
            std::array<Sample, 2> middleResults {};
            for (std::size_t j = 0; j < 2; ++j)
            {
                const auto c = inner_.Upsample(b[j]);
                const Sample first = fn(c[0]);
                const Sample second = fn(c[1]);
                middleResults[j] = inner_.Downsample(first, second);
            }
            outerResults[i] = middle_.Downsample(middleResults[0], middleResults[1]);
        }
        return outer_.Downsample(outerResults[0], outerResults[1]);
    }

private:
    LinearPhaseHalfbandStage<32, kRemez129Taps, Sample> outer_ {};
    LinearPhaseHalfbandStage<8, kRemez33Taps, Sample> middle_ {};
    LinearPhaseHalfbandStage<4, kRemez17Taps, Sample> inner_ {};
};

// Linear-phase polyphase half-band FIR 1x / 2x / 4x / 8x oversampler in Double2 (alignof <= 8)
// with exact integer base-rate group delay:
//   1x -> 0 samples
//   2x -> 31 base-rate samples (-89.4 dB equiripple stopband, <0.0003 dB ripple up to 0.41*fs)
//   4x -> 37 base-rate samples (-98.7 dB Stage 2 stopband + exact 2x-domain +1 integer alignment)
//   8x -> 39 base-rate samples (Recut 15-tap Stage 3 + exact 4x-domain +1 integer alignment)
class StereoFirOversampler
{
public:
    static constexpr int kS1Pairs = 16;
    static constexpr int kS1Len = 32;
    static constexpr int kS2Pairs = 6;
    static constexpr int kS2Len = 12;
    static constexpr int kS3Pairs = 4;
    static constexpr int kS3Len = 8;

    static constexpr int LatencySamples(int factor) noexcept
    {
        if (factor <= 1) return 0;
        if (factor == 2) return 31;
        if (factor <= 4) return 37;
        return 39;
    }

    void Reset() noexcept
    {
        for (int i = 0; i < kS1Len * 2; ++i)
        {
            up1Ring_[i] = math::Double2::Splat(0.0);
            scUp1Ring_[i] = math::Double2::Splat(0.0);
            dn1Even_[i] = math::Double2::Splat(0.0);
            dn1Odd_[i] = math::Double2::Splat(0.0);
        }
        for (int i = 0; i < kS2Len * 2; ++i)
        {
            up2Ring_[i] = math::Double2::Splat(0.0);
            scUp2Ring_[i] = math::Double2::Splat(0.0);
            dn2Even_[i] = math::Double2::Splat(0.0);
            dn2Odd_[i] = math::Double2::Splat(0.0);
        }
        for (int i = 0; i < kS3Len * 2; ++i)
        {
            up3Ring_[i] = math::Double2::Splat(0.0);
            scUp3Ring_[i] = math::Double2::Splat(0.0);
            dn3Even_[i] = math::Double2::Splat(0.0);
            dn3Odd_[i] = math::Double2::Splat(0.0);
        }
        s1Idx_ = 0;
        s2Idx_ = 0;
        s3Idx_ = 0;
        upS1Idx_ = 0;
        scS1Idx_ = 0;
        upS2Idx_ = 0;
        scS2Idx_ = 0;
        upS3Idx_ = 0;
        scS3Idx_ = 0;
        s2AlignPrev_ = math::Double2::Splat(0.0);
        s3AlignPrev_ = math::Double2::Splat(0.0);
    }

    template <typename Fn>
    math::Double2 Process(math::Double2 in, int factor, Fn&& innerSample) noexcept
    {
        if (factor <= 1)
            return innerSample(in);

        math::Double2 up1Even {}, up1Odd {};
        Upsample1(up1Ring_, upS1Idx_, in, up1Even, up1Odd);

        math::Double2 dn1InEven {}, dn1InOdd {};
        if (factor == 2)
        {
            dn1InEven = innerSample(up1Even);
            dn1InOdd = innerSample(up1Odd);
        }
        else if (factor <= 4)
        {
            const math::Double2 s2A = StepStage2(up1Even, innerSample);
            const math::Double2 s2B = StepStage2(up1Odd, innerSample);
            dn1InEven = s2AlignPrev_;
            dn1InOdd = s2A;
            s2AlignPrev_ = s2B;
        }
        else
        {
            const math::Double2 s2A = StepStage2_8x(up1Even, innerSample);
            const math::Double2 s2B = StepStage2_8x(up1Odd, innerSample);
            dn1InEven = s2AlignPrev_;
            dn1InOdd = s2A;
            s2AlignPrev_ = s2B;
        }
        return Downsample1(dn1InEven, dn1InOdd);
    }

    // Dual-input variant locking external sidechain instants to mainIn.
    template <typename Fn>
    math::Double2 ProcessDualIn(math::Double2 mainIn, math::Double2 scIn, bool useSc,
                                int factor, Fn&& innerSample) noexcept
    {
        if (factor <= 1)
            return innerSample(mainIn, scIn);

        math::Double2 up1Even {}, up1Odd {};
        Upsample1(up1Ring_, upS1Idx_, mainIn, up1Even, up1Odd);

        math::Double2 sc1Even = math::Double2::Splat(0.0);
        math::Double2 sc1Odd = math::Double2::Splat(0.0);
        if (useSc)
            Upsample1(scUp1Ring_, scS1Idx_, scIn, sc1Even, sc1Odd);

        math::Double2 dn1InEven {}, dn1InOdd {};
        if (factor == 2)
        {
            dn1InEven = innerSample(up1Even, sc1Even);
            dn1InOdd = innerSample(up1Odd, sc1Odd);
        }
        else if (factor <= 4)
        {
            const math::Double2 s2A = StepStage2DualIn(up1Even, sc1Even, useSc, innerSample);
            const math::Double2 s2B = StepStage2DualIn(up1Odd, sc1Odd, useSc, innerSample);
            dn1InEven = s2AlignPrev_;
            dn1InOdd = s2A;
            s2AlignPrev_ = s2B;
        }
        else
        {
            const math::Double2 s2A = StepStage2DualIn_8x(up1Even, sc1Even, useSc, innerSample);
            const math::Double2 s2B = StepStage2DualIn_8x(up1Odd, sc1Odd, useSc, innerSample);
            dn1InEven = s2AlignPrev_;
            dn1InOdd = s2A;
            s2AlignPrev_ = s2B;
        }
        return Downsample1(dn1InEven, dn1InOdd);
    }

    void UpsampleBlock(const math::Double2* in, math::Double2* outUp, int count, int factor) noexcept
    {
        if (factor <= 1)
        {
            for (int i = 0; i < count; ++i)
                outUp[i] = in[i];
            return;
        }
        if (factor == 2)
        {
            for (int i = 0; i < count; ++i)
                Upsample1(up1Ring_, upS1Idx_, in[i], outUp[2 * i], outUp[2 * i + 1]);
            return;
        }
        if (factor <= 4)
        {
            for (int i = 0; i < count; ++i)
            {
                math::Double2 up1Even {}, up1Odd {};
                Upsample1(up1Ring_, upS1Idx_, in[i], up1Even, up1Odd);
                Upsample2(up2Ring_, upS2Idx_, up1Even, outUp[4 * i], outUp[4 * i + 1]);
                Upsample2(up2Ring_, upS2Idx_, up1Odd, outUp[4 * i + 2], outUp[4 * i + 3]);
            }
            return;
        }
        for (int i = 0; i < count; ++i)
        {
            math::Double2 up1Even {}, up1Odd {};
            Upsample1(up1Ring_, upS1Idx_, in[i], up1Even, up1Odd);
            math::Double2 up2A {}, up2B {}, up2C {}, up2D {};
            Upsample2(up2Ring_, upS2Idx_, up1Even, up2A, up2B);
            Upsample2(up2Ring_, upS2Idx_, up1Odd, up2C, up2D);
            Upsample3(up3Ring_, upS3Idx_, up2A, outUp[8 * i + 0], outUp[8 * i + 1]);
            Upsample3(up3Ring_, upS3Idx_, up2B, outUp[8 * i + 2], outUp[8 * i + 3]);
            Upsample3(up3Ring_, upS3Idx_, up2C, outUp[8 * i + 4], outUp[8 * i + 5]);
            Upsample3(up3Ring_, upS3Idx_, up2D, outUp[8 * i + 6], outUp[8 * i + 7]);
        }
    }

    void UpsampleScBlock(const math::Double2* in, math::Double2* outUp, int count, int factor) noexcept
    {
        if (factor <= 1)
        {
            for (int i = 0; i < count; ++i)
                outUp[i] = in[i];
            return;
        }
        if (factor == 2)
        {
            for (int i = 0; i < count; ++i)
                Upsample1(scUp1Ring_, scS1Idx_, in[i], outUp[2 * i], outUp[2 * i + 1]);
            return;
        }
        if (factor <= 4)
        {
            for (int i = 0; i < count; ++i)
            {
                math::Double2 up1Even {}, up1Odd {};
                Upsample1(scUp1Ring_, scS1Idx_, in[i], up1Even, up1Odd);
                Upsample2(scUp2Ring_, scS2Idx_, up1Even, outUp[4 * i], outUp[4 * i + 1]);
                Upsample2(scUp2Ring_, scS2Idx_, up1Odd, outUp[4 * i + 2], outUp[4 * i + 3]);
            }
            return;
        }
        for (int i = 0; i < count; ++i)
        {
            math::Double2 up1Even {}, up1Odd {};
            Upsample1(scUp1Ring_, scS1Idx_, in[i], up1Even, up1Odd);
            math::Double2 up2A {}, up2B {}, up2C {}, up2D {};
            Upsample2(scUp2Ring_, scS2Idx_, up1Even, up2A, up2B);
            Upsample2(scUp2Ring_, scS2Idx_, up1Odd, up2C, up2D);
            Upsample3(scUp3Ring_, scS3Idx_, up2A, outUp[8 * i + 0], outUp[8 * i + 1]);
            Upsample3(scUp3Ring_, scS3Idx_, up2B, outUp[8 * i + 2], outUp[8 * i + 3]);
            Upsample3(scUp3Ring_, scS3Idx_, up2C, outUp[8 * i + 4], outUp[8 * i + 5]);
            Upsample3(scUp3Ring_, scS3Idx_, up2D, outUp[8 * i + 6], outUp[8 * i + 7]);
        }
    }

    void DownsampleBlock(const math::Double2* inUp, math::Double2* out, int count, int factor) noexcept
    {
        if (factor <= 1)
        {
            for (int i = 0; i < count; ++i)
                out[i] = inUp[i];
            return;
        }
        if (factor == 2)
        {
            for (int i = 0; i < count; ++i)
                out[i] = Downsample1(inUp[2 * i], inUp[2 * i + 1]);
            return;
        }
        if (factor <= 4)
        {
            for (int i = 0; i < count; ++i)
            {
                const math::Double2 s2A = Downsample2(inUp[4 * i], inUp[4 * i + 1]);
                const math::Double2 s2B = Downsample2(inUp[4 * i + 2], inUp[4 * i + 3]);
                const math::Double2 dn1InEven = s2AlignPrev_;
                const math::Double2 dn1InOdd = s2A;
                s2AlignPrev_ = s2B;
                out[i] = Downsample1(dn1InEven, dn1InOdd);
            }
            return;
        }
        for (int i = 0; i < count; ++i)
        {
            const math::Double2 s3_0 = Downsample3(inUp[8 * i + 0], inUp[8 * i + 1]);
            const math::Double2 s3_1 = Downsample3(inUp[8 * i + 2], inUp[8 * i + 3]);
            const math::Double2 s2A = Downsample2(s3AlignPrev_, s3_0);
            s3AlignPrev_ = s3_1;

            const math::Double2 s3_2 = Downsample3(inUp[8 * i + 4], inUp[8 * i + 5]);
            const math::Double2 s3_3 = Downsample3(inUp[8 * i + 6], inUp[8 * i + 7]);
            const math::Double2 s2B = Downsample2(s3AlignPrev_, s3_2);
            s3AlignPrev_ = s3_3;

            const math::Double2 dn1InEven = s2AlignPrev_;
            const math::Double2 dn1InOdd = s2A;
            s2AlignPrev_ = s2B;
            out[i] = Downsample1(dn1InEven, dn1InOdd);
        }
    }

    // Detects exact mono equivalence across a block (e.g. L == R or identical buffers).
    static bool IsMonoEquivalent(const double* left, const double* right, int count) noexcept
    {
        if (left == right)
            return true;
        for (int i = 0; i < count; ++i)
        {
            if (left[i] != right[i])
                return false;
        }
        return true;
    }

public:
    static constexpr double kS1Taps[kS1Pairs] = {
        2.0 * -4.150066084228472e-05, 2.0 * 1.264983081300436e-04,
        2.0 * -3.065639553514469e-04, 2.0 * 6.383055532923791e-04,
        2.0 * -1.199616326249258e-03, 2.0 * 2.091421219448174e-03,
        2.0 * -3.440474712940489e-03, 2.0 * 5.407027497341910e-03,
        2.0 * -8.198891495039256e-03, 2.0 * 1.210590305274489e-02,
        2.0 * -1.757661902862470e-02, 2.0 * 2.540995178772816e-02,
        2.0 * -3.728292930150733e-02, 2.0 * 5.755979556392676e-02,
        2.0 * -1.023384226375416e-01, 2.0 * 3.170461151354840e-01,
    };
    static constexpr double kS1HalfTaps[kS1Pairs] = {
        -4.150066084228472e-05, 1.264983081300436e-04,
        -3.065639553514469e-04, 6.383055532923791e-04,
        -1.199616326249258e-03, 2.091421219448174e-03,
        -3.440474712940489e-03, 5.407027497341910e-03,
        -8.198891495039256e-03, 1.210590305274489e-02,
        -1.757661902862470e-02, 2.540995178772816e-02,
        -3.728292930150733e-02, 5.755979556392676e-02,
        -1.023384226375416e-01, 3.170461151354840e-01,
    };
    static constexpr double kS2Taps[kS2Pairs] = {
        2.0 * -3.470697675343321e-04, 2.0 * 2.513845158834759e-03,
        2.0 * -1.016047562190475e-02, 2.0 * 3.055492430821700e-02,
        2.0 * -8.198454983732804e-02, 2.0 * 3.094233257597153e-01,
    };
    static constexpr double kS2HalfTaps[kS2Pairs] = {
        -3.470697675343321e-04, 2.513845158834759e-03,
        -1.016047562190475e-02, 3.055492430821700e-02,
        -8.198454983732804e-02, 3.094233257597153e-01,
    };
    static constexpr double kS3Taps[kS3Pairs] = {
        -0.003205115988906706, 0.027446552788760393,
        -0.12564503142277744, 0.6014035946229238,
    };
    static constexpr double kS3HalfTaps[kS3Pairs] = {
        0.5 * -0.003205115988906706, 0.5 * 0.027446552788760393,
        0.5 * -0.12564503142277744, 0.5 * 0.6014035946229238,
    };

private:
    static void Upsample1(math::Double2* ring, int& idx, math::Double2 x,
                          math::Double2& outEven, math::Double2& outOdd) noexcept
    {
        const int i = idx;
        ring[i] = x;
        ring[i + kS1Len] = x;

        outOdd = ring[i + kS1Len - 15];

        const math::Double2* base = ring + i + kS1Len;
        math::Double2 a0 = math::Double2::Splat(0.0);
        math::Double2 a1 = math::Double2::Splat(0.0);
        math::Double2 a2 = math::Double2::Splat(0.0);
        math::Double2 a3 = math::Double2::Splat(0.0);
        for (int k = 0; k < kS1Pairs; k += 4)
        {
            a0 += (base[-(k + 0)] + base[-(31 - (k + 0))]) * kS1Taps[k + 0];
            a1 += (base[-(k + 1)] + base[-(31 - (k + 1))]) * kS1Taps[k + 1];
            a2 += (base[-(k + 2)] + base[-(31 - (k + 2))]) * kS1Taps[k + 2];
            a3 += (base[-(k + 3)] + base[-(31 - (k + 3))]) * kS1Taps[k + 3];
        }
        outEven = (a0 + a1) + (a2 + a3);
        idx = (i + 1) & (kS1Len - 1);
    }

    math::Double2 Downsample1(math::Double2 inEven, math::Double2 inOdd) noexcept
    {
        dn1Even_[s1Idx_] = inEven;
        dn1Even_[s1Idx_ + kS1Len] = inEven;
        dn1Odd_[s1Idx_] = inOdd;
        dn1Odd_[s1Idx_ + kS1Len] = inOdd;

        const math::Double2* base = dn1Even_ + s1Idx_ + kS1Len;
        math::Double2 a0 = math::Double2::Splat(0.0);
        math::Double2 a1 = math::Double2::Splat(0.0);
        math::Double2 a2 = math::Double2::Splat(0.0);
        math::Double2 a3 = math::Double2::Splat(0.0);
        for (int k = 0; k < kS1Pairs; k += 4)
        {
            a0 += (base[-(k + 0)] + base[-(31 - (k + 0))]) * kS1HalfTaps[k + 0];
            a1 += (base[-(k + 1)] + base[-(31 - (k + 1))]) * kS1HalfTaps[k + 1];
            a2 += (base[-(k + 2)] + base[-(31 - (k + 2))]) * kS1HalfTaps[k + 2];
            a3 += (base[-(k + 3)] + base[-(31 - (k + 3))]) * kS1HalfTaps[k + 3];
        }
        const math::Double2 direct = dn1Odd_[s1Idx_ + kS1Len - 16] * 0.5;
        s1Idx_ = (s1Idx_ + 1) & (kS1Len - 1);
        return direct + ((a0 + a1) + (a2 + a3));
    }

    static void Upsample2(math::Double2* ring, int& idx, math::Double2 x,
                          math::Double2& outEven, math::Double2& outOdd) noexcept
    {
        const int i = idx;
        ring[i] = x;
        ring[i + kS2Len] = x;

        outOdd = ring[i + kS2Len - 5];
        const math::Double2* ubase = ring + i + kS2Len;
        const math::Double2 p0 = (ubase[-0] + ubase[-11]) * kS2Taps[0];
        const math::Double2 p1 = (ubase[-1] + ubase[-10]) * kS2Taps[1];
        const math::Double2 p2 = (ubase[-2] + ubase[-9]) * kS2Taps[2];
        const math::Double2 p3 = (ubase[-3] + ubase[-8]) * kS2Taps[3];
        const math::Double2 p4 = (ubase[-4] + ubase[-7]) * kS2Taps[4];
        const math::Double2 p5 = (ubase[-5] + ubase[-6]) * kS2Taps[5];
        outEven = (p0 + p1 + p4) + (p2 + p3 + p5);
        idx = (i + 1 >= kS2Len) ? 0 : (i + 1);
    }

    math::Double2 Downsample2(math::Double2 wEven, math::Double2 wOdd) noexcept
    {
        dn2Even_[s2Idx_] = wEven;
        dn2Even_[s2Idx_ + kS2Len] = wEven;
        dn2Odd_[s2Idx_] = wOdd;
        dn2Odd_[s2Idx_ + kS2Len] = wOdd;

        const math::Double2* dbase = dn2Even_ + s2Idx_ + kS2Len;
        const math::Double2 p0 = (dbase[-0] + dbase[-11]) * kS2HalfTaps[0];
        const math::Double2 p1 = (dbase[-1] + dbase[-10]) * kS2HalfTaps[1];
        const math::Double2 p2 = (dbase[-2] + dbase[-9]) * kS2HalfTaps[2];
        const math::Double2 p3 = (dbase[-3] + dbase[-8]) * kS2HalfTaps[3];
        const math::Double2 p4 = (dbase[-4] + dbase[-7]) * kS2HalfTaps[4];
        const math::Double2 p5 = (dbase[-5] + dbase[-6]) * kS2HalfTaps[5];
        const math::Double2 direct = dn2Odd_[s2Idx_ + kS2Len - 6] * 0.5;
        if (++s2Idx_ >= kS2Len)
            s2Idx_ = 0;
        return direct + ((p0 + p1 + p4) + (p2 + p3 + p5));
    }

    template <typename Fn>
    math::Double2 StepStage2(math::Double2 x, Fn&& innerSample) noexcept
    {
        math::Double2 upEven {}, upOdd {};
        Upsample2(up2Ring_, upS2Idx_, x, upEven, upOdd);
        const math::Double2 wEven = innerSample(upEven);
        const math::Double2 wOdd = innerSample(upOdd);
        return Downsample2(wEven, wOdd);
    }

    template <typename Fn>
    math::Double2 StepStage2DualIn(math::Double2 x, math::Double2 sc, bool useSc, Fn&& innerSample) noexcept
    {
        math::Double2 upEven {}, upOdd {};
        Upsample2(up2Ring_, upS2Idx_, x, upEven, upOdd);
        math::Double2 scEven = math::Double2::Splat(0.0);
        math::Double2 scOdd = math::Double2::Splat(0.0);
        if (useSc)
            Upsample2(scUp2Ring_, scS2Idx_, sc, scEven, scOdd);
        const math::Double2 wEven = innerSample(upEven, scEven);
        const math::Double2 wOdd = innerSample(upOdd, scOdd);
        return Downsample2(wEven, wOdd);
    }

    static void Upsample3(math::Double2* ring, int& idx, math::Double2 x,
                          math::Double2& outEven, math::Double2& outOdd) noexcept
    {
        const int i = idx;
        ring[i] = x;
        ring[i + kS3Len] = x;

        outOdd = ring[i + kS3Len - 3];
        const math::Double2* ubase = ring + i + kS3Len;
        const math::Double2 p0 = (ubase[-0] + ubase[-7]) * kS3Taps[0];
        const math::Double2 p1 = (ubase[-1] + ubase[-6]) * kS3Taps[1];
        const math::Double2 p2 = (ubase[-2] + ubase[-5]) * kS3Taps[2];
        const math::Double2 p3 = (ubase[-3] + ubase[-4]) * kS3Taps[3];
        outEven = (p0 + p1) + (p2 + p3);
        idx = (i + 1) & (kS3Len - 1);
    }

    math::Double2 Downsample3(math::Double2 wEven, math::Double2 wOdd) noexcept
    {
        dn3Even_[s3Idx_] = wEven;
        dn3Even_[s3Idx_ + kS3Len] = wEven;
        dn3Odd_[s3Idx_] = wOdd;
        dn3Odd_[s3Idx_ + kS3Len] = wOdd;

        const math::Double2* dbase = dn3Even_ + s3Idx_ + kS3Len;
        const math::Double2 p0 = (dbase[-0] + dbase[-7]) * kS3HalfTaps[0];
        const math::Double2 p1 = (dbase[-1] + dbase[-6]) * kS3HalfTaps[1];
        const math::Double2 p2 = (dbase[-2] + dbase[-5]) * kS3HalfTaps[2];
        const math::Double2 p3 = (dbase[-3] + dbase[-4]) * kS3HalfTaps[3];
        const math::Double2 direct = dn3Odd_[s3Idx_ + kS3Len - 4] * 0.5;
        s3Idx_ = (s3Idx_ + 1) & (kS3Len - 1);
        return direct + ((p0 + p1) + (p2 + p3));
    }

    template <typename Fn>
    math::Double2 StepStage3(math::Double2 x, Fn&& innerSample) noexcept
    {
        math::Double2 upEven {}, upOdd {};
        Upsample3(up3Ring_, upS3Idx_, x, upEven, upOdd);
        const math::Double2 wEven = innerSample(upEven);
        const math::Double2 wOdd = innerSample(upOdd);
        return Downsample3(wEven, wOdd);
    }

    template <typename Fn>
    math::Double2 StepStage3DualIn(math::Double2 x, math::Double2 sc, bool useSc, Fn&& innerSample) noexcept
    {
        math::Double2 upEven {}, upOdd {};
        Upsample3(up3Ring_, upS3Idx_, x, upEven, upOdd);
        math::Double2 scEven = math::Double2::Splat(0.0);
        math::Double2 scOdd = math::Double2::Splat(0.0);
        if (useSc)
            Upsample3(scUp3Ring_, scS3Idx_, sc, scEven, scOdd);
        const math::Double2 wEven = innerSample(upEven, scEven);
        const math::Double2 wOdd = innerSample(upOdd, scOdd);
        return Downsample3(wEven, wOdd);
    }

    template <typename Fn>
    math::Double2 StepStage2_8x(math::Double2 x, Fn&& innerSample) noexcept
    {
        math::Double2 upEven {}, upOdd {};
        Upsample2(up2Ring_, upS2Idx_, x, upEven, upOdd);
        const math::Double2 s3A = StepStage3(upEven, innerSample);
        const math::Double2 s3B = StepStage3(upOdd, innerSample);
        const math::Double2 dn2InEven = s3AlignPrev_;
        const math::Double2 dn2InOdd = s3A;
        s3AlignPrev_ = s3B;
        return Downsample2(dn2InEven, dn2InOdd);
    }

    template <typename Fn>
    math::Double2 StepStage2DualIn_8x(math::Double2 x, math::Double2 sc, bool useSc, Fn&& innerSample) noexcept
    {
        math::Double2 upEven {}, upOdd {};
        Upsample2(up2Ring_, upS2Idx_, x, upEven, upOdd);
        math::Double2 scEven = math::Double2::Splat(0.0);
        math::Double2 scOdd = math::Double2::Splat(0.0);
        if (useSc)
            Upsample2(scUp2Ring_, scS2Idx_, sc, scEven, scOdd);
        const math::Double2 s3A = StepStage3DualIn(upEven, scEven, useSc, innerSample);
        const math::Double2 s3B = StepStage3DualIn(upOdd, scOdd, useSc, innerSample);
        const math::Double2 dn2InEven = s3AlignPrev_;
        const math::Double2 dn2InOdd = s3A;
        s3AlignPrev_ = s3B;
        return Downsample2(dn2InEven, dn2InOdd);
    }

    math::Double2 up1Ring_[kS1Len * 2] {};
    math::Double2 scUp1Ring_[kS1Len * 2] {};
    math::Double2 dn1Even_[kS1Len * 2] {};
    math::Double2 dn1Odd_[kS1Len * 2] {};
    math::Double2 up2Ring_[kS2Len * 2] {};
    math::Double2 scUp2Ring_[kS2Len * 2] {};
    math::Double2 dn2Even_[kS2Len * 2] {};
    math::Double2 dn2Odd_[kS2Len * 2] {};
    math::Double2 up3Ring_[kS3Len * 2] {};
    math::Double2 scUp3Ring_[kS3Len * 2] {};
    math::Double2 dn3Even_[kS3Len * 2] {};
    math::Double2 dn3Odd_[kS3Len * 2] {};
    math::Double2 s2AlignPrev_ {};
    math::Double2 s3AlignPrev_ {};
    int s1Idx_ = 0;
    int s2Idx_ = 0;
    int s3Idx_ = 0;
    int upS1Idx_ = 0;
    int scS1Idx_ = 0;
    int upS2Idx_ = 0;
    int scS2Idx_ = 0;
    int upS3Idx_ = 0;
    int scS3Idx_ = 0;
};

} // namespace protocodus::dsp::oversampling
