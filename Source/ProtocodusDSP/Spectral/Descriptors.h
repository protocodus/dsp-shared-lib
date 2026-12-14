#pragma once

// Psychophysical frequency scale conversions (Bark, ERB-rate, Mel) and
// MPEG-7 / Peeters (2004) spectral shape descriptors from magnitude or power
// spectra.
//
// References:
//   - H. Traunmuller, "Analytical expressions for the tonotopic sensory scale",
//     JASA, Vol. 88, No. 1, July 1990, pp. 97-100 (Bark scale, Eq. 6 + low/high
//     frequency edge corrections).
//   - B. R. Glasberg and B. C. J. Moore, "Derivation of auditory filter shapes
//     from notched-noise data", Hearing Research, Vol. 47, Nos. 1-2, Aug. 1990,
//     pp. 103-138, Eq. 4 (ERB-rate scale; see `Spectral/PrefixAverage.h` for
//     `ErbBandwidthHz`).
//   - D. O'Shaughnessy, "Speech Communication: Human and Machine", Addison-
//     Wesley, 1987, p. 150 (HTK logarithmic Mel scale).
//   - M. Slaney, "Auditory Toolbox", Interval Research Technical Report
//     #1998-010, 1998 (piecewise linear/logarithmic Mel scale).
//   - G. Peeters, "A large set of audio features for sound description
//     (similarity and classification) in the CUIDADO project", IRCAM Technical
//     Report, April 2004 (MPEG-7 spectral moments, rolloff, slope, crest,
//     flux, flatness).
//
// Zero heap allocations, NaN/Inf/negative and zero-energy guards, zero banned
// headers (<cmath>/<cstring>/<vector>), alignof <= 8.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <cstddef>
#include <type_traits>

namespace protocodus::dsp::spectral {

namespace detail {

constexpr double kLn10 = 2.30258509299404568402;
constexpr double kInvLn10 = 0.43429448190325182765;

// [spec] Slaney (1998) Auditory Toolbox Mel constants:
// linear below 1000 Hz (200/3 Hz per mel -> 15 mel at 1000 Hz),
// logarithmic above 1000 Hz with step ln(6.4) / 27.
constexpr double kSlaneyMinLogHz = 1000.0;
constexpr double kSlaneyMinLogMel = 15.0;
constexpr double kSlaneyHzPerMel = 200.0 / 3.0;
constexpr double kSlaneyLogStep = 0.06875177742094912; // ln(6.4) / 27.0

} // namespace detail

// ============================================================================
// Psychophysical Frequency Scales
// ============================================================================

// [spec] Traunmuller (1990), JASA 88(1), Eq. 6 + low/high edge corrections:
//   z = 26.81 * f / (1960 + f) - 0.53
//   if z < 2.0:  z += 0.15 * (2.0 - z)
//   if z > 20.1: z += 0.22 * (z - 20.1)
// Returns 0.0 for non-finite or <= 0 Hz inputs; clamped >= 0.0.
inline double HzToBark(double freqHz) noexcept
{
    if (!math::IsFinite(freqHz) || !(freqHz > 0.0))
        return 0.0;
    double z = (26.81 * freqHz) / (1960.0 + freqHz) - 0.53;
    if (z < 2.0)
        z += 0.15 * (2.0 - z);
    else if (z > 20.1)
        z += 0.22 * (z - 20.1);
    return math::Max(0.0, z);
}

// Exact analytical inverse of `HzToBark` (Traunmuller 1990).
// Returns 0.0 for non-finite or <= 0 Bark; caps internal z below the 26.28
// asymptote so extreme inputs stay finite.
inline double BarkToHz(double bark) noexcept
{
    if (!math::IsFinite(bark) || !(bark > 0.0))
        return 0.0;
    double z = bark;
    if (z < 2.0)
        z = (z - 0.30) / 0.85;
    else if (z > 20.1)
        z = (z + 4.422) / 1.22;
    // Asymptote of 26.81*f/(1960+f) - 0.53 is z = 26.28 as f -> +Inf.
    z = math::Clamp(z, -0.53, 26.279999);
    const double f = 1960.0 * (z + 0.53) / (26.28 - z);
    return (math::IsFinite(f) && f > 0.0) ? f : 0.0;
}

// [spec] Glasberg & Moore (1990), Hearing Research 47(1-2), Eq. 4:
//   ERB_rate(f) = 21.4 * log10(0.00437 * f + 1).
// Uses `Log1p` to avoid cancellation near 0 Hz. Returns 0.0 for non-finite or <= 0 Hz.
inline double HzToErbRate(double freqHz) noexcept
{
    if (!math::IsFinite(freqHz) || !(freqHz > 0.0))
        return 0.0;
    return (21.4 * detail::kInvLn10) * math::Log1p(0.00437 * freqHz);
}

// Exact analytical inverse of `HzToErbRate` (Glasberg & Moore 1990).
// Uses `Expm1` for exact small-argument roundtrips; clamps ERB-rate to [0, 300]
// to prevent overflow.
inline double ErbRateToHz(double erbRate) noexcept
{
    if (!math::IsFinite(erbRate) || !(erbRate > 0.0))
        return 0.0;
    const double clamped = math::Min(erbRate, 300.0);
    return math::Expm1(clamped * (detail::kLn10 / 21.4)) / 0.00437;
}

enum class MelScale
{
    Htk,   // O'Shaughnessy (1987) / HTK: 2595 * log10(1 + f / 700)
    Slaney // Slaney (1998) Auditory Toolbox: linear < 1 kHz, log >= 1 kHz
};

// Convert frequency in Hz to Mel (`MelScale::Htk` or `MelScale::Slaney`).
// Returns 0.0 for non-finite or <= 0 Hz inputs.
inline double HzToMel(double freqHz, MelScale scale = MelScale::Htk) noexcept
{
    if (!math::IsFinite(freqHz) || !(freqHz > 0.0))
        return 0.0;
    if (scale == MelScale::Slaney)
    {
        if (freqHz < detail::kSlaneyMinLogHz)
            return freqHz / detail::kSlaneyHzPerMel;
        return detail::kSlaneyMinLogMel + math::Log(freqHz / detail::kSlaneyMinLogHz) / detail::kSlaneyLogStep;
    }
    // [spec] O'Shaughnessy (1987) / HTK: 2595 * log10(1 + f / 700).
    return (2595.0 * detail::kInvLn10) * math::Log1p(freqHz / 700.0);
}

// Exact analytical inverse of `HzToMel` (`MelScale::Htk` or `MelScale::Slaney`).
// Returns 0.0 for non-finite or <= 0 mel; clamps extreme inputs to prevent overflow.
inline double MelToHz(double mel, MelScale scale = MelScale::Htk) noexcept
{
    if (!math::IsFinite(mel) || !(mel > 0.0))
        return 0.0;
    if (scale == MelScale::Slaney)
    {
        if (mel < detail::kSlaneyMinLogMel)
            return mel * detail::kSlaneyHzPerMel;
        const double clamped = math::Min(mel, 4000.0);
        return detail::kSlaneyMinLogHz * math::Exp((clamped - detail::kSlaneyMinLogMel) * detail::kSlaneyLogStep);
    }
    const double clamped = math::Min(mel, 20000.0);
    return 700.0 * math::Expm1(clamped * (detail::kLn10 / 2595.0));
}

// ============================================================================
// MPEG-7 / Peeters (2004) Spectral Descriptors
// ============================================================================

// First four standardized spectral moments over a real FFT half-spectrum
// `spectrum[0..bins-1]` spanning `[0, sampleRate / 2]` linearly.
// `kurtosis` is the raw Pearson standardized 4th moment (mu_4 / sigma^4;
// 1.8 for a flat continuous uniform spectrum, 3.0 for a Gaussian; subtract 3.0
// for excess kurtosis). All fields return 0.0 on silence or invalid inputs.
struct SpectralMoments
{
    double centroidHz = 0.0;
    double spreadHz = 0.0;
    double skewness = 0.0;
    double kurtosis = 0.0;
};

static_assert(alignof(SpectralMoments) <= 8,
              "SpectralMoments alignment must stay <= 8 bytes for Rack heap");

// Compute spectral centroid, spread, skewness, and kurtosis (Peeters 2004,
// Section 5.1.1) from a non-negative magnitude or power spectrum `spectrum[0..bins-1]`
// linearly spaced across `[0, sampleRate / 2]`.
// Negative and non-finite bin values are treated as 0.0.
template <typename T>
inline SpectralMoments ComputeSpectralMoments(const T* spectrum, std::size_t bins,
                                              double sampleRate) noexcept
{
    SpectralMoments out {};
    if (spectrum == nullptr || bins == 0 || !math::IsFinite(sampleRate) || !(sampleRate > 0.0))
        return out;

    const double binHz = (bins > 1) ? (0.5 * sampleRate / static_cast<double>(bins - 1)) : 0.0;

    double totalWeight = 0.0;
    double weightedFreq = 0.0;
    for (std::size_t k = 0; k < bins; ++k)
    {
        const double raw = static_cast<double>(spectrum[k]);
        const double w = (math::IsFinite(raw) && raw > 0.0) ? raw : 0.0;
        totalWeight += w;
        weightedFreq += w * (static_cast<double>(k) * binHz);
    }

    if (!(totalWeight > 0.0) || !math::IsFinite(totalWeight) || !math::IsFinite(weightedFreq))
        return out;

    const double centroid = weightedFreq / totalWeight;
    out.centroidHz = centroid;

    double m2 = 0.0;
    double m3 = 0.0;
    double m4 = 0.0;
    for (std::size_t k = 0; k < bins; ++k)
    {
        const double raw = static_cast<double>(spectrum[k]);
        const double w = (math::IsFinite(raw) && raw > 0.0) ? raw : 0.0;
        if (w > 0.0)
        {
            const double d = static_cast<double>(k) * binHz - centroid;
            const double d2 = d * d;
            m2 += w * d2;
            m3 += w * d2 * d;
            m4 += w * d2 * d2;
        }
    }

    const double invW = 1.0 / totalWeight;
    m2 *= invW;
    m3 *= invW;
    m4 *= invW;

    if (!(m2 > 0.0) || !math::IsFinite(m2))
        return out;

    const double spread = math::Sqrt(m2);
    out.spreadHz = spread;

    // Guard against degenerate single-bin rounding noise before dividing by spread^3 / spread^4.
    const double spreadFloor = 1.0e-12 * math::Max(1.0, centroid);
    if (spread > spreadFloor)
    {
        const double sk = m3 / (m2 * spread);
        const double ku = m4 / (m2 * m2);
        out.skewness = math::IsFinite(sk) ? sk : 0.0;
        out.kurtosis = math::IsFinite(ku) ? ku : 0.0;
    }
    return out;
}

// Spectral rolloff frequency in Hz (Peeters 2004, Section 5.1.5):
// frequency of the first bin whose cumulative spectral sum reaches
// `rolloffFraction * total` (default 0.85). Returns 0.0 on silence or invalid inputs.
template <typename T>
inline double SpectralRolloff(const T* spectrum, std::size_t bins, double sampleRate,
                              double rolloffFraction = 0.85) noexcept
{
    if (spectrum == nullptr || bins == 0 || !math::IsFinite(sampleRate) || !(sampleRate > 0.0))
        return 0.0;

    const double frac = math::IsFinite(rolloffFraction)
                            ? math::Clamp(rolloffFraction, 0.0, 1.0)
                            : 0.85;
    const double binHz = (bins > 1) ? (0.5 * sampleRate / static_cast<double>(bins - 1)) : 0.0;

    double total = 0.0;
    for (std::size_t k = 0; k < bins; ++k)
    {
        const double raw = static_cast<double>(spectrum[k]);
        if (math::IsFinite(raw) && raw > 0.0)
            total += raw;
    }
    if (!(total > 0.0) || !math::IsFinite(total))
        return 0.0;

    const double threshold = frac * total;
    double acc = 0.0;
    for (std::size_t k = 0; k < bins; ++k)
    {
        const double raw = static_cast<double>(spectrum[k]);
        if (math::IsFinite(raw) && raw > 0.0)
            acc += raw;
        if (acc >= threshold)
            return static_cast<double>(k) * binHz;
    }
    return static_cast<double>(bins - 1) * binHz;
}

// Level-invariant spectral slope in Hz^-1 (Peeters 2004, Section 5.1.2):
// linear regression slope of the normalized spectrum p[k] = w[k] / sum(w)
// against bin frequency f[k]. Flat spectrum -> 0.0; falling -> negative;
// rising -> positive. Returns 0.0 on silence or bins < 2.
template <typename T>
inline double SpectralSlope(const T* spectrum, std::size_t bins, double sampleRate) noexcept
{
    if (spectrum == nullptr || bins < 2 || !math::IsFinite(sampleRate) || !(sampleRate > 0.0))
        return 0.0;

    const double binHz = 0.5 * sampleRate / static_cast<double>(bins - 1);
    const double meanFreq = 0.25 * sampleRate; // exact mean of k * binHz over k = 0..bins-1

    double total = 0.0;
    double num = 0.0;
    double den = 0.0;
    for (std::size_t k = 0; k < bins; ++k)
    {
        const double raw = static_cast<double>(spectrum[k]);
        const double w = (math::IsFinite(raw) && raw > 0.0) ? raw : 0.0;
        const double df = static_cast<double>(k) * binHz - meanFreq;
        total += w;
        num += df * w;
        den += df * df;
    }

    if (!(total > 0.0) || !(den > 0.0) || !math::IsFinite(total) || !math::IsFinite(num))
        return 0.0;

    const double slope = (num / total) / den;
    return math::IsFinite(slope) ? slope : 0.0;
}

// Spectral crest factor (Peeters 2004, Section 5.1.6):
//   crest = max_k(w[k]) / mean_k(w[k]) in [1, bins].
// Flat spectrum -> 1.0; single pure tone -> bins; silence / NaN -> 0.0.
template <typename T>
inline double SpectralCrest(const T* spectrum, std::size_t bins) noexcept
{
    if (spectrum == nullptr || bins == 0)
        return 0.0;

    double sum = 0.0;
    double peak = 0.0;
    for (std::size_t k = 0; k < bins; ++k)
    {
        const double raw = static_cast<double>(spectrum[k]);
        const double w = (math::IsFinite(raw) && raw > 0.0) ? raw : 0.0;
        sum += w;
        if (w > peak)
            peak = w;
    }
    if (!(sum > 0.0) || !math::IsFinite(sum))
        return 0.0;
    const double mean = sum / static_cast<double>(bins);
    const double crest = peak / mean;
    return math::IsFinite(crest) ? crest : 0.0;
}

enum class FluxNorm
{
    L2, // Euclidean norm: sqrt(sum d[k]^2)
    L1  // Manhattan norm: sum |d[k]|
};

// Spectral flux between `currentSpectrum[0..bins-1]` and `prevSpectrum[0..bins-1]`.
// When `halfWaveRectified` is true, only positive spectral increases max(0, cur - prev)
// are accumulated (standard onset-detection flux). If `prevSpectrum == nullptr`,
// previous bins are treated as zero. Non-finite bins are sanitized to 0.
template <typename T>
inline double SpectralFlux(const T* currentSpectrum, const T* prevSpectrum, std::size_t bins,
                           bool halfWaveRectified = false, FluxNorm norm = FluxNorm::L2) noexcept
{
    if (currentSpectrum == nullptr || bins == 0)
        return 0.0;

    double acc = 0.0;
    for (std::size_t k = 0; k < bins; ++k)
    {
        const double curRaw = static_cast<double>(currentSpectrum[k]);
        const double cur = (math::IsFinite(curRaw) && curRaw > 0.0) ? curRaw : 0.0;
        const double prevRaw = (prevSpectrum != nullptr) ? static_cast<double>(prevSpectrum[k]) : 0.0;
        const double prev = (math::IsFinite(prevRaw) && prevRaw > 0.0) ? prevRaw : 0.0;

        double diff = cur - prev;
        if (halfWaveRectified && diff < 0.0)
            diff = 0.0;

        if (norm == FluxNorm::L1)
            acc += math::Abs(diff);
        else
            acc += diff * diff;
    }

    if (!(acc > 0.0) || !math::IsFinite(acc))
        return 0.0;
    return (norm == FluxNorm::L1) ? acc : math::Sqrt(acc);
}

// Wiener / MPEG-7 spectral flatness (Peeters 2004, Section 5.1.6):
//   SFM = geom_mean(w + floor) / arith_mean(w + floor) in [0, 1].
// Flat non-zero spectrum -> 1.0; tonal spike -> approaches 0.0;
// silence / all-NaN -> 0.0 (never false-reports 1.0 on silence).
template <typename T>
inline double SpectralFlatness(const T* spectrum, std::size_t bins,
                               double floorVal = 1.0e-24) noexcept
{
    if (spectrum == nullptr || bins == 0)
        return 0.0;

    const double eps = (math::IsFinite(floorVal) && floorVal > 0.0) ? floorVal : 1.0e-24;

    double rawSum = 0.0;
    double arithSum = 0.0;
    double log2Sum = 0.0;
    std::size_t k = 0;
    if constexpr (std::is_same<T, float>::value)
    {
        if (eps >= 1.0e-30 && eps <= 1.0e30)
        {
            const math::Float4 vEps = math::Float4::Splat(static_cast<float>(eps));
            const math::Float4 vZero = math::Float4::Splat(0.0f);
            const math::UInt4 vInf = math::UInt4::Splat(0x7f800000u);
            const math::UInt4 vAbsMask = math::UInt4::Splat(0x7fffffffu);
            for (; k + 4 <= bins; k += 4)
            {
                const math::Float4 raw = math::Float4::Load(spectrum + k);
                const math::Int4 fin = (math::BitsOf(raw) & vAbsMask) < vInf;
                const math::Float4 v = math::Select(fin & (raw > vZero), raw, vZero);
                const math::Float4 floored = v + vEps;
                const math::Float4 lg = math::Log2(floored);
                rawSum += static_cast<double>(v[0]) + static_cast<double>(v[1])
                        + static_cast<double>(v[2]) + static_cast<double>(v[3]);
                arithSum += static_cast<double>(floored[0]) + static_cast<double>(floored[1])
                          + static_cast<double>(floored[2]) + static_cast<double>(floored[3]);
                log2Sum += static_cast<double>(lg[0]) + static_cast<double>(lg[1])
                         + static_cast<double>(lg[2]) + static_cast<double>(lg[3]);
            }
        }
    }
    else
    {
        const math::Double2 vEps = math::Double2::Splat(eps);
        for (; k + 2 <= bins; k += 2)
        {
            const double r0 = static_cast<double>(spectrum[k]);
            const double r1 = static_cast<double>(spectrum[k + 1]);
            const double v0 = (math::IsFinite(r0) && r0 > 0.0) ? r0 : 0.0;
            const double v1 = (math::IsFinite(r1) && r1 > 0.0) ? r1 : 0.0;
            rawSum += v0 + v1;
            const math::Double2 floored = math::Double2::Of(v0, v1) + vEps;
            arithSum += floored[0] + floored[1];
            const math::Double2 lg = math::Log2(floored);
            log2Sum += lg[0] + lg[1];
        }
    }
    for (; k < bins; ++k)
    {
        const double raw = static_cast<double>(spectrum[k]);
        const double v = (math::IsFinite(raw) && raw > 0.0) ? raw : 0.0;
        rawSum += v;
        const double floored = v + eps;
        arithSum += floored;
        log2Sum += math::Log2(floored);
    }

    if (!(rawSum > 0.0) || !math::IsFinite(arithSum) || !math::IsFinite(log2Sum))
        return 0.0;

    const double invN = 1.0 / static_cast<double>(bins);
    const double arithMean = arithSum * invN;
    const double geomMean = math::Exp2(log2Sum * invN);
    if (!(arithMean > 0.0) || !math::IsFinite(geomMean))
        return 0.0;
    return math::Clamp(geomMean / arithMean, 0.0, 1.0);
}

} // namespace protocodus::dsp::spectral
