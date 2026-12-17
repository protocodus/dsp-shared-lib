#pragma once

// O(1)-per-bin prefix-sum variable-width spectral smoothing and spectral
// flatness primitives:
//   - Glasberg & Moore (1990) ERB bandwidth (`ErbBandwidthHz`).
//   - Uniform variable-width box running mean via prefix sums (`BuildPrefixSum`,
//     `QueryBoxMean`, `UniformBoxAverage`, `BuildPrefixSumPair`,
//     `UniformBoxAveragePair`), unifying Reform's envelope smoother
//     and Unrest's ERB compaction blur.
//   - Log-frequency 1/k-weighted running mean (`LogFrequencyAveragePlan<MaxBins>`)
//     over +/- halfOct octaves bounded by [minBins, maxBins] and optional ERB
//     floor, supporting both scalar `double` and stereo `Double2` lanes with
//     fractional bin endpoints and optional sparse-4x high-bin interpolation.
//   - O(1)-per-bin arithmetic/geometric spectral flatness via paired prefix sums
//     (`BuildFlatnessPrefixes`, `EvaluateSpectralFlatness`, scalar & `Double2`).
//
// Zero heap allocations, zero banned headers, `alignof <= 8`.
// Extracted from Unrest's SpectralMath.h and Reform's MorphEngine.cpp.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <array>
#include <cstddef>

namespace protocodus::dsp::spectral {

// [spec] Glasberg & Moore (1990), Hearing Research 47(1-2), p. 114:
// Equivalent Rectangular Bandwidth in Hz at centre frequency `freqHz`.
inline double ErbBandwidthHz(double freqHz) noexcept
{
    const double f = (math::IsFinite(freqHz) && freqHz > 0.0) ? freqHz : 0.0;
    return 24.7 * (4.37 * f * 0.001 + 1.0);
}

// Build prefix sums `prefixOut[0..count]`:
//   prefixOut[0] = 0
//   prefixOut[k + 1] = sum_{j=0..k} src[j]
// `prefixOut` must have length >= count + 1.
template <typename T>
inline void BuildPrefixSum(const T* src, double* prefixOut, std::size_t count) noexcept
{
    if (prefixOut == nullptr)
        return;
    prefixOut[0] = 0.0;
    if (src == nullptr || count == 0)
        return;
    double acc = 0.0;
    for (std::size_t k = 0; k < count; ++k)
    {
        const double v = static_cast<double>(src[k]);
        acc += math::IsFinite(v) ? v : 0.0;
        prefixOut[k + 1] = acc;
    }
}

// O(1) arithmetic mean over half-open interval `[lo, hi)` using a prefix array
// from `BuildPrefixSum`. Returns 0.0 when `hi <= lo`.
inline double QueryBoxMean(const double* prefix, std::size_t lo, std::size_t hi) noexcept
{
    if (prefix == nullptr || hi <= lo)
        return 0.0;
    return (prefix[hi] - prefix[lo]) / static_cast<double>(hi - lo);
}

// Variable-width uniform box mean over `count` bins:
//   dst[k] = mean(src[lo[k] .. hi[k] - 1])
// `prefixScratch` must have length >= count + 1. `dst` may alias `src`.
inline void UniformBoxAverage(const double* src, double* dst, double* prefixScratch,
                              std::size_t count, const int* lo, const int* hi) noexcept
{
    if (src == nullptr || dst == nullptr || prefixScratch == nullptr ||
        lo == nullptr || hi == nullptr || count == 0)
    {
        return;
    }
    BuildPrefixSum(src, prefixScratch, count);
    const int n = static_cast<int>(count);
    for (std::size_t k = 0; k < count; ++k)
    {
        const int a = math::Clamp(lo[k], 0, n);
        const int b = math::Clamp(hi[k], a, n);
        dst[k] = (b > a)
                     ? (prefixScratch[static_cast<std::size_t>(b)] -
                        prefixScratch[static_cast<std::size_t>(a)]) /
                           static_cast<double>(b - a)
                     : 0.0;
    }
}

// Build stereo `Double2` prefix sums `prefixOut[0..count]` (NaN/±Inf sanitized to 0.0 per lane).
// Note: like scalar `BuildPrefixSum`, running prefix subtraction is subject to IEEE-754 `double`
// cancellation if finite bins span > ~1e15 dynamic range within the same array.
// `prefixOut` must have length >= count + 1.
inline void BuildPrefixSumPair(const math::Double2* src, math::Double2* prefixOut,
                               std::size_t count) noexcept
{
    if (prefixOut == nullptr)
        return;
    const math::Double2 zero = math::Double2::Splat(0.0);
    prefixOut[0] = zero;
    if (src == nullptr || count == 0)
        return;
    math::Double2 acc = zero;
    for (std::size_t k = 0; k < count; ++k)
    {
        const double v0 = math::IsFinite(src[k][0]) ? src[k][0] : 0.0;
        const double v1 = math::IsFinite(src[k][1]) ? src[k][1] : 0.0;
        acc += math::Double2::Of(v0, v1);
        prefixOut[k + 1] = acc;
    }
}

// Stereo `Double2` variable-width uniform box mean over `count` bins:
//   dst[k] = mean(src[lo[k] .. hi[k] - 1])
// `prefixScratch` must have length >= count + 1. `dst` may alias `src`.
inline void UniformBoxAveragePair(const math::Double2* src, math::Double2* dst,
                                  math::Double2* prefixScratch, std::size_t count,
                                  const int* lo, const int* hi) noexcept
{
    if (src == nullptr || dst == nullptr || prefixScratch == nullptr ||
        lo == nullptr || hi == nullptr || count == 0)
    {
        return;
    }
    BuildPrefixSumPair(src, prefixScratch, count);
    const math::Double2 zero = math::Double2::Splat(0.0);
    const int n = static_cast<int>(count);
    for (std::size_t k = 0; k < count; ++k)
    {
        const int a = math::Clamp(lo[k], 0, n);
        const int b = math::Clamp(hi[k], a, n);
        dst[k] = (b > a)
                     ? (prefixScratch[static_cast<std::size_t>(b)] -
                        prefixScratch[static_cast<std::size_t>(a)]) /
                           math::Double2::Splat(static_cast<double>(b - a))
                     : zero;
    }
}

// Build paired arithmetic and log2 prefix sums over non-negative power bins
// `power[0..bins-1]` for O(1)/bin spectral flatness evaluation.
// `cumArith` and `cumLog2` must each have length >= bins + 1.
inline void BuildFlatnessPrefixes(const double* power, double* cumArith, double* cumLog2,
                                  std::size_t bins, double floorVal = 1.0e-24) noexcept
{
    if (cumArith == nullptr || cumLog2 == nullptr)
        return;
    cumArith[0] = 0.0;
    cumLog2[0] = 0.0;
    if (power == nullptr || bins == 0)
        return;

    const double eps = (math::IsFinite(floorVal) && floorVal > 0.0) ? floorVal : 1.0e-24;
    double aAcc = 0.0;
    double lAcc = 0.0;
    for (std::size_t k = 0; k < bins; ++k)
    {
        const double raw = power[k];
        const double p = (math::IsFinite(raw) && raw > 0.0) ? raw : 0.0;
        aAcc += p;
        lAcc += math::Log2(p + eps);
        cumArith[k + 1] = aAcc;
        cumLog2[k + 1] = lAcc;
    }
}

// Evaluate Wiener spectral flatness (geometric mean / arithmetic mean, in [0, 1])
// over half-open bin range `[lo, hi)` using prefixes from `BuildFlatnessPrefixes`.
// White noise / flat spectrum -> ~1.0; single tonal spike -> approaches 0.0;
// silence -> 0.0.
inline double EvaluateSpectralFlatness(const double* cumArith, const double* cumLog2,
                                       std::size_t lo, std::size_t hi,
                                       double floorVal = 1.0e-24) noexcept
{
    if (cumArith == nullptr || cumLog2 == nullptr || hi <= lo)
        return 0.0;
    const double invSpan = 1.0 / static_cast<double>(hi - lo);
    const double rawMean = (cumArith[hi] - cumArith[lo]) * invSpan;
    if (!(rawMean > 0.0) || !math::IsFinite(rawMean))
        return 0.0;
    const double log2Mean = (cumLog2[hi] - cumLog2[lo]) * invSpan;
    if (!math::IsFinite(log2Mean))
        return 0.0;
    const double eps = (math::IsFinite(floorVal) && floorVal > 0.0) ? floorVal : 1.0e-24;
    return math::Clamp(math::Exp2(log2Mean) / (rawMean + eps), 0.0, 1.0);
}

// Stereo `Double2` paired flatness prefix builder.
// `cumArith` and `cumLog2` must each have length >= bins + 1.
inline void BuildFlatnessPrefixesPair(const math::Double2* power, math::Double2* cumArith,
                                      math::Double2* cumLog2, std::size_t bins,
                                      double floorVal = 1.0e-24) noexcept
{
    if (cumArith == nullptr || cumLog2 == nullptr)
        return;
    const math::Double2 zero = math::Double2::Splat(0.0);
    cumArith[0] = zero;
    cumLog2[0] = zero;
    if (power == nullptr || bins == 0)
        return;

    const double eps = (math::IsFinite(floorVal) && floorVal > 0.0) ? floorVal : 1.0e-24;
    const math::Double2 vEps = math::Double2::Splat(eps);
    math::Double2 aAcc = zero;
    math::Double2 lAcc = zero;
    for (std::size_t k = 0; k < bins; ++k)
    {
        const double r0 = power[k][0];
        const double r1 = power[k][1];
        const math::Double2 p = math::Double2::Of(
            (math::IsFinite(r0) && r0 > 0.0) ? r0 : 0.0,
            (math::IsFinite(r1) && r1 > 0.0) ? r1 : 0.0);
        aAcc += p;
        lAcc += math::Log2(p + vEps);
        cumArith[k + 1] = aAcc;
        cumLog2[k + 1] = lAcc;
    }
}

// Stereo `Double2` Wiener spectral flatness over half-open `[lo, hi)`.
inline math::Double2 EvaluateSpectralFlatnessPair(const math::Double2* cumArith,
                                                  const math::Double2* cumLog2,
                                                  std::size_t lo, std::size_t hi,
                                                  double floorVal = 1.0e-24) noexcept
{
    const math::Double2 zero = math::Double2::Splat(0.0);
    if (cumArith == nullptr || cumLog2 == nullptr || hi <= lo)
        return zero;
    const math::Double2 invSpan = math::Double2::Splat(1.0 / static_cast<double>(hi - lo));
    const math::Double2 rawMean = (cumArith[hi] - cumArith[lo]) * invSpan;
    const math::Double2 log2Mean = (cumLog2[hi] - cumLog2[lo]) * invSpan;
    const double eps = (math::IsFinite(floorVal) && floorVal > 0.0) ? floorVal : 1.0e-24;
    const math::Double2 geom = math::Exp2(log2Mean);
    const double s0 = (rawMean[0] > 0.0 && math::IsFinite(rawMean[0]) && math::IsFinite(log2Mean[0]))
        ? math::Clamp(geom[0] / (rawMean[0] + eps), 0.0, 1.0) : 0.0;
    const double s1 = (rawMean[1] > 0.0 && math::IsFinite(rawMean[1]) && math::IsFinite(log2Mean[1]))
        ? math::Clamp(geom[1] / (rawMean[1] + eps), 0.0, 1.0) : 0.0;
    return math::Double2::Of(s0, s1);
}

// Precomputed O(1)/bin plan for a 1/k-weighted log-frequency running mean
// over +/- `halfOct` octaves (bounded by `[minBins, maxBins]` and optional
// `erbFloor` fraction of local ERB width).
//
// Large instances (e.g. MaxBins = 4097) occupy ~180 KB; allocate on the heap
// when embedded inside a larger processor.
template <std::size_t MaxBins = 4097>
class LogFrequencyAveragePlan
{
    static_assert(MaxBins >= 4, "LogFrequencyAveragePlan requires MaxBins >= 4");

public:
    static constexpr std::size_t kMaxBins = MaxBins;

    // Configure the bin grid and window bounds for `bins` (<= MaxBins) spectral
    // bins (`bins = fftSize / 2 + 1`). Recomputes only when parameters change.
    void Prepare(std::size_t bins, double sampleRate, std::size_t fftSize,
                 double halfOct, double minBins, double maxBins,
                 double erbFloor = 0.0) noexcept
    {
        const std::size_t n = math::Min(bins, MaxBins);
        const double sr = (math::IsFinite(sampleRate) && sampleRate > 0.0) ? sampleRate : 48000.0;
        const std::size_t fft = fftSize >= 2 ? fftSize : (n > 1 ? 2 * (n - 1) : 2);
        const double ho = math::IsFinite(halfOct) ? math::Max(0.0, halfOct) : 0.0;
        const double mn = math::IsFinite(minBins) ? math::Max(0.0, minBins) : 0.0;
        const double mx = math::IsFinite(maxBins) ? math::Max(mn, maxBins) : mn;
        const double ef = math::IsFinite(erbFloor) ? math::Max(0.0, erbFloor) : 0.0;

        if (n == bins_ && sr == sampleRate_ && fft == fftSize_ && ho == halfOct_ &&
            mn == minBins_ && mx == maxBins_ && ef == erbFloor_)
        {
            return;
        }

        const bool gridChanged = (n != bins_ || sr != sampleRate_ || fft != fftSize_);
        bins_ = n;
        sampleRate_ = sr;
        fftSize_ = fft;
        halfOct_ = ho;
        minBins_ = mn;
        maxBins_ = mx;
        erbFloor_ = ef;

        if (gridChanged && n > 0)
        {
            invK_[0] = 0.0;
            cumW_[0] = 0.0;
            double wSum = 0.0;
            const double binsPerHz = static_cast<double>(fftSize_) / sampleRate_;
            erbBins_[0] = ErbBandwidthHz(0.0) * binsPerHz;
            for (std::size_t k = 1; k < n; ++k)
            {
                const double w = 1.0 / static_cast<double>(k);
                invK_[k] = w;
                wSum += w;
                cumW_[k] = wSum;
                const double f = sampleRate_ * static_cast<double>(k) / static_cast<double>(fftSize_);
                erbBins_[k] = ErbBandwidthHz(f) * binsPerHz;
            }
            cumW_[n] = wSum;
        }

        identity_ = (n < 2) || (ho <= 1.0e-4 && mn <= 0.5 && ef <= 0.0);
        if (identity_)
            return;

        const double ratio = math::Exp2(ho);
        const double kMax = static_cast<double>(n - 1);
        const double uMax = static_cast<double>(n) - 0.5;

        auto evalCumW = [&](double u) noexcept -> double {
            const double s = math::Clamp(u - 0.5, 0.0, static_cast<double>(n - 1));
            const std::size_t i0 = static_cast<std::size_t>(s);
            if (i0 >= n - 1)
                return cumW_[n - 1];
            const double frac = s - static_cast<double>(i0);
            return cumW_[i0] + frac * (cumW_[i0 + 1] - cumW_[i0]);
        };

        auto place = [n](double u, int& index, double& frac) noexcept {
            const double sPos = math::Clamp(u - 0.5, 0.0, static_cast<double>(n - 1));
            const int i0 = static_cast<int>(sPos);
            if (i0 >= static_cast<int>(n) - 1)
            {
                index = static_cast<int>(n) - 1;
                frac = 0.0;
            }
            else
            {
                index = i0;
                frac = sPos - static_cast<double>(i0);
            }
        };

        for (std::size_t k = 1; k < n; ++k)
        {
            const double kf = static_cast<double>(k);
            const double rEdge = (kf < (kMax / kf)) ? kf : (kMax / kf);
            const double rEff = (ratio < rEdge) ? ratio : (rEdge > 1.0 ? rEdge : 1.0);
            const double floorBins = ef * erbBins_[k];
            const double hbHi = math::Max(math::Clamp(kf * (rEff - 1.0), mn, mx), floorBins);
            const double hbLo = math::Max(math::Clamp(kf * (1.0 - 1.0 / rEff), mn, mx), floorBins);
            const double uLo = math::Clamp(kf - hbLo, 0.5, uMax);
            const double uHi = math::Clamp(kf + hbHi, 0.5, uMax);
            place(uLo, iLo_[k], fLo_[k]);
            place(uHi, iHi_[k], fHi_[k]);
            const double d = evalCumW(uHi) - evalCumW(uLo);
            den_[k] = d;
            invDen_[k] = (d > 1.0e-12) ? (1.0 / d) : 0.0;
        }
    }

    // Build 1/k-weighted prefix sum `cumOut[0..bins]` (length >= Bins() + 1).
    void BuildWeightedPrefix(const double* src, double* cumOut) const noexcept
    {
        if (src == nullptr || cumOut == nullptr || bins_ == 0)
            return;
        cumOut[0] = 0.0;
        double acc = 0.0;
        for (std::size_t k = 1; k < bins_; ++k)
        {
            const double v = math::IsFinite(src[k]) ? src[k] : 0.0;
            acc += invK_[k] * v;
            cumOut[k] = acc;
        }
        cumOut[bins_] = acc;
    }

    // Evaluate running mean from a prebuilt 1/k-weighted prefix sum.
    // When `sparse` is true, bins >= 64 are evaluated every 4th bin and linearly
    // interpolated in between (for wide meso/macro baselines).
    void EvaluateFromPrefix(const double* cum, const double* src, double* dst,
                            bool sparse = false, double minVal = 1.0e-24) const noexcept
    {
        if (src == nullptr || dst == nullptr || bins_ == 0)
            return;
        if (identity_ || cum == nullptr)
        {
            for (std::size_t k = 0; k < bins_; ++k)
                dst[k] = src[k] > minVal ? src[k] : minVal;
            return;
        }

        auto at = [&](std::size_t k) noexcept -> double {
            const std::size_t hiIdx = static_cast<std::size_t>(iHi_[k]);
            const std::size_t loIdx = static_cast<std::size_t>(iLo_[k]);
            const double hi = cum[hiIdx] + fHi_[k] * (cum[hiIdx + 1] - cum[hiIdx]);
            const double lo = cum[loIdx] + fLo_[k] * (cum[loIdx + 1] - cum[loIdx]);
            const double val = (den_[k] > 1.0e-12) ? ((hi - lo) * invDen_[k]) : src[k];
            return val > minVal ? val : minVal;
        };

        const std::size_t dense = sparse ? math::Min<std::size_t>(bins_, 64) : bins_;
        for (std::size_t k = 1; k < dense; ++k)
            dst[k] = at(k);

        if (dense < bins_)
        {
            std::size_t k = dense;
            double left = at(k - 1);
            while (k < bins_)
            {
                const std::size_t next = (k + 3 < bins_ - 1) ? (k + 3) : (bins_ - 1);
                const double right = at(next);
                const std::size_t span = next - (k - 1);
                const double step = (span == 4)
                                        ? ((right - left) * 0.25)
                                        : ((right - left) / static_cast<double>(span));
                for (std::size_t j = k; j < next; ++j)
                    dst[j] = left + step * static_cast<double>(j - (k - 1));
                dst[next] = right;
                left = right;
                k = next + 1;
            }
        }
        dst[0] = (bins_ > 1) ? dst[1] : (src[0] > minVal ? src[0] : minVal);
    }

    // Convenience one-shot evaluation (`cumScratch` length >= Bins() + 1).
    void Evaluate(const double* src, double* dst, double* cumScratch,
                  bool sparse = false, double minVal = 1.0e-24) const noexcept
    {
        if (!identity_)
            BuildWeightedPrefix(src, cumScratch);
        EvaluateFromPrefix(cumScratch, src, dst, sparse, minVal);
    }

    // Stereo `Double2` 1/k-weighted prefix sum (`cumOut` length >= Bins() + 1).
    void BuildWeightedPrefixPair(const math::Double2* src, math::Double2* cumOut) const noexcept
    {
        if (src == nullptr || cumOut == nullptr || bins_ == 0)
            return;
        cumOut[0] = math::Double2::Splat(0.0);
        math::Double2 acc = math::Double2::Splat(0.0);
        for (std::size_t k = 1; k < bins_; ++k)
        {
            const double s0 = math::IsFinite(src[k][0]) ? src[k][0] : 0.0;
            const double s1 = math::IsFinite(src[k][1]) ? src[k][1] : 0.0;
            acc += math::Double2::Splat(invK_[k]) * math::Double2::Of(s0, s1);
            cumOut[k] = acc;
        }
        cumOut[bins_] = acc;
    }

    // Stereo `Double2` evaluation from prebuilt 1/k-weighted prefix sum.
    void EvaluateFromPrefixPair(const math::Double2* cum, const math::Double2* src,
                                math::Double2* dst, bool sparse = false,
                                double minVal = 1.0e-24) const noexcept
    {
        if (src == nullptr || dst == nullptr || bins_ == 0)
            return;
        const math::Double2 floor2 = math::Double2::Splat(minVal);
        if (identity_ || cum == nullptr)
        {
            for (std::size_t k = 0; k < bins_; ++k)
                dst[k] = math::Max(src[k], floor2);
            return;
        }

        auto at = [&](std::size_t k) noexcept -> math::Double2 {
            const std::size_t hiIdx = static_cast<std::size_t>(iHi_[k]);
            const std::size_t loIdx = static_cast<std::size_t>(iLo_[k]);
            const math::Double2 hi = cum[hiIdx] + math::Double2::Splat(fHi_[k]) * (cum[hiIdx + 1] - cum[hiIdx]);
            const math::Double2 lo = cum[loIdx] + math::Double2::Splat(fLo_[k]) * (cum[loIdx + 1] - cum[loIdx]);
            const math::Double2 val = (den_[k] > 1.0e-12) ? ((hi - lo) * math::Double2::Splat(invDen_[k])) : src[k];
            return math::Max(val, floor2);
        };

        const std::size_t dense = sparse ? math::Min<std::size_t>(bins_, 64) : bins_;
        for (std::size_t k = 1; k < dense; ++k)
            dst[k] = at(k);

        if (dense < bins_)
        {
            std::size_t k = dense;
            math::Double2 left = at(k - 1);
            while (k < bins_)
            {
                const std::size_t next = (k + 3 < bins_ - 1) ? (k + 3) : (bins_ - 1);
                const math::Double2 right = at(next);
                const std::size_t span = next - (k - 1);
                const math::Double2 step =
                    (span == 4)
                        ? ((right - left) * math::Double2::Splat(0.25))
                        : ((right - left) * math::Double2::Splat(1.0 / static_cast<double>(span)));
                for (std::size_t j = k; j < next; ++j)
                    dst[j] = left + step * math::Double2::Splat(static_cast<double>(j - (k - 1)));
                dst[next] = right;
                left = right;
                k = next + 1;
            }
        }
        dst[0] = (bins_ > 1) ? dst[1] : math::Max(src[0], floor2);
    }

    std::size_t Bins() const noexcept { return bins_; }
    bool IsIdentity() const noexcept { return identity_; }

private:
    std::size_t bins_ = 0;
    double sampleRate_ = 0.0;
    std::size_t fftSize_ = 0;
    double halfOct_ = -1.0;
    double minBins_ = -1.0;
    double maxBins_ = -1.0;
    double erbFloor_ = -1.0;
    bool identity_ = true;

    std::array<double, MaxBins> invK_{};
    std::array<double, MaxBins + 1> cumW_{};
    std::array<double, MaxBins> erbBins_{};
    std::array<int, MaxBins> iLo_{};
    std::array<int, MaxBins> iHi_{};
    std::array<double, MaxBins> fLo_{};
    std::array<double, MaxBins> fHi_{};
    std::array<double, MaxBins> den_{};
    std::array<double, MaxBins> invDen_{};
};

static_assert(alignof(LogFrequencyAveragePlan<256>) <= 8,
              "LogFrequencyAveragePlan alignment must stay <= 8 bytes");

} // namespace protocodus::dsp::spectral
