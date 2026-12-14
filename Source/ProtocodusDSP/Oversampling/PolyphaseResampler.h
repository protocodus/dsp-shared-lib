#pragma once

// Clean-room streaming arbitrary-ratio & live varispeed polyphase Kaiser-sinc
// sample-rate converter (push/pull streaming API, scalar float/double & stereo Double2).
//
// References:
//   - R. E. Crochiere & L. R. Rabiner, "Multirate Digital Signal Processing",
//     Prentice-Hall, 1983 (polyphase FIR decomposition and rational L/M conversion).
//   - J. O. Smith, "Bandlimited Interpolation - Introduction and Algorithm",
//     CCRMA, Stanford University, 2002 (Kaiser-windowed sinc resampling with
//     sub-phase linear interpolation and automatic downsampling cutoff scaling).
//
// Features:
//   - 4 quality presets (base kernel taps for ratio >= 1; stretched by 1/ratio
//     when downsampling, capped at MaxTaps). The listed stopband figures apply
//     when untruncated, i.e. MaxTaps >= ceil_even(baseTaps / min(1.0, ratio)):
//       * Draft     (16 base taps,  beta=5.0,  ~54 dB untruncated Kaiser stopband)
//       * Normal    (32 base taps,  beta=8.0,  ~81 dB untruncated Kaiser stopband)
//       * High      (64 base taps,  beta=10.5, ~104 dB untruncated Kaiser stopband)
//       * Mastering (128 base taps, beta=12.5, ~122 dB untruncated Kaiser stopband)
//     For high-ratio downsampling (e.g. MaxTaps = 560 for Mastering at
//     192k -> 44.1k) without capping, size MaxTaps >= ceil_even(baseTaps / min(1.0, ratio)).
//     When desired taps exceed MaxTaps, Kaiser beta saturates monotonically
//     along the tier curve for the achievable output-rate tap budget
//     (MaxTaps * min(1, ratio)), preserving monotone passband and worst-case
//     stopband across Draft..Mastering on standard audio rate pairs, and
//     IsKernelTruncated() reports true.
//   - Exact integer rational phase stepping when L = outRate / gcd(in, out) <= Phases
//     (44.1k <-> 48k, 44.1k <-> 88.2k, 44.1k <-> 96k, 192k -> 44.1k, 48k <-> 96k/192k),
//     plus linear sub-phase interpolation across uniform polyphase branches for
//     irrational ratios and smooth click-free live varispeed via PrepareVarispeed()
//     + O(1) SetRatio().
//   - Automatic anti-aliasing lowpass cutoff scaling min(1.0, outRate / inRate)
//     shifted by half the Kaiser transition band (computed against output Nyquist
//     from the stretched active kernel span) to prevent Nyquist aliasing.
//   - Mirrored power-of-two input ring for zero-branch SIMD dot products,
//     O(1) lazy Reset(), NaN/+-Inf sanitization, zero heap allocations, alignof <= 8.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace protocodus::dsp::oversampling {

enum class ResamplerQuality
{
    Draft,     // 16 base taps,  beta = 5.0  (~54 dB untruncated Kaiser stopband; requires MaxTaps >= ceil_even(16 / min(1.0, ratio)))
    Normal,    // 32 base taps,  beta = 8.0  (~81 dB untruncated Kaiser stopband; requires MaxTaps >= ceil_even(32 / min(1.0, ratio)))
    High,      // 64 base taps,  beta = 10.5 (~104 dB untruncated Kaiser stopband; requires MaxTaps >= ceil_even(64 / min(1.0, ratio)))
    Mastering, // 128 base taps, beta = 12.5 (~122 dB untruncated Kaiser stopband; requires MaxTaps >= ceil_even(128 / min(1.0, ratio)))
};

struct ResamplerQualitySpec
{
    std::size_t taps = 64u;
    double beta = 10.5;
};

[[nodiscard]] constexpr ResamplerQualitySpec QualitySpec(ResamplerQuality quality) noexcept
{
    switch (quality)
    {
    case ResamplerQuality::Draft:
        return { 16u, 5.0 };
    case ResamplerQuality::Normal:
        return { 32u, 8.0 };
    case ResamplerQuality::High:
        return { 64u, 10.5 };
    case ResamplerQuality::Mastering:
        return { 128u, 12.5 };
    }
    return { 64u, 10.5 };
}

struct ResampleCounts
{
    std::size_t consumed = 0u;
    std::size_t produced = 0u;
};

static_assert(alignof(ResampleCounts) <= 8,
              "ResampleCounts alignment must stay <= 8 bytes for Rack heap");

namespace detail {

[[nodiscard]] constexpr std::size_t ResamplerNextPow2(std::size_t n) noexcept
{
    std::size_t p = 16u;
    while (p < n)
        p <<= 1u;
    return p;
}

[[nodiscard]] inline std::uint64_t ResamplerGcd64(std::uint64_t a, std::uint64_t b) noexcept
{
    while (b != 0u)
    {
        const std::uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a != 0u ? a : 1u;
}

[[nodiscard]] inline double ResamplerSinc(double x) noexcept
{
    if (!math::IsFinite(x))
        return 0.0;
    if (math::Abs(x) < 1.0e-12)
        return 1.0;
    const double arg = math::kPi * x;
    return math::Sin(arg) / arg;
}

// Monotone piecewise-linear mapping from achievable output-rate tap budget
// (4 -> 0.0, 16 -> 5.0, 32 -> 8.0, 64 -> 10.5, 128 -> 12.5) to Kaiser beta,
// matching QualitySpec() exactly at every tier knot.
[[nodiscard]] inline double ResamplerBetaForBaseTaps(double baseTaps) noexcept
{
    if (!math::IsFinite(baseTaps) || baseTaps <= 4.0)
        return 0.0;
    if (baseTaps <= 16.0)
        return 5.0 * (baseTaps - 4.0) / 12.0;
    if (baseTaps <= 32.0)
        return 5.0 + 3.0 * (baseTaps - 16.0) / 16.0;
    if (baseTaps <= 64.0)
        return 8.0 + 2.5 * (baseTaps - 32.0) / 32.0;
    if (baseTaps <= 128.0)
        return 10.5 + 2.0 * (baseTaps - 64.0) / 64.0;
    return 12.5;
}

// Inverse of Kaiser (1974) beta(A) formula returning stopband attenuation A (dB) >= 21
// (clamps to 50 dB across the tiny 4.5335..4.55126 discontinuity between Kaiser's branches).
[[nodiscard]] inline double ResamplerKaiserAttenFromBeta(double beta) noexcept
{
    if (!math::IsFinite(beta) || beta <= 0.0)
        return 21.0;
    // Kaiser transition at A = 50 dB: beta(50) = 0.1102 * (50 - 8.7) = 4.55126.
    if (beta >= 4.55126)
        return beta / 0.1102 + 8.7;
    double lo = 21.0;
    double hi = 50.0;
    for (int iter = 0; iter < 24; ++iter)
    {
        const double mid = 0.5 * (lo + hi);
        const double d = mid - 21.0;
        const double b = 0.5842 * math::Pow(d, 0.4) + 0.07886 * d;
        if (b < beta)
            lo = mid;
        else
            hi = mid;
    }
    return 0.5 * (lo + hi);
}

template <typename Sample>
struct ResamplerCoeffTrait
{
    using Type = double;
};

template <>
struct ResamplerCoeffTrait<float>
{
    using Type = float;
};

template <typename Sample>
[[nodiscard]] inline Sample ZeroResamplerSample() noexcept
{
    if constexpr (std::is_same_v<Sample, math::Double2>)
        return math::Double2::Splat(0.0);
    else
        return Sample(0);
}

template <typename Sample>
[[nodiscard]] inline Sample SanitizeResamplerSample(Sample x) noexcept
{
    if constexpr (std::is_same_v<Sample, math::Double2>)
    {
        const double l = math::IsFinite(x.v[0]) ? x.v[0] : 0.0;
        const double r = math::IsFinite(x.v[1]) ? x.v[1] : 0.0;
        return math::Double2::Of(l, r);
    }
    else if constexpr (std::is_same_v<Sample, float>)
    {
        return math::IsFinite(x) ? x : 0.0f;
    }
    else
    {
        return math::IsFinite(x) ? x : 0.0;
    }
}

template <typename Sample>
[[nodiscard]] inline bool IsResamplerSampleActive(Sample x) noexcept
{
    if constexpr (std::is_same_v<Sample, math::Double2>)
        return math::Abs(x.v[0]) >= 1.0e-100 || math::Abs(x.v[1]) >= 1.0e-100;
    else if constexpr (std::is_same_v<Sample, float>)
        return math::Abs(x) >= 1.0e-20f;
    else
        return math::Abs(x) >= 1.0e-100;
}

template <typename Sample>
[[nodiscard]] inline Sample FlushResamplerDenormal(Sample x) noexcept
{
    return math::FlushDenormal(x);
}

template <typename Sample>
[[nodiscard]] inline Sample LerpResamplerSample(Sample a, Sample b, double t) noexcept
{
    if constexpr (std::is_same_v<Sample, math::Double2>)
        return math::MulAdd(a, math::Double2::Splat(t), b - a);
    else if constexpr (std::is_same_v<Sample, float>)
        return a + static_cast<float>(t) * (b - a);
    else
        return a + t * (b - a);
}

} // namespace detail

// Streaming push/pull arbitrary-ratio & varispeed polyphase Kaiser-sinc resampler.
// Note: for large (MaxTaps=128, Phases=512) instances (~525 KB in double),
// heap-allocate via std::make_unique rather than placing on the stack.
template <typename Sample = double, std::size_t MaxTaps = 128u, std::size_t Phases = 512u>
class PolyphaseResampler
{
    static_assert(std::is_same_v<Sample, float> || std::is_same_v<Sample, double>
                      || std::is_same_v<Sample, math::Double2>,
                  "PolyphaseResampler supports float, double, or math::Double2");
    static_assert(MaxTaps >= 4u && (MaxTaps % 2u) == 0u,
                  "PolyphaseResampler requires an even MaxTaps >= 4");
    static_assert(Phases >= 16u,
                  "PolyphaseResampler requires Phases >= 16");

public:
    using Coeff = typename detail::ResamplerCoeffTrait<Sample>::Type;

    static constexpr std::size_t kMaxTaps = MaxTaps;
    static constexpr std::size_t kPhases = Phases;
    static constexpr std::size_t kRingSize = detail::ResamplerNextPow2(MaxTaps);
    static constexpr std::size_t kRingMask = kRingSize - 1u;
    static constexpr double kMinRatio = 1.0 / 64.0;
    static constexpr double kMaxRatio = 64.0;

    PolyphaseResampler() noexcept = default;

    // Setup-time preparation for fixed-ratio conversion from inRate to outRate.
    // Automatically scales lowpass cutoff to min(1.0, outRate / inRate) minus half
    // the Kaiser transition band to prevent downsampling aliasing. Uses exact
    // integer rational phase stepping when L = outRate / gcd(in, out) <= Phases.
    void Prepare(double inRate, double outRate,
                 ResamplerQuality quality = ResamplerQuality::High) noexcept
    {
        const double safeIn = (math::IsFinite(inRate) && inRate > 0.0) ? inRate : 48000.0;
        const double safeOut = (math::IsFinite(outRate) && outRate > 0.0) ? outRate : 48000.0;

        const double rawRatio = safeOut / safeIn;
        ratio_ = math::Clamp(rawRatio, kMinRatio, kMaxRatio);
        step_ = 1.0 / ratio_;

        quality_ = quality;
        const double nyqRatio = math::Min(1.0, ratio_);
        ConfigureQuality(quality, nyqRatio);
        cutoffNyq_ = ComputeCutoffNyq(nyqRatio);

        // Check for exact integer rational rate pair with L <= Phases and ratio
        // within [kMinRatio, kMaxRatio] so exact L/M matches clamped ratio_.
        bool useExact = false;
        std::uint64_t lVal = 1u;
        std::uint64_t mVal = 1u;
        if (rawRatio >= kMinRatio && rawRatio <= kMaxRatio
            && safeIn >= 1.0 && safeIn <= 1.0e7 && safeOut >= 1.0 && safeOut <= 1.0e7)
        {
            const double inRounded = math::Round(safeIn);
            const double outRounded = math::Round(safeOut);
            if (math::Abs(safeIn - inRounded) < 1.0e-9 && math::Abs(safeOut - outRounded) < 1.0e-9)
            {
                const auto inInt = static_cast<std::uint64_t>(inRounded);
                const auto outInt = static_cast<std::uint64_t>(outRounded);
                const std::uint64_t g = detail::ResamplerGcd64(outInt, inInt);
                const std::uint64_t lCand = outInt / g;
                const std::uint64_t mCand = inInt / g;
                if (lCand >= 1u && lCand <= static_cast<std::uint64_t>(Phases) && mCand >= 1u)
                {
                    useExact = true;
                    lVal = lCand;
                    mVal = mCand;
                }
            }
        }

        if (useExact)
        {
            exactRational_ = true;
            rationalL_ = lVal;
            rationalM_ = mVal;
            BuildExactRationalTable(lVal);
        }
        else
        {
            exactRational_ = false;
            rationalL_ = 1u;
            rationalM_ = 1u;
            BuildUniformTable();
        }

        prepared_ = true;
        Clear();
    }

    // Setup-time preparation specifically for live varispeed SetRatio() sweeps:
    // builds the uniform (Phases + 1) polyphase table once with anti-aliasing
    // cutoff sized for min(1.0, minRatioCutoff), so runtime SetRatio() is O(1).
    void PrepareVarispeed(ResamplerQuality quality = ResamplerQuality::High,
                          double initialRatio = 1.0,
                          double minRatioCutoff = 1.0) noexcept
    {
        const double safeRatio = (math::IsFinite(initialRatio) && initialRatio > 0.0)
                                     ? math::Clamp(initialRatio, kMinRatio, kMaxRatio)
                                     : 1.0;
        const double safeCut = (math::IsFinite(minRatioCutoff) && minRatioCutoff > 0.0)
                                   ? math::Clamp(minRatioCutoff, kMinRatio, 1.0)
                                   : 1.0;

        ratio_ = safeRatio;
        step_ = 1.0 / ratio_;
        quality_ = quality;
        const double nyqRatio = math::Min(1.0, math::Min(ratio_, safeCut));
        ConfigureQuality(quality, nyqRatio);
        cutoffNyq_ = ComputeCutoffNyq(nyqRatio);
        exactRational_ = false;
        rationalL_ = 1u;
        rationalM_ = 1u;
        BuildUniformTable();

        prepared_ = true;
        Clear();
    }

    // Strictly O(1) audio-thread-safe live varispeed ratio update (outRate / inRate,
    // e.g. 0.25 .. 4.0) without resetting history or rebuilding polyphase tables.
    // Returns false without altering state if `newRatio` is invalid or if the
    // resampler was prepared in exact-rational mode (call `PrepareVarispeed()`
    // at setup time when live ratio modulation is needed). Safe before Prepare().
    bool SetRatio(double newRatio) noexcept
    {
        if (!math::IsFinite(newRatio) || newRatio <= 0.0)
            return false;
        if (prepared_ && exactRational_)
            return false;

        const double clamped = math::Clamp(newRatio, kMinRatio, kMaxRatio);
        ratio_ = clamped;
        step_ = 1.0 / clamped;
        return true;
    }

    // O(1) audio-thread-safe state reset (lazy valid-sample horizon; bit-exact
    // equivalent to a freshly prepared instance).
    void Reset() noexcept
    {
        write_ = 0u;
        validSamples_ = 0u;
        silentSamples_ = kRingSize;
        phase_ = 0.0;
        phaseNum_ = 0u;
        pendingInputNeeded_ = 1u;
    }

    // Setup-time O(N) physical buffer zeroing.
    void Clear() noexcept
    {
        history_.fill(detail::ZeroResamplerSample<Sample>());
        Reset();
    }

    [[nodiscard]] double Ratio() const noexcept { return ratio_; }
    [[nodiscard]] std::size_t ActiveTaps() const noexcept { return activeTaps_; }
    [[nodiscard]] std::size_t DesiredTaps() const noexcept { return desiredTaps_; }
    [[nodiscard]] double EffectiveBeta() const noexcept { return beta_; }
    [[nodiscard]] bool IsKernelTruncated() const noexcept { return truncated_; }
    [[nodiscard]] ResamplerQuality Quality() const noexcept { return quality_; }
    [[nodiscard]] bool IsExactRational() const noexcept { return exactRational_; }
    [[nodiscard]] bool IsPrepared() const noexcept { return prepared_; }
    [[nodiscard]] bool IsSilent() const noexcept { return silentSamples_ >= activeTaps_; }

    // Exact linear-phase group delay in input samples and output samples.
    [[nodiscard]] double GroupDelayInputSamples() const noexcept
    {
        return prepared_ ? static_cast<double>(activeTaps_ / 2u) : 0.0;
    }

    [[nodiscard]] double GroupDelayOutputSamples() const noexcept
    {
        return GroupDelayInputSamples() * ratio_;
    }

    // Conservative upper bound on output frames producible from inFrames inputs.
    [[nodiscard]] std::size_t MaxOutputFrames(std::size_t inFrames) const noexcept
    {
        if (!prepared_)
            return inFrames;
        const double est = (static_cast<double>(inFrames) + 1.0) * ratio_ + 2.0;
        if (!math::IsFinite(est) || est >= 4.0e9)
            return inFrames;
        return static_cast<std::size_t>(math::Ceil(est));
    }

    // Streaming push/pull resampling. Consumes up to inFrames from `in` and
    // writes up to maxOutFrames to `out`, returning {consumed, produced}.
    // Calling Process repeatedly with arbitrary chunk sizes produces a bit-exact
    // identical output stream.
    [[nodiscard]] ResampleCounts Process(const Sample* in, std::size_t inFrames,
                                         Sample* out, std::size_t maxOutFrames) noexcept
    {
        ResampleCounts counts {};
        if (out == nullptr || maxOutFrames == 0u)
            return counts;

        if (!prepared_)
        {
            if (in == nullptr || inFrames == 0u)
                return counts;
            const std::size_t n = math::Min(inFrames, maxOutFrames);
            for (std::size_t i = 0; i < n; ++i)
                out[i] = detail::SanitizeResamplerSample(in[i]);
            counts.consumed = n;
            counts.produced = n;
            return counts;
        }

        std::size_t consumed = 0u;
        std::size_t produced = 0u;
        const std::size_t safeInFrames = (in != nullptr) ? inFrames : 0u;

        while (produced < maxOutFrames)
        {
            while (pendingInputNeeded_ > 0u)
            {
                if (consumed >= safeInFrames)
                {
                    counts.consumed = consumed;
                    counts.produced = produced;
                    return counts;
                }
                PushInput(in[consumed]);
                ++consumed;
                --pendingInputNeeded_;
            }

            if (silentSamples_ >= activeTaps_)
            {
                out[produced] = detail::ZeroResamplerSample<Sample>();
            }
            else if (exactRational_)
            {
                const Coeff* const h = &table_[static_cast<std::size_t>(phaseNum_) * MaxTaps];
                out[produced] = ConvolveSingle(h);
            }
            else
            {
                const double scaled = math::Clamp(phase_, 0.0, 1.0) * static_cast<double>(Phases);
                int idxInt = math::FloorToInt(scaled);
                if (idxInt < 0)
                    idxInt = 0;
                std::size_t idx = static_cast<std::size_t>(idxInt);
                double frac = scaled - static_cast<double>(idx);
                if (idx >= Phases)
                {
                    idx = Phases - 1u;
                    frac = 1.0;
                }
                const Coeff* const h0 = &table_[idx * MaxTaps];
                const Coeff* const h1 = &table_[(idx + 1u) * MaxTaps];
                out[produced] = ConvolveInterp(h0, h1, frac);
            }
            ++produced;

            if (exactRational_)
            {
                phaseNum_ += rationalM_;
                const std::uint64_t whole = phaseNum_ / rationalL_;
                phaseNum_ %= rationalL_;
                pendingInputNeeded_ = static_cast<std::size_t>(whole);
            }
            else
            {
                phase_ += step_;
                if (!math::IsFinite(phase_) || phase_ < 0.0)
                {
                    phase_ = 0.0;
                    pendingInputNeeded_ = 1u;
                }
                else
                {
                    const int whole = math::FloorToInt(phase_);
                    phase_ -= static_cast<double>(whole);
                    pendingInputNeeded_ = whole > 0 ? static_cast<std::size_t>(whole) : 0u;
                }
            }
        }

        counts.consumed = consumed;
        counts.produced = produced;
        return counts;
    }

private:
    void ConfigureQuality(ResamplerQuality quality, double nyqRatio) noexcept
    {
        const ResamplerQualitySpec spec = QualitySpec(quality);
        const double safeNyq = math::Clamp(nyqRatio, kMinRatio, 1.0);
        // Smith (2002) bandlimited downsampling: stretch kernel span by 1/ratio
        // so the transition bandwidth remains constant relative to output Nyquist.
        // When the stretched span exceeds MaxTaps, map the achievable output-rate
        // tap budget (MaxTaps * safeNyq) monotonically along the Kaiser tier curve
        // so higher tiers saturate smoothly at the best-possible MaxTaps filter
        // (preserving BOTH passband and worst-case stopband monotonicity across
        // Draft..Mastering across standard audio rate pairs). Under extreme downsampling
        // ratios on a small MaxTaps where even rectangular beta = 0 cannot fit inside
        // nyqRatio, ComputeCutoffNyq clamps at 0.01 * nyqRatio and stopband widens past Nyquist.
        const double stretched = (safeNyq < 1.0)
            ? (static_cast<double>(spec.taps) / safeNyq)
            : static_cast<double>(spec.taps);
        std::size_t desired = static_cast<std::size_t>(math::Ceil(stretched * 0.5)) * 2u;
        if (desired < 4u)
            desired = 4u;
        desiredTaps_ = desired;
        truncated_ = (desired > MaxTaps);

        std::size_t taps = truncated_ ? MaxTaps : desired;
        taps &= ~std::size_t(1u);
        if (taps < 4u)
            taps = 4u;
        activeTaps_ = taps;

        if (!truncated_)
        {
            beta_ = spec.beta;
        }
        else
        {
            const double effectiveBaseTaps = math::Min(
                static_cast<double>(spec.taps),
                static_cast<double>(MaxTaps) * safeNyq);
            beta_ = math::Min(spec.beta, detail::ResamplerBetaForBaseTaps(effectiveBaseTaps));
        }
        effectiveAttenDb_ = detail::ResamplerKaiserAttenFromBeta(beta_);
    }

    [[nodiscard]] double ComputeCutoffNyq(double nyqRatio) const noexcept
    {
        // Kaiser stopband attenuation A (dB) and half-transition width computed
        // relative to output Nyquist (nyqRatio in units of input Nyquist 0.5*inRate):
        //   halfTransOutNyq = (A - 8) / (2.285 * 2*pi * (activeTaps - 1) * nyqRatio)
        //   cutoffInputNyq  = nyqRatio * (1 - halfTransOutNyq) = nyqRatio - halfTransInputNyq
        // Note: on extreme ratios with a capped MaxTaps where halfTransInputNyq
        // approaches nyqRatio, clamping at 0.01 * nyqRatio widens stopband past Nyquist.
        const double halfTransInputNyq =
            (effectiveAttenDb_ - 8.0) / (2.285 * math::kTwoPi * static_cast<double>(activeTaps_ - 1u));
        const double shifted = nyqRatio - halfTransInputNyq;
        return math::Clamp(shifted, 0.01 * nyqRatio, nyqRatio);
    }

    void BuildPhaseRow(double frac, double invI0Beta, Coeff* dst) const noexcept
    {
        const std::size_t half = activeTaps_ / 2u;
        const double halfD = static_cast<double>(half);
        std::array<double, MaxTaps> row;
        double sum = 0.0;

        for (std::size_t j = 0; j < activeTaps_; ++j)
        {
            const double delta = (static_cast<double>(j) - halfD) + frac;
            const double t = delta / halfD;
            const double rad = math::Max(0.0, 1.0 - t * t);
            const double w = (beta_ > 0.0) ? (math::BesselI0(beta_ * math::Sqrt(rad)) * invI0Beta) : 1.0;
            const double h = cutoffNyq_ * detail::ResamplerSinc(cutoffNyq_ * delta) * w;
            row[j] = h;
            sum += h;
        }

        const double invSum = (math::Abs(sum) > 1.0e-15 && math::IsFinite(sum)) ? (1.0 / sum) : 0.0;
        for (std::size_t j = 0; j < activeTaps_; ++j)
            dst[j] = static_cast<Coeff>(row[j] * invSum);
        for (std::size_t j = activeTaps_; j < MaxTaps; ++j)
            dst[j] = Coeff(0);
    }

    void BuildExactRationalTable(std::uint64_t lCount) noexcept
    {
        const double invI0 = (beta_ > 0.0) ? (1.0 / math::BesselI0(beta_)) : 1.0;
        const double invL = 1.0 / static_cast<double>(lCount);
        for (std::uint64_t p = 0; p < lCount; ++p)
        {
            const double frac = static_cast<double>(p) * invL;
            BuildPhaseRow(frac, invI0, &table_[static_cast<std::size_t>(p) * MaxTaps]);
        }
    }

    void BuildUniformTable() noexcept
    {
        const double invI0 = (beta_ > 0.0) ? (1.0 / math::BesselI0(beta_)) : 1.0;
        const double invPhases = 1.0 / static_cast<double>(Phases);
        for (std::size_t p = 0; p <= Phases; ++p)
        {
            const double frac = static_cast<double>(p) * invPhases;
            BuildPhaseRow(frac, invI0, &table_[p * MaxTaps]);
        }
    }

    void PushInput(Sample raw) noexcept
    {
        const Sample x = detail::SanitizeResamplerSample(raw);
        write_ = (write_ - 1u) & kRingMask;
        history_[write_] = x;
        history_[write_ + kRingSize] = x;

        if (validSamples_ < kRingSize)
            ++validSamples_;

        if (detail::IsResamplerSampleActive(x))
            silentSamples_ = 0u;
        else if (silentSamples_ < kRingSize)
            ++silentSamples_;
    }

    [[nodiscard]] Sample ConvolveSingle(const Coeff* h) const noexcept
    {
        const Sample* const recent = &history_[write_];
        if (validSamples_ < activeTaps_)
        {
            Sample acc = detail::ZeroResamplerSample<Sample>();
            for (std::size_t j = 0; j < validSamples_; ++j)
            {
                if constexpr (std::is_same_v<Sample, math::Double2>)
                    acc = math::MulAdd(acc, math::Double2::Splat(h[j]), recent[j]);
                else
                    acc += h[j] * recent[j];
            }
            return detail::FlushResamplerDenormal(acc);
        }

        if constexpr (std::is_same_v<Sample, double>)
        {
            math::Double2 acc2 = math::Double2::Splat(0.0);
            for (std::size_t j = 0; j < activeTaps_; j += 2u)
            {
                const math::Double2 x2 = math::Double2::Load(&recent[j]);
                const math::Double2 h2 = math::Double2::Load(&h[j]);
                acc2 = math::MulAdd(acc2, h2, x2);
            }
            return math::FlushDenormal(math::Sum(acc2));
        }
        else if constexpr (std::is_same_v<Sample, float>)
        {
            math::Float4 acc4 = math::Float4::Splat(0.0f);
            std::size_t j = 0u;
            for (; j + 3u < activeTaps_; j += 4u)
            {
                const math::Float4 x4 = math::Float4::Load(&recent[j]);
                const math::Float4 h4 = math::Float4::Load(&h[j]);
                acc4 = math::MulAdd(acc4, h4, x4);
            }
            float acc = math::Sum(acc4);
            for (; j < activeTaps_; ++j)
                acc += h[j] * recent[j];
            return math::FlushDenormal(acc);
        }
        else
        {
            math::Double2 acc = math::Double2::Splat(0.0);
            for (std::size_t j = 0; j < activeTaps_; ++j)
                acc = math::MulAdd(acc, math::Double2::Splat(h[j]), recent[j]);
            return math::FlushDenormal(acc);
        }
    }

    [[nodiscard]] Sample ConvolveInterp(const Coeff* h0, const Coeff* h1, double frac) const noexcept
    {
        const Sample* const recent = &history_[write_];
        if (validSamples_ < activeTaps_)
        {
            Sample a0 = detail::ZeroResamplerSample<Sample>();
            Sample a1 = detail::ZeroResamplerSample<Sample>();
            for (std::size_t j = 0; j < validSamples_; ++j)
            {
                if constexpr (std::is_same_v<Sample, math::Double2>)
                {
                    a0 = math::MulAdd(a0, math::Double2::Splat(h0[j]), recent[j]);
                    a1 = math::MulAdd(a1, math::Double2::Splat(h1[j]), recent[j]);
                }
                else
                {
                    a0 += h0[j] * recent[j];
                    a1 += h1[j] * recent[j];
                }
            }
            return detail::FlushResamplerDenormal(detail::LerpResamplerSample(a0, a1, frac));
        }

        if constexpr (std::is_same_v<Sample, double>)
        {
            math::Double2 acc0 = math::Double2::Splat(0.0);
            math::Double2 acc1 = math::Double2::Splat(0.0);
            for (std::size_t j = 0; j < activeTaps_; j += 2u)
            {
                const math::Double2 x2 = math::Double2::Load(&recent[j]);
                acc0 = math::MulAdd(acc0, math::Double2::Load(&h0[j]), x2);
                acc1 = math::MulAdd(acc1, math::Double2::Load(&h1[j]), x2);
            }
            const double y0 = math::Sum(acc0);
            const double y1 = math::Sum(acc1);
            return math::FlushDenormal(y0 + frac * (y1 - y0));
        }
        else if constexpr (std::is_same_v<Sample, float>)
        {
            math::Float4 acc0 = math::Float4::Splat(0.0f);
            math::Float4 acc1 = math::Float4::Splat(0.0f);
            std::size_t j = 0u;
            for (; j + 3u < activeTaps_; j += 4u)
            {
                const math::Float4 x4 = math::Float4::Load(&recent[j]);
                acc0 = math::MulAdd(acc0, math::Float4::Load(&h0[j]), x4);
                acc1 = math::MulAdd(acc1, math::Float4::Load(&h1[j]), x4);
            }
            float y0 = math::Sum(acc0);
            float y1 = math::Sum(acc1);
            for (; j < activeTaps_; ++j)
            {
                y0 += h0[j] * recent[j];
                y1 += h1[j] * recent[j];
            }
            return math::FlushDenormal(y0 + static_cast<float>(frac) * (y1 - y0));
        }
        else
        {
            math::Double2 acc0 = math::Double2::Splat(0.0);
            math::Double2 acc1 = math::Double2::Splat(0.0);
            for (std::size_t j = 0; j < activeTaps_; ++j)
            {
                const math::Double2 x = recent[j];
                acc0 = math::MulAdd(acc0, math::Double2::Splat(h0[j]), x);
                acc1 = math::MulAdd(acc1, math::Double2::Splat(h1[j]), x);
            }
            return math::FlushDenormal(math::MulAdd(acc0, math::Double2::Splat(frac), acc1 - acc0));
        }
    }

    std::array<Coeff, (Phases + 1u) * MaxTaps> table_ {};
    std::array<Sample, 2u * kRingSize> history_ {};
    double ratio_ = 1.0;
    double step_ = 1.0;
    double cutoffNyq_ = 0.9;
    double beta_ = 10.5;
    double effectiveAttenDb_ = 103.98;
    double phase_ = 0.0;
    std::uint64_t rationalL_ = 1u;
    std::uint64_t rationalM_ = 1u;
    std::uint64_t phaseNum_ = 0u;
    std::size_t activeTaps_ = (MaxTaps >= 64u) ? 64u : MaxTaps;
    std::size_t desiredTaps_ = (MaxTaps >= 64u) ? 64u : MaxTaps;
    std::size_t write_ = 0u;
    std::size_t validSamples_ = 0u;
    std::size_t silentSamples_ = kRingSize;
    std::size_t pendingInputNeeded_ = 1u;
    ResamplerQuality quality_ = ResamplerQuality::High;
    bool exactRational_ = false;
    bool truncated_ = false;
    bool prepared_ = false;
};

static_assert(alignof(PolyphaseResampler<double, 128, 256>) <= 8,
              "PolyphaseResampler<double> alignment must stay <= 8 bytes for Rack heap");
static_assert(alignof(PolyphaseResampler<float, 128, 256>) <= 8,
              "PolyphaseResampler<float> alignment must stay <= 8 bytes for Rack heap");
static_assert(alignof(PolyphaseResampler<math::Double2, 128, 256>) <= 8,
              "PolyphaseResampler<Double2> alignment must stay <= 8 bytes for Rack heap");

} // namespace protocodus::dsp::oversampling
