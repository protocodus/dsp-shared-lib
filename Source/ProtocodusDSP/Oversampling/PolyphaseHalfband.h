#pragma once

// Low-latency IIR polyphase allpass half-band upsamplers and decimators:
// - PolyphaseAllpass1<Sample>: 1st-order allpass section supporting float,
//   double, and Double2 lanes (alignof <= 8).
// - PolyphaseHalfband2x<Sample, OrderA, OrderB>: two-branch IIR allpass
//   half-band 2x stage with upsampling, decimation, and denormal flush.
// - Presets:
//   * Fast2Halfband2x<Sample>: 2-pole (1+1 allpass) stage used by
//     multi-stage 1x..16x decimators.
//   * Elliptic12Halfband2x<Sample>: 12-pole (6+6 allpass) elliptic half-band
//     (>159 dB stopband from 0.275*Fs_2x to Nyquist, used by TapeMachine).
//   * Hiir19Halfband2x<Sample>: 19th-order (5+4 allpass) HIIR half-band
//     (~115 dB rejection above 20 kHz @ 44.1 kHz, ~2.6..6.0 sample group delay).
// - Compact float stages Fast2Decimator2x and Hiir19Decimator2x (down only).
// - PolyphaseDecimator<Sample, MaxStages, Stage>: 1x..16x cascaded IIR
//   decimator with KeepStages() history retention and FlushTiny().
// - AdaptivePolyphaseOversampler<Sample, Stage>: sample-rate-adaptive 1x/2x/4x
//   oversampler around nonlinear sample callbacks.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <array>
#include <cstddef>
#include <limits>
#include <type_traits>

namespace protocodus::dsp::oversampling {

namespace detail {

constexpr float kMaxF = std::numeric_limits<float>::max();
constexpr double kMaxD = std::numeric_limits<double>::max();
// Power-of-two safe input ceilings (1-instruction arm64 immediates) with >1e7x
// headroom below max() so cascaded 1st-order allpass stages (L1 gain < 3^N) can
// never overflow internally while passing all normal and hot-bus audio
// (<= 2.0e31f / 9.7e288) bit-identically.
constexpr float kSafeInputF = 0x1.0p104f;
constexpr double kSafeInputD = 0x1.0p960;

// Always-compiled portable FP-compare fallbacks (MSVC parity, unit-tested bit-for-bit).
inline float FlushTinyFinitePortable(float x, float threshold) noexcept
{
    const float ax = math::Abs(x);
    return (ax >= threshold && ax <= kMaxF) ? x : 0.0f;
}

inline double FlushTinyFinitePortable(double x, double threshold) noexcept
{
    const double ax = math::Abs(x);
    return (ax >= threshold && ax <= kMaxD) ? x : 0.0;
}

inline float FlushDenormFastPortable(float x) noexcept
{
    return (math::Abs(x) >= 1.0e-20f) ? x : 0.0f;
}

inline double FlushDenormFastPortable(double x) noexcept
{
    return (math::Abs(x) >= 1.0e-100) ? x : 0.0;
}

inline float SanitizeInputPortable(float x) noexcept
{
    return (math::Abs(x) <= kSafeInputF) ? x : 0.0f;
}

inline double SanitizeInputPortable(double x) noexcept
{
    return (math::Abs(x) <= kSafeInputD) ? x : 0.0;
}

// Fast FP-compare finite+tiny flush: preserves finite values with |x| >= threshold
// bit-for-bit and flushes subnormals/tiny values, NaN, and +-Inf to +0.0.
// Uses <= max() rather than < +Inf so Clang keeps the comparison in FP/SIMD
// registers instead of lowering < +Inf to FP->GP bit-mask moves.
// Precondition: threshold >= 0 and not NaN.
inline float FlushTinyFinite(float x, float threshold) noexcept
{
#if defined(__GNUC__) || defined(__clang__)
    const float ax = math::Abs(x);
    return (static_cast<unsigned>(__builtin_isgreaterequal(ax, threshold))
          & static_cast<unsigned>(__builtin_islessequal(ax, kMaxF))) ? x : 0.0f;
#else
    return FlushTinyFinitePortable(x, threshold);
#endif
}

inline double FlushTinyFinite(double x, double threshold) noexcept
{
#if defined(__GNUC__) || defined(__clang__)
    const double ax = math::Abs(x);
    return (static_cast<unsigned>(__builtin_isgreaterequal(ax, threshold))
          & static_cast<unsigned>(__builtin_islessequal(ax, kMaxD))) ? x : 0.0;
#else
    return FlushTinyFinitePortable(x, threshold);
#endif
}

inline math::Double2 FlushTinyFinite(math::Double2 x, double threshold) noexcept
{
#if defined(PROTOCODUSDSP_VECTOR_LANES)
    const math::Double2 ax = math::Abs(x);
    const math::Double2 lo = math::Double2::Splat(threshold);
    const math::Double2 hi = math::Double2::Splat(kMaxD);
    const math::Double2 zero = math::Double2::Splat(0.0);
    return {((ax.v >= lo.v) & (ax.v <= hi.v)) ? x.v : zero.v};
#else
    return math::Double2::Of(FlushTinyFinite(x[0], threshold), FlushTinyFinite(x[1], threshold));
#endif
}

inline math::Float2 FlushTinyFinite(math::Float2 x, float threshold) noexcept
{
    return math::Float2::Of(FlushTinyFinite(x[0], threshold), FlushTinyFinite(x[1], threshold));
}

// Single-compare per-step denormal + NaN flush for cascades whose inputs are
// bounded by SanitizeInput (so internal allpass states cannot overflow to +-Inf).
inline float FlushDenormFast(float x) noexcept
{
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_isgreaterequal(math::Abs(x), 1.0e-20f) ? x : 0.0f;
#else
    return FlushDenormFastPortable(x);
#endif
}

inline double FlushDenormFast(double x) noexcept
{
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_isgreaterequal(math::Abs(x), 1.0e-100) ? x : 0.0;
#else
    return FlushDenormFastPortable(x);
#endif
}

inline math::Double2 FlushDenormFast(math::Double2 x) noexcept
{
#if defined(PROTOCODUSDSP_VECTOR_LANES)
    const math::Double2 lo = math::Double2::Splat(1.0e-100);
    const math::Double2 zero = math::Double2::Splat(0.0);
    return {math::Abs(x).v >= lo.v ? x.v : zero.v};
#else
    return math::Double2::Of(FlushDenormFast(x[0]), FlushDenormFast(x[1]));
#endif
}

inline math::Float2 FlushDenormFast(math::Float2 x) noexcept
{
    return math::Float2::Of(FlushDenormFast(x[0]), FlushDenormFast(x[1]));
}

// Branchless once-per-call input guard: zeroes NaN, +-Inf, and overflow-imminent
// magnitudes before entering an allpass cascade while preserving all normal and
// hot-bus audio bit-identically (per-lane for Double2 / Float2).
inline float SanitizeInput(float x) noexcept
{
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_islessequal(math::Abs(x), kSafeInputF) ? x : 0.0f;
#else
    return SanitizeInputPortable(x);
#endif
}

inline double SanitizeInput(double x) noexcept
{
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_islessequal(math::Abs(x), kSafeInputD) ? x : 0.0;
#else
    return SanitizeInputPortable(x);
#endif
}

inline math::Double2 SanitizeInput(math::Double2 x) noexcept
{
#if defined(PROTOCODUSDSP_VECTOR_LANES)
    const math::Double2 hi = math::Double2::Splat(kSafeInputD);
    const math::Double2 zero = math::Double2::Splat(0.0);
    return {math::Abs(x).v <= hi.v ? x.v : zero.v};
#else
    return math::Double2::Of(SanitizeInput(x[0]), SanitizeInput(x[1]));
#endif
}

inline math::Float2 SanitizeInput(math::Float2 x) noexcept
{
    return math::Float2::Of(SanitizeInput(x[0]), SanitizeInput(x[1]));
}

inline float FlushState(float x, float threshold) noexcept
{
    const float t = threshold > 0.0f ? threshold : 0.0f;
    return FlushTinyFinite(x, t);
}

inline double FlushState(double x, double threshold) noexcept
{
    const double t = threshold > 0.0 ? threshold : 0.0;
    return FlushTinyFinite(x, t);
}

inline math::Double2 FlushState(math::Double2 x, double threshold) noexcept
{
    const double t = threshold > 0.0 ? threshold : 0.0;
    return FlushTinyFinite(x, t);
}

inline math::Float2 FlushState(math::Float2 x, float threshold) noexcept
{
    const float t = threshold > 0.0f ? threshold : 0.0f;
    return FlushTinyFinite(x, t);
}

inline double FlushDenorm(double x) noexcept { return FlushTinyFinite(x, 1.0e-100); }
inline float FlushDenorm(float x) noexcept { return FlushTinyFinite(x, 1.0e-20f); }
inline math::Float2 FlushDenorm(math::Float2 x) noexcept { return FlushTinyFinite(x, 1.0e-20f); }
inline math::Double2 FlushDenorm(math::Double2 x) noexcept { return FlushTinyFinite(x, 1.0e-100); }

inline void ClearSampleLane(float& s, int lane) noexcept
{
    if (lane == 0)
        s = 0.0f;
}

inline void ClearSampleLane(double& s, int lane) noexcept
{
    if (lane == 0)
        s = 0.0;
}

inline void ClearSampleLane(math::Float2& s, int lane) noexcept
{
    if (lane == 0)
        s = math::Float2::Of(0.0f, s[1]);
    else if (lane == 1)
        s = math::Float2::Of(s[0], 0.0f);
}

inline void ClearSampleLane(math::Double2& s, int lane) noexcept
{
    if (lane == 0)
        s = math::Double2::Of(0.0, s[1]);
    else if (lane == 1)
        s = math::Double2::Of(s[0], 0.0);
}

inline void ClearSampleLane(math::Float4& s, int lane) noexcept
{
    if (lane >= 0 && lane < 4)
    {
        float lanes[4] {};
        s.Store(lanes);
        lanes[lane] = 0.0f;
        s = math::Float4::Load(lanes);
    }
}

} // namespace detail

// First-order allpass building block: y = a * (x - y1) + x1.
template <typename Sample>
struct PolyphaseAllpass1
{
    double a = 0.0;
    Sample x1 {};
    Sample y1 {};

    void Reset() noexcept
    {
        x1 = Sample{};
        y1 = Sample{};
    }

    void ClearLane(int lane) noexcept
    {
        detail::ClearSampleLane(x1, lane);
        detail::ClearSampleLane(y1, lane);
    }

    void FlushTiny(double threshold = 1.0e-20) noexcept
    {
        if constexpr (std::is_same_v<Sample, float> || std::is_same_v<Sample, math::Float2>)
        {
            x1 = detail::FlushState(x1, static_cast<float>(threshold));
            y1 = detail::FlushState(y1, static_cast<float>(threshold));
        }
        else
        {
            x1 = detail::FlushState(x1, threshold);
            y1 = detail::FlushState(y1, threshold);
        }
    }

    Sample Process(Sample x) noexcept
    {
        Sample y {};
        if constexpr (std::is_same_v<Sample, float> || std::is_same_v<Sample, math::Float2>)
            y = static_cast<float>(a) * (x - y1) + x1;
        else
            y = a * (x - y1) + x1;
        x1 = x;
        y1 = detail::FlushDenorm(y);
        return y;
    }
};

// Two-branch polyphase IIR half-band 2x stage.
template <typename Sample, std::size_t OrderA, std::size_t OrderB>
class PolyphaseHalfband2x
{
    static_assert(OrderA >= 1 && OrderB >= 1, "PolyphaseHalfband2x requires at least one allpass per branch");

public:
    PolyphaseHalfband2x() noexcept = default;

    PolyphaseHalfband2x(const double (&coeffsA)[OrderA], const double (&coeffsB)[OrderB]) noexcept
    {
        SetCoefficients(coeffsA, coeffsB);
    }

    void SetCoefficients(const double (&coeffsA)[OrderA], const double (&coeffsB)[OrderB]) noexcept
    {
        for (std::size_t i = 0; i < OrderA; ++i)
        {
            upA_[i].a = coeffsA[i];
            dnA_[i].a = coeffsA[i];
        }
        for (std::size_t i = 0; i < OrderB; ++i)
        {
            upB_[i].a = coeffsB[i];
            dnB_[i].a = coeffsB[i];
        }
    }

    void Reset() noexcept
    {
        for (auto& st : upA_) st.Reset();
        for (auto& st : upB_) st.Reset();
        for (auto& st : dnA_) st.Reset();
        for (auto& st : dnB_) st.Reset();
        dnDelay_ = Sample{};
    }

    void ClearLane(int lane) noexcept
    {
        for (auto& st : upA_) st.ClearLane(lane);
        for (auto& st : upB_) st.ClearLane(lane);
        for (auto& st : dnA_) st.ClearLane(lane);
        for (auto& st : dnB_) st.ClearLane(lane);
        detail::ClearSampleLane(dnDelay_, lane);
    }

    void FlushTiny(double threshold = 1.0e-20) noexcept
    {
        for (auto& st : upA_) st.FlushTiny(threshold);
        for (auto& st : upB_) st.FlushTiny(threshold);
        for (auto& st : dnA_) st.FlushTiny(threshold);
        for (auto& st : dnB_) st.FlushTiny(threshold);
        if constexpr (std::is_same_v<Sample, float> || std::is_same_v<Sample, math::Float2>)
            dnDelay_ = detail::FlushState(dnDelay_, static_cast<float>(threshold));
        else
            dnDelay_ = detail::FlushState(dnDelay_, threshold);
    }

    void Upsample(Sample x, Sample& out0, Sample& out1) noexcept
    {
        constexpr std::size_t kCommon = OrderA < OrderB ? OrderA : OrderB;
        const Sample clean = detail::SanitizeInput(x);
        Sample a = clean;
        Sample b = clean;
        for (std::size_t i = 0; i < kCommon; ++i)
        {
            a = ProcessFast(upA_[i], a);
            b = ProcessFast(upB_[i], b);
        }
        for (std::size_t i = kCommon; i < OrderA; ++i)
            a = ProcessFast(upA_[i], a);
        for (std::size_t i = kCommon; i < OrderB; ++i)
            b = ProcessFast(upB_[i], b);
        out0 = a;
        out1 = b;
    }

    Sample Downsample(Sample in0, Sample in1) noexcept
    {
        constexpr std::size_t kCommon = OrderA < OrderB ? OrderA : OrderB;
        Sample a = detail::SanitizeInput(in0);
        Sample b = dnDelay_;
        dnDelay_ = detail::SanitizeInput(in1);
        for (std::size_t i = 0; i < kCommon; ++i)
        {
            a = ProcessFast(dnA_[i], a);
            b = ProcessFast(dnB_[i], b);
        }
        for (std::size_t i = kCommon; i < OrderA; ++i)
            a = ProcessFast(dnA_[i], a);
        for (std::size_t i = kCommon; i < OrderB; ++i)
            b = ProcessFast(dnB_[i], b);
        if constexpr (std::is_same_v<Sample, float> || std::is_same_v<Sample, math::Float2>)
            return 0.5f * (a + b);
        else
            return 0.5 * (a + b);
    }

    // Alias matching Decimator convention (two consecutive 2x samples -> one 1x sample).
    Sample Decimate(Sample s0, Sample s1) noexcept { return Downsample(s0, s1); }

    // Single-pass 2-branch split on a single input sample (used by parallel detector banks).
    void Split(Sample x, Sample& even, Sample& odd) noexcept
    {
        Upsample(x, even, odd);
    }

    // Block upsample/decimate: interleaves both branches cleanly and defers
    // denormal flushing to once per block for lower per-sample cost.
    void UpsampleBlock(const Sample* src, Sample* dst, int count) noexcept
    {
        constexpr std::size_t kCommon = OrderA < OrderB ? OrderA : OrderB;
        for (int n = 0; n < count; ++n)
        {
            Sample a = src[n];
            Sample b = a;
#if defined(__clang__)
#pragma unroll
#endif
            for (std::size_t i = 0; i < kCommon; ++i)
            {
                a = ProcessNoFlush(upA_[i], a);
                b = ProcessNoFlush(upB_[i], b);
            }
#if defined(__clang__)
#pragma unroll
#endif
            for (std::size_t i = kCommon; i < OrderA; ++i)
                a = ProcessNoFlush(upA_[i], a);
#if defined(__clang__)
#pragma unroll
#endif
            for (std::size_t i = kCommon; i < OrderB; ++i)
                b = ProcessNoFlush(upB_[i], b);
            dst[2 * n] = a;
            dst[2 * n + 1] = b;
        }
        FlushBranch(upA_);
        FlushBranch(upB_);
    }

    void DownsampleBlock(const Sample* src, Sample* dst, int count) noexcept
    {
        constexpr std::size_t kCommon = OrderA < OrderB ? OrderA : OrderB;
        for (int n = 0; n < count; ++n)
        {
            Sample a = src[2 * n];
            Sample b = dnDelay_;
            dnDelay_ = src[2 * n + 1];
#if defined(__clang__)
#pragma unroll
#endif
            for (std::size_t i = 0; i < kCommon; ++i)
            {
                a = ProcessNoFlush(dnA_[i], a);
                b = ProcessNoFlush(dnB_[i], b);
            }
#if defined(__clang__)
#pragma unroll
#endif
            for (std::size_t i = kCommon; i < OrderA; ++i)
                a = ProcessNoFlush(dnA_[i], a);
#if defined(__clang__)
#pragma unroll
#endif
            for (std::size_t i = kCommon; i < OrderB; ++i)
                b = ProcessNoFlush(dnB_[i], b);
            if constexpr (std::is_same_v<Sample, float> || std::is_same_v<Sample, math::Float2>)
                dst[n] = 0.5f * (a + b);
            else
                dst[n] = 0.5 * (a + b);
        }
        FlushBranch(dnA_);
        FlushBranch(dnB_);
        dnDelay_ = detail::FlushDenorm(dnDelay_);
    }

private:
    static inline Sample ProcessFast(PolyphaseAllpass1<Sample>& ap, Sample x) noexcept
    {
        Sample y {};
        if constexpr (std::is_same_v<Sample, float> || std::is_same_v<Sample, math::Float2>)
            y = static_cast<float>(ap.a) * (x - ap.y1) + ap.x1;
        else
            y = ap.a * (x - ap.y1) + ap.x1;
        ap.x1 = x;
        ap.y1 = detail::FlushDenormFast(y);
        return y;
    }

    static inline Sample ProcessNoFlush(PolyphaseAllpass1<Sample>& ap, Sample x) noexcept
    {
        Sample y {};
        if constexpr (std::is_same_v<Sample, float> || std::is_same_v<Sample, math::Float2>)
            y = static_cast<float>(ap.a) * (x - ap.y1) + ap.x1;
        else if constexpr (std::is_same_v<Sample, math::Double2>)
            y = math::MulAdd(ap.x1, Sample::Splat(ap.a), x - ap.y1);
        else
            y = ap.a * (x - ap.y1) + ap.x1;
        ap.x1 = x;
        ap.y1 = y;
        return y;
    }

    template <std::size_t N>
    static inline void FlushBranch(std::array<PolyphaseAllpass1<Sample>, N>& branch) noexcept
    {
        for (auto& ap : branch)
        {
            ap.x1 = detail::FlushDenorm(ap.x1);
            ap.y1 = detail::FlushDenorm(ap.y1);
        }
    }

    std::array<PolyphaseAllpass1<Sample>, OrderA> upA_ {};
    std::array<PolyphaseAllpass1<Sample>, OrderB> upB_ {};
    std::array<PolyphaseAllpass1<Sample>, OrderA> dnA_ {};
    std::array<PolyphaseAllpass1<Sample>, OrderB> dnB_ {};
    Sample dnDelay_ {};
};

// Lightweight 2-pole (1+1 allpass) polyphase half-band stage.
template <typename Sample = float>
struct Fast2Halfband2x : PolyphaseHalfband2x<Sample, 1, 1>
{
    static constexpr double kCoeffsA[1] = { 0.165728 };
    static constexpr double kCoeffsB[1] = { 0.590836 };

    Fast2Halfband2x() noexcept : PolyphaseHalfband2x<Sample, 1, 1>(kCoeffsA, kCoeffsB) {}
};

// 12-pole (6+6 allpass) elliptic polyphase half-band (>159 dB stopband from 0.275*Fs_2x).
template <typename Sample = double>
struct Elliptic12Halfband2x : PolyphaseHalfband2x<Sample, 6, 6>
{
    static constexpr double kCoeffsA[6] = {
        0.0167746667772356, 0.1390214881971781, 0.3325011117394730,
        0.5376610531448797, 0.7214184024215798, 0.8821858402078163
    };
    static constexpr double kCoeffsB[6] = {
        0.0650131927444596, 0.2309412999084093, 0.4364942348420355,
        0.6329609551399350, 0.8037808679111226, 0.9599687404800676
    };

    Elliptic12Halfband2x() noexcept : PolyphaseHalfband2x<Sample, 6, 6>(kCoeffsA, kCoeffsB) {}
};

// 19th-order (5+4 allpass) HIIR polyphase half-band (115 dB image rejection above 20 kHz @ 44.1 kHz).
template <typename Sample = math::Double2>
struct Hiir19Halfband2x : PolyphaseHalfband2x<Sample, 5, 4>
{
    static constexpr double kCoeffsA[5] = {
        0.0310303267907749, 0.2402256562366132, 0.5176106523471143,
        0.7568244385161126, 0.9519548264546805
    };
    static constexpr double kCoeffsB[4] = {
        0.1170549006872979, 0.3795013507633253, 0.6444065819179877, 0.8572522619229995
    };

    Hiir19Halfband2x() noexcept : PolyphaseHalfband2x<Sample, 5, 4>(kCoeffsA, kCoeffsB) {}
};

// Fixed-coefficient, down-only versions. Fast2 matches the general float
// stage, including the per-step flush of the stored (not returned) outputs.
// Keep each pair of input and output histories contiguous for both phases.
class Fast2Decimator2x
{
    using Profile = Fast2Halfband2x<float>;

public:
    void Reset() noexcept { *this = {}; }

    float Decimate(float even, float odd) noexcept
    {
        const float cEven = detail::SanitizeInput(even);
        const float cOdd = detail::SanitizeInput(odd);
        const float a = static_cast<float>(Profile::kCoeffsA[0]) * (cEven - y_[0]) + x_[0];
        const float b = static_cast<float>(Profile::kCoeffsB[0]) * (delay_ - y_[1]) + x_[1];
        x_ = { cEven, delay_ };
        y_ = { detail::FlushDenormFast(a), detail::FlushDenormFast(b) };
        delay_ = cOdd;
        return (a + b) * 0.5f;
    }

    void FlushTiny(double threshold = 1.0e-20) noexcept
    {
        const float limit = static_cast<float>(threshold);
        for (auto& sample : x_) sample = detail::FlushState(sample, limit);
        for (auto& sample : y_) sample = detail::FlushState(sample, limit);
        delay_ = detail::FlushState(delay_, limit);
    }

    bool HasNoSubnormalState() const noexcept
    {
        for (float sample : x_) if (math::IsSubnormal(sample)) return false;
        for (float sample : y_) if (math::IsSubnormal(sample)) return false;
        return !math::IsSubnormal(delay_);
    }

private:
    std::array<float, 2> x_ {}, y_ {};
    float delay_ = 0.0f;
};

// Expanded float allpass form with control-rate flushing. Each section's
// last output is the next section's last input, so N sections need N+1
// history cells. The extra delayed odd sample aligns the two branches.
class Hiir19Decimator2x
{
    using Profile = Hiir19Halfband2x<float>;

    template <std::size_t N>
    static float Cascade(float x, const double (&coefficients)[N], std::array<float, N + 1>& history) noexcept
    {
        float previous = history[0];
        history[0] = x;
        for (std::size_t i = 0; i < N; ++i)
        {
            const float a = static_cast<float>(coefficients[i]);
            const float y1 = history[i + 1];
            x = a * x + previous - a * y1;
            history[i + 1] = x;
            previous = y1;
        }
        return x;
    }

public:
    void Reset() noexcept { *this = {}; }

    float Decimate(float even, float odd) noexcept
    {
        const float a = Cascade(even, Profile::kCoeffsA, even_);
        const float b = Cascade(delay_, Profile::kCoeffsB, odd_);
        delay_ = odd;
        return (a + b) * 0.5f;
    }

    void FlushTiny(double threshold = 1.0e-20) noexcept
    {
        const float limit = static_cast<float>(threshold);
        for (auto& sample : even_) sample = detail::FlushState(sample, limit);
        for (auto& sample : odd_) sample = detail::FlushState(sample, limit);
        delay_ = detail::FlushState(delay_, limit);
    }

    bool HasNoSubnormalState() const noexcept
    {
        for (float sample : even_) if (math::IsSubnormal(sample)) return false;
        for (float sample : odd_) if (math::IsSubnormal(sample)) return false;
        return !math::IsSubnormal(delay_);
    }

private:
    std::array<float, 6> even_ {};
    std::array<float, 5> odd_ {};
    float delay_ = 0.0f;
};

// Multi-stage 2^n -> 1 IIR polyphase decimator (n = 1..MaxStages, up to 16x).
// Stage 0 outputs to host rate so KeepStages() preserves shared stage state on
// downward rate changes without disturbing the remaining history.
template <typename Sample = float, int MaxStages = 4, typename Stage = Fast2Halfband2x<Sample>>
class PolyphaseDecimator
{
    static_assert(MaxStages >= 1 && MaxStages <= 8, "PolyphaseDecimator MaxStages out of range");

public:
    static constexpr int kMaxStages = MaxStages;

    void Reset() noexcept
    {
        for (auto& st : stages_)
            st.Reset();
    }

    void KeepStages(int count) noexcept
    {
        const int clamped = math::Clamp(count, 0, MaxStages);
        for (int s = clamped; s < MaxStages; ++s)
            stages_[static_cast<std::size_t>(s)].Reset();
    }

    // Decimates `2^stages` consecutive samples in `in` in-place, returning the decimated sample.
    Sample Process(Sample* in, int stages) noexcept
    {
        const int active = math::Clamp(stages, 0, MaxStages);
        if (active <= 0)
            return in[0];
        for (int s = active - 1, n = (1 << active); s >= 0; --s, n /= 2)
        {
            const int half = n / 2;
            auto& st = stages_[static_cast<std::size_t>(s)];
            for (int k = 0; k < half; ++k)
                in[k] = st.Decimate(in[2 * k], in[2 * k + 1]);
        }
        return in[0];
    }

    void FlushTiny(double threshold = 1.0e-20) noexcept
    {
        for (auto& st : stages_)
            st.FlushTiny(threshold);
    }

private:
    std::array<Stage, MaxStages> stages_ {};
};

// Sample-rate-adaptive 1x / 2x / 4x polyphase IIR oversampler for nonlinear per-sample loops.
template <typename Sample = double, typename Stage = Elliptic12Halfband2x<Sample>>
struct AdaptivePolyphaseOversampler
{
    Stage stage1 {};
    Stage stage2 {};
    int factor = 2;

    void Prepare(double hostFs, bool highQuality) noexcept
    {
        stage1.Reset();
        stage2.Reset();
        if (highQuality)
        {
            if (hostFs <= 50000.0)
                factor = 4;
            else if (hostFs <= 100000.0)
                factor = 2;
            else
                factor = 1;
        }
        else
        {
            factor = (hostFs <= 60000.0) ? 2 : 1;
        }
    }

    void Reset() noexcept
    {
        stage1.Reset();
        stage2.Reset();
    }

    void FlushTiny(double threshold = 1.0e-20) noexcept
    {
        stage1.FlushTiny(threshold);
        stage2.FlushTiny(threshold);
    }

    double InternalSampleRate(double hostFs) const noexcept
    {
        return hostFs * static_cast<double>(factor);
    }

    // Host samples: the low-frequency group delay, rounded (with the default
    // Elliptic12 stages, 5.50 at 2x and 8.25 at 4x, flat to 1 kHz). An IIR
    // half-band's delay rises toward the band edge: at 44.1 kHz 7.1 / 10.0 at
    // 10 kHz, 16.0 / 19.4 at 18 kHz and 25.8 / 29.4 at 20 kHz (2x / 4x), so
    // a host compensating this figure aligns the low and middle bands only.
    // With another Stage, measure it.
    int LatencySamples() const noexcept
    {
        if (factor == 4) return 8;
        if (factor == 2) return 6;
        return 0;
    }

    template <typename SampleFn>
    Sample ProcessSample(Sample x, SampleFn&& fn) noexcept
    {
        if (factor <= 1)
            return fn(x);

        // fn may hold state, and C++ leaves the order of a call's arguments
        // to the compiler (GCC runs them right to left): each sample goes
        // through fn in its own statement, in time order.
        if (factor == 2)
        {
            Sample u0 {}, u1 {};
            stage1.Upsample(x, u0, u1);
            u0 = fn(u0);
            u1 = fn(u1);
            return stage1.Downsample(u0, u1);
        }

        Sample u0 {}, u1 {};
        stage1.Upsample(x, u0, u1);
        Sample q0 {}, q1 {}, q2 {}, q3 {};
        stage2.Upsample(u0, q0, q1);
        stage2.Upsample(u1, q2, q3);
        q0 = fn(q0);
        q1 = fn(q1);
        q2 = fn(q2);
        q3 = fn(q3);
        const Sample d0 = stage2.Downsample(q0, q1);
        const Sample d1 = stage2.Downsample(q2, q3);
        return stage1.Downsample(d0, d1);
    }
};

} // namespace protocodus::dsp::oversampling
