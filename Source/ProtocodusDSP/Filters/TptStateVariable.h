#pragma once

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <type_traits>

namespace protocodus::dsp::filters {

// Zavalishin's topology-preserving trapezoidal state-variable filter.
// T retains the caller's sample precision throughout the recurrence,
// supporting scalar (float, double) and packed Double2 stereo lanes.
template <typename T>
struct TptSvfBands
{
    T band, low;
};

namespace detail {

struct DefaultTptProducts {};

} // namespace detail

// Sample may be a scalar or a SIMD sample (e.g. Double2, Float4). Coefficients
// may be shared by the lanes or supplied per lane. ic1 and ic2 are distinct
// state values. SIMD wrappers with an explicit multiply-add may pass their
// splatted two and addProduct(addend, a, b) to retain their contraction boundaries.
template <typename Sample, typename Coefficient, typename Two = int,
          typename AddProduct = detail::DefaultTptProducts>
inline TptSvfBands<Sample> TptSvfStep(Sample input, Coefficient a1, Coefficient a2,
                                       Coefficient a3, Sample& ic1, Sample& ic2,
                                       Two two = 2, AddProduct addProduct = {}) noexcept
{
    const Sample v3 = input - ic2;
    TptSvfBands<Sample> out;
    if constexpr (std::is_same<AddProduct, detail::DefaultTptProducts>::value)
    {
        out.band = a1 * ic1 + a2 * v3;
        out.low = ic2 + a2 * ic1 + a3 * v3;
    }
    else
    {
        out.band = addProduct(a1 * ic1, a2, v3);
        out.low = addProduct(ic2, a2, ic1) + a3 * v3;
    }
    if constexpr (std::is_same<Sample, math::Double2>::value && std::is_same<Two, int>::value)
    {
        const math::Double2 twoVec = math::Double2::Splat(static_cast<double>(two));
        ic1 = twoVec * out.band - ic1;
        ic2 = twoVec * out.low - ic2;
    }
    else
    {
        ic1 = two * out.band - ic1;
        ic2 = two * out.low - ic2;
    }
    return out;
}

// Band output with the second integrator advanced from its increment.
// This ordering preserves the detector banks' rounding in very narrow bands.
template <typename Sample, typename Coefficient>
inline Sample TptBandpassStep(Sample input, Coefficient a1, Coefficient a2,
                              Coefficient a3, Sample& ic1, Sample& ic2) noexcept
{
    const Sample v3 = input - ic2;
    const Sample band = a1 * ic1 + a2 * v3;
    const Sample increment = a2 * ic1 + a3 * v3;
    if constexpr (std::is_same<Sample, math::Double2>::value)
    {
        const math::Double2 twoVec = math::Double2::Splat(2.0);
        ic1 = twoVec * band - ic1;
        ic2 += twoVec * increment;
    }
    else
    {
        ic1 = 2 * band - ic1;
        ic2 += 2 * increment;
    }
    return band;
}

template <typename T>
struct TptSvfOutput
{
    T high {}, band {}, low {};

    // Restart at these outputs after an abrupt cutoff change. A section
    // whose cutoff glides can instead carry its integrator states forward.
    void RestoreIntegrators(T g, T& ic1, T& ic2) const noexcept
    {
        ic1 = band + g * high;
        ic2 = low + g * band;
    }
};

template <typename T>
struct TptSvfCoefficients
{
    T damping {}, a1 {}, a2 {}, a3 {};

    // g = tan(pi * cutoff / sampleRate), damping = 1/Q. The caller owns
    // cutoff clamping, prewarping and control-rate coefficient updates.
    static TptSvfCoefficients FromPrewarped(T g, T damping) noexcept
    {
        const T one = math::detail::Splat<T>(1.0);
        const T a1 = one / (one + g * (g + damping));
        const T a2 = g * a1;
        return { damping, a1, a2, g * a2 };
    }

    // Broadcast scalar prewarped parameters when T is a SIMD lane type (e.g. Double2).
    template <typename U = T, typename std::enable_if<std::is_same<U, math::Double2>::value, int>::type = 0>
    static TptSvfCoefficients FromPrewarped(double g, double damping) noexcept
    {
        return FromPrewarped(math::Double2::Splat(g), math::Double2::Splat(damping));
    }

    // Design directly from cutoffHz / sampleRate, clamping only to the upper
    // numerical stability bound (<= 0.49 * sampleRate). Non-positive or
    // non-finite cutoffHz/sampleRate returns a zeroed pass-through state;
    // callers should call Reset() on fallback after non-finite input.
    static TptSvfCoefficients FromFrequency(double cutoffHz, double damping, double sampleRate) noexcept
    {
        const double safeD = (math::IsFinite(damping) && damping > 0.0)
            ? math::Clamp(damping, 1.0e-3, 1.0e3)
            : 1.4142135623730951;
        if (!(sampleRate > 0.0) || !math::IsFinite(sampleRate)
            || !(cutoffHz > 0.0) || !math::IsFinite(cutoffHz))
        {
            return {
                math::detail::Splat<T>(safeD),
                math::detail::Splat<T>(0.0),
                math::detail::Splat<T>(0.0),
                math::detail::Splat<T>(0.0)
            };
        }
        const double ratio = math::Min(cutoffHz / sampleRate, 0.49);
        const double g = math::Tan(math::kPi * ratio);
        if constexpr (std::is_same<T, math::Double2>::value)
            return FromPrewarped(math::Double2::Splat(g), math::Double2::Splat(safeD));
        else
            return FromPrewarped(static_cast<T>(g), static_cast<T>(safeD));
    }

    // Per-lane Double2 design from independent cutoffHz and damping values.
    template <typename U = T, typename std::enable_if<std::is_same<U, math::Double2>::value, int>::type = 0>
    static TptSvfCoefficients FromFrequency(math::Double2 cutoffHz, math::Double2 damping,
                                            double sampleRate) noexcept
    {
        const auto c0 = TptSvfCoefficients<double>::FromFrequency(cutoffHz[0], damping[0], sampleRate);
        const auto c1 = TptSvfCoefficients<double>::FromFrequency(cutoffHz[1], damping[1], sampleRate);
        return {
            math::Double2::Of(c0.damping, c1.damping),
            math::Double2::Of(c0.a1, c1.a1),
            math::Double2::Of(c0.a2, c1.a2),
            math::Double2::Of(c0.a3, c1.a3)
        };
    }

    // Coefficients may be shared across channels. Each channel supplies its
    // own integrator states and its established policy for flushing tails.
    template <typename Flush>
    TptSvfOutput<T> Process(T input, T& ic1, T& ic2, Flush flush) const noexcept
    {
        const auto output = TptSvfStep(input, a1, a2, a3, ic1, ic2);
        ic1 = flush(ic1);
        ic2 = flush(ic2);
        return { input - damping * output.band - output.low, output.band, output.low };
    }
};

enum class TptSvfMode
{
    LowPass,
    BandPass,
    HighPass,
    Notch,
    AllPass,
    Peak,
    LowShelf,
    HighShelf
};

// Multi-mode trapezoidal state-variable filter coefficients and mixer weights.
// Coefficients are safe to update every sample without resetting integrator state.
// Supports float, double, and packed Double2 (with shared or per-lane parameters).
template <typename T>
struct TptSvfSection
{
    T a1 = math::detail::Splat<T>(0.0);
    T a2 = math::detail::Splat<T>(0.0);
    T a3 = math::detail::Splat<T>(0.0);
    T m0 = math::detail::Splat<T>(1.0);
    T m1 = math::detail::Splat<T>(0.0);
    T m2 = math::detail::Splat<T>(0.0);

    static TptSvfSection FromPrewarped(TptSvfMode mode, T g, T q,
                                       T amplitudeSqrt = math::detail::Splat<T>(1.0)) noexcept
    {
        if constexpr (std::is_same<T, math::Double2>::value)
        {
            if (math::IsFinite(g[0]) && g[0] > 0.0 && math::IsFinite(g[1]) && g[1] > 0.0)
                return FromPrewarpedDouble2(mode, g, q, amplitudeSqrt);
            const TptSvfSection<double> s0 = TptSvfSection<double>::FromPrewarped(
                mode, g[0], q[0], amplitudeSqrt[0]);
            const TptSvfSection<double> s1 = TptSvfSection<double>::FromPrewarped(
                mode, g[1], q[1], amplitudeSqrt[1]);
            return FromPair(s0, s1);
        }
        else
        {
            return FromPrewarpedDouble(mode, static_cast<double>(g), static_cast<double>(q),
                                       static_cast<double>(amplitudeSqrt));
        }
    }

    static TptSvfSection DesignFromAmplitude(TptSvfMode mode, double hertz, double q, double amplitudeSqrt,
                                             double sampleRate) noexcept
    {
        if (!(sampleRate > 0.0) || !math::IsFinite(sampleRate) || !(hertz > 0.0) || !math::IsFinite(hertz))
            return {};
        const double ratio = math::Clamp(hertz / sampleRate, 1.0e-6, 0.49);
        const double g = math::Tan(math::kPi * ratio);
        if constexpr (std::is_same<T, math::Double2>::value)
            return Broadcast(TptSvfSection<double>::FromPrewarped(mode, g, q, amplitudeSqrt));
        else
            return FromPrewarpedDouble(mode, g, q, amplitudeSqrt);
    }

    static TptSvfSection Design(TptSvfMode mode, double hertz, double q, double decibels, double sampleRate) noexcept
    {
        const double a = (ModeUsesAmplitude(mode) && math::IsFinite(decibels))
            ? math::DecibelsToGain(0.5 * math::Clamp(decibels, -120.0, 120.0))
            : 1.0;
        return DesignFromAmplitude(mode, hertz, q, a, sampleRate);
    }

    // Per-lane Double2 designs when left/right channels have independent frequency, Q, or gain.
    template <typename U = T, typename std::enable_if<std::is_same<U, math::Double2>::value, int>::type = 0>
    static TptSvfSection DesignFromAmplitude(TptSvfMode mode, math::Double2 hertz, math::Double2 q,
                                             math::Double2 amplitudeSqrt, double sampleRate) noexcept
    {
        if (sampleRate > 0.0 && math::IsFinite(sampleRate)
            && hertz[0] > 0.0 && math::IsFinite(hertz[0])
            && hertz[1] > 0.0 && math::IsFinite(hertz[1]))
        {
            const math::Double2 ratio = math::Clamp(hertz * (1.0 / sampleRate), 1.0e-6, 0.49);
            const math::Double2 g = math::Tan(math::kPi * ratio);
            return FromPrewarpedDouble2(mode, g, q, amplitudeSqrt);
        }
        return FromPair(
            TptSvfSection<double>::DesignFromAmplitude(mode, hertz[0], q[0], amplitudeSqrt[0], sampleRate),
            TptSvfSection<double>::DesignFromAmplitude(mode, hertz[1], q[1], amplitudeSqrt[1], sampleRate));
    }

    template <typename U = T, typename std::enable_if<std::is_same<U, math::Double2>::value, int>::type = 0>
    static TptSvfSection Design(TptSvfMode mode, math::Double2 hertz, math::Double2 q,
                                math::Double2 decibels, double sampleRate) noexcept
    {
        if (!ModeUsesAmplitude(mode))
            return DesignFromAmplitude(mode, hertz, q, math::Double2::Splat(1.0), sampleRate);
        const math::Double2 safeDb = math::Double2::Of(
            math::IsFinite(decibels[0]) ? math::Clamp(decibels[0], -120.0, 120.0) : 0.0,
            math::IsFinite(decibels[1]) ? math::Clamp(decibels[1], -120.0, 120.0) : 0.0);
        const math::Double2 a = math::DecibelsToGain(0.5 * safeDb);
        return DesignFromAmplitude(mode, hertz, q, a, sampleRate);
    }

    template <typename Flush>
    T Process(T input, T& ic1, T& ic2, Flush flush) const noexcept
    {
        const auto output = TptSvfStep(input, a1, a2, a3, ic1, ic2);
        ic1 = flush(ic1);
        ic2 = flush(ic2);
        return m0 * input + m1 * output.band + m2 * output.low;
    }

    T Process(T input, T& ic1, T& ic2) const noexcept
    {
        return Process(input, ic1, ic2, [](T s) noexcept { return math::FlushDenormal(s); });
    }

private:
    friend struct TptSvfSection<math::Double2>;

    static constexpr bool ModeUsesAmplitude(TptSvfMode mode) noexcept
    {
        return mode == TptSvfMode::Peak || mode == TptSvfMode::LowShelf || mode == TptSvfMode::HighShelf;
    }

    template <typename U = T, typename std::enable_if<std::is_same<U, math::Double2>::value, int>::type = 0>
    static TptSvfSection FromPrewarpedDouble2(TptSvfMode mode, math::Double2 gRaw,
                                              math::Double2 qRaw, math::Double2 aRaw) noexcept
    {
        const math::Double2 one = math::Double2::Splat(1.0);
        const math::Double2 zero = math::Double2::Splat(0.0);
        const math::Double2 gSafe = math::Clamp(gRaw, 1.0e-6, 1.0e3);
        const math::Double2 qSafe = math::Double2::Of(
            math::IsFinite(qRaw[0]) && qRaw[0] > 0.0 ? math::Clamp(qRaw[0], 1.0e-3, 1.0e3) : 0.7071067811865476,
            math::IsFinite(qRaw[1]) && qRaw[1] > 0.0 ? math::Clamp(qRaw[1], 1.0e-3, 1.0e3) : 0.7071067811865476);
        math::Double2 k = one / qSafe;
        math::Double2 gd = gSafe;
        math::Double2 cm0 = one;
        math::Double2 cm1 = zero;
        math::Double2 cm2 = zero;

        switch (mode)
        {
            case TptSvfMode::LowPass:
                cm0 = zero;
                cm2 = one;
                break;
            case TptSvfMode::BandPass:
                cm0 = zero;
                cm1 = k;
                break;
            case TptSvfMode::HighPass:
                cm1 = -k;
                cm2 = math::Double2::Splat(-1.0);
                break;
            case TptSvfMode::Notch:
                cm1 = -k;
                break;
            case TptSvfMode::AllPass:
                cm1 = -2.0 * k;
                break;
            case TptSvfMode::Peak:
            {
                const math::Double2 aSafe = math::Double2::Of(
                    math::IsFinite(aRaw[0]) && aRaw[0] > 0.0 ? math::Clamp(aRaw[0], 1.0e-4, 1.0e4) : 1.0,
                    math::IsFinite(aRaw[1]) && aRaw[1] > 0.0 ? math::Clamp(aRaw[1], 1.0e-4, 1.0e4) : 1.0);
                k = one / (qSafe * aSafe);
                cm1 = k * (aSafe * aSafe - one);
                break;
            }
            case TptSvfMode::LowShelf:
            {
                const math::Double2 aSafe = math::Double2::Of(
                    math::IsFinite(aRaw[0]) && aRaw[0] > 0.0 ? math::Clamp(aRaw[0], 1.0e-4, 1.0e4) : 1.0,
                    math::IsFinite(aRaw[1]) && aRaw[1] > 0.0 ? math::Clamp(aRaw[1], 1.0e-4, 1.0e4) : 1.0);
                gd = gSafe / math::Sqrt(aSafe);
                cm1 = k * (aSafe - one);
                cm2 = aSafe * aSafe - one;
                break;
            }
            case TptSvfMode::HighShelf:
            {
                const math::Double2 aSafe = math::Double2::Of(
                    math::IsFinite(aRaw[0]) && aRaw[0] > 0.0 ? math::Clamp(aRaw[0], 1.0e-4, 1.0e4) : 1.0,
                    math::IsFinite(aRaw[1]) && aRaw[1] > 0.0 ? math::Clamp(aRaw[1], 1.0e-4, 1.0e4) : 1.0);
                gd = gSafe * math::Sqrt(aSafe);
                cm0 = aSafe * aSafe;
                cm1 = k * aSafe * (one - aSafe);
                cm2 = one - cm0;
                break;
            }
        }

        const math::Double2 ca1 = one / math::MulAdd(one, gd, gd + k);
        const math::Double2 ca2 = gd * ca1;
        const math::Double2 ca3 = gd * ca2;
        return { ca1, ca2, ca3, cm0, cm1, cm2 };
    }

    static TptSvfSection Broadcast(const TptSvfSection<double>& s) noexcept
    {
        return {
            math::detail::Splat<T>(s.a1), math::detail::Splat<T>(s.a2), math::detail::Splat<T>(s.a3),
            math::detail::Splat<T>(s.m0), math::detail::Splat<T>(s.m1), math::detail::Splat<T>(s.m2)
        };
    }

    static TptSvfSection FromPair(const TptSvfSection<double>& s0, const TptSvfSection<double>& s1) noexcept
    {
        if constexpr (std::is_same<T, math::Double2>::value)
        {
            return {
                math::Double2::Of(s0.a1, s1.a1),
                math::Double2::Of(s0.a2, s1.a2),
                math::Double2::Of(s0.a3, s1.a3),
                math::Double2::Of(s0.m0, s1.m0),
                math::Double2::Of(s0.m1, s1.m1),
                math::Double2::Of(s0.m2, s1.m2)
            };
        }
        else
        {
            return Broadcast(s0);
        }
    }

    static TptSvfSection FromPrewarpedDouble(TptSvfMode mode, double gRaw, double qRaw, double aRaw) noexcept
    {
        if (!math::IsFinite(gRaw) || !(gRaw > 0.0))
            return {};
        const double gSafe = math::Clamp(gRaw, 1.0e-6, 1.0e3);
        const double qSafe = math::IsFinite(qRaw) && qRaw > 0.0 ? math::Clamp(qRaw, 1.0e-3, 1.0e3) : 0.7071067811865476;
        const double aSafe = math::IsFinite(aRaw) && aRaw > 0.0 ? math::Clamp(aRaw, 1.0e-4, 1.0e4) : 1.0;

        double k = 1.0 / qSafe;
        double gd = gSafe;
        double cm0 = 1.0;
        double cm1 = 0.0;
        double cm2 = 0.0;

        switch (mode)
        {
            case TptSvfMode::LowPass:
                cm0 = 0.0;
                cm1 = 0.0;
                cm2 = 1.0;
                break;
            case TptSvfMode::BandPass:
                cm0 = 0.0;
                cm1 = k;
                cm2 = 0.0;
                break;
            case TptSvfMode::HighPass:
                cm0 = 1.0;
                cm1 = -k;
                cm2 = -1.0;
                break;
            case TptSvfMode::Notch:
                cm0 = 1.0;
                cm1 = -k;
                cm2 = 0.0;
                break;
            case TptSvfMode::AllPass:
                cm0 = 1.0;
                cm1 = -2.0 * k;
                cm2 = 0.0;
                break;
            case TptSvfMode::Peak:
                k = 1.0 / (qSafe * aSafe);
                cm0 = 1.0;
                cm1 = k * (aSafe * aSafe - 1.0);
                cm2 = 0.0;
                break;
            case TptSvfMode::LowShelf:
                gd = gSafe / math::Sqrt(aSafe);
                cm0 = 1.0;
                cm1 = k * (aSafe - 1.0);
                cm2 = aSafe * aSafe - 1.0;
                break;
            case TptSvfMode::HighShelf:
                gd = gSafe * math::Sqrt(aSafe);
                cm0 = aSafe * aSafe;
                cm1 = k * aSafe * (1.0 - aSafe);
                cm2 = 1.0 - aSafe * aSafe;
                break;
        }

        const double ca1 = 1.0 / (1.0 + gd * (gd + k));
        const double ca2 = gd * ca1;
        const double ca3 = gd * ca2;

        if constexpr (sizeof(T) <= 4)
        {
            float a1f = static_cast<float>(ca1);
            const float a2f = static_cast<float>(ca2);
            float a3f = static_cast<float>(ca3);
            auto det = [](float a1v, float a2v, float a3v) noexcept {
                const double d1 = 2.0 * static_cast<double>(a1v) - 1.0;
                const double d2 = 1.0 - 2.0 * static_cast<double>(a3v);
                const double off = 2.0 * static_cast<double>(a2v);
                return d1 * d2 + off * off;
            };
            for (int step = 0; step < 4 && !(det(a1f, a2f, a3f) < 1.0); ++step)
            {
                if (a1f >= a3f && a1f > 0.0f)
                    a1f = math::FloatFromBits(math::BitsOf(a1f) - 1u);
                else if (a3f > 0.0f)
                    a3f = math::FloatFromBits(math::BitsOf(a3f) - 1u);
            }
            return {
                static_cast<T>(a1f), static_cast<T>(a2f), static_cast<T>(a3f),
                static_cast<T>(cm0), static_cast<T>(cm1), static_cast<T>(cm2)
            };
        }

        if constexpr (std::is_same<T, math::Double2>::value)
        {
            return {
                math::Double2::Splat(ca1), math::Double2::Splat(ca2), math::Double2::Splat(ca3),
                math::Double2::Splat(cm0), math::Double2::Splat(cm1), math::Double2::Splat(cm2)
            };
        }
        else
        {
            return {
                static_cast<T>(ca1), static_cast<T>(ca2), static_cast<T>(ca3),
                static_cast<T>(cm0), static_cast<T>(cm1), static_cast<T>(cm2)
            };
        }
    }
};

// Stateful multi-mode TPT SVF wrapper retaining integrator state across parameter sweeps.
template <typename T>
struct TptSvf
{
    TptSvfSection<T> coeffs {};
    T ic1 = math::detail::Splat<T>(0.0);
    T ic2 = math::detail::Splat<T>(0.0);

    void SetCoefficients(const TptSvfSection<T>& next) noexcept { coeffs = next; }

    void FlushDenormals() noexcept
    {
        ic1 = math::FlushDenormal(ic1);
        ic2 = math::FlushDenormal(ic2);
    }

    void Clear() noexcept
    {
        ic1 = math::detail::Splat<T>(0.0);
        ic2 = math::detail::Splat<T>(0.0);
    }

    T Process(T input) noexcept { return coeffs.Process(input, ic1, ic2); }
};

// Dependency-breaking folded form of TptSvfSection: y = g*x + p*ic1 + r*ic2
// where g = m0 + m1*a2 + m2*a3, p = m1*a1 + m2*a2, r = m0 + m2 - g.
// Note: float reassociation differs slightly at deep notch cancellations and when
// modulating (g, p, r) independently of (a1, a2, a3).
template <typename T>
struct TptSvfFoldedSection
{
    static T Splat(double v) noexcept { return math::detail::Splat<T>(v); }

    T a1 = Splat(0.0);
    T a2 = Splat(0.0);
    T a3 = Splat(0.0);
    T g = Splat(1.0);
    T p = Splat(0.0);
    T r = Splat(0.0);

    static TptSvfFoldedSection FromScalarSection(const TptSvfSection<double>& s) noexcept
    {
        const double fg = s.m0 + s.m1 * s.a2 + s.m2 * s.a3;
        const double fp = s.m1 * s.a1 + s.m2 * s.a2;
        const double fr = s.m0 + s.m2 - fg;
        return { Splat(s.a1), Splat(s.a2), Splat(s.a3), Splat(fg), Splat(fp), Splat(fr) };
    }

    static TptSvfFoldedSection Design(TptSvfMode mode, double hertz, double q, double decibels,
                                       double sampleRate) noexcept
    {
        return FromScalarSection(TptSvfSection<double>::Design(mode, hertz, q, decibels, sampleRate));
    }

    template <typename U = T, typename std::enable_if<std::is_same<U, math::Double2>::value, int>::type = 0>
    static TptSvfFoldedSection FromPair(const TptSvfSection<double>& s0,
                                         const TptSvfSection<double>& s1) noexcept
    {
        const auto f0 = TptSvfFoldedSection<double>::FromScalarSection(s0);
        const auto f1 = TptSvfFoldedSection<double>::FromScalarSection(s1);
        return {
            math::Double2::Of(f0.a1, f1.a1), math::Double2::Of(f0.a2, f1.a2), math::Double2::Of(f0.a3, f1.a3),
            math::Double2::Of(f0.g, f1.g), math::Double2::Of(f0.p, f1.p), math::Double2::Of(f0.r, f1.r)
        };
    }

    template <typename U = T, typename std::enable_if<std::is_same<U, math::Float4>::value, int>::type = 0>
    static TptSvfFoldedSection FromQuad(const TptSvfSection<double>& s0, const TptSvfSection<double>& s1,
                                         const TptSvfSection<double>& s2, const TptSvfSection<double>& s3) noexcept
    {
        const auto f0 = TptSvfFoldedSection<float>::FromScalarSection(s0);
        const auto f1 = TptSvfFoldedSection<float>::FromScalarSection(s1);
        const auto f2 = TptSvfFoldedSection<float>::FromScalarSection(s2);
        const auto f3 = TptSvfFoldedSection<float>::FromScalarSection(s3);
        return {
            math::Float4::Of(f0.a1, f1.a1, f2.a1, f3.a1),
            math::Float4::Of(f0.a2, f1.a2, f2.a2, f3.a2),
            math::Float4::Of(f0.a3, f1.a3, f2.a3, f3.a3),
            math::Float4::Of(f0.g, f1.g, f2.g, f3.g),
            math::Float4::Of(f0.p, f1.p, f2.p, f3.p),
            math::Float4::Of(f0.r, f1.r, f2.r, f3.r)
        };
    }

    template <typename Flush>
    T Process(T input, T& ic1, T& ic2, Flush flush) const noexcept
    {
        if constexpr (std::is_same<T, math::Double2>::value || std::is_same<T, math::Float4>::value)
        {
            const T y = math::MulAdd(math::MulAdd(p * ic1, g, input), r, ic2);
            const T v3 = input - ic2;
            const T band = math::MulAdd(a2 * v3, a1, ic1);
            const T increment = math::MulAdd(a3 * v3, a2, ic1);
            const T two = Splat(2.0);
            ic1 = flush(two * band - ic1);
            ic2 = flush(math::MulAdd(ic2, two, increment));
            return y;
        }
        else
        {
            const T y = g * input + p * ic1 + r * ic2;
            const T v3 = input - ic2;
            const T band = a1 * ic1 + a2 * v3;
            const T increment = a2 * ic1 + a3 * v3;
            ic1 = flush(static_cast<T>(2) * band - ic1);
            ic2 = flush(ic2 + static_cast<T>(2) * increment);
            return y;
        }
    }

    T Process(T input, T& ic1, T& ic2) const noexcept
    {
        return Process(input, ic1, ic2, [](T s) noexcept { return math::FlushDenormal(s); });
    }
};

using TptSvfFoldedQuad = TptSvfFoldedSection<math::Float4>;

} // namespace protocodus::dsp::filters
