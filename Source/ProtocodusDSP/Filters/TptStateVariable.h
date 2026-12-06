#pragma once

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"

#include <type_traits>

namespace protocodus::dsp::filters {

// Zavalishin's topology-preserving trapezoidal state-variable filter.
// T retains the caller's sample precision throughout the recurrence.
template <typename T>
struct TptSvfBands
{
    T band, low;
};

namespace detail {
struct DefaultTptProducts {};
} // namespace detail

// Sample may be a scalar or a SIMD sample. Coefficients may be shared by
// the lanes or supplied per lane. ic1 and ic2 are distinct state values.
// SIMD wrappers with an explicit multiply-add may pass their splatted two
// and addProduct(addend, a, b) to retain their contraction boundaries.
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
    ic1 = two * out.band - ic1;
    ic2 = two * out.low - ic2;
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
    ic1 = 2 * band - ic1;
    ic2 += 2 * increment;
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
        const T a1 = T(1) / (T(1) + g * (g + damping));
        const T a2 = g * a1;
        return { damping, a1, a2, g * a2 };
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
template <typename T>
struct TptSvfSection
{
    T a1 = T(0);
    T a2 = T(0);
    T a3 = T(0);
    T m0 = T(1);
    T m1 = T(0);
    T m2 = T(0);

    static TptSvfSection FromPrewarped(TptSvfMode mode, T g, T q, T amplitudeSqrt = T(1)) noexcept
    {
        return FromPrewarpedDouble(mode, static_cast<double>(g), static_cast<double>(q),
                                   static_cast<double>(amplitudeSqrt));
    }

    static TptSvfSection DesignFromAmplitude(TptSvfMode mode, double hertz, double q, double amplitudeSqrt,
                                             double sampleRate) noexcept
    {
        if (!(sampleRate > 0.0) || !math::IsFinite(sampleRate) || !(hertz > 0.0) || !math::IsFinite(hertz))
            return {};
        const double ratio = math::Clamp(hertz / sampleRate, 1.0e-6, 0.49);
        const double g = math::Tan(math::kPi * ratio);
        return FromPrewarpedDouble(mode, g, q, amplitudeSqrt);
    }

    static TptSvfSection Design(TptSvfMode mode, double hertz, double q, double decibels, double sampleRate) noexcept
    {
        const double a = math::IsFinite(decibels) ? math::DecibelsToGain(0.5 * math::Clamp(decibels, -120.0, 120.0)) : 1.0;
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

        return {
            static_cast<T>(ca1), static_cast<T>(ca2), static_cast<T>(ca3),
            static_cast<T>(cm0), static_cast<T>(cm1), static_cast<T>(cm2)
        };
    }
};

// Stateful multi-mode TPT SVF wrapper retaining integrator state across parameter sweeps.
template <typename T>
struct TptSvf
{
    TptSvfSection<T> coeffs {};
    T ic1 {};
    T ic2 {};

    void SetCoefficients(const TptSvfSection<T>& next) noexcept { coeffs = next; }

    void FlushDenormals() noexcept
    {
        ic1 = math::FlushDenormal(ic1);
        ic2 = math::FlushDenormal(ic2);
    }

    void Clear() noexcept
    {
        ic1 = T(0);
        ic2 = T(0);
    }

    T Process(T input) noexcept { return coeffs.Process(input, ic1, ic2); }
};

} // namespace protocodus::dsp::filters
