#pragma once

#include <type_traits>

namespace protocodus::dsp::filters {

// Zavalishin's topology-preserving state-variable filter in Simper's form.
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

} // namespace protocodus::dsp::filters
