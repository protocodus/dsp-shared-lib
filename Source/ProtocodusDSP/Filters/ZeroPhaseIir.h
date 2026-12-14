#pragma once

// Zero-phase forward-backward IIR filtering (FiltFilt) for offline calibration
// and table-generation pipelines.
//
// Reference:
//   - F. Gustafsson, "Determining the Initial States in Forward-Backward
//     Filtering", IEEE Trans. Signal Processing, Vol. 44, No. 4, pp. 988-992,
//     April 1996.
//
// Applies odd-reflected (or even/constant/none) boundary padding together with
// exact steady-state DC initial conditions for transposed direct form II biquad
// cascades (Biquad / BiquadCoefficients / IirSosLayout). Produces exact zero
// phase distortion and squared magnitude response |H(e^{j omega})|^2 with
// minimal boundary transients, zero heap allocations, and in-place safety.
//
// Invariants:
//   - Header-only C++17, JUCE-free, zero <cmath>/<cstring>/<complex>/<vector>.
//   - Zero load-time globals, alignof <= 8, NaN/+-Inf sanitized.

#include "ProtocodusDSP/Filters/Biquad.h"
#include "ProtocodusDSP/Filters/IirDesign.h"
#include "ProtocodusDSP/Math/Builtins.h"

#include <array>
#include <cstddef>

namespace protocodus::dsp::filters {

enum class FiltFiltPadMode
{
    Odd,      // Antisymmetric reflection: 2*x[0] - x[k] (continuous value & slope)
    Even,     // Symmetric reflection: x[k]
    Constant, // Constant edge extension: x[0]
    None,     // Zero-length padding (steady-state DC initial conditions still applied)
};

struct FiltFiltOptions
{
    FiltFiltPadMode padMode = FiltFiltPadMode::Odd;
    // Number of boundary samples padded on each side (0 = auto 3*(2*numSections + 1),
    // clamped to length - 1 and workspace capacity).
    std::size_t padLength = 0u;
};

static_assert(alignof(FiltFiltOptions) <= 8,
              "FiltFiltOptions alignment must stay <= 8 bytes for Rack heap");

// Compute transposed direct form II steady-state initial state (z1, z2) for a
// unit step x[n] = 1, returning the section's DC gain H(1).
[[nodiscard]] inline double ComputeBiquadSteadyStateZi(const BiquadCoefficients& c,
                                                       double& z1Out,
                                                       double& z2Out) noexcept
{
    const double denom = detail::DenomSum(c.a1, c.a2); // 1 + a1 + a2
    if (!math::IsFinite(denom) || math::Abs(denom) <= 1.0e-15)
    {
        z1Out = 0.0;
        z2Out = 0.0;
        return 0.0;
    }
    const double num = detail::NumSum(c.b0, c.b1, c.b2);
    const double dcGain = num / denom;
    if (!math::IsFinite(dcGain))
    {
        z1Out = 0.0;
        z2Out = 0.0;
        return 0.0;
    }
    // In transposed DF-II: y = b0*x + z1, z1 = b1*x + z2 - a1*y, z2 = b2*x - a2*y.
    // For x = 1 and y = dcGain:
    z1Out = dcGain - c.b0;
    z2Out = c.b2 - c.a2 * dcGain;
    return dcGain;
}

namespace detail {

[[nodiscard]] inline bool ValidateBiquadCoefficients(const BiquadCoefficients& c) noexcept
{
    if (!math::IsFinite(c.b0) || !math::IsFinite(c.b1) || !math::IsFinite(c.b2)
        || !math::IsFinite(c.a1) || !math::IsFinite(c.a2))
        return false;
    if (c.a1 == 0.0 && c.a2 == 0.0)
        return true;
    return IsJuryStable(c.a1, c.a2);
}

[[nodiscard]] inline double SanitizeOfflineSample(double x) noexcept
{
    return math::IsFinite(x) ? x : 0.0;
}

template <typename Sample>
[[nodiscard]] inline double ReadSanitized(const Sample* data, std::size_t index) noexcept
{
    const double x = static_cast<double>(data[index]);
    return math::IsFinite(x) ? x : 0.0;
}

template <typename Sample>
[[nodiscard]] inline double EvaluateLeftPadSample(const Sample* in, std::size_t padLen,
                                                  std::size_t k,
                                                  FiltFiltPadMode mode) noexcept
{
    // k runs 0 .. padLen - 1, approaching in[0] from the left (offset = padLen - k).
    const double x0 = ReadSanitized(in, 0u);
    const double xRef = ReadSanitized(in, padLen - k);
    switch (mode)
    {
    case FiltFiltPadMode::Odd:
        return SanitizeOfflineSample(2.0 * x0 - xRef);
    case FiltFiltPadMode::Even:
        return xRef;
    case FiltFiltPadMode::Constant:
        return x0;
    case FiltFiltPadMode::None:
        break;
    }
    return x0;
}

template <typename Sample>
[[nodiscard]] inline double EvaluateRightPadSample(const Sample* in, std::size_t length,
                                                   std::size_t k,
                                                   FiltFiltPadMode mode) noexcept
{
    // k runs 0 .. padLen - 1, moving right past in[length - 1].
    const double xLast = ReadSanitized(in, length - 1u);
    const double xRef = ReadSanitized(in, length - 2u - k);
    switch (mode)
    {
    case FiltFiltPadMode::Odd:
        return SanitizeOfflineSample(2.0 * xLast - xRef);
    case FiltFiltPadMode::Even:
        return xRef;
    case FiltFiltPadMode::Constant:
        return xLast;
    case FiltFiltPadMode::None:
        break;
    }
    return xLast;
}

template <std::size_t MaxSections>
inline void PrimeCascadeSteadyState(std::array<Biquad, MaxSections>& stages,
                                    const std::array<double, MaxSections>& unitZ1,
                                    const std::array<double, MaxSections>& unitZ2,
                                    const std::array<double, MaxSections>& dcGain,
                                    std::size_t numSections,
                                    double edgeValue) noexcept
{
    double level = SanitizeOfflineSample(edgeValue);
    for (std::size_t s = 0; s < numSections; ++s)
    {
        stages[s].z1 = math::FlushDenormal(unitZ1[s] * level);
        stages[s].z2 = math::FlushDenormal(unitZ2[s] * level);
        level *= dcGain[s];
    }
}

template <std::size_t MaxSections>
[[nodiscard]] inline double StepCascade(std::array<Biquad, MaxSections>& stages,
                                        std::size_t numSections, double x) noexcept
{
    double y = x;
    for (std::size_t s = 0; s < numSections; ++s)
        y = stages[s].Process(y);
    return y;
}

template <std::size_t MaxSections, typename Sample>
inline bool ExecuteFiltFilt(const BiquadCoefficients* sections, std::size_t numSections,
                            const Sample* in, Sample* out, std::size_t length,
                            FiltFiltOptions options,
                            double* rightScratch, std::size_t rightScratchCap) noexcept
{
    static_assert(MaxSections >= 1u, "FiltFilt requires MaxSections >= 1");
    if (in == nullptr || out == nullptr || length == 0u)
        return false;
    if (numSections > MaxSections)
        return false;

    if (numSections == 0u)
    {
        for (std::size_t i = 0; i < length; ++i)
            out[i] = static_cast<Sample>(ReadSanitized(in, i));
        return true;
    }

    if (sections == nullptr)
        return false;

    std::array<Biquad, MaxSections> stages {};
    std::array<double, MaxSections> unitZ1 {};
    std::array<double, MaxSections> unitZ2 {};
    std::array<double, MaxSections> dcGain {};

    for (std::size_t s = 0; s < numSections; ++s)
    {
        if (!ValidateBiquadCoefficients(sections[s]))
            return false;
        stages[s] = sections[s].ToBiquad();
        dcGain[s] = ComputeBiquadSteadyStateZi(sections[s], unitZ1[s], unitZ2[s]);
    }

    const std::size_t defaultPad = 3u * (2u * numSections + 1u);
    std::size_t padLen = 0u;
    if (options.padMode != FiltFiltPadMode::None && length > 1u && rightScratch != nullptr && rightScratchCap > 0u)
    {
        const std::size_t requested = (options.padLength > 0u) ? options.padLength : defaultPad;
        const std::size_t maxBySignal = length - 1u;
        padLen = math::Min(requested, math::Min(maxBySignal, rightScratchCap));
    }

    // Save right-edge padded values BEFORE the forward pass writes to `out`
    // so in-place execution (`out == in`) never clobbers right reflection inputs.
    for (std::size_t k = 0; k < padLen; ++k)
        rightScratch[k] = EvaluateRightPadSample(in, length, k, options.padMode);

    // Forward pass: prime with left-edge steady-state DC condition, warm through
    // left pad, filter signal into out[], then continue through right pad.
    const double leftEdge = (padLen > 0u)
                                ? EvaluateLeftPadSample(in, padLen, 0u, options.padMode)
                                : ReadSanitized(in, 0u);
    PrimeCascadeSteadyState(stages, unitZ1, unitZ2, dcGain, numSections, leftEdge);

    for (std::size_t k = 0; k < padLen; ++k)
    {
        const double xPad = EvaluateLeftPadSample(in, padLen, k, options.padMode);
        (void)StepCascade(stages, numSections, xPad);
    }

    // Filter forward pass internally in double precision and store into out[]
    // (quantized to float when Sample == float), while keeping the forward-filtered
    // right-pad reflection in rightScratch[] in double precision.
    for (std::size_t n = 0; n < length; ++n)
    {
        const double y = StepCascade(stages, numSections, ReadSanitized(in, n));
        out[n] = static_cast<Sample>(y);
    }

    for (std::size_t k = 0; k < padLen; ++k)
        rightScratch[k] = StepCascade(stages, numSections, rightScratch[k]);

    // Backward pass: prime with rightmost forward-filtered value, warm backward
    // through rightScratch[padLen-1 .. 0], then filter out[length-1 .. 0] in reverse.
    const double rightEdge = (padLen > 0u) ? rightScratch[padLen - 1u] : ReadSanitized(out, length - 1u);
    PrimeCascadeSteadyState(stages, unitZ1, unitZ2, dcGain, numSections, rightEdge);

    for (std::size_t k = padLen; k > 0u; --k)
        (void)StepCascade(stages, numSections, rightScratch[k - 1u]);

    for (std::size_t n = length; n > 0u; --n)
    {
        const double y = StepCascade(stages, numSections, ReadSanitized(out, n - 1u));
        out[n - 1u] = static_cast<Sample>(math::FlushDenormal(y));
    }

    return true;
}

} // namespace detail

// Zero-phase forward-backward IIR filtering on a BiquadCoefficients array using
// a bounded stack workspace (3 * (2 * MaxSections + 1) doubles, zero heap allocs).
// Safe for in-place execution (`out == in`).
template <std::size_t MaxSections = kIirMaxSections, typename Sample = double>
inline bool FiltFilt(const BiquadCoefficients* sections, std::size_t numSections,
                     const Sample* in, Sample* out, std::size_t length,
                     FiltFiltOptions options = {}) noexcept
{
    static_assert(std::is_same_v<Sample, float> || std::is_same_v<Sample, double>,
                  "FiltFilt supports float or double buffers");
    constexpr std::size_t kWorkspacePad = 3u * (2u * MaxSections + 1u);
    std::array<double, kWorkspacePad> scratch {};
    return detail::ExecuteFiltFilt<MaxSections>(
        sections, numSections, in, out, length, options, scratch.data(), scratch.size());
}

// Overload accepting caller-provided scratch storage for custom pad lengths
// larger than the default 3 * (2 * MaxSections + 1).
template <std::size_t MaxSections = kIirMaxSections, typename Sample = double>
inline bool FiltFilt(const BiquadCoefficients* sections, std::size_t numSections,
                     const Sample* in, Sample* out, std::size_t length,
                     double* scratch, std::size_t scratchCapacity,
                     FiltFiltOptions options = {}) noexcept
{
    static_assert(std::is_same_v<Sample, float> || std::is_same_v<Sample, double>,
                  "FiltFilt supports float or double buffers");
    return detail::ExecuteFiltFilt<MaxSections>(
        sections, numSections, in, out, length, options, scratch, scratchCapacity);
}

// Overload accepting an array of Biquad sections (ignores section delay state).
template <std::size_t MaxSections = kIirMaxSections, typename Sample = double>
inline bool FiltFilt(const Biquad* sections, std::size_t numSections,
                     const Sample* in, Sample* out, std::size_t length,
                     FiltFiltOptions options = {}) noexcept
{
    if (numSections > MaxSections)
        return false;
    if (numSections > 0u && sections == nullptr)
        return false;
    std::array<BiquadCoefficients, MaxSections> coeffs {};
    for (std::size_t s = 0; s < numSections; ++s)
        coeffs[s] = BiquadCoefficients::FromBiquad(sections[s]);
    return FiltFilt<MaxSections>(coeffs.data(), numSections, in, out, length, options);
}

// Overload accepting an IirSosLayout directly from Filters/IirDesign.h.
template <std::size_t MaxSections = kIirMaxSections, typename Sample = double>
inline bool FiltFilt(const IirSosLayout<MaxSections>& layout,
                     const Sample* in, Sample* out, std::size_t length,
                     FiltFiltOptions options = {}) noexcept
{
    if (!layout.valid)
        return false;
    return FiltFilt<MaxSections>(layout.sections.data(), layout.numSections, in, out, length, options);
}

} // namespace protocodus::dsp::filters
