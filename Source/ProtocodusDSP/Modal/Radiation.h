#pragma once

// Setup and observation of stereo soundboxes driven by force and moment.
// Use the same pole and residue records as the audio-rate bank.
#include "ProtocodusDSP/Math/Complex.h"
#include "ProtocodusDSP/Math/RandomBits.h"
#include "ProtocodusDSP/Math/Simd.h"
#include "ProtocodusDSP/Modal/ForceMomentBank.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <type_traits>

namespace protocodus::dsp::modal {

namespace detail {

// Smith division for a unit numerator and a finite, nonzero denominator.
// Select the larger component once. This keeps both sides of a resonance
// on the same instruction path without squaring a small denominator.
inline math::Complex PoleReciprocal(math::Complex z) noexcept
{
    const bool real = math::Abs(z.Real()) >= math::Abs(z.Imag());
    const double major = real ? z.Real() : z.Imag();
    const double minor = real ? z.Imag() : z.Real();
    const double ratio = minor / major;
    const double divisor = major + minor * ratio;
    return {(real ? 1.0 : ratio + 0.0) / divisor, (real ? 0.0 - ratio : -1.0) / divisor};
}

} // namespace detail

// Add a real-input pole pair. The first two channels are the left and
// right force responses, the optional second pair their moment responses.
// The caller selects the modes, including any static term with pole zero.
template <std::size_t Channels>
#if defined(__clang__) || defined(__GNUC__)
__attribute__((always_inline)) inline
#elif defined(_MSC_VER)
__forceinline
#else
inline
#endif
void AccumulateRadiation(const ForceMomentMode& mode, math::Complex inverseZ,
                         std::array<math::Complex, Channels>& response) noexcept
{
    static_assert(Channels == 2 || Channels == 4);
    const math::Complex pole(mode.poleReal, mode.poleImaginary);
    const auto direct = detail::PoleReciprocal(1.0 - pole * inverseZ);
    const auto mirror = detail::PoleReciprocal(1.0 - math::Conj(pole) * inverseZ);
#if defined(PROTOCODUSDSP_VECTOR_LANES)
    if constexpr (Channels == 4)
    {
        // Keep the left and right channels in lockstep. Each lane uses the
        // scalar complex product's expression order and the same two poles.
        const auto stereo = [&](std::size_t channel, math::Double2 x, math::Double2 y) noexcept
        {
            const auto re = (x.v * direct.Real() - y.v * direct.Imag())
                          + (x.v * mirror.Real() - (-y.v) * mirror.Imag());
            const auto im = (x.v * direct.Imag() + y.v * direct.Real())
                          + (x.v * mirror.Imag() + (-y.v) * mirror.Real());
            response[channel] += math::Complex(re[0], im[0]);
            response[channel + 1] += math::Complex(re[1], im[1]);
        };
        stereo(0, math::Double2::Of(mode.leftReal, mode.rightReal),
               math::Double2::Of(mode.leftImaginary, mode.rightImaginary));
        stereo(2, math::Double2::Of(mode.leftMomentReal, mode.rightMomentReal),
               math::Double2::Of(mode.leftMomentImaginary, mode.rightMomentImaginary));
        return;
    }
#endif
    const auto pair = [&](math::Complex residue) noexcept {
        return residue * direct + math::Conj(residue) * mirror;
    };
    response[0] += pair({mode.leftReal, mode.leftImaginary});
    response[1] += pair({mode.rightReal, mode.rightImaginary});
    if constexpr (Channels == 4)
    {
        response[2] += pair({mode.leftMomentReal, mode.leftMomentImaginary});
        response[3] += pair({mode.rightMomentReal, mode.rightMomentImaginary});
    }
}

// Continue the fitted spectrum with one mode per sixteenth octave at
// unit overlap, up to 18 kHz or 0.45 fs. Estimate the four power densities
// from the summed response over the highest measured octave, preserving
// interference between the poles. The reference prefix can exclude a
// second measured bank placed between it and the continuation.
//
// Fill exactly the requested spare slots (bounded by capacity), padding
// unused ones with silence. Return the next free slot. The caller supplies
// the level law (frequency, top) and selects the precision of the pole
// angle and random phase separately to match the original measurement.
template <class Angle, class Phase, std::size_t Capacity, class Level>
int ContinueRadiation(std::array<ForceMomentMode, Capacity>& modes, int referenceCount,
                      int first, int slots, float rate, Level levelAt) noexcept
{
    static_assert(std::is_same_v<Angle, float> || std::is_same_v<Angle, double>);
    static_assert(std::is_same_v<Phase, float> || std::is_same_v<Phase, double>);
    static_assert(Capacity <= std::numeric_limits<int>::max());
    constexpr int capacity = static_cast<int>(Capacity);
    first = std::clamp(first, 0, capacity);
    const int end = first + std::clamp(slots, 0, capacity - first);
    referenceCount = std::clamp(referenceCount, 0, first);
    for (int i = first; i < end; ++i)
        modes[static_cast<std::size_t>(i)] = {};
    if (referenceCount < 8 || first == end || !(rate > 0.0f) || !math::IsFinite(rate))
        return end;

    constexpr float pi = static_cast<float>(math::kPi);
    constexpr float twoPi = 2.0f * pi;
    constexpr float referenceRate = 48000.0f;
    const float step = math::Exp2(1.0f / 16.0f);
    const float highest = std::min(18000.0f, 0.45f * rate);
    const auto frequencyOf = [rate](const ForceMomentMode& m) noexcept {
        return math::Atan2(m.poleImaginary, m.poleReal) * rate / twoPi;
    };
    float top = 0.0f;
    for (int i = 0; i < referenceCount; ++i)
    {
        const auto& m = modes[static_cast<std::size_t>(i)];
        if (m.poleImaginary != 0.0f)
            top = std::max(top, frequencyOf(m));
    }
    // Avoid the 96-point response sweep if the measured bank already
    // covers the target band, or its last octave is too sparse.
    if (!(top > 0.0f && top * step < highest))
        return end;
    int active = 0;
    for (int i = 0; i < referenceCount && active < 8; ++i)
    {
        const auto& m = modes[static_cast<std::size_t>(i)];
        if (m.poleImaginary != 0.0f && frequencyOf(m) >= 0.5f * top)
            ++active;
    }
    if (active < 8)
        return end;

    constexpr int points = 96;
    std::array<double, 4> density {};
    for (int point = 0; point < points; ++point)
    {
        const double frequency = 0.5 * top * (1.0 + (point + 0.5) / points);
        const auto inverseZ = math::Polar(1.0, -math::kTwoPi * frequency / rate);
        std::array<math::Complex, 4> response {};
        for (int i = 0; i < referenceCount; ++i)
        {
            const auto& m = modes[static_cast<std::size_t>(i)];
            if (m.poleImaginary != 0.0f)
                AccumulateRadiation(m, inverseZ, response);
        }
        for (std::size_t i = 0; i < density.size(); ++i)
            density[i] += math::Norm(response[i]) / points;
    }
    const double width = 0.5 * top;
    for (auto& d : density)
        d *= width / referenceRate;

    // Match the measured modes' zero-order hold at 48 kHz, including its
    // phase, so the two bands still overlap correctly at other rates.
    math::XorShift32Noise noise(0x9e3779b9u);
    const float q = 1.0f / (step - 1.0f);
    int slot = first;
    for (float f = top * step; f < highest && slot < end; f *= step)
    {
        const auto radius = [f, q](float at) noexcept { return math::Exp(-pi * f / (q * at)); };
        const auto poleAt = [f](float r, float at) noexcept {
            return math::Polar(static_cast<double>(r), static_cast<Angle>(twoPi) * f / at);
        };
        const float refRadius = radius(referenceRate);
        const auto refPole = poleAt(refRadius, referenceRate);
        const auto pole = rate == referenceRate ? refPole : poleAt(radius(rate), rate);
        const auto hold = [f](double at) noexcept {
            const double x = static_cast<double>(pi) * f / at;
            return math::Sin(x) / x;
        };
        const auto scale = rate == referenceRate ? math::Complex(1.0, 0.0)
            : (pole - 1.0) / (refPole - 1.0) * (hold(referenceRate) / hold(rate));
        const double spacing = f * (step - 1.0f / step) * 0.5;
        const double energy = 1.0 - static_cast<double>(refRadius) * refRadius;
        const double level = levelAt(f, top);
        const auto residue = [&](std::size_t i, float& re, float& im) noexcept {
            const double magnitude = level * math::Sqrt(density[i] / width * spacing * energy);
            const float phase = twoPi * static_cast<float>(noise.Unit());
            Phase s = 0, c = 1;
            math::SinCos(static_cast<Phase>(phase), s, c);
            const auto value = math::Complex(magnitude * c, magnitude * s) * scale;
            re = static_cast<float>(value.Real());
            im = static_cast<float>(value.Imag());
        };
        auto& m = modes[static_cast<std::size_t>(slot++)];
        m.poleReal = static_cast<float>(pole.Real());
        m.poleImaginary = static_cast<float>(pole.Imag());
        residue(0, m.leftReal, m.leftImaginary);
        residue(1, m.rightReal, m.rightImaginary);
        residue(2, m.leftMomentReal, m.leftMomentImaginary);
        residue(3, m.rightMomentReal, m.rightMomentImaginary);
    }
    return end;
}

} // namespace protocodus::dsp::modal
