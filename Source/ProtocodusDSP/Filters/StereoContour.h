#pragma once

// A fixed chain of stereo EQ sections for measured response curves. A fit
// may depend on the rounding of the normalized coefficients and on a float
// signal between stages even though every recurrence is double precision.

#include "ProtocodusDSP/Filters/Biquad.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace protocodus::dsp::filters {

using ContourCoefficients = std::array<double, 5>; // b0, b1, b2, a1, a2
inline constexpr ContourCoefficients kFlatContour { 1.0, 0.0, 0.0, 0.0, 0.0 };

// RBJ peak or shelf with A = 10^(dB/40). Retain the poles at unity gain.
// Fitted curves use the full angle and direct division by a0 throughout.
// Prefer Design for general EQ where this rounding is not part of the fit.
inline ContourCoefficients DesignContour(Shape shape, double hertz, double q,
                                         double amplitudeSqrt, double sampleRate) noexcept
{
    const double a = amplitudeSqrt;
    if (!(sampleRate > 0.0 && hertz > 0.0 && q > 0.0 && a > 0.0)
        || !math::IsFinite(sampleRate) || !math::IsFinite(hertz)
        || !math::IsFinite(q) || !math::IsFinite(a))
        return kFlatContour;

    const double frequency = math::Min(hertz, 0.45 * sampleRate);
    const double omega = math::kTwoPi * frequency / sampleRate;
    if (!math::IsFinite(omega))
        return kFlatContour;
    double sine = 0.0, cosine = 1.0;
    math::SinCos(omega, sine, cosine);
    const double alpha = sine / (2.0 * q);
    ContourCoefficients c;
    if (shape == Shape::Peak)
    {
        const double a0 = 1.0 + alpha / a;
        c = { (1.0 + alpha * a) / a0,
              -2.0 * cosine / a0,
              (1.0 - alpha * a) / a0,
              -2.0 * cosine / a0,
              (1.0 - alpha / a) / a0 };
    }
    else if (shape == Shape::LowShelf || shape == Shape::HighShelf)
    {
        const double direction = shape == Shape::LowShelf ? 1.0 : -1.0;
        const double slope = 2.0 * math::Sqrt(a) * alpha;
        const double sum = a + 1.0;
        const double difference = a - 1.0;
        const double a0 = sum + direction * difference * cosine + slope;
        c = { a * (sum - direction * difference * cosine + slope) / a0,
              2.0 * a * (direction * difference - sum * cosine) / a0,
              a * (sum - direction * difference * cosine - slope) / a0,
              -2.0 * (direction * difference + sum * cosine) / a0,
              (sum + direction * difference * cosine - slope) / a0 };
    }
    else
        return kFlatContour;

    if (!math::IsFinite(c[0]) || !math::IsFinite(c[1]) || !math::IsFinite(c[2])
        || !detail::IsJuryStable(c[3], c[4]))
        return kFlatContour;
    return c;
}

template<int Sections>
struct StereoContour
{
    static_assert(Sections > 0 && Sections <= 256, "A section index must fit in a byte");
    static constexpr int sections = Sections;
    using State = std::array<double, 2>;

    std::array<ContourCoefficients, sections> coefficients {};
    std::array<State, sections> stateLeft {}, stateRight {};
    std::array<std::uint8_t, sections> active {};
    int activeCount { 0 };

    StereoContour() noexcept
    {
        coefficients.fill(kFlatContour);
    }

    // Clear just the histories. Coefficients and routing survive a reset.
    void Clear() noexcept
    {
        stateLeft.fill(State {});
        stateRight.fill(State {});
    }

    // Call once after writing the coefficients. Keep a section that has
    // just gone flat until it has emitted the tail stored in its two delays.
    void UpdateActiveSections() noexcept
    {
        activeCount = 0;
        for (std::size_t i = 0; i < coefficients.size(); ++i)
            if (coefficients[i] != kFlatContour || stateLeft[i] != State {} || stateRight[i] != State {})
                active[static_cast<std::size_t>(activeCount++)] = static_cast<std::uint8_t>(i);
    }

    bool IsQuiet() const noexcept
    {
        for (int i = 0; i < activeCount; ++i)
        {
            const auto slot = active[static_cast<std::size_t>(i)];
            if (stateLeft[slot] != State {} || stateRight[slot] != State {})
                return false;
        }
        return true;
    }

    void Process(float& left, float& right) noexcept
    {
        using math::Double2;
        Double2 signal = Double2::Of(left, right);
        for (int i = 0; i < activeCount; ++i)
        {
            const auto slot = active[static_cast<std::size_t>(i)];
            const auto& c = coefficients[slot];
            auto& sl = stateLeft[slot];
            auto& sr = stateRight[slot];
            BiquadPair section;
            section.SetBoth({ c[0], c[1], c[2], c[3], c[4] });
            section.z1 = Double2::Of(sl[0], sr[0]);
            section.z2 = Double2::Of(sl[1], sr[1]);
            const Double2 result = section.ProcessWithFloor(signal, 1.0e-30);
            sl = { section.z1[0], section.z2[0] };
            sr = { section.z1[1], section.z2[1] };
            signal = Double2::Of(static_cast<float>(result[0]), static_cast<float>(result[1]));
        }
        left = static_cast<float>(signal[0]);
        right = static_cast<float>(signal[1]);
    }
};

} // namespace protocodus::dsp::filters
