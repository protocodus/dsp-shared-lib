#pragma once

// A finite-width pluck on a periodic string. Position and Gaussian
// standard deviation are both in fractions of a round trip.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Pickups/GaussianApertureData.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <type_traits>

namespace protocodus::dsp::pickups {

// Cubic Hermite interpolation of q(z) = phi(z) - z Phi(-z) for z >= 0.
// The table generator bounds the absolute error by 6.20e-11. The
// remaining tail at ten standard deviations is below 7.48e-25.
inline double GaussianUnitCorner(double z) noexcept
{
    if (!(z >= 0.0 && z < 10.0))
        return 0.0;
    const double scaled = z * 64.0;
    const auto index = static_cast<std::size_t>(scaled);
    const double t = scaled - static_cast<double>(index);
    const auto& a = detail::kGaussianCorner[index];
    const auto& b = detail::kGaussianCorner[index + 1];
    const double da = a[1] / 64.0;
    const double db = b[1] / 64.0;
    const double difference = b[0] - a[0];
    return a[0] + t * (da + t * (3.0 * difference - 2.0 * da - db
        + t * (-2.0 * difference + da + db)));
}

class GaussianPluck
{
public:
    GaussianPluck(float position, float aperture) noexcept
        : localPosition(position), sigma(aperture)
    {
        if (!(position > 0.0f && position < 1.0f && aperture >= 0.0f))
            return;
        cornerScale = 1.0 / (localPosition * (1.0 - localPosition));
        constexpr double epsilon = std::numeric_limits<double>::epsilon();
        // Bound all non-DC Fourier coefficients by their first Gaussian
        // attenuation times the sum of the bare triangle's 1/n^2 envelope.
        uniform = math::Exp(-2.0 * math::kPi * math::kPi * sigma * sigma)
                * cornerScale / 6.0 <= epsilon;
    }

    bool Uniform() const noexcept { return uniform; }

    // The caller has cleared the ring and set its write index to zero.
    // Only the most recent length samples change. A uniform or invalid
    // profile leaves the cleared history alone.
    template <class History>
    void Write(History& delay, int length, float height, int modes = 1) const noexcept
    {
        if (uniform || length <= 0 || static_cast<std::size_t>(length) > delay.size()
            || length > std::numeric_limits<int>::max() / 2)
            return;
        const auto triangleAt = [this] (double phase)
        {
            return phase < localPosition
                ? phase / localPosition
                : (1.0 - phase) / (1.0 - localPosition);
        };
        // At R >= 1 standard deviations the omitted image tails contribute
        // at most 4*sigma*(1+sigma)*phi(R)*cornerScale. A point contact
        // needs no correction, including at the apex.
        constexpr double epsilon = std::numeric_limits<double>::epsilon();
        const double bound = 4.0 * sigma * (1.0 + sigma) * cornerScale;
        const double radius = bound > epsilon
            ? sigma * math::Sqrt(-2.0 * math::Log(epsilon / bound)) : 0.0;
        const double inverseSigma = sigma > 0.0 ? 1.0 / sigma : 0.0;
        const auto periodicCorner = [&] (double phase)
        {
            double sum = 0.0;
            const int first = static_cast<int>(math::Ceil(phase - radius));
            const int last = static_cast<int>(math::Floor(phase + radius));
            for (int image = first; image <= last; ++image)
            {
                const double distance = math::Abs(phase - image);
                sum += sigma * GaussianUnitCorner(distance * inverseSigma);
            }
            return sum;
        };
        const auto nearestCorner = [&] (double phase)
        {
            // The caller's phase is in (-1,1). With radius < 1/2, at most
            // the nearest periodic image contributes to the existing sum.
            const double absolute = math::Abs(phase);
            const double distance = std::min(absolute, 1.0 - absolute);
            return distance <= radius
                ? sigma * GaussianUnitCorner(distance * inverseSigma) : 0.0;
        };
        // A touch at node n passes the multiples of n with unit gain.
        // Project by averaging the n cyclic shifts before subtracting DC.
        const auto initialise = [&] (const auto& cornerAt)
        {
            const auto smoothedTriangleAt = [&] (double wrapped)
            {
                return static_cast<float>(triangleAt(wrapped) + cornerScale
                    * (cornerAt(wrapped) - cornerAt(wrapped - localPosition)));
            };
            const auto releasedAt = [&] (float phase)
            {
                // Ordinary pluck phases already lie in [0,1), so neither
                // triangle nor kernel requires another floor operation.
                if (modes <= 1)
                    return smoothedTriangleAt(phase);
                float sum = 0.0f;
                for (int shift = 0; shift < modes; ++shift)
                {
                    const float shifted = phase + static_cast<float>(shift)
                                                  / static_cast<float>(modes);
                    sum += smoothedTriangleAt(static_cast<double>(shifted)
                                              - math::Floor(shifted));
                }
                return sum / static_cast<float>(modes);
            };
            const float endpoint = releasedAt(0.0f);
            // Subtracting a constant changes only DC. Keep the signed wave:
            // rectification would introduce corners absent from the contact.
            const auto fillRange = [&] (auto smoothedTag, int first, int last)
            {
                constexpr bool smoothed = decltype(smoothedTag)::value;
                for (int sample = first; sample < last; ++sample)
                {
                    const float phase = static_cast<float>(sample)
                                      / static_cast<float>(length);
                    const float released = smoothed ? releasedAt(phase)
                        : static_cast<float>(triangleAt(phase));
                    const float triangle = released - endpoint;
                    delay[delay.size() - 1 - static_cast<std::size_t>(sample)] = height * triangle;
                }
            };
            if (modes == 1 && radius < 0.5)
            {
                // Away from the three corner images, the bounded kernel is
                // exactly zero and the original triangle is unchanged. Pad
                // each sample interval to cover float phase-rounding at its
                // edges. cornerAt retains the exact original radius check.
                const auto firstAt = [&] (double phase)
                {
                    return std::clamp(static_cast<int>(math::Floor(phase * length)) - 1,
                                      0, length);
                };
                const auto lastAt = [&] (double phase)
                {
                    return std::clamp(static_cast<int>(math::Ceil(phase * length)) + 2,
                                      0, length);
                };
                const std::array<std::array<int, 2>, 3> supports {{
                    { 0, lastAt(radius) },
                    { firstAt(localPosition - radius), lastAt(localPosition + radius) },
                    { firstAt(1.0 - radius), length }
                }};
                int filled = 0;
                for (const auto& support : supports)
                {
                    if (support[0] > filled)
                        fillRange(std::false_type {}, filled, support[0]);
                    filled = std::max(filled, support[0]);
                    if (support[1] > filled)
                        fillRange(std::true_type {}, filled, support[1]);
                    filled = std::max(filled, support[1]);
                }
            }
            else
                fillRange(std::true_type {}, 0, length);
        };
        // Specialize outside the sample loop. Broad contacts retain every
        // periodic image selected by the same analytic tail bound.
        if (radius < 0.5)
            initialise(nearestCorner);
        else
            initialise(periodicCorner);
    }

private:
    double localPosition, sigma;
    double cornerScale = 0.0;
    bool uniform = true;
};

} // namespace protocodus::dsp::pickups
