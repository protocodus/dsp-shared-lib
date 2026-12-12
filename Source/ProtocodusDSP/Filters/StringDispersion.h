#pragma once

// Setup-time phase and tuning error for a dispersive string waveguide.
#include "ProtocodusDSP/Filters/StringLoss.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/Complex.h"
#include "ProtocodusDSP/Math/FastMath.h"

#include <array>
#include <cstddef>

namespace protocodus::dsp::filters {

namespace detail {

// Reuse the same unit-circle rotation for both the lag and its derivative.
inline double AllpassLagAt(double a, double omega, math::Complex rotation) noexcept
{
    return omega - 2.0 * math::Atan2(a * rotation.im, 1.0 + a * rotation.re);
}

inline double AllpassGroupDelayAt(double a, double cosine) noexcept
{
    return (1.0 - a * a) / (1.0 + 2.0 * a * cosine + a * a);
}

} // namespace detail

// Phase lag in radians and group delay in samples for (a + z^-1)/(1 + a z^-1).
inline double FirstOrderAllpassLag(double a, double omega) noexcept
{
    return detail::AllpassLagAt(a, omega, math::ExpI(omega));
}

inline double FirstOrderAllpassGroupDelay(double a, double omega) noexcept
{
    return detail::AllpassGroupDelayAt(a, math::Cos(omega));
}

// Tune a pure delay plus allpasses to omega1 (radians/sample). fit[0] is
// the coefficient of each of 'stages' first-order sections, followed by
// 'pairs' (radius, angle in radians) conjugate pole pairs. The caller picks
// the trial parameters, highest partial and minimum remaining delay in samples.
// On success cents[n - 2] holds the signed error for n = 2 through partials.
// Discard the trial on failure, including any partially written errors.
template <std::size_t Parameters, std::size_t Errors>
inline bool StringDispersionErrors(const std::array<double, Parameters>& fit,
                                   int stages, int pairs, double omega1, double inharmonicity,
                                   int partials, double minimumDelay,
                                   std::array<double, Errors>& cents) noexcept
{
    static_assert(Parameters >= 1, "The fit needs a first-order coefficient");
    constexpr std::size_t capacity = (Parameters - 1) / 2;
    constexpr double pi = math::kPi;
    if (stages < 0 || pairs < 0 || static_cast<std::size_t>(pairs) > capacity
        || partials < 2 || static_cast<std::size_t>(partials - 1) > Errors
        || !(omega1 > 0.0 && omega1 < pi && inharmonicity >= 0.0 && minimumDelay >= 0.0)
        || !(math::Abs(fit[0]) < 1.0))
        return false;

    // Poles are constant for the entire trial. Each lag evaluation also
    // shares one rotation among all the second-order sections.
    const auto count = static_cast<std::size_t>(pairs);
    std::array<math::Complex, capacity> poles {};
    for (std::size_t k = 0; k < count; ++k)
    {
        const double r = fit[1 + 2 * k], theta = fit[2 + 2 * k];
        if (!(r >= 0.0 && r < 1.0 && theta >= 0.0 && theta <= pi))
            return false;
        poles[k] = math::Polar(r, theta);
    }
    const auto lag = [&] (double omega, math::Complex rotation)
    {
        double total = stages * detail::AllpassLagAt(fit[0], omega, rotation);
        if (count > 0)
        {
            const math::Complex z1 = math::Conj(rotation);
            for (std::size_t k = 0; k < count; ++k)
            {
                const auto pole = poles[k];
                total += 2.0 * omega + 2.0 * (math::Arg(1.0 - pole * z1)
                                            + math::Arg(1.0 - math::Conj(pole) * z1));
            }
        }
        return total;
    };
    const auto groupDelay = [&] (double omega, math::Complex rotation)
    {
        double total = stages * detail::AllpassGroupDelayAt(fit[0], rotation.re);
        for (std::size_t k = 0; k < count; ++k)
        {
            const double r = fit[1 + 2 * k], theta = fit[2 + 2 * k];
            total += (1.0 - r * r) / (1.0 - 2.0 * r * math::Cos(omega - theta) + r * r)
                   + (1.0 - r * r) / (1.0 - 2.0 * r * math::Cos(omega + theta) + r * r);
        }
        return total;
    };

    const double delay = (2.0 * pi - lag(omega1, math::ExpI(omega1))) / omega1;
    if (!(delay >= minimumDelay) || !math::IsFinite(delay))
        return false;
    for (int n = 2; n <= partials; ++n)
    {
        const double target = omega1 * StretchedPartial(n, inharmonicity);
        if (!(target > 0.0 && target < pi))
            return false;
        // Solve for a round-trip lag of n cycles. The derivative of the
        // allpass lag is its group delay. Keep the four fixed Newton steps.
        double omega = target;
        for (int iteration = 0; iteration < 4; ++iteration)
        {
            const auto rotation = math::ExpI(omega);
            omega -= (omega * delay + lag(omega, rotation) - 2.0 * pi * n)
                   / (delay + groupDelay(omega, rotation));
        }
        // Keep large positive misses as penalties for the outer fit, even
        // when an intermediate trial puts a resonance above Nyquist.
        if (!(omega > 0.0) || !math::IsFinite(omega))
            return false;
        cents[static_cast<std::size_t>(n - 2)] = 1200.0 * math::Log2(omega / target);
    }
    return true;
}

} // namespace protocodus::dsp::filters
