#pragma once

// Setup response of a string's dispersion and loss filters before fitting
// the line delay. Reuse the rotations at each point on the bend grid.
#include "ProtocodusDSP/Filters/StringDispersion.h"

#include <algorithm>
#include <array>
#include <cstddef>

namespace protocodus::dsp::filters {

// The denominator form unwraps N*omega + 2*arg(A). The transfer form
// takes the difference of the phases of the denominator and numerator,
// wrapped to [0, 2*pi) for each pair. Keep the chosen rounding convention
// through the delay fit, including at a change of integer tap.
enum class StringAllpassPhase { Denominator, Transfer };

class StringFilterResponse
{
public:
    explicit StringFilterResponse(double omega) noexcept
        : omega_(omega), z1_(math::ExpI(-omega)), z2_(z1_ * z1_)
    {}

    math::Complex Loss(const LossSectionDesign& section) const noexcept
    {
        return (section.gain + section.n1 * z1_ + section.n2 * z2_)
             / (1.0 + section.a1 * z1_ + section.a2 * z2_);
    }

    double Gain(const LossSectionDesign& constant, const LossSectionDesign& bending) const noexcept
    {
        return math::Abs(Loss(constant)) * math::Abs(Loss(bending));
    }

    // The identical first-order stages share one angle evaluation. Sum it
    // repeatedly so the order of the original cascade is preserved.
    template <StringAllpassPhase Phase, std::size_t N>
    double Lag(int stages, double coefficient, int count,
               const std::array<std::array<double, 2>, N>& pairs,
               const LossSectionDesign& constant, const LossSectionDesign& bending) const noexcept
    {
        double lag = 0.0;
        if (stages > 0)
        {
            double first;
            if constexpr (Phase == StringAllpassPhase::Denominator)
                first = omega_ + 2.0 * math::Arg(1.0 + coefficient * z1_);
            else
                first = detail::AllpassLagAt(coefficient, omega_, math::Conj(z1_));
            for (int i = 0; i < stages; ++i)
                lag += first;
        }
        const int active = std::min(count, static_cast<int>(N));
        if (active > 0)
        {
            if constexpr (Phase == StringAllpassPhase::Denominator)
            {
                // Use the double-angle rotation here. The loss response
                // above uses the product z1*z1, which rounds differently.
                const auto second = math::ExpI(-2.0 * omega_);
                for (int i = 0; i < active; ++i)
                {
                    const auto& a = pairs[static_cast<std::size_t>(i)];
                    lag += 2.0 * omega_ + 2.0 * math::Arg(1.0 + a[0] * z1_ + a[1] * second);
                }
            }
            else
            {
                const SecondOrderAllpassBasis basis(omega_);
                for (int i = 0; i < active; ++i)
                {
                    const auto& a = pairs[static_cast<std::size_t>(i)];
                    lag += basis.Phase(a[0], a[1]);
                }
            }
        }
        lag -= math::Arg(Loss(constant));
        lag -= math::Arg(Loss(bending));
        return lag;
    }

private:
    double omega_;
    math::Complex z1_, z2_;
};

} // namespace protocodus::dsp::filters
