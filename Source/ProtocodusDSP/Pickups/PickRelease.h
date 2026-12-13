#pragma once

// A pick leaves a folded triangular displacement and a velocity pulse.
// Smooth both with the same Gaussian, then measure their circular slope
// energies on the grid used by the instrument's release model.

#include "ProtocodusDSP/Pickups/GaussianAperture.h"

#include <algorithm>
#include <cstddef>
#include <limits>

namespace protocodus::dsp::pickups {

class PickRelease
{
public:
    struct Wave
    {
        float displacement, velocity;
    };

    struct Energies
    {
        double displacement = 0.0, velocity = 0.0, cross = 0.0;
        bool retained = false;
    };

    // Position and width are fractions of the round trip. A harmonic
    // touch projects both components onto multiples of the selected mode.
    PickRelease(float position, float aperture, int modes = 1) noexcept
        : sigma_(math::IsFinite(aperture) ? std::max<double>(aperture, 1.0e-9) : 1.0e-9),
          stepWidth_(sigma_ * math::kSqrt2), modes_(std::max(modes, 1))
    {
        SetApex(position);
    }

    // A reference grid can place the same physical kink at a different
    // fraction of its rounded length. Keep the two mirrored corners in sync.
    void SetApex(float position) noexcept
    {
        position_ = math::IsFinite(position) ? std::clamp(position, 0.01f, 0.95f) : 0.5f;
        a_ = 0.5 * position_;
        b_ = 1.0 - a_;
        slope_ = 1.0 / (static_cast<double>(position_) * (1.0 - position_));
    }

    float Position() const noexcept { return position_; }

    // Erfc includes the saturated tails on every supported target.
    static double Step(double argument) noexcept
    {
        return 0.5 * math::Erfc(argument);
    }

    // One-based samples. Advance half the apex phase before folding.
    Wave At(int grid, int sample) const noexcept
    {
        if (grid <= 0 || sample <= 0 || sample > grid)
            return {};
        return Sample(grid, sample);
    }

    // Save the waves for the write pass if both histories fit. Otherwise
    // return exactly the same energies and leave both histories alone.
    template <class History>
    Energies EnergiesOn(int grid, History& displacement, History& velocity) const noexcept
    {
        Energies energies;
        if (grid <= 0 || grid == std::numeric_limits<int>::max())
            return energies;
        energies.retained = static_cast<std::size_t>(grid) <= displacement.size()
                         && static_cast<std::size_t>(grid) <= velocity.size();
        const Wave last = Sample(grid, grid);
        Wave previous = last;
        for (int sample = 1; sample <= grid; ++sample)
        {
            const Wave current = sample == grid ? last : Sample(grid, sample);
            if (energies.retained)
            {
                const auto index = static_cast<std::size_t>(sample - 1);
                displacement[index] = current.displacement;
                velocity[index] = current.velocity;
            }
            // Difference the stored float waves before widening the steps.
            const double d = current.displacement - previous.displacement;
            const double v = current.velocity - previous.velocity;
            energies.displacement += d * d;
            energies.velocity += v * v;
            energies.cross += d * v;
            previous = current;
        }
        return energies;
    }

    // Slip changes the rest line only. Use its double-precision steps for
    // these two terms and retain the velocity energy from EnergiesOn.
    template <class LineAt, class VelocityAt>
    static Energies SlippedOn(int grid, const LineAt& lineAt, const VelocityAt& velocityAt) noexcept
    {
        Energies energies;
        if (grid <= 0 || grid == std::numeric_limits<int>::max())
            return energies;
        double previousLine = lineAt(grid);
        float previousVelocity = velocityAt(grid);
        for (int sample = 1; sample <= grid; ++sample)
        {
            const double line = lineAt(sample);
            const float velocity = velocityAt(sample);
            const double d = line - previousLine;
            const double v = velocity - previousVelocity;
            energies.displacement += d * d;
            energies.cross += d * v;
            previousLine = line;
            previousVelocity = velocity;
        }
        return energies;
    }

private:
    struct Components
    {
        double displacement, velocity;
    };

    double Corner(double offset) const noexcept
    {
        const double wrapped = offset - math::Floor(offset + 0.5);
        // All other images are at least half a period away. For a narrow
        // contact that is beyond the lookup table's ten-sigma cutoff.
        if (sigma_ <= 0.03125)
            return sigma_ * GaussianUnitCorner(math::Abs(wrapped) / sigma_);
        double sum = 0.0;
        for (int i = -2; i <= 2; ++i)
        {
            // Round each scaled corner before accumulating the image sum.
            const double value = sigma_ * GaussianUnitCorner(math::Abs(wrapped + i) / sigma_);
            sum += value;
        }
        return sum;
    }

    double Pulse(double left, double right) const noexcept
    {
        const auto image = [&](double i)
        {
            return Step(-(left + i) / stepWidth_) - Step(-(right + i) / stepWidth_);
        };
        double sum = 0.0;
        if (sigma_ <= 0.025)
        {
            // Erfc saturates at +28 and -6. In sigma units these are
            // inside +40 and -9. At +/-2 both edges saturate together,
            // as do the +/-1 images unless the pulse crosses a grid end.
            if (left - 1.0 >= -40.0 * sigma_)
                sum += image(-1.0);
            sum += image(0.0);
            if (right + 1.0 <= 9.0 * sigma_)
                sum += image(1.0);
        }
        else
            for (int i = -2; i <= 2; ++i)
                sum += image(i);
        return sum;
    }

    Components Smoothed(double phase) const noexcept
    {
        const double wrapped = phase - math::Floor(phase);
        const double fraction = wrapped < 0.5 ? 2.0 * wrapped : 2.0 * (1.0 - wrapped);
        const double triangle = fraction < position_ ? fraction / position_
                                                     : (1.0 - fraction) / (1.0 - position_);
        const double wave = (wrapped < 0.5 ? -0.5 : 0.5) * triangle;
        return {wave + slope_ * (Corner(phase - a_) - Corner(phase - b_)),
                Pulse(wrapped - a_, wrapped - b_)};
    }

    Wave Sample(int grid, int sample) const noexcept
    {
        const float phase = static_cast<float>(sample - 1) / static_cast<float>(grid)
                          - 0.5f * position_;
        auto sum = Smoothed(phase);
        if (modes_ > 1)
        {
            for (int i = 1; i < modes_; ++i)
            {
                const auto next = Smoothed(static_cast<double>(phase) + static_cast<double>(i) / modes_);
                sum.displacement += next.displacement;
                sum.velocity += next.velocity;
            }
            sum.displacement /= modes_;
            sum.velocity /= modes_;
        }
        return {static_cast<float>(sum.displacement), static_cast<float>(sum.velocity)};
    }

    double sigma_, stepWidth_, a_, b_, slope_;
    int modes_;
    float position_;
};

} // namespace protocodus::dsp::pickups
