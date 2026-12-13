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

    // Two outgoing waves each take F/(2Z). For the two slopes either
    // side of the pick, T/Z is the wave speed including any tension bend.
    // Distances are in metres, speed is in m/s and rate is in Hz.
    static double SlipPole(double rate, float waveSpeed, float displacement,
                           float distance, float length, float edgeRadius) noexcept
    {
        if (!(edgeRadius > 0.0f && length > 1.0e-3f))
            return 0.0;
        const float a = math::IsFinite(distance)
            ? std::max(1.0e-3f, std::min(0.999f * length, distance)) : 1.0e-3f;
        const float speed = 0.5f * waveSpeed * math::Abs(displacement)
            * (1.0f / a + 1.0f / (length - a));
        if (!(speed > 0.0f))
            return 0.0;
        const double samples = static_cast<double>(edgeRadius / speed) * rate;
        return samples > 1.0e-3 && math::IsFinite(samples) ? math::Exp(-1.0 / samples) : 0.0;
    }

    struct ReferenceGrid
    {
        int length = 0;
        float position = 0.0f;
        double pole = 0.0;
    };

    // Preserve the physical kink and time constant on the 48 kHz grid
    // used for the energy fit. Prefer a period tuned on that grid because
    // rounding a rescaled host period can shift the kink by one sample.
    ReferenceGrid ReferenceAt48k(double rate, int length, double slipPole, float delay,
                                 float tunedDelay, int capacity) const noexcept
    {
        if (!(rate > 0.0) || !math::IsFinite(rate) || length <= 0 || capacity < 8)
            return {};
        const double period = tunedDelay > 0.0f ? static_cast<double>(tunedDelay)
                                                : static_cast<double>(delay) * 48000.0 / rate;
        if (!math::IsFinite(period))
            return {};
        const int grid = static_cast<int>(std::clamp(math::Round(period), 8.0,
                                                     static_cast<double>(capacity)));
        const float apex = static_cast<float>(static_cast<double>(position_) * length
                                             * (48000.0 / rate) / grid);
        const double pole = slipPole > 0.0 ? math::Pow(slipPole, rate / 48000.0) : 0.0;
        return { grid, apex, pole };
    }

    enum class VelocityLaw { FollowCross, FixedPolarity, Kinetic };

    // Solve h^2 V + 2 h X = added without cancellation. FixedPolarity
    // keeps the magnitude through changes of sign in the sampled X.
    // Kinetic assigns all of the added energy to h^2 V alone.
    static double VelocityRatio(double added, double cross, double velocity,
                                VelocityLaw law) noexcept
    {
        if (!(added > 0.0 && velocity > 0.0))
            return 0.0;
        if (law == VelocityLaw::Kinetic)
            return math::Sqrt(added / velocity);
        const double magnitude = added
            / (math::Abs(cross) + math::Sqrt(cross * cross + added * velocity));
        return law == VelocityLaw::FollowCross && cross < 0.0 ? -magnitude : magnitude;
    }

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
        return Sample<true>(grid, sample);
    }

    // A continuous slip model can supply its own rest line. In that case
    // leave the displacement buffer alone and compute only the pulse.
    enum class RestLine { Folded, Supplied };

    // Save the requested waves for the write pass if the histories fit.
    // Otherwise measure the same energies and leave the histories alone.
    template <class History>
    Energies EnergiesOn(int grid, History& displacement, History& velocity,
                        RestLine line = RestLine::Folded) const noexcept
    {
        return line == RestLine::Folded ? Render<true, true>(grid, displacement, velocity)
                                        : Render<false, true>(grid, displacement, velocity);
    }

    // When the level is already solved on the reference grid, write the
    // host waves without a second reduction. A short buffer is untouched.
    template <class History>
    bool WriteOn(int grid, History& displacement, History& velocity,
                 RestLine line = RestLine::Folded) const noexcept
    {
        return line == RestLine::Folded ? Render<true, false>(grid, displacement, velocity).retained
                                        : Render<false, false>(grid, displacement, velocity).retained;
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

    // The shifted line is now in the retained reference buffer. Widen
    // before differencing and keep the original pulse energy.
    template <class History>
    static Energies SlippedOn(int grid, const History& displacement,
                              const History& velocity, double pulseEnergy) noexcept
    {
        if (grid <= 0 || static_cast<std::size_t>(grid) > displacement.size()
            || static_cast<std::size_t>(grid) > velocity.size())
            return {};
        auto result = SlippedOn(grid,
            [&](int i) { return static_cast<double>(displacement[static_cast<std::size_t>(i - 1)]); },
            [&](int i) { return velocity[static_cast<std::size_t>(i - 1)]; });
        result.velocity = pulseEnergy;
        result.retained = true;
        return result;
    }

private:
    template <bool Folded, bool Measure, class History>
    Energies Render(int grid, History& displacement, History& velocity) const noexcept
    {
        Energies energies;
        if (grid <= 0 || grid == std::numeric_limits<int>::max())
            return energies;
        energies.retained = (!Folded || static_cast<std::size_t>(grid) <= displacement.size())
                         && static_cast<std::size_t>(grid) <= velocity.size();
        if (!Measure && !energies.retained)
            return energies;
        const Wave last = Sample<Folded>(grid, grid);
        Wave previous = last;
        for (int sample = 1; sample <= grid; ++sample)
        {
            const Wave current = sample == grid ? last : Sample<Folded>(grid, sample);
            if (energies.retained)
            {
                const auto index = static_cast<std::size_t>(sample - 1);
                if constexpr (Folded)
                    displacement[index] = current.displacement;
                velocity[index] = current.velocity;
            }
            if constexpr (Measure)
            {
                // Difference the stored float waves before widening the steps.
                const double v = current.velocity - previous.velocity;
                energies.velocity += v * v;
                if constexpr (Folded)
                {
                    const double d = current.displacement - previous.displacement;
                    energies.displacement += d * d;
                    energies.cross += d * v;
                }
                previous = current;
            }
        }
        return energies;
    }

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

    template <bool Folded>
    Components Smoothed(double phase) const noexcept
    {
        const double wrapped = phase - math::Floor(phase);
        if constexpr (!Folded)
            return {0.0, Pulse(wrapped - a_, wrapped - b_)};
        const double fraction = wrapped < 0.5 ? 2.0 * wrapped : 2.0 * (1.0 - wrapped);
        const double triangle = fraction < position_ ? fraction / position_
                                                     : (1.0 - fraction) / (1.0 - position_);
        const double wave = (wrapped < 0.5 ? -0.5 : 0.5) * triangle;
        return {wave + slope_ * (Corner(phase - a_) - Corner(phase - b_)),
                Pulse(wrapped - a_, wrapped - b_)};
    }

    template <bool Folded>
    Wave Sample(int grid, int sample) const noexcept
    {
        const float phase = static_cast<float>(sample - 1) / static_cast<float>(grid)
                          - 0.5f * position_;
        auto sum = Smoothed<Folded>(phase);
        if (modes_ > 1)
        {
            for (int i = 1; i < modes_; ++i)
            {
                const auto next = Smoothed<Folded>(static_cast<double>(phase) + static_cast<double>(i) / modes_);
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
