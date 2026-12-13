#pragma once

// Quasi-steady flow q through an opening with a linear load b and a
// Bernoulli loss a:  pressure = b*q + a*q*abs(q).  An implicit inertance
// adds M/dt to b and (M/dt)*previousFlow to the driving pressure.
#include "ProtocodusDSP/Math/Simd.h"

namespace protocodus::dsp::filters {

class OrificeFlow
{
public:
    // SI units. The caller handles a closed valve before evaluating the
    // area-dependent losses. Area and discharge coefficient must be positive.
    static double Resistance(double area, double density, double discharge) noexcept
    {
        return 0.5 * density / (discharge * discharge * area * area);
    }

    // Varying opening, nonnegative pressure, a >= 0 and b > 0. Rationalize
    // the positive root to retain weak flow even at very large impedance.
    static double Magnitude(double pressure, double a, double b) noexcept
    {
        return 2.0 * pressure / (b + Root(pressure, 4.0 * a, b));
    }

    // Cache both products when the valve stays put over multiple substeps.
    // Use a >= 0 and b > 0 as above. The default represents a closed
    // opening. Cache its flag too, avoiding another FP comparison per step.
    OrificeFlow() = default;
    OrificeFlow(double a, double b) noexcept : fourA_(4.0 * a), b_(b), b2_(b * b), open_(b > 0.0) {}

    bool IsOpen() const noexcept { return open_; }

    double Signed(double pressure) const noexcept
    {
        if (!IsOpen())
            return 0.0;
        const double magnitude = math::Abs(pressure);
        const double flow = 2.0 * magnitude / (b_ + math::Sqrt(b2_ + fourA_ * magnitude));
        return Orient(pressure, flow);
    }

    // Normalized port given conductance k = 1/sqrt(a) and wave impedance z.
    // Scaling the equation by k^2 avoids division at closure. Keep the
    // direct root used by tuned pipe loops, including its rounding near zero.
    template <class T>
    static T Loaded(T pressure, T k, T z) noexcept
    {
        const T k2 = k * k;
        const T load = k2 * z;
        const T flow = 0.5f * (Root(math::Abs(pressure), 4.0f * k2, load) - load);
        return Orient(pressure, flow);
    }

private:
    template <class T>
    static T Root(T pressure, T fourFactor, T linear) noexcept
    {
        return math::Sqrt(linear * linear + fourFactor * pressure);
    }

    template <class T>
    static T Orient(T pressure, T flow) noexcept
    {
        return pressure < 0.0f ? -flow : flow;
    }

    static math::Float4 Orient(math::Float4 pressure, math::Float4 flow) noexcept
    {
        return math::Select(pressure < math::Float4::Splat(0.0f), -flow, flow);
    }

    double fourA_ = 0.0, b_ = 0.0, b2_ = 0.0;
    bool open_ = false;
};

} // namespace protocodus::dsp::filters
