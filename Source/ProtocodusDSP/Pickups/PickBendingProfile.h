#pragma once

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"

namespace protocodus::dsp::pickups
{
// Static bending correction at a Gaussian pick contact. Woodhouse (Acta
// Acustica 90, 2004, §3.1) gives a pinned string's displacement relative
// to the flexible string at equal force as 1 / (1 + B n^2) for mode n.
// Corner returns width^2 times the corresponding screened Gaussian. The
// caller subtracts two mirrored corners with the pluck's own sign and scale.
class PickBendingProfile
{
public:
    // Both lengths are fractions of one round trip. sigma is the Gaussian
    // standard deviation and width = sqrt(B)/(2 pi). Zero bending and
    // invalid lengths give no correction. The one-period limit bounds the
    // image sum even for an invalid instrument setup.
    PickBendingProfile(double sigma, double width) noexcept
        : sigma_(sigma), width_(sigma > 0.0 && sigma <= 1.0 && width > 0.0 && width <= 1.0 ? width : 0.0),
          ratio_(width_ > 0.0 ? sigma / width_ : 0.0),
          reach_(width_ > 0.0 ? 40.0 * width_ + 12.0 * sigma : 0.0)
    {}

    double Corner(double phase) const noexcept
    {
        if (!(width_ > 0.0) || !math::IsFinite(phase))
            return 0.0;
        const double wrapped = phase - math::Floor(phase + 0.5);
        const double distance = math::Abs(wrapped);
        double sum = AtDistance(distance);
        // Beyond reach_ the normal-Laplace density is bounded by
        // (exp(-40) + P(|Z| > 12)) / (2 width) for a standard normal Z.
        for (int image = 1; image - distance < reach_; ++image)
            sum += AtDistance(image + wrapped) + AtDistance(image - wrapped);
        return sum;
    }

private:
    static double ScaledErfc(double x) noexcept
    {
        // Switch to the asymptotic expansion before exp(x^2) overflows.
        if (x < 26.0)
            return math::Exp(x * x) * math::Erfc(x);
        constexpr double inverseSqrtPi = 0.56418958354775628695;
        const double inverse = 1.0 / x;
        const double r = 0.5 * inverse * inverse;
        return inverseSqrtPi * inverse * (1.0 + r * (-1.0 + r * (3.0
            + r * (-15.0 + r * (105.0 + r * (-945.0 + 10395.0 * r))))));
    }

    double AtDistance(double distance) const noexcept
    {
        if (distance >= reach_)
            return 0.0;
        constexpr double inverseSqrtTwo = 0.70710678118654752440;
        const double t = distance / sigma_;
        const double left = (ratio_ - t) * inverseSqrtTwo;
        const double right = (ratio_ + t) * inverseSqrtTwo;
        // At t >= 37 the Gaussian is below 1e-297 and cannot affect the
        // rounded lower tail within reach_. Skip it before it goes subnormal.
        const double gaussian = t < 37.0 ? math::Exp(-0.5 * t * t) : 0.0;
        const double lower = left >= 0.0 ? gaussian * ScaledErfc(left)
            : math::Exp(ratio_ * (0.5 * ratio_ - t))
                * (left < -6.0 ? 2.0 : math::Erfc(left));
        return 0.25 * width_ * (lower + gaussian * ScaledErfc(right));
    }

    double sigma_, width_, ratio_, reach_;
};
} // namespace protocodus::dsp::pickups
