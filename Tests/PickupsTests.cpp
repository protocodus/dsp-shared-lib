// ProtocodusDSP.Pickups: magnetic sensitivity, motion and lookup bounds.

#include "Check.h"
#include "ProtocodusDSP/Pickups/MagneticPickup.h"

#include <cmath>
#include <limits>

namespace {

using protocodus::dsp::pickups::MagneticPickup;
static_assert(alignof(MagneticPickup) <= 8, "Rack heap alignment");
constexpr double referenceGap = 0.003175;
constexpr double step = 0.00005;

// Differentiate x / cbrt(r² + x²) at the two ends of the pole.
double Slope(double gap)
{
    const auto derivative = [](double x) {
        const double q = 0.00277 * 0.00277 + x * x;
        return (1.0 - (2.0 / 3.0) * x * x / q) / std::cbrt(q);
    };
    return derivative(gap + 0.01298) - derivative(gap);
}

void SensitivityAndBounds()
{
    MagneticPickup pickup;
    // Freeze displacement to probe sensitivity with unit velocity.
    pickup.Prepare(48000.0, referenceGap, step, 5.0, 0.0, 0.13f);
    const auto read = [&](float gapSteps) {
        float y = 0.0f, x = 0.0f;
        return pickup.Process(1.0f, 0.0f, gapSteps, 0.0f, 1.0f, y, x);
    };
    const double reference = Slope(referenceGap);
    for (int i = 0; i <= 256; ++i)
    {
        const double gap = i * step;
        CHECK(std::fabs(MagneticPickup::FluxSlope(gap) - Slope(gap)) < 1.0e-11);
        if (i < 256)
            CHECK(std::fabs(read(static_cast<float>(i)) - Slope(gap) / reference) < 3.0e-7);
    }

    // Eighth steps through 12 mm. The greatest absolute interpolation
    // error is about 0.000226 of reference sensitivity near the pole.
    for (int i = 1; i < 240 * 8; ++i)
    {
        const float gap = static_cast<float>(i) / 8.0f;
        CHECK(std::fabs(read(gap) - Slope(gap * step) / reference) < 0.00023);
    }
    CHECK(read(-1.0f) == read(0.0f));
    CHECK(read(std::numeric_limits<float>::quiet_NaN()) == read(0.0f));
    CHECK(read(std::numeric_limits<float>::infinity()) == read(255.999f));
    CHECK(std::fabs(read(256.0f) - Slope(255.999 * step) / reference) < 3.0e-8);
}

void InvalidPreparation()
{
    const auto silent = [](double rate, double spacing, double leak, float weight,
                           double reference = referenceGap, double scale = 0.55) {
        MagneticPickup pickup;
        pickup.Prepare(48000.0, referenceGap, step, 5.0, 0.55, 0.13f);
        pickup.Prepare(rate, reference, spacing, leak, scale, weight);
        float y = 0.5f, x = -0.25f;
        for (int i = 0; i < 10; ++i)
            CHECK(pickup.Process(0.25f, -0.5f, 60.0f, 0.0f, 1.0f, y, x, 0.75f) == 0.75f);
        CHECK(y == 0.25f && x == -0.5f);
    };
    for (double bad : {-1.0, 0.0, std::numeric_limits<double>::quiet_NaN()})
    {
        silent(bad, step, 5.0, 0.13f);
        silent(48000.0, bad, 5.0, 0.13f);
        silent(48000.0, step, bad, 0.13f);
        silent(48000.0, step, 5.0, 0.13f, bad);
    }
    silent(48000.0, step, 8000.0, 0.13f);
    silent(48000.0, step, 1.0e-6, 0.13f);
    silent(48000.0, step, 5.0, 0.13f, referenceGap, std::numeric_limits<double>::infinity());
    silent(48000.0, 1.0e155, 5.0, 0.13f);
    silent(48000.0, step, 5.0, std::numeric_limits<float>::infinity());
}

void TwoPlaneMotion()
{
    MagneticPickup pickup;
    constexpr double rate = 48000.0;
    constexpr float weight = 0.13f;
    pickup.Prepare(rate, referenceGap, step, 5.0, 0.55, weight);
    float y = 0.0f, x = 0.0f;
    const float first = pickup.Process(0.5f, -0.75f, 64.0f, 2.0f, 0.8f, y, x);
    CHECK(y == 0.5f && x == -0.75f);
    const double velocity = 0.5 - 0.75 * weight;
    const double gap = 66.0 * step - 0.55 * velocity / rate;
    CHECK(std::fabs(first - 0.8 * velocity * Slope(gap) / Slope(referenceGap)) < 2.0e-5);

    // Both displacement estimates leak in silence. The voltage follows
    // velocity, so stored displacement alone must produce no output.
    const double leak = 1.0 - 2.0 * 3.141592653589793 * 5.0 / rate;
    CHECK(pickup.Process(0.0f, 0.0f, 64.0f, 0.0f, 1.0f, y, x) == 0.0f);
    CHECK(std::fabs(y - 0.5 * leak) < 1.0e-7 && std::fabs(x + 0.75 * leak) < 1.0e-7);
    const float contact = pickup.Process(1.0f, 0.0f, 0.1f, 0.0f, 1.0f, y, x);
    CHECK(std::fabs(contact - Slope(0.0) / Slope(referenceGap)) < 3.0e-7);
}

} // namespace

int main()
{
    SensitivityAndBounds();
    TwoPlaneMotion();
    InvalidPreparation();
    return protocodus::dsp::testing::Finish("ProtocodusDSP.Pickups");
}
