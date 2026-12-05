// ProtocodusDSP.Filters: the cookbook's designs against the properties of
// their analog prototypes, which the prewarped bilinear transform keeps
// exactly at the design frequency, and Process against the transfer
// function its coefficients give.

#include "Check.h"

#include "ProtocodusDSP/Filters/Biquad.h"
#include "ProtocodusDSP/Filters/TptStateVariable.h"

#include <cmath>
#include <complex>
#include <cstdio>

using namespace protocodus::dsp;
using filters::Biquad;
using filters::Shape;

namespace {

constexpr double kRate = 48000.0;
constexpr double kPi = 3.14159265358979323846;

std::complex<double> Response(const Biquad& f, double hertz)
{
    const std::complex<double> z1 = std::polar(1.0, -2.0 * kPi * hertz / kRate), z2 = z1 * z1;
    return (f.b0 + f.b1 * z1 + f.b2 * z2) / (1.0 + f.a1 * z1 + f.a2 * z2);
}

double Gain(const Biquad& f, double hertz) { return std::abs(Response(f, hertz)); }

// Low- and high-pass: |H| = Q at the corner, 1 in the passband's limit, 0
// in the stopband's. Peak: its gain at the centre, 1 at DC and Nyquist.
// Shelf: 1 at DC, its gain at Nyquist and half its decibels at the corner.
// Band-pass: 1 at the centre, 0 at DC and Nyquist.
void DesignsKeepTheirPrototypes()
{
    double worst = 0.0;
    const auto off = [&](double got, double want) { worst = std::fmax(worst, std::fabs(got - want)); };
    for (double hertz : {31.0, 440.0, 5000.0, 15000.0})
        for (double q : {0.3, 0.7071067811865476, 2.5})
        {
            const Biquad low = filters::Design(Shape::LowPass, hertz, q, 0.0, kRate);
            off(Gain(low, hertz), q);
            off(Gain(low, 0.0), 1.0);
            off(Gain(low, kRate / 2.0), 0.0);
            const Biquad high = filters::Design(Shape::HighPass, hertz, q, 0.0, kRate);
            off(Gain(high, hertz), q);
            off(Gain(high, 0.0), 0.0);
            off(Gain(high, kRate / 2.0), 1.0);
            const Biquad band = filters::Design(Shape::BandPass, hertz, q, 0.0, kRate);
            off(Gain(band, hertz), 1.0);
            off(Gain(band, 0.0), 0.0);
            off(Gain(band, kRate / 2.0), 0.0);
            for (double decibels : {-9.0, 3.0, 12.0})
            {
                const double full = std::pow(10.0, decibels / 20.0);
                const Biquad peak = filters::Design(Shape::Peak, hertz, q, decibels, kRate);
                off(Gain(peak, hertz), full);
                off(Gain(peak, 0.0), 1.0);
                off(Gain(peak, kRate / 2.0), 1.0);
                const Biquad shelf = filters::Design(Shape::HighShelf, hertz, q, decibels, kRate);
                off(Gain(shelf, 0.0), 1.0);
                off(Gain(shelf, kRate / 2.0), full);
                off(Gain(shelf, hertz), std::sqrt(full));
            }
        }
    // A corner above 0.45 of the rate is designed there.
    const Biquad clamped = filters::Design(Shape::LowPass, 30000.0, 0.7, 0.0, kRate);
    const Biquad at = filters::Design(Shape::LowPass, 0.45 * kRate, 0.7, 0.0, kRate);
    const bool same = clamped.b0 == at.b0 && clamped.a1 == at.a1 && clamped.a2 == at.a2;
    std::printf("Cookbook designs: worst %.3g off their prototypes' gains; a corner past 0.45 of the rate %s\n", worst,
                same ? "is designed there" : "is not clamped");
    CHECK(worst < 1.0e-9);
    CHECK(same);
}

// A sine through Process, once it has settled, against |H| and arg H.
void ProcessFollowsItsTransferFunction()
{
    double worst = 0.0;
    for (Shape shape : {Shape::LowPass, Shape::HighPass, Shape::Peak, Shape::HighShelf, Shape::BandPass})
        for (double hertz : {100.0, 1000.0, 9000.0})
        {
            Biquad f = filters::Design(shape, 2000.0, 1.3, 6.0, kRate);
            const int settle = 48000, length = 4800; // whole periods of each tone
            std::complex<double> sum = 0.0;
            for (int n = 0; n < settle + length; ++n)
            {
                const double phase = 2.0 * kPi * hertz * n / kRate;
                const double y = f.Process(std::sin(phase));
                if (n >= settle)
                    sum += y * std::polar(1.0, -phase);
            }
            const std::complex<double> got = sum * (2.0 / length) * std::complex<double>(0.0, 1.0);
            worst = std::fmax(worst, std::abs(got - Response(f, hertz)));
        }
    std::printf("Biquad::Process: worst %.3g off its transfer function on settled sines\n", worst);
    CHECK(worst < 1.0e-9);
}

void BiquadPairMatchesScalarAndFlushesDenormals()
{
    const Biquad f0 = filters::Design(Shape::LowPass, 1200.0, 0.8, 0.0, kRate);
    const Biquad f1 = filters::Design(Shape::HighShelf, 4500.0, 0.7, -6.0, kRate);
    Biquad s0 = f0, s1 = f1;
    filters::BiquadPair pair;
    pair.Set(0, f0);
    pair.Set(1, f1);
    double worst = 0.0;
    for (int n = 0; n < 4096; ++n)
    {
        const double x0 = n < 512 ? std::sin(2.0 * kPi * 330.0 * n / kRate) : 0.0;
        const double x1 = n < 512 ? std::cos(2.0 * kPi * 1700.0 * n / kRate) : 0.0;
        const auto y = pair.Process(math::Double2::Of(x0, x1));
        worst = std::fmax(worst, std::fabs(y[0] - s0.Process(x0)));
        worst = std::fmax(worst, std::fabs(y[1] - s1.Process(x1)));
    }
    // FMA pairing between scalar and Double2 can differ by 1 ULP in z2,
    // accumulating ~1e-15 over 512 samples of resonant feedback (-290 dB).
    CHECK(worst < 1.0e-13);
    // Decaying tail snaps cleanly to zero before reaching subnormal range.
    for (int n = 0; n < 48000; ++n)
    {
        const auto y = pair.Process(math::Double2::Splat(0.0));
        CHECK(std::fpclassify(y[0]) != FP_SUBNORMAL);
        CHECK(std::fpclassify(y[1]) != FP_SUBNORMAL);
    }
    std::printf("BiquadPair: worst %.3g from two scalar Biquads\n", worst);
}

// At the prewarped corner all three outputs have magnitude Q. Band is in
// phase with the drive, and low and high are in opposite quadrature.
template <typename T>
void TptCornerAndState()
{
    constexpr int period = 32;
    const T g = static_cast<T>(std::tan(kPi / period));
    const auto retain = [](T state) { return state; };
    for (const T damping : {T(0.5), T(1.4142135623730951), T(2.0)})
    {
        const auto coefficients = filters::TptSvfCoefficients<T>::FromPrewarped(g, damping);
        T ic1 {}, ic2 {};
        std::complex<double> high {}, band {}, low {};
        double worstStateError = 0.0;
        for (int i = 0; i < 256 * period; ++i)
        {
            const double phase = 2.0 * kPi * (i % period) / period;
            const auto output = coefficients.Process(static_cast<T>(std::cos(phase)), ic1, ic2, retain);
            T restored1 {}, restored2 {};
            output.RestoreIntegrators(g, restored1, restored2);
            worstStateError = std::fmax(worstStateError, std::fabs(double(ic1 - restored1)));
            worstStateError = std::fmax(worstStateError, std::fabs(double(ic2 - restored2)));
            if (i >= 128 * period)
            {
                const auto probe = std::polar(2.0 / (128 * period), -phase);
                high += double(output.high) * probe;
                band += double(output.band) * probe;
                low += double(output.low) * probe;
            }
        }
        const double q = 1.0 / damping;
        const double tolerance = sizeof(T) == sizeof(float) ? 4.0e-6 : 1.0e-12;
        CHECK(std::abs(high - std::complex<double>(0.0, q)) < tolerance);
        CHECK(std::abs(band - std::complex<double>(q, 0.0)) < tolerance);
        CHECK(std::abs(low - std::complex<double>(0.0, -q)) < tolerance);
        CHECK(worstStateError < tolerance);
    }
}

void TptStateUpdatesKeepTheirRounding()
{
    // At 1, adding a half-ULP rounds back to 1; doubling that half-ULP
    // before adding it must advance the band detector's second integrator.
    constexpr float g = 0x1p-24f;
    float ic1 = 1.0f, ic2 = 1.0f;
    const auto outputs = filters::TptSvfStep(1.0f, 1.0f, g, g*g, ic1, ic2);
    CHECK(outputs.band == 1.0f && outputs.low == 1.0f && ic2 == 1.0f);
    ic1 = ic2 = 1.0f;
    const float band = filters::TptBandpassStep(1.0f, 1.0f, g, g*g, ic1, ic2);
    CHECK(band == 1.0f && ic2 == 1.0f + 2.0f*g);

    const auto c = filters::TptSvfCoefficients<float>::FromPrewarped(0.1f, 1.4f);
    ic1 = ic2 = 0.0f;
    const auto start = c.Process(1.0f, ic1, ic2, [](float) { return 0.0f; });
    CHECK(start.band > 0.0f && start.low > 0.0f && ic1 == 0.0f && ic2 == 0.0f);
}

void TptLaneProducts()
{
    using math::Double2;
    const auto a1 = Double2::Of(0.5, 0.75), a2 = Double2::Of(0.25, 0.125);
    const auto a3 = Double2::Of(0.125, 0.0625), two = Double2::Splat(2.0);
    auto ic1 = Double2::Of(0.25, -0.5), ic2 = Double2::Of(0.75, -0.25);
    const auto addProduct = [](Double2 sum, Double2 a, Double2 b) { return sum + a*b; };
    const auto out = filters::TptSvfStep(Double2::Of(1.0, -0.5), a1, a2, a3,
                                          ic1, ic2, two, addProduct);
    CHECK(out.band[0] == 0.1875 && out.band[1] == -0.40625);
    CHECK(out.low[0] == 0.84375 && out.low[1] == -0.328125);
    CHECK(ic1[0] == 0.125 && ic1[1] == -0.3125);
    CHECK(ic2[0] == 0.9375 && ic2[1] == -0.40625);
}

} // namespace

int main()
{
    TptCornerAndState<float>();
    TptCornerAndState<double>();
    TptStateUpdatesKeepTheirRounding();
    TptLaneProducts();
    DesignsKeepTheirPrototypes();
    ProcessFollowsItsTransferFunction();
    BiquadPairMatchesScalarAndFlushesDenormals();
    return protocodus::dsp::testing::Finish("ProtocodusDSP.Filters");
}
