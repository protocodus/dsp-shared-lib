// ProtocodusDSP.Pickups: magnetic sensing and Gaussian pick contact.

#include "Check.h"
#include "ProtocodusDSP/Pickups/ContinuousPluckRelease.h"
#include "ProtocodusDSP/Pickups/GaussianAperture.h"
#include "ProtocodusDSP/Pickups/MagneticPickup.h"
#include "ProtocodusDSP/Pickups/PickBendingProfile.h"
#include "ProtocodusDSP/Pickups/PickRelease.h"

#include <array>
#include <cmath>
#include <limits>

namespace {

using protocodus::dsp::pickups::MagneticPickup;
using protocodus::dsp::pickups::PickBendingProfile;
static_assert(alignof(MagneticPickup) <= 8, "Rack heap alignment");
static_assert(alignof(PickBendingProfile) <= 8, "Rack heap alignment");
constexpr double referenceGap = 0.003175;
constexpr double step = 0.00005;

// A periodic triangle has two slope jumps of opposite sign. Integrate
// each nonzero Fourier mode twice and apply the Gaussian in frequency.
// Subtract the endpoint and keep only multiples of the node count.
double PluckSeries(double phase, double p, double sigma, int modes)
{
    double sum = 0.0;
    for (int n = modes; n <= 512; n += modes)
    {
        const double k = 6.28318530717958647693 * n;
        sum += (std::cos(k * (phase - p)) - std::cos(k * phase)
                - std::cos(k * p) + 1.0)
             * std::exp(-0.5 * k * k * sigma * sigma) / (k * k);
    }
    return 2.0 * sum / (p * (1.0 - p));
}

void Aperture()
{
    using namespace protocodus::dsp::pickups;
    for (int i = 0; i <= 40960; ++i)
    {
        const double z = i / 4096.0;
        const double expected = std::exp(-0.5 * z * z) / std::sqrt(6.28318530717958647693)
                              - 0.5 * z * std::erfc(z / std::sqrt(2.0));
        CHECK(std::fabs(GaussianUnitCorner(z) - expected) < 6.20e-11);
    }
    const float nan = std::numeric_limits<float>::quiet_NaN();
    CHECK(GaussianUnitCorner(nan) == 0.0);
    CHECK(GaussianUnitCorner(-0.5) == 0.0);
    CHECK(GaussianUnitCorner(10.0) == 0.0);
    CHECK(GaussianPluck(nan, 0.1f).Uniform());
    CHECK(GaussianPluck(0.5f, nan).Uniform());
    CHECK(GaussianPluck(1.0f, 0.1f).Uniform());
    CHECK(GaussianPluck(0.5f, -0.1f).Uniform());
    CHECK(GaussianPluck(0.5f, 2.0f).Uniform());
    for (float p : {0.01f, 0.375f, 0.95f})
        for (float sigma : {0.004f, 0.055f, 0.08f, 0.35f})
            for (int modes : {1, 2, 4})
            {
                const GaussianPluck profile(p, sigma);
                CHECK(!profile.Uniform());
                std::array<float, 67> delay {};
                delay[2] = 3.0f;
                profile.Write(delay, 64, -0.75f, modes);
                CHECK(delay[2] == 3.0f && delay.back() == 0.0f);
                for (int i = 0; i < 64; ++i)
                {
                    const double expected = -0.75 * PluckSeries(i / 64.0, p, sigma, modes);
                    CHECK(std::fabs(delay[66 - i] - expected) < 2.0e-7);
                }
            }

    std::array<float, 8> delay {};
    const GaussianPluck sharp(0.25f, 0.0f);
    sharp.Write(delay, 0, 1.0f);
    sharp.Write(delay, 9, 1.0f);
    GaussianPluck(0.5f, 2.0f).Write(delay, 8, 1.0f);
    for (float v : delay)
        CHECK(v == 0.0f);
    sharp.Write(delay, 8, 0.5f);
    CHECK(delay[7] == 0.0f && delay[6] == 0.25f && delay[5] == 0.5f);
    CHECK(delay[2] == 0.25f);
    GaussianPluck(0.5f, 0.03125f).Write(delay, 8, 1.0f, 2);
    for (float v : delay)
        CHECK(std::fabs(v) < 1.0e-7f);
}

// Independent Fourier series for the folded wave and the velocity box.
// The two corners contribute opposite slope jumps to the displacement
// and opposite height jumps to the velocity.
void Contact()
{
    using Pick = protocodus::dsp::pickups::PickRelease;
    using Law = Pick::VelocityLaw;
    const auto slip = [](float y, float at, float radius) {
        return Pick::SlipPole(48000.0, 256.0f, y, at, 0.5f, radius);
    };
    // A centred displacement of 1/1024 m gives 1 m/s at the edge.
    const float y = 1.0f / 1024.0f;
    const double pole = slip(y, 0.25f, y);
    CHECK(std::fabs(pole - std::exp(-1024.0 / 48000.0)) < 1.0e-14);
    CHECK(pole == slip(-y, 0.25f, y));
    CHECK(slip(y, 0.125f, y) == slip(y, 0.375f, y));
    CHECK(slip(y, 0.125f, y) < pole && slip(y + y, 0.25f, y) < pole);
    CHECK(slip(y, -0.5f, y) == slip(y, 0.001f, y));
    CHECK(!slip(0, 0.25f, y) && !slip(y, 0.25f, 0));
    CHECK(!slip(y, 0.25f, std::numeric_limits<float>::infinity()));
    CHECK(!Pick::SlipPole(48000.0, 256.f, y, 0.25f, 0.f, y));

    Pick pick(0.25f, 0.001f);
    const auto tuned = pick.ReferenceAt48k(96000, 202, 0.5, 202.f, 100.25f, 128);
    CHECK(tuned.length == 100 && tuned.position == 0.2525f);
    CHECK(std::fabs(tuned.pole - 0.25) < 1.0e-14 && pick.Position() == 0.25f);
    const auto scaled = pick.ReferenceAt48k(96000, 202, 0.0, 202.f, 0.f, 128);
    CHECK(scaled.length == 101 && scaled.position == 0.25f && scaled.pole == 0.0);
    CHECK(pick.ReferenceAt48k(8000, 200, 0, 500, 0, 64).length == 64);
    CHECK(pick.ReferenceAt48k(768000, 32, 0, 32, 0, 64).length == 8);
    CHECK(!pick.ReferenceAt48k(48000, 32, 0, 32, 0, 7).length);
    CHECK(!pick.ReferenceAt48k(0, 32, 0, 32, 0, 64).length);
    CHECK(!pick.ReferenceAt48k(48000, 32, 0, 32, std::numeric_limits<float>::infinity(), 64).length);
    for (double x : { -1.0e8, -0.25, 0.0, 0.25, 1.0e8 })
    {
        const double h = Pick::VelocityRatio(0.5, x, 2.0, Law::FollowCross);
        CHECK(std::fabs(h * (h * 2.0 + 2.0 * x) - 0.5) < 1e-14);
        CHECK(Pick::VelocityRatio(0.5, x, 2.0, Law::FixedPolarity) == std::fabs(h));
        CHECK(Pick::VelocityRatio(0.5, x, 2.0, Law::Kinetic) == 0.5);
    }
    CHECK(!Pick::VelocityRatio(0, 0, 2, Law::FollowCross));
    CHECK(!Pick::VelocityRatio(1, 0, 0, Law::Kinetic));
}

void Release()
{
    using protocodus::dsp::pickups::PickRelease;
    constexpr int grid = 101;
    std::array<float, grid> d {}, v {};
    for (float sigma : {0.005f, 0.02499f, 0.02501f, 0.03125f, 0.032f, 0.14f})
        for (int modes : {1, 3})
        {
            PickRelease profile(0.5f, sigma, modes);
            for (float p : {0.01f, 0.243f, 0.95f})
            {
                profile.SetApex(p);
                CHECK(profile.Position() == p);
                const auto e = profile.EnergiesOn(grid, d, v);
                CHECK(e.retained);
                double dd = 0.0, vv = 0.0, dv = 0.0;
                for (int i = 0; i < grid; ++i)
                {
                    const auto sample = profile.At(grid, i + 1);
                    CHECK(sample.displacement == d[i] && sample.velocity == v[i]);
                    const double phase = static_cast<float>(i) / grid - 0.5f * p;
                    double wave = 0.0, pulse = 1.0 - p;
                    for (int n = modes; n <= 384; n += modes)
                    {
                        const double k = 6.28318530717958647693 * n;
                        const double a = k * (phase - 0.5 * p);
                        const double b = k * (phase - (1.0 - 0.5 * p));
                        const double weight = 2.0 * std::exp(-0.5 * k * k * sigma * sigma);
                        wave += weight * (std::cos(b) - std::cos(a)) / (k * k * p * (1.0 - p));
                        pulse += weight * (std::sin(a) - std::sin(b)) / k;
                    }
                    CHECK(std::fabs(d[i] - wave) < 1.0e-7);
                    CHECK(std::fabs(v[i] - pulse) < 1.0e-7);
                    const int prev = (i + grid - 1) % grid;
                    const double ds = d[i] - d[prev], vs = v[i] - v[prev];
                    dd += ds * ds;
                    vv += vs * vs;
                    dv += ds * vs;
                }
                CHECK(e.displacement == dd && e.velocity == vv && e.cross == dv);
                using Line = PickRelease::RestLine;
                std::array<float, grid> savedD {}, savedV {};
                CHECK(profile.WriteOn(grid, savedD, savedV));
                CHECK(savedD == d && savedV == v);
                savedD.fill(7.f);
                savedV.fill(0.f);
                const auto untouched = savedD;
                CHECK(profile.WriteOn(grid, savedD, savedV, Line::Supplied));
                CHECK(savedD == untouched && savedV == v);
                savedV.fill(0.f);
                const auto pulse = profile.EnergiesOn(grid, savedD, savedV, Line::Supplied);
                CHECK(pulse.retained && pulse.velocity == e.velocity);
                CHECK(pulse.displacement == 0.0 && pulse.cross == 0.0);
                CHECK(savedD == untouched && savedV == v);
                const auto shifted = PickRelease::SlippedOn(grid, d, v, pulse.velocity);
                const auto independent = PickRelease::SlippedOn(grid,
                    [&](int j) { return static_cast<double>(d[static_cast<std::size_t>(j - 1)]); },
                    [&](int j) { return v[static_cast<std::size_t>(j - 1)]; });
                CHECK(shifted.retained && shifted.velocity == vv);
                CHECK(shifted.displacement == independent.displacement && shifted.cross == independent.cross);
                std::array<float, 1> shortD {7.0f}, shortV {3.0f};
                CHECK(!profile.WriteOn(grid, shortD, shortV));
                CHECK(!profile.WriteOn(grid, shortD, shortV, Line::Supplied));
                CHECK(!PickRelease::SlippedOn(grid, shortD, shortV, vv).retained);
                const auto shortPulse = profile.EnergiesOn(grid, shortD, shortV, Line::Supplied);
                CHECK(!shortPulse.retained && shortPulse.velocity == vv);
                const auto fallback = profile.EnergiesOn(grid, shortD, shortV);
                CHECK(!fallback.retained && shortD[0] == 7.0f && shortV[0] == 3.0f);
                CHECK(fallback.displacement == dd && fallback.velocity == vv && fallback.cross == dv);
            }
        }

    // Slipped lines retain double precision across the bridge wrap.
    const std::array<double, 3> line {1.0, 1.0 + 1.0e-10, 1.0};
    const auto slipped = PickRelease::SlippedOn(3, [&](int i) { return line[i - 1]; },
                                                    [](int i) { return i == 2 ? 0.5f : 0.0f; });
    const double delta = line[1] - line[0];
    CHECK(slipped.displacement == 2.0 * delta * delta);
    CHECK(slipped.cross == delta && slipped.velocity == 0.0);
    PickRelease narrow(0.0f, 0.0f, 0);
    CHECK(narrow.Position() == 0.01f);
    CHECK(narrow.At(1, 0).displacement == 0.0f && narrow.At(1, 2).velocity == 0.0f);
    CHECK(!narrow.EnergiesOn(0, d, v).retained);
    const auto single = narrow.EnergiesOn(1, d, v);
    CHECK(single.retained && single.displacement == 0.0 && single.velocity == 0.0);
    CHECK(std::isfinite(d[0]) && std::isfinite(v[0]));
}

// Evaluate the periodic solution independently in the frequency domain.
// Each Gaussian mode is attenuated by 1/(1 + B n^2). At sigma >= 0.003
// the first omitted Gaussian coefficient is below 6e-21.
double BendingSeries(double phase, double sigma, double width)
{
    constexpr double twoPi = 6.28318530717958647693;
    double sum = 1.0;
    for (int n = 1; n <= 512; ++n)
    {
        const double k = twoPi * n;
        sum += 2.0 * std::cos(k * phase) * std::exp(-0.5 * k * k * sigma * sigma)
             / (1.0 + k * k * width * width);
    }
    return width * width * sum;
}

void BendingCorners()
{
    // Narrow, multiple-image and broad contacts. The last case exercises
    // the large positive argument expansion of the scaled erfc.
    for (double sigma : {0.003, 0.015, 0.08})
        for (double width : {0.04, 0.007, 0.001})
        {
            const PickBendingProfile profile(sigma, width);
            const double peak = BendingSeries(0.0, sigma, width);
            for (int i = 0; i <= 64; ++i)
            {
                const double phase = i / 128.0;
                const double v = profile.Corner(phase);
                CHECK(v >= 0.0 && std::isfinite(v));
                CHECK(v == profile.Corner(-phase));
                CHECK(v == profile.Corner(phase + 1.0));
                CHECK(std::fabs(v - BendingSeries(phase, sigma, width)) < 2.0e-13 * peak);
            }
        }

    // Beyond 37 standard deviations the Gaussian vanishes to working
    // precision. The exponential tail must survive on both sides of 37.
    constexpr double sigma = 0.001, width = 0.004;
    const PickBendingProfile profile(sigma, width);
    for (double t : {36.99, 37.0, 37.5, 39.0})
    {
        constexpr double ratio = sigma / width;
        const double expected = 0.5 * width * std::exp(0.5 * ratio * ratio - t * ratio);
        CHECK(std::fabs(profile.Corner(t * sigma) / expected - 1.0) < 5.0e-15);
    }
    for (double bad : {0.0, -1.0, 1.01, std::numeric_limits<double>::quiet_NaN(),
                       std::numeric_limits<double>::infinity()})
    {
        CHECK(PickBendingProfile(sigma, bad).Corner(0.0) == 0.0);
        CHECK(PickBendingProfile(bad, width).Corner(0.0) == 0.0);
        if (!std::isfinite(bad))
            CHECK(profile.Corner(bad) == 0.0);
    }
}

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

void ContinuousPluckReleaseAndBending()
{
    namespace pk = protocodus::dsp::pickups;
    static_assert(alignof(pk::ReleasedTriangle) <= 8, "ReleasedTriangle alignment > 8");
    static_assert(alignof(pk::ReleaseUnloading) <= 8, "ReleaseUnloading alignment > 8");

    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    constexpr double kTwoPi = 6.28318530717958647693;

    // 1. ReleasedTriangle: unslipped limit, ODE verification, periodicity, and harmonic rolloff.
    {
        const pk::ReleasedTriangle ideal(200.0, 0.25, 0.0);
        CHECK(std::fabs(ideal.AtTime(0.0)) < 1.0e-15);
        CHECK(std::fabs(ideal.AtTime(50.0) - 1.0) < 1.0e-15);
        CHECK(std::fabs(ideal.AtTime(125.0) - 0.5) < 1.0e-15);
        CHECK(std::fabs(ideal.AtTime(200.0)) < 1.0e-15);
        CHECK(std::fabs(ideal.AtPhase(1.25) - 1.0) < 1.0e-15);
        CHECK(std::fabs(ideal.AtPhase(-0.75) - 1.0) < 1.0e-15);
        CHECK(ideal.AtTime(nan) == 0.0 && ideal.AtPhase(inf) == 0.0);

        // Continuous ODE tau * y'(t) + y(t) == ideal_velocity(t) on interior points.
        constexpr double P = 240.0;
        constexpr double pos = 0.25;
        constexpr double tau = 6.5;
        const pk::ReleasedTriangle tri(P, pos, tau);
        CHECK(std::fabs(tri.AtTime(0.0)) < 1.0e-15);
        CHECK(std::fabs(tri.AtTime(P)) < 1.0e-12); // zero-mean velocity over one period

        const double h = 1.0e-4;
        const double high = 1.0 / (pos * P);
        const double low = -1.0 / ((1.0 - pos) * P);
        auto checkOdeAt = [&](double t, double expectedIdeal) {
            const double ym = (tri.AtTime(t) - tri.AtTime(t - h)) / h;
            const double yp = (tri.AtTime(t + h) - tri.AtTime(t)) / h;
            const double y = 0.5 * (ym + yp);
            const double dy = (yp - ym) / h;
            CHECK(std::fabs(tau * dy + y - expectedIdeal) < 1.0e-5);
        };
        checkOdeAt(15.0, high);
        checkOdeAt(45.0, high);
        checkOdeAt(90.0, low);
        checkOdeAt(180.0, low);

        // Continuous-time 1 / sqrt(1 + (omega * tau)^2) harmonic magnitude rolloff.
        // Use N = 2048 samples over one period so aliasing of the sharp triangle's
        // O(1/k^2) tail stays well below 1e-4 for harmonics k = 1..12.
        constexpr int N = 2048;
        const pk::ReleasedTriangle idealN(static_cast<double>(N), pos, 0.0);
        const pk::ReleasedTriangle slipN(static_cast<double>(N), pos, tau);
        for (int k = 1; k <= 12; ++k)
        {
            double reI = 0.0, imI = 0.0, reS = 0.0, imS = 0.0;
            for (int n = 0; n < N; ++n)
            {
                const double ph = static_cast<double>(n) / static_cast<double>(N);
                const double ang = kTwoPi * static_cast<double>(k) * ph;
                const double c = std::cos(ang), s = std::sin(ang);
                const double vi = idealN.AtPhase(ph);
                const double vs = slipN.AtPhase(ph);
                reI += vi * c; imI -= vi * s;
                reS += vs * c; imS -= vs * s;
            }
            const double magI = std::hypot(reI, imI);
            const double magS = std::hypot(reS, imS);
            if (magI > 1.0e-6)
            {
                const double omegaTau = kTwoPi * static_cast<double>(k) * tau / static_cast<double>(N);
                const double expectedRatio = 1.0 / std::sqrt(1.0 + omegaTau * omegaTau);
                CHECK(std::fabs((magS / magI) - expectedRatio) < 2.0e-4);
            }
        }

        // NaN construction sanitizes cleanly.
        const pk::ReleasedTriangle bad(nan, inf, -3.0);
        CHECK(std::isfinite(bad.AtPhase(0.5)));
    }

    // 2. ReleasedPluck + ComputeReleaseUnloading + ApplyPointPluckBending.
    {
        // Fractional-period zero-mean check.
        constexpr double fracP = 137.37;
        constexpr double pos = 0.23;
        const double high = 1.0 / (pos * fracP);
        const double low = -1.0 / ((1.0 - pos) * fracP);
        std::array<double, 512> fracWave {};
        const int fracCount = pk::ReleasedPluck(fracWave, fracP, pos, high, low, 4.2);
        CHECK(fracCount == 138);
        double fracSum = 0.0;
        for (int i = 0; i < fracCount; ++i)
            fracSum += fracWave[static_cast<std::size_t>(i)];
        CHECK(std::fabs(fracSum) < 1.0e-12);

        // Causal unloading transient integral equals (high - start) * tau.
        const double startVal = pk::ReleasedStart(fracP, pos, high, low, 4.2);
        const pk::ReleaseUnloading unload = pk::ComputeReleaseUnloading(fracP, pos, high, low, 4.2);
        const double totalUnload = unload.first / (1.0 - unload.decay);
        CHECK(std::fabs(totalUnload - (high - startVal) * 4.2) < 1.0e-12);
        CHECK(pk::ComputeReleaseUnloading(fracP, pos, high, low, 0.0).first == 0.0);

        // Woodhouse stiff-string compliance: q_n / q_{n,flex} == 1 / (1 + B n^2)
        // across tau = 0, general tau, and exact tau == lengthSamples (Taylor branch).
        constexpr int N = 256;
        constexpr double P = static_cast<double>(N);
        constexpr double B = 4.0e-4;
        const double lengthSamples = (std::sqrt(B) / kTwoPi) * P;
        const double hN = 1.0 / (pos * P);
        const double lN = -1.0 / ((1.0 - pos) * P);

        for (double tau : { 0.0, 3.5, lengthSamples })
        {
            std::array<double, 512> flexWave {};
            const int cnt = pk::ReleasedPluck(flexWave, P, pos, hN, lN, tau);
            CHECK(cnt == N);
            std::array<double, 512> stiffWave = flexWave;
            const double y0 = pk::ApplyPointPluckBending(stiffWave, P, pos, hN, lN, tau, B);
            CHECK(std::isfinite(y0));
            if (tau == 0.0)
                CHECK(y0 == 0.0);

            // Total integral (DC) stays zero after bending correction.
            double sumStiff = 0.0;
            for (int i = 0; i < N; ++i)
                sumStiff += stiffWave[static_cast<std::size_t>(i)];
            CHECK(std::fabs(sumStiff) < 1.0e-11);

            // Verify exact complex DFT of the cell-integrated stiff wave against the
            // independent analytical Poisson-summed Fourier series of the continuous
            // wave filtered by 1 / ((1 + j omega tau) * (1 + B m^2)) and box-integrated
            // over each unit cell [n, n + 1].
            const double deltaHL = hN - lN;
            for (int k = 1; k <= 20; ++k)
            {
                double reS = 0.0, imS = 0.0;
                for (int n = 0; n < N; ++n)
                {
                    const double ang = kTwoPi * static_cast<double>(k * n) / P;
                    reS += stiffWave[static_cast<std::size_t>(n)] * std::cos(ang);
                    imS -= stiffWave[static_cast<std::size_t>(n)] * std::sin(ang);
                }

                // Independent closed-form DFT bin k: sum over aliased harmonics m = k + j*N.
                // Continuous Fourier coefficient of symmetric 3-segment wave v_ideal(t):
                //   V_ideal(m) = (high - low) * sin(pi * m * pos) / (pi * m / P)
                // Unit-cell integral int_n^{n+1} exp(i 2pi m t / P) dt
                //   = exp(i 2pi m n / P) * sinc(m / P) * exp(i pi m / P),
                // and DFT bin k evaluates sum_n wave[n] exp(-i 2pi k n / N), selecting m = k + j*N.
                double refRe = 0.0, refIm = 0.0;
                constexpr double kPi = 3.14159265358979323846;
                for (int j = -40; j <= 40; ++j)
                {
                    const double m = static_cast<double>(k + j * N);
                    const double vIdeal = deltaHL * std::sin(kPi * m * pos) / (kPi * m);
                    const double sincCell = std::sin(kPi * m / P) / (kPi * m / P);
                    const double stiffFactor = 1.0 / (1.0 + B * m * m);
                    const double wTau = kTwoPi * m * tau / P;
                    // 1 / (1 + i * wTau) = (1 - i * wTau) / (1 + wTau^2)
                    const double invDen = 1.0 / (1.0 + wTau * wTau);
                    const double hRe = invDen;
                    const double hIm = -wTau * invDen;
                    // Cell-midpoint phase factor exp(+i * pi * m / P)
                    const double cellAng = kPi * m / P;
                    const double cRe = std::cos(cellAng);
                    const double cIm = std::sin(cellAng);
                    const double scale = P * vIdeal * sincCell * stiffFactor;
                    refRe += scale * (hRe * cRe - hIm * cIm);
                    refIm += scale * (hRe * cIm + hIm * cRe);
                }
                CHECK(std::hypot(reS - refRe, imS - refIm) < 1.0e-7);
            }
        }

        // Invalid / non-finite guards.
        std::array<double, 64> tmp {};
        CHECK(pk::ReleasedPluck(tmp, nan, 0.5, 1.0, -1.0, 1.0) == 0);
        CHECK(pk::ApplyPointPluckBending(tmp, 32.0, 0.5, 1.0, -1.0, 1.0, 0.0) == 0.0);
        CHECK(pk::ApplyPointPluckBending(tmp, 32.0, 0.5, 1.0, -1.0, 1.0, nan) == 0.0);
    }
}

void MagneticPickupNanInfRecovery()
{
    const float fNan = std::numeric_limits<float>::quiet_NaN();
    const float fInf = std::numeric_limits<float>::infinity();

    protocodus::dsp::pickups::MagneticPickup pickup;
    pickup.Prepare(48000.0, 0.0025, 0.00005, 5.0, 1.0, 0.25f);

    float swing = 0.0f, swingTop = 0.0f;
    float out = pickup.Process(fNan, fInf, 50.0f, 0.0f, 1.0f, swing, swingTop);
    CHECK(std::isfinite(out) && std::isfinite(swing) && std::isfinite(swingTop));

    out = pickup.Process(fInf, -fInf, 50.0f, 0.0f, 1.0f, swing, swingTop);
    CHECK(std::isfinite(out) && std::isfinite(swing) && std::isfinite(swingTop));

    // Pre-corrupted swing state recovers cleanly and integrates the first valid velocity.
    swing = fNan;
    swingTop = fInf;
    out = pickup.Process(0.1f, 0.05f, 50.0f, 0.0f, 1.0f, swing, swingTop);
    CHECK(std::isfinite(out) && std::isfinite(swing) && std::isfinite(swingTop));
    CHECK(std::fabs(swing - 0.1f) < 1.0e-6f);
    CHECK(std::fabs(swingTop - 0.05f) < 1.0e-6f);
    CHECK(std::fabs(out) > 1.0e-4f);

    // ProcessTrusted matches Process bit-for-bit on finite inputs.
    float s0 = 0.0f, t0 = 0.0f, s1 = 0.0f, t1 = 0.0f;
    for (int i = 0; i < 64; ++i)
    {
        const float v = 0.1f * std::sin(0.3f * static_cast<float>(i));
        const float vt = -0.05f * std::cos(0.2f * static_cast<float>(i));
        const float a = pickup.Process(v, vt, 48.0f, 1.5f, 0.75f, s0, t0, 0.125f);
        const float b = pickup.ProcessTrusted(v, vt, 48.0f, 1.5f, 0.75f, s1, t1, 0.125f);
        CHECK(a == b && s0 == s1 && t0 == t1);
    }
}

} // namespace

int main()
{
    Aperture();
    Contact();
    Release();
    BendingCorners();
    SensitivityAndBounds();
    TwoPlaneMotion();
    InvalidPreparation();
    ContinuousPluckReleaseAndBending();
    MagneticPickupNanInfRecovery();
    return protocodus::dsp::testing::Finish("ProtocodusDSP.Pickups");
}
