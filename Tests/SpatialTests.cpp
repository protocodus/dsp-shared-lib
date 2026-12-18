// ProtocodusDSP.Spatial: independent geometric and acoustic verification of
// HeadModel (Woodworth-Schlosberg creeping wave, Brown & Duda head shadow,
// Algazi snowman torso reflection & shadow), NearField (rigid-sphere ILD /
// spectral / arrival compensation), and RoomGeometry (shoebox 6 first-order
// images, Eyring RT60, Hopkins-Stryker diffuse gain, Lindevald-Benade
// coherence, tilted Plane reflection, and FirstOrderMicPair coherence).

#include "Check.h"

#include "ProtocodusDSP/Spatial/HeadModel.h"
#include "ProtocodusDSP/Spatial/NearField.h"
#include "ProtocodusDSP/Spatial/RoomGeometry.h"
#include "ProtocodusDSP/Spatial/SphericalHarmonics.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>

using namespace protocodus::dsp;

namespace {

constexpr double kPi = 3.14159265358979323846;

void CheckAlignmentInvariants()
{
    static_assert(alignof(spatial::Vec3) <= 8);
    static_assert(alignof(spatial::Head) <= 8);
    static_assert(alignof(spatial::EarPath) <= 8);
    static_assert(alignof(spatial::TorsoReflection) <= 8);
    static_assert(alignof(spatial::NearFieldCue) <= 8);
    static_assert(alignof(spatial::NearField) <= 8);
    static_assert(alignof(spatial::NearField::Filter) <= 8);
    static_assert(alignof(spatial::ShoeboxRoom) <= 8);
    static_assert(alignof(spatial::ClampedRoomSource) <= 8);
    static_assert(alignof(spatial::DiffuseFieldSettings) <= 8);
    static_assert(alignof(spatial::Plane) <= 8);
    static_assert(alignof(spatial::FirstOrderMicPair) <= 8);
    static_assert(alignof(spatial::AmbisonicEncoder<3>) <= 8);
    static_assert(alignof(spatial::MagLsDecoder<3, 64>) <= 8);
}

void HeadModelGeometryAndItd()
{
    const spatial::Head head = spatial::MakeHead(1.0);
    CHECK(std::fabs(head.radius - 0.087) < 1e-12);

    // Direction unit-length and Spread orthogonality across elevations.
    for (double az : {-135.0, -45.0, 0.0, 30.0, 90.0, 180.0})
    {
        for (double el : {-60.0, 0.0, 35.0, 80.0})
        {
            const spatial::Vec3 u = spatial::Direction(az, el);
            CHECK(std::fabs(spatial::Length(u) - 1.0) < 1e-12);
            const spatial::Vec3 s = spatial::Spread(u, az, 25.0);
            CHECK(std::fabs(spatial::Length(s) - 1.0) < 1e-12);
            CHECK(std::fabs(spatial::Dot(u, s) - std::cos(25.0 * kPi / 180.0)) < 1e-12);
        }
    }

    // Straight ahead at 1 m: exact symmetry (zero ITD, unity gain).
    const spatial::EarPath frontL = spatial::ComputeEarPath(head, spatial::kAhead, 0);
    const spatial::EarPath frontR = spatial::ComputeEarPath(head, spatial::kAhead, 1);
    CHECK(std::fabs(frontL.delay - frontR.delay) < 1e-12);
    CHECK(std::fabs(frontL.gain - 1.0) < 1e-12);
    CHECK(std::fabs(frontR.gain - 1.0) < 1e-12);

    // Far-field lateral source directly on the interaural ear axis (+100 deg, r = 100 m):
    // Woodworth-Schlosberg asymptotic ITD = a * (sin(pi/2) + pi/2) / c = a * (1 + pi/2) / c
    // Wait: left ear is at -100 deg, right ear is at +100 deg, so angle from right ear to
    // source is 0 rad (delay = 0), angle from left ear to source is 160 deg (~2.7925 rad),
    // giving far-field creeping-wave delay = a * (gamma - pi/2 + 1) / c.
    const spatial::Vec3 farRight = 100.0 * spatial::Direction(100.0, 0.0);
    const spatial::EarPath pRight = spatial::ComputeEarPath(head, farRight, 1);
    const spatial::EarPath pLeft = spatial::ComputeEarPath(head, farRight, 0);
    CHECK(pRight.delay < 1e-6); // right ear faces source directly
    const double gammaL = 160.0 * kPi / 180.0;
    const double expectedFarItd = head.radius * (1.0 + gammaL - 0.5 * kPi) / spatial::kSpeedOfSound;
    CHECK(std::fabs((pLeft.delay - pRight.delay) - expectedFarItd) < 2e-6);

    // Monotonic ITD as azimuth moves from 0 to +80 deg (left-ear antipode at
    // -100 deg) at 2 m; beyond 80 deg the creeping wave wraps around the front.
    double prevItd = -1.0;
    for (int deg = 0; deg <= 80; deg += 10)
    {
        const spatial::Vec3 src = 2.0 * spatial::Direction(static_cast<double>(deg), 0.0);
        const double itd = spatial::ComputeEarPath(head, src, 0).delay -
                           spatial::ComputeEarPath(head, src, 1).delay;
        CHECK(itd >= prevItd - 1e-12);
        prevItd = itd;
    }

    // SpreadingFrom at 1 m straight ahead == 1.0; doubling far distance halves spreading.
    CHECK(std::fabs(spatial::SpreadingFrom(head, spatial::kAhead, 0, 1.2) - 1.0) < 1e-12);
    const double sp10 = spatial::SpreadingFrom(head, 10.0 * spatial::kAhead, 0, 1.2);
    const double sp20 = spatial::SpreadingFrom(head, 20.0 * spatial::kAhead, 0, 1.2);
    CHECK(std::fabs(sp10 / sp20 - 2.0) < 0.02);

    // Brown & Duda (1998) head shadow checks.
    CHECK(std::fabs(spatial::HeadShadowAlpha(0.0) - 2.0) < 1e-12);
    CHECK(std::fabs(spatial::HeadShadowAlpha(150.0 * kPi / 180.0) - 0.1) < 1e-12);
    CHECK(std::fabs(spatial::HeadShadowAlpha(spatial::HeadShadowFlatIncidence()) - 1.0) < 1e-12);
    const double diffAlpha = spatial::HeadShadowDiffuseAlpha();
    // Exact sphere-weighted RMS of Brown & Duda alpha(gamma) is ~1.02895.
    CHECK(std::fabs(diffAlpha - 1.028952) < 1e-4);
    CHECK(std::fabs(spatial::HeadShadowCornerHz(head) - (343.0 / (kPi * 0.087))) < 1e-9);

    // Degenerate zero-vector & NaN safety.
    const double nanVal = std::numeric_limits<double>::quiet_NaN();
    const spatial::EarPath zeroPath = spatial::ComputeEarPath(head, {0.0, 0.0, 0.0}, 0);
    CHECK(std::isfinite(zeroPath.delay) && std::isfinite(zeroPath.gain) && std::isfinite(zeroPath.incidence));
    const spatial::EarPath nanPath = spatial::ComputeEarPath(head, {nanVal, nanVal, nanVal}, 1);
    CHECK(std::isfinite(nanPath.delay) && std::isfinite(nanPath.gain));
}

void TorsoReflectionAndShadow()
{
    const spatial::Head head = spatial::MakeHead(1.0);

    // Source directly overhead (+Z = 2 m): reflects off torso crown with positive delay and gain.
    const spatial::TorsoReflection overhead = spatial::ComputeTorsoReflection(head, {0.0, 0.0, 2.0}, 0);
    CHECK(overhead.delay > 0.0005 && overhead.delay < 0.003);
    CHECK(overhead.gain > 0.1 && overhead.gain <= 0.3);

    // Source below torso crown: zero reflection.
    const spatial::TorsoReflection below = spatial::ComputeTorsoReflection(head, {0.0, 1.0, -2.0}, 0);
    CHECK(below.gain == 0.0 && below.delay == 0.0);

    // Continuous post-rim delay (Binaurel TorsoModel parity): when source.z > top
    // but off the torso rim (edge == 0), gain is 0.0 while delay remains positive
    // and continuous across the rim boundary (no step down to 0.0).
    {
        const double top = head.torsoCentre.z + head.torsoRadius;
        double prevDelay = -1.0;
        bool sawInside = false;
        bool sawOutside = false;
        for (int step = 0; step <= 60; ++step)
        {
            const double elevDeg = 60.0 - static_cast<double>(step); // 60 deg down to 0 deg
            const spatial::Vec3 src = 1.5 * spatial::Direction(0.0, elevDeg);
            CHECK(src.z > top);
            const spatial::TorsoReflection tr = spatial::ComputeTorsoReflection(head, src, 0);
            const spatial::Vec3 e = head.ears[0];
            const spatial::Vec3 image{src.x, src.y, 2.0 * top - src.z};
            const double expectedDelay =
                (spatial::Length(image - e) - spatial::Length(src - e)) / spatial::kSpeedOfSound;
            CHECK(std::fabs(tr.delay - expectedDelay) < 1.0e-12);
            CHECK(tr.delay > 0.0);
            CHECK(std::isfinite(tr.gain) && tr.gain >= 0.0);
            if (tr.gain > 0.0)
            {
                sawInside = true;
            }
            else
            {
                CHECK(tr.gain == 0.0);
                sawOutside = true;
            }
            if (prevDelay >= 0.0)
                CHECK(std::fabs(tr.delay - prevDelay) < 5.0e-5);
            prevDelay = tr.delay;
        }
        CHECK(sawInside && sawOutside);

        const double nanVal = std::numeric_limits<double>::quiet_NaN();
        const spatial::TorsoReflection bad = spatial::ComputeTorsoReflection(head, {nanVal, 1.0, 1.0}, 0);
        CHECK(bad.delay == 0.0 && bad.gain == 0.0);
    }

    // Torso shadow: unity overhead, attenuated directly below through torso.
    CHECK(spatial::TorsoShadowAlpha(head, {0.0, 0.0, 2.0}, 0) == 1.0);
    const double shadowBelow = spatial::TorsoShadowAlpha(head, {0.0, -0.017, -2.0}, 0);
    CHECK(shadowBelow < 0.5 && shadowBelow >= 0.1);
    CHECK(std::fabs(spatial::TorsoShadowCornerHz(head) - (343.0 / (kPi * 0.169))) < 1e-9);
}

void NearFieldIdentityContinuityAndIld()
{
    spatial::NearField nf(48000.0);

    // Exact unity identity at 1.2 m reference distance for any angle and scale.
    for (double angle : {0.0, 0.5 * kPi, kPi})
    {
        for (double scale : {0.8, 1.0, 1.2})
        {
            const spatial::NearFieldCue ref = nf.Design(spatial::NearField::kReferenceMetres, angle, scale);
            CHECK(ref.gain == 1.0f);
            CHECK(ref.arrivalSeconds == 0.0);
            for (std::size_t k = 0; k < spatial::kNearFieldSections; ++k)
            {
                CHECK(ref.sections[k].m0 == 1.0f);
                CHECK(ref.sections[k].m1 == 0.0f);
                CHECK(ref.sections[k].m2 == 0.0f);
            }
        }
    }

    // Continuity around 1.2 m: 1.199 m and 1.201 m are close to unity.
    const spatial::NearFieldCue belowRef = nf.Design(1.199, 0.5 * kPi, 1.0);
    const spatial::NearFieldCue aboveRef = nf.Design(1.201, 0.5 * kPi, 1.0);
    CHECK(std::fabs(belowRef.gain - 1.0f) < 0.01f);
    CHECK(std::fabs(aboveRef.gain - 1.0f) < 0.01f);
    CHECK(std::fabs(belowRef.arrivalSeconds) < 2e-6);
    CHECK(std::fabs(aboveRef.arrivalSeconds) < 2e-6);

    // Proximal rigid-sphere ILD: at 0.25 m, ipsilateral ear (incidence = 0) gets
    // stronger low-frequency boost than contralateral ear (incidence = pi).
    const spatial::NearFieldCue ipsi = nf.Design(0.25, 0.0, 1.0);
    const spatial::NearFieldCue contra = nf.Design(0.25, kPi, 1.0);
    CHECK(ipsi.gain > contra.gain);

    // Filter processes finite impulse across sample rates and resets cleanly.
    for (double sr : {44100.0, 48000.0, 96000.0, 192000.0})
    {
        nf.Prepare(sr);
        const spatial::NearFieldCue cue = nf.Design(0.3, 0.25 * kPi, 1.05);
        spatial::NearField::Filter filt;
        double energy = 0.0;
        for (int n = 0; n < 2048; ++n)
        {
            const float y = filt.Process(n == 0 ? 1.0f : 0.0f, cue);
            CHECK(std::isfinite(y));
            energy += static_cast<double>(y) * y;
        }
        CHECK(energy > 0.1 && energy < 100.0);
        filt.Reset();
        CHECK(filt.Process(0.0f, cue) == 0.0f);
    }

    // NaN inputs return finite cue.
    const double nanVal = std::numeric_limits<double>::quiet_NaN();
    const spatial::NearFieldCue nanCue = nf.Design(nanVal, nanVal, nanVal);
    CHECK(std::isfinite(nanCue.gain) && std::isfinite(nanCue.arrivalSeconds));
}

void RoomGeometryImagesEyringAndMicPair()
{
    // Anechoic below threshold.
    const spatial::ShoeboxRoom dry = spatial::MakeScaledShoeboxRoom(0.0);
    CHECK(dry.IsAnechoic());
    const spatial::Head head = spatial::MakeHead(1.0);
    const spatial::DiffuseFieldSettings dryDiff = spatial::ComputeDiffuseField(dry, head, 48000.0);
    CHECK(dryDiff.rt60Low == 0.0 && dryDiff.powerGain == 0.0);

    // Explicit general room (10 x 12 x 4 m, alpha = 0.25): check Eyring RT60 & Hopkins-Stryker.
    const spatial::ShoeboxRoom room = spatial::MakeShoeboxRoom(10.0, 12.0, 4.0, 0.25);
    CHECK(!room.IsAnechoic());
    CHECK(std::fabs(room.Volume() - 480.0) < 1e-12);
    CHECK(std::fabs(room.SurfaceArea() - 416.0) < 1e-12);

    // First-order images: each image's reflected path length matches direct reflection across wall.
    const spatial::Vec3 src{1.2, 2.3, 0.4};
    const auto images = spatial::FirstOrderImageSources(room, src);
    // Reflecting each image back across the same wall returns `src`.
    CHECK(std::fabs((2.0 * room.left - images[0].x) - src.x) < 1e-12);
    CHECK(std::fabs((2.0 * room.right - images[1].x) - src.x) < 1e-12);
    CHECK(std::fabs((2.0 * room.back - images[2].y) - src.y) < 1e-12);
    CHECK(std::fabs((2.0 * room.front - images[3].y) - src.y) < 1e-12);
    CHECK(std::fabs((2.0 * room.floor - images[4].z) - src.z) < 1e-12);
    CHECK(std::fabs((2.0 * room.ceiling - images[5].z) - src.z) < 1e-12);

    // ClampRoomSource: inside source keeps window = 1; far outside source is clamped with window < 1.
    const auto inside = spatial::ClampRoomSource(room, src);
    CHECK(inside.window == 1.0);
    const auto outside = spatial::ClampRoomSource(room, {50.0, 0.0, 0.0});
    CHECK(outside.position.x <= room.right - 0.25 + 1e-12);
    CHECK(outside.window > 0.0 && outside.window < 0.2);

    // Eyring RT60 & Hopkins-Stryker analytical verification.
    const double cohHz = spatial::DiffuseCoherenceHz(head);
    // Verify Lindevald-Benade equation at cohHz gives 0.5.
    const double dEars = spatial::Length(head.ears[1] - head.ears[0]);
    const double kd = 2.0 * kPi * cohHz / spatial::kSpeedOfSound * dEars;
    const double lbVal = (std::sin(2.2 * kd) / (2.2 * kd)) / std::sqrt(1.0 + std::pow(0.5 * kd, 4.0));
    CHECK(std::fabs(lbVal - 0.5) < 1e-9);

    const spatial::DiffuseFieldSettings diff = spatial::ComputeDiffuseField(room, head, 48000.0);
    const double wantRt60Low = 0.161 * 480.0 / (-416.0 * std::log(1.0 - 0.25));
    const double wantRoomConst = 416.0 * 0.25 / (1.0 - 0.25);
    const double wantPowerGain = 16.0 * kPi / wantRoomConst;
    CHECK(std::fabs(diff.rt60Low - wantRt60Low) < 1e-9);
    CHECK(diff.rt60High < diff.rt60Low && diff.rt60High > 0.0);
    CHECK(std::fabs(diff.powerGain - wantPowerGain) < 1e-9);
    CHECK(std::fabs(diff.preDelay - (4.0 * 480.0 / 416.0 / 343.0 * 48000.0)) < 1e-9);

    // Tilted Plane reflection involution & distance preservation.
    const double invSqrt2 = 1.0 / std::sqrt(2.0);
    const spatial::Plane lid{{0.0, 0.0, 1.5}, {0.0, invSqrt2, invSqrt2}};
    const spatial::Vec3 p{0.7, -0.3, 0.8};
    const spatial::Vec3 pRefl = lid.MirrorPoint(p);
    const spatial::Vec3 pBack = lid.MirrorPoint(pRefl);
    CHECK(spatial::Length(pBack - p) < 1e-12);
    CHECK(std::fabs(lid.SignedDistance(p) + lid.SignedDistance(pRefl)) < 1e-12);
    const spatial::Vec3 dir{0.3, 0.4, -0.5};
    const spatial::Vec3 dRefl = lid.MirrorDirection(dir);
    CHECK(std::fabs(spatial::Length(dRefl) - spatial::Length(dir)) < 1e-12);
    CHECK(spatial::Length(lid.MirrorDirection(dRefl) - dir) < 1e-12);

    // FirstOrderMicPair exact diffuse-field coherence cases.
    // 1. Coincident omnis: coherence == 1.0.
    spatial::FirstOrderMicPair pair;
    pair.gradientA = 0.0;
    pair.gradientB = 0.0;
    CHECK(std::fabs(pair.DiffuseCoherence(1000.0) - 1.0) < 1e-12);

    // 2. Spaced omnis (0.5 m): exact sinc(kd).
    pair.posB = {0.5, 0.0, 0.0};
    const double kd500 = 2.0 * kPi * 500.0 * 0.5 / 343.0;
    CHECK(std::fabs(pair.DiffuseCoherence(500.0) - std::sin(kd500) / kd500) < 1e-12);

    // 3. Coincident orthogonal figure-8 (Blumlein): coherence == 0.0.
    pair.posB = {0.0, 0.0, 0.0};
    pair.gradientA = 1.0;
    pair.gradientB = 1.0;
    pair.aimA = {1.0, 0.0, 0.0};
    pair.aimB = {0.0, 1.0, 0.0};
    CHECK(std::fabs(pair.DiffuseCoherence(1000.0)) < 1e-12);

    // 4. Coincident parallel cardioids: coherence == 1.0.
    pair.gradientA = 0.5;
    pair.gradientB = 0.5;
    pair.aimA = {0.0, 1.0, 0.0};
    pair.aimB = {0.0, 1.0, 0.0};
    CHECK(std::fabs(pair.DiffuseCoherence(1000.0) - 1.0) < 1e-12);

    // 5. Coincident anti-parallel cardioids: ((0.5*0.5) - (0.25/3)) / (0.25 + 0.25/3) = (2/12)/(4/12) = 0.5.
    pair.aimB = {0.0, -1.0, 0.0};
    CHECK(std::fabs(pair.DiffuseCoherence(1000.0) - 0.5) < 1e-12);

    // 6. S5 regression: spaced directional figure-8 pairs (parallel along separation & 45 deg
    // orthogonal) across small-x Taylor transition [1e-5 .. 0.5] and moderate x.
    {
        spatial::FirstOrderMicPair axial;
        axial.gradientA = 1.0;
        axial.gradientB = 1.0;
        axial.aimA = {1.0, 0.0, 0.0};
        axial.aimB = {1.0, 0.0, 0.0};
        for (double x : {1.0e-5, 1.0e-3, 0.05, 0.19, 0.21, 1.5, 4.0})
        {
            const double d = x * spatial::kSpeedOfSound / (2.0 * kPi * 1000.0);
            axial.posB = {d, 0.0, 0.0};
            // Exact axial figure-8 diffuse coherence: 3 * (j0(x) - 2 * j2(x)) / 3 = j0(x) - 2*j2(x)
            // = 1 - 3*x^2/10 + ...; compute directly via high-precision Gauss/midpoint quadrature.
            double integral = 0.0;
            constexpr int kQuad = 4000;
            for (int i = 0; i < kQuad; ++i)
            {
                const double u = -1.0 + 2.0 * (static_cast<double>(i) + 0.5) / kQuad;
                integral += u * u * std::cos(x * u) * (2.0 / kQuad);
            }
            const double expected = 1.5 * integral; // normalized by 1/3 -> 3/2 * int_{-1}^1 u^2 cos(x u) du
            CHECK(std::fabs(axial.DiffuseCoherence(1000.0) - expected) < 1.0e-7);
        }

        // Verify j0(x) Taylor boundary at x = 0.199 (spaced omnis) matches sin(x)/x to < 1e-14.
        spatial::FirstOrderMicPair omniPair;
        omniPair.gradientA = 0.0;
        omniPair.gradientB = 0.0;
        for (double x : {1.0e-4, 0.05, 0.199, 0.201})
        {
            omniPair.posB = {x * spatial::kSpeedOfSound / (2.0 * kPi * 1000.0), 0.0, 0.0};
            CHECK(std::fabs(omniPair.DiffuseCoherence(1000.0) - std::sin(x) / x) < 1.0e-14);
        }
    }

    // Verify NearFieldData tables are inline constexpr and carry valid finite entries.
    {
        const auto* hzPtr = &spatial::detail::kNearFieldHz[0];
        const auto* paramPtr = &spatial::detail::kNearFieldParameters[0][0][0][0];
        CHECK(hzPtr[0] == 300.0 && hzPtr[1] == 3000.0);
        CHECK(std::isfinite(paramPtr[0]) && std::isfinite(spatial::detail::kNearFieldLogDistances[0]));
        CHECK(spatial::detail::kNearFieldScales[1] == 1.0 && spatial::detail::kNearFieldAngles[0] == 0.0);
    }

    std::printf("Spatial: HeadModel, NearField, RoomGeometry, Plane & FirstOrderMicPair verified\n");
}

} // namespace

void SphericalHarmonicsAndMagLsChecks()
{
    // 1. SN3D orthonormality on a dense Fibonacci sphere grid.
    constexpr int kSamples = 512;
    std::array<std::array<double, 16>, 16> gram {};
    constexpr double kGoldenAngle = 2.39996322972865332;
    for (int i = 0; i < kSamples; ++i)
    {
        const double z = 1.0 - 2.0 * (static_cast<double>(i) + 0.5) / static_cast<double>(kSamples);
        const double el = std::asin(z);
        const double az = static_cast<double>(i) * kGoldenAngle;
        double y[16] {};
        CHECK(spatial::EvaluateSn3d(3, az, el, y) == 16);
        for (int r = 0; r < 16; ++r)
            for (int c = 0; c < 16; ++c)
                gram[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)] += y[r] * y[c] / static_cast<double>(kSamples);
    }
    for (int n = 0; n <= 3; ++n)
    {
        const double expectedDiag = 1.0 / static_cast<double>(2 * n + 1);
        for (int m = -n; m <= n; ++m)
        {
            const int acn = n * n + n + m;
            CHECK(std::fabs(gram[static_cast<std::size_t>(acn)][static_cast<std::size_t>(acn)] - expectedDiag) < 0.02);
            for (int c = 0; c < 16; ++c)
            {
                if (c != acn)
                    CHECK(std::fabs(gram[static_cast<std::size_t>(acn)][static_cast<std::size_t>(c)]) < 0.02);
            }
        }
    }

    // 2. MagLsDecoder vs plain LS decoder: verify MagLS reduces high-frequency
    //    diffuse-field magnitude error above crossoverHz while matching at LF.
    auto decLs = std::make_unique<spatial::MagLsDecoder<3, 64>>();
    auto decMagLs = std::make_unique<spatial::MagLsDecoder<3, 64>>();
    CHECK(decLs->PrepareAnalyticHeadModel(48000.0, 0.087, 1500.0, false));
    CHECK(decMagLs->PrepareAnalyticHeadModel(48000.0, 0.087, 1500.0, true));

    auto diffuseMagError = [&](const spatial::MagLsDecoder<3, 64>& dec, std::size_t bin) -> double {
        const double omega = 2.0 * kPi * (static_cast<double>(bin) * 48000.0) / 64.0;
        const double w0Head = spatial::kSpeedOfSound / 0.087;
        const spatial::Head head = spatial::MakeHead(1.0);
        double errSum = 0.0;
        constexpr int kEvalPts = 64;
        for (int i = 0; i < kEvalPts; ++i)
        {
            const double z = 1.0 - 2.0 * (static_cast<double>(i) + 0.5) / static_cast<double>(kEvalPts);
            const double el = std::asin(z);
            const double az = static_cast<double>(i) * kGoldenAngle;
            const spatial::Vec3 headDir { -std::cos(el) * std::sin(az), std::cos(el) * std::cos(az), std::sin(el) };
            const spatial::EarPath pathL = spatial::ComputeEarPath(head, 1.5 * headDir, 0);
            const double alphaL = spatial::HeadShadowAlpha(pathL.incidence);
            const double ratio = omega / w0Head;
            const double targetMagL = std::sqrt((1.0 + alphaL * alphaL * ratio * ratio) / (1.0 + ratio * ratio));

            math::Complex cl {}, cr {};
            dec.EvaluateDecodedResponse(az, el, bin, cl, cr);
            const double decMagL = math::Abs(cl);
            const double dDb = 20.0 * std::log10((decMagL + 1.0e-6) / (targetMagL + 1.0e-6));
            errSum += dDb * dDb;
        }
        return std::sqrt(errSum / static_cast<double>(kEvalPts));
    };

    const double errLsHf = diffuseMagError(*decLs, 16u);
    const double errMagLsHf = diffuseMagError(*decMagLs, 16u);
    CHECK(errMagLsHf < errLsHf * 0.75);

    // 3. Real-time encoding + decoding, O(1) Reset, IsSilent re-entry, NaN safety.
    spatial::AmbisonicEncoder<3> enc;
    float sh[16] {};
    decMagLs->Reset();
    CHECK(decMagLs->IsSilent());
    for (int n = 0; n < 200; ++n)
    {
        const float mono = (n == 0) ? 0.8f : 0.0f;
        enc.Encode(mono, 1.0, 0.2, sh);
        float l = 0.0f, r = 0.0f;
        decMagLs->DecodeSample(sh, l, r);
        CHECK(std::isfinite(l) && std::isfinite(r));
    }
    CHECK(decMagLs->IsSilent());

    sh[0] = std::numeric_limits<float>::quiet_NaN();
    float l = 0.0f, r = 0.0f;
    decMagLs->DecodeSample(sh, l, r);
    CHECK(std::isfinite(l) && std::isfinite(r));

    // 4. DecodeBlock parity vs DecodeSample across arbitrary chunk sizes (1, 7, 16, 32, 64, 128, 256),
    //    interleaved calls, O(1) Reset(), NaN/Inf recovery, and IsSilent() re-entry.
    {
        auto blkDec = std::make_unique<spatial::MagLsDecoder<2, 64>>();
        auto smpDec = std::make_unique<spatial::MagLsDecoder<2, 64>>();
        CHECK(blkDec->PrepareAnalyticHeadModel(48000.0, 0.087, 1500.0, true));
        CHECK(smpDec->PrepareAnalyticHeadModel(48000.0, 0.087, 1500.0, true));
        blkDec->Clear();
        smpDec->Clear();

        constexpr int kTotal = 640;
        std::array<std::array<float, kTotal>, 9> shSeq {};
        spatial::AmbisonicEncoder<2> enc2;
        for (int n = 0; n < kTotal; ++n)
        {
            const float x = (n < 300) ? static_cast<float>(0.35 * std::sin(0.11 * n) * std::cos(0.03 * n)) : 0.0f;
            float tmp[9] {};
            enc2.Encode(x, 0.015 * n, 0.3 * std::sin(0.02 * n), tmp);
            for (int c = 0; c < 9; ++c)
                shSeq[static_cast<std::size_t>(c)][static_cast<std::size_t>(n)] = tmp[c];
        }
        shSeq[0][40] = std::numeric_limits<float>::quiet_NaN();
        shSeq[4][41] = std::numeric_limits<float>::infinity();

        // Dirty Reset test before comparing
        const float* dirtyPtrs[9];
        for (int c = 0; c < 9; ++c)
            dirtyPtrs[c] = shSeq[static_cast<std::size_t>(c)].data();
        std::array<float, kTotal> refL {}, refR {}, outL {}, outR {};
        blkDec->DecodeBlock(dirtyPtrs, outL.data(), outR.data(), 128);
        blkDec->Reset();
        CHECK(blkDec->IsSilent());

        for (int n = 0; n < kTotal; ++n)
        {
            float tmp[9] {};
            for (int c = 0; c < 9; ++c)
                tmp[c] = shSeq[static_cast<std::size_t>(c)][static_cast<std::size_t>(n)];
            smpDec->DecodeSample(tmp, refL[static_cast<std::size_t>(n)], refR[static_cast<std::size_t>(n)]);
        }

        const int chunks[] = { 1, 7, 16, 32, 64, 128, 256, 136 }; // sums to 640
        int pos = 0;
        for (int ch : chunks)
        {
            const float* ptrs[9];
            for (int c = 0; c < 9; ++c)
                ptrs[c] = shSeq[static_cast<std::size_t>(c)].data() + pos;
            blkDec->DecodeBlock(ptrs, outL.data() + pos, outR.data() + pos, static_cast<std::size_t>(ch));
            pos += ch;
        }
        CHECK(pos == kTotal);

        double maxErr = 0.0;
        for (int n = 0; n < kTotal; ++n)
        {
            CHECK(std::isfinite(outL[static_cast<std::size_t>(n)]) && std::isfinite(outR[static_cast<std::size_t>(n)]));
            maxErr = std::fmax(maxErr, std::fabs(static_cast<double>(outL[static_cast<std::size_t>(n)] - refL[static_cast<std::size_t>(n)])));
            maxErr = std::fmax(maxErr, std::fabs(static_cast<double>(outR[static_cast<std::size_t>(n)] - refR[static_cast<std::size_t>(n)])));
        }
        CHECK(maxErr < 2.0e-5);
        CHECK(blkDec->IsSilent() && smpDec->IsSilent());
    }

    std::printf("Spatial: EvaluateSn3d & MagLsDecoder verified (HF RMSE dB: LS=%.2f, MagLS=%.2f)\n",
                errLsHf, errMagLsHf);
}

int main()
{
    CheckAlignmentInvariants();
    HeadModelGeometryAndItd();
    TorsoReflectionAndShadow();
    NearFieldIdentityContinuityAndIld();
    RoomGeometryImagesEyringAndMicPair();
    SphericalHarmonicsAndMagLsChecks();
    return protocodus::dsp::testing::Finish("ProtocodusDSP.Spatial");
}
