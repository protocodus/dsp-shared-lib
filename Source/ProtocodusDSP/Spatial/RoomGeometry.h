#pragma once

// Acoustic room geometry, image-source reflections, and diffuse-field metrics:
//   - Rectangular shoebox room (`ShoeboxRoom`, `MakeShoeboxRoom`,
//     `MakeScaledShoeboxRoom`), source clamping with opening/window spreading
//     (`ClampRoomSource`), and 6 first-order wall image sources
//     (`FirstOrderImageSources`).
//   - Eyring reverberation time (low-band walls + 8 kHz ISO 9613-1 air
//     absorption), Hopkins-Stryker diffuse-to-direct power ratio, mean-free-
//     path pre-delay (`ComputeDiffuseField`), and Lindevald & Benade (1986)
//     binaural diffuse-field half-coherence frequency (`DiffuseCoherenceHz`).
//   - General oriented reflecting plane (`Plane`) with signed distance and
//     exact point/direction mirroring for tilted boundaries (piano lids,
//     sloped ceilings).
//   - Exact 3D isotropic diffuse-field coherence between a pair of coincident
//     or spaced first-order directional microphones (`FirstOrderMicPair`,
//     Elko 2001 / Cook-Waterhouse-Berendt).
//
// Pure control-rate functions; no audio state or heap allocations.
// Extracted from Binaurel's RoomModel.{h,cpp} and Keyra's PianoModel.cpp.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Reverbs/AirAbsorption.h"
#include "ProtocodusDSP/Spatial/HeadModel.h"

#include <array>

namespace protocodus::dsp::spatial {

// Shoebox room in head-centred coordinates (metres):
// x = left/right, y = back/front, z = floor/ceiling.
struct ShoeboxRoom
{
    double amount = 0.0;     // normalized control in [0, 1] (when scaled)
    double absorption = 1.0; // mean wall energy absorption coefficient in [0, 1]
    double reflection = 0.0; // pressure reflection coefficient sqrt(1 - absorption)
    double left = 0.0;
    double right = 0.0;
    double back = 0.0;
    double front = 0.0;
    double floor = 0.0;
    double ceiling = 0.0;

    bool IsAnechoic() const noexcept
    {
        return !math::IsFinite(reflection) || !(reflection > 0.0);
    }

    double Width() const noexcept { return math::Max(0.0, right - left); }
    double Length() const noexcept { return math::Max(0.0, front - back); }
    double Height() const noexcept { return math::Max(0.0, ceiling - floor); }
    double Volume() const noexcept { return Width() * Length() * Height(); }
    double SurfaceArea() const noexcept
    {
        const double w = Width();
        const double l = Length();
        const double h = Height();
        return 2.0 * (w * l + w * h + l * h);
    }
};

namespace detail {

// [estimate] Binaurel room-size continuum: 4 x 5 x 2.7 m studio booth to
// 20 x 30 x 10 m concert hall, seated listener (ears at 1.2 m, 45% from back).
constexpr double kSmallRoomDimensions[3] = {4.0, 5.0, 2.7};
constexpr double kLargeRoomDimensions[3] = {20.0, 30.0, 10.0};
constexpr double kLiveHallAbsorption = 0.15;    // [estimate] live hall mean wall alpha
constexpr double kSeatedEarHeight = 1.2;        // [estimate] seated listener ear height (m)
constexpr double kBackWallFraction = 0.45;      // [estimate] listener distance from back wall
constexpr double kWallMarginMetres = 0.25;      // [estimate] minimum interior clamp margin (m)
constexpr double kAnechoicAmountFloor = 1.0e-5; // [estimate] reflections < -50 dB -> free field

} // namespace detail

// Construct a general rectangular shoebox room of explicit dimensions
// (`width` along X, `length` along Y, `height` along Z, in metres) and mean
// wall energy absorption `absorption` in [0, 1]. The listener sits horizontally
// centred, at `backFraction * length` from the back wall and `earHeight` above
// the floor.
inline ShoeboxRoom MakeShoeboxRoom(double width, double length, double height, double absorption,
                                   double earHeight = detail::kSeatedEarHeight,
                                   double backFraction = detail::kBackWallFraction) noexcept
{
    ShoeboxRoom room;
    const double w = (math::IsFinite(width) && width > 0.0) ? width : 0.0;
    const double l = (math::IsFinite(length) && length > 0.0) ? length : 0.0;
    const double h = (math::IsFinite(height) && height > 0.0) ? height : 0.0;
    const double alpha = math::IsFinite(absorption) ? math::Clamp(absorption, 0.0, 1.0) : 1.0;
    const double bf = math::IsFinite(backFraction) ? math::Clamp(backFraction, 0.0, 1.0) : 0.45;
    const double eh = math::IsFinite(earHeight) ? math::Clamp(earHeight, 0.0, h) : 0.0;

    room.amount = 1.0 - alpha;
    room.absorption = alpha;
    room.reflection = math::Sqrt(math::Max(0.0, 1.0 - alpha));
    room.left = -w * 0.5;
    room.right = w * 0.5;
    room.back = -bf * l;
    room.front = (1.0 - bf) * l;
    room.floor = -eh;
    room.ceiling = h - eh;
    return room;
}

// Construct a shoebox room from a normalized `amount` in [0, 1] spanning
// free-field (0, 4 x 5 x 2.7 m, alpha = 1) to a live hall (1, 20 x 30 x 10 m,
// alpha = 0.15), following Binaurel's geometric continuum.
inline ShoeboxRoom MakeScaledShoeboxRoom(double amount) noexcept
{
    double a = math::IsFinite(amount) ? math::Clamp(amount, 0.0, 1.0) : 0.0;
    if (a < detail::kAnechoicAmountFloor)
        a = 0.0;

    double size[3]{};
    for (int i = 0; i < 3; ++i)
    {
        size[i] = detail::kSmallRoomDimensions[i] *
                  math::Exp2(a * math::Log2(detail::kLargeRoomDimensions[i] /
                                            detail::kSmallRoomDimensions[i]));
    }
    const double absorption = 1.0 - (1.0 - detail::kLiveHallAbsorption) * a;
    ShoeboxRoom room = MakeShoeboxRoom(size[0], size[1], size[2], absorption,
                                       detail::kSeatedEarHeight, detail::kBackWallFraction);
    room.amount = a;
    return room;
}

// Source position as seen by the room's reflections. When the true source lies
// outside the room walls, `position` is clamped just inside and `window` (< 1)
// carries the extra spreading factor as for sound entering through an opening.
struct ClampedRoomSource
{
    Vec3 position{};
    double window = 1.0;
};

inline ClampedRoomSource ClampRoomSource(const ShoeboxRoom& room, Vec3 source,
                                         double wallMargin = detail::kWallMarginMetres) noexcept
{
    ClampedRoomSource out;
    if (!math::IsFinite(source.x) || !math::IsFinite(source.y) || !math::IsFinite(source.z))
        return out;

    const double m = math::IsFinite(wallMargin) ? math::Max(0.0, wallMargin) : 0.0;
    const double xMid = 0.5 * (room.left + room.right);
    const double yMid = 0.5 * (room.back + room.front);
    const double zMid = 0.5 * (room.floor + room.ceiling);

    out.position = {math::Clamp(source.x, math::Min(room.left + m, xMid),
                                math::Max(room.right - m, xMid)),
                    math::Clamp(source.y, math::Min(room.back + m, yMid),
                                math::Max(room.front - m, yMid)),
                    math::Clamp(source.z, math::Min(room.floor + m, zMid),
                                math::Max(room.ceiling - m, zMid))};
    const double inside = Length(out.position);
    const double actual = Length(source);
    out.window = (actual > inside && actual > 1.0e-12) ? (inside / actual) : 1.0;
    return out;
}

// Six first-order shoebox image sources in order:
// {left, right, back, front, floor, ceiling}.
inline std::array<Vec3, 6> FirstOrderImageSources(const ShoeboxRoom& room, Vec3 p) noexcept
{
    return {{{2.0 * room.left - p.x, p.y, p.z},
             {2.0 * room.right - p.x, p.y, p.z},
             {p.x, 2.0 * room.back - p.y, p.z},
             {p.x, 2.0 * room.front - p.y, p.z},
             {p.x, p.y, 2.0 * room.floor - p.z},
             {p.x, p.y, 2.0 * room.ceiling - p.z}}};
}

// Frequency (Hz) at which a diffuse field's coherence between the two ears
// falls to 0.5 (Lindevald & Benade, JASA 80, 1986, as given by Zheng et al. 2015):
//   gamma(f) = sinc(2.2 * k * d) / sqrt(1 + (0.5 * k * d)^4), k = 2*pi*f/c.
inline double DiffuseCoherenceHz(const Head& head) noexcept
{
    const double d = Length(head.ears[1] - head.ears[0]);
    if (!math::IsFinite(d) || !(d > 1.0e-6))
        return 0.0;

    const auto coherence = [d](double hz) noexcept {
        const double kd = (2.0 * math::kPi * hz / kSpeedOfSound) * d;
        const double x = 2.2 * kd;
        if (x < 1.0e-9)
            return 1.0;
        const double halfKd = 0.5 * kd;
        const double halfKd2 = halfKd * halfKd;
        return (math::Sin(x) / x) / math::Sqrt(1.0 + halfKd2 * halfKd2);
    };

    double lo = 1.0;
    double hi = kSpeedOfSound / (2.0 * 2.2 * d); // first zero of sin(2.2*k*d)
    if (!(hi > lo))
        return 0.0;

    for (int i = 0; i < 60; ++i)
    {
        const double mid = 0.5 * (lo + hi);
        if (coherence(mid) > 0.5)
            lo = mid;
        else
            hi = mid;
    }
    return 0.5 * (lo + hi);
}

// Diffuse late-field acoustic summary derived from room geometry and head spacing.
struct DiffuseFieldSettings
{
    double rt60Low = 0.0;     // Eyring RT60 from wall absorption (s)
    double rt60High = 0.0;    // Eyring RT60 at 8 kHz including air absorption (s)
    double powerGain = 0.0;   // Hopkins-Stryker diffuse-to-direct power ratio at 1 m
    double preDelay = 0.0;    // mean free path 4*V/S converted to samples
    double coherenceHz = 0.0; // binaural half-coherence crossover frequency (Hz)
};

// Compute Eyring RT60, Hopkins-Stryker diffuse gain, mean-free-path pre-delay,
// and binaural coherence crossover using precomputed `coherenceHz` and
// `airHighDbPerMetre` (e.g. from reverbs::AirAbsorptionDbPerMetre(8000.0)).
inline DiffuseFieldSettings ComputeDiffuseField(const ShoeboxRoom& room, double sampleRate,
                                                double coherenceHz,
                                                double airHighDbPerMetre) noexcept
{
    DiffuseFieldSettings s;
    if (room.IsAnechoic() || !math::IsFinite(sampleRate) || !(sampleRate > 0.0))
        return s;

    const double volume = room.Volume();
    const double surface = room.SurfaceArea();
    if (!(volume > 0.0) || !(surface > 0.0))
        return s;

    const double alpha = math::Clamp(room.absorption, 1.0e-6, 1.0 - 1.0e-9);
    const double refl2 = math::Clamp(room.reflection * room.reflection, 1.0e-9, 1.0 - 1.0e-6);

    // [spec] Eyring (1930) RT60 = 0.161 * V / (-S * ln(1 - alpha) + 4*m*V),
    // where m = alpha_dB / (10 * log10(e)) is intensity attenuation in Np/m.
    constexpr double kSabineConstant = 0.161;               // [spec] 24 * ln(10) / c at 20 C (s/m)
    constexpr double kDbToNpIntensity = 4.342944819032518;  // [spec] 10 * log10(e)
    const double walls = -surface * math::Log(1.0 - alpha);
    const double airDb = (math::IsFinite(airHighDbPerMetre) && airHighDbPerMetre > 0.0)
                             ? airHighDbPerMetre
                             : 0.0;
    const double airHigh = 4.0 * (airDb / kDbToNpIntensity) * volume;

    s.rt60Low = kSabineConstant * volume / walls;
    s.rt60High = kSabineConstant * volume / (walls + airHigh);

    // [spec] Hopkins-Stryker (1948): diffuse intensity is 4/R of source power
    // with room constant R = S * a / (1 - a); direct intensity at 1 m is 1/(4*pi).
    const double roomConstant = surface * (1.0 - refl2) / refl2;
    s.powerGain = (16.0 * math::kPi) / roomConstant;

    // [spec] Mean free path of a convex enclosure is 4 * V / S.
    s.preDelay = (4.0 * volume / surface) / kSpeedOfSound * sampleRate;
    s.coherenceHz = (math::IsFinite(coherenceHz) && coherenceHz > 0.0) ? coherenceHz : 0.0;
    return s;
}

// Convenience overload computing `DiffuseCoherenceHz(head)` and 8 kHz ISO 9613-1
// atmospheric absorption automatically.
inline DiffuseFieldSettings ComputeDiffuseField(const ShoeboxRoom& room, const Head& head,
                                                double sampleRate) noexcept
{
    return ComputeDiffuseField(room, sampleRate, DiffuseCoherenceHz(head),
                               reverbs::AirAbsorptionDbPerMetre(8000.0));
}

// General reflecting plane defined by a point on the plane and its normal.
// Supports tilted boundaries (piano lids, angled walls, sloped ceilings).
struct Plane
{
    Vec3 point{0.0, 0.0, 0.0};
    Vec3 normal{0.0, 0.0, 1.0};

    // Signed perpendicular distance from `p` to the plane along `Unit(normal)`.
    double SignedDistance(Vec3 p) const noexcept
    {
        const Vec3 n = Unit(normal, {0.0, 0.0, 1.0});
        return Dot(n, p - point);
    }

    // Mirror a 3D point `p` across this plane (exact specular image source).
    Vec3 MirrorPoint(Vec3 p) const noexcept
    {
        const Vec3 n = Unit(normal, {0.0, 0.0, 1.0});
        const double h = 2.0 * Dot(n, p - point);
        return {p.x - h * n.x, p.y - h * n.y, p.z - h * n.z};
    }

    // Mirror a 3D direction vector `dir` across this plane (preserves norm).
    Vec3 MirrorDirection(Vec3 dir) const noexcept
    {
        const Vec3 n = Unit(normal, {0.0, 0.0, 1.0});
        const double h = 2.0 * Dot(n, dir);
        return {dir.x - h * n.x, dir.y - h * n.y, dir.z - h * n.z};
    }
};

// Pair of first-order directional microphones (gradient weight g in [0, 1]:
// 0 = omni, 0.5 = cardioid, 1 = figure-8) at arbitrary 3D positions and aims.
struct FirstOrderMicPair
{
    Vec3 posA{0.0, 0.0, 0.0};
    Vec3 posB{0.0, 0.0, 0.0};
    Vec3 aimA{0.0, 1.0, 0.0};
    Vec3 aimB{0.0, 1.0, 0.0};
    double gradientA = 0.0;
    double gradientB = 0.0;

    // Real part of the exact normalized 3D isotropic diffuse-field coherence
    // at `frequencyHz` (Elko 2001 / Cook-Waterhouse-Berendt 1955 / Keyra):
    //   - Coincident (d == 0):
    //       ((1 - gA)(1 - gB) + gA*gB*(uA.uB)/3) / sqrt(E[P_A^2] * E[P_B^2])
    //   - Spaced omnis (gA == gB == 0): exact sin(kd) / (kd)
    //   - General spaced first-order pair (x = k*d, uSep = (posB - posA) / d):
    //       Re{E[P_A P_B e^{j x (u.uSep)}]}
    //         = (1 - gA)(1 - gB) j0(x)
    //           + gA*gB * ((uA.uB)*(j0(x) + j2(x))/3 - (uA.uSep)(uB.uSep)*j2(x))
    double DiffuseCoherence(double frequencyHz, double soundSpeed = kSpeedOfSound) const noexcept
    {
        const double gA = math::IsFinite(gradientA) ? math::Clamp(gradientA, 0.0, 1.0) : 0.0;
        const double gB = math::IsFinite(gradientB) ? math::Clamp(gradientB, 0.0, 1.0) : 0.0;
        const Vec3 uA = Unit(aimA, kAhead);
        const Vec3 uB = Unit(aimB, kAhead);

        const double oA = 1.0 - gA;
        const double oB = 1.0 - gB;
        const double powerA = oA * oA + (gA * gA) / 3.0;
        const double powerB = oB * oB + (gB * gB) / 3.0;
        const double denom = math::Sqrt(powerA * powerB);
        if (!(denom > 1.0e-12))
            return 1.0;

        const double ab = Dot(uA, uB);
        const Vec3 sep = posB - posA;
        const double d = Length(sep);
        const double c = (math::IsFinite(soundSpeed) && soundSpeed > 0.0) ? soundSpeed : kSpeedOfSound;
        const double f = (math::IsFinite(frequencyHz) && frequencyHz > 0.0) ? frequencyHz : 0.0;
        const double x = (2.0 * math::kPi * f / c) * d;

        if (!(d > 1.0e-12) || !(x > 0.0))
        {
            const double num = oA * oB + (gA * gB * ab) / 3.0;
            return math::Clamp(num / denom, -1.0, 1.0);
        }

        const double x2 = x * x;
        double j0 = 1.0;
        double j2 = 0.0;
        if (x < 0.2)
        {
            // Cancellation-free Taylor expansions for small x (< 2e-15 error across [0, 0.2]).
            j0 = 1.0 - x2 * (1.0 / 6.0 - x2 * (1.0 / 120.0 - x2 * (1.0 / 5040.0 -
                 x2 * (1.0 / 362880.0 - x2 / 39916800.0))));
            j2 = x2 * (1.0 / 15.0 - x2 * (1.0 / 210.0 - x2 * (1.0 / 7560.0 - x2 / 498960.0)));
        }
        else
        {
            double sx = 0.0;
            double cx = 0.0;
            math::SinCos(x, sx, cx);
            const double x3 = x2 * x;
            j0 = sx / x;
            j2 = ((3.0 - x2) * sx - 3.0 * x * cx) / x3;
        }

        const Vec3 uSep = (1.0 / d) * sep;
        const double aSep = Dot(uA, uSep);
        const double bSep = Dot(uB, uSep);

        const double num = oA * oB * j0 +
                           gA * gB * (ab * (j0 + j2) / 3.0 - aSep * bSep * j2);
        return math::Clamp(num / denom, -1.0, 1.0);
    }
};

static_assert(alignof(ShoeboxRoom) <= 8, "ShoeboxRoom alignment must stay <= 8 bytes");
static_assert(alignof(ClampedRoomSource) <= 8, "ClampedRoomSource alignment must stay <= 8 bytes");
static_assert(alignof(DiffuseFieldSettings) <= 8, "DiffuseFieldSettings alignment must stay <= 8 bytes");
static_assert(alignof(Plane) <= 8, "Plane alignment must stay <= 8 bytes");
static_assert(alignof(FirstOrderMicPair) <= 8, "FirstOrderMicPair alignment must stay <= 8 bytes");

} // namespace protocodus::dsp::spatial
