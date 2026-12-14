#pragma once

// Listener head-and-torso acoustic geometry:
//   - Woodworth-Schlosberg creeping-wave ear arrival path around a rigid
//     spherical head (straight line inside horizon, tangent + surface arc
//     behind horizon).
//   - Brown & Duda (1998) one-pole, one-zero spherical head-shadow model
//     and diffuse-field RMS equalisation factor.
//   - Algazi, Duda & Thompson (2002) snowman head-and-torso (HAT) shoulder
//     reflection and lower-hemisphere torso shadow.
//
// Coordinates are head-centred metres: +x right, +y front, +z up.
// Pure control-rate functions; no audio state or allocations.
//
// Extracted from Binaurel's HeadModel.{h,cpp} and TorsoModel.{h,cpp}.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"

#include <array>
#include <cstddef>

namespace protocodus::dsp::spatial {

constexpr double kSpeedOfSound = 343.0; // [spec] dry air at ~20 C (m/s)

struct Vec3
{
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

constexpr Vec3 kAhead{0.0, 1.0, 0.0}; // frontal unit vector = Direction(0, 0)

constexpr Vec3 operator+(Vec3 a, Vec3 b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
constexpr Vec3 operator-(Vec3 a, Vec3 b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
constexpr Vec3 operator*(double s, Vec3 a) noexcept { return {s * a.x, s * a.y, s * a.z}; }
constexpr Vec3 operator*(Vec3 a, double s) noexcept { return {a.x * s, a.y * s, a.z * s}; }

constexpr double Dot(Vec3 a, Vec3 b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }

inline double Length(Vec3 a) noexcept { return math::Sqrt(Dot(a, a)); }

// Unit vector along `a`, or `fallback` when `a` has negligible or non-finite length.
inline Vec3 Unit(Vec3 a, Vec3 fallback = kAhead) noexcept
{
    const double len = Length(a);
    if (!math::IsFinite(len) || !(len > 1.0e-12))
        return fallback;
    const double inv = 1.0 / len;
    return {a.x * inv, a.y * inv, a.z * inv};
}

// Unit vector for azimuth (0 ahead, +90 right, +/-180 behind) and
// elevation (+90 overhead), both in degrees.
inline Vec3 Direction(double azimuthDeg, double elevationDeg) noexcept
{
    if (!math::IsFinite(azimuthDeg) || !math::IsFinite(elevationDeg))
        return kAhead;
    constexpr double kDegree = math::kPi / 180.0;
    const double a = azimuthDeg * kDegree;
    const double e = elevationDeg * kDegree;
    double sa = 0.0, ca = 0.0, se = 0.0, ce = 0.0;
    math::SinCos(a, sa, ca);
    math::SinCos(e, se, ce);
    return {ce * sa, ce * ca, se};
}

// Rotates the centre unit direction `u` (at `azimuthDeg`) by `angleDeg` about
// the vertical plane through it: positive moves toward the listener's right of
// the centre as seen facing it, and stays well-defined overhead.
inline Vec3 Spread(Vec3 u, double azimuthDeg, double angleDeg) noexcept
{
    if (!math::IsFinite(azimuthDeg) || !math::IsFinite(angleDeg))
        return u;
    constexpr double kDegree = math::kPi / 180.0;
    const double a = azimuthDeg * kDegree;
    const double t = angleDeg * kDegree;
    double sa = 0.0, ca = 0.0, st = 0.0, ct = 0.0;
    math::SinCos(a, sa, ca);
    math::SinCos(t, st, ct);
    // Horizontal unit vector to the right of azimuthDeg is orthogonal to u at every elevation.
    const Vec3 right{ca, -sa, 0.0};
    return ct * u + st * right;
}

namespace detail {

// [reported] Algazi, Avendano & Duda (2001), JAES 49(6), p. 476: mean optimum
// effective head radius over 25 CIPIC subjects (also the KEMAR fit), metres.
constexpr double kAverageHeadRadius = 0.087;

// [reported] Brown & Duda (1998), IEEE TSAP 6(5), eq. (6): ears set back 10 deg
// from the interaural diameter, at +/-100 deg azimuth.
constexpr double kEarAzimuthDeg = 100.0;

// [reported] Brown & Duda (1998), IEEE TSAP 6(5), eq. (5): spherical head-shadow
// minimum high-frequency factor and minimum-shadow incidence angle (deg).
constexpr double kHeadShadowAlphaMin = 0.1;
constexpr double kHeadShadowThetaMinDeg = 150.0;

// [reported] Algazi, Duda, Duraiswami, Gumerov & Tang (2002), JASA 112(5) &
// Algazi, Duda & Thompson (AES 113th Convention 2002): KEMAR snowman torso
// sphere (16.9 cm radius, 1.7 cm behind head, below 5.3 cm neck).
constexpr double kTorsoRadius = 0.169;
constexpr double kNeckHeight = 0.053;
constexpr double kTorsoBack = 0.017;

// [reported] Algazi, Duda & Thompson (2002) HAT model: KEMAR torso reflection gain.
constexpr double kTorsoReflectionGain = 0.3;

// [estimate] Binaurel shoulder-rim fade-in fraction of torso radius to prevent
// clicks as a moving source crosses the torso rim.
constexpr double kTorsoRimFadeFraction = 0.25;

inline std::size_t SanitizeEarIndex(int ear) noexcept
{
    return ear <= 0 ? 0u : 1u;
}

} // namespace detail

struct Head
{
    double radius = 0.0;                  // effective sphere radius, m
    std::array<Vec3, 2> ears{};           // left (0), right (1) on the sphere, m
    Vec3 torsoCentre{};                   // snowman torso centre below the head, m
    double torsoRadius = 0.0;             // snowman torso radius, m
    std::array<double, 2> frontalDistance{}; // ear distance to 1 m frontal ref (kAhead), m
};

// Construct an adult spherical head-and-torso model scaled by `scale`
// (scale = 1.0 is average adult / KEMAR; clamped to [0.5, 2.0]).
inline Head MakeHead(double scale = 1.0) noexcept
{
    const double s = math::IsFinite(scale) ? math::Clamp(scale, 0.5, 2.0) : 1.0;
    Head head;
    head.radius = detail::kAverageHeadRadius * s;
    for (int ear = 0; ear < 2; ++ear)
    {
        const double side = (ear == 0) ? -1.0 : 1.0;
        head.ears[static_cast<std::size_t>(ear)] =
            head.radius * Direction(side * detail::kEarAzimuthDeg, 0.0);
    }
    head.torsoRadius = detail::kTorsoRadius;
    head.torsoCentre = {0.0, -detail::kTorsoBack,
                        -(head.radius + detail::kNeckHeight + detail::kTorsoRadius)};
    for (int ear = 0; ear < 2; ++ear)
    {
        const auto idx = static_cast<std::size_t>(ear);
        head.frontalDistance[idx] = Length(kAhead - head.ears[idx]);
    }
    return head;
}

// Sound arriving at one ear from a point source.
struct EarPath
{
    double delay = 0.0;     // s, propagation beyond (r - a) from head surface
    double gain = 1.0;      // spherical spreading, 1.0 at 1 m ahead (kAhead)
    double incidence = 0.0; // rad, angle at head centre between ear axis and source
};

// Woodworth-Schlosberg creeping-wave path from `source` to `ear` (0 = left, 1 = right).
inline EarPath ComputeEarPath(const Head& head, Vec3 source, int ear) noexcept
{
    EarPath path;
    const double a = head.radius;
    if (!math::IsFinite(a) || !(a > 0.0))
        return path;

    const auto earIdx = detail::SanitizeEarIndex(ear);
    const double rawLen = Length(source);
    const Vec3 u = Unit(source, kAhead);
    const double r = (math::IsFinite(rawLen) && rawLen >= 1.05 * a) ? rawLen : 1.05 * a;
    const Vec3 e = (1.0 / a) * head.ears[earIdx];

    const double cosGamma = math::Clamp(Dot(u, e), -1.0, 1.0);
    const double gamma = math::Acos(cosGamma);
    // Ear sees the source directly up to the horizon tangent angle acos(a / r).
    const double horizon = math::Acos(math::Clamp(a / r, -1.0, 1.0));

    const double straight = math::Sqrt(math::Max(0.0, r * r + a * a - 2.0 * a * r * cosGamma));
    const double around = (gamma <= horizon)
                              ? straight
                              : math::Sqrt(math::Max(0.0, r * r - a * a)) + a * (gamma - horizon);

    path.delay = (around - (r - a)) / kSpeedOfSound;
    path.gain = (straight > 1.0e-12) ? (head.frontalDistance[earIdx] / straight) : 1.0;
    path.incidence = gamma;
    return path;
}

// Spherical spreading at one ear relative to a source in the same direction at
// `measuredDistance` (e.g. 1.2 m HRTF measurement distance), normalised to 1 at 1 m ahead.
inline double SpreadingFrom(const Head& head, Vec3 source, int ear,
                            double measuredDistance) noexcept
{
    const double a = head.radius;
    if (!math::IsFinite(a) || !(a > 0.0) || !math::IsFinite(measuredDistance) ||
        !(measuredDistance > 1.05 * a))
    {
        return 1.0;
    }
    const auto earIdx = detail::SanitizeEarIndex(ear);
    const Vec3 e = head.ears[earIdx];
    const double rawLen = Length(source);
    const Vec3 u = Unit(source, kAhead);
    const double r = (math::IsFinite(rawLen) && rawLen >= 1.05 * a) ? rawLen : 1.05 * a;

    const double denomAhead = head.frontalDistance[earIdx];
    const double denomCur = Length(r * u - e);
    if (!(denomAhead > 1.0e-12) || !(denomCur > 1.0e-12))
        return 1.0;
    const double unity = Length(measuredDistance * kAhead - e) / denomAhead;
    if (!(unity > 1.0e-12))
        return 1.0;
    return Length(measuredDistance * u - e) / denomCur / unity;
}

// Brown & Duda (1998) eq. (3): high-frequency factor alpha(incidence) falling
// from 2 (+6 dB facing the ear) to alpha_min at theta_min.
inline double HeadShadowAlpha(double incidenceRadians) noexcept
{
    if (!math::IsFinite(incidenceRadians))
        return 1.0;
    constexpr double kDegree = math::kPi / 180.0;
    const double thetaDeg = math::Clamp(incidenceRadians, 0.0, math::kPi) / kDegree;
    return (1.0 + detail::kHeadShadowAlphaMin * 0.5) +
           (1.0 - detail::kHeadShadowAlphaMin * 0.5) *
               math::Cos(thetaDeg / detail::kHeadShadowThetaMinDeg * math::kPi);
}

// Brown & Duda (1998) one-pole, one-zero head shadow corner frequency: c / (pi * a).
inline double HeadShadowCornerHz(const Head& head) noexcept
{
    if (!math::IsFinite(head.radius) || !(head.radius > 0.0))
        return 0.0;
    return kSpeedOfSound / (math::kPi * head.radius);
}

// RMS of HeadShadowAlpha over all directions of arrival on the sphere
// (density sin(gamma) / 2, 360-step midpoint quadrature). Dividing by this
// equalises the head shadow to a diffuse field.
inline double HeadShadowDiffuseAlpha() noexcept
{
    constexpr int kSteps = 360;
    double sum = 0.0;
    for (int i = 0; i < kSteps; ++i)
    {
        const double gamma = (i + 0.5) * math::kPi / kSteps;
        const double alpha = HeadShadowAlpha(gamma);
        sum += alpha * alpha * math::Sin(gamma) * 0.5 * math::kPi / kSteps;
    }
    return math::Sqrt(sum);
}

// Incidence angle (rad) where HeadShadowAlpha == 1 (flat response, HAT model eq. (5)).
inline double HeadShadowFlatIncidence() noexcept
{
    constexpr double kDegree = math::kPi / 180.0;
    return detail::kHeadShadowThetaMinDeg * kDegree *
           (0.5 + math::Asin(detail::kHeadShadowAlphaMin / (2.0 - detail::kHeadShadowAlphaMin)) /
                      math::kPi);
}

// Shoulder/torso reflection reaching one ear, relative to direct sound.
struct TorsoReflection
{
    double delay = 0.0; // s after direct sound
    double gain = 0.0;  // relative amplitude (0 when source is below torso crown or off rim)
};

// Algazi, Duda & Thompson (2002) HAT model shoulder reflection for sources above
// the snowman torso crown, with smooth rim fade-in over the outer 25% of radius.
// Retains the continuous post-rim reflection delay (with gain == 0) whenever
// source.z > top so a smoothed reflection gain does not step its delay across the rim.
inline TorsoReflection ComputeTorsoReflection(const Head& head, Vec3 source, int ear) noexcept
{
    TorsoReflection t;
    if (!math::IsFinite(head.torsoRadius) || !(head.torsoRadius > 0.0) ||
        !math::IsFinite(source.x) || !math::IsFinite(source.y) || !math::IsFinite(source.z))
    {
        return t;
    }
    const auto earIdx = detail::SanitizeEarIndex(ear);
    const Vec3 e = head.ears[earIdx];
    const double top = head.torsoCentre.z + head.torsoRadius;
    if (source.z <= top)
        return t;

    const Vec3 image{source.x, source.y, 2.0 * top - source.z};
    const double denomZ = image.z - e.z;
    if (math::Abs(denomZ) < 1.0e-12)
        return t;

    const Vec3 point = e + ((top - e.z) / denomZ) * (image - e);
    const double dx = point.x - head.torsoCentre.x;
    const double dy = point.y - head.torsoCentre.y;
    const double radial = math::Sqrt(dx * dx + dy * dy);
    const double edge = math::Clamp(
        (head.torsoRadius - radial) / (detail::kTorsoRimFadeFraction * head.torsoRadius), 0.0, 1.0);

    const double direct = Length(source - e);
    const double reflected = Length(image - e);
    if (!(reflected > 1.0e-12))
        return t;

    t.delay = math::Max(0.0, (reflected - direct) / kSpeedOfSound);
    t.gain = detail::kTorsoReflectionGain * edge * direct / reflected;
    return t;
}

// Algazi, Duda & Thompson (2002) HAT eqs. (8)-(9) torso shadow high-frequency
// factor on sources below the ear-to-torso tangent cone (1.0 outside shadow cone).
inline double TorsoShadowAlpha(const Head& head, Vec3 source, int ear) noexcept
{
    if (!math::IsFinite(head.torsoRadius) || !(head.torsoRadius > 0.0) ||
        !math::IsFinite(source.x) || !math::IsFinite(source.y) || !math::IsFinite(source.z))
    {
        return 1.0;
    }
    const auto earIdx = detail::SanitizeEarIndex(ear);
    const Vec3 e = head.ears[earIdx];
    const Vec3 d = e - head.torsoCentre;
    const double reach = Length(d);
    const Vec3 toSource = source - e;
    const double srcLen = Length(toSource);
    if (!(reach > head.torsoRadius) || !(srcLen > 1.0e-12))
        return 1.0;

    const double cosZeta = math::Clamp(Dot(d, toSource) / (reach * srcLen), -1.0, 1.0);
    const double zeta = math::Acos(cosZeta);
    const double edge = 0.5 * math::kPi + math::Acos(math::Clamp(head.torsoRadius / reach, -1.0, 1.0));
    if (zeta <= edge)
        return 1.0;

    const double span = math::kPi - edge;
    if (!(span > 1.0e-12))
        return 1.0;
    const double flat = HeadShadowFlatIncidence();
    return HeadShadowAlpha(flat + (math::kPi - flat) * (zeta - edge) / span);
}

// Torso shadow filter corner frequency: c / (pi * torsoRadius).
inline double TorsoShadowCornerHz(const Head& head) noexcept
{
    if (!math::IsFinite(head.torsoRadius) || !(head.torsoRadius > 0.0))
        return 0.0;
    return kSpeedOfSound / (math::kPi * head.torsoRadius);
}

static_assert(alignof(Vec3) <= 8, "Vec3 alignment must stay <= 8 bytes");
static_assert(alignof(Head) <= 8, "Head alignment must stay <= 8 bytes");
static_assert(alignof(EarPath) <= 8, "EarPath alignment must stay <= 8 bytes");
static_assert(alignof(TorsoReflection) <= 8, "TorsoReflection alignment must stay <= 8 bytes");

} // namespace protocodus::dsp::spatial
