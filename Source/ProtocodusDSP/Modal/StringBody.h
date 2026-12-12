#pragma once

// A coupled soundboard and air cavity. The measured A0 and T1 modes fix the
// plate and spring frequencies. Retune the pair from box dimensions and
// relative plate mass and frequency, keeping radiation and bridge residues
// on the same pair of eigenvectors.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"

#include <algorithm>
#include <cstddef>
#include <limits>

namespace protocodus::dsp::modal {

struct BodyGeometry
{
    float width, length, depth, soundhole; // metres, hole diameter
    float outline; // fraction of the bounding rectangle

    constexpr float topArea() const noexcept { return outline * width * length; }
    constexpr float volume() const noexcept { return topArea() * depth; }

    bool Valid() const noexcept
    {
        return width > 0 && length > 0 && depth > 0 && soundhole > 0 && outline > 0
            && topArea() > 0 && volume() > 0 && math::IsFinite(volume()) && math::IsFinite(soundhole);
    }

    float Helmholtz() const noexcept
    {
        if (!Valid())
            return 0.0f;
        constexpr float pi = static_cast<float>(math::kPi);
        const float radius = 0.5f * soundhole;
        const float area = pi * radius * radius;
        const float neck = 0.003f + 1.7f * radius; // 3 mm top and two flanged ends
        return 343.0f / (2.0f * pi) * math::Sqrt(area / (volume() * neck));
    }
};

struct BodyShapeMorph
{
    int a0Index = -1, t1Index = -1;
    float t1UpperHz = 0.0f;
    float a0Frequency = 1.0f, a0Level = 1.0f;
    float t1Frequency = 1.0f, t1Level = 1.0f;
    float plateFrequency = 1.0f, plateLevel = 1.0f;
    float a0BridgeLevel = 1.0f, t1BridgeLevel = 1.0f;
};

namespace detail {

struct BodyPair
{
    struct Mode
    {
        float frequency, radiation, bridge;
        bool Valid() const noexcept
        {
            return frequency > 0 && radiation > 0 && bridge > 0 && math::IsFinite(frequency)
                && math::IsFinite(radiation) && math::IsFinite(bridge);
        }
    };
    Mode low, high;
    bool Valid() const noexcept { return low.Valid() && high.Valid(); }
};

inline BodyPair CoupledBodyPair(float plate, float spring, float hole, float depth) noexcept
{
    constexpr float twoPi = static_cast<float>(math::kTwoPi);
    const double wp = twoPi * plate, wa = twoPi * spring, wh = twoPi * hole;
    const double sum = wp * wp + wa * wa + wh * wh;
    const double product = wp * wp * wh * wh;
    const double root = math::Sqrt(std::max(sum * sum - 4.0 * product, 0.0));
    const auto mode = [&](double lambda)
    {
        // Set the hole coordinate to one and mass-normalize. Force enters
        // through the top. Radiation sums the two volume velocities.
        const double platePart = -(1.0 - lambda / (wh * wh));
        const double norm = math::Sqrt(platePart * platePart / (wa * wa) + 1.0 / (wh * wh));
        const double phiPlate = platePart / norm, phiHole = 1.0 / norm;
        const double residue = (phiPlate + phiHole) * phiPlate * depth;
        const double frequency = math::Sqrt(lambda) / twoPi;
        return BodyPair::Mode { static_cast<float>(frequency),
            static_cast<float>(math::Abs(residue) * frequency), static_cast<float>(phiPlate * phiPlate) };
    };
    return { mode(0.5 * (sum - root)), mode(0.5 * (sum + root)) };
}

} // namespace detail

// Nearest neighbour in log frequency, with lower-mode tie breaking.
// The reference is sorted by positive frequency. A measured mode keeps
// its detune even when another bank contains only a subset of the modes.
template <class Bank>
float NearestModeDetune(const Bank& reference, float frequency, float asymmetry) noexcept
{
    if (!reference.size())
        return 1.0f;
    const auto upper = std::lower_bound(reference.begin(), reference.end(), frequency,
        [](const auto& mode, float value) { return mode.frequency < value; });
    auto nearest = static_cast<std::size_t>(upper - reference.begin());
    if (nearest == reference.size())
        --nearest;
    else if (nearest > 0 && static_cast<double>(frequency) * frequency
        <= static_cast<double>(reference[nearest - 1].frequency) * reference[nearest].frequency)
        --nearest;
    const float sign = (nearest & 1) == 0 ? 1.0f : -1.0f;
    return 1.0f + sign * asymmetry / math::Sqrt(static_cast<float>(nearest + 1));
}

// Choose the strongest measured mode in each low band. Weight controls
// the precision of the three force-path magnitudes. Calibrate(frequency,
// isT1) supplies the instrument's reference tuning for those two modes.
template <class Weight, class Bank, class Calibrate>
BodyShapeMorph MorphStringBody(const Bank& bank, Calibrate calibrate,
                               const BodyGeometry& reference, const BodyGeometry& body,
                               float plateScale = 1.0f, float mass = 1.0f,
                               float splitHz = 150.0f, float upperHz = 260.0f) noexcept
{
    BodyShapeMorph morph;
    Weight lowWeight {}, highWeight {};
    float next = std::numeric_limits<float>::infinity();
    std::size_t end = 0;
    for (std::size_t i = 0; i < bank.size(); ++i)
    {
        const auto& mode = bank[i];
        // The large upper bank need only be read once, even if unsorted.
        if (mode.frequency >= upperHz)
        {
            next = std::min(next, mode.frequency);
            continue;
        }
        if (!(mode.frequency > 0.0f))
            continue;
        end = i + 1;
        const auto weight = static_cast<Weight>(math::Hypot(mode.leftReal, mode.leftImaginary))
                          + static_cast<Weight>(math::Hypot(mode.rightReal, mode.rightImaginary))
                          + static_cast<Weight>(math::Hypot(mode.upperReal, mode.upperImaginary));
        const bool low = mode.frequency < splitHz;
        auto& best = low ? lowWeight : highWeight;
        auto& index = low ? morph.a0Index : morph.t1Index;
        if (index < 0 || weight > best)
        {
            index = static_cast<int>(i);
            best = weight;
        }
    }
    if (morph.t1Index >= 0)
    {
        const float t1 = bank[static_cast<std::size_t>(morph.t1Index)].frequency;
        for (std::size_t i = 0; i < end; ++i)
            if (bank[i].frequency > t1)
                next = std::min(next, bank[i].frequency);
        // A nearby bridge mode follows its closest radiation mode in log Hz.
        morph.t1UpperHz = math::IsFinite(next) ? math::Sqrt(t1 * next) : t1;
    }

    const bool reshape = body.width != reference.width || body.length != reference.length
        || body.depth != reference.depth || body.soundhole != reference.soundhole
        || body.outline != reference.outline;
    const bool rescale = plateScale != 1.0f || mass != 1.0f;
    if (morph.a0Index < 0 || morph.t1Index < 0 || (!reshape && !rescale)
        || !reference.Valid() || !body.Valid() || !(plateScale > 0.0f && mass > 0.0f)
        || !math::IsFinite(plateScale) || !math::IsFinite(mass))
        return morph;

    // Invert the sum and product of the measured squared frequencies.
    const float a0 = calibrate(bank[static_cast<std::size_t>(morph.a0Index)].frequency, false);
    const float t1 = calibrate(bank[static_cast<std::size_t>(morph.t1Index)].frequency, true);
    const float hole = reference.Helmholtz();
    const float plate = a0 * t1 / hole;
    const float springSquared = a0 * a0 + t1 * t1 - plate * plate - hole * hole;
    if (!(springSquared > 0.0f && a0 > 0.0f && t1 > a0))
        return morph;

    const float spring = math::Sqrt(springSquared);
    const float areaRatio = body.topArea() / reference.topArea();
    const float shapedPlate = plate / areaRatio;
    const float shapedSpring = spring * math::Sqrt((body.topArea() / body.volume())
                                 / (reference.topArea() / reference.volume()));
    const float depth = body.volume() / body.topArea();
    const float newHole = body.Helmholtz();
    // The shaped pair serves both the geometry and material comparisons.
    const auto shaped = detail::CoupledBodyPair(shapedPlate, shapedSpring, newHole, depth);
    if (!shaped.Valid())
        return morph;

    if (reshape)
    {
        const auto original = detail::CoupledBodyPair(plate, spring, hole,
                                                     reference.volume() / reference.topArea());
        if (!original.Valid())
            return morph;
        morph.a0Frequency = shaped.low.frequency / original.low.frequency;
        morph.t1Frequency = shaped.high.frequency / original.high.frequency;
        morph.a0Level = shaped.low.radiation / original.low.radiation;
        morph.t1Level = shaped.high.radiation / original.high.radiation;
        const float bridge = (body.depth / reference.depth) / areaRatio;
        morph.a0BridgeLevel = bridge * shaped.low.bridge / original.low.bridge;
        morph.t1BridgeLevel = bridge * shaped.high.bridge / original.high.bridge;
        morph.plateFrequency = morph.plateLevel = 1.0f / areaRatio;
    }
    if (rescale)
    {
        const auto top = detail::CoupledBodyPair(shapedPlate * plateScale,
            shapedSpring / math::Sqrt(mass), newHole, depth);
        if (!top.Valid())
            return morph;
        morph.a0Frequency *= top.low.frequency / shaped.low.frequency;
        morph.t1Frequency *= top.high.frequency / shaped.high.frequency;
        morph.a0Level *= top.low.radiation / shaped.low.radiation;
        morph.t1Level *= top.high.radiation / shaped.high.radiation;
        morph.a0BridgeLevel *= top.low.bridge / shaped.low.bridge;
        morph.t1BridgeLevel *= top.high.bridge / shaped.high.bridge;
    }
    return morph;
}

// Torso and forearm loading add independent inverse-Q losses while the
// mechanical residues and pole frequencies remain fixed.
inline float PlayerLoadedQ(float frequency, float q, bool enabled, float participation = 1.0f) noexcept
{
    const float f2 = frequency * frequency;
    if (!enabled || !(q > 0 && participation > 0) || !math::IsFinite(f2)
        || !math::IsFinite(participation))
        return q;
    const float torso = 0.004f * f2 / (f2 + 180.0f * 180.0f)
        * (700.0f * 700.0f) / (f2 + 700.0f * 700.0f);
    const float forearm = 0.002f * f2 / (f2 + 300.0f * 300.0f)
        * (1800.0f * 1800.0f) / (f2 + 1800.0f * 1800.0f);
    return q / (1.0f + q * participation * (torso + forearm));
}

} // namespace protocodus::dsp::modal
