#pragma once

// Structure-of-arrays (SoA) SIMD modal resonator bank and rate-invariant
// resonator utilities:
//   - ResonatorDenominatorAt / RateInvariantResonatorGain: Maremba sample-rate-
//     invariant 2-pole resonator peak scaling.
//   - ModalBank<MaxModes, Lanes, MaxCoordinates>: lanes=4 or lanes=8 SoA
//     transposed DF-II resonator bank (b0*(1 - z^-2) / (1 + a1*z^-1 + a2*z^-2))
//     with Float4 excitation/pull + Double2 recursive state, RunModesPrecise
//     full-FP64 Nyquist-tail mode, GroupKind Sounding/Resting/Unheard run-skipping,
//     and phase-preserving retune.
//
// Zero cmath/cstring/vector, alignof <= 8.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace protocodus::dsp::modal {

// Magnitude of the 2-pole denominator 1 - 2r cos(w) z^-1 + r^2 z^-2 at z = e^(jw).
// A resonator y = c*y1 - s*y2 + b*x has gain b / ResonatorDenominatorAt(r, w) at
// its center frequency.
inline double ResonatorDenominatorAt(double radius, double omega) noexcept
{
    return (1.0 - radius) * math::Sqrt(1.0 - 2.0 * radius * math::Cos(2.0 * omega) + radius * radius);
}

// Input gain b for a 2-pole resonator at (r, w) that reproduces the center gain
// that `bAtRef` had at `(rRef, wRef)` (same center frequency and Q).
inline double RateInvariantResonatorGain(double bAtRef, double rRef, double wRef,
                                         double radius, double omega) noexcept
{
    const double denRef = ResonatorDenominatorAt(rRef, wRef);
    if (!(denRef > 0.0))
        return bAtRef;
    return bAtRef * ResonatorDenominatorAt(radius, omega) / denRef;
}

// Phase-preserving state retuning for direct-form 2-pole resonator (y1, y2)
// when pole radius or angular frequency changes.
inline void RetuneDirectResonatorState(double y1, double& y2,
                                       double rOld, double wOld,
                                       double rNew, double wNew) noexcept
{
    const double sinOld = math::Sin(wOld);
    if (!(rNew > 0.0) || !(rOld > 0.0) || math::Abs(sinOld) < 1.0e-12)
        return;
    const double cosOld = math::Cos(wOld);
    const double cosNew = math::Cos(wNew);
    const double k = math::Sin(wNew) / sinOld;
    y2 = (y1 * cosNew + (rOld * y2 - y1 * cosOld) * k) / rNew;
}

// Phase-independent squared amplitude of y[n] = A r^n cos(wn + phi).
inline double DirectResonatorEnergy(double y1, double y2, double c, double s, double sinW) noexcept
{
    const double q = y1 * y1 - c * y1 * y2 + s * y2 * y2;
    return q / (sinW * sinW);
}

// Transposed DF-II biquad coefficients for a modal band-pass resonator
// H(z) = b0 * (1 - z^-2) / (1 + a1 z^-1 + a2 z^-2) from frequency (Hz) and T60 (s).
inline void ModalResonatorPoles(double frequencyHz, double t60Seconds, double sampleRate,
                                double& outRadius, double& outOmega,
                                double& outA1, double& outA2) noexcept
{
    if (!(sampleRate > 0.0) || !(frequencyHz > 0.0) || frequencyHz >= 0.495 * sampleRate)
    {
        outRadius = 0.0;
        outOmega = 0.0;
        outA1 = 0.0;
        outA2 = 0.0;
        return;
    }
    const double clampedT60 = math::Max(1.0e-5, t60Seconds);
    // -ln(1000) = -6.907755278982137 for -60 dB decay over t60Seconds.
    outRadius = math::Exp(-6.907755278982137 / (clampedT60 * sampleRate));
    outOmega = math::kTwoPi * frequencyHz / sampleRate;
    outA1 = -2.0 * outRadius * math::Cos(outOmega);
    outA2 = outRadius * outRadius;
}

enum class GroupKind : std::uint8_t
{
    Sounding = 0, // at least one mode in group has nonzero readout: update state + sum readout
    Resting = 1,  // zero readout now, but may be unmuted later: advance state, skip readout sum
    Unheard = 2   // permanently unheard: skip state update and readout completely
};

// SoA SIMD modal resonator bank (Lanes = 4 or 8) with:
// - Single-precision shape matrix for compact L1-friendly Float4 excitation/pull
// - Double-precision recursive DF-II state (a1, a2, s1, s2) in Double2 lanes
// - RunModesPrecise() full-double path eliminating float preload deadbands on tails
// - GroupKind run-skipping (Sounding / Resting / Unheard)
// - Phase-preserving per-mode or bank-wide retuning
template <std::size_t MaxModes, std::size_t Lanes = 8, std::size_t MaxCoordinates = 10>
class ModalBank
{
    static_assert(MaxModes >= 1, "MaxModes must be >= 1");
    static_assert(Lanes == 4 || Lanes == 8, "Lanes must be 4 or 8");
    static_assert(MaxCoordinates >= 1, "MaxCoordinates must be >= 1");

public:
    static constexpr std::size_t kMaxModes = MaxModes;
    static constexpr std::size_t kLanes = Lanes;
    static constexpr std::size_t kMaxCoordinates = MaxCoordinates;
    static constexpr std::size_t kCapacity = ((MaxModes + Lanes - 1) / Lanes) * Lanes;
    static constexpr std::size_t kGroups = kCapacity / Lanes;

    struct Group
    {
        std::array<double, Lanes> a1 {};
        std::array<double, Lanes> a2 {};
        std::array<double, Lanes> s1 {};
        std::array<double, Lanes> s2 {};
        std::array<double, Lanes> left {};
        std::array<double, Lanes> right {};
        std::array<double, Lanes> radius {};
        std::array<double, Lanes> omega {};
        std::array<float, Lanes> s1Float {};
    };

    ModalBank() noexcept { ClearAll(); }

    void ClearAll() noexcept
    {
        for (Group& g : groups_)
            g = Group {};
        for (auto& row : shape_)
            row.fill(0.0f);
        heard_.fill(false);
        groupKind_.fill(GroupKind::Unheard);
        runEnd_.fill(static_cast<std::uint16_t>(kGroups));
        modeCount_ = 0;
        activeCoordinates_ = 0;
        activeGroups_ = 0;
        silent_ = true;
    }

    void Reset() noexcept
    {
        for (Group& g : groups_)
        {
            g.s1.fill(0.0);
            g.s2.fill(0.0);
            g.s1Float.fill(0.0f);
        }
        silent_ = true;
    }

    void SetActiveDimensions(std::size_t numModes, std::size_t numCoordinates) noexcept
    {
        modeCount_ = math::Min(numModes, MaxModes);
        activeCoordinates_ = math::Min(numCoordinates, MaxCoordinates);
        activeGroups_ = (modeCount_ + Lanes - 1) / Lanes;
    }

    // Installs one mode's coefficients in transposed DF-II form.
    // `participation` has `activeCoordinates_` (or up to MaxCoordinates) entries.
    void SetMode(std::size_t index, double b0, double a1Value, double a2Value,
                 const double* participation, std::size_t numCoords,
                 double radiatesLeft, double radiatesRight,
                 double radius = 0.0, double omega = 0.0, bool heard = true) noexcept
    {
        if (index >= MaxModes)
            return;
        if (index >= modeCount_)
        {
            modeCount_ = index + 1;
            activeGroups_ = (modeCount_ + Lanes - 1) / Lanes;
        }
        const std::size_t coords = math::Min(numCoords, MaxCoordinates);
        if (coords > activeCoordinates_)
            activeCoordinates_ = coords;

        const double root = b0 > 0.0 ? math::Sqrt(b0) : 0.0;
        for (std::size_t c = 0; c < coords; ++c)
            shape_[c][index] = static_cast<float>(root * (participation != nullptr ? participation[c] : 0.0));
        for (std::size_t c = coords; c < MaxCoordinates; ++c)
            shape_[c][index] = 0.0f;

        Group& g = groups_[index / Lanes];
        const std::size_t lane = index % Lanes;
        g.a1[lane] = a1Value;
        g.a2[lane] = a2Value;
        g.left[lane] = root * radiatesLeft;
        g.right[lane] = root * radiatesRight;
        if (radius > 0.0 && omega > 0.0)
        {
            g.radius[lane] = radius;
            g.omega[lane] = omega;
        }
        else if (a2Value > 0.0 && a2Value < 1.0)
        {
            const double r = math::Sqrt(a2Value);
            const double cosW = math::Clamp(-a1Value / (2.0 * r), -1.0, 1.0);
            g.radius[lane] = r;
            g.omega[lane] = math::Acos(cosW);
        }
        else
        {
            g.radius[lane] = 0.0;
            g.omega[lane] = 0.0;
        }
        heard_[index] = heard && (g.left[lane] != 0.0 || g.right[lane] != 0.0);
    }

    // Convenience setup from frequency (Hz), T60 (s), and sampleRate (Hz).
    void ConfigureMode(std::size_t index, double frequencyHz, double t60Seconds, double sampleRate,
                       double b0, const double* participation, std::size_t numCoords,
                       double radiatesLeft, double radiatesRight, bool heard = true) noexcept
    {
        double r = 0.0;
        double w = 0.0;
        double a1 = 0.0;
        double a2 = 0.0;
        ModalResonatorPoles(frequencyHz, t60Seconds, sampleRate, r, w, a1, a2);
        SetMode(index, (r > 0.0 ? b0 : 0.0), a1, a2, participation, numCoords,
                radiatesLeft, radiatesRight, r, w, heard && r > 0.0);
    }

    // Classifies each group into Sounding / Resting / Unheard and precomputes
    // contiguous run endpoints. `keepRestingGroups` (optional, length >= activeGroups_)
    // marks non-sounding groups as Resting (state kept alive) instead of Unheard.
    void FinalizeGroups(const bool* keepRestingGroups = nullptr) noexcept
    {
        for (std::size_t g = 0; g < activeGroups_; ++g)
        {
            bool anySounding = false;
            for (std::size_t l = 0; l < Lanes; ++l)
            {
                const std::size_t idx = g * Lanes + l;
                if (idx < modeCount_ && heard_[idx])
                {
                    anySounding = true;
                    break;
                }
            }
            if (anySounding)
            {
                groupKind_[g] = GroupKind::Sounding;
            }
            else if (keepRestingGroups != nullptr && keepRestingGroups[g])
            {
                groupKind_[g] = GroupKind::Resting;
            }
            else
            {
                groupKind_[g] = GroupKind::Unheard;
                groups_[g].s1.fill(0.0);
                groups_[g].s2.fill(0.0);
                groups_[g].s1Float.fill(0.0f);
            }
        }
        for (std::size_t g = activeGroups_; g < kGroups; ++g)
            groupKind_[g] = GroupKind::Unheard;

        for (std::size_t gi = activeGroups_; gi > 0; --gi)
        {
            const std::size_t g = gi - 1;
            const bool mergeNext = (g + 1 < activeGroups_) && (groupKind_[g + 1] == groupKind_[g]);
            runEnd_[g] = mergeNext ? runEnd_[g + 1] : static_cast<std::uint16_t>(g + 1);
        }
    }

    // Phase- and amplitude-preserving retuning of one mode's poles in transposed DF-II.
    void RetuneMode(std::size_t index, double newRadius, double newOmega) noexcept
    {
        if (index >= modeCount_)
            return;
        Group& g = groups_[index / Lanes];
        const std::size_t lane = index % Lanes;
        const double rOld = g.radius[lane];
        const double wOld = g.omega[lane];
        const double rNew = math::Clamp(newRadius, 0.0, 0.999999999);
        const double wNew = math::Clamp(newOmega, 1.0e-9, 0.98 * math::kPi);

        g.a1[lane] = -2.0 * rNew * math::Cos(wNew);
        g.a2[lane] = rNew * rNew;
        g.radius[lane] = rNew;
        g.omega[lane] = wNew;

        const double sinOld = math::Sin(wOld);
        if (rOld > 0.0 && rNew > 0.0 && math::Abs(sinOld) >= 1.0e-12)
        {
            const double s1 = g.s1[lane];
            const double s2Old = g.s2[lane];
            const double aSinPhi = (-s2Old / rOld - s1 * math::Cos(wOld)) / sinOld;
            g.s2[lane] = -rNew * (s1 * math::Cos(wNew) + aSinPhi * math::Sin(wNew));
        }
    }

    // Fast SIMD step: Float4 shape excitation/pull + Double2 DF-II state update.
    void Process(const double* force, double& outLeft, double& outRight,
                 double* outPull = nullptr) noexcept
    {
        outLeft = 0.0;
        outRight = 0.0;
        if (outPull != nullptr)
        {
            for (std::size_t c = 0; c < activeCoordinates_; ++c)
                outPull[c] = 0.0;
        }
        if (activeGroups_ == 0 || force == nullptr)
            return;

        if (silent_)
        {
            bool anyForce = false;
            for (std::size_t c = 0; c < activeCoordinates_; ++c)
            {
                if (force[c] != 0.0)
                {
                    anyForce = true;
                    break;
                }
            }
            if (!anyForce)
                return;
            silent_ = false;
        }

        constexpr std::size_t kDoubleVecs = Lanes / 2;
        constexpr std::size_t kFloatVecs = Lanes / 4;
        std::array<math::Double2, kDoubleVecs> accLeft {};
        std::array<math::Double2, kDoubleVecs> accRight {};
        for (std::size_t v = 0; v < kDoubleVecs; ++v)
        {
            accLeft[v] = math::Double2::Splat(0.0);
            accRight[v] = math::Double2::Splat(0.0);
        }

        std::array<math::Float4, kFloatVecs> pullAcc[MaxCoordinates] {};
        if (outPull != nullptr)
        {
            for (std::size_t c = 0; c < activeCoordinates_; ++c)
                for (std::size_t v = 0; v < kFloatVecs; ++v)
                    pullAcc[c][v] = math::Float4::Splat(0.0f);
        }

        std::array<math::Float4, MaxCoordinates> forceF4 {};
        for (std::size_t c = 0; c < activeCoordinates_; ++c)
            forceF4[c] = math::Float4::Splat(static_cast<float>(force[c]));

        std::size_t g = 0;
        while (g < activeGroups_)
        {
            const GroupKind kind = groupKind_[g];
            const std::size_t end = runEnd_[g];
            if (kind == GroupKind::Unheard)
            {
                g = end;
                continue;
            }

            const bool sounding = (kind == GroupKind::Sounding);
            for (; g < end; ++g)
            {
                const std::size_t base = g * Lanes;
                std::array<math::Float4, kFloatVecs> sumF {};
                for (std::size_t v = 0; v < kFloatVecs; ++v)
                    sumF[v] = math::Float4::Splat(0.0f);
                for (std::size_t c = 0; c < activeCoordinates_; ++c)
                {
                    const float* row = shape_[c].data() + base;
                    const math::Float4 fc = forceF4[c];
                    for (std::size_t v = 0; v < kFloatVecs; ++v)
                        sumF[v] = math::MulAdd(sumF[v], math::Float4::Load(row + 4 * v), fc);
                }

                Group& grp = groups_[g];
                for (std::size_t fv = 0; fv < kFloatVecs; ++fv)
                {
                    const math::Float4 sf = sumF[fv];
                    const math::Double2 sumLo = math::Double2::Of(static_cast<double>(sf[0]),
                                                                  static_cast<double>(sf[1]));
                    const math::Double2 sumHi = math::Double2::Of(static_cast<double>(sf[2]),
                                                                  static_cast<double>(sf[3]));

                    const std::size_t dIdx0 = 2 * fv;
                    const std::size_t dIdx1 = dIdx0 + 1;

                    const math::Double2 s1_0 = math::Double2::Load(grp.s1.data() + 2 * dIdx0);
                    const math::Double2 s1_1 = math::Double2::Load(grp.s1.data() + 2 * dIdx1);
                    const math::Double2 s2_0 = math::Double2::Load(grp.s2.data() + 2 * dIdx0);
                    const math::Double2 s2_1 = math::Double2::Load(grp.s2.data() + 2 * dIdx1);
                    const math::Double2 a1_0 = math::Double2::Load(grp.a1.data() + 2 * dIdx0);
                    const math::Double2 a1_1 = math::Double2::Load(grp.a1.data() + 2 * dIdx1);
                    const math::Double2 a2_0 = math::Double2::Load(grp.a2.data() + 2 * dIdx0);
                    const math::Double2 a2_1 = math::Double2::Load(grp.a2.data() + 2 * dIdx1);

                    const math::Double2 y0 = sumLo + s1_0;
                    const math::Double2 y1 = sumHi + s1_1;
                    const math::Double2 n0 = math::MulSub(s2_0, a1_0, y0);
                    const math::Double2 n1 = math::MulSub(s2_1, a1_1, y1);
                    math::MulSub(-sumLo, a2_0, y0).Store(grp.s2.data() + 2 * dIdx0);
                    math::MulSub(-sumHi, a2_1, y1).Store(grp.s2.data() + 2 * dIdx1);
                    n0.Store(grp.s1.data() + 2 * dIdx0);
                    n1.Store(grp.s1.data() + 2 * dIdx1);

                    const math::Float4 s1Pack = math::Float4::Of(
                        static_cast<float>(n0[0]), static_cast<float>(n0[1]),
                        static_cast<float>(n1[0]), static_cast<float>(n1[1]));
                    s1Pack.Store(grp.s1Float.data() + 4 * fv);

                    if (sounding)
                    {
                        accLeft[dIdx0] = math::MulAdd(accLeft[dIdx0],
                            math::Double2::Load(grp.left.data() + 2 * dIdx0), y0);
                        accLeft[dIdx1] = math::MulAdd(accLeft[dIdx1],
                            math::Double2::Load(grp.left.data() + 2 * dIdx1), y1);
                        accRight[dIdx0] = math::MulAdd(accRight[dIdx0],
                            math::Double2::Load(grp.right.data() + 2 * dIdx0), y0);
                        accRight[dIdx1] = math::MulAdd(accRight[dIdx1],
                            math::Double2::Load(grp.right.data() + 2 * dIdx1), y1);
                    }
                }

                if (sounding && outPull != nullptr)
                {
                    for (std::size_t c = 0; c < activeCoordinates_; ++c)
                    {
                        const float* row = shape_[c].data() + base;
                        for (std::size_t fv = 0; fv < kFloatVecs; ++fv)
                        {
                            const math::Float4 s1f = math::Float4::Load(grp.s1Float.data() + 4 * fv);
                            pullAcc[c][fv] = math::MulAdd(pullAcc[c][fv],
                                math::Float4::Load(row + 4 * fv), s1f);
                        }
                    }
                }
            }
        }

        for (std::size_t v = 0; v < kDoubleVecs; ++v)
        {
            outLeft += math::Sum(accLeft[v]);
            outRight += math::Sum(accRight[v]);
        }
        if (outPull != nullptr)
        {
            for (std::size_t c = 0; c < activeCoordinates_; ++c)
            {
                double sum = 0.0;
                for (std::size_t v = 0; v < kFloatVecs; ++v)
                {
                    const math::Float4 p = pullAcc[c][v];
                    sum += (static_cast<double>(p[0]) + static_cast<double>(p[1]))
                         + (static_cast<double>(p[2]) + static_cast<double>(p[3]));
                }
                outPull[c] = sum;
            }
        }
    }

    // Full double-precision step (RunModesPrecise): widens single-precision
    // shapes to Double2 before summing excitation and pull. Eliminates the ~1e-7
    // float preload rounding floor so quiet Nyquist tails decay cleanly to sleep.
    void RunModesPrecise(const double* force, double& outLeft, double& outRight,
                         double* outPull = nullptr) noexcept
    {
        outLeft = 0.0;
        outRight = 0.0;
        if (outPull != nullptr)
        {
            for (std::size_t c = 0; c < activeCoordinates_; ++c)
                outPull[c] = 0.0;
        }
        if (activeGroups_ == 0 || force == nullptr)
            return;

        if (silent_)
        {
            bool anyForce = false;
            for (std::size_t c = 0; c < activeCoordinates_; ++c)
            {
                if (force[c] != 0.0)
                {
                    anyForce = true;
                    break;
                }
            }
            if (!anyForce)
                return;
            silent_ = false;
        }

        constexpr std::size_t kDoubleVecs = Lanes / 2;
        std::array<math::Double2, kDoubleVecs> accLeft {};
        std::array<math::Double2, kDoubleVecs> accRight {};
        for (std::size_t v = 0; v < kDoubleVecs; ++v)
        {
            accLeft[v] = math::Double2::Splat(0.0);
            accRight[v] = math::Double2::Splat(0.0);
        }

        std::array<math::Double2, kDoubleVecs> pullAcc[MaxCoordinates] {};
        if (outPull != nullptr)
        {
            for (std::size_t c = 0; c < activeCoordinates_; ++c)
                for (std::size_t v = 0; v < kDoubleVecs; ++v)
                    pullAcc[c][v] = math::Double2::Splat(0.0);
        }

        std::array<math::Double2, MaxCoordinates> forceD2 {};
        for (std::size_t c = 0; c < activeCoordinates_; ++c)
            forceD2[c] = math::Double2::Splat(force[c]);

        std::size_t g = 0;
        while (g < activeGroups_)
        {
            const GroupKind kind = groupKind_[g];
            const std::size_t end = runEnd_[g];
            if (kind == GroupKind::Unheard)
            {
                g = end;
                continue;
            }

            const bool sounding = (kind == GroupKind::Sounding);
            for (; g < end; ++g)
            {
                const std::size_t base = g * Lanes;
                std::array<math::Double2, kDoubleVecs> sumD {};
                for (std::size_t v = 0; v < kDoubleVecs; ++v)
                    sumD[v] = math::Double2::Splat(0.0);

                for (std::size_t c = 0; c < activeCoordinates_; ++c)
                {
                    const float* row = shape_[c].data() + base;
                    const math::Double2 fc = forceD2[c];
                    for (std::size_t v = 0; v < kDoubleVecs; ++v)
                    {
                        const math::Double2 sh = math::Double2::Of(
                            static_cast<double>(row[2 * v]),
                            static_cast<double>(row[2 * v + 1]));
                        sumD[v] = math::MulAdd(sumD[v], sh, fc);
                    }
                }

                Group& grp = groups_[g];
                for (std::size_t v = 0; v < kDoubleVecs; ++v)
                {
                    const math::Double2 s1 = math::Double2::Load(grp.s1.data() + 2 * v);
                    const math::Double2 s2 = math::Double2::Load(grp.s2.data() + 2 * v);
                    const math::Double2 a1 = math::Double2::Load(grp.a1.data() + 2 * v);
                    const math::Double2 a2 = math::Double2::Load(grp.a2.data() + 2 * v);

                    const math::Double2 y = sumD[v] + s1;
                    const math::Double2 next = math::MulSub(s2, a1, y);
                    math::MulSub(-sumD[v], a2, y).Store(grp.s2.data() + 2 * v);
                    next.Store(grp.s1.data() + 2 * v);
                    grp.s1Float[2 * v] = static_cast<float>(next[0]);
                    grp.s1Float[2 * v + 1] = static_cast<float>(next[1]);

                    if (sounding)
                    {
                        accLeft[v] = math::MulAdd(accLeft[v],
                            math::Double2::Load(grp.left.data() + 2 * v), y);
                        accRight[v] = math::MulAdd(accRight[v],
                            math::Double2::Load(grp.right.data() + 2 * v), y);
                    }
                }

                if (sounding && outPull != nullptr)
                {
                    for (std::size_t c = 0; c < activeCoordinates_; ++c)
                    {
                        const float* row = shape_[c].data() + base;
                        for (std::size_t v = 0; v < kDoubleVecs; ++v)
                        {
                            const math::Double2 sh = math::Double2::Of(
                                static_cast<double>(row[2 * v]),
                                static_cast<double>(row[2 * v + 1]));
                            const math::Double2 s1 = math::Double2::Load(grp.s1.data() + 2 * v);
                            pullAcc[c][v] = math::MulAdd(pullAcc[c][v], sh, s1);
                        }
                    }
                }
            }
        }

        for (std::size_t v = 0; v < kDoubleVecs; ++v)
        {
            outLeft += math::Sum(accLeft[v]);
            outRight += math::Sum(accRight[v]);
        }
        if (outPull != nullptr)
        {
            for (std::size_t c = 0; c < activeCoordinates_; ++c)
            {
                double sum = 0.0;
                for (std::size_t v = 0; v < kDoubleVecs; ++v)
                    sum += math::Sum(pullAcc[c][v]);
                outPull[c] = sum;
            }
        }
    }

    // Flushes sub-threshold states and sets silent_ if all active groups reach zero.
    bool FlushDenormals(double threshold = 1.0e-30) noexcept
    {
        bool anyAlive = false;
        for (std::size_t g = 0; g < activeGroups_; ++g)
        {
            if (groupKind_[g] == GroupKind::Unheard)
                continue;
            Group& grp = groups_[g];
            for (std::size_t l = 0; l < Lanes; ++l)
            {
                if (math::Abs(grp.s1[l]) < threshold)
                    grp.s1[l] = 0.0;
                if (math::Abs(grp.s2[l]) < threshold)
                    grp.s2[l] = 0.0;
                if (math::Abs(grp.s1Float[l]) < static_cast<float>(threshold))
                    grp.s1Float[l] = 0.0f;
                if (grp.s1[l] != 0.0 || grp.s2[l] != 0.0)
                    anyAlive = true;
            }
        }
        silent_ = !anyAlive;
        return silent_;
    }

    std::size_t ModeCount() const noexcept { return modeCount_; }
    std::size_t ActiveGroups() const noexcept { return activeGroups_; }
    GroupKind GetGroupKind(std::size_t group) const noexcept
    {
        return group < kGroups ? groupKind_[group] : GroupKind::Unheard;
    }
    bool IsSilent() const noexcept { return silent_; }
    const Group& GetGroup(std::size_t group) const noexcept { return groups_[group]; }

private:
    std::array<Group, kGroups> groups_ {};
    std::array<std::array<float, kCapacity>, MaxCoordinates> shape_ {};
    std::array<bool, kCapacity> heard_ {};
    std::array<GroupKind, kGroups> groupKind_ {};
    std::array<std::uint16_t, kGroups> runEnd_ {};
    std::size_t modeCount_ = 0;
    std::size_t activeCoordinates_ = 0;
    std::size_t activeGroups_ = 0;
    bool silent_ = true;
};

} // namespace protocodus::dsp::modal
