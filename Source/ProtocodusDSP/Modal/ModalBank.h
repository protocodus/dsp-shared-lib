#pragma once

// Structure-of-arrays (SoA) SIMD modal resonator bank and rate-invariant
// resonator utilities:
//   - ResonatorDenominatorAt / RateInvariantResonatorGain: Maremba sample-rate-
//     invariant 2-pole resonator peak scaling.
//   - ModalBank<MaxModes, Lanes, MaxCoordinates, Outputs>: lanes=4 or lanes=8
//     SoA transposed DF-II resonator bank (b0*(1 - z^-2) / (1 + a1*z^-1 + a2*z^-2))
//     with Float4 excitation/pull + Double2 recursive state, runtime-dispatched
//     x86-64 AVX2/FMA3 fused kernels, optional 4-output quadrature radiation
//     (Outputs = 2 | 4), RunModesPrecise full-FP64 Nyquist-tail mode, GroupKind
//     Sounding/Resting/Unheard run-skipping, and phase-preserving retune.
//
// Zero cmath/cstring/vector, alignof <= 8, zero load-time globals.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/CpuFeatures.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"
#include "ProtocodusDSP/Modal/ResonatorBlock.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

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
    if (!(rNew > 0.0) || !(rOld > 0.0))
        return;
    math::Double2 s = math::Double2::Splat(0.0);
    math::Double2 c = math::Double2::Splat(1.0);
    math::SinCos(math::Double2::Of(wOld, wNew), s, c);
    const double sinOld = s[0];
    if (math::Abs(sinOld) < 1.0e-12)
        return;
    const double k = s[1] / sinOld;
    y2 = (y1 * c[1] + (rOld * y2 - y1 * c[0]) * k) / rNew;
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
    if (!(sampleRate > 0.0) || !(frequencyHz > 0.0) || !math::IsFinite(sampleRate)
        || !math::IsFinite(frequencyHz) || frequencyHz >= 0.495 * sampleRate)
    {
        outRadius = 0.0;
        outOmega = 0.0;
        outA1 = 0.0;
        outA2 = 0.0;
        return;
    }
    const double clampedT60 = math::IsFinite(t60Seconds) ? math::Max(1.0e-5, t60Seconds) : 1.0e-5;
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

// SoA SIMD modal resonator bank (Lanes = 4 or 8, Outputs = 2 or 4) with:
// - Single-precision shape matrix for compact L1-friendly Float4 excitation/pull
// - Double-precision recursive DF-II state (a1, a2, s1, s2) in Double2/AVX2 lanes
// - Runtime-dispatched x86-64 AVX2/FMA3 fused kernels (HasAvx2Fma in setup)
// - Optional 4-channel quadrature radiation (Outputs == 4)
// - RunModesPrecise() full-double path eliminating float preload deadbands on tails
// - GroupKind run-skipping (Sounding / Resting / Unheard)
// - Phase-preserving per-mode or bank-wide retuning
template <std::size_t MaxModes, std::size_t Lanes = 8, std::size_t MaxCoordinates = 10, std::size_t Outputs = 2>
class ModalBank
{
    static_assert(MaxModes >= 1, "MaxModes must be >= 1");
    static_assert(Lanes == 4 || Lanes == 8, "Lanes must be 4 or 8");
    static_assert(MaxCoordinates >= 1, "MaxCoordinates must be >= 1");
    static_assert(Outputs == 2 || Outputs == 4, "Outputs must be 2 or 4");

    struct EmptyQuad
    {
    };

    struct QuadRadiate
    {
        std::array<double, Lanes> leftQuad {};
        std::array<double, Lanes> rightQuad {};
    };

public:
    static constexpr std::size_t kMaxModes = MaxModes;
    static constexpr std::size_t kLanes = Lanes;
    static constexpr std::size_t kMaxCoordinates = MaxCoordinates;
    static constexpr std::size_t kOutputs = Outputs;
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
        std::conditional_t<Outputs == 4, QuadRadiate, EmptyQuad> quad {};
    };

    ModalBank() noexcept { ClearAll(); }

    void ClearAll() noexcept
    {
        for (Group& g : groups_)
            g = Group {};
        for (auto& row : shape_)
            row.fill(0.0f);
        if constexpr (Outputs == 4)
            root_.fill(0.0);
        heard_.fill(false);
        groupKind_.fill(GroupKind::Unheard);
        runEnd_.fill(static_cast<std::uint16_t>(kGroups));
        modeCount_ = 0;
        activeCoordinates_ = 0;
        activeGroups_ = 0;
        resetHighWaterGroups_ = 0;
        evenEnd_ = 0;
        oddEnd_ = 0;
        parityPartitioned_ = false;
        runsDirty_ = false;
        pendingReset_ = false;
        partitionCoordCount_.fill(0);
        for (std::size_t c = 0; c < MaxCoordinates; ++c)
            identityCoords_[c] = c;
        silent_ = true;
        if (!avx2OverrideSet_)
            useAvx2Fma_ = Avx2Supported();
    }

    // O(1) audio-thread-safe reset: enters silence immediately and defers
    // state zeroing up to the high-water group count to the next active step
    // (bit-exact vs fresh, even across shrink -> step -> grow).
    void Reset() noexcept
    {
        resetHighWaterGroups_ = math::Max(resetHighWaterGroups_, activeGroups_);
        silent_ = true;
        pendingReset_ = true;
    }

    // Setup-time O(N) physical clear of all mode states.
    void Clear() noexcept
    {
        for (Group& g : groups_)
        {
            g.s1.fill(0.0);
            g.s2.fill(0.0);
            g.s1Float.fill(0.0f);
        }
        silent_ = true;
        pendingReset_ = false;
        resetHighWaterGroups_ = 0;
    }

    void SetActiveDimensions(std::size_t numModes, std::size_t numCoordinates) noexcept
    {
        resetHighWaterGroups_ = math::Max(resetHighWaterGroups_, activeGroups_);
        modeCount_ = math::Min(numModes, MaxModes);
        activeCoordinates_ = math::Min(numCoordinates, MaxCoordinates);
        activeGroups_ = (modeCount_ + Lanes - 1) / Lanes;
        resetHighWaterGroups_ = math::Max(resetHighWaterGroups_, activeGroups_);
        for (std::size_t g = activeGroups_; g < kGroups; ++g)
            groupKind_[g] = GroupKind::Unheard;
        if (parityPartitioned_)
        {
            if (oddEnd_ > activeGroups_ * Lanes)
                ClearParityPartitions();
            else
                RebuildParityCoords();
        }
        RebuildRuns();
        if (!avx2OverrideSet_)
            useAvx2Fma_ = Avx2Supported();
    }

    void SetUseAvx2Fma(bool enable) noexcept
    {
        avx2OverrideSet_ = true;
        useAvx2Fma_ = enable && Avx2Supported();
    }

    bool UsingAvx2Fma() const noexcept { return useAvx2Fma_; }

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
            resetHighWaterGroups_ = math::Max(resetHighWaterGroups_, activeGroups_);
        }
        const std::size_t coords = math::Min(numCoords, MaxCoordinates);
        if (coords > activeCoordinates_)
            activeCoordinates_ = coords;

        const double root = b0 > 0.0 ? math::Sqrt(b0) : 0.0;
        if constexpr (Outputs == 4)
            root_[index] = root;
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
        if constexpr (Outputs == 4)
        {
            g.quad.leftQuad[lane] = 0.0;
            g.quad.rightQuad[lane] = 0.0;
        }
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
        RefreshGroupAfterModeEdit(index / Lanes);
    }

    // Installs quadrature radiation weights for Outputs == 4 (scaled by sqrt(b0) from SetMode/ConfigureMode).
    template <std::size_t O = Outputs, typename std::enable_if<O == 4, int>::type = 0>
    void SetModeQuadrature(std::size_t index, double radiatesLeftQuad, double radiatesRightQuad,
                           bool heard = true) noexcept
    {
        if (index >= MaxModes)
            return;
        Group& g = groups_[index / Lanes];
        const std::size_t lane = index % Lanes;
        const double root = root_[index];
        g.quad.leftQuad[lane] = root * radiatesLeftQuad;
        g.quad.rightQuad[lane] = root * radiatesRightQuad;
        if (heard && (g.quad.leftQuad[lane] != 0.0 || g.quad.rightQuad[lane] != 0.0))
            heard_[index] = true;
        RefreshGroupAfterModeEdit(index / Lanes);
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

        if (parityPartitioned_)
            RebuildParityCoords();
        RebuildRuns();
    }

    // Enables 3-partition coordinate parity grouping (even-only modes [0, evenEnd),
    // odd-only modes [evenEnd, oddEnd), general modes [oddEnd, modeCount_)),
    // matching Aculyre's ModeBank layout. Both boundaries must be multiples of
    // Lanes. Scans `shape_` per partition so each partition skips provably-zero
    // coordinates (halving coordinate MACs on symmetric soundboxes).
    // Call FinalizeGroups() after SetParityPartitions() (or pass finalize=true).
    bool SetParityPartitions(std::size_t evenEnd, std::size_t oddEnd, bool finalize = true) noexcept
    {
        if (evenEnd > oddEnd || oddEnd > kCapacity
            || (evenEnd % Lanes) != 0 || (oddEnd % Lanes) != 0)
        {
            ClearParityPartitions();
            return false;
        }
        evenEnd_ = evenEnd;
        oddEnd_ = oddEnd;
        parityPartitioned_ = true;
        RebuildParityCoords();
        if (finalize)
            FinalizeGroups();
        else
            RebuildRuns();
        return true;
    }

    void ClearParityPartitions() noexcept
    {
        parityPartitioned_ = false;
        evenEnd_ = 0;
        oddEnd_ = 0;
        partitionCoordCount_.fill(0);
        RebuildRuns();
    }

    bool ParityPartitioned() const noexcept { return parityPartitioned_; }
    std::size_t EvenEnd() const noexcept { return evenEnd_; }
    std::size_t OddEnd() const noexcept { return oddEnd_; }
    std::size_t PartitionCoordinateCount(std::size_t partition) const noexcept
    {
        return (partition < 3) ? partitionCoordCount_[partition] : 0;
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
        const double rNew = math::IsFinite(newRadius) ? math::Clamp(newRadius, 0.0, 0.999999999) : math::Clamp(rOld, 0.0, 0.999999999);
        const double wNew = math::IsFinite(newOmega) ? math::Clamp(newOmega, 1.0e-9, 0.98 * math::kPi) : math::Clamp(wOld, 1.0e-9, 0.98 * math::kPi);

        math::Double2 s = math::Double2::Splat(0.0);
        math::Double2 c = math::Double2::Splat(1.0);
        math::SinCos(math::Double2::Of(wOld, wNew), s, c);

        g.a1[lane] = -2.0 * rNew * c[1];
        g.a2[lane] = rNew * rNew;
        g.radius[lane] = rNew;
        g.omega[lane] = wNew;

        const double sinOld = s[0];
        if (!pendingReset_ && rOld > 0.0 && rNew > 0.0 && math::Abs(sinOld) >= 1.0e-12)
        {
            const double s1 = g.s1[lane];
            const double s2Old = g.s2[lane];
            const double aSinPhi = (-s2Old / rOld - s1 * c[0]) / sinOld;
            g.s2[lane] = -rNew * (s1 * c[1] + aSinPhi * s[1]);
        }
    }

    // Seeds static modal displacement into (s1, s2, s1Float) from coordinate
    // preload forces (matching Acukoto/Aculyre static pluck preload):
    // s1 -= sum_c shape[c] * preload[c], s2 -= ..., s1Float = float(s1).
    void Preload(const double* coordinatePreload) noexcept
    {
        Preload(coordinatePreload, activeCoordinates_);
    }

    void Preload(const double* coordinatePreload, std::size_t numCoords) noexcept
    {
        if (coordinatePreload == nullptr || numCoords == 0
            || activeGroups_ == 0 || activeCoordinates_ == 0)
            return;

        const std::size_t coords = math::Min(numCoords, activeCoordinates_);
        std::array<double, MaxCoordinates> safePre {};
        bool anyNonZero = false;
        for (std::size_t c = 0; c < coords; ++c)
        {
            const double p = math::IsFinite(coordinatePreload[c])
                ? math::Clamp(coordinatePreload[c], -1.0e100, 1.0e100)
                : 0.0;
            safePre[c] = p;
            if (p != 0.0)
                anyNonZero = true;
        }
        if (!anyNonZero)
            return;

        if (pendingReset_)
            MaterializePendingReset();

        constexpr std::size_t kDoubleVecs = Lanes / 2;
        bool anyStateNonZero = false;
        for (std::size_t g = 0; g < activeGroups_; ++g)
        {
            if (groupKind_[g] == GroupKind::Unheard)
                continue;
            const std::size_t base = g * Lanes;
            Group& grp = groups_[g];
            std::array<math::Double2, kDoubleVecs> modal {};
            for (std::size_t v = 0; v < kDoubleVecs; ++v)
                modal[v] = math::Double2::Splat(0.0);

            for (std::size_t c = 0; c < coords; ++c)
            {
                const double pc = safePre[c];
                if (pc == 0.0)
                    continue;
                const math::Double2 preD2 = math::Double2::Splat(pc);
                const float* row = shape_[c].data() + base;
                for (std::size_t v = 0; v < kDoubleVecs; ++v)
                {
                    const math::Double2 sh = math::Double2::Of(
                        static_cast<double>(row[2 * v]),
                        static_cast<double>(row[2 * v + 1]));
                    modal[v] = math::MulAdd(modal[v], sh, preD2);
                }
            }

            for (std::size_t v = 0; v < kDoubleVecs; ++v)
            {
                const std::size_t offset = 2 * v;
                const math::Double2 s1New = math::Double2::Load(grp.s1.data() + offset) - modal[v];
                const math::Double2 s2New = math::Double2::Load(grp.s2.data() + offset) - modal[v];
                s1New.Store(grp.s1.data() + offset);
                s2New.Store(grp.s2.data() + offset);
                grp.s1Float[offset] = static_cast<float>(math::Clamp(s1New[0], -1.0e30, 1.0e30));
                grp.s1Float[offset + 1] = static_cast<float>(math::Clamp(s1New[1], -1.0e30, 1.0e30));
                if (s1New[0] != 0.0 || s1New[1] != 0.0 || s2New[0] != 0.0 || s2New[1] != 0.0)
                    anyStateNonZero = true;
            }
        }
        if (anyStateNonZero)
            silent_ = false;
    }

    // Recomputes the past modal pull vector from current s1 (double) states:
    // outPull[c] = sum_{m in Sounding|Resting} shape[c][m] * s1[m].
    void ComputePull(double* outPull) const noexcept
    {
        ComputePull(outPull, activeCoordinates_);
    }

    void ComputePull(double* outPull, std::size_t numCoords) const noexcept
    {
        ComputePullImpl<false>(outPull, numCoords);
    }

    // Recomputes the past modal pull vector from current s1Float (single-precision)
    // states used by fast Process()/Process4():
    // outPull[c] = sum_{m in Sounding|Resting} shape[c][m] * s1Float[m].
    void ComputePullFloat(double* outPull) const noexcept
    {
        ComputePullFloat(outPull, activeCoordinates_);
    }

    void ComputePullFloat(double* outPull, std::size_t numCoords) const noexcept
    {
        ComputePullImpl<true>(outPull, numCoords);
    }

    // Fast SIMD step: Float4 shape excitation/pull + Double2 (or AVX2/FMA3) DF-II state update.
    // Optional per-mode strikeShape (at least ActiveGroups() * Lanes floats, zero-padded
    // beyond ModeCount()) adds strikeForce * strikeShape[mode] before precision truncation,
    // and when outStrikeVelocity != nullptr accumulates sum(strikeShape[k] * y[k]).
    void Process(const double* force, double& outLeft, double& outRight,
                 double* outPull = nullptr,
                 const float* strikeShape = nullptr, double strikeForce = 0.0,
                 double* outStrikeVelocity = nullptr) noexcept
    {
        double unusedLQ = 0.0;
        double unusedRQ = 0.0;
        StepDispatch<false, false>(force, outLeft, outRight, unusedLQ, unusedRQ, outPull,
                                   strikeShape, strikeForce, outStrikeVelocity);
    }

    // 4-channel fast SIMD step (in-phase + quadrature radiation) for Outputs == 4.
    template <std::size_t O = Outputs, typename std::enable_if<O == 4, int>::type = 0>
    void Process4(const double* force, double& outLeft, double& outRight,
                  double& outLeftQuad, double& outRightQuad, double* outPull = nullptr,
                  const float* strikeShape = nullptr, double strikeForce = 0.0,
                  double* outStrikeVelocity = nullptr) noexcept
    {
        StepDispatch<false, true>(force, outLeft, outRight, outLeftQuad, outRightQuad, outPull,
                                  strikeShape, strikeForce, outStrikeVelocity);
    }

    // Full double-precision step (RunModesPrecise): widens single-precision
    // shapes to Double2/Double4 before summing excitation and pull. Eliminates the ~1e-7
    // float preload rounding floor so quiet Nyquist tails decay cleanly to sleep.
    void RunModesPrecise(const double* force, double& outLeft, double& outRight,
                         double* outPull = nullptr,
                         const float* strikeShape = nullptr, double strikeForce = 0.0,
                         double* outStrikeVelocity = nullptr) noexcept
    {
        double unusedLQ = 0.0;
        double unusedRQ = 0.0;
        StepDispatch<true, false>(force, outLeft, outRight, unusedLQ, unusedRQ, outPull,
                                  strikeShape, strikeForce, outStrikeVelocity);
    }

    // 4-channel full double-precision step for Outputs == 4.
    template <std::size_t O = Outputs, typename std::enable_if<O == 4, int>::type = 0>
    void RunModesPrecise4(const double* force, double& outLeft, double& outRight,
                          double& outLeftQuad, double& outRightQuad, double* outPull = nullptr,
                          const float* strikeShape = nullptr, double strikeForce = 0.0,
                          double* outStrikeVelocity = nullptr) noexcept
    {
        StepDispatch<true, true>(force, outLeft, outRight, outLeftQuad, outRightQuad, outPull,
                                 strikeShape, strikeForce, outStrikeVelocity);
    }

    // Flushes sub-threshold states and sets silent_ if all active groups reach zero.
    bool FlushDenormals(double threshold = 1.0e-30) noexcept
    {
        if (pendingReset_)
        {
            silent_ = true;
            return true;
        }
        const double t = (math::IsFinite(threshold) && threshold > 0.0) ? threshold : 1.0e-30;
        const float tf = static_cast<float>(t);
        bool anyAlive = false;
        for (std::size_t g = 0; g < activeGroups_; ++g)
        {
            if (groupKind_[g] == GroupKind::Unheard)
                continue;
            Group& grp = groups_[g];
            for (std::size_t l = 0; l < Lanes; ++l)
            {
                grp.s1[l] = math::IsFinite(grp.s1[l]) ? math::FlushTiny(grp.s1[l], t) : 0.0;
                grp.s2[l] = math::IsFinite(grp.s2[l]) ? math::FlushTiny(grp.s2[l], t) : 0.0;
                grp.s1Float[l] = math::IsFinite(grp.s1Float[l]) ? math::FlushTiny(grp.s1Float[l], tf) : 0.0f;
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
    const Group& GetGroup(std::size_t group) noexcept
    {
        if (pendingReset_)
            MaterializePendingReset();
        return groups_[group];
    }
    const Group& GetGroup(std::size_t group) const noexcept
    {
        static constexpr Group kZeroGroup {};
        return pendingReset_ ? kZeroGroup : groups_[group];
    }

private:
    template <bool UseFloatState>
    void ComputePullImpl(double* outPull, std::size_t numCoords) const noexcept
    {
        if (outPull == nullptr)
            return;
        for (std::size_t c = 0; c < numCoords; ++c)
            outPull[c] = 0.0;
        const std::size_t coords = math::Min(numCoords, activeCoordinates_);
        if (coords == 0 || activeGroups_ == 0 || pendingReset_ || silent_)
            return;

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__clang__) || defined(__GNUC__)) && !defined(PROTOCODUSDSP_SCALAR_LANES)
        // Process()/Process4() step through StepAvx2() on AVX2/FMA machines,
        // whose fast pull may fuse its multiply-adds; recompute it the same way.
        if constexpr (UseFloatState && Lanes == 8)
        {
            if (useAvx2Fma_)
            {
                ComputePullFloatAvx2(outPull, coords);
                return;
            }
        }
#endif

        constexpr std::size_t kDoubleVecs = Lanes / 2;
        constexpr std::size_t kFloatVecs = Lanes / 4;
        std::array<std::array<math::Double2, kDoubleVecs>, MaxCoordinates> pullAccD {};
        std::array<std::array<math::Float4, kFloatVecs>, MaxCoordinates> pullAccF {};
        for (std::size_t c = 0; c < coords; ++c)
        {
            if constexpr (UseFloatState)
                for (std::size_t v = 0; v < kFloatVecs; ++v)
                    pullAccF[c][v] = math::Float4::Splat(0.0f);
            else
                for (std::size_t v = 0; v < kDoubleVecs; ++v)
                    pullAccD[c][v] = math::Double2::Splat(0.0);
        }

        for (std::size_t g = 0; g < activeGroups_; ++g)
        {
            if (groupKind_[g] == GroupKind::Unheard)
                continue;
            const std::size_t base = g * Lanes;
            const Group& grp = groups_[g];
            for (std::size_t c = 0; c < coords; ++c)
            {
                const float* row = shape_[c].data() + base;
                if constexpr (UseFloatState)
                {
                    for (std::size_t fv = 0; fv < kFloatVecs; ++fv)
                    {
                        const math::Float4 s1f = math::Float4::Load(grp.s1Float.data() + 4 * fv);
                        pullAccF[c][fv] = math::MulAdd(pullAccF[c][fv],
                            math::Float4::Load(row + 4 * fv), s1f);
                    }
                }
                else
                {
                    for (std::size_t v = 0; v < kDoubleVecs; ++v)
                    {
                        const math::Double2 sh = math::Double2::Of(
                            static_cast<double>(row[2 * v]),
                            static_cast<double>(row[2 * v + 1]));
                        const math::Double2 s1 = math::Double2::Load(grp.s1.data() + 2 * v);
                        pullAccD[c][v] = math::MulAdd(pullAccD[c][v], sh, s1);
                    }
                }
            }
        }

        for (std::size_t c = 0; c < coords; ++c)
        {
            double sum = 0.0;
            if constexpr (UseFloatState)
            {
                for (std::size_t fv = 0; fv < kFloatVecs; ++fv)
                {
                    const math::Float4 p = pullAccF[c][fv];
                    sum += (static_cast<double>(p[0]) + static_cast<double>(p[1]))
                         + (static_cast<double>(p[2]) + static_cast<double>(p[3]));
                }
            }
            else
            {
                for (std::size_t v = 0; v < kDoubleVecs; ++v)
                    sum += math::Sum(pullAccD[c][v]);
            }
            outPull[c] = sum;
        }
    }

    void MaterializePendingReset() noexcept
    {
        const std::size_t limit = math::Min(math::Max(resetHighWaterGroups_, activeGroups_), kGroups);
        for (std::size_t g = 0; g < limit; ++g)
        {
            groups_[g].s1.fill(0.0);
            groups_[g].s2.fill(0.0);
            groups_[g].s1Float.fill(0.0f);
        }
        pendingReset_ = false;
        resetHighWaterGroups_ = activeGroups_;
    }
    template <bool Precise, bool QuadOutputs>
    void StepDispatch(const double* force, double& outLeft, double& outRight,
                      double& outLeftQuad, double& outRightQuad, double* outPull,
                      const float* strikeShape, double strikeForce,
                      double* outStrikeVelocity) noexcept
    {
        outLeft = 0.0;
        outRight = 0.0;
        if constexpr (QuadOutputs)
        {
            outLeftQuad = 0.0;
            outRightQuad = 0.0;
        }
        if (outPull != nullptr)
        {
            for (std::size_t c = 0; c < activeCoordinates_; ++c)
                outPull[c] = 0.0;
        }
        if (outStrikeVelocity != nullptr)
            *outStrikeVelocity = 0.0;
        const double safeStrike = math::IsFinite(strikeForce) ? strikeForce : 0.0;
        const bool hasStrike = (strikeShape != nullptr && safeStrike != 0.0);
        if (activeGroups_ == 0)
            return;

        if (silent_)
        {
            bool anyForce = hasStrike;
            if (!anyForce && force != nullptr)
            {
                for (std::size_t c = 0; c < activeCoordinates_; ++c)
                {
                    if (math::IsFinite(force[c]) && force[c] != 0.0)
                    {
                        anyForce = true;
                        break;
                    }
                }
            }
            if (!anyForce)
                return;
            silent_ = false;
        }

        if (pendingReset_)
            MaterializePendingReset();
        if (runsDirty_)
            RebuildRuns();

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__clang__) || defined(__GNUC__)) && !defined(PROTOCODUSDSP_SCALAR_LANES)
        if constexpr (Lanes == 8)
        {
            if (useAvx2Fma_)
            {
                StepAvx2<Precise, QuadOutputs>(force, outLeft, outRight, outLeftQuad, outRightQuad, outPull,
                                               strikeShape, safeStrike, outStrikeVelocity);
                return;
            }
        }
#endif
        StepPortable<Precise, QuadOutputs>(force, outLeft, outRight, outLeftQuad, outRightQuad, outPull,
                                           strikeShape, safeStrike, outStrikeVelocity);
    }

    template <bool Precise, bool QuadOutputs>
    void StepPortable(const double* force, double& outLeft, double& outRight,
                      double& outLeftQuad, double& outRightQuad, double* outPull,
                      const float* strikeShape, double strikeForce,
                      double* outStrikeVelocity) noexcept
    {
        constexpr std::size_t kDoubleVecs = Lanes / 2;
        constexpr std::size_t kFloatVecs = Lanes / 4;
        std::array<math::Double2, kDoubleVecs> accLeft {};
        std::array<math::Double2, kDoubleVecs> accRight {};
        std::array<math::Double2, kDoubleVecs> accLeftQ {};
        std::array<math::Double2, kDoubleVecs> accRightQ {};
        std::array<math::Double2, kDoubleVecs> accStrike {};
        for (std::size_t v = 0; v < kDoubleVecs; ++v)
        {
            accLeft[v] = math::Double2::Splat(0.0);
            accRight[v] = math::Double2::Splat(0.0);
            accStrike[v] = math::Double2::Splat(0.0);
            if constexpr (QuadOutputs)
            {
                accLeftQ[v] = math::Double2::Splat(0.0);
                accRightQ[v] = math::Double2::Splat(0.0);
            }
        }
        const bool needStrikeVel = (outStrikeVelocity != nullptr && strikeShape != nullptr);

        std::array<math::Float4, kFloatVecs> pullAccF[MaxCoordinates] {};
        std::array<math::Double2, kDoubleVecs> pullAccD[MaxCoordinates] {};
        if (outPull != nullptr)
        {
            for (std::size_t c = 0; c < activeCoordinates_; ++c)
            {
                if constexpr (Precise)
                    for (std::size_t v = 0; v < kDoubleVecs; ++v)
                        pullAccD[c][v] = math::Double2::Splat(0.0);
                else
                    for (std::size_t v = 0; v < kFloatVecs; ++v)
                        pullAccF[c][v] = math::Float4::Splat(0.0f);
            }
        }

        std::array<math::Float4, MaxCoordinates> forceF4 {};
        std::array<math::Double2, MaxCoordinates> forceD2 {};
        if (force != nullptr)
        {
            for (std::size_t c = 0; c < activeCoordinates_; ++c)
            {
                const double fc = math::IsFinite(force[c]) ? force[c] : 0.0;
                if constexpr (Precise)
                    forceD2[c] = math::Double2::Splat(fc);
                else
                    forceF4[c] = math::Float4::Splat(static_cast<float>(math::Clamp(fc, -1.0e18, 1.0e18)));
            }
        }
        const double safeStrike = math::IsFinite(strikeForce) ? strikeForce : 0.0;
        const bool hasStrike = (strikeShape != nullptr && safeStrike != 0.0);
        const math::Double2 strikeD2 = math::Double2::Splat(safeStrike);
        const math::Float4 strikeF4 = math::Float4::Splat(static_cast<float>(math::Clamp(safeStrike, -1.0e18, 1.0e18)));

        const std::size_t evenGroupEnd = parityPartitioned_ ? (evenEnd_ / Lanes) : 0;
        const std::size_t oddGroupEnd = parityPartitioned_ ? (oddEnd_ / Lanes) : 0;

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

            const std::size_t part = parityPartitioned_
                ? (g < evenGroupEnd ? 0u : (g < oddGroupEnd ? 1u : 2u))
                : 0u;
            const std::size_t* const coordList = parityPartitioned_
                ? partitionCoords_[part].data()
                : identityCoords_.data();
            const std::size_t coordCount = parityPartitioned_
                ? partitionCoordCount_[part]
                : activeCoordinates_;

            const bool sounding = (kind == GroupKind::Sounding);
            for (; g < end; ++g)
            {
                const std::size_t base = g * Lanes;
                Group& grp = groups_[g];

                if constexpr (Precise)
                {
                    std::array<math::Double2, kDoubleVecs> sumD {};
                    for (std::size_t v = 0; v < kDoubleVecs; ++v)
                        sumD[v] = math::Double2::Splat(0.0);
                    if (force != nullptr)
                    {
                        for (std::size_t ci = 0; ci < coordCount; ++ci)
                        {
                            const std::size_t c = coordList[ci];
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
                    }
                    if (hasStrike)
                    {
                        const float* row = strikeShape + base;
                        for (std::size_t v = 0; v < kDoubleVecs; ++v)
                        {
                            const math::Double2 sh = math::Double2::Of(
                                static_cast<double>(row[2 * v]),
                                static_cast<double>(row[2 * v + 1]));
                            sumD[v] = math::MulAdd(sumD[v], sh, strikeD2);
                        }
                    }

                    for (std::size_t v = 0; v < kDoubleVecs; ++v)
                    {
                        const std::size_t offset = 2 * v;
                        const auto pair = AdvanceModePair(sumD[v], grp.a1.data() + offset,
                            grp.a2.data() + offset, grp.s1.data() + offset, grp.s2.data() + offset);
                        const auto y = pair.output;
                        const auto next = pair.next;
                        grp.s1Float[2 * v] = static_cast<float>(math::Clamp(next[0], -1.0e30, 1.0e30));
                        grp.s1Float[2 * v + 1] = static_cast<float>(math::Clamp(next[1], -1.0e30, 1.0e30));

                        if (sounding)
                        {
                            accLeft[v] = math::MulAdd(accLeft[v], math::Double2::Load(grp.left.data() + 2 * v), y);
                            accRight[v] = math::MulAdd(accRight[v], math::Double2::Load(grp.right.data() + 2 * v), y);
                            if constexpr (QuadOutputs)
                            {
                                accLeftQ[v] = math::MulAdd(accLeftQ[v], math::Double2::Load(grp.quad.leftQuad.data() + 2 * v), y);
                                accRightQ[v] = math::MulAdd(accRightQ[v], math::Double2::Load(grp.quad.rightQuad.data() + 2 * v), y);
                            }
                        }
                        if (needStrikeVel)
                        {
                            const float* sRow = strikeShape + base + offset;
                            const math::Double2 ss = math::Double2::Of(
                                static_cast<double>(sRow[0]),
                                static_cast<double>(sRow[1]));
                            accStrike[v] = math::MulAdd(accStrike[v], ss, y);
                        }
                    }

                    if (outPull != nullptr)
                    {
                        for (std::size_t ci = 0; ci < coordCount; ++ci)
                        {
                            const std::size_t c = coordList[ci];
                            const float* row = shape_[c].data() + base;
                            for (std::size_t v = 0; v < kDoubleVecs; ++v)
                            {
                                const math::Double2 sh = math::Double2::Of(
                                    static_cast<double>(row[2 * v]),
                                    static_cast<double>(row[2 * v + 1]));
                                const math::Double2 s1 = math::Double2::Load(grp.s1.data() + 2 * v);
                                pullAccD[c][v] = math::MulAdd(pullAccD[c][v], sh, s1);
                            }
                        }
                    }
                }
                else
                {
                    std::array<math::Float4, kFloatVecs> sumF {};
                    for (std::size_t v = 0; v < kFloatVecs; ++v)
                        sumF[v] = math::Float4::Splat(0.0f);
                    if (force != nullptr)
                    {
                        for (std::size_t ci = 0; ci < coordCount; ++ci)
                        {
                            const std::size_t c = coordList[ci];
                            const float* row = shape_[c].data() + base;
                            const math::Float4 fc = forceF4[c];
                            for (std::size_t v = 0; v < kFloatVecs; ++v)
                                sumF[v] = math::MulAdd(sumF[v], math::Float4::Load(row + 4 * v), fc);
                        }
                    }
                    if (hasStrike)
                    {
                        const float* row = strikeShape + base;
                        for (std::size_t v = 0; v < kFloatVecs; ++v)
                            sumF[v] = math::MulAdd(sumF[v], math::Float4::Load(row + 4 * v), strikeF4);
                    }

                    for (std::size_t fv = 0; fv < kFloatVecs; ++fv)
                    {
                        const math::Float4 sf = sumF[fv];
                        const std::size_t offset = 4 * fv;
                        const auto out = AdvanceModes4(math::WidenLow(sf), math::WidenHigh(sf),
                            grp.a1.data() + offset, grp.a2.data() + offset, grp.s1.data() + offset,
                            grp.s2.data() + offset, grp.s1Float.data() + offset);
                        const auto y0 = out.low;
                        const auto y1 = out.high;
                        const std::size_t dIdx0 = 2 * fv;
                        const std::size_t dIdx1 = dIdx0 + 1;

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
                            if constexpr (QuadOutputs)
                            {
                                accLeftQ[dIdx0] = math::MulAdd(accLeftQ[dIdx0],
                                    math::Double2::Load(grp.quad.leftQuad.data() + 2 * dIdx0), y0);
                                accLeftQ[dIdx1] = math::MulAdd(accLeftQ[dIdx1],
                                    math::Double2::Load(grp.quad.leftQuad.data() + 2 * dIdx1), y1);
                                accRightQ[dIdx0] = math::MulAdd(accRightQ[dIdx0],
                                    math::Double2::Load(grp.quad.rightQuad.data() + 2 * dIdx0), y0);
                                accRightQ[dIdx1] = math::MulAdd(accRightQ[dIdx1],
                                    math::Double2::Load(grp.quad.rightQuad.data() + 2 * dIdx1), y1);
                            }
                        }
                        if (needStrikeVel)
                        {
                            const float* sRow = strikeShape + base + offset;
                            accStrike[dIdx0] = math::MulAdd(accStrike[dIdx0],
                                math::Double2::Of(static_cast<double>(sRow[0]), static_cast<double>(sRow[1])), y0);
                            accStrike[dIdx1] = math::MulAdd(accStrike[dIdx1],
                                math::Double2::Of(static_cast<double>(sRow[2]), static_cast<double>(sRow[3])), y1);
                        }
                    }

                    if (outPull != nullptr)
                    {
                        for (std::size_t ci = 0; ci < coordCount; ++ci)
                        {
                            const std::size_t c = coordList[ci];
                            const float* row = shape_[c].data() + base;
                            for (std::size_t fv = 0; fv < kFloatVecs; ++fv)
                            {
                                const math::Float4 s1f = math::Float4::Load(grp.s1Float.data() + 4 * fv);
                                pullAccF[c][fv] = math::MulAdd(pullAccF[c][fv],
                                    math::Float4::Load(row + 4 * fv), s1f);
                            }
                        }
                    }
                }
            }
        }

        for (std::size_t v = 0; v < kDoubleVecs; ++v)
        {
            outLeft += math::Sum(accLeft[v]);
            outRight += math::Sum(accRight[v]);
            if constexpr (QuadOutputs)
            {
                outLeftQuad += math::Sum(accLeftQ[v]);
                outRightQuad += math::Sum(accRightQ[v]);
            }
        }
        if (needStrikeVel)
        {
            double sv = 0.0;
            for (std::size_t v = 0; v < kDoubleVecs; ++v)
                sv += math::Sum(accStrike[v]);
            *outStrikeVelocity = sv;
        }
        if (outPull != nullptr)
        {
            for (std::size_t c = 0; c < activeCoordinates_; ++c)
            {
                double sum = 0.0;
                if constexpr (Precise)
                {
                    for (std::size_t v = 0; v < kDoubleVecs; ++v)
                        sum += math::Sum(pullAccD[c][v]);
                }
                else
                {
                    for (std::size_t v = 0; v < kFloatVecs; ++v)
                    {
                        const math::Float4 p = pullAccF[c][v];
                        sum += (static_cast<double>(p[0]) + static_cast<double>(p[1]))
                             + (static_cast<double>(p[2]) + static_cast<double>(p[3]));
                    }
                }
                outPull[c] = sum;
            }
        }
    }

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__clang__) || defined(__GNUC__)) && !defined(PROTOCODUSDSP_SCALAR_LANES)
    template <bool Precise, bool QuadOutputs>
    __attribute__((target("avx2,fma"))) void StepAvx2(const double* force, double& outLeft, double& outRight,
                                                      double& outLeftQuad, double& outRightQuad,
                                                      double* outPull,
                                                      const float* strikeShape, double strikeForce,
                                                      double* outStrikeVelocity) noexcept
    {
        // typedefs, not alias-declarations: in `using X = T __attribute__((aligned))`
        // clang drops `aligned` and loads the bank's 8-aligned members with
        // vmovapd, which faults.
        typedef double Double4 __attribute__((vector_size(32), aligned(8), may_alias));
        typedef float Float4Vec __attribute__((vector_size(16), aligned(4), may_alias));
        static_assert(alignof(Double4) <= alignof(double) && alignof(Float4Vec) <= alignof(float),
                      "the bank's arrays are not aligned for whole vectors");

        constexpr std::size_t kD4 = Lanes / 4;
        constexpr std::size_t kF4 = Lanes / 4;
        Double4 accLeft[kD4] {};
        Double4 accRight[kD4] {};
        Double4 accLeftQ[kD4] {};
        Double4 accRightQ[kD4] {};
        Double4 accStrike[kD4] {};
        Float4Vec pullAccF[MaxCoordinates][kF4] {};
        Double4 pullAccD[MaxCoordinates][kD4] {};
        const bool needStrikeVel = (outStrikeVelocity != nullptr && strikeShape != nullptr);

        Float4Vec forceF[MaxCoordinates] {};
        Double4 forceD[MaxCoordinates] {};
        if (force != nullptr)
        {
            for (std::size_t c = 0; c < activeCoordinates_; ++c)
            {
                const double safeFc = math::IsFinite(force[c]) ? force[c] : 0.0;
                if constexpr (Precise)
                {
                    forceD[c] = Double4 { safeFc, safeFc, safeFc, safeFc };
                }
                else
                {
                    const float fc = static_cast<float>(math::Clamp(safeFc, -1.0e18, 1.0e18));
                    forceF[c] = Float4Vec { fc, fc, fc, fc };
                }
            }
        }
        const double safeStrike = math::IsFinite(strikeForce) ? strikeForce : 0.0;
        const bool hasStrike = (strikeShape != nullptr && safeStrike != 0.0);
        const Double4 strikeD { safeStrike, safeStrike, safeStrike, safeStrike };
        const float strikeFf = static_cast<float>(math::Clamp(safeStrike, -1.0e18, 1.0e18));
        const Float4Vec strikeF { strikeFf, strikeFf, strikeFf, strikeFf };

        const std::size_t evenGroupEnd = parityPartitioned_ ? (evenEnd_ / Lanes) : 0;
        const std::size_t oddGroupEnd = parityPartitioned_ ? (oddEnd_ / Lanes) : 0;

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

            const std::size_t part = parityPartitioned_
                ? (g < evenGroupEnd ? 0u : (g < oddGroupEnd ? 1u : 2u))
                : 0u;
            const std::size_t* const coordList = parityPartitioned_
                ? partitionCoords_[part].data()
                : identityCoords_.data();
            const std::size_t coordCount = parityPartitioned_
                ? partitionCoordCount_[part]
                : activeCoordinates_;

            const bool sounding = (kind == GroupKind::Sounding);
            for (; g < end; ++g)
            {
                const std::size_t base = g * Lanes;
                Group& grp = groups_[g];
                Double4* const s1 = reinterpret_cast<Double4*>(grp.s1.data());
                Double4* const s2 = reinterpret_cast<Double4*>(grp.s2.data());
                const Double4* const a1 = reinterpret_cast<const Double4*>(grp.a1.data());
                const Double4* const a2 = reinterpret_cast<const Double4*>(grp.a2.data());
                const Double4* const toLeft = reinterpret_cast<const Double4*>(grp.left.data());
                const Double4* const toRight = reinterpret_cast<const Double4*>(grp.right.data());
                Float4Vec* const s1f = reinterpret_cast<Float4Vec*>(grp.s1Float.data());

                if constexpr (Precise)
                {
                    Double4 sumD[kD4] {};
                    if (force != nullptr)
                    {
                        for (std::size_t ci = 0; ci < coordCount; ++ci)
                        {
                            const std::size_t c = coordList[ci];
                            const Float4Vec* const row = reinterpret_cast<const Float4Vec*>(shape_[c].data() + base);
                            const Double4 fc = forceD[c];
                            for (std::size_t v = 0; v < kD4; ++v)
                                sumD[v] += __builtin_convertvector(row[v], Double4) * fc;
                        }
                    }
                    if (hasStrike)
                    {
                        const Float4Vec* const row = reinterpret_cast<const Float4Vec*>(strikeShape + base);
                        for (std::size_t v = 0; v < kD4; ++v)
                            sumD[v] += __builtin_convertvector(row[v], Double4) * strikeD;
                    }
                    const Double4 s1Min { -1.0e30, -1.0e30, -1.0e30, -1.0e30 };
                    const Double4 s1Max { 1.0e30, 1.0e30, 1.0e30, 1.0e30 };
                    for (std::size_t v = 0; v < kD4; ++v)
                    {
                        const Double4 y = sumD[v] + s1[v];
                        const Double4 next = s2[v] - a1[v] * y;
                        s2[v] = -sumD[v] - a2[v] * y;
                        s1[v] = next;
                        const Double4 clampedNext = next < s1Min ? s1Min : (next > s1Max ? s1Max : next);
                        s1f[v] = __builtin_convertvector(clampedNext, Float4Vec);
                        if (sounding)
                        {
                            accLeft[v] += toLeft[v] * y;
                            accRight[v] += toRight[v] * y;
                            if constexpr (QuadOutputs)
                            {
                                const Double4* const toLQ = reinterpret_cast<const Double4*>(grp.quad.leftQuad.data());
                                const Double4* const toRQ = reinterpret_cast<const Double4*>(grp.quad.rightQuad.data());
                                accLeftQ[v] += toLQ[v] * y;
                                accRightQ[v] += toRQ[v] * y;
                            }
                        }
                        if (needStrikeVel)
                        {
                            const Float4Vec* const sRow = reinterpret_cast<const Float4Vec*>(strikeShape + base);
                            accStrike[v] += __builtin_convertvector(sRow[v], Double4) * y;
                        }
                    }
                    if (outPull != nullptr)
                    {
                        for (std::size_t ci = 0; ci < coordCount; ++ci)
                        {
                            const std::size_t c = coordList[ci];
                            const Float4Vec* const row = reinterpret_cast<const Float4Vec*>(shape_[c].data() + base);
                            for (std::size_t v = 0; v < kD4; ++v)
                                pullAccD[c][v] += __builtin_convertvector(row[v], Double4) * s1[v];
                        }
                    }
                }
                else
                {
                    Float4Vec sumF[kF4] {};
                    if (force != nullptr)
                    {
                        for (std::size_t ci = 0; ci < coordCount; ++ci)
                        {
                            const std::size_t c = coordList[ci];
                            const Float4Vec* const row = reinterpret_cast<const Float4Vec*>(shape_[c].data() + base);
                            const Float4Vec fc = forceF[c];
                            for (std::size_t v = 0; v < kF4; ++v)
                                sumF[v] += row[v] * fc;
                        }
                    }
                    if (hasStrike)
                    {
                        const Float4Vec* const row = reinterpret_cast<const Float4Vec*>(strikeShape + base);
                        for (std::size_t v = 0; v < kF4; ++v)
                            sumF[v] += row[v] * strikeF;
                    }
                    const Double4 s1Min { -1.0e30, -1.0e30, -1.0e30, -1.0e30 };
                    const Double4 s1Max { 1.0e30, 1.0e30, 1.0e30, 1.0e30 };
                    for (std::size_t v = 0; v < kD4; ++v)
                    {
                        const Double4 sum = __builtin_convertvector(sumF[v], Double4);
                        const Double4 y = sum + s1[v];
                        const Double4 next = s2[v] - a1[v] * y;
                        s2[v] = -sum - a2[v] * y;
                        s1[v] = next;
                        const Double4 clampedNext = next < s1Min ? s1Min : (next > s1Max ? s1Max : next);
                        s1f[v] = __builtin_convertvector(clampedNext, Float4Vec);
                        if (sounding)
                        {
                            accLeft[v] += toLeft[v] * y;
                            accRight[v] += toRight[v] * y;
                            if constexpr (QuadOutputs)
                            {
                                const Double4* const toLQ = reinterpret_cast<const Double4*>(grp.quad.leftQuad.data());
                                const Double4* const toRQ = reinterpret_cast<const Double4*>(grp.quad.rightQuad.data());
                                accLeftQ[v] += toLQ[v] * y;
                                accRightQ[v] += toRQ[v] * y;
                            }
                        }
                        if (needStrikeVel)
                        {
                            const Float4Vec* const sRow = reinterpret_cast<const Float4Vec*>(strikeShape + base);
                            accStrike[v] += __builtin_convertvector(sRow[v], Double4) * y;
                        }
                    }
                    if (outPull != nullptr)
                    {
                        for (std::size_t ci = 0; ci < coordCount; ++ci)
                        {
                            const std::size_t c = coordList[ci];
                            const Float4Vec* const row = reinterpret_cast<const Float4Vec*>(shape_[c].data() + base);
                            for (std::size_t v = 0; v < kF4; ++v)
                                pullAccF[c][v] += row[v] * s1f[v];
                        }
                    }
                }
            }
        }

        for (std::size_t v = 0; v < kD4; ++v)
        {
            outLeft += (accLeft[v][0] + accLeft[v][1]) + (accLeft[v][2] + accLeft[v][3]);
            outRight += (accRight[v][0] + accRight[v][1]) + (accRight[v][2] + accRight[v][3]);
            if constexpr (QuadOutputs)
            {
                outLeftQuad += (accLeftQ[v][0] + accLeftQ[v][1]) + (accLeftQ[v][2] + accLeftQ[v][3]);
                outRightQuad += (accRightQ[v][0] + accRightQ[v][1]) + (accRightQ[v][2] + accRightQ[v][3]);
            }
        }
        if (needStrikeVel)
        {
            double sv = 0.0;
            for (std::size_t v = 0; v < kD4; ++v)
                sv += (accStrike[v][0] + accStrike[v][1]) + (accStrike[v][2] + accStrike[v][3]);
            *outStrikeVelocity = sv;
        }
        if (outPull != nullptr)
        {
            for (std::size_t c = 0; c < activeCoordinates_; ++c)
            {
                double sum = 0.0;
                if constexpr (Precise)
                {
                    for (std::size_t v = 0; v < kD4; ++v)
                        sum += (pullAccD[c][v][0] + pullAccD[c][v][1]) + (pullAccD[c][v][2] + pullAccD[c][v][3]);
                }
                else
                {
                    for (std::size_t v = 0; v < kF4; ++v)
                    {
                        const Float4Vec p = pullAccF[c][v];
                        sum += (static_cast<double>(p[0]) + static_cast<double>(p[1]))
                             + (static_cast<double>(p[2]) + static_cast<double>(p[3]));
                    }
                }
                outPull[c] = sum;
            }
        }
    }
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__clang__) || defined(__GNUC__)) && !defined(PROTOCODUSDSP_SCALAR_LANES)
    // StepAvx2()'s fast (single-precision) pull, from the current s1Float states:
    // the same vector expression in the same target, so a compiler that fuses
    // the kernel's multiply-add (FMA under the default -ffp-contract) fuses
    // this one too and ComputePullFloat() equals the stepped pull bit for bit.
    __attribute__((target("avx2,fma"))) void ComputePullFloatAvx2(double* outPull,
                                                                  std::size_t coords) const noexcept
    {
        typedef float Float4Vec __attribute__((vector_size(16), aligned(4), may_alias));
        constexpr std::size_t kF4 = Lanes / 4;
        Float4Vec pullAccF[MaxCoordinates][kF4] {};
        for (std::size_t g = 0; g < activeGroups_; ++g)
        {
            if (groupKind_[g] == GroupKind::Unheard)
                continue;
            const std::size_t base = g * Lanes;
            const Float4Vec* const s1f = reinterpret_cast<const Float4Vec*>(groups_[g].s1Float.data());
            for (std::size_t c = 0; c < coords; ++c)
            {
                const Float4Vec* const row = reinterpret_cast<const Float4Vec*>(shape_[c].data() + base);
                for (std::size_t v = 0; v < kF4; ++v)
                    pullAccF[c][v] += row[v] * s1f[v];
            }
        }
        for (std::size_t c = 0; c < coords; ++c)
        {
            double sum = 0.0;
            for (std::size_t v = 0; v < kF4; ++v)
            {
                const Float4Vec p = pullAccF[c][v];
                sum += (static_cast<double>(p[0]) + static_cast<double>(p[1]))
                     + (static_cast<double>(p[2]) + static_cast<double>(p[3]));
            }
            outPull[c] = sum;
        }
    }
#endif

    static bool Avx2Supported() noexcept
    {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__clang__) || defined(__GNUC__)) && !defined(PROTOCODUSDSP_SCALAR_LANES)
        return (Lanes == 8) && math::HasAvx2Fma();
#else
        return false;
#endif
    }

    void RebuildRuns() noexcept
    {
        const std::size_t evenGroupEnd = parityPartitioned_ ? (evenEnd_ / Lanes) : 0;
        const std::size_t oddGroupEnd = parityPartitioned_ ? (oddEnd_ / Lanes) : 0;
        for (std::size_t gi = activeGroups_; gi > 0; --gi)
        {
            const std::size_t g = gi - 1;
            const bool crossesPartition = parityPartitioned_
                && ((g + 1 == evenGroupEnd) || (g + 1 == oddGroupEnd));
            const bool mergeNext = !crossesPartition && (g + 1 < activeGroups_)
                && (groupKind_[g + 1] == groupKind_[g]);
            runEnd_[g] = mergeNext ? runEnd_[g + 1] : static_cast<std::uint16_t>(g + 1);
        }
        for (std::size_t g = activeGroups_; g < kGroups; ++g)
            runEnd_[g] = static_cast<std::uint16_t>(kGroups);
        runsDirty_ = false;
    }

    void RebuildParityCoords() noexcept
    {
        const std::size_t bounds[4] = { 0, evenEnd_, oddEnd_, activeGroups_ * Lanes };
        for (std::size_t p = 0; p < 3; ++p)
        {
            std::size_t count = 0;
            const std::size_t lo = bounds[p];
            const std::size_t hi = math::Min(bounds[p + 1], kCapacity);
            for (std::size_t c = 0; c < activeCoordinates_; ++c)
            {
                bool nonZero = false;
                for (std::size_t k = lo; k < hi; ++k)
                {
                    if (shape_[c][k] != 0.0f)
                    {
                        nonZero = true;
                        break;
                    }
                }
                if (nonZero)
                    partitionCoords_[p][count++] = c;
            }
            partitionCoordCount_[p] = count;
        }
    }

    void RefreshGroupAfterModeEdit(std::size_t g) noexcept
    {
        if (g >= activeGroups_)
            return;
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
        else if (groupKind_[g] == GroupKind::Sounding)
        {
            groupKind_[g] = GroupKind::Unheard;
            groups_[g].s1.fill(0.0);
            groups_[g].s2.fill(0.0);
            groups_[g].s1Float.fill(0.0f);
        }
        runsDirty_ = true;
        if (parityPartitioned_)
            RebuildParityCoords();
    }

    std::array<Group, kGroups> groups_ {};
    std::array<std::array<float, kCapacity>, MaxCoordinates> shape_ {};
    std::conditional_t<Outputs == 4, std::array<double, kCapacity>, EmptyQuad> root_ {};
    std::array<bool, kCapacity> heard_ {};
    std::array<GroupKind, kGroups> groupKind_ {};
    std::array<std::uint16_t, kGroups> runEnd_ {};
    std::array<std::array<std::size_t, MaxCoordinates>, 3> partitionCoords_ {};
    std::array<std::size_t, 3> partitionCoordCount_ {};
    std::array<std::size_t, MaxCoordinates> identityCoords_ {};
    std::size_t modeCount_ = 0;
    std::size_t activeCoordinates_ = 0;
    std::size_t activeGroups_ = 0;
    std::size_t resetHighWaterGroups_ = 0;
    std::size_t evenEnd_ = 0;
    std::size_t oddEnd_ = 0;
    bool parityPartitioned_ = false;
    bool runsDirty_ = false;
    bool pendingReset_ = false;
    bool silent_ = true;
    bool useAvx2Fma_ = false;
    bool avx2OverrideSet_ = false;
};

} // namespace protocodus::dsp::modal
