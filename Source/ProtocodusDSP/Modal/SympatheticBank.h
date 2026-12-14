#pragma once

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <array>
#include <cstddef>

namespace protocodus::dsp::modal {

// -----------------------------------------------------------------------------
// SympatheticBank<MaxGroups, SlotsPerGroup>
// -----------------------------------------------------------------------------
// 4-lane Float4 structure-of-arrays complex-phasor sympathetic resonator bank
// with coast / active / duplex fast paths and live state-preserving retuning
// / damper modulation.
//
// Each group packs 4 independent strings/keys across the 4 lanes of Float4,
// storing `SlotsPerGroup` partial rows per group. Output scaling (`out`) is
// folded into the phasor state and input coefficients so the hot readout sum
// per partial is a single `sum += im` with zero extra multiply.
//
// Complex lag coefficient for a damped complex resonator pole `z_p = r * e^(jw)`:
//   lag = z_p / (1 - z_p) = ((r*cos(w)*(1 - r*cos(w)) - (r*sin(w))^2) + i * r*sin(w))
//                           / ((1 - r*cos(w))^2 + (r*sin(w))^2)
// evaluated in double precision during setup / live retune.
//
// Ported from Keyra's PianoModel.cpp (L2124-2139, L4770-4920, L6566-6880).

inline void ComputeComplexPoleLag(double turnRe, double turnIm, double& lagRe, double& lagIm) noexcept
{
    const double off = 1.0 - turnRe;
    const double rawSize = off * off + turnIm * turnIm;
    const double size = rawSize > 1.0e-30 ? rawSize : 1.0e-30;
    lagRe = (turnRe * off - turnIm * turnIm) / size;
    lagIm = turnIm / size;
}

template <std::size_t MaxGroups, std::size_t SlotsPerGroup>
class SympatheticBank
{
public:
    static_assert(MaxGroups >= 1, "MaxGroups must be >= 1");
    static_assert(SlotsPerGroup >= 1, "SlotsPerGroup must be >= 1");

    static constexpr std::size_t kMaxGroups = MaxGroups;
    static constexpr std::size_t kSlotsPerGroup = SlotsPerGroup;
    static constexpr std::size_t kLanes = 4;
    static constexpr std::size_t kTotalRows = MaxGroups * SlotsPerGroup;

    struct RowState
    {
        math::Float4 re = math::Float4::Splat(0.0f);
        math::Float4 im = math::Float4::Splat(0.0f);
    };

    struct RowCoeff
    {
        math::Float4 turnRe = math::Float4::Splat(0.0f);
        math::Float4 turnIm = math::Float4::Splat(0.0f);
        math::Float4 lagInRe = math::Float4::Splat(0.0f);
        math::Float4 lagInIm = math::Float4::Splat(0.0f);
        math::Float4 backRatio = math::Float4::Splat(0.0f);
    };

    struct RowEndCoeff
    {
        math::Float4 re = math::Float4::Splat(0.0f);
        math::Float4 im = math::Float4::Splat(0.0f);
    };

    struct SlotParams
    {
        double frequencyHz = 440.0;
        double t60Seconds = 4.0;
        double inputGain = 1.0;
        double outputGain = 1.0;
        double backGain = 0.0;
        double endGain = 0.0;
        // When true, drives along the real axis (lag = -1 + 0i, matching Keyra's
        // duplex-scale slots) instead of the complex pole lag z_p / (1 - z_p).
        // Preserved across RetuneSlot().
        bool realAxisDrive = false;
    };

    SympatheticBank() noexcept { ClearAll(); }

    // Setup-time full clear of coefficients and state.
    void ClearAll() noexcept
    {
        for (std::size_t r = 0; r < kTotalRows; ++r)
        {
            states_[r] = RowState {};
            coeffs_[r] = RowCoeff {};
            endCoeffs_[r] = RowEndCoeff {};
            inGain_[r] = math::Float4::Splat(0.0f);
            outGain_[r] = math::Float4::Splat(0.0f);
            endGain_[r] = math::Float4::Splat(0.0f);
            duplexDrive_[r] = math::Float4::Splat(0.0f);
            flushMin_[r] = math::Float4::Splat(1.0e-18f);
            realAxisMask_[r] = 0u;
        }
        groupActive_.fill(false);
        activeGroupCount_ = 0;
    }

    // O(1) audio-thread-safe reset: marks all groups silent so lazy clear runs
    // only if/when a group is touched again (zero O(MaxGroups*Slots) loop).
    void Reset() noexcept
    {
        ++resetEpoch_;
        if (resetEpoch_ == 0)
        {
            // Wrap guard (after 4 billion resets): resync group epochs.
            groupEpoch_.fill(0);
            resetEpoch_ = 1;
        }
    }

    // Configure one slot (group in [0, MaxGroups), lane in [0, 4), slot in [0, SlotsPerGroup)).
    void ConfigureSlot(std::size_t group,
                       std::size_t lane,
                       std::size_t slot,
                       double sampleRate,
                       const SlotParams& params) noexcept
    {
        if (group >= MaxGroups || lane >= kLanes || slot >= SlotsPerGroup)
            return;
        EnsureGroupEpoch(group);
        if (group + 1 > activeGroupCount_)
            activeGroupCount_ = group + 1;
        groupActive_[group] = true;

        const std::size_t row = group * SlotsPerGroup + slot;
        const double fs = (math::IsFinite(sampleRate) && sampleRate > 1.0) ? sampleRate : 48000.0;
        const double hz = (math::IsFinite(params.frequencyHz) && params.frequencyHz > 0.0 && params.frequencyHz < 0.495 * fs)
            ? params.frequencyHz
            : 0.0;
        const double t60 = (math::IsFinite(params.t60Seconds) && params.t60Seconds > 1.0e-5)
            ? params.t60Seconds
            : 1.0e-5;
        const double inG = math::IsFinite(params.inputGain) ? params.inputGain : 0.0;
        const double outG = math::IsFinite(params.outputGain) ? params.outputGain : 0.0;
        const double backG = math::IsFinite(params.backGain) ? params.backGain : 0.0;
        const double endG = math::IsFinite(params.endGain) ? params.endGain : 0.0;

        double tr = 0.0;
        double ti = 0.0;
        double lr = 0.0;
        double li = 0.0;
        const std::uint8_t laneBit = static_cast<std::uint8_t>(1u << lane);
        if (params.realAxisDrive)
            realAxisMask_[row] = static_cast<std::uint8_t>(realAxisMask_[row] | laneBit);
        else
            realAxisMask_[row] = static_cast<std::uint8_t>(realAxisMask_[row] & ~laneBit);
        if (hz > 0.0)
        {
            const double r = math::Exp(-6.907755278982137 / (t60 * fs));
            const double w = math::kTwoPi * hz / fs;
            double s = 0.0;
            double c = 1.0;
            math::SinCos(w, s, c);
            tr = r * c;
            ti = r * s;
            if (params.realAxisDrive)
            {
                lr = -1.0;
                li = 0.0;
            }
            else
            {
                ComputeComplexPoleLag(tr, ti, lr, li);
            }
        }

        RowCoeff& cf = coeffs_[row];
        RowEndCoeff& ec = endCoeffs_[row];
        SetLane(cf.turnRe, lane, static_cast<float>(tr));
        SetLane(cf.turnIm, lane, static_cast<float>(ti));
        SetLane(cf.lagInRe, lane, static_cast<float>(lr * inG * outG));
        SetLane(cf.lagInIm, lane, static_cast<float>(li * inG * outG));
        SetLane(cf.backRatio, lane, (outG != 0.0) ? static_cast<float>(backG / outG) : 0.0f);
        SetLane(ec.re, lane, static_cast<float>(lr * endG * outG));
        SetLane(ec.im, lane, static_cast<float>(li * endG * outG));
        SetLane(inGain_[row], lane, static_cast<float>(inG));
        SetLane(outGain_[row], lane, static_cast<float>(outG));
        SetLane(endGain_[row], lane, static_cast<float>(endG));
        SetLane(duplexDrive_[row], lane, (hz > 0.0) ? static_cast<float>(inG * outG) : 0.0f);
        SetLane(flushMin_[row], lane, static_cast<float>(1.0e-18 * math::Abs(outG)));
    }

    // Live state-preserving retune / damping update for one slot without zeroing
    // its ringing phasor state.
    void RetuneSlot(std::size_t group,
                    std::size_t lane,
                    std::size_t slot,
                    double sampleRate,
                    double frequencyHz,
                    double t60Seconds) noexcept
    {
        if (group >= MaxGroups || lane >= kLanes || slot >= SlotsPerGroup)
            return;
        EnsureGroupEpoch(group);
        const std::size_t row = group * SlotsPerGroup + slot;
        const double fs = (math::IsFinite(sampleRate) && sampleRate > 1.0) ? sampleRate : 48000.0;
        const double hz = (math::IsFinite(frequencyHz) && frequencyHz > 0.0 && frequencyHz < 0.495 * fs)
            ? frequencyHz
            : 0.0;
        const double t60 = (math::IsFinite(t60Seconds) && t60Seconds > 1.0e-5)
            ? t60Seconds
            : 1.0e-5;

        double tr = 0.0;
        double ti = 0.0;
        double lr = 0.0;
        double li = 0.0;
        const bool realAxis = (realAxisMask_[row] & static_cast<std::uint8_t>(1u << lane)) != 0u;
        if (hz > 0.0)
        {
            const double r = math::Exp(-6.907755278982137 / (t60 * fs));
            const double w = math::kTwoPi * hz / fs;
            double s = 0.0;
            double c = 1.0;
            math::SinCos(w, s, c);
            tr = r * c;
            ti = r * s;
            if (realAxis)
            {
                lr = -1.0;
                li = 0.0;
            }
            else
            {
                ComputeComplexPoleLag(tr, ti, lr, li);
            }
        }

        const double inG = static_cast<double>(inGain_[row][lane]);
        const double outG = static_cast<double>(outGain_[row][lane]);
        const double endG = static_cast<double>(endGain_[row][lane]);
        RowCoeff& cf = coeffs_[row];
        RowEndCoeff& ec = endCoeffs_[row];
        SetLane(cf.turnRe, lane, static_cast<float>(tr));
        SetLane(cf.turnIm, lane, static_cast<float>(ti));
        SetLane(cf.lagInRe, lane, static_cast<float>(lr * inG * outG));
        SetLane(cf.lagInIm, lane, static_cast<float>(li * inG * outG));
        SetLane(ec.re, lane, static_cast<float>(lr * endG * outG));
        SetLane(ec.im, lane, static_cast<float>(li * endG * outG));
        SetLane(duplexDrive_[row], lane, (hz > 0.0) ? static_cast<float>(inG * outG) : 0.0f);
    }

    // Directly inject complex phasor amplitude (scaled by outputGain internally)
    // for e.g. damper-lift whisper or initial condition tests.
    void AddState(std::size_t group, std::size_t lane, std::size_t slot, float addRe, float addIm) noexcept
    {
        if (group >= MaxGroups || lane >= kLanes || slot >= SlotsPerGroup)
            return;
        EnsureGroupEpoch(group);
        const std::size_t row = group * SlotsPerGroup + slot;
        const float outG = outGain_[row][lane];
        if (math::IsFinite(addRe))
            SetLane(states_[row].re, lane, states_[row].re[lane] + addRe * outG);
        if (math::IsFinite(addIm))
            SetLane(states_[row].im, lane, states_[row].im[lane] + addIm * outG);
    }

    void ReadState(std::size_t group, std::size_t lane, std::size_t slot, float& outRe, float& outIm) const noexcept
    {
        outRe = 0.0f;
        outIm = 0.0f;
        if (group >= MaxGroups || lane >= kLanes || slot >= SlotsPerGroup)
            return;
        if (groupEpoch_[group] != resetEpoch_)
            return;
        const std::size_t row = group * SlotsPerGroup + slot;
        const float outG = outGain_[row][lane];
        if (outG != 0.0f)
        {
            const float invOut = 1.0f / outG;
            outRe = states_[row].re[lane] * invOut;
            outIm = states_[row].im[lane] * invOut;
        }
    }

    // Coast fast path (all 4 lanes damped/unexcited, ringing down freely):
    // skips drive multiply-subtracts completely.
    void ProcessGroupCoast(std::size_t group,
                           std::size_t slotCount,
                           math::Float4& outSum,
                           math::Float4& outBack) noexcept
    {
        outSum = math::Float4::Splat(0.0f);
        outBack = math::Float4::Splat(0.0f);
        if (group >= MaxGroups || groupEpoch_[group] != resetEpoch_)
            return;

        const std::size_t n = math::Min(slotCount, SlotsPerGroup);
        RowState* stRow = states_.data() + group * SlotsPerGroup;
        const RowCoeff* cfRow = coeffs_.data() + group * SlotsPerGroup;

        math::Float4 sum0 = math::Float4::Splat(0.0f);
        math::Float4 sum1 = math::Float4::Splat(0.0f);
        math::Float4 give0 = math::Float4::Splat(0.0f);
        math::Float4 give1 = math::Float4::Splat(0.0f);

        auto stepCoast = [&](std::size_t r, math::Float4& sum, math::Float4& give) noexcept {
            RowState& m = stRow[r];
            const RowCoeff& c = cfRow[r];
            const math::Float4 re = math::MulSub(c.turnRe * m.re, c.turnIm, m.im);
            const math::Float4 im = math::MulAdd(c.turnIm * m.re, c.turnRe, m.im);
            m.re = re;
            m.im = im;
            sum = sum + im;
            give = math::MulAdd(give, c.backRatio, im);
        };

        std::size_t r = 0;
        for (; r + 1 < n; r += 2)
        {
            stepCoast(r, sum0, give0);
            stepCoast(r + 1, sum1, give1);
        }
        if (r < n)
            stepCoast(r, sum0, give0);

        outSum = sum0 + sum1;
        outBack = give0 + give1;
    }

    // Active drive path: applies bridge `drive` (and optional secondary `endDrive`
    // when `withEnds` is true) across `slotCount` partials in two interleaved strands.
    void ProcessGroupActive(std::size_t group,
                            std::size_t slotCount,
                            math::Float4 drive,
                            math::Float4& outSum,
                            math::Float4& outBack,
                            bool withEnds = false,
                            math::Float4 endDrive = math::Float4::Splat(0.0f)) noexcept
    {
        outSum = math::Float4::Splat(0.0f);
        outBack = math::Float4::Splat(0.0f);
        if (group >= MaxGroups)
            return;
        EnsureGroupEpoch(group);

        const std::size_t n = math::Min(slotCount, SlotsPerGroup);
        RowState* stRow = states_.data() + group * SlotsPerGroup;
        const RowCoeff* cfRow = coeffs_.data() + group * SlotsPerGroup;
        const RowEndCoeff* endRow = endCoeffs_.data() + group * SlotsPerGroup;

        const math::Float4 safeDrive = Sanitize4(drive);
        const math::Float4 safeEnd = withEnds ? Sanitize4(endDrive) : math::Float4::Splat(0.0f);

        math::Float4 sum0 = math::Float4::Splat(0.0f);
        math::Float4 sum1 = math::Float4::Splat(0.0f);
        math::Float4 give0 = math::Float4::Splat(0.0f);
        math::Float4 give1 = math::Float4::Splat(0.0f);

        auto stepActive = [&](std::size_t r, math::Float4& sum, math::Float4& give) noexcept {
            RowState& m = stRow[r];
            const RowCoeff& c = cfRow[r];
            math::Float4 re = math::MulSub(math::MulSub(c.turnRe * m.re, c.turnIm, m.im), c.lagInRe, safeDrive);
            math::Float4 im = math::MulSub(math::MulAdd(c.turnIm * m.re, c.turnRe, m.im), c.lagInIm, safeDrive);
            if (withEnds)
            {
                const RowEndCoeff& e = endRow[r];
                re = math::MulSub(re, e.re, safeEnd);
                im = math::MulSub(im, e.im, safeEnd);
            }
            m.re = re;
            m.im = im;
            sum = sum + im;
            give = math::MulAdd(give, c.backRatio, im);
        };

        std::size_t r = 0;
        for (; r + 1 < n; r += 2)
        {
            stepActive(r, sum0, give0);
            stepActive(r + 1, sum1, give1);
        }
        if (r < n)
            stepActive(r, sum0, give0);

        outSum = sum0 + sum1;
        outBack = give0 + give1;
    }

    // Duplex-scale fast path: drives undamped duplex partials `[firstSlot, firstSlot + count)`
    // along the real axis (matching Keyra's `stepDuplex`) without bridge-return accumulation.
    void ProcessGroupDuplex(std::size_t group,
                            std::size_t firstSlot,
                            std::size_t count,
                            math::Float4 duplexDrive,
                            math::Float4& outSum) noexcept
    {
        outSum = math::Float4::Splat(0.0f);
        if (group >= MaxGroups || firstSlot >= SlotsPerGroup)
            return;
        EnsureGroupEpoch(group);

        const std::size_t endSlot = math::Min(firstSlot + count, SlotsPerGroup);
        const std::size_t base = group * SlotsPerGroup;
        RowState* stRow = states_.data() + base;
        const RowCoeff* cfRow = coeffs_.data() + base;
        const math::Float4* dupRow = duplexDrive_.data() + base;
        const math::Float4 safeDrive = Sanitize4(duplexDrive);

        math::Float4 sum0 = math::Float4::Splat(0.0f);
        math::Float4 sum1 = math::Float4::Splat(0.0f);
        for (std::size_t r = firstSlot; r < endSlot; ++r)
        {
            RowState& m = stRow[r];
            const RowCoeff& c = cfRow[r];
            // Real-axis duplex excitation: matches Keyra's bankLagRe = -1.f,
            // injecting -(-inG * outG) * drive = +(inG * outG) * drive on re.
            const math::Float4 re = math::MulAdd(math::MulSub(c.turnRe * m.re, c.turnIm, m.im), dupRow[r], safeDrive);
            const math::Float4 im = math::MulAdd(c.turnIm * m.re, c.turnRe, m.im);
            m.re = re;
            m.im = im;
            if (((r - firstSlot) & 1u) == 0u)
                sum0 = sum0 + im;
            else
                sum1 = sum1 + im;
        }
        outSum = sum0 + sum1;
    }

    // Flush sub-threshold states in one group; returns true if all slots in group are silent.
    bool FlushGroup(std::size_t group, std::size_t slotCount = SlotsPerGroup) noexcept
    {
        if (group >= MaxGroups || groupEpoch_[group] != resetEpoch_)
            return true;
        const std::size_t n = math::Min(slotCount, SlotsPerGroup);
        const std::size_t base = group * SlotsPerGroup;
        bool anyAlive = false;
        for (std::size_t r = 0; r < n; ++r)
        {
            RowState& m = states_[base + r];
            const math::Float4 thr = flushMin_[base + r];
            for (std::size_t lane = 0; lane < kLanes; ++lane)
            {
                const float t = thr[lane];
                const float re = math::Abs(m.re[lane]) < t ? 0.0f : m.re[lane];
                const float im = math::Abs(m.im[lane]) < t ? 0.0f : m.im[lane];
                SetLane(m.re, lane, re);
                SetLane(m.im, lane, im);
                if (re != 0.0f || im != 0.0f)
                    anyAlive = true;
            }
        }
        return !anyAlive;
    }

    std::size_t ActiveGroupCount() const noexcept { return activeGroupCount_; }

private:
    static void SetLane(math::Float4& vec, std::size_t lane, float value) noexcept
    {
        float lanes[4];
        vec.Store(lanes);
        lanes[lane] = value;
        vec = math::Float4::Load(lanes);
    }

    static math::Float4 Sanitize4(math::Float4 v) noexcept
    {
        return math::Float4::Of(
            math::IsFinite(v[0]) ? v[0] : 0.0f,
            math::IsFinite(v[1]) ? v[1] : 0.0f,
            math::IsFinite(v[2]) ? v[2] : 0.0f,
            math::IsFinite(v[3]) ? v[3] : 0.0f);
    }

    void EnsureGroupEpoch(std::size_t group) noexcept
    {
        if (groupEpoch_[group] != resetEpoch_)
        {
            const std::size_t base = group * SlotsPerGroup;
            for (std::size_t r = 0; r < SlotsPerGroup; ++r)
                states_[base + r] = RowState {};
            groupEpoch_[group] = resetEpoch_;
        }
    }

    std::array<RowState, kTotalRows> states_ {};
    std::array<RowCoeff, kTotalRows> coeffs_ {};
    std::array<RowEndCoeff, kTotalRows> endCoeffs_ {};
    std::array<math::Float4, kTotalRows> inGain_ {};
    std::array<math::Float4, kTotalRows> outGain_ {};
    std::array<math::Float4, kTotalRows> endGain_ {};
    std::array<math::Float4, kTotalRows> duplexDrive_ {};
    std::array<math::Float4, kTotalRows> flushMin_ {};
    std::array<std::uint8_t, kTotalRows> realAxisMask_ {};
    std::array<std::uint32_t, MaxGroups> groupEpoch_ {};
    std::array<bool, MaxGroups> groupActive_ {};
    std::size_t activeGroupCount_ = 0;
    std::uint32_t resetEpoch_ = 1;
};

} // namespace protocodus::dsp::modal
