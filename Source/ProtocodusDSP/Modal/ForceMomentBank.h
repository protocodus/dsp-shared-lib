#pragma once

// Two inputs (force and moment) excite the same complex body poles. Each
// has its own complex residues for the left and right microphone. Keep the
// measured poles, residues and capture contour in the caller.
#include "ProtocodusDSP/Math/Builtins.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace protocodus::dsp::modal {

struct ForceMomentMode
{
    float poleReal {}, poleImaginary {};
    float leftReal {}, leftImaginary {}, rightReal {}, rightImaginary {};
    float leftMomentReal {}, leftMomentImaginary {};
    float rightMomentReal {}, rightMomentImaginary {};
};

// Choose the tier once at setup. The caller must check CPU and OS support
// before requesting either AVX2 tier. Other platforms use the baseline.
enum class ForceMomentTier : std::uint8_t { Baseline, Avx2, Avx2Fma };

// The AVX2 reduction can add four products directly to the running sum
// or finish each contribution first. Feedback is identical. Preserve the
// chosen order when switching a calibrated bank to the shared renderer.
enum class WideResidueOrder { Contribution, Terms };

template <int MaxModes, WideResidueOrder Order = WideResidueOrder::Contribution>
struct ForceMomentBank
{
    static constexpr int lanes = 4;
    static_assert(MaxModes > 0 && MaxModes <= 255 * lanes, "group ends must fit in one byte");
    static constexpr int groups = (MaxModes + lanes - 1) / lanes;
    static constexpr int capacity = groups * lanes;
    static constexpr int flushPeriod = 16;
    using Lanes = std::array<float, capacity>;
    struct Stereo { float left = 0.0f, right = 0.0f; };

    // Scalar arrays keep the bank safe at Rack heap alignment. Vector
    // loads and stores go through memcpy even on the eight-lane path.
    Lanes real {}, imaginary {}, momentReal {}, momentImaginary {};
    Lanes poleReal {}, poleImaginary {};
    Lanes leftReal {}, leftImaginary {}, rightReal {}, rightImaginary {};
    Lanes leftMomentReal {}, leftMomentImaginary {};
    Lanes rightMomentReal {}, rightMomentImaginary {};
    int count = 0, ordered = 0;
    int soundingOrdered = 0, soundingCount = 0;
    int flushPhase = 0;

    // A resting group still advances because a later configuration may
    // restore its residues. Unheard groups can stay at rest.
    enum GroupKind : std::uint8_t { soundingGroup, restingGroup, unheardGroup };
    std::array<GroupKind, groups> groupKind {};
    std::array<std::uint8_t, groups> runEnd {};

    static bool Heard(const ForceMomentMode& mode) noexcept
    {
        return mode.leftReal != 0.0f || mode.leftImaginary != 0.0f
            || mode.rightReal != 0.0f || mode.rightImaginary != 0.0f
            || mode.leftMomentReal != 0.0f || mode.leftMomentImaginary != 0.0f
            || mode.rightMomentReal != 0.0f || mode.rightMomentImaginary != 0.0f;
    }

    // The ordered prefix can end in a partial group. Any parallel bank
    // starts at the next group boundary. Pass the union of audible groups
    // across configurations that can switch without resetting the bank.
    void Load(const std::array<ForceMomentMode, MaxModes>& modes, int modeCount,
              int orderedCount, const std::array<bool, groups>& heardGroups) noexcept
    {
        const auto sounds = [&modes] (int index)
        {
            return Heard(modes[static_cast<std::size_t>(index)]);
        };
        count = std::clamp(modeCount, 0, MaxModes);
        ordered = std::clamp(orderedCount, 0, count);
        const auto groupHeard = [&heardGroups] (int index)
        {
            return heardGroups[static_cast<std::size_t>(index / lanes)];
        };
        soundingOrdered = ordered;
        while (soundingOrdered > 0 && !groupHeard(soundingOrdered - 1)
               && !sounds(soundingOrdered - 1))
            --soundingOrdered;
        soundingCount = count;
        const int parallel = (ordered + lanes - 1) / lanes * lanes;
        while (soundingCount > parallel && !groupHeard(soundingCount - 1)
               && !sounds(soundingCount - 1))
            --soundingCount;
        for (int group = 0; group < groups; ++group)
        {
            const auto slot = static_cast<std::size_t>(group);
            bool groupSilent = true;
            for (int index = group * lanes; index < (group + 1) * lanes; ++index)
            {
                const bool activeSlot = index < ordered
                    || (index >= parallel && index < count);
                groupSilent = groupSilent && (!activeSlot || !sounds(index));
            }
            groupKind[slot] = !groupSilent ? soundingGroup
                : heardGroups[slot] ? restingGroup : unheardGroup;
        }
        for (int group = groups - 1; group >= 0; --group)
        {
            const auto slot = static_cast<std::size_t>(group);
            runEnd[slot] = static_cast<std::uint8_t>(group + 1 < groups
                    && groupKind[slot + 1] == groupKind[slot]
                ? runEnd[slot + 1] : group + 1);
        }
        for (int index = 0; index < capacity; ++index)
        {
            const auto slot = static_cast<std::size_t>(index);
            const ForceMomentMode mode = index < count ? modes[slot] : ForceMomentMode {};
            poleReal[slot] = mode.poleReal;
            poleImaginary[slot] = mode.poleImaginary;
            leftReal[slot] = mode.leftReal;
            leftImaginary[slot] = mode.leftImaginary;
            rightReal[slot] = mode.rightReal;
            rightImaginary[slot] = mode.rightImaginary;
            leftMomentReal[slot] = mode.leftMomentReal;
            leftMomentImaginary[slot] = mode.leftMomentImaginary;
            rightMomentReal[slot] = mode.rightMomentReal;
            rightMomentImaginary[slot] = mode.rightMomentImaginary;
            if (index >= soundingCount || (index >= soundingOrdered && index < ordered)
                || groupKind[slot / lanes] == unheardGroup)
                real[slot] = imaginary[slot] = momentReal[slot] = momentImaginary[slot] = 0.0f;
        }
    }

    void Clear() noexcept
    {
        real.fill(0.0f);
        imaginary.fill(0.0f);
        momentReal.fill(0.0f);
        momentImaginary.fill(0.0f);
        flushPhase = 0;
    }

    bool IsQuiet() const noexcept
    {
        for (int i = 0; i < soundingCount; ++i)
        {
            if (i >= soundingOrdered && i < ordered)
                continue;
            const auto slot = static_cast<std::size_t>(i);
            if (real[slot] != 0.0f || imaginary[slot] != 0.0f
                || momentReal[slot] != 0.0f || momentImaginary[slot] != 0.0f)
                return false;
        }
        return true;
    }

    Stereo Render(float force, float moment, ForceMomentTier tier = ForceMomentTier::Baseline) noexcept
    {
        if (!math::IsFinite(force))
            force = 0.0f;
        if (!math::IsFinite(moment))
            moment = 0.0f;
        const bool flushing = ++flushPhase >= flushPeriod;
        if (flushing)
            flushPhase = 0;
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__clang__) || defined(__GNUC__)) && !defined(PROTOCODUSDSP_SCALAR_LANES)
        if (tier == ForceMomentTier::Avx2Fma)
            return RenderFma(force, moment, flushing);
        if (tier == ForceMomentTier::Avx2)
            return RenderAvx2(force, moment, flushing);
#else
        (void)tier;
#endif
        return RenderFour(force, moment, flushing);
    }

private:
    // Each lane accumulates every fourth mode. The scalar implementation
    // also reduces in pairs so a change of compiler preserves the sum.
#if defined(__clang__) || defined(__GNUC__)
    __attribute__((always_inline))
#endif
    inline Stereo RenderFour(float force, float moment, bool flushing) noexcept
    {
        Stereo output;
#if (defined(__clang__) || defined(__GNUC__)) && !defined(PROTOCODUSDSP_SCALAR_LANES)
        typedef float Vector __attribute__((vector_size(16), aligned(4), may_alias));
        typedef std::int32_t Mask __attribute__((vector_size(16), aligned(4), may_alias));
        const auto load = [] (const Lanes& values, int index)
        {
            Vector value;
            __builtin_memcpy(&value, values.data() + index, sizeof(value));
            return value;
        };
        const auto store = [] (Lanes& values, int index, Vector value)
        {
            __builtin_memcpy(values.data() + index, &value, sizeof(value));
        };
        const Vector forceLanes = { force, force, force, force };
        const Vector momentLanes = { moment, moment, moment, moment };
        const auto rest = [&] (int index)
        {
            const Vector pr = load(poleReal, index);
            const Vector pim = load(poleImaginary, index);
            const Vector re = load(real, index);
            const Vector im = load(imaginary, index);
            const Vector mr = load(momentReal, index);
            const Vector mi = load(momentImaginary, index);
            store(real, index, forceLanes + pr * re - pim * im);
            store(imaginary, index, pim * re + pr * im);
            store(momentReal, index, momentLanes + pr * mr - pim * mi);
            store(momentImaginary, index, pim * mr + pr * mi);
        };
        Vector leftSum = { 0.0f, 0.0f, 0.0f, 0.0f };
        Vector rightSum = { 0.0f, 0.0f, 0.0f, 0.0f };
        // The first `valid` lanes of a group advanced and summed.
        const auto add = [&] (int index, int valid)
        {
            const Vector pr = load(poleReal, index);
            const Vector pim = load(poleImaginary, index);
            const Vector re = load(real, index);
            const Vector im = load(imaginary, index);
            const Vector mr = load(momentReal, index);
            const Vector mi = load(momentImaginary, index);
            const Vector nextReal = forceLanes + pr * re - pim * im;
            const Vector nextImaginary = pim * re + pr * im;
            const Vector nextMomentReal = momentLanes + pr * mr
                                        - pim * mi;
            const Vector nextMomentImaginary = pim * mr
                                             + pr * mi;
            Vector leftPart = load(leftReal, index) * nextReal
                - load(leftImaginary, index) * nextImaginary
                + load(leftMomentReal, index) * nextMomentReal
                - load(leftMomentImaginary, index) * nextMomentImaginary;
            Vector rightPart = load(rightReal, index) * nextReal
                - load(rightImaginary, index) * nextImaginary
                + load(rightMomentReal, index) * nextMomentReal
                - load(rightMomentImaginary, index) * nextMomentImaginary;
            store(real, index, nextReal);
            store(imaginary, index, nextImaginary);
            store(momentReal, index, nextMomentReal);
            store(momentImaginary, index, nextMomentImaginary);
            if (valid < lanes)
            {
                const Mask lane = { 0, 1, 2, 3 };
                const Mask summed = lane < valid;
                leftPart = reinterpret_cast<Vector>(reinterpret_cast<Mask>(leftPart) & summed);
                rightPart = reinterpret_cast<Vector>(reinterpret_cast<Mask>(rightPart) & summed);
            }
            leftSum += leftPart;
            rightSum += rightPart;
        };
        const auto runs = [&] (int index, int limit)
        {
            while (index < limit)
            {
                const auto slot = static_cast<std::size_t>(index) / lanes;
                const GroupKind kind = groupKind[slot];
                const int end = std::min(static_cast<int>(runEnd[slot]) * lanes, limit);
                if (kind == unheardGroup)
                    index = end;
                else if (kind == restingGroup)
                    for (; index < end; index += lanes)
                        rest(index);
                else
                    for (; index < end; index += lanes)
                        add(index, lanes);
            }
        };
        const int fullOrdered = soundingOrdered / lanes * lanes;
        runs(0, fullOrdered);
        if (fullOrdered < soundingOrdered)
        {
            const auto tailKind = groupKind[static_cast<std::size_t>(fullOrdered / lanes)];
            if (tailKind == restingGroup)
                rest(fullOrdered);
            else if (tailKind == soundingGroup)
                add(fullOrdered, soundingOrdered - fullOrdered);
        }
        const int parallel = (ordered + lanes - 1) / lanes * lanes;
        const int fullCount = std::max(parallel, soundingCount / lanes * lanes);
        runs(parallel, fullCount);
        if (fullCount < soundingCount)
        {
            const auto tailKind = groupKind[static_cast<std::size_t>(fullCount / lanes)];
            if (tailKind == restingGroup)
                rest(fullCount);
            else if (tailKind == soundingGroup)
                add(fullCount, soundingCount - fullCount);
        }
        output.left = 2.0f * ((leftSum[0] + leftSum[1]) + (leftSum[2] + leftSum[3]));
        output.right = 2.0f * ((rightSum[0] + rightSum[1]) + (rightSum[2] + rightSum[3]));
        if (flushing)
        {
            // IEEE binary32 magnitude bits increase with finite positive value.
            // 0x0da24260 is exactly the float 1e-30 threshold; equality is
            // retained. Values below 1e-30, -0.0, NaN, and +-Inf flush to +0.
            static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
                          "body state flush requires IEEE binary32");
            const auto flush = [&] (Lanes& values, int index)
            {
                const Mask bits = reinterpret_cast<Mask>(load(values, index));
                const Mask magnitude = bits & 0x7fffffff;
                const Mask keep = (magnitude >= 0x0da24260) & (magnitude < 0x7f800000);
                store(values, index, reinterpret_cast<Vector>(bits & keep));
            };
            for (int index = 0; index < soundingCount; index += lanes)
            {
                flush(real, index);
                flush(imaginary, index);
                flush(momentReal, index);
                flush(momentImaginary, index);
            }
        }
#else
        std::array<float, lanes> leftSum {}, rightSum {};
        const int parallel = (ordered + lanes - 1) / lanes * lanes;
        for (int index = 0; index < soundingCount; ++index)
        {
            if (index >= soundingOrdered && index < ordered)
                continue;
            const auto kind = groupKind[static_cast<std::size_t>(index / lanes)];
            if (kind == unheardGroup)
                continue;
            const auto i = static_cast<std::size_t>(index);
            const float nextReal = force + poleReal[i] * real[i] - poleImaginary[i] * imaginary[i];
            const float nextImaginary = poleImaginary[i] * real[i] + poleReal[i] * imaginary[i];
            const float nextMomentReal = moment + poleReal[i] * momentReal[i]
                                       - poleImaginary[i] * momentImaginary[i];
            const float nextMomentImaginary = poleImaginary[i] * momentReal[i]
                                            + poleReal[i] * momentImaginary[i];
            // Match the valid-lane mask used by the partial SIMD group.
            // Retain its state, but exclude padding from both channels.
            if (kind == soundingGroup && (index < ordered || index >= parallel))
            {
                leftSum[i % lanes] += leftReal[i] * nextReal - leftImaginary[i] * nextImaginary
                    + leftMomentReal[i] * nextMomentReal - leftMomentImaginary[i] * nextMomentImaginary;
                rightSum[i % lanes] += rightReal[i] * nextReal - rightImaginary[i] * nextImaginary
                    + rightMomentReal[i] * nextMomentReal - rightMomentImaginary[i] * nextMomentImaginary;
            }
            real[i] = nextReal;
            imaginary[i] = nextImaginary;
            momentReal[i] = nextMomentReal;
            momentImaginary[i] = nextMomentImaginary;
        }
        output.left = 2.0f * ((leftSum[0] + leftSum[1]) + (leftSum[2] + leftSum[3]));
        output.right = 2.0f * ((rightSum[0] + rightSum[1]) + (rightSum[2] + rightSum[3]));
        if (flushing)
        {
            const auto flushed = [] (float value) noexcept
            {
                return math::IsFinite(value) ? math::FlushTiny(value, 1.0e-30f) : 0.0f;
            };
            for (int index = 0; index < soundingCount; ++index)
            {
                const auto i = static_cast<std::size_t>(index);
                real[i] = flushed(real[i]);
                imaginary[i] = flushed(imaginary[i]);
                momentReal[i] = flushed(momentReal[i]);
                momentImaginary[i] = flushed(momentImaginary[i]);
            }
        }
#endif
        return output;
    }

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__clang__) || defined(__GNUC__)) && !defined(PROTOCODUSDSP_SCALAR_LANES)
    // Keep eight-wide vectors inside the target function. Passing them
    // by value through a baseline lambda would change the calling ABI.
    // In Clang the FMA tier contracts only the eight-wide output products,
    // keeping feedback and partial groups on the four-lane trajectory.
    template <bool AllowFma>
    __attribute__((always_inline))
    inline Stereo RenderEight(float force, float moment, bool flushing) noexcept
    {
        Stereo output;
        typedef float Vector8 __attribute__((vector_size(32), aligned(4), may_alias));
        typedef float Vector4 __attribute__((vector_size(16), aligned(4), may_alias));
        typedef std::int32_t Mask4 __attribute__((vector_size(16), aligned(4), may_alias));
        static_assert(alignof(Vector8) == 4 && alignof(Vector4) == 4 && alignof(Mask4) == 4,
                      "body modal arrays require unaligned SIMD loads");
        const auto load8 = [] (const Lanes& values, int index, Vector8& value) __attribute__((always_inline))
        {
            __builtin_memcpy(&value, values.data() + index, sizeof(value));
        };
        const auto store8 = [] (Lanes& values, int index, const Vector8& value) __attribute__((always_inline))
        {
            __builtin_memcpy(values.data() + index, &value, sizeof(value));
        };
        const auto load4 = [] (const Lanes& values, int index, Vector4& value) __attribute__((always_inline))
        {
            __builtin_memcpy(&value, values.data() + index, sizeof(value));
        };
        const auto store4 = [] (Lanes& values, int index, const Vector4& value) __attribute__((always_inline))
        {
            __builtin_memcpy(values.data() + index, &value, sizeof(value));
        };
        const Vector8 force8 = { force, force, force, force, force, force, force, force };
        const Vector8 moment8 = { moment, moment, moment, moment, moment, moment, moment, moment };
        const Vector4 force4 = { force, force, force, force };
        const Vector4 moment4 = { moment, moment, moment, moment };
        const auto rest8 = [&] (int index) __attribute__((always_inline))
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
            Vector8 pr, pim, re, im, mr, mi;
            load8(poleReal, index, pr);
            load8(poleImaginary, index, pim);
            load8(real, index, re);
            load8(imaginary, index, im);
            load8(momentReal, index, mr);
            load8(momentImaginary, index, mi);
            store8(real, index, force8 + pr * re - pim * im);
            store8(imaginary, index, pim * re + pr * im);
            store8(momentReal, index, moment8 + pr * mr - pim * mi);
            store8(momentImaginary, index, pim * mr + pr * mi);
        };
        const auto rest4 = [&] (int index) __attribute__((always_inline))
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
            Vector4 pr, pim, re, im, mr, mi;
            load4(poleReal, index, pr);
            load4(poleImaginary, index, pim);
            load4(real, index, re);
            load4(imaginary, index, im);
            load4(momentReal, index, mr);
            load4(momentImaginary, index, mi);
            store4(real, index, force4 + pr * re - pim * im);
            store4(imaginary, index, pim * re + pr * im);
            store4(momentReal, index, moment4 + pr * mr - pim * mi);
            store4(momentImaginary, index, pim * mr + pr * mi);
        };
        Vector8 leftSum8 {};
        Vector8 rightSum8 {};
        Vector4 leftSum4 {};
        Vector4 rightSum4 {};
        const auto stepState8 = [&] (int index, Vector8& nextReal, Vector8& nextImaginary,
                                     Vector8& nextMomentReal, Vector8& nextMomentImaginary) __attribute__((always_inline))
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
            Vector8 pr, pim, re, im, mr, mi;
            load8(poleReal, index, pr);
            load8(poleImaginary, index, pim);
            load8(real, index, re);
            load8(imaginary, index, im);
            load8(momentReal, index, mr);
            load8(momentImaginary, index, mi);
            nextReal = force8 + pr * re - pim * im;
            nextImaginary = pim * re + pr * im;
            nextMomentReal = moment8 + pr * mr - pim * mi;
            nextMomentImaginary = pim * mr + pr * mi;
            store8(real, index, nextReal);
            store8(imaginary, index, nextImaginary);
            store8(momentReal, index, nextMomentReal);
            store8(momentImaginary, index, nextMomentImaginary);
        };
        const auto add8 = [&] (int index) __attribute__((always_inline))
        {
            Vector8 nextReal, nextImaginary, nextMomentReal, nextMomentImaginary;
            stepState8(index, nextReal, nextImaginary, nextMomentReal, nextMomentImaginary);
            Vector8 lr, li, lmr, lmi, rr, ri, rmr, rmi;
            load8(leftReal, index, lr);
            load8(leftImaginary, index, li);
            load8(leftMomentReal, index, lmr);
            load8(leftMomentImaginary, index, lmi);
            load8(rightReal, index, rr);
            load8(rightImaginary, index, ri);
            load8(rightMomentReal, index, rmr);
            load8(rightMomentImaginary, index, rmi);
            const auto accumulate = [&] (Vector8& sum, const Vector8& r, const Vector8& i,
                                         const Vector8& mr, const Vector8& mi) __attribute__((always_inline))
            {
                if constexpr (AllowFma)
                {
                    if constexpr (Order == WideResidueOrder::Terms)
                        sum = sum + r * nextReal - i * nextImaginary
                            + mr * nextMomentReal - mi * nextMomentImaginary;
                    else
                    {
                        const Vector8 part = r * nextReal - i * nextImaginary
                            + mr * nextMomentReal - mi * nextMomentImaginary;
                        sum += part;
                    }
                }
                else
                {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
                    const Vector8 a = r * nextReal, b = i * nextImaginary;
                    const Vector8 c = mr * nextMomentReal, d = mi * nextMomentImaginary;
                    if constexpr (Order == WideResidueOrder::Terms)
                        sum = sum + a - b + c - d;
                    else
                        sum += a - b + c - d;
                }
            };
            accumulate(leftSum8, lr, li, lmr, lmi);
            accumulate(rightSum8, rr, ri, rmr, rmi);
        };
        const auto add4 = [&] (int index, int valid) __attribute__((always_inline))
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
            Vector4 pr, pim, re, im, mr, mi;
            load4(poleReal, index, pr);
            load4(poleImaginary, index, pim);
            load4(real, index, re);
            load4(imaginary, index, im);
            load4(momentReal, index, mr);
            load4(momentImaginary, index, mi);
            const Vector4 nextReal = force4 + pr * re - pim * im;
            const Vector4 nextImaginary = pim * re + pr * im;
            const Vector4 nextMomentReal = moment4 + pr * mr - pim * mi;
            const Vector4 nextMomentImaginary = pim * mr + pr * mi;
            Vector4 lr, li, lmr, lmi, rr, ri, rmr, rmi;
            load4(leftReal, index, lr);
            load4(leftImaginary, index, li);
            load4(leftMomentReal, index, lmr);
            load4(leftMomentImaginary, index, lmi);
            load4(rightReal, index, rr);
            load4(rightImaginary, index, ri);
            load4(rightMomentReal, index, rmr);
            load4(rightMomentImaginary, index, rmi);
            Vector4 leftPart = lr * nextReal - li * nextImaginary
                + lmr * nextMomentReal - lmi * nextMomentImaginary;
            Vector4 rightPart = rr * nextReal - ri * nextImaginary
                + rmr * nextMomentReal - rmi * nextMomentImaginary;
            store4(real, index, nextReal);
            store4(imaginary, index, nextImaginary);
            store4(momentReal, index, nextMomentReal);
            store4(momentImaginary, index, nextMomentImaginary);
            if (valid < lanes)
            {
                const Mask4 lane = { 0, 1, 2, 3 };
                const Mask4 summed = lane < valid;
                leftPart = reinterpret_cast<Vector4>(reinterpret_cast<Mask4>(leftPart) & summed);
                rightPart = reinterpret_cast<Vector4>(reinterpret_cast<Mask4>(rightPart) & summed);
            }
            leftSum4 += leftPart;
            rightSum4 += rightPart;
        };
        const int fullOrdered = soundingOrdered / lanes * lanes;
        const int parallel = (ordered + lanes - 1) / lanes * lanes;
        const int fullCount = std::max(parallel, soundingCount / lanes * lanes);
        const std::array<int, 2> passStart { 0, parallel };
        const std::array<int, 2> passLimit { fullOrdered, fullCount };
        const std::array<int, 2> passTail { soundingOrdered, soundingCount };
        for (int pass = 0; pass < 2; ++pass)
        {
            int index = passStart[static_cast<std::size_t>(pass)];
            const int limit = passLimit[static_cast<std::size_t>(pass)];
            while (index < limit)
            {
                const auto slot = static_cast<std::size_t>(index) / lanes;
                const GroupKind kind = groupKind[slot];
                const int end = std::min(static_cast<int>(runEnd[slot]) * lanes, limit);
                if (kind == unheardGroup)
                    index = end;
                else if (kind == restingGroup)
                {
                    for (; index + 8 <= end; index += 8)
                        rest8(index);
                    for (; index < end; index += lanes)
                        rest4(index);
                }
                else
                {
                    for (; index + 8 <= end; index += 8)
                        add8(index);
                    for (; index < end; index += lanes)
                        add4(index, lanes);
                }
            }
            const int tail = passTail[static_cast<std::size_t>(pass)];
            if (limit < tail)
            {
                const auto tailKind = groupKind[static_cast<std::size_t>(limit / lanes)];
                if (tailKind == restingGroup)
                    rest4(limit);
                else if (tailKind == soundingGroup)
                    add4(limit, tail - limit);
            }
        }
        const auto foldSum = [] (const Vector8& sum8, const Vector4& sum4) __attribute__((always_inline))
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
            Vector4 low, high;
            __builtin_memcpy(&low, &sum8, sizeof(low));
            __builtin_memcpy(&high, reinterpret_cast<const char*>(&sum8) + sizeof(low), sizeof(high));
            const Vector4 total = (low + high) + sum4;
            return 2.0f * ((total[0] + total[1]) + (total[2] + total[3]));
        };
        output.left = foldSum(leftSum8, leftSum4);
        output.right = foldSum(rightSum8, rightSum4);
        if (flushing)
            FlushEight();
        return output;
    }

    __attribute__((target("avx2"), noinline))
    void FlushEight() noexcept
    {
        static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
                      "body state flush requires IEEE binary32");
        typedef float Vector8 __attribute__((vector_size(32), aligned(4), may_alias));
        typedef std::int32_t Mask8 __attribute__((vector_size(32), aligned(4), may_alias));
        typedef float Vector4 __attribute__((vector_size(16), aligned(4), may_alias));
        typedef std::int32_t Mask4 __attribute__((vector_size(16), aligned(4), may_alias));
        Lanes* const channels[4] { &real, &imaginary, &momentReal, &momentImaginary };
        int index = 0;
        for (; index + 8 <= soundingCount; index += 8)
        {
            for (Lanes* channel : channels)
            {
                Vector8 raw;
                __builtin_memcpy(&raw, channel->data() + index, sizeof(raw));
                const Mask8 bits = reinterpret_cast<Mask8>(raw);
                const Mask8 magnitude = bits & 0x7fffffff;
                const Mask8 keep = (magnitude >= 0x0da24260) & (magnitude < 0x7f800000);
                const Vector8 cleared = reinterpret_cast<Vector8>(bits & keep);
                __builtin_memcpy(channel->data() + index, &cleared, sizeof(cleared));
            }
        }
        for (; index < soundingCount; index += lanes)
        {
            for (Lanes* channel : channels)
            {
                Vector4 raw;
                __builtin_memcpy(&raw, channel->data() + index, sizeof(raw));
                const Mask4 bits = reinterpret_cast<Mask4>(raw);
                const Mask4 magnitude = bits & 0x7fffffff;
                const Mask4 keep = (magnitude >= 0x0da24260) & (magnitude < 0x7f800000);
                const Vector4 cleared = reinterpret_cast<Vector4>(bits & keep);
                __builtin_memcpy(channel->data() + index, &cleared, sizeof(cleared));
            }
        }
    }

    // When the whole translation unit targets FMA, a no-fma function
    // cannot inline its accessors. Keep that target and inhibit contraction
    // in the arithmetic itself (Clang) or on the wrapper (GCC).
#if defined(__FMA__) && defined(__clang__)
    __attribute__((target("avx2"), noinline))
#elif defined(__FMA__)
    __attribute__((target("avx2"), optimize("fp-contract=off"), noinline))
#else
    __attribute__((target("avx2,no-fma"), noinline))
#endif
    Stereo RenderAvx2(float force, float moment, bool flushing) noexcept
    {
        return RenderEight<false>(force, moment, flushing);
    }

    __attribute__((target("avx2,fma"), noinline))
    Stereo RenderFma(float force, float moment, bool flushing) noexcept
    {
        return RenderEight<true>(force, moment, flushing);
    }
#endif
};

} // namespace protocodus::dsp::modal
