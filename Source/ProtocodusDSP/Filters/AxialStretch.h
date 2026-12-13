#pragma once

// Integral of squared transverse slope along a folded string. The outgoing
// wave samples whole strides. The returning wave has a fractional spacing
// because stretch propagates with a finite longitudinal travel time.

#include "ProtocodusDSP/Math/Simd.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#if defined(PROTOCODUSDSP_VECTOR_LANES) \
    && (defined(JUKEBOX_SDK) || defined(__aarch64__) || defined(__ARM_NEON) \
        || (defined(__SSE2__) && defined(__x86_64__)))
#define PROTOCODUSDSP_AXIAL_VECTORS 1
#endif

namespace protocodus::dsp::filters {

// Keep one per loop outside any frequently cleared voice state. A longer
// string uses the same calculation without storing the interpolation taps.
template <int Capacity = 128>
class AxialCellTable
{
public:
    int Filled() const noexcept { return filled; }
    std::uint32_t PeriodBits() const noexcept { return periodBits; }

private:
    friend class AxialStretch;
    static_assert(Capacity > 0, "A cell table needs positive capacity");
    std::uint32_t periodBits = 0, spanBits = 0;
    int filled = 0;
    std::array<std::int32_t, Capacity> back {};
    std::array<float, Capacity> part {};
};

// A single running vector and two alternating vectors have different
// rounding histories. Choose the grouping used to calibrate the string.
enum class AxialReduction { Single, Alternating };

class AxialStretch
{
public:
    // The vector loop has several stride specializations. Keep its lambdas
    // inline so the two carry vectors can stay in registers across groups.
    //
    // The power-of-two history's write index points at the next sample.
    // period and roundTrip are in samples. Zero roundTrip gives a grid
    // without retardation. validAge starts at zero on rewriting a string.
    // Rings from 8 to 2^20 samples keep the last cell resolvable in float.
    template <AxialReduction Order, class History, int Capacity>
#if defined(PROTOCODUSDSP_AXIAL_VECTORS)
    __attribute__((always_inline))
#endif
    float SlopeIntegral(const History& history, int writeIndex, float period,
                        float roundTrip, int stride, int validAge,
                        AxialCellTable<Capacity>& table) noexcept
    {
        const auto size = history.size();
        if (size < 8 || size > (1u << 20) || (size & (size - 1)) != 0
            || !(period >= 1.0f && period <= static_cast<float>(size)
                 && roundTrip >= 0.0f && stride >= 1))
            return 0.0f;
        const auto mask = static_cast<unsigned>(size - 1);
        const auto newest = (static_cast<unsigned>(writeIndex) - 1u) & mask;
        const float* line = history.data();
        const auto tap = [=](float age)
        {
            const int whole = static_cast<int>(age);
            const float part = age - static_cast<float>(whole);
            const unsigned at = newest - static_cast<unsigned>(whole);
            const float a = line[at & mask], b = line[(at - 1u) & mask];
            return a + part * (b - a);
        };

        if (periodBits_ != math::BitsOf(period) || tripBits_ != math::BitsOf(roundTrip) || stride_ != stride)
            Configure(period, roundTrip, stride);

        // A newly released shape was held still before the release.
        // Never ask it for history older than the shape or the ring.
        const float valid = static_cast<float>(validAge);
        const float room = static_cast<float>(size - 4) - period;
        float outgoing = line[newest], returning = tap(period);
        float sum = 0.0f;
        if (retarded_ == 0.0f || (valid >= retarded_ && room >= retarded_))
        {
            sum = Interior<Order>(line, mask, newest, period, outgoing, returning, table) * width_;
            const float out = tap(outgoingEnd_) - outgoing;
            const float in = tap(retarded_) - returning;
            const auto quotients = math::Float2Fast::Of(out, in)
                                 / math::Float2Fast::Of(lastOut_, lastIn_);
            const float slope = quotients[0] + quotients[1];
            return sum + lastWidth_ * slope * slope;
        }

        const float reach = std::max(0.0f, std::min(valid, room));
        float outgoingAge = 0.0f, returningAge = period;
        for (int cell = 1; cell <= count_; ++cell)
        {
            const bool last = cell == count_;
            const float u = last ? period : width_ * static_cast<float>(cell);
            const float delay = std::min(shear_ * u, reach);
            const float nextOutAge = u + delay, nextInAge = period - u + delay;
            const float nextOut = tap(nextOutAge), nextIn = tap(nextInAge);
            const float slope = (nextOut - outgoing) / (outgoingAge - nextOutAge)
                              + (nextIn - returning) / (returningAge - nextInAge);
            sum += (last ? lastWidth_ : width_) * slope * slope;
            outgoingAge = nextOutAge;
            returningAge = nextInAge;
            outgoing = nextOut;
            returning = nextIn;
        }
        return sum;
    }

private:
    void Configure(float period, float roundTrip, int stride) noexcept
    {
        periodBits_ = math::BitsOf(period);
        tripBits_ = math::BitsOf(roundTrip);
        if (stride_ != stride)
        {
            stride_ = stride;
            outgoingScale_ = -1.0f / static_cast<float>(stride);
        }
        shear_ = std::min(roundTrip / period, 0.5f);
        retarded_ = shear_ * period;
        const float out = 1.0f + shear_, in = 1.0f - shear_;
        width_ = static_cast<float>(stride) / out;
        outgoingEnd_ = out * period;
        count_ = std::max(1, static_cast<int>(outgoingEnd_ / static_cast<float>(stride)));
        lastWidth_ = period - width_ * static_cast<float>(count_ - 1);
        lastOut_ = -lastWidth_ * out;
        lastIn_ = lastWidth_ * in;
        span_ = width_ * in;
        returningScale_ = 1.0f / span_;
        const int last = (count_ - 1) & ~3;
        // The returning ages decrease from at most period. Include both
        // samples of each fractional read. The furthest outgoing read is
        // the last interior cell of the last complete vector group.
        firstContiguous_ = std::max(static_cast<unsigned>(last * stride),
                                    static_cast<unsigned>(period) + 2u);
    }

#if defined(PROTOCODUSDSP_AXIAL_VECTORS)
    using F = math::Float4;
    using I = math::Int4;

    template <int Step>
    __attribute__((always_inline)) static F Outgoing(const float* p, int stride) noexcept
    {
#if defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 12)
        if constexpr (Step == 1)
        {
            const auto v = F::Load(p - 3);
            return {__builtin_shufflevector(v.v, v.v, 3, 2, 1, 0)};
        }
        if constexpr (Step == 2)
        {
            const auto lo = F::Load(p - 6), hi = F::Load(p - 3);
            return {__builtin_shufflevector(hi.v, lo.v, 3, 1, 6, 4)};
        }
#endif
        return F::Of(p[0], p[-stride], p[-2 * stride], p[-3 * stride]);
    }

    __attribute__((always_inline)) static F Returning(const float* head, I back, F part) noexcept
    {
#if defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 12)
        const auto p0 = math::Float2Fast::Load(head - 1 + back[0]);
        const auto p1 = math::Float2Fast::Load(head - 1 + back[1]);
        const auto p2 = math::Float2Fast::Load(head - 1 + back[2]);
        const auto p3 = math::Float2Fast::Load(head - 1 + back[3]);
        const auto lo = __builtin_shufflevector(p0.v, p1.v, 0, 1, 2, 3);
        const auto hi = __builtin_shufflevector(p2.v, p3.v, 0, 1, 2, 3);
        const F a {__builtin_shufflevector(lo, hi, 1, 3, 5, 7)};
        const F b {__builtin_shufflevector(lo, hi, 0, 2, 4, 6)};
#else
        const F a = F::Of(head[back[0]], head[back[1]], head[back[2]], head[back[3]]);
        const F b = F::Of(head[back[0] - 1], head[back[1] - 1], head[back[2] - 1], head[back[3] - 1]);
#endif
        return math::MulAdd(a, part, b - a);
    }

    __attribute__((always_inline)) static F Previous(F carry, F next) noexcept
    {
#if defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 12)
        return {__builtin_shufflevector(carry.v, next.v, 3, 4, 5, 6)};
#else
        return F::Of(carry[3], next[0], next[1], next[2]);
#endif
    }
#endif

    template <AxialReduction Order, int Capacity>
#if defined(PROTOCODUSDSP_AXIAL_VECTORS)
    __attribute__((always_inline))
#endif
    float Interior(const float* line, unsigned mask, unsigned newest, float period,
                   float& outgoing, float& returning, AxialCellTable<Capacity>& table) const noexcept
    {
        const int stride = stride_;
        int cell = 1;
        float sum = 0.0f;
        const auto at = [=](int age) { return line[(newest - static_cast<unsigned>(age)) & mask]; };
        const auto key = math::BitsOf(span_);
        const bool same = table.periodBits == periodBits_ && table.spanBits == key;
#if defined(PROTOCODUSDSP_AXIAL_VECTORS)
        const int groups = (count_ - 1) / 4;
        if (groups > 0)
        {
            F out = F::Of(0.0f, 0.0f, 0.0f, outgoing);
            F in = F::Of(0.0f, 0.0f, 0.0f, returning);
            F partial[2] {};
            const F outScale = F::Splat(outgoingScale_), inScale = F::Splat(returningScale_);
            const auto accumulate = [&](int group, F nextOut, F nextIn) __attribute__((always_inline))
            {
                const F dOut = nextOut - Previous(out, nextOut);
                const F dIn = nextIn - Previous(in, nextIn);
                const F slope {dOut.v * outScale.v + dIn.v * inScale.v};
                auto& target = partial[Order == AxialReduction::Single ? 0 : (group & 1)];
                target.v += slope.v * slope.v;
                out = nextOut;
                in = nextIn;
            };
            F cells = F::Of(1.0f, 2.0f, 3.0f, 4.0f);
            const auto positions = [&](I& back, F& part) __attribute__((always_inline))
            {
                const F age = math::MulSub(F::Splat(period), F::Splat(span_), cells);
                const I whole = math::ToInt4(age);
                part = age - math::ToFloat4(whole);
                back = -whole;
                cells += F::Splat(4.0f);
            };

            // All adjacent pairs and the last outgoing sample must fit
            // in the contiguous prefix. Otherwise mask every read.
            const int last = 4 * groups;
            if (__builtin_expect(newest >= firstContiguous_, 1))
            {
                const float* head = line + newest;
                const bool cached = last <= Capacity && same && table.filled >= last;
                const bool record = last <= Capacity && !cached;
                if (record)
                {
                    table.periodBits = periodBits_;
                    table.spanBits = key;
                    table.filled = last;
                }

                const auto run = [&](auto fixed, auto fromTable) __attribute__((always_inline))
                {
                    constexpr int step = decltype(fixed)::value;
                    const int distance = step > 0 ? step : stride;
                    const auto groupAt = [&](int group) __attribute__((always_inline))
                    {
                        const int index = 4 * group;
                        I back;
                        F part;
                        if constexpr (decltype(fromTable)::value)
                        {
                            back = I::Load(table.back.data() + index);
                            part = F::Load(table.part.data() + index);
                        }
                        else
                        {
                            positions(back, part);
                            if (record)
                            {
                                back.Store(table.back.data() + index);
                                part.Store(table.part.data() + index);
                            }
                        }
                        const auto offset = (static_cast<std::ptrdiff_t>(index) + 1) * distance;
                        const F nextOut = Outgoing<step>(head - offset, distance);
                        accumulate(group, nextOut, Returning(head, back, part));
                    };
                    if constexpr (Order == AxialReduction::Single)
                    {
                        for (int group = 0; group < groups; ++group)
                            groupAt(group);
                        return;
                    }
                    int group = 0;
                    for (; group + 1 < groups; group += 2)
                    {
                        groupAt(group);
                        groupAt(group + 1);
                    }
                    if (group < groups)
                        groupAt(group);
                };
                const auto select = [&](auto fromTable) __attribute__((always_inline))
                {
                    if (stride > 2) run(std::integral_constant<int, 0> {}, fromTable);
                    else if (stride == 1) run(std::integral_constant<int, 1> {}, fromTable);
                    else run(std::integral_constant<int, 2> {}, fromTable);
                };
                if (__builtin_expect(cached, 1)) select(std::true_type {});
                else select(std::false_type {});
            }
            else
            {
                for (int group = 0; group < groups; ++group)
                {
                    I back;
                    F part;
                    positions(back, part);
                    const int start = 1 + 4 * group;
                    const auto tap = [&](int k) { return at((start + k) * stride); };
                    const F nextOut = F::Of(tap(0), tap(1), tap(2), tap(3));
                    const F a = F::Of(at(-back[0]), at(-back[1]), at(-back[2]), at(-back[3]));
                    const F b = F::Of(at(1 - back[0]), at(1 - back[1]), at(1 - back[2]), at(1 - back[3]));
                    accumulate(group, nextOut, math::MulAdd(a, part, b - a));
                }
            }
            cell += last;
            outgoing = out[3];
            returning = in[3];
            const F total = partial[0] + partial[1];
            sum = (total[0] + total[1]) + (total[2] + total[3]);
        }
#else
        const bool cached = count_ - 1 <= Capacity && same && table.filled >= count_ - 1;
        const bool record = count_ - 1 <= Capacity && !cached;
        if (record)
        {
            table.periodBits = periodBits_;
            table.spanBits = key;
            table.filled = count_ - 1;
        }
#endif
        for (; cell < count_; ++cell)
        {
            int whole;
            float part;
#if !defined(PROTOCODUSDSP_AXIAL_VECTORS)
            if (cached)
            {
                whole = -table.back[cell - 1];
                part = table.part[cell - 1];
            }
            else
#endif
            {
                const float age = period - span_ * static_cast<float>(cell);
                whole = static_cast<int>(age);
                part = age - static_cast<float>(whole);
#if !defined(PROTOCODUSDSP_AXIAL_VECTORS)
                if (record)
                {
                    table.back[cell - 1] = -whole;
                    table.part[cell - 1] = part;
                }
#endif
            }
            const float nextOut = at(cell * stride);
            const float a = at(whole);
            const float nextIn = a + part * (at(whole + 1) - a);
            const float slope = (nextOut - outgoing) * outgoingScale_
                              + (nextIn - returning) * returningScale_;
            sum += slope * slope;
            outgoing = nextOut;
            returning = nextIn;
        }
        return sum;
    }

    std::uint32_t periodBits_ = 0, tripBits_ = 0;
    unsigned firstContiguous_ = 0;
    int stride_ = 0, count_ = 0;
    float shear_ = 0.0f, retarded_ = 0.0f, width_ = 0.0f, lastWidth_ = 0.0f;
    float outgoingEnd_ = 0.0f, lastOut_ = 0.0f, lastIn_ = 0.0f;
    float span_ = 0.0f, outgoingScale_ = 0.0f, returningScale_ = 0.0f;
};

} // namespace protocodus::dsp::filters

#undef PROTOCODUSDSP_AXIAL_VECTORS
