#pragma once

// A pluck arriving on an already moving string. Views borrow active
// power-of-two float rings. The caller retains the write cursor, filter
// memories, first-trip history and any scratch space for the new release.
#include "ProtocodusDSP/Math/Builtins.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>

namespace protocodus::dsp::filters {

// Limit constructive interference to the new stroke's own work. Negative
// interference can dissipate energy but never makes a soft stroke louder.
inline float RepluckGain(double energy, double cross) noexcept
{
    if (cross > 0.0 && energy > 0.0)
        return static_cast<float>(energy / (cross + math::Sqrt(cross * cross + energy * energy)));
    return 1.0f;
}

template <class History>
class RepluckCycle
{
public:
    RepluckCycle(History& history, int write, float samples) noexcept
        : history_(history), cursor_(static_cast<std::size_t>(write) - 1),
          mask_(history.size() - 1), period_(samples)
    {
        const auto size = history.size();
        // The cyclic contact taps add two sample ages in an int.
        if (size >= 8 && size <= std::numeric_limits<int>::max() / 2 && (size & mask_) == 0
            && math::IsFinite(samples) && samples >= 3.0f && samples <= static_cast<float>(size))
        {
            length_ = std::clamp(static_cast<int>(math::Ceil(samples)) + 1, 4, static_cast<int>(size) - 2);
            period_ = math::Min(samples, static_cast<float>(length_ - 1));
        }
    }

    int Length() const noexcept { return length_; }

    // Constrain displacement and optionally velocity. Return true only if
    // the observer must ignore a discontinuity introduced by this contact.
    bool Condition(float position, bool stopVelocity, float engagement = 1.0f) noexcept
    {
        if (!length_ || !(position > 0.0f && position < 1.0f) || !(engagement > 0.0f && engagement <= 1.0f))
            return false;
        return stopVelocity ? Project<2>(position, engagement) : Project<1>(position, engagement);
    }

private:
    template <std::size_t axes>
    bool Project(float position, float engagement) noexcept
    {
        const int length = length_;
        const float period = period_;
        // Observe both sides of the contact at fractional positions.
        const float travel = 0.5f * period * position;
        const float reflected = period - travel;
        int directAge = static_cast<int>(travel);
        int reflectedAge = static_cast<int>(reflected);
        double directFraction = travel - directAge;
        double reflectedFraction = reflected - reflectedAge;
        if (directAge >= length - 1)
        {
            directAge = length - 2;
            directFraction = 1.0;
        }
        if (reflectedAge >= length - 1)
        {
            reflectedAge = length - 2;
            reflectedFraction = 1.0;
        }
        std::array<std::array<int, 8>, 2> ages {};
        std::array<std::array<double, 8>, 2> weights {};
        ages[0] = { reflectedAge, reflectedAge + 1, directAge, directAge + 1 };
        weights[0] = { 1.0 - reflectedFraction, reflectedFraction,
                       -(1.0 - directFraction), -directFraction };
        // One ideal cyclic advance of the same field, minus its current point
        // observation, is the local velocity functional in wave/sample units.
        for (std::size_t tap = 0; tap < 4; ++tap)
        {
            ages[1][tap] = (ages[0][tap] + length - 1) % length;
            weights[1][tap] = weights[0][tap];
            ages[1][tap + 4] = ages[0][tap];
            weights[1][tap + 4] = -weights[0][tap];
        }
        // Only the fractional observation taps change the integrated
        // contact weight. Order their ages once for both passes.
        struct ContactEvent
        {
            int age {};
            std::array<double, 2> weight {};
        };
        std::array<ContactEvent, 12> events {};
        std::size_t eventCount = 0;
        for (std::size_t axis = 0; axis < axes; ++axis)
            for (std::size_t tap = 0; tap < (axis == 0 ? 4 : 8); ++tap)
            {
                const int age = ages[axis][tap];
                if (age < 0 || age >= length)
                    continue;
                std::size_t event = 0;
                while (event < eventCount && events[event].age < age)
                    ++event;
                if (event == eventCount || events[event].age != age)
                {
                    for (std::size_t next = eventCount; next > event; --next)
                        events[next] = events[next - 1];
                    events[event] = ContactEvent { age, {} };
                    ++eventCount;
                }
                // Accumulate while inserting. Equal ages still see the taps
                // in their original order, without another search per event.
                events[event].weight[axis] += weights[axis][tap];
            }
        // Integrate the contact weights twice to solve the cyclic discrete
        // Laplacian. This yields the deflection under a static point force.
        // Project in the slope inner product, including the wrap edge. A
        // rigid displacement constraint removes cross^2 / norm from the
        // sum of squared slopes before rounding. Only the travelling field
        // participates. Filter memories and body energy stay with the model.
        std::array<double, 2> firstSlope {}, cross {}, norm {}, wave {}, waveSum {};
        for (std::size_t axis = 0; axis < axes; ++axis)
            for (std::size_t tap = 0; tap < (axis == 0 ? 4 : 8); ++tap)
                firstSlope[axis] += (length - 1 - ages[axis][tap]) * weights[axis][tap] / length;
        // A contact event changes the next slope. Walk constant-slope
        // spans so neither pass has to find the next event per sample.
        // Keep every sample addition in chronological order.
        const auto spans = [&](auto visit) {
            std::array<double, 2> cumulative {};
            int begin = 0;
            for (std::size_t e = 0; e <= eventCount; ++e)
            {
                const int end = e < eventCount ? events[e].age + 1 : length;
                const std::array<double, 2> slope {
                    firstSlope[0] - cumulative[0], firstSlope[1] - cumulative[1] };
                visit(begin, end, slope);
                if (e < eventCount)
                {
                    cumulative[0] += events[e].weight[0];
                    cumulative[1] += events[e].weight[1];
                }
                begin = end;
            }
        };
        double mixedNorm = 0.0;
        double previous = At(length - 1);
        spans([&](int begin, int end, const auto& slope) {
            for (int age = begin; age < end; ++age)
            {
                const double current = At(age);
                for (std::size_t a = 0; a < axes; ++a)
                {
                    cross[a] += (current - previous) * slope[a];
                    norm[a] += slope[a] * slope[a];
                    wave[a] += slope[a];
                    waveSum[a] += wave[a];
                }
                if constexpr (axes == 2)
                    mixedNorm += slope[0] * slope[1];
                previous = current;
            }
        });
        if (!(norm[0] > 0.0) || !math::IsFinite(cross[0]))
            return false;
        std::array<double, 2> removed { cross[0] / norm[0], 0.0 };
        const double determinant = norm[0] * norm[1] - mixedNorm * mixedNorm;
        if (axes == 2 && determinant > 1.0e-12 * norm[0] * norm[1])
        {
            removed[0] = (cross[0] * norm[1] - cross[1] * mixedNorm) / determinant;
            removed[1] = (cross[1] * norm[0] - cross[0] * mixedNorm) / determinant;
        }
        // A compliant catch removes a fraction of the rigid correction. The
        // slope-energy removed is then (2g - g*g) times the rigid removal.
        removed[0] *= engagement;
        removed[1] *= engagement;
        if (removed[0] == 0.0 && removed[1] == 0.0)
            return false;
        wave = {};
        const std::array<double, 2> mean { waveSum[0] / length, waveSum[1] / length };
        spans([&](int begin, int end, const auto& slope) {
            for (int age = begin; age < end; ++age)
            {
                double correction = 0.0;
                for (std::size_t a = 0; a < axes; ++a)
                {
                    wave[a] += slope[a];
                    correction += removed[a] * (wave[a] - mean[a]);
                }
                At(age) = static_cast<float>(At(age) - correction);
            }
        });
        return true;
    }

public:
    // Energy of the aligned increment and its cross term with this field.
    // Supply Length() floats of disjoint scratch to cache the interpolation
    // for Add. Omitting scratch recomputes exactly the same samples.
    template <class Other>
    std::array<double, 2> Work(const RepluckCycle<Other>& fresh, float* aligned = nullptr) const noexcept
    {
        std::array<double, 2> work {};
        if (!length_ || !fresh.Length())
            return work;
        double previous = At(length_ - 1);
        double increment = fresh.Aligned(length_ - 1, period_);
        for (int age = 0; age < length_; ++age)
        {
            const double current = At(age);
            const double next = fresh.Aligned(age, period_);
            if (aligned)
                aligned[age] = static_cast<float>(next);
            const double slope = next - increment;
            work[0] += slope * slope;
            work[1] += (current - previous) * slope;
            previous = current;
            increment = next;
        }
        return work;
    }

    template <class Other>
    void Add(const RepluckCycle<Other>& fresh, float gain, const float* aligned = nullptr) noexcept
    {
        if (!fresh.Length())
            return;
        for (int age = 0; age < length_; ++age)
            At(age) += gain * (aligned ? aligned[age] : fresh.Aligned(age, period_));
    }

private:
    template <class> friend class RepluckCycle;

    auto& At(int age) const noexcept
    {
        return history_.data()[(cursor_ - static_cast<std::size_t>(age)) & mask_];
    }

    float Aligned(int age, float previousPeriod) const noexcept
    {
        if (!(previousPeriod > 0.0f) || !math::IsFinite(previousPeriod))
            return 0.0f;
        const float rawAge = static_cast<float>(age) * period_ / previousPeriod;
        const float sourceAge = math::IsFinite(rawAge)
            ? math::Clamp(rawAge, 0.0f, static_cast<float>(length_)) : 0.0f;
        const int whole = static_cast<int>(sourceAge);
        const float part = sourceAge - whole;
        return At(whole) + part * (At(whole + 1) - At(whole));
    }

    History& history_;
    std::size_t cursor_, mask_;
    float period_;
    int length_ = 0;
};

} // namespace protocodus::dsp::filters
