#pragma once

// A relaxing hand contact on a folded travelling-wave string. Scatter
// displacement increments so landing on a vibrating string preserves its
// instantaneous shape. The same spatial basis gathers and returns the waves.

#include "ProtocodusDSP/Filters/WaveguideStorage.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/RandomBits.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace protocodus::dsp::filters {

struct WaveguideContact
{
    bool active { false }, seeded { false };
    int firstAge { 0 }, secondAge { 0 };
    std::array<float, 4> spatialWeights { 1.0f, 0.0f, 1.0f, 0.0f };
    float firstFraction { 0.0f }, secondFraction { 0.0f };
    float coupling { 0.0f }, memoryGain { 0.0f }, offsetScale { 0.0f };
    float memory { 0.0f };
    int withdrawalSamples { 1 };
    float withdrawalInverseSamples { 1.0f }, withdrawalScale { 1.0f };
    std::array<float, 2> previousIncoming {};

    // Place two disjoint pairs of taps on a power-of-two delay line.
    // The period is the full round trip in samples. The position is a
    // fraction of the speaking length. Starting a contact resets its memory.
    void Begin(std::size_t capacity, float period, float position,
               float strength, int relaxationSamples) noexcept
    {
        *this = WaveguideContact {};
        if (capacity < 16 || capacity > (1u << 24) || (capacity & (capacity - 1)) != 0)
            return;
        const float length = Clamp(period, 8.0f, static_cast<float>(capacity) - 2.0f);
        const float first = Clamp(0.5f * length * Clamp(position, 0.02f, 0.98f),
                                  1.0f, 0.5f * length - 1.0f);
        const float second = length - first;
        firstAge = static_cast<int>(first);
        secondAge = static_cast<int>(second);
        const float a = first - static_cast<float>(firstAge);
        const float b = second - static_cast<float>(secondAge);
        firstFraction = a;
        secondFraction = b;

        // Squared norm two preserves the two-port energy bound when the
        // fractional phases differ. Compensate strength for normalization.
        const float power = 0.5f * ((1.0f - a) * (1.0f - a) + a * a
                                 + (1.0f - b) * (1.0f - b) + b * b);
        const float scale = 1.0f / math::Sqrt(power);
        spatialWeights = { (1.0f - a) * scale, a * scale,
                           (1.0f - b) * scale, b * scale };
        configure(Clamp(strength, 0.0f, 0.22f) * power, relaxationSamples);
    }

    // Retune a held contact without throwing away its stored velocity.
    void configure(float strength, int relaxationSamples) noexcept
    {
        withdrawalSamples = std::max(1, relaxationSamples);
        const double r = Clamp(strength, 0.0f, 0.22f);
        const double c = -math::Exp(-1.0 / withdrawalSamples);
        coupling = static_cast<float>(math::Sqrt(r * (1.0 - c * c)));
        memoryGain = static_cast<float>(-c);
        offsetScale = static_cast<float>(0.5 * math::Sqrt(r * (1.0 - c) / (1.0 + c)));
        withdrawalInverseSamples = 1.0f / static_cast<float>(withdrawalSamples);
        withdrawalScale = 1.0f;
        active = r > 0.0;
    }

    // Smoothly reach zero offset on the final sample before release.
    void withdraw(int remainingSamples) noexcept
    {
        const float x = std::min(1.0f, static_cast<float>(std::max(1, remainingSamples) - 1)
                                * withdrawalInverseSamples);
        withdrawalScale = x * x * (3.0f - 2.0f * x);
    }

    void scatter(float& first, float& second) noexcept
    {
        if (!seeded)
        {
            previousIncoming = { first, second };
            seeded = true;
            return;
        }
        // The folded nut reflection reverses the second wave. In the
        // velocity-difference and memory coordinates the fixed contact has
        // eigenvalues 1 and -r-(1-r)c, both bounded by one. Moving the hand
        // can also do work through its change of offset.
        const float incomingFirst = first - previousIncoming[0];
        const float incomingSecond = second - previousIncoming[1];
        memory = (coupling * withdrawalScale) * (incomingFirst - incomingSecond)
               + memoryGain * memory;
        previousIncoming = { first, second };
        const float offset = (offsetScale * withdrawalScale) * memory;
        first -= offset;
        second += offset;
    }

    // writeIndex addresses the next write, not the newest sample.
    template <class History>
    void Apply(History& delay, int writeIndex) noexcept
    {
        if (!active)
            return;
        const std::size_t mask = delay.size() - 1;
        const auto newest = static_cast<std::size_t>(writeIndex) - 1;
        const auto a = newest - static_cast<std::size_t>(firstAge);
        const auto b = newest - static_cast<std::size_t>(secondAge);
        auto& first = delay[a & mask];
        auto& firstNext = delay[(a - 1) & mask];
        auto& second = delay[b & mask];
        auto& secondNext = delay[(b - 1) & mask];

        const auto& w = spatialWeights;
        float x = w[0] * first + w[1] * firstNext;
        float y = w[2] * second + w[3] * secondNext;
        const float oldX = x, oldY = y;
        scatter(x, y);
        // Preserve the displacement rounding of both returning ports.
        const float dx = x - oldX, dy = y - oldY;
        first += w[0] * dx;
        firstNext += w[1] * dx;
        second += w[2] * dy;
        secondNext += w[3] * dy;
    }

private:
    static float Clamp(float x, float lo, float hi) noexcept
    {
        return math::IsFinite(x) ? std::clamp(x, lo, hi) : lo;
    }
};

// Sum the squared increments from one period behind the write cursor
// through the cursor itself. Accumulate into the preceding polarization's
// sum so both fields enter the contact-work budget in sample order.
template <class History>
inline double AddContactSlopeEnergy(const History& history, int write, float period,
                                    double energy = 0.0) noexcept
{
    const std::size_t size = history.size();
    if (size < 11 || (size & (size - 1)) != 0 || !math::IsFinite(period))
        return energy;
    const auto length = static_cast<std::size_t>(std::clamp(
        math::Round(static_cast<double>(period)), 8.0, static_cast<double>(size - 3)));
    const std::size_t mask = size - 1;
    const auto cursor = static_cast<std::size_t>(write);
    const auto* data = history.data();
    float previous = data[(cursor - length) & mask];
    for (std::size_t age = length; age > 0; --age)
    {
        const float current = data[(cursor - age + 1) & mask];
        const double difference = static_cast<double>(current) - previous;
        energy += difference * difference;
        previous = current;
    }
    return energy;
}

// Borrow the caller's pulse and playback cursor. A retained release tail
// can keep playing its own copy while another contact is prepared.
template <std::size_t Capacity>
class LegatoPulse
{
    static_assert(Capacity >= 5 && Capacity <= std::numeric_limits<int>::max() / 2);

public:
    LegatoPulse(std::array<float, Capacity>& pulse, int& age, int& last) noexcept
        : pulse_(pulse), age_(age), last_(last) {}

    // Build the contact displacement and return the sum of squared slopes
    // of the stored samples. The caller budgets work and chooses direction.
    // The sample at both endpoints is zero. Draw once per interval, including
    // the final one, to preserve the independent friction stream.
    double Prepare(double sampleRate, int intervals, bool pullOff, double frictionShare,
                   std::uint32_t& state) noexcept
    {
        age_ = last_ = 0;
        pulse_[0] = 0.0f;
        // The upper corner is capped at 0.4 times the sample rate.
        if (!(sampleRate > 2250.0 && math::IsFinite(sampleRate)
              && frictionShare >= 0.0 && frictionShare < 1.0))
            return 0.0;
        const int last = std::clamp(intervals, 4, static_cast<int>(Capacity) - 1);
        const double high = 1.0 - math::Exp(-2.0 * math::kPi
            * std::min(5000.0, 0.4 * sampleRate) / sampleRate);
        const double low = 1.0 - math::Exp(-2.0 * math::kPi * 900.0 / sampleRate);
        double highState = 0.0, lowState = 0.0;
        double smoothNorm = 0.0, cross = 0.0;
        double previousSmooth = 0.0, previousNoise = 0.0;

        // A hammer rises for half the pulse. A pull-off loads for two
        // thirds, then retraces that shape at twice the speed. Reflect the
        // stored float samples to avoid a second set of sine evaluations.
        std::array<float, Capacity> profile;
        profile[0] = 0.0f;
        const int rise = pullOff ? 2 * last / 3 : last / 2;
        for (int i = 1; i <= last; ++i)
        {
            const auto index = static_cast<std::size_t>(i);
            if (i <= rise)
            {
                const double phase = pullOff
                    ? math::kPi * (0.75 * (static_cast<double>(i) / last))
                    : math::kPi * i / last;
                const double sine = math::Sin(phase);
                profile[index] = static_cast<float>(sine * sine);
            }
            else
                profile[index] = profile[static_cast<std::size_t>((pullOff ? 2 : 1) * (last - i))];

            const double smooth = profile[index];
            const double white = math::SignedXorShift32(state);
            highState += high * (white - highState);
            lowState += low * (white - lowState);
            pulse_[index] = static_cast<float>(smooth * (highState - lowState));
            const double noise = pulse_[index];
            const double slope = smooth - previousSmooth;
            smoothNorm += slope * slope;
            cross += slope * (noise - previousNoise);
            previousSmooth = smooth;
            previousNoise = noise;
        }

        // Orthogonalize in the slope inner product before dividing the
        // energy between the friction and smooth components.
        const double projection = cross / smoothNorm;
        double noiseNorm = 0.0;
        previousNoise = 0.0;
        for (int i = 1; i <= last; ++i)
        {
            const auto index = static_cast<std::size_t>(i);
            float& noise = pulse_[index];
            noise = static_cast<float>(noise - projection * profile[index]);
            const double difference = noise - previousNoise;
            noiseNorm += difference * difference;
            previousNoise = noise;
        }
        const double gain = noiseNorm > 0.0 ? math::Sqrt(
            frictionShare * smoothNorm / ((1.0 - frictionShare) * noiseNorm)) : 0.0;
        double norm = 0.0, previous = 0.0;
        for (int i = 1; i <= last; ++i)
        {
            const auto index = static_cast<std::size_t>(i);
            float& value = pulse_[index];
            value = static_cast<float>(profile[index] + gain * value);
            const double difference = value - previous;
            norm += difference * difference;
            previous = value;
        }
        last_ = last;
        return norm;
    }

    bool Pending() const noexcept { return last_ > 0; }

    // Consume the final zero before marking the source idle. The caller
    // may still have delayed paths in flight after the source has stopped.
    float Next(float amplitude) noexcept
    {
        if (last_ <= 0)
            return 0.0f;
        if (static_cast<unsigned>(age_) > static_cast<unsigned>(last_)
            || static_cast<std::size_t>(last_) >= Capacity)
        {
            last_ = 0;
            return 0.0f;
        }
        const float value = amplitude * pulse_[static_cast<std::size_t>(age_)];
        if (++age_ > last_)
            last_ = 0;
        return value;
    }

private:
    std::array<float, Capacity>& pulse_;
    int& age_;
    int& last_;
};

// Keep the already emitted waves when a new pluck changes the travel
// times. Mix arrivals, since adding histories would combine samples from
// different delays and different fractional filters. Both sources share
// one offset and add to any packets retained by an earlier pluck.
// A null pick means its travel is disabled. A full buffer sets overflow
// and stops before consuming the first sample outside the active span.
template <int Size, bool RateSized, int QueueSize, std::size_t PulseSize>
bool RetainRepluckArrivals(WaveguideArrivals<QueueSize, RateSized>& arrivals,
                           WaveguideTravel<Size, RateSized>* pick, std::array<float, 2> pickGain,
                           WaveguideTravel<Size, RateSized>& finger, LegatoPulse<PulseSize> pulse,
                           float amplitude, std::array<float, 2> fingerGain) noexcept
{
    constexpr float split = 0.7071067811865475f;
    const int limit = static_cast<int>(arrivals.wave[0].size());
    int offset = 0;
    if (pick && !pick->active)
        pick = nullptr;
    while (pick || finger.active || pulse.Pending())
    {
        if (offset >= limit)
        {
            arrivals.overflow = true;
            return false;
        }
        float normal = 0.0f, parallel = 0.0f;
        if (pick)
        {
            const auto paths = pick->process(0.0f);
            const float local = split * (paths[0] - paths[1]);
            normal += pickGain[0] * local;
            parallel += pickGain[1] * local;
            if (!pick->active)
                pick = nullptr;
        }
        if (pulse.Pending() || finger.active)
        {
            const auto paths = finger.process(pulse.Next(amplitude));
            // A one-plane pulse already carries its full amplitude.
            if (fingerGain[1] == 0.0f)
                normal += split * (paths[0] - paths[1]);
            else
            {
                const float local = split * (paths[0] - paths[1]);
                normal += fingerGain[0] * local;
                parallel += fingerGain[1] * local;
            }
        }
        arrivals.add(offset++, normal, parallel);
    }
    return true;
}

} // namespace protocodus::dsp::filters
