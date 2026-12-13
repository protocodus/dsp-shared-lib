#pragma once

// A finger lifting from a vibrating string. Keep the two-pole touch
// continuous across overlapping releases and carry each packet to the
// bridge at the delay it had when it left the finger.

#include "ProtocodusDSP/Filters/WaveguideStorage.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/RandomBits.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>

namespace protocodus::dsp::filters {

struct ReleaseEnvelope
{
    float rise {}, fall {}, riseDecay {}, fallDecay {};

    // Difference of two exponentials. Return the reciprocal of its
    // continuous peak so it can be folded into the force once per release.
    float Begin(float rate, float riseSeconds, float fallSeconds) noexcept
    {
        if (!(rate > 0.0f && math::IsFinite(rate)
              && riseSeconds > 0.0f && fallSeconds > riseSeconds && math::IsFinite(fallSeconds)))
        {
            *this = {};
            return 0.0f;
        }
        rise = fall = 1.0f;
        riseDecay = math::Exp(-1.0f / (riseSeconds * rate));
        fallDecay = math::Exp(-1.0f / (fallSeconds * rate));
        const float peakTime = math::Log(fallSeconds / riseSeconds)
            * riseSeconds * fallSeconds / (fallSeconds - riseSeconds);
        const float peak = math::Exp(-peakTime / fallSeconds) - math::Exp(-peakTime / riseSeconds);
        return peak > 0.0f ? 1.0f / peak : 0.0f;
    }

    float Next(float amplitude) noexcept
    {
        const float sample = amplitude * (fall - rise);
        fall *= fallDecay;
        rise *= riseDecay;
        return sample;
    }
};

struct ReleaseTouch
{
    ReleaseEnvelope envelope {};
    float amplitude {}, coefficient {}, stage1 {}, stage2 {};
    float leak {}, launched {};
    int remaining {};

    // Band-limit a uniform draw with two equal one-poles. A second,
    // instrument-specific brush may outlast the pad. Include its decay
    // in the source lifetime even when its level is zero.
    void Begin(float rate, float corner, float fundamental, float rms,
               float fallSeconds, float brushFall = 0.0f) noexcept
    {
        const float peak = envelope.Begin(rate, 0.0015f, fallSeconds);
        if (!(peak > 0.0f && corner > 0.0f && fundamental > 0.0f
              && math::IsFinite(corner) && math::IsFinite(fundamental)
              && math::IsFinite(rms) && math::IsFinite(brushFall)))
        {
            Stop();
            return;
        }

        // Preserve the single-precision angular constant of the contacts.
        constexpr double twoPi = static_cast<float>(math::kTwoPi);
        const double a = 1.0 - math::Exp(-twoPi * corner / rate);
        const double low = 1.0 - math::Exp(-twoPi * std::min(fundamental, 0.5f * corner) / rate);
        if (!(a > 0.0 && low > 0.0))
        {
            Stop();
            return;
        }
        const float lifetime = 12.0f * std::max(fallSeconds, brushFall) * rate
            + 24.0f / static_cast<float>(a) + 12.0f / static_cast<float>(low);
        if (!(lifetime > 0.0f && static_cast<double>(lifetime) <= std::numeric_limits<int>::max()))
        {
            Stop();
            return;
        }

        // h[n] = a^2 (n+1) r^n. Normalize its squared sum for a source
        // variance of 1/3. Keep the filter and displacement histories on
        // a retrigger to avoid a step in the outgoing wave.
        const double r = 1.0 - a;
        const double energy = a * a * a * a * (1.0 + r * r)
            / ((1.0 - r * r) * (1.0 - r * r) * (1.0 - r * r));
        coefficient = static_cast<float>(a);
        amplitude = rms * static_cast<float>(1.0 / math::Sqrt(energy / 3.0)) * peak;
        leak = static_cast<float>(1.0 - low);
        remaining = static_cast<int>(math::Ceil(lifetime));
    }

    void Stop() noexcept
    {
        remaining = 0;
        amplitude = stage1 = stage2 = launched = 0.0f;
    }

    // Draw the touch first. A wound-string brush may draw from the same
    // stream and mix into stage2's output before the leaky integration.
    bool Advance(std::uint32_t& state) noexcept
    {
        if (remaining <= 0)
            return false;
        if (--remaining == 0)
        {
            Stop();
            return false;
        }
        const float touch = envelope.Next(amplitude);
        const float white = math::SignedXorShift32(state) * touch;
        stage1 += coefficient * (white - stage1);
        stage2 += coefficient * (stage1 - stage2);
        return true;
    }

    float Launch(float force) noexcept
    {
        launched = leak * launched + force;
        return launched;
    }

    float Next(std::uint32_t& state) noexcept
    {
        return Advance(state) ? Launch(stage2) : 0.0f;
    }
};

// The allpass and the integer delay commute while the geometry is fixed.
// Filter at emission and queue the integer part in the string's existing
// arrival buffers. The return from the stopped end inverts displacement.
struct ReleaseTravel : ThiranFractionalPair
{
    float normal {}, parallel {};

    void Begin(float position, float period, int capacity) noexcept
    {
        normal = 0.8660254f;
        parallel = 0.5f;
        Reset(0.5f * position * period, (1.0f - 0.5f * position) * period, capacity);
    }

    template <int Capacity, bool RateSized>
    void Send(WaveguideArrivals<Capacity, RateSized>& arrivals, float source) noexcept
    {
        if (active || source != 0.0f)
            Queue(arrivals, Process(source), 0);
    }

    // Flush only the fractional tail before changing geometry. For period
    // > 1 and position >= .02, the first-order pole magnitude is < .98021.
    // Even a finite float-range input decays below 1e-30 in 8192 samples.
    // The second-order absolute feedback sum is < .875 in its design band.
    template <int Capacity, bool RateSized>
    int Drain(WaveguideArrivals<Capacity, RateSized>& arrivals) noexcept
    {
        int count = 0;
        while (active && count < 8192)
            Queue(arrivals, ProcessUntilQuiet(0.0f, 1.0e-30), count++);
        return count;
    }

private:
    template <int Capacity, bool RateSized>
    void Queue(WaveguideArrivals<Capacity, RateSized>& arrivals,
               const std::array<float, 2>& paths, int offset) const noexcept
    {
        for (std::size_t i = 0; i < paths.size(); ++i)
        {
            const float local = i == 0 ? paths[i] : -paths[i];
            if (math::Abs(local) >= 1.0e-30f)
                arrivals.add(offset + taps[i].whole, normal * local, parallel * local);
        }
    }
};

} // namespace protocodus::dsp::filters
