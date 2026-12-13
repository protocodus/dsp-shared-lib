#pragma once

// Transverse sliding contact for a folded string. The instrument supplies
// position, roughness frequency and force. Winding and axial response can
// colour emittedForce before it launches into the two polarizations.

#include "ProtocodusDSP/Filters/WaveguideStorage.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/RandomBits.h"

#include <algorithm>
#include <cstdint>
#include <limits>

namespace protocodus::dsp::filters {

struct FretFriction
{
    // One design per engine. The wander filter and its stationary standard
    // deviation depend only on the sample rate and the pressure bandwidth.
    struct Rates
    {
        double sampleRate;
        float inverse, maxCentre, wanderPole, wanderSpread;
        int tailSamples;

        explicit Rates(double rate = 48000.0, float wanderHz = 12.0f) noexcept
        {
            // A 150 Hz band centre needs at least 1 kHz at the 0.15 fs cap.
            sampleRate = rate >= 1000.0 && rate <= std::numeric_limits<int>::max()
                ? rate : 48000.0;
            inverse = static_cast<float>(1.0 / sampleRate);
            maxCentre = std::min(6000.0f, 0.15f * static_cast<float>(sampleRate));
            const float hz = wanderHz >= 0.001f && wanderHz < sampleRate
                ? wanderHz : 12.0f;
            const float r = static_cast<float>(math::kTwoPi) * hz * inverse;
            wanderPole = r / (1.0f + r);
            wanderSpread = math::Sqrt(wanderPole / (3.0f * (2.0f - wanderPole)));
            tailSamples = static_cast<int>(0.12 * sampleRate);
        }
    };

    float gesture { 1.0f }, wobble { 0.0f };
    float emittedForce { 0.0f }, sourceWave { 0.0f };
    float forceGain { 0.0f };
    float lowCoefficient { 0.0f }, highCoefficient { 0.0f };
    float low { 0.0f }, high { 0.0f };
    float leak { 0.0f };
    int remaining { 0 };

    // The correction -k^2 gives unit mean power for a normal draw. Use
    // bounded approximations for both the initial pressure and its drift.
    static float PressureGain(float spreadDb, std::uint32_t& state) noexcept
    {
        return Gain(spreadDb, math::SignedXorShift32Sum3(state));
    }

    float Wander(const Rates& rates, float spreadDb, std::uint32_t& state) noexcept
    {
        wobble += rates.wanderPole * (math::SignedXorShift32(state) - wobble);
        const float draw = Bounded(wobble / rates.wanderSpread, -3.0f, 3.0f);
        return gesture * Gain(spreadDb, draw);
    }

    // One white draw when moving. Keep roughness independent of the
    // pressure stream so a change of gesture cannot change its sequence.
    void Drive(const Rates& rates, float centreHz, float rms, float leakHz,
               std::uint32_t& state) noexcept
    {
        const float centre = Bounded(centreHz, 150.0f, rates.maxCentre);
        constexpr float twoPi = static_cast<float>(math::kTwoPi);
        const double r = twoPi * (0.5 * centre) / rates.sampleRate;
        const double a = r / (1.0 + r);
        const double b = (4.0 * r) / (1.0 + 4.0 * r);
        lowCoefficient = static_cast<float>(a);
        highCoefficient = static_cast<float>(b);
        // For the two RC lowpasses the difference has impulse energy
        // 18r / ((2+r)(2+4r)(5+4r)). The uniform drive has variance 1/3.
        // This form avoids cancellation in 1 - (1 - a)^2 at low frequencies.
        const double scale = (2.0 + r) * (2.0 + 4.0 * r) * (5.0 + 4.0 * r) / (6.0 * r);
        forceGain = rms * static_cast<float>(math::Sqrt(scale));
        leak = 1.0f / (1.0f + twoPi * Bounded(leakHz, 20.0f, 500.0f) * rates.inverse);
        remaining = rates.tailSamples;
        Filter(math::SignedXorShift32(state));
    }

    void Stop() noexcept
    {
        low = high = sourceWave = emittedForce = 0.0f;
        remaining = 0;
    }

    // Ring down with no further random draws. Already scheduled packets
    // live in the arrival queue independently of this source.
    bool Drain() noexcept
    {
        if (remaining <= 1)
        {
            Stop();
            return false;
        }
        --remaining;
        Filter(0.0f);
        return true;
    }

    // Split the force into outgoing waves and invert the stopped-end
    // return. Interpolate each arrival across adjacent integer delays.
    template <int Capacity, bool RateSized>
    void Launch(WaveguideArrivals<Capacity, RateSized>& arrivals, const Rates& rates,
                float impedance, float period, float position) noexcept
    {
        static_assert(Capacity >= 2);
        if (!(impedance > 0.0f))
            return;
        sourceWave = leak * sourceWave
            + emittedForce * (48000.0f * rates.inverse) / (2.0f * impedance);
        if (sourceWave == 0.0f)
            return;
        const auto emit = [&](float delay, float sign) {
            delay = Bounded(delay, 0.0f, static_cast<float>(Capacity - 2));
            const int whole = static_cast<int>(delay);
            const float fraction = delay - static_cast<float>(whole);
            const float normal = sign * 0.8660254f * sourceWave;
            const float parallel = sign * 0.5f * sourceWave;
            arrivals.add(whole, (1.0f - fraction) * normal, (1.0f - fraction) * parallel);
            arrivals.add(whole + 1, fraction * normal, fraction * parallel);
        };
        emit(0.5f * position * period, 1.0f);
        emit((1.0f - 0.5f * position) * period, -1.0f);
    }

private:
    static float Bounded(float value, float lo, float hi) noexcept
    {
        return math::IsFinite(value) ? std::max(lo, std::min(hi, value)) : lo;
    }

    static float Gain(float spreadDb, float draw) noexcept
    {
        const float k = spreadDb * 0.11512925f; // ln(10) / 20
        return math::Exp(k * draw - k * k);
    }

    void Filter(float input) noexcept
    {
        low += lowCoefficient * (input - low);
        high += highCoefficient * (input - high);
        emittedForce = forceGain * (high - low);
    }
};

} // namespace protocodus::dsp::filters
