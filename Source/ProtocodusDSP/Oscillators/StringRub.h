#pragma once

// A fingertip crossing string windings. The ridges follow physical speed
// and pitch, while skin texture follows a separate clock even on plain
// strings. The caller supplies both gains and applies pressure and voicing.
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/RandomBits.h"
#include "ProtocodusDSP/Oscillators/Blep.h"

#include <cstdint>

namespace protocodus::dsp::oscillators {

class StringRub
{
public:
    static constexpr double kTextureRate = 96000.0;

    // Prepare sets the string's processing rate. Retuning it preserves
    // both clocks. Reset starts a fresh, reproducible contact sequence.
    void Prepare(double sampleRate) noexcept
    {
        // At most twelve texture updates per sample, even for bad inputs.
        rate_ = sampleRate >= 8000.0 && math::IsFinite(sampleRate) ? sampleRate : kTextureRate;
        step_ = kTextureRate / rate_;
        pole_ = static_cast<float>(1.0 - math::Exp(-2.0 * math::kPi * 2000.0 / kTextureRate));
    }

    void Reset(std::uint32_t seed = 0x2545F491u) noexcept
    {
        phase_ = clock_ = 0.0;
        noise_ = seed != 0 ? seed : 1u;
        current_ = 0.0f;
        next_ = Draw(current_);
    }

    // One active sample. Speed is a magnitude in m/s. A nonpositive wrap
    // spacing selects a plain string. Call only while the finger is moving
    // to freeze both clocks through gaps in contact.
    float Process(float speed, double wrapMetres, double ridgeGain, double textureGain) noexcept
    {
        const double safeSpeed = (math::IsFinite(speed) && speed > 0.0f) ? static_cast<double>(speed) : 0.0;
        const double safeRidgeGain = math::IsFinite(ridgeGain) ? ridgeGain : 0.0;
        const double safeTextureGain = math::IsFinite(textureGain) ? textureGain : 0.0;
        float force = 0.0f;
        if (math::IsFinite(wrapMetres) && wrapMetres > 0.0)
        {
            const double increment = safeSpeed / (wrapMetres * rate_);
            if (math::IsFinite(increment))
            {
                phase_ += increment;
                if (phase_ >= 1.0)
                    phase_ -= math::Floor(phase_);
                // Keep advancing through the fade so slowing down resumes
                // at the correct ridge, even after crossing Nyquist.
                if (increment < 0.49)
                {
                    double saw = 2.0 * phase_ - 1.0;
                    if (increment > 0.0)
                        saw -= PolyBlep<double>(phase_, increment);
                    const double term = safeRidgeGain * saw;
                    force = static_cast<float>(increment > 0.35 ? (0.49 - increment) / 0.14 * term : term);
                }
            }
        }

        clock_ += step_;
        while (clock_ >= 1.0)
        {
            clock_ -= 1.0;
            current_ = next_;
            next_ = Draw(current_);
        }
        const float texture = current_ + static_cast<float>(clock_) * (next_ - current_);
        return static_cast<float>(force + safeTextureGain * texture);
    }

private:
    float Draw(float previous) noexcept
    {
        noise_ = math::XorShift32(noise_);
        const float white = static_cast<float>(static_cast<std::int32_t>(noise_)) * (1.0f / 2147483648.0f);
        return previous + pole_ * (white - previous);
    }

    double rate_ = kTextureRate, step_ = 1.0;
    double phase_ = 0.0, clock_ = 0.0;
    float current_ = 0.0f, next_ = 0.0f, pole_ = 0.0f;
    std::uint32_t noise_ = 1;
};

} // namespace protocodus::dsp::oscillators
