#pragma once

// A rigid bridge shared by two planes of a vibrating string. Keep the last
// period of arrivals as running sums. A low-passed period mean removes the
// static slope at reflection. AC energy in the driven plane controls the
// shortening of both loops. No storage beyond the waveguide rails is needed
// for the window itself.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <array>
#include <cstddef>

namespace protocodus::dsp::filters {

template <int ControlPeriod>
class WaveguideBridge
{
    static_assert(ControlPeriod > 0, "positive measurement interval required");
    using Pair = math::Float2Fast;

public:
    int Length() const noexcept { return length_; }
    double Squares() const noexcept { return squares_; }
    double Stretch() const noexcept { return stretch_; }

    void Reset() noexcept { *this = {}; }

    // A new excitation needs an immediate measurement. When a fret opens,
    // a model can instead clear the old energy while keeping its clock.
    void Remeasure() noexcept { untilMeasure_ = untilRecount_ = 0; }

    void ClearHistory() noexcept
    {
        length_ = 0;
        invLength_ = 0.0f;
        sumA_ = sumB_ = squares_ = 0.0;
        stretch_ = step_ = 0.0;
        dc_ = Pair::Splat(0.0f);
    }

    // Apply the same attenuation as the host just applied to both rails.
    void ScaleHistory(float gain) noexcept
    {
        sumA_ *= static_cast<double>(gain);
        sumB_ *= static_cast<double>(gain);
        squares_ *= static_cast<double>(gain) * gain;
        dc_ = dc_ * Pair::Splat(gain);
    }

    // Call once per sample before changing the speaking length. The sample
    // immediately behind the bridge is final. Nothing else may write to the
    // history window except a uniform gain matched by ScaleHistory().
    template <std::size_t Size>
    void Reflect(int rightOrigin, int leftOrigin,
                 std::array<float, Size>& rightA, const std::array<float, Size>& leftA,
                 std::array<float, Size>& rightB, const std::array<float, Size>& leftB,
                 float dcPole, float bleed) noexcept
    {
        const auto newest = Index<Size>(leftOrigin - 1);
        const auto oldest = Index<Size>(leftOrigin - 1 - length_);
        const float in = leftA[newest];
        const float out = leftA[oldest];
        sumA_ += static_cast<double>(in) - out;
        squares_ += static_cast<double>(in) * in - static_cast<double>(out) * out;
        sumB_ += static_cast<double>(leftB[newest]) - leftB[oldest];

        const auto mean = Pair::Of(static_cast<float>(sumA_), static_cast<float>(sumB_)) * Pair::Splat(invLength_);
        dc_ = dc_ + Pair::Splat(dcPole) * (mean - dc_);
        const auto r = Index<Size>(rightOrigin);
        const auto l = Index<Size>(leftOrigin);
        const auto reflected = Pair::Of(-leftA[l], -leftB[l])
                             + Pair::Splat(bleed * static_cast<float>(length_)) * dc_;
        rightA[r] = reflected[0];
        rightB[r] = reflected[1];
    }

    // Call once per sample after the fret moves. Limit is the number of
    // completed arrivals still available behind the bridge. Return the
    // current loop shortening in samples for both planes.
    template <std::size_t Size>
    double AdvanceStretch(const std::array<float, Size>& leftA, const std::array<float, Size>& leftB,
                          int leftOrigin, int limit, double rate, double fundamental,
                          double impedance, double samplesPerJoule) noexcept
    {
        if (untilMeasure_-- == 0)
        {
            if (!(rate > 0.0 && fundamental > 0.0 && impedance > 0.0 && samplesPerJoule >= 0.0)
                || !math::IsFinite(rate) || !math::IsFinite(fundamental)
                || !math::IsFinite(impedance) || !math::IsFinite(samplesPerJoule))
            {
                Reset();
                return 0.0;
            }
            untilMeasure_ = ControlPeriod - 1;
            // A sudden rise in pitch can make the new cycle shorter than
            // the previous stretch. Always retain at least one arrival.
            const int cap = math::Clamp(limit, 1, static_cast<int>(Size - 1));
            const double cycle = rate / fundamental;
            const int period = math::RoundToInt(math::Clamp(cycle - stretch_, 1.0, static_cast<double>(cap)));
            Resize(leftA, leftB, leftOrigin, period);

            // One period of arrivals includes the energy still inside the
            // fret filters. Subtract the held pick's static deflection.
            const double energy = impedance / rate * math::Max(0.0, squares_ - sumA_ * sumA_ / period);
            const double target = math::Min(samplesPerJoule * energy, 0.06 * rate / fundamental);
            if (math::Abs(target - stretch_) < 1e-12)
            {
                stretch_ = target;
                step_ = 0.0;
            }
            else
                step_ = (target - stretch_) / ControlPeriod;
        }
        stretch_ += step_;
        return stretch_;
    }

private:
    template <std::size_t Size>
    static std::size_t Index(int offset) noexcept
    {
        static_assert(Size >= 2 && (Size & (Size - 1)) == 0, "power-of-two rails required");
        return static_cast<std::size_t>(offset) & (Size - 1);
    }

    template <std::size_t Size>
    void Resize(const std::array<float, Size>& a, const std::array<float, Size>& b,
                int origin, int period) noexcept
    {
        // Rebuild every 64 measurements to bound accumulated rounding.
        if (untilRecount_-- == 0)
        {
            untilRecount_ = 63;
            sumA_ = sumB_ = squares_ = 0.0;
            length_ = 0;
        }
        while (length_ < period)
        {
            const auto idx = Index<Size>(origin - ++length_);
            const double sample = a[idx];
            sumA_ += sample;
            sumB_ += b[idx];
            squares_ += sample * sample;
        }
        while (length_ > period)
        {
            const auto idx = Index<Size>(origin - length_--);
            const double sample = a[idx];
            sumA_ -= sample;
            sumB_ -= b[idx];
            squares_ -= sample * sample;
        }
        invLength_ = length_ > 0 ? 1.0f / static_cast<float>(length_) : 0.0f;
    }

    double sumA_ = 0.0, sumB_ = 0.0, squares_ = 0.0;
    double stretch_ = 0.0, step_ = 0.0;
    Pair dc_ {};
    float invLength_ = 0.0f;
    int length_ = 0, untilMeasure_ = 0, untilRecount_ = 0;
};

} // namespace protocodus::dsp::filters
