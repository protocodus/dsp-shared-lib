#pragma once

// Standard VU meter ballistics (ANSI C16.5 / IEC 60268-17):
// full-wave average rectifier scaled by pi / (2 * sqrt(2)) (unity RMS for sine
// waves) into a 2nd-order low-pass at 2.15 Hz, Q = 0.615 (99 % of a step in
// 0.300 s, 1.24 % overshoot). Decibels() converts on request, so Push() costs
// one biquad step per sample. Supports scalar `double` and stereo `Double2`.
//
// Promoted from Tape/TapeMachine.h::VuMeterT.

#include "ProtocodusDSP/Filters/Biquad.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <type_traits>

namespace protocodus::dsp::dynamics {

// [estimate] Common EBU R68 alignment convention: 0 VU = -18 dBFS.
inline constexpr double kDefaultZeroVuDbfs = -18.0;

template <typename T>
struct VuMeterT
{
    static_assert(std::is_same_v<T, double> || std::is_same_v<T, math::Double2>,
                  "VuMeterT supports double and math::Double2");

    // [spec] ANSI C16.5 / IEC 60268-17: 99 % step rise in 0.300 s with 1.0..1.5 %
    // overshoot (2.15 Hz, Q = 0.615 gives 0.300 s and 1.24 %).
    static constexpr double kBallisticsHz = 2.15;
    static constexpr double kBallisticsQ = 0.615;
    static constexpr double kRectifierToRms = 1.1107207345395915; // pi / (2 * sqrt(2))

    filters::Biquad ballistics {};
    T z1 {};
    T z2 {};
    T level {};
    double calOffsetDb = -kDefaultZeroVuDbfs;

    void Prepare(double sampleRate, double zeroVuDbfs = kDefaultZeroVuDbfs) noexcept
    {
        const double fs = math::Max(10.0, sampleRate);
        ballistics.SetCoefficients(
            filters::Design(filters::Shape::LowPass, kBallisticsHz, kBallisticsQ, 0.0, fs));
        calOffsetDb = -zeroVuDbfs;
        Reset();
    }

    void Reset() noexcept
    {
        z1 = T {};
        z2 = T {};
        level = T {};
    }

    inline void Push(T x) noexcept
    {
        const T rect = math::Abs(x) * math::detail::Splat<T>(kRectifierToRms);
        if constexpr (std::is_same_v<T, math::Double2>)
        {
            const math::Double2 y = math::MulAdd(z1, math::Double2::Splat(ballistics.b0), rect);
            z1 = math::FlushDenormal(math::MulSub(
                math::MulAdd(z2, math::Double2::Splat(ballistics.b1), rect),
                math::Double2::Splat(ballistics.a1), y));
            z2 = math::FlushDenormal(math::MulSub(
                math::Double2::Splat(ballistics.b2) * rect,
                math::Double2::Splat(ballistics.a2), y));
            level = y;
        }
        else
        {
            const double y = ballistics.b0 * rect + z1;
            z1 = math::FlushDenormal(ballistics.b1 * rect + z2 - ballistics.a1 * y);
            z2 = math::FlushDenormal(ballistics.b2 * rect - ballistics.a2 * y);
            level = y;
        }
    }

    // Current meter reading in dB VU (floored at 1e-7 linear -> -122 dB VU at -18 dBFS cal).
    double Decibels(int lane = 0) const noexcept
    {
        double value = 0.0;
        if constexpr (std::is_same_v<T, math::Double2>)
            value = level[lane];
        else
            value = (void(lane), level);
        return math::GainToDecibels(math::Max(1.0e-7, value)) + calOffsetDb;
    }
};

using VuMeter = VuMeterT<double>;
using VuMeterPair = VuMeterT<math::Double2>;

} // namespace protocodus::dsp::dynamics
