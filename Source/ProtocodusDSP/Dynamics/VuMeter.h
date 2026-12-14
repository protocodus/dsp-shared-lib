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
        const double fs = (math::IsFinite(sampleRate) && sampleRate > 0.0) ? math::Max(10.0, sampleRate) : 48000.0;
        ballistics.SetCoefficients(
            filters::Design(filters::Shape::LowPass, kBallisticsHz, kBallisticsQ, 0.0, fs));
        calOffsetDb = math::IsFinite(zeroVuDbfs) ? -zeroVuDbfs : -kDefaultZeroVuDbfs;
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
        if constexpr (std::is_same_v<T, math::Double2>)
        {
            const math::Double2 safeMag = math::Double2::Of(
                math::IsFinite(x[0]) ? math::Min(math::Abs(x[0]), 1.0e150) : 0.0,
                math::IsFinite(x[1]) ? math::Min(math::Abs(x[1]), 1.0e150) : 0.0);
            const math::Double2 rect = safeMag * math::Double2::Splat(kRectifierToRms);
            const math::Double2 y = math::MulAdd(z1, math::Double2::Splat(ballistics.b0), rect);
            z1 = math::FlushTiny(math::MulSub(
                math::MulAdd(z2, math::Double2::Splat(ballistics.b1), rect),
                math::Double2::Splat(ballistics.a1), y), 1.0e-100);
            z2 = math::FlushTiny(math::MulSub(
                math::Double2::Splat(ballistics.b2) * rect,
                math::Double2::Splat(ballistics.a2), y), 1.0e-100);
            level = math::Double2::Of(math::IsFinite(y[0]) ? y[0] : 0.0,
                                      math::IsFinite(y[1]) ? y[1] : 0.0);
        }
        else
        {
            const double safeMag = math::IsFinite(x) ? math::Min(math::Abs(x), 1.0e150) : 0.0;
            const double rect = safeMag * kRectifierToRms;
            const double y = ballistics.b0 * rect + z1;
            z1 = math::FlushTiny(ballistics.b1 * rect + z2 - ballistics.a1 * y, 1.0e-100);
            z2 = math::FlushTiny(ballistics.b2 * rect - ballistics.a2 * y, 1.0e-100);
            level = math::IsFinite(y) ? y : 0.0;
        }
    }

    // Current meter reading in dB VU (floored at 1e-7 linear -> -122 dB VU at -18 dBFS cal).
    double Decibels(int lane = 0) const noexcept
    {
        double value = 0.0;
        if constexpr (std::is_same_v<T, math::Double2>)
            value = (lane == 1) ? level[1] : level[0];
        else
            value = (void(lane), level);
        const double safeValue = math::IsFinite(value) ? value : 0.0;
        return math::GainToDecibels(math::Max(1.0e-7, safeValue)) + calOffsetDb;
    }
};

using VuMeter = VuMeterT<double>;
using VuMeterPair = VuMeterT<math::Double2>;

} // namespace protocodus::dsp::dynamics
