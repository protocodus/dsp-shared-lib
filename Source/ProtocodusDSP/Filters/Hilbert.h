#pragma once

// 17th-order elliptic halfband polyphase allpass network rotated to produce
// a wideband quadrature analytic pair (in-phase and 90-degree quadrature).
// Branch A has 4 second-order-in-z allpass sections and branch B pairs a
// 1-sample unit delay with 4 second-order-in-z allpass sections, giving unity
// magnitude and <= 0.65 degrees phase error over [0.0005 fs, 0.4995 fs]
// (approx. 24 Hz to 23.97 kHz at 48 kHz).

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <array>

namespace protocodus::dsp::filters {

struct AnalyticSample
{
    double inPhase = 0.0;
    double quadrature = 0.0;
};

class HilbertTransformer
{
public:
    static constexpr double kBranchA[4] = {
        0.157921582411391,
        0.725103402603448,
        0.942241808622679,
        0.989847848182817,
    };
    static constexpr double kBranchB[4] = {
        0.471136768915987,
        0.870822756522944,
        0.974976513741218,
        0.997282733079436,
    };

    void Clear() noexcept
    {
        delay1_ = 0.0;
        x1_.fill(math::Double2::Splat(0.0));
        x2_.fill(math::Double2::Splat(0.0));
        y1_.fill(math::Double2::Splat(0.0));
        y2_.fill(math::Double2::Splat(0.0));
    }

    void Reset() noexcept { Clear(); }

    void Flush(double threshold = 1.0e-100) noexcept
    {
        delay1_ = math::IsFinite(delay1_) ? math::FlushTiny(delay1_, threshold) : 0.0;
        for (int s = 0; s < 4; ++s)
        {
            const auto clean = [threshold](math::Double2 v) noexcept {
                return math::Double2::Of(
                    math::IsFinite(v[0]) ? math::FlushTiny(v[0], threshold) : 0.0,
                    math::IsFinite(v[1]) ? math::FlushTiny(v[1], threshold) : 0.0);
            };
            x1_[s] = clean(x1_[s]);
            x2_[s] = clean(x2_[s]);
            y1_[s] = clean(y1_[s]);
            y2_[s] = clean(y2_[s]);
        }
    }

    AnalyticSample Process(double sample) noexcept
    {
        if (!math::IsFinite(sample))
            sample = 0.0;
        if (!math::IsFinite(delay1_))
            delay1_ = 0.0;
        math::Double2 x = math::Double2::Of(sample, delay1_);
        delay1_ = sample;
        for (int s = 0; s < 4; ++s)
        {
            const math::Double2 a = math::Double2::Of(kBranchA[s], kBranchB[s]);
            math::Double2 y = math::MulAdd(-x2_[s], a, x + y2_[s]);
            if (!math::IsFinite(y[0]) || !math::IsFinite(y[1]))
                y = math::Double2::Of(math::IsFinite(y[0]) ? math::FlushDenormal(y[0]) : 0.0,
                                      math::IsFinite(y[1]) ? math::FlushDenormal(y[1]) : 0.0);
            else
                y = math::FlushDenormal(y);
            x2_[s] = x1_[s];
            x1_[s] = x;
            y2_[s] = y1_[s];
            y1_[s] = y;
            x = y;
        }
        return { x.v[0], x.v[1] };
    }

    double Envelope(double sample) noexcept
    {
        const AnalyticSample z = Process(sample);
        return math::Hypot(z.inPhase, z.quadrature);
    }

private:
    double delay1_ = 0.0;
    std::array<math::Double2, 4> x1_ {};
    std::array<math::Double2, 4> x2_ {};
    std::array<math::Double2, 4> y1_ {};
    std::array<math::Double2, 4> y2_ {};
};

} // namespace protocodus::dsp::filters
