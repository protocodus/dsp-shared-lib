#pragma once

// Continuous-time S-domain transfer function H(s) = b(s)/a(s), up to order 3,
// discretized via the prewarped bilinear transform in transposed DF-II.
// Coefficients are passed in ascending powers of s:
//   b(s) = b[0] + b[1]*s + ... + b[order]*s^order
//   a(s) = a[0] + a[1]*s + ... + a[order]*s^order
// The transform is prewarped at matchHz (clamped to <= maxNormalizedHz * sampleRate,
// default 0.45), matching the analog prototype at DC and at matchHz.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"

#include <array>
#include <cstddef>

namespace protocodus::dsp::filters {

template <std::size_t MaxOrder>
class AnalogFilter
{
    static_assert(MaxOrder >= 1, "AnalogFilter requires MaxOrder >= 1");
    // The filter is one direct-form section, whose coefficients are sums that
    // cancel as the poles gather near z = 1. Measured on Butterworth
    // low-passes by the level the step response settles at: order 3 is within
    // 1e-8 down to a corner at 1e-4 of the sample rate (20 Hz at 192 kHz) and
    // 2.5e-4 out at 2.6e-5 of it (5 Hz at 192 kHz); order 4 is already 5.5e-3
    // out at 1e-4 and unstable below it.
    static_assert(MaxOrder <= 3, "AnalogFilter holds orders up to 3: cascade lower-order filters for more");

public:
    using Coefficients = std::array<double, MaxOrder + 1>;
    static constexpr double kDefaultSettledThreshold = 1.0e-60;

    void Design(const Coefficients& b, const Coefficients& a,
                double sampleRate, double matchHz,
                bool resetState = true, double maxNormalizedHz = 0.45) noexcept
    {
        Design(MaxOrder, b, a, sampleRate, matchHz, resetState, maxNormalizedHz);
    }

    void Design(std::size_t order, const Coefficients& b, const Coefficients& a,
                double sampleRate, double matchHz,
                bool resetState = true, double maxNormalizedHz = 0.45) noexcept
    {
        order_ = math::Clamp<std::size_t>(order, 1, MaxOrder);
        bool inputsValid = math::IsFinite(sampleRate) && (sampleRate > 0.0) && !(matchHz != matchHz);
        for (std::size_t i = 0; inputsValid && i <= order_; ++i)
            inputsValid = math::IsFinite(b[i]) && math::IsFinite(a[i]);
        if (!inputsValid)
        {
            SetUnity();
            if (resetState)
                Reset();
            return;
        }

        const double maxRatio = math::IsFinite(maxNormalizedHz) ? math::Clamp(maxNormalizedHz, 0.01, 0.495) : 0.45;
        const double f = math::Clamp(matchHz, 0.0, maxRatio * sampleRate);
        const double k = (f > 1.0e-9 * sampleRate)
            ? (math::kTwoPi * f / math::Tan(math::kPi * f / sampleRate))
            : (2.0 * sampleRate);

        Coefficients num {};
        Coefficients den {};
        double power = 1.0;
        for (std::size_t i = 0; i <= order_; ++i)
        {
            // (1 - x)^i * (1 + x)^(order - i), x = z^-1, in ascending powers of x.
            Coefficients term {};
            term[0] = power;
            for (std::size_t j = 0; j < order_; ++j)
            {
                const double sign = j < i ? -1.0 : 1.0;
                for (std::size_t m = j + 1; m > 0; --m)
                    term[m] += sign * term[m - 1];
            }
            for (std::size_t m = 0; m <= order_; ++m)
            {
                num[m] += b[i] * term[m];
                den[m] += a[i] * term[m];
            }
            power *= k;
        }

        if (!(math::Abs(den[0]) > 0.0) || !math::IsFinite(den[0]))
        {
            SetUnity();
            if (resetState)
                Reset();
            return;
        }

        const double invDen0 = 1.0 / den[0];
        b_.fill(0.0);
        a_.fill(0.0);
        bool coeffsFinite = math::IsFinite(invDen0);
        for (std::size_t m = 0; m <= order_; ++m)
        {
            b_[m] = num[m] * invDen0;
            coeffsFinite = coeffsFinite && math::IsFinite(b_[m]);
        }
        for (std::size_t m = 1; m <= order_; ++m)
        {
            a_[m - 1] = den[m] * invDen0;
            coeffsFinite = coeffsFinite && math::IsFinite(a_[m - 1]);
        }

        if (!coeffsFinite || !IsDenominatorStable())
        {
            SetUnity();
            if (resetState)
                Reset();
            return;
        }

        if (resetState)
            Reset();
    }

    void Reset() noexcept { state_.fill(0.0); }

    void Flush(double threshold = 1.0e-100) noexcept
    {
        for (double& s : state_)
            s = math::IsFinite(s) ? math::FlushTiny(s, threshold) : 0.0;
    }

    bool Settled(double threshold = kDefaultSettledThreshold) const noexcept
    {
        for (std::size_t m = 0; m < order_; ++m)
        {
            if (!(math::Abs(state_[m]) < threshold))
                return false;
        }
        return true;
    }

    void CopyStateFrom(const AnalogFilter& other) noexcept
    {
        state_ = other.state_;
    }

    // Advances TDF-II filter state as a unity wire (y == x) so switching back
    // to filtering starts continuously from the bypass trajectory.
    void Follow(double x) noexcept
    {
        if (!math::IsFinite(x))
        {
            Reset();
            return;
        }
        if (order_ == 0)
            return;
        for (std::size_t m = 1; m < order_; ++m)
            state_[m - 1] = math::FlushDenormal((b_[m] - a_[m - 1]) * x + state_[m]);
        state_[order_ - 1] = math::FlushDenormal((b_[order_] - a_[order_ - 1]) * x);
    }

    double Process(double x) noexcept
    {
        if (!math::IsFinite(x))
        {
            Reset();
            return 0.0;
        }
        if (x == 0.0 && Settled())
        {
            state_.fill(0.0);
            return 0.0;
        }
        const double y = b_[0] * x + state_[0];
        if (!math::IsFinite(y))
        {
            Reset();
            return 0.0;
        }
        for (std::size_t m = 1; m < order_; ++m)
            state_[m - 1] = math::FlushDenormal(b_[m] * x - a_[m - 1] * y + state_[m]);
        state_[order_ - 1] = math::FlushDenormal(b_[order_] * x - a_[order_ - 1] * y);
        return y;
    }

    std::size_t Order() const noexcept { return order_; }
    const Coefficients& Numerator() const noexcept { return b_; }
    const std::array<double, MaxOrder>& Denominator() const noexcept { return a_; }

private:
    static double TwoSumAdd(double a, double b, double& err) noexcept
    {
        const double s = a + b;
        const double v = s - a;
        err = (a - (s - v)) + (b - v);
        return s;
    }

    bool IsDenominatorStable() const noexcept
    {
        constexpr double kMargin = 1.0e-14;
        if (order_ == 1)
            return math::Abs(a_[0]) < 1.0 - kMargin;
        if (order_ == 2)
        {
            const double a1 = a_[0];
            const double a2 = a_[1];
            if (!(math::Abs(a2) < 1.0 - kMargin))
                return false;
            double e1 = 0.0;
            const double s1 = TwoSumAdd(1.0, a2, e1);
            double e2 = 0.0;
            const double d1 = TwoSumAdd(s1, a1, e2) + (e1 + e2);
            double e3 = 0.0;
            const double dm1 = TwoSumAdd(s1, -a1, e3) + (e1 + e3);
            return d1 > kMargin && dm1 > kMargin;
        }
        if constexpr (MaxOrder >= 3)
        {
            const double a1 = a_[0];
            const double a2 = a_[1];
            const double a3 = a_[2];
            if (!(math::Abs(a3) < 1.0 - kMargin))
                return false;
            double e1 = 0.0, e2 = 0.0, e3 = 0.0, e4 = 0.0;
            const double even = TwoSumAdd(1.0, a2, e1);
            const double odd = TwoSumAdd(a1, a3, e2);
            const double d1 = TwoSumAdd(even, odd, e3) + (e1 + e2 + e3);
            const double dm1 = TwoSumAdd(even, -odd, e4) + (e1 - e2 + e4);
            if (!(d1 > kMargin && dm1 > kMargin))
                return false;
            const double lhs = (1.0 - a3) * (1.0 + a3);
            const double rhs = a3 * a1 - a2;
            return (lhs - math::Abs(rhs)) > kMargin;
        }
        return false;
    }
    void SetUnity() noexcept
    {
        b_.fill(0.0);
        b_[0] = 1.0;
        a_.fill(0.0);
    }

    std::size_t order_ = MaxOrder;
    Coefficients b_ {};
    std::array<double, MaxOrder> a_ {};
    std::array<double, MaxOrder> state_ {};
};

} // namespace protocodus::dsp::filters
