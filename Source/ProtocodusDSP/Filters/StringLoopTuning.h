#pragma once

// Tune a folded string loop with a second-order Thiran read. The two
// mixed lowpasses can use a reference rate while the bending and constant
// loss sections, dispersion and delay run at the host rate.

#include "ProtocodusDSP/Filters/StringDispersion.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <type_traits>

namespace protocodus::dsp::filters {

// A hand touching a string adds a decay rate, including on an already
// sounding tail. Period controls the precision of the period and decay
// target. Gain controls the rounding of the multiplier after the power.
template <class Period, class Gain>
class StringDamping
{
    static_assert(std::is_same_v<Period, float> || std::is_same_v<Period, double>);
    static_assert(std::is_same_v<Gain, float> || std::is_same_v<Gain, double>);

public:
    explicit StringDamping(float pressure) noexcept
        : rate_(pressure > 0.0f
            ? pressure / math::Exp(math::Log(4.0f)
                + pressure * (math::Log(0.080f) - math::Log(4.0f)))
            : 0.0f)
    {
    }

    float DecayTime(float intrinsicT60) const noexcept
    {
        return rate_ > 0.0f ? 1.0f / (1.0f / intrinsicT60 + rate_) : intrinsicT60;
    }

    // Only the additional high-frequency loss belongs in the shelf.
    // Use the current loop frequency so a bend preserves the time scale.
    float HighMix(float intrinsic, float frequency) const noexcept
    {
        if (!(rate_ > 0.0f))
            return intrinsic;
        const float exponent = (1.0f / 0.62f - 1.0f) * rate_ / std::max(frequency, 1.0f);
        const auto factor = static_cast<Gain>(math::Pow(static_cast<Period>(0.001), exponent));
        const float mix = static_cast<float>(1.0f - (1.0f - intrinsic) * factor);
        return math::IsFinite(mix) ? std::clamp(mix, 0.0f, 0.95f) : 0.0f;
    }

    static Gain PeriodGain(float t60, float frequency) noexcept
    {
        const Period exponent = Period(1) / std::max(t60 * frequency, 1.0f);
        return static_cast<Gain>(math::Pow(static_cast<Period>(0.001), exponent));
    }

private:
    float rate_;
};

struct StringLoopLoss
{
    double broadCoefficient = 0.0, broadMix = 0.0;
    double highCoefficient = 0.0, highMix = 0.0;
    double bendingA1 = 0.0, bendingA2 = 0.0;
    double constantA1 = 0.0, constantA2 = 0.0;
    double constantN1 = 0.0, constantN2 = 0.0;
    double referenceRate = 48000.0;

    static double ReferenceOmega(double omega, double rate, double reference = 48000.0) noexcept
    {
        if (rate == reference)
            return omega;
        return 2.0 * math::Atan((rate / reference) * math::Tan(0.5 * omega));
    }

    struct Shelf
    {
        float coefficient, mix;
    };

    struct Section
    {
        float gain, a1, a2, n2 = 0.0f;
    };

    // The shelves see the reference rate. Evaluate both with one rotation,
    // preserving the phase precision used to calibrate the original loop.
    // Both higher-order sections reuse the same host-rate rotation.
    template <class Phase>
    static float Magnitude(float omega, double rate, Shelf broad, Shelf high,
                           Section bending, Section constant) noexcept
    {
        static_assert(std::is_same_v<Phase, float> || std::is_same_v<Phase, double>);
        const auto warped = static_cast<float>(ReferenceOmega(omega, rate));
        Phase s, c;
        math::SinCos(static_cast<Phase>(warped), s, c);
        const auto magnitude = [sine = static_cast<float>(s), cosine = static_cast<float>(c)](Shelf filter)
        {
            const float coefficient = filter.coefficient;
            const float re = 1.0f - coefficient * cosine;
            const float im = coefficient * sine;
            const float norm = re * re + im * im;
            const float lowRe = (1.0f - coefficient) * re / norm;
            const float lowIm = -(1.0f - coefficient) * im / norm;
            return static_cast<float>(math::Hypot((1.0f - filter.mix) + filter.mix * lowRe,
                                                  filter.mix * lowIm));
        };
        const float shelves = (broad.mix == 0.0f ? 1.0f : magnitude(broad)) * magnitude(high);
        double s1, c1;
        math::SinCos(static_cast<double>(omega), s1, c1);
        const auto bend = BendingMagnitudeAt(bending.gain, bending.a1, bending.a2, omega, s1, c1);
        const auto flat = ConstantResponseAt(constant.gain, constant.a1, constant.a2, constant.n2,
                                             math::Complex(c1, -s1));
        return shelves * static_cast<float>(bend * math::Abs(flat));
    }

    static double BendingMagnitude(double gain, double a1, double a2, double omega) noexcept
    {
        double s1, c1;
        math::SinCos(omega, s1, c1);
        return BendingMagnitudeAt(gain, a1, a2, omega, s1, c1);
    }

    static math::Complex ConstantResponse(double gain, double a1, double a2,
                                         double n2, double omega) noexcept
    {
        return ConstantResponseAt(gain, a1, a2, n2, math::Polar(1.0, -omega));
    }

    static double ConstantMagnitude(double gain, double a1, double a2, double n2, double omega) noexcept
    {
        return math::Abs(ConstantResponse(gain, a1, a2, n2, omega));
    }

    double Phase(double omega, double rate) const noexcept
    {
        double sine, cosine;
        math::SinCos(ReferenceOmega(omega, rate, referenceRate), sine, cosine);
        const auto mixed = [sine, cosine](double coefficient, double mix)
        {
            const double re = 1.0 - coefficient * cosine;
            const double im = coefficient * sine;
            const double norm = re * re + im * im;
            const double lowRe = (1.0 - coefficient) * re / norm;
            const double lowIm = -(1.0 - coefficient) * im / norm;
            return -math::Atan2(mix * lowIm, (1.0 - mix) + mix * lowRe);
        };
        double s1, c1, s2, c2;
        math::SinCos(omega, s1, c1);
        math::SinCos(2.0 * omega, s2, c2);
        const double bending = math::Atan2(-bendingA1 * s1 - bendingA2 * s2,
                                            1.0 + bendingA1 * c1 + bendingA2 * c2);
        double constant = 0.0;
        if (constantA1 != 0.0 || constantA2 != 0.0 || constantN1 != 0.0 || constantN2 != 0.0)
            constant = -math::Arg(ConstantResponse(1.0 + constantA1 + constantA2
                - constantN1 - constantN2, constantA1, constantA2, constantN2, omega));
        return mixed(broadCoefficient, broadMix) + mixed(highCoefficient, highMix)
             + bending + constant;
    }

private:
    static double BendingMagnitudeAt(double gain, double a1, double a2, double omega,
                                     double s1, double c1) noexcept
    {
        double s2, c2;
        math::SinCos(2.0 * omega, s2, c2);
        return gain / math::Abs(math::Complex(1.0 + a1 * c1 + a2 * c2, a1 * s1 + a2 * s2));
    }

    // Reconstruct the coefficients of the unit-DC difference form at the
    // precision stored in the voice. Rounding them in double moves pitch.
    static math::Complex ConstantResponseAt(double gain, double a1, double a2,
                                           double n2, math::Complex z) noexcept
    {
        const auto denominator = 1.0 + a1 * z + a2 * z * z;
        const double g0 = 1.0f - static_cast<float>(gain);
        const double g1 = static_cast<float>(n2) - static_cast<float>(a2);
        return 1.0 - (1.0 - z) * (g0 + g1 * z) / denominator;
    }
};

template <std::size_t N>
struct StringAllpasses
{
    static_assert(N > 0);
    std::array<double, N> a1 {}, a2 {};
    std::array<bool, N> used { true };
};

class StringLoopTuning
{
public:
    struct Fit
    {
        double delay = 3.0, decayRatio = 0.0, poleRatio = 0.0;
        double a1 = 0.0, a2 = 0.0;
        double residual = std::numeric_limits<double>::infinity();
    };

    // maximumDelay excludes the space reserved for interpolation. Reuse
    // the fundamental's loss and trigonometric basis for all trial sections.
    StringLoopTuning(double fundamental, double rate, int maximumDelay,
                     const StringLoopLoss& loss = {}) noexcept
        : omega_(fundamental > 0.0 && fundamental < rate && math::IsFinite(rate)
                    ? math::kTwoPi * fundamental / rate : 0.0),
          period_(omega_ > 0.0 ? rate / fundamental : 0.0), rate_(rate),
          maximum_(maximumDelay), loss_(loss), basis_(omega_),
          fixed_(omega_ > 0.0 ? loss.Phase(omega_, rate) : 0.0)
    {}

    // Supply the active pole pairs. An all-zero pair is a pure two-sample
    // delay, so an absent section must instead have used[i] set to false.
    template <std::size_t N>
    double Delay(const StringAllpasses<N>& sections) const noexcept
    {
        double lag = 0.0;
        for (std::size_t i = 0; i < N; ++i)
            if (sections.used[i])
                lag += basis_.Phase(sections.a1[i], sections.a2[i]);
        return DelayForLag(lag);
    }

    // Fit a single allpass and the integer/fractional delay. Move the top
    // two phase anchors down from partials 7 and 11.5 at low host rates.
    Fit Collocate(double inharmonicity, double decayRatio, double poleRatio) const noexcept
    {
        if (!Valid() || !(inharmonicity >= 0.0) || !math::IsFinite(inharmonicity)
            || !math::IsFinite(decayRatio) || !math::IsFinite(poleRatio))
            return {};
        const auto stretched = [&](double partial)
        {
            return omega_ * partial * math::Sqrt((1.0 + inharmonicity * partial * partial)
                                                  / (1.0 + inharmonicity));
        };
        int highest = 12;
        while (highest > 3 && stretched(highest) > 0.84 * math::kPi)
            --highest;

        const double anchors[] { 1.0, static_cast<double>(1 + highest / 2), highest - 0.5 };
        std::array<double, 3> omega {}, lag {};
        for (std::size_t i = 0; i < omega.size(); ++i)
        {
            omega[i] = stretched(anchors[i]);
            lag[i] = (i == 0 ? fixed_ : loss_.Phase(omega[i], rate_)) - math::kTwoPi * anchors[i];
        }
        const StringDispersionCollocation solve(omega_, maximum_, omega, lag);
        const auto trial = [&](double decay, double pole)
        {
            double a1, a2;
            SecondOrderAllpassCoefficients(omega_, decay, pole, a1, a2);
            return std::array<double, 3> { DelayForLag(basis_.Phase(a1, a2)), decay, pole };
        };
        auto best = trial(std::clamp(decayRatio, 0.1, 30.0), std::clamp(poleRatio, 0.05, 15.0));
        double error = solve.Refine(best);
        // A Newton solve can stall at a box boundary. Only restart when
        // necessary, preserving the first best solution for equal residuals.
        for (double decay : { 5.0, 10.0, 20.0 })
            for (double pole : { 1.0, 2.0, 4.0, 8.0 })
            {
                if (error < 1.e-9)
                    break;
                auto candidate = trial(decay, pole);
                const double next = solve.Refine(candidate);
                if (next < error)
                {
                    error = next;
                    best = candidate;
                }
            }
        Fit fit { best[0], best[1], best[2] };
        SecondOrderAllpassCoefficients(omega_, best[1], best[2], fit.a1, fit.a2);
        fit.residual = error;
        return fit;
    }

private:
    double omega_, period_, rate_, maximum_;
    StringLoopLoss loss_;
    SecondOrderAllpassBasis basis_;
    double fixed_;

    bool Valid() const noexcept
    {
        return rate_ > 0.0 && omega_ > 0.0 && math::IsFinite(omega_)
            && maximum_ >= 3.0 && math::IsFinite(fixed_);
    }

    double DelayForLag(double dispersion) const noexcept
    {
        const double lag = fixed_ + dispersion;
        if (!Valid() || !math::IsFinite(lag))
            return 3.0;
        double delay = std::clamp(period_ - lag / omega_, 3.0, maximum_);
        for (int round = 0; round < 3; ++round)
        {
            // Hold the integer tap fixed while differentiating. Only change
            // taps between solves, where a phase discontinuity is harmless.
            const int tap = Thiran2DelayAnchor(delay);
            const auto phase = [&](double samples)
            {
                double a1, a2;
                Thiran2Coefficients(samples - tap, a1, a2);
                return tap * omega_ + basis_.Phase(a1, a2);
            };
            for (int i = 0; i < 6; ++i)
            {
                const double residual = phase(delay) + lag - math::kTwoPi;
                if (math::Abs(residual) < 1.e-11)
                    break;
                constexpr double h = 0.01;
                const double slope = (phase(delay + h) - phase(delay - h)) / (2.0 * h);
                if (math::Abs(slope) < 1.e-12)
                    break;
                delay = std::clamp(delay - residual / slope, 3.0, maximum_);
            }
            if (Thiran2DelayAnchor(delay) == tap)
                break;
        }
        return delay;
    }
};

} // namespace protocodus::dsp::filters
