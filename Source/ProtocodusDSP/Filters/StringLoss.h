#pragma once

// Waveguide string high-frequency loss sections and difference-form
// unit-DC filter:
// - DesignBendingLoss: Woodhouse/Chaigne-Weinreich bending internal-friction
//   all-pole section H(z) = (1 + a1 + a2) / (1 + a1 z^-1 + a2 z^-2) collocated
//   at 20 dB/s and 160 dB/s partials.
// - DesignConstantLoss: two-relaxation passive minimum-phase pole-zero fit for
//   linear-frequency delta and square-root air-damping loss (`airRoot`).
// - UnitDcSection<T>: y = x - (1 - z^-1)(c0 + c1 z^-1) / A(z) x preserving
//   exact H(1) = 1 in float, double, Float2, and Double2.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <type_traits>

namespace protocodus::dsp::filters {

struct LossSectionDesign
{
    double gain = 1.0;
    double a1 = 0.0;
    double a2 = 0.0;
    double n1 = 0.0;
    double n2 = 0.0;
};

namespace detail {

struct LossComplex
{
    double re = 0.0;
    double im = 0.0;
};

inline LossComplex LossSqrt(double re, double im) noexcept
{
    if (im == 0.0)
    {
        if (re >= 0.0)
            return { math::Sqrt(re), 0.0 };
        return { 0.0, math::Sqrt(-re) };
    }
    const double r = math::Hypot(re, im);
    if (re >= 0.0)
    {
        const double realPart = math::Sqrt(0.5 * r + 0.5 * re);
        return { realPart, im / (2.0 * realPart) };
    }
    const double imagPart = math::Copysign(math::Sqrt(0.5 * r - 0.5 * re), im);
    return { im / (2.0 * imagPart), imagPart };
}

// Of the reciprocal pair z + 1/z = 2 - u, return the root inside the unit circle.
inline LossComplex InsideUnitCircleRoot(double uRe, double uIm) noexcept
{
    const double sumRe = 2.0 - uRe;
    const double sumIm = -uIm;
    const double sqRe = sumRe * sumRe - sumIm * sumIm - 4.0;
    const double sqIm = 2.0 * sumRe * sumIm;
    const LossComplex root = LossSqrt(sqRe, sqIm);
    const LossComplex first { 0.5 * (sumRe + root.re), 0.5 * (sumIm + root.im) };
    const LossComplex second { 0.5 * (sumRe - root.re), 0.5 * (sumIm - root.im) };
    const double mag1Sq = first.re * first.re + first.im * first.im;
    const double mag2Sq = second.re * second.re + second.im * second.im;
    return mag1Sq < mag2Sq ? first : second;
}

} // namespace detail

// Inharmonic partial ratio n * sqrt((1 + B n^2) / (1 + B)).
inline double StretchedPartial(double partial, double inharmonicity) noexcept
{
    return partial * math::Sqrt((1.0 + inharmonicity * partial * partial)
                                / (1.0 + inharmonicity));
}

// Bending internal-friction decay rate (nepers/s) at partial n.
inline double BendingLossRate(double partial, double inharmonicity,
                              double factor, double fundamental) noexcept
{
    const double bending = inharmonicity * partial * partial;
    return math::kPi * fundamental * StretchedPartial(partial, inharmonicity)
         * factor * bending / (1.0 + bending);
}

// Two-pole all-pole bending-loss filter collocated at 20 dB/s and 160 dB/s.
inline LossSectionDesign DesignBendingLoss(double factor, double inharmonicity,
                                           double fundamental,
                                           double sampleRate) noexcept
{
    LossSectionDesign section;
    if (!(factor > 0.0) || !(inharmonicity > 0.0) || !(fundamental > 0.0)
        || !(sampleRate > 0.0))
        return section;

    constexpr double kCollocationLimit = 0.3;
    double below = 1.0;
    double above = kCollocationLimit * sampleRate / fundamental;
    if (!(above > 1.0))
        return section;
    for (int iteration = 0; iteration < 48; ++iteration)
    {
        const double middle = 0.5 * (below + above);
        if (StretchedPartial(middle, inharmonicity) * fundamental < kCollocationLimit * sampleRate)
            below = middle;
        else
            above = middle;
    }
    const double highest = below;

    const auto partialAt = [&] (double rate) noexcept {
        double lower = 1.0;
        double upper = highest;
        if (BendingLossRate(upper, inharmonicity, factor, fundamental) <= rate)
            return upper;
        for (int iteration = 0; iteration < 48; ++iteration)
        {
            const double middle = 0.5 * (lower + upper);
            if (BendingLossRate(middle, inharmonicity, factor, fundamental) < rate)
                lower = middle;
            else
                upper = middle;
        }
        return 0.5 * (lower + upper);
    };

    constexpr double kDecibelsPerNeper = 8.685889638065035;
    const double upperPartial = partialAt(160.0 / kDecibelsPerNeper);
    const double lowerPartial = math::Min(partialAt(20.0 / kDecibelsPerNeper), 0.5 * upperPartial);
    if (!(lowerPartial >= 1.0) || !(upperPartial > lowerPartial))
        return section;

    double target[2] {};
    double s[2] {};
    const double partials[2] { lowerPartial, upperPartial };
    for (int index = 0; index < 2; ++index)
    {
        const double loss = BendingLossRate(partials[index], inharmonicity, factor, fundamental)
                          / fundamental;
        target[index] = math::Expm1(2.0 * loss);
        const double halfOmega = math::kPi * fundamental
                               * StretchedPartial(partials[index], inharmonicity) / sampleRate;
        const double sinHalf = math::Sin(halfOmega);
        s[index] = sinHalf * sinHalf;
    }

    const double determinant = 64.0 * s[0] * s[1] * (s[1] - s[0]);
    if (!(math::Abs(determinant) > 1.0e-300))
        return section;
    double p = 16.0 * (target[0] * s[1] * s[1] - target[1] * s[0] * s[0]) / determinant;
    double q = 4.0 * (s[0] * target[1] - s[1] * target[0]) / determinant;
    if (q < 0.0)
    {
        q = 0.0;
        p = target[1] / (4.0 * s[1]);
    }
    else if (p < 0.0)
    {
        p = 0.0;
        q = target[1] / (16.0 * s[1] * s[1]);
    }
    if (!(p > 0.0 || q > 0.0) || !math::IsFinite(p) || !math::IsFinite(q))
        return section;

    if (q > 0.0)
    {
        const double disc = p * p - 4.0 * q;
        if (disc >= 0.0)
        {
            const double sqrtDisc = math::Sqrt(disc);
            const auto first = detail::InsideUnitCircleRoot((-p + sqrtDisc) / (2.0 * q), 0.0);
            const auto second = detail::InsideUnitCircleRoot((-p - sqrtDisc) / (2.0 * q), 0.0);
            section.a1 = -(first.re + second.re);
            section.a2 = first.re * second.re - first.im * second.im;
        }
        else
        {
            const double sqrtNeg = math::Sqrt(-disc);
            const auto first = detail::InsideUnitCircleRoot(-p / (2.0 * q), sqrtNeg / (2.0 * q));
            section.a1 = -2.0 * first.re;
            section.a2 = first.re * first.re + first.im * first.im;
        }
    }
    else
    {
        const auto root = detail::InsideUnitCircleRoot(-1.0 / p, 0.0);
        section.a1 = -root.re;
        section.a2 = 0.0;
    }

    section.gain = 1.0 + section.a1 + section.a2;
    if (!math::IsFinite(section.gain) || !(section.gain > 0.0)
        || !(math::Abs(section.a2) < 1.0)
        || !(math::Abs(section.a1) < 1.0 + section.a2))
        return {};
    return section;
}

// Two-relaxation passive minimum-phase pole-zero section for constant-angle
// loss (`delta`), optional square-root viscous air damping (`airRoot`), and
// optional quadratic frequency-dependent viscous loss (`viscous`).
inline LossSectionDesign DesignConstantLoss(double delta, double airRoot,
                                            double inharmonicity,
                                            double fundamental,
                                            double sampleRate,
                                            double viscous = 0.0) noexcept
{
    LossSectionDesign section;
    if (!(delta > 0.0 || airRoot > 0.0 || viscous > 0.0) || !(inharmonicity >= 0.0)
        || !(fundamental > 0.0) || !(sampleRate > 0.0))
        return section;

    constexpr double kDecibelsPerNeper = 8.685889638065035;
    const double topHz = math::Min(0.45 * sampleRate, 20000.0);
    if (!(StretchedPartial(2.0, inharmonicity) * fundamental < topHz))
        return section;

    double below = 1.0;
    double above = topHz / fundamental + 1.0;
    for (int iteration = 0; iteration < 48; ++iteration)
    {
        const double middle = 0.5 * (below + above);
        if (StretchedPartial(middle, inharmonicity) * fundamental < topHz)
            below = middle;
        else
            above = middle;
    }
    const double top = below;
    const double sqrtFund = math::Sqrt(fundamental);
    const double fundSq = fundamental * fundamental;

    const auto rateAt = [&] (double partial) noexcept {
        const double frequency = fundamental * StretchedPartial(partial, inharmonicity);
        double rate = math::kPi * frequency * delta
                    + (airRoot > 0.0 ? airRoot * (math::Sqrt(frequency) - sqrtFund) : 0.0);
        if (viscous > 0.0)
            rate += viscous * 4.0 * math::kPi * math::kPi * (frequency * frequency - fundSq);
        return rate;
    };
    const auto partialAt = [&] (double rate) noexcept {
        double lower = 1.0;
        double upper = top;
        if (rateAt(upper) <= rate)
            return upper;
        if (rateAt(lower) >= rate)
            return lower;
        for (int iteration = 0; iteration < 48; ++iteration)
        {
            const double middle = 0.5 * (lower + upper);
            if (rateAt(middle) < rate)
                lower = middle;
            else
                upper = middle;
        }
        return 0.5 * (lower + upper);
    };

    double lowest = math::Max(2.0, partialAt(3.0 / kDecibelsPerNeper));
    if (!(lowest < 0.8 * top))
        lowest = math::Max(2.0, math::Min(lowest, 0.25 * top));
    double highest = math::Min(top, partialAt(300.0 / kDecibelsPerNeper));
    highest = math::Max(highest, math::Min(top, 1.5 * lowest));
    if (!(highest > lowest))
        return section;

    constexpr int kBandCount = 12;
    constexpr int kTailCount = 4;
    const bool hasTail = top > 1.05 * highest;
    const int count = kBandCount + (hasTail ? kTailCount : 0);
    double u[kBandCount + kTailCount] {};
    double target[kBandCount + kTailCount] {};
    double weight[kBandCount + kTailCount] {};
    double loss[kBandCount + kTailCount] {};
    for (int index = 0; index < count; ++index)
    {
        const bool inBand = index < kBandCount;
        const double partial = inBand
            ? lowest * math::Pow(highest / lowest,
                                 static_cast<double>(index) / (kBandCount - 1))
            : highest * math::Pow(top / highest,
                                  static_cast<double>(index - kBandCount + 1) / kTailCount);
        const double half = math::kPi * fundamental
                          * StretchedPartial(partial, inharmonicity) / sampleRate;
        const double sinHalf = math::Sin(half);
        u[index] = 4.0 * sinHalf * sinHalf;
        loss[index] = rateAt(partial) / fundamental;
        target[index] = math::Expm1(2.0 * loss[index]);
        weight[index] = (inBand ? 1.0 : 0.1) / target[index];
    }

    const double first = u[0];
    const double last = u[kBandCount - 1];
    if (!(first > 0.0) || !(last > first))
        return section;

    constexpr double kLowerCorners[] { -0.25, 0.10, 0.15, 0.20 };
    constexpr double kUpperCorners[] { 0.90, 0.95, 1.00, 1.05, 1.50 };
    double bestError = math::DoubleFromBits(0x7ff0000000000000ull);
    double bestU1 = 0.0, bestU2 = 0.0, bestA = 0.0, bestB = 0.0;
    for (const double lowerCorner : kLowerCorners)
    {
        for (const double upperCorner : kUpperCorners)
        {
            const double u1 = first * math::Pow(last / first, lowerCorner);
            const double u2 = first * math::Pow(last / first, upperCorner);
            double s11 = 0.0, s12 = 0.0, s22 = 0.0, r1 = 0.0, r2 = 0.0;
            for (int index = 0; index < count; ++index)
            {
                const double denominator = (1.0 + u[index] / u1) * (1.0 + u[index] / u2);
                const double phi1 = weight[index] * u[index] / denominator;
                const double phi2 = phi1 * u[index];
                const double y = weight[index] * target[index];
                s11 += phi1 * phi1;
                s12 += phi1 * phi2;
                s22 += phi2 * phi2;
                r1 += phi1 * y;
                r2 += phi2 * y;
            }
            const double determinant = s11 * s22 - s12 * s12;
            double a = 0.0, b = 0.0;
            if (determinant > 1.0e-12 * s11 * s22)
            {
                a = (r1 * s22 - r2 * s12) / determinant;
                b = (r2 * s11 - r1 * s12) / determinant;
            }
            if (!(a >= 0.0) || !(a + 4.0 * b >= 0.0))
            {
                a = s11 > 0.0 ? r1 / s11 : 0.0;
                b = 0.0;
            }
            if (!(a > 0.0) || !math::IsFinite(a) || !math::IsFinite(b))
                continue;
            double error = 0.0;
            for (int index = 0; index < kBandCount; ++index)
            {
                const double denominator = (1.0 + u[index] / u1) * (1.0 + u[index] / u2);
                const double fitted = 0.5 * math::Log1p(
                    (a * u[index] + b * u[index] * u[index]) / denominator);
                error = math::Max(error, math::Abs(fitted / loss[index] - 1.0));
            }
            if (error < bestError)
            {
                bestError = error;
                bestU1 = u1;
                bestU2 = u2;
                bestA = a;
                bestB = b;
            }
        }
    }

    if (!math::IsFinite(bestError))
        return section;

    const double zero1 = detail::InsideUnitCircleRoot(-bestU1, 0.0).re;
    const double zero2 = detail::InsideUnitCircleRoot(-bestU2, 0.0).re;
    const double b1 = -(zero1 + zero2);
    const double b2 = zero1 * zero2;
    const double p = 1.0 / bestU1 + 1.0 / bestU2 + bestA;
    const double q = 1.0 / (bestU1 * bestU2) + bestB;
    double a1 = 0.0, a2 = 0.0;
    if (q != 0.0)
    {
        const double disc = p * p - 4.0 * q;
        if (disc >= 0.0)
        {
            const double sqrtDisc = math::Sqrt(disc);
            const auto pole1 = detail::InsideUnitCircleRoot((-p + sqrtDisc) / (2.0 * q), 0.0);
            const auto pole2 = detail::InsideUnitCircleRoot((-p - sqrtDisc) / (2.0 * q), 0.0);
            a1 = -(pole1.re + pole2.re);
            a2 = pole1.re * pole2.re - pole1.im * pole2.im;
        }
        else
        {
            const double sqrtNeg = math::Sqrt(-disc);
            const auto pole1 = detail::InsideUnitCircleRoot(-p / (2.0 * q), sqrtNeg / (2.0 * q));
            a1 = -2.0 * pole1.re;
            a2 = pole1.re * pole1.re + pole1.im * pole1.im;
        }
    }
    else
    {
        a1 = -detail::InsideUnitCircleRoot(-1.0 / p, 0.0).re;
    }

    const double gain = (1.0 + a1 + a2) / (1.0 + b1 + b2);
    if (!math::IsFinite(a1) || !math::IsFinite(a2) || !math::IsFinite(gain)
        || !(gain > 0.0) || !(math::Abs(a2) < 1.0) || !(math::Abs(a1) < 1.0 + a2)
        || !(math::Abs(b2) < 1.0) || !(math::Abs(b1) < 1.0 + b2))
        return section;

    section.gain = gain;
    section.a1 = a1;
    section.a2 = a2;
    section.n1 = gain * b1;
    section.n2 = gain * b2;
    return section;
}

// Overload without air-damping term (for linear-frequency constant-loss fit).
inline LossSectionDesign DesignConstantLoss(double delta, double inharmonicity,
                                            double fundamental,
                                            double sampleRate) noexcept
{
    return DesignConstantLoss(delta, 0.0, inharmonicity, fundamental, sampleRate);
}

namespace detail {

// Both forms store the last input, its first difference and two samples
// of the signal removed from the wave. Keep the coefficients separate so a
// moving loss law can use the incident wave to initialise a newly live pole.
template<typename State, typename T>
inline T TakeUnitDc(State& s, T x, T c0, T c1, T a1, T a2) noexcept
{
    const T difference = x - s.previousInput;
    T w {};
    T u {};
    if constexpr (std::is_same<T, math::Double2>::value)
    {
        w = math::MulAdd(c1 * s.previousDifference, c0, difference);
        u = math::MulSub(math::MulSub(w, a1, s.u1), a2, s.u2);
    }
    else
    {
        w = c0 * difference + c1 * s.previousDifference;
        u = w - a1 * s.u1 - a2 * s.u2;
    }
    s.previousInput = x;
    s.previousDifference = difference;
    s.u2 = s.u1;
    s.u1 = u;
    return u;
}

// The fixed and travelling sections were fitted with different multiply-add
// order. Keep the rounded product in each sum even on FMA-capable targets.
enum class UnitDcPath { Fixed, Travelling };

template<UnitDcPath Path, typename State>
inline math::Double2 TakeUnitDcPair(State& left, State& right, math::Double2 x,
                                   math::Double2 c0, math::Double2 c1,
                                   math::Double2 a1, math::Double2 a2) noexcept
{
    using math::Double2;
    const Double2 diff = x - Double2::Of(left.previousInput, right.previousInput);
    const Double2 last = Double2::Of(left.previousDifference, right.previousDifference);
    const Double2 u1 = Double2::Of(left.u1, right.u1);
    const Double2 u2 = Double2::Of(left.u2, right.u2);
    const Double2 w = Path == UnitDcPath::Fixed ? math::MulAdd(c1 * last, c0, diff)
                                                : math::MulAdd(diff * c0, last, c1);
    const Double2 u = math::MulSub(math::MulSub(w, a1, u1), a2, u2);
    const Double2 next = Path == UnitDcPath::Fixed ? math::FlushDenormal(u) : u;
    left.previousInput = x[0];
    right.previousInput = x[1];
    left.previousDifference = diff[0];
    right.previousDifference = diff[1];
    left.u2 = u1[0];
    right.u2 = u1[1];
    left.u1 = next[0];
    right.u1 = next[1];
    return u;
}

} // namespace detail

// Difference-form loss history for per-sample coefficients. A held wave
// loses exactly zero. Take returns the amount removed so callers can also
// apply a fractional loss on the first traversal. The caller owns the
// coefficient transitions and silence policy (no per-sample state floor).
// For (g + n1 z^-1 + n2 z^-2) / A(z) with unity DC use c0 = 1-g, c1 = n2-a2.
struct UnitDcState
{
    double previousInput = 0.0, previousDifference = 0.0, u1 = 0.0, u2 = 0.0;

    void Reset(double heldInput = 0.0) noexcept
    {
        previousInput = heldInput;
        previousDifference = u1 = u2 = 0.0;
    }

    double Take(double x, double c0, double c1, double a1, double a2) noexcept
    {
        return detail::TakeUnitDc(*this, x, c0, c1, a1, a2);
    }

    static math::Double2 TakePair(UnitDcState& left, UnitDcState& right, math::Double2 x,
                                  math::Double2 c0, math::Double2 c1,
                                  math::Double2 a1, math::Double2 a2) noexcept
    {
        return detail::TakeUnitDcPair<detail::UnitDcPath::Travelling>(left, right, x, c0, c1, a1, a2);
    }
};

// Difference-form 2-pole / 2-zero loss section:
//   y = x - (1 - z^-1)(c0 + c1 z^-1) / (1 + a1 z^-1 + a2 z^-2) x
// Exact unity gain at DC in float, double, Float2, and Double2.
template <typename T = double>
struct UnitDcSection
{
    T c0 = math::detail::Splat<T>(0.0);
    T c1 = math::detail::Splat<T>(0.0);
    T a1 = math::detail::Splat<T>(0.0);
    T a2 = math::detail::Splat<T>(0.0);
    T previousInput = math::detail::Splat<T>(0.0);
    T previousDifference = math::detail::Splat<T>(0.0);
    T u1 = math::detail::Splat<T>(0.0);
    T u2 = math::detail::Splat<T>(0.0);
    bool active = false;

    void Design(const LossSectionDesign& s) noexcept
    {
        active = (s.gain != 1.0 || s.a1 != 0.0 || s.a2 != 0.0);
        if constexpr (std::is_same<T, math::Double2>::value)
        {
            c0 = math::Double2::Splat(1.0 - s.gain);
            c1 = math::Double2::Splat(s.n2 - s.a2);
            a1 = math::Double2::Splat(s.a1);
            a2 = math::Double2::Splat(s.a2);
        }
        else if constexpr (std::is_same<T, math::Float2>::value)
        {
            c0 = math::Float2::Splat(static_cast<float>(1.0 - s.gain));
            c1 = math::Float2::Splat(static_cast<float>(s.n2 - s.a2));
            a1 = math::Float2::Splat(static_cast<float>(s.a1));
            a2 = math::Float2::Splat(static_cast<float>(s.a2));
        }
        else
        {
            c0 = static_cast<T>(1.0 - s.gain);
            c1 = static_cast<T>(s.n2 - s.a2);
            a1 = static_cast<T>(s.a1);
            a2 = static_cast<T>(s.a2);
        }
    }

    // Per-lane design for Double2 / Float2 SIMD pairs.
    void DesignPair(const LossSectionDesign& left, const LossSectionDesign& right) noexcept
    {
        active = (left.gain != 1.0 || left.a1 != 0.0 || left.a2 != 0.0)
              || (right.gain != 1.0 || right.a1 != 0.0 || right.a2 != 0.0);
        if constexpr (std::is_same<T, math::Double2>::value)
        {
            c0 = math::Double2::Of(1.0 - left.gain, 1.0 - right.gain);
            c1 = math::Double2::Of(left.n2 - left.a2, right.n2 - right.a2);
            a1 = math::Double2::Of(left.a1, right.a1);
            a2 = math::Double2::Of(left.a2, right.a2);
        }
        else if constexpr (std::is_same<T, math::Float2>::value)
        {
            c0 = math::Float2::Of(static_cast<float>(1.0 - left.gain),
                                  static_cast<float>(1.0 - right.gain));
            c1 = math::Float2::Of(static_cast<float>(left.n2 - left.a2),
                                  static_cast<float>(right.n2 - right.a2));
            a1 = math::Float2::Of(static_cast<float>(left.a1),
                                  static_cast<float>(right.a1));
            a2 = math::Float2::Of(static_cast<float>(left.a2),
                                  static_cast<float>(right.a2));
        }
        else
        {
            Design(left);
        }
    }

    void Reset() noexcept
    {
        previousInput = math::detail::Splat<T>(0.0);
        previousDifference = math::detail::Splat<T>(0.0);
        u1 = math::detail::Splat<T>(0.0);
        u2 = math::detail::Splat<T>(0.0);
    }

    void Flush() noexcept
    {
        previousDifference = math::FlushDenormal(previousDifference);
        u1 = math::FlushDenormal(u1);
        u2 = math::FlushDenormal(u2);
    }

    T Process(T x) noexcept
    {
        if (!active)
            return x;
        const T u = detail::TakeUnitDc(*this, x, c0, c1, a1, a2);
        u1 = math::FlushDenormal(u);
        return x - u;
    }
};

// Steps two scalar UnitDcSection<double> filters side by side in Double2 via MulAdd/MulSub
// (keeping exact arm64 FMA contraction parity with scalar-pair vector loops).
inline math::Double2 ProcessPair(UnitDcSection<double>& a, UnitDcSection<double>& b, math::Double2 x) noexcept
{
    if (!a.active && !b.active)
        return x;
    if (!a.active || !b.active)
        return math::Double2::Of(a.Process(x[0]), b.Process(x[1]));

    const math::Double2 c0v = math::Double2::Of(a.c0, b.c0);
    const math::Double2 c1v = math::Double2::Of(a.c1, b.c1);
    const math::Double2 a1v = math::Double2::Of(a.a1, b.a1);
    const math::Double2 a2v = math::Double2::Of(a.a2, b.a2);
    return x - detail::TakeUnitDcPair<detail::UnitDcPath::Fixed>(a, b, x, c0v, c1v, a1v, a2v);
}

} // namespace protocodus::dsp::filters
