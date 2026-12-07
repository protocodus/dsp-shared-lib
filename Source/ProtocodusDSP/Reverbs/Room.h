#pragma once

// Parameterized diffuse room reverb and FDN building blocks:
// - CayleyScatter<Pairs>: lossless 2x2 Cayley/half-angle rotation pairs
//   (c^2 + s^2 = 1 exactly) with smoothstep drift for zero-step room motion.
// - AbsorptionFilter / AbsorptionPair<Anchors, Order>: multi-anchor (2..4)
//   1st- or 2nd-order Jot RT60 shelf decay filter (Double2 packed for pairs).
// - DiffuseRoom: 16-line Householder FDN with golden-angle drift modulation,
//   4 Schroeder input diffusers, 5 geometric XY early reflections, optional
//   multi-anchor RT60 decay, optional Cayley FDN scattering, optional
//   low-frequency ear coherence crossover, zero-input sleep, and O(1) Reset().
//
// Header-only, zero libm/cstring/vector includes, zero load-time globals,
// alignof <= 8 throughout.

#include "ProtocodusDSP/Filters/OnePole.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace protocodus::dsp::reverbs {

// Lossless 2x2 Cayley/half-angle scattering rotation pairs for FDN lines:
//   t = halfAngle, c = (1 - t^2)/(1 + t^2), s = 2*t/(1 + t^2) => c^2 + s^2 = 1.
template <std::size_t Pairs>
class CayleyScatter
{
    static_assert(Pairs >= 1, "CayleyScatter requires Pairs >= 1");

public:
    struct Rotation
    {
        double cosine = 1.0;
        double sine = 0.0;
    };
    using Coefficients = std::array<Rotation, Pairs>;

    void Configure(double sampleRate, std::uint32_t seed = 0,
                   double maxHalfAngle = 0.015,
                   double minSeconds = 2.5, double maxSeconds = 6.5) noexcept
    {
        const double rate = math::IsFinite(sampleRate)
            ? math::Clamp(sampleRate, 8000.0, 1536000.0)
            : 48000.0;
        stepSeconds_ = 1.0 / rate;
        seed_ = seed;
        maxHalfAngle_ = math::Clamp(maxHalfAngle, 0.0, 0.5);
        minSeconds_ = math::Max(0.1, minSeconds);
        maxSeconds_ = math::Max(minSeconds_, maxSeconds);
        Reset();
    }

    void Reset() noexcept
    {
        for (std::size_t i = 0; i < Pairs; ++i)
        {
            Motion& m = motion_[i];
            m = {};
            m.random = Mix(seed_ + 0x9e3779b9u * static_cast<std::uint32_t>(i + 1));
            if (m.random == 0)
                m.random = 0x6d2b79f5u;
            NextSegment(m);
        }
    }

    Coefficients Next() noexcept
    {
        Coefficients result {};
        for (std::size_t i = 0; i < Pairs; ++i)
        {
            const Motion& m = motion_[i];
            const double phase = math::Clamp(m.elapsed * m.inverseDuration, 0.0, 1.0);
            const double smooth = phase * phase * (3.0 - 2.0 * phase);
            const double halfAngle = m.from + smooth * (m.to - m.from);
            const double sq = halfAngle * halfAngle;
            const double inv = 1.0 / (1.0 + sq);
            result[i] = { 1.0 - 2.0 * sq * inv, 2.0 * halfAngle * inv };
        }
        Advance();
        return result;
    }

    void Advance() noexcept
    {
        for (Motion& m : motion_)
        {
            m.elapsed += stepSeconds_;
            if (m.elapsed >= m.duration)
            {
                m.elapsed -= m.duration;
                NextSegment(m);
            }
        }
    }

    template <typename Sample>
    static void Apply(Sample* values,
                      const std::array<std::array<int, 2>, Pairs>& indices,
                      const Coefficients& coeffs) noexcept
    {
        for (std::size_t i = 0; i < Pairs; ++i)
        {
            const Rotation& r = coeffs[i];
            const int i0 = indices[i][0];
            const int i1 = indices[i][1];
            const double a = static_cast<double>(values[i0]);
            const double b = static_cast<double>(values[i1]);
            values[i0] = static_cast<Sample>(r.cosine * a - r.sine * b);
            values[i1] = static_cast<Sample>(r.sine * a + r.cosine * b);
        }
    }

private:
    struct Motion
    {
        double elapsed = 0.0;
        double duration = 1.0;
        double inverseDuration = 1.0;
        double from = 0.0;
        double to = 0.0;
        std::uint32_t random = 1;
    };

    static std::uint32_t Mix(std::uint32_t value) noexcept
    {
        value ^= value >> 16;
        value *= 0x7feb352du;
        value ^= value >> 15;
        value *= 0x846ca68bu;
        return value ^ (value >> 16);
    }

    static double Uniform(Motion& m) noexcept
    {
        std::uint32_t v = m.random;
        v ^= v << 13;
        v ^= v >> 17;
        v ^= v << 5;
        m.random = v;
        return static_cast<double>(v >> 8) * (1.0 / 16777216.0);
    }

    void NextSegment(Motion& m) noexcept
    {
        m.from = m.to;
        m.to = (2.0 * Uniform(m) - 1.0) * maxHalfAngle_;
        m.duration = minSeconds_ + (maxSeconds_ - minSeconds_) * Uniform(m);
        m.inverseDuration = 1.0 / m.duration;
    }

    std::array<Motion, Pairs> motion_ {};
    double stepSeconds_ = 1.0 / 48000.0;
    double maxHalfAngle_ = 0.015;
    double minSeconds_ = 2.5;
    double maxSeconds_ = 6.5;
    std::uint32_t seed_ = 0;
};

// Multi-anchor Jot RT60 decay absorption filter (2..4 frequency anchors,
// 1st- or 2nd-order monotonic shelves). Zero std-math includes, alignof <= 8.
class AbsorptionFilter
{
public:
    static constexpr int kMaxAnchors = 4;

    void Prepare(double rate, const double* anchorsHz, int anchors,
                 int order = 1, const double* cornersHz = nullptr) noexcept
    {
        rate_ = rate > 0.0 ? rate : 48000.0;
        count_ = math::Clamp(anchors, 2, kMaxAnchors);
        order_ = order >= 2 ? 2 : 1;
        for (int k = 0; k < count_; ++k)
            cos_[k] = math::Cos(math::kTwoPi * anchorsHz[k] / rate_);
        for (int j = 0; j < count_ - 1; ++j)
        {
            const double corner = (cornersHz && cornersHz[j] > 0.0)
                ? cornersHz[j]
                : math::Sqrt(anchorsHz[j] * anchorsHz[j + 1]);
            const double clampedCorner = math::Clamp(corner, 5.0, rate_ * 0.45);
            tan_[j] = math::Tan(math::kPi * clampedCorner / rate_);
            tan2_[j] = tan_[j] * tan_[j];
            span_[j] = math::Log10(anchorsHz[j + 1] / anchorsHz[j]);
        }
        for (int j = 0; j < count_ - 1; ++j)
            for (int k = 0; k < count_; ++k)
                anchorW_[j][k] = NormalizedW(cos_[k], tan2_[j]);
        const double lowest = anchorsHz[0] / 16.0;
        const double nyquist = 0.5 * rate_;
        for (int i = 0; i < kProbes; ++i)
        {
            const double hz = i == 0
                ? 0.0
                : lowest * math::Pow(nyquist / lowest, static_cast<double>(i - 1) / (kProbes - 2));
            probeCos_[i] = math::Cos(math::kTwoPi * hz / rate_);
            probeBand_[i] = 0;
            for (int k = 0; k < count_; ++k)
                if (hz > anchorsHz[k])
                    probeBand_[i] = k + 1;
            for (int j = 0; j < count_ - 1; ++j)
                probeW_[j][i] = NormalizedW(probeCos_[i], tan2_[j]);
        }
        Reset();
    }

    void Reset() noexcept
    {
        for (FirstOrder& f : first_)
            f.s = 0.0;
        for (SecondOrder& s : second_)
            s.s1 = s.s2 = 0.0;
    }

    void Flush(double threshold = 1.0e-100) noexcept
    {
        for (FirstOrder& f : first_)
            if (math::Abs(f.s) < threshold)
                f.s = 0.0;
        for (SecondOrder& s : second_)
        {
            if (math::Abs(s.s1) < threshold)
                s.s1 = 0.0;
            if (math::Abs(s.s2) < threshold)
                s.s2 = 0.0;
        }
    }

    void Design(double lineSeconds, const double* rt60PerAnchor) noexcept
    {
        switch (count_)
        {
            case 2: DesignFixed<2>(lineSeconds, rt60PerAnchor); break;
            case 3: DesignFixed<3>(lineSeconds, rt60PerAnchor); break;
            default: DesignFixed<4>(lineSeconds, rt60PerAnchor); break;
        }
    }

    template <int Anchors>
    void DesignFixed(double lineSeconds, const double* rt60PerAnchor) noexcept
    {
        static_assert(Anchors >= 2 && Anchors <= kMaxAnchors, "Anchors must be in [2, 4]");
        double decades[kMaxAnchors] {};
        for (int k = 0; k < Anchors; ++k)
        {
            const double r = rt60PerAnchor[k] >= 1.0e-4 ? rt60PerAnchor[k] : 1.0e-4;
            decades[k] = -3.0 * lineSeconds / r;
        }
        if (SolveFixed<Anchors, false>(decades, true))
            return;

        double fits = 0.0;
        double fails = static_cast<double>(order_ * (Anchors - 1));
        double held[kMaxAnchors] {};
        double bestGain = 1.0;
        double trialGain = 1.0;
        double bestShelf[kMaxAnchors - 1] {};
        double trialShelf[kMaxAnchors - 1] {};
        bool haveBest = false;
        for (int step = 0; step < kSlopeSteps; ++step)
        {
            const double slope = 0.5 * (fits + fails);
            HoldFixed<Anchors>(decades, slope, held);
            if (SolveFixed<Anchors, true>(held, false, &trialGain, trialShelf))
            {
                fits = slope;
                bestGain = trialGain;
                for (int j = 0; j < Anchors - 1; ++j)
                    bestShelf[j] = trialShelf[j];
                haveBest = true;
            }
            else
            {
                fails = slope;
            }
        }
        HoldFixed<Anchors>(decades, fits, held);
        if (haveBest)
        {
            gain_ = bestGain;
            BuildFixed<Anchors>(bestShelf);
        }
        else
        {
            SolveFixed<Anchors, false>(held, true);
        }
    }

    double Process(double x) noexcept
    {
        double y = gain_ * x;
        if (order_ == 1)
        {
            for (int j = 0; j < count_ - 1; ++j)
                y = first_[j].Process(y);
        }
        else
        {
            for (int j = 0; j < count_ - 1; ++j)
                y = second_[j].Process(y);
        }
        return y;
    }

    double Gain() const noexcept { return gain_; }
    int Order() const noexcept { return order_; }

    struct FirstOrder
    {
        double b0 = 1.0, b1 = 0.0, a1 = 0.0, s = 0.0;
        double Process(double x) noexcept
        {
            const double y = b0 * x + s;
            s = math::FlushDenormal(b1 * x - a1 * y);
            return y;
        }
    };

    struct SecondOrder
    {
        double b0 = 1.0, b1 = 0.0, b2 = 0.0, a1 = 0.0, a2 = 0.0, s1 = 0.0, s2 = 0.0;
        double Process(double x) noexcept
        {
            const double y = b0 * x + s1;
            s1 = math::FlushDenormal((b1 * x + s2) - a1 * y);
            s2 = math::FlushDenormal(b2 * x - a2 * y);
            return y;
        }
    };

    const FirstOrder& Shelf1(int j) const noexcept { return first_[j]; }
    const SecondOrder& Shelf2(int j) const noexcept { return second_[j]; }

    double MagnitudeAt(double hz) const noexcept
    {
        const double c = math::Cos(math::kTwoPi * hz / rate_);
        double m2 = 1.0;
        if (order_ == 1)
        {
            for (int j = 0; j < count_ - 1; ++j)
            {
                const FirstOrder& f = first_[j];
                m2 *= (f.b0 * f.b0 + f.b1 * f.b1 + 2.0 * f.b0 * f.b1 * c)
                    / (1.0 + f.a1 * f.a1 + 2.0 * f.a1 * c);
            }
            return gain_ * math::Sqrt(m2);
        }
        const double s2 = 1.0 - c * c;
        for (int j = 0; j < count_ - 1; ++j)
        {
            const SecondOrder& s = second_[j];
            const double sb = (s.b0 + s.b2) * c + s.b1;
            const double db = s.b0 - s.b2;
            const double sa = (1.0 + s.a2) * c + s.a1;
            const double da = 1.0 - s.a2;
            m2 *= (sb * sb + db * db * s2) / (sa * sa + da * da * s2);
        }
        return gain_ * math::Sqrt(m2);
    }

private:
    static constexpr int kPasses = 12;
    static constexpr int kMaxPasses = 32;
    static constexpr int kSlopeSteps = 8;
    static constexpr int kProbes = 40;
    static constexpr double kTolerance = 0.01;
    static constexpr double kSlowestBetween = 1.5;
    static constexpr double kSlowestBelow = 3.0;
    static constexpr double kLoopCeiling = 0.9995;
    static constexpr double kLn10 = 2.302585092994046;

    double NormalizedW(double c, double t2) const noexcept
    {
        const double den = (1.0 + c) * t2;
        const double w2 = den > 1.0e-30 ? (1.0 - c) / den : 1.0e30;
        return order_ == 2 ? w2 * w2 : w2;
    }

    template <int Anchors, int Stride>
    static void ShelfNumDenCol(const double* shelfGain, int idx,
                               const double (*table)[Stride],
                               double& num, double& den) noexcept
    {
        const double g0 = shelfGain[0], w0 = table[0][idx];
        num = g0 * (g0 + w0);
        den = 1.0 + g0 * w0;
        if constexpr (Anchors >= 3)
        {
            const double g1 = shelfGain[1], w1 = table[1][idx];
            num *= g1 * (g1 * w1 + 1.0);
            den *= (w1 + g1);
        }
        if constexpr (Anchors >= 4)
        {
            const double g2 = shelfGain[2], w2 = table[2][idx];
            num *= g2 * (g2 * w2 + 1.0);
            den *= (w2 + g2);
        }
    }

    template <int Anchors>
    void HoldFixed(const double* decades, double slope, double* held) const noexcept
    {
        held[1] = decades[1];
        held[0] = held[1] + math::Clamp(decades[0] - held[1], -slope * span_[0], slope * span_[0]);
        for (int k = 2; k < Anchors; ++k)
        {
            const double reach = slope * span_[k - 1];
            held[k] = held[k - 1] + math::Clamp(decades[k] - held[k - 1], -reach, reach);
        }
    }

    template <int Anchors, bool Fallback>
    bool SolveFixed(const double* decades, bool emitCoeffs, double* outGain = nullptr,
                    double* outShelf = nullptr) noexcept
    {
        double target[kMaxAnchors] {};
        for (int k = 0; k < Anchors; ++k)
            target[k] = math::Exp(kLn10 * decades[k]);
        if (!(target[1] > 1.0e-30))
            return false;
        double shelfGain[kMaxAnchors - 1] {};
        shelfGain[0] = target[0] / target[1];
        for (int j = 1; j < Anchors - 1; ++j)
            shelfGain[j] = target[j + 1] / (target[j] > 1.0e-30 ? target[j] : 1.0e-30);
        constexpr int minPass = Fallback ? 3 : kPasses;
        constexpr int maxPass = Fallback ? 18 : kMaxPasses;
        for (int pass = 0;; ++pass)
        {
            double m[kMaxAnchors] {};
            for (int k = 0; k < Anchors; ++k)
            {
                double num = 0.0, den = 0.0;
                ShelfNumDenCol<Anchors, kMaxAnchors>(shelfGain, k, anchorW_, num, den);
                m[k] = math::Sqrt(num / (den > 1.0e-280 ? den : 1.0e-280));
            }
            if (!(m[1] > 1.0e-30))
                return false;
            gain_ = target[1] / m[1];
            if (pass >= minPass)
            {
                bool fits = true;
                bool anyFar = false;
                for (int k = 0; k < Anchors; ++k)
                {
                    const double err = math::Abs(gain_ * m[k] - target[k]);
                    const double tol = kTolerance * kLn10 * -decades[k] * target[k];
                    fits = fits && err <= tol;
                    if constexpr (Fallback)
                    {
                        if (err > 16.0 * tol)
                            anyFar = true;
                    }
                }
                if (fits)
                    break;
                if constexpr (Fallback)
                {
                    if (pass == 10 && anyFar)
                        return false;
                }
                if (pass == maxPass)
                    return false;
            }
            const double gm0 = gain_ * m[0];
            if (!(gm0 > 1.0e-30))
                return false;
            shelfGain[0] = math::Clamp(shelfGain[0] * (target[0] / gm0), 1.0e-12, 1.0e12);
            for (int j = 1; j < Anchors - 1; ++j)
            {
                const double gm = gain_ * m[j + 1];
                if (!(gm > 1.0e-30))
                    return false;
                shelfGain[j] = math::Clamp(shelfGain[j] * (target[j + 1] / gm), 1.0e-12, 1.0e12);
            }
        }
        double ceilingSq[kMaxAnchors + 1] {};
        {
            const double lim0 = math::Exp((kLn10 / kSlowestBelow) * decades[0]);
            const double c0 = lim0 < kLoopCeiling ? lim0 : kLoopCeiling;
            ceilingSq[0] = c0 * c0;
            for (int k = 1; k <= Anchors; ++k)
            {
                const double slowerDec =
                    (k < Anchors && decades[k] > decades[k - 1]) ? decades[k] : decades[k - 1];
                const double lim = math::Exp((kLn10 / kSlowestBetween) * slowerDec);
                const double c = lim < kLoopCeiling ? lim : kLoopCeiling;
                ceilingSq[k] = c * c;
            }
        }
        const math::Double2 gainSq2 = math::Double2::Splat(gain_ * gain_);
        const math::Double2 g0_2 = math::Double2::Splat(shelfGain[0]);
        const math::Double2 one2 = math::Double2::Splat(1.0);
        [[maybe_unused]] const math::Double2 g1_2 = Anchors >= 3 ? math::Double2::Splat(shelfGain[1]) : one2;
        [[maybe_unused]] const math::Double2 g2_2 = Anchors >= 4 ? math::Double2::Splat(shelfGain[2]) : one2;
        for (int i = 0; i < kProbes; i += 2)
        {
            const math::Double2 w0 = math::Double2::Load(&probeW_[0][i]);
            math::Double2 num = g0_2 * (g0_2 + w0);
            math::Double2 den = math::MulAdd(one2, g0_2, w0);
            if constexpr (Anchors >= 3)
            {
                const math::Double2 w1 = math::Double2::Load(&probeW_[1][i]);
                num *= g1_2 * math::MulAdd(one2, g1_2, w1);
                den *= (w1 + g1_2);
            }
            if constexpr (Anchors >= 4)
            {
                const math::Double2 w2 = math::Double2::Load(&probeW_[2][i]);
                num *= g2_2 * math::MulAdd(one2, g2_2, w2);
                den *= (w2 + g2_2);
            }
            const math::Double2 lhs = gainSq2 * num;
            const math::Double2 rhs = math::Double2::Of(ceilingSq[probeBand_[i]],
                                                        ceilingSq[probeBand_[i + 1]]) * den;
            if (!(lhs[0] <= rhs[0] && lhs[1] <= rhs[1]))
                return false;
        }
        if (outGain)
            *outGain = gain_;
        if (outShelf)
        {
            for (int j = 0; j < Anchors - 1; ++j)
                outShelf[j] = shelfGain[j];
        }
        if (emitCoeffs)
            BuildFixed<Anchors>(shelfGain);
        return true;
    }

    template <int Anchors>
    void BuildFixed(const double* shelfGain) noexcept
    {
        if (order_ == 1)
        {
            for (int j = 0; j < Anchors - 1; ++j)
            {
                const double g = shelfGain[j];
                FirstOrder& f = first_[j];
                if (math::Abs(g - 1.0) < 1.0e-12)
                {
                    f = { 1.0, 0.0, 0.0, f.s };
                    continue;
                }
                const double r = math::Sqrt(g);
                const double t = tan_[j];
                if (j == 0)
                {
                    const double inv = 1.0 / (1.0 + t / r);
                    f.b0 = (1.0 + r * t) * inv;
                    f.b1 = (r * t - 1.0) * inv;
                    f.a1 = (t / r - 1.0) * inv;
                }
                else
                {
                    const double inv = 1.0 / (1.0 + r * t);
                    f.b0 = (g + r * t) * inv;
                    f.b1 = (r * t - g) * inv;
                    f.a1 = (r * t - 1.0) * inv;
                }
            }
            return;
        }
        for (int j = 0; j < Anchors - 1; ++j)
        {
            const double g = shelfGain[j];
            SecondOrder& s = second_[j];
            if (math::Abs(g - 1.0) < 1.0e-12)
            {
                s = { 1.0, 0.0, 0.0, 0.0, 0.0, s.s1, s.s2 };
                continue;
            }
            const double r = math::Sqrt(g);
            const double q = math::Sqrt(r);
            const double t = tan_[j];
            const double t2 = tan2_[j];
            if (j == 0)
            {
                const double inv = 1.0 / (r + math::kSqrt2 * q * t + t2);
                s.b0 = (r + math::kSqrt2 * q * r * t + g * t2) * inv;
                s.b1 = 2.0 * (g * t2 - r) * inv;
                s.b2 = (r - math::kSqrt2 * q * r * t + g * t2) * inv;
                s.a1 = 2.0 * (t2 - r) * inv;
                s.a2 = (r - math::kSqrt2 * q * t + t2) * inv;
            }
            else
            {
                const double inv = 1.0 / (1.0 + math::kSqrt2 * q * t + r * t2);
                s.b0 = (g + math::kSqrt2 * q * r * t + r * t2) * inv;
                s.b1 = 2.0 * (r * t2 - g) * inv;
                s.b2 = (g - math::kSqrt2 * q * r * t + r * t2) * inv;
                s.a1 = 2.0 * (r * t2 - 1.0) * inv;
                s.a2 = (1.0 - math::kSqrt2 * q * t + r * t2) * inv;
            }
        }
    }

    double rate_ = 48000.0;
    int count_ = 0;
    int order_ = 1;
    double cos_[kMaxAnchors] {};
    double tan_[kMaxAnchors - 1] {};
    double tan2_[kMaxAnchors - 1] {};
    double anchorW_[kMaxAnchors - 1][kMaxAnchors] {};
    double span_[kMaxAnchors - 1] {};
    double probeCos_[kProbes] {};
    double probeW_[kMaxAnchors - 1][kProbes] {};
    int probeBand_[kProbes] {};
    double gain_ = 1.0;
    FirstOrder first_[kMaxAnchors - 1] {};
    SecondOrder second_[kMaxAnchors - 1] {};
};

// Runs two multi-anchor AbsorptionFilter lanes concurrently in Double2 (alignof <= 8).
template <int Anchors, int Order>
class AbsorptionPair
{
    static_assert(Anchors >= 2 && Anchors <= AbsorptionFilter::kMaxAnchors && (Order == 1 || Order == 2),
                  "AbsorptionPair supports 2..4 anchors and order 1 or 2");

public:
    static constexpr int kShelves = Anchors - 1;

    struct Coeffs
    {
        math::Double2 gain = math::Double2::Splat(1.0);
        math::Double2 b0[kShelves] {};
        math::Double2 b1[kShelves] {};
        math::Double2 b2[kShelves] {};
        math::Double2 a1[kShelves] {};
        math::Double2 a2[kShelves] {};
        bool isFlat = false;
    };

    void Prepare(double rate, const double* anchorsHz, const double* cornersHz = nullptr) noexcept
    {
        lane_[0].Prepare(rate, anchorsHz, Anchors, Order, cornersHz);
        lane_[1].Prepare(rate, anchorsHz, Anchors, Order, cornersHz);
        coeffs_ = Packed();
        Reset();
    }

    void Reset() noexcept
    {
        for (int j = 0; j < kShelves; ++j)
        {
            s1_[j] = math::Double2::Splat(0.0);
            s2_[j] = math::Double2::Splat(0.0);
        }
    }

    void Flush(double threshold = 1.0e-100) noexcept
    {
        for (int j = 0; j < kShelves; ++j)
        {
            s1_[j] = math::FlushTiny(s1_[j], threshold);
            s2_[j] = math::FlushTiny(s2_[j], threshold);
        }
    }

    Coeffs Design(double secondsA, double secondsB, const double* rt60PerAnchor) noexcept
    {
        lane_[0].template DesignFixed<Anchors>(secondsA, rt60PerAnchor);
        lane_[1].template DesignFixed<Anchors>(secondsB, rt60PerAnchor);
        coeffs_ = Packed();
        return coeffs_;
    }

    math::Double2 Process(math::Double2 x) noexcept
    {
        math::Double2 y = coeffs_.gain * x;
        if (coeffs_.isFlat)
            return y;
        if constexpr (Order == 1)
        {
            for (int j = 0; j < kShelves; ++j)
            {
                const math::Double2 out = math::MulAdd(s1_[j], coeffs_.b0[j], y);
                s1_[j] = math::FlushDenormal(math::MulSub(coeffs_.b1[j] * y, coeffs_.a1[j], out));
                y = out;
            }
        }
        else
        {
            for (int j = 0; j < kShelves; ++j)
            {
                const math::Double2 out = math::MulAdd(s1_[j], coeffs_.b0[j], y);
                s1_[j] = math::FlushDenormal(
                    math::MulSub(math::MulAdd(s2_[j], coeffs_.b1[j], y), coeffs_.a1[j], out));
                s2_[j] = math::FlushDenormal(math::MulSub(coeffs_.b2[j] * y, coeffs_.a2[j], out));
                y = out;
            }
        }
        return y;
    }

private:
    Coeffs Packed() const noexcept
    {
        Coeffs c;
        c.gain = math::Double2::Of(lane_[0].Gain(), lane_[1].Gain());
        bool flat = true;
        if constexpr (Order == 1)
        {
            for (int j = 0; j < kShelves; ++j)
            {
                const auto& l0 = lane_[0].Shelf1(j);
                const auto& l1 = lane_[1].Shelf1(j);
                c.b0[j] = math::Double2::Of(l0.b0, l1.b0);
                c.b1[j] = math::Double2::Of(l0.b1, l1.b1);
                c.a1[j] = math::Double2::Of(l0.a1, l1.a1);
                flat = flat && math::Abs(l0.b0 - 1.0) < 1.0e-12 && math::Abs(l1.b0 - 1.0) < 1.0e-12;
            }
        }
        else
        {
            for (int j = 0; j < kShelves; ++j)
            {
                const auto& l0 = lane_[0].Shelf2(j);
                const auto& l1 = lane_[1].Shelf2(j);
                c.b0[j] = math::Double2::Of(l0.b0, l1.b0);
                c.b1[j] = math::Double2::Of(l0.b1, l1.b1);
                c.b2[j] = math::Double2::Of(l0.b2, l1.b2);
                c.a1[j] = math::Double2::Of(l0.a1, l1.a1);
                c.a2[j] = math::Double2::Of(l0.a2, l1.a2);
                flat = flat && math::Abs(l0.b0 - 1.0) < 1.0e-12 && math::Abs(l1.b0 - 1.0) < 1.0e-12;
            }
        }
        c.isFlat = flat;
        return c;
    }

    AbsorptionFilter lane_[2] {};
    Coeffs coeffs_ {};
    math::Double2 s1_[kShelves] {};
    math::Double2 s2_[kShelves] {};
};

struct RoomReflection
{
    double seconds = 0.0;
    double level = 0.0;
    double forward = 0.0;
    double right = 0.0;
    double up = 0.0;
};

struct DiffuseRoomConfig
{
    double rt60 = 0.825;         // Low-frequency RT60 (seconds)
    double trebleShare = 0.250;  // Nyquist RT60 fraction relative to rt60
    double sizeScale = 1.0;      // Delay-length scale factor (> 0)
    double width = 0.6;          // Coincident cardioid stereo width [0, 1]
    double earlyCornerHz = 2000.0;
    double lateCornerHz = 3000.0;
    double diffuserGain = 0.7;
    double earCoherenceHz = 0.0; // > 0 enables LF interaural coherence below this corner
    double scatterDepth = 0.0;   // > 0 enables lossless 2x2 Cayley FDN scattering
    bool useMultiAnchor = false;
    std::array<double, 4> anchorHz { 125.0, 500.0, 2000.0, 8000.0 };
    std::array<double, 4> anchorRt60 { 1.03, 0.82, 0.64, 0.45 };
};

// Parameterized 16-line Householder FDN + golden-angle drift + 4 Schroeder
// diffusers + 5 XY early reflections, with optional multi-anchor RT60 decay,
// ear coherence, and Cayley scatter modulation. Heap-allocate via make_unique.
// Reset() is strictly O(1) via valid-horizon tracking.
class DiffuseRoom
{
public:
    static constexpr int kLines = 16;
    static constexpr int kMaxLine = 16384; // 85.3 ms @ 192 kHz (must be power of 2)
    static constexpr int kDiffusers = 4;
    static constexpr int kMaxDiffuser = 2048; // Power of 2
    static constexpr int kEarlyCount = 5;
    static constexpr int kMaxEarly = 8192; // Power of 2

    static constexpr std::array<double, kLines> kLineSeconds { {
        0.023396, 0.025354, 0.027646, 0.030146, 0.032729, 0.035604, 0.038771, 0.042229,
        0.045896, 0.049854, 0.054354, 0.059021, 0.064229, 0.069979, 0.076229, 0.083104 } };
    static constexpr std::array<double, kLines> kInputSign { {
        1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0,
        1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0 } };
    static constexpr std::array<double, kLines> kSideSign { {
        1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0,
        1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0 } };
    static constexpr std::array<double, kDiffusers> kDiffuserSeconds { {
        0.00153, 0.00271, 0.00419, 0.00587 } };
    static constexpr std::array<RoomReflection, kEarlyCount> kReflections { {
        { 0.00407, 0.42 * 0.9,  1.0,  0.0, -2.2 },
        { 0.01162, 0.204 * 0.8, 5.0,  0.0, -0.2 },
        { 0.01419, 0.173 * 0.8, 1.0,  0.0,  5.8 },
        { 0.02343, 0.113 * 0.8, 1.0, -9.0, -0.2 },
        { 0.02343, 0.113 * 0.8, 1.0,  9.0, -0.2 },
    } };
    static constexpr double kDriftSeconds = 0.000125;
    static constexpr double kSlowestDrift = 0.13;
    static constexpr double kFastestDrift = 0.97;
    static constexpr std::array<std::array<int, 2>, kLines / 2> kScatterPairs { {
        {{ 0, 8 }}, {{ 1, 9 }}, {{ 2, 10 }}, {{ 3, 11 }},
        {{ 4, 12 }}, {{ 5, 13 }}, {{ 6, 14 }}, {{ 7, 15 }}
    } };

    void Prepare(double sampleRate) noexcept
    {
        Prepare(DiffuseRoomConfig {}, sampleRate);
    }

    void Prepare(const DiffuseRoomConfig& config, double sampleRate) noexcept
    {
        rate_ = (math::IsFinite(sampleRate) && sampleRate > 0.0)
            ? math::Clamp(sampleRate, 8000.0, 192000.0)
            : 48000.0;
        config_ = config;
        config_.sizeScale = math::Clamp(config_.sizeScale, 0.25, 2.5);
        config_.diffuserGain = math::Clamp(config_.diffuserGain, 0.0, 0.85);
        config_.scatterDepth = math::Clamp(config_.scatterDepth, 0.0, 1.0);

        drift_ = kDriftSeconds * rate_;
        for (int i = 0; i < kLines; ++i)
        {
            const std::size_t idx = static_cast<std::size_t>(i);
            lineLength_[idx] = math::Clamp(kLineSeconds[idx] * config_.sizeScale * rate_,
                                           4.0, static_cast<double>(kMaxLine) - drift_ - 2.0);
            const double share = static_cast<double>((i * 7) % kLines) / static_cast<double>(kLines - 1);
            const double step = math::kTwoPi * (kSlowestDrift + share * (kFastestDrift - kSlowestDrift)) / rate_;
            math::SinCos(step, turnSin_[idx], turnCos_[idx]);
        }

        for (int i = 0; i < kDiffusers; ++i)
        {
            const std::size_t idx = static_cast<std::size_t>(i);
            diffusers_[idx].length = math::Clamp(
                math::FloorToInt(kDiffuserSeconds[idx] * config_.sizeScale * rate_),
                1, kMaxDiffuser - 1);
        }

        for (int i = 0; i < kEarlyCount; ++i)
        {
            const std::size_t idx = static_cast<std::size_t>(i);
            early_[idx].length = math::Clamp(
                math::FloorToInt(kReflections[idx].seconds * config_.sizeScale * rate_),
                1, kMaxEarly - 1);
        }

        widthSmoothing_ = 1.0 - math::Exp(-1.0 / (0.02 * rate_));
        widthSettleSamples_ = math::CeilToInt(0.64 * rate_);
        earlyPole_ = math::Exp(-math::kTwoPi * math::Min(config_.earlyCornerHz, 0.45 * rate_) / rate_);
        latePole_ = math::Exp(-math::kTwoPi * math::Min(config_.lateCornerHz, 0.45 * rate_) / rate_);

        if (config_.earCoherenceHz > 0.0)
            coherenceFilter_.Set(config_.earCoherenceHz, rate_);
        else
            coherenceFilter_.SetStep(0.0);

        scatter_.Configure(rate_, 0x526f6f6du, 0.015 * config_.scatterDepth);

        for (int p = 0; p < kLines / 2; ++p)
            absorptionPairs_[static_cast<std::size_t>(p)].Prepare(rate_, config_.anchorHz.data());

        ApplyDecayCoefficients();
        SetWidth(config_.width, true);
        Reset();
    }

    void SetDecay(double rt60, double trebleShare) noexcept
    {
        config_.rt60 = math::Max(0.05, rt60);
        config_.trebleShare = math::Clamp(trebleShare, 0.05, 1.0);
        config_.useMultiAnchor = false;
        ApplyDecayCoefficients();
    }

    void SetMultiAnchorDecay(const std::array<double, 4>& anchorRt60) noexcept
    {
        config_.anchorRt60 = anchorRt60;
        config_.useMultiAnchor = true;
        ApplyDecayCoefficients();
    }

    void SetWidth(double next, bool immediate = false) noexcept
    {
        next = math::IsFinite(next) ? math::Clamp(next, 0.0, 1.0) : 0.6;
        if (next == width_ && widthTargetsReady_)
        {
            if (immediate)
                TakeWidthTargets();
            return;
        }
        width_ = next;
        const double axis = width_ * 1.3089969389957472; // 0..75 deg each side
        double forward = 1.0, side = 0.0;
        math::SinCos(axis, side, forward);
        const double centre = (1.0 + forward / math::Sqrt(1.04)) * math::kSqrt2;
        for (int i = 0; i < kEarlyCount; ++i)
        {
            const std::size_t idx = static_cast<std::size_t>(i);
            const RoomReflection& r = kReflections[idx];
            const double invDist = 1.0 / math::Sqrt(r.forward * r.forward + r.right * r.right + r.up * r.up);
            early_[idx].leftTarget = r.level * (1.0 + (r.forward * forward - r.right * side) * invDist) / centre;
            early_[idx].rightTarget = r.level * (1.0 + (r.forward * forward + r.right * side) * invDist) / centre;
        }
        const double rho = (3.0 + math::Cos(2.0 * axis)) * 0.25;
        lateMidTarget_ = math::Sqrt((1.0 + rho) * 0.5);
        lateSideTarget_ = math::Sqrt((1.0 - rho) * 0.5);
        widthTargetsReady_ = true;
        widthRemaining_ = widthSettleSamples_;
        if (immediate)
            TakeWidthTargets();
    }

    void SetEarCoherenceHz(double hz) noexcept
    {
        config_.earCoherenceHz = hz > 0.0 ? hz : 0.0;
        if (config_.earCoherenceHz > 0.0)
            coherenceFilter_.Set(config_.earCoherenceHz, rate_);
        else
            coherenceFilter_.SetStep(0.0);
    }

    // Strictly O(1) audio-thread-safe reset via valid-horizon tracking.
    void Reset() noexcept
    {
        for (int i = 0; i < kLines; ++i)
        {
            const std::size_t idx = static_cast<std::size_t>(i);
            lineLow_[idx] = 0.0;
            math::SinCos(2.399963229728653 * static_cast<double>(i),
                         driftSin_[idx], driftCos_[idx]);
        }
        for (auto& ap : absorptionPairs_)
            ap.Reset();
        coherenceFilter_.Reset();
        scatter_.Reset();
        lineWrite_ = 0;
        diffuserWrite_ = 0;
        earlyWrite_ = 0;
        earlyL_ = 0.0;
        earlyR_ = 0.0;
        late_ = 0.0;
        samplesWritten_ = 0;
        resting_ = true;
        quietFor_ = 0;
        skipped_ = 0;
        TakeWidthTargets();
    }

    void Clear() noexcept { Reset(); }

    void FlushTiny() noexcept
    {
        for (double& low : lineLow_)
            if (math::Abs(low) < 1.0e-20)
                low = 0.0;
        for (auto& ap : absorptionPairs_)
            ap.Flush(1.0e-20);
        coherenceFilter_.Flush(1.0e-20);
        if (math::Abs(earlyL_) < 1.0e-20)
            earlyL_ = 0.0;
        if (math::Abs(earlyR_) < 1.0e-20)
            earlyR_ = 0.0;
        if (math::Abs(late_) < 1.0e-20)
            late_ = 0.0;
    }

    bool IsResting() const noexcept { return resting_; }

    void Process(double left, double right, double& roomLeft, double& roomRight) noexcept
    {
        if (!math::IsFinite(left))
            left = 0.0;
        if (!math::IsFinite(right))
            right = 0.0;

        if (widthRemaining_ > 0)
        {
            for (Tap& tap : early_)
            {
                tap.left += widthSmoothing_ * (tap.leftTarget - tap.left);
                tap.right += widthSmoothing_ * (tap.rightTarget - tap.right);
            }
            lateMid_ += widthSmoothing_ * (lateMidTarget_ - lateMid_);
            lateSide_ += widthSmoothing_ * (lateSideTarget_ - lateSide_);
            if (--widthRemaining_ == 0)
                TakeWidthTargets();
        }

        if (resting_)
        {
            if (left == 0.0 && right == 0.0)
            {
                TurnDrift();
                if (config_.scatterDepth > 0.0)
                    scatter_.Advance();
                ++skipped_;
                roomLeft = 0.0;
                roomRight = 0.0;
                return;
            }
            Wake();
        }

        std::array<double, kLines> out {};
        TurnDrift();
        for (int i = 0; i < kLines; ++i)
        {
            const std::size_t idx = static_cast<std::size_t>(i);
            const auto& buffer = lineBuffer_[idx];
            const double effLen = math::Clamp(lineLength_[idx] + drift_ * driftSin_[idx],
                                              1.0, static_cast<double>(kMaxLine - 2));
            const int whole = math::FloorToInt(effLen);
            const double r = effLen - static_cast<double>(whole);
            const int ageAt = (r > 0.0) ? (whole + 1) : whole;
            const int ageNext = whole;
            const double frac = (r > 0.0) ? (1.0 - r) : 0.0;
            const double sAt = (ageAt <= samplesWritten_)
                ? static_cast<double>(buffer[static_cast<std::size_t>((lineWrite_ - ageAt) & (kMaxLine - 1))])
                : 0.0;
            const double sNext = (ageNext <= samplesWritten_)
                ? static_cast<double>(buffer[static_cast<std::size_t>((lineWrite_ - ageNext) & (kMaxLine - 1))])
                : 0.0;
            out[idx] = sAt + frac * (sNext - sAt);
        }

        if (config_.useMultiAnchor)
        {
            for (int p = 0; p < kLines / 2; ++p)
            {
                const std::size_t pidx = static_cast<std::size_t>(p);
                const math::Double2 pairOut = absorptionPairs_[pidx].Process(
                    math::Double2::Of(out[static_cast<std::size_t>(2 * p)],
                                      out[static_cast<std::size_t>(2 * p + 1)]));
                absorptionPairs_[pidx].Flush(kSettled);
                out[static_cast<std::size_t>(2 * p)] = pairOut[0];
                out[static_cast<std::size_t>(2 * p + 1)] = pairOut[1];
            }
        }
        else
        {
            for (int i = 0; i < kLines; ++i)
            {
                const std::size_t idx = static_cast<std::size_t>(i);
                lineLow_[idx] = lineGain_[idx] * out[idx] + linePole_[idx] * lineLow_[idx];
                if (math::Abs(lineLow_[idx]) < kSettled)
                    lineLow_[idx] = 0.0;
                out[idx] = lineLow_[idx];
            }
        }

        if (config_.scatterDepth > 0.0)
            CayleyScatter<kLines / 2>::Apply(out.data(), kScatterPairs, scatter_.Next());

        double sum = 0.0;
        for (int i = 0; i < kLines; ++i)
            sum += out[static_cast<std::size_t>(i)];

        double input = 0.5 * (left + right);
        earlyBuffer_[static_cast<std::size_t>(earlyWrite_)] = Settled(input);
        double reflectedL = 0.0, reflectedR = 0.0;
        for (const Tap& tap : early_)
        {
            const int read = (earlyWrite_ - tap.length) & (kMaxEarly - 1);
            const double x = (tap.length <= samplesWritten_)
                ? static_cast<double>(earlyBuffer_[static_cast<std::size_t>(read)])
                : 0.0;
            reflectedL += tap.left * x;
            reflectedR += tap.right * x;
        }
        earlyWrite_ = (earlyWrite_ + 1) & (kMaxEarly - 1);
        earlyL_ = reflectedL + earlyPole_ * (earlyL_ - reflectedL);
        earlyR_ = reflectedR + earlyPole_ * (earlyR_ - reflectedR);
        if (math::Abs(earlyL_) < kSettled)
            earlyL_ = 0.0;
        if (math::Abs(earlyR_) < kSettled)
            earlyR_ = 0.0;

        late_ = input + latePole_ * (late_ - input);
        if (math::Abs(late_) < kSettled)
            late_ = 0.0;
        input = late_;
        const double dGain = config_.diffuserGain;
        for (Diffuser& d : diffusers_)
        {
            const int read = (diffuserWrite_ - d.length) & (kMaxDiffuser - 1);
            const double delayed = (d.length <= samplesWritten_)
                ? static_cast<double>(d.buffer[static_cast<std::size_t>(read)])
                : 0.0;
            const double v = input + dGain * delayed;
            d.buffer[static_cast<std::size_t>(diffuserWrite_)] = Settled(v);
            input = delayed - dGain * v;
        }
        const int diffuserWritten = diffuserWrite_;
        diffuserWrite_ = (diffuserWrite_ + 1) & (kMaxDiffuser - 1);

        const double feedback = (2.0 / static_cast<double>(kLines)) * sum;
        const double scaledIn = input * 0.7071067811865476;
        double sideField = 0.0;
        for (int i = 0; i < kLines; ++i)
        {
            const std::size_t idx = static_cast<std::size_t>(i);
            lineBuffer_[idx][static_cast<std::size_t>(lineWrite_)] =
                Settled(out[idx] - feedback + kInputSign[idx] * scaledIn);
            sideField += kSideSign[idx] * out[idx];
        }
        lineWrite_ = (lineWrite_ + 1) & (kMaxLine - 1);
        if (samplesWritten_ < kMaxLine)
            ++samplesWritten_;

        const double mid = 0.5 * lateMid_ * sum;
        const double side = 0.5 * lateSide_ * sideField;
        double lateLeft = mid + side;
        double lateRight = mid - side;
        if (config_.earCoherenceHz > 0.0)
            lateRight += coherenceFilter_.Low(lateLeft - lateRight);

        roomLeft = earlyL_ + lateLeft;
        roomRight = earlyR_ + lateRight;

        if (left != 0.0 || right != 0.0 || scaledIn != 0.0 || late_ != 0.0
            || earlyL_ != 0.0 || earlyR_ != 0.0)
        {
            quietFor_ = 0;
            return;
        }
        for (int i = 0; i < kLines; ++i)
        {
            if (out[static_cast<std::size_t>(i)] != 0.0)
            {
                quietFor_ = 0;
                return;
            }
        }
        for (const Diffuser& d : diffusers_)
        {
            if (d.buffer[static_cast<std::size_t>(diffuserWritten)] != 0.0f)
            {
                quietFor_ = 0;
                return;
            }
        }
        if (++quietFor_ >= kMaxLine)
        {
            resting_ = true;
            quietFor_ = 0;
            lineLow_.fill(0.0);
            for (auto& ap : absorptionPairs_)
                ap.Reset();
            coherenceFilter_.Reset();
            earlyL_ = 0.0;
            earlyR_ = 0.0;
            late_ = 0.0;
        }
    }

    void Process(float left, float right, float& roomLeft, float& roomRight) noexcept
    {
        double l = 0.0, r = 0.0;
        Process(static_cast<double>(left), static_cast<double>(right), l, r);
        roomLeft = math::NarrowAbove(l, 1.0e-20f);
        roomRight = math::NarrowAbove(r, 1.0e-20f);
    }

private:
    static constexpr double kSettled = 1.1754943508222875e-38; // FLT_MIN

    static float Settled(double x) noexcept
    {
        return math::Abs(x) < kSettled ? 0.0f : static_cast<float>(x);
    }

    void ApplyDecayCoefficients() noexcept
    {
        const double rt60 = math::Max(0.05, config_.rt60);
        const double trebleShare = math::Clamp(config_.trebleShare, 0.05, 1.0);
        for (int i = 0; i < kLines; ++i)
        {
            const std::size_t idx = static_cast<std::size_t>(i);
            const double seconds = lineLength_[idx] / rate_;
            const double low = math::Pow(10.0, -3.0 * seconds / rt60);
            const double high = math::Pow(10.0, -3.0 * seconds / (rt60 * trebleShare));
            linePole_[idx] = (low - high) / (low + high);
            lineGain_[idx] = low * (1.0 - linePole_[idx]);
        }
        if (config_.useMultiAnchor)
        {
            for (int p = 0; p < kLines / 2; ++p)
            {
                const double secA = lineLength_[static_cast<std::size_t>(2 * p)] / rate_;
                const double secB = lineLength_[static_cast<std::size_t>(2 * p + 1)] / rate_;
                absorptionPairs_[static_cast<std::size_t>(p)].Design(
                    secA, secB, config_.anchorRt60.data());
            }
        }
    }

    void TurnDrift() noexcept
    {
        for (int i = 0; i < kLines; ++i)
        {
            const std::size_t idx = static_cast<std::size_t>(i);
            const double c = driftCos_[idx] * turnCos_[idx] - driftSin_[idx] * turnSin_[idx];
            const double s = driftSin_[idx] * turnCos_[idx] + driftCos_[idx] * turnSin_[idx];
            const double norm = 1.5 - 0.5 * (c * c + s * s);
            driftCos_[idx] = c * norm;
            driftSin_[idx] = s * norm;
        }
    }

    void Wake() noexcept
    {
        lineWrite_ = static_cast<int>((static_cast<long long>(lineWrite_) + skipped_) & (kMaxLine - 1));
        diffuserWrite_ = static_cast<int>((static_cast<long long>(diffuserWrite_) + skipped_) & (kMaxDiffuser - 1));
        earlyWrite_ = static_cast<int>((static_cast<long long>(earlyWrite_) + skipped_) & (kMaxEarly - 1));
        resting_ = false;
        skipped_ = 0;
    }

    void TakeWidthTargets() noexcept
    {
        for (Tap& tap : early_)
        {
            tap.left = tap.leftTarget;
            tap.right = tap.rightTarget;
        }
        lateMid_ = lateMidTarget_;
        lateSide_ = lateSideTarget_;
        widthRemaining_ = 0;
    }

    struct Diffuser
    {
        std::array<float, kMaxDiffuser> buffer {};
        int length = 1;
    };

    struct Tap
    {
        int length = 1;
        double left = 0.0, right = 0.0;
        double leftTarget = 0.0, rightTarget = 0.0;
    };

    DiffuseRoomConfig config_ {};
    double rate_ = 48000.0;

    std::array<std::array<float, kMaxLine>, kLines> lineBuffer_ {};
    std::array<double, kLines> lineLength_ {};
    std::array<double, kLines> lineGain_ {};
    std::array<double, kLines> linePole_ {};
    std::array<double, kLines> lineLow_ {};
    std::array<double, kLines> driftCos_ {};
    std::array<double, kLines> driftSin_ {};
    std::array<double, kLines> turnCos_ {};
    std::array<double, kLines> turnSin_ {};
    std::array<AbsorptionPair<4, 1>, kLines / 2> absorptionPairs_ {};
    CayleyScatter<kLines / 2> scatter_ {};
    filters::OnePole coherenceFilter_ {};

    int lineWrite_ = 0;
    double drift_ = 0.0;
    std::array<Diffuser, kDiffusers> diffusers_ {};
    int diffuserWrite_ = 0;
    std::array<Tap, kEarlyCount> early_ {};
    std::array<float, kMaxEarly> earlyBuffer_ {};
    int earlyWrite_ = 0;
    double earlyPole_ = 0.0, earlyL_ = 0.0, earlyR_ = 0.0;
    double latePole_ = 0.0, late_ = 0.0;
    double width_ = 0.6, widthSmoothing_ = 0.0;
    bool widthTargetsReady_ = false;
    int widthSettleSamples_ = 0, widthRemaining_ = 0;
    double lateMid_ = 0.0, lateSide_ = 0.0, lateMidTarget_ = 0.0, lateSideTarget_ = 0.0;
    int samplesWritten_ = 0;
    bool resting_ = true;
    int quietFor_ = 0;
    long long skipped_ = 0;
};

} // namespace protocodus::dsp::reverbs
