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

#include "ProtocodusDSP/Filters/ComplementaryLattice.h"
#include "ProtocodusDSP/Filters/OnePole.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/RandomBits.h"
#include "ProtocodusDSP/Math/Simd.h"
#include "ProtocodusDSP/Oscillators/Quadrature.h"
#include "ProtocodusDSP/Reverbs/ParaunitaryScatter.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#if defined(__GNUC__) || defined(__clang__)
#define PROTOCODUSDSP_ROOM_FORCE_INLINE __attribute__((always_inline)) inline
#define PROTOCODUSDSP_ROOM_NOINLINE __attribute__((noinline))
#define PROTOCODUSDSP_ROOM_LIKELY(x) __builtin_expect(!!(x), 1)
#define PROTOCODUSDSP_ROOM_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define PROTOCODUSDSP_ROOM_FORCE_INLINE inline
#define PROTOCODUSDSP_ROOM_NOINLINE
#define PROTOCODUSDSP_ROOM_LIKELY(x) (x)
#define PROTOCODUSDSP_ROOM_UNLIKELY(x) (x)
#endif

namespace protocodus::dsp::reverbs {

// Lossless 2x2 Cayley/half-angle scattering rotation pairs for FDN lines:
//   t = halfAngle, c = (1 - t^2)/(1 + t^2), s = 2*t/(1 + t^2) => c^2 + s^2 = 1.
// The clock and segment durations stay in double precision even for a
// float feedback network. Coefficient controls both the angle calculation
// and the multiply-adds in Apply. Existing users default to double.
template <std::size_t Pairs, class Coefficient = double>
class CayleyScatter
{
    static_assert(Pairs >= 1, "CayleyScatter requires Pairs >= 1");
    static_assert(std::is_same_v<Coefficient, float> || std::is_same_v<Coefficient, double>,
                  "CayleyScatter requires float or double");

public:
    constexpr CayleyScatter() noexcept
    {
        for (std::size_t i = 0; i < Pairs; ++i)
        {
            duration_[i] = inverseDuration_[i] = 1.0;
            random_[i] = 1u;
        }
    }

    struct Rotation
    {
        Coefficient cosine = 1;
        Coefficient sine = 0;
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
        maxHalfAngle_ = static_cast<Coefficient>(math::Clamp(maxHalfAngle, 0.0, 0.5));
        minSeconds_ = math::Max(0.1, minSeconds);
        maxSeconds_ = math::Max(minSeconds_, maxSeconds);
        Reset();
    }

    void Reset() noexcept
    {
        for (std::size_t i = 0; i < Pairs; ++i)
        {
            elapsed_[i] = 0.0;
            to_[i] = 0;
            auto& word = random_[i];
            word = math::Mix32(seed_ + 0x9e3779b9u * static_cast<std::uint32_t>(i + 1));
            if (word == 0)
                word = 0x6d2b79f5u;
            NextSegment(i);
        }
    }

    Coefficients Next() noexcept
    {
        Coefficients result {};
        // Advance wraps before the next read. Every segment is at least
        // 0.1 s, far longer than the largest step (1/8000 s), so phases
        // stay in [0, 1]. Convert them together before computing rotations.
        std::array<Coefficient, Pairs> phases;
        for (std::size_t i = 0; i < Pairs; ++i)
            phases[i] = static_cast<Coefficient>(elapsed_[i] * inverseDuration_[i]);
        for (std::size_t i = 0; i < Pairs; ++i)
        {
            const auto phase = phases[i];
            const Coefficient smooth = phase * phase * (3 - 2 * phase);
            const Coefficient halfAngle = from_[i] + smooth * (to_[i] - from_[i]);
            const Coefficient sq = halfAngle * halfAngle;
            const Coefficient inv = 1 / (1 + sq);
            result[i] = { 1 - 2 * sq * inv, 2 * halfAngle * inv };
        }
        Advance();
        return result;
    }

    void Advance() noexcept
    {
        for (std::size_t i = 0; i < Pairs; ++i)
        {
            elapsed_[i] += stepSeconds_;
            if (PROTOCODUSDSP_ROOM_UNLIKELY(elapsed_[i] >= duration_[i]))
            {
                elapsed_[i] -= duration_[i];
                NextSegment(i);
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
            const auto a = static_cast<Coefficient>(values[i0]);
            const auto b = static_cast<Coefficient>(values[i1]);
            values[i0] = static_cast<Sample>(r.cosine * a - r.sine * b);
            values[i1] = static_cast<Sample>(r.sine * a + r.cosine * b);
        }
    }

private:
    static Coefficient Uniform(std::uint32_t& word) noexcept
    {
        word = math::XorShift32(word);
        return static_cast<Coefficient>(word >> 8) * 0x1.0p-24f;
    }

    void NextSegment(std::size_t i) noexcept
    {
        auto& word = random_[i];
        from_[i] = to_[i];
        to_[i] = (2 * Uniform(word) - 1) * maxHalfAngle_;
        duration_[i] = minSeconds_ + (maxSeconds_ - minSeconds_) * Uniform(word);
        inverseDuration_[i] = 1.0 / duration_[i];
    }

    // Keep the clocks and angle endpoints contiguous for all pairs.
    // Random words change only when the corresponding segment ends.
    std::array<double, Pairs> elapsed_ {};
    std::array<double, Pairs> duration_ {};
    std::array<double, Pairs> inverseDuration_ {};
    std::array<Coefficient, Pairs> from_ {};
    std::array<Coefficient, Pairs> to_ {};
    double stepSeconds_ = 1.0 / 48000.0;
    double minSeconds_ = 2.5;
    double maxSeconds_ = 6.5;
    std::array<std::uint32_t, Pairs> random_ {};
    Coefficient maxHalfAngle_ = static_cast<Coefficient>(0.015);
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
        DesignFixedImpl<Anchors, false>(lineSeconds, rt60PerAnchor);
    }

    // Variant of DesignFixed that additionally relaxes unblocked non-reference
    // intervals back toward the requested anchor targets (used by Remit).
    template <int Anchors>
    void DesignBoundFixed(double lineSeconds, const double* rt60PerAnchor) noexcept
    {
        static_assert(Anchors >= 2 && Anchors <= kMaxAnchors, "Anchors must be in [2, 4]");
        DesignFixedImpl<Anchors, true>(lineSeconds, rt60PerAnchor);
    }

private:
    template <int Anchors, bool RelaxUnblocked>
    void DesignFixedImpl(double lineSeconds, const double* rt60PerAnchor) noexcept
    {
        double decades[kMaxAnchors] {};
        for (int k = 0; k < Anchors; ++k)
        {
            const double r = rt60PerAnchor[k] >= 1.0e-4 ? rt60PerAnchor[k] : 1.0e-4;
            decades[k] = -3.0 * lineSeconds / r;
        }
        if (SolveFixed<Anchors, false>(decades, true))
            return;

        // Where a request asks for a steeper tilt between two anchors than the
        // shelves can hold without ringing in between, keep the midband exact
        // and find the steepest slope that fits.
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
        if constexpr (RelaxUnblocked)
        {
            // Try relaxing individual non-reference intervals back toward requested
            // slopes without increasing downstream steepness beyond `fits`.
            if constexpr (Anchors >= 3)
            {
                if (held[0] != decades[0])
                {
                    double cand[kMaxAnchors];
                    for (int k = 0; k < Anchors; ++k)
                        cand[k] = held[k];
                    cand[0] = decades[0];
                    if (SolveFixed<Anchors, true>(cand, false, &trialGain, trialShelf))
                    {
                        held[0] = cand[0];
                        bestGain = trialGain;
                        for (int j = 0; j < Anchors - 1; ++j)
                            bestShelf[j] = trialShelf[j];
                        haveBest = true;
                    }
                }
            }
            if constexpr (Anchors >= 4)
            {
                if ((held[2] - held[1]) != (decades[2] - decades[1]))
                {
                    double cand[kMaxAnchors];
                    const double shift = (decades[2] - decades[1]) - (held[2] - held[1]);
                    cand[0] = held[0];
                    cand[1] = held[1];
                    cand[2] = decades[2];
                    cand[3] = held[3] + shift;
                    if (SolveFixed<Anchors, true>(cand, false, &trialGain, trialShelf))
                    {
                        held[2] = cand[2];
                        held[3] = cand[3];
                        bestGain = trialGain;
                        for (int j = 0; j < Anchors - 1; ++j)
                            bestShelf[j] = trialShelf[j];
                        haveBest = true;
                    }
                }
            }
        }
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

public:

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

// Runs two multi-anchor AbsorptionFilter lanes concurrently in Double2 (alignof <= 8)
// with dual-bank crossfading, per-shelf flat bypass, and 2/4-pair interleaved blocks.
template <int Anchors, int Order>
class AbsorptionPair
{
    static_assert(Anchors >= 2 && Anchors <= AbsorptionFilter::kMaxAnchors && (Order == 1 || Order == 2),
                  "AbsorptionPair supports 2..4 anchors and order 1 or 2");

public:
    static constexpr int kShelves = Anchors - 1;

    struct FirstOrderPair
    {
        math::Double2 b0 = math::Double2::Splat(1.0);
        math::Double2 b1 = math::Double2::Splat(0.0);
        math::Double2 a1 = math::Double2::Splat(0.0);
        math::Double2 s = math::Double2::Splat(0.0);

        PROTOCODUSDSP_ROOM_FORCE_INLINE math::Double2 Process(math::Double2 x) noexcept
        {
            const math::Double2 y = math::MulAdd(s, b0, x);
            s = math::FlushDenormal(math::MulSub(b1 * x, a1, y));
            return y;
        }

        PROTOCODUSDSP_ROOM_FORCE_INLINE void Flush(double threshold = 1.0e-100) noexcept
        {
            s = math::FlushTiny(s, threshold);
        }
    };

    struct SecondOrderPair
    {
        math::Double2 b0 = math::Double2::Splat(1.0);
        math::Double2 b1 = math::Double2::Splat(0.0);
        math::Double2 b2 = math::Double2::Splat(0.0);
        math::Double2 a1 = math::Double2::Splat(0.0);
        math::Double2 a2 = math::Double2::Splat(0.0);
        math::Double2 s1 = math::Double2::Splat(0.0);
        math::Double2 s2 = math::Double2::Splat(0.0);

        PROTOCODUSDSP_ROOM_FORCE_INLINE math::Double2 Process(math::Double2 x) noexcept
        {
            const math::Double2 y = math::MulAdd(s1, b0, x);
            s1 = math::FlushDenormal(
                math::MulSub(math::MulAdd(s2, b1, x), a1, y));
            s2 = math::FlushDenormal(math::MulSub(b2 * x, a2, y));
            return y;
        }

        PROTOCODUSDSP_ROOM_FORCE_INLINE void Flush(double threshold = 1.0e-100) noexcept
        {
            s1 = math::FlushTiny(s1, threshold);
            s2 = math::FlushTiny(s2, threshold);
        }
    };

    using SectionPair = typename std::conditional<Order == 1, FirstOrderPair, SecondOrderPair>::type;

    struct Coeffs
    {
        math::Double2 gain = math::Double2::Splat(1.0);
        math::Double2 b0[kShelves] {};
        math::Double2 b1[kShelves] {};
        math::Double2 b2[kShelves] {};
        math::Double2 a1[kShelves] {};
        math::Double2 a2[kShelves] {};
        bool shelfFlat[kShelves] {};
        bool isFlat = false;
    };

    void Prepare(double rate, const double* anchorsHz, const double* cornersHz = nullptr) noexcept
    {
        lane_[0].Prepare(rate, anchorsHz, Anchors, Order, cornersHz);
        lane_[1].Prepare(rate, anchorsHz, Anchors, Order, cornersHz);
        to_ = 0;
        unchanged_ = true;
        const Coeffs c = Packed();
        Load(set_[0], c);
        Load(set_[1], c);
        Reset();
    }

    void Reset() noexcept
    {
        for (Set& set : set_)
        {
            for (SectionPair& s : set.shelf)
                ResetSection(s);
        }
        unchanged_ = true;
    }

    void Flush(double threshold = 1.0e-100) noexcept
    {
        for (Set& set : set_)
        {
            for (int j = 0; j < kShelves; ++j)
                set.shelf[j].Flush(threshold);
        }
    }

    // Computes packed coefficients without mutating active filter banks, for
    // use with Take() crossfading.
    Coeffs DesignCoeffs(double secondsA, double secondsB, const double* rt60PerAnchor) noexcept
    {
        lane_[0].template DesignFixed<Anchors>(secondsA, rt60PerAnchor);
        lane_[1].template DesignFixed<Anchors>(secondsB, rt60PerAnchor);
        return Packed();
    }

    // Ceiling-relaxed variant of DesignCoeffs() using DesignBoundFixed().
    Coeffs DesignBoundCoeffs(double secondsA, double secondsB, const double* rt60PerAnchor) noexcept
    {
        lane_[0].template DesignBoundFixed<Anchors>(secondsA, rt60PerAnchor);
        lane_[1].template DesignBoundFixed<Anchors>(secondsB, rt60PerAnchor);
        return Packed();
    }

    // Designs and immediately applies coefficients to the active bank.
    Coeffs Design(double secondsA, double secondsB, const double* rt60PerAnchor) noexcept
    {
        const Coeffs c = DesignCoeffs(secondsA, secondsB, rt60PerAnchor);
        unchanged_ = true;
        Load(set_[to_], c);
        return c;
    }

    // Crossfades two independent filter banks on change so steep 1st/2nd-order
    // shelving transitions never overshoot or produce zipper discontinuities.
    // Callers must only pass started = true when no fade is currently in flight
    // (w >= 1.0 or unchanged_).
    void Take(const Coeffs& c, bool started, bool fading) noexcept
    {
        if (started)
        {
            if (CoeffsEqual(set_[to_], c))
            {
                unchanged_ = true;
                return;
            }
            unchanged_ = false;
            const int from = to_;
            to_ ^= 1;
            set_[to_] = set_[from];
            Load(set_[to_], c);
        }
        else if (!fading)
        {
            unchanged_ = true;
            Load(set_[to_], c);
        }
    }

    PROTOCODUSDSP_ROOM_FORCE_INLINE math::Double2 Process(math::Double2 x) noexcept
    {
        return ProcessSettled(x);
    }

    PROTOCODUSDSP_ROOM_FORCE_INLINE math::Double2 Process(math::Double2 x, double w) noexcept
    {
        return (w >= 1.0 || unchanged_) ? ProcessSettled(x) : ProcessFading(x, w);
    }

    PROTOCODUSDSP_ROOM_FORCE_INLINE math::Double2 ProcessSettled(math::Double2 x) noexcept
    {
        return Run(set_[to_], x);
    }

    PROTOCODUSDSP_ROOM_FORCE_INLINE math::Double2 ProcessFading(math::Double2 x, double w) noexcept
    {
        if (PROTOCODUSDSP_ROOM_LIKELY(unchanged_ || w >= 1.0))
            return ProcessSettled(x);
        const math::Double2 y = Run(set_[to_], x);
        return Blend(Run(set_[to_ ^ 1], x), y, w);
    }

    static PROTOCODUSDSP_ROOM_FORCE_INLINE void ProcessFourSettled(AbsorptionPair (&ap)[4],
                                                                   math::Double2& x0,
                                                                   math::Double2& x1,
                                                                   math::Double2& x2,
                                                                   math::Double2& x3) noexcept
    {
        Set& s0 = ap[0].set_[ap[0].to_];
        Set& s1 = ap[1].set_[ap[1].to_];
        Set& s2 = ap[2].set_[ap[2].to_];
        Set& s3 = ap[3].set_[ap[3].to_];
        x0 = s0.gain * x0;
        x1 = s1.gain * x1;
        x2 = s2.gain * x2;
        x3 = s3.gain * x3;
        if (PROTOCODUSDSP_ROOM_UNLIKELY(s0.isFlat && s1.isFlat && s2.isFlat && s3.isFlat))
            return;
#if defined(__clang__)
#pragma unroll
#endif
        for (int j = 0; j < kShelves; ++j)
        {
            if (PROTOCODUSDSP_ROOM_LIKELY(!s0.shelfFlat[j]))
                x0 = s0.shelf[j].Process(x0);
            if (PROTOCODUSDSP_ROOM_LIKELY(!s1.shelfFlat[j]))
                x1 = s1.shelf[j].Process(x1);
            if (PROTOCODUSDSP_ROOM_LIKELY(!s2.shelfFlat[j]))
                x2 = s2.shelf[j].Process(x2);
            if (PROTOCODUSDSP_ROOM_LIKELY(!s3.shelfFlat[j]))
                x3 = s3.shelf[j].Process(x3);
        }
    }

    PROTOCODUSDSP_ROOM_NOINLINE void ProcessBlockSettled(math::Double2* buf, int count) noexcept
    {
        RunSetBlock(set_[to_], buf, count);
    }

    static PROTOCODUSDSP_ROOM_NOINLINE void ProcessTwoBlockSettled(AbsorptionPair& a,
                                                                   AbsorptionPair& b,
                                                                   math::Double2* bufA,
                                                                   math::Double2* bufB,
                                                                   int count) noexcept
    {
        RunTwoSetBlock(a.set_[a.to_], b.set_[b.to_], bufA, bufB, count);
    }

    static PROTOCODUSDSP_ROOM_NOINLINE void ProcessFourBlockSettled(AbsorptionPair& a,
                                                                    AbsorptionPair& b,
                                                                    AbsorptionPair& c,
                                                                    AbsorptionPair& d,
                                                                    math::Double2* bufA,
                                                                    math::Double2* bufB,
                                                                    math::Double2* bufC,
                                                                    math::Double2* bufD,
                                                                    int count) noexcept
    {
        RunFourSetBlock(a.set_[a.to_], b.set_[b.to_], c.set_[c.to_], d.set_[d.to_],
                        bufA, bufB, bufC, bufD, count);
    }

    static PROTOCODUSDSP_ROOM_NOINLINE void ProcessTwoBlockFading(AbsorptionPair& a,
                                                                  AbsorptionPair& b,
                                                                  math::Double2* bufA,
                                                                  math::Double2* bufB,
                                                                  const double* fadeW,
                                                                  int count) noexcept
    {
        if (PROTOCODUSDSP_ROOM_LIKELY(a.unchanged_ && b.unchanged_))
        {
            RunTwoSetBlock(a.set_[a.to_], b.set_[b.to_], bufA, bufB, count);
            return;
        }
        constexpr int kMaxFadeChunk = 64;
        math::Double2 tmpA[kMaxFadeChunk];
        math::Double2 tmpB[kMaxFadeChunk];
        if (!a.unchanged_ && !b.unchanged_)
        {
            for (int off = 0; off < count; off += kMaxFadeChunk)
            {
                const int n = (count - off) < kMaxFadeChunk ? (count - off) : kMaxFadeChunk;
                for (int i = 0; i < n; ++i)
                {
                    tmpA[i] = bufA[off + i];
                    tmpB[i] = bufB[off + i];
                }
                RunTwoSetBlock(a.set_[a.to_ ^ 1], b.set_[b.to_ ^ 1], tmpA, tmpB, n);
                RunTwoSetBlock(a.set_[a.to_], b.set_[b.to_], bufA + off, bufB + off, n);
                for (int i = 0; i < n; ++i)
                {
                    const double w = fadeW[off + i];
                    bufA[off + i] = Blend(tmpA[i], bufA[off + i], w);
                    bufB[off + i] = Blend(tmpB[i], bufB[off + i], w);
                }
            }
            return;
        }
        auto processOne = [&](AbsorptionPair& ap, math::Double2* buf, math::Double2* tmp) noexcept {
            if (ap.unchanged_)
            {
                RunSetBlock(ap.set_[ap.to_], buf, count);
                return;
            }
            for (int off = 0; off < count; off += kMaxFadeChunk)
            {
                const int n = (count - off) < kMaxFadeChunk ? (count - off) : kMaxFadeChunk;
                for (int i = 0; i < n; ++i)
                    tmp[i] = buf[off + i];
                RunSetBlock(ap.set_[ap.to_ ^ 1], tmp, n);
                RunSetBlock(ap.set_[ap.to_], buf + off, n);
                for (int i = 0; i < n; ++i)
                    buf[off + i] = Blend(tmp[i], buf[off + i], fadeW[off + i]);
            }
        };
        processOne(a, bufA, tmpA);
        processOne(b, bufB, tmpB);
    }

    static PROTOCODUSDSP_ROOM_NOINLINE void ProcessFourBlockFading(AbsorptionPair& a,
                                                                   AbsorptionPair& b,
                                                                   AbsorptionPair& c,
                                                                   AbsorptionPair& d,
                                                                   math::Double2* bufA,
                                                                   math::Double2* bufB,
                                                                   math::Double2* bufC,
                                                                   math::Double2* bufD,
                                                                   const double* fadeW,
                                                                   int count) noexcept
    {
        if (PROTOCODUSDSP_ROOM_LIKELY(a.unchanged_ && b.unchanged_ && c.unchanged_ && d.unchanged_))
        {
            RunFourSetBlock(a.set_[a.to_], b.set_[b.to_], c.set_[c.to_], d.set_[d.to_],
                            bufA, bufB, bufC, bufD, count);
            return;
        }
        constexpr int kMaxFadeChunk = 64;
        if (!a.unchanged_ && !b.unchanged_ && !c.unchanged_ && !d.unchanged_)
        {
            math::Double2 tmpA[kMaxFadeChunk];
            math::Double2 tmpB[kMaxFadeChunk];
            math::Double2 tmpC[kMaxFadeChunk];
            math::Double2 tmpD[kMaxFadeChunk];
            for (int off = 0; off < count; off += kMaxFadeChunk)
            {
                const int n = (count - off) < kMaxFadeChunk ? (count - off) : kMaxFadeChunk;
                for (int i = 0; i < n; ++i)
                {
                    tmpA[i] = bufA[off + i];
                    tmpB[i] = bufB[off + i];
                    tmpC[i] = bufC[off + i];
                    tmpD[i] = bufD[off + i];
                }
                RunFourSetBlock(a.set_[a.to_ ^ 1], b.set_[b.to_ ^ 1], c.set_[c.to_ ^ 1], d.set_[d.to_ ^ 1],
                                tmpA, tmpB, tmpC, tmpD, n);
                RunFourSetBlock(a.set_[a.to_], b.set_[b.to_], c.set_[c.to_], d.set_[d.to_],
                                bufA + off, bufB + off, bufC + off, bufD + off, n);
                for (int i = 0; i < n; ++i)
                {
                    const double w = fadeW[off + i];
                    bufA[off + i] = Blend(tmpA[i], bufA[off + i], w);
                    bufB[off + i] = Blend(tmpB[i], bufB[off + i], w);
                    bufC[off + i] = Blend(tmpC[i], bufC[off + i], w);
                    bufD[off + i] = Blend(tmpD[i], bufD[off + i], w);
                }
            }
            return;
        }
        ProcessTwoBlockFading(a, b, bufA, bufB, fadeW, count);
        ProcessTwoBlockFading(c, d, bufC, bufD, fadeW, count);
    }

private:
    struct Set
    {
        math::Double2 gain = math::Double2::Splat(1.0);
        bool shelfFlat[kShelves] {};
        bool isFlat = false;
        SectionPair shelf[kShelves] {};
    };

    static void ResetSection(FirstOrderPair& f) noexcept { f.s = math::Double2::Splat(0.0); }
    static void ResetSection(SecondOrderPair& s) noexcept
    {
        s.s1 = math::Double2::Splat(0.0);
        s.s2 = math::Double2::Splat(0.0);
    }

    static PROTOCODUSDSP_ROOM_FORCE_INLINE math::Double2 Blend(math::Double2 a, math::Double2 b, double w) noexcept
    {
        return w >= 1.0 ? b : a + math::Double2::Splat(w) * (b - a);
    }

    static PROTOCODUSDSP_ROOM_FORCE_INLINE math::Double2 Run(Set& set, math::Double2 x) noexcept
    {
        math::Double2 y = set.gain * x;
        if (PROTOCODUSDSP_ROOM_UNLIKELY(set.isFlat))
            return y;
#if defined(__clang__)
#pragma unroll
#endif
        for (int j = 0; j < kShelves; ++j)
        {
            if (PROTOCODUSDSP_ROOM_UNLIKELY(set.shelfFlat[j]))
                continue;
            y = set.shelf[j].Process(y);
        }
        return y;
    }

    static bool AnyShelfFlat(const Set& sa, const Set& sb, const Set& sc, const Set& sd) noexcept
    {
        if (sa.isFlat || sb.isFlat || sc.isFlat || sd.isFlat)
            return true;
        for (int j = 0; j < kShelves; ++j)
        {
            if (sa.shelfFlat[j] || sb.shelfFlat[j] || sc.shelfFlat[j] || sd.shelfFlat[j])
                return true;
        }
        return false;
    }

    static PROTOCODUSDSP_ROOM_NOINLINE void RunSetBlock(Set& s, math::Double2* buf, int count) noexcept
    {
        const math::Double2 gain = s.gain;
        if (PROTOCODUSDSP_ROOM_UNLIKELY(s.isFlat))
        {
            for (int i = 0; i < count; ++i)
                buf[i] = gain * buf[i];
            return;
        }
        bool appliedGain = false;
        for (int j = 0; j < kShelves; ++j)
        {
            if (PROTOCODUSDSP_ROOM_UNLIKELY(s.shelfFlat[j]))
                continue;
            const math::Double2 g = appliedGain ? math::Double2::Splat(1.0) : gain;
            appliedGain = true;
            RunSingleShelf(s.shelf[j], g, buf, count);
            s.shelf[j].Flush(1.0e-100);
        }
    }

    static PROTOCODUSDSP_ROOM_NOINLINE void RunTwoSetBlock(Set& sa, Set& sb,
                                                           math::Double2* bufA, math::Double2* bufB,
                                                           int count) noexcept
    {
        const math::Double2 gainA = sa.gain;
        const math::Double2 gainB = sb.gain;
        if (PROTOCODUSDSP_ROOM_UNLIKELY(sa.isFlat && sb.isFlat))
        {
            for (int i = 0; i < count; ++i)
            {
                bufA[i] = gainA * bufA[i];
                bufB[i] = gainB * bufB[i];
            }
            return;
        }
        if (PROTOCODUSDSP_ROOM_UNLIKELY(sa.isFlat != sb.isFlat))
        {
            RunSetBlock(sa, bufA, count);
            RunSetBlock(sb, bufB, count);
            return;
        }
        bool appliedA = false;
        bool appliedB = false;
        for (int j = 0; j < kShelves; ++j)
        {
            const bool flatA = sa.shelfFlat[j];
            const bool flatB = sb.shelfFlat[j];
            if (PROTOCODUSDSP_ROOM_UNLIKELY(flatA && flatB))
                continue;
            const math::Double2 gA = (flatA || appliedA) ? math::Double2::Splat(1.0) : gainA;
            const math::Double2 gB = (flatB || appliedB) ? math::Double2::Splat(1.0) : gainB;
            if (!flatA)
                appliedA = true;
            if (!flatB)
                appliedB = true;
            if (PROTOCODUSDSP_ROOM_UNLIKELY(flatA))
            {
                RunSingleShelf(sb.shelf[j], gB, bufB, count);
                continue;
            }
            if (PROTOCODUSDSP_ROOM_UNLIKELY(flatB))
            {
                RunSingleShelf(sa.shelf[j], gA, bufA, count);
                continue;
            }
            if constexpr (Order == 1)
            {
                FirstOrderPair& fa = sa.shelf[j];
                FirstOrderPair& fb = sb.shelf[j];
                const math::Double2 b0a = fa.b0 * gA, b1a = fa.b1 * gA, a1a = fa.a1;
                const math::Double2 b0b = fb.b0 * gB, b1b = fb.b1 * gB, a1b = fb.a1;
                math::Double2 sta = fa.s, stb = fb.s;
                for (int i = 0; i < count; ++i)
                {
                    const math::Double2 xa = bufA[i], xb = bufB[i];
                    const math::Double2 ya = math::MulAdd(sta, b0a, xa);
                    const math::Double2 yb = math::MulAdd(stb, b0b, xb);
                    sta = math::MulSub(b1a * xa, a1a, ya);
                    stb = math::MulSub(b1b * xb, a1b, yb);
                    bufA[i] = ya;
                    bufB[i] = yb;
                }
                fa.s = math::FlushTiny(sta, 1.0e-100);
                fb.s = math::FlushTiny(stb, 1.0e-100);
            }
            else
            {
                SecondOrderPair& seca = sa.shelf[j];
                SecondOrderPair& secb = sb.shelf[j];
                const math::Double2 b0a = seca.b0 * gA, b1a = seca.b1 * gA, b2a = seca.b2 * gA;
                const math::Double2 a1a = seca.a1, a2a = seca.a2;
                const math::Double2 b0b = secb.b0 * gB, b1b = secb.b1 * gB, b2b = secb.b2 * gB;
                const math::Double2 a1b = secb.a1, a2b = secb.a2;
                math::Double2 s1a = seca.s1, s2a = seca.s2;
                math::Double2 s1b = secb.s1, s2b = secb.s2;
                for (int i = 0; i < count; ++i)
                {
                    const math::Double2 xa = bufA[i], xb = bufB[i];
                    const math::Double2 ya = math::MulAdd(s1a, b0a, xa);
                    const math::Double2 yb = math::MulAdd(s1b, b0b, xb);
                    s1a = math::MulSub(math::MulAdd(s2a, b1a, xa), a1a, ya);
                    s1b = math::MulSub(math::MulAdd(s2b, b1b, xb), a1b, yb);
                    s2a = math::MulSub(b2a * xa, a2a, ya);
                    s2b = math::MulSub(b2b * xb, a2b, yb);
                    bufA[i] = ya;
                    bufB[i] = yb;
                }
                seca.s1 = math::FlushTiny(s1a, 1.0e-100);
                seca.s2 = math::FlushTiny(s2a, 1.0e-100);
                secb.s1 = math::FlushTiny(s1b, 1.0e-100);
                secb.s2 = math::FlushTiny(s2b, 1.0e-100);
            }
        }
    }

    static PROTOCODUSDSP_ROOM_NOINLINE void RunFourSetBlock(Set& sa, Set& sb, Set& sc, Set& sd,
                                                            math::Double2* bufA, math::Double2* bufB,
                                                            math::Double2* bufC, math::Double2* bufD,
                                                            int count) noexcept
    {
        if (PROTOCODUSDSP_ROOM_UNLIKELY(AnyShelfFlat(sa, sb, sc, sd)))
        {
            RunTwoSetBlock(sa, sb, bufA, bufB, count);
            RunTwoSetBlock(sc, sd, bufC, bufD, count);
            return;
        }
        if constexpr (Order == 2)
        {
            const math::Double2 gainA = sa.gain, gainB = sb.gain, gainC = sc.gain, gainD = sd.gain;
            for (int j = 0; j < kShelves; ++j)
            {
                const math::Double2 gA = j == 0 ? gainA : math::Double2::Splat(1.0);
                const math::Double2 gB = j == 0 ? gainB : math::Double2::Splat(1.0);
                const math::Double2 gC = j == 0 ? gainC : math::Double2::Splat(1.0);
                const math::Double2 gD = j == 0 ? gainD : math::Double2::Splat(1.0);
                SecondOrderPair& seca = sa.shelf[j];
                SecondOrderPair& secb = sb.shelf[j];
                SecondOrderPair& secc = sc.shelf[j];
                SecondOrderPair& secd = sd.shelf[j];
                const math::Double2 b0a = seca.b0 * gA, b1a = seca.b1 * gA, b2a = seca.b2 * gA;
                const math::Double2 a1a = seca.a1, a2a = seca.a2;
                const math::Double2 b0b = secb.b0 * gB, b1b = secb.b1 * gB, b2b = secb.b2 * gB;
                const math::Double2 a1b = secb.a1, a2b = secb.a2;
                const math::Double2 b0c = secc.b0 * gC, b1c = secc.b1 * gC, b2c = secc.b2 * gC;
                const math::Double2 a1c = secc.a1, a2c = secc.a2;
                const math::Double2 b0d = secd.b0 * gD, b1d = secd.b1 * gD, b2d = secd.b2 * gD;
                const math::Double2 a1d = secd.a1, a2d = secd.a2;
                math::Double2 s1a = seca.s1, s2a = seca.s2, s1b = secb.s1, s2b = secb.s2;
                math::Double2 s1c = secc.s1, s2c = secc.s2, s1d = secd.s1, s2d = secd.s2;
                for (int i = 0; i < count; ++i)
                {
                    const math::Double2 xa = bufA[i], xb = bufB[i], xc = bufC[i], xd = bufD[i];
                    const math::Double2 ya = math::MulAdd(s1a, b0a, xa);
                    const math::Double2 yb = math::MulAdd(s1b, b0b, xb);
                    const math::Double2 yc = math::MulAdd(s1c, b0c, xc);
                    const math::Double2 yd = math::MulAdd(s1d, b0d, xd);
                    s1a = math::MulSub(math::MulAdd(s2a, b1a, xa), a1a, ya);
                    s1b = math::MulSub(math::MulAdd(s2b, b1b, xb), a1b, yb);
                    s1c = math::MulSub(math::MulAdd(s2c, b1c, xc), a1c, yc);
                    s1d = math::MulSub(math::MulAdd(s2d, b1d, xd), a1d, yd);
                    s2a = math::MulSub(b2a * xa, a2a, ya);
                    s2b = math::MulSub(b2b * xb, a2b, yb);
                    s2c = math::MulSub(b2c * xc, a2c, yc);
                    s2d = math::MulSub(b2d * xd, a2d, yd);
                    bufA[i] = ya;
                    bufB[i] = yb;
                    bufC[i] = yc;
                    bufD[i] = yd;
                }
                seca.s1 = math::FlushTiny(s1a, 1.0e-100);
                seca.s2 = math::FlushTiny(s2a, 1.0e-100);
                secb.s1 = math::FlushTiny(s1b, 1.0e-100);
                secb.s2 = math::FlushTiny(s2b, 1.0e-100);
                secc.s1 = math::FlushTiny(s1c, 1.0e-100);
                secc.s2 = math::FlushTiny(s2c, 1.0e-100);
                secd.s1 = math::FlushTiny(s1d, 1.0e-100);
                secd.s2 = math::FlushTiny(s2d, 1.0e-100);
            }
            return;
        }
        RunTwoSetBlock(sa, sb, bufA, bufB, count);
        RunTwoSetBlock(sc, sd, bufC, bufD, count);
    }

    static PROTOCODUSDSP_ROOM_FORCE_INLINE void RunSingleShelf(SectionPair& sec, math::Double2 g,
                                                               math::Double2* buf, int count) noexcept
    {
        if constexpr (Order == 1)
        {
            const math::Double2 b0 = sec.b0 * g, b1 = sec.b1 * g, a1 = sec.a1;
            math::Double2 st = sec.s;
            for (int i = 0; i < count; ++i)
            {
                const math::Double2 x = buf[i];
                const math::Double2 y = math::MulAdd(st, b0, x);
                st = math::MulSub(b1 * x, a1, y);
                buf[i] = y;
            }
            sec.s = st;
        }
        else
        {
            const math::Double2 b0 = sec.b0 * g, b1 = sec.b1 * g, b2 = sec.b2 * g;
            const math::Double2 a1 = sec.a1, a2 = sec.a2;
            math::Double2 s1 = sec.s1, s2 = sec.s2;
            for (int i = 0; i < count; ++i)
            {
                const math::Double2 x = buf[i];
                const math::Double2 y = math::MulAdd(s1, b0, x);
                s1 = math::MulSub(math::MulAdd(s2, b1, x), a1, y);
                s2 = math::MulSub(b2 * x, a2, y);
                buf[i] = y;
            }
            sec.s1 = s1;
            sec.s2 = s2;
        }
    }

    static void LoadSection(FirstOrderPair& f, const Coeffs& c, int j) noexcept
    {
        f.b0 = c.b0[j];
        f.b1 = c.b1[j];
        f.a1 = c.a1[j];
    }

    static void LoadSection(SecondOrderPair& s, const Coeffs& c, int j) noexcept
    {
        s.b0 = c.b0[j];
        s.b1 = c.b1[j];
        s.b2 = c.b2[j];
        s.a1 = c.a1[j];
        s.a2 = c.a2[j];
    }

    static void Load(Set& set, const Coeffs& c) noexcept
    {
        set.gain = c.gain;
        set.isFlat = c.isFlat;
        for (int j = 0; j < kShelves; ++j)
        {
            set.shelfFlat[j] = c.shelfFlat[j];
            LoadSection(set.shelf[j], c, j);
            if (c.shelfFlat[j])
                ResetSection(set.shelf[j]);
        }
    }

    static bool PairNear(math::Double2 v, double target) noexcept
    {
        return math::Abs(v[0] - target) < 1.0e-12 && math::Abs(v[1] - target) < 1.0e-12;
    }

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
                c.shelfFlat[j] = PairNear(c.b0[j], 1.0) && PairNear(c.b1[j], 0.0) && PairNear(c.a1[j], 0.0);
                flat = flat && c.shelfFlat[j];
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
                c.shelfFlat[j] = PairNear(c.b0[j], 1.0) && PairNear(c.b1[j], 0.0) && PairNear(c.b2[j], 0.0)
                              && PairNear(c.a1[j], 0.0) && PairNear(c.a2[j], 0.0);
                flat = flat && c.shelfFlat[j];
            }
        }
        c.isFlat = flat;
        return c;
    }

    static bool PairExact(math::Double2 a, math::Double2 b) noexcept
    {
        return a[0] == b[0] && a[1] == b[1];
    }

    static bool CoeffsEqual(const Set& s, const Coeffs& c) noexcept
    {
        if (!PairExact(s.gain, c.gain))
            return false;
        if constexpr (Order == 1)
        {
            for (int j = 0; j < kShelves; ++j)
            {
                const FirstOrderPair& f = s.shelf[j];
                if (!PairExact(f.b0, c.b0[j]) || !PairExact(f.b1, c.b1[j]) || !PairExact(f.a1, c.a1[j]))
                    return false;
            }
        }
        else
        {
            for (int j = 0; j < kShelves; ++j)
            {
                const SecondOrderPair& q = s.shelf[j];
                if (!PairExact(q.b0, c.b0[j]) || !PairExact(q.b1, c.b1[j]) || !PairExact(q.b2, c.b2[j])
                    || !PairExact(q.a1, c.a1[j]) || !PairExact(q.a2, c.a2[j]))
                {
                    return false;
                }
            }
        }
        return true;
    }

    int to_ = 0;
    bool unchanged_ = true;
    Set set_[2] {};
    AbsorptionFilter lane_[2] {};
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
    double diffuserGain = 0.7;   // Acts as on/off switch (> 0 enables fixed 8-stage ComplementaryLattice; 0 disables diffusion); sets allpass feedback when useComplementaryDiffuser == false
    double earCoherenceHz = 0.0; // > 0 enables LF interaural coherence below this corner
    double scatterDepth = 0.0;   // > 0 enables lossless 2x2 Cayley FDN scattering
    bool useMultiAnchor = false;
    std::array<double, 4> anchorHz { 125.0, 500.0, 2000.0, 8000.0 };
    std::array<double, 4> anchorRt60 { 1.03, 0.82, 0.64, 0.45 };
    bool useParaunitaryScatter = true;     // Default-on paraunitary feedback scatter (compensated by MeanDelay())
    bool useComplementaryDiffuser = true;
};

// Parameterized 16-line Householder FDN + golden-angle drift + 4 Schroeder
// diffusers + 5 XY early reflections, with optional multi-anchor RT60 decay,
// ear coherence, and Cayley scatter modulation. Heap-allocate via make_unique.
// Reset() is strictly O(1) via valid-horizon tracking.
// AmpStage also runs at 352.8/384 kHz host rates. Keep the 192 kHz
// footprint for ordinary users and double the time buffers only there.
// The paired default retains the phase trajectory of the capture rooms.
// Scalar order supports devices voiced with the original scalar drift.
template <int Capacity, oscillators::RotationOrder DriftOrder = oscillators::RotationOrder::SeparateProducts>
class DiffuseRoomSized
{
public:
    static_assert(Capacity == 1 || Capacity == 2, "192 or 384 kHz delay storage");
    static constexpr int kLines = 16;
    static constexpr int kMaxLine = 16384 * Capacity; // 85.3 ms at the maximum rate
    static constexpr int kDiffusers = 4;
    static constexpr int kMaxDiffuser = 2048 * Capacity;
    static constexpr int kEarlyCount = 5;
    static constexpr int kMaxEarly = 8192 * Capacity;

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
            ? math::Clamp(sampleRate, 8000.0, 192000.0 * Capacity)
            : 48000.0;
        config_ = config;
        config_.sizeScale = math::IsFinite(config_.sizeScale) ? math::Clamp(config_.sizeScale, 0.25, 2.5) : 1.0;
        config_.diffuserGain = math::IsFinite(config_.diffuserGain) ? math::Clamp(config_.diffuserGain, 0.0, 0.85) : 0.62;
        config_.scatterDepth = math::IsFinite(config_.scatterDepth) ? math::Clamp(config_.scatterDepth, 0.0, 1.0) : 0.35;
        config_.rt60 = math::IsFinite(config_.rt60) ? math::Max(0.05, config_.rt60) : 1.0;
        config_.trebleShare = math::IsFinite(config_.trebleShare) ? math::Clamp(config_.trebleShare, 0.05, 1.0) : 0.5;
        config_.earlyCornerHz = math::IsFinite(config_.earlyCornerHz) ? math::Clamp(config_.earlyCornerHz, 0.0, 0.45 * rate_) : 0.0;
        config_.lateCornerHz = math::IsFinite(config_.lateCornerHz) ? math::Clamp(config_.lateCornerHz, 0.0, 0.45 * rate_) : 0.0;
        config_.earCoherenceHz = (math::IsFinite(config_.earCoherenceHz) && config_.earCoherenceHz > 0.0)
            ? math::Min(config_.earCoherenceHz, 0.45 * rate_) : 0.0;

        drift_ = kDriftSeconds * rate_;
        for (int i = 0; i < kLines; ++i)
        {
            const std::size_t idx = static_cast<std::size_t>(i);
            lineLength_[idx] = math::Clamp(kLineSeconds[idx] * config_.sizeScale * rate_,
                                           math::Max(4.0, drift_ + 1.5),
                                           static_cast<double>(kMaxLine) - drift_ - 2.0);
            const double share = static_cast<double>((i * 7) % kLines) / static_cast<double>(kLines - 1);
            const double step = math::kTwoPi * (kSlowestDrift + share * (kFastestDrift - kSlowestDrift)) / rate_;
            math::SinCos(step, turnSin_[idx], turnCos_[idx]);
        }

        for (int i = 0; i < kDiffusers; ++i)
        {
            const std::size_t idx = static_cast<std::size_t>(i);
            const double rawDiff = math::Clamp(kDiffuserSeconds[idx] * config_.sizeScale * rate_,
                                               1.0, static_cast<double>(kMaxDiffuser - 1));
            diffusers_[idx].length = math::Clamp(math::FloorToInt(rawDiff), 1, kMaxDiffuser - 1);
        }

        for (int i = 0; i < kEarlyCount; ++i)
        {
            const std::size_t idx = static_cast<std::size_t>(i);
            const double rawEarly = math::Clamp(kReflections[idx].seconds * config_.sizeScale * rate_,
                                                1.0, static_cast<double>(kMaxEarly - 1));
            early_[idx].length = math::Clamp(math::FloorToInt(rawEarly), 1, kMaxEarly - 1);
        }

        widthSmoothing_ = 1.0 - math::Exp(-1.0 / (0.02 * rate_));
        widthSettleSamples_ = math::CeilToInt(0.64 * rate_);
        earlyPole_ = math::Exp(-math::kTwoPi * config_.earlyCornerHz / rate_);
        latePole_ = math::Exp(-math::kTwoPi * config_.lateCornerHz / rate_);

        if (config_.earCoherenceHz > 0.0)
            coherenceFilter_.Set(config_.earCoherenceHz, rate_);
        else
            coherenceFilter_.SetStep(0.0);

        scatter_.Configure(rate_, 0x526f6f6du, 0.015 * config_.scatterDepth);

        for (int p = 0; p < kLines / 2; ++p)
            absorptionPairs_[static_cast<std::size_t>(p)].Prepare(rate_, config_.anchorHz.data());

        paraunitaryScatterPrepared_ = paraunitaryScatter_.PrepareColorless(
            scatterStorage_.data(), scatterStorage_.size(), rate_, 3);
        int latticeDelays[8] {};
        const int latticeStages = filters::ComplementaryLattice<8>::GeometricDelays(
            0.00587 * config_.sizeScale * rate_, 0.5, 8, latticeDelays);
        const std::size_t latticeReq = filters::ComplementaryLattice<8>::RequiredSamples(
            latticeDelays, latticeStages);
        complementaryDiffuserPrepared_ = latticeReq <= latticeStorage_.size();
        inputLattice_.SetGeometric(complementaryDiffuserPrepared_ ? (0.00587 * config_.sizeScale * rate_) : 1.0,
                                   0.5, complementaryDiffuserPrepared_ ? 8 : 0);

        ApplyDecayCoefficients();
        SetWidth(config_.width, true);
        Reset();
    }

    void SetDecay(double rt60, double trebleShare) noexcept
    {
        config_.rt60 = math::IsFinite(rt60) ? math::Max(0.05, rt60) : 1.0;
        config_.trebleShare = math::IsFinite(trebleShare) ? math::Clamp(trebleShare, 0.05, 1.0) : 0.5;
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
        paraunitaryScatter_.Reset();
        inputLattice_.Reset();
        TakeWidthTargets();
    }

    void Clear() noexcept { Reset(); }

    void FlushTiny() noexcept
    {
        for (double& low : lineLow_)
            low = math::IsFinite(low) ? math::FlushTiny(low, 1.0e-20) : 0.0;
        for (auto& ap : absorptionPairs_)
            ap.Flush(1.0e-20);
        coherenceFilter_.Flush(1.0e-20);
        earlyL_ = math::IsFinite(earlyL_) ? math::FlushTiny(earlyL_, 1.0e-20) : 0.0;
        earlyR_ = math::IsFinite(earlyR_) ? math::FlushTiny(earlyR_, 1.0e-20) : 0.0;
        late_ = math::IsFinite(late_) ? math::FlushTiny(late_, 1.0e-20) : 0.0;
    }

    bool IsResting() const noexcept { return resting_; }

    void Process(double left, double right, double& roomLeft, double& roomRight) noexcept
    {
        left = math::IsFinite(left) ? math::Clamp(left, -1.0e100, 1.0e100) : 0.0;
        right = math::IsFinite(right) ? math::Clamp(right, -1.0e100, 1.0e100) : 0.0;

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
        if (PROTOCODUSDSP_ROOM_LIKELY(samplesWritten_ >= kMaxLine))
        {
            for (int i = 0; i < kLines; ++i)
            {
                const std::size_t idx = static_cast<std::size_t>(i);
                const auto& buffer = lineBuffer_[idx];
                const double effLen = lineLength_[idx] + drift_ * driftSin_[idx];
                const int whole = static_cast<int>(effLen);
                const double r = effLen - static_cast<double>(whole);
                const double s0 = static_cast<double>(
                    buffer[static_cast<std::size_t>((lineWrite_ - whole) & (kMaxLine - 1))]);
                const double s1 = static_cast<double>(
                    buffer[static_cast<std::size_t>((lineWrite_ - whole - 1) & (kMaxLine - 1))]);
                out[idx] = s0 + r * (s1 - s0);
            }
        }
        else
        {
            for (int i = 0; i < kLines; ++i)
            {
                const std::size_t idx = static_cast<std::size_t>(i);
                const auto& buffer = lineBuffer_[idx];
                const double effLen = math::Clamp(lineLength_[idx] + drift_ * driftSin_[idx],
                                                  1.0, static_cast<double>(kMaxLine - 2));
                const int whole = math::FloorToInt(effLen);
                const double r = effLen - static_cast<double>(whole);
                const double s0 = (whole <= samplesWritten_)
                    ? static_cast<double>(buffer[static_cast<std::size_t>((lineWrite_ - whole) & (kMaxLine - 1))])
                    : 0.0;
                const double s1 = (whole + 1 <= samplesWritten_)
                    ? static_cast<double>(buffer[static_cast<std::size_t>((lineWrite_ - whole - 1) & (kMaxLine - 1))])
                    : 0.0;
                out[idx] = s0 + r * (s1 - s0);
            }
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
            for (int i = 0; i < kLines; i += 2)
            {
                const math::Double2 gain = math::Double2::Load(lineGain_.data() + i);
                const math::Double2 pole = math::Double2::Load(linePole_.data() + i);
                const math::Double2 prev = math::Double2::Load(lineLow_.data() + i);
                const math::Double2 sample = math::Double2::Load(out.data() + i);
                const math::Double2 next = math::FlushTiny(gain * sample + pole * prev, kSettled);
                next.Store(lineLow_.data() + i);
                next.Store(out.data() + i);
            }
        }

        if (config_.scatterDepth > 0.0)
            CayleyScatter<kLines / 2>::Apply(out.data(), kScatterPairs, scatter_.Next());

        math::Double2 sum2 = math::Double2::Splat(0.0);
        for (int i = 0; i < kLines; i += 2)
            sum2 += math::Double2::Load(out.data() + i);
        const double sum = sum2[0] + sum2[1];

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
        earlyL_ = math::IsFinite(earlyL_) ? math::FlushTiny(earlyL_, kSettled) : 0.0;
        earlyR_ = math::IsFinite(earlyR_) ? math::FlushTiny(earlyR_, kSettled) : 0.0;

        const bool useLattice = config_.useComplementaryDiffuser && complementaryDiffuserPrepared_
            && config_.diffuserGain > 0.0;
        const bool useScatter = config_.useParaunitaryScatter && paraunitaryScatterPrepared_;
        late_ = input + latePole_ * (late_ - input);
        late_ = math::IsFinite(late_) ? math::FlushTiny(late_, kSettled) : 0.0;
        input = late_;
        float diffA = 0.0f, diffB = 0.0f;
        int diffuserWritten = 0;
        if (useLattice)
        {
            inputLattice_.ProcessMono(static_cast<float>(input), diffA, diffB, latticeStorage_.data());
        }
        else
        {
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
            diffuserWritten = diffuserWrite_;
            diffuserWrite_ = (diffuserWrite_ + 1) & (kMaxDiffuser - 1);
        }

        double sideField = 0.0;
        if (useScatter)
        {
            float scatterWork[kLines] {};
            for (int i = 0; i < kLines; ++i)
            {
                const std::size_t idx = static_cast<std::size_t>(i);
                scatterWork[idx] = static_cast<float>(out[idx]);
                sideField += kSideSign[idx] * out[idx];
            }
            paraunitaryScatter_.Process(scatterWork, scatterWork);
            for (int i = 0; i < kLines; ++i)
            {
                const std::size_t idx = static_cast<std::size_t>(i);
                double excitation = input;
                if (useLattice)
                {
                    constexpr float kA = 1.15f;
                    constexpr float kB = 0.82310388f;
                    excitation = static_cast<double>(kA * diffA + ((i & 1) ? -kB : kB) * diffB);
                }
                const double scaledIn = excitation * 0.7071067811865476;
                lineBuffer_[idx][static_cast<std::size_t>(lineWrite_)] =
                    Settled(static_cast<double>(scatterWork[idx]) + kInputSign[idx] * scaledIn);
            }
        }
        else
        {
            const double feedback = (2.0 / static_cast<double>(kLines)) * sum;
            for (int i = 0; i < kLines; ++i)
            {
                const std::size_t idx = static_cast<std::size_t>(i);
                double excitation = input;
                if (useLattice)
                {
                    constexpr float kA = 1.15f;
                    constexpr float kB = 0.82310388f;
                    excitation = static_cast<double>(kA * diffA + ((i & 1) ? -kB : kB) * diffB);
                }
                const double scaledIn = excitation * 0.7071067811865476;
                lineBuffer_[idx][static_cast<std::size_t>(lineWrite_)] =
                    Settled(out[idx] - feedback + kInputSign[idx] * scaledIn);
                sideField += kSideSign[idx] * out[idx];
            }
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

        if (left != 0.0 || right != 0.0 || late_ != 0.0 || earlyL_ != 0.0 || earlyR_ != 0.0)
        {
            quietFor_ = 0;
            return;
        }
        if (useLattice)
        {
            if (diffA != 0.0f || diffB != 0.0f || !inputLattice_.IsSilent())
            {
                quietFor_ = 0;
                return;
            }
        }
        else if (input != 0.0)
        {
            quietFor_ = 0;
            return;
        }
        if (useScatter && !paraunitaryScatter_.IsSilent())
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
        if (!useLattice)
        {
            for (const Diffuser& d : diffusers_)
            {
                if (d.buffer[static_cast<std::size_t>(diffuserWritten)] != 0.0f)
                {
                    quietFor_ = 0;
                    return;
                }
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
    static constexpr double kMaxDelayWrite = 1.0e18;

    static float Settled(double x) noexcept
    {
        if (!math::IsFinite(x) || !(math::Abs(x) >= kSettled))
            return 0.0f;
        return static_cast<float>(math::Clamp(x, -kMaxDelayWrite, kMaxDelayWrite));
    }

    void ApplyDecayCoefficients() noexcept
    {
        const double rt60 = math::Max(0.05, config_.rt60);
        const double trebleShare = math::Clamp(config_.trebleShare, 0.05, 1.0);
        const double scatterMean = (config_.useParaunitaryScatter && paraunitaryScatterPrepared_)
            ? paraunitaryScatter_.MeanDelay()
            : 0.0;
        for (int i = 0; i < kLines; ++i)
        {
            const std::size_t idx = static_cast<std::size_t>(i);
            const double seconds = (lineLength_[idx] + scatterMean) / rate_;
            const double low = math::Pow(10.0, -3.0 * seconds / rt60);
            const double high = math::Pow(10.0, -3.0 * seconds / (rt60 * trebleShare));
            linePole_[idx] = (low - high) / (low + high);
            lineGain_[idx] = low * (1.0 - linePole_[idx]);
        }
        if (config_.useMultiAnchor)
        {
            for (int p = 0; p < kLines / 2; ++p)
            {
                const double secA = (lineLength_[static_cast<std::size_t>(2 * p)] + scatterMean) / rate_;
                const double secB = (lineLength_[static_cast<std::size_t>(2 * p + 1)] + scatterMean) / rate_;
                absorptionPairs_[static_cast<std::size_t>(p)].Design(
                    secA, secB, config_.anchorRt60.data());
            }
        }
    }

    void TurnDrift() noexcept
    {
        for (int i = 0; i < kLines; i += 2)
        {
            const auto next = oscillators::RotateQuadrature<DriftOrder>(
                math::Double2::Load(driftCos_.data() + i), math::Double2::Load(driftSin_.data() + i),
                math::Double2::Load(turnCos_.data() + i), math::Double2::Load(turnSin_.data() + i));
            next.cosine.Store(driftCos_.data() + i);
            next.sine.Store(driftSin_.data() + i);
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
    ParaunitaryScatter<kLines, 3> paraunitaryScatter_ {};
    std::array<float, 10240 * Capacity> scatterStorage_ {};
    filters::ComplementaryLattice<8> inputLattice_ {};
    std::array<float, 6144 * Capacity> latticeStorage_ {};
    bool paraunitaryScatterPrepared_ = false;
    bool complementaryDiffuserPrepared_ = false;
};

class DiffuseRoom : public DiffuseRoomSized<1> {};

} // namespace protocodus::dsp::reverbs

#undef PROTOCODUSDSP_ROOM_FORCE_INLINE
#undef PROTOCODUSDSP_ROOM_NOINLINE
#undef PROTOCODUSDSP_ROOM_LIKELY
#undef PROTOCODUSDSP_ROOM_UNLIKELY
