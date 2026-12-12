#pragma once

// The tape machine's magnetic nonlinearities.
//
// - Langevin, HysteresisPair: Jiles-Atherton hysteresis of the oxide, two
//   lanes in one Double2, integrated over the field (dM = g dH) with a choice
//   of four solvers. SelfErasure is the level-dependent HF loss that follows
//   it. JilesAthertonCore is the single-channel form 0.27.1 exposed, now a
//   facade over lane 0 of the pair.
// - IronPair: a coupling transformer's magnetising branch.
// - The Behavioral engine's parts: allpass band splits, the p-norm soft
//   clipper, the atan shaper, and BehavioralSaturator, which chains them.
//
// The physics is written from the papers: Jiles and Atherton, "Theory of
// ferromagnetic hysteresis", J. Magn. Magn. Mater. 61 (1986), in the
// arrangement of Chowdhury, "Real-time physical modelling for analog tape
// machines", DAFx-19 (2019). No AC bias carrier is modelled: bias acts
// through the hysteresis parameters.

#include "ProtocodusDSP/Filters/OnePole.h"
#include "ProtocodusDSP/Math/Simd.h"
#include "ProtocodusDSP/Tape/TapeLoss.h"
#include "ProtocodusDSP/Tape/TapeSpecs.h"

namespace protocodus::dsp::tape {

// The Langevin function L(Q) = coth(Q) - 1/Q and its first two derivatives,
// each lane on its own. With E = exp(-2|Q|), in (0, 1] so it cannot
// overflow, and r = 1 / (1 - E):
//
//   L   = sign(Q) ((1 + E) r - 1/|Q|)
//   L'  = 1/Q^2 - 4 E r^2
//   L'' = sign(Q) (8 E (1 + E) r^3 - 2/|Q|^3)
//
// Below |Q| = 0.05, where those divide by a vanishing 1 - E and Q, the
// Maclaurin series take over [estimate: their truncation is under 1e-16
// there]. Both are computed and one selected, with no branch.
struct Langevin
{
    static constexpr double kSeriesBelow = 2.0;

    // |Q|, held at the series' edge where it is smaller, and E for it.
    static math::Double2 Magnitude(math::Double2 q) noexcept
    {
        return math::Max(math::Abs(q), math::Double2::Splat(kSeriesBelow));
    }

    // E = exp(-2 |Q|). Past |Q| = 300 it is held at exp(-600) = 2.6e-261:
    // already nothing beside 1, and still a normal number, so a field far
    // into saturation cannot raise underflow.
    static math::Double2 Decay(math::Double2 magnitude) noexcept
    {
        return math::Exp(math::Min(magnitude, math::Double2::Splat(300.0)) * -2.0);
    }

    // [4/4] continued-fraction Pade rational on |Q| <= 2.0
    // (error <= 2.2e-14 on L, <= 1.9e-13 on L', <= 1.5e-12 on L'').
    static inline void EvalSeries(math::Double2 q, math::Double2& l, math::Double2& d1) noexcept
    {
        const math::Double2 aq = math::Abs(q);
        if (aq[0] <= 1.0e-8 && aq[1] <= 1.0e-8)
        {
            l = q * (1.0 / 3.0);
            d1 = math::Double2::Splat(1.0 / 3.0);
            return;
        }
        constexpr double n0 = 3.33333333333333315e-01;
        constexpr double n1 = 2.45614035087719298e-02;
        constexpr double n2 = 4.42282176028306086e-04;
        constexpr double n3 = 2.18410951125089398e-06;
        constexpr double n4 = 1.52734930856705882e-09;

        constexpr double d0 = 1.00000000000000000e+00;
        constexpr double q1 = 1.40350877192982448e-01;
        constexpr double q2 = 4.33436532507739964e-03;
        constexpr double q3 = 3.93139712025160950e-05;
        constexpr double q4 = 8.40042119711882310e-08;

        const math::Double2 s = q * q;
        const math::Double2 s2 = s * s;

        const math::Double2 n01 = math::MulAdd(math::Double2::Splat(n0), s, math::Double2::Splat(n1));
        const math::Double2 n23 = math::MulAdd(math::Double2::Splat(n2), s, math::Double2::Splat(n3));
        const math::Double2 num = math::MulAdd(n01, s2, math::MulAdd(n23, s2, math::Double2::Splat(n4)));

        const math::Double2 d01 = math::MulAdd(math::Double2::Splat(d0), s, math::Double2::Splat(q1));
        const math::Double2 d23 = math::MulAdd(math::Double2::Splat(q2), s, math::Double2::Splat(q3));
        const math::Double2 den = math::MulAdd(d01, s2, math::MulAdd(d23, s2, math::Double2::Splat(q4)));

        const math::Double2 np01 = math::MulAdd(math::Double2::Splat(n1), s, math::Double2::Splat(2.0 * n2));
        const math::Double2 np23 = math::MulAdd(math::Double2::Splat(3.0 * n3), s, math::Double2::Splat(4.0 * n4));
        const math::Double2 numP = math::MulAdd(np01, s2, np23);

        const math::Double2 dp01 = math::MulAdd(math::Double2::Splat(q1), s, math::Double2::Splat(2.0 * q2));
        const math::Double2 dp23 = math::MulAdd(math::Double2::Splat(3.0 * q3), s, math::Double2::Splat(4.0 * q4));
        const math::Double2 denP = math::MulAdd(dp01, s2, dp23);

        const math::Double2 invD = 1.0 / den;
        const math::Double2 r = num * invD;
        const math::Double2 rp = math::MulSub(numP * den, num, denP) * (invD * invD);
        l = q * r;
        d1 = math::MulAdd(r, s * 2.0, rp);
    }

    static inline void EvalSeries(math::Double2 q, math::Double2& l, math::Double2& d1, math::Double2& d2) noexcept
    {
        const math::Double2 aq = math::Abs(q);
        if (aq[0] <= 1.0e-8 && aq[1] <= 1.0e-8)
        {
            l = q * (1.0 / 3.0);
            d1 = math::Double2::Splat(1.0 / 3.0);
            d2 = q * (-2.0 / 15.0);
            return;
        }
        constexpr double n0 = 3.33333333333333315e-01;
        constexpr double n1 = 2.45614035087719298e-02;
        constexpr double n2 = 4.42282176028306086e-04;
        constexpr double n3 = 2.18410951125089398e-06;
        constexpr double n4 = 1.52734930856705882e-09;

        constexpr double d0 = 1.00000000000000000e+00;
        constexpr double q1 = 1.40350877192982448e-01;
        constexpr double q2 = 4.33436532507739964e-03;
        constexpr double q3 = 3.93139712025160950e-05;
        constexpr double q4 = 8.40042119711882310e-08;

        const math::Double2 s = q * q;
        const math::Double2 s2 = s * s;

        const math::Double2 n01 = math::MulAdd(math::Double2::Splat(n0), s, math::Double2::Splat(n1));
        const math::Double2 n23 = math::MulAdd(math::Double2::Splat(n2), s, math::Double2::Splat(n3));
        const math::Double2 num = math::MulAdd(n01, s2, math::MulAdd(n23, s2, math::Double2::Splat(n4)));

        const math::Double2 d01 = math::MulAdd(math::Double2::Splat(d0), s, math::Double2::Splat(q1));
        const math::Double2 d23 = math::MulAdd(math::Double2::Splat(q2), s, math::Double2::Splat(q3));
        const math::Double2 den = math::MulAdd(d01, s2, math::MulAdd(d23, s2, math::Double2::Splat(q4)));

        const math::Double2 np01 = math::MulAdd(math::Double2::Splat(n1), s, math::Double2::Splat(2.0 * n2));
        const math::Double2 np23 = math::MulAdd(math::Double2::Splat(3.0 * n3), s, math::Double2::Splat(4.0 * n4));
        const math::Double2 numP = math::MulAdd(np01, s2, np23);

        const math::Double2 dp01 = math::MulAdd(math::Double2::Splat(q1), s, math::Double2::Splat(2.0 * q2));
        const math::Double2 dp23 = math::MulAdd(math::Double2::Splat(3.0 * q3), s, math::Double2::Splat(4.0 * q4));
        const math::Double2 denP = math::MulAdd(dp01, s2, dp23);

        const math::Double2 numPP = math::MulAdd(
            math::Double2::Splat(2.0 * n2), s,
            math::MulAdd(math::Double2::Splat(6.0 * n3), s, math::Double2::Splat(12.0 * n4)));
        const math::Double2 denPP = math::MulAdd(
            math::Double2::Splat(2.0 * q2), s,
            math::MulAdd(math::Double2::Splat(6.0 * q3), s, math::Double2::Splat(12.0 * q4)));

        const math::Double2 invD = 1.0 / den;
        const math::Double2 invD2 = invD * invD;
        const math::Double2 r = num * invD;
        const math::Double2 w = math::MulSub(numP * den, num, denP);
        const math::Double2 wp = math::MulSub(numPP * den, num, denPP);
        const math::Double2 rp = w * invD2;
        const math::Double2 rpp = math::MulSub(wp * den, w * 2.0, denP) * (invD2 * invD);

        l = q * r;
        d1 = math::MulAdd(r, s * 2.0, rp);
        d2 = (q * 2.0) * math::MulAdd(rp * 3.0, s * 2.0, rpp);
    }

    static inline void Evaluate(math::Double2 q, math::Double2& l, math::Double2& d1) noexcept
    {
        const math::Double2 aq = math::Abs(q);
        if (aq[0] <= kSeriesBelow && aq[1] <= kSeriesBelow)
        {
            EvalSeries(q, l, d1);
            return;
        }
        const math::Double2 big = math::Max(aq, math::Double2::Splat(kSeriesBelow));
        FromDecay(q, big, Decay(big), l, d1);
    }

    static inline void Evaluate(math::Double2 q, math::Double2& l, math::Double2& d1, math::Double2& d2) noexcept
    {
        const math::Double2 aq = math::Abs(q);
        if (aq[0] <= kSeriesBelow && aq[1] <= kSeriesBelow)
        {
            EvalSeries(q, l, d1, d2);
            return;
        }
        const math::Double2 big = math::Max(aq, math::Double2::Splat(kSeriesBelow));
        FromDecay(q, big, Decay(big), l, d1, d2);
    }

    // The same from a known E = exp(-2 magnitude), for a caller that has it.
    static inline void FromDecay(math::Double2 q, math::Double2 big, math::Double2 e,
                                 math::Double2& l, math::Double2& d1) noexcept
    {
        const math::Double2 aq = math::Abs(q);
        if (aq[0] <= kSeriesBelow && aq[1] <= kSeriesBelow)
        {
            EvalSeries(q, l, d1);
            return;
        }
        const math::Double2 r = 1.0 / (1.0 - e);
        const math::Double2 invQ = 1.0 / big;
        const math::Double2 er2 = e * r * r;
        const math::Double2 closedL = math::Copysign((1.0 + e) * r - invQ, q);
        const math::Double2 closedD1 = math::MulSub(invQ * invQ, math::Double2::Splat(4.0), er2);
        if (aq[0] > kSeriesBelow && aq[1] > kSeriesBelow)
        {
            l = closedL;
            d1 = closedD1;
            return;
        }
        math::Double2 seriesL, seriesD1;
        EvalSeries(q, seriesL, seriesD1);
        const math::Double2 edge = math::Double2::Splat(kSeriesBelow);
        l = math::SelectGreater(aq, edge, closedL, seriesL);
        d1 = math::SelectGreater(aq, edge, closedD1, seriesD1);
    }

    static inline void FromDecay(math::Double2 q, math::Double2 big, math::Double2 e,
                                 math::Double2& l, math::Double2& d1, math::Double2& d2) noexcept
    {
        const math::Double2 aq = math::Abs(q);
        if (aq[0] <= kSeriesBelow && aq[1] <= kSeriesBelow)
        {
            EvalSeries(q, l, d1, d2);
            return;
        }
        const math::Double2 r = 1.0 / (1.0 - e);
        const math::Double2 invQ = 1.0 / big;
        const math::Double2 er2 = e * r * r;
        const math::Double2 closedL = math::Copysign((1.0 + e) * r - invQ, q);
        const math::Double2 closedD1 = math::MulSub(invQ * invQ, math::Double2::Splat(4.0), er2);
        const math::Double2 closedD2 = math::Copysign(math::Double2::Splat(1.0), q)
                                     * math::MulSub(er2 * r * (1.0 + e) * 8.0, invQ * invQ * 2.0, invQ);
        if (aq[0] > kSeriesBelow && aq[1] > kSeriesBelow)
        {
            l = closedL;
            d1 = closedD1;
            d2 = closedD2;
            return;
        }
        math::Double2 seriesL, seriesD1, seriesD2;
        EvalSeries(q, seriesL, seriesD1, seriesD2);
        const math::Double2 edge = math::Double2::Splat(kSeriesBelow);
        l = math::SelectGreater(aq, edge, closedL, seriesL);
        d1 = math::SelectGreater(aq, edge, closedD1, seriesD1);
        d2 = math::SelectGreater(aq, edge, closedD2, seriesD2);
    }
};

// Jiles-Atherton hysteresis, two independent lanes. With field H and
// magnetisation M:
//
//   Q       = (H + alpha M) / a
//   M_an    = M_s L(Q),   Delta = M_an - M
//   delta   = sign(dH),   delta_M = 1 if delta Delta > 0 else 0
//   D1      = (1 - c) delta k - alpha Delta
//   phi1    = (1 - c) delta_M Delta / D1
//   phi2    = c (M_s / a) L'(Q)
//   dM/dH   = g = (phi1 + phi2) / (1 - alpha phi2)
//
// One sample is the integral of g from the previous field to the present
// one, so no time derivative of H is estimated and none can ring. A field
// that does not move leaves M alone.
//
//   Rk2  midpoint rule (0.27.1's)
//   Rk4  classical Runge-Kutta
//   Nr4, Nr8  implicit trapezoid, F(M) = M - M0 - (dH/2)(g0 + g(H1, M)),
//        solved by Newton's method with the analytic dg/dM, at most 4 or 8
//        steps. A lane stops once two steps are done and its last one was
//        no more than 1e-12 M_s (two is the usual count: the first iterate
//        is a second-order prediction), and the loop ends when both have.
//
// Guards, each by lane: |D1| is held to 1e-6 with the sign of delta; g is
// held to [0, 4 M_s / a] (the model can return a negative susceptibility
// just after a reversal, which is unphysical), and dg/dM is 0 where that
// clamp acts; M is held to +/-1.25 M_s and flushed below 1e-18.
struct HysteresisPair
{
    // The mean-field coupling in these normalised units (M_s about 1, a
    // about 0.5). [estimate] This default is 0.27.1's weak positive value,
    // alpha M_s / a of 0.03, which JilesAthertonCore keeps. TapeMachine
    // sets the coating's demagnetising field instead, a negative alpha
    // (kOxideDemagnetising, TapeSpecs.h).
    double alpha = 0.015;
    // [estimate] aligns 0 VU (-18 dBFS) into the linear-to-warm knee
    double driveScale = 2.8;
    HysteresisSolver solver = HysteresisSolver::Nr4;

    // Per lane, from the formulation and the bias.
    math::Double2 ms = math::Double2::Splat(1.0);
    math::Double2 a = math::Double2::Splat(0.48);
    math::Double2 k = math::Double2::Splat(0.22);
    math::Double2 c = math::Double2::Splat(0.75);
    math::Double2 outScale = math::Double2::Splat(1.0);

    // State.
    math::Double2 m = math::Double2::Splat(0.0);
    math::Double2 hPrev = math::Double2::Splat(0.0);

    // Coefficients only: the magnetisation is kept, so a formulation or bias
    // change while playing does not click. Bias mapping [estimate, as 0.27.1].
    void Configure(const FormulationSpec& spec, double biasLane0, double biasLane1) noexcept
    {
        const double bias[2] = { biasLane0, biasLane1 };
        double msL[2], aL[2], kL[2], cL[2], outL[2];
        for (int lane = 0; lane < 2; ++lane)
        {
            msL[lane] = spec.saturationMs;
            aL[lane] = math::Max(1.0e-4, spec.anhystereticA * math::Max(0.3, 1.0 + 0.30 * bias[lane]));
            cL[lane] = math::Clamp(spec.reversibilityC + 0.08 * bias[lane], 0.45, 0.92);
            // FormulationSpec::coercivityK is 0.27.1's figure, fitted in its
            // own arrangement of the slope, which weighted the pinning term
            // by (1 - c). In Jiles and Atherton's arrangement the same loop
            // has k = coercivityK / (1 - c): to first order in alpha the two
            // slopes are then equal, and the AC-biased linearity the
            // formulations were fitted for (no expansion between -36 and
            // -18 dBFS) is kept.
            kL[lane] = spec.coercivityK * math::Max(0.2, 1.0 - 0.25 * bias[lane]) / (1.0 - cL[lane]);
            const double chi0 = (cL[lane] * msL[lane]) / (3.0 * aL[lane]);
            const double smallSignalSlope = chi0 / math::Max(0.1, 1.0 - alpha * chi0);
            outL[lane] = 1.0 / (driveScale * smallSignalSlope);
        }
        // The Langevin terms cached for the next sample belong to (hPrev, m)
        // under the old a and alpha. Setting the same values again must
        // change nothing, so they are refreshed only when those moved.
        const bool moved = aL[0] != a[0] || aL[1] != a[1] || alpha != cachedAlpha_;
        if (moved || msL[0] != ms[0] || msL[1] != ms[1] || kL[0] != k[0] || kL[1] != k[1]
            || cL[0] != c[0] || cL[1] != c[1])
            slopeStale_ = true;
        ms = math::Double2::Of(msL[0], msL[1]);
        a = math::Double2::Of(aL[0], aL[1]);
        k = math::Double2::Of(kL[0], kL[1]);
        c = math::Double2::Of(cL[0], cL[1]);
        outScale = math::Double2::Of(outL[0], outL[1]);

        invA_ = 1.0 / a;
        msOverA_ = ms * invA_;
        oneMinusC_ = 1.0 - c;
        oneMinusCK_ = oneMinusC_ * k;
        oneMinusCSqK_ = oneMinusC_ * oneMinusCK_;
        alphaMsOverA_ = msOverA_ * alpha;
        cAlphaMsOverA2_ = c * msOverA_ * invA_ * alpha;
        gMax_ = msOverA_ * 4.0;
        mLimit_ = ms * 1.25;
        stepTol_ = ms * 1.0e-12;
        firstStepTol_ = ms * 2.0e-7;
        cachedAlpha_ = alpha;
        if (moved)
            Langevin::Evaluate((hPrev + m * alpha) * invA_, l0_, d0_);
    }

    void Reset() noexcept
    {
        m = math::Double2::Splat(0.0);
        hPrev = math::Double2::Splat(0.0);
        l0_ = math::Double2::Splat(0.0);
        d0_ = math::Double2::Splat(1.0 / 3.0);
        gLast_ = math::Double2::Splat(0.0);
        trend_ = math::Double2::Splat(0.0);
        deltaPrev_ = math::Double2::Splat(1.0);
        reseat_ = math::Double2::Splat(0.0);
        slopeStale_ = true;
    }

    // dM/dH at (h, mVal) for a field moving in direction delta (+1 or -1).
    math::Double2 Slope(math::Double2 h, math::Double2 mVal, math::Double2 delta) const noexcept
    {
        math::Double2 l, d1;
        Langevin::Evaluate((h + mVal * alpha) * invA_, l, d1);
        return SlopeFrom(l, d1, mVal, delta);
    }

    // The same with d(dM/dH)/dM, delta and delta_M held.
    math::Double2 SlopeAndJacobian(math::Double2 h, math::Double2 mVal, math::Double2 delta,
                                   math::Double2& dgdm) const noexcept
    {
        math::Double2 l, d1, d2;
        Langevin::Evaluate((h + mVal * alpha) * invA_, l, d1, d2);
        return SlopeAndJacobianFrom(l, d1, d2, mVal, delta, dgdm);
    }

    // x is the record signal; returns the magnetisation M. The caller blocks
    // its DC and scales by outScale.
    //
    // With the demagnetising field the slope falls by the coating's whole
    // shear inside a few a of field, and a sample whose field crosses that
    // knee in one step leaves Newton's method no root it reaches in its
    // count (T23: 20 kHz 4 dB over the 1 kHz MOL at 4x left 0.02 M_s). A
    // lane whose field moves more than kMaxFieldStep is taken in equal
    // parts, by itself: the other lane arrives when it would have alone and
    // keeps exactly what it then had.
    inline math::Double2 Process(math::Double2 x) noexcept
    {
        const math::Double2 h = x * driveScale;
        const math::Double2 span = math::Abs(h - hPrev) * invA_;
        if (span[0] <= kMaxFieldStep && span[1] <= kMaxFieldStep)
            return Advance(h);

        const int parts0 = PartsFor(span[0]), parts1 = PartsFor(span[1]);
        const math::Double2 start = hPrev, whole = h - hPrev;
        const math::Double2 zero = math::Double2::Splat(0.0);
        for (int i = 1, most = parts0 > parts1 ? parts0 : parts1; i <= most; ++i)
        {
            // 1 on a lane that had arrived before this part.
            const math::Double2 arrived = math::Double2::Of(i > parts0 ? 1.0 : 0.0, i > parts1 ? 1.0 : 0.0);
            const math::Double2 along = math::Double2::Of(static_cast<double>(i) / parts0, static_cast<double>(i) / parts1);
            const math::Double2 last = math::Double2::Of(i >= parts0 ? 1.0 : 0.0, i >= parts1 ? 1.0 : 0.0);
            const math::Double2 target = math::SelectGreater(last, zero, h, math::MulAdd(start, whole, along));
            const math::Double2 keep[8] = { m, hPrev, l0_, d0_, gLast_, trend_, deltaPrev_, reseat_ };
            Advance(target);
            m = math::SelectGreater(arrived, zero, keep[0], m);
            hPrev = math::SelectGreater(arrived, zero, keep[1], hPrev);
            l0_ = math::SelectGreater(arrived, zero, keep[2], l0_);
            d0_ = math::SelectGreater(arrived, zero, keep[3], d0_);
            gLast_ = math::SelectGreater(arrived, zero, keep[4], gLast_);
            trend_ = math::SelectGreater(arrived, zero, keep[5], trend_);
            deltaPrev_ = math::SelectGreater(arrived, zero, keep[6], deltaPrev_);
            reseat_ = math::SelectGreater(arrived, zero, keep[7], reseat_);
        }
        return m;
    }

    // [measured, T23] Nr4 holds its 1e-6 M_s residual to field steps of 9 a
    // (20 kHz at 4x, 6 dB over the alignment level); 6 a leaves a margin.
    // Eight parts carry 20 kHz to 18 dB over it, beyond which the result is
    // bounded and not exact.
    static constexpr double kMaxFieldStep = 6.0;
    static constexpr int kMaxParts = 8;

private:
    static int PartsFor(double span) noexcept
    {
        // A finite overload can span trillions of field steps (T28).
        // Bound the count before converting it to an integer.
        if (!(span > 0.0))
            return 1;
        if (span >= (kMaxParts - 1) * kMaxFieldStep)
            return kMaxParts;
        return static_cast<int>(span / kMaxFieldStep) + 1;
    }

    // One step of the field to h.
    inline math::Double2 Advance(math::Double2 h) noexcept
    {
        const math::Double2 zero = math::Double2::Splat(0.0);
        const math::Double2 dh = h - hPrev;
        const math::Double2 delta = math::SelectGreater(zero, dh, math::Double2::Splat(-1.0), math::Double2::Splat(1.0));
        math::Double2 next;

        if (solver == HysteresisSolver::Rk2)
        {
            const math::Double2 k1 = dh * SlopeFrom(l0_, d0_, m, delta);
            next = m + dh * Slope(hPrev + dh * 0.5, m + k1 * 0.5, delta);
            slopeStale_ = true;
            hPrev = h;
            m = detail::FlushDenormal(math::Clamp(next, -mLimit_, mLimit_));
            Langevin::Evaluate((h + m * alpha) * invA_, l0_, d0_);
            return m;
        }
        if (solver == HysteresisSolver::Rk4)
        {
            const math::Double2 hMid = hPrev + dh * 0.5;
            const math::Double2 k1 = dh * SlopeFrom(l0_, d0_, m, delta);
            const math::Double2 k2 = dh * Slope(hMid, m + k1 * 0.5, delta);
            const math::Double2 k3 = dh * Slope(hMid, m + k2 * 0.5, delta);
            const math::Double2 k4 = dh * Slope(h, m + k3, delta);
            next = m + (k1 + (k2 + k3) * 2.0 + k4) * (1.0 / 6.0);
            slopeStale_ = true;
            hPrev = h;
            m = detail::FlushDenormal(math::Clamp(next, -mLimit_, mLimit_));
            Langevin::Evaluate((h + m * alpha) * invA_, l0_, d0_);
            return m;
        }

        // Implicit trapezoid.
        const math::Double2 one = math::Double2::Splat(1.0);
        const bool reseat = reseat_[0] != 0.0 || reseat_[1] != 0.0;
        if (dh[0] == 0.0 && dh[1] == 0.0 && !slopeStale_ && !reseat
            && delta[0] == deltaPrev_[0] && delta[1] == deltaPrev_[1])
        {
            trend_ = zero;
            return m;
        }
        const int iterations = solver == HysteresisSolver::Nr8 ? 8 : 4;
        const math::Double2 halfDh = dh * 0.5;

        // g0 = g(H0, M0, delta). While the field keeps its direction it is
        // the slope the last sample's final Newton step ended on, which sits
        // within that step of (H0, M0). After a reversal, or a parameter
        // change, it comes from the Langevin terms kept from that step.
        math::Double2 g0 = gLast_;
        bool slopeNeeded = slopeStale_ || reseat || delta[0] != deltaPrev_[0] || delta[1] != deltaPrev_[1];
        if (slopeNeeded)
        {
            math::Double2 kept = slopeStale_ ? zero : math::SelectGreater(delta * deltaPrev_, zero, one, zero);
            if (reseat)
            {
                // The limit or the flush moved M off the point the kept
                // terms belong to: that lane takes them afresh.
                math::Double2 lFresh, d1Fresh;
                Langevin::Evaluate((hPrev + m * alpha) * invA_, lFresh, d1Fresh);
                l0_ = math::SelectGreater(reseat_, zero, lFresh, l0_);
                d0_ = math::SelectGreater(reseat_, zero, d1Fresh, d0_);
                kept = math::SelectGreater(reseat_, zero, zero, kept);
                reseat_ = zero;
            }
            const math::Double2 fresh = SlopeFrom(l0_, d0_, m, delta);
            g0 = math::SelectGreater(kept, zero, gLast_, fresh);
            trend_ = math::SelectGreater(kept, zero, trend_, zero);
            slopeStale_ = false;
        }

        // Predictor: the trapezoid with its end slope extrapolated along
        // the slope's trend over the last field step (0 after a reversal,
        // which leaves the Euler step M0 + dH g0). It only places the first
        // iterate: Newton's method then reaches the same root a step sooner.
        const math::Double2 g1 = math::Clamp(math::MulAdd(g0, trend_, dh), zero, gMax_);
        next = math::MulAdd(m, halfDh, g0 + g1);

        // Each lane iterates until its own step is within tolerance and is
        // then left exactly as it is while the other finishes, so a lane's
        // result never depends on its neighbour.
        const math::Double2 far = math::Double2::Splat(1.0e-4);
        const math::Double2 seriesEdge = math::Double2::Splat(Langevin::kSeriesBelow);
        math::Double2 g = g0, dgdm = zero, d2 = zero, lastStep = zero;
        math::Double2 big = zero, e = zero;
        math::Double2 open = one;
        bool haveDecay = false;
        for (int i = 0; i < iterations; ++i)
        {
            const math::Double2 q = (h + next * alpha) * invA_;
            const math::Double2 aq = math::Abs(q);
            math::Double2 lNow, d1Now, d2Now, dgdmNow;
            if (aq[0] <= Langevin::kSeriesBelow && aq[1] <= Langevin::kSeriesBelow)
            {
                Langevin::EvalSeries(q, lNow, d1Now, d2Now);
            }
            else
            {
                const math::Double2 bigNow = math::Max(aq, seriesEdge);
                const math::Double2 d = bigNow - big;
                const math::Double2 carried = e * math::MulSub(one, d * 2.0, math::MulSub(one, d, math::MulSub(one, d, math::Double2::Splat(2.0 / 3.0))));
                if (!haveDecay)
                    e = Langevin::Decay(bigNow);
                else if (math::Abs(d[0]) <= 1.0e-4 && math::Abs(d[1]) <= 1.0e-4)
                    e = carried;
                else
                    e = math::SelectGreater(math::Abs(d), far, Langevin::Decay(bigNow), carried);
                big = bigNow;
                haveDecay = true;
                Langevin::FromDecay(q, big, e, lNow, d1Now, d2Now);
            }
            const math::Double2 gNow = SlopeAndJacobianFrom(lNow, d1Now, d2Now, next, delta, dgdmNow);
            const math::Double2 f = math::MulSub(next - m, halfDh, g0 + gNow);
            // F' is 1 where the field is still or the clamp acts. Held away
            // from 0, a step can never run away.
            const math::Double2 fp = math::Max(math::MulSub(one, halfDh, dgdmNow), math::Double2::Splat(0.25));
            const math::Double2 step = f / fp;

            l0_ = math::SelectGreater(open, zero, lNow, l0_);
            d0_ = math::SelectGreater(open, zero, d1Now, d0_);
            d2 = math::SelectGreater(open, zero, d2Now, d2);
            g = math::SelectGreater(open, zero, gNow, g);
            dgdm = math::SelectGreater(open, zero, dgdmNow, dgdm);
            lastStep = math::SelectGreater(open, zero, step, lastStep);
            next = math::SelectGreater(open, zero, next - step, next);
            const math::Double2 tol = (i == 0) ? firstStepTol_ : stepTol_;
            open = math::SelectGreater(math::Abs(step), tol, open, zero);
            if (open[0] == 0.0 && open[1] == 0.0)
                break;
        }
        // The Langevin terms and the slope were taken one step before the
        // point reached: carry them there to first order, so what the next
        // sample starts from is off by the square of that step, not by the
        // step.
        const math::Double2 shift = lastStep * invA_ * alpha;
        l0_ = math::MulSub(l0_, d0_, shift);
        d0_ = math::MulSub(d0_, d2, shift);
        g = math::Clamp(math::MulSub(g, dgdm, lastStep), zero, gMax_);

        // For the next sample: the slope reached, and its trend per unit of
        // field over this step (0 where the field did not move).
        const math::Double2 moved = math::SelectGreater(math::Abs(dh), math::Double2::Splat(1.0e-9), one, zero);
        trend_ = moved * (g - g0) / math::SelectGreater(moved, zero, dh, one);
        gLast_ = g;
        deltaPrev_ = delta;
        hPrev = h;
        m = detail::FlushDenormal(math::Clamp(next, -mLimit_, mLimit_));
        // Anything but an exact match (a NaN included) reseats the lane.
        reseat_ = math::SelectGreater(math::Double2::Splat(1.0e-300), math::Abs(m - next), zero, one);
        return m;
    }

public:
    double FieldNormalized() const noexcept
    {
        const double denom = math::Max(1.0, 2.5 * a[0]);
        return math::Clamp(0.5 * (hPrev[0] + hPrev[1]) / denom, -1.0, 1.0);
    }

    double MagnetizationNormalized() const noexcept
    {
        return math::Clamp(0.5 * (m[0] + m[1]) / math::Max(1.0e-6, ms[0]), -1.0, 1.0);
    }

private:
    math::Double2 SlopeFrom(math::Double2 l, math::Double2 d1, math::Double2 mVal, math::Double2 delta) const noexcept
    {
        const math::Double2 zero = math::Double2::Splat(0.0);
        const math::Double2 one = math::Double2::Splat(1.0);
        const math::Double2 diff = math::MulSub(ms * l, one, mVal);
        const math::Double2 den1 = HeldDenominator(math::MulSub(oneMinusCK_ * delta, math::Double2::Splat(alpha), diff), delta);
        const math::Double2 phi2 = c * msOverA_ * d1;
        const math::Double2 den2 = math::MulSub(one, math::Double2::Splat(alpha), phi2);
        const math::Double2 isActive = math::SelectGreater(delta * diff, zero, one, zero);
        const math::Double2 inv12 = one / (den1 * den2);
        const math::Double2 invDen1 = inv12 * den2;
        const math::Double2 invDen2 = inv12 * den1;
        const math::Double2 g = (isActive * oneMinusC_ * diff * invDen1 + phi2) * invDen2;
        return math::Clamp(g, zero, gMax_);
    }

    inline math::Double2 SlopeAndJacobianFrom(math::Double2 l, math::Double2 d1, math::Double2 d2, math::Double2 mVal,
                                              math::Double2 delta, math::Double2& dgdm) const noexcept
    {
        const math::Double2 zero = math::Double2::Splat(0.0);
        const math::Double2 one = math::Double2::Splat(1.0);
        const math::Double2 diff = math::MulSub(ms * l, one, mVal);
        const math::Double2 den1 = HeldDenominator(math::MulSub(oneMinusCK_ * delta, math::Double2::Splat(alpha), diff), delta);
        const math::Double2 phi2 = c * msOverA_ * d1;
        const math::Double2 den2 = math::MulSub(one, math::Double2::Splat(alpha), phi2);
        const math::Double2 isActive = math::SelectGreater(delta * diff, zero, one, zero);
        const math::Double2 inv12 = one / (den1 * den2);
        const math::Double2 invDen1 = inv12 * den2;
        const math::Double2 invDen2 = inv12 * den1;
        const math::Double2 g = (isActive * oneMinusC_ * diff * invDen1 + phi2) * invDen2;

        // kappa = alpha M_s L'(Q) / a
        // d(phi1)/dM = (1 - c)^2 delta_M delta k (kappa - 1) / D1^2
        // d(phi2)/dM = c alpha M_s L''(Q) / a^2
        // dg/dM      = (d(phi1)/dM + (1 + alpha g) d(phi2)/dM) / D2
        const math::Double2 kappa = alphaMsOverA_ * d1;
        const math::Double2 dPhi1 = isActive * oneMinusCSqK_ * delta * (kappa - 1.0) * invDen1 * invDen1;
        const math::Double2 dPhi2 = cAlphaMsOverA2_ * d2;
        const math::Double2 jacobian = math::MulAdd(dPhi1, math::MulAdd(one, math::Double2::Splat(alpha), g), dPhi2) * invDen2;

        const math::Double2 clamped = math::Clamp(g, zero, gMax_);
        // Where the clamp acts the slope no longer depends on M.
        const math::Double2 inside = math::SelectGreater(g, zero, math::SelectGreater(gMax_, g, one, zero), zero);
        dgdm = jacobian * inside;
        return clamped;
    }

    static math::Double2 HeldDenominator(math::Double2 den, math::Double2 delta) noexcept
    {
        const math::Double2 floor = math::Double2::Splat(1.0e-6);
        return math::SelectGreater(floor, math::Abs(den), math::Copysign(floor, delta), den);
    }

    math::Double2 invA_ = math::Double2::Splat(1.0 / 0.48);
    math::Double2 msOverA_ = math::Double2::Splat(1.0 / 0.48);
    math::Double2 oneMinusC_ = math::Double2::Splat(0.25);
    math::Double2 oneMinusCK_ = math::Double2::Splat(0.25 * 0.22);
    math::Double2 oneMinusCSqK_ = math::Double2::Splat(0.25 * 0.25 * 0.22);
    math::Double2 alphaMsOverA_ = math::Double2::Splat(0.015 / 0.48);
    math::Double2 cAlphaMsOverA2_ = math::Double2::Splat(0.75 * 0.015 / (0.48 * 0.48));
    math::Double2 gMax_ = math::Double2::Splat(4.0 / 0.48);
    math::Double2 mLimit_ = math::Double2::Splat(1.25);
    math::Double2 stepTol_ = math::Double2::Splat(1.0e-12);
    math::Double2 firstStepTol_ = math::Double2::Splat(2.0e-7);
    math::Double2 l0_ = math::Double2::Splat(0.0);       // L at (hPrev, m)
    math::Double2 d0_ = math::Double2::Splat(1.0 / 3.0); // L' at (hPrev, m)
    math::Double2 gLast_ = math::Double2::Splat(0.0);     // the slope the last sample ended on
    math::Double2 trend_ = math::Double2::Splat(0.0);     // its change per unit of field over that sample
    math::Double2 deltaPrev_ = math::Double2::Splat(1.0); // that sample's field direction
    math::Double2 reseat_ = math::Double2::Splat(0.0);    // 1 where M was limited or flushed after the solve
    bool slopeStale_ = true;                              // gLast_ no longer belongs to (hPrev, m)
    double cachedAlpha_ = 0.015;
};

// Self-erasure: at short wavelengths and high level the recording erases
// itself. A one-pole low-pass whose corner falls with an HF-weighted
// record envelope (high-passed at ~2.5 kHz scaled by speed so low-end
// kicks do not unduly duck high frequencies):
//
//   det = |HP_hf(drive)| * hfWeight + |drive| * (1 - hfWeight)
//   env = follower(det), attack 2.5 ms, release 45 ms
//   f_0 = Clamp(solCorner15IpsHz - 4500 bias, 7500, 28000) * (v / 0.381)
//   f_c = Min(0.45 fsN, Max(f_0 * 4500 / 16500, f_0 / sqrt(1 + (sensitivity env)^2)))
//
// The corner leaves f_0 as the square of the level and then falls in
// proportion to it. Until 0.32.0 it was f_0 / (1 + sensitivity env), which
// reaches the same slope but starts falling at once: with the sensitivity
// the tape makers' treble ceilings ask (FormulationSpec::solSensitivity) it
// took 0.9 dB at 16 kHz from a tone 12 dB under the alignment level, where
// a tape is still linear.
//
// The filter is trapezoidal (its state is the integrator's own, so moving
// the corner does not click), and its coefficient is refreshed every 16
// samples with an exact prewarp and ramped between.
struct SelfErasure
{
    static constexpr int kControlInterval = 16;

    EnvelopeFollowerT<math::Double2> envelope;
    filters::OnePolePair hfDetect;
    filters::OnePolePair lowpass;

    void Configure(double sampleRateOs, double biasLane0, double biasLane1, double speedMetresPerSecond,
                   double solCorner15IpsHz = 16500.0, double solSensitivity = 1.2, double hfWeight = 0.0) noexcept
    {
        fsOs_ = math::Max(1.0, sampleRateOs);
        const math::Double2 env = envelope.env;
        envelope.Prepare(fsOs_, 2.5, 45.0);
        envelope.env = env;
        const double speedScale = speedMetresPerSecond / 0.381;
        hfDetect.Set(math::Min(2500.0 * speedScale, 0.42 * fsOs_), fsOs_);
        solSensitivity_ = math::Max(0.05, solSensitivity);
        hfWeight_ = math::Clamp(hfWeight, 0.0, 1.0);
        baseHz_[0] = RestCornerHz(solCorner15IpsHz, biasLane0, speedMetresPerSecond);
        baseHz_[1] = RestCornerHz(solCorner15IpsHz, biasLane1, speedMetresPerSecond);
        if (!running_)
            Snap();
    }

    void Reset() noexcept
    {
        envelope.Reset();
        hfDetect.Reset();
        lowpass.Reset();
        Snap();
    }

    // The corner at rest, in Hz, for lane 0.
    double IdleCornerHz() const noexcept { return CornerHz(0, 0.0); }

    // f_0: the corner at rest for a formulation, a bias and a speed.
    static double RestCornerHz(double solCorner15IpsHz, double bias, double speedMetresPerSecond) noexcept
    {
        return math::Clamp(solCorner15IpsHz - 4500.0 * bias, 7500.0, 28000.0) * (speedMetresPerSecond / 0.381);
    }

    double EnvelopePeak() const noexcept { return math::Max(envelope.env[0], envelope.env[1]); }

    // drive is the record signal the envelope follows; y is filtered.
    inline math::Double2 Process(math::Double2 drive, math::Double2 y) noexcept
    {
        running_ = true;
        math::Double2 det = math::Abs(drive);
        if (hfWeight_ > 0.0)
        {
            const math::Double2 hf = math::Abs(hfDetect.High(drive));
            det = hf * hfWeight_ + det * (1.0 - hfWeight_);
        }
        const math::Double2 env = envelope.Process(det);
        if (--countdown_ <= 0)
        {
            countdown_ = kControlInterval;
            const math::Double2 target = StepFor(env[0], env[1]);
            step_ = (target - gain_) * (1.0 / kControlInterval);
        }
        gain_ += step_;
        lowpass.SetStep(gain_);
        return lowpass.Low(y);
    }

private:
    double CornerHz(int lane, double env) const noexcept
    {
        const double f0 = baseHz_[lane];
        const double drive = solSensitivity_ * env;
        return math::Min(0.45 * fsOs_, math::Max(f0 * (4500.0 / 16500.0), f0 / math::Sqrt(1.0 + drive * drive)));
    }

    math::Double2 StepFor(double env0, double env1) const noexcept
    {
        const double g0 = math::Tan(math::kPi * CornerHz(0, env0) / fsOs_);
        const double g1 = math::Tan(math::kPi * CornerHz(1, env1) / fsOs_);
        return math::Double2::Of(g0 / (1.0 + g0), g1 / (1.0 + g1));
    }

    void Snap() noexcept
    {
        gain_ = StepFor(0.0, 0.0);
        step_ = math::Double2::Splat(0.0);
        countdown_ = 0;
        running_ = false;
    }

    double fsOs_ = 192000.0;
    double baseHz_[2] = { 16500.0, 16500.0 };
    double solSensitivity_ = 1.2;
    double hfWeight_ = 0.0;
    math::Double2 gain_ = math::Double2::Splat(0.5);
    math::Double2 step_ = math::Double2::Splat(0.0);
    int countdown_ = 0;
    bool running_ = false;
};

// Overbias high-frequency contour: models the published 10 kHz small-signal
// drop when bias is set above peak sensitivity ("overbias", typically 2 to
// 4 dB at 15 in/s, 1.25 to 1.5 dB at 30 in/s). Bypassed bit-for-bit at
// nominal bias = 0, with click-free transient preservation when stepped.
struct OverbiasShelf
{
    filters::OnePoleSection coeff;
    math::Double2 z1 = math::Double2::Splat(0.0);
    math::Double2 lastX = math::Double2::Splat(0.0);
    bool active = false;

    void Configure(double fsOs, double bias, double overbiasDrop15IpsDb, TapeSpeed speed) noexcept
    {
        double speedScale = 1.0;
        switch (speed)
        {
            case TapeSpeed::Ips3_75: speedScale = 1.60; break;
            case TapeSpeed::Ips7_5:  speedScale = 1.35; break;
            case TapeSpeed::Ips15:   speedScale = 1.00; break;
            case TapeSpeed::Ips30:   speedScale = 0.45; break;
        }
        const double gainDb = math::Clamp(-bias * overbiasDrop15IpsDb * speedScale * 1.24, -12.0, 12.0);
        const double oldB0 = active ? coeff.b0 : 1.0;
        active = gainDb != 0.0;
        if (!active)
        {
            coeff.SetUnity();
            z1 = math::Double2::Splat(0.0);
            return;
        }
        coeff.SetHighShelf(fsOs, math::Min(4800.0, fsOs * 0.40), gainDb);
        // Carry low-frequency step across b0 change: y = b0 * x + z1.
        z1 = math::FlushTiny(z1 + (oldB0 - coeff.b0) * lastX, detail::kDenormalFloor);
    }

    void Reset() noexcept
    {
        z1 = math::Double2::Splat(0.0);
        lastX = math::Double2::Splat(0.0);
    }

    inline math::Double2 ProcessNoFlush(math::Double2 x) noexcept
    {
        lastX = x;
        if (!active)
            return x;
        const math::Double2 y = math::MulAdd(z1, math::Double2::Splat(coeff.b0), x);
        z1 = math::MulSub(math::Double2::Splat(coeff.b1) * x, math::Double2::Splat(coeff.a1), y);
        return y;
    }

    void Flush() noexcept
    {
        z1 = math::FlushTiny(z1, detail::kDenormalFloor);
    }

    inline math::Double2 Process(math::Double2 x) noexcept
    {
        const math::Double2 y = ProcessNoFlush(x);
        if (active)
            Flush();
        return y;
    }
};

// AC-biased Jiles-Atherton hysteresis with its 3 Hz DC blocker and dynamic HF
// self-erasure, for one channel: 0.27.1's interface over lane 0 of
// HysteresisPair and SelfErasure, at 15 in/s.
struct JilesAthertonCore
{
    double msBase = 1.00, aBase = 0.48, kBase = 0.22, cBase = 0.75;
    double alpha  = 0.015;   // [estimate] see HysteresisPair::alpha

    double ms = 1.00, a = 0.48, k = 0.22, c = 0.75;
    double driveScale = 2.8; // [estimate] aligns 0 VU (-18 dBFS) into the linear-to-warm knee
    double outScale   = 1.0;

    double m     = 0.0;
    double hPrev = 0.0;
    filters::OnePoleSection dcBlock;
    double fsOs        = 192000.0;
    double baseHfCutHz = 14000.0;

    HysteresisPair pair;
    SelfErasure    erasure;

    void Prepare(double sampleRateOs, const FormulationSpec& spec, double biasNorm) noexcept
    {
        Reset();
        Configure(sampleRateOs, spec, biasNorm);
    }

    // Prepare without clearing the magnetisation and the filters' state, for a
    // parameter change while playing.
    void Configure(double sampleRateOs, const FormulationSpec& spec, double biasNorm) noexcept
    {
        fsOs   = sampleRateOs;
        msBase = spec.saturationMs;
        aBase  = spec.anhystereticA;
        kBase  = spec.coercivityK;
        cBase  = spec.reversibilityC;
        dcBlock.SetDcBlocker(fsOs, 3.0);
        UpdateBias(biasNorm);
    }

    void Reset() noexcept
    {
        m = 0.0;
        hPrev = 0.0;
        dcBlock.Reset();
        pair.Reset();
        erasure.Reset();
    }

    void UpdateBias(double biasNorm) noexcept
    {
        FormulationSpec spec {};
        spec.saturationMs = msBase;
        spec.anhystereticA = aBase;
        spec.coercivityK = kBase;
        spec.reversibilityC = cBase;
        pair.alpha = alpha;
        pair.driveScale = driveScale;
        pair.Configure(spec, biasNorm, biasNorm);
        erasure.Configure(fsOs, biasNorm, biasNorm, 0.381);
        ms = pair.ms[0];
        a = pair.a[0];
        k = pair.k[0];
        c = pair.c[0];
        outScale = pair.outScale[0];
        baseHfCutHz = erasure.IdleCornerHz();
    }

    inline double Process(double x) noexcept
    {
        const math::Double2 drive = math::Double2::Splat(detail::Gate(x));
        const double magnetisation = pair.Process(drive)[0];
        m = magnetisation;
        hPrev = pair.hPrev[0];
        const double y = dcBlock.Process(magnetisation) * outScale;
        return erasure.Process(drive, math::Double2::Splat(y))[0];
    }
};

// A coupling transformer, two lanes. A transformer driven from a zero source
// impedance does not distort; the distortion is the magnetising current,
// nonlinear in flux, dropping across the source resistance. In the
// normalised flux u = phi / phi_s:
//
//   du/dt = x / phi_s - w_c G(u),          y = x - w_c phi_s G(u)
//   G(u)  = g(u + u_0) - g(u_0),           g(u) = u + beta u^3
//
// The output is the flux derivative, taken algebraically from the state
// equation, so there is no numerical differentiator. u_0 is the core's
// standing magnetisation: subtracting g(u_0) keeps the idle state at zero
// and leaves the asymmetry that makes even harmonics. G is evaluated in its
// expanded form u (1 + beta (u (u + 3 u_0) + 3 u_0^2)), which is exactly 0 at
// rest and has no cancellation.
//
// Small-signal it is a first-order high-pass at cornerHz. The nonlinear term
// falls as 1/f^3, so it thickens the low end and leaves 1 kHz alone.
// Trapezoidal, solved by Newton's method from the linear solution; F' >= 1
// always, so the iteration cannot fail.
struct IronPair
{
    void Configure(const IronSpec& spec, double fs, double driveDb, int newtonIterations) noexcept
    {
        present_ = spec.present;
        iterations_ = math::Clamp(newtonIterations, 1, 4);
        // 2x internal sub-stepping halves dt: h = 0.25 / fs (one substep = 0.5 / fs).
        h_ = 0.25 / math::Max(1.0, fs);
        wc_ = math::kTwoPi * spec.cornerHz;
        beta_ = spec.cubic;
        u0_ = spec.offset;
        // phi_s: a 30 Hz sine at kneeVuAt30Hz reaches u = 1.
        const double phi = detail::kZeroVuPeak * math::DecibelsToGain(spec.kneeVuAt30Hz - driveDb)
                         / (math::kTwoPi * 30.0);
        // The state is normalised flux: the physical flux carries over a drive change.
        if (phi_ > 0.0 && phi > 0.0)
            s_ *= phi_ / phi;
        phi_ = phi;
        invPhi_ = phi > 0.0 ? 1.0 / phi : 0.0;
        invLinear_ = 1.0 / (1.0 + h_ * wc_);
        hw_ = h_ * wc_;
        hwThreeBeta_ = hw_ * 3.0 * beta_;
        threeU0_ = 3.0 * u0_;
        threeU0Sq_ = 3.0 * u0_ * u0_;
        wcPhi_ = wc_ * phi_;
        hInvPhi_ = h_ * invPhi_;
    }

    void Reset() noexcept
    {
        s_ = math::Double2::Splat(0.0);
        xPrev_ = math::Double2::Splat(0.0);
        fluxNorm_ = 0.0;
    }

    bool Present() const noexcept { return present_; }
    double FluxMagnitude() const noexcept { return present_ ? fluxNorm_ : 0.0; }

    inline math::Double2 Process(math::Double2 x) noexcept
    {
        const math::Double2 xMid = (xPrev_ + x) * 0.5;
        xPrev_ = x;
        (void)Step(xMid);
        return Step(x);
    }

    void ProcessBlock(math::Double2* io, int count, double& peakFlux) noexcept
    {
        if (!present_)
            return;
        math::Double2 peakU = math::Double2::Splat(0.0);
        math::Double2 xPrev = xPrev_;
        math::Double2 s = s_;
        const int iters = iterations_;
        const double invPhi = invPhi_;
        const double h = h_;
        const double invLinear = invLinear_;
        const double hw = hw_;
        const double hwThreeBeta = hwThreeBeta_;
        const double beta = beta_;
        const double u0 = u0_;
        const double threeU0 = threeU0_;
        const double threeU0Sq = threeU0Sq_;
        const double wcPhi = wcPhi_;
        const double hInvPhi = hInvPhi_;
        const math::Double2 one = math::Double2::Splat(1.0);
        const math::Double2 tenth = math::Double2::Splat(0.1);

        auto evalMag = [&](math::Double2 u) noexcept -> math::Double2 {
            const math::Double2 poly = math::MulAdd(math::Double2::Splat(threeU0Sq), u, u + threeU0);
            return u * math::MulAdd(one, math::Double2::Splat(beta), poly);
        };
        auto substep = [&](math::Double2 x) noexcept -> math::Double2 {
            const math::Double2 xn = x * invPhi;
            const math::Double2 drive = math::MulAdd(s, math::Double2::Splat(h), xn);
            math::Double2 u = drive * invLinear;
            for (int i = 0; i < iters; ++i)
            {
                const math::Double2 v = u + u0;
                const math::Double2 f = math::MulAdd(u - drive, math::Double2::Splat(hw), evalMag(u));
                const math::Double2 e = math::MulAdd(math::Double2::Splat(hw), v * v, math::Double2::Splat(hwThreeBeta));
                math::Double2 inverse = math::MulSub(one, e, math::MulSub(one, e, one - e));
                if (!(e[0] < 0.1 && e[1] < 0.1))
                    inverse = math::SelectGreater(tenth, e, inverse, one / (one + e));
                u = math::MulSub(u, f, inverse);
                if (i == 0 && math::Abs(f[0]) <= 1.0e-12 && math::Abs(f[1]) <= 1.0e-12)
                    break;
            }
            const math::Double2 y = math::MulSub(x, math::Double2::Splat(wcPhi), evalMag(u));
            s = math::MulAdd(u, math::Double2::Splat(hInvPhi), y);
            peakU = math::Max(peakU, math::Abs(u));
            return y;
        };

        for (int i = 0; i < count; ++i)
        {
            const math::Double2 x = io[i];
            const math::Double2 xMid = (xPrev + x) * 0.5;
            xPrev = x;
            (void)substep(xMid);
            io[i] = substep(x);
        }
        xPrev_ = xPrev;
        s_ = math::FlushTiny(s, detail::kSignalFloor);
        fluxNorm_ = math::Max(peakU[0], peakU[1]);
        peakFlux = math::Max(peakFlux, fluxNorm_);
    }

private:
    inline math::Double2 Step(math::Double2 x) noexcept
    {
        const math::Double2 xn = x * invPhi_;
        const math::Double2 drive = math::MulAdd(s_, math::Double2::Splat(h_), xn);
        math::Double2 u = drive * invLinear_;
        const math::Double2 one = math::Double2::Splat(1.0);
        const double threeBeta = 3.0 * beta_, hw = h_ * wc_;
        for (int i = 0; i < iterations_; ++i)
        {
            const math::Double2 v = u + u0_;
            const math::Double2 f = math::MulAdd(u - drive, math::Double2::Splat(hw), Magnetising(u));
            const math::Double2 e = math::MulAdd(math::Double2::Splat(hw), v * v, math::Double2::Splat(hw * threeBeta));
            math::Double2 inverse = math::MulSub(one, e, math::MulSub(one, e, one - e));
            if (!(e[0] < 0.1 && e[1] < 0.1))
                inverse = math::SelectGreater(math::Double2::Splat(0.1), e, inverse, one / (one + e));
            u = math::MulSub(u, f, inverse);
        }
        const math::Double2 y = math::MulSub(x, math::Double2::Splat(wc_ * phi_), Magnetising(u));
        s_ = math::FlushTiny(math::MulAdd(u, math::Double2::Splat(h_ * invPhi_), y), detail::kSignalFloor);
        fluxNorm_ = math::Max(math::Abs(u[0]), math::Abs(u[1]));
        return y;
    }

    // G(u) = g(u + u_0) - g(u_0), expanded.
    math::Double2 Magnetising(math::Double2 u) const noexcept
    {
        const math::Double2 poly = math::MulAdd(math::Double2::Splat(3.0 * u0_ * u0_), u, u + 3.0 * u0_);
        return u * math::MulAdd(math::Double2::Splat(1.0), math::Double2::Splat(beta_), poly);
    }

    bool present_ = false;
    int iterations_ = 2;
    double h_ = 0.25 / 48000.0;
    double wc_ = 0.0, beta_ = 0.0, u0_ = 0.0;
    double phi_ = 0.0, invPhi_ = 0.0, invLinear_ = 1.0;
    double hw_ = 0.0, hwThreeBeta_ = 0.0, threeU0_ = 0.0, threeU0Sq_ = 0.0, wcPhi_ = 0.0, hInvPhi_ = 0.0;
    double fluxNorm_ = 0.0;
    math::Double2 s_ = math::Double2::Splat(0.0);
    math::Double2 xPrev_ = math::Double2::Splat(0.0);
};

template <typename T>
struct Allpass1T
{
    double a = 0.0;
    T x1 {};
    T y1 {};

    void Reset() noexcept { x1 = T {}; y1 = T {}; }

    inline T Process(T x) noexcept
    {
        const T y = a * (x - y1) + x1;
        x1 = x;
        y1 = detail::FlushDenormal(y);
        return y;
    }
};

template <typename T>
struct Allpass2T
{
    double c1 = 0.0, c2 = 0.0;
    T x1 {}, x2 {}, y1 {}, y2 {};

    void Reset() noexcept { x1 = T {}; x2 = T {}; y1 = T {}; y2 = T {}; }

    void SetFreqQ(double fs, double freq, double q) noexcept
    {
        const double w0 = math::kTwoPi * math::Clamp(freq, 20.0, fs * 0.45) / fs;
        double sw = 0.0, cw = 1.0;
        math::SinCos(w0, sw, cw);
        const double alpha = sw / (2.0 * math::Max(0.2, q));
        const double a0 = 1.0 + alpha;
        c1 = (-2.0 * cw) / a0;
        c2 = (1.0 - alpha) / a0;
    }

    inline T Process(T x) noexcept
    {
        const T y = c2 * (x - y2) + c1 * (x1 - y1) + x2;
        x2 = x1;
        x1 = x;
        y2 = y1;
        y1 = detail::FlushDenormal(y);
        return y;
    }
};

using Allpass1 = Allpass1T<double>;
using Allpass2 = Allpass2T<double>;

// Parallel 3rd-order Butterworth allpass complementary splitter (low + high = A1(x)).
template <typename T>
struct ComplementarySplit3T
{
    Allpass1T<T> ap1;
    Allpass2T<T> ap2;

    // Coefficients only, as EmphasisFilter::Configure; Reset() clears the state.
    void Prepare(double fsOs, double fc) noexcept
    {
        const double t = math::Tan(math::kPi * math::Clamp(fc, 20.0, fsOs * 0.45) / fsOs);
        ap1.a = (t - 1.0) / (t + 1.0);
        ap2.SetFreqQ(fsOs, fc, 1.0);
    }

    void Reset() noexcept { ap1.Reset(); ap2.Reset(); }

    inline void Process(T x, T& low, T& high) noexcept
    {
        const T y1 = ap1.Process(x);
        const T y2 = ap2.Process(x);
        low  = 0.5 * (y1 + y2);
        high = 0.5 * (y1 - y2);
    }
};

// 2nd-order allpass BandPass/Notch complementary splitter (bp + notch = x).
template <typename T>
struct BandPassSplit2T
{
    Allpass2T<T> ap2;

    void Prepare(double fsOs, double fc, double q) noexcept
    {
        ap2.Reset();
        ap2.SetFreqQ(fsOs, fc, q);
    }

    // Coefficients only.
    void Configure(double fsOs, double fc, double q) noexcept { ap2.SetFreqQ(fsOs, fc, q); }

    void Reset() noexcept { ap2.Reset(); }

    inline void Process(T x, T& bp, T& notch) noexcept
    {
        const T y = ap2.Process(x);
        bp    = 0.5 * (x - y);
        notch = 0.5 * (x + y);
    }
};

using ComplementarySplit3 = ComplementarySplit3T<double>;
using BandPassSplit2 = BandPassSplit2T<double>;

// Fast p=4 asymmetric algebraic soft-clipper (two Sqrt calls, zero Pow).
inline double SoftClipP4(double x, double threshold, double asym) noexcept
{
    // Below |x| = 1e-12, u = env/t <= 1e-7 so u^4 <= 1e-28 and 1 + u^4 rounds
    // to 1 exactly; returning early avoids subnormal u^4 underflow without
    // stalling the env -> u -> u^4 -> sqrt chain on active samples.
    if (math::Abs(x) < 1.0e-12)
        return x;
    const double env = math::Abs((1.0 - asym) * x + asym * math::Abs(x));
    const double u = env / math::Max(1.0e-5, threshold);
    const double u2 = u * u;
    const double denom = math::Sqrt(math::Sqrt(1.0 + u2 * u2));
    return x / denom;
}

// The same by lane. The early return is a select: below 1e-12 the lane's u
// is taken as 0, so the result is x itself and nothing underflows.
inline math::Double2 SoftClipP4(math::Double2 x, double threshold, double asym) noexcept
{
    const math::Double2 ax = math::Abs(x);
    const math::Double2 env = math::Abs(math::MulAdd(x * (1.0 - asym), math::Double2::Splat(asym), ax));
    const math::Double2 u = math::SelectGreater(math::Double2::Splat(1.0e-12), ax, math::Double2::Splat(0.0),
                                                env * (1.0 / math::Max(1.0e-5, threshold)));
    const math::Double2 u2 = u * u;
    return x / math::Sqrt(math::Sqrt(math::MulAdd(math::Double2::Splat(1.0), u2, u2)));
}

// Branchless symmetrical form (asym == 0); below 1e-12 the lane's u is zeroed
// so 1 + u^4 is exact 1.0 without subnormal underflow or branch misprediction.
inline math::Double2 SoftClipP4Sym(math::Double2 x, double invThreshold) noexcept
{
    const math::Double2 ax = math::Abs(x);
    const math::Double2 u = math::SelectGreater(math::Double2::Splat(1.0e-12), ax,
                                                math::Double2::Splat(0.0), ax * invThreshold);
    const math::Double2 u2 = u * u;
    return x / math::Sqrt(math::Sqrt(math::MulAdd(math::Double2::Splat(1.0), u2, u2)));
}

inline double SoftClipP4Sym(double x, double invThreshold) noexcept
{
    if (math::Abs(x) < 1.0e-12)
        return x;
    const double u = math::Abs(x) * invThreshold;
    const double u2 = u * u;
    return x / math::Sqrt(math::Sqrt(1.0 + u2 * u2));
}

// Odd-polynomial atan waveshaper with unity small-signal slope.
inline double PolyAtanClip(double x, double threshold, double c3, double c5) noexcept
{
    const double invT = 1.0 / math::Max(1.0e-4, threshold);
    const double u = x * invT;
    const double u2 = u * u;
    const double arg = u * (1.0 + u2 * (c3 + c5 * u2));
    return threshold * math::Atan(arg);
}

inline math::Double2 PolyAtanClip(math::Double2 x, double threshold, double c3, double c5) noexcept
{
    const math::Double2 u = x * (1.0 / math::Max(1.0e-4, threshold));
    const math::Double2 u2 = u * u;
    const math::Double2 arg = u * (1.0 + u2 * (c3 + c5 * u2));
    return math::Atan(arg) * threshold;
}

// The Behavioral engine's saturation (the Eco tier): an HF band and two mid
// bands each through the p-norm clipper, then the atan shaper. It has no
// hysteresis, so it has no memory of the field's direction.
struct BehavioralSaturator
{
    ComplementarySplit3T<math::Double2> hfSplit;
    BandPassSplit2T<math::Double2>      bpSplit1;
    BandPassSplit2T<math::Double2>      bpSplit2;
    filters::OnePolePair                restPole;
    double hfClipThreshold = 0.85;
    double saturationMs = 1.0;
    double polyC3 = 0.12;
    double polyC5 = 0.0;
    double driveScale = 1.0;
    double outScale = 1.0;

    // [estimate] The HF band's corner and ceiling against speed: 0.27.1's
    // 0.72, 1 and 1.35 at 7.5, 15 and 30 in/s, continued at the same ratio
    // to 3.75 in/s.
    static constexpr double SpeedFactor(TapeSpeed speed) noexcept
    {
        switch (speed)
        {
            case TapeSpeed::Ips3_75: return 0.52;
            case TapeSpeed::Ips7_5:  return 0.72;
            case TapeSpeed::Ips15:   return 1.0;
            case TapeSpeed::Ips30:   return 1.35;
        }
        return 1.0;
    }

    // [fit to the Jiles-Atherton engine, 0.32.0] The HF band's ceiling
    // against speed, over the drive's own speed term (SpeedMolDb). It
    // centres the most a treble tone plays back at, for inputs to +18 VU,
    // on that engine's: 10 kHz and the next tone the sheets give (16 kHz,
    // 12.5 kHz at 7.5 in/s; 5 and 8 kHz at 3.75) come within 1.5 dB on the
    // four higher-output formulations and 1.8 dB on all six. The spread
    // between the two tones is the engine's: its ceiling is one level for
    // the whole band, where the self-erasure pole takes more the higher
    // the tone.
    static constexpr double HfCeiling(TapeSpeed speed) noexcept
    {
        switch (speed)
        {
            case TapeSpeed::Ips3_75: return 0.358;
            case TapeSpeed::Ips7_5:  return 0.365;
            case TapeSpeed::Ips15:   return 0.346;
            case TapeSpeed::Ips30:   return 0.500;
        }
        return 0.346;
    }

    // Coefficients only; Reset() clears the state.
    void Configure(double fsOs, const FormulationSpec& spec, double bias, TapeSpeed speed) noexcept
    {
        const double speedFactor = SpeedFactor(speed);
        hfSplit.Prepare(fsOs, math::Clamp(3800.0 * speedFactor * (1.0 - 0.18 * bias), 1800.0, 8500.0));
        bpSplit1.Configure(fsOs, 950.0, 1.1);
        bpSplit2.Configure(fsOs, 2800.0, 1.2);
        hfClipThreshold = spec.hfClipThreshold * (1.0 - 0.22 * bias) * HfCeiling(speed);
        saturationMs = spec.saturationMs;
        polyC3 = spec.polyC3;
        polyC5 = spec.polyC5;
        // [fit to the Jiles-Atherton engine, 0.32.0] The level into the
        // shapers that puts 3 % THD at 1 kHz where that engine has it on
        // each formulation and at each speed (T88 and T91: within 0.4 dB),
        // undone at the output.
        driveScale = 0.2825 * math::Pow(spec.saturationMs, 0.112) * math::DecibelsToGain(-SpeedMolDb(speed));
        outScale = 1.0 / driveScale;
        // SelfErasure's pole where it rests (its f_0): the Jiles-Atherton
        // engine plays every signal through it, so without it Eco was the
        // brighter tier (1.0 dB at 10 kHz and 2.5 dB at 16 kHz at 15 in/s).
        // Its coefficient matches the analogue pole at 10 kHz and not at
        // the corner: at 30 in/s the corner is near Eco's Nyquist, where
        // matching it there would leave the audio band untouched.
        const double cornerHz = math::Clamp(spec.solCorner15IpsHz - 4500.0 * bias, 7500.0, 28000.0)
                              * SpeedMetresPerSecond(speed) / 0.381;
        const double g = math::Tan(math::kPi * math::Min(10000.0, 0.45 * fsOs) / fsOs) * cornerHz / 10000.0;
        restPole.SetPrewarped(math::Double2::Splat(g));
    }

    void Reset() noexcept
    {
        hfSplit.Reset();
        bpSplit1.Reset();
        bpSplit2.Reset();
        restPole.Reset();
    }

    inline math::Double2 Process(math::Double2 x) noexcept
    {
        math::Double2 lf, hf;
        hfSplit.Process(x * driveScale, lf, hf);
        // [fit, as driveScale] 1.10 puts a 10 kHz tone's squash at +3 and
        // +9 VU within 1.3 dB of the self-erasure pole's at 7.5 to 30 in/s.
        math::Double2 y = lf + SoftClipP4(hf, hfClipThreshold * 1.10, 0.10);

        math::Double2 bp1, n1;
        bpSplit1.Process(y, bp1, n1);
        y = n1 + SoftClipP4(bp1, saturationMs * 0.90, 0.06);

        math::Double2 bp2, n2;
        bpSplit2.Process(y, bp2, n2);
        y = n2 + SoftClipP4(bp2, saturationMs * 0.85, 0.08);

        return restPole.Low(PolyAtanClip(y, saturationMs * 1.15, polyC3, polyC5) * outScale);
    }
};

} // namespace protocodus::dsp::tape
