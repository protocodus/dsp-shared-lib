#pragma once

// Magnetic core hysteresis and coupling transformer models (two lanes in Double2,
// alignof <= 8, zero libm/allocation):
// - Langevin: L(Q) = coth(Q) - 1/Q and derivatives L', L'' without overflow or
//   cancellation ([4/4] continued-fraction Pade on |Q| <= 2.0, decay form above).
// - HysteresisPair: Jiles-Atherton ferromagnetic hysteresis integrated over the
//   field (dM = g dH) with Rk2, Rk4, Nr4, or Nr8 solvers (Jiles & Atherton,
//   J. Magn. Magn. Mater. 61, 1986; Chowdhury, DAFx-19).
// - IronSpec / IronPair: coupling transformer magnetising branch with standing
//   core magnetisation (even + odd LF harmonics, 2x trapezoidal Newton solver,
//   exact zero at rest).
//
// Promoted from Tape/TapeHysteresis.h and Tape/TapeSpecs.h.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"

namespace protocodus::dsp::circuits {

// Products store these as integers: keep enumerator values stable.
enum class HysteresisSolver
{
    Auto = 0,
    Rk2,
    Rk4,
    Nr4,
    Nr8
};

// Material parameters for HysteresisPair.
struct HysteresisCoreSpec
{
    double saturationMs = 1.0;
    double anhystereticA = 0.48;
    double coercivityK = 0.88;
    double reversibilityC = 0.75;
};

// A coupling transformer's magnetising branch (IronPair) and optional winding silk.
struct IronSpec
{
    bool   present;
    double cornerHz;       // small-signal high-pass corner, R_source / (2 pi L_0)
    double kneeVuAt30Hz;   // level, dB re 0 VU, at which a 30 Hz sine reaches normalised flux 1
    double cubic;          // beta in g(u) = u + beta u^3, the inverse B-H curve
    double offset;         // u_0: standing magnetisation, which gives the even harmonics
    double hfSilkHz = 0.0; // winding/eddy high-shelf corner (0 = off)
    double hfSilkDb = 0.0; // winding/eddy HF contour in dB (0 = off)
};

// The Langevin function L(Q) = coth(Q) - 1/Q and its first two derivatives,
// each lane on its own. With E = exp(-2|Q|), in (0, 1] so it cannot
// overflow, and r = 1 / (1 - E):
//
//   L   = sign(Q) ((1 + E) r - 1/|Q|)
//   L'  = 1/Q^2 - 4 E r^2
//   L'' = sign(Q) (8 E (1 + E) r^3 - 2/|Q|^3)
//
// Below |Q| = 2.0, where the closed form loses digits to a vanishing 1 - E
// and Q, the [4/4] continued-fraction Pade rational takes over [estimate:
// error <= 2.2e-14 on L, <= 1.9e-13 on L', <= 1.5e-12 on L'']. Both forms
// are branch-selected per lane when lanes straddle the threshold.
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

    static inline void FromDecay(math::Double2 q, math::Double2 big, math::Double2 e,
                                 math::Double2& l, math::Double2& d1) noexcept
    {
        const math::Double2 aq = math::Abs(q);
        if (aq[0] <= kSeriesBelow && aq[1] <= kSeriesBelow)
        {
            EvalSeries(q, l, d1);
            return;
        }
        const math::Double2 oneMinusE = 1.0 - e;
        const math::Double2 invBoth = 1.0 / (big * oneMinusE);
        const math::Double2 r = invBoth * big;
        const math::Double2 invQ = invBoth * oneMinusE;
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
        const math::Double2 oneMinusE = 1.0 - e;
        const math::Double2 invBoth = 1.0 / (big * oneMinusE);
        const math::Double2 r = invBoth * big;
        const math::Double2 invQ = invBoth * oneMinusE;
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
//   Rk2       midpoint rule (0.27.1's)
//   Rk4       classical Runge-Kutta
//   Nr4, Nr8  implicit trapezoid, F(M) = M - M0 - (dH/2)(g0 + g(H1, M)),
//             solved by Newton's method with the analytic dg/dM, at most 4 or 8
//             steps. A lane stops once two steps are done and its last one was
//             no more than 1e-12 M_s (two is the usual count: the first iterate
//             is a second-order prediction), and the loop ends when both have.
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
    // change while playing does not click. Configure accepts any spec carrying
    // {saturationMs, anhystereticA, coercivityK, reversibilityC} (such as
    // circuits::HysteresisCoreSpec or tape::FormulationSpec).
    // Bias mapping [estimate, as 0.27.1].
    template <typename Spec>
    void Configure(const Spec& spec, double biasLane0 = 0.0, double biasLane1 = 0.0) noexcept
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
    static constexpr double kStateFloor = 1.0e-18;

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
            m = math::FlushTiny(math::Clamp(next, -mLimit_, mLimit_), kStateFloor);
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
            m = math::FlushTiny(math::Clamp(next, -mLimit_, mLimit_), kStateFloor);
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
        const bool slopeNeeded = slopeStale_ || reseat || delta[0] != deltaPrev_[0] || delta[1] != deltaPrev_[1];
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
        m = math::FlushTiny(math::Clamp(next, -mLimit_, mLimit_), kStateFloor);
        // Anything but an exact match (a NaN included) reseats the lane.
        reseat_ = math::SelectGreater(math::Double2::Splat(1.0e-300), math::Abs(m - next), zero, one);
        return m;
    }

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

        const math::Double2 kappa = alphaMsOverA_ * d1;
        const math::Double2 dPhi1 = isActive * oneMinusCSqK_ * delta * (kappa - 1.0) * invDen1 * invDen1;
        const math::Double2 dPhi2 = cAlphaMsOverA2_ * d2;
        const math::Double2 jacobian = math::MulAdd(dPhi1, math::MulAdd(one, math::Double2::Splat(alpha), g), dPhi2) * invDen2;

        const math::Double2 clamped = math::Clamp(g, zero, gMax_);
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
    math::Double2 l0_ = math::Double2::Splat(0.0);
    math::Double2 d0_ = math::Double2::Splat(1.0 / 3.0);
    math::Double2 gLast_ = math::Double2::Splat(0.0);
    math::Double2 trend_ = math::Double2::Splat(0.0);
    math::Double2 deltaPrev_ = math::Double2::Splat(1.0);
    math::Double2 reseat_ = math::Double2::Splat(0.0);
    bool slopeStale_ = true;
    double cachedAlpha_ = 0.015;
};

// Four-lane Float4 Jiles-Atherton ferromagnetic hysteresis (Nr4 implicit trapezoid),
// matching HysteresisPair equations across 4 independent channels with alignof <= 8.
struct HysteresisQuad
{
    double alpha = 0.015;
    double driveScale = 2.8;

    math::Float4 ms = math::Float4::Splat(1.0f);
    math::Float4 a = math::Float4::Splat(0.48f);
    math::Float4 k = math::Float4::Splat(0.22f);
    math::Float4 c = math::Float4::Splat(0.75f);
    math::Float4 outScale = math::Float4::Splat(1.0f);

    math::Float4 m = math::Float4::Splat(0.0f);
    math::Float4 hPrev = math::Float4::Splat(0.0f);

    static constexpr float kSeriesBelow = 2.0f;
    static constexpr float kMaxFieldStep = 6.0f;
    static constexpr int kMaxParts = 8;

    template <typename Spec>
    void Configure(const Spec& spec, float bias0 = 0.0f, float bias1 = 0.0f,
                   float bias2 = 0.0f, float bias3 = 0.0f) noexcept
    {
        const double bias[4] = { bias0, bias1, bias2, bias3 };
        float msL[4], aL[4], kL[4], cL[4], outL[4];
        for (int lane = 0; lane < 4; ++lane)
        {
            const double msv = spec.saturationMs;
            const double av = math::Max(1.0e-4, spec.anhystereticA * math::Max(0.3, 1.0 + 0.30 * bias[lane]));
            const double cv = math::Clamp(spec.reversibilityC + 0.08 * bias[lane], 0.45, 0.92);
            const double kv = spec.coercivityK * math::Max(0.2, 1.0 - 0.25 * bias[lane]) / (1.0 - cv);
            const double chi0 = (cv * msv) / (3.0 * av);
            const double smallSignalSlope = chi0 / math::Max(0.1, 1.0 - alpha * chi0);
            msL[lane] = static_cast<float>(msv);
            aL[lane] = static_cast<float>(av);
            cL[lane] = static_cast<float>(cv);
            kL[lane] = static_cast<float>(kv);
            outL[lane] = static_cast<float>(1.0 / (driveScale * smallSignalSlope));
        }
        const bool moved = (aL[0] != a[0] || aL[1] != a[1] || aL[2] != a[2] || aL[3] != a[3]
                            || static_cast<float>(alpha) != alphaF_);
        if (moved || msL[0] != ms[0] || msL[1] != ms[1] || msL[2] != ms[2] || msL[3] != ms[3]
            || kL[0] != k[0] || kL[1] != k[1] || kL[2] != k[2] || kL[3] != k[3]
            || cL[0] != c[0] || cL[1] != c[1] || cL[2] != c[2] || cL[3] != c[3])
            slopeStale_ = true;

        ms = math::Float4::Load(msL);
        a = math::Float4::Load(aL);
        k = math::Float4::Load(kL);
        c = math::Float4::Load(cL);
        outScale = math::Float4::Load(outL);

        alphaF_ = static_cast<float>(alpha);
        const math::Float4 one = math::Float4::Splat(1.0f);
        invA_ = one / a;
        msOverA_ = ms * invA_;
        oneMinusC_ = one - c;
        oneMinusCK_ = oneMinusC_ * k;
        oneMinusCSqK_ = oneMinusC_ * oneMinusCK_;
        alphaMsOverA_ = msOverA_ * alphaF_;
        cAlphaMsOverA2_ = c * msOverA_ * invA_ * alphaF_;
        gMax_ = msOverA_ * 4.0f;
        mLimit_ = ms * 1.25f;
        stepTol_ = ms * 1.0e-6f;
        firstStepTol_ = ms * 2.0e-5f;
        if (moved)
            EvaluateLangevin((hPrev + m * alphaF_) * invA_, l0_, d0_);
    }

    void Reset() noexcept
    {
        m = math::Float4::Splat(0.0f);
        hPrev = math::Float4::Splat(0.0f);
        l0_ = math::Float4::Splat(0.0f);
        d0_ = math::Float4::Splat(1.0f / 3.0f);
        gLast_ = math::Float4::Splat(0.0f);
        trend_ = math::Float4::Splat(0.0f);
        deltaPrev_ = math::Float4::Splat(1.0f);
        reseat_ = math::Float4::Splat(0.0f);
        slopeStale_ = true;
    }

    inline math::Float4 Process(math::Float4 x) noexcept
    {
        if (math::AnyMagBitsExceed(x, 0x7f7fffffu))
        {
            const math::Int4 fin = (math::BitsOf(x) & math::UInt4::Splat(0x7fffffffu)) < math::UInt4::Splat(0x7f800000u);
            x = math::Select(fin, x, math::Float4::Splat(0.0f));
        }
        const math::Float4 h = x * static_cast<float>(driveScale);
        const math::Float4 span = math::Abs(h - hPrev) * invA_;
        if (span[0] <= kMaxFieldStep && span[1] <= kMaxFieldStep
            && span[2] <= kMaxFieldStep && span[3] <= kMaxFieldStep)
            return Advance(h);

        int parts[4];
        int most = 1;
        for (int l = 0; l < 4; ++l)
        {
            parts[l] = PartsFor(span[l]);
            if (parts[l] > most)
                most = parts[l];
        }
        const math::Float4 start = hPrev;
        const math::Float4 whole = h - hPrev;
        const math::Float4 invParts = math::Float4::Of(
            1.0f / static_cast<float>(parts[0]), 1.0f / static_cast<float>(parts[1]),
            1.0f / static_cast<float>(parts[2]), 1.0f / static_cast<float>(parts[3]));
        const math::Float4 fParts = math::Float4::Of(
            static_cast<float>(parts[0]), static_cast<float>(parts[1]),
            static_cast<float>(parts[2]), static_cast<float>(parts[3]));

        for (int i = 1; i <= most; ++i)
        {
            const math::Float4 fi = math::Float4::Splat(static_cast<float>(i));
            const math::Int4 arrived = fi > fParts;
            const math::Int4 last = fi >= fParts;
            const math::Float4 target = math::Select(last, h, math::MulAdd(start, whole, fi * invParts));
            const math::Float4 keep[8] = { m, hPrev, l0_, d0_, gLast_, trend_, deltaPrev_, reseat_ };
            Advance(target);
            m = math::Select(arrived, keep[0], m);
            hPrev = math::Select(arrived, keep[1], hPrev);
            l0_ = math::Select(arrived, keep[2], l0_);
            d0_ = math::Select(arrived, keep[3], d0_);
            gLast_ = math::Select(arrived, keep[4], gLast_);
            trend_ = math::Select(arrived, keep[5], trend_);
            deltaPrev_ = math::Select(arrived, keep[6], deltaPrev_);
            reseat_ = math::Select(arrived, keep[7], reseat_);
        }
        return m;
    }

private:
    static constexpr float kStateFloor = 1.0e-18f;

    static int PartsFor(float span) noexcept
    {
        if (!(span > 0.0f))
            return 1;
        if (span >= (kMaxParts - 1) * kMaxFieldStep)
            return kMaxParts;
        return static_cast<int>(span / kMaxFieldStep) + 1;
    }

    static math::Float4 ExpNeg2Fast4(math::Float4 big) noexcept
    {
        const math::Float4 mClamped = math::Min(big, math::Float4::Splat(40.0f));
        const math::Float4 u = mClamped * (-2.88539008f); // -2 / ln(2) in [-115.42, 0]
        const math::Int4 k = math::ToInt4(u - 0.5f);
        const math::Float4 f = u - math::ToFloat4(k);
        const math::Float4 p = math::MulAdd(math::Float4::Splat(1.0f), f,
            math::MulAdd(math::Float4::Splat(0.69314718f), f,
            math::MulAdd(math::Float4::Splat(0.24022651f), f,
            math::MulAdd(math::Float4::Splat(0.05550411f), f,
            math::MulAdd(math::Float4::Splat(0.00961813f), f, f * 0.00133336f)))));
        const math::UInt4 pow2k = math::AsUInt4((k + 127) << 23);
        return math::Float4FromBits(pow2k) * p;
    }

    static void EvalSeries(math::Float4 q, math::Float4& l, math::Float4& d1) noexcept
    {
        const math::Float4 s = q * q;
        const math::Float4 s2 = s * s;
        const math::Float4 n01 = math::MulAdd(math::Float4::Splat(3.3333333e-1f), s, math::Float4::Splat(2.4561404e-2f));
        const math::Float4 n23 = math::MulAdd(math::Float4::Splat(4.4228218e-4f), s, math::Float4::Splat(2.1841095e-6f));
        const math::Float4 num = math::MulAdd(n01, s2, math::MulAdd(n23, s2, math::Float4::Splat(1.5273493e-9f)));

        const math::Float4 d01 = math::MulAdd(math::Float4::Splat(1.0f), s, math::Float4::Splat(1.4035088e-1f));
        const math::Float4 d23 = math::MulAdd(math::Float4::Splat(4.3343653e-3f), s, math::Float4::Splat(3.9313971e-5f));
        const math::Float4 den = math::MulAdd(d01, s2, math::MulAdd(d23, s2, math::Float4::Splat(8.4004212e-8f)));

        const math::Float4 np01 = math::MulAdd(math::Float4::Splat(2.4561404e-2f), s, math::Float4::Splat(2.0f * 4.4228218e-4f));
        const math::Float4 np23 = math::MulAdd(math::Float4::Splat(3.0f * 2.1841095e-6f), s, math::Float4::Splat(4.0f * 1.5273493e-9f));
        const math::Float4 numP = math::MulAdd(np01, s2, np23);

        const math::Float4 dp01 = math::MulAdd(math::Float4::Splat(1.4035088e-1f), s, math::Float4::Splat(2.0f * 4.3343653e-3f));
        const math::Float4 dp23 = math::MulAdd(math::Float4::Splat(3.0f * 3.9313971e-5f), s, math::Float4::Splat(4.0f * 8.4004212e-8f));
        const math::Float4 denP = math::MulAdd(dp01, s2, dp23);

        const math::Float4 invD = math::Float4::Splat(1.0f) / den;
        const math::Float4 r = num * invD;
        const math::Float4 rp = math::MulSub(numP * den, num, denP) * (invD * invD);
        l = q * r;
        d1 = math::MulAdd(r, s * 2.0f, rp);
    }

    static void EvalSeries(math::Float4 q, math::Float4& l, math::Float4& d1, math::Float4& d2) noexcept
    {
        const math::Float4 aq = math::Abs(q);
        if (aq[0] <= 1.0e-4f && aq[1] <= 1.0e-4f && aq[2] <= 1.0e-4f && aq[3] <= 1.0e-4f)
        {
            l = q * (1.0f / 3.0f);
            d1 = math::Float4::Splat(1.0f / 3.0f);
            d2 = q * (-2.0f / 15.0f);
            return;
        }
        const math::Float4 s = q * q;
        const math::Float4 s2 = s * s;
        const math::Float4 n01 = math::MulAdd(math::Float4::Splat(3.3333333e-1f), s, math::Float4::Splat(2.4561404e-2f));
        const math::Float4 n23 = math::MulAdd(math::Float4::Splat(4.4228218e-4f), s, math::Float4::Splat(2.1841095e-6f));
        const math::Float4 num = math::MulAdd(n01, s2, math::MulAdd(n23, s2, math::Float4::Splat(1.5273493e-9f)));

        const math::Float4 d01 = math::MulAdd(math::Float4::Splat(1.0f), s, math::Float4::Splat(1.4035088e-1f));
        const math::Float4 d23 = math::MulAdd(math::Float4::Splat(4.3343653e-3f), s, math::Float4::Splat(3.9313971e-5f));
        const math::Float4 den = math::MulAdd(d01, s2, math::MulAdd(d23, s2, math::Float4::Splat(8.4004212e-8f)));

        const math::Float4 np01 = math::MulAdd(math::Float4::Splat(2.4561404e-2f), s, math::Float4::Splat(2.0f * 4.4228218e-4f));
        const math::Float4 np23 = math::MulAdd(math::Float4::Splat(3.0f * 2.1841095e-6f), s, math::Float4::Splat(4.0f * 1.5273493e-9f));
        const math::Float4 numP = math::MulAdd(np01, s2, np23);

        const math::Float4 dp01 = math::MulAdd(math::Float4::Splat(1.4035088e-1f), s, math::Float4::Splat(2.0f * 4.3343653e-3f));
        const math::Float4 dp23 = math::MulAdd(math::Float4::Splat(3.0f * 3.9313971e-5f), s, math::Float4::Splat(4.0f * 8.4004212e-8f));
        const math::Float4 denP = math::MulAdd(dp01, s2, dp23);

        const math::Float4 numPP = math::MulAdd(
            math::Float4::Splat(2.0f * 4.4228218e-4f), s,
            math::MulAdd(math::Float4::Splat(6.0f * 2.1841095e-6f), s, math::Float4::Splat(12.0f * 1.5273493e-9f)));
        const math::Float4 denPP = math::MulAdd(
            math::Float4::Splat(2.0f * 4.3343653e-3f), s,
            math::MulAdd(math::Float4::Splat(6.0f * 3.9313971e-5f), s, math::Float4::Splat(12.0f * 8.4004212e-8f)));

        const math::Float4 invD = math::Float4::Splat(1.0f) / den;
        const math::Float4 invD2 = invD * invD;
        const math::Float4 r = num * invD;
        const math::Float4 w = math::MulSub(numP * den, num, denP);
        const math::Float4 wp = math::MulSub(numPP * den, num, denPP);
        const math::Float4 rp = w * invD2;
        const math::Float4 rpp = math::MulSub(wp * den, w * 2.0f, denP) * (invD2 * invD);

        l = q * r;
        d1 = math::MulAdd(r, s * 2.0f, rp);
        d2 = (q * 2.0f) * math::MulAdd(rp * 3.0f, s * 2.0f, rpp);
    }

    static void EvaluateLangevin(math::Float4 q, math::Float4& l, math::Float4& d1) noexcept
    {
        const math::Float4 aq = math::Abs(q);
        if (aq[0] <= kSeriesBelow && aq[1] <= kSeriesBelow && aq[2] <= kSeriesBelow && aq[3] <= kSeriesBelow)
        {
            EvalSeries(q, l, d1);
            return;
        }
        const math::Float4 big = math::Max(aq, math::Float4::Splat(kSeriesBelow));
        const math::Float4 e = ExpNeg2Fast4(big);
        const math::Float4 oneMinusE = 1.0f - e;
        const math::Float4 invBoth = math::Float4::Splat(1.0f) / (big * oneMinusE);
        const math::Float4 r = invBoth * big;
        const math::Float4 invQ = invBoth * oneMinusE;
        const math::Float4 er2 = e * r * r;
        const math::Float4 closedL = math::Copysign((1.0f + e) * r - invQ, q);
        const math::Float4 closedD1 = math::MulSub(invQ * invQ, math::Float4::Splat(4.0f), er2);
        if (aq[0] > kSeriesBelow && aq[1] > kSeriesBelow && aq[2] > kSeriesBelow && aq[3] > kSeriesBelow)
        {
            l = closedL;
            d1 = closedD1;
            return;
        }
        math::Float4 sL, sD1;
        EvalSeries(q, sL, sD1);
        const math::Int4 useClosed = aq > math::Float4::Splat(kSeriesBelow);
        l = math::Select(useClosed, closedL, sL);
        d1 = math::Select(useClosed, closedD1, sD1);
    }

    static void FromDecay(math::Float4 q, math::Float4 big, math::Float4 e,
                          math::Float4& l, math::Float4& d1, math::Float4& d2) noexcept
    {
        const math::Float4 aq = math::Abs(q);
        if (aq[0] <= kSeriesBelow && aq[1] <= kSeriesBelow && aq[2] <= kSeriesBelow && aq[3] <= kSeriesBelow)
        {
            EvalSeries(q, l, d1, d2);
            return;
        }
        const math::Float4 oneMinusE = 1.0f - e;
        const math::Float4 invBoth = math::Float4::Splat(1.0f) / (big * oneMinusE);
        const math::Float4 r = invBoth * big;
        const math::Float4 invQ = invBoth * oneMinusE;
        const math::Float4 er2 = e * r * r;
        const math::Float4 closedL = math::Copysign((1.0f + e) * r - invQ, q);
        const math::Float4 closedD1 = math::MulSub(invQ * invQ, math::Float4::Splat(4.0f), er2);
        const math::Float4 closedD2 = math::Copysign(math::Float4::Splat(1.0f), q)
                                    * math::MulSub(er2 * r * (1.0f + e) * 8.0f, invQ * invQ * 2.0f, invQ);
        if (aq[0] > kSeriesBelow && aq[1] > kSeriesBelow && aq[2] > kSeriesBelow && aq[3] > kSeriesBelow)
        {
            l = closedL;
            d1 = closedD1;
            d2 = closedD2;
            return;
        }
        math::Float4 sL, sD1, sD2;
        EvalSeries(q, sL, sD1, sD2);
        const math::Int4 useClosed = aq > math::Float4::Splat(kSeriesBelow);
        l = math::Select(useClosed, closedL, sL);
        d1 = math::Select(useClosed, closedD1, sD1);
        d2 = math::Select(useClosed, closedD2, sD2);
    }

    static math::Float4 HeldDenominator(math::Float4 den, math::Float4 delta) noexcept
    {
        const math::Float4 floor = math::Float4::Splat(1.0e-5f);
        return math::Select(floor > math::Abs(den), math::Copysign(floor, delta), den);
    }

    math::Float4 SlopeFrom(math::Float4 l, math::Float4 d1, math::Float4 mVal, math::Float4 delta) const noexcept
    {
        const math::Float4 zero = math::Float4::Splat(0.0f);
        const math::Float4 one = math::Float4::Splat(1.0f);
        const math::Float4 diff = math::MulSub(ms * l, one, mVal);
        const math::Float4 den1 = HeldDenominator(math::MulSub(oneMinusCK_ * delta, math::Float4::Splat(alphaF_), diff), delta);
        const math::Float4 phi2 = c * msOverA_ * d1;
        const math::Float4 den2 = math::MulSub(one, math::Float4::Splat(alphaF_), phi2);
        const math::Float4 isActive = math::Select((delta * diff) > zero, one, zero);
        const math::Float4 inv12 = one / (den1 * den2);
        const math::Float4 invDen1 = inv12 * den2;
        const math::Float4 invDen2 = inv12 * den1;
        const math::Float4 g = (isActive * oneMinusC_ * diff * invDen1 + phi2) * invDen2;
        return math::Clamp(g, zero, gMax_);
    }

    math::Float4 SlopeAndJacobianFrom(math::Float4 l, math::Float4 d1, math::Float4 d2, math::Float4 mVal,
                                      math::Float4 delta, math::Float4& dgdm) const noexcept
    {
        const math::Float4 zero = math::Float4::Splat(0.0f);
        const math::Float4 one = math::Float4::Splat(1.0f);
        const math::Float4 diff = math::MulSub(ms * l, one, mVal);
        const math::Float4 den1 = HeldDenominator(math::MulSub(oneMinusCK_ * delta, math::Float4::Splat(alphaF_), diff), delta);
        const math::Float4 phi2 = c * msOverA_ * d1;
        const math::Float4 den2 = math::MulSub(one, math::Float4::Splat(alphaF_), phi2);
        const math::Float4 isActive = math::Select((delta * diff) > zero, one, zero);
        const math::Float4 inv12 = one / (den1 * den2);
        const math::Float4 invDen1 = inv12 * den2;
        const math::Float4 invDen2 = inv12 * den1;
        const math::Float4 g = (isActive * oneMinusC_ * diff * invDen1 + phi2) * invDen2;

        const math::Float4 kappa = alphaMsOverA_ * d1;
        const math::Float4 dPhi1 = isActive * oneMinusCSqK_ * delta * (kappa - 1.0f) * invDen1 * invDen1;
        const math::Float4 dPhi2 = cAlphaMsOverA2_ * d2;
        const math::Float4 jacobian = math::MulAdd(dPhi1, math::MulAdd(one, math::Float4::Splat(alphaF_), g), dPhi2) * invDen2;

        const math::Float4 clamped = math::Clamp(g, zero, gMax_);
        const math::Int4 inside = (g > zero) & (gMax_ > g);
        dgdm = math::Select(inside, jacobian, zero);
        return clamped;
    }

    math::Float4 Advance(math::Float4 h) noexcept
    {
        const math::Float4 zero = math::Float4::Splat(0.0f);
        const math::Float4 one = math::Float4::Splat(1.0f);
        const math::Float4 dh = h - hPrev;
        const math::Float4 delta = math::Select(zero > dh, math::Float4::Splat(-1.0f), one);

        if (dh[0] == 0.0f && dh[1] == 0.0f && dh[2] == 0.0f && dh[3] == 0.0f
            && !slopeStale_ && reseat_[0] == 0.0f && reseat_[1] == 0.0f
            && reseat_[2] == 0.0f && reseat_[3] == 0.0f
            && delta[0] == deltaPrev_[0] && delta[1] == deltaPrev_[1]
            && delta[2] == deltaPrev_[2] && delta[3] == deltaPrev_[3])
        {
            trend_ = zero;
            return m;
        }

        const math::Float4 halfDh = dh * 0.5f;
        math::Float4 g0 = gLast_;
        const bool reseatAny = (reseat_[0] != 0.0f || reseat_[1] != 0.0f
                                || reseat_[2] != 0.0f || reseat_[3] != 0.0f);
        const bool slopeNeeded = slopeStale_ || reseatAny
                              || delta[0] != deltaPrev_[0] || delta[1] != deltaPrev_[1]
                              || delta[2] != deltaPrev_[2] || delta[3] != deltaPrev_[3];
        if (slopeNeeded)
        {
            math::Int4 keptMask = slopeStale_ ? math::Int4::Splat(0) : ((delta * deltaPrev_) > zero);
            if (reseatAny)
            {
                math::Float4 lFresh, d1Fresh;
                EvaluateLangevin((hPrev + m * alphaF_) * invA_, lFresh, d1Fresh);
                const math::Int4 rMask = reseat_ > zero;
                l0_ = math::Select(rMask, lFresh, l0_);
                d0_ = math::Select(rMask, d1Fresh, d0_);
                keptMask = keptMask & (~rMask);
                reseat_ = zero;
            }
            const math::Float4 fresh = SlopeFrom(l0_, d0_, m, delta);
            g0 = math::Select(keptMask, gLast_, fresh);
            trend_ = math::Select(keptMask, trend_, zero);
            slopeStale_ = false;
        }

        const math::Float4 g1 = math::Clamp(math::MulAdd(g0, trend_, dh), zero, gMax_);
        math::Float4 next = math::MulAdd(m, halfDh, g0 + g1);

        const math::Float4 far = math::Float4::Splat(1.0e-4f);
        const math::Float4 seriesEdge = math::Float4::Splat(kSeriesBelow);
        math::Float4 g = g0, dgdm = zero, d2 = zero, lastStep = zero;
        math::Float4 big = zero, e = zero;
        math::Int4 open = math::Int4::Splat(-1);
        bool haveDecay = false;

        for (int i = 0; i < 4; ++i)
        {
            const math::Float4 q = (h + next * alphaF_) * invA_;
            const math::Float4 aq = math::Abs(q);
            math::Float4 lNow, d1Now, d2Now, dgdmNow;
            if (aq[0] <= kSeriesBelow && aq[1] <= kSeriesBelow && aq[2] <= kSeriesBelow && aq[3] <= kSeriesBelow)
            {
                EvalSeries(q, lNow, d1Now, d2Now);
            }
            else
            {
                const math::Float4 bigNow = math::Max(aq, seriesEdge);
                const math::Float4 d = bigNow - big;
                const math::Float4 carried = e * math::MulSub(one, d * 2.0f, math::MulSub(one, d, math::MulSub(one, d, math::Float4::Splat(2.0f / 3.0f))));
                if (!haveDecay)
                    e = ExpNeg2Fast4(bigNow);
                else if (math::Abs(d[0]) <= 1.0e-4f && math::Abs(d[1]) <= 1.0e-4f
                         && math::Abs(d[2]) <= 1.0e-4f && math::Abs(d[3]) <= 1.0e-4f)
                    e = carried;
                else
                    e = math::Select(math::Abs(d) > far, ExpNeg2Fast4(bigNow), carried);
                big = bigNow;
                haveDecay = true;
                FromDecay(q, big, e, lNow, d1Now, d2Now);
            }
            const math::Float4 gNow = SlopeAndJacobianFrom(lNow, d1Now, d2Now, next, delta, dgdmNow);
            const math::Float4 f = math::MulSub(next - m, halfDh, g0 + gNow);
            const math::Float4 fp = math::Max(math::MulSub(one, halfDh, dgdmNow), math::Float4::Splat(0.25f));
            const math::Float4 step = f / fp;

            l0_ = math::Select(open, lNow, l0_);
            d0_ = math::Select(open, d1Now, d0_);
            d2 = math::Select(open, d2Now, d2);
            g = math::Select(open, gNow, g);
            dgdm = math::Select(open, dgdmNow, dgdm);
            lastStep = math::Select(open, step, lastStep);
            next = math::Select(open, next - step, next);
            const math::Float4 tol = (i == 0) ? firstStepTol_ : stepTol_;
            open = open & (math::Abs(step) > tol);
            if (!math::AnyTrue(open))
                break;
        }

        const math::Float4 shift = lastStep * invA_ * alphaF_;
        l0_ = math::MulSub(l0_, d0_, shift);
        d0_ = math::MulSub(d0_, d2, shift);
        g = math::Clamp(math::MulSub(g, dgdm, lastStep), zero, gMax_);

        const math::Int4 movedMask = math::Abs(dh) > math::Float4::Splat(1.0e-6f);
        trend_ = math::Select(movedMask, (g - g0) / math::Select(movedMask, dh, one), zero);
        gLast_ = g;
        deltaPrev_ = delta;
        hPrev = h;
        m = math::FlushTiny(math::Clamp(next, -mLimit_, mLimit_), kStateFloor);
        reseat_ = math::Select(math::Float4::Splat(1.0e-30f) > math::Abs(m - next), zero, one);
        return m;
    }

    float alphaF_ = 0.015f;
    math::Float4 invA_ = math::Float4::Splat(1.0f / 0.48f);
    math::Float4 msOverA_ = math::Float4::Splat(1.0f / 0.48f);
    math::Float4 oneMinusC_ = math::Float4::Splat(0.25f);
    math::Float4 oneMinusCK_ = math::Float4::Splat(0.25f * 0.22f);
    math::Float4 oneMinusCSqK_ = math::Float4::Splat(0.25f * 0.25f * 0.22f);
    math::Float4 alphaMsOverA_ = math::Float4::Splat(0.015f / 0.48f);
    math::Float4 cAlphaMsOverA2_ = math::Float4::Splat(0.75f * 0.015f / (0.48f * 0.48f));
    math::Float4 gMax_ = math::Float4::Splat(4.0f / 0.48f);
    math::Float4 mLimit_ = math::Float4::Splat(1.25f);
    math::Float4 stepTol_ = math::Float4::Splat(1.0e-6f);
    math::Float4 firstStepTol_ = math::Float4::Splat(2.0e-5f);
    math::Float4 l0_ = math::Float4::Splat(0.0f);
    math::Float4 d0_ = math::Float4::Splat(1.0f / 3.0f);
    math::Float4 gLast_ = math::Float4::Splat(0.0f);
    math::Float4 trend_ = math::Float4::Splat(0.0f);
    math::Float4 deltaPrev_ = math::Float4::Splat(1.0f);
    math::Float4 reseat_ = math::Float4::Splat(0.0f);
    bool slopeStale_ = true;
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
// 2x internally sub-stepped trapezoidal Newton solve; exactly zero at rest.
struct IronPair
{
    static constexpr double kDefaultZeroVuPeak = 0.12589254117941673; // 10^(-18 / 20)
    static constexpr double kSignalFloor = 1.0e-30;

    void Configure(const IronSpec& spec, double fs, double driveDb, int newtonIterations = 2,
                   double zeroVuPeak = kDefaultZeroVuPeak) noexcept
    {
        present_ = spec.present;
        iterations_ = math::Clamp(newtonIterations, 1, 4);
        h_ = 0.25 / math::Max(1.0, fs);
        wc_ = math::kTwoPi * spec.cornerHz;
        beta_ = spec.cubic;
        u0_ = spec.offset;
        const double phi = zeroVuPeak * math::DecibelsToGain(spec.kneeVuAt30Hz - driveDb)
                         / (math::kTwoPi * 30.0);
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
        if (!math::IsFinite(x[0]) || !math::IsFinite(x[1]))
            x = math::Double2::Of(math::IsFinite(x[0]) ? x[0] : 0.0,
                                  math::IsFinite(x[1]) ? x[1] : 0.0);
        if (!math::IsFinite(xPrev_[0]) || !math::IsFinite(xPrev_[1]))
            xPrev_ = math::Double2::Of(math::IsFinite(xPrev_[0]) ? xPrev_[0] : 0.0,
                                       math::IsFinite(xPrev_[1]) ? xPrev_[1] : 0.0);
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
        math::Double2 xPrev = math::Double2::Of(math::IsFinite(xPrev_[0]) ? xPrev_[0] : 0.0,
                                                math::IsFinite(xPrev_[1]) ? xPrev_[1] : 0.0);
        math::Double2 s = math::Double2::Of(math::IsFinite(s_[0]) ? s_[0] : 0.0,
                                            math::IsFinite(s_[1]) ? s_[1] : 0.0);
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
            math::Double2 y = math::MulSub(x, math::Double2::Splat(wcPhi), evalMag(u));
            math::Double2 nextS = math::MulAdd(u, math::Double2::Splat(hInvPhi), y);
            if (!math::IsFinite(u[0]) || !math::IsFinite(u[1])
                || !math::IsFinite(y[0]) || !math::IsFinite(y[1])
                || !math::IsFinite(nextS[0]) || !math::IsFinite(nextS[1]))
            {
                const bool ok0 = math::IsFinite(u[0]) && math::IsFinite(y[0]) && math::IsFinite(nextS[0]);
                const bool ok1 = math::IsFinite(u[1]) && math::IsFinite(y[1]) && math::IsFinite(nextS[1]);
                u = math::Double2::Of(ok0 ? u[0] : 0.0, ok1 ? u[1] : 0.0);
                y = math::Double2::Of(ok0 ? y[0] : 0.0, ok1 ? y[1] : 0.0);
                nextS = math::Double2::Of(ok0 ? nextS[0] : 0.0, ok1 ? nextS[1] : 0.0);
            }
            s = nextS;
            peakU = math::Max(math::Abs(u), peakU);
            return y;
        };

        for (int i = 0; i < count; ++i)
        {
            math::Double2 x = io[i];
            if (!math::IsFinite(x[0]) || !math::IsFinite(x[1]))
                x = math::Double2::Of(math::IsFinite(x[0]) ? x[0] : 0.0,
                                      math::IsFinite(x[1]) ? x[1] : 0.0);
            const math::Double2 xMid = (xPrev + x) * 0.5;
            xPrev = x;
            (void)substep(xMid);
            io[i] = substep(x);
        }
        xPrev_ = xPrev;
        s_ = math::Double2::Of(math::IsFinite(s[0]) ? math::FlushTiny(s[0], kSignalFloor) : 0.0,
                               math::IsFinite(s[1]) ? math::FlushTiny(s[1], kSignalFloor) : 0.0);
        fluxNorm_ = math::Max(peakU[0], peakU[1]);
        if (!math::IsFinite(fluxNorm_))
            fluxNorm_ = 0.0;
        peakFlux = math::IsFinite(peakFlux) ? math::Max(fluxNorm_, peakFlux) : fluxNorm_;
    }

private:
    inline math::Double2 Step(math::Double2 x) noexcept
    {
        if (!math::IsFinite(s_[0]) || !math::IsFinite(s_[1]))
            s_ = math::Double2::Of(math::IsFinite(s_[0]) ? s_[0] : 0.0,
                                   math::IsFinite(s_[1]) ? s_[1] : 0.0);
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
        math::Double2 y = math::MulSub(x, math::Double2::Splat(wc_ * phi_), Magnetising(u));
        math::Double2 nextS = math::MulAdd(u, math::Double2::Splat(h_ * invPhi_), y);
        if (!math::IsFinite(u[0]) || !math::IsFinite(u[1])
            || !math::IsFinite(y[0]) || !math::IsFinite(y[1])
            || !math::IsFinite(nextS[0]) || !math::IsFinite(nextS[1]))
        {
            const bool ok0 = math::IsFinite(u[0]) && math::IsFinite(y[0]) && math::IsFinite(nextS[0]);
            const bool ok1 = math::IsFinite(u[1]) && math::IsFinite(y[1]) && math::IsFinite(nextS[1]);
            u = math::Double2::Of(ok0 ? u[0] : 0.0, ok1 ? u[1] : 0.0);
            y = math::Double2::Of(ok0 ? y[0] : 0.0, ok1 ? y[1] : 0.0);
            nextS = math::Double2::Of(ok0 ? nextS[0] : 0.0, ok1 ? nextS[1] : 0.0);
        }
        s_ = math::FlushTiny(nextS, kSignalFloor);
        fluxNorm_ = math::Max(math::Abs(u[0]), math::Abs(u[1]));
        return y;
    }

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

} // namespace protocodus::dsp::circuits
