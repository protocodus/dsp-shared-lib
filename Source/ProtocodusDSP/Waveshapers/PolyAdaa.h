#pragma once

// PolyADAA: High-order Lagrange-interpolated Antiderivative Antialiasing with
// Gauss-Legendre numerical quadrature and Chebyshev polynomial fitting.
//
// Acoustic & mathematical basis [reported]:
//   Gabrielli, L., and Squartini, S., "PolyADAA: Improving Aliasing Reduction
//   in Memoryless Nonlinearities Using Lagrange Interpolation and Polynomial
//   Approximation", Proc. 29th Int. Conf. on Digital Audio Effects (DAFx26),
//   Cambridge, MA, Sept. 2026 (building on Gabrielli & Squartini, DAFx25).
//   Archive: https://www.dafx.de/paper-archive/2026/
//
//   Classical ADAA1/ADAA2 reconstructs the discrete input signal x[n] as a
//   piecewise-linear continuous waveform, capping alias rejection due to linear
//   interpolation images and suffering from catastrophic 0/0 cancellation
//   when adjacent samples are nearly equal.
//   PolyADAA uses:
//     1) Higher-order local Lagrange interpolation p(t) over t in [0, 1]
//        (Quadratic3 or centered Cubic4 stencil, integrating [x[n-2], x[n-1]]),
//     2) Optional Chebyshev polynomial surrogate f_N(x) evaluated by Clenshaw
//        recurrence (branchless, libm-free, SIMD-friendly),
//     3) Exact Gauss-Legendre quadrature (4-, 6-, or 8-point) over [0, 1]
//        integrating f(p(t)) against a boxcar (1.5-sample group delay) or
//        triangular Bartlett kernel centered on x[n-2] (exact 2.0-sample
//        linear-phase delay when useDroopCompensation == false; additional
//        causal IIR phase when useDroopCompensation == true).
//   Because quadrature never divides by (x[n] - x[n-1]), there is zero
//   numerical singularity on DC or flat segments, and cubic reconstruction
//   drastically lowers the aliasing floor at 1x or 2x oversampling.
//
// Real-time invariants:
//   - Header-only C++17, zero <cmath>/<cstring>/<vector>, alignof <= 8.
//   - Zero heap allocations; O(1) Reset(); NaN/Inf safe.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"
#include "ProtocodusDSP/Waveshapers/AdaaShaper.h"

#include <array>
#include <cstddef>

namespace protocodus::dsp::waveshapers {

// Setup-fitted Chebyshev polynomial approximation of an arbitrary memoryless
// function f(x) over [-xMax, xMax], evaluated at runtime via Clenshaw
// recurrence in scalar double or packed Double2.
template <std::size_t MaxDegree = 15>
class ChebyshevPoly
{
    static_assert(MaxDegree >= 1 && MaxDegree <= 63,
                  "ChebyshevPoly MaxDegree must lie in [1, 63]");

public:
    static constexpr std::size_t kMaxDegree = MaxDegree;

    template <typename Fn>
    void Fit(Fn&& fn, double xMax, std::size_t degree = MaxDegree, bool clampBeyondRange = true) noexcept
    {
        xMax_ = (math::IsFinite(xMax) && xMax > 1.0e-12) ? xMax : 1.0;
        invXMax_ = 1.0 / xMax_;
        degree_ = math::Clamp(degree, std::size_t { 1 }, MaxDegree);
        clampBeyond_ = clampBeyondRange;

        const std::size_t nNodes = degree_ + 1u;
        std::array<double, MaxDegree + 1> samples {};
        for (std::size_t k = 0; k < nNodes; ++k)
        {
            const double angle = math::kPi * (static_cast<double>(k) + 0.5) / static_cast<double>(nNodes);
            const double u = math::Cos(angle);
            const double y = static_cast<double>(fn(u * xMax_));
            samples[k] = math::IsFinite(y) ? y : 0.0;
        }

        const double scale = 2.0 / static_cast<double>(nNodes);
        for (std::size_t j = 0; j <= degree_; ++j)
        {
            double sum = 0.0;
            for (std::size_t k = 0; k < nNodes; ++k)
            {
                const double angle = math::kPi * static_cast<double>(j) * (static_cast<double>(k) + 0.5) / static_cast<double>(nNodes);
                sum += samples[k] * math::Cos(angle);
            }
            coeffs_[j] = sum * scale;
        }
        coeffs_[0] *= 0.5;

        clampBeyond_ = false;
        const double edgeHi = Evaluate(xMax_);
        const double edgeLo = Evaluate(-xMax_);
        edgeValHi_ = edgeHi;
        edgeValLo_ = edgeLo;
        clampBeyond_ = clampBeyondRange;
        prepared_ = true;
    }

    double Evaluate(double x) const noexcept
    {
        if (!math::IsFinite(x))
            return 0.0;
        if (clampBeyond_)
        {
            if (x >= xMax_)
                return edgeValHi_;
            if (x <= -xMax_)
                return edgeValLo_;
        }
        const double u = math::Clamp(x * invXMax_, -1.0, 1.0);
        const double twoU = 2.0 * u;
        double b1 = 0.0;
        double b2 = 0.0;
        for (std::size_t k = degree_; k >= 1; --k)
        {
            const double b0 = coeffs_[k] + twoU * b1 - b2;
            b2 = b1;
            b1 = b0;
        }
        return coeffs_[0] + u * b1 - b2;
    }

    math::Double2 EvaluatePair(math::Double2 x) const noexcept
    {
        if (!math::IsFinite(x[0]) || !math::IsFinite(x[1]))
            return math::Double2::Of(Evaluate(x[0]), Evaluate(x[1]));

        math::Double2 u = math::Clamp(x * invXMax_, -1.0, 1.0);
        const math::Double2 twoU = math::Double2::Splat(2.0) * u;
        math::Double2 b1 = math::Double2::Splat(0.0);
        math::Double2 b2 = math::Double2::Splat(0.0);
        for (std::size_t k = degree_; k >= 1; --k)
        {
            const math::Double2 b0 = math::Double2::Splat(coeffs_[k]) + twoU * b1 - b2;
            b2 = b1;
            b1 = b0;
        }
        math::Double2 res = math::Double2::Splat(coeffs_[0]) + u * b1 - b2;
        if (clampBeyond_)
        {
            const double r0 = (x[0] >= xMax_) ? edgeValHi_ : ((x[0] <= -xMax_) ? edgeValLo_ : res[0]);
            const double r1 = (x[1] >= xMax_) ? edgeValHi_ : ((x[1] <= -xMax_) ? edgeValLo_ : res[1]);
            res = math::Double2::Of(r0, r1);
        }
        return res;
    }

    bool IsPrepared() const noexcept { return prepared_; }
    std::size_t Degree() const noexcept { return degree_; }
    double Range() const noexcept { return xMax_; }

    double operator()(double x) const noexcept { return Evaluate(x); }
    math::Double2 operator()(math::Double2 x) const noexcept { return EvaluatePair(x); }

private:
    std::array<double, MaxDegree + 1> coeffs_ {};
    double xMax_ = 1.0;
    double invXMax_ = 1.0;
    double edgeValHi_ = 0.0;
    double edgeValLo_ = 0.0;
    std::size_t degree_ = 1;
    bool clampBeyond_ = true;
    bool prepared_ = false;
};

enum class PolyAdaaOrder
{
    Quadratic3, // 3-point Lagrange over [-1, 0, 1] (lookahead 1, interval [x[n-2], x[n-1]])
    Cubic4      // 4-point centered Lagrange over [-1, 0, 1, 2] (lookahead 1, interval [x[n-2], x[n-1]])
};

enum class PolyAdaaQuadrature
{
    Gauss4,
    Gauss6,
    Gauss8
};

enum class PolyAdaaDroopMode
{
    Auto,           // Resolve from legacy useDroopCompensation bool (IirTwoPole or None)
    None,           // Raw boxcar/Bartlett kernel droop (exact 1.5 / 2.0 sample linear phase)
    IirTwoPole,     // Causal 2-pole boost (-0.42265 sample DC shift)
    LinearPhaseFir5 // 5-tap symmetric inverse FIR (+2.0 sample exact linear phase, bounded heavy-drive peaks)
};

struct PolyAdaaConfig
{
    PolyAdaaOrder order = PolyAdaaOrder::Cubic4;
    PolyAdaaQuadrature quadrature = PolyAdaaQuadrature::Gauss8;
    bool useBartlettKernel = true;
    bool useDroopCompensation = true;
    PolyAdaaDroopMode droopMode = PolyAdaaDroopMode::Auto;
};

namespace detail {

// Mapped Gauss-Legendre nodes t in [0, 1] and normalized weights (sum(w) = 1).
constexpr double kGl4Nodes[4] {
    0.06943184420297371239, 0.33000947820757186760,
    0.66999052179242813240, 0.93056815579702628761
};
constexpr double kGl4Weights[4] {
    0.17392742256872692869, 0.32607257743127307131,
    0.32607257743127307131, 0.17392742256872692869
};

constexpr double kGl6Nodes[6] {
    0.03376524289842398609, 0.16939530676686774317, 0.38069040695840154568,
    0.61930959304159845432, 0.83060469323313225683, 0.96623475710157601391
};
constexpr double kGl6Weights[6] {
    0.08566224618958517252, 0.18038078652406930378, 0.23395696728634552370,
    0.23395696728634552370, 0.18038078652406930378, 0.08566224618958517252
};

constexpr double kGl8Nodes[8] {
    0.01985507175123188416, 0.10166676129318663020, 0.23723379504183550709, 0.40828267875217509753,
    0.59171732124782490247, 0.76276620495816449291, 0.89833323870681336980, 0.98014492824876811584
};
constexpr double kGl8Weights[8] {
    0.05061426814518812958, 0.11119051722668723527, 0.15685332293894364367, 0.18134189168918099148,
    0.18134189168918099148, 0.15685332293894364367, 0.11119051722668723527, 0.05061426814518812958
};

} // namespace detail

class PolyAdaaShaper
{
public:
    void Configure(const PolyAdaaConfig& cfg = {}) noexcept
    {
        config_ = cfg;
    }

    void Reset() noexcept
    {
        xm2_ = 0.0;
        xm1_ = 0.0;
        x0_ = 0.0;
        prevHalfScalar_ = 0.0;
        fir5X1_ = 0.0;
        fir5X2_ = 0.0;
        fir5X3_ = 0.0;
        fir5X4_ = 0.0;
        pairXm2_ = math::Double2::Splat(0.0);
        pairXm1_ = math::Double2::Splat(0.0);
        pairX0_ = math::Double2::Splat(0.0);
        pairPrevHalf_ = math::Double2::Splat(0.0);
        pairFir5X1_ = math::Double2::Splat(0.0);
        pairFir5X2_ = math::Double2::Splat(0.0);
        pairFir5X3_ = math::Double2::Splat(0.0);
        pairFir5X4_ = math::Double2::Splat(0.0);
        droopScalar_.Reset();
        droopPair_.Reset();
        silent_ = true;
    }

    PolyAdaaDroopMode EffectiveDroopMode() const noexcept
    {
        if (config_.droopMode != PolyAdaaDroopMode::Auto)
            return config_.droopMode;
        return config_.useDroopCompensation ? PolyAdaaDroopMode::IirTwoPole : PolyAdaaDroopMode::None;
    }

    // Nominal integer delay: the integrated interval spans [x[n-2], x[n-1]],
    // so Bartlett peaks at x[n-2] (exact 2.0-sample linear-phase delay with
    // None; +2.0 samples for symmetric LinearPhaseFir5 -> exact 4.0 samples;
    // IirTwoPole adds the causal two-pole DroopCompensator DC group delay
    // -2r/(1+r) = 1/sqrt(3) - 1 ≈ -0.42264973 samples).
    int LatencySamples() const noexcept
    {
        const int kernel = config_.useBartlettKernel ? 2 : 1;
        const int fir = (EffectiveDroopMode() == PolyAdaaDroopMode::LinearPhaseFir5) ? 2 : 0;
        return kernel + fir;
    }
    double GroupDelaySamples() const noexcept
    {
        const double kernelDelay = config_.useBartlettKernel ? 2.0 : 1.5;
        const PolyAdaaDroopMode mode = EffectiveDroopMode();
        if (mode == PolyAdaaDroopMode::None)
            return kernelDelay;
        if (mode == PolyAdaaDroopMode::LinearPhaseFir5)
            return kernelDelay + 2.0;
        // H_droop(z) = ((1 + r) / (1 + r z^-1))^2 has phase phi(w) = 2 atan(r sin w / (1 + r cos w)),
        // whose DC derivative -dphi/dw|_{w=0} = -2r / (1 + r) = 1/sqrt(3) - 1 (~ -0.42265 samples).
        constexpr double r = DroopCompensator<double>::kPole;
        constexpr double droopDcDelay = -2.0 * r / (1.0 + r);
        return kernelDelay + droopDcDelay;
    }
    bool IsSilent() const noexcept { return silent_; }

    // Scalar sample processing with an arbitrary callable `fn(double)`.
    template <typename Fn>
    double Process(double input, Fn&& fn) noexcept
    {
        if (!math::IsFinite(input))
        {
            Reset();
            return 0.0;
        }
        const double x1 = math::FlushTiny(math::Clamp(input, -1.0e12, 1.0e12));

        if (silent_ && math::Abs(x1) <= 1.0e-18)
            return 0.0;

        // Shift window: [xm2, xm1, x0, x1] correspond to t = [-1, 0, 1, 2]
        // and we integrate over t in [0, 1] (between xm1 and x0).
        const double xm2 = xm2_;
        const double xm1 = xm1_;
        const double x0 = x0_;
        xm2_ = xm1;
        xm1_ = x0;
        x0_ = x1;

        double box = 0.0;
        double ramp = 0.0;
        IntegrateInterval(xm2, xm1, x0, x1, fn, box, ramp);
        const double y = config_.useBartlettKernel ? (prevHalfScalar_ + ramp) : box;
        prevHalfScalar_ = box - ramp;
        const PolyAdaaDroopMode mode = EffectiveDroopMode();
        double out = y;
        if (mode == PolyAdaaDroopMode::LinearPhaseFir5)
        {
            out = kFir5C2 * (y + fir5X4_) + kFir5C1 * (fir5X1_ + fir5X3_) + kFir5C0 * fir5X2_;
            fir5X4_ = fir5X3_;
            fir5X3_ = fir5X2_;
            fir5X2_ = fir5X1_;
            fir5X1_ = y;
        }
        else if (mode == PolyAdaaDroopMode::IirTwoPole)
        {
            out = droopScalar_.Process(y);
        }

        const bool active = (math::Abs(x1) > 1.0e-15) || (math::Abs(x0_) > 1.0e-15)
                         || (math::Abs(xm1_) > 1.0e-15) || (math::Abs(xm2_) > 1.0e-15)
                         || (math::Abs(prevHalfScalar_) > 1.0e-15)
                         || (math::Abs(fir5X1_) > 1.0e-15) || (math::Abs(fir5X2_) > 1.0e-15)
                         || (math::Abs(fir5X3_) > 1.0e-15) || (math::Abs(fir5X4_) > 1.0e-15)
                         || (math::Abs(out) > 1.0e-15);
        silent_ = !active;
        return math::FlushTiny(out);
    }

    // Packed stereo Double2 processing with a Double2 callable `fn(math::Double2)`.
    template <typename Fn>
    math::Double2 ProcessPair(math::Double2 input, Fn&& fn) noexcept
    {
        if (!math::IsFinite(input[0]) || !math::IsFinite(input[1]))
        {
            const double safe0 = math::IsFinite(input[0]) ? math::Clamp(input[0], -1.0e12, 1.0e12) : 0.0;
            const double safe1 = math::IsFinite(input[1]) ? math::Clamp(input[1], -1.0e12, 1.0e12) : 0.0;
            if (!math::IsFinite(input[0]) && !math::IsFinite(input[1]))
            {
                Reset();
                return math::Double2::Splat(0.0);
            }
            input = math::Double2::Of(safe0, safe1);
        }

        const math::Double2 x1 = math::FlushTiny(math::Clamp(input, -1.0e12, 1.0e12));
        if (silent_ && math::Abs(x1[0]) <= 1.0e-18 && math::Abs(x1[1]) <= 1.0e-18)
            return math::Double2::Splat(0.0);

        const math::Double2 xm2 { pairXm2_ };
        const math::Double2 xm1 { pairXm1_ };
        const math::Double2 x0 { pairX0_ };
        pairXm2_ = xm1;
        pairXm1_ = x0;
        pairX0_ = x1;

        math::Double2 box = math::Double2::Splat(0.0);
        math::Double2 ramp = math::Double2::Splat(0.0);
        IntegrateIntervalPair(xm2, xm1, x0, x1, fn, box, ramp);
        const math::Double2 y = config_.useBartlettKernel ? (pairPrevHalf_ + ramp) : box;
        pairPrevHalf_ = box - ramp;
        const PolyAdaaDroopMode mode = EffectiveDroopMode();
        math::Double2 out = y;
        if (mode == PolyAdaaDroopMode::LinearPhaseFir5)
        {
            out = math::Double2::Splat(kFir5C2) * (y + pairFir5X4_)
                + math::Double2::Splat(kFir5C1) * (pairFir5X1_ + pairFir5X3_)
                + math::Double2::Splat(kFir5C0) * pairFir5X2_;
            pairFir5X4_ = pairFir5X3_;
            pairFir5X3_ = pairFir5X2_;
            pairFir5X2_ = pairFir5X1_;
            pairFir5X1_ = y;
        }
        else if (mode == PolyAdaaDroopMode::IirTwoPole)
        {
            out = droopPair_.Process(y);
        }

        const bool active = (math::Abs(x1[0]) > 1.0e-15) || (math::Abs(x1[1]) > 1.0e-15)
                         || (math::Abs(pairX0_[0]) > 1.0e-15) || (math::Abs(pairX0_[1]) > 1.0e-15)
                         || (math::Abs(pairXm1_[0]) > 1.0e-15) || (math::Abs(pairXm1_[1]) > 1.0e-15)
                         || (math::Abs(pairXm2_[0]) > 1.0e-15) || (math::Abs(pairXm2_[1]) > 1.0e-15)
                         || (math::Abs(pairPrevHalf_[0]) > 1.0e-15) || (math::Abs(pairPrevHalf_[1]) > 1.0e-15)
                         || (math::Abs(pairFir5X1_[0]) > 1.0e-15) || (math::Abs(pairFir5X1_[1]) > 1.0e-15)
                         || (math::Abs(pairFir5X2_[0]) > 1.0e-15) || (math::Abs(pairFir5X2_[1]) > 1.0e-15)
                         || (math::Abs(pairFir5X3_[0]) > 1.0e-15) || (math::Abs(pairFir5X3_[1]) > 1.0e-15)
                         || (math::Abs(pairFir5X4_[0]) > 1.0e-15) || (math::Abs(pairFir5X4_[1]) > 1.0e-15)
                         || (math::Abs(out[0]) > 1.0e-15) || (math::Abs(out[1]) > 1.0e-15);
        silent_ = !active;
        return math::FlushTiny(out);
    }

private:
    static double EvalLagrange(PolyAdaaOrder order, double xm2, double xm1, double x0, double x1, double t) noexcept
    {
        if (order == PolyAdaaOrder::Quadratic3)
        {
            // 3-point Lagrange through (-1, xm2), (0, xm1), (1, x0) evaluated at t in [0, 1].
            const double wM1 = 0.5 * t * (t - 1.0);
            const double w0 = (1.0 - t) * (1.0 + t);
            const double wP1 = 0.5 * t * (t + 1.0);
            return wM1 * xm2 + w0 * xm1 + wP1 * x0;
        }
        // 4-point centered cubic Lagrange through (-1, xm2), (0, xm1), (1, x0), (2, x1) at t in [0, 1].
        const double tm1 = t - 1.0;
        const double tp1 = t + 1.0;
        const double tm2 = t - 2.0;
        const double wM1 = (-1.0 / 6.0) * t * tm1 * tm2;
        const double w0 = 0.5 * tp1 * tm1 * tm2;
        const double wP1 = -0.5 * tp1 * t * tm2;
        const double wP2 = (1.0 / 6.0) * tp1 * t * tm1;
        return wM1 * xm2 + w0 * xm1 + wP1 * x0 + wP2 * x1;
    }

    static math::Double2 EvalLagrangePair(PolyAdaaOrder order, math::Double2 xm2, math::Double2 xm1,
                                          math::Double2 x0, math::Double2 x1, double t) noexcept
    {
        if (order == PolyAdaaOrder::Quadratic3)
        {
            const math::Double2 wM1 = math::Double2::Splat(0.5 * t * (t - 1.0));
            const math::Double2 w0 = math::Double2::Splat((1.0 - t) * (1.0 + t));
            const math::Double2 wP1 = math::Double2::Splat(0.5 * t * (t + 1.0));
            return wM1 * xm2 + w0 * xm1 + wP1 * x0;
        }
        const double tm1 = t - 1.0;
        const double tp1 = t + 1.0;
        const double tm2 = t - 2.0;
        const math::Double2 wM1 = math::Double2::Splat((-1.0 / 6.0) * t * tm1 * tm2);
        const math::Double2 w0 = math::Double2::Splat(0.5 * tp1 * tm1 * tm2);
        const math::Double2 wP1 = math::Double2::Splat(-0.5 * tp1 * t * tm2);
        const math::Double2 wP2 = math::Double2::Splat((1.0 / 6.0) * tp1 * t * tm1);
        return wM1 * xm2 + w0 * xm1 + wP1 * x0 + wP2 * x1;
    }

    template <typename Fn>
    void IntegrateInterval(double xm2, double xm1, double x0, double x1, Fn&& fn,
                           double& outBox, double& outRamp) const noexcept
    {
        const double* nodes = detail::kGl6Nodes;
        const double* weights = detail::kGl6Weights;
        int nPts = 6;
        if (config_.quadrature == PolyAdaaQuadrature::Gauss4)
        {
            nodes = detail::kGl4Nodes;
            weights = detail::kGl4Weights;
            nPts = 4;
        }
        else if (config_.quadrature == PolyAdaaQuadrature::Gauss8)
        {
            nodes = detail::kGl8Nodes;
            weights = detail::kGl8Weights;
            nPts = 8;
        }

        double accBox = 0.0;
        double accRamp = 0.0;
        for (int i = 0; i < nPts; ++i)
        {
            const double t = nodes[i];
            const double p = EvalLagrange(config_.order, xm2, xm1, x0, x1, t);
            const double wv = weights[i] * static_cast<double>(fn(p));
            accBox += wv;
            accRamp += (1.0 - t) * wv;
        }
        outBox = math::IsFinite(accBox) ? accBox : 0.0;
        outRamp = math::IsFinite(accRamp) ? accRamp : 0.0;
    }

    template <typename Fn>
    void IntegrateIntervalPair(math::Double2 xm2, math::Double2 xm1,
                               math::Double2 x0, math::Double2 x1, Fn&& fn,
                               math::Double2& outBox, math::Double2& outRamp) const noexcept
    {
        const double* nodes = detail::kGl6Nodes;
        const double* weights = detail::kGl6Weights;
        int nPts = 6;
        if (config_.quadrature == PolyAdaaQuadrature::Gauss4)
        {
            nodes = detail::kGl4Nodes;
            weights = detail::kGl4Weights;
            nPts = 4;
        }
        else if (config_.quadrature == PolyAdaaQuadrature::Gauss8)
        {
            nodes = detail::kGl8Nodes;
            weights = detail::kGl8Weights;
            nPts = 8;
        }

        math::Double2 accBox = math::Double2::Splat(0.0);
        math::Double2 accRamp = math::Double2::Splat(0.0);
        for (int i = 0; i < nPts; ++i)
        {
            const double t = nodes[i];
            const math::Double2 p = EvalLagrangePair(config_.order, xm2, xm1, x0, x1, t);
            const math::Double2 wv = math::Double2::Splat(weights[i]) * fn(p);
            accBox += wv;
            accRamp += math::Double2::Splat(1.0 - t) * wv;
        }
        outBox = math::Double2::Of(math::IsFinite(accBox[0]) ? accBox[0] : 0.0,
                                   math::IsFinite(accBox[1]) ? accBox[1] : 0.0);
        outRamp = math::Double2::Of(math::IsFinite(accRamp[0]) ? accRamp[0] : 0.0,
                                    math::IsFinite(accRamp[1]) ? accRamp[1] : 0.0);
    }

    // 5-tap symmetric inverse FIR compensating Bartlett Cubic4 droop over [0, 0.375 * fs].
    static constexpr double kFir5C2 = 0.072874;
    static constexpr double kFir5C1 = -0.318596;
    static constexpr double kFir5C0 = 1.0 - 2.0 * kFir5C1 - 2.0 * kFir5C2;

    PolyAdaaConfig config_ {};
    double xm2_ = 0.0;
    double xm1_ = 0.0;
    double x0_ = 0.0;
    double prevHalfScalar_ = 0.0;
    double fir5X1_ = 0.0;
    double fir5X2_ = 0.0;
    double fir5X3_ = 0.0;
    double fir5X4_ = 0.0;
    math::Double2 pairXm2_ = math::Double2::Splat(0.0);
    math::Double2 pairXm1_ = math::Double2::Splat(0.0);
    math::Double2 pairX0_ = math::Double2::Splat(0.0);
    math::Double2 pairPrevHalf_ = math::Double2::Splat(0.0);
    math::Double2 pairFir5X1_ = math::Double2::Splat(0.0);
    math::Double2 pairFir5X2_ = math::Double2::Splat(0.0);
    math::Double2 pairFir5X3_ = math::Double2::Splat(0.0);
    math::Double2 pairFir5X4_ = math::Double2::Splat(0.0);
    DroopCompensator<double> droopScalar_ {};
    DroopCompensator<math::Double2> droopPair_ {};
    bool silent_ = true;
};

} // namespace protocodus::dsp::waveshapers
