#pragma once

// Zero-delay-feedback (ZDF) 4-pole nonlinear transistor ladder filter
// (adapted from Dimitri Diakopoulos's MoogLadders HyperionModel v2, Unlicense):
//
// - TPT (trapezoidal) discretization of dy_i/dt = w_c * (S(x_i) - S(y_i))
// - Input-only Antiderivative Antialiasing (ADAA1) on the input saturator
//   (lower aliasing AND more accurate self-oscillation pitch than per-stage ADAA)
// - Ratio-gain relinearization (S(v)/v from the prior sample's operating point)
//   for ZDF feedback resolution & per-stage Newton warm-starting (1 iter default)
// - Derivative-consistent saturator policies:
//   * MoogAlgebraicSaturator: S(x) = x / sqrt(1 + (x/2Vt)^2), single-Sqrt FAndRatio
//   * MoogTanhSaturator:      S(x) = 2Vt * tanh(x/2Vt), logcosh antiderivative
// - Supports scalar `double` and 2-lane `math::Double2` (`alignof <= 8`, Rack-safe).
// - Zero <cmath>/<cstring>, zero load-time globals, O(1) Reset().

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace protocodus::dsp::filters {

enum class MoogLadderMode : std::uint8_t
{
    Lp4 = 0,
    Lp2,
    Hp4,
    Hp2,
    Bp4,
    Bp2,
    Notch
};

enum class MoogLadderQuality : std::uint8_t
{
    Static = 0,   // Linear TPT feedback prediction (cheapest)
    Relinearized, // Per-sample ratio-gain relinearization from prior sample (default)
    TwoPass       // Two full ZDF passes with gains updated at current solution
};

namespace detail {

template <typename Sample>
inline Sample MoogSplat(double x) noexcept
{
    return math::detail::Splat<Sample>(x);
}

template <typename Sample>
inline Sample MoogSelectGreater(Sample a, Sample b, Sample ifTrue, Sample ifFalse) noexcept
{
    if constexpr (std::is_same_v<Sample, math::Double2>)
        return math::SelectGreater(a, b, ifTrue, ifFalse);
    else
        return (a > b) ? ifTrue : ifFalse;
}

template <typename Sample>
inline Sample MoogClamp(Sample x, Sample lo, Sample hi) noexcept
{
    const Sample cLo = MoogSelectGreater(x, lo, x, lo);
    return MoogSelectGreater(hi, cLo, cLo, hi);
}

template <typename Sample>
inline Sample MoogSelectInOpen(Sample x, Sample lo, Sample hi, Sample ifInside, Sample ifOutside) noexcept
{
    const Sample aboveLo = MoogSelectGreater(x, lo, ifInside, ifOutside);
    return MoogSelectGreater(hi, x, aboveLo, ifOutside);
}

template <typename Sample>
inline bool MoogIsFinite(Sample x) noexcept
{
    if constexpr (std::is_same_v<Sample, math::Double2>)
        return !math::AnyMagBitsExceed(x, 0x7fefffffffffffffull);
    else
        return math::IsFinite(x);
}

template <typename Sample>
inline double MoogMaxAbs(Sample x) noexcept
{
    if constexpr (std::is_same_v<Sample, math::Double2>)
    {
        if (!MoogIsFinite(x))
            return std::numeric_limits<double>::quiet_NaN();
        return math::Max(math::Abs(x[0]), math::Abs(x[1]));
    }
    else
    {
        return math::Abs(x);
    }
}

} // namespace detail

struct MoogLadderSatParams
{
    double twoVt = 0.624;
    double invTwoVt = 1.0 / 0.624;
    double fourVtSq = 4.0 * 0.312 * 0.312;
    double adaaEps = 1.0e-4 * 0.624;

    void Set(double vt) noexcept
    {
        const double safeVt = (math::IsFinite(vt) && vt >= 1.0e-3) ? vt : 0.312;
        twoVt = 2.0 * safeVt;
        invTwoVt = 1.0 / twoVt;
        fourVtSq = twoVt * twoVt;
        adaaEps = 1.0e-4 * twoVt;
    }
};

// Algebraic sigmoid saturator: S(x) = x / sqrt(1 + (x / (2*Vt))^2).
// Unity slope at origin, saturates to +/- 2*Vt, transcendental-free,
// exact closed-form antiderivative F(x) = 4*Vt^2 * (sqrt(1 + u^2) - 1).
struct MoogAlgebraicSaturator
{
    template <typename Sample>
    static Sample S(Sample x, const MoogLadderSatParams& p) noexcept
    {
        const Sample u = x * p.invTwoVt;
        return x / math::Sqrt(u * u + 1.0);
    }

    template <typename Sample>
    static Sample SRatio(Sample x, const MoogLadderSatParams& p) noexcept
    {
        const Sample u = x * p.invTwoVt;
        return detail::MoogSplat<Sample>(1.0) / math::Sqrt(u * u + 1.0);
    }

    template <typename Sample>
    static Sample SAndPrime(Sample x, const MoogLadderSatParams& p, Sample& sp) noexcept
    {
        const Sample u = x * p.invTwoVt;
        const Sample invR = detail::MoogSplat<Sample>(1.0) / math::Sqrt(u * u + 1.0);
        sp = invR * invR * invR;
        return x * invR;
    }

    template <typename Sample>
    static Sample F(Sample x, const MoogLadderSatParams& p) noexcept
    {
        const Sample u = x * p.invTwoVt;
        return (math::Sqrt(u * u + 1.0) - 1.0) * p.fourVtSq;
    }

    template <typename Sample>
    static Sample FAndRatio(Sample x, const MoogLadderSatParams& p, Sample& ratio) noexcept
    {
        const Sample u = x * p.invTwoVt;
        const Sample r = math::Sqrt(u * u + 1.0);
        ratio = detail::MoogSplat<Sample>(1.0) / r;
        return (r - 1.0) * p.fourVtSq;
    }
};

// Classic transistor-pair saturator: S(x) = 2*Vt * tanh(x / (2*Vt)).
struct MoogTanhSaturator
{
    template <typename Sample>
    static Sample S(Sample x, const MoogLadderSatParams& p) noexcept
    {
        return math::Tanh(x * p.invTwoVt) * p.twoVt;
    }

    template <typename Sample>
    static Sample SRatio(Sample x, const MoogLadderSatParams& p) noexcept
    {
        const Sample u = x * p.invTwoVt;
        const Sample absU = math::Abs(u);
        const Sample safeU = detail::MoogSelectGreater(absU, detail::MoogSplat<Sample>(1.0e-8), u,
                                                       detail::MoogSplat<Sample>(1.0));
        const Sample taylor = detail::MoogSplat<Sample>(1.0) - (u * u) * (1.0 / 3.0);
        const Sample exact = math::Tanh(safeU) / safeU;
        return detail::MoogSelectGreater(detail::MoogSplat<Sample>(1.0e-4), absU, taylor, exact);
    }

    template <typename Sample>
    static Sample SAndPrime(Sample x, const MoogLadderSatParams& p, Sample& sp) noexcept
    {
        const Sample t = math::Tanh(x * p.invTwoVt);
        sp = detail::MoogSplat<Sample>(1.0) - t * t;
        return t * p.twoVt;
    }

    template <typename Sample>
    static Sample F(Sample x, const MoogLadderSatParams& p) noexcept
    {
        const Sample a = math::Abs(x * p.invTwoVt);
        const Sample asym = a - math::kLn2;
        const Sample small = a + math::Log1p(math::Exp(a * -2.0)) - math::kLn2;
        const Sample lc = detail::MoogSelectGreater(a, detail::MoogSplat<Sample>(20.0), asym, small);
        return lc * p.fourVtSq;
    }

    template <typename Sample>
    static Sample FAndRatio(Sample x, const MoogLadderSatParams& p, Sample& ratio) noexcept
    {
        ratio = SRatio(x, p);
        return F(x, p);
    }
};

template <typename Sample = double, typename Saturator = MoogAlgebraicSaturator>
class MoogLadderT
{
    static_assert(std::is_same_v<Sample, double> || std::is_same_v<Sample, math::Double2>,
                  "MoogLadderT supports double or math::Double2");

public:
    MoogLadderT() noexcept
    {
        satParams_.Set(0.312);
        SetMode(MoogLadderMode::Lp4);
        UpdateCoefficients();
        Reset();
    }

    void Prepare(double sampleRate) noexcept
    {
        sampleRate_ = (math::IsFinite(sampleRate) && sampleRate > 0.0)
            ? math::Clamp(sampleRate, 8000.0, 1536000.0)
            : 48000.0;
        prepared_ = true;
        UpdateCoefficients();
        Reset();
    }

    void Reset() noexcept
    {
        for (int i = 0; i < 4; ++i)
        {
            z_[i] = Zero();
            ratioPrev_[i] = One();
        }
        ratioPrev_[4] = One();
        uPrev_ = Zero();
        y3Prev_ = Zero();
        Sample dummyRatio {};
        FuPrev_ = Saturator::FAndRatio(Zero(), satParams_, dummyRatio);
        silent_ = true;
    }

    void Clear() noexcept { Reset(); }

    void SetCutoff(double hertz) noexcept
    {
        cutoffHz_ = (math::IsFinite(hertz) && hertz > 0.0) ? hertz : 1000.0;
        UpdateCoefficients();
    }

    void SetResonance(double resonance0To1) noexcept
    {
        resonance_ = math::IsFinite(resonance0To1) ? math::Clamp(resonance0To1, 0.0, 1.15) : 0.0;
        K_ = 4.0 * resonance_;
        UpdateCoefficients();
    }

    void SetDrive(double drive) noexcept
    {
        drive_ = (math::IsFinite(drive) && drive >= 0.0) ? math::Clamp(drive, 0.0, 64.0) : 1.0;
    }

    // 0.0 preserves authentic ladder bass drop; 1.0 restores (1 + K) DC passband gain.
    void SetPassbandCompensation(double amount0To1) noexcept
    {
        passbandComp_ = math::IsFinite(amount0To1) ? math::Clamp(amount0To1, 0.0, 1.0) : 0.0;
    }

    void SetThermalVoltage(double vt) noexcept
    {
        satParams_.Set(vt);
        RefreshAdaaState();
    }

    void SetMode(MoogLadderMode mode) noexcept
    {
        mode_ = mode;
        switch (mode)
        {
        case MoogLadderMode::Lp4:   modeCoeffs_ = {0.0,  0.0,  0.0,  0.0,  1.0}; break;
        case MoogLadderMode::Lp2:   modeCoeffs_ = {0.0,  0.0,  1.0,  0.0,  0.0}; break;
        case MoogLadderMode::Hp4:   modeCoeffs_ = {1.0, -4.0,  6.0, -4.0,  1.0}; break;
        case MoogLadderMode::Hp2:   modeCoeffs_ = {1.0, -2.0,  1.0,  0.0,  0.0}; break;
        case MoogLadderMode::Bp4:   modeCoeffs_ = {0.0,  0.0,  4.0, -8.0,  4.0}; break;
        case MoogLadderMode::Bp2:   modeCoeffs_ = {0.0,  2.0, -2.0,  0.0,  0.0}; break;
        case MoogLadderMode::Notch: modeCoeffs_ = {1.0, -4.0,  6.0, -4.0,  0.0}; break;
        }
    }

    void SetQuality(MoogLadderQuality quality) noexcept { quality_ = quality; }

    void SetAdaaEnabled(bool enabled) noexcept
    {
        if (enabled && !adaaEnabled_)
            RefreshAdaaState();
        adaaEnabled_ = enabled;
    }

    void SetNewtonIterations(int iterations) noexcept
    {
        if (iterations < 1)
            nrIters_ = 1;
        else if (iterations > 4)
            nrIters_ = 4;
        else
            nrIters_ = iterations;
    }

    Sample Process(Sample input) noexcept
    {
        if (!detail::MoogIsFinite(input))
        {
            Reset();
            return Zero();
        }
        const Sample safeIn = math::Sanitize(input, 1.0e12);
        const double inMag = detail::MoogMaxAbs(safeIn);
        if (silent_ && inMag <= 1.0e-18)
            return Zero();

        LoopGains lg;
        if (quality_ == MoogLadderQuality::Static)
        {
            for (int i = 0; i < 4; ++i)
            {
                lg.beta[i] = detail::MoogSplat<Sample>(beta_[i]);
                lg.Gf[i] = detail::MoogSplat<Sample>(G_);
                lg.d[i] = detail::MoogSplat<Sample>(1.0 - G_);
            }
            lg.alpha0 = detail::MoogSplat<Sample>(alpha0_);
        }
        else
        {
            const Sample sgain[5] {
                ratioPrev_[0], ratioPrev_[1], ratioPrev_[2], ratioPrev_[3],
                Saturator::SRatio(y3Prev_, satParams_)
            };
            ComputeGainsFromRatios(sgain, ratioPrev_[4], lg);
        }

        Sample u {}, uDrive {}, Fu {};
        Sample y[4] {}, ratios[5] {};
        RunPass(safeIn, lg, u, uDrive, Fu, y, ratios);

        if (quality_ == MoogLadderQuality::TwoPass)
        {
            const Sample sgain[5] {
                Saturator::SRatio(u, satParams_),
                Saturator::SRatio(y[0], satParams_),
                Saturator::SRatio(y[1], satParams_),
                Saturator::SRatio(y[2], satParams_),
                Saturator::SRatio(y[3], satParams_)
            };
            const Sample suTwo = adaaEnabled_ ? One() : Saturator::SRatio(uDrive, satParams_);
            ComputeGainsFromRatios(sgain, suTwo, lg);
            RunPass(safeIn, lg, u, uDrive, Fu, y, ratios);
        }

        double maxState = inMag;
        for (int i = 0; i < 4; ++i)
        {
            z_[i] = math::FlushDenormal(y[i] * 2.0 - z_[i]);
            ratioPrev_[i] = ratios[i];
            maxState = math::Max(maxState, detail::MoogMaxAbs(z_[i]));
        }
        const Sample inDrivenStore = (safeIn * (1.0 + passbandComp_ * K_)) * drive_;
        uPrev_ = math::FlushDenormal(inDrivenStore);
        FuPrev_ = Fu;
        ratioPrev_[4] = ratios[4];
        y3Prev_ = math::FlushDenormal(y[3]);
        maxState = math::Max(maxState, detail::MoogMaxAbs(uPrev_));

        Sample out = u * modeCoeffs_[0]
                   + y[0] * modeCoeffs_[1]
                   + y[1] * modeCoeffs_[2]
                   + y[2] * modeCoeffs_[3]
                   + y[3] * modeCoeffs_[4];

        if (!detail::MoogIsFinite(out) || !detail::MoogIsFinite(maxState))
        {
            Reset();
            return Zero();
        }

        silent_ = (maxState <= 1.0e-18 && resonance_ < 0.99);
        if (silent_)
            Reset();
        return math::FlushDenormal(out);
    }

    void ProcessBlock(Sample* samples, std::size_t frames) noexcept
    {
        if (samples == nullptr)
            return;
        for (std::size_t i = 0; i < frames; ++i)
            samples[i] = Process(samples[i]);
    }

    bool IsPrepared() const noexcept { return prepared_; }
    bool IsSilent() const noexcept { return silent_; }

private:
    struct LoopGains
    {
        Sample beta[4];
        Sample alpha0;
        Sample Gf[4];
        Sample d[4];
    };

    static Sample Zero() noexcept { return detail::MoogSplat<Sample>(0.0); }
    static Sample One() noexcept { return detail::MoogSplat<Sample>(1.0); }

    void UpdateCoefficients() noexcept
    {
        const double sr = (math::IsFinite(sampleRate_) && sampleRate_ > 0.0) ? sampleRate_ : 48000.0;
        const double clampedHz = math::Clamp(cutoffHz_, 1.0e-6 * sr, 0.45 * sr);
        g_ = math::Tan(math::kPi * clampedHz / sr);
        const double gInv = 1.0 / (1.0 + g_);
        G_ = g_ * gInv;
        const double G2 = G_ * G_;
        gamma_ = G2 * G2;
        beta_[3] = gInv;
        beta_[2] = G_ * gInv;
        beta_[1] = G2 * gInv;
        beta_[0] = G2 * G_ * gInv;
        alpha0_ = 1.0 / (1.0 + K_ * gamma_);
    }

    void ComputeGainsFromRatios(const Sample sgain[5], Sample su, LoopGains& lg) const noexcept
    {
        const Sample one = One();
        for (int i = 0; i < 4; ++i)
        {
            lg.d[i] = one / (one + sgain[i + 1] * g_);
            lg.Gf[i] = (sgain[i] * g_) * lg.d[i];
        }
        lg.beta[3] = lg.d[3];
        lg.beta[2] = lg.Gf[3] * lg.d[2];
        lg.beta[1] = lg.Gf[3] * lg.Gf[2] * lg.d[1];
        lg.beta[0] = lg.Gf[3] * lg.Gf[2] * lg.Gf[1] * lg.d[0];
        const Sample gammaHat = lg.Gf[0] * lg.Gf[1] * lg.Gf[2] * lg.Gf[3];
        lg.alpha0 = one / (one + (su * gammaHat) * K_);
    }

    void RunPass(Sample input, const LoopGains& lg,
                 Sample& u, Sample& uDrive, Sample& Fu,
                 Sample y[4], Sample ratios[5]) const noexcept
    {
        const Sample sigma = lg.beta[0] * z_[0]
                           + lg.beta[1] * z_[1]
                           + lg.beta[2] * z_[2]
                           + lg.beta[3] * z_[3];
        const Sample inputDriven = (input * (1.0 + passbandComp_ * K_)) * drive_;
        Sample inEff = inputDriven;
        if (adaaEnabled_)
        {
            Sample dummyRatio {};
            Fu = Saturator::FAndRatio(inputDriven, satParams_, dummyRatio);
            const Sample din = inputDriven - uPrev_;
            const Sample absDin = math::Abs(din);
            const Sample eps = detail::MoogSplat<Sample>(satParams_.adaaEps);
            const Sample safeDin = detail::MoogSelectGreater(absDin, eps, din, One());
            const Sample adaaQuot = (Fu - FuPrev_) / safeDin;
            const Sample midS = Saturator::S((inputDriven + uPrev_) * 0.5, satParams_);
            inEff = detail::MoogSelectGreater(absDin, eps, adaaQuot, midS);
            uDrive = (inEff - sigma * K_) * lg.alpha0;
            ratios[4] = One();
            u = uDrive;
        }
        else
        {
            Fu = Zero();
            uDrive = (inputDriven - sigma * K_) * lg.alpha0;
            ratios[4] = Saturator::SRatio(uDrive, satParams_);
            u = ratios[4] * uDrive;
        }

        Sample x = u;
        for (int i = 0; i < 4; ++i)
        {
            ratios[i] = Saturator::SRatio(x, satParams_);
            const Sample Sx = ratios[i] * x;
            const Sample y0 = lg.Gf[i] * x + lg.d[i] * z_[i];
            y[i] = SolveStage(Sx, z_[i], y0);
            x = y[i];
        }
    }

    Sample SolveStage(Sample Sx, Sample zi, Sample yGuess) const noexcept
    {
        const Sample zero = Zero();
        const Sample one = One();
        const Sample epsExact = detail::MoogSplat<Sample>(1.0e-13);
        const Sample rhs = zi + Sx * g_;
        Sample lo = detail::MoogSelectGreater(rhs, zero, zero, rhs);
        Sample hi = detail::MoogSelectGreater(rhs, zero, rhs, zero);
        Sample y = detail::MoogClamp(yGuess, lo, hi);

        for (int iter = 0; iter < nrIters_; ++iter)
        {
            Sample sp {};
            const Sample Sy = Saturator::SAndPrime(y, satParams_, sp);
            const Sample residual = (y - rhs) + Sy * g_;
            // Tighten bracket strictly around non-zero residuals: f(y) < 0 -> lo = y; f(y) > 0 -> hi = y.
            lo = detail::MoogSelectGreater(zero, residual, y, lo);
            hi = detail::MoogSelectGreater(residual, zero, y, hi);
            const Sample delta = residual / (one + sp * g_);
            const Sample newtonY = y - delta;
            const Sample mid = (lo + hi) * 0.5;
            const Sample bracketed = detail::MoogSelectInOpen(newtonY, lo, hi, newtonY, mid);
            const Sample nextY = detail::MoogSelectGreater(math::Abs(residual), epsExact, bracketed, y);
            const Sample step = nextY - y;
            y = nextY;
            if (detail::MoogMaxAbs(step) < 1.0e-10 && detail::MoogMaxAbs(residual) < 1.0e-10)
                break;
        }
        return y;
    }

    void RefreshAdaaState() noexcept
    {
        Sample dummyRatio {};
        FuPrev_ = Saturator::FAndRatio(uPrev_, satParams_, dummyRatio);
        ratioPrev_[4] = adaaEnabled_ ? One() : Saturator::SRatio(uPrev_, satParams_);
    }

    Sample z_[4] {};
    Sample uPrev_ {};
    Sample FuPrev_ {};
    Sample y3Prev_ {};
    Sample ratioPrev_[5] {};

    MoogLadderSatParams satParams_ {};
    std::array<double, 5> modeCoeffs_ {0.0, 0.0, 0.0, 0.0, 1.0};
    double sampleRate_ = 48000.0;
    double cutoffHz_ = 1000.0;
    double resonance_ = 0.0;
    double drive_ = 1.0;
    double passbandComp_ = 0.0;
    double g_ = 0.0;
    double G_ = 0.0;
    double gamma_ = 0.0;
    double K_ = 0.0;
    double alpha0_ = 1.0;
    double beta_[4] {};
    int nrIters_ = 1;
    MoogLadderMode mode_ = MoogLadderMode::Lp4;
    MoogLadderQuality quality_ = MoogLadderQuality::Relinearized;
    bool adaaEnabled_ = true;
    bool prepared_ = false;
    bool silent_ = true;
};

using MoogLadder = MoogLadderT<double, MoogAlgebraicSaturator>;
using MoogLadderPair = MoogLadderT<math::Double2, MoogAlgebraicSaturator>;
using MoogLadderTanh = MoogLadderT<double, MoogTanhSaturator>;
using MoogLadderTanhPair = MoogLadderT<math::Double2, MoogTanhSaturator>;

} // namespace protocodus::dsp::filters
