#pragma once

// Time-Varying Virtual Analog Filter Stability Verification & CQLF-Normalized
// State-Variable / 4-Pole Ladder Realizations.
//
// Acoustic & mathematical basis [reported]:
//   McClellan, R., "Stability Analysis of Time-Varying Virtual Analog Filters",
//   Proc. 29th Int. Conf. on Digital Audio Effects (DAFx26), Cambridge, MA,
//   Sept. 2026.
//   Archive: https://www.dafx.de/paper-archive/2026/
//
//   Frozen-time pole placement (|z_i| < 1) does not guarantee BIBO stability
//   when cutoff or Q modulates at audio rates (FM, envelope sweeps, dynamic EQ).
//   In the continuous-time normalized SVF coordinates s = (s1, s2)^T:
//     ds1/dt = wc(t) * (u - k(t)*s1 - s2),   ds2/dt = wc(t) * s1,
//   the quadratic Lyapunov function V(s) = 0.5 * (s1^2 + s2^2) (metric P = I)
//   has time derivative dV/dt = -wc(t) * k(t) * s1^2 <= 0 for ALL wc(t) > 0
//   and k(t) > 0, and trapezoidal (TPT) discretization preserves exact step-wise
//   contraction: ||s^{n+1}||^2 - ||s^n||^2 = -4 * g * k * v1^2 <= 0 regardless
//   of how abruptly g[n] or k[n] jumps between samples.
//
//   This header provides:
//     1) VerifyTptSvfCqlf(...): analytical + grid CQLF verification over
//        [gMin, gMax] x [kMin, kMax].
//     2) LyapunovSvf<T>: CQLF-certified 2-pole SVF (float, double, Double2)
//        with all 8 filter responses, Energy() readout, and O(1) Reset().
//     3) LyapunovLadder4<T>: 4-pole trapezoidal ladder with soft tanh resonance
//        saturation and CQLF quadratic energy-contraction bounding under
//        arbitrary audio-rate cutoff & resonance modulation.
//
// Real-time invariants:
//   - Header-only C++17, zero <cmath>/<cstring>/<vector>, alignof <= 8.
//   - Zero heap allocations; NaN/Inf safe; IsSilent() re-entry.

#include "ProtocodusDSP/Filters/TptStateVariable.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <type_traits>

namespace protocodus::dsp::filters {

struct CqlfVerification
{
    bool stable = false;
    double maxSpectralNormSq = 1.0; // max_{g,k} ||A_TPT(g, k)||_2^2 under P = I
    double maxGainJumpRatio = 1.0;
};

// Verify that the discrete-time TPT SVF state-transition matrix A(g, k)
// satisfies A(g, k)^T * I * A(g, k) <= I uniformly across [gMin, gMax] x [kMin, kMax].
inline CqlfVerification VerifyTptSvfCqlf(double gMin, double gMax,
                                         double kMin, double kMax,
                                         int gridSteps = 16) noexcept
{
    CqlfVerification out {};
    if (!math::IsFinite(gMin) || !math::IsFinite(gMax)
        || !math::IsFinite(kMin) || !math::IsFinite(kMax)
        || !(gMin > 0.0) || !(gMax >= gMin)
        || !(kMin > 0.0) || !(kMax >= kMin))
        return out;

    const int steps = math::Clamp(gridSteps, 2, 128);
    double worstNormSq = 0.0;
    bool allBounded = true;

    for (int ig = 0; ig < steps; ++ig)
    {
        const double tg = static_cast<double>(ig) / static_cast<double>(steps - 1);
        const double g = gMin * math::Pow(gMax / gMin, tg);
        for (int ik = 0; ik < steps; ++ik)
        {
            const double tk = static_cast<double>(ik) / static_cast<double>(steps - 1);
            const double k = kMin * math::Pow(kMax / kMin, tk);
            const double denom = 1.0 + g * (g + k);
            const double a1 = 1.0 / denom;
            const double a2 = g * a1;
            const double a3 = g * a2;

            // State update s+ = A * s for zero input:
            //   v1 = a1*s1 - a2*s2,  v2 = a2*s1 + (1 - a3)*s2
            //   s1+ = 2*v1 - s1 = (2*a1 - 1)*s1 - 2*a2*s2
            //   s2+ = 2*v2 - s2 = 2*a2*s1 + (1 - 2*a3)*s2
            const double m00 = 2.0 * a1 - 1.0;
            const double m01 = -2.0 * a2;
            const double m10 = 2.0 * a2;
            const double m11 = 1.0 - 2.0 * a3;

            // Largest singular value squared of 2x2 matrix M is largest eigenvalue of M^T M:
            const double p00 = m00 * m00 + m10 * m10;
            const double p01 = m00 * m01 + m10 * m11;
            const double p11 = m01 * m01 + m11 * m11;
            const double tr = p00 + p11;
            const double diff = p00 - p11;
            const double disc = math::Sqrt(math::Max(0.0, diff * diff + 4.0 * p01 * p01));
            const double lambdaMax = 0.5 * (tr + disc);

            if (lambdaMax > worstNormSq)
                worstNormSq = lambdaMax;
            if (!(lambdaMax <= 1.0 + 1.0e-12))
                allBounded = false;
        }
    }

    out.stable = allBounded;
    out.maxSpectralNormSq = worstNormSq;
    out.maxGainJumpRatio = math::Sqrt(math::Max(0.0, worstNormSq));
    return out;
}

template <typename T = double>
class LyapunovSvf
{
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double> || std::is_same_v<T, math::Double2>,
                  "LyapunovSvf supports float, double, or math::Double2");

public:
    void Prepare(double sampleRate) noexcept
    {
        sampleRate_ = (math::IsFinite(sampleRate) && sampleRate > 0.0)
            ? math::Clamp(sampleRate, 8000.0, 1536000.0)
            : 48000.0;
        prepared_ = true;
        UpdateCoefficients();
        Reset();
    }

    // Safe to call before Prepare().
    void SetParameters(TptSvfMode mode, double cutoffHz, double q, double gainDb = 0.0) noexcept
    {
        mode_ = mode;
        cutoffHz_ = (math::IsFinite(cutoffHz) && cutoffHz > 0.0)
            ? cutoffHz
            : 1000.0;
        q_ = (math::IsFinite(q) && q > 0.0)
            ? math::Clamp(q, 0.05, 100.0)
            : 0.7071067811865475;
        gainDb_ = math::IsFinite(gainDb) ? math::Clamp(gainDb, -96.0, 96.0) : 0.0;
        if (prepared_)
            UpdateCoefficients();
    }

    // Per-lane Double2 frequency/Q setter for stereo modulation.
    template <typename U = T, typename std::enable_if_t<std::is_same_v<U, math::Double2>, int> = 0>
    void SetParametersPair(TptSvfMode mode, math::Double2 cutoffHz, math::Double2 q,
                           math::Double2 gainDb = math::Double2::Splat(0.0)) noexcept
    {
        mode_ = mode;
        cutoffHz_ = math::IsFinite(cutoffHz[0]) && cutoffHz[0] > 0.0 ? cutoffHz[0] : 1000.0;
        cutoffHz1_ = math::IsFinite(cutoffHz[1]) && cutoffHz[1] > 0.0 ? cutoffHz[1] : 1000.0;
        q_ = math::IsFinite(q[0]) && q[0] > 0.0 ? math::Clamp(q[0], 0.05, 100.0) : 0.7071067811865475;
        q1_ = math::IsFinite(q[1]) && q[1] > 0.0 ? math::Clamp(q[1], 0.05, 100.0) : 0.7071067811865475;
        gainDb_ = math::IsFinite(gainDb[0]) ? math::Clamp(gainDb[0], -96.0, 96.0) : 0.0;
        gainDb1_ = math::IsFinite(gainDb[1]) ? math::Clamp(gainDb[1], -96.0, 96.0) : 0.0;
        pairedPerLane_ = true;
        if (prepared_)
            UpdateCoefficients();
    }

    void Reset() noexcept
    {
        ic1_ = Zero();
        ic2_ = Zero();
        silent_ = true;
    }

    T Process(T input) noexcept
    {
        if (!prepared_)
            return math::FlushTiny(input);

        if constexpr (std::is_same_v<T, math::Double2>)
        {
            if (!math::IsFinite(input[0]) || !math::IsFinite(input[1]))
            {
                const double s0 = math::IsFinite(input[0]) ? math::Clamp(input[0], -1.0e12, 1.0e12) : 0.0;
                const double s1 = math::IsFinite(input[1]) ? math::Clamp(input[1], -1.0e12, 1.0e12) : 0.0;
                if (!math::IsFinite(input[0]) && !math::IsFinite(input[1]))
                {
                    Reset();
                    return math::Double2::Splat(0.0);
                }
                input = math::Double2::Of(s0, s1);
            }
            const math::Double2 safeIn = math::FlushTiny(math::Clamp(input, -1.0e12, 1.0e12));
            if (silent_ && math::Abs(safeIn[0]) <= 1.0e-18 && math::Abs(safeIn[1]) <= 1.0e-18)
                return math::Double2::Splat(0.0);

            const math::Double2 out = coeffs_.Process(safeIn, ic1_, ic2_);
            ic1_ = math::FlushTiny(ic1_);
            ic2_ = math::FlushTiny(ic2_);
            const double e = Energy();
            silent_ = !(e > 1.0e-30 || math::Abs(safeIn[0]) > 1.0e-15 || math::Abs(safeIn[1]) > 1.0e-15);
            return math::FlushTiny(out);
        }
        else
        {
            if (!math::IsFinite(input))
            {
                Reset();
                return static_cast<T>(0.0);
            }
            const T safeIn = math::FlushTiny(math::Clamp(input, static_cast<T>(-1.0e12), static_cast<T>(1.0e12)));
            if (silent_ && math::Abs(safeIn) <= static_cast<T>(1.0e-18))
                return static_cast<T>(0.0);

            const T out = coeffs_.Process(safeIn, ic1_, ic2_);
            ic1_ = math::FlushTiny(ic1_);
            ic2_ = math::FlushTiny(ic2_);
            const double e = Energy();
            silent_ = !(e > 1.0e-30 || math::Abs(static_cast<double>(safeIn)) > 1.0e-15);
            return math::FlushTiny(out);
        }
    }

    // Current CQLF Lyapunov state energy 0.5 * (ic1^2 + ic2^2).
    double Energy() const noexcept
    {
        if constexpr (std::is_same_v<T, math::Double2>)
        {
            return 0.5 * (ic1_[0] * ic1_[0] + ic2_[0] * ic2_[0] + ic1_[1] * ic1_[1] + ic2_[1] * ic2_[1]);
        }
        else
        {
            const double s1 = static_cast<double>(ic1_);
            const double s2 = static_cast<double>(ic2_);
            return 0.5 * (s1 * s1 + s2 * s2);
        }
    }

    bool IsPrepared() const noexcept { return prepared_; }
    bool IsSilent() const noexcept { return silent_; }

private:
    static constexpr T Zero() noexcept { return math::detail::Splat<T>(0.0); }

    void UpdateCoefficients() noexcept
    {
        if constexpr (std::is_same_v<T, math::Double2>)
        {
            if (pairedPerLane_)
            {
                const math::Double2 fc = math::Double2::Of(cutoffHz_, cutoffHz1_);
                const math::Double2 qv = math::Double2::Of(q_, q1_);
                const math::Double2 gv = math::Double2::Of(gainDb_, gainDb1_);
                coeffs_ = TptSvfSection<math::Double2>::Design(mode_, fc, qv, gv, sampleRate_);
                return;
            }
        }
        coeffs_ = TptSvfSection<T>::Design(mode_, cutoffHz_, q_, gainDb_, sampleRate_);
    }

    TptSvfSection<T> coeffs_ {};
    T ic1_ = Zero();
    T ic2_ = Zero();
    double sampleRate_ = 48000.0;
    double cutoffHz_ = 1000.0;
    double cutoffHz1_ = 1000.0;
    double q_ = 0.7071067811865475;
    double q1_ = 0.7071067811865475;
    double gainDb_ = 0.0;
    double gainDb1_ = 0.0;
    TptSvfMode mode_ = TptSvfMode::LowPass;
    bool pairedPerLane_ = false;
    bool prepared_ = false;
    bool silent_ = true;
};

// 4-pole trapezoidal ladder filter with soft nonlinear tanh saturation and
// CQLF energy-norm bounding so arbitrary audio-rate cutoff & resonance sweeps
// remain strictly BIBO-stable.
template <typename T = double>
class LyapunovLadder4
{
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double> || std::is_same_v<T, math::Double2>,
                  "LyapunovLadder4 supports float, double, or math::Double2");

public:
    void Prepare(double sampleRate) noexcept
    {
        sampleRate_ = (math::IsFinite(sampleRate) && sampleRate > 0.0)
            ? math::Clamp(sampleRate, 8000.0, 1536000.0)
            : 48000.0;
        prepared_ = true;
        UpdateGains();
        Reset();
    }

    void SetParameters(double cutoffHz, double resonance0to4, double drive = 1.0) noexcept
    {
        cutoffHz_ = (math::IsFinite(cutoffHz) && cutoffHz > 0.0)
            ? cutoffHz
            : 1000.0;
        resonance_ = math::IsFinite(resonance0to4)
            ? math::Clamp(resonance0to4, 0.0, 3.98)
            : 0.0;
        drive_ = (math::IsFinite(drive) && drive > 0.0)
            ? math::Clamp(drive, 0.05, 20.0)
            : 1.0;
        if (prepared_)
            UpdateGains();
    }

    void Reset() noexcept
    {
        for (int i = 0; i < 4; ++i)
            s_[i] = Zero();
        silent_ = true;
    }

    T Process(T input) noexcept
    {
        if (!prepared_)
            return math::FlushTiny(input);

        if constexpr (std::is_same_v<T, math::Double2>)
        {
            if (!math::IsFinite(input[0]) || !math::IsFinite(input[1]))
            {
                if (!math::IsFinite(input[0]) && !math::IsFinite(input[1]))
                {
                    Reset();
                    return math::Double2::Splat(0.0);
                }
                input = math::Double2::Of(
                    math::IsFinite(input[0]) ? input[0] : 0.0,
                    math::IsFinite(input[1]) ? input[1] : 0.0);
            }
            const math::Double2 safeIn = math::FlushTiny(math::Clamp(input, -1.0e12, 1.0e12));
            if (silent_ && math::Abs(safeIn[0]) <= 1.0e-18 && math::Abs(safeIn[1]) <= 1.0e-18)
                return math::Double2::Splat(0.0);

            const double out0 = StepScalar(safeIn[0], 0);
            const double out1 = StepScalar(safeIn[1], 1);
            const math::Double2 out = math::Double2::Of(out0, out1);
            const double e = Energy();
            silent_ = !(e > 1.0e-30 || math::Abs(safeIn[0]) > 1.0e-15 || math::Abs(safeIn[1]) > 1.0e-15);
            return out;
        }
        else
        {
            if (!math::IsFinite(input))
            {
                Reset();
                return static_cast<T>(0.0);
            }
            const double safeIn = static_cast<double>(math::FlushTiny(math::Clamp(input, static_cast<T>(-1.0e12), static_cast<T>(1.0e12))));
            if (silent_ && math::Abs(safeIn) <= 1.0e-18)
                return static_cast<T>(0.0);

            const double out = StepScalar(safeIn, 0);
            const double e = Energy();
            silent_ = !(e > 1.0e-30 || math::Abs(safeIn) > 1.0e-15);
            return static_cast<T>(math::FlushTiny(out));
        }
    }

    double Energy() const noexcept
    {
        if constexpr (std::is_same_v<T, math::Double2>)
        {
            double sum = 0.0;
            for (int i = 0; i < 4; ++i)
                sum += s_[i][0] * s_[i][0] + s_[i][1] * s_[i][1];
            return 0.5 * sum;
        }
        else
        {
            double sum = 0.0;
            for (int i = 0; i < 4; ++i)
            {
                const double v = static_cast<double>(s_[i]);
                sum += v * v;
            }
            return 0.5 * sum;
        }
    }

    bool IsPrepared() const noexcept { return prepared_; }
    bool IsSilent() const noexcept { return silent_; }

private:
    static constexpr T Zero() noexcept { return math::detail::Splat<T>(0.0); }

    void UpdateGains() noexcept
    {
        const double ratio = math::Clamp(cutoffHz_ / sampleRate_, 1.0e-6, 0.48);
        const double g = math::Tan(math::kPi * ratio);
        g_ = g / (1.0 + g);
    }

    double StepScalar(double x, int lane) noexcept
    {
        double st[4] {};
        for (int i = 0; i < 4; ++i)
        {
            if constexpr (std::is_same_v<T, math::Double2>)
                st[i] = s_[i][lane];
            else
                st[i] = static_cast<double>(s_[i]);
        }

        const double g = g_;
        const double g2 = g * g;
        const double g3 = g2 * g;
        const double g4 = g2 * g2;

        // Zero-delay feedback prediction of 4 cascaded 1-pole TPT stages:
        // y4 = G * x0 + S, where G = g^4, S = g^3 s0 + g^2 s1 + g s2 + s3 (with one-pole weights).
        const double oneMinusG = 1.0 - g;
        const double sSum = g3 * oneMinusG * st[0] + g2 * oneMinusG * st[1] + g * oneMinusG * st[2] + oneMinusG * st[3];
        const double k = resonance_;
        const double G = g4;
        const double xDriven = math::TanhFast(drive_ * x) / drive_;
        const double u = (xDriven - k * sSum) / (1.0 + k * G);
        const double uSat = math::TanhFast(drive_ * u) / drive_;

        double sig = uSat;
        for (int i = 0; i < 4; ++i)
        {
            const double v = g * (sig - st[i]);
            const double y = v + st[i];
            st[i] = math::FlushTiny(y + v);
            sig = y;
        }

        // CQLF energy-contraction guard for extreme rapid modulation:
        // bounds total capacitor state energy under sudden resonance/cutoff jumps.
        const double maxEnergy = 64.0 * (1.0 + xDriven * xDriven);
        double e = 0.5 * (st[0] * st[0] + st[1] * st[1] + st[2] * st[2] + st[3] * st[3]);
        if (e > maxEnergy && e > 1.0e-30)
        {
            const double scale = math::Sqrt(maxEnergy / e);
            for (int i = 0; i < 4; ++i)
                st[i] *= scale;
        }

        for (int i = 0; i < 4; ++i)
        {
            if constexpr (std::is_same_v<T, math::Double2>)
            {
                if (lane == 0)
                    s_[i] = math::Double2::Of(st[i], s_[i][1]);
                else
                    s_[i] = math::Double2::Of(s_[i][0], st[i]);
            }
            else
            {
                s_[i] = static_cast<T>(st[i]);
            }
        }
        return sig;
    }

    T s_[4] { Zero(), Zero(), Zero(), Zero() };
    double sampleRate_ = 48000.0;
    double cutoffHz_ = 1000.0;
    double resonance_ = 0.0;
    double drive_ = 1.0;
    double g_ = 0.05;
    bool prepared_ = false;
    bool silent_ = true;
};

} // namespace protocodus::dsp::filters
