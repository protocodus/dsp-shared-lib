#pragma once

#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/LinearAlgebra.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <type_traits>

namespace protocodus::dsp::circuits {

// Mechanical force transmission from the strings through the saddle to a
// piezo element. Supply the instrument's calibration, then fit each string
// load at prepare time. The resulting coefficients are for direct form I.
// The electrical preamp, force scaling and history belong to the caller.
struct PiezoSaddle
{
    double saddleMass;        // kg
    double elementHz;
    double elementLoss;       // inverse Q
    double bridgeConductance; // s/kg

    template <int Taps, int Delay>
    struct Filter
    {
        static constexpr int taps = Taps;
        static constexpr int latencySamples = Delay;
        std::array<float, Taps> b {};
        float a1 {}, a2 {};

        // Convex interpolation preserves the second-order Schur bounds and
        // unit DC in exact arithmetic. The caller supplies a mix in [0, 1].
        void Interpolate(const Filter& left, const Filter& right, float mix) noexcept
        {
            for (std::size_t k = 0; k < b.size(); ++k)
                b[k] = left.b[k] + mix * (right.b[k] - left.b[k]);
            a1 = left.a1 + mix * (right.a1 - left.a1);
            a2 = left.a2 + mix * (right.a2 - left.a2);
        }
    };

    using Direct = Filter<5, 0>;
    using Delayed = Filter<20, 7>;

    // Both designs take a finite host rate (8 to 768 kHz), a nonnegative
    // normal load in N s/m and positive mechanical constants. These rate
    // transitions are calibrated for a 6 kHz underdamped element.
    Direct DesignDirect(double sampleRate, double impedance) const noexcept
    {
        const Response response = Prepare(sampleRate, impedance);
        Direct out;
        const bool ok = sampleRate >= 88200.0 ? Fit<5, 0>(response, out)
                                              : Fit<4, 0>(response, out);
        if (!ok)
            UnityDc(response, out);
        return out;
    }

    // A higher-conductance bridge needs extra causal support near Nyquist.
    // Compensate the seven samples on parallel microphone and room paths.
    // At high rates the narrower normalized band makes the long fit poorly
    // conditioned. Prefix the short fit with exact zeros instead.
    Delayed DesignDelayed(double sampleRate, double impedance) const noexcept
    {
        const Response response = Prepare(sampleRate, impedance);
        Delayed out;
        if (sampleRate >= 16000.0 && sampleRate < 88200.0
            && Fit<Delayed::taps, Delayed::latencySamples>(response, out))
            return out;
        const bool ok = sampleRate < 16000.0 ? Fit<4, 0>(response, out)
                                             : Fit<5, 0>(response, out);
        if (!ok)
            UnityDc(response, out);
        return out;
    }

private:
    struct Response
    {
        double n0, n1, n2, d1, d2; // continuous transfer, d0 == n0
        double period, logSpan;
        double a1, a2, dc;
    };

    Response Prepare(double sampleRate, double impedance) const noexcept
    {
        const double omega0 = 2.0 * math::kPi * elementHz;
        const double stiffness = saddleMass * omega0 * omega0;
        const double loss = elementLoss * stiffness / omega0;
        const double g = bridgeConductance;
        const double n2 = loss * g * saddleMass;
        const double n1 = loss * (1.0 + g * impedance) + stiffness * g * saddleMass;
        const double n0 = stiffness * (1.0 + g * impedance);
        const double d2 = n2 + saddleMass;
        const double d1 = n1 + impedance;
        const double period = 1.0 / sampleRate;
        // Match poles with z = exp(s T). Drop them below 16 kHz to avoid
        // an aliased resonance and fit only the finite impulse response.
        double a1 = 0.0, a2 = 0.0;
        if (sampleRate >= 16000.0)
        {
            const double radius = math::Exp(-0.5 * d1 / d2 * period);
            const double damped = 0.5 * math::Sqrt(std::max(0.0, 4.0 * d2 * n0 - d1 * d1)) / d2;
            a1 = -2.0 * radius * math::Cos(damped * period);
            a2 = radius * radius;
        }
        const double logSpan = math::Log(std::min(20000.0, 0.45 * sampleRate) / 20.0);
        return { n0, n1, n2, d1, d2, period, logSpan, a1, a2, 1.0 + a1 + a2 };
    }

    template <class Output>
    static void UnityDc(const Response& r, Output& out) noexcept
    {
        out.b[Output::latencySamples] = static_cast<float>(r.dc);
        out.a1 = static_cast<float>(r.a1);
        out.a2 = static_cast<float>(r.a2);
    }

    // The undelayed calibration uses a small real normal system. Only the
    // lower triangle is needed for Cholesky. Keep its accumulation order,
    // since changes to rounding can affect the stored taps at high rates.
    template <std::size_t N>
    struct NormalFit
    {
        std::array<std::array<double, N>, N> normal {};
        std::array<double, N> rhs {};

        bool Solve(std::array<double, N>& solution) noexcept
        {
            for (std::size_t j = 0; j < N; ++j)
            {
                for (std::size_t i = j; i < N; ++i)
                {
                    double value = normal[i][j];
                    for (std::size_t k = 0; k < j; ++k)
                        value -= normal[i][k] * normal[j][k];
                    if (i == j)
                    {
                        if (!(value > 0.0))
                            return false;
                        normal[i][j] = math::Sqrt(value);
                    }
                    else
                        normal[i][j] = value / normal[j][j];
                }
            }
            for (std::size_t i = 0; i < N; ++i)
            {
                double v = rhs[i];
                for (std::size_t k = 0; k < i; ++k)
                    v -= normal[i][k] * solution[k];
                solution[i] = v / normal[i][i];
            }
            for (std::size_t i = N; i-- > 0;)
            {
                double v = solution[i];
                for (std::size_t k = i + 1; k < N; ++k)
                    v -= normal[k][i] * solution[k];
                solution[i] = v / normal[i][i];
                if (!math::IsFinite(solution[i]))
                    return false;
            }
            return true;
        }
    };

    template <std::size_t Taps, int Delay, class Output>
    static bool Fit(const Response& r, Output& out) noexcept
    {
        constexpr std::size_t last = Taps - 1;
        constexpr int offset = Output::latencySamples - Delay;
        static_assert(Delay >= 0 && Delay < int(Taps) && offset >= 0
                      && offset + int(Taps) <= Output::taps);
        constexpr bool direct = Output::latencySamples == 0;
        // A single QR workspace covers the full delayed fit and its short
        // fallback. Initialize all storage and check the active column count
        // before passing a row to the streaming solver.
        using Solver = std::conditional_t<direct, NormalFit<last>,
                                           math::GivensQrSolver<Output::taps - 1>>;
        Solver solver {};
        if constexpr (!direct)
        {
            if (!solver.Reset(last))
                return false;
        }

        // Fit H(jw) A(z) z^-Delay on a log grid. Eliminating the last
        // coefficient enforces sum(b) == A(1) before float storage. Both
        // solvers minimize the same weighted complex response error.
        constexpr int points = 256;
        for (int point = 0; point < points; ++point)
        {
            const double frequency = 20.0 * math::Exp(r.logSpan * point / (points - 1));
            const double omega = 2.0 * math::kPi * frequency;
            const double numRe = r.n0 - r.n2 * omega * omega, numIm = r.n1 * omega;
            const double denRe = r.n0 - r.d2 * omega * omega, denIm = r.d1 * omega;
            const double denNorm = denRe * denRe + denIm * denIm;
            const double hRe = (numRe * denRe + numIm * denIm) / denNorm;
            const double hIm = (numIm * denRe - numRe * denIm) / denNorm;
            std::array<double, Taps> re {}, im {};
            re[0] = 1.0;
            for (std::size_t k = 1; k < Taps; ++k)
            {
                math::SinCos(static_cast<double>(k) * omega * r.period, im[k], re[k]);
                im[k] = -im[k];
            }
            const double aRe = 1.0 + r.a1 * re[1] + r.a2 * re[2];
            const double aIm = r.a1 * im[1] + r.a2 * im[2];
            const double haRe = hRe * aRe - hIm * aIm;
            const double haIm = hRe * aIm + hIm * aRe;
            const double targetRe0 = haRe * re[Delay] - haIm * im[Delay];
            const double targetIm0 = haRe * im[Delay] + haIm * re[Delay];
            const double targetRe = targetRe0 - r.dc * re[last];
            const double targetIm = targetIm0 - r.dc * im[last];
            const double magnitude = math::Sqrt(hRe * hRe + hIm * hIm);
            const double scale = magnitude * (aRe * aRe + aIm * aIm);
            for (std::size_t j = 0; j < last; ++j)
            {
                re[j] -= re[last];
                im[j] -= im[last];
            }
            if constexpr (direct)
            {
                const double weight = 1.0 / scale;
                for (std::size_t j = 0; j < last; ++j)
                {
                    solver.rhs[j] += weight * (re[j] * targetRe + im[j] * targetIm);
                    for (std::size_t k = 0; k <= j; ++k)
                        solver.normal[j][k] += weight * (re[j] * re[k] + im[j] * im[k]);
                }
            }
            else
            {
                // QR avoids squaring the condition number in the 19-column fit.
                const double weight = 1.0 / math::Sqrt(scale);
                for (std::size_t j = 0; j < last; ++j)
                {
                    re[j] *= weight;
                    im[j] *= weight;
                }
                if (!solver.AddRow(re.data(), weight * targetRe)
                    || !solver.AddRow(im.data(), weight * targetIm))
                    return false;
            }
        }
        std::array<double, last> solution {};
        if constexpr (direct)
        {
            if (!solver.Solve(solution))
                return false;
        }
        else if (!solver.Solve(solution.data()))
            return false;

        double sum = 0.0;
        for (std::size_t k = 0; k < last; ++k)
        {
            out.b[offset + k] = static_cast<float>(solution[k]);
            sum += solution[k];
        }
        out.b[offset + last] = static_cast<float>(r.dc - sum);
        out.a1 = static_cast<float>(r.a1);
        out.a2 = static_cast<float>(r.a2);
        return true;
    }
};

} // namespace protocodus::dsp::circuits
