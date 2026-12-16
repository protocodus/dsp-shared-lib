#pragma once

// Band-limited 1D Unbalanced Optimal Transport (Sinkhorn-Knopp) spectral
// envelope interpolator for real-time audio morphing.
//
// Acoustic & mathematical basis [reported]:
//   Valdivia, D., Renaud, M., Cazelles, E., and Fevotte, C., "Audio Signal
//   Interpolation using Optimal Transportation of Spectrograms",
//   arXiv:2502.15430 [eess.SP], Feb. 2025
//   (URL: https://arxiv.org/abs/2502.15430), specialized to real-time 1D
//   frequency-axis frames via banded Sinkhorn scaling and WFR birth/death.
//
//   Given nonnegative spectral envelopes a, b in R_+^N along a monotone
//   coordinate grid x_0 < x_1 < ... < x_{N-1} (e.g., log-frequency bins):
//     1) Precompute banded Gibbs kernel K_{ij} = exp(-(x_i - x_j)^2 / epsilon)
//        for |i - j| <= W (`halfBandwidth`), keeping each iteration O(N * W).
//     2) Run M unbalanced Sinkhorn updates with KL marginal penalty rho:
//          tau = rho / (rho + epsilon) in (0, 1]
//          u_i <- (a_i / (K v)_i)^tau,   v_j <- (b_j / (K^T u)_j)^tau.
//     3) Reconstruct the displacement barycenter at mix alpha in [0, 1]:
//        - Matched mass pi_{ij} = u_i K_{ij} v_j glides smoothly along the
//          frequency axis to x_alpha = (1 - alpha) x_i + alpha x_j.
//        - Unmatched marginal residuals r^A_i = max(0, a_i - sum_j pi_{ij})
//          and r^B_j = max(0, b_j - sum_i pi_{ij}) fade cleanly in place
//          (birth/death of distant peaks separated beyond reach ~ sqrt(rho)),
//          preserving exact endpoints (alpha=0 -> a, alpha=1 -> b) with no
//          ghost mid-gap peaks.
//
// Real-time invariants:
//   - Header-only C++17, zero <cmath>/<cstring>/<vector>, alignof <= 8.
//   - Zero heap allocations; O(1) Reset(); NaN/negative/zero input safe.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"

#include <array>
#include <cstddef>

namespace protocodus::dsp::spectral {

template <std::size_t MaxBins = 128>
class UnbalancedTransport1D
{
    static_assert(MaxBins >= 4 && MaxBins <= 512,
                  "UnbalancedTransport1D MaxBins must lie in [4, 512]");

public:
    static constexpr std::size_t kMaxBins = MaxBins;
    static constexpr int kMaxHalfBandwidth = 48;
    static constexpr int kStride = 2 * kMaxHalfBandwidth + 1;

    // Prepare over `bins` uniform coordinates in [0, 1] (or supply custom
    // monotonically non-decreasing `coords`).
    // `epsilon`: entropic blur (in coordinate^2 units); `reachRho`: KL penalty
    // controlling transport reach (~ sqrt(reachRho)).
    void Prepare(int bins, double epsilon = 0.004, double reachRho = 0.04,
                 int halfBandwidth = 24, int iterations = 8,
                 const double* coords = nullptr) noexcept
    {
        bins_ = math::Clamp(bins, 4, static_cast<int>(MaxBins));
        halfBandwidth_ = math::Clamp(halfBandwidth, 1, kMaxHalfBandwidth);
        iterations_ = math::Clamp(iterations, 1, 32);

        const double eps = (math::IsFinite(epsilon) && epsilon > 1.0e-7) ? epsilon : 0.004;
        const double rho = (math::IsFinite(reachRho) && reachRho > 0.0) ? reachRho : 0.04;
        tau_ = rho / (rho + eps);

        if (coords != nullptr)
        {
            double prev = 0.0;
            for (int i = 0; i < bins_; ++i)
            {
                double v = math::IsFinite(coords[i]) ? coords[i] : prev;
                if (i > 0 && v < prev)
                    v = prev;
                coords_[static_cast<std::size_t>(i)] = v;
                prev = v;
            }
        }
        else
        {
            const double invSpan = 1.0 / static_cast<double>(bins_ - 1);
            for (int i = 0; i < bins_; ++i)
                coords_[static_cast<std::size_t>(i)] = static_cast<double>(i) * invSpan;
        }

        // Precompute banded Gibbs kernel K_{ij} = exp(-(x_i - x_j)^2 / eps).
        kernel_.fill(0.0);
        const double invEps = 1.0 / eps;
        for (int i = 0; i < bins_; ++i)
        {
            const double xi = coords_[static_cast<std::size_t>(i)];
            const int jLo = math::Max(0, i - halfBandwidth_);
            const int jHi = math::Min(bins_ - 1, i + halfBandwidth_);
            for (int j = jLo; j <= jHi; ++j)
            {
                const double d = xi - coords_[static_cast<std::size_t>(j)];
                const double arg = d * d * invEps;
                const double kVal = (arg < 45.0) ? math::Exp(-arg) : 0.0;
                kernel_[static_cast<std::size_t>(i * kStride + (j - i + kMaxHalfBandwidth))] = kVal;
            }
        }

        prepared_ = true;
        Reset();
    }

    void Reset() noexcept
    {
        u_.fill(1.0);
        v_.fill(1.0);
    }

    // Interpolate nonnegative spectral envelopes `envA` and `envB` at `alpha` in [0, 1].
    void Interpolate(const double* envA, const double* envB, double alpha, double* out) noexcept
    {
        if (out == nullptr || !prepared_)
            return;

        const double t = math::IsFinite(alpha) ? math::Clamp(alpha, 0.0, 1.0) : 0.5;
        std::array<double, MaxBins> a {};
        std::array<double, MaxBins> b {};
        double maxMass = 0.0;
        double sumA = 0.0;
        double sumB = 0.0;

        for (int i = 0; i < bins_; ++i)
        {
            const double va = (envA != nullptr && math::IsFinite(envA[i]) && envA[i] > 0.0) ? envA[i] : 0.0;
            const double vb = (envB != nullptr && math::IsFinite(envB[i]) && envB[i] > 0.0) ? envB[i] : 0.0;
            a[static_cast<std::size_t>(i)] = va;
            b[static_cast<std::size_t>(i)] = vb;
            sumA += va;
            sumB += vb;
            maxMass = math::Max(maxMass, math::Max(va, vb));
        }

        for (int i = 0; i < bins_; ++i)
            out[i] = 0.0;

        if (!(maxMass > 1.0e-24))
            return;

        if (t <= 1.0e-12)
        {
            for (int i = 0; i < bins_; ++i)
                out[i] = a[static_cast<std::size_t>(i)];
            return;
        }
        if (t >= 1.0 - 1.0e-12)
        {
            for (int i = 0; i < bins_; ++i)
                out[i] = b[static_cast<std::size_t>(i)];
            return;
        }

        if (!(sumA > 1.0e-24) || !(sumB > 1.0e-24))
        {
            for (int i = 0; i < bins_; ++i)
                out[i] = (1.0 - t) * a[static_cast<std::size_t>(i)] + t * b[static_cast<std::size_t>(i)];
            return;
        }

        // Scale inputs by total peak mass so Sinkhorn dual vectors stay O(1).
        const double massScale = math::Max(sumA, sumB);
        const double invScale = 1.0 / massScale;
        for (int i = 0; i < bins_; ++i)
        {
            a[static_cast<std::size_t>(i)] *= invScale;
            b[static_cast<std::size_t>(i)] *= invScale;
            u_[static_cast<std::size_t>(i)] = 1.0;
            v_[static_cast<std::size_t>(i)] = 1.0;
        }

        const double tiny = 1.0e-18;
        for (int iter = 0; iter < iterations_; ++iter)
        {
            for (int i = 0; i < bins_; ++i)
            {
                const int jLo = math::Max(0, i - halfBandwidth_);
                const int jHi = math::Min(bins_ - 1, i + halfBandwidth_);
                const double* kRow = &kernel_[static_cast<std::size_t>(i * kStride + kMaxHalfBandwidth - i)];
                double kv = 0.0;
                for (int j = jLo; j <= jHi; ++j)
                    kv += kRow[j] * v_[static_cast<std::size_t>(j)];
                const double ratio = a[static_cast<std::size_t>(i)] / math::Max(kv, tiny);
                u_[static_cast<std::size_t>(i)] = (ratio > tiny) ? math::Pow(ratio, tau_) : 0.0;
            }

            for (int j = 0; j < bins_; ++j)
            {
                const int iLo = math::Max(0, j - halfBandwidth_);
                const int iHi = math::Min(bins_ - 1, j + halfBandwidth_);
                double kTu = 0.0;
                for (int i = iLo; i <= iHi; ++i)
                {
                    const double kVal = kernel_[static_cast<std::size_t>(i * kStride + (j - i + kMaxHalfBandwidth))];
                    kTu += kVal * u_[static_cast<std::size_t>(i)];
                }
                const double ratio = b[static_cast<std::size_t>(j)] / math::Max(kTu, tiny);
                v_[static_cast<std::size_t>(j)] = (ratio > tiny) ? math::Pow(ratio, tau_) : 0.0;
            }
        }

        // Clamp plan marginals so transported mass never exceeds a_i or b_j even after finite iterations.
        std::array<double, MaxBins> rowSum {};
        std::array<double, MaxBins> colSum {};
        for (int i = 0; i < bins_; ++i)
        {
            const double ui = u_[static_cast<std::size_t>(i)];
            if (!(ui > 0.0))
                continue;
            const int jLo = math::Max(0, i - halfBandwidth_);
            const int jHi = math::Min(bins_ - 1, i + halfBandwidth_);
            const double* kRow = &kernel_[static_cast<std::size_t>(i * kStride + kMaxHalfBandwidth - i)];
            double s = 0.0;
            for (int j = jLo; j <= jHi; ++j)
                s += ui * kRow[j] * v_[static_cast<std::size_t>(j)];
            rowSum[static_cast<std::size_t>(i)] = s;
        }
        // Renormalize u if rowSum overshot a_i due to truncated iterations.
        for (int i = 0; i < bins_; ++i)
        {
            const std::size_t idx = static_cast<std::size_t>(i);
            if (rowSum[idx] > a[idx] && rowSum[idx] > 1.0e-30)
                u_[idx] *= (a[idx] / rowSum[idx]);
        }
        rowSum.fill(0.0);
        for (int i = 0; i < bins_; ++i)
        {
            const double ui = u_[static_cast<std::size_t>(i)];
            if (!(ui > 0.0))
                continue;
            const int jLo = math::Max(0, i - halfBandwidth_);
            const int jHi = math::Min(bins_ - 1, i + halfBandwidth_);
            const double* kRow = &kernel_[static_cast<std::size_t>(i * kStride + kMaxHalfBandwidth - i)];
            for (int j = jLo; j <= jHi; ++j)
            {
                const double pij = ui * kRow[j] * v_[static_cast<std::size_t>(j)];
                rowSum[static_cast<std::size_t>(i)] += pij;
                colSum[static_cast<std::size_t>(j)] += pij;
            }
        }
        for (int j = 0; j < bins_; ++j)
        {
            const std::size_t idx = static_cast<std::size_t>(j);
            if (colSum[idx] > b[idx] && colSum[idx] > 1.0e-30)
                v_[idx] *= (b[idx] / colSum[idx]);
        }

        // Splat transported plan pi_{ij} along interpolated coordinate x_t = (1-t)*x_i + t*x_j
        // and add linear birth/death of unmatched residuals.
        rowSum.fill(0.0);
        colSum.fill(0.0);
        for (int i = 0; i < bins_; ++i)
        {
            const double ui = u_[static_cast<std::size_t>(i)];
            if (!(ui > 0.0))
                continue;
            const double xi = coords_[static_cast<std::size_t>(i)];
            const int jLo = math::Max(0, i - halfBandwidth_);
            const int jHi = math::Min(bins_ - 1, i + halfBandwidth_);
            const double* kRow = &kernel_[static_cast<std::size_t>(i * kStride + kMaxHalfBandwidth - i)];
            int cursor = jLo;

            for (int j = jLo; j <= jHi; ++j)
            {
                const double pij = ui * kRow[j] * v_[static_cast<std::size_t>(j)];
                if (!(pij > 1.0e-20))
                    continue;
                rowSum[static_cast<std::size_t>(i)] += pij;
                colSum[static_cast<std::size_t>(j)] += pij;

                const double xTarget = (1.0 - t) * xi + t * coords_[static_cast<std::size_t>(j)];
                while (cursor + 1 < bins_ && coords_[static_cast<std::size_t>(cursor + 1)] < xTarget)
                    ++cursor;
                while (cursor > 0 && coords_[static_cast<std::size_t>(cursor)] > xTarget)
                    --cursor;

                if (cursor + 1 < bins_)
                {
                    const double x0 = coords_[static_cast<std::size_t>(cursor)];
                    const double x1 = coords_[static_cast<std::size_t>(cursor + 1)];
                    const double span = x1 - x0;
                    const double frac = (span > 1.0e-18) ? math::Clamp((xTarget - x0) / span, 0.0, 1.0) : 0.0;
                    out[cursor] += pij * (1.0 - frac);
                    out[cursor + 1] += pij * frac;
                }
                else
                {
                    out[bins_ - 1] += pij;
                }
            }
        }

        for (int i = 0; i < bins_; ++i)
        {
            const std::size_t idx = static_cast<std::size_t>(i);
            const double resA = math::Max(0.0, a[idx] - rowSum[idx]);
            const double resB = math::Max(0.0, b[idx] - colSum[idx]);
            out[i] = (out[i] + (1.0 - t) * resA + t * resB) * massScale;
        }
    }

    void Interpolate(const float* envA, const float* envB, float alpha, float* out) noexcept
    {
        if (out == nullptr || !prepared_)
            return;
        std::array<double, MaxBins> da {};
        std::array<double, MaxBins> db {};
        std::array<double, MaxBins> dout {};
        for (int i = 0; i < bins_; ++i)
        {
            da[static_cast<std::size_t>(i)] = (envA != nullptr) ? static_cast<double>(envA[i]) : 0.0;
            db[static_cast<std::size_t>(i)] = (envB != nullptr) ? static_cast<double>(envB[i]) : 0.0;
        }
        Interpolate(da.data(), db.data(), static_cast<double>(alpha), dout.data());
        for (int i = 0; i < bins_; ++i)
            out[i] = static_cast<float>(dout[static_cast<std::size_t>(i)]);
    }

    int Bins() const noexcept { return bins_; }
    bool IsPrepared() const noexcept { return prepared_; }

private:
    int bins_ = 0;
    int halfBandwidth_ = 24;
    int iterations_ = 8;
    double tau_ = 0.9;
    bool prepared_ = false;

    std::array<double, MaxBins> coords_ {};
    std::array<double, MaxBins> u_ {};
    std::array<double, MaxBins> v_ {};
    std::array<double, MaxBins * static_cast<std::size_t>(kStride)> kernel_ {};
};

} // namespace protocodus::dsp::spectral
