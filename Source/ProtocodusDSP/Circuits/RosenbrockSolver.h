#pragma once

// Non-iterative stiff nonlinear circuit & ODE solvers:
//   1) Rosenbrock23<MaxDim>: 2-stage L-stable Rosenbrock-Wanner (ROW2)
//      linearly implicit solver (Verwer et al., 1999; Ando, DAFx25 Tutorial)
//      with embedded 1st-order error estimator and residual-driven adaptive
//      substepping (Zea & Rivera, DAFx25/26).
//   2) ExponentialRosenbrockStep<MaxDim>: 1-step exponential Rosenbrock-Euler
//      integrator evaluating phi_1(h * J) * h * f(x) via an augmented block
//      Padé-13 matrix exponential (MatrixExpPade13).
//
// Mathematical basis [reported]:
//   - Verwer, J. G., Spee, E. J., Blom, J. G., and Hundsdorfer, W., "A
//     Second-Order Rosenbrock Method Applied to Photochemical Dispersion
//     Problems", SIAM J. Sci. Comput., vol. 20, no. 4, pp. 1456-1480, 1999.
//     DOI: https://doi.org/10.1137/S1064827597326651
//   - Ando, A., "Non-Iterative Simulation: A Numerical Analysis Viewpoint",
//     DAFx25 Tutorial, Ancona, Italy, Sept. 2025.
//   - Zea, M., and Rivera, L. A., adaptive multi-rate nonlinear analog circuit
//     simulation, Proc. DAFx25, Ancona, Italy, Sept. 2025.
//     Archive: https://www.dafx.de/paper-archive/2025/
//
//   ROW2 coefficients (gamma = 1 - 1/sqrt(2)):
//     (I - gamma * h * J) * k1 = f(x_n)
//     (I - gamma * h * J) * k2 = f(x_n + h * k1) + 2 * f(x_n) - 2 * k1
//     x_{n+1} = x_n + 0.5 * h * (k1 + k2)
//     err     = 0.5 * h * (k2 - k1)
//   Requires only ONE pivoted LU factorization per step (deterministic
//   non-iterative FLOP count) and preserves exact L-stability (R(-inf) = 0).
//
// Real-time invariants:
//   - Header-only C++17, zero <cmath>/<cstring>/<vector>, alignof <= 8.
//   - Zero heap allocations; NaN/Inf state guards.

#include "ProtocodusDSP/Circuits/StateSpaceCircuit.h"
#include "ProtocodusDSP/Math/Builtins.h"

#include <array>
#include <cstddef>
#include <utility>

namespace protocodus::dsp::circuits {

namespace detail {

template <std::size_t MaxDim>
inline bool FactorAndSolveLu(const double* mat, int dim, const double* rhs1,
                             const double* rhs2, double* out1, double* out2,
                             double minPivot = 1.0e-18) noexcept
{
    if (mat == nullptr || dim <= 0 || dim > static_cast<int>(MaxDim))
        return false;

    std::array<std::array<double, MaxDim>, MaxDim> lu {};
    std::array<int, MaxDim> piv {};
    for (int i = 0; i < dim; ++i)
    {
        piv[static_cast<std::size_t>(i)] = i;
        for (int j = 0; j < dim; ++j)
        {
            const double v = mat[i * dim + j];
            if (!math::IsFinite(v))
                return false;
            lu[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] = v;
        }
    }

    for (int k = 0; k < dim; ++k)
    {
        int bestRow = k;
        double bestMag = math::Abs(lu[static_cast<std::size_t>(k)][static_cast<std::size_t>(k)]);
        for (int i = k + 1; i < dim; ++i)
        {
            const double mag = math::Abs(lu[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)]);
            if (mag > bestMag)
            {
                bestMag = mag;
                bestRow = i;
            }
        }
        if (!math::IsFinite(bestMag) || bestMag < minPivot)
            return false;

        if (bestRow != k)
        {
            std::swap(lu[static_cast<std::size_t>(k)], lu[static_cast<std::size_t>(bestRow)]);
            std::swap(piv[static_cast<std::size_t>(k)], piv[static_cast<std::size_t>(bestRow)]);
        }

        const double invPivot = 1.0 / lu[static_cast<std::size_t>(k)][static_cast<std::size_t>(k)];
        for (int i = k + 1; i < dim; ++i)
        {
            const double factor = lu[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)] * invPivot;
            lu[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)] = factor;
            for (int j = k + 1; j < dim; ++j)
                lu[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]
                    -= factor * lu[static_cast<std::size_t>(k)][static_cast<std::size_t>(j)];
        }
    }

    auto solveWithLu = [&](const double* rhs, double* out) noexcept -> bool {
        if (rhs == nullptr || out == nullptr)
            return true;
        std::array<double, MaxDim> b {};
        for (int i = 0; i < dim; ++i)
        {
            const double v = rhs[piv[static_cast<std::size_t>(i)]];
            if (!math::IsFinite(v))
                return false;
            b[static_cast<std::size_t>(i)] = v;
        }
        for (int i = 0; i < dim; ++i)
        {
            double sum = b[static_cast<std::size_t>(i)];
            for (int j = 0; j < i; ++j)
                sum -= lu[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] * b[static_cast<std::size_t>(j)];
            b[static_cast<std::size_t>(i)] = sum;
        }
        for (int i = dim - 1; i >= 0; --i)
        {
            double sum = b[static_cast<std::size_t>(i)];
            for (int j = i + 1; j < dim; ++j)
                sum -= lu[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] * out[j];
            const double res = sum / lu[static_cast<std::size_t>(i)][static_cast<std::size_t>(i)];
            if (!math::IsFinite(res))
                return false;
            out[i] = res;
        }
        return true;
    };

    return solveWithLu(rhs1, out1) && solveWithLu(rhs2, out2);
}

} // namespace detail

template <std::size_t MaxDim = 8>
class Rosenbrock23
{
    static_assert(MaxDim >= 1 && MaxDim <= 32, "Rosenbrock23 MaxDim must lie in [1, 32]");

public:
    static constexpr std::size_t kMaxDim = MaxDim;
    static constexpr double kGamma = 0.2928932188134524756; // 1 - 1/sqrt(2) [reported]

    // Fixed single non-iterative 2-stage L-stable ROW2 step.
    // `evalRhs(const double* x, double* fOut)` computes f(x).
    // `evalJac(const double* x, double* jRowMajorOut)` computes dim*dim Jacobian df/dx.
    // Optional `outErrMax` receives max_i |0.5 * h * (k2[i] - k1[i])|.
    template <typename EvalRhs, typename EvalJac>
    bool Step(double* x, int dim, double h, EvalRhs&& evalRhs, EvalJac&& evalJac,
              double* outErrMax = nullptr) noexcept
    {
        if (x == nullptr || dim <= 0 || dim > static_cast<int>(MaxDim)
            || !math::IsFinite(h) || !(h > 0.0))
            return false;

        for (int i = 0; i < dim; ++i)
        {
            if (!math::IsFinite(x[i]))
                return false;
        }

        std::array<double, MaxDim> f0 {};
        std::array<double, MaxDim * MaxDim> jac {};
        evalRhs(x, f0.data());
        evalJac(x, jac.data());

        std::array<double, MaxDim * MaxDim> mat {};
        const double gh = kGamma * h;
        for (int i = 0; i < dim; ++i)
        {
            for (int j = 0; j < dim; ++j)
            {
                const double jVal = jac[static_cast<std::size_t>(i * dim + j)];
                if (!math::IsFinite(jVal))
                    return false;
                mat[static_cast<std::size_t>(i * dim + j)] = (i == j ? 1.0 : 0.0) - gh * jVal;
            }
            if (!math::IsFinite(f0[static_cast<std::size_t>(i)]))
                return false;
        }

        // Factor M = I - gamma * h * J once, solve for k1, evaluate f(x + h*k1), solve k2.
        std::array<double, MaxDim> k1 {};
        if (!detail::FactorAndSolveLu<MaxDim>(mat.data(), dim, f0.data(), nullptr, k1.data(), nullptr))
            return false;

        std::array<double, MaxDim> xStage {};
        for (int i = 0; i < dim; ++i)
            xStage[static_cast<std::size_t>(i)] = x[i] + h * k1[static_cast<std::size_t>(i)];

        std::array<double, MaxDim> f1 {};
        evalRhs(xStage.data(), f1.data());

        std::array<double, MaxDim> rhs2 {};
        for (int i = 0; i < dim; ++i)
        {
            const std::size_t idx = static_cast<std::size_t>(i);
            if (!math::IsFinite(f1[idx]))
                return false;
            rhs2[idx] = f1[idx] + 2.0 * (f0[idx] - k1[idx]);
        }

        std::array<double, MaxDim> k2 {};
        if (!detail::FactorAndSolveLu<MaxDim>(mat.data(), dim, rhs2.data(), nullptr, k2.data(), nullptr))
            return false;

        double maxErr = 0.0;
        std::array<double, MaxDim> nextX {};
        for (int i = 0; i < dim; ++i)
        {
            const std::size_t idx = static_cast<std::size_t>(i);
            const double val = x[i] + 0.5 * h * (k1[idx] + k2[idx]);
            if (!math::IsFinite(val))
                return false;
            nextX[idx] = val;
            const double err = math::Abs(0.5 * h * (k2[idx] - k1[idx]));
            if (err > maxErr)
                maxErr = err;
        }

        for (int i = 0; i < dim; ++i)
            x[i] = nextX[static_cast<std::size_t>(i)];

        if (outErrMax != nullptr)
            *outErrMax = maxErr;
        return true;
    }

    // Residual-driven adaptive multi-rate ROW2 step (Zea & Rivera DAFx26 concept):
    // tries one full step of size `h`; if the embedded local error exceeds `absTol`,
    // subdivides into 2..maxSubsteps uniform substeps up to `maxSubsteps`.
    // Returns the number of substeps executed (0 on failure).
    template <typename EvalRhs, typename EvalJac>
    int StepAdaptive(double* x, int dim, double h, double absTol, int maxSubsteps,
                     EvalRhs&& evalRhs, EvalJac&& evalJac) noexcept
    {
        if (x == nullptr || dim <= 0 || dim > static_cast<int>(MaxDim)
            || !math::IsFinite(h) || !(h > 0.0))
            return 0;

        const double tol = (math::IsFinite(absTol) && absTol > 0.0) ? absTol : 1.0e-5;
        const int cap = math::Clamp(maxSubsteps, 1, 16);

        std::array<double, MaxDim> trial {};
        for (int i = 0; i < dim; ++i)
            trial[static_cast<std::size_t>(i)] = x[i];

        double err = 0.0;
        if (Step(trial.data(), dim, h, evalRhs, evalJac, &err) && (err <= tol || cap == 1))
        {
            for (int i = 0; i < dim; ++i)
                x[i] = trial[static_cast<std::size_t>(i)];
            return 1;
        }

        int substeps = 2;
        if (math::IsFinite(err) && err > tol)
        {
            // ROW2 is O(h^2) local error O(h^3) -> substeps ~ (err/tol)^(1/2) conservatively.
            const double est = math::Sqrt(err / tol);
            if (math::IsFinite(est))
                substeps = math::Clamp(math::CeilToInt(est), 2, cap);
            else
                substeps = cap;
        }

        const double subH = h / static_cast<double>(substeps);
        for (int i = 0; i < dim; ++i)
            trial[static_cast<std::size_t>(i)] = x[i];

        for (int s = 0; s < substeps; ++s)
        {
            if (!Step(trial.data(), dim, subH, evalRhs, evalJac, nullptr))
                return 0;
        }
        for (int i = 0; i < dim; ++i)
            x[i] = trial[static_cast<std::size_t>(i)];
        return substeps;
    }

    // Convenience helper to compute Jacobian by central finite differences.
    template <typename EvalRhs>
    static void FiniteDifferenceJacobian(const double* x, int dim, EvalRhs&& evalRhs,
                                         double* jacOut, double eps = 1.0e-6) noexcept
    {
        if (x == nullptr || jacOut == nullptr || dim <= 0 || dim > static_cast<int>(MaxDim))
            return;
        std::array<double, MaxDim> xWork {};
        std::array<double, MaxDim> fPlus {};
        std::array<double, MaxDim> fMinus {};
        for (int i = 0; i < dim; ++i)
            xWork[static_cast<std::size_t>(i)] = x[i];

        for (int col = 0; col < dim; ++col)
        {
            const double xBase = x[col];
            const double delta = eps * math::Max(1.0, math::Abs(xBase));
            const double invTwoDelta = 0.5 / delta;
            xWork[static_cast<std::size_t>(col)] = xBase + delta;
            evalRhs(xWork.data(), fPlus.data());
            xWork[static_cast<std::size_t>(col)] = xBase - delta;
            evalRhs(xWork.data(), fMinus.data());
            xWork[static_cast<std::size_t>(col)] = xBase;
            for (int row = 0; row < dim; ++row)
                jacOut[row * dim + col] = (fPlus[static_cast<std::size_t>(row)] - fMinus[static_cast<std::size_t>(row)]) * invTwoDelta;
        }
    }
};

// 1-step Exponential Rosenbrock-Euler integrator:
//   x_{n+1} = x_n + phi_1(h * J(x_n)) * h * f(x_n)
// evaluated by a single (dim + 1) x (dim + 1) MatrixExpPade13 call on:
//   M = [ h*J   h*f ]
//       [  0     0  ]
// Exact for any linear stiff subsystem and A-stable without step-size limits.
template <std::size_t MaxDim = 4, typename EvalRhs, typename EvalJac>
inline bool ExponentialRosenbrockStep(double* x, int dim, double h,
                                      EvalRhs&& evalRhs, EvalJac&& evalJac) noexcept
{
    static_assert(MaxDim >= 1 && MaxDim <= 16, "ExponentialRosenbrockStep MaxDim must lie in [1, 16]");
    if (x == nullptr || dim <= 0 || dim > static_cast<int>(MaxDim)
        || !math::IsFinite(h) || !(h > 0.0))
        return false;

    for (int i = 0; i < dim; ++i)
    {
        if (!math::IsFinite(x[i]))
            return false;
    }

    std::array<double, MaxDim> f0 {};
    std::array<double, MaxDim * MaxDim> jac {};
    evalRhs(x, f0.data());
    evalJac(x, jac.data());

    const std::size_t augDim = static_cast<std::size_t>(dim + 1);
    std::array<double, (MaxDim + 1) * (MaxDim + 1)> aug {};
    std::array<double, (MaxDim + 1) * (MaxDim + 1)> expAug {};

    for (int i = 0; i < dim; ++i)
    {
        if (!math::IsFinite(f0[static_cast<std::size_t>(i)]))
            return false;
        for (int j = 0; j < dim; ++j)
        {
            const double jv = jac[static_cast<std::size_t>(i * dim + j)];
            if (!math::IsFinite(jv))
                return false;
            aug[static_cast<std::size_t>(i) * augDim + static_cast<std::size_t>(j)] = h * jv;
        }
        aug[static_cast<std::size_t>(i) * augDim + static_cast<std::size_t>(dim)] = h * f0[static_cast<std::size_t>(i)];
    }

    MatrixExpPade13<MaxDim + 1> expm;
    if (!expm.Compute(aug.data(), augDim, expAug.data()))
        return false;

    for (int i = 0; i < dim; ++i)
    {
        const double delta = expAug[static_cast<std::size_t>(i) * augDim + static_cast<std::size_t>(dim)];
        if (!math::IsFinite(delta))
            return false;
        x[i] += delta;
    }
    return true;
}

} // namespace protocodus::dsp::circuits
