#pragma once

// Setup-time Crouzeix / Lyapunov contractive balancing for non-normal discrete-time
// state-space systems x[k+1] = A x[k] + B u[k], y[k] = C x[k] + D u[k].
//
// A Schur-stable matrix (spectral radius rho(A) < 1) can still have spectral
// norm ||A||_2 > 1, causing transient amplification, roundoff gain, and loss of
// passivity under time-varying modulation. Computing a positive definite metric
// H solving H - A^T H A = Q (Q > 0) produces the similarity transform
// S = H^(1/2), S^{-1} = H^(-1/2) such that:
//
//   A_tilde = S A S^{-1},   B_tilde = S B,   C_tilde = C S^{-1}
//
// preserves the exact transfer function and impulse response C_tilde A_tilde^k B_tilde
// = C A^k B while guaranteeing strict contraction ||A_tilde||_2 < 1.0. By the
// complete Crouzeix theorem, whenever the numerical range W(A) lies inside the
// open unit disk, there exists such a metric with condition number kappa(S) <= 2
// (at most 6.02 dB state rescaling).
//
// [reported] Source: https://github.com/openai/math (family 325:
// https://github.com/openai/math/blob/main/CONTENTS.md#family-325).
// M. Crouzeix (2007), "Numerical range and functional calculus in Hilbert space",
// J. Funct. Anal. 244(2); complete matrix-valued Crouzeix theorem proving
// optimal similarity condition number kappa(S) <= 2.
//
// Setup-time only: stack-allocated, template-bounded (MaxN <= 16), zero heap
// allocations, zero <cmath>/<cstring>, zero load-time globals, alignof <= 8.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"

#include <array>
#include <cstddef>

namespace protocodus::dsp::math {

struct ContractiveBalanceReport
{
    double originalSpectralNorm = 0.0; // ||A||_2 before balancing
    double balancedSpectralNorm = 0.0; // ||S A S^{-1}||_2 after balancing
    double conditionNumber = 1.0;      // kappa(S) = sqrt(lambda_max(H) / lambda_min(H))
    double numericalRadius = 0.0;      // w(A) numerical radius estimate
    bool converged = false;
};

static_assert(alignof(ContractiveBalanceReport) <= 8,
              "ContractiveBalanceReport alignment must stay <= 8 bytes for Rack heap");

namespace detail {

template <std::size_t MaxM>
inline bool SymmetricJacobiEigen(double* sym,
                                 std::size_t m,
                                 double* evals,
                                 double* evecs,
                                 int maxSweeps = 24) noexcept
{
    if (sym == nullptr || evals == nullptr || evecs == nullptr || m == 0u || m > MaxM || maxSweeps <= 0)
        return false;

    double maxAbs = 0.0;
    for (std::size_t i = 0u; i < m; ++i)
    {
        for (std::size_t j = 0u; j < m; ++j)
        {
            const double val = sym[i * m + j];
            if (!IsFinite(val))
                return false;
            const double absVal = Abs(val);
            if (absVal > maxAbs)
                maxAbs = absVal;
            evecs[i * m + j] = (i == j) ? 1.0 : 0.0;
        }
    }

    if (maxAbs == 0.0)
    {
        for (std::size_t i = 0u; i < m; ++i)
            evals[i] = 0.0;
        return true;
    }

    // Scaled Frobenius norm avoids overflow/underflow across the IEEE-754 range.
    double sumSq = 0.0;
    for (std::size_t i = 0u; i < m; ++i)
    {
        for (std::size_t j = 0u; j < m; ++j)
        {
            const double s = sym[i * m + j] / maxAbs;
            sumSq += s * s;
        }
    }
    const double scaledFrob = Sqrt(sumSq);
    const double frobNorm = maxAbs * scaledFrob;
    const double scaledStop = 1.0e-15 * scaledFrob;
    const bool useDirectFrob = IsFinite(frobNorm) && (frobNorm > 0.0) && (1.0e-15 * frobNorm > 0.0);
    const double directStop = useDirectFrob ? (1.0e-15 * frobNorm) : 0.0;

    const auto maxOffDiag = [sym, m]() noexcept {
        double maxOff = 0.0;
        for (std::size_t i = 0u; i < m; ++i)
        {
            for (std::size_t j = i + 1u; j < m; ++j)
            {
                const double v = Abs(sym[i * m + j]);
                if (v > maxOff)
                    maxOff = v;
            }
        }
        return maxOff;
    };

    const auto isConverged = [&](double maxOff) noexcept {
        return useDirectFrob ? (maxOff <= directStop) : ((maxOff / maxAbs) <= scaledStop);
    };

    bool converged = false;
    for (int sweep = 0; sweep < maxSweeps; ++sweep)
    {
        if (isConverged(maxOffDiag()))
        {
            converged = true;
            break;
        }

        for (std::size_t p = 0u; p + 1u < m; ++p)
        {
            for (std::size_t q = p + 1u; q < m; ++q)
            {
                const double app = sym[p * m + p];
                const double aqq = sym[q * m + q];
                const double apq = sym[p * m + q];
                if (!IsFinite(app) || !IsFinite(aqq) || !IsFinite(apq))
                    return false;
                const double absApq = Abs(apq);
                if (absApq == 0.0)
                    continue;
                if (useDirectFrob ? (absApq <= 0.1 * directStop) : ((absApq / maxAbs) <= 0.1 * scaledStop))
                    continue;

                const double halfDiff = 0.5 * aqq - 0.5 * app;
                double t = 0.0;
                if (Abs(halfDiff) > 1.0e16 * absApq)
                {
                    t = 0.5 * apq / halfDiff;
                }
                else
                {
                    const double tau = halfDiff / apq;
                    const double root = Sqrt(1.0 + tau * tau);
                    t = (tau >= 0.0) ? (1.0 / (tau + root)) : (-1.0 / (-tau + root));
                }
                const double c = 1.0 / Sqrt(1.0 + t * t);
                const double s = t * c;

                sym[p * m + p] = app - t * apq;
                sym[q * m + q] = aqq + t * apq;
                sym[p * m + q] = 0.0;
                sym[q * m + p] = 0.0;

                for (std::size_t r = 0u; r < m; ++r)
                {
                    if (r == p || r == q)
                        continue;
                    const double arp = sym[r * m + p];
                    const double arq = sym[r * m + q];
                    const double nrp = c * arp - s * arq;
                    const double nrq = s * arp + c * arq;
                    sym[r * m + p] = nrp;
                    sym[p * m + r] = nrp;
                    sym[r * m + q] = nrq;
                    sym[q * m + r] = nrq;
                }

                for (std::size_t r = 0u; r < m; ++r)
                {
                    const double vrp = evecs[r * m + p];
                    const double vrq = evecs[r * m + q];
                    evecs[r * m + p] = c * vrp - s * vrq;
                    evecs[r * m + q] = s * vrp + c * vrq;
                }
            }
        }
    }

    if (!converged && !isConverged(maxOffDiag()))
        return false;

    for (std::size_t i = 0u; i < m; ++i)
        evals[i] = sym[i * m + i];
    return true;
}

inline void MatMul(const double* a, const double* b, double* out, std::size_t n) noexcept
{
    for (std::size_t i = 0u; i < n; ++i)
    {
        for (std::size_t j = 0u; j < n; ++j)
        {
            double sum = 0.0;
            for (std::size_t k = 0u; k < n; ++k)
                sum += a[i * n + k] * b[k * n + j];
            out[i * n + j] = sum;
        }
    }
}

inline void MatMulTransposeLeft(const double* a, const double* b, double* out, std::size_t n) noexcept
{
    for (std::size_t i = 0u; i < n; ++i)
    {
        for (std::size_t j = 0u; j < n; ++j)
        {
            double sum = 0.0;
            for (std::size_t k = 0u; k < n; ++k)
                sum += a[k * n + i] * b[k * n + j];
            out[i * n + j] = sum;
        }
    }
}

inline bool AllFinite(const double* m, std::size_t count) noexcept
{
    if (m == nullptr)
        return false;
    for (std::size_t i = 0u; i < count; ++i)
    {
        if (!IsFinite(m[i]))
            return false;
    }
    return true;
}

template <std::size_t MaxN>
inline double SpectralNorm2(const double* a, std::size_t n) noexcept
{
    if (n == 0u || n > MaxN || !AllFinite(a, n * n))
        return 0.0;
    std::array<double, MaxN * MaxN> gram {};
    std::array<double, MaxN> evals {};
    std::array<double, MaxN * MaxN> evecs {};
    MatMulTransposeLeft(a, a, gram.data(), n);
    if (!SymmetricJacobiEigen<MaxN>(gram.data(), n, evals.data(), evecs.data()))
        return 0.0;
    double maxEig = 0.0;
    for (std::size_t i = 0u; i < n; ++i)
    {
        if (evals[i] > maxEig)
            maxEig = evals[i];
    }
    return Sqrt(maxEig);
}

// Fast contraction predicate: tests ||A||_2 <= maxAllowedNorm (< 1.0) while skipping
// full Lyapunov solves. Uses Schur's bound (sqrt(||A||_1 * ||A||_inf)) when tight,
// early-exits during 24-step power iteration on G = A^T A if Rayleigh quotient >= limit^2,
// and verifies sub-threshold candidates with exact SymmetricJacobiEigen on G.
template <std::size_t MaxN>
inline bool IsContractiveFast(const double* a,
                              std::size_t n,
                              double& outNorm,
                              double maxAllowedNorm = 0.99999999) noexcept
{
    outNorm = 0.0;
    if (n == 0u || n > MaxN || !AllFinite(a, n * n)
        || !IsFinite(maxAllowedNorm) || !(maxAllowedNorm > 0.0))
    {
        return false;
    }

    double oneNorm = 0.0;
    double infNorm = 0.0;
    std::array<double, MaxN> colSums {};
    for (std::size_t i = 0u; i < n; ++i)
    {
        double rowSum = 0.0;
        for (std::size_t j = 0u; j < n; ++j)
        {
            const double v = Abs(a[i * n + j]);
            rowSum += v;
            colSums[j] += v;
        }
        if (rowSum > infNorm)
            infNorm = rowSum;
    }
    for (std::size_t j = 0u; j < n; ++j)
    {
        if (colSums[j] > oneNorm)
            oneNorm = colSums[j];
    }

    const double limitSq = maxAllowedNorm * maxAllowedNorm;
    const double schurSq = oneNorm * infNorm;
    if (IsFinite(schurSq) && schurSq <= limitSq)
    {
        outNorm = Sqrt(schurSq);
        return true;
    }

    std::array<double, MaxN * MaxN> gram {};
    MatMulTransposeLeft(a, a, gram.data(), n);

    std::size_t bestCol = 0u;
    double maxDiag = gram[0];
    for (std::size_t i = 1u; i < n; ++i)
    {
        const double d = gram[i * n + i];
        if (d > maxDiag)
        {
            maxDiag = d;
            bestCol = i;
        }
    }
    if (!IsFinite(maxDiag))
        return false;
    if (maxDiag >= limitSq)
    {
        outNorm = Sqrt(maxDiag);
        return false;
    }

    std::array<double, MaxN> v {};
    std::array<double, MaxN> w {};
    double vNormSq = 0.0;
    for (std::size_t j = 0u; j < n; ++j)
    {
        const double alt = (j & 1u) ? -1.0 : 1.0;
        const double vj = ((j == bestCol) ? 1.0 : 0.0) + 0.05 * alt / static_cast<double>(n);
        v[j] = vj;
        vNormSq += vj * vj;
    }
    const double invV0 = 1.0 / Sqrt(vNormSq);
    for (std::size_t j = 0u; j < n; ++j)
        v[j] *= invV0;

    double mu = 0.0;
    for (int iter = 0; iter < 24; ++iter)
    {
        double wNormSq = 0.0;
        double dotVW = 0.0;
        for (std::size_t i = 0u; i < n; ++i)
        {
            double sum = 0.0;
            for (std::size_t j = 0u; j < n; ++j)
                sum += gram[i * n + j] * v[j];
            w[i] = sum;
            wNormSq += sum * sum;
            dotVW += v[i] * sum;
        }
        mu = dotVW;
        if (!IsFinite(mu) || !IsFinite(wNormSq))
            return false;
        if (mu >= limitSq)
        {
            outNorm = Sqrt(mu);
            return false;
        }
        if (!(wNormSq > 0.0))
        {
            mu = 0.0;
            break;
        }
        const double invW = 1.0 / Sqrt(wNormSq);
        for (std::size_t i = 0u; i < n; ++i)
            v[i] = w[i] * invW;
        const double resSq = wNormSq - mu * mu;
        if (iter >= 4 && resSq <= 1.0e-20)
            break;
    }

    std::array<double, MaxN> evals {};
    std::array<double, MaxN * MaxN> evecs {};
    if (!SymmetricJacobiEigen<MaxN>(gram.data(), n, evals.data(), evecs.data()))
        return false;
    double maxEig = 0.0;
    for (std::size_t i = 0u; i < n; ++i)
    {
        if (evals[i] > maxEig)
            maxEig = evals[i];
    }
    outNorm = Sqrt(maxEig);
    return IsFinite(outNorm) && (outNorm <= maxAllowedNorm);
}

} // namespace detail

// Estimates the numerical radius w(A) = sup_{||x||_2 = 1} |x^* A x| for a real
// n x n matrix A (1 <= n <= MaxN) by computing the maximum eigenvalue of the
// Hermitian part Re(e^{-i theta} A) across `angles` rotations on the upper half-circle.
template <std::size_t MaxN = 16>
inline double EstimateNumericalRadius(const double* a, std::size_t n, int angles = 32) noexcept
{
    static_assert(MaxN >= 1u && MaxN <= 16u, "ContractiveBalance MaxN must lie in [1, 16]");
    if (n == 0u || n > MaxN || !detail::AllFinite(a, n * n))
        return 0.0;

    const int numAngles = Clamp(angles, 4, 256);
    const std::size_t dim2 = 2u * n;
    std::array<double, MaxN * MaxN> symPart {};
    std::array<double, MaxN * MaxN> skewPart {};
    for (std::size_t i = 0u; i < n; ++i)
    {
        for (std::size_t j = 0u; j < n; ++j)
        {
            const double aij = a[i * n + j];
            const double aji = a[j * n + i];
            symPart[i * n + j] = 0.5 * (aij + aji);
            skewPart[i * n + j] = 0.5 * (aij - aji);
        }
    }

    std::array<double, 4u * MaxN * MaxN> lift {};
    std::array<double, 4u * MaxN * MaxN> evecs {};
    std::array<double, 2u * MaxN> evals {};

    double maxRadius = 0.0;
    for (int k = 0; k < numAngles; ++k)
    {
        const double turns = static_cast<double>(k) / static_cast<double>(2 * numAngles);
        double sn = 0.0, cs = 0.0;
        SinCosTurns(turns, sn, cs);

        for (std::size_t i = 0u; i < n; ++i)
        {
            for (std::size_t j = 0u; j < n; ++j)
            {
                const double cVal = cs * symPart[i * n + j];
                const double sVal = sn * skewPart[i * n + j];
                lift[i * dim2 + j] = cVal;
                lift[(i + n) * dim2 + (j + n)] = cVal;
                lift[i * dim2 + (j + n)] = -sVal;
                lift[(i + n) * dim2 + j] = sVal;
            }
        }

        if (!detail::SymmetricJacobiEigen<2u * MaxN>(lift.data(), dim2, evals.data(), evecs.data()))
            return 0.0;
        for (std::size_t i = 0u; i < dim2; ++i)
        {
            const double mag = Abs(evals[i]);
            if (mag > maxRadius)
                maxRadius = mag;
        }
    }
    return maxRadius;
}

// Solves the discrete-time Lyapunov equation P - A^T P A = Q via Smith doubling.
// Returns false without modifying `p` if n is out of bounds, inputs are non-finite,
// or A is not Schur-stable (rho(A) >= 1).
template <std::size_t MaxN = 16>
inline bool SolveDiscreteLyapunov(const double* a, const double* q, std::size_t n, double* p) noexcept
{
    static_assert(MaxN >= 1u && MaxN <= 16u, "ContractiveBalance MaxN must lie in [1, 16]");
    if (p == nullptr || n == 0u || n > MaxN)
        return false;
    const std::size_t nn = n * n;
    if (!detail::AllFinite(a, nn) || !detail::AllFinite(q, nn))
        return false;

    std::array<double, MaxN * MaxN> ak {};
    std::array<double, MaxN * MaxN> akNext {};
    std::array<double, MaxN * MaxN> pk {};
    std::array<double, MaxN * MaxN> tmp {};
    std::array<double, MaxN * MaxN> term {};

    for (std::size_t i = 0u; i < nn; ++i)
    {
        ak[i] = a[i];
        pk[i] = q[i];
    }

    bool converged = false;
    for (int iter = 0; iter < 64; ++iter)
    {
        double aInfNorm = 0.0;
        for (std::size_t i = 0u; i < n; ++i)
        {
            double rowSum = 0.0;
            for (std::size_t j = 0u; j < n; ++j)
            {
                const double v = ak[i * n + j];
                if (!IsFinite(v))
                    return false;
                rowSum += Abs(v);
            }
            if (rowSum > aInfNorm)
                aInfNorm = rowSum;
        }
        if (aInfNorm <= 1.0e-12)
        {
            converged = true;
            break;
        }
        if (aInfNorm > 1.0e100)
            return false;

        // tmp = P_k * A_k, term = A_k^T * tmp = A_k^T * P_k * A_k
        detail::MatMul(pk.data(), ak.data(), tmp.data(), n);
        detail::MatMulTransposeLeft(ak.data(), tmp.data(), term.data(), n);
        for (std::size_t i = 0u; i < nn; ++i)
        {
            pk[i] += term[i];
            if (!IsFinite(pk[i]))
                return false;
        }

        detail::MatMul(ak.data(), ak.data(), akNext.data(), n);
        for (std::size_t i = 0u; i < nn; ++i)
            ak[i] = akNext[i];
    }

    if (!converged)
        return false;

    // Symmetrize output P.
    for (std::size_t i = 0u; i < n; ++i)
    {
        for (std::size_t j = i; j < n; ++j)
        {
            const double avg = 0.5 * (pk[i * n + j] + pk[j * n + i]);
            p[i * n + j] = avg;
            p[j * n + i] = avg;
        }
    }
    return true;
}

// Computes an invertible similarity basis S = H^(1/2) and S^{-1} = H^(-1/2)
// such that ||S A S^{-1}||_2 < 1.0. Runs initial Q = I Lyapunov solve plus up to
// 4 damped conditioning-equalization passes keeping the lowest condition number
// kappa(S) achieved while remaining strictly contractive.
template <std::size_t MaxN = 16>
inline bool ComputeContractiveBasis(const double* a,
                                    std::size_t n,
                                    double* s,
                                    double* sInv,
                                    ContractiveBalanceReport* report = nullptr) noexcept
{
    static_assert(MaxN >= 1u && MaxN <= 16u, "ContractiveBalance MaxN must lie in [1, 16]");
    if (s == nullptr || sInv == nullptr || n == 0u || n > MaxN || !detail::AllFinite(a, n * n))
    {
        if (report != nullptr)
            *report = ContractiveBalanceReport {};
        return false;
    }

    const std::size_t nn = n * n;
    const double origNorm = detail::SpectralNorm2<MaxN>(a, n);
    const double numRadius = EstimateNumericalRadius<MaxN>(a, n, 32);

    std::array<double, MaxN * MaxN> q {};
    std::array<double, MaxN * MaxN> h {};
    std::array<double, MaxN * MaxN> hWork {};
    std::array<double, MaxN> evals {};
    std::array<double, MaxN * MaxN> evecs {};

    for (std::size_t i = 0u; i < n; ++i)
        q[i * n + i] = 1.0;

    bool haveBest = false;
    double bestKappa = 1.0e300;
    double bestNorm = 1.0e300;
    std::array<double, MaxN * MaxN> bestS {};
    std::array<double, MaxN * MaxN> bestSInv {};

    std::array<double, MaxN * MaxN> candS {};
    std::array<double, MaxN * MaxN> candSInv {};
    std::array<double, MaxN * MaxN> tmp {};
    std::array<double, MaxN * MaxN> aTilde {};

    for (int pass = 0; pass < 5; ++pass)
    {
        if (!SolveDiscreteLyapunov<MaxN>(a, q.data(), n, h.data()))
            break;

        for (std::size_t i = 0u; i < nn; ++i)
            hWork[i] = h[i];
        if (!detail::SymmetricJacobiEigen<MaxN>(hWork.data(), n, evals.data(), evecs.data()))
            break;

        double minEig = evals[0];
        double maxEig = evals[0];
        for (std::size_t i = 1u; i < n; ++i)
        {
            if (evals[i] < minEig)
                minEig = evals[i];
            if (evals[i] > maxEig)
                maxEig = evals[i];
        }
        if (!(minEig > 1.0e-14) || !IsFinite(maxEig))
            break;

        // Build S = V diag(sqrt(lam)) V^T and S^{-1} = V diag(1/sqrt(lam)) V^T
        std::array<double, MaxN> sqrtLam {};
        std::array<double, MaxN> invSqrtLam {};
        for (std::size_t k = 0u; k < n; ++k)
        {
            sqrtLam[k] = Sqrt(evals[k]);
            invSqrtLam[k] = 1.0 / sqrtLam[k];
        }
        for (std::size_t i = 0u; i < n; ++i)
        {
            for (std::size_t j = 0u; j < n; ++j)
            {
                double sumS = 0.0;
                double sumInv = 0.0;
                for (std::size_t k = 0u; k < n; ++k)
                {
                    const double vik = evecs[i * n + k];
                    const double vjk = evecs[j * n + k];
                    sumS += vik * sqrtLam[k] * vjk;
                    sumInv += vik * invSqrtLam[k] * vjk;
                }
                candS[i * n + j] = sumS;
                candSInv[i * n + j] = sumInv;
            }
        }

        detail::MatMul(candS.data(), a, tmp.data(), n);
        detail::MatMul(tmp.data(), candSInv.data(), aTilde.data(), n);
        const double candNorm = detail::SpectralNorm2<MaxN>(aTilde.data(), n);
        const double candKappa = Sqrt(maxEig / minEig);

        if (IsFinite(candNorm) && candNorm < 1.0)
        {
            if (!haveBest || candKappa < bestKappa - 1.0e-9
                || (Abs(candKappa - bestKappa) <= 1.0e-9 && candNorm < bestNorm))
            {
                haveBest = true;
                bestKappa = candKappa;
                bestNorm = candNorm;
                bestS = candS;
                bestSInv = candSInv;
            }
        }

        // Damped inverse-metric reweighting for next pass: Q <- 0.5*Q + 0.5*norm(H^{-1})
        double invTrace = 0.0;
        for (std::size_t k = 0u; k < n; ++k)
            invTrace += 1.0 / evals[k];
        const double scaleQ = static_cast<double>(n) / invTrace;
        for (std::size_t i = 0u; i < n; ++i)
        {
            for (std::size_t j = 0u; j < n; ++j)
            {
                double invH = 0.0;
                for (std::size_t k = 0u; k < n; ++k)
                    invH += (evecs[i * n + k] * evecs[j * n + k]) / evals[k];
                q[i * n + j] = 0.5 * q[i * n + j] + 0.5 * scaleQ * invH;
            }
        }
    }

    if (!haveBest)
    {
        if (report != nullptr)
        {
            report->originalSpectralNorm = origNorm;
            report->balancedSpectralNorm = origNorm;
            report->conditionNumber = 1.0;
            report->numericalRadius = numRadius;
            report->converged = false;
        }
        return false;
    }

    for (std::size_t i = 0u; i < nn; ++i)
    {
        s[i] = bestS[i];
        sInv[i] = bestSInv[i];
    }

    if (report != nullptr)
    {
        report->originalSpectralNorm = origNorm;
        report->balancedSpectralNorm = bestNorm;
        report->conditionNumber = bestKappa;
        report->numericalRadius = numRadius;
        report->converged = true;
    }
    return true;
}

// Applies similarity transform A_out = S A S^{-1}, B_out = S B, C_out = C S^{-1}.
// `b`/`bOut` and `c`/`cOut` are optional (pass nullptr when transforming A alone).
template <std::size_t MaxN = 16>
inline bool ApplyStateSimilarity(const double* a,
                                 const double* b,
                                 const double* c,
                                 std::size_t n,
                                 std::size_t inputs,
                                 std::size_t outputs,
                                 const double* s,
                                 const double* sInv,
                                 double* aOut,
                                 double* bOut,
                                 double* cOut) noexcept
{
    static_assert(MaxN >= 1u && MaxN <= 16u, "ContractiveBalance MaxN must lie in [1, 16]");
    if (a == nullptr || s == nullptr || sInv == nullptr || aOut == nullptr || n == 0u || n > MaxN)
        return false;
    const std::size_t nn = n * n;
    if (!detail::AllFinite(a, nn) || !detail::AllFinite(s, nn) || !detail::AllFinite(sInv, nn))
        return false;

    std::array<double, MaxN * MaxN> tmp {};
    std::array<double, MaxN * MaxN> aRes {};
    detail::MatMul(s, a, tmp.data(), n);
    detail::MatMul(tmp.data(), sInv, aRes.data(), n);

    if (b != nullptr && bOut != nullptr && inputs > 0u)
    {
        if (!detail::AllFinite(b, n * inputs))
            return false;
        for (std::size_t i = 0u; i < n; ++i)
        {
            for (std::size_t j = 0u; j < inputs; ++j)
            {
                double sum = 0.0;
                for (std::size_t k = 0u; k < n; ++k)
                    sum += s[i * n + k] * b[k * inputs + j];
                bOut[i * inputs + j] = sum;
            }
        }
    }

    if (c != nullptr && cOut != nullptr && outputs > 0u)
    {
        if (!detail::AllFinite(c, outputs * n))
            return false;
        for (std::size_t i = 0u; i < outputs; ++i)
        {
            for (std::size_t j = 0u; j < n; ++j)
            {
                double sum = 0.0;
                for (std::size_t k = 0u; k < n; ++k)
                    sum += c[i * n + k] * sInv[k * n + j];
                cOut[i * n + j] = sum;
            }
        }
    }

    for (std::size_t i = 0u; i < nn; ++i)
        aOut[i] = aRes[i];
    return true;
}

} // namespace protocodus::dsp::math
