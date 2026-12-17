#pragma once

// Ramp-invariant continuous-to-discrete linear state-space solver using
// Higham's degree-13 Pade scaling-and-squaring matrix exponential (`expm`):
//   dx/dt = A x + B u,   y = C x + D u
//   x[n+1] = Phi x[n] + G_prev u[n] + G_curr u[n+1]
//
// Preserves exact analytical trajectories for piecewise-linear inputs with
// zero frequency warping, and damps ultra-stiff switch/contact poles
// (e.g. 1-ohm contact resistance into picofarad capacitance) cleanly without
// bilinear-transform Nyquist ringing. Zero cmath/cstring/vector, alignof <= 8.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/ContractiveBalance.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <array>
#include <cstddef>

namespace protocodus::dsp::circuits {

// Template-bounded scaling-and-squaring degree-13 Pade matrix exponential
// (Higham, SIAM J. Matrix Anal. Appl. 26, 2005).
template <std::size_t MaxN>
class MatrixExpPade13
{
    static_assert(MaxN >= 1, "MaxN must be >= 1");

public:
    static constexpr std::size_t kMaxN = MaxN;

    bool Compute(const double* a, std::size_t n, double* out) noexcept
    {
        if (a == nullptr || out == nullptr || n == 0 || n > MaxN)
            return false;

        constexpr double kTheta13 = 5.371920351148152;
        constexpr double kB[14] = {
            64764752532480000.0, 32382376266240000.0,
            7771770303897600.0,  1187353796428800.0,
            129060195264000.0,   10559470521600.0,
            670442572800.0,      33522128640.0,
            1323241920.0,        40840800.0,
            960960.0,            16380.0,
            182.0,               1.0
        };

        const double norm = OneNorm(a, n);
        if (!math::IsFinite(norm))
            return false;

        int squarings = 0;
        double scale = 1.0;
        double scaledNorm = norm;
        while (scaledNorm > kTheta13 && squarings < 1020)
        {
            scaledNorm *= 0.5;
            scale *= 0.5;
            ++squarings;
        }

        const std::size_t nn = n * n;
        for (std::size_t i = 0; i < nn; ++i)
            x_[i] = a[i] * scale;

        Multiply(x_.data(), x_.data(), x2_.data(), n);
        Multiply(x2_.data(), x2_.data(), x4_.data(), n);
        Multiply(x4_.data(), x2_.data(), x6_.data(), n);

        for (std::size_t i = 0; i < nn; ++i)
            inner_[i] = kB[13] * x6_[i] + kB[11] * x4_[i] + kB[9] * x2_[i];
        Multiply(x6_.data(), inner_.data(), u_.data(), n);
        for (std::size_t i = 0; i < nn; ++i)
            inner_[i] = u_[i] + kB[7] * x6_[i] + kB[5] * x4_[i] + kB[3] * x2_[i];
        for (std::size_t i = 0; i < n; ++i)
            inner_[i * n + i] += kB[1];
        Multiply(x_.data(), inner_.data(), u_.data(), n);

        for (std::size_t i = 0; i < nn; ++i)
            inner_[i] = kB[12] * x6_[i] + kB[10] * x4_[i] + kB[8] * x2_[i];
        Multiply(x6_.data(), inner_.data(), v_.data(), n);
        for (std::size_t i = 0; i < nn; ++i)
            v_[i] += kB[6] * x6_[i] + kB[4] * x4_[i] + kB[2] * x2_[i];
        for (std::size_t i = 0; i < n; ++i)
            v_[i * n + i] += kB[0];

        for (std::size_t i = 0; i < nn; ++i)
        {
            denom_[i] = v_[i] - u_[i];
            numer_[i] = v_[i] + u_[i];
        }
        if (!Solve(denom_.data(), numer_.data(), out, n))
            return false;

        for (int s = 0; s < squarings; ++s)
        {
            Multiply(out, out, x_.data(), n);
            for (std::size_t i = 0; i < nn; ++i)
                out[i] = x_[i];
        }
        return true;
    }

    bool Compute(const double* a, double* out) noexcept
    {
        return Compute(a, MaxN, out);
    }

private:
    static double OneNorm(const double* a, std::size_t n) noexcept
    {
        double norm = 0.0;
        for (std::size_t col = 0; col < n; ++col)
        {
            double sum = 0.0;
            for (std::size_t row = 0; row < n; ++row)
                sum += math::Abs(a[row * n + col]);
            if (!(sum <= norm))
                norm = sum;
        }
        return norm;
    }

    static void Multiply(const double* a, const double* b, double* out, std::size_t n) noexcept
    {
        for (std::size_t row = 0; row < n; ++row)
        {
            double* const outRow = out + row * n;
            for (std::size_t col = 0; col < n; ++col)
                outRow[col] = 0.0;
            for (std::size_t k = 0; k < n; ++k)
            {
                const double aik = a[row * n + k];
                if (aik == 0.0)
                    continue;
                const double* const bRow = b + k * n;
                for (std::size_t col = 0; col < n; ++col)
                    outRow[col] += aik * bRow[col];
            }
        }
    }

    static bool Solve(double* lhs, double* rhs, double* out, std::size_t n) noexcept
    {
        for (std::size_t pivotCol = 0; pivotCol < n; ++pivotCol)
        {
            std::size_t pivotRow = pivotCol;
            double bestMag = math::Abs(lhs[pivotCol * n + pivotCol]);
            for (std::size_t row = pivotCol + 1; row < n; ++row)
            {
                const double mag = math::Abs(lhs[row * n + pivotCol]);
                if (mag > bestMag)
                {
                    bestMag = mag;
                    pivotRow = row;
                }
            }
            if (!(bestMag > 0.0) || !math::IsFinite(bestMag))
                return false;

            if (pivotRow != pivotCol)
            {
                for (std::size_t col = 0; col < n; ++col)
                {
                    const double a = lhs[pivotRow * n + col];
                    lhs[pivotRow * n + col] = lhs[pivotCol * n + col];
                    lhs[pivotCol * n + col] = a;
                    const double b = rhs[pivotRow * n + col];
                    rhs[pivotRow * n + col] = rhs[pivotCol * n + col];
                    rhs[pivotCol * n + col] = b;
                }
            }

            const double pivot = lhs[pivotCol * n + pivotCol];
            for (std::size_t row = pivotCol + 1; row < n; ++row)
            {
                const double factor = lhs[row * n + pivotCol] / pivot;
                if (factor == 0.0)
                    continue;
                for (std::size_t col = pivotCol; col < n; ++col)
                    lhs[row * n + col] -= factor * lhs[pivotCol * n + col];
                for (std::size_t col = 0; col < n; ++col)
                    rhs[row * n + col] -= factor * rhs[pivotCol * n + col];
            }
        }

        for (std::size_t ri = n; ri > 0; --ri)
        {
            const std::size_t row = ri - 1;
            const double diag = lhs[row * n + row];
            for (std::size_t col = 0; col < n; ++col)
            {
                double sum = rhs[row * n + col];
                for (std::size_t k = row + 1; k < n; ++k)
                    sum -= lhs[row * n + k] * out[k * n + col];
                out[row * n + col] = sum / diag;
            }
        }
        return true;
    }

    static constexpr std::size_t kMaxEntries = MaxN * MaxN;
    std::array<double, kMaxEntries> x_ {};
    std::array<double, kMaxEntries> x2_ {};
    std::array<double, kMaxEntries> x4_ {};
    std::array<double, kMaxEntries> x6_ {};
    std::array<double, kMaxEntries> inner_ {};
    std::array<double, kMaxEntries> u_ {};
    std::array<double, kMaxEntries> v_ {};
    std::array<double, kMaxEntries> denom_ {};
    std::array<double, kMaxEntries> numer_ {};
};

// Ramp-invariant linear state-space circuit solver bounded by template capacities.
// Supports runtime active-subspace packing with Double2 vertical 2-row stepping,
// idle silence bypass, and optional (C, D) output mapping.
template <std::size_t MaxStates, std::size_t MaxInputs, std::size_t MaxOutputs = 1>
class StateSpaceCircuit
{
    static_assert(MaxStates >= 1, "MaxStates must be >= 1");
    static_assert(MaxInputs >= 1, "MaxInputs must be >= 1");
    static_assert(MaxOutputs >= 1, "MaxOutputs must be >= 1");

public:
    static constexpr std::size_t kMaxStates = MaxStates;
    static constexpr std::size_t kMaxInputs = MaxInputs;
    static constexpr std::size_t kMaxOutputs = MaxOutputs;
    static constexpr std::size_t kMaxAugmented = MaxStates + 2 * MaxInputs;
    static constexpr std::size_t kMaxContractiveStates = 16;

    void Reset() noexcept
    {
        state_.fill(0.0);
        lastInput_.fill(0.0);
        idle_ = true;
    }

    // Discretizes dx/dt = A x + B u at `sampleRate` using the augmented
    // [x; u; du] Pade-13 matrix exponential. `A` is numStates x numStates
    // row-major; `B` is numStates x numInputs row-major.
    // Defaults C = [I | 0] and D = 0 for `numOutputs` outputs; call SetOutputMatrices
    // to install custom C and D matrices.
    // If previously balanced via BalanceContractive(), unmaps `state_` back to
    // physical coordinates and clears the cached similarity transform.
    bool Discretize(double sampleRate,
                    const double* a, const double* b,
                    std::size_t numStates = MaxStates,
                    std::size_t numInputs = MaxInputs,
                    std::size_t numOutputs = MaxOutputs) noexcept
    {
        if (!(sampleRate > 0.0) || !math::IsFinite(sampleRate) || a == nullptr || b == nullptr)
            return false;
        if (numStates == 0 || numStates > MaxStates || numInputs == 0 || numInputs > MaxInputs
            || numOutputs == 0 || numOutputs > MaxOutputs)
            return false;

        const std::size_t augN = numStates + 2 * numInputs;
        const double h = 1.0 / sampleRate;
        augmented_.fill(0.0);

        for (std::size_t r = 0; r < numStates; ++r)
        {
            for (std::size_t c = 0; c < numStates; ++c)
                augmented_[r * augN + c] = a[r * numStates + c] * h;
            for (std::size_t k = 0; k < numInputs; ++k)
                augmented_[r * augN + numStates + k] = b[r * numInputs + k] * h;
        }
        for (std::size_t k = 0; k < numInputs; ++k)
            augmented_[(numStates + k) * augN + numStates + numInputs + k] = 1.0;

        if (!expm_.Compute(augmented_.data(), augN, expmOut_.data()))
            return false;

        const std::size_t prevStates = numStates_;
        if (balanced_)
        {
            MapStateVector(sInv_.data(), prevStates);
            balanced_ = false;
            s_.fill(0.0);
            sInv_.fill(0.0);
        }
        for (std::size_t i = numStates; i < MaxStates; ++i)
            state_[i] = 0.0;

        numStates_ = numStates;
        numInputs_ = numInputs;
        numOutputs_ = numOutputs;

        phi_.fill(0.0);
        prevInput_.fill(0.0);
        currInput_.fill(0.0);

        for (std::size_t r = 0; r < numStates; ++r)
        {
            for (std::size_t c = 0; c < numStates; ++c)
                phi_[r * MaxStates + c] = expmOut_[r * augN + c];
            for (std::size_t k = 0; k < numInputs; ++k)
            {
                const double level = expmOut_[r * augN + numStates + k];
                const double ramp = expmOut_[r * augN + numStates + numInputs + k];
                prevInput_[r * MaxInputs + k] = level - ramp;
                currInput_[r * MaxInputs + k] = ramp;
            }
        }

        // Default identity C on first min(numOutputs, numStates) states and D = 0.
        c_.fill(0.0);
        d_.fill(0.0);
        const std::size_t diagCount = math::Min(numOutputs, numStates);
        for (std::size_t i = 0; i < diagCount; ++i)
            c_[i * MaxStates + i] = 1.0;

        // Default full active subspace.
        std::array<std::size_t, MaxStates> allStates {};
        for (std::size_t i = 0; i < numStates; ++i)
            allStates[i] = i;
        std::array<std::size_t, MaxInputs> allInputs {};
        for (std::size_t k = 0; k < numInputs; ++k)
            allInputs[k] = k;
        SetActiveSubspace(allStates.data(), numStates, allInputs.data(), numInputs);
        idleIgnored_.fill(false);
        for (std::size_t s = 0; s < numStates_; ++s)
        {
            if (state_[s] != 0.0)
            {
                idle_ = false;
                break;
            }
        }
        return true;
    }

    // Installs output mapping y = C x + D u (in physical coordinates; if already
    // contractive-balanced, C is mapped to the balanced basis as C * S^{-1}).
    // `c` is numOutputs_ x numStates_ row-major (optional, nullptr keeps identity);
    // `d` is numOutputs_ x numInputs_ row-major (optional, nullptr keeps zero).
    void SetOutputMatrices(const double* c, const double* d = nullptr) noexcept
    {
        c_.fill(0.0);
        if (c != nullptr)
        {
            for (std::size_t o = 0; o < numOutputs_; ++o)
                for (std::size_t s = 0; s < numStates_; ++s)
                    c_[o * MaxStates + s] = c[o * numStates_ + s];
        }
        else
        {
            const std::size_t diagCount = math::Min(numOutputs_, numStates_);
            for (std::size_t i = 0; i < diagCount; ++i)
                c_[i * MaxStates + i] = 1.0;
        }

        if (balanced_ && numStates_ > 0 && numStates_ <= kMaxContractiveStates)
        {
            std::array<double, MaxOutputs * MaxStates> transformed {};
            for (std::size_t o = 0; o < numOutputs_; ++o)
            {
                for (std::size_t j = 0; j < numStates_; ++j)
                {
                    double sum = 0.0;
                    for (std::size_t k = 0; k < numStates_; ++k)
                        sum += c_[o * MaxStates + k] * sInv_[k * numStates_ + j];
                    transformed[o * MaxStates + j] = sum;
                }
            }
            c_ = transformed;
        }

        d_.fill(0.0);
        if (d != nullptr)
        {
            for (std::size_t o = 0; o < numOutputs_; ++o)
                for (std::size_t k = 0; k < numInputs_; ++k)
                    d_[o * MaxInputs + k] = d[o * numInputs_ + k];
        }
    }

    // Restricts Process() state propagation to the connected active subspace
    // packed column-major for Double2 stepping. Inactive states retain their values.
    // Must be called while unbalanced (`!IsContractiveBalanced()`): call
    // UnbalanceContractive() first if already balanced.
    bool SetActiveSubspace(const std::size_t* activeStates, std::size_t activeStateCount,
                           const std::size_t* activeInputs, std::size_t activeInputCount) noexcept
    {
        if (balanced_)
            return false;
        if (activeStateCount > numStates_ || activeInputCount > numInputs_)
            return false;
        if (activeStateCount > 0 && activeStates == nullptr)
            return false;
        if (activeInputCount > 0 && activeInputs == nullptr)
            return false;

        for (std::size_t i = 0; i < activeStateCount; ++i)
        {
            if (activeStates[i] >= numStates_)
                return false;
        }
        for (std::size_t c = 0; c < activeInputCount; ++c)
        {
            if (activeInputs[c] >= numInputs_)
                return false;
        }

        activeStateCount_ = activeStateCount;
        activeInputCount_ = activeInputCount;
        for (std::size_t i = 0; i < activeStateCount; ++i)
            activeRows_[i] = activeStates[i];
        for (std::size_t c = 0; c < activeInputCount; ++c)
            activeInputs_[c] = activeInputs[c];

        RebuildActiveSubspaceMatrices();
        return true;
    }

    // Opt-in setup-time Crouzeix / Lyapunov contractive balancing on the full
    // `numStates_ x numStates_` system (requires `1 <= numStates_ <= 16` and
    // `activeStateCount_ == numStates_`, i.e. no partial active subspace).
    // Transforms (Phi, G_prev, G_curr, C) via S = H^(1/2) while preserving D
    // and the exact impulse/transfer function, remaps any existing `state_`
    // cleanly across live parameter re-discretizations (x_new = S_new * x_phys),
    // and rebuilds the active subspace cache.
    bool BalanceContractive(math::ContractiveBalanceReport* report = nullptr) noexcept
    {
        constexpr std::size_t kBalMax = MaxStates <= kMaxContractiveStates ? MaxStates : kMaxContractiveStates;
        if (numStates_ == 0 || numStates_ > kMaxContractiveStates || activeStateCount_ != numStates_)
        {
            if (report != nullptr)
                *report = math::ContractiveBalanceReport {};
            return false;
        }

        const std::size_t n = numStates_;
        std::array<double, kBalMax * kBalMax> physPhi {};
        std::array<double, kBalMax * MaxInputs> physPrev {};
        std::array<double, kBalMax * MaxInputs> physCurr {};
        std::array<double, MaxOutputs * kBalMax> physC {};
        std::array<double, kBalMax> physState {};
        if (!ExtractPhysicalSystem<kBalMax>(physPhi.data(), physPrev.data(), physCurr.data(),
                                            physC.data(), physState.data()))
        {
            if (report != nullptr)
                *report = math::ContractiveBalanceReport {};
            return false;
        }

        std::array<double, kBalMax * kBalMax> sNew {};
        std::array<double, kBalMax * kBalMax> sNewInv {};
        if (!math::ComputeContractiveBasis<kBalMax>(physPhi.data(), n, sNew.data(), sNewInv.data(), report))
            return false;

        return CommitSimilarityTransform<kBalMax>(
            physPhi.data(), physPrev.data(), physCurr.data(), physC.data(), physState.data(),
            sNew.data(), sNewInv.data());
    }

    // Applies a caller-supplied invertible similarity basis (S, S^{-1}) of size
    // `numStates_ x numStates_` (row-major), verifying ||S * S_inv - I||_max < 1e-9
    // before committing, and remapping any existing `state_` via physical
    // coordinates so mid-stream updates are click-free.
    bool ApplySimilarityTransform(const double* s, const double* sInv) noexcept
    {
        constexpr std::size_t kBalMax = MaxStates <= kMaxContractiveStates ? MaxStates : kMaxContractiveStates;
        if (s == nullptr || sInv == nullptr || numStates_ == 0 || numStates_ > kMaxContractiveStates)
            return false;
        const std::size_t n = numStates_;
        const std::size_t nn = n * n;
        for (std::size_t i = 0; i < nn; ++i)
        {
            if (!math::IsFinite(s[i]) || !math::IsFinite(sInv[i]))
                return false;
        }

        double maxInvErr = 0.0;
        for (std::size_t i = 0; i < n; ++i)
        {
            for (std::size_t j = 0; j < n; ++j)
            {
                double sum = 0.0;
                for (std::size_t k = 0; k < n; ++k)
                    sum += s[i * n + k] * sInv[k * n + j];
                if (!math::IsFinite(sum))
                    return false;
                const double err = math::Abs(sum - ((i == j) ? 1.0 : 0.0));
                if (err > maxInvErr)
                    maxInvErr = err;
            }
        }
        if (!(maxInvErr < 1.0e-9))
            return false;

        std::array<double, kBalMax * kBalMax> physPhi {};
        std::array<double, kBalMax * MaxInputs> physPrev {};
        std::array<double, kBalMax * MaxInputs> physCurr {};
        std::array<double, MaxOutputs * kBalMax> physC {};
        std::array<double, kBalMax> physState {};
        if (!ExtractPhysicalSystem<kBalMax>(physPhi.data(), physPrev.data(), physCurr.data(),
                                            physC.data(), physState.data()))
        {
            return false;
        }

        return CommitSimilarityTransform<kBalMax>(
            physPhi.data(), physPrev.data(), physCurr.data(), physC.data(), physState.data(),
            s, sInv);
    }

    // Restores physical state-space coordinates from a balanced basis without
    // losing running state.
    bool UnbalanceContractive() noexcept
    {
        if (!balanced_)
            return true;
        constexpr std::size_t kBalMax = MaxStates <= kMaxContractiveStates ? MaxStates : kMaxContractiveStates;
        if (numStates_ == 0 || numStates_ > kMaxContractiveStates)
            return false;

        const std::size_t n = numStates_;
        std::array<double, kBalMax * kBalMax> physPhi {};
        std::array<double, kBalMax * MaxInputs> physPrev {};
        std::array<double, kBalMax * MaxInputs> physCurr {};
        std::array<double, MaxOutputs * kBalMax> physC {};
        std::array<double, kBalMax> physState {};
        if (!ExtractPhysicalSystem<kBalMax>(physPhi.data(), physPrev.data(), physCurr.data(),
                                            physC.data(), physState.data()))
        {
            return false;
        }

        for (std::size_t r = 0; r < n; ++r)
        {
            for (std::size_t c = 0; c < n; ++c)
                phi_[r * MaxStates + c] = physPhi[r * n + c];
            for (std::size_t k = 0; k < numInputs_; ++k)
            {
                prevInput_[r * MaxInputs + k] = physPrev[r * numInputs_ + k];
                currInput_[r * MaxInputs + k] = physCurr[r * numInputs_ + k];
            }
            state_[r] = math::FlushDenormal(physState[r]);
        }
        for (std::size_t o = 0; o < numOutputs_; ++o)
            for (std::size_t s = 0; s < n; ++s)
                c_[o * MaxStates + s] = physC[o * n + s];

        balanced_ = false;
        s_.fill(0.0);
        sInv_.fill(0.0);
        RebuildActiveSubspaceMatrices();
        return true;
    }

    // Advances the discrete state by one sample and writes `numOutputs_` outputs.
    void Process(const double* inputs, double* outputs) noexcept
    {
        const std::size_t nStates = math::Min(numStates_, MaxStates);
        const std::size_t nInputs = math::Min(numInputs_, MaxInputs);
        const std::size_t nOutputs = math::Min(numOutputs_, MaxOutputs);
        const std::size_t nActStates = math::Min(activeStateCount_, MaxStates);
        const std::size_t nActInputs = math::Min(activeInputCount_, MaxInputs);

        if (nStates == 0)
        {
            if (outputs != nullptr)
                for (std::size_t o = 0; o < nOutputs; ++o)
                    outputs[o] = 0.0;
            return;
        }

        bool allInputsZero = true;
        for (std::size_t k = 0; k < nInputs; ++k)
        {
            const double u = (inputs != nullptr) ? inputs[k] : 0.0;
            if (u != 0.0)
                allInputsZero = false;
        }

        if (idle_ && allInputsZero)
        {
            if (outputs != nullptr)
                for (std::size_t o = 0; o < nOutputs; ++o)
                    outputs[o] = 0.0;
            return;
        }

        std::array<double, MaxStates> activeState {};
        for (std::size_t j = 0; j < nActStates; ++j)
            activeState[j] = state_[activeRows_[j]];

        std::array<double, MaxInputs> prevIn {};
        std::array<double, MaxInputs> currIn {};
        for (std::size_t c = 0; c < nActInputs; ++c)
        {
            const std::size_t k = activeInputs_[c];
            prevIn[c] = lastInput_[k];
            currIn[c] = (inputs != nullptr) ? inputs[k] : 0.0;
        }

        std::array<double, MaxStates> next = state_;

        // Vertical 2-row Double2 stepping preserves exact row accumulation order.
        std::size_t i = 0;
        for (; i + 1 < nActStates; i += 2)
        {
            math::Double2 sum = math::Double2::Splat(0.0);
            for (std::size_t j = 0; j < nActStates; ++j)
            {
                const math::Double2 col = math::Double2::Of(activePhiCol_[j][i], activePhiCol_[j][i + 1]);
                sum += col * math::Double2::Splat(activeState[j]);
            }
            for (std::size_t c = 0; c < nActInputs; ++c)
            {
                const math::Double2 prevW = math::Double2::Of(activePrevCol_[c][i], activePrevCol_[c][i + 1]);
                const math::Double2 currW = math::Double2::Of(activeCurrCol_[c][i], activeCurrCol_[c][i + 1]);
                sum += prevW * math::Double2::Splat(prevIn[c]) + currW * math::Double2::Splat(currIn[c]);
            }
            const double v0 = sum[0];
            const double v1 = sum[1];
            next[activeRows_[i]] = math::Abs(v0) < 1.0e-30 ? 0.0 : v0;
            next[activeRows_[i + 1]] = math::Abs(v1) < 1.0e-30 ? 0.0 : v1;
        }
        if (i < nActStates)
        {
            double sum = 0.0;
            for (std::size_t j = 0; j < nActStates; ++j)
                sum += activePhiCol_[j][i] * activeState[j];
            for (std::size_t c = 0; c < nActInputs; ++c)
                sum += activePrevCol_[c][i] * prevIn[c] + activeCurrCol_[c][i] * currIn[c];
            next[activeRows_[i]] = math::Abs(sum) < 1.0e-30 ? 0.0 : sum;
        }

        state_ = next;
        for (std::size_t k = 0; k < nInputs; ++k)
            lastInput_[k] = (inputs != nullptr) ? inputs[k] : 0.0;

        bool zeroAll = allInputsZero;
        if (zeroAll)
        {
            for (std::size_t s = 0; s < nStates; ++s)
            {
                if (!idleIgnored_[s] && state_[s] != 0.0)
                {
                    zeroAll = false;
                    break;
                }
            }
        }
        idle_ = zeroAll;

        if (outputs != nullptr)
        {
            for (std::size_t o = 0; o < nOutputs; ++o)
            {
                double y = 0.0;
                for (std::size_t s = 0; s < nStates; ++s)
                    y += c_[o * MaxStates + s] * state_[s];
                for (std::size_t k = 0; k < nInputs; ++k)
                    y += d_[o * MaxInputs + k] * lastInput_[k];
                outputs[o] = y;
            }
        }
    }

    double Process(double input) noexcept
    {
        double in[MaxInputs] {};
        double out[MaxOutputs] {};
        in[0] = input;
        Process(in, out);
        return out[0];
    }

    // Note: Phi(), PreviousInputGain(), CurrentInputGain(), SetState(), State(),
    // and States() operate in internal (balanced) coordinates when
    // IsContractiveBalanced() is true (and in physical coordinates otherwise).
    // Use PhysicalState() / PhysicalSetState() to read/write physical coordinates
    // regardless of balancing state.
    double Phi(std::size_t row, std::size_t col) const noexcept { return phi_[row * MaxStates + col]; }
    double PreviousInputGain(std::size_t row, std::size_t input) const noexcept
    {
        return prevInput_[row * MaxInputs + input];
    }
    double CurrentInputGain(std::size_t row, std::size_t input) const noexcept
    {
        return currInput_[row * MaxInputs + input];
    }

    // Operates in internal (balanced) coordinates when IsContractiveBalanced() is true.
    void SetState(std::size_t index, double value) noexcept
    {
        if (index < numStates_)
        {
            state_[index] = value;
            if (!idleIgnored_[index] && value != 0.0)
                idle_ = false;
        }
    }

    // Excludes a decoupled/unobserved state (zero output coupling c_) from
    // blocking idle entry when inactive. Un-ignoring wakes idle if non-zero.
    void SetIdleIgnored(std::size_t index, bool ignored) noexcept
    {
        if (index < MaxStates)
        {
            idleIgnored_[index] = ignored;
            if (!ignored && index < numStates_ && state_[index] != 0.0)
                idle_ = false;
        }
    }

    // Sets physical state `index` to `value`, mapping into internal (balanced)
    // coordinates via S when IsContractiveBalanced() is true.
    bool PhysicalSetState(std::size_t index, double value) noexcept
    {
        if (index >= numStates_ || !math::IsFinite(value))
            return false;
        if (!balanced_)
        {
            state_[index] = math::FlushDenormal(value);
            if (state_[index] != 0.0)
                idle_ = false;
            return true;
        }
        if (numStates_ == 0 || numStates_ > kMaxContractiveStates)
            return false;
        const double curPhys = PhysicalState(index);
        const double delta = value - curPhys;
        if (!math::IsFinite(delta))
            return false;
        for (std::size_t r = 0; r < numStates_; ++r)
        {
            const double updated = state_[r] + s_[r * numStates_ + index] * delta;
            if (!math::IsFinite(updated))
                return false;
            state_[r] = math::FlushDenormal(updated);
            if (state_[r] != 0.0)
                idle_ = false;
        }
        return true;
    }

    // Operates in internal (balanced) coordinates when IsContractiveBalanced() is true.
    double State(std::size_t index) const noexcept { return index < numStates_ ? state_[index] : 0.0; }
    // Always returns state in physical coordinates (maps via S^{-1} when balanced).
    double PhysicalState(std::size_t index) const noexcept
    {
        if (index >= numStates_)
            return 0.0;
        if (!balanced_)
            return state_[index];
        double sum = 0.0;
        for (std::size_t j = 0; j < numStates_; ++j)
            sum += sInv_[index * numStates_ + j] * state_[j];
        return sum;
    }
    // Operates in internal (balanced) coordinates when IsContractiveBalanced() is true.
    const std::array<double, MaxStates>& States() const noexcept { return state_; }
    bool IsIdle() const noexcept { return idle_; }
    bool IsContractiveBalanced() const noexcept { return balanced_; }
    std::size_t StateCount() const noexcept { return numStates_; }
    std::size_t InputCount() const noexcept { return numInputs_; }
    std::size_t OutputCount() const noexcept { return numOutputs_; }
    std::size_t ActiveStateCount() const noexcept { return activeStateCount_; }
    std::size_t ActiveRow(std::size_t index) const noexcept { return index < activeStateCount_ ? activeRows_[index] : 0; }

private:
    void RebuildActiveSubspaceMatrices() noexcept
    {
        for (std::size_t j = 0; j < activeStateCount_; ++j)
        {
            const std::size_t col = activeRows_[j];
            for (std::size_t i = 0; i < activeStateCount_; ++i)
            {
                const std::size_t row = activeRows_[i];
                activePhiCol_[j][i] = phi_[row * MaxStates + col];
            }
        }
        for (std::size_t c = 0; c < activeInputCount_; ++c)
        {
            const std::size_t k = activeInputs_[c];
            for (std::size_t i = 0; i < activeStateCount_; ++i)
            {
                const std::size_t row = activeRows_[i];
                activePrevCol_[c][i] = prevInput_[row * MaxInputs + k];
                activeCurrCol_[c][i] = currInput_[row * MaxInputs + k];
            }
        }
    }

    void MapStateVector(const double* mat, std::size_t n) noexcept
    {
        std::array<double, MaxStates> mapped {};
        for (std::size_t i = 0; i < n; ++i)
        {
            double sum = 0.0;
            for (std::size_t j = 0; j < n; ++j)
                sum += mat[i * n + j] * state_[j];
            mapped[i] = math::FlushDenormal(sum);
        }
        for (std::size_t i = 0; i < n; ++i)
            state_[i] = mapped[i];
        for (std::size_t i = n; i < MaxStates; ++i)
            state_[i] = 0.0;
    }

    template <std::size_t BalMax>
    bool ExtractPhysicalSystem(double* physPhi,
                               double* physPrev,
                               double* physCurr,
                               double* physC,
                               double* physState) const noexcept
    {
        const std::size_t n = numStates_;
        std::array<double, BalMax * BalMax> curPhi {};
        std::array<double, BalMax * MaxInputs> curPrev {};
        std::array<double, BalMax * MaxInputs> curCurr {};
        std::array<double, MaxOutputs * BalMax> curC {};

        for (std::size_t r = 0; r < n; ++r)
        {
            for (std::size_t c = 0; c < n; ++c)
                curPhi[r * n + c] = phi_[r * MaxStates + c];
            for (std::size_t k = 0; k < numInputs_; ++k)
            {
                curPrev[r * numInputs_ + k] = prevInput_[r * MaxInputs + k];
                curCurr[r * numInputs_ + k] = currInput_[r * MaxInputs + k];
            }
        }
        for (std::size_t o = 0; o < numOutputs_; ++o)
            for (std::size_t s = 0; s < n; ++s)
                curC[o * n + s] = c_[o * MaxStates + s];

        if (!balanced_)
        {
            for (std::size_t i = 0; i < n * n; ++i)
                physPhi[i] = curPhi[i];
            for (std::size_t i = 0; i < n * numInputs_; ++i)
            {
                physPrev[i] = curPrev[i];
                physCurr[i] = curCurr[i];
            }
            for (std::size_t i = 0; i < numOutputs_ * n; ++i)
                physC[i] = curC[i];
            for (std::size_t i = 0; i < n; ++i)
                physState[i] = state_[i];
            return true;
        }

        // Unmap: S_old^{-1} * curPhi * S_old, S_old^{-1} * curB, curC * S_old, S_old^{-1} * state_.
        if (!math::ApplyStateSimilarity<BalMax>(
                curPhi.data(), curPrev.data(), curC.data(),
                n, numInputs_, numOutputs_,
                sInv_.data(), s_.data(),
                physPhi, physPrev, physC))
        {
            return false;
        }

        for (std::size_t r = 0; r < n; ++r)
        {
            for (std::size_t k = 0; k < numInputs_; ++k)
            {
                double sum = 0.0;
                for (std::size_t j = 0; j < n; ++j)
                    sum += sInv_[r * n + j] * curCurr[j * numInputs_ + k];
                if (!math::IsFinite(sum))
                    return false;
                physCurr[r * numInputs_ + k] = sum;
            }
            double sumState = 0.0;
            for (std::size_t j = 0; j < n; ++j)
                sumState += sInv_[r * n + j] * state_[j];
            if (!math::IsFinite(sumState))
                return false;
            physState[r] = sumState;
        }
        return true;
    }

    template <std::size_t BalMax>
    bool CommitSimilarityTransform(const double* physPhi,
                                   const double* physPrev,
                                   const double* physCurr,
                                   const double* physC,
                                   const double* physState,
                                   const double* sNew,
                                   const double* sNewInv) noexcept
    {
        const std::size_t n = numStates_;
        std::array<double, BalMax * BalMax> balPhi {};
        std::array<double, BalMax * MaxInputs> balPrev {};
        std::array<double, BalMax * MaxInputs> balCurr {};
        std::array<double, MaxOutputs * BalMax> balC {};
        std::array<double, BalMax> balState {};

        if (!math::ApplyStateSimilarity<BalMax>(
                physPhi, physPrev, physC,
                n, numInputs_, numOutputs_,
                sNew, sNewInv,
                balPhi.data(), balPrev.data(), balC.data()))
        {
            return false;
        }

        for (std::size_t r = 0; r < n; ++r)
        {
            for (std::size_t k = 0; k < numInputs_; ++k)
            {
                double sum = 0.0;
                for (std::size_t j = 0; j < n; ++j)
                    sum += sNew[r * n + j] * physCurr[j * numInputs_ + k];
                if (!math::IsFinite(sum))
                    return false;
                balCurr[r * numInputs_ + k] = sum;
            }
            double sumState = 0.0;
            for (std::size_t j = 0; j < n; ++j)
                sumState += sNew[r * n + j] * physState[j];
            if (!math::IsFinite(sumState))
                return false;
            balState[r] = math::FlushDenormal(sumState);
        }

        for (std::size_t i = 0; i < n * n; ++i)
        {
            if (!math::IsFinite(balPhi[i]))
                return false;
        }
        for (std::size_t i = 0; i < n * numInputs_; ++i)
        {
            if (!math::IsFinite(balPrev[i]))
                return false;
        }
        for (std::size_t i = 0; i < numOutputs_ * n; ++i)
        {
            if (!math::IsFinite(balC[i]))
                return false;
        }

        for (std::size_t r = 0; r < n; ++r)
        {
            for (std::size_t c = 0; c < n; ++c)
                phi_[r * MaxStates + c] = balPhi[r * n + c];
            for (std::size_t k = 0; k < numInputs_; ++k)
            {
                prevInput_[r * MaxInputs + k] = balPrev[r * numInputs_ + k];
                currInput_[r * MaxInputs + k] = balCurr[r * numInputs_ + k];
            }
            state_[r] = balState[r];
        }
        for (std::size_t o = 0; o < numOutputs_; ++o)
            for (std::size_t s = 0; s < n; ++s)
                c_[o * MaxStates + s] = balC[o * n + s];

        s_.fill(0.0);
        sInv_.fill(0.0);
        for (std::size_t i = 0; i < n * n; ++i)
        {
            s_[i] = sNew[i];
            sInv_[i] = sNewInv[i];
        }
        balanced_ = true;
        RebuildActiveSubspaceMatrices();
        return true;
    }

    std::size_t numStates_ = 0;
    std::size_t numInputs_ = 0;
    std::size_t numOutputs_ = 0;
    std::size_t activeStateCount_ = 0;
    std::size_t activeInputCount_ = 0;
    bool idle_ = true;
    bool balanced_ = false;
    std::array<bool, MaxStates> idleIgnored_ {};

    std::array<double, MaxStates * MaxStates> phi_ {};
    std::array<double, MaxStates * MaxInputs> prevInput_ {};
    std::array<double, MaxStates * MaxInputs> currInput_ {};
    std::array<double, MaxOutputs * MaxStates> c_ {};
    std::array<double, MaxOutputs * MaxInputs> d_ {};
    std::array<double, MaxStates> state_ {};
    std::array<double, MaxInputs> lastInput_ {};
    std::array<double, MaxStates * MaxStates> s_ {};
    std::array<double, MaxStates * MaxStates> sInv_ {};

    std::array<std::size_t, MaxStates> activeRows_ {};
    std::array<std::size_t, MaxInputs> activeInputs_ {};
    std::array<std::array<double, MaxStates>, MaxStates> activePhiCol_ {};
    std::array<std::array<double, MaxStates>, MaxInputs> activePrevCol_ {};
    std::array<std::array<double, MaxStates>, MaxInputs> activeCurrCol_ {};

    MatrixExpPade13<kMaxAugmented> expm_ {};
    std::array<double, kMaxAugmented * kMaxAugmented> augmented_ {};
    std::array<double, kMaxAugmented * kMaxAugmented> expmOut_ {};
};

} // namespace protocodus::dsp::circuits
