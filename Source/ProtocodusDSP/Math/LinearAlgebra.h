#pragma once

// Small, real-time-safe linear algebra helpers (stack-allocated, zero heap,
// zero exceptions, alignof <= 8).

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/Complex.h"

#include <array>
#include <cstddef>
#include <type_traits>
#include <utility>

namespace protocodus::dsp::math {

// Setup only. The caller must supply a finite, nonsingular matrix whose
// pivots stay nonzero and whose intermediates are representable in T.
// Gauss-Jordan with partial pivoting keeps the first row on equal magnitudes.
// Use the space of each eliminated column for one column of the inverse.
// The identity column corresponding to the chosen row is untouched until
// that row becomes a pivot. Introduce it then, in pivot order, and restore
// the original column order once at the end.
template <typename T, std::size_t N>
std::array<std::array<T, N>, N> Inverse(std::array<std::array<T, N>, N> a) noexcept
{
    static_assert(N > 0, "Inverse requires a nonempty square matrix");
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double> || std::is_same_v<T, Complex>,
                  "Inverse requires float, double or Complex elements");
    std::array<std::size_t, N> original {};
    for (std::size_t i = 0; i < N; ++i)
        original[i] = i;
    for (std::size_t c = 0; c < N; ++c)
    {
        std::size_t pivot = c;
        for (std::size_t i = c + 1; i < N; ++i)
            if (Abs(a[i][c]) > Abs(a[pivot][c]))
                pivot = i;
        std::swap(a[c], a[pivot]);
        std::swap(original[c], original[pivot]);
        const T scale = T(1.0) / a[c][c];
        a[c][c] = T(1.0);
        for (std::size_t j = 0; j < N; ++j)
            a[c][j] *= scale;
        for (std::size_t i = 0; i < N; ++i)
            if (i != c)
            {
                const T factor = a[i][c];
                a[i][c] = T(0.0);
                for (std::size_t j = 0; j < N; ++j)
                    a[i][j] -= factor * a[c][j];
            }
    }
    std::array<std::array<T, N>, N> r {};
    for (std::size_t i = 0; i < N; ++i)
        for (std::size_t j = 0; j < N; ++j)
            r[i][original[j]] = a[i][j];
    return r;
}

// Setup-safe inversion with partial pivoting and an absolute pivot floor.
// Returns false (leaving `out` untouched) if `minPivot` is invalid, any pivot
// is non-finite or below `minPivot`, or any inverted element overflows/NaNs.
template <typename T, std::size_t N>
bool Inverse(const std::array<std::array<T, N>, N>& input,
             std::array<std::array<T, N>, N>& out,
             double minPivot = 1.0e-18) noexcept
{
    static_assert(N > 0, "Inverse requires a nonempty square matrix");
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double> || std::is_same_v<T, Complex>,
                  "Inverse requires float, double or Complex elements");
    if (!IsFinite(minPivot) || minPivot < 0.0)
        return false;

    std::array<std::array<T, N>, N> a = input;
    for (std::size_t i = 0; i < N; ++i)
        for (std::size_t j = 0; j < N; ++j)
            if (!IsFinite(Abs(a[i][j])))
                return false;
    std::array<std::size_t, N> original {};
    for (std::size_t i = 0; i < N; ++i)
        original[i] = i;

    for (std::size_t c = 0; c < N; ++c)
    {
        std::size_t pivot = c;
        double bestMag = Abs(a[c][c]);
        for (std::size_t i = c + 1; i < N; ++i)
        {
            const double mag = Abs(a[i][c]);
            if (mag > bestMag)
            {
                pivot = i;
                bestMag = mag;
            }
        }
        if (!IsFinite(bestMag) || bestMag == 0.0 || bestMag < minPivot)
            return false;
        std::swap(a[c], a[pivot]);
        std::swap(original[c], original[pivot]);
        const T scale = T(1.0) / a[c][c];
        a[c][c] = T(1.0);
        for (std::size_t j = 0; j < N; ++j)
            a[c][j] *= scale;
        for (std::size_t i = 0; i < N; ++i)
        {
            if (i != c)
            {
                const T factor = a[i][c];
                a[i][c] = T(0.0);
                for (std::size_t j = 0; j < N; ++j)
                    a[i][j] -= factor * a[c][j];
            }
        }
    }

    std::array<std::array<T, N>, N> r {};
    for (std::size_t i = 0; i < N; ++i)
    {
        for (std::size_t j = 0; j < N; ++j)
        {
            const T val = a[i][j];
            if (!IsFinite(Abs(val)))
                return false;
            r[i][original[j]] = val;
        }
    }
    out = r;
    return true;
}

// Solve A x = b by partial pivoting and back substitution. The first row
// wins a tie. minPivot is an absolute floor in the units of A. A nonzero
// pivot at the floor is valid. Leave result untouched on failure, including
// a nonfinite pivot or solution. The caller may reuse rhs for result.
template <std::size_t N>
bool SolveLinearSystem(const double (&matrix)[N][N], const double (&rhs)[N],
                       double (&result)[N], double minPivot) noexcept
{
    static_assert(N > 0, "SolveLinearSystem requires a nonempty square matrix");
    if (!IsFinite(minPivot) || minPivot < 0.0)
        return false;
    double a[N][N + 1];
    for (std::size_t i = 0; i < N; ++i)
    {
        for (std::size_t j = 0; j < N; ++j)
            a[i][j] = matrix[i][j];
        a[i][N] = rhs[i];
    }

    for (std::size_t c = 0; c < N; ++c)
    {
        std::size_t pivot = c;
        double magnitude = Abs(a[c][c]);
        for (std::size_t i = c + 1; i < N; ++i)
        {
            const double candidate = Abs(a[i][c]);
            if (candidate > magnitude)
            {
                pivot = i;
                magnitude = candidate;
            }
        }
        if (!IsFinite(magnitude) || magnitude == 0.0 || magnitude < minPivot)
            return false;
        if (pivot != c)
            for (std::size_t j = c; j <= N; ++j)
                std::swap(a[c][j], a[pivot][j]);
        for (std::size_t i = c + 1; i < N; ++i)
        {
            const double factor = a[i][c] / a[c][c];
            // Once the factor is known, column c is dead below the diagonal.
            for (std::size_t j = c + 1; j <= N; ++j)
                a[i][j] -= factor * a[c][j];
        }
    }

    // Keep the solution in the augmented column until every row succeeds.
    for (std::size_t i = N; i-- > 0; )
    {
        double sum = a[i][N];
        for (std::size_t j = i + 1; j < N; ++j)
            sum -= a[i][j] * a[j][N];
        a[i][N] = sum / a[i][i];
        if (!IsFinite(a[i][N]))
            return false;
    }
    for (std::size_t i = 0; i < N; ++i)
        result[i] = a[i][N];
    return true;
}

// Streaming Givens-QR least-squares solver for dense problems up to MaxCols
// unknowns: solves min ||A x - b||_2 via incremental orthogonal rotations
// without forming normal equations A^T A (squaring condition number).
// Designed for offline or prepare-time fitting (e.g. multi-tap bridge/saddle
// filters) with O(MaxCols^2) storage on stack/member and alignof <= 8.
template <std::size_t MaxCols>
class GivensQrSolver
{
    static_assert(MaxCols > 0, "GivensQrSolver requires at least one column");

public:
    bool Reset(std::size_t cols) noexcept
    {
        rows_ = 0;
        dataRows_ = 0;
        residualSumSq_ = 0.0;
        if (cols == 0 || cols > MaxCols)
        {
            cols_ = 0;
            return false;
        }
        cols_ = cols;
        for (std::size_t r = 0; r < cols_; ++r)
        {
            rhs_[r] = 0.0;
            for (std::size_t c = r; c < cols_; ++c)
                r_[r][c] = 0.0;
        }
        return true;
    }

    bool AddRow(const double* row, double target, double weight = 1.0) noexcept
    {
        return AddRowInternal(row, target, weight, true);
    }

    // Adds diagonal Tikhonov regularization rows: lambda * I * x = 0 (excluded from ResidualRms).
    bool AddRidge(double lambda) noexcept
    {
        if (cols_ == 0 || !IsFinite(lambda) || !(lambda >= 0.0))
            return false;
        if (lambda == 0.0)
            return true;

        std::array<double, MaxCols> basis {};
        for (std::size_t c = 0; c < cols_; ++c)
        {
            basis[c] = lambda;
            if (!AddRowInternal(basis.data(), 0.0, 1.0, false))
                return false;
            basis[c] = 0.0;
        }
        return true;
    }

    bool Solve(double* out, double minPivot = 1.0e-12) const noexcept
    {
        if (cols_ == 0 || out == nullptr || rows_ < cols_ || !(minPivot >= 0.0) || !IsFinite(minPivot))
            return false;

        for (std::size_t c = 0; c < cols_; ++c)
            out[c] = 0.0;

        double maxDiag = 0.0;
        for (std::size_t k = 0; k < cols_; ++k)
        {
            const double d = Abs(r_[k][k]);
            if (!IsFinite(d))
                return false;
            if (d > maxDiag)
                maxDiag = d;
        }
        if (!(maxDiag > 0.0))
            return false;
        const double threshold = minPivot * maxDiag;

        for (std::size_t idx = cols_; idx > 0; --idx)
        {
            const std::size_t k = idx - 1;
            const double diag = r_[k][k];
            if (!(Abs(diag) > threshold) || !IsFinite(diag))
            {
                for (std::size_t c = 0; c < cols_; ++c)
                    out[c] = 0.0;
                return false;
            }
            double sum = rhs_[k];
            for (std::size_t j = k + 1; j < cols_; ++j)
                sum -= r_[k][j] * out[j];
            const double val = sum / diag;
            if (!IsFinite(val))
            {
                for (std::size_t c = 0; c < cols_; ++c)
                    out[c] = 0.0;
                return false;
            }
            out[k] = val;
        }
        return true;
    }

    std::size_t Columns() const noexcept { return cols_; }
    std::size_t RowCount() const noexcept { return rows_; }
    std::size_t DataRowCount() const noexcept { return dataRows_; }
    double ResidualRms() const noexcept
    {
        return dataRows_ > cols_ ? Sqrt(residualSumSq_ / static_cast<double>(dataRows_ - cols_)) : 0.0;
    }

private:
    bool AddRowInternal(const double* row, double target, double weight, bool trackResidual) noexcept
    {
        if (cols_ == 0 || row == nullptr || !IsFinite(target) || !IsFinite(weight) || !(weight >= 0.0))
            return false;
        if (weight == 0.0)
            return true;

        const double scale = (weight == 1.0) ? 1.0 : Sqrt(weight);
        std::array<double, MaxCols> wRow {};
        for (std::size_t c = 0; c < cols_; ++c)
        {
            if (!IsFinite(row[c]))
                return false;
            const double scaled = scale * row[c];
            if (!IsFinite(scaled))
                return false;
            wRow[c] = scaled;
        }
        double wTarget = scale * target;
        if (!IsFinite(wTarget))
            return false;

        for (std::size_t k = 0; k < cols_; ++k)
        {
            const double x = wRow[k];
            if (x == 0.0)
                continue;

            const double rkk = r_[k][k];
            if (rkk == 0.0)
            {
                r_[k][k] = x;
                for (std::size_t j = k + 1; j < cols_; ++j)
                    r_[k][j] = wRow[j];
                rhs_[k] = wTarget;
                wTarget = 0.0;
                break;
            }

            const double absR = Abs(rkk);
            const double absX = Abs(x);
            const double m = Max(absR, absX);
            const double u = rkk / m;
            const double v = x / m;
            const double norm = m * Sqrt(u * u + v * v);
            const double c = rkk / norm;
            const double s = x / norm;

            r_[k][k] = norm;
            for (std::size_t j = k + 1; j < cols_; ++j)
            {
                const double a = r_[k][j];
                const double b = wRow[j];
                r_[k][j] = c * a + s * b;
                wRow[j] = -s * a + c * b;
            }
            const double ra = rhs_[k];
            rhs_[k] = c * ra + s * wTarget;
            wTarget = -s * ra + c * wTarget;
        }

        if (trackResidual)
        {
            residualSumSq_ += wTarget * wTarget;
            ++dataRows_;
        }
        ++rows_;
        return true;
    }

    std::array<std::array<double, MaxCols>, MaxCols> r_ {};
    std::array<double, MaxCols> rhs_ {};
    std::size_t cols_ = MaxCols;
    std::size_t rows_ = 0;
    std::size_t dataRows_ = 0;
    double residualSumSq_ = 0.0;
};

} // namespace protocodus::dsp::math
