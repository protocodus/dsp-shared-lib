#pragma once

// A set of string ports coupled through the immediate mobility of a
// vibrating bridge. Form the inverse junction at setup, then multiply by
// its stored columns in the audio loop.

#include "ProtocodusDSP/Math/LinearAlgebra.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <array>
#include <cstddef>

namespace protocodus::dsp::modal {

// Separate products preserve the rounding of a multiply followed by a
// vector add. MultiplyAdd lets the target contract the expression.
enum class BridgeProducts { Separate, MultiplyAdd };

template <std::size_t N>
struct BridgeMatrix
{
    static_assert(N > 0, "A bridge needs at least one port");
    using Vector = std::array<double, N>;
    std::array<Vector, N> m {};

    // Given real mobility Y and load impedance Z, return (I + Y Z)^-1.
    // As for math::Inverse, the caller supplies a finite, nonsingular
    // junction. Keep k in order and add identity after the dot products.
    BridgeMatrix LoadedInverse(const BridgeMatrix& load) const noexcept
    {
        BridgeMatrix junction;
        for (std::size_t i = 0; i < N; ++i)
        {
            for (std::size_t k = 0; k < N; ++k)
                for (std::size_t j = 0; j < N; ++j)
                    junction.m[i][j] += m[i][k] * load.m[k][j];
            junction.m[i][i] += 1.0;
        }
        return {math::Inverse(junction.m)};
    }

    BridgeMatrix Transposed() const noexcept
    {
        BridgeMatrix columns;
        for (std::size_t i = 0; i < N; ++i)
            for (std::size_t j = 0; j < N; ++j)
                columns.m[j][i] = m[i][j];
        return columns;
    }

    // Multiply by a port vector with this matrix stored by columns.
    // Two outputs per lane pair, with each row summed in column order.
    template <BridgeProducts Products = BridgeProducts::MultiplyAdd>
#if defined(__clang__) || defined(__GNUC__)
    __attribute__((always_inline))
#elif defined(_MSC_VER)
    __forceinline
#endif
    Vector ApplyColumns(const Vector& v) const noexcept
    {
        using math::Double2;
        std::array<Double2, N / 2> sums {};
        Vector out {};
        for (std::size_t j = 0; j < N; ++j)
        {
            const Double2 value = Double2::Splat(v[j]);
#if defined(__clang__)
#pragma unroll
#endif
            for (std::size_t i = 0; i < N / 2; ++i)
            {
                const auto pair = Double2::Load(m[j].data() + 2 * i);
                if constexpr (Products == BridgeProducts::MultiplyAdd)
                    sums[i] = math::MulAdd(sums[i], pair, value);
                else
                    sums[i] += pair * value;
            }
            if constexpr (N % 2 != 0)
            {
                const double coefficient = m[j][N - 1];
                if constexpr (Products == BridgeProducts::MultiplyAdd)
                    out[N - 1] += coefficient * v[j];
                else
                {
                    const double product = coefficient * v[j];
                    out[N - 1] += product;
                }
            }
        }
        for (std::size_t i = 0; i < N / 2; ++i)
            sums[i].Store(out.data() + 2 * i);
        return out;
    }
};

} // namespace protocodus::dsp::modal
