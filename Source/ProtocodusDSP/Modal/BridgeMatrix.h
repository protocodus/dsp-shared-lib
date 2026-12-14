#pragma once

// A set of string ports coupled through the immediate mobility of a
// vibrating bridge. Form the inverse junction at setup, then multiply by
// its stored columns in the audio loop.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/CpuFeatures.h"
#include "ProtocodusDSP/Math/LinearAlgebra.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <array>
#include <cstddef>

namespace protocodus::dsp::modal {

// Separate products preserve the rounding of a multiply followed by a
// vector add. MultiplyAdd lets the target contract the expression.
enum class BridgeProducts { Separate, MultiplyAdd };

// Setup-time SIMD tier selection for BridgeMatrix::ApplyColumnsDispatch.
enum class BridgeSimd { Portable, Avx2, Avx2Fma };

// Detect the fastest supported BridgeMatrix column-multiply tier at setup time
// (freestanding CPUID/XGETBV check, zero load-time globals).
inline BridgeSimd DetectBridgeSimd() noexcept
{
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__clang__) || defined(__GNUC__)) && !defined(PROTOCODUSDSP_SCALAR_LANES)
    if (math::HasAvx2Fma())
        return BridgeSimd::Avx2Fma;
    if (math::HasAvx2())
        return BridgeSimd::Avx2;
#endif
    return BridgeSimd::Portable;
}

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

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__clang__) || defined(__GNUC__)) && !defined(PROTOCODUSDSP_SCALAR_LANES)
    // AVX2 four-wide column multiply without FMA (bit-identical rounding to
    // ApplyColumns<BridgeProducts::Separate> when caller verifies HasAvx2()).
    // On GCC built with -mfma/-march=x86-64-v3, keep file target FMA enabled
    // and disable contraction instead of target("no-fma") so helpers inline cleanly.
#if defined(__GNUC__) && !defined(__clang__) && defined(__FMA__)
    __attribute__((target("avx2"), optimize("fp-contract=off")))
#else
    __attribute__((target("avx2,no-fma")))
#endif
    Vector ApplyColumnsAvx2(const Vector& v) const noexcept
    {
        typedef double V __attribute__((vector_size(32), aligned(8), may_alias));
        typedef double V2 __attribute__((vector_size(16), aligned(8), may_alias));
        static_assert(alignof(V) == 8 && alignof(V2) == 8, "BridgeMatrix requires 8-byte aligned SIMD loads");
        constexpr std::size_t wide = N / 4;
        constexpr bool hasPair = (N % 4) >= 2;
        constexpr bool hasTail = (N % 2) != 0;
        V r[wide > 0 ? wide : 1] {};
        V2 pair {};
        double tail = 0.0;
        for (std::size_t j = 0; j < N; ++j)
        {
            const double* row = m[j].data();
            const double s = v[j];
            if constexpr (wide > 0)
            {
                const V vj { s, s, s, s };
                for (std::size_t i = 0; i < wide; ++i)
                {
                    V col {};
                    math::MemCopy(&col, row + 4 * i, sizeof(V));
                    r[i] += col * vj;
                }
            }
            if constexpr (hasPair)
            {
                V2 col2 {};
                math::MemCopy(&col2, row + 4 * wide, sizeof(V2));
                const V2 v2 { s, s };
                pair += col2 * v2;
            }
            if constexpr (hasTail)
            {
                const double product = row[N - 1] * s;
                tail += product;
            }
        }
        Vector out {};
        if constexpr (wide > 0)
            math::MemCopy(out.data(), r, wide * sizeof(V));
        if constexpr (hasPair)
            math::MemCopy(out.data() + 4 * wide, &pair, sizeof(V2));
        if constexpr (hasTail)
            out[N - 1] = tail;
        return out;
    }

    // AVX2 + FMA3 four-wide column multiply (single rounding per term; call
    // only when setup-time HasAvx2Fma() returned true).
    __attribute__((target("avx2,fma"))) Vector ApplyColumnsAvx2Fma(const Vector& v) const noexcept
    {
        typedef double V __attribute__((vector_size(32), aligned(8), may_alias));
        typedef double V2 __attribute__((vector_size(16), aligned(8), may_alias));
        static_assert(alignof(V) == 8 && alignof(V2) == 8, "BridgeMatrix requires 8-byte aligned SIMD loads");
        constexpr std::size_t wide = N / 4;
        constexpr bool hasPair = (N % 4) >= 2;
        constexpr bool hasTail = (N % 2) != 0;
        V r[wide > 0 ? wide : 1] {};
        V2 pair {};
        V2 tailVec {};
        for (std::size_t j = 0; j < N; ++j)
        {
            const double* row = m[j].data();
            const double s = v[j];
            if constexpr (wide > 0)
            {
                const V vj { s, s, s, s };
                for (std::size_t i = 0; i < wide; ++i)
                {
                    V col {};
                    math::MemCopy(&col, row + 4 * i, sizeof(V));
                    r[i] = __builtin_ia32_vfmaddpd256(col, vj, r[i]);
                }
            }
            if constexpr (hasPair)
            {
                V2 col2 {};
                math::MemCopy(&col2, row + 4 * wide, sizeof(V2));
                const V2 v2 { s, s };
                pair = __builtin_ia32_vfmaddpd(col2, v2, pair);
            }
            if constexpr (hasTail)
            {
                const V2 colT { row[N - 1], 0.0 };
                const V2 vT { s, 0.0 };
                tailVec = __builtin_ia32_vfmaddpd(colT, vT, tailVec);
            }
        }
        Vector out {};
        if constexpr (wide > 0)
            math::MemCopy(out.data(), r, wide * sizeof(V));
        if constexpr (hasPair)
            math::MemCopy(out.data() + 4 * wide, &pair, sizeof(V2));
        if constexpr (hasTail)
            out[N - 1] = tailVec[0];
        return out;
    }
#endif

    // Setup-gated SIMD dispatch: select `simd` once at setup via DetectBridgeSimd().
    // On non-x86-64 or scalar-lanes builds, Avx2 maps to Separate and Avx2Fma to MultiplyAdd.
    Vector ApplyColumnsDispatch(const Vector& v, BridgeSimd simd) const noexcept
    {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__clang__) || defined(__GNUC__)) && !defined(PROTOCODUSDSP_SCALAR_LANES)
        if (simd == BridgeSimd::Avx2Fma)
            return ApplyColumnsAvx2Fma(v);
        if (simd == BridgeSimd::Avx2)
            return ApplyColumnsAvx2(v);
#else
        if (simd == BridgeSimd::Avx2Fma)
            return ApplyColumns<BridgeProducts::MultiplyAdd>(v);
        if (simd == BridgeSimd::Avx2)
            return ApplyColumns<BridgeProducts::Separate>(v);
#endif
        return ApplyColumns<BridgeProducts::Separate>(v);
    }
};

} // namespace protocodus::dsp::modal
