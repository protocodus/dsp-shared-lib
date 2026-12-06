#pragma once

// Fixed-size, zero-allocation radix-2 DIF/DIT Complex and packed Real FFTs.
// Provides both natural-order Forward/Inverse transforms and an unordered
// convolution pair (DIF ForwardUnordered -> Multiply -> DIT InverseUnordered)
// that omits bit-reversal permutations completely.
//
// Large FFT instances embed precomputed twiddle tables: allocate large
// transforms once at setup rather than on the stack. All member alignments are
// at most 8 bytes and zero load-time globals or libm calls are emitted.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace protocodus::dsp::spectral {

template <typename T, std::size_t Size>
class ComplexFft
{
    static_assert(Size >= 8 && (Size & (Size - 1)) == 0, "FFT size must be a power of two >= 8");

public:
    static constexpr std::size_t kSize = Size;

    ComplexFft() noexcept { Prepare(); }

    void Prepare() noexcept
    {
        for (std::size_t m = 0; m < Size / 2; ++m)
        {
            double s = 0.0;
            double c = 1.0;
            math::SinCosTurns(static_cast<double>(m) / static_cast<double>(Size), s, c);
            twiddleCos_[m] = static_cast<T>(c);
            twiddleSin_[m] = static_cast<T>(-s);
        }
        for (std::size_t i = 0; i < Size; ++i)
        {
            std::size_t x = i;
            std::size_t r = 0;
            for (std::size_t step = Size; step > 1; step >>= 1)
            {
                r = (r << 1) | (x & 1u);
                x >>= 1;
            }
            bitRev_[i] = static_cast<std::uint32_t>(r);
        }
    }

    // Decimation-in-frequency in-place transform: natural input -> bit-reversed bins.
    void ForwardUnordered(T* re, T* im) const noexcept
    {
        for (std::size_t len = Size; len >= 2; len >>= 1)
        {
            const std::size_t half = len >> 1;
            const std::size_t step = Size / len;
            for (std::size_t i = 0; i < Size; i += len)
            {
                for (std::size_t j = 0; j < half; ++j)
                {
                    const T ur = re[i + j];
                    const T ui = im[i + j];
                    const T vr = re[i + j + half];
                    const T vi = im[i + j + half];
                    const T tr = ur - vr;
                    const T ti = ui - vi;
                    const std::size_t tw = j * step;
                    const T wr = twiddleCos_[tw];
                    const T wi = twiddleSin_[tw];
                    re[i + j] = ur + vr;
                    im[i + j] = ui + vi;
                    re[i + j + half] = tr * wr - ti * wi;
                    im[i + j + half] = tr * wi + ti * wr;
                }
            }
        }
    }

    // Decimation-in-time in-place inverse transform: bit-reversed bins -> natural output.
    void InverseUnordered(T* re, T* im) const noexcept
    {
        for (std::size_t len = 2; len <= Size; len <<= 1)
        {
            const std::size_t half = len >> 1;
            const std::size_t step = Size / len;
            for (std::size_t i = 0; i < Size; i += len)
            {
                for (std::size_t j = 0; j < half; ++j)
                {
                    const std::size_t tw = j * step;
                    const T wr = twiddleCos_[tw];
                    const T wi = -twiddleSin_[tw];
                    const T xr = re[i + j + half];
                    const T xi = im[i + j + half];
                    const T vr = xr * wr - xi * wi;
                    const T vi = xr * wi + xi * wr;
                    const T ur = re[i + j];
                    const T ui = im[i + j];
                    re[i + j] = ur + vr;
                    im[i + j] = ui + vi;
                    re[i + j + half] = ur - vr;
                    im[i + j + half] = ui - vi;
                }
            }
        }
        const T invSize = T(1) / static_cast<T>(Size);
        for (std::size_t i = 0; i < Size; ++i)
        {
            re[i] *= invSize;
            im[i] *= invSize;
        }
    }

    void BitReverse(T* re, T* im) const noexcept
    {
        for (std::size_t i = 0; i < Size; ++i)
        {
            const std::size_t r = bitRev_[i];
            if (i < r)
            {
                const T tr = re[i];
                const T ti = im[i];
                re[i] = re[r];
                im[i] = im[r];
                re[r] = tr;
                im[r] = ti;
            }
        }
    }

    void Forward(T* re, T* im) const noexcept
    {
        ForwardUnordered(re, im);
        BitReverse(re, im);
    }

    void Inverse(T* re, T* im) const noexcept
    {
        BitReverse(re, im);
        InverseUnordered(re, im);
    }

    static void Multiply(const T* aRe, const T* aIm, const T* bRe, const T* bIm, T* outRe, T* outIm) noexcept
    {
        for (std::size_t i = 0; i < Size; ++i)
        {
            const T ar = aRe[i];
            const T ai = aIm[i];
            const T br = bRe[i];
            const T bi = bIm[i];
            outRe[i] = ar * br - ai * bi;
            outIm[i] = ar * bi + ai * br;
        }
    }

    static void MultiplyAccumulate(const T* aRe, const T* aIm, const T* bRe, const T* bIm, T* accRe, T* accIm) noexcept
    {
        for (std::size_t i = 0; i < Size; ++i)
        {
            const T ar = aRe[i];
            const T ai = aIm[i];
            const T br = bRe[i];
            const T bi = bIm[i];
            accRe[i] += ar * br - ai * bi;
            accIm[i] += ar * bi + ai * br;
        }
    }

private:
    std::array<T, Size / 2> twiddleCos_ {};
    std::array<T, Size / 2> twiddleSin_ {};
    std::array<std::uint32_t, Size> bitRev_ {};
};

// Packed real-input FFT using an M = Size / 2 complex FFT.
// Output/input spectral arrays have length kBins = Size / 2 + 1.
template <typename T, std::size_t Size>
class RealFft
{
    static_assert(Size >= 16 && (Size & (Size - 1)) == 0, "Real FFT size must be a power of two >= 16");

public:
    static constexpr std::size_t kSize = Size;
    static constexpr std::size_t kHalf = Size / 2;
    static constexpr std::size_t kBins = Size / 2 + 1;

    RealFft() noexcept { Prepare(); }

    void Prepare() noexcept
    {
        halfFft_.Prepare();
        for (std::size_t k = 0; k <= Size / 4; ++k)
        {
            double s = 0.0;
            double c = 1.0;
            math::SinCosTurns(static_cast<double>(k) / static_cast<double>(Size), s, c);
            unpackCos_[k] = static_cast<T>(c);
            unpackSin_[k] = static_cast<T>(-s);
        }
    }

    void Forward(const T* time, T* re, T* im) const noexcept
    {
        for (std::size_t k = 0; k < kHalf; ++k)
        {
            re[k] = time[2 * k];
            im[k] = time[2 * k + 1];
        }
        halfFft_.Forward(re, im);

        const T z0r = re[0];
        const T z0i = im[0];
        re[0] = z0r + z0i;
        im[0] = T(0);
        re[kHalf] = z0r - z0i;
        im[kHalf] = T(0);

        const std::size_t quarter = kHalf >> 1;
        im[quarter] = -im[quarter];

        for (std::size_t k = 1; k < quarter; ++k)
        {
            const std::size_t mk = kHalf - k;
            const T zkr = re[k];
            const T zki = im[k];
            const T zmkr = re[mk];
            const T zmki = im[mk];

            const T er = T(0.5) * (zkr + zmkr);
            const T ei = T(0.5) * (zki - zmki);
            const T dr = T(0.5) * (zkr - zmkr);
            const T di = T(0.5) * (zki + zmki);

            // O[k] = di - j * dr, T[k] = W_N^k * O[k]
            const T wr = unpackCos_[k];
            const T wi = unpackSin_[k];
            const T tr = wr * di + wi * dr;
            const T ti = wi * di - wr * dr;

            re[k] = er + tr;
            im[k] = ei + ti;
            re[mk] = er - tr;
            im[mk] = ti - ei;
        }
    }

    // Thread-safe stateless inverse using caller-supplied scratch arrays of length kHalf.
    void Inverse(const T* re, const T* im, T* time, T* workRe, T* workIm) const noexcept
    {
        workRe[0] = T(0.5) * (re[0] + re[kHalf]);
        workIm[0] = T(0.5) * (re[0] - re[kHalf]);

        const std::size_t quarter = kHalf >> 1;
        workRe[quarter] = re[quarter];
        workIm[quarter] = -im[quarter];

        for (std::size_t k = 1; k < quarter; ++k)
        {
            const std::size_t mk = kHalf - k;
            const T xkr = re[k];
            const T xki = im[k];
            const T xmkr = re[mk];
            const T xmki = im[mk];

            const T er = T(0.5) * (xkr + xmkr);
            const T ei = T(0.5) * (xki - xmki);
            const T tr = T(0.5) * (xkr - xmkr);
            const T ti = T(0.5) * (xki + xmki);

            // O[k] = conj(W_N^k) * T[k], Z[k] = E + j*O, Z[M-k] = conj(E - j*O)
            const T wr = unpackCos_[k];
            const T wi = unpackSin_[k];
            const T orr = wr * tr + wi * ti;
            const T ori = wr * ti - wi * tr;

            workRe[k] = er - ori;
            workIm[k] = ei + orr;
            workRe[mk] = er + ori;
            workIm[mk] = orr - ei;
        }

        halfFft_.Inverse(workRe, workIm);
        for (std::size_t k = 0; k < kHalf; ++k)
        {
            time[2 * k] = workRe[k];
            time[2 * k + 1] = workIm[k];
        }
    }

    // Convenience overload using internal scratch buffers (not thread-safe on shared instances).
    void Inverse(const T* re, const T* im, T* time) noexcept
    {
        Inverse(re, im, time, workRe_.data(), workIm_.data());
    }

    static void MultiplyBins(const T* aRe, const T* aIm, const T* bRe, const T* bIm, T* outRe, T* outIm) noexcept
    {
        for (std::size_t i = 0; i < kBins; ++i)
        {
            const T ar = aRe[i];
            const T ai = aIm[i];
            const T br = bRe[i];
            const T bi = bIm[i];
            outRe[i] = ar * br - ai * bi;
            outIm[i] = ar * bi + ai * br;
        }
    }

private:
    ComplexFft<T, Size / 2> halfFft_ {};
    std::array<T, Size / 4 + 1> unpackCos_ {};
    std::array<T, Size / 4 + 1> unpackSin_ {};
    std::array<T, Size / 2> workRe_ {};
    std::array<T, Size / 2> workIm_ {};
};

} // namespace protocodus::dsp::spectral
