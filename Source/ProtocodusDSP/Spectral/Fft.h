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
#include "ProtocodusDSP/Math/Simd.h"
#include "ProtocodusDSP/Spectral/Windows.h"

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
        if constexpr (std::is_same_v<T, float>)
        {
            std::size_t off = 0;
            for (std::size_t half = 1; half < Size; half <<= 1)
            {
                const std::size_t step = Size / (half << 1);
                for (std::size_t j = 0; j < half; ++j)
                {
                    stageCos_[off + j] = twiddleCos_[j * step];
                    stageSin_[off + j] = twiddleSin_[j * step];
                }
                off += half;
            }
        }
    }

    // Decimation-in-frequency in-place transform: natural input -> bit-reversed bins.
    void ForwardUnordered(T* re, T* im) const noexcept
    {
        if constexpr (std::is_same_v<T, float>)
        {
            for (std::size_t len = Size; len >= 8; len >>= 1)
            {
                const std::size_t half = len >> 1;
                const float* wRe = stageCos_.data() + (half - 1u);
                const float* wIm = stageSin_.data() + (half - 1u);
                for (std::size_t i = 0; i < Size; i += len)
                {
                    for (std::size_t j = 0; j < half; j += 4)
                    {
                        const math::Float4 ur = math::Float4::Load(re + i + j);
                        const math::Float4 ui = math::Float4::Load(im + i + j);
                        const math::Float4 vr = math::Float4::Load(re + i + j + half);
                        const math::Float4 vi = math::Float4::Load(im + i + j + half);
                        const math::Float4 tr = ur - vr;
                        const math::Float4 ti = ui - vi;
                        const math::Float4 wr = math::Float4::Load(wRe + j);
                        const math::Float4 wi = math::Float4::Load(wIm + j);
                        (ur + vr).Store(re + i + j);
                        (ui + vi).Store(im + i + j);
                        math::MulSub(tr * wr, ti, wi).Store(re + i + j + half);
                        math::MulAdd(tr * wi, ti, wr).Store(im + i + j + half);
                    }
                }
            }
            // Combined final two stages (half = 2, then half = 1) in scalar registers.
            for (std::size_t i = 0; i < Size; i += 4)
            {
                const float x0r = re[i], x0i = im[i];
                const float x1r = re[i + 1], x1i = im[i + 1];
                const float x2r = re[i + 2], x2i = im[i + 2];
                const float x3r = re[i + 3], x3i = im[i + 3];

                const float s0r = x0r + x2r, s0i = x0i + x2i;
                const float s1r = x1r + x3r, s1i = x1i + x3i;
                const float t0r = x0r - x2r, t0i = x0i - x2i;
                const float d1r = x1r - x3r, d1i = x1i - x3i;

                re[i]     = s0r + s1r; im[i]     = s0i + s1i;
                re[i + 1] = s0r - s1r; im[i + 1] = s0i - s1i;
                re[i + 2] = t0r + d1i; im[i + 2] = t0i - d1r;
                re[i + 3] = t0r - d1i; im[i + 3] = t0i + d1r;
            }
            return;
        }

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
        if constexpr (std::is_same_v<T, float>)
        {
            // Combined initial two stages (half = 1, then half = 2) in scalar registers.
            for (std::size_t i = 0; i < Size; i += 4)
            {
                const float x0r = re[i], x0i = im[i];
                const float x1r = re[i + 1], x1i = im[i + 1];
                const float x2r = re[i + 2], x2i = im[i + 2];
                const float x3r = re[i + 3], x3i = im[i + 3];

                const float p0r = x0r + x1r, p0i = x0i + x1i;
                const float p1r = x0r - x1r, p1i = x0i - x1i;
                const float q0r = x2r + x3r, q0i = x2i + x3i;
                const float q1r = x2r - x3r, q1i = x2i - x3i;

                re[i]     = p0r + q0r; im[i]     = p0i + q0i;
                re[i + 2] = p0r - q0r; im[i + 2] = p0i - q0i;
                re[i + 1] = p1r - q1i; im[i + 1] = p1i + q1r;
                re[i + 3] = p1r + q1i; im[i + 3] = p1i - q1r;
            }
            for (std::size_t len = 8; len <= Size; len <<= 1)
            {
                const std::size_t half = len >> 1;
                const float* wRe = stageCos_.data() + (half - 1u);
                const float* wIm = stageSin_.data() + (half - 1u);
                for (std::size_t i = 0; i < Size; i += len)
                {
                    for (std::size_t j = 0; j < half; j += 4)
                    {
                        const math::Float4 wr = math::Float4::Load(wRe + j);
                        const math::Float4 wi = -math::Float4::Load(wIm + j);
                        const math::Float4 xr = math::Float4::Load(re + i + j + half);
                        const math::Float4 xi = math::Float4::Load(im + i + j + half);
                        const math::Float4 vr = math::MulSub(xr * wr, xi, wi);
                        const math::Float4 vi = math::MulAdd(xr * wi, xi, wr);
                        const math::Float4 ur = math::Float4::Load(re + i + j);
                        const math::Float4 ui = math::Float4::Load(im + i + j);
                        (ur + vr).Store(re + i + j);
                        (ui + vi).Store(im + i + j);
                        (ur - vr).Store(re + i + j + half);
                        (ui - vi).Store(im + i + j + half);
                    }
                }
            }
            const math::Float4 invS = math::Float4::Splat(1.0f / static_cast<float>(Size));
            for (std::size_t i = 0; i < Size; i += 4)
            {
                (math::Float4::Load(re + i) * invS).Store(re + i);
                (math::Float4::Load(im + i) * invS).Store(im + i);
            }
            return;
        }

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
        // The first and the last index are their own reversals. Left in the
        // loop, the last one's `i < r` reads to GCC 13 as an index past the
        // buffer (-Warray-bounds) once the call is inlined on a fixed array.
        for (std::size_t i = 1; i + 1 < Size; ++i)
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
    std::array<float, std::is_same_v<T, float> ? Size : 1> stageCos_ {};
    std::array<float, std::is_same_v<T, float> ? Size : 1> stageSin_ {};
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

// Runtime-sized radix-4 / radix-2 double-precision complex FFT with Double2
// SIMD butterflies and exact 2-real-signals-in-1-complex-FFT packing.
// Fixed internal storage up to MaxSize: zero std::vector, zero RT allocations,
// alignof <= 8. Call Prepare(size) at setup time before transforming.
template <std::size_t MaxSize = 8192>
class RealPairFft
{
    static_assert(MaxSize >= 8 && (MaxSize & (MaxSize - 1)) == 0,
                  "RealPairFft MaxSize must be a power of two >= 8");

public:
    static constexpr std::size_t kMaxSize = MaxSize;

    bool Prepare(std::size_t size) noexcept
    {
        if (size < 8 || size > MaxSize || (size & (size - 1)) != 0)
            return false;

        size_ = size;
        log2Size_ = 0;
        for (std::size_t t = size_; t > 1; t >>= 1)
            ++log2Size_;

        swapCount_ = 0;
        for (std::size_t i = 0; i < size_; ++i)
        {
            std::size_t r = 0;
            for (std::size_t b = 0; b < log2Size_; ++b)
                r = (r << 1) | ((i >> b) & 1u);
            if (i < r)
            {
                bitRevA_[swapCount_] = static_cast<std::uint32_t>(i);
                bitRevB_[swapCount_] = static_cast<std::uint32_t>(r);
                ++swapCount_;
            }
        }

        // Contiguous stage twiddles for half = 1, 2, 4, ..., size_/2 (size_ - 1 entries).
        twRe_[0] = 1.0;
        twIm_[0] = 0.0;
        twImInv_[0] = 0.0;
        std::size_t offset = 0;
        for (std::size_t half = 1; half < size_; half <<= 1)
        {
            const double invTwoHalf = 1.0 / static_cast<double>(half << 1);
            for (std::size_t j = 0; j < half; ++j)
            {
                double s = 0.0;
                double c = 1.0;
                math::SinCosTurns(static_cast<double>(j) * invTwoHalf, s, c);
                const std::size_t idx = offset + j;
                twRe_[idx] = c;
                twIm_[idx] = -s;
                twImInv_[idx] = s;
            }
            offset += half;
        }
        return true;
    }

    std::size_t Size() const noexcept { return size_; }
    std::size_t Bins() const noexcept { return size_ > 0 ? (size_ >> 1) + 1 : 0; }

    void Forward(double* re, double* im) const noexcept { TransformImpl<false>(re, im); }
    void Inverse(double* re, double* im) const noexcept { TransformImpl<true>(re, im); }

    void Transform(double* re, double* im, bool inverse) const noexcept
    {
        if (inverse)
            TransformImpl<true>(re, im);
        else
            TransformImpl<false>(re, im);
    }

    // Forward transform of two real channels packed into re (ch0) and im (ch1).
    // re and im are overwritten as scratch. Outputs x0Re/Im and x1Re/Im span bins 0..Size()/2.
    void ForwardPair(double* re, double* im, double* x0Re, double* x0Im,
                     double* x1Re, double* x1Im) const noexcept
    {
        if (size_ == 0)
            return;

        TransformImpl<false>(re, im);
        const std::size_t n = size_;
        const std::size_t half = n >> 1;
        x0Re[0] = re[0];
        x0Im[0] = 0.0;
        x1Re[0] = im[0];
        x1Im[0] = 0.0;
        x0Re[half] = re[half];
        x0Im[half] = 0.0;
        x1Re[half] = im[half];
        x1Im[half] = 0.0;

        const math::Double2 halfV = math::Double2::Splat(0.5);
        std::size_t k = 1;
        for (; k + 1 < half; k += 2)
        {
            const std::size_t nk = n - k;
            const math::Double2 ar = math::Double2::Load(re + k);
            const math::Double2 ai = math::Double2::Load(im + k);
            const math::Double2 br = math::Double2::Of(re[nk], re[nk - 1]);
            const math::Double2 bi = math::Double2::Of(im[nk], im[nk - 1]);
            ((ar + br) * halfV).Store(x0Re + k);
            ((ai - bi) * halfV).Store(x0Im + k);
            ((ai + bi) * halfV).Store(x1Re + k);
            ((br - ar) * halfV).Store(x1Im + k);
        }
        for (; k < half; ++k)
        {
            const std::size_t nk = n - k;
            const double ar = re[k];
            const double ai = im[k];
            const double br = re[nk];
            const double bi = im[nk];
            x0Re[k] = 0.5 * (ar + br);
            x0Im[k] = 0.5 * (ai - bi);
            x1Re[k] = 0.5 * (ai + bi);
            x1Im[k] = 0.5 * (br - ar);
        }
    }

    // Non-destructive overload copying read-only ch0/ch1 into caller scratch buffers.
    void ForwardPair(const double* ch0, const double* ch1, double* workRe, double* workIm,
                     double* x0Re, double* x0Im, double* x1Re, double* x1Im) const noexcept
    {
        if (size_ == 0)
            return;
        for (std::size_t i = 0; i < size_; ++i)
        {
            workRe[i] = ch0[i];
            workIm[i] = ch1[i];
        }
        ForwardPair(workRe, workIm, x0Re, x0Im, x1Re, x1Im);
    }

    // Inverse transform of two conjugate-symmetric spectra X0[0..Size()/2] and X1[0..Size()/2].
    // Result lands in re (ch0) and im (ch1).
    void InversePair(const double* x0Re, const double* x0Im, const double* x1Re,
                     const double* x1Im, double* re, double* im) const noexcept
    {
        if (size_ == 0)
            return;

        const std::size_t n = size_;
        const std::size_t half = n >> 1;
        re[0] = x0Re[0];
        im[0] = x1Re[0];
        re[half] = x0Re[half];
        im[half] = x1Re[half];

        std::size_t k = 1;
        for (; k + 1 < half; k += 2)
        {
            const std::size_t nk = n - k;
            const math::Double2 r0 = math::Double2::Load(x0Re + k);
            const math::Double2 i0 = math::Double2::Load(x0Im + k);
            const math::Double2 r1 = math::Double2::Load(x1Re + k);
            const math::Double2 i1 = math::Double2::Load(x1Im + k);
            const math::Double2 posR = r0 - i1;
            const math::Double2 posI = i0 + r1;
            const math::Double2 negR = r0 + i1;
            const math::Double2 negI = r1 - i0;
            posR.Store(re + k);
            posI.Store(im + k);
            re[nk] = negR[0];
            re[nk - 1] = negR[1];
            im[nk] = negI[0];
            im[nk - 1] = negI[1];
        }
        for (; k < half; ++k)
        {
            const std::size_t nk = n - k;
            const double r0 = x0Re[k];
            const double i0 = x0Im[k];
            const double r1 = x1Re[k];
            const double i1 = x1Im[k];
            re[k] = r0 - i1;
            im[k] = i0 + r1;
            re[nk] = r0 + i1;
            im[nk] = r1 - i0;
        }
        TransformImpl<true>(re, im);
    }

private:
    template <bool InverseTransform>
    void TransformImpl(double* re, double* im) const noexcept
    {
        const std::size_t n = size_;
        if (n == 0)
            return;

        for (std::size_t k = 0; k < swapCount_; ++k)
        {
            const std::size_t i = bitRevA_[k];
            const std::size_t j = bitRevB_[k];
            const double tr = re[i];
            re[i] = re[j];
            re[j] = tr;
            const double ti = im[i];
            im[i] = im[j];
            im[j] = ti;
        }

        // Combined Stage 1 + Stage 2 (radix-4, twiddle-free).
        for (std::size_t base = 0; base < n; base += 4)
        {
            const double x0r = re[base];
            const double x0i = im[base];
            const double x1r = re[base + 1];
            const double x1i = im[base + 1];
            const double x2r = re[base + 2];
            const double x2i = im[base + 2];
            const double x3r = re[base + 3];
            const double x3i = im[base + 3];

            const double p0r = x0r + x1r;
            const double p0i = x0i + x1i;
            const double p1r = x0r - x1r;
            const double p1i = x0i - x1i;
            const double q0r = x2r + x3r;
            const double q0i = x2i + x3i;
            const double q1r = x2r - x3r;
            const double q1i = x2i - x3i;

            const double qrotR = InverseTransform ? -q1i : q1i;
            const double qrotI = InverseTransform ? q1r : -q1r;

            re[base] = p0r + q0r;
            im[base] = p0i + q0i;
            re[base + 2] = p0r - q0r;
            im[base + 2] = p0i - q0i;
            re[base + 1] = p1r + qrotR;
            im[base + 1] = p1i + qrotI;
            re[base + 3] = p1r - qrotR;
            im[base + 3] = p1i - qrotI;
        }

        // Radix-4 Double2 SIMD stages.
        std::size_t half = 4;
        std::size_t offset = 3;
        const double* twBaseIm = InverseTransform ? twImInv_.data() : twIm_.data();
        while ((half << 2) <= n)
        {
            const std::size_t h2 = half << 1;
            const std::size_t h3 = half + h2;
            const std::size_t step = half << 2;
            const double* w2RePtr = twRe_.data() + offset;
            const double* w2ImPtr = twBaseIm + offset;
            const double* w1RePtr = twRe_.data() + offset + half;
            const double* w1ImPtr = twBaseIm + offset + half;

            for (std::size_t base = 0; base < n; base += step)
            {
                for (std::size_t j = 0; j < half; j += 2)
                {
                    const math::Double2 w1r = math::Double2::Load(w1RePtr + j);
                    const math::Double2 w1i = math::Double2::Load(w1ImPtr + j);
                    const math::Double2 w2r = math::Double2::Load(w2RePtr + j);
                    const math::Double2 w2i = math::Double2::Load(w2ImPtr + j);
                    const math::Double2 w3r = w1r * w2r - w1i * w2i;
                    const math::Double2 w3i = w1r * w2i + w1i * w2r;

                    const std::size_t i0 = base + j;
                    const std::size_t i1 = i0 + half;
                    const std::size_t i2 = i0 + h2;
                    const std::size_t i3 = i0 + h3;

                    const math::Double2 x0r = math::Double2::Load(re + i0);
                    const math::Double2 x0i = math::Double2::Load(im + i0);
                    const math::Double2 x1r = math::Double2::Load(re + i1);
                    const math::Double2 x1i = math::Double2::Load(im + i1);
                    const math::Double2 x2r = math::Double2::Load(re + i2);
                    const math::Double2 x2i = math::Double2::Load(im + i2);
                    const math::Double2 x3r = math::Double2::Load(re + i3);
                    const math::Double2 x3i = math::Double2::Load(im + i3);

                    const math::Double2 t1r = w2r * x1r - w2i * x1i;
                    const math::Double2 t1i = w2r * x1i + w2i * x1r;
                    const math::Double2 t2r = w1r * x2r - w1i * x2i;
                    const math::Double2 t2i = w1r * x2i + w1i * x2r;
                    const math::Double2 t3r = w3r * x3r - w3i * x3i;
                    const math::Double2 t3i = w3r * x3i + w3i * x3r;

                    const math::Double2 p0r = x0r + t1r;
                    const math::Double2 p0i = x0i + t1i;
                    const math::Double2 p1r = x0r - t1r;
                    const math::Double2 p1i = x0i - t1i;
                    const math::Double2 q0r = t2r + t3r;
                    const math::Double2 q0i = t2i + t3i;
                    const math::Double2 q1r = t2r - t3r;
                    const math::Double2 q1i = t2i - t3i;

                    const math::Double2 qrotR = InverseTransform ? -q1i : q1i;
                    const math::Double2 qrotI = InverseTransform ? q1r : -q1r;

                    (p0r + q0r).Store(re + i0);
                    (p0i + q0i).Store(im + i0);
                    (p0r - q0r).Store(re + i2);
                    (p0i - q0i).Store(im + i2);
                    (p1r + qrotR).Store(re + i1);
                    (p1i + qrotI).Store(im + i1);
                    (p1r - qrotR).Store(re + i3);
                    (p1i - qrotI).Store(im + i3);
                }
            }
            offset += half + h2;
            half = step;
        }

        // Remaining radix-2 stage when log2(N) is odd.
        if (half < n)
        {
            const std::size_t step = half << 1;
            const double* wRe = twRe_.data() + offset;
            const double* wIm = twBaseIm + offset;
            for (std::size_t base = 0; base < n; base += step)
            {
                for (std::size_t j = 0; j < half; j += 2)
                {
                    const math::Double2 wr = math::Double2::Load(wRe + j);
                    const math::Double2 wi = math::Double2::Load(wIm + j);
                    const std::size_t a = base + j;
                    const std::size_t b = a + half;
                    const math::Double2 br = math::Double2::Load(re + b);
                    const math::Double2 bi = math::Double2::Load(im + b);
                    const math::Double2 ar = math::Double2::Load(re + a);
                    const math::Double2 ai = math::Double2::Load(im + a);
                    const math::Double2 tr = wr * br - wi * bi;
                    const math::Double2 ti = wr * bi + wi * br;
                    (ar - tr).Store(re + b);
                    (ai - ti).Store(im + b);
                    (ar + tr).Store(re + a);
                    (ai + ti).Store(im + a);
                }
            }
        }

        if constexpr (InverseTransform)
        {
            const math::Double2 invN = math::Double2::Splat(1.0 / static_cast<double>(n));
            for (std::size_t i = 0; i < n; i += 2)
            {
                (math::Double2::Load(re + i) * invN).Store(re + i);
                (math::Double2::Load(im + i) * invN).Store(im + i);
            }
        }
    }

    std::size_t size_ = 0;
    std::size_t log2Size_ = 0;
    std::size_t swapCount_ = 0;
    std::array<std::uint32_t, MaxSize / 2> bitRevA_ {};
    std::array<std::uint32_t, MaxSize / 2> bitRevB_ {};
    std::array<double, MaxSize> twRe_ {};
    std::array<double, MaxSize> twIm_ {};
    std::array<double, MaxSize> twImInv_ {};
};

} // namespace protocodus::dsp::spectral
