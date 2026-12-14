#pragma once

// Bluestein (1970) chirp-Z arbitrary-length DFT / IDFT supporting ANY transform
// length 1..MaxSize (including primes and non-power-of-two audio frame sizes
// such as 480, 960, 1536, 3072) built over `ComplexFft<T, PaddedPow2>`.
//
// References:
//   - L. I. Bluestein, "A Linear Filtering Approach to the Computation of
//     Discrete Fourier Transform", IEEE Trans. Audio and Electroacoustics,
//     Vol. AU-18, No. 4, Dec. 1970, pp. 451-455.
//   - L. R. Rabiner, R. W. Schafer, and C. M. Rader, "The Chirp z-Transform
//     Algorithm", IEEE Trans. Audio and Electroacoustics, Vol. AU-17, No. 2,
//     June 1969, pp. 86-92.
//
// Algorithm:
//   Using n*k = (n^2 + k^2 - (k - n)^2) / 2, the N-point DFT is evaluated as
//   an M-point circular convolution (M = NextPow2 >= 2*N - 1) using
//   `ComplexFft`'s bit-reversal-free `ForwardUnordered` / `Multiply` /
//   `InverseUnordered` path:
//       X[k] = w[k] * ((x * w) (*) conj(w))[k],   w[n] = exp(-j * pi * n^2 / N).
//   The quadratic chirp angle (n^2 mod 2N) / (2N) is reduced in exact 64-bit
//   integer arithmetic before calling `SinCosTurns` to preserve full precision.
//
// Zero allocations after `Prepare(size)`, NaN/Inf input sanitization, zero
// banned headers (<cmath>/<cstring>/<complex>/<vector>), alignof <= 8.
// Heap-allocate (`std::make_unique`) large `MaxSize` instances.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"
#include "ProtocodusDSP/Spectral/Fft.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace protocodus::dsp::spectral {

namespace detail {

constexpr std::size_t BluesteinPaddedSize(std::size_t maxSize) noexcept
{
    const std::size_t needed = (maxSize <= 1) ? 8 : (2 * maxSize - 1);
    std::size_t pow2 = 8;
    while (pow2 < needed)
        pow2 <<= 1;
    return pow2;
}

} // namespace detail

template <typename T, std::size_t MaxSize>
class ArbitraryFft
{
    static_assert(MaxSize >= 1, "ArbitraryFft MaxSize must be >= 1");

public:
    static constexpr std::size_t kMaxSize = MaxSize;
    static constexpr std::size_t kPaddedSize = detail::BluesteinPaddedSize(MaxSize);

    ArbitraryFft() noexcept
    {
        Prepare(MaxSize);
    }

    // Configure active transform length `size` in [1, MaxSize]. Setup-time only.
    // Returns false without altering state if `size` is out of range.
    bool Prepare(std::size_t size) noexcept
    {
        if (size == 0 || size > MaxSize)
            return false;

        size_ = size;
        if (!fftPrepared_)
        {
            fft_.Prepare();
            fftPrepared_ = true;
        }

        if (size_ == 1)
        {
            chirpCos_[0] = T(1);
            chirpSin_[0] = T(0);
            return true;
        }

        const std::uint64_t twoN = 2ull * static_cast<std::uint64_t>(size_);
        const double invTwoN = 1.0 / static_cast<double>(twoN);

        std::size_t n = 0;
        if constexpr (std::is_same<T, float>::value)
        {
            for (; n + 4 <= size_; n += 4)
            {
                const std::uint64_t n0 = static_cast<std::uint64_t>(n);
                const std::uint64_t n1 = n0 + 1ull;
                const std::uint64_t n2 = n0 + 2ull;
                const std::uint64_t n3 = n0 + 3ull;
                const math::Float4 turns = math::Float4::Of(
                    static_cast<float>(static_cast<double>((n0 * n0) % twoN) * invTwoN),
                    static_cast<float>(static_cast<double>((n1 * n1) % twoN) * invTwoN),
                    static_cast<float>(static_cast<double>((n2 * n2) % twoN) * invTwoN),
                    static_cast<float>(static_cast<double>((n3 * n3) % twoN) * invTwoN));
                math::Float4 s = math::Float4::Splat(0.0f);
                math::Float4 c = math::Float4::Splat(1.0f);
                math::SinCosTurns(turns, s, c);
                c.Store(chirpCos_.data() + n);
                (-s).Store(chirpSin_.data() + n);
            }
        }
        else
        {
            for (; n + 2 <= size_; n += 2)
            {
                const std::uint64_t n0 = static_cast<std::uint64_t>(n);
                const std::uint64_t n1 = n0 + 1ull;
                const math::Double2 turns = math::Double2::Of(
                    static_cast<double>((n0 * n0) % twoN) * invTwoN,
                    static_cast<double>((n1 * n1) % twoN) * invTwoN);
                math::Double2 s = math::Double2::Splat(0.0);
                math::Double2 c = math::Double2::Splat(1.0);
                math::SinCosTurns(turns, s, c);
                chirpCos_[n] = static_cast<T>(c[0]);
                chirpCos_[n + 1] = static_cast<T>(c[1]);
                chirpSin_[n] = static_cast<T>(-s[0]);
                chirpSin_[n + 1] = static_cast<T>(-s[1]);
            }
        }
        for (; n < size_; ++n)
        {
            const std::uint64_t n64 = static_cast<std::uint64_t>(n);
            // Exact modular reduction keeps turns in [0, 1) with zero precision loss.
            const std::uint64_t rem = (n64 * n64) % twoN;
            double s = 0.0;
            double c = 1.0;
            math::SinCosTurns(static_cast<double>(rem) * invTwoN, s, c);
            // w[n] = exp(-j * pi * n^2 / N) = c - j*s
            chirpCos_[n] = static_cast<T>(c);
            chirpSin_[n] = static_cast<T>(-s);
        }

        // Build wrapped chirp filter b[m] = conj(w[m]) for circular convolution of length M.
        bSpecRe_.fill(T(0));
        bSpecIm_.fill(T(0));
        bSpecRe_[0] = chirpCos_[0];
        bSpecIm_[0] = -chirpSin_[0];
        for (std::size_t n = 1; n < size_; ++n)
        {
            const T cr = chirpCos_[n];
            const T ci = -chirpSin_[n];
            bSpecRe_[n] = cr;
            bSpecIm_[n] = ci;
            bSpecRe_[kPaddedSize - n] = cr;
            bSpecIm_[kPaddedSize - n] = ci;
        }

        // Pre-transform b in unordered DIF form (no bit-reversal needed).
        fft_.ForwardUnordered(bSpecRe_.data(), bSpecIm_.data());
        return true;
    }

    std::size_t Size() const noexcept { return size_; }

    // In-place forward DFT of length `Size()`:
    //   X[k] = sum_{n=0..N-1} x[n] * exp(-j * 2*pi * n * k / N).
    // Non-finite inputs are sanitized to 0.
    void Forward(T* re, T* im) noexcept
    {
        if (re == nullptr || im == nullptr || size_ == 0)
            return;

        if (size_ == 1)
        {
            re[0] = math::IsFinite(re[0]) ? re[0] : T(0);
            im[0] = math::IsFinite(im[0]) ? im[0] : T(0);
            return;
        }

        // 1. Pre-chirp: a[n] = x[n] * w[n], zero-pad [size_..kPaddedSize-1].
        for (std::size_t n = 0; n < size_; ++n)
        {
            const T xr = math::IsFinite(re[n]) ? re[n] : T(0);
            const T xi = math::IsFinite(im[n]) ? im[n] : T(0);
            const T wr = chirpCos_[n];
            const T wi = chirpSin_[n];
            workRe_[n] = xr * wr - xi * wi;
            workIm_[n] = xr * wi + xi * wr;
        }
        for (std::size_t n = size_; n < kPaddedSize; ++n)
        {
            workRe_[n] = T(0);
            workIm_[n] = T(0);
        }

        // 2. Circular convolution via unordered DIF/DIT ComplexFft.
        fft_.ForwardUnordered(workRe_.data(), workIm_.data());
        ComplexFft<T, kPaddedSize>::Multiply(workRe_.data(), workIm_.data(),
                                             bSpecRe_.data(), bSpecIm_.data(),
                                             workRe_.data(), workIm_.data());
        fft_.InverseUnordered(workRe_.data(), workIm_.data());

        // 3. Post-chirp: X[k] = y[k] * w[k].
        for (std::size_t k = 0; k < size_; ++k)
        {
            const T yr = workRe_[k];
            const T yi = workIm_[k];
            const T wr = chirpCos_[k];
            const T wi = chirpSin_[k];
            re[k] = yr * wr - yi * wi;
            im[k] = yr * wi + yi * wr;
        }
    }

    // In-place inverse DFT of length `Size()`:
    //   x[n] = (1 / N) * sum_{k=0..N-1} X[k] * exp(+j * 2*pi * n * k / N).
    // Uses conjugate duality: IDFT(X) = (1/N) * conj(DFT(conj(X))).
    void Inverse(T* re, T* im) noexcept
    {
        if (re == nullptr || im == nullptr || size_ == 0)
            return;

        if (size_ == 1)
        {
            re[0] = math::IsFinite(re[0]) ? re[0] : T(0);
            im[0] = math::IsFinite(im[0]) ? im[0] : T(0);
            return;
        }

        for (std::size_t k = 0; k < size_; ++k)
        {
            re[k] = math::IsFinite(re[k]) ? re[k] : T(0);
            im[k] = math::IsFinite(im[k]) ? -im[k] : T(0);
        }

        Forward(re, im);

        const T invN = T(1) / static_cast<T>(size_);
        for (std::size_t n = 0; n < size_; ++n)
        {
            re[n] *= invN;
            im[n] = -im[n] * invN;
        }
    }

    // Convenience real-input forward transform: writes full complex spectrum
    // `outRe[0..Size()-1]`, `outIm[0..Size()-1]`.
    void ForwardReal(const T* timeIn, T* outRe, T* outIm) noexcept
    {
        if (timeIn == nullptr || outRe == nullptr || outIm == nullptr || size_ == 0)
            return;
        for (std::size_t n = 0; n < size_; ++n)
        {
            outRe[n] = math::IsFinite(timeIn[n]) ? timeIn[n] : T(0);
            outIm[n] = T(0);
        }
        Forward(outRe, outIm);
    }

    // Convenience real-output inverse transform from full complex spectrum
    // `inRe[0..Size()-1]`, `inIm[0..Size()-1]` (non-destructive on inputs).
    void InverseReal(const T* inRe, const T* inIm, T* timeOut) noexcept
    {
        if (inRe == nullptr || inIm == nullptr || timeOut == nullptr || size_ == 0)
            return;
        for (std::size_t k = 0; k < size_; ++k)
        {
            tmpRe_[k] = inRe[k];
            tmpIm_[k] = inIm[k];
        }
        Inverse(tmpRe_.data(), tmpIm_.data());
        for (std::size_t n = 0; n < size_; ++n)
            timeOut[n] = tmpRe_[n];
    }

private:
    ComplexFft<T, kPaddedSize> fft_ {};
    std::size_t size_ = 0;
    bool fftPrepared_ = false;

    std::array<T, MaxSize> chirpCos_ {};
    std::array<T, MaxSize> chirpSin_ {};
    std::array<T, kPaddedSize> bSpecRe_ {};
    std::array<T, kPaddedSize> bSpecIm_ {};
    std::array<T, kPaddedSize> workRe_ {};
    std::array<T, kPaddedSize> workIm_ {};
    std::array<T, MaxSize> tmpRe_ {};
    std::array<T, MaxSize> tmpIm_ {};
};

static_assert(alignof(ArbitraryFft<double, 480>) <= 8,
              "ArbitraryFft alignment must stay <= 8 bytes for Rack heap");
static_assert(alignof(ArbitraryFft<float, 480>) <= 8,
              "ArbitraryFft alignment must stay <= 8 bytes for Rack heap");

} // namespace protocodus::dsp::spectral
