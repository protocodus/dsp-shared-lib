#pragma once

// Fixed-capacity mixed-radix (2, 3, 4, 5) complex/real FFT and half-bin shifted
// ModifiedRealFft (adapted from Signalsmith Audio DSP `fft.h` / `spectral.h`, MIT).
//
// Ideal for 5-smooth frame sizes N = 2^a * 3^b * 5^c (e.g., 192, 240, 384, 480,
// 768, 960, 1536, 3072) without Bluestein padding overhead.
//
// ModifiedRealFft shifts the DFT frequency grid by +0.5 bins:
//   X[k] = sum_{n=0..N-1} x[n] * exp(-j * 2*pi * (k + 0.5) * n / N),  k = 0..N/2-1,
// giving N/2 uniform complex bins with no real-only DC or Nyquist edge cases.
//
// Zero heap allocations, zero banned headers (<cmath>/<cstring>/<complex>/<vector>),
// zero load-time globals, alignof <= 8. Heap-allocate (`std::make_unique`) large
// instances.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace protocodus::dsp::spectral {

inline bool IsSmoothFftSize(std::size_t n) noexcept
{
    if (n < 2)
        return false;
    while ((n % 2u) == 0u)
        n /= 2u;
    while ((n % 3u) == 0u)
        n /= 3u;
    while ((n % 5u) == 0u)
        n /= 5u;
    return n == 1u;
}

inline std::size_t SmoothFftSizeAtLeast(std::size_t n) noexcept
{
    if (n <= 2u)
        return 2u;
    constexpr std::size_t kCap = std::size_t(1) << 30;
    if (n >= kCap)
        return kCap;
    while (!IsSmoothFftSize(n))
        ++n;
    return n;
}

inline std::size_t SmoothFftSizeAtMost(std::size_t n) noexcept
{
    if (n <= 2u)
        return 2u;
    while (n > 2u && !IsSmoothFftSize(n))
        --n;
    return n;
}

template <typename T, std::size_t MaxSize>
class MixedRadixFft
{
    static_assert(std::is_floating_point_v<T>, "MixedRadixFft requires float or double");
    static_assert(MaxSize >= 2, "MixedRadixFft MaxSize must be >= 2");

public:
    static constexpr std::size_t kMaxSize = MaxSize;
    static constexpr std::size_t kMaxStages = 32;

    MixedRadixFft() noexcept
    {
        if (IsSmoothFftSize(MaxSize))
            Prepare(MaxSize);
    }

    // Configure transform length `size` (must be in [2, MaxSize] and 5-smooth).
    // Returns false and leaves size_ == 0 (or clears on invalid size) if unsupported.
    bool Prepare(std::size_t size) noexcept
    {
        if (size > MaxSize || !IsSmoothFftSize(size))
        {
            size_ = 0;
            stageCount_ = 0;
            return false;
        }

        std::array<std::uint8_t, kMaxStages> primes {};
        std::size_t primeCount = 0;
        std::size_t rem = size;
        while ((rem % 2u) == 0u && primeCount < kMaxStages)
        {
            primes[primeCount++] = 2u;
            rem /= 2u;
        }
        while ((rem % 3u) == 0u && primeCount < kMaxStages)
        {
            primes[primeCount++] = 3u;
            rem /= 3u;
        }
        while ((rem % 5u) == 0u && primeCount < kMaxStages)
        {
            primes[primeCount++] = 5u;
            rem /= 5u;
        }
        if (rem != 1u)
        {
            size_ = 0;
            stageCount_ = 0;
            return false;
        }

        stageCount_ = 0;
        std::size_t p = 0;
        while (p < primeCount)
        {
            if (p + 1 < primeCount && primes[p] == 2u && primes[p + 1] == 2u)
            {
                radices_[stageCount_++] = 4u;
                p += 2;
            }
            else
            {
                radices_[stageCount_++] = primes[p++];
            }
        }

        // Precompute mixed-radix digit-reversal permutation:
        // k = d_0 + r_0 * (d_1 + r_1 * (...)) -> perm_[k] = sum_s d_s * (N / prod_{j<=s} r_j).
        std::array<std::size_t, kMaxStages> outWeights {};
        std::size_t prod = 1;
        for (std::size_t s = 0; s < stageCount_; ++s)
        {
            prod *= radices_[s];
            outWeights[s] = size / prod;
        }

        for (std::size_t k = 0; k < size; ++k)
        {
            std::size_t x = k;
            std::size_t mapped = 0;
            for (std::size_t s = 0; s < stageCount_; ++s)
            {
                const std::size_t r = radices_[s];
                const std::size_t d = x % r;
                x /= r;
                mapped += d * outWeights[s];
            }
            perm_[k] = static_cast<std::uint32_t>(mapped);
        }

        // Precompute twiddle factors per stage: (r_s - 1) * stride_s entries.
        std::size_t twOffset = 0;
        std::size_t stride = 1;
        for (std::size_t s = 0; s < stageCount_; ++s)
        {
            const std::size_t r = radices_[s];
            const std::size_t span = stride * r;
            stageStrides_[s] = stride;
            stageTwOffsets_[s] = twOffset;
            const double invSpan = 1.0 / static_cast<double>(span);
            for (std::size_t j = 0; j < stride; ++j)
            {
                for (std::size_t b = 1; b < r; ++b)
                {
                    double sv = 0.0, cv = 1.0;
                    math::SinCosTurns(static_cast<double>(j * b) * invSpan, sv, cv);
                    twiddleCos_[twOffset] = static_cast<T>(cv);
                    twiddleSin_[twOffset] = static_cast<T>(-sv);
                    ++twOffset;
                }
            }
            stride = span;
        }

        size_ = size;
        return true;
    }

    std::size_t Size() const noexcept { return size_; }
    bool IsPrepared() const noexcept { return size_ >= 2u; }

    void Forward(T* re, T* im) const noexcept
    {
        if (re == nullptr || im == nullptr || size_ == 0u)
            return;

        for (std::size_t k = 0; k < size_; ++k)
        {
            const std::size_t src = perm_[k];
            const T xr = re[src];
            const T xi = im[src];
            scratchRe_[k] = math::IsFinite(xr) ? xr : T(0);
            scratchIm_[k] = math::IsFinite(xi) ? xi : T(0);
        }
        for (std::size_t k = 0; k < size_; ++k)
        {
            re[k] = scratchRe_[k];
            im[k] = scratchIm_[k];
        }

        RunButterflies(re, im);
    }

    void Inverse(T* re, T* im) const noexcept
    {
        if (re == nullptr || im == nullptr || size_ == 0u)
            return;

        for (std::size_t k = 0; k < size_; ++k)
            im[k] = -im[k];

        Forward(re, im);

        const T invSize = T(1) / static_cast<T>(size_);
        for (std::size_t k = 0; k < size_; ++k)
        {
            re[k] *= invSize;
            im[k] = -im[k] * invSize;
        }
    }

    // Real-to-complex DFT returning the first `size_ / 2 + 1` Hermitian bins.
    // `in` and `outRe`/`outIm` must be non-null; `in` may alias `outRe`.
    void ForwardReal(const T* in, T* outRe, T* outIm) const noexcept
    {
        if (in == nullptr || outRe == nullptr || outIm == nullptr || size_ == 0u)
            return;
        for (std::size_t i = 0; i < size_; ++i)
        {
            const T x = in[i];
            workRe_[i] = math::IsFinite(x) ? x : T(0);
            workIm_[i] = T(0);
        }
        Forward(workRe_.data(), workIm_.data());
        const std::size_t bins = size_ / 2u + 1u;
        for (std::size_t k = 0; k < bins; ++k)
        {
            outRe[k] = workRe_[k];
            outIm[k] = workIm_[k];
        }
    }

    // Complex-to-real IDFT from `size_ / 2 + 1` Hermitian bins into `out[0..size_-1]`.
    void InverseReal(const T* inRe, const T* inIm, T* out) const noexcept
    {
        if (inRe == nullptr || inIm == nullptr || out == nullptr || size_ == 0u)
            return;
        const std::size_t half = size_ / 2u;
        workRe_[0] = math::IsFinite(inRe[0]) ? inRe[0] : T(0);
        workIm_[0] = T(0);
        for (std::size_t k = 1; k < half; ++k)
        {
            const T r = math::IsFinite(inRe[k]) ? inRe[k] : T(0);
            const T i = math::IsFinite(inIm[k]) ? inIm[k] : T(0);
            workRe_[k] = r;
            workIm_[k] = i;
            workRe_[size_ - k] = r;
            workIm_[size_ - k] = -i;
        }
        if ((size_ & 1u) == 0u)
        {
            workRe_[half] = math::IsFinite(inRe[half]) ? inRe[half] : T(0);
            workIm_[half] = T(0);
        }
        else if (half >= 1u)
        {
            const T r = math::IsFinite(inRe[half]) ? inRe[half] : T(0);
            const T i = math::IsFinite(inIm[half]) ? inIm[half] : T(0);
            workRe_[half] = r;
            workIm_[half] = i;
            workRe_[size_ - half] = r;
            workIm_[size_ - half] = -i;
        }
        Inverse(workRe_.data(), workIm_.data());
        for (std::size_t n = 0; n < size_; ++n)
            out[n] = workRe_[n];
    }

private:
    static inline void MulComplex(T xr, T xi, T wr, T wi, T& outR, T& outI) noexcept
    {
        outR = xr * wr - xi * wi;
        outI = xr * wi + xi * wr;
    }

    void RunButterflies(T* re, T* im) const noexcept
    {
        constexpr T kSqrt3Over2 = static_cast<T>(0.86602540378443864676);
        constexpr T kCos2Pi5 = static_cast<T>(0.30901699437494742410);
        constexpr T kCos4Pi5 = static_cast<T>(-0.80901699437494742410);
        constexpr T kSin2Pi5 = static_cast<T>(0.95105651629515357212);
        constexpr T kSin4Pi5 = static_cast<T>(0.58778525229247312917);

        for (std::size_t s = 0; s < stageCount_; ++s)
        {
            const std::size_t r = radices_[s];
            const std::size_t stride = stageStrides_[s];
            const std::size_t span = stride * r;
            const std::size_t twBase = stageTwOffsets_[s];

            if (r == 2u)
            {
                for (std::size_t i = 0; i < size_; i += span)
                {
                    for (std::size_t j = 0; j < stride; ++j)
                    {
                        const std::size_t i0 = i + j;
                        const std::size_t i1 = i0 + stride;
                        const T x0r = re[i0], x0i = im[i0];
                        T t1r {}, t1i {};
                        MulComplex(re[i1], im[i1], twiddleCos_[twBase + j], twiddleSin_[twBase + j], t1r, t1i);
                        re[i0] = x0r + t1r;
                        im[i0] = x0i + t1i;
                        re[i1] = x0r - t1r;
                        im[i1] = x0i - t1i;
                    }
                }
            }
            else if (r == 4u)
            {
                for (std::size_t i = 0; i < size_; i += span)
                {
                    for (std::size_t j = 0; j < stride; ++j)
                    {
                        const std::size_t i0 = i + j;
                        const std::size_t i1 = i0 + stride;
                        const std::size_t i2 = i1 + stride;
                        const std::size_t i3 = i2 + stride;
                        const std::size_t tw = twBase + j * 3u;
                        const T t0r = re[i0], t0i = im[i0];
                        T t1r {}, t1i {}, t2r {}, t2i {}, t3r {}, t3i {};
                        MulComplex(re[i1], im[i1], twiddleCos_[tw], twiddleSin_[tw], t1r, t1i);
                        MulComplex(re[i2], im[i2], twiddleCos_[tw + 1], twiddleSin_[tw + 1], t2r, t2i);
                        MulComplex(re[i3], im[i3], twiddleCos_[tw + 2], twiddleSin_[tw + 2], t3r, t3i);

                        const T a0r = t0r + t2r, a0i = t0i + t2i;
                        const T a1r = t0r - t2r, a1i = t0i - t2i;
                        const T b0r = t1r + t3r, b0i = t1i + t3i;
                        const T b1r = t1r - t3r, b1i = t1i - t3i;

                        re[i0] = a0r + b0r;
                        im[i0] = a0i + b0i;
                        re[i1] = a1r + b1i;
                        im[i1] = a1i - b1r;
                        re[i2] = a0r - b0r;
                        im[i2] = a0i - b0i;
                        re[i3] = a1r - b1i;
                        im[i3] = a1i + b1r;
                    }
                }
            }
            else if (r == 3u)
            {
                for (std::size_t i = 0; i < size_; i += span)
                {
                    for (std::size_t j = 0; j < stride; ++j)
                    {
                        const std::size_t i0 = i + j;
                        const std::size_t i1 = i0 + stride;
                        const std::size_t i2 = i1 + stride;
                        const std::size_t tw = twBase + j * 2u;
                        const T x0r = re[i0], x0i = im[i0];
                        T t1r {}, t1i {}, t2r {}, t2i {};
                        MulComplex(re[i1], im[i1], twiddleCos_[tw], twiddleSin_[tw], t1r, t1i);
                        MulComplex(re[i2], im[i2], twiddleCos_[tw + 1], twiddleSin_[tw + 1], t2r, t2i);

                        const T sr = t1r + t2r, si = t1i + t2i;
                        const T dr = t1r - t2r, di = t1i - t2i;
                        const T m0r = x0r - T(0.5) * sr;
                        const T m0i = x0i - T(0.5) * si;

                        re[i0] = x0r + sr;
                        im[i0] = x0i + si;
                        re[i1] = m0r + kSqrt3Over2 * di;
                        im[i1] = m0i - kSqrt3Over2 * dr;
                        re[i2] = m0r - kSqrt3Over2 * di;
                        im[i2] = m0i + kSqrt3Over2 * dr;
                    }
                }
            }
            else // r == 5u
            {
                for (std::size_t i = 0; i < size_; i += span)
                {
                    for (std::size_t j = 0; j < stride; ++j)
                    {
                        const std::size_t i0 = i + j;
                        const std::size_t i1 = i0 + stride;
                        const std::size_t i2 = i1 + stride;
                        const std::size_t i3 = i2 + stride;
                        const std::size_t i4 = i3 + stride;
                        const std::size_t tw = twBase + j * 4u;
                        const T x0r = re[i0], x0i = im[i0];
                        T t1r {}, t1i {}, t2r {}, t2i {}, t3r {}, t3i {}, t4r {}, t4i {};
                        MulComplex(re[i1], im[i1], twiddleCos_[tw], twiddleSin_[tw], t1r, t1i);
                        MulComplex(re[i2], im[i2], twiddleCos_[tw + 1], twiddleSin_[tw + 1], t2r, t2i);
                        MulComplex(re[i3], im[i3], twiddleCos_[tw + 2], twiddleSin_[tw + 2], t3r, t3i);
                        MulComplex(re[i4], im[i4], twiddleCos_[tw + 3], twiddleSin_[tw + 3], t4r, t4i);

                        const T p1r = t1r + t4r, p1i = t1i + t4i;
                        const T p2r = t2r + t3r, p2i = t2i + t3i;
                        const T m1r = t1r - t4r, m1i = t1i - t4i;
                        const T m2r = t2r - t3r, m2i = t2i - t3i;

                        const T a1r = x0r + kCos2Pi5 * p1r + kCos4Pi5 * p2r;
                        const T a1i = x0i + kCos2Pi5 * p1i + kCos4Pi5 * p2i;
                        const T a2r = x0r + kCos4Pi5 * p1r + kCos2Pi5 * p2r;
                        const T a2i = x0i + kCos4Pi5 * p1i + kCos2Pi5 * p2i;

                        const T b1r = kSin2Pi5 * m1r + kSin4Pi5 * m2r;
                        const T b1i = kSin2Pi5 * m1i + kSin4Pi5 * m2i;
                        const T b2r = kSin4Pi5 * m1r - kSin2Pi5 * m2r;
                        const T b2i = kSin4Pi5 * m1i - kSin2Pi5 * m2i;

                        re[i0] = x0r + p1r + p2r;
                        im[i0] = x0i + p1i + p2i;
                        re[i1] = a1r + b1i;
                        im[i1] = a1i - b1r;
                        re[i4] = a1r - b1i;
                        im[i4] = a1i + b1r;
                        re[i2] = a2r + b2i;
                        im[i2] = a2i - b2r;
                        re[i3] = a2r - b2i;
                        im[i3] = a2i + b2r;
                    }
                }
            }
        }
    }

    std::size_t size_ = 0;
    std::size_t stageCount_ = 0;
    std::array<std::uint8_t, kMaxStages> radices_ {};
    std::array<std::size_t, kMaxStages> stageStrides_ {};
    std::array<std::size_t, kMaxStages> stageTwOffsets_ {};
    std::array<std::uint32_t, MaxSize> perm_ {};
    std::array<T, MaxSize> twiddleCos_ {};
    std::array<T, MaxSize> twiddleSin_ {};
    mutable std::array<T, MaxSize> scratchRe_ {};
    mutable std::array<T, MaxSize> scratchIm_ {};
    mutable std::array<T, MaxSize> workRe_ {};
    mutable std::array<T, MaxSize> workIm_ {};
};

// Half-bin shifted real-to-complex FFT producing N/2 complex bins centered at
// frequencies (k + 0.5) / N for k = 0..N/2-1 (Signalsmith Audio DSP, MIT).
template <typename T, std::size_t MaxSize>
class ModifiedRealFft
{
    static_assert(std::is_floating_point_v<T>, "ModifiedRealFft requires float or double");
    static_assert(MaxSize >= 4 && (MaxSize % 2u) == 0u, "ModifiedRealFft MaxSize must be even >= 4");

public:
    static constexpr std::size_t kMaxSize = MaxSize;
    static constexpr std::size_t kMaxHalfSize = MaxSize / 2u;

    ModifiedRealFft() noexcept
    {
        if (IsSmoothFftSize(kMaxHalfSize))
            Prepare(MaxSize);
    }

    bool Prepare(std::size_t size) noexcept
    {
        if (size < 4u || size > MaxSize || (size & 1u) != 0u || !IsSmoothFftSize(size / 2u))
        {
            size_ = 0;
            return false;
        }
        const std::size_t half = size / 2u;
        if (!fft_.Prepare(half))
        {
            size_ = 0;
            return false;
        }
        const double invSize = 1.0 / static_cast<double>(size);
        for (std::size_t i = 0; i < half; ++i)
        {
            double sv = 0.0, cv = 1.0;
            math::SinCosTurns(static_cast<double>(i) * invSize, sv, cv);
            rotCos_[i] = static_cast<T>(cv);
            rotSin_[i] = static_cast<T>(-sv);
        }
        const std::size_t hh = half / 4u + (half % 4u != 0u ? 1u : 0u);
        const std::size_t pairLimit = (half + 1u) / 2u;
        const std::size_t twCount = pairLimit > hh ? pairLimit : hh;
        for (std::size_t i = 0; i < twCount; ++i)
        {
            double sv = 0.0, cv = 1.0;
            math::SinCosTurns((static_cast<double>(i) + 0.5) * invSize, sv, cv);
            // -j * exp(-j * 2*pi * (i + 0.5) / N) = -sin(...) - j*cos(...)
            twMinusICos_[i] = static_cast<T>(-sv);
            twMinusISin_[i] = static_cast<T>(-cv);
        }
        size_ = size;
        return true;
    }

    std::size_t Size() const noexcept { return size_; }
    std::size_t Bins() const noexcept { return size_ / 2u; }
    bool IsPrepared() const noexcept { return size_ >= 4u; }

    // Transforms `timeIn[0..Size()-1]` into `specRe[0..Bins()-1]`, `specIm[0..Bins()-1]`.
    void Forward(const T* timeIn, T* specRe, T* specIm) const noexcept
    {
        if (timeIn == nullptr || specRe == nullptr || specIm == nullptr || size_ == 0u)
            return;
        const std::size_t half = size_ / 2u;
        for (std::size_t i = 0; i < half; ++i)
        {
            const T xr = math::IsFinite(timeIn[2u * i]) ? timeIn[2u * i] : T(0);
            const T xi = math::IsFinite(timeIn[2u * i + 1u]) ? timeIn[2u * i + 1u] : T(0);
            const T cr = rotCos_[i];
            const T ci = rotSin_[i];
            bufRe_[i] = xr * cr - xi * ci;
            bufIm_[i] = xr * ci + xi * cr;
        }

        fft_.Forward(bufRe_.data(), bufIm_.data());

        const std::size_t pairLimit = (half + 1u) / 2u;
        for (std::size_t i = 0; i < pairLimit; ++i)
        {
            const std::size_t conjI = half - 1u - i;
            const T ar = bufRe_[i], ai = bufIm_[i];
            const T br = bufRe_[conjI], bi = -bufIm_[conjI]; // conj(Z[conjI])

            const T oddR = T(0.5) * (ar + br);
            const T oddI = T(0.5) * (ai + bi);
            const T evenIR = T(0.5) * (ar - br);
            const T evenII = T(0.5) * (ai - bi);

            const T tr = twMinusICos_[i];
            const T ti = twMinusISin_[i];
            const T evenRotR = evenIR * tr - evenII * ti;
            const T evenRotI = evenIR * ti + evenII * tr;

            specRe[i] = oddR + evenRotR;
            specIm[i] = oddI + evenRotI;
            if (conjI != i)
            {
                specRe[conjI] = oddR - evenRotR;
                specIm[conjI] = -(oddI - evenRotI);
            }
        }
    }

    // Transforms `specRe[0..Bins()-1]`, `specIm[0..Bins()-1]` back into `timeOut[0..Size()-1]`.
    void Inverse(const T* specRe, const T* specIm, T* timeOut) const noexcept
    {
        if (specRe == nullptr || specIm == nullptr || timeOut == nullptr || size_ == 0u)
            return;
        const std::size_t half = size_ / 2u;
        const std::size_t pairLimit = (half + 1u) / 2u;
        for (std::size_t i = 0; i < pairLimit; ++i)
        {
            const std::size_t conjI = half - 1u - i;
            const T vr = math::IsFinite(specRe[i]) ? specRe[i] : T(0);
            const T vi = math::IsFinite(specIm[i]) ? specIm[i] : T(0);
            const T v2r = math::IsFinite(specRe[conjI]) ? specRe[conjI] : T(0);
            const T v2i = math::IsFinite(specIm[conjI]) ? -specIm[conjI] : T(0); // conj(X[conjI])

            const T oddR = T(0.5) * (vr + v2r);
            const T oddI = T(0.5) * (vi + v2i);
            const T rotR = T(0.5) * (vr - v2r);
            const T rotI = T(0.5) * (vi - v2i);

            // Multiply by conj(twMinusI[i])
            const T tr = twMinusICos_[i];
            const T ti = -twMinusISin_[i];
            const T evenIR = rotR * tr - rotI * ti;
            const T evenII = rotR * ti + rotI * tr;

            bufRe_[i] = oddR + evenIR;
            bufIm_[i] = oddI + evenII;
            if (conjI != i)
            {
                bufRe_[conjI] = oddR - evenIR;
                bufIm_[conjI] = -(oddI - evenII);
            }
        }

        fft_.Inverse(bufRe_.data(), bufIm_.data());

        for (std::size_t i = 0; i < half; ++i)
        {
            const T vr = bufRe_[i];
            const T vi = bufIm_[i];
            const T cr = rotCos_[i];
            const T ci = -rotSin_[i]; // conj(rot)
            timeOut[2u * i] = vr * cr - vi * ci;
            timeOut[2u * i + 1u] = vr * ci + vi * cr;
        }
    }

private:
    MixedRadixFft<T, kMaxHalfSize> fft_ {};
    std::size_t size_ = 0;
    std::array<T, kMaxHalfSize> rotCos_ {};
    std::array<T, kMaxHalfSize> rotSin_ {};
    std::array<T, kMaxHalfSize / 2u + 2u> twMinusICos_ {};
    std::array<T, kMaxHalfSize / 2u + 2u> twMinusISin_ {};
    mutable std::array<T, kMaxHalfSize> bufRe_ {};
    mutable std::array<T, kMaxHalfSize> bufIm_ {};
};

} // namespace protocodus::dsp::spectral
