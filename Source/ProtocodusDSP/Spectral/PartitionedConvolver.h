#pragma once

// Fixed-capacity, zero-allocation uniform partitioned overlap-save convolver
// for real signals (float or double). Supports runtime power-of-two block
// sizes up to MaxBlockSize and impulse responses up to MaxBlockSize *
// MaxPartitions samples, with alignof <= 8 and zero cmath/cstring/vector.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace protocodus::dsp::spectral {

template <typename T, std::size_t MaxBlockSize, std::size_t MaxPartitions>
class PartitionedConvolver
{
    static_assert(MaxBlockSize >= 8 && (MaxBlockSize & (MaxBlockSize - 1)) == 0,
                  "MaxBlockSize must be a power of two >= 8");
    static_assert(MaxPartitions >= 1, "MaxPartitions must be >= 1");

public:
    static constexpr std::size_t kMaxBlockSize = MaxBlockSize;
    static constexpr std::size_t kMaxFftSize = 2 * MaxBlockSize;
    static constexpr std::size_t kMaxBins = MaxBlockSize + 1;
    static constexpr std::size_t kMaxPartitions = MaxPartitions;
    static constexpr std::size_t kMaxImpulseLength = MaxBlockSize * MaxPartitions;

    PartitionedConvolver() noexcept { Prepare(MaxBlockSize); }

    bool Prepare(std::size_t blockSize) noexcept
    {
        if (blockSize < 8 || blockSize > MaxBlockSize || (blockSize & (blockSize - 1)) != 0)
            return false;

        blockSize_ = blockSize;
        fftSize_ = blockSize << 1;
        halfFft_ = blockSize;
        bins_ = blockSize + 1;
        numPartitions_ = 0;
        impulseLength_ = 0;

        for (std::size_t m = 0; m < halfFft_ / 2; ++m)
        {
            double s = 0.0;
            double c = 1.0;
            math::SinCosTurns(static_cast<double>(m) / static_cast<double>(halfFft_), s, c);
            twCos_[m] = static_cast<T>(c);
            twSin_[m] = static_cast<T>(-s);
        }

        for (std::size_t k = 0; k <= halfFft_ / 2; ++k)
        {
            double s = 0.0;
            double c = 1.0;
            math::SinCosTurns(static_cast<double>(k) / static_cast<double>(fftSize_), s, c);
            unpackCos_[k] = static_cast<T>(c);
            unpackSin_[k] = static_cast<T>(-s);
        }

        for (std::size_t i = 0; i < halfFft_; ++i)
        {
            std::size_t x = i;
            std::size_t r = 0;
            for (std::size_t step = halfFft_; step > 1; step >>= 1)
            {
                r = (r << 1) | (x & 1u);
                x >>= 1;
            }
            bitRev_[i] = static_cast<std::uint32_t>(r);
        }

        Reset();
        return true;
    }

    bool SetImpulseResponse(const T* ir, std::size_t length) noexcept
    {
        if (blockSize_ == 0)
            return false;

        if (ir == nullptr || length == 0)
        {
            numPartitions_ = 0;
            impulseLength_ = 0;
            Reset();
            return true;
        }

        const std::size_t maxLen = blockSize_ * MaxPartitions;
        impulseLength_ = math::Min(length, maxLen);
        numPartitions_ = (impulseLength_ + blockSize_ - 1) / blockSize_;

        for (std::size_t p = 0; p < numPartitions_; ++p)
        {
            timeScratch_.fill(T(0));
            const std::size_t base = p * blockSize_;
            const std::size_t avail = impulseLength_ > base ? math::Min(blockSize_, impulseLength_ - base) : 0;
            for (std::size_t i = 0; i < avail; ++i)
            {
                const T tap = ir[base + i];
                timeScratch_[i] = math::IsFinite(tap) ? tap : T(0);
            }

            T* partRe = irSpecRe_.data() + p * kMaxBins;
            T* partIm = irSpecIm_.data() + p * kMaxBins;
            ForwardReal(timeScratch_.data(), partRe, partIm);
        }

        Reset();
        return true;
    }

    // Strictly O(1) audio-thread-safe reset via lazy partition horizon tracking
    // (bit-exact vs a freshly constructed/cleared convolver; zero buffer fills).
    void Reset() noexcept
    {
        pos_ = 0;
        fdlHead_ = 0;
        validPartitions_ = 0;
        prevInputValid_ = false;
        outBufValid_ = false;
    }

    // Setup-time full zeroing of all time and frequency delay buffers.
    void Clear() noexcept
    {
        Reset();
        prevInput_.fill(T(0));
        inBuf_.fill(T(0));
        outBuf_.fill(T(0));
        fdlRe_.fill(T(0));
        fdlIm_.fill(T(0));
    }

    // Zero-buffering-latency partition processing: blockIn and blockOut each have
    // length BlockSize(). Aliasing blockIn == blockOut is safe.
    void ProcessPartition(const T* blockIn, T* blockOut) noexcept
    {
        if (blockOut == nullptr)
            return;
        if (blockSize_ == 0 || numPartitions_ == 0 || blockIn == nullptr)
        {
            for (std::size_t i = 0; i < blockSize_; ++i)
                blockOut[i] = T(0);
            return;
        }

        for (std::size_t i = 0; i < blockSize_; ++i)
        {
            timeScratch_[i] = prevInputValid_ ? prevInput_[i] : T(0);
            const T raw = blockIn[i];
            const T sample = math::IsFinite(raw) ? raw : T(0);
            timeScratch_[blockSize_ + i] = sample;
            prevInput_[i] = sample;
        }
        prevInputValid_ = true;

        T* headRe = fdlRe_.data() + fdlHead_ * kMaxBins;
        T* headIm = fdlIm_.data() + fdlHead_ * kMaxBins;
        ForwardReal(timeScratch_.data(), headRe, headIm);

        if (validPartitions_ < numPartitions_)
            ++validPartitions_;

        for (std::size_t k = 0; k < bins_; ++k)
        {
            accRe_[k] = T(0);
            accIm_[k] = T(0);
        }

        std::size_t fdlIdx = fdlHead_;
        for (std::size_t p = 0; p < validPartitions_; ++p)
        {
            const T* xRe = fdlRe_.data() + fdlIdx * kMaxBins;
            const T* xIm = fdlIm_.data() + fdlIdx * kMaxBins;
            const T* hRe = irSpecRe_.data() + p * kMaxBins;
            const T* hIm = irSpecIm_.data() + p * kMaxBins;
            for (std::size_t k = 0; k < bins_; ++k)
            {
                const T xr = xRe[k];
                const T xi = xIm[k];
                const T hr = hRe[k];
                const T hi = hIm[k];
                accRe_[k] += xr * hr - xi * hi;
                accIm_[k] += xr * hi + xi * hr;
            }
            fdlIdx = (fdlIdx == 0) ? (numPartitions_ - 1) : (fdlIdx - 1);
        }

        InverseReal(accRe_.data(), accIm_.data(), timeScratch_.data());
        for (std::size_t i = 0; i < blockSize_; ++i)
            blockOut[i] = timeScratch_[blockSize_ + i];

        if (++fdlHead_ >= numPartitions_)
            fdlHead_ = 0;
    }

    // Sample-by-sample processing with exact LatencySamples() == BlockSize().
    T ProcessSample(T input) noexcept
    {
        if (blockSize_ == 0 || numPartitions_ == 0)
            return T(0);

        const T out = outBufValid_ ? outBuf_[pos_] : T(0);
        inBuf_[pos_] = math::IsFinite(input) ? input : T(0);
        if (++pos_ == blockSize_)
        {
            ProcessPartition(inBuf_.data(), outBuf_.data());
            outBufValid_ = true;
            pos_ = 0;
        }
        return out;
    }

    // Arbitrary-length block processing, bit-identical to calling ProcessSample()
    // sample-by-sample (latency == BlockSize()). Aliasing input == output is safe.
    void ProcessBlock(const T* input, T* output, std::size_t numSamples) noexcept
    {
        if (output == nullptr || numSamples == 0)
            return;
        if (blockSize_ == 0 || numPartitions_ == 0 || input == nullptr)
        {
            for (std::size_t i = 0; i < numSamples; ++i)
                output[i] = T(0);
            return;
        }

        for (std::size_t i = 0; i < numSamples; ++i)
            output[i] = ProcessSample(input[i]);
    }

    std::size_t BlockSize() const noexcept { return blockSize_; }
    std::size_t FftSize() const noexcept { return fftSize_; }
    std::size_t PartitionCount() const noexcept { return numPartitions_; }
    std::size_t ImpulseLength() const noexcept { return impulseLength_; }
    std::size_t MaxImpulseLength() const noexcept { return blockSize_ * MaxPartitions; }
    std::size_t LatencySamples() const noexcept { return blockSize_; }

private:
    void ComplexForward(T* re, T* im) const noexcept
    {
        for (std::size_t len = halfFft_; len >= 2; len >>= 1)
        {
            const std::size_t half = len >> 1;
            const std::size_t step = halfFft_ / len;
            for (std::size_t i = 0; i < halfFft_; i += len)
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
                    const T wr = twCos_[tw];
                    const T wi = twSin_[tw];
                    re[i + j] = ur + vr;
                    im[i + j] = ui + vi;
                    re[i + j + half] = tr * wr - ti * wi;
                    im[i + j + half] = tr * wi + ti * wr;
                }
            }
        }
        BitReverse(re, im);
    }

    void ComplexInverse(T* re, T* im) const noexcept
    {
        BitReverse(re, im);
        for (std::size_t len = 2; len <= halfFft_; len <<= 1)
        {
            const std::size_t half = len >> 1;
            const std::size_t step = halfFft_ / len;
            for (std::size_t i = 0; i < halfFft_; i += len)
            {
                for (std::size_t j = 0; j < half; ++j)
                {
                    const std::size_t tw = j * step;
                    const T wr = twCos_[tw];
                    const T wi = -twSin_[tw];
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
        const T invSize = T(1) / static_cast<T>(halfFft_);
        for (std::size_t i = 0; i < halfFft_; ++i)
        {
            re[i] *= invSize;
            im[i] *= invSize;
        }
    }

    void BitReverse(T* re, T* im) const noexcept
    {
        for (std::size_t i = 0; i < halfFft_; ++i)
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

    void ForwardReal(const T* time, T* re, T* im) const noexcept
    {
        for (std::size_t k = 0; k < halfFft_; ++k)
        {
            re[k] = time[2 * k];
            im[k] = time[2 * k + 1];
        }
        ComplexForward(re, im);

        const T z0r = re[0];
        const T z0i = im[0];
        re[0] = z0r + z0i;
        im[0] = T(0);
        re[halfFft_] = z0r - z0i;
        im[halfFft_] = T(0);

        const std::size_t quarter = halfFft_ >> 1;
        im[quarter] = -im[quarter];

        for (std::size_t k = 1; k < quarter; ++k)
        {
            const std::size_t mk = halfFft_ - k;
            const T zkr = re[k];
            const T zki = im[k];
            const T zmkr = re[mk];
            const T zmki = im[mk];

            const T er = T(0.5) * (zkr + zmkr);
            const T ei = T(0.5) * (zki - zmki);
            const T dr = T(0.5) * (zkr - zmkr);
            const T di = T(0.5) * (zki + zmki);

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

    void InverseReal(const T* re, const T* im, T* time) noexcept
    {
        workRe_[0] = T(0.5) * (re[0] + re[halfFft_]);
        workIm_[0] = T(0.5) * (re[0] - re[halfFft_]);

        const std::size_t quarter = halfFft_ >> 1;
        workRe_[quarter] = re[quarter];
        workIm_[quarter] = -im[quarter];

        for (std::size_t k = 1; k < quarter; ++k)
        {
            const std::size_t mk = halfFft_ - k;
            const T xkr = re[k];
            const T xki = im[k];
            const T xmkr = re[mk];
            const T xmki = im[mk];

            const T er = T(0.5) * (xkr + xmkr);
            const T ei = T(0.5) * (xki - xmki);
            const T tr = T(0.5) * (xkr - xmkr);
            const T ti = T(0.5) * (xki + xmki);

            const T wr = unpackCos_[k];
            const T wi = unpackSin_[k];
            const T orr = wr * tr + wi * ti;
            const T ori = wr * ti - wi * tr;

            workRe_[k] = er - ori;
            workIm_[k] = ei + orr;
            workRe_[mk] = er + ori;
            workIm_[mk] = orr - ei;
        }

        ComplexInverse(workRe_.data(), workIm_.data());
        for (std::size_t k = 0; k < halfFft_; ++k)
        {
            time[2 * k] = workRe_[k];
            time[2 * k + 1] = workIm_[k];
        }
    }

    std::size_t blockSize_ = 0;
    std::size_t fftSize_ = 0;
    std::size_t halfFft_ = 0;
    std::size_t bins_ = 0;
    std::size_t numPartitions_ = 0;
    std::size_t impulseLength_ = 0;
    std::size_t pos_ = 0;
    std::size_t fdlHead_ = 0;
    std::size_t validPartitions_ = 0;
    bool prevInputValid_ = false;
    bool outBufValid_ = false;

    std::array<T, MaxBlockSize / 2> twCos_ {};
    std::array<T, MaxBlockSize / 2> twSin_ {};
    std::array<T, MaxBlockSize / 2 + 1> unpackCos_ {};
    std::array<T, MaxBlockSize / 2 + 1> unpackSin_ {};
    std::array<std::uint32_t, MaxBlockSize> bitRev_ {};

    std::array<T, MaxBlockSize> prevInput_ {};
    std::array<T, MaxBlockSize> inBuf_ {};
    std::array<T, MaxBlockSize> outBuf_ {};
    std::array<T, kMaxFftSize> timeScratch_ {};
    std::array<T, MaxBlockSize> workRe_ {};
    std::array<T, MaxBlockSize> workIm_ {};
    std::array<T, kMaxBins> accRe_ {};
    std::array<T, kMaxBins> accIm_ {};

    std::array<T, MaxPartitions * kMaxBins> irSpecRe_ {};
    std::array<T, MaxPartitions * kMaxBins> irSpecIm_ {};
    std::array<T, MaxPartitions * kMaxBins> fdlRe_ {};
    std::array<T, MaxPartitions * kMaxBins> fdlIm_ {};
};

} // namespace protocodus::dsp::spectral
