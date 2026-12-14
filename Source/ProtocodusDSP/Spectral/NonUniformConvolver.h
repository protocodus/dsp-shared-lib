#pragma once

// Gardner (1995) multi-tier non-uniform partitioned overlap-save convolver
// providing ZERO-ADDED-LATENCY convolution of long impulse responses with
// geometric block tiers (Direct Head B, Tier 0 = B, Tier 1 = 4B, Tier 2 = 16B).
//
// Reference:
//   - W. G. Gardner, "Efficient Convolution without Input-Output Delay",
//     Journal of the Audio Engineering Society (JAES), Vol. 43, No. 3,
//     March 1995, pp. 127-136.
//
// Partition Schedule (B = BaseBlock, power of two >= 8):
//   - Head (direct time-domain FIR): IR samples [0, B) -> zero latency
//   - Tier 0 (3 uniform partitions of size B,   FFT = 2B):  IR [B, 4B)
//   - Tier 1 (3 uniform partitions of size 4B,  FFT = 8B):  IR [4B, 16B)
//   - Tier 2 (P2 uniform partitions of size 16B, FFT = 32B): IR [16B, MaxIrLength)
//
// Each FFT tier starts at IR offset D_t == B_t, so its output for block m
// depends only on already-received inputs x[0 .. m*B_t - 1] and is ready before
// sample m*B_t begins, yielding exact `LatencySamples() == 0`.
//
// Zero audio-thread allocations, O(1) lazy `Reset()` via horizon/validity
// counters (bit-exact to a freshly prepared instance), NaN/Inf input and IR
// sanitization, exact finite-tail `IsSilent()` re-entry, zero banned headers,
// `alignof <= 8`.
//
// NOTE: Large `MaxIrLength` instances embed FFT tables and frequency delay
// lines (FDLs) inline — heap-allocate (`std::make_unique`) at setup time.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Spectral/Fft.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace protocodus::dsp::spectral {

namespace detail {

// Single uniform overlap-save FFT tier of fixed block size `BlockSize` and
// capacity `MaxPartitions` partitions, with O(1) lazy `Reset()`.
// Covers IR slice [StartOffset, StartOffset + MaxPartitions * BlockSize) where
// StartOffset == BlockSize (causally zero-latency).
template <typename T, std::size_t BlockSize, std::size_t MaxPartitions>
class OverlapSaveTier
{
    static_assert(BlockSize >= 8 && (BlockSize & (BlockSize - 1)) == 0,
                  "Tier BlockSize must be a power of two >= 8");
    static_assert(MaxPartitions >= 1, "Tier MaxPartitions must be >= 1");

public:
    static constexpr std::size_t kBlockSize = BlockSize;
    static constexpr std::size_t kFftSize = 2 * BlockSize;
    static constexpr std::size_t kBins = BlockSize + 1;
    static constexpr std::size_t kMaxPartitions = MaxPartitions;

    OverlapSaveTier() noexcept { fft_.Prepare(); }

    void Prepare() noexcept
    {
        fft_.Prepare();
        Reset();
    }

    // Load IR segment `irSlice[0..length-1]` (already offset to this tier's
    // start sample). Non-finite taps are sanitized to 0.
    void LoadSlice(const T* irSlice, std::size_t length) noexcept
    {
        if (irSlice == nullptr || length == 0)
        {
            numPartitions_ = 0;
            Reset();
            return;
        }

        const std::size_t maxSamples = BlockSize * MaxPartitions;
        const std::size_t clamped = math::Min(length, maxSamples);
        numPartitions_ = (clamped + BlockSize - 1) / BlockSize;

        for (std::size_t p = 0; p < numPartitions_; ++p)
        {
            timeScratch_.fill(T(0));
            const std::size_t base = p * BlockSize;
            const std::size_t avail = clamped > base ? math::Min(BlockSize, clamped - base) : 0;
            for (std::size_t i = 0; i < avail; ++i)
            {
                const T tap = irSlice[base + i];
                timeScratch_[i] = math::IsFinite(tap) ? tap : T(0);
            }
            T* hRe = irSpecRe_.data() + p * kBins;
            T* hIm = irSpecIm_.data() + p * kBins;
            fft_.Forward(timeScratch_.data(), hRe, hIm);
        }
        Reset();
    }

    // Strictly O(1) lazy reset — no buffer fills or loops.
    void Reset() noexcept
    {
        pos_ = 0;
        fdlHead_ = 0;
        fdlValid_ = 0;
        hasPrevIn_ = false;
        hasValidOut_ = false;
    }

    // Setup-time physical zeroing.
    void Clear() noexcept
    {
        Reset();
        prevIn_.fill(T(0));
        inBuf_.fill(T(0));
        outBuf_.fill(T(0));
        fdlRe_.fill(T(0));
        fdlIm_.fill(T(0));
    }

    bool IsActive() const noexcept { return numPartitions_ > 0; }
    std::size_t PartitionCount() const noexcept { return numPartitions_; }

    // Advance one sample (caller supplies already-sanitized input `x`).
    // Returns this tier's exact causal contribution for the current sample.
    T ProcessSample(T x) noexcept
    {
        const T out = hasValidOut_ ? outBuf_[pos_] : T(0);
        inBuf_[pos_] = x;
        if (++pos_ == BlockSize)
        {
            ExecuteBlock();
            pos_ = 0;
        }
        return out;
    }

private:
    void ExecuteBlock() noexcept
    {
        // Build 2*BlockSize overlap-save input: [prevIn (or 0 on first block), inBuf].
        if (hasPrevIn_)
        {
            for (std::size_t i = 0; i < BlockSize; ++i)
            {
                timeScratch_[i] = prevIn_[i];
                const T cur = inBuf_[i];
                timeScratch_[BlockSize + i] = cur;
                prevIn_[i] = cur;
            }
        }
        else
        {
            for (std::size_t i = 0; i < BlockSize; ++i)
            {
                timeScratch_[i] = T(0);
                const T cur = inBuf_[i];
                timeScratch_[BlockSize + i] = cur;
                prevIn_[i] = cur;
            }
            hasPrevIn_ = true;
        }

        // Transform new input block into FDL head slot.
        T* headRe = fdlRe_.data() + fdlHead_ * kBins;
        T* headIm = fdlIm_.data() + fdlHead_ * kBins;
        fft_.Forward(timeScratch_.data(), headRe, headIm);

        if (fdlValid_ < numPartitions_)
            ++fdlValid_;

        for (std::size_t k = 0; k < kBins; ++k)
        {
            accRe_[k] = T(0);
            accIm_[k] = T(0);
        }

        // Accumulate only valid FDL partitions (O(1) Reset guarantees stale slots are never read).
        std::size_t fdlIdx = fdlHead_;
        for (std::size_t p = 0; p < fdlValid_; ++p)
        {
            const T* xRe = fdlRe_.data() + fdlIdx * kBins;
            const T* xIm = fdlIm_.data() + fdlIdx * kBins;
            const T* hRe = irSpecRe_.data() + p * kBins;
            const T* hIm = irSpecIm_.data() + p * kBins;
            for (std::size_t k = 0; k < kBins; ++k)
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

        fft_.Inverse(accRe_.data(), accIm_.data(), timeScratch_.data());
        for (std::size_t i = 0; i < BlockSize; ++i)
            outBuf_[i] = timeScratch_[BlockSize + i];

        hasValidOut_ = true;
        if (++fdlHead_ >= numPartitions_)
            fdlHead_ = 0;
    }

    RealFft<T, kFftSize> fft_ {};
    std::size_t numPartitions_ = 0;
    std::size_t pos_ = 0;
    std::size_t fdlHead_ = 0;
    std::size_t fdlValid_ = 0;
    bool hasPrevIn_ = false;
    bool hasValidOut_ = false;

    std::array<T, BlockSize> prevIn_ {};
    std::array<T, BlockSize> inBuf_ {};
    std::array<T, BlockSize> outBuf_ {};
    std::array<T, kFftSize> timeScratch_ {};
    std::array<T, kBins> accRe_ {};
    std::array<T, kBins> accIm_ {};

    std::array<T, MaxPartitions * kBins> irSpecRe_ {};
    std::array<T, MaxPartitions * kBins> irSpecIm_ {};
    std::array<T, MaxPartitions * kBins> fdlRe_ {};
    std::array<T, MaxPartitions * kBins> fdlIm_ {};
};

constexpr std::size_t ComputeTier2Partitions(std::size_t baseBlock, std::size_t maxIrLength) noexcept
{
    const std::size_t tier2Offset = 16 * baseBlock;
    if (maxIrLength <= tier2Offset)
        return 1;
    const std::size_t rem = maxIrLength - tier2Offset;
    const std::size_t b2 = 16 * baseBlock;
    return (rem + b2 - 1) / b2;
}

} // namespace detail

template <typename T, std::size_t BaseBlock = 64, std::size_t MaxIrLength = 4096>
class NonUniformConvolver
{
    static_assert(BaseBlock >= 8 && (BaseBlock & (BaseBlock - 1)) == 0,
                  "BaseBlock must be a power of two >= 8");
    static_assert(MaxIrLength >= 1, "MaxIrLength must be >= 1");

public:
    static constexpr std::size_t kBaseBlock = BaseBlock;
    static constexpr std::size_t kTier0Block = BaseBlock;
    static constexpr std::size_t kTier1Block = 4 * BaseBlock;
    static constexpr std::size_t kTier2Block = 16 * BaseBlock;
    static constexpr std::size_t kTier0Offset = BaseBlock;
    static constexpr std::size_t kTier1Offset = 4 * BaseBlock;
    static constexpr std::size_t kTier2Offset = 16 * BaseBlock;
    static constexpr std::size_t kTier0MaxPartitions = 3;
    static constexpr std::size_t kTier1MaxPartitions = 3;
    static constexpr std::size_t kTier2MaxPartitions = detail::ComputeTier2Partitions(BaseBlock, MaxIrLength);
    static constexpr std::size_t kMaxIrLength = MaxIrLength;
    static constexpr double kSilenceThreshold = 1.0e-12; // [estimate] finite-tail input silence floor

    NonUniformConvolver() noexcept { Prepare(); }

    // Prepare internal FFT twiddle tables and reset streaming state in O(1).
    // Preserves any impulse response already loaded before Prepare().
    void Prepare() noexcept
    {
        tier0_.Prepare();
        tier1_.Prepare();
        tier2_.Prepare();
        Reset();
    }

    // Load a real impulse response `ir[0..length-1]` (clamped to `MaxIrLength`).
    // Setup-time only. Non-finite taps are sanitized to 0. Calls O(1) `Reset()`.
    bool SetImpulseResponse(const T* ir, std::size_t length) noexcept
    {
        if (ir == nullptr || length == 0)
        {
            impulseLength_ = 0;
            headLen_ = 0;
            silenceHorizon_ = 0;
            tier0_.LoadSlice(nullptr, 0);
            tier1_.LoadSlice(nullptr, 0);
            tier2_.LoadSlice(nullptr, 0);
            Reset();
            return true;
        }

        impulseLength_ = math::Min(length, MaxIrLength);
        headLen_ = math::Min(impulseLength_, BaseBlock);
        for (std::size_t i = 0; i < headLen_; ++i)
        {
            const T tap = ir[i];
            headIr_[i] = math::IsFinite(tap) ? tap : T(0);
        }

        // Tier 0: [B, 4B)
        if (impulseLength_ > kTier0Offset)
        {
            const std::size_t sliceLen = math::Min(impulseLength_ - kTier0Offset,
                                                   kTier0MaxPartitions * kTier0Block);
            tier0_.LoadSlice(ir + kTier0Offset, sliceLen);
        }
        else
        {
            tier0_.LoadSlice(nullptr, 0);
        }

        // Tier 1: [4B, 16B)
        if (impulseLength_ > kTier1Offset)
        {
            const std::size_t sliceLen = math::Min(impulseLength_ - kTier1Offset,
                                                   kTier1MaxPartitions * kTier1Block);
            tier1_.LoadSlice(ir + kTier1Offset, sliceLen);
        }
        else
        {
            tier1_.LoadSlice(nullptr, 0);
        }

        // Tier 2: [16B, MaxIrLength)
        if (impulseLength_ > kTier2Offset)
        {
            const std::size_t sliceLen = impulseLength_ - kTier2Offset;
            tier2_.LoadSlice(ir + kTier2Offset, sliceLen);
        }
        else
        {
            tier2_.LoadSlice(nullptr, 0);
        }

        // Worst-case FDL + overlap-save drain across all active FFT tiers:
        // an impulse entering tier t at pos=0 stays in prevIn for 1 block,
        // enters the FDL of P_t blocks, and drains outBuf 1 block later -> (P_t + 2) * B_t.
        std::size_t drain = impulseLength_;
        if (tier0_.IsActive())
            drain = math::Max(drain, (tier0_.PartitionCount() + 2) * kTier0Block);
        if (tier1_.IsActive())
            drain = math::Max(drain, (tier1_.PartitionCount() + 2) * kTier1Block);
        if (tier2_.IsActive())
            drain = math::Max(drain, (tier2_.PartitionCount() + 2) * kTier2Block);
        silenceHorizon_ = drain;

        Reset();
        return true;
    }

    // Strictly O(1) audio-thread-safe reset (bit-exact to a freshly prepared
    // convolver via horizon counters; zero buffer loops).
    void Reset() noexcept
    {
        headWr_ = 0;
        headFilled_ = 0;
        silenceRun_ = silenceHorizon_;
        tier0_.Reset();
        tier1_.Reset();
        tier2_.Reset();
    }

    // Setup-time physical zeroing of all delay and FDL memory.
    void Clear() noexcept
    {
        Reset();
        headHist_.fill(T(0));
        tier0_.Clear();
        tier1_.Clear();
        tier2_.Clear();
    }

    // Zero-added-latency sample processing. Non-finite inputs are sanitized to 0.
    T ProcessSample(T input) noexcept
    {
        if (impulseLength_ == 0)
            return T(0);

        const T x = math::IsFinite(input) ? input : T(0);
        if (math::Abs(static_cast<double>(x)) > kSilenceThreshold)
            silenceRun_ = 0;
        else if (silenceRun_ < silenceHorizon_)
            ++silenceRun_;

        // Direct FIR head [0, headLen_) with lazy horizon tracking.
        constexpr std::size_t kMask = BaseBlock - 1;
        headHist_[headWr_] = x;
        if (headFilled_ < BaseBlock)
            ++headFilled_;

        const std::size_t taps = math::Min(headLen_, headFilled_);
        T sum = T(0);
        for (std::size_t k = 0; k < taps; ++k)
            sum += headIr_[k] * headHist_[(headWr_ - k) & kMask];
        headWr_ = (headWr_ + 1) & kMask;

        // Add causal zero-latency FFT tier outputs.
        if (tier0_.IsActive())
            sum += tier0_.ProcessSample(x);
        if (tier1_.IsActive())
            sum += tier1_.ProcessSample(x);
        if (tier2_.IsActive())
            sum += tier2_.ProcessSample(x);

        return sum;
    }

    // Arbitrary-length block processing, bit-identical to `ProcessSample()`.
    // Aliasing `input == output` is safe.
    void ProcessBlock(const T* input, T* output, std::size_t numSamples) noexcept
    {
        if (output == nullptr || numSamples == 0)
            return;
        if (impulseLength_ == 0 || input == nullptr)
        {
            for (std::size_t i = 0; i < numSamples; ++i)
                output[i] = T(0);
            return;
        }
        for (std::size_t i = 0; i < numSamples; ++i)
            output[i] = ProcessSample(input[i]);
    }

    bool IsSilent() const noexcept { return impulseLength_ == 0 || silenceRun_ >= silenceHorizon_; }
    std::size_t SilenceHorizonSamples() const noexcept { return silenceHorizon_; }
    std::size_t ImpulseLength() const noexcept { return impulseLength_; }
    std::size_t Tier0Partitions() const noexcept { return tier0_.PartitionCount(); }
    std::size_t Tier1Partitions() const noexcept { return tier1_.PartitionCount(); }
    std::size_t Tier2Partitions() const noexcept { return tier2_.PartitionCount(); }
    static constexpr std::size_t LatencySamples() noexcept { return 0; }

private:
    std::size_t impulseLength_ = 0;
    std::size_t headLen_ = 0;
    std::size_t headWr_ = 0;
    std::size_t headFilled_ = 0;
    std::size_t silenceHorizon_ = 0;
    std::size_t silenceRun_ = 0;

    std::array<T, BaseBlock> headIr_ {};
    std::array<T, BaseBlock> headHist_ {};

    detail::OverlapSaveTier<T, kTier0Block, kTier0MaxPartitions> tier0_ {};
    detail::OverlapSaveTier<T, kTier1Block, kTier1MaxPartitions> tier1_ {};
    detail::OverlapSaveTier<T, kTier2Block, kTier2MaxPartitions> tier2_ {};
};

static_assert(alignof(NonUniformConvolver<double, 16, 512>) <= 8,
              "NonUniformConvolver alignment must stay <= 8 bytes for Rack heap");
static_assert(alignof(NonUniformConvolver<float, 16, 512>) <= 8,
              "NonUniformConvolver alignment must stay <= 8 bytes for Rack heap");

} // namespace protocodus::dsp::spectral
