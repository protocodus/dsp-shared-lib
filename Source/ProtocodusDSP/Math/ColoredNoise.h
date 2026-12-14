#pragma once

// Colored and sparse noise generators for audio synthesis, measurement, and
// decorrelated reverberation excitation:
//
// 1. PinkNoise — Paul Kellet's published music-dsp 1/f (-3 dB/oct) parallel
//    first-order filter banks (poles tuned for 44.1/48 kHz: Accurate 7-pole/7-state
//    +/-0.05 dB over 20 Hz..20 kHz, and Economy 3-pole +/-0.5 dB; at other rates
//    the -3 dB/oct passband scales proportionally with fs), analytically normalized
//    to unit RMS via exact Parseval impulse-response energy, seeded with either
//    SplitMix64 (`Random`) or `XorShift32Noise`.
// 2. BrownNoise — sample-rate-invariant leaky integrator (-6 dB/oct above a
//    configurable DC-bleed pole) normalized to stationary unit RMS across
//    sample rates.
// 3. VelvetNoise — Valimaki, Lehtonen & Takanen (IEEE TASLP, 2013) sparse
//    +/-1 impulse sequence with exact average grid spacing `fs / density` and
//    drift-free fractional remainder accumulation.
//
// Header-only C++17, zero <cmath>/<cstring>/<vector>, alignof <= 8, O(1) Reset().

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Random.h"
#include "ProtocodusDSP/Math/RandomBits.h"

#include <cstddef>
#include <cstdint>

namespace protocodus::dsp::math {

enum class NoisePrng : std::uint8_t
{
    SplitMix64 = 0,
    XorShift32 = 1
};

enum class PinkMode : std::uint8_t
{
    Accurate = 0,
    Economy = 1
};

namespace detail {

// Published Paul Kellet (1999, music-dsp) pink filter coefficients and exact
// analytical Parseval unit-RMS scaling for uniform bipolar (-1, 1) white input
// (variance = 1/3).
// Accurate: sum(h[n]^2) = 9.317924421124090 -> 1 / sqrt(sum / 3) = 0.567415291517802.
// Economy:  sum(h[n]^2) = 8.874526590782342 -> 1 / sqrt(sum / 3) = 0.581417406890453.
constexpr double kPinkAccurateInvRmsBipolar = 0.567415291517802; // reported (Kellet 1999) + exact Parseval
constexpr double kPinkEconomyInvRmsBipolar = 0.581417406890453;  // reported (Kellet 1999) + exact Parseval

} // namespace detail

class PinkNoise
{
public:
    explicit PinkNoise(std::uint64_t seed = 1u, PinkMode mode = PinkMode::Accurate,
                       NoisePrng prng = NoisePrng::SplitMix64) noexcept
        : seed_(seed), mode_(mode), prng_(prng)
    {
        Reset();
    }

    void Prepare(double sampleRate) noexcept
    {
        if (IsFinite(sampleRate) && sampleRate > 0.0)
            sampleRate_ = sampleRate;
        Reset();
    }

    void SetMode(PinkMode mode) noexcept
    {
        mode_ = mode;
    }

    void Seed(std::uint64_t seed) noexcept
    {
        seed_ = seed;
        prng_ = NoisePrng::SplitMix64;
        Reset();
    }

    void SeedXorShift32(std::uint32_t seed) noexcept
    {
        seed_ = static_cast<std::uint64_t>(seed ? seed : 1u);
        prng_ = NoisePrng::XorShift32;
        Reset();
    }

    void SetPrng(NoisePrng prng) noexcept
    {
        prng_ = prng;
        Reset();
    }

    // O(1) audio-thread-safe reset: zeros filter states and rewinds PRNG to seed.
    void Reset() noexcept
    {
        b0_ = 0.0;
        b1_ = 0.0;
        b2_ = 0.0;
        b3_ = 0.0;
        b4_ = 0.0;
        b5_ = 0.0;
        b6_ = 0.0;
        random_ = Random(seed_);
        xorshift_.Seed(static_cast<std::uint32_t>(seed_ & 0xffffffffu));
    }

    // Filter an external uniform bipolar (-1, 1) white sample into unit-RMS pink noise.
    [[nodiscard]] double Process(double white) noexcept
    {
        const double w = IsFinite(white) ? white : 0.0;
        if (mode_ == PinkMode::Economy)
        {
            b0_ = FlushDenormal(0.99765 * b0_ + w * 0.0990460);
            b1_ = FlushDenormal(0.96300 * b1_ + w * 0.2965164);
            b2_ = FlushDenormal(0.57000 * b2_ + w * 1.0526913);
            const double raw = b0_ + b1_ + b2_ + w * 0.1848;
            return raw * detail::kPinkEconomyInvRmsBipolar;
        }
        b0_ = FlushDenormal(0.99886 * b0_ + w * 0.0555179);
        b1_ = FlushDenormal(0.99332 * b1_ + w * 0.0750759);
        b2_ = FlushDenormal(0.96900 * b2_ + w * 0.1538520);
        b3_ = FlushDenormal(0.86650 * b3_ + w * 0.3104856);
        b4_ = FlushDenormal(0.55000 * b4_ + w * 0.5329522);
        b5_ = FlushDenormal(-0.7616 * b5_ - w * 0.0168980);
        const double raw = b0_ + b1_ + b2_ + b3_ + b4_ + b5_ + b6_ + w * 0.5362;
        b6_ = w * 0.115926;
        return raw * detail::kPinkAccurateInvRmsBipolar;
    }

    [[nodiscard]] double Next() noexcept
    {
        const double w = (prng_ == NoisePrng::XorShift32) ? xorshift_.Bipolar() : random_.Bipolar();
        return Process(w);
    }

    template <typename T>
    void ProcessBlock(T* output, std::size_t numSamples) noexcept
    {
        if (output == nullptr)
            return;
        for (std::size_t i = 0; i < numSamples; ++i)
            output[i] = static_cast<T>(Next());
    }

    [[nodiscard]] PinkMode Mode() const noexcept { return mode_; }
    [[nodiscard]] NoisePrng Prng() const noexcept { return prng_; }
    [[nodiscard]] double SampleRate() const noexcept { return sampleRate_; }

private:
    double b0_ = 0.0;
    double b1_ = 0.0;
    double b2_ = 0.0;
    double b3_ = 0.0;
    double b4_ = 0.0;
    double b5_ = 0.0;
    double b6_ = 0.0;
    double sampleRate_ = 48000.0;
    std::uint64_t seed_ = 1u;
    Random random_{1u};
    XorShift32Noise xorshift_{1u};
    PinkMode mode_ = PinkMode::Accurate;
    NoisePrng prng_ = NoisePrng::SplitMix64;
};

static_assert(alignof(PinkNoise) <= 8, "PinkNoise must obey Rack 8-byte alignment limit");

class BrownNoise
{
public:
    explicit BrownNoise(std::uint64_t seed = 1u, double dcBleedHz = 10.0,
                        NoisePrng prng = NoisePrng::SplitMix64) noexcept
        : dcBleedHz_(IsFinite(dcBleedHz) && dcBleedHz > 0.0 ? dcBleedHz : 10.0),
          seed_(seed),
          prng_(prng)
    {
        UpdateCoefficients();
        Reset();
    }

    void Prepare(double sampleRate) noexcept
    {
        if (IsFinite(sampleRate) && sampleRate > 0.0)
            sampleRate_ = sampleRate;
        UpdateCoefficients();
        Reset();
    }

    // Configure DC-bleed corner frequency (Hz). Clamped only to physical
    // stability bounds (> 0, < 0.45 * fs); safe to call before Prepare().
    void SetDcBleedHz(double hz) noexcept
    {
        if (IsFinite(hz) && hz > 0.0)
            dcBleedHz_ = hz;
        UpdateCoefficients();
    }

    void Seed(std::uint64_t seed) noexcept
    {
        seed_ = seed;
        prng_ = NoisePrng::SplitMix64;
        Reset();
    }

    void SeedXorShift32(std::uint32_t seed) noexcept
    {
        seed_ = static_cast<std::uint64_t>(seed ? seed : 1u);
        prng_ = NoisePrng::XorShift32;
        Reset();
    }

    void SetPrng(NoisePrng prng) noexcept
    {
        prng_ = prng;
        Reset();
    }

    // O(1) audio-thread-safe reset.
    void Reset() noexcept
    {
        state_ = 0.0;
        random_ = Random(seed_);
        xorshift_.Seed(static_cast<std::uint32_t>(seed_ & 0xffffffffu));
    }

    // Filter an external uniform bipolar (-1, 1) white sample into unit-RMS brown noise.
    [[nodiscard]] double Process(double white) noexcept
    {
        const double w = IsFinite(white) ? white : 0.0;
        state_ = FlushDenormal(pole_ * state_ + gain_ * w);
        return state_;
    }

    [[nodiscard]] double Next() noexcept
    {
        const double w = (prng_ == NoisePrng::XorShift32) ? xorshift_.Bipolar() : random_.Bipolar();
        return Process(w);
    }

    template <typename T>
    void ProcessBlock(T* output, std::size_t numSamples) noexcept
    {
        if (output == nullptr)
            return;
        for (std::size_t i = 0; i < numSamples; ++i)
            output[i] = static_cast<T>(Next());
    }

    [[nodiscard]] double Pole() const noexcept { return pole_; }
    [[nodiscard]] double Gain() const noexcept { return gain_; }
    [[nodiscard]] double DcBleedHz() const noexcept { return dcBleedHz_; }
    [[nodiscard]] double SampleRate() const noexcept { return sampleRate_; }

private:
    void UpdateCoefficients() noexcept
    {
        if (!(sampleRate_ > 0.0) || !IsFinite(sampleRate_))
            return;
        const double maxFc = 0.45 * sampleRate_;
        const double fc = Min(dcBleedHz_, maxFc);
        // Discrete leaky pole a = exp(-2*pi*fc/fs) < 1; stationary variance
        // for uniform bipolar (-1, 1) input (var = 1/3) is g^2 / (3*(1 - a^2)).
        // Using -Expm1(-2*x) avoids catastrophic cancellation in 1 - a^2 for small fc/fs.
        const double w = kTwoPi * fc / sampleRate_;
        pole_ = Exp(-w);
        const double oneMinusPoleSq = Max(-Expm1(-2.0 * w), 0.0);
        gain_ = Sqrt(3.0 * oneMinusPoleSq);
    }

    double sampleRate_ = 48000.0;
    double dcBleedHz_ = 10.0;
    double pole_ = 0.998691855;
    double gain_ = 0.088573;
    double state_ = 0.0;
    std::uint64_t seed_ = 1u;
    Random random_{1u};
    XorShift32Noise xorshift_{1u};
    NoisePrng prng_ = NoisePrng::SplitMix64;
};

static_assert(alignof(BrownNoise) <= 8, "BrownNoise must obey Rack 8-byte alignment limit");

// Sparse +/-1 velvet noise sequence (Valimaki, Lehtonen & Takanen, IEEE TASLP
// 2013, Original Velvet Noise). Each grid cell of average length T_d = fs / density
// contains exactly one randomly positioned +1 or -1 impulse; fractional remainder
// accumulation preserves exact long-term impulse density without phase drift.
class VelvetNoise
{
public:
    explicit VelvetNoise(std::uint64_t seed = 1u, double densityHz = 2000.0,
                         NoisePrng prng = NoisePrng::SplitMix64) noexcept
        : densityHz_(IsFinite(densityHz) && densityHz > 0.0 ? densityHz : 2000.0),
          seed_(seed),
          prng_(prng)
    {
        UpdateGrid();
        Reset();
    }

    void Prepare(double sampleRate) noexcept
    {
        if (IsFinite(sampleRate) && sampleRate > 0.0)
            sampleRate_ = sampleRate;
        UpdateGrid();
        Reset();
    }

    // Set target impulse density (impulses per second). Clamped to [1e-3, fs]
    // so grid spacing T_d = fs / density lies in [1, 1e9] samples. Safe before Prepare().
    void SetDensity(double impulsesPerSecond) noexcept
    {
        if (IsFinite(impulsesPerSecond) && impulsesPerSecond > 0.0)
            densityHz_ = impulsesPerSecond;
        UpdateGrid();
    }

    void Seed(std::uint64_t seed) noexcept
    {
        seed_ = seed;
        prng_ = NoisePrng::SplitMix64;
        Reset();
    }

    void SeedXorShift32(std::uint32_t seed) noexcept
    {
        seed_ = static_cast<std::uint64_t>(seed ? seed : 1u);
        prng_ = NoisePrng::XorShift32;
        Reset();
    }

    void SetPrng(NoisePrng prng) noexcept
    {
        prng_ = prng;
        Reset();
    }

    // O(1) audio-thread-safe reset.
    void Reset() noexcept
    {
        gridRemainder_ = 0.0;
        cellPos_ = 0;
        cellLength_ = 1;
        pulseOffset_ = 0;
        pulseSign_ = 1.0;
        random_ = Random(seed_);
        xorshift_.Seed(static_cast<std::uint32_t>(seed_ & 0xffffffffu));
        StartNextCell();
    }

    [[nodiscard]] double Next() noexcept
    {
        const double out = (cellPos_ == pulseOffset_) ? pulseSign_ : 0.0;
        ++cellPos_;
        if (cellPos_ >= cellLength_)
            StartNextCell();
        return out;
    }

    template <typename T>
    void ProcessBlock(T* output, std::size_t numSamples) noexcept
    {
        if (output == nullptr)
            return;
        for (std::size_t i = 0; i < numSamples; ++i)
            output[i] = static_cast<T>(Next());
    }

    [[nodiscard]] double GridSize() const noexcept { return gridSize_; }
    [[nodiscard]] double Density() const noexcept { return effectiveDensity_; }
    [[nodiscard]] double RmsGain() const noexcept { return Sqrt(gridSize_); }
    [[nodiscard]] double SampleRate() const noexcept { return sampleRate_; }

private:
    void UpdateGrid() noexcept
    {
        if (!(sampleRate_ > 0.0) || !IsFinite(sampleRate_))
            return;
        const double minDensity = Max(1.0e-3, sampleRate_ * 1.0e-9);
        effectiveDensity_ = Clamp(densityHz_, minDensity, sampleRate_);
        gridSize_ = sampleRate_ / effectiveDensity_;
        if (!(gridSize_ >= 1.0))
            gridSize_ = 1.0;
    }

    void StartNextCell() noexcept
    {
        const double total = gridSize_ + gridRemainder_;
        int length = static_cast<int>(total);
        if (length < 1)
            length = 1;
        gridRemainder_ = total - static_cast<double>(length);
        if (gridRemainder_ < 0.0)
            gridRemainder_ = 0.0;
        cellLength_ = length;
        cellPos_ = 0;

        double u = 0.0;
        std::uint32_t signBit = 0u;
        if (prng_ == NoisePrng::XorShift32)
        {
            u = xorshift_.Unit();
            signBit = xorshift_.Next() & 1u;
        }
        else
        {
            u = random_.Uniform();
            signBit = static_cast<std::uint32_t>(random_.Next() & 1ull);
        }
        int offset = static_cast<int>(u * static_cast<double>(cellLength_));
        if (offset < 0)
            offset = 0;
        if (offset >= cellLength_)
            offset = cellLength_ - 1;
        pulseOffset_ = offset;
        pulseSign_ = signBit ? 1.0 : -1.0;
    }

    double sampleRate_ = 48000.0;
    double densityHz_ = 2000.0;
    double effectiveDensity_ = 2000.0;
    double gridSize_ = 24.0;
    double gridRemainder_ = 0.0;
    double pulseSign_ = 1.0;
    std::uint64_t seed_ = 1u;
    Random random_{1u};
    XorShift32Noise xorshift_{1u};
    int cellLength_ = 24;
    int cellPos_ = 0;
    int pulseOffset_ = 0;
    NoisePrng prng_ = NoisePrng::SplitMix64;
};

static_assert(alignof(VelvetNoise) <= 8, "VelvetNoise must obey Rack 8-byte alignment limit");

} // namespace protocodus::dsp::math
