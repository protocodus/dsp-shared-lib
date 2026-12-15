#pragma once

// Four-stage Schroder allpass diffuser with irrational pi-ratio delay times
// for softening early reflections without adding tonal colouration.
//
// Acoustic basis (Ewert et al., 2023):
//   Irrational delay-time ratios (1 : pi : pi^2 : pi^3) minimise coincidences
//   of modal resonances across cascaded allpass stages, turning a sharp early
//   impulse into a smooth, phase-dispersed arrival while preserving flat
//   magnitude response (|H(e^{jw})| == 1) and total impulse energy.
//
// Real-time invariants:
//   - Caller-supplied flat float storage (zero heap allocations).
//   - O(1) audio-thread-safe Reset(): resets per-stage write pointers and
//     validity horizons without zeroing the caller's delay memory, so stale
//     samples are never read back even after Reset() on dirty memory.
//   - Optional Clear(float* memory) for setup-time zero-fill when desired.
//
// Extracted from Maremba's EarlyReflectionScatter.h.

#include "ProtocodusDSP/Math/Builtins.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace protocodus::dsp::reverbs {

class EarlyReflectionScatter
{
public:
    static constexpr int kStages = 4;

    // [reported] Ewert et al. (2023) / Maremba: 4-stage pi-ratio base delays (s).
    // Ratios: 0.45, 0.45*pi (~1.41), 0.45*pi^2 (~4.44), 0.45*pi^3 (~13.95) ms.
    static constexpr std::array<double, kStages> kBaseSeconds{
        0.00045, 0.0014137, 0.0044413, 0.0139529};

    static constexpr double kMaxBaseTotalSeconds = 0.021;    // [estimate] > sum(kBaseSeconds) (~0.02026 s)
    static constexpr double kDefaultMeanDelaySeconds =       // [estimate] derived sum of kBaseSeconds
        kBaseSeconds[0] + kBaseSeconds[1] + kBaseSeconds[2] + kBaseSeconds[3];
    static constexpr double kMaxMeanDelaySeconds = 1.0;      // [estimate] upper budget cap preventing int overflow
    static constexpr float kDefaultGain = 0.55f;             // [estimate] Maremba default allpass diffusion gain
    static constexpr double kMinSampleRate = 1.0;            // [estimate] positive lower bound for delay sizing
    static constexpr double kMaxSampleRate = 1536000.0;      // [estimate] 32x 48 kHz upper bound preventing int overflow
    static constexpr double kMinScale = 0.1;                 // [estimate] matches SetScale lower bound
    static constexpr double kMaxScale = 1000.0;              // [estimate] upper bound preventing float-cast-overflow

    static_assert(kMaxMeanDelaySeconds * kMaxScale * kMaxSampleRate < 2.0e9,
                  "Max stage delay samples must fit within signed 32-bit int");

    // Compute 4 unequal pi-ratio stage delays (1/pi^3 : 1/pi^2 : 1/pi : 1)
    // normalized so their sum equals `meanDelaySeconds`.
    static std::array<double, kStages> Delays(double meanDelaySeconds) noexcept
    {
        constexpr double kPi = 3.14159265358979323846;
        const double budget = (math::IsFinite(meanDelaySeconds) && meanDelaySeconds > 0.0)
            ? math::Min(meanDelaySeconds, kMaxMeanDelaySeconds)
            : kDefaultMeanDelaySeconds;
        std::array<double, kStages> ratios{
            1.0 / (kPi * kPi * kPi),
            1.0 / (kPi * kPi),
            1.0 / kPi,
            1.0};
        double sum = 0.0;
        for (double r : ratios)
            sum += r;
        const double norm = budget / sum;
        for (double& r : ratios)
            r *= norm;
        return ratios;
    }

    // Minimum float buffer size required for Prepare(sampleRate, scale, maxScale).
    static std::size_t RequiredSamples(double sampleRate, double maxScale = 2.0) noexcept
    {
        const double sr = (math::IsFinite(sampleRate) && sampleRate > 0.0)
            ? math::Clamp(sampleRate, kMinSampleRate, kMaxSampleRate)
            : 48000.0;
        const double sc = (math::IsFinite(maxScale) && maxScale > 0.0)
            ? math::Clamp(maxScale, kMinScale, kMaxScale)
            : 1.0;
        std::size_t total = 0;
        for (int i = 0; i < kStages; ++i)
        {
            const int len = math::Max(1, math::RoundToInt(kBaseSeconds[static_cast<std::size_t>(i)] * sc * sr));
            total += static_cast<std::size_t>(len) + 1u;
        }
        return total;
    }

    // Minimum float buffer size required for PrepareForBudget(sampleRate, meanDelaySeconds, gains, maxScale).
    static std::size_t RequiredSamplesForBudget(double sampleRate,
                                                double meanDelaySeconds,
                                                double maxScale = 1.0) noexcept
    {
        const double sr = (math::IsFinite(sampleRate) && sampleRate > 0.0)
            ? math::Clamp(sampleRate, kMinSampleRate, kMaxSampleRate)
            : 48000.0;
        const double sc = (math::IsFinite(maxScale) && maxScale > 0.0)
            ? math::Clamp(maxScale, kMinScale, kMaxScale)
            : 1.0;
        const auto delays = Delays(meanDelaySeconds);
        std::size_t total = 0;
        for (int i = 0; i < kStages; ++i)
        {
            const int len = math::Max(1, math::RoundToInt(delays[static_cast<std::size_t>(i)] * sc * sr));
            total += static_cast<std::size_t>(len) + 1u;
        }
        return total;
    }

    void Prepare(double sampleRate, double scale = 1.0, double maxScale = 2.0) noexcept
    {
        sampleRate_ = (math::IsFinite(sampleRate) && sampleRate > 0.0)
            ? math::Clamp(sampleRate, kMinSampleRate, kMaxSampleRate)
            : 48000.0;
        maxScale_ = (math::IsFinite(maxScale) && maxScale > 0.0)
            ? math::Clamp(maxScale, kMinScale, kMaxScale)
            : 1.0;
        baseSeconds_ = kBaseSeconds;
        gains_.fill(kDefaultGain);

        std::size_t offset = 0;
        for (int i = 0; i < kStages; ++i)
        {
            const std::size_t idx = static_cast<std::size_t>(i);
            const int cap = math::Max(1, math::RoundToInt(baseSeconds_[idx] * maxScale_ * sampleRate_)) + 1;
            offsets_[idx] = offset;
            capacities_[idx] = cap;
            offset += static_cast<std::size_t>(cap);
        }
        totalSamples_ = offset;

        SetScale(scale);
        Reset();
    }

    // Setup overload accepting a per-wall meanDelaySeconds budget and per-stage
    // allpass gains (clamped to [-0.95, 0.95], NaN -> 0; nullptr gains -> kDefaultGain).
    void PrepareForBudget(double sampleRate,
                          double meanDelaySeconds,
                          const std::array<float, kStages>& gains,
                          double maxScale = 1.0) noexcept
    {
        sampleRate_ = (math::IsFinite(sampleRate) && sampleRate > 0.0)
            ? math::Clamp(sampleRate, kMinSampleRate, kMaxSampleRate)
            : 48000.0;
        maxScale_ = (math::IsFinite(maxScale) && maxScale > 0.0)
            ? math::Clamp(maxScale, kMinScale, kMaxScale)
            : 1.0;
        baseSeconds_ = Delays(meanDelaySeconds);
        SetGains(gains);

        std::size_t offset = 0;
        for (int i = 0; i < kStages; ++i)
        {
            const std::size_t idx = static_cast<std::size_t>(i);
            const int cap = math::Max(1, math::RoundToInt(baseSeconds_[idx] * maxScale_ * sampleRate_)) + 1;
            offsets_[idx] = offset;
            capacities_[idx] = cap;
            offset += static_cast<std::size_t>(cap);
        }
        totalSamples_ = offset;

        SetScale(1.0);
        Reset();
    }

    void PrepareForBudget(double sampleRate,
                          double meanDelaySeconds,
                          const float* gains,
                          double maxScale = 1.0) noexcept
    {
        std::array<float, kStages> arr;
        arr.fill(kDefaultGain);
        if (gains != nullptr)
        {
            for (int i = 0; i < kStages; ++i)
                arr[static_cast<std::size_t>(i)] = gains[i];
        }
        PrepareForBudget(sampleRate, meanDelaySeconds, arr, maxScale);
    }

    // Reconfigure sample rate, per-wall delay budget, and/or per-stage gains
    // within capacities already established by Prepare()/PrepareForBudget().
    // Each stage length is clipped to its allocated capacity (`capacities_[i]`)
    // if the new budget/rate exceeds what was prepared, and Reset() is called
    // so stale samples beyond prior lengths are never read. Safe before Prepare()
    // and O(1) audio-thread-safe (resets validity horizons without scanning memory).
    void Configure(double sampleRate, double meanDelaySeconds) noexcept
    {
        sampleRate_ = (math::IsFinite(sampleRate) && sampleRate > 0.0)
            ? math::Clamp(sampleRate, kMinSampleRate, kMaxSampleRate)
            : 48000.0;
        baseSeconds_ = Delays(meanDelaySeconds);
        if (totalSamples_ == 0)
            return;
        for (int i = 0; i < kStages; ++i)
        {
            const std::size_t idx = static_cast<std::size_t>(i);
            const int desired = math::Max(1, math::RoundToInt(baseSeconds_[idx] * sampleRate_));
            lengths_[idx] = math::Min(desired, capacities_[idx]);
        }
        Reset();
    }

    void Configure(double sampleRate,
                   double meanDelaySeconds,
                   const std::array<float, kStages>& gains) noexcept
    {
        SetGains(gains);
        Configure(sampleRate, meanDelaySeconds);
    }

    void Configure(double sampleRate,
                   double meanDelaySeconds,
                   const float* gains) noexcept
    {
        SetGains(gains);
        Configure(sampleRate, meanDelaySeconds);
    }

    void SetGains(const std::array<float, kStages>& gains) noexcept
    {
        for (int i = 0; i < kStages; ++i)
        {
            const std::size_t idx = static_cast<std::size_t>(i);
            const float g = gains[idx];
            gains_[idx] = math::IsFinite(g) ? math::Clamp(g, -0.95f, 0.95f) : 0.0f;
        }
    }

    void SetGains(const float* gains) noexcept
    {
        if (gains == nullptr)
        {
            gains_.fill(kDefaultGain);
            return;
        }
        for (int i = 0; i < kStages; ++i)
        {
            const float g = gains[i];
            gains_[static_cast<std::size_t>(i)] = math::IsFinite(g) ? math::Clamp(g, -0.95f, 0.95f) : 0.0f;
        }
    }

    // Update delay-time scale without reallocating (clamped to [0.1, maxScale_],
    // clipped to capacities_). Whenever any stage length changes, that stage's
    // write pointer and validity horizon (`write_[i]`, `filled_[i]`) are reset
    // to 0 in O(1) so uninitialized slots beyond the previous length are never read.
    void SetScale(double scale) noexcept
    {
        const double hi = math::Max(kMinScale, maxScale_);
        const double sc = math::IsFinite(scale) ? math::Clamp(scale, kMinScale, hi) : math::Min(1.0, hi);
        for (int i = 0; i < kStages; ++i)
        {
            const std::size_t idx = static_cast<std::size_t>(i);
            const int desired = math::Max(1, math::RoundToInt(baseSeconds_[idx] * sc * sampleRate_));
            const int clamped = math::Min(desired, capacities_[idx]);
            if (lengths_[idx] != clamped)
            {
                lengths_[idx] = clamped;
                write_[idx] = 0;
                filled_[idx] = 0;
            }
        }
    }

    // O(1) audio-thread-safe reset: discards prior state without scanning memory.
    void Reset() noexcept
    {
        write_.fill(0);
        filled_.fill(0);
    }

    // Optional setup-time zero-fill of caller storage.
    void Clear(float* memory) noexcept
    {
        Reset();
        if (memory != nullptr && totalSamples_ > 0)
            math::MemSet(memory, 0, totalSamples_ * sizeof(float));
    }

    // Process one sample using the configured per-stage gains (default 0.55).
    float Process(float input, float* memory) noexcept
    {
        return ProcessWithGains(input, memory, gains_);
    }

    // Process one sample with a uniform allpass feedback coefficient `gain` in (-0.95, 0.95).
    float Process(float input, float* memory, float gain) noexcept
    {
        const float g = math::IsFinite(gain) ? math::Clamp(gain, -0.95f, 0.95f) : 0.0f;
        const std::array<float, kStages> uniformGains{g, g, g, g};
        return ProcessWithGains(input, memory, uniformGains);
    }

    // Process one sample with explicit per-stage gains.
    float Process(float input, float* memory, const std::array<float, kStages>& gains) noexcept
    {
        std::array<float, kStages> safeGains{};
        for (int i = 0; i < kStages; ++i)
        {
            const std::size_t idx = static_cast<std::size_t>(i);
            const float g = gains[idx];
            safeGains[idx] = math::IsFinite(g) ? math::Clamp(g, -0.95f, 0.95f) : 0.0f;
        }
        return ProcessWithGains(input, memory, safeGains);
    }

    std::size_t TotalSamples() const noexcept { return totalSamples_; }
    int StageLength(int stage) const noexcept
    {
        return (stage >= 0 && stage < kStages) ? lengths_[static_cast<std::size_t>(stage)] : 0;
    }
    float StageGain(int stage) const noexcept
    {
        return (stage >= 0 && stage < kStages) ? gains_[static_cast<std::size_t>(stage)] : 0.0f;
    }
    double StageDelaySeconds(int stage) const noexcept
    {
        return (stage >= 0 && stage < kStages) ? baseSeconds_[static_cast<std::size_t>(stage)] : 0.0;
    }
    std::int64_t MeanGroupDelaySamples() const noexcept
    {
        std::int64_t n = 0;
        for (int d : lengths_)
            n += static_cast<std::int64_t>(d);
        return n;
    }

private:
    float ProcessWithGains(float input, float* memory, const std::array<float, kStages>& gains) noexcept
    {
        if (memory == nullptr || totalSamples_ == 0)
            return math::IsFinite(input) ? input : 0.0f;

        float x = math::IsFinite(input) ? input : 0.0f;

        for (int i = 0; i < kStages; ++i)
        {
            const std::size_t idx = static_cast<std::size_t>(i);
            const float g = gains[idx];
            const int len = lengths_[idx];
            const int w = write_[idx];
            float* buf = memory + offsets_[idx];

            // Until the ring has wrapped once since Reset(), unread slots act as 0.
            const float delayed = (filled_[idx] >= len) ? buf[w] : 0.0f;
            const float v = math::FlushDenormal(x - g * delayed);
            buf[w] = v;
            x = g * v + delayed;

            const int next = w + 1;
            write_[idx] = (next >= len) ? 0 : next;
            if (filled_[idx] < len)
                ++filled_[idx];
        }
        return x;
    }

    double sampleRate_ = 48000.0;
    double maxScale_ = 2.0;
    std::size_t totalSamples_ = 0;
    std::array<double, kStages> baseSeconds_{kBaseSeconds};
    std::array<float, kStages> gains_{{kDefaultGain, kDefaultGain, kDefaultGain, kDefaultGain}};
    std::array<std::size_t, kStages> offsets_{};
    std::array<int, kStages> capacities_{{1, 1, 1, 1}};
    std::array<int, kStages> lengths_{{1, 1, 1, 1}};
    std::array<int, kStages> write_{};
    std::array<int, kStages> filled_{};
};

static_assert(alignof(EarlyReflectionScatter) <= 8, "EarlyReflectionScatter alignment must stay <= 8 bytes");

} // namespace protocodus::dsp::reverbs
