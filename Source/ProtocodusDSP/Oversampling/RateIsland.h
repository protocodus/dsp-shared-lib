#pragma once

// Mirrored-ring polyphase Kaiser-windowed sinc local rate island + synchronized
// control-context delay ring for hosting stateful nonlinear circuits at a local
// 1x/2x/4x oversampled rate with exact integer parent-rate latency.
//
// Prototype design:
// - DelaySamples * M + 1 taps (default DelaySamples = 48, M in {1, 2, 4}),
//   cutoff Fs / 2, default Kaiser beta = 7.85726 (~80 dB stopband convention).
// - Roundtrip delay is exactly DelaySamples parent samples: DelaySamples / 2
//   from polyphase interpolation and DelaySamples / 2 from symmetric decimation.
// - At 44.1 kHz (M = 4), combined small-signal passband loss stays below 0.04 dB
//   through 20 kHz (< 0.01 dB at 48 kHz).
// - Every phase is DC-normalized; phase 0 passes the delayed input sample
//   unchanged; symmetric decimation skips analytic zeros via precomputed Pair
//   tables and accumulates in four interleaved lanes with mirrored rings (zero
//   per-tap wrap masks).
//
// ContextRing / ContextualRateIsland synchronize control timestamps to the
// exact interpolation midpoint (DelaySamples / 2 parent samples behind write),
// giving each local substep phase its exact [begin, end] sub-interval chronology
// (phase 0 completes the delayed frame [1 - 1/M, 1]; phases 1..M-1 span the
// next interval [phase-1, phase] / M).
//
// Extracted from virtual-instrument-youknow
// (YouKnowVoiceVcaAntialias.h, YouKnowVoiceRateIsland.h, YouKnowChorusRateIsland.h).

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace protocodus::dsp::oversampling {

namespace detail {

constexpr int NextPowerOfTwoAtLeast(int n) noexcept
{
    int p = 1;
    while (p < n)
        p <<= 1;
    return p;
}

} // namespace detail

template <int DelaySamples = 48, int MaxFactor = 4>
struct RateIslandKernel
{
    static_assert(DelaySamples >= 8 && (DelaySamples % 4) == 0,
                  "DelaySamples must be a multiple of 4 >= 8");
    static_assert(MaxFactor == 2 || MaxFactor == 4,
                  "MaxFactor must be 2 or 4");

    static constexpr int kDelaySamples = DelaySamples;
    static constexpr int kHalfDelay = DelaySamples / 2;
    static constexpr int kMaxFactor = MaxFactor;
    static constexpr int kMaxTaps = DelaySamples * MaxFactor + 1;
    // [estimate] Kaiser beta = 7.85726 gives ~80 dB stopband attenuation on
    // 48*M+1 taps while keeping combined passband droop < 0.04 dB at 20 kHz / 44.1 kHz.
    static constexpr double kDefaultBeta = 7.85726;

    // Precomputed non-zero symmetric decimation tap pair (opposite = taps - 1 - tap).
    struct Pair
    {
        double weight = 0.0;
        int tap = 0;
        int opposite = 0;
    };

    int factor = 1;
    int taps = 1;
    int pairCount = 0;
    std::array<std::array<double, static_cast<std::size_t>(DelaySamples + 1)>,
               static_cast<std::size_t>(MaxFactor)> interpolation {};
    std::array<double, static_cast<std::size_t>(kMaxTaps)> decimation {};
    std::array<Pair, static_cast<std::size_t>(kMaxTaps / 2)> pairs {};

    // Standard local oversampling factor schedule: 4x below 88.2 kHz, 2x below
    // 176.4 kHz, 1x at >= 176.4 kHz (capped to MaxFactor; optional `halved`
    // keeps >= 88.2 kHz local grid at lower CPU cost).
    static int FactorForRate(double sampleRate, bool halved = false) noexcept
    {
        int full = sampleRate < 88200.0 ? 4 : (sampleRate < 176400.0 ? 2 : 1);
        if (full > MaxFactor)
            full = MaxFactor;
        return (halved && full > 1) ? (full / 2) : full;
    }

    static RateIslandKernel Prepare(double sampleRate, bool halved = false, double beta = kDefaultBeta) noexcept
    {
        return PrepareFactor(FactorForRate(sampleRate, halved), beta);
    }

    static RateIslandKernel PrepareFactor(int requestedFactor, double beta = kDefaultBeta) noexcept
    {
        RateIslandKernel k {};
        k.factor = (requestedFactor >= 4 && MaxFactor >= 4) ? 4
                 : (requestedFactor >= 2 ? 2 : 1);
        if (k.factor == 1)
            return k;

        k.taps = DelaySamples * k.factor + 1;
        const int centre = (k.taps - 1) / 2;
        const double safeBeta = math::IsFinite(beta) ? math::Clamp(beta, 0.0, 700.0) : kDefaultBeta;
        const double denominator = math::BesselI0(safeBeta);

        std::array<double, static_cast<std::size_t>(kMaxTaps)> h {};
        for (int tap = 0; tap <= centre; ++tap)
        {
            const int offset = tap - centre;
            const double x = math::kPi * static_cast<double>(offset) / static_cast<double>(k.factor);
            const double ideal = (offset == 0) ? 1.0
                               : ((offset % k.factor == 0) ? 0.0 : math::Sin(x) / x);
            const double t = static_cast<double>(offset) / static_cast<double>(centre);
            const double window = math::BesselI0(safeBeta * math::Sqrt(math::Max(0.0, 1.0 - t * t))) / denominator;
            const double val = ideal * window;
            h[static_cast<std::size_t>(tap)] = val;
            h[static_cast<std::size_t>(k.taps - 1 - tap)] = val;
        }

        // Normalize every polyphase branch to exact unity DC gain; decimation
        // uses the same prototype scaled by 1 / factor so both interpolation
        // images and nonlinear harmonics are rejected.
        for (int phase = 0; phase < k.factor; ++phase)
        {
            double sum = 0.0;
            for (int tap = phase; tap < k.taps; tap += k.factor)
                sum += h[static_cast<std::size_t>(tap)];
            const double invSum = (sum != 0.0) ? (1.0 / sum) : 1.0;
            for (int tap = phase; tap < k.taps; tap += k.factor)
            {
                const double value = h[static_cast<std::size_t>(tap)] * invSum;
                k.interpolation[static_cast<std::size_t>(phase)][static_cast<std::size_t>(tap / k.factor)] = value;
                k.decimation[static_cast<std::size_t>(tap)] = value / static_cast<double>(k.factor);
            }
        }

        // Symmetrize decimation pairs and strip exact zero taps so the hot loop
        // runs branchless over only non-zero coefficients.
        for (int tap = 0; tap < centre; ++tap)
        {
            const int opposite = k.taps - 1 - tap;
            const double weight = 0.5 * (k.decimation[static_cast<std::size_t>(tap)]
                                       + k.decimation[static_cast<std::size_t>(opposite)]);
            k.decimation[static_cast<std::size_t>(tap)] = weight;
            k.decimation[static_cast<std::size_t>(opposite)] = weight;
            if (weight != 0.0)
                k.pairs[static_cast<std::size_t>(k.pairCount++)] = { weight, tap, opposite };
        }
        return k;
    }
};

// Synchronized control-context ring aligned to the RateIsland interpolation
// midpoint (DelaySamples / 2 parent samples behind the latest write).
// Context describes the physical interval ending at its input frame: phase 0
// ends the last 1/M of that delayed interval; phases 1..M-1 advance across the
// next interval.
template <class Context, int DelaySamples = 48, int RingSize = detail::NextPowerOfTwoAtLeast(DelaySamples / 2 + 2)>
class ContextRing
{
public:
    static constexpr int kLookBack = DelaySamples / 2;
    static constexpr int kRingSize = RingSize;
    static_assert((kRingSize & (kRingSize - 1)) == 0 && kRingSize > kLookBack + 1,
                  "ContextRing RingSize must be a power of two > DelaySamples/2 + 1");

    struct Interval
    {
        const Context& previous;
        const Context& current;
        double begin = 0.0;
        double end = 1.0;
        int factor = 1;
        std::int64_t frame = 0;
        int phase = 0;

        double Interpolate(double before, double after) const noexcept
        {
            return end == 1.0 ? after : (before + end * (after - before));
        }
    };

    void Reset(const Context& prehistory = {}) noexcept
    {
        contexts_.fill(prehistory);
        frames_ = 0;
    }

    void Write(const Context& context) noexcept
    {
        const int write = static_cast<int>(frames_ & (kRingSize - 1));
        contexts_[static_cast<std::size_t>(write)] = context;
    }

    Interval IntervalFor(int factor, int phase) const noexcept
    {
        const int safeFactor = factor > 1 ? factor : 1;
        const int write = static_cast<int>(frames_ & (kRingSize - 1));
        const int delay = safeFactor > 1 ? kLookBack : 0;
        const int next = (phase == 0) ? 0 : 1;
        const int index = (write - delay + next + kRingSize) & (kRingSize - 1);
        const int previous = (index - 1 + kRingSize) & (kRingSize - 1);
        const double invFactor = 1.0 / static_cast<double>(safeFactor);
        const double begin = (safeFactor == 1)
            ? 0.0
            : static_cast<double>(phase == 0 ? (safeFactor - 1) : (phase - 1)) * invFactor;
        const double end = (phase == 0) ? 1.0 : static_cast<double>(phase) * invFactor;
        return {
            contexts_[static_cast<std::size_t>(previous)],
            contexts_[static_cast<std::size_t>(index)],
            begin,
            end,
            safeFactor,
            frames_ - delay + next,
            phase
        };
    }

    void AdvanceFrame() noexcept { ++frames_; }
    std::int64_t Frames() const noexcept { return frames_; }

private:
    std::array<Context, static_cast<std::size_t>(kRingSize)> contexts_ {};
    std::int64_t frames_ = 0;
};

// Mirrored-ring polyphase Kaiser-sinc local rate island supporting mono
// (`double`) or stereo (`math::Double2`) signals.
// Every write lands at both `[cursor]` and `[cursor + ringSize]` so FIR loops
// read contiguous descending windows `recent[-t]` with zero wrap masks.
template <typename Sample = double, int DelaySamples = 48, int MaxFactor = 4>
class RateIsland
{
    static_assert(std::is_same_v<Sample, double> || std::is_same_v<Sample, math::Double2>,
                  "RateIsland supports double and math::Double2");

public:
    using Kernel = RateIslandKernel<DelaySamples, MaxFactor>;
    static constexpr int kDelaySamples = DelaySamples;
    static constexpr int kHalfDelay = DelaySamples / 2;
    static constexpr int kMaxFactor = MaxFactor;
    static constexpr int kInputRingSize = detail::NextPowerOfTwoAtLeast(DelaySamples + 2);
    static constexpr int kOutputRingSize = detail::NextPowerOfTwoAtLeast(DelaySamples * MaxFactor + 2);

    // Strictly O(1) audio-thread-safe reset via mirrored-ring horizon tracking.
    void Reset() noexcept
    {
        inputWrite_ = 0;
        outputWrite_ = 0;
        inputsWritten_ = 0;
        outputsValid_ = 0;
        zeroLocalOutputs_ = kOutputRingSize;
    }

    // Setup-time full zeroing of input and output rings.
    void Clear() noexcept
    {
        inputs_.fill(Sample {});
        outputs_.fill(Sample {});
        Reset();
    }

    // Roundtrip latency in parent-rate samples (0 when factor == 1, else DelaySamples).
    static constexpr int LatencySamples(const Kernel& k) noexcept
    {
        return k.factor > 1 ? kDelaySamples : 0;
    }

    // Process one parent-rate sample through `circuit(Sample reconstructed, int phase)`.
    // When `k.factor == 1`, invokes `circuit(input, 0)` directly with zero delay.
    template <class Circuit>
    Sample Process(Sample input, const Kernel& k, Circuit&& circuit) noexcept
    {
        if (k.factor <= 1)
            return circuit(input, 0);

        inputs_[static_cast<std::size_t>(inputWrite_)] = input;
        inputs_[static_cast<std::size_t>(inputWrite_ + kInputRingSize)] = input;
        if (inputsWritten_ < kInputRingSize)
            ++inputsWritten_;

        const Sample* const recent = inputs_.data() + inputWrite_ + kInputRingSize;
        std::array<Sample, static_cast<std::size_t>(kMaxFactor)> reconstructed {};
        reconstructed[0] = (inputsWritten_ > kHalfDelay) ? recent[-kHalfDelay] : Sample {};

        if (inputsWritten_ >= kDelaySamples)
        {
            if (k.factor == 4)
                ReconstructPhases<3>(recent, k, reconstructed);
            else
                ReconstructPhases<1>(recent, k, reconstructed);
        }
        else
        {
            if (k.factor == 4)
                ReconstructPhasesHorizon<3>(recent, k, inputsWritten_, reconstructed);
            else
                ReconstructPhasesHorizon<1>(recent, k, inputsWritten_, reconstructed);
        }

        Sample result {};
        for (int phase = 0; phase < k.factor; ++phase)
        {
            const Sample produced = circuit(reconstructed[static_cast<std::size_t>(phase)], phase);
            if (IsExactZero(produced))
            {
                if (zeroLocalOutputs_ < kOutputRingSize)
                {
                    outputs_[static_cast<std::size_t>(outputWrite_)] = Sample {};
                    outputs_[static_cast<std::size_t>(outputWrite_ + kOutputRingSize)] = Sample {};
                    ++zeroLocalOutputs_;
                    if (outputsValid_ < kOutputRingSize)
                        ++outputsValid_;
                }
                else
                {
                    outputsValid_ = 0;
                }
            }
            else
            {
                outputs_[static_cast<std::size_t>(outputWrite_)] = produced;
                outputs_[static_cast<std::size_t>(outputWrite_ + kOutputRingSize)] = produced;
                zeroLocalOutputs_ = 0;
                if (outputsValid_ < kOutputRingSize)
                    ++outputsValid_;
            }

            if (phase == 0)
            {
                if (zeroLocalOutputs_ >= k.taps)
                    result = Sample {};
                else if (outputsValid_ >= k.taps)
                    result = DecimateAt(outputs_.data() + outputWrite_ + kOutputRingSize, k);
                else
                    result = DecimateAtHorizon(outputs_.data() + outputWrite_ + kOutputRingSize, k, outputsValid_);
            }
            outputWrite_ = (outputWrite_ + 1) & (kOutputRingSize - 1);
        }

        inputWrite_ = (inputWrite_ + 1) & (kInputRingSize - 1);
        return result;
    }

private:
    static bool IsExactZero(double v) noexcept { return math::BitsOf(v) == 0u; }
    static bool IsExactZero(math::Double2 v) noexcept
    {
        return math::BitsOf(v[0]) == 0u && math::BitsOf(v[1]) == 0u;
    }

    static Sample MulAcc(Sample acc, double weight, Sample x) noexcept
    {
        if constexpr (std::is_same_v<Sample, math::Double2>)
            return math::MulAdd(acc, math::Double2::Splat(weight), x);
        else
            return acc + weight * x;
    }

    static Sample Scale(double weight, Sample x) noexcept
    {
        if constexpr (std::is_same_v<Sample, math::Double2>)
            return x * math::Double2::Splat(weight);
        else
            return weight * x;
    }

    template <int Phases>
    static void ReconstructPhases(const Sample* recent,
                                  const Kernel& k,
                                  std::array<Sample, static_cast<std::size_t>(kMaxFactor)>& out) noexcept
    {
        std::array<std::array<Sample, 4>, static_cast<std::size_t>(Phases)> partial {};
        for (int tap = 0; tap < kDelaySamples; tap += 4)
        {
            for (int lane = 0; lane < 4; ++lane)
            {
                const Sample s = recent[-(tap + lane)];
                const std::size_t t = static_cast<std::size_t>(tap + lane);
                for (int p = 0; p < Phases; ++p)
                {
                    partial[static_cast<std::size_t>(p)][static_cast<std::size_t>(lane)] =
                        MulAcc(partial[static_cast<std::size_t>(p)][static_cast<std::size_t>(lane)],
                               k.interpolation[static_cast<std::size_t>(p + 1)][t], s);
                }
            }
        }
        for (int p = 0; p < Phases; ++p)
        {
            const auto& sum = partial[static_cast<std::size_t>(p)];
            out[static_cast<std::size_t>(p + 1)] = (sum[0] + sum[1]) + (sum[2] + sum[3]);
        }
    }

    static Sample DecimateAt(const Sample* recentOutput, const Kernel& k) noexcept
    {
        const int centre = (k.taps - 1) / 2;
        std::array<Sample, 4> partial {};
        int index = 0;
        for (; index + 4 <= k.pairCount; index += 4)
        {
            for (int lane = 0; lane < 4; ++lane)
            {
                const auto& pair = k.pairs[static_cast<std::size_t>(index + lane)];
                partial[static_cast<std::size_t>(lane)] =
                    MulAcc(partial[static_cast<std::size_t>(lane)],
                           pair.weight,
                           recentOutput[-pair.tap] + recentOutput[-pair.opposite]);
            }
        }
        for (; index < k.pairCount; ++index)
        {
            const auto& pair = k.pairs[static_cast<std::size_t>(index)];
            partial[0] = MulAcc(partial[0], pair.weight,
                                recentOutput[-pair.tap] + recentOutput[-pair.opposite]);
        }
        return Scale(k.decimation[static_cast<std::size_t>(centre)], recentOutput[-centre])
             + ((partial[0] + partial[1]) + (partial[2] + partial[3]));
    }

    template <int Phases>
    static void ReconstructPhasesHorizon(const Sample* recent,
                                         const Kernel& k,
                                         int validCount,
                                         std::array<Sample, static_cast<std::size_t>(kMaxFactor)>& out) noexcept
    {
        std::array<std::array<Sample, 4>, static_cast<std::size_t>(Phases)> partial {};
        for (int tap = 0; tap < kDelaySamples; tap += 4)
        {
            for (int lane = 0; lane < 4; ++lane)
            {
                const int age = tap + lane;
                const Sample s = (age < validCount) ? recent[-age] : Sample {};
                const std::size_t t = static_cast<std::size_t>(age);
                for (int p = 0; p < Phases; ++p)
                {
                    partial[static_cast<std::size_t>(p)][static_cast<std::size_t>(lane)] =
                        MulAcc(partial[static_cast<std::size_t>(p)][static_cast<std::size_t>(lane)],
                               k.interpolation[static_cast<std::size_t>(p + 1)][t], s);
                }
            }
        }
        for (int p = 0; p < Phases; ++p)
        {
            const auto& sum = partial[static_cast<std::size_t>(p)];
            out[static_cast<std::size_t>(p + 1)] = (sum[0] + sum[1]) + (sum[2] + sum[3]);
        }
    }

    static Sample DecimateAtHorizon(const Sample* recentOutput, const Kernel& k, int validCount) noexcept
    {
        const int centre = (k.taps - 1) / 2;
        std::array<Sample, 4> partial {};
        int index = 0;
        for (; index + 4 <= k.pairCount; index += 4)
        {
            for (int lane = 0; lane < 4; ++lane)
            {
                const auto& pair = k.pairs[static_cast<std::size_t>(index + lane)];
                const Sample a = (pair.tap < validCount) ? recentOutput[-pair.tap] : Sample {};
                const Sample b = (pair.opposite < validCount) ? recentOutput[-pair.opposite] : Sample {};
                partial[static_cast<std::size_t>(lane)] =
                    MulAcc(partial[static_cast<std::size_t>(lane)], pair.weight, a + b);
            }
        }
        for (; index < k.pairCount; ++index)
        {
            const auto& pair = k.pairs[static_cast<std::size_t>(index)];
            const Sample a = (pair.tap < validCount) ? recentOutput[-pair.tap] : Sample {};
            const Sample b = (pair.opposite < validCount) ? recentOutput[-pair.opposite] : Sample {};
            partial[0] = MulAcc(partial[0], pair.weight, a + b);
        }
        const Sample c = (centre < validCount) ? recentOutput[-centre] : Sample {};
        return Scale(k.decimation[static_cast<std::size_t>(centre)], c)
             + ((partial[0] + partial[1]) + (partial[2] + partial[3]));
    }

    std::array<Sample, static_cast<std::size_t>(2 * kInputRingSize)> inputs_ {};
    std::array<Sample, static_cast<std::size_t>(2 * kOutputRingSize)> outputs_ {};
    int inputWrite_ = 0;
    int outputWrite_ = 0;
    int inputsWritten_ = 0;
    int outputsValid_ = 0;
    int zeroLocalOutputs_ = kOutputRingSize;
};

// Convenience pairing of a RateIsland with a synchronized ContextRing.
template <class Context, typename Sample = double, int DelaySamples = 48, int MaxFactor = 4>
class ContextualRateIsland
{
public:
    using Island = RateIsland<Sample, DelaySamples, MaxFactor>;
    using Kernel = typename Island::Kernel;
    using Ring = ContextRing<Context, DelaySamples>;
    using Interval = typename Ring::Interval;

    void Reset(const Context& prehistory = {}) noexcept
    {
        island_.Reset();
        ring_.Reset(prehistory);
    }

    static constexpr int LatencySamples(const Kernel& k) noexcept
    {
        return Island::LatencySamples(k);
    }

    // Invokes `circuit(Sample reconstructed, const Interval& interval)` once per
    // local-rate phase with exact delayed-midpoint control chronology.
    template <class Circuit>
    Sample Process(Sample input, const Context& context, const Kernel& k, Circuit&& circuit) noexcept
    {
        ring_.Write(context);
        const Sample out = island_.Process(input, k, [&](Sample reconstructed, int phase) noexcept {
            return circuit(reconstructed, ring_.IntervalFor(k.factor, phase));
        });
        ring_.AdvanceFrame();
        return out;
    }

    std::int64_t Frames() const noexcept { return ring_.Frames(); }

private:
    Island island_ {};
    Ring ring_ {};
};

} // namespace protocodus::dsp::oversampling
