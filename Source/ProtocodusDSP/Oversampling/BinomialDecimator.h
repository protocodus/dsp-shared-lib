#pragma once

// Zero-ripple Pascal binomial FIR 2x decimator & cascade chain:
// - BinomialDecimator2x<Sample, Taps>: 2..5 tap linear-phase binomial FIR 2x
//   decimator (kernels {1,1}/2, {1,2,1}/4, {1,3,3,1}/8, {1,4,6,4,1}/16) with
//   exact magnitude |H(w)| = cos^(Taps-1)(w/2), zero passband ripple, monotonic
//   rolloff, and exact group delay 0.5*(Taps-1) input samples.
//   Supports float, double, math::Double2, and math::Float4.
// - BinomialDecimatorChain<Sample, Stages, Taps>: 1..6 stage 2^Stages cascade
//   with zero heap allocation and exact input-rate group delay.
//
// Zero heap allocations, zero <cmath>/<cstring>/<vector>, alignof <= 8.
//
// Third-party credit: adapted from Joel de Guzman's Cycfi Q DSP Library
// (`fast_downsample.hpp`, MIT License).

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <array>
#include <cstddef>
#include <type_traits>

namespace protocodus::dsp::oversampling {

namespace detail {

template <typename Sample>
inline Sample BinomialSplat(double v) noexcept
{
    if constexpr (std::is_same_v<Sample, float>)
        return static_cast<float>(v);
    else if constexpr (std::is_same_v<Sample, double>)
        return v;
    else if constexpr (std::is_same_v<Sample, math::Double2>)
        return math::Double2::Splat(v);
    else
        return math::Float4::Splat(static_cast<float>(v));
}

template <typename Sample>
inline Sample BinomialZero() noexcept
{
    return BinomialSplat<Sample>(0.0);
}

template <typename Sample>
inline Sample BinomialSanitize(Sample x) noexcept
{
    if constexpr (std::is_same_v<Sample, float> || std::is_same_v<Sample, math::Float4>)
        return math::Sanitize(x, 0x1.0p104f);
    else
        return math::Sanitize(x, 0x1.0p960);
}

} // namespace detail

template <typename Sample, std::size_t Taps = 4>
class BinomialDecimator2x
{
    static_assert(std::is_same_v<Sample, float>
                      || std::is_same_v<Sample, double>
                      || std::is_same_v<Sample, math::Double2>
                      || std::is_same_v<Sample, math::Float4>,
                  "Sample must be float, double, math::Double2, or math::Float4");
    static_assert(Taps >= 2u && Taps <= 5u, "Taps must be in [2, 5]");

    static constexpr std::size_t kStateSize = (Taps > 2u) ? (Taps - 2u) : 1u;

public:
    BinomialDecimator2x() noexcept
    {
        Clear();
    }

    static constexpr double GroupDelayInputSamples() noexcept
    {
        return 0.5 * static_cast<double>(Taps - 1u);
    }

    void Reset() noexcept
    {
        for (std::size_t i = 0u; i < kStateSize; ++i)
            z_[i] = detail::BinomialZero<Sample>();
    }

    void Clear() noexcept
    {
        Reset();
    }

    // Decimate one chronological input pair (s0 older, s1 newer) to one output sample.
    Sample Process(Sample s0, Sample s1) noexcept
    {
        const Sample x0 = detail::BinomialSanitize(s0);
        const Sample x1 = detail::BinomialSanitize(s1);

        if constexpr (Taps == 2u)
        {
            return (x0 + x1) * detail::BinomialSplat<Sample>(0.5);
        }
        else if constexpr (Taps == 3u)
        {
            const Sample two = detail::BinomialSplat<Sample>(2.0);
            const Sample norm = detail::BinomialSplat<Sample>(0.25);
            const Sample y = (z_[0] + two * x0 + x1) * norm;
            z_[0] = x1;
            return y;
        }
        else if constexpr (Taps == 4u)
        {
            const Sample three = detail::BinomialSplat<Sample>(3.0);
            const Sample norm = detail::BinomialSplat<Sample>(0.125);
            const Sample y = (z_[1] + three * (z_[0] + x0) + x1) * norm;
            z_[1] = x0;
            z_[0] = x1;
            return y;
        }
        else // Taps == 5u
        {
            const Sample four = detail::BinomialSplat<Sample>(4.0);
            const Sample six = detail::BinomialSplat<Sample>(6.0);
            const Sample norm = detail::BinomialSplat<Sample>(0.0625);
            const Sample y = (z_[2] + x1 + four * (z_[1] + x0) + six * z_[0]) * norm;
            z_[2] = z_[0];
            z_[1] = x0;
            z_[0] = x1;
            return y;
        }
    }

    void ProcessBlock(const Sample* in, Sample* out, std::size_t outFrames) noexcept
    {
        if (!in || !out || outFrames == 0u)
            return;
        for (std::size_t i = 0u; i < outFrames; ++i)
        {
            const std::size_t idx = i * 2u;
            out[i] = Process(in[idx], in[idx + 1u]);
        }
    }

private:
    std::array<Sample, kStateSize> z_{};
};

template <typename Sample, std::size_t Stages, std::size_t Taps = 4>
class BinomialDecimatorChain
{
    static_assert(Stages >= 1u && Stages <= 6u, "Stages must be in [1, 6]");
    static_assert(Taps >= 2u && Taps <= 5u, "Taps must be in [2, 5]");

    static constexpr std::size_t kDecimationFactor = std::size_t{1} << Stages;
    static constexpr std::size_t kScratchSize = (Stages > 1u) ? (kDecimationFactor / 2u) : 1u;

public:
    BinomialDecimatorChain() noexcept = default;

    static constexpr std::size_t DecimationFactor() noexcept
    {
        return kDecimationFactor;
    }

    static constexpr double GroupDelayInputSamples() noexcept
    {
        return 0.5 * static_cast<double>(Taps - 1u) * static_cast<double>(kDecimationFactor - 1u);
    }

    void Reset() noexcept
    {
        for (std::size_t s = 0u; s < Stages; ++s)
            stages_[s].Reset();
    }

    void Clear() noexcept
    {
        for (std::size_t s = 0u; s < Stages; ++s)
            stages_[s].Clear();
    }

    // Consume `DecimationFactor()` consecutive input samples and return one output sample.
    Sample ProcessSample(const Sample* in) noexcept
    {
        if (!in)
            return detail::BinomialZero<Sample>();

        if constexpr (Stages == 1u)
        {
            return stages_[0].Process(in[0], in[1]);
        }
        else
        {
            std::array<Sample, kScratchSize> buf{};
            std::size_t count = kDecimationFactor / 2u;
            for (std::size_t i = 0u; i < count; ++i)
                buf[i] = stages_[0].Process(in[2u * i], in[2u * i + 1u]);

            for (std::size_t s = 1u; s + 1u < Stages; ++s)
            {
                const std::size_t nextCount = count / 2u;
                for (std::size_t i = 0u; i < nextCount; ++i)
                    buf[i] = stages_[s].Process(buf[2u * i], buf[2u * i + 1u]);
                count = nextCount;
            }

            return stages_[Stages - 1u].Process(buf[0], buf[1]);
        }
    }

    void ProcessBlock(const Sample* in, Sample* out, std::size_t outFrames) noexcept
    {
        if (!in || !out || outFrames == 0u)
            return;
        for (std::size_t i = 0u; i < outFrames; ++i)
            out[i] = ProcessSample(in + i * kDecimationFactor);
    }

private:
    std::array<BinomialDecimator2x<Sample, Taps>, Stages> stages_{};
};

} // namespace protocodus::dsp::oversampling
