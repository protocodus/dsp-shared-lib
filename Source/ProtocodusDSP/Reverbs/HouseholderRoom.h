#pragma once

#include "ProtocodusDSP/Filters/ComplementaryLattice.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"
#include "ProtocodusDSP/Reverbs/ParaunitaryScatter.h"

#include <algorithm>
#include <array>
#include <cstddef>

namespace protocodus::dsp::reverbs {

// Aculyre and Acukoto's small room. Six early reflections on each side feed
// the stereo output alongside an eight-line FDN. The lines' damping gives a
// 1.1 s low and 0.45 s at 4 kHz reverberation time. By default, input
// diffusion uses an 8-stage lossless ComplementaryLattice and loop mixing
// uses a 3-stage lossless ParaunitaryScatter matrix (compensated by
// MeanDelay() so low and 4 kHz RT60 remain unchanged). Both upgrades can be
// opted out via SetUseComplementaryDiffuser(false) /
// SetUseParaunitaryScatter(false) to recover the original four Dattorro
// allpasses (142, 107, 379, 277 samples at 29.761 kHz, gains 0.75/0.625)
// and scalar Householder reflection.
class HouseholderRoom
{
    friend struct HouseholderRoomTestAccess;
    static constexpr int lineCount = 8;
    static constexpr int capacity = 16384;
    // A power of two above the longest early tap, the right channel's 31.7 ms,
    // at the Performer's highest engine rate, 192 kHz.
    static constexpr int earlyCapacity = 8192;
    std::array<std::array<float, capacity>, lineCount> lines {};
    std::array<int, lineCount> lengths {};
    int position { 0 };
    int silentWrites { capacity };
    std::array<double, lineCount> gains {};
    std::array<double, lineCount> poles {};
    std::array<double, lineCount> filterStates {};
    std::array<float, earlyCapacity> early {};
    int earlyPosition { 0 };
    std::array<int, 6> earlyTapsLeft {}, earlyTapsRight {};
    std::array<double, 6> earlyGainsLeft {}, earlyGainsRight {};
    int predelay { 0 }, earlyReach { 0 };
    static constexpr int diffuserCount = 4;
    // A power of two above the longest diffuser, 12.7 ms, at 192 kHz.
    static constexpr int diffuserCapacity = 4096;
    std::array<std::array<float, diffuserCapacity>, diffuserCount> diffusers {};
    std::array<int, diffuserCount> diffuserLengths {};
    int diffuserPosition { 0 };
    bool useParaunitaryScatter_ { true };
    bool paraunitaryScatterPrepared_ { false };
    bool useComplementaryDiffuser_ { true };
    bool complementaryDiffuserPrepared_ { false };
    double preparedSampleRate_ { 48000.0 };
    bool prepared_ { false };
    ParaunitaryScatter<lineCount, 3> paraunitaryScatter_ {};
    std::array<float, 4096> scatterStorage_ {};
    filters::ComplementaryLattice<8> inputLattice_ {};
    std::array<float, 6144> latticeStorage_ {};

public:
    // Default-on paraunitary feedback scatter (compensated by MeanDelay() for exact T30).
    void SetUseParaunitaryScatter(bool enabled) noexcept
    {
        useParaunitaryScatter_ = enabled;
        if (prepared_)
            UpdateDecayCoefficients();
    }
    bool UseParaunitaryScatter() const noexcept { return useParaunitaryScatter_; }
    void SetUseComplementaryDiffuser(bool enabled) noexcept { useComplementaryDiffuser_ = enabled; }
    bool UseComplementaryDiffuser() const noexcept { return useComplementaryDiffuser_; }

    // The delay storage covers the instruments' 22.05 to 192 kHz engine rates.
    void Prepare(double sampleRate) noexcept
    {
        if (!(sampleRate >= 22050.0 && sampleRate <= 192000.0))
            sampleRate = 48000.0;
        preparedSampleRate_ = sampleRate;
        constexpr double diffuserMs[diffuserCount] { 4.771, 3.595, 12.735, 9.307 };
        for (int index = 0; index < diffuserCount; ++index)
            diffuserLengths[static_cast<std::size_t>(index)]
                = static_cast<int>(math::Lround(diffuserMs[index] * 1.0e-3 * sampleRate));
        constexpr double earlyMs[6] { 7.3, 11.9, 14.6, 19.2, 23.8, 27.1 };
        constexpr double earlyGain[6] { 0.42, -0.33, 0.29, -0.24, 0.2, -0.16 };
        for (int index = 0; index < 6; ++index)
        {
            earlyTapsLeft[static_cast<std::size_t>(index)] = static_cast<int>(earlyMs[index] * 1.0e-3 * sampleRate);
            earlyTapsRight[static_cast<std::size_t>(index)] = static_cast<int>((earlyMs[index] * 1.13 + 1.1) * 1.0e-3 * sampleRate);
            earlyGainsLeft[static_cast<std::size_t>(index)] = earlyGain[index];
            earlyGainsRight[static_cast<std::size_t>(index)] = -earlyGain[5 - index];
        }
        predelay = static_cast<int>(9.0e-3 * sampleRate);
        earlyReach = predelay;
        for (std::size_t tap = 0; tap < earlyTapsLeft.size(); ++tap)
            earlyReach = std::max({earlyReach, earlyTapsLeft[tap], earlyTapsRight[tap]});
        paraunitaryScatterPrepared_ = paraunitaryScatter_.PrepareColorless(
            scatterStorage_.data(), scatterStorage_.size(), sampleRate, 3);
        int latticeDelays[8] {};
        const int latticeStages = filters::ComplementaryLattice<8>::GeometricDelays(
            12.735e-3 * sampleRate, 0.5, 8, latticeDelays);
        const std::size_t latticeReq = filters::ComplementaryLattice<8>::RequiredSamples(
            latticeDelays, latticeStages);
        complementaryDiffuserPrepared_ = latticeReq <= latticeStorage_.size();
        inputLattice_.SetGeometric(complementaryDiffuserPrepared_ ? 12.735e-3 * sampleRate : 1.0,
                                   0.5, complementaryDiffuserPrepared_ ? 8 : 0);
        UpdateDecayCoefficients();
        prepared_ = true;
        // Every readable history slot is cleared for the new tap lengths.
        Reset();
    }
    // Back to position 0, as Prepare() leaves the room. A ring is read only
    // its own delay behind where it is written, so only that much before 0
    // is cleared: the whole 0.6 MB took a share of every reset and sleep.
    void Reset() noexcept
    {
        const auto clearBefore = [] (float* ring, int capacity, int delay) noexcept
        {
            std::fill(ring + capacity - std::clamp(delay, 0, capacity), ring + capacity, 0.0f);
        };
        for (std::size_t index = 0; index < lineCount; ++index)
            clearBefore(lines[index].data(), capacity, lengths[index]);
        position = 0;
        silentWrites = capacity;
        filterStates.fill(0.0);
        clearBefore(early.data(), earlyCapacity, earlyReach);
        earlyPosition = 0;
        for (std::size_t index = 0; index < diffuserCount; ++index)
            clearBefore(diffusers[index].data(), diffuserCapacity, diffuserLengths[index]);
        diffuserPosition = 0;
        paraunitaryScatter_.Reset();
        inputLattice_.Reset();
    }
    void Process(double input, double& left, double& right) noexcept
    {
        if (!math::IsFinite(input))
            input = 0.0;
        else
            input = math::Clamp(input, -1.0e18, 1.0e18);
        const bool useLattice = useComplementaryDiffuser_ && complementaryDiffuserPrepared_;
        const bool useScatter = useParaunitaryScatter_ && paraunitaryScatterPrepared_;
        if (!(math::Abs(input) >= 1.0e-20))
        {
            if (silentWrites >= capacity) { left = right = 0.0; return; }
            DispatchProcessSample<true>(0.0, left, right, useLattice, useScatter);
        }
        else
        {
            silentWrites = 0;
            DispatchProcessSample<false>(input, left, right, useLattice, useScatter);
        }
    }

private:
    void UpdateDecayCoefficients() noexcept
    {
        constexpr double milliseconds[lineCount] { 23.1, 29.7, 34.3, 39.9, 44.3, 51.7, 57.1, 63.7 };
        constexpr double lowT60 = 1.1;
        constexpr double highT60 = 0.45;
        constexpr double highHz = 4000.0;
        const double sampleRate = preparedSampleRate_;
        const double scatterMean = (useParaunitaryScatter_ && paraunitaryScatterPrepared_)
            ? paraunitaryScatter_.MeanDelay()
            : 0.0;
        const double omega = 2.0 * math::kPi * highHz / sampleRate;
        const double cosOmega = math::Cos(omega);
        for (int index = 0; index < lineCount; ++index)
        {
            lengths[static_cast<std::size_t>(index)] = std::min(capacity - 1,
                static_cast<int>(math::Lround(milliseconds[index] * 1.0e-3 * sampleRate)));
            const double length = static_cast<double>(lengths[static_cast<std::size_t>(index)]) + scatterMean;
            const double low = math::Exp10(-3.0 * length / (sampleRate * lowT60));
            const double high = math::Exp10(-3.0 * length / (sampleRate * highT60));
            const double ratio = high / low;
            double lower = 0.0, upper = 0.999;
            for (int iteration = 0; iteration < 60; ++iteration)
            {
                const double pole = 0.5 * (lower + upper);
                const double magnitude = (1.0 - pole)
                    / math::Sqrt(1.0 - 2.0 * pole * cosOmega + pole * pole);
                if (magnitude > ratio)
                    lower = pole;
                else
                    upper = pole;
            }
            gains[static_cast<std::size_t>(index)] = low;
            poles[static_cast<std::size_t>(index)] = 0.5 * (lower + upper);
        }
    }

    template <bool Decaying>
    void DispatchProcessSample(double input, double& left, double& right,
                               bool useLattice, bool useScatter) noexcept
    {
        if (!useLattice && !useScatter)
            ProcessSample<Decaying, false, false>(input, left, right);
        else if (useLattice && !useScatter)
            ProcessSample<Decaying, true, false>(input, left, right);
        else if (!useLattice && useScatter)
            ProcessSample<Decaying, false, true>(input, left, right);
        else
            ProcessSample<Decaying, true, true>(input, left, right);
    }

    template <bool Decaying, bool UseLattice, bool UseScatter>
    void ProcessSample(double input, double& left, double& right) noexcept
    {
        early[static_cast<std::size_t>(earlyPosition)] = static_cast<float>(input);
        bool hasDiffuserState = false;
        const auto earlyAt = [&] (int delay)
        {
            return static_cast<double>(early[static_cast<std::size_t>(
                (earlyPosition - delay) & (earlyCapacity - 1))]);
        };
        double earlyLeft = 0.0, earlyRight = 0.0;
#if defined(__clang__)
#pragma unroll
#endif
        for (std::size_t tap = 0; tap < 6; ++tap)
        {
            earlyLeft += earlyGainsLeft[tap] * earlyAt(earlyTapsLeft[tap]);
            earlyRight += earlyGainsRight[tap] * earlyAt(earlyTapsRight[tap]);
        }
        double delayed = earlyAt(predelay);
        earlyPosition = (earlyPosition + 1) & (earlyCapacity - 1);
        float diffA = 0.0f, diffB = 0.0f;
        if constexpr (UseLattice)
        {
            inputLattice_.ProcessMono(static_cast<float>(delayed), diffA, diffB, latticeStorage_.data());
            if constexpr (Decaying)
                hasDiffuserState |= (diffA != 0.0f || diffB != 0.0f || !inputLattice_.IsSilent());
        }
        else
        {
            constexpr double diffuserGains[diffuserCount] { 0.75, 0.75, 0.625, 0.625 };
#if defined(__clang__)
#pragma unroll
#endif
            for (std::size_t index = 0; index < diffuserCount; ++index)
            {
                auto& line = diffusers[index];
                const double past = line[static_cast<std::size_t>(
                    (diffuserPosition - diffuserLengths[index]) & (diffuserCapacity - 1))];
                const double fed = delayed + diffuserGains[index] * past;
                float stored = static_cast<float>(math::IsFinite(fed) ? math::Clamp(fed, -1.0e18, 1.0e18) : 0.0);
                if constexpr (Decaying)
                {
                    stored = math::FlushTiny(stored, 1.0e-20f);
                    hasDiffuserState |= stored != 0.0f;
                }
                line[static_cast<std::size_t>(diffuserPosition)] = stored;
                delayed = past - diffuserGains[index] * fed;
            }
            diffuserPosition = (diffuserPosition + 1) & (diffuserCapacity - 1);
        }

        const int pos = position;
        alignas(16) std::array<double, lineCount> values;
#if defined(__clang__)
#pragma unroll
#endif
        for (std::size_t index = 0; index < lineCount; ++index)
        {
            const int readPosition = pos - lengths[index];
            values[index] = lines[index][static_cast<std::size_t>(
                readPosition & (capacity - 1))];
        }
        alignas(16) std::array<double, lineCount> outputs;
#if defined(__clang__)
#pragma unroll
#endif
        for (std::size_t index = 0; index < lineCount; index += 2)
        {
            const auto v = math::Double2::Load(&values[index]);
            const auto p = math::Double2::Load(&poles[index]);
            const auto past = math::Double2::Load(&filterStates[index]);
            // Keep the original multiply/add expression together on targets that contract it.
#if defined(PROTOCODUSDSP_VECTOR_LANES)
            const math::Double2 filtered {(math::Double2::Splat(1.0).v - p.v) * v.v + p.v * past.v};
#else
            const math::Double2 filtered = math::Double2::Of(
                (1.0 - p[0]) * v[0] + p[0] * past[0],
                (1.0 - p[1]) * v[1] + p[1] * past[1]);
#endif
            const auto state = Decaying ? math::FlushTiny(filtered, 1.0e-100) : filtered;
            state.Store(&filterStates[index]);
            (math::Double2::Load(&gains[index]) * state).Store(&outputs[index]);
        }

        std::array<double, lineCount> lineIn {};
        if constexpr (UseLattice)
        {
            constexpr float kA = 1.15f;
            constexpr float kB = 0.82310388f; // sqrt(2 - 1.15^2) -> unit per-line power without stage-K cancellation
            for (std::size_t index = 0; index < lineCount; ++index)
            {
                const float sgnB = (index & 1u) ? -kB : kB;
                lineIn[index] = 0.35 * static_cast<double>(kA * diffA + sgnB * diffB);
            }
        }
        else
        {
            const double inputShare = 0.35 * delayed;
            lineIn.fill(inputShare);
        }

        const auto writePos = static_cast<std::size_t>(pos);
        if constexpr (UseScatter)
        {
            float scatterWork[lineCount] {};
            for (std::size_t index = 0; index < lineCount; ++index)
                scatterWork[index] = static_cast<float>(outputs[index]);
            paraunitaryScatter_.Process(scatterWork, scatterWork);
            if constexpr (Decaying)
                hasDiffuserState |= !paraunitaryScatter_.IsSilent();
            for (std::size_t index = 0; index < lineCount; ++index)
            {
                const double val = static_cast<double>(scatterWork[index]) + lineIn[index];
                const float stored = static_cast<float>(math::IsFinite(val) ? math::Clamp(val, -1.0e18, 1.0e18) : 0.0);
                lines[index][writePos] = Decaying ? math::FlushTiny(stored, 1.0e-20f) : stored;
            }
        }
        else
        {
            double sum = 0.0;
#if defined(__clang__)
#pragma unroll
#endif
            for (std::size_t index = 0; index < lineCount; ++index)
                sum += outputs[index];
            const double householder = 2.0 / lineCount * sum;
#if defined(__clang__)
#pragma unroll
#endif
            for (std::size_t index = 0; index < lineCount; ++index)
            {
                const double val = (outputs[index] - householder) + lineIn[index];
                const float stored = static_cast<float>(math::IsFinite(val) ? math::Clamp(val, -1.0e18, 1.0e18) : 0.0);
                lines[index][writePos] = Decaying ? math::FlushTiny(stored, 1.0e-20f) : stored;
            }
        }
        if constexpr (Decaying)
        {
            // A full ring of zero writes drains every feedback line, diffuser
            // and early tap. No hidden tail can wake a sleeping network.
            const bool diffuserQuiet = UseLattice
                ? (diffA == 0.0f && diffB == 0.0f)
                : (delayed == 0.0);
            const bool quiet = !hasDiffuserState && diffuserQuiet
                && std::all_of(outputs.begin(), outputs.end(), [](double sample) { return sample == 0.0; });
            silentWrites = quiet ? silentWrites + 1 : 0;
        }
        position = (pos + 1) & (capacity - 1);
        double lateLeft = 0.0, lateRight = 0.0;
#if defined(__clang__)
#pragma unroll
#endif
        for (std::size_t index = 0; index < lineCount; ++index)
        {
            lateLeft += (index & 1u) ? -outputs[index] : outputs[index];
            lateRight += (index & 2u) ? -outputs[index] : outputs[index];
        }
        left = earlyLeft + 0.5 * lateLeft;
        right = earlyRight + 0.5 * lateRight;
    }
};

} // namespace protocodus::dsp::reverbs
