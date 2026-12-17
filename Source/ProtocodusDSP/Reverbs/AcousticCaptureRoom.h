#pragma once

// The 5.2 x 4.1 x 2.7 m room shared by Acustra and
// Aculele. Ten image paths reach a spaced cardioid pair. Eight prime-length
// feedback lines and four allpasses describe the diffuse field. MultirateCaptureRoom
// handles the host conversion around the energy-normalised wet processor.
#include "ProtocodusDSP/Filters/ComplementaryLattice.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"
#include "ProtocodusDSP/Reverbs/ParaunitaryScatter.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace protocodus::dsp::reverbs {

struct AcousticCaptureRoomDesign
{
    static constexpr double kPi = 3.141592653589793238462643383279502884;
    enum class Decay { Capture, Long };
    static constexpr int kTapCount = 10;
    static constexpr int kLineCount = 8;
    static constexpr int kLineCapacity = 4096;
    // At 192 kHz the longest FDN delay is 41.3 ms (7930 samples).
    static constexpr int kLongCapacityScale = 2;
    static constexpr int kEarlyCapacity = 2048;
    static constexpr int kDiffuserCapacity = 512;
    static constexpr double kMaximumRate = 64000.0;
    static constexpr float kDiffusion = 0.65f;
    static constexpr float kLateShare = 1.5f;

    struct Arrival
    {
        int firstDelay { 1 };
        std::array<float, 4> weights {};
    };

    std::array<int, kTapCount> tapDelays {};
    std::array<float, kTapCount> tapLeft {}, tapRight {};
    std::array<Arrival, kTapCount> arrivalsLeft {}, arrivalsRight {};
    std::array<int, kLineCount> lengths {};
    std::array<float, kLineCount> absorptionGain {}, absorptionPole {};
    std::array<int, 4> diffuserLengths {};
    std::array<double, 5> sideHighpassCoefficients {};
    int lateDelay {}, longest {};
    float inputCoefficient {}, earlyCoefficient {};
    double scatterMeanDelay { 0.0 };

    // rate is the room grid, up to 64 kHz for capture or 192 kHz for the long room.
    // conversionDelay is the round-trip converter latency in internal samples.
    AcousticCaptureRoomDesign(double hostRate, double rate, int conversionDelay,
                              bool directionalReflections, bool correctedRateConversion,
                              Decay decay = Decay::Capture,
                              double scatterMeanDelayIn = 0.0) noexcept
    {
        scatterMeanDelay = (scatterMeanDelayIn > 0.0 && math::IsFinite(scatterMeanDelayIn))
            ? scatterMeanDelayIn : 0.0;
        const int lineCapacity = decay == Decay::Long ? kLongCapacityScale * kLineCapacity : kLineCapacity;
        const int earlyCapacity = decay == Decay::Long ? kLongCapacityScale * kEarlyCapacity : kEarlyCapacity;
        const int diffuserCapacity = decay == Decay::Long ? kLongCapacityScale * kDiffuserCapacity : kDiffuserCapacity;
        // A fixed, gentle narrowing of the room below 150 Hz. Design at the
        // host rate because the side is observed after reconstruction. This
        // leaves the accepted room's feedback, diffusion and arrivals intact.
        const double sideK = math::Tan(kPi * 150.0 / hostRate);
        const double sideNorm = 1.0 / (1.0 + math::Sqrt(2.0) * sideK + sideK * sideK);
        sideHighpassCoefficients = { sideNorm, -2.0 * sideNorm, sideNorm,
            2.0 * (sideK * sideK - 1.0) * sideNorm,
            (1.0 - math::Sqrt(2.0) * sideK + sideK * sideK) * sideNorm };
        const auto samples = [rate] (float milliseconds)
        {
            return static_cast<int>(math::Lround(static_cast<double>(milliseconds)
                                                 * 1.0e-3 * rate));
        };
        for (std::size_t tap = 0; tap < roomTaps.size(); ++tap)
        {
            tapDelays[tap] = std::clamp(samples(roomTaps[tap].milliseconds)
                                          - conversionDelay, 1, earlyCapacity - 1);
            tapLeft[tap] = roomTaps[tap].left;
            tapRight[tap] = roomTaps[tap].right;
        }
        if (directionalReflections)
        {
            // Allen/Berkley image paths, with receiver cardioid D=(1+cos(theta))/2
            // (Xu et al., 2023, eq. 9). Coordinates are metres: 5.2 x 4.1 x 2.7 m,
            // source (2.3,1.5,.95), receivers (+/- .10,.32,0) from that source,
            // both facing -Y. This is an explicit room/microphone arrangement,
            // not an inferred guitar radiation pattern. Retain one coherent mid.
            struct Image { double x, y, z, reflection; };
            constexpr std::array<Image, kTapCount> images {{
                { 2.3, 1.5, -0.95, 0.88 },
                { 2.3, -1.5, 0.95, 0.80 },
                { 2.3, 1.5, 4.45, 0.62 },
                { 2.3, -1.5, -0.95, 0.88 * 0.80 },
                { -2.3, 1.5, 0.95, 0.80 },
                { 2.3, 6.7, 0.95, 0.75 },
                { -2.3, 1.5, -0.95, 0.88 * 0.80 },
                { 2.3, 6.7, -0.95, 0.88 * 0.75 },
                { 8.1, 1.5, 0.95, 0.75 },
                { 8.1, 1.5, -0.95, 0.88 * 0.75 },
            }};
            const double directDistance = math::Sqrt(0.10 * 0.10 + 0.32 * 0.32);
            const double directivity = 0.5 * (1.0 + 0.32 / directDistance);
            for (std::size_t tap = 0; tap < images.size(); ++tap)
                for (int channel = 0; channel < 2; ++channel)
                {
                    const auto& source = images[tap];
                    const double dx = source.x - (channel == 0 ? 2.2 : 2.4);
                    const double dy = source.y - 1.82;
                    const double dz = source.z - 0.95;
                    const double distance = math::Sqrt(dx * dx + dy * dy + dz * dz);
                    const double delay = std::clamp((distance - directDistance) / 343.0
                        * rate - conversionDelay, 2.0, static_cast<double>(earlyCapacity - 3));
                    auto& arrival = channel == 0 ? arrivalsLeft[tap] : arrivalsRight[tap];
                    const int integral = static_cast<int>(math::Floor(delay));
                    const double fraction = delay - integral;
                    arrival.firstDelay = integral - 1;
                    arrival.weights = {
                        static_cast<float>(-fraction * (1.0 - fraction) * (2.0 - fraction) / 6.0),
                        static_cast<float>((1.0 + fraction) * (1.0 - fraction) * (2.0 - fraction) / 2.0),
                        static_cast<float>((1.0 + fraction) * fraction * (2.0 - fraction) / 2.0),
                        static_cast<float>(-(1.0 + fraction) * fraction * (1.0 - fraction) / 6.0)
                    };
                    auto& gain = channel == 0 ? tapLeft[tap] : tapRight[tap];
                    gain = static_cast<float>(source.reflection * directDistance / distance
                        * (0.5 * (1.0 - dy / distance) / directivity));
                }
        }
        lateDelay = std::clamp(samples(roomLateMilliseconds) - conversionDelay,
                               1, earlyCapacity - 1);
        longest = lateDelay;
        for (std::size_t diffuser = 0; diffuser < diffuserLengths.size(); ++diffuser)
        {
            int length = std::clamp(samples(roomDiffuserMilliseconds[diffuser]), 2,
                                    diffuserCapacity - 1);
            while (!roomPrime(length) && length < diffuserCapacity - 1)
                ++length;
            diffuserLengths[diffuser] = length;
            longest += length;
        }
        const double refScatterMean = (scatterMeanDelay > 0.0)
            ? ParaunitaryScatter<kLineCount, 3>::ColorlessMeanDelay(roomReferenceRate, 3)
            : 0.0;
        for (std::size_t line = 0; line < lengths.size(); ++line)
        {
            // Each line a prime number of samples, so no two share a period.
            int length = std::clamp(samples(roomLineMilliseconds[line]), 2,
                                    lineCapacity - 1);
            while (!roomPrime(length) && length < lineCapacity - 1)
                ++length;
            lengths[line] = length;
            longest = std::max(longest, length + lateDelay + diffuserLengths[0]
                               + diffuserLengths[1] + diffuserLengths[2] + diffuserLengths[3]);
            // The lyre and koto specify their treble decay at 4 kHz.
            const double effLength = static_cast<double>(length) + scatterMeanDelay;
            const double lowSeconds = decay == Decay::Long ? 1.1 : roomLowSeconds;
            const double perLow = math::Exp10(-3.0 * effLength / (lowSeconds * rate));
            double pole;
            if (decay == Decay::Long)
            {
                const double high = math::Exp10(-3.0 * effLength / (0.45 * rate));
                const double ratio = (high / perLow) * (high / perLow);
                const double a = 1.0 - ratio * math::Cos(2.0 * kPi * 4000.0 / rate);
                const double b = 1.0 - ratio;
                pole = b / (a + math::Sqrt(std::max(0.0, a * a - b * b)));
            }
            else if (rate == roomReferenceRate)
            {
                // Keep the chosen reference room bit for bit, including its
                // per-line decay spread and the normalisation measured below.
                const double perHigh = math::Exp10(
                    -3.0 * effLength / (roomNyquistSeconds * rate));
                pole = (perLow - perHigh) / (perLow + perHigh);
            }
            else
            {
                int referenceLength = static_cast<int>(math::Lround(
                    static_cast<double>(roomLineMilliseconds[line])
                        * 1.0e-3 * roomReferenceRate));
                while (!roomPrime(referenceLength))
                    ++referenceLength;
                const double refEffLength = static_cast<double>(referenceLength) + refScatterMean;
                const double referenceLow = math::Exp10(
                    -3.0 * refEffLength / (roomLowSeconds * roomReferenceRate));
                const double referenceHigh = math::Exp10(
                    -3.0 * refEffLength / (roomNyquistSeconds * roomReferenceRate));
                const double referencePole = (referenceLow - referenceHigh)
                                          / (referenceLow + referenceHigh);
                const double frequency = std::min(roomAbsorptionFrequency, 0.25 * rate);
                const double referenceCosine = math::Cos(2.0 * kPi
                    * frequency / roomReferenceRate);
                const double referenceMagnitude = referenceLow * (1.0 - referencePole)
                    / math::Sqrt(1.0 - 2.0 * referencePole * referenceCosine
                                 + referencePole * referencePole);
                // A line's attenuation is accumulated once per delay. Match
                // its physical decay time, including prime rounding of both
                // delays, rather than copying a gain per circulation.
                const double periodRatio = (effLength / rate)
                    / (refEffLength / roomReferenceRate);
                const double relativeMagnitude = math::Pow(referenceMagnitude, periodRatio)
                                               / perLow;
                const double ratio = relativeMagnitude * relativeMagnitude;
                const double cosine = math::Cos(2.0 * kPi * frequency / rate);
                // ratio = (1-p)^2 / (1-2p*cos(w)+p^2). The smaller root
                // below avoids subtracting nearly equal positive numbers.
                const double a = 1.0 - ratio * cosine;
                const double b = 1.0 - ratio;
                pole = b / (a + math::Sqrt(std::max(0.0, a * a - b * b)));
            }
            absorptionPole[line] = static_cast<float>(pole);
            absorptionGain[line] = static_cast<float>(perLow * (1.0 - pole));
        }
        // The established 9 kHz room pole belongs to the room's own grid. The
        // converter handles host-band anti-aliasing independently of that colour.
        inputCoefficient = static_cast<float>(-math::Expm1(-2.0 * kPi * 9000.0
            / (correctedRateConversion ? rate : hostRate)));
        earlyCoefficient = static_cast<float>(-math::Expm1(-2.0 * kPi
                                                           * std::min(6500.0, 0.4 * rate) / rate));
    }

private:
    struct RoomTap
    {
        float milliseconds;
        float left;
        float right;
    };
    static constexpr std::array<RoomTap, kTapCount> roomTaps { {
        { 4.97f, 0.0973f, 0.0973f },  // floor
        { 8.70f, 0.0542f, 0.0542f },  // wall behind the player
        { 9.03f, 0.0406f, 0.0406f },  // ceiling
        { 10.33f, 0.0408f, 0.0408f }, // floor, then the wall behind
        { 12.52f, 0.0510f, 0.0207f }, // left wall
        { 13.37f, 0.0342f, 0.0342f }, // wall behind the microphones
        { 13.73f, 0.0395f, 0.0198f }, // floor, then the left wall
        { 14.51f, 0.0279f, 0.0279f }, // floor, then the wall behind them
        { 16.01f, 0.0165f, 0.0405f }, // right wall
        { 16.99f, 0.0154f, 0.0335f }, // floor, then the right wall
    } };
    static constexpr std::array<float, kLineCount> roomLineMilliseconds {
        17.3f, 19.7f, 23.1f, 26.3f, 29.9f, 33.7f, 37.1f, 41.3f
    };
    // The late field's input passes four allpasses (Schroeder, JAES 10 (1962)
    // 219-223) at 0.65, so its echoes are dense from their start.
    static constexpr std::array<float, 4> roomDiffuserMilliseconds { 5.3f, 3.7f, 2.3f, 1.3f };
    static constexpr float roomLowSeconds = 0.45f;
    static constexpr float roomNyquistSeconds = 0.15f;
    static constexpr double roomReferenceRate = 48000.0;
    static constexpr double roomAbsorptionFrequency = 8000.0;
    static constexpr float roomLateMilliseconds = 8.0f;

    static bool roomPrime(int value) noexcept
    {
        if (value < 2)
            return false;
        for (int divisor = 2; divisor * divisor <= value; ++divisor)
            if (value % divisor == 0)
                return false;
        return true;
    }

};

// Runs on the room grid (at most 64 kHz). An outer converter supplies the
// input pole at its original rate and the stereo side filter at the host rate.
template<bool LongDecay>
class AcousticCaptureRoomCore
{
public:
    using RoomDesign = AcousticCaptureRoomDesign;

    bool active { false };
    float currentLeft { 0.0f }, currentRight { 0.0f };

    // Default-on paraunitary feedback scatter & complementary lattice diffuser
    // (compensated by MeanDelay() for exact T30; applies on prepareWet).
    void SetUseParaunitaryScatter(bool enabled) noexcept { useParaunitaryScatter_ = enabled; }
    bool UseParaunitaryScatter() const noexcept { return useParaunitaryScatter_; }
    void SetUseComplementaryDiffuser(bool enabled) noexcept { useComplementaryDiffuser_ = enabled; }
    bool UseComplementaryDiffuser() const noexcept { return useComplementaryDiffuser_; }
    double ScatterMeanDelay() const noexcept
    {
        return activeParaunitaryScatter_
            ? paraunitaryScatter_.MeanDelay()
            : 0.0;
    }

    void prepareWet(double hostRate, double rate, int conversionDelay,
                    bool directionalReflections, bool correctedRateConversion) noexcept
    {
        prepareWetCalibrated(hostRate, rate, conversionDelay, directionalReflections, correctedRateConversion, nullptr);
    }
    void resetWet() noexcept;
    void clearWet() noexcept;
    float filterInput(float input) noexcept
    {
        if (!math::IsFinite(input))
            input = 0.0f;
        inputState += inputCoefficient * (input - inputState);
        inputState = flushFinite(inputState, 1.0e-20f);
        return inputState;
    }
    void step(float input) noexcept;
    float coherentSide(float side) noexcept;

protected:
    // The full-rate long room has one fixed geometry, filtering mode and
    // conversion delay. Every preset engine at the same rate shares its
    // energy calibration; never share filter histories between engines.
    struct Calibration { double rate {}; float lateInput {}, outputScale {}; bool scatter { false }, lattice { false }; };
    void prepareWetCalibrated(double hostRate, double rate, int conversionDelay,
                              bool directionalReflections, bool correctedRateConversion, Calibration* calibration) noexcept;
    bool directional { false };
    bool prepared { false };

private:
    friend struct AcousticCaptureRoomTestAccess; // Inspect internal delay state in low-rate regressions.

    static constexpr int tapCount = RoomDesign::kTapCount;
    static constexpr int capacityScale = LongDecay ? RoomDesign::kLongCapacityScale : 1;
    static constexpr int earlyCapacity = capacityScale * RoomDesign::kEarlyCapacity;
    static constexpr int arrivalCount = 2 * tapCount;
    static_assert(arrivalCount % 4 == 0, "arrivals are read four at a time");
    using Arrival = RoomDesign::Arrival;

    // The converter can stop driving only once the longest path is empty.
    int quietSamples { 0 }, longest { 1 }, wetWritten { 0 };
    int earlyHead { 0 }, lateDelay { 1 };
    float inputCoefficient { 1.0f }, inputState { 0.0f };
    float earlyCoefficient { 1.0f }, earlyLeft { 0.0f }, earlyRight { 0.0f };
    float lateInput { 1.0f }, outputScale { 1.0f };
    std::array<double, 5> sideHighpassCoefficients {};
    std::array<double, 2> sideHighpassState {};
    std::array<int, RoomDesign::kLineCount> lengths { 1, 1, 1, 1, 1, 1, 1, 1 }, heads {};
    std::array<float, RoomDesign::kLineCount> absorptionGain {}, absorptionPole {}, absorptionState {};
    std::array<int, 4> diffuserLengths { 1, 1, 1, 1 }, diffuserHeads {};
    std::array<int, tapCount> tapDelays {};
    std::array<float, tapCount> tapLeft {}, tapRight {};
    std::array<Arrival, tapCount> arrivalsLeft {}, arrivalsRight {};
    std::array<int, arrivalCount> arrivalOldest {};
    std::array<float, 4 * arrivalCount> arrivalWeightLanes {};
    // The first three samples repeat after the ring for contiguous cubic reads.
    std::array<float, earlyCapacity + 3> early {};
    std::array<std::array<float, capacityScale * RoomDesign::kDiffuserCapacity>, 4> diffusers {};
    std::array<std::array<float, capacityScale * RoomDesign::kLineCapacity>, RoomDesign::kLineCount> lines {};
    bool useParaunitaryScatter_ { true };
    bool paraunitaryScatterPrepared_ { false };
    bool activeParaunitaryScatter_ { false };
    bool useComplementaryDiffuser_ { true };
    bool complementaryDiffuserPrepared_ { false };
    bool activeComplementaryDiffuser_ { false };
    ParaunitaryScatter<RoomDesign::kLineCount, 3> paraunitaryScatter_ {};
    std::array<float, capacityScale * 2048> scatterStorage_ {};
    filters::ComplementaryLattice<8> inputLattice_ {};
    std::array<float, capacityScale * 1536> latticeStorage_ {};

    template<typename T>
    static T magnitude(T value) noexcept
    {
        return math::Abs(value);
    }

    static float flushFinite(float value, float threshold) noexcept
    {
        const std::uint32_t tBits = threshold > 0.0f ? math::BitsOf(threshold) : 0u;
        const std::uint32_t mag = math::BitsOf(value) & 0x7fffffffu;
        return (mag >= tBits && mag < 0x7f800000u) ? value : 0.0f;
    }

    static double flushFinite(double value, double threshold) noexcept
    {
        return math::IsFinite(value) ? math::FlushTiny(value, threshold) : 0.0;
    }
};

template<bool LongDecay>
inline void AcousticCaptureRoomCore<LongDecay>::prepareWetCalibrated(double hostRate, double rate, int conversionDelay,
                                            bool directionalReflections, bool correctedRateConversion,
                                            Calibration* calibration) noexcept
{
    directional = directionalReflections;
    paraunitaryScatterPrepared_ = paraunitaryScatter_.PrepareColorless(
        scatterStorage_.data(), scatterStorage_.size(), rate, 3);
    activeParaunitaryScatter_ = useParaunitaryScatter_ && paraunitaryScatterPrepared_;
    const double scatterMean = activeParaunitaryScatter_
        ? paraunitaryScatter_.MeanDelay()
        : 0.0;
    int latticeDelays[8] {};
    const int latticeStages = filters::ComplementaryLattice<8>::GeometricDelays(
        5.3e-3 * rate, 0.5, 8, latticeDelays);
    const std::size_t latticeReq = filters::ComplementaryLattice<8>::RequiredSamples(
        latticeDelays, latticeStages);
    complementaryDiffuserPrepared_ = latticeReq <= latticeStorage_.size();
    inputLattice_.SetGeometric(complementaryDiffuserPrepared_ ? 5.3e-3 * rate : 1.0,
                               0.5, complementaryDiffuserPrepared_ ? 8 : 0);
    activeComplementaryDiffuser_ = useComplementaryDiffuser_ && complementaryDiffuserPrepared_;
    const RoomDesign design(hostRate, rate, conversionDelay, directional, correctedRateConversion,
                            LongDecay ? RoomDesign::Decay::Long : RoomDesign::Decay::Capture,
                            scatterMean);
    sideHighpassCoefficients = design.sideHighpassCoefficients;
    tapDelays = design.tapDelays;
    tapLeft = design.tapLeft;
    tapRight = design.tapRight;
    if (directional)
    {
        arrivalsLeft = design.arrivalsLeft;
        arrivalsRight = design.arrivalsRight;
        for (int index = 0; index < arrivalCount; ++index)
        {
            const auto& arrival = index < tapCount
                ? arrivalsLeft[static_cast<std::size_t>(index)]
                : arrivalsRight[static_cast<std::size_t>(index - tapCount)];
            arrivalOldest[static_cast<std::size_t>(index)] = arrival.firstDelay + 3;
            for (int weight = 0; weight < 4; ++weight)
                arrivalWeightLanes[static_cast<std::size_t>(
                    (index / 4 * 4 + weight) * 4 + index % 4)]
                    = arrival.weights[static_cast<std::size_t>(weight)];
        }
    }
    lateDelay = design.lateDelay;
    longest = design.longest;
    diffuserLengths = design.diffuserLengths;
    lengths = design.lengths;
    absorptionPole = design.absorptionPole;
    absorptionGain = design.absorptionGain;
    inputCoefficient = design.inputCoefficient;
    earlyCoefficient = design.earlyCoefficient;
    prepared = true;
    if constexpr (LongDecay)
    {
        if (calibration && calibration->rate == rate
            && calibration->scatter == activeParaunitaryScatter_
            && calibration->lattice == activeComplementaryDiffuser_)
        {
            lateInput = calibration->lateInput;
            outputScale = calibration->outputScale;
            resetWet();
            return;
        }
    }
    // Normalise: the reflections and the late field at their share, then
    // the whole room to unit energy gain for a signal weighted as a guitar's
    // is, its power falling above 1 kHz (a one-pole's): the room keeps its
    // longest decay where that power is, so a white signal's gain would read
    // the room 6 dB quieter than a guitar hears it. The gain is a ratio of
    // energies at the room's own rate, which a host-rate signal keeps too.
    outputScale = 1.0f;
    const int length = static_cast<int>(1.4 * rate);
    const double weighting = -math::Expm1(-2.0 * RoomDesign::kPi * 1000.0 / rate);
    double weightedEnergy = 0.0;
    {
        double value = weighting;
        for (int index = 0; index < length; ++index)
        {
            weightedEnergy += value * value;
            value *= 1.0 - weighting;
        }
    }
    double earlyEnergy = 0.0, lateEnergy = 0.0;
    for (int pass = 0; pass < 2; ++pass)
    {
        resetWet();
        double energy = 0.0;
        double drive = weighting;
        // Pass 0 measures the reflections alone (no late input), pass 1 the
        // late field alone.
        const auto savedLeft = tapLeft;
        const auto savedRight = tapRight;
        if (pass == 1)
        {
            tapLeft.fill(0.0f);
            tapRight.fill(0.0f);
        }
        lateInput = pass == 1 ? 1.0f : 0.0f;
        for (int index = 0; index < length; ++index)
        {
            step(static_cast<float>(drive));
            drive *= 1.0 - weighting;
            if (drive < 1.0e-12)
                drive = 0.0;
            energy += 0.5 * (static_cast<double>(currentLeft) * currentLeft
                             + static_cast<double>(currentRight) * currentRight);
        }
        tapLeft = savedLeft;
        tapRight = savedRight;
        (pass == 0 ? earlyEnergy : lateEnergy) = energy;
    }
    lateInput = static_cast<float>(math::Sqrt(RoomDesign::kLateShare * earlyEnergy
                                              / std::max(lateEnergy, 1.0e-30)));
    outputScale = static_cast<float>(math::Sqrt(weightedEnergy / std::max(
        earlyEnergy * (1.0 + RoomDesign::kLateShare), 1.0e-30)));
    if constexpr (LongDecay)
        if (calibration)
            *calibration = { rate, lateInput, outputScale, activeParaunitaryScatter_, activeComplementaryDiffuser_ };
    resetWet();
}

template<bool LongDecay>
inline void AcousticCaptureRoomCore<LongDecay>::resetWet() noexcept
{
    heads.fill(0);
    absorptionState.fill(0.0f);
    earlyHead = 0;
    diffuserHeads.fill(0);
    inputState = 0.0f;
    earlyLeft = earlyRight = 0.0f;
    currentLeft = currentRight = 0.0f;
    sideHighpassState.fill(0.0);
    quietSamples = 0;
    wetWritten = 0;
    active = false;
    paraunitaryScatter_.Reset();
    inputLattice_.Reset();
}

template<bool LongDecay>
inline void AcousticCaptureRoomCore<LongDecay>::clearWet() noexcept
{
    for (std::size_t i = 0; i < lines.size(); ++i)
    {
        if constexpr (LongDecay)
            std::fill_n(lines[i].begin(), lengths[i], 0.0f);
        else
            lines[i].fill(0.0f);
    }
    early.fill(0.0f);
    for (std::size_t i = 0; i < diffusers.size(); ++i)
    {
        if constexpr (LongDecay)
            std::fill_n(diffusers[i].begin(), diffuserLengths[i], 0.0f);
        else
            diffusers[i].fill(0.0f);
    }
    scatterStorage_.fill(0.0f);
    latticeStorage_.fill(0.0f);
    resetWet();
}

// The Rack compiler accepts these register shuffles even on targets without
// its automatic vectorizer. Other compilers take the same scalar butterflies.
#if defined(__has_builtin) && !defined(PROTOCODUSDSP_SCALAR_LANES)
#if __has_builtin(__builtin_shufflevector)
#define PROTOCODUSDSP_CAPTURE_SHUFFLE 1
#endif
#endif
template<bool LongDecay>
inline void AcousticCaptureRoomCore<LongDecay>::step(float input) noexcept
{
    if (!prepared)
    {
        currentLeft = currentRight = 0.0f;
        active = false;
        return;
    }
    if (!math::IsFinite(input))
        input = 0.0f;
    early[static_cast<std::size_t>(earlyHead)] = input;
    if (earlyHead < 3)
        early[static_cast<std::size_t>(earlyHead + earlyCapacity)] = input;
    const bool earlyFull = wetWritten >= earlyCapacity;
    const auto delayed = [this, earlyFull] (int delay)
    {
        // The power-of-two ring maps the same signed difference without a
        // conditional wrap for each receiver interpolation tap.
        static_assert((earlyCapacity & (earlyCapacity - 1)) == 0,
                      "early reflection ring must be a power of two");
        if (!earlyFull && delay > wetWritten)
            return 0.0f;
        const auto index = static_cast<unsigned>(earlyHead - delay)
            & static_cast<unsigned>(earlyCapacity - 1);
        return early[static_cast<std::size_t>(index)];
    };
    float reflectedLeft = 0.0f;
    float reflectedRight = 0.0f;
    if (directional)
    {
#if (defined(__clang__) || defined(__GNUC__)) && !defined(PROTOCODUSDSP_SCALAR_LANES)
        if (earlyFull)
        {
        // Four arrivals at a time, one per lane: each lane is its arrival's
        // own scalar sum below, the same products added to zero in the same
        // order, so every value is the scalar one bit for bit. Its four taps
        // are one read, oldest first, turned into the four weights' columns.
        typedef float Vector __attribute__((vector_size(16), aligned(4), may_alias));
        std::array<float, arrivalCount> values;
        for (int group = 0; group < arrivalCount; group += 4)
        {
            Vector rows[4];
            for (int lane = 0; lane < 4; ++lane)
            {
                const auto index = static_cast<unsigned>(earlyHead
                    - arrivalOldest[static_cast<std::size_t>(group + lane)])
                    & static_cast<unsigned>(earlyCapacity - 1);
                __builtin_memcpy(&rows[lane], early.data() + index, sizeof(Vector));
            }
#if defined(PROTOCODUSDSP_CAPTURE_SHUFFLE)
            // The 4x4 transpose in eight shuffles rather than sixteen
            // element moves; columns[k] holds each row's lane k.
            const Vector low01 = __builtin_shufflevector(rows[0], rows[1], 0, 4, 1, 5);
            const Vector low23 = __builtin_shufflevector(rows[2], rows[3], 0, 4, 1, 5);
            const Vector high01 = __builtin_shufflevector(rows[0], rows[1], 2, 6, 3, 7);
            const Vector high23 = __builtin_shufflevector(rows[2], rows[3], 2, 6, 3, 7);
            const Vector columns[4] {
                __builtin_shufflevector(low01, low23, 0, 1, 4, 5),
                __builtin_shufflevector(low01, low23, 2, 3, 6, 7),
                __builtin_shufflevector(high01, high23, 0, 1, 4, 5),
                __builtin_shufflevector(high01, high23, 2, 3, 6, 7) };
            const auto column = [&columns] (int age) { return columns[3 - age]; };
#else
            const auto column = [&rows] (int age)
            {
                return Vector { rows[0][3 - age], rows[1][3 - age],
                                rows[2][3 - age], rows[3][3 - age] };
            };
#endif
            const auto weights = [this, group] (int age)
            {
                Vector value;
                __builtin_memcpy(&value, arrivalWeightLanes.data() + (group + age) * 4,
                                 sizeof(value));
                return value;
            };
            Vector value = 0.0f + weights(0) * column(0);
            value += weights(1) * column(1);
            value += weights(2) * column(2);
            value += weights(3) * column(3);
            __builtin_memcpy(values.data() + group, &value, sizeof(value));
        }
        for (std::size_t tap = 0; tap < tapDelays.size(); ++tap)
        {
            reflectedLeft += tapLeft[tap] * values[tap];
            reflectedRight += tapRight[tap] * values[tap + tapCount];
        }
        }
        else
        {
            const auto arrivalValue = [&delayed] (const Arrival& arrival)
            {
                float value = 0.0f;
                for (std::size_t index = 0; index < arrival.weights.size(); ++index)
                    value += arrival.weights[index]
                        * delayed(arrival.firstDelay + static_cast<int>(index));
                return value;
            };
            for (std::size_t tap = 0; tap < tapDelays.size(); ++tap)
            {
                reflectedLeft += tapLeft[tap] * arrivalValue(arrivalsLeft[tap]);
                reflectedRight += tapRight[tap] * arrivalValue(arrivalsRight[tap]);
            }
        }
#else
        const auto arrivalValue = [&delayed] (const Arrival& arrival)
        {
            float value = 0.0f;
            for (std::size_t index = 0; index < arrival.weights.size(); ++index)
                value += arrival.weights[index]
                    * delayed(arrival.firstDelay + static_cast<int>(index));
            return value;
        };
        for (std::size_t tap = 0; tap < tapDelays.size(); ++tap)
        {
            reflectedLeft += tapLeft[tap] * arrivalValue(arrivalsLeft[tap]);
            reflectedRight += tapRight[tap] * arrivalValue(arrivalsRight[tap]);
        }
#endif
    }
    else
        for (std::size_t tap = 0; tap < tapDelays.size(); ++tap)
        {
            const float value = delayed(tapDelays[tap]);
            reflectedLeft += tapLeft[tap] * value;
            reflectedRight += tapRight[tap] * value;
        }
    float late = lateInput * delayed(lateDelay);
    earlyHead = earlyHead + 1 == earlyCapacity ? 0 : earlyHead + 1;
    earlyLeft += earlyCoefficient * (reflectedLeft - earlyLeft);
    earlyRight += earlyCoefficient * (reflectedRight - earlyRight);

    const bool useLattice = activeComplementaryDiffuser_;
    const bool useScatter = activeParaunitaryScatter_;
    float diffA = 0.0f, diffB = 0.0f;
    if (useLattice)
    {
        inputLattice_.ProcessMono(late, diffA, diffB, latticeStorage_.data());
    }
    else
    {
        for (std::size_t diffuser = 0; diffuser < diffusers.size(); ++diffuser)
        {
            auto& line = diffusers[diffuser];
            int& head = diffuserHeads[diffuser];
            const float stored = (wetWritten >= diffuserLengths[diffuser])
                ? line[static_cast<std::size_t>(head)] : 0.0f;
            float written = late + RoomDesign::kDiffusion * stored;
            written = flushFinite(written, 1.0e-20f);
            line[static_cast<std::size_t>(head)] = written;
            head = head + 1 == diffuserLengths[diffuser] ? 0 : head + 1;
            late = stored - RoomDesign::kDiffusion * written;
        }
    }
    const auto diffusedInput = [diffA, diffB](std::size_t line) noexcept -> float
    {
        const float sign = ((line >> 1u) & 1u) == 0u ? 1.0f : -1.0f;
        constexpr float kA = 1.15f;
        constexpr float kB = 0.82310388f;
        const float mixed = kA * diffA + ((line & 1u) ? -kB : kB) * diffB;
        return sign * 0.35355339f * mixed;
    };
    float lateLeft = 0.0f, lateRight = 0.0f;
    bool silent;
#if defined(PROTOCODUSDSP_CAPTURE_SHUFFLE)
    typedef float Vector __attribute__((vector_size(16), aligned(4), may_alias));
    typedef std::int32_t Mask __attribute__((vector_size(16), aligned(4), may_alias));
    constexpr std::int32_t floorBits = 0x1e3ce508; // 1.0e-20f
    const auto flush20 = [] (Vector v) noexcept
    {
        const Mask bits = reinterpret_cast<Mask>(v);
        const Mask mag = bits & 0x7fffffff;
        const Mask keep = (mag >= floorBits) & (mag < 0x7f800000);
        return reinterpret_cast<Vector>(bits & keep);
    };
    const auto load4 = [] (const float* p) noexcept
    {
        Vector v;
        __builtin_memcpy(&v, p, sizeof(v));
        return v;
    };
    const auto store4 = [] (float* p, Vector v) noexcept
    {
        __builtin_memcpy(p, &v, sizeof(v));
    };
    const bool linesFull = wetWritten >= longest;
    const Vector stored0 = linesFull
        ? Vector { lines[0][static_cast<std::size_t>(heads[0])],
                   lines[1][static_cast<std::size_t>(heads[1])],
                   lines[2][static_cast<std::size_t>(heads[2])],
                   lines[3][static_cast<std::size_t>(heads[3])] }
        : Vector { wetWritten >= lengths[0] ? lines[0][static_cast<std::size_t>(heads[0])] : 0.0f,
                   wetWritten >= lengths[1] ? lines[1][static_cast<std::size_t>(heads[1])] : 0.0f,
                   wetWritten >= lengths[2] ? lines[2][static_cast<std::size_t>(heads[2])] : 0.0f,
                   wetWritten >= lengths[3] ? lines[3][static_cast<std::size_t>(heads[3])] : 0.0f };
    const Vector stored1 = linesFull
        ? Vector { lines[4][static_cast<std::size_t>(heads[4])],
                   lines[5][static_cast<std::size_t>(heads[5])],
                   lines[6][static_cast<std::size_t>(heads[6])],
                   lines[7][static_cast<std::size_t>(heads[7])] }
        : Vector { wetWritten >= lengths[4] ? lines[4][static_cast<std::size_t>(heads[4])] : 0.0f,
                   wetWritten >= lengths[5] ? lines[5][static_cast<std::size_t>(heads[5])] : 0.0f,
                   wetWritten >= lengths[6] ? lines[6][static_cast<std::size_t>(heads[6])] : 0.0f,
                   wetWritten >= lengths[7] ? lines[7][static_cast<std::size_t>(heads[7])] : 0.0f };
    const bool diffuserQuiet = useLattice
        ? (diffA == 0.0f && diffB == 0.0f && inputLattice_.IsSilent())
        : (late == 0.0f);
    silent = input == 0.0f && diffuserQuiet
        && stored0[0] == 0.0f && stored0[1] == 0.0f
        && stored0[2] == 0.0f && stored0[3] == 0.0f
        && stored1[0] == 0.0f && stored1[1] == 0.0f
        && stored1[2] == 0.0f && stored1[3] == 0.0f;
    const Vector s0 = flush20(load4(absorptionGain.data()) * stored0
        + load4(absorptionPole.data()) * load4(absorptionState.data()));
    const Vector s1 = flush20(load4(absorptionGain.data() + 4) * stored1
        + load4(absorptionPole.data() + 4) * load4(absorptionState.data() + 4));
    store4(absorptionState.data(), s0);
    store4(absorptionState.data() + 4, s1);
    lateLeft += s0[0]; lateLeft += s0[1]; lateLeft += s0[2]; lateLeft += s0[3];
    lateLeft -= s1[0]; lateLeft -= s1[1]; lateLeft -= s1[2]; lateLeft -= s1[3];
    lateRight += s0[0]; lateRight -= s0[1]; lateRight += s0[2]; lateRight -= s0[3];
    lateRight += s1[0]; lateRight -= s1[1]; lateRight += s1[2]; lateRight -= s1[3];

    if (useScatter)
    {
        float scatterWork[RoomDesign::kLineCount] {
            s0[0], s0[1], s0[2], s0[3], s1[0], s1[1], s1[2], s1[3]
        };
        paraunitaryScatter_.Process(scatterWork, scatterWork);
        silent = silent && paraunitaryScatter_.IsSilent();
        const Vector signScale = { 0.35355339f, 0.35355339f, -0.35355339f, -0.35355339f };
        for (std::size_t line = 0; line < RoomDesign::kLineCount; ++line)
        {
            const float inVal = useLattice
                ? diffusedInput(line)
                : (signScale[line & 3u] * late);
            lines[line][static_cast<std::size_t>(heads[line])]
                = flushFinite(scatterWork[line] + inVal, 1.0e-20f);
        }
    }
    else
    {
        math::Float4 h0{s0}, h1{s1};
        math::Hadamard8(h0, h1);
        Vector written0;
        Vector written1;
        if (useLattice)
        {
            const Vector in0 = { diffusedInput(0), diffusedInput(1), diffusedInput(2), diffusedInput(3) };
            const Vector in1 = { diffusedInput(4), diffusedInput(5), diffusedInput(6), diffusedInput(7) };
            written0 = flush20(h0.v + in0);
            written1 = flush20(h1.v + in1);
        }
        else
        {
            // Keep the default single multiply-add expression intact for exact FMA contraction.
            const Vector signScale = { 0.35355339f, 0.35355339f, -0.35355339f, -0.35355339f };
            const Vector lateV = { late, late, late, late };
            written0 = flush20(h0.v + signScale * lateV);
            written1 = flush20(h1.v + signScale * lateV);
        }
        lines[0][static_cast<std::size_t>(heads[0])] = written0[0];
        lines[1][static_cast<std::size_t>(heads[1])] = written0[1];
        lines[2][static_cast<std::size_t>(heads[2])] = written0[2];
        lines[3][static_cast<std::size_t>(heads[3])] = written0[3];
        lines[4][static_cast<std::size_t>(heads[4])] = written1[0];
        lines[5][static_cast<std::size_t>(heads[5])] = written1[1];
        lines[6][static_cast<std::size_t>(heads[6])] = written1[2];
        lines[7][static_cast<std::size_t>(heads[7])] = written1[3];
    }
    for (std::size_t line = 0; line < RoomDesign::kLineCount; ++line)
        heads[line] = heads[line] + 1 == lengths[line] ? 0 : heads[line] + 1;
#else
    float outputs[RoomDesign::kLineCount] {};
    const bool diffuserQuiet = useLattice
        ? (diffA == 0.0f && diffB == 0.0f && inputLattice_.IsSilent())
        : (late == 0.0f);
    silent = input == 0.0f && diffuserQuiet;
    for (std::size_t line = 0; line < RoomDesign::kLineCount; ++line)
    {
        const float stored = (wetWritten >= lengths[line])
            ? lines[line][static_cast<std::size_t>(heads[line])] : 0.0f;
        silent = silent && stored == 0.0f;
        float& state = absorptionState[line];
        state = flushFinite(absorptionGain[line] * stored + absorptionPole[line] * state, 1.0e-20f);
        outputs[line] = state;
        // Two orthogonal sign patterns, so left and right decorrelate.
        lateLeft += line < 4 ? state : -state;
        lateRight += (line & 1u) == 0u ? state : -state;
    }
    if (useScatter)
    {
        paraunitaryScatter_.Process(outputs, outputs);
        silent = silent && paraunitaryScatter_.IsSilent();
    }
    else
    {
        math::Hadamard8(outputs);
    }
    for (std::size_t line = 0; line < RoomDesign::kLineCount; ++line)
    {
        float written;
        if (useLattice)
        {
            written = flushFinite(outputs[line] + diffusedInput(line), 1.0e-20f);
        }
        else
        {
            // Keep the default single multiply-add expression intact for exact FMA contraction.
            const float sign = ((line >> 1u) & 1u) == 0u ? 1.0f : -1.0f;
            written = flushFinite(outputs[line] + sign * 0.35355339f * late, 1.0e-20f);
        }
        lines[line][static_cast<std::size_t>(heads[line])] = written;
        heads[line] = heads[line] + 1 == lengths[line] ? 0 : heads[line] + 1;
    }
#endif
    earlyLeft = flushFinite(earlyLeft, 1.0e-20f);
    earlyRight = flushFinite(earlyRight, 1.0e-20f);
    const float outL = outputScale * (earlyLeft + 0.35355339f * lateLeft);
    const float outR = outputScale * (earlyRight + 0.35355339f * lateRight);
    currentLeft = math::IsFinite(outL) ? outL : 0.0f;
    currentRight = math::IsFinite(outR) ? outR : 0.0f;
    if (wetWritten < earlyCapacity + longest)
        ++wetWritten;
    silent = silent && earlyLeft == 0.0f && earlyRight == 0.0f;
    quietSamples = silent ? quietSamples + 1 : 0;
    // Past the longest path with nothing in or out, every state is zero.
    if (quietSamples > longest + earlyCapacity)
        active = false;
}
#undef PROTOCODUSDSP_CAPTURE_SHUFFLE

template<bool LongDecay>
inline float AcousticCaptureRoomCore<LongDecay>::coherentSide(float side) noexcept
{
    if (!math::IsFinite(side))
        side = 0.0f;
    const auto& c = sideHighpassCoefficients;
    const double result = c[0] * side + sideHighpassState[0];
    const double first = c[1] * side - c[3] * result + sideHighpassState[1];
    const double second = c[2] * side - c[4] * result;
    sideHighpassState[0] = flushFinite(first, 1.0e-20);
    sideHighpassState[1] = flushFinite(second, 1.0e-20);
    // The room's source can become silent before this output filter does.
    // Keep advancing its finite tail until the same room floor clears it.
    if (sideHighpassState[0] != 0.0 || sideHighpassState[1] != 0.0)
        active = true;
    return math::IsFinite(result) ? static_cast<float>(result) : 0.0f;
}

// Wet core for callers that supply their own grid at or below 64 kHz.
class AcousticCaptureRoom : public AcousticCaptureRoomCore<false> {};

// Mono send, stereo wet return at 8..768 kHz. A whole-number divisor
// keeps the internal room grid at or below 64 kHz. The caller applies
// coherentSide() after reconstruction when the stereo path requires it.
class MultirateCaptureRoom : public AcousticCaptureRoom
{
public:
    // The legacy path averages then interpolates. Corrected conversion
    // uses a matched FIR pair and compensates its delay in the reflections.
    void Prepare(double hostRate, bool directionalReflections = false,
                 bool correctedRateConversion = false) noexcept;
    void Reset() noexcept;
    void Clear() noexcept;
    void Process(float input, float& left, float& right) noexcept;
    int Decimation() const noexcept { return decimation; }

private:
    friend struct AcousticCaptureRoomTestAccess;
    void ResetConverter() noexcept;

    // The input and reconstruction FIRs each span 64 internal samples.
    static constexpr int converterOrder = 64;
    static constexpr int maximumDecimation = 12; // through 768 kHz
    static constexpr int converterCapacity = converterOrder * maximumDecimation + 1;

    bool rateConversion { false };
    int decimation { 1 };
    float inverseDecimation { 1.0f };
    int phase { 0 };
    float accumulator { 0.0f };
    float previousLeft { 0.0f }, previousRight { 0.0f };
    int converterLength { 1 };
    int converterInputHead { 0 }, converterOutputHead { 0 };
    int converterInWritten { 0 }, converterOutWritten { 0 };
    std::array<float, converterCapacity> converterCoefficients {};
    // The room's input as doubles, written twice, converterLength apart,
    // so the newest converterLength samples are one run of memory.
    std::array<double, 2 * converterCapacity> converterInput {};
    // Each phase's float coefficients, held as doubles (exactly) to
    // multiply both outputs' doubles.
    std::array<std::array<double, converterOrder + 1>, maximumDecimation>
        converterPhases {};
    // The room's outputs, left and right side by side, as doubles. The
    // ring is written twice, a ring's length apart, so its newest
    // converterOrder + 1 pairs are always one run of memory.
    std::array<std::array<double, 2>, 2 * (converterOrder + 1)> converterStereo {};
};

inline void MultirateCaptureRoom::Prepare(double hostRate, bool directionalReflections,
                                           bool correctedRateConversion) noexcept
{
    if (!math::IsFinite(hostRate) || hostRate <= 0.0)
        hostRate = 48000.0;
    hostRate = std::clamp(hostRate, 8000.0, maximumDecimation * RoomDesign::kMaximumRate);
    converterLength = 1;
    rateConversion = correctedRateConversion;
    decimation = std::max(1, static_cast<int>(math::Ceil(hostRate / RoomDesign::kMaximumRate)));
    inverseDecimation = 1.0f / static_cast<float>(decimation);
    const double rate = hostRate / decimation;
    const int conversionDelay = rateConversion && decimation > 1 ? converterOrder : 0;
    if (conversionDelay != 0)
    {
        // A passband through 3/8 of the internal rate, and at least 75 dB
        // rejection from its Nyquist onwards. Each Blackman-windowed FIR
        // contributes 32 grid samples of delay, offset in the wet design.
        converterLength = converterOrder * decimation + 1;
        const int order = converterLength - 1;
        const double cutoff = 0.4375 / decimation;
        double sum = 0.0;
        for (int index = 0; index <= order; ++index)
        {
            const double offset = index - 0.5 * order;
            const double window = 0.42 - 0.5 * math::Cos(2.0 * RoomDesign::kPi * index / order)
                + 0.08 * math::Cos(4.0 * RoomDesign::kPi * index / order);
            const double sinc = offset == 0.0 ? 2.0 * cutoff
                : math::Sin(2.0 * RoomDesign::kPi * cutoff * offset) / (RoomDesign::kPi * offset);
            const double coefficient = window * sinc;
            converterCoefficients[static_cast<std::size_t>(index)]
                = static_cast<float>(coefficient);
            sum += coefficient;
        }
        for (int index = 0; index <= order; ++index)
            converterCoefficients[static_cast<std::size_t>(index)]
                = static_cast<float>(converterCoefficients[static_cast<std::size_t>(index)] / sum);
        for (int part = 0; part < decimation; ++part)
        {
            auto& coefficients = converterPhases[static_cast<std::size_t>(part)];
            coefficients.fill(0.0);
            double phaseSum = 0.0;
            for (int index = part; index <= order; index += decimation)
                phaseSum += converterCoefficients[static_cast<std::size_t>(index)];
            // Normalize each branch independently for phase-independent DC gain.
            for (int index = part; index <= order; index += decimation)
                coefficients[static_cast<std::size_t>(index / decimation)]
                    = static_cast<float>(converterCoefficients[static_cast<std::size_t>(index)] / phaseSum);
        }
    }
    prepareWet(hostRate, rate, conversionDelay, directionalReflections, rateConversion);
    ResetConverter();
}

inline void MultirateCaptureRoom::Reset() noexcept
{
    resetWet();
    ResetConverter();
}

inline void MultirateCaptureRoom::Clear() noexcept
{
    clearWet();
    converterInput.fill(0.0);
    for (auto& pair : converterStereo)
        pair = { 0.0, 0.0 };
    ResetConverter();
}

inline void MultirateCaptureRoom::ResetConverter() noexcept
{
    phase = 0;
    accumulator = 0.0f;
    previousLeft = previousRight = 0.0f;
    converterInputHead = converterOutputHead = 0;
    converterInWritten = converterOutWritten = 0;
}

inline void MultirateCaptureRoom::Process(float input, float& left, float& right) noexcept
{
    if (!prepared)
    {
        left = right = 0.0f;
        return;
    }
    if (!math::IsFinite(input))
        input = 0.0f;
    // A room that has rung out holds exact zeros everywhere, so silence in
    // is silence out without running it.
    if (!active && input == 0.0f)
    {
        left = right = 0.0f;
        return;
    }
    active = true;
    if (rateConversion && decimation > 1)
    {
        converterInput[static_cast<std::size_t>(converterInputHead)]
            = converterInput[static_cast<std::size_t>(converterInputHead + converterLength)]
            = input;
        if (phase == 0)
        {
            // The newest sample first: coefficient k takes the sample k old.
            const double* samples = converterInput.data() + converterInputHead + converterLength;
            const bool inFull = converterInWritten >= converterLength;
            // Preserve the four-way reduction and the original float
            // coefficient rounding. The float products are exact in double.
            const auto tap = [&] (int coefficient)
            {
                if (!inFull && coefficient > converterInWritten)
                    return 0.0;
                return static_cast<double>(converterCoefficients[static_cast<std::size_t>(coefficient)])
                    * samples[-coefficient];
            };
            double sum0 = 0.0, sum1 = 0.0, sum2 = 0.0, sum3 = 0.0;
            int coefficient = 0;
            for (; coefficient + 3 < converterLength; coefficient += 4)
            {
                sum0 += tap(coefficient);
                sum1 += tap(coefficient + 1);
                sum2 += tap(coefficient + 2);
                sum3 += tap(coefficient + 3);
            }
            for (; coefficient < converterLength; ++coefficient)
                sum0 += tap(coefficient);
            const double filtered = (sum0 + sum1) + (sum2 + sum3);
            step(filterInput(static_cast<float>(filtered)));
            converterOutputHead = converterOutputHead == converterOrder
                ? 0 : converterOutputHead + 1;
            converterStereo[static_cast<std::size_t>(converterOutputHead)]
                = converterStereo[static_cast<std::size_t>(converterOutputHead
                                                           + converterOrder + 1)]
                = { currentLeft, currentRight };
            if (converterOutWritten < converterOrder + 1)
                ++converterOutWritten;
        }
        converterInputHead = converterInputHead + 1 == converterLength
            ? 0 : converterInputHead + 1;
        if (converterInWritten < converterLength)
            ++converterInWritten;
        const auto& coefficients = converterPhases[static_cast<std::size_t>(phase)];
        // Index the outer ring before loading the two channels. Pointer
        // arithmetic on one inner pair cannot reach an adjacent pair.
        const auto newest = static_cast<std::size_t>(converterOutputHead + converterOrder + 1);
        const bool outFull = converterOutWritten >= converterOrder + 1;
        const auto tap = [&] (std::size_t coefficient)
        {
            if (!outFull && static_cast<int>(coefficient) >= converterOutWritten)
                return math::Double2::Splat(0.0);
            return math::Double2::Splat(coefficients[coefficient])
                * math::Double2::Load(converterStereo[newest - coefficient].data());
        };
        math::Double2 even = math::Double2::Splat(0.0);
        math::Double2 odd = math::Double2::Splat(0.0);
        std::size_t coefficient = 0;
        for (; coefficient + 1 < coefficients.size(); coefficient += 2)
        {
            even += tap(coefficient);
            odd += tap(coefficient + 1);
        }
        for (; coefficient < coefficients.size(); ++coefficient)
            even += tap(coefficient);
        const math::Double2 sum = even + odd;
        left = static_cast<float>(sum[0]);
        right = static_cast<float>(sum[1]);
        phase = phase + 1 == decimation ? 0 : phase + 1;
        return;
    }
    accumulator += filterInput(input);
    if (++phase >= decimation)
    {
        phase = 0;
        previousLeft = currentLeft;
        previousRight = currentRight;
        step(accumulator * inverseDecimation);
        accumulator = 0.0f;
    }
    // Across a decimated step the output moves linearly to the new sample.
    const float share = static_cast<float>(phase + 1) * inverseDecimation;
    left = previousLeft + share * (currentLeft - previousLeft);
    right = previousRight + share * (currentRight - previousRight);
}

} // namespace protocodus::dsp::reverbs
