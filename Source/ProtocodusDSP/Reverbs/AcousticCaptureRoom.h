#pragma once

// The control-rate design of the 5.2 x 4.1 x 2.7 m room shared by Acustra and
// Aculele. Ten image paths reach a spaced cardioid pair. Eight prime-length
// feedback lines and four allpasses describe the diffuse field. Each engine
// packs this design into its existing delay-line, SIMD and converter layout.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

namespace protocodus::dsp::reverbs {

struct AcousticCaptureRoomDesign
{
    static constexpr int kTapCount = 10;
    static constexpr int kLineCount = 8;
    static constexpr int kLineCapacity = 4096;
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

    // rate is the internal rate after integer decimation (at most kMaximumRate).
    // conversionDelay is the round-trip converter latency in internal samples.
    AcousticCaptureRoomDesign(double hostRate, double rate, int conversionDelay,
                              bool directionalReflections, bool correctedRateConversion) noexcept
    {
        // A fixed, gentle narrowing of the room below 150 Hz. Design at the
        // host rate because the side is observed after reconstruction. This
        // leaves the accepted room's feedback, diffusion and arrivals intact.
        const double sideK = std::tan(kPi * 150.0 / hostRate);
        const double sideNorm = 1.0 / (1.0 + std::sqrt(2.0) * sideK + sideK * sideK);
        sideHighpassCoefficients = { sideNorm, -2.0 * sideNorm, sideNorm,
            2.0 * (sideK * sideK - 1.0) * sideNorm,
            (1.0 - std::sqrt(2.0) * sideK + sideK * sideK) * sideNorm };
        const auto samples = [rate] (float milliseconds)
        {
            return static_cast<int>(std::lround(static_cast<double>(milliseconds)
                                                * 1.0e-3 * rate));
        };
        for (std::size_t tap = 0; tap < roomTaps.size(); ++tap)
        {
            tapDelays[tap] = std::clamp(samples(roomTaps[tap].milliseconds)
                                          - conversionDelay, 1, kEarlyCapacity - 1);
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
            const double directDistance = std::sqrt(0.10 * 0.10 + 0.32 * 0.32);
            const double directivity = 0.5 * (1.0 + 0.32 / directDistance);
            for (std::size_t tap = 0; tap < images.size(); ++tap)
                for (int channel = 0; channel < 2; ++channel)
                {
                    const auto& source = images[tap];
                    const double dx = source.x - (channel == 0 ? 2.2 : 2.4);
                    const double dy = source.y - 1.82;
                    const double dz = source.z - 0.95;
                    const double distance = std::sqrt(dx * dx + dy * dy + dz * dz);
                    const double delay = std::clamp((distance - directDistance) / 343.0
                        * rate - conversionDelay, 2.0, static_cast<double>(kEarlyCapacity - 3));
                    auto& arrival = channel == 0 ? arrivalsLeft[tap] : arrivalsRight[tap];
                    const int integral = static_cast<int>(std::floor(delay));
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
                               1, kEarlyCapacity - 1);
        longest = lateDelay;
        for (std::size_t diffuser = 0; diffuser < diffuserLengths.size(); ++diffuser)
        {
            int length = std::clamp(samples(roomDiffuserMilliseconds[diffuser]), 2,
                                    kDiffuserCapacity - 1);
            while (!roomPrime(length) && length < kDiffuserCapacity - 1)
                ++length;
            diffuserLengths[diffuser] = length;
            longest += length;
        }
        for (std::size_t line = 0; line < lengths.size(); ++line)
        {
            // Each line a prime number of samples, so no two share a period.
            int length = std::clamp(samples(roomLineMilliseconds[line]), 2,
                                    kLineCapacity - 1);
            while (!roomPrime(length) && length < kLineCapacity - 1)
                ++length;
            lengths[line] = length;
            longest = std::max(longest, length + lateDelay + diffuserLengths[0]
                               + diffuserLengths[1] + diffuserLengths[2] + diffuserLengths[3]);
            const double perLow = std::pow(10.0, -3.0 * length / (roomLowSeconds * rate));
            double pole;
            if (rate == roomReferenceRate)
            {
                // Keep the chosen reference room bit for bit, including its
                // per-line decay spread and the normalisation measured below.
                const double perHigh = std::pow(10.0,
                    -3.0 * length / (roomNyquistSeconds * rate));
                pole = (perLow - perHigh) / (perLow + perHigh);
            }
            else
            {
                int referenceLength = static_cast<int>(std::lround(
                    static_cast<double>(roomLineMilliseconds[line])
                        * 1.0e-3 * roomReferenceRate));
                while (!roomPrime(referenceLength))
                    ++referenceLength;
                const double referenceLow = std::pow(10.0,
                    -3.0 * referenceLength / (roomLowSeconds * roomReferenceRate));
                const double referenceHigh = std::pow(10.0,
                    -3.0 * referenceLength / (roomNyquistSeconds * roomReferenceRate));
                const double referencePole = (referenceLow - referenceHigh)
                                          / (referenceLow + referenceHigh);
                const double frequency = std::min(roomAbsorptionFrequency, 0.25 * rate);
                const double referenceCosine = std::cos(2.0 * kPi
                    * frequency / roomReferenceRate);
                const double referenceMagnitude = referenceLow * (1.0 - referencePole)
                    / std::sqrt(1.0 - 2.0 * referencePole * referenceCosine
                                + referencePole * referencePole);
                // A line's attenuation is accumulated once per delay. Match
                // its physical decay time, including prime rounding of both
                // delays, rather than copying a gain per circulation.
                const double periodRatio = (length / rate)
                    / (referenceLength / roomReferenceRate);
                const double relativeMagnitude = std::pow(referenceMagnitude, periodRatio)
                                               / perLow;
                const double ratio = relativeMagnitude * relativeMagnitude;
                const double cosine = std::cos(2.0 * kPi * frequency / rate);
                // ratio = (1-p)^2 / (1-2p*cos(w)+p^2). The smaller root
                // below avoids subtracting nearly equal positive numbers.
                const double a = 1.0 - ratio * cosine;
                const double b = 1.0 - ratio;
                pole = b / (a + std::sqrt(std::max(0.0, a * a - b * b)));
            }
            absorptionPole[line] = static_cast<float>(pole);
            absorptionGain[line] = static_cast<float>(perLow * (1.0 - pole));
        }
        // The established 9 kHz room pole belongs to the room's own grid. The
        // converter handles host-band anti-aliasing independently of that colour.
        inputCoefficient = static_cast<float>(-std::expm1(-2.0 * kPi * 9000.0
            / (correctedRateConversion ? rate : hostRate)));
        earlyCoefficient = static_cast<float>(-std::expm1(-2.0 * kPi
                                                          * std::min(6500.0, 0.4 * rate) / rate));
    }

private:
    static constexpr double kPi = 3.141592653589793238462643383279502884;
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

} // namespace protocodus::dsp::reverbs
