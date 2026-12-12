#pragma once

// Longitudinal waves excited by the change in transverse string stretch.
// The string model integrates its own spatial cells. This ring runs at the
// host rate, including at a cell spacing of more than one sample.

#include "ProtocodusDSP/Filters/Thiran.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>

namespace protocodus::dsp::filters {

struct AxialString
{
    float length;       // speaking length, m
    float tension;      // N
    double linearMass;  // kg/m
    double rigidity;    // EA, N
    float excursion;    // metres per unit displacement
    float loss;         // loss angle
};

enum class AxialTuning { Iterative, ExactSingleMode };

struct AxialWave
{
    static constexpr int ringSize = 1024;
    int stride { 1 };
    int writeIndex { 0 };
    int ringDelay { 1 };
    bool banded { false };
    float roundTrip { 1.0f };
    float stretchScale { 0.0f };
    float thiran { 0.0f };
    float lossGain { 0.0f }, lossPole { 0.0f };
    float thiranY1 { 0.0f }, lossY1 { 0.0f };
    float force { 0.0f }; // N at the saddle, before output filtering
    // Four low-pass sections in transposed direct form II, b0 b1 b2 a1 a2.
    std::array<std::array<float, 5>, 4> band {};
    std::array<std::array<float, 2>, 4> bandState {};
    std::array<float, ringSize> ring {};

    // Retune without disturbing the ringing state. A zero leak limit disables
    // the static decay constraint. Invalid geometry leaves the design intact.
    bool Design(double rate, const AxialString& string, bool waves,
                AxialTuning tuning = AxialTuning::ExactSingleMode,
                double maxStaticSeconds = 0.1) noexcept
    {
        if (!(rate > 0.0 && string.length > 0.0f && string.linearMass > 0.0
              && string.rigidity > 0.0 && maxStaticSeconds >= 0.0)
            || !math::IsFinite(string.loss) || !math::IsFinite(maxStaticSeconds))
            return false;
        const double length = string.length;
        const double speed = math::Sqrt(string.rigidity / string.linearMass);
        const double fundamental = speed / (2.0 * length);
        const double period = rate / fundamental;
        const double cutoff = std::min(fundamental, 5000.0);
        const double spacing = rate / (2.0 * cutoff);
        // Keep the delay in the ring and bound the angle and integer casts
        // even for invalid physical inputs. A mode can be above Nyquist.
        if (!(period >= 0.001 && period <= ringSize - 3 && spacing <= ringSize))
            return false;
        const double beta = 0.5 * (string.rigidity - string.tension);
        const double displacement = string.excursion;
        const double perStretch = displacement * displacement / (2.0 * length);
        const double scale = (waves ? beta * rate / speed : beta / (2.0 * length))
                           * perStretch;
        if (!(math::Abs(scale) <= std::numeric_limits<float>::max()))
            return false;

        stride = std::max(1, static_cast<int>(math::Floor(spacing)));
        banded = stride > 1;
        if (banded)
            DesignBand(2.0 * math::kPi * 2.0 * cutoff / rate);
        roundTrip = static_cast<float>(period);
        stretchScale = static_cast<float>(scale);
        const double eta = std::max(static_cast<double>(string.loss), 0.0);
        if (!waves)
        {
            // Uniform stretch, with the drift removed at mode one's decay.
            lossPole = static_cast<float>(math::Exp(-math::kPi * eta * fundamental / rate));
            lossGain = 0.0f;
            return true;
        }

        const double omega = 2.0 * math::kPi * fundamental / rate;
        double sine, cosine;
        math::SinCos(omega, sine, cosine);
        const double pole = DesignLoss(omega, cosine, eta, fundamental, maxStaticSeconds);
        if (tuning == AxialTuning::ExactSingleMode
            && 2.0 * omega >= math::kPi && omega < math::kPi)
        {
            // Only the first mode fits, with scalar loss. Choose at least two
            // whole samples so the residual phase does not exceed pi.
            const int whole = std::max(2, static_cast<int>(math::Floor(period - 0.5)));
            const double phase = (period - whole) * omega;
            const float a = static_cast<float>(math::Sin(0.5 * (omega - phase))
                / math::Sin(0.5 * (omega + phase)));
            // A rounded pole at unity becomes a plain one-sample delay.
            ringDelay = a < 1.0f ? whole : whole - 1;
            thiran = a < 1.0f ? a : 0.0f;
            return true;
        }
        // Refine the allpass at the fundamental, including the loss delay.
        const double lossDelay = math::Atan2(pole * sine, 1.0 - pole * cosine) / omega;
        const double target = std::clamp(period - lossDelay, 1.5,
                                         static_cast<double>(ringSize - 3));
        ringDelay = std::max(1, static_cast<int>(math::Floor(target - 0.5)));
        double fraction = target - ringDelay;
        for (int i = 0; i < 4; ++i)
        {
            const double a = Thiran1Coefficient(fraction);
            const double numerator = math::Atan2(-sine, a + cosine);
            const double denominator = math::Atan2(-a * sine, 1.0 + a * cosine);
            const double delay = -(numerator - denominator) / omega;
            fraction = std::clamp(fraction + (target - ringDelay - delay), 0.25, 1.75);
        }
        thiran = static_cast<float>(Thiran1Coefficient(fraction));
        return true;
    }

    // Supply the change in scaled stretch at every sample. Engines which
    // already control denormals can retain their unrestricted decay tail.
    template <bool FlushTiny = true>
    float Process(float input, bool waves) noexcept
    {
        const auto store = [](float value) noexcept
        {
            if constexpr (FlushTiny)
                if ((math::BitsOf(value) & 0x7fffffffu) < 0x0da24260u) // 1e-30
                    return 0.0f;
            return value;
        };
        if (waves)
        {
            constexpr int mask = ringSize - 1;
            const auto head = static_cast<std::size_t>(writeIndex);
            const auto read = head - static_cast<std::size_t>(ringDelay);
            const float allpass = thiran * (ring[read & mask] - thiranY1)
                                + ring[(read - 1) & mask];
            thiranY1 = store(allpass);
            lossY1 = store(lossGain * allpass + lossPole * lossY1);
            force = input + lossY1;
            ring[head] = force;
            writeIndex = (writeIndex + 1) & mask;
        }
        else
            force = store(input + lossPole * force);

        // Filter after the ring so a change of delay is band-limited too.
        float output = force;
        if (banded)
        {
#if defined(__clang__)
#pragma unroll
#endif
            for (std::size_t i = 0; i < band.size(); ++i)
            {
                const auto& c = band[i];
                auto& z = bandState[i];
                const float y = c[0] * output + z[0];
                z[0] = c[1] * output - c[3] * y + z[1];
                z[1] = c[2] * output - c[4] * y;
                // Truncating only one state can sustain a tiny limit cycle
                // in the high-Q section. Retire both coordinates together.
                if constexpr (FlushTiny)
                    if (math::Abs(z[0]) < 1.e-30f && math::Abs(z[1]) < 1.e-30f)
                        z = {};
                output = y;
            }
        }
        return output;
    }

private:
    void DesignBand(double omega) noexcept
    {
        double sine, cosine;
        math::SinCos(omega, sine, cosine);
        constexpr double quality[] { 0.50979557910415918, 0.60134488693504529,
                                     0.89997622313641570, 2.5629154477415059 };
        for (std::size_t i = 0; i < band.size(); ++i)
        {
            const double alpha = sine / (2.0 * quality[i]);
            const double norm = 1.0 / (1.0 + alpha);
            const double edge = 0.5 * (1.0 - cosine) * norm;
            band[i] = { static_cast<float>(edge), static_cast<float>(2.0 * edge),
                        static_cast<float>(edge), static_cast<float>(-2.0 * cosine * norm),
                        static_cast<float>((1.0 - alpha) * norm) };
        }
    }

    double DesignLoss(double omega, double cosine, double eta, double fundamental,
                      double maxStaticSeconds) noexcept
    {
        // Match |b/(1-a z^-1)|^2 to exp(-2 pi m eta) at modes m=1,2.
        // The quadratic's roots are reciprocal. Use the smaller stable root.
        const double r1 = math::Exp(-2.0 * math::kPi * eta);
        const double r2 = math::Exp(-4.0 * math::kPi * eta);
        double pole = 0.0;
        if (2.0 * omega < math::kPi && r1 > r2)
        {
            const double p = r1 * cosine - r2 * math::Cos(2.0 * omega);
            const double q = r1 - r2;
            const double discriminant = p * p - q * q;
            if (discriminant > 0.0)
                pole = (p - math::Sqrt(discriminant)) / q;
            if (!(math::Abs(pole) < 1.0))
                pole = 0.0;
        }
        double gain = math::Sqrt(r1 * (1.0 - 2.0 * pole * cosine + pole * pole));
        // A stable filter can still amplify a closed loop. Check the peak
        // b/(1-|a|) with the actual stored floats as well as in double.
        const double a = static_cast<float>(pole);
        const double b = static_cast<float>(gain);
        if (!(gain < 1.0 - math::Abs(pole))
            || !(math::Abs(a) + math::Abs(b) < 1.0)
            || (maxStaticSeconds > 0.0
                && !(fundamental * (1.0 - b / (1.0 - a)) * maxStaticSeconds >= 1.0)))
        {
            // Scalar fallback retains the first mode and drops the second.
            pole = 0.0;
            gain = math::Sqrt(r1);
        }
        lossPole = static_cast<float>(pole);
        lossGain = static_cast<float>(gain);
        return pole;
    }
};

} // namespace protocodus::dsp::filters
