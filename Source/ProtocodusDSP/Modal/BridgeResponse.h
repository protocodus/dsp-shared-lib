#pragma once

// Frequency-domain companion to BridgeMobility. Observe the motion at a
// string contact without advancing the time-domain bridge or its histories.

#include "ProtocodusDSP/Modal/BridgeMobility.h"

#include <array>
#include <cstddef>
#include <limits>
#include <type_traits>

namespace protocodus::dsp::modal {

struct BridgePortMobility
{
    math::Complex normal {}, transfer {}, parallel {};
    bool valid = false;
};

// The primary modes use the measured complex response in order. Additional
// modes use one real division per pole and accumulate separately. Blend sets
// the prewarp and extra-mode precision. Port controls the squared lever arms
// and rounding at the output, independently of the blend.
template <std::size_t Capacity, class Blend = double, class Port = double>
struct BridgeResponse
{
    static_assert(Capacity > 0 && Capacity <= std::numeric_limits<int>::max());
    static_assert(std::is_same_v<Blend, float> || std::is_same_v<Blend, double>);
    static_assert(std::is_same_v<Port, float> || std::is_same_v<Port, double>);

    struct Mode
    {
        float omega = 0.0f, damping = 0.0f;
        float heave = 0.0f, cross = 0.0f, rock = 0.0f;
    };

    std::array<Mode, Capacity> modes {};
    int count = 0, ordered = 0;
    float scale = 1.0f;
    bool plate = false;
    float plateOmega = 0.0f, plateDamping = 0.0f, plateWeight = 0.0f, plateRock = 0.0f;

    // Rebuilding only changes the used prefix.
    void Begin(float level) noexcept
    {
        count = ordered = 0;
        scale = math::IsFinite(level) ? level : 0.0f;
        plate = false;
    }

    static MobilityPrototype Prewarp(float frequency, float q, float rate) noexcept
    {
        if (!(frequency > 0.0f && frequency < 0.5f * rate && q > 0.0f)
            || !math::IsFinite(rate) || !math::IsFinite(q))
            return {};
        const auto angle = static_cast<float>(math::kPi) * frequency / rate;
        const float omega = static_cast<float>(2.0f * rate * static_cast<Blend>(math::Tan(angle)));
        return {omega, omega / (2.0f * q)};
    }

    // Add primary modes first, then any parallel contributions. The two
    // groups retain independent accumulation orders even when vectorized.
    bool Add(MobilityPrototype pole, float heave, float cross, float rock, bool primary) noexcept
    {
        if (static_cast<std::size_t>(count) >= Capacity || (primary && ordered != count)
            || !Storable(pole) || !math::IsFinite(heave)
            || !math::IsFinite(cross) || !math::IsFinite(rock))
            return false;
        modes[static_cast<std::size_t>(count++)] = {static_cast<float>(pole.omega),
            static_cast<float>(pole.damping), heave, cross, rock};
        if (primary)
            ordered = count;
        return true;
    }

    // An optional uncoupled plate floor, possibly prepared at another rate.
    void SetPlate(MobilityPrototype pole, float heave, float rock) noexcept
    {
        plate = Storable(pole) && (heave > 0.0f || rock > 0.0f)
            && math::IsFinite(heave * scale) && math::IsFinite(rock * scale);
        if (!plate)
            return;
        plateOmega = static_cast<float>(pole.omega);
        plateDamping = static_cast<float>(pole.damping);
        plateWeight = heave * scale;
        plateRock = rock * scale;
    }

    // Project the symmetric heave/rock matrix onto normal (1, arm) and
    // parallel (0, -height) directions. Both dimensions are normalized by
    // half the saddle width. The port sees a freely moving bridge.
    [[nodiscard]] BridgePortMobility Evaluate(float frequency, float rate,
                                               float arm, float height) const noexcept
    {
        if (!(frequency > 0.0f && rate > 0.0f) || !math::IsFinite(frequency)
            || !math::IsFinite(rate) || !math::IsFinite(arm) || !math::IsFinite(height))
            return {};
        const float angle = 2.0f * static_cast<float>(math::kPi) * frequency / rate;
        const double w = static_cast<double>(2.0f * rate) * math::Tan(0.5 * angle);
        const double k = static_cast<double>(scale) * w;
        math::Complex heave {}, cross {}, rock {};
        for (int i = 0; i < ordered; ++i)
        {
            const auto& m = modes[static_cast<std::size_t>(i)];
            const double omega = m.omega;
            const auto shape = PrimaryShape(w, k, omega, m.damping);
            heave += m.heave * shape;
            cross += m.cross * shape;
            rock += m.rock * shape;
        }
        if (ordered < count)
            AddBlend(static_cast<Blend>(w), heave, cross, rock);
        if (plate)
        {
            const double omega = plateOmega;
            const auto shape = PrimaryShape(w, w, omega, plateDamping);
            heave += plateWeight * shape;
            rock += plateRock * shape;
        }
        const auto rounded = [](math::Complex z) noexcept {
            return math::Complex(static_cast<Port>(z.Real()), static_cast<Port>(z.Imag()));
        };
        BridgePortMobility result;
        result.normal = rounded(heave + 2.0 * arm * cross + (static_cast<Port>(arm) * arm) * rock);
        if (height != 0.0f)
        {
            result.transfer = rounded(-static_cast<double>(height) * (cross + arm * rock));
            result.parallel = rounded((static_cast<Port>(height) * height) * rock);
        }
        result.valid = true;
        return result;
    }

private:
    static bool Storable(MobilityPrototype p) noexcept
    {
        constexpr double low = std::numeric_limits<float>::min();
        constexpr double high = std::numeric_limits<float>::max();
        return p.omega >= low && p.omega <= high && p.damping >= low && p.damping <= high;
    }

    // Smith division from math::Complex specialized to a pure imaginary
    // numerator. Keep the two divisions in the same order as the complex
    // reference, even close to a pole where the imaginary term dominates.
    static math::Complex PrimaryShape(double w, double k, double omega, double damping) noexcept
    {
        const double a = omega * omega - w * w;
        const double b = 2.0 * damping * w;
        const bool realDominates = math::Abs(a) >= math::Abs(b);
        const double major = realDominates ? a : b;
        const double minor = realDominates ? b : a;
        const double ratio = minor / major;
        const double divisor = major + minor * ratio;
        const double product = k * ratio;
        return {(realDominates ? product : k) / divisor, (realDominates ? k : product) / divisor};
    }

    // At s = jw, j*k / (a + j*b) = k*(b + j*a) / (a*a + b*b).
    template <class T>
    static void Shape(T w, T k, T omega, T damping, T& re, T& im) noexcept
    {
        const T a = omega * omega - w * w;
        const T b = Blend(2) * damping * w;
        const T gain = k / (a * a + b * b);
        re = gain * b;
        im = gain * a;
    }

    void AddBlend(Blend w, math::Complex& heave, math::Complex& cross, math::Complex& rock) const noexcept
    {
        const Blend k = scale * w;
        Blend hr = 0, hi = 0, cr = 0, ci = 0, rr = 0, ri = 0;
        const auto accumulate = [&](const Mode& m, Blend re, Blend im) noexcept {
            hr += m.heave * re;
            hi += m.heave * im;
            cr += m.cross * re;
            ci += m.cross * im;
            rr += m.rock * re;
            ri += m.rock * im;
        };
        int i = ordered;
#if defined(PROTOCODUSDSP_VECTOR_LANES)
        using Vector = std::conditional_t<std::is_same_v<Blend, float>, math::Float4, math::Double2>;
        constexpr int width = sizeof(Vector) / sizeof(Blend);
        for (; i + width <= count; i += width)
        {
            const auto* m = modes.data() + i;
            typename Vector::Lanes omega {}, damping {}, re {}, im {};
            for (int j = 0; j < width; ++j)
            {
                omega[j] = m[j].omega;
                damping[j] = m[j].damping;
            }
            Shape(Vector::Splat(w).v, Vector::Splat(k).v, omega, damping, re, im);
            for (int j = 0; j < width; ++j)
                accumulate(m[j], re[j], im[j]);
        }
#endif
        for (; i < count; ++i)
        {
            const auto& m = modes[static_cast<std::size_t>(i)];
            Blend re, im;
            Shape(w, k, static_cast<Blend>(m.omega), static_cast<Blend>(m.damping), re, im);
            accumulate(m, re, im);
        }
        heave += math::Complex(hr, hi);
        cross += math::Complex(cr, ci);
        rock += math::Complex(rr, ri);
    }
};

} // namespace protocodus::dsp::modal
