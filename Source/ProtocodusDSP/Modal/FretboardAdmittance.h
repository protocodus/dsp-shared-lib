#pragma once

#include "ProtocodusDSP/Filters/Biquad.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/LinearAlgebra.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <array>
#include <cstddef>

namespace protocodus::dsp::modal {

// -----------------------------------------------------------------------------
// Yielding fretboard / neck modal admittance solver
// -----------------------------------------------------------------------------
// Models a finite bank of structural wood/neck resonances at the string
// bearings (frets / nut):
//   - Cached-inverse fast path: forms M = C Z C^T and caches A^-1 = (I + B M)^-1
//     and G = A^-1 B C whenever fret positions or impedances change, then runs
//     a Float4 SIMD per-sample update (from Basstra BassNeck, BassString.cpp).
//   - Continuous coupling path: BeginContinuous() / Arrive() / MoveContinuous()
//     / VelocityAt() solves (I + B load) w = rhs directly each sample when
//     string contact coordinates move continuously (from Electry StratBody.h).
//   - NeckPhaseDelay(): analytical bilinear-warped fret reflection phase delay
//     for loop-length tuning compensation (from Basstra BassString.cpp).

struct NeckResonanceSpec
{
    double hz = 200.0;
    double q = 8.0;
};

// Phase delay (samples) introduced by a yielding fret termination with
// reflection coefficient (1 - Z*Y) / (1 + Z*Y) (inverted), evaluated at
// digital angular frequency `omega` (rad/sample) through each mode's
// bilinear-warped analog admittance Y_k(s).
inline double NeckPhaseDelay(double omega,
                             double sampleRate,
                             double characteristicImpedance,
                             const NeckResonanceSpec* resonances,
                             const double* conductances,
                             std::size_t modeCount) noexcept
{
    if (!math::IsFinite(omega) || omega <= 1.0e-12 || omega >= math::kPi - 1.0e-9
        || !math::IsFinite(sampleRate) || sampleRate <= 1.0
        || !math::IsFinite(characteristicImpedance) || characteristicImpedance <= 0.0
        || resonances == nullptr || conductances == nullptr || modeCount == 0)
    {
        return 0.0;
    }

    const double tanHalfOmega = math::Tan(0.5 * omega);
    double zyRe = 0.0;
    double zyIm = 0.0;
    for (std::size_t k = 0; k < modeCount; ++k)
    {
        const double hz = resonances[k].hz;
        const double q = resonances[k].q;
        const double g = conductances[k];
        if (!math::IsFinite(hz) || hz <= 0.0 || hz >= 0.495 * sampleRate
            || !math::IsFinite(q) || q <= 0.0
            || !math::IsFinite(g) || g <= 0.0)
        {
            continue;
        }
        const double w = math::kTwoPi * hz;
        const double c = w / math::Tan(w / (2.0 * sampleRate));
        const double bandwidth = w / q;
        const double at = c * tanHalfOmega;
        // Y = G * b * j*at / (w^2 - at^2 + j*b*at)
        const double re = w * w - at * at;
        const double im = bandwidth * at;
        const double denom = re * re + im * im;
        if (denom > 0.0)
        {
            const double scale = characteristicImpedance * g * bandwidth * at / denom;
            zyRe += scale * im;
            zyIm += scale * re;
        }
    }
    const double phase = math::Atan2(-zyIm, 1.0 - zyRe) - math::Atan2(zyIm, 1.0 + zyRe);
    return -phase / omega;
}

template <std::size_t ModeCount = 4, std::size_t StringSlots = 4>
class FretboardAdmittance
{
public:
    static_assert(ModeCount >= 1 && ModeCount <= 16, "ModeCount must be in [1, 16]");
    static_assert(StringSlots >= 1 && StringSlots <= 16, "StringSlots must be in [1, 16]");

    static constexpr std::size_t kModeCount = ModeCount;
    static constexpr std::size_t kStringSlots = StringSlots;

    using PortVector = std::array<float, ModeCount>;

    void Prepare(double sampleRate, const std::array<NeckResonanceSpec, ModeCount>& specs) noexcept
    {
        const double fs = (math::IsFinite(sampleRate) && sampleRate > 1.0)
            ? math::Clamp(sampleRate, 8000.0, 1536000.0)
            : 48000.0;
        useDoubleMove_ = false;
        for (std::size_t k = 0; k < ModeCount; ++k)
        {
            const double hz = (math::IsFinite(specs[k].hz) && specs[k].hz > 1.0 && specs[k].hz < 0.495 * fs)
                ? specs[k].hz
                : 200.0;
            const double q = (math::IsFinite(specs[k].q) && specs[k].q > 0.1)
                ? math::Min(specs[k].q, 1.0e5)
                : 5.0;
            const filters::Biquad res = filters::DesignResonator(hz, q, 1.0, fs);
            const bool stable = math::IsFinite(res.b0) && math::IsFinite(res.a1) && math::IsFinite(res.a2)
                && filters::detail::IsJuryStable(res.a1, res.a2);
            if (stable)
            {
                modes_[k].b0 = res.b0;
                modes_[k].a1 = res.a1;
                modes_[k].a2 = res.a2;
                modes_[k].b0F = static_cast<float>(res.b0);
                modes_[k].a1F = static_cast<float>(res.a1);
                modes_[k].a2F = static_cast<float>(res.a2);
                const double a1F = static_cast<double>(modes_[k].a1F);
                const double a2F = static_cast<double>(modes_[k].a2F);
                const bool stableFloat = filters::detail::IsJuryStable(a1F, a2F)
                    && (1.0 - a2F) > 1.0e-6
                    && (1.0 + a1F + a2F) > 1.0e-6
                    && (1.0 - a1F + a2F) > 1.0e-6;
                if (!stableFloat)
                    useDoubleMove_ = true;
            }
            else
            {
                modes_[k].b0 = 0.0;
                modes_[k].a1 = 0.0;
                modes_[k].a2 = 0.0;
                modes_[k].b0F = 0.0f;
                modes_[k].a1F = 0.0f;
                modes_[k].a2F = 0.0f;
            }
        }
        dirty_ = true;
        Reset();
    }

    // O(1) audio-thread-safe reset.
    void Reset() noexcept
    {
        for (ModeState& m : modes_)
        {
            m.v1 = 0.0;
            m.v2 = 0.0;
            m.f1 = 0.0;
            m.f2 = 0.0;
        }
        velocities_.fill(0.0f);
        peakVelocity_ = 0.0f;
        BeginContinuous();
    }

    // --- Cached-inverse path (Basstra BassNeck) ---

    // Place string `slot` at a bearing with modal coupling shape `modeShapes`
    // (m/s per unit modal velocity; shape^2 = peak conductance in s/kg) and
    // characteristic impedance `z` (kg/s; pass 0 when string is lifted).
    void SetStringPort(std::size_t slot, const PortVector& modeShapes, double z) noexcept
    {
        if (slot >= StringSlots)
            return;
        const float load = (math::IsFinite(z) && z > 0.0) ? static_cast<float>(z) : 0.0f;
        bool changed = (impedance_[slot] != load);
        impedance_[slot] = load;
        for (std::size_t k = 0; k < ModeCount; ++k)
        {
            const float c = math::IsFinite(modeShapes[k]) ? modeShapes[k] : 0.0f;
            if (coupling_[k][slot] != c)
            {
                coupling_[k][slot] = c;
                changed = true;
            }
        }
        if (changed)
            dirty_ = true;
    }

    // Factor M = C Z C^T and invert A = I + B M into cached history_ = A^-1
    // and gain_ = A^-1 B C. Called lazily by Move() whenever a port changes.
    void Solve() noexcept
    {
        double m[ModeCount][ModeCount] {};
        for (std::size_t k = 0; k < ModeCount; ++k)
        {
            for (std::size_t j = 0; j < ModeCount; ++j)
            {
                double sum = 0.0;
                for (std::size_t s = 0; s < StringSlots; ++s)
                {
                    sum += static_cast<double>(coupling_[k][s])
                        * static_cast<double>(impedance_[s])
                        * static_cast<double>(coupling_[j][s]);
                }
                m[k][j] = sum;
                cachedLoad_[k][j] = static_cast<float>(sum);
            }
        }

        std::array<std::array<double, ModeCount>, ModeCount> a {};
        for (std::size_t k = 0; k < ModeCount; ++k)
        {
            for (std::size_t j = 0; j < ModeCount; ++j)
                a[k][j] = (k == j ? 1.0 : 0.0) + modes_[k].b0 * m[k][j];
        }
        const auto aInv = math::Inverse(a);

        for (std::size_t k = 0; k < ModeCount; ++k)
        {
            for (std::size_t j = 0; j < ModeCount; ++j)
            {
                history_[k][j] = static_cast<float>(aInv[k][j]);
                historyDouble_[k][j] = aInv[k][j];
            }
            for (std::size_t s = 0; s < StringSlots; ++s)
            {
                double sum = 0.0;
                for (std::size_t j = 0; j < ModeCount; ++j)
                    sum += aInv[k][j] * modes_[j].b0 * static_cast<double>(coupling_[j][s]);
                gain_[k][s] = static_cast<float>(sum);
            }
        }
        dirty_ = false;
    }

    // Advance one sample using the cached inverse: given arriving pushes
    // `push[s] = 2 * Z_s * v_arriving_s`, computes each string's yielding
    // bearing velocity `velocity[s]` = sum_k coupling[k][s] * u[k].
    void Move(const float (&push)[StringSlots], float (&velocity)[StringSlots]) noexcept
    {
        if (dirty_)
            Solve();

        if (useDoubleMove_)
        {
            MoveDouble(push, velocity);
            return;
        }

        float safePush[StringSlots] {};
        for (std::size_t s = 0; s < StringSlots; ++s)
            safePush[s] = math::IsFinite(push[s]) ? push[s] : 0.0f;

        float rest[ModeCount] {};
        for (std::size_t k = 0; k < ModeCount; ++k)
        {
            const ModeState& mode = modes_[k];
            rest[k] = -mode.b0F * static_cast<float>(mode.f2)
                - mode.a1F * static_cast<float>(mode.v1)
                - mode.a2F * static_cast<float>(mode.v2);
        }

        float u[ModeCount] {};
        if constexpr (StringSlots == 4)
        {
            const math::Float4 pushVec = math::Float4::Load(safePush);
            for (std::size_t k = 0; k < ModeCount; ++k)
            {
                const math::Float4 prod = math::Float4::Load(gain_[k].data()) * pushVec;
                float sum = ((prod[0] + prod[1]) + prod[2]) + prod[3];
                for (std::size_t j = 0; j < ModeCount; ++j)
                    sum += history_[k][j] * rest[j];
                u[k] = sum;
            }
            for (std::size_t k = 0; k < ModeCount; ++k)
            {
                const math::Float4 prod = math::Float4::Load(coupling_[k].data()) * pushVec;
                float force = ((prod[0] + prod[1]) + prod[2]) + prod[3];
                for (std::size_t j = 0; j < ModeCount; ++j)
                    force -= cachedLoad_[k][j] * u[j];
                ModeState& mode = modes_[k];
                mode.f2 = mode.f1;
                mode.f1 = static_cast<double>(force);
                mode.v2 = mode.v1;
                mode.v1 = static_cast<double>(u[k]);
                velocities_[k] = u[k];
            }
            math::Float4 vel = math::Float4::Splat(0.0f);
            for (std::size_t k = 0; k < ModeCount; ++k)
                vel = math::MulAdd(vel, math::Float4::Load(coupling_[k].data()), math::Float4::Splat(u[k]));
            vel.Store(velocity);
            const math::Float4 absVel = math::Abs(vel);
            float peak = 0.0f;
            for (std::size_t s = 0; s < 4; ++s)
                peak = absVel[s] > peak ? absVel[s] : peak;
            peakVelocity_ = peak;
        }
        else
        {
            for (std::size_t k = 0; k < ModeCount; ++k)
            {
                float sum = 0.0f;
                for (std::size_t s = 0; s < StringSlots; ++s)
                    sum += gain_[k][s] * safePush[s];
                for (std::size_t j = 0; j < ModeCount; ++j)
                    sum += history_[k][j] * rest[j];
                u[k] = sum;
            }
            for (std::size_t k = 0; k < ModeCount; ++k)
            {
                float force = 0.0f;
                for (std::size_t s = 0; s < StringSlots; ++s)
                    force += coupling_[k][s] * safePush[s];
                for (std::size_t j = 0; j < ModeCount; ++j)
                    force -= cachedLoad_[k][j] * u[j];
                ModeState& mode = modes_[k];
                mode.f2 = mode.f1;
                mode.f1 = static_cast<double>(force);
                mode.v2 = mode.v1;
                mode.v1 = static_cast<double>(u[k]);
                velocities_[k] = u[k];
            }
            float peak = 0.0f;
            for (std::size_t s = 0; s < StringSlots; ++s)
            {
                float v = 0.0f;
                for (std::size_t k = 0; k < ModeCount; ++k)
                    v += coupling_[k][s] * u[k];
                velocity[s] = v;
                const float av = math::Abs(v);
                if (av > peak)
                    peak = av;
            }
            peakVelocity_ = peak;
        }
    }

    // --- Per-sample continuous coupling path (Electry StratBody) ---

    void BeginContinuous() noexcept
    {
        contPush_.fill(0.0);
        for (auto& row : contLoad_)
            row.fill(0.0);
    }

    void Arrive(const PortVector& at, float impedance, float arrivingVelocity) noexcept
    {
        if (!math::IsFinite(impedance) || impedance <= 0.0f || !math::IsFinite(arrivingVelocity))
            return;
        for (std::size_t k = 0; k < ModeCount; ++k)
        {
            const double ak = math::IsFinite(at[k]) ? static_cast<double>(at[k]) : 0.0;
            const double weighted = static_cast<double>(impedance) * ak;
            contPush_[k] += 2.0 * weighted * static_cast<double>(arrivingVelocity);
            for (std::size_t l = k; l < ModeCount; ++l)
            {
                const double al = math::IsFinite(at[l]) ? static_cast<double>(at[l]) : 0.0;
                contLoad_[k][l] += weighted * al;
            }
        }
    }

    void MoveContinuous() noexcept
    {
        double m[ModeCount][ModeCount] {};
        double rhs[ModeCount] {};
        double w[ModeCount] {};
        for (std::size_t k = 0; k < ModeCount; ++k)
        {
            const ModeState& mode = modes_[k];
            for (std::size_t l = 0; l < ModeCount; ++l)
            {
                const double loadKL = (k <= l) ? contLoad_[k][l] : contLoad_[l][k];
                m[k][l] = mode.b0 * loadKL + (k == l ? 1.0 : 0.0);
            }
            rhs[k] = mode.b0 * (contPush_[k] - mode.f2) - mode.a1 * mode.v1 - mode.a2 * mode.v2;
        }
        if (!math::SolveLinearSystem(m, rhs, w, 1.0e-15))
            return;

        float peak = 0.0f;
        for (std::size_t k = 0; k < ModeCount; ++k)
        {
            double force = contPush_[k];
            for (std::size_t l = 0; l < ModeCount; ++l)
            {
                const double loadKL = (k <= l) ? contLoad_[k][l] : contLoad_[l][k];
                force -= loadKL * w[l];
            }
            ModeState& mode = modes_[k];
            mode.f2 = mode.f1;
            mode.f1 = math::IsFinite(force) ? math::FlushDenormal(force) : 0.0;
            mode.v2 = mode.v1;
            const double wk = math::IsFinite(w[k]) ? math::FlushDenormal(w[k]) : 0.0;
            mode.v1 = wk;
            velocities_[k] = static_cast<float>(math::Clamp(wk, -1.0e18, 1.0e18));
            const float av = math::Abs(velocities_[k]);
            if (av > peak)
                peak = av;
        }
        peakVelocity_ = peak;
    }

    float VelocityAt(const PortVector& at) const noexcept
    {
        float v = 0.0f;
        for (std::size_t k = 0; k < ModeCount; ++k)
            v += at[k] * velocities_[k];
        return v;
    }

    float ModeVelocity(std::size_t mode) const noexcept
    {
        return (mode < ModeCount) ? velocities_[mode] : 0.0f;
    }

    float PeakVelocity() const noexcept { return peakVelocity_; }
    bool IsDirty() const noexcept { return dirty_; }

private:
    // Double-precision fallback used only when Prepare() detects a low-frequency /
    // high-Q pole whose float-quantized denominator loses Jury stability margin.
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((noinline))
#endif
    void MoveDouble(
        const float (&push)[StringSlots], float (&velocity)[StringSlots]) noexcept
    {
        float safePush[StringSlots] {};
        for (std::size_t s = 0; s < StringSlots; ++s)
            safePush[s] = math::IsFinite(push[s]) ? push[s] : 0.0f;

        double rest[ModeCount] {};
        for (std::size_t k = 0; k < ModeCount; ++k)
        {
            const ModeState& mode = modes_[k];
            rest[k] = -mode.b0 * mode.f2 - mode.a1 * mode.v1 - mode.a2 * mode.v2;
        }

        double u[ModeCount] {};
        float uF[ModeCount] {};
        for (std::size_t k = 0; k < ModeCount; ++k)
        {
            double sum = 0.0;
            for (std::size_t s = 0; s < StringSlots; ++s)
                sum += static_cast<double>(gain_[k][s]) * static_cast<double>(safePush[s]);
            for (std::size_t j = 0; j < ModeCount; ++j)
                sum += historyDouble_[k][j] * rest[j];
            u[k] = math::IsFinite(sum) ? math::FlushDenormal(sum) : 0.0;
            uF[k] = static_cast<float>(math::Clamp(u[k], -1.0e18, 1.0e18));
        }
        for (std::size_t k = 0; k < ModeCount; ++k)
        {
            double force = 0.0;
            for (std::size_t s = 0; s < StringSlots; ++s)
                force += static_cast<double>(coupling_[k][s]) * static_cast<double>(safePush[s]);
            for (std::size_t j = 0; j < ModeCount; ++j)
                force -= static_cast<double>(cachedLoad_[k][j]) * u[j];
            ModeState& mode = modes_[k];
            mode.f2 = mode.f1;
            mode.f1 = math::IsFinite(force) ? math::FlushDenormal(force) : 0.0;
            mode.v2 = mode.v1;
            mode.v1 = u[k];
            velocities_[k] = uF[k];
        }
        float peak = 0.0f;
        for (std::size_t s = 0; s < StringSlots; ++s)
        {
            float v = 0.0f;
            for (std::size_t k = 0; k < ModeCount; ++k)
                v += coupling_[k][s] * uF[k];
            velocity[s] = v;
            const float av = math::Abs(v);
            if (av > peak)
                peak = av;
        }
        peakVelocity_ = peak;
    }

    struct ModeState
    {
        double b0 = 0.0;
        double a1 = 0.0;
        double a2 = 0.0;
        float b0F = 0.0f;
        float a1F = 0.0f;
        float a2F = 0.0f;
        double v1 = 0.0;
        double v2 = 0.0;
        double f1 = 0.0;
        double f2 = 0.0;
    };

    std::array<ModeState, ModeCount> modes_ {};
    std::array<float, ModeCount> velocities_ {};
    std::array<float, StringSlots> impedance_ {};
    std::array<std::array<float, StringSlots>, ModeCount> coupling_ {};
    std::array<std::array<float, ModeCount>, ModeCount> cachedLoad_ {};
    std::array<std::array<float, ModeCount>, ModeCount> history_ {};
    std::array<std::array<double, ModeCount>, ModeCount> historyDouble_ {};
    std::array<std::array<float, StringSlots>, ModeCount> gain_ {};
    std::array<double, ModeCount> contPush_ {};
    std::array<std::array<double, ModeCount>, ModeCount> contLoad_ {};
    float peakVelocity_ = 0.0f;
    bool dirty_ = true;
    bool useDoubleMove_ = false;
};

} // namespace protocodus::dsp::modal
