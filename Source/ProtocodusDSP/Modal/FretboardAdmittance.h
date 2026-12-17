#pragma once

#include "ProtocodusDSP/Filters/TptStateVariable.h"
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
// bearings (frets / nut) using prewarped double-precision TPT SVF resonators:
//   - Cached-inverse fast path: forms M = C Z C^T and caches A^-1 = (I + B M)^-1
//     and G = A^-1 B C whenever fret positions or impedances change, then runs
//     a double-precision SVF recurrence with Float4 SIMD bearing readout
//     (from Basstra BassNeck, BassString.cpp).
//   - Continuous coupling path: BeginContinuous() / Arrive() / MoveContinuous()
//     / VelocityAt() solves (I + B load) u = rhs directly each sample when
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
        for (std::size_t k = 0; k < ModeCount; ++k)
        {
            const double hz = (math::IsFinite(specs[k].hz) && specs[k].hz > 1.0 && specs[k].hz < 0.495 * fs)
                ? specs[k].hz
                : 200.0;
            const double q = (math::IsFinite(specs[k].q) && specs[k].q > 0.1)
                ? math::Min(specs[k].q, 1.0e5)
                : 5.0;
            const double g = math::Tan(math::kPi * hz / fs);
            const auto svf = filters::TptSvfCoefficients<double>::FromPrewarped(g, 1.0 / q);
            modes_[k].direct = svf.damping * svf.a2;
            modes_[k].feedback = svf.a1;
            modes_[k].lowStep = 2.0 * g * q;
        }
        dirty_ = true;
        contFactorValid_ = false;
        Reset();
    }

    // O(1) audio-thread-safe reset.
    void Reset() noexcept
    {
        for (ModeState& m : modes_)
        {
            m.band = 0.0;
            m.low = 0.0;
        }
        velocities_.fill(0.0);
        peakVelocity_ = 0.0f;
        contFactorValid_ = false;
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
        const float load = (math::IsFinite(z) && z > 0.0) ? static_cast<float>(math::Min(z, 1.0e30)) : 0.0f;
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
            }
        }

        std::array<std::array<double, ModeCount>, ModeCount> a {};
        for (std::size_t k = 0; k < ModeCount; ++k)
        {
            for (std::size_t j = 0; j < ModeCount; ++j)
                a[k][j] = (k == j ? 1.0 : 0.0) + modes_[k].direct * m[k][j];
        }
        history_ = math::Inverse(a);

        for (std::size_t k = 0; k < ModeCount; ++k)
        {
            for (std::size_t s = 0; s < StringSlots; ++s)
            {
                double sum = 0.0;
                for (std::size_t j = 0; j < ModeCount; ++j)
                    sum += history_[k][j] * modes_[j].direct * static_cast<double>(coupling_[j][s]);
                gain_[k][s] = sum;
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

        double safePush[StringSlots] {};
        for (std::size_t s = 0; s < StringSlots; ++s)
            safePush[s] = math::IsFinite(push[s]) ? static_cast<double>(push[s]) : 0.0;

        double rest[ModeCount] {};
        for (std::size_t k = 0; k < ModeCount; ++k)
        {
            const ModeState& mode = modes_[k];
            rest[k] = mode.feedback * mode.band - mode.direct * mode.low;
        }

        for (std::size_t k = 0; k < ModeCount; ++k)
        {
            double u = 0.0;
            for (std::size_t s = 0; s < StringSlots; ++s)
                u += gain_[k][s] * safePush[s];
            for (std::size_t j = 0; j < ModeCount; ++j)
                u += history_[k][j] * rest[j];
            const double uk = math::IsFinite(u) ? math::FlushDenormal(u) : 0.0;
            ModeState& mode = modes_[k];
            const double nextBand = 2.0 * uk - mode.band;
            const double nextLow = mode.low + mode.lowStep * uk;
            mode.band = math::IsFinite(nextBand) ? math::FlushDenormal(nextBand) : 0.0;
            mode.low = math::IsFinite(nextLow) ? math::FlushDenormal(nextLow) : 0.0;
            velocities_[k] = uk;
        }

        if constexpr (StringSlots == 4)
        {
            math::Float4 vel = math::Float4::Splat(0.0f);
            for (std::size_t k = 0; k < ModeCount; ++k)
            {
                const float ukf = static_cast<float>(math::Clamp(velocities_[k], -1.0e18, 1.0e18));
                vel = math::MulAdd(vel, math::Float4::Load(coupling_[k].data()), math::Float4::Splat(ukf));
            }
            vel.Store(velocity);
            float peak = 0.0f;
            for (std::size_t s = 0; s < 4; ++s)
            {
                const float v = math::IsFinite(velocity[s]) ? velocity[s] : 0.0f;
                velocity[s] = v;
                const float av = math::Abs(v);
                if (av > peak)
                    peak = av;
            }
            peakVelocity_ = peak;
        }
        else
        {
            float peak = 0.0f;
            for (std::size_t s = 0; s < StringSlots; ++s)
            {
                float v = 0.0f;
                for (std::size_t k = 0; k < ModeCount; ++k)
                    v += coupling_[k][s] * static_cast<float>(math::Clamp(velocities_[k], -1.0e18, 1.0e18));
                v = math::IsFinite(v) ? v : 0.0f;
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
        contActive_ = false;
        contPush_.fill(0.0);
        for (auto& row : contLoad_)
            row.fill(0.0);
    }

    void Arrive(const PortVector& at, float impedance, float arrivingVelocity) noexcept
    {
        if (!math::IsFinite(impedance) || impedance <= 0.0f || !math::IsFinite(arrivingVelocity))
            return;
        contActive_ = true;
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
        double u[ModeCount] {};
        if (!contActive_)
        {
            for (std::size_t k = 0; k < ModeCount; ++k)
            {
                const ModeState& mode = modes_[k];
                u[k] = mode.feedback * mode.band - mode.direct * mode.low;
            }
        }
        else
        {
            double rhs[ModeCount] {};
            for (std::size_t k = 0; k < ModeCount; ++k)
            {
                const ModeState& mode = modes_[k];
                rhs[k] = mode.feedback * mode.band - mode.direct * mode.low + mode.direct * contPush_[k];
            }
            bool loadMatched = contFactorValid_;
            if (loadMatched)
            {
                for (std::size_t k = 0; k < ModeCount && loadMatched; ++k)
                {
                    for (std::size_t l = k; l < ModeCount; ++l)
                    {
                        if (contLoad_[k][l] != cachedLoad_[k][l])
                        {
                            loadMatched = false;
                            break;
                        }
                    }
                }
            }
            if (!loadMatched)
            {
                double m[ModeCount][ModeCount] {};
                for (std::size_t k = 0; k < ModeCount; ++k)
                {
                    const ModeState& mode = modes_[k];
                    for (std::size_t l = 0; l < ModeCount; ++l)
                    {
                        const double loadKL = (k <= l) ? contLoad_[k][l] : contLoad_[l][k];
                        m[k][l] = mode.direct * loadKL + (k == l ? 1.0 : 0.0);
                    }
                }
                for (std::size_t c = 0; c < ModeCount; ++c)
                {
                    std::size_t pivot = c;
                    double magnitude = math::Abs(m[c][c]);
                    for (std::size_t i = c + 1; i < ModeCount; ++i)
                    {
                        const double candidate = math::Abs(m[i][c]);
                        if (candidate > magnitude)
                        {
                            pivot = i;
                            magnitude = candidate;
                        }
                    }
                    if (!math::IsFinite(magnitude) || magnitude == 0.0 || magnitude < 1.0e-15)
                    {
                        contFactorValid_ = false;
                        for (ModeState& mode : modes_)
                        {
                            mode.band = 0.0;
                            mode.low = 0.0;
                        }
                        velocities_.fill(0.0);
                        peakVelocity_ = 0.0f;
                        return;
                    }
                    contPivots_[c] = pivot;
                    if (pivot != c)
                    {
                        for (std::size_t j = c; j < ModeCount; ++j)
                            std::swap(m[c][j], m[pivot][j]);
                    }
                    for (std::size_t i = c + 1; i < ModeCount; ++i)
                    {
                        const double factor = m[i][c] / m[c][c];
                        m[i][c] = factor;
                        for (std::size_t j = c + 1; j < ModeCount; ++j)
                            m[i][j] -= factor * m[c][j];
                    }
                }
                for (std::size_t r = 0; r < ModeCount; ++r)
                    for (std::size_t c = 0; c < ModeCount; ++c)
                        contLu_[r][c] = m[r][c];
                cachedLoad_ = contLoad_;
                contFactorValid_ = true;
            }
            for (std::size_t c = 0; c < ModeCount; ++c)
            {
                const std::size_t pivot = contPivots_[c];
                if (pivot != c)
                    std::swap(rhs[c], rhs[pivot]);
                for (std::size_t i = c + 1; i < ModeCount; ++i)
                    rhs[i] -= contLu_[i][c] * rhs[c];
            }
            for (std::size_t i = ModeCount; i-- > 0; )
            {
                double sum = rhs[i];
                for (std::size_t j = i + 1; j < ModeCount; ++j)
                    sum -= contLu_[i][j] * rhs[j];
                rhs[i] = sum / contLu_[i][i];
                if (!math::IsFinite(rhs[i]))
                {
                    for (ModeState& mode : modes_)
                    {
                        mode.band = 0.0;
                        mode.low = 0.0;
                    }
                    velocities_.fill(0.0);
                    peakVelocity_ = 0.0f;
                    return;
                }
            }
            for (std::size_t i = 0; i < ModeCount; ++i)
                u[i] = rhs[i];
        }

        float peak = 0.0f;
        for (std::size_t k = 0; k < ModeCount; ++k)
        {
            const double uk = math::IsFinite(u[k]) ? math::FlushDenormal(u[k]) : 0.0;
            ModeState& mode = modes_[k];
            const double nextBand = 2.0 * uk - mode.band;
            const double nextLow = mode.low + mode.lowStep * uk;
            mode.band = math::IsFinite(nextBand) ? math::FlushDenormal(nextBand) : 0.0;
            mode.low = math::IsFinite(nextLow) ? math::FlushDenormal(nextLow) : 0.0;
            velocities_[k] = uk;
            const float av = math::Abs(static_cast<float>(math::Clamp(uk, -1.0e18, 1.0e18)));
            if (av > peak)
                peak = av;
        }
        peakVelocity_ = peak;
    }

    float VelocityAt(const PortVector& at) const noexcept
    {
        float v = 0.0f;
        for (std::size_t k = 0; k < ModeCount; ++k)
        {
            const float ak = math::IsFinite(at[k]) ? at[k] : 0.0f;
            v += ak * static_cast<float>(math::Clamp(velocities_[k], -1.0e18, 1.0e18));
        }
        return math::IsFinite(v) ? v : 0.0f;
    }

    double ModeVelocity(std::ptrdiff_t mode) const noexcept
    {
        return (mode >= 0 && mode < static_cast<std::ptrdiff_t>(ModeCount))
            ? velocities_[static_cast<std::size_t>(mode)]
            : 0.0;
    }

    float PeakVelocity() const noexcept { return peakVelocity_; }
    bool IsDirty() const noexcept { return dirty_; }

private:
    struct ModeState
    {
        double direct = 0.0;
        double feedback = 0.0;
        double lowStep = 0.0;
        double band = 0.0;
        double low = 0.0;
    };

    std::array<ModeState, ModeCount> modes_ {};
    std::array<double, ModeCount> velocities_ {};
    std::array<float, StringSlots> impedance_ {};
    std::array<std::array<float, StringSlots>, ModeCount> coupling_ {};
    std::array<std::array<double, ModeCount>, ModeCount> history_ {};
    std::array<std::array<double, StringSlots>, ModeCount> gain_ {};
    std::array<double, ModeCount> contPush_ {};
    std::array<std::array<double, ModeCount>, ModeCount> contLoad_ {};
    std::array<std::array<double, ModeCount>, ModeCount> cachedLoad_ {};
    std::array<std::array<double, ModeCount>, ModeCount> contLu_ {};
    std::array<std::size_t, ModeCount> contPivots_ {};
    float peakVelocity_ = 0.0f;
    bool dirty_ = true;
    bool contActive_ = false;
    bool contFactorValid_ = false;
};

} // namespace protocodus::dsp::modal
