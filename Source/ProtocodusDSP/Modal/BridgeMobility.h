#pragma once

// A saddle with two coordinates. Heave is the mean displacement, rock the
// half difference between the two ends. A string at normalized position u
// sees heave + u * rock and applies force and u * force to the saddle.

#include "ProtocodusDSP/Math/Complex.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace protocodus::dsp::modal {

struct BridgeDrive
{
    float incidentHeave = 0.0f, incidentRock = 0.0f; // sums of 2Za and 2uZa
    float impedance0 = 0.0f, impedance1 = 0.0f, impedance2 = 0.0f; // sums of Z, uZ and u^2 Z
};

// Per-sample junction and pickup sums. Each retained string tail receives
// its own bridge return, so it must also contribute its captured impedance.
struct SaddleDrive
{
    struct Port
    {
        float impedance, incident;
    };

    struct Tail
    {
        bool active;
        Port port;
    };

    // Preserve the last load while the body rings after all strings go
    // quiet. No incident waves or hand forces carry over to another sample.
    struct Load
    {
        float sum = 0.0f, moment = 0.0f, inertia = 0.0f;
        float piezoSum = 0.0f, piezoMoment = 0.0f;
    };

    BridgeDrive bridge {};
    float piezoIncident = 0.0f, piezoSum = 0.0f, piezoMoment = 0.0f;

    // Arm and height use the saddle half-width as the unit of length.
    // Include a tail on this same string only while it has its own return.
    void AddNormal(float arm, float sensitivity, Port string, Tail tail = {}) noexcept
    {
        float impedance = string.impedance;
        float incident = 2.0f * string.impedance * string.incident;
        if (tail.active)
        {
            const Port& retained = tail.port;
            impedance += retained.impedance;
            // Preserve a single rounded sum for equal branches. A bend
            // after the pluck changes only the live string's impedance.
            incident = retained.impedance == string.impedance
                ? 2.0f * string.impedance * (string.incident + retained.incident)
                : 2.0f * string.impedance * string.incident
                    + 2.0f * retained.impedance * retained.incident;
        }

        bridge.impedance0 += impedance;
        bridge.impedance1 += arm * impedance;
        bridge.impedance2 += arm * arm * impedance;
        AddForce(arm, sensitivity, incident);
        const float weighted = sensitivity * impedance;
        piezoSum += weighted;
        piezoMoment += arm * weighted;
    }

    // A hand releasing a held force adds no impedance.
    void AddForce(float arm, float sensitivity, float force) noexcept
    {
        bridge.incidentHeave += force;
        bridge.incidentRock += arm * force;
        piezoIncident += sensitivity * force;
    }

    // A parallel wave contributes only a moment at the saddle top.
    void AddParallel(float height, Port string) noexcept
    {
        bridge.impedance2 += height * height * string.impedance;
        bridge.incidentRock -= height * 2.0f * string.impedance * string.incident;
    }

    // Call once after accumulating the ports. Returns whether the saddle is loaded.
    bool HoldLoad(Load& last, float minimum = 1.0e-6f) noexcept
    {
        if (bridge.impedance0 > minimum)
            last = Load { bridge.impedance0, bridge.impedance1, bridge.impedance2,
                          piezoSum, piezoMoment };
        else if (last.sum > minimum)
        {
            bridge.impedance0 = last.sum;
            bridge.impedance1 = last.moment;
            bridge.impedance2 = last.inertia;
            piezoSum = last.piezoSum;
            piezoMoment = last.piezoMoment;
        }
        return bridge.impedance0 > minimum;
    }

    float PiezoWave(float displacement, float rotation) const noexcept
    {
        return piezoIncident - piezoSum * displacement - piezoMoment * rotation;
    }
};

struct MobilityPrototype
{
    double omega = 0.0, damping = 0.0;

    // Invert the bilinear transform to match a measured digital body pole.
    static MobilityPrototype FromPole(math::Complex pole, double rate) noexcept
    {
        if (!(math::Norm(pole) < 1.0 && rate > 0.0) || !math::IsFinite(rate))
            return {};
        const auto analog = 2.0 * rate * (pole - 1.0) / (pole + 1.0);
        return { math::Abs(analog), -analog.Real() };
    }
};

// Both coordinates have the same pole pair and separate histories. Store
// the residue matrix widened for the ordered double-precision reduction.
struct BridgeMode
{
    using Lanes = std::array<double, 2>;
    double denominator1 = 0.0, denominator2 = 0.0;
    double numerator1 = 0.0, numerator2 = 0.0;
    Lanes input1 {}, output1 {}, output2 {};
    double residueHeave = 0.0, residueCross = 0.0, residueRock = 0.0;
    float immediate = 0.0f;
    bool rocking = false;

    void Reset() noexcept
    {
        input1 = output1 = output2 = Lanes {};
    }

    // Discretize s / (s^2 + 2*damping*s + omega^2). Split off the immediate
    // term before feedback. Round it once for both the solve and the delay
    // numerator. Supply a positive semidefinite residue matrix.
    void Set(MobilityPrototype pole, double rate, float heave, float cross, float rock) noexcept
    {
        const double omega = pole.omega, damping = pole.damping;
        const double k = 2.0 * rate;
        const double d0 = k * k + 2.0 * damping * k + omega * omega;
        if (!(rate > 0.0 && omega > 0.0 && damping > 0.0 && d0 > 0.0)
            || !math::IsFinite(d0) || !math::IsFinite(heave) || !math::IsFinite(cross)
            || !math::IsFinite(rock) || !(heave > 0.0f || rock > 0.0f))
        {
            *this = BridgeMode {};
            return;
        }
        denominator1 = (-2.0 * k * k + 2.0 * omega * omega) / d0;
        denominator2 = (k * k - 2.0 * damping * k + omega * omega) / d0;
        immediate = static_cast<float>(k / d0);
        // Omit an unrepresentable mode instead of installing marginal
        // poles or an infinite direct term at extreme parameter values.
        if (!(math::Abs(denominator2) < 1.0 && math::Abs(denominator1) < 1.0 + denominator2)
            || !(immediate > 0.0f) || !math::IsFinite(immediate))
        {
            *this = BridgeMode {};
            return;
        }
        numerator1 = -static_cast<double>(immediate) * denominator1;
        numerator2 = -static_cast<double>(immediate) * (1.0 + denominator2);
        residueHeave = heave;
        residueCross = cross;
        residueRock = rock;
        rocking = rock > 0.0f || cross != 0.0f;
    }

    math::Double2 Advance(math::Double2 drive) noexcept
    {
        using math::Double2;
        if (rocking)
        {
            const Double2 previous = Double2::Load(output1.data());
            const Double2 feed = math::MulAdd(Double2::Load(input1.data()) * numerator2,
                                               drive, Double2::Splat(numerator1));
            const Double2 first = math::MulSub(feed, previous, Double2::Splat(denominator1));
            const Double2 y = math::MulSub(first, Double2::Load(output2.data()), Double2::Splat(denominator2));
            drive.Store(input1.data());
            previous.Store(output2.data());
            y.Store(output1.data());
            return y;
        }
        else
        {
            const double y = numerator1 * drive[0] + numerator2 * input1[0]
                           - denominator1 * output1[0] - denominator2 * output2[0];
            input1[0] = drive[0];
            output2[0] = output1[0];
            output1[0] = y;
            return Double2::Of(y, 0.0);
        }
    }
};

template<std::size_t Capacity>
struct BridgeMobility
{
    static_assert(Capacity > 0 && Capacity <= 256, "A mode index must fit in a byte");
    std::array<std::uint8_t, Capacity> activeModes {};
    int activeModeCount = 0;
    float immediateHeave = 0.0f, immediateCross = 0.0f, immediateRock = 0.0f;
    float pastHeave = 0.0f, pastRock = 0.0f;
    float displacement = 0.0f, rotation = 0.0f;
    float mainIntegratedForce = 0.0f, mainIntegratedMoment = 0.0f;
    float bodyIntegratedForce = 0.0f, bodyIntegratedMoment = 0.0f;
    bool silent = true;
    bool pendingModeReset_ = false;
    std::array<BridgeMode, Capacity> modes {};

    // Call once after setting the modes, leaving empty slots zeroed. An
    // in-place retune can carry the ringing history across the change.
    void UpdateModes(bool keepHistory = false) noexcept
    {
        activeModeCount = 0;
        immediateHeave = immediateCross = immediateRock = 0.0f;
        for (std::size_t i = 0; i < Capacity; ++i)
        {
            auto& m = modes[i];
            if (!keepHistory)
                m.Reset();
            if (m.immediate == 0.0f)
                continue;
            activeModes[static_cast<std::size_t>(activeModeCount++)] = static_cast<std::uint8_t>(i);
            immediateHeave += static_cast<float>(m.residueHeave) * m.immediate;
            immediateCross += static_cast<float>(m.residueCross) * m.immediate;
            immediateRock += static_cast<float>(m.residueRock) * m.immediate;
        }
        if (!keepHistory)
        {
            pastHeave = pastRock = 0.0f;
            silent = true;
            pendingModeReset_ = false;
        }
    }

    // Strictly O(1) audio-thread-safe reset: defers per-mode state zeroing
    // until the next active excitation (bit-exact vs fresh / Clear()).
    void Reset() noexcept
    {
        ClearOutput();
        pastHeave = pastRock = 0.0f;
        silent = true;
        pendingModeReset_ = true;
    }

    // Setup-time full zeroing of every mode's history.
    void Clear() noexcept
    {
        ClearOutput();
        pastHeave = pastRock = 0.0f;
        silent = true;
        pendingModeReset_ = false;
        for (auto& m : modes)
            m.Reset();
    }

    void Process(const BridgeDrive& drive) noexcept
    {
        const float g00 = drive.impedance0, g01 = drive.impedance1, g11 = drive.impedance2;
        const float b0 = drive.incidentHeave, b1 = drive.incidentRock;
        if (silent && pastHeave == 0.0f && pastRock == 0.0f && b0 == 0.0f && b1 == 0.0f
            && math::IsFinite(g00) && math::IsFinite(g01) && math::IsFinite(g11))
        {
            ClearOutput();
            return;
        }

        // Solve (I + Y G) [x, r] = Y b + past for the immediate mobility Y.
        const float m00 = 1.0f + immediateHeave * g00 + immediateCross * g01;
        const float m01 = immediateHeave * g01 + immediateCross * g11;
        const float m10 = immediateCross * g00 + immediateRock * g01;
        const float m11 = 1.0f + immediateCross * g01 + immediateRock * g11;
        const float r0 = immediateHeave * b0 + immediateCross * b1 + pastHeave;
        const float r1 = immediateCross * b0 + immediateRock * b1 + pastRock;
        const float determinant = m00 * m11 - m01 * m10;
        if (!(math::Abs(determinant) > 1.0e-12f) || !math::IsFinite(determinant)
            || !math::IsFinite(b0) || !math::IsFinite(b1))
        {
            FaultReset();
            return;
        }
        displacement = (r0 * m11 - r1 * m01) / determinant;
        rotation = (r1 * m00 - r0 * m10) / determinant;
        const float force = b0 - g00 * displacement - g01 * rotation;
        const float moment = b1 - g01 * displacement - g11 * rotation;
        if (!math::IsFinite(displacement) || !math::IsFinite(rotation)
            || !math::IsFinite(force) || !math::IsFinite(moment))
        {
            FaultReset();
            return;
        }
        mainIntegratedForce = bodyIntegratedForce = force;
        mainIntegratedMoment = bodyIntegratedMoment = moment;
        AdvanceModes(force, moment);
    }

    // Crossfade the two passive mobilities at a single junction. Both
    // banks must advance on the same force and moment during the fade.
    void Process(const BridgeDrive& drive, BridgeMobility& fading, float weight) noexcept
    {
        const float keep = 1.0f - weight;
        const float h = immediateHeave, c = immediateCross, r = immediateRock;
        immediateHeave = weight * h + keep * fading.immediateHeave;
        immediateCross = weight * c + keep * fading.immediateCross;
        immediateRock = weight * r + keep * fading.immediateRock;
        pastHeave = weight * pastHeave + keep * fading.pastHeave;
        pastRock = weight * pastRock + keep * fading.pastRock;
        Process(drive);
        immediateHeave = h;
        immediateCross = c;
        immediateRock = r;
        fading.AdvanceModes(bodyIntegratedForce, bodyIntegratedMoment);
    }

private:
    void ClearOutput() noexcept
    {
        displacement = rotation = 0.0f;
        mainIntegratedForce = mainIntegratedMoment = 0.0f;
        bodyIntegratedForce = bodyIntegratedMoment = 0.0f;
    }

    void FaultReset() noexcept
    {
        for (int i = 0; i < activeModeCount; ++i)
            modes[activeModes[static_cast<std::size_t>(i)]].Reset();
        Reset();
        pendingModeReset_ = false;
    }

    void AdvanceModes(float force, float moment) noexcept
    {
        if (silent && force == 0.0f && moment == 0.0f)
        {
            pastHeave = pastRock = 0.0f;
            return;
        }
        silent = false;
        const bool resetNow = pendingModeReset_;
        pendingModeReset_ = false;
        const auto drive = math::Double2::Of(force, moment);
        double h = 0.0, r = 0.0;
        for (int i = 0; i < activeModeCount; ++i)
        {
            auto& m = modes[activeModes[static_cast<std::size_t>(i)]];
            if (resetNow)
                m.Reset();
            const auto state = m.Advance(drive);
            h += m.residueHeave * state[0];
            if (m.rocking)
            {
                h += m.residueCross * state[1];
                r += m.residueCross * state[0] + m.residueRock * state[1];
            }
        }
        pastHeave = static_cast<float>(h);
        pastRock = static_cast<float>(r);
        if (!math::IsFinite(pastHeave) || !math::IsFinite(pastRock))
        {
            FaultReset();
            return;
        }
        if (pastHeave == 0.0f && pastRock == 0.0f && force == 0.0f && moment == 0.0f)
        {
            bool allQuiet = true;
            for (int i = 0; i < activeModeCount; ++i)
            {
                const auto& m = modes[activeModes[static_cast<std::size_t>(i)]];
                const bool lane0Quiet = m.input1[0] == 0.0
                    && math::Abs(m.output1[0]) < 1.0e-100
                    && math::Abs(m.output2[0]) < 1.0e-100;
                const bool lane1Quiet = !m.rocking
                    || (m.input1[1] == 0.0
                        && math::Abs(m.output1[1]) < 1.0e-100
                        && math::Abs(m.output2[1]) < 1.0e-100);
                if (!lane0Quiet || !lane1Quiet)
                {
                    allQuiet = false;
                    break;
                }
            }
            if (allQuiet)
            {
                for (int i = 0; i < activeModeCount; ++i)
                    modes[activeModes[static_cast<std::size_t>(i)]].Reset();
                silent = true;
            }
        }
    }
};

} // namespace protocodus::dsp::modal
