#pragma once

// Four-pole nonlinear OTA ladder filter solved directly in continuous time:
//
//   dV_0/dt = w_0 * E(V_0) * H * tanh((u - k * H_fb * tanh((V_3 - c_in * u + V_os_fb) / H_fb) - V_0 + V_os_0) / H)
//   dV_i/dt = w_i * E(V_i) * H * tanh((V_{i-1} - V_i + V_os_i) / H)    (i = 1, 2, 3)
//
// where H is the stage thermal headroom, H_fb is the resonance feedback pair's
// headroom, k in [0, 8] is the resonance loop gain, w_i = gScale[i] * omegaStep
// is each stage's normalized angular rate (rad/sample), and E(V_i) = 1 + e * tanh(V_i / H)
// models the optional transistor Early-effect modulation.
//
// Integration uses spectral-radius-adaptive explicit Runge-Kutta tableaux over
// a shared 7-node causal input reconstruction grid (linear -> quadratic -> cubic
// startup, zero lookahead):
//   - Rk4Full     (4 RHS evals): |h * lambda| <= 1.25  (accuracy-limited, <-97 dB vs 96-substep ref)
//   - Rk4Half     (8 RHS evals): |h * lambda| <= 4.0   (2.0 per half-step, 72% of RK4 stability limit 2.785)
//   - MersonHalf (10 RHS evals): unconditional fallback (Merson stability radius ~3.55 real-axis, ~3.46 along dominant closed-loop root)
//
// Extracted from virtual-instrument-youknow (YouKnowEngine::OtaCascade).

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace protocodus::dsp::filters {

enum class OtaLadderSolverMode : std::uint8_t
{
    MersonHalfSteps = 0,
    Rk4HalfSteps,
    Rk4Single
};

enum class OtaLadderTanhMode : std::uint8_t
{
    Fast = 0,  // Double2-batched math::TanhFast across the 4 stages
    Exact      // Scalar math::Tanh (within 2 ulp)
};

class OtaCascade
{
public:
    static constexpr std::array<double, 7> kControlNodePositions {
        0.0, 1.0 / 6.0, 1.0 / 4.0, 1.0 / 2.0,
        2.0 / 3.0, 3.0 / 4.0, 1.0
    };

private:
    struct IntegrationNode
    {
        double position {};
        std::array<double, 2> linear {};
        std::array<double, 3> quadratic {};
        std::array<double, 4> cubic {};
    };

    static constexpr IntegrationNode MakeNode(double t) noexcept
    {
        return {
            t,
            { t, 1.0 - t },
            { 0.5 * t * (t + 1.0), 1.0 - t * t, 0.5 * t * (t - 1.0) },
            { t * (t + 1.0) * (t + 2.0) / 6.0,
              -(t - 1.0) * (t + 1.0) * (t + 2.0) / 2.0,
              (t - 1.0) * t * (t + 2.0) / 2.0,
              -(t - 1.0) * t * (t + 1.0) / 6.0 }
        };
    }

    static constexpr std::array<IntegrationNode, 7> MakeNodes() noexcept
    {
        return {
            MakeNode(kControlNodePositions[0]),
            MakeNode(kControlNodePositions[1]),
            MakeNode(kControlNodePositions[2]),
            MakeNode(kControlNodePositions[3]),
            MakeNode(kControlNodePositions[4]),
            MakeNode(kControlNodePositions[5]),
            MakeNode(kControlNodePositions[6])
        };
    }

public:

    // Optional per-node control trajectory across the 7 abscissae in [0, 1].
    struct ControlTrajectory
    {
        std::array<double, kControlNodePositions.size()> omegaStep {};
        std::array<double, kControlNodePositions.size()> feedback {};
        std::array<double, kControlNodePositions.size()> headroom {};
    };

    // Concrete tableaux resolved by PlanTableau:
    //   MersonHalf  0, 1/6, 1/6, 1/4, 1/2 | 1/2, 2/3, 2/3, 3/4, 1  (10 RHS evals)
    //   Rk4Half     0, 1/4, 1/4, 1/2      | 1/2, 3/4, 3/4, 1       ( 8 RHS evals)
    //   Rk4Full     0, 1/2, 1/2, 1                                 ( 4 RHS evals)
    enum class Tableau : std::uint8_t
    {
        MersonHalf = 0,
        Rk4Half,
        Rk4Full
    };

    static constexpr int kIntegrationSubsteps = 2;
    static constexpr int kMaxRhsEvaluationsPerInterval = 10;

    // Largest normalized step |h * lambda| over the whole interval that each
    // RK4 rung is allowed to take before PlanTableau escalates it.
    //
    // kSingleStepRk4Limit (1.25) is an accuracy bound: classic RK4 stays stable
    // along the negative real axis to ~2.785 and along the imaginary axis to
    // ~2.828; against a 96-substep reference solve across rate/cutoff/resonance
    // sweeps, 1.25 holds worst-case relative error to -97.5 dB (dominated by
    // causal input reconstruction rather than step size).
    //
    // kHalfStepRk4Limit (4.0, i.e. 2.0 per half-step, 72% of RK4's 2.785 limit)
    // is a stability bound: Merson's 5-stage region reaches ~3.55 on the real
    // axis (~3.46 along the dominant closed-loop root direction) per half-step,
    // preventing false limit cycles when per-stage omegaStep is capped at 0.9*pi.
    static constexpr double kSingleStepRk4Limit = 1.25;
    static constexpr double kHalfStepRk4Limit = 4.0;

    // Closed-loop spectral factor at the sanitized feedback ceiling of 8.0:
    // sqrt((1 + 2^(1/4))^2 + sqrt(2)), where q = 8^(1/4) / sqrt(2) = 2^(1/4).
    static constexpr double kMaximumClosedLoopSpectralFactor = 2.491353317928156;
    static constexpr double kMaximumOmegaStep = 2.8274333882308138; // 0.9 * pi (0.45 cycles/sample)
    static constexpr double kMaximumFeedback = 8.0;
    static constexpr double kMaximumInputReconstructionL1 = 1.631131;

    // Bitmask of which of the 7 control nodes each tableau reads.
    static constexpr unsigned int TableauNodeMask(Tableau tableau) noexcept
    {
        switch (tableau)
        {
            case Tableau::MersonHalf: return 0b1111111u;
            case Tableau::Rk4Half:    return 0b1101101u;
            case Tableau::Rk4Full:    return 0b1001001u;
        }
        return 0b1111111u;
    }

    static constexpr int TableauRhsEvaluations(Tableau tableau) noexcept
    {
        switch (tableau)
        {
            case Tableau::MersonHalf: return 10;
            case Tableau::Rk4Half:    return 8;
            case Tableau::Rk4Full:    return 4;
        }
        return 10;
    }

    // Bound on the 4-pole cascade's fastest closed-loop eigenvalue in units of
    // the small-signal pole: s/w = -1 + feedback^(1/4) * exp(i*(pi + 2*pi*m)/4),
    // whose farthest root has magnitude sqrt((1 + q)^2 + q^2) with
    // q = feedback^(1/4) / sqrt(2). Equals 1.0 at feedback = 0 and 2.49135 at 8.
    static double ClosedLoopSpectralFactor(double feedback) noexcept
    {
        const double bounded = math::Clamp(math::IsFinite(feedback) ? feedback : 0.0, 0.0, kMaximumFeedback);
        const double q = math::Sqrt(math::Sqrt(bounded)) * 0.70710678118654752440;
        const double real = 1.0 + q;
        const double factor = math::Sqrt(real * real + q * q);
        return math::Min(factor, kMaximumClosedLoopSpectralFactor);
    }

    // Select the cheapest admissible tableau for `mode`, `poleStep` (largest
    // effective stage omegaStep including gScale and Early-effect ceiling), and
    // `feedback`. Non-finite `poleStep` falls through to MersonHalf safely.
    static Tableau PlanTableau(OtaLadderSolverMode mode, double poleStep, double feedback) noexcept
    {
        if (mode == OtaLadderSolverMode::MersonHalfSteps)
            return Tableau::MersonHalf;
        if (poleStep * kMaximumClosedLoopSpectralFactor <= kSingleStepRk4Limit)
            return mode == OtaLadderSolverMode::Rk4Single ? Tableau::Rk4Full : Tableau::Rk4Half;
        const double normalisedStep = poleStep * ClosedLoopSpectralFactor(feedback);
        if (mode == OtaLadderSolverMode::Rk4Single && normalisedStep <= kSingleStepRk4Limit)
            return Tableau::Rk4Full;
        return normalisedStep <= kHalfStepRk4Limit ? Tableau::Rk4Half : Tableau::MersonHalf;
    }

    // Smooth cubic saturation approximation matching tanh's slope at 0 and
    // saturating cleanly to +/-1 at |value| >= 1.5 (for optional fast Early term).
    static double CubicEarlyTanh(double value) noexcept
    {
        const double magnitude = math::Abs(value);
        if (magnitude >= 1.5)
            return math::Copysign(1.0, value);
        return value * (1.0 - (4.0 / 27.0) * value * value);
    }

    // Capacitor voltages (the complete physical filter state).
    std::array<double, 4> state {};
    // Per-stage capacitor / transconductance spread (unity = matched poles).
    std::array<double, 4> gScale { 1.0, 1.0, 1.0, 1.0 };
    // Per-stage input offset voltages (volts).
    std::array<double, 4> offsetVoltage {};
    // Resonance OTA input offset voltage (volts; zero effect when feedback == 0).
    double resonanceOffsetVolts = 0.0;
    // Optional resonance OTA drive compensation coefficient (0 = standard feedback).
    double inputCompensationCoefficient = 0.0;
    // Loop headroom scaling: if fixedLoopHeadroom > 0, loop headroom is pinned
    // to fixedLoopHeadroom; otherwise loopHeadroom = loopHeadroomRatio * headroom.
    double loopHeadroomRatio = 1.0;
    double fixedLoopHeadroom = 0.0;
    // Optional Early-effect coefficient (>= 0; 0 disables Early-effect term).
    double earlyEffectAmount = 0.0;
    // When true and earlyEffectAmount > 0, uses CubicEarlyTanh for the Early term.
    bool useCubicEarly = false;

    void Reset() noexcept
    {
        state.fill(0.0);
        inputHistory_.fill(0.0);
        inputHistoryCount_ = 0;
        stageNoiseAt_ = {};
        stageNoiseHistory_ = {};
        stageNoiseHistoryCount_ = 0;
        stageNoiseActive_ = false;
        previousOmegaStep_ = 0.0;
        previousFeedback_ = 0.0;
        previousHeadroom_ = 0.0;
        parameterHistoryPrimed_ = false;
        lastTableau_ = Tableau::MersonHalf;
    }

    // Retain physical capacitor charge and the most recent input endpoint across
    // a sample-rate change; discard older endpoints belonging to the old grid
    // and rescale previousOmegaStep_ by nextStep / previousStep.
    void Retime(double previousStep, double nextStep) noexcept
    {
        inputHistory_.fill(inputHistory_[0]);
        inputHistoryCount_ = 0;
        for (auto& history : stageNoiseHistory_)
            history.fill(history[0]);
        stageNoiseHistoryCount_ = 0;
        if (parameterHistoryPrimed_)
        {
            const double previous = math::Max(math::IsFinite(previousStep) ? previousStep : 0.0, 0.0);
            const double next = math::Max(math::IsFinite(nextStep) ? nextStep : 0.0, 0.0);
            previousOmegaStep_ = math::Clamp(
                previous > 0.0 ? previousOmegaStep_ * next / previous : next,
                0.0, kMaximumOmegaStep);
        }
    }

    // Supply equivalent per-stage input noise voltages for the current sample.
    // Reconstructed at active solver nodes with the same causal degree-1/2/3 grid.
    void SetStageNoise(const std::array<double, 4>& volts) noexcept
    {
        stageNoiseActive_ = true;
        for (std::size_t stage = 0; stage < 4; ++stage)
        {
            auto& history = stageNoiseHistory_[stage];
            history[3] = history[2];
            history[2] = history[1];
            history[1] = history[0];
            history[0] = math::IsFinite(volts[stage]) ? volts[stage] : 0.0;
        }
        stageNoiseHistoryCount_ = math::Min(stageNoiseHistoryCount_ + 1, 3);
    }

    double Output() const noexcept { return state[3]; }
    Tableau LastTableau() const noexcept { return lastTableau_; }

    // Advance one sample interval and return the 4-pole low-pass output (state[3]).
    // `omegaStep` is normalized angular frequency 2 * pi * cutoffHz / sampleRate
    // (clamped to [0, 0.9*pi]); `feedback` in [0, 8] (self-oscillation onset at 4.0);
    // `headroom` > 0 sets the stage tanh thermal voltage scale.
    double Process(double input,
                   double omegaStep,
                   double feedback,
                   double headroom = 1.0,
                   const ControlTrajectory* trajectory = nullptr,
                   OtaLadderTanhMode tanhMode = OtaLadderTanhMode::Fast,
                   OtaLadderSolverMode solverMode = OtaLadderSolverMode::Rk4Single) noexcept
    {
        const double currentOmega = ClampOmegaStep(omegaStep);
        const double currentFeedback = math::Clamp(math::IsFinite(feedback) ? feedback : 0.0, 0.0, kMaximumFeedback);
        const double currentHeadroom = math::Max(math::IsFinite(headroom) ? headroom : 0.0, 1.0e-5);
        const double currentInput = math::IsFinite(input) ? input : 0.0;
        const double earlyAmount = math::Max(math::IsFinite(earlyEffectAmount) ? earlyEffectAmount : 0.0, 0.0);
        const bool applyEarlyEffect = earlyAmount > 0.0;

        if (!parameterHistoryPrimed_)
        {
            previousOmegaStep_ = currentOmega;
            previousFeedback_ = currentFeedback;
            previousHeadroom_ = currentHeadroom;
            parameterHistoryPrimed_ = true;
        }

        // Recover hostile / non-finite standalone state once per sample.
        if (!StateWithinBounds(64.0 * math::Max(1.0, currentHeadroom)))
        {
            state.fill(0.0);
            inputHistory_.fill(currentInput);
            inputHistoryCount_ = 2;
            previousOmegaStep_ = currentOmega;
            previousFeedback_ = currentFeedback;
            previousHeadroom_ = currentHeadroom;
            return 0.0;
        }

        constexpr std::size_t kPointCount = kControlNodePositions.size();
        constexpr std::array<IntegrationNode, kPointCount> nodes = MakeNodes();
        constexpr double kSubstep = 0.5;

        std::array<double, kPointCount> inputAt {};
        std::array<double, kPointCount> omegaAt {};
        std::array<double, kPointCount> feedbackAt {};
        std::array<double, kPointCount> headroomAt {};

        const bool constantTrajectoryOmega = trajectory != nullptr && AllSameBits(trajectory->omegaStep);
        const bool constantTrajectoryFeedback = trajectory != nullptr && AllSameBits(trajectory->feedback);
        const bool constantTrajectoryHeadroom = trajectory != nullptr && AllSameBits(trajectory->headroom);

        if (trajectory != nullptr)
        {
            if (constantTrajectoryOmega)
                omegaAt.fill(ClampOmegaStep(trajectory->omegaStep[0]));
            else
                for (std::size_t p = 0; p < kPointCount; ++p)
                    omegaAt[p] = ClampOmegaStep(trajectory->omegaStep[p]);

            if (constantTrajectoryFeedback)
                feedbackAt.fill(math::Clamp(math::IsFinite(trajectory->feedback[0]) ? trajectory->feedback[0] : 0.0,
                                            0.0, kMaximumFeedback));
            else
                for (std::size_t p = 0; p < kPointCount; ++p)
                    feedbackAt[p] = math::Clamp(math::IsFinite(trajectory->feedback[p]) ? trajectory->feedback[p] : 0.0,
                                                0.0, kMaximumFeedback);
        }

        Tableau plannedTableau = Tableau::MersonHalf;
        if (solverMode != OtaLadderSolverMode::MersonHalfSteps)
        {
            double planOmega = math::Max(previousOmegaStep_, currentOmega);
            double planFeedback = math::Max(previousFeedback_, currentFeedback);
            if (trajectory != nullptr)
            {
                if (constantTrajectoryOmega)
                    planOmega = math::Max(planOmega, omegaAt[0]);
                else
                    for (std::size_t p = 0; p < kPointCount; ++p)
                        planOmega = math::Max(planOmega, omegaAt[p]);

                if (constantTrajectoryFeedback)
                    planFeedback = math::Max(planFeedback, feedbackAt[0]);
                else
                    for (std::size_t p = 0; p < kPointCount; ++p)
                        planFeedback = math::Max(planFeedback, feedbackAt[p]);
            }
            double largestScale = 0.0;
            for (double s : gScale)
                largestScale = math::Max(largestScale, math::IsFinite(s) ? math::Max(0.0, s) : 1.0);
            const double earlyCeiling = applyEarlyEffect ? (1.0 + earlyAmount) : 1.0;
            // Per-stage rates are clamped to kMaximumOmegaStep after gScale below.
            const double cappedPoleStep = math::Min(planOmega * largestScale, kMaximumOmegaStep);
            plannedTableau = PlanTableau(solverMode, cappedPoleStep * earlyCeiling, planFeedback);
        }
        lastTableau_ = plannedTableau;

        const unsigned int nodeMask = TableauNodeMask(plannedTableau);
        if (stageNoiseActive_)
            PrepareStageNoise(nodeMask);

        const bool settledEndpointControls = trajectory == nullptr
            && previousOmegaStep_ == currentOmega
            && previousFeedback_ == currentFeedback
            && previousHeadroom_ == currentHeadroom;
        const bool constantOmega = settledEndpointControls || constantTrajectoryOmega;
        const bool constantHeadroom = settledEndpointControls || constantTrajectoryHeadroom;
        const double uniformOmega = settledEndpointControls
            ? currentOmega
            : (constantTrajectoryOmega ? omegaAt[0] : currentOmega);
        const double uniformHeadroom = settledEndpointControls
            ? currentHeadroom
            : (constantTrajectoryHeadroom
                ? math::Max(math::IsFinite(trajectory->headroom[0]) ? trajectory->headroom[0] : 0.0, 1.0e-5)
                : currentHeadroom);
        if (constantHeadroom)
            headroomAt.fill(uniformHeadroom);

        for (std::size_t point = 0; point < kPointCount; ++point)
        {
            if (((nodeMask >> point) & 1u) == 0u)
                continue;
            if (inputHistoryCount_ == 0)
            {
                inputAt[point] = nodes[point].linear[0] * currentInput
                               + nodes[point].linear[1] * inputHistory_[0];
            }
            else if (inputHistoryCount_ == 1)
            {
                inputAt[point] = nodes[point].quadratic[0] * currentInput
                               + nodes[point].quadratic[1] * inputHistory_[0]
                               + nodes[point].quadratic[2] * inputHistory_[1];
            }
            else
            {
                inputAt[point] = nodes[point].cubic[0] * currentInput
                               + nodes[point].cubic[1] * inputHistory_[0]
                               + nodes[point].cubic[2] * inputHistory_[1]
                               + nodes[point].cubic[3] * inputHistory_[2];
            }

            if (settledEndpointControls)
            {
                omegaAt[point] = currentOmega;
                feedbackAt[point] = currentFeedback;
            }
            else if (trajectory != nullptr)
            {
                if (!constantTrajectoryHeadroom)
                    headroomAt[point] = math::Max(
                        math::IsFinite(trajectory->headroom[point]) ? trajectory->headroom[point] : 0.0,
                        1.0e-5);
            }
            else
            {
                const double pos = nodes[point].position;
                omegaAt[point] = previousOmegaStep_ + pos * (currentOmega - previousOmegaStep_);
                feedbackAt[point] = previousFeedback_ + pos * (currentFeedback - previousFeedback_);
                headroomAt[point] = math::Max(
                    previousHeadroom_ + pos * (currentHeadroom - previousHeadroom_), 1.0e-5);
            }
        }

        const bool useFixedLoopHeadroom = math::IsFinite(fixedLoopHeadroom) && fixedLoopHeadroom > 0.0;
        const double safeLoopRatio = (math::IsFinite(loopHeadroomRatio) && loopHeadroomRatio > 0.0)
                                   ? loopHeadroomRatio : 1.0;
        auto loopHeadroomForNode = [&](double h) noexcept -> double {
            return useFixedLoopHeadroom ? math::Max(fixedLoopHeadroom, 1.0e-5)
                                        : math::Max(safeLoopRatio * h, 1.0e-5);
        };

        std::array<double, kPointCount> loopHeadroomAt {};
        std::array<double, kPointCount> inverseLoopHeadroomAt {};
        if (constantHeadroom || useFixedLoopHeadroom)
        {
            const double lh = loopHeadroomForNode(uniformHeadroom);
            loopHeadroomAt.fill(lh);
            inverseLoopHeadroomAt.fill(1.0 / lh);
        }
        else
        {
            for (std::size_t p = 0; p < kPointCount; ++p)
            {
                if (((nodeMask >> p) & 1u) == 0u)
                    continue;
                loopHeadroomAt[p] = loopHeadroomForNode(headroomAt[p]);
                inverseLoopHeadroomAt[p] = 1.0 / loopHeadroomAt[p];
            }
        }

        std::array<double, kPointCount> inverseHeadroomAt {};
        if (constantHeadroom)
            inverseHeadroomAt.fill(1.0 / uniformHeadroom);
        else
            for (std::size_t p = 0; p < kPointCount; ++p)
                if (((nodeMask >> p) & 1u) != 0u)
                    inverseHeadroomAt[p] = 1.0 / headroomAt[p];

        std::array<double, 4> safeScale {};
        std::array<std::array<double, 4>, kPointCount> stageOffset {};
        for (std::size_t s = 0; s < 4; ++s)
        {
            safeScale[s] = math::IsFinite(gScale[s]) ? math::Max(0.0, gScale[s]) : 1.0;
            const double baseOff = math::IsFinite(offsetVoltage[s]) ? offsetVoltage[s] : 0.0;
            for (std::size_t p = 0; p < kPointCount; ++p)
            {
                if (((nodeMask >> p) & 1u) != 0u)
                    stageOffset[p][s] = baseOff + (stageNoiseActive_ ? stageNoiseAt_[p][s] : 0.0);
            }
        }

        // Apply per-stage spread BEFORE the 0.9*pi numerical cap so no stage
        // can exceed Merson's stability boundary under spread > 1.
        std::array<std::array<double, 4>, kPointCount> stageOmegaAt {};
        if (constantOmega)
        {
            std::array<double, 4> rates {};
            for (std::size_t s = 0; s < 4; ++s)
                rates[s] = ClampOmegaStep(uniformOmega * safeScale[s]);
            stageOmegaAt.fill(rates);
        }
        else
        {
            for (std::size_t p = 0; p < kPointCount; ++p)
            {
                if (((nodeMask >> p) & 1u) == 0u)
                    continue;
                for (std::size_t s = 0; s < 4; ++s)
                    stageOmegaAt[p][s] = ClampOmegaStep(omegaAt[p] * safeScale[s]);
            }
        }

        const double resComp = math::IsFinite(inputCompensationCoefficient) ? inputCompensationCoefficient : 0.0;
        const double resOff = math::IsFinite(resonanceOffsetVolts) ? resonanceOffsetVolts : 0.0;

        auto integrateSteps = [&](auto tableauTag, const auto& derivative) noexcept {
            constexpr Tableau tableau = decltype(tableauTag)::value;
            if constexpr (tableau == Tableau::MersonHalf)
            {
                for (int step = 0; step < kIntegrationSubsteps; ++step)
                {
                    const std::size_t origin = static_cast<std::size_t>(3 * step);
                    const auto k1 = derivative(state, inputAt[origin], origin);
                    const auto k2 = derivative(AdvanceOne(state, k1, kSubstep / 3.0),
                                               inputAt[origin + 1u], origin + 1u);
                    const auto k3 = derivative(AdvanceTwo(state, kSubstep, k1, 1.0 / 6.0, k2, 1.0 / 6.0),
                                               inputAt[origin + 1u], origin + 1u);
                    const auto k4 = derivative(AdvanceTwo(state, kSubstep, k1, 1.0 / 8.0, k3, 3.0 / 8.0),
                                               inputAt[origin + 2u], origin + 2u);
                    const auto k5 = derivative(AdvanceThree(state, kSubstep, k1, 0.5, k3, -1.5, k4, 2.0),
                                               inputAt[origin + 3u], origin + 3u);
                    state = AdvanceThree(state, kSubstep, k1, 1.0 / 6.0, k4, 2.0 / 3.0, k5, 1.0 / 6.0);
                }
            }
            else
            {
                constexpr bool halfSteps = (tableau == Tableau::Rk4Half);
                constexpr int steps = halfSteps ? 2 : 1;
                constexpr double stepSize = halfSteps ? 0.5 : 1.0;
                for (int step = 0; step < steps; ++step)
                {
                    const std::size_t start = halfSteps ? static_cast<std::size_t>(3 * step) : 0u;
                    const std::size_t middle = halfSteps ? static_cast<std::size_t>(2 + 3 * step) : 3u;
                    const std::size_t end = halfSteps ? static_cast<std::size_t>(3 + 3 * step) : 6u;
                    const auto k1 = derivative(state, inputAt[start], start);
                    const auto k2 = derivative(AdvanceOne(state, k1, 0.5 * stepSize), inputAt[middle], middle);
                    const auto k3 = derivative(AdvanceOne(state, k2, 0.5 * stepSize), inputAt[middle], middle);
                    const auto k4 = derivative(AdvanceOne(state, k3, stepSize), inputAt[end], end);
                    state = AdvanceFour(state, stepSize, k1, 1.0 / 6.0, k2, 1.0 / 3.0, k3, 1.0 / 3.0, k4, 1.0 / 6.0);
                }
            }
        };

        // Fast SIMD kernel: batches the 4 stage tanh calls into two Double2::TanhFast
        // evaluations (the feedback return stays scalar because stage 0 depends on it).
        auto runFast = [&](auto tableauTag) noexcept {
            auto derivative = [&](std::array<double, 4> value, double drive, std::size_t point) noexcept {
                const double invH = inverseHeadroomAt[point];
                const double runH = headroomAt[point];
                const double loopReturn = feedbackAt[point] == 0.0
                    ? drive
                    : drive - feedbackAt[point] * loopHeadroomAt[point]
                        * math::TanhFast((value[3] - resComp * drive + resOff) * inverseLoopHeadroomAt[point]);

                const math::Double2 arg01 = math::Double2::Of(
                    (loopReturn - value[0] + stageOffset[point][0]) * invH,
                    (value[0] - value[1] + stageOffset[point][1]) * invH);
                const math::Double2 arg23 = math::Double2::Of(
                    (value[1] - value[2] + stageOffset[point][2]) * invH,
                    (value[2] - value[3] + stageOffset[point][3]) * invH);
                const math::Double2 t01 = math::TanhFast(arg01);
                const math::Double2 t23 = math::TanhFast(arg23);

                std::array<double, 4> early { 1.0, 1.0, 1.0, 1.0 };
                if (applyEarlyEffect)
                {
                    if (useCubicEarly)
                    {
                        for (std::size_t s = 0; s < 4; ++s)
                            early[s] = 1.0 + earlyAmount * CubicEarlyTanh(value[s] * invH);
                    }
                    else
                    {
                        const math::Double2 e01 = math::TanhFast(math::Double2::Of(value[0] * invH, value[1] * invH));
                        const math::Double2 e23 = math::TanhFast(math::Double2::Of(value[2] * invH, value[3] * invH));
                        early[0] = 1.0 + earlyAmount * e01[0];
                        early[1] = 1.0 + earlyAmount * e01[1];
                        early[2] = 1.0 + earlyAmount * e23[0];
                        early[3] = 1.0 + earlyAmount * e23[1];
                    }
                }

                return std::array<double, 4> {
                    stageOmegaAt[point][0] * early[0] * runH * t01[0],
                    stageOmegaAt[point][1] * early[1] * runH * t01[1],
                    stageOmegaAt[point][2] * early[2] * runH * t23[0],
                    stageOmegaAt[point][3] * early[3] * runH * t23[1]
                };
            };
            integrateSteps(tableauTag, derivative);
        };

        auto runExact = [&](auto tableauTag) noexcept {
            auto derivative = [&](std::array<double, 4> value, double drive, std::size_t point) noexcept {
                const double runH = headroomAt[point];
                const double loopReturn = feedbackAt[point] == 0.0
                    ? drive
                    : drive - feedbackAt[point] * loopHeadroomAt[point]
                        * math::Tanh((value[3] - resComp * drive + resOff) / loopHeadroomAt[point]);
                std::array<double, 4> result {};
                double previous = loopReturn;
                for (std::size_t s = 0; s < 4; ++s)
                {
                    double early = 1.0;
                    if (applyEarlyEffect)
                    {
                        const double normV = value[s] / runH;
                        early = 1.0 + earlyAmount * (useCubicEarly ? CubicEarlyTanh(normV) : math::Tanh(normV));
                    }
                    result[s] = stageOmegaAt[point][s] * early * runH
                              * math::Tanh((previous - value[s] + stageOffset[point][s]) / runH);
                    previous = value[s];
                }
                return result;
            };
            integrateSteps(tableauTag, derivative);
        };

        if (tanhMode == OtaLadderTanhMode::Fast)
        {
            switch (plannedTableau)
            {
                case Tableau::Rk4Full:
                    runFast(std::integral_constant<Tableau, Tableau::Rk4Full> {});
                    break;
                case Tableau::Rk4Half:
                    runFast(std::integral_constant<Tableau, Tableau::Rk4Half> {});
                    break;
                case Tableau::MersonHalf:
                default:
                    runFast(std::integral_constant<Tableau, Tableau::MersonHalf> {});
                    break;
            }
        }
        else
        {
            switch (plannedTableau)
            {
                case Tableau::Rk4Full:
                    runExact(std::integral_constant<Tableau, Tableau::Rk4Full> {});
                    break;
                case Tableau::Rk4Half:
                    runExact(std::integral_constant<Tableau, Tableau::Rk4Half> {});
                    break;
                case Tableau::MersonHalf:
                default:
                    runExact(std::integral_constant<Tableau, Tableau::MersonHalf> {});
                    break;
            }
        }

        for (std::size_t i = inputHistory_.size() - 1u; i > 0u; --i)
            inputHistory_[i] = inputHistory_[i - 1u];
        inputHistory_[0] = currentInput;
        inputHistoryCount_ = math::Min(inputHistoryCount_ + 1, 2);
        previousOmegaStep_ = currentOmega;
        previousFeedback_ = currentFeedback;
        previousHeadroom_ = currentHeadroom;

        for (double& s : state)
            s = math::FlushDenormal(s);

        return state[3];
    }

private:
    static double ClampOmegaStep(double omegaStep) noexcept
    {
        if (!math::IsFinite(omegaStep))
            return 0.0;
        return math::Clamp(omegaStep, 0.0, kMaximumOmegaStep);
    }

    static bool AllSameBits(const std::array<double, 7>& values) noexcept
    {
        const std::uint64_t first = math::BitsOf(values[0]);
        for (std::size_t i = 1; i < values.size(); ++i)
            if (math::BitsOf(values[i]) != first)
                return false;
        return true;
    }

    bool StateWithinBounds(double limit) const noexcept
    {
        for (double s : state)
            if (!math::IsFinite(s) || math::Abs(s) > limit)
                return false;
        return true;
    }

    static std::array<double, 4> AdvanceOne(const std::array<double, 4>& origin,
                                            const std::array<double, 4>& slope,
                                            double distance) noexcept
    {
        return {
            origin[0] + distance * slope[0],
            origin[1] + distance * slope[1],
            origin[2] + distance * slope[2],
            origin[3] + distance * slope[3]
        };
    }

    static std::array<double, 4> AdvanceTwo(const std::array<double, 4>& origin,
                                            double step,
                                            const std::array<double, 4>& a, double wa,
                                            const std::array<double, 4>& b, double wb) noexcept
    {
        return {
            origin[0] + step * (wa * a[0] + wb * b[0]),
            origin[1] + step * (wa * a[1] + wb * b[1]),
            origin[2] + step * (wa * a[2] + wb * b[2]),
            origin[3] + step * (wa * a[3] + wb * b[3])
        };
    }

    static std::array<double, 4> AdvanceThree(const std::array<double, 4>& origin,
                                              double step,
                                              const std::array<double, 4>& a, double wa,
                                              const std::array<double, 4>& b, double wb,
                                              const std::array<double, 4>& c, double wc) noexcept
    {
        return {
            origin[0] + step * (wa * a[0] + wb * b[0] + wc * c[0]),
            origin[1] + step * (wa * a[1] + wb * b[1] + wc * c[1]),
            origin[2] + step * (wa * a[2] + wb * b[2] + wc * c[2]),
            origin[3] + step * (wa * a[3] + wb * b[3] + wc * c[3])
        };
    }

    static std::array<double, 4> AdvanceFour(const std::array<double, 4>& origin,
                                             double step,
                                             const std::array<double, 4>& a, double wa,
                                             const std::array<double, 4>& b, double wb,
                                             const std::array<double, 4>& c, double wc,
                                             const std::array<double, 4>& d, double wd) noexcept
    {
        return {
            origin[0] + step * (wa * a[0] + wb * b[0] + wc * c[0] + wd * d[0]),
            origin[1] + step * (wa * a[1] + wb * b[1] + wc * c[1] + wd * d[1]),
            origin[2] + step * (wa * a[2] + wb * b[2] + wc * c[2] + wd * d[2]),
            origin[3] + step * (wa * a[3] + wb * b[3] + wc * c[3] + wd * d[3])
        };
    }

    void PrepareStageNoise(unsigned int nodeMask) noexcept
    {
        constexpr std::array<IntegrationNode, 7> nodes = MakeNodes();
        for (std::size_t stage = 0; stage < 4; ++stage)
        {
            const auto& h = stageNoiseHistory_[stage];
            stageNoiseAt_.front()[stage] = h[1];
            stageNoiseAt_.back()[stage] = h[0];
        }
        const int degree = stageNoiseHistoryCount_ <= 1 ? 1
                         : (stageNoiseHistoryCount_ == 2 ? 2 : 3);
        for (std::size_t point = 1; point + 1 < stageNoiseAt_.size(); ++point)
        {
            if (((nodeMask >> point) & 1u) == 0u)
                continue;
            for (std::size_t stage = 0; stage < 4; ++stage)
            {
                const auto& h = stageNoiseHistory_[stage];
                if (degree == 1)
                {
                    stageNoiseAt_[point][stage] = nodes[point].linear[0] * h[0]
                                                + nodes[point].linear[1] * h[1];
                }
                else if (degree == 2)
                {
                    stageNoiseAt_[point][stage] = nodes[point].quadratic[0] * h[0]
                                                + nodes[point].quadratic[1] * h[1]
                                                + nodes[point].quadratic[2] * h[2];
                }
                else
                {
                    stageNoiseAt_[point][stage] = nodes[point].cubic[0] * h[0]
                                                + nodes[point].cubic[1] * h[1]
                                                + nodes[point].cubic[2] * h[2]
                                                + nodes[point].cubic[3] * h[3];
                }
            }
        }
    }

    std::array<double, 3> inputHistory_ {};
    int inputHistoryCount_ = 0;
    std::array<std::array<double, 4>, kControlNodePositions.size()> stageNoiseAt_ {};
    std::array<std::array<double, 4>, 4> stageNoiseHistory_ {};
    int stageNoiseHistoryCount_ = 0;
    bool stageNoiseActive_ = false;
    double previousOmegaStep_ = 0.0;
    double previousFeedback_ = 0.0;
    double previousHeadroom_ = 0.0;
    bool parameterHistoryPrimed_ = false;
    Tableau lastTableau_ = Tableau::MersonHalf;
};

} // namespace protocodus::dsp::filters
