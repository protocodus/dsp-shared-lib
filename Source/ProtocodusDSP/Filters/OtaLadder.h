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
// Includes Double2 pair and Float4 quad settled SIMD solvers sharing the same
// adaptive tableaux, control trajectories, and Math/Simd.h TanhFast kernels.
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

// Lightweight per-call configuration for settled SIMD pair/quad solvers.
// When overrideEarly is false (default), each cascade's stored
// earlyEffectAmount and useCubicEarly are used; when true, all lanes share
// earlyAmount and useCubicEarly from this struct.
struct OtaLadderSettledOptions
{
    double earlyAmount = 0.0;
    bool overrideEarly = false;
    bool useCubicEarly = false;
    OtaLadderSolverMode solverMode = OtaLadderSolverMode::Rk4Single;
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

    static constexpr std::array<std::array<float, 4>, 7> MakeFloatCubicWeights() noexcept
    {
        constexpr auto nodes = MakeNodes();
        std::array<std::array<float, 4>, 7> result {};
        for (std::size_t p = 0; p < 7; ++p)
        {
            result[p] = {
                static_cast<float>(nodes[p].cubic[0]),
                static_cast<float>(nodes[p].cubic[1]),
                static_cast<float>(nodes[p].cubic[2]),
                static_cast<float>(nodes[p].cubic[3])
            };
        }
        return result;
    }

public:
    // Optional per-node control trajectory across the 7 abscissae in [0, 1].
    // Set uniform* = true when the caller already filled all 7 nodes with a
    // constant value to skip the per-sample 7-node bit comparison scan.
    struct ControlTrajectory
    {
        std::array<double, kControlNodePositions.size()> omegaStep {};
        std::array<double, kControlNodePositions.size()> feedback {};
        std::array<double, kControlNodePositions.size()> headroom {};
        bool uniformOmega = false;
        bool uniformFeedback = false;
        bool uniformHeadroom = false;
    };

    using SettledOptions = OtaLadderSettledOptions;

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
    static constexpr double kSingleStepRk4Limit = 1.25;
    static constexpr double kHalfStepRk4Limit = 4.0;
    // Merson stability radius is ~3.55 real-axis / ~3.46 along dominant closed-loop
    // root. When Early effect pushes |h * lambda| past 2 half-steps' safe limit
    // (6.5 total, 3.25 per half-step), ProcessImpl subdivides into enough Merson
    // steps to keep each substep <= kMersonSubstepLimit.
    static constexpr double kMersonHalfStepLimit = 6.5;
    static constexpr double kMersonSubstepLimit = 2.75;
    static constexpr double kMaximumEarlyAmount = 0.99;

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
    // the small-signal pole.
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

    // Substep count for Merson integration: stays at 2 half-steps unless Early
    // effect pushes the closed-loop spectral radius beyond Merson's 2-step limit.
    static int PlanMersonSubsteps(double poleStep, double feedback, bool applyEarlyEffect) noexcept
    {
        if (!applyEarlyEffect)
            return kIntegrationSubsteps;
        const double normalisedStep = poleStep * ClosedLoopSpectralFactor(feedback);
        if (!(normalisedStep > kMersonHalfStepLimit))
            return kIntegrationSubsteps;
        if (!(normalisedStep <= 16.0 * kMersonSubstepLimit))
            return 16;
        const int needed = static_cast<int>(math::Ceil(normalisedStep / kMersonSubstepLimit));
        return math::Clamp(needed, kIntegrationSubsteps + 1, 16);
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
    std::array<float, 4> gScale { 1.0f, 1.0f, 1.0f, 1.0f };
    // Per-stage input offset voltages (volts).
    std::array<float, 4> offsetVoltage {};
    // Resonance OTA input offset voltage (volts; zero effect when feedback == 0).
    float resonanceOffsetVolts = 0.0f;
    // Optional resonance OTA drive compensation coefficient (0 = standard feedback).
    float inputCompensationCoefficient = 0.0f;
    // Loop headroom scaling: if fixedLoopHeadroom > 0, loop headroom is pinned
    // to fixedLoopHeadroom; otherwise loopHeadroom = loopHeadroomRatio * headroom.
    float loopHeadroomRatio = 1.0f;
    float fixedLoopHeadroom = 0.0f;
    // Optional Early-effect coefficient (>= 0; 0 disables Early-effect term).
    float earlyEffectAmount = 0.0f;

private:
    // Packed after 84 bytes of public state/floats so all doubles stay 8-byte
    // aligned with zero wasted padding (total sizeof(OtaCascade) == 496 B <= 504 B).
    int inputHistoryCount_ = 0;
    std::array<double, 3> inputHistory_ {};
    std::array<std::array<double, 4>, kControlNodePositions.size()> stageNoiseAt_ {};
    std::array<std::array<double, 4>, 4> stageNoiseHistory_ {};
    double previousOmegaStep_ = 0.0;
    double previousFeedback_ = 0.0;
    double previousHeadroom_ = 0.0;
    int stageNoiseHistoryCount_ = 0;
    bool stageNoiseActive_ = false;
    bool parameterHistoryPrimed_ = false;
    Tableau lastTableau_ = Tableau::MersonHalf;

public:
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
        const double earlyAmt = SanitizeEarlyAmount(static_cast<double>(earlyEffectAmount));
        return ProcessImpl(input, omegaStep, feedback, headroom, trajectory,
                           tanhMode, solverMode, earlyAmt, useCubicEarly);
    }

    // Advance two settled cascades together in Double2 SIMD across any matched
    // tableau (Rk4Full, Rk4Half, or MersonHalf). Returns false without modifying
    // either cascade or output if either lane is unprimed, out of bounds, has a
    // mismatched Early mode, or plans a different tableau.
    static bool TryProcessSettledPair(
        OtaCascade& first, double firstInput, double firstOmegaStep,
        double firstFeedback, double firstHeadroom,
        OtaCascade& second, double secondInput, double secondOmegaStep,
        double secondFeedback, double secondHeadroom,
        double& firstOutput, double& secondOutput,
        const ControlTrajectory* firstTrajectory = nullptr,
        const ControlTrajectory* secondTrajectory = nullptr,
        const SettledOptions& options = {}) noexcept
    {
        bool cubicEarly = false;
        double e0 = 0.0;
        double e1 = 0.0;
        if (!ResolvePairEarly(first, second, options, cubicEarly, e0, e1))
            return false;

        SettledLaneMeta meta0 {};
        SettledLaneMeta meta1 {};
        if (!CheckSettledLane(first, firstInput, firstOmegaStep, firstFeedback, firstHeadroom,
                              firstTrajectory, 1.0 + e0, options.solverMode, meta0)
            || !CheckSettledLane(second, secondInput, secondOmegaStep, secondFeedback, secondHeadroom,
                                 secondTrajectory, 1.0 + e1, options.solverMode, meta1)
            || meta0.tableau != meta1.tableau)
            return false;

        const bool applyEarly = (e0 > 0.0 || e1 > 0.0);
        const math::Double2 earlyVec = math::Double2::Of(e0, e1);
        if (meta0.tableau == Tableau::MersonHalf)
        {
            return RunSettledMersonPair(first, meta0, second, meta1,
                                        applyEarly, cubicEarly, earlyVec,
                                        firstOutput, secondOutput,
                                        firstTrajectory, secondTrajectory);
        }
        return RunSettledRk4Pair(first, meta0, second, meta1,
                                 applyEarly, cubicEarly, earlyVec,
                                 firstOutput, secondOutput,
                                 firstTrajectory, secondTrajectory);
    }

    // Double2 settled pair restricted to RK4 tableaux (Rk4Full / Rk4Half).
    static bool TryProcessSettledRk4Pair(
        OtaCascade& first, double firstInput, double firstOmegaStep,
        double firstFeedback, double firstHeadroom,
        OtaCascade& second, double secondInput, double secondOmegaStep,
        double secondFeedback, double secondHeadroom,
        double& firstOutput, double& secondOutput,
        const ControlTrajectory* firstTrajectory = nullptr,
        const ControlTrajectory* secondTrajectory = nullptr,
        const SettledOptions& options = {}) noexcept
    {
        bool cubicEarly = false;
        double e0 = 0.0;
        double e1 = 0.0;
        if (!ResolvePairEarly(first, second, options, cubicEarly, e0, e1))
            return false;

        SettledLaneMeta meta0 {};
        SettledLaneMeta meta1 {};
        if (!CheckSettledLane(first, firstInput, firstOmegaStep, firstFeedback, firstHeadroom,
                              firstTrajectory, 1.0 + e0, options.solverMode, meta0)
            || !CheckSettledLane(second, secondInput, secondOmegaStep, secondFeedback, secondHeadroom,
                                 secondTrajectory, 1.0 + e1, options.solverMode, meta1)
            || meta0.tableau != meta1.tableau
            || meta0.tableau == Tableau::MersonHalf)
            return false;

        return RunSettledRk4Pair(first, meta0, second, meta1,
                                 (e0 > 0.0 || e1 > 0.0), cubicEarly, math::Double2::Of(e0, e1),
                                 firstOutput, secondOutput,
                                 firstTrajectory, secondTrajectory);
    }

    // Double2 settled pair restricted to MersonHalf.
    static bool TryProcessSettledMersonPair(
        OtaCascade& first, double firstInput, double firstOmegaStep,
        double firstFeedback, double firstHeadroom,
        OtaCascade& second, double secondInput, double secondOmegaStep,
        double secondFeedback, double secondHeadroom,
        double& firstOutput, double& secondOutput,
        const ControlTrajectory* firstTrajectory = nullptr,
        const ControlTrajectory* secondTrajectory = nullptr,
        const SettledOptions& options = {}) noexcept
    {
        bool cubicEarly = false;
        double e0 = 0.0;
        double e1 = 0.0;
        if (!ResolvePairEarly(first, second, options, cubicEarly, e0, e1))
            return false;

        SettledLaneMeta meta0 {};
        SettledLaneMeta meta1 {};
        if (!CheckSettledLane(first, firstInput, firstOmegaStep, firstFeedback, firstHeadroom,
                              firstTrajectory, 1.0 + e0, options.solverMode, meta0)
            || !CheckSettledLane(second, secondInput, secondOmegaStep, secondFeedback, secondHeadroom,
                                 secondTrajectory, 1.0 + e1, options.solverMode, meta1)
            || meta0.tableau != Tableau::MersonHalf
            || meta1.tableau != Tableau::MersonHalf)
            return false;

        return RunSettledMersonPair(first, meta0, second, meta1,
                                    (e0 > 0.0 || e1 > 0.0), cubicEarly, math::Double2::Of(e0, e1),
                                    firstOutput, secondOutput,
                                    firstTrajectory, secondTrajectory);
    }

    // Always-succeeding pair wrapper: runs Double2 SIMD when eligible, otherwise
    // falls back cleanly to scalar Process on each lane.
    static void ProcessSettledPair(
        OtaCascade& first, double firstInput, double firstOmegaStep,
        double firstFeedback, double firstHeadroom,
        OtaCascade& second, double secondInput, double secondOmegaStep,
        double secondFeedback, double secondHeadroom,
        double& firstOutput, double& secondOutput,
        const ControlTrajectory* firstTrajectory = nullptr,
        const ControlTrajectory* secondTrajectory = nullptr,
        const SettledOptions& options = {}) noexcept
    {
        if (TryProcessSettledPair(first, firstInput, firstOmegaStep, firstFeedback, firstHeadroom,
                                  second, secondInput, secondOmegaStep, secondFeedback, secondHeadroom,
                                  firstOutput, secondOutput, firstTrajectory, secondTrajectory, options))
            return;

        const double e0 = options.overrideEarly
            ? SanitizeEarlyAmount(options.earlyAmount)
            : SanitizeEarlyAmount(static_cast<double>(first.earlyEffectAmount));
        const double e1 = options.overrideEarly
            ? SanitizeEarlyAmount(options.earlyAmount)
            : SanitizeEarlyAmount(static_cast<double>(second.earlyEffectAmount));
        const bool c0 = options.overrideEarly ? options.useCubicEarly : first.useCubicEarly;
        const bool c1 = options.overrideEarly ? options.useCubicEarly : second.useCubicEarly;
        firstOutput = first.ProcessImpl(firstInput, firstOmegaStep, firstFeedback, firstHeadroom,
                                        firstTrajectory, OtaLadderTanhMode::Fast, options.solverMode, e0, c0);
        secondOutput = second.ProcessImpl(secondInput, secondOmegaStep, secondFeedback, secondHeadroom,
                                          secondTrajectory, OtaLadderTanhMode::Fast, options.solverMode, e1, c1);
    }

    // Advance four settled cascades together in Float4 SIMD across any matched
    // tableau (Rk4Full, Rk4Half, or MersonHalf). Returns false without modifying
    // any cascade or output on precondition/tableau mismatch.
    static bool TryProcessSettledQuad(
        const std::array<OtaCascade*, 4>& cascades,
        const std::array<double, 4>& inputs,
        const std::array<double, 4>& omegaSteps,
        const std::array<double, 4>& feedbacks,
        const std::array<double, 4>& headrooms,
        std::array<double, 4>& outputs,
        const std::array<const ControlTrajectory*, 4>* trajectories = nullptr,
        const SettledOptions& options = {}) noexcept
    {
        for (std::size_t lane = 0; lane < 4; ++lane)
            if (cascades[lane] == nullptr)
                return false;

        bool cubicEarly = false;
        std::array<double, 4> earlyAmt {};
        if (!ResolveQuadEarly(cascades, options, cubicEarly, earlyAmt))
            return false;

        std::array<SettledLaneMeta, 4> metas {};
        for (std::size_t lane = 0; lane < 4; ++lane)
        {
            const ControlTrajectory* traj = trajectories != nullptr ? (*trajectories)[lane] : nullptr;
            if (!CheckSettledLane(*cascades[lane], inputs[lane], omegaSteps[lane],
                                  feedbacks[lane], headrooms[lane], traj,
                                  1.0 + earlyAmt[lane], options.solverMode, metas[lane])
                || !QuadLaneWithinFloatRange(*cascades[lane], metas[lane], traj))
                return false;
        }
        const Tableau shared = metas[0].tableau;
        if (metas[1].tableau != shared || metas[2].tableau != shared || metas[3].tableau != shared)
            return false;

        const bool applyEarly = (earlyAmt[0] > 0.0 || earlyAmt[1] > 0.0 || earlyAmt[2] > 0.0 || earlyAmt[3] > 0.0);
        const math::Float4 earlyVec = math::Float4::Of(
            static_cast<float>(earlyAmt[0]), static_cast<float>(earlyAmt[1]),
            static_cast<float>(earlyAmt[2]), static_cast<float>(earlyAmt[3]));
        if (shared == Tableau::MersonHalf)
            return RunSettledMersonQuad(cascades, metas, applyEarly, cubicEarly, earlyVec, outputs, trajectories);
        return RunSettledRk4Quad(cascades, metas, applyEarly, cubicEarly, earlyVec, outputs, trajectories);
    }

    // Float4 settled quad restricted to MersonHalf (keeping lower-cutoff lanes
    // in Double2 TryProcessSettledPair when desired).
    static bool TryProcessSettledMersonQuad(
        const std::array<OtaCascade*, 4>& cascades,
        const std::array<double, 4>& inputs,
        const std::array<double, 4>& omegaSteps,
        const std::array<double, 4>& feedbacks,
        const std::array<double, 4>& headrooms,
        std::array<double, 4>& outputs,
        const std::array<const ControlTrajectory*, 4>* trajectories = nullptr,
        const SettledOptions& options = {}) noexcept
    {
        for (std::size_t lane = 0; lane < 4; ++lane)
            if (cascades[lane] == nullptr)
                return false;

        bool cubicEarly = false;
        std::array<double, 4> earlyAmt {};
        if (!ResolveQuadEarly(cascades, options, cubicEarly, earlyAmt))
            return false;

        std::array<SettledLaneMeta, 4> metas {};
        for (std::size_t lane = 0; lane < 4; ++lane)
        {
            const ControlTrajectory* traj = trajectories != nullptr ? (*trajectories)[lane] : nullptr;
            if (!CheckSettledLane(*cascades[lane], inputs[lane], omegaSteps[lane],
                                  feedbacks[lane], headrooms[lane], traj,
                                  1.0 + earlyAmt[lane], options.solverMode, metas[lane])
                || metas[lane].tableau != Tableau::MersonHalf
                || !QuadLaneWithinFloatRange(*cascades[lane], metas[lane], traj))
                return false;
        }

        const bool applyEarly = (earlyAmt[0] > 0.0 || earlyAmt[1] > 0.0 || earlyAmt[2] > 0.0 || earlyAmt[3] > 0.0);
        const math::Float4 earlyVec = math::Float4::Of(
            static_cast<float>(earlyAmt[0]), static_cast<float>(earlyAmt[1]),
            static_cast<float>(earlyAmt[2]), static_cast<float>(earlyAmt[3]));
        return RunSettledMersonQuad(cascades, metas, applyEarly, cubicEarly, earlyVec, outputs, trajectories);
    }

    // Always-succeeding quad wrapper: runs Float4 SIMD when eligible, otherwise
    // falls back cleanly to scalar Process on each lane.
    static void ProcessSettledQuad(
        const std::array<OtaCascade*, 4>& cascades,
        const std::array<double, 4>& inputs,
        const std::array<double, 4>& omegaSteps,
        const std::array<double, 4>& feedbacks,
        const std::array<double, 4>& headrooms,
        std::array<double, 4>& outputs,
        const std::array<const ControlTrajectory*, 4>* trajectories = nullptr,
        const SettledOptions& options = {}) noexcept
    {
        if (TryProcessSettledQuad(cascades, inputs, omegaSteps, feedbacks, headrooms, outputs, trajectories, options))
            return;

        for (std::size_t lane = 0; lane < 4; ++lane)
        {
            if (cascades[lane] == nullptr)
            {
                outputs[lane] = 0.0;
                continue;
            }
            const ControlTrajectory* traj = trajectories != nullptr ? (*trajectories)[lane] : nullptr;
            const double e = options.overrideEarly
                ? SanitizeEarlyAmount(options.earlyAmount)
                : SanitizeEarlyAmount(static_cast<double>(cascades[lane]->earlyEffectAmount));
            const bool cubic = options.overrideEarly ? options.useCubicEarly : cascades[lane]->useCubicEarly;
            outputs[lane] = cascades[lane]->ProcessImpl(
                inputs[lane], omegaSteps[lane], feedbacks[lane], headrooms[lane],
                traj, OtaLadderTanhMode::Fast, options.solverMode, e, cubic);
        }
    }

private:
    using Pair = math::Double2;
    using PairState = std::array<Pair, 4>;
    using Quad = math::Float4;
    using QuadState = std::array<Quad, 4>;

    struct SettledLaneMeta
    {
        double input = 0.0;
        double omega = 0.0;
        double feedback = 0.0;
        double headroom = 1.0;
        bool constantTrajectoryOmega = false;
        bool constantTrajectoryFeedback = false;
        bool constantTrajectoryHeadroom = false;
        bool constantControls = false;
        Tableau tableau = Tableau::MersonHalf;
    };

    static double SanitizeEarlyAmount(double value) noexcept
    {
        return math::IsFinite(value) ? math::Clamp(value, 0.0, kMaximumEarlyAmount) : 0.0;
    }

    static bool QuadLaneWithinFloatRange(const OtaCascade& cascade,
                                         const SettledLaneMeta& meta,
                                         const ControlTrajectory* trajectory) noexcept
    {
        constexpr double kMaxQuadInput = 1.0e37;
        constexpr double kMaxQuadHeadroom = 1.0e36;
        if (math::Abs(meta.input) > kMaxQuadInput)
            return false;
        for (double h : cascade.inputHistory_)
            if (!math::IsFinite(h) || math::Abs(h) > kMaxQuadInput)
                return false;
        for (double s : cascade.state)
            if (!math::IsFinite(s) || math::Abs(s) > kMaxQuadInput)
                return false;
        if (meta.headroom > kMaxQuadHeadroom || cascade.previousHeadroom_ > kMaxQuadHeadroom)
            return false;
        if (LoopHeadroomFor(cascade, meta.headroom) > kMaxQuadHeadroom
            || LoopHeadroomFor(cascade, cascade.previousHeadroom_) > kMaxQuadHeadroom)
            return false;
        if (trajectory != nullptr)
        {
            for (std::size_t p = 0; p < kControlNodePositions.size(); ++p)
            {
                const double rawHd = trajectory->headroom[p];
                const double hd = math::Max(math::IsFinite(rawHd) ? rawHd : 0.0, 1.0e-5);
                if (hd > kMaxQuadHeadroom || LoopHeadroomFor(cascade, hd) > kMaxQuadHeadroom)
                    return false;
            }
        }
        if (cascade.stageNoiseActive_)
        {
            for (const auto& hist : cascade.stageNoiseHistory_)
                for (double n : hist)
                    if (!math::IsFinite(n) || math::Abs(n) > kMaxQuadInput)
                        return false;
        }
        return true;
    }

    static double ClampOmegaStep(double omegaStep) noexcept
    {
        if (!math::IsFinite(omegaStep))
            return 0.0;
        return math::Clamp(omegaStep, 0.0, kMaximumOmegaStep);
    }

    static double SafeStageScale(float scale) noexcept
    {
        const double s = static_cast<double>(scale);
        return math::IsFinite(s) ? math::Max(0.0, s) : 1.0;
    }

    static double SafeFiniteOrZero(float value) noexcept
    {
        const double d = static_cast<double>(value);
        return math::IsFinite(d) ? d : 0.0;
    }

    static double LoopHeadroomFor(const OtaCascade& cascade, double headroom) noexcept
    {
        const double fixed = static_cast<double>(cascade.fixedLoopHeadroom);
        if (math::IsFinite(fixed) && fixed > 0.0)
            return math::Max(fixed, 1.0e-5);
        const double ratio = static_cast<double>(cascade.loopHeadroomRatio);
        const double safeRatio = (math::IsFinite(ratio) && ratio > 0.0) ? ratio : 1.0;
        return math::Max(safeRatio * headroom, 1.0e-5);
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

    static bool ResolvePairEarly(const OtaCascade& first, const OtaCascade& second,
                                 const SettledOptions& options,
                                 bool& cubicOut, double& e0Out, double& e1Out) noexcept
    {
        if (options.overrideEarly)
        {
            cubicOut = options.useCubicEarly;
            e0Out = SanitizeEarlyAmount(options.earlyAmount);
            e1Out = e0Out;
            return true;
        }
        e0Out = SanitizeEarlyAmount(static_cast<double>(first.earlyEffectAmount));
        e1Out = SanitizeEarlyAmount(static_cast<double>(second.earlyEffectAmount));
        if (e0Out > 0.0 && e1Out > 0.0 && first.useCubicEarly != second.useCubicEarly)
            return false;
        cubicOut = (e0Out > 0.0) ? first.useCubicEarly : second.useCubicEarly;
        return true;
    }

    static bool ResolveQuadEarly(const std::array<OtaCascade*, 4>& cascades,
                                 const SettledOptions& options,
                                 bool& cubicOut, std::array<double, 4>& earlyOut) noexcept
    {
        if (options.overrideEarly)
        {
            cubicOut = options.useCubicEarly;
            const double e = SanitizeEarlyAmount(options.earlyAmount);
            earlyOut.fill(e);
            return true;
        }
        bool seenActive = false;
        bool activeCubic = false;
        for (std::size_t lane = 0; lane < 4; ++lane)
        {
            const double e = SanitizeEarlyAmount(static_cast<double>(cascades[lane]->earlyEffectAmount));
            earlyOut[lane] = e;
            if (e > 0.0)
            {
                if (seenActive && cascades[lane]->useCubicEarly != activeCubic)
                    return false;
                activeCubic = cascades[lane]->useCubicEarly;
                seenActive = true;
            }
        }
        cubicOut = activeCubic;
        return true;
    }

    static bool CheckSettledLane(const OtaCascade& cascade,
                                 double input, double omegaStep,
                                 double feedback, double headroom,
                                 const ControlTrajectory* trajectory,
                                 double earlyCeiling,
                                 OtaLadderSolverMode solverMode,
                                 SettledLaneMeta& meta) noexcept
    {
        if (!cascade.parameterHistoryPrimed_ || cascade.inputHistoryCount_ != 2)
            return false;

        const double currentOmega = ClampOmegaStep(omegaStep);
        const double currentFeedback = math::Clamp(math::IsFinite(feedback) ? feedback : 0.0, 0.0, kMaximumFeedback);
        const double currentHeadroom = math::Max(math::IsFinite(headroom) ? headroom : 0.0, 1.0e-5);
        if (!cascade.StateWithinBounds(64.0 * math::Max(1.0, currentHeadroom)))
            return false;

        const bool constTrajOm = trajectory != nullptr
            && (trajectory->uniformOmega || AllSameBits(trajectory->omegaStep));
        const bool constTrajFb = trajectory != nullptr
            && (trajectory->uniformFeedback || AllSameBits(trajectory->feedback));
        const bool constTrajHd = trajectory != nullptr
            && (trajectory->uniformHeadroom || AllSameBits(trajectory->headroom));
        meta.constantTrajectoryOmega = constTrajOm;
        meta.constantTrajectoryFeedback = constTrajFb;
        meta.constantTrajectoryHeadroom = constTrajHd;

        const bool applyEarly = earlyCeiling > 1.0;
        Tableau plannedTableau = Tableau::MersonHalf;
        if (solverMode != OtaLadderSolverMode::MersonHalfSteps || applyEarly)
        {
            double planOmega = math::Max(cascade.previousOmegaStep_, currentOmega);
            double planFeedback = math::Max(cascade.previousFeedback_, currentFeedback);
            if (trajectory != nullptr)
            {
                if (constTrajOm)
                    planOmega = math::Max(planOmega, ClampOmegaStep(trajectory->omegaStep[0]));
                else
                    for (std::size_t p = 0; p < 7; ++p)
                        planOmega = math::Max(planOmega, ClampOmegaStep(trajectory->omegaStep[p]));

                if (constTrajFb)
                    planFeedback = math::Max(planFeedback, math::Clamp(
                        math::IsFinite(trajectory->feedback[0]) ? trajectory->feedback[0] : 0.0,
                        0.0, kMaximumFeedback));
                else
                    for (std::size_t p = 0; p < 7; ++p)
                        planFeedback = math::Max(planFeedback, math::Clamp(
                            math::IsFinite(trajectory->feedback[p]) ? trajectory->feedback[p] : 0.0,
                            0.0, kMaximumFeedback));
            }
            double largestScale = 0.0;
            for (float s : cascade.gScale)
                largestScale = math::Max(largestScale, SafeStageScale(s));
            const double cappedPoleStep = math::Min(planOmega * largestScale, kMaximumOmegaStep);
            const double effectivePoleStep = cappedPoleStep * earlyCeiling;
            plannedTableau = PlanTableau(solverMode, effectivePoleStep, planFeedback);
            if (plannedTableau == Tableau::MersonHalf
                && PlanMersonSubsteps(effectivePoleStep, planFeedback, applyEarly) > kIntegrationSubsteps)
            {
                return false;
            }
        }

        meta.tableau = plannedTableau;
        meta.input = math::IsFinite(input) ? input : 0.0;
        meta.omega = currentOmega;
        meta.feedback = currentFeedback;
        meta.headroom = currentHeadroom;
        const bool settledEndpointControls = trajectory == nullptr
            && cascade.previousOmegaStep_ == currentOmega
            && cascade.previousFeedback_ == currentFeedback
            && cascade.previousHeadroom_ == currentHeadroom;
        meta.constantControls = settledEndpointControls
            || (constTrajOm && constTrajFb && constTrajHd);
        return true;
    }

    static void ResolveSettledControlAtNode(const OtaCascade& cascade,
                                            const SettledLaneMeta& meta,
                                            const ControlTrajectory* trajectory,
                                            std::size_t point,
                                            double& outOmega,
                                            double& outFeedback,
                                            double& outHeadroom,
                                            double& outLoopHeadroom) noexcept
    {
        if (trajectory != nullptr)
        {
            outOmega = meta.constantTrajectoryOmega
                ? ClampOmegaStep(trajectory->omegaStep[0])
                : ClampOmegaStep(trajectory->omegaStep[point]);
            const double rawFb = meta.constantTrajectoryFeedback
                ? trajectory->feedback[0] : trajectory->feedback[point];
            outFeedback = math::Clamp(math::IsFinite(rawFb) ? rawFb : 0.0, 0.0, kMaximumFeedback);
            const double rawHd = meta.constantTrajectoryHeadroom
                ? trajectory->headroom[0] : trajectory->headroom[point];
            outHeadroom = math::Max(math::IsFinite(rawHd) ? rawHd : 0.0, 1.0e-5);
        }
        else if (meta.constantControls)
        {
            outOmega = meta.omega;
            outFeedback = meta.feedback;
            outHeadroom = meta.headroom;
        }
        else
        {
            const double pos = kControlNodePositions[point];
            outOmega = cascade.previousOmegaStep_ + pos * (meta.omega - cascade.previousOmegaStep_);
            outFeedback = cascade.previousFeedback_ + pos * (meta.feedback - cascade.previousFeedback_);
            outHeadroom = math::Max(
                cascade.previousHeadroom_ + pos * (meta.headroom - cascade.previousHeadroom_),
                1.0e-5);
        }
        outLoopHeadroom = LoopHeadroomFor(cascade, outHeadroom);
    }

    static void FinishSettledLane(OtaCascade& cascade, const SettledLaneMeta& meta, double& output) noexcept
    {
        for (std::size_t i = cascade.inputHistory_.size() - 1u; i > 0u; --i)
            cascade.inputHistory_[i] = cascade.inputHistory_[i - 1u];
        cascade.inputHistory_[0] = meta.input;
        cascade.inputHistoryCount_ = math::Min(cascade.inputHistoryCount_ + 1, 2);
        cascade.previousOmegaStep_ = meta.omega;
        cascade.previousFeedback_ = meta.feedback;
        cascade.previousHeadroom_ = meta.headroom;
        cascade.lastTableau_ = meta.tableau;

        if (!cascade.StateWithinBounds(64.0 * math::Max(1.0, meta.headroom)))
        {
            cascade.state.fill(0.0);
            cascade.inputHistory_.fill(meta.input);
            cascade.inputHistoryCount_ = 2;
            output = 0.0;
            return;
        }
        for (double& s : cascade.state)
            s = math::FlushDenormal(s);
        output = cascade.state[3];
    }

    static Pair CubicEarlyPair(Pair value) noexcept
    {
        const Pair scaled = value * Pair::Splat(-(4.0 / 27.0));
        const Pair factor = math::MulAdd(Pair::Splat(1.0), scaled, value);
        const Pair poly = value * factor;
        return math::SelectGreater(
            math::Abs(value),
            Pair::Splat(1.5),
            math::Copysign(Pair::Splat(1.0), value),
            poly);
    }

    static Quad CubicEarlyQuad(Quad value) noexcept
    {
        const Quad scaled = value * Quad::Splat(-(4.0f / 27.0f));
        const Quad factor = math::MulAdd(Quad::Splat(1.0f), scaled, value);
        const Quad poly = value * factor;
        return math::Select(
            math::Abs(value) >= Quad::Splat(1.5f),
            math::Copysign(Quad::Splat(1.0f), value),
            poly);
    }

    static PairState EvalPairDerivative(
        const PairState& value, Pair drive,
        bool hasFeedback, Pair fbGain,
        Pair invLoopH, Pair invH, Pair runH,
        const PairState& stageOm, const PairState& stageOff,
        Pair resonanceCompensation, Pair resonanceOffset,
        bool applyEarlyEffect, bool cubicEarly, Pair earlyAmount) noexcept
    {
        Pair loopReturn = drive;
        if (hasFeedback)
        {
            const Pair fbArg = (math::MulSub(value[3], resonanceCompensation, drive) + resonanceOffset) * invLoopH;
            loopReturn = math::MulSub(drive, fbGain, math::TanhFast(fbArg));
        }

        const PairState stageArg {
            ((loopReturn - value[0]) + stageOff[0]) * invH,
            ((value[0] - value[1]) + stageOff[1]) * invH,
            ((value[1] - value[2]) + stageOff[2]) * invH,
            ((value[2] - value[3]) + stageOff[3]) * invH
        };

        PairState result {};
        if (applyEarlyEffect)
        {
            const Pair one = Pair::Splat(1.0);
            for (std::size_t s = 0; s < 4; ++s)
            {
                const Pair normV = value[s] * invH;
                const Pair earlyTanh = cubicEarly ? CubicEarlyPair(normV) : math::TanhFast(normV);
                const Pair early = math::MulAdd(one, earlyTanh, earlyAmount);
                result[s] = (stageOm[s] * early * runH) * math::TanhFast(stageArg[s]);
            }
        }
        else
        {
            for (std::size_t s = 0; s < 4; ++s)
                result[s] = (stageOm[s] * runH) * math::TanhFast(stageArg[s]);
        }
        return result;
    }

    static PairState AdvancePairOne(const PairState& origin, const PairState& slope, double distance) noexcept
    {
        const Pair d = Pair::Splat(distance);
        PairState result {};
        for (std::size_t s = 0; s < 4; ++s)
            result[s] = math::MulAdd(origin[s], slope[s], d);
        return result;
    }

    static PairState AdvancePairTwo(const PairState& origin, double stepSize,
                                    const PairState& a, double wa,
                                    const PairState& b, double wb) noexcept
    {
        const Pair step = Pair::Splat(stepSize);
        const Pair w1 = Pair::Splat(wa);
        const Pair w2 = Pair::Splat(wb);
        PairState result {};
        for (std::size_t s = 0; s < 4; ++s)
        {
            const Pair weighted = math::MulAdd(b[s] * w2, a[s], w1);
            result[s] = math::MulAdd(origin[s], weighted, step);
        }
        return result;
    }

    static PairState AdvancePairThree(const PairState& origin, double stepSize,
                                      const PairState& a, double wa,
                                      const PairState& b, double wb,
                                      const PairState& c, double wc) noexcept
    {
        const Pair step = Pair::Splat(stepSize);
        const Pair w1 = Pair::Splat(wa);
        const Pair w2 = Pair::Splat(wb);
        const Pair w3 = Pair::Splat(wc);
        PairState result {};
        for (std::size_t s = 0; s < 4; ++s)
        {
            Pair weighted = b[s] * w2;
            weighted = math::MulAdd(weighted, a[s], w1);
            weighted = math::MulAdd(weighted, c[s], w3);
            result[s] = math::MulAdd(origin[s], weighted, step);
        }
        return result;
    }

    static PairState FinishPairRk4(const PairState& origin,
                                   const PairState& k1, const PairState& k2,
                                   const PairState& k3, const PairState& k4,
                                   double stepSize) noexcept
    {
        const Pair step = Pair::Splat(stepSize);
        const Pair wSixth = Pair::Splat(1.0 / 6.0);
        const Pair wThird = Pair::Splat(1.0 / 3.0);
        PairState result {};
        for (std::size_t s = 0; s < 4; ++s)
        {
            Pair weighted = k2[s] * wThird;
            weighted = math::MulAdd(weighted, k1[s], wSixth);
            weighted = math::MulAdd(weighted, k3[s], wThird);
            weighted = math::MulAdd(weighted, k4[s], wSixth);
            result[s] = math::MulAdd(origin[s], weighted, step);
        }
        return result;
    }

    static PairState MakePairStageOmega(Pair omPair, const PairState& stageScale) noexcept
    {
        const Pair maxOm = Pair::Splat(kMaximumOmegaStep);
        return {
            math::Min(omPair * stageScale[0], maxOm),
            math::Min(omPair * stageScale[1], maxOm),
            math::Min(omPair * stageScale[2], maxOm),
            math::Min(omPair * stageScale[3], maxOm)
        };
    }

    static bool RunSettledRk4Pair(
        OtaCascade& first, const SettledLaneMeta& meta0,
        OtaCascade& second, const SettledLaneMeta& meta1,
        bool applyEarlyEffect, bool cubicEarly, Pair earlyAmount,
        double& firstOutput, double& secondOutput,
        const ControlTrajectory* firstTrajectory,
        const ControlTrajectory* secondTrajectory) noexcept
    {
        constexpr auto nodes = MakeNodes();
        const Tableau sharedTableau = meta0.tableau;
        const unsigned int nodeMask = TableauNodeMask(sharedTableau);
        const bool anyNoise = first.stageNoiseActive_ || second.stageNoiseActive_;
        if (first.stageNoiseActive_)
            first.PrepareStageNoise(nodeMask);
        if (second.stageNoiseActive_)
            second.PrepareStageNoise(nodeMask);

        PairState state {
            Pair::Of(first.state[0], second.state[0]),
            Pair::Of(first.state[1], second.state[1]),
            Pair::Of(first.state[2], second.state[2]),
            Pair::Of(first.state[3], second.state[3])
        };
        const Pair resComp = Pair::Of(SafeFiniteOrZero(first.inputCompensationCoefficient),
                                      SafeFiniteOrZero(second.inputCompensationCoefficient));
        const Pair resOff = Pair::Of(SafeFiniteOrZero(first.resonanceOffsetVolts),
                                     SafeFiniteOrZero(second.resonanceOffsetVolts));
        const PairState baseOffset {
            Pair::Of(SafeFiniteOrZero(first.offsetVoltage[0]), SafeFiniteOrZero(second.offsetVoltage[0])),
            Pair::Of(SafeFiniteOrZero(first.offsetVoltage[1]), SafeFiniteOrZero(second.offsetVoltage[1])),
            Pair::Of(SafeFiniteOrZero(first.offsetVoltage[2]), SafeFiniteOrZero(second.offsetVoltage[2])),
            Pair::Of(SafeFiniteOrZero(first.offsetVoltage[3]), SafeFiniteOrZero(second.offsetVoltage[3]))
        };
        const PairState stageScale {
            Pair::Of(SafeStageScale(first.gScale[0]), SafeStageScale(second.gScale[0])),
            Pair::Of(SafeStageScale(first.gScale[1]), SafeStageScale(second.gScale[1])),
            Pair::Of(SafeStageScale(first.gScale[2]), SafeStageScale(second.gScale[2])),
            Pair::Of(SafeStageScale(first.gScale[3]), SafeStageScale(second.gScale[3]))
        };

        const Pair h0Pair = Pair::Of(first.inputHistory_[0], second.inputHistory_[0]);
        const Pair inPair = Pair::Of(meta0.input, meta1.input);
        const auto reconstructDrive = [&](std::size_t pt) noexcept {
            const auto& w = nodes[pt].cubic;
            return Pair::Of(
                w[0] * meta0.input + w[1] * first.inputHistory_[0]
                    + w[2] * first.inputHistory_[1] + w[3] * first.inputHistory_[2],
                w[0] * meta1.input + w[1] * second.inputHistory_[0]
                    + w[2] * second.inputHistory_[1] + w[3] * second.inputHistory_[2]);
        };
        const Pair midDrive = reconstructDrive(3u);

        const auto offsetAtNode = [&](std::size_t pt) noexcept {
            if (!anyNoise)
                return baseOffset;
            PairState out {};
            for (std::size_t s = 0; s < 4; ++s)
            {
                const double n0 = first.stageNoiseActive_ ? first.stageNoiseAt_[pt][s] : 0.0;
                const double n1 = second.stageNoiseActive_ ? second.stageNoiseAt_[pt][s] : 0.0;
                out[s] = baseOffset[s] + Pair::Of(n0, n1);
            }
            return out;
        };

        auto evalAtNode = [&](std::size_t pt, bool& hasFbOut, Pair& fbGainOut,
                              Pair& invLoopHOut, Pair& invHOut, Pair& runHOut,
                              PairState& stageOmOut) noexcept {
            double om0 {}, fb0 {}, h0 {}, lh0 {};
            double om1 {}, fb1 {}, h1 {}, lh1 {};
            ResolveSettledControlAtNode(first, meta0, firstTrajectory, pt, om0, fb0, h0, lh0);
            ResolveSettledControlAtNode(second, meta1, secondTrajectory, pt, om1, fb1, h1, lh1);
            hasFbOut = (fb0 != 0.0 || fb1 != 0.0);
            runHOut = Pair::Of(h0, h1);
            invHOut = Pair::Of(1.0 / h0, 1.0 / h1);
            invLoopHOut = hasFbOut ? Pair::Of(1.0 / lh0, 1.0 / lh1) : Pair::Splat(0.0);
            fbGainOut = hasFbOut
                ? Pair::Of(fb0 == 0.0 ? 0.0 : fb0 * lh0, fb1 == 0.0 ? 0.0 : fb1 * lh1)
                : Pair::Splat(0.0);
            stageOmOut = MakePairStageOmega(Pair::Of(om0, om1), stageScale);
        };

        if (sharedTableau == Tableau::Rk4Full)
        {
            if (meta0.constantControls && meta1.constantControls)
            {
                bool hasFb = false;
                Pair fbGain {}, invLoopH {}, invH {}, runH {};
                PairState stageOm {};
                evalAtNode(0u, hasFb, fbGain, invLoopH, invH, runH, stageOm);
                const PairState origin = state;
                const PairState k1 = EvalPairDerivative(
                    origin, h0Pair, hasFb, fbGain, invLoopH, invH, runH,
                    stageOm, offsetAtNode(0u), resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                const PairState midOff = offsetAtNode(3u);
                const PairState k2 = EvalPairDerivative(
                    AdvancePairOne(origin, k1, 0.5), midDrive, hasFb, fbGain, invLoopH, invH, runH,
                    stageOm, midOff, resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                const PairState k3 = EvalPairDerivative(
                    AdvancePairOne(origin, k2, 0.5), midDrive, hasFb, fbGain, invLoopH, invH, runH,
                    stageOm, midOff, resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                const PairState k4 = EvalPairDerivative(
                    AdvancePairOne(origin, k3, 1.0), inPair, hasFb, fbGain, invLoopH, invH, runH,
                    stageOm, offsetAtNode(6u), resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                state = FinishPairRk4(origin, k1, k2, k3, k4, 1.0);
            }
            else
            {
                constexpr std::array<std::size_t, 3> fullNodes { 0u, 3u, 6u };
                std::array<bool, 3> hasFb {};
                std::array<Pair, 3> fbGain {}, invLoopH {}, invH {}, runH {};
                std::array<PairState, 3> stageOm {};
                for (std::size_t slot = 0; slot < 3; ++slot)
                    evalAtNode(fullNodes[slot], hasFb[slot], fbGain[slot], invLoopH[slot],
                               invH[slot], runH[slot], stageOm[slot]);
                const PairState origin = state;
                const PairState k1 = EvalPairDerivative(
                    origin, h0Pair, hasFb[0], fbGain[0], invLoopH[0], invH[0], runH[0],
                    stageOm[0], offsetAtNode(0u), resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                const PairState midOff = offsetAtNode(3u);
                const PairState k2 = EvalPairDerivative(
                    AdvancePairOne(origin, k1, 0.5), midDrive, hasFb[1], fbGain[1], invLoopH[1], invH[1], runH[1],
                    stageOm[1], midOff, resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                const PairState k3 = EvalPairDerivative(
                    AdvancePairOne(origin, k2, 0.5), midDrive, hasFb[1], fbGain[1], invLoopH[1], invH[1], runH[1],
                    stageOm[1], midOff, resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                const PairState k4 = EvalPairDerivative(
                    AdvancePairOne(origin, k3, 1.0), inPair, hasFb[2], fbGain[2], invLoopH[2], invH[2], runH[2],
                    stageOm[2], offsetAtNode(6u), resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                state = FinishPairRk4(origin, k1, k2, k3, k4, 1.0);
            }
        }
        else
        {
            constexpr std::array<std::size_t, 5> halfNodes { 0u, 2u, 3u, 5u, 6u };
            const std::array<Pair, 5> drives {
                h0Pair, reconstructDrive(2u), midDrive, reconstructDrive(5u), inPair
            };
            if (meta0.constantControls && meta1.constantControls)
            {
                bool hasFb = false;
                Pair fbGain {}, invLoopH {}, invH {}, runH {};
                PairState stageOm {};
                evalAtNode(0u, hasFb, fbGain, invLoopH, invH, runH, stageOm);
                auto advanceHalf = [&](std::size_t start, std::size_t mid, std::size_t end) noexcept {
                    const PairState origin = state;
                    const PairState k1 = EvalPairDerivative(
                        origin, drives[start], hasFb, fbGain, invLoopH, invH, runH,
                        stageOm, offsetAtNode(halfNodes[start]), resComp, resOff,
                        applyEarlyEffect, cubicEarly, earlyAmount);
                    const PairState midOff = offsetAtNode(halfNodes[mid]);
                    const PairState k2 = EvalPairDerivative(
                        AdvancePairOne(origin, k1, 0.25), drives[mid], hasFb, fbGain, invLoopH, invH, runH,
                        stageOm, midOff, resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                    const PairState k3 = EvalPairDerivative(
                        AdvancePairOne(origin, k2, 0.25), drives[mid], hasFb, fbGain, invLoopH, invH, runH,
                        stageOm, midOff, resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                    const PairState k4 = EvalPairDerivative(
                        AdvancePairOne(origin, k3, 0.5), drives[end], hasFb, fbGain, invLoopH, invH, runH,
                        stageOm, offsetAtNode(halfNodes[end]), resComp, resOff,
                        applyEarlyEffect, cubicEarly, earlyAmount);
                    state = FinishPairRk4(origin, k1, k2, k3, k4, 0.5);
                };
                advanceHalf(0u, 1u, 2u);
                advanceHalf(2u, 3u, 4u);
            }
            else
            {
                std::array<bool, 5> hasFb {};
                std::array<Pair, 5> fbGain {}, invLoopH {}, invH {}, runH {};
                std::array<PairState, 5> stageOm {};
                for (std::size_t slot = 0; slot < 5; ++slot)
                    evalAtNode(halfNodes[slot], hasFb[slot], fbGain[slot], invLoopH[slot],
                               invH[slot], runH[slot], stageOm[slot]);
                auto advanceHalf = [&](std::size_t start, std::size_t mid, std::size_t end) noexcept {
                    const PairState origin = state;
                    const PairState k1 = EvalPairDerivative(
                        origin, drives[start], hasFb[start], fbGain[start], invLoopH[start], invH[start], runH[start],
                        stageOm[start], offsetAtNode(halfNodes[start]), resComp, resOff,
                        applyEarlyEffect, cubicEarly, earlyAmount);
                    const PairState midOff = offsetAtNode(halfNodes[mid]);
                    const PairState k2 = EvalPairDerivative(
                        AdvancePairOne(origin, k1, 0.25), drives[mid], hasFb[mid], fbGain[mid], invLoopH[mid], invH[mid], runH[mid],
                        stageOm[mid], midOff, resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                    const PairState k3 = EvalPairDerivative(
                        AdvancePairOne(origin, k2, 0.25), drives[mid], hasFb[mid], fbGain[mid], invLoopH[mid], invH[mid], runH[mid],
                        stageOm[mid], midOff, resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                    const PairState k4 = EvalPairDerivative(
                        AdvancePairOne(origin, k3, 0.5), drives[end], hasFb[end], fbGain[end], invLoopH[end], invH[end], runH[end],
                        stageOm[end], offsetAtNode(halfNodes[end]), resComp, resOff,
                        applyEarlyEffect, cubicEarly, earlyAmount);
                    state = FinishPairRk4(origin, k1, k2, k3, k4, 0.5);
                };
                advanceHalf(0u, 1u, 2u);
                advanceHalf(2u, 3u, 4u);
            }
        }

        for (std::size_t s = 0; s < 4; ++s)
        {
            first.state[s] = state[s][0];
            second.state[s] = state[s][1];
        }
        FinishSettledLane(first, meta0, firstOutput);
        FinishSettledLane(second, meta1, secondOutput);
        return true;
    }

    static bool RunSettledMersonPair(
        OtaCascade& first, const SettledLaneMeta& meta0,
        OtaCascade& second, const SettledLaneMeta& meta1,
        bool applyEarlyEffect, bool cubicEarly, Pair earlyAmount,
        double& firstOutput, double& secondOutput,
        const ControlTrajectory* firstTrajectory,
        const ControlTrajectory* secondTrajectory) noexcept
    {
        constexpr auto nodes = MakeNodes();
        const unsigned int nodeMask = TableauNodeMask(Tableau::MersonHalf);
        const bool anyNoise = first.stageNoiseActive_ || second.stageNoiseActive_;
        if (first.stageNoiseActive_)
            first.PrepareStageNoise(nodeMask);
        if (second.stageNoiseActive_)
            second.PrepareStageNoise(nodeMask);

        PairState state {
            Pair::Of(first.state[0], second.state[0]),
            Pair::Of(first.state[1], second.state[1]),
            Pair::Of(first.state[2], second.state[2]),
            Pair::Of(first.state[3], second.state[3])
        };
        const Pair resComp = Pair::Of(SafeFiniteOrZero(first.inputCompensationCoefficient),
                                      SafeFiniteOrZero(second.inputCompensationCoefficient));
        const Pair resOff = Pair::Of(SafeFiniteOrZero(first.resonanceOffsetVolts),
                                     SafeFiniteOrZero(second.resonanceOffsetVolts));
        const PairState baseOffset {
            Pair::Of(SafeFiniteOrZero(first.offsetVoltage[0]), SafeFiniteOrZero(second.offsetVoltage[0])),
            Pair::Of(SafeFiniteOrZero(first.offsetVoltage[1]), SafeFiniteOrZero(second.offsetVoltage[1])),
            Pair::Of(SafeFiniteOrZero(first.offsetVoltage[2]), SafeFiniteOrZero(second.offsetVoltage[2])),
            Pair::Of(SafeFiniteOrZero(first.offsetVoltage[3]), SafeFiniteOrZero(second.offsetVoltage[3]))
        };
        const PairState stageScale {
            Pair::Of(SafeStageScale(first.gScale[0]), SafeStageScale(second.gScale[0])),
            Pair::Of(SafeStageScale(first.gScale[1]), SafeStageScale(second.gScale[1])),
            Pair::Of(SafeStageScale(first.gScale[2]), SafeStageScale(second.gScale[2])),
            Pair::Of(SafeStageScale(first.gScale[3]), SafeStageScale(second.gScale[3]))
        };

        const auto reconstructDrive = [&](std::size_t pt) noexcept {
            const auto& w = nodes[pt].cubic;
            return Pair::Of(
                w[0] * meta0.input + w[1] * first.inputHistory_[0]
                    + w[2] * first.inputHistory_[1] + w[3] * first.inputHistory_[2],
                w[0] * meta1.input + w[1] * second.inputHistory_[0]
                    + w[2] * second.inputHistory_[1] + w[3] * second.inputHistory_[2]);
        };
        const std::array<Pair, 7> drives {
            Pair::Of(first.inputHistory_[0], second.inputHistory_[0]),
            reconstructDrive(1u),
            reconstructDrive(2u),
            reconstructDrive(3u),
            reconstructDrive(4u),
            reconstructDrive(5u),
            Pair::Of(meta0.input, meta1.input)
        };

        const auto offsetAtNode = [&](std::size_t pt) noexcept {
            if (!anyNoise)
                return baseOffset;
            PairState out {};
            for (std::size_t s = 0; s < 4; ++s)
            {
                const double n0 = first.stageNoiseActive_ ? first.stageNoiseAt_[pt][s] : 0.0;
                const double n1 = second.stageNoiseActive_ ? second.stageNoiseAt_[pt][s] : 0.0;
                out[s] = baseOffset[s] + Pair::Of(n0, n1);
            }
            return out;
        };

        auto evalAtNode = [&](std::size_t pt, bool& hasFbOut, Pair& fbGainOut,
                              Pair& invLoopHOut, Pair& invHOut, Pair& runHOut,
                              PairState& stageOmOut) noexcept {
            double om0 {}, fb0 {}, h0 {}, lh0 {};
            double om1 {}, fb1 {}, h1 {}, lh1 {};
            ResolveSettledControlAtNode(first, meta0, firstTrajectory, pt, om0, fb0, h0, lh0);
            ResolveSettledControlAtNode(second, meta1, secondTrajectory, pt, om1, fb1, h1, lh1);
            hasFbOut = (fb0 != 0.0 || fb1 != 0.0);
            runHOut = Pair::Of(h0, h1);
            invHOut = Pair::Of(1.0 / h0, 1.0 / h1);
            invLoopHOut = hasFbOut ? Pair::Of(1.0 / lh0, 1.0 / lh1) : Pair::Splat(0.0);
            fbGainOut = hasFbOut
                ? Pair::Of(fb0 == 0.0 ? 0.0 : fb0 * lh0, fb1 == 0.0 ? 0.0 : fb1 * lh1)
                : Pair::Splat(0.0);
            stageOmOut = MakePairStageOmega(Pair::Of(om0, om1), stageScale);
        };

        if (meta0.constantControls && meta1.constantControls)
        {
            bool hasFb = false;
            Pair fbGain {}, invLoopH {}, invH {}, runH {};
            PairState stageOm {};
            evalAtNode(0u, hasFb, fbGain, invLoopH, invH, runH, stageOm);
            for (const std::size_t start : { std::size_t(0), std::size_t(3) })
            {
                const PairState origin = state;
                const PairState k1 = EvalPairDerivative(
                    origin, drives[start], hasFb, fbGain, invLoopH, invH, runH,
                    stageOm, offsetAtNode(start), resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                const PairState midOff = offsetAtNode(start + 1u);
                const PairState k2 = EvalPairDerivative(
                    AdvancePairOne(origin, k1, 1.0 / 6.0), drives[start + 1u], hasFb, fbGain, invLoopH, invH, runH,
                    stageOm, midOff, resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                const PairState k3 = EvalPairDerivative(
                    AdvancePairTwo(origin, 0.5, k1, 1.0 / 6.0, k2, 1.0 / 6.0),
                    drives[start + 1u], hasFb, fbGain, invLoopH, invH, runH,
                    stageOm, midOff, resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                const PairState k4 = EvalPairDerivative(
                    AdvancePairTwo(origin, 0.5, k1, 1.0 / 8.0, k3, 3.0 / 8.0),
                    drives[start + 2u], hasFb, fbGain, invLoopH, invH, runH,
                    stageOm, offsetAtNode(start + 2u), resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                const PairState k5 = EvalPairDerivative(
                    AdvancePairThree(origin, 0.5, k1, 0.5, k3, -1.5, k4, 2.0),
                    drives[start + 3u], hasFb, fbGain, invLoopH, invH, runH,
                    stageOm, offsetAtNode(start + 3u), resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                state = AdvancePairThree(origin, 0.5, k1, 1.0 / 6.0, k4, 2.0 / 3.0, k5, 1.0 / 6.0);
            }
        }
        else
        {
            std::array<bool, 7> hasFb {};
            std::array<Pair, 7> fbGain {}, invLoopH {}, invH {}, runH {};
            std::array<PairState, 7> stageOm {};
            for (std::size_t pt = 0; pt < 7; ++pt)
                evalAtNode(pt, hasFb[pt], fbGain[pt], invLoopH[pt], invH[pt], runH[pt], stageOm[pt]);
            for (const std::size_t start : { std::size_t(0), std::size_t(3) })
            {
                const PairState origin = state;
                const PairState k1 = EvalPairDerivative(
                    origin, drives[start], hasFb[start], fbGain[start],
                    invLoopH[start], invH[start], runH[start], stageOm[start], offsetAtNode(start),
                    resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                const std::size_t midPt = start + 1u;
                const PairState midOff = offsetAtNode(midPt);
                const PairState k2 = EvalPairDerivative(
                    AdvancePairOne(origin, k1, 1.0 / 6.0), drives[midPt], hasFb[midPt], fbGain[midPt],
                    invLoopH[midPt], invH[midPt], runH[midPt], stageOm[midPt], midOff,
                    resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                const PairState k3 = EvalPairDerivative(
                    AdvancePairTwo(origin, 0.5, k1, 1.0 / 6.0, k2, 1.0 / 6.0),
                    drives[midPt], hasFb[midPt], fbGain[midPt],
                    invLoopH[midPt], invH[midPt], runH[midPt], stageOm[midPt], midOff,
                    resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                const std::size_t pt2 = start + 2u;
                const PairState k4 = EvalPairDerivative(
                    AdvancePairTwo(origin, 0.5, k1, 1.0 / 8.0, k3, 3.0 / 8.0),
                    drives[pt2], hasFb[pt2], fbGain[pt2],
                    invLoopH[pt2], invH[pt2], runH[pt2], stageOm[pt2], offsetAtNode(pt2),
                    resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                const std::size_t pt3 = start + 3u;
                const PairState k5 = EvalPairDerivative(
                    AdvancePairThree(origin, 0.5, k1, 0.5, k3, -1.5, k4, 2.0),
                    drives[pt3], hasFb[pt3], fbGain[pt3],
                    invLoopH[pt3], invH[pt3], runH[pt3], stageOm[pt3], offsetAtNode(pt3),
                    resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                state = AdvancePairThree(origin, 0.5, k1, 1.0 / 6.0, k4, 2.0 / 3.0, k5, 1.0 / 6.0);
            }
        }

        for (std::size_t s = 0; s < 4; ++s)
        {
            first.state[s] = state[s][0];
            second.state[s] = state[s][1];
        }
        FinishSettledLane(first, meta0, firstOutput);
        FinishSettledLane(second, meta1, secondOutput);
        return true;
    }

    static QuadState EvalQuadDerivative(
        const QuadState& value, Quad drive,
        bool hasFeedback, Quad fbGain,
        Quad invLoopH, Quad invH,
        const QuadState& stageGain, const QuadState& stageOff,
        Quad resonanceCompensation, Quad resonanceOffset,
        bool applyEarlyEffect, bool cubicEarly, Quad earlyAmount) noexcept
    {
        Quad loopReturn = drive;
        if (hasFeedback)
        {
            const Quad fbArg = (math::MulSub(value[3], resonanceCompensation, drive) + resonanceOffset) * invLoopH;
            loopReturn = math::MulSub(drive, fbGain, math::TanhFast(fbArg));
        }

        const QuadState stageArg {
            ((loopReturn - value[0]) + stageOff[0]) * invH,
            ((value[0] - value[1]) + stageOff[1]) * invH,
            ((value[1] - value[2]) + stageOff[2]) * invH,
            ((value[2] - value[3]) + stageOff[3]) * invH
        };

        QuadState result {};
        if (applyEarlyEffect)
        {
            const Quad one = Quad::Splat(1.0f);
            for (std::size_t s = 0; s < 4; ++s)
            {
                const Quad normV = value[s] * invH;
                const Quad earlyTanh = cubicEarly ? CubicEarlyQuad(normV) : math::TanhFast(normV);
                const Quad early = math::MulAdd(one, earlyTanh, earlyAmount);
                result[s] = (stageGain[s] * early) * math::TanhFast(stageArg[s]);
            }
        }
        else
        {
            for (std::size_t s = 0; s < 4; ++s)
                result[s] = stageGain[s] * math::TanhFast(stageArg[s]);
        }
        return result;
    }

    static QuadState AdvanceQuadOne(const QuadState& origin, const QuadState& slope, float distance) noexcept
    {
        const Quad d = Quad::Splat(distance);
        QuadState result {};
        for (std::size_t s = 0; s < 4; ++s)
            result[s] = math::MulAdd(origin[s], slope[s], d);
        return result;
    }

    static QuadState AdvanceQuadTwo(const QuadState& origin, float stepSize,
                                    const QuadState& a, float wa,
                                    const QuadState& b, float wb) noexcept
    {
        const Quad step = Quad::Splat(stepSize);
        const Quad w1 = Quad::Splat(wa);
        const Quad w2 = Quad::Splat(wb);
        QuadState result {};
        for (std::size_t s = 0; s < 4; ++s)
        {
            const Quad weighted = math::MulAdd(b[s] * w2, a[s], w1);
            result[s] = math::MulAdd(origin[s], weighted, step);
        }
        return result;
    }

    static QuadState AdvanceQuadThree(const QuadState& origin, float stepSize,
                                      const QuadState& a, float wa,
                                      const QuadState& b, float wb,
                                      const QuadState& c, float wc) noexcept
    {
        const Quad step = Quad::Splat(stepSize);
        const Quad w1 = Quad::Splat(wa);
        const Quad w2 = Quad::Splat(wb);
        const Quad w3 = Quad::Splat(wc);
        QuadState result {};
        for (std::size_t s = 0; s < 4; ++s)
        {
            Quad weighted = b[s] * w2;
            weighted = math::MulAdd(weighted, a[s], w1);
            weighted = math::MulAdd(weighted, c[s], w3);
            result[s] = math::MulAdd(origin[s], weighted, step);
        }
        return result;
    }

    static QuadState FinishQuadRk4(const QuadState& origin,
                                   const QuadState& k1, const QuadState& k2,
                                   const QuadState& k3, const QuadState& k4,
                                   float stepSize) noexcept
    {
        const Quad step = Quad::Splat(stepSize);
        const Quad wSixth = Quad::Splat(1.0f / 6.0f);
        const Quad wThird = Quad::Splat(1.0f / 3.0f);
        QuadState result {};
        for (std::size_t s = 0; s < 4; ++s)
        {
            Quad weighted = k2[s] * wThird;
            weighted = math::MulAdd(weighted, k1[s], wSixth);
            weighted = math::MulAdd(weighted, k3[s], wThird);
            weighted = math::MulAdd(weighted, k4[s], wSixth);
            result[s] = math::MulAdd(origin[s], weighted, step);
        }
        return result;
    }

    static bool PrepareQuadStageOffsets(const std::array<OtaCascade*, 4>& cascades,
                                        const QuadState& baseOffset,
                                        unsigned int nodeMask,
                                        std::array<QuadState, 7>& outOffsets) noexcept
    {
        bool anyActive = false;
        bool allCommonCubic = true;
        for (std::size_t lane = 0; lane < 4; ++lane)
        {
            const OtaCascade* c = cascades[lane];
            if (c->stageNoiseActive_)
            {
                anyActive = true;
                allCommonCubic = allCommonCubic && (c->stageNoiseHistoryCount_ >= 3);
            }
            else
            {
                allCommonCubic = false;
            }
        }
        if (!anyActive)
            return false;

        if (!allCommonCubic)
        {
            for (std::size_t lane = 0; lane < 4; ++lane)
                if (cascades[lane]->stageNoiseActive_)
                    cascades[lane]->PrepareStageNoise(nodeMask);
            for (std::size_t pt = 0; pt < 7; ++pt)
            {
                if (((nodeMask >> pt) & 1u) == 0u)
                    continue;
                for (std::size_t s = 0; s < 4; ++s)
                {
                    outOffsets[pt][s] = baseOffset[s] + Quad::Of(
                        cascades[0]->stageNoiseActive_ ? static_cast<float>(cascades[0]->stageNoiseAt_[pt][s]) : 0.0f,
                        cascades[1]->stageNoiseActive_ ? static_cast<float>(cascades[1]->stageNoiseAt_[pt][s]) : 0.0f,
                        cascades[2]->stageNoiseActive_ ? static_cast<float>(cascades[2]->stageNoiseAt_[pt][s]) : 0.0f,
                        cascades[3]->stageNoiseActive_ ? static_cast<float>(cascades[3]->stageNoiseAt_[pt][s]) : 0.0f);
                }
            }
            return true;
        }

        constexpr auto weights = MakeFloatCubicWeights();
        for (std::size_t s = 0; s < 4; ++s)
        {
            const Quad h0 = Quad::Of(
                static_cast<float>(cascades[0]->stageNoiseHistory_[s][0]),
                static_cast<float>(cascades[1]->stageNoiseHistory_[s][0]),
                static_cast<float>(cascades[2]->stageNoiseHistory_[s][0]),
                static_cast<float>(cascades[3]->stageNoiseHistory_[s][0]));
            const Quad h1 = Quad::Of(
                static_cast<float>(cascades[0]->stageNoiseHistory_[s][1]),
                static_cast<float>(cascades[1]->stageNoiseHistory_[s][1]),
                static_cast<float>(cascades[2]->stageNoiseHistory_[s][1]),
                static_cast<float>(cascades[3]->stageNoiseHistory_[s][1]));
            const Quad h2 = Quad::Of(
                static_cast<float>(cascades[0]->stageNoiseHistory_[s][2]),
                static_cast<float>(cascades[1]->stageNoiseHistory_[s][2]),
                static_cast<float>(cascades[2]->stageNoiseHistory_[s][2]),
                static_cast<float>(cascades[3]->stageNoiseHistory_[s][2]));
            const Quad h3 = Quad::Of(
                static_cast<float>(cascades[0]->stageNoiseHistory_[s][3]),
                static_cast<float>(cascades[1]->stageNoiseHistory_[s][3]),
                static_cast<float>(cascades[2]->stageNoiseHistory_[s][3]),
                static_cast<float>(cascades[3]->stageNoiseHistory_[s][3]));
            outOffsets[0][s] = baseOffset[s] + h1;
            outOffsets[6][s] = baseOffset[s] + h0;
            for (std::size_t pt = 1; pt < 6; ++pt)
            {
                if (((nodeMask >> pt) & 1u) == 0u)
                    continue;
                const auto& w = weights[pt];
                Quad acc = h0 * Quad::Splat(w[0]);
                acc = math::MulAdd(acc, h1, Quad::Splat(w[1]));
                acc = math::MulAdd(acc, h2, Quad::Splat(w[2]));
                acc = math::MulAdd(acc, h3, Quad::Splat(w[3]));
                outOffsets[pt][s] = baseOffset[s] + acc;
            }
        }
        return true;
    }

    static void UnpackQuadCommon(
        const std::array<OtaCascade*, 4>& cascades,
        const std::array<SettledLaneMeta, 4>& metas,
        QuadState& state, Quad& resComp, Quad& resOff,
        QuadState& baseOffset, QuadState& stageScale,
        Quad& h0Quad, Quad& inQuad) noexcept
    {
        for (std::size_t s = 0; s < 4; ++s)
        {
            state[s] = Quad::Of(
                static_cast<float>(cascades[0]->state[s]),
                static_cast<float>(cascades[1]->state[s]),
                static_cast<float>(cascades[2]->state[s]),
                static_cast<float>(cascades[3]->state[s]));
            baseOffset[s] = Quad::Of(
                static_cast<float>(SafeFiniteOrZero(cascades[0]->offsetVoltage[s])),
                static_cast<float>(SafeFiniteOrZero(cascades[1]->offsetVoltage[s])),
                static_cast<float>(SafeFiniteOrZero(cascades[2]->offsetVoltage[s])),
                static_cast<float>(SafeFiniteOrZero(cascades[3]->offsetVoltage[s])));
            stageScale[s] = Quad::Of(
                static_cast<float>(SafeStageScale(cascades[0]->gScale[s])),
                static_cast<float>(SafeStageScale(cascades[1]->gScale[s])),
                static_cast<float>(SafeStageScale(cascades[2]->gScale[s])),
                static_cast<float>(SafeStageScale(cascades[3]->gScale[s])));
        }
        resComp = Quad::Of(
            static_cast<float>(SafeFiniteOrZero(cascades[0]->inputCompensationCoefficient)),
            static_cast<float>(SafeFiniteOrZero(cascades[1]->inputCompensationCoefficient)),
            static_cast<float>(SafeFiniteOrZero(cascades[2]->inputCompensationCoefficient)),
            static_cast<float>(SafeFiniteOrZero(cascades[3]->inputCompensationCoefficient)));
        resOff = Quad::Of(
            static_cast<float>(SafeFiniteOrZero(cascades[0]->resonanceOffsetVolts)),
            static_cast<float>(SafeFiniteOrZero(cascades[1]->resonanceOffsetVolts)),
            static_cast<float>(SafeFiniteOrZero(cascades[2]->resonanceOffsetVolts)),
            static_cast<float>(SafeFiniteOrZero(cascades[3]->resonanceOffsetVolts)));
        h0Quad = Quad::Of(
            static_cast<float>(cascades[0]->inputHistory_[0]),
            static_cast<float>(cascades[1]->inputHistory_[0]),
            static_cast<float>(cascades[2]->inputHistory_[0]),
            static_cast<float>(cascades[3]->inputHistory_[0]));
        inQuad = Quad::Of(
            static_cast<float>(metas[0].input),
            static_cast<float>(metas[1].input),
            static_cast<float>(metas[2].input),
            static_cast<float>(metas[3].input));
    }

    static void EvalQuadControlNode(
        const std::array<OtaCascade*, 4>& cascades,
        const std::array<SettledLaneMeta, 4>& metas,
        const std::array<const ControlTrajectory*, 4>* trajectories,
        const QuadState& stageScale,
        std::size_t pt,
        bool& hasFbOut, Quad& fbGainOut, Quad& invLoopHOut, Quad& invHOut,
        QuadState& stageGainOut) noexcept
    {
        std::array<double, 4> om {}, fb {}, h {}, lh {};
        bool anyFb = false;
        for (std::size_t lane = 0; lane < 4; ++lane)
        {
            const ControlTrajectory* traj = trajectories != nullptr ? (*trajectories)[lane] : nullptr;
            ResolveSettledControlAtNode(*cascades[lane], metas[lane], traj, pt,
                                        om[lane], fb[lane], h[lane], lh[lane]);
            anyFb = anyFb || (fb[lane] != 0.0);
        }
        hasFbOut = anyFb;
        const Quad runH = Quad::Of(static_cast<float>(h[0]), static_cast<float>(h[1]),
                                   static_cast<float>(h[2]), static_cast<float>(h[3]));
        invHOut = Quad::Splat(1.0f) / runH;
        invLoopHOut = anyFb
            ? Quad::Of(static_cast<float>(1.0 / lh[0]), static_cast<float>(1.0 / lh[1]),
                       static_cast<float>(1.0 / lh[2]), static_cast<float>(1.0 / lh[3]))
            : Quad::Splat(0.0f);
        fbGainOut = anyFb
            ? Quad::Of(fb[0] == 0.0 ? 0.0f : static_cast<float>(fb[0] * lh[0]),
                       fb[1] == 0.0 ? 0.0f : static_cast<float>(fb[1] * lh[1]),
                       fb[2] == 0.0 ? 0.0f : static_cast<float>(fb[2] * lh[2]),
                       fb[3] == 0.0 ? 0.0f : static_cast<float>(fb[3] * lh[3]))
            : Quad::Splat(0.0f);
        const Quad omQuad = Quad::Of(static_cast<float>(om[0]), static_cast<float>(om[1]),
                                     static_cast<float>(om[2]), static_cast<float>(om[3]));
        const Quad maxOm = Quad::Splat(static_cast<float>(kMaximumOmegaStep));
        for (std::size_t s = 0; s < 4; ++s)
            stageGainOut[s] = math::Min(omQuad * stageScale[s], maxOm) * runH;
    }

    static bool RunSettledRk4Quad(
        const std::array<OtaCascade*, 4>& cascades,
        const std::array<SettledLaneMeta, 4>& metas,
        bool applyEarlyEffect, bool cubicEarly, Quad earlyAmount,
        std::array<double, 4>& outputs,
        const std::array<const ControlTrajectory*, 4>* trajectories) noexcept
    {
        constexpr auto nodes = MakeNodes();
        const Tableau sharedTableau = metas[0].tableau;
        QuadState state {}, baseOffset {}, stageScale {};
        Quad resComp {}, resOff {}, h0Quad {}, inQuad {};
        UnpackQuadCommon(cascades, metas, state, resComp, resOff, baseOffset, stageScale, h0Quad, inQuad);

        std::array<QuadState, 7> stageOffsets {};
        const bool hasStageNoise = PrepareQuadStageOffsets(
            cascades, baseOffset, TableauNodeMask(sharedTableau), stageOffsets);
        const auto offsetAtNode = [&](std::size_t pt) noexcept -> const QuadState& {
            return hasStageNoise ? stageOffsets[pt] : baseOffset;
        };

        const auto reconstructDrive = [&](std::size_t pt) noexcept {
            const auto& w = nodes[pt].cubic;
            return Quad::Of(
                static_cast<float>(w[0] * metas[0].input + w[1] * cascades[0]->inputHistory_[0]
                    + w[2] * cascades[0]->inputHistory_[1] + w[3] * cascades[0]->inputHistory_[2]),
                static_cast<float>(w[0] * metas[1].input + w[1] * cascades[1]->inputHistory_[0]
                    + w[2] * cascades[1]->inputHistory_[1] + w[3] * cascades[1]->inputHistory_[2]),
                static_cast<float>(w[0] * metas[2].input + w[1] * cascades[2]->inputHistory_[0]
                    + w[2] * cascades[2]->inputHistory_[1] + w[3] * cascades[2]->inputHistory_[2]),
                static_cast<float>(w[0] * metas[3].input + w[1] * cascades[3]->inputHistory_[0]
                    + w[2] * cascades[3]->inputHistory_[1] + w[3] * cascades[3]->inputHistory_[2]));
        };
        const Quad midDrive = reconstructDrive(3u);
        const bool allConst = metas[0].constantControls && metas[1].constantControls
            && metas[2].constantControls && metas[3].constantControls;

        if (sharedTableau == Tableau::Rk4Full)
        {
            if (allConst)
            {
                bool hasFb = false;
                Quad fbGain {}, invLoopH {}, invH {};
                QuadState stageGain {};
                EvalQuadControlNode(cascades, metas, trajectories, stageScale, 0u,
                                    hasFb, fbGain, invLoopH, invH, stageGain);
                const QuadState origin = state;
                const QuadState k1 = EvalQuadDerivative(
                    origin, h0Quad, hasFb, fbGain, invLoopH, invH, stageGain, offsetAtNode(0u),
                    resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                const QuadState& midOff = offsetAtNode(3u);
                const QuadState k2 = EvalQuadDerivative(
                    AdvanceQuadOne(origin, k1, 0.5f), midDrive, hasFb, fbGain, invLoopH, invH, stageGain, midOff,
                    resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                const QuadState k3 = EvalQuadDerivative(
                    AdvanceQuadOne(origin, k2, 0.5f), midDrive, hasFb, fbGain, invLoopH, invH, stageGain, midOff,
                    resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                const QuadState k4 = EvalQuadDerivative(
                    AdvanceQuadOne(origin, k3, 1.0f), inQuad, hasFb, fbGain, invLoopH, invH, stageGain, offsetAtNode(6u),
                    resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                state = FinishQuadRk4(origin, k1, k2, k3, k4, 1.0f);
            }
            else
            {
                constexpr std::array<std::size_t, 3> fullNodes { 0u, 3u, 6u };
                std::array<bool, 3> hasFb {};
                std::array<Quad, 3> fbGain {}, invLoopH {}, invH {};
                std::array<QuadState, 3> stageGain {};
                for (std::size_t slot = 0; slot < 3; ++slot)
                    EvalQuadControlNode(cascades, metas, trajectories, stageScale, fullNodes[slot],
                                        hasFb[slot], fbGain[slot], invLoopH[slot], invH[slot], stageGain[slot]);
                const QuadState origin = state;
                const QuadState k1 = EvalQuadDerivative(
                    origin, h0Quad, hasFb[0], fbGain[0], invLoopH[0], invH[0], stageGain[0], offsetAtNode(0u),
                    resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                const QuadState& midOff = offsetAtNode(3u);
                const QuadState k2 = EvalQuadDerivative(
                    AdvanceQuadOne(origin, k1, 0.5f), midDrive, hasFb[1], fbGain[1], invLoopH[1], invH[1], stageGain[1], midOff,
                    resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                const QuadState k3 = EvalQuadDerivative(
                    AdvanceQuadOne(origin, k2, 0.5f), midDrive, hasFb[1], fbGain[1], invLoopH[1], invH[1], stageGain[1], midOff,
                    resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                const QuadState k4 = EvalQuadDerivative(
                    AdvanceQuadOne(origin, k3, 1.0f), inQuad, hasFb[2], fbGain[2], invLoopH[2], invH[2], stageGain[2], offsetAtNode(6u),
                    resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                state = FinishQuadRk4(origin, k1, k2, k3, k4, 1.0f);
            }
        }
        else
        {
            constexpr std::array<std::size_t, 5> halfNodes { 0u, 2u, 3u, 5u, 6u };
            const std::array<Quad, 5> drives {
                h0Quad, reconstructDrive(2u), midDrive, reconstructDrive(5u), inQuad
            };
            if (allConst)
            {
                bool hasFb = false;
                Quad fbGain {}, invLoopH {}, invH {};
                QuadState stageGain {};
                EvalQuadControlNode(cascades, metas, trajectories, stageScale, 0u,
                                    hasFb, fbGain, invLoopH, invH, stageGain);
                auto advanceHalf = [&](std::size_t start, std::size_t mid, std::size_t end) noexcept {
                    const QuadState origin = state;
                    const QuadState k1 = EvalQuadDerivative(
                        origin, drives[start], hasFb, fbGain, invLoopH, invH, stageGain, offsetAtNode(halfNodes[start]),
                        resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                    const QuadState& midOff = offsetAtNode(halfNodes[mid]);
                    const QuadState k2 = EvalQuadDerivative(
                        AdvanceQuadOne(origin, k1, 0.25f), drives[mid], hasFb, fbGain, invLoopH, invH, stageGain, midOff,
                        resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                    const QuadState k3 = EvalQuadDerivative(
                        AdvanceQuadOne(origin, k2, 0.25f), drives[mid], hasFb, fbGain, invLoopH, invH, stageGain, midOff,
                        resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                    const QuadState k4 = EvalQuadDerivative(
                        AdvanceQuadOne(origin, k3, 0.5f), drives[end], hasFb, fbGain, invLoopH, invH, stageGain, offsetAtNode(halfNodes[end]),
                        resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                    state = FinishQuadRk4(origin, k1, k2, k3, k4, 0.5f);
                };
                advanceHalf(0u, 1u, 2u);
                advanceHalf(2u, 3u, 4u);
            }
            else
            {
                std::array<bool, 5> hasFb {};
                std::array<Quad, 5> fbGain {}, invLoopH {}, invH {};
                std::array<QuadState, 5> stageGain {};
                for (std::size_t slot = 0; slot < 5; ++slot)
                    EvalQuadControlNode(cascades, metas, trajectories, stageScale, halfNodes[slot],
                                        hasFb[slot], fbGain[slot], invLoopH[slot], invH[slot], stageGain[slot]);
                auto advanceHalf = [&](std::size_t start, std::size_t mid, std::size_t end) noexcept {
                    const QuadState origin = state;
                    const QuadState k1 = EvalQuadDerivative(
                        origin, drives[start], hasFb[start], fbGain[start], invLoopH[start], invH[start],
                        stageGain[start], offsetAtNode(halfNodes[start]), resComp, resOff,
                        applyEarlyEffect, cubicEarly, earlyAmount);
                    const QuadState& midOff = offsetAtNode(halfNodes[mid]);
                    const QuadState k2 = EvalQuadDerivative(
                        AdvanceQuadOne(origin, k1, 0.25f), drives[mid], hasFb[mid], fbGain[mid], invLoopH[mid], invH[mid],
                        stageGain[mid], midOff, resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                    const QuadState k3 = EvalQuadDerivative(
                        AdvanceQuadOne(origin, k2, 0.25f), drives[mid], hasFb[mid], fbGain[mid], invLoopH[mid], invH[mid],
                        stageGain[mid], midOff, resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                    const QuadState k4 = EvalQuadDerivative(
                        AdvanceQuadOne(origin, k3, 0.5f), drives[end], hasFb[end], fbGain[end], invLoopH[end], invH[end],
                        stageGain[end], offsetAtNode(halfNodes[end]), resComp, resOff,
                        applyEarlyEffect, cubicEarly, earlyAmount);
                    state = FinishQuadRk4(origin, k1, k2, k3, k4, 0.5f);
                };
                advanceHalf(0u, 1u, 2u);
                advanceHalf(2u, 3u, 4u);
            }
        }

        for (std::size_t s = 0; s < 4; ++s)
            for (std::size_t lane = 0; lane < 4; ++lane)
                cascades[lane]->state[s] = static_cast<double>(state[s][static_cast<int>(lane)]);
        for (std::size_t lane = 0; lane < 4; ++lane)
            FinishSettledLane(*cascades[lane], metas[lane], outputs[lane]);
        return true;
    }

    static bool RunSettledMersonQuad(
        const std::array<OtaCascade*, 4>& cascades,
        const std::array<SettledLaneMeta, 4>& metas,
        bool applyEarlyEffect, bool cubicEarly, Quad earlyAmount,
        std::array<double, 4>& outputs,
        const std::array<const ControlTrajectory*, 4>* trajectories) noexcept
    {
        constexpr auto nodes = MakeNodes();
        QuadState state {}, baseOffset {}, stageScale {};
        Quad resComp {}, resOff {}, h0Quad {}, inQuad {};
        UnpackQuadCommon(cascades, metas, state, resComp, resOff, baseOffset, stageScale, h0Quad, inQuad);

        std::array<QuadState, 7> stageOffsets {};
        const bool hasStageNoise = PrepareQuadStageOffsets(
            cascades, baseOffset, TableauNodeMask(Tableau::MersonHalf), stageOffsets);
        const auto offsetAtNode = [&](std::size_t pt) noexcept -> const QuadState& {
            return hasStageNoise ? stageOffsets[pt] : baseOffset;
        };

        const auto reconstructDrive = [&](std::size_t pt) noexcept {
            const auto& w = nodes[pt].cubic;
            return Quad::Of(
                static_cast<float>(w[0] * metas[0].input + w[1] * cascades[0]->inputHistory_[0]
                    + w[2] * cascades[0]->inputHistory_[1] + w[3] * cascades[0]->inputHistory_[2]),
                static_cast<float>(w[0] * metas[1].input + w[1] * cascades[1]->inputHistory_[0]
                    + w[2] * cascades[1]->inputHistory_[1] + w[3] * cascades[1]->inputHistory_[2]),
                static_cast<float>(w[0] * metas[2].input + w[1] * cascades[2]->inputHistory_[0]
                    + w[2] * cascades[2]->inputHistory_[1] + w[3] * cascades[2]->inputHistory_[2]),
                static_cast<float>(w[0] * metas[3].input + w[1] * cascades[3]->inputHistory_[0]
                    + w[2] * cascades[3]->inputHistory_[1] + w[3] * cascades[3]->inputHistory_[2]));
        };
        const std::array<Quad, 7> drives {
            h0Quad,
            reconstructDrive(1u),
            reconstructDrive(2u),
            reconstructDrive(3u),
            reconstructDrive(4u),
            reconstructDrive(5u),
            inQuad
        };

        const bool allConst = metas[0].constantControls && metas[1].constantControls
            && metas[2].constantControls && metas[3].constantControls;

        if (allConst)
        {
            bool hasFb = false;
            Quad fbGain {}, invLoopH {}, invH {};
            QuadState stageGain {};
            EvalQuadControlNode(cascades, metas, trajectories, stageScale, 0u,
                                hasFb, fbGain, invLoopH, invH, stageGain);
            for (const std::size_t start : { std::size_t(0), std::size_t(3) })
            {
                const QuadState origin = state;
                const QuadState k1 = EvalQuadDerivative(
                    origin, drives[start], hasFb, fbGain, invLoopH, invH, stageGain, offsetAtNode(start),
                    resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                const QuadState& midOff = offsetAtNode(start + 1u);
                const QuadState k2 = EvalQuadDerivative(
                    AdvanceQuadOne(origin, k1, 1.0f / 6.0f), drives[start + 1u], hasFb, fbGain,
                    invLoopH, invH, stageGain, midOff, resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                const QuadState k3 = EvalQuadDerivative(
                    AdvanceQuadTwo(origin, 0.5f, k1, 1.0f / 6.0f, k2, 1.0f / 6.0f),
                    drives[start + 1u], hasFb, fbGain, invLoopH, invH, stageGain, midOff,
                    resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                const QuadState k4 = EvalQuadDerivative(
                    AdvanceQuadTwo(origin, 0.5f, k1, 1.0f / 8.0f, k3, 3.0f / 8.0f),
                    drives[start + 2u], hasFb, fbGain, invLoopH, invH, stageGain, offsetAtNode(start + 2u),
                    resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                const QuadState k5 = EvalQuadDerivative(
                    AdvanceQuadThree(origin, 0.5f, k1, 0.5f, k3, -1.5f, k4, 2.0f),
                    drives[start + 3u], hasFb, fbGain, invLoopH, invH, stageGain, offsetAtNode(start + 3u),
                    resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                state = AdvanceQuadThree(origin, 0.5f, k1, 1.0f / 6.0f, k4, 2.0f / 3.0f, k5, 1.0f / 6.0f);
            }
        }
        else
        {
            std::array<bool, 7> hasFb {};
            std::array<Quad, 7> fbGain {}, invLoopH {}, invH {};
            std::array<QuadState, 7> stageGain {};
            for (std::size_t pt = 0; pt < 7; ++pt)
                EvalQuadControlNode(cascades, metas, trajectories, stageScale, pt,
                                    hasFb[pt], fbGain[pt], invLoopH[pt], invH[pt], stageGain[pt]);
            for (const std::size_t start : { std::size_t(0), std::size_t(3) })
            {
                const QuadState origin = state;
                const QuadState k1 = EvalQuadDerivative(
                    origin, drives[start], hasFb[start], fbGain[start],
                    invLoopH[start], invH[start], stageGain[start], offsetAtNode(start),
                    resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                const std::size_t midPt = start + 1u;
                const QuadState& midOff = offsetAtNode(midPt);
                const QuadState k2 = EvalQuadDerivative(
                    AdvanceQuadOne(origin, k1, 1.0f / 6.0f), drives[midPt], hasFb[midPt], fbGain[midPt],
                    invLoopH[midPt], invH[midPt], stageGain[midPt], midOff,
                    resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                const QuadState k3 = EvalQuadDerivative(
                    AdvanceQuadTwo(origin, 0.5f, k1, 1.0f / 6.0f, k2, 1.0f / 6.0f),
                    drives[midPt], hasFb[midPt], fbGain[midPt],
                    invLoopH[midPt], invH[midPt], stageGain[midPt], midOff,
                    resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                const std::size_t pt2 = start + 2u;
                const QuadState k4 = EvalQuadDerivative(
                    AdvanceQuadTwo(origin, 0.5f, k1, 1.0f / 8.0f, k3, 3.0f / 8.0f),
                    drives[pt2], hasFb[pt2], fbGain[pt2],
                    invLoopH[pt2], invH[pt2], stageGain[pt2], offsetAtNode(pt2),
                    resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                const std::size_t pt3 = start + 3u;
                const QuadState k5 = EvalQuadDerivative(
                    AdvanceQuadThree(origin, 0.5f, k1, 0.5f, k3, -1.5f, k4, 2.0f),
                    drives[pt3], hasFb[pt3], fbGain[pt3],
                    invLoopH[pt3], invH[pt3], stageGain[pt3], offsetAtNode(pt3),
                    resComp, resOff, applyEarlyEffect, cubicEarly, earlyAmount);
                state = AdvanceQuadThree(origin, 0.5f, k1, 1.0f / 6.0f, k4, 2.0f / 3.0f, k5, 1.0f / 6.0f);
            }
        }

        for (std::size_t s = 0; s < 4; ++s)
            for (std::size_t lane = 0; lane < 4; ++lane)
                cascades[lane]->state[s] = static_cast<double>(state[s][static_cast<int>(lane)]);
        for (std::size_t lane = 0; lane < 4; ++lane)
            FinishSettledLane(*cascades[lane], metas[lane], outputs[lane]);
        return true;
    }

    double ProcessImpl(double input,
                       double omegaStep,
                       double feedback,
                       double headroom,
                       const ControlTrajectory* trajectory,
                       OtaLadderTanhMode tanhMode,
                       OtaLadderSolverMode solverMode,
                       double earlyAmount,
                       bool cubicEarly) noexcept
    {
        const double currentOmega = ClampOmegaStep(omegaStep);
        const double currentFeedback = math::Clamp(math::IsFinite(feedback) ? feedback : 0.0, 0.0, kMaximumFeedback);
        const double currentHeadroom = math::Max(math::IsFinite(headroom) ? headroom : 0.0, 1.0e-5);
        const double currentInput = math::IsFinite(input) ? input : 0.0;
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

        const bool constantTrajectoryOmega = trajectory != nullptr
            && (trajectory->uniformOmega || AllSameBits(trajectory->omegaStep));
        const bool constantTrajectoryFeedback = trajectory != nullptr
            && (trajectory->uniformFeedback || AllSameBits(trajectory->feedback));
        const bool constantTrajectoryHeadroom = trajectory != nullptr
            && (trajectory->uniformHeadroom || AllSameBits(trajectory->headroom));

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
        int mersonSubsteps = kIntegrationSubsteps;
        if (solverMode != OtaLadderSolverMode::MersonHalfSteps || applyEarlyEffect)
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
            for (float s : gScale)
                largestScale = math::Max(largestScale, SafeStageScale(s));
            const double earlyCeiling = applyEarlyEffect ? (1.0 + earlyAmount) : 1.0;
            const double cappedPoleStep = math::Min(planOmega * largestScale, kMaximumOmegaStep);
            const double effectivePoleStep = cappedPoleStep * earlyCeiling;
            plannedTableau = PlanTableau(solverMode, effectivePoleStep, planFeedback);
            if (plannedTableau == Tableau::MersonHalf)
                mersonSubsteps = PlanMersonSubsteps(effectivePoleStep, planFeedback, applyEarlyEffect);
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

        const double fixedLh = static_cast<double>(fixedLoopHeadroom);
        const bool useFixedLoopHeadroom = math::IsFinite(fixedLh) && fixedLh > 0.0;
        const double ratioLh = static_cast<double>(loopHeadroomRatio);
        const double safeLoopRatio = (math::IsFinite(ratioLh) && ratioLh > 0.0) ? ratioLh : 1.0;
        auto loopHeadroomForNode = [&](double h) noexcept -> double {
            return useFixedLoopHeadroom ? math::Max(fixedLh, 1.0e-5)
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
            safeScale[s] = SafeStageScale(gScale[s]);
            const double baseOff = SafeFiniteOrZero(offsetVoltage[s]);
            for (std::size_t p = 0; p < kPointCount; ++p)
            {
                if (((nodeMask >> p) & 1u) != 0u)
                    stageOffset[p][s] = baseOff + (stageNoiseActive_ ? stageNoiseAt_[p][s] : 0.0);
            }
        }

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

        const double resComp = SafeFiniteOrZero(inputCompensationCoefficient);
        const double resOff = SafeFiniteOrZero(resonanceOffsetVolts);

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

        auto runFast = [&](auto tableauTag) noexcept {
            auto derivative = [&](std::array<double, 4> value, double drive, std::size_t point) noexcept {
                const double invH = inverseHeadroomAt[point];
                const double runH = headroomAt[point];
                const double fbDrive = (resComp == 0.0) ? value[3] : (value[3] - resComp * drive);
                const double loopReturn = feedbackAt[point] == 0.0
                    ? drive
                    : drive - feedbackAt[point] * loopHeadroomAt[point]
                        * math::TanhFast((fbDrive + resOff) * inverseLoopHeadroomAt[point]);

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
                    if (cubicEarly)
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
                const double fbDrive = (resComp == 0.0) ? value[3] : (value[3] - resComp * drive);
                const double loopReturn = feedbackAt[point] == 0.0
                    ? drive
                    : drive - feedbackAt[point] * loopHeadroomAt[point]
                        * math::Tanh((fbDrive + resOff) / loopHeadroomAt[point]);
                std::array<double, 4> result {};
                double previous = loopReturn;
                for (std::size_t s = 0; s < 4; ++s)
                {
                    double early = 1.0;
                    if (applyEarlyEffect)
                    {
                        const double normV = value[s] / runH;
                        early = 1.0 + earlyAmount * (cubicEarly ? CubicEarlyTanh(normV) : math::Tanh(normV));
                    }
                    result[s] = stageOmegaAt[point][s] * early * runH
                              * math::Tanh((previous - value[s] + stageOffset[point][s]) / runH);
                    previous = value[s];
                }
                return result;
            };
            integrateSteps(tableauTag, derivative);
        };

        if (plannedTableau == Tableau::MersonHalf && mersonSubsteps > kIntegrationSubsteps)
        {
            auto evalInputAt = [&](double t) noexcept -> double {
                const IntegrationNode nd = MakeNode(t);
                if (inputHistoryCount_ == 0)
                    return nd.linear[0] * currentInput + nd.linear[1] * inputHistory_[0];
                if (inputHistoryCount_ == 1)
                    return nd.quadratic[0] * currentInput + nd.quadratic[1] * inputHistory_[0]
                         + nd.quadratic[2] * inputHistory_[1];
                return nd.cubic[0] * currentInput + nd.cubic[1] * inputHistory_[0]
                     + nd.cubic[2] * inputHistory_[1] + nd.cubic[3] * inputHistory_[2];
            };
            auto sampleTrajectory = [](const std::array<double, kPointCount>& vals, double t) noexcept -> double {
                for (std::size_t p = 0; p + 1u < kPointCount; ++p)
                {
                    if (t <= kControlNodePositions[p + 1u])
                    {
                        const double span = kControlNodePositions[p + 1u] - kControlNodePositions[p];
                        const double frac = span > 0.0 ? (t - kControlNodePositions[p]) / span : 0.0;
                        return vals[p] + frac * (vals[p + 1u] - vals[p]);
                    }
                }
                return vals[kPointCount - 1u];
            };
            auto evalSubstepDerivative = [&](std::array<double, 4> value, double t) noexcept -> std::array<double, 4> {
                const double drive = evalInputAt(t);
                const double om = settledEndpointControls ? currentOmega
                    : (trajectory != nullptr ? (constantTrajectoryOmega ? omegaAt[0] : sampleTrajectory(omegaAt, t))
                                             : (previousOmegaStep_ + t * (currentOmega - previousOmegaStep_)));
                const double fb = settledEndpointControls ? currentFeedback
                    : (trajectory != nullptr ? (constantTrajectoryFeedback ? feedbackAt[0] : sampleTrajectory(feedbackAt, t))
                                             : (previousFeedback_ + t * (currentFeedback - previousFeedback_)));
                const double runH = constantHeadroom ? uniformHeadroom
                    : (trajectory != nullptr ? math::Max(sampleTrajectory(headroomAt, t), 1.0e-5)
                                             : math::Max(previousHeadroom_ + t * (currentHeadroom - previousHeadroom_), 1.0e-5));
                const double invH = 1.0 / runH;
                const double lh = loopHeadroomForNode(runH);
                const double fbDrive = (resComp == 0.0) ? value[3] : (value[3] - resComp * drive);
                const double fbTanh = (tanhMode == OtaLadderTanhMode::Fast)
                    ? math::TanhFast((fbDrive + resOff) / lh)
                    : math::Tanh((fbDrive + resOff) / lh);
                const double loopReturn = (fb == 0.0) ? drive : (drive - fb * lh * fbTanh);

                std::array<double, 4> off {};
                if (stageNoiseActive_)
                {
                    const IntegrationNode nd = MakeNode(t);
                    for (std::size_t s = 0; s < 4; ++s)
                    {
                        const auto& h = stageNoiseHistory_[s];
                        double n = 0.0;
                        if (stageNoiseHistoryCount_ <= 1)
                            n = nd.linear[0] * h[0] + nd.linear[1] * h[1];
                        else if (stageNoiseHistoryCount_ == 2)
                            n = nd.quadratic[0] * h[0] + nd.quadratic[1] * h[1] + nd.quadratic[2] * h[2];
                        else
                            n = nd.cubic[0] * h[0] + nd.cubic[1] * h[1] + nd.cubic[2] * h[2] + nd.cubic[3] * h[3];
                        off[s] = SafeFiniteOrZero(offsetVoltage[s]) + n;
                    }
                }
                else
                {
                    for (std::size_t s = 0; s < 4; ++s)
                        off[s] = SafeFiniteOrZero(offsetVoltage[s]);
                }

                std::array<double, 4> result {};
                double previous = loopReturn;
                for (std::size_t s = 0; s < 4; ++s)
                {
                    const double stageOm = ClampOmegaStep(om * safeScale[s]);
                    const double normV = value[s] * invH;
                    const double earlyTanh = cubicEarly
                        ? CubicEarlyTanh(normV)
                        : (tanhMode == OtaLadderTanhMode::Fast ? math::TanhFast(normV) : math::Tanh(normV));
                    const double early = 1.0 + earlyAmount * earlyTanh;
                    const double arg = (previous - value[s] + off[s]) * invH;
                    const double stageTanh = (tanhMode == OtaLadderTanhMode::Fast)
                        ? math::TanhFast(arg) : math::Tanh(arg);
                    result[s] = stageOm * early * runH * stageTanh;
                    previous = value[s];
                }
                return result;
            };

            const double h = 1.0 / static_cast<double>(mersonSubsteps);
            for (int step = 0; step < mersonSubsteps; ++step)
            {
                const double t0 = static_cast<double>(step) * h;
                const auto k1 = evalSubstepDerivative(state, t0);
                const auto k2 = evalSubstepDerivative(AdvanceOne(state, k1, h / 3.0), t0 + h / 3.0);
                const auto k3 = evalSubstepDerivative(AdvanceTwo(state, h, k1, 1.0 / 6.0, k2, 1.0 / 6.0), t0 + h / 3.0);
                const auto k4 = evalSubstepDerivative(AdvanceTwo(state, h, k1, 1.0 / 8.0, k3, 3.0 / 8.0), t0 + 0.5 * h);
                const auto k5 = evalSubstepDerivative(AdvanceThree(state, h, k1, 0.5, k3, -1.5, k4, 2.0), t0 + h);
                state = AdvanceThree(state, h, k1, 1.0 / 6.0, k4, 2.0 / 3.0, k5, 1.0 / 6.0);
            }
        }
        else if (tanhMode == OtaLadderTanhMode::Fast)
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

        if (!StateWithinBounds(64.0 * math::Max(1.0, currentHeadroom)))
        {
            state.fill(0.0);
            inputHistory_.fill(0.0);
            inputHistoryCount_ = 2;
            return 0.0;
        }

        for (double& s : state)
            s = math::FlushDenormal(s);

        return state[3];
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
};

static_assert(sizeof(OtaCascade) <= 504 && alignof(OtaCascade) <= 8,
              "OtaCascade must remain <= 504 B and 8-byte aligned for Rack compatibility");

} // namespace protocodus::dsp::filters
