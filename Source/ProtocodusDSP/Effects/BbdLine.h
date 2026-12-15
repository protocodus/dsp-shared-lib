#pragma once

// Generic N-stage two-phase clocked bucket-brigade device (BBD) shift register,
// Thornber (1974) correlated storage + transfer bucket noise, and pluggable
// static MOSFET source-follower transfer curves:
//
// - BbdBucketNoise: effective output-packet covariance family (Thornber 1974,
//   BSTJ 53(7) pp. 1236-1237/1244; Weckler/Buss, Reticon 1977, p. 5/Fig. 6):
//     x = sqrt(1 - r) * s + sqrt(r / (1 + c^2)) * (t - c * t_prev)
//   Unit variance before weighting normalization, normalized PSD 1 - eta*cos(w)
//   with eta = 2*r*c / (1 + c^2).
//
// - BbdAsymmetricTransfer / BbdLinearTransfer: pluggable static input overload
//   transfer curves f(x) = x / (1 + c1*(x/L) + c2*(x/L)^2 + |x/L|^p)^(1/p)
//   (unity tangent at 0, +/-L rails, overflow-safe at extreme overdrive).
//
// - BbdLine<Stages, MaxBlepEvents>: two-phase clocked N-stage BBD (N/2 storage
//   pairs, opposite-edge input capture at integer phase and output release at
//   half-integer phase per Holters & Parker DAFx-18 Eq. 1 / Panasonic MN3009
//   p. 43, giving exact centre delay (N/2)/f_CP), Lagrange-3 fractional input
//   capture, clock-tracking aggregate CTI pole, and deterministic 4-point
//   Lagrange PolyBlep4 output reconstruction (past + lookahead events with
//   local non-mutating state prediction).
//
// Extracted from virtual-instrument-youknow
// (YouKnowChorus.h, YouKnowChorus.cpp, YouKnowChorusBucketNoise.h).

#include "ProtocodusDSP/Filters/DelayLine.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/RandomBits.h"
#include "ProtocodusDSP/Oscillators/Blep.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace protocodus::dsp::effects {

// Thornber (1974) / Reticon (1977) effective BBD output-packet noise family:
// transfer fluctuations enter successive packets with opposite signs while
// storage fluctuations are independent; finite transfer weakens pair correlation.
//
//   x = sqrt(1 - r) * s + sqrt(r / (1 + c^2)) * (t - c * t_prev)
//   Var(x) = 1 (before Normalize), normalized PSD = 1 - eta * cos(w),
//   eta = 2 * r * c / (1 + c^2).
//
// This is an effective output-packet covariance family, not a per-bucket
// microscopic kT/C simulation.
struct BbdBucketNoise
{
    struct Coefficients
    {
        double storage = 1.0;
        double transfer = 0.0;
        double correlation = 1.0;
        double eta = 0.0;
        double aWeightedScale = 1.0;
    };

    static Coefficients Design(double transferFraction, double correlation = 1.0) noexcept
    {
        const double r = math::IsFinite(transferFraction) ? math::Clamp(transferFraction, 0.0, 1.0) : 0.0;
        const double c = math::IsFinite(correlation) ? math::Clamp(correlation, 0.0, 1.0) : 1.0;
        const double denom = 1.0 + c * c;
        return {
            math::Sqrt(1.0 - r),
            math::Sqrt(r / denom),
            c,
            (2.0 * r * c) / denom,
            1.0
        };
    }

    // Redistribute an existing output-noise budget rather than changing total
    // A-weighted power: weightedCosineMoment = integral[W(f)*cos(2*pi*f/fCP)] /
    // integral[W(f)] over the passband.
    static void Normalize(Coefficients& c, double weightedCosineMoment) noexcept
    {
        const double m = math::IsFinite(weightedCosineMoment)
            ? math::Clamp(weightedCosineMoment, -1.0, 1.0) : 0.0;
        c.aWeightedScale = 1.0 / math::Sqrt(math::Max(1.0 - c.eta * m, 1.0e-12));
    }

    static double Step(double storageDraw, double transferDraw,
                       double previousTransferDraw, const Coefficients& c) noexcept
    {
        if (c.transfer == 0.0)
            return storageDraw;
        return c.aWeightedScale * (c.storage * storageDraw
             + c.transfer * (transferDraw - c.correlation * previousTransferDraw));
    }
};

// Identity transfer curve (linear ideal BBD buckets).
struct BbdLinearTransfer
{
    double operator()(double x) const noexcept { return x; }
};

// Constrained algebraic MOSFET source-follower static BBD transfer curve:
//   f(x) = x / (1 + c1*(x/L) + c2*(x/L)^2 + |x/L|^p)^(1/p)
// Preserves f(0) = 0, f'(0) = 1, and +/-L saturation rails. Strict monotonicity
// holds whenever 4*c2*(1 - 2/p) > c1^2*(1 - 1/p)^2. Evaluated via the inverse-
// magnitude form above |x| > L so extreme finite inputs approach +/-L smoothly
// without intermediate power overflow.
//
// Default parameters fit the Panasonic MN3009 datasheet typical THD curves
// (pp. 38-40: 0.3% THD at 0.78 Vrms, ~2% at 2.0 Vrms, 2.924 V rail asymptote),
// referred to YouKnow's normalized signal scale (1.0 = 2.6 V at the BBD node).
struct BbdAsymmetricTransfer
{
    double level = 1.1246614;     // [spec] +/-2.924 V rail on YouKnow's 2.6 V/unit scale
    double linear = 0.0;          // [estimate] c1: quadratic H2 asymmetry (0 = symmetric)
    double quadratic = 1.2044546; // [reported] c2: fit to Panasonic MN3009 pp. 38-40 THD curve
    double exponent = 12.9395323; // [reported] p: fit to Panasonic MN3009 pp. 38-40 rail closure

    double operator()(double input) const noexcept
    {
        if (!math::IsFinite(input) || input == 0.0 || !(level > 0.0) || !(exponent > 2.0))
            return 0.0;
        const double u = input / level;
        const double mag = math::Abs(u);
        if (mag <= 1.0)
        {
            const double base = 1.0 + linear * u + quadratic * (u * u) + math::Pow(mag, exponent);
            if (!(base > 0.0))
                return input;
            return input / math::Pow(base, 1.0 / exponent);
        }
        const double inv = 1.0 / mag;
        const double sgn = u < 0.0 ? -1.0 : 1.0;
        const double invPm2 = math::Pow(inv, exponent - 2.0);
        const double invPm1 = invPm2 * inv;
        const double invP = invPm1 * inv;
        const double term = 1.0
            + linear * sgn * invPm1
            + quadratic * invPm2
            + invP;
        const double corr = term > 0.0 ? math::Pow(term, 1.0 / exponent) : 1.0;
        return math::Copysign(level / corr, input);
    }
};

// Generic N-stage two-phase clocked bucket-brigade delay line.
// `Stages` must be an even integer >= 4 (storage uses Stages / 2 charge pairs).
// Opposite-edge clocking places input acquisition at integer clock phases and
// output release at half-integer phases, giving an exact mean delay of
// (Stages / 2) / clockHz seconds.
//
// Operating clock-rate bounds:
// - `MaxBlepEvents` must be strictly less than `Stages / 2` so lookahead
//   prediction never overruns the cell ring (defaults to min(64, Stages/2 - 1)).
// - Full 2-sample PolyBlep4 past-event retention holds for
//   `clockHz <= (MaxBlepEvents / 2) * sampleRate`; half-cycle stepping caps at
//   `clockHz <= MaxBlepEvents * sampleRate` (above which excess whole periods
//   are discarded to guarantee hard-bounded real-time cost).
template <int Stages = 256, int MaxBlepEvents = ((Stages / 2) <= 64 ? (Stages / 2 - 1) : 64)>
class BbdLine
{
    static_assert(Stages >= 4 && (Stages & 1) == 0, "BbdLine Stages must be an even integer >= 4");
    static_assert(MaxBlepEvents >= 1 && MaxBlepEvents < (Stages / 2),
                  "BbdLine MaxBlepEvents must satisfy 1 <= MaxBlepEvents < Stages / 2");

public:
    static constexpr int kStages = Stages;
    static constexpr int kCellPairs = Stages / 2;
    static constexpr int kMaxBlepEvents = MaxBlepEvents;
    static constexpr int kMaxHalfCycleEventsPerSample = MaxBlepEvents * 2;

    // [spec] Aggregate Panasonic MN3009 charge-transfer inefficiency (CTI) pole
    // advanced once per clock shift (MN3009 datasheet 12 kHz -3 dB BW row at
    // 40 kHz clock, minus rectangular hold sinc(0.3) = -1.326 dB -> -1.674 dB
    // residual pole, giving -3.000 dB vs DC and -2.972 dB vs 1 kHz).
    // Default transferSmear = 1.0 is ideal lossless CTI.
    static constexpr double kMn3009TransferSmear = 0.8654743;

    double transferSmear = 1.0;        // CTI pole alpha in (0, 1]; 1.0 = lossless
    double insertionGain = 1.0;        // output-stage insertion gain before noise sum
    BbdBucketNoise::Coefficients bucketNoise {};

    // Strictly O(1) audio-thread-safe reset via bucket-ring horizon tracking
    // (bit-exact vs freshly constructed/cleared instance; zero array fills).
    void Reset(std::uint32_t seed = 0x12345678u) noexcept
    {
        writeIndex_ = 0;
        cellsWritten_ = 0;
        clockPhase_ = 0.0;
        transferState_ = 0.0;
        held_ = 0.0;
        previousInput_ = 0.0;
        previousInput2_ = 0.0;
        previousInput3_ = 0.0;
        pastBlepEventCount_ = 0;
        const std::uint32_t s = seed != 0u ? seed : 1u;
        noiseState_ = math::Mix32(s ^ 0xA5A55A5Au);
        if (noiseState_ == 0u) noiseState_ = 1u;
        transferNoiseState_ = math::Mix32(s ^ 0x5A5AA5A5u);
        if (transferNoiseState_ == 0u) transferNoiseState_ = 2u;
        previousTransferNoise_ = 0.0;
    }

    // Setup-time full zeroing of bucket ring and BLEP history.
    void Clear(std::uint32_t seed = 0x12345678u) noexcept
    {
        cells_.fill(0.0);
        pastBlepEvents_.fill({});
        Reset(seed);
    }

    // Retain physical bucket charges, clock phase, CTI state, and noise state
    // across a host sample-rate change; clear grid-dependent BLEP and input histories.
    void Retime() noexcept
    {
        previousInput_ = 0.0;
        previousInput2_ = 0.0;
        previousInput3_ = 0.0;
        pastBlepEventCount_ = 0;
    }

    double HeldOutput() const noexcept { return held_; }
    double ClockPhase() const noexcept { return clockPhase_; }

    // Advance one host sample at `sampleRate` with BBD clock `clockHz`.
    // `transfer` maps the captured input voltage at each input clock edge.
    // `noiseAmplitude` scales unit-RMS Thornber bucket noise injected at each output edge.
    template <class TransferFn = BbdLinearTransfer>
    double Process(double input,
                   double clockHz,
                   double sampleRate,
                   double noiseAmplitude = 0.0,
                   bool useBlep = true,
                   TransferFn&& transfer = {}) noexcept
    {
        const double safeIn = math::IsFinite(input) ? input : 0.0;
        const double safeFs = (math::IsFinite(sampleRate) && sampleRate > 1.0) ? sampleRate : 48000.0;
        const double safeClk = (math::IsFinite(clockHz) && clockHz > 0.0) ? clockHz : 0.0;
        const double safeNoise = math::IsFinite(noiseAmplitude) ? noiseAmplitude : 0.0;
        const double smear = math::IsFinite(transferSmear) ? math::Clamp(transferSmear, 1.0e-6, 1.0) : 1.0;

        AgeBlepEvents();

        const double increment = safeClk / safeFs;
        const double endPhase = clockPhase_ + increment;

        // Opposite-edge two-phase clocking:
        // halfEvent odd  -> 0.5, 1.5, ... -> output read + CTI + noise + BLEP event
        // halfEvent even -> 1.0, 2.0, ... -> input capture + transfer + bucket write
        int halfEvent = clockPhase_ < 0.5 ? 1 : 2;
        for (int events = 0;
             events < kMaxHalfCycleEventsPerSample && 0.5 * static_cast<double>(halfEvent) <= endPhase;
             ++events, ++halfEvent)
        {
            const double eventPhase = 0.5 * static_cast<double>(halfEvent);
            const double ageInSamples = increment > 0.0
                ? math::Clamp((endPhase - eventPhase) / increment, 0.0, 1.0)
                : 0.0;

            if ((halfEvent & 1) == 0)
            {
                const double atEdge = InterpolateInput(safeIn, previousInput_, previousInput2_,
                                                       previousInput3_, ageInSamples);
                writeIndex_ = (writeIndex_ + 1 < kCellPairs) ? (writeIndex_ + 1) : 0;
                const double written = transfer(atEdge);
                cells_[static_cast<std::size_t>(writeIndex_)] = math::IsFinite(written) ? written : 0.0;
                if (cellsWritten_ < kCellPairs)
                    ++cellsWritten_;
                continue;
            }

            // Slot about to be overwritten on the next integer input edge emerges now,
            // placing input n at output phase n + (kCellPairs - 0.5).
            const int readIndex = (writeIndex_ + 1 < kCellPairs) ? (writeIndex_ + 1) : 0;
            const double emerging = ReadCell(readIndex);
            const double heldBefore = held_;

            // Clock-tracking aggregate CTI pole (one update per BBD shift period).
            transferState_ += smear * (emerging - transferState_);

            double draw = 0.0;
            if (safeNoise != 0.0)
            {
                noiseState_ = NextRng(noiseState_);
                transferNoiseState_ = NextRng(transferNoiseState_);
                const double transferDraw = UnitRmsFromState(transferNoiseState_);
                draw = BbdBucketNoise::Step(UnitRmsFromState(noiseState_),
                                            transferDraw, previousTransferNoise_, bucketNoise);
                previousTransferNoise_ = transferDraw;
            }
            held_ = transferState_ * insertionGain + draw * safeNoise;
            RememberBlepEvent(held_ - heldBefore, ageInSamples);
        }

        clockPhase_ = endPhase;
        if (clockPhase_ >= 1.0)
            clockPhase_ -= math::Floor(clockPhase_);

        previousInput3_ = previousInput2_;
        previousInput2_ = previousInput_;
        previousInput_ = safeIn;

        if (!useBlep)
            return held_;
        return held_ + DeterministicBlepCorrection(increment, safeNoise, smear);
    }

private:
    struct BlepEvent
    {
        double jump = 0.0;
        double ageInSamples = 0.0;
    };

    static std::uint32_t NextRng(std::uint32_t state) noexcept
    {
        const std::uint32_t next = math::XorShift32(state);
        return next != 0u ? next : 1u;
    }

    // Zero-mean, unit-RMS draw from a 32-bit uniform xorshift state:
    // uniform on (-1, 1) has variance 1/3, so multiply by sqrt(3).
    static double UnitRmsFromState(std::uint32_t state) noexcept
    {
        constexpr double kSqrt3 = 1.73205080756887729353;
        const double bipolar = static_cast<double>(static_cast<std::int32_t>(state)) * (1.0 / 2147483648.0);
        return bipolar * kSqrt3;
    }

    static double InterpolateInput(double current, double previous,
                                   double previous2, double previous3,
                                   double ageInSamples) noexcept
    {
        const double age = math::Clamp(ageInSamples, 0.0, 1.0);
        const double y = filters::InterpolateLagrange3(previous3, previous2, previous, current, 2.0 - age);
        return math::IsFinite(y) ? y : 0.0;
    }

    void AgeBlepEvents() noexcept
    {
        int retained = 0;
        for (int i = 0; i < pastBlepEventCount_; ++i)
        {
            BlepEvent ev = pastBlepEvents_[static_cast<std::size_t>(i)];
            ev.ageInSamples += 1.0;
            if (ev.ageInSamples < 2.0)
                pastBlepEvents_[static_cast<std::size_t>(retained++)] = ev;
        }
        pastBlepEventCount_ = retained;
    }

    void RememberBlepEvent(double jump, double ageInSamples) noexcept
    {
        if (pastBlepEventCount_ >= kMaxBlepEvents)
            return;
        pastBlepEvents_[static_cast<std::size_t>(pastBlepEventCount_++)] = { jump, ageInSamples };
    }

    // Reconstruct past (age < 2) and upcoming lookahead (distance < 2) staircase
    // edges via PolyBlep4 using local copies of CTI/RNG state (never mutating live state).
    double DeterministicBlepCorrection(double clockIncrement, double noiseAmplitude, double smear) const noexcept
    {
        double correction = 0.0;
        for (int i = 0; i < pastBlepEventCount_; ++i)
        {
            const auto& ev = pastBlepEvents_[static_cast<std::size_t>(i)];
            correction += ev.jump * oscillators::PolyBlep4(ev.ageInSamples);
        }
        if (!(clockIncrement > 0.0) || !math::IsFinite(clockIncrement))
            return correction;

        const double invInc = 1.0 / clockIncrement;
        const bool outputPendingThisPeriod = clockPhase_ < 0.5;
        double distance = ((outputPendingThisPeriod ? 0.5 : 1.5) - clockPhase_) * invInc;

        double predTransfer = transferState_;
        double predHeld = held_;
        std::uint32_t predNoise = noiseState_;
        std::uint32_t predTransferNoise = transferNoiseState_;
        double predPrevTransferNoise = previousTransferNoise_;
        int futureIndex = writeIndex_;
        if (!outputPendingThisPeriod)
            futureIndex = (futureIndex + 1 < kCellPairs) ? (futureIndex + 1) : 0;

        const int maxLookahead = math::Min(kMaxBlepEvents, kCellPairs - 1);
        for (int ev = 0; ev < maxLookahead && distance < 2.0; ++ev, distance += invInc)
        {
            futureIndex = (futureIndex + 1 < kCellPairs) ? (futureIndex + 1) : 0;
            const double before = predHeld;
            predTransfer += smear * (ReadCell(futureIndex) - predTransfer);
            double draw = 0.0;
            if (noiseAmplitude != 0.0)
            {
                predNoise = NextRng(predNoise);
                predTransferNoise = NextRng(predTransferNoise);
                const double tDraw = UnitRmsFromState(predTransferNoise);
                draw = BbdBucketNoise::Step(UnitRmsFromState(predNoise), tDraw, predPrevTransferNoise, bucketNoise);
                predPrevTransferNoise = tDraw;
            }
            predHeld = predTransfer * insertionGain + draw * noiseAmplitude;
            const double jump = predHeld - before;
            // Future edges enter with opposite sign: s[0] - (s[1] - s[0]) * PolyBlep4(dist).
            correction -= jump * oscillators::PolyBlep4(distance);
        }
        return correction;
    }

    double ReadCell(int idx) const noexcept
    {
        if (cellsWritten_ >= kCellPairs || (idx >= 1 && idx <= cellsWritten_))
            return cells_[static_cast<std::size_t>(idx)];
        return 0.0;
    }

    std::array<double, static_cast<std::size_t>(kCellPairs)> cells_ {};
    int writeIndex_ = 0;
    int cellsWritten_ = 0;
    double clockPhase_ = 0.0;
    double transferState_ = 0.0;
    double held_ = 0.0;
    double previousInput_ = 0.0;
    double previousInput2_ = 0.0;
    double previousInput3_ = 0.0;
    std::array<BlepEvent, static_cast<std::size_t>(kMaxBlepEvents)> pastBlepEvents_ {};
    int pastBlepEventCount_ = 0;
    std::uint32_t noiseState_ = 1u;
    std::uint32_t transferNoiseState_ = 2u;
    double previousTransferNoise_ = 0.0;
};

} // namespace protocodus::dsp::effects
