#pragma once

// Exact 64-bit integer timing primitives:
// - `Gcd64`: overflow-safe 64-bit greatest common divisor (including INT64_MIN).
// - `RationalClock`: drift-free master-clock-to-host-sample integer timebase
//   with 0.01 ppm crystal trim and bidirectional sub-sample `Position` /
//   `CycleAtPosition` mapping (from Reboot `Render/Timebase.h`).
// - `ClockDivider`: reloading cycle divider with O(1) `CatchUp` for silent
//   channels (from Reboot `Chips/Timer.h`).
// - `RationalRate`, `ApproximateRationalRate`, and `RationalRatioStepper`:
//   drift-free GCD-reduced rational ratio stepping between host and machine
//   rates (from Remit `DSP/Frame.h/.cpp`).
//
// Header-only C++17, zero <cmath>/<cstring>/<vector>, no load-time globals,
// alignof <= 8, O(1) audio-thread-safe Reset().

#include "ProtocodusDSP/Math/Builtins.h"

#include <cstdint>

namespace protocodus::dsp::timing {

// Overflow-safe positive greatest common divisor for 64-bit signed integers.
// Returns 1 when both arguments are 0.
[[nodiscard]] constexpr std::int64_t Gcd64(std::int64_t a, std::int64_t b) noexcept
{
    std::uint64_t ua = a < 0 ? (0ull - static_cast<std::uint64_t>(a)) : static_cast<std::uint64_t>(a);
    std::uint64_t ub = b < 0 ? (0ull - static_cast<std::uint64_t>(b)) : static_cast<std::uint64_t>(b);
    while (ub != 0ull)
    {
        const std::uint64_t r = ua % ub;
        ua = ub;
        ub = r;
    }
    if (ua == 0ull)
        return 1;
    constexpr std::uint64_t kMaxSigned = 0x7fffffffffffffffull;
    return ua > kMaxSigned ? static_cast<std::int64_t>(kMaxSigned) : static_cast<std::int64_t>(ua);
}

struct RationalRate
{
    std::int64_t num = 1;
    std::int64_t den = 1;
};

[[nodiscard]] constexpr RationalRate ReduceRational(std::int64_t num, std::int64_t den) noexcept
{
    if (den == 0)
        return { num >= 0 ? 1 : -1, 1 };
    if (num == 0)
        return { 0, 1 };
    const bool neg = (num < 0) != (den < 0);
    const std::uint64_t un = num < 0 ? (0ull - static_cast<std::uint64_t>(num)) : static_cast<std::uint64_t>(num);
    const std::uint64_t ud = den < 0 ? (0ull - static_cast<std::uint64_t>(den)) : static_cast<std::uint64_t>(den);
    std::uint64_t a = un;
    std::uint64_t b = ud;
    while (b != 0ull)
    {
        const std::uint64_t r = a % b;
        a = b;
        b = r;
    }
    const std::uint64_t g = a != 0ull ? a : 1ull;
    constexpr std::uint64_t kMaxSigned = 0x7fffffffffffffffull;
    const std::uint64_t rn = un / g;
    const std::uint64_t rd = ud / g;
    const std::int64_t sn = rn > kMaxSigned ? static_cast<std::int64_t>(kMaxSigned) : static_cast<std::int64_t>(rn);
    const std::int64_t sd = rd > kMaxSigned ? static_cast<std::int64_t>(kMaxSigned) : static_cast<std::int64_t>(rd);
    return { neg ? -sn : sn, sd };
}

// Finds the closest small rational num / den to a positive rate `rateHz` with
// denominator in [1, maxDen] (stops early when |rateHz * den - num| < 1e-6).
// Recovers exact rational hardware rates such as 4.0 MHz / 168 = 500000 / 21 Hz.
[[nodiscard]] inline RationalRate ApproximateRationalRate(double rateHz, std::int64_t maxDen = 256) noexcept
{
    if (!math::IsFinite(rateHz) || !(rateHz > 0.0))
        return { 1, 1 };
    const std::int64_t limitDen = math::Clamp<std::int64_t>(maxDen, 1, 65536);
    std::int64_t bestNum = math::Max<std::int64_t>(1, math::RoundToInt64(rateHz));
    std::int64_t bestDen = 1;
    double bestErr = 1.0e300;
    for (std::int64_t den = 1; den <= limitDen; ++den)
    {
        const double scaled = rateHz * static_cast<double>(den);
        const std::int64_t num = math::Max<std::int64_t>(1, math::RoundToInt64(scaled));
        const double err = math::Abs(scaled - static_cast<double>(num));
        if (err < bestErr)
        {
            bestErr = err;
            bestNum = num;
            bestDen = den;
            if (err < 1.0e-6)
                break;
        }
    }
    return ReduceRational(bestNum, bestDen);
}

// Drift-free exact rational ratio stepper between a host sample clock and a
// machine/chip sample clock (from Remit Frame.h/.cpp).
//
// Stepping `machineNum / machineDen` Hz against `hostNum / hostDen` Hz:
// - Host samples per machine sample = (hostNum * machineDen) / (hostDen * machineNum)
//   split into integer `takeWholeStep` + reduced fraction `takeRemStep / takeMod`.
// - Machine phase per host sample = (machineNum * hostDen) / (machineDen * hostNum)
//   reduced modulo `sinceMod`.
class RationalRatioStepper
{
public:
    void Prepare(std::int64_t hostNum, std::int64_t hostDen,
                 std::int64_t machineNum, std::int64_t machineDen) noexcept
    {
        const RationalRate h = ReduceRational(hostNum > 0 ? hostNum : 1, hostDen > 0 ? hostDen : 1);
        const RationalRate m = ReduceRational(machineNum > 0 ? machineNum : 1, machineDen > 0 ? machineDen : 1);
        // Host samples per machine tick = (h.num * m.den) / (h.den * m.num).
        // Reduce cross-factors before multiplying so intermediates stay small.
        const std::int64_t g1 = Gcd64(h.num, m.num);
        const std::int64_t g2 = Gcd64(m.den, h.den);
        const std::int64_t takeNum = (h.num / g1) * (m.den / g2);
        const std::int64_t takeDen = (h.den / g2) * (m.num / g1);

        takeWholeStep_ = takeNum / takeDen;
        takeRemStep_ = takeNum % takeDen;
        takeMod_ = takeDen;
        invTakeMod_ = 1.0 / static_cast<double>(takeMod_);

        // Machine phase per host tick = takeDen / takeNum (already coprime).
        sinceStep_ = takeDen % takeNum;
        sinceMod_ = takeNum;
        invSinceMod_ = 1.0 / static_cast<double>(sinceMod_);

        Reset();
    }

    void PrepareFromDouble(double hostRateHz, double machineRateHz, std::int64_t maxDen = 256) noexcept
    {
        const RationalRate h = ApproximateRationalRate(hostRateHz, maxDen);
        const RationalRate m = ApproximateRationalRate(machineRateHz, maxDen);
        Prepare(h.num, h.den, m.num, m.den);
    }

    // O(1) audio-thread-safe reset.
    void Reset() noexcept
    {
        hostCount_ = 0;
        takeWhole_ = 0;
        takeRem_ = 0;
        sinceRem_ = 0;
    }

    // Advance by one host sample, updating the fractional machine phase.
    void AdvanceHost() noexcept
    {
        ++hostCount_;
        sinceRem_ += sinceStep_;
        if (sinceRem_ >= sinceMod_)
            sinceRem_ -= sinceMod_;
    }

    // True when enough host samples have arrived to step the machine once
    // with the given lookahead requirement (in whole host samples).
    [[nodiscard]] bool CanStepMachine(std::int64_t lookaheadHostSamples = 0) const noexcept
    {
        return takeWhole_ + lookaheadHostSamples < hostCount_;
    }

    // Consume one machine sample step and return the previous host position
    // (whole sample index + fractional phase in [0, 1)).
    void StepMachine(std::int64_t& wholeOut, double& fractionOut) noexcept
    {
        wholeOut = takeWhole_;
        fractionOut = static_cast<double>(takeRem_) * invTakeMod_;
        takeWhole_ += takeWholeStep_;
        takeRem_ += takeRemStep_;
        if (takeRem_ >= takeMod_)
        {
            takeRem_ -= takeMod_;
            ++takeWhole_;
        }
    }

    [[nodiscard]] std::int64_t HostCount() const noexcept { return hostCount_; }
    [[nodiscard]] std::int64_t TakeWhole() const noexcept { return takeWhole_; }
    [[nodiscard]] std::int64_t TakeRemainder() const noexcept { return takeRem_; }
    [[nodiscard]] std::int64_t TakeModulus() const noexcept { return takeMod_; }
    [[nodiscard]] double TakeFraction() const noexcept { return static_cast<double>(takeRem_) * invTakeMod_; }
    [[nodiscard]] std::int64_t SinceRemainder() const noexcept { return sinceRem_; }
    [[nodiscard]] std::int64_t SinceModulus() const noexcept { return sinceMod_; }
    [[nodiscard]] double HostPhase() const noexcept { return static_cast<double>(sinceRem_) * invSinceMod_; }

private:
    std::int64_t takeWholeStep_ = 1;
    std::int64_t takeRemStep_ = 0;
    std::int64_t takeMod_ = 1;
    double invTakeMod_ = 1.0;

    std::int64_t sinceStep_ = 0;
    std::int64_t sinceMod_ = 1;
    double invSinceMod_ = 1.0;

    std::int64_t hostCount_ = 0;
    std::int64_t takeWhole_ = 0;
    std::int64_t takeRem_ = 0;
    std::int64_t sinceRem_ = 0;
};

// A hardware board's master clock against the host's sample clock in exact
// 64-bit integers (from Reboot Render/Timebase.h).
//
// The clock is clockNum / clockDen Hz (e.g., 2A03's 19687500 / 11 Hz), off
// nominal by a crystal trim in 0.01 ppm units (1 part in kTrimUnit = 10^8),
// and the host rate is a whole number of hertz. With T = kTrimUnit, cycle c
// falls at c * sampleRate * clockDen * T / (clockNum * (T + trim)) samples.
// Measured from the block's start in units of 1 / (clockNum * (T + trim)) of a
// sample, cycle c sits at f0 + (c - c0) * sampleRate * clockDen * T, where c0
// is the block's first cycle and f0 its sub-sample offset: every intermediate
// stays inside 64 bits so nothing drifts or overflows however long the host plays.
class RationalClock
{
public:
    // A trim of 1 is one part in kTrimUnit of the clock: 0.01 ppm.
    static constexpr std::int64_t kTrimUnit = 100000000;
    static constexpr int kMaxSubBits = 30;

    // Setup: configures clock frequency, host sample rate, and crystal trim,
    // restarting at cycle 0 on the block boundary.
    void Set(std::int64_t clockNum, std::int64_t clockDen, int sampleRate, std::int64_t trim = 0) noexcept
    {
        num_ = clockNum > 0 ? clockNum : 1;
        const std::int64_t den = clockDen > 0 ? clockDen : 1;
        const std::int64_t sr = sampleRate > 0 ? static_cast<std::int64_t>(sampleRate) : 48000;
        const std::int64_t safeTrim = math::Clamp<std::int64_t>(trim, -(kTrimUnit - 1), kTrimUnit);
        perSample_ = num_ * (kTrimUnit + safeTrim);
        perCycle_ = sr * den * kTrimUnit;
        c0_ = 0;
        f0_ = 0;
    }

    // Retunes the clock from the block's start on as a crystal trimmer turned
    // while running: the block's first cycle keeps its place in time.
    void Trim(std::int64_t trim) noexcept
    {
        const std::int64_t safeTrim = math::Clamp<std::int64_t>(trim, -(kTrimUnit - 1), kTrimUnit);
        const std::int64_t next = num_ * (kTrimUnit + safeTrim);
        if (next == perSample_ || perSample_ <= 0)
            return;
        f0_ = static_cast<std::int64_t>(
            static_cast<double>(f0_) * (static_cast<double>(next) / static_cast<double>(perSample_)));
        perSample_ = next;
    }

    // Starts the block at `cycle` on a sample boundary (e.g., a chip that has
    // run before the host's first sample).
    void Restart(std::int64_t cycle) noexcept
    {
        c0_ = cycle;
        f0_ = 0;
    }

    // O(1) audio-thread-safe reset to cycle 0 on the block boundary.
    void Reset() noexcept
    {
        c0_ = 0;
        f0_ = 0;
    }

    // The first cycle of the current block.
    [[nodiscard]] std::int64_t Start() const noexcept { return c0_; }
    [[nodiscard]] std::int64_t PhaseOffset() const noexcept { return f0_; }
    [[nodiscard]] std::int64_t PerSample() const noexcept { return perSample_; }
    [[nodiscard]] std::int64_t PerCycle() const noexcept { return perCycle_; }

    // The first cycle at or after `frame` samples into the block.
    [[nodiscard]] std::int64_t CycleAt(int frame) const noexcept
    {
        const std::int64_t target = static_cast<std::int64_t>(frame) * perSample_ - f0_;
        if (target <= 0)
            return c0_;
        return c0_ + (target + perCycle_ - 1) / perCycle_;
    }

    // The first cycle at or after `position`, measured in 2^-subBits samples
    // from the block's start (bidirectional partner of Position()).
    [[nodiscard]] std::int64_t CycleAtPosition(std::int64_t position, int subBits) const noexcept
    {
        const int bits = math::Clamp(subBits, 0, kMaxSubBits);
        if (bits == 0)
        {
            const std::int64_t target = position * perSample_ - f0_;
            if (target <= 0)
                return c0_;
            return c0_ + (target + perCycle_ - 1) / perCycle_;
        }
        const std::int64_t mask = (std::int64_t { 1 } << bits) - 1;
        const std::int64_t whole = position >> bits;
        const std::int64_t sub = position & mask;
        // position * perSample / 2^bits rounded up, split into two halves to stay inside 64 bits.
        const std::int64_t target = whole * perSample_ + sub * (perSample_ >> bits)
            + ((sub * (perSample_ & mask) + mask) >> bits) - f0_;
        if (target <= 0)
            return c0_;
        return c0_ + (target + perCycle_ - 1) / perCycle_;
    }

    // Where `cycle` falls, in 2^-subBits samples from the block's start, rounded
    // down. Uses two-step long division of half the sub-bits so the remainder
    // shift stays inside 64 bits with zero signed-shift UB.
    [[nodiscard]] std::int64_t Position(std::int64_t cycle, int subBits) const noexcept
    {
        const int bits = math::Clamp(subBits, 0, kMaxSubBits);
        const std::int64_t units = f0_ + (cycle - c0_) * perCycle_;
        // Euclidean floor division: units = q * perSample_ + r with 0 <= r < perSample_.
        std::int64_t q = units / perSample_;
        std::int64_t r = units % perSample_;
        if (r < 0)
        {
            r += perSample_;
            --q;
        }
        if (bits == 0)
            return q;
        const int half = bits / 2;
        const int rest = bits - half;
        std::uint64_t uq = static_cast<std::uint64_t>(q);
        std::uint64_t ur = static_cast<std::uint64_t>(r);
        const std::uint64_t ps = static_cast<std::uint64_t>(perSample_);
        ur <<= half;
        uq = (uq << half) + (ur / ps);
        ur %= ps;
        ur <<= rest;
        uq = (uq << rest) + (ur / ps);
        return static_cast<std::int64_t>(uq);
    }

    // Moves the block start `frames` samples forward (no-op if frames <= 0).
    void Advance(int frames) noexcept
    {
        if (frames <= 0)
            return;
        const std::int64_t next = CycleAt(frames);
        f0_ += (next - c0_) * perCycle_ - static_cast<std::int64_t>(frames) * perSample_;
        c0_ = next;
    }

private:
    std::int64_t num_ = 1;
    std::int64_t perSample_ = kTrimUnit;       // num * (T + trim): one sample in exact units
    std::int64_t perCycle_ = 48000LL * kTrimUnit; // rate * den * T: one cycle in the same units
    std::int64_t c0_ = 0;
    std::int64_t f0_ = 0;
};

// Reloading cycle divider in master cycles (from Reboot Chips/Timer.h):
// `due` is the cycle of its next reload, repeating every `period` cycles.
// Silent channels skip visiting it and catch up in O(1) when heard again,
// resuming in exact hardware phase.
struct ClockDivider
{
    std::int64_t due = 0;
    std::int64_t period = 1;

    constexpr void Reset(std::int64_t startDue = 0, std::int64_t newPeriod = 1) noexcept
    {
        due = startDue;
        period = newPeriod > 0 ? newPeriod : 1;
    }

    // Number of reloads occurring strictly before `now`, advancing `due` to
    // the first reload at or after `now` in O(1).
    constexpr std::int64_t CatchUp(std::int64_t now) noexcept
    {
        if (due >= now || period <= 0)
            return 0;
        const std::int64_t k = (now - due - 1) / period + 1;
        due += k * period;
        return k;
    }
};

[[nodiscard]] constexpr std::int64_t EarliestCycle(std::int64_t a, std::int64_t b) noexcept
{
    return b < a ? b : a;
}

} // namespace protocodus::dsp::timing
