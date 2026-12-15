#pragma once

// Exact 64-bit integer timing primitives:
// - `Gcd64`: overflow-safe 64-bit greatest common divisor (including INT64_MIN).
// - `RationalClock`: drift-free master-clock-to-host-sample integer timebase
//   with 0.01 ppm crystal trim, freestanding pure-C++17 128-bit multiply-divide
//   (zero `__*ti3` compiler-rt symbols under `-fno-builtin`, bit-identical
//   across Clang/GCC/MSVC/Rack), overflow-safe DAW block sizes, and exact
//   bidirectional sub-sample `Position` / `CycleAtPosition` mapping up to
//   `kMaxSubBits = 30` (from Reboot `Render/Timebase.h`).
// - `ClockDivider`: reloading cycle divider with overflow-free O(1) `CatchUp`
//   for silent channels (from Reboot `Chips/Timer.h`).
// - `RationalRate`, `ApproximateRationalRate`, and `RationalRatioStepper`:
//   drift-free GCD-reduced rational ratio stepping between host and machine
//   rates (from Remit `DSP/Frame.h/.cpp`).
//
// Header-only C++17, zero <cmath>/<cstring>/<vector>, no load-time globals,
// alignof <= 8, O(1) audio-thread-safe Reset().

#include "ProtocodusDSP/Math/Builtins.h"

#include <cstdint>
#include <limits>

namespace protocodus::dsp::timing {

namespace detail {

// Freestanding pure-C++17 unsigned 128-bit arithmetic.
// Avoids compiler `__int128` division helpers (`___udivti3` / `___divti3` /
// `___umodti3`) that break freestanding Reason Rack Extension linking under
// `-fno-builtin`, while keeping a native 64-bit fast path whenever `hi == 0`.
struct UInt128
{
    std::uint64_t lo = 0;
    std::uint64_t hi = 0;

    constexpr UInt128() noexcept = default;
    constexpr UInt128(std::uint64_t v) noexcept : lo(v), hi(0) {}
    constexpr UInt128(std::uint64_t h, std::uint64_t l) noexcept : lo(l), hi(h) {}

    [[nodiscard]] static constexpr UInt128 Mul64(std::uint64_t a, std::uint64_t b) noexcept
    {
        const std::uint64_t a0 = a & 0xffffffffull;
        const std::uint64_t a1 = a >> 32;
        const std::uint64_t b0 = b & 0xffffffffull;
        const std::uint64_t b1 = b >> 32;
        const std::uint64_t p00 = a0 * b0;
        const std::uint64_t p01 = a0 * b1;
        const std::uint64_t p10 = a1 * b0;
        const std::uint64_t p11 = a1 * b1;
        const std::uint64_t mid = (p00 >> 32) + (p01 & 0xffffffffull) + (p10 & 0xffffffffull);
        const std::uint64_t outLo = (p00 & 0xffffffffull) | (mid << 32);
        const std::uint64_t outHi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
        return UInt128(outHi, outLo);
    }

    [[nodiscard]] constexpr bool IsZero() const noexcept { return hi == 0 && lo == 0; }
    [[nodiscard]] constexpr bool operator<(const UInt128& o) const noexcept
    {
        return hi < o.hi || (hi == o.hi && lo < o.lo);
    }
    [[nodiscard]] constexpr bool operator>(const UInt128& o) const noexcept { return o < *this; }
    [[nodiscard]] constexpr bool operator<=(const UInt128& o) const noexcept { return !(o < *this); }
    [[nodiscard]] constexpr bool operator>=(const UInt128& o) const noexcept { return !(*this < o); }

    [[nodiscard]] constexpr UInt128 operator+(const UInt128& o) const noexcept
    {
        const std::uint64_t s = lo + o.lo;
        return UInt128(hi + o.hi + (s < lo ? 1ull : 0ull), s);
    }
    [[nodiscard]] constexpr UInt128 operator-(const UInt128& o) const noexcept
    {
        const std::uint64_t d = lo - o.lo;
        return UInt128(hi - o.hi - (lo < o.lo ? 1ull : 0ull), d);
    }
    [[nodiscard]] constexpr UInt128 operator<<(int shift) const noexcept
    {
        if (shift <= 0)
            return *this;
        if (shift >= 128)
            return UInt128(0, 0);
        if (shift >= 64)
            return UInt128(lo << (shift - 64), 0);
        return UInt128((hi << shift) | (lo >> (64 - shift)), lo << shift);
    }
    [[nodiscard]] constexpr UInt128 operator>>(int shift) const noexcept
    {
        if (shift <= 0)
            return *this;
        if (shift >= 128)
            return UInt128(0, 0);
        if (shift >= 64)
            return UInt128(0, hi >> (shift - 64));
        return UInt128(hi >> shift, (lo >> shift) | (hi << (64 - shift)));
    }
};

// Exact 128-bit unsigned division with native 64-bit fast path when both
// operands fit in 64 bits. Emits zero compiler-rt `__*ti3` calls.
inline void DivMod128(UInt128 num, UInt128 den, UInt128& qOut, UInt128& rOut) noexcept
{
    if (den.IsZero())
    {
        qOut = UInt128(0, 0);
        rOut = UInt128(0, 0);
        return;
    }
    if (num.hi == 0 && den.hi == 0)
    {
        qOut = UInt128(0, num.lo / den.lo);
        rOut = UInt128(0, num.lo % den.lo);
        return;
    }
    if (num < den)
    {
        qOut = UInt128(0, 0);
        rOut = num;
        return;
    }
    UInt128 q(0, 0);
    UInt128 r(0, 0);
    // Start at the highest populated half to skip 64 zero iterations when num.hi == 0.
    const int topBit = num.hi != 0 ? 127 : 63;
    for (int bit = topBit; bit >= 0; --bit)
    {
        r = r << 1;
        const std::uint64_t b = bit >= 64 ? ((num.hi >> (bit - 64)) & 1ull) : ((num.lo >> bit) & 1ull);
        r.lo |= b;
        if (r >= den)
        {
            r = r - den;
            if (bit >= 64)
                q.hi |= (1ull << (bit - 64));
            else
                q.lo |= (1ull << bit);
        }
    }
    qOut = q;
    rOut = r;
}

[[nodiscard]] inline UInt128 Gcd128(UInt128 a, UInt128 b) noexcept
{
    while (!b.IsZero())
    {
        UInt128 q, r;
        DivMod128(a, b, q, r);
        a = b;
        b = r;
    }
    return a.IsZero() ? UInt128(1) : a;
}

} // namespace detail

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
    constexpr double kMaxExactRate = 4.0e18; // [estimate] safely below INT64_MAX for RoundToInt64
    if (rateHz >= kMaxExactRate)
        return { static_cast<std::int64_t>(kMaxExactRate), 1 };
    const std::int64_t limitDen = math::Clamp<std::int64_t>(maxDen, 1, 65536);
    std::int64_t bestNum = math::Max<std::int64_t>(1, math::RoundToInt64(rateHz));
    std::int64_t bestDen = 1;
    double bestErr = 1.0e300;
    for (std::int64_t den = 1; den <= limitDen; ++den)
    {
        const double scaled = rateHz * static_cast<double>(den);
        if (!math::IsFinite(scaled) || scaled >= kMaxExactRate)
            break;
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
        // Reduce cross-factors before multiplying in 128-bit unsigned arithmetic
        // so large coprime 64-bit inputs never overflow signed int64_t.
        const std::int64_t g1 = Gcd64(h.num, m.num);
        const std::int64_t g2 = Gcd64(m.den, h.den);
        detail::UInt128 num128 = detail::UInt128::Mul64(
            static_cast<std::uint64_t>(h.num / g1),
            static_cast<std::uint64_t>(m.den / g2));
        detail::UInt128 den128 = detail::UInt128::Mul64(
            static_cast<std::uint64_t>(h.den / g2),
            static_cast<std::uint64_t>(m.num / g1));
        constexpr std::uint64_t kMaxSigned = 0x7fffffffffffffffull;
        const detail::UInt128 limit(0, kMaxSigned);
        if (num128 > limit || den128 > limit)
        {
            const detail::UInt128 g = detail::Gcd128(num128, den128);
            detail::UInt128 rUnused;
            detail::DivMod128(num128, g, num128, rUnused);
            detail::DivMod128(den128, g, den128, rUnused);
            while (num128 > limit || den128 > limit)
            {
                num128 = (num128 + detail::UInt128(1)) >> 1;
                den128 = (den128 + detail::UInt128(1)) >> 1;
            }
        }
        const std::int64_t takeNum = num128.lo > 0 ? static_cast<std::int64_t>(num128.lo) : 1;
        const std::int64_t takeDen = den128.lo > 0 ? static_cast<std::int64_t>(den128.lo) : 1;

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
        const std::int64_t gap = sinceMod_ - sinceStep_;
        if (sinceRem_ >= gap)
            sinceRem_ -= gap;
        else
            sinceRem_ += sinceStep_;
    }

    // True when enough host samples have arrived to step the machine once
    // with the given lookahead requirement (in whole host samples).
    [[nodiscard]] bool CanStepMachine(std::int64_t lookaheadHostSamples = 0) const noexcept
    {
        if (lookaheadHostSamples >= 0)
        {
            if (takeWhole_ > (std::numeric_limits<std::int64_t>::max)() - lookaheadHostSamples)
                return false;
            return takeWhole_ + lookaheadHostSamples < hostCount_;
        }
        if (takeWhole_ < (std::numeric_limits<std::int64_t>::min)() - lookaheadHostSamples)
            return true;
        return takeWhole_ + lookaheadHostSamples < hostCount_;
    }

    // Consume one machine sample step and return the previous host position
    // (whole sample index + fractional phase in [0, 1)).
    void StepMachine(std::int64_t& wholeOut, double& fractionOut) noexcept
    {
        wholeOut = takeWhole_;
        fractionOut = static_cast<double>(takeRem_) * invTakeMod_;
        takeWhole_ += takeWholeStep_;
        const std::int64_t gap = takeMod_ - takeRemStep_;
        if (takeRem_ >= gap)
        {
            takeRem_ -= gap;
            ++takeWhole_;
        }
        else
        {
            takeRem_ += takeRemStep_;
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
// integers (from Reboot Render/Timebase.h, hardened with freestanding 128-bit
// multiply-divide across arbitrary DAW block sizes and sub-sample resolutions
// up to `kMaxSubBits = 30`).
//
// The clock is clockNum / clockDen Hz (e.g., 2A03's 19687500 / 11 Hz), off
// nominal by a crystal trim in 0.01 ppm units (1 part in kTrimUnit = 10^8),
// and the host rate is a whole number of hertz. With T = kTrimUnit, cycle c
// falls at c * sampleRate * clockDen * T / (clockNum * (T + trim)) samples.
// Full kTrimUnit precision is preserved whenever `(perSample_, perCycle_)` fit
// in 64 bits; extreme inputs exceeding `INT64_MAX` are GCD-reduced (and halved
// together if still above `INT64_MAX`) to stay overflow-free. All intermediate
// products use freestanding `UInt128` arithmetic (zero `__*ti3` runtime calls),
// maintaining the exact invariant `0 <= f0_ < perCycle_` across `Advance()`
// and `Trim()`.
class RationalClock
{
public:
    // A trim of 1 is one part in kTrimUnit of the clock: 0.01 ppm [spec].
    static constexpr std::int64_t kTrimUnit = 100000000;
    static constexpr int kMaxSubBits = 30;

    // Setup: configures clock frequency, host sample rate, and crystal trim,
    // restarting at cycle 0 on the block boundary.
    void Set(std::int64_t clockNum, std::int64_t clockDen, int sampleRate, std::int64_t trim = 0) noexcept
    {
        num_ = clockNum > 0 ? clockNum : 1;
        den_ = clockDen > 0 ? clockDen : 1;
        sampleRate_ = sampleRate > 0 ? static_cast<std::int64_t>(sampleRate) : 48000;
        ComputeReducedRates(trim, perSample_, perCycle_);
        c0_ = 0;
        f0_ = 0;
    }

    // Retunes the clock from the block's start on as a crystal trimmer turned
    // while running: preserves the physical sub-sample offset `f0_ / perSample_`
    // with nearest-integer rounding and normalizes `(c0_, f0_)` modulo
    // `perCycle_` so `0 <= f0_ < perCycle_` always holds.
    void Trim(std::int64_t trim) noexcept
    {
        std::int64_t nextSample = 1;
        std::int64_t nextCycle = 1;
        ComputeReducedRates(trim, nextSample, nextCycle);
        if (nextSample == perSample_ && nextCycle == perCycle_)
            return;

        const detail::UInt128 oldPs(static_cast<std::uint64_t>(perSample_));
        const detail::UInt128 num = detail::UInt128::Mul64(
            static_cast<std::uint64_t>(f0_), static_cast<std::uint64_t>(nextSample))
            + (oldPs >> 1);
        detail::UInt128 q, rem;
        detail::DivMod128(num, oldPs, q, rem);
        const detail::UInt128 cyc(static_cast<std::uint64_t>(nextCycle));
        std::uint64_t scaledF0 = 0;
        if (q >= cyc)
        {
            detail::UInt128 back, modF0;
            detail::DivMod128(q, cyc, back, modF0);
            c0_ -= static_cast<std::int64_t>(back.lo);
            scaledF0 = modF0.lo;
        }
        else
        {
            scaledF0 = q.lo;
        }
        perSample_ = nextSample;
        perCycle_ = nextCycle;
        f0_ = static_cast<std::int64_t>(scaledF0);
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
    // Overflow-free across all 32-bit frame counts and clock frequencies.
    [[nodiscard]] std::int64_t CycleAt(int frame) const noexcept
    {
        if (frame <= 0)
            return c0_;
        return CycleFromScaledSamples(static_cast<std::int64_t>(frame), 0);
    }

    // The first cycle at or after `position`, measured in 2^-subBits samples
    // from the block's start (bidirectional partner of Position()).
    [[nodiscard]] std::int64_t CycleAtPosition(std::int64_t position, int subBits) const noexcept
    {
        const int bits = math::Clamp(subBits, 0, kMaxSubBits);
        return CycleFromScaledSamples(position, bits);
    }

    // Where `cycle` falls, in 2^-subBits samples from the block's start, rounded
    // down. Exact to the last bit for all `subBits` in `[0, kMaxSubBits]` with
    // zero shift truncation, zero signed-overflow UB on `cycle - c0_`, and zero
    // signed-shift UB.
    [[nodiscard]] std::int64_t Position(std::int64_t cycle, int subBits) const noexcept
    {
        const int bits = math::Clamp(subBits, 0, kMaxSubBits);
        const std::uint64_t ps = static_cast<std::uint64_t>(perSample_);
        const std::uint64_t pc = static_cast<std::uint64_t>(perCycle_);
        const std::uint64_t f0u = static_cast<std::uint64_t>(f0_);

        // Unsigned magnitude difference avoids signed int64_t overflow on far cycles.
        const bool dcNeg = cycle < c0_;
        const std::uint64_t absDc = dcNeg
            ? (static_cast<std::uint64_t>(c0_) - static_cast<std::uint64_t>(cycle))
            : (static_cast<std::uint64_t>(cycle) - static_cast<std::uint64_t>(c0_));
        const detail::UInt128 delta = detail::UInt128::Mul64(absDc, pc);
        const detail::UInt128 f0w(f0u);
        const detail::UInt128 psw(ps);

        std::int64_t qSigned = 0;
        std::uint64_t remU = 0;
        if (!dcNeg)
        {
            detail::UInt128 q, r;
            detail::DivMod128(f0w + delta, psw, q, r);
            qSigned = static_cast<std::int64_t>(q.lo);
            remU = r.lo;
        }
        else if (f0w >= delta)
        {
            detail::UInt128 q, r;
            detail::DivMod128(f0w - delta, psw, q, r);
            qSigned = static_cast<std::int64_t>(q.lo);
            remU = r.lo;
        }
        else
        {
            detail::UInt128 q, r;
            detail::DivMod128(delta - f0w, psw, q, r);
            qSigned = static_cast<std::int64_t>(0ull - q.lo);
            if (!r.IsZero())
            {
                qSigned = static_cast<std::int64_t>(static_cast<std::uint64_t>(qSigned) - 1ull);
                remU = ps - r.lo;
            }
        }
        if (bits == 0)
            return qSigned;
        detail::UInt128 frac, unused;
        detail::DivMod128(detail::UInt128(remU) << bits, psw, frac, unused);
        const std::uint64_t qBits = static_cast<std::uint64_t>(qSigned) << bits;
        return static_cast<std::int64_t>(qBits + frac.lo);
    }

    // Moves the block start `frames` samples forward (no-op if frames <= 0).
    // Preserves `0 <= f0_ < perCycle_` without 64-bit overflow at any block size.
    void Advance(int frames) noexcept
    {
        if (frames <= 0)
            return;
        const std::int64_t next = CycleAt(frames);
        const std::uint64_t dc = static_cast<std::uint64_t>(next) - static_cast<std::uint64_t>(c0_);
        const std::uint64_t fr = static_cast<std::uint64_t>(frames);
        const std::uint64_t ps = static_cast<std::uint64_t>(perSample_);
        const std::uint64_t pc = static_cast<std::uint64_t>(perCycle_);
        const detail::UInt128 lhs = detail::UInt128(static_cast<std::uint64_t>(f0_))
            + detail::UInt128::Mul64(dc, pc);
        const detail::UInt128 rhs = detail::UInt128::Mul64(fr, ps);
        const detail::UInt128 nextF0 = lhs - rhs;
        f0_ = static_cast<std::int64_t>(nextF0.lo);
        c0_ = next;
    }

private:
    void ComputeReducedRates(std::int64_t trim, std::int64_t& outPerSample, std::int64_t& outPerCycle) const noexcept
    {
        const std::int64_t safeTrim = math::Clamp<std::int64_t>(trim, -(kTrimUnit - 1), kTrimUnit);
        const std::uint64_t trimScale = static_cast<std::uint64_t>(kTrimUnit + safeTrim);
        const std::uint64_t trimUnitU = static_cast<std::uint64_t>(kTrimUnit);
        const std::uint64_t numU = static_cast<std::uint64_t>(num_);
        const std::uint64_t denU = static_cast<std::uint64_t>(den_);
        const std::uint64_t srU = static_cast<std::uint64_t>(sampleRate_);
        constexpr std::uint64_t kMaxSigned = 0x7fffffffffffffffull;

        detail::UInt128 ps = detail::UInt128::Mul64(numU, trimScale);
        const detail::UInt128 srDen = detail::UInt128::Mul64(srU, denU);
        // Multiply 128-bit srDen by 64-bit trimUnitU without overflow.
        detail::UInt128 pc = detail::UInt128::Mul64(srDen.lo, trimUnitU);
        if (srDen.hi != 0)
        {
            const detail::UInt128 hiPart = detail::UInt128::Mul64(srDen.hi, trimUnitU);
            pc.hi += hiPart.lo;
        }

        // Preserve full kTrimUnit phase precision whenever both fit in int64_t;
        // if extreme inputs exceed INT64_MAX, GCD-reduce and halve together
        // (approximate only when coprime values still exceed INT64_MAX).
        const detail::UInt128 limit(0, kMaxSigned);
        if (ps > limit || pc > limit)
        {
            const detail::UInt128 g = detail::Gcd128(ps, pc);
            detail::UInt128 rUnused;
            detail::DivMod128(ps, g, ps, rUnused);
            detail::DivMod128(pc, g, pc, rUnused);
            while (ps > limit || pc > limit)
            {
                ps = (ps + detail::UInt128(1)) >> 1;
                pc = (pc + detail::UInt128(1)) >> 1;
            }
        }
        outPerSample = ps.lo > 0 ? static_cast<std::int64_t>(ps.lo) : 1;
        outPerCycle = pc.lo > 0 ? static_cast<std::int64_t>(pc.lo) : 1;
    }

    [[nodiscard]] std::int64_t CycleFromScaledSamples(std::int64_t position, int bits) const noexcept
    {
        if (position == 0)
            return c0_;
        const std::uint64_t ps = static_cast<std::uint64_t>(perSample_);
        const std::uint64_t pc = static_cast<std::uint64_t>(perCycle_);
        const std::uint64_t f0u = static_cast<std::uint64_t>(f0_);

        if (position < 0)
        {
            // Smallest c with f0 + (c - c0) * pc >= ceil(position * ps / 2^bits)
            // = -floor((-position) * ps / 2^bits), i.e., largest k = c0 - c with
            // k * pc <= f0 + floor((-position) * ps / 2^bits).
            const std::uint64_t negPos = 0ull - static_cast<std::uint64_t>(position);
            detail::UInt128 scaled = detail::UInt128::Mul64(negPos, ps);
            if (bits > 0)
                scaled = scaled >> bits;
            const detail::UInt128 sum = scaled + detail::UInt128(f0u);
            detail::UInt128 steps, rem;
            detail::DivMod128(sum, detail::UInt128(pc), steps, rem);
            return static_cast<std::int64_t>(static_cast<std::uint64_t>(c0_) - steps.lo);
        }

        const std::uint64_t posU = static_cast<std::uint64_t>(position);
        detail::UInt128 scaled = detail::UInt128::Mul64(posU, ps);
        if (bits > 0)
        {
            const detail::UInt128 mask = (detail::UInt128(1) << bits) - detail::UInt128(1);
            scaled = (scaled + mask) >> bits;
        }
        const detail::UInt128 f0w(f0u);
        if (scaled <= f0w)
            return c0_;
        const detail::UInt128 target = scaled - f0w;
        // Fast native 64-bit division whenever target + pc - 1 fits in uint64_t.
        if (target.hi == 0 && target.lo <= (0xffffffffffffffffull - pc))
        {
            const std::uint64_t steps = (target.lo + pc - 1ull) / pc;
            return static_cast<std::int64_t>(static_cast<std::uint64_t>(c0_) + steps);
        }
        const detail::UInt128 pcw(pc);
        detail::UInt128 steps, rem;
        detail::DivMod128((target + pcw) - detail::UInt128(1), pcw, steps, rem);
        return static_cast<std::int64_t>(static_cast<std::uint64_t>(c0_) + steps.lo);
    }

    std::int64_t num_ = 1;
    std::int64_t den_ = 1;
    std::int64_t sampleRate_ = 48000;
    std::int64_t perSample_ = 1;
    std::int64_t perCycle_ = 48000;
    std::int64_t c0_ = 0;
    std::int64_t f0_ = 0;
};

// Reloading cycle divider in master cycles (from Reboot Chips/Timer.h):
// `due` is the cycle of its next reload, repeating every `period` cycles.
// Silent channels skip visiting it and catch up in O(1) when heard again,
// resuming in exact hardware phase. Uses unsigned difference arithmetic and
// INT64_MAX saturation so arbitrary 64-bit spans never trigger signed UB or
// wrap `due` negative.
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
    // the first reload at or after `now` (clamped at INT64_MAX if the next
    // reload would exceed INT64_MAX) in O(1).
    constexpr std::int64_t CatchUp(std::int64_t now) noexcept
    {
        if (due >= now || period <= 0)
            return 0;
        const std::uint64_t diff = static_cast<std::uint64_t>(now) - static_cast<std::uint64_t>(due);
        const std::uint64_t p = static_cast<std::uint64_t>(period);
        const std::uint64_t k = (diff - 1ull) / p + 1ull;
        constexpr std::uint64_t kMaxSigned = 0x7fffffffffffffffull;
        const std::uint64_t maxAdvance = kMaxSigned - static_cast<std::uint64_t>(due);
        due = (k > maxAdvance / p)
            ? static_cast<std::int64_t>(kMaxSigned)
            : static_cast<std::int64_t>(static_cast<std::uint64_t>(due) + k * p);
        return k > kMaxSigned ? static_cast<std::int64_t>(kMaxSigned) : static_cast<std::int64_t>(k);
    }
};

[[nodiscard]] constexpr std::int64_t EarliestCycle(std::int64_t a, std::int64_t b) noexcept
{
    return b < a ? b : a;
}

} // namespace protocodus::dsp::timing
