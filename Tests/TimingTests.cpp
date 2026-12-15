// ProtocodusDSP.Timing: independent mathematical checks for Gcd64,
// ReduceRational, ApproximateRationalRate, RationalRatioStepper, RationalClock,
// and ClockDivider.

#include "Check.h"

#include "ProtocodusDSP/Timing/RationalClock.h"

#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <utility>

using namespace protocodus::dsp::timing;

namespace {

void CheckAlignment()
{
    static_assert(alignof(RationalRate) <= 8, "RationalRate alignment > 8");
    static_assert(alignof(RationalRatioStepper) <= 8, "RationalRatioStepper alignment > 8");
    static_assert(alignof(RationalClock) <= 8, "RationalClock alignment > 8");
    static_assert(alignof(ClockDivider) <= 8, "ClockDivider alignment > 8");
}

void CheckGcdAndRationals()
{
    static_assert(Gcd64(0, 0) == 1, "Gcd64(0, 0) must be 1");
    static_assert(Gcd64(48000, 44100) == 300, "Gcd64(48000, 44100)");
    static_assert(Gcd64(-48000, 44100) == 300, "Gcd64 negative lhs");
    static_assert(Gcd64(17, 31) == 1, "Gcd64 coprime");
    static_assert(Gcd64(0, 96000) == 96000, "Gcd64 zero lhs");
    static_assert(EarliestCycle(100, 50) == 50 && EarliestCycle(10, 20) == 10, "EarliestCycle");

    // INT64_MIN overflow safety under UBSan.
    const std::int64_t min64 = std::numeric_limits<std::int64_t>::min();
    CHECK(Gcd64(min64, 16) == 16);
    CHECK(Gcd64(min64, 0) > 0);
    CHECK(Gcd64(min64, min64) > 0);

    constexpr RationalRate r1 = ReduceRational(500000 * 3, 21 * 3);
    static_assert(r1.num == 500000 && r1.den == 21, "ReduceRational exact");
    constexpr RationalRate rNeg = ReduceRational(12, -18);
    static_assert(rNeg.num == -2 && rNeg.den == 3, "ReduceRational sign normalization");
    constexpr RationalRate rZero = ReduceRational(0, 42);
    static_assert(rZero.num == 0 && rZero.den == 1, "ReduceRational zero");

    // ApproximateRationalRate recovers exact hardware clock divisions.
    const RationalRate emt = ApproximateRationalRate(4000000.0 / 168.0);
    CHECK(emt.num == 500000 && emt.den == 21);

    const RationalRate ntsc = ApproximateRationalRate(19687500.0 / 11.0);
    CHECK(ntsc.num == 19687500 && ntsc.den == 11);

    const RationalRate exactInt = ApproximateRationalRate(48000.0);
    CHECK(exactInt.num == 48000 && exactInt.den == 1);

    // Non-finite / non-positive sanitization.
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const RationalRate rNan = ApproximateRationalRate(nan);
    const RationalRate rInf = ApproximateRationalRate(inf);
    const RationalRate rBad = ApproximateRationalRate(-44100.0);
    CHECK(rNan.num == 1 && rNan.den == 1);
    CHECK(rInf.num == 1 && rInf.den == 1);
    CHECK(rBad.num == 1 && rBad.den == 1);
}

void CheckRationalRatioStepper()
{
    // Host 48000 Hz vs machine 500000 / 21 Hz (Remit EMT-250 rate).
    RationalRatioStepper stepper;
    stepper.Prepare(48000, 1, 500000, 21);
    // Exact reduced ratio: 48000 / (500000/21) = 48000*21 / 500000 = 252 / 125.
    CHECK(stepper.TakeModulus() == 125);
    CHECK(stepper.SinceModulus() == 252);

    // Over 252 * 1000 = 252000 host samples, machine must step EXACTLY 125 * 1000 = 125000 times
    // with zero residual drift!
    constexpr std::int64_t kHostSamples = 252000;
    std::int64_t machineTicks = 0;
    std::int64_t lastWhole = -1;
    for (std::int64_t h = 0; h < kHostSamples; ++h)
    {
        stepper.AdvanceHost();
        CHECK(stepper.HostPhase() >= 0.0 && stepper.HostPhase() < 1.0);
        while (stepper.CanStepMachine(0))
        {
            std::int64_t w = 0;
            double frac = 0.0;
            stepper.StepMachine(w, frac);
            CHECK(w >= lastWhole);
            CHECK(frac >= 0.0 && frac < 1.0);
            lastWhole = w;
            ++machineTicks;
        }
    }
    CHECK(stepper.HostCount() == kHostSamples);
    CHECK(machineTicks == 125000);
    CHECK(stepper.TakeWhole() == kHostSamples);
    CHECK(stepper.TakeRemainder() == 0);
    CHECK(stepper.SinceRemainder() == 0);

    // PrepareFromDouble recovers exact same ratio.
    RationalRatioStepper fromDbl;
    fromDbl.PrepareFromDouble(48000.0, 4000000.0 / 168.0);
    CHECK(fromDbl.TakeModulus() == 125 && fromDbl.SinceModulus() == 252);

    // Reset is exact.
    stepper.Reset();
    CHECK(stepper.HostCount() == 0 && stepper.TakeWhole() == 0 && stepper.TakeRemainder() == 0);
    CHECK(!stepper.CanStepMachine(0));

    // Regression W3: huge coprime int64 rates must not overflow signed int64 cross-products.
    {
        RationalRatioStepper huge;
        huge.Prepare(4000000000LL, 1LL, 1LL, 4000000001LL);
        CHECK(huge.TakeModulus() > 0 && huge.SinceModulus() > 0);
        huge.AdvanceHost();
        CHECK(huge.HostPhase() >= 0.0 && huge.HostPhase() < 1.0);

        const std::int64_t max64 = std::numeric_limits<std::int64_t>::max();
        huge.Prepare(max64, 1LL, 1LL, max64 - 1LL);
        CHECK(huge.TakeModulus() > 0 && huge.SinceModulus() > 0);
        for (int i = 0; i < 8; ++i)
            huge.AdvanceHost();
        CHECK(huge.HostPhase() >= 0.0 && huge.HostPhase() < 1.0);

        const RationalRate hugeApprox = ApproximateRationalRate(1.0e25);
        CHECK(hugeApprox.num > 0 && hugeApprox.den >= 1);
    }
}

void CheckRationalClock()
{
    // Exact zero-drift verification against 128-bit integer reference across
    // NTSC 2A03 (19687500 / 11 Hz) and PAL (53203425 / 32 Hz) at 44.1..192 kHz.
    struct ClockCase
    {
        std::int64_t num;
        std::int64_t den;
        int sampleRate;
        std::int64_t trim;
    };
    const ClockCase cases[] = {
        { 19687500LL, 11LL, 44100, 0 },
        { 19687500LL, 11LL, 48000, 12345 },   // +123.45 ppm
        { 53203425LL, 32LL, 96000, -50000 },  // -500 ppm
        { 3579545LL,  1LL,  192000, 3000000 } // +3% fast crystal
    };

    for (const ClockCase& c : cases)
    {
        RationalClock clk;
        clk.Set(c.num, c.den, c.sampleRate, c.trim);
        CHECK(clk.Start() == 0);
        CHECK(clk.CycleAt(0) == 0);

        const int blockSizes[] = { 1, 17, 64, 128, 256, 37 };
        std::int64_t totalFrames = 0;
        for (int b = 0; b < 600; ++b)
        {
            const int frames = blockSizes[b % 6];
            const std::int64_t startCycle = clk.Start();
            const std::int64_t endCycle = clk.CycleAt(frames);
            CHECK(endCycle >= startCycle);

            // Check bidirectional Position <-> CycleAtPosition on cycles inside the block.
            for (int subBits : { 0, 4, 7, 12 })
            {
                const std::int64_t posStart = clk.Position(startCycle, subBits);
                CHECK(posStart >= 0);
                CHECK(clk.CycleAtPosition(posStart, subBits) <= startCycle);

                const std::int64_t midCycle = startCycle + (endCycle - startCycle) / 2;
                const std::int64_t posMid = clk.Position(midCycle, subBits);
                const std::int64_t back = clk.CycleAtPosition(posMid, subBits);
                // Because Position rounds down by at most 1 sub-tick, CycleAtPosition(posMid) <= midCycle
                // and CycleAtPosition(posMid + 1) >= midCycle.
                CHECK(back <= midCycle);
                CHECK(clk.CycleAtPosition(posMid + 1, subBits) >= midCycle);
            }

            clk.Advance(frames);
            totalFrames += frames;
            CHECK(clk.Start() == endCycle);
        }

        // Compare accumulated cycle against exact 128-bit closed-form formula:
        // ceil(totalFrames * num * (T + trim) / (sampleRate * den * T)).
        const __int128 num128 = static_cast<__int128>(totalFrames) * static_cast<__int128>(c.num)
            * static_cast<__int128>(RationalClock::kTrimUnit + c.trim);
        const __int128 den128 = static_cast<__int128>(c.sampleRate) * static_cast<__int128>(c.den)
            * static_cast<__int128>(RationalClock::kTrimUnit);
        const std::int64_t expectedCycle = static_cast<std::int64_t>((num128 + den128 - 1) / den128);
        CHECK(clk.Start() == expectedCycle);
    }

    // Live Trim preserves block start cycle and sub-sample offset proportionality.
    RationalClock trimmed;
    trimmed.Set(19687500LL, 11LL, 48000, 0);
    trimmed.Advance(37);
    const std::int64_t cBefore = trimmed.Start();
    const double fracBefore = static_cast<double>(trimmed.PhaseOffset()) / static_cast<double>(trimmed.PerSample());
    trimmed.Trim(250000); // +2500 ppm
    CHECK(trimmed.Start() == cBefore);
    const double fracAfter = static_cast<double>(trimmed.PhaseOffset()) / static_cast<double>(trimmed.PerSample());
    CHECK(std::fabs(fracAfter - fracBefore) < 1.0e-9);

    // Negative cycle (cycle < Start()) in Position must not trigger UBSan and stays monotonic,
    // and CycleAtPosition(pos, subBits) round-trips cleanly for pos <= 0.
    const std::int64_t negPos = trimmed.Position(cBefore - 10, 7);
    CHECK(negPos < 0);
    CHECK(trimmed.Position(cBefore - 1, 7) > negPos);
    for (int sb : { 0, 4, 7, 12 })
    {
        for (std::int64_t delta : { 1LL, 2LL, 10LL, 137LL, 4096LL })
        {
            const std::int64_t c = cBefore - delta;
            const std::int64_t p = trimmed.Position(c, sb);
            CHECK(p < 0);
            CHECK(trimmed.CycleAtPosition(p, sb) <= c);
            CHECK(trimmed.CycleAtPosition(p + 1, sb) >= c);
        }
        CHECK(trimmed.CycleAtPosition(0, sb) == trimmed.Start());
    }
    // Extreme negative position (INT64_MIN) must not trigger signed overflow UB.
    {
        RationalClock negEdge;
        negEdge.Set(1000LL, 1LL, 48000, 0);
        const std::int64_t min64 = std::numeric_limits<std::int64_t>::min();
        (void)negEdge.CycleAtPosition(min64, 16);
    }

    // Regression B5: Standard DAW buffer sizes (1024..4096) on PAL NES, NTSC 2A03 (max trim),
    // and 100 MHz clock must never overflow int64_t in CycleAt, CycleAtPosition, or Advance.
    {
        struct DawCase { std::int64_t num; std::int64_t den; int sr; std::int64_t trim; int block; };
        const DawCase dawCases[] = {
            { 53203425LL, 32LL, 48000, 0, 2048 },
            { 53203425LL, 32LL, 48000, 1234567, 4096 },
            { 19687500LL, 11LL, 48000, RationalClock::kTrimUnit, 4096 },
            { 100000000LL, 1LL, 44100, 77777, 2048 }
        };
        for (const DawCase& dc : dawCases)
        {
            RationalClock clk;
            clk.Set(dc.num, dc.den, dc.sr, dc.trim);
            std::int64_t totalFrames = 0;
            for (int iter = 0; iter < 5; ++iter)
            {
                const std::int64_t endC = clk.CycleAt(dc.block);
                CHECK(endC > clk.Start());
                CHECK(clk.CycleAtPosition(static_cast<std::int64_t>(dc.block) << 16, 16) == endC);
                clk.Advance(dc.block);
                totalFrames += dc.block;
                CHECK(clk.PhaseOffset() >= 0 && clk.PhaseOffset() < clk.PerCycle());
            }
            const __int128 num128 = static_cast<__int128>(totalFrames) * static_cast<__int128>(dc.num)
                * static_cast<__int128>(RationalClock::kTrimUnit + dc.trim);
            const __int128 den128 = static_cast<__int128>(dc.sr) * static_cast<__int128>(dc.den)
                * static_cast<__int128>(RationalClock::kTrimUnit);
            const std::int64_t expected = static_cast<std::int64_t>((num128 + den128 - 1) / den128);
            CHECK(clk.Start() == expected);
        }
    }

    // Regression B6: Position(cycle, subBits) exact up to kMaxSubBits = 30 against __int128.
    {
        for (const auto& cfg : std::initializer_list<std::pair<std::int64_t, std::int64_t>>{
                 { 19687500LL, 11LL }, { 53203425LL, 32LL } })
        {
            RationalClock clk;
            clk.Set(cfg.first, cfg.second, 48000, 1234567); // prime-ish trim keeps full 64-bit width
            clk.Advance(37);
            const std::int64_t targetCycle = clk.Start() + 17;
            for (int sb : { 24, 28, 30 })
            {
                const std::int64_t pos = clk.Position(targetCycle, sb);
                const __int128 units = static_cast<__int128>(clk.PhaseOffset())
                    + static_cast<__int128>(targetCycle - clk.Start()) * static_cast<__int128>(clk.PerCycle());
                const __int128 ps = static_cast<__int128>(clk.PerSample());
                const __int128 q = units / ps;
                const __int128 r = units % ps;
                const __int128 expectedPos = (q << sb) + ((r << sb) / ps);
                CHECK(pos == static_cast<std::int64_t>(expectedPos));
                CHECK(clk.CycleAtPosition(pos, sb) <= targetCycle);
                CHECK(clk.CycleAtPosition(pos + 1, sb) >= targetCycle);
            }
        }
    }

    // Regression S8: Upward Trim() on slow clock preserves 0 <= f0_ < perCycle_ invariant.
    {
        RationalClock slow;
        slow.Set(1000LL, 1LL, 48000, 0);
        slow.Advance(1);
        CHECK(slow.PhaseOffset() >= 0 && slow.PhaseOffset() < slow.PerCycle());
        slow.Trim(50000000); // +50%: 1500 Hz -> 32 samples/cycle; 47 samples wraps to 15 samples
        CHECK(slow.PhaseOffset() >= 0 && slow.PhaseOffset() < slow.PerCycle());
        CHECK(slow.Position(slow.Start(), 0) == 15);
        CHECK(slow.Position(slow.Start() - 1, 0) < 0);
    }

    // Regression: far cycle distance (cycle - c0_ > INT64_MAX) must not trigger signed overflow UB.
    {
        RationalClock farClk;
        farClk.Set(1000LL, 1LL, 48000, 0);
        farClk.Restart(-1000);
        const std::int64_t posFar = farClk.Position(std::numeric_limits<std::int64_t>::max(), 0);
        CHECK(posFar != 0);
        farClk.Restart(1000);
        const std::int64_t posNegFar = farClk.Position(std::numeric_limits<std::int64_t>::min(), 0);
        CHECK(posNegFar != 0);
    }

    // Restart, Reset, and invalid argument clamping.
    trimmed.Restart(123456);
    CHECK(trimmed.Start() == 123456 && trimmed.PhaseOffset() == 0);
    trimmed.Advance(-5);
    CHECK(trimmed.Start() == 123456);
    trimmed.Reset();
    CHECK(trimmed.Start() == 0 && trimmed.PhaseOffset() == 0);
    trimmed.Set(0, -1, 0, -RationalClock::kTrimUnit * 2);
    CHECK(trimmed.PerSample() > 0 && trimmed.PerCycle() > 0);
}

void CheckClockDivider()
{
    ClockDivider d;
    d.Reset(10, 7);

    // Compare O(1) CatchUp against brute-force reload stepping across many timestamps.
    ClockDivider ref = d;
    const std::int64_t targets[] = { 0, 10, 11, 17, 18, 100, 100, 101, 10000 };
    for (std::int64_t now : targets)
    {
        std::int64_t bruteCount = 0;
        while (ref.due < now)
        {
            ref.due += ref.period;
            ++bruteCount;
        }
        const std::int64_t fastCount = d.CatchUp(now);
        CHECK(fastCount == bruteCount);
        CHECK(d.due == ref.due);
        CHECK(d.due >= now);
    }

    // Large 64-bit jump in O(1).
    d.Reset(5, 13);
    const std::int64_t bigNow = 1000000000000LL;
    const std::int64_t k = d.CatchUp(bigNow);
    CHECK(k == (bigNow - 5 - 1) / 13 + 1);
    CHECK(d.due == 5 + k * 13);
    CHECK(d.due >= bigNow && d.due - 13 < bigNow);

    // Regression S9: Extreme span (now - due > INT64_MAX) and near-INT64_MAX saturation
    // must not trigger signed overflow UB or wrap `due` negative.
    {
        ClockDivider extreme;
        extreme.Reset(std::numeric_limits<std::int64_t>::min() + 10, 1000000000LL);
        const std::int64_t reloads = extreme.CatchUp(100);
        CHECK(reloads > 0);
        CHECK(extreme.due >= 100 && extreme.due - 1000000000LL < 100);

        ClockDivider nearMax;
        nearMax.Reset(0, 100);
        const std::int64_t max64 = std::numeric_limits<std::int64_t>::max();
        const std::int64_t kMax = nearMax.CatchUp(max64);
        CHECK(kMax > 0 && nearMax.due == max64);
    }

    // Non-positive period safety.
    ClockDivider bad { 0, 0 };
    CHECK(bad.CatchUp(100) == 0);

    // RationalRatioStepper::CanStepMachine signed int64 overflow guard at INT64_MAX / INT64_MIN.
    {
        RationalRatioStepper stepper;
        stepper.Prepare(48000, 1, 44100, 1);
        for (int n = 0; n < 8; ++n)
            stepper.AdvanceHost();
        std::int64_t whole = 0;
        double frac = 0.0;
        stepper.StepMachine(whole, frac);
        CHECK(stepper.TakeWhole() > 0);
        CHECK(!stepper.CanStepMachine(std::numeric_limits<std::int64_t>::max()));
        CHECK(!stepper.CanStepMachine(std::numeric_limits<std::int64_t>::max() - stepper.TakeWhole() + 1));
        CHECK(stepper.CanStepMachine(std::numeric_limits<std::int64_t>::min()));
    }
}

} // namespace

int main()
{
    CheckAlignment();
    CheckGcdAndRationals();
    CheckRationalRatioStepper();
    CheckRationalClock();
    CheckClockDivider();
    return protocodus::dsp::testing::Finish("ProtocodusDSP.Timing");
}
