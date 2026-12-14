// ProtocodusDSP.Timing: independent mathematical checks for Gcd64,
// ReduceRational, ApproximateRationalRate, RationalRatioStepper, RationalClock,
// and ClockDivider.

#include "Check.h"

#include "ProtocodusDSP/Timing/RationalClock.h"

#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>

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

    // Negative cycle (cycle < Start()) in Position must not trigger UBSan and stays monotonic.
    const std::int64_t negPos = trimmed.Position(cBefore - 10, 7);
    CHECK(negPos < 0);
    CHECK(trimmed.Position(cBefore - 1, 7) > negPos);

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

    // Non-positive period safety.
    ClockDivider bad { 0, 0 };
    CHECK(bad.CatchUp(100) == 0);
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
