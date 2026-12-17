// The Rack portfolio output-stage contract, originally Tests/portfolio/ToyOutputStage.cpp.
#include "Check.h"
#include "ProtocodusDSP/Dynamics/AnalogLimiter.h"
#include "ProtocodusDSP/Dynamics/Compressor.h"
#include "ProtocodusDSP/Dynamics/Loudness.h"
#include "ProtocodusDSP/Dynamics/OutputStage.h"
#include "ProtocodusDSP/Dynamics/SlidingMinimum.h"
#include "ProtocodusDSP/Dynamics/StereoPeakGuard.h"
#include "ProtocodusDSP/Dynamics/VuMeter.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

namespace {
using Stage = protocodus::OutputStage<2>;
using Frames = std::vector<std::array<float, 2>>;
constexpr double kPi = 3.14159265358979323846;
static_assert(alignof(Stage) <= 8, "Rack heap alignment");
static_assert(std::is_same_v<Stage, protocodus::dsp::dynamics::OutputStage<2>>);
static_assert(std::is_same_v<protocodus::CompressorSettings, protocodus::dsp::dynamics::CompressorSettings>);
static_assert(std::is_same_v<protocodus::LimiterSettings, protocodus::dsp::dynamics::LimiterSettings>);
static_assert(&protocodus::kVuGuard == &protocodus::dsp::dynamics::kVuGuard);
static_assert(&protocodus::kTruePeakLimiter == &protocodus::dsp::dynamics::kTruePeakLimiter);

void Expect(bool value, const char* what, double rate) {
    if (!value) {
        std::fprintf(stderr, "%s at %.0f Hz\n", what, rate);
        CHECK(value);
    }
}

Frames Tone(double rate, double seconds, double amplitude) {
    Frames frames(static_cast<std::size_t>(seconds * rate));
    for (std::size_t i = 0; i < frames.size(); ++i) {
        const auto value = static_cast<float>(amplitude * std::sin(2.0 * kPi * 220.0 * static_cast<double>(i) / rate));
        frames[i] = { value, -value };
    }
    return frames;
}

Frames Run(Stage& stage, Frames frames) {
    for (auto& frame : frames)
        stage.Process(frame);
    return frames;
}

// Bit-exact equality of output frames [from, to) with the input DelaySamples() earlier.
bool Exact(const Frames& in, const Frames& out, int delay, std::size_t from, std::size_t to) {
    for (std::size_t i = std::max(from, static_cast<std::size_t>(delay)); i < to; ++i)
        if (out[i] != in[i - static_cast<std::size_t>(delay)])
            return false;
    return true;
}
// Exact inward ceiling enforcement: post-limit sample peaks never exceed
// ceiling (even by 1 ULP).
void CheckExactCeiling() {
    Stage stage;
    stage.Prepare(48000.0);
    std::array<float, 2> frame {1.4375f, -0.71875f};
    stage.Process(frame);
    for (int i = 0; i < stage.DelaySamples(); ++i) {
        frame = {};
        stage.Process(frame);
    }
    const float lower = std::nextafter(Stage::kCeiling, 0.0f);
    CHECK(frame[0] >= lower && frame[0] <= Stage::kCeiling);
    CHECK(frame[1] >= -0.5f * Stage::kCeiling && frame[1] <= -0.5f * lower);
}

// A NaN in one channel must not hide a finite over in another of its group.
// Max(a, b) is a > b ? a : b, so a NaN once replaced the group's peak in the
// scan and the over in channel 0 went through. Channel 0 must come out bit for
// bit as it does with channel 1's NaNs replaced by 0 (channel 1 is too quiet
// ever to set the gain), and under the ceiling.
void CheckNanHidesNoOver() {
    const double rate = 48000.0;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    Frames withNan = Tone(rate, 0.3, 0.5), withZero;
    for (std::size_t i = 0; i < withNan.size(); ++i) {
        const float v = withNan[i][0];
        withNan[i] = { (i > 4800 && i < 9600) ? 3.0f * v : v, 0.1f * v };
        if (i % 7 == 3)
            withNan[i][1] = nan;
    }
    withZero = withNan;
    for (auto& frame : withZero)
        if (frame[1] != frame[1])
            frame[1] = 0.0f;
    for (const bool truePeak : { false, true }) {
        Stage a, b;
        a.Prepare(rate, {}, truePeak ? protocodus::kTruePeakLimiter : protocodus::LimiterSettings {});
        b.Prepare(rate, {}, truePeak ? protocodus::kTruePeakLimiter : protocodus::LimiterSettings {});
        const Frames outA = Run(a, withNan), outB = Run(b, withZero);
        bool same = true, under = true;
        for (std::size_t i = 0; i < outA.size(); ++i) {
            same = same && std::memcmp(&outA[i][0], &outB[i][0], sizeof(float)) == 0;
            under = under && std::abs(outA[i][0]) <= Stage::kCeiling;
        }
        Expect(same && under, truePeak ? "true-peak: a NaN hides no over" : "sample-peak: a NaN hides no over", rate);
    }
}

void CheckCustomCeilingAndMultiBus() {
    namespace dyn = protocodus::dsp::dynamics;
    // 1. Custom ceiling (-0.5 dBFS)
    const float customCeiling = static_cast<float>(std::pow(10.0, -0.5 / 20.0));
    dyn::OutputStage<2> customStage;
    dyn::LimiterSettings lim;
    lim.ceiling = customCeiling;
    customStage.Prepare(48000.0, {}, lim);
    CHECK(customStage.Ceiling() == customCeiling);
    Frames hot = Tone(48000.0, 0.2, 1.5);
    for (auto& f : hot)
        customStage.Process(f);
    float peak = 0.0f;
    for (const auto& f : hot)
        for (float s : f)
            peak = std::max(peak, std::abs(s));
    CHECK(peak <= customCeiling && peak >= customCeiling * 0.98f);

    // 2. Multi-bus independent link groups + ResetGroup / ResetChannel
    dyn::OutputStage<4> multi;
    const std::array<std::uint64_t, 2> masks { 0b0011ull, 0b1100ull };
    multi.Prepare(48000.0, {}, {}, masks);
    CHECK(multi.GroupCount() == 2);
    const float bus1Ceil = 0.5f;
    multi.SetGroupCeiling(1, bus1Ceil);

    const int delay = multi.DelaySamples();
    std::vector<std::array<float, 4>> out(static_cast<std::size_t>(delay + 64));
    for (std::size_t i = 0; i < out.size(); ++i) {
        // Bus 0 (ch 0,1) receives an overload spike at frame 0; bus 1 (ch 2,3) receives quiet 0.25f.
        std::array<float, 4> f {
            i == 0 ? 2.0f : 0.25f,
            0.25f,
            0.25f,
            -0.25f
        };
        multi.Process(f);
        out[i] = f;
    }
    const std::size_t d = static_cast<std::size_t>(delay);
    CHECK(std::abs(out[d][0]) <= dyn::OutputStage<4>::kCeiling);
    CHECK(out[d][1] < 0.25f); // ch 1 linked with ch 0
    CHECK(out[d][2] == 0.25f && out[d][3] == -0.25f); // bus 1 unaffected, bit-exact

    // ResetChannel clears only that channel's audio delay while preserving group gain;
    // ResetGroup resets only that group's gain state and channels.
    multi.Reset();
    std::array<float, 4> spike { 2.0f, 0.4f, 1.5f, -0.3f };
    multi.Process(spike);
    multi.ResetChannel(0);
    for (int i = 0; i < delay; ++i) {
        std::array<float, 4> zero {};
        multi.Process(zero);
        if (i == delay - 1) {
            CHECK(zero[0] == 0.0f); // ch 0 cleared
            CHECK(zero[1] > 0.0f && zero[1] < 0.4f); // ch 1 retained audio AND group 0 reduction
            CHECK(zero[2] <= bus1Ceil && zero[2] > 0.0f); // bus 1 limited to custom bus1Ceil
        }
    }

    // Now overload both groups, ResetGroup(0), and verify bus 1 stays limited while bus 0 is clean.
    multi.Reset();
    std::array<float, 4> bothHot { 2.0f, 2.0f, 1.5f, 1.5f };
    multi.Process(bothHot);
    multi.ResetGroup(0);
    std::array<float, 4> quietBoth { 0.2f, 0.2f, 0.2f, 0.2f };
    for (int i = 0; i <= delay; ++i) {
        auto step = quietBoth;
        multi.Process(step);
        if (i == delay - 1) {
            CHECK(step[0] == 0.0f && step[1] == 0.0f); // group 0 delayed buffer cleared
            CHECK(step[2] <= bus1Ceil && step[2] > 0.0f); // group 1 still active on prior spike
        }
        if (i == delay) {
            CHECK(step[0] == 0.2f && step[1] == 0.2f); // group 0 passthrough at unity gain
        }
    }
}
} // namespace

namespace {
using namespace protocodus::dsp::dynamics;

template <std::size_t capacity>
void CheckMinimum() {
    SlidingMinimum<double, capacity> minimum;
    std::array<double, capacity> history{};
    for (std::size_t window = 1; window <= capacity; ++window) {
        minimum.Reset();
        history.fill(1.0);
        const auto start = std::numeric_limits<std::uint64_t>::max() - capacity;
        for (std::size_t i = 0; i < 7 * capacity; ++i) {
            // Increasing, decreasing and repeated values force expiry, back
            // removal and ties, including across the frame counter wrap.
            const auto position = i % (3 * capacity);
            const double value = position < capacity ? double(position) / capacity :
                position < 2 * capacity ? double(2 * capacity - position) / capacity : 0.5;
            history[i % window] = value;
            CHECK(minimum.Push(value, start + i, window) ==
                  *std::min_element(history.begin(), history.begin() + window));
        }
    }
}

template <std::size_t capacity>
void CheckMaximum() {
    SlidingMaximum<double, capacity> maximum;
    std::array<double, capacity> history{};
    for (std::size_t window = 1; window <= capacity; ++window) {
        maximum.Reset();
        history.fill(0.0);
        const auto start = std::numeric_limits<std::uint64_t>::max() - capacity;
        for (std::size_t i = 0; i < 7 * capacity; ++i) {
            const auto position = i % (3 * capacity);
            const double value = position < capacity ? double(position) / capacity :
                position < 2 * capacity ? double(2 * capacity - position) / capacity : 0.5;
            history[i % window] = value;
            CHECK(maximum.Push(value, start + i, window) ==
                  *std::max_element(history.begin(), history.begin() + window));
        }
    }
}

void CheckCustomComparatorAndState() {
    SlidingExtrema<int, 8, std::greater<int>> customMax;
    static_assert(alignof(decltype(customMax)) <= 8, "Rack heap alignment");
    CHECK(customMax.Empty());
    CHECK(customMax.Count() == 0);
    CHECK(customMax.Push(3, 0, 3) == 3);
    CHECK(customMax.Push(7, 1, 3) == 7);
    CHECK(customMax.Push(5, 2, 3) == 7);
    CHECK(customMax.Current() == 7);
    CHECK(customMax.Count() == 2);
    CHECK(customMax.Push(2, 3, 3) == 7); // frame 0 (3) expired; frame 1 (7) still valid
    CHECK(customMax.Push(4, 4, 3) == 5); // frame 1 (7) expired; frame 2 (5) now front
    customMax.Reset();
    CHECK(customMax.Empty());
    CHECK(customMax.Count() == 0);
}

void CheckVariableWidthWindows() {
    // 1. Growing & shrinking variable-width windows matching brute-force max/min.
    constexpr int kCount = 128;
    std::array<double, kCount> data{};
    for (int i = 0; i < kCount; ++i)
        data[static_cast<std::size_t>(i)] =
            std::sin(0.37 * static_cast<double>(i)) + 0.5 * std::cos(1.13 * static_cast<double>(i));

    SlidingMaximum<double, 64> varMax;
    SlidingMinimum<double, 64> varMin;
    static_assert(alignof(decltype(varMax)) <= 8, "Rack heap alignment");
    static_assert(alignof(decltype(varMin)) <= 8, "Rack heap alignment");
    CHECK(varMax.Empty() && varMax.CurrentIndex() == 0);
    CHECK(varMin.Empty() && varMin.CurrentIndex() == 0);

    // Half-width grows slowly with k (like MorphEngine's upper-band envelope),
    // then shrinks back toward the end so both lo and hi step irregularly.
    int curRight = -1;
    for (int k = 0; k < kCount; ++k) {
        const int half = k < 96 ? (2 + static_cast<int>(0.08f * static_cast<float>(k)))
                                : std::max(0, 9 - (k - 96) / 3);
        const int lo = std::max(0, k - half);
        const int hi = std::min(kCount - 1, k + half);
        while (curRight < hi) {
            ++curRight;
            const double v = data[static_cast<std::size_t>(curRight)];
            varMax.PushAt(curRight, v);
            varMin.PushAt(curRight, v);
        }
        varMax.ExpireBefore(lo);
        varMin.ExpireBefore(lo);
        CHECK(!varMax.Empty() && !varMin.Empty());
        const double bruteMax = *std::max_element(data.begin() + lo, data.begin() + hi + 1);
        const double bruteMin = *std::min_element(data.begin() + lo, data.begin() + hi + 1);
        CHECK(varMax.Current() == bruteMax);
        CHECK(varMin.Current() == bruteMin);
        CHECK(varMax.CurrentIndex() >= lo && varMax.CurrentIndex() <= hi);
        CHECK(data[static_cast<std::size_t>(varMax.CurrentIndex())] == bruteMax);
        CHECK(varMin.CurrentIndex() >= lo && varMin.CurrentIndex() <= hi);
        CHECK(data[static_cast<std::size_t>(varMin.CurrentIndex())] == bruteMin);
    }

    // 2. Expiring past all pushed indices empties cleanly, then resumes; NaN does not displace front index.
    varMax.ExpireBefore(kCount);
    varMin.ExpireBefore(kCount);
    CHECK(varMax.Empty() && varMax.Count() == 0 && varMax.CurrentIndex() == 0);
    CHECK(varMin.Empty() && varMin.Count() == 0 && varMin.CurrentIndex() == 0);
    CHECK(varMax.PushAt(kCount, 3.25) == 3.25 && varMax.CurrentIndex() == kCount);
    CHECK(varMin.PushAt(kCount, 3.25) == 3.25 && varMin.CurrentIndex() == kCount);
    CHECK(varMax.PushAt(kCount + 1, std::numeric_limits<double>::quiet_NaN()) == 3.25);
    CHECK(varMax.CurrentIndex() == kCount);
    varMax.Reset();
    CHECK(varMax.Empty() && varMax.CurrentIndex() == 0);

    // 3. Negative indices and ties: newer equal value survives expiry of older tie.
    SlidingMaximum<int, 8> negMax;
    CHECK(negMax.PushAt(-4, 10) == 10 && negMax.CurrentIndex() == -4);
    CHECK(negMax.PushAt(-2, 10) == 10 && negMax.CurrentIndex() == -2);
    CHECK(negMax.PushAt(-1, 5) == 10 && negMax.CurrentIndex() == -2);
    negMax.ExpireBefore(-3); // drops -4; -2 (value 10) remains
    CHECK(!negMax.Empty() && negMax.Current() == 10 && negMax.CurrentIndex() == -2 && negMax.Count() == 2);
    negMax.ExpireBefore(-1); // drops -2; -1 (value 5) becomes front
    CHECK(!negMax.Empty() && negMax.Current() == 5 && negMax.CurrentIndex() == -1 && negMax.Count() == 1);

    // 4. Signed 64-bit indices well beyond INT_MAX (e.g., > 24h at 192 kHz) work without overflow.
    SlidingMaximum<int, 8> longMax;
    const std::int64_t base = 10000000000LL;
    CHECK(longMax.PushAt(base + 0, 42) == 42 && longMax.CurrentIndex() == base + 0);
    CHECK(longMax.PushAt(base + 3, 19) == 42 && longMax.CurrentIndex() == base + 0);
    longMax.ExpireBefore(base + 1);
    CHECK(!longMax.Empty() && longMax.Current() == 19 && longMax.CurrentIndex() == base + 3 && longMax.Count() == 1);
}

template <PeakRecovery recovery>
void CheckStereoGuard(double release) {
    StereoPeakGuard<recovery> guard;
    CHECK(guard.GainFor(0.1, -0.5, 1.0, release) == 1.0);
    CHECK(guard.GainFor(0.0, -4.0, 1.0, release) == 0.25);
    for (int i = 1; i <= 5; ++i)
        CHECK(guard.GainFor(0.0, 0.0, 1.0, release) == 1.0 - 0.75 * std::pow(0.75, i));
    CHECK(guard.MinimumGain() == 0.25 && guard.LimitedFrames() == 6);
    guard.ResetGain();
    CHECK(guard.GainFor(-0.2, 0.0, 1.0, release) == 1.0);
    CHECK(guard.MinimumGain() == 0.25 && guard.LimitedFrames() == 6);
    guard.Reset();
    CHECK(guard.MinimumGain() == 1.0 && guard.LimitedFrames() == 0);
}
} // namespace

int main() {
    CheckMinimum<7>();
    CheckMinimum<16>();
    CheckMaximum<7>();
    CheckMaximum<16>();
    CheckCustomComparatorAndState();
    CheckVariableWidthWindows();
    CheckStereoGuard<PeakRecovery::Decay>(0.75);
    CheckStereoGuard<PeakRecovery::Increment>(0.25);
    CheckExactCeiling();
    CheckNanHidesNoOver();
    CheckCustomCeilingAndMultiBus();
    for (const double rate : { 44100.0, 48000.0, 88200.0, 96000.0, 176400.0, 192000.0 }) {
        const int delay = Stage::DelayFor(rate);
        Expect(delay % 4 == 0 && delay <= 0.002 * rate && delay > 0.002 * rate - 4.0,
               "2 ms look-ahead, a multiple of 4 samples", rate);
        Expect(Stage::DelayFor(2.0 * rate) == 2 * delay && Stage::DelayFor(4.0 * rate) == 4 * delay,
               "the same host samples of look-ahead at 2x and 4x", rate);

        // A quiet tone, 50 ms of a tone 12 dB over the ceiling with an
        // impulse in it, then the quiet tone again.
        Frames input = Tone(rate, 2.0, 0.5);
        const auto hotStart = static_cast<std::size_t>(0.2 * rate), hotEnd = static_cast<std::size_t>(0.25 * rate);
        for (std::size_t i = hotStart; i < hotEnd; ++i)
            input[i] = { input[i][0] * 6.8f, input[i][1] * 6.8f };
        input[static_cast<std::size_t>(0.22 * rate)][0] += 3.0f;
        Stage stage;
        stage.Prepare(rate);
        const Frames output = Run(stage, input);
        bool underCeiling = true;
        for (const auto& frame : output)
            for (const float sample : frame)
                underCeiling = underCeiling && std::abs(sample) <= Stage::kCeiling;
        Expect(underCeiling, "post-limit peak strictly <= ceiling", rate);
        Expect(Exact(input, output, delay, 0, hotStart), "bit-exact passthrough before the peak", rate);
        Expect(Exact(input, output, delay, static_cast<std::size_t>(1.5 * rate), output.size()),
               "bit-exact passthrough 1.25 s after it", rate);

        // Quiet playing, -25 dBFS of mean square (-13 VU), under the guard's
        // knee, passes it untouched. With equal attack and release, so that
        // the envelope is the tone's mean square, a tone 10 dB over the
        // threshold comes out 9 dB lower.
        stage.Prepare(rate, protocodus::kVuGuard);
        const Frames quiet = Tone(rate, 1.0, std::sqrt(2.0 * std::pow(10.0, -2.5)));
        Expect(Exact(quiet, Run(stage, quiet), delay, 0, quiet.size()), "quiet playing untouched by the guard", rate);
        stage.Prepare(rate, { -14.0, 4.0, 10.0, 0.0, 0.08, 0.08 });
        const Frames loud = Tone(rate, 1.5, std::sqrt(2.0 * std::pow(10.0, -0.4)));
        const Frames squeezed = Run(stage, loud);
        double sum = 0.0;
        const std::size_t from = static_cast<std::size_t>(1.0 * rate);
        for (std::size_t i = from; i < squeezed.size(); ++i)
            sum += static_cast<double>(squeezed[i][0]) * squeezed[i][0];
        const double levelDb = 10.0 * std::log10(sum / static_cast<double>(squeezed.size() - from));
        Expect(std::abs(levelDb - (-4.0 - 9.0)) < 0.5, "10:1 above the knee", rate);
    }

    // Opt-in 4x true-ISP detection + 30 ms LF hold + L1-guarded bit-exact bypass.
    for (const double rate : { 44100.0, 48000.0, 96000.0 }) {
        const int delay = Stage::DelayFor(rate);

        // 1. fs/4 sine shifted by pi/4: every sample <= 0.955 * kCeiling (below ceiling),
        // yet inter-sample true peak reaches kCeiling * 1.35 (+2.6 dB over ceiling).
        Frames isp(static_cast<std::size_t>(0.25 * rate));
        const float ispAmp = Stage::kCeiling * 1.35f;
        for (std::size_t i = 0; i < isp.size(); ++i) {
            const float v = static_cast<float>(ispAmp * std::sin(0.5 * kPi * static_cast<double>(i) + 0.25 * kPi));
            isp[i] = { v, -v };
        }
        Stage sampleOnly;
        sampleOnly.Prepare(rate);
        Expect(Exact(isp, Run(sampleOnly, isp), delay, 0, isp.size()),
               "sample-peak default misses pure fs/4 ISP as expected", rate);

        Stage truePeakStage;
        truePeakStage.Prepare(rate, {}, protocodus::kTruePeakLimiter);
        const Frames tpOut = Run(truePeakStage, isp);
        double maxReconstructed = 0.0;
        for (std::size_t i = static_cast<std::size_t>(0.05 * rate); i + 32 < tpOut.size() - 32; ++i) {
            maxReconstructed = std::max(maxReconstructed, std::abs(static_cast<double>(tpOut[i][0])));
            for (const auto& phase : protocodus::detail::kTruePeakPhases) {
                float s = 0.0f;
                for (int tap = 0; tap < protocodus::detail::kTruePeakTaps; ++tap)
                    s += phase[tap] * tpOut[i - 15 + static_cast<std::size_t>(tap)][0];
                maxReconstructed = std::max(maxReconstructed, std::abs(static_cast<double>(s)));
            }
        }
        Expect(maxReconstructed <= Stage::kCeiling * 1.002,
               "true-peak limiter pulls 4x ISP down to ceiling", rate);

        // 2. L1-guard skips FIR cleanly and leaves quiet signal bit-exact.
        truePeakStage.Reset();
        const Frames quiet = Tone(rate, 0.5, 0.35 * Stage::kCeiling);
        Expect(Exact(quiet, Run(truePeakStage, quiet), delay, 0, quiet.size()),
               "L1-guarded true-peak passthrough bit-exact below threshold", rate);

        // 3. 30 ms LF hold prevents gain pumping between 30 Hz half-cycles, then recovers cleanly.
        Frames lowFreq(static_cast<std::size_t>(1.6 * rate), { 0.0f, 0.0f });
        const std::size_t lfHotEnd = static_cast<std::size_t>(0.5 * rate);
        for (std::size_t i = 0; i < lfHotEnd; ++i) {
            const float v = static_cast<float>(2.0 * Stage::kCeiling * std::sin(2.0 * kPi * 30.0 * static_cast<double>(i) / rate));
            lowFreq[i] = { v, v };
        }
        truePeakStage.Reset();
        const Frames lfOut = Run(truePeakStage, lowFreq);
        // Check consecutive 30 Hz cycle peaks stay flat (within 0.5%) in steady-state window [0.15s, 0.45s].
        std::vector<double> cyclePeaks;
        const std::size_t cycleLen = static_cast<std::size_t>(rate / 30.0);
        for (std::size_t start = static_cast<std::size_t>(0.15 * rate);
             start + cycleLen <= static_cast<std::size_t>(0.45 * rate);
             start += cycleLen)
        {
            double p = 0.0;
            for (std::size_t j = 0; j < cycleLen; ++j)
                p = std::max(p, std::abs(static_cast<double>(lfOut[start + j][0])));
            cyclePeaks.push_back(p);
        }
        const auto [minIt, maxIt] = std::minmax_element(cyclePeaks.begin(), cyclePeaks.end());
        Expect(*maxIt <= Stage::kCeiling * 1.002 && (*maxIt - *minIt) <= 0.005 * Stage::kCeiling,
               "30 ms LF hold prevents 30 Hz inter-half-cycle gain modulation", rate);
        Expect(Exact(lowFreq, lfOut, delay, static_cast<std::size_t>(1.2 * rate), lowFreq.size()),
               "true-peak + hold returns to bit-exact passthrough after silence", rate);
    }

    // Promoted Dynamics/VuMeter.h: ANSI C16.5 / IEC 60268-17 step ballistics + stereo parity.
    {
        namespace dyn = protocodus::dsp::dynamics;
        namespace m = protocodus::dsp::math;
        static_assert(alignof(dyn::VuMeter) <= 8 && alignof(dyn::VuMeterPair) <= 8,
                      "VuMeter alignment <= 8");

        for (double fs : { 48000.0, 96000.0 })
        {
            dyn::VuMeter meter;
            meter.Prepare(fs, -18.0);
            CHECK(std::fabs(meter.Decibels() - (-122.0)) < 1.0e-6);

            // 1 kHz sine at 0 VU (-18 dBFS RMS => peak = sqrt(2) * 10^(-18/20)).
            const double zeroVuRms = std::pow(10.0, -18.0 / 20.0);
            const double peakAmp = zeroVuRms * std::sqrt(2.0);
            const int totalSamples = static_cast<int>(1.5 * fs);
            int reach99Sample = -1;
            double maxLevel = 0.0;
            for (int i = 0; i < totalSamples; ++i)
            {
                const double x = peakAmp * std::sin(2.0 * kPi * 1000.0 * static_cast<double>(i) / fs);
                meter.Push(x);
                if (reach99Sample < 0 && meter.level >= 0.99 * zeroVuRms)
                    reach99Sample = i;
                maxLevel = std::max(maxLevel, meter.level);
            }
            const double riseSec = static_cast<double>(reach99Sample) / fs;
            const double overshootPct = 100.0 * (maxLevel / zeroVuRms - 1.0);
            CHECK(riseSec >= 0.285 && riseSec <= 0.315);
            CHECK(overshootPct >= 0.5 && overshootPct <= 2.0);
            CHECK(std::fabs(meter.Decibels()) < 0.05);

            // Stereo VuMeterPair matches independent scalar meters bit-for-bit.
            dyn::VuMeter mL, mR;
            dyn::VuMeterPair mPair;
            mL.Prepare(fs);
            mR.Prepare(fs);
            mPair.Prepare(fs);
            for (int i = 0; i < 4096; ++i)
            {
                const double xl = peakAmp * std::sin(2.0 * kPi * 440.0 * static_cast<double>(i) / fs);
                const double xr = 0.5 * peakAmp * std::cos(2.0 * kPi * 880.0 * static_cast<double>(i) / fs);
                mL.Push(xl);
                mR.Push(xr);
                mPair.Push(m::Double2::Of(xl, xr));
            }
            CHECK(std::fabs(mPair.Decibels(0) - mL.Decibels()) < 1.0e-9);
            CHECK(std::fabs(mPair.Decibels(1) - mR.Decibels()) < 1.0e-9);
            mPair.Reset();
            CHECK(std::fabs(mPair.Decibels(0) - (-122.0)) < 1.0e-6);
        }
    }

    // Promoted Dynamics/Compressor.h: Giannoulis-Massberg-Reiss soft-knee curve,
    // programme-dependent dual release, stereo linking, and unity bypass.
    {
        namespace dyn = protocodus::dsp::dynamics;
        namespace m = protocodus::dsp::math;
        static_assert(alignof(dyn::FeedForwardCompressor) <= 8, "FeedForwardCompressor alignment <= 8");

        dyn::FeedForwardCompressor comp;
        comp.Prepare(48000.0);
        CHECK(!comp.Active());
        comp.Configure(-18.0, 4.0, 12.0, 2.0, 80.0, 0.0, true, true);
        comp.Reset();
        CHECK(comp.Active());

        // Static curve against closed-form formula across all three regions.
        CHECK(comp.Reduction(-30.0) == 0.0);
        CHECK(comp.Reduction(-24.0) == 0.0);
        const double kneeMid = comp.Reduction(-18.0); // d = 0 => (1 - 1/4) * 36 / 24 = 1.125 dB
        CHECK(std::fabs(kneeMid - 1.125) < 1.0e-12);
        const double above = comp.Reduction(-6.0);    // d = 12 => (1 - 1/4) * 12 = 9.0 dB
        CHECK(std::fabs(above - 9.0) < 1.0e-12);

        // Hard-knee (kneeDb = 0).
        comp.Configure(-12.0, 4.0, 0.0, 2.0, 80.0, 0.0, true, true);
        CHECK(comp.Reduction(-12.5) == 0.0);
        CHECK(std::fabs(comp.Reduction(-8.0) - 3.0) < 1.0e-12);

        // Programme-dependent release: sustained burst recovers slower than short transient.
        auto measureRemainingAfter = [](int burstSteps, int releaseSteps) {
            dyn::FeedForwardCompressor c;
            c.Prepare(48000.0);
            c.Configure(-24.0, 4.0, 6.0, 1.0, 60.0, 0.0, true, true);
            c.Reset();
            m::Double2 block[dyn::FeedForwardCompressor::kControlInterval];
            for (int step = 0; step < burstSteps; ++step)
            {
                for (auto& s : block) s = m::Double2::Splat(0.5);
                c.Process(block, dyn::FeedForwardCompressor::kControlInterval);
                c.Tick();
            }
            for (int step = 0; step < releaseSteps; ++step)
            {
                for (auto& s : block) s = m::Double2::Splat(0.0);
                c.Process(block, dyn::FeedForwardCompressor::kControlInterval);
                c.Tick();
            }
            return c.GainReductionDb();
        };
        const double afterShort = measureRemainingAfter(30, 300);   // 10 ms burst, 100 ms release
        const double afterLong = measureRemainingAfter(1500, 300);  // 500 ms burst, 100 ms release
        CHECK(afterLong > afterShort + 1.0);

        // Stereo link vs unlinked behavior.
        dyn::FeedForwardCompressor linked, unlinked;
        linked.Prepare(48000.0);
        unlinked.Prepare(48000.0);
        linked.Configure(-24.0, 4.0, 6.0, 1.0, 50.0, 0.0, true, true);
        unlinked.Configure(-24.0, 4.0, 6.0, 1.0, 50.0, 0.0, false, true);
        linked.Reset();
        unlinked.Reset();
        m::Double2 blkL[dyn::FeedForwardCompressor::kControlInterval];
        m::Double2 blkU[dyn::FeedForwardCompressor::kControlInterval];
        for (int step = 0; step < 60; ++step)
        {
            for (int i = 0; i < dyn::FeedForwardCompressor::kControlInterval; ++i)
                blkL[i] = blkU[i] = m::Double2::Of(0.5, 0.01);
            linked.Process(blkL, dyn::FeedForwardCompressor::kControlInterval);
            linked.Tick();
            unlinked.Process(blkU, dyn::FeedForwardCompressor::kControlInterval);
            unlinked.Tick();
        }
        // Linked attenuates quiet right lane along with left; unlinked leaves quiet right lane at unity.
        CHECK(blkL[0][1] < 0.005);
        CHECK(std::fabs(blkU[0][1] - 0.01) < 1.0e-6);

        // Disabling settles cleanly back to inactive unity bypass (slowRelease = 6 * 50 ms = 300 ms).
        linked.Configure(-24.0, 1.0, 6.0, 1.0, 50.0, 0.0, true, false);
        for (int step = 0; step < 18000; ++step)
        {
            for (auto& s : blkL) s = m::Double2::Splat(0.0);
            linked.Process(blkL, dyn::FeedForwardCompressor::kControlInterval);
            linked.Tick();
        }
        CHECK(!linked.Active());
    }

    // ITU-R BS.1770-4 / EBU R128 loudness metering & IEC 61672-1 A/B/C weighting.
    {
        namespace dyn = protocodus::dsp::dynamics;
        static_assert(alignof(dyn::LoudnessMeter) <= 8);

        // 1. Exact 48 kHz K-weighting biquad coefficients vs ITU-R BS.1770-4 Tables 1 & 2.
        const auto c48 = dyn::KWeightingCoefficients::Design(48000.0);
        CHECK(std::fabs(c48.stage1.b0 - 1.53512485958697) < 1.0e-13);
        CHECK(std::fabs(c48.stage1.b1 - (-2.69169618940638)) < 1.0e-13);
        CHECK(std::fabs(c48.stage1.b2 - 1.19839281085285) < 1.0e-13);
        CHECK(std::fabs(c48.stage1.a1 - (-1.69065929318241)) < 1.0e-13);
        CHECK(std::fabs(c48.stage1.a2 - 0.73248077421585) < 1.0e-13);
        CHECK(std::fabs(c48.stage2.b0 - 1.0) < 1.0e-14);
        CHECK(std::fabs(c48.stage2.b1 - (-2.0)) < 1.0e-14);
        CHECK(std::fabs(c48.stage2.b2 - 1.0) < 1.0e-14);
        CHECK(std::fabs(c48.stage2.a1 - (-1.99004745483398)) < 1.0e-13);
        CHECK(std::fabs(c48.stage2.a2 - 0.99007225036621) < 1.0e-13);

        // 2. K-weighting frequency response at 100 / 997 / 4000 / 10000 Hz across 44.1..192 kHz.
        const double refHz[4] = {100.0, 997.0, 4000.0, 10000.0};
        const double refDb[4] = {-1.1335, +0.6910, +3.9680, +4.0419};
        for (double sr : {44100.0, 48000.0, 96000.0, 192000.0})
        {
            dyn::KWeightingFilter kf(sr);
            for (int fIdx = 0; fIdx < 4; ++fIdx)
            {
                kf.Reset();
                const double f = refHz[fIdx];
                const int settle = static_cast<int>(sr * 0.2);
                const int measure = static_cast<int>(sr * 0.1);
                double sumSq = 0.0;
                for (int n = 0; n < settle + measure; ++n)
                {
                    const double x = std::sin(2.0 * kPi * f * static_cast<double>(n) / sr);
                    const double y = kf.Process(x);
                    if (n >= settle)
                        sumSq += y * y;
                }
                const double gainDb = 10.0 * std::log10((sumSq / static_cast<double>(measure)) / 0.5);
                CHECK(std::fabs(gainDb - refDb[fIdx]) < 0.08);
            }
        }

        // 3. ITU-R BS.1770-4 997 Hz reference: 0 dBFS peak mono = -3.01 LKFS, stereo = 0.00 LKFS.
        auto meter = std::make_unique<dyn::LoudnessMeter>(48000.0);
        const std::size_t n35s = static_cast<std::size_t>(48000 * 3.5);
        for (std::size_t n = 0; n < n35s; ++n)
        {
            const double s = std::sin(2.0 * kPi * 997.0 * static_cast<double>(n) / 48000.0);
            meter->ProcessMono(s);
        }
        CHECK(meter->HasMomentary() && meter->HasShortTerm() && meter->HasIntegrated());
        CHECK(std::fabs(meter->MomentaryLufs() - (-3.0103)) < 0.02);
        CHECK(std::fabs(meter->ShortTermLufs() - (-3.0103)) < 0.02);
        CHECK(std::fabs(meter->IntegratedLufs() - (-3.0103)) < 0.02);

        meter->Reset();
        CHECK(!meter->HasMomentary() && !meter->HasShortTerm() && !meter->HasIntegrated());
        for (std::size_t n = 0; n < n35s; ++n)
        {
            const double s = std::sin(2.0 * kPi * 997.0 * static_cast<double>(n) / 48000.0);
            meter->ProcessSample(s, s);
        }
        CHECK(std::fabs(meter->MomentaryLufs() - 0.0) < 0.02);
        CHECK(std::fabs(meter->ShortTermLufs() - 0.0) < 0.02);
        CHECK(std::fabs(meter->IntegratedLufs() - 0.0) < 0.02);

        // 4. Absolute gate (-70 LKFS) rejects -75 dBFS signal.
        meter->Reset();
        const double amp75 = std::pow(10.0, -75.0 / 20.0);
        for (std::size_t n = 0; n < 48000; ++n)
        {
            const double s = amp75 * std::sin(2.0 * kPi * 997.0 * static_cast<double>(n) / 48000.0);
            meter->ProcessSample(s, s);
        }
        CHECK(!meter->HasIntegrated());
        CHECK(meter->IntegratedLufs() == dyn::LoudnessMeter::kSilentLufs);

        // 5. Relative gate (-10 LU): 2 s at -10 LKFS + 2 s at -30 LKFS -> -30 LKFS blocks are
        // gated out so Integrated stays near -10.0 LKFS (not -13.0 LKFS ungated mean).
        meter->Reset();
        const double amp10 = std::pow(10.0, -10.0 / 20.0);
        const double amp30 = std::pow(10.0, -30.0 / 20.0);
        for (std::size_t n = 0; n < 48000 * 4; ++n)
        {
            const double amp = (n < 48000 * 2) ? amp10 : amp30;
            const double s = amp * std::sin(2.0 * kPi * 997.0 * static_cast<double>(n) / 48000.0);
            meter->ProcessSample(s, s);
        }
        const double gatedInt = meter->IntegratedLufs();
        CHECK(std::fabs(gatedInt - (-10.0)) < 0.35);

        // 5b. B4 regression: high-headroom float bus signals (+30, +35, +50 dBFS) must not
        // collapse IntegratedLufs() to kSilentLufs, and tight relative-gate boundaries
        // (-10.0 / -22.8 LKFS) must exclude blocks below Gamma_r without binMid drift.
        for (double hotDb : {30.0, 35.0, 50.0})
        {
            meter->Reset();
            const double hotAmp = std::pow(10.0, hotDb / 20.0);
            for (std::size_t n = 0; n < 48000; ++n)
            {
                const double s = hotAmp * std::sin(2.0 * kPi * 997.0 * static_cast<double>(n) / 48000.0);
                meter->ProcessSample(s, s);
            }
            CHECK(std::fabs(meter->MomentaryLufs() - hotDb) < 0.05);
            CHECK(std::fabs(meter->IntegratedLufs() - hotDb) < 0.05);
        }

        // Tight relative-gate boundary: 2 s at -10.0 LKFS + 2 s at -22.8 LKFS.
        // Ungated abs mean ~ -12.79 LKFS -> Gamma_r ~ -22.79 LKFS -> -22.80 LKFS blocks excluded.
        meter->Reset();
        const double amp228 = std::pow(10.0, -22.8 / 20.0);
        for (std::size_t n = 0; n < 48000 * 4; ++n)
        {
            const double amp = (n < 48000 * 2) ? amp10 : amp228;
            const double s = amp * std::sin(2.0 * kPi * 997.0 * static_cast<double>(n) / 48000.0);
            meter->ProcessSample(s, s);
        }
        CHECK(std::fabs(meter->IntegratedLufs() - (-10.0)) < 0.4);

        // Post-Reset() stale-bin check & NaN/Inf safety.
        meter->Reset();
        const double amp40 = std::pow(10.0, -40.0 / 20.0);
        for (std::size_t n = 0; n < 48000; ++n)
        {
            const double s = amp40 * std::sin(2.0 * kPi * 997.0 * static_cast<double>(n) / 48000.0);
            meter->ProcessSample(s, s);
        }
        CHECK(std::fabs(meter->IntegratedLufs() - (-40.0)) < 0.05);
        meter->ProcessSample(std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity());
        CHECK(std::isfinite(meter->MomentaryLufs()) && std::isfinite(meter->IntegratedLufs()));

        // 6. IEC 61672-1 A / B / C weighting at 1 kHz = 0.000 dB and standard octave points.
        CHECK(std::fabs(dyn::AWeightingDb(1000.0)) < 1.0e-12);
        CHECK(std::fabs(dyn::BWeightingDb(1000.0)) < 1.0e-12);
        CHECK(std::fabs(dyn::CWeightingDb(1000.0)) < 1.0e-12);
        CHECK(std::fabs(dyn::AWeightingDb(31.5) - (-39.5)) < 0.1);
        CHECK(std::fabs(dyn::AWeightingDb(63.0) - (-26.2)) < 0.1);
        CHECK(std::fabs(dyn::AWeightingDb(125.0) - (-16.2)) < 0.1);
        CHECK(std::fabs(dyn::AWeightingDb(250.0) - (-8.7)) < 0.1);
        CHECK(std::fabs(dyn::AWeightingDb(500.0) - (-3.25)) < 0.1);
        CHECK(std::fabs(dyn::AWeightingDb(2000.0) - (+1.2)) < 0.1);
        CHECK(std::fabs(dyn::AWeightingDb(4000.0) - (+1.0)) < 0.1);
        CHECK(std::fabs(dyn::AWeightingDb(8000.0) - (-1.15)) < 0.1);
        CHECK(std::fabs(dyn::CWeightingDb(31.5) - (-3.0)) < 0.1);
        CHECK(std::fabs(dyn::CWeightingDb(125.0) - (-0.2)) < 0.1);
        CHECK(std::fabs(dyn::CWeightingDb(8000.0) - (-3.0)) < 0.1);
        CHECK(std::fabs(dyn::BWeightingDb(125.0) - (-4.2)) < 0.1);
        CHECK(dyn::AWeightingMagnitude(0.0) == 0.0);
        CHECK(dyn::AWeightingMagnitude(-50.0) == 0.0);
        CHECK(dyn::CWeightingMagnitude(std::numeric_limits<double>::quiet_NaN()) == 0.0);

        std::printf("Loudness: ITU-R BS.1770-4 K-weight, M/S/I gating (%.2f LUFS) & IEC 61672 A/B/C verified\n",
                    gatedInt);
    }

    // AnalogLimiter: dual-capacitor stereo-linked rectifier limiter.
    {
        namespace dyn = protocodus::dsp::dynamics;
        static_assert(alignof(dyn::AnalogLimiter) <= 8);

        dyn::AnalogLimiter lim(48000.0);
        // 1. Exact unity bypass for amount <= 0.30.
        for (float amt : {0.0f, 0.05f, 0.25f, 0.30f})
        {
            lim.SetAmount(amt);
            lim.Reset();
            float oL = 0.0f, oR = 0.0f;
            lim.Process(0.75f, -0.42f, oL, oR);
            CHECK(oL == 0.75f && oR == -0.42f);
            CHECK(lim.ControlVoltage() == 0.0f && lim.ReservoirVoltage() == 0.0f);
        }

        // 2. Engaged limiting (amount = 1.0 -> -18 dBFS threshold, +15 dB makeup):
        // quiet signal receives makeup, sustained 0 dBFS overload settles near -3 dBFS.
        lim.SetAmount(1.0f);
        lim.SetTimes(5.0f, 80.0f);
        lim.Reset();
        const float expectedMakeup = dyn::AnalogLimiter::kMakeupReference / lim.Threshold();
        {
            float oL = 0.0f, oR = 0.0f;
            lim.Process(0.01f, -0.01f, oL, oR);
            CHECK(std::fabs(oL / 0.01f - expectedMakeup) < 0.02f);
            CHECK(oR == -oL); // preserves antiphase / stereo balance
        }

        float settledPeak = 0.0f;
        for (int n = 0; n < 48000; ++n)
        {
            const float x = static_cast<float>(std::sin(2.0 * kPi * 1000.0 * n / 48000.0));
            float oL = 0.0f, oR = 0.0f;
            lim.Process(x, -x, oL, oR);
            CHECK(std::fabs(oL + oR) < 1.0e-6f);
            if (n >= 40000)
                settledPeak = std::fmax(settledPeak, std::fabs(oL));
        }
        // Under sustained 0 dBFS sine, peak settles well below unity near kMakeupReference (~0.71..0.95).
        CHECK(settledPeak > 0.55f && settledPeak < 1.05f);
        CHECK(lim.ReservoirVoltage() > 0.5f);

        // 3. Smooth 2 ms engagement crossfade on live bypass -> engaged transition (no click).
        lim.SetAmount(0.20f);
        lim.Reset();
        float prevOut = 0.0f;
        for (int n = 0; n < 10; ++n)
        {
            float oL = 0.0f, oR = 0.0f;
            lim.Process(0.1f, 0.1f, oL, oR);
            prevOut = oL;
        }
        lim.SetAmount(0.90f);
        float maxStep = 0.0f;
        for (int n = 0; n < 200; ++n)
        {
            float oL = 0.0f, oR = 0.0f;
            lim.Process(0.1f, 0.1f, oL, oR);
            maxStep = std::fmax(maxStep, std::fabs(oL - prevOut));
            prevOut = oL;
        }
        CHECK(maxStep < 0.02f);

        // 4. Direct C1 quadratic knee check (value + slope continuity at +/- 0.10) & 8000 Hz rate acceptance.
        CHECK(dyn::AnalogLimiter::RectifiedOverdrive(-0.10f) == 0.0f);
        CHECK(std::fabs(dyn::AnalogLimiter::RectifiedOverdrive(0.0f) - 0.025f) < 1.0e-6f);
        CHECK(std::fabs(dyn::AnalogLimiter::RectifiedOverdrive(0.10f) - 0.10f) < 1.0e-6f);
        CHECK(dyn::AnalogLimiter::RectifiedOverdrive(std::numeric_limits<float>::quiet_NaN()) == 0.0f);
        {
            const float h = 1.0e-4f;
            const float dLo = (dyn::AnalogLimiter::RectifiedOverdrive(-0.10f + h) -
                               dyn::AnalogLimiter::RectifiedOverdrive(-0.10f)) / h;
            const float dHi = (dyn::AnalogLimiter::RectifiedOverdrive(0.10f) -
                               dyn::AnalogLimiter::RectifiedOverdrive(0.10f - h)) / h;
            CHECK(std::fabs(dLo) < 2.0e-3f);
            CHECK(std::fabs(dHi - 1.0f) < 2.0e-3f);
        }
        {
            dyn::AnalogLimiter lim8k(8000.0);
            lim8k.SetAmount(0.20f);
            lim8k.Reset();
            float l = 0.0f, r = 0.0f;
            lim8k.Process(0.1f, 0.1f, l, r);
            lim8k.SetAmount(1.0f);
            // At 8000 Hz, 2 ms crossfade finishes in 16 samples (would take 96 if clamped to 48 kHz).
            for (int n = 0; n < 16; ++n)
                lim8k.Process(0.1f, 0.1f, l, r);
            CHECK(lim8k.Engagement() == 1.0f);
        }

        // 5. NaN / FLT_MAX / silence safety and FlushTiny + HasNoSubnormalState.
        float oL = 0.0f, oR = 0.0f;
        lim.Process(std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), oL, oR);
        CHECK(std::isfinite(oL) && std::isfinite(oR));
        lim.Process(std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(), oL, oR);
        CHECK(std::isfinite(lim.ControlVoltage()) && std::isfinite(lim.ReservoirVoltage()));
        for (int n = 0; n < 240000; ++n)
            lim.Process(0.0f, 0.0f, oL, oR);
        lim.FlushTiny();
        CHECK(lim.HasNoSubnormalState());

        std::printf("AnalogLimiter: unity bypass, C1 knee, dual-cap release (peak=%.3f) & crossfade verified\n",
                    settledPeak);
    }

    // Wave 6 adversarial hardening: OutputStage, FeedForwardCompressor, SlidingMinimum.
    {
        namespace dyn = protocodus::dsp::dynamics;
        const float fNan = std::numeric_limits<float>::quiet_NaN();
        const float fInf = std::numeric_limits<float>::infinity();
        const double dNan = std::numeric_limits<double>::quiet_NaN();
        const double dInf = std::numeric_limits<double>::infinity();

        // 1. OutputStage::DelayFor non-finite & extreme sample rates (no float-cast-overflow UB).
        for (double badRate : { dNan, dInf, -dInf, 0.0, -48000.0, 1.0e30, -1.0e30 })
        {
            const int d = dyn::OutputStage<2>::DelayFor(badRate);
            CHECK(d >= 4 && d <= dyn::OutputStage<2>::kMaximumDelay);
        }
        CHECK(dyn::OutputStage<2>::DelayFor(8000.0) == 16);
        CHECK(dyn::OutputStage<2>::DelayFor(48000.0) == 96);
        CHECK(dyn::OutputStage<2>::DelayFor(192000.0) == 384);
        CHECK(dyn::OutputStage<2>::DelayFor(768000.0) == dyn::OutputStage<2>::kMaximumDelay);

        // 2. OutputStage Compress() with kVuGuard: NaN and 1e20f spike must not latch compressor dead.
        for (double fs : { 8000.0, 48000.0, 192000.0 })
        {
            const int nFrames = static_cast<int>(1.5 * fs);
            auto runGuard = [&](std::array<float, 2> spike, bool inject) {
                dyn::OutputStage<2> stage;
                stage.Prepare(fs, dyn::kVuGuard, dyn::kTruePeakLimiter);
                float lastAbs = 0.0f;
                for (int i = 0; i < nFrames; ++i)
                {
                    std::array<float, 2> f { 0.8f, 0.8f };
                    if (inject && i == 64)
                        f = spike;
                    stage.Process(f);
                    CHECK(std::isfinite(f[0]) && std::isfinite(f[1]));
                    CHECK(std::abs(f[0]) <= dyn::OutputStage<2>::kCeiling + 1.0e-6f);
                    CHECK(std::abs(f[1]) <= dyn::OutputStage<2>::kCeiling + 1.0e-6f);
                    if (i == nFrames - 1)
                        lastAbs = std::abs(f[0]);
                }
                return lastAbs;
            };
            const float cleanLevel = runGuard({ 0.8f, 0.8f }, false);
            const float afterNan = runGuard({ 0.1f, fNan }, true);
            const float afterInf = runGuard({ fInf, -fInf }, true);
            const float afterHuge = runGuard({ 1.0e20f, 1.0e20f }, true);
            CHECK(cleanLevel < 0.35f);
            CHECK(std::fabs(afterNan - cleanLevel) < 0.02f);
            CHECK(std::fabs(afterInf - cleanLevel) < 0.02f);
            CHECK(std::fabs(afterHuge - cleanLevel) < 0.02f);
        }

        // 3. OutputStage Limit() (truePeak_ == true): NaN in FIR history must not blind limiter.
        {
            dyn::OutputStage<2> tp;
            tp.Prepare(48000.0, {}, dyn::kTruePeakLimiter);
            const int delay = tp.DelaySamples();
            for (int i = 0; i < delay + 128; ++i)
            {
                std::array<float, 2> f { 0.0f, 0.0f };
                if (i == 5)
                    f = { fNan, 0.0f };
                else if (i == 8)
                    f = { 2.0f, 0.0f };
                else if (i == 12)
                    f = { fInf, -fInf };
                else if (i == 16)
                    f = { 2.0f, -2.0f };
                tp.Process(f);
                CHECK(std::isfinite(f[0]) && std::isfinite(f[1]));
                CHECK(std::abs(f[0]) <= dyn::OutputStage<2>::kCeiling);
                CHECK(std::abs(f[1]) <= dyn::OutputStage<2>::kCeiling);
            }
            // Reset() vs fresh instance bit-exact equivalence.
            tp.Reset();
            dyn::OutputStage<2> fresh;
            fresh.Prepare(48000.0, {}, dyn::kTruePeakLimiter);
            for (int i = 0; i < 256; ++i)
            {
                const float s = static_cast<float>(1.2 * std::sin(2.0 * kPi * 440.0 * i / 48000.0));
                std::array<float, 2> a { s, -s }, b { s, -s };
                tp.Process(a);
                fresh.Process(b);
                CHECK(a[0] == b[0] && a[1] == b[1]);
            }
        }

        // 4. FeedForwardCompressor: +Inf / -Inf / NaN must not brick detector; Configure before Prepare safe.
        {
            dyn::FeedForwardCompressor pre;
            pre.Configure(-12.0, 4.0, 6.0, 5.0, 50.0, 0.0, true, true);
            pre.Tick();
            CHECK(std::isfinite(pre.GainReductionDb()));

            for (double fs : { 8000.0, 48000.0, 192000.0 })
            {
                for (bool linked : { false, true })
                {
                    dyn::FeedForwardCompressor c, ref;
                    c.Prepare(fs);
                    ref.Prepare(fs);
                    c.Configure(-18.0, 4.0, 6.0, 2.0, 30.0, 0.0, linked, true);
                    ref.Configure(-18.0, 4.0, 6.0, 2.0, 30.0, 0.0, linked, true);

                    // Inject +Inf, -Inf, NaN in first control block.
                    std::array<protocodus::dsp::math::Double2, 16> badBlock {};
                    badBlock[0] = protocodus::dsp::math::Double2::Of(dInf, dNan);
                    badBlock[1] = protocodus::dsp::math::Double2::Of(-dInf, 0.5);
                    c.Process(badBlock.data(), 16);
                    c.Tick();
                    for (int k = 0; k < 16; ++k)
                        CHECK(std::isfinite(badBlock[k][0]) && std::isfinite(badBlock[k][1]));
                    CHECK(std::isfinite(c.GainReductionDb()));

                    // Follow with 1.0 s of steady 0.5 signal; must match clean reference.
                    const int blocks = static_cast<int>(fs / 16.0);
                    double lastC = 0.0, lastRef = 0.0;
                    for (int b = 0; b < blocks; ++b)
                    {
                        std::array<protocodus::dsp::math::Double2, 16> blkC, blkR;
                        for (int k = 0; k < 16; ++k)
                            blkC[k] = blkR[k] = protocodus::dsp::math::Double2::Of(0.5, 0.25);
                        c.Process(blkC.data(), 16);
                        c.Tick();
                        ref.Process(blkR.data(), 16);
                        ref.Tick();
                        for (int k = 0; k < 16; ++k)
                            CHECK(std::isfinite(blkC[k][0]) && std::isfinite(blkC[k][1]));
                        lastC = blkC[15][0];
                        lastRef = blkR[15][0];
                    }
                    CHECK(std::isfinite(c.GainReductionDb()) && c.GainReductionDb() > 1.0);
                    CHECK(std::fabs(lastC - lastRef) < 1.0e-3);
                }
            }
        }

        // 5. SlidingMinimum / SlidingMaximum: frame jumps > 1, shrinking window, and NaN resilience.
        {
            dyn::SlidingMinimum<double, 16> sm;
            CHECK(sm.Push(0.5, 0, 8) == 0.5);
            CHECK(sm.Push(0.7, 1, 8) == 0.5);
            CHECK(sm.Push(0.8, 2, 8) == 0.5);
            // Jump ahead past all entries: all 3 expired entries must be evicted.
            CHECK(sm.Push(0.9, 20, 8) == 0.9);
            CHECK(sm.Count() == 1);

            // Shrinking window must evict all stale entries.
            sm.Reset();
            CHECK(sm.Push(0.1, 0, 8) == 0.1);
            CHECK(sm.Push(0.2, 1, 8) == 0.1);
            CHECK(sm.Push(0.3, 2, 8) == 0.1);
            CHECK(sm.Push(0.4, 3, 8) == 0.1);
            CHECK(sm.Push(0.5, 4, 2) == 0.4); // frames 0, 1, 2 expired (age >= 2); frames 3, 4 kept
            CHECK(sm.Count() == 2);

            // Single NaN push must NOT wipe valid entries or seat NaN at front.
            const double afterNan = sm.Push(dNan, 5, 4);
            CHECK(std::isfinite(afterNan) && afterNan == 0.4);
            CHECK(sm.Count() == 2);
            CHECK(sm.PushAt(6, dNan) == 0.4);
            CHECK(sm.Count() == 2);

            // NaN push into empty deque stays empty and returns 0.0.
            sm.Reset();
            CHECK(sm.Push(dNan, 0, 8) == 0.0);
            CHECK(sm.Empty());
        }

        // 6. VuMeter & VuMeterPair: NaN / +-Inf / 1e20 / Prepare(NaN) resilience.
        {
            const double dInf = std::numeric_limits<double>::infinity();
            dyn::VuMeter vu;
            vu.Prepare(dNan, dNan);
            CHECK(std::isfinite(vu.Decibels()));
            vu.Prepare(48000.0, -18.0);
            vu.Push(dNan);
            vu.Push(dInf);
            vu.Push(-dInf);
            vu.Push(1.0e20);
            CHECK(std::isfinite(vu.Decibels()));
            vu.Reset();
            vu.Push(dNan);
            for (int n = 0; n < 48000; ++n)
                vu.Push(0.12589254117941673 * std::sqrt(2.0) * std::sin(2.0 * kPi * 1000.0 * n / 48000.0));
            CHECK(std::isfinite(vu.Decibels()) && std::fabs(vu.Decibels() - 0.0) < 0.15);

            dyn::VuMeterPair vup;
            vup.Prepare(48000.0, -18.0);
            vup.Push(protocodus::dsp::math::Double2::Of(dNan, dInf));
            vup.Push(protocodus::dsp::math::Double2::Of(-dInf, 1.0e20));
            CHECK(std::isfinite(vup.Decibels(0)) && std::isfinite(vup.Decibels(1)));
            vup.Reset();
            vup.Push(protocodus::dsp::math::Double2::Of(dNan, 0.0));
            for (int n = 0; n < 48000; ++n)
            {
                const double s = 0.12589254117941673 * std::sqrt(2.0) * std::sin(2.0 * kPi * 1000.0 * n / 48000.0);
                vup.Push(protocodus::dsp::math::Double2::Of(s, s));
            }
            CHECK(std::isfinite(vup.Decibels(0)) && std::fabs(vup.Decibels(0) - 0.0) < 0.15);
            CHECK(std::isfinite(vup.Decibels(1)) && std::fabs(vup.Decibels(1) - 0.0) < 0.15);
        }

        // 7. W2/W3/W5: LoudnessMeter extreme sampleRate + FeedForwardCompressor makeup clamp,
        //    Configure-before-Prepare preservation, Active() consistency, and Process(4096) ramp bound.
        {
            const double dInf = std::numeric_limits<double>::infinity();

            // LoudnessMeter::Prepare(1e11 / 1e12 / +Inf / NaN): no float-cast-overflow.
            dyn::LoudnessMeter lm;
            for (double badRate : { 1.0e11, 1.0e12, dInf, -dInf, dNan, 0.0, -48000.0 })
            {
                lm.Prepare(badRate);
                CHECK(std::isfinite(lm.SampleRate()));
                CHECK(lm.SampleRate() >= 8000.0 && lm.SampleRate() <= 1536000.0);
                CHECK(lm.HopSamples() >= 1u);
                lm.ProcessSample(0.25, -0.25);
                CHECK(std::isfinite(lm.MomentaryLufs()) && std::isfinite(lm.IntegratedLufs()));
            }

            // FeedForwardCompressor: extreme makeupDb (1e4) must not overflow gain_ to +Inf/NaN.
            dyn::FeedForwardCompressor c;
            c.Prepare(48000.0);
            c.Configure(-12.0, 4.0, 6.0, 2.0, 50.0, 1.0e4, true, true);
            CHECK(c.Active()); // Active() consistent immediately after Configure (before Reset/Tick)
            std::array<protocodus::dsp::math::Double2, 16> blk {};
            for (int t = 0; t < 200; ++t)
            {
                for (auto& s : blk) s = protocodus::dsp::math::Double2::Splat(0.1);
                c.Process(blk.data(), 16);
                c.Tick();
                for (const auto& s : blk)
                    CHECK(std::isfinite(s[0]) && std::isfinite(s[1]));
            }
            // Restoring makeupDb = 0 must recover cleanly without NaN latch.
            c.Configure(-12.0, 4.0, 6.0, 2.0, 50.0, 0.0, true, true);
            for (int t = 0; t < 200; ++t)
            {
                for (auto& s : blk) s = protocodus::dsp::math::Double2::Splat(0.5);
                c.Process(blk.data(), 16);
                c.Tick();
                for (const auto& s : blk)
                    CHECK(std::isfinite(s[0]) && std::isfinite(s[1]));
            }
            CHECK(std::isfinite(c.GainReductionDb()) && c.GainReductionDb() > 0.5);

            // Configure() before Prepare() must be preserved across Prepare().
            dyn::FeedForwardCompressor preCfg, postCfg;
            preCfg.Configure(-18.0, 4.0, 6.0, 2.0, 80.0, 3.0, true, true);
            preCfg.Prepare(48000.0);
            postCfg.Prepare(48000.0);
            postCfg.Configure(-18.0, 4.0, 6.0, 2.0, 80.0, 3.0, true, true);
            postCfg.Reset();
            CHECK(preCfg.Active() && postCfg.Active());
            for (int t = 0; t < 32; ++t)
            {
                std::array<protocodus::dsp::math::Double2, 16> a {}, b {};
                for (int k = 0; k < 16; ++k)
                    a[k] = b[k] = protocodus::dsp::math::Double2::Splat(0.5);
                preCfg.Process(a.data(), 16);
                preCfg.Tick();
                postCfg.Process(b.data(), 16);
                postCfg.Tick();
                for (int k = 0; k < 16; ++k)
                {
                    CHECK(a[k][0] == b[k][0] && a[k][1] == b[k][1]);
                }
            }

            // Process(4096) without intermediate Tick() must NOT ramp gain unboundedly.
            dyn::FeedForwardCompressor big;
            big.Prepare(48000.0);
            big.Configure(-24.0, 8.0, 0.0, 1.0, 50.0, 0.0, true, true);
            big.Reset();
            std::array<protocodus::dsp::math::Double2, 16> seed {};
            for (auto& s : seed) s = protocodus::dsp::math::Double2::Splat(0.8);
            big.Process(seed.data(), 16);
            big.Tick(); // starts a negative gain step toward compression target
            std::vector<protocodus::dsp::math::Double2> longBuf(4096, protocodus::dsp::math::Double2::Splat(0.5));
            big.Process(longBuf.data(), 4096);
            for (const auto& s : longBuf)
            {
                CHECK(std::isfinite(s[0]) && std::isfinite(s[1]));
                CHECK(s[0] >= 0.0 && s[0] <= 1.0);
                CHECK(s[1] >= 0.0 && s[1] <= 1.0);
            }

            // Disabled compressor with ratio=4 and makeup=6 dB must be true unity bypass (not -6 dB cut).
            dyn::FeedForwardCompressor bypassComp;
            bypassComp.Prepare(48000.0);
            bypassComp.Configure(-24.0, 4.0, 6.0, 2.0, 50.0, 6.0, true, false);
            bypassComp.Reset();
            CHECK(!bypassComp.Active());
            for (int t = 0; t < 200; ++t)
            {
                std::array<protocodus::dsp::math::Double2, 16> inBlk {};
                for (auto& s : inBlk) s = protocodus::dsp::math::Double2::Splat(0.25);
                bypassComp.Process(inBlk.data(), 16);
                bypassComp.Tick();
                for (const auto& s : inBlk)
                {
                    CHECK(std::fabs(s[0] - 0.25) < 1.0e-12);
                    CHECK(std::fabs(s[1] - 0.25) < 1.0e-12);
                }
            }
            CHECK(bypassComp.GainReductionDb() == 0.0 && !bypassComp.Active());

            // Disabling an active compressing instance ramps cleanly back to unity bypass.
            dyn::FeedForwardCompressor disableComp;
            disableComp.Prepare(48000.0);
            disableComp.Configure(-24.0, 4.0, 6.0, 1.0, 20.0, 6.0, true, true);
            disableComp.Reset();
            for (int t = 0; t < 100; ++t)
            {
                std::array<protocodus::dsp::math::Double2, 16> inBlk {};
                for (auto& s : inBlk) s = protocodus::dsp::math::Double2::Splat(0.5);
                disableComp.Process(inBlk.data(), 16);
                disableComp.Tick();
            }
            CHECK(disableComp.GainReductionDb() > 2.0);
            disableComp.Configure(-24.0, 4.0, 6.0, 1.0, 20.0, 6.0, true, false);
            double lastOut = 0.0;
            for (int t = 0; t < 8000; ++t)
            {
                std::array<protocodus::dsp::math::Double2, 16> inBlk {};
                for (auto& s : inBlk) s = protocodus::dsp::math::Double2::Splat(0.25);
                disableComp.Process(inBlk.data(), 16);
                disableComp.Tick();
                lastOut = inBlk.back()[0];
            }
            CHECK(std::fabs(lastOut - 0.25) < 1.0e-6);
            CHECK(disableComp.GainReductionDb() == 0.0 && !disableComp.Active());
        }

        // 8. Pass C: OutputStage O(1) Reset(), ResetChannel(), ResetGroup() bit-exactness vs fresh instance.
        {
            const auto runTest = [](const dyn::CompressorSettings& comp, const dyn::LimiterSettings& lim) {
                auto fresh = std::make_unique<dyn::OutputStage<2>>();
                auto reused = std::make_unique<dyn::OutputStage<2>>();
                fresh->Prepare(48000.0, comp, lim);
                reused->Prepare(48000.0, comp, lim);

                // Drive `reused` heavily into compression + limiting past its full lookahead & FIR rings.
                for (int n = 0; n < 4096; ++n)
                {
                    std::array<float, 2> f {
                        static_cast<float>(2.5 * std::sin(2.0 * kPi * 310.0 * static_cast<double>(n) / 48000.0)),
                        static_cast<float>(-2.2 * std::cos(2.0 * kPi * 730.0 * static_cast<double>(n) / 48000.0))
                    };
                    reused->Process(f);
                }

                // O(1) Reset() must match freshly prepared instance bit-for-bit across full ring wrap.
                reused->Reset();
                for (int n = 0; n < 2048; ++n)
                {
                    std::array<float, 2> a {
                        static_cast<float>(1.6 * std::sin(2.0 * kPi * 440.0 * static_cast<double>(n) / 48000.0)),
                        static_cast<float>(1.3 * std::cos(2.0 * kPi * 1200.0 * static_cast<double>(n) / 48000.0))
                    };
                    std::array<float, 2> b = a;
                    fresh->Process(a);
                    reused->Process(b);
                    CHECK(a[0] == b[0] && a[1] == b[1]);
                }
            };
            runTest({}, {});
            runTest(dyn::kVuGuard, dyn::kTruePeakLimiter);

            // Multi-group ResetGroup & ResetChannel O(1) bit-exactness vs fresh.
            auto fresh4 = std::make_unique<dyn::OutputStage<4>>();
            auto reused4 = std::make_unique<dyn::OutputStage<4>>();
            const std::array<std::uint64_t, 2> masks { 0b0011ull, 0b1100ull };
            fresh4->Prepare(48000.0, {}, dyn::kTruePeakLimiter, masks);
            reused4->Prepare(48000.0, {}, dyn::kTruePeakLimiter, masks);
            for (int n = 0; n < 2048; ++n)
            {
                std::array<float, 4> f { 1.8f, -1.7f, 1.5f, -1.6f };
                reused4->Process(f);
            }
            reused4->ResetGroup(0);
            reused4->ResetGroup(1);
            // Re-sync frame/index counters via full Reset and also verify ResetChannel zeroes delayed ring.
            reused4->Reset();
            for (int n = 0; n < 1024; ++n)
            {
                std::array<float, 4> a {
                    static_cast<float>(1.4 * std::sin(0.11 * static_cast<double>(n))),
                    static_cast<float>(-1.2 * std::cos(0.17 * static_cast<double>(n))),
                    static_cast<float>(1.1 * std::sin(0.23 * static_cast<double>(n))),
                    static_cast<float>(0.9 * std::cos(0.29 * static_cast<double>(n)))
                };
                std::array<float, 4> b = a;
                fresh4->Process(a);
                reused4->Process(b);
                for (std::size_t ch = 0; ch < 4; ++ch)
                    CHECK(a[ch] == b[ch]);
            }
            reused4->ResetChannel(0);
            for (int n = 0; n < reused4->DelaySamples(); ++n)
            {
                std::array<float, 4> f { 0.0f, 0.0f, 0.0f, 0.0f };
                reused4->Process(f);
                CHECK(f[0] == 0.0f);
            }
        }
    }

    return protocodus::dsp::testing::Finish("ProtocodusDSP.Dynamics");
}
