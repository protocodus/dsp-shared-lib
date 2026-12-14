// The Rack portfolio output-stage contract, originally Tests/portfolio/ToyOutputStage.cpp.
#include "Check.h"
#include "ProtocodusDSP/Dynamics/Compressor.h"
#include "ProtocodusDSP/Dynamics/OutputStage.h"
#include "ProtocodusDSP/Dynamics/SlidingMinimum.h"
#include "ProtocodusDSP/Dynamics/StereoPeakGuard.h"
#include "ProtocodusDSP/Dynamics/VuMeter.h"
#include <algorithm>
#include <functional>
#include <limits>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include <type_traits>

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
    }

    // 2. Expiring past all pushed indices empties cleanly, then resumes.
    varMax.ExpireBefore(kCount);
    varMin.ExpireBefore(kCount);
    CHECK(varMax.Empty() && varMax.Count() == 0);
    CHECK(varMin.Empty() && varMin.Count() == 0);
    CHECK(varMax.PushAt(kCount, 3.25) == 3.25);
    CHECK(varMin.PushAt(kCount, 3.25) == 3.25);

    // 3. Negative indices and ties: newer equal value survives expiry of older tie.
    SlidingMaximum<int, 8> negMax;
    CHECK(negMax.PushAt(-4, 10) == 10);
    CHECK(negMax.PushAt(-2, 10) == 10);
    CHECK(negMax.PushAt(-1, 5) == 10);
    negMax.ExpireBefore(-3); // drops -4; -2 (value 10) remains
    CHECK(!negMax.Empty() && negMax.Current() == 10 && negMax.Count() == 2);
    negMax.ExpireBefore(-1); // drops -2; -1 (value 5) becomes front
    CHECK(!negMax.Empty() && negMax.Current() == 5 && negMax.Count() == 1);

    // 4. Signed 64-bit indices well beyond INT_MAX (e.g., > 24h at 192 kHz) work without overflow.
    SlidingMaximum<int, 8> longMax;
    const std::int64_t base = 10000000000LL;
    CHECK(longMax.PushAt(base + 0, 42) == 42);
    CHECK(longMax.PushAt(base + 3, 19) == 42);
    longMax.ExpireBefore(base + 1);
    CHECK(!longMax.Empty() && longMax.Current() == 19 && longMax.Count() == 1);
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

    return protocodus::dsp::testing::Finish("ProtocodusDSP.Dynamics");
}
