// The Rack portfolio output-stage contract, originally Tests/portfolio/ToyOutputStage.cpp.
#include "Check.h"
#include "ProtocodusDSP/Dynamics/OutputStage.h"
#include "ProtocodusDSP/Dynamics/StereoPeakGuard.h"
#include <limits>

#include <cmath>
#include <cstdio>
#include <vector>
#include <type_traits>

namespace {
using Stage = protocodus::OutputStage<2>;
using Frames = std::vector<std::array<float, 2>>;
constexpr double kPi = 3.14159265358979323846;
static_assert(std::is_same_v<Stage, protocodus::dsp::dynamics::OutputStage<2>>);
static_assert(std::is_same_v<protocodus::CompressorSettings, protocodus::dsp::dynamics::CompressorSettings>);
static_assert(&protocodus::kVuGuard == &protocodus::dsp::dynamics::kVuGuard);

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
// This isolated peak rounded one ULP above the nominal ceiling in the
// portfolio implementation. A future inward rounding of the gain also passes.
void CheckRoundoffAtCeiling() {
    Stage stage;
    stage.Prepare(48000.0);
    std::array<float, 2> frame {1.4375f, -0.71875f};
    stage.Process(frame);
    for (int i = 0; i < stage.DelaySamples(); ++i) {
        frame = {};
        stage.Process(frame);
    }
    const float lower = std::nextafter(Stage::kCeiling, 0.0f);
    const float upper = std::nextafter(Stage::kCeiling, 1.0f);
    CHECK(frame[0] >= lower && frame[0] <= upper);
    CHECK(frame[1] >= -0.5f * upper && frame[1] <= -0.5f * lower);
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
    CheckStereoGuard<PeakRecovery::Decay>(0.75);
    CheckStereoGuard<PeakRecovery::Increment>(0.25);
    CheckRoundoffAtCeiling();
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
                underCeiling = underCeiling && std::abs(sample) <= Stage::kCeiling * (1.0f + 1.0e-6f);
        Expect(underCeiling, "peak within float rounding tolerance of the ceiling", rate);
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
    return protocodus::dsp::testing::Finish("ProtocodusDSP.Dynamics");
}
