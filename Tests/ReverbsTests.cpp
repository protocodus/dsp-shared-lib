// ProtocodusDSP.Reverbs: the studio room's image sources against the
// reflected path's geometry, and its diffuse field against Sabine: the
// reverberation time in the bass and at 8 kHz, the steady level in the
// bass, and two microphones' fields against the diffuse field's coherence.

#include "Check.h"

#include "ProtocodusDSP/Filters/Biquad.h"
#include "ProtocodusDSP/Math/Random.h"
#include "ProtocodusDSP/Reverbs/AcousticCaptureRoom.h"
#include "ProtocodusDSP/Reverbs/Church.h"
#include "ProtocodusDSP/Reverbs/ConcertHall.h"
#include "ProtocodusDSP/Reverbs/HouseholderRoom.h"
#include "ProtocodusDSP/Reverbs/LongCaptureRoom.h"
#include "ProtocodusDSP/Reverbs/Room.h"
#include "ProtocodusDSP/Reverbs/StudioRoom.h"

#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <vector>

namespace protocodus::dsp::reverbs {

struct HouseholderRoomTestAccess
{
    static bool StoredTailIsZero(const HouseholderRoom& room)
    {
        for (double state : room.filterStates) if (state != 0.0) return false;
        for (const auto& line : room.lines)
            for (float sample : line) if (sample != 0.0f) return false;
        for (const auto& line : room.diffusers)
            for (float sample : line) if (sample != 0.0f) return false;
        return true;
    }
};

} // namespace protocodus::dsp::reverbs

using namespace protocodus::dsp;
using reverbs::Point;

namespace {

constexpr double kRate = 48000.0;
constexpr double kPi = 3.14159265358979323846;

double Distance(const Point& a, const Point& b)
{
    return std::sqrt((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z));
}

// The reflected path from a source to a listener by way of the point on the
// surface where the angles of incidence and reflection meet, found by
// similar triangles, against the straight line from the source's image.
void ImagesAreTheReflectedPaths()
{
    const reverbs::Room& room = reverbs::kLivingRoom;
    const Point source {1.4, 1.7, 0.35}, listener {2.1, 1.9, 0.4};
    double worst = 0.0;
    for (int surface = 0; surface < 6; ++surface)
    {
        // Each point's distance from the surface's plane, along its normal.
        auto depth = [&](const Point& p) {
            switch (surface)
            {
                case 0: return p.x;
                case 1: return room.length - p.x;
                case 2: return p.y;
                case 3: return room.width - p.y;
                case 4: return p.z;
                default: return room.height - p.z;
            }
        };
        const double t = depth(source) / (depth(source) + depth(listener));
        Point hit {source.x + t * (listener.x - source.x), source.y + t * (listener.y - source.y),
                   source.z + t * (listener.z - source.z)};
        if (surface == 0) hit.x = 0.0;
        if (surface == 1) hit.x = room.length;
        if (surface == 2) hit.y = 0.0;
        if (surface == 3) hit.y = room.width;
        if (surface == 4) hit.z = 0.0;
        if (surface == 5) hit.z = room.height;
        const double reflected = Distance(source, hit) + Distance(hit, listener);
        const Point image = reverbs::Image(room, source, surface);
        worst = std::fmax(worst, std::fabs(Distance(image, listener) - reflected));
        // The image's axis turned in the same surface points along the
        // reflected ray: from the image towards the hit point.
        const Point axis = reverbs::Turn({hit.x - source.x, hit.y - source.y, hit.z - source.z}, surface);
        const Point ray {hit.x - image.x, hit.y - image.y, hit.z - image.z};
        worst = std::fmax(worst, Distance(axis, ray));
    }
    std::printf("Image sources: within %.2g m of the reflected paths\n", worst);
    CHECK(worst < 1e-12);
}

// The time a band's energy takes to fall 60 dB, from Schroeder's backward
// integral of the impulse response, fitted from -5 to -25 dB.
double ReverberationTime(const std::vector<double>& energy)
{
    std::vector<double> remaining(energy.size() + 1, 0.0);
    for (size_t n = energy.size(); n-- > 0;)
        remaining[n] = remaining[n + 1] + energy[n];
    double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
    int count = 0;
    for (size_t n = 0; n < energy.size(); ++n)
    {
        const double level = 10.0 * std::log10(remaining[n] / remaining[0]);
        if (level <= -5.0 && level >= -25.0)
        {
            const double x = n / kRate;
            sx += x;
            sy += level;
            sxx += x * x;
            sxy += x * level;
            ++count;
        }
    }
    const double slope = (count * sxy - sx * sy) / (count * sxx - sx * sx);
    return -60.0 / slope;
}

// The diffuse field's decay in the bass (below 300 Hz) and in the octave
// about 8 kHz, against the room's 0.5 s and Sabine's 0.384 s with the air.
void DecayMeetsTheReverberationTime()
{
    auto field = std::make_unique<reverbs::DiffuseField>();
    field->Prepare(reverbs::kLivingRoom, kRate);
    filters::Biquad bassA = filters::Design(filters::Shape::LowPass, 300.0, 0.7071, 0.0, kRate), bassB = bassA;
    filters::Biquad trebleA = filters::Design(filters::Shape::BandPass, 8000.0, 1.41, 0.0, kRate), trebleB = trebleA;
    std::vector<double> bass, treble;
    for (int n = 0; n < static_cast<int>(1.5 * kRate); ++n)
    {
        double first, second;
        field->Process(n == 0 ? 1.0 : 0.0, first, second);
        const double b = bassA.Process(first), b2 = bassB.Process(second);
        const double t = trebleA.Process(first), t2 = trebleB.Process(second);
        bass.push_back(b * b + b2 * b2);
        treble.push_back(t * t + t2 * t2);
    }
    const double low = ReverberationTime(bass), high = ReverberationTime(treble);
    const reverbs::Room& room = reverbs::kLivingRoom;
    const double sabine = 24.0 * std::log(10.0) * room.Volume() /
                          (speakers::kSoundSpeed * (room.Absorption() + 4.0 * reverbs::kAirLossAt8k * room.Volume()));
    std::printf("Diffuse field decay: %.3f s in the bass (room 0.5), %.3f s at 8 kHz (Sabine with the air %.3f)\n", low,
                high, sabine);
    CHECK(std::fabs(low / 0.5 - 1.0) < 0.05);
    CHECK(std::fabs(high / sabine - 1.0) < 0.05);
}

// Noise below 300 Hz, the pressure an omni of the source's power gives 1 m
// away, against the later field's level by Sabine: (1 - a) 16 pi / R of its
// square.
void LevelMeetsSabine()
{
    auto field = std::make_unique<reverbs::DiffuseField>();
    field->Prepare(reverbs::kLivingRoom, kRate);
    filters::Biquad shape = filters::Design(filters::Shape::LowPass, 300.0, 0.7071, 0.0, kRate);
    math::Random noise(11);
    double in = 0.0, out = 0.0;
    const int settle = static_cast<int>(kRate), measured = static_cast<int>(20.0 * kRate);
    for (int n = 0; n < settle + measured; ++n)
    {
        const double x = shape.Process(noise.Bipolar());
        double first, second;
        field->Process(x, first, second);
        if (n >= settle)
        {
            in += x * x;
            out += 0.5 * (first * first + second * second);
        }
    }
    const reverbs::Room& room = reverbs::kLivingRoom;
    const double a = room.Absorption() / room.Surface();
    const double want = 10.0 * std::log10((1.0 - a) * 16.0 * kPi * (1.0 - a) / (room.Surface() * a));
    const double got = 10.0 * std::log10(out / in);
    std::printf("Diffuse field level in the bass: %.2f dB over the omni's 1 m, Sabine %.2f\n", got, want);
    CHECK(std::fabs(got - want) < 0.5);
}

// The correlation of the two outputs in a band, for white noise in.
double Correlation(reverbs::DiffuseField& field, filters::Shape shape, double hertz)
{
    field.Clear();
    filters::Biquad a = filters::Design(shape, hertz, 0.7071, 0.0, kRate), b = a;
    math::Random noise(3);
    double ab = 0.0, aa = 0.0, bb = 0.0;
    for (int n = 0; n < static_cast<int>(10.0 * kRate); ++n)
    {
        double first, second;
        field.Process(noise.Bipolar(), first, second);
        const double x = a.Process(first), y = b.Process(second);
        if (n >= static_cast<int>(kRate))
        {
            ab += x * y;
            aa += x * x;
            bb += y * y;
        }
    }
    return ab / std::sqrt(aa * bb);
}

// Microphones together hear one field; 50 cm apart (the coherence falls to
// a half at 207 Hz) they hear one under 60 Hz and two over 2 kHz, each as
// strong as the other.
void SeparationSharesTheBass()
{
    auto field = std::make_unique<reverbs::DiffuseField>();
    field->Prepare(reverbs::kLivingRoom, kRate);
    const double together = Correlation(*field, filters::Shape::HighPass, 2000.0);
    field->SetSeparation(0.5);
    const double bass = Correlation(*field, filters::Shape::LowPass, 60.0);
    const double treble = Correlation(*field, filters::Shape::HighPass, 2000.0);
    field->Clear();
    math::Random noise(5);
    double firstEnergy = 0.0, secondEnergy = 0.0;
    for (int n = 0; n < static_cast<int>(10.0 * kRate); ++n)
    {
        double first, second;
        field->Process(noise.Bipolar(), first, second);
        firstEnergy += first * first;
        secondEnergy += second * second;
    }
    const double balance = 10.0 * std::log10(secondEnergy / firstEnergy);
    std::printf("Two microphones: correlation %.3f together, 50 cm apart %.3f under 60 Hz and %.3f over 2 kHz; "
                "levels within %.2f dB\n",
                together, bass, treble, balance);
    CHECK(together > 0.999999);
    CHECK(bass > 0.9);
    CHECK(std::fabs(treble) < 0.1);
    CHECK(std::fabs(balance) < 0.5);
}

// More time to lose 60 dB must leave more energy in the late field;
// clearing a ringing church must silence both its early paths and its tail.
void ChurchDecayControlsTheTail()
{
    auto church = std::make_unique<reverbs::Church>();
    church->SetSampleRate(kRate);
    church->SetArchitecture(reverbs::Church::kArchChurch);
    church->StandPair(0, 3.0, 18.0, 4.0);
    auto tailEnergy = [&](double decaySeconds) {
        church->Set(decaySeconds, 1.0, 0.3, 1.0, 0.8);
        church->Clear();
        double energy = 0.0;
        for (int n = 0; n < 72000; ++n)
        {
            float left, right;
            const float impulse = n == 0 ? 1.0f : 0.0f;
            church->Process(impulse, impulse, left, right);
            if (n >= 48000)
                energy += static_cast<double>(left) * left + static_cast<double>(right) * right;
        }
        return energy;
    };
    const double shortTail = tailEnergy(1.0);
    const double longTail = tailEnergy(4.0);
    CHECK(std::isfinite(longTail) && shortTail > 0.0 && longTail > shortTail);
    church->Clear();
    float left, right;
    church->Process(0.0f, 0.0f, left, right);
    CHECK(left == 0.0f && right == 0.0f && church->IsResting());
}

// Isolate the late network: its first line is 2017 samples at 48 kHz.
void ChurchLateArrivalsFollowTheRate()
{
    auto church = std::make_unique<reverbs::Church>();
    church->SetArchitecture(reverbs::Church::kArchChurch);
    for (int rate : { 48000, 96000, 192000, 44100 })
    {
        church->SetSampleRate(rate);
        church->SetCharacter(0.0, 0.0, 1.0, 0.0, false);
        for (double size : { 1.0, 2.0 })
        {
            church->Set(2.0, 1.0, 0.3, size, 0.8);
            church->Clear();
            const int expected = static_cast<int>(2017.0 * (rate / 48000.0) * std::pow(size, 0.65));
            int first = -1;
            for (int n = 0; n <= expected + 1; ++n)
            {
                float left, right;
                const float impulse = n == 0 ? 1.0f : 0.0f;
                church->Process(impulse, impulse, left, right);
                if (std::fmax(std::abs(left), std::abs(right)) > 1e-8f) { first = n; break; }
            }
            CHECK(std::abs(first - expected) <= 1);
        }
    }
}

void CancellingSourcesWakeTheChurch()
{
    auto church = std::make_unique<reverbs::Church48k>();
    church->SetArchitecture(reverbs::Church48k::kArchChurch);
    church->StandPair(1, 7.0, 18.0, 4.0);
    church->SetCharacter(0.0, 1.0, 0.0, 0.0, false);
    church->Set(2.0, 1.0, 0.3, 1.0, 0.8);
    for (bool difference : { false, true })
    {
        church->Clear();
        if (difference)
        {
            // Cue a side-only source exactly when a previously active room
            // would go back to sleep. Its reflected output arrives later.
            float left, right;
            const float seed = std::numeric_limits<float>::min();
            church->Process(seed, seed, left, right);
            for (int n = 1; n < reverbs::Church48k::kLongCap; ++n)
                church->Process(0.0f, 0.0f, left, right);
            CHECK(!church->IsResting());
        }
        float sources[reverbs::Church48k::kSources - 1] {};
        double energy = 0.0;
        for (int n = 0; n < 4096; ++n)
        {
            sources[0] = n == 0 ? 1.0f : 0.0f;
            float left, right;
            church->Process(0.0f, 0.0f, left, right, difference ? nullptr : sources, difference ? sources : nullptr);
            if (n == 0) CHECK(!church->IsResting());
            energy += static_cast<double>(left) * left + static_cast<double>(right) * right;
        }
        CHECK(energy > 1.0e-5);
    }
}

void HouseholderTailReachesDigitalSilence()
{
    auto room = std::make_unique<reverbs::HouseholderRoom>();
    room->Prepare(48000.0);
    double left, right;
    for (int n = 0; n < 480000; ++n) room->Process(n == 0 ? 1.0 : 0.0, left, right);
    CHECK(left == 0.0 && right == 0.0);
    CHECK(reverbs::HouseholderRoomTestAccess::StoredTailIsZero(*room));

    auto fresh = std::make_unique<reverbs::HouseholderRoom>();
    fresh->Prepare(48000.0);
    for (int n = 0; n < 16384; ++n)
    {
        const double impulse = n == 0 ? 1.0 : 0.0;
        double expectedLeft, expectedRight;
        fresh->Process(impulse, expectedLeft, expectedRight);
        room->Process(impulse, left, right);
        CHECK(left == expectedLeft && right == expectedRight);
    }
}

// Before the 9 ms predelay and shortest 23.1 ms feedback line can return,
// a unit impulse contains only the six early taps per side.
void HouseholderEarlyReflectionsAndReset()
{
    auto room = std::make_unique<reverbs::HouseholderRoom>();
    const double ms[] = {7.3, 11.9, 14.6, 19.2, 23.8, 27.1};
    const double gain[] = {0.42, -0.33, 0.29, -0.24, 0.20, -0.16};
    for (double rate : {22050.0, 44100.0, 48000.0, 96000.0, 192000.0})
    {
        room->Prepare(rate);
        const int earlyFrames = static_cast<int>(0.032 * rate);
        std::vector<std::array<double, 2>> early(earlyFrames);
        for (int i = 0; i < 6; ++i)
        {
            early[static_cast<int>(ms[i] * 1.0e-3 * rate)][0] = gain[i];
            early[static_cast<int>((ms[i] * 1.13 + 1.1) * 1.0e-3 * rate)][1] = -gain[5 - i];
        }
        bool exact = true;
        double tailEnergy = 0.0;
        for (int n = 0; n < static_cast<int>(0.12 * rate); ++n)
        {
            double left, right;
            room->Process(n == 0 ? 1.0 : 0.0, left, right);
            if (n < earlyFrames)
                exact = exact && left == early[n][0] && right == early[n][1];
            else
                tailEnergy += left * left + right * right;
        }
        CHECK(exact);
        CHECK(tailEnergy > 0.0);
        room->Reset();
        bool silent = true;
        for (int n = 0; n < static_cast<int>(0.20 * rate); ++n)
        {
            double left, right;
            room->Process(0.0, left, right);
            silent = silent && left == 0.0 && right == 0.0;
        }
        CHECK(silent);
    }
}

// Energy and left/right cross-products from the original Aculyre and Acukoto
// impulse responses. The windows span the initial diffusion and the late tail.
void HouseholderStereoTail()
{
    auto room = std::make_unique<reverbs::HouseholderRoom>();
    room->Prepare(48000.0);
    constexpr int first[] = {4800, 14400, 24000, 48000};
    constexpr double reference[4][3] = {
        {0.0140026552552, 0.0144103457632, -0.000260868632382},
        {0.000328734298982, 0.000300534254014, 2.02868338596e-6},
        {2.30120247990e-5, 2.08106014777e-5, -7.59044035720e-8},
        {2.22259483748e-8, 2.94113105115e-8, 1.33063727406e-9}};
    int frame = 0;
    for (int window = 0; window < 4; ++window)
    {
        double energy[3]{};
        for (; frame < first[window] + 2400; ++frame)
        {
            double left, right;
            room->Process(frame == 0 ? 1.0 : 0.0, left, right);
            if (frame >= first[window])
            {
                energy[0] += left * left;
                energy[1] += right * right;
                energy[2] += left * right;
            }
        }
        // Some hosts contract multiply/adds. Allow a few float ULPs in the
        // line memories, with the energy as the scale for the cross-product.
        for (int k = 0; k < 3; ++k)
            CHECK(std::abs(energy[k] - reference[window][k]) < 3e-6 * reference[window][0]);
    }
}

// The four interpolation weights reproduce the exact receiver delay of a floor
// reflection. A full circulation at DC gives the specified 0.45 s decay.
void AcousticCaptureGeometryAndDecay()
{
    using Design = reverbs::AcousticCaptureRoomDesign;
    for (double hostRate : {44100.0, 48000.0, 96000.0, 192000.0})
    {
        const int factor = static_cast<int>(std::ceil(hostRate / Design::kMaximumRate));
        const double rate = hostRate / factor;
        const int latency = factor > 1 ? 64 : 0;
        const Design design(hostRate, rate, latency, true, true);
        const double direct = std::hypot(0.10, 0.32);
        const double floorPath = std::hypot(direct, 1.90);
        const double expected = (floorPath - direct) * rate / 343.0;
        for (const auto& arrival : {design.arrivalsLeft[0], design.arrivalsRight[0]})
        {
            double gain = 0.0, delay = 0.0;
            for (std::size_t tap = 0; tap < arrival.weights.size(); ++tap)
            {
                const double weight = arrival.weights[tap];
                gain += weight;
                delay += weight * static_cast<double>(tap);
            }
            CHECK(std::fabs(gain - 1.0) < 1.0e-7);
            CHECK(std::fabs(arrival.firstDelay + delay + latency - expected) < 1.0e-6);
        }
        for (std::size_t i = 0; i < design.lengths.size(); ++i)
        {
            const double loopGain = design.absorptionGain[i] / (1.0 - design.absorptionPole[i]);
            const double rt60 = -3.0 * design.lengths[i] / (rate * std::log10(loopGain));
            CHECK(std::fabs(rt60 - 0.45) < 1.0e-5);
        }
        const Design legacy(hostRate, rate, 0, false, false);
        CHECK(legacy.tapDelays[0] == std::lround(0.00497 * rate));
        CHECK(legacy.tapLeft[0] == 0.0973f && legacy.tapRight[0] == 0.0973f);
    }
}

// Causality at the floor image, mono symmetry of that reflection, physical
// decay, and clearing the post-reconstruction side filter on a reset.
void AcousticCaptureRendersTheRoom()
{
    auto room = std::make_unique<reverbs::AcousticCaptureRoom>();
    for (bool directional : {false, true})
    {
        constexpr double rate = 48000.0;
        room->prepareWet(rate, rate, 0, directional, true);
        const reverbs::AcousticCaptureRoomDesign design(rate, rate, 0, directional, true);
        const int first = directional ? design.arrivalsLeft[0].firstDelay : design.tapDelays[0];
        double earlyEnergy = 0.0, tailEnergy = 0.0;
        for (int frame = 0; frame < 48000; ++frame)
        {
            room->step(room->filterInput(frame == 0 ? 1.0f : 0.0f));
            const float left = room->currentLeft, right = room->currentRight;
            if (frame < first)
                CHECK(left == 0.0f && right == 0.0f);
            if (frame == first)
                CHECK(left != 0.0f && left == right);
            const double power = static_cast<double>(left) * left + static_cast<double>(right) * right;
            if (frame < 24000)
                earlyEnergy += power;
            else
                tailEnergy += power;
        }
        CHECK(earlyEnergy > 0.01 && tailEnergy > 0.0 && tailEnergy < 1e-4 * earlyEnergy);
        CHECK(room->coherentSide(1.0f) > 0.9f);
        room->resetWet();
        CHECK(room->currentLeft == 0.0f && room->currentRight == 0.0f);
        CHECK(room->coherentSide(0.0f) == 0.0f && !room->active);
    }
}

// Each real, prime-length feedback line meets both time/frequency
// constraints on the instrument's native grid, including at 4x oversampling.
void LongRoomDecayAndLifecycle()
{
    using Design = reverbs::AcousticCaptureRoomDesign;
    auto first = std::make_unique<reverbs::LongCaptureRoom>();
    auto sibling = std::make_unique<reverbs::LongCaptureRoom>();
    for (double rate : {22050.0, 44100.0, 48000.0, 64001.0, 96000.0, 192000.0})
    {
        const Design d(rate, rate, 0, true, true, Design::Decay::Long);
        for (std::size_t line = 0; line < d.lengths.size(); ++line)
        {
            const double pole = d.absorptionPole[line];
            const double gain = d.absorptionGain[line];
            const auto time = [&](double frequency) {
                const double magnitude = gain / std::sqrt(1.0 - 2.0 * pole
                    * std::cos(2.0 * Design::kPi * frequency / rate) + pole * pole);
                return -3.0 * d.lengths[line] / (rate * std::log10(magnitude));
            };
            CHECK(std::abs(time(0.0) - 1.1) < 3e-5);
            CHECK(std::abs(time(4000.0) - 0.45) < 1e-5);
        }
        // A shorter grid must never clip the longest 41.3 ms line at 192 kHz.
        CHECK(std::abs(d.lengths.back() / rate - 0.0413) < 0.0003);
        first->Prepare(rate);
        sibling->Prepare(rate, first.get());
        double energy = 0.0;
        for (int pass = 0; pass < 2; ++pass)
        {
            if (pass) { first->Reset(); sibling->Prepare(rate); }
            for (int i = 0; i < static_cast<int>(0.12 * rate); ++i)
            {
                double left, right, otherLeft, otherRight;
                const double input = i == 0 ? 1.0 : 0.0;
                first->Process(input, left, right);
                sibling->Process(input, otherLeft, otherRight);
                CHECK(left == otherLeft && right == otherRight);
                energy += left * left + right * right;
            }
        }
        CHECK(energy > 0.01 && std::isfinite(energy));
    }
}

void ConcertHallGeometryAndReflectionPaths()
{
    using C = reverbs::ConcertHallConstants;
    using G = reverbs::ConcertHallGeometry;

    const G::Vec3 source { 0.0, 0.0, 0.0 };
    const G::Vec3 micPos { 1.5, 0.35, 0.25 };
    const G::Vec3 micAxis { -0.866, -0.50, -0.15 };

    for (double rate : { 48000.0, 192000.0 })
    {
        const G::HallBox box = G::MakeDefaultHallBox(0.75f);
        const G::EarlyTapSet taps = G::ComputeReflections(
            box, source, micPos, micAxis, 0.35, 0.75f, rate, C::kEarlyCapacity48k * 4 - 2);

        const double direct = std::sqrt(
            (source.x - micPos.x) * (source.x - micPos.x)
            + (source.y - micPos.y) * (source.y - micPos.y)
            + (source.z - micPos.z) * (source.z - micPos.z));

        // Independent image coordinates for all 5 primary walls.
        const G::Vec3 primaryImages[5] {
            { -2.0 * box.behind - source.x, source.y, source.z },
            { 2.0 * box.beyond - source.x, source.y, source.z },
            { source.x, 2.0 * box.lowSide - source.y, source.z },
            { source.x, 2.0 * box.highSide - source.y, source.z },
            { source.x, source.y, 2.0 * box.ceiling - source.z }
        };
        for (int w = 0; w < 5; ++w)
        {
            const double path = std::sqrt(
                (primaryImages[w].x - micPos.x) * (primaryImages[w].x - micPos.x)
                + (primaryImages[w].y - micPos.y) * (primaryImages[w].y - micPos.y)
                + (primaryImages[w].z - micPos.z) * (primaryImages[w].z - micPos.z));
            const double expectedDelay = (path - direct) * rate / C::kSoundSpeed;
            CHECK(std::fabs(taps.delaySamples[static_cast<std::size_t>(w)] - expectedDelay) < 1.0e-6);
            CHECK(taps.gain[static_cast<std::size_t>(w)] > 0.0
                  && taps.gain[static_cast<std::size_t>(w)] <= C::kEarlyWallCap + 1.0e-12);
        }

        // Overhead stage canopy and 2nd-order bounces active at size = 0.75.
        CHECK(taps.delaySamples[5] > 0.0 && taps.gain[5] > 0.0 && taps.gain[5] <= C::kEarlyWallCap + 1.0e-12);
        for (int j = 6; j < C::kEarlyReflections; ++j)
        {
            CHECK(taps.delaySamples[static_cast<std::size_t>(j)] > 0.0);
            CHECK(taps.gain[static_cast<std::size_t>(j)] > 0.0
                  && taps.gain[static_cast<std::size_t>(j)] <= C::kEarlyWallCap + 1.0e-12);
        }

        // Stage canopy and 2nd-order bounces are muted for compact studio size <= 0.25.
        const G::HallBox smallBox = G::MakeDefaultHallBox(0.25f);
        const G::EarlyTapSet smallTaps = G::ComputeReflections(
            smallBox, source, micPos, micAxis, 0.35, 0.25f, rate, C::kEarlyCapacity48k * 4 - 2);
        for (int j = 5; j < C::kEarlyReflections; ++j)
            CHECK(smallTaps.gain[static_cast<std::size_t>(j)] == 0.0);

        // Canopy does not reflect downward to a listener positioned above canopyHeight.
        const G::Vec3 aboveCanopyMic { 2.0, 0.0, box.canopyHeight + 0.5 };
        const G::EarlyTapSet highTaps = G::ComputeReflections(
            box, source, aboveCanopyMic, micAxis, 0.35, 0.75f, rate, C::kEarlyCapacity48k * 4 - 2);
        CHECK(highTaps.gain[5] == 0.0);
    }
}

void ConcertHallDecayAndSampleRates()
{
    using C = reverbs::ConcertHallConstants;

    // Exact golden-ratio RT60 law: 0.89 * phi^(4 * size - 2).
    const double phi = 0.5 * (1.0 + std::sqrt(5.0));
    CHECK(std::fabs(C::ReverberationTimeSeconds(0.0f) - 0.89 * std::pow(phi, -2.0)) < 1.0e-7);
    CHECK(std::fabs(C::ReverberationTimeSeconds(0.5f) - 0.89) < 1.0e-9);
    CHECK(std::fabs(C::ReverberationTimeSeconds(1.0f) - 0.89 * std::pow(phi, 2.0)) < 1.0e-7);

    auto checkDesignAtRate = [&](double rate, int multiple, float size) {
        reverbs::ConcertHallDesign d;
        d.Prepare(rate, multiple);
        d.SetSize(size, false);
        const double targetRt60 = C::ReverberationTimeSeconds(size);
        for (int k = 0; k < C::kLines; ++k)
        {
            const std::size_t ks = static_cast<std::size_t>(k);
            // Air shelf DC gain matches b0 + b1 with 1 + a1 denominator.
            const double lowGain = (d.b0[ks] + d.b1[ks]) / (1.0 + static_cast<double>(d.airA1));
            const int innerExtra = C::HasInnerDiffuser(k) ? d.innerDiffDelay[ks >> 2] : 0;
            const double pass = static_cast<double>(d.delay[ks] + innerExtra) / rate;
            const double rt60 = -3.0 * pass / std::log10(lowGain);
            CHECK(std::fabs(rt60 - targetRt60) < 1.0e-5);
        }
    };

    for (double rate : { 44100.0, 48000.0, 96000.0, 192000.0 })
        for (float size : { 0.0f, 0.5f, 1.0f })
            checkDesignAtRate(rate, 4, size);

    for (double rate : { 44100.0, 48000.0 })
        for (float size : { 0.0f, 0.5f, 1.0f })
            checkDesignAtRate(rate, 1, size);

    // Measure impulse decay across size settings and sample rates.
    auto hall = std::make_unique<reverbs::ConcertHall>();
    double prevTailEnergy = 0.0;
    for (float size : { 0.0f, 0.5f, 1.0f })
    {
        constexpr double rate = 48000.0;
        hall->Prepare(rate);
        hall->SetSize(size, false);
        constexpr int total = 48000;
        std::vector<float> in(total, 0.0f);
        std::vector<float> outL(total, 0.0f), outR(total, 0.0f);
        in[0] = 1.0f;
        hall->ProcessBlock(in.data(), in.data(), outL.data(), outR.data(), total);

        double tailEnergy = 0.0;
        for (int i = 12000; i < total; ++i)
        {
            const std::size_t is = static_cast<std::size_t>(i);
            CHECK(std::isfinite(outL[is]) && std::isfinite(outR[is]));
            tailEnergy += static_cast<double>(outL[is]) * outL[is]
                        + static_cast<double>(outR[is]) * outR[is];
        }
        CHECK(tailEnergy > prevTailEnergy);
        prevTailEnergy = tailEnergy;
    }

    // Cross-rate level consistency at Size = 0.5 between 48 kHz and 192 kHz
    // using a bandlimited 20 ms 500 Hz Hann-windowed burst.
    double rms48 = 0.0, rms192 = 0.0;
    for (double rate : { 48000.0, 192000.0 })
    {
        hall->Prepare(rate);
        hall->SetSize(0.5f, false);
        const int total = static_cast<int>(0.4 * rate);
        const int burst = static_cast<int>(0.02 * rate);
        const int start = static_cast<int>(0.08 * rate);
        std::vector<float> in(static_cast<std::size_t>(total), 0.0f);
        std::vector<float> outL(static_cast<std::size_t>(total), 0.0f);
        std::vector<float> outR(static_cast<std::size_t>(total), 0.0f);
        constexpr double kTwoPi = 6.28318530717958647693;
        for (int i = 0; i < burst; ++i)
        {
            const double t = static_cast<double>(i) / rate;
            const double win = 0.5 * (1.0 - std::cos(kTwoPi * static_cast<double>(i) / static_cast<double>(burst)));
            in[static_cast<std::size_t>(i)] = static_cast<float>(win * std::sin(kTwoPi * 500.0 * t));
        }
        hall->ProcessBlock(in.data(), in.data(), outL.data(), outR.data(), total);
        double sumSq = 0.0;
        for (int i = start; i < total; ++i)
        {
            const std::size_t is = static_cast<std::size_t>(i);
            sumSq += static_cast<double>(outL[is]) * outL[is] + static_cast<double>(outR[is]) * outR[is];
        }
        const double meanSq = sumSq / static_cast<double>(total - start);
        if (rate == 48000.0) rms48 = meanSq;
        else rms192 = meanSq;
    }
    const double levelRatioDb = 10.0 * std::log10(rms192 / rms48);
    CHECK(std::fabs(levelRatioDb) < 1.0);
}

void ConcertHallBufferSplitAndGlideInvariance()
{
    auto refHall = std::make_unique<reverbs::ConcertHall>();
    auto splitHall = std::make_unique<reverbs::ConcertHall>();
    auto inplaceHall = std::make_unique<reverbs::ConcertHall>();

    for (double rate : { 48000.0, 192000.0 })
    {
        const int total = static_cast<int>(0.22 * rate);
        std::vector<float> inL(static_cast<std::size_t>(total));
        std::vector<float> inR(static_cast<std::size_t>(total));
        math::Random rng(1234567u);
        for (int i = 0; i < total; ++i)
        {
            const std::size_t is = static_cast<std::size_t>(i);
            inL[is] = (i < 512) ? static_cast<float>(0.25 * rng.Bipolar()) : 0.0f;
            inR[is] = (i < 512) ? static_cast<float>(0.25 * rng.Bipolar()) : 0.0f;
        }

        std::vector<float> refL(static_cast<std::size_t>(total));
        std::vector<float> refR(static_cast<std::size_t>(total));
        std::vector<float> splitL(static_cast<std::size_t>(total));
        std::vector<float> splitR(static_cast<std::size_t>(total));
        std::vector<float> inpL = inL;
        std::vector<float> inpR = inR;

        auto runPair = [&](float fromSize, float toSize) {
            refHall->Prepare(rate);
            refHall->SetSize(fromSize, false);
            splitHall->Prepare(rate);
            splitHall->SetSize(fromSize, false);
            inplaceHall->Prepare(rate);
            inplaceHall->SetSize(fromSize, false);

            // Trigger live glide across buffer splits.
            refHall->SetSize(toSize, true);
            splitHall->SetSize(toSize, true);
            inplaceHall->SetSize(toSize, true);
            CHECK(refHall->IsGliding());

            refHall->ProcessBlock(inL.data(), inR.data(), refL.data(), refR.data(), total);

            constexpr int pattern[] { 1, 7, 13, 31, 64, 129 };
            int pos = 0, p = 0;
            while (pos < total)
            {
                const int n = std::min(total - pos, pattern[p % 6]);
                splitHall->ProcessBlock(inL.data() + pos, inR.data() + pos,
                                        splitL.data() + pos, splitR.data() + pos, n);
                inplaceHall->ProcessBlock(inpL.data() + pos, inpR.data() + pos,
                                          inpL.data() + pos, inpR.data() + pos, n);
                pos += n;
                ++p;
            }

            CHECK(!refHall->IsGliding());
            CHECK(!splitHall->IsGliding());

            float maxDiff = 0.0f;
            float maxInplaceDiff = 0.0f;
            for (int i = 0; i < total; ++i)
            {
                const std::size_t is = static_cast<std::size_t>(i);
                CHECK(std::isfinite(refL[is]) && std::isfinite(refR[is]));
                CHECK(std::fabs(refL[is]) < 4.0f && std::fabs(refR[is]) < 4.0f);
                maxDiff = std::fmax(maxDiff, std::fabs(refL[is] - splitL[is]));
                maxDiff = std::fmax(maxDiff, std::fabs(refR[is] - splitR[is]));
                maxInplaceDiff = std::fmax(maxInplaceDiff, std::fabs(refL[is] - inpL[is]));
                maxInplaceDiff = std::fmax(maxInplaceDiff, std::fabs(refR[is] - inpR[is]));
            }
            CHECK(maxDiff == 0.0f);
            CHECK(maxInplaceDiff == 0.0f);
        };

        runPair(0.9f, 0.0f);
        inpL = inL;
        inpR = inR;
        runPair(0.0f, 1.0f);
    }
}

void ConcertHallStereoBalanceAndWalshOrthogonality()
{
    using C = reverbs::ConcertHallConstants;

    // Keyra's 5 microphone Walsh rows must remain pairwise orthogonal and
    // orthogonal to the tank input rows (1 and 3).
    constexpr int rows[] { 1, 3, 2, 6, 4, 8, 15 };
    for (std::size_t a = 0; a < 7; ++a)
    {
        for (std::size_t b = a + 1; b < 7; ++b)
        {
            double dotL = 0.0, dotR = 0.0;
            for (int p = 0; p < C::kLines / 2; ++p)
            {
                const int kL = 2 * p + (p & 1);
                const int kR = 2 * p + ((p & 1) ^ 1);
                dotL += C::WalshSign(rows[a], kL) * C::WalshSign(rows[b], kL);
                dotR += C::WalshSign(rows[a], kR) * C::WalshSign(rows[b], kR);
            }
            CHECK(dotL == 0.0 && dotR == 0.0);
        }
    }

    auto hall = std::make_unique<reverbs::ConcertHall48k>();
    hall->Prepare(48000.0);
    hall->SetSize(0.5f, false);

    constexpr int n = 24000;
    std::vector<float> in(n, 0.0f), outL(n, 0.0f), outR(n, 0.0f);
    in[0] = 1.0f;
    hall->ProcessBlock(in.data(), outL.data(), outR.data(), n);

    double sumL2 = 0.0, sumR2 = 0.0, cross = 0.0;
    for (int i = 0; i < n; ++i)
    {
        const std::size_t is = static_cast<std::size_t>(i);
        const double l = outL[is];
        const double r = outR[is];
        sumL2 += l * l;
        sumR2 += r * r;
        cross += l * r;
    }
    CHECK(sumL2 > 0.01 && sumR2 > 0.01);
    const double lrDb = std::fabs(10.0 * std::log10(sumL2 / sumR2));
    const double corr = cross / std::sqrt(sumL2 * sumR2);
    CHECK(lrDb < 0.5);
    CHECK(std::fabs(corr) < 0.35);

    // Reset reproducibility check (exact bit-for-bit repeat).
    std::vector<float> outL2(n, 0.0f), outR2(n, 0.0f);
    hall->Reset();
    hall->ProcessBlock(in.data(), outL2.data(), outR2.data(), n);
    float resetDiff = 0.0f;
    for (int i = 0; i < n; ++i)
    {
        const std::size_t is = static_cast<std::size_t>(i);
        resetDiff = std::fmax(resetDiff, std::fabs(outL[is] - outL2[is]));
        resetDiff = std::fmax(resetDiff, std::fabs(outR[is] - outR2[is]));
    }
    CHECK(resetDiff == 0.0f);

    // Verify CopyBlockFrom produces identical subsequent blocks across cloned tanks.
    reverbs::ConcertHallDesign design;
    design.Prepare(48000.0, 1);
    auto tankA = std::make_unique<reverbs::ConcertHallTankState<1>>();
    auto tankB = std::make_unique<reverbs::ConcertHallTankState<1>>();
    float aL[C::kMaxChunk] {}, aR[C::kMaxChunk] {};
    float bL[C::kMaxChunk] {}, bR[C::kMaxChunk] {};
    const typename reverbs::ConcertHallTankState<1>::TankTap tapA { 2, aL, aR };
    const typename reverbs::ConcertHallTankState<1>::TankTap tapB { 2, bL, bR };
    for (int block = 0; block < 16; ++block)
    {
        float exc[C::kMaxChunk] {};
        if (block == 0) exc[0] = 1.0f;
        tankA->ProcessChunk(design, exc, exc, nullptr, &tapA, 1, C::kMaxChunk);
        if (block < 8)
            tankB->CopyBlockFrom(*tankA, design, C::kMaxChunk);
        else
            tankB->ProcessChunk(design, exc, exc, nullptr, &tapB, 1, C::kMaxChunk);
        design.AdvanceBlock(C::kMaxChunk);
        if (block >= 8)
        {
            for (int s = 0; s < C::kMaxChunk; ++s)
                CHECK(aL[s] == bL[s] && aR[s] == bR[s]);
        }
    }
}

void DiffuseRoomScatterAbsorptionAndDecay()
{
    static_assert(alignof(reverbs::CayleyScatter<8>) <= 8, "CayleyScatter alignment > 8");
    static_assert(alignof(reverbs::AbsorptionFilter) <= 8, "AbsorptionFilter alignment > 8");
    static_assert(alignof(reverbs::AbsorptionPair<4, 1>) <= 8, "AbsorptionPair alignment > 8");
    static_assert(alignof(reverbs::DiffuseRoomConfig) <= 8, "DiffuseRoomConfig alignment > 8");
    static_assert(alignof(reverbs::DiffuseRoom) <= 8, "DiffuseRoom alignment > 8");

    // 1. CayleyScatter unitarity (c^2 + s^2 = 1) and exact energy preservation.
    {
        reverbs::CayleyScatter<6> scatter;
        scatter.Configure(48000.0, 42u, 0.02, 1.0, 2.0);
        const std::array<std::array<int, 2>, 6> pairs {{
            {{0, 3}}, {{1, 6}}, {{2, 9}}, {{4, 7}}, {{5, 10}}, {{8, 11}}
        }};
        std::array<double, 12> vec {};
        for (int i = 0; i < 12; ++i)
            vec[static_cast<std::size_t>(i)] = 0.25 * std::sin(0.7 * (i + 1));
        double e0 = 0.0;
        for (double v : vec) e0 += v * v;

        for (int step = 0; step < 64; ++step)
        {
            const auto coeffs = scatter.Next();
            for (const auto& r : coeffs)
                CHECK(std::fabs((r.cosine * r.cosine + r.sine * r.sine) - 1.0) < 1.0e-15);
            reverbs::CayleyScatter<6>::Apply(vec.data(), pairs, coeffs);
            double e1 = 0.0;
            for (double v : vec) e1 += v * v;
            CHECK(std::fabs(e1 - e0) < 1.0e-13);
        }
    }

    // 2. AbsorptionFilter and AbsorptionPair<4, 1> match Jot's rule at all 4 anchors.
    {
        const double anchors[4] { 125.0, 500.0, 2000.0, 8000.0 };
        const double rt60[4] { 1.4, 1.1, 0.75, 0.42 };
        const double lineSecA = 0.041;
        const double lineSecB = 0.067;

        reverbs::AbsorptionFilter fA, fB;
        fA.Prepare(48000.0, anchors, 4, 1);
        fB.Prepare(48000.0, anchors, 4, 1);
        fA.Design(lineSecA, rt60);
        fB.Design(lineSecB, rt60);
        for (int k = 0; k < 4; ++k)
        {
            const double wantA = std::pow(10.0, -3.0 * lineSecA / rt60[k]);
            const double wantB = std::pow(10.0, -3.0 * lineSecB / rt60[k]);
            CHECK(std::fabs(fA.MagnitudeAt(anchors[k]) / wantA - 1.0) < 0.02);
            CHECK(std::fabs(fB.MagnitudeAt(anchors[k]) / wantB - 1.0) < 0.02);
        }

        reverbs::AbsorptionPair<4, 1> pair;
        pair.Prepare(48000.0, anchors);
        (void)pair.Design(lineSecA, lineSecB, rt60);
        for (int n = 0; n < 128; ++n)
        {
            const double xa = std::sin(0.13 * n);
            const double xb = std::cos(0.29 * n);
            const math::Double2 yp = pair.Process(math::Double2::Of(xa, xb));
            CHECK(std::fabs(yp[0] - fA.Process(xa)) < 1.0e-14);
            CHECK(std::fabs(yp[1] - fB.Process(xb)) < 1.0e-14);
        }
    }

    // 3. DiffuseRoom impulse decay, RT60 frequency shaping, zero-input sleep, and O(1) Reset().
    {
        auto room = std::make_unique<reverbs::DiffuseRoom>();
        reverbs::DiffuseRoomConfig cfg;
        cfg.rt60 = 0.90;
        cfg.trebleShare = 0.30;
        cfg.width = 0.75;
        room->Prepare(cfg, kRate);
        CHECK(room->IsResting());

        constexpr int nSamples = 72000; // 1.5 s @ 48 kHz
        std::vector<double> irL(nSamples, 0.0), irR(nSamples, 0.0);
        for (int n = 0; n < nSamples; ++n)
        {
            const double in = (n == 0) ? 1.0 : 0.0;
            room->Process(in, in, irL[static_cast<std::size_t>(n)], irR[static_cast<std::size_t>(n)]);
        }

        // Low-band vs high-band RT60 using 2nd-order bandpass filters.
        auto measureBandRt60 = [&](double centerHz) {
            const filters::Biquad bp = filters::Design(filters::Shape::BandPass, centerHz, 1.4, 0.0, kRate);
            filters::Biquad f = bp;
            std::vector<double> energy(nSamples, 0.0);
            for (int n = 0; n < nSamples; ++n)
            {
                const double s = f.Process(irL[static_cast<std::size_t>(n)]);
                energy[static_cast<std::size_t>(n)] = s * s;
            }
            return ReverberationTime(energy);
        };
        const double rtLow = measureBandRt60(250.0);
        const double rtHigh = measureBandRt60(5000.0);
        CHECK(rtLow > 0.65 && rtLow < 1.15);
        CHECK(rtHigh > 0.20 && rtHigh < rtLow * 0.85);

        // Tail energy decays monotonically across long silence and enters resting sleep.
        double tailStartEnergy = 0.0, tailEndEnergy = 0.0;
        for (int n = 4800; n < 9600; ++n)
            tailStartEnergy += irL[static_cast<std::size_t>(n)] * irL[static_cast<std::size_t>(n)];
        for (int n = nSamples - 4800; n < nSamples; ++n)
            tailEndEnergy += irL[static_cast<std::size_t>(n)] * irL[static_cast<std::size_t>(n)];
        CHECK(tailEndEnergy < tailStartEnergy * 1.0e-4);

        // Continue feeding silence until resting state is reached (~11 s at rt60 = 0.85 s for -758 dB float floor + ring).
        for (int n = 0; n < 720000 && !room->IsResting(); ++n)
        {
            double l = 0.0, r = 0.0;
            room->Process(0.0, 0.0, l, r);
        }
        CHECK(room->IsResting());
        double restL = 1.0, restR = 1.0;
        room->Process(0.0, 0.0, restL, restR);
        CHECK(restL == 0.0 && restR == 0.0);

        // O(1) Reset() gives bit-for-bit identical impulse response.
        room->Reset();
        CHECK(room->IsResting());
        for (int n = 0; n < 4096; ++n)
        {
            double l = 0.0, r = 0.0;
            const double in = (n == 0) ? 1.0 : 0.0;
            room->Process(in, in, l, r);
            CHECK(l == irL[static_cast<std::size_t>(n)]);
            CHECK(r == irR[static_cast<std::size_t>(n)]);
        }
    }

    // 4. Rate scaling consistency (44.1 kHz vs 96 kHz), multi-anchor + Cayley + ear coherence.
    {
        auto measureRateRt60 = [](double fs) {
            auto r = std::make_unique<reverbs::DiffuseRoom>();
            reverbs::DiffuseRoomConfig cfg;
            cfg.rt60 = 0.85;
            cfg.trebleShare = 0.35;
            cfg.scatterDepth = 0.5;
            cfg.earCoherenceHz = 350.0;
            cfg.useMultiAnchor = true;
            cfg.anchorRt60 = { 0.95, 0.85, 0.65, 0.40 };
            r->Prepare(cfg, fs);

            const int total = static_cast<int>(1.2 * fs);
            const filters::Biquad bp = filters::Design(filters::Shape::BandPass, 500.0, 1.4, 0.0, fs);
            filters::Biquad f = bp;
            std::vector<double> energy(static_cast<std::size_t>(total), 0.0);
            double lowCorrSum = 0.0, lowL2 = 0.0, lowR2 = 0.0;
            double highCorrSum = 0.0, highL2 = 0.0, highR2 = 0.0;
            filters::Biquad loL = filters::Design(filters::Shape::LowPass, 200.0, 0.707, 0.0, fs);
            filters::Biquad loR = loL;
            filters::Biquad hiL = filters::Design(filters::Shape::HighPass, 2500.0, 0.707, 0.0, fs);
            filters::Biquad hiR = hiL;

            for (int n = 0; n < total; ++n)
            {
                double outL = 0.0, outR = 0.0;
                const double in = (n == 0) ? 1.0 : 0.0;
                r->Process(in, in, outL, outR);
                const double band = f.Process(outL);
                energy[static_cast<std::size_t>(n)] = band * band;

                const double ll = loL.Process(outL), lr = loR.Process(outR);
                const double hl = hiL.Process(outL), hr = hiR.Process(outR);
                lowCorrSum += ll * lr;
                lowL2 += ll * ll;
                lowR2 += lr * lr;
                highCorrSum += hl * hr;
                highL2 += hl * hl;
                highR2 += hr * hr;
            }
            const double lowCorr = lowCorrSum / std::sqrt(lowL2 * lowR2);
            const double highCorr = highCorrSum / std::sqrt(highL2 * highR2);
            CHECK(lowCorr > 0.75);
            CHECK(std::fabs(highCorr) < lowCorr);

            // Schroeder backward integral at native rate fs.
            std::vector<double> rem(energy.size() + 1, 0.0);
            for (std::size_t n = energy.size(); n-- > 0;)
                rem[n] = rem[n + 1] + energy[n];
            double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
            int count = 0;
            for (std::size_t n = 0; n < energy.size(); ++n)
            {
                const double level = 10.0 * std::log10(rem[n] / rem[0]);
                if (level <= -5.0 && level >= -25.0)
                {
                    const double t = static_cast<double>(n) / fs;
                    sx += t;
                    sy += level;
                    sxx += t * t;
                    sxy += t * level;
                    ++count;
                }
            }
            const double slope = (count * sxy - sx * sy) / (count * sxx - sx * sx);
            return -60.0 / slope;
        };

        const double rt44 = measureRateRt60(44100.0);
        const double rt96 = measureRateRt60(96000.0);
        CHECK(rt44 > 0.55 && rt44 < 1.15);
        CHECK(rt96 > 0.55 && rt96 < 1.15);
        CHECK(std::fabs(rt44 - rt96) < 0.25);
    }
}

} // namespace

int main()
{
    ImagesAreTheReflectedPaths();
    DecayMeetsTheReverberationTime();
    LevelMeetsSabine();
    SeparationSharesTheBass();
    ChurchDecayControlsTheTail();
    ChurchLateArrivalsFollowTheRate();
    CancellingSourcesWakeTheChurch();
    HouseholderTailReachesDigitalSilence();
    AcousticCaptureGeometryAndDecay();
    AcousticCaptureRendersTheRoom();
    LongRoomDecayAndLifecycle();
    HouseholderEarlyReflectionsAndReset();
    HouseholderStereoTail();
    ConcertHallGeometryAndReflectionPaths();
    ConcertHallDecayAndSampleRates();
    ConcertHallBufferSplitAndGlideInvariance();
    ConcertHallStereoBalanceAndWalshOrthogonality();
    DiffuseRoomScatterAbsorptionAndDecay();
    return protocodus::dsp::testing::Finish("ProtocodusDSP.Reverbs");
}
