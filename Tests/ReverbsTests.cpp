// ProtocodusDSP.Reverbs: the studio room's image sources against the
// reflected path's geometry, and its diffuse field against Sabine: the
// reverberation time in the bass and at 8 kHz, the steady level in the
// bass, and two microphones' fields against the diffuse field's coherence.

#include "Check.h"

#include "ProtocodusDSP/Filters/Biquad.h"
#include "ProtocodusDSP/Math/Random.h"
#include "ProtocodusDSP/Reverbs/AcousticCaptureRoom.h"
#include "ProtocodusDSP/Reverbs/AirAbsorption.h"
#include "ProtocodusDSP/Reverbs/Church.h"
#include "ProtocodusDSP/Reverbs/ConcertHall.h"
#include "ProtocodusDSP/Reverbs/EarlyReflectionScatter.h"
#include "ProtocodusDSP/Reverbs/HouseholderRoom.h"
#include "ProtocodusDSP/Reverbs/LongCaptureRoom.h"
#include "ProtocodusDSP/Reverbs/ParaunitaryScatter.h"
#include "ProtocodusDSP/Reverbs/RamanujanMesh.h"
#include "ProtocodusDSP/Reverbs/Room.h"
#include "ProtocodusDSP/Reverbs/ShimmerFdn.h"
#include "ProtocodusDSP/Reverbs/SpringReverb.h"
#include "ProtocodusDSP/Reverbs/StudioRoom.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <memory>
#include <vector>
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

    static void DisableFeedback(HouseholderRoom& room)
    {
        room.gains.fill(0.0);
    }

    static double LastWrittenLine(const HouseholderRoom& room, std::size_t line)
    {
        const int writeIdx = (room.position - 1) & (HouseholderRoom::capacity - 1);
        return static_cast<double>(room.lines[line][static_cast<std::size_t>(writeIdx)]);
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
double ReverberationTime(const std::vector<double>& energy, double rate = kRate)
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
            const double x = n / rate;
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

// Two identical rooms differ only in their initial mic separation.
// After coincidence, opening the pair again must not restore a sample
// from before the microphones met.
void CoincidentMicrophones()
{
    auto a = std::make_unique<reverbs::DiffuseField>();
    auto b = std::make_unique<reverbs::DiffuseField>();
    a->Prepare(reverbs::kLivingRoom, kRate);
    b->Prepare(reverbs::kLivingRoom, kRate);
    a->SetSeparation(0.12);
    double stale = 0.0, firstDifference = 0.0;
    for (int i = 0; i < 8192; ++i)
    {
        if (i == 6000)
            a->SetSeparation(0.0);
        if (i == 7000)
        {
            a->SetSeparation(0.4);
            b->SetSeparation(0.4);
        }
        double l, r, cl, cr;
        const double v = 0.01 * std::sin(2.0 * kPi * i * 220.0 / kRate);
        a->Process(v, l, r);
        b->Process(v, cl, cr);
        if (i < 6000)
            firstDifference = std::max(firstDifference, std::fabs(r - cr));
        else
            stale = std::max(stale, std::fabs(r - cr));
    }
    std::printf("Coupling difference %.6g, stale %.6g\n", firstDifference, stale);
    CHECK(firstDifference > 0.0 && stale == 0.0);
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
    room->SetUseComplementaryDiffuser(false);
    room->SetUseParaunitaryScatter(false);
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

// Reference the two streaming rings against direct, chronological convolution
// around a separate wet core. Each factor covers every reconstruction phase.
void MultirateCaptureConversion()
{
    using Room = reverbs::MultirateCaptureRoom;
    static_assert(alignof(Room) <= 8);
    auto room = std::make_unique<Room>();
    auto grid = std::make_unique<reverbs::AcousticCaptureRoom>();
    for (int factor = 1; factor <= 12; ++factor)
    {
        const double host = factor * 64000.0;
        const bool directional = factor % 2 == 0;
        room->Prepare(host, directional, true);
        CHECK(room->Decimation() == factor);
        grid->prepareWet(host, 64000.0, factor > 1 ? 64 : 0, directional, true);
        const int half = factor > 1 ? 32 * factor : 0;
        std::vector<double> kernel(2 * half + 1, 1.0);
        if (half)
        {
            double total = 0.0;
            for (int i = -half; i <= half; ++i)
            {
                const double angle = kPi * i / half;
                const double window = 0.42 + 0.5 * std::cos(angle) + 0.08 * std::cos(2.0 * angle);
                const double x = kPi * i * 0.875 / factor;
                kernel[half + i] = window * (i == 0 ? 1.0 : std::sin(x) / x);
                total += kernel[half + i];
            }
            for (auto& h : kernel)
                h /= total;
        }
        constexpr int count = 1024;
        std::vector<float> input(count * factor);
        std::vector<double> left(count), right(count);
        double peak = 0.0, error = 0.0;
        for (int n = 0; n < count * factor; ++n)
        {
            input[n] = static_cast<float>(std::cos(n * 0.17) + 0.25 * std::sin(n * 1.8));
            const int frame = n / factor;
            if (n % factor == 0)
            {
                double sum = 0.0;
                for (int lag = 0; lag <= 2 * half && lag <= n; ++lag)
                    sum += kernel[lag] * input[n - lag];
                grid->step(grid->filterInput(static_cast<float>(sum)));
                left[frame] = grid->currentLeft;
                right[frame] = grid->currentRight;
            }
            double l = 0.0, r = 0.0, weight = 0.0;
            for (int lag = n % factor; lag <= 2 * half; lag += factor)
            {
                weight += kernel[lag];
                if (lag > n) continue;
                l += kernel[lag] * left[(n - lag) / factor];
                r += kernel[lag] * right[(n - lag) / factor];
            }
            float actualL, actualR;
            room->Process(input[n], actualL, actualR);
            CHECK(std::isfinite(actualL) && std::isfinite(actualR));
            peak = std::max(peak, std::abs(l / weight));
            error = std::max({error, std::abs(l / weight - actualL), std::abs(r / weight - actualR)});
        }
        CHECK(peak > 0.001);
        CHECK(error < 2.0e-6); // The streaming converter stores rounded float coefficients.
    }

    // Reprepare a live converter in legacy mode, then reset mid-phase.
    room->Prepare(96000.0, false, false);
    grid->prepareWet(96000.0, 48000.0, 0, false, false);
    float older = 0.0f;
    for (int frame = 0; frame < 1000; ++frame)
    {
        const float input = frame == 0 ? 1.0f : 0.0f;
        const float previous = grid->currentLeft;
        float l, r;
        room->Process(input, l, r);
        // Even at unit weight the subtract and add round separately.
        CHECK(l == older + (previous - older));
        older = previous;
        const float first = grid->filterInput(input);
        grid->step(0.5f * (first + grid->filterInput(0.0f)));
        room->Process(0.0f, l, r);
        CHECK(l == previous + 0.5f * (grid->currentLeft - previous));
    }
    float l, r;
    room->Process(1.0f, l, r);
    room->Reset();
    room->Process(0.0f, l, r);
    CHECK(!room->active && l == 0.0f && r == 0.0f);
    room->Prepare(900000.0, true, true);
    CHECK(room->Decimation() == 12);
    room->Prepare(std::numeric_limits<double>::quiet_NaN());
    CHECK(room->Decimation() == 1);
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

void ConcertHallDiffuserEchoesStayApart()
{
    // An echo through two diffuser stages must not land on one through a third:
    // golden-ratio delays (2.1, 3.4, 5.5, 8.9 ms) do exactly that, twice. 0.15 ms
    // is a little over one slot of the eighth-millisecond grid the hall's echo
    // density is counted on.
    using C = reverbs::ConcertHallConstants;
    const auto& d = C::kDiffuserSeconds;
    for (std::size_t i = 0; i < d.size(); ++i)
    {
        for (std::size_t j = i + 1; j < d.size(); ++j)
        {
            for (std::size_t k = 0; k < d.size(); ++k)
            {
                if (k != i && k != j)
                    CHECK(std::fabs(d[i] + d[j] - d[k]) > 0.15e-3);
            }
        }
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

void SinglePrecisionScattering()
{
    using Scatter = reverbs::CayleyScatter<6, float>;
    static_assert(alignof(Scatter) <= 8);
    static_assert(sizeof(Scatter::Coefficients) == 12 * sizeof(float));
    const std::array<std::array<int, 2>, 6> pairs {{
        {{0, 3}}, {{1, 6}}, {{2, 9}}, {{4, 7}}, {{5, 10}}, {{8, 11}}
    }};
    Scatter active, follower;
    // The first stream's mixed seed is zero. Its nonzero replacement must
    // move, even with no input. The first rotation is the identity.
    for (auto* scatter : { &active, &follower })
        scatter->Configure(8000.0, 0x61c88647u, 0.015, 0.1, 0.2);
    bool moved = false;
    for (int i = 0; i < 16000; ++i)
    {
        const auto rotation = active.Next();
        if (i == 0)
            for (auto r : rotation)
                CHECK(r.cosine == 1.0f && r.sine == 0.0f);
        moved = moved || std::fabs(rotation[0].sine) > 0.001f;
        if (i % 19)
            follower.Advance();
        else
        {
            const auto other = follower.Next();
            for (std::size_t k = 0; k < rotation.size(); ++k)
            {
                CHECK(other[k].cosine == rotation[k].cosine && other[k].sine == rotation[k].sine);
                const double c = rotation[k].cosine, s = rotation[k].sine;
                CHECK(std::fabs(c * c + s * s - 1.0) < 1.0e-7);
                CHECK(std::fabs(std::atan2(s, c)) <= 0.03);
            }
            float input[12] = { 1, 2, -3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
            Scatter::Apply(input, pairs, rotation);
            double energy = 0.0;
            for (double v : input) energy += v * v;
            CHECK(std::fabs(energy - 650.0) < 0.0002);
        }
    }
    CHECK(moved);
    active.Reset();
    for (auto r : active.Next())
        CHECK(r.cosine == 1.0f && r.sine == 0.0f);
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

void AbsorptionRelaxationCrossfadeAndBlockParity()
{
    // 1. Verify alignof <= 8 for all AbsorptionFilter and AbsorptionPair instantiations.
    static_assert(alignof(reverbs::AbsorptionFilter) <= 8, "AbsorptionFilter alignment > 8");
    static_assert(alignof(reverbs::AbsorptionPair<2, 1>) <= 8, "AbsorptionPair<2,1> alignment > 8");
    static_assert(alignof(reverbs::AbsorptionPair<2, 2>) <= 8, "AbsorptionPair<2,2> alignment > 8");
    static_assert(alignof(reverbs::AbsorptionPair<3, 1>) <= 8, "AbsorptionPair<3,1> alignment > 8");
    static_assert(alignof(reverbs::AbsorptionPair<3, 2>) <= 8, "AbsorptionPair<3,2> alignment > 8");
    static_assert(alignof(reverbs::AbsorptionPair<4, 1>) <= 8, "AbsorptionPair<4,1> alignment > 8");
    static_assert(alignof(reverbs::AbsorptionPair<4, 2>) <= 8, "AbsorptionPair<4,2> alignment > 8");
    static_assert(alignof(reverbs::AbsorptionPair<4, 2>::Coeffs) <= 8, "Coeffs alignment > 8");
    static_assert(alignof(reverbs::AbsorptionPair<4, 2>::FirstOrderPair) <= 8, "FirstOrderPair alignment > 8");
    static_assert(alignof(reverbs::AbsorptionPair<4, 2>::SecondOrderPair) <= 8, "SecondOrderPair alignment > 8");

    // 2. Non-reference interval ceiling relaxation in DesignBoundFixed (3- and 4-anchor).
    {
        // 3-anchor: [1, 2] is impossibly steep so `fits` is held tight, while [0, 1]
        // is steeper than `fits` yet valid on its own and relaxes back to decades[0].
        const double anchors3[3] { 125.0, 500.0, 2000.0 };
        const double rt3[3] { 2.50, 0.50, 0.005 };
        const double lineSec = 0.05;
        reverbs::AbsorptionFilter f3;
        f3.Prepare(kRate, anchors3, 3, 2);
        f3.DesignBoundFixed<3>(lineSec, rt3);
        const double want3_0 = std::pow(10.0, -3.0 * lineSec / rt3[0]);
        const double want3_1 = std::pow(10.0, -3.0 * lineSec / rt3[1]);
        CHECK(std::fabs(f3.MagnitudeAt(anchors3[0]) / want3_0 - 1.0) < 0.03);
        CHECK(std::fabs(f3.MagnitudeAt(anchors3[1]) / want3_1 - 1.0) < 0.03);
        for (int i = 0; i <= 200; ++i)
        {
            const double hz = (0.5 * kRate) * static_cast<double>(i) / 200.0;
            CHECK(f3.MagnitudeAt(hz) <= 0.9996);
        }

        // 4-anchor: [2, 3] is impossibly steep so `fits` is held tight, while [0, 1]
        // and [1, 2] relax back toward their requested anchor targets.
        const double anchors4[4] { 125.0, 500.0, 2000.0, 8000.0 };
        const double rt4[4] { 2.50, 0.50, 0.22, 0.005 };
        {
            reverbs::AbsorptionFilter f4_1;
            f4_1.Prepare(kRate, anchors4, 4, 1);
            f4_1.DesignBoundFixed<4>(lineSec, rt4);
            const double want1 = std::pow(10.0, -3.0 * lineSec / rt4[1]);
            const double want2 = std::pow(10.0, -3.0 * lineSec / rt4[2]);
            CHECK(std::fabs(f4_1.MagnitudeAt(anchors4[1]) / want1 - 1.0) < 0.03);
            CHECK(std::fabs(f4_1.MagnitudeAt(anchors4[2]) / want2 - 1.0) < 0.03);
            for (int i = 0; i <= 200; ++i)
            {
                const double hz = (0.5 * kRate) * static_cast<double>(i) / 200.0;
                CHECK(f4_1.MagnitudeAt(hz) <= 0.9996);
            }
        }
        {
            reverbs::AbsorptionFilter f4_2;
            f4_2.Prepare(kRate, anchors4, 4, 2);
            f4_2.DesignBoundFixed<4>(lineSec, rt4);
            const double want0 = std::pow(10.0, -3.0 * lineSec / rt4[0]);
            const double want1 = std::pow(10.0, -3.0 * lineSec / rt4[1]);
            const double want2 = std::pow(10.0, -3.0 * lineSec / rt4[2]);
            CHECK(std::fabs(f4_2.MagnitudeAt(anchors4[0]) / want0 - 1.0) < 0.03);
            CHECK(std::fabs(f4_2.MagnitudeAt(anchors4[1]) / want1 - 1.0) < 0.03);
            CHECK(std::fabs(f4_2.MagnitudeAt(anchors4[2]) / want2 - 1.0) < 0.03);
            for (int i = 0; i <= 200; ++i)
            {
                const double hz = (0.5 * kRate) * static_cast<double>(i) / 200.0;
                CHECK(f4_2.MagnitudeAt(hz) <= 0.9996);
            }
        }
    }

    // 3. Dual-bank crossfade click-free convergence & unchanged no-op check.
    {
        const double anchors[4] { 125.0, 500.0, 2000.0, 8000.0 };
        const double rtStart[4] { 2.5, 2.2, 1.8, 1.4 };
        const double rtEnd[4] { 0.35, 0.50, 0.25, 0.12 };
        using Pair = reverbs::AbsorptionPair<4, 2>;
        Pair fadePair, jumpPair, targetRef;
        fadePair.Prepare(kRate, anchors);
        jumpPair.Prepare(kRate, anchors);
        targetRef.Prepare(kRate, anchors);

        const auto c0 = fadePair.Design(0.041, 0.067, rtStart);
        (void)jumpPair.Design(0.041, 0.067, rtStart);
        const auto c1 = targetRef.Design(0.041, 0.067, rtEnd);

        // Warm up all three filters on a smooth 440 Hz / 1000 Hz sine signal.
        constexpr int warmup = 2048;
        double prevFade0 = 0.0;
        for (int n = 0; n < warmup; ++n)
        {
            const math::Double2 x = math::Double2::Of(
                std::sin(2.0 * kPi * 440.0 * n / kRate),
                std::sin(2.0 * kPi * 1000.0 * n / kRate));
            const math::Double2 y = fadePair.Process(x);
            (void)jumpPair.Process(x);
            (void)targetRef.Process(x);
            prevFade0 = y[0];
        }

        // Calling Take with identical coefficients must leave unchanged_ == true.
        fadePair.Take(c0, true, true);
        {
            const math::Double2 x = math::Double2::Of(0.5, -0.5);
            const math::Double2 ya = fadePair.Process(x, 0.25);
            const math::Double2 yb = jumpPair.Process(x);
            CHECK(ya[0] == yb[0] && ya[1] == yb[1]);
        }

        // Now trigger crossfade to c1 over 960 samples (20 ms) with smoothstep weights.
        constexpr int fadeLen = 960;
        fadePair.Take(c1, true, true);
        jumpPair.Take(c1, false, false);

        double maxFadeStep = 0.0;
        double maxJumpStep = 0.0;
        double prevJump0 = prevFade0;
        for (int n = 0; n < fadeLen; ++n)
        {
            const double t = static_cast<double>(n + 1) / static_cast<double>(fadeLen);
            const double w = t * t * (3.0 - 2.0 * t);
            const int s = warmup + 1 + n;
            const math::Double2 x = math::Double2::Of(
                std::sin(2.0 * kPi * 440.0 * s / kRate),
                std::sin(2.0 * kPi * 1000.0 * s / kRate));
            const math::Double2 yf = fadePair.Process(x, w);
            const math::Double2 yj = jumpPair.Process(x);
            (void)targetRef.Process(x);
            maxFadeStep = std::fmax(maxFadeStep, std::fabs(yf[0] - prevFade0));
            maxJumpStep = std::fmax(maxJumpStep, std::fabs(yj[0] - prevJump0));
            prevFade0 = yf[0];
            prevJump0 = yj[0];
        }
        fadePair.Take(c1, false, false);
        CHECK(maxFadeStep < 0.08);
        CHECK(maxFadeStep < maxJumpStep);

        // After settling, fadePair converges to targetRef's output.
        for (int n = 0; n < 2048; ++n)
        {
            const int s = warmup + 1 + fadeLen + n;
            const math::Double2 x = math::Double2::Of(
                std::sin(2.0 * kPi * 440.0 * s / kRate),
                std::sin(2.0 * kPi * 1000.0 * s / kRate));
            const math::Double2 yf = fadePair.ProcessSettled(x);
            const math::Double2 yr = targetRef.Process(x);
            if (n >= 1024)
            {
                CHECK(std::fabs(yf[0] - yr[0]) < 1.0e-12);
                CHECK(std::fabs(yf[1] - yr[1]) < 1.0e-12);
            }
        }
    }

    // 4. Per-shelf shelfFlat / isFlat bypass and exact parity across 2/4-pair settled & fading block loops.
    auto checkInstantiationParity = [&](auto tag) {
        using Pair = decltype(tag);
        constexpr int Anchors = Pair::kShelves + 1;
        const double anchorsAll[4] { 125.0, 500.0, 2000.0, 8000.0 };
        const double rtA[4] { 1.4, 1.1, 0.75, 0.42 };
        const double rtB[4] { 0.8, 0.6, 0.35, 0.18 };
        const double rtFlat[4] { 1.0, 1.0, 1.0, 1.0 };
        const double rtMixed[4] { 1.0, 1.0, 0.55, 0.30 };

        // Check shelfFlat / isFlat flags on flat designs and explicit per-shelf flat bypass.
        {
            Pair pFlat, pBypass, pRef;
            pFlat.Prepare(kRate, anchorsAll);
            pBypass.Prepare(kRate, anchorsAll);
            pRef.Prepare(kRate, anchorsAll);
            const auto cFlat = pFlat.Design(0.03, 0.05, rtFlat);
            CHECK(cFlat.isFlat);
            for (int j = 0; j < Pair::kShelves; ++j)
                CHECK(cFlat.shelfFlat[j]);

            if constexpr (Anchors >= 3)
            {
                auto cBypass = pBypass.DesignCoeffs(0.03, 0.05, rtA);
                cBypass.b0[0] = math::Double2::Splat(1.0);
                cBypass.b1[0] = math::Double2::Splat(0.0);
                cBypass.b2[0] = math::Double2::Splat(0.0);
                cBypass.a1[0] = math::Double2::Splat(0.0);
                cBypass.a2[0] = math::Double2::Splat(0.0);
                cBypass.shelfFlat[0] = true;
                cBypass.isFlat = false;
                pBypass.Take(cBypass, false, false);
                pRef.Take(cBypass, false, false);

                constexpr int M = 32;
                std::vector<math::Double2> bufA(M), bufB(M), refOut(M);
                for (int i = 0; i < M; ++i)
                {
                    const math::Double2 x = math::Double2::Of(std::sin(0.21 * i), std::cos(0.37 * i));
                    bufA[static_cast<std::size_t>(i)] = x;
                    bufB[static_cast<std::size_t>(i)] = x;
                    refOut[static_cast<std::size_t>(i)] = pRef.Process(x);
                }
                Pair::ProcessTwoBlockSettled(pBypass, pFlat, bufA.data(), bufB.data(), M);
                for (int i = 0; i < M; ++i)
                {
                    const std::size_t is = static_cast<std::size_t>(i);
                    CHECK(std::fabs(bufA[is][0] - refOut[is][0]) < 1.0e-13);
                    CHECK(std::fabs(bufA[is][1] - refOut[is][1]) < 1.0e-13);
                }
            }
        }

        // Compare Process(x) against ProcessBlockSettled, ProcessTwoBlockSettled,
        // ProcessFourBlockSettled, and ProcessFourSettled (including mixed flat/active).
        constexpr int N = 150; // > kMaxFadeChunk (64) to exercise chunking too
        const double secA[4] { 0.023, 0.031, 0.043, 0.057 };
        const double secB[4] { 0.029, 0.037, 0.051, 0.067 };

        for (int scenario = 0; scenario < 3; ++scenario)
        {
            Pair ref[4], blk1, blk2[2], blk4[4], fourArr[4];
            for (int k = 0; k < 4; ++k)
            {
                ref[k].Prepare(kRate, anchorsAll);
                blk4[k].Prepare(kRate, anchorsAll);
                fourArr[k].Prepare(kRate, anchorsAll);
                if (k < 2)
                    blk2[k].Prepare(kRate, anchorsAll);
                if (k == 0)
                    blk1.Prepare(kRate, anchorsAll);

                const double* rtUse = (scenario == 0) ? rtA
                    : (scenario == 1) ? ((k == 1 || k == 3) ? rtFlat : rtMixed)
                                      : rtFlat;
                (void)ref[k].Design(secA[k], secB[k], rtUse);
                (void)blk4[k].Design(secA[k], secB[k], rtUse);
                (void)fourArr[k].Design(secA[k], secB[k], rtUse);
                if (k < 2)
                    (void)blk2[k].Design(secA[k], secB[k], rtUse);
                if (k == 0)
                    (void)blk1.Design(secA[k], secB[k], rtUse);
            }

            math::Random rng(1337u + static_cast<unsigned>(scenario));
            std::vector<math::Double2> in[4], outRef[4], out1, out2[2], out4[4], outFourArr[4];
            for (int k = 0; k < 4; ++k)
            {
                in[k].resize(N);
                outRef[k].resize(N);
                out4[k].resize(N);
                outFourArr[k].resize(N);
                if (k < 2)
                    out2[k].resize(N);
                if (k == 0)
                    out1.resize(N);
                for (int i = 0; i < N; ++i)
                {
                    in[k][static_cast<std::size_t>(i)] = math::Double2::Of(
                        0.5 * rng.Bipolar() + 0.3 * std::sin(0.11 * (i + k)),
                        0.5 * rng.Bipolar() + 0.3 * std::cos(0.17 * (i + k)));
                }
            }

            for (int i = 0; i < N; ++i)
            {
                const std::size_t is = static_cast<std::size_t>(i);
                for (int k = 0; k < 4; ++k)
                {
                    outRef[k][is] = ref[k].Process(in[k][is]);
                    outFourArr[k][is] = in[k][is];
                }
                Pair::ProcessFourSettled(fourArr, outFourArr[0][is], outFourArr[1][is],
                                         outFourArr[2][is], outFourArr[3][is]);
            }

            out1 = in[0];
            blk1.ProcessBlockSettled(out1.data(), N);

            out2[0] = in[0];
            out2[1] = in[1];
            Pair::ProcessTwoBlockSettled(blk2[0], blk2[1], out2[0].data(), out2[1].data(), N);

            for (int k = 0; k < 4; ++k)
                out4[k] = in[k];
            Pair::ProcessFourBlockSettled(blk4[0], blk4[1], blk4[2], blk4[3],
                                          out4[0].data(), out4[1].data(), out4[2].data(), out4[3].data(), N);

            for (int i = 0; i < N; ++i)
            {
                const std::size_t is = static_cast<std::size_t>(i);
                for (int l = 0; l < 2; ++l)
                {
                    CHECK(std::fabs(out1[is][l] - outRef[0][is][l]) < 1.0e-13);
                    CHECK(std::fabs(out2[0][is][l] - outRef[0][is][l]) < 1.0e-13);
                    CHECK(std::fabs(out2[1][is][l] - outRef[1][is][l]) < 1.0e-13);
                    for (int k = 0; k < 4; ++k)
                    {
                        CHECK(std::fabs(out4[k][is][l] - outRef[k][is][l]) < 1.0e-13);
                        CHECK(std::fabs(outFourArr[k][is][l] - outRef[k][is][l]) < 1.0e-14);
                    }
                }
            }
        }

        // Fading block parity (both all-fading and mixed fading/unchanged, count > 64).
        for (int mixMask = 0; mixMask < 3; ++mixMask)
        {
            Pair ref[4], blk2[2], blk4[4];
            for (int k = 0; k < 4; ++k)
            {
                ref[k].Prepare(kRate, anchorsAll);
                blk4[k].Prepare(kRate, anchorsAll);
                if (k < 2)
                    blk2[k].Prepare(kRate, anchorsAll);
                (void)ref[k].Design(secA[k], secB[k], rtA);
                (void)blk4[k].Design(secA[k], secB[k], rtA);
                if (k < 2)
                    (void)blk2[k].Design(secA[k], secB[k], rtA);
            }

            // Warm up slightly so filter states are non-zero before fade starts.
            for (int i = 0; i < 32; ++i)
            {
                const math::Double2 w = math::Double2::Of(std::sin(0.2 * i), std::cos(0.3 * i));
                for (int k = 0; k < 4; ++k)
                {
                    (void)ref[k].Process(w);
                    (void)blk4[k].Process(w);
                    if (k < 2)
                        (void)blk2[k].Process(w);
                }
            }

            for (int k = 0; k < 4; ++k)
            {
                const bool fadeThis = (mixMask == 0) || (mixMask == 1 && (k % 2 == 0)) || (mixMask == 2 && k == 1);
                const double* nextRt = fadeThis ? rtB : rtA;
                const auto cNext = ref[k].DesignCoeffs(secA[k], secB[k], nextRt);
                ref[k].Take(cNext, true, true);
                blk4[k].Take(cNext, true, true);
                if (k < 2)
                    blk2[k].Take(cNext, true, true);
            }

            math::Random rng(4242u + static_cast<unsigned>(mixMask));
            std::vector<double> fadeW(N);
            std::vector<math::Double2> in[4], outRef[4], out2[2], out4[4];
            for (int i = 0; i < N; ++i)
            {
                const double t = static_cast<double>(i) / static_cast<double>(N - 1);
                fadeW[static_cast<std::size_t>(i)] = t * t * (3.0 - 2.0 * t);
            }
            for (int k = 0; k < 4; ++k)
            {
                in[k].resize(N);
                outRef[k].resize(N);
                out4[k].resize(N);
                if (k < 2)
                    out2[k].resize(N);
                for (int i = 0; i < N; ++i)
                {
                    in[k][static_cast<std::size_t>(i)] = math::Double2::Of(
                        0.4 * rng.Bipolar() + 0.25 * std::sin(0.19 * (i + k)),
                        0.4 * rng.Bipolar() + 0.25 * std::cos(0.23 * (i + k)));
                }
            }

            for (int i = 0; i < N; ++i)
            {
                const std::size_t is = static_cast<std::size_t>(i);
                for (int k = 0; k < 4; ++k)
                    outRef[k][is] = ref[k].Process(in[k][is], fadeW[is]);
            }

            out2[0] = in[0];
            out2[1] = in[1];
            Pair::ProcessTwoBlockFading(blk2[0], blk2[1], out2[0].data(), out2[1].data(), fadeW.data(), N);

            for (int k = 0; k < 4; ++k)
                out4[k] = in[k];
            Pair::ProcessFourBlockFading(blk4[0], blk4[1], blk4[2], blk4[3],
                                         out4[0].data(), out4[1].data(), out4[2].data(), out4[3].data(),
                                         fadeW.data(), N);

            for (int i = 0; i < N; ++i)
            {
                const std::size_t is = static_cast<std::size_t>(i);
                for (int l = 0; l < 2; ++l)
                {
                    CHECK(std::fabs(out2[0][is][l] - outRef[0][is][l]) < 1.0e-13);
                    CHECK(std::fabs(out2[1][is][l] - outRef[1][is][l]) < 1.0e-13);
                    for (int k = 0; k < 4; ++k)
                        CHECK(std::fabs(out4[k][is][l] - outRef[k][is][l]) < 1.0e-13);
                }
            }
        }
    };

    checkInstantiationParity(reverbs::AbsorptionPair<2, 1>{});
    checkInstantiationParity(reverbs::AbsorptionPair<3, 1>{});
    checkInstantiationParity(reverbs::AbsorptionPair<4, 1>{});
    checkInstantiationParity(reverbs::AbsorptionPair<2, 2>{});
    checkInstantiationParity(reverbs::AbsorptionPair<3, 2>{});
    checkInstantiationParity(reverbs::AbsorptionPair<4, 2>{});

    // 5. Flat-shelf transition resets stale filter state so re-activating the shelf
    //    never emits an old transient, and DesignFixed preserves unrelaxed behavior.
    {
        const double anchors[4] { 125.0, 500.0, 2000.0, 8000.0 };
        const double rtActive[4] { 2.5, 0.8, 0.3, 0.15 };
        const double rtFlat[4] { 1.0, 1.0, 1.0, 1.0 };
        reverbs::AbsorptionPair<4, 2> ap;
        ap.Prepare(kRate, anchors);
        (void)ap.Design(0.05, 0.05, rtActive);
        for (int i = 0; i < 64; ++i)
            (void)ap.Process(math::Double2::Splat(0.5));
        // Switch to flat (shelfFlat[*] = true), then immediately back to active with
        // silence input — output must remain identically 0 (no frozen stale state).
        (void)ap.Design(0.05, 0.05, rtFlat);
        (void)ap.Design(0.05, 0.05, rtActive);
        const math::Double2 afterZero = ap.Process(math::Double2::Splat(0.0));
        CHECK(afterZero[0] == 0.0 && afterZero[1] == 0.0);

        // DesignFixed preserves pre-0.25.0 tilt without 3/4-anchor relaxation, while
        // DesignBoundCoeffs applies DesignBoundFixed when [0, 1] can relax back to target.
        const double rtSteep[4] { 0.20, 2.50, 0.10, 2.50 };
        const auto cUnrelaxed = ap.DesignCoeffs(0.05, 0.05, rtSteep);
        const auto cRelaxed = ap.DesignBoundCoeffs(0.05, 0.05, rtSteep);
        CHECK(cUnrelaxed.b0[0][0] != cRelaxed.b0[0][0]);

        reverbs::AbsorptionFilter fUnrelaxed, fRelaxed;
        fUnrelaxed.Prepare(kRate, anchors, 4, 2);
        fRelaxed.Prepare(kRate, anchors, 4, 2);
        fUnrelaxed.DesignFixed<4>(0.05, rtSteep);
        fRelaxed.DesignBoundFixed<4>(0.05, rtSteep);
        const double want0 = std::pow(10.0, -3.0 * 0.05 / rtSteep[0]);
        CHECK(std::fabs(fRelaxed.MagnitudeAt(anchors[0]) - want0) < 1.0e-3);
        CHECK(std::fabs(fUnrelaxed.MagnitudeAt(anchors[0]) - want0) > 0.1);
    }
}

void SpringReverbDispersionAndStability()
{
    static_assert(alignof(reverbs::SpringReverbConfig) <= 8, "Rack heap alignment");
    static_assert(alignof(reverbs::SpringReverb) <= 8, "Rack heap alignment");
    for (double rate : {8000.0, 44100.0, 48000.0, 96000.0, 192000.0})
    {
        auto tank = std::make_unique<reverbs::SpringReverb>();
        tank->Prepare(rate);
        CHECK(tank->IsResting());
        CHECK(tank->Process(0.0) == 0.0);
        CHECK(tank->IsResting());

        const int len = static_cast<int>(2.5 * rate);
        const int burstN = std::max(1, static_cast<int>(0.005 * rate));
        double tailEnergy = 0.0;
        for (int n = 0; n < len; ++n)
        {
            const double x = (n < burstN) ? 0.4 * std::sin(2.0 * kPi * 1200.0 * n / rate) : 0.0;
            const double y = tank->Process(x);
            CHECK(std::isfinite(y));
            if (n >= static_cast<int>(0.35 * rate))
                tailEnergy += y * y / rate * kRate;
        }
        CHECK(tailEnergy > 1.0e-3);

        tank->Reset();
        CHECK(tank->IsResting());
        CHECK(tank->Process(0.0) == 0.0);
    }

    // Sample-rate-invariant helical dispersion check across 44.1 / 48 / 96 kHz:
    // group-delay peak near 3.5-4.3 kHz arrives measurably later than < 500 Hz
    // energy on an impulse and stays consistent across host sample rates.
    auto measureDispersionDeltaMs = [&](double sr) {
        auto t = std::make_unique<reverbs::SpringReverb>();
        t->Prepare(sr);
        std::vector<double> ir(static_cast<size_t>(0.20 * sr), 0.0);
        for (size_t n = 0; n < ir.size(); ++n)
            ir[n] = t->Process(n == 0 ? 0.6 : 0.0);
        auto energyWeightedMs = [&](double f0, double q) {
            filters::Biquad bp = filters::Design(filters::Shape::BandPass, f0, q, 0.0, sr);
            double num = 0.0, den = 0.0;
            const size_t windowStart = static_cast<size_t>(0.025 * sr);
            const size_t windowEnd = static_cast<size_t>(0.058 * sr);
            for (size_t n = 0; n < windowEnd; ++n)
            {
                const double v = bp.Process(ir[n]);
                if (n < windowStart)
                    continue;
                const double e = v * v;
                const double ms = 1000.0 * static_cast<double>(n) / sr;
                num += ms * e;
                den += e;
            }
            return num / std::fmax(den, 1.0e-18);
        };
        const double lowMs = energyWeightedMs(450.0, 0.9);
        const double highMs = energyWeightedMs(3800.0, 2.0);
        std::printf("SpringReverb centroids @%.0f Hz: 450 Hz=%.2f ms, 3.8 kHz=%.2f ms (delta=%.2f ms)\n",
                    sr, lowMs, highMs, highMs - lowMs);
        CHECK(highMs > lowMs + 2.5);
        return highMs - lowMs;
    };
    const double d44 = measureDispersionDeltaMs(44100.0);
    const double d48 = measureDispersionDeltaMs(48000.0);
    const double d96 = measureDispersionDeltaMs(96000.0);
    CHECK(std::fabs(d44 - d48) < 1.2 && std::fabs(d96 - d48) < 1.2);

    // RT60 decay control & ProcessBlock parity + live SetConfig stability.
    {
        auto renderLateRms = [](double decaySec) {
            auto t = std::make_unique<reverbs::SpringReverb>();
            reverbs::SpringReverbConfig cfg;
            cfg.decaySeconds = decaySec;
            t->Prepare(cfg, kRate);
            const int total = static_cast<int>(2.0 * kRate);
            double sq = 0.0;
            int count = 0;
            for (int n = 0; n < total; ++n)
            {
                const double x = (n < 240) ? 0.5 * std::sin(2.0 * kPi * 1000.0 * n / kRate) : 0.0;
                const double y = t->Process(x);
                if (n >= static_cast<int>(1.2 * kRate))
                {
                    sq += y * y;
                    ++count;
                }
            }
            return std::sqrt(sq / std::max(1, count));
        };
        const double shortTail = renderLateRms(1.2);
        const double longTail = renderLateRms(3.2);
        std::printf("SpringReverb RT60 late tail (1.2-2.0 s): short=%.3e, long=%.3e\n", shortTail, longTail);
        CHECK(longTail > 3.0 * shortTail);

        auto tScalar = std::make_unique<reverbs::SpringReverb>();
        auto tBlock = std::make_unique<reverbs::SpringReverb>();
        reverbs::SpringReverbConfig highDrip;
        highDrip.drip = 0.95;
        tScalar->Prepare(highDrip, kRate);
        tBlock->Prepare(highDrip, kRate);
        std::vector<float> in(512, 0.0f), outBlock(512, 0.0f);
        for (int n = 0; n < 128; ++n)
            in[static_cast<size_t>(n)] = static_cast<float>(0.4 * std::sin(2.0 * kPi * 880.0 * n / kRate));
        tBlock->ProcessBlock(in.data(), outBlock.data(), 512);
        double maxDiff = 0.0;
        for (int n = 0; n < 512; ++n)
        {
            const float ref = static_cast<float>(tScalar->Process(static_cast<double>(in[static_cast<size_t>(n)])));
            maxDiff = std::max(maxDiff, static_cast<double>(std::fabs(ref - outBlock[static_cast<size_t>(n)])));
        }
        CHECK(maxDiff < 1.0e-7);

        reverbs::SpringReverbConfig lowDrip = highDrip;
        lowDrip.drip = 0.05;
        lowDrip.toneHz = 2400.0;
        tBlock->SetConfig(lowDrip);
        tBlock->ProcessBlock(in.data(), outBlock.data(), 512);
        for (float v : outBlock)
            CHECK(std::isfinite(v));
    }

    // Silence sleep check (~5.5 s)
    auto tank = std::make_unique<reverbs::SpringReverb>();
    tank->Prepare(kRate);
    (void)tank->Process(0.6);
    for (int n = 0; n < static_cast<int>(5.5 * kRate); ++n)
        (void)tank->Process(0.0);
    CHECK(tank->IsResting());
}

void SpringReverbProcessBlockAndParityTests()
{
    static_assert(alignof(reverbs::SpringReverb) <= 8, "Rack heap alignment");
    static_assert(alignof(reverbs::SpringReverbSized<2>) <= 8, "Rack heap alignment");

    // 1. SetConfig before Prepare is safe; block parity across rates and block sizes.
    for (double rate : {8000.0, 48000.0, 192000.0})
    {
        const int total = 4096;
        std::vector<float> input(static_cast<std::size_t>(total), 0.0f);
        for (int i = 0; i < 256; ++i)
            input[static_cast<std::size_t>(i)] = static_cast<float>(0.35 * std::sin(2.0 * kPi * 740.0 * i / rate));
        for (int i = 2000; i < 2100; ++i)
            input[static_cast<std::size_t>(i)] = static_cast<float>(0.25 * std::sin(2.0 * kPi * 2900.0 * i / rate));

        auto ref = std::make_unique<reverbs::SpringReverb>();
        reverbs::SpringReverbConfig cfg;
        cfg.drip = 0.85;
        cfg.decaySeconds = 1.6;
        ref->SetConfig(cfg);
        ref->Prepare(cfg, rate);
        std::vector<float> refOut(static_cast<std::size_t>(total), 0.0f);
        for (int i = 0; i < total; ++i)
            refOut[static_cast<std::size_t>(i)] = static_cast<float>(ref->Process(static_cast<double>(input[static_cast<std::size_t>(i)])));

        for (int blockSize : {1, 3, 7, 63, 64, 65, 512, 4096})
        {
            auto blk = std::make_unique<reverbs::SpringReverb>();
            blk->Prepare(cfg, rate);
            std::vector<float> blkOut(static_cast<std::size_t>(total), 0.0f);
            for (int pos = 0; pos < total; pos += blockSize)
            {
                const int n = std::min(blockSize, total - pos);
                blk->ProcessBlock(input.data() + pos, blkOut.data() + pos, n);
            }

            double maxDiff = 0.0;
            for (int i = 0; i < total; ++i)
            {
                CHECK(std::isfinite(blkOut[static_cast<std::size_t>(i)]));
                const double diff = std::fabs(static_cast<double>(refOut[static_cast<std::size_t>(i)])
                                              - static_cast<double>(blkOut[static_cast<std::size_t>(i)]));
                maxDiff = std::max(maxDiff, diff);
            }
            CHECK(maxDiff < 1.0e-6);
        }

        // In-place ProcessBlock parity.
        auto inPlace = std::make_unique<reverbs::SpringReverb>();
        inPlace->Prepare(cfg, rate);
        std::vector<float> buf = input;
        inPlace->ProcessBlock(buf.data(), buf.data(), total);
        double maxInPlaceDiff = 0.0;
        for (int i = 0; i < total; ++i)
            maxInPlaceDiff = std::max(maxInPlaceDiff,
                                      std::fabs(static_cast<double>(refOut[static_cast<std::size_t>(i)])
                                                - static_cast<double>(buf[static_cast<std::size_t>(i)])));
        CHECK(maxInPlaceDiff < 1.0e-6);
    }

    // 2. Mid-stream switching between Process() and ProcessBlock() matches pure Process().
    {
        constexpr double rate = 48000.0;
        constexpr int total = 2048;
        std::vector<float> input(total, 0.0f);
        for (int i = 0; i < 300; ++i)
            input[static_cast<std::size_t>(i)] = static_cast<float>(0.4 * std::sin(2.0 * kPi * 1100.0 * i / rate));

        auto pure = std::make_unique<reverbs::SpringReverb>();
        auto mixed = std::make_unique<reverbs::SpringReverb>();
        reverbs::SpringReverbConfig cfg;
        cfg.drip = 0.9;
        pure->Prepare(cfg, rate);
        mixed->Prepare(cfg, rate);

        std::vector<float> pureOut(total, 0.0f), mixedOut(total, 0.0f);
        for (int i = 0; i < total; ++i)
            pureOut[static_cast<std::size_t>(i)] = static_cast<float>(pure->Process(static_cast<double>(input[static_cast<std::size_t>(i)])));

        int pos = 0;
        const int pattern[] = { 1, 5, 17, 64, 3, 129, 2, 71 };
        int pIdx = 0;
        while (pos < total)
        {
            const int n = std::min(pattern[pIdx % 8], total - pos);
            if ((pIdx % 2) == 0)
            {
                for (int k = 0; k < n; ++k)
                    mixedOut[static_cast<std::size_t>(pos + k)] =
                        static_cast<float>(mixed->Process(static_cast<double>(input[static_cast<std::size_t>(pos + k)])));
            }
            else
            {
                mixed->ProcessBlock(input.data() + pos, mixedOut.data() + pos, n);
            }
            pos += n;
            ++pIdx;
        }

        double maxDiff = 0.0;
        for (int i = 0; i < total; ++i)
            maxDiff = std::max(maxDiff, std::fabs(static_cast<double>(pureOut[static_cast<std::size_t>(i)])
                                                  - static_cast<double>(mixedOut[static_cast<std::size_t>(i)])));
        CHECK(maxDiff < 1.0e-6);
    }

    // 3. ProcessBlock auto-sleep (IsResting), mid-chunk wake after sleep, O(1) Reset equivalence, and NaN/Inf recovery.
    {
        constexpr double rate = 48000.0;
        auto blk = std::make_unique<reverbs::SpringReverb>();
        auto ref = std::make_unique<reverbs::SpringReverb>();
        reverbs::SpringReverbConfig cfg;
        cfg.decaySeconds = 0.4;
        blk->Prepare(cfg, rate);
        ref->Prepare(cfg, rate);

        // Resting on zeros + NaN + Inf does not wake the tank.
        const float fNan = std::numeric_limits<float>::quiet_NaN();
        const float fInf = std::numeric_limits<float>::infinity();
        std::vector<float> badSilence { 0.0f, fNan, fInf, -fInf, 0.0f, 0.0f };
        std::vector<float> badOut(badSilence.size(), 1.0f);
        blk->ProcessBlock(badSilence.data(), badOut.data(), static_cast<int>(badSilence.size()));
        CHECK(blk->IsResting());
        for (float v : badOut)
            CHECK(v == 0.0f);

        // Wake with a hot pulse + NaN/Inf followed by silence until IsResting() re-enters.
        std::vector<float> pulse(256, 0.0f);
        pulse[0] = 0.5f;
        pulse[1] = 1.0e20f;
        pulse[2] = fNan;
        pulse[3] = fInf;
        pulse[4] = -fInf;
        std::vector<float> out(256, 0.0f);
        blk->ProcessBlock(pulse.data(), out.data(), 256);
        CHECK(!blk->IsResting());
        for (float v : out)
            CHECK(std::isfinite(v));

        std::vector<float> zeros(4096, 0.0f);
        std::vector<float> zOut(4096, 0.0f);
        bool slept = false;
        for (int round = 0; round < 64; ++round)
        {
            blk->ProcessBlock(zeros.data(), zOut.data(), 4096);
            for (float v : zOut)
                CHECK(std::isfinite(v));
            if (blk->IsResting())
            {
                slept = true;
                break;
            }
        }
        CHECK(slept);

        // Reset() matches a freshly prepared instance across ProcessBlock.
        blk->Reset();
        CHECK(blk->IsResting());
        std::vector<float> clean(512, 0.0f);
        for (int i = 0; i < 64; ++i)
            clean[static_cast<std::size_t>(i)] = static_cast<float>(0.3 * std::sin(2.0 * kPi * 520.0 * i / rate));
        std::vector<float> outReset(512, 0.0f), outFresh(512, 0.0f);
        blk->ProcessBlock(clean.data(), outReset.data(), 512);
        ref->ProcessBlock(clean.data(), outFresh.data(), 512);
        for (int i = 0; i < 512; ++i)
            CHECK(outReset[static_cast<std::size_t>(i)] == outFresh[static_cast<std::size_t>(i)]);
    }

    // 4. Mid-stream SetConfig() stress test: live drip and tankScale sweeps/jumps on a ringing tank
    //    must stay bounded, finite, non-explosive across DF-IIT dispersion states and ring offsets.
    {
        for (const double rate : { 48000.0, 96000.0 })
        {
            auto tank = std::make_unique<reverbs::SpringReverb>();
            reverbs::SpringReverbConfig cfg;
            cfg.decaySeconds = 3.5;
            cfg.drip = 0.9;
            cfg.tankScale = 1.0;
            cfg.drive = 0.5;
            cfg.shimmer = 0.15;
            tank->Prepare(cfg, rate);

            // Excite the tank with a multi-frequency burst so all 3 springs and DF-IIT sections ring strongly.
            constexpr int kBurst = 2048;
            std::vector<float> burst(kBurst, 0.0f), out(kBurst, 0.0f);
            for (int i = 0; i < kBurst; ++i)
            {
                const double env = std::exp(-4.0 * static_cast<double>(i) / static_cast<double>(kBurst));
                const double sig = 0.8 * std::sin(2.0 * kPi * 3750.0 * i / rate)
                    + 0.5 * std::sin(2.0 * kPi * 620.0 * i / rate);
                burst[static_cast<std::size_t>(i)] = static_cast<float>(env * sig);
            }
            tank->ProcessBlock(burst.data(), out.data(), kBurst);

            // Sweep and jump drip [0.0..1.0] and tankScale [0.65..1.35] every 64 samples while ringing.
            double maxPeak = 0.0;
            constexpr int kBlock = 64;
            std::vector<float> zeros(kBlock, 0.0f), blockOut(kBlock, 0.0f);
            for (int step = 0; step < 256; ++step)
            {
                const double phase = static_cast<double>(step) / 255.0;
                cfg.drip = (step & 1) ? (1.0 - 0.85 * phase) : (0.05 + 0.95 * phase);
                cfg.tankScale = (step % 3 == 0) ? 0.65 : ((step % 3 == 1) ? 1.35 : 1.0 + 0.3 * std::sin(6.0 * phase));
                cfg.toneHz = 1800.0 + 4000.0 * (step % 2);
                tank->SetConfig(cfg);
                tank->ProcessBlock(zeros.data(), blockOut.data(), kBlock);
                for (float v : blockOut)
                {
                    CHECK(std::isfinite(v));
                    maxPeak = std::max(maxPeak, std::fabs(static_cast<double>(v)));
                }
            }
            CHECK(maxPeak > 0.01 && maxPeak < 10.0);

            // Hold a shorter RT60 and verify monotonic late tail decay and auto-sleep re-entry.
            cfg.decaySeconds = 0.45;
            cfg.drip = 0.78;
            cfg.tankScale = 1.0;
            tank->SetConfig(cfg);

            double earlySq = 0.0;
            for (int i = 0; i < 4096; ++i)
            {
                const double y = tank->Process(0.0);
                CHECK(std::isfinite(y));
                CHECK(std::fabs(y) < 10.0);
                earlySq += y * y;
            }
            std::vector<float> drainIn(4096, 0.0f), drainOut(4096, 0.0f);
            bool slept = false;
            double lateSq = 0.0;
            for (int round = 0; round < 96; ++round)
            {
                tank->ProcessBlock(drainIn.data(), drainOut.data(), 4096);
                for (float v : drainOut)
                {
                    CHECK(std::isfinite(v));
                    if (round == 8)
                        lateSq += static_cast<double>(v) * static_cast<double>(v);
                }
                if (tank->IsResting())
                {
                    slept = true;
                    break;
                }
            }
            CHECK(lateSq < earlySq);
            CHECK(slept);
        }
    }
}

void HighRateReverbTailsAndReset()
{
    using Room = reverbs::DiffuseRoomSized<2>;
    using Tank = reverbs::SpringReverbSized<2>;
    static_assert(alignof(Room) <= 8 && alignof(Tank) <= 8, "Rack heap alignment");
    constexpr int rate = 384000;
    auto room = std::make_unique<Room>();
    auto tank = std::make_unique<Tank>();
    reverbs::DiffuseRoomConfig roomCfg;
    roomCfg.rt60 = 0.9;
    reverbs::SpringReverbConfig tankCfg;
    tankCfg.decaySeconds = 1.2;
    tankCfg.tankScale = 1.35; // All three springs exceed the ordinary delay capacity.
    room->Prepare(roomCfg, rate);
    tank->Prepare(tankCfg, rate);

    // Measure the low band, below the room and spring damping corners.
    auto roomBand = filters::Design(filters::Shape::BandPass, 250.0, 1.4, 0.0, rate);
    auto tankBand = roomBand;
    std::vector<double> roomEnergy(rate), tankEnergy(rate);
    struct Sample { double left, right, spring; };
    std::vector<Sample> first(rate / 8);
    for (std::size_t n = 0; n < roomEnergy.size(); ++n)
    {
        const double x = n == 0 ? 1.0 : 0.0;
        Sample s {};
        room->Process(x, x, s.left, s.right);
        s.spring = tank->Process(x);
        if (n < first.size())
            first[n] = s;
        const double r = roomBand.Process(s.left);
        const double t = tankBand.Process(s.spring);
        roomEnergy[n] = r * r;
        tankEnergy[n] = t * t;
    }
    const double roomTime = ReverberationTime(roomEnergy, rate);
    const double tankTime = ReverberationTime(tankEnergy, rate);
    std::printf("384 kHz bass RT60: room=%.3f s, spring=%.3f s\n", roomTime, tankTime);
    CHECK(std::fabs(roomTime - roomCfg.rt60) < 0.25 * roomCfg.rt60);

    // The tank's end-bar coupling and DC blockers shorten the nominal loop
    // decay. Compare with the same physical tank in ordinary storage at 192 kHz.
    constexpr int referenceRate = rate / 2;
    auto reference = std::make_unique<reverbs::SpringReverb>();
    reference->Prepare(tankCfg, referenceRate);
    auto referenceBand = filters::Design(filters::Shape::BandPass, 250.0, 1.4, 0.0, referenceRate);
    std::vector<double> referenceEnergy(referenceRate);
    for (std::size_t n = 0; n < referenceEnergy.size(); ++n)
    {
        const double t = referenceBand.Process(reference->Process(n == 0 ? 1.0 : 0.0));
        referenceEnergy[n] = t * t;
    }
    const double referenceTime = ReverberationTime(referenceEnergy, referenceRate);
    CHECK(tankTime > 0.5 * tankCfg.decaySeconds && tankTime < tankCfg.decaySeconds);
    CHECK(std::fabs(tankTime - referenceTime) < 0.02 * referenceTime);

    // Wake both after reset and replay beyond a full wrap of the enlarged rings.
    room->Reset();
    tank->Reset();
    CHECK(room->IsResting() && tank->IsResting());
    for (std::size_t n = 0; n < first.size(); ++n)
    {
        const double x = n == 0 ? 1.0 : 0.0;
        double l = 0.0, r = 0.0;
        room->Process(x, x, l, r);
        CHECK(l == first[n].left && r == first[n].right);
        CHECK(tank->Process(x) == first[n].spring);
    }

    // The longitudinal path and shortest coil both exceed the smaller rings.
    // Mute the shimmer on a second impulse to expose the first coil arrival.
    std::size_t shimmer = 0;
    while (shimmer < first.size() && first[shimmer].spring == 0.0)
        ++shimmer;
    CHECK(shimmer == static_cast<std::size_t>(std::lround(0.0117 * tankCfg.tankScale * rate)));
    tankCfg.shimmer = 0.0;
    tank->Prepare(tankCfg, rate);
    int coil = 0;
    while (coil < rate / 8 && tank->Process(coil == 0 ? 1.0 : 0.0) == 0.0)
        ++coil;
    CHECK(coil == std::lround(0.0331 * tankCfg.tankScale * rate));

    // With no allpass feedback the four diffusers are pure delays. This
    // isolates the last early reflection, then the first and ninth lines.
    // Line nine exceeds 16384 samples and precedes any second trip.
    roomCfg.diffuserGain = 0.0;
    room->Prepare(roomCfg, rate);
    int sample = 0;
    auto arrivalAfter = [&](int start) {
        while (sample < rate / 8)
        {
            const int n = sample++;
            const double x = n == 0 ? 1.0 : 0.0;
            double l = 0.0, r = 0.0;
            room->Process(x, x, l, r);
            if (n >= start && std::fabs(l) > 1.0e-8)
                return n;
        }
        return -1;
    };
    CHECK(arrivalAfter(7000) == static_cast<int>(0.02343 * rate));
    int diffusion = 0;
    for (double seconds : {0.00153, 0.00271, 0.00419, 0.00587})
        diffusion += static_cast<int>(seconds * rate);
    constexpr int drift = static_cast<int>(0.000125 * rate);
    CHECK(std::abs(arrivalAfter(11000) - diffusion - static_cast<int>(0.023396 * rate)) <= drift);
    CHECK(std::abs(arrivalAfter(22500) - diffusion - static_cast<int>(0.045896 * rate)) <= drift);
}

// ISO 9613-1 pure-tone attenuation checkpoints at 20 C / 50% RH (published
// standard table) and 3-section SVF fit accuracy across native host rates.
void AirAbsorptionIsoAndShelfFit()
{
    static_assert(alignof(reverbs::AirAbsorption) <= 8);
    static_assert(alignof(reverbs::AirAbsorption::Filter) <= 8);

    // ISO 9613-1:1993 Table 1 (20 C, 50% RH, 101.325 kPa), dB/km -> dB/m:
    //   1 kHz:  4.665 dB/km (0.004665 dB/m)
    //   4 kHz: 29.666 dB/km (0.029666 dB/m)
    //   8 kHz: 105.29 dB/km (0.10529 dB/m)
    //  16 kHz: 363.2  dB/km (0.3632 dB/m)
    const double a1k = reverbs::AirAbsorptionDbPerMetre(1000.0);
    const double a4k = reverbs::AirAbsorptionDbPerMetre(4000.0);
    const double a8k = reverbs::AirAbsorptionDbPerMetre(8000.0);
    const double a16k = reverbs::AirAbsorptionDbPerMetre(16000.0);
    CHECK(std::fabs(a1k - 0.004665) < 0.0002);
    CHECK(std::fabs(a4k - 0.02967) < 0.0005);
    CHECK(std::fabs(a8k - 0.10529) < 0.001);
    CHECK(std::fabs(a16k - 0.3632) < 0.01);
    CHECK(reverbs::AirAbsorptionDbPerMetre(0.0) == 0.0);
    CHECK(reverbs::AirAbsorptionDbPerMetre(-100.0) == 0.0);
    CHECK(reverbs::AirAbsorptionDbPerMetre(std::numeric_limits<double>::quiet_NaN()) == 0.0);

    // Measure 3-section SVF cascade response at 10 m across native rates vs ISO 9613-1.
    for (double sr : {44100.0, 48000.0, 88200.0, 96000.0, 192000.0})
    {
        reverbs::AirAbsorption air(sr);
        reverbs::AirAbsorptionSections zeroSec{};
        air.Design(0.0, zeroSec);
        reverbs::AirAbsorption::Filter zeroFilt;
        CHECK(std::fabs(zeroFilt.Process(1.0f, zeroSec) - 1.0f) < 1e-6f);

        for (double dist : {5.0, 10.0, 28.0})
        {
            reverbs::AirAbsorptionSections sec{};
            air.Design(dist, sec);
            for (double f : {1000.0, 4000.0, 8000.0, 16000.0})
            {
                reverbs::AirAbsorption::Filter filt;
                const int settle = static_cast<int>(sr * 0.05);
                const int measure = static_cast<int>(sr * 0.05);
                double re = 0.0, im = 0.0;
                for (int n = 0; n < settle + measure; ++n)
                {
                    const double ph = 2.0 * kPi * f * n / sr;
                    const float y = filt.Process(static_cast<float>(std::sin(ph)), sec);
                    CHECK(std::isfinite(y));
                    if (n >= settle)
                    {
                        re += static_cast<double>(y) * std::sin(ph);
                        im += static_cast<double>(y) * std::cos(ph);
                    }
                }
                const double mag = 2.0 * std::hypot(re, im) / measure;
                const double gotDb = 20.0 * std::log10(mag);
                const double wantDb = -dist * reverbs::AirAbsorptionDbPerMetre(f);
                CHECK(std::fabs(gotDb - wantDb) < 0.35);
            }
        }
    }
    std::printf("AirAbsorption: ISO 9613-1 & 3-shelf fit verified across 44.1..192 kHz\n");
}

// 4-stage pi-ratio allpass diffuser: unit energy preservation (Parseval),
// flat magnitude across frequency, and O(1) Reset() immunity to dirty memory.
void EarlyReflectionScatterAllpassAndReset()
{
    static_assert(alignof(reverbs::EarlyReflectionScatter) <= 8);

    reverbs::EarlyReflectionScatter scatter;
    const double sr = 48000.0;
    scatter.Prepare(sr, 1.0, 2.0);
    std::vector<float> mem(scatter.TotalSamples(), 999.0f); // deliberately dirty!

    // Even without Clear(), O(1) Reset() prevents dirty memory from leaking.
    scatter.Reset();
    double energy = 0.0;
    for (int n = 0; n < 32768; ++n)
    {
        const float y = scatter.Process(n == 0 ? 1.0f : 0.0f, mem.data(), 0.55f);
        CHECK(std::isfinite(y));
        energy += static_cast<double>(y) * y;
    }
    // Parseval's theorem for lossless cascaded allpass: sum(h[n]^2) == 1.0.
    CHECK(std::fabs(energy - 1.0) < 1e-4);

    // Re-poison memory and call O(1) Reset(): silence in must produce exact 0.0f out.
    std::fill(mem.begin(), mem.end(), -1234.5f);
    scatter.Reset();
    for (int n = 0; n < 4096; ++n)
        CHECK(scatter.Process(0.0f, mem.data(), 0.55f) == 0.0f);

    // Flat magnitude (0 dB) for steady-state sine probes across the audio band.
    for (double f : {250.0, 1000.0, 4000.0, 12000.0})
    {
        scatter.Reset();
        const int settle = 8192, len = 4800;
        double re = 0.0, im = 0.0;
        for (int n = 0; n < settle + len; ++n)
        {
            const double ph = 2.0 * kPi * f * n / sr;
            const float y = scatter.Process(static_cast<float>(std::sin(ph)), mem.data(), 0.55f);
            if (n >= settle)
            {
                re += static_cast<double>(y) * std::sin(ph);
                im += static_cast<double>(y) * std::cos(ph);
            }
        }
        const double mag = 2.0 * std::hypot(re, im) / len;
        CHECK(std::fabs(mag - 1.0) < 2e-3);
    }

    // SetScale changes stage delays safely without out-of-bounds reads, and unit energy holds
    // across 44.1..192 kHz.
    scatter.SetScale(1.75);
    CHECK(scatter.Process(0.0f, mem.data(), 0.55f) == 0.0f);
    CHECK(std::isfinite(scatter.Process(std::numeric_limits<float>::quiet_NaN(), mem.data(), 0.55f)));
    for (double rate : {44100.0, 96000.0, 192000.0})
    {
        reverbs::EarlyReflectionScatter rScat;
        rScat.Prepare(rate, 1.0, 1.5);
        std::vector<float> rMem(rScat.TotalSamples(), 42.0f);
        rScat.Reset();
        double e = 0.0;
        const int nSamples = static_cast<int>(rate * 0.6);
        for (int n = 0; n < nSamples; ++n)
        {
            const float y = rScat.Process(n == 0 ? 1.0f : 0.0f, rMem.data(), 0.55f);
            e += static_cast<double>(y) * y;
        }
        CHECK(std::fabs(e - 1.0) < 2e-4);
    }
    std::printf("EarlyReflectionScatter: unit energy %.6f, flat magnitude & O(1) dirty-memory Reset verified\n",
                energy);

    // Custom descending gains {0.7071f, 0.7071f, 0.5f, 0.35355f} & per-wall meanDelaySeconds budget.
    {
        const float fNan = std::numeric_limits<float>::quiet_NaN();
        const float fInf = std::numeric_limits<float>::infinity();
        const double dNan = std::numeric_limits<double>::quiet_NaN();
        const double dInf = std::numeric_limits<double>::infinity();

        // 1. Pre-Prepare Configure() safety.
        reverbs::EarlyReflectionScatter preScat;
        const std::array<float, 4> descGains{ 0.7071f, 0.7071f, 0.5f, 0.35355f };
        preScat.Configure(48000.0, 0.015, descGains);
        CHECK(preScat.TotalSamples() == 0);
        CHECK(preScat.Process(0.5f, nullptr) == 0.5f);
        CHECK(preScat.Process(fNan, nullptr) == 0.0f);

        // 2. 2-arg Process(x, mem) after default Prepare matches Process(x, mem, 0.55f) bit-for-bit.
        reverbs::EarlyReflectionScatter defA, defB;
        defA.Prepare(48000.0, 1.0, 2.0);
        defB.Prepare(48000.0, 1.0, 2.0);
        std::vector<float> memA(defA.TotalSamples(), 777.0f);
        std::vector<float> memB(defB.TotalSamples(), -777.0f);
        for (int n = 0; n < 512; ++n)
        {
            const float x = (n == 0) ? 1.0f : 0.1f * std::sin(0.15f * static_cast<float>(n));
            CHECK(defA.Process(x, memA.data()) == defB.Process(x, memB.data(), 0.55f));
        }

        // 3. Delays(budget) pi-ratio geometry & sum == budget.
        const double customBudget = 0.012;
        const auto d = reverbs::EarlyReflectionScatter::Delays(customBudget);
        const double dSum = d[0] + d[1] + d[2] + d[3];
        CHECK(std::fabs(dSum - customBudget) < 1.0e-12);
        CHECK(std::fabs(d[1] / d[0] - kPi) < 1.0e-12);
        CHECK(std::fabs(d[2] / d[1] - kPi) < 1.0e-12);
        CHECK(std::fabs(d[3] / d[2] - kPi) < 1.0e-12);

        // 4. PrepareForBudget with custom budget + descending gains (std::array, C-array, & nullptr default fallback).
        reverbs::EarlyReflectionScatter customScat;
        const std::size_t req = reverbs::EarlyReflectionScatter::RequiredSamplesForBudget(48000.0, customBudget);
        customScat.PrepareForBudget(48000.0, customBudget, descGains);
        CHECK(customScat.TotalSamples() == req);
        for (int s = 0; s < 4; ++s)
            CHECK(std::fabs(customScat.StageGain(s) - descGains[static_cast<std::size_t>(s)]) < 1.0e-7f);

        const float rawGains[4] = { 0.7071f, 0.7071f, 0.5f, 0.35355f };
        reverbs::EarlyReflectionScatter cArrScat;
        cArrScat.PrepareForBudget(48000.0, customBudget, rawGains);
        CHECK(cArrScat.TotalSamples() == req);

        // nullptr gains in PrepareForBudget and SetGains must fall back to kDefaultGain (0.55f), not 0.0f.
        reverbs::EarlyReflectionScatter nullGainScat;
        nullGainScat.PrepareForBudget(48000.0, customBudget, nullptr);
        for (int s = 0; s < 4; ++s)
            CHECK(nullGainScat.StageGain(s) == reverbs::EarlyReflectionScatter::kDefaultGain);
        nullGainScat.SetGains(descGains);
        nullGainScat.SetGains(nullptr);
        for (int s = 0; s < 4; ++s)
            CHECK(nullGainScat.StageGain(s) == reverbs::EarlyReflectionScatter::kDefaultGain);

        // Dirty-memory O(1) Reset() vs Clear() bit-exact equivalence, closed-form first tap, & Parseval energy.
        std::vector<float> dirtyMem(customScat.TotalSamples(), -9876.5f);
        std::vector<float> cleanMem(cArrScat.TotalSamples(), 1234.5f);
        customScat.Reset();
        cArrScat.Clear(cleanMem.data());

        // Silence in on dirty memory after Reset() -> exact 0.0f out.
        for (int n = 0; n < 2048; ++n)
            CHECK(customScat.Process(0.0f, dirtyMem.data()) == 0.0f);

        std::fill(dirtyMem.begin(), dirtyMem.end(), 555.5f);
        customScat.Reset();
        double customEnergy = 0.0;
        const float expectedFirstSample = descGains[0] * descGains[1] * descGains[2] * descGains[3];
        for (int n = 0; n < 16384; ++n)
        {
            const float x = (n == 0) ? 1.0f : 0.0f;
            const float yDirty = customScat.Process(x, dirtyMem.data());
            const float yClean = cArrScat.Process(x, cleanMem.data());
            CHECK(std::isfinite(yDirty));
            CHECK(yDirty == yClean);
            if (n == 0)
                CHECK(std::fabs(yDirty - expectedFirstSample) < 1.0e-6f);
            customEnergy += static_cast<double>(yDirty) * yDirty;
        }
        CHECK(std::fabs(customEnergy - 1.0) < 1.0e-4);

        // Compare custom descending gains & budget against uniform 0.55f default: distinct IR shape.
        defA.Reset();
        customScat.Reset();
        double maxDiff = 0.0;
        for (int n = 0; n < 1024; ++n)
        {
            const float x = (n == 0) ? 1.0f : 0.0f;
            maxDiff = std::max(maxDiff,
                static_cast<double>(std::fabs(customScat.Process(x, dirtyMem.data()) - defA.Process(x, memA.data()))));
        }
        CHECK(maxDiff > 0.01);

        // 5. Flat magnitude across audio band for custom descending gains & custom budget.
        for (double f : { 250.0, 1000.0, 4000.0, 12000.0 })
        {
            customScat.Reset();
            const int settle = 8192, len = 4800;
            double re = 0.0, im = 0.0;
            for (int n = 0; n < settle + len; ++n)
            {
                const double ph = 2.0 * kPi * f * n / 48000.0;
                const float y = customScat.Process(static_cast<float>(std::sin(ph)), dirtyMem.data());
                if (n >= settle)
                {
                    re += static_cast<double>(y) * std::sin(ph);
                    im += static_cast<double>(y) * std::cos(ph);
                }
            }
            const double mag = 2.0 * std::hypot(re, im) / len;
            CHECK(std::fabs(mag - 1.0) < 2.0e-3);
        }

        // 6. Configure() post-PrepareForBudget within capacity (including dirty memory O(1) Reset & capacity clamp).
        reverbs::EarlyReflectionScatter cfgScat;
        cfgScat.PrepareForBudget(96000.0, 0.025, descGains);
        std::vector<float> cfgMem(cfgScat.TotalSamples(), -4321.0f);
        cfgScat.Configure(48000.0, 0.008, rawGains);
        for (int n = 0; n < 2048; ++n)
            CHECK(cfgScat.Process(0.0f, cfgMem.data()) == 0.0f);
        // Attempting to Configure a larger budget/rate than prepared must clamp safely within TotalSamples().
        cfgScat.Configure(192000.0, 0.250, descGains);
        for (int n = 0; n < 2048; ++n)
            CHECK(std::isfinite(cfgScat.Process(n == 0 ? 1.0f : 0.0f, cfgMem.data())));

        // 7. Adversarial NaN / +-Inf / extreme budget & gain recovery.
        const std::array<float, 4> badGains{ fNan, fInf, -fInf, 5.0f };
        customScat.Configure(dNan, dInf, badGains);
        CHECK(customScat.StageGain(0) == 0.0f && customScat.StageGain(1) == 0.0f && customScat.StageGain(2) == 0.0f);
        CHECK(std::fabs(customScat.StageGain(3) - 0.95f) < 1.0e-7f);
        customScat.Configure(48000.0, customBudget, descGains);

        // Hot +36 dBFS / 1e20f bus stays finite and recovers cleanly on O(1) Reset().
        CHECK(std::isfinite(customScat.Process(1.0e20f, dirtyMem.data())));
        customScat.Reset();

        // NaN / +-Inf injection recovers immediately without Reset() and preserves unit impulse energy.
        for (float badIn : { fNan, fInf, -fInf })
        {
            const float y = customScat.Process(badIn, dirtyMem.data());
            CHECK(std::isfinite(y));
        }
        double recEnergy = 0.0;
        for (int n = 0; n < 8192; ++n)
        {
            const float y = customScat.Process(n == 0 ? 1.0f : 0.0f, dirtyMem.data());
            CHECK(std::isfinite(y));
            recEnergy += static_cast<double>(y) * y;
        }
        CHECK(std::fabs(recEnergy - 1.0) < 1.0e-4);

        // 8. Adversarial max-budget / max-rate / max-scale sanitizer overflow check (M2).
        const std::size_t maxReq = reverbs::EarlyReflectionScatter::RequiredSamplesForBudget(
            1536000.0, 10.0, 1000.0);
        CHECK(maxReq > 0u && maxReq < 2000000000u);
        reverbs::EarlyReflectionScatter maxScat;
        maxScat.PrepareForBudget(1536000.0, 10.0, nullptr, 1000.0);
        CHECK(maxScat.TotalSamples() == maxReq);
        for (int s = 0; s < 4; ++s)
            CHECK(maxScat.StageGain(s) == reverbs::EarlyReflectionScatter::kDefaultGain);
        maxScat.SetScale(reverbs::EarlyReflectionScatter::kMaxScale);
        const std::int64_t meanDelay = maxScat.MeanGroupDelaySamples();
        CHECK(meanDelay > 0 && meanDelay < 2000000000LL);
        CHECK(maxScat.Process(0.25f, nullptr) == 0.25f);
    }
}

void ReverbsWave11AdversarialRegressions()
{
    const float fNan = std::numeric_limits<float>::quiet_NaN();
    const float fInf = std::numeric_limits<float>::infinity();
    const double dNan = std::numeric_limits<double>::quiet_NaN();
    const double dInf = std::numeric_limits<double>::infinity();

    // 1. B3: Pre-Prepare Process safety for MultirateCaptureRoom, AcousticCaptureRoom, LongCaptureRoom.
    {
        auto multi = std::make_unique<reverbs::MultirateCaptureRoom>();
        for (int n = 0; n < 64; ++n)
        {
            float l = 1.0f, r = 1.0f;
            multi->Process(1.0f, l, r);
            CHECK(l == 0.0f && r == 0.0f);
        }
        auto core = std::make_unique<reverbs::AcousticCaptureRoom>();
        for (int n = 0; n < 64; ++n)
        {
            core->step(1.0f);
            CHECK(core->currentLeft == 0.0f && core->currentRight == 0.0f);
        }
        auto longRoom = std::make_unique<reverbs::LongCaptureRoom>();
        for (int n = 0; n < 64; ++n)
        {
            double l = 1.0, r = 1.0;
            longRoom->Process(1.0, l, r);
            CHECK(l == 0.0 && r == 0.0);
        }
    }

    // 2. B3: Pre-Prepare ConcertHall48k safety (no OOB / L->R ring bleed).
    {
        auto hall48 = std::make_unique<reverbs::ConcertHall48k>();
        std::vector<float> inL(2048, 0.0f);
        std::vector<float> inR(2048, 0.0f);
        std::vector<float> outL(2048, 0.0f);
        std::vector<float> outR(2048, 0.0f);
        inL[0] = 1.0f;
        hall48->ProcessBlock(inL.data(), inR.data(), outL.data(), outR.data(), 2048);
        for (int i = 0; i < 2048; ++i)
            CHECK(std::isfinite(outL[i]) && std::isfinite(outR[i]));
    }

    // 3. B5: MultirateCaptureRoom & LongCaptureRoom NaN/Inf/1e20f recovery.
    for (bool corrected : { false, true })
    {
        auto multi = std::make_unique<reverbs::MultirateCaptureRoom>();
        multi->Prepare(96000.0, true, corrected);
        float l = 0.0f, r = 0.0f;
        multi->Process(1.0f, l, r);
        multi->Process(fNan, l, r);
        multi->Process(fInf, l, r);
        multi->Process(-fInf, l, r);
        multi->Process(1.0e20f, l, r);
        for (int n = 0; n < 512; ++n)
        {
            multi->Process(0.1f * std::sin(0.05f * n), l, r);
            CHECK(std::isfinite(l) && std::isfinite(r));
        }
        const float sideOut = multi->coherentSide(fNan);
        CHECK(std::isfinite(sideOut));
        CHECK(std::isfinite(multi->coherentSide(0.25f)));
    }
    {
        auto longRoom = std::make_unique<reverbs::LongCaptureRoom>();
        longRoom->Prepare(48000.0);
        double l = 0.0, r = 0.0;
        longRoom->Process(1.0, l, r);
        longRoom->Process(dNan, l, r);
        longRoom->Process(dInf, l, r);
        longRoom->Process(-dInf, l, r);
        longRoom->Process(1.0e40, l, r);
        for (int n = 0; n < 512; ++n)
        {
            longRoom->Process(0.1 * std::sin(0.05 * n), l, r);
            CHECK(std::isfinite(l) && std::isfinite(r));
        }
    }

    // 4. B5: HouseholderRoom & StudioRoom (DiffuseField) NaN/Inf/1e20 recovery.
    {
        auto hh = std::make_unique<reverbs::HouseholderRoom>();
        hh->Prepare(48000.0);
        double l = 0.0, r = 0.0;
        hh->Process(1.0, l, r);
        hh->Process(dNan, l, r);
        hh->Process(dInf, l, r);
        hh->Process(-dInf, l, r);
        hh->Process(1.0e40, l, r);
        for (int n = 0; n < 1024; ++n)
        {
            hh->Process(0.1 * std::sin(0.05 * n), l, r);
            CHECK(std::isfinite(l) && std::isfinite(r));
        }
    }
    {
        auto df = std::make_unique<reverbs::DiffuseField>();
        df->Prepare(reverbs::kLivingRoom, 48000.0);
        df->SetSeparation(0.5);
        double f = 0.0, s = 0.0;
        df->Process(1.0, f, s);
        df->ProcessWithSeparation(dNan, f, s, dNan);
        df->Process(dInf, f, s);
        df->Process(-dInf, f, s);
        df->Process(1.0e20, f, s);
        for (int n = 0; n < 1024; ++n)
        {
            df->Process(0.1 * std::sin(0.05 * n), f, s);
            CHECK(std::isfinite(f) && std::isfinite(s));
        }
    }

    // 5. B5: Church NaN/Inf recovery, IsResting() re-entry, and parameter guards.
    {
        auto church = std::make_unique<reverbs::Church48k>();
        church->SetArchitecture(reverbs::Church48k::kArchChurch);
        church->SetSampleRate(dNan);
        church->Set(2.0, 0.0, 0.3, 0.0, 0.8); // bass=0, size=0 guarded
        church->Set(dNan, dNan, dNan, dNan, dNan, dNan);
        church->Set(0.25, 1.0, 0.3, 0.5, 0.8);
        church->Clear();

        float l = 0.0f, r = 0.0f;
        church->Process(1.0f, 1.0f, l, r);
        church->Process(fNan, fInf, l, r);
        church->Process(-fInf, fNan, l, r);
        float badOthers[reverbs::Church48k::kSources - 1] { fNan, fInf, -fInf };
        church->Process(0.0f, 0.0f, l, r, badOthers, badOthers);
        CHECK(std::isfinite(l) && std::isfinite(r));

        bool rested = false;
        for (int n = 0; n < 120000; ++n)
        {
            church->Process(0.0f, 0.0f, l, r);
            CHECK(std::isfinite(l) && std::isfinite(r));
            if (church->IsResting())
            {
                rested = true;
                break;
            }
        }
        CHECK(rested);
    }

    // 6. W4: SpringReverb (drive=0 + 1e40 > FLT_MAX) & DiffuseRoomSized (1e40 > FLT_MAX).
    {
        auto spring = std::make_unique<reverbs::SpringReverb>();
        reverbs::SpringReverbConfig cfg {};
        cfg.drive = 0.0;
        cfg.decaySeconds = 0.4;
        spring->Prepare(cfg, 48000.0);
        CHECK(std::isfinite(spring->Process(1.0e40)));
        CHECK(std::isfinite(spring->Process(-1.0e40)));
        CHECK(std::isfinite(spring->Process(dNan)));
        CHECK(std::isfinite(spring->Process(dInf)));
        bool rested = false;
        for (int n = 0; n < 240000; ++n)
        {
            const double y = spring->Process(0.0);
            CHECK(std::isfinite(y));
            if (spring->IsResting())
            {
                rested = true;
                break;
            }
        }
        CHECK(rested);
    }
    {
        auto room = std::make_unique<reverbs::DiffuseRoom>();
        reverbs::DiffuseRoomConfig cfg {};
        cfg.rt60 = 0.15;
        room->Prepare(cfg, 48000.0);
        double l = 0.0, r = 0.0;
        room->Process(1.0e40, -1.0e40, l, r);
        CHECK(std::isfinite(l) && std::isfinite(r));
        room->Process(dNan, dInf, l, r);
        CHECK(std::isfinite(l) && std::isfinite(r));
        bool rested = false;
        for (int n = 0; n < 240000; ++n)
        {
            room->Process(0.0, 0.0, l, r);
            CHECK(std::isfinite(l) && std::isfinite(r));
            if (room->IsResting())
            {
                rested = true;
                break;
            }
        }
        CHECK(rested);
    }
}

void ReverbsPassCW8ResetAndHardeningTests()
{
    const double dNan = std::numeric_limits<double>::quiet_NaN();

    // 1. ConcertHall: SetSize before Prepare preserved, O(1) Reset() bit-exact vs fresh,
    //    subnormal tail drains to exact 0.0f, and ProcessChunk clamps frames > kMaxChunk.
    {
        auto preSized = std::make_unique<reverbs::ConcertHall48k>();
        auto postSized = std::make_unique<reverbs::ConcertHall48k>();
        preSized->SetSize(0.85f, false);
        preSized->Prepare(48000.0);
        postSized->Prepare(48000.0);
        postSized->SetSize(0.85f, false);
        CHECK(preSized->Design().sized == 0.85f);
        CHECK(postSized->Design().sized == 0.85f);

        std::array<float, 256> inL {}, inR {}, outAL {}, outAR {}, outBL {}, outBR {};
        inL[0] = 1.0f;
        inR[0] = -0.75f;
        for (int i = 1; i < 64; ++i)
        {
            inL[static_cast<std::size_t>(i)] = 0.25f * std::sin(0.19f * static_cast<float>(i));
            inR[static_cast<std::size_t>(i)] = 0.25f * std::cos(0.23f * static_cast<float>(i));
        }
        preSized->ProcessBlock(inL.data(), inR.data(), outAL.data(), outAR.data(), 256);
        postSized->ProcessBlock(inL.data(), inR.data(), outBL.data(), outBR.data(), 256);
        for (int i = 0; i < 256; ++i)
        {
            CHECK(math::BitsOf(outAL[static_cast<std::size_t>(i)]) == math::BitsOf(outBL[static_cast<std::size_t>(i)]));
            CHECK(math::BitsOf(outAR[static_cast<std::size_t>(i)]) == math::BitsOf(outBR[static_cast<std::size_t>(i)]));
        }

        // Dirty preSized heavily across many blocks, then Reset() and compare bit-exact vs fresh.
        std::array<float, 64> hotL {}, hotR {}, sinkL {}, sinkR {};
        hotL.fill(5.0f);
        hotR.fill(-3.0f);
        for (int b = 0; b < 400; ++b)
            preSized->ProcessBlock(hotL.data(), hotR.data(), sinkL.data(), sinkR.data(), 64);

        preSized->Reset();
        auto fresh = std::make_unique<reverbs::ConcertHall48k>();
        fresh->Prepare(48000.0);
        fresh->SetSize(0.85f, false);
        for (int b = 0; b < 300; ++b)
        {
            std::array<float, 64> xL {}, xR {}, rL {}, rR {}, fL {}, fR {};
            if (b == 0)
            {
                xL[0] = 0.9f;
                xR[3] = -0.6f;
            }
            else if (b == 50)
            {
                for (int s = 0; s < 64; ++s)
                {
                    xL[static_cast<std::size_t>(s)] = 0.2f * std::sin(0.11f * static_cast<float>(s));
                    xR[static_cast<std::size_t>(s)] = 0.2f * std::cos(0.13f * static_cast<float>(s));
                }
            }
            preSized->ProcessBlock(xL.data(), xR.data(), rL.data(), rR.data(), 64);
            fresh->ProcessBlock(xL.data(), xR.data(), fL.data(), fR.data(), 64);
            for (int s = 0; s < 64; ++s)
            {
                CHECK(math::BitsOf(rL[static_cast<std::size_t>(s)]) == math::BitsOf(fL[static_cast<std::size_t>(s)]));
                CHECK(math::BitsOf(rR[static_cast<std::size_t>(s)]) == math::BitsOf(fR[static_cast<std::size_t>(s)]));
            }
        }

        // Subnormal tail check: short hall drains cleanly to exact 0.0f without subnormal latch.
        auto hall = std::make_unique<reverbs::ConcertHall48k>();
        hall->Prepare(48000.0);
        hall->SetSize(0.0f, false);
        std::array<float, 64> impL {}, impR {}, zL {}, zR {}, oL {}, oR {};
        impL[0] = 1.0f;
        hall->ProcessBlock(impL.data(), impR.data(), oL.data(), oR.data(), 64);
        for (int b = 0; b < 6000; ++b)
            hall->ProcessBlock(zL.data(), zR.data(), oL.data(), oR.data(), 64);
        for (int s = 0; s < 64; ++s)
        {
            CHECK(!math::IsSubnormal(oL[static_cast<std::size_t>(s)]));
            CHECK(!math::IsSubnormal(oR[static_cast<std::size_t>(s)]));
            CHECK(oL[static_cast<std::size_t>(s)] == 0.0f && oR[static_cast<std::size_t>(s)] == 0.0f);
        }

        // Direct ProcessChunk frames > kMaxChunk clamp safety.
        reverbs::ConcertHallDesign design {};
        design.Prepare(48000.0, 1);
        auto tank = std::make_unique<reverbs::ConcertHallTankState<1>>();
        tank->Reset();
        std::array<float, 128> bigIn {}, bigOutL {}, bigOutR {};
        bigIn[0] = 1.0f;
        const reverbs::ConcertHallTankState<1>::TankTap tap { 2, bigOutL.data(), bigOutR.data() };
        tank->ProcessChunk(design, bigIn.data(), bigIn.data(), nullptr, &tap, 1, 128);
        CHECK(std::isfinite(bigOutL[0]) && std::isfinite(bigOutR[0]));

        // Direct ConcertHallTankState<4> auxSpreadFeed chunk-split & glide invariance (1, 7, 29, 32).
        for (double rate : { 48000.0, 192000.0 })
        {
            reverbs::ConcertHallDesign dRef {}, dSplit {};
            dRef.Prepare(rate, 4);
            dSplit.Prepare(rate, 4);
            dRef.SetSize(0.25f, false);
            dSplit.SetSize(0.25f, false);
            auto tRef = std::make_unique<reverbs::ConcertHallTankState<4>>();
            auto tSplit = std::make_unique<reverbs::ConcertHallTankState<4>>();
            tRef->Clear();
            tSplit->Clear();

            const int total = 4096;
            std::vector<float> in(static_cast<std::size_t>(total), 0.0f);
            std::vector<float> aux(static_cast<std::size_t>(total), 0.0f);
            math::Random rng(0x55aa1234u);
            for (int i = 0; i < 1024; ++i)
            {
                in[static_cast<std::size_t>(i)] = 0.3f * static_cast<float>(rng.Bipolar());
                aux[static_cast<std::size_t>(i)] = 0.2f * static_cast<float>(rng.Bipolar());
            }

            std::vector<float> refL(static_cast<std::size_t>(total)), refR(static_cast<std::size_t>(total));
            std::vector<float> splL(static_cast<std::size_t>(total)), splR(static_cast<std::size_t>(total));

            dRef.SetSize(0.85f, true);
            dSplit.SetSize(0.85f, true);
            for (int off = 0; off < total; off += 32)
            {
                const int n = std::min(32, total - off);
                const reverbs::ConcertHallTankState<4>::TankTap t {
                    2, refL.data() + off, refR.data() + off
                };
                tRef->ProcessChunk(dRef, in.data() + off, in.data() + off, aux.data() + off, &t, 1, n);
                dRef.AdvanceBlock(n);
            }
            constexpr int chunks[] { 1, 7, 29, 32 };
            int off = 0, ci = 0;
            while (off < total)
            {
                const int n = std::min(chunks[ci % 4], total - off);
                const reverbs::ConcertHallTankState<4>::TankTap t {
                    2, splL.data() + off, splR.data() + off
                };
                tSplit->ProcessChunk(dSplit, in.data() + off, in.data() + off, aux.data() + off, &t, 1, n);
                dSplit.AdvanceBlock(n);
                off += n;
                ++ci;
            }
            for (int i = 0; i < total; ++i)
            {
                const std::size_t is = static_cast<std::size_t>(i);
                CHECK(std::isfinite(refL[is]) && std::isfinite(refR[is]));
                CHECK(math::BitsOf(refL[is]) == math::BitsOf(splL[is]));
                CHECK(math::BitsOf(refR[is]) == math::BitsOf(splR[is]));
            }
        }
    }

    // 2. MultirateCaptureRoom (legacy & corrected FIR, directional & non-directional): O(1) Reset() bit-exact vs fresh.
    for (bool directional : { false, true })
    {
        for (bool corrected : { false, true })
        {
            auto room = std::make_unique<reverbs::MultirateCaptureRoom>();
            auto fresh = std::make_unique<reverbs::MultirateCaptureRoom>();
            room->Prepare(96000.0, directional, corrected);
            fresh->Prepare(96000.0, directional, corrected);

            for (int n = 0; n < 4096; ++n)
            {
                float l = 0.0f, r = 0.0f;
                room->Process(0.8f * std::sin(0.07f * static_cast<float>(n)), l, r);
            }
            room->Reset();

            for (int n = 0; n < 12000; ++n)
            {
                const float x = (n == 0) ? 1.0f : (n < 64 ? 0.3f * std::sin(0.17f * static_cast<float>(n)) : 0.0f);
                float rl = 0.0f, rr = 0.0f, fl = 0.0f, fr = 0.0f;
                room->Process(x, rl, rr);
                fresh->Process(x, fl, fr);
                CHECK(math::BitsOf(rl) == math::BitsOf(fl));
                CHECK(math::BitsOf(rr) == math::BitsOf(fr));
            }
        }
    }

    // 3. Church48k: O(1) Reset() bit-exact vs fresh (including Direct()) + extreme Stand/Set W2/W3 guards.
    {
        auto church = std::make_unique<reverbs::Church48k>();
        auto fresh = std::make_unique<reverbs::Church48k>();
        church->SetArchitecture(reverbs::Church48k::kArchChurch);
        fresh->SetArchitecture(reverbs::Church48k::kArchChurch);
        church->SetSampleRate(48000.0);
        fresh->SetSampleRate(48000.0);
        church->Set(1.8, 1.0, 0.4, 1.0, 0.8, 1.5);
        fresh->Set(1.8, 1.0, 0.4, 1.0, 0.8, 1.5);
        church->Clear();
        fresh->Clear();

        for (int n = 0; n < 20000; ++n)
        {
            float l = 0.0f, r = 0.0f;
            const float x = 0.7f * std::sin(0.09f * static_cast<float>(n));
            church->Process(x, -x, l, r);
            float dl = x, dr = -x;
            church->Direct(dl, dr);
        }
        church->Reset();

        for (int n = 0; n < 20000; ++n)
        {
            const float xL = (n == 0) ? 1.0f : (n < 128 ? 0.25f * std::sin(0.13f * static_cast<float>(n)) : 0.0f);
            const float xR = (n == 3) ? -0.8f : (n < 128 ? 0.25f * std::cos(0.17f * static_cast<float>(n)) : 0.0f);
            float rl = 0.0f, rr = 0.0f, fl = 0.0f, fr = 0.0f;
            church->Process(xL, xR, rl, rr);
            fresh->Process(xL, xR, fl, fr);
            CHECK(math::BitsOf(rl) == math::BitsOf(fl));
            CHECK(math::BitsOf(rr) == math::BitsOf(fr));

            float cdl = xL, cdr = xR, fdl = xL, fdr = xR;
            church->Direct(cdl, cdr);
            fresh->Direct(fdl, fdr);
            CHECK(math::BitsOf(cdl) == math::BitsOf(fdl));
            CHECK(math::BitsOf(cdr) == math::BitsOf(fdr));
        }

        // Extreme coordinates & setup args (W2/W3 float-cast-overflow guard).
        church->Stand(0, 1.0e12, 1.0e12);
        church->StandPair(1, 1.0e12, 1.0e12, dNan);
        church->Set(1.0e20, 1.0e-20, 1.0e20, 100.0, 100.0, 1.0e9);
        church->Reset();
        float l = 0.0f, r = 0.0f;
        church->Process(0.5f, 0.5f, l, r);
        CHECK(std::isfinite(l) && std::isfinite(r));
    }

    // 3b. ChurchNetwork<1> & ChurchNetwork<4>: loud excitation -> silence re-entry (IsResting) ->
    //     O(1) Reset() bit-exact equivalence to fresh SetSampleRate() + Clear() instance.
    {
        auto verifyChurchResetAndResting = [&](auto makeTag, double sampleRate) {
            using Net = decltype(makeTag);
            auto church = std::make_unique<Net>();
            auto fresh = std::make_unique<Net>();
            church->SetArchitecture(Net::kArchChurch);
            fresh->SetArchitecture(Net::kArchChurch);
            church->SetSampleRate(sampleRate);
            fresh->SetSampleRate(sampleRate);
            church->Set(0.25, 1.0, 0.3, 0.5, 0.8, 1.5);
            fresh->Set(0.25, 1.0, 0.3, 0.5, 0.8, 1.5);
            church->Clear();
            fresh->Clear();
            CHECK(church->IsResting() && fresh->IsResting());

            // Loud excitation wakes IsResting() == false, then draining silence re-enters IsResting() == true.
            float l = 0.0f, r = 0.0f;
            church->Process(1.0f, -1.0f, l, r);
            CHECK(!church->IsResting());
            bool reEnteredSilence = false;
            for (int n = 0; n < 160000; ++n)
            {
                church->Process(0.0f, 0.0f, l, r);
                if (church->IsResting())
                {
                    reEnteredSilence = true;
                    break;
                }
            }
            CHECK(reEnteredSilence);

            // Dirty again loudly, then O(1) Reset() must be bit-exact with fresh across Process & Direct.
            for (int n = 0; n < 20000; ++n)
            {
                const float x = 0.8f * std::sin(0.07f * static_cast<float>(n));
                church->Process(x, -x, l, r);
                float dl = x, dr = -x;
                church->Direct(dl, dr);
            }
            CHECK(!church->IsResting());
            church->Reset();
            CHECK(church->IsResting());

            for (int n = 0; n < 12000; ++n)
            {
                const float xL = (n == 0) ? 1.0f : (n < 128 ? 0.3f * std::sin(0.11f * static_cast<float>(n)) : 0.0f);
                const float xR = (n == 3) ? -0.75f : (n < 128 ? 0.3f * std::cos(0.19f * static_cast<float>(n)) : 0.0f);
                float rl = 0.0f, rr = 0.0f, fl = 0.0f, fr = 0.0f;
                church->Process(xL, xR, rl, rr);
                fresh->Process(xL, xR, fl, fr);
                CHECK(math::BitsOf(rl) == math::BitsOf(fl));
                CHECK(math::BitsOf(rr) == math::BitsOf(fr));

                float cdl = xL, cdr = xR, fdl = xL, fdr = xR;
                church->Direct(cdl, cdr);
                fresh->Direct(fdl, fdr);
                CHECK(math::BitsOf(cdl) == math::BitsOf(fdl));
                CHECK(math::BitsOf(cdr) == math::BitsOf(fdr));
            }
        };

        verifyChurchResetAndResting(reverbs::ChurchNetwork<1>{}, 48000.0);
        verifyChurchResetAndResting(reverbs::ChurchNetwork<4>{}, 48000.0);
    }

    // 4. DiffuseRoom: negative / NaN earlyCornerHz & lateCornerHz keep poles <= 1 and output bounded.
    {
        auto room = std::make_unique<reverbs::DiffuseRoom>();
        reverbs::DiffuseRoomConfig cfg {};
        cfg.earlyCornerHz = -1000.0;
        cfg.lateCornerHz = -500.0;
        cfg.sizeScale = dNan;
        cfg.diffuserGain = dNan;
        cfg.scatterDepth = dNan;
        cfg.rt60 = 0.3;
        room->Prepare(cfg, 48000.0);
        room->SetDecay(dNan, dNan);
        for (int n = 0; n < 2048; ++n)
        {
            double l = 0.0, r = 0.0;
            room->Process(n == 0 ? 1.0 : 0.0, n == 0 ? 1.0 : 0.0, l, r);
            CHECK(std::isfinite(l) && std::isfinite(r));
            CHECK(std::fabs(l) < 10.0 && std::fabs(r) < 10.0);
        }
    }

    // 5. StudioRoom::DiffuseField extreme room geometry W3 float-cast-overflow guard.
    {
        reverbs::Room hugeRoom;
        hugeRoom.length = 1.0e9;
        hugeRoom.width = 1.0e9;
        hugeRoom.height = 1.0e9;
        hugeRoom.reverberation = 2.0;
        auto df = std::make_unique<reverbs::DiffuseField>();
        df->Prepare(hugeRoom, 48000.0);
        double f = 0.0, s = 0.0;
        df->Process(1.0, f, s);
        CHECK(std::isfinite(f) && std::isfinite(s));
    }
}

} // namespace

void ParaunitaryScatterAndShimmerFdnChecks()
{
    // 1. ParaunitaryScatter: Parseval energy, unit-circle paraunitarity U^H U = I,
    //    O(1) Reset() equivalence, IsSilent() re-entry, and NaN/Inf/hot recovery.
    {
        reverbs::ParaunitaryScatter<8, 4> scatter;
        std::array<int, 3 * 8> delays {};
        reverbs::ParaunitaryScatter<8, 4>::ColorlessDelays(48000.0, 4u, delays.data());
        const std::size_t req = reverbs::ParaunitaryScatter<8, 4>::RequiredSamples(delays.data(), 4u);
        CHECK(req > 0);
        std::vector<float> storage(req, 123.0f); // deliberately dirty
        CHECK(scatter.PrepareColorless(storage.data(), storage.size(), 48000.0, 4u));
        CHECK(scatter.IsSilent());

        // Impulse response across all 8 inputs -> check Parseval energy = 1 per input
        // and FFT orthogonality U^H(w) U(w) = I across frequencies.
        constexpr std::size_t kFftLen = 512;
        std::vector<std::array<std::array<float, 8>, kFftLen>> ir(8);
        for (std::size_t ch = 0; ch < 8; ++ch)
        {
            scatter.Reset();
            double energy = 0.0;
            for (std::size_t n = 0; n < kFftLen; ++n)
            {
                float in[8] {};
                if (n == 0)
                    in[ch] = 1.0f;
                float out[8] {};
                scatter.Process(in, out);
                for (std::size_t k = 0; k < 8; ++k)
                {
                    ir[ch][n][k] = out[k];
                    energy += static_cast<double>(out[k]) * static_cast<double>(out[k]);
                }
            }
            CHECK(std::fabs(energy - 1.0) < 1.0e-5);
        }

        // Verify U^H(w) * U(w) == I at several frequencies.
        for (int bin : { 0, 17, 64, 143, 256 })
        {
            const double w = 2.0 * 3.14159265358979323846 * static_cast<double>(bin) / static_cast<double>(kFftLen);
            std::array<std::array<std::complex<double>, 8>, 8> U {};
            for (std::size_t col = 0; col < 8; ++col)
            {
                for (std::size_t n = 0; n < kFftLen; ++n)
                {
                    const std::complex<double> e(std::cos(w * static_cast<double>(n)), -std::sin(w * static_cast<double>(n)));
                    for (std::size_t row = 0; row < 8; ++row)
                        U[row][col] += static_cast<double>(ir[col][n][row]) * e;
                }
            }
            for (std::size_t i = 0; i < 8; ++i)
            {
                for (std::size_t j = 0; j < 8; ++j)
                {
                    std::complex<double> dot(0.0, 0.0);
                    for (std::size_t r = 0; r < 8; ++r)
                        dot += std::conj(U[r][i]) * U[r][j];
                    const double target = (i == j) ? 1.0 : 0.0;
                    CHECK(std::abs(dot - target) < 2.0e-4);
                }
            }
        }

        // O(1) Reset bit-exact parity against freshly cleared instance & IsSilent re-entry.
        reverbs::ParaunitaryScatter<8, 4> fresh;
        std::vector<float> freshStorage(req, 0.0f);
        CHECK(fresh.PrepareColorless(freshStorage.data(), freshStorage.size(), 48000.0, 4u));
        scatter.Reset();
        for (int n = 0; n < scatter.Span() + 32; ++n)
        {
            float in[8] {};
            if (n == 0)
                in[0] = 0.7f;
            float a[8] {}, b[8] {};
            scatter.Process(in, a);
            fresh.Process(in, b);
            for (int c = 0; c < 8; ++c)
                CHECK(a[c] == b[c]);
        }
        CHECK(scatter.IsSilent());

        // NaN / Inf / hot spike recovery.
        float nanIn[8] { std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), 1.0e20f, 0, 0, 0, 0, 0 };
        float nanOut[8] {};
        scatter.Process(nanIn, nanOut);
        for (int c = 0; c < 8; ++c)
            CHECK(std::isfinite(nanOut[c]));
    }

    // 2. ShimmerFdn: all 3 modes, upward spectral shift in PitchShift (+12 st),
    //    bounded decay across long noise/impulses, Reset() parity, and NaN safety.
    {
        auto fdn = std::make_unique<reverbs::ShimmerFdn<8>>();
        reverbs::ShimmerFdnConfig cfg {};
        cfg.rt60Seconds = 1.2;
        cfg.shimmerMix = 0.65;
        cfg.pitchSemitones = 12.0;
        cfg.mode = reverbs::ShimmerMode::PitchShift;
        fdn->SetConfig(cfg); // pre-Prepare SetConfig safety
        fdn->Prepare(48000.0);
        CHECK(fdn->IsSilent());

        // Feed a 300 Hz sine burst and compare late-tail centroid vs input frequency.
        constexpr int kFrames = 24000;
        std::vector<float> outL(kFrames, 0.0f), outR(kFrames, 0.0f);
        for (int n = 0; n < kFrames; ++n)
        {
            const float x = (n < 2400) ? 0.5f * std::sin(2.0f * 3.14159265f * 300.0f * static_cast<float>(n) / 48000.0f) : 0.0f;
            fdn->Process(x, x, outL[static_cast<std::size_t>(n)], outR[static_cast<std::size_t>(n)]);
            CHECK(std::isfinite(outL[static_cast<std::size_t>(n)]) && std::isfinite(outR[static_cast<std::size_t>(n)]));
            CHECK(std::fabs(outL[static_cast<std::size_t>(n)]) < 4.0f);
        }

        // Measure zero-crossing rate of tail [12000..24000): should exceed 300 Hz due to +12 st shimmer.
        int zc = 0;
        for (int n = 12001; n < kFrames; ++n)
        {
            if ((outL[static_cast<std::size_t>(n - 1)] <= 0.0f && outL[static_cast<std::size_t>(n)] > 0.0f))
                ++zc;
        }
        const double estHz = static_cast<double>(zc) * 48000.0 / 12000.0;
        CHECK(estHz > 420.0);

        // Verify PitchShift & HarmonicFold & Hybrid stay strictly energy-bounded over multi-second tonal input at high RT60.
        for (auto m : { reverbs::ShimmerMode::PitchShift, reverbs::ShimmerMode::HarmonicFold, reverbs::ShimmerMode::Hybrid })
        {
            cfg.mode = m;
            cfg.rt60Seconds = 6.0;
            cfg.shimmerMix = 0.7;
            cfg.harmonicDrive = 4.0;
            fdn->SetConfig(cfg);
            fdn->Reset();
            double earlyRms = 0.0, midRms = 0.0, lateRms = 0.0;
            for (int n = 0; n < 48000 * 6; ++n)
            {
                const float x = (n < 48000) ? 0.25f * std::sin(2.0f * 3.14159265f * 440.0f * static_cast<float>(n) / 48000.0f) : 0.0f;
                float l = 0.0f, r = 0.0f;
                fdn->Process(x, x * 0.9f, l, r);
                CHECK(std::isfinite(l) && std::isfinite(r));
                const double e = static_cast<double>(l) * l + static_cast<double>(r) * r;
                if (n >= 24000 && n < 48000) earlyRms += e;
                if (n >= 96000 && n < 144000) midRms += e;
                if (n >= 240000) lateRms += e;
            }
            CHECK(midRms <= earlyRms * 1.15 + 1.0e-9);
            CHECK(lateRms < earlyRms * 0.25 + 1.0e-9);
        }

        // Verify short RT60 decay cleanly.
        for (auto m : { reverbs::ShimmerMode::HarmonicFold, reverbs::ShimmerMode::Hybrid })
        {
            cfg.mode = m;
            cfg.rt60Seconds = 0.25;
            cfg.harmonicDrive = 4.0;
            fdn->SetConfig(cfg);
            fdn->Reset();
            float peakLate = 0.0f;
            for (int n = 0; n < 48000; ++n)
            {
                const float x = (n < 128) ? 0.5f : 0.0f;
                float l = 0.0f, r = 0.0f;
                fdn->Process(x, -x, l, r);
                CHECK(std::isfinite(l) && std::isfinite(r));
                if (n > 36000)
                    peakLate = std::max(peakLate, std::max(std::fabs(l), std::fabs(r)));
            }
            CHECK(peakLate < 0.05f);
        }

        // NaN / Inf / hot spike recovery.
        float l = 0.0f, r = 0.0f;
        fdn->Process(std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), l, r);
        CHECK(std::isfinite(l) && std::isfinite(r));
        fdn->Process(1.0e20f, -1.0e20f, l, r);
        CHECK(std::isfinite(l) && std::isfinite(r));
        fdn->Reset();
        CHECK(fdn->IsSilent());
    }

    std::printf("Reverbs: ParaunitaryScatter & ShimmerFdn verified\n");
}

template <int Vertices>
void VerifyRamanujanGraphSpectrum()
{
    using Graph = reverbs::RamanujanGraph4<Vertices>;
    double adj[Vertices][Vertices] {};
    int deg[Vertices] {};
    for (int u = 0; u < Vertices; ++u)
    {
        for (int k = 0; k < 4; ++k)
        {
            const int p = u * 4 + k;
            const int opp = Graph::kOppositePort[static_cast<std::size_t>(p)];
            CHECK(opp >= 0 && opp < Graph::kHalfEdges && opp != p);
            CHECK(Graph::kOppositePort[static_cast<std::size_t>(opp)] == p);
            CHECK(Graph::kEdgeIndex[static_cast<std::size_t>(opp)] == Graph::kEdgeIndex[static_cast<std::size_t>(p)]);
            const int v = opp / 4;
            CHECK(v != u); // no self-loops
            CHECK(adj[u][v] == 0.0); // simple graph (no multi-edges)
            adj[u][v] = 1.0;
            deg[u] += 1;
        }
        CHECK(deg[u] == 4);
    }
    for (int u = 0; u < Vertices; ++u)
        for (int v = 0; v < Vertices; ++v)
            CHECK(adj[u][v] == adj[v][u]); // undirected

    // Independent Jacobi eigenvalue check: strictly nonbipartite & |lambda_nontrivial| < 2*sqrt(3).
    for (int sweep = 0; sweep < 2000; ++sweep)
    {
        double maxOff = 0.0;
        int ip = 0, iq = 0;
        for (int i = 0; i < Vertices; ++i)
        {
            for (int j = i + 1; j < Vertices; ++j)
            {
                const double v = std::abs(adj[i][j]);
                if (v > maxOff)
                {
                    maxOff = v;
                    ip = i;
                    iq = j;
                }
            }
        }
        if (maxOff < 1.0e-13)
            break;
        const double app = adj[ip][ip], aqq = adj[iq][iq], apq = adj[ip][iq];
        const double tau = (aqq - app) / (2.0 * apq);
        const double root = std::sqrt(1.0 + tau * tau);
        const double t = (tau >= 0.0) ? (1.0 / (tau + root)) : (-1.0 / (-tau + root));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;
        adj[ip][ip] = app - t * apq;
        adj[iq][iq] = aqq + t * apq;
        adj[ip][iq] = adj[iq][ip] = 0.0;
        for (int r = 0; r < Vertices; ++r)
        {
            if (r == ip || r == iq)
                continue;
            const double arp = adj[r][ip], arq = adj[r][iq];
            adj[r][ip] = adj[ip][r] = c * arp - s * arq;
            adj[r][iq] = adj[iq][r] = s * arp + c * arq;
        }
    }

    std::vector<double> evals(Vertices);
    for (int i = 0; i < Vertices; ++i)
        evals[static_cast<std::size_t>(i)] = adj[i][i];
    std::sort(evals.begin(), evals.end(), std::greater<double>());

    // Connected: single eigenvalue == 4.0, second < 4.0; nonbipartite: min > -4.0;
    // Ramanujan: max_{i > 0} |lambda_i| < 2 * sqrt(3).
    CHECK(std::abs(evals[0] - 4.0) < 1.0e-11);
    CHECK(evals[1] < 4.0 - 1.0e-6);
    CHECK(evals.back() > -4.0 + 1.0e-3);
    const double ramanujanBound = 2.0 * std::sqrt(3.0);
    for (int i = 1; i < Vertices; ++i)
        CHECK(std::abs(evals[static_cast<std::size_t>(i)]) < ramanujanBound);
}

void CheckRamanujanMesh()
{
    VerifyRamanujanGraphSpectrum<8>();
    VerifyRamanujanGraphSpectrum<12>();
    VerifyRamanujanGraphSpectrum<16>();

    // ScatterGrover4 orthogonality check.
    {
        const math::Float4 x = math::Float4::Of(1.25f, -0.5f, 0.75f, -2.0f);
        const math::Float4 y = reverbs::ScatterGrover4(x);
        const float eIn = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
        const float eOut = y[0] * y[0] + y[1] * y[1] + y[2] * y[2] + y[3] * y[3];
        CHECK(std::abs(eOut - eIn) < 1.0e-5f);
        const math::Float4 z = reverbs::ScatterGrover4(y);
        for (int i = 0; i < 4; ++i)
            CHECK(std::abs(z[i] - x[i]) < 1.0e-6f);
    }

    // Lossless energy sustain check across 4096 samples.
    {
        reverbs::RamanujanMesh<12> mesh;
        mesh.SetLossless(true);
        mesh.SetSize(0.5);
        mesh.Prepare(48000.0);
        std::vector<float> mem(mesh.TotalSamples(), 0.0f);
        double energyEarly = 0.0, energyLate = 0.0;
        for (int i = 0; i < 6000; ++i)
        {
            const float inL = (i == 0) ? 1.0f : 0.0f;
            float ol = 0.0f, orr = 0.0f;
            mesh.Process(inL, 0.0f, ol, orr, mem.data());
            if (i >= 1000 && i < 2000)
                energyEarly += static_cast<double>(ol * ol + orr * orr);
            if (i >= 5000 && i < 6000)
                energyLate += static_cast<double>(ol * ol + orr * orr);
        }
        CHECK(energyEarly > 1.0e-2 && energyLate > 1.0e-2);
        const double dbDiff = 10.0 * std::log10(energyLate / energyEarly);
        CHECK(std::abs(dbDiff) < 1.5);
    }

    // Multi-rate, pre-Prepare Set*, block sizes (1, 64, 4096), O(1) Reset over NaN memory,
    // NaN/Inf/1e20f recovery, and post-pulse IsSilent() re-entry.
    for (double sr : { 8000.0, 48000.0, 192000.0 })
    {
        reverbs::RamanujanMesh<16> a;
        reverbs::RamanujanMesh<16> b;
        a.SetDecaySeconds(0.15);
        a.SetDampingHz(4500.0);
        a.SetSize(0.5);
        a.Prepare(sr);

        b.SetDecaySeconds(0.15);
        b.SetDampingHz(4500.0);
        b.SetSize(0.5);
        b.Prepare(sr);

        CHECK(a.TotalSamples() == reverbs::RamanujanMesh<16>::RequiredSamples(sr, 0.5));
        CHECK(a.IsSilent());

        std::vector<float> memA(a.TotalSamples(), std::numeric_limits<float>::quiet_NaN());
        std::vector<float> memB(b.TotalSamples(), 0.0f);

        // Dirty NaN memory must stay bit-identical to zeroed fresh memory after Reset().
        a.Reset();
        for (int i = 0; i < 512; ++i)
        {
            const float inL = (i < 16) ? std::sin(0.1f * static_cast<float>(i)) : 0.0f;
            const float inR = (i < 16) ? std::cos(0.13f * static_cast<float>(i)) : 0.0f;
            float al = 0.0f, ar = 0.0f, bl = 0.0f, br = 0.0f;
            a.Process(inL, inR, al, ar, memA.data());
            b.Process(inL, inR, bl, br, memB.data());
            CHECK(math::BitsOf(al) == math::BitsOf(bl));
            CHECK(math::BitsOf(ar) == math::BitsOf(br));
        }

        // Inject NaN, Inf, +1e20f and verify full recovery & eventual silence re-entry.
        float ol = 0.0f, orr = 0.0f;
        a.Process(std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(), ol, orr, memA.data());
        CHECK(std::isfinite(ol) && std::isfinite(orr));
        a.Process(1.0e20f, -1.0e20f, ol, orr, memA.data());
        CHECK(std::isfinite(ol) && std::isfinite(orr));

        const int drainFrames = static_cast<int>(sr * 2.5);
        for (int i = 0; i < drainFrames; ++i)
        {
            a.Process(0.0f, 0.0f, ol, orr, memA.data());
            CHECK(std::isfinite(ol) && std::isfinite(orr));
        }
        CHECK(a.IsSilent());
    }

    // Block size parity (1, 64, 4096).
    {
        reverbs::RamanujanMesh<8> m1, m64, m4096;
        m1.SetDecaySeconds(1.0); m1.Prepare(48000.0);
        m64.SetDecaySeconds(1.0); m64.Prepare(48000.0);
        m4096.SetDecaySeconds(1.0); m4096.Prepare(48000.0);
        std::vector<float> mem1(m1.TotalSamples(), 0.0f);
        std::vector<float> mem64(m64.TotalSamples(), 0.0f);
        std::vector<float> mem4096(m4096.TotalSamples(), 0.0f);
        std::vector<float> inL(4096, 0.0f), inR(4096, 0.0f);
        for (int i = 0; i < 64; ++i)
        {
            inL[static_cast<std::size_t>(i)] = 0.25f * std::sin(0.17f * static_cast<float>(i));
            inR[static_cast<std::size_t>(i)] = -0.2f * std::cos(0.11f * static_cast<float>(i));
        }
        std::vector<float> oL1(4096), oR1(4096), oL64(4096), oR64(4096), oL4096(4096), oR4096(4096);
        for (int i = 0; i < 4096; ++i)
            m1.Process(inL[static_cast<std::size_t>(i)], inR[static_cast<std::size_t>(i)], oL1[static_cast<std::size_t>(i)], oR1[static_cast<std::size_t>(i)], mem1.data());
        for (int off = 0; off < 4096; off += 64)
            m64.ProcessBlock(inL.data() + off, inR.data() + off, oL64.data() + off, oR64.data() + off, 64u, mem64.data());
        m4096.ProcessBlock(inL.data(), inR.data(), oL4096.data(), oR4096.data(), 4096u, mem4096.data());
        for (int i = 0; i < 4096; ++i)
        {
            const std::size_t idx = static_cast<std::size_t>(i);
            CHECK(math::BitsOf(oL1[idx]) == math::BitsOf(oL64[idx]) && math::BitsOf(oL1[idx]) == math::BitsOf(oL4096[idx]));
            CHECK(math::BitsOf(oR1[idx]) == math::BitsOf(oR64[idx]) && math::BitsOf(oR1[idx]) == math::BitsOf(oR4096[idx]));
        }
    }
}

void ReverbsOptInParaunitaryAndComplementaryChecks()
{
    // Helper to measure band-limited Schroeder RT60.
    auto measureBandRt60 = [](const std::vector<double>& signal, double centerHz, double q, double sr) {
        filters::Biquad bp = filters::Design(filters::Shape::BandPass, centerHz, q, 0.0, sr);
        std::vector<double> energy(signal.size(), 0.0);
        for (std::size_t i = 0; i < signal.size(); ++i)
        {
            const double y = bp.Process(signal[i]);
            energy[i] = y * y;
        }
        return ReverberationTime(energy, sr);
    };
    auto measureLowBandRt60 = [](const std::vector<double>& signal, double cutoffHz, double sr) {
        filters::Biquad lp = filters::Design(filters::Shape::LowPass, cutoffHz, 0.7071, 0.0, sr);
        std::vector<double> energy(signal.size(), 0.0);
        for (std::size_t i = 0; i < signal.size(); ++i)
        {
            const double y = lp.Process(signal[i]);
            energy[i] = y * y;
        }
        return ReverberationTime(energy, sr);
    };

    // 1. HouseholderRoom: default-on flags valid/finite/resettable/silent, compensated RT60, and opt-out bit-exact parity.
    {
        auto a = std::make_unique<reverbs::HouseholderRoom>();
        auto b = std::make_unique<reverbs::HouseholderRoom>();
        CHECK(a->UseComplementaryDiffuser());
        CHECK(a->UseParaunitaryScatter());
        a->Prepare(kRate);
        b->Prepare(kRate);
        std::vector<double> irDefault(static_cast<std::size_t>(kRate * 1.5), 0.0);
        for (std::size_t i = 0; i < irDefault.size(); ++i)
        {
            const double x = (i == 0) ? 1.0 : 0.0;
            double al = 0.0, ar = 0.0, bl = 0.0, br = 0.0;
            a->Process(x, al, ar);
            b->Process(x, bl, br);
            if (i < 2048)
                CHECK(math::BitsOf(al) == math::BitsOf(bl) && math::BitsOf(ar) == math::BitsOf(br));
            irDefault[i] = 0.5 * (al + ar);
        }
        const double hhBassRt = measureLowBandRt60(irDefault, 300.0, kRate);
        const double hh4kRt = measureBandRt60(irDefault, 4000.0, 4.0, kRate);
        CHECK(std::fabs(hhBassRt / 1.1 - 1.0) < 0.06);
        CHECK(std::fabs(hh4kRt / 0.45 - 1.0) < 0.12);

        // Explicit opt-out remains bit-identical between instances and energy/reset safe.
        a->SetUseComplementaryDiffuser(false);
        a->SetUseParaunitaryScatter(false);
        b->SetUseComplementaryDiffuser(false);
        b->SetUseParaunitaryScatter(false);
        a->Prepare(kRate);
        b->Prepare(kRate);
        for (int i = 0; i < 2048; ++i)
        {
            const double x = (i == 0) ? 0.8 : ((i < 32) ? 0.1 * std::sin(0.17 * i) : 0.0);
            double al = 0.0, ar = 0.0, bl = 0.0, br = 0.0;
            a->Process(x, al, ar);
            b->Process(x, bl, br);
            CHECK(math::BitsOf(al) == math::BitsOf(bl) && math::BitsOf(ar) == math::BitsOf(br));
        }

        a->SetUseComplementaryDiffuser(true);
        a->SetUseParaunitaryScatter(true);
        a->Prepare(kRate);
        double energy = 0.0;
        std::vector<double> firstRunL(4096), firstRunR(4096);
        for (int i = 0; i < 4096; ++i)
        {
            const double x = (i == 0) ? 1.0 : 0.0;
            a->Process(x, firstRunL[static_cast<std::size_t>(i)], firstRunR[static_cast<std::size_t>(i)]);
            CHECK(std::isfinite(firstRunL[static_cast<std::size_t>(i)]) && std::isfinite(firstRunR[static_cast<std::size_t>(i)]));
            energy += firstRunL[static_cast<std::size_t>(i)] * firstRunL[static_cast<std::size_t>(i)]
                    + firstRunR[static_cast<std::size_t>(i)] * firstRunR[static_cast<std::size_t>(i)];
        }
        CHECK(energy > 0.01 && energy < 10.0);
        a->Reset();
        for (int i = 0; i < 512; ++i)
        {
            const double x = (i == 0) ? 1.0 : 0.0;
            double l = 0.0, r = 0.0;
            a->Process(x, l, r);
            CHECK(math::BitsOf(l) == math::BitsOf(firstRunL[static_cast<std::size_t>(i)]));
            CHECK(math::BitsOf(r) == math::BitsOf(firstRunR[static_cast<std::size_t>(i)]));
        }
        double nanL = 0.0, nanR = 0.0;
        a->Process(std::numeric_limits<double>::quiet_NaN(), nanL, nanR);
        CHECK(std::isfinite(nanL) && std::isfinite(nanR));
    }

    // 2. StudioRoom::DiffuseField: default-on paraunitary scatter maintains Sabine energy & decay.
    {
        auto field = std::make_unique<reverbs::DiffuseField>();
        CHECK(field->UseParaunitaryScatter());
        field->Prepare(reverbs::kLivingRoom, kRate);
        double energy = 0.0;
        double tailPeak = 0.0;
        for (int i = 0; i < static_cast<int>(kRate); ++i)
        {
            double f0 = 0.0, f1 = 0.0;
            field->Process(i == 0 ? 1.0 : 0.0, f0, f1);
            CHECK(std::isfinite(f0) && std::isfinite(f1));
            energy += 0.5 * (f0 * f0 + f1 * f1);
            if (i >= static_cast<int>(0.8 * kRate))
                tailPeak = std::max(tailPeak, std::max(std::abs(f0), std::abs(f1)));
        }
        CHECK(energy > 1.0e-3 && energy < 10.0);
        CHECK(tailPeak < 0.05);
    }

    // 3. MultirateCaptureRoom & LongCaptureRoom: default-on ParaunitaryScatter + opt-in ComplementaryLattice + exact RT60.
    {
        auto cap = std::make_unique<reverbs::MultirateCaptureRoom>();
        CHECK(!cap->UseComplementaryDiffuser());
        CHECK(cap->UseParaunitaryScatter());
        cap->Prepare(kRate, true, true);
        double energy = 0.0;
        std::vector<float> refL(2048), refR(2048);
        std::vector<double> capIr(static_cast<std::size_t>(kRate * 0.8), 0.0);
        for (std::size_t i = 0; i < capIr.size(); ++i)
        {
            float l = 0.0f, r = 0.0f;
            cap->Process(i == 0 ? 0.8f : 0.0f, l, r);
            CHECK(std::isfinite(l) && std::isfinite(r));
            capIr[i] = 0.5 * (static_cast<double>(l) + static_cast<double>(r));
            if (i < 2048)
            {
                refL[i] = l;
                refR[i] = r;
                energy += static_cast<double>(l) * l + static_cast<double>(r) * r;
            }
        }
        CHECK(energy > 1.0e-3 && energy < 20.0);
        const double capBassRt = measureLowBandRt60(capIr, 300.0, kRate);
        // Four Schroeder allpasses + ParaunitaryScatter shift the early -5..-25 dB
        // Schroeder slope to ~0.487 s vs 0.45 s asymptotic loop RT60 (~0.475 s legacy);
        // matches the < 0.10 bound used across 8..192 kHz in section 9.
        CHECK(std::fabs(capBassRt / 0.45 - 1.0) < 0.10);
        cap->Reset();
        for (int i = 0; i < 512; ++i)
        {
            float l = 0.0f, r = 0.0f;
            cap->Process(i == 0 ? 0.8f : 0.0f, l, r);
            CHECK(math::BitsOf(l) == math::BitsOf(refL[static_cast<std::size_t>(i)]));
            CHECK(math::BitsOf(r) == math::BitsOf(refR[static_cast<std::size_t>(i)]));
        }
        float nl = 0.0f, nr = 0.0f;
        cap->Process(std::numeric_limits<float>::infinity(), nl, nr);
        CHECK(std::isfinite(nl) && std::isfinite(nr));

        // Opt-in ComplementaryLattice on MultirateCaptureRoom & LongCaptureRoom: energy, RT60, Reset & flat injected power.
        auto capLat = std::make_unique<reverbs::MultirateCaptureRoom>();
        capLat->SetUseComplementaryDiffuser(true);
        CHECK(capLat->UseComplementaryDiffuser());
        capLat->Prepare(kRate, true, true);
        double capLatE = 0.0;
        std::vector<float> clRefL(512), clRefR(512);
        std::vector<double> capLatIr(static_cast<std::size_t>(kRate * 0.8), 0.0);
        for (std::size_t i = 0; i < capLatIr.size(); ++i)
        {
            float l = 0.0f, r = 0.0f;
            capLat->Process(i == 0 ? 0.8f : 0.0f, l, r);
            CHECK(std::isfinite(l) && std::isfinite(r));
            capLatIr[i] = 0.5 * (static_cast<double>(l) + static_cast<double>(r));
            if (i < 512)
            {
                clRefL[i] = l;
                clRefR[i] = r;
                capLatE += static_cast<double>(l) * l + static_cast<double>(r) * r;
            }
        }
        CHECK(capLatE > 1.0e-3 && capLatE < 20.0);
        CHECK(std::fabs(measureLowBandRt60(capLatIr, 300.0, kRate) / 0.45 - 1.0) < 0.08);
        capLat->Reset();
        for (int i = 0; i < 512; ++i)
        {
            float l = 0.0f, r = 0.0f;
            capLat->Process(i == 0 ? 0.8f : 0.0f, l, r);
            CHECK(math::BitsOf(l) == math::BitsOf(clRefL[static_cast<std::size_t>(i)]));
            CHECK(math::BitsOf(r) == math::BitsOf(clRefR[static_cast<std::size_t>(i)]));
        }

        // Direct HouseholderRoom per-line injection check (FDN feedback zeroed):
        // verifies sqrt(2)*(diffA, diffB) even/odd parity routing inside HouseholderRoom
        // preserves input power across 0..19.7 kHz within 0.022 dB (< 5e-3) and equalizes DC drive.
        {
            auto injRoom = std::make_unique<reverbs::HouseholderRoom>();
            CHECK(injRoom->UseComplementaryDiffuser());
            injRoom->Prepare(kRate);
            reverbs::HouseholderRoomTestAccess::DisableFeedback(*injRoom);
            for (double freq : {0.0, 200.0, 1000.0, 4000.0, 12000.0, 19733.0})
            {
                injRoom->Reset();
                double inPow = 0.0, evenPow = 0.0, oddPow = 0.0;
                bool sawEvenOddDiff = false;
                for (int n = 0; n < 24000; ++n)
                {
                    const double x = (freq == 0.0) ? 1.0 : std::sin(2.0 * kPi * freq * n / kRate);
                    double l = 0.0, r = 0.0;
                    injRoom->Process(x, l, r);
                    if (n >= 4000)
                    {
                        const double ev0 = reverbs::HouseholderRoomTestAccess::LastWrittenLine(*injRoom, 0);
                        const double od1 = reverbs::HouseholderRoomTestAccess::LastWrittenLine(*injRoom, 1);
                        if (ev0 != od1)
                            sawEvenOddDiff = true;
                        for (std::size_t line = 2; line < 8; line += 2)
                        {
                            CHECK(reverbs::HouseholderRoomTestAccess::LastWrittenLine(*injRoom, line) == ev0);
                            CHECK(reverbs::HouseholderRoomTestAccess::LastWrittenLine(*injRoom, line + 1) == od1);
                        }
                        inPow += x * x;
                        evenPow += ev0 * ev0;
                        oddPow += od1 * od1;
                    }
                }
                const double avgPow = 0.5 * (evenPow + oddPow);
                const double expectedPow = 0.35 * 0.35 * inPow;
                CHECK(std::fabs(avgPow / expectedPow - 1.0) < 5.0e-3);
                if (freq == 0.0)
                    CHECK(std::fabs(evenPow - oddPow) < 1.0e-4 * avgPow);
                else
                    CHECK(sawEvenOddDiff); // proves lattice branch ran rather than common-mode Schroeder fallback
            }
        }

        // Direct MultirateCaptureRoom & DiffuseRoom 300 Hz low-band broadband RMS parity check:
        // uses low-passed noise (avoiding single-sine FDN comb notches) to catch spectral tilt
        // (+2.9 dB / ~1.4x) if kA/kB regresses in either room.
        {
            auto mrLat = std::make_unique<reverbs::MultirateCaptureRoom>();
            auto mrSch = std::make_unique<reverbs::MultirateCaptureRoom>();
            mrLat->SetUseParaunitaryScatter(false);
            mrLat->SetUseComplementaryDiffuser(true);
            mrSch->SetUseParaunitaryScatter(false);
            mrSch->SetUseComplementaryDiffuser(false);
            mrLat->Prepare(kRate, true, true);
            mrSch->Prepare(kRate, true, true);

            const double lpPole = std::exp(-2.0 * kPi * 300.0 / kRate);
            auto nextSample = [lpPole, state = 0x123456789abcdef0ULL, lp = 0.0]() mutable
            {
                state = state * 6364136223846793005ULL + 1442695040888963407ULL;
                const auto hi = static_cast<long long>(state >> 32) - 2147483648LL;
                const double white = static_cast<double>(hi) / 2147483648.0;
                lp = lpPole * lp + (1.0 - lpPole) * white;
                return static_cast<float>(0.5 * lp);
            };

            auto runMrNoise = nextSample;
            double latSq = 0.0, schSq = 0.0;
            bool mrDiff = false;
            for (int n = 0; n < 96000; ++n)
            {
                const float x = runMrNoise();
                float ll = 0.0f, lr = 0.0f, sl = 0.0f, sr = 0.0f;
                mrLat->Process(x, ll, lr);
                mrSch->Process(x, sl, sr);
                if (math::BitsOf(ll) != math::BitsOf(sl) || math::BitsOf(lr) != math::BitsOf(sr))
                    mrDiff = true;
                if (n >= 12000)
                {
                    latSq += static_cast<double>(ll) * ll + static_cast<double>(lr) * lr;
                    schSq += static_cast<double>(sl) * sl + static_cast<double>(sr) * sr;
                }
            }
            CHECK(mrDiff);
            const double mrRatio = std::sqrt(latSq / schSq);
            CHECK(mrRatio >= 0.90 && mrRatio <= 1.10);

            auto drLat = std::make_unique<reverbs::DiffuseRoom>();
            auto drSch = std::make_unique<reverbs::DiffuseRoom>();
            reverbs::DiffuseRoomConfig latCfg {}, schCfg {};
            latCfg.rt60 = schCfg.rt60 = 0.90;
            latCfg.useParaunitaryScatter = schCfg.useParaunitaryScatter = false;
            latCfg.useComplementaryDiffuser = true;
            schCfg.useComplementaryDiffuser = false;
            drLat->Prepare(latCfg, kRate);
            drSch->Prepare(schCfg, kRate);

            auto runDrNoise = nextSample;
            double dLatSq = 0.0, dSchSq = 0.0;
            bool drDiff = false;
            for (int n = 0; n < 96000; ++n)
            {
                const float x = runDrNoise();
                float ll = 0.0f, lr = 0.0f, sl = 0.0f, sr = 0.0f;
                drLat->Process(x, x, ll, lr);
                drSch->Process(x, x, sl, sr);
                if (math::BitsOf(ll) != math::BitsOf(sl) || math::BitsOf(lr) != math::BitsOf(sr))
                    drDiff = true;
                if (n >= 12000)
                {
                    dLatSq += static_cast<double>(ll) * ll + static_cast<double>(lr) * lr;
                    dSchSq += static_cast<double>(sl) * sl + static_cast<double>(sr) * sr;
                }
            }
            CHECK(drDiff);
            const double drRatio = std::sqrt(dLatSq / dSchSq);
            CHECK(drRatio >= 0.90 && drRatio <= 1.10);
        }

        auto longRoom = std::make_unique<reverbs::LongCaptureRoom>();
        longRoom->Prepare(kRate);
        std::vector<double> longIr(static_cast<std::size_t>(kRate * 1.5), 0.0);
        for (std::size_t i = 0; i < longIr.size(); ++i)
        {
            double l = 0.0, r = 0.0;
            longRoom->Process(i == 0 ? 0.8 : 0.0, l, r);
            CHECK(std::isfinite(l) && std::isfinite(r));
            longIr[i] = 0.5 * (l + r);
        }
        const double longBassRt = measureLowBandRt60(longIr, 300.0, kRate);
        CHECK(std::fabs(longBassRt / 1.1 - 1.0) < 0.08);

        auto longLat = std::make_unique<reverbs::LongCaptureRoom>();
        longLat->SetUseComplementaryDiffuser(true);
        longLat->Prepare(kRate, longRoom.get()); // mismatched flag must calibrate fresh
        auto longLatFresh = std::make_unique<reverbs::LongCaptureRoom>();
        longLatFresh->SetUseComplementaryDiffuser(true);
        longLatFresh->Prepare(kRate);
        std::vector<double> longLatRefL(512), longLatRefR(512);
        std::vector<double> longLatIr(static_cast<std::size_t>(kRate * 1.5), 0.0);
        for (std::size_t i = 0; i < longLatIr.size(); ++i)
        {
            double l = 0.0, r = 0.0;
            longLat->Process(i == 0 ? 0.8 : 0.0, l, r);
            CHECK(std::isfinite(l) && std::isfinite(r));
            longLatIr[i] = 0.5 * (l + r);
            if (i < 512)
            {
                longLatRefL[i] = l;
                longLatRefR[i] = r;
                double fl = 0.0, fr = 0.0;
                longLatFresh->Process(i == 0 ? 0.8 : 0.0, fl, fr);
                CHECK(math::BitsOf(l) == math::BitsOf(fl));
                CHECK(math::BitsOf(r) == math::BitsOf(fr));
            }
        }
        CHECK(std::fabs(measureLowBandRt60(longLatIr, 300.0, kRate) / 1.1 - 1.0) < 0.08);
        longLat->Reset();
        for (int i = 0; i < 512; ++i)
        {
            double l = 0.0, r = 0.0;
            longLat->Process(i == 0 ? 0.8 : 0.0, l, r);
            CHECK(math::BitsOf(l) == math::BitsOf(longLatRefL[static_cast<std::size_t>(i)]));
            CHECK(math::BitsOf(r) == math::BitsOf(longLatRefR[static_cast<std::size_t>(i)]));
        }
    }

    // 4. DiffuseRoom: default Householder+Schroeder (opt-in flags false) and opt-in ComplementaryLattice + ParaunitaryScatter sleep, Reset parity & exact RT60.
    {
        auto room = std::make_unique<reverbs::DiffuseRoom>();
        reverbs::DiffuseRoomConfig cfg {};
        CHECK(!cfg.useParaunitaryScatter);
        CHECK(!cfg.useComplementaryDiffuser);
        cfg.rt60 = 0.90;
        cfg.useParaunitaryScatter = true;
        cfg.useComplementaryDiffuser = true;
        room->Prepare(cfg, kRate);
        CHECK(room->IsResting());
        double energy = 0.0;
        std::vector<float> refL(2048), refR(2048);
        std::vector<double> diffIr(static_cast<std::size_t>(kRate * 1.2), 0.0);
        for (std::size_t i = 0; i < diffIr.size(); ++i)
        {
            const float x = (i == 0) ? 0.7f : 0.0f;
            float l = 0.0f, r = 0.0f;
            room->Process(x, x, l, r);
            CHECK(std::isfinite(l) && std::isfinite(r));
            diffIr[i] = 0.5 * (static_cast<double>(l) + static_cast<double>(r));
            if (i < 2048)
            {
                refL[i] = l;
                refR[i] = r;
                energy += static_cast<double>(l) * l + static_cast<double>(r) * r;
            }
        }
        CHECK(energy > 1.0e-3 && energy < 20.0);
        const double diff250Rt = measureBandRt60(diffIr, 250.0, 1.4, kRate);
        CHECK(std::fabs(diff250Rt / 0.90 - 1.0) < 0.08);
        room->Reset();
        CHECK(room->IsResting());
        for (int i = 0; i < 512; ++i)
        {
            const float x = (i == 0) ? 0.7f : 0.0f;
            float l = 0.0f, r = 0.0f;
            room->Process(x, x, l, r);
            CHECK(math::BitsOf(l) == math::BitsOf(refL[static_cast<std::size_t>(i)]));
            CHECK(math::BitsOf(r) == math::BitsOf(refR[static_cast<std::size_t>(i)]));
        }
        for (int i = 0; i < static_cast<int>(kRate * 15.0); ++i)
        {
            float l = 0.0f, r = 0.0f;
            room->Process(0.0f, 0.0f, l, r);
            if (room->IsResting())
                break;
        }
        CHECK(room->IsResting());
    }

    // 5. MultirateCaptureRoom explicit opt-out matches pre-Wave-3 arm64 bit-exact FNV-1a hashes,
    //    LongCaptureRoom default-on is deterministic/reset-exact, ParaunitaryScatter sanitizes +-Inf/NaN,
    //    and high-rate DiffuseField (384 kHz) handles default scatter cleanly.
    {
        auto hashMulti = [](double sr) -> std::uint64_t {
            auto r = std::make_unique<reverbs::MultirateCaptureRoom>();
            r->SetUseComplementaryDiffuser(false);
            r->SetUseParaunitaryScatter(false);
            r->Prepare(sr, true, true);
            std::uint64_t h = 14695981039346656037ULL;
            for (int i = 0; i < 8192; ++i)
            {
                float l = 0.0f, rr = 0.0f;
                const float x = (i == 0) ? 0.8f : ((i < 64) ? (0.003f * static_cast<float>(i) - 0.1f) : 0.0f);
                r->Process(x, l, rr);
                h = (h ^ static_cast<std::uint64_t>(math::BitsOf(l))) * 1099511628211ULL;
                h = (h ^ static_cast<std::uint64_t>(math::BitsOf(rr))) * 1099511628211ULL;
            }
            return h;
        };
        auto l48 = std::make_unique<reverbs::LongCaptureRoom>();
        auto l48Copy = std::make_unique<reverbs::LongCaptureRoom>();
        CHECK(!l48->UseComplementaryDiffuser() && l48->UseParaunitaryScatter());
        l48->Prepare(48000.0);
        l48Copy->Prepare(48000.0, l48.get());
        std::vector<double> l48RefL(8192), l48RefR(8192);
        std::uint64_t hlDefault = 14695981039346656037ULL;
        for (int i = 0; i < 8192; ++i)
        {
            double l = 0.0, rr = 0.0, cl = 0.0, cr = 0.0;
            const double x = (i == 0) ? 0.8 : ((i < 64) ? (0.003 * static_cast<double>(i) - 0.1) : 0.0);
            l48->Process(x, l, rr);
            l48Copy->Process(x, cl, cr);
            CHECK(math::BitsOf(l) == math::BitsOf(cl) && math::BitsOf(rr) == math::BitsOf(cr));
            l48RefL[static_cast<std::size_t>(i)] = l;
            l48RefR[static_cast<std::size_t>(i)] = rr;
            hlDefault = (hlDefault ^ static_cast<std::uint64_t>(math::BitsOf(static_cast<float>(l)))) * 1099511628211ULL;
            hlDefault = (hlDefault ^ static_cast<std::uint64_t>(math::BitsOf(static_cast<float>(rr)))) * 1099511628211ULL;
        }
        l48->Reset();
        for (int i = 0; i < 512; ++i)
        {
            double l = 0.0, rr = 0.0;
            const double x = (i == 0) ? 0.8 : ((i < 64) ? (0.003 * static_cast<double>(i) - 0.1) : 0.0);
            l48->Process(x, l, rr);
            CHECK(math::BitsOf(l) == math::BitsOf(l48RefL[static_cast<std::size_t>(i)]));
            CHECK(math::BitsOf(rr) == math::BitsOf(l48RefR[static_cast<std::size_t>(i)]));
        }
        // LongCaptureRoom explicit opt-out recovers pre-Wave-3 bit-exact FNV-1a hash (including isolated Calibration).
        auto l48Off = std::make_unique<reverbs::LongCaptureRoom>();
        l48Off->SetUseComplementaryDiffuser(false);
        l48Off->SetUseParaunitaryScatter(false);
        l48Off->Prepare(48000.0, l48.get()); // mismatched flags must NOT reuse l48's default-on calibration
        CHECK(l48Off->ScatterMeanDelay() == 0.0);
        std::uint64_t hlOff = 14695981039346656037ULL;
        for (int i = 0; i < 8192; ++i)
        {
            double l = 0.0, rr = 0.0;
            const double x = (i == 0) ? 0.8 : ((i < 64) ? (0.003 * static_cast<double>(i) - 0.1) : 0.0);
            l48Off->Process(x, l, rr);
            hlOff = (hlOff ^ static_cast<std::uint64_t>(math::BitsOf(static_cast<float>(l)))) * 1099511628211ULL;
            hlOff = (hlOff ^ static_cast<std::uint64_t>(math::BitsOf(static_cast<float>(rr)))) * 1099511628211ULL;
        }
#if defined(__aarch64__) && defined(__clang__)
        CHECK(hashMulti(44100.0) == 0x27889d6097ab39c3ULL);
        CHECK(hashMulti(48000.0) == 0x513d56d3884bc239ULL);
        CHECK(hashMulti(96000.0) == 0xc84f841c86324fbfULL);
        CHECK(hashMulti(192000.0) == 0xf08837a50edaa6c5ULL);
        CHECK(hlOff == 0xfd3caf34380c7bfaULL);
#endif
        CHECK(hashMulti(48000.0) != 0ULL && hlDefault != 0ULL && hlOff != 0ULL && hlDefault != hlOff);

        // ParaunitaryScatter +-Inf / NaN direct sanitization
        reverbs::ParaunitaryScatter<8, 3> scatter;
        std::array<float, 4096> mem {};
        CHECK(scatter.PrepareColorless(mem.data(), mem.size(), 48000.0, 3));
        const float badIn[8] {
            std::numeric_limits<float>::infinity(),
            -std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::quiet_NaN(),
            0.5f, 0.0f, -0.5f, 0.0f, 0.0f
        };
        float badOut[8] {};
        scatter.Process(badIn, badOut);
        for (float v : badOut)
            CHECK(std::isfinite(v));

        // High-rate DiffuseField (384 kHz) with default scatter remains coupled & bounded.
        auto hiField = std::make_unique<reverbs::DiffuseField>();
        hiField->Prepare(reverbs::kLivingRoom, 384000.0);
        double hiEnergy = 0.0;
        for (int i = 0; i < 8192; ++i)
        {
            double f0 = 0.0, f1 = 0.0;
            hiField->Process(i == 0 ? 1.0 : 0.0, f0, f1);
            CHECK(std::isfinite(f0) && std::isfinite(f1));
            hiEnergy += f0 * f0 + f1 * f1;
        }
        CHECK(hiEnergy > 1.0e-3 && hiEnergy < 50.0);

        // 6. HouseholderRoom explicit opt-out bit-exact FNV-1a hashes & late stereo decorrelation (guards arm64 & x86_64 FMA).
        auto hhRun = [](double sr, bool lattice, bool scatter, double& tailDiff) -> std::uint64_t {
            auto r = std::make_unique<reverbs::HouseholderRoom>();
            r->SetUseComplementaryDiffuser(lattice);
            r->SetUseParaunitaryScatter(scatter);
            r->Prepare(sr);
            std::uint64_t h = 14695981039346656037ULL;
            tailDiff = 0.0;
            for (int i = 0; i < 48000; ++i)
            {
                double l = 0.0, rr = 0.0;
                const double x = (i == 0) ? 0.8 : ((i < 64) ? (0.003 * static_cast<double>(i) - 0.1) : 0.0);
                r->Process(x, l, rr);
                if (i >= 20000)
                    tailDiff = std::max(tailDiff, std::abs(l - rr));
                h = (h ^ math::BitsOf(l)) * 1099511628211ULL;
                h = (h ^ math::BitsOf(rr)) * 1099511628211ULL;
            }
            return h;
        };
        double hhDiff44 = 0.0, hhDiff48 = 0.0, hhDiff96 = 0.0, hhDiff192 = 0.0;
        const std::uint64_t h44 = hhRun(44100.0, false, false, hhDiff44);
        const std::uint64_t h48 = hhRun(48000.0, false, false, hhDiff48);
        const std::uint64_t h96 = hhRun(96000.0, false, false, hhDiff96);
        const std::uint64_t h192 = hhRun(192000.0, false, false, hhDiff192);
        CHECK(hhDiff44 > 5.0e-4 && hhDiff48 > 5.0e-4 && hhDiff96 > 5.0e-4 && hhDiff192 > 5.0e-4);
#if defined(__clang__) && (defined(__aarch64__) || (defined(__x86_64__) && defined(__FMA__)))
        CHECK(h44 == 0x6d6c204582a2b72cULL);
        CHECK(h48 == 0x13cd774d3ce603b2ULL);
        CHECK(h96 == 0x020319b2c349b34aULL);
        CHECK(h192 == 0x32901f813d444546ULL);
#endif
        double dt = 0.0, ds = 0.0, db = 0.0;
        (void)hhRun(48000.0, true, false, dt);
        (void)hhRun(48000.0, false, true, ds);
        (void)hhRun(48000.0, true, true, db);
        CHECK(dt > 5.0e-4 && ds > 5.0e-4 && db > 5.0e-4);

        // 7. HouseholderRoom post-Prepare SetUseParaunitaryScatter parity & multi-rate (22.05/192 kHz) RT60.
        {
            auto pre = std::make_unique<reverbs::HouseholderRoom>();
            pre->SetUseParaunitaryScatter(false);
            pre->Prepare(48000.0);
            auto post = std::make_unique<reverbs::HouseholderRoom>();
            post->Prepare(48000.0);
            post->SetUseParaunitaryScatter(false);
            post->Reset();
            for (int i = 0; i < 1024; ++i)
            {
                const double x = (i == 0) ? 0.7 : 0.0;
                double pl = 0.0, pr = 0.0, ql = 0.0, qr = 0.0;
                pre->Process(x, pl, pr);
                post->Process(x, ql, qr);
                CHECK(math::BitsOf(pl) == math::BitsOf(ql) && math::BitsOf(pr) == math::BitsOf(qr));
            }
            for (double sr : {22050.0, 192000.0})
            {
                auto r = std::make_unique<reverbs::HouseholderRoom>();
                r->Prepare(sr);
                std::vector<double> ir(static_cast<std::size_t>(sr * 1.5), 0.0);
                for (std::size_t i = 0; i < ir.size(); ++i)
                {
                    double l = 0.0, rr = 0.0;
                    r->Process(i == 0 ? 1.0 : 0.0, l, rr);
                    ir[i] = 0.5 * (l + rr);
                }
                CHECK(std::fabs(measureLowBandRt60(ir, 300.0, sr) / 1.1 - 1.0) < 0.08);
            }
        }

        // 8. DiffuseField multi-rate RT60 (8 kHz, 192 kHz), 96 kHz coherence on [2]/[4], and flag latching.
        {
            for (double sr : {8000.0, 192000.0})
            {
                auto df = std::make_unique<reverbs::DiffuseField>();
                df->Prepare(reverbs::kLivingRoom, sr);
                std::vector<double> ir(static_cast<std::size_t>(sr * 1.2), 0.0);
                for (std::size_t i = 0; i < ir.size(); ++i)
                {
                    double f0 = 0.0, f1 = 0.0;
                    df->Process(i == 0 ? 1.0 : 0.0, f0, f1);
                    ir[i] = f0;
                }
                CHECK(std::fabs(measureLowBandRt60(ir, 300.0, sr) / 0.5 - 1.0) < 0.10);
            }
            {
                auto df96 = std::make_unique<reverbs::DiffuseField>();
                df96->Prepare(reverbs::kLivingRoom, 96000.0);
                df96->SetSeparation(0.5);
                filters::Biquad loA = filters::Design(filters::Shape::LowPass, 60.0, 0.7071, 0.0, 96000.0), loB = loA;
                filters::Biquad hiA = filters::Design(filters::Shape::HighPass, 2000.0, 0.7071, 0.0, 96000.0), hiB = hiA;
                math::Random noise(19);
                double loAB = 0.0, loAA = 0.0, loBB = 0.0, hiAB = 0.0, hiAA = 0.0, hiBB = 0.0;
                for (int n = 0; n < static_cast<int>(96000 * 6); ++n)
                {
                    double f0 = 0.0, f1 = 0.0;
                    df96->Process(noise.Bipolar(), f0, f1);
                    const double lx = loA.Process(f0), ly = loB.Process(f1);
                    const double hx = hiA.Process(f0), hy = hiB.Process(f1);
                    if (n >= 96000)
                    {
                        loAB += lx * ly; loAA += lx * lx; loBB += ly * ly;
                        hiAB += hx * hy; hiAA += hx * hx; hiBB += hy * hy;
                    }
                }
                CHECK(loAB / std::sqrt(loAA * loBB) > 0.85);
                CHECK(std::fabs(hiAB / std::sqrt(hiAA * hiBB)) < 0.15);
            }
            auto latchedDf = std::make_unique<reverbs::DiffuseField>();
            latchedDf->Prepare(reverbs::kLivingRoom, 48000.0);
            std::vector<double> before(512);
            for (int i = 0; i < 512; ++i)
            {
                double f0 = 0.0, f1 = 0.0;
                latchedDf->Process(i == 0 ? 1.0 : 0.0, f0, f1);
                before[static_cast<std::size_t>(i)] = f0;
            }
            latchedDf->SetUseParaunitaryScatter(false); // takes effect only on next Prepare()
            latchedDf->Clear();
            for (int i = 0; i < 512; ++i)
            {
                double f0 = 0.0, f1 = 0.0;
                latchedDf->Process(i == 0 ? 1.0 : 0.0, f0, f1);
                CHECK(math::BitsOf(f0) == math::BitsOf(before[static_cast<std::size_t>(i)]));
            }
        }

        // 9. MultirateCaptureRoom multi-rate RT60 (8 kHz, 192 kHz) and flag latching.
        {
            for (double sr : {8000.0, 192000.0})
            {
                auto cap = std::make_unique<reverbs::MultirateCaptureRoom>();
                cap->Prepare(sr, true, true);
                std::vector<double> ir(static_cast<std::size_t>(sr * 0.8), 0.0);
                for (std::size_t i = 0; i < ir.size(); ++i)
                {
                    float l = 0.0f, r = 0.0f;
                    cap->Process(i == 0 ? 0.8f : 0.0f, l, r);
                    ir[i] = 0.5 * (static_cast<double>(l) + static_cast<double>(r));
                }
                CHECK(std::fabs(measureLowBandRt60(ir, 300.0, sr) / 0.45 - 1.0) < 0.10);
            }
            auto capLatch = std::make_unique<reverbs::MultirateCaptureRoom>();
            capLatch->Prepare(48000.0, true, true);
            const double activeMean = capLatch->ScatterMeanDelay();
            CHECK(activeMean > 0.0);
            std::vector<float> refL(512);
            for (int i = 0; i < 512; ++i)
            {
                float l = 0.0f, r = 0.0f;
                capLatch->Process(i == 0 ? 0.8f : 0.0f, l, r);
                refL[static_cast<std::size_t>(i)] = l;
            }
            capLatch->SetUseParaunitaryScatter(false); // must stay latched until next Prepare()
            CHECK(capLatch->ScatterMeanDelay() == activeMean);
            capLatch->Reset();
            for (int i = 0; i < 512; ++i)
            {
                float l = 0.0f, r = 0.0f;
                capLatch->Process(i == 0 ? 0.8f : 0.0f, l, r);
                CHECK(math::BitsOf(l) == math::BitsOf(refL[static_cast<std::size_t>(i)]));
            }
        }

        // 10. DiffuseRoom opt-in scatter/lattice multi-rate RT60 (8 kHz, 192 kHz) and diffuserGain == 0 gate.
        for (double sr : {8000.0, 192000.0})
        {
            auto room = std::make_unique<reverbs::DiffuseRoom>();
            reverbs::DiffuseRoomConfig cfg {};
            cfg.rt60 = 0.90;
            cfg.useParaunitaryScatter = true;
            cfg.useComplementaryDiffuser = true;
            room->Prepare(cfg, sr);
            std::vector<double> ir(static_cast<std::size_t>(sr * 1.2), 0.0);
            for (std::size_t i = 0; i < ir.size(); ++i)
            {
                const float x = (i == 0) ? 0.7f : 0.0f;
                float l = 0.0f, r = 0.0f;
                room->Process(x, x, l, r);
                ir[i] = 0.5 * (static_cast<double>(l) + static_cast<double>(r));
            }
            CHECK(std::fabs(measureLowBandRt60(ir, 150.0, sr) / 0.90 - 1.0) < 0.08);
        }
        {
            auto latOnZero = std::make_unique<reverbs::DiffuseRoom>();
            auto latOffZero = std::make_unique<reverbs::DiffuseRoom>();
            reverbs::DiffuseRoomConfig onCfg {}, offCfg {};
            onCfg.rt60 = offCfg.rt60 = 0.90;
            onCfg.diffuserGain = offCfg.diffuserGain = 0.0;
            onCfg.useComplementaryDiffuser = true;
            offCfg.useComplementaryDiffuser = false;
            latOnZero->Prepare(onCfg, kRate);
            latOffZero->Prepare(offCfg, kRate);
            for (int i = 0; i < 4096; ++i)
            {
                const float x = (i == 0) ? 0.7f : 0.0f;
                float al = 0.0f, ar = 0.0f, bl = 0.0f, br = 0.0f;
                latOnZero->Process(x, x, al, ar);
                latOffZero->Process(x, x, bl, br);
                CHECK(math::BitsOf(al) == math::BitsOf(bl) && math::BitsOf(ar) == math::BitsOf(br));
            }
        }
    }
}

int main()
{
    ImagesAreTheReflectedPaths();
    DecayMeetsTheReverberationTime();
    LevelMeetsSabine();
    SeparationSharesTheBass();
    CoincidentMicrophones();
    ChurchDecayControlsTheTail();
    ChurchLateArrivalsFollowTheRate();
    CancellingSourcesWakeTheChurch();
    HouseholderTailReachesDigitalSilence();
    AcousticCaptureGeometryAndDecay();
    AcousticCaptureRendersTheRoom();
    MultirateCaptureConversion();
    LongRoomDecayAndLifecycle();
    HouseholderEarlyReflectionsAndReset();
    HouseholderStereoTail();
    ConcertHallGeometryAndReflectionPaths();
    ConcertHallDiffuserEchoesStayApart();
    ConcertHallDecayAndSampleRates();
    ConcertHallBufferSplitAndGlideInvariance();
    ConcertHallStereoBalanceAndWalshOrthogonality();
    SinglePrecisionScattering();
    DiffuseRoomScatterAbsorptionAndDecay();
    AbsorptionRelaxationCrossfadeAndBlockParity();
    SpringReverbDispersionAndStability();
    SpringReverbProcessBlockAndParityTests();
    HighRateReverbTailsAndReset();
    AirAbsorptionIsoAndShelfFit();
    EarlyReflectionScatterAllpassAndReset();
    ReverbsWave11AdversarialRegressions();
    ReverbsPassCW8ResetAndHardeningTests();
    ParaunitaryScatterAndShimmerFdnChecks();
    CheckRamanujanMesh();
    ReverbsOptInParaunitaryAndComplementaryChecks();
    return protocodus::dsp::testing::Finish("ProtocodusDSP.Reverbs");
}
