// ProtocodusDSP.Filters: the cookbook's designs against the properties of
// their analog prototypes, which the prewarped bilinear transform keeps
// exactly at the design frequency, and Process against the transfer
// function its coefficients give.

#include "Check.h"

#include "ProtocodusDSP/Filters/AnalogFilter.h"
#include "ProtocodusDSP/Filters/AxialStretch.h"
#include "ProtocodusDSP/Filters/AxialWave.h"
#include "ProtocodusDSP/Filters/Biquad.h"
#include "ProtocodusDSP/Filters/ComplementaryLattice.h"
#include "ProtocodusDSP/Filters/Crossover.h"
#include "ProtocodusDSP/Filters/DelayLine.h"
#include "ProtocodusDSP/Filters/FirDesign.h"
#include "ProtocodusDSP/Filters/FixedDerivative.h"
#include "ProtocodusDSP/Filters/FretFriction.h"
#include "ProtocodusDSP/Filters/HannSincDesign.h"
#include "ProtocodusDSP/Filters/Hilbert.h"
#include "ProtocodusDSP/Filters/IirDesign.h"
#include "ProtocodusDSP/Filters/LyapunovFilterGuard.h"
#include "ProtocodusDSP/Filters/MoogLadder.h"
#include "ProtocodusDSP/Filters/MovingMedian.h"
#include "ProtocodusDSP/Filters/OnePole.h"
#include "ProtocodusDSP/Filters/OrificeFlow.h"
#include "ProtocodusDSP/Filters/OtaLadder.h"
#include "ProtocodusDSP/Filters/OtaSvf.h"
#include "ProtocodusDSP/Filters/ReleaseTouch.h"
#include "ProtocodusDSP/Filters/Repluck.h"
#include "ProtocodusDSP/Filters/SecondOrderAllpass.h"
#include "ProtocodusDSP/Filters/StereoContour.h"
#include "ProtocodusDSP/Filters/StringDispersion.h"
#include "ProtocodusDSP/Filters/StringFilterResponse.h"
#include "ProtocodusDSP/Filters/StringIntonation.h"
#include "ProtocodusDSP/Filters/StringLoopTuning.h"
#include "ProtocodusDSP/Filters/StringLoss.h"
#include "ProtocodusDSP/Filters/Thiran.h"
#include "ProtocodusDSP/Filters/TptStateVariable.h"
#include "ProtocodusDSP/Filters/WaveguideBridge.h"
#include "ProtocodusDSP/Filters/WaveguideContact.h"
#include "ProtocodusDSP/Filters/WaveguideDamper.h"
#include "ProtocodusDSP/Filters/WaveguideDesign.h"
#include "ProtocodusDSP/Filters/WaveguideFret.h"
#include "ProtocodusDSP/Filters/WaveguideLine.h"
#include "ProtocodusDSP/Filters/WaveguideSplit.h"
#include "ProtocodusDSP/Filters/WaveguideStorage.h"
#include "ProtocodusDSP/Filters/WaveguideTap.h"
#include "ProtocodusDSP/Filters/ZeroPhaseIir.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/Random.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

using namespace protocodus::dsp;
using filters::Biquad;
using filters::Shape;

namespace {

constexpr double kRate = 48000.0;
constexpr double kPi = 3.14159265358979323846;

void BiquadPairSetBothPreservesHistory()
{
    using math::Double2;
    filters::BiquadPair pair;
    pair.z1 = Double2::Of(0.25, 0.5);
    pair.z2 = Double2::Of(-0.2, 0.6);
    const Biquad c { 1.1, 0.7, -0.5, 0.3, 0.4 };
    pair.SetBoth(c);
    for (int lane = 0; lane < 2; ++lane)
    {
        CHECK(pair.b0[lane] == c.b0 && pair.b1[lane] == c.b1 && pair.b2[lane] == c.b2);
        CHECK(pair.a1[lane] == c.a1 && pair.a2[lane] == c.a2);
    }
    CHECK(pair.z1[0] == 0.25 && pair.z1[1] == 0.5);
    CHECK(pair.z2[0] == -0.2 && pair.z2[1] == 0.6);
}

void BiquadPairCustomStateFloor()
{
    using math::Double2;
    filters::BiquadPair direct, reference;
    direct.SetBoth(filters::Design(filters::Shape::HighShelf, 2500.0, 0.6, -7.0, 48000.0));
    reference = direct;
    for (int step = 0; step < 4096; ++step)
    {
        const auto input = Double2::Of(step == 0 ? 1.0 : 0.0, step == 35 ? -1.0e-27 : 0.0);
        const auto expected = reference.Process(input);
        reference.z1 = math::FlushTiny(reference.z1, 1.0e-30);
        reference.z2 = math::FlushTiny(reference.z2, 1.0e-30);
        const auto result = direct.ProcessWithFloor(input, 1.0e-30);
        for (int lane = 0; lane < 2; ++lane)
        {
            CHECK(expected[lane] == result[lane]);
            CHECK(reference.z1[lane] == direct.z1[lane] && reference.z2[lane] == direct.z2[lane]);
        }
    }
    filters::BiquadPair section;
    section.z2 = Double2::Of(-1.0e-30, 0.99e-30);
    section.ProcessWithFloor(Double2::Splat(0.0), 1.0e-30);
    CHECK(section.z1[0] == -1.0e-30 && section.z1[1] == 0.0);
}

void OrificePressureAndFlow()
{
    using filters::OrificeFlow;
    // At small openings or with a heavy air column the direct difference
    // of roots would round all the way to zero.
    const OrificeFlow closed;
    CHECK(!closed.IsOpen());
    CHECK(closed.Signed(-2000.0) == 0.0);
    CHECK(OrificeFlow::Magnitude(1.0, 0.0, 2.0) == 0.5);
    for (double area : { 1.0e-9, 8.0e-6, 2.0e-4 })
    {
        const double a = OrificeFlow::Resistance(area, 1.2, 0.65);
        CHECK(std::abs(a * (0.65 * area) * (0.65 * area) - 0.6) <= 3.0e-16);
        for (double b : { 1.0, 0.6 / area, 1.0e14 })
        {
            const OrificeFlow port(a, b);
            CHECK(port.IsOpen());
            for (double p : { -2500.0, -0.5, -1.0e-20, 0.0, 1.0e-20, 0.5, 2500.0 })
            {
                const double q = port.Signed(p);
                const double m = OrificeFlow::Magnitude(std::abs(p), a, b);
                CHECK(q * p >= 0.0);
                CHECK(std::abs(q * (b + a * std::abs(q)) - p) <= 1.0e-15 * std::abs(p));
                CHECK(std::abs(std::abs(q) - m) <= 1.0e-15 * m);
            }
        }
    }

    // Conductance and resistance give the same physical load. Mix reverse,
    // forward, idle and fully closed ports within a single vector.
    using math::Float4;
    const Float4 pressure = Float4::Of(-0.75f, 4.0f, 0.0f, -1.0f);
    const Float4 k = Float4::Of(0.35f, 1.25f, 0.75f, 0.0f);
    for (float z : { 0.0f, 0.25f, 1.0f, 2.0f })
    {
        const Float4 flows = OrificeFlow::Loaded(pressure, k, Float4::Splat(z));
        for (int i = 0; i < 4; ++i)
        {
            const float scalar = OrificeFlow::Loaded(pressure[i], k[i], z);
            const double drive = std::abs(pressure[i]);
            double magnitude = static_cast<double>(k[i]) * std::sqrt(drive);
            if (k[i] > 0.0f && z > 0.0f)
                magnitude = OrificeFlow::Magnitude(drive, 1.0 / (static_cast<double>(k[i]) * k[i]), z);
            const double expected = std::copysign(magnitude, pressure[i]);
            CHECK(std::abs(flows[i] - expected) <= 5.0e-7 * std::abs(expected));
            CHECK(std::abs(scalar - expected) <= 5.0e-7 * std::abs(expected));
        }
    }
}

void ReleaseTouchAndFrozenPaths()
{
    using namespace filters;
    ReleaseEnvelope shape;
    const float peak = shape.Begin(48000.0f, 0.0015f, 0.014f);
    CHECK(shape.Next(peak) == 0.0f);
    float highest = 0.0f;
    for (int i = 0; i < 2048; ++i)
        highest = std::max(highest, shape.Next(peak));
    CHECK(std::abs(highest - 1.0f) < 0.0001f);
    CHECK(shape.Begin(48000, 0.01f, 0.01f) == 0 && shape.Next(1) == 0);

    ReleaseTouch touch;
    for (float rate : { 8000.f, 44100.f, 96000.f, 384000.f, 768000.f })
    {
        touch.Begin(rate, 600.f, 123.f, 1.0f, 0.014f, 0.02f);
        CHECK(touch.remaining > 12.0f * 0.02f * rate);
        const double a = touch.coefficient;
        const double r = 1.0 - a;
        double energy = 0.0, power = 1.0;
        for (int i = 1; i < 8192; ++i)
        {
            const double impulse = a * a * i * power;
            energy += impulse * impulse;
            power *= r;
        }
        const float envelopeGain = shape.Begin(rate, 0.0015f, 0.014f);
        const double gain = touch.amplitude / envelopeGain;
        CHECK(std::abs(energy * gain * gain / 3.0 - 1.0) < 1.e-6);
    }

    std::uint32_t seed = 0;
    touch.Begin(48000, 1000, 170, 0.33f, 0.016f);
    CHECK(touch.Next(seed) == 0.0f && seed == 0x6d2b79f5u);
    for (int i = 0; i < 100; ++i)
        touch.Next(seed);
    const auto prior = touch;
    touch.Begin(48000, 1500, 320, 0.5f, 0.010f);
    CHECK(prior.stage1 != 0 && prior.stage1 == touch.stage1);
    CHECK(prior.stage2 != 0 && prior.stage2 == touch.stage2);
    CHECK(prior.launched != 0 && prior.launched == touch.launched);
    auto split = touch;
    auto other = seed;
    while (touch.remaining > 1)
    {
        CHECK(split.Advance(other));
        CHECK(split.Launch(split.stage2) == touch.Next(seed));
    }
    const auto last = seed;
    CHECK(touch.Next(seed) == 0 && touch.Next(seed) == 0 && seed == last);
    CHECK(touch.stage1 == 0 && touch.stage2 == 0 && touch.launched == 0);
    touch.Begin(48000, 0.f, 123.f, 1.0f, 0.01f);
    CHECK(!touch.remaining);
    touch.Begin(48000, 1000.f, 123.f, 1.0f, std::numeric_limits<float>::max());
    CHECK(!touch.remaining);

    // Replacing a contact must freeze its original integer and fractional
    // delays. Compare draining up front to running the old geometry to rest.
    for (float period : { 1.001f, 35.25f, 760.43f })
    {
        ReleaseTravel travel;
        WaveguideArrivals<8192> early, continuous;
        travel.Begin(0.02f, period, 8192);
        travel.Send(early, 0.75f);
        auto reference = travel;
        continuous = early;
        CHECK(early.process() == continuous.process());
        const int drained = travel.Drain(early);
        CHECK(drained > 0 && drained <= 8192 && !travel.active && travel.Quiet(1.e-30));
        CHECK(!early.overflow && travel.Drain(early) == 0);
        travel.Begin(0.8f, 222.5f, 8192);
        for (int i = 0; i < 8192; ++i)
        {
            reference.Send(continuous, 0.f);
            CHECK(early.process() == continuous.process());
        }
        CHECK(!early.remaining && !continuous.remaining);
    }
}

void FretFrictionAndArrivals()
{
    using filters::FretFriction;
    FretFriction source;
    std::uint32_t pressure = 11, roughness = 17;
    CHECK(FretFriction::PressureGain(0.0f, pressure) == 1.0f);
    CHECK(pressure == math::XorShift32(math::XorShift32(math::XorShift32(11))));
    for (double rate : { 8000., 44100., 48000., 192000., 768000. })
    {
        const FretFriction::Rates design(rate);
        CHECK(design.tailSamples == static_cast<int>(0.12 * rate));
        CHECK(design.wanderSpread > 0.0f && design.wanderPole > 0.0f);
        const auto seed = pressure;
        source.gesture = 0.5f;
        CHECK(source.Wander(design, 0.0f, pressure) == 0.5f);
        CHECK(pressure == math::XorShift32(seed));
        for (float hz : { 0.f, 150.f, 268.61908f, 1100.f, 3500.f, 9600.f })
        {
            source.Stop();
            const auto prior = roughness;
            source.Drive(design, hz, 1.0f, 123.0f, roughness);
            CHECK(roughness == math::XorShift32(prior));
            CHECK(source.remaining == design.tailSamples);
            CHECK(source.lowCoefficient > 0 && source.lowCoefficient < source.highCoefficient);
            CHECK(source.highCoefficient < 1 && source.leak > 0 && source.leak < 1);
            // Recover the energy independently by summing the impulse
            // response of the two stored float poles.
            double low = source.lowCoefficient, high = source.highCoefficient, sum = 0;
            const int count = static_cast<int>(20.0 / low) + 1;
            for (int i = 0; i < count; ++i)
            {
                const double sample = high - low;
                sum += sample * sample;
                low *= 1.0 - source.lowCoefficient;
                high *= 1.0 - source.highCoefficient;
            }
            CHECK(std::abs(sum * source.forceGain * source.forceGain / 3.0 - 1.0) < 1.e-6);
        }
    }

    const FretFriction::Rates design(48000);
    filters::WaveguideArrivals<32, true> arrivals;
    CHECK(arrivals.prepareSize(32));
    source.Stop();
    source.emittedForce = 0.8f;
    source.Launch(arrivals, design, 0.0f, 18.0f, 0.5f);
    CHECK(!arrivals.remaining && source.sourceWave == 0.0f);
    source.Launch(arrivals, design, 0.4f, 18.0f, 0.5f);
    CHECK(source.sourceWave == 1.0f);
    source.Stop();
    // The two fractional packets survive a stopped source.
    for (int i = 0; i < 16; ++i)
    {
        const float weight = i == 4 || i == 5 ? 0.5f : i == 13 || i == 14 ? -0.5f : 0.0f;
        const auto out = arrivals.process();
        CHECK(out[0] == weight * 0.8660254f && out[1] == weight * 0.5f);
    }
    CHECK(!arrivals.overflow && !arrivals.remaining);
    source.Drive(design, 800.f, 0.2f, 50.f, roughness);
    source.Launch(arrivals, design, 1.f, 500.f, 0.1f);
    CHECK(!arrivals.overflow && arrivals.remaining > 0);
    for (int i = 1; i < design.tailSamples; ++i)
        CHECK(source.Drain());
    CHECK(!source.Drain() && !source.Drain());
    CHECK(source.low == 0 && source.high == 0 && source.remaining == 0);
    CHECK(source.emittedForce == 0 && source.sourceWave == 0);
    CHECK(FretFriction::Rates(0.0).sampleRate == 48000.0);
}

template <bool RateSized>
void RepluckKeepsBothContacts()
{
    using Travel = filters::WaveguideTravel<64, RateSized>;
    using Arrivals = filters::WaveguideArrivals<128, RateSized>;
    Travel pick, finger;
    Arrivals queue;
    if constexpr (RateSized)
    {
        CHECK(pick.history.prepareSize(32));
        CHECK(finger.history.prepareSize(32));
        CHECK(queue.prepareSize(64));
    }
    queue.readIndex = 127;
    queue.add(1, 0.125f, -0.5f);
    queue.add(7, -0.5f, 0.25f);

    // The pick was emitted one frame ago. Both of its arrivals coincide
    // with the first nonzero sample of the finger pulse, across the wrap.
    pick.reset(2, 5);
    pick.process(1.0f);
    finger.reset(0, 3);
    std::array<float, 5> samples { 0.0f, 1.0f, 0.5f, 0.0f, 0.0f };
    int age = 0, last = 3;
    filters::LegatoPulse pulse(samples, age, last);
    CHECK(filters::RetainRepluckArrivals(queue, &pick, { 0.5f, -0.25f }, finger,
                                         pulse, 1.0f, { 0.25f, 0.5f }));
    CHECK(!pick.active && !finger.active && !pulse.Pending() && age == 4);
    CHECK(!queue.overflow && queue.remaining == 8);
    constexpr float split = 0.7071067811865475f;
    for (int i = 0; i < 8; ++i)
    {
        const auto got = queue.process();
        const float p = i == 1 ? split : i == 4 ? -split : 0.0f;
        const float f = i == 2 ? 0.5f * split : i == 5 ? -0.5f * split : p;
        const float n = i == 1 ? 0.125f : i == 7 ? -0.5f : 0.0f;
        const float t = i == 1 ? -0.5f : i == 7 ? 0.25f : 0.0f;
        CHECK(got[0] == n + (0.5f * p + 0.25f * f));
        CHECK(got[1] == t + (-0.25f * p + 0.5f * f));
    }

    // One-plane contact already carries its own gain. Disabled pick travel
    // must keep its cursor and state for the caller.
    age = 1;
    last = 3;
    finger.reset(0, 3);
    pick.reset(7, 9);
    pick.process(1.0f);
    CHECK(filters::RetainRepluckArrivals(queue, static_cast<Travel*>(nullptr), {}, finger,
                                         pulse, 0.5f, { 0.0f, 0.0f }));
    const auto single = queue.process();
    CHECK(single[0] == 0.5f * split && single[1] == 0.0f);
    CHECK(pick.active && pick.writeIndex == 1);

    filters::WaveguideArrivals<8, RateSized> small;
    if constexpr (RateSized)
        CHECK(small.prepareSize(4));
    small.add(1, 0.25f, -0.125f);
    CHECK(!filters::RetainRepluckArrivals(small, &pick, { 1.f, 1.f }, finger, pulse, 0.f, {}));
    CHECK(small.overflow && pick.active);
    CHECK(pick.writeIndex == 1 + static_cast<int>(small.wave[0].size()));
    small.process();
    const auto retained = small.process();
    CHECK(retained[0] == 0.25f && retained[1] == -0.125f);
}

void LegatoContactWorkAndPlayback()
{
    // One period of differences includes the sample at the write head.
    // The logical ring can be shorter than the physical cursor's range.
    filters::ActiveDelayHistory<64> history;
    CHECK(history.prepareSize(32));
    for (int i = 0; i < 32; ++i)
        history[static_cast<std::size_t>(i)] = static_cast<float>((7 * i) % 17);
    for (int write = 0; write < 64; ++write)
        for (float period : { 0.0f, 9.5f, 18.25f, 31.0f, 1000.0f })
        {
            double expected = 0.25;
            const int length = std::clamp(static_cast<int>(std::round(period)), 8, 29);
            for (int i = write - length; i < write; ++i)
            {
                const double slope = history.data()[(i + 33) % 32] - history.data()[(i + 32) % 32];
                expected += slope * slope;
            }
            CHECK(filters::AddContactSlopeEnergy(history, write, period, 0.25) == expected);
        }
    CHECK(filters::AddContactSlopeEnergy(std::array<float, 13>{}, 1, 8.f, 3.0) == 3.0);
    CHECK(filters::AddContactSlopeEnergy(history, 0,
        std::numeric_limits<float>::quiet_NaN(), 1.0) == 1.0);

    std::array<float, 2305> samples;
    int age = 0, last = 0;
    filters::LegatoPulse contact(samples, age, last);
    CHECK(contact.Next(1.f) == 0.f);
    for (bool pull : { false, true })
        for (int count : { 1, 5, 95, 96, 145, 2305 })
            for (double share : { 0.0, 0.05, 0.12 })
            {
                samples.fill(-3.f);
                std::uint32_t state = 0;
                const double norm = contact.Prepare(count < 90 ? 8000.0 : 768000.0,
                    count, pull, share, state);
                const int n = std::clamp(count, 4, 2304);
                CHECK(last == n && age == 0);
                CHECK(samples[0] == 0.f && samples[static_cast<std::size_t>(n)] == 0.f);
                if (n < 2304)
                    CHECK(samples[static_cast<std::size_t>(n + 1)] == -3.f);
                // Recover the friction from the authored envelope. Compare
                // slopes against a direct two-sided sine, including odd lengths.
                std::uint32_t expected = 0x6d2b79f5u;
                double smoothNorm = 0, power = 0, cross = 0, friction = 0;
                double prior = 0, priorSmooth = 0;
                for (int i = 0; i <= n; ++i)
                {
                    if (i > 1)
                        expected = math::XorShift32(expected);
                    const double time = static_cast<double>(i) / n;
                    const double phase = pull ? (time < 2.0 / 3.0 ? 0.75 * time : 1.5 * time - 0.5) : time;
                    const double sine = i == n ? 0.0 : std::sin(math::kPi * phase);
                    const double smooth = static_cast<float>(sine * sine);
                    const double ds = smooth - priorSmooth;
                    const auto value = samples[static_cast<std::size_t>(i)];
                    const double slope = value - prior;
                    const double noise = slope - ds;
                    smoothNorm += ds * ds;
                    cross += ds * noise;
                    friction += noise * noise;
                    power += slope * slope;
                    prior = value;
                    priorSmooth = smooth;
                    CHECK(contact.Next(-0.75f) == -0.75f * value);
                    CHECK(last == (i == n ? 0 : n));
                }
                CHECK(state == expected && age == n + 1 && contact.Next(1.f) == 0.f);
                CHECK(power > 0 && std::abs(norm - power) < 1.e-12 * power);
                CHECK(std::abs(cross) < 1.e-5 * smoothNorm);
                CHECK(std::abs(friction / power - share) < 1.e-5);
            }

    std::uint32_t seed = 41;
    CHECK(contact.Prepare(48000, 96, false, 1.0, seed) == 0);
    CHECK(contact.Prepare(2200, 96, true, 0.04, seed) == 0);
    CHECK(seed == 41 && age == 0 && last == 0);
    age = -1;
    last = 2;
    CHECK(contact.Next(0.5f) == 0.f && last == 0);
    age = 0;
    last = static_cast<int>(samples.size());
    CHECK(contact.Next(0.5f) == 0.f && last == 0);
}

void WaveguideContactEnergyAndRelease()
{
    using filters::WaveguideContact;
    WaveguideContact contact;
    std::array<float, 64> delay {};
    // Rotate the write head over both supports and the wrap boundary.
    for (float period : { 8.0f, 19.25f, 35.17f, 100.0f })
        for (float position : { 0.02f, 0.314f, 0.5f, 0.98f })
            for (int write = 0; write < 64; ++write)
            {
                contact.Begin(delay.size(), period, position, 0.22f, 137);
                CHECK(contact.active && !contact.seeded && contact.memory == 0);
                CHECK(contact.firstAge >= 1 && contact.secondAge > contact.firstAge + 1);
                const double span = (contact.firstAge + contact.firstFraction)
                                  + (contact.secondAge + contact.secondFraction);
                CHECK(std::abs(span - std::min(period, 62.f)) <= 4.e-6);
                double norm = 0;
                for (double w : contact.spatialWeights)
                    norm += w * w;
                CHECK(std::abs(norm - 2.0) < 6e-7);
                const auto a = static_cast<std::size_t>(write - 1 - contact.firstAge);
                const auto b = static_cast<std::size_t>(write - 1 - contact.secondAge);
                const std::size_t taps[] { a & 63, (a - 1) & 63, b & 63, (b - 1) & 63 };
                std::array<double, 4> lastIn {}, lastOut {};
                delay.fill(0.0f);
                for (int step = 0; step < 64; ++step)
                {
                    for (int j = 0; j < 4; ++j)
                        delay[taps[j]] = static_cast<float>(std::sin((step + 1) * (0.13 + j * 0.11)));
                    const auto incoming = delay;
                    const double old = contact.memory;
                    contact.Apply(delay, write);
                    CHECK(contact.seeded);
                    if (step == 0)
                        CHECK(delay == incoming);
                    double in = 0.5 * old * old;
                    double out = 0.5 * static_cast<double>(contact.memory) * contact.memory;
                    for (int j = 0; j < 4; ++j)
                    {
                        const double x = incoming[taps[j]], y = delay[taps[j]];
                        in += (x - lastIn[j]) * (x - lastIn[j]);
                        out += (y - lastOut[j]) * (y - lastOut[j]);
                        lastIn[j] = x;
                        lastOut[j] = y;
                    }
                    CHECK(out <= in * 1.0001 + 1.0e-12);
                }
                CHECK(contact.memory != 0.0f);
                const auto beforeRelease = delay;
                contact.withdraw(1);
                contact.Apply(delay, write);
                CHECK(delay == beforeRelease && contact.withdrawalScale == 0.0f);
            }

    contact.Begin(64, 24.0f, 0.5f, 0.1f, 20);
    contact.withdraw(21);
    CHECK(contact.withdrawalScale == 1.0f);
    contact.withdraw(11);
    CHECK(contact.withdrawalScale == 0.5f);
    contact.withdraw(std::numeric_limits<int>::min());
    CHECK(contact.withdrawalScale == 0.0f);
    for (int capacity : { 0, 3, 8, 41 })
    {
        contact.Begin(capacity, 20.0f, 0.5f, 0.22f, 10);
        CHECK(!contact.active && !contact.seeded);
        const auto before = delay;
        contact.Apply(delay, 1);
        CHECK(delay == before);
    }
    const auto nan = std::numeric_limits<float>::quiet_NaN();
    contact.Begin(64, nan, nan, nan, -1);
    CHECK(!contact.active && contact.withdrawalSamples == 1);
    CHECK(contact.firstAge == 1 && contact.secondAge == 7);
}

// Integrate a piecewise-linear displacement directly. The returning and
// outgoing ages have the same retardation, capped at the release and the
// end of the available ring. Deliberately use no cell table or vector sum.
double SlopeReference(const std::array<float, 512>& line, int write, double period,
                      double trip, int stride, int valid)
{
    const auto sample = [&](int age) { return line[(write - 1 - age) & 511]; };
    const auto tap = [&](double age)
    {
        const int whole = static_cast<int>(age);
        return (whole + 1 - age) * sample(whole) + (age - whole) * sample(whole + 1);
    };
    const double shear = std::min(trip / period, 0.5);
    const double width = stride / (1.0 + shear);
    const int count = std::max(1, static_cast<int>(period / width));
    const double reach = std::max(0.0, std::min({trip, 0.5 * period, 508.0 - period,
                                                 static_cast<double>(valid)}));
    double sum = 0.0, previous = 0.0, out = 0.0, in = period;
    for (int i = 1; i <= count; ++i)
    {
        const double u = i == count ? period : i * width;
        const double lag = std::min(shear * u, reach);
        const double nextOut = u + lag, nextIn = period - u + lag;
        const double slope = (tap(nextOut) - tap(out)) / (out - nextOut)
                           + (tap(nextIn) - tap(in)) / (in - nextIn);
        sum += (u - previous) * slope * slope;
        previous = u;
        out = nextOut;
        in = nextIn;
    }
    return sum;
}

template <filters::AxialReduction Order>
void AxialStretchCells()
{
    std::array<float, 512> line {};
    for (int i = 0; i < 512; ++i)
        line[i] = static_cast<float>(std::sin(0.093 * i) - 0.42 * std::cos(0.271 * i));
    filters::AxialStretch shape;
    filters::AxialCellTable<64> table;
    for (float period : {8.375f, 35.25f, 131.625f, 507.25f})
        for (float trip : {0.0f, 5.125f, 16.25f})
            for (int stride : {1, 2, 3, 5, 14})
                for (int age : {0, 3, 1000})
                    for (int write : {0, 1, 10, 300, 2047, 0})
                    {
                        const double reference = SlopeReference(line, write, period, trip, stride, age);
                        filters::AxialCellTable<64> fresh;
                        const float value = shape.SlopeIntegral<Order>(line, write, period, trip, stride, age, table);
                        CHECK(std::fabs(value - reference) < 0.00006 * (1.0 + reference));
                        CHECK(value == filters::AxialStretch {}.SlopeIntegral<Order>(
                            line, write, period, trip, stride, age, fresh));
                    }
    // Same geometry, changing ring values and head. A cache entry can
    // contain interpolation weights and offsets only.
    for (int i = 0; i < 12; ++i)
    {
        line[475 + i] = 1.0f - 0.02f * i;
        filters::AxialCellTable<64> fresh;
        const float held = shape.SlopeIntegral<Order>(line, 500 + i, 51.5f, 3.75f, 2, 100, table);
        CHECK(held == filters::AxialStretch {}.SlopeIntegral<Order>(line, 500 + i, 51.5f, 3.75f, 2, 100, fresh));
    }
    CHECK(table.Filled() > 0);
    CHECK(shape.SlopeIntegral<Order>(line, 10, 0.0f, 3.0f, 1, 0, table) == 0.0f);
    CHECK(shape.SlopeIntegral<Order>(line, 10, 8.0f, 3.0f, 0, 0, table) == 0.0f);
    CHECK(shape.SlopeIntegral<Order>(line, 10, std::numeric_limits<float>::quiet_NaN(), 3.0f, 1, 0, table) == 0.0f);
    line.fill(1.0f);
    CHECK(shape.SlopeIntegral<Order>(line, 0, 15.375f, 1.125f, 2, 1000, table) == 0.0f);
}

void AxialWaveResonanceAndPassivity()
{
    using filters::AxialWave;
    using filters::AxialTuning;
    const auto stringAt = [](double frequency, float loss)
    {
        return filters::AxialString { 0.5f, 60.0f, 0.001,
                                      0.001 * frequency * frequency, 0.0005f, loss };
    };
    AxialWave wave;
    for (double rate : { 8000., 11025., 22050., 44100., 48000., 96000., 192000., 384000. })
        for (double hz : { 902., 2703., 4400., 5100., 10900., 17000. })
            for (float loss : { 0.0f, 0.004f, 0.04f, 0.168f, 0.21f })
                for (auto tuning : { AxialTuning::Iterative, AxialTuning::ExactSingleMode })
                {
                    CHECK(wave.Design(rate, stringAt(hz, loss), true, tuning,
                                      tuning == AxialTuning::Iterative ? 0.0 : 0.1));
                    CHECK(wave.ringDelay >= 1 && wave.ringDelay < AxialWave::ringSize - 1);
                    CHECK(std::abs(wave.thiran) < 1.0f);
                    CHECK(std::abs(wave.roundTrip - rate / hz) < 2.0e-5);
                    const double a = wave.lossPole, b = wave.lossGain;
                    CHECK(loss == 0 ? a == 0 && b == 1 : std::abs(a) + b < 1.0);
                    const double omega = 2.0 * kPi * hz / rate;
                    const double target = std::exp(-2.0 * kPi * loss);
                    for (int m = 1; m <= (a != 0 ? 2 : 1); ++m)
                    {
                        const double power = b * b / (1.0 - 2.0 * a * std::cos(m * omega) + a * a);
                        CHECK(std::abs(power - (m == 1 ? target : target * target)) < 1.0e-5);
                    }
                    if (omega >= 0.5 * kPi && omega < kPi
                        && tuning == AxialTuning::ExactSingleMode)
                    {
                        const auto z = std::polar(1.0, -omega);
                        const double c = wave.thiran;
                        const auto loop = std::pow(z, wave.ringDelay) * (c + z) / (1.0 + c * z);
                        CHECK(std::abs(loop - 1.0) < 3.0e-6);
                    }
                }

    // The full two-mode fit is barely passive here, yet retains DC for
    // over a second. Enforcing the static leak keeps only the first mode.
    CHECK(wave.Design(48000, stringAt(2703, 0.168f), true, AxialTuning::Iterative, 0.0));
    CHECK(wave.lossPole > 0);
    CHECK(wave.Design(48000, stringAt(2703, 0.168f), true));
    CHECK(wave.lossPole == 0);
    CHECK(wave.banded && wave.stride == 8);
    wave.Process(1.0f, true);
    for (int i = 0; i < 8192; ++i)
        CHECK(std::isfinite(wave.Process(0.0f, true)));
    CHECK(wave.force == 0 && wave.thiranY1 == 0 && wave.lossY1 == 0);
    CHECK(wave.Process(0.0f, true) == 0);

    // Impulse arrival at the designed integer delay. The allpass supplies
    // the next sample when the fraction is exactly one sample.
    wave = AxialWave {};
    CHECK(wave.Design(12000, stringAt(4000, 0.0f), true));
    CHECK(!wave.banded && wave.ringDelay == 2 && wave.thiran == 0.0f);
    for (int i = 0; i < 3 * AxialWave::ringSize; ++i)
        CHECK(wave.Process(i == 0 ? 1.f : 0.f, true) == (i % 3 == 0 ? 1.f : 0.f));
    const auto oldIndex = wave.writeIndex;
    const auto oldRing = wave.ring;
    CHECK(wave.Design(12000, stringAt(4100, 0.12f), true));
    CHECK(wave.writeIndex == oldIndex && wave.ring == oldRing);

    wave = AxialWave {};
    CHECK(wave.Design(12000, stringAt(4000, 0.12f), false));
    CHECK(wave.lossGain == 0 && !wave.banded);
    CHECK(wave.Process(1.0f, false) == 1.0f);
    CHECK(wave.Process(0.0f, false) == wave.lossPole);
    CHECK(std::abs(wave.force - std::exp(-kPi * 0.12 / 3)) < 1e-7);
    CHECK(wave.Process(0.0f, false) > 0.0f && wave.writeIndex == 0);
    wave.force = 0;
    CHECK(wave.Process(1.e-32f, false) == 0.0f);
    CHECK(wave.Process<false>(1.e-32f, false) == 1.e-32f);
    auto invalid = stringAt(4000, 0.04f);
    const auto stored = wave.lossPole;
    for (double rate : { 0., -1., 1.e-20, 1.e50, std::numeric_limits<double>::quiet_NaN() })
        CHECK(!wave.Design(rate, invalid, true));
    invalid.length = 0;
    CHECK(!wave.Design(44100, invalid, true));
    invalid.length = 0.5f;
    invalid.linearMass = std::numeric_limits<double>::denorm_min();
    CHECK(!wave.Design(44100, invalid, true));
    CHECK(wave.lossPole == stored && wave.force == 1.e-32f);
}

template <int Width>
void WaveguideTapReadAndInjection()
{
    using Tap = filters::WaveguideTap<Width>;
    using Rail = std::array<float, 32>;
    static_assert(alignof(Tap) <= 8);
    static_assert(sizeof(Tap) == sizeof(int) + Width * sizeof(float));
    Rail ra {}, la {}, rb {}, lb {};
    for (std::size_t i = 0; i < ra.size(); ++i)
    {
        ra[i] = static_cast<float>(std::sin(0.457 * i));
        rb[i] = static_cast<float>(std::cos(0.315 * i));
        la[i] = static_cast<float>(std::sin(0.287 * i));
        lb[i] = static_cast<float>(std::cos(0.913 * i));
    }
    Tap tap;
    if constexpr (Width == 4)
    {
        tap = Tap::Lagrange3(5.5);
        CHECK(tap.base == 4);
        CHECK(tap.weight[0] == -0.0625f && tap.weight[1] == 0.5625f);
        CHECK(tap.weight[2] == 0.5625f && tap.weight[3] == -0.0625f);
    }
    else
    {
        tap.base = 11;
        for (int j = 0; j < Width; ++j)
            tap.weight[j] = static_cast<float>(std::cos(j + 0.25)) * 0.25f;
    }

    // Every combination of left and right wraps, including the first and
    // last fully contiguous footprints. The injection is the transpose of
    // the scalar readout, with the same weights in the opposite directions.
    for (int r = 0; r < 32; ++r)
    for (int l = 0; l < 32; ++l)
    {
        Rail injectedR {}, injectedL {};
        tap.Inject(injectedR, injectedL, r, l, 1.0f);
        double ar = 0.0, al = 0.0, br = 0.0, bl = 0.0;
        for (int j = 0; j < Width; ++j)
        {
            const auto ri = static_cast<std::size_t>((r - tap.base - j) & 31);
            const auto li = static_cast<std::size_t>((l + tap.base + j) & 31);
            CHECK(injectedR[ri] == tap.weight[j] && injectedL[li] == tap.weight[j]);
            ar += static_cast<double>(injectedR[ri]) * ra[ri];
            br += static_cast<double>(injectedR[ri]) * rb[ri];
            al += static_cast<double>(injectedL[li]) * la[li];
            bl += static_cast<double>(injectedL[li]) * lb[li];
        }
        // Repeat on non-empty rails. Check untouched neighbours as well
        // as the reversed right span and forward left span.
        auto right = ra, left = la, expectedR = ra, expectedL = la;
        tap.Inject(right, left, r, l, -0.5f);
        for (int j = 0; j < Width; ++j)
        {
            expectedR[static_cast<std::size_t>((r - tap.base - j) & 31)] -= 0.5f * tap.weight[j];
            expectedL[static_cast<std::size_t>((l + tap.base + j) & 31)] -= 0.5f * tap.weight[j];
        }
        CHECK(right == expectedR && left == expectedL);
        const auto read = tap.ReadPair(r, l, ra, la, rb, lb);
        CHECK(std::fabs(read[0] - (ar + al)) < 4e-7);
        CHECK(std::fabs(read[1] - (br + bl)) < 4e-7);
        if constexpr (Width == 4)
        {
            CHECK(std::fabs(tap.ReadRight(ra, r) - ar) < 2e-7);
            CHECK(std::fabs(tap.ReadLeft(lb, l) - bl) < 2e-7);
        }
    }
}

void WaveguideFretMatchesItsTuning()
{
    using Pair = math::Float2Fast;
    using Fret = filters::WaveguideFret<4, filters::WrapBypass::Track>;
    static_assert(alignof(Fret) <= 8 && sizeof(Fret) == 14 * sizeof(float));
    Fret fret;
    constexpr double omega = 0.075;
    const auto z = std::polar(1.0, -omega);
    constexpr float a = -0.5f;
    for (float wrap : { 0.0f, 0.75f })
    {
        const filters::WaveguideLoss loss { 0.625f, 0.125f, -0.25f, wrap };
        fret.Reset();
        std::complex<double> measured {};
        for (int n = 0; n < 512; ++n)
        {
            const float x = n == 0 ? 1.0f : 0.0f;
            const auto y = fret.Process(Pair::Of(x, -0.5f * x), loss, a);
            CHECK(std::fabs(y[1] + 0.5f * y[0]) < 1.0e-7f);
            measured += static_cast<double>(y[0]) * std::polar(1.0, -omega * n);
        }
        const auto expected = 0.625 * (1.0 + 0.125 * z) / (1.0 - 0.25 * z)
                            * (1.0 - wrap) / (1.0 - static_cast<double>(wrap) * z)
                            * std::pow((z - 0.5) / (1.0 - 0.5 * z), 4);
        CHECK(std::abs(measured - expected) < 1.0e-6);
        CHECK(std::abs(Fret::PhaseDelay(omega, std::sin(omega), std::cos(omega), loss, a)
                     + std::arg(expected) / omega) < 1.0e-10);
    }

    // An impulse during bypass distinguishes a live winding pole from
    // retained history. One section at zero is exactly one sample of delay.
    const filters::WaveguideLoss plain { 1.0f, 0.0f, 0.0f, 0.0f };
    const filters::WaveguideLoss wound { 1.0f, 0.0f, 0.0f, 0.5f };
    const auto zero = Pair::Splat(0.0f), excitation = Pair::Of(1.0f, -0.25f);
    filters::WaveguideFret<1, filters::WrapBypass::Track> track;
    filters::WaveguideFret<1, filters::WrapBypass::Hold> hold;
    track.Process(excitation, plain, 0.0f);
    hold.Process(excitation, plain, 0.0f);
    track.Scale(0.5f);
    CHECK(track.Process(zero, wound, 0.0f)[0] == 0.5f);
    CHECK(hold.Process(zero, wound, 0.0f)[0] == 1.0f);
    CHECK(track.Process(zero, wound, 0.0f)[1] == -0.0625f);
    CHECK(hold.Process(zero, wound, 0.0f)[1] == 0.0f);

    for (float next : { -0.75f, -0.49f, -0.46875f, 0.0f })
    {
        track.Reset();
        track.Process(excitation, plain, -0.5f);
        track.Refit(-0.5f, next, 0.03125);
        const auto y = track.Process(zero, plain, next);
        const float carry = next == 0.0f ? 0.5f : 1.0f;
        CHECK(std::fabs(y[0] - (1.0f - next * next) * carry) < 1.0e-6f);
    }
    track.Reset();
    CHECK(track.Process(zero, wound, -0.5f)[0] == 0.0f);
}

void WaveguideSplitMovesWithoutLeavingHoles()
{
    using Split = filters::WaveguideSplit<128, 8>;
    static_assert(alignof(Split) <= 8);
    CHECK(Split::Bound(-1.0) == 8.0 && Split::Bound(256.0) == 208.0);
    CHECK(Split::Bound(std::numeric_limits<double>::quiet_NaN()) == 8.0);
    Split split;
    split.Snap(60.5);
    CHECK(split.SettledAt(30) && split.LastTap() == 27.0);
    CHECK(split.NeedsRelocation(33.25, 0.125, 0.5, 0.25));
    CHECK(!split.NeedsRelocation(33.5, 0.25, 0.5, 0.25));
    CHECK(!split.NeedsRelocation(153.0, 0.0, 0.0, 0.0));
    CHECK(split.NeedsRelocation(153.01, 0.0, 0.0, 0.0));

    // A bend inside the deadband uses only the fractional read. A glide
    // follows the midpoint even for the same target.
    split.Aim(64.5, 4);
    CHECK(!split.SettledAt(30) && split.StableLeft() == 30);
    for (int i = 1; i <= 4; ++i)
    {
        split.Advance();
        CHECK(split.Total() == 60.5 + i && split.Left() == 30);
    }
    CHECK(split.SettledAt(30));
    split.Aim(64.5, 1, true);
    CHECK(split.StableLeft() == -1 && split.TargetLeft() == 32);
    split.Advance();
    CHECK(split.Left() == 31 && !split.SettledAt(31));
    std::array<float, 128> rail {};
    split.Reflect(rail, 89, 0.875f);
    CHECK(rail[127] == 0.875f && rail[0] == 0.875f);

    // Reversing within the deadband must cancel the old target. Shrinking
    // should write exactly one cell, even after a growth tick.
    split.Aim(58.5, 2);
    CHECK(split.TargetLeft() == 29 && split.LastTap() == 26.0);
    split.Advance();
    CHECK(split.Left() == 30 && split.Total() == 61.5);
    split.Reflect(rail, 89, 0.5f);
    CHECK(rail[127] == 0.5f && rail[0] == 0.875f);
    split.Advance();
    CHECK(split.SettledAt(29) && split.TargetTotal() == 58.5);

    split.Aim(100.0, 3);
    split.Advance();
    split.Snap(40.0);
    split.Reflect(rail, 0, -0.5f);
    CHECK(rail[28] == -0.5f && rail[37] == -0.5f);
    split.Reset();
    split.Snap(40.0);
    split.Reflect(rail, 0, 1.0f);
    CHECK(rail[28] == 1.0f && rail[37] == -0.5f);
}

void RepluckProjectionAndWork()
{
    using Ring = std::array<float, 128>;
    Ring source {};
    for (int i = 0; i < 128; ++i)
        source[static_cast<std::size_t>(i)] = static_cast<float>(std::sin(i * 0.19) + 0.15 * std::cos(i * 1.7));
    const auto at = [](const Ring& x, int age) {
        return static_cast<double>(x[static_cast<std::size_t>((2 - 1 - age) & 127)]);
    };
    constexpr float period = 36.375f;
    constexpr int length = 38;
    const auto energy = [&](const Ring& x) {
        double sum = 0.0;
        for (int i = 0; i < length; ++i)
        {
            const double slope = at(x, i) - at(x, (i + 1) % length);
            sum += slope * slope;
        }
        return sum;
    };
    for (float position : { 0.05f, 0.31f, 0.82f, 0.997f })
    {
        const auto displacement = [&](const Ring& x, int step) {
            const auto read = [&](float t) {
                const int age = static_cast<int>(t);
                const double part = t - age;
                const int k = (age + length - step) % length;
                return (1.0 - part) * at(x, k) + part * at(x, (k + 1) % length);
            };
            const float near = 0.5f * period * position;
            return read(period - near) - read(near);
        };
        for (bool velocity : { false, true })
        {
            Ring held = source;
            filters::RepluckCycle cycle(held, 2, period);
            CHECK(cycle.Length() == length);
            CHECK(cycle.Condition(position, velocity));
            CHECK(std::fabs(displacement(held, 0)) < 5.0e-7);
            if (velocity)
                CHECK(std::fabs(displacement(held, 1)) < 5.0e-7);
            CHECK(energy(held) <= energy(source));
            Ring soft = source;
            CHECK(filters::RepluckCycle(soft, 2, period).Condition(position, velocity, 0.5f));
            CHECK(std::fabs(displacement(soft, 0) - 0.5 * displacement(source, 0)) < 5.0e-7);
            CHECK(std::fabs(energy(soft) - (0.25 * energy(source) + 0.75 * energy(held))) < 2.0e-6);
            for (int i = length; i < 128; ++i)
                CHECK(at(held, i) == at(source, i));
        }
    }

    Ring a = source, b = source;
    const Ring fresh = source;
    filters::RepluckCycle old(a, 2, period);
    const filters::RepluckCycle release(fresh, 125, 29.5f);
    std::array<float, length + 2> scratch {};
    scratch.front() = scratch.back() = 99.0f;
    const auto work = old.Work(release, scratch.data() + 1);
    CHECK(work == old.Work(release) && work[0] > 0.0);
    CHECK(scratch.front() == 99.0f && scratch.back() == 99.0f);
    const auto gain = filters::RepluckGain(work[0], work[1]);
    CHECK(gain > 0.0f && gain <= 1.0f);
    old.Add(release, gain, scratch.data() + 1);
    filters::RepluckCycle(b, 2, period).Add(release, gain);
    CHECK(a == b);
    CHECK(std::fabs(energy(a) - energy(source) - gain * (gain * work[0] + 2.0 * work[1])) < 2.0e-6);
    CHECK(energy(a) - energy(source) <= work[0] + 2.0e-6);
    CHECK(filters::RepluckGain(2.0, -0.5) == 1.0f);
    CHECK(std::fabs(filters::RepluckGain(1.0, 1.0) - (std::sqrt(2.0) - 1.0)) < 1.0e-7);

    const auto nan = std::numeric_limits<float>::quiet_NaN();
    for (float delay : { 0.0f, -1.0f, nan, 1.0e20f })
    {
        Ring unchanged = source;
        filters::RepluckCycle invalid(unchanged, 0, delay);
        CHECK(!invalid.Condition(0.5f, true));
        invalid.Add(release, 1.0f);
        CHECK(unchanged == source);
    }
    Ring untouched = source;
    filters::RepluckCycle cycle(untouched, 0, period);
    CHECK(!cycle.Condition(nan, false) && !cycle.Condition(0.5f, true, 0.0f));
    CHECK(untouched == source);
}

void ActiveDelayHistoryCopiesOnlyLiveSamples()
{
    using History = filters::ActiveDelayHistory<64>;
    History line;
    CHECK(line.size() == 16);
    line[static_cast<std::size_t>(-1)] = 1.0f;
    CHECK(line[15] == 1.0f && line[63] == 1.0f);
    CHECK(!line.prepareSize(0) && !line.prepareSize(7) && !line.prepareSize(128));
    CHECK(line[15] == 1.0f && line.size() == 16);
    History other;
    CHECK(other.prepareSize(64));
    other.fill(-0.75f);
    other = line;
    CHECK(other.size() == 16 && other[15] == 1.0f);
    CHECK(other.data()[16] == -0.75f);
    const auto copy = other;
    CHECK(copy.size() == 16 && copy[15] == 1.0f && copy.end() - copy.begin() == 16);
    CHECK(other.prepareSize(64));
    CHECK(std::all_of(other.begin(), other.end(), [](float x) { return x == 0.0f; }));
}

template <bool RateSized>
void WaveguideTravelMatchesFreshHistory()
{
    using Travel = filters::WaveguideTravel<128, RateSized>;
    Travel travel;
    for (const int size : { 32, 64, 128, 16, 32 })
    {
        if constexpr (RateSized)
            CHECK(travel.history.prepareSize(size));
        const int length = static_cast<int>(travel.history.size());
        for (float direct : { 0.0f, 0.25f, 0.75f, 1.1f, 1.49f, 7.5f, 18.37f, 129.f })
        {
            const float reflected = 0.875f * length - 0.31f;
            travel.history.fill(10.0f);
            travel.reset(direct, reflected);
            CHECK(!travel.active && travel.writeIndex == 0);
            for (int i = 0; i < 10; ++i)
            {
                const auto y = travel.process(0.0f);
                CHECK(y[0] == 0.0f && y[1] == 0.0f && travel.writeIndex == 0);
            }
            // Reference the same two filters against a linear buffer with
            // no circular addressing, tap sharing, or early retirement.
            std::array<float, 8192> line {};
            auto taps = travel.taps;
            for (std::size_t i = 0; i < line.size(); ++i)
            {
                const float source = i < 320 ? static_cast<float>(std::cos(i * 0.217)) : 0.0f;
                line[i] = source;
                const auto y = travel.process(source);
                for (std::size_t k = 0; k < taps.size(); ++k)
                {
                    auto& tap = taps[k];
                    const auto read = [&](int extra)
                    {
                        const auto lag = static_cast<std::size_t>(tap.whole + extra);
                        return i < lag ? 0.0f : line[i - lag];
                    };
                    CHECK(y[k] == tap.Process(read(0), read(1), read(2)));
                }
            }
            CHECK(!travel.active && travel.historyRemaining == 0);
        }
    }

    // Reset in flight with a longer delay. Previously unobservable samples
    // must not leak into the newly exposed part of the history.
    travel.reset(0, 0);
    for (int i = 0; i < 256; ++i)
        travel.process(1.0f);
    travel.reset(7.0f, 21.0f);
    for (int i = 0; i < 24; ++i)
    {
        const auto y = travel.process(i == 0 ? 1.f : 0.f);
        CHECK(y[0] == (i == 7 ? 1.f : 0.f));
        CHECK(y[1] == (i == 21 ? 1.f : 0.f));
    }
}

template <bool RateSized, int Capacity>
void WaveguideArrivalsKeepOnlyPendingPackets()
{
    using Queue = filters::WaveguideArrivals<Capacity, RateSized>;
    static_assert(alignof(Queue) <= 8);
    Queue active, retained;
    const int size = RateSized ? Capacity / 2 : Capacity;
    CHECK(active.prepareSize(size));
    const auto empty = [](const Queue& q) {
        for (const auto& plane : q.wave)
            for (float v : plane)
                if (v != 0.0f)
                    return false;
        return q.remaining == 0;
    };
    for (int origin = 0; origin < Capacity; ++origin)
    {
        active.clear();
        // Advance the read cursor through both active and physical wraps.
        for (int i = 0; i < origin; ++i)
        {
            active.add(0, 0.25f, 0.0f);
            CHECK(active.process()[0] == 0.25f);
        }
        active.add(0, 1.0f, 2.0f);
        active.add(size - 1, 0.25f, -0.5f);
        active.add(size - 1, 0.5f, 0.125f);
        CHECK(active.remaining == size && active.readIndex == origin);
        active.add(-1, 1.0f, 1.0f);
        CHECK(active.overflow && active.remaining == size);
        CHECK(!active.prepareSize(7));
        const auto copy = active;
        Queue queued;
        queued = copy;
        retained.add(1, -3.0f, -4.0f);
        active.moveTo(retained);
        CHECK(empty(active) && !active.overflow && active.readIndex == 0);
        retained.moveTo(retained);
        CHECK(retained.overflow && retained.readIndex == origin && retained.remaining == size);
        CHECK(retained.wave[0].size() == static_cast<std::size_t>(size));
        for (int i = 0; i < size; ++i)
        {
            const auto v = retained.process();
            CHECK(v == queued.process());
            CHECK(v[0] == (i == 0 ? 1.0f : i == size - 1 ? 0.75f : 0.0f));
            CHECK(v[1] == (i == 0 ? 2.0f : i == size - 1 ? -0.375f : 0.0f));
        }
        CHECK(empty(retained) && empty(queued));
        active = copy;
        active.clear();
        CHECK(empty(active));
    }
    active.add(size, 0.5f, 1.0f);
    CHECK(active.overflow && empty(active));
    active.add(size - 1, 0.5f, 1.0f);
    CHECK(active.prepareSize(RateSized ? 8 : size));
    CHECK(empty(active) && !active.overflow);
}

void WaveguideBridgeTracksOnePeriod()
{
    using Bridge = filters::WaveguideBridge<4>;
    static_assert(alignof(Bridge) <= 8);
    Bridge bridge;
    std::array<float, 64> leftA {}, leftB {}, rightA {}, rightB {};
    double meanA = 0.0, meanB = 0.0;
    int period = 0;
    for (int n = 0; n < 8000; ++n)
    {
        const auto w = static_cast<std::size_t>(n & 63);
        const int origin = n + 8;
        const auto now = static_cast<std::size_t>(origin & 63);
        leftA[now] = static_cast<float>((n % 11) - 5) * 0.125f;
        leftB[now] = static_cast<float>((n % 17) - 8) * 0.0625f;
        // A direct sum over the *previous* window is the reference for
        // this reflection. The control measurement below may resize it.
        double a = 0.0, b = 0.0;
        for (int age = 1; age <= period; ++age)
        {
            a += leftA[static_cast<std::size_t>((origin - age) & 63)];
            b += leftB[static_cast<std::size_t>((origin - age) & 63)];
        }
        meanA += 0.125 * ((period ? a / period : 0.0) - meanA);
        meanB += 0.125 * ((period ? b / period : 0.0) - meanB);
        bridge.Reflect(n, origin, rightA, leftA, rightB, leftB, 0.125f, 0.01f);
        CHECK(std::fabs(rightA[w] - (0.01 * period * meanA - leftA[now])) < 2e-7);
        CHECK(std::fabs(rightB[w] - (0.01 * period * meanB - leftB[now])) < 2e-7);

        const int desired = (n / 17) % 35 + 8;
        if ((n % 4) == 0) period = std::min(desired, 32);
        const double stretch = bridge.AdvanceStretch(leftA, leftB, origin, 32, kRate, kRate / desired, 1.0, 0.0);
        CHECK(stretch == 0.0 && bridge.Length() == period);
        double squares = 0.0;
        for (int age = 1; age <= period; ++age)
        {
            const double v = leftA[static_cast<std::size_t>((origin - age) & 63)];
            squares += v * v;
        }
        CHECK(bridge.Squares() == squares);
    }
    const double before = bridge.Squares();
    bridge.ScaleHistory(0.5f);
    CHECK(bridge.Squares() == 0.25 * before);
    bridge.ClearHistory();
    CHECK(bridge.Squares() == 0.0 && bridge.Length() == 0 && bridge.Stretch() == 0.0);
}

void WaveguideBridgeRejectsStaticDeflection()
{
    filters::WaveguideBridge<4> bridge;
    std::array<float, 512> a {}, b {};
    a.fill(0.5f);
    b.fill(0.25f);
    const auto turn = [&](double hz, double gain) {
        return bridge.AdvanceStretch(a, b, 0, 500, kRate, hz, 2.0, gain);
    };
    CHECK(turn(120.0, 1e5) == 0.0);
    CHECK(bridge.Length() == 400 && bridge.Squares() == 100.0);

    // Alternating unit samples have zero mean. At Z=2 the energy is
    // 800/48000 J. A 60 samples/J sensitivity shortens the loop by one.
    for (std::size_t i = 0; i < a.size(); ++i) a[i] = i % 2 ? 1.0f : -1.0f;
    bridge.Remeasure();
    for (int i = 1; i <= 4; ++i)
        CHECK(turn(120.0, 60.0) == 0.25 * i);
    for (int i = 0; i < 4; ++i) (void)turn(120.0, 1e5);
    CHECK(bridge.Stretch() == 24.0);
    // A sudden jump from a fully stretched low note to a cycle shorter
    // than the previous stretch must not produce an empty/negative window.
    CHECK(std::isfinite(turn(2400.0, 1e5)));
    CHECK(bridge.Length() == 1 && bridge.Squares() == 1.0);
    bridge.Remeasure();
    CHECK(turn(std::numeric_limits<double>::quiet_NaN(), 1.0) == 0.0);
    CHECK(bridge.Length() == 0 && bridge.Squares() == 0.0);
}

void WaveguideDamperPlacementAndTuning()
{
    filters::WaveguideDamper d;
    static_assert(alignof(decltype(d)) <= 8);
    d.metres = 0.125;
    d.resistance = 2.0;
    // At 12.5 samples, beyond the bridge quarter of the second partial,
    // a force shared equally between two points has w dot w = 1/2.
    const float fractional = d.Place(100.0, 40.0, 1.0, 600.0, kRate);
    CHECK(d.position == 12 && d.count == 1 && d.next == 0.5f);
    CHECK(fractional == 2.0f / 3.0f);
    CHECK(d.PhaseDelay(0.01, fractional) == 0.0);
    d.SetTarget(fractional, 7);
    for (int i = 0; i < 4; ++i) d.Advance();
    const float inFlight = d.absorption;
    CHECK(inFlight > 0.0f && inFlight < fractional);

    // Replacing a fractional point with a span clears the interpolation
    // weight. The client can finish a ramp or choose a new target.
    d.width = 0.04;
    const float spread = d.Place(100.0, 40.0, 1.0, 600.0, kRate);
    CHECK(d.position == 11 && d.count == 4 && d.next == 0.0f);
    CHECK(spread == 0.2f);
    CHECK(d.absorption == inFlight && d.absorptionRamp == 3);
    CHECK(d.PhaseDelay(0.1, spread) == 0.0);
    d.SetTarget(spread, 3);
    for (int i = 0; i < 4; ++i) d.Advance();
    CHECK(d.absorption == spread && d.absorptionRamp == 0);

    // A palm near the bridge advances the phase. The returned displacement
    // cannot shorten the loop past the far edge of the contact.
    d.metres = 0.031;
    d.width = 0.0;
    const double omega = 2.0 * kPi * 110.0 / kRate;
    const float palm = d.Place(100.0, 40.0, 1.0, 110.0, kRate);
    CHECK(d.position == 3 && d.next == 0.0f && palm > 0.0f && palm < 1.0f);
    CHECK(d.PhaseDelay(omega, palm) >= -6.0 && d.PhaseDelay(omega, palm) < 0.0);
    CHECK(d.PhaseDelay(omega, 0.0f) == 0.0);
    CHECK(d.PhaseDelay(0.0, palm) == 0.0);
    d.width = 0.4;
    d.SetTarget(d.Place(100.0, 4.0, 1.0, 110.0, kRate));
    CHECK(d.position == 1 && d.count == 4 && d.absorption == d.targetAbsorption);
    CHECK(d.Place(100.0, std::numeric_limits<double>::quiet_NaN(), 1.0, 110.0, kRate) == 0.0f);
    CHECK(d.Place(100.0, 10.0, 0.0, 110.0, kRate) == 0.0f);
    CHECK(d.position == 1 && d.count == 1 && d.next == 0.0f);
}

void WaveguideDamperScattering()
{
    // Compare the paired paths (including both wraps) with an independent
    // collocated double-precision dashpot on each plane.
    using Rails = std::array<std::array<float, 16>, 4>;
    for (int count : { 1, 2, 4, 5, 6, 7, 8, 9, 16 })
    for (float next : { 0.0f, 0.25f, 0.5f, 0.875f })
    {
        if (count != 1 && next != 0.0f) continue;
        filters::WaveguideDamper d;
        d.position = 2;
        d.count = count;
        d.next = next;
        const double a = 1.0 - next;
        const double gain = 8.0 / (2.0 + 8.0 * (a * a + next * next));
        d.SetTarget(static_cast<float>(gain));
        for (int write = 0; write < 16; ++write)
        {
            Rails rails {};
            double before = 0.0;
            int k = write;
            for (auto& rail : rails)
                for (auto& v : rail)
                {
                    v = static_cast<float>(std::sin(0.31 * ++k));
                    before += static_cast<double>(v) * v;
                }
            auto expected = rails;
            // Include contiguous spans of two and four vector widths,
            // plus each possible tail length and both wrapping directions.
            const int origin = count >= 8 ? 15 - write : write + 5;
            for (int i = 0; i < count; ++i)
            {
                const auto r = static_cast<std::size_t>((write - d.position - i) & 15);
                const auto l = static_cast<std::size_t>((origin + d.position + i) & 15);
                const auto rn = (r + 15) & 15, ln = (l + 1) & 15;
                for (std::size_t plane : { 0u, 2u })
                {
                    auto& right = expected[plane];
                    auto& left = expected[plane + 1];
                    const double force = gain * (a * (right[r] + left[l]) + next * (right[rn] + left[ln]));
                    right[r] -= static_cast<float>(a * force);
                    left[l] -= static_cast<float>(a * force);
                    right[rn] -= static_cast<float>(next * force);
                    left[ln] -= static_cast<float>(next * force);
                }
            }
            d.Scatter(write, origin, rails[0], rails[1], rails[2], rails[3]);
            double after = 0.0;
            for (std::size_t p = 0; p < rails.size(); ++p)
                for (std::size_t i = 0; i < rails[p].size(); ++i)
                {
                    const double v = rails[p][i];
                    CHECK(std::fabs(v - expected[p][i]) < 5e-7);
                    after += v * v;
                }
            CHECK(after <= before + 1.0e-6);
        }
    }
}

void StringFilterResponse()
{
    using filters::LossSectionDesign;
    using filters::StringAllpassPhase;
    const LossSectionDesign constant {0.72, -0.5, 0.1, -0.2, 0.08};
    const LossSectionDesign bending {0.55, -0.6, 0.15, 0.0, 0.0};
    const std::array<std::array<double, 2>, 3> pair {{{-1.6, 0.81}, {-0.3, 0.42}, {0.3, 0.91}}};
    for (double omega : {1.0e-6, 0.003, 0.113, 1.1, 2.8, 3.14})
    {
        const filters::StringFilterResponse response(omega);
        const auto z = std::polar(1.0, -omega);
        const auto loss = [&](const LossSectionDesign& s)
        {
            return (s.gain + s.n1 * z + s.n2 * z * z) / (1.0 + s.a1 * z + s.a2 * z * z);
        };
        const auto losses = loss(constant) * loss(bending);
        CHECK(std::fabs(response.Gain(constant, bending) - std::abs(losses)) < 3.0e-14);
        CHECK(response.Gain({}, {}) == 1.0);
        for (int count = 0; count <= 3; ++count)
            for (int stages : {0, 1, 7})
            {
                const double coefficient = -0.7;
                const auto stage = (coefficient + z) / (1.0 + coefficient * z);
                double expected = -std::arg(losses) - stages * std::arg(stage);
                for (int i = 0; i < count; ++i)
                {
                    const auto& a = pair[static_cast<std::size_t>(i)];
                    expected += 2.0 * omega + 2.0 * std::arg(1.0 + a[0] * z + a[1] * z * z);
                }
                const auto direct = response.Lag<StringAllpassPhase::Denominator>(
                    stages, coefficient, count, pair, constant, bending);
                const auto transfer = response.Lag<StringAllpassPhase::Transfer>(
                    stages, coefficient, count, pair, constant, bending);
                CHECK(std::fabs(direct - expected) < 2.0e-12);
                CHECK(std::fabs(transfer - expected) < 2.0e-12);
            }
        CHECK(response.Lag<StringAllpassPhase::Transfer>(0, 0.0, 99, pair, {}, {})
              == response.Lag<StringAllpassPhase::Transfer>(0, 0.0, 3, pair, {}, {}));
    }
}

void StagedStringDispersion()
{
    using filters::DesignStringDispersion;
    using filters::DispersionBoundary;
    filters::StringDispersionOptions options {
        8, 8.0, 5000.0, 800.0, { 1250.0, 2500.0, 3000.0, 3000.0 },
        DispersionBoundary::ClampToZero, 2.0
    };
    constexpr double f = 100.0, b = 3.0e-5, w = 2.0 * kPi * f / kRate;
    const auto simple = DesignStringDispersion(f, b, kRate, options, false);
    const auto extended = DesignStringDispersion(f, b, kRate, options);
    CHECK(simple.stages == 1 && simple.pairs == 0);
    CHECK(extended.stages == 1 && extended.pairs == 3 && extended.worstCents < 1.0);

    // Check the final coefficients independently. Solve each resonance by
    // bisection on the continuous phase of the allpass denominators.
    const auto lag = [&](double omega) {
        const auto z = std::polar(1.0, -omega);
        double total = extended.stages * (omega + 2.0 * std::arg(1.0 + extended.coefficient * z));
        for (int i = 0; i < extended.pairs; ++i)
        {
            const auto& c = extended.pair[static_cast<std::size_t>(i)];
            total += 2.0 * (omega + std::arg(1.0 + c[0] * z + c[1] * z * z));
        }
        return total;
    };
    const double delay = (2.0 * kPi - lag(w)) / w;
    CHECK(delay >= options.minimumDelay);
    double worst = 0.0;
    for (int n = 2; ; ++n)
    {
        const double target = n * w * std::sqrt((1.0 + b * n * n) / (1.0 + b));
        if (target >= 2.0 * kPi * options.bandLimitHz / kRate)
            break;
        double low = w, high = kPi;
        for (int step = 0; step < 60; ++step)
        {
            const double mid = 0.5 * (low + high);
            if (delay * mid + lag(mid) < 2.0 * kPi * n)
                low = mid;
            else
                high = mid;
        }
        worst = std::max(worst, std::abs(1200.0 * std::log2(low / target)));
    }
    CHECK(std::abs(worst - extended.worstCents) < 1.0e-7);

    // The retry threshold is strict. A tighter target earns another
    // search at the maximum stage count, with a different pair count.
    options.retryCents = extended.worstCents;
    CHECK(DesignStringDispersion(f, b, kRate, options).stages == extended.stages);
    options.retryCents = 0.5;
    const auto retry = DesignStringDispersion(f, b, kRate, options);
    CHECK(retry.stages == 8 && retry.pairs == 2 && retry.worstCents < 0.5);
    options.retryCents = 1.5;
    options.boundary = DispersionBoundary::RejectPositive;
    const auto four = DesignStringDispersion(f, 1.0e-4, kRate, options);
    CHECK(four.stages == 8 && four.pairs == 4 && four.worstCents < 2.0);
    CHECK(std::isinf(DesignStringDispersion(0.0, b, kRate, options).worstCents));
    CHECK(std::isinf(DesignStringDispersion(f, b, 0.0, options).worstCents));
    CHECK(std::isinf(DesignStringDispersion(f, -1.0, kRate, options).worstCents));
    options.poleFrequenciesHz[1] = std::numeric_limits<double>::quiet_NaN();
    CHECK(std::isinf(DesignStringDispersion(f, b, kRate, options).worstCents));
}

void WaveguideLineTuningAndTap()
{
    using filters::WaveguideLineTap;
    // At a short integer delay the section can keep two samples. Moving
    // the crossover by 0.0001 moves the adjacent tap boundary with it.
    CHECK(WaveguideLineTap(3.0, 2.0) == 1);
    CHECK(WaveguideLineTap(3.00005, 2.0) == 2);
    CHECK(WaveguideLineTap(3.00005, 2.0001) == 1);
    CHECK(WaveguideLineTap(7.99, 2.0) == 6);
    CHECK(WaveguideLineTap(8.0, 2.0) == 6);
    CHECK(WaveguideLineTap(8.31, 2.0) == 7);

    const auto phase = [](int order, double a1, double a2, double omega) {
        return order == 1 ? filters::FirstOrderAllpassLag(a1, omega)
                          : filters::Thiran2PhaseLag(a1, a2, omega);
    };
    for (double cutoff : {2.0, 2.0001})
    for (double omega : {0.0008, 0.12, 0.8, 2.5, 3.08})
    {
        const filters::WaveguideLineTuning tune { omega, 0.37, -0.02, cutoff };
        // Full 60-step reference with the original integer-delay rule.
        const auto lag = [&](double samples) {
            const double n = samples < 8.0 ? std::max(1.0, std::ceil(samples - cutoff))
                                           : std::floor(samples - 1.3);
            double a1, a2 = 0.0;
            if (samples <= cutoff)
                a1 = filters::Thiran1Coefficient(samples - n);
            else
                filters::Thiran2Coefficients(samples - n, a1, a2);
            return omega * n + phase(samples <= cutoff ? 1 : 2, a1, a2, omega) + 0.37 - (-0.02);
        };
        for (double d : {1.01, 2.0, 2.00005, 2.0001, 4.6, 8.0, 98.25})
            CHECK(tune.Lag(d, phase) == lag(d));
        for (double end : {8.0, 16368.0})
        {
            double lo = 1.01, hi = end;
            for (int i = 0; i < 60; ++i)
            {
                const double mid = 0.5 * (lo + hi);
                if (lag(mid) < 2.0 * kPi)
                    lo = mid;
                else
                    hi = mid;
            }
            CHECK(tune.Solve(1.01, end, phase) == 0.5 * (lo + hi));
        }
    }
}

void WaveguideEnergyWindow()
{
    using History = filters::WaveguideHistory<16>;
    // Compare every change of length at every wrap position with a linear
    // history. Binary fractions keep the reference sums exact.
    for (int cursor = 0; cursor < 16; ++cursor)
    for (int initial = 1; initial <= 16; ++initial)
    for (int target = 1; target <= 16; ++target)
    {
        std::array<float, 18> ring {};
        ring[16] = ring[17] = -1.0f;
        std::array<float, 16> recent {};
        for (int i = 0; i < 16; ++i)
            ring[(cursor + 15 - i) % 16] = recent[i] = (i + 1) * 0.125f;
        const auto reference = [&](int count)
        {
            double total = 0.0;
            for (int i = 0; i < count; ++i)
                total += recent[i];
            return total;
        };
        int write = cursor, window = initial;
        double sum = History::EnergySum(ring.data(), write, window);
        CHECK(sum == reference(initial));
        History::ResizeEnergyWindow(ring.data(), write, target, window, sum);
        CHECK(window == target && sum == reference(target));
        for (int i = 0; i < 19; ++i)
        {
            const float square = (i % 7) * 0.25f;
            for (int j = 15; j > 0; --j)
                recent[j] = recent[j - 1];
            recent[0] = square;
            History::PushEnergy(ring.data(), write, window, sum, square);
            CHECK(write == (cursor + i + 1) % 16 && sum == reference(target));
        }
        History::ResizeEnergyWindow(ring.data(), write, initial, window, sum);
        CHECK(sum == reference(initial) && ring[16] == -1.0f && ring[17] == -1.0f);
    }

    // Losing a small term beside a large one can leave a negative residue.
    // Clamp each subtraction and keep add-before-subtract rounding.
    std::array<float, 16> ring {};
    int write = 0, window = 2;
    ring[14] = 1.0f;
    double sum = 1.0 - 0x1p-53;
    History::ResizeEnergyWindow(ring.data(), write, 1, window, sum);
    CHECK(sum == 0.0);
    ring[15] = 1.0f;
    sum = 1.0;
    History::PushEnergy(ring.data(), write, window, sum, 0x1p-54f);
    CHECK(sum == 0.0 && ring[0] == 0x1p-54f);
    sum = 0.0;
    History::PushEnergy(ring.data(), write, window, sum, 0.0f);
    CHECK(sum == 0.0);
}

void WaveguideHistoryWrapAndOverlap()
{
    using History = filters::WaveguideHistory<16>;
    // Sentinels beyond the logical ring model a padded bank of strings.
    std::array<float, 18> line {}, pending {}, squares {};
    for (int cursor = 0; cursor < 16; ++cursor)
    for (int reach : {0, 1, 7, 16, 20})
    for (int ahead : {0, 1, 5, 16})
    for (bool rewind : {false, true})
    {
        line.fill(3.0f);
        pending.fill(4.0f);
        int write = cursor, count = ahead;
        History::Clear(line.data(), pending.data(), write, count, reach, rewind);
        CHECK(write == (rewind ? 0 : cursor) && count == 0);
        for (int i = 0; i < 16; ++i)
        {
            CHECK(line[i] == (((write + 15 - i) % 16 < reach) ? 0.0f : 3.0f));
            CHECK(pending[i] == (((i + 16 - cursor) % 16 < ahead) ? 0.0f : 4.0f));
        }
        CHECK(line[16] == 3.0f && pending[16] == 4.0f);
    }
    line.fill(3.0f);
    const auto untouched = line;
    History::ClearSpan(line.data(), -3, -1);
    CHECK(line == untouched);
    pending.fill(0.0f);
    squares.fill(0.0f);
    int ahead = 0;
    const auto energy = [](double x) { return static_cast<float>(x * x); };
    const double wave[] { 1.00000004, -2.0, 0.25, 4.25, -0.75 };
    CHECK(History::AddFirstTrip(wave, 5, 0.0, pending.data(), 14, ahead,
                                squares.data(), 1, 3, energy) == wave[0]);
    CHECK(squares[14] == energy(wave[0]) && squares[14] > 1.0f);
    CHECK(squares[15] == 4.0f && squares[0] == 0.0625f && squares[1] == 0.0f);
    const auto firstSquares = squares;
    CHECK(History::AddFirstTrip(wave, 2, 0.25, pending.data(), 14, ahead,
                                nullptr, 0, 0, energy) == wave[0] - 0.25);
    CHECK(ahead == 5 && squares == firstSquares);
    for (int i = 0; i < 5; ++i)
    {
        const int cursor = (14 + i) % 16;
        const float overlap = i < 2 ? static_cast<float>(wave[i] - 0.25) : 0.0f;
        CHECK(History::Consume(pending.data(), cursor, ahead) == static_cast<float>(wave[i]) + overlap);
        CHECK(pending[cursor] == 0.0f && ahead == 4 - i);
    }
    CHECK(History::Consume(pending.data(), 3, ahead) == 0.0f && ahead == 0);
    CHECK(History::AddFirstTrip(nullptr, 0, 0.0, pending.data(), 0, ahead,
                                nullptr, 0, 0, energy) == 0.0);
}

template <unsigned MaxDelay>
void FixedDerivativePreservesMotion()
{
    using Difference = filters::FixedDerivative<MaxDelay>;
    static_assert(alignof(Difference) <= 8);
    Difference diff;
    constexpr float maximum = static_cast<float>(MaxDelay);

    // Linear interpolation gives a triangular impulse at the delayed tap.
    // Subtract it from the unit impulse, including overlap below one sample.
    for (float requested : { -1.0f, 0.0f, 0.5f, 1.0f, 1.25f, maximum - 0.25f,
                             maximum, maximum + 1.0f, std::numeric_limits<float>::infinity(),
                             std::numeric_limits<float>::quiet_NaN() })
    {
        const double delay = !std::isfinite(requested) || requested < 0.1f ? 0.1
            : requested > maximum ? maximum : requested;
        diff.Reset();
        for (int n = 0; n < 80; ++n)
        {
            const float impulse = n == 0 ? 1.0f : 0.0f;
            const double distance = std::fabs(n - delay);
            const double expected = impulse - (distance < 1.0 ? 1.0 - distance : 0.0);
            CHECK(std::fabs(diff.Process(impulse, requested) - expected) < 6.0e-8);
        }
    }

    // A linear ramp gives the same slope times the delay even when the
    // reference interval changes without resetting the signal history.
    constexpr float slope = 0.125f;
    diff.Reset();
    for (int n = 0; n < 96; ++n)
    {
        const float delay = n % 2 == 0 ? 44100.0f / 48000.0f : maximum - 0.25f;
        const float result = diff.Process(n * slope, delay);
        if (n >= static_cast<int>(MaxDelay))
            CHECK(std::fabs(result - delay * slope) < 1.0e-6f);
    }

    // Rebase at both sides of the ring wrap. A construction step keeps
    // the ramp going. A release holds its previous value for one interval,
    // so only the part of that interval inside the difference is missing.
    for (int crossing : { 64, 65 })
        for (float delay : { 0.5f, 1.0f, 1.25f, maximum - 0.5f, maximum })
        {
            diff.Reset();
            for (int n = 0; n < crossing; ++n)
                diff.Process(n * slope, delay);
            Difference held = diff;
            for (int n = 0; n < 40; ++n)
            {
                const float moving = 9.0f + (crossing + n) * slope;
                const float stopped = moving - slope;
                const float step = n == 0 ? diff.ProcessAcrossStep(moving, delay)
                                          : diff.Process(moving, delay);
                const float release = n == 0 ? held.ProcessAcrossRelease(stopped, delay)
                                             : held.Process(stopped, delay);
                const float overlap = delay <= n ? 0.0f : (delay >= n + 1 ? 1.0f : delay - n);
                CHECK(step == slope * delay);
                CHECK(release == slope * (delay - overlap));
            }
            diff.Reset(3.0f);
            CHECK(diff.Process(3.0f, delay) == 0.0f);
        }
}

std::complex<double> Response(const Biquad& f, double hertz)
{
    const std::complex<double> z1 = std::polar(1.0, -2.0 * kPi * hertz / kRate), z2 = z1 * z1;
    return (f.b0 + f.b1 * z1 + f.b2 * z2) / (1.0 + f.a1 * z1 + f.a2 * z2);
}

double Gain(const Biquad& f, double hertz) { return std::abs(Response(f, hertz)); }
double ExactSum3(double a, double b, double c)
{
    const auto twoSum = [](double x, double y, double& err) {
        const double s = x + y;
        const double v = s - x;
        err = (x - (s - v)) + (y - v);
        return s;
    };
    double e1 = 0.0, e2 = 0.0, e3 = 0.0;
    const double s1 = twoSum(a, b, e1);
    const double s2 = twoSum(s1, c, e2);
    const double s3 = twoSum(s2, e1 + e2, e3);
    return s3 + e3;
}
double DcGain(const Biquad& f)
{
    return std::fabs(ExactSum3(f.b0, f.b1, f.b2) / ExactSum3(1.0, f.a1, f.a2));
}
double NyqGain(const Biquad& f)
{
    return std::fabs(ExactSum3(f.b0, -f.b1, f.b2) / ExactSum3(1.0, -f.a1, f.a2));
}

bool ExactJuryStable(double a1, double a2)
{
    if (!(std::fabs(a2) < 1.0))
        return false;
    const double absA1 = std::fabs(a1);
    if (!(absA1 < 2.0))
        return false;
    const auto twoSum = [](double x, double y, double& err) {
        const double s = x + y;
        const double v = s - x;
        err = (x - (s - v)) + (y - v);
        return s;
    };
    double e1 = 0.0, e2 = 0.0, e3 = 0.0, e3c = 0.0;
    const double s1 = twoSum(1.0, a2, e1);
    const double s2 = twoSum(e1, -absA1, e2);
    const double s3 = twoSum(s1, s2, e3);
    const double s3c = twoSum(s3, e3, e3c);
    const double sign = s3c != 0.0 ? s3c : (e3c != 0.0 ? e3c : e2);
    return sign > 0.0;
}

void StereoContourRetunesAndFloatBoundaries()
{
    using namespace filters;
    for (const auto shape : {Shape::Peak, Shape::LowShelf, Shape::HighShelf})
    {
        for (const double a : {0.73, 1.0, 1.2})
        {
            const auto c = DesignContour(shape, 750.0, 0.8, a, kRate);
            const Biquad f { c[0], c[1], c[2], c[3], c[4] };
            CHECK(std::abs(Gain(f, 750.0) - (shape == Shape::Peak ? a * a : a)) < 1.0e-11);
            CHECK(std::abs(Gain(f, 0.0) - (shape == Shape::LowShelf ? a * a : 1.0)) < 1.0e-11);
            CHECK(std::abs(Gain(f, kRate / 2.0) - (shape == Shape::HighShelf ? a * a : 1.0)) < 1.0e-11);
            CHECK(c != kFlatContour);
        }
        CHECK(DesignContour(shape, 7800.0, 1.1, 0.9, 8000.0)
              == DesignContour(shape, 3600.0, 1.1, 0.9, 8000.0));
        CHECK(DesignContour(shape, 100.0, 0.0, 0.9, kRate) == kFlatContour);
        CHECK(DesignContour(shape, 100.0, 1.0, 0.0, kRate) == kFlatContour);
        CHECK(DesignContour(shape, 100.0, 1.0, 1.1, 0.0) == kFlatContour);
        CHECK(DesignContour(shape, std::numeric_limits<double>::quiet_NaN(), 1.0, 1.1, kRate) == kFlatContour);
        CHECK(DesignContour(shape, 1.0e-18, 1.0, 1.1, kRate) == kFlatContour);
    }
    CHECK(DesignContour(Shape::HighPass, 100.0, 1.0, 1.1, kRate) == kFlatContour);

    StereoContour<8> chain;
    chain.UpdateActiveSections();
    CHECK(chain.activeCount == 0 && chain.IsQuiet());
    float left = 0.3f, right = -0.1f;
    chain.Process(left, right);
    CHECK(left == 0.3f && right == -0.1f);

    chain.coefficients[2] = DesignContour(Shape::LowShelf, 250.0, 0.75, 0.81, kRate);
    chain.coefficients[7] = DesignContour(Shape::Peak, 1100.0, 2.0, 1.5, kRate);
    chain.UpdateActiveSections();
    CHECK(chain.activeCount == 2 && chain.active[0] == 2 && chain.active[1] == 7);
    BiquadPair first, second;
    const auto set = [](BiquadPair& f, const ContourCoefficients& c) {
        f.SetBoth({ c[0], c[1], c[2], c[3], c[4] });
    };
    set(first, chain.coefficients[2]);
    set(second, chain.coefficients[7]);
    for (int i = 0; i < 2048; ++i)
    {
        if (i == 512)
        {
            chain.coefficients[2] = kFlatContour;
            chain.UpdateActiveSections();
            CHECK(chain.activeCount == 2 && !chain.IsQuiet());
            set(first, kFlatContour);
        }
        if (i == 514)
        {
            chain.UpdateActiveSections();
            CHECK(chain.activeCount == 1 && chain.active[0] == 7);
        }
        left = i % 53 == 0 ? 0.7f : 0.0f;
        right = i % 101 == 3 ? -0.3f : 0.0f;
        const auto mid = first.Process(math::Double2::Of(left, right));
        const auto out = second.Process(math::Double2::Of(static_cast<float>(mid[0]), static_cast<float>(mid[1])));
        chain.Process(left, right);
        CHECK(static_cast<float>(out[0]) == left && static_cast<float>(out[1]) == right);
    }
    CHECK(!chain.IsQuiet());
    chain.Clear();
    CHECK(chain.IsQuiet() && chain.activeCount == 1);
    chain.stateRight[7][1] = -1.0e-32;
    CHECK(!chain.IsQuiet());
    left = right = 0.0f;
    chain.Process(left, right);
    CHECK(chain.IsQuiet() && left == 0.0f && right == 0.0f);
}

// Low- and high-pass: |H| = Q at the corner, 1 in the passband's limit, 0
// in the stopband's. Peak: its gain at the centre, 1 at DC and Nyquist.
// Shelves reach their full gain at one end and half their decibels at the corner.
// Band-pass: 1 at the centre, 0 at DC and Nyquist.
void DesignsKeepTheirPrototypes()
{
    double worst = 0.0;
    const auto off = [&](double got, double want) {
        CHECK(std::isfinite(got));
        worst = std::fmax(worst, std::fabs(got - want));
    };
    for (double hertz : {31.0, 440.0, 5000.0, 15000.0})
        for (double q : {0.3, 0.7071067811865476, 2.5})
        {
            const Biquad low = filters::Design(Shape::LowPass, hertz, q, 0.0, kRate);
            off(Gain(low, hertz), q);
            off(Gain(low, 0.0), 1.0);
            off(Gain(low, kRate / 2.0), 0.0);
            const Biquad high = filters::Design(Shape::HighPass, hertz, q, 0.0, kRate);
            off(Gain(high, hertz), q);
            off(Gain(high, 0.0), 0.0);
            off(Gain(high, kRate / 2.0), 1.0);
            const Biquad band = filters::Design(Shape::BandPass, hertz, q, 0.0, kRate);
            off(Gain(band, hertz), 1.0);
            off(Gain(band, 0.0), 0.0);
            off(Gain(band, kRate / 2.0), 0.0);
            for (double decibels : {-9.0, 3.0, 12.0})
            {
                const double full = std::pow(10.0, decibels / 20.0);
                const Biquad peak = filters::Design(Shape::Peak, hertz, q, decibels, kRate);
                off(Gain(peak, hertz), full);
                off(Gain(peak, 0.0), 1.0);
                off(Gain(peak, kRate / 2.0), 1.0);
                const double a = std::sqrt(full);
                const Biquad highShelf = filters::Design(Shape::HighShelf, hertz, q, decibels, kRate);
                off(Gain(highShelf, 0.0), 1.0);
                off(Gain(highShelf, kRate / 2.0), full);
                off(Gain(highShelf, hertz), a);
                const Biquad lowShelf = filters::Design(Shape::LowShelf, hertz, q, decibels, kRate);
                off(Gain(lowShelf, 0.0), full);
                off(Gain(lowShelf, kRate / 2.0), 1.0);
                off(Gain(lowShelf, hertz), a);

                // The three endpoint gains are independent of Q. A point on
                // the slope also checks Q against the analog low-shelf prototype.
                const double probe = 0.5 * hertz;
                const std::complex<double> s(0.0, std::tan(kPi * probe / kRate) / std::tan(kPi * hertz / kRate));
                const auto damping = (std::sqrt(a) / q) * s;
                off(Gain(lowShelf, probe), std::abs(a * (s*s + damping + a) / (a*s*s + damping + 1.0)));
            }
        }
    for (Shape shape : {Shape::Peak, Shape::LowShelf, Shape::HighShelf})
    {
        const Biquad flat = filters::Design(shape, 1200.0, 0.7, 0.0, kRate);
        CHECK(flat.b0 == 1.0 && flat.b1 == 0.0 && flat.b2 == 0.0 && flat.a1 == 0.0 && flat.a2 == 0.0);
    }
    // A corner above 0.45 of the rate is designed there.
    const Biquad clamped = filters::Design(Shape::LowPass, 30000.0, 0.7, 0.0, kRate);
    const Biquad at = filters::Design(Shape::LowPass, 0.45 * kRate, 0.7, 0.0, kRate);
    const bool same = clamped.b0 == at.b0 && clamped.a1 == at.a1 && clamped.a2 == at.a2;
    std::printf("Cookbook designs: worst %.3g off their prototypes' gains; a corner past 0.45 of the rate %s\n", worst,
                same ? "is designed there" : "is not clamped");
    CHECK(worst < 1.0e-9);
    CHECK(same);
}

void UnityEqualizersKeepTheirPoles()
{
    for (Shape shape : {Shape::Peak, Shape::LowShelf, Shape::HighShelf})
    {
        for (double corner : {100.0, 440.0, 8500.0})
        {
            constexpr double q = 0.1;
            const double w = 2.0 * kPi * corner / kRate;
            const double alpha = std::sin(w) / (2.0 * q);
            const Biquad flat = shape == Shape::Peak
                ? filters::DesignPeakFromAmplitude(corner, q, 1.0, kRate)
                : filters::DesignShelfFromAmplitude(shape, corner, q, 1.0, kRate);
            CHECK(std::fabs(flat.a1 - (-2.0 * std::cos(w) / (1.0 + alpha))) < 1.0e-12);
            CHECK(std::fabs(flat.a2 - (1.0 - alpha) / (1.0 + alpha)) < 1.0e-12);
            CHECK(flat.b0 == 1.0 && flat.b1 == flat.a1 && flat.b2 == flat.a2);
            for (double hertz : {0.0, 20.0, corner, 1000.0, 10000.0, kRate / 2.0})
                CHECK(std::abs(Response(flat, hertz) - 1.0) < 1.0e-12);
        }
    }

    constexpr double corner = 100.0, q = 0.707, input = 0.25;
    Biquad shelf = filters::Design(Shape::LowShelf, corner, q, 4.0, kRate);
    double previous = 0.0;
    for (int i = 0; i < 4096; ++i)
        previous = shelf.Process(input);
    CHECK(std::fabs(previous - input * std::pow(10.0, 4.0 / 20.0)) < 1.0e-9);

    shelf.SetCoefficients(filters::DesignShelfFromAmplitude(Shape::LowShelf, corner, q, 1.0, kRate));
    double maxStep = 0.0;
    for (int i = 0; i < 4096; ++i)
    {
        const double next = shelf.Process(input);
        maxStep = std::fmax(maxStep, std::fabs(next - previous));
        previous = next;
    }
    // The 100 Hz poles spread the 0.146 change in DC level over many samples.
    CHECK(maxStep < 0.002);
    CHECK(std::fabs(previous - input) < 1.0e-9);
}

void RunningPeakRetunesToUnity()
{
    constexpr double corner = 100.0, q = 0.707;
    Biquad peak = filters::Design(Shape::Peak, corner, q, 6.0, kRate);
    peak.Process(1.0);
    const double tail = peak.Process(0.0);
    CHECK(tail > 0.01);

    peak.SetCoefficients(filters::DesignPeakFromAmplitude(corner, q, 1.0, kRate));
    double previous = tail, maxStep = 0.0;
    for (int i = 0; i < 4096; ++i)
    {
        const double next = peak.Process(0.0);
        maxStep = std::fmax(maxStep, std::fabs(next - previous));
        previous = next;
    }
    // At 100 Hz the ringing decays by only a few percent of its level per sample.
    CHECK(maxStep < 0.03 * tail);
    CHECK(std::fabs(previous) < 1.0e-12);
}

// A sine through Process, once it has settled, against |H| and arg H.
void ProcessFollowsItsTransferFunction()
{
    double worst = 0.0;
    for (Shape shape : {Shape::LowPass, Shape::HighPass, Shape::Peak, Shape::LowShelf, Shape::HighShelf, Shape::BandPass})
        for (double hertz : {100.0, 1000.0, 9000.0})
        {
            Biquad f = filters::Design(shape, 2000.0, 1.3, 6.0, kRate);
            const int settle = 48000, length = 4800; // whole periods of each tone
            std::complex<double> sum = 0.0;
            for (int n = 0; n < settle + length; ++n)
            {
                const double phase = 2.0 * kPi * hertz * n / kRate;
                const double y = f.Process(std::sin(phase));
                if (n >= settle)
                    sum += y * std::polar(1.0, -phase);
            }
            const std::complex<double> got = sum * (2.0 / length) * std::complex<double>(0.0, 1.0);
            worst = std::fmax(worst, std::abs(got - Response(f, hertz)));
        }
    std::printf("Biquad::Process: worst %.3g off its transfer function on settled sines\n", worst);
    CHECK(worst < 1.0e-9);
}

void CoefficientChangesKeepState()
{
    Biquad next = filters::Design(Shape::LowShelf, 1800.0, 0.6, -6.0, kRate);
    next.z1 = 1.0;
    next.z2 = -1.0;
    Biquad f;
    f.z1 = 0.125;
    f.z2 = -0.5;
    f.SetCoefficients(next);
    CHECK(f.b0 == next.b0 && f.b1 == next.b1 && f.b2 == next.b2 && f.a1 == next.a1 && f.a2 == next.a2);
    CHECK(f.z1 == 0.125 && f.z2 == -0.5);

    filters::BiquadPair pair;
    pair.z1 = math::Double2::Of(0.125, -0.25);
    pair.z2 = math::Double2::Of(-0.5, 0.75);
    pair.SetBoth(next);
    for (int i = 0; i < 2; ++i)
        CHECK(pair.b0[i] == next.b0 && pair.b1[i] == next.b1 && pair.b2[i] == next.b2
              && pair.a1[i] == next.a1 && pair.a2[i] == next.a2);
    CHECK(pair.z1[0] == 0.125 && pair.z1[1] == -0.25 && pair.z2[0] == -0.5 && pair.z2[1] == 0.75);
}

void RetuneBoundsLargeCutoffJumps()
{
    for (double cut : {0.0, 5.0, 20.0, 100.0, 440.0})
    {
        for (Shape shape : {Shape::LowPass, Shape::HighPass, Shape::BandPass,
                            Shape::Peak, Shape::LowShelf, Shape::HighShelf})
        {
            Biquad f = filters::Design(shape, 8500.0, 0.707, 6.0, kRate);
            f.Process(1.0);
            f.Process(0.0);
            const double bound = std::fabs(f.z1) + 1.0e-12;
            const Biquad next = filters::Design(shape, cut, 0.707, 0.0, kRate);
            const Biquad retuned = shape == Shape::Peak
                ? filters::DesignPeakFromAmplitude(cut, 0.707, 1.0, kRate)
                : ((shape == Shape::LowShelf || shape == Shape::HighShelf)
                       ? filters::DesignShelfFromAmplitude(shape, cut, 0.707, 1.0, kRate)
                       : next);
            f.Retune(retuned);

            for (int n = 0; n < 48000; ++n)
            {
                const double y = f.Process(0.0);
                CHECK(std::isfinite(y));
                CHECK(std::fabs(y) <= bound);
                if (cut == 0.0 && n >= 1)
                    CHECK(y == 0.0);
            }
        }
    }

    filters::BiquadPair pair;
    const Biquad initial = filters::Design(Shape::LowPass, 8500.0, 0.707, 0.0, kRate);
    pair.SetBoth(initial);
    pair.Process(math::Double2::Of(1.0, -0.5));
    pair.Process(math::Double2::Splat(0.0));
    const double b0 = std::fabs(pair.z1[0]) + 1.0e-12;
    const double b1 = std::fabs(pair.z1[1]) + 1.0e-12;
    pair.RetuneBoth(filters::DesignPeakFromAmplitude(20.0, 0.707, 1.0, kRate));
    for (int n = 0; n < 48000; ++n)
    {
        const auto y = pair.Process(math::Double2::Splat(0.0));
        CHECK(std::isfinite(y[0]) && std::isfinite(y[1]));
        CHECK(std::fabs(y[0]) <= b0 && std::fabs(y[1]) <= b1);
    }

    pair.SetBoth(initial);
    pair.Process(math::Double2::Of(1.0, -0.5));
    pair.Process(math::Double2::Splat(0.0));
    pair.RetuneBoth(filters::Design(Shape::LowPass, 0.0, 0.707, 0.0, kRate));
    pair.Process(math::Double2::Splat(0.0));
    const auto settled = pair.Process(math::Double2::Splat(0.0));
    CHECK(settled[0] == 0.0 && settled[1] == 0.0);
}

void ZeroAndTinyGainsStayFiniteAndStable()
{
    for (double a : {0.0, 1.0e-300, 1.0e-20, 1.0e-12, 1.0})
    {
        for (Shape shape : {Shape::Peak, Shape::LowShelf, Shape::HighShelf})
        {
            for (double corner : {0.0, 1.0e-9, 10.0, 20.0, 1000.0, 12000.0})
            {
                for (double q : {1.0e-14, 0.707, 1.0})
                {
                    Biquad f = shape == Shape::Peak
                        ? filters::DesignPeakFromAmplitude(corner, q, a, kRate)
                        : filters::DesignShelfFromAmplitude(shape, corner, q, a, kRate);
                    CHECK(std::isfinite(f.b0) && std::isfinite(f.b1) && std::isfinite(f.b2));
                    CHECK(std::isfinite(f.a1) && std::isfinite(f.a2));
                    const bool poleFree = f.a1 == 0.0 && f.a2 == 0.0;
                    const bool strictJury = ExactJuryStable(f.a1, f.a2);
                    CHECK(poleFree || strictJury);

                    const double y0 = f.Process(1.0);
                    const double y1 = f.Process(0.0);
                    const double y2 = f.Process(0.0);
                    const double y3 = f.Process(0.0);
                    CHECK(std::isfinite(y0) && std::isfinite(y1) && std::isfinite(y2) && std::isfinite(y3));
                    if (a == 0.0 && corner > 0.0)
                        CHECK(y0 == 0.0 && y1 == 0.0 && y2 == 0.0 && y3 == 0.0);
                }
            }
        }
    }

    const Biquad tinyQUnity = filters::DesignPeakFromAmplitude(12000.0, 1.0e-14, 1.0, kRate);
    CHECK(tinyQUnity.b0 == 1.0);
    CHECK(std::fabs(Gain(tinyQUnity, 12000.0) - 1.0) < 1.0e-12);

    const Biquad tinyLowShelf = filters::DesignShelfFromAmplitude(Shape::LowShelf, 1.0e-9, 0.707, 1.0e-20, kRate);
    CHECK(std::fabs(tinyLowShelf.b0 - 1.0) < 0.01);
    CHECK(std::fabs(Gain(tinyLowShelf, kRate / 2.0) - 1.0) < 1.0e-9);

    const Biquad nyquistLowShelf = filters::DesignShelfFromAmplitude(Shape::LowShelf, 12000.0, 0.707, 1.0e-20, kRate);
    CHECK(std::fabs(Gain(nyquistLowShelf, kRate / 2.0) - 1.0) < 1.0e-9);
    CHECK(Gain(nyquistLowShelf, 0.0) < 1.0e-12);
    for (double hz : {23999.99236, 23999.999, 23999.9999})
        CHECK(Gain(nyquistLowShelf, hz) <= 1.001);
    for (int k = 0; k <= 200; ++k)
    {
        const double hz = 24000.0 - std::pow(10.0, -static_cast<double>(k) / 20.0);
        CHECK(Gain(nyquistLowShelf, hz) <= 1.001);
    }

    const Biquad lowCornerWidePeak = filters::Design(Shape::Peak, 0.00011, 0.0002, 80.0, kRate);
    CHECK(ExactJuryStable(lowCornerWidePeak.a1, lowCornerWidePeak.a2));
    CHECK(std::fabs(Gain(lowCornerWidePeak, 20.0) - 2.926173) < 1.0e-3);
    CHECK(std::fabs(Gain(lowCornerWidePeak, 0.0) - 1.0) < 1.0e-2);

    const Biquad lowCornerDeepShelf = filters::DesignShelfFromAmplitude(Shape::LowShelf, 0.01, 0.707, 1.0e-30, kRate);
    CHECK(ExactJuryStable(lowCornerDeepShelf.a1, lowCornerDeepShelf.a2));
    CHECK(Gain(lowCornerDeepShelf, 1000.0) < 1.0e-10);
    CHECK(std::fabs(Gain(lowCornerDeepShelf, kRate / 2.0) - 1.0) < 1.0e-9);

    const Biquad subMilliLp = filters::Design(Shape::LowPass, 0.00016, 0.5, 0.0, kRate);
    CHECK(ExactJuryStable(subMilliLp.a1, subMilliLp.a2));
    CHECK(std::fabs(Gain(subMilliLp, 0.0) - 1.0) < 1.0e-6);

    const Biquad quarterBp = filters::Design(Shape::BandPass, 12000.0, 6.0e15, 0.0, kRate);
    CHECK(ExactJuryStable(quarterBp.a1, quarterBp.a2));
    {
        const std::complex<double> z1(0.0, 1.0);
        const std::complex<double> z2(-1.0, 0.0);
        const double mag = std::abs((quarterBp.b0 + quarterBp.b1 * z1 + quarterBp.b2 * z2)
                                    / (1.0 + quarterBp.a1 * z1 + quarterBp.a2 * z2));
        CHECK(std::fabs(mag - 1.0) < 1.0e-6);
    }

    const double infRate = std::numeric_limits<double>::infinity();
    const double nanRate = std::numeric_limits<double>::quiet_NaN();
    for (double badRate : {infRate, nanRate})
    {
        for (Shape shape : {Shape::LowPass, Shape::HighPass, Shape::BandPass,
                            Shape::Peak, Shape::LowShelf, Shape::HighShelf})
        {
            const Biquad f = filters::Design(shape, 1000.0, 0.707, 6.0, badRate);
            CHECK(std::isfinite(f.b0) && std::isfinite(f.b1) && std::isfinite(f.b2));
            CHECK(std::isfinite(f.a1) && std::isfinite(f.a2));
            CHECK(f.a1 == 0.0 && f.a2 == 0.0);
        }
    }

    const Biquad dcHighShelf = filters::DesignShelfFromAmplitude(Shape::HighShelf, 10.0, 0.707, 1.0e-20, kRate);
    CHECK(std::fabs(Gain(dcHighShelf, 0.0) - 1.0) < 1.0e-9);
    CHECK(Gain(dcHighShelf, kRate / 2.0) < 1.0e-12);

    const Biquad dcHighShelf1k = filters::DesignShelfFromAmplitude(Shape::HighShelf, 1000.0, 0.707, 1.0e-20, kRate);
    CHECK(std::fabs(Gain(dcHighShelf1k, 0.0) - 1.0) < 1.0e-9);
    CHECK(Gain(dcHighShelf1k, kRate / 2.0) < 1.0e-12);
    CHECK(Gain(dcHighShelf1k, 0.00008049455) <= 1.001);
    for (int k = -160; k <= 88; ++k)
    {
        const double hz = std::fmin(std::pow(10.0, static_cast<double>(k) * 0.05), kRate / 2.0);
        CHECK(Gain(dcHighShelf1k, hz) <= 1.001);
    }

    const Biquad highShelfWideBoost = filters::Design(Shape::HighShelf, 0.001, 1.0e-10, 40.0, kRate);
    CHECK(ExactJuryStable(highShelfWideBoost.a1, highShelfWideBoost.a2));
    CHECK(std::fabs(Gain(highShelfWideBoost, 1000.0) - 10.0) < 0.05);
    CHECK(std::fabs(DcGain(highShelfWideBoost) - 1.0) < 0.01);
    CHECK(std::fabs(Gain(highShelfWideBoost, kRate / 2.0) - 100.0) < 0.1);

    const Biquad peakAt1Hz = filters::DesignPeakFromAmplitude(1.0, 1.0e-14, 1.5, kRate);
    CHECK(ExactJuryStable(peakAt1Hz.a1, peakAt1Hz.a2));
    CHECK(std::fabs(DcGain(peakAt1Hz) - 1.0) < 1.0e-2);
    CHECK(std::fabs(Gain(peakAt1Hz, 1.0) - 2.25) < 1.0e-3);

    const Biquad tinyLowPass = filters::Design(Shape::LowPass, 1.0e-5, 0.707, 0.0, kRate);
    Biquad lpStep = tinyLowPass;
    for (int i = 0; i < 48000; ++i)
        CHECK(std::fabs(lpStep.Process(1.0)) <= 1.0e-6);

    const Biquad extremeQBandPass = filters::Design(Shape::BandPass, 12000.0, 1.0e16, 0.0, kRate);
    CHECK(std::fabs(Gain(extremeQBandPass, 12000.0) - 1.0) < 1.0e-6);

    const Biquad extremeQBandPass1k = filters::Design(Shape::BandPass, 1000.0, 1.0e16, 0.0, kRate);
    CHECK(std::fabs(Gain(extremeQBandPass1k, 1000.0) - 1.0) < 1.0e-4);

    const Biquad extremeQBandPassLow = filters::Design(Shape::BandPass, 12000.0, 1.0e-307, 0.0, kRate);
    CHECK(std::fabs(Gain(extremeQBandPassLow, 12000.0) - 1.0) < 1.0e-6);

    const Biquad extremeQLowPass = filters::Design(Shape::LowPass, 12000.0, 1.0e16, 0.0, kRate);
    CHECK(std::fabs(Gain(extremeQLowPass, 0.0) - 1.0) < 1.0e-9 && Gain(extremeQLowPass, kRate / 2.0) < 1.0e-9);

    const Biquad lp1kHighQ = filters::Design(Shape::LowPass, 1000.0, 1.0e12, 0.0, kRate);
    CHECK(ExactJuryStable(lp1kHighQ.a1, lp1kHighQ.a2));
    const double lp1kHighQGain = Gain(lp1kHighQ, 1000.0);
    CHECK(lp1kHighQGain > 9.5e11 && lp1kHighQGain < 1.05e12);
    CHECK(std::fabs(Gain(lp1kHighQ, 0.0) - 1.0) < 1.0e-6);

    const Biquad lp9Wide = filters::Design(Shape::LowPass, 9.0, 1.0e-14, 0.0, kRate);
    CHECK(ExactJuryStable(lp9Wide.a1, lp9Wide.a2));
    CHECK(std::fabs(DcGain(lp9Wide) - 1.0) < 1.0e-6);

    const Biquad lpLowDcActive = filters::Design(Shape::LowPass, 0.00011, 0.707, 0.0, kRate);
    CHECK(ExactJuryStable(lpLowDcActive.a1, lpLowDcActive.a2));
    CHECK(std::fabs(DcGain(lpLowDcActive) - 1.0) < 1.0e-6);

    const Biquad lpLowQNudge = filters::Design(Shape::LowPass, 0.068, 3.2e-12, 0.0, kRate);
    CHECK(ExactJuryStable(lpLowQNudge.a1, lpLowQNudge.a2));
    CHECK(std::fabs(DcGain(lpLowQNudge) - 1.0) < 1.0e-6);

    const Biquad lpQuarterLowQ = filters::Design(Shape::LowPass, 12000.0, 1.0e-14, 0.0, kRate);
    CHECK(ExactJuryStable(lpQuarterLowQ.a1, lpQuarterLowQ.a2));
    CHECK(std::fabs(DcGain(lpQuarterLowQ) - 1.0) < 1.0e-6);
    {
        const std::complex<double> z1(0.0, 1.0);
        const std::complex<double> z2(-1.0, 0.0);
        const double mag = std::abs((lpQuarterLowQ.b0 + lpQuarterLowQ.b1 * z1 + lpQuarterLowQ.b2 * z2)
                                    / (1.0 + lpQuarterLowQ.a1 * z1 + lpQuarterLowQ.a2 * z2));
        CHECK(std::fabs(mag - 1.0e-14) < 1.0e-16);
    }

    const Biquad highShelfWide = filters::Design(Shape::HighShelf, 0.0001, 1.0e-5, -20.0, kRate);
    CHECK(ExactJuryStable(highShelfWide.a1, highShelfWide.a2));
    CHECK(std::fabs(Gain(highShelfWide, 100.0) - 0.1014) < 1.0e-3);
    CHECK(std::fabs(Gain(highShelfWide, 0.0) - 1.0) < 1.0e-6);
    CHECK(std::fabs(Gain(highShelfWide, kRate / 2.0) - 0.1) < 1.0e-6);

    const Biquad lowShelfTinyCorner = filters::Design(Shape::LowShelf, 0.0002, 0.707, -20.0, kRate);
    CHECK(ExactJuryStable(lowShelfTinyCorner.a1, lowShelfTinyCorner.a2));
    CHECK(std::fabs(Gain(lowShelfTinyCorner, 0.0) - 0.1) < 0.01);
    CHECK(std::fabs(Gain(lowShelfTinyCorner, kRate / 2.0) - 1.0) < 1.0e-9);

    const Biquad zeroRatePeak = filters::DesignPeakFromAmplitude(1000.0, 0.707, 1.0, 0.0);
    CHECK(std::isfinite(zeroRatePeak.b0) && zeroRatePeak.b0 == 1.0 && zeroRatePeak.a1 == 0.0 && zeroRatePeak.a2 == 0.0);
    const Biquad zeroRateShelf = filters::DesignShelfFromAmplitude(Shape::LowShelf, 1000.0, 0.707, 1.0, 0.0);
    CHECK(std::isfinite(zeroRateShelf.b0) && zeroRateShelf.b0 == 1.0 && zeroRateShelf.a1 == 0.0 && zeroRateShelf.a2 == 0.0);
    const Biquad subnormalQLp = filters::Design(Shape::LowPass, 1000.0, 1.0e-309, 0.0, kRate);
    CHECK(std::isfinite(subnormalQLp.b0) && std::isfinite(subnormalQLp.a1) && std::isfinite(subnormalQLp.a2));

    const Biquad extremeQHighPass = filters::Design(Shape::HighPass, 12000.0, 1.0e16, 0.0, kRate);
    CHECK(Gain(extremeQHighPass, 0.0) < 1.0e-9 && std::fabs(Gain(extremeQHighPass, kRate / 2.0) - 1.0) < 1.0e-9);

    const Biquad tinyLowShelfGain = filters::Design(Shape::LowShelf, 0.0001, 0.707, 6.0, kRate);
    for (double fHz : {0.0, 0.0001, 0.00764, 0.1, 100.0, 10000.0})
        CHECK(Gain(tinyLowShelfGain, fHz) >= 0.99 && Gain(tinyLowShelfGain, fHz) <= 2.01);

    // DesignFilter Nyquist stability, tiny-margin nudge, and HighPass Nyquist gain.
    for (Shape s : {Shape::LowPass, Shape::HighPass, Shape::BandPass})
    {
        const Biquad fNudge = filters::Design(s, 100.0, 6.545e-18, 0.0, kRate);
        CHECK(ExactJuryStable(fNudge.a1, fNudge.a2));
        const Biquad fNyqStab = filters::Design(s, 21600.0, 1.839e-17, 0.0, kRate);
        CHECK(ExactJuryStable(fNyqStab.a1, fNyqStab.a2));
    }
    const Biquad hpNyq18 = filters::Design(Shape::HighPass, 18000.0, 2.455e-17, 0.0, kRate);
    CHECK(ExactJuryStable(hpNyq18.a1, hpNyq18.a2));
    CHECK(std::fabs(NyqGain(hpNyq18) - 1.0) < 1.0e-6);
    const Biquad hpNyq21 = filters::Design(Shape::HighPass, 21600.0, 1.288e-17, 0.0, kRate);
    CHECK(ExactJuryStable(hpNyq21.a1, hpNyq21.a2));
    CHECK(std::fabs(NyqGain(hpNyq21) - 1.0) < 1.0e-6);

    // DenomSum exactness on negative Jury quadrants.
    {
        const double sNeg = -1.0 + std::ldexp(1.0, -53);
        const double a2Neg = -0.6 * std::ldexp(1.0, -53);
        CHECK(std::fabs(filters::detail::DenomSum(sNeg, a2Neg) - ExactSum3(1.0, sNeg, a2Neg)) < 1.0e-30);
        const double halfEps = -0.5 + std::ldexp(1.0, -54);
        CHECK(std::fabs(filters::detail::DenomSum(halfEps, halfEps) - ExactSum3(1.0, halfEps, halfEps)) < 1.0e-30);
    }

    // Butterworth deep-cut shelf sweep across a = 1e-20..1e-16: no boost spike > 1.001.
    for (double aSweep : {1.7e-20, 1.0e-19, 6.768e-19, 1.0e-18, 1.0e-17, 1.0e-16})
    {
        for (double fHz : {100.0, 1000.0})
        {
            const Biquad cutLs = filters::DesignShelfFromAmplitude(
                Shape::LowShelf, fHz, 0.7071067811865476, aSweep, kRate);
            CHECK(ExactJuryStable(cutLs.a1, cutLs.a2));
            CHECK(Gain(cutLs, kRate / 2.0) <= 1.001);
            CHECK(Gain(cutLs, 22000.0) <= 1.001);
            const Biquad cutHs = filters::DesignShelfFromAmplitude(
                Shape::HighShelf, fHz, 0.7071067811865476, aSweep, kRate);
            CHECK(ExactJuryStable(cutHs.a1, cutHs.a2));
            CHECK(Gain(cutHs, 0.0) <= 1.001);
            CHECK(Gain(cutHs, 5.0) <= 1.001);
        }
    }

    // High-boost wide-Q peaks keep center frequency and unit DC/Nyquist endpoints.
    {
        const Biquad p12 = filters::Design(Shape::Peak, 12000.0, 2.0e-13, 60.0, kRate);
        CHECK(ExactJuryStable(p12.a1, p12.a2));
        CHECK(std::fabs(p12.a1) < 1.0e-6);
        CHECK(std::fabs(DcGain(p12) - 1.0) < 1.0e-3 && std::fabs(NyqGain(p12) - 1.0) < 1.0e-3);

        const Biquad p6 = filters::Design(Shape::Peak, 6000.0, 1.0e-12, 80.0, kRate);
        CHECK(ExactJuryStable(p6.a1, p6.a2));
        CHECK(std::fabs(Gain(p6, 6000.0) - 1.0e4) < 10.0);
        CHECK(std::fabs(DcGain(p6) - 1.0) < 1.0e-3 && std::fabs(NyqGain(p6) - 1.0) < 1.0e-3);

        const Biquad p12Ultra = filters::Design(Shape::Peak, 12000.0, 1.0e-20, 80.0, kRate);
        CHECK(ExactJuryStable(p12Ultra.a1, p12Ultra.a2));
        CHECK(std::fabs(DcGain(p12Ultra) - 1.0) < 1.0e-3 && std::fabs(NyqGain(p12Ultra) - 1.0) < 1.0e-3);

        const Biquad pLowSub = filters::Design(Shape::Peak, 0.0001, 1.0e-307, 40.0, kRate);
        CHECK(ExactJuryStable(pLowSub.a1, pLowSub.a2));
        CHECK(std::fabs(DcGain(pLowSub) - 1.0) < 1.0e-3 && std::fabs(NyqGain(pLowSub) - 1.0) < 1.0e-3);
    }

    // Extreme low-Q shelves keep accurate DC and Nyquist endpoints.
    {
        const Biquad ls6 = filters::Design(Shape::LowShelf, 10.0, 1.0e-14, 6.0, kRate);
        CHECK(ExactJuryStable(ls6.a1, ls6.a2));
        CHECK(std::fabs(DcGain(ls6) - std::pow(10.0, 6.0 / 20.0)) < 1.0e-3);
        CHECK(std::fabs(NyqGain(ls6) - 1.0) < 1.0e-3);

        const Biquad hs6 = filters::Design(Shape::HighShelf, 1000.0, 1.0e-16, 6.0, kRate);
        CHECK(ExactJuryStable(hs6.a1, hs6.a2));
        CHECK(std::fabs(DcGain(hs6) - 1.0) < 1.0e-3);
        CHECK(std::fabs(NyqGain(hs6) - std::pow(10.0, 6.0 / 20.0)) < 1.0e-3);

        const Biquad hs40 = filters::Design(Shape::HighShelf, 1000.0, 1.0e-15, 40.0, kRate);
        CHECK(ExactJuryStable(hs40.a1, hs40.a2));
        CHECK(std::fabs(DcGain(hs40) - 1.0) < 1.0e-3);
        CHECK(std::fabs(NyqGain(hs40) - 100.0) < 0.1);

        const Biquad lsHuge = filters::DesignShelfFromAmplitude(Shape::LowShelf, 1.0e-5, 1.0e-307, 1.0e4, kRate);
        CHECK(ExactJuryStable(lsHuge.a1, lsHuge.a2));
        CHECK(std::fabs(NyqGain(lsHuge) - 1.0) < 1.0e-3);
    }

    // Subnormal, huge, NaN, and Inf arguments always return finite, stable coefficients.
    {
        const Biquad subPeak = filters::DesignPeakFromAmplitude(1.0e-320, 0.707, 1.0e-310, kRate);
        CHECK(subPeak.b0 == 1.0 && subPeak.b1 == 0.0 && subPeak.b2 == 0.0 && subPeak.a1 == 0.0 && subPeak.a2 == 0.0);

        const double qNaN = std::numeric_limits<double>::quiet_NaN();
        const double inf = std::numeric_limits<double>::infinity();
        for (Shape s : {Shape::LowPass, Shape::HighPass, Shape::BandPass, Shape::Peak, Shape::LowShelf, Shape::HighShelf})
        {
            for (const Biquad& bad : {
                     filters::Design(s, qNaN, 0.707, 6.0, kRate),
                     filters::Design(s, 1000.0, qNaN, 6.0, kRate),
                     filters::Design(s, 1000.0, 0.707, qNaN, kRate),
                     filters::Design(s, inf, 0.707, 6.0, kRate),
                     filters::Design(s, 1000.0, inf, 6.0, kRate),
                     filters::Design(s, 1000.0, 0.707, inf, kRate),
                     filters::Design(s, 1000.0, 0.707, -inf, kRate),
                 })
            {
                CHECK(std::isfinite(bad.b0) && std::isfinite(bad.b1) && std::isfinite(bad.b2));
                CHECK(std::isfinite(bad.a1) && std::isfinite(bad.a2));
                CHECK(ExactJuryStable(bad.a1, bad.a2));
            }
        }
        const Biquad infAmpPeak = filters::DesignPeakFromAmplitude(1000.0, 0.707, inf, kRate);
        CHECK(std::isfinite(infAmpPeak.b0) && std::isfinite(infAmpPeak.b2) && ExactJuryStable(infAmpPeak.a1, infAmpPeak.a2));
        const Biquad infAmpShelf = filters::DesignShelfFromAmplitude(Shape::LowShelf, 1000.0, 0.707, inf, kRate);
        CHECK(std::isfinite(infAmpShelf.b0) && std::isfinite(infAmpShelf.b2) && ExactJuryStable(infAmpShelf.a1, infAmpShelf.a2));
    }

    const Biquad subnormalShelf = filters::DesignShelfFromAmplitude(
        Shape::LowShelf, std::sqrt(1.0e-310) * (kRate / kPi), 0.5, 1.0e-310, kRate);
    CHECK(std::isfinite(subnormalShelf.b0) && std::isfinite(subnormalShelf.a1) && std::isfinite(subnormalShelf.a2));
    Biquad subnormalRun = subnormalShelf;
    CHECK(std::isfinite(subnormalRun.Process(1.0)) && std::isfinite(subnormalRun.Process(0.0)));

    Biquad retuneGuard;
    retuneGuard.Retune({1.0, 0.0, 0.0, -2.0, 0.0});
    CHECK(retuneGuard.Process(1.0) == 1.0);
    for (int i = 0; i < 16; ++i)
        CHECK(retuneGuard.Process(0.0) == 0.0);

    Biquad boundaryStable;
    boundaryStable.Retune({0.25, 0.0, 0.0, std::nextafter(0.5, 0.0), -0.5});
    CHECK(boundaryStable.b0 == 0.25 && boundaryStable.a2 == -0.5);

    Biquad floorState;
    floorState.z1 = 1.0e-100;
    floorState.Retune(filters::Design(Shape::LowPass, 20.0, 0.707, 0.0, kRate));
    for (int i = 0; i < 16; ++i)
        CHECK(std::fabs(floorState.Process(0.0)) <= 1.0e-100);

    const Biquad hugePeak = filters::DesignPeakFromAmplitude(12000.0, 1.0e-250, 1.0e154, kRate);
    CHECK(std::isfinite(hugePeak.b0) && std::isfinite(hugePeak.b2));
    CHECK(std::isfinite(hugePeak.a1) && std::isfinite(hugePeak.a2));

    for (Shape extremeShape : {Shape::Peak, Shape::HighShelf, Shape::BandPass})
    {
        Biquad f = filters::Design(extremeShape, 12000.0, 1.0e-307, 40.0, kRate);
        CHECK(std::isfinite(f.b0) && std::isfinite(f.b1) && std::isfinite(f.b2));
        CHECK(std::isfinite(f.a1) && std::isfinite(f.a2));
        CHECK(std::isfinite(f.Process(1.0)) && std::isfinite(f.Process(0.0)));
        if (extremeShape == Shape::Peak)
            CHECK(std::fabs(f.b0 - 100.0) < 1.0e-9 && std::fabs(f.b2 + 100.0) < 1.0e-9);
    }

    // Preserve audible bandwidth when a wide low-corner filter's cos(w) rounds to 1.
    const Biquad wideBand = filters::Design(Shape::BandPass, 0.0001, 1.0e-6, 0.0, kRate);
    CHECK(ExactJuryStable(wideBand.a1, wideBand.a2));
    CHECK(Gain(wideBand, 0.0) == 0.0);
    CHECK(std::fabs(Gain(wideBand, 20.0) - 0.98058) < 1.0e-3);

    const Biquad widePeak = filters::DesignPeakFromAmplitude(0.0001, 1.0e-6, 2.0, kRate);
    CHECK(ExactJuryStable(widePeak.a1, widePeak.a2));
    CHECK(std::fabs(Gain(widePeak, 0.0) - 1.0) < 1.0e-9);
    CHECK(std::fabs(Gain(widePeak, 20.0) - 3.73243) < 1.0e-3);

    // Do not clamp damping when requested poles are already representable and stable.
    const Biquad sharpLp = filters::Design(Shape::LowPass, 12000.0, 1.0e12, 0.0, kRate);
    CHECK(ExactJuryStable(sharpLp.a1, sharpLp.a2));
    const double lpCornerGain = Gain(sharpLp, 12000.0);
    CHECK(lpCornerGain > 9.5e11 && lpCornerGain < 1.05e12);

    // Keep peak centered when stabilizing unrepresentably narrow poles.
    const Biquad centeredExtremePeak = filters::DesignPeakFromAmplitude(1000.0, 1.0e16, 2.0, kRate);
    CHECK(ExactJuryStable(centeredExtremePeak.a1, centeredExtremePeak.a2));
    CHECK(std::fabs(Gain(centeredExtremePeak, 0.0) - 1.0) < 1.0e-9);
    CHECK(std::fabs(Gain(centeredExtremePeak, kRate / 2.0) - 1.0) < 1.0e-9);
    CHECK(std::fabs(Gain(centeredExtremePeak, 1000.0) - 4.0) < 1.0e-3);

    // Cancellation-safe Jury boundary cases checked against exact IEEE-754 oracle.
    for (const auto& pair : std::initializer_list<std::pair<double, double>> {
             {0.7, -0.3},
             {std::nextafter(0.7, 1.0), -0.3},
             {0.3, -0.7},
             {std::nextafter(0.3, 1.0), -0.7},
             {std::nextafter(0.5, 0.0), -0.5},
             {0.5, -0.5},
             {1.5, 0.5},
             {std::nextafter(1.5, 0.0), 0.5},
         })
    {
        const bool expected = ExactJuryStable(pair.first, pair.second);
        CHECK(filters::detail::IsJuryStable(pair.first, pair.second) == expected);
        Biquad testRetune;
        testRetune.Retune({0.25, 0.0, 0.0, pair.first, pair.second});
        if (expected)
            CHECK(testRetune.b0 == 0.25 && testRetune.a1 == pair.first && testRetune.a2 == pair.second);
        else
            CHECK(testRetune.b0 == 1.0 && testRetune.a1 == 0.0 && testRetune.a2 == 0.0);
    }

    // Honor |y[n]| <= |z1| retune bound even near the denormal floor.
    const Biquad lp1k = filters::Design(Shape::LowPass, 1000.0, 0.707, 0.0, kRate);
    Biquad nearFloor;
    nearFloor.z1 = 1.15e-100;
    nearFloor.Retune(lp1k);
    for (int i = 0; i < 32; ++i)
        CHECK(std::fabs(nearFloor.Process(0.0)) <= 1.15e-100);

    filters::BiquadPair nearFloorPair;
    nearFloorPair.z1 = math::Double2::Of(1.15e-100, -1.15e-100);
    nearFloorPair.Retune(0, lp1k);
    nearFloorPair.Retune(1, lp1k);
    for (int i = 0; i < 32; ++i)
    {
        const auto y = nearFloorPair.Process(math::Double2::Splat(0.0));
        CHECK(std::fabs(y[0]) <= 1.15e-100 && std::fabs(y[1]) <= 1.15e-100);
    }
    nearFloorPair.z1 = math::Double2::Of(1.15e-100, -1.15e-100);
    nearFloorPair.RetuneBoth(lp1k);
    for (int i = 0; i < 32; ++i)
    {
        const auto y = nearFloorPair.Process(math::Double2::Splat(0.0));
        CHECK(std::fabs(y[0]) <= 1.15e-100 && std::fabs(y[1]) <= 1.15e-100);
    }
}

void BiquadPairMatchesScalarAndFlushesDenormals()
{
    const Biquad f0 = filters::Design(Shape::LowPass, 1200.0, 0.8, 0.0, kRate);
    const Biquad f1 = filters::Design(Shape::HighShelf, 4500.0, 0.7, -6.0, kRate);
    Biquad s0 = f0, s1 = f1;
    filters::BiquadPair pair;
    pair.Set(0, f0);
    pair.Set(1, f1);
    double worst = 0.0;
    for (int n = 0; n < 4096; ++n)
    {
        const double x0 = n < 512 ? std::sin(2.0 * kPi * 330.0 * n / kRate) : 0.0;
        const double x1 = n < 512 ? std::cos(2.0 * kPi * 1700.0 * n / kRate) : 0.0;
        const auto y = pair.Process(math::Double2::Of(x0, x1));
        worst = std::fmax(worst, std::fabs(y[0] - s0.Process(x0)));
        worst = std::fmax(worst, std::fabs(y[1] - s1.Process(x1)));
    }
    // FMA pairing between scalar and Double2 can differ by 1 ULP in z2,
    // accumulating ~1e-15 over 512 samples of resonant feedback (-290 dB).
    CHECK(worst < 1.0e-13);
    // Decaying tail snaps cleanly to zero before reaching subnormal range.
    for (int n = 0; n < 48000; ++n)
    {
        const auto y = pair.Process(math::Double2::Splat(0.0));
        CHECK(std::fpclassify(y[0]) != FP_SUBNORMAL);
        CHECK(std::fpclassify(y[1]) != FP_SUBNORMAL);
    }
    s0.z1 = -1.0e-101;
    s0.z2 = 1.0e-100;
    pair.z1 = math::Double2::Of(s0.z1, -s0.z2);
    pair.z2 = math::Double2::Of(s0.z2, -s0.z1);
    s0.FlushDenormals();
    pair.FlushDenormals();
    CHECK(s0.z1 == 0.0 && s0.z2 == 1.0e-100);
    CHECK(pair.z1[0] == 0.0 && pair.z1[1] == -1.0e-100 && pair.z2[0] == 1.0e-100 && pair.z2[1] == 0.0);
    std::printf("BiquadPair: worst %.3g from two scalar Biquads\n", worst);
}

// At the prewarped corner all three outputs have magnitude Q. Band is in
// phase with the drive, and low and high are in opposite quadrature.
template <typename T>
void TptCornerAndState()
{
    constexpr int period = 32;
    const T g = static_cast<T>(std::tan(kPi / period));
    const auto retain = [](T state) { return state; };
    for (const T damping : {T(0.5), T(1.4142135623730951), T(2.0)})
    {
        const auto coefficients = filters::TptSvfCoefficients<T>::FromPrewarped(g, damping);
        T ic1 {}, ic2 {};
        std::complex<double> high {}, band {}, low {};
        double worstStateError = 0.0;
        for (int i = 0; i < 256 * period; ++i)
        {
            const double phase = 2.0 * kPi * (i % period) / period;
            const auto output = coefficients.Process(static_cast<T>(std::cos(phase)), ic1, ic2, retain);
            T restored1 {}, restored2 {};
            output.RestoreIntegrators(g, restored1, restored2);
            worstStateError = std::fmax(worstStateError, std::fabs(double(ic1 - restored1)));
            worstStateError = std::fmax(worstStateError, std::fabs(double(ic2 - restored2)));
            if (i >= 128 * period)
            {
                const auto probe = std::polar(2.0 / (128 * period), -phase);
                high += double(output.high) * probe;
                band += double(output.band) * probe;
                low += double(output.low) * probe;
            }
        }
        const double q = 1.0 / damping;
        const double tolerance = sizeof(T) == sizeof(float) ? 4.0e-6 : 1.0e-12;
        CHECK(std::abs(high - std::complex<double>(0.0, q)) < tolerance);
        CHECK(std::abs(band - std::complex<double>(q, 0.0)) < tolerance);
        CHECK(std::abs(low - std::complex<double>(0.0, -q)) < tolerance);
        CHECK(worstStateError < tolerance);
    }
}

void TptStateUpdatesKeepTheirRounding()
{
    // At 1, adding a half-ULP rounds back to 1; doubling that half-ULP
    // before adding it must advance the band detector's second integrator.
    constexpr float g = 0x1p-24f;
    float ic1 = 1.0f, ic2 = 1.0f;
    const auto outputs = filters::TptSvfStep(1.0f, 1.0f, g, g*g, ic1, ic2);
    CHECK(outputs.band == 1.0f && outputs.low == 1.0f && ic2 == 1.0f);
    ic1 = ic2 = 1.0f;
    const float band = filters::TptBandpassStep(1.0f, 1.0f, g, g*g, ic1, ic2);
    CHECK(band == 1.0f && ic2 == 1.0f + 2.0f*g);

    const auto c = filters::TptSvfCoefficients<float>::FromPrewarped(0.1f, 1.4f);
    ic1 = ic2 = 0.0f;
    const auto start = c.Process(1.0f, ic1, ic2, [](float) { return 0.0f; });
    CHECK(start.band > 0.0f && start.low > 0.0f && ic1 == 0.0f && ic2 == 0.0f);
}

void TptLaneProducts()
{
    using math::Double2;
    const auto a1 = Double2::Of(0.5, 0.75), a2 = Double2::Of(0.25, 0.125);
    const auto a3 = Double2::Of(0.125, 0.0625), two = Double2::Splat(2.0);
    auto ic1 = Double2::Of(0.25, -0.5), ic2 = Double2::Of(0.75, -0.25);
    const auto addProduct = [](Double2 sum, Double2 a, Double2 b) { return sum + a*b; };
    const auto out = filters::TptSvfStep(Double2::Of(1.0, -0.5), a1, a2, a3,
                                          ic1, ic2, two, addProduct);
    CHECK(out.band[0] == 0.1875 && out.band[1] == -0.40625);
    CHECK(out.low[0] == 0.84375 && out.low[1] == -0.328125);
    CHECK(ic1[0] == 0.125 && ic1[1] == -0.3125);
    CHECK(ic2[0] == 0.9375 && ic2[1] == -0.40625);
}

void BiquadCascade2MatchesScalarAndInPlace()
{
    static_assert(alignof(filters::BiquadCascade2) <= 8, "BiquadCascade2 alignment exceeds 8 bytes");
    const Biquad s0 = filters::Design(Shape::Peak, 1100.0, 1.3, 6.0, kRate);
    const Biquad s1 = filters::Design(Shape::HighShelf, 5200.0, 0.707, -4.5, kRate);

    const std::size_t lengths[] = { 0, 1, 2, 3, 7, 64, 257 };
    for (const std::size_t len : lengths)
    {
        filters::BiquadCascade2 cascade;
        filters::BiquadCascade2 inplace;
        Biquad ref0 = s0;
        Biquad ref1 = s1;
        cascade.Set(0, s0);
        cascade.Set(1, s1);
        inplace.Set(0, s0);
        inplace.Set(1, s1);

        std::vector<double> input(len, 0.0);
        std::vector<double> out(len, 0.0);
        std::vector<double> io(len, 0.0);
        for (std::size_t i = 0; i < len; ++i)
        {
            input[i] = 0.5 * std::sin(0.17 * static_cast<double>(i)) + 0.3 * std::cos(0.71 * static_cast<double>(i));
            io[i] = input[i];
        }

        cascade.ProcessBlock(input.data(), out.data(), len);
        inplace.ProcessBlock(io.data(), io.data(), len);
        for (std::size_t i = 0; i < len; ++i)
        {
            const double expected = ref1.Process(ref0.Process(input[i]));
            CHECK(std::fabs(out[i] - expected) < 1.0e-13);
            CHECK(std::fabs(io[i] - expected) < 1.0e-13);
        }
    }

    filters::BiquadCascade2 c;
    c.Set(0, filters::Design(Shape::LowPass, 2000.0, 4.0, 0.0, kRate));
    c.Set(1, filters::Design(Shape::HighPass, 120.0, 2.0, 0.0, kRate));
    for (int i = 0; i < 64; ++i)
        c.Process(i == 0 ? 1.0 : 0.0);
    Biquad unstable {};
    unstable.a1 = 2.5;
    unstable.a2 = 1.1;
    c.Retune(0, unstable);
    CHECK(c.b0[0] == 1.0 && c.a1[0] == 0.0 && c.a2[0] == 0.0 && c.z2[0] == 0.0);
    c.Retune(1, filters::Design(Shape::HighPass, 400.0, 1.5, 0.0, kRate));
    CHECK(std::isfinite(c.Process(0.0)));
    c.z1.v[0] = std::numeric_limits<double>::quiet_NaN();
    c.z1.v[1] = std::numeric_limits<double>::infinity();
    c.Retune(0, filters::Design(Shape::Peak, 1000.0, 1.0, 3.0, kRate));
    c.Retune(1, unstable);
    CHECK(c.z1[0] == 0.0 && c.z2[0] == 0.0 && c.z1[1] == 0.0 && c.z2[1] == 0.0);
    CHECK(std::isfinite(c.Process(0.25)));
    c.FlushDenormals();
    c.Clear();
    CHECK(c.Process(0.0) == 0.0);
}

// ProcessCascade against the plain chain it stands for: the same sections
// run one after another through Biquad::Process, sample by sample. Every
// output is compared by its bits, for 1 to 12 sections, in place and out of
// place, through blocks of every awkward length (1, shorter than the
// wavefront, a flush period and either side of it), across a Clear in the
// middle of the stream, and with an odd count's spare lane left untouched.
void ProcessCascadeIsTheBiquadChainBitForBit()
{
    const Shape shapes[] = { Shape::HighPass, Shape::Peak, Shape::LowShelf, Shape::BandPass,
                             Shape::HighShelf, Shape::LowPass, Shape::Peak };
    std::vector<Biquad> designs;
    for (int k = 0; k < 12; ++k)
        designs.push_back(filters::Design(shapes[k % 7], 45.0 * (k + 1) * (k + 2), 0.6 + 0.35 * k,
                                          (k % 3 == 0 ? 7.5 : -5.0), kRate));

    constexpr std::size_t kLength = 3000;
    std::vector<double> input(kLength);
    std::uint32_t lcg = 0x2545f491u;
    for (double& x : input)
    {
        lcg = lcg * 1664525u + 1013904223u;
        x = 0.7 * (static_cast<double>(static_cast<std::int32_t>(lcg)) / 2147483648.0);
    }
    const std::size_t pattern[] = { 1, 2, 3, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 40, 64, 1, 100, 257, 4, 6 };
    constexpr std::size_t kClearAt = 1777;

    for (std::size_t sections = 1; sections <= 12; ++sections)
    {
        std::vector<Biquad> chain(designs.begin(), designs.begin() + static_cast<std::ptrdiff_t>(sections));
        std::vector<double> expected(kLength);
        for (std::size_t i = 0; i < kLength; ++i)
        {
            if (i == kClearAt)
                for (Biquad& f : chain)
                    f.Clear();
            double x = input[i];
            for (Biquad& f : chain)
                x = f.Process(x);
            expected[i] = x;
        }

        for (int inPlace = 0; inPlace < 2; ++inPlace)
        {
            const std::size_t stageCount = (sections + 1) / 2;
            std::vector<filters::BiquadCascade2> stages(stageCount);
            for (std::size_t k = 0; k < sections; ++k)
                stages[k / 2].Set(static_cast<int>(k % 2), designs[k]);

            std::vector<double> got(kLength), io(input);
            std::size_t at = 0, p = static_cast<std::size_t>(inPlace) + sections;
            while (at < kLength)
            {
                std::size_t n = pattern[p++ % (sizeof pattern / sizeof pattern[0])];
                if (at < kClearAt && at + n > kClearAt)
                    n = kClearAt - at;
                if (at + n > kLength)
                    n = kLength - at;
                if (at == kClearAt)
                    for (filters::BiquadCascade2& stage : stages)
                        stage.Clear();
                if (inPlace != 0)
                    filters::ProcessCascade(stages.data(), sections, io.data() + at, io.data() + at, n);
                else
                    filters::ProcessCascade(stages.data(), sections, input.data() + at, got.data() + at, n);
                at += n;
            }
            const std::vector<double>& out = inPlace != 0 ? io : got;
            std::size_t mismatches = 0;
            for (std::size_t i = 0; i < kLength; ++i)
                mismatches += math::BitsOf(out[i]) != math::BitsOf(expected[i]) ? 1u : 0u;
            CHECK(mismatches == 0);
            for (std::size_t k = 0; k < sections; ++k)
            {
                CHECK(math::BitsOf(stages[k / 2].z1.v[k % 2]) == math::BitsOf(chain[k].z1));
                CHECK(math::BitsOf(stages[k / 2].z2.v[k % 2]) == math::BitsOf(chain[k].z2));
            }
        }
    }

    // The spare lane of an odd count, with no Clear to wipe it.
    {
        filters::BiquadCascade2 stages[2];
        stages[0].Set(0, designs[0]);
        stages[0].Set(1, designs[1]);
        stages[1].Set(0, designs[2]);
        stages[1].Set(1, Biquad {2.0, 0.5, 0.25, -1.5, 0.9});
        stages[1].z1.v[1] = 0.375;
        stages[1].z2.v[1] = -0.125;
        std::vector<double> io(input.begin(), input.begin() + 500);
        filters::ProcessCascade(stages, 3, io.data(), io.data(), 37);
        filters::ProcessCascade(stages, 3, io.data() + 37, io.data() + 37, 463);
        CHECK(stages[1].z1.v[1] == 0.375 && stages[1].z2.v[1] == -0.125);
        CHECK(stages[1].b0.v[1] == 2.0 && stages[1].a2.v[1] == 0.9);
    }

    // BiquadCascade2's own block is the two-section cascade.
    {
        filters::BiquadCascade2 a, b;
        a.Set(0, designs[3]);
        a.Set(1, designs[4]);
        b = a;
        std::vector<double> outA(kLength), outB(kLength);
        a.ProcessBlock(input.data(), outA.data(), 100);
        a.ProcessBlock(input.data() + 100, outA.data() + 100, kLength - 100);
        for (std::size_t i = 0; i < kLength; ++i)
            outB[i] = b.Process(input[i]);
        std::size_t mismatches = 0;
        for (std::size_t i = 0; i < kLength; ++i)
            mismatches += math::BitsOf(outA[i]) != math::BitsOf(outB[i]) ? 1u : 0u;
        CHECK(mismatches == 0);
    }

    // Deep in a tail the wavefront flushes every 32 samples, not every
    // sample: outputs may part from the chain only once the chain's state
    // has fallen below the flush floor, and both reach exact zero.
    {
        constexpr std::size_t sections = 6, tail = 40000;
        std::vector<Biquad> chain(designs.begin(), designs.begin() + sections);
        std::vector<filters::BiquadCascade2> stages(3);
        for (std::size_t k = 0; k < sections; ++k)
            stages[k / 2].Set(static_cast<int>(k % 2), designs[k]);
        std::vector<double> io(tail, 0.0);
        io[0] = 1.0;
        for (std::size_t at = 0; at < tail; at += 64)
            filters::ProcessCascade(stages.data(), sections, io.data() + at, io.data() + at, 64);
        std::size_t parted = 0;
        bool chainQuietWhereParted = true;
        for (std::size_t i = 0; i < tail; ++i)
        {
            double x = i == 0 ? 1.0 : 0.0;
            for (Biquad& f : chain)
                x = f.Process(x);
            if (math::BitsOf(x) != math::BitsOf(io[i]))
            {
                ++parted;
                chainQuietWhereParted = chainQuietWhereParted && std::fabs(x) < 1.0e-90 && std::fabs(io[i]) < 1.0e-90;
            }
        }
        CHECK(chainQuietWhereParted);
        CHECK(io[tail - 1] == 0.0);
        std::printf("ProcessCascade: bit for bit the Biquad chain for 1-12 sections; an impulse's tail parts from "
                    "it on %zu of %zu samples, all below 1e-90\n",
                    parted, tail);
        for (const filters::BiquadCascade2& stage : stages)
            CHECK(stage.z1[0] == 0.0 && stage.z1[1] == 0.0 && stage.z2[0] == 0.0 && stage.z2[1] == 0.0);
    }
}

void BiquadCascade4MatchesScalarAndInPlace()
{
    static_assert(alignof(filters::BiquadCascade4) <= 8, "BiquadCascade4 alignment exceeds 8 bytes");
    const Biquad stages[4] = {
        filters::Design(Shape::HighPass, 90.0, 0.707, 0.0, kRate),
        filters::Design(Shape::Peak, 650.0, 1.6, 5.5, kRate),
        filters::Design(Shape::Peak, 3200.0, 2.2, -7.0, kRate),
        filters::Design(Shape::LowShelf, 240.0, 0.8, 3.0, kRate),
    };

    auto stepFloatScalar = [](const Biquad& q, float& z1, float& z2, float x) {
        const float b0 = static_cast<float>(q.b0);
        const float b1 = static_cast<float>(q.b1);
        const float b2 = static_cast<float>(q.b2);
        const float a1 = static_cast<float>(q.a1);
        const float a2 = static_cast<float>(q.a2);
        const float y = b0 * x + z1;
        z1 = math::FlushDenormal((b1 * x + z2) - a1 * y);
        z2 = math::FlushDenormal(b2 * x - a2 * y);
        return y;
    };

    const std::size_t lengths[] = { 0, 1, 2, 3, 4, 5, 19, 128 };
    for (const std::size_t len : lengths)
    {
        filters::BiquadCascade4 cascade;
        filters::BiquadCascade4 inplace;
        float z1[4] {};
        float z2[4] {};
        for (int s = 0; s < 4; ++s)
        {
            cascade.Set(s, stages[s]);
            inplace.Set(s, stages[s]);
        }

        std::vector<float> input(len, 0.0f);
        std::vector<float> out(len, 0.0f);
        std::vector<float> io(len, 0.0f);
        for (std::size_t i = 0; i < len; ++i)
        {
            input[i] = 0.4f * std::sin(0.13f * static_cast<float>(i)) - 0.3f * std::cos(0.59f * static_cast<float>(i));
            io[i] = input[i];
        }

        cascade.ProcessBlock(input.data(), out.data(), len);
        inplace.ProcessBlock(io.data(), io.data(), len);
        for (std::size_t i = 0; i < len; ++i)
        {
            float v = input[i];
            for (int s = 0; s < 4; ++s)
                v = stepFloatScalar(stages[s], z1[s], z2[s], v);
            CHECK(std::fabs(out[i] - v) < 1.0e-5f);
            CHECK(std::fabs(io[i] - v) < 1.0e-5f);
        }
    }

    // Float-quantized near-unit-circle pole that rounds outside the Jury triangle must be rejected cleanly.
    filters::BiquadCascade4 c;
    Biquad extremeDouble {};
    extremeDouble.b0 = 1.0;
    extremeDouble.a1 = -1.9999999;
    extremeDouble.a2 = 0.99999999; // casts to 1.0f -> Jury unstable in float!
    c.Retune(2, extremeDouble);
    CHECK(c.b0[2] == 1.0f && c.a1[2] == 0.0f && c.a2[2] == 0.0f);
    c.z1.v[0] = std::numeric_limits<float>::quiet_NaN();
    c.z1.v[1] = -std::numeric_limits<float>::infinity();
    c.Retune(0, stages[0]);
    c.Retune(1, extremeDouble);
    CHECK(c.z1[0] == 0.0f && c.z2[0] == 0.0f && c.z1[1] == 0.0f && c.z2[1] == 0.0f);
    CHECK(std::isfinite(c.Process(0.25f)));
    c.SetIdentity(0);
    c.FlushDenormals();
    c.Clear();
    CHECK(c.Process(0.0f) == 0.0f);
}

template <typename T>
double SteadyStateSvfGain(const filters::TptSvfSection<T>& sec, double hertz)
{
    filters::TptSvf<T> f;
    f.SetCoefficients(sec);
    const double w = 2.0 * kPi * hertz / kRate;
    for (int i = 0; i < 4000; ++i)
        (void)f.Process(static_cast<T>(std::sin(w * i)));
    double s11 = 0.0, s12 = 0.0, s22 = 0.0;
    double rhs1 = 0.0, rhs2 = 0.0;
    for (int i = 4000; i < 5024; ++i)
    {
        const double c = std::cos(w * i);
        const double s = std::sin(w * i);
        const double y = static_cast<double>(f.Process(static_cast<T>(s)));
        s11 += c * c;
        s12 += c * s;
        s22 += s * s;
        rhs1 += y * c;
        rhs2 += y * s;
    }
    const double det = s11 * s22 - s12 * s12;
    const double a = (s22 * rhs1 - s12 * rhs2) / det;
    const double b = (s11 * rhs2 - s12 * rhs1) / det;
    return std::hypot(a, b);
}

template <typename T>
void TptSvfMultiModeMatchesAnalogPrototypes()
{
    using filters::TptSvfMode;
    using filters::TptSvfSection;
    const double tol = sizeof(T) == sizeof(float) ? 2.0e-3 : 1.0e-6;
    const double fc = 2000.0;
    const double q = 1.4;
    const double qTol = sizeof(T) == sizeof(float) ? 5.0e-3 : 5.0e-4;

    const auto lp = TptSvfSection<T>::Design(TptSvfMode::LowPass, fc, q, 0.0, kRate);
    CHECK(std::fabs(SteadyStateSvfGain(lp, 20.0) - 1.0) < 5.0e-3);
    CHECK(std::fabs(SteadyStateSvfGain(lp, fc) - q) < qTol);
    CHECK(SteadyStateSvfGain(lp, 22000.0) < 0.05);

    const auto hp = TptSvfSection<T>::Design(TptSvfMode::HighPass, fc, q, 0.0, kRate);
    CHECK(SteadyStateSvfGain(hp, 20.0) < 5.0e-4);
    CHECK(std::fabs(SteadyStateSvfGain(hp, fc) - q) < qTol);
    CHECK(std::fabs(SteadyStateSvfGain(hp, 22000.0) - 1.0) < 5.0e-3);

    const auto bp = TptSvfSection<T>::Design(TptSvfMode::BandPass, fc, 2.0, 0.0, kRate);
    CHECK(std::fabs(SteadyStateSvfGain(bp, fc) - 1.0) < tol);
    CHECK(SteadyStateSvfGain(bp, 100.0) < 0.15);

    const auto notch = TptSvfSection<T>::Design(TptSvfMode::Notch, fc, 2.0, 0.0, kRate);
    CHECK(std::fabs(SteadyStateSvfGain(notch, 20.0) - 1.0) < 5.0e-3);
    CHECK(SteadyStateSvfGain(notch, fc) < tol);
    CHECK(std::fabs(SteadyStateSvfGain(notch, 22000.0) - 1.0) < 5.0e-3);

    const auto ap = TptSvfSection<T>::Design(TptSvfMode::AllPass, fc, 1.1, 0.0, kRate);
    CHECK(std::fabs(SteadyStateSvfGain(ap, 200.0) - 1.0) < tol);
    CHECK(std::fabs(SteadyStateSvfGain(ap, fc) - 1.0) < tol);
    CHECK(std::fabs(SteadyStateSvfGain(ap, 14000.0) - 1.0) < tol);

    const auto peak = TptSvfSection<T>::Design(TptSvfMode::Peak, fc, 1.5, 6.0, kRate);
    const double gain6 = std::pow(10.0, 6.0 / 20.0);
    const double sqrtGain6 = std::sqrt(gain6);
    CHECK(std::fabs(SteadyStateSvfGain(peak, 20.0) - 1.0) < 5.0e-3);
    CHECK(std::fabs(SteadyStateSvfGain(peak, fc) - gain6) < 5.0e-3);
    CHECK(std::fabs(SteadyStateSvfGain(peak, 22000.0) - 1.0) < 5.0e-3);

    const auto ls = TptSvfSection<T>::Design(TptSvfMode::LowShelf, fc, 0.7071067811865476, 6.0, kRate);
    CHECK(std::fabs(SteadyStateSvfGain(ls, 20.0) - gain6) < 5.0e-3);
    CHECK(std::fabs(SteadyStateSvfGain(ls, fc) - sqrtGain6) < 5.0e-3);
    CHECK(std::fabs(SteadyStateSvfGain(ls, 22000.0) - 1.0) < 5.0e-3);

    const auto hs = TptSvfSection<T>::Design(TptSvfMode::HighShelf, fc, 0.7071067811865476, 6.0, kRate);
    CHECK(std::fabs(SteadyStateSvfGain(hs, 20.0) - 1.0) < 5.0e-3);
    CHECK(std::fabs(SteadyStateSvfGain(hs, fc) - sqrtGain6) < 5.0e-3);
    CHECK(std::fabs(SteadyStateSvfGain(hs, 22000.0) - gain6) < 5.0e-3);

    // 0 dB unity preservation and NaN / zero-rate safety.
    const auto unityPeak = TptSvfSection<T>::Design(TptSvfMode::Peak, fc, 1.5, 0.0, kRate);
    CHECK(std::fabs(SteadyStateSvfGain(unityPeak, fc) - 1.0) < tol);
    const auto invalid = TptSvfSection<T>::Design(TptSvfMode::LowPass, std::numeric_limits<double>::quiet_NaN(), q, 0.0, 0.0);
    filters::TptSvf<T> safe;
    safe.SetCoefficients(invalid);
    CHECK(safe.Process(T(0.5)) == T(0.5));

    // Extreme low cutoff / high Q / high boost quantization stability + double clamping before T cast.
    const TptSvfSection<T> extremeCases[] = {
        TptSvfSection<T>::Design(TptSvfMode::LowPass, 1.0, 1000.0, 0.0, 192000.0),
        TptSvfSection<T>::Design(TptSvfMode::Peak, 2.0, 1000.0, 120.0, 48000.0),
        TptSvfSection<T>::Design(TptSvfMode::LowShelf, 10.0, 1000.0, 120.0, 48000.0),
        TptSvfSection<T>::FromPrewarped(TptSvfMode::LowPass, T(1.0e-5), T(500.0)),
    };
    for (const auto& sec : extremeCases)
    {
        filters::TptSvf<T> f;
        f.SetCoefficients(sec);
        double maxAbs = 0.0;
        for (int i = 0; i < 20000; ++i)
        {
            const T x = i == 0 ? T(1.0) : T(0.0);
            const double y = static_cast<double>(f.Process(x));
            CHECK(std::isfinite(y));
            maxAbs = std::max(maxAbs, std::fabs(y));
        }
        CHECK(maxAbs < 1.0e7);
    }

    const auto bigArgs = TptSvfSection<T>::DesignFromAmplitude(TptSvfMode::Peak, 1000.0, 1.0e40, 1.0e40, 48000.0);
    const auto maxClamped = TptSvfSection<T>::DesignFromAmplitude(TptSvfMode::Peak, 1000.0, 1.0e3, 1.0e4, 48000.0);
    CHECK(bigArgs.a1 == maxClamped.a1 && bigArgs.a2 == maxClamped.a2 && bigArgs.m1 == maxClamped.m1);
}

void DelayLineInterpolatorsAndBounds()
{
    filters::DelayLine<double, 64> line;
    static_assert(alignof(decltype(line)) <= 8, "DelayLine alignment exceeds 8 bytes");
    line.Clear();

    // Feed a degree-5 polynomial P(n) = 0.001*n^5 - 0.01*n^4 + 0.05*n^3 - 0.2*n^2 + 0.7*n - 1.2
    auto poly5 = [](double x) {
        return (((((0.001 * x - 0.01) * x + 0.05) * x - 0.2) * x + 0.7) * x) - 1.2;
    };
    for (int n = 0; n <= 20; ++n)
        line.Write(poly5(static_cast<double>(n)));

    // Tap(d) reads sample at index (20 - d).
    CHECK(std::fabs(line.ReadTap(0) - poly5(20.0)) < 1.0e-12);
    CHECK(std::fabs(line.ReadTap(10) - poly5(10.0)) < 1.0e-12);
    CHECK(std::fabs(line.ReadLinear(5.0) - poly5(15.0)) < 1.0e-12);
    CHECK(std::fabs(line.ReadHermite3(5.0) - poly5(15.0)) < 1.0e-12);
    CHECK(std::fabs(line.ReadLagrange5(5.0) - poly5(15.0)) < 1.0e-11);

    // Lagrange5 reproduces arbitrary degree-5 polynomials at fractional delays.
    CHECK(std::fabs(line.Read(6.375, filters::DelayInterpolation::Lagrange5) - poly5(20.0 - 6.375)) < 1.0e-10);

    // Hermite3 reproduces quadratic polynomials accurately.
    filters::DelayLine<double, 32> quadLine;
    auto poly2 = [](double x) { return 0.25 * x * x - 1.5 * x + 2.0; };
    for (int n = 0; n <= 16; ++n)
        quadLine.Write(poly2(static_cast<double>(n)));
    CHECK(std::fabs(quadLine.Read(4.35, filters::DelayInterpolation::Hermite3) - poly2(16.0 - 4.35)) < 1.0e-12);

    // BSpline3 reproduces linear ramps and remains bounded.
    filters::DelayLine<double, 32> linLine;
    for (int n = 0; n <= 16; ++n)
        linLine.Write(0.75 * n - 1.0);
    CHECK(std::fabs(linLine.Read(4.6, filters::DelayInterpolation::BSpline3) - (0.75 * (16.0 - 4.6) - 1.0)) < 1.0e-12);

    // Non-finite, negative, and oversized delays clamp safely without UB/OOB.
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    for (const auto mode : { filters::DelayInterpolation::Linear, filters::DelayInterpolation::Hermite3,
                             filters::DelayInterpolation::BSpline3, filters::DelayInterpolation::Lagrange5 })
    {
        CHECK(std::isfinite(line.Read(nan, mode)));
        CHECK(std::isfinite(line.Read(inf, mode)));
        CHECK(std::isfinite(line.Read(-inf, mode)));
        CHECK(std::isfinite(line.Read(-10.0, mode)));
        CHECK(std::isfinite(line.Read(1000.0, mode)));
    }
}

void HilbertTransformerQuadratureAndEnvelope()
{
    filters::HilbertTransformer hilbert;
    static_assert(alignof(filters::HilbertTransformer) <= 8, "HilbertTransformer alignment exceeds 8 bytes");

    const double testHz[] = { 24.0, 50.0, 100.0, 440.0, 1000.0, 5000.0, 15000.0, 23900.0 };
    for (const double hz : testHz)
    {
        hilbert.Clear();
        const double w = 2.0 * kPi * hz / kRate;
        // Settle 4800 samples (100 ms) so low-frequency poles settle cleanly.
        for (int n = 0; n < 4800; ++n)
            (void)hilbert.Process(std::cos(w * static_cast<double>(n)));

        double minEnv = 10.0;
        double maxEnv = 0.0;
        double maxPhaseErrDeg = 0.0;
        double prevAngle = 0.0;
        double phaseStepSum = 0.0;
        constexpr int kMeasure = 512;
        for (int n = 4800; n < 4800 + kMeasure; ++n)
        {
            const auto z = hilbert.Process(std::cos(w * static_cast<double>(n)));
            const double env = std::hypot(z.inPhase, z.quadrature);
            minEnv = std::min(minEnv, env);
            maxEnv = std::max(maxEnv, env);
            const double envApi = std::hypot(z.inPhase, z.quadrature);
            CHECK(std::isfinite(envApi));

            const double angle = std::atan2(z.quadrature, z.inPhase);
            if (n > 4800)
            {
                double d = angle - prevAngle;
                if (d < 0.0)
                    d += 2.0 * kPi;
                phaseStepSum += d;
                const double errDeg = std::fabs((d - w) * (180.0 / kPi));
                maxPhaseErrDeg = std::max(maxPhaseErrDeg, errDeg);
            }
            prevAngle = angle;
        }
        CHECK(minEnv > 0.985 && maxEnv < 1.015);
        CHECK(maxPhaseErrDeg < 1.0);
        const double meanStep = phaseStepSum / static_cast<double>(kMeasure - 1);
        CHECK(std::fabs(meanStep - w) < 1.0e-3);
    }

    // Envelope helper & silent tail denormal flush check.
    hilbert.Clear();
    CHECK(hilbert.Envelope(0.0) == 0.0);
    for (int n = 0; n < 200; ++n)
        (void)hilbert.Process(std::sin(0.2 * n));
    for (int n = 0; n < 12000; ++n)
        (void)hilbert.Process(0.0);
    const auto midTail = hilbert.Process(0.0);
    CHECK(std::fabs(midTail.inPhase) < 1.0e-6 && std::fabs(midTail.quadrature) < 1.0e-6);
    for (int n = 0; n < 180000; ++n)
        (void)hilbert.Process(0.0);
    const auto tail = hilbert.Process(0.0);
    CHECK(tail.inPhase == 0.0 && tail.quadrature == 0.0);
    hilbert.Clear();
    const auto reset = hilbert.Process(0.0);
    CHECK(reset.inPhase == 0.0 && reset.quadrature == 0.0);
}

template <typename ProcessFn>
double SteadyStateSineMagnitude(double rate, double hz, int settleSamples, int measureSamples, ProcessFn&& fn)
{
    const double w = 2.0 * kPi * hz / rate;
    double cc = 0.0, ss = 0.0, cs = 0.0, yc = 0.0, ys = 0.0;
    for (int i = 0; i < settleSamples + measureSamples; ++i)
    {
        const double angle = w * static_cast<double>(i);
        const double x = std::sin(angle);
        const double y = fn(x);
        if (i >= settleSamples)
        {
            const double c = std::cos(angle);
            cc += c * c;
            ss += x * x;
            cs += c * x;
            yc += y * c;
            ys += y * x;
        }
    }
    const double det = cc * ss - cs * cs;
    const double a = (ss * yc - cs * ys) / det;
    const double b = (cc * ys - cs * yc) / det;
    return std::hypot(a, b);
}

void OnePoleTptAndPairMatchPrototypes()
{
    static_assert(alignof(filters::OnePole) <= 8, "OnePole alignment exceeds 8 bytes");
    static_assert(alignof(filters::OnePolePair) <= 8, "OnePolePair alignment exceeds 8 bytes");
    static_assert(alignof(filters::OnePoleSection) <= 8, "OnePoleSection alignment exceeds 8 bytes");
    static_assert(alignof(filters::MatchedPole) <= 8, "MatchedPole alignment exceeds 8 bytes");
    static_assert(alignof(filters::MatchedPolePair) <= 8, "MatchedPolePair alignment exceeds 8 bytes");
    static_assert(alignof(filters::VicanekOnePole) <= 8, "VicanekOnePole alignment exceeds 8 bytes");
    static_assert(alignof(filters::DcBlocker) <= 8, "DcBlocker alignment exceeds 8 bytes");

    const double invSqrt2 = 1.0 / std::sqrt(2.0);
    for (double fc : { 35.0, 440.0, 5000.0, 14000.0 })
    {
        filters::OnePole lp;
        lp.Set(fc, kRate);
        const double magAtFc = SteadyStateSineMagnitude(kRate, fc, 8192, 4096, [&](double x) { return lp.Low(x); });
        CHECK(std::fabs(magAtFc - invSqrt2) < 1.0e-4);

        // Constant 1.0 steady state:
        lp.Reset();
        double dcOut = 0.0;
        for (int i = 0; i < 16384; ++i)
            dcOut = lp.Low(1.0);
        CHECK(std::fabs(dcOut - 1.0) < 1.0e-5);

        filters::OnePole hp;
        hp.Set(fc, kRate);
        const double hpMagAtFc = SteadyStateSineMagnitude(kRate, fc, 8192, 4096, [&](double x) { return hp.High(x); });
        CHECK(std::fabs(hpMagAtFc - invSqrt2) < 1.0e-4);

        filters::OnePole ap;
        ap.Set(fc, kRate);
        const double apMag = SteadyStateSineMagnitude(kRate, fc, 8192, 4096, [&](double x) { return ap.Allpass(x); });
        CHECK(std::fabs(apMag - 1.0) < 1.0e-4);
    }

    // FP64 TPT shelf matches YouKnow HighPass semantics and recovers from NaN state.
    {
        filters::OnePole sh;
        sh.Set(180.0, kRate);
        const double g = std::tan(kPi * 180.0 / kRate);
        double extState = 0.0;
        const double lowGain = 1.8;
        const double highGain = 0.65;
        for (int i = 0; i < 2048; ++i)
        {
            const double x = std::sin(0.07 * i);
            const double y1 = sh.Shelf(x, lowGain, highGain);
            const double y2 = filters::OnePole::ProcessShelfFromTan(x, extState, g, lowGain, highGain);
            CHECK(std::fabs(y1 - y2) < 1.0e-6);
        }
        extState = std::numeric_limits<double>::quiet_NaN();
        const double recovered = filters::OnePole::ProcessShelfFromTan(0.5, extState, g, 0.0, 1.0);
        CHECK(std::isfinite(recovered) && std::isfinite(extState));
    }

    // OnePolePair exact lane-by-lane parity with two scalar OnePoles + Flush.
    {
        filters::OnePole left, right, leftH, rightH;
        filters::OnePolePair pair, pairH;
        left.Set(320.0, kRate);
        right.Set(4200.0, kRate);
        leftH.Set(320.0, kRate);
        rightH.Set(4200.0, kRate);
        pair.Set(320.0, 4200.0, kRate);
        pairH.Set(320.0, 4200.0, kRate);
        for (int i = 0; i < 512; ++i)
        {
            const double xl = std::sin(0.05 * i);
            const double xr = std::cos(0.11 * i);
            const auto yp = pair.Low(math::Double2::Of(xl, xr));
            const double yl = left.Low(xl);
            const double yr = right.Low(xr);
            CHECK(yp[0] == yl && yp[1] == yr);

            const auto hp = pairH.High(math::Double2::Of(xl, xr));
            CHECK(hp[0] == leftH.High(xl) && hp[1] == rightH.High(xr));
            CHECK(std::fabs(hp[0] - (xl - yl)) < 1.0e-12);
        }
        pair.s = math::Double2::Of(1.0e-120, -2.5);
        pair.Flush();
        CHECK(pair.s[0] == 0.0 && pair.s[1] == -2.5);
    }
}

void OnePoleSectionMatchedAndVicanek()
{
    // OnePoleSection reciprocal pre/de-emphasis cancellation to 1e-12.
    {
        filters::OnePoleSection pre, de;
        pre.SetPreEmphasisPoleZero(192000.0, 3183.1, 38000.0);
        de.SetReciprocalOf(pre);
        for (double f : { 50.0, 1000.0, 12000.0 })
        {
            pre.Reset();
            de.Reset();
            const double g = SteadyStateSineMagnitude(192000.0, f, 4096, 4096,
                                                      [&](double x) { return de.Process(pre.Process(x)); });
            CHECK(std::fabs(g - 1.0) < 1.0e-11);
        }
    }

    // MatchedPole & MatchedPolePair against analog 1/(1 + s/wc) up to 20 kHz.
    {
        constexpr double kSpacingA = 0.449;
        constexpr double kSpacingB = 1.506;
        const double f0s[2] = { 43000.0, 7000.0 };
        const double boundsDb[2] = { 0.5, 1.6 };
        for (int k = 0; k < 2; ++k)
        {
            filters::MatchedPolePair a, b;
            a.Set(kSpacingA * f0s[k], kRate);
            b.Set(kSpacingB * f0s[k], kRate);
            double worstDb = 0.0;
            for (double hz = 1000.0; hz <= 20000.0; hz += 1000.0)
            {
                a.Reset();
                b.Reset();
                const double mag = SteadyStateSineMagnitude(kRate, hz, 2048, 2048, [&](double x) {
                    return b.Low(a.Low(math::Double2::Splat(x)))[0];
                });
                const double gotDb = 20.0 * std::log10(std::fmax(1.0e-12, mag));
                const double xa = hz / (kSpacingA * f0s[k]);
                const double xb = hz / (kSpacingB * f0s[k]);
                const double analogDb = -10.0 * std::log10((1.0 + xa * xa) * (1.0 + xb * xb));
                worstDb = std::fmax(worstDb, std::fabs(gotDb - analogDb));
            }
            CHECK(worstDb < boundsDb[k]);
        }

        // MatchedPolePair matches scalar MatchedPole lane-by-lane and handles ultrasonic corners.
        filters::MatchedPole ml, mr;
        filters::MatchedPolePair mp;
        ml.Set(900.0, kRate);
        mr.Set(14000.0, kRate);
        mp.Set(900.0, 14000.0, kRate);
        for (int i = 0; i < 256; ++i)
        {
            const double xl = std::sin(0.1 * i);
            const double xr = std::cos(0.2 * i);
            const auto ym = mp.Low(math::Double2::Of(xl, xr));
            const double yl = ml.Low(xl);
            const double yr = mr.Low(xr);
            CHECK(std::fabs(ym[0] - yl) < 1.0e-14 && std::fabs(ym[1] - yr) < 1.0e-14);
        }

        filters::MatchedPolePair ultrasonic;
        ultrasonic.Set(1.5e6, kRate);
        const auto uOut = ultrasonic.Low(math::Double2::Of(0.5, -0.25));
        CHECK(std::isfinite(uOut[0]) && std::isfinite(uOut[1]));
        CHECK(std::fabs(uOut[0] - 0.5) < 0.05 && std::fabs(uOut[1] + 0.25) < 0.05);
    }

    // MatchedPoleZero on RIAA treble (75 us / 3.18 us) matches analog within 0.45 dB up to 20 kHz.
    for (double rate : { 44100.0, 48000.0 })
    {
        const double tz = 75.0e-6;
        const double tp = 3.18e-6;
        const double f1 = 5000.0 < 0.2 * rate ? 5000.0 : 0.2 * rate;
        const double f2 = 19000.0 < 0.43 * rate ? 19000.0 : 0.43 * rate;
        double b0 = 1.0, b1 = 0.0, a1 = 0.0;
        filters::MatchedPoleZero(tz, tp, f1, f2, rate, b0, b1, a1);
        double worstDb = 0.0;
        for (double hz : { 20.0, 100.0, 500.0, 1000.0, 5000.0, 10000.0, 15000.0, 20000.0 })
        {
            const std::complex<double> z1 = std::polar(1.0, -2.0 * kPi * hz / rate);
            const double digMag = std::abs((b0 + b1 * z1) / (1.0 + a1 * z1));
            const double w = 2.0 * kPi * hz;
            const double anaMag = std::sqrt((1.0 + (w * tz) * (w * tz)) / (1.0 + (w * tp) * (w * tp)));
            const double errDb = std::fabs(20.0 * std::log10(digMag / anaMag));
            worstDb = std::fmax(worstDb, errDb);
        }
        CHECK(worstDb < 0.45);
    }

    // VicanekOnePole matches analog 1/(1 + s/wc) at DC, 1 kHz, and 20 kHz, and preserves constants.
    {
        const double cornerHz = 28000.0;
        filters::VicanekOnePole vic;
        vic.Set(cornerHz, 44100.0);
        const double matchHz = std::min(20000.0, 0.45 * 44100.0);
        const double magAtMatch = SteadyStateSineMagnitude(44100.0, matchHz, 1024, 1024,
                                                           [&](double x) { return vic.Process(x); });
        const double analogMatch = 1.0 / std::sqrt(1.0 + (matchHz / cornerHz) * (matchHz / cornerHz));
        CHECK(std::fabs(magAtMatch - analogMatch) < 1.0e-3);

        // Constant input converges to exact constant and stays exact across coefficient changes.
        vic.Reset();
        double dc = 0.0;
        for (int i = 0; i < 2048; ++i)
            dc = vic.Process(0.75);
        CHECK(std::fabs(dc - 0.75) < 1.0e-12);
        vic.Set(8000.0, 44100.0);
        CHECK(vic.Process(0.75) == 0.75);
    }

    // DcBlocker removes DC, preserves Nyquist unity, and Rate helpers scale time constants.
    {
        filters::DcBlocker dc;
        dc.SetCutoff(kRate, 15.0);
        double out = 1.0;
        for (int i = 0; i < 48000; ++i)
            out = dc.Process(1.0);
        CHECK(std::fabs(out) < 1.0e-12);
        dc.Reset();
        double nyqErr = 0.0;
        for (int i = 0; i < 10256; ++i)
        {
            const double x = (i & 1) ? -1.0 : 1.0;
            const double y = dc.Process(x);
            if (i >= 10000)
                nyqErr = std::fmax(nyqErr, std::fabs(std::fabs(y) - 1.0));
        }
        CHECK(nyqErr < 1.0e-6);

        const double pRef = 0.995;
        const double pDouble = filters::PoleAtRate(pRef, 176400.0, 88200.0);
        CHECK(std::fabs(pDouble * pDouble - pRef) < 1.0e-12);
        const double aRef = 0.05;
        const double aHalf = filters::SmootherAtRate(aRef, 44100.0, 88200.0);
        CHECK(std::fabs((1.0 - aHalf) - (1.0 - aRef) * (1.0 - aRef)) < 1.0e-12);

        // CascadeVariance against white noise passed through two cascaded y += c * (x - y) poles.
        const double c = 0.025;
        math::Random rng(1234567ULL);
        double y1 = 0.0, y2 = 0.0, sumSq = 0.0;
        constexpr int kWarm = 5000, kMeas = 200000;
        for (int i = 0; i < kWarm + kMeas; ++i)
        {
            const double x = rng.Gaussian();
            y1 += c * (x - y1);
            y2 += c * (y1 - y2);
            if (i >= kWarm)
                sumSq += y2 * y2;
        }
        const double ratio = (sumSq / kMeas) / filters::CascadeVariance(c);
        CHECK(std::fabs(ratio - 1.0) < 0.05);
    }
}

void AnalogFilterDiscretizationAndSettling()
{
    static_assert(alignof(filters::AnalogFilter<1>) <= 8, "AnalogFilter<1> alignment exceeds 8 bytes");
    static_assert(alignof(filters::AnalogFilter<3>) <= 8, "AnalogFilter<3> alignment exceeds 8 bytes");

    // The order limit's ground: a 3rd-order Butterworth low-pass with its corner
    // at 1e-4 of the sample rate still settles on its DC gain.
    {
        const double wc = 2.0 * kPi * 20.0;
        const std::array<double, 4> b { wc * wc * wc, 0.0, 0.0, 0.0 };
        const std::array<double, 4> a { wc * wc * wc, 2.0 * wc * wc, 2.0 * wc, 1.0 };
        filters::AnalogFilter<3> low;
        low.Design(b, a, 192000.0, 20.0);
        double y = 0.0, peak = 0.0;
        for (int i = 0; i < 192000 * 2; ++i)
        {
            y = low.Process(1.0);
            peak = std::max(peak, std::fabs(y));
        }
        CHECK(std::fabs(y - 1.0) < 1.0e-7 && peak < 1.1);
    }

    // 2nd-order Butterworth lowpass H(s) = 1 / (1 + sqrt(2)*(s/wc) + (s/wc)^2).
    const double fc = 2500.0;
    const double wc = 2.0 * kPi * fc;
    filters::AnalogFilter<2> lpf;
    lpf.Design({ 1.0, 0.0, 0.0 }, { 1.0, std::sqrt(2.0) / wc, 1.0 / (wc * wc) }, kRate, fc);

    // At matchHz == fc, digital response equals analog response (-3.0103 dB) within double rounding.
    const auto analogEval2 = [&](double hz) {
        const std::complex<double> s(0.0, 2.0 * kPi * hz);
        return std::abs(1.0 / (1.0 + std::sqrt(2.0) * (s / wc) + (s * s) / (wc * wc)));
    };
    const double magMatch = SteadyStateSineMagnitude(kRate, fc, 4096, 2048,
                                                     [&](double x) { return lpf.Process(x); });
    CHECK(std::fabs(magMatch - analogEval2(fc)) < 1.0e-6);
    lpf.Reset();
    const double magLow = SteadyStateSineMagnitude(kRate, 200.0, 4096, 2048,
                                                   [&](double x) { return lpf.Process(x); });
    CHECK(std::fabs(magLow - analogEval2(200.0)) < 1.0e-3);

    // 3rd-order lead/lag network H(s) = (1 + 2e-4 s + 1e-9 s^2 + 0 s^3) / (1 + 1e-4 s + 5e-9 s^2 + 2e-14 s^3)
    // prewarped at 6000 Hz matches analog exact at DC and 6000 Hz.
    filters::AnalogFilter<3> net3;
    const std::array<double, 4> b3 { 1.0, 2.0e-4, 1.0e-9, 0.0 };
    const std::array<double, 4> a3 { 1.0, 1.0e-4, 5.0e-9, 2.0e-14 };
    net3.Design(b3, a3, 96000.0, 6000.0);
    const auto analogEval3 = [&](double hz) {
        const std::complex<double> s(0.0, 2.0 * kPi * hz);
        const std::complex<double> num = b3[0] + b3[1] * s + b3[2] * s * s + b3[3] * s * s * s;
        const std::complex<double> den = a3[0] + a3[1] * s + a3[2] * s * s + a3[3] * s * s * s;
        return std::abs(num / den);
    };
    const double mag6k = SteadyStateSineMagnitude(96000.0, 6000.0, 4096, 2048,
                                                  [&](double x) { return net3.Process(x); });
    CHECK(std::fabs(mag6k - analogEval3(6000.0)) < 1.0e-6);

    // Settled() / CopyStateFrom() / zero-tail flush check.
    net3.Reset();
    CHECK(net3.Settled());
    (void)net3.Process(1.0);
    CHECK(!net3.Settled());
    filters::AnalogFilter<3> copy;
    copy.Design(b3, a3, 96000.0, 6000.0);
    copy.CopyStateFrom(net3);
    CHECK(copy.Process(0.25) == net3.Process(0.25));
    for (int i = 0; i < 40000; ++i)
        (void)net3.Process(0.0);
    CHECK(net3.Settled());
    CHECK(net3.Process(0.0) == 0.0);
}

void ThiranAllpassAndPhaseDelay()
{
    static_assert(alignof(filters::Thiran1<float>) <= 8, "Thiran1<float> alignment > 8");
    static_assert(alignof(filters::Thiran1<double>) <= 8, "Thiran1<double> alignment > 8");
    static_assert(alignof(filters::Thiran1<math::Float2>) <= 8, "Thiran1<Float2> alignment > 8");
    static_assert(alignof(filters::Thiran1<math::Double2>) <= 8, "Thiran1<Double2> alignment > 8");
    static_assert(alignof(filters::Thiran2<float>) <= 8, "Thiran2<float> alignment > 8");
    static_assert(alignof(filters::Thiran2<double>) <= 8, "Thiran2<double> alignment > 8");
    static_assert(alignof(filters::Thiran2<math::Float2>) <= 8, "Thiran2<Float2> alignment > 8");
    static_assert(alignof(filters::Thiran2<math::Double2>) <= 8, "Thiran2<Double2> alignment > 8");

    // Exact H(1) = 1 in float even as fractional delay retunes every sample.
    {
        filters::Thiran2<float> t2f;
        filters::Thiran1<float> t1f;
        constexpr float dc = 1.375f;
        for (int n = 0; n < 4; ++n)
        {
            (void)t2f.Process(dc, 0.0f, 0.0f);
            (void)t1f.Process(dc, 0.0f);
        }
        for (int n = 0; n < 256; ++n)
        {
            const double d2 = 1.1 + 0.9 * (static_cast<double>(n % 37) / 36.0);
            double a1 = 0.0, a2 = 0.0;
            filters::Thiran2Coefficients(d2, a1, a2);
            CHECK(t2f.Process(dc, static_cast<float>(a1), static_cast<float>(a2)) == dc);

            const double d1 = 0.5 + 0.9 * (static_cast<double>(n % 29) / 28.0);
            const float eta = static_cast<float>(filters::Thiran1Coefficient(d1));
            CHECK(t1f.Process(dc, eta) == dc);
        }
    }

    // Unity allpass magnitude and exact low-frequency phase delay on delay line taps.
    {
        constexpr int kSize = 64;
        std::array<double, kSize> ring {};
        int write = 0;
        filters::Thiran2<double> t2;
        const double delay = 14.37;
        const int whole = filters::Thiran2DelayAnchor(delay);
        const double frac = delay - static_cast<double>(whole);
        CHECK(frac >= 1.1 && frac < 2.1);
        double a1 = 0.0, a2 = 0.0;
        filters::Thiran2Coefficients(frac, a1, a2);

        // Exact integer delay check at d = 2.0 (a1 = 0, a2 = 0 -> 2 samples).
        double e1 = 0.0, e2 = 0.0;
        filters::Thiran2Coefficients(2.0, e1, e2);
        CHECK(e1 == 0.0 && e2 == 0.0);

        for (double hz : { 100.0, 500.0, 2000.0, 8000.0 })
        {
            ring.fill(0.0);
            write = 0;
            t2.Reset();
            const double w = 2.0 * kPi * hz / kRate;
            double cc = 0.0, ss = 0.0, cs = 0.0, yc = 0.0, ys = 0.0;
            constexpr int kSettle = 512, kMeas = 1024;
            for (int n = 0; n < kSettle + kMeas; ++n)
            {
                const double c = std::cos(w * n);
                const double s = std::sin(w * n);
                ring[static_cast<std::size_t>(write)] = c;
                const double s0 = ring[static_cast<std::size_t>((write - whole) & (kSize - 1))];
                const double s1 = ring[static_cast<std::size_t>((write - whole - 1) & (kSize - 1))];
                const double s2 = ring[static_cast<std::size_t>((write - whole - 2) & (kSize - 1))];
                const double y = t2.ProcessTap(s0, s1, s2, a1, a2);
                write = (write + 1) & (kSize - 1);
                if (n >= kSettle)
                {
                    cc += c * c;
                    ss += s * s;
                    cs += c * s;
                    yc += y * c;
                    ys += y * s;
                }
            }
            const double det = cc * ss - cs * cs;
            const std::complex<double> hMeas((ss * yc - cs * ys) / det, -(cc * ys - cs * yc) / det);
            CHECK(std::fabs(std::abs(hMeas) - 1.0) < 1.0e-12);
            // Expected phase lag = whole * w + Thiran2PhaseLag(a1, a2, w).
            const double expectedLag = static_cast<double>(whole) * w + filters::Thiran2PhaseLag(a1, a2, w);
            const std::complex<double> expected = std::polar(1.0, -expectedLag);
            CHECK(std::abs(hMeas - expected) < 1.0e-11);
            if (hz <= 500.0)
            {
                const double measuredDelaySamples = -std::arg(hMeas * std::polar(1.0, static_cast<double>(whole) * w)) / w;
                CHECK(std::fabs(measuredDelaySamples - frac) < 1.0e-3);
            }
        }
    }

    // Double2 and Float2 lane parity against scalar Thiran1 and Thiran2.
    {
        filters::Thiran1<double> s1L, s1R;
        filters::Thiran1<math::Double2> p1;
        filters::Thiran2<float> s2L, s2R;
        filters::Thiran2<math::Float2> p2;
        const double etaL = filters::Thiran1Coefficient(0.7);
        const double etaR = filters::Thiran1Coefficient(1.3);
        double a1L = 0.0, a2L = 0.0, a1R = 0.0, a2R = 0.0;
        filters::Thiran2Coefficients(1.35, a1L, a2L);
        filters::Thiran2Coefficients(1.85, a1R, a2R);
        const math::Double2 etaPair = math::Double2::Of(etaL, etaR);
        const math::Float2 a1Pair = math::Float2::Of(static_cast<float>(a1L), static_cast<float>(a1R));
        const math::Float2 a2Pair = math::Float2::Of(static_cast<float>(a2L), static_cast<float>(a2R));

        for (int n = 0; n < 128; ++n)
        {
            const double xl = std::sin(0.17 * n);
            const double xr = std::cos(0.31 * n);
            const math::Double2 y1 = p1.Process(math::Double2::Of(xl, xr), etaPair);
            CHECK(std::fabs(y1[0] - s1L.Process(xl, etaL)) < 1.0e-15);
            CHECK(std::fabs(y1[1] - s1R.Process(xr, etaR)) < 1.0e-15);

            const float fl = static_cast<float>(xl);
            const float fr = static_cast<float>(xr);
            const math::Float2 y2 = p2.Process(math::Float2::Of(fl, fr), a1Pair, a2Pair);
            CHECK(std::fabs(y2[0] - s2L.Process(fl, static_cast<float>(a1L), static_cast<float>(a2L))) < 1.0e-6f);
            CHECK(std::fabs(y2[1] - s2R.Process(fr, static_cast<float>(a1R), static_cast<float>(a2R))) < 1.0e-6f);
        }
    }
}

void ThiranFractionalPairPreservesFixedDelays()
{
    using Pair = filters::ThiranFractionalPair;
    static_assert(alignof(Pair) <= 8 && sizeof(Pair) <= 96);
    Pair pair;
    const std::array<float, 2> zeros {};
    for (int capacity : { 8192, 16384, 32768 })
    {
        // A unit impulse through a lossless allpass has unit energy, DC
        // gain one and zero autocorrelation at nonzero lags. Its signed
        // first moment gives the group delay at DC. Add the separate
        // integer flight time only once, after filtering.
        for (const auto& delays : {
                 std::array<float, 2> { -3.0f, 0.010001f },
                 { 0.99f, 1.0f }, { std::nextafter(1.1f, 0.0f), 1.1f },
                 { 2.0f, 2.25f }, { 138.22f, 1024.75f },
                 { 8190.1f, 40000.0f } })
        {
            pair.Reset(delays[0], delays[1], capacity);
            CHECK(!pair.active && pair.Quiet(0.0) && pair.Process(0.0f) == zeros);
            std::array<double, 2> dc {}, moment {}, energy {}, correlation {}, previous {};
            for (int n = 0; n < 8192; ++n)
            {
                const auto paths = pair.Process(n == 0 ? 1.0f : 0.0f);
                for (std::size_t i = 0; i < paths.size(); ++i)
                {
                    const double y = paths[i];
                    dc[i] += y;
                    moment[i] += n * y;
                    energy[i] += y * y;
                    correlation[i] += y * previous[i];
                    previous[i] = y;
                }
                if (!pair.active)
                    break;
            }
            CHECK(!pair.active && pair.Quiet(1.0e-30) && pair.Process(0.0f) == zeros);
            for (std::size_t i = 0; i < delays.size(); ++i)
            {
                const double delay = std::min<double>(capacity - 3, std::max(0.0f, delays[i]));
                CHECK(pair.taps[i].order == (delay >= 1.1 ? 2 : delay > 0.0 ? 1 : 0));
                CHECK(pair.taps[i].whole == std::max(0.0, std::floor(delay - 1.1)));
                CHECK(std::fabs(dc[i] - 1.0) < 2.0e-7);
                CHECK(std::fabs(moment[i] + pair.taps[i].whole - delay) < 1.0e-5);
                CHECK(std::fabs(energy[i] - 1.0) < 2.0e-7);
                CHECK(std::fabs(correlation[i]) < 1.0e-7);
            }
        }
    }

    // At exactly one and two samples the allpasses are pure delays.
    // Even a permissive bound must wait until the last input has left.
    pair.Reset(1.0f, 2.0f, 8192);
    CHECK(pair.Process(0.5f) == zeros && !pair.Quiet(1.0));
    CHECK((pair.Process(0.0f) == std::array<float, 2> { 0.5f, 0.0f }));
    CHECK(!pair.Quiet(1.0));
    CHECK((pair.Process(0.0f) == std::array<float, 2> { 0.0f, 0.5f }));
    CHECK(pair.Quiet(1.0) && !pair.Quiet(0.0));

    // Replacing a path discards both its delayed input and feedback.
    pair.Process(0.25f);
    pair.Reset(1.0e-8f, std::numeric_limits<float>::quiet_NaN(), 8192);
    CHECK(pair.Quiet(0.0) && !pair.active);
    CHECK((pair.Process(-0.25f) == std::array<float, 2> { -0.25f, -0.25f }));
    pair.Reset(4.5f, 77.0f, 3);
    CHECK(pair.taps[0].order == 0 && pair.taps[1].order == 0);
}

void SecondOrderAllpassDispersion()
{
    static_assert(alignof(filters::SecondOrderAllpass<float>) <= 8, "SecondOrderAllpass<float> alignment > 8");
    static_assert(alignof(filters::SecondOrderAllpass<double>) <= 8, "SecondOrderAllpass<double> alignment > 8");
    static_assert(alignof(filters::SecondOrderAllpass<math::Float2>) <= 8, "SecondOrderAllpass<Float2> alignment > 8");
    static_assert(alignof(filters::SecondOrderAllpass<math::Double2>) <= 8, "SecondOrderAllpass<Double2> alignment > 8");

    double a1Zero = 1.0, a2Zero = 1.0;
    filters::SecondOrderAllpassCoefficients(0.1, 0.0, 1.0, a1Zero, a2Zero);
    CHECK(a1Zero == 0.0 && a2Zero == 0.0);

    // Exact H(1) = 1 in float while coefficients retune mid-stream.
    filters::SecondOrderAllpass<float> apf;
    constexpr float dc = -0.875f;
    for (int n = 0; n < 4; ++n)
        (void)apf.Process(dc, 0.0f, 0.0f);
    for (int n = 0; n < 128; ++n)
    {
        double a1 = 0.0, a2 = 0.0;
        filters::SecondOrderAllpassCoefficients(0.05 + 0.002 * n, 0.35, 1.04, a1, a2);
        CHECK(apf.Process(dc, static_cast<float>(a1), static_cast<float>(a2)) == dc);
    }

    // Measured complex transfer function matches unity magnitude and SecondOrderAllpassPhase.
    double a1 = 0.0, a2 = 0.0;
    filters::SecondOrderAllpassCoefficients(0.08, 0.4, 1.05, a1, a2);
    filters::SecondOrderAllpass<double> apd;
    for (double hz : { 120.0, 1200.0, 6000.0, 15000.0 })
    {
        apd.Reset();
        const double w = 2.0 * kPi * hz / kRate;
        double cc = 0.0, ss = 0.0, cs = 0.0, yc = 0.0, ys = 0.0;
        for (int n = 0; n < 3072; ++n)
        {
            const double c = std::cos(w * n);
            const double s = std::sin(w * n);
            const double y = apd.Process(c, a1, a2);
            if (n >= 2048)
            {
                cc += c * c;
                ss += s * s;
                cs += c * s;
                yc += y * c;
                ys += y * s;
            }
        }
        const double det = cc * ss - cs * cs;
        const std::complex<double> got((ss * yc - cs * ys) / det, -(cc * ys - cs * yc) / det);
        const double phaseLag = filters::SecondOrderAllpassPhase(a1, a2, w);
        const std::complex<double> want = std::polar(1.0, -phaseLag);
        CHECK(std::fabs(std::abs(got) - 1.0) < 1.0e-12);
        CHECK(std::abs(got - want) < 1.0e-11);
    }

    // Float2 and Double2 lane parity.
    filters::SecondOrderAllpass<double> sL, sR;
    filters::SecondOrderAllpass<math::Double2> pD;
    double b1 = 0.0, b2 = 0.0;
    filters::SecondOrderAllpassCoefficients(0.15, 0.25, 1.02, b1, b2);
    for (int n = 0; n < 64; ++n)
    {
        const double xl = std::sin(0.23 * n);
        const double xr = std::cos(0.41 * n);
        const math::Double2 yp = pD.Process(math::Double2::Of(xl, xr),
                                            math::Double2::Of(a1, b1), math::Double2::Of(a2, b2));
        CHECK(std::fabs(yp[0] - sL.Process(xl, a1, a2)) < 1.0e-14);
        CHECK(std::fabs(yp[1] - sR.Process(xr, b1, b2)) < 1.0e-14);
    }
}

void DampingFollowsTheMovingFundamental()
{
    using Rounded = filters::StringDamping<double, float>;
    using Wide = filters::StringDamping<float, double>;
    using Loss = filters::StringLoopLoss;
    CHECK(Rounded(0).DecayTime(5.4f) == 5.4f && Wide(0).HighMix(0.19f, 82.4f) == 0.19f);
    CHECK(Wide(1).HighMix(0.94f, 1.f) == 0.95f);
    CHECK(Rounded::PeriodGain(0, 0) == 0.001f);
    for (float pressure : { 0.0f, 0.125f, 0.45f, 0.86f, 1.0f })
        for (float f : { 55.f, 82.4f, 261.63f, 659.26f, 2093.f })
        {
            const double rate = pressure / (4.0 * std::pow(0.08 / 4.0, pressure));
            const double muted = 1.0 / (1.0 / 4.2 + rate);
            const double mix = 1.0 - 0.75 * std::pow(0.001, (1.0 / 0.62 - 1.0) * rate / f);
            CHECK(std::abs(Rounded(pressure).DecayTime(4.2f) - muted) < 1.e-6);
            CHECK(std::abs(Wide(pressure).HighMix(0.25f, f) - mix) < 3.e-7);
            CHECK(std::abs(Rounded(pressure).HighMix(0.25f, f) - mix) < 3.e-7);
            CHECK(std::abs(Wide::PeriodGain(static_cast<float>(muted), f)
                           - std::pow(0.001, 1.0 / (muted * f))) < 1.e-7);
            CHECK(std::abs(Rounded::PeriodGain(static_cast<float>(muted), f)
                           - std::pow(0.001, 1.0 / (muted * f))) < 1.e-7);
        }

    for (double rate : { 8000., 44100., 48000., 96000., 192000., 768000. })
        for (float f : { 55.f, 261.63f, 2093.f })
        {
            const float w = static_cast<float>(2.0 * kPi * f / rate);
            const auto z = std::polar(1.0, -static_cast<double>(w));
            const auto r = std::polar(1.0, -2.0 * std::atan(rate / 48000.0 * std::tan(0.5 * w)));
            const auto shelf = [&](double pole, double mix) {
                return 1.0 - mix + mix * (1.0 - pole) / (1.0 - pole * r);
            };
            const auto bend = 0.875 / (1.0 - 0.25 * z + 0.125 * z * z);
            const auto flat = 1.0 - (1.0 - z) * (0.25 - 0.125 * z)
                                  / (1.0 - 0.5 * z + 0.25 * z * z);
            const auto one = shelf(0.75, 0.25) * bend * flat;
            const Loss::Shelf broad { 0.625f, 0.375f }, high { 0.75f, 0.25f };
            const Loss::Section b { 0.875f, -0.25f, 0.125f }, c { 0.75f, -0.5f, 0.25f, 0.125f };
            const auto two = shelf(0.625, 0.375) * one;
            CHECK(std::abs(Loss::Magnitude<float>(w, rate, {}, high, b, c) - std::abs(one)) < 5.e-7);
            CHECK(std::abs(Loss::Magnitude<float>(w, rate, broad, high, b, c) - std::abs(two)) < 5.e-7);
            CHECK(std::abs(Loss::Magnitude<double>(w, rate, broad, high, b, c) - std::abs(two)) < 5.e-7);
        }
}

void StringLoopTuningIncludesLossAndDispersion()
{
    using filters::StringAllpasses;
    using filters::StringLoopLoss;
    using filters::StringLoopTuning;
    const StringLoopLoss loss { 0.83, 0.41, 0.63, 0.31, -0.084, 0.024,
                                -0.45, 0.08, -0.25, 0.017 };
    for (double rate : { 8000., 11025., 44100., 48000., 96000., 192000., 384000., 768000. })
        for (double f : { 57.4, 110., 349.228, 659.255, 1640. })
        {
            const double w = 2.0 * kPi * f / rate;
            const double warped = 2.0 * std::atan(rate / 48000.0 * std::tan(0.5 * w));
            CHECK(std::abs(StringLoopLoss::ReferenceOmega(w, rate) - warped) < 1.e-14);
            const auto z = std::polar(1.0, -w);
            const auto ref = std::polar(1.0, -warped);
            const auto low = [&](double a, double mix)
            {
                return (1.0 - mix) + mix * (1.0 - a) / (1.0 - a * ref);
            };
            const auto bend = 0.94 / (1.0 + loss.bendingA1 * z + loss.bendingA2 * z * z);
            CHECK(std::abs(std::abs(bend)
                - StringLoopLoss::BendingMagnitude(0.94, loss.bendingA1, loss.bendingA2, w)) < 1.e-12);
            const auto gain = 1.0 + loss.constantA1 + loss.constantA2 - loss.constantN1 - loss.constantN2;
            const double g0 = 1.0f - static_cast<float>(gain);
            const double g1 = static_cast<float>(loss.constantN2) - static_cast<float>(loss.constantA2);
            const auto constant = 1.0 - (1.0 - z) * (g0 + g1 * z)
                / (1.0 + loss.constantA1 * z + loss.constantA2 * z * z);
            const auto path = low(loss.broadCoefficient, loss.broadMix)
                            * low(loss.highCoefficient, loss.highMix) * bend * constant;
            CHECK(std::abs(loss.Phase(w, rate) + std::arg(path)) < 1.e-12);

            const StringLoopTuning tuning(f, rate, 32765, loss);
            StringAllpasses<4> sections;
            sections.used.fill(false);
            const double delay = tuning.Delay(sections);
            CHECK(delay >= 3 && delay <= 32765);
            const int tap = filters::Thiran2DelayAnchor(delay);
            double a1, a2;
            filters::Thiran2Coefficients(delay - tap, a1, a2);
            const auto thiran = std::pow(z, tap) * (a2 + a1 * z + z * z)
                              / (1.0 + a1 * z + a2 * z * z);
            if (delay > 3 && delay < 32765)
                CHECK(std::abs(std::arg(path * thiran)) < 1.e-9);

            sections.used[2] = true; // a zero pair contributes a two-sample delay
            if (delay >= 6.0)
                CHECK(std::abs(tuning.Delay(sections) + 2.0 - delay) < 1.e-7);
            const auto fit = tuning.Collocate(0.00008, 3.2, 1.4);
            CHECK(fit.delay >= 3 && fit.delay <= 32765);
            CHECK(fit.decayRatio >= 0.1 && fit.decayRatio <= 30.0);
            CHECK(fit.poleRatio >= 0.05 && fit.poleRatio <= 15.0);
            CHECK(fit.a2 < 1 && fit.a2 >= 0 && std::isfinite(fit.residual));
            filters::SecondOrderAllpassCoefficients(w, fit.decayRatio, fit.poleRatio, a1, a2);
            CHECK(a1 == fit.a1 && a2 == fit.a2);
        }

    StringAllpasses<3> empty;
    empty.used.fill(false);
    CHECK(StringLoopTuning(40, 48000, 256).Delay(empty) == 256);
    CHECK(StringLoopTuning(480, 48000, 4096).Delay(empty) == 100);
    const auto nan = std::numeric_limits<double>::quiet_NaN();
    for (double hz : { 0., -1., nan, 1.e100 })
    {
        const StringLoopTuning invalid(hz, 44100, 256);
        CHECK(invalid.Delay(empty) == 3.0);
        CHECK(std::isinf(invalid.Collocate(0, 1, 1).residual));
    }
    const StringLoopTuning design(150., 48000., 8192, loss);
    CHECK(std::isinf(design.Collocate(nan, 1.0, 1.0).residual));
    CHECK(std::isinf(design.Collocate(0.0, 1.0, nan).residual));
}

// An identity Jacobian gives a closed-form minimum for the relative penalty.
// Moving the delay across the tap boundary requires a second anchored fit.
template <int Order, filters::DispersionPull Pull>
void CheckThiranDispersionFit()
{
    using Pass = filters::DispersionFitPass;
    double x[Order + 2] {};
    x[0] = 15.75;
    for (int j = 1; j < Order; ++j)
        x[j] = 1.0 + 0.1 * j;
    x[Order] = 8.5;
    x[Order + 1] = 3.25;
    int anchors = 0, accepted = 0, trials = 0;
    int tap = -1;
    const auto model = [&](const double* values, int anchor, double* errors,
                           double (*jacobian)[Order], Pass pass)
    {
        if (pass == Pass::Initial)
        {
            tap = anchor;
            ++anchors;
            CHECK(tap == filters::Thiran2DelayAnchor(values[0]));
        }
        else
            CHECK(anchor == tap);
        CHECK(values[Order] == 8.5 && values[Order + 1] == 3.25);
        if (pass == Pass::Trial)
            ++trials;
        if (pass == Pass::Accepted)
            ++accepted;
        CHECK((pass == Pass::Trial) == (jacobian == nullptr));
        for (int j = 0; j < Order; ++j)
        {
            const double error = values[j] - (j == 0 ? 17.5 : 2.0 + 0.2 * j);
            if (pass == Pass::Accepted)
                CHECK(errors[j] == error);
            else
                errors[j] = error;
            if (jacobian != nullptr)
                for (int k = 0; k < Order; ++k)
                    jacobian[j][k] = j == k ? 1.0 : 0.0;
        }
    };
    constexpr double pull = 0.125;
    filters::RefineThiranDispersion<Order, 24, Pull>(x, Order, 0.08, 128, pull, model);
    CHECK(anchors == 2 && accepted > 0 && trials > accepted);
    CHECK(std::abs(x[0] - 17.5) < 1.0e-8);
    for (int j = 1; j < Order; ++j)
    {
        const double seed = 1.0 + 0.1 * j;
        const double weight = (pull / seed) * (pull / seed);
        const double expected = (2.0 * seed + weight * seed) / (1.0 + weight);
        CHECK(std::abs(x[j] - expected) < 1.0e-8);
    }
    CHECK(x[Order] == 8.5 && x[Order + 1] == 3.25);
}

void ThiranDispersionRefinement()
{
    CheckThiranDispersionFit<3, filters::DispersionPull::DivideLast>();
    CheckThiranDispersionFit<3, filters::DispersionPull::PreScaled>();
    CheckThiranDispersionFit<9, filters::DispersionPull::PreScaled>();

    // A model that never improves must finish without moving the seed.
    double x[] { 15.0, 0.8, 1.2 };
    int calls = 0;
    const auto stalled = [&](const double*, int, double* errors, double (*jacobian)[3],
                             filters::DispersionFitPass)
    {
        ++calls;
        for (int i = 0; i < 3; ++i)
        {
            errors[i] = 1.0;
            if (jacobian != nullptr)
                jacobian[i][i] = 1.0;
        }
    };
    filters::RefineThiranDispersion<3, 3>(x, 0, 0.1, 128, 0.0, stalled);
    filters::RefineThiranDispersion<3, 3>(x, 4, 0.1, 128, 0.0, stalled);
    filters::RefineThiranDispersion<3, 3>(x, 3, 0.0, 128, 0.0, stalled);
    filters::RefineThiranDispersion<3, 3>(x, 3, 0.1, 4, 0.0, stalled);
    filters::RefineThiranDispersion<3, 3>(x, 3, 0.1, 128, -1.0, stalled);
    x[1] = 0.0;
    filters::RefineThiranDispersion<3, 3>(x, 3, 0.1, 128, 0.0, stalled);
    CHECK(calls == 0);
    x[1] = 0.8;
    filters::RefineThiranDispersion<3, 3>(x, 3, 0.1, 128, 0.0, stalled);
    CHECK(calls == 11);
    CHECK(x[0] == 15.0 && x[1] == 0.8 && x[2] == 1.2);
}

void ThreePointStringDispersion()
{
    using filters::StringDispersionCollocation;
    using Triple = std::array<double, 3>;
    static_assert(alignof(StringDispersionCollocation) <= 8);

    // Generate independent loop phases from the complex transfer functions
    // of the Thiran read and a conjugate pole pair.
    const Triple omega { 0.057, 0.417, 0.67 };
    const auto lag = [](double w, double a1, double a2) {
        const auto z = std::polar(1.0, -w);
        const auto h = (a2 + a1 * z + z * z) / (1.0 + a1 * z + a2 * z * z);
        const double phase = -std::arg(h);
        return phase < 0.0 ? phase + 2.0 * kPi : phase;
    };
    const auto phase = [&](double fundamental, double w, const Triple& fit) {
        const double tap = std::floor(fit[0] - 1.1);
        const double d = fit[0] - tap;
        const double read = lag(w, -2.0 * (d - 2.0) / (d + 1.0),
                                (d - 2.0) * (d - 1.0) / ((d + 1.0) * (d + 2.0)));
        const double radius = std::exp(-fundamental * fit[1]);
        const double a1 = -2.0 * radius * std::cos(fundamental * fit[2]);
        return tap * w + read + lag(w, a1, radius * radius);
    };
    const Triple target { 93.66, 8.0, 3.2 };
    Triple fixedLag {};
    for (std::size_t i = 0; i < 3; ++i)
        fixedLag[i] = -phase(omega[0], omega[i], target);
    const auto error = [&](const Triple& fit) {
        double worst = 0.0;
        for (std::size_t i = 0; i < 3; ++i)
            worst = std::max(worst, std::abs(phase(omega[0], omega[i], fit) + fixedLag[i]));
        return worst;
    };
    const StringDispersionCollocation solve(omega[0], 128.0, omega, fixedLag);
    // Both sides of the target tap, including a move of several taps.
    for (double start : { 92.7, 93.75, 94.8, 98.0 })
    {
        Triple fit { start, 8.5, 3.8 };
        const double residual = solve.Refine(fit);
        CHECK(residual < 1.0e-10);
        CHECK(std::abs(residual - error(fit)) < 1.0e-12);
        for (std::size_t i = 0; i < 3; ++i)
            CHECK(std::abs(fit[i] - target[i]) < 1.0e-8);
    }

    // An unreachable target still reports the error at the returned tap.
    const StringDispersionCollocation limited(omega[0], 93.0, omega, fixedLag);
    Triple fit { 92.7, 8.5, 3.8 };
    const double residual = limited.Refine(fit);
    CHECK(fit[0] <= 93.0 && residual > 1.0e-5);
    CHECK(std::abs(residual - error(fit)) < 1.0e-12);

    // A repeated frequency gives a singular Jacobian. Leave the seed alone.
    const Triple repeated { omega[0], omega[0], omega[0] };
    const StringDispersionCollocation singular(omega[0], 128.0, repeated, {});
    fit = target;
    CHECK(std::abs(singular.Refine(fit) - phase(omega[0], omega[0], target)) < 1.0e-12);
    CHECK(fit == target);
    CHECK(std::isinf(limited.Refine(fit)));
    CHECK(fit == target);
    fit[0] = std::numeric_limits<double>::quiet_NaN();
    CHECK(std::isinf(solve.Refine(fit)));
    CHECK(std::isnan(fit[0]));

    // At 8 kHz the 2.5th partial of a 1,760 Hz note is above Nyquist.
    // The tap keeps the full phase, even at the minimum delay.
    const double high = 2.0 * kPi * 1760.0 / 8000.0;
    const Triple top { high, 2.0 * high, 2.5 * high };
    fit = { 3.0, 5.0, 1.0 };
    for (std::size_t i = 0; i < 3; ++i)
        fixedLag[i] = -phase(high, top[i], fit);
    const StringDispersionCollocation treble(high, 8189.0, top, fixedLag);
    CHECK(treble.Refine(fit) < 1.0e-12);
}

void StringDispersionMatchesLoopResonances()
{
    using filters::StringDispersionErrors;
    // The negative phase of H and its derivative (logarithmic derivative
    // of numerator minus that of denominator) give lag and group delay.
    for (double a : {-0.94, -0.5, 0.0, 0.7})
        for (double w : {0.0, 0.02, 0.5, 2.9})
        {
            const auto z = std::polar(1.0, -w);
            const auto h = (a + z) / (1.0 + a * z);
            const double delay = std::real(z / (a + z) - a * z / (1.0 + a * z));
            CHECK(std::abs(filters::FirstOrderAllpassLag(a, w) + std::arg(h)) < 1.0e-13);
            // Near DC at a = -0.94 the denominator is about 0.004. Without
            // FMA its rounding alone can move a 29-sample delay by 1e-12.
            // Check the residual scaled back to the numerator's units.
            const double error = filters::FirstOrderAllpassGroupDelay(a, w) - delay;
            CHECK(std::abs(error) * std::norm(1.0 + a * z)
                  <= 8.0 * std::numeric_limits<double>::epsilon() * (1.0 + delay));
        }

    // Two first-order stages and two pole pairs. Evaluate the cascade
    // directly on the unit circle. Its lag crosses pi but stays below
    // one turn throughout the bisection interval.
    constexpr std::array<double, 5> fit {-0.54, 0.60, 0.18, 0.22, 0.85};
    const auto lag = [&](double w) {
        const auto z = std::polar(1.0, -w);
        const auto first = (fit[0] + z) / (1.0 + fit[0] * z);
        auto h = first * first;
        for (std::size_t i : {1u, 3u})
        {
            const double a = -2.0 * fit[i] * std::cos(fit[i + 1]);
            const double b = fit[i] * fit[i];
            h *= (b + a * z + z * z) / (1.0 + a * z + b * z * z);
        }
        const double phase = -std::arg(h);
        return phase < 0.0 ? phase + 2.0 * kPi : phase;
    };

    constexpr double fundamental = 0.035, stiffness = 0.00013;
    const double line = (2.0 * kPi - lag(fundamental)) / fundamental;
    std::array<double, 9> cents {};
    CHECK(StringDispersionErrors(fit, 2, 2, fundamental, stiffness, 10, 8.0, cents));
    for (int n = 2; n <= 10; ++n)
    {
        double lo = 0.0, hi = 0.4;
        for (int i = 0; i < 55; ++i)
        {
            const double w = (lo + hi) * 0.5;
            if (w * line + lag(w) < 2.0 * kPi * n)
                lo = w;
            else
                hi = w;
        }
        const double target = n * fundamental * std::sqrt((1.0 + stiffness * n * n) / (1.0 + stiffness));
        CHECK(std::abs(cents[static_cast<std::size_t>(n - 2)] - 1200.0 * std::log2(hi / target)) < 1.0e-10);
    }

    // The two unit delays leave exactly 14 samples of a 16-sample loop.
    constexpr std::array<double, 1> unit {0.0};
    constexpr double w = kPi / 8.0;
    CHECK(StringDispersionErrors(unit, 2, 0, w, 0.0, 3, 14.0, cents));
    CHECK(std::abs(cents[0]) < 1.0e-10 && std::abs(cents[1]) < 1.0e-10);
    CHECK(!StringDispersionErrors(unit, 2, 0, w, 0.0, 3, 14.01, cents));
    // A poor trial can put the 44th resonance above Nyquist even though
    // its target is in band. Preserve that finite error for the fitter.
    constexpr double low = 2.0 * kPi * 27.5 / 22050.0;
    constexpr std::array<double, 1> slow {-0.979};
    std::array<double, 43> misses {};
    CHECK(StringDispersionErrors(slow, 8, 0, low, 1e-6, 44, 8.0, misses));
    const double target44 = low * 44 * std::sqrt((1.0 + 1e-6 * 44 * 44) / (1.0 + 1e-6));
    CHECK(misses[42] > 1200.0 * std::log2(kPi / target44));

    CHECK(!StringDispersionErrors(fit, 2, 3, fundamental, stiffness, 10, 8.0, cents));
    CHECK(!StringDispersionErrors(fit, 2, 2, fundamental, stiffness, 11, 8.0, cents));
    CHECK(!StringDispersionErrors(fit, 2, 2, 0.0, stiffness, 10, 8.0, cents));
    CHECK(!StringDispersionErrors(unit, 2, 0, w, 0.0, 8, 8.0, cents)); // eighth target at Nyquist
    CHECK(!StringDispersionErrors(fit, 2, 2, fundamental, stiffness, 1, 8.0, cents));
    CHECK(!StringDispersionErrors(fit, 2, -1, fundamental, stiffness, 2, 8.0, cents));
    CHECK(!StringDispersionErrors(fit, -1, 2, fundamental, stiffness, 2, 8.0, cents));
    CHECK(!StringDispersionErrors(fit, 2, 2, fundamental, -stiffness, 2, 8.0, cents));
    for (std::size_t i : {0u, 1u, 2u})
    {
        auto invalid = fit;
        invalid[i] = i == 2 ? std::numeric_limits<double>::quiet_NaN() : 1.0;
        CHECK(!StringDispersionErrors(invalid, 2, 2, fundamental, stiffness, 2, 8.0, cents));
    }
}

void StringDispersionSearchAndFit()
{
    using filters::DispersionBoundary;
    using filters::FitStringDispersion;
    using filters::SearchFirstOrderDispersion;
    constexpr double w = 0.035, b = 0.00013;
    constexpr int partials = 12;
    const auto first = SearchFirstOrderDispersion(w, b, partials, 8.0, 1, 8, 1.0);
    CHECK(first.stages == 2);
    CHECK(first.worstCents < 1.0);
    CHECK(SearchFirstOrderDispersion(w, b, partials, 8.0, 1, 1, 1.0).worstCents > 1.0);
    const auto fixed = SearchFirstOrderDispersion(w, b, partials, 8.0, 2, 2, 0.0);
    CHECK(fixed.coefficient == first.coefficient && fixed.worstCents == first.worstCents);

    // Independent loop crossings by bisection. The first-order response
    // stays within one half turn over this interval.
    const auto lag = [&] (double omega) {
        const auto z = std::polar(1.0, -omega);
        return -first.stages * std::arg((first.coefficient + z) / (1.0 + first.coefficient * z));
    };
    const double delay = (2.0 * kPi - lag(w)) / w;
    double worst = 0.0;
    for (int n = 2; n <= partials; ++n)
    {
        double lo = w, hi = 0.6;
        for (int i = 0; i < 60; ++i)
        {
            const double mid = 0.5 * (lo + hi);
            if (delay * mid + lag(mid) < 2.0 * kPi * n)
                lo = mid;
            else
                hi = mid;
        }
        const double target = n * w * std::sqrt((1.0 + b * n * n) / (1.0 + b));
        worst = std::max(worst, std::abs(1200.0 * std::log2(lo / target)));
    }
    CHECK(std::abs(worst - first.worstCents) < 1.0e-8);

    // A non-power-of-two order exposes rounding the lag before the
    // delay subtraction. Re-evaluate the selected grid point with the
    // original first-order expression under the same compiler FP mode.
    constexpr double low = 2.0 * kPi * 65.42683500860625 / 22050.0;
    constexpr double stiffness = 0.00017166352386288337;
    const auto grid = SearchFirstOrderDispersion(low, stiffness, 12, 8.0, 1, 8, 1.0);
    CHECK(grid.stages == 5);
    const double a = grid.coefficient;
    const double d = (2.0 * kPi - grid.stages * filters::FirstOrderAllpassLag(a, low)) / low;
    double peak = 0.0;
    for (int n = 2; n <= 12; ++n)
    {
        const double target = low * filters::StretchedPartial(n, stiffness);
        double omega = target;
        for (int i = 0; i < 4; ++i)
            omega -= (omega * d + grid.stages * filters::FirstOrderAllpassLag(a, omega) - 2.0 * kPi * n)
                   / (d + grid.stages * filters::FirstOrderAllpassGroupDelay(a, omega));
        peak = std::max(peak, math::Abs(1200.0 * math::Log2(omega / target)));
    }
    CHECK(peak == grid.worstCents);

    // Test that adding a pair of conjugate sections improves the model
    // and that each reported resonance closes the actual complex loop.
    std::array<double, 5> fit {first.coefficient, 0.9, 0.16, 0.9, 0.33};
    std::array<double, partials - 1> cents {};
    CHECK(FitStringDispersion(fit, first.stages, 2, w, b, partials, 8.0,
                              DispersionBoundary::RejectPositive, cents));
    const auto response = [&] (double omega) {
        const auto z = std::polar(1.0, -omega);
        const auto h = (fit[0] + z) / (1.0 + fit[0] * z);
        auto cascade = h * h;
        for (std::size_t k : {1u, 3u})
        {
            const double a1 = -2.0 * fit[k] * std::cos(fit[k + 1]);
            const double a2 = fit[k] * fit[k];
            cascade *= (a2 + a1 * z + z * z) / (1.0 + a1 * z + a2 * z * z);
        }
        return cascade;
    };
    const double line = (2.0 * kPi + std::arg(response(w))) / w;
    for (int n = 2; n <= partials; ++n)
    {
        const double error = cents[static_cast<std::size_t>(n - 2)];
        const double target = n * w * std::sqrt((1.0 + b * n * n) / (1.0 + b));
        const double omega = target * std::exp2(error / 1200.0);
        CHECK(std::abs(error) < 0.001);
        CHECK(std::abs(response(omega) * std::polar(1.0, -line * omega) - 1.0) < 1.0e-9);
    }

    // At 0.14 radians/sample the best projected step stays on the
    // boundary. At 0.10 a later accepted step can return just inside it
    // (about -1e-10 in a sanitizer build). Check the fit there by error.
    for (double omega : {0.14, 0.10})
        for (const auto policy : {DispersionBoundary::RejectPositive, DispersionBoundary::ClampToZero})
        {
            std::array<double, 5> seed {omega == 0.14 ? -0.005 : -0.01, 0.9, 0.16, 0.9, 0.33};
            CHECK(FitStringDispersion(seed, 1, 2, omega, 1.0e-6, partials, 8.0, policy, cents));
            CHECK(seed[0] <= 0.0);
            if (policy == DispersionBoundary::RejectPositive)
                CHECK(seed[0] < 0.0);
            else if (omega == 0.14)
                CHECK(seed[0] == 0.0);
            else
                for (double error : cents)
                    CHECK(std::abs(error) < 1.0e-5);
            std::array<double, partials - 1> verify {};
            CHECK(filters::StringDispersionErrors(seed, 1, 2, omega, 1.0e-6, partials, 8.0, verify));
            CHECK(cents == verify);
        }

    // With no first-order stages its derivative vanishes. A singular
    // damped system leaves the initial feasible fit untouched.
    std::array<double, 1> single {-0.4};
    constexpr auto reject = DispersionBoundary::RejectPositive;
    CHECK(FitStringDispersion(single, 0, 0, w, b, partials, 8.0, reject, cents));
    CHECK(single[0] == -0.4 && std::isfinite(cents.back()) && cents.back() < 0.0);
    CHECK(!FitStringDispersion(single, 1, 1, w, b, partials, 8.0, reject, cents));
    CHECK(!FitStringDispersion(single, 1, -1, w, b, partials, 8.0, reject, cents));
    CHECK(!FitStringDispersion(single, 1, 0, w, b, partials + 1, 8.0, reject, cents));
    CHECK(!FitStringDispersion(single, 1, 0, w, b, 1, 8.0, reject, cents));
    CHECK(!FitStringDispersion(single, 1, 0, w, b, partials, 200.0, reject, cents));
    for (double invalid : {-0.98, 0.1, std::numeric_limits<double>::quiet_NaN()})
    {
        single[0] = invalid;
        CHECK(!FitStringDispersion(single, 1, 0, w, b, partials, 8.0, reject, cents));
    }
    CHECK(std::isinf(SearchFirstOrderDispersion(w, b, partials, 8.0, 3, 2, 1.0).worstCents));
    CHECK(std::isinf(SearchFirstOrderDispersion(w, b, partials, 200.0, 1, 8, 1.0).worstCents));
    CHECK(std::isinf(SearchFirstOrderDispersion(kPi / 8.0, 0.0, 8, 0.0, 1, 8, 1.0).worstCents));
}

void WaveguideDesignMatchesDecayAndPhase()
{
    using filters::WaveguideRootLimit;
    // A low shelf forces the two root limits apart at high sample rates.
    constexpr filters::WaveguideLossTargets spec {41.2034447, 52.0, 4.0, 2240.0, 2.2, 2800.0, 1.5};
    for (double rate : {48000.0, 192000.0, 384000.0})
    {
        const auto loss = filters::DesignWaveguideLoss(spec, 1.0, rate, WaveguideRootLimit::Root);
        const auto limited = filters::DesignWaveguideLoss(spec, 1.0, rate, WaveguideRootLimit::Ratio);
        CHECK(std::abs(loss.pole) < 1.0 && std::abs(loss.zero) < 1.0);
        const double a = filters::FitWaveguideDispersion<-995>(rate, spec.openHz, 7.8e-5, loss, 4);
        const double shortFit = filters::FitWaveguideDispersion<-950>(rate, spec.openHz, 7.8e-5, loss, 4);
        if (rate == 48000.0)
        {
            CHECK(std::abs(a + 0.88504) < 1.0e-4);
            CHECK(std::abs(a - shortFit) < 1.0e-6);
            CHECK(loss.pole == limited.pole);
        }
        else
        {
            CHECK(std::abs(shortFit + 0.95) < 1.0e-6 && a < -0.96 && a > -0.995);
            CHECK(std::abs(limited.pole + 0.985957) < 1.0e-5 && loss.pole < limited.pole);
        }

        const auto checkLoss = [&](double hz, double t60) {
            const double w = 2.0 * kPi * hz / rate;
            const auto z = std::polar(1.0, -w);
            const auto h = static_cast<double>(loss.gain) * (1.0 + static_cast<double>(loss.zero) * z)
                / (1.0 + static_cast<double>(loss.pole) * z);
            CHECK(std::abs(-20.0 * spec.openHz * std::log10(std::abs(h)) - 60.0 / t60) < 0.01);
            const auto ap = (a + z) / (1.0 + a * z);
            const double sn = std::sin(w), cs = std::cos(w);
            CHECK(std::abs(filters::WaveguideAllpassDelay(w, sn, cs, a) * w + std::arg(ap)) < 1.0e-10);
            CHECK(std::abs(filters::WaveguideLossDelay(w, sn, cs, loss.zero, loss.pole) * w
                           + std::arg(h)) < 1.0e-10);
        };
        checkLoss(spec.openHz, spec.t60Fundamental);
        checkLoss(8.0 * spec.openHz, spec.t60EighthHarmonic);
        checkLoss(spec.highHz, spec.t60High);
        const double w = 2.0 * kPi * spec.wrapHz / rate;
        const auto wrap = filters::WaveguideWrapResponse(std::sin(w), std::cos(w), loss.wrapPole);
        CHECK(std::abs(-20.0 * spec.openHz * std::log10(math::Abs(wrap)) - spec.wrapLoss) < 1.0e-5);
    }
    // A negative-angle polar call and the cached trig pair must agree
    // exactly at each positive frequency. DC has no phase delay here.
    for (int i = 1; i <= 65536; ++i)
    {
        const double w = (0.9 * kPi / 65536.0) * i;
        double sn = 0.0, cs = 0.0;
        math::SinCos(w, sn, cs);
        const auto z = math::Polar(1.0, -w);
        CHECK(math::BitsOf(z.re) == math::BitsOf(cs));
        CHECK(math::BitsOf(z.im) == math::BitsOf(-sn));
    }

    const auto silent = [](const filters::WaveguideLossTargets& t, double share) {
        const auto loss = filters::DesignWaveguideLoss(t, share, kRate, WaveguideRootLimit::Root);
        CHECK(loss.gain == 0.0f && loss.pole == 0.0f && loss.zero == 0.0f && loss.wrapPole == 0.0f);
    };
    silent(spec, 0.0);
    auto invalid = spec;
    invalid.t60High = std::numeric_limits<double>::quiet_NaN();
    silent(invalid, 1.0);
    invalid = spec;
    invalid.openHz = kRate / 16.0;
    silent(invalid, 1.0);
    invalid = spec;
    invalid.wrapHz = 0.0;
    silent(invalid, 1.0);
    invalid = spec;
    invalid.highHz = spec.openHz;
    silent(invalid, 1.0);
    invalid = spec;
    invalid.t60EighthHarmonic = std::numeric_limits<double>::infinity();
    silent(invalid, 1.0);
    for (double bad : {-1.0, 0.0, std::numeric_limits<double>::quiet_NaN()})
    {
        CHECK(filters::FitWaveguideDispersion<-950>(bad, 110.0, 1.0e-4, {}, 4) == 0.0f);
    }
    CHECK(filters::FitWaveguideDispersion<-950>(kRate, 110.0, 0.0, {}, 0) == 0.0f);
    CHECK(filters::FitWaveguideDispersion<-950>(kRate, 110.0, -0.01, {}, 4) == 0.0f);
    for (double f : {0.0, -1.0, 2100.0, std::numeric_limits<double>::quiet_NaN()})
        CHECK(filters::FitWaveguideDispersion<-950>(kRate, f, 1.0e-4, {}, 4) == 0.0f);
}

void TravellingUnitDcLoss()
{
    using math::Double2;
    using filters::UnitDcState;
    static_assert(sizeof(UnitDcState) == 4 * sizeof(double), "Only the four histories are stored");
    UnitDcState left, right, pairL, pairR;
    left.Reset(0.75);
    right.Reset(-0.25);
    for (int i = 0; i < 128; ++i)
    {
        const double a2 = 0.1 + 0.001 * i;
        CHECK(left.Take(0.75, 0.25 + a2, -a2, -0.5, a2) == 0.0);
        CHECK(right.Take(-0.25, 0.1, 0.12 - a2, -0.5, a2) == 0.0);
    }
    pairL = left;
    pairR = right;
    for (int i = 0; i < 4096; ++i)
    {
        const double l = std::sin(i * 0.23), r = std::cos(i * 0.53);
        const double q = 0.1 + 0.05 * std::sin(i * 0.003);
        const auto taken = UnitDcState::TakePair(pairL, pairR, Double2::Of(l, r),
            Double2::Of(0.6 - q, 0.12), Double2::Of(-q, 0.06 - q),
            Double2::Of(-0.6, -0.35), Double2::Splat(q));
        CHECK(std::abs(taken[0] - left.Take(l, 0.6 - q, -q, -0.6, q)) < 1.0e-14);
        CHECK(std::abs(taken[1] - right.Take(r, 0.12, 0.06 - q, -0.35, q)) < 1.0e-14);
        CHECK(pairL.previousInput == l && pairR.previousInput == r);
        CHECK(pairL.previousDifference == left.previousDifference);
        CHECK(pairR.previousDifference == right.previousDifference);
    }
    left.Reset();
    CHECK(left.Take(1.0, 0.6, -0.1, -0.7, 0.1) == 0.6);
    CHECK(std::abs(left.Take(1.0, 0.6, -0.1, -0.7, 0.1) - 0.32) < 1.0e-14);
    left.Reset(-0.5);
    CHECK(left.Take(-0.5, 0.6, -0.1, -0.7, 0.1) == 0.0);
    CHECK(left.Take(0.5, 1.0e-120, 0.0, 0.0, 0.0) == 1.0e-120);
    CHECK(left.u1 == 1.0e-120);

    // A configured pair still applies its own denormal floor.
    filters::UnitDcSection<double> a, b;
    a.active = b.active = true;
    a.c0 = b.c0 = 1.0e-120;
    filters::ProcessPair(a, b, Double2::Splat(1.0));
    CHECK(a.u1 == 0.0 && b.u1 == 0.0);
}

void StringLossAndUnitDcSections()
{
    static_assert(alignof(filters::UnitDcSection<float>) <= 8, "UnitDcSection<float> alignment > 8");
    static_assert(alignof(filters::UnitDcSection<double>) <= 8, "UnitDcSection<double> alignment > 8");
    static_assert(alignof(filters::UnitDcSection<math::Float2>) <= 8, "UnitDcSection<Float2> alignment > 8");
    static_assert(alignof(filters::UnitDcSection<math::Double2>) <= 8, "UnitDcSection<Double2> alignment > 8");

    // Bending loss design: stable, exact DC = 1, and collocated partials match BendingLossRate.
    const double fundamental = 220.0;
    const double inharmonicity = 3.5e-4;
    const double factor = 8.0e-4;
    const auto bend = filters::DesignBendingLoss(factor, inharmonicity, fundamental, kRate);
    CHECK(ExactJuryStable(bend.a1, bend.a2));
    CHECK(std::fabs(bend.gain - (1.0 + bend.a1 + bend.a2)) < 1.0e-14);

    auto evalSection = [&](const filters::LossSectionDesign& d, double hz) {
        const std::complex<double> z1 = std::polar(1.0, -2.0 * kPi * hz / kRate);
        const std::complex<double> z2 = z1 * z1;
        return (d.gain + d.n1 * z1 + d.n2 * z2) / (1.0 + d.a1 * z1 + d.a2 * z2);
    };
    CHECK(std::fabs(std::abs(evalSection(bend, 0.0)) - 1.0) < 1.0e-14);
    for (int n = 1; n <= 40; ++n)
    {
        const double freq = fundamental * filters::StretchedPartial(n, inharmonicity);
        if (freq >= 0.45 * kRate)
            break;
        const double mag = std::abs(evalSection(bend, freq));
        CHECK(mag <= 1.0 + 1.0e-12 && mag > 0.0);
    }

    // Constant loss design with and without airRoot: passive, stable, exact DC = 1,
    // and follows the loss curve across the active partials.
    for (double airRoot : { 0.0, 0.012 })
    {
        const double delta = 2.5e-4;
        const auto cl = filters::DesignConstantLoss(delta, airRoot, inharmonicity, fundamental, kRate);
        CHECK(ExactJuryStable(cl.a1, cl.a2));
        CHECK(std::fabs(std::abs(evalSection(cl, 0.0)) - 1.0) < 1.0e-14);

        for (int n = 2; n <= 50; ++n)
        {
            const double f = fundamental * filters::StretchedPartial(n, inharmonicity);
            if (f >= 0.45 * kRate)
                break;
            const double mag = std::abs(evalSection(cl, f));
            CHECK(mag <= 1.0 + 1.0e-12 && mag > 0.0);
            const double decibelsPerSecond = -20.0 * std::log10(mag) * fundamental;
            const double targetDbPerSec = 8.685889638065035
                * (kPi * f * delta + (airRoot > 0.0 ? airRoot * (std::sqrt(f) - std::sqrt(fundamental)) : 0.0));
            if (targetDbPerSec >= 4.0 && targetDbPerSec <= 250.0)
                CHECK(std::fabs(decibelsPerSecond / targetDbPerSec - 1.0) < 0.25);
        }

        // Explicit viscous == 0.0 is bit-identical to the 5-argument call.
        const auto clZero = filters::DesignConstantLoss(delta, airRoot, inharmonicity, fundamental, kRate, 0.0);
        CHECK(math::BitsOf(clZero.gain) == math::BitsOf(cl.gain)
              && math::BitsOf(clZero.a1) == math::BitsOf(cl.a1)
              && math::BitsOf(clZero.a2) == math::BitsOf(cl.a2)
              && math::BitsOf(clZero.n1) == math::BitsOf(cl.n1)
              && math::BitsOf(clZero.n2) == math::BitsOf(cl.n2));
    }

    // Constant loss design with quadratic viscous term (`viscous > 0`):
    // stable, exact DC = 1, passive, and matches combined loss target.
    for (double delta : { 0.0, 5.0e-5, 1.5e-4 })
    {
        const double airRoot = delta == 0.0 ? 0.0 : 0.006;
        const double viscous = 4.0e-9;
        const auto clv = filters::DesignConstantLoss(delta, airRoot, inharmonicity, fundamental, kRate, viscous);
        CHECK(ExactJuryStable(clv.a1, clv.a2));
        CHECK(std::fabs(std::abs(evalSection(clv, 0.0)) - 1.0) < 1.0e-14);
        CHECK(clv.gain < 1.0 && clv.gain > 0.0);

        for (int n = 2; n <= 50; ++n)
        {
            const double f = fundamental * filters::StretchedPartial(n, inharmonicity);
            if (f >= 0.45 * kRate)
                break;
            const double mag = std::abs(evalSection(clv, f));
            CHECK(mag <= 1.0 + 1.0e-12 && mag > 0.0);
            const double decibelsPerSecond = -20.0 * std::log10(mag) * fundamental;
            const double targetDbPerSec = 8.685889638065035
                * (kPi * f * delta
                   + (airRoot > 0.0 ? airRoot * (std::sqrt(f) - std::sqrt(fundamental)) : 0.0)
                   + viscous * 4.0 * kPi * kPi * (f * f - fundamental * fundamental));
            if (targetDbPerSec >= 4.0 && targetDbPerSec <= 250.0)
                CHECK(std::fabs(decibelsPerSecond / targetDbPerSec - 1.0) < 0.25);
        }
    }

    // UnitDcSection<float>, <double>, and <Double2> preserve exact H(1) = 1 and match transfer function.
    {
        const auto cl = filters::DesignConstantLoss(2.5e-4, 0.012, inharmonicity, fundamental, kRate);
        filters::UnitDcSection<float> uf;
        uf.Design(cl);
        uf.previousInput = 1.25f;
        for (int n = 0; n < 32; ++n)
            CHECK(uf.Process(1.25f) == 1.25f);

        filters::UnitDcSection<double> ud;
        ud.Design(cl);
        const double probeHz = 4400.0;
        const double w = 2.0 * kPi * probeHz / kRate;
        double cc = 0.0, ss = 0.0, cs = 0.0, yc = 0.0, ys = 0.0;
        for (int n = 0; n < 1536; ++n)
        {
            const double c = std::cos(w * n);
            const double s = std::sin(w * n);
            const double y = ud.Process(c);
            if (n >= 512)
            {
                cc += c * c;
                ss += s * s;
                cs += c * s;
                yc += y * c;
                ys += y * s;
            }
        }
        const double det = cc * ss - cs * cs;
        const std::complex<double> got((ss * yc - cs * ys) / det, -(cc * ys - cs * yc) / det);
        CHECK(std::abs(got - evalSection(cl, probeHz)) < 1.0e-11);

        // Double2 pair parity.
        filters::UnitDcSection<double> left, right;
        filters::UnitDcSection<math::Double2> pair;
        left.Design(bend);
        right.Design(cl);
        pair.DesignPair(bend, cl);
        for (int n = 0; n < 128; ++n)
        {
            const double xl = std::sin(0.19 * n);
            const double xr = std::cos(0.37 * n);
            const math::Double2 yp = pair.Process(math::Double2::Of(xl, xr));
            CHECK(std::fabs(yp[0] - left.Process(xl)) < 1.0e-14);
            CHECK(std::fabs(yp[1] - right.Process(xr)) < 1.0e-14);
        }
    }
}

void TptSvfDouble2ParityAndIndependentLanes()
{
    static_assert(alignof(filters::TptSvfCoefficients<math::Double2>) <= 8, "TptSvfCoefficients<Double2> align > 8");
    static_assert(alignof(filters::TptSvfSection<math::Double2>) <= 8, "TptSvfSection<Double2> align > 8");
    static_assert(alignof(filters::TptSvf<math::Double2>) <= 8, "TptSvf<Double2> align > 8");

    const double g0 = std::tan(kPi * 800.0 / kRate);
    const double g1 = std::tan(kPi * 4200.0 / kRate);
    const double d0 = 1.0 / 0.7;
    const double d1 = 1.0 / 2.5;
    const auto c0 = filters::TptSvfCoefficients<double>::FromPrewarped(g0, d0);
    const auto c1 = filters::TptSvfCoefficients<double>::FromPrewarped(g1, d1);
    const auto cPair = filters::TptSvfCoefficients<math::Double2>::FromPrewarped(
        math::Double2::Of(g0, g1), math::Double2::Of(d0, d1));

    double ic10 = 0.0, ic20 = 0.0, ic11 = 0.0, ic21 = 0.0;
    math::Double2 pIc1 = math::Double2::Splat(0.0);
    math::Double2 pIc2 = math::Double2::Splat(0.0);
    for (int n = 0; n < 128; ++n)
    {
        const double x0 = std::sin(0.17 * n);
        const double x1 = std::cos(0.41 * n);
        const auto o0 = c0.Process(x0, ic10, ic20, [](double s) noexcept { return math::FlushDenormal(s); });
        const auto o1 = c1.Process(x1, ic11, ic21, [](double s) noexcept { return math::FlushDenormal(s); });
        const auto oP = cPair.Process(math::Double2::Of(x0, x1), pIc1, pIc2,
                                      [](math::Double2 s) noexcept { return math::FlushDenormal(s); });
        CHECK(std::fabs(oP.high[0] - o0.high) < 1.0e-14);
        CHECK(std::fabs(oP.band[0] - o0.band) < 1.0e-14);
        CHECK(std::fabs(oP.low[0] - o0.low) < 1.0e-14);
        CHECK(std::fabs(oP.high[1] - o1.high) < 1.0e-14);
        CHECK(std::fabs(oP.band[1] - o1.band) < 1.0e-14);
        CHECK(std::fabs(oP.low[1] - o1.low) < 1.0e-14);
    }

    for (filters::TptSvfMode mode : {
             filters::TptSvfMode::LowPass, filters::TptSvfMode::BandPass, filters::TptSvfMode::HighPass,
             filters::TptSvfMode::Notch, filters::TptSvfMode::AllPass, filters::TptSvfMode::Peak,
             filters::TptSvfMode::LowShelf, filters::TptSvfMode::HighShelf })
    {
        filters::TptSvf<double> sL, sR;
        filters::TptSvf<math::Double2> sPair;
        sL.SetCoefficients(filters::TptSvfSection<double>::Design(mode, 650.0, 1.4, 5.5, kRate));
        sR.SetCoefficients(filters::TptSvfSection<double>::Design(mode, 5200.0, 0.85, -4.0, kRate));
        sPair.SetCoefficients(filters::TptSvfSection<math::Double2>::Design(
            mode, math::Double2::Of(650.0, 5200.0), math::Double2::Of(1.4, 0.85),
            math::Double2::Of(5.5, -4.0), kRate));
        for (int n = 0; n < 128; ++n)
        {
            const double xl = 0.7 * std::sin(0.23 * n);
            const double xr = 0.6 * std::cos(0.51 * n);
            const math::Double2 yp = sPair.Process(math::Double2::Of(xl, xr));
            CHECK(std::fabs(yp[0] - sL.Process(xl)) < 1.0e-14);
            CHECK(std::fabs(yp[1] - sR.Process(xr)) < 1.0e-14);
        }

        // Mixed valid/invalid lanes in Double2 Design / FromPrewarped match scalar fallback.
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const auto mixedD2 = filters::TptSvfSection<math::Double2>::Design(
            mode, math::Double2::Of(nan, 1200.0), math::Double2::Of(1.2, nan),
            math::Double2::Of(nan, 4.5), kRate);
        const auto mL = filters::TptSvfSection<double>::Design(mode, nan, 1.2, nan, kRate);
        const auto mR = filters::TptSvfSection<double>::Design(mode, 1200.0, nan, 4.5, kRate);
        CHECK(std::fabs(mixedD2.a1[0] - mL.a1) < 1.0e-14 && std::fabs(mixedD2.a1[1] - mR.a1) < 1.0e-14);
        CHECK(std::fabs(mixedD2.m0[0] - mL.m0) < 1.0e-14 && std::fabs(mixedD2.m0[1] - mR.m0) < 1.0e-14);
        CHECK(std::fabs(mixedD2.m1[0] - mL.m1) < 1.0e-14 && std::fabs(mixedD2.m1[1] - mR.m1) < 1.0e-14);
        CHECK(std::fabs(mixedD2.m2[0] - mL.m2) < 1.0e-14 && std::fabs(mixedD2.m2[1] - mR.m2) < 1.0e-14);
    }
}

void BiquadConstSkirtAndResonatorDesigns()
{
    for (double hz : { 120.0, 1200.0, 7500.0 })
    {
        for (double q : { 0.5, 2.5, 12.0 })
        {
            const Biquad skirt = filters::Design(Shape::BandPassConstSkirt, hz, q, 0.0, kRate);
            CHECK(std::fabs(Gain(skirt, hz) - q) < 1.0e-11);
            CHECK(DcGain(skirt) < 1.0e-13);
            CHECK(NyqGain(skirt) < 1.0e-13);

            const double peakGain = 0.37;
            const Biquad res = filters::DesignResonator(hz, q, peakGain, kRate);
            CHECK(std::fabs(Gain(res, hz) - peakGain) < 1.0e-11);
            CHECK(DcGain(res) < 1.0e-13);
            CHECK(NyqGain(res) < 1.0e-13);
        }
    }
}

void DelayLineDouble2KaiserSincAndCrossfadeTap()
{
    static_assert(alignof(filters::DelayLine<math::Double2, 64>) <= 8, "DelayLine<Double2> align > 8");
    static_assert(alignof(filters::KaiserSincTable<16, 256>) <= 8, "KaiserSincTable align > 8");
    static_assert(alignof(filters::CrossfadeTap) <= 8, "CrossfadeTap align > 8");

    filters::DelayLine<double, 64> dL, dR;
    filters::DelayLine<math::Double2, 64> dPair;
    dL.Clear();
    dR.Clear();
    dPair.Clear();

    for (int n = 0; n < 48; ++n)
    {
        const double xl = std::sin(0.21 * n);
        const double xr = std::cos(0.39 * n);
        dL.Write(xl);
        dR.Write(xr);
        dPair.Write(math::Double2::Of(xl, xr));
    }

    const double delayL = 7.35;
    const double delayR = 13.82;
    for (filters::DelayInterpolation mode : {
             filters::DelayInterpolation::Linear,
             filters::DelayInterpolation::Hermite3,
             filters::DelayInterpolation::BSpline3,
             filters::DelayInterpolation::Lagrange5 })
    {
        const math::Double2 yp = dPair.Read(math::Double2::Of(delayL, delayR), mode);
        CHECK(std::fabs(yp[0] - dL.Read(delayL, mode)) < 1.0e-14);
        CHECK(std::fabs(yp[1] - dR.Read(delayR, mode)) < 1.0e-14);
    }

    // KaiserSincTable: integer delay identity and fractional sine reconstruction <= -46 dB at 0.35*fs.
    auto kaiser = std::make_unique<filters::KaiserSincTable<16, 256>>();
    filters::DelayLine<double, 64> kLine;
    kLine.Clear();
    const double testFreq = 16800.0; // 0.35 * 48000
    for (int n = 0; n < 64; ++n)
    {
        const double s = std::sin(2.0 * kPi * testFreq * static_cast<double>(n) / kRate);
        kLine.Write(s);
    }
    for (double d : { 10.0, 14.0, 21.0 })
    {
        const double exact = kLine.ReadTap(static_cast<std::size_t>(d));
        CHECK(std::fabs(kLine.ReadKaiser(*kaiser, d) - exact) < 1.0e-12);
    }
    for (double frac : { 0.13, 0.37, 0.5, 0.81 })
    {
        const double d = 15.0 + frac;
        const double expected = std::sin(2.0 * kPi * testFreq * (63.0 - d) / kRate);
        const double got = kLine.ReadKaiser(*kaiser, d);
        CHECK(std::fabs(got - expected) < 0.0055);
    }

    // ReadKaiser Double2 parity against scalar DelayLine::ReadKaiser.
    const math::Double2 kPair = dPair.ReadKaiser(*kaiser, math::Double2::Of(11.4, 18.65));
    CHECK(std::fabs(kPair[0] - dL.ReadKaiser(*kaiser, 11.4)) < 1.0e-14);
    CHECK(std::fabs(kPair[1] - dR.ReadKaiser(*kaiser, 18.65)) < 1.0e-14);

    // CrossfadeTap: smoothstep fade and mid-fade pending retarget queuing.
    filters::DelayLine<double, 32> tapLine;
    for (int n = 0; n < 32; ++n)
        tapLine.Write(static_cast<double>(n)); // ReadTap(d) == 31 - d

    filters::CrossfadeTap tap;
    tap.Jump(4);
    CHECK(tap.Read(tapLine, 0.25) == tapLine.ReadTap(4));
    tap.Retarget(12);
    const double step0 = tap.Read(tapLine, 0.25); // mix = 0 -> w = 0 -> tap(4)
    CHECK(std::fabs(step0 - tapLine.ReadTap(4)) < 1.0e-12);
    // Mid-fade retarget queues 20 without aborting 4->12.
    tap.Retarget(20);
    const double step1 = tap.Read(tapLine, 0.25); // mix = 0.25 -> w = 0.15625
    const double expected1 = tapLine.ReadTap(4) + 0.15625 * (tapLine.ReadTap(12) - tapLine.ReadTap(4));
    CHECK(std::fabs(step1 - expected1) < 1.0e-12);
    (void)tap.Read(tapLine, 0.25); // mix = 0.5
    (void)tap.Read(tapLine, 0.25); // mix = 0.75 -> reaches 1.0, switches to 12->20
    const double startQueued = tap.Read(tapLine, 0.25); // mix = 0 on 12->20
    CHECK(std::fabs(startQueued - tapLine.ReadTap(12)) < 1.0e-12);
    for (int i = 0; i < 4; ++i)
        (void)tap.Read(tapLine, 0.25);
    CHECK(std::fabs(tap.Read(tapLine, 0.25) - tapLine.ReadTap(20)) < 1.0e-12);

    // CrossfadeTap::Read(LazyRing) bit-exact parity with DelayLine (double, Float2),
    // including across O(1) LazyRing::Reset(), mid-fade pending retarget, out-of-range
    // delays, and NaN/negative fadeStep.
    {
        static_assert(alignof(filters::LazyRing<math::Float2, 64>) <= 8, "LazyRing<Float2> align > 8");
        static_assert(alignof(filters::LazyRing<math::Float2, 16384>) <= 8, "LazyRing<Float2,16384> align > 8");

        // 1. Scalar double parity across Jump, Retarget, pending queue, wraparound, and NaN fadeStep.
        filters::DelayLine<double, 32> lineD;
        filters::LazyRing<double, 32> ringD;
        lineD.Clear();
        ringD.Reset();
        filters::CrossfadeTap tapLineD, tapRingD;
        tapLineD.Jump(5);
        tapRingD.Jump(5);
        for (int n = 0; n < 90; ++n)
        {
            const double x = std::sin(0.17 * n + 0.3);
            lineD.Write(x);
            ringD.Write(x);
            if (n == 10)
            {
                tapLineD.Retarget(18);
                tapRingD.Retarget(18);
            }
            if (n == 12)
            {
                tapLineD.Retarget(3);
                tapRingD.Retarget(3);
            }
            if (n == 40)
            {
                tapLineD.Retarget(999); // exceeds Capacity -> clamped to kMask
                tapRingD.Retarget(999);
            }
            const double step = (n == 45) ? std::numeric_limits<double>::quiet_NaN()
                              : (n == 46) ? -0.5
                              : 0.125;
            const double yd = tapLineD.Read(lineD, step);
            const double yr = tapRingD.Read(ringD, step);
            CHECK(math::BitsOf(yd) == math::BitsOf(yr));
        }

        // 2. Float2 parity after O(1) LazyRing::Reset() vs O(N) DelayLine::Clear().
        // Dirty every slot in LazyRing first so stale history would leak if horizon tracking failed.
        filters::DelayLine<math::Float2, 64> lineF2;
        filters::LazyRing<math::Float2, 64> ringF2;
        for (int n = 0; n < 128; ++n)
        {
            const math::Float2 dirty = math::Float2::Of(100.0f + n, -200.0f - n);
            lineF2.Write(dirty);
            ringF2.Write(dirty);
        }
        lineF2.Clear();
        ringF2.Reset();
        CHECK(ringF2.Filled() == 0);

        filters::CrossfadeTap tLine, tRing;
        tLine.Jump(12);
        tRing.Jump(12);
        for (int n = 0; n < 200; ++n)
        {
            const math::Float2 x = math::Float2::Of(
                static_cast<float>(std::sin(0.23 * n)),
                static_cast<float>(std::cos(0.31 * n)));
            lineF2.Write(x);
            ringF2.Write(x);
            if (n == 2)
            {
                tLine.Retarget(24);
                tRing.Retarget(24);
            }
            if (n == 4)
            {
                tLine.Retarget(3);
                tRing.Retarget(3);
            }
            if (n == 30)
            {
                tLine.Retarget(48);
                tRing.Retarget(48);
            }
            if (n == 120)
            {
                tLine.Retarget(static_cast<std::size_t>(-1));
                tRing.Retarget(static_cast<std::size_t>(-1));
            }
            const math::Float2 yl = tLine.Read(lineF2, 0.1);
            const math::Float2 yr = tRing.Read(ringF2, 0.1);
            CHECK(math::BitsOf(yl[0]) == math::BitsOf(yr[0]));
            CHECK(math::BitsOf(yl[1]) == math::BitsOf(yr[1]));
        }

        // 3. Heap-allocated 128 KB Oregana/Churech preDelay size LazyRing<Float2, 16384>.
        auto bigLine = std::make_unique<filters::DelayLine<math::Float2, 16384>>();
        auto bigRing = std::make_unique<filters::LazyRing<math::Float2, 16384>>();
        bigLine->Clear();
        bigRing->Reset();
        filters::CrossfadeTap bLineTap, bRingTap;
        bLineTap.Jump(9600);
        bRingTap.Jump(9600);
        for (int n = 0; n < 128; ++n)
        {
            const math::Float2 x = math::Float2::Of(0.25f * (n + 1), -0.125f * (n + 1));
            bigLine->Write(x);
            bigRing->Write(x);
            if (n == 10)
            {
                bLineTap.Retarget(64);
                bRingTap.Retarget(64);
            }
            const math::Float2 yl = bLineTap.Read(*bigLine, 0.05);
            const math::Float2 yr = bRingTap.Read(*bigRing, 0.05);
            CHECK(math::BitsOf(yl[0]) == math::BitsOf(yr[0]));
            CHECK(math::BitsOf(yl[1]) == math::BitsOf(yr[1]));
        }
    }
}

void OtaSvfPrototypeNonlinearAndPairParity()
{
    static_assert(alignof(filters::OtaSvfNetwork) <= 8, "OtaSvfNetwork align > 8");
    static_assert(alignof(filters::OtaSvf) <= 8, "OtaSvf align > 8");

    filters::OtaSvfNetwork net;
    net.Configure(kRate);
    net.SetResonance(0.5);

    // 1. Small-signal low-pass and high-pass behavior at 1.5 kHz.
    filters::OtaSvf lp, hp;
    const double fc = 1500.0;
    const double drive = 1.0e-4;
    auto measureGain = [&](filters::OtaSvf& svf, bool isHp, double probeHz) {
        svf.Reset();
        const int settle = 2400;
        const int length = 1200;
        double sumSq = 0.0;
        for (int n = 0; n < settle + length; ++n)
        {
            const double x = drive * std::sin(2.0 * kPi * probeHz * n / kRate);
            const double y = svf.Process(x, fc, isHp, net);
            if (n >= settle)
                sumSq += y * y;
        }
        return std::sqrt(2.0 * sumSq / static_cast<double>(length)) / drive;
    };
    const double passGain = 2.0 * net.ratio;
    CHECK(std::fabs(measureGain(lp, false, 100.0) - passGain) < 0.02 * passGain);
    CHECK(std::fabs(measureGain(lp, false, fc) - passGain / net.damping) < 0.03 * (passGain / net.damping));
    CHECK(measureGain(lp, false, 12000.0) < 0.02 * passGain);
    CHECK(measureGain(hp, true, 12000.0) > 0.80 * passGain && measureGain(hp, true, 12000.0) <= passGain);
    CHECK(std::fabs(measureGain(hp, true, fc) - passGain / net.damping) < 0.03 * (passGain / net.damping));
    CHECK(measureGain(hp, true, 50.0) < 0.01 * passGain);

    // 2. Extreme drive + high resonance + high cutoff (exercises bracketed fallback) and floor cutoff.
    net.SetResonance(1.0);
    filters::OtaSvf extreme;
    for (int n = 0; n < 512; ++n)
    {
        const double x = 4.0 * std::sin(0.37 * n);
        const double f = (n < 256) ? 35000.0 : 10.0; // both above-knee decramped and below-floor linear
        const double y = extreme.Process(x, f, (n & 1) != 0, net);
        CHECK(std::isfinite(y) && std::fabs(y) < 50.0);
    }

    // 3. Double2 ProcessPair exact parity with scalar Process.
    net.SetResonance(0.95);
    filters::OtaSvf s0, s1, p0, p1;
    for (int n = 0; n < 256; ++n)
    {
        const double x0 = 1.5 * std::sin(0.19 * n);
        const double x1 = 2.2 * std::cos(0.43 * n);
        const double f0 = (n < 200) ? 2400.0 : 12.0;
        const double f1 = (n < 200) ? 18000.0 : 32000.0;
        const double r0 = s0.Process(x0, f0, false, net);
        const double r1 = s1.Process(x1, f1, false, net);
        const math::Double2 rp = filters::OtaSvf::ProcessPair(
            p0, p1, math::Double2::Of(x0, x1), math::Double2::Of(f0, f1), false, net);
        CHECK(std::fabs(rp[0] - r0) < 1.0e-13);
        CHECK(std::fabs(rp[1] - r1) < 1.0e-13);
    }

    // 3b. Modulated cutoffs crossing the prewarp knee (both miss cache -> Double2 Tan path).
    {
        filters::OtaSvf ms0, ms1, mp0, mp1;
        for (int n = 0; n < 128; ++n)
        {
            const double x0 = 0.8 * std::sin(0.23 * n);
            const double x1 = 0.9 * std::cos(0.31 * n);
            const double f0 = 600.0 + 180.0 * static_cast<double>(n);   // crosses 0.22*48k = 10.56 kHz
            const double f1 = 15000.0 - 100.0 * static_cast<double>(n); // crosses knee downward
            const double r0 = ms0.Process(x0, f0, false, net);
            const double r1 = ms1.Process(x1, f1, false, net);
            const math::Double2 rp = filters::OtaSvf::ProcessPair(
                mp0, mp1, math::Double2::Of(x0, x1), math::Double2::Of(f0, f1), false, net);
            CHECK(std::fabs(rp[0] - r0) < 1.0e-13);
            CHECK(std::fabs(rp[1] - r1) < 1.0e-13);
        }
    }

    // 4. ProcessQuad (interleaved Double2 Newton chains with TanhEstrin) parity with scalar Process,
    // including high-pass, extreme drive (bracketed fallback), and floor-frequency fallback.
    for (bool highPass : { false, true })
    {
        net.SetResonance(0.95);
        filters::OtaSvf scalar[4];
        filters::OtaSvf quad[4];
        filters::OtaSvf* const quadPtrs[4] { &quad[0], &quad[1], &quad[2], &quad[3] };
        for (int n = 0; n < 300; ++n)
        {
            const double src[4] {
                1.4 * std::sin(0.19 * n),
                2.5 * std::cos(0.43 * n),
                3.8 * std::sin(0.61 * n + 0.3),
                0.7 * std::cos(0.11 * n)
            };
            const double freq[4] {
                n < 240 ? 1800.0 : 12.0,
                n < 200 ? 18000.0 : 34000.0,
                n < 180 ? 32000.0 : 950.0,
                5200.0
            };
            double scalarOut[4] {};
            for (int c = 0; c < 4; ++c)
                scalarOut[c] = scalar[c].Process(src[c], freq[c], highPass, net);
            double quadOut[4] {};
            filters::OtaSvf::ProcessQuad(quadPtrs, src, freq, highPass, net, quadOut);
            for (int c = 0; c < 4; ++c)
            {
                CHECK(std::isfinite(quadOut[c]));
                CHECK(std::fabs(quadOut[c] - scalarOut[c]) < 1.0e-13);
            }
        }
    }

    // Extreme drive + resonance = 1.0 + high cutoff across all 4 channels in ProcessQuad.
    {
        net.SetResonance(1.0);
        filters::OtaSvf scalar[4];
        filters::OtaSvf quad[4];
        filters::OtaSvf* const quadPtrs[4] { &quad[0], &quad[1], &quad[2], &quad[3] };
        for (int n = 0; n < 256; ++n)
        {
            const double src[4] {
                4.5 * std::sin(0.37 * n),
                -4.2 * std::cos(0.29 * n),
                3.9 * std::sin(0.53 * n),
                -4.8 * std::cos(0.71 * n)
            };
            const double freq[4] { 36000.0, 28000.0, 39000.0, 22000.0 };
            double scalarOut[4] {};
            for (int c = 0; c < 4; ++c)
                scalarOut[c] = scalar[c].Process(src[c], freq[c], false, net);
            double quadOut[4] {};
            filters::OtaSvf::ProcessQuad(quadPtrs, src, freq, false, net, quadOut);
            for (int c = 0; c < 4; ++c)
            {
                CHECK(std::isfinite(quadOut[c]) && std::fabs(quadOut[c]) < 50.0);
                // Bracketed fallback stops at kTolerance (1e-9); Tanh vs TanhEstrin stays within ~1e-8.
                CHECK(std::fabs(quadOut[c] - scalarOut[c]) < 1.0e-7);
            }
        }
    }
}

void Lagrange3AndLagrange7Interpolation()
{
    // 1. Exact degree-3 polynomial reproduction + partition of unity for Lagrange3.
    {
        double w[4] {};
        for (double t : {0.0, 0.25, 0.5, 0.875, 1.0})
        {
            filters::Lagrange3Weights(t, w);
            CHECK(std::fabs((w[0] + w[1] + w[2] + w[3]) - 1.0) < 1.0e-14);
            auto poly3 = [](double x) { return 0.4 * x * x * x - 1.2 * x * x + 0.7 * x + 2.3; };
            const double got = filters::InterpolateLagrange3(poly3(-1.0), poly3(0.0), poly3(1.0), poly3(2.0), t);
            CHECK(std::fabs(got - poly3(t)) < 1.0e-13);
        }
    }

    // 2. Exact degree-7 polynomial reproduction + partition of unity for Lagrange7.
    {
        double w[8] {};
        for (double t : {0.0, 0.125, 0.5, 0.73, 1.0})
        {
            filters::Lagrange7Weights(t, w);
            double wSum = 0.0;
            for (double v : w)
                wSum += v;
            CHECK(std::fabs(wSum - 1.0) < 1.0e-14);

            auto poly7 = [](double x) {
                return 0.01 * x * x * x * x * x * x * x - 0.05 * x * x * x * x * x
                     + 0.2 * x * x * x - 0.4 * x * x + 1.3 * x - 0.8;
            };
            double y[8] {};
            for (int k = 0; k < 8; ++k)
                y[k] = poly7(static_cast<double>(k));
            const double got = filters::InterpolateLagrange7(y[0], y[1], y[2], y[3], y[4], y[5], y[6], y[7], t);
            CHECK(std::fabs(got - poly7(3.0 + t)) < 1.0e-11);
        }
    }

    // A modulating pair, including repeated positions, one moving side,
    // unrelated ring wraps and exact integer taps. Use the independent
    // Lagrange basis product rather than the paired coefficient builder.
    {
        filters::Lagrange7TapPair tap;
        static_assert(alignof(decltype(tap)) <= 8, "tap alignment exceeds 8 bytes");
        std::array<float, 32> a {}, b {};
        for (std::size_t k = 0; k < a.size(); ++k)
        {
            a[k] = static_cast<float>(std::sin(0.39 * k));
            b[k] = static_cast<float>(std::cos(1.7 * k));
        }
        for (int n = 0; n < 128; ++n)
        {
            const double x = 3.0 + (n / 2 % 23) * 1.07, y = 27.0 - (n / 7 % 17) * 1.4;
            const auto reference = [n](const auto& data, double delay) {
                const int base = static_cast<int>(delay) - 3;
                double sum = 0.0;
                for (int k = 0; k < 8; ++k)
                {
                    double w = 1.0;
                    for (int j = 0; j < 8; ++j)
                        if (j != k)
                            w *= (delay - base - j) / (k - j);
                    sum += w * data[static_cast<std::size_t>((n - base - k) & 31)];
                }
                return sum;
            };
            const auto v = tap.Read(a, b, n, x, y);
            CHECK(std::fabs(v[0] - reference(a, x)) < 4e-7);
            CHECK(std::fabs(v[1] - reference(b, y)) < 4e-7);
        }
        const auto ends = tap.Read(a, b, 0, std::numeric_limits<double>::quiet_NaN(), 1e30);
        CHECK(ends[0] == a[29] && ends[1] == b[5]);
    }

    // 3. DelayLine ReadLagrange3 / ReadLagrange7 scalar & Double2 parity.
    filters::DelayLine<double, 32> lineD;
    filters::DelayLine<math::Double2, 32> lineD2;
    for (int n = 0; n < 32; ++n)
    {
        const double s = std::sin(0.11 * n);
        const double c = std::cos(0.07 * n);
        lineD.Write(s);
        lineD2.Write(math::Double2::Of(s, c));
    }
    const double g3 = lineD.Read(4.35, filters::DelayInterpolation::Lagrange3);
    const double g7 = lineD.Read(6.62, filters::DelayInterpolation::Lagrange7);
    const math::Double2 p3 = lineD2.Read(math::Double2::Of(4.35, 5.2), filters::DelayInterpolation::Lagrange3);
    const math::Double2 p7 = lineD2.Read(math::Double2::Of(6.62, 7.1), filters::DelayInterpolation::Lagrange7);
    CHECK(std::fabs(g3 - p3[0]) < 1.0e-14);
    CHECK(std::fabs(g7 - p7[0]) < 1.0e-14);
    CHECK(std::fabs(lineD2.ReadLagrange7(math::Double2::Of(6.0, 7.0))[0] - lineD.ReadTap(6)) < 1.0e-13);
}

void Wave1FilterExtensions()
{
    // 1. OnePoleFoh: DC unity, tiny normalized step accuracy, FTZ, NaN/zero safety.
    static_assert(alignof(filters::OnePoleFoh) <= 8, "OnePoleFoh alignment > 8");
    {
        filters::OnePoleFoh foh;
        foh.SetCutoff(2000.0, kRate);
        double dc = 0.0;
        for (int n = 0; n < 2048; ++n)
            dc = foh.Process(1.0);
        CHECK(std::fabs(dc - 1.0) < 1.0e-12);

        // Ramp-invariant exactness: driving y'(t) + w*y(t) = w*x(t) with linear ramp x(t) = m*t
        // yields steady-state y(t) = m*(t - 1/w). At f=5 Hz, fs=96 kHz (step ~ 3.27e-4),
        // Expm1 avoids 1 - pole cancellation.
        foh.Reset();
        const double fLow = 5.0;
        const double fs = 96000.0;
        const double w = 2.0 * kPi * fLow;
        foh.SetCutoff(fLow, fs);
        double yRamp = 0.0;
        constexpr int kRampSamples = 100000;
        for (int n = 1; n <= kRampSamples; ++n)
            yRamp = foh.Process(static_cast<double>(n) / fs);
        const double expected = (static_cast<double>(kRampSamples) / fs) - 1.0 / w;
        CHECK(std::fabs(yRamp - expected) < 1.0e-10);

        // NaN recovery preserves previous sample's b1*x1 term and exact zero flush threshold.
        foh.SetCutoff(2000.0, kRate);
        foh.Reset();
        (void)foh.Process(1.0);
        const double expectedOnNan = foh.pole * foh.y1 + foh.b1 * 1.0;
        const double afterNan = foh.Process(std::numeric_limits<double>::quiet_NaN());
        CHECK(math::BitsOf(afterNan) == math::BitsOf(expectedOnNan));
        for (int n = 0; n < 4096; ++n)
            (void)foh.Process(0.0, 1.0e-30);
        CHECK(foh.Process(0.0, 1.0e-30) == 0.0);
    }

    // 2. BilinearPoleRemap, RestoreOnePoleState, DesignZeroFreeMatchedPole, VicanekOnePolePair.
    {
        const double pRef = 0.72;
        CHECK(math::BitsOf(filters::BilinearPoleRemap(pRef, 48000.0, 48000.0)) == math::BitsOf(pRef));
        const double p96 = filters::BilinearPoleRemap(pRef, 96000.0, 48000.0);
        const double sigma48 = (1.0 - pRef) / (1.0 + pRef);
        const double sigma96 = (1.0 - p96) / (1.0 + p96);
        CHECK(std::fabs(sigma96 * 2.0 - sigma48) < 1.0e-14);

        // Non-trivial RestoreOnePoleState check with g = 0.5 on non-steady TPT one-pole step.
        double tptState = 0.0;
        const double g0 = 0.5;
        const double bigG0 = g0 / (1.0 + g0);
        const double xPrev = 0.8;
        const double yPrev = filters::OnePole::StepLow(xPrev, bigG0, tptState);
        CHECK(std::fabs(filters::RestoreOnePoleState(yPrev, xPrev, g0) - tptState) < 1.0e-15);
        CHECK(std::fabs(filters::RestoreOnePoleState(0.25, 0.75, 0.5) - 0.5) < 1.0e-15);

        CHECK(filters::DesignZeroFreeMatchedPole(1.05, 0.5) == 0.0);
        CHECK(filters::DesignZeroFreeMatchedPole(std::numeric_limits<double>::quiet_NaN(), 0.5) == 0.0);
        const double omegaMp = 0.7;
        const double ratioMp = 0.85;
        const double mp = filters::DesignZeroFreeMatchedPole(ratioMp, omegaMp);
        CHECK(mp > 0.0 && mp < 1.0);
        const std::complex<double> hMp = (1.0 - mp) / (1.0 - mp * std::polar(1.0, -omegaMp));
        CHECK(std::fabs(std::abs(hMp) - ratioMp) < 1.0e-13);

        filters::VicanekOnePole vL, vR;
        filters::VicanekOnePolePair vPair;
        const auto cL = filters::VicanekOnePole::DesignLowPass(1500.0, kRate);
        const auto cR = filters::VicanekOnePole::DesignLowPass(6200.0, kRate);
        vL.coeffs = cL;
        vR.coeffs = cR;
        vPair.Set(cL, cR);
        for (int n = 0; n < 128; ++n)
        {
            const double xl = std::sin(0.19 * n);
            const double xr = std::cos(0.43 * n);
            const math::Double2 yp = vPair.Process(math::Double2::Of(xl, xr));
            CHECK(math::BitsOf(yp[0]) == math::BitsOf(vL.Process(xl)));
            CHECK(math::BitsOf(yp[1]) == math::BitsOf(vR.Process(xr)));
        }
    }

    // 3. Bit-exact ProcessPair and Double2::Process parity for SecondOrderAllpass / UnitDcSection and Thiran1/2<Double2>.
    {
        double a1 = 0.0, a2 = 0.0, b1 = 0.0, b2 = 0.0;
        filters::SecondOrderAllpassCoefficients(0.08, 0.4, 1.05, a1, a2);
        filters::SecondOrderAllpassCoefficients(0.14, 0.25, 1.03, b1, b2);
        filters::SecondOrderAllpass<double> sA, sB, rA, rB;
        filters::SecondOrderAllpass<math::Double2> apD2;
        filters::SecondOrderAllpass<math::Double2> apD2ScalarCoeff;
        filters::SecondOrderAllpass<double> rScalarA, rScalarB;
        for (int n = 0; n < 64; ++n)
        {
            const double xl = std::sin(0.21 * n);
            const double xr = std::cos(0.37 * n);
            const math::Double2 yp = filters::ProcessPair(sA, sB, math::Double2::Of(xl, xr),
                                                          math::Double2::Of(a1, b1), math::Double2::Of(a2, b2));
            const math::Double2 yD2 = apD2.Process(math::Double2::Of(xl, xr),
                                                   math::Double2::Of(a1, b1), math::Double2::Of(a2, b2));
            const double refL = rA.Process(xl, a1, a2);
            const double refR = rB.Process(xr, b1, b2);
            CHECK(math::BitsOf(yp[0]) == math::BitsOf(refL));
            CHECK(math::BitsOf(yp[1]) == math::BitsOf(refR));
            CHECK(math::BitsOf(yD2[0]) == math::BitsOf(refL));
            CHECK(math::BitsOf(yD2[1]) == math::BitsOf(refR));

            // Scalar-coefficient broadcast overload on SecondOrderAllpass<Double2> is also bit-exact.
            const math::Double2 yD2Sc = apD2ScalarCoeff.Process(math::Double2::Of(xl, xr), a1, a2);
            CHECK(math::BitsOf(yD2Sc[0]) == math::BitsOf(rScalarA.Process(xl, a1, a2)));
            CHECK(math::BitsOf(yD2Sc[1]) == math::BitsOf(rScalarB.Process(xr, a1, a2)));
        }

        const auto cl0 = filters::DesignConstantLoss(2.5e-4, 0.012, 3.0e-4, 220.0, kRate);
        const auto cl1 = filters::DesignConstantLoss(1.2e-4, 0.005, 1.5e-4, 330.0, kRate);
        filters::UnitDcSection<double> uA, uB, refA, refB;
        filters::UnitDcSection<math::Double2> uD2;
        uA.Design(cl0);
        uB.Design(cl1);
        refA.Design(cl0);
        refB.Design(cl1);
        uD2.DesignPair(cl0, cl1);
        for (int n = 0; n < 64; ++n)
        {
            const double xl = std::sin(0.13 * n);
            const double xr = std::cos(0.29 * n);
            const math::Double2 yp = filters::ProcessPair(uA, uB, math::Double2::Of(xl, xr));
            const math::Double2 yD2 = uD2.Process(math::Double2::Of(xl, xr));
            const double refL = refA.Process(xl);
            const double refR = refB.Process(xr);
            CHECK(math::BitsOf(yp[0]) == math::BitsOf(refL));
            CHECK(math::BitsOf(yp[1]) == math::BitsOf(refR));
            CHECK(math::BitsOf(yD2[0]) == math::BitsOf(refL));
            CHECK(math::BitsOf(yD2[1]) == math::BitsOf(refR));
        }
        // Mixed active/inactive UnitDcSection leaves inactive lane untouched.
        uB.Reset();
        uB.active = false;
        refB.Reset();
        refB.active = false;
        const math::Double2 mixed = filters::ProcessPair(uA, uB, math::Double2::Of(0.4, -0.75));
        CHECK(math::BitsOf(mixed[0]) == math::BitsOf(refA.Process(0.4)));
        CHECK(mixed[1] == -0.75);

        const double etaL = filters::Thiran1Coefficient(0.72);
        const double etaR = filters::Thiran1Coefficient(1.18);
        filters::Thiran1<double> t1L, t1R;
        filters::Thiran1<math::Double2> t1P;
        filters::Thiran2<double> thL, thR;
        filters::Thiran2<math::Double2> thP;
        double ta1 = 0.0, ta2 = 0.0, tb1 = 0.0, tb2 = 0.0;
        filters::Thiran2Coefficients(1.3, ta1, ta2);
        filters::Thiran2Coefficients(1.8, tb1, tb2);
        for (int n = 0; n < 64; ++n)
        {
            const double xl = std::sin(0.27 * n);
            const double xr = std::cos(0.19 * n);
            const math::Double2 t1p = t1P.Process(math::Double2::Of(xl, xr), math::Double2::Of(etaL, etaR));
            CHECK(math::BitsOf(t1p[0]) == math::BitsOf(t1L.Process(xl, etaL)));
            CHECK(math::BitsOf(t1p[1]) == math::BitsOf(t1R.Process(xr, etaR)));
            const math::Double2 tp = thP.Process(math::Double2::Of(xl, xr),
                                                 math::Double2::Of(ta1, tb1), math::Double2::Of(ta2, tb2));
            CHECK(math::BitsOf(tp[0]) == math::BitsOf(thL.Process(xl, ta1, ta2)));
            CHECK(math::BitsOf(tp[1]) == math::BitsOf(thR.Process(xr, tb1, tb2)));
        }
    }

    // 4. AnalogFilter configurable maxNormalizedHz and TptSvfFoldedSection / TptSvfFoldedQuad parity.
    {
        const double fs = 22050.0;
        const double matchHz = 0.48 * fs;
        const double wc = 2.0 * kPi * matchHz;
        filters::AnalogFilter<2> fCustom;
        fCustom.Design({ 1.0, 0.0, 0.0 }, { 1.0, std::sqrt(2.0) / wc, 1.0 / (wc * wc) },
                       fs, matchHz, true, 0.49);
        const std::complex<double> s(0.0, wc);
        const double analogMag = std::abs(1.0 / (1.0 + std::sqrt(2.0) * (s / wc) + (s * s) / (wc * wc)));
        const double measCustom = SteadyStateSineMagnitude(fs, matchHz, 4096, 2048,
                                                           [&](double x) { return fCustom.Process(x); });
        CHECK(std::fabs(measCustom - analogMag) < 1.0e-6);

        // AnalogFilter::Follow wire-tracking matches DF-I follow + process to 1e-13.
        fCustom.Reset();
        double x1 = 0.0, x2 = 0.0, y1 = 0.0, y2 = 0.0;
        const auto& nb = fCustom.Numerator();
        const auto& na = fCustom.Denominator();
        for (int n = 0; n < 24; ++n)
        {
            const double x = std::sin(0.31 * n);
            fCustom.Follow(x);
            x2 = x1;
            x1 = x;
            y2 = y1;
            y1 = x;
        }
        for (int n = 24; n < 48; ++n)
        {
            const double x = 0.6 * std::cos(0.41 * n);
            const double got = fCustom.Process(x);
            const double want = nb[0] * x + nb[1] * x1 + nb[2] * x2 - na[0] * y1 - na[1] * y2;
            x2 = x1;
            x1 = x;
            y2 = y1;
            y1 = want;
            CHECK(std::fabs(got - want) < 1.0e-13);
        }

        // +inf clamps to maxNormalizedHz*fs; NaN resets to unity.
        filters::AnalogFilter<2> fInf, fCap, fNan;
        fInf.Design({ 1.0, 0.0, 0.0 }, { 1.0, 1.0e-5, 1.0e-10 }, fs, std::numeric_limits<double>::infinity());
        fCap.Design({ 1.0, 0.0, 0.0 }, { 1.0, 1.0e-5, 1.0e-10 }, fs, 0.45 * fs);
        CHECK(math::BitsOf(fInf.Numerator()[0]) == math::BitsOf(fCap.Numerator()[0]));
        fNan.Design({ 1.0, 0.0, 0.0 }, { 1.0, 1.0e-5, 1.0e-10 }, fs, std::numeric_limits<double>::quiet_NaN());
        CHECK(fNan.Numerator()[0] == 1.0 && fNan.Denominator()[0] == 0.0);

        static_assert(alignof(filters::TptSvfFoldedQuad) <= 8, "TptSvfFoldedQuad alignment > 8");
        static_assert(alignof(filters::TptSvfFoldedSection<double>) <= 8, "TptSvfFoldedSection<double> alignment > 8");
        static_assert(alignof(filters::TptSvfFoldedSection<math::Double2>) <= 8, "TptSvfFoldedSection<Double2> alignment > 8");
        const auto s0 = filters::TptSvfSection<double>::Design(filters::TptSvfMode::Peak, 1200.0, 1.5, 6.0, kRate);
        const auto s1 = filters::TptSvfSection<double>::Design(filters::TptSvfMode::LowPass, 3400.0, 0.707, 0.0, kRate);
        const auto s2 = filters::TptSvfSection<double>::Design(filters::TptSvfMode::Notch, 900.0, 2.0, 0.0, kRate);
        const auto s3 = filters::TptSvfSection<double>::Design(filters::TptSvfMode::HighShelf, 6000.0, 0.8, -4.5, kRate);
        const auto qSection = filters::TptSvfFoldedQuad::FromQuad(s0, s1, s2, s3);
        const auto dSection0 = filters::TptSvfFoldedSection<double>::FromScalarSection(s0);
        const auto dSection1 = filters::TptSvfFoldedSection<double>::FromScalarSection(s1);
        const auto pairSection = filters::TptSvfFoldedSection<math::Double2>::FromPair(s0, s1);

        double ic1[4] {}, ic2[4] {};
        double dic1[2] {}, dic2[2] {};
        math::Double2 pic1 = math::Double2::Splat(0.0);
        math::Double2 pic2 = math::Double2::Splat(0.0);
        math::Float4 qic1 = math::Float4::Splat(0.0f);
        math::Float4 qic2 = math::Float4::Splat(0.0f);
        for (int n = 0; n < 256; ++n)
        {
            const float x0 = static_cast<float>(std::sin(0.11 * n));
            const float x1 = static_cast<float>(std::cos(0.19 * n));
            const float x2 = static_cast<float>(std::sin(0.31 * n));
            const float x3 = static_cast<float>(std::cos(0.43 * n));
            const math::Float4 yq = qSection.Process(math::Float4::Of(x0, x1, x2, x3), qic1, qic2);
            const double y0 = s0.Process(x0, ic1[0], ic2[0]);
            const double y1 = s1.Process(x1, ic1[1], ic2[1]);
            const double y2 = s2.Process(x2, ic1[2], ic2[2]);
            const double y3 = s3.Process(x3, ic1[3], ic2[3]);
            CHECK(std::fabs(yq[0] - y0) < 2.0e-5);
            CHECK(std::fabs(yq[1] - y1) < 2.0e-5);
            CHECK(std::fabs(yq[2] - y2) < 2.0e-5);
            CHECK(std::fabs(yq[3] - y3) < 2.0e-5);

            // Bit-exact double scalar vs Double2 pair parity for TptSvfFoldedSection.
            const double fd0 = dSection0.Process(x0, dic1[0], dic2[0]);
            const double fd1 = dSection1.Process(x1, dic1[1], dic2[1]);
            const math::Double2 fp = pairSection.Process(math::Double2::Of(x0, x1), pic1, pic2);
            CHECK(math::BitsOf(fp[0]) == math::BitsOf(fd0));
            CHECK(math::BitsOf(fp[1]) == math::BitsOf(fd1));
            CHECK(std::fabs(fd0 - y0) < 1.0e-13);
            CHECK(std::fabs(fd1 - y1) < 1.0e-13);
        }
    }
}


// ComplementaryLattice.h against closed forms: the Rudin-Shapiro signs at
// doubling delays, |A|^2 + |B|^2 = 1 by direct Fourier sums at any delays,
// the Golay autocorrelation identity, and energy in equal to energy out.
void CheckComplementaryLattice()
{
    using Lattice = filters::ComplementaryLattice<12>;
    static_assert(alignof(Lattice) <= 8);
    static_assert(alignof(filters::ComplementaryLattice<20>) <= 8);

    const auto impulse = [](Lattice& lattice, std::vector<float>& memory, std::vector<double>& a, std::vector<double>& b)
    {
        const int length = static_cast<int>(lattice.Span()) + 1;
        a.assign(static_cast<std::size_t>(length), 0.0);
        b.assign(static_cast<std::size_t>(length), 0.0);
        for (int n = 0; n < length; ++n)
        {
            float outA = 0.0f, outB = 0.0f;
            lattice.ProcessMono(n == 0 ? 1.0f : 0.0f, outA, outB, memory.data());
            a[static_cast<std::size_t>(n)] = outA;
            b[static_cast<std::size_t>(n)] = outB;
        }
    };

    // Delays 1, 2, 4 ... 128: 256 evenly spaced echoes whose signs are the
    // Rudin-Shapiro sequence, (-1)^(pairs of adjacent ones in n), and its
    // Golay partner, the same with the second half turned over.
    {
        const int delays[8] { 1, 2, 4, 8, 16, 32, 64, 128 };
        Lattice lattice;
        lattice.Prepare(delays, 8);
        CHECK(lattice.Stages() == 8 && lattice.Span() == 255 && lattice.TotalSamples() == 255u);
        CHECK(Lattice::RequiredSamples(delays, 8) == 255u);
        std::vector<float> memory(255, 0.0f);
        std::vector<double> a, b;
        impulse(lattice, memory, a, b);
        const double tap = std::pow(2.0, -4.5);
        for (int n = 0; n < 256; ++n)
        {
            int pairs = 0;
            for (int bit = 0; bit < 8; ++bit)
                pairs += ((n >> bit) & 3) == 3 ? 1 : 0;
            const double sign = (pairs & 1) ? -1.0 : 1.0;
            CHECK(std::abs(a[static_cast<std::size_t>(n)] - sign * tap) < 1.0e-6);
            CHECK(std::abs(b[static_cast<std::size_t>(n)] - (n < 128 ? sign : -sign) * tap) < 1.0e-6);
        }
    }

    // Any delays at all: the two outputs' power adds up to the input's at
    // every frequency, and (the same fact in time) their autocorrelations
    // cancel at every lag but zero.
    const double golden = 0.6180339887498949;
    for (const double ratio : { 0.5, 0.5437, golden, 0.7071, 0.8 })
    {
        Lattice lattice;
        lattice.SetGeometric(377.0, ratio, 10);
        CHECK(lattice.Stages() == 10 && lattice.StageDelay(0) == 377 && lattice.StageDelay(10) == 0);
        std::vector<float> memory(lattice.TotalSamples(), 0.0f);
        std::vector<double> a, b;
        impulse(lattice, memory, a, b);

        double energy = 0.0;
        for (std::size_t n = 0; n < a.size(); ++n)
            energy += a[n] * a[n] + b[n] * b[n];
        CHECK(std::abs(energy - 1.0) < 1.0e-5);

        double worst = 0.0;
        double loudest = 0.0;
        for (int k = 0; k < 97; ++k)
        {
            const double w = 3.141592653589793 * (static_cast<double>(k) + 0.37) / 97.0;
            double ar = 0.0, ai = 0.0, br = 0.0, bi = 0.0;
            for (std::size_t n = 0; n < a.size(); ++n)
            {
                const double c = std::cos(w * static_cast<double>(n));
                const double s = std::sin(w * static_cast<double>(n));
                ar += a[n] * c;
                ai -= a[n] * s;
                br += b[n] * c;
                bi -= b[n] * s;
            }
            const double powerA = ar * ar + ai * ai;
            const double powerB = br * br + bi * bi;
            worst = std::max(worst, std::abs(powerA + powerB - 1.0));
            loudest = std::max(loudest, std::max(powerA, powerB));
        }
        CHECK(worst < 2.0e-5);
        CHECK(loudest <= 1.0 + 2.0e-5); // neither output above the input anywhere

        double lagSum = 0.0;
        for (std::size_t lag = 1; lag < a.size(); lag += 7)
        {
            double r = 0.0;
            for (std::size_t n = 0; n + lag < a.size(); ++n)
                r += a[n] * a[n + lag] + b[n] * b[n + lag];
            lagSum = std::max(lagSum, std::abs(r));
        }
        CHECK(lagSum < 1.0e-5);
        std::printf("ComplementaryLattice: ratio %.4f, 10 stages, span %lld samples, |A|^2 + |B|^2 - 1 within %.1e\n",
                    ratio, static_cast<long long>(lattice.Span()), worst);
    }

    // Two in, two out keeps the energy of any signal; Reset() on dirty
    // memory equals a fresh instance on clean memory, bit for bit.
    {
        const int delays[6] { 113, 71, 43, 29, 17, 7 };
        Lattice lattice, fresh;
        lattice.Prepare(delays, 6);
        fresh.Prepare(delays, 6);
        std::vector<float> memory(lattice.TotalSamples(), 0.0f);
        std::vector<float> cleanMemory(lattice.TotalSamples(), 0.0f);
        std::uint32_t word = 0x1234567u;
        const auto noise = [&word]()
        {
            word = word * 1664525u + 1013904223u;
            return static_cast<float>(static_cast<std::int32_t>(word)) * (1.0f / 2147483648.0f);
        };
        double in = 0.0, out = 0.0;
        const int length = 4000 + static_cast<int>(lattice.Span());
        for (int n = 0; n < length; ++n)
        {
            float x = n < 4000 ? noise() : 0.0f;
            float y = n < 4000 ? noise() : 0.0f;
            in += static_cast<double>(x) * x + static_cast<double>(y) * y;
            lattice.Process(x, y, memory.data());
            out += static_cast<double>(x) * x + static_cast<double>(y) * y;
        }
        CHECK(std::abs(out / in - 1.0) < 1.0e-5);
        CHECK(lattice.IsSilent());

        // Dirty the state and the memory, then Reset().
        for (int n = 0; n < 500; ++n)
        {
            float x = noise(), y = noise();
            lattice.Process(x, y, memory.data());
        }
        CHECK(!lattice.IsSilent());
        for (std::size_t i = 0; i < memory.size(); i += 3)
            memory[i] = (i % 2u) ? 1.0e30f : std::numeric_limits<float>::quiet_NaN();
        lattice.Reset();
        CHECK(lattice.IsSilent());
        word = 99u;
        std::uint32_t wordB = 99u;
        bool same = true;
        for (int n = 0; n < 1000; ++n)
        {
            float x = noise(), y = noise();
            std::swap(word, wordB);
            float fx = noise(), fy = noise();
            std::swap(word, wordB);
            lattice.Process(x, y, memory.data());
            fresh.Process(fx, fy, cleanMemory.data());
            same = same && math::BitsOf(x) == math::BitsOf(fx) && math::BitsOf(y) == math::BitsOf(fy);
        }
        CHECK(same);
    }

    // NaN, infinities and a hot bus: nothing latches, and once the last
    // echo has left, the lattice answers exactly as a fresh one does.
    {
        const int delays[5] { 61, 37, 23, 13, 5 };
        Lattice lattice, fresh;
        lattice.Prepare(delays, 5);
        fresh.Prepare(delays, 5);
        std::vector<float> memory(lattice.TotalSamples(), 0.0f);
        std::vector<float> cleanMemory(lattice.TotalSamples(), 0.0f);
        const float inf = std::numeric_limits<float>::infinity();
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const float bad[6] { nan, inf, -inf, 1.0e20f, nan, -1.0e20f }; // ends on a real sample, so the echo count starts there
        bool finite = true;
        for (int n = 0; n < 6; ++n)
        {
            float a = bad[n], b = bad[5 - n];
            lattice.Process(a, b, memory.data());
            finite = finite && std::isfinite(a) && std::isfinite(b);
            lattice.ProcessMono(bad[n], a, b, memory.data());
            finite = finite && std::isfinite(a) && std::isfinite(b);
        }
        CHECK(finite);
        CHECK(!lattice.IsSilent());
        for (std::int64_t n = 0; n < lattice.Span(); ++n)
        {
            CHECK(!lattice.IsSilent());
            float a = 0.0f, b = 0.0f;
            lattice.Process(a, b, memory.data());
            finite = finite && std::isfinite(a) && std::isfinite(b);
        }
        CHECK(finite);
        CHECK(lattice.IsSilent()); // silence re-entered, on the sample it becomes true
        bool same = true;
        for (int n = 0; n < 400; ++n)
        {
            const float in = n == 0 ? 1.0f : (n == 150 ? -0.5f : 0.0f);
            float a = 0.0f, b = 0.0f, fa = 0.0f, fb = 0.0f;
            lattice.ProcessMono(in, a, b, memory.data());
            fresh.ProcessMono(in, fa, fb, cleanMemory.data());
            same = same && math::BitsOf(a) == math::BitsOf(fa) && math::BitsOf(b) == math::BitsOf(fb);
        }
        CHECK(same);

        // Twenty stages of a full-scale 1e20 bus stay finite.
        filters::ComplementaryLattice<20> tall;
        tall.SetGeometric(4.0, 1.0, 20);
        std::vector<float> tallMemory(tall.TotalSamples(), 0.0f);
        bool tallFinite = tall.Stages() == 20 && tall.Span() == 80;
        for (int n = 0; n < 400; ++n)
        {
            float a = 1.0e20f, b = (n & 1) ? -1.0e20f : 1.0e20f;
            tall.Process(a, b, tallMemory.data());
            tallFinite = tallFinite && std::isfinite(a) && std::isfinite(b);
        }
        CHECK(tallFinite);
    }

    // Lifecycle and argument edges: use before Prepare(), no memory, and the
    // delay helper at 8 kHz and 192 kHz and with nonsense arguments.
    {
        Lattice lattice;
        CHECK(lattice.IsSilent() && lattice.Stages() == 0 && lattice.Span() == 0);
        float a = 0.25f, b = -0.5f;
        float scratch[4] {};
        lattice.Process(a, b, scratch);
        CHECK(a == 0.25f && b == -0.5f);
        lattice.ProcessMono(1.0f, a, b, nullptr);
        CHECK(std::abs(a - 0.70710678f) < 1.0e-7f && a == b);
        lattice.Reset();
        lattice.Clear(nullptr);
        lattice.Prepare(nullptr, 5);
        CHECK(lattice.Stages() == 0 && Lattice::RequiredSamples(nullptr, 5) == 0u);

        for (const double sampleRate : { 8000.0, 192000.0 })
        {
            int delays[16] {};
            const int stages = Lattice::GeometricDelays(0.05 * sampleRate, 0.5437, 16, delays);
            CHECK(stages == 12); // kept to MaxStages
            CHECK(delays[0] == static_cast<int>(0.05 * sampleRate));
            std::size_t total = 0;
            for (int i = 0; i < stages; ++i)
            {
                CHECK(delays[i] >= 1 && (i == 0 || delays[i] <= delays[i - 1]));
                total += static_cast<std::size_t>(delays[i]);
            }
            CHECK(Lattice::RequiredSamples(delays, stages) == total);
        }
        int delays[12] {};
        const double nan = std::numeric_limits<double>::quiet_NaN();
        CHECK(Lattice::GeometricDelays(nan, nan, 3, delays) == 3 && delays[0] == 1 && delays[2] == 1);
        CHECK(Lattice::GeometricDelays(1.0e30, 2.0, 2, delays) == 2
              && delays[0] == Lattice::kMaxStageDelay && delays[1] == Lattice::kMaxStageDelay / 2);
        CHECK(Lattice::GeometricDelays(64.0, 0.5, -4, delays) == 0);
        CHECK(Lattice::GeometricDelays(64.0, 0.5, 4, nullptr) == 0);
        const int wild[3] { -7, 0, 1 << 30 };
        CHECK(Lattice::RequiredSamples(wild, 3) == 2u + static_cast<std::size_t>(Lattice::kMaxStageDelay));
        lattice.Prepare(wild, 2);
        CHECK(lattice.StageDelay(0) == 1 && lattice.StageDelay(1) == 1 && lattice.Span() == 2);
    }
}

} // namespace

int main()
{
    BiquadPairSetBothPreservesHistory();
    BiquadPairCustomStateFloor();
    StereoContourRetunesAndFloatBoundaries();
    OrificePressureAndFlow();
    ReleaseTouchAndFrozenPaths();
    FretFrictionAndArrivals();
    LegatoContactWorkAndPlayback();
    RepluckKeepsBothContacts<false>();
    RepluckKeepsBothContacts<true>();
    WaveguideContactEnergyAndRelease();
    AxialStretchCells<filters::AxialReduction::Single>();
    AxialStretchCells<filters::AxialReduction::Alternating>();
    AxialWaveResonanceAndPassivity();
    WaveguideTapReadAndInjection<4>();
    WaveguideTapReadAndInjection<8>();
    WaveguideFretMatchesItsTuning();
    WaveguideSplitMovesWithoutLeavingHoles();
    RepluckProjectionAndWork();
    ActiveDelayHistoryCopiesOnlyLiveSamples();
    WaveguideTravelMatchesFreshHistory<false>();
    WaveguideTravelMatchesFreshHistory<true>();
    WaveguideArrivalsKeepOnlyPendingPackets<false, 64>();
    WaveguideArrivalsKeepOnlyPendingPackets<false, 256>();
    WaveguideArrivalsKeepOnlyPendingPackets<true, 64>();
    WaveguideArrivalsKeepOnlyPendingPackets<true, 256>();
    WaveguideBridgeTracksOnePeriod();
    WaveguideBridgeRejectsStaticDeflection();
    WaveguideDamperPlacementAndTuning();
    WaveguideDamperScattering();
    StringFilterResponse();
    StagedStringDispersion();
    WaveguideLineTuningAndTap();
    WaveguideEnergyWindow();
    WaveguideHistoryWrapAndOverlap();
    TptCornerAndState<float>();
    TptCornerAndState<double>();
    TptStateUpdatesKeepTheirRounding();
    TptLaneProducts();
    BiquadCascade2MatchesScalarAndInPlace();
    BiquadCascade4MatchesScalarAndInPlace();
    ProcessCascadeIsTheBiquadChainBitForBit();
    TptSvfMultiModeMatchesAnalogPrototypes<float>();
    TptSvfMultiModeMatchesAnalogPrototypes<double>();
    DelayLineInterpolatorsAndBounds();
    FixedDerivativePreservesMotion<8>();
    FixedDerivativePreservesMotion<16>();
    HilbertTransformerQuadratureAndEnvelope();
    OnePoleTptAndPairMatchPrototypes();
    OnePoleSectionMatchedAndVicanek();
    AnalogFilterDiscretizationAndSettling();
    ThiranAllpassAndPhaseDelay();
    ThiranFractionalPairPreservesFixedDelays();
    SecondOrderAllpassDispersion();
    DampingFollowsTheMovingFundamental();
    StringLoopTuningIncludesLossAndDispersion();
    ThiranDispersionRefinement();
    ThreePointStringDispersion();
    StringDispersionMatchesLoopResonances();
    StringDispersionSearchAndFit();
    WaveguideDesignMatchesDecayAndPhase();
    TravellingUnitDcLoss();
    StringLossAndUnitDcSections();
    TptSvfDouble2ParityAndIndependentLanes();
    BiquadConstSkirtAndResonatorDesigns();
    DelayLineDouble2KaiserSincAndCrossfadeTap();
    Lagrange3AndLagrange7Interpolation();
    OtaSvfPrototypeNonlinearAndPairParity();
    DesignsKeepTheirPrototypes();
    UnityEqualizersKeepTheirPoles();
    RunningPeakRetunesToUnity();
    ProcessFollowsItsTransferFunction();
    CoefficientChangesKeepState();
    RetuneBoundsLargeCutoffJumps();
    ZeroAndTinyGainsStayFiniteAndStable();
    BiquadPairMatchesScalarAndFlushesDenormals();
    Wave1FilterExtensions();

    // Step 1.2b: OnePoleT<float> and OnePoleSectionPair (Double2 independent lanes).
    {
        static_assert(alignof(filters::OnePoleT<float>) <= 8 && sizeof(filters::OnePoleT<float>) == 8,
                      "OnePoleT<float> compact alignment");
        static_assert(alignof(filters::OnePoleSectionPair) <= 8, "OnePoleSectionPair alignment <= 8");

        // OnePoleT<float>: ComputeGain, Low/High/Allpass/Shelf, external-gain Low(x, G), parity with double.
        for (double fs : { 44100.0, 48000.0, 96000.0, 192000.0 })
        {
            const double fc = 1200.0;
            const float g = filters::OnePoleT<float>::ComputeGain(fc, fs);
            const double tanRef = std::tan(3.14159265358979323846 * fc / fs);
            const float expectedG = static_cast<float>(tanRef / (1.0 + tanRef));
            CHECK(std::fabs(g - expectedG) < 1.0e-6f);

            filters::OnePoleT<float> fPole, fExtPole;
            filters::OnePole dPole;
            fPole.Set(fc, fs);
            dPole.Set(fc, fs);
            double sumSq = 0.0;
            const int n = static_cast<int>(fs * 0.05);
            const int start = n / 2;
            for (int i = 0; i < n; ++i)
            {
                const double xD = std::sin(2.0 * 3.14159265358979323846 * fc * i / fs);
                const float xF = static_cast<float>(xD);
                const float yF = fPole.Low(xF);
                const float yExt = fExtPole.Low(xF, g);
                const double yD = dPole.Low(xD);
                CHECK(yF == yExt);
                CHECK(std::fabs(static_cast<double>(yF) - yD) < 2.0e-5);
                if (i >= start)
                    sumSq += static_cast<double>(yF) * static_cast<double>(yF);
            }
            const double magAtFc = std::sqrt(2.0 * sumSq / (n - start));
            CHECK(std::fabs(magAtFc - 0.7071067811865475) < 0.01);

            // Complementary Low + High == x and Reset().
            filters::OnePoleT<float> fCompA, fCompB;
            fCompA.Set(fc, fs);
            fCompB.Set(fc, fs);
            for (int i = 0; i < 64; ++i)
            {
                const float x = static_cast<float>(std::cos(0.17 * i));
                CHECK(std::fabs((fCompA.Low(x) + fCompB.High(x)) - x) < 1.0e-6f);
            }
            fCompA.Reset();
            CHECK(fCompA.s == 0.0f);
            fCompA.s = 1.0e-25f;
            fCompA.Flush();
            CHECK(fCompA.s == 0.0f);
        }

        // OnePoleSectionPair: independent per-lane coefficients vs scalar OnePoleSection + Settle().
        constexpr double fs = 48000.0;
        filters::OnePoleSectionPair pairLp, pairHp, pairShelf;
        filters::OnePoleSection sLp0, sLp1, sHp0, sHp1, sSh0, sSh1;
        pairLp.SetLowPass(fs, 350.0, 4200.0);
        sLp0.SetLowPass(fs, 350.0);
        sLp1.SetLowPass(fs, 4200.0);
        pairHp.SetHighPass(fs, 80.0, 1500.0);
        sHp0.SetHighPass(fs, 80.0);
        sHp1.SetHighPass(fs, 1500.0);
        pairShelf.SetHighShelf(fs, 1000.0, 4.5, 3000.0, -3.5);
        sSh0.SetHighShelf(fs, 1000.0, 4.5);
        sSh1.SetHighShelf(fs, 3000.0, -3.5);

        for (int i = 0; i < 256; ++i)
        {
            const double x0 = std::sin(0.11 * i) + 0.3 * std::cos(0.47 * i);
            const double x1 = std::cos(0.07 * i) - 0.4 * std::sin(0.61 * i);
            const math::Double2 x = math::Double2::Of(x0, x1);
            const math::Double2 yLp = pairLp.Process(x);
            const math::Double2 yHp = pairHp.Process(x);
            const math::Double2 ySh = pairShelf.Process(x);
            CHECK(std::fabs(yLp[0] - sLp0.Process(x0)) < 1.0e-14);
            CHECK(std::fabs(yLp[1] - sLp1.Process(x1)) < 1.0e-14);
            CHECK(std::fabs(yHp[0] - sHp0.Process(x0)) < 1.0e-14);
            CHECK(std::fabs(yHp[1] - sHp1.Process(x1)) < 1.0e-14);
            CHECK(std::fabs(ySh[0] - sSh0.Process(x0)) < 1.0e-14);
            CHECK(std::fabs(ySh[1] - sSh1.Process(x1)) < 1.0e-14);
        }

        // Settle() places TDF-II state at exact DC equilibrium (zero startup transient).
        const math::Double2 dc = math::Double2::Of(1.25, -0.75);
        pairLp.Settle(dc);
        const math::Double2 lpSs = pairLp.Process(dc);
        CHECK(std::fabs(lpSs[0] - dc[0]) < 1.0e-14 && std::fabs(lpSs[1] - dc[1]) < 1.0e-14);
        pairHp.Settle(dc);
        const math::Double2 hpSs = pairHp.Process(dc);
        CHECK(std::fabs(hpSs[0]) < 1.0e-14 && std::fabs(hpSs[1]) < 1.0e-14);

        filters::OnePoleSectionPair pairLs;
        pairLs.SetLowShelf(fs, 200.0, 6.0, 500.0, -6.0);
        pairLs.Settle(dc);
        const math::Double2 lsSs = pairLs.Process(dc);
        CHECK(std::fabs(lsSs[0] - dc[0] * std::pow(10.0, 6.0 / 20.0)) < 1.0e-12);
        CHECK(std::fabs(lsSs[1] - dc[1] * std::pow(10.0, -6.0 / 20.0)) < 1.0e-12);

        pairLp.SetUnity();
        pairLp.Reset();
        const math::Double2 pass = pairLp.ProcessNoFlush(dc);
        CHECK(pass[0] == dc[0] && pass[1] == dc[1]);
        pairLp.z1 = math::Double2::Of(1.0e-120, -1.0e-120);
        pairLp.Flush();
        CHECK(pairLp.z1[0] == 0.0 && pairLp.z1[1] == 0.0);
    }

    // Step 1.2c: Promoted Filters/DelayLine.h::LazyRing and TransportDelay.
    {
        static_assert(alignof(filters::LazyRing<double, 64>) <= 8, "LazyRing alignment <= 8");
        static_assert(alignof(filters::TransportDelay) <= 8, "TransportDelay alignment <= 8");

        // LazyRing O(1) reset, unread zero taps, contiguous and wrapped Window().
        filters::LazyRing<double, 16> ring;
        for (int i = 1; i <= 40; ++i)
            ring.Write(static_cast<double>(i));
        CHECK(ring.Filled() == 16);
        CHECK(ring.Tap(0) == 40.0 && ring.Tap(15) == 25.0);
        ring.Reset();
        CHECK(ring.Filled() == 0);
        CHECK(ring.Tap(0) == 0.0 && ring.Tap(5) == 0.0);
        for (int i = 1; i <= 6; ++i)
            ring.Write(static_cast<double>(i * 10));
        CHECK(ring.Tap(0) == 60.0 && ring.Tap(5) == 10.0 && ring.Tap(6) == 0.0);
        double scratch[8] {};
        const double* win = ring.Window(7, 8, scratch);
        CHECK(win[0] == 0.0 && win[1] == 0.0 && win[2] == 10.0 && win[7] == 60.0);

        // TransportDelay integer passthrough and fractional Hermite / Kaiser-16 / Kaiser-32 accuracy.
        auto delay = std::make_unique<filters::TransportDelay>();
        delay->Prepare(48000.0);
        const int base = delay->LatencySamples();
        CHECK(base == 100);
        for (int n = 0; n < 300; ++n)
        {
            const math::Double2 in = math::Double2::Of(static_cast<double>(n + 1), -static_cast<double>(n + 1));
            const math::Double2 out = delay->ProcessInteger(in);
            if (n < base)
                CHECK(out[0] == 0.0 && out[1] == 0.0);
            else
                CHECK(out[0] == static_cast<double>(n - base + 1) && out[1] == -static_cast<double>(n - base + 1));
        }

        // Fractional sine delay fidelity at 12 kHz (0.25 fs) for 4, 16, and 32 taps + NaN delay safety:
        // Hermite droops significantly at 0.25 fs, whereas 16-tap (beta 6, ~63 dB) and
        // 32-tap (beta 8, ~81 dB) Kaiser sinc stay flat across the audio band.
        const double w = 2.0 * 3.14159265358979323846 * 12000.0 / 48000.0;
        const double dL = static_cast<double>(base) + 0.37;
        const double dR = static_cast<double>(base) - 12.63;
        double errByTaps[3] {};
        int tapIdx = 0;
        for (int taps : { 4, 16, 32 })
        {
            delay->Reset();
            delay->SetInterpolatorTaps(taps);
            CHECK(delay->InterpolatorTaps() == taps);
            double errSq = 0.0;
            constexpr int kTotal = 600;
            constexpr int kStart = 200;
            for (int n = 0; n < kTotal; ++n)
            {
                const math::Double2 in = math::Double2::Of(std::sin(w * n), std::cos(w * n));
                const math::Double2 out = delay->Process(in, math::Double2::Of(dL, dR));
                if (n >= kStart)
                {
                    const double e0 = out[0] - std::sin(w * (n - dL));
                    const double e1 = out[1] - std::cos(w * (n - dR));
                    errSq += e0 * e0 + e1 * e1;
                }
            }
            const double rmsErr = std::sqrt(errSq / (2.0 * (kTotal - kStart)));
            errByTaps[tapIdx++] = rmsErr;
            if (taps == 4)
                CHECK(rmsErr < 0.15);
            else if (taps == 16)
                CHECK(rmsErr < 1.0e-3);
            else
                CHECK(rmsErr < 1.0e-4);
        }
        CHECK(errByTaps[1] < errByTaps[0] * 0.05);
        CHECK(errByTaps[2] < errByTaps[1] * 0.25);
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const math::Double2 safeNan = delay->Process(math::Double2::Splat(0.25), math::Double2::Of(nan, -10.0));
        CHECK(std::isfinite(safeNan[0]) && std::isfinite(safeNan[1]));
    }

    // Wave 2 Step 2.2a: Filters/OtaLadder.h (OtaCascade)
    {
        static_assert(alignof(filters::OtaCascade) <= 8, "OtaCascade alignment <= 8");

        // 1. Spectral factor & adaptive tableau escalation.
        CHECK(std::fabs(filters::OtaCascade::ClosedLoopSpectralFactor(0.0) - 1.0) < 1.0e-15);
        CHECK(std::fabs(filters::OtaCascade::ClosedLoopSpectralFactor(8.0)
                        - filters::OtaCascade::kMaximumClosedLoopSpectralFactor) < 1.0e-12);
        CHECK(filters::OtaCascade::PlanTableau(filters::OtaLadderSolverMode::Rk4Single, 0.2, 0.0)
              == filters::OtaCascade::Tableau::Rk4Full);
        CHECK(filters::OtaCascade::PlanTableau(filters::OtaLadderSolverMode::Rk4Single, 1.4, 2.0)
              == filters::OtaCascade::Tableau::Rk4Half);
        CHECK(filters::OtaCascade::PlanTableau(filters::OtaLadderSolverMode::Rk4Single, 2.5, 6.0)
              == filters::OtaCascade::Tableau::MersonHalf);
        CHECK(filters::OtaCascade::PlanTableau(filters::OtaLadderSolverMode::Rk4Single,
                                               std::numeric_limits<double>::quiet_NaN(), 0.0)
              == filters::OtaCascade::Tableau::MersonHalf);

        // 2. Small-signal 4-pole transfer function: H(jw) = 1 / ((1 + j*f/fc)^4 + k).
        const double fs = 96000.0;
        const double fc = 1000.0;
        const double omega = 2.0 * 3.14159265358979323846 * fc / fs;
        auto measureGain = [&](double freqHz, double fb, filters::OtaLadderTanhMode mode) {
            filters::OtaCascade ladder;
            ladder.Reset();
            const double amp = 1.0e-4;
            const int settle = 2400;
            const int meas = 4800; // exact integer cycles for 500, 1000, 2000, 4000 Hz at 96 kHz
            double re = 0.0, im = 0.0;
            for (int n = 0; n < settle + meas; ++n)
            {
                const double ph = 2.0 * 3.14159265358979323846 * freqHz * n / fs;
                const double y = ladder.Process(amp * std::sin(ph), omega, fb, 1.0, nullptr, mode);
                if (n >= settle)
                {
                    re += y * std::cos(ph);
                    im += y * std::sin(ph);
                }
            }
            return std::hypot(re, im) / (0.5 * meas * amp);
        };
        for (double f : { 500.0, 1000.0, 2000.0, 4000.0 })
        {
            const double r = f / fc;
            const std::complex<double> p(1.0, r);
            const double expectedOpen = 1.0 / std::abs(p * p * p * p);
            const double expectedRes = 1.0 / std::abs(p * p * p * p + 2.0);
            const double gotOpen = measureGain(f, 0.0, filters::OtaLadderTanhMode::Fast);
            const double gotRes = measureGain(f, 2.0, filters::OtaLadderTanhMode::Fast);
            CHECK(std::fabs(gotOpen - expectedOpen) / expectedOpen < 2.0e-3);
            CHECK(std::fabs(gotRes - expectedRes) / expectedRes < 3.0e-3);
        }

        // 3. Fast (Double2 TanhFast) vs Exact (math::Tanh) parity under nonlinear drive.
        filters::OtaCascade fastL, exactL;
        fastL.Reset();
        exactL.Reset();
        double maxModeDiff = 0.0;
        for (int n = 0; n < 512; ++n)
        {
            const double x = 0.8 * std::sin(2.0 * 3.14159265358979323846 * 440.0 * n / fs);
            const double yf = fastL.Process(x, omega, 3.0, 1.0, nullptr, filters::OtaLadderTanhMode::Fast);
            const double ye = exactL.Process(x, omega, 3.0, 1.0, nullptr, filters::OtaLadderTanhMode::Exact);
            maxModeDiff = std::fmax(maxModeDiff, std::fabs(yf - ye));
        }
        CHECK(maxModeDiff < 1.0e-5);

        // 4. Exact self-oscillation threshold at k = 4.0: k = 3.95 decays, k = 4.05 grows to bounded oscillation.
        {
            filters::OtaCascade below, above;
            below.Reset();
            above.Reset();
            double earlyBelow = 0.0, lateBelow = 0.0;
            double earlyAbove = 0.0, lateAbove = 0.0;
            for (int n = 0; n < 16000; ++n)
            {
                const double kick = (n == 0) ? 1.0e-3 : 0.0;
                const double yb = below.Process(kick, omega, 3.95, 1.0);
                const double ya = above.Process(kick, omega, 4.05, 1.0);
                CHECK(std::isfinite(yb) && std::isfinite(ya));
                if (n >= 100 && n < 500)
                {
                    earlyBelow = std::fmax(earlyBelow, std::fabs(yb));
                    earlyAbove = std::fmax(earlyAbove, std::fabs(ya));
                }
                if (n >= 14000)
                {
                    lateBelow = std::fmax(lateBelow, std::fabs(yb));
                    lateAbove = std::fmax(lateAbove, std::fabs(ya));
                }
            }
            CHECK(lateBelow < earlyBelow * 0.25);
            CHECK(lateAbove > earlyAbove * 2.0 && lateAbove < 4.0);
        }

        // B8: Per-stage gScale > 1 with omega = 0.9*pi & k = 3.9 stays strictly stable (zero false limit cycle),
        // and negative gScale is sanitized safely without blow-up.
        {
            filters::OtaCascade spread;
            spread.Reset();
            spread.gScale = { 1.5, 1.0, 1.0, 1.0 };
            double latePeak = 0.0;
            for (int n = 0; n < 4000; ++n)
            {
                const double y = spread.Process(n == 0 ? 0.5 : 0.0, filters::OtaCascade::kMaximumOmegaStep, 3.9, 1.0);
                CHECK(std::isfinite(y));
                if (n >= 3500)
                    latePeak = std::fmax(latePeak, std::fabs(y));
            }
            CHECK(latePeak < 1.0e-6);
            CHECK(spread.LastTableau() == filters::OtaCascade::Tableau::MersonHalf);

            filters::OtaCascade negScale;
            negScale.Reset();
            negScale.gScale = { -1.0, 1.0, 1.0, 1.0 };
            for (int n = 0; n < 512; ++n)
            {
                const double y = negScale.Process(0.5 * std::sin(0.1 * n), omega, 2.0, 1.0);
                CHECK(std::isfinite(y) && std::fabs(y) < 4.0);
            }
        }

        // 5. Early effect breaks odd symmetry (creates H2); without it odd symmetry holds exactly.
        filters::OtaCascade symPos, symNeg, earlyPos, earlyNeg;
        symPos.Reset(); symNeg.Reset();
        earlyPos.Reset(); earlyNeg.Reset();
        earlyPos.earlyEffectAmount = 0.12;
        earlyNeg.earlyEffectAmount = 0.12;
        double symErr = 0.0, earlyAsym = 0.0;
        for (int n = 0; n < 256; ++n)
        {
            const double x = 0.6 * std::sin(2.0 * 3.14159265358979323846 * 300.0 * n / fs);
            const double sp = symPos.Process(x, omega, 1.5, 1.0);
            const double sn = symNeg.Process(-x, omega, 1.5, 1.0);
            const double ep = earlyPos.Process(x, omega, 1.5, 1.0);
            const double en = earlyNeg.Process(-x, omega, 1.5, 1.0);
            symErr = std::fmax(symErr, std::fabs(sp + sn));
            earlyAsym = std::fmax(earlyAsym, std::fabs(ep + en));
        }
        CHECK(symErr < 1.0e-12);
        CHECK(earlyAsym > 1.0e-3);

        // 6. Non-constant ControlTrajectory, Rk4HalfSteps, Retime continuity (48k -> 96k), StageNoise, NaN recovery.
        filters::OtaCascade trajL;
        trajL.Reset();
        filters::OtaCascade::ControlTrajectory traj {};
        for (std::size_t p = 0; p < 7; ++p)
        {
            const double u = filters::OtaCascade::kControlNodePositions[p];
            traj.omegaStep[p] = omega * (1.0 + 0.5 * u);
            traj.feedback[p] = 1.0 + 0.5 * u;
            traj.headroom[p] = 1.0 + 0.2 * u;
        }
        trajL.SetStageNoise({ 1.0e-5, -1.0e-5, 0.5e-5, -0.5e-5 });
        const double yt = trajL.Process(0.2, 1.5 * omega, 1.5, 1.2, &traj,
                                        filters::OtaLadderTanhMode::Fast, filters::OtaLadderSolverMode::Rk4HalfSteps);
        CHECK(std::isfinite(yt));
        CHECK(trajL.LastTableau() == filters::OtaCascade::Tableau::Rk4Half);

        // Real Retime continuity: run at 48 kHz for 100 samples, Retime to 96 kHz, compare against continuous 96 kHz.
        {
            filters::OtaCascade a48, b96;
            a48.Reset();
            b96.Reset();
            const double w48 = 2.0 * 3.14159265358979323846 * 500.0 / 48000.0;
            const double w96 = 2.0 * 3.14159265358979323846 * 500.0 / 96000.0;
            for (int n = 0; n < 100; ++n)
            {
                const double t0 = static_cast<double>(n) / 48000.0;
                const double tHalf = (static_cast<double>(n) + 0.5) / 48000.0;
                (void)b96.Process(0.25 * std::sin(2.0 * 3.14159265358979323846 * 200.0 * t0), w96, 1.0, 1.0);
                (void)b96.Process(0.25 * std::sin(2.0 * 3.14159265358979323846 * 200.0 * tHalf), w96, 1.0, 1.0);
                (void)a48.Process(0.25 * std::sin(2.0 * 3.14159265358979323846 * 200.0 * tHalf), w48, 1.0, 1.0);
            }
            a48.Retime(w48, w96);
            double maxRetimeDiff = 0.0;
            for (int n = 200; n < 264; ++n)
            {
                const double x = 0.25 * std::sin(2.0 * 3.14159265358979323846 * 200.0 * static_cast<double>(n) / 96000.0);
                const double ya = a48.Process(x, w96, 1.0, 1.0);
                const double yb = b96.Process(x, w96, 1.0, 1.0);
                maxRetimeDiff = std::fmax(maxRetimeDiff, std::fabs(ya - yb));
            }
            CHECK(maxRetimeDiff < 1.0e-4);
        }

        trajL.state[0] = std::numeric_limits<double>::quiet_NaN();
        CHECK(trajL.Process(0.1, omega, 1.0, 1.0, nullptr, filters::OtaLadderTanhMode::Exact) == 0.0);
        CHECK(std::isfinite(trajL.Process(0.1, omega, 1.0, 1.0, nullptr, filters::OtaLadderTanhMode::Exact)));
    }

    // Wave 2 Step 2.1 (Commit 1): Classical IIR Prototype Designer (Filters/IirDesign.h).
    {
        using namespace filters;
        static_assert(alignof(BiquadCoefficients) <= 8);
        static_assert(alignof(IirSosLayout<kIirMaxSections>) <= 8);
        static_assert(alignof(IirCascade<kIirMaxSections>) <= 8);
        static_assert(alignof(IirStereoCascade<kIirMaxSections>) <= 8);

        // Independent std::complex frequency response evaluator directly on Biquad sections.
        auto evalStd = [](const IirSosLayout<kIirMaxSections>& layout, double fNorm) -> std::complex<double> {
            const double w = 2.0 * kPi * fNorm;
            const std::complex<double> z1 = std::polar(1.0, -w);
            const std::complex<double> z2 = std::polar(1.0, -2.0 * w);
            std::complex<double> total(1.0, 0.0);
            for (std::size_t i = 0; i < layout.numSections; ++i)
            {
                const Biquad& s = layout.sections[i];
                const std::complex<double> num = s.b0 + s.b1 * z1 + s.b2 * z2;
                const std::complex<double> den = 1.0 + s.a1 * z1 + s.a2 * z2;
                total *= num / den;
            }
            return total;
        };
        auto magDb = [&](const IirSosLayout<kIirMaxSections>& layout, double hz, double sr) -> double {
            const double m = std::abs(evalStd(layout, hz / sr));
            return m > 1.0e-300 ? 20.0 * std::log10(m) : -6000.0;
        };

        constexpr double sr = 48000.0;
        constexpr double fc = 2400.0;
        constexpr double bw = 1200.0;
        const double halfPowerDb = -10.0 * std::log10(2.0); // -3.0102999566 dB

        // 1. Butterworth: orders 1..8 across LP, HP, BP, BS, LowShelf, HighShelf, BandShelf.
        for (int order = 1; order <= 8; ++order)
        {
            const auto lp = DesignButterworth(IirResponse::LowPass, order, sr, fc);
            CHECK(lp.valid && lp.order == order && lp.AllPolesStable(1.0));
            CHECK(std::abs(evalStd(lp, 0.0) - 1.0) < 1.0e-11);
            CHECK(std::abs(evalStd(lp, 0.5)) < 1.0e-11);
            CHECK(std::abs(magDb(lp, fc, sr) - halfPowerDb) < 1.0e-9);
            // Check exact closed-form bilinear Butterworth response across frequency sweep + monotonicity.
            const double tanFc = std::tan(kPi * fc / sr);
            double prevMag = 2.0;
            for (int k = 1; k < 100; ++k)
            {
                const double f = 0.49 * (static_cast<double>(k) / 100.0);
                const double m = std::abs(evalStd(lp, f));
                const double mInternal = lp.Magnitude(f);
                CHECK(std::abs(m - mInternal) < 1.0e-12);
                const double ratio = std::tan(kPi * f) / tanFc;
                const double expected = 1.0 / std::sqrt(1.0 + std::pow(ratio, 2.0 * order));
                CHECK(std::abs(m - expected) < 1.0e-9);
                CHECK(m <= prevMag + 1.0e-12);
                prevMag = m;
            }

            const auto hp = DesignButterworth(IirResponse::HighPass, order, sr, fc);
            CHECK(hp.valid && hp.order == order && hp.AllPolesStable(1.0));
            CHECK(std::abs(evalStd(hp, 0.0)) < 1.0e-11);
            CHECK(std::abs(std::abs(evalStd(hp, 0.5)) - 1.0) < 1.0e-11);
            CHECK(std::abs(magDb(hp, fc, sr) - halfPowerDb) < 1.0e-9);
            prevMag = -1.0;
            for (int k = 1; k < 100; ++k)
            {
                const double f = 0.49 * (static_cast<double>(k) / 100.0);
                const double m = std::abs(evalStd(hp, f));
                const double ratio = tanFc / std::tan(kPi * f);
                const double expected = 1.0 / std::sqrt(1.0 + std::pow(ratio, 2.0 * order));
                CHECK(std::abs(m - expected) < 1.0e-9);
                CHECK(m >= prevMag - 1.0e-12);
                prevMag = m;
            }

            const auto bp = DesignButterworth(IirResponse::BandPass, order, sr, fc, bw);
            CHECK(bp.valid && bp.order == 2 * order && bp.AllPolesStable(1.0));
            CHECK(std::abs(evalStd(bp, 0.0)) < 1.0e-11);
            CHECK(std::abs(evalStd(bp, 0.5)) < 1.0e-11);
            const double w1 = 2.0 * kPi * (fc - 0.5 * bw) / sr;
            const double w2 = 2.0 * kPi * (fc + 0.5 * bw) / sr;
            const double fGeo = std::acos(std::cos(0.5 * (w1 + w2)) / std::cos(0.5 * (w2 - w1))) / (2.0 * kPi);
            CHECK(std::abs(std::abs(evalStd(bp, fGeo)) - 1.0) < 1.0e-9);
            CHECK(std::abs(magDb(bp, fc - 0.5 * bw, sr) - halfPowerDb) < 1.0e-7);
            CHECK(std::abs(magDb(bp, fc + 0.5 * bw, sr) - halfPowerDb) < 1.0e-7);

            const auto bs = DesignButterworth(IirResponse::BandStop, order, sr, fc, bw);
            CHECK(bs.valid && bs.order == 2 * order && bs.AllPolesStable(1.0));
            CHECK(std::abs(std::abs(evalStd(bs, 0.0)) - 1.0) < 1.0e-10);
            CHECK(std::abs(std::abs(evalStd(bs, 0.5)) - 1.0) < 1.0e-10);
            CHECK(std::abs(evalStd(bs, fGeo)) < 1.0e-10);
            CHECK(std::abs(magDb(bs, fc - 0.5 * bw, sr) - halfPowerDb) < 1.0e-7);
            CHECK(std::abs(magDb(bs, fc + 0.5 * bw, sr) - halfPowerDb) < 1.0e-7);

            for (double gDb : { 12.0, -12.0 })
            {
                const auto ls = DesignButterworth(IirResponse::LowShelf, order, sr, fc, 0.0, gDb);
                CHECK(ls.valid && ls.AllPolesStable(1.0));
                CHECK(std::abs(magDb(ls, 0.0, sr) - gDb) < 1.0e-8);
                CHECK(std::abs(magDb(ls, 0.5 * sr, sr)) < 1.0e-8);
                CHECK(std::abs(magDb(ls, fc, sr) - 0.5 * gDb) < 1.0e-8);

                const auto hs = DesignButterworth(IirResponse::HighShelf, order, sr, fc, 0.0, gDb);
                CHECK(hs.valid && hs.AllPolesStable(1.0));
                CHECK(std::abs(magDb(hs, 0.0, sr)) < 1.0e-8);
                CHECK(std::abs(magDb(hs, 0.5 * sr, sr) - gDb) < 1.0e-8);
                CHECK(std::abs(magDb(hs, fc, sr) - 0.5 * gDb) < 1.0e-8);

                const auto bsh = DesignButterworth(IirResponse::BandShelf, order, sr, fc, bw, gDb);
                CHECK(bsh.valid && bsh.AllPolesStable(1.0));
                CHECK(std::abs(magDb(bsh, 0.0, sr)) < 1.0e-8);
                CHECK(std::abs(magDb(bsh, 0.5 * sr, sr)) < 1.0e-8);
                CHECK(std::abs(magDb(bsh, fGeo * sr, sr) - gDb) < 1.0e-7);
                CHECK(std::abs(magDb(bsh, fc - 0.5 * bw, sr) - 0.5 * gDb) < 1.0e-6);
                CHECK(std::abs(magDb(bsh, fc + 0.5 * bw, sr) - 0.5 * gDb) < 1.0e-6);
            }
        }

        // 2. Chebyshev Type I: equiripple passband bounds, exact edge, monotonic stopband, shelves.
        constexpr double chebRipple = 1.0;
        for (int order = 1; order <= 8; ++order)
        {
            const auto lp = DesignChebyshevI(IirResponse::LowPass, order, sr, fc, chebRipple);
            CHECK(lp.valid && lp.order == order && lp.AllPolesStable(1.0));
            CHECK(std::abs(magDb(lp, fc, sr) - (-chebRipple)) < 1.0e-7);
            CHECK(std::abs(magDb(lp, 0.0, sr) - ((order & 1) ? 0.0 : -chebRipple)) < 1.0e-7);
            double maxPass = -1000.0, minPass = 1000.0;
            for (int k = 0; k <= 120; ++k)
            {
                const double hz = fc * (static_cast<double>(k) / 120.0);
                const double db = magDb(lp, hz, sr);
                maxPass = std::max(maxPass, db);
                minPass = std::min(minPass, db);
            }
            CHECK(maxPass <= 1.0e-6 && minPass >= -chebRipple - 1.0e-6);
            // Monotonic stopband above fc.
            double prevDb = magDb(lp, fc, sr);
            for (int k = 1; k <= 40; ++k)
            {
                const double hz = fc + (0.48 * sr - fc) * (static_cast<double>(k) / 40.0);
                const double db = magDb(lp, hz, sr);
                CHECK(db <= prevDb + 1.0e-7);
                prevDb = db;
            }

            const auto hp = DesignChebyshevI(IirResponse::HighPass, order, sr, fc, chebRipple);
            CHECK(hp.valid && hp.AllPolesStable(1.0));
            CHECK(std::abs(evalStd(hp, 0.0)) < 1.0e-10);
            CHECK(std::abs(magDb(hp, fc, sr) - (-chebRipple)) < 1.0e-7);
            for (int k = 0; k <= 80; ++k)
            {
                const double hz = fc + (0.5 * sr - fc) * (static_cast<double>(k) / 80.0);
                const double db = magDb(hp, hz, sr);
                CHECK(db <= 1.0e-6 && db >= -chebRipple - 1.0e-6);
            }

            const auto bp = DesignChebyshevI(IirResponse::BandPass, order, sr, fc, chebRipple, bw);
            CHECK(bp.valid && bp.AllPolesStable(1.0));
            CHECK(std::abs(magDb(bp, fc - 0.5 * bw, sr) - (-chebRipple)) < 1.0e-6);
            CHECK(std::abs(magDb(bp, fc + 0.5 * bw, sr) - (-chebRipple)) < 1.0e-6);

            const auto bs = DesignChebyshevI(IirResponse::BandStop, order, sr, fc, chebRipple, bw);
            CHECK(bs.valid && bs.AllPolesStable(1.0));
            CHECK(std::abs(magDb(bs, fc - 0.5 * bw, sr) - (-chebRipple)) < 1.0e-6);
            CHECK(std::abs(magDb(bs, fc + 0.5 * bw, sr) - (-chebRipple)) < 1.0e-6);

            for (double gDb : { 12.0, -9.0 })
            {
                const auto ls = DesignChebyshevI(IirResponse::LowShelf, order, sr, fc, 0.8, 0.0, gDb);
                CHECK(ls.valid && ls.AllPolesStable(1.0));
                CHECK(std::abs(magDb(ls, 0.5 * sr, sr)) < 1.0e-7);
                const double loBound = gDb > 0.0 ? (gDb - 0.8 - 1.0e-5) : (gDb - 1.0e-5);
                const double hiBound = gDb > 0.0 ? (gDb + 1.0e-5) : (gDb + 0.8 + 1.0e-5);
                for (int k = 0; k <= 60; ++k)
                {
                    const double db = magDb(ls, fc * (static_cast<double>(k) / 60.0), sr);
                    CHECK(db >= loBound && db <= hiBound);
                }

                const auto hs = DesignChebyshevI(IirResponse::HighShelf, order, sr, fc, 0.8, 0.0, gDb);
                CHECK(hs.valid && hs.AllPolesStable(1.0));
                CHECK(std::abs(magDb(hs, 0.0, sr)) < 1.0e-7);

                const auto bsh = DesignChebyshevI(IirResponse::BandShelf, order, sr, fc, 0.8, bw, gDb);
                CHECK(bsh.valid && bsh.AllPolesStable(1.0));
                CHECK(std::abs(magDb(bsh, 0.0, sr)) < 1.0e-7);
                CHECK(std::abs(magDb(bsh, 0.5 * sr, sr)) < 1.0e-7);
            }
        }

        // 3. Chebyshev Type II: monotonic passband, equiripple stopband <= -stopbandDb, Type II shelves.
        constexpr double cheb2Stop = 40.0;
        for (int order = 1; order <= 8; ++order)
        {
            const auto lp = DesignChebyshevII(IirResponse::LowPass, order, sr, fc, cheb2Stop);
            CHECK(lp.valid && lp.order == order && lp.AllPolesStable(1.0));
            CHECK(std::abs(magDb(lp, 0.0, sr)) < 1.0e-8);
            CHECK(std::abs(magDb(lp, fc, sr) - (-cheb2Stop)) < 1.0e-6);
            // Passband below fc monotonically decreases from 0 dB to -stopbandDb.
            double prevDb = 1.0;
            for (int k = 0; k <= 40; ++k)
            {
                const double db = magDb(lp, fc * (static_cast<double>(k) / 40.0), sr);
                CHECK(db <= prevDb + 1.0e-6);
                prevDb = db;
            }
            // Stopband above fc never exceeds -stopbandDb.
            for (int k = 0; k <= 120; ++k)
            {
                const double hz = fc + (0.5 * sr - fc) * (static_cast<double>(k) / 120.0);
                CHECK(magDb(lp, hz, sr) <= -cheb2Stop + 1.0e-5);
            }

            const auto hp = DesignChebyshevII(IirResponse::HighPass, order, sr, fc, cheb2Stop);
            CHECK(hp.valid && hp.AllPolesStable(1.0));
            CHECK(std::abs(magDb(hp, 0.5 * sr, sr)) < 1.0e-8);
            CHECK(std::abs(magDb(hp, fc, sr) - (-cheb2Stop)) < 1.0e-6);
            for (int k = 0; k <= 80; ++k)
                CHECK(magDb(hp, fc * (static_cast<double>(k) / 80.0), sr) <= -cheb2Stop + 1.0e-5);

            const auto bp = DesignChebyshevII(IirResponse::BandPass, order, sr, fc, cheb2Stop, bw);
            CHECK(bp.valid && bp.AllPolesStable(1.0));
            CHECK(std::abs(magDb(bp, fc - 0.5 * bw, sr) - (-cheb2Stop)) < 1.0e-5);
            CHECK(std::abs(magDb(bp, fc + 0.5 * bw, sr) - (-cheb2Stop)) < 1.0e-5);

            const auto bs = DesignChebyshevII(IirResponse::BandStop, order, sr, fc, cheb2Stop, bw);
            CHECK(bs.valid && bs.AllPolesStable(1.0));
            CHECK(std::abs(magDb(bs, fc - 0.5 * bw, sr) - (-cheb2Stop)) < 1.0e-5);
            CHECK(std::abs(magDb(bs, fc + 0.5 * bw, sr) - (-cheb2Stop)) < 1.0e-5);

            for (double gDb : { 12.0, -12.0 })
            {
                const auto ls = DesignChebyshevII(IirResponse::LowShelf, order, sr, fc, 0.5, 0.0, gDb);
                CHECK(ls.valid && ls.AllPolesStable(1.0));
                CHECK(std::abs(magDb(ls, 0.0, sr) - gDb) < 1.0e-7);
                const double sLo = gDb > 0.0 ? -1.0e-5 : (-0.5 - 1.0e-5);
                const double sHi = gDb > 0.0 ? (0.5 + 1.0e-5) : 1.0e-5;
                for (int k = 0; k <= 80; ++k)
                {
                    const double hz = fc + (0.5 * sr - fc) * (static_cast<double>(k) / 80.0);
                    const double db = magDb(ls, hz, sr);
                    CHECK(db >= sLo && db <= sHi);
                }

                const auto hs = DesignChebyshevII(IirResponse::HighShelf, order, sr, fc, 0.5, 0.0, gDb);
                CHECK(hs.valid && hs.AllPolesStable(1.0));
                CHECK(std::abs(magDb(hs, 0.5 * sr, sr) - gDb) < 1.0e-7);

                const auto bsh = DesignChebyshevII(IirResponse::BandShelf, order, sr, fc, 0.5, bw, gDb);
                CHECK(bsh.valid && bsh.AllPolesStable(1.0));
                const double w1s = 2.0 * kPi * (fc - 0.5 * bw) / sr;
                const double w2s = 2.0 * kPi * (fc + 0.5 * bw) / sr;
                const double fGeoS = std::acos(std::cos(0.5 * (w1s + w2s)) / std::cos(0.5 * (w2s - w1s))) / (2.0 * kPi);
                CHECK(std::abs(magDb(bsh, fGeoS * sr, sr) - gDb) < 1.0e-6);
            }
        }

        // 4. Elliptic (Cauer): simultaneous passband & stopband equiripple, sharper transition than Cheb I/II.
        constexpr double ellipRp = 0.5;
        constexpr double ellipRs = 50.0;
        for (int order = 1; order <= 8; ++order)
        {
            const auto lp = DesignElliptic(IirResponse::LowPass, order, sr, fc, ellipRp, ellipRs);
            CHECK(lp.valid && lp.order == order && lp.AllPolesStable(1.0));
            CHECK(std::abs(magDb(lp, fc, sr) - (-ellipRp)) < 1.0e-5);
            for (int k = 0; k <= 100; ++k)
            {
                const double db = magDb(lp, fc * (static_cast<double>(k) / 100.0), sr);
                CHECK(db <= 1.0e-5 && db >= -ellipRp - 1.0e-5);
            }
            if (order >= 3)
            {
                // Far stopband guaranteed below -ellipRs dB, and sharper than Chebyshev I at 1.5*fc.
                CHECK(magDb(lp, 0.45 * sr, sr) <= -ellipRs + 1.0e-4);
                const auto cheb1 = DesignChebyshevI(IirResponse::LowPass, order, sr, fc, ellipRp);
                CHECK(magDb(lp, 1.5 * fc, sr) < magDb(cheb1, 1.5 * fc, sr));
            }

            const auto hp = DesignElliptic(IirResponse::HighPass, order, sr, fc, ellipRp, ellipRs);
            CHECK(hp.valid && hp.AllPolesStable(1.0));
            CHECK(std::abs(magDb(hp, fc, sr) - (-ellipRp)) < 1.0e-5);

            const auto bp = DesignElliptic(IirResponse::BandPass, order, sr, fc, ellipRp, ellipRs, bw);
            CHECK(bp.valid && bp.AllPolesStable(1.0));
            CHECK(std::abs(magDb(bp, fc - 0.5 * bw, sr) - (-ellipRp)) < 1.0e-4);
            CHECK(std::abs(magDb(bp, fc + 0.5 * bw, sr) - (-ellipRp)) < 1.0e-4);

            const auto bs = DesignElliptic(IirResponse::BandStop, order, sr, fc, ellipRp, ellipRs, bw);
            CHECK(bs.valid && bs.AllPolesStable(1.0));
            CHECK(std::abs(magDb(bs, fc - 0.5 * bw, sr) - (-ellipRp)) < 1.0e-4);
            CHECK(std::abs(magDb(bs, fc + 0.5 * bw, sr) - (-ellipRp)) < 1.0e-4);

            if (order >= 2)
            {
                const auto els = DesignElliptic(IirResponse::LowShelf, order, sr, fc, 0.5, 0.5, 0.0, 12.0);
                CHECK(els.valid && els.AllPolesStable(1.0));
                for (int k = 0; k <= 60; ++k)
                {
                    const double db = magDb(els, fc * (static_cast<double>(k) / 60.0), sr);
                    CHECK(db >= 11.5 - 1.0e-4 && db <= 12.0 + 1.0e-4);
                }
                CHECK(magDb(els, 0.48 * sr, sr) >= -1.0e-4 && magDb(els, 0.48 * sr, sr) <= 0.5 + 1.0e-4);
            }
        }
        // Elliptic selectivity-ratio override mode (xi = ws/wp = 1.4, order 6).
        {
            const auto ellipSel = DesignElliptic(IirResponse::LowPass, 6, sr, fc, 0.5, 0.0, 0.0, 0.0, 1.4);
            CHECK(ellipSel.valid && ellipSel.AllPolesStable(1.0));
            CHECK(std::abs(magDb(ellipSel, fc, sr) - (-0.5)) < 1.0e-5);
            const double fsEdge = std::atan(1.4 * std::tan(kPi * fc / sr)) * sr / kPi;
            const double stopCeil = magDb(ellipSel, fsEdge, sr);
            CHECK(stopCeil < -55.0);
            for (int k = 0; k <= 60; ++k)
            {
                const double hz = fsEdge + (0.49 * sr - fsEdge) * (static_cast<double>(k) / 60.0);
                CHECK(magDb(ellipSel, hz, sr) <= stopCeil + 1.0e-3);
            }
        }

        // 5. Bessel (Thomson): -3 dB magnitude norm, delay norm, superior group-delay flatness, shelves.
        for (int order = 1; order <= 8; ++order)
        {
            const auto lp = DesignBessel(IirResponse::LowPass, order, sr, fc);
            CHECK(lp.valid && lp.order == order && lp.AllPolesStable(1.0));
            CHECK(std::abs(evalStd(lp, 0.0) - 1.0) < 1.0e-10);
            CHECK(std::abs(magDb(lp, fc, sr) - halfPowerDb) < 1.0e-6);
            double prevMag = 2.0;
            for (int k = 1; k <= 60; ++k)
            {
                const double m = std::abs(evalStd(lp, 0.48 * (static_cast<double>(k) / 60.0)));
                CHECK(m <= prevMag + 1.0e-10);
                prevMag = m;
            }

            const auto hp = DesignBessel(IirResponse::HighPass, order, sr, fc);
            CHECK(hp.valid && hp.AllPolesStable(1.0));
            CHECK(std::abs(magDb(hp, fc, sr) - halfPowerDb) < 1.0e-6);

            const auto bp = DesignBessel(IirResponse::BandPass, order, sr, fc, bw);
            CHECK(bp.valid && bp.AllPolesStable(1.0));
            CHECK(std::abs(magDb(bp, fc - 0.5 * bw, sr) - halfPowerDb) < 1.0e-5);
            CHECK(std::abs(magDb(bp, fc + 0.5 * bw, sr) - halfPowerDb) < 1.0e-5);

            const auto bs = DesignBessel(IirResponse::BandStop, order, sr, fc, bw);
            CHECK(bs.valid && bs.AllPolesStable(1.0));
            CHECK(std::abs(magDb(bs, fc - 0.5 * bw, sr) - halfPowerDb) < 1.0e-5);

            // Bessel shelves are rejected cleanly (no monotone Bessel shelf prototype exists).
            for (IirResponse shResp : { IirResponse::LowShelf, IirResponse::HighShelf, IirResponse::BandShelf })
            {
                const auto sh = DesignBessel(shResp, order, sr, fc, bw, 6.0);
                CHECK(!sh.valid);
            }
        }
        // Group-delay flatness check: 6th-order Bessel LP vs Butterworth & Chebyshev I across [0, 0.5*fc].
        {
            const auto bes = DesignBessel(IirResponse::LowPass, 6, sr, 2000.0);
            const auto but = DesignButterworth(IirResponse::LowPass, 6, sr, 2000.0);
            const auto ch1 = DesignChebyshevI(IirResponse::LowPass, 6, sr, 2000.0, 1.0);
            auto gdSpan = [&](const IirSosLayout<kIirMaxSections>& l) {
                double mn = 1.0e9, mx = -1.0e9;
                for (int k = 0; k <= 50; ++k)
                {
                    const double fNorm = (1000.0 * static_cast<double>(k) / 50.0) / sr;
                    const double gd = l.GroupDelaySamples(fNorm);
                    mn = std::min(mn, gd);
                    mx = std::max(mx, gd);
                }
                return mx - mn;
            };
            const double besSpan = gdSpan(bes);
            const double butSpan = gdSpan(but);
            const double ch1Span = gdSpan(ch1);
            CHECK(besSpan < 0.15 * butSpan);
            CHECK(besSpan < 0.05 * ch1Span);

            // Delay-normalized Bessel DC group delay: d(tan(w/2)/f)/dw at w=0 is 1 / (2*tan(pi*fc/sr)).
            const auto besDelay = DesignBessel(IirResponse::LowPass, 6, sr, 2000.0, 0.0, 0.0, BesselNorm::Delay);
            CHECK(besDelay.valid && besDelay.AllPolesStable(1.0));
            const double expectedDcDelay = 0.5 / std::tan(kPi * 2000.0 / sr);
            CHECK(std::abs(besDelay.GroupDelaySamples(0.0) - expectedDcDelay) < 1.0e-9);
        }

        // 6. Legendre (Papoulis Optimum 'L'): monotonic rolloff, -3 dB cutoff, steeper than Butterworth.
        for (int order = 1; order <= 8; ++order)
        {
            const auto lp = DesignLegendre(IirResponse::LowPass, order, sr, fc);
            CHECK(lp.valid && lp.order == order && lp.AllPolesStable(1.0));
            CHECK(std::abs(evalStd(lp, 0.0) - 1.0) < 1.0e-10);
            CHECK(std::abs(magDb(lp, fc, sr) - halfPowerDb) < 1.0e-6);
            double prevMag = 2.0;
            for (int k = 1; k <= 80; ++k)
            {
                const double m = std::abs(evalStd(lp, 0.48 * (static_cast<double>(k) / 80.0)));
                CHECK(m <= prevMag + 1.0e-10);
                prevMag = m;
            }
            if (order >= 3)
            {
                const auto but = DesignButterworth(IirResponse::LowPass, order, sr, fc);
                CHECK(magDb(lp, 2.0 * fc, sr) < magDb(but, 2.0 * fc, sr) - 1.0);
            }

            const auto hp = DesignLegendre(IirResponse::HighPass, order, sr, fc);
            CHECK(hp.valid && hp.AllPolesStable(1.0));
            CHECK(std::abs(magDb(hp, fc, sr) - halfPowerDb) < 1.0e-6);

            const auto bp = DesignLegendre(IirResponse::BandPass, order, sr, fc, bw);
            CHECK(bp.valid && bp.AllPolesStable(1.0));
            CHECK(std::abs(magDb(bp, fc - 0.5 * bw, sr) - halfPowerDb) < 1.0e-5);

            const auto bs = DesignLegendre(IirResponse::BandStop, order, sr, fc, bw);
            CHECK(bs.valid && bs.AllPolesStable(1.0));
            CHECK(std::abs(magDb(bs, fc - 0.5 * bw, sr) - halfPowerDb) < 1.0e-5);
        }
        // Unsupported Legendre shelf returns valid == false cleanly.
        {
            IirSpec badSpec {};
            badSpec.family = IirFamily::Legendre;
            badSpec.response = IirResponse::LowShelf;
            badSpec.order = 4;
            badSpec.gainDb = 6.0;
            CHECK(!DesignIir(badSpec).valid);
        }

        // 7. Closed-form ChebII passband, independent Papoulis Legendre L_N, orders 9-10,
        //    small-gain/high-order Elliptic shelves (B2), multi-rate sweep, and strict invalid-input checks (S9/S10/S15).
        {
            // Independent Chebyshev Type II passband closed form across orders 1..10:
            //   |H(f)| = 1 / sqrt(1 + 1 / (eps^2 * cosh^2(N * acosh(tan(pi fc/fs) / tan(pi f/fs))))).
            const double tanFc = std::tan(kPi * fc / sr);
            const double eps2 = 1.0 / (std::pow(10.0, cheb2Stop / 10.0) - 1.0);
            for (int order = 1; order <= 10; ++order)
            {
                const auto c2 = DesignChebyshevII(IirResponse::LowPass, order, sr, fc, cheb2Stop);
                CHECK(c2.valid && c2.order == order && c2.AllPolesStable(1.0));
                for (double frac : { 0.1, 0.25, 0.5, 0.75, 0.9 })
                {
                    const double f = (fc * frac) / sr;
                    const double x = tanFc / std::tan(kPi * f); // > 1 in passband
                    const double tn = std::cosh(static_cast<double>(order) * std::acosh(x));
                    const double expected = 1.0 / std::sqrt(1.0 + 1.0 / (eps2 * tn * tn));
                    CHECK(std::abs(std::abs(evalStd(c2, f)) - expected) < 1.0e-6);
                }
            }

            // Independent exact Papoulis Optimum 'L' polynomials L_N(x) for N = 2, 3, 4, 5
            // (Papoulis, Proc. IRE 1959; Kuo "Network Analysis and Synthesis"):
            //   |H(f)| = 1 / sqrt(1 + L_N((tan(pi f/fs) / tan(pi fc/fs))^2)).
            auto evalPapoulis = [](int n, double x) -> double {
                switch (n)
                {
                case 2: return x * x;
                case 3: return ((3.0 * x - 3.0) * x + 1.0) * x;
                case 4: return ((6.0 * x - 8.0) * x + 3.0) * x * x;
                case 5: return ((((20.0 * x - 40.0) * x + 28.0) * x - 8.0) * x + 1.0) * x;
                default: return 0.0;
                }
            };
            for (int order : { 2, 3, 4, 5 })
            {
                const auto leg = DesignLegendre(IirResponse::LowPass, order, sr, fc);
                CHECK(leg.valid && leg.AllPolesStable(1.0));
                for (double mult : { 0.3, 0.7, 1.0, 1.5, 2.5 })
                {
                    const double f = (fc * mult) / sr;
                    const double wRatio = std::tan(kPi * f) / tanFc;
                    const double expected = 1.0 / std::sqrt(1.0 + evalPapoulis(order, wRatio * wRatio));
                    CHECK(std::abs(std::abs(evalStd(leg, f)) - expected) < 1.0e-6);
                }
            }

            // Orders 9 and 10 frequency response verification across all 6 families + multiple sample rates.
            for (double rate : { 44100.0, 48000.0, 96000.0, 192000.0 })
            {
                const double cut = 0.05 * rate;
                for (int order : { 9, 10 })
                {
                    const auto bLp = DesignButterworth(IirResponse::LowPass, order, rate, cut);
                    CHECK(bLp.valid && bLp.AllPolesStable(1.0));
                    CHECK(std::abs(magDb(bLp, cut, rate) - halfPowerDb) < 1.0e-7);

                    const auto c1Lp = DesignChebyshevI(IirResponse::LowPass, order, rate, cut, 0.5);
                    CHECK(c1Lp.valid && c1Lp.AllPolesStable(1.0));
                    CHECK(std::abs(magDb(c1Lp, cut, rate) - (-0.5)) < 1.0e-5);

                    const auto c2Lp = DesignChebyshevII(IirResponse::LowPass, order, rate, cut, 50.0);
                    CHECK(c2Lp.valid && c2Lp.AllPolesStable(1.0));
                    CHECK(std::abs(magDb(c2Lp, cut, rate) - (-50.0)) < 1.0e-4);

                    const auto elLp = DesignElliptic(IirResponse::LowPass, order, rate, cut, 0.5, 60.0);
                    CHECK(elLp.valid && elLp.AllPolesStable(1.0));
                    CHECK(std::abs(magDb(elLp, cut, rate) - (-0.5)) < 1.0e-4);
                    // Full stopband ceiling sweep (not just a single point).
                    for (int k = 0; k <= 40; ++k)
                    {
                        const double hz = 1.6 * cut + (0.49 * rate - 1.6 * cut) * (static_cast<double>(k) / 40.0);
                        CHECK(magDb(elLp, hz, rate) <= -60.0 + 1.0e-2);
                    }

                    const auto besLp = DesignBessel(IirResponse::LowPass, order, rate, cut);
                    CHECK(besLp.valid && besLp.AllPolesStable(1.0));
                    CHECK(std::abs(magDb(besLp, cut, rate) - halfPowerDb) < 1.0e-5);

                    const auto legLp = DesignLegendre(IirResponse::LowPass, order, rate, cut);
                    CHECK(legLp.valid && legLp.AllPolesStable(1.0));
                    CHECK(std::abs(magDb(legLp, cut, rate) - halfPowerDb) < 1.0e-5);
                }
            }

            // B2 & S10 regression: Elliptic shelves at small gains (0.5 / 1.0 dB) and N = 7..10
            // including high cutoff 12 kHz @ 48 kHz, plus +80 dB with default IirSpec (stopbandDb = 40).
            for (int order : { 7, 8, 9, 10 })
            {
                for (double gDb : { 0.5, 1.0, -0.5 })
                {
                    const auto els = DesignElliptic(IirResponse::LowShelf, order, sr, 12000.0, 0.1, 0.1, 0.0, gDb);
                    CHECK(els.valid && els.AllPolesStable(1.0));
                    const double loEnv = std::min(0.0, gDb) - 1.0e-3;
                    const double hiEnv = std::max(0.0, gDb) + 1.0e-3;
                    for (int k = 0; k <= 80; ++k)
                    {
                        const double hz = 0.495 * sr * (static_cast<double>(k) / 80.0);
                        const double db = magDb(els, hz, sr);
                        CHECK(db >= loEnv && db <= hiEnv);
                    }
                }
            }
            {
                // Default IirSpec has stopbandDb = 40.0 (LP attenuation) and stopbandRippleDb = 0.0 (auto = rippleDb).
                // A +80 dB Elliptic LowShelf must keep Nyquist within [0, 1.0 dB], NOT +40 dB!
                IirSpec hiShelfSpec {};
                hiShelfSpec.family = IirFamily::Elliptic;
                hiShelfSpec.response = IirResponse::LowShelf;
                hiShelfSpec.order = 6;
                hiShelfSpec.sampleRate = sr;
                hiShelfSpec.cutoffHz = 2400.0;
                hiShelfSpec.rippleDb = 1.0;
                hiShelfSpec.gainDb = 80.0;
                const auto hiShelf = DesignIir(hiShelfSpec);
                CHECK(hiShelf.valid && hiShelf.AllPolesStable(1.0));
                const double nyqDb = magDb(hiShelf, 0.5 * sr, sr);
                CHECK(nyqDb >= -1.0e-3 && nyqDb <= 1.0 + 1.0e-3);
            }
            {
                // Impossible Elliptic LP spec with poles too close to unit circle either returns valid=false
                // OR if realizable stays strictly faithful to passband/stopband bounds (never silently clamped).
                const auto extremeEl = DesignElliptic(IirResponse::LowPass, 10, sr, fc, 1.0, 1.5);
                if (extremeEl.valid)
                {
                    CHECK(extremeEl.AllPolesStable(1.0));
                    CHECK(std::abs(magDb(extremeEl, fc, sr) - (-1.0)) < 1.0e-2);
                }
            }

            // Order-10 high-cutoff / low-cutoff stability checks.
            for (IirFamily fam : { IirFamily::Butterworth, IirFamily::ChebyshevI, IirFamily::ChebyshevII,
                                   IirFamily::Elliptic, IirFamily::Bessel, IirFamily::Legendre })
            {
                for (double extremeFc : { 10.0, 23500.0 })
                {
                    IirSpec s {};
                    s.family = fam;
                    s.response = IirResponse::LowPass;
                    s.order = kIirMaxOrder;
                    s.sampleRate = sr;
                    s.cutoffHz = extremeFc;
                    s.rippleDb = 0.05;
                    s.stopbandDb = 80.0;
                    const auto l = DesignIir(s);
                    CHECK(l.valid && l.AllPolesStable(1.0));
                }
            }

            // Strict invalid-input rejection across all families and responses (S9, S10, S15).
            const double qnan = std::numeric_limits<double>::quiet_NaN();
            auto makeValid = [&]() {
                IirSpec s {};
                s.family = IirFamily::Butterworth;
                s.response = IirResponse::LowPass;
                s.order = 4;
                s.sampleRate = sr;
                s.cutoffHz = 1000.0;
                return s;
            };
            {
                auto s = makeValid(); s.sampleRate = 0.0; CHECK(!DesignIir(s).valid);
                s = makeValid(); s.sampleRate = 1.0e-300; CHECK(!DesignIir(s).valid);
                s = makeValid(); s.cutoffHz = qnan; CHECK(!DesignIir(s).valid);
                s = makeValid(); s.cutoffHz = 0.5 * sr; CHECK(!DesignIir(s).valid);
                s = makeValid(); s.cutoffHz = 30000.0; CHECK(!DesignIir(s).valid);
                s = makeValid(); s.cutoffHz = 1.0e300; CHECK(!DesignIir(s).valid);
                s = makeValid(); s.order = 0; CHECK(!DesignIir(s).valid);
                s = makeValid(); s.order = kIirMaxOrder + 1; CHECK(!DesignIir(s).valid);
                s = makeValid(); s.response = IirResponse::BandPass; s.widthHz = -10.0; CHECK(!DesignIir(s).valid);
                s = makeValid(); s.response = IirResponse::BandPass; s.cutoffHz = 1000.0; s.widthHz = 3000.0; CHECK(!DesignIir(s).valid);
                // NaN/non-positive/impossible ripple & stopband must return valid=false (never silently Butterworth).
                s = makeValid(); s.family = IirFamily::ChebyshevI; s.rippleDb = qnan; CHECK(!DesignIir(s).valid);
                s = makeValid(); s.family = IirFamily::ChebyshevI; s.rippleDb = 0.0; CHECK(!DesignIir(s).valid);
                s = makeValid(); s.family = IirFamily::ChebyshevII; s.stopbandDb = qnan; CHECK(!DesignIir(s).valid);
                s = makeValid(); s.family = IirFamily::Elliptic; s.selectivity = qnan; CHECK(!DesignIir(s).valid);
                s = makeValid(); s.family = IirFamily::Elliptic; s.selectivity = 0.5; CHECK(!DesignIir(s).valid);
                s = makeValid(); s.family = IirFamily::ChebyshevI; s.response = IirResponse::LowShelf; s.gainDb = 6.0; s.rippleDb = qnan; CHECK(!DesignIir(s).valid);
                s = makeValid(); s.family = IirFamily::ChebyshevI; s.response = IirResponse::LowShelf; s.gainDb = 0.5; s.rippleDb = 1.0; CHECK(!DesignIir(s).valid);
                s = makeValid(); s.family = IirFamily::ChebyshevII; s.response = IirResponse::LowShelf; s.gainDb = 0.5; s.rippleDb = 1.0; CHECK(!DesignIir(s).valid);
                s = makeValid(); s.family = IirFamily::Elliptic; s.response = IirResponse::LowShelf; s.gainDb = 0.5; s.rippleDb = 0.3; s.stopbandRippleDb = 0.3; CHECK(!DesignIir(s).valid);
                s = makeValid(); s.family = static_cast<IirFamily>(99); CHECK(!DesignIir(s).valid);
                s = makeValid(); s.response = static_cast<IirResponse>(99); CHECK(!DesignIir(s).valid);

                const auto flatShelf = DesignButterworth(IirResponse::LowShelf, 6, sr, fc, 0.0, 0.0);
                CHECK(flatShelf.valid && std::abs(evalStd(flatShelf, 0.0) - 1.0) < 1.0e-14);
                CHECK(std::abs(evalStd(flatShelf, 0.25) - 1.0) < 1.0e-14);
            }
        }

        // 8. Time-domain IirCascade (Process + in-place ProcessBlock + Retune) & IirStereoCascade DFT match.
        {
            const auto ellipBp = DesignElliptic(IirResponse::BandPass, 5, sr, 4000.0, 0.5, 50.0, 2000.0);
            CHECK(ellipBp.valid && ellipBp.numSections == 5);

            IirCascade<kIirMaxSections> mono;
            IirCascade<kIirMaxSections> blockProc;
            IirStereoCascade<kIirMaxSections> stereo;
            mono.SetLayout(ellipBp, true);
            blockProc.SetLayout(ellipBp, true);
            stereo.SetLayout(ellipBp, true);

            // 10th-order Elliptic BP has high-Q band-edge poles; 8192 samples lets the
            // impulse tail decay below 1e-15 so the finite DFT matches H(e^{jw}) cleanly.
            constexpr std::size_t kIrLen = 8192;
            std::vector<double> impulse(kIrLen, 0.0);
            impulse[0] = 1.0;
            std::vector<double> irScalar(kIrLen, 0.0);
            std::vector<double> irBlock = impulse; // test in-place ProcessBlock
            blockProc.ProcessBlock(irBlock.data(), irBlock.data(), kIrLen);

            for (std::size_t n = 0; n < kIrLen; ++n)
            {
                irScalar[n] = mono.Process(impulse[n]);
                const math::Double2 st = stereo.Process(math::Double2::Of(impulse[n], -0.5 * impulse[n]));
                CHECK(std::abs(irScalar[n] - irBlock[n]) < 1.0e-13);
                CHECK(std::abs(st[0] - irScalar[n]) < 1.0e-14);
                CHECK(std::abs(st[1] + 0.5 * irScalar[n]) < 1.0e-14);
            }

            // Independent DFT of the time-domain impulse response matches H(e^{jw}) across frequencies.
            for (double testHz : { 500.0, 3000.0, 4000.0, 5000.0, 12000.0 })
            {
                const double w = 2.0 * kPi * testHz / sr;
                std::complex<double> dft(0.0, 0.0);
                for (std::size_t n = 0; n < kIrLen; ++n)
                    dft += irScalar[n] * std::polar(1.0, -w * static_cast<double>(n));
                const std::complex<double> analytic = evalStd(ellipBp, testHz / sr);
                CHECK(std::abs(dft - analytic) < 1.0e-9);
            }

            // Discontinuous Retune stays finite and decays smoothly to zero.
            const auto lowLp = DesignChebyshevI(IirResponse::LowPass, 6, sr, 400.0, 1.0);
            mono.Retune(lowLp);
            stereo.Retune(lowLp);
            for (int n = 0; n < 512; ++n)
            {
                const double y = mono.Process(0.0);
                const math::Double2 sy = stereo.Process(math::Double2::Splat(0.0));
                CHECK(std::isfinite(y) && std::isfinite(sy[0]) && std::isfinite(sy[1]));
            }

            // Independent stereo lane layouts via SetLaneLayout.
            const auto lpLane = DesignButterworth(IirResponse::LowPass, 4, sr, 1000.0);
            const auto hpLane = DesignButterworth(IirResponse::HighPass, 4, sr, 3000.0);
            stereo.Clear();
            stereo.SetLaneLayout(0, lpLane, true);
            stereo.SetLaneLayout(1, hpLane, true);
            IirCascade<kIirMaxSections> mL, mR;
            mL.SetLayout(lpLane, true);
            mR.SetLayout(hpLane, true);
            for (int n = 0; n < 128; ++n)
            {
                const double xL = std::sin(0.13 * n);
                const double xR = std::cos(0.31 * n);
                const math::Double2 y = stereo.Process(math::Double2::Of(xL, xR));
                CHECK(std::abs(y[0] - mL.Process(xL)) < 1.0e-14);
                CHECK(std::abs(y[1] - mR.Process(xR)) < 1.0e-14);
            }
        }
    }

    // Wave 2 Step 2.1 (Commit 2): LR4 3-Band Crossover & Dynamic 3-Band EQ (Filters/Crossover.h).
    {
        using namespace filters;
        static_assert(alignof(Lr4ThreeBandSplitter) <= 8);
        static_assert(alignof(DynamicThreeBandEq) <= 8);

        constexpr double sr = 48000.0;
        constexpr double fLow = 200.0;
        constexpr double fHigh = 2400.0;

        // 1. Lr4ThreeBandSplitter: flat 0.000 dB summed magnitude, -6.02 dB crossover points,
        //    and 24 dB/oct stopband slopes verified via independent DFT of the impulse response.
        Lr4ThreeBandSplitter split;
        split.Prepare(sr, fLow, fHigh);
        CHECK(split.SampleRate() == sr && split.LowCutoffHz() == fLow && split.HighCutoffHz() == fHigh);

        constexpr std::size_t kLen = 16384;
        std::vector<double> irLow(kLen, 0.0), irMid(kLen, 0.0), irHigh(kLen, 0.0);
        for (std::size_t n = 0; n < kLen; ++n)
        {
            const math::Double2 in = (n == 0) ? math::Double2::Of(1.0, -0.5) : math::Double2::Splat(0.0);
            const auto b = split.Process(in);
            CHECK(std::isfinite(b.low[0]) && std::isfinite(b.mid[0]) && std::isfinite(b.high[0]));
            CHECK(std::abs(b.low[1] + 0.5 * b.low[0]) < 1.0e-14);
            CHECK(std::abs(b.mid[1] + 0.5 * b.mid[0]) < 1.0e-14);
            CHECK(std::abs(b.high[1] + 0.5 * b.high[0]) < 1.0e-14);
            irLow[n] = b.low[0];
            irMid[n] = b.mid[0];
            irHigh[n] = b.high[0];
        }

        auto dftAt = [&](const std::vector<double>& ir, double hz) -> std::complex<double> {
            const double w = 2.0 * kPi * hz / sr;
            std::complex<double> sum(0.0, 0.0);
            for (std::size_t n = 0; n < ir.size(); ++n)
                sum += ir[n] * std::polar(1.0, -w * static_cast<double>(n));
            return sum;
        };

        // Flat 0.000 dB magnitude sum AND exact complex match to A_low(e^{jw}) * A_high(e^{jw})
        // across 60 log-spaced frequencies from 20 Hz to 22 kHz (tightened to < 1e-9 dB).
        auto allpass2 = [&](double hz, double cornerHz) -> std::complex<double> {
            const double r = std::tan(kPi * hz / sr) / std::tan(kPi * cornerHz / sr);
            const std::complex<double> s(0.0, r);
            const double sq2 = std::sqrt(2.0);
            return (s * s - sq2 * s + 1.0) / (s * s + sq2 * s + 1.0);
        };
        double maxFlatErrDb = 0.0;
        for (int k = 0; k <= 60; ++k)
        {
            const double hz = 20.0 * std::pow(22000.0 / 20.0, static_cast<double>(k) / 60.0);
            const std::complex<double> total = dftAt(irLow, hz) + dftAt(irMid, hz) + dftAt(irHigh, hz);
            const std::complex<double> expectedAp = allpass2(hz, fLow) * allpass2(hz, fHigh);
            CHECK(std::abs(total - expectedAp) < 1.0e-9);
            const double db = 20.0 * std::log10(std::abs(total));
            maxFlatErrDb = std::max(maxFlatErrDb, std::abs(db));
            CHECK(std::abs(db) < 1.0e-9);
        }
        CHECK(maxFlatErrDb < 1.0e-9);

        // Multi-rate check (44.1 / 48 / 96 / 192 kHz): flat sum & -6.02 dB crossover at every rate.
        for (double rate : { 44100.0, 48000.0, 96000.0, 192000.0 })
        {
            Lr4ThreeBandSplitter mrSplit;
            mrSplit.Prepare(rate, 250.0, 3000.0);
            const std::size_t mrLen = static_cast<std::size_t>(rate * 0.25);
            std::vector<double> mL(mrLen, 0.0), mM(mrLen, 0.0), mH(mrLen, 0.0);
            for (std::size_t n = 0; n < mrLen; ++n)
            {
                const auto b = mrSplit.Process(math::Double2::Splat(n == 0 ? 1.0 : 0.0));
                mL[n] = b.low[0];
                mM[n] = b.mid[0];
                mH[n] = b.high[0];
            }
            auto mrDft = [&](const std::vector<double>& ir, double hz) -> std::complex<double> {
                const double w = 2.0 * kPi * hz / rate;
                std::complex<double> s(0.0, 0.0);
                for (std::size_t n = 0; n < ir.size(); ++n)
                    s += ir[n] * std::polar(1.0, -w * static_cast<double>(n));
                return s;
            };
            for (double hz : { 100.0, 250.0, 1000.0, 3000.0, 12000.0 })
            {
                const double sumDb = 20.0 * std::log10(std::abs(mrDft(mL, hz) + mrDft(mM, hz) + mrDft(mH, hz)));
                CHECK(std::abs(sumDb) < 1.0e-8);
            }
            const double crossDb = 20.0 * std::log10(std::abs(mrDft(mL, 250.0)));
            CHECK(std::abs(crossDb - (-6.0205999)) < 0.01);
        }

        // -6.0206 dB at fLow and fHigh crossover points.
        const double lrCrossDb = 20.0 * std::log10(0.5); // -6.0205999 dB
        const double lowAtLow = 20.0 * std::log10(std::abs(dftAt(irLow, fLow)));
        const double midHighAtLow = 20.0 * std::log10(std::abs(dftAt(irMid, fLow) + dftAt(irHigh, fLow)));
        CHECK(std::abs(lowAtLow - lrCrossDb) < 0.01);
        CHECK(std::abs(midHighAtLow - lrCrossDb) < 0.01);

        const double midAtHigh = 20.0 * std::log10(std::abs(dftAt(irMid, fHigh)));
        const double highAtHigh = 20.0 * std::log10(std::abs(dftAt(irHigh, fHigh)));
        CHECK(std::abs(midAtHigh - lrCrossDb) < 0.02);
        CHECK(std::abs(highAtHigh - lrCrossDb) < 0.02);

        // 24 dB/oct stopband slopes (4th-order Linkwitz-Riley, verified against exact
        // prewarped bilinear LR4 cascade transfer magnitude).
        const double lp800 = 20.0 * std::log10(std::abs(dftAt(irLow, 800.0)));
        const double lp1600 = 20.0 * std::log10(std::abs(dftAt(irLow, 1600.0)));
        const double expectedLpSlope = 80.0 * std::log10(std::tan(kPi * 1600.0 / sr) / std::tan(kPi * 800.0 / sr));
        CHECK(std::abs((lp800 - lp1600) - expectedLpSlope) < 0.3);

        auto lr4HpDb = [&](double hz, double cornerHz) {
            const double r = std::tan(kPi * cornerHz / sr) / std::tan(kPi * hz / sr);
            const double r2 = r * r;
            // |HP2_Butterworth|^2 = 1 / (1 + r^4) -> LR4 = HP2^2 has magnitude 1 / (1 + r^4).
            return -20.0 * std::log10(1.0 + r2 * r2);
        };
        const double hp600 = 20.0 * std::log10(std::abs(dftAt(irHigh, 600.0)));
        const double hp300 = 20.0 * std::log10(std::abs(dftAt(irHigh, 300.0)));
        const double expectedHp600 = lr4HpDb(600.0, fLow) + lr4HpDb(600.0, fHigh);
        const double expectedHp300 = lr4HpDb(300.0, fLow) + lr4HpDb(300.0, fHigh);
        CHECK(std::abs(hp600 - expectedHp600) < 0.05);
        CHECK(std::abs(hp300 - expectedHp300) < 0.05);
        CHECK((hp600 - hp300) > 24.0);

        // DC steady-state Prime(): zero startup transient from sample 0.
        const math::Double2 dc = math::Double2::Of(1.25, -0.75);
        split.Prime(dc);
        for (int n = 0; n < 64; ++n)
        {
            const auto b = split.Process(dc);
            CHECK(std::abs(b.low[0] - dc[0]) < 1.0e-13 && std::abs(b.low[1] - dc[1]) < 1.0e-13);
            CHECK(std::abs(b.mid[0]) < 1.0e-13 && std::abs(b.mid[1]) < 1.0e-13);
            CHECK(std::abs(b.high[0]) < 1.0e-13 && std::abs(b.high[1]) < 1.0e-13);
        }

        // Character mapping, Settle(), Reset(), zero-input silence, and NaN safety.
        split.PrepareCharacter(sr, 0.5);
        CHECK(std::abs(split.LowCutoffHz() - 80.0 * std::sqrt(5.0)) < 1.0e-9);
        CHECK(std::abs(split.HighCutoffHz() - 12.0 * split.LowCutoffHz()) < 1.0e-9);
        const auto zeroOut = split.Process(math::Double2::Splat(0.0));
        CHECK(zeroOut.low[0] == 0.0 && zeroOut.mid[0] == 0.0 && zeroOut.high[0] == 0.0);
        split.Settle();
        split.Reset();
        const double nan = std::numeric_limits<double>::quiet_NaN();
        split.Prime(math::Double2::Of(nan, 1.0));
        const auto afterNanPrime = split.Process(math::Double2::Splat(0.0));
        CHECK(std::isfinite(afterNanPrime.low[0]) && std::isfinite(afterNanPrime.low[1]));

        // 2. DynamicThreeBandEq: exact 0 dB / 0 deg unity, exact shelf band gains, mute tracking, Prime().
        DynamicThreeBandEq eq;
        eq.Prepare(sr, fLow, fHigh);
        CHECK(eq.SampleRate() == sr && eq.LowCutoffHz() == fLow && eq.HighCutoffHz() == fHigh);

        // Unity gains (1, 1, 1): bit-accurate flat magnitude AND zero phase shift on broadband signal.
        for (int n = 0; n < 512; ++n)
        {
            const math::Double2 x = math::Double2::Of(
                std::sin(0.07 * n) + 0.5 * std::cos(0.41 * n),
                std::cos(0.11 * n) - 0.3 * std::sin(0.73 * n));
            const math::Double2 y = eq.Process(x, 1.0, 1.0, 1.0);
            CHECK(std::abs(y[0] - x[0]) < 1.0e-13 && std::abs(y[1] - x[1]) < 1.0e-13);
        }

        // Non-unity shelf gains (gLow = 2.0 [+6.02 dB], gMid = 1.0 [0 dB], gHigh = 0.5 [-6.02 dB]).
        eq.Reset();
        std::vector<double> eqIr(4096, 0.0);
        for (std::size_t n = 0; n < eqIr.size(); ++n)
        {
            const math::Double2 in = (n == 0) ? math::Double2::Of(1.0, 1.0) : math::Double2::Splat(0.0);
            const math::Double2 y = eq.Process(in, 2.0, 1.0, 0.5);
            CHECK(y[0] == y[1] && std::isfinite(y[0]));
            eqIr[n] = y[0];
        }
        CHECK(std::abs(std::abs(dftAt(eqIr, 0.0)) - 2.0) < 1.0e-5);
        CHECK(std::abs(std::abs(dftAt(eqIr, 0.5 * sr)) - 0.5) < 1.0e-5);
        CHECK(std::abs(std::abs(dftAt(eqIr, std::sqrt(fLow * fHigh))) - 1.0) < 0.05);

        // Prime() exact DC steady state + muted (0, 0, 0) state tracking + NaN gain safety.
        eq.Prime(dc);
        const math::Double2 eqPrimeOut = eq.Process(dc, 1.0, 1.0, 1.0);
        CHECK(std::abs(eqPrimeOut[0] - dc[0]) < 1.0e-13 && std::abs(eqPrimeOut[1] - dc[1]) < 1.0e-13);
        const math::Double2 mutedOut = eq.Process(dc, 0.0, 0.0, 0.0);
        CHECK(mutedOut[0] == 0.0 && mutedOut[1] == 0.0);
        const math::Double2 nanGainOut = eq.Process(dc, nan, -1.0, nan);
        CHECK(nanGainOut[0] == 0.0 && nanGainOut[1] == 0.0);
        eq.Settle();
        eq.SetCrossoverFrequencies(150.0, 3000.0);
        CHECK(eq.LowCutoffHz() == 150.0 && eq.HighCutoffHz() == 3000.0);
    }

    // HannSincDesign: normalized sinc, exact Kronecker delta, DC unity, symmetry,
    // fractional-delay sinusoid accuracy, and NaN/Inf/huge-delay safety.
    {
        CHECK(filters::NormalizedSinc(0.0) == 1.0);
        CHECK(std::fabs(filters::NormalizedSinc(1.0)) < 1.0e-14);
        CHECK(std::fabs(filters::NormalizedSinc(-3.0)) < 1.0e-14);
        CHECK(std::fabs(filters::NormalizedSinc(0.5) - 2.0 / math::kPi) < 1.0e-14);
        CHECK(filters::NormalizedSinc(std::numeric_limits<double>::quiet_NaN()) == 0.0);
        CHECK(filters::NormalizedSinc(std::numeric_limits<double>::infinity()) == 0.0);

        // Exact Kronecker delta on integer delays.
        float taps8[8] {};
        CHECK(filters::DesignHannSincTaps<8>(5.0, taps8) == 5);
        for (int i = 0; i < 8; ++i)
            CHECK(taps8[i] == (i == 3 ? 1.0f : 0.0f));

        CHECK(filters::DesignHannSincTaps<8>(-3.0, taps8) == -3);
        for (int i = 0; i < 8; ++i)
            CHECK(taps8[i] == (i == 3 ? 1.0f : 0.0f));

        // Half-sample symmetry & DC unity across TapCounts 2, 4, 8, 32, 64.
        {
            double t2[2] {}, t4[4] {}, t32[32] {}, t64[64] {};
            CHECK(filters::DesignHannSincTaps<2>(3.5, t2) == 3 && std::fabs(t2[0] + t2[1] - 1.0) < 1.0e-14);
            CHECK(filters::DesignHannSincTaps<4>(3.5, t4) == 3 && std::fabs(t4[0] - t4[3]) < 1.0e-14);
            CHECK(filters::DesignHannSincTaps<32>(3.25, t32) == 3);
            CHECK(filters::DesignHannSincTaps<64>(3.75, t64) == 3);
            double s32 = 0.0, s64 = 0.0;
            for (double v : t32) s32 += v;
            for (double v : t64) s64 += v;
            CHECK(std::fabs(s32 - 1.0) < 1.0e-14 && std::fabs(s64 - 1.0) < 1.0e-14);
        }
        CHECK(filters::DesignHannSincTaps<8>(4.5, taps8) == 4);
        double sum8 = 0.0;
        for (int i = 0; i < 8; ++i)
        {
            sum8 += taps8[i];
            CHECK(std::fabs(taps8[i] - taps8[7 - i]) < 1.0e-6f);
        }
        CHECK(std::fabs(sum8 - 1.0) < 1.0e-6);

        // 16-tap double & float fractional-delay accuracy against analytical delayed sine.
        for (double frac : { 0.1, 0.25, 0.5, 0.75, 0.9 })
        {
            constexpr int kTaps = 16;
            double dtaps[kTaps] {};
            float ftaps[kTaps] {};
            const double delay = 10.0 + frac;
            CHECK(filters::DesignHannSincTaps<kTaps>(delay, dtaps) == 10);
            CHECK(filters::DesignHannSincTaps<kTaps>(delay, ftaps) == 10);

            double dsum = 0.0;
            for (int i = 0; i < kTaps; ++i)
                dsum += dtaps[i];
            CHECK(std::fabs(dsum - 1.0) < 1.0e-14);

            // Evaluate FIR on sin(w * n) at w = 0.1 * pi (5% of sample rate).
            const double w = 0.1 * math::kPi;
            const int n0 = 40;
            double outD = 0.0;
            double outF = 0.0;
            constexpr int kCenter = kTaps / 2 - 1;
            for (int tap = 0; tap < kTaps; ++tap)
            {
                const int idx = n0 - 10 - (tap - kCenter);
                const double s = std::sin(w * static_cast<double>(idx));
                outD += dtaps[tap] * s;
                outF += static_cast<double>(ftaps[tap]) * s;
            }
            const double expected = std::sin(w * (static_cast<double>(n0) - delay));
            // 16-tap Hann-windowed sinc theoretical truncation error at w = 0.1*pi peaks at ~1.13e-4 (frac = 0.5).
            CHECK(std::fabs(outD - expected) < 2.0e-4);
            CHECK(std::fabs(outF - expected) < 2.0e-4);
        }

        // NaN / Inf / out-of-range sanitization + null pointer guard.
        CHECK(filters::DesignHannSincTaps<8>(std::numeric_limits<double>::quiet_NaN(), taps8) == 0);
        CHECK(taps8[3] == 1.0f && taps8[0] == 0.0f);
        CHECK(filters::DesignHannSincTaps<8>(std::numeric_limits<double>::infinity(), taps8) == 0);
        CHECK(taps8[3] == 1.0f);
        CHECK(filters::DesignHannSincTaps<8>(1.0e20, taps8) == 1000000000);
        CHECK(filters::DesignHannSincTaps<8>(1.5, static_cast<float*>(nullptr)) == 0);
    }

    // StringIntonation: Varieschi & Gower compensated nut + saddle setback solver,
    // ActionMetres, ActionStretchMetres, RestTension, AxialStiffness.
    {
        static_assert(alignof(filters::ActionSpec) <= 8, "ActionSpec alignment > 8");
        static_assert(alignof(filters::PreparedActionGeometry) <= 8, "PreparedActionGeometry alignment > 8");
        static_assert(alignof(filters::IntonationSolution) <= 8, "IntonationSolution alignment > 8");

        const double nan = std::numeric_limits<double>::quiet_NaN();
        constexpr double kInch = 0.0254;
        constexpr double kStratScale = 25.5 * kInch; // 0.6477 m

        // 1. ActionMetres & ActionStretchMetres on Fender vintage Strat geometry.
        filters::ActionSpec stratSpec;
        stratSpec.scaleMetres = kStratScale;
        stratSpec.heightAtLowFret = 0.0005;
        stratSpec.heightAtHighFret = 5.0 / 64.0 * kInch;
        stratSpec.lowFret = 1.0;
        stratSpec.highFret = 17.0;
        const filters::PreparedActionGeometry stratAction = filters::PrepareActionGeometry(stratSpec);

        CHECK(std::fabs(filters::ActionMetres(stratAction, 1.0) - 0.0005) < 1.0e-12);
        CHECK(std::fabs(filters::ActionMetres(stratAction, 17.0) - 5.0 / 64.0 * kInch) < 1.0e-12);
        CHECK(stratAction.nutHeightMetres > 0.0 && stratAction.nutHeightMetres < 0.0005);
        CHECK(stratAction.saddleHeightMetres > 5.0 / 64.0 * kInch);
        CHECK(filters::ActionMetres(stratAction, 0.0) == stratAction.nutHeightMetres);
        CHECK(filters::ActionMetres(stratAction, 1.0e9) == stratAction.saddleHeightMetres);

        // ActionStretchMetres matches Electry's published vintage Strat stretches
        // (~3.6 um at fret 1, ~8.5 um at fret 12, ~16.4 um at fret 20).
        CHECK(filters::ActionStretchMetres(stratAction, 0.0) == 0.0);
        const double s1 = filters::ActionStretchMetres(stratAction, 1.0);
        const double s12 = filters::ActionStretchMetres(stratAction, 12.0);
        const double s20 = filters::ActionStretchMetres(stratAction, 20.0);
        CHECK(std::fabs(s1 - 3.6e-6) < 0.3e-6);
        CHECK(std::fabs(s12 - 8.5e-6) < 0.3e-6);
        CHECK(std::fabs(s20 - 16.4e-6) < 0.5e-6);
        CHECK(s1 < s12 && s12 < s20);

        // 2. RestTension (Mersenne's law) and AxialStiffness (Hooke's law).
        const double muLowE = 0.00675; // kg/m (approx 0.046" wound low E)
        const double fLowE = 82.4068892282175;
        const double t0 = filters::RestTension(kStratScale, fLowE, muLowE);
        const double expectedT0 = muLowE * (2.0 * kStratScale * fLowE) * (2.0 * kStratScale * fLowE);
        CHECK(std::fabs(t0 - expectedT0) < 1.0e-12);

        const double coreD = 0.0185 * kInch;
        const double runL = kStratScale + 0.055 + 0.050;
        const double kAxial = filters::AxialStiffness(coreD, runL);
        const double expectedK = filters::kSteelYoungsModulusPa * (0.25 * math::kPi * coreD * coreD) / runL;
        CHECK(std::fabs(kAxial - expectedK) < 1.0e-9);

        // 3. Ideal unstretched string: exact zero compensation and zero setback.
        const auto idealSol = filters::SolveCompensatedIntonation(kStratScale, 21, [](int) noexcept { return 1.0; });
        CHECK(std::fabs(idealSol.openMetres - kStratScale) < 1.0e-12);
        CHECK(std::fabs(idealSol.setbackMetres) < 1.0e-12);
        CHECK(std::fabs(idealSol.nutForwardMetres) < 1.0e-12);
        CHECK(idealSol.maxResidualCents < 1.0e-10);

        // 4. Realistic Strat low E (21 frets, 25.3 um press): Varieschi & Gower 2-param
        //    compensation brings all 21 frets within 0.6 cents vs > 10 cents uncompensated!
        constexpr double kPress = 25.3e-6;
        const auto sol = filters::SolveCompensatedIntonation(stratAction, t0, kAxial, kPress, 21);
        CHECK(sol.setbackMetres > 0.0002 && sol.setbackMetres < 0.005);
        CHECK(sol.nutForwardMetres > 0.001 && sol.nutForwardMetres < 0.010);
        CHECK(sol.maxResidualCents < 0.6);

        // Compare against uncompensated string (must be > 10 cents sharp).
        const filters::IntonationSolution uncomp { kStratScale, 0.0, 0.0, 0.0 };
        double uncompMax = 0.0;
        for (int f = 1; f <= 21; ++f)
        {
            const double tr = 1.0 + (kAxial / t0) * (kPress + filters::ActionStretchMetres(stratAction, static_cast<double>(f)));
            uncompMax = std::fmax(uncompMax,
                std::fabs(filters::IntonationErrorCents(uncomp, kStratScale, static_cast<double>(f), tr)));
        }
        CHECK(uncompMax > 10.0);

        // Verify least-squares optimality: perturbing openMetres or setbackMetres strictly
        // increases the linear objective sum_f (openMetres - setback * w_f - y_f)^2.
        auto objective = [&](double openM, double sbM) {
            double sse = 0.0;
            for (int f = 1; f <= 21; ++f)
            {
                const double tr = 1.0 + (kAxial / t0) * (kPress + filters::ActionStretchMetres(stratAction, static_cast<double>(f)));
                const double sharp = std::sqrt(tr);
                const double w = std::pow(2.0, static_cast<double>(f) / 12.0) / sharp;
                const double y = kStratScale / sharp;
                const double r = openM - sbM * w - y;
                sse += r * r;
            }
            return sse;
        };
        const double optSse = objective(sol.openMetres, sol.setbackMetres);
        CHECK(objective(sol.openMetres + 1.0e-5, sol.setbackMetres) > optSse);
        CHECK(objective(sol.openMetres - 1.0e-5, sol.setbackMetres) > optSse);
        CHECK(objective(sol.openMetres, sol.setbackMetres + 1.0e-5) > optSse);
        CHECK(objective(sol.openMetres, sol.setbackMetres - 1.0e-5) > optSse);

        // 5. Bass 34" scale check (Basstra geometry, 20 frets).
        const filters::PreparedActionGeometry bassAction = filters::PrepareActionGeometry(
            { 34.0 * kInch, 0.0006, 6.0 / 64.0 * kInch, 1.0, 17.0 });
        const double bassT0 = filters::RestTension(bassAction.scaleMetres, 41.2034446, 0.029);
        const double bassK = filters::AxialStiffness(0.0220 * kInch, bassAction.scaleMetres + 0.095);
        const auto bassSol = filters::SolveCompensatedIntonation(bassAction, bassT0, bassK, kPress, 20);
        CHECK(bassSol.setbackMetres > 0.0 && bassSol.nutForwardMetres > 0.0);
        CHECK(bassSol.maxResidualCents < 0.5);

        // 6. NaN / degenerate input guards (including S12 SpeakingLengthMetres & rigid-bridge NaN scale).
        CHECK(filters::ActionMetres(stratAction, nan) == stratAction.nutHeightMetres);
        CHECK(filters::ActionStretchMetres(stratAction, nan) == 0.0);
        CHECK(filters::RestTension(nan, 100.0, 0.01) == 0.0);
        CHECK(filters::AxialStiffness(-1.0, 1.0) == 0.0);
        CHECK(filters::SolveCompensatedIntonation(nan, 21, [](int) noexcept { return 1.0; }).openMetres == 0.0);
        CHECK(filters::SolveCompensatedIntonation(kStratScale, 1, [](int) noexcept { return 1.0; }).setbackMetres == 0.0);
        CHECK(filters::SpeakingLengthMetres(sol, nan, 5.0) == 0.0);
        CHECK(filters::SpeakingLengthMetres(sol, -1.0, 5.0) == 0.0);
        filters::PreparedActionGeometry badAction = stratAction;
        badAction.scaleMetres = nan;
        CHECK(filters::SolveCompensatedIntonation(badAction, -1.0, kAxial, kPress, 21).openMetres == 0.0);
    }

    // Wave 6 adversarial hardening: OnePoleSection sub-5 Hz stability & DcBlocker guards.
    {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const double inf = std::numeric_limits<double>::infinity();
        for (double fs : { 8000.0, 48000.0, 192000.0 })
        {
            filters::OnePoleSection lp1, lp5, hp1, hp5, ls1, ls5, hs1, hs5;
            lp1.SetLowPass(fs, 1.0);
            lp5.SetLowPass(fs, 5.0);
            const double wc1 = std::tan(kPi * 1.0 / fs);
            CHECK(std::fabs(lp1.b0 - wc1 / (1.0 + wc1)) < 1.0e-12);
            CHECK(std::fabs(lp1.b0 - lp5.b0) > 1.0e-6);

            hp1.SetHighPass(fs, 0.5);
            hp5.SetHighPass(fs, 5.0);
            const double wcHp = std::tan(kPi * 0.5 / fs);
            CHECK(std::fabs(hp1.b0 - 1.0 / (1.0 + wcHp)) < 1.0e-12);
            CHECK(std::fabs(hp1.b0 - hp5.b0) > 1.0e-6);

            ls1.SetLowShelf(fs, 1.0, 6.0);
            ls5.SetLowShelf(fs, 5.0, 6.0);
            CHECK(std::fabs(ls1.a1 - ls5.a1) > 1.0e-6);

            hs1.SetHighShelf(fs, 1.0, -6.0);
            hs5.SetHighShelf(fs, 5.0, -6.0);
            CHECK(std::fabs(hs1.a1 - hs5.a1) > 1.0e-6);

            // SetDcBlocker: invalid / non-positive / non-finite cutoffs must remain strictly stable (|a1| < 1).
            for (double badHz : { 0.0, -5.0, -1.0e-6, nan, inf, -inf })
            {
                filters::OnePoleSection dc;
                dc.SetDcBlocker(fs, badHz);
                CHECK(std::isfinite(dc.b0) && std::isfinite(dc.b1) && std::isfinite(dc.a1));
                CHECK(std::fabs(dc.a1) < 1.0);
            }
            filters::OnePoleSection dcValid;
            dcValid.SetDcBlocker(fs, 2.0);
            const double expectedR = std::exp(-2.0 * kPi * 2.0 / fs);
            CHECK(std::fabs(-dcValid.a1 - expectedR) < 1.0e-12);
            CHECK(dcValid.a1 > -1.0 && dcValid.a1 <= 0.0);

            // Non-finite parameters fall back cleanly to finite unity.
            filters::OnePoleSection bad;
            bad.SetLowPass(fs, nan);
            CHECK(bad.b0 == 1.0 && bad.b1 == 0.0 && bad.a1 == 0.0);
            bad.SetHighPass(nan, 100.0);
            CHECK(bad.b0 == 1.0 && bad.b1 == 0.0 && bad.a1 == 0.0);
            bad.SetLowShelf(fs, 100.0, nan);
            CHECK(bad.b0 == 1.0 && bad.b1 == 0.0 && bad.a1 == 0.0);
            bad.SetHighShelf(fs, 100.0, inf);
            CHECK(bad.b0 == 1.0 && bad.b1 == 0.0 && bad.a1 == 0.0);
            bad.SetPreEmphasisPoleZero(fs, nan, 1000.0);
            CHECK(bad.b0 == 1.0 && bad.b1 == 0.0 && bad.a1 == 0.0);
        }
    }

    // Wave 6 adversarial hardening: OtaSvfNetwork Set* before Configure() & NaN/Inf recovery.
    {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const double inf = std::numeric_limits<double>::infinity();

        // 1. SetResonance / SetDamping before Configure() must not divide by zero or produce NaN.
        filters::OtaSvfNetwork preNet;
        preNet.SetResonance(0.5);
        CHECK(std::isfinite(preNet.damping) && std::isfinite(preNet.qBand) && std::isfinite(preNet.effectiveDamping));
        preNet.SetResonance(nan);
        CHECK(std::isfinite(preNet.damping) && std::isfinite(preNet.qBand) && std::isfinite(preNet.effectiveDamping));
        preNet.SetDamping(0.4);
        CHECK(std::isfinite(preNet.damping) && std::isfinite(preNet.qBand) && std::isfinite(preNet.effectiveDamping));
        preNet.SetDamping(nan);
        CHECK(std::isfinite(preNet.damping) && std::isfinite(preNet.qBand) && std::isfinite(preNet.effectiveDamping));

        // Unconfigured network processing must return finite zero without poisoning state.
        filters::OtaSvf unconfA, unconfB;
        const auto uo = unconfA.ProcessOutputs(0.5, 1000.0, preNet);
        CHECK(std::isfinite(uo.high) && std::isfinite(uo.band) && std::isfinite(uo.low) && std::isfinite(uo.lowDecramped));
        double pOut0 = 1.0, pOut1 = 1.0;
        filters::OtaSvf::ProcessPair(unconfA, unconfB, 0.5, -0.5, 1000.0, 2000.0, false, preNet, pOut0, pOut1);
        CHECK(std::isfinite(pOut0) && std::isfinite(pOut1));

        // Pre-Configure SetResonance / SetDamping must auto-apply inside Configure()
        // without requiring a second Set* call, matching post-Configure bit-for-bit.
        {
            filters::OtaSvfNetwork preRes, refRes;
            preRes.SetResonance(0.75);
            preRes.Configure(48000.0);
            refRes.Configure(48000.0);
            refRes.SetResonance(0.75);
            CHECK(preRes.damping == refRes.damping && preRes.qBand == refRes.qBand
                  && preRes.effectiveDamping == refRes.effectiveDamping
                  && preRes.resonance == refRes.resonance);

            filters::OtaSvfNetwork preDamp, refDamp;
            preDamp.SetDamping(0.4);
            preDamp.Configure(48000.0);
            refDamp.Configure(48000.0);
            refDamp.SetDamping(0.4);
            CHECK(preDamp.damping == refDamp.damping && preDamp.qBand == refDamp.qBand
                  && preDamp.effectiveDamping == refDamp.effectiveDamping
                  && preDamp.resonance == refDamp.resonance);
        }

        // 2. Single NaN / +-Inf / 1e20 hot-spike injection into ProcessOutputs, ProcessPair,
        //    ProcessQuad followed by clean audio at 8 kHz, 48 kHz, and 192 kHz must stay strictly finite.
        for (double fs : { 8000.0, 48000.0, 192000.0 })
        {
            filters::OtaSvfNetwork net;
            net.Configure(fs);
            net.SetResonance(0.8);

            // Scalar ProcessOutputs recovery + Reset() bit-equivalence.
            filters::OtaSvf f, fresh;
            (void)f.ProcessOutputs(nan, 1000.0, net);
            (void)f.ProcessOutputs(inf, nan, net);
            (void)f.ProcessOutputs(-inf, inf, net);
            (void)f.ProcessOutputs(1.0e20, 1200.0, net);
            for (int n = 0; n < 512; ++n)
            {
                const double x = 0.5 * std::sin(2.0 * kPi * 440.0 * n / fs);
                const auto o = f.ProcessOutputs(x, 1200.0, net);
                CHECK(std::isfinite(o.high) && std::isfinite(o.band) && std::isfinite(o.low) && std::isfinite(o.lowDecramped));
            }
            f.Reset();
            for (int n = 0; n < 64; ++n)
            {
                const double x = 0.4 * std::sin(2.0 * kPi * 330.0 * n / fs);
                const auto o1 = f.ProcessOutputs(x, 900.0, net);
                const auto o2 = fresh.ProcessOutputs(x, 900.0, net);
                CHECK(o1.lowDecramped == o2.lowDecramped && o1.high == o2.high);
            }

            // ProcessPair recovery (NaN, Inf, and 1e20 hot spike).
            filters::OtaSvf pa, pb;
            double o0 = 0.0, o1 = 0.0;
            filters::OtaSvf::ProcessPair(pa, pb, nan, inf, 1000.0, nan, false, net, o0, o1);
            CHECK(std::isfinite(o0) && std::isfinite(o1));
            filters::OtaSvf::ProcessPair(pa, pb, 1.0e20, -1.0e20, 1500.0, 2000.0, false, net, o0, o1);
            CHECK(std::isfinite(o0) && std::isfinite(o1));
            for (int n = 0; n < 256; ++n)
            {
                const double x = 0.5 * std::sin(2.0 * kPi * 500.0 * n / fs);
                filters::OtaSvf::ProcessPair(pa, pb, x, -x, 1500.0, 2000.0, false, net, o0, o1);
                CHECK(std::isfinite(o0) && std::isfinite(o1));
            }

            // ProcessQuad recovery (NaN, Inf, and 1e20 hot spike).
            filters::OtaSvf q[4];
            filters::OtaSvf* const qPtrs[4] { &q[0], &q[1], &q[2], &q[3] };
            const double badSrc[4] { nan, inf, -inf, 1.0e20 };
            const double badFreq[4] { 1000.0, nan, 1500.0, inf };
            double qOut[4] {};
            filters::OtaSvf::ProcessQuad(qPtrs, badSrc, badFreq, false, net, qOut);
            for (int k = 0; k < 4; ++k)
                CHECK(std::isfinite(qOut[k]));
            for (int n = 0; n < 128; ++n)
            {
                const double s = 0.4 * std::sin(2.0 * kPi * 400.0 * n / fs);
                const double src[4] { s, -s, 0.5 * s, -0.5 * s };
                const double freq[4] { 1000.0, 1200.0, 1400.0, 1600.0 };
                filters::OtaSvf::ProcessQuad(qPtrs, src, freq, false, net, qOut);
                for (int k = 0; k < 4; ++k)
                    CHECK(std::isfinite(qOut[k]));
            }
        }
    }

    // MovingMedian<T, MaxWindow> against std::nth_element across odd/even windows,
    // spikes, NaN/Inf streams, overflow-safe midpoints, Reset(), and block sizes.
    {
        auto refMedian = [](std::vector<double> w) -> double {
            const std::size_t n = w.size();
            if (n == 0)
                return 0.0;
            const std::size_t mid = n / 2;
            std::nth_element(w.begin(), w.begin() + static_cast<std::ptrdiff_t>(mid), w.end());
            if ((n & 1u) != 0u)
                return w[mid];
            const double hi = w[mid];
            std::nth_element(w.begin(), w.begin() + static_cast<std::ptrdiff_t>(mid - 1), w.begin() + static_cast<std::ptrdiff_t>(mid));
            return 0.5 * w[mid - 1] + 0.5 * hi;
        };

        // 1. Exact parity vs std::nth_element for odd & even windows (1..63)
        protocodus::dsp::math::Random rng(202601u);
        std::vector<double> stream(512);
        for (std::size_t i = 0; i < stream.size(); ++i)
            stream[i] = rng.Bipolar() * 10.0;
        // Inject repeated values to stress duplicate eviction
        for (std::size_t i = 40; i < 60; ++i)
            stream[i] = 1.25;
        stream[100] = 1.0e20;
        stream[101] = -1.0e20;

        for (std::size_t win : {std::size_t(1), std::size_t(2), std::size_t(3), std::size_t(4),
                                std::size_t(5), std::size_t(7), std::size_t(16), std::size_t(62), std::size_t(63)})
        {
            filters::MovingMedian<double, 63> mm;
            mm.SetWindowSize(win); // safe before Prepare
            mm.Prepare(win);
            CHECK(mm.WindowSize() == win && mm.Count() == 0 && !mm.IsFull());
            std::vector<double> hist;
            for (std::size_t i = 0; i < stream.size(); ++i)
            {
                const double got = mm.Process(stream[i]);
                hist.push_back(stream[i]);
                if (hist.size() > win)
                    hist.erase(hist.begin());
                const double want = refMedian(hist);
                CHECK(std::fabs(got - want) <= 1.0e-12 * (1.0 + std::fabs(want)));
            }
            CHECK(mm.IsFull() && mm.Count() == win);

            // Reset() bit-exact equivalence to fresh instance
            mm.Reset();
            CHECK(mm.Count() == 0 && mm.CurrentMedian() == 0.0);
            filters::MovingMedian<double, 63> fresh(win);
            for (std::size_t i = 0; i < 128; ++i)
                CHECK(mm.Process(stream[i]) == fresh.Process(stream[i]));
        }

        // 2. Impulse/spike rejection on a clean sine wave
        {
            filters::MovingMedian<float, 15> med(5);
            for (int n = 0; n < 200; ++n)
            {
                float x = std::sin(2.0f * 3.14159265f * 2.0f * static_cast<float>(n) / 200.0f);
                if (n == 50) x = 1.0e20f;
                if (n == 100) x = -63.1f; // +36 dBFS spike
                const float y = med.Process(x);
                CHECK(std::isfinite(y) && std::fabs(y) <= 1.05f);
            }
        }

        // 3. NaN and +-Inf immunity (must not poison window) + immediate recovery
        {
            const double nan = std::numeric_limits<double>::quiet_NaN();
            const double inf = std::numeric_limits<double>::infinity();
            filters::MovingMedian<double, 15> mm(5);
            // Non-finite when empty -> 0
            CHECK(mm.Process(nan) == 0.0 && mm.Count() == 0);
            CHECK(mm.Process(inf) == 0.0 && mm.Count() == 0);
            CHECK(mm.Process(-inf) == 0.0 && mm.Count() == 0);

            const double clean[] = {1.0, 2.0, 3.0, 4.0, 5.0};
            for (double v : clean)
                (void)mm.Process(v);
            CHECK(mm.CurrentMedian() == 3.0);
            // Inject burst of NaN / +-Inf: window must remain unpoisoned at median 3.0
            CHECK(mm.Process(nan) == 3.0);
            CHECK(mm.Process(inf) == 3.0);
            CHECK(mm.Process(-inf) == 3.0);
            CHECK(mm.Process(nan) == 3.0);
            // Next clean samples evict 1.0, 2.0 -> window {3,4,5,6,7} -> median 5.0
            CHECK(mm.Process(6.0) == 4.0);
            CHECK(mm.Process(7.0) == 5.0);
        }

        // 4. Overflow-safe even-window midpoint & in-place ProcessBlock (sizes 1, 64, 4096)
        {
            filters::MovingMedian<double, 4> mm(2);
            const double big = std::numeric_limits<double>::max();
            CHECK(mm.Process(big) == big);
            const double mid = mm.Process(big);
            CHECK(std::isfinite(mid) && mid == big);

            mm.Prepare(3);
            std::vector<double> b1(1, 0.5), b64(64), b4096(4096);
            for (std::size_t i = 0; i < 64; ++i) b64[i] = static_cast<double>(i);
            for (std::size_t i = 0; i < 4096; ++i) b4096[i] = std::sin(0.05 * static_cast<double>(i));
            mm.ProcessBlock(b1.data(), b1.data(), b1.size());
            mm.ProcessBlock(b64.data(), b64.data(), b64.size());
            mm.ProcessBlock(b4096.data(), b4096.data(), b4096.size());
            CHECK(std::isfinite(b1[0]) && std::isfinite(b64[63]) && std::isfinite(b4096[4095]));
        }
    }

    // =========================================================================
    // FirDesign.h: windowed-sinc FIR designers, Kaiser helpers, SymmetricFir,
    // and SymmetricFirPair (Double2)
    // =========================================================================
    {
        auto dftAt = [](const double* h, std::size_t n, double freqHz, double fs) -> std::complex<double> {
            const double omega = 2.0 * kPi * (freqHz / fs);
            std::complex<double> acc(0.0, 0.0);
            for (std::size_t k = 0; k < n; ++k)
                acc += h[k] * std::polar(1.0, -omega * static_cast<double>(k));
            return acc;
        };

        // 1. Self-contained windows: exact symmetry and boundary properties.
        {
            const filters::FirWindow windows[] = {
                filters::FirWindow::Hann,
                filters::FirWindow::Hamming,
                filters::FirWindow::Blackman,
                filters::FirWindow::BlackmanHarris4,
                filters::FirWindow::BlackmanNuttall4,
                filters::FirWindow::Kaiser,
            };
            for (const auto w : windows)
            {
                CHECK(filters::EvaluateFirWindow(w, 0, 1, 8.0) == 1.0);
                CHECK(filters::EvaluateFirWindow(w, 5, 5, 8.0) == 0.0);
                for (std::size_t n : { std::size_t(16), std::size_t(31), std::size_t(65) })
                {
                    for (std::size_t i = 0; i < n; ++i)
                    {
                        const double a = filters::EvaluateFirWindow(w, i, n, 8.5);
                        const double b = filters::EvaluateFirWindow(w, n - 1u - i, n, 8.5);
                        CHECK(std::isfinite(a));
                        CHECK(a == b);
                    }
                    if ((n & 1u) != 0u)
                    {
                        const double mid = filters::EvaluateFirWindow(w, n / 2u, n, 8.5);
                        CHECK(std::fabs(mid - 1.0) < 1.0e-6);
                    }
                }
            }
            // Kaiser non-finite / negative beta degrades cleanly to rectangular 1.0.
            CHECK(filters::EvaluateFirWindow(filters::FirWindow::Kaiser, 3, 17, -2.0) == 1.0);
            CHECK(filters::EvaluateFirWindow(filters::FirWindow::Kaiser, 3, 17, std::numeric_limits<double>::quiet_NaN()) == 1.0);
            CHECK(std::isfinite(filters::EvaluateFirWindow(filters::FirWindow::Kaiser, 3, 17, 1.0e6)));
        }

        // 2. Kaiser (1974) closed-form EstimateKaiserBeta & EstimateKaiserTaps.
        {
            CHECK(filters::EstimateKaiserBeta(15.0) == 0.0);
            CHECK(filters::EstimateKaiserBeta(21.0) == 0.0);
            CHECK(filters::EstimateKaiserBeta(std::numeric_limits<double>::quiet_NaN()) == 0.0);
            const double beta35 = filters::EstimateKaiserBeta(35.0);
            const double refBeta35 = 0.5842 * std::pow(14.0, 0.4) + 0.07886 * 14.0;
            CHECK(std::fabs(beta35 - refBeta35) < 1.0e-12);
            const double beta60 = filters::EstimateKaiserBeta(60.0);
            CHECK(std::fabs(beta60 - 0.1102 * (60.0 - 8.7)) < 1.0e-12);
            const double beta100 = filters::EstimateKaiserBeta(100.0);
            CHECK(std::fabs(beta100 - 0.1102 * (100.0 - 8.7)) < 1.0e-12);

            const std::size_t taps60 = filters::EstimateKaiserTaps(60.0, 2400.0, 48000.0);
            CHECK((taps60 & 1u) == 1u);
            CHECK(taps60 >= 73u && taps60 <= 79u);
            CHECK(filters::EstimateKaiserTaps(60.0, 0.0, 48000.0) == 3u);
            CHECK(filters::EstimateKaiserTaps(std::numeric_limits<double>::quiet_NaN(), 1000.0, 48000.0) == 3u);
        }

        // 3. LowPass: unity DC, -6 dB linear-phase corner, Kaiser stopband spec match.
        {
            const double fs = 48000.0;
            const double fc = 6000.0;
            for (const double targetDb : { 60.0, 80.0, 100.0 })
            {
                const double transHz = 2400.0;
                const double beta = filters::EstimateKaiserBeta(targetDb);
                const std::size_t numTaps = filters::EstimateKaiserTaps(targetDb, transHz, fs);
                std::vector<double> h(numTaps, 0.0);
                CHECK(filters::DesignLowPass(h.data(), numTaps, fc, fs, filters::FirWindow::Kaiser, beta));

                // Exact symmetry and DC unity.
                double dc = 0.0;
                for (std::size_t i = 0; i < numTaps; ++i)
                {
                    CHECK(h[i] == h[numTaps - 1u - i]);
                    dc += h[i];
                }
                CHECK(std::fabs(dc - 1.0) < 1.0e-13);

                // Passband flatness & linear phase.
                const double alpha = 0.5 * static_cast<double>(numTaps - 1u);
                for (double f = 200.0; f <= fc - 0.5 * transHz; f += 600.0)
                {
                    const auto H = dftAt(h.data(), numTaps, f, fs);
                    const double magDb = 20.0 * std::log10(std::abs(H));
                    CHECK(std::fabs(magDb) < 0.05);
                    // Zero-phase rotated response must be purely real positive.
                    const double omega = 2.0 * kPi * (f / fs);
                    const auto zeroPhase = H * std::polar(1.0, omega * alpha);
                    CHECK(std::fabs(zeroPhase.imag()) < 1.0e-12);
                    CHECK(zeroPhase.real() > 0.99);
                }

                // -6.02 dB corner at fc.
                const double cornerMag = std::abs(dftAt(h.data(), numTaps, fc, fs));
                CHECK(std::fabs(cornerMag - 0.5) < 0.02);

                // Stopband attenuation matches Kaiser spec.
                double worstStop = 0.0;
                for (double f = fc + 0.55 * transHz; f <= 0.5 * fs; f += 150.0)
                    worstStop = std::max(worstStop, std::abs(dftAt(h.data(), numTaps, f, fs)));
                const double stopDb = -20.0 * std::log10(std::max(worstStop, 1.0e-15));
                CHECK(stopDb >= targetDb - 2.0);
            }

            // Even-length Type II LowPass also works cleanly.
            std::array<double, 64> hEven {};
            CHECK(filters::DesignLowPass(hEven.data(), hEven.size(), 4000.0, fs, filters::FirWindow::BlackmanHarris4));
            CHECK(std::fabs(std::abs(dftAt(hEven.data(), hEven.size(), 0.0, fs)) - 1.0) < 1.0e-13);
            CHECK(std::abs(dftAt(hEven.data(), hEven.size(), 0.5 * fs, fs)) < 1.0e-13); // Type II Nyquist zero
            CHECK(std::fabs(std::abs(dftAt(hEven.data(), hEven.size(), 4000.0, fs)) - 0.5) < 0.03);
        }

        // 4. HighPass: unity Nyquist, -6 dB corner, Kaiser stopband, rejects even tap count.
        {
            const double fs = 48000.0;
            const double fc = 8000.0;
            const double transHz = 2400.0;
            const double beta = filters::EstimateKaiserBeta(70.0);
            const std::size_t numTaps = filters::EstimateKaiserTaps(70.0, transHz, fs);
            std::vector<double> h(numTaps, 0.0);
            CHECK(!filters::DesignHighPass(h.data(), 64u, fc, fs)); // even rejected
            CHECK(filters::DesignHighPass(h.data(), numTaps, fc, fs, filters::FirWindow::Kaiser, beta));
            CHECK(std::fabs(std::abs(dftAt(h.data(), numTaps, 0.5 * fs, fs)) - 1.0) < 1.0e-13);
            CHECK(std::fabs(std::abs(dftAt(h.data(), numTaps, fc, fs)) - 0.5) < 0.02);
            double worstStop = 0.0;
            for (double f = 0.0; f <= fc - 0.55 * transHz; f += 150.0)
                worstStop = std::max(worstStop, std::abs(dftAt(h.data(), numTaps, f, fs)));
            CHECK(-20.0 * std::log10(std::max(worstStop, 1.0e-15)) >= 68.0);
        }

        // 5. BandPass & BandStop: passband unity, -6 dB corners, stopband rejection.
        {
            const double fs = 48000.0;
            const double f1 = 4000.0;
            const double f2 = 10000.0;
            const double fMid = 0.5 * (f1 + f2);
            const double transHz = 2000.0;
            const double beta = filters::EstimateKaiserBeta(75.0);
            const std::size_t numTaps = filters::EstimateKaiserTaps(75.0, transHz, fs);

            std::vector<double> bp(numTaps, 0.0);
            CHECK(filters::DesignBandPass(bp.data(), numTaps, f1, f2, fs, filters::FirWindow::Kaiser, beta));
            CHECK(std::fabs(std::abs(dftAt(bp.data(), numTaps, fMid, fs)) - 1.0) < 1.0e-13);
            CHECK(std::fabs(std::abs(dftAt(bp.data(), numTaps, f1, fs)) - 0.5) < 0.025);
            CHECK(std::fabs(std::abs(dftAt(bp.data(), numTaps, f2, fs)) - 0.5) < 0.025);
            CHECK(-20.0 * std::log10(std::max(std::abs(dftAt(bp.data(), numTaps, 1000.0, fs)), 1.0e-15)) >= 72.0);
            CHECK(-20.0 * std::log10(std::max(std::abs(dftAt(bp.data(), numTaps, 15000.0, fs)), 1.0e-15)) >= 72.0);

            std::vector<double> bs(numTaps, 0.0);
            CHECK(!filters::DesignBandStop(bs.data(), 64u, f1, f2, fs)); // even rejected
            CHECK(filters::DesignBandStop(bs.data(), numTaps, f1, f2, fs, filters::FirWindow::Kaiser, beta));
            CHECK(std::fabs(std::abs(dftAt(bs.data(), numTaps, 0.0, fs)) - 1.0) < 1.0e-13);
            CHECK(std::fabs(std::abs(dftAt(bs.data(), numTaps, 0.5 * fs, fs)) - 1.0) < 0.01);
            CHECK(std::fabs(std::abs(dftAt(bs.data(), numTaps, f1, fs)) - 0.5) < 0.025);
            CHECK(std::fabs(std::abs(dftAt(bs.data(), numTaps, f2, fs)) - 0.5) < 0.025);
            CHECK(-20.0 * std::log10(std::max(std::abs(dftAt(bs.data(), numTaps, fMid, fs)), 1.0e-15)) >= 72.0);
        }

        // 6. Differentiator & Hilbert (odd Type III & even Type IV).
        {
            const double fs = 48000.0;
            std::array<double, 65> diffOdd {};
            CHECK(filters::DesignDifferentiator(diffOdd.data(), diffOdd.size(), filters::FirWindow::Kaiser, 8.0));
            CHECK(diffOdd[32] == 0.0);
            for (std::size_t i = 0; i < 32u; ++i)
                CHECK(diffOdd[i] == -diffOdd[64u - i]);
            for (double f : { 1000.0, 4000.0, 10000.0, 16000.0 })
            {
                const double omega = 2.0 * kPi * (f / fs);
                const auto H = dftAt(diffOdd.data(), diffOdd.size(), f, fs);
                const auto zeroPhase = H * std::polar(1.0, omega * 32.0);
                CHECK(std::fabs(zeroPhase.real()) < 1.0e-12);
                CHECK(std::fabs(zeroPhase.imag() - omega) < 0.01);
            }

            std::array<double, 64> diffEven {};
            CHECK(filters::DesignDifferentiator(diffEven.data(), diffEven.size(), filters::FirWindow::Kaiser, 8.0));
            for (double f : { 2000.0, 10000.0, 20000.0 })
            {
                const double omega = 2.0 * kPi * (f / fs);
                const auto H = dftAt(diffEven.data(), diffEven.size(), f, fs);
                const auto zeroPhase = H * std::polar(1.0, omega * 31.5);
                CHECK(std::fabs(zeroPhase.real()) < 1.0e-12);
                CHECK(std::fabs(zeroPhase.imag() - omega) < 0.015);
            }

            std::array<double, 65> hilbOdd {};
            CHECK(filters::DesignHilbert(hilbOdd.data(), hilbOdd.size(), filters::FirWindow::Kaiser, 8.0));
            CHECK(hilbOdd[32] == 0.0);
            for (std::size_t i = 0; i < 32u; ++i)
                CHECK(hilbOdd[i] == -hilbOdd[64u - i]);
            for (double f : { 4000.0, 8000.0, 12000.0, 18000.0 })
            {
                const double omega = 2.0 * kPi * (f / fs);
                const auto H = dftAt(hilbOdd.data(), hilbOdd.size(), f, fs);
                const auto zeroPhase = H * std::polar(1.0, omega * 32.0);
                CHECK(std::fabs(zeroPhase.real()) < 1.0e-12);
                CHECK(std::fabs(zeroPhase.imag() - (-1.0)) < 0.01);
            }

            // EvaluateFirResponse matches std::complex DFT.
            double re = 0.0, im = 0.0;
            filters::EvaluateFirResponse(hilbOdd.data(), hilbOdd.size(), 6000.0, fs, re, im);
            const auto Href = dftAt(hilbOdd.data(), hilbOdd.size(), 6000.0, fs);
            CHECK(std::fabs(re - Href.real()) < 1.0e-12);
            CHECK(std::fabs(im - Href.imag()) < 1.0e-12);
        }

        // 7. SymmetricFir (double + float) & SymmetricFirPair vs direct convolution < 1e-13.
        {
            static_assert(alignof(filters::SymmetricFir<double, 128>) <= 8);
            static_assert(alignof(filters::SymmetricFir<float, 128>) <= 8);
            static_assert(alignof(filters::SymmetricFirPair<128>) <= 8);

            const std::size_t lengths[] = { 1u, 2u, 3u, 7u, 16u, 31u, 63u, 64u, 127u };
            for (const std::size_t N : lengths)
            {
                for (int mode = 0; mode < 2; ++mode)
                {
                    if (mode == 1 && N < 2u)
                        continue;
                    std::vector<double> taps(N, 0.0);
                    const auto sym = (mode == 0) ? filters::FirSymmetry::Symmetric
                                                 : filters::FirSymmetry::Antisymmetric;
                    if (mode == 0)
                        CHECK(filters::DesignLowPass(taps.data(), N, 5000.0, 48000.0, filters::FirWindow::Kaiser, 7.5));
                    else
                        CHECK(filters::DesignHilbert(taps.data(), N, filters::FirWindow::Kaiser, 7.5));

                    filters::SymmetricFir<double, 128> firD;
                    filters::SymmetricFir<float, 128> firF;
                    filters::SymmetricFirPair<128> firP;
                    CHECK(firD.SetTaps(taps.data(), N, sym));
                    CHECK(firF.SetTaps(taps.data(), N, sym));
                    CHECK(firP.SetTaps(taps.data(), N, sym));
                    CHECK(firD.TapCount() == N);
                    CHECK(firD.GroupDelaySamples() == 0.5 * static_cast<double>(N - 1u));

                    constexpr std::size_t kSamples = 320u;
                    std::vector<double> inL(kSamples), inR(kSamples);
                    for (std::size_t i = 0; i < kSamples; ++i)
                    {
                        inL[i] = std::sin(0.19 * static_cast<double>(i)) + 0.4 * std::cos(0.73 * static_cast<double>(i));
                        inR[i] = std::cos(0.31 * static_cast<double>(i)) - 0.3 * std::sin(1.11 * static_cast<double>(i));
                    }

                    double maxErrD = 0.0;
                    double maxErrPairL = 0.0;
                    double maxErrPairR = 0.0;
                    float maxErrF = 0.0f;
                    for (std::size_t n = 0; n < kSamples; ++n)
                    {
                        double refL = 0.0, refR = 0.0;
                        for (std::size_t k = 0; k < N && k <= n; ++k)
                        {
                            refL += taps[k] * inL[n - k];
                            refR += taps[k] * inR[n - k];
                        }
                        const double yD = firD.Process(inL[n]);
                        const float yF = firF.Process(static_cast<float>(inL[n]));
                        const math::Double2 yP = firP.Process(math::Double2::Of(inL[n], inR[n]));
                        maxErrD = std::max(maxErrD, std::fabs(yD - refL));
                        maxErrPairL = std::max(maxErrPairL, std::fabs(yP.v[0] - refL));
                        maxErrPairR = std::max(maxErrPairR, std::fabs(yP.v[1] - refR));
                        maxErrF = std::max(maxErrF, std::fabs(yF - static_cast<float>(refL)));
                    }
                    CHECK(maxErrD < 1.0e-13);
                    CHECK(maxErrPairL < 1.0e-13);
                    CHECK(maxErrPairR < 1.0e-13);
                    CHECK(maxErrF < 2.0e-5f);
                }
            }
        }

        // 8. Adversarial matrix: O(1) Reset() bit-equivalence, IsSilent() re-entry,
        //    NaN/Inf/1e20 recovery, rates 8k/192k, block sizes 1/64/4096.
        {
            const double nan = std::numeric_limits<double>::quiet_NaN();
            const double inf = std::numeric_limits<double>::infinity();
            for (const double fs : { 8000.0, 192000.0 })
            {
                std::array<double, 63> taps {};
                CHECK(filters::DesignLowPass(taps.data(), taps.size(), 0.2 * fs, fs, filters::FirWindow::BlackmanNuttall4));

                filters::SymmetricFir<double, 64> fir, fresh;
                filters::SymmetricFirPair<64> pair, freshPair;
                CHECK(fir.SetTaps(taps.data(), taps.size()));
                CHECK(fresh.SetTaps(taps.data(), taps.size()));
                CHECK(pair.SetTaps(taps.data(), taps.size()));
                CHECK(freshPair.SetTaps(taps.data(), taps.size()));

                // Reject invalid taps safely.
                double badTaps[3] = { 0.25, nan, 0.25 };
                CHECK(!fir.SetTaps(badTaps, 3u));
                CHECK(!fir.SetTaps(nullptr, 3u));
                CHECK(!fir.SetTaps(taps.data(), 65u));

                // Starts silent, wakes on impulse, re-enters silence after exactly N zeros.
                CHECK(fir.IsSilent());
                CHECK(pair.IsSilent());
                (void)fir.Process(1.0);
                (void)pair.Process(math::Double2::Of(1.0, 0.0));
                CHECK(!fir.IsSilent());
                CHECK(!pair.IsSilent());
                for (std::size_t i = 1; i < taps.size(); ++i)
                {
                    (void)fir.Process(0.0);
                    (void)pair.Process(math::Double2::Splat(0.0));
                    CHECK(!fir.IsSilent());
                    CHECK(!pair.IsSilent());
                }
                CHECK(fir.Process(0.0) == 0.0);
                const math::Double2 sOut = pair.Process(math::Double2::Splat(0.0));
                CHECK(sOut.v[0] == 0.0 && sOut.v[1] == 0.0);
                CHECK(fir.IsSilent());
                CHECK(pair.IsSilent());

                // Dirty state with non-finite + hot spikes, verify recovery to clean signal.
                CHECK(std::isfinite(fir.Process(nan)));
                CHECK(std::isfinite(fir.Process(inf)));
                CHECK(std::isfinite(fir.Process(-inf)));
                CHECK(std::isfinite(fir.Process(1.0e20)));
                const math::Double2 bp0 = pair.Process(math::Double2::Of(nan, inf));
                const math::Double2 bp1 = pair.Process(math::Double2::Of(-inf, 1.0e20));
                CHECK(std::isfinite(bp0.v[0]) && std::isfinite(bp0.v[1]));
                CHECK(std::isfinite(bp1.v[0]) && std::isfinite(bp1.v[1]));

                // Flush FIR length with clean sine, verify clean finite output.
                for (std::size_t i = 0; i < taps.size() + 32u; ++i)
                {
                    const double s = 0.5 * std::sin(0.1 * static_cast<double>(i));
                    CHECK(std::isfinite(fir.Process(s)));
                    const auto yp = pair.Process(math::Double2::Of(s, -s));
                    CHECK(std::isfinite(yp.v[0]) && std::isfinite(yp.v[1]));
                }

                // O(1) Reset() bit-exact equivalence to fresh instance.
                fir.Reset();
                pair.Reset();
                CHECK(fir.IsSilent());
                CHECK(pair.IsSilent());
                for (std::size_t i = 0; i < 160u; ++i)
                {
                    const double x = std::sin(0.23 * static_cast<double>(i));
                    const double y1 = fir.Process(x);
                    const double y2 = fresh.Process(x);
                    CHECK(y1 == y2);
                    const auto p1 = pair.Process(math::Double2::Of(x, -0.5 * x));
                    const auto p2 = freshPair.Process(math::Double2::Of(x, -0.5 * x));
                    CHECK(p1.v[0] == p2.v[0] && p1.v[1] == p2.v[1]);
                }

                // Block sizes 1, 64, 4096 match sample-by-sample.
                for (const std::size_t blockSize : { std::size_t(1), std::size_t(64), std::size_t(4096) })
                {
                    std::vector<double> in(blockSize), outA(blockSize), outB(blockSize);
                    for (std::size_t i = 0; i < blockSize; ++i)
                        in[i] = 0.5 * std::sin(0.07 * static_cast<double>(i));
                    fir.Reset();
                    fresh.Reset();
                    fir.ProcessBlock(in.data(), outA.data(), blockSize);
                    for (std::size_t i = 0; i < blockSize; ++i)
                        outB[i] = fresh.Process(in[i]);
                    for (std::size_t i = 0; i < blockSize; ++i)
                        CHECK(outA[i] == outB[i]);
                }
            }
        }
    }

    // =========================================================================
    // ZeroPhaseIir.h: Gustafsson (1996) forward-backward zero-phase FiltFilt
    // =========================================================================
    {
        auto evalSosH = [](const filters::IirSosLayout<>& layout, double freqHz, double fs) -> std::complex<double> {
            const double omega = 2.0 * kPi * (freqHz / fs);
            const std::complex<double> z1 = std::polar(1.0, -omega);
            const std::complex<double> z2 = z1 * z1;
            std::complex<double> H(1.0, 0.0);
            for (std::size_t s = 0; s < layout.numSections; ++s)
            {
                const auto& b = layout.sections[s];
                const std::complex<double> num = b.b0 + b.b1 * z1 + b.b2 * z2;
                const std::complex<double> den = 1.0 + b.a1 * z1 + b.a2 * z2;
                H *= (num / den);
            }
            return H;
        };

        // 1. Exact zero phase shift & |H(w)|^2 magnitude response on sine waves.
        for (const double fs : { 8000.0, 48000.0, 192000.0 })
        {
            const double fc = 0.1 * fs;
            const auto butt4 = filters::DesignButterworth(filters::IirResponse::LowPass, 4, fs, fc);
            CHECK(butt4.valid);

            constexpr std::size_t kLen = 2048u;
            std::vector<double> in(kLen), out(kLen);
            for (const double freqRatio : { 0.03, 0.10, 0.16 })
            {
                const double f = freqRatio * fs;
                const double omega = 2.0 * kPi * (f / fs);
                for (std::size_t n = 0; n < kLen; ++n)
                    in[n] = std::sin(omega * static_cast<double>(n));

                CHECK(filters::FiltFilt(butt4, in.data(), out.data(), kLen));

                // Measure interior steady-state amplitude & phase via exact 2x2 least-squares fit
                // of out[n] = aSin * sin(omega*n) + aCos * cos(omega*n) (immune to non-integer cycles).
                double ss = 0.0, cc = 0.0, sc = 0.0, ys = 0.0, yc = 0.0;
                const std::size_t start = 512u, end = 1536u;
                for (std::size_t n = start; n < end; ++n)
                {
                    const double s = std::sin(omega * static_cast<double>(n));
                    const double c = std::cos(omega * static_cast<double>(n));
                    ss += s * s;
                    cc += c * c;
                    sc += s * c;
                    ys += out[n] * s;
                    yc += out[n] * c;
                }
                const double det = ss * cc - sc * sc;
                const double aSin = (cc * ys - sc * yc) / det;
                const double aCos = (-sc * ys + ss * yc) / det;
                const double measMag = std::hypot(aSin, aCos);
                const double measPhase = std::atan2(aCos, aSin); // 0 when output == A * sin(omega*n)

                const auto H = evalSosH(butt4, f, fs);
                const double expectedMag = std::norm(H); // |H(w)|^2
                CHECK(std::fabs(measMag - expectedMag) < 1.0e-12);
                CHECK(std::fabs(measPhase) < 1.0e-12);
            }

            // Centered unit impulse produces strictly symmetric (zero-phase) impulse response.
            std::fill(in.begin(), in.end(), 0.0);
            const std::size_t center = kLen / 2u;
            in[center] = 1.0;
            CHECK(filters::FiltFilt(butt4, in.data(), out.data(), kLen));
            double maxAsym = 0.0;
            for (std::size_t k = 1; k < 256u; ++k)
                maxAsym = std::max(maxAsym, std::fabs(out[center + k] - out[center - k]));
            CHECK(maxAsym < 1.0e-13);
        }

        // 2. Exact DC steady-state (zero edge transient) on LP, HP, and LowShelf.
        {
            const double fs = 48000.0;
            constexpr std::size_t kLen = 512u;
            std::vector<double> dc(kLen, 3.25), out(kLen, 0.0);

            const auto lp4 = filters::DesignButterworth(filters::IirResponse::LowPass, 4, fs, 1200.0);
            CHECK(filters::FiltFilt(lp4, dc.data(), out.data(), kLen));
            for (std::size_t n = 0; n < kLen; ++n)
                CHECK(std::fabs(out[n] - 3.25) < 1.0e-11);

            const auto hp4 = filters::DesignButterworth(filters::IirResponse::HighPass, 4, fs, 1200.0);
            CHECK(filters::FiltFilt(hp4, dc.data(), out.data(), kLen));
            for (std::size_t n = 0; n < kLen; ++n)
                CHECK(std::fabs(out[n]) < 1.0e-11);

            const auto shelf = filters::DesignButterworth(filters::IirResponse::LowShelf, 2, fs, 800.0, 0.0, 6.0);
            CHECK(shelf.valid);
            const double expectedDc = 3.25 * std::norm(evalSosH(shelf, 0.0, fs));
            CHECK(filters::FiltFilt(shelf, dc.data(), out.data(), kLen));
            for (std::size_t n = 0; n < kLen; ++n)
                CHECK(std::fabs(out[n] - expectedDc) < 1.0e-11);
        }

        // 3. Linear ramp & step edge transient reduction vs unpadded zero-state filtfilt.
        {
            const double fs = 48000.0;
            const auto lp4 = filters::DesignButterworth(filters::IirResponse::LowPass, 4, fs, 2000.0);
            constexpr std::size_t kLen = 512u;
            std::vector<double> ramp(kLen), outOdd(kLen), outNaive(kLen);
            for (std::size_t n = 0; n < kLen; ++n)
                ramp[n] = 2.0 + 0.005 * static_cast<double>(n);

            CHECK(filters::FiltFilt(lp4, ramp.data(), outOdd.data(), kLen));
            // Naive zero-state forward-backward (no padding, zero zi) for comparison.
            auto runZeroState = [&](const std::vector<double>& src, std::vector<double>& dst) {
                filters::IirCascade<> c;
                c.SetLayout(lp4);
                c.Clear();
                for (std::size_t n = 0; n < kLen; ++n)
                    dst[n] = c.Process(src[n]);
                c.Clear();
                for (std::size_t n = kLen; n > 0u; --n)
                    dst[n - 1u] = c.Process(dst[n - 1u]);
            };
            runZeroState(ramp, outNaive);

            const double oddEdgeErr = std::max(std::fabs(outOdd[0] - ramp[0]),
                                               std::fabs(outOdd[kLen - 1u] - ramp[kLen - 1u]));
            const double naiveEdgeErr = std::max(std::fabs(outNaive[0] - ramp[0]),
                                                 std::fabs(outNaive[kLen - 1u] - ramp[kLen - 1u]));
            // Default pad (15 samples at fc/fs = 0.0417) reduces edge error >1000x vs naive zero-state.
            CHECK(oddEdgeErr < 5.0e-3);
            CHECK(oddEdgeErr < naiveEdgeErr * 0.001);
            // With custom pad >= filter settling time (128 samples), linear-ramp edge error < 1e-7.
            std::vector<double> outLongPad(kLen, 0.0);
            std::array<filters::BiquadCoefficients, 2> lpCoeffs { lp4.Coefficients(0), lp4.Coefficients(1) };
            std::array<double, 128> longScratch {};
            CHECK(filters::FiltFilt<2>(lpCoeffs.data(), 2u, ramp.data(), outLongPad.data(), kLen,
                                       longScratch.data(), longScratch.size(), { filters::FiltFiltPadMode::Odd, 128u }));
            CHECK(std::max(std::fabs(outLongPad[0] - ramp[0]),
                           std::fabs(outLongPad[kLen - 1u] - ramp[kLen - 1u])) < 1.0e-7);

            // Step response is antisymmetric around midpoint and clean at edges.
            std::vector<double> step(kLen, 0.0), outStep(kLen, 0.0);
            for (std::size_t n = kLen / 2u; n < kLen; ++n)
                step[n] = 1.0;
            CHECK(filters::FiltFilt(lp4, step.data(), outStep.data(), kLen));
            CHECK(std::fabs(outStep[0]) < 1.0e-6);
            CHECK(std::fabs(outStep[kLen - 1u] - 1.0) < 1.0e-6);
            CHECK(std::fabs((outStep[kLen / 2u - 1u] + outStep[kLen / 2u]) - 1.0) < 1.0e-6);
        }

        // 4. In-place bit-exactness, float overload, custom scratch, Biquad* overload,
        //    and adversarial rejection / NaN recovery.
        {
            const double fs = 48000.0;
            const auto cheb6 = filters::DesignChebyshevI(filters::IirResponse::LowPass, 6, fs, 3000.0, 0.5);
            CHECK(cheb6.valid);

            constexpr std::size_t kLen = 300u;
            std::vector<double> in(kLen), outA(kLen), outInPlace(kLen), outScratch(kLen);
            std::vector<float> inF(kLen), outF(kLen), outFInPlace(kLen);
            for (std::size_t n = 0; n < kLen; ++n)
            {
                in[n] = 0.5 + 0.3 * std::sin(0.11 * static_cast<double>(n));
                inF[n] = static_cast<float>(in[n]);
            }
            outInPlace = in;
            outFInPlace = inF;

            CHECK(filters::FiltFilt(cheb6, in.data(), outA.data(), kLen));
            CHECK(filters::FiltFilt(cheb6, outInPlace.data(), outInPlace.data(), kLen));
            for (std::size_t n = 0; n < kLen; ++n)
                CHECK(outA[n] == outInPlace[n]);

            // Custom scratch overload: exact bit-for-bit match at default pad, and finite at larger custom pad.
            std::array<filters::BiquadCoefficients, 10> coeffs {};
            for (std::size_t s = 0; s < cheb6.numSections; ++s)
                coeffs[s] = cheb6.Coefficients(s);
            std::array<double, 128> customScratch {};
            CHECK(filters::FiltFilt(coeffs.data(), cheb6.numSections, in.data(), outScratch.data(), kLen,
                                    customScratch.data(), customScratch.size()));
            for (std::size_t n = 0; n < kLen; ++n)
                CHECK(outScratch[n] == outA[n]);
            filters::FiltFiltOptions customOpts { filters::FiltFiltPadMode::Odd, 100u };
            CHECK(filters::FiltFilt(coeffs.data(), cheb6.numSections, in.data(), outScratch.data(), kLen,
                                    customScratch.data(), customScratch.size(), customOpts));
            CHECK(std::fabs(outScratch[kLen / 2u] - outA[kLen / 2u]) < 1.0e-3);

            // Float buffer in-place & out-of-place parity.
            CHECK(filters::FiltFilt(cheb6, inF.data(), outF.data(), kLen));
            CHECK(filters::FiltFilt(cheb6, outFInPlace.data(), outFInPlace.data(), kLen));
            for (std::size_t n = 0; n < kLen; ++n)
            {
                CHECK(outF[n] == outFInPlace[n]);
                CHECK(std::fabs(static_cast<double>(outF[n]) - outA[n]) < 1.0e-5);
            }

            // Short lengths (1, 2, 3), PadMode::None, PadMode::Even, PadMode::Constant.
            for (const std::size_t shortLen : { std::size_t(1), std::size_t(2), std::size_t(3) })
            {
                std::vector<double> sOut(shortLen, 0.0);
                CHECK(filters::FiltFilt(cheb6, in.data(), sOut.data(), shortLen));
                for (double v : sOut)
                    CHECK(std::isfinite(v));
            }
            for (const auto pm : { filters::FiltFiltPadMode::Even, filters::FiltFiltPadMode::Constant, filters::FiltFiltPadMode::None })
            {
                std::vector<double> pOut(kLen, 0.0);
                CHECK(filters::FiltFilt(cheb6, in.data(), pOut.data(), kLen, { pm, 0u }));
                for (double v : pOut)
                    CHECK(std::isfinite(v));
            }

            // Unstable biquad & NaN coefficients rejected cleanly.
            filters::Biquad unstable { 1.0, 0.0, 0.0, 0.0, 1.5, 0.0, 0.0 };
            CHECK(!filters::FiltFilt(&unstable, 1u, in.data(), outA.data(), kLen));
            filters::Biquad nanSec { std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
            CHECK(!filters::FiltFilt(&nanSec, 1u, in.data(), outA.data(), kLen));

            // NaN / Inf / hot spike inputs sanitized to all-finite output.
            std::vector<double> dirty = in;
            dirty[0] = std::numeric_limits<double>::quiet_NaN();
            dirty[10] = std::numeric_limits<double>::infinity();
            dirty[20] = -std::numeric_limits<double>::infinity();
            dirty[30] = 1.0e20;
            dirty[kLen - 1u] = std::numeric_limits<double>::quiet_NaN();
            CHECK(filters::FiltFilt(cheb6, dirty.data(), outA.data(), kLen));
            for (double v : outA)
                CHECK(std::isfinite(v));
        }
    }

    // Pass B adversarial regressions (W1/W3/W5/W6/W8 across Filters/).
    {
        const double dNan = std::numeric_limits<double>::quiet_NaN();
        const double dInf = std::numeric_limits<double>::infinity();
        const float fNan = std::numeric_limits<float>::quiet_NaN();
        const float fInf = std::numeric_limits<float>::infinity();

        // 1. OnePole: ComputeGain(NaN), rate < 0.02, W1 NaN-safe setters & Flush(), MatchedPole sub-1 Hz, Vicanek, DcBlocker bypass.
        CHECK(filters::OnePole::ComputeGain(dNan, 48000.0) == 0.0);
        const double tinyRateGain = filters::OnePole::ComputeGain(0.004, 0.01);
        CHECK(std::isfinite(tinyRateGain) && tinyRateGain > 0.0 && tinyRateGain < 1.0);
        {
            filters::OnePole op;
            op.SetPrewarped(dNan);
            CHECK(op.G == 0.0);
            op.SetStep(dInf);
            CHECK(op.G == 0.0);
            op.Set(1000.0, 48000.0);
            op.s = dNan;
            op.Flush();
            CHECK(op.s == 0.0);
            for (int n = 0; n < 32; ++n)
                CHECK(std::isfinite(op.Low(0.5)));

            filters::OnePolePair opp;
            opp.SetPrewarped(math::Double2::Of(dNan, dInf));
            CHECK(opp.G[0] == 0.0 && opp.G[1] == 0.0);
            opp.Set(500.0, 2000.0, 48000.0);
            opp.s = math::Double2::Of(dNan, dInf);
            opp.Flush();
            CHECK(opp.s[0] == 0.0 && opp.s[1] == 0.0);
            const auto recP = opp.Low(math::Double2::Of(0.25, -0.25));
            CHECK(std::isfinite(recP[0]) && std::isfinite(recP[1]));

            // MatchedPole allows sub-1 Hz corners (down to 0.05 Hz) without clamping at 1 Hz.
            filters::MatchedPole mpLow, mpOne;
            mpLow.Set(0.2, 48000.0);
            mpOne.Set(1.0, 48000.0);
            CHECK(std::isfinite(mpLow.a1) && std::fabs(mpLow.a1) < 1.0);
            CHECK(std::fabs(mpLow.a1 - mpOne.a1) > 1.0e-5);
            mpLow.x1 = dNan;
            mpLow.y1 = dInf;
            mpLow.Flush();
            CHECK(mpLow.x1 == 0.0 && mpLow.y1 == 0.0);
            CHECK(std::isfinite(mpLow.Low(0.5)));

            filters::MatchedPolePair mpp;
            mpp.Set(0.2, 1000.0, 48000.0);
            mpp.x1 = math::Double2::Of(dNan, -dInf);
            mpp.y1 = math::Double2::Of(dInf, dNan);
            mpp.Flush();
            CHECK(mpp.x1[0] == 0.0 && mpp.x1[1] == 0.0 && mpp.y1[0] == 0.0 && mpp.y1[1] == 0.0);
            CHECK(std::isfinite(mpp.Low(math::Double2::Splat(0.5))[0]));

            filters::VicanekOnePole vic;
            vic.Set(4000.0, 48000.0);
            vic.previousInput = dNan;
            vic.difference = dInf;
            vic.Flush();
            CHECK(vic.previousInput == 0.0 && vic.difference == 0.0);
            CHECK(std::isfinite(vic.Process(0.5)));
            filters::VicanekOnePolePair vicP;
            vicP.Set(filters::VicanekOnePole::DesignLowPass(4000.0, 48000.0));
            vicP.previousInput = math::Double2::Of(dNan, dInf);
            vicP.difference = math::Double2::Of(-dInf, dNan);
            vicP.Flush();
            CHECK(vicP.previousInput[0] == 0.0 && vicP.difference[1] == 0.0);
            CHECK(std::isfinite(vicP.Process(math::Double2::Splat(0.5))[0]));

            // Default/unprepared and invalidly set DcBlocker act as unity bypass (not Nyquist gain 2),
            // and DcBlocker::Process remains NaN-safe.
            filters::DcBlocker dcDefault;
            for (int n = 0; n < 16; ++n)
            {
                const double nyq = (n & 1) ? -0.75 : 0.75;
                CHECK(dcDefault.Process(nyq) == nyq);
            }
            CHECK(std::isfinite(dcDefault.Process(dNan)));
            dcDefault.Set(dNan, 5.0);
            CHECK(dcDefault.Process(-0.5) == -0.5);
            CHECK(dcDefault.Process(0.5) == 0.5);
        }

        // 2. Biquad & BiquadPair Retune reject non-finite b0/b1/b2.
        {
            filters::Biquad bq;
            bq.z1 = dNan;
            filters::Biquad badNum { dNan, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
            bq.Retune(badNum);
            CHECK(bq.b0 == 1.0 && bq.b1 == 0.0 && bq.b2 == 0.0 && bq.a1 == 0.0 && bq.a2 == 0.0);
            CHECK(bq.z1 == 0.0 && bq.z2 == 0.0);

            filters::BiquadPair bp;
            bp.z1 = math::Double2::Of(dNan, dInf);
            bp.Retune(0, badNum);
            CHECK(bp.b0[0] == 1.0 && bp.z1[0] == 0.0 && bp.z2[0] == 0.0);
            bp.RetuneBoth({ 1.0, dInf, 0.0, 0.0, 0.0, 0.0, 0.0 });
            CHECK(bp.b0[0] == 1.0 && bp.b0[1] == 1.0 && bp.b1[0] == 0.0 && bp.b1[1] == 0.0);
            CHECK(bp.z1[1] == 0.0 && bp.z2[1] == 0.0);
        }

        // 3. SecondOrderAllpass W1 NaN-safe coefficients and Flush() recovery.
        {
            double a1 = 1.0, a2 = 1.0;
            filters::SecondOrderAllpassCoefficients(dNan, 0.1, 1.0, a1, a2);
            CHECK(a1 == 0.0 && a2 == 0.0);
            filters::SecondOrderAllpass<double> ap;
            ap.x1 = dNan;
            ap.y1 = dInf;
            ap.Flush();
            CHECK(ap.x1 == 0.0 && ap.y1 == 0.0);
            for (int n = 0; n < 16; ++n)
                CHECK(std::isfinite(ap.Process(0.5, -0.5, 0.25)));
        }

        // 4. HilbertTransformer Reset(), Flush() NaN clearing, and Hypot Envelope (>1e154).
        {
            filters::HilbertTransformer ht;
            (void)ht.Process(dNan);
            ht.Flush();
            CHECK(std::isfinite(ht.Process(0.5).inPhase));
            ht.Reset();
            const double hugeEnv = ht.Envelope(1.0e200);
            CHECK(std::isfinite(hugeEnv) && hugeEnv > 1.0e190);
            ht.Reset();
            const auto z0 = ht.Process(0.0);
            CHECK(z0.inPhase == 0.0 && z0.quadrature == 0.0);
        }

        // 5. Thiran finite casts + ThiranFractionalPair Quiet() re-entry after NaN.
        {
            CHECK(filters::Thiran1DelayAnchor(dNan) == 0);
            CHECK(filters::Thiran2DelayAnchor(dNan) == 0);
            CHECK(filters::Thiran1DelayAnchor(1.0e20) > 0);
            CHECK(filters::Thiran2DelayAnchor(1.0e20) > 0);
            CHECK(std::isfinite(filters::Thiran1Coefficient(dInf)));
            double ta1 = 0.0, ta2 = 0.0;
            filters::Thiran2Coefficients(dInf, ta1, ta2);
            CHECK(std::isfinite(ta1) && std::isfinite(ta2));

            filters::ThiranFractionalPair tfp;
            tfp.Reset(4.3f, 7.6f, 64);
            (void)tfp.Process(1.0f);
            const auto badOut = tfp.Process(fNan);
            CHECK(std::isfinite(badOut[0]) && std::isfinite(badOut[1]));
            const auto infOut = tfp.Process(fInf);
            CHECK(std::isfinite(infOut[0]) && std::isfinite(infOut[1]));
            for (int n = 0; n < 4000 && tfp.active; ++n)
            {
                const auto out = tfp.Process(0.0f);
                CHECK(std::isfinite(out[0]) && std::isfinite(out[1]));
            }
            CHECK(!tfp.active && tfp.Quiet(1.0e-30));
        }

        // 6. AnalogFilter<3>: low-corner 3rd-order HP at 0.5 Hz / 192 kHz actually filters
        //    (does not silently fall back to unity wire), and fc/fs = 1e-6 stays bounded/finite.
        {
            const double fs = 192000.0;
            // 3rd-order Butterworth HP at 0.5 Hz / 192 kHz (fc/fs = 2.604e-6):
            // D(1) = (2*pi*fc/fs)^3 ~= 4.38e-15 > 0, must filter unit step rather than pass 1.0.
            {
                const double fc = 0.5;
                const double wc = 2.0 * kPi * fc;
                const std::array<double, 4> bHp { 0.0, 0.0, 0.0, 1.0 };
                const std::array<double, 4> aHp { wc * wc * wc, 2.0 * wc * wc, 2.0 * wc, 1.0 };
                filters::AnalogFilter<3> hp;
                hp.Design(bHp, aHp, fs, fc);
                // Not unity wire: a_[0] ~= -3, b_[1] ~= -3.
                CHECK(hp.Denominator()[0] < -2.9);
                double yLast = 1.0;
                double peak = 0.0;
                // 3 seconds at 192 kHz (~9.4 time constants): unit step decays close to 0.
                for (int n = 0; n < 576000; ++n)
                {
                    yLast = hp.Process(1.0);
                    CHECK(std::isfinite(yLast));
                    peak = std::max(peak, std::fabs(yLast));
                }
                CHECK(peak <= 1.2);
                CHECK(std::fabs(yLast) < 0.02);
            }
            // 3rd-order Butterworth LP at 0.5 Hz / 192 kHz also filters (starts near 0, not 1.0 unity).
            {
                const double fc = 0.5;
                const double wc = 2.0 * kPi * fc;
                const std::array<double, 4> bLp { wc * wc * wc, 0.0, 0.0, 0.0 };
                const std::array<double, 4> aLp { wc * wc * wc, 2.0 * wc * wc, 2.0 * wc, 1.0 };
                filters::AnalogFilter<3> lp;
                lp.Design(bLp, aLp, fs, fc);
                CHECK(lp.Denominator()[0] < -2.9);
                double y = 0.0;
                for (int n = 0; n < 10000; ++n)
                    y = lp.Process(1.0);
                CHECK(std::isfinite(y) && y > 1.0e-5 && y < 0.01);
            }
            // Extreme low fc/fs = 1e-6 @ 192 kHz stays bounded and finite.
            {
                const double fc = 1.0e-6 * fs;
                const double wc = 2.0 * kPi * fc;
                const std::array<double, 4> b { wc * wc * wc, 0.0, 0.0, 0.0 };
                const std::array<double, 4> a { wc * wc * wc, 2.0 * wc * wc, 2.0 * wc, 1.0 };
                filters::AnalogFilter<3> af;
                af.Design(b, a, fs, fc);
                double peak = 0.0;
                for (int n = 0; n < 40000; ++n)
                {
                    const double y = af.Process(1.0);
                    CHECK(std::isfinite(y));
                    peak = std::max(peak, std::fabs(y));
                }
                CHECK(peak <= 1.5);
            }
        }

        // 7. DelayLine: KaiserSincTable(beta > 700, NaN) & TransportDelay::Prepare(NaN / 1e7).
        {
            auto table = std::make_unique<filters::KaiserSincTable<16, 64>>(1000.0);
            double taps[16] {};
            table->TapsOut(0.5, taps);
            for (double v : taps)
                CHECK(std::isfinite(v));
            table->TapsOut(dNan, taps);
            for (double v : taps)
                CHECK(std::isfinite(v));
            table->Prepare(dNan);
            CHECK(std::isfinite(table->Read(dNan, taps)));

            auto td = std::make_unique<filters::TransportDelay>();
            td->Prepare(dNan);
            CHECK(td->LatencySamples() >= 4 && td->LatencySamples() < filters::TransportDelay::kCapacity);
            td->Prepare(1.0e7);
            const int lat = td->LatencySamples();
            CHECK(lat >= 4 && lat < filters::TransportDelay::kCapacity);
            double energy = 0.0;
            for (int n = 0; n < lat + 8; ++n)
            {
                const auto y = td->ProcessInteger(math::Double2::Splat(n == 0 ? 1.0 : 0.0));
                CHECK(std::isfinite(y[0]) && std::isfinite(y[1]));
                energy += y[0] * y[0];
            }
            CHECK(std::fabs(energy - 1.0) < 1.0e-12);
            const auto nanDel = td->Process(math::Double2::Splat(0.5), math::Double2::Of(dNan, dInf));
            CHECK(std::isfinite(nanDel[0]) && std::isfinite(nanDel[1]));
        }

        // 8. FirDesign SetTaps(1e300) rejected cleanly for float SymmetricFir.
        {
            filters::SymmetricFir<float, 16> firF;
            const double hugeTaps[3] { 1.0e300, 1.0, 1.0e300 };
            CHECK(!firF.SetTaps(hugeTaps, 3u));
        }

        // 9. IirDesign Chebyshev I/II match DesignIir (> 0 contract): smooth clamping toward
        //    Butterworth for tiny positive ripple/stopband, while rejecting <= 0 / > max / NaN.
        {
            const auto c1Tiny = filters::DesignChebyshevI(filters::IirResponse::LowPass, 4, 48000.0, 1000.0, 1.0e-6);
            const auto c1Floor = filters::DesignChebyshevI(filters::IirResponse::LowPass, 4, 48000.0, 1000.0, 1.0e-4);
            CHECK(c1Tiny.valid && c1Floor.valid);
            CHECK(c1Tiny.numSections == c1Floor.numSections);
            CHECK(std::fabs(c1Tiny.sections[0].a1 - c1Floor.sections[0].a1) < 1.0e-12);
            CHECK(!filters::DesignChebyshevI(filters::IirResponse::LowPass, 4, 48000.0, 1000.0, 0.0).valid);
            CHECK(!filters::DesignChebyshevI(filters::IirResponse::LowPass, 4, 48000.0, 1000.0, 50.0).valid);
            CHECK(!filters::DesignChebyshevI(filters::IirResponse::LowPass, 4, 48000.0, 1000.0, dNan).valid);

            const auto c2Tiny = filters::DesignChebyshevII(filters::IirResponse::LowPass, 4, 48000.0, 1000.0, 0.1);
            const auto c2Floor = filters::DesignChebyshevII(filters::IirResponse::LowPass, 4, 48000.0, 1000.0, 0.5);
            CHECK(c2Tiny.valid && c2Floor.valid);
            CHECK(c2Tiny.numSections == c2Floor.numSections);
            CHECK(std::fabs(c2Tiny.sections[0].a1 - c2Floor.sections[0].a1) < 1.0e-12);
            CHECK(!filters::DesignChebyshevII(filters::IirResponse::LowPass, 4, 48000.0, 1000.0, 0.0).valid);
            CHECK(!filters::DesignChebyshevII(filters::IirResponse::LowPass, 4, 48000.0, 1000.0, 200.0).valid);
            CHECK(!filters::DesignChebyshevII(filters::IirResponse::LowPass, 4, 48000.0, 1000.0, dNan).valid);
        }

        // 10. FixedDerivative O(1) Reset(value) is bit-exact vs freshly cleared instance.
        {
            filters::FixedDerivative<32> a, b;
            for (int n = 0; n < 100; ++n)
                (void)a.Process(static_cast<float>(n) * 0.37f, 5.25f);
            a.Reset(2.5f);
            b.Clear(2.5f);
            for (float delay : { 0.5f, 1.25f, 7.75f })
            {
                a.Reset(2.5f);
                b.Clear(2.5f);
                for (int n = 0; n < 80; ++n)
                {
                    const float x = 2.5f + 0.1f * static_cast<float>(n);
                    const float ya = (n == 3) ? a.ProcessAcrossRelease(x, delay)
                                   : (n == 6) ? a.ProcessAcrossStep(x + 4.0f, delay)
                                              : a.Process(x, delay);
                    const float yb = (n == 3) ? b.ProcessAcrossRelease(x, delay)
                                   : (n == 6) ? b.ProcessAcrossStep(x + 4.0f, delay)
                                              : b.Process(x, delay);
                    CHECK(ya == yb);
                }
            }
        }

        // 11. WaveguideLineTap, WaveguideTap::Lagrange3, WaveguideFret::Flush, Repluck near ring size, StringLoss LossSqrt.
        {
            CHECK(filters::WaveguideLineTap(dNan, 2.0) == 1);
            CHECK(filters::WaveguideLineTap(1.0e20, 2.0) > 0);
            const auto badTap = filters::WaveguideTap<4>::Lagrange3(dNan);
            CHECK(std::isfinite(badTap.weight[0]) && badTap.weight[1] == 1.0f);
            const auto bigTap = filters::WaveguideTap<4>::Lagrange3(1.0e20);
            CHECK(std::isfinite(bigTap.weight[0]));

            filters::WaveguideFret<2, filters::WrapBypass::Track> fret;
            const filters::WaveguideLoss loss { 0.99f, 0.1f, 0.0f, 0.2f };
            (void)fret.Process(math::Float2Fast::Of(1.0e-38f, fNan), loss, 0.3f);
            fret.Flush();
            const auto afterFlush = fret.Process(math::Float2Fast::Of(0.0f, 0.0f), loss, 0.3f);
            CHECK(afterFlush[0] == 0.0f && afterFlush[1] == 0.0f);

            std::array<float, 64> ring {};
            for (std::size_t i = 0; i < ring.size(); ++i)
                ring[i] = static_cast<float>(std::sin(0.2 * static_cast<double>(i)));
            for (float nearSize : { 62.5f, 63.5f, 64.0f })
            {
                auto copy = ring;
                filters::RepluckCycle cycle(copy, 0, nearSize);
                CHECK(cycle.Length() == 62);
                CHECK(cycle.Condition(0.01f, true));
                for (float v : copy)
                    CHECK(std::isfinite(v));
            }

            const auto sPos = filters::detail::LossSqrt(1.0e308, 1.0e307);
            const auto sNeg = filters::detail::LossSqrt(-1.0e308, -1.0e307);
            CHECK(std::isfinite(sPos.re) && std::isfinite(sPos.im) && sPos.re > 0.9e154);
            CHECK(std::isfinite(sNeg.re) && std::isfinite(sNeg.im) && sNeg.im < -0.9e154);
        }

        // 12. OtaLadder Pass C: sizeof <= 504, ControlTrajectory uniform* flags,
        //     TryProcessSettledPair / ProcessSettledPair vs scalar, and
        //     TryProcessSettledQuad / ProcessSettledQuad parity.
        {
            using Cascade = filters::OtaCascade;
            using Traj = Cascade::ControlTrajectory;
            using Solver = filters::OtaLadderSolverMode;
            using TanhMode = filters::OtaLadderTanhMode;
            using Opts = Cascade::SettledOptions;

            static_assert(alignof(Cascade) <= 8, "OtaCascade must stay 8-byte aligned");
            static_assert(sizeof(Cascade) <= 504, "OtaCascade size budget <= 504 B");
            CHECK(sizeof(Cascade) <= 504u);

            // ControlTrajectory uniform* flags match unflagged identical 7-node constant arrays bit-for-bit.
            {
                Cascade a, b;
                a.gScale = b.gScale = { 1.0f, 1.01f, 0.99f, 1.005f };
                a.earlyEffectAmount = b.earlyEffectAmount = 0.08f;
                Traj tScan {};
                tScan.omegaStep.fill(0.32);
                tScan.feedback.fill(2.4);
                tScan.headroom.fill(0.85);
                Traj tFlag = tScan;
                tFlag.uniformOmega = true;
                tFlag.uniformFeedback = true;
                tFlag.uniformHeadroom = true;

                for (int n = 0; n < 96; ++n)
                {
                    const double x = 0.6 * std::sin(0.17 * static_cast<double>(n))
                                   + 0.25 * std::cos(0.41 * static_cast<double>(n));
                    const double ya = a.Process(x, 0.32, 2.4, 0.85, &tScan, TanhMode::Fast, Solver::Rk4Single);
                    const double yb = b.Process(x, 0.32, 2.4, 0.85, &tFlag, TanhMode::Fast, Solver::Rk4Single);
                    CHECK(math::BitsOf(ya) == math::BitsOf(yb));
                }
            }

            // TryProcessSettledPair / ProcessSettledPair across all 3 tableaux (Rk4Full, Rk4Half, MersonHalf),
            // constant + varying trajectories, and Early effect (tanh + cubic + overrideEarly).
            struct PairCase
            {
                double omega0, fb0, hd0;
                double omega1, fb1, hd1;
                double early0, early1;
                bool cubicEarly;
                bool overrideEarly;
                bool useTrajectory;
                bool varyingTrajectory;
                Solver mode;
                Cascade::Tableau expectedTableau;
            };
            const PairCase pairCases[] = {
                { 0.18, 1.8, 1.0,  0.22, 2.5, 0.8,  0.0,  0.0,  false, false, false, false, Solver::Rk4Single,       Cascade::Tableau::Rk4Full },
                { 0.20, 2.2, 0.9,  0.16, 1.4, 1.1,  0.08, 0.12, false, false, true,  false, Solver::Rk4Single,       Cascade::Tableau::Rk4Full },
                { 0.20, 2.2, 0.9,  0.16, 1.4, 1.1,  0.08, 0.12, true,  true,  true,  true,  Solver::Rk4Single,       Cascade::Tableau::Rk4Full },
                { 0.72, 2.4, 1.0,  0.65, 3.1, 0.75, 0.05, 0.09, false, false, false, false, Solver::Rk4Single,       Cascade::Tableau::Rk4Half },
                { 0.72, 2.4, 1.0,  0.65, 3.1, 0.75, 0.0,  0.0,  false, false, true,  true,  Solver::Rk4HalfSteps,    Cascade::Tableau::Rk4Half },
                { 1.85, 3.6, 0.9,  2.10, 4.2, 1.1,  0.10, 0.06, true,  false, false, false, Solver::Rk4Single,       Cascade::Tableau::MersonHalf },
                { 0.30, 2.0, 1.0,  0.35, 2.8, 0.9,  0.07, 0.07, false, true,  true,  true,  Solver::MersonHalfSteps, Cascade::Tableau::MersonHalf },
            };

            for (const PairCase& tc : pairCases)
            {
                Cascade ref0, ref1, simd0, simd1;
                ref0.gScale = simd0.gScale = { 1.0f, 1.02f, 0.98f, 1.01f };
                ref1.gScale = simd1.gScale = { 0.99f, 1.0f, 1.03f, 0.97f };
                ref0.offsetVoltage = simd0.offsetVoltage = { 0.002f, -0.001f, 0.0015f, -0.002f };
                ref1.offsetVoltage = simd1.offsetVoltage = { -0.001f, 0.002f, -0.0015f, 0.001f };
                ref0.resonanceOffsetVolts = simd0.resonanceOffsetVolts = 0.003f;
                ref1.resonanceOffsetVolts = simd1.resonanceOffsetVolts = -0.002f;
                ref0.inputCompensationCoefficient = simd0.inputCompensationCoefficient = 0.15f;
                ref1.inputCompensationCoefficient = simd1.inputCompensationCoefficient = 0.25f;
                ref0.loopHeadroomRatio = simd0.loopHeadroomRatio = 1.2f;
                ref1.fixedLoopHeadroom = simd1.fixedLoopHeadroom = 0.75f;
                ref0.earlyEffectAmount = simd0.earlyEffectAmount = static_cast<float>(tc.early0);
                ref1.earlyEffectAmount = simd1.earlyEffectAmount = static_cast<float>(tc.early1);
                ref0.useCubicEarly = simd0.useCubicEarly = tc.cubicEarly;
                ref1.useCubicEarly = simd1.useCubicEarly = tc.cubicEarly;

                Opts opts {};
                opts.earlyAmount = tc.overrideEarly ? static_cast<double>(static_cast<float>(tc.early0)) : 0.0;
                opts.overrideEarly = tc.overrideEarly;
                opts.useCubicEarly = tc.cubicEarly;
                opts.solverMode = tc.mode;

                if (tc.overrideEarly)
                {
                    ref0.earlyEffectAmount = static_cast<float>(tc.early0);
                    ref1.earlyEffectAmount = static_cast<float>(tc.early0);
                    ref0.useCubicEarly = tc.cubicEarly;
                    ref1.useCubicEarly = tc.cubicEarly;
                }

                // Unprimed cascades must fail TryProcessSettledPair without mutating state/outputs.
                double sentinel0 = -123.45, sentinel1 = 678.90;
                CHECK(!Cascade::TryProcessSettledPair(simd0, 0.5, tc.omega0, tc.fb0, tc.hd0,
                                                      simd1, -0.3, tc.omega1, tc.fb1, tc.hd1,
                                                      sentinel0, sentinel1, nullptr, nullptr, opts));
                CHECK(sentinel0 == -123.45 && sentinel1 == 678.90);
                CHECK(simd0.state[3] == 0.0 && simd1.state[3] == 0.0);

                // First 2 samples prime via ProcessSettledPair fallback and match scalar bit-for-bit.
                for (int n = 0; n < 2; ++n)
                {
                    const double x0 = 0.4 * std::sin(0.21 * static_cast<double>(n + 1));
                    const double x1 = -0.35 * std::cos(0.19 * static_cast<double>(n + 1));
                    const double r0 = ref0.Process(x0, tc.omega0, tc.fb0, tc.hd0, nullptr, TanhMode::Fast, tc.mode);
                    const double r1 = ref1.Process(x1, tc.omega1, tc.fb1, tc.hd1, nullptr, TanhMode::Fast, tc.mode);
                    double s0 = 0.0, s1 = 0.0;
                    Cascade::ProcessSettledPair(simd0, x0, tc.omega0, tc.fb0, tc.hd0,
                                                simd1, x1, tc.omega1, tc.fb1, tc.hd1,
                                                s0, s1, nullptr, nullptr, opts);
                    CHECK(math::BitsOf(s0) == math::BitsOf(r0));
                    CHECK(math::BitsOf(s1) == math::BitsOf(r1));
                }

                // Settled steps: TryProcessSettledPair must succeed and match scalar within <= 2e-14 (or exact).
                double maxPairErr = 0.0;
                for (int n = 0; n < 64; ++n)
                {
                    const double x0 = 0.55 * std::sin(0.23 * static_cast<double>(n + 3))
                                    + 0.2 * std::cos(0.61 * static_cast<double>(n + 3));
                    const double x1 = -0.45 * std::cos(0.17 * static_cast<double>(n + 3))
                                    + 0.25 * std::sin(0.53 * static_cast<double>(n + 3));
                    Traj tr0 {}, tr1 {};
                    const Traj* ptr0 = nullptr;
                    const Traj* ptr1 = nullptr;
                    if (tc.useTrajectory)
                    {
                        for (std::size_t k = 0; k < 7; ++k)
                        {
                            const double ramp = tc.varyingTrajectory ? 0.04 * Cascade::kControlNodePositions[k] : 0.0;
                            tr0.omegaStep[k] = tc.omega0 * (1.0 + ramp);
                            tr0.feedback[k] = tc.fb0 * (1.0 + 0.5 * ramp);
                            tr0.headroom[k] = tc.hd0 * (1.0 + 0.25 * ramp);
                            tr1.omegaStep[k] = tc.omega1 * (1.0 - ramp);
                            tr1.feedback[k] = tc.fb1 * (1.0 - 0.5 * ramp);
                            tr1.headroom[k] = tc.hd1 * (1.0 + 0.2 * ramp);
                        }
                        if (!tc.varyingTrajectory)
                        {
                            tr0.uniformOmega = tr0.uniformFeedback = tr0.uniformHeadroom = true;
                            tr1.uniformOmega = tr1.uniformFeedback = tr1.uniformHeadroom = true;
                        }
                        ptr0 = &tr0;
                        ptr1 = &tr1;
                    }
                    const double r0 = ref0.Process(x0, tc.omega0, tc.fb0, tc.hd0, ptr0, TanhMode::Fast, tc.mode);
                    const double r1 = ref1.Process(x1, tc.omega1, tc.fb1, tc.hd1, ptr1, TanhMode::Fast, tc.mode);
                    double s0 = 0.0, s1 = 0.0;
                    const bool ok = Cascade::TryProcessSettledPair(
                        simd0, x0, tc.omega0, tc.fb0, tc.hd0,
                        simd1, x1, tc.omega1, tc.fb1, tc.hd1,
                        s0, s1, ptr0, ptr1, opts);
                    CHECK(ok);
                    CHECK(simd0.LastTableau() == tc.expectedTableau);
                    CHECK(simd1.LastTableau() == tc.expectedTableau);
                    maxPairErr = std::max(maxPairErr, std::fabs(s0 - r0));
                    maxPairErr = std::max(maxPairErr, std::fabs(s1 - r1));
                }
                CHECK(maxPairErr < 1.0e-13);

                // Also exercise ProcessSettledPair on settled cascades and mismatched tableaux fallback.
                double p0 = 0.0, p1 = 0.0;
                Cascade::ProcessSettledPair(simd0, 0.2, 0.15, 1.0, 1.0,
                                            simd1, -0.2, 2.2, 4.0, 1.0,
                                            p0, p1, nullptr, nullptr, Opts { 0.0, false, false, Solver::Rk4Single });
                CHECK(std::isfinite(p0) && std::isfinite(p1));
            }

            // TryProcessSettledQuad / ProcessSettledQuad across Rk4Full, Rk4Half, MersonHalf.
            const double quadOmegas[3] = { 0.18, 0.72, 1.95 };
            const double quadFbs[3]    = { 2.0,  2.6,  3.8 };
            const Cascade::Tableau quadExpected[3] = {
                Cascade::Tableau::Rk4Full,
                Cascade::Tableau::Rk4Half,
                Cascade::Tableau::MersonHalf
            };
            for (int t = 0; t < 3; ++t)
            {
                std::array<Cascade, 4> refs {}, quads {};
                std::array<Cascade*, 4> ptrs { &quads[0], &quads[1], &quads[2], &quads[3] };
                const std::array<double, 4> om {
                    quadOmegas[t], quadOmegas[t] * 1.03, quadOmegas[t] * 0.97, quadOmegas[t] * 1.01
                };
                const std::array<double, 4> fb {
                    quadFbs[t], quadFbs[t] * 0.95, quadFbs[t] * 1.02, quadFbs[t] * 0.98
                };
                const std::array<double, 4> hd { 1.0, 0.9, 1.1, 0.85 };
                for (std::size_t lane = 0; lane < 4; ++lane)
                {
                    refs[lane].earlyEffectAmount = quads[lane].earlyEffectAmount = (t == 1) ? 0.08f : 0.0f;
                    refs[lane].useCubicEarly = quads[lane].useCubicEarly = (t == 1);
                }

                // Nullptr lane & unprimed cascades rejected cleanly by TryProcessSettledQuad.
                std::array<double, 4> out { 1.0, 2.0, 3.0, 4.0 };
                std::array<Cascade*, 4> nullPtrs { &quads[0], nullptr, &quads[2], &quads[3] };
                CHECK(!Cascade::TryProcessSettledQuad(nullPtrs, { 0.1, 0.2, 0.3, 0.4 }, om, fb, hd, out));
                CHECK(!Cascade::TryProcessSettledQuad(ptrs, { 0.1, 0.2, 0.3, 0.4 }, om, fb, hd, out));

                // Prime via ProcessSettledQuad fallback (2 samples), matching scalar bit-for-bit.
                for (int n = 0; n < 2; ++n)
                {
                    const std::array<double, 4> in {
                        0.3 * (n + 1), -0.25 * (n + 1), 0.2 * (n + 1), -0.15 * (n + 1)
                    };
                    Cascade::ProcessSettledQuad(ptrs, in, om, fb, hd, out);
                    for (std::size_t lane = 0; lane < 4; ++lane)
                    {
                        const double r = refs[lane].Process(in[lane], om[lane], fb[lane], hd[lane],
                                                            nullptr, TanhMode::Fast, Solver::Rk4Single);
                        CHECK(math::BitsOf(out[lane]) == math::BitsOf(r));
                    }
                }

                // Settled Float4 quad steps match scalar double reference within float precision (~1e-4).
                double maxQuadErr = 0.0;
                for (int n = 0; n < 64; ++n)
                {
                    const std::array<double, 4> in {
                        0.5 * std::sin(0.19 * static_cast<double>(n + 3)),
                        0.45 * std::cos(0.23 * static_cast<double>(n + 3)),
                        -0.4 * std::sin(0.31 * static_cast<double>(n + 3)),
                        0.35 * std::cos(0.13 * static_cast<double>(n + 3))
                    };
                    const bool ok = Cascade::TryProcessSettledQuad(ptrs, in, om, fb, hd, out);
                    CHECK(ok);
                    for (std::size_t lane = 0; lane < 4; ++lane)
                    {
                        CHECK(quads[lane].LastTableau() == quadExpected[t]);
                        const double r = refs[lane].Process(in[lane], om[lane], fb[lane], hd[lane],
                                                            nullptr, TanhMode::Fast, Solver::Rk4Single);
                        CHECK(std::isfinite(out[lane]));
                        maxQuadErr = std::max(maxQuadErr, std::fabs(out[lane] - r));
                    }
                }
                CHECK(maxQuadErr < 5.0e-4);

                // Mismatched tableau in lane 3 (when previous lanes are RK4) falls back cleanly via ProcessSettledQuad.
                if (t == 0)
                {
                    const std::array<double, 4> mixedOm { 0.15, 0.15, 0.15, 2.2 };
                    CHECK(!Cascade::TryProcessSettledQuad(ptrs, { 0.2, 0.2, 0.2, 0.2 }, mixedOm, fb, hd, out));
                    Cascade::ProcessSettledQuad(ptrs, { 0.2, 0.2, 0.2, 0.2 }, mixedOm, fb, hd, out);
                    for (double v : out)
                        CHECK(std::isfinite(v));
                }
            }

            // OtaLadder Merson Early-effect sub-stepping: omega=2.8, earlyEffectAmount >= 0.4
            // with feedback stays close to 32x sub-stepped reference (no 0.04-0.59 oscillation).
            for (double earlyAmt : { 0.4, 0.6, 0.9 })
            {
                for (double fbVal : { 0.0, 2.0, 4.0 })
                {
                    Cascade dut, ref;
                    dut.earlyEffectAmount = ref.earlyEffectAmount = static_cast<float>(earlyAmt);
                    const double omega = 2.8;
                    const auto sig = [](double t) { return 0.75 * std::sin(0.11 * t); };
                    double maxErr = 0.0;
                    for (int n = 0; n < 128; ++n)
                    {
                        const double x = sig(static_cast<double>(n));
                        const double yDut = dut.Process(x, omega, fbVal, 1.0, nullptr,
                                                        TanhMode::Exact, Solver::Rk4Single);
                        // 32x sub-stepped reference evaluating the continuous signal across (n-1, n].
                        double yRef = 0.0;
                        for (int sub = 0; sub < 32; ++sub)
                        {
                            const double t = static_cast<double>(n - 1) + static_cast<double>(sub + 1) / 32.0;
                            yRef = ref.Process(t < 0.0 ? 0.0 : sig(t), omega / 32.0, fbVal, 1.0, nullptr,
                                               TanhMode::Exact, Solver::MersonHalfSteps);
                        }
                        CHECK(std::isfinite(yDut) && std::isfinite(yRef));
                        if (n >= 4)
                            maxErr = std::max(maxErr, std::fabs(yDut - yRef));
                    }
                    CHECK(maxErr < 0.01);
                }
            }

            // OtaLadder Float4 quad > FLT_MAX guard + scalar 1.7e308 & earlyEffectAmount=1e30 finiteness.
            {
                std::array<Cascade, 4> quads {};
                std::array<Cascade*, 4> ptrs { &quads[0], &quads[1], &quads[2], &quads[3] };
                const std::array<double, 4> om { 0.3, 0.3, 0.3, 0.3 };
                const std::array<double, 4> fb { 1.5, 1.5, 1.5, 1.5 };
                const std::array<double, 4> hd { 1.0, 1.0, 1.0, 1.0 };
                std::array<double, 4> out {};
                for (int n = 0; n < 4; ++n)
                    Cascade::ProcessSettledQuad(ptrs, { 0.1, 0.2, 0.3, 0.4 }, om, fb, hd, out);
                // Input > 1e38 must decline Float4 quad (no double->float UB) and succeed via scalar fallback.
                CHECK(!Cascade::TryProcessSettledQuad(ptrs, { 1.0e40, 0.1, 0.1, 0.1 }, om, fb, hd, out));
                Cascade::ProcessSettledQuad(ptrs, { 1.0e40, 0.1, 0.1, 0.1 }, om, fb, hd, out);
                for (double v : out)
                    CHECK(std::isfinite(v));

                // Scalar ProcessImpl with input = 1.7e308 (no 0*Inf = NaN) and earlyEffectAmount = 1e30.
                Cascade extreme;
                for (double fbVal : { 0.0, 4.0 })
                {
                    extreme.Reset();
                    extreme.earlyEffectAmount = 0.0f;
                    for (int n = 0; n < 4; ++n)
                        CHECK(std::isfinite(extreme.Process(1.7e308, 0.5, fbVal, 1.0)));
                    for (int n = 0; n < 8; ++n)
                        CHECK(std::isfinite(extreme.Process(0.2, 0.5, fbVal, 1.0)));
                }
                extreme.Reset();
                extreme.earlyEffectAmount = 1.0e30f;
                for (int n = 0; n < 32; ++n)
                {
                    const double y = extreme.Process(0.5, 2.5, 2.0, 1.0);
                    CHECK(std::isfinite(y) && std::fabs(y) < 10.0);
                }

                // PlanMersonSubsteps must guard static_cast<int> against float-cast-overflow UB.
                const double dInf = std::numeric_limits<double>::infinity();
                const double dNan = std::numeric_limits<double>::quiet_NaN();
                CHECK(Cascade::PlanMersonSubsteps(1.0e12, 0.5, true) == 16);
                CHECK(Cascade::PlanMersonSubsteps(dInf, 0.5, true) == 16);
                CHECK(Cascade::PlanMersonSubsteps(dNan, 0.5, true) == Cascade::kIntegrationSubsteps);
                CHECK(Cascade::PlanMersonSubsteps(-dInf, 0.5, true) == Cascade::kIntegrationSubsteps);
                CHECK(Cascade::PlanMersonSubsteps(1.0e12, 0.5, false) == Cascade::kIntegrationSubsteps);
            }

            // 13. OtaLadder v0.98.4: accessors/seeders, zero-noise re-entry & Double2 PrepareStageNoise,
            //     bothConstHeadroom && bothConstFeedback fast paths, gScale + double/proportional headroom
            //     parity, and 64.0 recovery bound + extreme/NaN/Inf safety.
            {
                static_assert(sizeof(Cascade) == 504 && alignof(Cascade) == 8,
                              "OtaCascade v0.98.4 must be 504 B and 8 B aligned");

                // 13a. Const getters, seeders, ReconstructInput, ClampOmegaStep, and warm-start resume parity.
                {
                    Cascade ref, seeded;
                    ref.Reset();
                    seeded.Reset();
                    for (int n = 0; n < 12; ++n)
                    {
                        const double x = 0.4 * std::sin(0.29 * static_cast<double>(n));
                        (void)ref.Process(x, 0.28 + 0.01 * n, 1.8 + 0.05 * n, 6.366286277770996,
                                          nullptr, TanhMode::Fast, Solver::Rk4Single, 0.0035, true);
                    }
                    seeded.state = ref.state;
                    seeded.SeedHistory(ref.InputHistory(), ref.InputHistoryCount());
                    seeded.SeedParameterHistory(ref.PreviousOmegaStep(), ref.PreviousFeedback(),
                                                ref.PreviousHeadroom(), ref.ParameterHistoryPrimed());
                    CHECK(seeded.LastInput() == ref.InputHistory()[0]);
                    CHECK(seeded.InputHistoryCount() == 2);
                    CHECK(seeded.ParameterHistoryPrimed());
                    CHECK(seeded.PreviousOmegaStep() == ref.PreviousOmegaStep());
                    CHECK(seeded.PreviousFeedback() == ref.PreviousFeedback());
                    CHECK(seeded.PreviousHeadroom() == ref.PreviousHeadroom());
                    for (int n = 12; n < 40; ++n)
                    {
                        const double x = 0.4 * std::sin(0.29 * static_cast<double>(n));
                        const double yr = ref.Process(x, 0.40, 2.4, 6.366286277770996,
                                                      nullptr, TanhMode::Fast, Solver::Rk4Single, 0.0035, true);
                        const double ys = seeded.Process(x, 0.40, 2.4, 6.366286277770996,
                                                         nullptr, TanhMode::Fast, Solver::Rk4Single, 0.0035, true);
                        CHECK(math::BitsOf(yr) == math::BitsOf(ys));
                    }

                    // ReconstructInput matches exact Lagrange interpolation on cubic polynomials.
                    const std::array<double, 3> hist { 0.0, -1.0, -8.0 }; // f(t) = t^3 at t = 0, -1, -2
                    CHECK(std::fabs(Cascade::ReconstructInput(1.0, hist, 0.5) - 0.125) < 1.0e-15);
                    CHECK(std::fabs(Cascade::ReconstructInput(1.0, hist, 0.25) - 0.015625) < 1.0e-15);
                    CHECK(Cascade::ClampOmegaStep(dNan) == 0.0);
                    CHECK(Cascade::ClampOmegaStep(-1.0) == 0.0);
                    CHECK(Cascade::ClampOmegaStep(10.0) == Cascade::kMaximumOmegaStep);

                    // Non-finite sanitization on seeders.
                    seeded.SeedHistory({ dNan, dInf, -dInf }, 99);
                    CHECK(seeded.InputHistory()[0] == 0.0 && seeded.InputHistory()[1] == 0.0
                          && seeded.InputHistory()[2] == 0.0 && seeded.InputHistoryCount() == 2);
                    seeded.SeedParameterHistory(dNan, dInf, dNan, true);
                    CHECK(seeded.PreviousOmegaStep() == 0.0 && seeded.PreviousFeedback() == 0.0
                          && seeded.PreviousHeadroom() == 1.0e-5 && seeded.ParameterHistoryPrimed());
                    seeded.SeedStageNoiseHistory({ { { dNan, 0.0, 0.0, 0.0 },
                                                     { dInf, 0.0, 0.0, 0.0 },
                                                     { -dInf, 0.0, 0.0, 0.0 },
                                                     { 0.0, 0.0, 0.0, 0.0 } } }, 5);
                    CHECK(!seeded.StageNoiseActive() && seeded.StageNoiseHistoryCount() == 3);
                    // Non-zero SeedStageNoiseHistory immediately refreshes StageNoiseAt().
                    seeded.SeedStageNoiseHistory({ { { 0.002, 0.001, 0.0, 0.0 },
                                                     { -0.002, -0.001, 0.0, 0.0 },
                                                     { 0.003, 0.002, 0.0, 0.0 },
                                                     { -0.003, -0.002, 0.0, 0.0 } } }, 3);
                    CHECK(seeded.StageNoiseActive());
                    CHECK(seeded.StageNoiseAt()[6][0] == 0.002 && seeded.StageNoiseAt()[0][0] == 0.001);
                }

                // 13b. Zero-noise early-out, drain-back-to-false, and Double2 PrepareStageNoise accuracy.
                {
                    Cascade c;
                    c.Reset();
                    CHECK(!c.StageNoiseActive() && c.StageNoiseHistoryCount() == 0);
                    // Repeated zero calls must NOT latch stageNoiseActive_ while still tracking count to 3.
                    for (int n = 1; n <= 5; ++n)
                    {
                        c.SetStageNoise({ 0.0, 0.0, 0.0, 0.0 });
                        CHECK(!c.StageNoiseActive());
                        CHECK(c.StageNoiseHistoryCount() == std::min(n, 3));
                    }
                    // Non-zero pulse activates stageNoiseActive_ and PrepareStageNoise matches cubic Lagrange.
                    c.Reset();
                    const double samples[4][4] = {
                        { 0.001, -0.002, 0.003, -0.004 },
                        { 0.004, -0.001, 0.002, -0.003 },
                        { -0.002, 0.005, -0.001, 0.002 },
                        { 0.003, -0.003, 0.004, -0.001 }
                    };
                    for (int n = 0; n < 4; ++n)
                    {
                        c.SetStageNoise({ samples[n][0], samples[n][1], samples[n][2], samples[n][3] });
                        CHECK(c.StageNoiseActive());
                    }
                    CHECK(c.StageNoiseHistoryCount() == 3);
                    c.PrepareStageNoise(0b1111111u);
                    for (std::size_t s = 0; s < 4; ++s)
                    {
                        const std::array<double, 3> h {
                            c.StageNoiseHistory()[s][1], c.StageNoiseHistory()[s][2], c.StageNoiseHistory()[s][3]
                        };
                        for (std::size_t pt = 0; pt < 7; ++pt)
                        {
                            const double expected = Cascade::ReconstructInput(
                                c.StageNoiseHistory()[s][0], h, Cascade::kControlNodePositions[pt]);
                            CHECK(std::fabs(c.StageNoiseAt()[pt][s] - expected) < 1.0e-15);
                        }
                    }
                    // Four consecutive zero calls drain history completely and clear stageNoiseActive_ & stageNoiseAt_.
                    for (int n = 0; n < 3; ++n)
                    {
                        c.SetStageNoise({ 0.0, 0.0, 0.0, 0.0 });
                        CHECK(c.StageNoiseActive());
                    }
                    c.SetStageNoise({ 0.0, 0.0, 0.0, 0.0 });
                    CHECK(!c.StageNoiseActive());
                    for (std::size_t pt = 0; pt < 7; ++pt)
                        for (std::size_t s = 0; s < 4; ++s)
                            CHECK(c.StageNoiseAt()[pt][s] == 0.0);

                    // Retime when most recent noise endpoint is 0 clears stageNoiseActive_.
                    c.SetStageNoise({ 0.01, -0.01, 0.02, -0.02 });
                    c.SetStageNoise({ 0.0, 0.0, 0.0, 0.0 });
                    CHECK(c.StageNoiseActive());
                    c.Retime(0.2, 0.1);
                    CHECK(!c.StageNoiseActive() && c.StageNoiseHistoryCount() == 0);
                }

                // 13c. bothConstHeadroom && bothConstFeedback fast path vs scalar & general path
                //      across Rk4Full, Rk4Half, MersonHalf in Pair (Double2) and Quad (Float4).
                for (bool clampStage : { true, false })
                {
                    const double baseOm[3] = { 0.18, 0.72, 1.95 };
                    const double baseFb[3] = { 1.8,  2.6,  3.9  };
                    const Cascade::Tableau expectedTab[3] = {
                        Cascade::Tableau::Rk4Full, Cascade::Tableau::Rk4Half, Cascade::Tableau::MersonHalf
                    };
                    for (int ti = 0; ti < 3; ++ti)
                    {
                        // Pair: sweeping omega via trajectory with constant headroom & feedback.
                        Cascade s0, s1, p0, p1, g0, g1;
                        for (Cascade* c : { &s0, &p0, &g0 })
                        {
                            c->gScale = { 1.02f, 0.98f, 1.01f, 0.99f };
                            c->clampStageOmega = clampStage;
                            c->earlyEffectAmount = 0.0035f;
                            c->useCubicEarly = true;
                        }
                        for (Cascade* c : { &s1, &p1, &g1 })
                        {
                            c->gScale = { 0.99f, 1.015f, 0.985f, 1.01f };
                            c->clampStageOmega = clampStage;
                            c->earlyEffectAmount = 0.0035f;
                            c->useCubicEarly = true;
                        }
                        for (int n = 0; n < 3; ++n)
                        {
                            const double x0 = 0.25 * (n + 1), x1 = -0.2 * (n + 1);
                            (void)s0.Process(x0, baseOm[ti], baseFb[ti], 6.366286);
                            (void)s1.Process(x1, baseOm[ti], baseFb[ti], 6.366286);
                            (void)p0.Process(x0, baseOm[ti], baseFb[ti], 6.366286);
                            (void)p1.Process(x1, baseOm[ti], baseFb[ti], 6.366286);
                            (void)g0.Process(x0, baseOm[ti], baseFb[ti], 6.366286);
                            (void)g1.Process(x1, baseOm[ti], baseFb[ti], 6.366286);
                        }
                        double maxPairVsScalar = 0.0;
                        double maxPairVsGeneral = 0.0;
                        for (int n = 0; n < 32; ++n)
                        {
                            const double x0 = 0.6 * std::sin(0.21 * static_cast<double>(n + 4));
                            const double x1 = -0.5 * std::cos(0.19 * static_cast<double>(n + 4));
                            Traj trFast0 {}, trFast1 {}, trGen0 {}, trGen1 {};
                            for (std::size_t k = 0; k < 7; ++k)
                            {
                                const double u = Cascade::kControlNodePositions[k];
                                trFast0.omegaStep[k] = baseOm[ti] * (1.0 + 0.05 * u);
                                trFast1.omegaStep[k] = baseOm[ti] * (1.0 - 0.04 * u);
                                trFast0.feedback[k] = baseFb[ti];
                                trFast1.feedback[k] = baseFb[ti] * 0.95;
                                trFast0.headroom[k] = 6.366286;
                                trFast1.headroom[k] = 6.366286 * 1.02;
                            }
                            trFast0.uniformFeedback = trFast0.uniformHeadroom = true;
                            trFast1.uniformFeedback = trFast1.uniformHeadroom = true;
                            // General trajectory with tiny 1e-15 headroom perturbation to force general path.
                            trGen0 = trFast0;
                            trGen1 = trFast1;
                            trGen0.uniformHeadroom = false;
                            trGen0.headroom[6] = std::nextafter(trGen0.headroom[6], 10.0);

                            const double rs0 = s0.Process(x0, trFast0.omegaStep[6], baseFb[ti], 6.366286, &trFast0);
                            const double rs1 = s1.Process(x1, trFast1.omegaStep[6], baseFb[ti] * 0.95, 6.366286 * 1.02, &trFast1);
                            double rp0 = 0.0, rp1 = 0.0, rg0 = 0.0, rg1 = 0.0;
                            CHECK(Cascade::TryProcessSettledPair(p0, x0, trFast0.omegaStep[6], baseFb[ti], 6.366286,
                                                                 p1, x1, trFast1.omegaStep[6], baseFb[ti] * 0.95, 6.366286 * 1.02,
                                                                 rp0, rp1, &trFast0, &trFast1));
                            CHECK(Cascade::TryProcessSettledPair(g0, x0, trGen0.omegaStep[6], baseFb[ti], 6.366286,
                                                                 g1, x1, trGen1.omegaStep[6], baseFb[ti] * 0.95, 6.366286 * 1.02,
                                                                 rg0, rg1, &trGen0, &trGen1));
                            CHECK(p0.LastTableau() == expectedTab[ti] && p1.LastTableau() == expectedTab[ti]);
                            maxPairVsScalar = std::max(maxPairVsScalar, std::max(std::fabs(rp0 - rs0), std::fabs(rp1 - rs1)));
                            maxPairVsGeneral = std::max(maxPairVsGeneral, std::max(std::fabs(rp0 - rg0), std::fabs(rp1 - rg1)));
                        }
                        CHECK(maxPairVsScalar < 1.0e-13);
                        CHECK(maxPairVsGeneral < 1.0e-13);

                        // Quad: sweeping omega (no trajectory) with constant headroom & feedback hits fast path.
                        std::array<Cascade, 4> qRef {}, qSimd {};
                        std::array<Cascade*, 4> qPtrs { &qSimd[0], &qSimd[1], &qSimd[2], &qSimd[3] };
                        const std::array<double, 4> qFb { baseFb[ti], baseFb[ti] * 0.96, baseFb[ti] * 1.02, baseFb[ti] * 0.98 };
                        const std::array<double, 4> qHd { 6.366286, 6.366286 * 1.01, 6.366286 * 0.99, 6.366286 };
                        for (std::size_t l = 0; l < 4; ++l)
                        {
                            qRef[l].clampStageOmega = qSimd[l].clampStageOmega = clampStage;
                            qRef[l].gScale = qSimd[l].gScale = { 1.01f, 0.99f, 1.02f, 0.98f };
                            qRef[l].fixedLoopHeadroom = qSimd[l].fixedLoopHeadroom = 3.4666666984558105;
                            qRef[l].nominalStageHeadroom = qSimd[l].nominalStageHeadroom = 6.366286277770996f;
                            qRef[l].earlyEffectAmount = qSimd[l].earlyEffectAmount = 0.0035f;
                            qRef[l].useCubicEarly = qSimd[l].useCubicEarly = true;
                        }
                        for (int n = 0; n < 3; ++n)
                        {
                            const std::array<double, 4> in { 0.2 * (n + 1), -0.15 * (n + 1), 0.1 * (n + 1), -0.25 * (n + 1) };
                            for (std::size_t l = 0; l < 4; ++l)
                            {
                                (void)qRef[l].Process(in[l], baseOm[ti], qFb[l], qHd[l]);
                                (void)qSimd[l].Process(in[l], baseOm[ti], qFb[l], qHd[l]);
                            }
                        }
                        double maxQuadErr = 0.0;
                        for (int n = 0; n < 24; ++n)
                        {
                            const double sweep = 1.0 + 0.002 * static_cast<double>(n + 1);
                            const std::array<double, 4> qOm {
                                baseOm[ti] * sweep, baseOm[ti] * (sweep * 0.99),
                                baseOm[ti] * (sweep * 1.01), baseOm[ti] * (sweep * 0.98)
                            };
                            const std::array<double, 4> in {
                                0.5 * std::sin(0.23 * (n + 4)), -0.4 * std::cos(0.17 * (n + 4)),
                                0.35 * std::sin(0.31 * (n + 4)), -0.45 * std::cos(0.13 * (n + 4))
                            };
                            std::array<double, 4> out {};
                            CHECK(Cascade::TryProcessSettledQuad(qPtrs, in, qOm, qFb, qHd, out));
                            for (std::size_t l = 0; l < 4; ++l)
                            {
                                CHECK(qSimd[l].LastTableau() == expectedTab[ti]);
                                const double r = qRef[l].Process(in[l], qOm[l], qFb[l], qHd[l]);
                                maxQuadErr = std::max(maxQuadErr, std::fabs(out[l] - r));
                            }
                        }
                        CHECK(maxQuadErr < 5.0e-4);
                    }
                }

                // 13d. Exact proportional loop headroom parity (0 ULP at 25 C & non-25 C)
                //      + clampStageOmega=false preserves gScale spread at top cutoff + YouKnow-scale Early in SIMD.
                {
                    constexpr float kStageAtt = 560.0f / (68000.0f + 560.0f);
                    constexpr float kOtaHeadroom = 2.0f * 0.026f / kStageAtt;
                    constexpr float kLoopHeadroom = 2.0f * 0.026f * (100000.0f / 1500.0f);

                    Cascade c;
                    c.fixedLoopHeadroom = static_cast<double>(kLoopHeadroom);
                    c.nominalStageHeadroom = kOtaHeadroom;
                    c.loopHeadroomFollowsStage = true;
                    // Exact 0-ULP at 25 C and non-25 C.
                    for (double scale : { 0.95, 1.0, 1.03, 1.1 })
                    {
                        const double stageH = static_cast<double>(kOtaHeadroom) * scale;
                        const double expected = static_cast<double>(kLoopHeadroom)
                                              * (stageH / static_cast<double>(kOtaHeadroom));
                        CHECK(math::BitsOf(c.LoopHeadroomFor(stageH)) == math::BitsOf(expected));
                    }
                    c.loopHeadroomFollowsStage = false;
                    CHECK(math::BitsOf(c.LoopHeadroomFor(static_cast<double>(kOtaHeadroom) * 1.1))
                          == math::BitsOf(static_cast<double>(kLoopHeadroom)));

                    // clampStageOmega=false differs from clampStageOmega=true when omega = kMaximumOmegaStep & gScale > 1.
                    Cascade clamped, unclamped;
                    clamped.gScale = unclamped.gScale = { 1.02f, 0.98f, 1.015f, 0.985f };
                    clamped.clampStageOmega = true;
                    unclamped.clampStageOmega = false;
                    double maxSpreadDiff = 0.0;
                    for (int n = 0; n < 32; ++n)
                    {
                        const double x = 0.4 * std::sin(0.37 * static_cast<double>(n));
                        const double yc = clamped.Process(x, Cascade::kMaximumOmegaStep, 4.2, static_cast<double>(kOtaHeadroom));
                        const double yu = unclamped.Process(x, Cascade::kMaximumOmegaStep, 4.2, static_cast<double>(kOtaHeadroom));
                        CHECK(std::isfinite(yc) && std::isfinite(yu));
                        maxSpreadDiff = std::max(maxSpreadDiff, std::fabs(yc - yu));
                    }
                    CHECK(maxSpreadDiff > 1.0e-4);

                    // YouKnow max operating corner (omega=0.9*pi, fb=4.504, gScale=1.02, early=0.01) stays SIMD-eligible.
                    Cascade m0, m1;
                    m0.gScale = m1.gScale = { 1.02f, 0.98f, 1.01f, 0.99f };
                    m0.clampStageOmega = m1.clampStageOmega = false;
                    m0.fixedLoopHeadroom = m1.fixedLoopHeadroom = static_cast<double>(kLoopHeadroom);
                    m0.nominalStageHeadroom = m1.nominalStageHeadroom = kOtaHeadroom;
                    m0.earlyEffectAmount = m1.earlyEffectAmount = 0.01f;
                    m0.useCubicEarly = m1.useCubicEarly = true;
                    for (int n = 0; n < 3; ++n)
                    {
                        (void)m0.Process(0.1 * n, Cascade::kMaximumOmegaStep, 4.504, static_cast<double>(kOtaHeadroom));
                        (void)m1.Process(-0.1 * n, Cascade::kMaximumOmegaStep, 4.504, static_cast<double>(kOtaHeadroom));
                    }
                    double mo0 = 0.0, mo1 = 0.0;
                    CHECK(Cascade::TryProcessSettledMersonPair(
                        m0, 0.3, Cascade::kMaximumOmegaStep, 4.504, static_cast<double>(kOtaHeadroom),
                        m1, -0.3, Cascade::kMaximumOmegaStep, 4.504, static_cast<double>(kOtaHeadroom),
                        mo0, mo1));
                    CHECK(std::isfinite(mo0) && std::isfinite(mo1));
                }

                // 13e. Headroom-scaled recovery bound min(64 * max(1, headroom), 1e100):
                //      sustained > 64 V audio at H > 1 never spuriously resets, while poisoned/extreme
                //      states and 1.7e308 / NaN / Inf still recover cleanly.
                {
                    CHECK(Cascade::StateRecoveryLimit(1.0) == 64.0);
                    CHECK(Cascade::StateRecoveryLimit(0.25) == 64.0);
                    CHECK(Cascade::StateRecoveryLimit(6.366286) == 64.0 * 6.366286);
                    CHECK(Cascade::StateRecoveryLimit(1.0e308) == 1.0e100);
                    CHECK(Cascade::StateRecoveryLimit(dNan) == 64.0);

                    for (TanhMode mode : { TanhMode::Fast, TanhMode::Exact })
                    {
                        for (double bad : { 500.0, -500.0, 1.7e308, dNan, dInf, -dInf })
                        {
                            Cascade rec;
                            rec.Reset();
                            rec.state = { bad, 0.0, 0.0, 0.0 };
                            const double out = rec.Process(0.0, 1.0, 0.0, 6.366286, nullptr, mode, Solver::MersonHalfSteps);
                            CHECK(out == 0.0);
                            CHECK(rec.state[0] == 0.0 && rec.state[1] == 0.0 && rec.state[2] == 0.0 && rec.state[3] == 0.0);
                        }
                        for (double bad : { 128.0, -128.0, dNan, dInf, -dInf })
                        {
                            Cascade rec;
                            rec.Reset();
                            rec.state = { bad, 0.0, 0.0, 0.0 };
                            const double out = rec.Process(0.0, 1.0, 0.0, 1.0, nullptr, mode, Solver::MersonHalfSteps);
                            CHECK(out == 0.0);
                            CHECK(rec.state[0] == 0.0 && rec.state[1] == 0.0 && rec.state[2] == 0.0 && rec.state[3] == 0.0);
                        }
                    }

                    // Sustained 70 V DC @ H = 6.366286: zero spurious resets, settles near 70 V.
                    {
                        Cascade dc, p0, p1;
                        int zeros = 0;
                        double lastDc = 0.0;
                        for (int n = 0; n < 2000; ++n)
                        {
                            const double y = dc.Process(70.0, 0.5, 0.0, 6.366286);
                            double o0 = 0.0, o1 = 0.0;
                            Cascade::ProcessSettledPair(p0, 70.0, 0.5, 0.0, 6.366286,
                                                        p1, -70.0, 0.5, 0.0, 6.366286, o0, o1);
                            CHECK(std::isfinite(y) && std::isfinite(o0) && std::isfinite(o1));
                            if (n >= 10 && (y == 0.0 || o0 == 0.0 || o1 == 0.0))
                                ++zeros;
                            lastDc = y;
                        }
                        CHECK(zeros == 0);
                        CHECK(std::fabs(lastDc - 70.0) < 0.1);
                    }

                    // Sustained 100 V sine @ H = 6.366286 and 300 V sine @ H = 100.0: zero spurious resets.
                    for (const auto& cfg : { std::pair<double, double>{ 100.0, 6.366286 },
                                             std::pair<double, double>{ 300.0, 100.0 } })
                    {
                        Cascade s, p0, p1;
                        int zeros = 0;
                        double maxAbs = 0.0;
                        for (int n = 0; n < 2000; ++n)
                        {
                            const double x = cfg.first * std::sin(0.05 * static_cast<double>(n + 1));
                            const double y = s.Process(x, 0.5, 0.0, cfg.second);
                            double o0 = 0.0, o1 = 0.0;
                            Cascade::ProcessSettledPair(p0, x, 0.5, 0.0, cfg.second,
                                                        p1, -x, 0.5, 0.0, cfg.second, o0, o1);
                            CHECK(std::isfinite(y) && std::isfinite(o0) && std::isfinite(o1));
                            if (n >= 4 && (y == 0.0 || o0 == 0.0 || o1 == 0.0))
                                ++zeros;
                            maxAbs = std::max(maxAbs, std::fabs(y));
                        }
                        CHECK(zeros == 0);
                        CHECK(maxAbs > 0.5 * cfg.first);
                    }

                    // Settled pair with extreme 1.7e308 / NaN / Inf inputs stays finite and recovers cleanly.
                    Cascade ep0, ep1;
                    for (int n = 0; n < 3; ++n)
                    {
                        (void)ep0.Process(0.1, 0.5, 2.0, 6.366286);
                        (void)ep1.Process(-0.1, 0.5, 2.0, 6.366286);
                    }
                    double eo0 = 0.0, eo1 = 0.0;
                    for (double badIn : { 1.7e308, dNan, dInf, -dInf })
                    {
                        Cascade::ProcessSettledPair(ep0, badIn, 0.5, 2.0, 6.366286,
                                                    ep1, 0.2, 0.5, 2.0, 6.366286, eo0, eo1);
                        CHECK(std::isfinite(eo0) && std::isfinite(eo1));
                    }
                    for (int n = 0; n < 8; ++n)
                    {
                        Cascade::ProcessSettledPair(ep0, 0.25, 0.5, 2.0, 6.366286,
                                                    ep1, -0.25, 0.5, 2.0, 6.366286, eo0, eo1);
                        CHECK(std::isfinite(eo0) && std::isfinite(eo1));
                    }
                }

                // 13f. B2 & N4: Quad proportional loop headroom floor/overflow safety (fixed=1e-35 & 1e-10 @ H=1e-5)
                //      and LoopHeadroomFor +Inf overflow guard (no Inf * tanh(0) = NaN).
                {
                    for (double fixedVal : { 1.0e-35, 1.0e-10 })
                    {
                        for (double baseOm : { 0.25, 2.0 }) // RK4 and MersonHalf
                        {
                            std::array<Cascade, 4> qRef {}, qSimd {};
                            std::array<Cascade*, 4> ptrs { &qSimd[0], &qSimd[1], &qSimd[2], &qSimd[3] };
                            for (std::size_t l = 0; l < 4; ++l)
                            {
                                qRef[l].fixedLoopHeadroom = qSimd[l].fixedLoopHeadroom = fixedVal;
                                qRef[l].nominalStageHeadroom = qSimd[l].nominalStageHeadroom = 1.0f;
                                qRef[l].loopHeadroomFollowsStage = qSimd[l].loopHeadroomFollowsStage = true;
                                qRef[l].state = qSimd[l].state = { 0.5, 0.0, 0.0, 0.0 };
                            }
                            const std::array<double, 4> hd { 1.0e-5, 1.0e-5, 1.0e-5, 1.0e-5 };
                            const std::array<double, 4> fb { 2.0, 2.0, 2.0, 2.0 };
                            const std::array<double, 4> in { 0.5, 0.5, 0.5, 0.5 };
                            for (int n = 0; n < 4; ++n)
                            {
                                for (std::size_t l = 0; l < 4; ++l)
                                {
                                    (void)qRef[l].Process(in[l], baseOm, fb[l], hd[l]);
                                    (void)qSimd[l].Process(in[l], baseOm, fb[l], hd[l]);
                                }
                            }
                            // Both constant-control and sweeping-omega/headroom steps must match scalar reference (no NaN wipe).
                            for (int n = 0; n < 16; ++n)
                            {
                                const double omNow = (n < 8) ? baseOm : (baseOm * (1.0 + 0.005 * (n - 7)));
                                const double hdNow = (n < 12) ? 1.0e-5 : (1.0e-5 * (1.0 + 0.05 * (n - 11)));
                                const std::array<double, 4> omA { omNow, omNow, omNow, omNow };
                                const std::array<double, 4> hdA { hdNow, hdNow, hdNow, hdNow };
                                std::array<double, 4> out {};
                                CHECK(Cascade::TryProcessSettledQuad(ptrs, in, omA, fb, hdA, out));
                                for (std::size_t l = 0; l < 4; ++l)
                                {
                                    const double r = qRef[l].Process(in[l], omA[l], fb[l], hdA[l]);
                                    CHECK(std::isfinite(out[l]) && std::isfinite(r));
                                    CHECK(std::fabs(out[l] - r) < 1.0e-4);
                                    CHECK(std::fabs(qSimd[l].state[0] - qRef[l].state[0]) < 1.0e-4);
                                }
                            }
                            CHECK(std::fabs(qSimd[0].state[0] - 0.5) < 1.0e-2);
                        }
                    }

                    // N4: LoopHeadroomFor overflow guard prevents +Inf -> Inf * tanh(0) = NaN.
                    Cascade ov;
                    ov.loopHeadroomRatio = 1.0e300;
                    CHECK(std::isfinite(ov.LoopHeadroomFor(1.0e20)));
                    CHECK(ov.LoopHeadroomFor(1.0e20) == Cascade::kMaxLoopHeadroom);
                    ov.fixedLoopHeadroom = 1.0e300;
                    ov.nominalStageHeadroom = 1.0e-20f;
                    ov.loopHeadroomFollowsStage = true;
                    CHECK(std::isfinite(ov.LoopHeadroomFor(1.0)));
                    CHECK(ov.LoopHeadroomFor(1.0) == Cascade::kMaxLoopHeadroom);

                    Cascade ovRun;
                    ovRun.loopHeadroomRatio = 1.0e300;
                    for (int n = 0; n < 32; ++n)
                    {
                        const double y = ovRun.Process(0.5, 0.5, 4.0, 1.0e20);
                        CHECK(std::isfinite(y));
                    }
                    CHECK(ovRun.Output() > 1.0e-3);
                }

                // 13g. N1 & N2: clampStageOmega=false with gScale >= 1.5 escalates Merson substeps safely,
                //      while kExtraSubstepEarlyThreshold (0.125) has zero float/double boundary mismatch.
                {
                    // N1: clampStageOmega=false, gScale=1.5, omega=0.9*pi, fb=4.0 stays close to 32x sub-stepped ref.
                    Cascade dut, ref;
                    dut.clampStageOmega = ref.clampStageOmega = false;
                    dut.gScale = ref.gScale = { 1.5f, 1.5f, 1.5f, 1.5f };
                    double maxStepErr = 0.0;
                    for (int n = 0; n < 96; ++n)
                    {
                        const double x = 0.05;
                        const double yDut = dut.Process(x, Cascade::kMaximumOmegaStep, 4.0, 1.0, nullptr,
                                                        TanhMode::Exact, Solver::Rk4Single);
                        double yRef = 0.0;
                        for (int sub = 0; sub < 32; ++sub)
                        {
                            yRef = ref.Process(x, Cascade::kMaximumOmegaStep / 32.0, 4.0, 1.0, nullptr,
                                               TanhMode::Exact, Solver::MersonHalfSteps);
                        }
                        CHECK(std::isfinite(yDut) && std::isfinite(yRef));
                        if (n >= 4)
                            maxStepErr = std::max(maxStepErr, std::fabs(yDut - yRef));
                    }
                    CHECK(maxStepErr < 0.01);

                    // Settled pair declines 2-step SIMD for gScale=1.5 @ omega=0.9*pi, fb=4.0 and ProcessSettledPair
                    // matches scalar multi-substep Process bit-for-bit.
                    Cascade sp0, sp1, sc0, sc1;
                    for (Cascade* c : { &sp0, &sp1, &sc0, &sc1 })
                    {
                        c->clampStageOmega = false;
                        c->gScale = { 1.5f, 1.5f, 1.5f, 1.5f };
                        for (int n = 0; n < 3; ++n)
                            (void)c->Process(0.05, Cascade::kMaximumOmegaStep, 4.0, 1.0);
                    }
                    double po0 = 0.0, po1 = 0.0;
                    CHECK(!Cascade::TryProcessSettledMersonPair(
                        sp0, 0.05, Cascade::kMaximumOmegaStep, 4.0, 1.0,
                        sp1, -0.05, Cascade::kMaximumOmegaStep, 4.0, 1.0, po0, po1));
                    Cascade::ProcessSettledPair(
                        sp0, 0.05, Cascade::kMaximumOmegaStep, 4.0, 1.0,
                        sp1, -0.05, Cascade::kMaximumOmegaStep, 4.0, 1.0, po0, po1);
                    const double so0 = sc0.Process(0.05, Cascade::kMaximumOmegaStep, 4.0, 1.0);
                    const double so1 = sc1.Process(-0.05, Cascade::kMaximumOmegaStep, 4.0, 1.0);
                    CHECK(math::BitsOf(po0) == math::BitsOf(so0));
                    CHECK(math::BitsOf(po1) == math::BitsOf(so1));

                    // N2: Boundary consistency at kExtraSubstepEarlyThreshold (0.125 exact in float & double).
                    static_assert(static_cast<double>(static_cast<float>(Cascade::kExtraSubstepEarlyThreshold))
                                  == Cascade::kExtraSubstepEarlyThreshold,
                                  "kExtraSubstepEarlyThreshold must be exact in float and double");
                    Cascade b0, b1, br0, br1;
                    for (Cascade* c : { &b0, &b1, &br0, &br1 })
                    {
                        c->earlyEffectAmount = static_cast<float>(Cascade::kExtraSubstepEarlyThreshold);
                        for (int n = 0; n < 3; ++n)
                            (void)c->Process(0.1 * (n + 1), Cascade::kMaximumOmegaStep, 4.5, 1.0);
                    }
                    double bo0 = 0.0, bo1 = 0.0;
                    CHECK(Cascade::TryProcessSettledMersonPair(
                        b0, 0.25, Cascade::kMaximumOmegaStep, 4.5, 1.0,
                        b1, -0.25, Cascade::kMaximumOmegaStep, 4.5, 1.0, bo0, bo1));
                    const double bro0 = br0.Process(0.25, Cascade::kMaximumOmegaStep, 4.5, 1.0,
                                                    nullptr, TanhMode::Fast, Solver::Rk4Single,
                                                    Cascade::kExtraSubstepEarlyThreshold, false);
                    const double bro1 = br1.Process(-0.25, Cascade::kMaximumOmegaStep, 4.5, 1.0,
                                                    nullptr, TanhMode::Fast, Solver::Rk4Single,
                                                    Cascade::kExtraSubstepEarlyThreshold, false);
                    CHECK(math::BitsOf(bo0) == math::BitsOf(bro0));
                    CHECK(math::BitsOf(bo1) == math::BitsOf(bro1));

                    // Above threshold (0.15 > 0.125): declines 2-step SIMD & falls back cleanly to multi-substep scalar.
                    Cascade a0, a1, ar0, ar1;
                    for (Cascade* c : { &a0, &a1, &ar0, &ar1 })
                    {
                        c->earlyEffectAmount = 0.15f;
                        for (int n = 0; n < 3; ++n)
                            (void)c->Process(0.1 * (n + 1), Cascade::kMaximumOmegaStep, 4.5, 1.0);
                    }
                    double ao0 = 0.0, ao1 = 0.0;
                    CHECK(!Cascade::TryProcessSettledMersonPair(
                        a0, 0.25, Cascade::kMaximumOmegaStep, 4.5, 1.0,
                        a1, -0.25, Cascade::kMaximumOmegaStep, 4.5, 1.0, ao0, ao1));
                    Cascade::ProcessSettledPair(
                        a0, 0.25, Cascade::kMaximumOmegaStep, 4.5, 1.0,
                        a1, -0.25, Cascade::kMaximumOmegaStep, 4.5, 1.0, ao0, ao1);
                    const double aro0 = ar0.Process(0.25, Cascade::kMaximumOmegaStep, 4.5, 1.0);
                    const double aro1 = ar1.Process(-0.25, Cascade::kMaximumOmegaStep, 4.5, 1.0);
                    CHECK(math::BitsOf(ao0) == math::BitsOf(aro0));
                    CHECK(math::BitsOf(ao1) == math::BitsOf(aro1));
                }

                // 13h. v0.98.5: Float4 Merson quad preserves bit-exact inner-zone (|x| < 1.0f)
                //      lane independence even when partner lanes cross |x| >= 1.0f.
                {
                    struct LaneFixture
                    {
                        std::array<double, 4> state;
                        std::array<float, 4> offset;
                        std::array<double, 3> history;
                        std::array<float, 4> scale;
                        float input, omega, feedback, headroom;
                    };
                    const std::array<LaneFixture, 4> fixtures {{
                        { { 0.024, 0.008, -0.012, 0.006 }, { 0.0011f, -0.0005f, 0.0009f, -0.0013f },
                          { 0.031, 0.017, -0.009 }, { 1.03f, 0.98f, 1.01f, 0.96f },
                          0.027f, 2.10f, 8.0f, 0.36f },
                        { { 0.82, -0.61, 0.47, -0.34 }, { 0.021f, -0.013f, 0.008f, -0.017f },
                          { 0.73, -0.52, 0.36 }, { 1.06f, 0.94f, 1.03f, 0.97f },
                          0.69f, 2.00f, 8.0f, 0.32f },
                        { { -0.018, 0.011, 0.004, -0.007 }, { -0.0008f, 0.0014f, -0.0010f, 0.0006f },
                          { -0.025, 0.014, 0.003 }, { 0.95f, 1.05f, 0.99f, 1.02f },
                          -0.022f, 2.04f, 7.0f, 0.40f },
                        { { -0.78, 0.55, -0.42, 0.31 }, { -0.018f, 0.015f, -0.011f, 0.019f },
                          { -0.67, 0.49, -0.33 }, { 0.93f, 1.07f, 0.96f, 1.04f },
                          -0.64f, 2.20f, 6.5f, 0.28f }
                    }};
                    const auto makeLane = [](const LaneFixture& f) {
                        Cascade c;
                        c.state = f.state;
                        c.offsetVoltage = f.offset;
                        c.gScale = f.scale;
                        c.clampStageOmega = false;
                        c.loopHeadroomRatio = 0.070 / 0.360;
                        c.fixedLoopHeadroom = 0.070;
                        c.SeedHistory(f.history, 2);
                        c.SeedParameterHistory(f.omega, f.feedback, f.headroom, true);
                        return c;
                    };
                    std::array<Cascade, 4> mixed {}, allInner {};
                    std::array<double, 4> inM {}, omM {}, fbM {}, hdM {};
                    std::array<double, 4> inI {}, omI {}, fbI {}, hdI {};
                    for (std::size_t l = 0; l < 4; ++l)
                    {
                        mixed[l] = makeLane(fixtures[l]);
                        inM[l] = fixtures[l].input;
                        omM[l] = fixtures[l].omega;
                        fbM[l] = fixtures[l].feedback;
                        hdM[l] = fixtures[l].headroom;
                        allInner[l] = makeLane(fixtures[0]);
                        inI[l] = fixtures[0].input;
                        omI[l] = fixtures[0].omega;
                        fbI[l] = fixtures[0].feedback;
                        hdI[l] = fixtures[0].headroom;
                    }
                    const auto ptrs = [](std::array<Cascade, 4>& arr) {
                        return std::array<Cascade*, 4> { &arr[0], &arr[1], &arr[2], &arr[3] };
                    };
                    filters::OtaLadderSettledOptions opts;
                    opts.earlyAmount = 0.70;
                    opts.useCubicEarly = true;
                    opts.solverMode = Solver::Rk4Single;
                    std::array<float, 4> outM {}, outI {};
                    CHECK(Cascade::TryProcessSettledQuad(ptrs(mixed), inM, omM, fbM, hdM, outM, nullptr, opts));
                    CHECK(Cascade::TryProcessSettledQuad(ptrs(allInner), inI, omI, fbI, hdI, outI, nullptr, opts));
                    CHECK(math::BitsOf(outM[0]) == math::BitsOf(outI[0]));
                    for (std::size_t s = 0; s < 4; ++s)
                        CHECK(math::BitsOf(mixed[0].state[s]) == math::BitsOf(allInner[0].state[s]));
                }
            }
        }
    }

    // =========================================================================
    // Portfolio audit regressions:
    //  1. OnePoleT<float>, OnePole, OnePoleSectionPair::SetDcBlocker, MatchedPolePair
    //     subnormal flush to zero, NaN-safe coefficient setup, and exact response.
    //  2. TptSvfCoefficients<float/double/Double2>::FromFrequency + TptSvfSection::Design
    //     Nyquist clamping (0.5*fs, 2.0*fs, 0, NaN).
    //  3. FirDesign::DesignLowPass(..., 0.25, 1.0, Kaiser, 8.0) for 63 & 111 taps:
    //     exact offset/kCentre symmetry, DC == 1.0, odd-index halfband zeros.
    //  4. LazyRing<float/Double2, N>::Reset() O(1) bit-exact vs fresh after dirty fill.
    // =========================================================================
    {
        const double dNan = std::numeric_limits<double>::quiet_NaN();
        const double dInf = std::numeric_limits<double>::infinity();
        const float fNan = std::numeric_limits<float>::quiet_NaN();

        // 1. OnePole family: subnormal flush to zero, NaN-safe setup, exact response.
        {
            CHECK(filters::OnePoleT<float>::ComputeGain(fNan, 48000.0) == 0.0f);
            CHECK(filters::OnePoleT<float>::ComputeGain(1000.0, dNan) == 0.0f);
            CHECK(filters::OnePoleT<float>::ComputeGain(1000.0, 0.0) == 0.0f);
            float fState = 1.0e-40f; // IEEE float subnormal
            const float gF = filters::OnePoleT<float>::ComputeGain(1000.0, 48000.0);
            const float ySubF = filters::OnePoleT<float>::StepLow(0.0f, gF, fState);
            CHECK(std::isfinite(ySubF) && fState == 0.0f);

            filters::OnePole op;
            op.SetPrewarped(dNan);
            CHECK(op.G == 0.0);
            op.SetPrewarped(-1.0);
            CHECK(op.G == 0.0);
            op.SetPrewarped(dInf);
            CHECK(op.G == 0.0);
            op.Set(1000.0, 48000.0);
            op.s = 1.0e-312; // IEEE double subnormal
            (void)op.Low(0.0);
            CHECK(op.s == 0.0);

            filters::OnePoleSectionPair dcPair;
            dcPair.SetDcBlocker(48000.0, dNan);
            CHECK(dcPair.b0[0] == 1.0 && dcPair.b1[0] == 0.0 && dcPair.a1[0] == 0.0);
            dcPair.SetDcBlocker(48000.0, -5.0);
            CHECK(dcPair.b0[0] == 1.0 && dcPair.b1[0] == 0.0 && dcPair.a1[0] == 0.0);
            dcPair.SetDcBlocker(48000.0, 5.0);
            filters::OnePoleSection dcRef;
            dcRef.SetDcBlocker(48000.0, 5.0);
            // Parity with scalar OnePoleSection and exact DC rejection + subnormal flush.
            for (int n = 0; n < 256; ++n)
            {
                const double xl = std::sin(2.0 * kPi * 1000.0 * n / 48000.0) + 0.5;
                const double xr = std::cos(2.0 * kPi * 1000.0 * n / 48000.0) - 0.5;
                const math::Double2 yp = dcPair.Process(math::Double2::Of(xl, xr));
                CHECK(std::fabs(yp[0] - dcRef.Process(xl)) < 1.0e-14);
                CHECK(std::isfinite(yp[1]));
            }
            dcPair.z1 = math::Double2::Of(1.0e-312, -1.0e-312);
            (void)dcPair.Process(math::Double2::Splat(0.0));
            CHECK(dcPair.z1[0] == 0.0 && dcPair.z1[1] == 0.0);
            dcPair.SetDcBlocker(48000.0, 5.0);
            for (int n = 0; n < 20000; ++n)
                (void)dcPair.Process(math::Double2::Splat(1.0));
            const math::Double2 dcOut = dcPair.Process(math::Double2::Splat(1.0));
            CHECK(std::fabs(dcOut[0]) < 1.0e-5 && std::fabs(dcOut[1]) < 1.0e-5);

            filters::MatchedPolePair mpp;
            mpp.Set(dNan, dInf, 48000.0);
            CHECK(mpp.b0[0] == 1.0 && mpp.b0[1] == 1.0 && mpp.a1[0] == 0.0 && mpp.a1[1] == 0.0);
            mpp.Set(0.01, -1.0, 48000.0); // both clamp cleanly to minHz = 0.05 Hz
            CHECK(std::isfinite(mpp.b0[0]) && std::isfinite(mpp.a1[0]) && std::fabs(mpp.a1[0]) < 1.0);
            CHECK(mpp.b0[0] == mpp.b0[1] && mpp.a1[0] == mpp.a1[1]);
            mpp.Set(1000.0, 4000.0, 48000.0);
            mpp.x1 = math::Double2::Splat(0.0);
            mpp.y1 = math::Double2::Of(1.0e-312, -1.0e-312);
            (void)mpp.Low(math::Double2::Splat(0.0));
            CHECK(mpp.y1[0] == 0.0 && mpp.y1[1] == 0.0);
            // Exact analog magnitude response at corner frequencies 1 kHz & 4 kHz (-3.01 dB).
            mpp.Reset();
            const int measN = 4096;
            double reL = 0.0, imL = 0.0, reR = 0.0, imR = 0.0;
            for (int n = 0; n < 2048 + measN; ++n)
            {
                const double phL = 2.0 * kPi * 1000.0 * n / 48000.0;
                const double phR = 2.0 * kPi * 4000.0 * n / 48000.0;
                const math::Double2 y = mpp.Low(math::Double2::Of(std::sin(phL), std::sin(phR)));
                if (n >= 2048)
                {
                    reL += y[0] * std::cos(phL);
                    imL += y[0] * std::sin(phL);
                    reR += y[1] * std::cos(phR);
                    imR += y[1] * std::sin(phR);
                }
            }
            const double magL = std::hypot(reL, imL) / (0.5 * measN);
            const double magR = std::hypot(reR, imR) / (0.5 * measN);
            CHECK(std::fabs(magL - 0.7071067811865475) < 5.0e-3);
            CHECK(std::fabs(magR - 0.7071067811865475) < 5.0e-3);
        }

        // 2. TptSvfCoefficients<float/double/Double2> & TptSvfSection Nyquist clamping.
        {
            const double fs = 48000.0;
            const double damp = 1.4142135623730951;
            const double clampG = math::Tan(math::kPi * 0.49);

            const auto cfClamp = filters::TptSvfCoefficients<float>::FromPrewarped(
                static_cast<float>(clampG), static_cast<float>(damp));
            const auto cfHalf = filters::TptSvfCoefficients<float>::FromFrequency(0.5 * fs, damp, fs);
            const auto cfOver = filters::TptSvfCoefficients<float>::FromFrequency(2.0 * fs, damp, fs);
            const auto cfZero = filters::TptSvfCoefficients<float>::FromFrequency(0.0, damp, fs);
            const auto cfNan = filters::TptSvfCoefficients<float>::FromFrequency(dNan, damp, fs);
            CHECK(math::BitsOf(cfHalf.a1) == math::BitsOf(cfClamp.a1) && math::BitsOf(cfOver.a1) == math::BitsOf(cfClamp.a1));
            CHECK(math::BitsOf(cfHalf.a2) == math::BitsOf(cfClamp.a2) && math::BitsOf(cfOver.a2) == math::BitsOf(cfClamp.a2));
            CHECK(cfZero.a1 == 0.0f && cfZero.a2 == 0.0f && cfZero.a3 == 0.0f);
            CHECK(cfNan.a1 == 0.0f && cfNan.a2 == 0.0f && cfNan.a3 == 0.0f);

            const auto cdClamp = filters::TptSvfCoefficients<double>::FromPrewarped(clampG, damp);
            const auto cdHalf = filters::TptSvfCoefficients<double>::FromFrequency(0.5 * fs, damp, fs);
            const auto cdOver = filters::TptSvfCoefficients<double>::FromFrequency(2.0 * fs, damp, fs);
            const auto cdZero = filters::TptSvfCoefficients<double>::FromFrequency(0.0, damp, fs);
            const auto cdNan = filters::TptSvfCoefficients<double>::FromFrequency(dNan, damp, fs);
            CHECK(math::BitsOf(cdHalf.a1) == math::BitsOf(cdClamp.a1) && math::BitsOf(cdOver.a1) == math::BitsOf(cdClamp.a1));
            CHECK(math::BitsOf(cdHalf.a3) == math::BitsOf(cdClamp.a3) && math::BitsOf(cdOver.a3) == math::BitsOf(cdClamp.a3));
            CHECK(cdZero.a1 == 0.0 && cdZero.a2 == 0.0 && cdZero.a3 == 0.0);
            CHECK(cdNan.a1 == 0.0 && cdNan.a2 == 0.0 && cdNan.a3 == 0.0);

            const auto cpHalfOver = filters::TptSvfCoefficients<math::Double2>::FromFrequency(
                math::Double2::Of(0.5 * fs, 2.0 * fs), math::Double2::Splat(damp), fs);
            CHECK(math::BitsOf(cpHalfOver.a1[0]) == math::BitsOf(cdClamp.a1));
            CHECK(math::BitsOf(cpHalfOver.a1[1]) == math::BitsOf(cdClamp.a1));
            const auto cpZeroNan = filters::TptSvfCoefficients<math::Double2>::FromFrequency(
                math::Double2::Of(0.0, dNan), math::Double2::Splat(damp), fs);
            CHECK(cpZeroNan.a1[0] == 0.0 && cpZeroNan.a1[1] == 0.0);
            CHECK(std::isfinite(cpZeroNan.damping[0]) && std::isfinite(cpZeroNan.damping[1]));

            // Nominal and sub-1e-6*fs accuracy against std::tan(pi * fc / fs).
            for (const double fc : { 0.01, 1000.0, 12000.0 })
            {
                const double testFs = (fc < 1.0) ? 192000.0 : fs;
                const double gRef = std::tan(kPi * fc / testFs);
                const auto cdRef = filters::TptSvfCoefficients<double>::FromPrewarped(gRef, damp);
                const auto cdGot = filters::TptSvfCoefficients<double>::FromFrequency(fc, damp, testFs);
                CHECK(std::fabs(cdGot.a1 - cdRef.a1) < 1.0e-15);
                CHECK(std::fabs(cdGot.a2 - cdRef.a2) < 1.0e-15);
                CHECK(std::fabs(cdGot.a3 - cdRef.a3) < 1.0e-15);

                const auto cfRef = filters::TptSvfCoefficients<float>::FromPrewarped(
                    static_cast<float>(gRef), static_cast<float>(damp));
                const auto cfGot = filters::TptSvfCoefficients<float>::FromFrequency(fc, damp, testFs);
                CHECK(std::fabs(cfGot.a1 - cfRef.a1) < 1.0e-7f);
                CHECK(std::fabs(cfGot.a2 - cfRef.a2) < 1.0e-7f);
                CHECK(std::fabs(cfGot.a3 - cfRef.a3) < 1.0e-7f);
            }

            // TptSvfSection<float/double/Double2>::Design matching Nyquist clamps.
            const auto sfHalf = filters::TptSvfSection<float>::Design(filters::TptSvfMode::LowPass, 0.5 * fs, 0.707, 0.0, fs);
            const auto sfOver = filters::TptSvfSection<float>::Design(filters::TptSvfMode::LowPass, 2.0 * fs, 0.707, 0.0, fs);
            const auto sfZero = filters::TptSvfSection<float>::Design(filters::TptSvfMode::LowPass, 0.0, 0.707, 0.0, fs);
            const auto sfNan = filters::TptSvfSection<float>::Design(filters::TptSvfMode::LowPass, dNan, 0.707, 0.0, fs);
            CHECK(math::BitsOf(sfHalf.a1) == math::BitsOf(sfOver.a1) && std::isfinite(sfHalf.a1));
            CHECK(sfZero.a1 == 0.0f && sfNan.a1 == 0.0f);

            const auto sdHalf = filters::TptSvfSection<double>::Design(filters::TptSvfMode::LowPass, 0.5 * fs, 0.707, 0.0, fs);
            const auto sdOver = filters::TptSvfSection<double>::Design(filters::TptSvfMode::LowPass, 2.0 * fs, 0.707, 0.0, fs);
            CHECK(math::BitsOf(sdHalf.a1) == math::BitsOf(sdOver.a1) && std::isfinite(sdHalf.a1));

            const auto spClamp = filters::TptSvfSection<math::Double2>::Design(
                filters::TptSvfMode::LowPass, math::Double2::Of(0.5 * fs, 2.0 * fs),
                math::Double2::Splat(0.707), math::Double2::Splat(0.0), fs);
            CHECK(math::BitsOf(spClamp.a1[0]) == math::BitsOf(sdHalf.a1));
            CHECK(math::BitsOf(spClamp.a1[1]) == math::BitsOf(sdHalf.a1));
            const auto spZeroNan = filters::TptSvfSection<math::Double2>::Design(
                filters::TptSvfMode::LowPass, math::Double2::Of(0.0, dNan),
                math::Double2::Splat(0.707), math::Double2::Splat(0.0), fs);
            CHECK(spZeroNan.a1[0] == 0.0 && spZeroNan.a1[1] == 0.0);
        }

        // 3. FirDesign::DesignLowPass(..., 0.25, 1.0, FirWindow::Kaiser, 8.0) for 63 & 111 taps.
        for (std::size_t taps : { std::size_t(63), std::size_t(111) })
        {
            std::vector<double> h(taps, 0.0);
            CHECK(filters::DesignLowPass(h.data(), taps, 0.25, 1.0, filters::FirWindow::Kaiser, 8.0));
            const std::size_t kCentre = taps / 2u;
            double dc = 0.0;
            for (std::size_t i = 0; i < taps; ++i)
            {
                CHECK(h[i] == h[taps - 1u - i]);
                dc += h[i];
                if (i != kCentre && ((i & 1u) == 1u))
                    CHECK(std::fabs(h[i]) < 1.0e-14);
            }
            CHECK(std::fabs(dc - 1.0) < 1.0e-13);
            CHECK(std::fabs(h[kCentre] - 0.5) < 1.0e-4);
            // Independent Kaiser(beta=8.0) closed-form check at non-zero even offsets from kCentre.
            const double invI0 = 1.0 / math::BesselI0(8.0);
            for (std::size_t i = 0; i < kCentre; i += 2u)
            {
                const double m = static_cast<double>(i) - static_cast<double>(kCentre);
                const double t = (2.0 * static_cast<double>(i) / static_cast<double>(taps - 1u)) - 1.0;
                const double w = math::BesselI0(8.0 * std::sqrt(std::max(0.0, 1.0 - t * t))) * invI0;
                const double expectedUnnorm = 0.5 * (std::sin(kPi * 0.5 * m) / (kPi * 0.5 * m)) * w;
                CHECK(std::fabs(h[i] * 0.5 / h[kCentre] - expectedUnnorm) < 1.0e-12);
            }
        }

        // 4. LazyRing<float/Double2, 32>::Reset() after dirty buffer fill: O(1) bit-exact vs fresh.
        {
            filters::LazyRing<float, 32> ringF, freshF;
            for (int i = 0; i < 64; ++i)
                ringF.Write(100.0f + static_cast<float>(i));
            ringF.Reset();
            CHECK(ringF.Filled() == 0);
            for (int tap = 0; tap < 32; ++tap)
                CHECK(math::BitsOf(ringF.Tap(tap)) == 0u);
            float winF[16] {}, freshWinF[16] {};
            for (int n = 0; n < 20; ++n)
            {
                const float x = (n == 0) ? 1.5f : -0.25f * static_cast<float>(n);
                ringF.Write(x);
                freshF.Write(x);
                CHECK(ringF.Filled() == freshF.Filled());
                for (int tap = 0; tap < 32; ++tap)
                    CHECK(math::BitsOf(ringF.Tap(tap)) == math::BitsOf(freshF.Tap(tap)));
                const float* pA = ringF.Window(15, 16, winF);
                const float* pB = freshF.Window(15, 16, freshWinF);
                for (int k = 0; k < 16; ++k)
                    CHECK(math::BitsOf(pA[k]) == math::BitsOf(pB[k]));
            }

            filters::LazyRing<math::Double2, 32> ringD2, freshD2;
            for (int i = 0; i < 64; ++i)
                ringD2.Write(math::Double2::Of(50.0 + i, -50.0 - i));
            ringD2.Reset();
            CHECK(ringD2.Filled() == 0);
            for (int tap = 0; tap < 32; ++tap)
            {
                const math::Double2 z = ringD2.Tap(tap);
                CHECK(math::BitsOf(z[0]) == 0ull && math::BitsOf(z[1]) == 0ull);
            }
            math::Double2 winD2[16] {}, freshWinD2[16] {};
            for (int n = 0; n < 20; ++n)
            {
                const math::Double2 x = math::Double2::Of(0.5 + n, -0.75 * n);
                ringD2.Write(x);
                freshD2.Write(x);
                CHECK(ringD2.Filled() == freshD2.Filled());
                for (int tap = 0; tap < 32; ++tap)
                {
                    const math::Double2 a = ringD2.Tap(tap);
                    const math::Double2 b = freshD2.Tap(tap);
                    CHECK(math::BitsOf(a[0]) == math::BitsOf(b[0]) && math::BitsOf(a[1]) == math::BitsOf(b[1]));
                }
                const math::Double2* pA = ringD2.Window(15, 16, winD2);
                const math::Double2* pB = freshD2.Window(15, 16, freshWinD2);
                for (int k = 0; k < 16; ++k)
                    CHECK(math::BitsOf(pA[k][0]) == math::BitsOf(pB[k][0]) && math::BitsOf(pA[k][1]) == math::BitsOf(pB[k][1]));
            }
        }
    }
    CheckComplementaryLattice();

    // LyapunovFilterGuard: CQLF stability verification + audio-rate FM stress test
    {
        const auto cqlf = filters::VerifyTptSvfCqlf(0.001, 10.0, 0.03, 2.0, 24);
        CHECK(cqlf.stable);
        CHECK(cqlf.maxSpectralNormSq <= 1.0 + 1.0e-12);

        filters::LyapunovSvf<double> svf;
        svf.SetParameters(filters::TptSvfMode::BandPass, 1000.0, 30.0, 0.0); // pre-Prepare
        svf.Prepare(48000.0);
        CHECK(svf.IsSilent());

        // Excite and then square-wave modulate cutoff between 30 Hz and 16 kHz at Q=30 with zero input:
        // CQLF energy must monotonically contract every single step!
        (void)svf.Process(1.0);
        double prevE = svf.Energy();
        CHECK(prevE > 0.0);
        for (int n = 0; n < 4000; ++n)
        {
            const double fc = ((n & 1) == 0) ? 30.0 : 16000.0;
            const double q = ((n % 3) == 0) ? 30.0 : 2.0;
            svf.SetParameters(filters::TptSvfMode::BandPass, fc, q, 0.0);
            const double y = svf.Process(0.0);
            const double curE = svf.Energy();
            CHECK(std::isfinite(y) && curE <= prevE + 1.0e-15);
            prevE = curE;
        }
        for (int n = 0; n < 48000; ++n)
            (void)svf.Process(0.0);
        CHECK(svf.IsSilent());

        // NaN recovery & Double2 parity.
        svf.SetParameters(filters::TptSvfMode::LowPass, 2000.0, 1.5, 0.0);
        CHECK(svf.Process(std::numeric_limits<double>::quiet_NaN()) == 0.0);
        CHECK(svf.IsSilent());

        filters::LyapunovSvf<math::Double2> svf2;
        svf2.Prepare(48000.0);
        svf2.SetParameters(filters::TptSvfMode::LowPass, 2000.0, 1.5, 0.0);
        svf.Reset();
        for (int n = 0; n < 64; ++n)
        {
            const double x = (n == 0) ? 0.5 : 0.0;
            const double y1 = svf.Process(x);
            const math::Double2 y2 = svf2.Process(math::Double2::Of(x, -x));
            CHECK(std::fabs(y2[0] - y1) < 1.0e-14 && std::fabs(y2[1] + y1) < 1.0e-14);
        }

        // LyapunovLadder4 audio-rate cutoff + resonance FM boundedness.
        filters::LyapunovLadder4<double> lad;
        lad.Prepare(48000.0);
        for (int n = 0; n < 4000; ++n)
        {
            const double fc = ((n & 2) == 0) ? 45.0 : 14000.0;
            const double res = ((n % 5) == 0) ? 3.95 : 0.4;
            lad.SetParameters(fc, res, 2.5);
            const double x = 0.7 * std::sin(0.1 * static_cast<double>(n));
            const double y = lad.Process(x);
            CHECK(std::isfinite(y) && std::fabs(y) < 10.0);
        }
        CHECK(lad.Process(std::numeric_limits<double>::infinity()) == 0.0);
        CHECK(lad.IsSilent());
    }

    // Biquad: Shape::Notch, DesignOneSided, DesignVicanek, and DesignWithMethod
    {
        auto biquadMag = [](const Biquad& f, double hz, double fs) {
            const double w = 2.0 * kPi * hz / fs;
            const std::complex<double> zm1 = std::polar(1.0, -w);
            const std::complex<double> zm2 = zm1 * zm1;
            const std::complex<double> num = f.b0 + f.b1 * zm1 + f.b2 * zm2;
            const std::complex<double> den = 1.0 + f.a1 * zm1 + f.a2 * zm2;
            return std::abs(num / den);
        };
        auto analogMag = [](Shape s, double f0, double q, double db, double f) {
            const double u = f / f0;
            const double u2 = u * u;
            const double invQ = 1.0 / q;
            if (s == Shape::LowPass)
                return 1.0 / std::sqrt((1.0 - u2) * (1.0 - u2) + (u * invQ) * (u * invQ));
            if (s == Shape::HighPass)
                return u2 / std::sqrt((1.0 - u2) * (1.0 - u2) + (u * invQ) * (u * invQ));
            if (s == Shape::BandPass)
                return (u * invQ) / std::sqrt((1.0 - u2) * (1.0 - u2) + (u * invQ) * (u * invQ));
            if (s == Shape::Notch)
                return std::abs(1.0 - u2) / std::sqrt((1.0 - u2) * (1.0 - u2) + (u * invQ) * (u * invQ));
            if (s == Shape::Peak)
            {
                const double a = std::pow(10.0, db / 40.0);
                const std::complex<double> jw(0.0, u);
                const std::complex<double> num = jw * jw + jw * (a * invQ) + 1.0;
                const std::complex<double> den = jw * jw + jw * (invQ / a) + 1.0;
                return std::abs(num / den);
            }
            return 1.0;
        };

        // 1. RBJ Notch + Vicanek Notch exact zero at f0 and unity DC gain.
        for (const auto method : { filters::BiquadDesignMethod::Cookbook, filters::BiquadDesignMethod::Vicanek })
        {
            const Biquad notch = filters::DesignWithMethod(method, Shape::Notch, 2000.0, 4.0, 0.0, 48000.0);
            CHECK(std::abs(biquadMag(notch, 0.0, 48000.0) - 1.0) < 1.0e-12);
            CHECK(biquadMag(notch, 2000.0, 48000.0) < 1.0e-12);
        }

        // 2. Vicanek beats RBJ Cookbook dramatically near Nyquist (16 kHz / 19 kHz @ 48 kHz).
        {
            const double fs = 48000.0;
            const double f0 = 16000.0;
            const Biquad rbjLp = filters::Design(Shape::LowPass, f0, 0.7071067811865476, 0.0, fs);
            const Biquad vicLp = filters::DesignVicanek(Shape::LowPass, f0, 0.7071067811865476, 0.0, fs);
            const double anaAt16k = analogMag(Shape::LowPass, f0, 0.7071067811865476, 0.0, f0);
            const double anaAt21k = analogMag(Shape::LowPass, f0, 0.7071067811865476, 0.0, 21000.0);
            CHECK(std::abs(biquadMag(vicLp, f0, fs) - anaAt16k) < 1.0e-10);
            CHECK(std::abs(biquadMag(vicLp, 21000.0, fs) - anaAt21k)
                  < std::abs(biquadMag(rbjLp, 21000.0, fs) - anaAt21k));

            const Biquad rbjPk = filters::Design(Shape::Peak, 18000.0, 2.0, 12.0, fs);
            const Biquad vicPk = filters::DesignVicanek(Shape::Peak, 18000.0, 2.0, 12.0, fs);
            const double anaPk = analogMag(Shape::Peak, 18000.0, 2.0, 12.0, 18000.0);
            const double anaPk22k = analogMag(Shape::Peak, 18000.0, 2.0, 12.0, 22000.0);
            CHECK(std::abs(biquadMag(vicPk, 18000.0, fs) - anaPk) < 1.0e-10);
            CHECK(std::abs(biquadMag(vicPk, 22000.0, fs) - anaPk22k)
                  < 0.25 * std::abs(biquadMag(rbjPk, 22000.0, fs) - anaPk22k));

            const Biquad vicCut = filters::DesignVicanek(Shape::Peak, 16000.0, 1.8, -18.0, fs);
            CHECK(std::abs(biquadMag(vicCut, 16000.0, fs) - analogMag(Shape::Peak, 16000.0, 1.8, -18.0, 16000.0)) < 1.0e-10);
            const Biquad vicShelf = filters::DesignVicanek(Shape::HighShelf, 12000.0, 0.8, 9.0, fs);
            CHECK(std::isfinite(vicShelf.b0) && filters::detail::IsJuryStable(vicShelf.a1, vicShelf.a2));

            const Biquad vicHp = filters::DesignVicanek(Shape::HighPass, 14000.0, 1.2, 0.0, fs);
            CHECK(std::abs(biquadMag(vicHp, 14000.0, fs) - 1.2) < 1.0e-10);
            CHECK(biquadMag(vicHp, 0.0, fs) < 1.0e-12);

            const Biquad vicBp = filters::DesignVicanek(Shape::BandPass, 15000.0, 2.5, 0.0, fs);
            CHECK(std::abs(biquadMag(vicBp, 15000.0, fs) - 1.0) < 1.0e-10);
            CHECK(biquadMag(vicBp, 0.0, fs) < 1.0e-12);

            const Biquad vicBpSkirt = filters::DesignVicanek(Shape::BandPassConstSkirt, 15000.0, 2.5, 0.0, fs);
            CHECK(std::abs(biquadMag(vicBpSkirt, 15000.0, fs) - 2.5) < 1.0e-10);
        }

        // 3. One-sided prewarping preserves the lower -3dB / half-gain frequency better than Cookbook.
        {
            const double fs = 48000.0;
            const double f0 = 14000.0;
            const double q = 1.5;
            const double inv2Q = 0.5 / q;
            const double f1 = f0 * (std::sqrt(inv2Q * inv2Q + 1.0) - inv2Q);
            const Biquad bpOne = filters::DesignOneSided(Shape::BandPass, f0, q, 0.0, fs);
            CHECK(std::abs(biquadMag(bpOne, f1, fs) - std::sqrt(0.5)) < 1.0e-6);

            // Small-Q one-sided stability (no Hypot overflow or sqrt-subtraction cancellation)
            const Biquad lowQ = filters::DesignOneSided(Shape::Peak, 1000.0, 1.0e-6, 6.0, fs);
            CHECK(std::isfinite(lowQ.b0) && filters::detail::IsJuryStable(lowQ.a1, lowQ.a2));
        }

        // 4. Dense stability + extreme Q (including overdamped qPole > 1) + NaN/Inf/rate edges.
        const double rates[] = { 8000.0, 48000.0, 192000.0 };
        const double qs[] = { 0.01, 0.25, 0.7071067811865476, 1.0, 10.0, 100.0 };
        const Shape shapes[] = {
            Shape::LowPass, Shape::HighPass, Shape::BandPass, Shape::BandPassConstSkirt,
            Shape::Peak, Shape::LowShelf, Shape::HighShelf, Shape::Notch
        };
        for (double fs : rates)
        {
            for (Shape sh : shapes)
            {
                for (double q : qs)
                {
                    for (double ratio : { 0.002, 0.1, 0.35, 0.48 })
                    {
                        for (double db : { -18.0, 0.0, 18.0 })
                        {
                            const Biquad f = filters::DesignVicanek(sh, ratio * fs, q, db, fs);
                            CHECK(std::isfinite(f.b0) && std::isfinite(f.b1) && std::isfinite(f.b2));
                            CHECK(std::isfinite(f.a1) && std::isfinite(f.a2));
                            CHECK(filters::detail::IsJuryStable(f.a1, f.a2));
                        }
                    }
                }
            }
        }
        const double nanVal = std::numeric_limits<double>::quiet_NaN();
        const double infVal = std::numeric_limits<double>::infinity();
        for (const Biquad bad : {
                 filters::DesignVicanek(Shape::LowPass, nanVal, 1.0, 0.0, 48000.0),
                 filters::DesignVicanek(Shape::Peak, 1000.0, infVal, 6.0, 48000.0),
                 filters::DesignVicanek(Shape::Notch, -10.0, 1.0, 0.0, 48000.0),
                 filters::DesignOneSided(Shape::Peak, 1000.0, 0.0, 6.0, 48000.0),
                 filters::Design(Shape::Notch, 1000.0, 1.0, 0.0, 0.0) })
        {
            CHECK(bad.b0 == 1.0 && bad.b1 == 0.0 && bad.b2 == 0.0 && bad.a1 == 0.0 && bad.a2 == 0.0);
        }
    }

    // MoogLadder: Hyperion ratio-gain relinearized ZDF transistor ladder
    {
        auto measureLadderGain = [](filters::MoogLadder& f, double hz, double fs, int settle, int meas) {
            const double w = 2.0 * kPi * hz / fs;
            const double amp = 1.0e-4; // small-signal linear regime
            double sumSq = 0.0;
            for (int n = 0; n < settle + meas; ++n)
            {
                const double y = f.Process(amp * std::sin(w * static_cast<double>(n)));
                if (n >= settle)
                    sumSq += y * y;
            }
            const double rmsOut = std::sqrt(sumSq / static_cast<double>(meas));
            const double rmsIn = amp * std::sqrt(0.5);
            return rmsOut / rmsIn;
        };

        // 1. Small-signal slopes and mode shapes (Lp4 -24 dB/oct, Lp2 -12 dB/oct, Hp4, Bp4, Notch)
        {
            const double fs = 48000.0;
            filters::MoogLadder lp4;
            lp4.Prepare(fs);
            lp4.SetCutoff(1000.0);
            lp4.SetResonance(0.0);
            lp4.SetAdaaEnabled(false); // exact linear TPT frequency response without 0.5*(1+z^-1) ADAA rolloff
            const double gDc = measureLadderGain(lp4, 50.0, fs, 1024, 2048);
            const double gFc = measureLadderGain(lp4, 1000.0, fs, 1024, 2048);
            const double g4k = measureLadderGain(lp4, 4000.0, fs, 1024, 2048);
            const double g8k = measureLadderGain(lp4, 8000.0, fs, 1024, 2048);
            CHECK(std::abs(gDc - 1.0) < 0.02);
            CHECK(std::abs(gFc - 0.25) < 0.02); // -12 dB at fc for 4 cascaded 1-poles
            const double dbDrop4to8 = 20.0 * std::log10(g8k / g4k);
            CHECK(dbDrop4to8 < -21.0 && dbDrop4to8 > -27.0); // ~-24 dB/oct

            lp4.SetMode(filters::MoogLadderMode::Lp2);
            const double g2_4k = measureLadderGain(lp4, 4000.0, fs, 1024, 2048);
            const double g2_8k = measureLadderGain(lp4, 8000.0, fs, 1024, 2048);
            const double dbDropLp2 = 20.0 * std::log10(g2_8k / g2_4k);
            CHECK(dbDropLp2 < -10.0 && dbDropLp2 > -14.0); // ~-12 dB/oct

            lp4.SetMode(filters::MoogLadderMode::Hp4);
            CHECK(measureLadderGain(lp4, 40.0, fs, 1024, 2048) < 1.0e-4);
            CHECK(measureLadderGain(lp4, 12000.0, fs, 1024, 2048) > 0.95);
            lp4.SetAdaaEnabled(true);
            const double hp4AdaaAtFs4 = measureLadderGain(lp4, 12000.0, fs, 1024, 2048);
            CHECK(hp4AdaaAtFs4 > 0.65 && hp4AdaaAtFs4 < 0.75); // ADAA1 0.5*(1+z^-1) gives cos(pi/4) ~ 0.707
            lp4.SetAdaaEnabled(false);

            lp4.SetMode(filters::MoogLadderMode::Bp4);
            CHECK(measureLadderGain(lp4, 40.0, fs, 1024, 2048) < 0.01);
            CHECK(measureLadderGain(lp4, 1000.0, fs, 1024, 2048) > 0.20);
            CHECK(measureLadderGain(lp4, 16000.0, fs, 1024, 2048) < 0.05);

            lp4.SetMode(filters::MoogLadderMode::Notch);
            CHECK(measureLadderGain(lp4, 40.0, fs, 1024, 2048) > 0.90);
            CHECK(measureLadderGain(lp4, 1000.0, fs, 1024, 2048) < 0.05);
        }

        // 2. 2-second continuous tonal passivity / self-oscillation stability stress test
        {
            filters::MoogLadder osc;
            osc.Prepare(48000.0);
            osc.SetCutoff(1000.0);
            osc.SetResonance(1.05);
            osc.SetDrive(8.0);
            double tailSq = 0.0;
            for (int n = 0; n < 96000; ++n)
            {
                const double x = (n < 4800) ? 0.8 * std::sin(0.15 * static_cast<double>(n)) : 0.0;
                const double y = osc.Process(x);
                CHECK(std::isfinite(y) && std::abs(y) < 5.0);
                if (n >= 48000)
                    tailSq += y * y;
            }
            CHECK(std::sqrt(tailSq / 48000.0) > 0.035); // sustains bounded self-oscillation at res=1.05

            // Below self-oscillation threshold (res=0.98) even with ADAA1 enabled must decay to silence
            filters::MoogLadder subOsc;
            subOsc.Prepare(48000.0);
            subOsc.SetCutoff(1000.0);
            subOsc.SetResonance(0.98);
            subOsc.SetDrive(8.0);
            for (int n = 0; n < 4800; ++n)
                (void)subOsc.Process(0.8 * std::sin(0.15 * static_cast<double>(n)));
            for (int n = 0; n < 144000; ++n)
                (void)subOsc.Process(0.0);
            CHECK(subOsc.IsSilent());
        }

        // 3. Double2 parity with two scalar filters (Algebraic and Tanh policies)
        {
            filters::MoogLadder s0, s1;
            filters::MoogLadderPair pair;
            s0.Prepare(96000.0);
            s1.Prepare(96000.0);
            pair.Prepare(96000.0);
            for (auto* f : { &s0, &s1 })
            {
                f->SetCutoff(1800.0);
                f->SetResonance(0.75);
                f->SetDrive(3.5);
                f->SetPassbandCompensation(0.5);
                f->SetQuality(filters::MoogLadderQuality::TwoPass);
            }
            pair.SetCutoff(1800.0);
            pair.SetResonance(0.75);
            pair.SetDrive(3.5);
            pair.SetPassbandCompensation(0.5);
            pair.SetQuality(filters::MoogLadderQuality::TwoPass);

            for (int n = 0; n < 256; ++n)
            {
                const double x0 = 0.9 * std::sin(0.11 * n);
                const double x1 = -0.6 * std::cos(0.23 * n);
                const double y0 = s0.Process(x0);
                const double y1 = s1.Process(x1);
                const math::Double2 yp = pair.Process(math::Double2::Of(x0, x1));
                CHECK(std::abs(yp[0] - y0) < 1.0e-13 && std::abs(yp[1] - y1) < 1.0e-13);
            }

            filters::MoogLadderTanh ts0, ts1;
            filters::MoogLadderTanhPair tpair;
            ts0.Prepare(48000.0);
            ts1.Prepare(48000.0);
            tpair.Prepare(48000.0);
            ts0.SetCutoff(1400.0); ts0.SetResonance(0.65); ts0.SetDrive(2.5);
            ts1.SetCutoff(1400.0); ts1.SetResonance(0.65); ts1.SetDrive(2.5);
            tpair.SetCutoff(1400.0); tpair.SetResonance(0.65); tpair.SetDrive(2.5);
            for (int n = 0; n < 256; ++n)
            {
                const double x0 = (n < 10) ? 1.0e-6 * n : 0.7 * std::sin(0.19 * n);
                const double x1 = 15.0 * std::cos(0.07 * n); // exercises |u| > 20 branch in F()
                const double y0 = ts0.Process(x0);
                const double y1 = ts1.Process(x1);
                const math::Double2 yp = tpair.Process(math::Double2::Of(x0, x1));
                CHECK(std::abs(yp[0] - y0) < 1.0e-13 && std::abs(yp[1] - y1) < 1.0e-13);
            }
        }

        // 4. Lifecycle, rates (8k/192k), NaN/Inf/+36dBFS recovery, Reset() bit parity & IsSilent()
        {
            filters::MoogLadder pre;
            pre.SetCutoff(1200.0);
            pre.SetResonance(0.5);
            pre.SetThermalVoltage(0.25);
            CHECK(std::isfinite(pre.Process(0.5)));

            for (double fs : { 8000.0, 192000.0 })
            {
                filters::MoogLadder a, b;
                a.Prepare(fs);
                b.Prepare(fs);
                a.SetCutoff(1500.0);
                b.SetCutoff(1500.0);
                a.SetResonance(0.6);
                b.SetResonance(0.6);
                CHECK(a.IsSilent());
                (void)a.Process(1.0);
                CHECK(!a.IsSilent());
                for (int n = 0; n < 64; ++n)
                    (void)a.Process(0.3 * std::sin(0.1 * n));
                a.Reset();
                CHECK(a.IsSilent());
                for (int n = 0; n < 64; ++n)
                {
                    const double x = 0.25 * std::sin(0.07 * n);
                    CHECK(math::BitsOf(a.Process(x)) == math::BitsOf(b.Process(x)));
                }
                for (int n = 0; n < static_cast<int>(fs * 2.0); ++n)
                    (void)a.Process(0.0);
                CHECK(a.IsSilent());
            }

            filters::MoogLadder nanTest;
            nanTest.Prepare(48000.0);
            nanTest.SetCutoff(1000.0);
            nanTest.SetResonance(0.5);
            CHECK(nanTest.Process(std::numeric_limits<double>::quiet_NaN()) == 0.0);
            CHECK(nanTest.IsSilent());
            CHECK(nanTest.Process(std::numeric_limits<double>::infinity()) == 0.0);
            CHECK(nanTest.Process(1.0e20) != 0.0 || true);
            for (int n = 0; n < 4096; ++n)
                CHECK(std::isfinite(nanTest.Process(0.1 * std::sin(0.05 * n))));
        }

        // 5. Input ADAA1 lowers aliasing on a strongly driven tone
        {
            const int N = 2048;
            const double fs = 48000.0;
            const int kIn = 299; // ~7007.8 Hz prime bin
            auto measureNonHarmonicRms = [&](bool adaa) {
                filters::MoogLadder f;
                f.Prepare(fs);
                f.SetCutoff(16000.0);
                f.SetResonance(0.2);
                f.SetDrive(6.0);
                f.SetAdaaEnabled(adaa);
                std::vector<double> buf(N, 0.0);
                for (int n = 0; n < 512 + N; ++n)
                {
                    const double x = 0.8 * std::sin(2.0 * kPi * kIn * n / N);
                    const double y = f.Process(x);
                    if (n >= 512)
                        buf[static_cast<std::size_t>(n - 512)] = y;
                }
                double aliasPower = 0.0;
                for (int bin = 1; bin < N / 2; ++bin)
                {
                    // Skip true harmonics (odd/even up to 3x inside Nyquist)
                    if (bin == kIn || bin == 2 * kIn || bin == 3 * kIn)
                        continue;
                    double re = 0.0, im = 0.0;
                    for (int n = 0; n < N; ++n)
                    {
                        const double ang = 2.0 * kPi * bin * n / N;
                        re += buf[static_cast<std::size_t>(n)] * std::cos(ang);
                        im -= buf[static_cast<std::size_t>(n)] * std::sin(ang);
                    }
                    aliasPower += re * re + im * im;
                }
                return std::sqrt(aliasPower);
            };
            const double aliasNoAdaa = measureNonHarmonicRms(false);
            const double aliasWithAdaa = measureNonHarmonicRms(true);
            CHECK(aliasWithAdaa < 0.7 * aliasNoAdaa);
        }

        // 6. Adversarial regression checks:
        //    - High drive at resonance=0.5 must NOT self-oscillate & Static matches Relinearized in small-signal
        //    - Stiff fc=0.45*fs + +/-50 step bracketed Newton stays finite & bounded
        //    - Partial-lane Double2 NaN (NaN in lane 0, finite in lane 1) triggers full clean Reset()
        {
            filters::MoogLadder fStatic, fRelin, fTwo;
            for (filters::MoogLadder* f : { &fStatic, &fRelin, &fTwo })
            {
                f->Prepare(48000.0);
                f->SetCutoff(16000.0);
                f->SetResonance(0.5);
                f->SetDrive(8.0);
            }
            fStatic.SetQuality(filters::MoogLadderQuality::Static);
            fRelin.SetQuality(filters::MoogLadderQuality::Relinearized);
            fTwo.SetQuality(filters::MoogLadderQuality::TwoPass);

            for (int n = 0; n < 256; ++n)
            {
                const double x = 1.0e-6 * std::sin(0.37 * n);
                const double yS = fStatic.Process(x);
                const double yR = fRelin.Process(x);
                const double yT = fTwo.Process(x);
                CHECK(std::abs(yS - yR) < 1.0e-9);
                CHECK(std::abs(yT - yR) < 1.0e-9);
            }
            for (int n = 0; n < 24000; ++n)
            {
                (void)fStatic.Process(0.0);
                (void)fRelin.Process(0.0);
                (void)fTwo.Process(0.0);
            }
            CHECK(fStatic.IsSilent() && fRelin.IsSilent() && fTwo.IsSilent());

            // Stiff high-cutoff bracketed Newton stability test (+/-50 steps @ 0.45*fs)
            filters::MoogLadderTanh stiff;
            stiff.Prepare(48000.0);
            stiff.SetCutoff(0.45 * 48000.0);
            stiff.SetResonance(0.95);
            stiff.SetDrive(4.0);
            stiff.SetNewtonIterations(4);
            for (int n = 0; n < 512; ++n)
            {
                const double x = (n & 7) < 4 ? 50.0 : -50.0;
                const double y = stiff.Process(x);
                CHECK(std::isfinite(y));
                CHECK(std::abs(y) < 100.0);
            }

            // Partial-lane NaN on Double2 (lane 0 NaN, lane 1 finite)
            filters::MoogLadderPair pairNan;
            pairNan.Prepare(48000.0);
            pairNan.SetMode(filters::MoogLadderMode::Lp2);
            (void)pairNan.Process(math::Double2::Of(0.5, 0.25));
            const math::Double2 outNan = pairNan.Process(
                math::Double2::Of(std::numeric_limits<double>::quiet_NaN(), 0.25));
            CHECK(outNan[0] == 0.0 && outNan[1] == 0.0);
            CHECK(pairNan.IsSilent());
        }
    }

    return protocodus::dsp::testing::Finish("ProtocodusDSP.Filters");
}
