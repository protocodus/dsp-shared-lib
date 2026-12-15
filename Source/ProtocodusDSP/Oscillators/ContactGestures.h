#pragma once

// Parameterized polyphonic percussive and friction contact-gesture synthesizer
// driven by caller-supplied gesture profiles (`ContactGestureProfile`).
//
// Models external hand/body contacts without owning a string or replaying
// recorded samples:
// - Smooth quartic contact pulse `(4 t (1 - t))^2` (zero value and slope at ends).
// - Optional secondary rebound contact with randomized gap and gain.
// - Up to 3 staggered multi-finger extra contacts with independent jitter.
// - Rate-invariant two-one-pole bandpass friction noise normalized by exact
//   discrete impulse energy `Sqrt(3 / E)` so force RMS is invariant across
//   sample rates (8-768 kHz).
// - Continuous sliding mode with Nyquist-faded 3-harmonic Chebyshev winding
//   ridges (Pakarinen, Penttinen & Bank 2007, "Analysis of handling noises on
//   wound strings" [reported]).
// - Independent per-hit SplitMix64 seeding + xorshift64* texture stream so
//   later hits never depend on block sizes or prior hit durations.
// - O(1) audio-thread-safe `Reset()` / `Clear()` via generation counters.
//
// Header-only C++17, zero <cmath>/<cstring>/<vector>, no load-time globals,
// alignof <= 8, NaN/Inf-sanitized.
//
// Extracted from Acustra (`Source/DSP/GuitarNoises.h`), strict superset of
// Aculele (`Source/DSP/HandGestures.h`).

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace protocodus::dsp::oscillators {

struct ContactGestureProfile
{
    float seconds = 0.005f;               // Nominal primary contact duration (s)
    float colourHz = 2000.0f;             // Bandpass friction / winding-ridge center frequency (Hz)
    float body = 0.01f;                   // Body heave force scale
    float pickup = 0.003f;                // Pickup coupling scale
    float air = 0.002f;                   // Direct air-radiation scale
    float arm = 0.0f;                     // Effective lever arm (m) for moment & stereo airSide
    float rebound = 0.0f;                 // Secondary rebound pulse gain (> 0 enables rebound)
    bool slide = false;                   // True for continuous wound-string sliding ridge mode
    int extraContacts = 0;                // Staggered extra contacts (0..3)
    float spreadSeconds = 0.0f;           // Inter-contact stagger interval (s)
    float roughness = 0.18f;              // Friction noise modulation depth on contact force [estimate]
    float referenceSlideSeconds = 0.098f; // Reference slide duration for travelSpeed = ref / duration [estimate]
    float impact = -1.0f;                 // If >= 0: blend [0, 1] for impact * envelope + (1 - 0.8 * impact) * friction; < 0 keeps roughness mode
    bool equalPulses = false;             // True for equally spaced, equal-gain pulses normalized by 1 / (1 + extraContacts)
    float durationBase = 1.27f;           // Non-slide velocity-law duration intercept (Acustra 1.27, Aculele 1.15) [estimate]
    float durationVelScale = 0.42f;       // Non-slide velocity-law duration slope (Acustra 0.42, Aculele 0.25) [estimate]
    float colourBase = 0.56f;             // Non-slide velocity-law colourHz intercept (Acustra 0.56, Aculele 0.65) [estimate]
    float colourVelScale = 0.65f;         // Non-slide velocity-law colourHz slope (Acustra 0.65, Aculele 0.50) [estimate]
    float levelJitter = 0.08f;            // Hit-to-hit level jitter depth (Acustra 0.08, Aculele 0.15) [estimate]
    float airJitter = 0.16f;              // Hit-to-hit direct-air jitter depth (Acustra 0.16, Aculele 0.0) [estimate]
    float armJitter = 0.008f;             // Hit-to-hit lever-arm jitter in m (Acustra 0.008, Aculele 0.014) [estimate]
    bool roundContactLength = true;       // True rounds duration*fs (+0.5) for contact length (Acustra); false truncates (Aculele)
};

struct ContactGestureDrive
{
    float force = 0.0f;
    float moment = 0.0f;
    float pickup = 0.0f;
    float air = 0.0f;
    float airSide = 0.0f;
};

template <std::size_t MaxVoices = 12>
class ContactGestures
{
    static_assert(MaxVoices >= 1, "ContactGestures requires MaxVoices >= 1");

public:
    static constexpr std::size_t kMaxVoices = MaxVoices;
    static constexpr int kMaxExtraContacts = 3;
    static constexpr std::uint64_t kDefaultSeed = 0x6a09e667f3bcc909ULL;

    // Resets the event PRNG seed without silencing active voices.
    void Restart(std::uint64_t seed = kDefaultSeed) noexcept
    {
        seed_ = seed != 0ULL ? seed : kDefaultSeed;
    }

    // O(1) audio-thread-safe voice clear using generation invalidation.
    void Clear() noexcept
    {
        ++generation_;
        if (generation_ == 0ULL)
        {
            // Wraparound guard (after 2^64 clears): zero voice generations safely.
            for (Voice& v : voices_)
                v.gen = 0ULL;
            generation_ = 1ULL;
        }
        active_ = 0;
    }

    // O(1) audio-thread-safe full reset (silences voices and restores seed).
    void Reset(std::uint64_t seed = kDefaultSeed) noexcept
    {
        Clear();
        Restart(seed);
    }

    [[nodiscard]] bool Active() const noexcept { return active_ > 0; }
    [[nodiscard]] int ActiveCount() const noexcept { return active_; }

    void StopChannels(int firstChannel, int lastChannel) noexcept
    {
        if (active_ <= 0)
            return;
        for (Voice& voice : voices_)
        {
            if (IsVoiceActive(voice) && voice.channel >= firstChannel && voice.channel <= lastChannel)
            {
                voice.gen = 0ULL;
                --active_;
            }
        }
    }

    // Smooth quartic pulse (4 * t * (1 - t))^2 on [0, samples - 1], with exact
    // zero value and zero derivative at both endpoints and peak 1.0 at midpoint.
    [[nodiscard]] static float QuarticPulse(int age, int samples) noexcept
    {
        if (age < 0 || age >= samples || samples <= 1)
            return 0.0f;
        const float phase = static_cast<float>(age) / static_cast<float>(samples - 1);
        const float half = 4.0f * phase * (1.0f - phase);
        return half * half;
    }

    // Exact discrete-time impulse energy of the difference of two first-order
    // lowpasses with smoothing coefficients `slowAlpha` and `fastAlpha`:
    //   sum_{n=0}^inf (h_fast[n] - h_slow[n])^2
    //   = a / (2 - a) + b / (2 - b) - 2 a b / (a + b - a b).
    [[nodiscard]] static double BandpassNoiseEnergy(double slowAlpha, double fastAlpha) noexcept
    {
        const double a = math::Clamp(slowAlpha, 0.0, 1.999999);
        const double b = math::Clamp(fastAlpha, 0.0, 1.999999);
        const double denom = a + b - a * b;
        if (!(denom > 0.0))
            return 0.0;
        return a / (2.0 - a) + b / (2.0 - b) - 2.0 * a * b / denom;
    }

    // Triggers one contact gesture voice driven by `profile`. Returns true if
    // inputs were valid and a voice was scheduled.
    bool Trigger(const ContactGestureProfile& profile, float velocity, int channel, double sampleRate) noexcept
    {
        if (!math::IsFinite(velocity) || !(velocity > 0.0f)
            || !math::IsFinite(sampleRate) || sampleRate < 8000.0 || sampleRate > 768000.0
            || !math::IsFinite(profile.seconds) || !(profile.seconds > 0.0f)
            || !math::IsFinite(profile.colourHz) || !(profile.colourHz > 0.0f))
            return false;

        const float strength = math::Min(velocity, 1.0f);
        const float level = strength * (0.35f + 0.65f * strength);
        const float rateHz = static_cast<float>(sampleRate);

        // Select an inactive slot, or steal the voice closest to finishing.
        std::size_t bestIdx = 0;
        int bestRemaining = IsVoiceActive(voices_[0]) ? voices_[0].Remaining() : 0;
        for (std::size_t i = 1; i < kMaxVoices && bestRemaining > 0; ++i)
        {
            const int rem = IsVoiceActive(voices_[i]) ? voices_[i].Remaining() : 0;
            if (rem < bestRemaining)
            {
                bestRemaining = rem;
                bestIdx = i;
            }
        }

        Voice& voice = voices_[bestIdx];
        const bool wasActive = IsVoiceActive(voice);
        if (!wasActive)
            ++active_;

        // One independent SplitMix64 event seed per hit so later hits depend on
        // neither block partition nor earlier voice durations.
        seed_ += 0x9e3779b97f4a7c15ULL;
        std::uint64_t event = seed_;
        event = (event ^ (event >> 30)) * 0xbf58476d1ce4e5b9ULL;
        event = (event ^ (event >> 27)) * 0x94d049bb133111ebULL;
        event ^= event >> 31;

        voice = Voice {};
        voice.gen = generation_;
        voice.random = event != 0ULL ? event : kDefaultSeed;
        voice.channel = channel;
        voice.slide = profile.slide;
        voice.roughness = math::IsFinite(profile.roughness) ? math::Max(0.0f, profile.roughness) : 0.0f;
        voice.useImpactBlend = math::IsFinite(profile.impact) && profile.impact >= 0.0f;
        voice.impact = voice.useImpactBlend ? math::Clamp(profile.impact, 0.0f, 1.0f) : 0.0f;

        const float profDurationBase = (math::IsFinite(profile.durationBase) && profile.durationBase > 0.0f)
            ? math::Min(profile.durationBase, 100.0f) : 1.27f;
        const float profDurationVelScale = (math::IsFinite(profile.durationVelScale) && profile.durationVelScale >= 0.0f)
            ? math::Min(profile.durationVelScale, 100.0f) : 0.42f;
        const float profColourBase = (math::IsFinite(profile.colourBase) && profile.colourBase > 0.0f)
            ? math::Min(profile.colourBase, 100.0f) : 0.56f;
        const float profColourVelScale = (math::IsFinite(profile.colourVelScale) && profile.colourVelScale >= 0.0f)
            ? math::Min(profile.colourVelScale, 100.0f) : 0.65f;
        const float profLevelJitter = (math::IsFinite(profile.levelJitter) && profile.levelJitter >= 0.0f)
            ? math::Min(profile.levelJitter, 0.99f) : 0.08f;
        const float profAirJitter = (math::IsFinite(profile.airJitter) && profile.airJitter >= 0.0f)
            ? math::Min(profile.airJitter, 0.99f) : 0.16f;
        const float profArmJitter = (math::IsFinite(profile.armJitter) && profile.armJitter >= 0.0f)
            ? math::Min(profile.armJitter, 10.0f) : 0.008f;

        const float durScale = voice.slide
            ? (1.15f - 0.80f * strength)
            : math::Max(1.0e-4f, profDurationBase - profDurationVelScale * strength);
        const float duration = math::Max(1.0e-5f, profile.seconds
            * durScale
            * (1.0f + 0.12f * Draw(voice.random)));
        const float refSlide = (math::IsFinite(profile.referenceSlideSeconds) && profile.referenceSlideSeconds > 0.0f)
            ? profile.referenceSlideSeconds : 0.098f;
        const float travelSpeed = voice.slide ? (refSlide / duration) : 1.0f;

        const double rawContactSamples = static_cast<double>(duration) * sampleRate
            + (profile.roundContactLength ? 0.5 : 0.0);
        const double contactSamples = math::Clamp(rawContactSamples, 3.0, 1.0e8);
        voice.contact = static_cast<int>(contactSamples);
        voice.end = voice.contact;

        if (math::IsFinite(profile.rebound) && profile.rebound > 0.0f)
        {
            // [estimate] Stochastic secondary rebound gap (3-7 ms) and half-duration bounce.
            const float gap = 0.003f + 0.002f * (1.0f + Draw(voice.random));
            voice.secondStart = voice.contact + static_cast<int>(static_cast<double>(gap) * sampleRate);
            voice.secondContact = math::Max(3, voice.contact / 2);
            voice.secondGain = profile.rebound * (1.0f + 0.25f * Draw(voice.random));
            voice.end = voice.secondStart + voice.secondContact;
        }

        const int extras = math::Clamp(profile.extraContacts, 0, kMaxExtraContacts);
        const float spread = (math::IsFinite(profile.spreadSeconds) && profile.spreadSeconds > 0.0f)
            ? profile.spreadSeconds : 0.0f;
        if (profile.equalPulses)
        {
            voice.primaryGain = 1.0f / static_cast<float>(1 + extras);
            voice.secondGain *= voice.primaryGain;
            if (extras > 0)
            {
                const double spacingPos = sampleRate * static_cast<double>(spread)
                    * (1.25 - 0.42 * static_cast<double>(strength) + 0.12 * static_cast<double>(Draw(voice.random)));
                for (int finger = 0; finger < extras; ++finger)
                {
                    ExtraContact& extra = voice.extra[static_cast<std::size_t>(finger)];
                    const double startPos = static_cast<double>(finger + 1) * spacingPos;
                    extra.start = static_cast<int>(math::Clamp(startPos, 0.0, 1.0e8));
                    extra.samples = voice.contact;
                    extra.gain = voice.primaryGain;
                    voice.end = math::Max(voice.end, extra.start + extra.samples);
                }
            }
        }
        else
        {
            voice.primaryGain = 1.0f;
            for (int finger = 0; finger < extras; ++finger)
            {
                ExtraContact& extra = voice.extra[static_cast<std::size_t>(finger)];
                const double startPos = sampleRate * static_cast<double>(spread)
                    * (static_cast<double>(finger) + 0.8 + 0.10 * static_cast<double>(Draw(voice.random)));
                extra.start = math::Max(0, static_cast<int>(math::Clamp(startPos, 0.0, 1.0e8)));
                extra.samples = math::Max(3, static_cast<int>(
                    static_cast<float>(voice.contact) * (0.62f + 0.08f * Draw(voice.random))));
                extra.gain = (0.55f - 0.10f * static_cast<float>(finger))
                    * (1.0f + 0.10f * Draw(voice.random));
                voice.end = math::Max(voice.end, extra.start + extra.samples);
            }
        }

        const float pressure = level * travelSpeed * (1.0f + profLevelJitter * Draw(voice.random));
        const float profBody = math::IsFinite(profile.body) ? profile.body : 0.0f;
        const float profPickup = math::IsFinite(profile.pickup) ? profile.pickup : 0.0f;
        const float profAir = math::IsFinite(profile.air) ? profile.air : 0.0f;
        const float profArm = math::IsFinite(profile.arm) ? profile.arm : 0.0f;

        voice.body = pressure * profBody;
        voice.pickup = pressure * profPickup;
        voice.air = pressure * profAir * (1.0f + profAirJitter * Draw(voice.random));
        voice.arm = profArm + profArmJitter * Draw(voice.random);

        const float centre = math::Clamp(profile.colourHz
            * (voice.slide ? travelSpeed : (profColourBase + profColourVelScale * strength))
            * (1.0f + 0.13f * Draw(voice.random)), 10.0f, 0.17f * rateHz);

        // Difference of two first-order lowpasses, normalized by Sqrt(3 / energy)
        // (variance of Uniform[-1, 1] is 1/3) for exact rate-invariant force RMS.
        // Band edges 0.48*centre and 2.0*centre span ~2 octaves around colourHz [estimate].
        voice.slow = Pole(0.48f * centre, sampleRate);
        voice.fast = Pole(2.0f * centre, sampleRate);
        const double energy = BandpassNoiseEnergy(static_cast<double>(voice.slow), static_cast<double>(voice.fast));
        voice.noiseGain = energy > 1.0e-18 ? static_cast<float>(math::Sqrt(3.0 / energy)) : 0.0f;

        voice.phase = 0.5f + 0.5f * Draw(voice.random);
        voice.ridgeRate = centre / rateHz;
        voice.ridgeSweep = 0.35f * Draw(voice.random);
        for (std::size_t partial = 0; partial < voice.ridgeWeights.size(); ++partial)
        {
            const float harmonic = static_cast<float>(partial + 1);
            const float maximumFrequency = harmonic * voice.ridgeRate
                * (1.0f + math::Abs(voice.ridgeSweep));
            const float available = math::Clamp((0.45f - maximumFrequency) / 0.10f, 0.0f, 1.0f);
            voice.ridgeWeights[partial] = available / (harmonic * harmonic);
        }
        return true;
    }

    // Advances all active voices by one sample and sums their drive outputs.
    [[nodiscard]] ContactGestureDrive Render() noexcept
    {
        ContactGestureDrive result {};
        if (active_ <= 0)
            return result;

        for (Voice& voice : voices_)
        {
            if (!IsVoiceActive(voice))
                continue;
            const int age = voice.age++;
            const float first = voice.primaryGain * QuarticPulse(age, voice.contact);
            const float second = voice.secondGain * QuarticPulse(age - voice.secondStart, voice.secondContact);
            float contact = first + second;
            for (const ExtraContact& extra : voice.extra)
            {
                if (extra.samples > 0)
                    contact += extra.gain * QuarticPulse(age - extra.start, extra.samples);
            }

            const float white = Draw(voice.random);
            voice.low += voice.slow * (white - voice.low);
            voice.high += voice.fast * (white - voice.high);
            const float rough = voice.noiseGain * (voice.high - voice.low);
            float air = contact * rough;
            float force = 0.0f;

            if (voice.slide)
            {
                // Pad traversing wound-string ridges with acceleration contour [estimate] and per-stroke sweep.
                // Clamp age to [0, voice.contact] so rebound/extraContacts past primary contact never
                // push ridgeSweep outside [-1, 1] (preserving the Nyquist fade bound and positive phase rate).
                const float speed = 0.62f + 0.38f * first;
                const int clampedAge = math::Clamp(age, 0, voice.contact);
                const float sweep = 1.0f + voice.ridgeSweep
                    * (2.0f * static_cast<float>(clampedAge) / static_cast<float>(voice.contact) - 1.0f);
                voice.phase += voice.ridgeRate * speed * sweep;
                voice.phase -= static_cast<float>(math::Floor(static_cast<double>(voice.phase)));
                // Finite 3-harmonic Fourier approximation to a rounded winding ridge
                // (Pakarinen, Penttinen & Bank 2007 [reported]), bandlimited via ridgeWeights.
                const float cosine = static_cast<float>(math::CosTurns(static_cast<double>(voice.phase)));
                const float cosine2 = 2.0f * cosine * cosine - 1.0f;
                const float cosine3 = (4.0f * cosine * cosine - 3.0f) * cosine;
                const float ridge = 0.60792710185f * (voice.ridgeWeights[0] * cosine
                    + voice.ridgeWeights[1] * cosine2 + voice.ridgeWeights[2] * cosine3);
                air = contact * (0.65f * rough + 0.35f * ridge);
                force = air;
            }
            else if (voice.useImpactBlend)
            {
                // [sibling] Aculele HandGestures.h: friction attenuation under impact blend.
                force = voice.impact * contact + (1.0f - 0.8f * voice.impact) * air;
            }
            else
            {
                force = contact * math::Max(0.0f, 1.0f + voice.roughness * rough);
            }

            const float heave = voice.body * force;
            const float direct = voice.air * air;
            result.force += heave;
            result.moment += heave * voice.arm;
            result.pickup += voice.pickup * (voice.slide ? air : (voice.useImpactBlend ? force : (force + 0.2f * air)));
            result.air += direct;
            result.airSide += direct * (4.0f * voice.arm);

            if (voice.Remaining() <= 0)
            {
                voice.gen = 0ULL;
                --active_;
            }
        }
        return result;
    }

private:
    struct ExtraContact
    {
        int start = 0;
        int samples = 0;
        float gain = 0.0f;
    };

    struct Voice
    {
        std::uint64_t gen = 0ULL;
        std::uint64_t random = 0ULL;
        int age = 0;
        int end = 0;
        int contact = 0;
        int secondStart = 0;
        int secondContact = 0;
        int channel = 0;
        float body = 0.0f;
        float pickup = 0.0f;
        float air = 0.0f;
        float arm = 0.0f;
        float secondGain = 0.0f;
        float slow = 0.0f;
        float fast = 0.0f;
        float low = 0.0f;
        float high = 0.0f;
        float noiseGain = 0.0f;
        float phase = 0.0f;
        float ridgeRate = 0.0f;
        float ridgeSweep = 0.0f;
        std::array<float, 3> ridgeWeights {};
        float roughness = 0.0f;
        float primaryGain = 1.0f;
        float impact = 0.0f;
        std::array<ExtraContact, kMaxExtraContacts> extra {};
        bool slide = false;
        bool useImpactBlend = false;

        [[nodiscard]] int Remaining() const noexcept { return end > age ? (end - age) : 0; }
    };

    [[nodiscard]] bool IsVoiceActive(const Voice& v) const noexcept
    {
        return v.gen == generation_ && v.age < v.end;
    }

    [[nodiscard]] static float Pole(float frequency, double rate) noexcept
    {
        return static_cast<float>(-math::Expm1(-math::kTwoPi * static_cast<double>(frequency) / rate));
    }

    [[nodiscard]] static float Draw(std::uint64_t& state) noexcept
    {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        const std::uint64_t value = (state * 0x2545f4914f6cdd1dULL) >> 40;
        return static_cast<float>(value) / 8388608.0f - 1.0f;
    }

    std::uint64_t seed_ = kDefaultSeed;
    std::uint64_t generation_ = 1ULL;
    std::array<Voice, kMaxVoices> voices_ {};
    int active_ = 0;
};

} // namespace protocodus::dsp::oscillators
