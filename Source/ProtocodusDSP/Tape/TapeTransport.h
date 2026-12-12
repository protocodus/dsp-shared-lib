#pragma once

// Everything about the tape machine that moves: speed deviation as a
// modulated delay (wow, flutter, scrape, weave, azimuth skew), contact AM
// flutter, dropouts, and the brake that stops and starts the reels.
//
// Speed deviation becomes delay: with a fractional speed error e(t), the
// time displacement of the reproduced signal is its integral. The slow
// modulators run at a control rate of one step in 16 samples with exact
// (rate-independent) updates, and the delay is ramped between steps.
//
// The large rings are detail::LazyRing: Reset() zeroes two integers and
// returns, and a read older than what has been written since gives zero.
//
// Sources: Gillespie, "Exact numerical simulation of the Ornstein-Uhlenbeck
// process and its integral", Phys. Rev. E 54 (1996), for the random
// modulators; Wallace (TapeLoss.h) for the spacing law a dropout follows.

#include "ProtocodusDSP/Filters/Biquad.h"
#include "ProtocodusDSP/Filters/DelayLine.h"
#include "ProtocodusDSP/Filters/OnePole.h"
#include "ProtocodusDSP/Math/Random.h"
#include "ProtocodusDSP/Math/Simd.h"
#include "ProtocodusDSP/Oscillators/Quadrature.h"
#include "ProtocodusDSP/Tape/TapeSpecs.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace protocodus::dsp::tape {

// Quadrature oscillator with quadratic-convergence Newton-Raphson unit-circle lock.
struct QuadratureOsc
{
    double c = 1.0, s = 0.0;
    double dC = 1.0, dS = 0.0;

    void Prepare(double fs, double freqHz, double phaseRad = 0.0) noexcept
    {
        SetFrequency(fs, freqHz);
        math::SinCos(phaseRad, s, c);
    }

    // The rate alone: the phase carries on from where it is.
    void SetFrequency(double fs, double freqHz) noexcept
    {
        const double w = math::kTwoPi * freqHz / fs;
        math::SinCos(w, dS, dC);
    }

    inline void Tick() noexcept
    {
        // Step first keeps the oscillator's c*dS + s*dC rounding order.
        const auto next = oscillators::RotateQuadrature(dC, dS, c, s);
        c = next.cosine;
        s = next.sine;
    }
};

// An Ornstein-Uhlenbeck process stepped by a fixed interval T with
// Gillespie's exact update, so its statistics do not depend on the interval:
//
//   e <- e exp(-T / tau) + sigma sqrt(1 - exp(-2 T / tau)) N(0, 1)
//
// Its stationary deviation is sigma and its correlation time tau = 1 /
// (2 pi cornerHz).
struct OuProcess
{
    double value = 0.0;
    double decay = 0.0;
    double diffusion = 1.0;
    double tau = 1.0;

    void Prepare(double intervalSeconds, double cornerHz) noexcept
    {
        tau = 1.0 / (math::kTwoPi * math::Max(1.0e-3, cornerHz));
        decay = math::Exp(-intervalSeconds / tau);
        diffusion = math::Sqrt(-math::Expm1(-2.0 * intervalSeconds / tau));
    }

    void Reset() noexcept { value = 0.0; }

    double Next(double sigma, math::Random& rng) noexcept
    {
        value = math::FlushTiny(value * decay + sigma * diffusion * rng.Gaussian(), 1.0e-30);
        return value;
    }
};

// The leaky integral of a speed deviation, which is its time displacement:
//
//   d <- d exp(-T / T_l) + T_l (1 - exp(-T / T_l)) e
//
// The leak keeps the random walk bounded. Driven by an OuProcess of
// deviation sigma and correlation time tau, its stationary deviation is
// sigma T_l sqrt(tau / (tau + T_l)), which sets the excursion budget.
struct LeakyIntegral
{
    double value = 0.0;
    double decay = 0.0;
    double gain = 0.0;
    double leakSeconds = 1.0;

    void Prepare(double intervalSeconds, double leakCornerHz) noexcept
    {
        leakSeconds = 1.0 / (math::kTwoPi * math::Max(1.0e-3, leakCornerHz));
        decay = math::Exp(-intervalSeconds / leakSeconds);
        gain = -leakSeconds * math::Expm1(-intervalSeconds / leakSeconds);
    }

    void Reset() noexcept { value = 0.0; }

    double Next(double e) noexcept
    {
        value = math::FlushTiny(value * decay + gain * e, 1.0e-30);
        return value;
    }

    double StationarySigma(double sigma, double tau) const noexcept
    {
        return sigma * leakSeconds * math::Sqrt(tau / (tau + leakSeconds));
    }
};

namespace detail {

// A ring that need not be cleared. Reset() forgets what was written; until
// the ring has been filled again, a tap older than the first write since
// reads as zero. Tap 0 is the sample written last.
template <typename T, int Capacity>
class LazyRing
{
    static_assert(Capacity >= 8 && (Capacity & (Capacity - 1)) == 0, "Capacity must be a power of two >= 8");

public:
    static constexpr int kCapacity = Capacity;
    static constexpr int kMask = Capacity - 1;

    void Reset() noexcept
    {
        write_ = 0;
        filled_ = 0;
    }

    void Write(T x) noexcept
    {
        data_[static_cast<std::size_t>(write_)] = x;
        write_ = (write_ + 1) & kMask;
        filled_ += filled_ < Capacity ? 1 : 0;
    }

    int Filled() const noexcept { return filled_; }

    T Tap(int ago) const noexcept
    {
        return ago < filled_ ? data_[static_cast<std::size_t>((write_ - 1 - ago) & kMask)] : T {};
    }

    // `count` samples in the order they were written, the first being tap
    // `oldest`: the ring's own storage when they are contiguous and written,
    // otherwise a copy in `scratch`.
    const T* Window(int oldest, int count, T* scratch) const noexcept
    {
        const int start = (write_ - 1 - oldest) & kMask;
        if (oldest < filled_ && start + count <= Capacity)
            return data_.data() + start;
        for (int t = 0; t < count; ++t)
            scratch[t] = Tap(oldest - t);
        return scratch;
    }

private:
    std::array<T, static_cast<std::size_t>(Capacity)> data_ {};
    int write_ = 0;
    int filled_ = 0;
};

constexpr std::uint64_t MixSeed(std::uint64_t fixed, std::uint64_t user) noexcept
{
    return user == 0 ? fixed : fixed ^ (user * 0x9E3779B97F4A7C15ull);
}

// One step of a control-rate one-pole toward a target, landing on it exactly
// once within 1e-9.
inline double Approach(double value, double target, double coefficient) noexcept
{
    const double next = value + coefficient * (target - value);
    return math::Abs(target - next) < 1.0e-9 ? target : next;
}

} // namespace detail

// Wow, flutter, scrape, weave and contact AM, as the delay each lane reads
// the tape at and the gain it is written with.
//
// All of it is common to both lanes (one tape, one capstan) but the two
// differential terms, weave and the scrape's decorrelation, which exist only
// in TrueStereo and scale with stereoDeviation.
//
//   wow, random       OU deviation, corner 0.5 Hz, through a leaky integral
//   wow, reel         sine at v / (2 pi reelRadius)
//   flutter, capstan  sine at v / (pi capstanDiameter), plus 0.3 of it at twice that
//   flutter, roller   sine at v / (pi rollerDiameter)
//   flutter, random   OU deviation, corner 12 Hz, through a leaky integral
//   weave             OU angle, corner 1.5 Hz, added to the azimuth
//   scrape            white noise through a resonator, per sample
//   AM                1 + amPeak (0.6 capstan sine + 0.4 OU noise, corner 8 Hz)
//
// The corners, the 0.1 Hz leak, the 0.3 second-harmonic weight and the
// 0.6 / 0.4 AM split are [estimate]s. Rotation rates follow from geometry,
// so they scale with speed.
class TransportModulator
{
public:
    static constexpr int kControlInterval = 16;

    struct Settings
    {
        double depth         = 0.0; // multiplier of the machine's deviations: m(wowFlutterDepth) sqrt(0.381 / v)
        double wowGain       = 1.0; // g_w = Min(1, 1 - balance)
        double flutterGain   = 1.0; // g_f = Min(1, 1 + balance)
        double scrape        = 1.0; // 2 * scrapeDepth
        double amPeak        = 0.0; // peak amplitude modulation
        double azimuth       = 0.0; // head tilt, radians
        double differential  = 0.0; // stereoDeviation in TrueStereo, 0 otherwise
    };

    // Setup time. baseDelay is the transport's fixed latency in samples and
    // capacity its ring, which together bound the excursion.
    void Prepare(double fs, int baseDelay, int capacity) noexcept
    {
        fs_ = math::Max(1.0, fs);
        base_ = static_cast<double>(baseDelay);
        capacity_ = static_cast<double>(capacity);
        interval_ = static_cast<double>(kControlInterval) / fs_;
        controlRate_ = fs_ / static_cast<double>(kControlInterval);
        wow_.Prepare(interval_, 0.5);
        flutter_.Prepare(interval_, 12.0);
        weave_.Prepare(interval_, 1.5);
        am_.Prepare(interval_, 8.0);
        wowLag_.Prepare(interval_, 0.1);
        flutterLag_.Prepare(interval_, 0.1);
        smooth_ = -math::Expm1(-interval_ / 0.025);
        SetInterpolatorTaps(16);
        Reset(0);
    }

    // The interpolator's reach sets how close to zero delay a read may come.
    void SetInterpolatorTaps(int taps) noexcept
    {
        guard_ = static_cast<double>(taps / 2 + 1);
        maxExcursion_ = math::Max(1.0, 0.5 * (capacity_ - base_ - 2.0 * guard_));
    }

    // Rates and amplitudes from the machine and the speed. The oscillators
    // keep their phase.
    void Configure(const MachineSpec& m, double speedMetresPerSecond) noexcept
    {
        spec_ = m;
        speed_ = math::Max(1.0e-3, speedMetresPerSecond);
        reelHz_ = speed_ / (math::kTwoPi * math::Max(1.0e-3, m.reelRadiusM));
        capstanHz_ = speed_ / (math::kPi * math::Max(1.0e-4, m.capstanDiameterM));
        rollerHz_ = speed_ / (math::kPi * math::Max(1.0e-4, m.rollerDiameterM));
        reel_.SetFrequency(controlRate_, reelHz_);
        capstan_.SetFrequency(controlRate_, capstanHz_);
        roller_.SetFrequency(controlRate_, rollerHz_);

        const filters::Biquad band = filters::Design(filters::Shape::BandPass,
                                                     math::Clamp(m.scrapeHz, 20.0, 0.45 * fs_),
                                                     math::Max(0.3, m.scrapeQ), 0.0, fs_);
        scrapeFilter_.SetBoth(band);
        // A band-pass b0 (1 - z^-2) / (1 + a1 z^-1 + a2 z^-2) passes white
        // noise of variance s^2 with variance s^2 * 2 b0^2 / (1 - a2); the
        // uniform (-1, 1) draw has variance 1/3.
        const double variance = 2.0 * band.b0 * band.b0 / math::Max(1.0e-12, 1.0 - band.a2) / 3.0;
        scrapeUnit_ = variance > 0.0 ? 1.0 / math::Sqrt(variance) : 0.0;
    }

    void SetTargets(const Settings& s) noexcept { target_ = s; }
    const Settings& Targets() const noexcept { return target_; }

    // Take the targets at once, with no glide: at setup, or behind a muted output.
    void Snap() noexcept
    {
        now_ = target_;
        azimuthNow_ = target_.azimuth;
    }

    // O(1). Seeds and phases are restored, so what follows a Reset repeats.
    void Reset(std::uint64_t seed) noexcept
    {
        rngWow_ = math::Random(detail::MixSeed(0xA5A55A5A12345678ull, seed));
        rngFlutter_ = math::Random(detail::MixSeed(0x5A5AA5A598765432ull, seed));
        rngWeave_ = math::Random(detail::MixSeed(0x3C6EF372FE94F82Bull, seed));
        rngAm_ = math::Random(detail::MixSeed(0xBB67AE8584CAA73Bull, seed));
        rngScrape_ = math::Random(detail::MixSeed(0x1F83D9ABFB41BD6Bull, seed));
        wow_.Reset(); flutter_.Reset(); weave_.Reset(); am_.Reset();
        wowLag_.Reset(); flutterLag_.Reset();
        // [estimate] Unrelated starting phases for the three rotating parts.
        reel_.Prepare(controlRate_, reelHz_, 0.0);
        capstan_.Prepare(controlRate_, capstanHz_, 1.1);
        roller_.Prepare(controlRate_, rollerHz_, 2.3);
        scrapeFilter_.Clear();
        scrapeLive_ = false;
        offset_ = 0.0;
        Snap();
        delayNow_ = math::Double2::Splat(base_);
        delayStep_ = math::Double2::Splat(0.0);
        amNow_ = 1.0;
        amStep_ = 0.0;
        excursion_ = 0.0;
        scrapeGain_ = 0.0;
        still_ = true;
    }

    // A single channel has no second lane to differ from: weave and the
    // scrape's decorrelation are left out while this is set.
    void SetMono(bool mono) noexcept { mono_ = mono; }

    // One control step: move every modulator on and aim the per-sample ramps
    // at where the delay and the AM gain should be 16 samples from now.
    void Tick() noexcept
    {
        now_.depth = detail::Approach(now_.depth, target_.depth, smooth_);
        now_.wowGain = detail::Approach(now_.wowGain, target_.wowGain, smooth_);
        now_.flutterGain = detail::Approach(now_.flutterGain, target_.flutterGain, smooth_);
        now_.scrape = detail::Approach(now_.scrape, target_.scrape, smooth_);
        now_.amPeak = detail::Approach(now_.amPeak, target_.amPeak, smooth_);
        now_.differential = detail::Approach(now_.differential, target_.differential, smooth_);
        Aim();
    }

    // The ramps, one sample on. Delay() is each lane's read position in
    // samples behind the sample just written.
    inline void Advance() noexcept
    {
        delayNow_ += delayStep_;
        amNow_ += amStep_;
    }

    math::Double2 Delay() const noexcept { return delayNow_; }
    double AmGain() const noexcept { return amNow_; }

    // True while every modulator is at rest and the head is square: the
    // delay is the base delay exactly and the gain is 1, so the transport is
    // an integer tap.
    bool Still() const noexcept { return still_; }

    // Instantaneous signed fractional speed deviation (-d(delay)/dt).
    double SpeedDeviation() const noexcept
    {
        return still_ ? 0.0 : -0.5 * (delayStep_[0] + delayStep_[1]);
    }

    bool ScrapeLive() const noexcept { return scrapeLive_; }

    // The scrape's displacement for this sample, in samples, per lane.
    inline math::Double2 NextScrape() noexcept
    {
        const double common = rngScrape_.Bipolar();
        math::Double2 noise = math::Double2::Splat(common);
        if (scrapeRho_ < 1.0)
        {
            const double own = math::Sqrt(1.0 - scrapeRho_ * scrapeRho_);
            noise = math::Double2::Of(scrapeRho_ * common + own * rngScrape_.Bipolar(),
                                      scrapeRho_ * common + own * rngScrape_.Bipolar());
        }
        return scrapeFilter_.Process(noise) * scrapeGain_;
    }

    // The largest delay swing the settings ask for, in samples (the P of
    // the excursion budget), and the centre offset it has moved the read by.
    double Excursion() const noexcept { return excursion_; }
    double CentreOffset() const noexcept { return offset_; }

    double ReelHz() const noexcept { return reelHz_; }
    double CapstanHz() const noexcept { return capstanHz_; }
    double RollerHz() const noexcept { return rollerHz_; }

private:
    void Aim() noexcept
    {
        const double a = now_.depth;
        const double differential = mono_ ? 0.0 : now_.differential;
        const double wowScale = a * now_.wowGain, flutterScale = a * now_.flutterGain;
        const double inv2Pi = 1.0 / math::kTwoPi;

        // Seconds of displacement from each component.
        double seconds = 0.0;
        const bool moving = a > 0.0 || wowLag_.value != 0.0 || flutterLag_.value != 0.0
                         || wow_.value != 0.0 || flutter_.value != 0.0;
        double reelAmp = 0.0, capstanAmp = 0.0, rollerAmp = 0.0;
        if (moving)
        {
            const double wowSigma = wowScale * spec_.wowSigma;
            const double flutterSigma = flutterScale * spec_.flutterSigma;
            seconds += wowLag_.Next(wow_.Next(wowSigma, rngWow_));
            seconds += flutterLag_.Next(flutter_.Next(flutterSigma, rngFlutter_));

            reelAmp = wowScale * spec_.reelDeviation * inv2Pi / reelHz_;
            capstanAmp = flutterScale * spec_.capstanDeviation * inv2Pi / capstanHz_;
            rollerAmp = flutterScale * spec_.rollerDeviation * inv2Pi / rollerHz_;
            seconds += reelAmp * reel_.s;
            seconds += capstanAmp * (capstan_.s + 0.15 * (2.0 * capstan_.s * capstan_.c));
            seconds += rollerAmp * roller_.s;

            excursion_ = fs_ * (4.0 * wowLag_.StationarySigma(wowSigma, wow_.tau)
                                + 4.0 * flutterLag_.StationarySigma(flutterSigma, flutter_.tau)
                                + reelAmp + 1.15 * capstanAmp + rollerAmp);
            // At rest and decayed to nothing: the delay is the base again.
            if (a == 0.0 && math::Abs(seconds) < 1.0e-12)
            {
                wow_.Reset(); flutter_.Reset(); wowLag_.Reset(); flutterLag_.Reset();
                seconds = 0.0;
            }
        }
        else
        {
            excursion_ = 0.0;
        }
        // The rotating parts turn whether or not they are heard.
        reel_.Tick();
        capstan_.Tick();
        roller_.Tick();

        // Negative excursion available without added delay is base - guard.
        // Beyond it the centre moves back, slewed at 0.5 % of a sample per
        // sample; the swing itself is soft-limited so a read cannot leave
        // the ring.
        const double budget = math::Min(excursion_, maxExcursion_);
        const double wantOffset = math::Max(0.0, budget - (base_ - guard_));
        const double maxSlew = 0.005 * static_cast<double>(kControlInterval);
        offset_ += math::Clamp(wantOffset - offset_, -maxSlew, maxSlew);
        if (math::Abs(offset_) < 1.0e-9)
            offset_ = 0.0;
        const double swing = seconds * fs_;
        const double ratio = swing / maxExcursion_;
        const double common = offset_ + swing / math::Sqrt(1.0 + ratio * ratio);

        // Azimuth skew: two gaps a track pitch apart on a line tilted by
        // theta meet one recorded instant pitch sin(theta) / v apart. A
        // change of tilt slews at 0.05 % of a sample per sample; weave is a
        // moving tilt on top and is not slewed.
        const double perRadian = spec_.trackPitchM / speed_ * fs_;
        const double maxTilt = 0.0005 * static_cast<double>(kControlInterval) / math::Max(1.0e-9, perRadian);
        azimuthNow_ += math::Clamp(target_.azimuth - azimuthNow_, -maxTilt, maxTilt);
        double tilt = azimuthNow_;
        const double weaveSigma = a * differential * spec_.weaveSigmaRadians;
        if (weaveSigma > 0.0 || weave_.value != 0.0)
            tilt += weave_.Next(weaveSigma, rngWeave_);
        const double skew = tilt != 0.0 ? perRadian * math::Sin(tilt) : 0.0;

        const math::Double2 aim = math::Double2::Of(base_ + common - 0.5 * skew, base_ + common + 0.5 * skew);
        const math::Double2 gap = aim - delayNow_;
        if (math::Abs(gap[0]) < 1.0e-9 && math::Abs(gap[1]) < 1.0e-9)
        {
            delayNow_ = aim;
            delayStep_ = math::Double2::Splat(0.0);
        }
        else
        {
            delayStep_ = gap * (1.0 / kControlInterval);
        }

        // Contact AM.
        double amAim = 1.0;
        if (now_.amPeak > 0.0 || am_.value != 0.0)
            amAim = 1.0 + now_.amPeak * (0.6 * capstan_.s + 0.4 * am_.Next(1.0, rngAm_));
        if (now_.amPeak == 0.0 && math::Abs(amAim - 1.0) < 1.0e-12)
        {
            am_.Reset();
            amAim = 1.0;
        }
        if (math::Abs(amAim - amNow_) < 1.0e-12)
        {
            amNow_ = amAim;
            amStep_ = 0.0;
        }
        else
        {
            amStep_ = (amAim - amNow_) * (1.0 / kControlInterval);
        }

        // Scrape: rms displacement depth * 2 scrapeDepth * scrapeSigma,
        // lanes correlated by rho = 1 - 0.5 stereoDeviation in TrueStereo.
        const double scrapeRms = a * now_.scrape * spec_.scrapeSigmaSeconds * fs_;
        scrapeGain_ = scrapeRms * scrapeUnit_;
        scrapeRho_ = math::Clamp(1.0 - 0.5 * differential, 0.0, 1.0);
        const bool scrapeWanted = scrapeGain_ > 0.0;
        if (!scrapeWanted && scrapeLive_)
            scrapeFilter_.Clear();
        scrapeLive_ = scrapeWanted;

        still_ = !scrapeLive_ && delayStep_[0] == 0.0 && delayStep_[1] == 0.0
              && delayNow_[0] == base_ && delayNow_[1] == base_ && amNow_ == 1.0 && amStep_ == 0.0;
    }

    double fs_ = 48000.0;
    double base_ = 100.0;
    double capacity_ = 16384.0;
    double interval_ = 16.0 / 48000.0;
    double controlRate_ = 3000.0;
    double guard_ = 9.0;
    double maxExcursion_ = 8000.0;
    double smooth_ = 0.0125;
    double speed_ = 0.381;
    double reelHz_ = 0.6, capstanHz_ = 12.0, rollerHz_ = 3.8;
    MachineSpec spec_ {};
    Settings target_ {};
    Settings now_ {};
    double azimuthNow_ = 0.0;

    OuProcess wow_, flutter_, weave_, am_;
    LeakyIntegral wowLag_, flutterLag_;
    QuadratureOsc reel_, capstan_, roller_;
    math::Random rngWow_ { 0 }, rngFlutter_ { 0 }, rngWeave_ { 0 }, rngAm_ { 0 }, rngScrape_ { 0 };

    filters::BiquadPair scrapeFilter_;
    double scrapeUnit_ = 0.0;
    double scrapeGain_ = 0.0;
    double scrapeRho_ = 1.0;
    bool scrapeLive_ = false;

    double excursion_ = 0.0;
    double offset_ = 0.0;
    math::Double2 delayNow_ = math::Double2::Splat(100.0);
    math::Double2 delayStep_ = math::Double2::Splat(0.0);
    double amNow_ = 1.0;
    double amStep_ = 0.0;
    bool still_ = true;
    bool mono_ = false;
};

// The transport's delay: two lanes, each read at its own fractional delay
// behind the sample just written. Three interpolators by quality: 4-point
// Hermite, and Kaiser-windowed sinc of 16 and of 32 taps.
//
// The 16-tap table has 128 phases and the 32-tap one 256: with linear
// interpolation between phases that puts the table's own error near -80 and
// -92 dB, under each window's stopband, and keeps the two tables to 164 KB.
// Kaiser beta 6 (16 taps: 63 dB, flat to 0.37 fs) and 8 (32 taps: 81 dB,
// flat to 0.42 fs) trade passband for image rejection [estimate].
class TransportDelay
{
public:
    static constexpr int kCapacity = 16384;

    void Prepare(double fs) noexcept
    {
        // Reserve >2 ms headroom so negative wow excursion never hits zero delay.
        base_ = static_cast<int>(math::Ceil(0.002 * math::Max(1.0, fs))) + 4;
        Reset();
    }

    void Reset() noexcept
    {
        ring_[0].Reset();
        ring_[1].Reset();
    }

    // 4 (Hermite), 16 or 32 (Kaiser sinc).
    void SetInterpolatorTaps(int taps) noexcept { taps_ = taps >= 32 ? 32 : (taps >= 16 ? 16 : 4); }
    int InterpolatorTaps() const noexcept { return taps_; }

    int LatencySamples() const noexcept { return base_; }

    // Write a frame and read it back at exactly the base delay, bit for bit.
    inline math::Double2 ProcessInteger(math::Double2 x) noexcept
    {
        ring_[0].Write(x[0]);
        ring_[1].Write(x[1]);
        return math::Double2::Of(ring_[0].Tap(base_), ring_[1].Tap(base_));
    }

    // Write a frame and read each lane `delay` samples behind it.
    inline math::Double2 Process(math::Double2 x, math::Double2 delay) noexcept
    {
        ring_[0].Write(x[0]);
        ring_[1].Write(x[1]);
        if (taps_ == 16)
            return ReadSinc(sinc16_, delay);
        if (taps_ == 32)
            return ReadSinc(sinc32_, delay);
        return ReadHermite(delay);
    }

private:
    static double Held(double delay, double low) noexcept
    {
        // A NaN compares false and takes the low end.
        return delay > low ? math::Min(delay, static_cast<double>(kCapacity - 40)) : low;
    }

    math::Double2 ReadHermite(math::Double2 delay) const noexcept
    {
        math::Double2 taps[4] {};
        double fraction[2] {};
        double lane[2][4] {};
        for (int ch = 0; ch < 2; ++ch)
        {
            const double d = Held(delay[ch], 1.0);
            const int whole = static_cast<int>(d);
            fraction[ch] = d - static_cast<double>(whole);
            for (int t = 0; t < 4; ++t)
                lane[ch][t] = ring_[ch].Tap(whole - 1 + t);
        }
        for (int t = 0; t < 4; ++t)
            taps[t] = math::Double2::Of(lane[0][t], lane[1][t]);
        return filters::InterpolateHermite3(taps[0], taps[1], taps[2], taps[3],
                                            math::Double2::Of(fraction[0], fraction[1]));
    }

    template <std::size_t Taps, std::size_t Phases>
    math::Double2 ReadSinc(const filters::KaiserSincTable<Taps, Phases>& table, math::Double2 delay) const noexcept
    {
        constexpr int before = static_cast<int>(Taps / 2 - 1);
        double scratch[2][Taps] {};
        const double* window[2] {};
        double fraction[2] {};
        for (int ch = 0; ch < 2; ++ch)
        {
            const double d = Held(delay[ch], static_cast<double>(before));
            const int whole = static_cast<int>(d);
            fraction[ch] = 1.0 - (d - static_cast<double>(whole));
            window[ch] = ring_[ch].Window(whole + 1 + before, static_cast<int>(Taps), scratch[ch]);
        }
        return table.ReadPair(fraction[0], window[0], fraction[1], window[1]);
    }

    detail::LazyRing<double, kCapacity> ring_[2];
    filters::KaiserSincTable<16, 128> sinc16_ { 6.0 };
    filters::KaiserSincTable<32, 256> sinc32_ { 8.0 };
    int base_ = 100;
    int taps_ = 16;
};

// AM contact flutter on its own, for callers outside TapeMachine:
//   gain = 1 + amPeak (0.6 sin(2 pi f t) + 0.4 n(t))
// with n a unit Ornstein-Uhlenbeck process of corner 8 Hz, stepped at the
// control interval. TapeMachine takes the same gain from TransportModulator,
// where the sine is the capstan's.
struct AmFlutter
{
    OuProcess noise;
    QuadratureOsc osc;
    math::Random rng { 0x94D049BB133111EBull };

    void Prepare(double fs, double rateHz, int controlInterval = TransportModulator::kControlInterval) noexcept
    {
        const double interval = static_cast<double>(controlInterval) / math::Max(1.0, fs);
        noise.Prepare(interval, 8.0);
        osc.Prepare(1.0 / interval, rateHz, 0.0);
        noise.Reset();
    }

    // One control step; the caller ramps between gains.
    double Next(double amPeak) noexcept
    {
        osc.Tick();
        return 1.0 + amPeak * (0.6 * osc.s + 0.4 * noise.Next(1.0, rng));
    }
};

// Dropouts. A dropout is a moment of extra head-to-tape spacing, so it
// follows the spacing law exp(-2 pi f d / v): HF first. Each event morphs
// the signal toward a two-pole low-pass and back,
//
//   y = x + w(t) (LP2(x) - x)
//
// with LP2 two cascaded trapezoidal one-poles at 0.0857 v / d_peak (-3 dB
// where the spacing law is -3 dB) and w a raised cosine over the event's
// length on tape divided by the speed. The two-pole form matches the
// exponential within 3 dB up to f = v / (2 pi d_peak) and is shallower
// above, which is accepted for a transient.
//
//               age (each lane on its own)        chew (both lanes)
//   rate        3 age^2 (v / 0.381) per second     1.5 chew^2 (v / 0.381) per second
//   spacing     log-uniform in [1, 1 + 14 age] um  log-uniform in [5, 5 + 45 chew] um, x 0.7 to 1 per lane
//   length      log-uniform in [0.3, 3] mm         log-uniform in [5, 60] mm
//
// All figures [estimate: a dust particle of tens of microns lifts the tape
// over about a millimetre; a crease spans centimetres and both tracks].
// Events are drawn every 32 samples; one arriving on a busy slot is dropped.
class Dropouts
{
public:
    static constexpr int kDrawInterval = 32;

    void Prepare(double fs) noexcept
    {
        fs_ = math::Max(1.0, fs);
        Reset(0);
    }

    void Reset(std::uint64_t seed) noexcept
    {
        rng_ = math::Random(detail::MixSeed(0xD1B54A32D192ED03ull, seed));
        countdown_ = 0;
        for (auto& e : events_)
            e = Event {};
        for (auto& f : filters_)
            f.Reset();
    }

    void Configure(double age, double chew, double speedMetresPerSecond) noexcept
    {
        age_ = detail::Unit(age);
        chew_ = detail::Unit(chew);
        speed_ = math::Max(1.0e-3, speedMetresPerSecond);
        const double perDraw = static_cast<double>(kDrawInterval) / fs_ * (speed_ / 0.381);
        ageChance_ = AgeEventsPerSecond(age_) * perDraw;
        chewChance_ = ChewEventsPerSecond(chew_) * perDraw;
    }

    // False while both controls are off and no event is sounding: the stage
    // is then left out, with its random draws.
    bool Active() const noexcept
    {
        return ageChance_ > 0.0 || chewChance_ > 0.0 || events_[0].left > 0 || events_[1].left > 0
            || events_[2].left > 0;
    }

    // The morph weight of each slot now (age lane 0, age lane 1, chew), for meters and tests.
    double Weight(int slot) const noexcept { return events_[slot].left > 0 ? 0.5 * (1.0 - events_[slot].osc.c) : 0.0; }

    double Activity() const noexcept
    {
        return events_[2].left > 0 ? 1.0 : ((events_[0].left > 0 || events_[1].left > 0) ? 0.65 : 0.0);
    }

    void Process(math::Double2* io, int count) noexcept
    {
        for (int i = 0; i < count; ++i)
        {
            math::Double2 x = io[i];
            if (--countdown_ <= 0)
            {
                countdown_ = kDrawInterval;
                Draw(x);
            }
            if (events_[0].left > 0 || events_[1].left > 0)
            {
                const math::Double2 low = filters_[1].Low(filters_[0].Low(x));
                x = math::MulAdd(x, math::Double2::Of(Step(events_[0]), Step(events_[1])), low - x);
            }
            if (events_[2].left > 0)
            {
                const math::Double2 low = filters_[3].Low(filters_[2].Low(x));
                x = math::MulAdd(x, math::Double2::Splat(Step(events_[2])), low - x);
            }
            io[i] = x;
        }
    }

private:
    struct Event
    {
        int left = 0;
        QuadratureOsc osc;
    };

    // The event's weight for this sample, and one sample off its length.
    static double Step(Event& e) noexcept
    {
        if (e.left <= 0)
            return 0.0;
        e.osc.Tick();
        --e.left;
        return 0.5 * (1.0 - e.osc.c);
    }

    double LogUniform(double low, double high) noexcept
    {
        return low * math::Exp(rng_.Uniform() * math::Log(high / low));
    }

    void Start(Event& e, double lengthMetres) noexcept
    {
        const int samples = math::Max(8, static_cast<int>(lengthMetres / speed_ * fs_));
        e.left = samples;
        // One turn over the event: w = (1 - cos) / 2 rises from 0 and returns to it.
        e.osc.Prepare(static_cast<double>(samples), 1.0, 0.0);
    }

    static double StepOf(double cornerHz, double fs) noexcept
    {
        const double g = math::Tan(math::kPi * math::Clamp(cornerHz, 20.0, 0.45 * fs) / fs);
        return g / (1.0 + g);
    }

    void Draw(math::Double2 x) noexcept
    {
        for (int lane = 0; lane < 2; ++lane)
        {
            if (ageChance_ > 0.0 && events_[lane].left <= 0 && rng_.Uniform() < ageChance_)
            {
                const double spacing = LogUniform(1.0e-6, (1.0 + 14.0 * age_) * 1.0e-6);
                Start(events_[lane], LogUniform(0.3e-3, 3.0e-3));
                const double step = StepOf(0.0857 * speed_ / spacing, fs_);
                for (int stage = 0; stage < 2; ++stage)
                {
                    // The low-pass starts settled on the signal, so the morph opens from nothing.
                    filters_[stage].G.v[lane] = step;
                    filters_[stage].s.v[lane] = x[lane];
                }
            }
        }
        if (chewChance_ > 0.0 && events_[2].left <= 0 && rng_.Uniform() < chewChance_)
        {
            const double spacing = LogUniform(5.0e-6, ChewMaxSpacingMetres(chew_));
            Start(events_[2], LogUniform(5.0e-3, 60.0e-3));
            for (int lane = 0; lane < 2; ++lane)
            {
                const double depth = 0.7 + 0.3 * rng_.Uniform();
                const double step = StepOf(0.0857 * speed_ / (spacing * depth), fs_);
                for (int stage = 2; stage < 4; ++stage)
                {
                    filters_[stage].G.v[lane] = step;
                    filters_[stage].s.v[lane] = x[lane];
                }
            }
        }
    }

    double fs_ = 48000.0;
    double speed_ = 0.381;
    double age_ = 0.0, chew_ = 0.0;
    double ageChance_ = 0.0, chewChance_ = 0.0;
    int countdown_ = 0;
    math::Random rng_ { 0 };
    Event events_[3];                // age lane 0, age lane 1, chew
    filters::OnePolePair filters_[4]; // age stage 1 and 2, chew stage 1 and 2
};

// The brake: stopping and starting the reels.
//
//   Running   not executed: no write, no read, no latency
//   Stopping  the input is written to the brake's ring and read back at rate
//             r = 1 - t / stopSeconds (constant deceleration); the lag grows
//             by 1 - r a sample and the pitch follows r
//   Stopped   r = 0, the output is exactly 0, nothing is written
//   Starting  the ring restarts; r = t / startSeconds
//   Resync    equal-power crossfade over 30 ms from the lagging read to the
//             live input, then Running
//
// The resync at the end of a start is a splice: a live insert cannot play
// audio it has not yet received, so the catch-up cannot be continuous.
//
// The output gain on a ramp is Min(1, r / 0.08) [estimate: the repro
// equaliser integrates the head's voltage, so level holds until the tape is
// nearly still]. Reversing mid-ramp carries on from the current r and lag.
// The ring is 131072 floats a lane, read with a 4-point Hermite (r <= 1 only
// shifts content down, so nothing aliases); a ramp is capped at twice the
// ring's length in time, and a lag that repeated reversals push to the end
// of the ring is held there.
class TapeBrake
{
public:
    static constexpr int kCapacity = 131072;

    enum class State { Running, Stopping, Stopped, Starting, Resync };

    void Prepare(double fs) noexcept
    {
        fs_ = math::Max(1.0, fs);
        resyncSamples_ = math::Max(8, static_cast<int>(0.030 * fs_));
        Reset();
    }

    // O(1): back to Running.
    void Reset() noexcept
    {
        state_ = State::Running;
        rate_ = 1.0;
        lag_ = 0.0;
        ring_[0].Reset();
        ring_[1].Reset();
        resyncLeft_ = 0;
    }

    // O(1): at rest, as if a stop had run its course.
    void Halt() noexcept
    {
        Reset();
        state_ = State::Stopped;
        rate_ = 0.0;
    }

    void SetTimes(double stopSeconds, double startSeconds) noexcept
    {
        const double cap = 2.0 * static_cast<double>(kCapacity - 64) / fs_;
        stopStep_ = 1.0 / (math::Clamp(stopSeconds, 0.01, cap) * fs_);
        startStep_ = 1.0 / (math::Clamp(startSeconds, 0.01, cap) * fs_);
    }

    void SetRunning(bool run) noexcept
    {
        if (run)
        {
            if (state_ == State::Stopped)
            {
                ring_[0].Reset();
                ring_[1].Reset();
                lag_ = 0.0;
                rate_ = 0.0;
                state_ = State::Starting;
            }
            else if (state_ == State::Stopping)
            {
                state_ = State::Starting;
            }
        }
        else
        {
            if (state_ == State::Running)
            {
                ring_[0].Reset();
                ring_[1].Reset();
                lag_ = 0.0;
                rate_ = 1.0;
                state_ = State::Stopping;
            }
            else if (state_ == State::Starting || state_ == State::Resync)
            {
                state_ = State::Stopping;
            }
        }
    }

    State Mode() const noexcept { return state_; }
    bool Engaged() const noexcept { return state_ != State::Running; }

    // 1 running, 0 stopped, the ramp between.
    double Speed() const noexcept { return rate_; }

    void Process(math::Double2* io, int count) noexcept
    {
        for (int i = 0; i < count; ++i)
        {
            switch (state_)
            {
                case State::Running:
                    return;
                case State::Stopped:
                    io[i] = math::Double2::Splat(0.0);
                    break;
                case State::Stopping:
                    rate_ -= stopStep_;
                    if (rate_ <= 0.0)
                    {
                        rate_ = 0.0;
                        state_ = State::Stopped;
                        io[i] = math::Double2::Splat(0.0);
                        break;
                    }
                    io[i] = Glide(io[i]);
                    break;
                case State::Starting:
                    rate_ += startStep_;
                    if (rate_ >= 1.0)
                    {
                        rate_ = 1.0;
                        state_ = State::Resync;
                        resyncLeft_ = resyncSamples_;
                        fade_.Prepare(4.0 * static_cast<double>(resyncSamples_), 1.0, 0.0);
                    }
                    io[i] = Glide(io[i]);
                    break;
                case State::Resync:
                {
                    const math::Double2 live = io[i];
                    const math::Double2 lagging = Glide(live);
                    fade_.Tick();
                    io[i] = lagging * fade_.c + live * fade_.s;
                    if (--resyncLeft_ <= 0)
                    {
                        io[i] = live;
                        state_ = State::Running;
                    }
                    break;
                }
            }
        }
    }

private:
    // Write the live frame, let the lag grow by 1 - rate, read behind it.
    math::Double2 Glide(math::Double2 x) noexcept
    {
        ring_[0].Write(detail::NarrowToFloat(x[0]));
        ring_[1].Write(detail::NarrowToFloat(x[1]));
        lag_ = math::Min(lag_ + (1.0 - rate_), static_cast<double>(kCapacity - 8));
        const int whole = static_cast<int>(lag_);
        const double t = lag_ - static_cast<double>(whole);
        const int newer = whole > 0 ? whole - 1 : 0;
        const math::Double2 ym1 = Frame(newer), y0 = Frame(whole), y1 = Frame(whole + 1), y2 = Frame(whole + 2);
        const double gain = math::Min(1.0, rate_ * (1.0 / 0.08));
        return filters::InterpolateHermite3(ym1, y0, y1, y2, math::Double2::Splat(t)) * gain;
    }

    math::Double2 Frame(int ago) const noexcept
    {
        return math::Double2::Of(static_cast<double>(ring_[0].Tap(ago)), static_cast<double>(ring_[1].Tap(ago)));
    }

    double fs_ = 48000.0;
    State state_ = State::Running;
    double rate_ = 1.0;
    double lag_ = 0.0;
    double stopStep_ = 1.0 / (0.6 * 48000.0);
    double startStep_ = 1.0 / (0.35 * 48000.0);
    int resyncSamples_ = 1440;
    int resyncLeft_ = 0;
    QuadratureOsc fade_;
    detail::LazyRing<float, kCapacity> ring_[2];
};

// 0.27.1's dual-oscillator + filtered random drift wow/flutter (4-pt Hermite)
// and AM contact flutter, one channel. Kept for its callers; TapeMachine uses
// TransportModulator and TransportDelay.
class WowFlutterAndAm
{
public:
    static constexpr std::size_t kMaxDelaySamples = 8192;
    static constexpr std::size_t kMask = kMaxDelaySamples - 1;

    void Prepare(double fs, double phaseOffsetRad = 0.0, std::uint64_t seedVal = 0xA5A55A5A12345678ull) noexcept
    {
        sampleRate = fs;
        buffer.fill(0.0);
        writeIdx = 0;
        // [estimate] Non-harmonic reel wow (0.55 Hz), pinch-roller flutter (3.80 Hz), and contact AM (6.20 Hz)
        wowOsc.Prepare(fs, 0.55, phaseOffsetRad);
        flutterOsc.Prepare(fs, 3.80, phaseOffsetRad * 1.7);
        amOsc.Prepare(fs, 6.20, phaseOffsetRad * 0.9);
        driftState = 0.0;
        driftCoeff = math::Exp(-math::kTwoPi * 1.4 / fs);
        rng = math::Random(seedVal);
        // Reserve >2 ms headroom so negative wow excursion never hits zero delay.
        baseDelaySamples = math::Ceil(0.002 * fs) + 4.0;
    }

    void Reset() noexcept
    {
        buffer.fill(0.0);
        writeIdx = 0;
        driftState = 0.0;
    }

    int LatencySamples() const noexcept
    {
        return static_cast<int>(baseDelaySamples);
    }

    inline double ReadHermite(double delaySamples) const noexcept
    {
        const double d = math::Clamp(delaySamples, 1.0, static_cast<double>(kMaxDelaySamples - 4));
        const double readPos = static_cast<double>(writeIdx) - d;
        const double idxFloor = math::Floor(readPos);
        const double frac = readPos - idxFloor;
        const int i0 = static_cast<int>(idxFloor);

        const double ym1 = buffer[static_cast<std::size_t>(i0 - 1) & kMask];
        const double y0  = buffer[static_cast<std::size_t>(i0)     & kMask];
        const double y1  = buffer[static_cast<std::size_t>(i0 + 1) & kMask];
        const double y2  = buffer[static_cast<std::size_t>(i0 + 2) & kMask];

        const double c0 = y0;
        const double c1 = 0.5 * (y1 - ym1);
        const double c2 = ym1 - 2.5 * y0 + 2.0 * y1 - 0.5 * y2;
        const double c3 = 0.5 * (y2 - ym1) + 1.5 * (y0 - y1);
        return ((c3 * frac + c2) * frac + c1) * frac + c0;
    }

    inline double Process(double x, double wowDepth, double amDepth) noexcept
    {
        amOsc.Tick();
        const double amGain = 1.0 + (amDepth * 0.015) * amOsc.s;
        buffer[writeIdx & kMask] = x * amGain;

        wowOsc.Tick();
        flutterOsc.Tick();
        driftState = detail::FlushDenormal(driftState * driftCoeff + (1.0 - driftCoeff) * rng.Bipolar());

        const double modMs = wowDepth * (0.45 * wowOsc.s + 0.14 * flutterOsc.s + 0.35 * driftState);
        const double delaySamps = baseDelaySamples + (modMs * 0.001 * sampleRate);
        const double out = ReadHermite(delaySamps);
        ++writeIdx;
        return out;
    }

private:
    std::array<double, kMaxDelaySamples> buffer{};
    std::size_t writeIdx = 0;
    double sampleRate = 48000.0;
    double baseDelaySamples = 100.0;
    QuadratureOsc wowOsc;
    QuadratureOsc flutterOsc;
    QuadratureOsc amOsc;
    math::Random rng{0};
    double driftState = 0.0;
    double driftCoeff = 0.99;
};

} // namespace protocodus::dsp::tape
