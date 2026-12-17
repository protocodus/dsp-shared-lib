#pragma once

// The amp's room: a furnished living room with the cab on its floor. Three
// things reach a microphone in it: the cone, its first reflection off each
// of the six surfaces, and the diffuse field the later reflections build.
// This header gives the room, the image sources that stand for the first
// reflections (a caller aims a speakers::ConePath at each, at Reflection of
// the pressure), and the diffuse field.
//
// The room. 5 by 4 m and 2.5 m high, 50 m^3 inside 85 m^2 of surface: a
// typical living room (estimate). It rings for 0.5 s, the time ISO 16283-1
// takes for a dwelling's furnished rooms and the mean of British living
// rooms since Perkin et al. measured them (reported: M. Burgess, "The
// effects of current reverberation times in British living rooms", Proc.
// IoA). By Sabine's formula that is A = 24 ln 10 V / (c T) = 16.1 m^2 of
// absorption, a mean coefficient of 0.19, taken as the same on every
// surface (estimate), so each reflects sqrt(1 - 0.19) = 0.90 of the
// pressure. The air takes the treble beside it: 0.105 dB/m at 8 kHz (spec:
// ISO 9613-1, 20 C and 50 % humidity) adds 4 m V = 4.85 m^2 there and
// shortens the time to 0.384 s.
//
// The diffuse field. A source of power W holds p^2 = 4 rho c W / R in the
// room, R = S a / (1 - a) its room constant (Sabine's steady state), and
// the first reflections carry a of it, so the later ones (1 - a). Given the
// pressure p_w an omni of the same power gives 1 m away
// (speakers::ConePower), p_w^2 = rho c W / (4 pi m^2), they hold
// p^2 = (1 - a) 16 pi p_w^2 / R: 1.43 p_w here.
//
// They are a feedback delay network: eight lines spread about the room's
// mean free path 4 V / S (2.35 m, 6.9 ms), from 0.77 to 1.73 of it, each
// rounded up to a prime number of samples so no two share a factor
// (estimate), mixed by an orthogonal Hadamard matrix, which loses nothing.
// Each line loses what the reverberation asks of its length through a
// one-pole low-pass holding the bass's time and 8 kHz's. Prepare sets its
// level from its own impulse response with the bass's losses alone, so
// the bass meets Sabine's level and the treble falls with its shorter time.
//
// Two outputs read different rows of the matrix, so they are uncorrelated.
// Two microphones d apart hear one diffuse field where its coherence
// sin(kd) / (kd) is high and two above (reported: Cook et al., JASA 27,
// 1955): the second takes the first's field below the frequency where the
// coherence falls to a half, kd = 1.8955, and its own above, through a
// complementary one-pole pair, which keeps the power.

#include "ProtocodusDSP/Filters/OnePole.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"
#include "ProtocodusDSP/Reverbs/ParaunitaryScatter.h"
#include "ProtocodusDSP/Speakers/Loudspeaker.h"

namespace protocodus::dsp::reverbs {

struct Point
{
    double x, y, z; // m
};

struct Room
{
    double length, width, height; // m
    double reverberation;          // s, in the bass

    constexpr double Volume() const noexcept { return length * width * height; }
    constexpr double Surface() const noexcept { return 2.0 * (length * width + length * height + width * height); }
    // Sabine's absorption, m^2: 24 ln 10 V / (c T).
    constexpr double Absorption() const noexcept
    {
        return 24.0 * 2.302585092994046 * Volume() / (speakers::kSoundSpeed * reverberation);
    }
    constexpr double MeanAbsorption() const noexcept { return Absorption() / Surface(); }
    constexpr double Constant() const noexcept { return Absorption() / (1.0 - MeanAbsorption()); }
    constexpr double MeanFreePath() const noexcept { return 4.0 * Volume() / Surface(); }
};

constexpr Room kLivingRoom {5.0, 4.0, 2.5, 0.5};

// The air's energy loss at 8 kHz, per metre: 0.105 dB/m (ISO 9613-1).
constexpr double kAirLossAt8k = 0.1053 / 4.3429448190325182;

// Of the pressure, at each surface.
inline double Reflection(const Room& room) noexcept { return math::Sqrt(1.0 - room.MeanAbsorption()); }

// The image of a point in surface 0 to 5: the walls at x = 0 and x =
// length, y = 0 and y = width, the floor and the ceiling.
constexpr Point Image(const Room& room, Point p, int surface) noexcept
{
    switch (surface)
    {
        case 0: p.x = -p.x; break;
        case 1: p.x = 2.0 * room.length - p.x; break;
        case 2: p.y = -p.y; break;
        case 3: p.y = 2.0 * room.width - p.y; break;
        case 4: p.z = -p.z; break;
        default: p.z = 2.0 * room.height - p.z; break;
    }
    return p;
}

// A direction seen in surface 0 to 5.
constexpr Point Turn(Point d, int surface) noexcept
{
    if (surface < 2)
        d.x = -d.x;
    else if (surface < 4)
        d.y = -d.y;
    else
        d.z = -d.z;
    return d;
}

class DiffuseField
{
public:
    static constexpr int kLines = 8;
    // The longest line, 1.73 mean free paths, is 2287 samples at 192 kHz.
    static constexpr int kLength = 4096;

    // Default-on paraunitary feedback scatter (compensated by MeanDelay() for exact T30; applies on Prepare()).
    void SetUseParaunitaryScatter(bool enabled) noexcept { useParaunitaryScatter_ = enabled; }
    bool UseParaunitaryScatter() const noexcept { return useParaunitaryScatter_; }

    // Not real time: it runs the network for twice the reverberation time.
    void Prepare(const Room& room, double sampleRate) noexcept
    {
        rate = sampleRate;
        // [estimate] Scale scatter delays by 0.35 relative to 30-50 ms rooms to match
        // the 5x4x2.5 m living room's ~8.8 ms mean line length (~8% mean delay, fits <= 4096 at 384 kHz).
        constexpr double kSmallRoomScatterScale = 0.35;
        const double safeRate = (math::IsFinite(sampleRate) && sampleRate > 0.0)
            ? math::Clamp(sampleRate, 8000.0, 384000.0)
            : 48000.0;
        std::array<int, 3 * kLines> rawDelays {};
        ParaunitaryScatter<kLines, 3>::ColorlessDelays(safeRate, 3, rawDelays.data());
        for (int& d : rawDelays)
            d = (d > 0) ? math::Max(1, math::RoundToInt(static_cast<double>(d) * kSmallRoomScatterScale)) : 0;
        paraunitaryScatterPrepared_ = paraunitaryScatter_.Prepare(
            scatterStorage_.data(), scatterStorage_.size(), rawDelays.data(), nullptr, 3);
        activeParaunitaryScatter_ = useParaunitaryScatter_ && paraunitaryScatterPrepared_;
        const double scatterMean = activeParaunitaryScatter_
            ? paraunitaryScatter_.MeanDelay()
            : 0.0;
        constexpr double kSpread[kLines] = {0.77, 0.89, 1.0, 1.12, 1.26, 1.4, 1.56, 1.73};
        constexpr double kLog2_10 = 3.32192809488736234787;
        const double meanFree = room.MeanFreePath() / speakers::kSoundSpeed * sampleRate;
        const double treble = 24.0 * 2.302585092994046 * room.Volume() /
                              (speakers::kSoundSpeed * (room.Absorption() + 4.0 * kAirLossAt8k * room.Volume()));
        // Clamp the 8 kHz reference below Nyquist so low sample rates (e.g. 8 kHz fuzz)
        // never hit cos(2*pi) == 1 with negative discriminant in Sqrt.
        const double freqRef = math::Min(8000.0, 0.45 * sampleRate);
        const double w = math::kTwoPi * freqRef / sampleRate;
        double lowArr[kLines], poleArr[kLines], gainArr[kLines];
        for (int i = 0; i < kLines; ++i)
        {
            const double rawLen = kSpread[i] * meanFree + 0.5;
            const int clampedLen = math::IsFinite(rawLen)
                ? static_cast<int>(math::Clamp(rawLen, 2.0, static_cast<double>(kLength - 1)))
                : 2;
            length[i] = math::Min(NextPrime(clampedLen), kLength - 1);
            const double effLen = static_cast<double>(length[i]) + scatterMean;
            const double low = math::Exp2((-3.0 * effLen / (room.reverberation * sampleRate)) * kLog2_10);
            const double r = math::Exp2((-3.0 * effLen / (treble * sampleRate)) * kLog2_10) / low;
            // |k (1 - p) / (1 - p e^-jw)| = r k at freqRef.
            poleArr[i] = filters::DesignZeroFreeMatchedPole(r, w);
            gainArr[i] = low * (1.0 - poleArr[i]);
            lowArr[i] = low;
        }
        // Pack (m, m + 4) pairs so the 8-point Hadamard runs in 4 Double2s.
        for (int m = 0; m < 4; ++m)
        {
            pole[m] = math::Double2::Of(poleArr[m], poleArr[m + 4]);
            gain[m] = math::Double2::Of(gainArr[m], gainArr[m + 4]);
            bass[m] = math::Double2::Of(lowArr[m], lowArr[m + 4]);
        }
        inputGain = 1.0;
        const double target = math::Sqrt((1.0 - room.MeanAbsorption()) * 16.0 * math::kPi / room.Constant());
        inputGain = target / math::Sqrt(BassEnergy(2.0 * room.reverberation));
        SetSeparation(0.0);
        Clear();
    }

    // How far apart the two microphones stand, m.
    void SetSeparation(double metres) noexcept
    {
        previous = current;
        if (!math::IsFinite(metres))
            metres = 0.0;
        const double hertz = metres > 0.0 ? 1.8955 * speakers::kSoundSpeed / (math::kTwoPi * metres) : rate;
        current.shared = hertz >= 0.45 * rate;
        if (current.shared)
        {
            // The coupling filter is dormant for coincident microphones.
            // Keep its outgoing history in previous only.
            current.in = current.out = 0.0;
            return;
        }
        const double k = math::Tan(math::kPi * hertz / rate);
        current.gain = k / (1.0 + k);
        current.pole = (1.0 - k) / (1.0 + k);
    }

    // Strictly O(1) reset using valid-horizon tracking.
    void Clear() noexcept
    {
        const math::Double2 zero = math::Double2::Splat(0.0);
        for (int m = 0; m < 4; ++m)
            state[m] = zero;
        head = 0;
        samplesWritten = 0;
        current.in = current.out = 0.0;
        previous = current;
        paraunitaryScatter_.Reset();
    }

    // `input`: the pressure an omni of the source's power gives 1 m away,
    // from when the later reflections start.
    void Process(double input, double& first, double& second) noexcept
    {
        ProcessWithSeparation(input, first, second, 1.0);
    }

    // When moving the microphones, ramp separationWeight from zero to
    // one after SetSeparation before requesting another new separation.
    void ProcessWithSeparation(double input, double& first, double& second, double separationWeight) noexcept
    {
        if (!math::IsFinite(input))
            input = 0.0;
        if (!math::IsFinite(separationWeight))
            separationWeight = 1.0;
        head = (head + 1) & (kLength - 1);
        for (int m = 0; m < 4; ++m)
        {
            const double x0 = (length[m] <= samplesWritten)
                ? lines[(head - length[m]) & (kLength - 1)][m][0]
                : 0.0;
            const double x1 = (length[m + 4] <= samplesWritten)
                ? lines[(head - length[m + 4]) & (kLength - 1)][m][1]
                : 0.0;
            state[m] = math::FlushTiny(math::MulAdd(gain[m] * math::Double2::Of(x0, x1), pole[m], state[m]), 1.0e-100);
        }
        Mix(state, input * inputGain, first, second);
        if (samplesWritten < kLength)
            ++samplesWritten;
        const double next = current.Apply(first, second);
        second = separationWeight >= 1.0 ? next
            : (1.0 - separationWeight) * previous.Apply(first, second) + separationWeight * next;
    }

private:
    struct Coupling
    {
        bool shared = true;
        double gain = 0.0, pole = 0.0, in = 0.0, out = 0.0;

        double Apply(double first, double second) noexcept
        {
            if (shared)
                return first;
            // Keep the first field below the corner and the second above.
            const double d = first - second;
            const double next = gain * (d + in) + pole * out;
            out = math::IsFinite(next) ? math::FlushTiny(next, 1.0e-100) : 0.0;
            in = math::IsFinite(d) ? d : 0.0;
            return second + out;
        }
    };

    static int NextPrime(int n) noexcept
    {
        for (n = math::Max(n, 2);; ++n)
        {
            bool prime = true;
            for (int d = 2; d * d <= n && prime; ++d)
                prime = n % d != 0;
            if (prime)
                return n;
        }
    }

    // Mixes the lines' outputs back into them with the input, and reads the
    // two outputs: rows 1 and 2 of the 8 by 8 Hadamard matrix, the input
    // along row 7.
    void Mix(const math::Double2 (&p)[4], double input, double& first, double& second) noexcept
    {
        constexpr double kScale = 0.35355339059327376; // 1 / sqrt(8)
        if (activeParaunitaryScatter_)
        {
            float work[kLines] {};
            for (int m = 0; m < 4; ++m)
            {
                work[m] = static_cast<float>(p[m][0]);
                work[m + 4] = static_cast<float>(p[m][1]);
            }
            paraunitaryScatter_.Process(work, work);
            first = static_cast<double>(work[2]);
            second = static_cast<double>(work[4]);
            constexpr double kSign[kLines] = { 1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0 };
            for (int m = 0; m < 4; ++m)
            {
                lines[head][m] = math::Double2::Of(
                    static_cast<double>(work[m]) + kSign[m] * kScale * input,
                    static_cast<double>(work[m + 4]) + kSign[m + 4] * kScale * input);
            }
            return;
        }
        math::Double2 p0 = p[0], p1 = p[1], p2 = p[2], p3 = p[3];
        math::Hadamard8Unscaled(p0, p1, p2, p3);
        first = p1[0] * kScale;
        second = p2[0] * kScale;
        const math::Double2 s = math::Double2::Splat(kScale);
        const math::Double2 in = math::Double2::Splat(input);
        // kInput = {1, -1, -1, 1, -1, 1, 1, -1} -> pairs (0,4)=(1,-1), (1,5)=(-1,1), (2,6)=(-1,1), (3,7)=(1,-1)
        const math::Double2 posNeg = math::Double2::Of(1.0, -1.0);
        const math::Double2 negPos = math::Double2::Of(-1.0, 1.0);
        lines[head][0] = s * math::MulAdd(p0, posNeg, in);
        lines[head][1] = s * math::MulAdd(p1, negPos, in);
        lines[head][2] = s * math::MulAdd(p2, negPos, in);
        lines[head][3] = s * math::MulAdd(p3, posNeg, in);
    }

    // The energy of the network's impulse response with each line losing
    // only its bass's share: its power gain in the bass.
    double BassEnergy(double seconds) noexcept
    {
        Clear();
        double energy = 0.0;
        const int samples = static_cast<int>(seconds * rate);
        for (int n = 0; n < samples; ++n)
        {
            head = (head + 1) & (kLength - 1);
            math::Double2 v[4];
            for (int m = 0; m < 4; ++m)
            {
                const double x0 = (length[m] <= samplesWritten)
                    ? lines[(head - length[m]) & (kLength - 1)][m][0]
                    : 0.0;
                const double x1 = (length[m + 4] <= samplesWritten)
                    ? lines[(head - length[m + 4]) & (kLength - 1)][m][1]
                    : 0.0;
                v[m] = bass[m] * math::Double2::Of(x0, x1);
            }
            double first = 0.0, second = 0.0;
            Mix(v, n == 0 ? 1.0 : 0.0, first, second);
            if (samplesWritten < kLength)
                ++samplesWritten;
            energy += 0.5 * (first * first + second * second);
        }
        return energy;
    }

    double rate = 48000.0;
    int length[kLines] {};
    math::Double2 gain[4] {}, pole[4] {}, bass[4] {}, state[4] {};
    math::Double2 lines[kLength][4] {};
    int head = 0;
    int samplesWritten = 0;
    double inputGain = 1.0;
    Coupling current, previous;
    bool useParaunitaryScatter_ = true;
    bool paraunitaryScatterPrepared_ = false;
    bool activeParaunitaryScatter_ = false;
    ParaunitaryScatter<kLines, 3> paraunitaryScatter_ {};
    std::array<float, 4096> scatterStorage_ {};
};

} // namespace protocodus::dsp::reverbs
