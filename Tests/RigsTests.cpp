// ProtocodusDSP.Rigs: the amp rig's microphones against their contract (one
// off, the other on both sides; the direct sound's level kept as a
// microphone moves, against the piston's closed form without the makeup),
// the room's share taken away leaving the direct sound and no later field,
// a cabinet switched while playing against the same cabinet played from
// rest, and the oversampled amp's aliasing against a sine's harmonics.

#include "Check.h"

#include "ProtocodusDSP/Rigs/AmpRig.h"

#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <memory>
#include <vector>

using namespace protocodus::dsp;
using rigs::AmpRig;
using rigs::MicPlacement;

namespace {

constexpr double kAmpRate = 96000.0, kRoomRate = 48000.0;
constexpr double kPi = 3.14159265358979323846;

std::unique_ptr<AmpRig> MakeRig()
{
    auto rig = std::make_unique<AmpRig>();
    rig->Prepare(kAmpRate, kRoomRate);
    return rig;
}

// A cone moving at 1 cm/s, `hertz`, straight into the room.
double Velocity(int n, double hertz) { return 0.01 * std::sin(2.0 * kPi * hertz * n / kRoomRate); }

// With one microphone off, both sides carry the other one's signal, sample
// for sample; with both off, nothing.
void OneMicrophoneFeedsBothSides()
{
    auto rig = MakeRig();
    MicPlacement off;
    off.on = false;
    rig->SetMicrophone(1, off);
    double worst = 0.0, level = 0.0;
    for (int n = 0; n < static_cast<int>(0.5 * kRoomRate); ++n)
    {
        double left, right;
        rig->Process(Velocity(n, 220.0), left, right);
        if (n > static_cast<int>(0.05 * kRoomRate)) // past the microphone's fade
        {
            worst = std::fmax(worst, std::fabs(left - right));
            level = std::fmax(level, std::fabs(left));
        }
    }
    rig->SetMicrophone(0, off);
    double silent = 0.0;
    for (int n = 0; n < static_cast<int>(0.2 * kRoomRate); ++n)
    {
        double left, right;
        rig->Process(Velocity(n, 220.0), left, right);
        if (n > static_cast<int>(0.05 * kRoomRate))
            silent = std::fmax(silent, std::fmax(std::fabs(left), std::fabs(right)));
    }
    std::printf("One microphone off: sides differ by %g Pa at a %.2f Pa peak; both off: %g Pa\n", worst, level, silent);
    CHECK(level > 0.01);
    CHECK(worst == 0.0);
    CHECK(silent == 0.0);
}

// The level of a steady tone at one microphone, Pa RMS.
double ToneLevel(const MicPlacement& placement, double hertz)
{
    auto rig = MakeRig();
    MicPlacement off;
    off.on = false;
    rig->SetMicrophone(0, placement);
    rig->SetMicrophone(1, off);
    const int settle = static_cast<int>(0.6 * kRoomRate), measured = static_cast<int>(kRoomRate);
    double sum = 0.0;
    for (int n = 0; n < settle + measured; ++n)
    {
        double left, right;
        rig->Process(Velocity(n, hertz), left, right);
        if (n >= settle)
            sum += left * left;
    }
    return std::sqrt(sum / measured);
}

// An omni on the cone's axis at 3 and at 10 cm from the grille: a piston's
// pressure there differs by 20 log of (sqrt(r1^2 + a^2) + r1) / (sqrt(r2^2 +
// a^2) + r2) at low frequencies (3.8 dB for a 12-inch cone), and the
// engineer's gain takes that back out; what is left is the room's share,
// some 25 dB under the direct sound this close.
void MovingAMicrophoneKeepsItsLevel()
{
    MicPlacement near, far;
    near.type = far.type = 0; // DPA 4006A, an omni: no proximity effect
    near.distance = 0.03;
    far.distance = 0.10;
    const double hertz = 250.0;
    const double a = ToneLevel(near, hertz), b = ToneLevel(far, hertz);
    const double radius = std::sqrt(speakers::kCelestionAType.sd / kPi);
    const double r1 = 0.03 + 0.03, r2 = 0.10 + 0.03; // the grille 3 cm in front of the dust cap
    const double piston = 20.0 * std::log10((std::sqrt(r2 * r2 + radius * radius) + r2) /
                                            (std::sqrt(r1 * r1 + radius * radius) + r1));
    const double kept = 20.0 * std::log10(a / b);
    std::printf("Omni at 3 and 10 cm, %g Hz: %.2f dB apart (the piston alone %.2f dB)\n", hertz, kept, piston);
    CHECK(std::fabs(kept) < 1.0);
    CHECK(std::fabs(piston) > 3.0);
}

// A 2 ms burst of the cone's motion heard by the left microphone at 30 cm,
// with the room at its full share and with none: the same for its first
// millisecond, before the floor's reflection arrives (1.9 ms on), and with
// none, nothing left 30 ms on but the microphone's own ringing, where the
// room's later field is still sounding.
double RoomTail(double share, std::vector<double>& early)
{
    auto rig = MakeRig();
    MicPlacement mic;
    mic.distance = 0.3;
    rig->SetMicrophone(0, mic);
    rig->SetRoom(share);
    for (int n = 0; n < static_cast<int>(0.05 * kRoomRate); ++n) // past the room's fade
    {
        double left, right;
        rig->Process(0.0, left, right);
    }
    const int burst = static_cast<int>(0.002 * kRoomRate), direct = static_cast<int>(0.001 * kRoomRate),
              from = static_cast<int>(0.03 * kRoomRate);
    double tail = 0.0;
    early.clear();
    for (int n = 0; n < static_cast<int>(0.3 * kRoomRate); ++n)
    {
        double left, right;
        rig->Process(n < burst ? Velocity(n, 1000.0) : 0.0, left, right);
        if (n < direct)
            early.push_back(left);
        if (n >= from)
            tail += left * left;
    }
    return tail;
}

void RoomScalesItsShare()
{
    std::vector<double> full, none;
    const double withRoom = RoomTail(1.0, full), without = RoomTail(0.0, none);
    std::printf("Room: tail from 30 ms %.3g of its full share's with none\n", without / withRoom);
    CHECK(withRoom > 0.0);
    CHECK(without < 1e-6 * withRoom);
    CHECK(full == none);
}

// A phrase through the amp from `from`, switched to `to` at `switchAt`
// seconds (or never): the left side's peak before the switch, and from the
// swap on, once the old cabinet's 10 ms fade-out is over.
void PlayPeaks(rigs::Cabinet from, rigs::Cabinet to, double switchAt, double& before, double& after, bool& finite)
{
    auto rig = MakeRig();
    rig->SetCabinet(from);
    rigs::AmpControls controls;
    controls.channel = 1;
    rig->SetAmp(rigs::Amp::HotRod, controls);
    before = after = 0.0;
    finite = true;
    const int switchSample = static_cast<int>(switchAt * kRoomRate);
    const int swapSample = switchSample + static_cast<int>(0.01 * kRoomRate);
    for (int n = 0; n < static_cast<int>(1.2 * kRoomRate); ++n)
    {
        if (n == switchSample)
            rig->SetCabinet(to);
        double v = 0.0;
        for (int k = 0; k < 2; ++k)
        {
            const double t = (2 * n + k) / kAmpRate;
            v += 0.5 * rig->ProcessAmp(0.3 * std::sin(2.0 * kPi * 110.0 * t));
        }
        double l, r;
        rig->Process(v, l, r);
        finite = finite && std::isfinite(l) && std::isfinite(r);
        if (n < switchSample)
            before = std::fmax(before, std::fabs(l));
        else if (n >= swapSample)
            after = std::fmax(after, std::fabs(l));
    }
}

// A cabinet switched while the amp plays fades out, swaps and fades back
// in: nothing louder than that cabinet playing the same notes from rest.
void SwitchingCabinetsIsQuiet()
{
    double combo = 0.0, switched = 0.0, rest = 0.0, unused = 0.0;
    bool finiteSwitch = true, finiteRest = true;
    PlayPeaks(rigs::Cabinet::OpenCombo, rigs::Cabinet::Modern412, 0.5, combo, switched, finiteSwitch);
    PlayPeaks(rigs::Cabinet::Modern412, rigs::Cabinet::Modern412, 2.0, rest, unused, finiteRest);
    std::printf("Combo (peak %.2f Pa) to 4x12 while playing: %.2f Pa from the swap on, the 4x12 from rest %.2f Pa\n",
                combo, switched, rest);
    CHECK(finiteSwitch && finiteRest);
    CHECK(switched < 1.12 * rest); // within 1 dB
}

// In place, n a power of two: the discrete Fourier transform.
void Transform(std::vector<std::complex<double>>& x)
{
    const size_t n = x.size();
    for (size_t i = 1, j = 0; i < n; ++i)
    {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1)
            j ^= bit;
        j ^= bit;
        if (i < j)
            std::swap(x[i], x[j]);
    }
    for (size_t length = 2; length <= n; length <<= 1)
    {
        const std::complex<double> turn = std::polar(1.0, -2.0 * kPi / length);
        for (size_t i = 0; i < n; i += length)
        {
            std::complex<double> w = 1.0;
            for (size_t k = 0; k < length / 2; ++k, w *= turn)
            {
                const std::complex<double> a = x[i + k], b = x[i + k + length / 2] * w;
                x[i + k] = a + b;
                x[i + k + length / 2] = a - b;
            }
        }
    }
}

// A 1234.5 Hz sine through the drive channel at 96 kHz: everything the
// cone does that is not a harmonic of it was folded back from above half the
// rate. Measured 29 dB under the whole; it must stay 25 under.
void OversampledAmpFoldsLittle()
{
    auto rig = MakeRig();
    rigs::AmpControls controls;
    controls.channel = 2;
    controls.master = 0.8;
    rig->SetAmp(rigs::Amp::HotRod, controls);
    const double hertz = 1234.5;
    const int settle = static_cast<int>(0.3 * kAmpRate), length = 1 << 16;
    std::vector<double> out;
    for (int n = 0; n < settle + length; ++n)
    {
        const double v = rig->ProcessAmp(0.5 * std::sin(2.0 * kPi * hertz * n / kAmpRate));
        if (n >= settle)
            out.push_back(v);
    }
    // The power within 8 Hz of a harmonic against all of it from 20 Hz to
    // 20 kHz, Hann-windowed.
    std::vector<std::complex<double>> spectrum(length);
    for (int n = 0; n < length; ++n)
        spectrum[n] = (0.5 - 0.5 * std::cos(2.0 * kPi * n / length)) * out[n];
    Transform(spectrum);
    double whole = 0.0, harmonic = 0.0;
    const double binHz = kAmpRate / length;
    for (int bin = 1; bin < length / 2; ++bin)
    {
        const double f = bin * binHz;
        if (f < 20.0 || f > 20000.0)
            continue;
        const double power = std::norm(spectrum[bin]);
        whole += power;
        if (std::fabs(f - std::round(f / hertz) * hertz) < 8.0)
            harmonic += power;
    }
    const double folded = 10.0 * std::log10((whole - harmonic) / whole);
    std::printf("Drive channel at 96 kHz, 1234.5 Hz: inharmonic %.1f dB under the whole\n", -folded);
    CHECK(folded < -25.0);
}

// Development-machine figure, never a pass or fail: room + 2 mics cost.
void RigRoomCost()
{
    for (auto cab : {rigs::Cabinet::OpenCombo, rigs::Cabinet::Modern412})
    {
        auto rig = MakeRig();
        rig->SetCabinet(cab);
        // Settle past cabinet swap.
        for (int n = 0; n < static_cast<int>(0.1 * kRoomRate); ++n)
        {
            double l, r;
            rig->Process(0.0, l, r);
        }
        const int n = static_cast<int>(kRoomRate);
        double sink = 0.0;
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < n; ++i)
        {
            double l = 0.0, r = 0.0;
            rig->Process(0.01 * std::sin(2.0 * kPi * 220.0 * i / kRoomRate), l, r);
            sink += l + r;
        }
        const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count() / n;
        std::printf("AmpRig::Process (%s) costs %.0f ns a room sample here (%g)\n",
                    cab == rigs::Cabinet::OpenCombo ? "1x12" : "4x12", ns, sink * 0.0);
    }
}

} // namespace

int main()
{
    OneMicrophoneFeedsBothSides();
    MovingAMicrophoneKeepsItsLevel();
    RoomScalesItsShare();
    SwitchingCabinetsIsQuiet();
    OversampledAmpFoldsLittle();
    RigRoomCost();
    return protocodus::dsp::testing::Finish("ProtocodusDSP.Rigs");
}
