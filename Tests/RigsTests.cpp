// ProtocodusDSP.Rigs: the amp rig's microphones against their contract (one
// off, the other on both sides; the direct sound's level kept as a
// microphone moves, against the piston's closed form without the makeup),
// the room's share taken away leaving the direct sound and no later field,
// a cabinet switched while playing against the same cabinet played from
// rest, and the oversampled amp's aliasing against a sine's harmonics.

#include "Check.h"

#include "ProtocodusDSP/Rigs/AmpRig.h"
#include "ProtocodusDSP/Rigs/AmpStage.h"
#include "ProtocodusDSP/Rigs/InstrumentTaps.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <memory>
#include <tuple>
#include <utility>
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

// Measure the cabinet independently of the preamp. With a fixed close
// microphone a sustained power chord needs body below cone breakup, a
// recess in the upper mids and enough presence above it to hear the pick.
void ClosedGuitarCabinets()
{
    auto rig = MakeRig();
    MicPlacement near;
    near.type = 0;
    near.position = 0.0;
    near.distance = 0.03;
    near.pan = -1.0;
    MicPlacement off;
    off.on = false;
    rig->SetMicrophone(0, near);
    rig->SetMicrophone(1, off);
    rig->SetRoom(0.0);
    for (const auto cab : {rigs::Cabinet::Classic412, rigs::Cabinet::Modern412})
    {
        rig->SnapState(rigs::Amp::CaliforniaLead, {}, cab);
        rig->Reset();
        const auto level = [&](double hz) {
            double sum = 0.0;
            for (int n = 0; n < 9600; ++n)
            {
                double left, right;
                const double motion = rig->ProcessDirectCabinet(std::sin(2.0 * kPi * hz * n / kRoomRate));
                rig->Process(motion, left, right);
                if (n >= 4800)
                    sum += left * left;
            }
            return 10.0 * std::log10(sum / 4800.0);
        };
        const double body = level(210.0), mid = level(1600.0), edge = level(2700.0);
        std::printf("Closed cabinet %d at 210, 1600 and 2700 Hz: %.2f %.2f %.2f dB\n",
                    static_cast<int>(cab), body, mid, edge);
        CHECK(body - mid > 3.0 && body - mid < 8.0);
        CHECK(edge - mid > 4.0 && edge - mid < 9.0);
        if (cab == rigs::Cabinet::Modern412)
        {
            const double low82 = level(82.4), low110 = level(110.0);
            std::printf("Modern412 oversized low end at 82.4 and 110 Hz: %.2f %.2f dB\n", low82, low110);
            CHECK(low110 >= body + 1.0 && low82 >= body - 3.0);
        }
        rig->ClearRoom();
        for (int i = 0; i < 512; ++i)
        {
            double l, r;
            rig->Process(0.0, l, r);
            CHECK(l == 0.0 && r == 0.0);
        }
    }
}

// A single microphone respects its stereo pan: centered feeds both sides equally,
// hard-left/hard-right isolate to one channel, and with both off, nothing.
void OneMicrophoneFeedsBothSides()
{
    auto rig = MakeRig();
    MicPlacement off;
    off.on = false;
    MicPlacement centered;
    centered.pan = 0.0;
    rig->SetMicrophone(0, centered);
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

    MicPlacement hardLeft = centered;
    hardLeft.pan = -1.0;
    rig->SetMicrophone(0, hardLeft);
    double hardLeftBleed = 0.0, hardLeftPeak = 0.0;
    for (int n = 0; n < static_cast<int>(0.2 * kRoomRate); ++n)
    {
        double left, right;
        rig->Process(Velocity(n, 220.0), left, right);
        if (n > static_cast<int>(0.05 * kRoomRate))
        {
            hardLeftPeak = std::fmax(hardLeftPeak, std::fabs(left));
            hardLeftBleed = std::fmax(hardLeftBleed, std::fabs(right));
        }
    }

    MicPlacement hardRight = centered;
    hardRight.pan = 1.0;
    rig->SetMicrophone(0, off);
    rig->SetMicrophone(1, hardRight);
    double hardRightBleed = 0.0, hardRightPeak = 0.0;
    for (int n = 0; n < static_cast<int>(0.2 * kRoomRate); ++n)
    {
        double left, right;
        rig->Process(Velocity(n, 220.0), left, right);
        if (n > static_cast<int>(0.05 * kRoomRate))
        {
            hardRightPeak = std::fmax(hardRightPeak, std::fabs(right));
            hardRightBleed = std::fmax(hardRightBleed, std::fabs(left));
        }
    }

    rig->SetMicrophone(1, off);
    double silent = 0.0;
    for (int n = 0; n < static_cast<int>(0.2 * kRoomRate); ++n)
    {
        double left, right;
        rig->Process(Velocity(n, 220.0), left, right);
        if (n > static_cast<int>(0.05 * kRoomRate))
            silent = std::fmax(silent, std::fmax(std::fabs(left), std::fabs(right)));
    }
    std::printf("Single mic: centered diff=%g (pk %.2f), hardL bleed=%g (pk %.2f), hardR bleed=%g (pk %.2f), both off=%g\n",
                worst, level, hardLeftBleed, hardLeftPeak, hardRightBleed, hardRightPeak, silent);
    CHECK(level > 0.01);
    CHECK(worst == 0.0);
    CHECK(hardLeftPeak > 0.01 && hardLeftBleed == 0.0);
    CHECK(hardRightPeak > 0.01 && hardRightBleed == 0.0);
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

// A moving microphone must not step the live cone delay. Listen to the
// left mic as it moves and compare to the right, parked at its destination.
void LiveMicrophoneMoves()
{
    auto rig = MakeRig();
    rig->SetRoom(0.0);
    const MicPlacement start {true, 5, 0.0, 0.03, 0.0, 1.0, -1.0, false};
    for (int move = 0; move < 5; ++move)
    {
        MicPlacement dest = start;
        if (move == 0) dest.distance = 0.5;
        if (move == 1) dest.position = 0.075;
        if (move == 2) dest.angle = 1.2;
        if (move == 3) dest.type = 8;
        if (move == 4) dest.distance += 1.0e-9; // nearly stationary, no filter reset
        MicPlacement ref = dest;
        ref.pan = 1.0;
        rig->SetMicrophone(0, start);
        rig->SetMicrophone(1, ref);
        rig->Reset();
        constexpr int change = 6400;
        double before = 0.0, moving = 0.0, after = 0.0, last = 0.0, peak = 0.0, error = 0.0;
        for (int i = 0; i < 24000; ++i)
        {
            if (move == 1 && (i == change || i == change + 64))
            {
                auto p = start;
                p.position = i == change ? 0.025 : 0.05;
                rig->SetMicrophone(0, p);
            }
            if (i == change + (move == 1 ? 128 : 0))
                rig->SetMicrophone(0, dest);
            double l, r;
            rig->Process(Velocity(i, 220.0), l, r);
            const double step = std::fabs(l - last);
            last = l;
            if (i < change && i >= change - 1200)
                before = std::max(before, step);
            if (i >= change && i < change + 1440)
                moving = std::max(moving, step);
            if (i >= 22000)
                after = std::max(after, step);
            if (i >= 22000 || (move == 4 && i >= change))
            {
                peak = std::max(peak, std::fabs(r));
                error = std::max(error, std::fabs(l - r));
            }
        }
        std::printf("Live mic %d: step %.3g vs %.3g, destination error %.3g\n", move,
                    moving, std::max(before, after), error / peak);
        CHECK(moving <= 1.5 * std::max(before, after));
        CHECK(peak > 0.0 && error < 1.0e-5 * peak);
    }
}

// The stationary right mic hears the late field even when the moving left
// mic is muted. A separation step or a changed delay tap produces a spike
// in the second difference of a steady tone.
void LiveRoomMoves()
{
    auto rig = MakeRig();
    rig->SetRoom(1.0);
    for (bool muted : {false, true})
    {
        MicPlacement a {!muted, 5, 0.0, 0.03, 0.0, 1.0, -1.0, false};
        rig->SetMicrophone(0, a);
        rig->SetMicrophone(1, {true, 5, 0.0, 0.03, 0.0, 1.0, 1.0, false});
        rig->Reset();
        constexpr int change = 16000;
        double previous = 0.0, slope = 0.0, before = 0.0, moving = 0.0;
        for (int i = 0; i < change + 5500; ++i)
        {
            if (i == change)
            {
                a.distance = 0.5;
                rig->SetMicrophone(0, a);
            }
            double l, r;
            rig->Process(Velocity(i, 220.0), l, r);
            const double step = r - previous;
            const double curvature = std::fabs(step - slope);
            if (i >= change)
                moving = std::max(moving, curvature);
            else if (i >= change - 3000)
                before = std::max(before, curvature);
            slope = step;
            previous = r;
        }
        std::printf("Live room move (muted %d): second difference %.3g vs %.3g\n", muted, moving, before);
        CHECK(before > 0.0 && moving <= 1.5 * before);

        // A cabinet swap after reset must never revive the dormant
        // field tap left over from before the microphone moved.
        rig->Reset();
        rig->SnapState(rigs::Amp::HotRod, {}, rigs::Cabinet::Modern412);
        double peak = 0.0;
        for (int i = 0; i < 5000; ++i)
        {
            double l, r;
            rig->Process(0.0, l, r);
            peak = std::max({peak, std::fabs(l), std::fabs(r)});
        }
        CHECK(peak == 0.0);
        rig->SnapState(rigs::Amp::HotRod, {}, rigs::Cabinet::OpenCombo);
    }
}

// The cabinet's cone stops when swapped. The room and microphone
// filters still ring even when the new cone receives exact silence.
void CabinetTailMoves()
{
    auto rig = MakeRig();
    auto control = MakeRig();
    // A nearly stationary move is in progress or still pending at
    // the swap. A large move starts one silent block after the swap.
    for (int offset : {-100, 0, 64})
    {
        const MicPlacement a {true, 5, 0.0, 0.03, 0.0, 1.0, -1.0, false};
        for (auto* p : {rig.get(), control.get()})
        {
            p->SnapState(rigs::Amp::HotRod, {}, rigs::Cabinet::OpenCombo);
            p->SetRoom(1.0);
            p->SetMicrophone(0, a);
            p->SetMicrophone(1, {true, 5, 0.0, 0.03, 0.0, 1.0, 1.0, false});
            p->Reset();
        }
        constexpr int swap = 16000;
        double peak = 0.0, error = 0.0;
        for (int i = 0; i < swap + 512; ++i)
        {
            if (i == swap + offset)
            {
                auto p = a;
                p.distance += offset <= 0 ? 1.0e-9 : 0.47;
                rig->SetMicrophone(0, p);
            }
            if (i == swap)
                for (auto* p : {rig.get(), control.get()})
                    p->SnapState(rigs::Amp::HotRod, {}, rigs::Cabinet::Modern412);
            const double v = i < swap - 2400 ? Velocity(i, 220.0) : 0.0;
            double l, r, cl, cr;
            rig->Process(v, l, r);
            control->Process(v, cl, cr);
            if (i >= swap)
            {
                peak = std::max({peak, std::fabs(cl), std::fabs(cr)});
                // Tiny moves must track the control. For the large move
                // only the first eight samples should still match it.
                if (offset <= 0 || (i >= swap + offset && i < swap + offset + 8))
                    error = std::max({error, std::fabs(l - cl), std::fabs(r - cr)});
            }
        }
        std::printf("Cabinet swap, mic offset %d: error %.6g, tail %.6g\n", offset, error, peak);
        CHECK(peak > 0.0 && error < 0.005 * peak);
    }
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

// An amp oversampling change may reuse the fixed room calibration only
// while the host rate stays the same. A previous note must never survive.
void RoomReprepareMatchesFresh()
{
    auto reused = MakeRig();
    for (double rate : {kRoomRate, 96000.0})
    {
        for (int n = 0; n < 8000; ++n)
        {
            double l, r;
            reused->Process(Velocity(n, 440.0), l, r);
        }
        auto fresh = std::make_unique<AmpRig>();
        for (auto* rig : {reused.get(), fresh.get()})
        {
            MicPlacement moved;
            moved.distance = 0.25;
            moved.position = 0.08;
            rig->SetMicrophone(0, moved);
            rig->SetRoom(0.7);
            rig->Prepare(rate, rate);
        }
        double error = 0.0;
        for (int n = 0; n < 12000; ++n)
        {
            const double v = Velocity(n, 220.0);
            double l, r, refL, refR;
            reused->Process(v, l, r);
            fresh->Process(v, refL, refR);
            error = std::max({error, std::fabs(l - refL), std::fabs(r - refR)});
        }
        CHECK(error == 0.0);
    }
}

void CleanMasterTransitions()
{
    auto rig = MakeRig();
    for (auto amp : {rigs::Amp::HotRod, rigs::Amp::BritishCrunch, rigs::Amp::CaliforniaLead})
    {
        rigs::AmpControls knob {};
        knob.channel = 0;
        knob.master = 0.0;
        rig->SnapState(amp, knob, rigs::Cabinet::OpenCombo);
        CHECK(rig->OutputScale() == 0.0);
        for (double target : {0.04, 1.0, 0.0})
        {
            const double start = rig->OutputScale();
            knob.master = target;
            rig->SetAmp(amp, knob);
            CHECK(rig->OutputScale() == start);
            double previous = start;
            for (int i = 0; i < 256; ++i)
            {
                rig->ProcessAmp(0.01);
                CHECK(rig->DryBlendScale() > 0.0);
                CHECK(std::abs(rig->OutputScale() - previous) < 0.35);
                previous = rig->OutputScale();
            }
            CHECK(previous == (target == 0.0 ? 0.0 : rig->DryBlendScale()));
        }
    }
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

// Verify the cabinet selection. The timings for the room and both
// microphones are informational, with no machine-specific threshold.
void RigRoomCost()
{
    for (auto cab : {rigs::Cabinet::OpenCombo, rigs::Cabinet::Modern412, rigs::Cabinet::Bass810})
    {
        auto rig = MakeRig();
        // This probe sends velocity directly, bypassing the power amp
        // that normally advances a pending cabinet swap.
        rig->SnapState(rigs::Amp::HotRod, {}, cab);
        CHECK(rig->ActiveCabinet() == cab);
        for (int n = 0; n < static_cast<int>(0.1 * kRoomRate); ++n)
        {
            double l, r;
            rig->Process(0.0, l, r);
        }
        const int n = static_cast<int>(kRoomRate);
        for (bool moving : {false, true})
        {
            double sink = 0.0;
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < n; ++i)
            {
                if (moving && i % 64 == 0)
                {
                    const double distance = 0.03 + 0.97 * i / n;
                    rig->SetMicrophone(0, {true, 5, 0.03, distance, 0.0, 1.0, -1.0, false});
                    rig->SetMicrophone(1, {true, 6, 0.0, 1.03 - distance, 0.0, 1.0, 1.0, false});
                }
                double l = 0.0, r = 0.0;
                rig->Process(0.01 * std::sin(2.0 * kPi * 220.0 * i / kRoomRate), l, r);
                sink += l + r;
            }
            const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count() / n;
            const char* label = cab == rigs::Cabinet::OpenCombo ? "1x12"
                              : cab == rigs::Cabinet::Modern412 ? "4x12"
                                                                : "8x10";
            std::printf("AmpRig::Process (%s%s) costs %.0f ns a room sample here (%g)\n",
                        label, moving ? ", moving" : "", ns, sink * 0.0);
        }
    }
}

void AmpStageGuitarAndBass()
{
    static_assert(alignof(rigs::AmpRig) <= 8, "Rack heap alignment");
    static_assert(alignof(rigs::AmpStage) <= 8, "Rack heap alignment");

    // 1. Guitar AmpStage: bypass bit-exact, NaN-safe, smooth 48k (2x) and 96k (1x), in-place.
    {
        auto stage = std::make_unique<rigs::AmpStage>();
        const rigs::AmpStageConfig cfg {0.234, 0.0216, false, 0.08, 0.01, 0.01};
        stage->Prepare(48000.0, cfg);
        rigs::AmpStageSettings s;
        s.on = false;
        s.cabinetOn = false;
        s.amp = rigs::Amp::HotRod;
        s.cabinet = rigs::Cabinet::OpenCombo;
        stage->SetSettings(s);
        std::vector<float> in(256), outL(256), outR(256);
        for (int i = 0; i < 256; ++i)
            in[i] = static_cast<float>(0.3 * std::sin(2.0 * kPi * 110.0 * i / 48000.0));
        in[5] = std::numeric_limits<float>::quiet_NaN();
        stage->Process(in.data(), outL.data(), outR.data(), 256);
        CHECK(outL[5] == 0.0f && outR[5] == 0.0f);
        CHECK(outL[10] == in[10] && outR[10] == in[10]);

        s.on = true;
        s.cabinetOn = true;
        stage->SetSettings(s);
        std::vector<float> bufL(4800), bufR(4800);
        for (int i = 0; i < 4800; ++i)
            bufL[i] = static_cast<float>(0.3 * std::sin(2.0 * kPi * 110.0 * i / 48000.0));
        stage->Process(bufL.data(), bufL.data(), bufR.data(), 4800); // in-place input == left
        double rms = 0.0;
        for (int i = 4000; i < 4800; ++i)
        {
            CHECK(std::isfinite(bufL[i]) && std::isfinite(bufR[i]));
            rms += bufL[i] * bufL[i];
        }
        rms = std::sqrt(rms / 800);
        CHECK(rms > 0.05 && rms < 1.0);
    }

    // 2. Bass AmpStage: all 3 bass amps & 3 cabinets track nominal level across cabinets,
    // click-free EQ/contour automation, 8 kHz sample-rate safety, and silent room wake.
    {
        auto stage = std::make_unique<rigs::AmpStage>();
        const rigs::AmpStageConfig cfg {1.0, 1.0, true, 0.0, 0.01, 0.015};
        stage->Prepare(48000.0, cfg);
        const double inputRms = 0.708; // -23 dBFS of 10 V FS (-11 VU) at E1 (41.2 Hz)
        double minOutRms = 1e9, maxOutRms = 0.0;
        for (auto amp : {rigs::Amp::BassTubeStudio, rigs::Amp::BassRockStack, rigs::Amp::BassSolidPunch})
            for (auto cab : {rigs::Cabinet::Bass115, rigs::Cabinet::Bass810, rigs::Cabinet::Bass410})
            {
                rigs::AmpStageSettings s;
                s.on = true;
                s.cabinetOn = true;
                s.amp = amp;
                s.cabinet = cab;
                s.controls = {0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5};
                s.mics = {{{true, 5, 0.0, 0.03, 0.0}, {false, 6, 0.04, 0.12, 0.0}}};
                s.room = 0.25;
                stage->SetSettings(s);
                stage->Reset();
                const int total = 9600;
                std::vector<float> in(total), outL(total), outR(total);
                for (int i = 0; i < total; ++i)
                    in[i] = static_cast<float>(inputRms * std::sqrt(2.0) * std::sin(2.0 * kPi * 41.2 * i / 48000.0));
                stage->Process(in.data(), outL.data(), outR.data(), total);
                double sum = 0.0;
                for (int i = total / 2; i < total; ++i)
                {
                    CHECK(std::isfinite(outL[i]) && std::isfinite(outR[i]));
                    CHECK(outL[i] == outR[i]); // mic 1 off -> identical stereo
                    sum += outL[i] * outL[i];
                }
                const double outRms = std::sqrt(sum / (total / 2));
                minOutRms = std::min(minOutRms, outRms);
                maxOutRms = std::max(maxOutRms, outRms);
                const double diffDb = 20.0 * std::log10(outRms / inputRms);
                CHECK(std::fabs(diffDb) < 9.0);
            }
        CHECK(20.0 * std::log10(maxOutRms / minOutRms) < 4.0);

        // Spectral balance check on clean BassTubeStudio + Bass115 + close SM57:
        // body (55 Hz & 220 Hz) stays authoritative relative to 2.2 kHz and 5 kHz drops smoothly.
        auto gainAtHz = [&](rigs::Amp amp, rigs::Cabinet cab, double hz) {
            rigs::AmpStageSettings ts;
            ts.on = true;
            ts.cabinetOn = true;
            ts.amp = amp;
            ts.cabinet = cab;
            ts.controls = {0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5};
            ts.mics = {{{true, 5, 0.0, 0.03, 0.0}, {false, 6, 0.04, 0.12, 0.0}}};
            ts.room = 0.0;
            stage->SetSettings(ts);
            stage->Reset();
            const int total = 9600;
            std::vector<float> tIn(total), tL(total), tR(total);
            for (int i = 0; i < total; ++i)
                tIn[i] = static_cast<float>(0.15 * std::sqrt(2.0) * std::sin(2.0 * kPi * hz * i / 48000.0));
            stage->Process(tIn.data(), tL.data(), tR.data(), total);
            double s2 = 0.0;
            for (int i = total / 2; i < total; ++i)
                s2 += tL[i] * tL[i];
            return 20.0 * std::log10(std::sqrt(s2 / (total / 2)) / 0.15 + 1e-12);
        };
        const double g55 = gainAtHz(rigs::Amp::BassTubeStudio, rigs::Cabinet::Bass115, 55.0);
        const double g220 = gainAtHz(rigs::Amp::BassTubeStudio, rigs::Cabinet::Bass115, 220.0);
        const double g2200 = gainAtHz(rigs::Amp::BassTubeStudio, rigs::Cabinet::Bass115, 2200.0);
        const double g5000 = gainAtHz(rigs::Amp::BassTubeStudio, rigs::Cabinet::Bass115, 5000.0);
        std::printf("  Bass115/TubeStudio+SM57 response: 55Hz=%.1f, 220Hz=%.1f, 2.2k=%.1f, 5k=%.1f dB\n",
                    g55, g220, g2200, g5000);
        CHECK(g55 > g2200 - 3.0);
        CHECK(g220 > g2200 - 2.0);
        CHECK(g5000 < g2200 - 4.0);

        // All 3 bass models x 3 channels stay balanced at 55 Hz & 82 Hz without +10 dB blowup.
        auto calStage = std::make_unique<rigs::AmpStage>();
        const rigs::AmpStageConfig calCfg {1.134, 0.1143, true, 0.0, 0.01, 0.015};
        calStage->Prepare(48000.0, calCfg);
        const double bassInRms = 0.32;
        for (double hz : {55.0, 82.0})
        {
            double chMin = 1e9, chMax = 0.0;
            for (auto amp : {rigs::Amp::BassTubeStudio, rigs::Amp::BassRockStack, rigs::Amp::BassSolidPunch})
                for (int ch : {0, 1, 2})
                {
                    rigs::AmpStageSettings ms;
                    ms.on = true;
                    ms.cabinetOn = true;
                    ms.amp = amp;
                    ms.cabinet = rigs::Cabinet::Bass115;
                    ms.controls = {ch, 0.55, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5};
                    ms.mics = {{{true, 5, 0.0, 0.03, 0.0}, {false, 6, 0.04, 0.12, 0.0}}};
                    ms.room = 0.0;
                    calStage->SetSettings(ms);
                    calStage->Reset();
                    const int total = 9600;
                    std::vector<float> bIn(total), bL(total), bR(total);
                    for (int i = 0; i < total; ++i)
                        bIn[i] = static_cast<float>(bassInRms * std::sqrt(2.0) * std::sin(2.0 * kPi * hz * i / 48000.0));
                    calStage->Process(bIn.data(), bL.data(), bR.data(), total);
                    double s2 = 0.0;
                    for (int i = total / 2; i < total; ++i)
                    {
                        CHECK(std::isfinite(bL[i]) && std::isfinite(bR[i]));
                        s2 += bL[i] * bL[i];
                    }
                    const double outRms = std::sqrt(s2 / (total / 2));
                    chMin = std::min(chMin, outRms);
                    chMax = std::max(chMax, outRms);
                    const double gainDb = 20.0 * std::log10(outRms / bassInRms + 1e-12);
                    CHECK(gainDb > -8.0 && gainDb < 8.0);
                }
            CHECK(20.0 * std::log10(chMax / chMin) < 7.0);
        }

        // Passive James bass & treble EQ authorities provide real > 6 dB shelving swing.
        const auto measureBassEq = [&](double bassKnob, double trebleKnob, double hz) {
            rigs::AmpStageSettings es;
            es.on = true;
            es.cabinetOn = true;
            es.amp = rigs::Amp::BassTubeStudio;
            es.cabinet = rigs::Cabinet::Bass115;
            es.controls = {0, 0.5, bassKnob, 0.5, trebleKnob, 0.5, 0.5, 0.5};
            es.mics = {{{true, 7, 0.0, 0.03, 0.0}, {false, 6, 0.04, 0.12, 0.0}}};
            es.room = 0.0;
            stage->SetSettings(es);
            stage->Reset();
            const int total = 9600;
            std::vector<float> eIn(total), eL(total), eR(total);
            for (int i = 0; i < total; ++i)
                eIn[i] = static_cast<float>(0.15 * std::sqrt(2.0) * std::sin(2.0 * kPi * hz * i / 48000.0));
            stage->Process(eIn.data(), eL.data(), eR.data(), total);
            double s2 = 0.0;
            for (int i = total / 2; i < total; ++i)
                s2 += eL[i] * eL[i];
            return 20.0 * std::log10(std::sqrt(s2 / (total / 2)) / 0.15 + 1e-12);
        };
        const double bassSwing = measureBassEq(1.0, 0.5, 55.0) - measureBassEq(0.0, 0.5, 55.0);
        const double trebSwing = measureBassEq(0.5, 1.0, 3000.0) - measureBassEq(0.5, 0.0, 3000.0);
        CHECK(bassSwing > 6.0 && trebSwing > 6.0);

        // Abrupt EQ & contour automation during sustained note must stay click-free.
        rigs::AmpStageSettings eqS;
        eqS.on = true;
        eqS.cabinetOn = true;
        eqS.amp = rigs::Amp::BassTubeStudio;
        eqS.cabinet = rigs::Cabinet::Bass115;
        eqS.controls = {0, 0.5, 0.0, 1.0, 0.0, 0.5, 0.5, 0.0};
        stage->SetSettings(eqS);
        stage->Reset();
        std::vector<float> eqIn(4800), eqL(4800), eqR(4800);
        for (int i = 0; i < 4800; ++i)
            eqIn[i] = static_cast<float>(0.3 * std::sin(2.0 * kPi * 98.0 * i / 48000.0));
        stage->Process(eqIn.data(), eqL.data(), eqR.data(), 4800);
        float eqPrev2 = eqL[4798];
        float eqPrev = eqL[4799];
        eqS.controls = {0, 0.5, 1.0, 0.0, 1.0, 0.5, 0.5, 1.0};
        stage->SetSettings(eqS);
        float eqMaxJump = 0.0f, eqMaxSecondDiff = 0.0f;
        for (int i = 0; i < 4800; ++i)
        {
            const float sampleIn = static_cast<float>(0.3 * std::sin(2.0 * kPi * 98.0 * (4800 + i) / 48000.0));
            float l = 0.0f, r = 0.0f;
            stage->Process(&sampleIn, &l, &r, 1);
            eqMaxJump = std::fmax(eqMaxJump, std::fabs(l - eqPrev));
            eqMaxSecondDiff = std::fmax(eqMaxSecondDiff, std::fabs(l - 2.0f * eqPrev + eqPrev2));
            eqPrev2 = eqPrev;
            eqPrev = l;
        }
        CHECK(eqMaxJump < 0.18f && eqMaxSecondDiff < 0.015f);

        // Silent room wake check: excite room, zero room, silence, wake room -> must stay 0.
        rigs::AmpStageSettings s;
        s.on = true;
        s.cabinetOn = true;
        s.amp = rigs::Amp::BassTubeStudio;
        s.cabinet = rigs::Cabinet::Bass115;
        s.room = 1.0;
        stage->SetSettings(s);
        std::vector<float> buf(4800, 0.2f), outL(4800), outR(4800);
        stage->Process(buf.data(), outL.data(), outR.data(), 4800);
        s.room = 0.0;
        stage->SetSettings(s);
        std::fill(buf.begin(), buf.end(), 0.0f);
        for (int b = 0; b < 20; ++b)
            stage->Process(buf.data(), outL.data(), outR.data(), 4800);
        s.room = 1.0;
        stage->SetSettings(s);
        stage->Process(buf.data(), outL.data(), outR.data(), 4800);
        float wakePeak = 0.0f;
        for (float v : outL)
            wakePeak = std::fmax(wakePeak, std::fabs(v));
        CHECK(wakePeak < 1.0e-6f);

        // Low sample-rate fuzz check (8 kHz) must stay strictly finite with room active.
        stage->Prepare(8000.0, cfg);
        s.room = 0.75;
        stage->SetSettings(s);
        std::vector<float> lowIn(800), lowL(800), lowR(800);
        for (int i = 0; i < 800; ++i)
            lowIn[i] = static_cast<float>(0.2 * std::sin(2.0 * kPi * 110.0 * i / 8000.0));
        stage->Process(lowIn.data(), lowL.data(), lowR.data(), 800);
        for (int i = 0; i < 800; ++i)
            CHECK(std::isfinite(lowL[i]) && std::isfinite(lowR[i]));
        std::printf("AmpStage: guitar + bass amps/cabs, EQ slew, 8 kHz safety, bypass, NaNs, silent wake verified\n");
    }
}

// Per-mic volume (0 / 0.5 / 2.0 + click-free automation), constant-power pan
// (-1 / 0 / +1 + sweep), and polarity invert (-1x flip & null cancellation).
void MicVolumePanAndPhase()
{
    const auto renderRms = [&](const MicPlacement& m0, const MicPlacement& m1, double roomShare,
                               double& rmsL, double& rmsR, std::vector<double>* samplesL = nullptr) {
        auto rig = MakeRig();
        rig->SetRoom(roomShare);
        rig->SetMicrophone(0, m0);
        rig->SetMicrophone(1, m1);
        rig->Reset();
        const int settle = static_cast<int>(0.1 * kRoomRate), measure = static_cast<int>(0.2 * kRoomRate);
        double sumL = 0.0, sumR = 0.0;
        if (samplesL)
            samplesL->clear();
        for (int n = 0; n < settle + measure; ++n)
        {
            double l = 0.0, r = 0.0;
            rig->Process(Velocity(n, 220.0), l, r);
            if (n >= settle)
            {
                sumL += l * l;
                sumR += r * r;
                if (samplesL)
                    samplesL->push_back(l);
            }
        }
        rmsL = std::sqrt(sumL / measure);
        rmsR = std::sqrt(sumR / measure);
    };

    MicPlacement off;
    off.on = false;
    MicPlacement base {true, 5, 0.0, 0.03, 0.0, 1.0, -1.0, false};

    double l1 = 0.0, r1 = 0.0, lHalf = 0.0, rHalf = 0.0, lDouble = 0.0, rDouble = 0.0, lZero = 0.0, rZero = 0.0;
    renderRms(base, off, 0.0, l1, r1);
    MicPlacement half = base;
    half.volume = 0.5;
    renderRms(half, off, 0.0, lHalf, rHalf);
    MicPlacement dbl = base;
    dbl.volume = 2.0;
    renderRms(dbl, off, 0.0, lDouble, rDouble);
    MicPlacement zero = base;
    zero.volume = 0.0;
    renderRms(zero, off, 0.0, lZero, rZero);
    const double dbHalf = 20.0 * std::log10(lHalf / l1);
    const double dbDouble = 20.0 * std::log10(lDouble / l1);
    CHECK(l1 > 0.01 && r1 == 0.0);
    CHECK(std::fabs(dbHalf - (-6.0206)) < 0.01);
    CHECK(std::fabs(dbDouble - 6.0206) < 0.01);
    CHECK(lZero == 0.0 && rZero == 0.0);

    // Constant-power pan: centered gives -3.01 dB on each side and L^2 + R^2 == 1.
    MicPlacement center = base;
    center.pan = 0.0;
    double lc = 0.0, rc = 0.0;
    renderRms(center, off, 0.0, lc, rc);
    const double dbCenter = 20.0 * std::log10(lc / l1);
    CHECK(std::fabs(lc - rc) < 1e-12);
    CHECK(std::fabs(dbCenter - (-3.0103)) < 0.01);
    CHECK(std::fabs((lc * lc + rc * rc) - (l1 * l1)) < 1e-10);

    // Phase invert: exact -1x polarity and cancellation of two identical centered mics.
    MicPlacement inv = base;
    inv.phaseInvert = true;
    std::vector<double> normWave, invWave;
    double li = 0.0, ri = 0.0;
    renderRms(base, off, 0.0, l1, r1, &normWave);
    renderRms(inv, off, 0.0, li, ri, &invWave);
    double maxSum = 0.0;
    for (std::size_t i = 0; i < normWave.size(); ++i)
        maxSum = std::fmax(maxSum, std::fabs(normWave[i] + invWave[i]));
    CHECK(maxSum < 1e-12);

    MicPlacement invCenter = center;
    invCenter.phaseInvert = true;
    double cancelL = 0.0, cancelR = 0.0, dryL = 0.0, dryR = 0.0;
    renderRms(center, center, 0.0, dryL, dryR);
    renderRms(center, invCenter, 0.0, cancelL, cancelR);
    const double cancelDb = 20.0 * std::log10(cancelL / dryL + 1e-15);
    CHECK(cancelDb < -80.0);

    // Click-free automation for abrupt volume/pan/phase step.
    auto rig = MakeRig();
    rig->SetRoom(0.0);
    rig->SetMicrophone(0, base);
    rig->SetMicrophone(1, off);
    rig->Reset();
    double prev = 0.0, maxDiff = 0.0;
    for (int n = 0; n < static_cast<int>(0.2 * kRoomRate); ++n)
    {
        if (n == static_cast<int>(0.05 * kRoomRate))
        {
            MicPlacement stepped = base;
            stepped.volume = 2.0;
            stepped.pan = 1.0;
            stepped.phaseInvert = true;
            rig->SetMicrophone(0, stepped);
        }
        double l = 0.0, r = 0.0;
        rig->Process(Velocity(n, 220.0), l, r);
        if (n > static_cast<int>(0.04 * kRoomRate))
            maxDiff = std::fmax(maxDiff, std::fabs((l + r) - prev));
        prev = l + r;
    }
    CHECK(maxDiff < 0.05);
    std::printf("Mic volume/pan/phase: 0.5=%.2f dB, 2.0=+%.2f dB, center=%.2f dB, phase cancel=%.1f dB, step maxDiff=%.4f\n",
                dbHalf, dbDouble, dbCenter, cancelDb, maxDiff);
}

// Independent Amp & Cabinet routing modes:
//   1. Amp ON + Cab OFF  -> Amp Direct Out (mono, nonlinear, independent of mic/room/cab changes)
//   2. Amp OFF + Cab ON  -> DI -> Speaker -> Room -> Mics (responds to cabinet/mics, independent of amp gain)
//   3. All transitions (0,0)->(1,0)->(1,1)->(0,1)->(0,0) stay click-free and finite.
void IndependentAmpAndCabinetModes()
{
    auto stage = std::make_unique<rigs::AmpStage>();
    const rigs::AmpStageConfig cfg {0.72, 0.288, true, 0.0, 0.01, 0.015, 0.08, 2.0};
    stage->Prepare(48000.0, cfg);

    const int n = 9600;
    std::vector<float> in(n), lA(n), rA(n), lB(n), rB(n);
    for (int i = 0; i < n; ++i)
        in[i] = static_cast<float>(0.32 * std::sqrt(2.0) * std::sin(2.0 * kPi * 55.0 * i / 48000.0));

    // Mode 1: Amp ON, Cabinet OFF
    rigs::AmpStageSettings ampOnly;
    ampOnly.on = true;
    ampOnly.cabinetOn = false;
    ampOnly.amp = rigs::Amp::BassTubeStudio;
    ampOnly.cabinet = rigs::Cabinet::Bass115;
    ampOnly.controls = {1, 0.65, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5};
    stage->SetSettings(ampOnly);
    stage->Reset();
    stage->Process(in.data(), lA.data(), rA.data(), n);
    double rmsAmpOnly = 0.0;
    for (int i = n / 2; i < n; ++i)
    {
        CHECK(std::isfinite(lA[i]) && std::isfinite(rA[i]));
        CHECK(lA[i] == rA[i]);
        rmsAmpOnly += lA[i] * lA[i];
    }
    rmsAmpOnly = std::sqrt(rmsAmpOnly / (n / 2));
    CHECK(rmsAmpOnly > 0.05 && rmsAmpOnly < 1.5);

    // Changing mics must not alter Amp-only output.
    ampOnly.mics[0].on = false;
    ampOnly.mics[1].on = false;
    stage->SetSettings(ampOnly);
    stage->Reset();
    stage->Process(in.data(), lB.data(), rB.data(), n);
    for (int i = n / 2; i < n; ++i)
        CHECK(lA[i] == lB[i]);

    // Mode 2: Amp OFF, Cabinet ON (stereo mics + cabinet selection active)
    rigs::AmpStageSettings cabOnly;
    cabOnly.on = false;
    cabOnly.cabinetOn = true;
    cabOnly.amp = rigs::Amp::BassTubeStudio;
    cabOnly.cabinet = rigs::Cabinet::Bass810;
    cabOnly.mics = {{{true, 5, 0.0, 0.03, 0.0, 1.0, -1.0, false},
                     {true, 6, 0.08, 0.25, 0.4, 1.0, 1.0, false}}};
    cabOnly.room = 0.35;
    stage->SetSettings(cabOnly);
    stage->Reset();
    stage->Process(in.data(), lA.data(), rA.data(), n);
    double rmsCabOnly = 0.0, stereoDiff = 0.0;
    for (int i = n / 2; i < n; ++i)
    {
        CHECK(std::isfinite(lA[i]) && std::isfinite(rA[i]));
        rmsCabOnly += lA[i] * lA[i];
        stereoDiff += (lA[i] - rA[i]) * (lA[i] - rA[i]);
    }
    rmsCabOnly = std::sqrt(rmsCabOnly / (n / 2));
    CHECK(rmsCabOnly > 0.05 && rmsCabOnly < 1.5);
    CHECK(std::sqrt(stereoDiff / (n / 2)) > 0.005);

    // Guitar DI -> Cab at 44.1 kHz (80 ms HotRod warmup matching StratAmpConfig)
    const rigs::AmpStageConfig gtrCfg {0.234, 0.0216, false, 0.08, 0.01, 0.01, 0.04, 40.0};
    stage->Prepare(44100.0, gtrCfg);
    std::vector<float> gtrIn(n);
    for (int i = 0; i < n; ++i)
        gtrIn[i] = static_cast<float>(0.3 * std::sin(2.0 * kPi * 220.0 * i / 44100.0));
    rigs::AmpStageSettings gtrCab;
    gtrCab.on = false;
    gtrCab.cabinetOn = true;
    gtrCab.amp = rigs::Amp::HotRod;
    gtrCab.cabinet = rigs::Cabinet::Modern412;
    stage->SetSettings(gtrCab);
    stage->Reset();
    stage->Process(gtrIn.data(), lA.data(), rA.data(), n);
    double gtrRms = 0.0;
    for (int i = n / 2; i < n; ++i)
        gtrRms += lA[i] * lA[i];
    gtrRms = std::sqrt(gtrRms / (n / 2));
    CHECK(gtrRms > 0.01 && gtrRms < 1.0);

    // Mode transitions stay glitch-free (switching step <= 1.5x steady playing step)
    rigs::AmpStageSettings s;
    s.amp = rigs::Amp::HotRod;
    s.cabinet = rigs::Cabinet::OpenCombo;
    stage->SetSettings(s);
    stage->Reset();
    float prev = 0.0f, switchJump = 0.0f, steadyJump = 0.0f;
    const std::array<std::pair<bool, bool>, 5> seq {{{false, false}, {true, false}, {true, true}, {false, true}, {false, false}}};
    for (std::size_t step = 0; step < seq.size(); ++step)
    {
        s.on = seq[step].first;
        s.cabinetOn = seq[step].second;
        stage->SetSettings(s);
        for (int i = 0; i < 6400; ++i)
        {
            const float x = static_cast<float>(0.2 * std::sin(2.0 * kPi * 220.0 * (step * 6400 + i) / 44100.0));
            float l = 0.0f, r = 0.0f;
            stage->Process(&x, &l, &r, 1);
            CHECK(std::isfinite(l) && std::isfinite(r));
            const float diff = std::fabs(l - prev);
            if (i < 4200)
                switchJump = std::fmax(switchJump, diff);
            else
                steadyJump = std::fmax(steadyJump, diff);
            prev = l;
        }
    }
    CHECK(switchJump < 0.12f && steadyJump > 0.004f);
    std::printf("Independent Amp/Cab modes: ampOnly=%.3f, cabOnly=%.3f, gtrCab=%.3f, switchJump=%.4f (steady=%.4f)\n",
                rmsAmpOnly, rmsCabOnly, gtrRms, switchJump, steadyJump);

    // HotRod reset through AmpStage clears tube coupling-cap state cleanly in O(1).
    auto hotStage = std::make_unique<rigs::AmpStage>();
    hotStage->Prepare(48000.0, gtrCfg);
    rigs::AmpStageSettings hotSettings;
    hotSettings.on = true;
    hotSettings.cabinetOn = true;
    hotSettings.amp = rigs::Amp::HotRod;
    hotSettings.controls.channel = 2;
    hotSettings.controls.gain = 0.9;
    hotSettings.controls.master = 0.8;
    hotStage->SetSettings(hotSettings);
    hotStage->Reset();
    std::vector<float> pulse(2048, 0.0f);
    for (int i = 0; i < 2048; ++i)
        pulse[static_cast<std::size_t>(i)] = static_cast<float>(0.8 * std::sin(2.0 * kPi * 110.0 * i / 48000.0));
    std::vector<float> oL(2048), oR(2048);
    hotStage->Process(pulse.data(), oL.data(), oR.data(), 2048);
    hotStage->Reset();
    std::vector<float> zeroIn(512, 0.0f), zL(512), zR(512);
    hotStage->Process(zeroIn.data(), zL.data(), zR.data(), 512);
    for (int i = 0; i < 512; ++i)
        CHECK(std::fabs(zL[static_cast<std::size_t>(i)]) < 1.0e-5f && std::fabs(zR[static_cast<std::size_t>(i)]) < 1.0e-5f);

    // BritishCrunch & CaliforniaLead amps + new bass mics + DelaySamples + DiffuseField::Clear().
    for (auto amp : {rigs::Amp::BritishCrunch, rigs::Amp::CaliforniaLead})
    {
        auto gtrStage = std::make_unique<rigs::AmpStage>();
        gtrStage->Prepare(48000.0, gtrCfg);
        CHECK(gtrStage->DelaySamples() == 0);
        for (int ch : {0, 1, 2})
        {
            rigs::AmpStageSettings s;
            s.on = true;
            s.cabinetOn = true;
            s.amp = amp;
            s.cabinet = rigs::Cabinet::Classic412;
            s.controls = {ch, 0.55, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5};
            s.mics = {{{true, 8, 0.02, 0.05, 0.0, 1.0, -0.5, false},
                       {true, 9, 0.0, 0.15, 0.0, 1.0, 0.5, false}}};
            gtrStage->SetSettings(s);
            CHECK(gtrStage->DelaySamples() == 11);
            gtrStage->Reset();
            double rms = 0.0;
            for (int n = 0; n < 7200; ++n)
            {
                const float x = static_cast<float>(0.2 * std::sin(2.0 * kPi * 196.0 * n / 48000.0));
                float l = 0.0f, r = 0.0f;
                gtrStage->Process(&x, &l, &r, 1);
                CHECK(std::isfinite(l) && std::isfinite(r));
                if (n >= 4800)
                    rms += l * l;
            }
            CHECK(std::sqrt(rms / 2400) > (ch == 0 ? 0.025 : 0.05));
        }
        auto hiStage = std::make_unique<rigs::AmpStage>();
        hiStage->Prepare(96000.0, gtrCfg);
        rigs::AmpStageSettings hs;
        hs.on = true;
        hs.cabinetOn = true;
        hs.amp = amp;
        hiStage->SetSettings(hs);
        CHECK(hiStage->DelaySamples() == 0);
    }
    auto field = std::make_unique<reverbs::DiffuseField>();
    field->Prepare(reverbs::kLivingRoom, 48000.0);
    for (int i = 0; i < 64; ++i)
    {
        double a = 0.0, b = 0.0;
        field->Process(i == 0 ? 1.0 : 0.1, a, b);
    }
    field->Clear();
    double d0 = 0.0, d1 = 0.0;
    field->Process(0.0, d0, d1);
    CHECK(d0 == 0.0 && d1 == 0.0);

    // Regression: switching AmpStage OFF -> ON -> OFF on a live tone has no bypass-boundary click
    // and cab-only mode reports zero oversampler latency.
    {
        auto swStage = std::make_unique<rigs::AmpStage>();
        swStage->Prepare(48000.0, gtrCfg);
        rigs::AmpStageSettings cabOnly;
        cabOnly.on = false;
        cabOnly.cabinetOn = true;
        swStage->SetSettings(cabOnly);
        CHECK(swStage->DelaySamples() == 0);
        rigs::AmpStageSettings off;
        swStage->SetSettings(off);
        swStage->Reset();
        CHECK(swStage->DelaySamples() == 0);

        constexpr int nSeg = 4800;
        std::vector<float> sig(nSeg), l(nSeg), r(nSeg);
        for (int i = 0; i < nSeg; ++i)
            sig[static_cast<std::size_t>(i)] = static_cast<float>(0.5 * std::sin(2.0 * kPi * 220.0 * i / 48000.0));
        swStage->Process(sig.data(), l.data(), r.data(), nSeg);
        float maxSigStep = 0.0f;
        for (int i = 1; i < nSeg; ++i)
            maxSigStep = std::max(maxSigStep, std::fabs(l[static_cast<std::size_t>(i)] - l[static_cast<std::size_t>(i - 1)]));

        rigs::AmpStageSettings on;
        on.on = true;
        on.cabinetOn = true;
        swStage->SetSettings(on);
        CHECK(swStage->DelaySamples() == 11);
        float prevLast = l.back();
        swStage->Process(sig.data(), l.data(), r.data(), nSeg);
        float switchOnStep = std::fabs(l.front() - prevLast);
        for (int i = 1; i < 1024; ++i)
            switchOnStep = std::max(switchOnStep, std::fabs(l[static_cast<std::size_t>(i)] - l[static_cast<std::size_t>(i - 1)]));
        // Measure steady-state wet playing step on the second half (after warmup + fade).
        swStage->Process(sig.data(), l.data(), r.data(), nSeg);
        float wetSigStep = 0.0f;
        for (int i = 1; i < nSeg; ++i)
            wetSigStep = std::max(wetSigStep, std::fabs(l[static_cast<std::size_t>(i)] - l[static_cast<std::size_t>(i - 1)]));

        swStage->SetSettings(off);
        prevLast = l.back();
        swStage->Process(sig.data(), l.data(), r.data(), nSeg);
        float switchOffStep = std::fabs(l.front() - prevLast);
        for (int i = 1; i < 1024; ++i)
            switchOffStep = std::max(switchOffStep, std::fabs(l[static_cast<std::size_t>(i)] - l[static_cast<std::size_t>(i - 1)]));
        const float maxPlayingStep = std::max(maxSigStep, wetSigStep);
        CHECK(switchOnStep <= 1.5f * maxPlayingStep + 1.0e-3f);
        CHECK(switchOffStep <= 1.8f * maxPlayingStep + 1.0e-3f);
    }
}

// The amp and cabinet mix. The amp's half-bands with the amp taken out peak
// where OversamplingDelaySamples says, so the dry part delayed by it lines up
// with the amp; each blend is a straight line between its two parts (the
// cabinet and its microphones are linear); the dry polarity switch acts only
// while its section is on; and a moving blend steps no more than playing does.
void AmpAndCabinetMix()
{
    {
        oversampling::KaiserHalfband2x<6> up, down;
        oversampling::KaiserHalfband2x<4> up2, down2;
        up.Design();
        down.Design();
        up2.Design();
        down2.Design();
        int peak2 = -1, peak4 = -1;
        double best2 = 0.0, best4 = 0.0;
        for (int n = 0; n < 64; ++n)
        {
            double a = 0.0, b = 0.0;
            up.Upsample(n == 0 ? 1.0 : 0.0, a, b);
            const double y = std::fabs(down.Decimate(a, b));
            if (y > best2)
            {
                best2 = y;
                peak2 = n;
            }
        }
        up.Clear();
        down.Clear();
        // The order AmpStage decimates 4x in: two stage-2 outputs per base sample, the second held over.
        double held = 0.0;
        for (int n = 0; n < 64; ++n)
        {
            double m0 = 0.0, m1 = 0.0, q0 = 0.0, q1 = 0.0, q2 = 0.0, q3 = 0.0;
            up.Upsample(n == 0 ? 1.0 : 0.0, m0, m1);
            up2.Upsample(m0, q0, q1);
            up2.Upsample(m1, q2, q3);
            const double s0 = down2.Decimate(q0, q1);
            const double s1 = down2.Decimate(q2, q3);
            const double y = std::fabs(down.Decimate(held, s0));
            held = s1;
            if (y > best4)
            {
                best4 = y;
                peak4 = n;
            }
        }
        CHECK(peak2 == rigs::AmpStage::OversamplingDelaySamples(2));
        CHECK(peak4 == rigs::AmpStage::OversamplingDelaySamples(4));
    }

    constexpr double rate = 48000.0;
    constexpr int n = 14400;
    constexpr int settled = 7200; // past the 80 ms warm-up and the 10 ms fades
    std::vector<float> in(n), inR(n);
    for (int i = 0; i < n; ++i)
    {
        in[static_cast<std::size_t>(i)] = static_cast<float>(0.25 * std::sin(2.0 * kPi * 196.0 * i / rate)
                                                             + 0.12 * std::sin(2.0 * kPi * 659.3 * i / rate));
        inR[static_cast<std::size_t>(i)] = static_cast<float>(0.3 * std::sin(2.0 * kPi * 146.8 * i / rate));
    }
    // Electry's guitar stage, low-CPU mode (its California preamp runs at 2x
    // even at 1x), with the second rig for Double.
    const rigs::AmpStageConfig cfg {0.234, 0.0216, false, 0.08, 0.01, 0.01, 0.04, 40.0,
                                    true, true, true, false, false, true, false, false};
    struct Take
    {
        std::vector<float> l, r;
        int delay = 0;
    };
    const auto render = [&](const rigs::AmpStageSettings& s, bool dual = false) {
        auto stage = std::make_unique<rigs::AmpStage>();
        stage->Prepare(rate, cfg);
        stage->SetSettings(s);
        stage->Reset();
        Take t {std::vector<float>(n), std::vector<float>(n), stage->DelaySamples()};
        if (dual)
            stage->ProcessDual(in.data(), inR.data(), t.l.data(), t.r.data(), n);
        else
            stage->Process(in.data(), t.l.data(), t.r.data(), n);
        return t;
    };
    const auto delayed = [](const std::vector<float>& x, int i, int d) {
        return i >= d ? x[static_cast<std::size_t>(i - d)] : 0.0f;
    };

    // The amp at no share, the cabinet off: the instrument, delayed as the amp
    // is, at the switch's polarity.
    rigs::AmpStageSettings dryOnly;
    dryOnly.on = true;
    dryOnly.ampBlend = 0.0;
    for (const auto& [oversampling, amp, expected] :
         {std::tuple {2, rigs::Amp::HotRod, 11}, std::tuple {4, rigs::Amp::BritishCrunch, 15},
          std::tuple {1, rigs::Amp::CaliforniaLead, 11}, std::tuple {1, rigs::Amp::HotRod, 0}})
    {
        for (const bool invert : {false, true})
        {
            rigs::AmpStageSettings s = dryOnly;
            s.oversampling = oversampling;
            s.amp = amp;
            s.ampDryInvert = invert;
            const Take t = render(s);
            CHECK(t.delay == expected);
            bool exact = true;
            for (int i = 0; i < n; ++i)
                exact = exact && t.l[static_cast<std::size_t>(i)] == (invert ? -1.0f : 1.0f) * delayed(in, i, expected)
                        && t.r[static_cast<std::size_t>(i)] == t.l[static_cast<std::size_t>(i)];
            CHECK(exact);
        }
    }
    {
        rigs::AmpStageSettings s = dryOnly;
        s.oversampling = 2;
        s.doubleMode = true;
        const Take t = render(s, true);
        bool exact = true;
        for (int i = 0; i < n; ++i)
            exact = exact && t.l[static_cast<std::size_t>(i)] == delayed(in, i, 11)
                    && t.r[static_cast<std::size_t>(i)] == delayed(inR, i, 11);
        CHECK(exact);
    }

    // Off, a section's polarity switch does nothing; the cabinet at no share
    // passes what feeds it, at its switch's polarity.
    {
        rigs::AmpStageSettings off;
        off.ampDryInvert = true;
        off.cabDryInvert = true;
        const Take t = render(off);
        rigs::AmpStageSettings cabDry;
        cabDry.cabinetOn = true;
        cabDry.cabBlend = 0.0;
        const Take c = render(cabDry);
        cabDry.cabDryInvert = true;
        const Take ci = render(cabDry);
        bool exact = true;
        for (int i = 0; i < n; ++i)
        {
            const float x = in[static_cast<std::size_t>(i)];
            exact = exact && t.l[static_cast<std::size_t>(i)] == x && c.l[static_cast<std::size_t>(i)] == x
                    && ci.l[static_cast<std::size_t>(i)] == -x;
        }
        CHECK(exact);
    }

    // A share between the ends is the straight line between them, through the
    // cabinet as without it: within 1e-5 of the louder end's peak.
    const auto lineError = [&](const Take& lo, const Take& hi, const Take& mid, double share) {
        double peak = 0.0, worst = 0.0;
        for (int i = settled; i < n; ++i)
        {
            const auto k = static_cast<std::size_t>(i);
            peak = std::max({peak, std::fabs(static_cast<double>(lo.l[k])), std::fabs(static_cast<double>(hi.l[k]))});
            const double line = (1.0 - share) * lo.l[k] + share * hi.l[k];
            worst = std::max(worst, std::fabs(mid.l[k] - line));
        }
        return worst / peak;
    };
    rigs::AmpStageSettings rig;
    rig.on = true;
    rig.cabinetOn = true;
    rig.oversampling = 2;
    rig.controls.channel = 1;
    rig.controls.gain = 0.6;
    rig.room = 0.0;
    for (const bool cabinet : {true, false})
    {
        rigs::AmpStageSettings s = rig;
        s.cabinetOn = cabinet;
        s.ampBlend = 0.0;
        const Take lo = render(s);
        s.ampBlend = 1.0;
        const Take hi = render(s);
        s.ampBlend = 0.3;
        const Take mid = render(s);
        const double e = lineError(lo, hi, mid, 0.3);
        std::printf("Amp mix 0.3 (cabinet %s) off the line by %.2e of peak\n", cabinet ? "on" : "off", e);
        CHECK(e < 1.0e-5);
    }
    {
        rigs::AmpStageSettings s = rig;
        s.cabBlend = 0.0;
        const Take lo = render(s);
        s.cabBlend = 1.0;
        const Take hi = render(s);
        s.cabBlend = 0.6;
        const Take mid = render(s);
        const double e = lineError(lo, hi, mid, 0.6);
        std::printf("Cabinet mix 0.6 off the line by %.2e of peak\n", e);
        CHECK(e < 1.0e-5);
    }
    // Under a dry blend the clean channel's Master gates the dry guitar with
    // the amp: at 0 both are silent, and finite, on one rig and on two. (The
    // dry guitar was divided by the gated scale: NaN at 0.)
    for (const bool dual : {false, true})
    {
        rigs::AmpStageSettings s = rig;
        s.amp = rigs::Amp::HotRod;
        s.controls.channel = 0;
        s.controls.master = 0.0;
        s.doubleMode = dual;
        s.ampBlend = 0.5;
        const Take t = render(s, dual);
        bool finite = true;
        float settledPeak = 0.0f;
        for (int i = 0; i < n; ++i)
        {
            const auto k = static_cast<std::size_t>(i);
            finite = finite && std::isfinite(t.l[k]) && std::isfinite(t.r[k]);
            if (i >= settled)
                settledPeak = std::max({settledPeak, std::fabs(t.l[k]), std::fabs(t.r[k])});
        }
        std::printf("Master 0, amp mix 0.5 (%s): finite %d, settled peak %.2e\n", dual ? "Double" : "one rig",
                    finite ? 1 : 0, static_cast<double>(settledPeak));
        CHECK(finite && settledPeak == 0.0f);
    }
    // Master raised from 0 and from 0.01 to 0.5 under the blend: the dry
    // guitar comes up with the amp, within 6 dB of the blend's settled peak
    // (the two parts settle into their cancellation over the slew; Master
    // 0.5 to 0.05 rises 8 dB over its start in 0.28.0 too). It rose 39 dB
    // from 0.01 when the dry guitar was divided by the gated scale.
    for (const double from : {0.0, 0.01})
    {
        rigs::AmpStageSettings s = rig;
        s.amp = rigs::Amp::HotRod;
        s.controls.channel = 0;
        s.controls.master = from;
        s.ampBlend = 0.5;
        auto stage = std::make_unique<rigs::AmpStage>();
        stage->Prepare(rate, cfg);
        stage->SetSettings(s);
        stage->Reset();
        std::vector<float> l(n), r(n);
        const int half = n / 2;
        stage->Process(in.data(), l.data(), r.data(), half);
        s.controls.master = 0.5;
        stage->SetSettings(s);
        stage->Process(in.data() + half, l.data() + half, r.data() + half, n - half);
        float rising = 0.0f, after = 0.0f;
        for (int i = half; i < n; ++i)
        {
            const float a = std::fabs(l[static_cast<std::size_t>(i)]);
            (i < half + 2400 ? rising : after) = std::max(i < half + 2400 ? rising : after, a);
        }
        std::printf("Master %.2f -> 0.5 under amp mix 0.5: peak %.4f rising, %.4f settled\n", from,
                    static_cast<double>(rising), static_cast<double>(after));
        CHECK(std::isfinite(rising) && rising <= 2.0f * after);
    }

    // Each mix swept from end to end on a live tone, and each polarity
    // switch flipped mid-blend: no step beyond 1.5 times playing's largest at
    // either end (as the bypass switch above).
    const auto largestStep = [](const std::vector<float>& x, int from, int to) {
        float step = 0.0f;
        for (int i = std::max(from, 1); i < to; ++i)
            step = std::max(step, std::fabs(x[static_cast<std::size_t>(i)] - x[static_cast<std::size_t>(i - 1)]));
        return step;
    };
    struct Move
    {
        const char* what;
        rigs::AmpStageSettings from, to;
    };
    rigs::AmpStageSettings blend = rig;
    blend.ampBlend = 0.5;
    blend.cabBlend = 0.5;
    rigs::AmpStageSettings ampOff = rig, cabOff = rig, ampInv = blend, cabInv = blend;
    ampOff.ampBlend = 0.0;
    cabOff.cabBlend = 0.0;
    ampInv.ampDryInvert = true;
    cabInv.cabDryInvert = true;
    // A metre away, a cold cone's first impulse reaches the microphones
    // some 3 ms into the fade. Check that wake on one amp and on two.
    rigs::AmpStageSettings far = rig;
    far.amp = rigs::Amp::CaliforniaLead;
    far.controls.channel = 0;
    for (auto& mic : far.mics)
        mic.distance = 1.0;
    auto bypassAmp = far;
    bypassAmp.on = false;
    auto direct = far;
    direct.cabinetOn = false;
    auto farPair = far, directPair = direct;
    farPair.doubleMode = directPair.doubleMode = true;
    for (const Move& m : {Move {"amp mix 1 -> 0", rig, ampOff}, Move {"cabinet mix 1 -> 0", rig, cabOff},
                          Move {"amp dry polarity", blend, ampInv}, Move {"cabinet dry polarity", blend, cabInv},
                          Move {"far cabinet on", direct, far}, Move {"far cabinets on", directPair, farPair},
                          Move {"far amp off", far, bypassAmp}})
    {
        auto stage = std::make_unique<rigs::AmpStage>();
        stage->Prepare(rate, cfg);
        stage->SetSettings(m.from);
        stage->Reset();
        std::vector<float> l(n), r(n);
        const int half = n / 2;
        const auto run = [&](int at, int count) {
            if (m.from.doubleMode)
                stage->ProcessDual(in.data() + at, inR.data() + at, l.data() + at, r.data() + at, count);
            else
                stage->Process(in.data() + at, l.data() + at, r.data() + at, count);
        };
        run(0, half);
        stage->SetSettings(m.to);
        run(half, n - half);
        const float before = largestStep(l, settled - 2400, half);
        const float moving = largestStep(l, half, half + 960);
        const float after = largestStep(l, n - 2400, n);
        std::printf("%s: step %.4f moving, %.4f / %.4f playing\n", m.what, moving, before, after);
        CHECK(moving <= 1.5f * std::max(before, after));
    }
}

// Bypassing the cabinet must fade its output, keeping both parts of the
// amp blend on the cone until the cabinet has left the mix. A step at the
// cone becomes a loud impulse at the microphones a few samples later.
void CabinetBypassPreservesAmpBlend(int factor)
{
    constexpr int start = 6400, fade = 480, n = start + fade + 64;
    std::vector<float> in(n), inR(n);
    for (int i = 0; i < n; ++i)
    {
        in[static_cast<std::size_t>(i)] = static_cast<float>(0.7 * std::sin(2.0 * kPi * 131.0 * i / kRoomRate));
        inR[static_cast<std::size_t>(i)] = static_cast<float>(0.5 * std::sin(2.0 * kPi * 196.0 * i / kRoomRate));
    }
    rigs::AmpStageConfig cfg;
    cfg.enableDualMono = true;
    cfg.fastPowerAmp = cfg.hybridPowerAmpRate = cfg.adaptiveLeadPreamp = true;
    cfg.buildBassAmps = false;
    auto stage = std::make_unique<rigs::AmpStage>();
    stage->Prepare(kRoomRate, cfg);
    for (const bool dual : {false, true})
        for (const double blend : {0.0, 0.5, 1.0})
        {
            const auto render = [&](bool cabinet, bool bypass) {
                rigs::AmpStageSettings s;
                s.on = true;
                s.amp = rigs::Amp::CaliforniaLead;
                s.oversampling = factor;
                s.ampBlend = blend;
                s.doubleMode = dual;
                s.cabinetOn = cabinet;
                s.room = 0.0;
                stage->SetSettings(s);
                stage->Reset();
                std::array<std::vector<float>, 2> out {std::vector<float>(n), std::vector<float>(n)};
                const auto run = [&](int at, int count) {
                    if (dual)
                        stage->ProcessDual(in.data() + at, inR.data() + at, out[0].data() + at, out[1].data() + at, count);
                    else
                        stage->Process(in.data() + at, out[0].data() + at, out[1].data() + at, count);
                };
                run(0, start);
                if (bypass)
                {
                    s.cabinetOn = false;
                    stage->SetSettings(s);
                }
                run(start, n - start);
                return out;
            };
            const auto wet = render(true, false);
            const auto dry = render(false, false);
            const auto move = render(true, true);
            double peak = 0.0, worst = 0.0;
            for (std::size_t ch = 0; ch < 2; ++ch)
                for (int i = start; i < n; ++i)
                {
                    const auto k = static_cast<std::size_t>(i);
                    const double f = std::min(1.0, static_cast<double>(i - start + 1) / fade);
                    const double expected = (1.0 - f) * wet[ch][k] + f * dry[ch][k];
                    peak = std::max(peak, std::fabs(expected));
                    worst = std::max(worst, std::fabs(move[ch][k] - expected));
                }
            std::printf("Cab bypass %dx amp mix %.1f dual %d: line error %.3e\n",
                        factor, blend, dual, worst / peak);
            CHECK(peak > 0.0 && worst < 1.0e-5 * peak);
        }
}

// Interrupt the amp warm-up twice. The amp has not yet joined the mix,
// so the only change we should hear is the reversible dry alignment fade.
void AmpBypassReversesDryAlignment()
{
    constexpr int n = 1408;
    std::array<float, n> in {}, inR {}, l {}, r {};
    for (int i = 0; i < n; ++i)
    {
        const auto k = static_cast<std::size_t>(i);
        in[k] = static_cast<float>(0.7 * std::sin(2.0 * kPi * 658.2 * i / kRoomRate));
        inR[k] = static_cast<float>(0.7 * std::sin(2.0 * kPi * 523.0 * i / kRoomRate));
    }
    rigs::AmpStageConfig cfg;
    cfg.enableDualMono = true;
    cfg.fastPowerAmp = cfg.hybridPowerAmpRate = true;
    cfg.buildBassAmps = false;
    auto stage = std::make_unique<rigs::AmpStage>();
    stage->Prepare(kRoomRate, cfg);
    for (const bool dual : {false, true})
        for (const double blend : {0.0, 0.5, 1.0})
        {
            rigs::AmpStageSettings s;
            s.doubleMode = dual;
            s.ampBlend = blend;
            s.oversampling = 2;
            stage->SetSettings(s);
            stage->Reset();
            int progress = 0;
            double worst = 0.0;
            for (int at = 0; at < n; at += 32)
            {
                s.on = (at >= 128 && at < 480) || (at >= 672 && at < 768);
                stage->SetSettings(s);
                if (dual)
                    stage->ProcessDual(in.data() + at, inR.data() + at, l.data() + at, r.data() + at, 32);
                else
                    stage->Process(in.data() + at, l.data() + at, r.data() + at, 32);
                for (int i = at; i < at + 32; ++i)
                {
                    progress = std::clamp(progress + (s.on ? 1 : -1), 0, 480);
                    const double mix = blend == 1.0 ? 0.0 : static_cast<double>(progress) / 480.0;
                    const auto k = static_cast<std::size_t>(i);
                    const auto expected = [&](const auto& x) {
                        return (1.0 - mix) * x[k] + mix * (k >= 11 ? x[k - 11] : 0.0);
                    };
                    worst = std::max(worst, std::fabs(l[k] - expected(in)));
                    worst = std::max(worst, std::fabs(r[k] - expected(dual ? inR : in)));
                }
            }
            CHECK(worst < 1.0e-6);
        }
}

// Restore the amp 352 samples into the 480-sample fade, with a live
// cabinet. A kink in the cone velocity reaches the mic as a pressure pulse.
void LiveAmpReversal()
{
    constexpr int turn = 6400, n = turn + 1536;
    std::vector<float> in(n), l(n), r(n);
    for (int i = 0; i < n; ++i)
        in[static_cast<std::size_t>(i)] = static_cast<float>(
            0.7 * std::sin(2.0 * kPi * 658.2 * (i - turn) / kRoomRate + 0.45));
    const rigs::AmpStageConfig cfg {0.234, 0.0216, false, 0.08, 0.01, 0.01, 0.04, 40.0,
                                    true, true, true, false, false, true, false, false};
    auto stage = std::make_unique<rigs::AmpStage>();
    stage->Prepare(kRoomRate, cfg);
    for (const bool dual : {false, true})
    {
        rigs::AmpStageSettings s;
        s.on = s.cabinetOn = true;
        s.doubleMode = dual;
        s.amp = rigs::Amp::CaliforniaLead;
        s.oversampling = 1;
        s.room = 0.0;
        for (auto& mic : s.mics)
            mic = {true, 5, 0.0, 0.03, 0.0, 1.0, mic.pan, false};
        stage->SetSettings(s);
        stage->Reset();
        const auto run = [&](int at, int count) {
            if (dual)
                stage->ProcessDual(in.data() + at, in.data() + at, l.data() + at, r.data() + at, count);
            else
                stage->Process(in.data() + at, l.data() + at, r.data() + at, count);
        };
        run(0, turn - 352);
        s.on = false;
        stage->SetSettings(s);
        run(turn - 352, 352);
        s.on = true;
        stage->SetSettings(s);
        run(turn, n - turn);
        for (const auto* x : {&l, &r})
        {
            double playing = 0.0, switching = 0.0;
            for (std::size_t i = turn - 192; i < turn + 192; ++i)
            {
                double& peak = i < turn ? playing : switching;
                peak = std::max(peak, std::fabs(static_cast<double>((*x)[i] - (*x)[i - 1])));
            }
            std::printf("Live amp reversal: step %.3g vs %.3g\n", switching, playing);
            CHECK(playing > 0.0 && switching <= 1.5 * playing);
        }
    }
}

// A dry note can finish in the very batch that accepts a queued rate
// change. Each supported rate must already own a settled circuit. The
// options live with the circuit, so their identities check reuse without
// a timing threshold that would vary with CI load or sanitizers.
void ReusePreparedAmpRates()
{
    for (const bool bass : {false, true})
    {
        rigs::AmpStageConfig config;
        config.buildBassAmps = bass;
        config.fastPowerAmp = config.hybridPowerAmpRate = config.adaptiveLeadPreamp = !bass;
        config.enableDualMono = !bass;
        config.useCaptureRoom = true;
        auto stage = std::make_unique<rigs::AmpStage>();
        rigs::AmpStageSettings s;
        s.amp = bass ? rigs::Amp::BassTubeStudio : rigs::Amp::CaliforniaLead;
        s.cabinet = bass ? rigs::Cabinet::Bass115 : rigs::Cabinet::Modern412;
        s.oversampling = 4;
        stage->SetSettings(s);
        for (const double rate : {48000.0, 192000.0, 96000.0})
        {
            stage->Prepare(rate, config);
            const rigs::AmpRigOptions* used[5] {};
            for (const int requested : {4, 1, 2, 4, 2, 1})
            {
                s.on = s.cabinetOn = false;
                s.oversampling = requested;
                stage->SetSettings(s);
                const int f = rigs::AmpStage::ResolveOversampling(requested, rate);
                const auto* active = &stage->Rig().Options();
                if (used[f])
                    CHECK(used[f] == active);
                for (int other : {1, 2, 4})
                    if (other != f)
                        CHECK(used[other] != active);
                used[f] = active;
                CHECK(active->adaptiveLeadOnlyPreamp == (!bass && f == 1 && rate < 88200.0));
                CHECK(stage->DelaySamples() == 0);

                // Revisit a previously sounding bank after changing its load.
                // A stale cabinet or a resumed tail would break a silent reset.
                s.on = s.cabinetOn = true;
                s.doubleMode = !bass;
                s.cabinet = bass ? (f == 1 ? rigs::Cabinet::Bass115 : rigs::Cabinet::Bass810)
                                 : (f == 1 ? rigs::Cabinet::OpenCombo : rigs::Cabinet::Modern412);
                stage->SetSettings(s);
                CHECK(stage->Rig().ActiveCabinet() == s.cabinet);
                float left[64] {}, right[64] {}, input[64] {0.5f};
                if (bass)
                    stage->Process(input, left, right, 64);
                else
                    stage->ProcessDual(input, input, left, right, 64);
                for (int i = 0; i < 64; ++i)
                    CHECK(std::isfinite(left[i]) && std::isfinite(right[i]));
                s.on = s.cabinetOn = false;
                stage->SetSettings(s);
                stage->Reset();
            }
        }
    }
}

void SelectableOversamplingModes()
{
    CHECK(rigs::AmpStage::ResolveOversampling(0, 48000.0) == 2);
    CHECK(rigs::AmpStage::ResolveOversampling(0, 96000.0) == 1);
    CHECK(rigs::AmpStage::ResolveOversampling(1, 48000.0) == 1);
    CHECK(rigs::AmpStage::ResolveOversampling(2, 48000.0) == 2);
    CHECK(rigs::AmpStage::ResolveOversampling(4, 48000.0) == 4);
    CHECK(rigs::AmpStage::ResolveOversampling(4, 96000.0) == 4);
    CHECK(rigs::AmpStage::ResolveOversampling(4, 192000.0) == 2);
    CHECK(rigs::AmpStage::OversamplingDelaySamples(1) == 0);
    CHECK(rigs::AmpStage::OversamplingDelaySamples(2) == 11);
    CHECK(rigs::AmpStage::OversamplingDelaySamples(4) == 15);

    const rigs::AmpStageConfig gtrCfg {0.234, 0.0216, false, 0.0, 0.001, 0.010, 0.04, 40.0};
    for (const double hostRate : {44100.0, 48000.0, 96000.0, 192000.0})
    {
        auto stage = std::make_unique<rigs::AmpStage>();
        stage->Prepare(hostRate, gtrCfg);
        for (const int reqOs : {1, 2, 4, 1})
        {
            rigs::AmpStageSettings st;
            st.on = true;
            st.cabinetOn = true;
            st.amp = rigs::Amp::BritishCrunch;
            st.oversampling = reqOs;
            stage->SetSettings(st);
            const int eff = rigs::AmpStage::ResolveOversampling(reqOs, hostRate);
            CHECK(stage->DelaySamples() == rigs::AmpStage::OversamplingDelaySamples(eff));
            double rms = 0.0;
            for (int n = 0; n < 512; ++n)
            {
                const float x = static_cast<float>(0.25 * std::sin(2.0 * kPi * 220.0 * n / hostRate));
                float l = 0.0f, r = 0.0f;
                stage->Process(&x, &l, &r, 1);
                CHECK(std::isfinite(l) && std::isfinite(r));
                if (n >= 256)
                    rms += l * l;
            }
            CHECK(rms > 0.0);
        }
    }

    // Verify 1x, 2x, 4x halfband filter chain group delay on direct out at 48 kHz (0, 11, 15 samples)
    {
        constexpr int kLen = 64;
        for (const auto& [osReq, expectedPeak] : std::array<std::pair<int, int>, 3> {{{1, 0}, {2, 11}, {4, 15}}})
        {
            auto stage = std::make_unique<rigs::AmpStage>();
            const rigs::AmpStageConfig directCfg {0.25, 1.0, false, 0.0, 0.0001, 0.010, 1.0, 1.0};
            stage->Prepare(48000.0, directCfg);
            rigs::AmpStageSettings st;
            st.on = true;
            st.cabinetOn = false;
            st.amp = rigs::Amp::HotRod;
            st.controls.channel = 0;
            st.controls.gain = 0.5;
            st.controls.master = 0.5;
            st.oversampling = osReq;
            stage->SetSettings(st);
            CHECK(stage->DelaySamples() == expectedPeak);
            // Warm up fade past mixStep so ampMix == 1.0 before sending impulse
            for (int i = 0; i < 64; ++i)
            {
                float z = 0.0f, l = 0.0f, r = 0.0f;
                stage->Process(&z, &l, &r, 1);
            }
            int peakIdx = -1;
            float peakVal = 0.0f;
            for (int i = 0; i < kLen; ++i)
            {
                const float x = (i == 0) ? 0.2f : 0.0f;
                float l = 0.0f, r = 0.0f;
                stage->Process(&x, &l, &r, 1);
                CHECK(std::isfinite(l));
                if (std::fabs(l) > peakVal)
                {
                    peakVal = std::fabs(l);
                    peakIdx = i;
                }
            }
            // PowerAmp + cabinet load shifts phase slightly (<= 2 samples) for circuit paths; verify close bounds
            CHECK(peakVal > 0.0f && peakIdx >= expectedPeak && peakIdx <= expectedPeak + 2);
        }
    }
}

void LowCpuHybridAndAdaptiveLeadModes()
{
    static_assert(alignof(rigs::AmpRig) <= 8, "Rack heap alignment");
    static_assert(alignof(rigs::AmpStage) <= 8, "Rack heap alignment");

    const rigs::AmpStageConfig pCfg {0.234, 0.0216, false, 0.0, 0.002, 0.010, 0.04, 40.0, true, true, true};
    auto stage = std::make_unique<rigs::AmpStage>();
    stage->Prepare(48000.0, pCfg);
    CHECK(stage->Rig().GuitarPowerAmpMode() == amps::PowerAmpMode::FastImplicit);
    CHECK(stage->Rig().Options().powerAmpAtRoomRate);
    {
        rigs::AmpStageSettings initOs;
        initOs.oversampling = 1;
        stage->SetSettings(initOs);
        CHECK(stage->Rig().Options().adaptiveLeadOnlyPreamp);
    }

    // At 48 kHz + 1x: CaliforniaLead gets 2x (11 delay), HotRod & BritishCrunch get 1x (0 delay).
    // At 2x / 4x: all 3 guitar amps get 11 / 15 delay.
    for (int os : {1, 2, 4})
    {
        for (auto amp : {rigs::Amp::HotRod, rigs::Amp::BritishCrunch, rigs::Amp::CaliforniaLead})
        {
            rigs::AmpStageSettings s;
            s.on = true;
            s.cabinetOn = true;
            s.amp = amp;
            s.oversampling = os;
            stage->SetSettings(s);
            const int expected = (os == 1) ? (amp == rigs::Amp::CaliforniaLead ? 11 : 0)
                                           : (os == 2 ? 11 : 15);
            CHECK(stage->DelaySamples() == expected);
        }
    }

    // At 96 kHz + 1x: all 3 guitar amps run at 1x (0 delay).
    stage->Prepare(96000.0, pCfg);
    for (auto amp : {rigs::Amp::HotRod, rigs::Amp::BritishCrunch, rigs::Amp::CaliforniaLead})
    {
        rigs::AmpStageSettings s;
        s.on = true;
        s.cabinetOn = true;
        s.amp = amp;
        s.oversampling = 1;
        stage->SetSettings(s);
        CHECK(stage->DelaySamples() == 0);
    }

    // Direct-out impulse peak latency in P mode at 48 kHz: 0/11/15 for HotRod (1x/2x/4x) and 11 for CalLead at 1x.
    {
        const rigs::AmpStageConfig directPCfg {0.25, 1.0, false, 0.0, 0.0001, 0.010, 1.0, 1.0, true, true, true};
        struct Case { rigs::Amp amp; int os; int expected; };
        const Case cases[] = {
            {rigs::Amp::HotRod, 1, 0},
            {rigs::Amp::HotRod, 2, 11},
            {rigs::Amp::HotRod, 4, 15},
            {rigs::Amp::CaliforniaLead, 1, 11},
        };
        for (const auto& tc : cases)
        {
            auto s = std::make_unique<rigs::AmpStage>();
            s->Prepare(48000.0, directPCfg);
            rigs::AmpStageSettings st;
            st.on = true;
            st.cabinetOn = false;
            st.amp = tc.amp;
            st.oversampling = tc.os;
            s->SetSettings(st);
            CHECK(s->DelaySamples() == tc.expected);
            for (int i = 0; i < 64; ++i)
            {
                float z = 0.0f, l = 0.0f, r = 0.0f;
                s->Process(&z, &l, &r, 1);
            }
            int peakIdx = -1;
            float peakVal = 0.0f;
            for (int i = 0; i < 64; ++i)
            {
                const float x = (i == 0) ? 0.2f : 0.0f;
                float l = 0.0f, r = 0.0f;
                s->Process(&x, &l, &r, 1);
                CHECK(std::isfinite(l));
                if (std::fabs(l) > peakVal)
                {
                    peakVal = std::fabs(l);
                    peakIdx = i;
                }
            }
            CHECK(peakVal > 0.0f && peakIdx >= tc.expected && peakIdx <= tc.expected + 2);
        }
    }

    // Live click-free switching HotRod -> CaliforniaLead -> BritishCrunch -> HotRod at 1x (48 kHz) + NaN recovery.
    // Low gain exposes pressure steps that a clipped waveform can hide.
    for (double gain : {0.2, 0.7})
    {
        auto sw = std::make_unique<rigs::AmpStage>();
        sw->Prepare(48000.0, pCfg);
        rigs::AmpStageSettings s;
        s.on = true;
        s.cabinetOn = true;
        s.oversampling = 1;
        s.controls = {1, gain, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5};
        s.amp = rigs::Amp::HotRod;
        sw->SetSettings(s);
        sw->Reset();
        float prev = 0.0f, switchJump = 0.0f, steadyJump = 0.0f;
        int phaseIdx = 0;
        const auto runSeg = [&](rigs::Amp targetAmp, bool measureSwitch) {
            s.amp = targetAmp;
            sw->SetSettings(s);
            for (int i = 0; i < 4800; ++i, ++phaseIdx)
            {
                const float x = static_cast<float>(0.25 * std::sin(2.0 * kPi * 196.0 * phaseIdx / 48000.0));
                float l = 0.0f, r = 0.0f;
                sw->Process(&x, &l, &r, 1);
                CHECK(std::isfinite(l) && std::isfinite(r));
                const float diff = std::fabs(l - prev);
                if (measureSwitch && i < 3600)
                    switchJump = std::max(switchJump, diff);
                else if (i >= 3600)
                    steadyJump = std::max(steadyJump, diff);
                prev = l;
            }
        };
        runSeg(rigs::Amp::HotRod, false);
        runSeg(rigs::Amp::CaliforniaLead, true);
        runSeg(rigs::Amp::BritishCrunch, true);
        runSeg(rigs::Amp::HotRod, true);
        CHECK(switchJump <= 2.0f * steadyJump + 1.0e-3f && steadyJump > 1.0e-3f);
        for (int i = 0; i < 1024; ++i, ++phaseIdx)
        {
            const float x = (i == 100) ? std::numeric_limits<float>::quiet_NaN()
                                       : static_cast<float>(0.25 * std::sin(2.0 * kPi * 196.0 * phaseIdx / 48000.0));
            float l = 0.0f, r = 0.0f;
            sw->Process(&x, &l, &r, 1);
            CHECK(std::isfinite(l) && std::isfinite(r));
        }
    }

    // Full-quality config explicitly keeps FullCircuit and uniform rate.
    {
        const rigs::AmpStageConfig fullCfg {0.234, 0.0216, false, 0.0, 0.002, 0.010, 0.04, 40.0, false, false, false};
        auto fullStage = std::make_unique<rigs::AmpStage>();
        fullStage->Prepare(48000.0, fullCfg);
        CHECK(fullStage->Rig().GuitarPowerAmpMode() == amps::PowerAmpMode::FullCircuit);
        CHECK(!fullStage->Rig().Options().powerAmpAtRoomRate);
        rigs::AmpStageSettings s;
        s.on = true;
        s.cabinetOn = true;
        s.amp = rigs::Amp::CaliforniaLead;
        s.oversampling = 1;
        fullStage->SetSettings(s);
        CHECK(fullStage->DelaySamples() == 0);
        double rms = 0.0;
        for (int n = 0; n < 2400; ++n)
        {
            const float x = static_cast<float>(0.25 * std::sin(2.0 * kPi * 220.0 * n / 48000.0));
            float l = 0.0f, r = 0.0f;
            fullStage->Process(&x, &l, &r, 1);
            CHECK(std::isfinite(l) && std::isfinite(r));
            if (n >= 1200)
                rms += l * l;
        }
        CHECK(std::sqrt(rms / 1200) > 0.01);
    }
    std::printf("AmpStage P-mode adaptive lead, FullCircuit toggle, and NaN recovery verified\n");
}

// Measure the speaker terminals so the cab and the mic cannot mask a
// drive control that runs out of range. Reject a flat last third, an
// abrupt switch to clipping or a collapse in output at maximum gain.
void DriveProgression()
{
    using rigs::Amp;
    using rigs::Cabinet;
    auto rig = std::make_unique<AmpRig>();
    rig->Prepare(48000, 48000, {amps::PowerAmpMode::FastImplicit, true, true, true});
    struct Head { Amp amp; Cabinet cab; bool bass; };
    for (Head head : {Head {Amp::HotRod, Cabinet::OpenCombo, false},
                      Head {Amp::BritishCrunch, Cabinet::Classic412, false},
                      Head {Amp::CaliforniaLead, Cabinet::Modern412, false},
                      Head {Amp::BassTubeStudio, Cabinet::Bass115, true},
                      Head {Amp::BassRockStack, Cabinet::Bass810, true},
                      Head {Amp::BassSolidPunch, Cabinet::Bass410, true}})
    {
        const double volts = head.bass ? 0.27 : 0.13;
        const int period = head.bass ? 480 : 240;
        for (int channel : {1, 2})
        {
            double previous = -100.0, first = 0.0, peak = 0.0;
            for (double gain : {0.1, 0.3, 0.5, 0.7, 1.0})
            {
                rig->SnapState(head.amp, {channel, gain, 0.5, 0.5, 0.5, 0.5, 0.60, 0.5}, head.cab);
                rig->Reset();
                constexpr int samples = 6 * 480;
                std::complex<double> fundamental {};
                double sum = 0.0, squares = 0.0;
                for (int n = -16 * 480; n < samples; ++n)
                {
                    const double ph = 2.0 * kPi * n / period;
                    double v = 0.0;
                    rig->ProcessAmp(volts * std::sin(ph), &v);
                    if (n < 0)
                        continue;
                    sum += v;
                    squares += v * v;
                    fundamental += v * std::polar(1.0, -ph);
                }
                const double power = (squares - sum * sum / samples) / samples;
                const double f = 2.0 * std::norm(fundamental) / (samples * samples);
                CHECK(f > 1e-8 && power > f);
                const double db = 10.0 * std::log10((power - f) / f);
                if (gain == 0.1)
                    first = db;
                CHECK(db > previous + 0.2);
                previous = db;
                peak = std::max(peak, power);
                CHECK(power > 0.5 * peak);
            }
            CHECK(previous - first > 5.0);
            CHECK(previous > (channel == 1 ? -15.0 : -9.0));
        }
    }
}

// At high gain the cascaded stages used to clip the tail of a muted
// eighth as hard as its attack. Probe at the speaker, without a cab,
// playing three identical bursts without resetting between attacks.
void DistortionRecoversBetweenStrokes()
{
    using rigs::Amp;
    auto rig = std::make_unique<AmpRig>();
    for (int rate : {48000, 96000})
    {
        rig->Prepare(rate, rate, {amps::PowerAmpMode::FastImplicit, true, true, true});
        for (Amp amp : {Amp::HotRod, Amp::BritishCrunch, Amp::CaliforniaLead})
        {
            for (double gain : {0.90, 1.0})
            {
                rig->SnapState(amp, {2, gain, 0.85, 0.15, 0.6, 0.8, 0.69, 0.5}, rigs::Cabinet::Modern412);
                rig->Reset();
                double first = 0.0;
                for (int hit = 0; hit < 3; ++hit)
                {
                    double strike = 0.0, body = 0.0, tail = 0.0;
                    for (int n = 0; n < rate * 150 / 1000; ++n)
                    {
                        const double t = static_cast<double>(n) / rate;
                        const double phase = 2.0 * kPi * 100.0 * t;
                        const double env = std::exp(-std::max(0.0, t - 0.035) * 32.0);
                        double v = 0.0;
                        rig->ProcessAmp(0.18 * env * (std::sin(phase) + 0.4 * std::sin(2.0 * phase)), &v);
                        if (t >= 0.010 && t < 0.040)
                            strike += v * v;
                        if (t >= 0.045 && t < 0.075)
                            body += v * v;
                        if (t >= 0.120)
                            tail += v * v;
                    }
                    if (hit == 0)
                        first = strike;
                    // Equal 30 ms windows. Keep the driven body within 2 dB
                    // and recover at least 3.5 dB without hard muting.
                    CHECK(strike > 0.75 * first && strike < 1.25 * first);
                    CHECK(body > 0.63 * strike);
                    CHECK(tail > 0.01 * strike && tail < 0.45 * strike);
                }
            }
        }
    }
    // High-crest 1.5 ms pick spike in front of a palm-muted chug must not falsely
    // latch RecoverDrive and duck the following 30-60 ms chug body.
    for (int rate : {48000, 96000})
    {
        rig->Prepare(rate, rate, {amps::PowerAmpMode::FastImplicit, true, true, true});
        rig->SnapState(Amp::CaliforniaLead, {2, 0.85, 0.62, 0.22, 0.64, 0.66, 0.66, 0.5}, rigs::Cabinet::Modern412);
        auto runCase = [&](bool withSpike) {
            rig->Reset();
            double body = 0.0, tail = 0.0;
            for (int n = 0; n < rate * 160 / 1000; ++n)
            {
                const double t = static_cast<double>(n) / rate;
                const double phase = 2.0 * kPi * 82.4 * t;
                const double bodyEnv = std::exp(-std::max(0.0, t - 0.025) * 32.0);
                const double spike = (withSpike && t < 0.002)
                    ? 1.15 * std::sin(2.0 * kPi * 1200.0 * t)
                    : 0.0;
                const double x = spike + 0.14 * bodyEnv * (std::sin(phase) + 0.7 * std::sin(2.0 * phase));
                double v = 0.0;
                rig->ProcessAmp(x, &v);
                if (t >= 0.025 && t < 0.060)
                    body += v * v;
                if (t >= 0.125)
                    tail += v * v;
            }
            return std::pair<double, double> {body, tail};
        };
        const auto clean = runCase(false);
        const auto spiked = runCase(true);
        std::printf("RecoverDrive spike %d Hz: body clean=%.4f spiked=%.4f, tail spiked/body=%.3f\n",
                    rate, clean.first, spiked.first, spiked.second / (spiked.first + 1e-20));
        CHECK(spiked.first > 0.75 * clean.first);
        CHECK(spiked.second < 0.35 * spiked.first);
    }
}

void CleanHeadroomAndDriveDistinction()
{
    const rigs::AmpStageConfig cfg {0.234, 0.0216, false, 0.0, 0.002, 0.002, 0.04, 40.0, true, true, true, false};
    auto stage = std::make_unique<rigs::AmpStage>();
    stage->Prepare(48000.0, cfg);

    auto measureThdAndRms = [&](rigs::Amp amp, int ch, double gain, double master, double inputAmp, double& outRms) {
        rigs::AmpStageSettings s;
        s.on = true;
        s.cabinetOn = true;
        s.oversampling = 1;
        s.room = 0.0;
        s.amp = amp;
        s.cabinet = (amp == rigs::Amp::HotRod) ? rigs::Cabinet::OpenCombo
                  : (amp == rigs::Amp::BritishCrunch ? rigs::Cabinet::Classic412 : rigs::Cabinet::Modern412);
        s.controls = {ch, gain, 0.5, 0.5, 0.5, 0.5, master, 0.5};
        stage->SetSettings(s);
        stage->Reset();
        const int period = 240; // 200 Hz at 48 kHz
        const int settle = 40 * period;
        const int measure = 16 * period;
        std::complex<double> fund = 0.0;
        double sum = 0.0, sq = 0.0;
        for (int n = 0; n < settle + measure; ++n)
        {
            const double ph = 2.0 * kPi * n / period;
            const float x = static_cast<float>(inputAmp * std::sin(ph));
            float l = 0.0f, r = 0.0f;
            stage->Process(&x, &l, &r, 1);
            CHECK(std::isfinite(l) && std::isfinite(r));
            if (n >= settle)
            {
                const double y = 0.5 * (l + r);
                fund += y * std::polar(1.0, -ph);
                sum += y;
                sq += y * y;
            }
        }
        const double mean = sum / measure;
        const double totalRms = std::sqrt(std::fmax(sq / measure - mean * mean, 0.0));
        const double fundRms = std::abs(fund) * 2.0 / measure / std::sqrt(2.0);
        outRms = totalRms;
        return std::sqrt(std::fmax(totalRms * totalRms - fundRms * fundRms, 0.0)) / std::fmax(fundRms, 1.0e-12);
    };

    for (auto amp : {rigs::Amp::HotRod, rigs::Amp::BritishCrunch, rigs::Amp::CaliforniaLead})
    {
        // Gain == 0 is identically silent across Clean, Overdrive, and Distortion;
        // gain == 0.03 ramps smoothly into audible signal on all 3 channels.
        for (int ch : {0, 1, 2})
        {
            double r0 = 0.0, rSmall = 0.0;
            (void)measureThdAndRms(amp, ch, 0.0, 0.60, 0.85, r0);
            (void)measureThdAndRms(amp, ch, 0.03, 0.60, 0.85, rSmall);
            CHECK(r0 < 1.0e-6);
            CHECK(rSmall > 1.0e-4);
        }

        // Strict clean headroom on strong chord peaks (~0.35 V into amp -> inputAmp = 1.5)
        // at both 0.50 and 0.85 master, with organic tube breakup >= 0.90.
        for (double master : {0.50, 0.85})
        {
            double r20 = 0.0, r50 = 0.0, r70 = 0.0, r95 = 0.0;
            const double thd20 = measureThdAndRms(amp, 0, 0.20, master, 1.50, r20);
            const double thd50 = measureThdAndRms(amp, 0, 0.50, master, 1.50, r50);
            const double thd70 = measureThdAndRms(amp, 0, 0.70, master, 1.50, r70);
            const double thd95 = measureThdAndRms(amp, 0, 0.95, master, 1.50, r95);
            std::printf("Amp %d mstr=%.2f Clean THD(20/50/70/95%%)=%.2f/%.2f/%.2f/%.2f%%\n",
                        static_cast<int>(amp), master, 100.0 * thd20, 100.0 * thd50, 100.0 * thd70, 100.0 * thd95);
            CHECK(thd20 < 0.005);
            CHECK(thd50 < 0.025);
            CHECK(thd70 < 0.045);
            CHECK(thd95 > 0.05 && thd95 > 2.5 * thd50);
        }

        double r50 = 0.0, rOd = 0.0, rDist = 0.0;
        const double thd50 = measureThdAndRms(amp, 0, 0.50, 0.50, 0.85, r50);
        const double thdOd = measureThdAndRms(amp, 1, 0.50, 0.50, 0.85, rOd);
        const double thdDist = measureThdAndRms(amp, 2, 0.50, 0.50, 0.85, rDist);
        CHECK(thd50 < thdOd && thdDist > 1.25 * thdOd);
    }
}

void AmpStageCaptureRoomMode()
{
    static_assert(alignof(rigs::AmpStage) <= 8, "AmpStage alignof must stay <= 8 for Rack heap");
    const rigs::AmpStageConfig cfg {0.234, 0.0216, false, 0.0, 0.002, 0.010, 0.04, 40.0,
                                    true, true, true, true, true, true, true};
    auto stage = std::make_unique<rigs::AmpStage>();
    stage->Prepare(48000.0, cfg);

    auto measureTail = [&](double room, double spring) {
        rigs::AmpStageSettings s;
        s.on = true;
        s.cabinetOn = true;
        s.oversampling = 1;
        s.amp = rigs::Amp::HotRod;
        s.cabinet = rigs::Cabinet::OpenCombo;
        s.room = room;
        s.spring = spring;
        stage->SetSettings(s);
        stage->Reset();
        double tailSq = 0.0;
        const int playN = 12000;
        const int tailN = 24000;
        for (int n = 0; n < playN + tailN; ++n)
        {
            const float x = (n < playN) ? static_cast<float>(0.5 * std::sin(2.0 * kPi * 196.0 * n / 48000.0)) : 0.0f;
            float l = 0.0f, r = 0.0f;
            stage->Process(&x, &l, &r, 1);
            CHECK(std::isfinite(l) && std::isfinite(r));
            if (n >= playN + 12000)
                tailSq += 0.5 * (l * l + r * r);
        }
        return std::sqrt(tailSq / (tailN - 12000));
    };

    const double wetTail = measureTail(1.0, 0.0);
    const double dryTail = measureTail(0.0, 0.0);
    const double springTail = measureTail(0.0, 0.8);
    std::printf("CaptureRoom tail: room=1.0 %.3e vs room=0.0 %.3e; spring=0.8 %.3e\n", wetTail, dryTail, springTail);
    CHECK(wetTail > 1.0e-4);
    CHECK(dryTail < 0.05 * wetTail);
    CHECK(springTail > 1.0e-4);

    // Matched phase-inverted center mics cancel even with captureRoom enabled.
    rigs::AmpStageSettings inv;
    inv.on = true;
    inv.cabinetOn = true;
    inv.oversampling = 1;
    inv.room = 1.0;
    inv.mics[0] = {true, 5, 0.0, 0.05, 0.0, 1.0, 0.0, false};
    inv.mics[1] = {true, 5, 0.0, 0.05, 0.0, 1.0, 0.0, true};
    stage->SetSettings(inv);
    stage->Reset();
    float maxAbs = 0.0f;
    for (int n = 0; n < 4800; ++n)
    {
        const float x = static_cast<float>(0.5 * std::sin(2.0 * kPi * 220.0 * n / 48000.0));
        float l = 0.0f, r = 0.0f;
        stage->Process(&x, &l, &r, 1);
        if (n >= 1200)
            maxAbs = std::max(maxAbs, std::max(std::fabs(l), std::fabs(r)));
    }
    CHECK(maxAbs < 1.0e-5f);

    // monoSingleMic = true: when only one mic is enabled, even with pan = -1.0 or +1.0,
    // it automatically centers to bit-identical mono (L == R) on both sockets; when both are on,
    // both stereo channels stay independent, and both off yields complete silence.
    rigs::AmpStageSettings monoCheck = inv;
    monoCheck.mics[0] = {true, 5, 0.0, 0.05, 0.0, 1.0, -1.0, false};
    monoCheck.mics[1] = {false, 5, 0.0, 0.05, 0.0, 1.0, 1.0, false};
    stage->SetSettings(monoCheck);
    stage->Reset();
    double monoSum = 0.0;
    for (int n = 0; n < 2400; ++n)
    {
        const float x = static_cast<float>(0.5 * std::sin(2.0 * kPi * 196.0 * n / 48000.0));
        float l = 0.0f, r = 0.0f;
        stage->Process(&x, &l, &r, 1);
        if (n >= 1200)
        {
            CHECK(l == r);
            monoSum += std::fabs(l);
        }
    }
    CHECK(monoSum > 1.0);

    // Both mics enabled at opposite hard pans give stereo difference.
    monoCheck.mics[1].on = true;
    monoCheck.mics[1].type = 6;
    stage->SetSettings(monoCheck);
    double stereoDiff = 0.0;
    for (int n = 0; n < 4800; ++n)
    {
        const float x = static_cast<float>(0.5 * std::sin(2.0 * kPi * 196.0 * n / 48000.0));
        float l = 0.0f, r = 0.0f;
        stage->Process(&x, &l, &r, 1);
        if (n >= 2400)
            stereoDiff += std::fabs(l - r);
    }
    CHECK(stereoDiff > 1.0);

    monoCheck.mics[0].on = false;
    monoCheck.mics[1].on = false;
    stage->SetSettings(monoCheck);
    for (int n = 0; n < 2400; ++n)
    {
        const float x = static_cast<float>(0.5 * std::sin(2.0 * kPi * 196.0 * n / 48000.0));
        float l = 0.0f, r = 0.0f;
        stage->Process(&x, &l, &r, 1);
        if (n >= 1200)
            CHECK(l == 0.0f && r == 0.0f);
    }

    // Without monoSingleMic (default false), legacy hard-pan isolation still holds.
    auto legacyStage = std::make_unique<rigs::AmpStage>();
    rigs::AmpStageConfig legacyCfg = cfg;
    legacyCfg.monoSingleMic = false;
    legacyStage->Prepare(48000.0, legacyCfg);
    rigs::AmpStageSettings hardPan = inv;
    hardPan.mics[0] = {true, 5, 0.0, 0.05, 0.0, 1.0, -1.0, false};
    hardPan.mics[1] = {false, 5, 0.0, 0.05, 0.0, 1.0, 1.0, false};
    legacyStage->SetSettings(hardPan);
    legacyStage->Reset();
    float hardRMax = 0.0f;
    for (int n = 0; n < 2400; ++n)
    {
        const float x = static_cast<float>(0.5 * std::sin(2.0 * kPi * 196.0 * n / 48000.0));
        float l = 0.0f, r = 0.0f;
        legacyStage->Process(&x, &l, &r, 1);
        if (n >= 1200)
            hardRMax = std::max(hardRMax, std::fabs(r));
    }
    CHECK(hardRMax == 0.0f);

    // Double Mode (ProcessDual): left & right mics isolate opposite cabs when dry room == 0,
    // room > 0 introduces gentle cross-bleed & shared DiffuseRoom, and 8..192 kHz stays finite.
    rigs::AmpStageSettings dbl;
    dbl.on = true;
    dbl.cabinetOn = true;
    dbl.oversampling = 1;
    dbl.amp = rigs::Amp::BritishCrunch;
    dbl.controls = {1, 0.5, 0.5, 0.5, 0.5, 0.5, 0.6, 0.5};
    dbl.doubleMode = true;
    dbl.room = 0.0;
    dbl.spring = 0.35;
    dbl.mics[0] = {true, 5, 0.02, 0.04, 0.0, 1.0, -1.0, false};
    dbl.mics[1] = {true, 6, 0.04, 0.08, 0.2, 1.0, 1.0, false};
    stage->SetSettings(dbl);
    stage->Reset();
    double rightFromLeftOnly = 0.0;
    for (int n = 0; n < 9600; ++n)
    {
        const float xL = static_cast<float>(0.5 * std::sin(2.0 * kPi * 220.0 * n / 48000.0));
        const float xR = 0.0f;
        float outL = 0.0f, outR = 0.0f;
        stage->ProcessDual(&xL, &xR, &outL, &outR, 1);
        CHECK(std::isfinite(outL) && std::isfinite(outR));
        if (n >= 7200)
            rightFromLeftOnly = std::max(rightFromLeftOnly, static_cast<double>(std::fabs(outR)));
    }
    std::printf("DoubleMode isolation @room=0.0: rightFromLeftOnly=%.3e\n", rightFromLeftOnly);
    CHECK(rightFromLeftOnly < 1.0e-3);

    dbl.room = 0.7;
    stage->SetSettings(dbl);
    double rightBleedWithRoom = 0.0;
    for (int n = 0; n < 9600; ++n)
    {
        const float xL = static_cast<float>(0.5 * std::sin(2.0 * kPi * 220.0 * n / 48000.0));
        const float xR = 0.0f;
        float outL = 0.0f, outR = 0.0f;
        stage->ProcessDual(&xL, &xR, &outL, &outR, 1);
        if (n >= 4800)
            rightBleedWithRoom = std::max(rightBleedWithRoom, static_cast<double>(std::fabs(outR)));
    }
    std::printf("DoubleMode room bleed @room=0.7: rightBleedWithRoom=%.3e\n", rightBleedWithRoom);
    CHECK(rightBleedWithRoom > 1.0e-3 && rightBleedWithRoom > 10.0 * rightFromLeftOnly);

    // Single-mic unity loudness compensation: disabling right mic with monoSingleMic = true
    // must keep single-mic output RMS matching the Left channel of dual hard-panned identical mics,
    // remain bit-identical mono (L == R), and preserve full +6 dB volume knob headroom.
    {
        auto measureRms = [&](const rigs::AmpStageSettings& s, double& rmsL, double& rmsR) {
            stage->SetSettings(s);
            stage->Reset();
            double sumL = 0.0, sumR = 0.0;
            for (int n = 0; n < 4800; ++n)
            {
                const float x = static_cast<float>(0.5 * std::sin(2.0 * kPi * 196.0 * n / 48000.0));
                float l = 0.0f, r = 0.0f;
                stage->Process(&x, &l, &r, 1);
                if (s.mics[0].on != s.mics[1].on && n >= 2400)
                    CHECK(l == r);
                if (n >= 2400)
                {
                    sumL += static_cast<double>(l) * l;
                    sumR += static_cast<double>(r) * r;
                }
            }
            rmsL = std::sqrt(sumL / 2400.0);
            rmsR = std::sqrt(sumR / 2400.0);
        };

        rigs::AmpStageSettings dualHard = inv;
        dualHard.room = 0.0;
        dualHard.spring = 0.0;
        dualHard.mics[0] = {true, 5, 0.0, 0.05, 0.0, 1.0, -1.0, false};
        dualHard.mics[1] = {true, 5, 0.0, 0.05, 0.0, 1.0, 1.0, false};
        double dualL = 0.0, dualR = 0.0;
        measureRms(dualHard, dualL, dualR);

        rigs::AmpStageSettings singleUnity = dualHard;
        singleUnity.mics[1].on = false;
        double singleL = 0.0, singleR = 0.0;
        measureRms(singleUnity, singleL, singleR);

        rigs::AmpStageSettings singlePlus6 = singleUnity;
        singlePlus6.mics[0].volume = 2.0; // +6.02 dB
        double boostL = 0.0, boostR = 0.0;
        measureRms(singlePlus6, boostL, boostR);

        const double ratioUnity = singleL / std::max(1.0e-12, dualL);
        const double ratioBoost = boostL / std::max(1.0e-12, singleL);
        std::printf("SingleMic unity ratio=%.4f, +6dB boost ratio=%.4f\n", ratioUnity, ratioBoost);
        CHECK(ratioUnity > 0.98 && ratioUnity < 1.02);
        CHECK(ratioBoost > 1.95 && ratioBoost < 2.05);
    }

    // Spring reverb lives inside the combo/cabinet pre-speaker-cone:
    // - Single mode with identical L/R mics & room=0 keeps the spring tail strictly anchored
    //   to the single cab speaker (zero independent stereo spread).
    // - Double mode with room=0 runs two independent spring tanks (one per cabinet):
    //   exciting only Left guitar rings out ONLY on Left mic, leaving Right silent.
    {
        rigs::AmpStageSettings singleSpring = inv;
        singleSpring.room = 0.0;
        singleSpring.spring = 0.8;
        singleSpring.doubleMode = false;
        singleSpring.mics[0] = {true, 5, 0.0, 0.05, 0.0, 1.0, -1.0, false};
        singleSpring.mics[1] = {true, 5, 0.0, 0.05, 0.0, 1.0, 1.0, false};
        stage->SetSettings(singleSpring);
        stage->Reset();
        double singleTailL = 0.0, singleTailDiff = 0.0;
        for (int n = 0; n < 24000; ++n)
        {
            const float x = (n < 4800) ? static_cast<float>(0.5 * std::sin(2.0 * kPi * 196.0 * n / 48000.0)) : 0.0f;
            float l = 0.0f, r = 0.0f;
            stage->Process(&x, &l, &r, 1);
            if (n >= 12000)
            {
                singleTailL += static_cast<double>(l) * l;
                singleTailDiff = std::max(singleTailDiff, static_cast<double>(std::fabs(l - r)));
            }
        }
        CHECK(std::sqrt(singleTailL / 12000.0) > 1.0e-4);
        CHECK(singleTailDiff < 1.0e-6);

        rigs::AmpStageSettings dualSpring = singleSpring;
        dualSpring.doubleMode = true;
        stage->SetSettings(dualSpring);
        stage->Reset();
        double dualTailL = 0.0, dualTailR = 0.0, dualTailRMax = 0.0;
        for (int n = 0; n < 24000; ++n)
        {
            const float xL = (n < 4800) ? static_cast<float>(0.5 * std::sin(2.0 * kPi * 196.0 * n / 48000.0)) : 0.0f;
            const float xR = 0.0f;
            float l = 0.0f, r = 0.0f;
            stage->ProcessDual(&xL, &xR, &l, &r, 1);
            if (n >= 12000)
            {
                dualTailL += static_cast<double>(l) * l;
                dualTailR += static_cast<double>(r) * r;
                dualTailRMax = std::max(dualTailRMax, static_cast<double>(std::fabs(r)));
            }
        }
        const double dualRmsL = std::sqrt(dualTailL / 12000.0);
        const double dualRmsR = std::sqrt(dualTailR / 12000.0);
        std::printf("DualSpring isolation: tailRmsL=%.3e, tailRmsR=%.3e, tailMaxR=%.3e\n",
                    dualRmsL, dualRmsR, dualTailRMax);
        CHECK(dualRmsL > 1.0e-4);
        CHECK(dualTailRMax < 1.0e-3 && dualRmsR < 0.01 * dualRmsL);
    }
}

// Exercise the capture mixer through the cabinet alone. With the two
// microphones hard-panned, the entire right signal (including a ringing
// room and the other cabinet's bleed) must follow the right fader alone.
void CaptureRoomFollowsMicFaders()
{
    rigs::AmpStageConfig config;
    config.useCaptureRoom = true;
    config.enableDualMono = true;
    config.monoSingleMic = true;
    config.buildBassAmps = false;
    auto stage = std::make_unique<rigs::AmpStage>();
    stage->Prepare(kRoomRate, config);
    constexpr int frames = 14400;
    std::vector<float> x(frames), y(frames);
    for (int n = 0; n < 4800; ++n)
    {
        x[n] = static_cast<float>(0.25 * std::sin(2.0 * kPi * 220.0 * n / kRoomRate));
        y[n] = static_cast<float>(0.25 * std::sin(2.0 * kPi * 337.0 * n / kRoomRate));
    }

    std::vector<float> refL(frames), refR(frames), l(frames), r(frames);
    // At Auto the first cabinet wake uses the rig as prepared. Its own
    // image-source room must already be silent when capture is selected.
    rigs::AmpStageSettings dry;
    dry.cabinetOn = true;
    dry.room = 0.0;
    stage->SetSettings(dry);
    stage->Process(x.data(), refL.data(), refR.data(), frames);
    stage->Prepare(std::numeric_limits<double>::quiet_NaN(), config);
    stage->Process(x.data(), l.data(), r.data(), frames);
    CHECK(l == refL && r == refR); // non-finite host rate falls back to 48 kHz

    for (bool dual : {false, true})
    {
        rigs::AmpStageSettings s;
        s.oversampling = 1;
        s.cabinetOn = true;
        s.doubleMode = dual;
        s.room = 1.0;
        s.mics[0] = {true, 5, 0.0, 0.03, 0.0, 1.0, -1.0, false};
        s.mics[1] = {true, 5, 0.0, 0.03, 0.0, 1.0, 1.0, false};
        const auto render = [&](std::vector<float>& left, std::vector<float>& right) {
            stage->SetSettings(s);
            stage->Reset();
            if (dual)
                stage->ProcessDual(x.data(), y.data(), left.data(), right.data(), frames);
            else
                stage->Process(x.data(), left.data(), right.data(), frames);
        };
        render(refL, refR);
        float tail = 0.0f;
        for (int n = 9600; n < frames; ++n)
            tail = std::max(tail, std::fabs(refR[n]));
        CHECK(tail > 1e-4f);
        // Move only the left mic to centre. Its direct signal and its
        // share of the tail both drop by the constant-power pan law.
        s.mics[0].pan = 0.0;
        render(l, r);
        float panError = 0.0f;
        for (int n = 600; n < frames; ++n)
            panError = std::max(panError, std::fabs(l[n] - refL[n] * 0.70710678f));
        CHECK(panError < 1e-6f);
        s.mics[0].pan = -1.0;
        for (float gain : {0.0f, 0.5f, -1.0f})
        {
            s.mics[1].volume = std::fabs(gain);
            s.mics[1].phaseInvert = gain < 0.0f;
            render(l, r);
            CHECK(l == refL);
            float error = 0.0f;
            for (int n = 600; n < frames; ++n) // bypass fade complete
                error = std::max(error, std::fabs(r[n] - gain * refR[n]));
            CHECK(error == 0.0f);
        }

        // Off differs from volume zero. The surviving mic is centred,
        // and flipping it inverts the room along with the direct signal.
        s.mics[1].on = false;
        render(refL, refR);
        CHECK(std::equal(refL.begin() + 600, refL.end(), refR.begin() + 600));
        s.mics[0].phaseInvert = true;
        render(l, r);
        CHECK(std::equal(l.begin() + 600, l.end(), r.begin() + 600));
        float error = 0.0f;
        for (int n = 600; n < frames; ++n)
            error = std::max(error, std::fabs(l[n] + refL[n]));
        CHECK(error == 0.0f);

        if (!dual)
        {
            // A ribbon farther out hears a different return. Inverting it
            // against the close dynamic must still leave a room tail.
            s.mics[0].pan = 0.0;
            s.mics[1] = {true, 6, 0.05, 0.25, 0.0, 1.0, 0.0, false};
            render(l, r);
            s.mics[0].phaseInvert = false;
            render(refL, refR);
            double opposite = 0.0, same = 0.0;
            for (int n = 9600; n < frames; ++n)
            {
                opposite += double(l[n]) * l[n];
                same += double(refL[n]) * refL[n];
            }
            CHECK(same > 1e-4 && opposite > 1e-4);
            std::printf("Distinct mics: inverted vs normal room tail %.2f dB\n",
                        10.0 * std::log10(opposite / same));
        }
    }

    // Without automatic centring, removing one of two identical
    // hard-panned microphones leaves the other's full room send intact.
    config.monoSingleMic = false;
    stage->Prepare(kRoomRate, config);
    rigs::AmpStageSettings pair;
    pair.cabinetOn = true;
    pair.mics[0] = {true, 5, 0.0, 0.03, 0.0, 1.0, -1.0, false};
    pair.mics[1] = {true, 5, 0.0, 0.03, 0.0, 1.0, 1.0, false};
    stage->SetSettings(pair);
    stage->Reset();
    stage->Process(x.data(), refL.data(), refR.data(), frames);
    pair.mics[1].on = false;
    stage->SetSettings(pair);
    stage->Reset();
    stage->Process(x.data(), l.data(), r.data(), frames);
    CHECK(l == refL);
    CHECK(std::all_of(r.begin() + 600, r.end(), [](float v) { return v == 0.0f; }));
}

// Compare the first room and spring arrivals to the same dry cabinet
// impulse. At a 384 kHz host a tank dimensioned for 192 kHz sounded twice
// as fast. Reprepare at 48 kHz to exercise releasing the larger buffers.
void CaptureArrivalTimes()
{
    rigs::AmpStageConfig config;
    config.buildBassAmps = false;
    config.useCaptureRoom = true;
    config.useSpringReverb = true;
    auto stage = std::make_unique<rigs::AmpStage>();
    for (double rate : {384000.0, 48000.0})
    {
        stage->Prepare(rate, config);
        const int frames = static_cast<int>(0.035 * rate);
        std::vector<float> x(frames), right(frames);
        x[static_cast<int>(0.015 * rate)] = 1.0f;
        const auto render = [&](double room, double spring) {
            std::vector<float> left(frames);
            rigs::AmpStageSettings s;
            s.cabinetOn = true;
            s.mics[0] = {true, 5, 0.0, 0.03, 0.0, 1.0, -1.0, false};
            s.mics[1].on = false;
            s.room = room;
            s.spring = spring;
            stage->SetSettings(s);
            stage->Reset();
            stage->Process(x.data(), left.data(), right.data(), frames);
            return left;
        };
        const auto direct = render(0.0, 0.0);
        const auto room = render(1.0, 0.0);
        const auto tank = render(0.0, 1.0);
        const auto onset = [&](const std::vector<float>& signal, const std::vector<float>& reference) {
            for (int n = 0; n < frames; ++n)
                if (signal[n] != reference[n])
                    return n;
            return frames;
        };
        const int first = onset(direct, std::vector<float>(frames));
        const int early = onset(room, direct) - first;
        const int shimmer = onset(tank, direct) - first;
        std::printf("Capture at %.0f Hz: room %d, spring %d samples\n", rate, early, shimmer);
        // First image and longitudinal spring tap, plus a few samples
        // for the quiet onset to clear float rounding over the dry sound.
        CHECK(std::fabs(early - 0.00407 * rate) < 8.0);
        CHECK(std::fabs(shimmer - 0.0117 * rate) < 8.0);
    }
}

void CommercialReleaseFixesTests()
{
    rigs::AmpStageConfig cfg {};
    cfg.ampVoltsPerInput = 1.0;
    cfg.outputVoltsPerPascal = 0.25;
    cfg.directOutPerSpeakerVolt = 0.25;
    cfg.directCabinetVoltsPerInput = 0.5;
    cfg.useCaptureRoom = true;
    cfg.useSpringReverb = true;
    cfg.monoSingleMic = true;
    cfg.enableDualMono = true;
    cfg.warmSeconds = 0.0;
    cfg.fadeSeconds = 0.01;
    cfg.controlSmoothSeconds = 0.015;

    // 1. DelaySamples drops to 0 immediately when amp turns off (even while ampMix fades).
    {
        auto stage = std::make_unique<rigs::AmpStage>();
        stage->Prepare(48000.0, cfg);
        rigs::AmpStageSettings s;
        s.on = true;
        s.cabinetOn = true;
        s.oversampling = 2;
        s.amp = rigs::Amp::HotRod;
        stage->SetSettings(s);
        float in = 0.1f, l = 0.0f, r = 0.0f;
        for (int n = 0; n < 64; ++n)
            stage->Process(&in, &l, &r, 1);
        CHECK(stage->DelaySamples() > 0);
        s.on = false;
        stage->SetSettings(s);
        stage->Process(&in, &l, &r, 1); // mid-fade: ampMix > 0, current.on == false
        CHECK(stage->DelaySamples() == 0);
    }

    // 2. Toggling cabinetOn Off -> On with active Spring reverb has no 1-sample step click.
    {
        auto stage = std::make_unique<rigs::AmpStage>();
        stage->Prepare(48000.0, cfg);
        rigs::AmpStageSettings s;
        s.on = true;
        s.cabinetOn = false;
        s.oversampling = 1;
        s.amp = rigs::Amp::HotRod;
        s.controls = {0, 0.4, 0.5, 0.5, 0.5, 0.5, 0.6, 0.5};
        s.spring = 0.85;
        s.room = 0.0;
        stage->SetSettings(s);
        stage->Reset();
        float lastL = 0.0f;
        for (int n = 0; n < 4800; ++n)
        {
            const float x = (n < 2400) ? static_cast<float>(0.4 * std::sin(2.0 * kPi * 196.0 * n / 48000.0)) : 0.0f;
            float l = 0.0f, r = 0.0f;
            stage->Process(&x, &l, &r, 1);
            lastL = l;
        }
        // Now decaying spring tail with dry input = 0: engage cabinet.
        s.cabinetOn = true;
        stage->SetSettings(s);
        float firstCabL = 0.0f, secondCabL = 0.0f, r = 0.0f;
        const float zero = 0.0f;
        stage->Process(&zero, &firstCabL, &r, 1);
        stage->Process(&zero, &secondCabL, &r, 1);
        const float jump = std::fabs(firstCabL - lastL);
        const float maxPreCab = std::fabs(lastL);
        std::printf("Cab Off->On spring toggle: lastL=%.5f firstCabL=%.5f jump=%.5f\n",
                    lastL, firstCabL, jump);
        CHECK(maxPreCab > 1.0e-4f);
        CHECK(jump < 0.15f * maxPreCab + 1.0e-4f);
    }

    // 3. Bypassing completely and waking later resets stale spring reverb tail.
    {
        auto runBypassWake = [&](bool exciteBeforeBypass) {
            auto stage = std::make_unique<rigs::AmpStage>();
            stage->Prepare(48000.0, cfg);
            rigs::AmpStageSettings s;
            s.on = true;
            s.cabinetOn = true;
            s.oversampling = 1;
            s.amp = rigs::Amp::HotRod;
            s.spring = 0.9;
            s.room = 0.0;
            stage->SetSettings(s);
            stage->Reset();
            for (int n = 0; n < 2400; ++n)
            {
                const float x = exciteBeforeBypass
                    ? static_cast<float>(0.5 * std::sin(2.0 * kPi * 220.0 * n / 48000.0))
                    : 0.0f;
                float l = 0.0f, r = 0.0f;
                stage->Process(&x, &l, &r, 1);
            }
            s.on = false;
            s.cabinetOn = false;
            stage->SetSettings(s);
            for (int n = 0; n < 1000; ++n)
            {
                const float zero = 0.0f;
                float l = 0.0f, r = 0.0f;
                stage->Process(&zero, &l, &r, 1);
            }
            CHECK(!stage->Engaged());
            s.on = true;
            s.cabinetOn = true;
            stage->SetSettings(s);
            std::vector<float> out(2400);
            for (int n = 0; n < 2400; ++n)
            {
                const float zero = 0.0f;
                float r = 0.0f;
                stage->Process(&zero, &out[static_cast<std::size_t>(n)], &r, 1);
            }
            return out;
        };
        const auto silentWake = runBypassWake(false);
        const auto excitedWake = runBypassWake(true);
        float maxSpringDiff = 0.0f;
        for (std::size_t n = 0; n < silentWake.size(); ++n)
            maxSpringDiff = std::max(maxSpringDiff, std::fabs(excitedWake[n] - silentWake[n]));
        std::printf("Bypass wakeup spring diff max=%.3e\n", maxSpringDiff);
        CHECK(maxSpringDiff < 1.0e-5f);
    }

    // 4. ProcessDual room send is invariant when panning Left Mic from -1.0 to 0.0.
    // Right Mic stays on at pan=+1 (l1=0, r1=1), so Left output isolates l0 * revL:
    // invariant room send makes rmsL(panL=0) * sqrt(2) match rmsL(panL=-1) within 0.05 dB.
    {
        auto measureDualRoomTailLeft = [&](double panL) {
            auto stage = std::make_unique<rigs::AmpStage>();
            stage->Prepare(48000.0, cfg);
            rigs::AmpStageSettings s;
            s.on = true;
            s.cabinetOn = true;
            s.oversampling = 1;
            s.amp = rigs::Amp::BritishCrunch;
            s.controls = {1, 0.5, 0.5, 0.5, 0.5, 0.5, 0.6, 0.5};
            s.doubleMode = true;
            s.room = 0.85;
            s.spring = 0.0;
            s.mics[0] = {true, 5, 0.0, 0.05, 0.0, 1.0, panL, false};
            s.mics[1] = {true, 5, 0.0, 0.05, 0.0, 1.0, 1.0, false};
            stage->SetSettings(s);
            stage->Reset();
            double sumSqL = 0.0;
            for (int n = 0; n < 19200; ++n)
            {
                const float xL = (n < 4800) ? static_cast<float>(0.4 * std::sin(2.0 * kPi * 196.0 * n / 48000.0)) : 0.0f;
                const float xR = 0.0f;
                float outL = 0.0f, outR = 0.0f;
                stage->ProcessDual(&xL, &xR, &outL, &outR, 1);
                if (n >= 9600)
                    sumSqL += static_cast<double>(outL) * outL;
            }
            return std::sqrt(sumSqL / 9600.0);
        };
        const double rmsHard = measureDualRoomTailLeft(-1.0);
        const double rmsCenterComp = measureDualRoomTailLeft(0.0) * std::sqrt(2.0);
        const double dbDiff = 20.0 * std::log10(std::max(1.0e-12, rmsCenterComp) / std::max(1.0e-12, rmsHard));
        std::printf("DualMode room send pan invariance: hardL=%.3e center*sqrt2=%.3e diff=%.4f dB\n",
                    rmsHard, rmsCenterComp, dbDiff);
        CHECK(rmsHard > 1.0e-4 && std::fabs(dbDiff) < 0.05);
    }

    // 5. Single-mic Double mode room-to-direct ratio matches non-monoSingleMic hard-panned reference on Left output.
    {
        auto measureDualSingleMicLeft = [&](bool monoSingleMic, double panL) {
            auto run = [&](double roomLevel) {
                auto stage = std::make_unique<rigs::AmpStage>();
                rigs::AmpStageConfig singleCfg = cfg;
                singleCfg.monoSingleMic = monoSingleMic;
                stage->Prepare(48000.0, singleCfg);
                rigs::AmpStageSettings s;
                s.on = true;
                s.cabinetOn = true;
                s.oversampling = 1;
                s.amp = rigs::Amp::BritishCrunch;
                s.controls = {1, 0.5, 0.5, 0.5, 0.5, 0.5, 0.6, 0.5};
                s.doubleMode = true;
                s.room = roomLevel;
                s.spring = 0.0;
                s.mics[0] = {true, 5, 0.0, 0.05, 0.0, 1.0, panL, false};
                s.mics[1] = {false, 5, 0.0, 0.05, 0.0, 1.0, 1.0, false};
                stage->SetSettings(s);
                stage->Reset();
                double directSq = 0.0, tailSq = 0.0;
                for (int n = 0; n < 19200; ++n)
                {
                    const float xL = (n < 4800) ? static_cast<float>(0.3 * std::sin(2.0 * kPi * 196.0 * n / 48000.0)) : 0.0f;
                    const float xR = 0.0f;
                    float outL = 0.0f, outR = 0.0f;
                    stage->ProcessDual(&xL, &xR, &outL, &outR, 1);
                    if (n < 4800)
                        directSq += static_cast<double>(outL) * outL;
                    else if (n >= 9600)
                        tailSq += static_cast<double>(outL) * outL;
                }
                return std::sqrt(roomLevel == 0.0 ? directSq / 4800.0 : tailSq / 9600.0);
            };
            const double direct = run(0.0);
            const double tail = run(0.85);
            return 20.0 * std::log10(std::max(1.0e-12, tail) / std::max(1.0e-12, direct));
        };
        const double monoOn = measureDualSingleMicLeft(true, -0.5);
        const double hardRef = measureDualSingleMicLeft(false, -1.0);
        std::printf("DualMode 1-mic CaptureRoom room/direct ratio (L): monoSingleMic=%.2f dB, hardRef=%.2f dB\n",
                    monoOn, hardRef);
        CHECK(std::fabs(monoOn - hardRef) < 0.05);
    }

    // 6. Enabling Double mode while rig is mid-crossfade (HotRod 1x -> CaliforniaLead 2x) preserves dual's resamplers.
    {
        auto stage = std::make_unique<rigs::AmpStage>();
        rigs::AmpStageConfig hybridCfg = cfg;
        hybridCfg.fastPowerAmp = true;
        hybridCfg.hybridPowerAmpRate = true;
        hybridCfg.adaptiveLeadPreamp = true;
        stage->Prepare(48000.0, hybridCfg);
        rigs::AmpStageSettings s;
        s.on = true;
        s.cabinetOn = true;
        s.oversampling = 1;
        s.amp = rigs::Amp::HotRod;
        s.doubleMode = false;
        stage->SetSettings(s);
        stage->Reset();
        for (int n = 0; n < 64; ++n)
        {
            const float x = static_cast<float>(0.2 * std::sin(2.0 * kPi * 220.0 * n / 48000.0));
            float l = 0.0f, r = 0.0f;
            stage->Process(&x, &l, &r, 1);
        }
        // Start amp switch HotRod -> CaliforniaLead, then mid-crossfade enable doubleMode.
        s.amp = rigs::Amp::CaliforniaLead;
        stage->SetSettings(s);
        for (int n = 0; n < 32; ++n)
        {
            const float x = static_cast<float>(0.2 * std::sin(2.0 * kPi * 220.0 * (64 + n) / 48000.0));
            float l = 0.0f, r = 0.0f;
            stage->Process(&x, &l, &r, 1);
        }
        s.doubleMode = true;
        stage->SetSettings(s);
        float maxDelta = 0.0f;
        float prevR = 0.0f;
        for (int n = 0; n < 1024; ++n)
        {
            const float x = static_cast<float>(0.2 * std::sin(2.0 * kPi * 220.0 * (96 + n) / 48000.0));
            float l = 0.0f, r = 0.0f;
            stage->ProcessDual(&x, &x, &l, &r, 1);
            CHECK(std::isfinite(l) && std::isfinite(r));
            if (n > 100)
                maxDelta = std::max(maxDelta, std::fabs(r - prevR));
            prevR = r;
        }
        CHECK(maxDelta < 0.25f);
    }
}

void ActiveToneResponse()
{
    // Compare the measured response with the impedances at the two
    // virtual earth nodes, including the bilinear frequency mapping.
    for (double rate : {44100.0, 48000.0, 96000.0, 192000.0})
    for (bool bass : {false, true})
    for (bool cab : {false, true})
    {
        rigs::RigToneCircuit eq;
        eq.Prepare(rate, bass, cab);
        for (int bin : {4, 37, 541, 1536})
        {
            constexpr int n = 4096;
            const double w = 2.0 * kPi * bin / n;
            const std::complex<double> s(0, 2.0 * rate * std::tan(w * 0.5));
            for (double u : {0.0, 0.25, 0.5, 0.75, 1.0})
            {
                const double gain = std::pow(10.0, 0.6 * (u - 0.5));
                const double ri = 30e3 / (1.0 + gain);
                const auto yc = s * (bass ? (cab ? 120e-9 : 100e-9) : (cab ? 68e-9 : 56e-9));
                const auto low = (1.0 / ri + yc) / (1.0 / (30e3 - ri) + yc);
                // Sweep the upper shelf in the opposite direction. Find
                // the wiper independently by bisection of its HF gain.
                double lo = 1e4, hi = 3e4;
                for (int i = 0; i < 50; ++i)
                {
                    const double a = 0.5 * (lo + hi);
                    if ((1.0/30e3 + 1.0/a) / (1.0/30e3 + 1.0/(4e4-a)) > 1.0/gain)
                        lo = a;
                    else
                        hi = a;
                }
                const auto yw = s * (bass ? (cab ? 2.7e-9 : 3.3e-9) : (cab ? 1.5e-9 : 2.2e-9));
                const auto tap = yw / (1.0/lo + 1.0/(4e4-lo) + yw);
                const auto high = (1.0/30e3 + tap/lo) / (1.0/30e3 + tap/(4e4-lo));
                eq.Reset({u, 1.0 - u});
                std::complex<double> measured {};
                for (int i = -2*n; i < n; ++i)
                {
                    double l = std::cos(i*w), r = 0.0;
                    eq.Stereo(l, r);
                    CHECK(r == 0.0);
                    if (u == 0.5) CHECK(l == std::cos(i*w));
                    if (i >= 0) measured += l * std::polar(2.0/n, -i*w);
                }
                CHECK(std::abs(measured - low*high) < 1e-6);
            }
        }
        eq.Reset({});
        double previous = 0.0;
        for (int i = 0; i < 20000; ++i)
        {
            if (i % 137 == 0)
                eq.Set({i % 2 ? 0.0 : 1.0, 0.5});
            const double sample = eq.Mono(0.25);
            CHECK(std::isfinite(sample));
            if (i > 0) CHECK(std::abs(sample - previous) < 0.002);
            previous = sample;
        }
    }
}

void PickupTaps()
{
    using Filter = protocodus::dsp::oversampling::KaiserHalfband2xN<8, float, 1>;
    Filter f;
    f.Design();
    rigs::PickupRecorder<2, Filter, Filter> recorder;
    recorder.Prepare(f, f);
    float neck[2] {}, bridge[2] {};
    rigs::InstrumentTaps taps {};
    taps.pickups[0].left = neck;
    taps.pickups[2].right = bridge;
    auto outputs = taps.Offset(1).Coils<2>(false, true);
    CHECK(recorder.Begin(outputs));
    const float coils[2] {0.25f, -0.5f};
    recorder.Push(outputs, 0, 0, 1, coils);
    CHECK(neck[0] == 0 && neck[1] == 0.25f && bridge[1] == -0.5f);
    for (int factor : {2, 4})
    {
        for (int i = 0; i < 128; ++i)
            for (int sub = 0; sub < factor; ++sub)
                recorder.Push(outputs, 0, sub, factor, coils);
        CHECK(std::abs(neck[1] - 0.25f) < 1e-4 && std::abs(bridge[1] + 0.5f) < 1e-4);
        CHECK(!recorder.Begin({}));
        CHECK(recorder.Begin(outputs));
        const float zero[2] {};
        for (int sub = 0; sub < factor; ++sub)
            recorder.Push(outputs, 0, sub, factor, zero);
        CHECK(neck[1] == 0 && bridge[1] == 0);
    }
}

void ParallelAmpOutputs()
{
    rigs::AmpStageConfig config;
    config.ampVoltsPerInput = 0.248;
    config.outputVoltsPerPascal = 0.0252;
    config.directOutPerSpeakerVolt = 0.0293;
    config.directCabinetVoltsPerInput = 44.6;
    config.enableDualMono = true;
    config.useCaptureRoom = true;
    config.buildBassAmps = false;
    config.warmSeconds = 0.0;
    config.fadeSeconds = 0.005;
    auto stage = std::make_unique<rigs::AmpStage>();
    stage->Prepare(48000.0, config);
    constexpr int n = 4096;
    std::vector<float> x(n), y(n);
    for (int i = 0; i < n; ++i)
    {
        x[i] = static_cast<float>(0.2 * std::sin(i * 0.041));
        y[i] = static_cast<float>(0.15 * std::cos(i * 0.057));
    }
    for (bool dual : {false, true})
    for (int factor : {1, 2, 4})
    {
        rigs::AmpStageSettings s;
        s.doubleMode = dual;
        s.oversampling = factor;
        s.on = s.cabinetOn = true;
        const auto render = [&](rigs::AmpOutputMixer mixer, rigs::AmpTaps taps = {}) {
            s.mixer = mixer;
            stage->SetSettings(s);
            stage->Reset();
            std::vector<float> v(2 * n);
            if (dual)
                stage->ProcessDual(x.data(), y.data(), v.data(), v.data() + n, n, {}, {}, taps);
            else
                stage->Process(x.data(), v.data(), v.data() + n, n, {}, taps);
            return v;
        };
        const auto di = render({true, 1, 0, 0});
        const auto amp = render({true, 0, 1, 0});
        const auto cab = render({true, 0, 0, 1});
        const auto mix = render({true, 0.5, 0.25, 0.75});
        const auto serial = render({});
        std::vector<float> raw(2*n), head(2*n), speaker(2*n);
        const rigs::AmpTaps taps {{raw.data(), raw.data()+n}, {head.data(), head.data()+n},
                                  {speaker.data(), speaker.data()+n}};
        CHECK(serial == render({}, taps));
        CHECK(head == amp && speaker == cab);
        CHECK(mix == render({true, 0.5, 0.25, 0.75}, taps));
        CHECK(head == amp && speaker == cab);
        for (int i = 0; i < n; ++i)
            CHECK(raw[i] == x[i] && raw[i+n] == (dual ? y[i] : x[i]));
        const int delay = stage->DelaySamples();
        double ampEnergy = 0.0, cabEnergy = 0.0;
        for (int i = 0; i < 2 * n; ++i)
        {
            CHECK(std::abs(mix[i] - (0.5 * di[i] + 0.25 * amp[i] + 0.75 * cab[i])) < 1e-6);
            if (i % n > 512)
            {
                CHECK(di[i] == ((dual && i >= n) ? y : x)[i % n - delay]);
                CHECK(cab[i] == serial[i]);
            }
            ampEnergy += amp[i] * amp[i];
            cabEnergy += cab[i] * cab[i];
        }
        CHECK(ampEnergy > 1e-6 && cabEnergy > 1e-6);
        // The last active stage, with unity trims, is the serial rig.
        for (bool head : {true, false})
        for (bool speaker : {true, false})
        {
            s.on = head;
            s.cabinetOn = speaker;
            const auto normal = render({});
            const auto chain = render({true, 1, 1, 1, true});
            for (int i = 0; i < 2 * n; ++i)
                if (i % n > 512 || !head || factor == 1)
                    CHECK(std::abs(normal[i] - chain[i]) < 1e-6);
        }
        s.on = false;
        s.cabinetOn = true;
        const auto cleanCab = render({true, 0, 1, 1});
        s.inputEq = {0.0, 1.0};
        CHECK(render({true, 0, 1, 1}) == cleanCab);
        s.on = true;
        CHECK(render({true, 1, 0, 0}) == di);
        CHECK(render({true, 0, 1, 0}) != amp);
        s.inputEq = {};
        s.cabEq = {1.0, 0.0};
        CHECK(render({true, 0, 1, 0}) == amp);
        CHECK(render({true, 0, 0, 1}) != cab);
        s.cabEq = {};
        s.on = false;
        const auto directCab = render({});
        for (int i = 512; i < n; ++i)
            CHECK(cleanCab[i] == directCab[i] && cleanCab[n + i] == directCab[n + i]);
        s.cabinetOn = false;
        const auto silent = render({true, 0, 1, 1});
        for (float value : silent)
            CHECK(value == 0.0f);
        // A bypassed DI switch must ramp once per frame, even in-place.
        std::vector<float> a(n, 1.0f), b(n, 1.0f);
        s.mixer.di = 1.0;
        stage->SetSettings(s);
        if (dual)
            stage->ProcessDual(a.data(), b.data(), a.data(), b.data(), n);
        else
            stage->Process(a.data(), a.data(), b.data(), n);
        CHECK(a == b && a.front() < 0.005f && a.back() == 1.0f);
        for (int i = 1; i < n; ++i)
            CHECK(a[i] >= a[i - 1] && a[i] - a[i - 1] < 0.005f);
    }
}

void AdversarialRigsAndTapsSafety()
{
    static_assert(alignof(rigs::AmpRig) <= 8, "AmpRig alignment > 8");
    static_assert(alignof(rigs::AmpStage) <= 8, "AmpStage alignment > 8");

    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double pinf = std::numeric_limits<double>::infinity();
    const float fNan = std::numeric_limits<float>::quiet_NaN();
    const float fInf = std::numeric_limits<float>::infinity();

    // 1. AmpStage::RoomSend before Prepare must never dereference null.
    {
        rigs::AmpStage::RoomSend send;
        double outL = 1.0, outR = -1.0;
        send.Process(1.0, 1.0, outL, outR);
        CHECK(outL == 1.0 && outR == -1.0);
        CHECK(!send.Active());
        send.Prepare(48000.0);
        send.Process(qnan, pinf, outL, outR);
        send.Process(1.0e20, -1.0e20, outL, outR);
        CHECK(std::isfinite(outL) && std::isfinite(outR));
        for (int n = 0; n < 256; ++n)
        {
            double l = 0.0, r = 0.0;
            send.Process(n == 0 ? 0.5 : 0.0, n == 0 ? 0.5 : 0.0, l, r);
            CHECK(std::isfinite(l) && std::isfinite(r));
        }
    }

    // 2. PickupRecorder::Push out-of-range factor/sub/index must never write OOB.
    {
        struct PassthroughDecimator
        {
            void Reset() noexcept {}
            float Decimate(float a, float b) noexcept { return 0.5f * (a + b); }
        };
        rigs::PickupRecorder<2, PassthroughDecimator, PassthroughDecimator> rec;
        rec.Prepare({}, {});
        float buf0[4] {0.0f, 0.0f, 0.0f, 0.0f};
        float buf1[4] {0.0f, 0.0f, 0.0f, 0.0f};
        const std::array<float*, 2> bufs {buf0, buf1};
        const float emf[2] {0.25f, -0.25f};
        CHECK(rec.Begin(bufs));
        rec.Push(bufs, 0, 0, 8, emf);
        rec.Push(bufs, 0, 5, 8, emf);
        rec.Push(bufs, 0, -1, 2, emf);
        rec.Push(bufs, 0, 4, 4, emf);
        rec.Push(bufs, 0, 0, 0, emf);
        rec.Push(bufs, -1, 0, 1, emf);
        for (int i = 0; i < 4; ++i)
            CHECK(buf0[i] == 0.0f && buf1[i] == 0.0f);
        // Valid 1x push still works.
        rec.Push(bufs, 0, 0, 1, emf);
        CHECK(buf0[0] == 0.25f && buf1[0] == -0.25f);
    }

    // 3. AmpRig: SetRoom(NaN) + NaN/Inf/1e20 injection on ProcessAmp & Process.
    {
        auto rig = std::make_unique<AmpRig>();
        rigs::AmpControls preControls {};
        preControls.presence = 0.9;
        rig->SetAmp(rigs::Amp::HotRod, preControls);
        rig->Prepare(48000.0, 48000.0);
        rig->SetRoom(qnan);

        // Out-of-bounds microphone side & NaN/out-of-range AmpControls must not OOB or poison output.
        rig->SetMicrophone(-1, {});
        rig->SetMicrophone(2, {});
        double badL = 1.0, badR = 1.0;
        rig->MicRoutingGains(-1, badL, badR);
        CHECK(badL == 0.0 && badR == 0.0);
        rig->MicRoutingGains(2, badL, badR);
        CHECK(badL == 0.0 && badR == 0.0);
        const auto badMixNeg = rig->MicOutputGains(-1);
        CHECK(badMixNeg.left == 0.0 && badMixNeg.right == 0.0 && badMixNeg.fade == 0.0);
        const auto badMix = rig->MicOutputGains(2);
        CHECK(badMix.left == 0.0 && badMix.right == 0.0 && badMix.fade == 0.0);
        auto refRig = std::make_unique<AmpRig>();
        refRig->SetAmp(rigs::Amp::HotRod, preControls);
        refRig->Prepare(48000.0, 48000.0);
        const rigs::AmpControls badControls { -5, qnan, pinf, -pinf, 2.5, qnan, qnan, -1.0 };
        const rigs::AmpControls expectedControls {
            0, preControls.gain, preControls.bass, preControls.middle, 1.0, preControls.presence, preControls.master, 0.0
        };
        rig->SnapState(rigs::Amp::HotRod, badControls, rigs::Cabinet::OpenCombo);
        refRig->SnapState(rigs::Amp::HotRod, expectedControls, rigs::Cabinet::OpenCombo);
        rig->SetAmp(rigs::Amp::HotRod, badControls);
        refRig->SetAmp(rigs::Amp::HotRod, expectedControls);
        for (int n = 0; n < 32; ++n)
        {
            const double x = 0.1 * std::sin(2.0 * kPi * 220.0 * n / 48000.0);
            const double vel = rig->ProcessAmp(x);
            const double refVel = refRig->ProcessAmp(x);
            double l = 0.0, r = 0.0, rl = 0.0, rr = 0.0;
            rig->Process(vel, l, r);
            refRig->Process(refVel, rl, rr);
            CHECK(std::isfinite(vel) && std::isfinite(l) && std::isfinite(r));
            CHECK(l == rl && r == rr);
        }
        rig->SnapState(rigs::Amp::HotRod, preControls, rigs::Cabinet::OpenCombo);
        for (double bad : {qnan, pinf, -pinf, 1.0e20, -1.0e20})
        {
            double vSpk = 0.0;
            const double vel = rig->ProcessAmp(bad, &vSpk);
            CHECK(std::isfinite(vel) && std::isfinite(vSpk));
            double l = 0.0, r = 0.0;
            rig->Process(bad, l, r);
            CHECK(std::isfinite(l) && std::isfinite(r));
        }
        double peak = 0.0;
        for (int n = 0; n < 2048; ++n)
        {
            const double vel = rig->ProcessAmp(0.2 * std::sin(2.0 * kPi * 220.0 * n / 48000.0));
            double l = 0.0, r = 0.0;
            rig->Process(vel, l, r);
            CHECK(std::isfinite(vel) && std::isfinite(l) && std::isfinite(r));
            if (n >= 1024)
                peak = std::fmax(peak, std::fmax(std::fabs(l), std::fabs(r)));
        }
        CHECK(peak > 1.0e-4 && peak < 1.0e4);
    }

    // 4. AmpStage: SetSettings({.on=true}) before Prepare(), NaN / +-Inf / 1e20f injection + recovery on Process & ProcessDual.
    {
        {
            auto unbuiltStage = std::make_unique<rigs::AmpStage>();
            rigs::AmpStageSettings preOn {};
            preOn.on = true;
            preOn.cabinetOn = true;
            preOn.doubleMode = true;
            unbuiltStage->SetSettings(preOn);
            const float preInL[4] { 0.25f, fNan, -0.5f, fInf };
            const float preInR[4] { -0.25f, fInf, 0.5f, fNan };
            float preOutL[4] {}, preOutR[4] {};
            float diL[4] {}, diR[4] {}, ampL[4] {}, ampR[4] {}, cabL[4] {}, cabR[4] {};
            rigs::AmpTaps preTaps { {diL, diR}, {ampL, ampR}, {cabL, cabR} };
            unbuiltStage->Process(preInL, preOutL, preOutR, 4, {}, preTaps);
            CHECK(preOutL[0] == 0.25f && preOutR[0] == 0.25f);
            CHECK(preOutL[1] == 0.0f && preOutR[1] == 0.0f);
            CHECK(preOutL[2] == -0.5f && preOutR[2] == -0.5f);
            CHECK(preOutL[3] == 0.0f && preOutR[3] == 0.0f);
            CHECK(diL[0] == 0.25f && diR[0] == 0.25f && ampL[0] == 0.0f && cabL[0] == 0.0f);
            unbuiltStage->ProcessDual(preInL, preInR, preOutL, preOutR, 4, {}, {}, preTaps);
            CHECK(preOutL[0] == 0.25f && preOutR[0] == -0.25f);
            CHECK(preOutL[1] == 0.0f && preOutR[1] == 0.0f);
            CHECK(preOutL[2] == -0.5f && preOutR[2] == 0.5f);
            CHECK(preOutL[3] == 0.0f && preOutR[3] == 0.0f);
            CHECK(diL[0] == 0.25f && diR[0] == -0.25f && ampR[0] == 0.0f && cabR[0] == 0.0f);
            rigs::AmpStageConfig preCfg {};
            preCfg.enableDualMono = true;
            unbuiltStage->Prepare(48000.0, preCfg);
            CHECK(unbuiltStage->Settings().on && unbuiltStage->Settings().cabinetOn && unbuiltStage->Settings().doubleMode);
            float wetL[64] {}, wetR[64] {}, dryL[64] {}, dryR[64] {};
            for (int i = 0; i < 64; ++i)
            {
                dryL[i] = 0.2f * std::sin(2.0f * static_cast<float>(kPi) * 220.0f * i / 48000.0f);
                dryR[i] = -dryL[i];
            }
            unbuiltStage->ProcessDual(dryL, dryR, wetL, wetR, 64);
            double diff = 0.0;
            for (int i = 0; i < 64; ++i)
            {
                CHECK(std::isfinite(wetL[i]) && std::isfinite(wetR[i]));
                diff += std::fabs(wetL[i] - dryL[i]);
            }
            CHECK(diff > 1.0e-3);
        }

        auto stage = std::make_unique<rigs::AmpStage>();
        rigs::AmpStageConfig cfg {};
        cfg.fastPowerAmp = false;
        cfg.useCaptureRoom = true;
        cfg.useSpringReverb = true;
        cfg.enableDualMono = true;
        stage->Prepare(48000.0, cfg);
        rigs::AmpStageSettings s {};
        s.on = true;
        s.cabinetOn = true;
        s.oversampling = 1;
        s.spring = 0.3;
        s.room = 0.4;
        for (auto ampType : {rigs::Amp::HotRod, rigs::Amp::BritishCrunch, rigs::Amp::CaliforniaLead,
                             rigs::Amp::BassTubeStudio, rigs::Amp::BassRockStack, rigs::Amp::BassSolidPunch})
        {
            s.amp = ampType;
            stage->SetSettings(s);
            std::vector<float> in(2048, 0.0f), outL(2048, 0.0f), outR(2048, 0.0f);
            in[0] = fNan;
            in[1] = fInf;
            in[2] = -fInf;
            in[3] = 1.0e20f;
            in[4] = -1.0e20f;
            for (int n = 64; n < 2048; ++n)
                in[static_cast<std::size_t>(n)] = 0.15f * std::sin(2.0f * static_cast<float>(kPi) * 220.0f * n / 48000.0f);
            stage->Process(in.data(), outL.data(), outR.data(), 2048);
            for (int n = 0; n < 2048; ++n)
            {
                CHECK(std::isfinite(outL[static_cast<std::size_t>(n)]));
                CHECK(std::isfinite(outR[static_cast<std::size_t>(n)]));
            }
        }
        s.amp = rigs::Amp::HotRod;
        s.doubleMode = true;
        stage->SetSettings(s);
        std::vector<float> inL(512, 0.0f), inR(512, 0.0f), outL(512, 0.0f), outR(512, 0.0f);
        inL[0] = fNan;
        inR[0] = 1.0e20f;
        inL[1] = 1.0e20f;
        inR[1] = -fInf;
        stage->ProcessDual(inL.data(), inR.data(), outL.data(), outR.data(), 512);
        for (int n = 0; n < 512; ++n)
        {
            CHECK(std::isfinite(outL[static_cast<std::size_t>(n)]));
            CHECK(std::isfinite(outR[static_cast<std::size_t>(n)]));
        }
    }

    // 5. W3: RigToneCircuit, AmpStage, and RoomSend extreme setup rates / warmSeconds no float-cast-overflow.
    {
        rigs::RigToneCircuit eq;
        for (double badRate : { 1.0e12, pinf, -pinf, qnan, 0.0, -48000.0 })
        {
            eq.Prepare(badRate, false, false);
            eq.Set({qnan, pinf});
            CHECK(std::isfinite(eq.Mono(0.25)));
        }

        rigs::AmpStage::RoomSend send;
        for (double badRate : { 1.0e12, pinf, qnan, 0.0 })
        {
            send.Prepare(badRate);
            double l = 0.0, r = 0.0;
            send.Process(0.1, 0.1, l, r);
            CHECK(std::isfinite(l) && std::isfinite(r));
        }

        auto stage = std::make_unique<rigs::AmpStage>();
        rigs::AmpStageConfig extremeCfg {};
        extremeCfg.warmSeconds = 1.0e12;
        extremeCfg.fadeSeconds = 1.0e12;
        extremeCfg.controlSmoothSeconds = qnan;
        extremeCfg.useCaptureRoom = false;
        extremeCfg.useSpringReverb = false;
        stage->Prepare(1.0e12, extremeCfg);
        float in[16] {};
        float outL[16] {};
        float outR[16] {};
        in[0] = 0.1f;
        stage->Process(in, outL, outR, 16);
        for (int i = 0; i < 16; ++i)
            CHECK(std::isfinite(outL[i]) && std::isfinite(outR[i]));
    }
    // 6. BassSolidPunch PolyADAA latency sync: AmpRig::LatencySamples(), AmpStage::DelaySamples(),
    //    true wet-path delay (1x=8, 2x=15, 4x=17), mid-blend comb-free alignment, and TubeStudio <-> SolidPunch switch.
    {
        auto rig = std::make_unique<rigs::AmpRig>();
        rig->Prepare(96000.0, 48000.0);
        rig->SnapState(rigs::Amp::BassTubeStudio, {}, rigs::Cabinet::Bass115);
        CHECK(rig->LatencySamples() == 0);
        rig->SnapState(rigs::Amp::BassSolidPunch, {}, rigs::Cabinet::Bass410);
        CHECK(rig->LatencySamples() == 8);

        const rigs::AmpStageConfig cfg {1.0, 1.0, true, 0.0, 0.01, 0.015};
        for (const auto& [os, expectedDelay] : std::array<std::pair<int, int>, 3> {{{1, 8}, {2, 15}, {4, 17}}})
        {
            auto stage = std::make_unique<rigs::AmpStage>();
            stage->Prepare(48000.0, cfg);
            rigs::AmpStageSettings s;
            s.on = true;
            s.cabinetOn = false;
            s.amp = rigs::Amp::BassSolidPunch;
            s.oversampling = os;
            s.ampBlend = 0.0;
            stage->SetSettings(s);
            stage->Reset();
            CHECK(stage->DelaySamples() == expectedDelay);

            constexpr int kLen = 256;
            std::vector<float> in(kLen), outL(kLen), outR(kLen);
            for (int i = 0; i < kLen; ++i)
                in[static_cast<std::size_t>(i)] = static_cast<float>(0.3 * std::sin(2.0 * kPi * 196.0 * i / 48000.0));
            stage->Process(in.data(), outL.data(), outR.data(), kLen);
            for (int i = 0; i < kLen; ++i)
            {
                const float want = (i >= expectedDelay) ? in[static_cast<std::size_t>(i - expectedDelay)] : 0.0f;
                CHECK(outL[static_cast<std::size_t>(i)] == want && outR[static_cast<std::size_t>(i)] == want);
            }

            // True wet path (ampBlend = 1.0, cabinetOn = false): at 1x impulse onset/peak is exact DelaySamples().
            if (os == 1)
            {
                s.ampBlend = 1.0;
                stage->SetSettings(s);
                stage->Reset();
                constexpr int kSettle = 1024; // finish 10 ms bypass fade-in so ampMix == 1.0
                std::vector<float> impIn(kSettle + 32, 0.0f), impL(kSettle + 32, 0.0f), impR(kSettle + 32, 0.0f);
                impIn[kSettle] = 1.0e-6f;
                stage->Process(impIn.data(), impL.data(), impR.data(), kSettle + 32);
                double peakAbs = -1.0;
                double preMax = 0.0;
                int peakIdx = -1;
                for (int i = 0; i < 32; ++i)
                {
                    const double v = std::fabs(static_cast<double>(impL[static_cast<std::size_t>(kSettle + i)]));
                    if (i < expectedDelay)
                        preMax = std::fmax(preMax, v);
                    if (v > peakAbs)
                    {
                        peakAbs = v;
                        peakIdx = i;
                    }
                }
                CHECK(peakIdx == expectedDelay);
                CHECK(preMax < 0.4 * peakAbs);
            }

            // True wet-vs-dry phase alignment and comb-free mid-blend (ampBlend = 0.5) at 5 kHz & 10 kHz.
            auto measureToneComplex = [&](double blend, double freqHz) {
                s.ampBlend = blend;
                s.cabinetOn = false;
                s.room = 0.0;
                stage->SetSettings(s);
                stage->Reset();
                constexpr int kSettle = 2400;
                constexpr int kWin = 960;
                std::vector<float> bIn(kSettle + kWin), bL(kSettle + kWin), bR(kSettle + kWin);
                const double w = 2.0 * kPi * freqHz / 48000.0;
                for (int i = 0; i < kSettle + kWin; ++i)
                    bIn[static_cast<std::size_t>(i)] = static_cast<float>(1.0e-3 * std::sin(w * i));
                stage->Process(bIn.data(), bL.data(), bR.data(), kSettle + kWin);
                std::complex<double> acc {0.0, 0.0};
                for (int i = kSettle; i < kSettle + kWin; ++i)
                    acc += static_cast<double>(bL[static_cast<std::size_t>(i)]) * std::polar(1.0, -w * i);
                return acc * (2.0 / static_cast<double>(kWin));
            };
            for (double freqHz : { 5000.0, 10000.0 })
            {
                const std::complex<double> hLo = measureToneComplex(0.0, freqHz);
                const std::complex<double> hHi = measureToneComplex(1.0, freqHz);
                const std::complex<double> hMid = measureToneComplex(0.5, freqHz);
                const double w = 2.0 * kPi * freqHz / 48000.0;
                double dPhi = std::arg(hHi / hLo);
                const double delayDiffSamples = -dPhi / w;
                CHECK(std::fabs(delayDiffSamples) < 0.35);
                const double magMid = std::abs(hMid);
                const double magSum = 0.5 * (std::abs(hLo) + std::abs(hHi));
                CHECK(magMid > 0.95 * magSum);
            }

            // Also verify BassTubeStudio <-> BassSolidPunch snap/switch updates DelaySamples() cleanly.
            s.amp = rigs::Amp::BassTubeStudio;
            s.ampBlend = 1.0;
            stage->SetSettings(s);
            stage->Reset();
            const int tubeDelay = stage->DelaySamples();
            CHECK(tubeDelay == rigs::AmpStage::OversamplingDelaySamples(os));
            s.amp = rigs::Amp::BassSolidPunch;
            stage->SetSettings(s);
            stage->Reset();
            CHECK(stage->DelaySamples() == expectedDelay);
        }
    }
    std::printf("Adversarial Rigs, RoomSend, and InstrumentTaps safety checks passed\n");
}

} // namespace

int main()
{
    ClosedGuitarCabinets();
    OneMicrophoneFeedsBothSides();
    MovingAMicrophoneKeepsItsLevel();
    LiveMicrophoneMoves();
    LiveRoomMoves();
    CabinetTailMoves();
    CleanMasterTransitions();
    RoomScalesItsShare();
    RoomReprepareMatchesFresh();
    SwitchingCabinetsIsQuiet();
    OversampledAmpFoldsLittle();
    AmpStageGuitarAndBass();
    MicVolumePanAndPhase();
    IndependentAmpAndCabinetModes();
    RigRoomCost();
    SelectableOversamplingModes();
    ReusePreparedAmpRates();
    LowCpuHybridAndAdaptiveLeadModes();
    CleanHeadroomAndDriveDistinction();
    DriveProgression();
    DistortionRecoversBetweenStrokes();
    AmpStageCaptureRoomMode();
    CaptureRoomFollowsMicFaders();
    CaptureArrivalTimes();
    CommercialReleaseFixesTests();
    AmpAndCabinetMix();
    ActiveToneResponse();
    PickupTaps();
    ParallelAmpOutputs();
    for (int factor : {1, 2, 4})
        CabinetBypassPreservesAmpBlend(factor);
    AmpBypassReversesDryAlignment();
    LiveAmpReversal();
    AdversarialRigsAndTapsSafety();
    return protocodus::dsp::testing::Finish("ProtocodusDSP.Rigs");
}
