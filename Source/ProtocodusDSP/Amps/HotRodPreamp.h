#pragma once

// Fender's Hot Rod Deluxe preamp, from its first input to the phase
// inverter's coupling capacitor, as schematic 050397 rev B (1996) draws it
// (spec): four 12AX7 stages, the Volume and Drive paths, the tone stack, the
// relays and JFETs that make its three channels, and the zeners that catch
// its output.
//
//   V1A      input 1 (68 k || 68 k, 1 M), 100 k plate, 1.5 k and 47 uF.
//            Normal: 22 nF, 220 k, Volume 250 k. Drive: 1.5 nF, 180 k,
//            Drive 250 k. K1A takes one wiper to 180 k and 10 k into V1B.
//   V1B      100 k plate, 1.5 k unbypassed (the Bright switch is out, as
//            the drawing's test conditions have it, and left out), into
//            the tone stack: 250 pF to Treble 250 k, 130 k to the bass and
//            middle caps, 100 nF to the treble's foot and Bass 250 k, 22 nF
//            to Middle 25 k, 220 k from the treble's foot to ground; the
//            treble's wiper through 100 k to V2A, where K1B grounds 250 pF
//            in Drive.
//   V2A      100 k plate, 1.5 k; More Drive's JFET Q1 puts 1 uF across it.
//            47 nF and 1 M; Normal takes the output from there through
//            130 k (K2A), Drive through K2B and 100 k into V2B (220 k).
//   V2B      100 k plate, 1.5 k; More Drive's Q2 puts 22 uF across it.
//            100 k, 47 nF, Master 100 k with 390 pF from its top to its
//            wiper, and 47 k to K2A.
//   output   K2A's common: the effects send's 47 k + 2.7 k divider, two 15 V
//            zeners back to back to ground, then 220 k to the inverter's
//            input, with the reverb return's 470 k (the reverb is off) and
//            47 pF to ground.
//
// The circuits. A TubeCircuit each for V1A, V1B with the tone stack, and
// V2A and V2B with the output (the zeners need V2B's and V2A's paths in one
// circuit), joined at the V1B and V2A grids as TubeCircuit describes. Each
// tube's capacitances: V1A's and V2B's in their own circuits, and at V1B's
// and V2A's grids, which another circuit drives, the Miller capacitance
// Cgk + Cgp (1 + |A|) to ground, A the stage's gain at idle with its
// bypass shorted, as Prepare measures it (More Drive changes V2A's).
//
// Switches. A relay contact is 1 ohm closed (estimate: below anything the
// circuit can tell from a short) and open 10 G; a J111 is 30 ohms on (spec:
// its rDS(on) maximum). A zener is its 15 V breakdown (spec: 1N5245B) as an
// ideal source behind its partner's forward junction, a 1N4148 (sibling).
//
// The tubes. The drawing's readings (Note 4: Drive, every control at half,
// 4 mV at 1 kHz) put each stage's gain within 9 % of what tubes::k12AX7EHX
// gives, where k12AX7's V1A runs 30 % over: a caller builds the preamp on
// the first.
//
// The pots' codes: 15A and 30A are audio tapers with 15 and 30 % of the
// track at half rotation, B linear (estimate: the usual reading of the
// codes Fender prints). The inverter's own input load, its grid leak
// bootstrapped by the long tail, is left to the PushPullAmp that follows
// (estimate: several megohms against this output's 150 k).

#include "ProtocodusDSP/Amps/TubeCircuit.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Semiconductors/Diode.h"
#include "ProtocodusDSP/Tubes/Triode.h"

namespace protocodus::dsp::amps {

// An audio taper with `half` of the track at half rotation:
// (a^p - 1) / (a - 1), a = (1 / half - 1)^2.
inline double AudioTaper(double position, double half) noexcept
{
    const double pos = math::IsFinite(position) ? math::Clamp(position, 0.0, 1.0) : 0.5;
    const double root = 1.0 / half - 1.0, a = root * root;
    return (math::Exp2(pos * math::Log2(a)) - 1.0) / (a - 1.0);
}

class HotRodPreamp
{
public:
    enum class Channel
    {
        Normal,
        Drive,
        MoreDrive,
    };

    // Knob positions, 0 to 1.
    struct Controls
    {
        double volume = 0.5, drive = 0.5, treble = 0.5, bass = 0.5, middle = 0.5, master = 0.5;

        bool operator==(const Controls& o) const noexcept
        {
            return volume == o.volume && drive == o.drive && treble == o.treble && bass == o.bass
                && middle == o.middle && master == o.master;
        }
    };

    // Builds the circuits, once for each preamp object. The tube model
    // must outlive it.
    void Build(const tubes::TriodeModel& tube) noexcept
    {
        triode = &tube;
        // A zener's forward junction from 1 V reverse, where it passes only
        // its saturation current, to 2 V forward, amps more than the 47 k
        // and 100 k around it can bring.
        junction.Prepare(semiconductors::k1N4148, -1.0, 2.0);
        BuildFirst();
        BuildSecond();
        BuildThird();
    }

    // Discretises at the rate and settles with the supply's node X at
    // `supplyVolts`; as often as the rate changes.
    void Prepare(double sampleRate, double supplyVolts) noexcept
    {
        rate = (math::IsFinite(sampleRate) && sampleRate > 0.0) ? sampleRate : 48000.0;
        SetSupply(supplyVolts);
        first.SetInput(firstIn, 0.0);
        second.SetInput(secondIn, 0.0);
        third.SetInput(thirdIn, 0.0);
        third.SetInput(zenerHigh, kZener);
        third.SetInput(zenerLow, -kZener);
        // Clear cross-stage cathode feedback so re-Prepare matches a fresh instance.
        first.SetCathode(v1bLoad, 0.0);
        second.SetCathode(v2aLoad, 0.0);
        ApplyControls();
        // V2A's gain with and without More Drive's bypass, then V1B's, each
        // with the stage after it settled.
        const Channel chosen = channel;
        for (Channel c : {Channel::Drive, Channel::MoreDrive})
        {
            channel = c;
            ApplyChannel();
            third.Prepare(rate);
            third.Process();
            secondMiller[c == Channel::MoreDrive] = Miller(third.IncrementalGain(thirdIn, v2aPlate));
        }
        channel = chosen;
        ApplyChannel();
        third.Prepare(rate);
        second.Circuit().SetReactance(secondMillerCap, secondMiller[channel == Channel::MoreDrive]);
        second.Prepare(rate);
        second.Process();
        first.Circuit().SetReactance(firstMillerCap, Miller(second.IncrementalGain(secondIn, v1bPlate)));
        first.Prepare(rate);
        Settle();
    }

    void SetSupply(double volts) noexcept
    {
        const double safe = math::IsFinite(volts) ? math::Clamp(volts, 0.0, 2000.0) : 0.0;
        first.SetInput(firstSupply, safe);
        second.SetInput(secondSupply, safe);
        third.SetInput(thirdSupply, safe);
    }

    // Control rate. A change of channel switches the relays and JFETs as
    // the footswitch does, without settling.
    void SetChannel(Channel c) noexcept
    {
        if (c == channel)
            return;
        channel = c;
        if (!triode)
            return;
        ApplyChannel();
        second.Circuit().SetReactance(secondMillerCap, secondMiller[channel == Channel::MoreDrive]);
        first.Update();
        second.Update();
        third.Update();
    }

    void SetControls(const Controls& c) noexcept
    {
        if (controlsApplied && c == controls)
            return;
        controls = c;
        if (!triode)
            return;
        ApplyControls();
        first.Update();
        second.Update();
        third.Update();
    }

    // One sample: the guitar's volts at input 1. Returns the volts into
    // the inverter's coupling capacitor.
    double Process(double guitar) noexcept
    {
        const double safeGuitar = math::IsFinite(guitar) ? math::Clamp(guitar, -kMaxGuitarVolts, kMaxGuitarVolts) : 0.0;
        first.SetInput(firstIn, safeGuitar);
        first.Process();
        second.SetInput(secondIn, first.Output(v1bGrid));
        second.Process();
        third.SetInput(thirdIn, second.Output(v2aGrid));
        third.Process();
        first.SetCathode(v1bLoad, second.Output(v1bCathode));
        second.SetCathode(v2aLoad, third.Output(v2aCathode));
        const double out = third.Output(drive);
        if (!math::IsFinite(out))
        {
            Reset();
            return 0.0;
        }
        return out;
    }

    // The current the preamp draws from node X this sample, amps.
    double SupplyCurrent() const noexcept
    {
        const double total = first.Output(firstDraw) + second.Output(secondDraw) + third.Output(thirdDraw);
        return math::IsFinite(total) ? math::Clamp(total, -2.0, 2.0) : 0.0;
    }

    // The operating point with the inputs as they are: each circuit with
    // the cathode of the stage it drives.
    void Settle() noexcept
    {
        third.Settle();
        second.SetCathode(v2aLoad, third.Output(v2aCathode));
        second.Settle();
        first.SetCathode(v1bLoad, second.Output(v1bCathode));
        first.Settle();
        third.Process();
        second.Process();
        first.Process();
        second.SetCathode(v2aLoad, third.Output(v2aCathode));
        first.SetCathode(v1bLoad, second.Output(v1bCathode));
        third.Settle();
        second.Settle();
        first.Settle();
        idleFirst = first.SaveIdle();
        idleSecond = second.SaveIdle();
        idleThird = third.SaveIdle();
        hasIdle = true;
    }

    // Restores the last settled idle tube operating point in O(1) without solving,
    // then re-applies the active channel and control settings.
    void Reset() noexcept
    {
        if (!hasIdle)
            return;
        first.RestoreIdle(idleFirst);
        second.RestoreIdle(idleSecond);
        third.RestoreIdle(idleThird);
        first.SetCathode(v1bLoad, second.Output(v1bCathode));
        second.SetCathode(v2aLoad, third.Output(v2aCathode));
        ApplyChannel();
        second.Circuit().SetReactance(secondMillerCap, secondMiller[channel == Channel::MoreDrive]);
        ApplyControls();
        first.Update();
        second.Update();
        third.Update();
    }

    // Test points, after a sample: TP2, TP4, TP5, TP7, TP8, TP10, TP11, TP13,
    // and the cathodes of V1A, V1B, V2A and V2B (TP3, TP6, TP9, TP12).
    double V1APlate() const noexcept { return first.Output(v1aPlate); }
    double V1BGrid() const noexcept { return first.Output(v1bGrid); }
    double V1BPlate() const noexcept { return second.Output(v1bPlate); }
    double V2AGrid() const noexcept { return second.Output(v2aGrid); }
    double V2APlate() const noexcept { return third.Output(v2aPlate); }
    double V2BGrid() const noexcept { return third.Output(v2bGrid); }
    double V2BPlate() const noexcept { return third.Output(v2bPlate); }
    double Send() const noexcept { return third.Output(send); }
    double Cathode(int tube) const noexcept
    {
        switch (tube)
        {
            case 0: return first.Output(v1aCathode);
            case 1: return second.Output(v1bCathode);
            case 2: return third.Output(v2aCathode);
            default: return third.Output(v2bCathode);
        }
    }

private:
    static constexpr double kClosed = 1.0, kOpen = 1e10, kJfet = 30.0, kZener = 15.0;
    static constexpr double kMaxGuitarVolts = 200.0;

    double Miller(double gain) const noexcept
    {
        const auto& p = triode->Parameters();
        return p.cgk + p.cgp * (1.0 + math::Abs(gain));
    }

    void BuildFirst() noexcept
    {
        auto& c = first.Circuit();
        const auto& p = triode->Parameters();
        // 1 input, 2 grid, 3 plate, 4 cathode, 5 X, 6-8 Volume, 9-11 Drive,
        // 12 K1A's common, 13 V1B's grid.
        firstIn = c.AddVoltageInput(1);
        firstSupply = c.AddVoltageInput(5);
        c.AddResistor(1, 2, 34e3);
        c.AddResistor(2, 0, 1e6);
        c.AddCapacitor(2, 4, p.cgk);
        c.AddCapacitor(2, 3, p.cgp);
        c.AddCapacitor(3, 4, p.cpk);
        c.AddResistor(5, 3, 100e3);
        c.AddResistor(4, 0, 1.5e3);
        c.AddCapacitor(4, 0, 47e-6);
        c.AddCapacitor(3, 6, 22e-9);
        c.AddResistor(6, 7, 220e3);
        volumePot = c.AddPot(0, 8, 7, 250e3, circuits::Taper::Linear, 0.5);
        c.AddCapacitor(3, 9, 1.5e-9);
        c.AddResistor(9, 10, 180e3);
        drivePot = c.AddPot(0, 11, 10, 250e3, circuits::Taper::Linear, 0.5);
        k1aNormal = c.AddResistor(8, 12, kClosed);
        k1aDrive = c.AddResistor(11, 12, kOpen);
        c.AddResistor(12, 0, 180e3);
        c.AddResistor(12, 13, 10e3);
        firstMillerCap = c.AddCapacitor(13, 0, p.cgk + p.cgp);
        first.AddTriode(*triode, 2, 3, 4);
        v1bLoad = first.AddTriodeGrid(*triode, 13);
        v1bGrid = c.AddVoltageOutput(13);
        v1aPlate = c.AddVoltageOutput(3);
        v1aCathode = c.AddVoltageOutput(4);
        firstDraw = c.AddSourceCurrentOutput(firstSupply);
    }

    void BuildSecond() noexcept
    {
        auto& c = second.Circuit();
        const auto& p = triode->Parameters();
        // 1 V1B's grid, 2 X, 3 plate, 4 cathode, 5 treble top, 6 its wiper,
        // 7 its foot, 8 the slope resistor's end, 9 the middle's top,
        // 10 V2A's grid, 11 C3's foot.
        secondIn = c.AddVoltageInput(1);
        secondSupply = c.AddVoltageInput(2);
        c.AddResistor(2, 3, 100e3);
        c.AddResistor(4, 0, 1.5e3);
        c.AddCapacitor(3, 5, 250e-12);
        treblePot = c.AddPot(7, 6, 5, 250e3, circuits::Taper::Linear, 0.5);
        c.AddResistor(3, 8, 130e3);
        c.AddCapacitor(8, 7, 100e-9);
        c.AddCapacitor(8, 9, 22e-9);
        bassPot = c.AddPot(7, 9, 9, 250e3, circuits::Taper::Linear, 0.5);
        middlePot = c.AddPot(0, 9, 9, 25e3, circuits::Taper::Linear, 0.5);
        c.AddResistor(7, 0, 220e3);
        c.AddResistor(6, 10, 100e3);
        secondMillerCap = c.AddCapacitor(10, 0, p.cgk + p.cgp);
        c.AddCapacitor(10, 11, 250e-12);
        c.AddResistor(11, 0, 1e6);
        k1b = c.AddResistor(11, 0, kOpen);
        second.AddTriode(*triode, 1, 3, 4);
        v2aLoad = second.AddTriodeGrid(*triode, 10);
        v2aGrid = c.AddVoltageOutput(10);
        v1bPlate = c.AddVoltageOutput(3);
        v1bCathode = c.AddVoltageOutput(4);
        secondDraw = c.AddSourceCurrentOutput(secondSupply);
    }

    void BuildThird() noexcept
    {
        auto& c = third.Circuit();
        const auto& p = triode->Parameters();
        // 1 V2A's grid, 2 X, 3 plate, 4 cathode, 5 C8's foot, 6 after C2,
        // 7 K2B's common, 8 V2B's grid, 9 plate, 10 cathode, 11 C9's foot,
        // 12 after R25, 13 Master's top, 14 its wiper, 15 K2A's common,
        // 16 into the inverter, 17 and 18 the zeners' breakdowns.
        thirdIn = c.AddVoltageInput(1);
        thirdSupply = c.AddVoltageInput(2);
        zenerHigh = c.AddVoltageInput(17);
        zenerLow = c.AddVoltageInput(18);
        c.AddResistor(2, 3, 100e3);
        c.AddResistor(4, 0, 1.5e3);
        c.AddCapacitor(4, 5, 1e-6);
        q1 = c.AddResistor(5, 0, kOpen);
        c.AddCapacitor(3, 6, 47e-9);
        c.AddResistor(6, 0, 1e6);
        k2aNormal = c.AddResistor(6, 15, 130e3);
        k2bDrive = c.AddResistor(6, 7, kOpen);
        k2bNormal = c.AddResistor(7, 0, kClosed);
        c.AddResistor(7, 8, 100e3);
        c.AddResistor(8, 0, 220e3);
        c.AddCapacitor(8, 10, p.cgk);
        c.AddCapacitor(8, 9, p.cgp);
        c.AddResistor(2, 9, 100e3);
        c.AddResistor(10, 0, 1.5e3);
        c.AddCapacitor(10, 11, 22e-6);
        q2 = c.AddResistor(11, 0, kOpen);
        c.AddResistor(9, 12, 100e3);
        c.AddCapacitor(12, 13, 47e-9);
        masterPot = c.AddPot(0, 14, 13, 100e3, circuits::Taper::Linear, 0.5);
        c.AddCapacitor(13, 14, 390e-12);
        k2aDrive = c.AddResistor(14, 15, kOpen);
        c.AddResistor(15, 0, 47e3 + 2.7e3);
        c.AddResistor(15, 16, 220e3);
        c.AddResistor(16, 0, 470e3);
        c.AddCapacitor(16, 0, 47e-12);
        third.AddTriode(*triode, 1, 3, 4);
        third.AddTriode(*triode, 8, 9, 10);
        third.AddDiode(junction, 15, 17);
        third.AddDiode(junction, 18, 15);
        drive = c.AddVoltageOutput(16);
        v2aPlate = c.AddVoltageOutput(3);
        v2aCathode = c.AddVoltageOutput(4);
        v2bGrid = c.AddVoltageOutput(8);
        v2bPlate = c.AddVoltageOutput(9);
        v2bCathode = c.AddVoltageOutput(10);
        send = c.AddVoltageOutput(15);
        thirdDraw = c.AddSourceCurrentOutput(thirdSupply);
    }

    void ApplyChannel() noexcept
    {
        const bool normal = channel == Channel::Normal, more = channel == Channel::MoreDrive;
        auto& a = first.Circuit();
        a.SetResistance(k1aNormal, normal ? kClosed : kOpen);
        a.SetResistance(k1aDrive, normal ? kOpen : kClosed);
        second.Circuit().SetResistance(k1b, normal ? kOpen : kClosed);
        auto& c = third.Circuit();
        c.SetResistance(q1, more ? kJfet : kOpen);
        c.SetResistance(q2, more ? kJfet : kOpen);
        c.SetResistance(k2aNormal, normal ? 130e3 : kOpen);
        c.SetResistance(k2aDrive, normal ? kOpen : 47e3);
        c.SetResistance(k2bDrive, normal ? kOpen : kClosed);
        c.SetResistance(k2bNormal, normal ? kClosed : kOpen);
    }

    void ApplyControls() noexcept
    {
        controlsApplied = true;
        first.Circuit().SetPot(volumePot, AudioTaper(controls.volume, 0.15));
        first.Circuit().SetPot(drivePot, AudioTaper(controls.drive, 0.15));
        auto& b = second.Circuit();
        b.SetPot(treblePot, AudioTaper(controls.treble, 0.3));
        b.SetPot(bassPot, AudioTaper(controls.bass, 0.15));
        b.SetPot(middlePot, math::IsFinite(controls.middle) ? math::Clamp(controls.middle, 0.0, 1.0) : 0.5);
        third.Circuit().SetPot(masterPot, math::IsFinite(controls.master) ? math::Clamp(controls.master, 0.0, 1.0) : 0.5);
    }

    const tubes::TriodeModel* triode = nullptr;
    semiconductors::DiodeModel junction;
    double rate = 48000.0;
    Channel channel = Channel::Normal;
    Controls controls {};
    bool controlsApplied = false;
    double secondMiller[2] {};

    // V1A: 13 nodes, 7 reactive parts, the input and X in, V1B's grid,
    // V1A's plate and cathode and the supply's current out, V1A's two
    // currents and V1B's grid current.
    TubeCircuit<13, 7, 2, 4, 3> first;
    // V1B and the tone stack.
    TubeCircuit<11, 5, 2, 4, 3> second;
    // V2A, V2B, the output and its zeners.
    TubeCircuit<18, 8, 4, 8, 6> third;

    decltype(first)::IdleState idleFirst {};
    decltype(second)::IdleState idleSecond {};
    decltype(third)::IdleState idleThird {};
    bool hasIdle = false;

    int firstIn = 0, firstSupply = 0, volumePot = 0, drivePot = 0, k1aNormal = 0, k1aDrive = 0;
    int firstMillerCap = 0, v1bLoad = 0, v1bGrid = 0, v1aPlate = 0, v1aCathode = 0, firstDraw = 0;
    int secondIn = 0, secondSupply = 0, treblePot = 0, bassPot = 0, middlePot = 0, secondMillerCap = 0, k1b = 0;
    int v2aLoad = 0, v2aGrid = 0, v1bPlate = 0, v1bCathode = 0, secondDraw = 0;
    int thirdIn = 0, thirdSupply = 0, zenerHigh = 0, zenerLow = 0, q1 = 0, q2 = 0;
    int k2aNormal = 0, k2aDrive = 0, k2bDrive = 0, k2bNormal = 0, masterPot = 0;
    int drive = 0, v2aPlate = 0, v2aCathode = 0, v2bGrid = 0, v2bPlate = 0, v2bCathode = 0, send = 0, thirdDraw = 0;
};

} // namespace protocodus::dsp::amps
