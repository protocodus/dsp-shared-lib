#pragma once

// A California 100 W modern high-gain guitar preamp (dual-channel Rectifier /
// SLO heritage) modeled at the schematic level using TubeCircuit.
//
// Three channels share two TubeCircuit sub-networks separated at V2A's grid:
//   - Normal: Sparkling high-headroom clean (V1A -> cathode follower tone stack)
//   - Drive: Cascaded Vintage high-gain into V2A 39k cold clipper -> V2B CF -> TMB
//   - MoreDrive: Modern scorching lead with bright peaking + tight sub coupling
//
// No static/load-time globals; Rack C++17 compliant.

#include "ProtocodusDSP/Amps/HotRodPreamp.h"
#include "ProtocodusDSP/Amps/TubeCircuit.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Tubes/Triode.h"

namespace protocodus::dsp::amps {

class CaliforniaPreamp
{
public:
    enum class Channel
    {
        Normal,
        Drive,
        MoreDrive,
    };

    using Controls = HotRodPreamp::Controls;

    // Builds both circuits once. `tube` must outlive the preamp.
    void Build(const tubes::TriodeModel& tube) noexcept
    {
        triode = &tube;
        BuildFirst();
        BuildSecond();
    }

    void Prepare(double sampleRate, double supplyVolts) noexcept
    {
        rate = (math::IsFinite(sampleRate) && sampleRate > 0.0) ? sampleRate : 48000.0;
        SetSupply(supplyVolts);
        first.SetInput(firstIn, 0.0);
        second.SetInput(secondIn, 0.0);
        first.SetCathode(v2aLoad, 0.0);
        ApplyChannel();
        ApplyControls();

        const Channel chosen = channel;
        for (Channel c : {Channel::Normal, Channel::Drive, Channel::MoreDrive})
        {
            channel = c;
            ApplyChannel();
            second.Prepare(rate);
            second.Process();
            v1bMiller[static_cast<int>(c)] = Miller(second.IncrementalGain(secondIn, v2aPlate));
        }
        channel = chosen;
        ApplyChannel();
        second.Prepare(rate);
        first.Circuit().SetReactance(v1bMillerCap, v1bMiller[static_cast<int>(channel)]);
        first.Prepare(rate);
        Settle();
    }

    void SetSupply(double volts) noexcept
    {
        const double safe = math::IsFinite(volts) ? math::Clamp(volts, 0.0, 2000.0) : 0.0;
        first.SetInput(firstSupply, safe);
        second.SetInput(secondSupply, safe);
    }

    void SetChannel(Channel c) noexcept
    {
        if (c == channel)
            return;
        channel = c;
        if (!triode)
            return;
        ApplyChannel();
        first.Circuit().SetReactance(v1bMillerCap, v1bMiller[static_cast<int>(channel)]);
        first.Update();
        second.Update();
    }

    void SetControls(const Controls& c) noexcept
    {
        if (controlsApplied && appliedChannel == channel && c == controls)
            return;
        controls = c;
        if (!triode)
            return;
        ApplyControls();
        first.Update();
        second.Update();
    }

    double Process(double guitar) noexcept
    {
        const double safeGuitar = math::IsFinite(guitar) ? math::Clamp(guitar, -kMaxGuitarVolts, kMaxGuitarVolts) : 0.0;
        first.SetInput(firstIn, safeGuitar);
        first.Process();
        second.SetInput(secondIn, first.Output(v2aGrid));
        second.Process();
        first.SetCathode(v2aLoad, second.Output(v2aCathode));
        const double out = second.Output(drive);
        if (!math::IsFinite(out))
        {
            Reset();
            return 0.0;
        }
        return out;
    }

    double SupplyCurrent() const noexcept
    {
        const double total = first.Output(firstDraw) + second.Output(secondDraw);
        return math::IsFinite(total) ? math::Clamp(total, -2.0, 2.0) : 0.0;
    }

    void Settle() noexcept
    {
        second.Settle();
        first.SetCathode(v2aLoad, second.Output(v2aCathode));
        first.Settle();
        second.Process();
        first.Process();
        first.SetCathode(v2aLoad, second.Output(v2aCathode));
        second.Settle();
        first.Settle();
        idleFirst = first.SaveIdle();
        idleSecond = second.SaveIdle();
        hasIdle = true;
    }

    void Reset() noexcept
    {
        if (!hasIdle)
            return;
        first.RestoreIdle(idleFirst);
        second.RestoreIdle(idleSecond);
        first.SetCathode(v2aLoad, second.Output(v2aCathode));
        ApplyChannel();
        first.Circuit().SetReactance(v1bMillerCap, v1bMiller[static_cast<int>(channel)]);
        ApplyControls();
        first.Update();
        second.Update();
    }

private:
    static constexpr double kClosed = 1.0, kOpen = 1e10;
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
        // 1 guitar in, 2 V1A grid, 3 V1A plate, 4 V1A cathode, 5 X supply,
        // 6 Gain pot top, 7 Gain wiper, 8 V1B grid, 9 V1B plate, 10 V1B cathode,
        // 11 V1B boost bypass node, 12 V1B coupled output, 13 V2A grid.
        firstIn = c.AddVoltageInput(1);
        firstSupply = c.AddVoltageInput(5);
        c.AddResistor(1, 2, 47e3);
        c.AddResistor(2, 0, 1e6);
        c.AddCapacitor(2, 4, p.cgk);
        c.AddCapacitor(2, 3, p.cgp);
        c.AddCapacitor(3, 4, p.cpk);
        // V1A: 150k plate, 1.8k || 22uF cathode for thick clean headroom.
        c.AddResistor(5, 3, 150e3);
        c.AddResistor(4, 0, 1.8e3);
        c.AddCapacitor(4, 0, 22e-6);
        // Gain pot with tame 100pF bright cap and warm 470k/220pF peaker.
        c.AddCapacitor(3, 6, 22e-9);
        c.AddResistor(6, 0, 1e6);
        gainPot = c.AddPot(0, 7, 6, 1e6, circuits::Taper::Linear, 0.5);
        c.AddCapacitor(6, 7, 100e-12);
        // 470k/220pF treble peaker into V1B or Normal bypass directly to V2A.
        c.AddResistor(7, 8, 470e3);
        c.AddCapacitor(7, 8, 220e-12);
        c.AddResistor(8, 0, 470e3);
        kNormalBypass = c.AddResistor(7, 13, kOpen);
        // V1B: 220k plate (high gain) + 39k SLO/California cold-clipper cathode
        // (with switchable 680R || 1uF Modern bypass). Keeping 39k fixed avoids
        // DC operating-point jumps on channel switches.
        c.AddResistor(5, 9, 220e3);
        c.AddCapacitor(8, 10, p.cgk);
        c.AddCapacitor(8, 9, p.cgp);
        c.AddCapacitor(9, 10, p.cpk);
        c.AddResistor(10, 0, 39e3);
        c.AddCapacitor(10, 11, 1.0e-6);
        kModernCathode = c.AddResistor(11, 0, kOpen);
        // Coupling (10 nF) into V2A grid (fc ~34 Hz keeps palm mutes fast and bass punchy).
        c.AddCapacitor(9, 12, 10.0e-9);
        c.AddResistor(12, 0, 470e3);
        kDriveStage = c.AddResistor(12, 13, 22e3);
        c.AddResistor(13, 0, 1e6);
        v1bMillerCap = c.AddCapacitor(13, 0, p.cgk + p.cgp);

        first.AddTriode(*triode, 2, 3, 4);
        first.AddTriode(*triode, 8, 9, 10);
        v2aLoad = first.AddTriodeGrid(*triode, 13);
        v2aGrid = c.AddVoltageOutput(13);
        firstDraw = c.AddSourceCurrentOutput(firstSupply);
    }

    void BuildSecond() noexcept
    {
        auto& c = second.Circuit();
        const auto& p = triode->Parameters();
        // 1 V2A grid, 2 X supply, 3 V2A plate / V2B grid, 4 V2A cathode,
        // 5 cold-clipper bypass node, 6 V2B cathode, 7 treble top, 8 treble wiper,
        // 9 mid/bass node, 10 slope node, 11 tone bottom, 12 Master top, 13 Master wiper.
        secondIn = c.AddVoltageInput(1);
        secondSupply = c.AddVoltageInput(2);
        // V2A recovery stage: 100k plate, fixed 1.5k DC cathode (prevents channel
        // switch DC thumps) with AC bypass cap + cathode follower V2B.
        c.AddResistor(2, 3, 100e3);
        kColdCathode = c.AddResistor(4, 0, 1.5e3);
        c.AddCapacitor(4, 5, 2.2e-6);
        kNormalCathodeBypass = c.AddResistor(5, 0, kClosed);
        c.AddCapacitor(1, 3, p.cgp);
        c.AddCapacitor(1, 4, p.cgk);
        c.AddCapacitor(3, 4, p.cpk);
        // V2B cathode follower: 100k load driving California FMV tone stack (39k slope).
        c.AddResistor(6, 0, 100e3);
        c.AddCapacitor(3, 6, p.cgk);
        c.AddCapacitor(3, 2, p.cgp);
        // Thick California tone stack: 39k slope, 500pF treble, 22nF bass/mid.
        c.AddCapacitor(6, 7, 500e-12);
        c.AddResistor(6, 10, 39e3);
        c.AddCapacitor(10, 11, 22e-9);
        c.AddCapacitor(10, 9, 22e-9);
        treblePot = c.AddPot(11, 8, 7, 250e3, circuits::Taper::Linear, 0.5);
        bassPot = c.AddPot(11, 9, 9, 250e3, circuits::Taper::Linear, 0.5);
        middlePot = c.AddPot(0, 9, 9, 25e3, circuits::Taper::Linear, 0.5);
        c.AddResistor(11, 0, 1e7);
        // Master volume into 100W power stage.
        c.AddCapacitor(8, 12, 22e-9);
        masterPot = c.AddPot(0, 13, 12, 500e3, circuits::Taper::Linear, 0.5);

        second.AddTriode(*triode, 1, 3, 4);
        second.AddTriode(*triode, 3, 2, 6);
        drive = c.AddVoltageOutput(13);
        v2aPlate = c.AddVoltageOutput(3);
        v2aCathode = c.AddVoltageOutput(4);
        secondDraw = c.AddSourceCurrentOutput(secondSupply);
    }

    void ApplyChannel() noexcept
    {
        const bool normal = channel == Channel::Normal;
        const bool more = channel == Channel::MoreDrive;
        auto& a = first.Circuit();
        // Sparkling high-headroom clean on Normal, muscular crunch on Drive,
        // and tight modern high-gain saturation on MoreDrive.
        a.SetResistance(kNormalBypass, normal ? 330e3 : kOpen);
        a.SetResistance(kDriveStage, normal ? kOpen : (more ? 10e3 : 15e3));
        a.SetResistance(kModernCathode, more ? 680.0 : kOpen);

        auto& b = second.Circuit();
        b.SetResistance(kColdCathode, 1.5e3);
        b.SetResistance(kNormalCathodeBypass, normal ? 2.2e3 : (more ? 330.0 : 1.2e3));
    }

    void ApplyControls() noexcept
    {
        controlsApplied = true;
        appliedChannel = channel;
        const double gainTaper = (channel == Channel::Normal)
            ? AudioTaper(controls.volume, 0.10)
            : (channel == Channel::MoreDrive
                   ? AudioTaper(controls.drive, 0.30)
                   : AudioTaper(controls.drive, 0.18));
        first.Circuit().SetPot(gainPot, gainTaper);
        auto& b = second.Circuit();
        b.SetPot(treblePot, AudioTaper(controls.treble, 0.28));
        b.SetPot(bassPot, AudioTaper(controls.bass, 0.16));
        b.SetPot(middlePot, math::IsFinite(controls.middle) ? math::Clamp(controls.middle, 0.0, 1.0) : 0.5);
        b.SetPot(masterPot, AudioTaper(controls.master, 0.18));
    }

    const tubes::TriodeModel* triode = nullptr;
    double rate = 48000.0;
    Channel channel = Channel::Normal;
    Channel appliedChannel = Channel::Normal;
    Controls controls {};
    bool controlsApplied = false;
    double v1bMiller[3] {};

    TubeCircuit<13, 13, 2, 2, 5> first;
    TubeCircuit<13, 10, 2, 4, 4> second;

    decltype(first)::IdleState idleFirst {};
    decltype(second)::IdleState idleSecond {};
    bool hasIdle = false;

    int firstIn = 0, firstSupply = 0, gainPot = 0;
    int kDriveStage = 0, kNormalBypass = 0, kModernCathode = 0;
    int v1bMillerCap = 0, v2aLoad = 0, v2aGrid = 0, firstDraw = 0;

    int secondIn = 0, secondSupply = 0, kColdCathode = 0, kNormalCathodeBypass = 0;
    int treblePot = 0, bassPot = 0, middlePot = 0, masterPot = 0;
    int drive = 0, v2aPlate = 0, v2aCathode = 0, secondDraw = 0;
};

} // namespace protocodus::dsp::amps
