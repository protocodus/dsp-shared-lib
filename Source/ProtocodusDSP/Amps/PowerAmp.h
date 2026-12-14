#pragma once

// A push-pull tube power amp, from its phase inverter's input to the
// speaker, with the supply that sags under it.
//
// Two circuits, each solved every sample:
//
//   amp       one TubeCircuit from the drive's coupling capacitor to the
//             speaker, so the feedback loop closes within each sample: the
//             long-tailed pair with its triodes' interelectrode
//             capacitances, the tail and the feedback node, presence, the
//             coupling capacitors, bias feeds and grid stoppers, the power
//             tubes with their grids, so they conduct, charge the coupling
//             capacitors and block as real ones do, their screen resistors,
//             the output transformer as two ideal half-windings on one
//             secondary with the windings' resistance, leakage and
//             magnetising inductance, and the speaker cabinet as its load.
//             The power tubes' own capacitances sit ahead of their grid
//             stoppers, and where a design has them, flyback diodes catch
//             a plate the transformer swings below ground.
//   supply    a LinearCircuit from the rectifier through the reservoir,
//             the choke, the dropping resistors and their capacitors; each
//             stage's current loads it, so B+ and the screens sag.
//
// They join one sample late, through the tens of microfarads that hold the
// supply's voltages. The feedback loop cannot: split there, the sample's
// delay turns into phase that makes the loop oscillate into a speaker,
// whose coil raises the loop's gain at the top of the band.
//
// The rectifier is a full-wave bridge into the reservoir, averaged over the
// mains cycle: sag, not ripple. With the winding's peak Vm, its resistance R
// and the diodes conducting while the mains exceeds the reservoir, for half
// an angle t either side of each peak, the reservoir's top stands at
// Vm cos t and takes I = 2 Vm (sin t - t cos t) / (pi R), the closed form of
// a capacitor-input rectifier whose ripple is small. Between peaks the load
// discharges the reservoir by I / (2 f C), so its mean sits I / (4 f C) below
// that top: a resistance in series. The winding's leakage inductance, which
// lowers B+ a little further, is left out.

#include "ProtocodusDSP/Amps/TubeCircuit.h"
#include "ProtocodusDSP/Circuits/LinearCircuit.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/HermiteTable.h"
#include "ProtocodusDSP/Math/Simd.h"
#include "ProtocodusDSP/Semiconductors/Diode.h"
#include "ProtocodusDSP/Speakers/Loudspeaker.h"
#include "ProtocodusDSP/Tubes/Pentode.h"
#include "ProtocodusDSP/Tubes/Triode.h"

namespace protocodus::dsp::amps {

enum class PowerAmpMode
{
    FullCircuit,
    FastImplicit,
};

struct PushPullDesign
{
    // The phase inverter: a long-tailed pair fed from the supply's node Y.
    double inputCap;                // the drive to the first grid
    double plateFirst, plateSecond; // plate resistors, driven side first
    double cathodeResistor;         // both cathodes to the tail node
    double tailResistor;            // the tail node to the feedback node
    double feedbackShunt;           // the feedback node to ground
    double gridLeak;                // each grid to the tail node
    double secondGridCap;           // the other grid to the feedback node
    double plateCap;                // across the two plates; 0 for none
    // Negative feedback from the speaker output, and presence: a capacitor
    // from the feedback node through a rheostat to ground.
    double feedbackResistor;
    double presenceCap, presenceOhms;
    // Into the power tubes. With an idle current the bias is set as a
    // technician sets it, to the voltage that gives each power tube that
    // cathode current with no signal, starting from biasVolts; with none
    // the bias is biasVolts, fixed by the amp's own divider.
    double couplingCap, biasFeed, gridStopper, biasVolts, idleCurrent;
    // The output stage.
    int tubesPerSide;
    double screenResistor;
    // A diode from ground to each plate, which catches the plate when the
    // transformer's inductance flies it below ground; saturation 0 for none.
    semiconductors::DiodeParameters flyback;
    double plateToPlate, ratedLoad; // the transformer's primary impedance at its rated load
    double primaryResistance;       // each half
    double secondaryResistance;
    double leakage;                 // the whole primary, secondary shorted, henries
    double magnetising;             // the whole primary, henries
    // The supply: the high-voltage winding's peak at the mains less the
    // bridge's two diodes, its resistance with the primary's reflected
    // through the turns ratio squared, the mains frequency and the
    // reservoir; the choke to the screens' node Z and its capacitor; a
    // resistor to the inverter's node Y and its capacitor; a resistor to
    // the preamp's node X and its capacitor.
    double rectifierPeak, windingResistance, mainsHz, reservoir;
    double chokeHenries, chokeOhms, screenCap;
    double inverterDrop, inverterCap;
    double preampDrop, preampCap;
};

class PushPullAmp
{
public:
    // Builds the circuits, once for each amp object. The tube models must
    // outlive the amp; the power tube model is for all the tubes on one
    // side together (tubes::InParallel). With no driver the load is a
    // resistor of the rated impedance, as an amp's output is specified.
    void Build(const tubes::TriodeModel& inverterTube, const tubes::PentodeModel& powerTubes,
               const PushPullDesign& design, const speakers::DriverParameters* driver,
               const speakers::Cabinet& cabinet) noexcept
    {
        invTube = &inverterTube;
        pwrTubes = &powerTubes;
        d = design;
        invRectifierPeak = 1.0 / d.rectifierPeak;
        rectifierScale = 2.0 * d.rectifierPeak / (math::kPi * d.windingResistance);
        halfTurns = 0.5 * math::Sqrt(d.plateToPlate / d.ratedLoad);
        toSecondary = 1.0 / (4.0 * halfTurns * halfTurns);
        // The output transformer's primary makes the currents a poor
        // unknown (TubeCircuit::SolveForVoltages).
        amp.SolveForVoltages();
        BuildInverter(inverterTube);
        BuildOutput(powerTubes, driver, cabinet);
        amp.MarkRuntimeOutputs();
        RegisterDiagnostics();
        BuildFastLoad(driver, cabinet);
        BuildSupply();
        hasFlyback = d.flyback.saturation > 0.0;
        if (hasFlyback)
        {
            semiconductors::DiodeParameters flyEff = d.flyback;
            flyEff.resistance += d.primaryResistance;
            flybackFast.Prepare(flyEff, -2.0, 20.0);
        }
    }

    // Setup/control-path only (re-settles the amp); do not call per-sample on the audio thread.
    void SetMode(PowerAmpMode newMode) noexcept
    {
        if (newMode == mode)
            return;
        mode = newMode;
        if (hasIdle)
        {
            if (mode == PowerAmpMode::FullCircuit && fullCircuitDirty)
            {
                amp.Update();
                fullCircuitDirty = false;
            }
            else if (mode == PowerAmpMode::FastImplicit && fastLoadDirty)
            {
                loadCkt.Update();
                fastLoadDirty = false;
            }
            Settle();
        }
    }

    PowerAmpMode Mode() const noexcept { return mode; }

    // Discretises at the rate and settles at idle with the preamp drawing
    // `preampIdle` amps; as often as the rate changes.
    void Prepare(double sampleRate, double preampIdle) noexcept
    {
        rate = math::IsFinite(sampleRate) ? math::Clamp(sampleRate, 8000.0, 384000.0) : 48000.0;
        if (hasPresence)
        {
            const double ohms = math::Max(d.presenceOhms * (1.0 - lastPresence), 1.0);
            amp.Circuit().SetResistance(presenceResistor, ohms);
            loadCkt.SetResistance(fastPresenceRes, ohms);
        }
        amp.Circuit().Prepare(rate);
        supply.Prepare(rate);
        loadCkt.Prepare(rate);
        fullCircuitDirty = false;
        fastLoadDirty = false;
        preampCurrent = math::IsFinite(preampIdle) ? math::Clamp(preampIdle, -kMaxPreampAmps, kMaxPreampAmps) : 0.0;
        Settle();
    }

    // Another cabinet of drivers in place of the one built with, at control
    // rate, for an amp built with a driver. Its parts keep their history,
    // so the change makes a transient: the caller fades over it.
    void SetLoad(const speakers::DriverParameters& driver, const speakers::Cabinet& cabinet) noexcept
    {
        const auto load = speakers::Load(driver, cabinet);
        velocityPerVolt = load.velocityPerVolt;
        speakers::SetLoudspeaker(amp.Circuit(), speakerParts, load);
        speakers::SetLoudspeaker(loadCkt, fastSpeakerParts, load);
        if (mode == PowerAmpMode::FullCircuit)
        {
            amp.Update();
            fullCircuitDirty = false;
            fastLoadDirty = true;
        }
        else
        {
            loadCkt.Update();
            fastLoadDirty = false;
            fullCircuitDirty = true;
        }
    }

    // 0 to 1; the rheostat's resistance falls as presence rises (linear).
    void SetPresence(double position) noexcept
    {
        if (!math::IsFinite(position))
            return;
        const double clamped = math::Clamp(position, 0.0, 1.0);
        if (hasPresence && clamped == lastPresence)
            return;
        lastPresence = clamped;
        hasPresence = true;
        if (!invTube)
            return;
        const double ohms = math::Max(d.presenceOhms * (1.0 - clamped), 1.0);
        amp.Circuit().SetResistance(presenceResistor, ohms);
        loadCkt.SetResistance(fastPresenceRes, ohms);
        if (!hasIdle)
            return;
        if (mode == PowerAmpMode::FullCircuit)
        {
            amp.Update();
            fullCircuitDirty = false;
            fastLoadDirty = true;
        }
        else
        {
            loadCkt.Update();
            fastLoadDirty = false;
            fullCircuitDirty = true;
        }
    }

    // One sample: `drive` volts at the inverter's input capacitor, and the
    // current the preamp draws from node X. Returns the speaker's voltage.
    double Process(double drive, double preampAmps) noexcept
    {
        const double safeDrive = math::IsFinite(drive) ? math::Clamp(drive, -kMaxDriveVolts, kMaxDriveVolts) : 0.0;
        const double safePreamp = math::IsFinite(preampAmps) ? math::Clamp(preampAmps, -kMaxPreampAmps, kMaxPreampAmps) : 0.0;
        if (mode == PowerAmpMode::FastImplicit)
            return ProcessFast(safeDrive, safePreamp);
        preampCurrent = safePreamp;
        RunSupply();
        amp.SetInput(inDrive, safeDrive);
        SupplyAmp();
        amp.Process();
        const double out = amp.Output(speakerOutput);
        const double mot = amp.Output(motionalOutput);
        if (!math::IsFinite(out) || !math::IsFinite(mot))
        {
            Reset();
            return 0.0;
        }
        return out;
    }

    // Each cone's velocity this sample, m/s.
    double ConeVelocity() const noexcept
    {
        return (mode == PowerAmpMode::FastImplicit ? motionalLast : amp.Output(motionalOutput)) * velocityPerVolt;
    }

    // The preamp's supply, node X, as of the last sample.
    double PreampSupply() const noexcept { return supplyVolts[kX]; }

    // What the supply and the tubes stand at, for tests and meters.
    double BPlus() const noexcept { return supplyVolts[kBPlus]; }
    double ScreenSupply() const noexcept { return supplyVolts[kScreen]; }
    double InverterSupply() const noexcept { return supplyVolts[kY]; }
    double PlateCurrent(int side) const noexcept
    {
        if (mode == PowerAmpMode::FastImplicit)
            return side == 0 ? ipLastA : ipLastB;
        return amp.Current(side == 0 ? tubeA : tubeB, 0);
    }
    double ScreenCurrent(int side) const noexcept
    {
        if (mode == PowerAmpMode::FastImplicit)
            return side == 0 ? ig2LastA : ig2LastB;
        return amp.Current(side == 0 ? tubeA : tubeB, 1);
    }
    double InverterCurrent() const noexcept
    {
        if (mode == PowerAmpMode::FastImplicit)
            return idleInvCurrent;
        return amp.Current(triodeA, 0) + amp.Current(triodeB, 0);
    }
    double PowerGrid(int side) const noexcept
    {
        if (mode == PowerAmpMode::FastImplicit)
            return side == 0 ? gridLastA : gridLastB;
        return amp.Sensed(side == 0 ? tubeA : tubeB, 0);
    }
    double BiasVolts() const noexcept { return bias; }
    double InverterTail() const noexcept
    {
        return mode == PowerAmpMode::FastImplicit ? idleTailVolts : amp.Output(tailOutput);
    }
    double InverterPlate(int side) const noexcept
    {
        if (mode == PowerAmpMode::FastImplicit)
            return side == 0 ? invPlateLastA : invPlateLastB;
        return amp.Output(side == 0 ? plateOutputA : plateOutputB);
    }
    double PowerPlate(int side) const noexcept
    {
        if (mode == PowerAmpMode::FastImplicit)
            return side == 0 ? vPlateLastA : vPlateLastB;
        return amp.Output(side == 0 ? powerPlateA : powerPlateB);
    }

    // The idle operating point: the amp settles with the supply's voltages
    // and the supply with the amp's currents, until the supply stops moving.
    void Settle() noexcept
    {
        if (mode == PowerAmpMode::FastImplicit)
        {
            SettleFast();
            return;
        }
        SettleFull();
    }

    // Restores the last settled idle operating point in O(1) without solving.
    void Reset() noexcept
    {
        if (!hasIdle)
            return;
        if (mode == PowerAmpMode::FastImplicit)
        {
            supply.RestoreState(idle.supply);
            supplyVolts = idle.supplyVolts;
            rectifierTop = idle.rectifierTop;
            preampCurrent = idle.preampCurrent;
            loadCkt.RestoreState(idle.load);
            hpfX1 = hpfY1 = 0.0;
            lpY1 = 0.0;
            vBlockA = vBlockB = 0.0;
            lastISec = 0.0;
            iFlyLastA = iFlyLastB = 0.0;
            ipLastA = ipLastB = idleIp;
            ig2LastA = ig2LastB = idleIg2;
            gridLastA = gridLastB = bias;
            invPlateLastA = idlePlateVoltsA;
            invPlateLastB = idlePlateVoltsB;
            vPlateLastA = supplyVolts[kBPlus] - idleIp * d.primaryResistance;
            vPlateLastB = vPlateLastA;
            speakerLast = 0.0;
            motionalLast = 0.0;
            return;
        }
        amp.RestoreIdle(idle.amp);
        supply.RestoreState(idle.supply);
        supplyVolts = idle.supplyVolts;
        rectifierTop = idle.rectifierTop;
        preampCurrent = idle.preampCurrent;
    }

private:
    enum SupplyNode
    {
        kBPlus,
        kScreen,
        kY,
        kX,
        kTop,
    };

    enum
    {
        // The inverter.
        nDrive = 1,
        nY,
        nBias,
        nGridA,
        nGridB,
        nCathodes,
        nTail,
        nFeedback,
        nPresence,
        nPlateA,
        nPlateB,
        nCoupledA,
        nCoupledB,
        // The output stage.
        nPowerGridA,
        nPowerGridB,
        nBPlus,
        nScreen,
        nPowerPlateA,
        nPowerPlateB,
        nScreenA,
        nScreenB,
        nIdealA,
        nIdealB,
        nSecondary,
        nLeakage,
        nSpeaker,
        nCoil,
        nMotional,
        nPort,
        kNodes = nPort,
    };

    void BuildInverter(const tubes::TriodeModel& tube) noexcept
    {
        auto& c = amp.Circuit();
        const auto& t = tube.Parameters();
        inDrive = c.AddVoltageInput(nDrive);
        inSupply = c.AddVoltageInput(nY);
        inBias = c.AddVoltageInput(nBias);
        c.AddCapacitor(nDrive, nGridA, d.inputCap);
        c.AddResistor(nGridA, nTail, d.gridLeak);
        c.AddResistor(nGridB, nTail, d.gridLeak);
        c.AddCapacitor(nGridB, nFeedback, d.secondGridCap);
        c.AddResistor(nCathodes, nTail, d.cathodeResistor);
        c.AddResistor(nTail, nFeedback, d.tailResistor);
        c.AddResistor(nFeedback, 0, d.feedbackShunt);
        c.AddResistor(nSpeaker, nFeedback, d.feedbackResistor);
        c.AddCapacitor(nFeedback, nPresence, d.presenceCap);
        const double presOhms = hasPresence ? math::Max(d.presenceOhms * (1.0 - lastPresence), 1.0) : d.presenceOhms;
        presenceResistor = c.AddResistor(nPresence, 0, presOhms);
        c.AddResistor(nY, nPlateA, d.plateFirst);
        c.AddResistor(nY, nPlateB, d.plateSecond);
        if (d.plateCap > 0.0)
            c.AddCapacitor(nPlateA, nPlateB, d.plateCap);
        // The triodes' own capacitances; with the plates in this circuit,
        // grid to plate gives the Miller effect by itself.
        c.AddCapacitor(nGridA, nPlateA, t.cgp);
        c.AddCapacitor(nGridB, nPlateB, t.cgp);
        c.AddCapacitor(nGridA, nCathodes, t.cgk);
        c.AddCapacitor(nGridB, nCathodes, t.cgk);
        c.AddCapacitor(nPlateA, nCoupledA, d.couplingCap);
        c.AddCapacitor(nPlateB, nCoupledB, d.couplingCap);
        c.AddResistor(nCoupledA, nBias, d.biasFeed);
        c.AddResistor(nCoupledB, nBias, d.biasFeed);
        c.AddResistor(nCoupledA, nPowerGridA, d.gridStopper);
        c.AddResistor(nCoupledB, nPowerGridB, d.gridStopper);
        triodeA = amp.AddTriode(tube, nGridA, nPlateA, nCathodes);
        triodeB = amp.AddTriode(tube, nGridB, nPlateB, nCathodes);
    }

    void BuildOutput(const tubes::PentodeModel& tubes, const speakers::DriverParameters* driver,
                     const speakers::Cabinet& cabinet) noexcept
    {
        auto& c = amp.Circuit();
        inBPlus = c.AddVoltageInput(nBPlus);
        inScreen = c.AddVoltageInput(nScreen);
        c.AddResistor(nScreen, nScreenA, d.screenResistor);
        c.AddResistor(nScreen, nScreenB, d.screenResistor);
        c.AddResistor(nPowerPlateA, nIdealA, d.primaryResistance);
        c.AddResistor(nPowerPlateB, nIdealB, d.primaryResistance);
        // Each half has half the turns of the whole primary, whose ratio to
        // the secondary is sqrt(Zaa / Zload), and the two halves stay locked
        // together, as windings on one core are. The secondary is phased for
        // negative feedback: the first grid rising pulls plate A up and the
        // secondary with it, and the speaker's voltage then raises the
        // feedback node under the second grid.
        const double half = 0.5 * math::Sqrt(d.plateToPlate / d.ratedLoad);
        c.AddTransformer(nIdealA, nBPlus, nSecondary, 0, half);
        c.AddTransformer(nBPlus, nIdealB, nSecondary, 0, half);
        // The magnetising inductance, seen from the secondary. The leakage
        // is measured across the whole primary with the secondary shorted;
        // how it divides between the windings no sheet says, so it all
        // goes on the secondary, in series with the load (the cantilever
        // model), seen through the same ratio. At the plates it would sit
        // in series with a pentode, whose current hardly depends on its
        // plate, and with a tube cut off its fast mode has nothing to damp
        // it: the trapezoidal rule leaves that mode ringing at Nyquist.
        const double toSecondary = 1.0 / (4.0 * half * half);
        c.AddInductor(nSecondary, 0, d.magnetising * toSecondary);
        c.AddInductor(nSecondary, nLeakage, d.leakage * toSecondary);
        c.AddResistor(nLeakage, nSpeaker, d.secondaryResistance);
        if (driver != nullptr)
        {
            const auto load = speakers::Load(*driver, cabinet);
            velocityPerVolt = load.velocityPerVolt;
            speakerParts = speakers::AddLoudspeaker(c, nSpeaker, 0, nCoil, nMotional, load, nPort);
            motionalOutput = speakerParts.motional;
        }
        else
        {
            c.AddResistor(nSpeaker, 0, d.ratedLoad);
            motionalOutput = c.AddVoltageOutput(0);
        }
        speakerOutput = c.AddVoltageOutput(nSpeaker);
        // The power tubes' capacitances, on the stoppers' far side: across
        // a stopper they and its few kilohms make a pole in the megahertz,
        // which the trapezoidal rule folds back to ring just under Nyquist.
        // Here they load the inverter's plates through the coupling
        // capacitors, as at audio frequencies they do (the Miller
        // capacitance from plate to grid most of all).
        const auto& t = tubes.Parameters();
        c.AddCapacitor(nCoupledA, nPowerPlateA, t.cpg1);
        c.AddCapacitor(nCoupledB, nPowerPlateB, t.cpg1);
        c.AddCapacitor(nCoupledA, 0, t.cg1k);
        c.AddCapacitor(nCoupledB, 0, t.cg1k);
        c.AddCapacitor(nPowerPlateA, 0, t.cpk);
        c.AddCapacitor(nPowerPlateB, 0, t.cpk);
        tubeA = amp.AddPentode(tubes, nPowerGridA, nPowerPlateA, nScreenA, 0);
        tubeB = amp.AddPentode(tubes, nPowerGridB, nPowerPlateB, nScreenB, 0);
        if (d.flyback.saturation > 0.0)
        {
            // From 4 V reverse, where a rectifier passes its saturation
            // current, to 4 V forward, amps more than any flyback here.
            flyback.Prepare(d.flyback, -4.0, 4.0);
            amp.AddDiode(flyback, 0, nPowerPlateA);
            amp.AddDiode(flyback, 0, nPowerPlateB);
        }
    }

    void RegisterDiagnostics() noexcept
    {
        auto& c = amp.Circuit();
        tailOutput = c.AddVoltageOutput(nTail);
        plateOutputA = c.AddVoltageOutput(nPlateA);
        plateOutputB = c.AddVoltageOutput(nPlateB);
        powerPlateA = c.AddVoltageOutput(nPowerPlateA);
        powerPlateB = c.AddVoltageOutput(nPowerPlateB);
    }

    void BuildSupply() noexcept
    {
        // 1 the rectifier's source, 2 the reservoir's top, 3 B+ (the
        // reservoir's mean), 4 after the choke's resistance, 5 Z, 6 Y, 7 X.
        rectifierInput = supply.AddVoltageInput(1);
        supply.AddResistor(1, 2, d.windingResistance);
        supply.AddResistor(2, 3, 1.0 / (4.0 * d.mainsHz * d.reservoir));
        supply.AddCapacitor(3, 0, d.reservoir);
        supply.AddResistor(3, 4, d.chokeOhms);
        supply.AddInductor(4, 5, d.chokeHenries);
        supply.AddCapacitor(5, 0, d.screenCap);
        supply.AddResistor(5, 6, d.inverterDrop);
        supply.AddCapacitor(6, 0, d.inverterCap);
        supply.AddResistor(6, 7, d.preampDrop);
        supply.AddCapacitor(7, 0, d.preampCap);
        plateLoad = supply.AddCurrentInput(0, 3);
        screenLoad = supply.AddCurrentInput(0, 5);
        inverterLoad = supply.AddCurrentInput(0, 6);
        preampLoad = supply.AddCurrentInput(0, 7);
        supply.AddVoltageOutput(3);
        supply.AddVoltageOutput(5);
        supply.AddVoltageOutput(6);
        supply.AddVoltageOutput(7);
        supply.AddVoltageOutput(2);
    }

    double ProcessFast(double drive, double preampAmps) noexcept
    {
        preampCurrent = math::IsFinite(preampAmps) ? preampAmps : 0.0;
        RunSupplyFast();

        const double driveSafe = math::IsFinite(drive) ? drive : 0.0;
        const double hpRaw = hpfB0 * driveSafe + hpfB1 * hpfX1 - hpfA1 * hpfY1;
        const double hpOut = math::IsFinite(hpRaw) ? hpRaw : 0.0;
        hpfX1 = driveSafe;
        hpfY1 = math::FlushDenormal(hpOut);

        const double lpRaw = lpB0 * hpOut + lpA1 * lpY1;
        const double vIn = math::IsFinite(lpRaw) ? lpRaw : 0.0;
        lpY1 = math::FlushDenormal(vIn);

        const double tailDrive = gTailFeed * vIn;
        loadCkt.Ready();
        const double rSec = loadCkt.D(fastSecOut, 0);
        const double rFb = loadCkt.D(fastFbOut, 0);
        const double vSec0 = loadCkt.Offset(fastSecOut) + loadCkt.D(fastSecOut, 1) * tailDrive;
        const double vFb0 = loadCkt.Offset(fastFbOut) + loadCkt.D(fastFbOut, 1) * tailDrive;
        const double vScreenA = math::Max(supplyVolts[kScreen] - ig2LastA * d.screenResistor, 10.0);
        const double vScreenB = math::Max(supplyVolts[kScreen] - ig2LastB * d.screenResistor, 10.0);

        double iSec = math::IsFinite(lastISec) ? lastISec : 0.0;
        double iFlyA = 0.0, iFlyB = 0.0;
        double lo = 0.0, hi = 0.0;
        bool hasLo = false, hasHi = false;
        double swingA = 0.0, swingB = 0.0;
        double vCoupA = bias + vBlockA, vCoupB = bias + vBlockB;
        double vgA = vCoupA, vgB = vCoupB;
        double vpA_raw = supplyVolts[kBPlus], vpB_raw = supplyVolts[kBPlus];
        tubes::PentodeCurrentsPair pOut {};

        const double yScale = math::Clamp(supplyVolts[kY] / math::Max(idleY, 20.0), 0.25, 1.5);
        const double vCutADyn = vCutA * yScale;
        const double vCutBDyn = vCutB * yScale;
        const double vDropADyn = vDropA * yScale;
        const double vDropBDyn = vDropB * yScale;

        const double maxUnbracketedStep = math::Max(supplyVolts[kBPlus] / (halfTurns * math::Max(rSec, 1.0)), 0.5);

        for (int iter = 0; iter < 16; ++iter)
        {
            const double vSec = vSec0 + rSec * iSec;
            const double vFb = vFb0 + rFb * iSec;
            const double rawA = -gDriveA * vIn + gFbA * vFb;
            const double rawB = gDriveB * vIn - gFbB * vFb;
            const double limA = rawA >= 0.0 ? vCutADyn : vDropADyn;
            const double limB = rawB >= 0.0 ? vCutBDyn : vDropBDyn;
            const math::Double2 tAB = math::TanhFast(math::Double2::Of(rawA / limA, rawB / limB));
            const double tA = tAB[0];
            const double tB = tAB[1];
            swingA = limA * tA;
            swingB = limB * tB;
            const double dSwingA_diSec = (1.0 - tA * tA) * gFbA * rFb;
            const double dSwingB_diSec = -(1.0 - tB * tB) * gFbB * rFb;

            vCoupA = bias + vBlockA + swingA;
            vCoupB = bias + vBlockB + swingB;
            const auto gc = gridClampTable.EvaluatePair(math::Double2::Of(vCoupA, vCoupB));
            vgA = gc.value[0];
            vgB = gc.value[1];
            const double dVgA = gc.slope[0];
            const double dVgB = gc.slope[1];

            const double vPri = halfTurns * vSec;
            const double vIdealA = supplyVolts[kBPlus] + vPri;
            const double vIdealB = supplyVolts[kBPlus] - vPri;
            double gFlyA = 0.0, gFlyB = 0.0;
            iFlyA = 0.0;
            iFlyB = 0.0;
            if (hasFlyback)
            {
                if (vIdealA < 2.0)
                {
                    const auto ev = flybackFast.Evaluate(-vIdealA);
                    iFlyA = math::Max(ev.current, 0.0);
                    gFlyA = ev.current > 0.0 ? ev.slope : 0.0;
                }
                if (vIdealB < 2.0)
                {
                    const auto ev = flybackFast.Evaluate(-vIdealB);
                    iFlyB = math::Max(ev.current, 0.0);
                    gFlyB = ev.current > 0.0 ? ev.slope : 0.0;
                }
            }
            vpA_raw = vIdealA + (iFlyA - ipLastA) * d.primaryResistance;
            vpB_raw = vIdealB + (iFlyB - ipLastB) * d.primaryResistance;
            const double vpA = math::Max(vpA_raw, 0.0);
            const double vpB = math::Max(vpB_raw, 0.0);
            const double dVpA_diSec = vpA_raw > 0.0 ? (halfTurns * rSec) : 0.0;
            const double dVpB_diSec = vpB_raw > 0.0 ? (-halfTurns * rSec) : 0.0;

            pOut = pwrTubes->EvaluatePair(math::Double2::Of(vgA, vgB),
                                          math::Double2::Of(vpA, vpB),
                                          math::Double2::Of(vScreenA, vScreenB));
            const double f = halfTurns * ((pOut.plate[1] - iFlyB) - (pOut.plate[0] - iFlyA)) - iSec;
            const double dipA = pOut.plateByGrid[0] * (dVgA * dSwingA_diSec) + pOut.plateByPlate[0] * dVpA_diSec;
            const double dipB = pOut.plateByGrid[1] * (dVgB * dSwingB_diSec) + pOut.plateByPlate[1] * dVpB_diSec;
            const double dFlyTerm = -(gFlyA + gFlyB) * halfTurns * rSec;
            const double df = math::Min(halfTurns * (dipB - dipA + dFlyTerm) - 1.0, -1.0);

            if (f > 0.0)
            {
                lo = iSec;
                hasLo = true;
            }
            else
            {
                hi = iSec;
                hasHi = true;
            }
            if (math::Abs(f) <= 1.0e-7 || iter == 15)
                break;

            const double cap = (hasLo && hasHi) ? 50.0 : maxUnbracketedStep;
            const double step = math::Clamp(-f / df, -cap, cap);
            double next = iSec + step;
            if (hasLo && hasHi && (next <= lo || next >= hi || math::Abs(step) > 0.65 * (hi - lo)))
                next = 0.5 * (lo + hi);
            if (math::Abs(next - iSec) <= 1.0e-8 * (1.0 + math::Abs(iSec)))
            {
                iSec = next;
                break;
            }
            iSec = next;
        }

        iSec = math::IsFinite(iSec) ? iSec : 0.0;
        lastISec = math::FlushDenormal(iSec);
        iFlyLastA = math::IsFinite(iFlyA) ? math::FlushDenormal(iFlyA) : 0.0;
        iFlyLastB = math::IsFinite(iFlyB) ? math::FlushDenormal(iFlyB) : 0.0;

        const double invSrc = 1.0 / math::Max(rGridSrc, 1.0);
        const double igA = (vCoupA - vgA) * invSrc;
        const double igB = (vCoupB - vgB) * invSrc;
        const double nextBlkA = math::Clamp(aBlk * vBlockA - igA * invCouplingRate, -80.0, 0.0);
        const double nextBlkB = math::Clamp(aBlk * vBlockB - igB * invCouplingRate, -80.0, 0.0);
        vBlockA = math::IsFinite(nextBlkA) ? math::FlushDenormal(nextBlkA) : 0.0;
        vBlockB = math::IsFinite(nextBlkB) ? math::FlushDenormal(nextBlkB) : 0.0;

        const double uLoad[2] {iSec, tailDrive};
        const double spkOut = loadCkt.Output(fastSpkOut, uLoad);
        const double motOut = loadCkt.Output(fastMotionalOut, uLoad);
        if (math::IsFinite(spkOut) && math::IsFinite(motOut))
        {
            loadCkt.Advance(uLoad);
            speakerLast = spkOut;
            motionalLast = motOut;
        }
        else
        {
            loadCkt.RestoreState(idle.load);
            speakerLast = 0.0;
            motionalLast = 0.0;
        }

        ipLastA = math::IsFinite(pOut.plate[0]) ? pOut.plate[0] : idleIp;
        ipLastB = math::IsFinite(pOut.plate[1]) ? pOut.plate[1] : idleIp;
        ig2LastA = math::IsFinite(pOut.screen[0]) ? pOut.screen[0] : idleIg2;
        ig2LastB = math::IsFinite(pOut.screen[1]) ? pOut.screen[1] : idleIg2;
        gridLastA = math::IsFinite(vgA) ? vgA : bias;
        gridLastB = math::IsFinite(vgB) ? vgB : bias;
        invPlateLastA = math::IsFinite(swingA) ? (idlePlateVoltsA + swingA) : idlePlateVoltsA;
        invPlateLastB = math::IsFinite(swingB) ? (idlePlateVoltsB + swingB) : idlePlateVoltsB;
        vPlateLastA = math::IsFinite(vpA_raw) ? vpA_raw : supplyVolts[kBPlus];
        vPlateLastB = math::IsFinite(vpB_raw) ? vpB_raw : supplyVolts[kBPlus];
        return speakerLast;
    }

    void BuildFastLoad(const speakers::DriverParameters* driver, const speakers::Cabinet& cabinet) noexcept
    {
        loadCkt = {};
        inSec = loadCkt.AddCurrentInput(1, 0);
        inTailDrive = loadCkt.AddCurrentInput(7, 0);
        loadCkt.AddInductor(1, 0, d.magnetising * toSecondary);
        loadCkt.AddInductor(1, 2, d.leakage * toSecondary);
        loadCkt.AddResistor(2, 3, d.secondaryResistance);
        if (driver != nullptr)
        {
            const auto load = speakers::Load(*driver, cabinet);
            velocityPerVolt = load.velocityPerVolt;
            fastSpeakerParts = speakers::AddLoudspeaker(loadCkt, 3, 0, 4, 5, load, 6);
            fastMotionalOut = fastSpeakerParts.motional;
        }
        else
        {
            loadCkt.AddResistor(3, 0, d.ratedLoad);
            fastMotionalOut = loadCkt.AddVoltageOutput(0);
        }
        loadCkt.AddResistor(3, 7, d.feedbackResistor);
        loadCkt.AddResistor(7, 0, d.feedbackShunt);
        loadCkt.AddCapacitor(7, 8, d.presenceCap);
        const double presOhms = hasPresence ? math::Max(d.presenceOhms * (1.0 - lastPresence), 1.0) : d.presenceOhms;
        fastPresenceRes = loadCkt.AddResistor(8, 0, presOhms);
        fastTailLoadRes = loadCkt.AddResistor(7, 0, 1.0e6);
        fastSecOut = loadCkt.AddVoltageOutput(1);
        fastSpkOut = loadCkt.AddVoltageOutput(3);
        fastFbOut = loadCkt.AddVoltageOutput(7);
    }

    void SolveInverterIdle() noexcept
    {
        const double rFbDc = (d.feedbackShunt * d.feedbackResistor) / (d.feedbackShunt + d.feedbackResistor);
        double vCath = 0.0;
        double vpkA = math::Max(supplyVolts[kY] * 0.55, 20.0);
        double vpkB = vpkA;
        double vgk = -1.0;
        tubes::TriodeCurrents tA {}, tB {};
        for (int outer = 0; outer < 24; ++outer)
        {
            double lo = -12.0, hi = 1.0;
            for (int k = 0; k < 36; ++k)
            {
                const double mid = 0.5 * (lo + hi);
                const auto evalA = invTube->Evaluate(mid, vpkA);
                const auto evalB = invTube->Evaluate(mid, vpkB);
                const double ikTotal = (evalA.plate + evalA.grid) + (evalB.plate + evalB.grid);
                const double f = mid + d.cathodeResistor * ikTotal;
                if (f < 0.0)
                    lo = mid;
                else
                    hi = mid;
            }
            vgk = 0.5 * (lo + hi);
            tA = invTube->Evaluate(vgk, vpkA);
            tB = invTube->Evaluate(vgk, vpkB);
            idleInvCurrent = (tA.plate + tA.grid) + (tB.plate + tB.grid);
            idleTailVolts = idleInvCurrent * (d.tailResistor + rFbDc);
            vCath = idleTailVolts + idleInvCurrent * d.cathodeResistor;
            idlePlateVoltsA = supplyVolts[kY] - tA.plate * d.plateFirst;
            idlePlateVoltsB = supplyVolts[kY] - tB.plate * d.plateSecond;
            const double targetA = math::Max(idlePlateVoltsA - vCath, 15.0);
            const double targetB = math::Max(idlePlateVoltsB - vCath, 15.0);
            vpkA += 0.35 * (targetA - vpkA);
            vpkB += 0.35 * (targetB - vpkB);
        }
        idleCathVolts = vCath;
        tA = invTube->Evaluate(vgk, vpkA);
        tB = invTube->Evaluate(vgk, vpkB);
        gmInvA = tA.plateByGrid;
        gpInvA = tA.plateByPlate;
        gmInvB = tB.plateByGrid;
        gpInvB = tB.plateByPlate;
    }

    void EvalPowerIdle(double vg) noexcept
    {
        const double vp = math::Max(supplyVolts[kBPlus] - idleIp * d.primaryResistance, 30.0);
        const double vg2 = math::Max(supplyVolts[kScreen] - idleIg2 * d.screenResistor, 20.0);
        const auto ev = pwrTubes->Evaluate(vg, vp, vg2);
        idleIp = ev.plate;
        idleIg2 = ev.screen;
    }

    void SolvePowerBias() noexcept
    {
        const double target = d.idleCurrent * d.tubesPerSide;
        const double vp = math::Max(supplyVolts[kBPlus] - idleIp * d.primaryResistance, 40.0);
        const double vg2 = math::Max(supplyVolts[kScreen] - idleIg2 * d.screenResistor, 30.0);
        double lo = -120.0, hi = -2.0;
        for (int k = 0; k < 40; ++k)
        {
            const double mid = 0.5 * (lo + hi);
            const auto ev = pwrTubes->Evaluate(mid, vp, vg2);
            const double ik = ev.plate + ev.screen;
            if (ik < target)
                lo = mid;
            else
                hi = mid;
        }
        bias = 0.5 * (lo + hi);
        EvalPowerIdle(bias);
    }

    static bool Solve4x4(double m[4][5]) noexcept
    {
        for (int col = 0; col < 4; ++col)
        {
            int piv = col;
            double best = math::Abs(m[col][col]);
            for (int r = col + 1; r < 4; ++r)
            {
                const double mag = math::Abs(m[r][col]);
                if (mag > best)
                {
                    best = mag;
                    piv = r;
                }
            }
            if (best < 1.0e-30)
                return false;
            if (piv != col)
                for (int c = col; c < 5; ++c)
                {
                    const double tmp = m[col][c];
                    m[col][c] = m[piv][c];
                    m[piv][c] = tmp;
                }
            const double inv = 1.0 / m[col][col];
            for (int c = col + 1; c < 5; ++c)
                m[col][c] *= inv;
            m[col][col] = 1.0;
            for (int r = 0; r < 4; ++r)
            {
                if (r == col || m[r][col] == 0.0)
                    continue;
                const double f = m[r][col];
                for (int c = col + 1; c < 5; ++c)
                    m[r][c] -= f * m[col][c];
                m[r][col] = 0.0;
            }
        }
        return true;
    }

    void DeriveLtpFast() noexcept
    {
        const double gk = 1.0 / d.cathodeResistor;
        const double gt = 1.0 / d.tailResistor;
        const double gg = 1.0 / d.gridLeak;
        const double gp1 = 1.0 / d.plateFirst + 1.0 / d.biasFeed;
        const double gp2 = 1.0 / d.plateSecond + 1.0 / d.biasFeed;

        const auto buildLtp = [&](double vGridA, double vFb, double m[4][5]) noexcept {
            m[0][0] = gk + gmInvA + gpInvA + gmInvB + gpInvB;
            m[0][1] = -gk;
            m[0][2] = -gpInvA;
            m[0][3] = -gpInvB;
            m[0][4] = gmInvA * vGridA + gmInvB * vFb;

            m[1][0] = -gk;
            m[1][1] = gk + gt + 2.0 * gg;
            m[1][2] = 0.0;
            m[1][3] = 0.0;
            m[1][4] = gg * vGridA + (gt + gg) * vFb;

            m[2][0] = -(gmInvA + gpInvA);
            m[2][1] = 0.0;
            m[2][2] = gp1 + gpInvA;
            m[2][3] = 0.0;
            m[2][4] = -gmInvA * vGridA;

            m[3][0] = -(gmInvB + gpInvB);
            m[3][1] = 0.0;
            m[3][2] = 0.0;
            m[3][3] = gp2 + gpInvB;
            m[3][4] = -gmInvB * vFb;
        };

        double vTailDrive1 = 0.0;
        double yFbLoad = gt + gg;

        double m1[4][5] {};
        buildLtp(1.0, 0.0, m1);
        if (Solve4x4(m1))
        {
            vTailDrive1 = m1[1][4];
            gDriveA = -m1[2][4];
            gDriveB = m1[3][4];
            gTailFeed = (gt + gg) * vTailDrive1;
        }

        double m2[4][5] {};
        buildLtp(0.0, 1.0, m2);
        if (Solve4x4(m2))
        {
            gFbA = m2[2][4];
            gFbB = -m2[3][4];
            yFbLoad = (gt + gg) * (1.0 - m2[1][4]);
        }

        double rOutA = 1.0 / gp1;
        double rOutB = 1.0 / gp2;
        double m3[4][5] {};
        buildLtp(0.0, 0.0, m3);
        m3[2][4] = 1.0;
        if (Solve4x4(m3))
            rOutA = m3[2][4];
        double m4[4][5] {};
        buildLtp(0.0, 0.0, m4);
        m4[3][4] = 1.0;
        if (Solve4x4(m4))
            rOutB = m4[3][4];
        const double rOutMean = math::Max(0.5 * (rOutA + rOutB), 100.0);
        rGridSrc = rOutMean + d.gridStopper;

        const auto& diode = pwrTubes->GridDiode();
        gridClampTable.Build([&](double vTh) {
            double lo = -2.0;
            double hi = math::Max(vTh, 0.0) + 1.0;
            for (int k = 0; k < 44; ++k)
            {
                const double mid = 0.5 * (lo + hi);
                const double f = mid + rGridSrc * diode.Evaluate(mid).current - vTh;
                if (f < 0.0)
                    lo = mid;
                else
                    hi = mid;
            }
            const double vg = 0.5 * (lo + hi);
            const double deriv = 1.0 / (1.0 + rGridSrc * diode.Evaluate(vg).slope);
            return math::HermiteTable<256>::Sample {vg, deriv};
        }, -0.5, 48.0);

        loadCkt.SetResistance(fastTailLoadRes, 1.0 / math::Max(yFbLoad, 1.0e-9));
        if (hasPresence)
            loadCkt.SetResistance(fastPresenceRes, math::Max(d.presenceOhms * (1.0 - lastPresence), 1.0));
        loadCkt.Prepare(rate);
        const double zeroU[2] {0.0, 0.0};
        loadCkt.Settle(zeroU);

        idleY = math::Max(supplyVolts[kY], 20.0);
        vCutA = math::Max(supplyVolts[kY] - idlePlateVoltsA, 20.0);
        vCutB = math::Max(supplyVolts[kY] - idlePlateVoltsB, 20.0);
        vDropA = math::Max(idlePlateVoltsA - idleCathVolts - 15.0, 20.0);
        vDropB = math::Max(idlePlateVoltsB - idleCathVolts - 15.0, 20.0);

        const double rInEff = d.gridLeak / math::Max(1.0 - vTailDrive1, 0.05);
        const double fcHpf = 1.0 / (math::kTwoPi * d.inputCap * rInEff);
        const double wHpf = math::Tan(math::kPi * math::Clamp(fcHpf, 1.0, 0.2 * rate) / rate);
        const double invHpf = 1.0 / (1.0 + wHpf);
        hpfB0 = invHpf;
        hpfB1 = -invHpf;
        hpfA1 = (wHpf - 1.0) * invHpf;

        const double cUl = 2.0 * d.plateCap + invTube->Parameters().cgp
                         + pwrTubes->Parameters().cg1k + 3.0 * pwrTubes->Parameters().cpg1;
        const double fcLp = math::Clamp(1.0 / (math::kTwoPi * rOutMean * math::Max(cUl, 20.0e-12)), 10000.0, 0.45 * rate);
        lpA1 = math::Exp(-math::kTwoPi * fcLp / rate);
        lpB0 = 1.0 - lpA1;

        aBlk = math::Exp(-1.0 / (math::Max(d.couplingCap * (d.biasFeed + rOutMean), 0.002) * rate));
        invCouplingRate = 1.0 / (math::Max(d.couplingCap, 1.0e-9) * rate);
    }

    void SettleFast() noexcept
    {
        supplyVolts = {d.rectifierPeak, d.rectifierPeak, d.rectifierPeak, d.rectifierPeak};
        bias = d.biasVolts;
        idleIp = d.idleCurrent * d.tubesPerSide;
        idleIg2 = 0.1 * idleIp;
        for (int pass = 0; pass < 35; ++pass)
        {
            SolveInverterIdle();
            if (d.idleCurrent > 0.0)
                SolvePowerBias();
            else
                EvalPowerIdle(bias);
            const double total = 2.0 * idleIp + 2.0 * idleIg2 + idleInvCurrent + preampCurrent;
            rectifierVolts = RectifierTop(total) + d.windingResistance * total;
            const auto last = supplyVolts;
            supplyInputs[rectifierInput] = rectifierVolts;
            supplyInputs[plateLoad] = 2.0 * idleIp;
            supplyInputs[screenLoad] = 2.0 * idleIg2;
            supplyInputs[inverterLoad] = idleInvCurrent;
            supplyInputs[preampLoad] = preampCurrent;
            double y[5] {};
            supply.Settle(supplyInputs);
            supply.Process(supplyInputs, y);
            supply.Settle(supplyInputs);
            rectifierTop = y[kTop];
            double moved = 0.0;
            for (int k = 0; k < 4; ++k)
            {
                moved = math::Max(moved, math::Abs(y[k] - last[k]));
                supplyVolts[k] = y[k];
            }
            if (moved < 1e-9)
                break;
        }
        DeriveLtpFast();
        idle.supply = supply.SaveState();
        idle.load = loadCkt.SaveState();
        idle.supplyVolts = supplyVolts;
        idle.rectifierTop = rectifierTop;
        idle.preampCurrent = preampCurrent;
        hasIdle = true;
        Reset();
    }

    void SettleFull() noexcept
    {
        supplyVolts = {d.rectifierPeak, d.rectifierPeak, d.rectifierPeak, d.rectifierPeak};
        bias = d.biasVolts;
        amp.SetInput(inDrive, 0.0);
        for (int pass = 0; pass < 50; ++pass)
        {
            SupplyAmp();
            if (d.idleCurrent > 0.0)
                SetBias();
            amp.SetInput(inBias, bias);
            amp.Settle();
            const double total = TotalCurrent();
            rectifierVolts = RectifierTop(total) + d.windingResistance * total;
            const auto last = supplyVolts;
            SupplyInputs(rectifierVolts);
            double y[5] {};
            supply.Settle(supplyInputs);
            supply.Process(supplyInputs, y);
            supply.Settle(supplyInputs);
            rectifierTop = y[kTop];
            double moved = 0.0;
            for (int k = 0; k < 4; ++k)
            {
                moved = math::Max(moved, math::Abs(y[k] - last[k]));
                supplyVolts[k] = y[k];
            }
            if (moved < 1e-9)
                break;
        }
        idle.amp = amp.SaveIdle();
        idle.supply = supply.SaveState();
        idle.supplyVolts = supplyVolts;
        idle.rectifierTop = rectifierTop;
        idle.preampCurrent = preampCurrent;
        hasIdle = true;
    }

    void RunSupplyFast() noexcept
    {
        const double pLoad = (ipLastA - iFlyLastA) + (ipLastB - iFlyLastB);
        const double sLoad = ig2LastA + ig2LastB;
        supplyInputs[rectifierInput] = rectifierTop + d.windingResistance * RectifierCurrent(rectifierTop);
        supplyInputs[plateLoad] = math::IsFinite(pLoad) ? math::Clamp(pLoad, -20.0, 20.0) : 0.0;
        supplyInputs[screenLoad] = math::IsFinite(sLoad) ? math::Clamp(sLoad, -20.0, 20.0) : 0.0;
        supplyInputs[inverterLoad] = idleInvCurrent;
        supplyInputs[preampLoad] = preampCurrent;
        double y[5];
        supply.Process(supplyInputs, y);
        const double supplyCap = 4.0 * d.rectifierPeak;
        bool ok = math::IsFinite(y[0] + y[1] + y[2] + y[3] + y[4]);
        for (int k = 0; k < 5 && ok; ++k)
            ok = math::Abs(y[k]) <= supplyCap;
        if (!ok)
        {
            if (hasIdle)
            {
                supply.RestoreState(idle.supply);
                supplyVolts = idle.supplyVolts;
                rectifierTop = idle.rectifierTop;
            }
            else
            {
                supply.Reset();
                supplyVolts = {};
                rectifierTop = 0.0;
            }
            return;
        }
        for (int k = 0; k < 4; ++k)
            supplyVolts[k] = y[k];
        rectifierTop = y[kTop];
    }

    void SupplyAmp() noexcept
    {
        amp.SetInput(inSupply, supplyVolts[kY]);
        amp.SetInput(inBPlus, supplyVolts[kBPlus]);
        amp.SetInput(inScreen, supplyVolts[kScreen]);
    }

    // The bias that gives each power tube its idle cathode current at the
    // supply as it stands; the secant converges as the current rises
    // smoothly with it.
    void SetBias() noexcept
    {
        const auto excess = [this](double volts) noexcept {
            amp.SetInput(inBias, volts);
            amp.Settle();
            return PlateCurrent(0) + ScreenCurrent(0) - d.idleCurrent * d.tubesPerSide;
        };
        double last = bias - 1.0, lastExcess = excess(last), now = bias, nowExcess = excess(now);
        for (int k = 0; k < 40 && math::Abs(nowExcess) > 1e-12 && nowExcess != lastExcess; ++k)
        {
            const double next = now - nowExcess * (now - last) / (nowExcess - lastExcess);
            last = now;
            lastExcess = nowExcess;
            now = next;
            nowExcess = excess(now);
        }
        bias = now;
    }

    // What the bridge delivers with the reservoir's top at `top` volts.
    double RectifierCurrent(double top) const noexcept
    {
        const double x = math::IsFinite(top) ? math::Clamp(top * invRectifierPeak, 0.0, 1.0) : 0.0;
        const double s = math::Sqrt(1.0 - x * x);
        const double angle = x > 0.0 ? math::Atan(s / x) : math::kHalfPi;
        return rectifierScale * (s - x * angle);
    }

    // The top at which the bridge delivers `amps`: Newton from no top at
    // all, which the current's convex fall with the top makes monotonic.
    double RectifierTop(double amps) const noexcept
    {
        double top = 0.0;
        for (int k = 0; k < 60; ++k)
        {
            const double x = top / d.rectifierPeak;
            const double angle = math::Atan(math::Sqrt(1.0 - x * x) / math::Max(x, 1e-300));
            const double slope = -2.0 * angle / (math::kPi * d.windingResistance);
            const double step = (RectifierCurrent(top) - amps) / slope;
            top -= step;
            if (math::Abs(step) < 1e-12 * d.rectifierPeak || top >= d.rectifierPeak)
                break;
        }
        return math::Min(top, d.rectifierPeak);
    }

    double TotalCurrent() const noexcept
    {
        return PlateCurrent(0) + PlateCurrent(1) + ScreenCurrent(0) + ScreenCurrent(1) + InverterCurrent() +
               preampCurrent;
    }

    void SupplyInputs(double source) noexcept
    {
        const double p = PlateCurrent(0) + PlateCurrent(1);
        const double s = ScreenCurrent(0) + ScreenCurrent(1);
        const double inv = InverterCurrent();
        supplyInputs[rectifierInput] = math::IsFinite(source) ? source : 0.0;
        supplyInputs[plateLoad] = math::IsFinite(p) ? math::Clamp(p, -20.0, 20.0) : 0.0;
        supplyInputs[screenLoad] = math::IsFinite(s) ? math::Clamp(s, -20.0, 20.0) : 0.0;
        supplyInputs[inverterLoad] = math::IsFinite(inv) ? math::Clamp(inv, -5.0, 5.0) : 0.0;
        supplyInputs[preampLoad] = preampCurrent;
    }

    // The supply moves on with the last sample's currents, and the bridge
    // with the last sample's top: the source behind the winding is the one
    // that delivers what the law gives there.
    void RunSupply() noexcept
    {
        SupplyInputs(rectifierTop + d.windingResistance * RectifierCurrent(rectifierTop));
        double y[5];
        supply.Process(supplyInputs, y);
        const double supplyCap = 4.0 * d.rectifierPeak;
        bool ok = math::IsFinite(y[0] + y[1] + y[2] + y[3] + y[4]);
        for (int k = 0; k < 5 && ok; ++k)
            ok = math::Abs(y[k]) <= supplyCap;
        if (!ok)
        {
            if (hasIdle)
            {
                supply.RestoreState(idle.supply);
                supplyVolts = idle.supplyVolts;
                rectifierTop = idle.rectifierTop;
            }
            else
            {
                supply.Reset();
                supplyVolts = {};
                rectifierTop = 0.0;
            }
            return;
        }
        for (int k = 0; k < 4; ++k)
            supplyVolts[k] = y[k];
        rectifierTop = y[kTop];
    }

    static constexpr double kMaxDriveVolts = 500.0;
    static constexpr double kMaxPreampAmps = 2.0;

    const tubes::TriodeModel* invTube = nullptr;
    const tubes::PentodeModel* pwrTubes = nullptr;
    PowerAmpMode mode = PowerAmpMode::FullCircuit;
    PushPullDesign d {};
    double rate = 48000.0;
    double halfTurns = 1.0, toSecondary = 1.0;

    // 4 tubes and 2 diodes, 12 currents: the triodes' plates and grids, the
    // pentodes' plates, screens and grids, the diodes. Up to 23 reactive parts
    // with a speaker: 9 in the inverter (plateCap the tenth), 6 in the power
    // tubes, 2 in the transformer, 3 in the speaker.
    TubeCircuit<kNodes, 23, 5, 7, 12> amp;
    circuits::LinearCircuit<9, 8, 2, 4> loadCkt;
    circuits::LinearCircuit<7, 5, 5, 5> supply;
    semiconductors::DiodeModel flyback, flybackFast;

    int inDrive = 0, inSupply = 0, inBias = 0, inBPlus = 0, inScreen = 0, presenceResistor = 0;
    int triodeA = 0, triodeB = 0, tubeA = 0, tubeB = 0;
    int tailOutput = 0, plateOutputA = 0, plateOutputB = 0;
    int speakerOutput = 0, motionalOutput = 0, powerPlateA = 0, powerPlateB = 0;
    int inSec = 0, inTailDrive = 0, fastPresenceRes = 0, fastTailLoadRes = 0;
    int fastSecOut = 0, fastSpkOut = 0, fastMotionalOut = 0, fastFbOut = 0;
    int rectifierInput = 0, plateLoad = 0, screenLoad = 0, inverterLoad = 0, preampLoad = 0;
    double velocityPerVolt = 0.0;
    speakers::LoudspeakerParts speakerParts {};
    speakers::LoudspeakerParts fastSpeakerParts {};

    double supplyInputs[5] {};
    std::array<double, 4> supplyVolts {};
    double bias = 0.0, rectifierVolts = 0.0, rectifierTop = 0.0, preampCurrent = 0.0;
    double invRectifierPeak = 1.0, rectifierScale = 0.0;
    double lastPresence = 0.0;
    bool hasPresence = false, hasFlyback = false;
    bool fullCircuitDirty = false, fastLoadDirty = false;

    double idleIp = 0.03, idleIg2 = 0.003;
    double idleInvCurrent = 0.002, idleTailVolts = 30.0, idleCathVolts = 31.0, idleY = 400.0;
    double idlePlateVoltsA = 300.0, idlePlateVoltsB = 300.0;
    double gmInvA = 0.0018, gpInvA = 1.6e-5, gmInvB = 0.0018, gpInvB = 1.6e-5;
    double gDriveA = 15.0, gDriveB = 15.0, gFbA = 15.0, gFbB = 15.0, gTailFeed = 0.0;
    double vCutA = 100.0, vCutB = 100.0, vDropA = 100.0, vDropB = 100.0;
    double hpfB0 = 1.0, hpfB1 = -1.0, hpfA1 = 0.0, hpfX1 = 0.0, hpfY1 = 0.0;
    double lpB0 = 1.0, lpA1 = 0.0, lpY1 = 0.0;
    double aBlk = 0.999, invCouplingRate = 0.2, rGridSrc = 35000.0;
    math::HermiteTable<256> gridClampTable;
    double vBlockA = 0.0, vBlockB = 0.0, lastISec = 0.0, iFlyLastA = 0.0, iFlyLastB = 0.0;
    double ipLastA = 0.0, ipLastB = 0.0, ig2LastA = 0.0, ig2LastB = 0.0;
    double gridLastA = 0.0, gridLastB = 0.0, invPlateLastA = 0.0, invPlateLastB = 0.0;
    double vPlateLastA = 0.0, vPlateLastB = 0.0, speakerLast = 0.0, motionalLast = 0.0;

    struct IdleState
    {
        TubeCircuit<kNodes, 23, 5, 7, 12>::IdleState amp {};
        circuits::LinearCircuit<7, 5, 5, 5>::State supply {};
        circuits::LinearCircuit<9, 8, 2, 4>::State load {};
        std::array<double, 4> supplyVolts {};
        double rectifierTop = 0.0, preampCurrent = 0.0;
    };
    IdleState idle {};
    bool hasIdle = false;
};

// ---- Amplifiers ---------------------------------------------------------

// Fender's Hot Rod Deluxe, 40 W into 8 ohms, as schematic 050397 rev B
// (1996) draws it (spec), measured as its note 4 says: a 120 V 60 Hz line
// and each output tube biased to 30 mA. The drawing gives no figures for
// its two transformers, so they are Hammond's drop-in replacements for
// this amp's parts (sibling: wound to replace them, the output transformer
// 1750JA for Fender 050438, the power transformer 290UX, the choke 194A):
// the figures on their sheets. Against the drawing's own readings, which it allows to
// vary 20%: idle B+ 439 V (431), the phase inverter's tail 33.7 V (37.2),
// and at 1 kHz with 744 mV into the inverter 5.23 V on the speaker
// (5.34) and 66.5 V on each plate (66.5); its output test reads 16.3 V at
// 5% distortion where this reads about 19.5 V, with the power transformer's
// leakage and the line's own resistance left out.
constexpr PushPullDesign HotRodDeluxe() noexcept
{
    PushPullDesign d {};
    d.inputCap = 22e-9;          // C24
    d.plateFirst = 82e3;         // R57
    d.plateSecond = 100e3;       // R58
    d.cathodeResistor = 470.0;   // R55
    d.tailResistor = 6.8e3;      // R56
    d.feedbackShunt = 4.7e3;     // R68
    d.gridLeak = 1e6;            // R53, R54
    d.secondGridCap = 100e-9;    // C25
    d.plateCap = 47e-12;         // C30
    d.feedbackResistor = 47e3;   // R69, from the 8 ohm tap
    d.presenceCap = 100e-9;      // C29
    d.presenceOhms = 25e3;       // R67
    d.couplingCap = 100e-9;      // C26, C27
    d.biasFeed = 220e3;          // R59, R60
    d.gridStopper = 1.5e3;       // R64, R65
    d.biasVolts = -50.0;         // at the bias pot's wiper, "for reference only"
    d.idleCurrent = 0.030;       // note 4
    d.tubesPerSide = 1;          // two 6L6GC
    d.screenResistor = 470.0;    // R61, R62
    d.flyback = semiconductors::kR3000; // CR4, CR5
    d.plateToPlate = 4250.0;     // 1750JA (sibling)
    d.ratedLoad = 8.0;
    // 1750JA's halves measure 82.0 and 108.3 ohms (sibling); which tube
    // sees which is not drawn, so each sees their mean.
    d.primaryResistance = 0.5 * (82.0 + 108.3);
    d.secondaryResistance = 0.462;  // 1750JA, the 8 ohm tap (sibling)
    d.leakage = 31.39e-3;           // 1750JA, plate to plate, secondary shorted (sibling)
    d.magnetising = 11.40;          // 1750JA, at 1 kHz and 1 V (sibling)
    // 290UX: 331.3 V with no load at 117 V, so at note 4's 120 V line; less
    // about a volt across each conducting diode at the charging peaks
    // (estimate: a silicon rectifier such as the 1N5062 at an ampere or so).
    d.rectifierPeak = 331.3 * (120.0 / 117.0) * math::kSqrt2 - 2.0;
    // 290UX: 44.94 ohms of winding, and 4.14 ohms of primary through the
    // 331.3 / 117 turns ratio squared (sibling).
    d.windingResistance = 44.94 + 4.14 * (331.3 / 117.0) * (331.3 / 117.0);
    d.mainsHz = 60.0;            // note 4
    d.reservoir = 47e-6;         // C31
    // L1, Fender 022707, as Hammond's replacement 194A: 4 H at 50 mA and
    // 167 ohms (sibling).
    d.chokeHenries = 4.0;
    d.chokeOhms = 167.0;
    d.screenCap = 22e-6;         // C33
    d.inverterDrop = 4.7e3;      // R74
    d.inverterCap = 22e-6;       // C35
    d.preampDrop = 10e3;         // R75
    d.preampCap = 22e-6;         // C36
    return d;
}

// Studio 6L6GC tube bass power amp (Ampeg B-15N heritage, ~28 W into 8 ohms):
// twin 6L6GCs with gentler negative feedback (~2.4 ohm source impedance),
// deep-core output transformer, and a higher-impedance 5AR4-style supply for
// classic warm B+ sag.
constexpr PushPullDesign BassTubeStudioDesign() noexcept
{
    PushPullDesign d {};
    d.inputCap = 47e-9;          // estimate: passes 30.9 Hz B0 fundamental cleanly
    d.plateFirst = 82e3;         // sibling: 12AX7 long-tailed pair (HotRodDeluxe)
    d.plateSecond = 100e3;       // sibling: asymmetric plate loads balance LTP swing
    d.cathodeResistor = 470.0;   // sibling: LTP bias
    d.tailResistor = 6.8e3;      // sibling: LTP bias tail
    d.feedbackShunt = 4.7e3;     // sibling
    d.gridLeak = 1e6;            // sibling
    d.secondGridCap = 220e-9;    // estimate: sub-2 Hz feedback reference for low bass
    d.plateCap = 47e-12;         // sibling: ultrasonic stability
    d.feedbackResistor = 4.7e3;  // estimate: closed-loop NFB yields ~2.4 ohm output damping into 8 ohms
    d.presenceCap = 100e-9;      // sibling
    d.presenceOhms = 25e3;       // sibling
    d.couplingCap = 100e-9;      // sibling
    d.biasFeed = 220e3;          // spec: standard 6L6GC max fixed-bias grid leak
    d.gridStopper = 1.5e3;       // sibling
    d.biasVolts = -46.0;         // estimate: starting point for 35 mA secant bias
    d.idleCurrent = 0.035;       // estimate: ~14 W/tube plate+screen dissipation at 420 V
    d.tubesPerSide = 1;          // two 6L6GC
    d.screenResistor = 1000.0;   // spec: B-15N 1k screen grid resistors
    d.flyback = semiconductors::kR3000; // sibling: inductive spike protection
    d.plateToPlate = 4200.0;     // sibling: classic twin-6L6 bass primary into 8 ohms
    d.ratedLoad = 8.0;
    d.primaryResistance = 95.0;  // sibling (Hammond 1750JA mean)
    d.secondaryResistance = 0.45;// sibling
    d.leakage = 25.0e-3;         // estimate: tight bass OT leakage
    d.magnetising = 18.0;        // estimate: deeper bass primary inductance
    d.rectifierPeak = 445.0;     // estimate: ~420 V loaded B+ at idle
    d.windingResistance = 110.0; // estimate: higher supply impedance for smooth vintage sag
    d.mainsHz = 60.0;
    d.reservoir = 40e-6;         // spec: B-15N 40 uF reservoir
    d.chokeHenries = 4.0;        // sibling
    d.chokeOhms = 160.0;         // sibling
    d.screenCap = 20e-6;         // spec: 20 uF screen filter
    d.inverterDrop = 4.7e3;      // sibling
    d.inverterCap = 20e-6;
    d.preampDrop = 10e3;         // sibling
    d.preampCap = 20e-6;
    return d;
}

// High-headroom 6550 rock bass power amp (Ampeg SVT heritage, ~300 W into 4 ohms):
// sextet of 6550s (3 per side via tubes::InParallel), heavy-iron output
// transformer, and stiff high-voltage supply.
constexpr PushPullDesign BassRockStackDesign() noexcept
{
    PushPullDesign d {};
    d.inputCap = 47e-9;          // estimate: preserves 30.9 Hz B0
    d.plateFirst = 82e3;         // sibling: 12AX7 LTP
    d.plateSecond = 100e3;       // sibling
    d.cathodeResistor = 470.0;   // sibling
    d.tailResistor = 6.8e3;      // estimate: firm LTP tail drive for 6 output tubes
    d.feedbackShunt = 4.7e3;     // sibling
    d.gridLeak = 1e6;            // sibling
    d.secondGridCap = 220e-9;    // estimate
    d.plateCap = 47e-12;         // sibling
    d.feedbackResistor = 8.2e3;  // estimate: SVT negative feedback (~1.5 ohm output damping into 4 ohms)
    d.presenceCap = 100e-9;      // sibling
    d.presenceOhms = 25e3;       // sibling
    d.couplingCap = 100e-9;      // sibling
    d.biasFeed = 150e3;          // spec: 3 parallel 470k bias feeds (~157k equivalent)
    d.gridStopper = 500.0;       // spec: 3 parallel 1.5k grid stoppers
    d.biasVolts = -63.0;         // estimate: starting point for 35 mA/tube secant bias
    d.idleCurrent = 0.035;       // estimate: 105 mA per 3-tube side at ~555 V B+
    d.tubesPerSide = 3;          // six 6550 (3 in parallel per side)
    d.screenResistor = 156.0;    // spec: 3 parallel 470 ohm screen resistors
    d.flyback = semiconductors::kR3000; // sibling
    d.plateToPlate = 1800.0;     // reported: SVT 300 W 6550 sextet primary impedance
    d.ratedLoad = 4.0;
    d.primaryResistance = 24.0;  // estimate: heavy-gauge big-iron primary half
    d.secondaryResistance = 0.18;// estimate: 4 ohm tap copper resistance
    d.leakage = 12.0e-3;         // estimate: low-leakage big-iron OT
    d.magnetising = 22.0;        // estimate: high bass inductance
    d.rectifierPeak = 590.0;     // estimate: ~555 V stiff B+
    d.windingResistance = 22.0;  // estimate: stiff high-current power transformer
    d.mainsHz = 60.0;
    d.reservoir = 220e-6;        // estimate: SVT stiff reservoir capacitance
    d.chokeHenries = 2.0;        // estimate: high-current choke
    d.chokeOhms = 35.0;          // estimate
    d.screenCap = 100e-6;        // estimate
    d.inverterDrop = 33e3;       // estimate: drops ~550 V screens to ~400 V for 12AX7 LTP
    d.inverterCap = 47e-6;       // estimate
    d.preampDrop = 22e3;         // estimate: drops to ~345 V for 12AX7 preamp
    d.preampCap = 47e-6;         // estimate
    return d;
}

// 50 W British EL34 Plexi / 1987 power section (~50 W into 8 ohms):
// dual EL34 pentodes with moderate NFB from the 8-ohm tap (47k into 4.7k
// shunt) for classic British upper-mid growl, open presence, and smooth
// tube-supply sag.
constexpr PushPullDesign British50() noexcept
{
    PushPullDesign d {};
    d.inputCap = 22e-9;
    d.plateFirst = 82e3;
    d.plateSecond = 100e3;
    d.cathodeResistor = 470.0;
    d.tailResistor = 10e3;
    d.feedbackShunt = 4.7e3;
    d.gridLeak = 1e6;
    d.secondGridCap = 100e-9;
    d.plateCap = 47e-12;
    d.feedbackResistor = 47e3;   // 47k on 8-ohm tap -> lighter damping, classic punch
    d.presenceCap = 100e-9;
    d.presenceOhms = 25e3;
    d.couplingCap = 22e-9;       // 22nF tighter coupling caps prevent blocking distortion
    d.biasFeed = 220e3;
    d.gridStopper = 5.6e3;
    d.biasVolts = -38.0;
    d.idleCurrent = 0.042;
    d.tubesPerSide = 1;          // two EL34
    d.screenResistor = 1000.0;
    d.flyback = semiconductors::kR3000;
    d.plateToPlate = 3400.0;
    d.ratedLoad = 8.0;
    d.primaryResistance = 78.0;
    d.secondaryResistance = 0.38;
    d.leakage = 22.0e-3;
    d.magnetising = 12.0;
    d.rectifierPeak = 455.0;     // ~435 V B+ at idle
    d.windingResistance = 60.0;
    d.mainsHz = 60.0;
    d.reservoir = 50e-6;
    d.chokeHenries = 3.0;
    d.chokeOhms = 120.0;
    d.screenCap = 50e-6;
    d.inverterDrop = 10e3;
    d.inverterCap = 32e-6;
    d.preampDrop = 10e3;
    d.preampCap = 32e-6;
    return d;
}

// 100 W California 4x6L6GC modern high-gain power amp (~100 W into 8 ohms):
// quartet of 6L6GCs (2 per side via tubes::InParallel), heavy-iron 100 W OT,
// tight silicon supply, and deep negative feedback with Presence control.
constexpr PushPullDesign California100() noexcept
{
    PushPullDesign d {};
    d.inputCap = 22e-9;
    d.plateFirst = 82e3;
    d.plateSecond = 100e3;
    d.cathodeResistor = 470.0;
    d.tailResistor = 6.8e3;
    d.feedbackShunt = 4.7e3;
    d.gridLeak = 1e6;
    d.secondGridCap = 100e-9;
    d.plateCap = 47e-12;
    d.feedbackResistor = 33e3;
    d.presenceCap = 100e-9;
    d.presenceOhms = 25e3;
    d.couplingCap = 47e-9;
    d.biasFeed = 220e3;
    d.gridStopper = 750.0;       // 2 parallel 1.5k grid stoppers
    d.biasVolts = -50.0;
    d.idleCurrent = 0.032;
    d.tubesPerSide = 2;          // four 6L6GC (2 per side)
    d.screenResistor = 235.0;    // 2 parallel 470 ohm screen resistors
    d.flyback = semiconductors::kR3000;
    d.plateToPlate = 2100.0;
    d.ratedLoad = 8.0;
    d.primaryResistance = 42.0;
    d.secondaryResistance = 0.28;
    d.leakage = 16.0e-3;
    d.magnetising = 15.0;
    d.rectifierPeak = 510.0;     // ~485 V bold headroom B+
    d.windingResistance = 32.0;  // tight silicon rectifier supply
    d.mainsHz = 60.0;
    d.reservoir = 110e-6;
    d.chokeHenries = 3.0;
    d.chokeOhms = 65.0;
    d.screenCap = 110e-6;
    d.inverterDrop = 12e3;
    d.inverterCap = 47e-6;
    d.preampDrop = 10e3;
    d.preampCap = 47e-6;
    return d;
}

} // namespace protocodus::dsp::amps
