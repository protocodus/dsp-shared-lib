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
#include "ProtocodusDSP/Semiconductors/Diode.h"
#include "ProtocodusDSP/Speakers/Loudspeaker.h"
#include "ProtocodusDSP/Tubes/Pentode.h"
#include "ProtocodusDSP/Tubes/Triode.h"

namespace protocodus::dsp::amps {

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
        d = design;
        invRectifierPeak = 1.0 / d.rectifierPeak;
        rectifierScale = 2.0 * d.rectifierPeak / (math::kPi * d.windingResistance);
        // The output transformer's primary makes the currents a poor
        // unknown (TubeCircuit::SolveForVoltages).
        amp.SolveForVoltages();
        BuildInverter(inverterTube);
        BuildOutput(powerTubes, driver, cabinet);
        amp.MarkRuntimeOutputs();
        RegisterDiagnostics();
        BuildSupply();
    }

    // Discretises at the rate and settles at idle with the preamp drawing
    // `preampIdle` amps; as often as the rate changes.
    void Prepare(double sampleRate, double preampIdle) noexcept
    {
        amp.Circuit().Prepare(sampleRate);
        supply.Prepare(sampleRate);
        preampCurrent = preampIdle;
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
        amp.Update();
    }

    // 0 to 1; the rheostat's resistance falls as presence rises (linear).
    void SetPresence(double position) noexcept
    {
        const double clamped = math::Clamp(position, 0.0, 1.0);
        if (hasPresence && clamped == lastPresence)
            return;
        lastPresence = clamped;
        hasPresence = true;
        const double ohms = d.presenceOhms * (1.0 - clamped);
        amp.Circuit().SetResistance(presenceResistor, math::Max(ohms, 1.0));
        amp.Update();
    }

    // One sample: `drive` volts at the inverter's input capacitor, and the
    // current the preamp draws from node X. Returns the speaker's voltage.
    double Process(double drive, double preampAmps) noexcept
    {
        preampCurrent = preampAmps;
        RunSupply();
        amp.SetInput(inDrive, drive);
        SupplyAmp();
        amp.Process();
        return amp.Output(speakerOutput);
    }

    // Each cone's velocity this sample, m/s.
    double ConeVelocity() const noexcept { return amp.Output(motionalOutput) * velocityPerVolt; }

    // The preamp's supply, node X, as of the last sample.
    double PreampSupply() const noexcept { return supplyVolts[kX]; }

    // What the supply and the tubes stand at, for tests and meters.
    double BPlus() const noexcept { return supplyVolts[kBPlus]; }
    double ScreenSupply() const noexcept { return supplyVolts[kScreen]; }
    double InverterSupply() const noexcept { return supplyVolts[kY]; }
    double PlateCurrent(int side) const noexcept { return amp.Current(side == 0 ? tubeA : tubeB, 0); }
    double ScreenCurrent(int side) const noexcept { return amp.Current(side == 0 ? tubeA : tubeB, 1); }
    double InverterCurrent() const noexcept { return amp.Current(triodeA, 0) + amp.Current(triodeB, 0); }
    double PowerGrid(int side) const noexcept { return amp.Sensed(side == 0 ? tubeA : tubeB, 0); }
    double BiasVolts() const noexcept { return bias; }
    double InverterTail() const noexcept { return amp.Output(tailOutput); }
    double InverterPlate(int side) const noexcept { return amp.Output(side == 0 ? plateOutputA : plateOutputB); }
    double PowerPlate(int side) const noexcept { return amp.Output(side == 0 ? powerPlateA : powerPlateB); }

    // The idle operating point: the amp settles with the supply's voltages
    // and the supply with the amp's currents, until the supply stops moving.
    void Settle() noexcept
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
            // The reservoir's top where the rectifier delivers what the
            // stages draw, and the source behind the winding that gives it.
            const double total = TotalCurrent();
            rectifierVolts = RectifierTop(total) + d.windingResistance * total;
            const auto last = supplyVolts;
            SupplyInputs(rectifierVolts);
            // Settled, a sample reads the steady voltages; settle again so
            // that sample leaves no trace.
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

    // Restores the last settled idle operating point in O(1) without solving.
    void Reset() noexcept
    {
        if (!hasIdle)
            return;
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
        presenceResistor = c.AddResistor(nPresence, 0, d.presenceOhms);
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
        const double x = math::Clamp(top * invRectifierPeak, 0.0, 1.0);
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
        supplyInputs[rectifierInput] = source;
        supplyInputs[plateLoad] = PlateCurrent(0) + PlateCurrent(1);
        supplyInputs[screenLoad] = ScreenCurrent(0) + ScreenCurrent(1);
        supplyInputs[inverterLoad] = InverterCurrent();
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
        for (int k = 0; k < 4; ++k)
            supplyVolts[k] = y[k];
        rectifierTop = y[kTop];
    }

    PushPullDesign d {};
    // 4 tubes and 2 diodes, 12 currents: the triodes' plates and grids, the
    // pentodes' plates, screens and grids, the diodes. Up to 23 reactive parts
    // with a speaker: 9 in the inverter (plateCap the tenth), 6 in the power
    // tubes, 2 in the transformer, 3 in the speaker.
    TubeCircuit<kNodes, 23, 5, 7, 12> amp;
    circuits::LinearCircuit<7, 5, 5, 5> supply;
    semiconductors::DiodeModel flyback;

    int inDrive = 0, inSupply = 0, inBias = 0, inBPlus = 0, inScreen = 0, presenceResistor = 0;
    int triodeA = 0, triodeB = 0, tubeA = 0, tubeB = 0;
    int tailOutput = 0, plateOutputA = 0, plateOutputB = 0;
    int speakerOutput = 0, motionalOutput = 0, powerPlateA = 0, powerPlateB = 0;
    int rectifierInput = 0, plateLoad = 0, screenLoad = 0, inverterLoad = 0, preampLoad = 0;
    double velocityPerVolt = 0.0;
    speakers::LoudspeakerParts speakerParts {};

    double supplyInputs[5] {};
    std::array<double, 4> supplyVolts {};
    double bias = 0.0, rectifierVolts = 0.0, rectifierTop = 0.0, preampCurrent = 0.0;
    double invRectifierPeak = 1.0, rectifierScale = 0.0;
    double lastPresence = 0.0;
    bool hasPresence = false;

    struct IdleState
    {
        TubeCircuit<kNodes, 23, 5, 7, 12>::IdleState amp {};
        circuits::LinearCircuit<7, 5, 5, 5>::State supply {};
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
