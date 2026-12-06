#pragma once

// Electric bass amplifier models driving a loudspeaker load:
//
//   TubeStudio   classic warm studio tube bass head (B-15N heritage: two
//                12AX7 preamp stages feeding a schematic PushPullAmp of twin
//                6L6GCs with B+ sag and electro-mechanical speaker coupling)
//   RockStack    big-iron rock bass head (SVT heritage: two 12AX7 preamp
//                stages feeding a 6x 6550 PushPullAmp on a stiff high-voltage
//                supply into a 4-ohm heavy-iron output transformer)
//   SolidPunch   modern FET/solid-state bass head (0.25 ohm damping, crisp
//                1.4 kHz presence, tight supply)
//
// Each offers Clean, Overdrive (warm staged drive + sub-preserving clean
// blend below 125 Hz), and Distortion (high-gain saturation + clean sub
// blend), a prewarped 3-band tone stack + Contour (420 Hz scoop / 2.4 kHz
// shelf), real or dynamic power-stage B+ sag, and electro-mechanical
// loudspeaker coupling returning the cone's velocity (m/s).

#include "ProtocodusDSP/Amps/PowerAmp.h"
#include "ProtocodusDSP/Amps/TubeCircuit.h"
#include "ProtocodusDSP/Circuits/LinearCircuit.h"
#include "ProtocodusDSP/Filters/Biquad.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Speakers/Loudspeaker.h"
#include "ProtocodusDSP/Tubes/Pentode.h"
#include "ProtocodusDSP/Tubes/Triode.h"

namespace protocodus::dsp::amps {

enum class BassModel
{
    TubeStudio = 0,
    RockStack = 1,
    SolidPunch = 2,
};

enum class BassChannel
{
    Clean = 0,
    Overdrive = 1,
    Distortion = 2,
};

class BassAmplifier
{
public:
    struct Controls
    {
        double gain = 0.5, bass = 0.5, middle = 0.5, treble = 0.5, contour = 0.5, master = 0.5;
    };

    // Builds all three bass amplifiers once. Tube models are shared and must outlive
    // the BassAmplifier (`rockPowerTubes` is three 6550s in parallel per side).
    void Build(const tubes::TriodeModel& preampTube, const tubes::TriodeModel& inverterTube,
               const tubes::PentodeModel& studioPowerTubes, const tubes::PentodeModel& rockPowerTubes,
               const speakers::DriverParameters& driver, const speakers::Cabinet& cabinet) noexcept
    {
        BuildPreampStage(stage1, stage1In, stage1Supply, stage1Out, stage1Draw, preampTube, 33e3);
        BuildPreampStage(stage2, stage2In, stage2Supply, stage2Out, stage2Draw, preampTube, 68e3);
        studioPower.Build(inverterTube, studioPowerTubes, BassTubeStudioDesign(), &driver, cabinet);
        rockPower.Build(inverterTube, rockPowerTubes, BassRockStackDesign(), &driver, cabinet);
        // Set presence to neutral center (0.5) for bass head voicing.
        studioPower.SetPresence(0.5);
        rockPower.SetPresence(0.5);

        speakerLoad = {};
        speakerLoad.AddVoltageInput(1, 0);
        // Output source impedance (estimate: 0.25 ohms solid-state damping).
        loadSourceResistance = speakerLoad.AddResistor(1, 2, 0.25);
        const auto load = speakers::Load(driver, cabinet);
        loadVelocityPerVolt = load.velocityPerVolt;
        loadParts = speakers::AddLoudspeaker(speakerLoad, 2, 0, 3, 4, load);
        built = true;
    }

    void Prepare(double sampleRate) noexcept
    {
        rate = math::Clamp(sampleRate, 8000.0, 384000.0);
        // Dynamic B+ sag attack (8 ms) and release (140 ms) for SolidPunch (estimate).
        sagAttack = 1.0 - math::Exp(-1.0 / (0.008 * rate));
        sagRelease = 1.0 - math::Exp(-1.0 / (0.140 * rate));
        studioPower.Prepare(rate, kPreampIdleAmps);
        rockPower.Prepare(rate, kPreampIdleAmps);
        stage1.SetInput(stage1In, 0.0);
        stage1.SetInput(stage1Supply, studioPower.PreampSupply());
        stage1.Prepare(rate);
        stage2.SetInput(stage2In, 0.0);
        stage2.SetInput(stage2Supply, studioPower.PreampSupply());
        stage2.Prepare(rate);
        speakerLoad.Prepare(rate);
        UpdateSpeakerLoad();
        UpdateTopologyFilters();
        UpdateToneFilters();
        Settle();
        Reset();
    }

    // Settles idle tube operating points cleanly (not real-time; called by Prepare).
    void Settle() noexcept
    {
        studioPower.Settle();
        rockPower.Settle();
        const double supply = model == BassModel::RockStack ? rockPower.PreampSupply() : studioPower.PreampSupply();
        stage1.SetInput(stage1In, 0.0);
        stage1.SetInput(stage1Supply, supply);
        stage1.Settle();
        stage2.SetInput(stage2In, 0.0);
        stage2.SetInput(stage2Supply, supply);
        stage2.Settle();
        stage1Idle = stage1.SaveIdle();
        stage2Idle = stage2.SaveIdle();
        hasIdle = true;
    }

    void SetLoad(const speakers::DriverParameters& driver, const speakers::Cabinet& cabinet) noexcept
    {
        const auto load = speakers::Load(driver, cabinet);
        loadVelocityPerVolt = load.velocityPerVolt;
        speakers::SetLoudspeaker(speakerLoad, loadParts, load);
        UpdateSourceResistance();
        speakerLoad.Update();
        studioPower.SetLoad(driver, cabinet);
        rockPower.SetLoad(driver, cabinet);
    }

    void SetModel(BassModel m) noexcept
    {
        if (m == model)
            return;
        model = m;
        UpdateSourceResistance();
        speakerLoad.Update();
        UpdateTopologyFilters();
        UpdateToneFilters();
    }

    void SetChannel(BassChannel ch) noexcept
    {
        if (ch == channel)
            return;
        channel = ch;
        UpdateChannelParams();
    }

    void SetControls(const Controls& c) noexcept
    {
        const bool eqChanged = c.bass != controls.bass || c.middle != controls.middle
                            || c.treble != controls.treble || c.contour != controls.contour;
        controls.gain = math::Clamp(c.gain, 0.0, 1.0);
        controls.bass = math::Clamp(c.bass, 0.0, 1.0);
        controls.middle = math::Clamp(c.middle, 0.0, 1.0);
        controls.treble = math::Clamp(c.treble, 0.0, 1.0);
        controls.contour = math::Clamp(c.contour, 0.0, 1.0);
        controls.master = math::Clamp(c.master, 0.0, 1.0);
        UpdateGainAndMaster();
        if (eqChanged)
            UpdateToneFilters();
    }

    // Clears signal-path filters and SolidPunch state in O(1) without unsettling
    // the settled DC tube operating points (safe on the audio thread).
    void Reset() noexcept
    {
        inputHpf.Clear();
        subSplitLp.Clear();
        preEmphasis.Clear();
        bassFilter.Clear();
        midFilter.Clear();
        trebleFilter.Clear();
        contourMid.Clear();
        contourHigh.Clear();
        dcBlock.Clear();
        speakerLoad.Reset();
        sagEnv = 0.0;
        if (hasIdle)
        {
            stage1.RestoreIdle(stage1Idle);
            stage2.RestoreIdle(stage2Idle);
            studioPower.Reset();
            rockPower.Reset();
        }
    }

    // One sample at `rate`: input volts into amp, returns cone velocity (m/s).
    double Process(double inputVolts, double* speakerVoltage = nullptr) noexcept
    {
        const double clean = inputHpf.Process(inputVolts);
        const double emphasized = preEmphasis.Process(clean);

        if (model == BassModel::SolidPunch)
        {
            const double x = emphasized * driveScale;
            const double s1 = math::TanhFast(x + chAsym * x * x / (1.0 + math::Abs(x)));
            const double s2 = math::TanhFast(s1 * chS2Drive);
            double pre = s2;
            if (chSubShare > 0.0)
            {
                const double lowSub = subSplitLp.Process(clean);
                pre = s2 * (1.0 - 0.55 * chSubShare) + chSubShare * lowSub * 1.4;
            }
            pre *= chLevel;

            const double pwrIn = pre * masterDrive;
            const double absPwrIn = math::Abs(pwrIn);
            const double sagCoeff = absPwrIn > sagEnv ? sagAttack : sagRelease;
            sagEnv = math::FlushDenormal(sagEnv + sagCoeff * (absPwrIn - sagEnv));
            const double sagDrop = 1.0 / (1.0 + chSagCoeffScale * sagEnv);
            const double pwrDrive = pwrIn / (1.0 + 0.12 * sagEnv) * 0.25;
            // 14 V peak nominal power-stage swing (estimate: high-headroom FET rail).
            const double vAmp = 14.0 * sagDrop * math::TanhFast(pwrDrive + 0.04 * pwrDrive * pwrDrive / (1.0 + math::Abs(pwrDrive)));

            double eq = ApplyToneStack(vAmp);
            if (speakerVoltage)
                *speakerVoltage = eq;

            speakerLoad.Ready();
            const double vMotional = speakerLoad.Output(loadParts.motional, &eq);
            speakerLoad.Advance(&eq);
            return vMotional * loadVelocityPerVolt;
        }

        // Schematic 12AX7 preamp stages coupled to real 6L6GC / 6550 PushPullAmp.
        PushPullAmp& power = model == BassModel::TubeStudio ? studioPower : rockPower;
        const double supply = power.PreampSupply();
        stage1.SetInput(stage1Supply, supply);
        stage1.SetInput(stage1In, emphasized * tubeStage1Drive);
        stage1.Process();
        const double v1 = stage1.Output(stage1Out);

        stage2.SetInput(stage2Supply, supply);
        stage2.SetInput(stage2In, v1 * tubeStage2Drive);
        stage2.Process();
        double pre = stage2.Output(stage2Out) * tubeLevel;
        if (chSubShare > 0.0)
        {
            const double lowSub = subSplitLp.Process(clean);
            pre = pre * (1.0 - 0.35 * chSubShare) + chSubShare * lowSub * 1.25;
        }

        const double eq = ApplyToneStack(pre);
        const double preampAmps = stage1.Output(stage1Draw) + stage2.Output(stage2Draw);
        const double vSpk = power.Process(eq * tubeMasterDrive, preampAmps);
        if (speakerVoltage)
            *speakerVoltage = vSpk;
        return power.ConeVelocity();
    }

    const PushPullAmp& ActivePowerAmp() const noexcept
    {
        return model == BassModel::RockStack ? rockPower : studioPower;
    }

    bool IsBuilt() const noexcept { return built; }

private:
    // Idle draw of two 12AX7 common-cathode stages (~1.2 mA each at ~345 V).
    static constexpr double kPreampIdleAmps = 2.4e-3;
    using PreampStage = TubeCircuit<6, 5, 2, 2, 2>;

    static void BuildPreampStage(PreampStage& stage, int& inSig, int& inSupply, int& outSig, int& outDraw,
                                 const tubes::TriodeModel& tube, double gridStopperOhms) noexcept
    {
        stage = {};
        auto& c = stage.Circuit();
        const auto& p = tube.Parameters();
        // 1 input, 2 grid, 3 plate, 4 cathode, 5 supply, 6 coupled output.
        inSig = c.AddVoltageInput(1);
        inSupply = c.AddVoltageInput(5);
        c.AddResistor(1, 2, gridStopperOhms);
        c.AddResistor(2, 0, 1e6);           // grid leak
        c.AddCapacitor(2, 4, p.cgk);
        c.AddCapacitor(2, 3, p.cgp);
        c.AddCapacitor(3, 4, p.cpk);
        c.AddResistor(5, 3, 100e3);         // plate load
        c.AddResistor(4, 0, 1.5e3);         // cathode bias
        c.AddCapacitor(4, 0, 22e-6);        // cathode bypass
        c.AddCapacitor(3, 6, 47e-9);        // coupling capacitor (full 30 Hz bass)
        c.AddResistor(6, 0, 470e3);         // next-stage / tone-stack load
        stage.AddTriode(tube, 2, 3, 4);
        outSig = c.AddVoltageOutput(6);
        outDraw = c.AddSourceCurrentOutput(inSupply);
    }

    double ApplyToneStack(double v) noexcept
    {
        double eq = bassFilter.Process(v);
        eq = midFilter.Process(eq);
        eq = trebleFilter.Process(eq);
        eq = contourMid.Process(eq);
        eq = contourHigh.Process(eq);
        return dcBlock.Process(eq);
    }

    void UpdateSourceResistance() noexcept
    {
        // SolidPunch damping impedance (estimate: 0.25 ohms); tube heads use their
        // own PushPullAmp transformer + NFB source impedance.
        speakerLoad.SetResistance(loadSourceResistance, 0.25);
    }

    void UpdateSpeakerLoad() noexcept
    {
        UpdateSourceResistance();
        speakerLoad.Update();
    }

    void UpdateChannelParams() noexcept
    {
        // Preamp gain staging & parallel sub-bass retention (estimate, calibrated to -11 VU).
        if (channel == BassChannel::Clean)
        {
            chDriveBase = 1.0;
            chDriveSpan = 2.8;
            chSubShare = 0.0;
            chAsym = 0.13;
            chS2Drive = 0.9;
            chLevel = 1.0;

            tubeDriveBase = 0.22;
            tubeDriveSpan = 0.78;
            tubeStage2Drive = 0.032;
            tubeLevel = 0.0145;
        }
        else if (channel == BassChannel::Overdrive)
        {
            chDriveBase = 2.6;
            chDriveSpan = 8.5;
            chSubShare = 0.28;
            chAsym = 0.20;
            chS2Drive = 1.4;
            chLevel = 0.38;

            tubeDriveBase = 0.95;
            tubeDriveSpan = 2.8;
            tubeStage2Drive = 0.055;
            tubeLevel = 0.0085;
        }
        else
        {
            chDriveBase = 5.0;
            chDriveSpan = 18.0;
            chSubShare = 0.38;
            chAsym = 0.24;
            chS2Drive = 1.4;
            chLevel = 0.26;

            tubeDriveBase = 2.4;
            tubeDriveSpan = 6.5;
            tubeStage2Drive = 0.085;
            tubeLevel = 0.0065;
        }
        chSagCoeffScale = 0.05;
        UpdateGainAndMaster();
    }

    void UpdateGainAndMaster() noexcept
    {
        driveScale = chDriveBase + chDriveSpan * controls.gain * controls.gain;
        masterDrive = (0.35 + 2.6 * controls.master * controls.master) * ampOutGain;

        tubeStage1Drive = tubeDriveBase + tubeDriveSpan * controls.gain * controls.gain;
        // Scale tube power-amp input to match SolidPunch speaker voltage & cabinet balance.
        const double tubeScale = model == BassModel::RockStack ? 2.15 : 3.25;
        tubeMasterDrive = (0.35 + 2.6 * controls.master * controls.master) * ampOutGain * tubeScale;
    }

    void UpdateTopologyFilters() noexcept
    {
        // Sub-rumble safety at 18 Hz (preserves 30.9 Hz low B0 & 41.2 Hz E1); sub split at 125 Hz (estimate).
        inputHpf = filters::Design(filters::Shape::HighPass, 18.0, 0.707, 0.0, rate);
        dcBlock = filters::Design(filters::Shape::HighPass, 10.0, 0.707, 0.0, rate);
        subSplitLp = filters::Design(filters::Shape::LowPass, 125.0, 0.707, 0.0, rate);

        if (model == BassModel::TubeStudio)
        {
            preEmphasis = filters::Design(filters::Shape::Peak, 125.0, 0.65, 2.0, rate);
            ampOutGain = 1.0;
        }
        else if (model == BassModel::RockStack)
        {
            preEmphasis = filters::Design(filters::Shape::Peak, 420.0, 0.75, 1.8, rate);
            ampOutGain = 1.06;
        }
        else
        {
            preEmphasis = filters::Design(filters::Shape::Peak, 115.0, 0.70, 1.8, rate);
            ampOutGain = 0.96;
        }
        UpdateChannelParams();
    }

    void UpdateToneFilters() noexcept
    {
        const double bDb = (controls.bass - 0.5) * 16.0;
        const double mDb = (controls.middle - 0.5) * 14.0;
        const double tDb = (controls.treble - 0.5) * 16.0;
        const double c = controls.contour - 0.5;

        if (model == BassModel::TubeStudio)
        {
            bassFilter = filters::Design(filters::Shape::Peak, 65.0, 0.55, bDb, rate);
            midFilter = filters::Design(filters::Shape::Peak, 340.0, 0.75, mDb, rate);
            trebleFilter = filters::Design(filters::Shape::HighShelf, 1500.0, 0.65, tDb, rate);
        }
        else if (model == BassModel::RockStack)
        {
            bassFilter = filters::Design(filters::Shape::Peak, 75.0, 0.60, bDb, rate);
            midFilter = filters::Design(filters::Shape::Peak, 420.0, 0.85, mDb + 0.8, rate);
            trebleFilter = filters::Design(filters::Shape::HighShelf, 1800.0, 0.70, tDb, rate);
        }
        else
        {
            bassFilter = filters::Design(filters::Shape::Peak, 75.0, 0.65, bDb, rate);
            midFilter = filters::Design(filters::Shape::Peak, 400.0, 0.85, mDb, rate);
            trebleFilter = filters::Design(filters::Shape::HighShelf, 2000.0, 0.70, tDb, rate);
        }
        contourMid = filters::Design(filters::Shape::Peak, 420.0, 0.70, -7.5 * c, rate);
        contourHigh = filters::Design(filters::Shape::HighShelf, 2400.0, 0.70, 4.0 * c, rate);
    }

    double rate = 96000.0;
    bool built = false;
    BassModel model = BassModel::TubeStudio;
    BassChannel channel = BassChannel::Clean;
    Controls controls {};

    double ampOutGain = 1.0;
    double chDriveBase = 1.0, chDriveSpan = 2.8, chAsym = 0.08, chS2Drive = 0.9, chSubShare = 0.0, chLevel = 1.0;
    double chSagCoeffScale = 0.05;
    double driveScale = 1.0, masterDrive = 1.0;
    double tubeDriveBase = 0.22, tubeDriveSpan = 0.78, tubeStage2Drive = 0.032, tubeLevel = 0.085;
    double tubeStage1Drive = 0.415, tubeMasterDrive = 0.68;
    double sagEnv = 0.0, sagAttack = 0.0, sagRelease = 0.0;

    filters::Biquad inputHpf {}, subSplitLp {}, preEmphasis {};
    filters::Biquad bassFilter {}, midFilter {}, trebleFilter {}, contourMid {}, contourHigh {}, dcBlock {};

    PreampStage stage1 {}, stage2 {};
    PreampStage::IdleState stage1Idle {}, stage2Idle {};
    bool hasIdle = false;
    int stage1In = 0, stage1Supply = 0, stage1Out = 0, stage1Draw = 0;
    int stage2In = 0, stage2Supply = 0, stage2Out = 0, stage2Draw = 0;
    PushPullAmp studioPower {}, rockPower {};

    circuits::LinearCircuit<4, 3, 1, 1> speakerLoad {};
    int loadSourceResistance = 0;
    speakers::LoudspeakerParts loadParts {};
    double loadVelocityPerVolt = 0.05;
};

} // namespace protocodus::dsp::amps
