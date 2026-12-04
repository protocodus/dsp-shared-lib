#pragma once

// Electric bass amplifier models driving a loudspeaker load:
//
//   TubeStudio   classic warm studio tube bass head (B-15 heritage, 2.4 ohm
//                output impedance, gentle 180 Hz emphasis, smooth sag)
//   RockStack    big-iron rock bass head (SVT heritage, 1.8 ohm output
//                impedance, 680 Hz mid growl)
//   SolidPunch   modern FET/solid-state bass head (0.25 ohm damping, crisp
//                1.4 kHz presence, tight supply)
//
// Each offers Clean, Overdrive (warm staged drive + 25% sub-preserving clean
// blend below 115 Hz), and Distortion (high-gain saturation + 35% clean sub
// blend), a prewarped 3-band tone stack + Contour (400 Hz scoop / 2.2 kHz
// shelf), dynamic power-stage B+ sag, and LinearCircuit electro-mechanical
// loudspeaker coupling returning the cone's velocity (m/s).

#include "ProtocodusDSP/Circuits/LinearCircuit.h"
#include "ProtocodusDSP/Filters/Biquad.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Speakers/Loudspeaker.h"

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

    void Build(const speakers::DriverParameters& driver, const speakers::Cabinet& cabinet) noexcept
    {
        speakerLoad = {};
        speakerLoad.AddVoltageInput(1, 0);
        // Output source impedance (estimate: 2.4 / 1.8 / 0.25 ohms for tube / rock / solid-state).
        loadSourceResistance = speakerLoad.AddResistor(1, 2, 2.4);
        const auto load = speakers::Load(driver, cabinet);
        loadVelocityPerVolt = load.velocityPerVolt;
        loadParts = speakers::AddLoudspeaker(speakerLoad, 2, 0, 3, 4, load);
        built = true;
    }

    void Prepare(double sampleRate) noexcept
    {
        rate = math::Clamp(sampleRate, 8000.0, 384000.0);
        // Dynamic B+ sag attack (8 ms) and release (140 ms) time constants (estimate).
        sagAttack = 1.0 - math::Exp(-1.0 / (0.008 * rate));
        sagRelease = 1.0 - math::Exp(-1.0 / (0.140 * rate));
        speakerLoad.Prepare(rate);
        UpdateSpeakerLoad();
        UpdateTopologyFilters();
        UpdateToneFilters();
        Reset();
    }

    void SetLoad(const speakers::DriverParameters& driver, const speakers::Cabinet& cabinet) noexcept
    {
        const auto load = speakers::Load(driver, cabinet);
        loadVelocityPerVolt = load.velocityPerVolt;
        speakers::SetLoudspeaker(speakerLoad, loadParts, load);
        UpdateSourceResistance();
        speakerLoad.Update();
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
    }

    // One sample at `rate`: input volts into amp, returns cone velocity (m/s).
    double Process(double inputVolts, double* speakerVoltage = nullptr) noexcept
    {
        const double clean = inputHpf.Process(inputVolts);
        const double emphasized = preEmphasis.Process(clean);

        // Two-stage nonlinear preamp (asymmetric triode/FET -> symmetric saturation).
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

        // Power-amp stage nonlinearity with dynamic B+ sag and warm even-harmonic transformer flux.
        const double pwrIn = pre * masterDrive;
        const double absPwrIn = math::Abs(pwrIn);
        const double sagCoeff = absPwrIn > sagEnv ? sagAttack : sagRelease;
        sagEnv = math::FlushDenormal(sagEnv + sagCoeff * (absPwrIn - sagEnv));
        const double sagDrop = 1.0 / (1.0 + chSagCoeffScale * sagEnv);
        const double pwrDrive = pwrIn / (1.0 + 0.12 * sagEnv) * 0.25;
        // 14 V peak nominal power-stage swing (estimate: 50-300 W into 4/8 ohm bass load).
        const double vAmp = 14.0 * sagDrop * math::TanhFast(pwrDrive + 0.04 * pwrDrive * pwrDrive / (1.0 + math::Abs(pwrDrive)));

        double eq = bassFilter.Process(vAmp);
        eq = midFilter.Process(eq);
        eq = trebleFilter.Process(eq);
        eq = contourMid.Process(eq);
        eq = contourHigh.Process(eq);
        eq = dcBlock.Process(eq);
        if (speakerVoltage)
            *speakerVoltage = eq;

        speakerLoad.Ready();
        const double vMotional = speakerLoad.Output(loadParts.motional, &eq);
        speakerLoad.Advance(&eq);
        return vMotional * loadVelocityPerVolt;
    }

    bool IsBuilt() const noexcept { return built; }

private:
    void UpdateSourceResistance() noexcept
    {
        // Output impedances (estimate): TubeStudio 2.4 ohm, RockStack 1.8 ohm, SolidPunch 0.25 ohm.
        double rOut = 2.4;
        if (model == BassModel::RockStack)
            rOut = 1.8;
        else if (model == BassModel::SolidPunch)
            rOut = 0.25;
        speakerLoad.SetResistance(loadSourceResistance, rOut);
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
        }
        else if (channel == BassChannel::Overdrive)
        {
            chDriveBase = 2.6;
            chDriveSpan = 8.5;
            chSubShare = 0.28;
            chAsym = 0.20;
            chS2Drive = 1.4;
            chLevel = 0.38;
        }
        else
        {
            chDriveBase = 5.0;
            chDriveSpan = 18.0;
            chSubShare = 0.38;
            chAsym = 0.24;
            chS2Drive = 1.4;
            chLevel = 0.26;
        }
        if (model == BassModel::SolidPunch)
        {
            chAsym *= 0.35;
            chSagCoeffScale = 0.05;
        }
        else
        {
            chSagCoeffScale = 0.18;
        }
        UpdateGainAndMaster();
    }

    void UpdateGainAndMaster() noexcept
    {
        driveScale = chDriveBase + chDriveSpan * controls.gain * controls.gain;
        masterDrive = (0.35 + 2.6 * controls.master * controls.master) * ampOutGain;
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
    double chSagCoeffScale = 0.18;
    double driveScale = 1.0, masterDrive = 1.0;
    double sagEnv = 0.0, sagAttack = 0.0, sagRelease = 0.0;

    filters::Biquad inputHpf {}, subSplitLp {}, preEmphasis {};
    filters::Biquad bassFilter {}, midFilter {}, trebleFilter {}, contourMid {}, contourHigh {}, dcBlock {};

    circuits::LinearCircuit<4, 3, 1, 1> speakerLoad {};
    int loadSourceResistance = 0;
    speakers::LoudspeakerParts loadParts {};
    double loadVelocityPerVolt = 0.05;
};

} // namespace protocodus::dsp::amps
