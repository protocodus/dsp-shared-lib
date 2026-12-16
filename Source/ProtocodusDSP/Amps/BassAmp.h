#pragma once

// Electric bass amplifier models driving a loudspeaker load:
//
//   TubeStudio   classic warm studio tube bass head (B-15N heritage: twin
//                6SL7GT octal preamp stages, passive James/Baxandall tone
//                stack circuit, and twin 6L6GC PushPullAmp with B+ sag)
//   RockStack    big-iron rock bass head (SVT heritage: 12AX7 input + 12AU7
//                driver preamp stages, passive James/Baxandall + active
//                mid/contour stack, and 6x 6550 PushPullAmp on stiff B+)
//   SolidPunch   modern FET/solid-state bass head (PolyADAA Cubic4/Gauss4
//                JFET + power stage clipping, RMS optical/VCA compression,
//                phase-aligned 125 Hz Linkwitz-Riley sub blend, 0.25 ohm damping)
//
// Each offers Clean, Overdrive, and Distortion, smooth click-free tone slewing
// (SetCoefficients preserves delay state), separate settled idle snapshots for
// TubeStudio and RockStack supplies, and electro-mechanical loudspeaker
// coupling returning cone + Helmholtz port radiating velocity (m/s).

#include "ProtocodusDSP/Amps/PowerAmp.h"
#include "ProtocodusDSP/Amps/TubeCircuit.h"
#include "ProtocodusDSP/Circuits/LinearCircuit.h"
#include "ProtocodusDSP/Filters/Biquad.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Speakers/Loudspeaker.h"
#include "ProtocodusDSP/Tubes/Pentode.h"
#include "ProtocodusDSP/Tubes/Triode.h"
#include "ProtocodusDSP/Waveshapers/PolyAdaa.h"

#include <array>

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
    // the BassAmplifier (`rockPowerTubes` is three 6550s in parallel per side;
    // optional `studioPreampTube` defaults to `preampTube` and `rockDriverTube` defaults
    // to `preampTube` when omitted).
    void Build(const tubes::TriodeModel& preampTube, const tubes::TriodeModel& inverterTube,
               const tubes::PentodeModel& studioPowerTubes, const tubes::PentodeModel& rockPowerTubes,
               const speakers::DriverParameters& driver, const speakers::Cabinet& cabinet,
               const tubes::TriodeModel* studioPreampTube = nullptr,
               const tubes::TriodeModel* rockDriverTube = nullptr) noexcept
    {
        const tubes::TriodeModel& studioPre = studioPreampTube ? *studioPreampTube : preampTube;
        const tubes::TriodeModel& rockDrv = rockDriverTube ? *rockDriverTube : preampTube;

        // TubeStudio (B-15N heritage): warm 6SL7 octal stages (2.2k cathode, 47nF sub-rich coupling).
        BuildPreampStage(studioStage1, studio1In, studio1Supply, studio1Out, studio1Draw, studioPre, 33e3, 2.2e3, 100e3);
        BuildPreampStage(studioStage2, studio2In, studio2Supply, studio2Out, studio2Draw, studioPre, 47e3, 2.2e3, 100e3);

        // RockStack (SVT heritage): 12AX7EHX gain stage into lower-rp 12AU7 driver (1.8k cathode, 68k plate).
        BuildPreampStage(rockStage1, rock1In, rock1Supply, rock1Out, rock1Draw, preampTube, 33e3, 1.5e3, 100e3);
        BuildPreampStage(rockStage2, rock2In, rock2Supply, rock2Out, rock2Draw, rockDrv, 47e3, 1.8e3, 68e3);

        studioPower.Build(inverterTube, studioPowerTubes, BassTubeStudioDesign(), &driver, cabinet);
        rockPower.Build(inverterTube, rockPowerTubes, BassRockStackDesign(), &driver, cabinet);
        studioPower.SetPresence(0.5);
        rockPower.SetPresence(0.5);

        // Passive James (1949) Bass & Treble tone stack circuit.
        toneStack = {};
        toneIn = toneStack.AddVoltageInput(1);
        toneStack.AddResistor(1, 2, 47e3);
        toneStack.AddCapacitor(2, 3, 10e-9);
        toneStack.AddCapacitor(3, 4, 10e-9);
        toneStack.AddResistor(4, 0, 47e3);
        toneBassPot = toneStack.AddPot(4, 3, 2, 500e3, circuits::Taper::Linear, 0.5);
        toneStack.AddResistor(3, 7, 180e3);

        toneStack.AddCapacitor(1, 5, 1.5e-9);
        toneStack.AddCapacitor(6, 0, 1.5e-9);
        toneStack.AddResistor(6, 0, 10e6); // DC reference for MNA stability
        toneTreblePot = toneStack.AddPot(6, 7, 5, 500e3, circuits::Taper::Linear, 0.5);
        toneStack.AddResistor(7, 0, 2.2e6);
        toneOut = toneStack.AddVoltageOutput(7);

        speakerLoad = {};
        speakerLoad.AddVoltageInput(1, 0);
        // Output source impedance (estimate: 0.25 ohms solid-state damping).
        loadSourceResistance = speakerLoad.AddResistor(1, 2, 0.25);
        const auto load = speakers::Load(driver, cabinet);
        loadVelocityPerVolt = load.velocityPerVolt;
        loadParts = speakers::AddLoudspeaker(speakerLoad, 2, 0, 3, 4, load, 5);
        terminalOutput = speakerLoad.AddVoltageOutput(2);
        InvalidateToneCache();
        ConfigurePolyAdaa();
        built = true;
        prepared = false;
    }

    void Prepare(double sampleRate) noexcept
    {
        if (!built)
            return;
        rate = math::IsFinite(sampleRate) ? math::Clamp(sampleRate, 8000.0, 384000.0) : 48000.0;
        // SolidPunch B+ sag & optical/VCA compressor envelopes.
        sagAttack = 1.0 - math::Exp(-1.0 / (0.008 * rate));
        sagRelease = 1.0 - math::Exp(-1.0 / (0.140 * rate));
        compAttack = 1.0 - math::Exp(-1.0 / (0.006 * rate));
        compRelease = 1.0 - math::Exp(-1.0 / (0.095 * rate));

        ConfigurePolyAdaa();

        studioPower.Prepare(rate, kPreampIdleAmps);
        rockPower.Prepare(rate, kPreampIdleAmps);

        studioStage1.SetInput(studio1In, 0.0);
        studioStage1.SetInput(studio1Supply, studioPower.PreampSupply());
        studioStage1.Prepare(rate);
        studioStage2.SetInput(studio2In, 0.0);
        studioStage2.SetInput(studio2Supply, studioPower.PreampSupply());
        studioStage2.Prepare(rate);

        rockStage1.SetInput(rock1In, 0.0);
        rockStage1.SetInput(rock1Supply, rockPower.PreampSupply());
        rockStage1.Prepare(rate);
        rockStage2.SetInput(rock2In, 0.0);
        rockStage2.SetInput(rock2Supply, rockPower.PreampSupply());
        rockStage2.Prepare(rate);

        toneStack.Prepare(rate);
        speakerLoad.Prepare(rate);
        UpdateSpeakerLoad();
        UpdateTopologyFilters();
        InvalidateToneCache();
        UpdateToneFilters();
        Settle();
        Reset();
        prepared = true;
    }

    // Settles idle tube operating points separately per tube model (not real-time).
    void Settle() noexcept
    {
        studioPower.Settle();
        rockPower.Settle();

        const double studioSupply = studioPower.PreampSupply();
        studioStage1.SetInput(studio1In, 0.0);
        studioStage1.SetInput(studio1Supply, studioSupply);
        studioStage1.Settle();
        studioStage2.SetInput(studio2In, 0.0);
        studioStage2.SetInput(studio2Supply, studioSupply);
        studioStage2.Settle();
        studio1Idle = studioStage1.SaveIdle();
        studio2Idle = studioStage2.SaveIdle();

        const double rockSupply = rockPower.PreampSupply();
        rockStage1.SetInput(rock1In, 0.0);
        rockStage1.SetInput(rock1Supply, rockSupply);
        rockStage1.Settle();
        rockStage2.SetInput(rock2In, 0.0);
        rockStage2.SetInput(rock2Supply, rockSupply);
        rockStage2.Settle();
        rock1Idle = rockStage1.SaveIdle();
        rock2Idle = rockStage2.SaveIdle();

        hasIdle = true;
    }

    void SetLoad(const speakers::DriverParameters& driver, const speakers::Cabinet& cabinet) noexcept
    {
        if (!built)
            return;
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
        if (!built)
            return;
        if (model == BassModel::SolidPunch)
            ResetSolidPunchState();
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
        if (!built)
            return;
        UpdateChannelParams();
    }

    void SetControls(const Controls& c) noexcept
    {
        const double gain = math::IsFinite(c.gain) ? math::Clamp(c.gain, 0.0, 1.0) : controls.gain;
        const double bass = math::IsFinite(c.bass) ? math::Clamp(c.bass, 0.0, 1.0) : controls.bass;
        const double middle = math::IsFinite(c.middle) ? math::Clamp(c.middle, 0.0, 1.0) : controls.middle;
        const double treble = math::IsFinite(c.treble) ? math::Clamp(c.treble, 0.0, 1.0) : controls.treble;
        const double contour = math::IsFinite(c.contour) ? math::Clamp(c.contour, 0.0, 1.0) : controls.contour;
        const double master = math::IsFinite(c.master) ? math::Clamp(c.master, 0.0, 1.0) : controls.master;
        const bool eqChanged = bass != controls.bass || middle != controls.middle
                            || treble != controls.treble || contour != controls.contour;
        controls.gain = gain;
        controls.bass = bass;
        controls.middle = middle;
        controls.treble = treble;
        controls.contour = contour;
        controls.master = master;
        UpdateGainAndMaster();
        if (eqChanged && built)
            UpdateToneFilters();
    }

    // Clears signal-path filters, PolyADAA shapers, and restored idle points in O(1).
    void Reset() noexcept
    {
        inputHpf.Clear();
        subSplitLp.Clear();
        subDriveLp.Clear();
        subDriveHp.Clear();
        preEmphasis.Clear();
        for (auto& stage : toneCascade)
            stage.Clear();
        toneStack.Reset();
        speakerLoad.Reset();
        ResetSolidPunchState();
        if (hasIdle)
        {
            studioStage1.RestoreIdle(studio1Idle);
            studioStage2.RestoreIdle(studio2Idle);
            rockStage1.RestoreIdle(rock1Idle);
            rockStage2.RestoreIdle(rock2Idle);
            studioPower.Reset();
            rockPower.Reset();
        }
    }

    int LatencySamples() const noexcept
    {
        return model == BassModel::SolidPunch ? 4 : 0;
    }

    // One sample at `rate`: input volts into amp, returns radiating velocity (m/s).
    double Process(double inputVolts, double* speakerVoltage = nullptr) noexcept
    {
        if (!built || !prepared)
        {
            if (speakerVoltage)
                *speakerVoltage = 0.0;
            return 0.0;
        }
        if (model == BassModel::SolidPunch)
        {
            const double passiveOut = StepPreEqSolidPunch(inputVolts);
            const double eq = ApplyActiveToneCascade(passiveOut);
            bool ok = true;
            const double vel = StepPostEqSolidPunch(eq, speakerVoltage, ok);
            if (!ok)
            {
                Reset();
                if (speakerVoltage)
                    *speakerVoltage = 0.0;
                return 0.0;
            }
            return vel;
        }

        double preampAmps = 0.0;
        const double passiveOut = StepPreEqTube(inputVolts, preampAmps);
        const double eq = ApplyActiveToneCascade(passiveOut);
        bool ok = true;
        const double vel = StepPostEqTube(eq, preampAmps, speakerVoltage, ok);
        if (!ok)
        {
            Reset();
            if (speakerVoltage)
                *speakerVoltage = 0.0;
            return 0.0;
        }
        return vel;
    }

    // Block processing at `rate`: runs the 6-biquad active tone cascade through
    // BiquadCascade2 + filters::ProcessCascade; safe when inputVolts == velocityOut.
    void ProcessBlock(const double* inputVolts, double* velocityOut, int samples,
                      double* speakerVoltageOut = nullptr) noexcept
    {
        if (!inputVolts || !velocityOut || samples <= 0)
            return;
        if (!built || !prepared)
        {
            for (int i = 0; i < samples; ++i)
            {
                velocityOut[i] = 0.0;
                if (speakerVoltageOut)
                    speakerVoltageOut[i] = 0.0;
            }
            return;
        }

        constexpr int kChunkSize = 64;
        std::array<double, kChunkSize> eqBuf {};

        if (model != BassModel::SolidPunch)
        {
            // TubeStudio and RockStack couple B+ sag (`PreampSupply()`) back into
            // the preamp stages every sample, so run sample-by-sample for exact parity.
            for (int i = 0; i < samples; ++i)
            {
                double vSpk = 0.0;
                const double vel = Process(inputVolts[i], speakerVoltageOut ? &vSpk : nullptr);
                velocityOut[i] = vel;
                if (speakerVoltageOut)
                    speakerVoltageOut[i] = vSpk;
            }
            return;
        }

        int offset = 0;
        while (offset < samples)
        {
            const int n = math::Min(kChunkSize, samples - offset);
            bool resetMidChunk = false;
            for (int i = 0; i < n; ++i)
                eqBuf[static_cast<std::size_t>(i)] = StepPreEqSolidPunch(inputVolts[offset + i]);
            filters::ProcessCascade(toneCascade.data(), 6u, eqBuf.data(), eqBuf.data(),
                                    static_cast<std::size_t>(n));
            for (int i = 0; i < n; ++i)
            {
                bool ok = true;
                double vTerm = 0.0;
                const double vel = StepPostEqSolidPunch(
                    eqBuf[static_cast<std::size_t>(i)], speakerVoltageOut ? &vTerm : nullptr, ok);
                if (!ok)
                {
                    Reset();
                    velocityOut[offset + i] = 0.0;
                    if (speakerVoltageOut)
                        speakerVoltageOut[offset + i] = 0.0;
                    offset += i + 1;
                    resetMidChunk = true;
                    break;
                }
                velocityOut[offset + i] = vel;
                if (speakerVoltageOut)
                    speakerVoltageOut[offset + i] = vTerm;
            }
            if (!resetMidChunk)
                offset += n;
        }
    }

    const PushPullAmp& ActivePowerAmp() const noexcept
    {
        return model == BassModel::RockStack ? rockPower : studioPower;
    }

    bool IsBuilt() const noexcept { return built; }

private:
    static constexpr double kPreampIdleAmps = 2.4e-3;
    static constexpr double kMaxInputVolts = 200.0;
    using PreampStage = TubeCircuit<6, 5, 2, 2, 2>;

    static void BuildPreampStage(PreampStage& stage, int& inSig, int& inSupply, int& outSig, int& outDraw,
                                 const tubes::TriodeModel& tube, double gridStopperOhms, double cathodeOhms,
                                 double plateOhms) noexcept
    {
        stage = {};
        auto& c = stage.Circuit();
        const auto& p = tube.Parameters();
        // 1 input, 2 grid, 3 plate, 4 cathode, 5 supply, 6 coupled output.
        inSig = c.AddVoltageInput(1);
        inSupply = c.AddVoltageInput(5);
        c.AddResistor(1, 2, gridStopperOhms);
        c.AddResistor(2, 0, 1e6);
        c.AddCapacitor(2, 4, p.cgk);
        c.AddCapacitor(2, 3, p.cgp);
        c.AddCapacitor(3, 4, p.cpk);
        c.AddResistor(5, 3, plateOhms);
        c.AddResistor(4, 0, cathodeOhms);
        c.AddCapacitor(4, 0, 22e-6);
        c.AddCapacitor(3, 6, 47e-9);
        c.AddResistor(6, 0, 470e3);
        stage.AddTriode(tube, 2, 3, 4);
        outSig = c.AddVoltageOutput(6);
        outDraw = c.AddSourceCurrentOutput(inSupply);
    }

    static double AlgebraicClip(double u) noexcept
    {
        const double absU = math::Abs(u);
        const double denom = (absU > 1.0e10) ? absU : math::Sqrt(1.0 + u * u);
        return u / denom;
    }

    void ConfigurePolyAdaa() noexcept
    {
        const waveshapers::PolyAdaaConfig cfg {
            waveshapers::PolyAdaaOrder::Cubic4,
            waveshapers::PolyAdaaQuadrature::Gauss4,
            true,
            false
        };
        preampPolyShaper.Configure(cfg);
        powerPolyShaper.Configure(cfg);
    }

    void ResetSolidPunchState() noexcept
    {
        preampPolyShaper.Reset();
        powerPolyShaper.Reset();
        speakerLoad.Reset();
        subLowPrev1_ = 0.0;
        subLowPrev2_ = 0.0;
        solidPreDryPrev1_ = 0.0;
        solidPreDryPrev2_ = 0.0;
        solidPwrDryPrev1_ = 0.0;
        solidPwrDryPrev2_ = 0.0;
        sagEnv = 0.0;
        compEnv = 0.0;
    }

    double StepPreEqSolidPunch(double inputVolts) noexcept
    {
        const double safeIn = math::IsFinite(inputVolts) ? math::Clamp(inputVolts, -kMaxInputVolts, kMaxInputVolts) : 0.0;
        const double clean = inputHpf.Process(safeIn);
        const double emphasized = preEmphasis.Process(clean);
        const double subLow = subSplitLp.Process(clean);
        // Delay subLow by 2 samples to match preampPolyShaper's exact 2.0-sample Bartlett delay.
        const double subLowDelayed = subLowPrev2_;
        subLowPrev2_ = subLowPrev1_;
        subLowPrev1_ = subLow;

        // RMS optical/VCA pre-leveling preserves crisp pick/finger attack without muddying lows.
        const double sq = clean * clean;
        const double cc = sq > compEnv ? compAttack : compRelease;
        compEnv = math::FlushDenormal(compEnv + cc * (sq - compEnv));
        const double compRms = math::Sqrt(math::Max(compEnv, 0.0));
        const double compGain = 1.0 / (1.0 + 0.45 * math::Max(compRms - 0.35, 0.0));

        // Fused memoryless (x -> asym -> jfet -> * chS2Drive -> power) cascade in 1 PolyADAA shaper,
        // decomposed into exact z^-2 linear passband + nonlinear-residual PolyADAA (2.0-sample delay).
        const double x = emphasized * compGain * driveScale;
        const double preDryDelayed = solidPreDryPrev2_;
        solidPreDryPrev2_ = solidPreDryPrev1_;
        solidPreDryPrev1_ = x;
        const double s2Residual = preampPolyShaper.Process(x, [asymCoeff = chAsym, s2Drive = chS2Drive](double u) noexcept {
            const double asym = u + asymCoeff * u * u / (1.0 + math::Abs(u));
            const double s1 = AlgebraicClip(asym);
            return AlgebraicClip(s1 * s2Drive) - s2Drive * u;
        });
        const double s2 = chS2Drive * preDryDelayed + s2Residual;

        double pre = s2;
        if (chSubShare > 0.0)
        {
            // Linkwitz-Riley 125 Hz cross-blend: LP - HP sums flat at 125 Hz.
            const double drivenLow = subDriveLp.Process(s2);
            const double drivenHigh = subDriveHp.Process(s2);
            pre = ((1.0 - chSubShare) * drivenLow + chSubShare * subLowDelayed * 1.45) - drivenHigh;
        }
        pre *= chLevel;

        const double pwrIn = pre * masterDrive;
        const double absPwrIn = math::Abs(pwrIn);
        const double sagCoeff = absPwrIn > sagEnv ? sagAttack : sagRelease;
        sagEnv = math::FlushDenormal(sagEnv + sagCoeff * (absPwrIn - sagEnv));
        const double sagDrop = 1.0 / (1.0 + chSagCoeffScale * sagEnv);
        const double pwrDrive = pwrIn / (1.0 + 0.12 * sagEnv) * 0.25;
        const double pwrDryDelayed = solidPwrDryPrev2_;
        solidPwrDryPrev2_ = solidPwrDryPrev1_;
        solidPwrDryPrev1_ = pwrDrive;
        const double pwrResidual = powerPolyShaper.Process(pwrDrive, [](double d) noexcept {
            const double asymPwr = d + 0.04 * d * d / (1.0 + math::Abs(d));
            return AlgebraicClip(asymPwr) - d;
        });
        const double vAmp = 14.0 * sagDrop * (pwrDryDelayed + pwrResidual);

        toneStack.Ready();
        const double passiveOut = toneStack.Output(toneOut, &vAmp) * 2.15;
        toneStack.Advance(&vAmp);
        return passiveOut;
    }

    double StepPreEqTube(double inputVolts, double& outPreampAmps) noexcept
    {
        const double safeIn = math::IsFinite(inputVolts) ? math::Clamp(inputVolts, -kMaxInputVolts, kMaxInputVolts) : 0.0;
        const double clean = inputHpf.Process(safeIn);
        const double emphasized = preEmphasis.Process(clean);
        const double subLow = subSplitLp.Process(clean);

        double pre = 0.0;
        double preampAmps = 0.0;
        if (model == BassModel::TubeStudio)
        {
            const double supply = studioPower.PreampSupply();
            studioStage1.SetInput(studio1Supply, supply);
            studioStage1.SetInput(studio1In, emphasized * tubeStage1Drive * 1.15);
            studioStage1.Process();
            const double v1 = studioStage1.Output(studio1Out);

            studioStage2.SetInput(studio2Supply, supply);
            studioStage2.SetInput(studio2In, v1 * tubeStage2Drive);
            studioStage2.Process();
            pre = studioStage2.Output(studio2Out) * tubeLevel * 1.25;
            preampAmps = studioStage1.Output(studio1Draw) + studioStage2.Output(studio2Draw);
        }
        else
        {
            const double supply = rockPower.PreampSupply();
            rockStage1.SetInput(rock1Supply, supply);
            rockStage1.SetInput(rock1In, emphasized * tubeStage1Drive * 1.30);
            rockStage1.Process();
            const double v1 = rockStage1.Output(rock1Out);

            rockStage2.SetInput(rock2Supply, supply);
            rockStage2.SetInput(rock2In, v1 * tubeStage2Drive * 2.25);
            rockStage2.Process();
            pre = rockStage2.Output(rock2Out) * tubeLevel * 1.36;
            preampAmps = rockStage1.Output(rock1Draw) + rockStage2.Output(rock2Draw);
        }

        if (chSubShare > 0.0)
        {
            // Linkwitz-Riley 125 Hz cross-blend: LP - HP preserves sub weight without 125 Hz comb dip.
            const double drivenLow = subDriveLp.Process(pre);
            const double drivenHigh = subDriveHp.Process(pre);
            pre = ((1.0 - chSubShare) * drivenLow + chSubShare * subLow * 1.25) - drivenHigh;
        }

        outPreampAmps = math::IsFinite(preampAmps) ? math::Clamp(preampAmps, -2.0, 2.0) : 0.0;
        toneStack.Ready();
        const double passiveOut = toneStack.Output(toneOut, &pre) * 2.15;
        toneStack.Advance(&pre);
        return passiveOut;
    }

    double ApplyActiveToneCascade(double passiveOut) noexcept
    {
        double eq = toneCascade[0].Process(passiveOut);
        eq = toneCascade[1].Process(eq);
        return toneCascade[2].Process(eq);
    }

    double StepPostEqSolidPunch(double eq, double* speakerVoltage, bool& ok) noexcept
    {
        speakerLoad.Ready();
        const double vMotional = speakerLoad.Output(loadParts.motional, &eq);
        // Read the same loaded speaker terminals as the tube heads.
        // The source voltage precedes the 0.25 ohm damping resistor.
        const double vTerm = speakerVoltage ? speakerLoad.Output(terminalOutput, &eq) : 0.0;
        const double vel = vMotional * loadVelocityPerVolt;
        if (!math::IsFinite(vel) || !math::IsFinite(vTerm))
        {
            ok = false;
            return 0.0;
        }
        ok = true;
        if (speakerVoltage)
            *speakerVoltage = vTerm;
        speakerLoad.Advance(&eq);
        return vel;
    }

    double StepPostEqTube(double eq, double safeAmps, double* speakerVoltage, bool& ok) noexcept
    {
        PushPullAmp* powerPtr = (model == BassModel::RockStack) ? &rockPower : &studioPower;
        const double vSpk = powerPtr->Process(eq * tubeMasterDrive, safeAmps);
        const double vel = powerPtr->ConeVelocity();
        if (!math::IsFinite(vSpk) || !math::IsFinite(vel))
        {
            ok = false;
            return 0.0;
        }
        ok = true;
        if (speakerVoltage)
            *speakerVoltage = vSpk;
        return vel;
    }

    void UpdateSourceResistance() noexcept
    {
        speakerLoad.SetResistance(loadSourceResistance, 0.25);
    }

    void UpdateSpeakerLoad() noexcept
    {
        UpdateSourceResistance();
        speakerLoad.Update();
    }

    void UpdateChannelParams() noexcept
    {
        if (channel == BassChannel::Clean)
        {
            chDriveBase = 1.0;
            chDriveSpan = 2.8;
            chSubShare = 0.0;
            chAsym = 0.13;
            chS2Drive = 0.9;
            chLevel = 1.55;

            tubeDriveBase = 0.22;
            tubeDriveSpan = 0.78;
            tubeStage2Drive = 0.032;
            tubeLevel = 0.0160;
        }
        else if (channel == BassChannel::Overdrive)
        {
            chDriveBase = 1.55;
            chDriveSpan = 13.0;
            chSubShare = 0.25;
            chAsym = 0.20;
            chS2Drive = 1.4;
            chLevel = 0.96;

            tubeDriveBase = 0.61;
            tubeDriveSpan = 4.3;
            tubeStage2Drive = 0.055;
            tubeLevel = 0.0032;
        }
        else
        {
            chDriveBase = 2.3;
            chDriveSpan = 33.0;
            chSubShare = 0.22;
            chAsym = 0.28;
            chS2Drive = 2.1;
            chLevel = 0.88;

            tubeDriveBase = 1.5;
            tubeDriveSpan = 9.9;
            tubeStage2Drive = 0.085;
            tubeLevel = 0.0030;
        }
        chSagCoeffScale = 0.05;
        UpdateGainAndMaster();
    }

    void UpdateGainAndMaster() noexcept
    {
        // A little travel at the bottom of both drive channels, then
        // increasingly large voltage steps as the stages compress. The
        // solid-state shaper saturates early, especially on Distortion.
        const double g = controls.gain;
        double taper = g * g;
        if (channel == BassChannel::Overdrive)
            taper = g * (0.18 + 0.82 * g);
        else if (channel == BassChannel::Distortion)
            taper = g * (0.28 + 0.72 * g * g);
        driveScale = chDriveBase + chDriveSpan * taper;
        masterDrive = (0.35 + 2.6 * controls.master * controls.master) * ampOutGain;

        tubeStage1Drive = tubeDriveBase + tubeDriveSpan * taper;
        const double tubeScale = model == BassModel::RockStack ? 2.15 : 3.25;
        tubeMasterDrive = (0.35 + 2.6 * controls.master * controls.master) * ampOutGain * tubeScale;
    }

    void UpdateTopologyFilters() noexcept
    {
        inputHpf.SetCoefficients(filters::Design(filters::Shape::HighPass, 18.0, 0.707, 0.0, rate));
        toneCascade[2].Set(1, filters::Design(filters::Shape::HighPass, 10.0, 0.707, 0.0, rate));
        subSplitLp.SetCoefficients(filters::Design(filters::Shape::LowPass, 125.0, 0.5, 0.0, rate));
        subDriveLp.SetCoefficients(filters::Design(filters::Shape::LowPass, 125.0, 0.5, 0.0, rate));
        subDriveHp.SetCoefficients(filters::Design(filters::Shape::HighPass, 125.0, 0.5, 0.0, rate));

        if (model == BassModel::TubeStudio)
        {
            preEmphasis.SetCoefficients(filters::Design(filters::Shape::Peak, 125.0, 0.65, 2.0, rate));
            ampOutGain = 1.0;
        }
        else if (model == BassModel::RockStack)
        {
            preEmphasis.SetCoefficients(filters::Design(filters::Shape::Peak, 420.0, 0.75, 1.8, rate));
            ampOutGain = 1.06;
        }
        else
        {
            preEmphasis.SetCoefficients(filters::Design(filters::Shape::Peak, 115.0, 0.70, 1.8, rate));
            ampOutGain = 0.96;
        }
        UpdateChannelParams();
    }

    void InvalidateToneCache() noexcept
    {
        lastToneBass = -1.0;
        lastToneMid = -1.0;
        lastToneTreble = -1.0;
        lastToneContour = -1.0;
    }

    void UpdateToneFilters() noexcept
    {
        const bool bassChanged = controls.bass != lastToneBass;
        const bool midChanged = controls.middle != lastToneMid;
        const bool trebleChanged = controls.treble != lastToneTreble;
        const bool contourChanged = controls.contour != lastToneContour;
        const bool modelChanged = model != lastToneModel;

        // Update passive James circuit pots at control rate (preserves reactive state).
        if (bassChanged || trebleChanged)
        {
            if (bassChanged)
                toneStack.SetPot(toneBassPot, controls.bass);
            if (trebleChanged)
                toneStack.SetPot(toneTreblePot, controls.treble);
            toneStack.Update();
        }

        // Trim/focus active mid and contour using Set (never wipes z1/z2!).
        if (bassChanged || modelChanged)
        {
            const double bDb = (controls.bass - 0.5) * 4.0;
            if (model == BassModel::TubeStudio)
                toneCascade[0].Set(0, filters::Design(filters::Shape::Peak, 65.0, 0.55, bDb, rate));
            else if (model == BassModel::RockStack)
                toneCascade[0].Set(0, filters::Design(filters::Shape::Peak, 75.0, 0.60, bDb, rate));
            else
                toneCascade[0].Set(0, filters::Design(filters::Shape::Peak, 75.0, 0.65, bDb, rate));
        }
        if (midChanged || modelChanged)
        {
            const double mDb = (controls.middle - 0.5) * 14.0;
            if (model == BassModel::TubeStudio)
                toneCascade[0].Set(1, filters::Design(filters::Shape::Peak, 340.0, 0.75, mDb, rate));
            else if (model == BassModel::RockStack)
                toneCascade[0].Set(1, filters::Design(filters::Shape::Peak, 420.0, 0.85, mDb + 0.8, rate));
            else
                toneCascade[0].Set(1, filters::Design(filters::Shape::Peak, 400.0, 0.85, mDb, rate));
        }
        if (trebleChanged || modelChanged)
        {
            const double tDb = (controls.treble - 0.5) * 5.0;
            if (model == BassModel::TubeStudio)
                toneCascade[1].Set(0, filters::Design(filters::Shape::HighShelf, 1200.0, 0.65, tDb, rate));
            else if (model == BassModel::RockStack)
                toneCascade[1].Set(0, filters::Design(filters::Shape::HighShelf, 1600.0, 0.70, tDb, rate));
            else
                toneCascade[1].Set(0, filters::Design(filters::Shape::HighShelf, 1800.0, 0.70, tDb, rate));
        }
        if (contourChanged)
        {
            const double c = controls.contour - 0.5;
            toneCascade[1].Set(1, filters::Design(filters::Shape::Peak, 420.0, 0.70, -7.5 * c, rate));
            toneCascade[2].Set(0, filters::Design(filters::Shape::HighShelf, 2400.0, 0.70, 4.0 * c, rate));
        }

        lastToneBass = controls.bass;
        lastToneMid = controls.middle;
        lastToneTreble = controls.treble;
        lastToneContour = controls.contour;
        lastToneModel = model;
    }

    double rate = 96000.0;
    bool built = false;
    bool prepared = false;
    BassModel model = BassModel::TubeStudio;
    BassChannel channel = BassChannel::Clean;
    Controls controls {};
    double lastToneBass = -1.0, lastToneMid = -1.0, lastToneTreble = -1.0, lastToneContour = -1.0;
    BassModel lastToneModel = BassModel::TubeStudio;

    double ampOutGain = 1.0;
    double chDriveBase = 1.0, chDriveSpan = 2.8, chAsym = 0.08, chS2Drive = 0.9, chSubShare = 0.0, chLevel = 1.0;
    double chSagCoeffScale = 0.05;
    double driveScale = 1.0, masterDrive = 1.0;
    double tubeDriveBase = 0.22, tubeDriveSpan = 0.78, tubeStage2Drive = 0.032, tubeLevel = 0.085;
    double tubeStage1Drive = 0.415, tubeMasterDrive = 0.68;
    double sagEnv = 0.0, sagAttack = 0.0, sagRelease = 0.0;
    double compEnv = 0.0, compAttack = 0.0, compRelease = 0.0;

    filters::Biquad inputHpf {}, subSplitLp {}, subDriveLp {}, subDriveHp {}, preEmphasis {};
    std::array<filters::BiquadCascade2, 3> toneCascade {};
    waveshapers::PolyAdaaShaper preampPolyShaper {}, powerPolyShaper {};
    double subLowPrev1_ = 0.0;
    double subLowPrev2_ = 0.0;
    double solidPreDryPrev1_ = 0.0;
    double solidPreDryPrev2_ = 0.0;
    double solidPwrDryPrev1_ = 0.0;
    double solidPwrDryPrev2_ = 0.0;

    PreampStage studioStage1 {}, studioStage2 {};
    PreampStage rockStage1 {}, rockStage2 {};
    PreampStage::IdleState studio1Idle {}, studio2Idle {};
    PreampStage::IdleState rock1Idle {}, rock2Idle {};
    bool hasIdle = false;
    int studio1In = 0, studio1Supply = 0, studio1Out = 0, studio1Draw = 0;
    int studio2In = 0, studio2Supply = 0, studio2Out = 0, studio2Draw = 0;
    int rock1In = 0, rock1Supply = 0, rock1Out = 0, rock1Draw = 0;
    int rock2In = 0, rock2Supply = 0, rock2Out = 0, rock2Draw = 0;
    PushPullAmp studioPower {}, rockPower {};

    circuits::LinearCircuit<7, 4, 1, 1> toneStack {};
    int toneIn = 0, toneBassPot = 0, toneTreblePot = 0, toneOut = 0;

    circuits::LinearCircuit<5, 5, 1, 2> speakerLoad {};
    int loadSourceResistance = 0, terminalOutput = 0;
    speakers::LoudspeakerParts loadParts {};
    double loadVelocityPerVolt = 0.05;
};

} // namespace protocodus::dsp::amps
