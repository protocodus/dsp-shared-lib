#pragma once

// A guitar amp on the floor of a living room, its speakers heard by two
// microphones, one for each side of a stereo pair.
//
// Two halves at two rates, for a caller that runs the amp oversampled and
// takes the cone's motion down between them:
//
//   amp      the preamp and the power amp as their circuits, from the
//            guitar's volts to the speaker's cone (ProcessAmp): the
//            preamp's clipping, the power amp's feedback taming its own and
//            the speaker's load darkening it. Both clip, and both fold what
//            they make above half the rate: a 1234.5 Hz sine through the
//            drive channel with Master at 0.8 leaves its inharmonic
//            components 29 dB under the whole at 96 kHz, 12 dB with the
//            amp at 48.
//   room     the cones that motion drives, and their sound reaching each
//            microphone (Process): the cone it is aimed at, the cabinet's
//            other cones beside it,
//            the open back's rear wave, the first reflection of each off
//            the room's six surfaces (Reverbs/StudioRoom.h's image
//            sources), and the later field the room builds, each microphone
//            taking one of its two uncorrelated outputs, as coherent as two
//            microphones that far apart are.
//
// The room. Reverbs::kLivingRoom, with the cabinet's back a metre from the
// wall behind it, 2.1 m from one side wall and 2.9 from the other, standing
// on the floor (estimate: where a player pulls an amp out from the wall for
// a recording, off the middle so the side walls' reflections differ).
//
// The microphones. Each stands level with the cone it is aimed at, out
// from its centre by Position (the left one to the left, the right one to
// the right) and back from the grille by Distance, turned by Angle towards
// the cone's centre line. The grille sits 3 cm in front of the dust cap
// (estimate: a 12-inch cone's depth behind a baffle's cloth). The engineer
// sets each microphone's gain so its direct sound stays at the level it has
// a metre from the cone on its axis, so moving it changes its tone and its
// share of the room, not its loudness (ours). With one microphone off, the
// other feeds both sides; with both off, nothing does.
//
// The room's share. SetRoom scales what the room adds at both microphones,
// the cones' reflections off its six surfaces and its later field, from
// none (the cabinet alone, as in an anechoic room) to the living room as it
// is (ours: the owner's Room control, 2026-12-01). The cabinet's own paths,
// its other cones and an open back's rear wave, stay as they are.

#include "ProtocodusDSP/Amps/BassAmp.h"
#include "ProtocodusDSP/Amps/BritishPreamp.h"
#include "ProtocodusDSP/Amps/CaliforniaPreamp.h"
#include "ProtocodusDSP/Amps/HotRodPreamp.h"
#include "ProtocodusDSP/Amps/PowerAmp.h"
#include "ProtocodusDSP/Control/Smoother.h"
#include "ProtocodusDSP/Filters/Biquad.h"
#include "ProtocodusDSP/Filters/OnePole.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Microphones/Microphone.h"
#include "ProtocodusDSP/Reverbs/StudioRoom.h"
#include "ProtocodusDSP/Speakers/Loudspeaker.h"
#include "ProtocodusDSP/Speakers/Radiation.h"
#include "ProtocodusDSP/Tubes/Pentode.h"
#include "ProtocodusDSP/Tubes/Triode.h"

#include <memory>
#include <type_traits>

namespace protocodus::dsp::rigs {

enum class Amp
{
    HotRod,
    BassTubeStudio,
    BassRockStack,
    BassSolidPunch,
    BritishCrunch,
    CaliforniaLead,
};

enum class Cabinet
{
    OpenCombo,  // 1x12 open back, A-Type
    Classic412, // closed 4x12, G12T-75s
    Modern412,  // closed 4x12, Vintage 30s
    Bass115,    // 1x15 warm studio bass cab
    Bass810,    // 8x10 sealed classic rock bass cab
    Bass410,    // 4x10 modern studio bass cab
};

struct AmpControls
{
    int channel = 0; // clean, overdrive, distortion
    double gain = 0.5, bass = 0.5, middle = 0.5, treble = 0.5, presence = 0.5, master = 0.5;
    double contour = 0.5;
};

// The microphones in the order their selector lists them.
constexpr int kMicrophoneTypes = 10;
constexpr const microphones::MicrophoneParameters* kMicrophoneList[kMicrophoneTypes] = {
    &microphones::kDpa4006A,
    &microphones::kSchoepsMk4,
    &microphones::kSchoepsMk2S,
    &microphones::kNeumannM150,
    &microphones::kTelefunkenElaM251E,
    &microphones::kShureSm57,
    &microphones::kRoyerR121,
    &microphones::kNeumannU87Ai,
    &microphones::kLargeBassDynamic,
    &microphones::kHighSplFetCondenser,
};

struct MicPlacement
{
    bool on = true;
    int type = 5;             // in kMicrophoneList
    double position = 0.0;    // m from the cone's centre, 0 to 0.15
    double distance = 0.03;   // m from the grille, 0.01 to 1
    double angle = 0.0;       // radians towards the cone's centre line, 0 to pi / 2
    double volume = 1.0;      // linear gain, 0 to 2 (1.0 = 0 dB unity)
    double pan = 0.0;         // stereo pan, -1 (hard L) to 0 (centre) to +1 (hard R)
    bool phaseInvert = false; // true inverts polarity (-1x)
};

struct AmpRigOptions
{
    amps::PowerAmpMode guitarPowerAmpMode = amps::PowerAmpMode::FullCircuit;
    bool powerAmpAtRoomRate = false;
    bool adaptiveLeadOnlyPreamp = false;
    bool buildBassAmps = true;
};

class AmpRig
{
public:
    AmpRig() = default;
    AmpRig(const AmpRig&) = delete;
    AmpRig& operator=(const AmpRig&) = delete;

    // Builds and settles everything: not real time, and the rig is large,
    // so it lives on the heap. `ampRate` is the rate ProcessAmp / ProcessPreamp
    // runs at, `roomRate` Process's (and ProcessPowerAmp's when powerAmpAtRoomRate is set).
    void Prepare(double ampRate, double roomRate, const AmpRigOptions& options = {})
    {
        const bool sameRoomRate = built && roomRateHz == roomRate;
        heads = &primary;
        if (!built)
        {
            inverterTube.Prepare(tubes::k12AX7);
            preampTube.Prepare(tubes::k12AX7EHX);
            powerTubes.Prepare(tubes::k6L6GC);
            powerTubesQuad.Prepare(tubes::InParallel(tubes::k6L6GC, 2));
            powerTubesEL34.Prepare(tubes::kEL34);

            primary.hotRodPreamp.Build(preampTube);
            primary.hotRodPower.Build(inverterTube, powerTubes, amps::HotRodDeluxe(), &Driver(ampCabinet), Box(ampCabinet));
            primary.britishPreamp.Build(preampTube);
            primary.britishPower.Build(inverterTube, powerTubesEL34, amps::British50(), &Driver(ampCabinet), Box(ampCabinet));
            primary.californiaPreamp.Build(preampTube);
            primary.californiaPower.Build(inverterTube, powerTubesQuad, amps::California100(), &Driver(ampCabinet), Box(ampCabinet));
            primary.load = ampCabinet;

            directLoad = {};
            directLoad.AddVoltageInput(1, 0);
            directLoad.AddResistor(1, 2, 0.25);
            const auto directSpec = speakers::Load(Driver(ampCabinet), Box(ampCabinet));
            directVelocityPerVolt = directSpec.velocityPerVolt;
            directParts = speakers::AddLoudspeaker(directLoad, 2, 0, 3, 4, directSpec, 5);
            built = true;
        }
        if (options.buildBassAmps && !bassTablesBuilt)
        {
            studioPreampTube.Prepare(tubes::k6SL7);
            rockDriverTube.Prepare(tubes::k12AU7);
            powerTubes6550.Prepare(tubes::InParallel(tubes::k6550, 3));
            bassTablesBuilt = true;
        }
        if (options.buildBassAmps && !heads->bassAmp)
        {
            heads->bassAmp = std::make_unique<amps::BassAmplifier>();
            heads->bassAmp->Build(preampTube, inverterTube, powerTubes, powerTubes6550, Driver(ampCabinet), Box(ampCabinet),
                                  &studioPreampTube, &rockDriverTube);
        }
        if (!options.buildBassAmps)
            heads->bassAmp.reset();
        if (heads->load != ampCabinet)
            SetHeadLoad();

        PrepareHeads(ampRate, roomRate, options);
        directLoad.Prepare(roomRate);
        directLoad.Update();
        sendLoad = directLoad;
        roomRateHz = roomRate;
        ApplyControls();
        SnapMaster();
        roomFadeStep = 1.0 / (kFadeSeconds * roomRate);
        fade = 1.0;
        switching = false;
        hold = 0;

        // Keep the fixed room calibration across prepares at the same host rate.
        if (!sameRoomRate)
            field.Prepare(reverbs::kLivingRoom, roomRate);
        for (int side = 0; side < 2; ++side)
        {
            micPath[side].next = side;
            micPath[side].Prepare(roomRate, kFadeSeconds);
            microphones[side].Prepare(*kMicrophoneList[placements[side].type], roomRate);
        }
        fieldPath.next = 0;
        fieldPath.Prepare(roomRateHz, kFadeSeconds);
        PrepareRoom();
        ClearRoom();
        micStep = 1.0 / (kFadeSeconds * roomRate);
        SnapMicrophones();
        roomGain = room;
    }

    // Clears room, microphones, cone history, and amp state without
    // reallocating or upsetting the settled tube operating point.
    void Reset() noexcept
    {
        SnapState(nextAmp, controls, nextCabinet);
        ResetAmp();
        ClearRoom();
        // A reset has no live tail to fade. In particular a capture-room
        // stage sets this built-in room to zero after preparing the rig.
        roomGain = room;
        SnapMicrophones();
    }

    void ResetAmp() noexcept
    {
        heads->hotRodPreamp.Reset();
        heads->hotRodPower.Reset();
        heads->britishPreamp.Reset();
        heads->britishPower.Reset();
        heads->californiaPreamp.Reset();
        heads->californiaPower.Reset();
        if (heads->bassAmp)
            heads->bassAmp->Reset();
        tightState = 0.0;
        recovery = {};
    }

    void ClearRoom() noexcept
    {
        directLoad.Reset();
        sendLoad.Reset();
        sendTail = 0;
        cone.Clear();
        baffle.Clear();
        boxBody.Clear();
        hasHistory = false;
        ClearField();
        Wake(0);
        Wake(1);
    }

    // Control rate. A change of amp or channel fades the speakers out and
    // back in over it, as a change of cabinet does.
    void SetAmp(Amp a, const AmpControls& rawControls) noexcept
    {
        const AmpControls c = SanitizeControls(rawControls, controls);
        if (!built)
        {
            amp = nextAmp = a;
            activeChannel = c.channel;
            controls = c;
            return;
        }
        const bool switched = switching ? (a != nextAmp || c.channel != controls.channel)
                                        : (a != amp || c.channel != activeChannel);
        const bool changedMaster = c.master != controls.master;
        controls = c;
        if (changedMaster)
            RampMaster();
        nextAmp = a;
        if (switched)
            switching = true;
        else if (!switching)
            ApplyControls();
    }

    void SetCabinet(Cabinet c) noexcept
    {
        if (!built)
        {
            ampCabinet = nextCabinet = roomCabinet = c;
            return;
        }
        if (c == nextCabinet)
            return;
        nextCabinet = c;
        switching = true;
    }

    // Immediate configuration when the rig is muted/bypassed (zero fade/hold).
    void SnapState(Amp a, const AmpControls& rawControls, Cabinet cab) noexcept
    {
        const AmpControls c = SanitizeControls(rawControls, controls);
        if (!built)
        {
            amp = nextAmp = a;
            controls = c;
            activeChannel = c.channel;
            ampCabinet = nextCabinet = roomCabinet = cab;
            return;
        }
        const bool cabChanged = cab != ampCabinet || cab != roomCabinet;
        const bool ampChanged = a != amp;
        amp = nextAmp = a;
        controls = c;
        activeChannel = c.channel;
        tightState = 0.0;
        recovery = {};
        ampCabinet = nextCabinet = cab;
        if (cabChanged)
        {
            roomCabinet = cab;
            SetHeadLoad();
            SetDirectLoad(ampCabinet);
            PrepareRoom();
        }
        if (heads->bassAmp && ampChanged && amp != Amp::HotRod && amp != Amp::BritishCrunch && amp != Amp::CaliforniaLead)
            heads->bassAmp->Reset();
        ApplyControls();
        SnapMaster();
        switching = false;
        fade = 1.0;
        hold = 0;
    }

    Amp ActiveAmp() const noexcept { return amp; }
    Cabinet ActiveCabinet() const noexcept { return ampCabinet; }
    const AmpRigOptions& Options() const noexcept { return heads->options; }
    amps::PowerAmpMode GuitarPowerAmpMode() const noexcept { return heads->hotRodPower.Mode(); }
    static constexpr int AmpLatencySamples(Amp a) noexcept { return a == Amp::BassSolidPunch ? 8 : 0; }
    int LatencySamples() const noexcept
    {
        return (amp == Amp::BassSolidPunch && heads->bassAmp) ? heads->bassAmp->LatencySamples() : 0;
    }

    // Legacy sign-only routing, excluding volume.
    void MicRoutingGains(int side, double& outL, double& outR) const noexcept
    {
        if (side < 0 || side > 1)
        {
            outL = 0.0;
            outR = 0.0;
            return;
        }
        const double sign = micLevel[side] < 0.0 ? -1.0 : 1.0;
        const double g = micGain[side] * sign;
        outL = panL[side] * g;
        outR = panR[side] * g;
    }

    // A room return passes through the same fader as the direct pressure.
    // During a polarity flip the signed level glides through zero.
    struct MicMix
    {
        double left, right, fade;
    };

    MicMix MicOutputGains(int side) const noexcept
    {
        if (side < 0 || side > 1)
            return {0.0, 0.0, 0.0};
        const double level = micGain[side] * micLevel[side];
        return {panL[side] * level, panR[side] * level, micGain[side]};
    }

    // A guitar amp's clean Master, as a gain after the cabinet (1 on every
    // other channel and amp); its last 2% gates it to silence.
    double OutputScale() const noexcept { return outputScale.value; }
    // The same without that gate: AmpStage divides a dry blend's speaker
    // velocity by it, so the scale after the cabinet brings the dry guitar
    // back at its own level, gated with the amp. Divided by the gated scale
    // (0.28.0), it was 0/0 at Master 0 and grew without bound near it, and
    // the speaker's back-EMF carried that into the amp.
    double DryBlendScale() const noexcept { return dryScale.value; }

    // Per-cabinet calibration multiplier: bass cabinets to nominal DI
    // (-11 VU), guitar cabinets to the open combo. With the closed-box
    // response the California head has more power in the Modern recess.
    // The correction follows the head and cabinet, independent of patch,
    // microphone and gain. Raw speaker voltages are unchanged.
    static constexpr double NominalCabinetScale(Amp a, Cabinet c) noexcept
    {
        if (a == Amp::HotRod || a == Amp::BritishCrunch || a == Amp::CaliforniaLead)
        {
            switch (c)
            {
                case Cabinet::Classic412: return 1.78;
                case Cabinet::Modern412: return a == Amp::CaliforniaLead ? 2.29 : 1.81;
                default: return 1.0;
            }
        }
        switch (c)
        {
            case Cabinet::Bass115: return 3.15;
            case Cabinet::Bass810: return 10.8;
            case Cabinet::Bass410: return 9.0;
            default: return 3.15;
        }
    }

    // Control rate: the room's share, 0 to 1, reached over kFadeSeconds.
    void SetRoom(double share) noexcept
    {
        if (math::IsFinite(share))
            room = math::Clamp(share, 0.0, 1.0);
    }

    // Snaps the microphone paths and mixer smoothing to their targets.
    void SnapMicrophones() noexcept
    {
        if (!fieldPath.Settled())
        {
            fieldPath.next = fieldPath.To();
            fieldPath.Settle();
            AimField(fieldPath.To());
        }
        for (int side = 0; side < 2; ++side)
        {
            const MicPlacement& p = placements[side];
            if (!micPath[side].Settled())
                Wake(side);
            micGain[side] = p.on ? 1.0 : 0.0;
            micLevel[side] = p.volume * (p.phaseInvert ? -1.0 : 1.0);
            micPan[side] = p.pan;
            PanGains(micPan[side], panL[side], panR[side]);
        }
    }

    // Control rate; side 0 is the left microphone.
    void SetMicrophone(int side, const MicPlacement& p) noexcept
    {
        if (side < 0 || side > 1)
            return;
        MicPlacement clean = p;
        clean.type = math::Clamp(clean.type, 0, kMicrophoneTypes - 1);
        clean.position = math::IsFinite(clean.position) ? math::Clamp(clean.position, 0.0, 0.15) : 0.0;
        clean.distance = math::IsFinite(clean.distance) ? math::Clamp(clean.distance, 0.01, 1.0) : 0.03;
        clean.angle = math::IsFinite(clean.angle) ? math::Clamp(clean.angle, 0.0, math::kHalfPi) : 0.0;
        clean.volume = math::IsFinite(clean.volume) ? math::Clamp(clean.volume, 0.0, 2.0) : 1.0;
        clean.pan = math::IsFinite(clean.pan) ? math::Clamp(clean.pan, -1.0, 1.0) : 0.0;

        const MicPlacement& prev = placements[side];
        const bool retype = clean.type != prev.type;
        const bool moved = clean.position != prev.position || clean.distance != prev.distance;
        const bool reaim = retype || moved || clean.angle != prev.angle;
        placements[side] = clean;
        if (reaim && built)
        {
            auto& path = micPath[side];
            if (hasHistory && micGain[side] > 0.0)
            {
                // Slots 0/2 belong to the left mic, 1/3 to the right.
                // Coalesce automation while the preceding move finishes.
                path.next = path.To() ^ 2;
                path.Request();
            }
            else
            {
                path.Settle();
                PrepareCapture(path.To());
            }
            if (moved && roomGain > 0.0 && hasHistory)
            {
                // Both mics share this field even when one is muted.
                fieldPath.next = 1 - fieldPath.To();
                fieldPath.Request();
            }
            else if (moved && !hasHistory)
                AimField(fieldPath.To());
        }
    }

    // One sample at the preamp's rate: the instrument's volts at the amp's input.
    // Returns the drive volts into the power amp's inverter, and optionally the
    // preamp supply current draw (amps). For bass amps, passes `input` through.
    double ProcessPreamp(double input, double* supplyCurrent = nullptr) noexcept
    {
        const double safeIn = math::IsFinite(input) ? math::Clamp(input, -kMaxInputVolts, kMaxInputVolts) : 0.0;
        double drive = safeIn;
        double current = 0.0;
        const int ch = activeChannel;
        const double gainGate = controls.gain < 0.02 ? math::Max(0.0, controls.gain * 50.0) : 1.0;
        const double signal = ch == 2 && IsGuitar() ? RecoverDrive(safeIn) : safeIn;
        const double gatedInput = gainGate * signal * driveTrim;
        const double cleanBreakupU = math::Max(0.0, (controls.gain - 0.72) / 0.28);
        const double cleanBreakupDrive = 1.0 + 5.2 * cleanBreakupU * cleanBreakupU;
        if (amp == Amp::HotRod)
        {
            heads->hotRodPreamp.SetSupply(heads->hotRodPower.PreampSupply());
            const double preIn = (ch == 0) ? (0.165 * gatedInput)
                               : (ch == 1) ? (0.18 * gatedInput)
                                           : (2.00 * filters::OnePole::StepHigh(gatedInput, heads->highPass[0], tightState));
            drive = heads->hotRodPreamp.Process(preIn);
            if (ch == 0)
                drive *= 0.25 * cleanBreakupDrive;
            current = heads->hotRodPreamp.SupplyCurrent();
        }
        else if (amp == Amp::BritishCrunch)
        {
            heads->britishPreamp.SetSupply(heads->britishPower.PreampSupply());
            const double preIn = (ch == 0) ? (0.14 * gatedInput)
                               : (ch == 1) ? (0.90 * gatedInput)
                                           : (1.45 * filters::OnePole::StepHigh(gatedInput, heads->highPass[1], tightState));
            drive = heads->britishPreamp.Process(preIn);
            if (ch == 0)
                drive *= 0.78 * cleanBreakupDrive;
            current = heads->britishPreamp.SupplyCurrent();
        }
        else if (amp == Amp::CaliforniaLead)
        {
            heads->californiaPreamp.SetSupply(heads->californiaPower.PreampSupply());
            const double preIn = (ch == 0) ? (0.11 * gatedInput)
                               : (ch == 1) ? (0.95 * gatedInput)
                                           : (1.35 * filters::OnePole::StepHigh(gatedInput, heads->highPass[2], tightState));
            drive = heads->californiaPreamp.Process(preIn);
            if (ch == 0)
                drive *= 1.10 * cleanBreakupDrive;
            current = heads->californiaPreamp.SupplyCurrent();
        }
        if (!math::IsFinite(drive) || !math::IsFinite(current))
        {
            ResetAmp();
            if (supplyCurrent)
                *supplyCurrent = 0.0;
            return 0.0;
        }
        if (supplyCurrent)
            *supplyCurrent = current;
        return drive;
    }

    // One sample of the power stage (called at `roomRate` when powerAmpAtRoomRate
    // is set, or `ampRate` otherwise): `drive` volts into the inverter and
    // `preampAmps` draw from node X. Returns cone velocity, m/s.
    double ProcessPowerAmp(double drive, double preampAmps, double* speakerVoltage = nullptr) noexcept
    {
        const double safeDrive = math::IsFinite(drive) ? math::Clamp(drive, -kMaxDriveVolts, kMaxDriveVolts) : 0.0;
        const double safeAmps = math::IsFinite(preampAmps) ? math::Clamp(preampAmps, -kMaxPreampAmps, kMaxPreampAmps) : 0.0;
        double velocity = 0.0;
        double vSpk = 0.0;
        double cleanVelMakeup = 1.0;
        if (amp == Amp::HotRod)
        {
            vSpk = heads->hotRodPower.Process(safeDrive, safeAmps);
            velocity = heads->hotRodPower.ConeVelocity();
            if (activeChannel == 0)
                cleanVelMakeup = 2.0;
        }
        else if (amp == Amp::BritishCrunch)
        {
            vSpk = heads->britishPower.Process(safeDrive, safeAmps);
            velocity = heads->britishPower.ConeVelocity();
            if (activeChannel == 0)
                cleanVelMakeup = 2.2;
        }
        else if (amp == Amp::CaliforniaLead)
        {
            vSpk = heads->californiaPower.Process(safeDrive, safeAmps);
            velocity = heads->californiaPower.ConeVelocity();
            if (activeChannel == 0)
                cleanVelMakeup = 2.2;
        }
        else if (heads->bassAmp)
        {
            velocity = heads->bassAmp->Process(safeDrive, &vSpk);
        }
        Fade(heads->options.powerAmpAtRoomRate);
        const double scale = SpeakerFade() * cleanVelMakeup;
        const double outVel = scale * velocity;
        const double outSpk = scale * vSpk;
        if (!math::IsFinite(outVel) || !math::IsFinite(outSpk))
        {
            ResetAmp();
            if (speakerVoltage)
                *speakerVoltage = 0.0;
            return 0.0;
        }
        if (speakerVoltage)
            *speakerVoltage = outSpk;
        return outVel;
    }

    // One sample at the amp's rate: the instrument's volts at the amp's input.
    // Returns the cone's velocity, m/s, and optionally the speaker's voltage.
    double ProcessAmp(double input, double* speakerVoltage = nullptr) noexcept
    {
        const double safeIn = math::IsFinite(input) ? math::Clamp(input, -kMaxInputVolts, kMaxInputVolts) : 0.0;
        double preampAmps = 0.0;
        const double drive = ProcessPreamp(safeIn, &preampAmps);
        return ProcessPowerAmp(drive, preampAmps, speakerVoltage);
    }

    // One sample at the room's rate when the amp is bypassed and the cabinet is
    // driven directly from an ideal low-impedance voltage source: returns cone velocity (m/s).
    double ProcessDirectCabinet(double inputVolts, bool advanceFade = true) noexcept
    {
        const double safeVolts = math::IsFinite(inputVolts) ? math::Clamp(inputVolts, -kMaxDriveVolts, kMaxDriveVolts) : 0.0;
        directLoad.Ready();
        const double vMotional = directLoad.Output(directParts.motional, &safeVolts);
        if (!math::IsFinite(vMotional))
        {
            directLoad.Reset();
            if (advanceFade)
                Fade(true);
            return 0.0;
        }
        directLoad.Advance(&safeVolts);
        if (advanceFade)
            Fade(true);
        return SpeakerFade() * vMotional * directVelocityPerVolt;
    }

    // A second linear drive into the same cabinet. Its cone history must
    // stay separate from the bypass feed during amp switching.
    double ProcessCabinetSend(double inputVolts) noexcept
    {
        const double safeVolts = math::IsFinite(inputVolts) ? math::Clamp(inputVolts, -kMaxDriveVolts, kMaxDriveVolts) : 0.0;
        if (safeVolts != 0.0)
            sendTail = static_cast<int>(roomRateHz * 0.25);
        else if (sendTail == 0)
            return 0.0;
        else if (--sendTail == 0)
        {
            sendLoad.Reset();
            return 0.0;
        }
        sendLoad.Ready();
        const double vMotional = sendLoad.Output(directParts.motional, &safeVolts);
        if (!math::IsFinite(vMotional))
        {
            sendLoad.Reset();
            sendTail = 0;
            return 0.0;
        }
        sendLoad.Advance(&safeVolts);
        return SpeakerFade() * vMotional * directVelocityPerVolt;
    }

    // One sample at the room's rate: ProcessAmp's velocity taken down to
    // this rate. Writes each side in pascals, at the level a metre from a
    // cone on its axis.
    void Process(double velocity, double& left, double& right) noexcept
    {
        ProcessWithRoomSend(velocity, left, right);
    }

    // Also return the sum of the active capsule pressures ahead of the
    // mixer. Keep the on/off fades so waking a capsule cannot step the send.
    double ProcessWithRoomSend(double velocity, double& left, double& right) noexcept
    {
        if (roomCabinet != ampCabinet)
        {
            roomCabinet = ampCabinet;
            PrepareRoom();
        }
        velocity = math::IsFinite(velocity) ? math::Clamp(velocity, -kMaxConeVelocity, kMaxConeVelocity) : 0.0;
        // This is the radiated sound only. Leave the amplifier's electrical
        // load, line out and the cone used in the driver tests unchanged.
        if (ClosedGuitarCabinet())
        {
            velocity = boxBody.Process(baffle.Process(velocity));
            if (!math::IsFinite(velocity))
            {
                baffle.Clear();
                boxBody.Clear();
                velocity = 0.0;
            }
        }
        cone.Process(velocity);
        hasHistory = hasHistory || velocity != 0.0;
        double diffuse[2] {0.0, 0.0};
        const bool roomWaking = roomGain == 0.0 && room > 0.0;
        roomGain = room > roomGain ? math::Min(roomGain + micStep, room) : math::Max(roomGain - micStep, room);
        if (roomWaking)
        {
            ClearField();
            for (int slot = 0; slot < kCaptures; ++slot)
                for (int n = 0; n < count[slot]; ++n)
                    if (arrivals[slot][n].reflection)
                        arrivals[slot][n].path.Clear();
        }
        if (roomGain > 0.0)
        {
            if (fieldPath.Tick() && fieldPath.Started())
            {
                front[fieldPath.To()] = front[fieldPath.From()];
                rear[fieldPath.To()] = rear[fieldPath.From()];
                AimField(fieldPath.To());
            }
            double power = FieldPower(fieldPath.To());
            const double weight = fieldPath.Weight();
            if (fieldPath.Fading())
                power = (1.0 - weight) * FieldPower(fieldPath.From()) + weight * power;
            field.ProcessWithSeparation(power, diffuse[0], diffuse[1], weight);
        }
        left = 0.0;
        right = 0.0;
        double roomSend = 0.0;
        const double levelStep = 2.0 * micStep;
        for (int side = 0; side < 2; ++side)
        {
            const MicPlacement& p = placements[side];
            const double target = p.on ? 1.0 : 0.0;
            const bool waking = micGain[side] == 0.0 && target > 0.0;
            micGain[side] = target > micGain[side] ? math::Min(micGain[side] + micStep, target)
                                                   : math::Max(micGain[side] - micStep, target);
            const double levelTarget = p.volume * (p.phaseInvert ? -1.0 : 1.0);
            if (levelTarget != micLevel[side])
                micLevel[side] = levelTarget > micLevel[side] ? math::Min(micLevel[side] + levelStep, levelTarget)
                                                              : math::Max(micLevel[side] - levelStep, levelTarget);
            const double panTarget = p.pan;
            if (panTarget != micPan[side])
            {
                micPan[side] = panTarget > micPan[side] ? math::Min(micPan[side] + levelStep, panTarget)
                                                        : math::Max(micPan[side] - levelStep, panTarget);
                PanGains(micPan[side], panL[side], panR[side]);
            }
            if (waking)
                Wake(side);
            if (micGain[side] > 0.0)
            {
                const double pressure = Capture(side, diffuse[side]);
                roomSend += micGain[side] * pressure;
                const double signal = micGain[side] * micLevel[side] * pressure;
                left += panL[side] * signal;
                right += panR[side] * signal;
            }
        }
        if (!math::IsFinite(left) || !math::IsFinite(right) || !math::IsFinite(roomSend))
        {
            ClearRoom();
            left = 0.0;
            right = 0.0;
            return 0.0;
        }
        return roomSend;
    }

private:
    friend class AmpStage;

    struct DriveCoefficients
    {
        double rise, fall, memory, smooth;
        void Set(double rate) noexcept
        {
            rise = 1.0 - math::Exp(-1.0 / (0.0040 * rate));
            fall = math::Exp(-1.0 / (0.011 * rate));
            memory = math::Exp(-1.0 / (0.150 * rate));
            smooth = 1.0 - math::Exp(-1.0 / (0.00045 * rate));
        }
    };

    // Rate-specific circuits share this rig's tube tables, speaker paths,
    // microphone histories and room. Only AmpStage needs the other rates.
    struct HeadSet
    {
        amps::HotRodPreamp hotRodPreamp;
        amps::PushPullAmp hotRodPower;
        amps::BritishPreamp britishPreamp;
        amps::PushPullAmp britishPower;
        amps::CaliforniaPreamp californiaPreamp;
        amps::PushPullAmp californiaPower;
        std::unique_ptr<amps::BassAmplifier> bassAmp;
        Cabinet load = Cabinet::OpenCombo;
        AmpRigOptions options {};
        double rate = 96000.0, step = 0.0;
        double highPass[3] {};
        DriveCoefficients lead {}, rhythm {};
    };

    void PrepareHeads(double ampRate, double roomRate, const AmpRigOptions& options) noexcept
    {
        heads->options = options;
        heads->rate = ampRate;
        // The preamp's draw at idle, as the drawing gives it (47 V across
        // R75's 10 k): close enough to start from, the supply finds the rest.
        heads->hotRodPower.SetMode(options.guitarPowerAmpMode);
        heads->britishPower.SetMode(options.guitarPowerAmpMode);
        heads->californiaPower.SetMode(options.guitarPowerAmpMode);
        const double powerRate = options.powerAmpAtRoomRate ? roomRate : ampRate;
        const double lowGainPreRate = options.adaptiveLeadOnlyPreamp ? roomRate : ampRate;
        const double bassRate = options.adaptiveLeadOnlyPreamp ? roomRate : ampRate;
        heads->lead.Set(ampRate);
        heads->rhythm.Set(lowGainPreRate);
        heads->hotRodPower.Prepare(powerRate, (392.0 - 345.0) / 10e3);
        heads->hotRodPreamp.Prepare(lowGainPreRate, heads->hotRodPower.PreampSupply());
        heads->britishPower.Prepare(powerRate, 3.0e-3);
        heads->britishPreamp.Prepare(lowGainPreRate, heads->britishPower.PreampSupply());
        heads->californiaPower.Prepare(powerRate, 3.5e-3);
        heads->californiaPreamp.Prepare(ampRate, heads->californiaPower.PreampSupply());
        {
            filters::OnePole hp;
            hp.Set(240.0, lowGainPreRate);
            heads->highPass[0] = hp.G;
            hp.Set(130.0, lowGainPreRate);
            heads->highPass[1] = hp.G;
            hp.Set(78.0, ampRate);
            heads->highPass[2] = hp.G;
        }
        if (heads->bassAmp)
            heads->bassAmp->Prepare(bassRate);
        heads->step = 1.0 / (kFadeSeconds * powerRate);
    }

    static int RateIndex(int factor) noexcept { return factor == 1 ? 0 : (factor == 2 ? 1 : 2); }

    // Clone the initial circuit after its controls have been applied. This
    // gives the next clock the same idle bias and Miller capacitance it got
    // when it was first selected from bypass. The tube and diode tables
    // referenced by the copies live in the rig and its primary head set.
    void PrepareAlternate(int factor, bool needed, const AmpRigOptions& options)
    {
        auto& slot = alternate[RateIndex(factor)];
        if (!needed)
        {
            slot.reset();
            return;
        }
        if (!slot)
            slot = std::make_unique<HeadSet>();
        slot->hotRodPreamp = primary.hotRodPreamp;
        slot->hotRodPower = primary.hotRodPower;
        slot->britishPreamp = primary.britishPreamp;
        slot->britishPower = primary.britishPower;
        slot->californiaPreamp = primary.californiaPreamp;
        slot->californiaPower = primary.californiaPower;
        if (primary.bassAmp)
            slot->bassAmp = std::make_unique<amps::BassAmplifier>(*primary.bassAmp);
        else
            slot->bassAmp.reset();
        slot->load = primary.load;
        heads = slot.get();
        const int effective = options.adaptiveLeadOnlyPreamp ? 2 : factor;
        PrepareHeads(effective * roomRateHz, roomRateHz, options);
        heads = &primary;
    }

    // Only factors resolved and warmed by AmpStage::Prepare reach here.
    // The destination may contain old audio or a different cabinet load.
    void SelectRate(int factor) noexcept
    {
        auto& slot = alternate[RateIndex(factor)];
        heads = slot ? slot.get() : &primary;
        if (heads->load != ampCabinet)
            SetHeadLoad();
        ResetAmp();
        ClearRoom();
        roomGain = room;
        SnapMicrophones();
    }

    void SetHeadLoad() noexcept
    {
        heads->load = ampCabinet;
        heads->hotRodPower.SetLoad(Driver(ampCabinet), Box(ampCabinet));
        heads->britishPower.SetLoad(Driver(ampCabinet), Box(ampCabinet));
        heads->californiaPower.SetLoad(Driver(ampCabinet), Box(ampCabinet));
        if (heads->bassAmp)
            heads->bassAmp->SetLoad(Driver(ampCabinet), Box(ampCabinet));
    }

    // The control-rate slew can traverse the entire clean gate in one
    // update. Interpolate the actual gains (after the taper and gate) at
    // the power stage's rate. Keep the ungated divisor strictly positive.
    void SnapMaster() noexcept
    {
        outputScale.Snap(CleanMasterScale(true));
        dryScale.Snap(CleanMasterScale(false));
    }

    void RampMaster() noexcept
    {
        const double rate = heads->options.powerAmpAtRoomRate ? roomRateHz : heads->rate;
        const int n = static_cast<int>(0.002 * rate);
        outputScale.Aim(CleanMasterScale(true), n);
        dryScale.Aim(CleanMasterScale(false), n);
    }

    double CleanMasterScale(bool gated) const noexcept
    {
        if (activeChannel != 0
            || (amp != Amp::HotRod && amp != Amp::BritishCrunch && amp != Amp::CaliforniaLead))
            return 1.0;
        const double masterGate =
            gated && controls.master < 0.02 ? math::Max(0.0, controls.master * 50.0) : 1.0;
        const double cleanMaster = masterGate * (0.45 + 1.15 * amps::AudioTaper(controls.master, 0.25));
        if (amp == Amp::HotRod)
            return 18.0 * cleanMaster;
        if (amp == Amp::BritishCrunch)
            return 12.5 * cleanMaster;
        return 12.5 * cleanMaster;
    }

    static constexpr double kMaxInputVolts = 200.0;
    static constexpr double kMaxDriveVolts = 500.0;
    static constexpr double kMaxPreampAmps = 2.0;
    static constexpr double kMaxConeVelocity = 1000.0;

    static constexpr double kFadeSeconds = 0.01;
    // After a switch, the amp runs this long muted before it fades back:
    // the speaker's and the transformer's transients die away in it.
    static constexpr double kHoldSeconds = 0.05;
    static constexpr double kGrille = 0.03;
    static constexpr int kMaxCones = 8;
    // Guitar 4x12: 4 * 7 - 1 = 27 arrivals; bass 8x10 centroid: 4 + 6 = 10.
    static constexpr int kMaxArrivals = 35;

    struct Point3
    {
        double x, y, z;
    };

    struct CabinetGeometry
    {
        int totalCones;
        int arrivalCones;
        Point3 cone[kMaxCones];     // the dust caps' centres, cone 0 the one miked
        double coneGain[kMaxCones]; // acoustic weight per arrival entry
        double depth;               // m, the box front to back
        bool openBack;
        bool centroidReflections;   // true: 6 room reflections from centroid scaled by sqrt(totalCones)
    };

    // The cabinets as they stand: the baffle faces +y, its back on the line
    // y = 1 m. A Hot Rod Deluxe-sized combo, 0.48 m wide and 0.24 deep, its
    // speaker's centre 0.28 m up; a 4x12 0.75 m wide and 0.36 deep on
    // casters, its cones 0.34 m apart in each direction, their centres 0.22
    // and 0.56 m up, miked on the upper left one (estimates, from the
    // cabinets' outside sizes).
    static constexpr CabinetGeometry kCombo {
        1, 1, {{2.1, 1.24, 0.28}}, {1.0}, 0.24, true, false};
    static constexpr CabinetGeometry kFourTwelve {
        4,
        4,
        {{1.93, 1.36, 0.56}, {2.27, 1.36, 0.56}, {1.93, 1.36, 0.22}, {2.27, 1.36, 0.22}},
        {1.0, 1.0, 1.0, 1.0},
        0.36,
        false,
        false};
    // Bass cabinets (estimate): 1x15 studio cab, 8x10 fridge (miked top-left +
    // top-right + 3 paired lower rows), and 4x10 studio cab.
    static constexpr CabinetGeometry kBass115 {
        1, 1, {{2.10, 1.42, 0.38}}, {1.0}, 0.42, false, true};
    static constexpr CabinetGeometry kBass810 {
        8,
        5,
        {{1.96, 1.40, 0.98}, {2.24, 1.40, 0.98}, {2.10, 1.40, 0.72}, {2.10, 1.40, 0.46}, {2.10, 1.40, 0.20}},
        {1.0, 1.0, 2.0, 2.0, 2.0},
        0.40,
        false,
        true};
    static constexpr CabinetGeometry kBass410 {
        4,
        4,
        {{1.96, 1.42, 0.58}, {2.24, 1.42, 0.58}, {1.96, 1.42, 0.30}, {2.24, 1.42, 0.30}},
        {1.0, 1.0, 1.0, 1.0},
        0.42,
        false,
        true};

    struct Arrival
    {
        speakers::ConePath path;
        double pattern = 0.0, near = 0.0;
        bool reflection = false; // off a surface: the room's, which SetRoom scales
    };

    static const speakers::DriverParameters& Driver(Cabinet c) noexcept
    {
        switch (c)
        {
            case Cabinet::OpenCombo: return speakers::kCelestionAType;
            case Cabinet::Classic412: return speakers::kCelestionG12T75;
            case Cabinet::Modern412: return speakers::kCelestionVintage30;
            case Cabinet::Bass115: return speakers::kBass15Driver;
            case Cabinet::Bass810: return speakers::kBass10SealedDriver;
            default: return speakers::kBass10StudioDriver;
        }
    }

    static const speakers::ConeParameters& ConeOf(Cabinet c) noexcept
    {
        switch (c)
        {
            case Cabinet::OpenCombo: return speakers::kATypeCone;
            case Cabinet::Classic412: return speakers::kG12T75Cone;
            case Cabinet::Modern412: return speakers::kVintage30Cone;
            case Cabinet::Bass115: return speakers::kBass115Cone;
            case Cabinet::Bass810: return speakers::kBass810Cone;
            default: return speakers::kBass410Cone;
        }
    }

    // A 4x12 of 8-ohm drivers wired two in series, two such in parallel,
    // for 8 ohms; 0.03 m^3 of closed box behind each on Classic412, and
    // 0.048 m^3 (oversized 192 L cabinet, Fc ~105 Hz) on Modern412.
    // Bass115 (35 Hz) and Bass410 (44 Hz) use maximally flat B4 Helmholtz
    // ports; Bass810 is sealed.
    static speakers::Cabinet Box(Cabinet c) noexcept
    {
        switch (c)
        {
            case Cabinet::OpenCombo: return {};
            case Cabinet::Classic412: return {2, 2, 0.03};
            case Cabinet::Modern412: return {2, 2, 0.048};
            case Cabinet::Bass115: return {1, 1, 0.16, 35.0, 3.5};
            case Cabinet::Bass810: return {2, 4, 0.028};
            default: return {2, 2, 0.042, 44.0, 3.5};
        }
    }

    const CabinetGeometry& Geometry() const noexcept
    {
        switch (roomCabinet)
        {
            case Cabinet::OpenCombo: return kCombo;
            case Cabinet::Classic412:
            case Cabinet::Modern412: return kFourTwelve;
            case Cabinet::Bass115: return kBass115;
            case Cabinet::Bass810: return kBass810;
            default: return kBass410;
        }
    }

    void SetDirectLoad(Cabinet c) noexcept
    {
        const auto load = speakers::Load(Driver(c), Box(c));
        directVelocityPerVolt = load.velocityPerVolt;
        speakers::SetLoudspeaker(directLoad, directParts, load);
        directLoad.Update();
        speakers::SetLoudspeaker(sendLoad, directParts, load);
        sendLoad.Update();
    }

    // The microphones hear acceleration. A linear fade of cone velocity
    // creates a pressure step at both endpoints, even at small drive.
    // Keep the switching clock linear and give the gain zero end slopes.
    double SpeakerFade() const noexcept { return fade * fade * (3.0 - 2.0 * fade); }

    // The speakers' fade, and the switch while they are silent: whatever
    // was asked for during the fade is applied together.
    void Fade(bool atRoomRate) noexcept
    {
        outputScale.Next();
        dryScale.Next();
        const double step = atRoomRate ? roomFadeStep : heads->step;
        if (switching)
        {
            fade = math::Max(fade - step, 0.0);
            if (fade > 0.0)
                return;
            if (nextCabinet != ampCabinet)
            {
                ampCabinet = nextCabinet;
                SetHeadLoad();
                SetDirectLoad(ampCabinet);
            }
            if (heads->bassAmp && nextAmp != amp && nextAmp != Amp::HotRod && nextAmp != Amp::BritishCrunch
                && nextAmp != Amp::CaliforniaLead)
                heads->bassAmp->Reset();
            amp = nextAmp;
            activeChannel = math::Clamp(controls.channel, 0, 2);
            tightState = 0.0;
            recovery = {};
            ApplyControls();
            RampMaster();
            switching = false;
            hold = static_cast<int>(kHoldSeconds * (atRoomRate ? roomRateHz : heads->rate));
            return;
        }
        if (hold > 0)
        {
            --hold;
            return;
        }
        fade = math::Min(fade + step, 1.0);
    }

    bool IsGuitar() const noexcept
    {
        return amp == Amp::HotRod || amp == Amp::BritishCrunch || amp == Amp::CaliforniaLead;
    }

    // Follow the fall from a recent pick peak, before the cascaded gain
    // stages flatten it. A steady or rising note sees the full drive pot.
    double RecoverDrive(double input) noexcept
    {
        const auto& t = amp == Amp::CaliforniaLead ? heads->lead : heads->rhythm;
        const double level = math::Abs(input);
        auto& e = recovery;
        e.fast = level > e.fast ? e.fast + t.rise * (level - e.fast) : e.fast * t.fall;
        if (e.fast < 1e-15)
            e.fast = 0.0;
        e.peak = math::Max(e.fast, e.peak * t.memory);
        // An 11 ms release bridges the troughs of a low E. Below
        // -8.75 dB relative to the slower peak, ease the input pad in
        // continuously. No absolute gate threshold or MIDI timing.
        if (e.peak < 1e-12)
        {
            e = {};
            return input;
        }
        const double u = math::Min(1.0, e.fast / (0.365 * e.peak));
        const double knee = u * u * (3.0 - 2.0 * u);
        e.pad += t.smooth * (knee * knee - e.pad);
        return input * (1.0 - recoveryDepth * (1.0 - e.pad));
    }

    static double CleanUnit(double v, double fallback = 0.5) noexcept
    {
        return math::IsFinite(v) ? math::Clamp(v, 0.0, 1.0) : fallback;
    }

    static AmpControls SanitizeControls(const AmpControls& c, const AmpControls& fallback = {}) noexcept
    {
        AmpControls out;
        out.channel = math::Clamp(c.channel, 0, 2);
        out.gain = CleanUnit(c.gain, CleanUnit(fallback.gain, 0.5));
        out.bass = CleanUnit(c.bass, CleanUnit(fallback.bass, 0.5));
        out.middle = CleanUnit(c.middle, CleanUnit(fallback.middle, 0.5));
        out.treble = CleanUnit(c.treble, CleanUnit(fallback.treble, 0.5));
        out.presence = CleanUnit(c.presence, CleanUnit(fallback.presence, 0.5));
        out.master = CleanUnit(c.master, CleanUnit(fallback.master, 0.5));
        out.contour = CleanUnit(c.contour, CleanUnit(fallback.contour, 0.5));
        return out;
    }

    void ApplyControls() noexcept
    {
        const int channel = math::Clamp(controls.channel, 0, 2);
        if (IsGuitar())
        {
            amps::HotRodPreamp::Controls h;
            h.volume = (channel == 0 && amp == Amp::HotRod)
                ? (0.65 * controls.gain + 0.35 * controls.gain * controls.gain)
                : (channel == 0 ? controls.gain : 0.5);
            // Gang the input pad with the physical drive pot. The extra
            // stage on More Drive otherwise clips almost fully by 20%.
            // Move in dB, saving the largest changes in grid voltage for
            // the compressed end. ApplyControls sees the slewed control,
            // so this does no curve evaluation per audio sample.
            const double g = math::IsFinite(controls.gain) ? math::Clamp(controls.gain, 0.0, 1.0) : 0.5;
            h.drive = g;
            driveTrim = 1.0;
            if (channel == 1)
            {
                h.drive = 0.18 + 0.82 * g;
                driveTrim = amp == Amp::CaliforniaLead
                    ? 0.46 + 1.30 * g * g : 0.43 + 0.77 * g * g * g;
            }
            else if (channel == 2)
            {
                // Compensate for compression progressively in the upper
                // half of the pot, up to 23 dB less drive on deep tails.
                const double amount = math::Clamp((g - 0.48) / 0.52, 0.0, 1.0);
                recoveryDepth = 1.0 - math::Exp(-2.65 * amount * amount);
                h.drive = 0.36 + 0.64 * g;
                driveTrim = 0.016 * math::Exp(g * (1.1 + 3.2 * g));
            }
            h.bass = controls.bass;
            h.middle = controls.middle;
            h.treble = controls.treble;
            h.master = (channel == 0) ? (0.42 + 0.18 * controls.master) : controls.master;
            if (amp == Amp::HotRod)
            {
                heads->hotRodPreamp.SetChannel(static_cast<amps::HotRodPreamp::Channel>(channel));
                heads->hotRodPreamp.SetControls(h);
                heads->hotRodPower.SetPresence(controls.presence);
            }
            else if (amp == Amp::BritishCrunch)
            {
                heads->britishPreamp.SetChannel(static_cast<amps::BritishPreamp::Channel>(channel));
                heads->britishPreamp.SetControls(h);
                heads->britishPower.SetPresence(controls.presence);
            }
            else
            {
                heads->californiaPreamp.SetChannel(static_cast<amps::CaliforniaPreamp::Channel>(channel));
                heads->californiaPreamp.SetControls(h);
                heads->californiaPower.SetPresence(controls.presence);
            }
            return;
        }
        if (!heads->bassAmp)
            return;
        amps::BassModel m = amps::BassModel::TubeStudio;
        if (amp == Amp::BassRockStack)
            m = amps::BassModel::RockStack;
        else if (amp == Amp::BassSolidPunch)
            m = amps::BassModel::SolidPunch;
        heads->bassAmp->SetModel(m);
        heads->bassAmp->SetChannel(static_cast<amps::BassChannel>(channel));
        heads->bassAmp->SetControls({controls.gain, controls.bass, controls.middle, controls.treble, controls.contour, controls.master});
    }

    // The cone, the diffuse field's sources and both microphones' paths for
    bool ClosedGuitarCabinet() const noexcept
    {
        return roomCabinet == Cabinet::Modern412 || roomCabinet == Cabinet::Classic412;
    }

    // the cabinet in the room now.
    void PrepareRoom() noexcept
    {
        cone.Prepare(ConeOf(roomCabinet), Driver(roomCabinet), roomRateHz);
        // The isolated drivers have strong upper-mid breakup. Approximate
        // the additional closed-box response with two damped sections, a
        // shallow body resonance and a broader baffle antiresonance. These
        // are voicing estimates. Both mics and the room hear the same source.
        if (ClosedGuitarCabinet())
        {
            const bool modern = roomCabinet == Cabinet::Modern412;
            baffle = filters::Design(filters::Shape::Peak, 1600.0, modern ? 0.91 : 3.0, modern ? -6.8 : -4.5, roomRateHz);
            boxBody = filters::Design(filters::Shape::Peak, modern ? 88.0 : 185.0, modern ? 0.88 : 0.75, modern ? 5.4 : 1.1, roomRateHz);
        }
        // A cabinet swap clears the cone, but the microphones and diffuse
        // tail may still be sounding. Only ClearRoom discards that history.
        for (auto& path : micPath)
        {
            if (path.Settled())
                AimMicrophone(path.To());
            else
            {
                // Let an active move run to completion. The next fade
                // targets the latest placement against the new cabinet.
                path.next = path.To() ^ 2;
                path.Request();
            }
        }
        if (fieldPath.Settled())
            AimField(fieldPath.To());
        else
        {
            fieldPath.next = 1 - fieldPath.To();
            fieldPath.Request();
        }
    }

    Point3 MicrophonePoint(int side) const noexcept
    {
        const Point3 c = Geometry().cone[0];
        const MicPlacement& p = placements[side];
        const double outwards = side == 0 ? -1.0 : 1.0;
        return {c.x + outwards * math::Clamp(p.position, 0.0, 0.15), c.y + kGrille + math::Clamp(p.distance, 0.0, 1.0),
                c.z};
    }

    double Separation() const noexcept
    {
        const Point3 a = MicrophonePoint(0), b = MicrophonePoint(1);
        return Length({a.x - b.x, a.y - b.y, a.z - b.z});
    }

    static double Length(const Point3& v) noexcept { return math::Sqrt(v.x * v.x + v.y * v.y + v.z * v.z); }
    static double Dot(const Point3& a, const Point3& b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }

    void AimMicrophone(int slot) noexcept
    {
        const int side = slot & 1;
        const CabinetGeometry& g = Geometry();
        const MicPlacement& p = placements[side];
        const Point3 m = MicrophonePoint(side);
        const double outwards = side == 0 ? -1.0 : 1.0;
        const double turn = math::Clamp(p.angle, 0.0, math::kHalfPi);
        double sinTurn = 0.0, cosTurn = 0.0;
        math::SinCos(turn, sinTurn, cosTurn);
        const Point3 axis {-outwards * sinTurn, -cosTurn, 0.0};
        const double gradient = kMicrophoneList[p.type]->gradient;
        capsuleType[slot] = p.type;
        auto& mic = microphones[slot];
        const double reflection = reverbs::Reflection(reverbs::kLivingRoom);
        count[slot] = 0;
        directCount[slot] = 0;
        reflCount[slot] = 0;
        // The cone it is aimed at.
        {
            const Point3 c = g.cone[0];
            const Point3 to {c.x - m.x, c.y - m.y, c.z - m.z};
            const double r = Length(to);
            const double lateral = math::Sqrt(to.x * to.x + to.z * to.z);
            direct[slot].Aim(cone, r, lateral / r, g.coneGain[0]);
            mic.SetAngle(Dot(axis, to) / r);
            mic.SetNearField(math::Sqrt(r * r + cone.Radius() * cone.Radius()), speakers::kSoundSpeed);
            makeup[slot] = 1.0 / speakers::PistonLevel(r, cone.Radius());
        }
        const auto addArrival = [&](const reverbs::Point& source, const reverbs::Point& facing, double extraPath,
                                    double gain, bool isReflection) {
            const Point3 out {m.x - source.x, m.y - source.y, m.z - source.z};
            const double straight = Length(out);
            const double r = straight + extraPath;
            // Behind a cone its pattern is held at 90 degrees
            // (estimate: no plot shows a cone's back).
            const double along = (facing.x * out.x + facing.y * out.y + facing.z * out.z) / straight;
            const double sine = along > 0.0 ? math::Sqrt(math::Max(1.0 - along * along, 0.0)) : 1.0;
            const int idx = count[slot]++;
            Arrival& a = arrivals[slot][idx];
            a.path.Aim(cone, r, sine, gain);
            const double cosine = -Dot(axis, out) / straight;
            a.pattern = microphones::Microphone::Pattern(gradient, cosine);
            a.near = cosine * speakers::kSoundSpeed / r;
            a.reflection = isReflection;
            if (!isReflection)
                directIndices[slot][directCount[slot]++] = idx;
            else
                reflIndices[slot][reflCount[slot]++] = idx;
        };
        const double rearPath = 2.0 * g.depth;
        if (g.centroidReflections)
        {
            // Sibling cones on the baffle, then 6 first reflections of the cabinet centroid.
            for (int n = 1; n < g.arrivalCones; ++n)
                addArrival({g.cone[n].x, g.cone[n].y, g.cone[n].z}, {0.0, 1.0, 0.0}, 0.0, g.coneGain[n], false);
            const reverbs::Point centroid {2.10, g.cone[0].y, g.cone[0].z};
            const double reflGain = reflection * math::Sqrt(static_cast<double>(g.totalCones));
            for (int surface = 0; surface < 6; ++surface)
                addArrival(reverbs::Image(reverbs::kLivingRoom, centroid, surface),
                           reverbs::Turn({0.0, 1.0, 0.0}, surface), 0.0, reflGain, true);
        }
        else
        {
            // Everything else: each cone, its rear where the back is open, and
            // their images in the six surfaces.
            for (int n = 0; n < g.arrivalCones; ++n)
                for (int rearSide = 0; rearSide < (g.openBack ? 2 : 1); ++rearSide)
                    for (int surface = -1; surface < 6; ++surface)
                    {
                        if (n == 0 && rearSide == 0 && surface < 0)
                            continue;
                        const reverbs::Point c {g.cone[n].x, g.cone[n].y, g.cone[n].z};
                        reverbs::Point s = c, facing {0.0, rearSide == 0 ? 1.0 : -1.0, 0.0};
                        if (surface >= 0)
                        {
                            s = reverbs::Image(reverbs::kLivingRoom, c, surface);
                            facing = reverbs::Turn(facing, surface);
                        }
                        const double gain = (surface >= 0 ? reflection : 1.0) * (rearSide == 1 ? -1.0 : 1.0);
                        addArrival(s, facing, rearSide == 1 ? rearPath : 0.0, gain, surface >= 0);
                    }
        }
        diffuseShare[slot] = microphones::Microphone::Diffuse(gradient);
    }

    void ClearField() noexcept
    {
        fieldPath.Settle();
        AimField(fieldPath.To());
        front[fieldPath.To()].Clear();
        rear[fieldPath.To()].Clear();
        field.Clear();
    }

    double FieldPower(int slot) noexcept
    {
        double power = front[slot].Process(cone);
        if (Geometry().openBack)
            power -= rear[slot].Process(cone);
        return power;
    }

    void AimField(int slot) noexcept
    {
        const auto& g = Geometry();
        const Point3 m = MicrophonePoint(0);
        const double rearPath = 2.0 * g.depth;
        // The later field starts a mean free path after the direct sound.
        const double delay = (Length({g.cone[0].x - m.x, g.cone[0].y - m.y, g.cone[0].z - m.z}) +
                              reverbs::kLivingRoom.MeanFreePath()) /
                             speakers::kSoundSpeed * roomRateHz;
        front[slot].Aim(cone, delay, g.totalCones);
        rear[slot].Aim(cone, delay + rearPath / speakers::kSoundSpeed * roomRateHz, g.totalCones);
        field.SetSeparation(Separation());
    }

    // A microphone turned back on starts from silence, not from where it
    // stopped.
    void Wake(int side) noexcept
    {
        auto& path = micPath[side];
        if (!path.Settled())
        {
            path.Settle();
            PrepareCapture(path.To());
        }
        else
            ClearCapture(path.To());
    }

    void PrepareCapture(int slot) noexcept
    {
        // Coefficients only, no allocation or table builds. A live retype
        // does this and at most kMaxArrivals aims once per 10 ms fade.
        microphones[slot].Prepare(*kMicrophoneList[placements[slot & 1].type], roomRateHz);
        AimMicrophone(slot);
        ClearCapture(slot);
    }

    void ClearCapture(int slot) noexcept
    {
        microphones[slot].Clear();
        direct[slot].Clear();
        for (int n = 0; n < count[slot]; ++n)
            arrivals[slot][n].path.Clear();
    }

    // Changing the cone delay or resetting a capsule on a live signal
    // produces a step. Keep the old path running while the new one starts,
    // crossfading pressure before the mixer and the room send.
    double Capture(int side, double diffuse) noexcept
    {
        auto& path = micPath[side];
        if (path.Settled())
            return Hear(path.To(), diffuse);
        path.Tick();
        if (path.Started())
        {
            const int from = path.From(), to = path.To();
            if (capsuleType[from] != placements[side].type)
                PrepareCapture(to);
            else
            {
                // A moving capsule keeps its filter history. Starting it
                // cold every fade would pump the bass even for tiny moves.
                static_assert(std::is_trivially_copyable_v<microphones::Microphone>
                              && std::is_trivially_copyable_v<speakers::ConePath>
                              && std::is_trivially_copyable_v<Arrival>);
                math::MemCopy(&microphones[to], &microphones[from], sizeof(microphones[to]));
                math::MemCopy(&direct[to], &direct[from], sizeof(direct[to]));
                math::MemCopy(arrivals[to], arrivals[from], sizeof(arrivals[to]));
                AimMicrophone(to);
            }
        }
        const double a = Hear(path.From(), diffuse);
        const double b = Hear(path.To(), diffuse);
        return (1.0 - path.Weight()) * a + path.Weight() * b;
    }

    // The room's share multiplies its terms' weights, so at a share of one
    // every sum is what it was without it, bit for bit.
    template <int RoomMode, bool Full>
    double HearMode(int slot, double diffuse) noexcept
    {
        const double rg = roomGain;
        const auto evalPath = [this](speakers::ConePath& path) noexcept {
            if constexpr (Full)
                return path.ProcessFull(cone);
            else
                return path.Process(cone);
        };
        double around = (rg * diffuseShare[slot]) * diffuse, aroundNear = 0.0;
        const int dCount = directCount[slot];
        for (int i = 0; i < dCount; ++i)
        {
            Arrival& a = arrivals[slot][directIndices[slot][i]];
            const double p = evalPath(a.path);
            around += a.pattern * p;
            aroundNear += a.near * p;
        }
        if constexpr (RoomMode != 0)
        {
            const int rCount = reflCount[slot];
            double reflAround = 0.0, reflNear = 0.0;
            for (int i = 0; i < rCount; ++i)
            {
                Arrival& a = arrivals[slot][reflIndices[slot][i]];
                const double p = evalPath(a.path);
                reflAround += a.pattern * p;
                reflNear += a.near * p;
            }
            if constexpr (RoomMode == 1)
            {
                around += reflAround;
                aroundNear += reflNear;
            }
            else
            {
                around += rg * reflAround;
                aroundNear += rg * reflNear;
            }
        }
        return makeup[slot] * microphones[slot].Process(evalPath(direct[slot]), around, aroundNear);
    }

    double Hear(int slot, double diffuse) noexcept
    {
        if (cone.IsFull())
        {
            if (roomGain == 0.0)
                return HearMode<0, true>(slot, diffuse);
            if (roomGain == 1.0)
                return HearMode<1, true>(slot, diffuse);
            return HearMode<2, true>(slot, diffuse);
        }
        if (roomGain == 0.0)
            return HearMode<0, false>(slot, diffuse);
        if (roomGain == 1.0)
            return HearMode<1, false>(slot, diffuse);
        return HearMode<2, false>(slot, diffuse);
    }

    // Head sets hold pointers to these tables and to the primary set's
    // fixed diode curves. Their addresses must remain stable.
    tubes::TriodeModel inverterTube, preampTube, studioPreampTube, rockDriverTube;
    tubes::PentodeModel powerTubes, powerTubesQuad, powerTubesEL34, powerTubes6550;
    HeadSet primary;
    std::unique_ptr<HeadSet> alternate[3];
    HeadSet* heads = &primary;
    Amp amp = Amp::HotRod, nextAmp = Amp::HotRod;
    int activeChannel = 0;
    double driveTrim = 1.0;
    AmpControls controls {};
    control::LinearRamp outputScale, dryScale;
    Cabinet ampCabinet = Cabinet::OpenCombo, nextCabinet = Cabinet::OpenCombo;
    struct DriveEnvelope
    {
        double fast = 0.0, peak = 0.0, pad = 1.0;
    } recovery;
    double recoveryDepth = 0.0;
    double tightState = 0.0;
    bool built = false, bassTablesBuilt = false, switching = false;
    double fade = 1.0, roomFadeStep = 0.0;
    int hold = 0;

    static void PanGains(double pan, double& gL, double& gR) noexcept
    {
        if (pan <= -1.0)
        {
            gL = 1.0;
            gR = 0.0;
            return;
        }
        if (pan >= 1.0)
        {
            gL = 0.0;
            gR = 1.0;
            return;
        }
        if (pan == 0.0)
        {
            gL = gR = 0.70710678118654752440;
            return;
        }
        const double theta = (pan + 1.0) * (0.25 * math::kPi);
        math::SinCos(theta, gR, gL);
    }

    // The room.
    Cabinet roomCabinet = Cabinet::OpenCombo;
    double roomRateHz = 48000.0;
    circuits::LinearCircuit<5, 5, 1, 1> directLoad {}, sendLoad {};
    speakers::LoudspeakerParts directParts {};
    int sendTail = 0;
    double directVelocityPerVolt = 0.0;
    speakers::Cone cone;
    filters::Biquad baffle, boxBody;
    speakers::ConePower front[2], rear[2];
    control::PendingCrossfader<int> fieldPath;
    reverbs::DiffuseField field;
    MicPlacement placements[2] {{true, 5, 0.03, 0.03, 0.0, 1.0, -1.0, false},
                                  {true, 6, 0.0, 0.15, 0.0, 1.0, 1.0, false}};
    static constexpr int kCaptures = 4;
    control::PendingCrossfader<int> micPath[2];
    bool hasHistory = false;
    int capsuleType[kCaptures] {};
    microphones::Microphone microphones[kCaptures];
    speakers::ConePath direct[kCaptures];
    Arrival arrivals[kCaptures][kMaxArrivals];
    int directIndices[kCaptures][kMaxArrivals] {};
    int reflIndices[kCaptures][kMaxArrivals] {};
    int count[kCaptures] {}, directCount[kCaptures] {}, reflCount[kCaptures] {};
    double makeup[kCaptures] {}, diffuseShare[kCaptures] {};
    double micGain[2] {1.0, 1.0}, micStep = 0.0;
    double micLevel[2] {1.0, 1.0}, micPan[2] {-1.0, 1.0}, panL[2] {1.0, 0.0}, panR[2] {0.0, 1.0};
    double room = 1.0, roomGain = 1.0;
};

} // namespace protocodus::dsp::rigs
