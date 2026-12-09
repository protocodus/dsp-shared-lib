#pragma once

// Host-rate stereo wrapper around Rigs/AmpRig.h, shared by instruments so no
// product carries its own halfband, control smoothing, warmup, bypass
// crossfade, or NaN sanitization:
//
//   - 2x Kaiser (23-tap, beta 7.5) halfband upsampler/decimator around
//     AmpRig::ProcessAmp whenever hostRate < 88.2 kHz (1x above).
//   - 10 ms (configurable) continuous control smoothing (per-sample for bass
//     biquad tone stacks, every 16 samples for tube HotRod circuits so
//     moving pots never clicks or overworks circuit refactorization).
//   - Glitch-free bypass crossfade (10 ms) with optional warmup silence and
//     zero CPU when bypassed.
//   - Non-finite input and parameter sanitization.
//   - Optional per-cabinet nominal output normalization (for bass cabinets
//     calibrated to nominal DI level) alongside caller input/output scales.
//
// Large (~300 KB inside AmpRig): allocate on the heap once at setup; zero
// heap allocations or libm calls after Prepare().

#include "ProtocodusDSP/Filters/OnePole.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Oversampling/LinearPhaseHalfband.h"
#include "ProtocodusDSP/Reverbs/LongCaptureRoom.h"
#include "ProtocodusDSP/Rigs/AmpRig.h"

#include <array>
#include <memory>

namespace protocodus::dsp::rigs {

struct AmpStageConfig
{
    double ampVoltsPerInput = 1.0;
    double outputVoltsPerPascal = 1.0;
    bool useCabinetNormalization = false;
    double warmSeconds = 0.08;
    double fadeSeconds = 0.01;
    double controlSmoothSeconds = 0.010;
    double directOutPerSpeakerVolt = 0.08;
    double directCabinetVoltsPerInput = 2.0;
    bool fastPowerAmp = false;
    bool hybridPowerAmpRate = false;
    bool adaptiveLeadPreamp = false;
    bool useCaptureRoom = false;
};

struct AmpStageSettings
{
    bool on = false;
    bool cabinetOn = false;
    Amp amp = Amp::HotRod;
    AmpControls controls {};
    Cabinet cabinet = Cabinet::OpenCombo;
    std::array<MicPlacement, 2> mics {
        {{true, 5, 0.03, 0.03, 0.0, 1.0, -1.0, false}, {true, 6, 0.0, 0.15, 0.0, 1.0, 1.0, false}}};
    double room = 1.0;

    // Requested oversampling factor:
    //   0 = Auto (2x below 88.2 kHz, 1x at/above — default for legacy callers)
    //   1 = 1x (no oversampling, 0 samples latency)
    //   2 = 2x (up to 384 kHz internal, 11 host samples latency)
    //   4 = 4x (up to 384 kHz internal, 15 host samples latency)
    int oversampling = 0;

    bool operator==(const AmpStageSettings& o) const noexcept
    {
        auto sameMic = [](const MicPlacement& a, const MicPlacement& b) noexcept {
            return a.on == b.on && a.type == b.type && a.position == b.position && a.distance == b.distance
                && a.angle == b.angle && a.volume == b.volume && a.pan == b.pan && a.phaseInvert == b.phaseInvert;
        };
        return on == o.on && cabinetOn == o.cabinetOn && amp == o.amp && controls.channel == o.controls.channel
            && controls.gain == o.controls.gain && controls.bass == o.controls.bass && controls.middle == o.controls.middle
            && controls.treble == o.controls.treble && controls.presence == o.controls.presence
            && controls.master == o.controls.master && controls.contour == o.controls.contour
            && cabinet == o.cabinet && sameMic(mics[0], o.mics[0]) && sameMic(mics[1], o.mics[1]) && room == o.room
            && oversampling == o.oversampling;
    }
};

class AmpStage
{
public:
    static int ResolveOversampling(int requested, double hostRate) noexcept
    {
        if (requested <= 0)
            return hostRate < 88200.0 ? 2 : 1;
        if (requested <= 1)
            return 1;
        if (requested == 2)
            return (hostRate * 2.0 <= 384000.0) ? 2 : 1;
        if (hostRate * 4.0 <= 384000.0)
            return 4;
        if (hostRate * 2.0 <= 384000.0)
            return 2;
        return 1;
    }

    static int OversamplingDelaySamples(int effectiveFactor) noexcept
    {
        if (effectiveFactor == 2)
            return KaiserHalfband2x::kSpan;
        if (effectiveFactor == 4)
            return KaiserHalfband2x::kSpan + (KaiserHalfband2xStage2::kSpan + 1) / 2;
        return 0;
    }

    void Prepare(double hostRate, const AmpStageConfig& cfg = {}) noexcept
    {
        config = cfg;
        rate = math::Clamp(hostRate, 8000.0, 384000.0);
        factor = ResolveOversampling(current.oversampling, rate);
        if (config.useCaptureRoom)
        {
            if (!captureRoom)
                captureRoom = std::make_unique<reverbs::LongCaptureRoom>();
            captureRoom->Prepare(rate);
        }
        else
        {
            captureRoom.reset();
        }
        roomSendHpf.Set(180.0, rate);
        roomSendLpf.Set(4200.0, rate);
        PrepareRig();
        up.Design();
        down.Design();
        downDirect.Design();
        up2.Design();
        down2.Design();
        downDirect2.Design();
        delay2xVel = 0.0;
        delay2xDirect = 0.0;
        mixStep = 1.0 / (math::Max(config.fadeSeconds, 1.0e-4) * rate);
        warmSamples = static_cast<int>(math::Max(config.warmSeconds, 0.0) * rate);
        const double tauSamples = math::Max(config.controlSmoothSeconds, 1.0e-4) * rate;
        controlCoeff1 = 1.0 - math::Exp(-1.0 / tauSamples);
        controlCoeff16 = 1.0 - math::Exp(-static_cast<double>(kControlStepSamples) / tauSamples);
        controlCountdown = 0;
        controlsMoving = false;
        fresh = true;
        Apply(true);
        Reset();
    }

    void Reset() noexcept
    {
        ClearResamplers();
        rig.Reset();
        lastPreampFactor = EffectivePreampFactor(rig.ActiveAmp());
        ampMix = 0.0;
        cabMix = 0.0;
        cabScaleCurrent = TargetCabScale();
        warm = current.on ? warmSamples : 0;
        ResetCaptureRoomState();
        SyncControls();
    }

    void SetSettings(const AmpStageSettings& s) noexcept
    {
        const bool wasBypassed = !Engaged();
        const AmpStageSettings clean = Sanitize(s);
        const int newFactor = ResolveOversampling(clean.oversampling, rate);
        const bool factorChanged = newFactor != factor;
        const bool ampWaking = clean.on && !current.on && ampMix == 0.0;
        const bool cabWaking = clean.cabinetOn && !current.cabinetOn && cabMix == 0.0;
        current = clean;
        if (factorChanged)
        {
            factor = newFactor;
            ClearResamplers();
            PrepareRig();
            warm = clean.on ? warmSamples : 0;
            fresh = true;
        }
        else if (ampWaking)
        {
            warm = warmSamples;
            ClearResamplers();
            rig.ResetAmp();
        }
        if (cabWaking && !factorChanged)
        {
            rig.ClearRoom();
            ResetCaptureRoomState();
        }
        Apply(wasBypassed || factorChanged);
        if (factorChanged)
            lastPreampFactor = EffectivePreampFactor(rig.ActiveAmp());
    }

    const AmpStageSettings& Settings() const noexcept { return current; }
    bool Engaged() const noexcept { return current.on || current.cabinetOn || ampMix > 0.0 || cabMix > 0.0; }
    int DelaySamples() const noexcept
    {
        return (current.on || ampMix > 0.0) ? OversamplingDelaySamples(EffectivePreampFactor(current.amp)) : 0;
    }

    AmpRig& Rig() noexcept { return rig; }
    const AmpRig& Rig() const noexcept { return rig; }

    // `input` may alias `left`. Non-finite inputs are sanitized to 0.
    void Process(const float* input, float* left, float* right, int samples) noexcept
    {
        if (!input || !left || !right || samples <= 0)
            return;
        if (!Engaged())
        {
            if (controlsMoving)
                SyncControls();
            for (int i = 0; i < samples; ++i)
            {
                const float v = math::IsFinite(input[i]) ? input[i] : 0.0f;
                left[i] = v;
                right[i] = v;
            }
            return;
        }
        for (int i = 0; i < samples; ++i)
        {
            const bool runAmp = current.on || ampMix > 0.0;
            const bool runCab = current.cabinetOn || cabMix > 0.0;
            if (runAmp && controlsMoving)
            {
                if (controlCountdown <= 0)
                {
                    StepControls(controlCoeff16);
                    controlCountdown = kControlStepSamples;
                }
                --controlCountdown;
            }
            const float dryF = math::IsFinite(input[i]) ? input[i] : 0.0f;
            const double dry = static_cast<double>(dryF);

            double ampVelocity = 0.0;
            double ampDirect = 0.0;
            if (runAmp)
            {
                const double ampIn = config.ampVoltsPerInput * dry;
                const Amp activeAmp = rig.ActiveAmp();
                const int preampFactor = EffectivePreampFactor(activeAmp);
                if (preampFactor != lastPreampFactor)
                {
                    ClearResamplers();
                    lastPreampFactor = preampFactor;
                }
                if (config.hybridPowerAmpRate && IsGuitarAmp(activeAmp))
                {
                    double drive = ampIn;
                    double preampAmps = 0.0;
                    if (preampFactor == 4)
                    {
                        double mid0 = 0.0, mid1 = 0.0;
                        up.Upsample(ampIn, mid0, mid1);
                        double q0 = 0.0, q1 = 0.0, q2 = 0.0, q3 = 0.0;
                        up2.Upsample(mid0, q0, q1);
                        up2.Upsample(mid1, q2, q3);
                        double i0 = 0.0, i1 = 0.0, i2 = 0.0, i3 = 0.0;
                        const double d0 = rig.ProcessPreamp(q0, &i0);
                        const double d1 = rig.ProcessPreamp(q1, &i1);
                        const double d2 = rig.ProcessPreamp(q2, &i2);
                        const double d3 = rig.ProcessPreamp(q3, &i3);
                        const double s0 = down2.Decimate(d0, d1);
                        const double s1 = down2.Decimate(d2, d3);
                        drive = down.Decimate(delay2xVel, s0);
                        delay2xVel = s1;
                        preampAmps = 0.25 * (i0 + i1 + i2 + i3);
                    }
                    else if (preampFactor == 2)
                    {
                        double first = 0.0, second = 0.0;
                        up.Upsample(ampIn, first, second);
                        double i0 = 0.0, i1 = 0.0;
                        const double d0 = rig.ProcessPreamp(first, &i0);
                        const double d1 = rig.ProcessPreamp(second, &i1);
                        drive = down.Decimate(d0, d1);
                        preampAmps = 0.5 * (i0 + i1);
                    }
                    else
                    {
                        drive = rig.ProcessPreamp(ampIn, &preampAmps);
                    }
                    ampVelocity = rig.ProcessPowerAmp(drive, preampAmps, &ampDirect);
                }
                else if (preampFactor == 4)
                {
                    double mid0 = 0.0, mid1 = 0.0;
                    up.Upsample(ampIn, mid0, mid1);
                    double q0 = 0.0, q1 = 0.0, q2 = 0.0, q3 = 0.0;
                    up2.Upsample(mid0, q0, q1);
                    up2.Upsample(mid1, q2, q3);
                    double d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
                    const double v0 = rig.ProcessAmp(q0, &d0);
                    const double v1 = rig.ProcessAmp(q1, &d1);
                    const double v2 = rig.ProcessAmp(q2, &d2);
                    const double v3 = rig.ProcessAmp(q3, &d3);
                    const double s0 = down2.Decimate(v0, v1);
                    const double s1 = down2.Decimate(v2, v3);
                    ampVelocity = down.Decimate(delay2xVel, s0);
                    delay2xVel = s1;
                    const double ds0 = downDirect2.Decimate(d0, d1);
                    const double ds1 = downDirect2.Decimate(d2, d3);
                    if (cabMix >= 1.0 && ampMix >= 1.0)
                    {
                        downDirect.Push(delay2xDirect);
                        downDirect.Push(ds0);
                    }
                    else
                    {
                        ampDirect = downDirect.Decimate(delay2xDirect, ds0);
                    }
                    delay2xDirect = ds1;
                }
                else if (preampFactor == 2)
                {
                    double first = 0.0, second = 0.0;
                    up.Upsample(ampIn, first, second);
                    double d0 = 0.0, d1 = 0.0;
                    const double v0 = rig.ProcessAmp(first, &d0);
                    const double v1 = rig.ProcessAmp(second, &d1);
                    ampVelocity = down.Decimate(v0, v1);
                    if (cabMix >= 1.0 && ampMix >= 1.0)
                    {
                        downDirect.Push(d0);
                        downDirect.Push(d1);
                    }
                    else
                    {
                        ampDirect = downDirect.Decimate(d0, d1);
                    }
                }
                else
                {
                    ampVelocity = rig.ProcessAmp(ampIn, &ampDirect);
                }
            }

            if (warm > 0 && current.on)
                --warm;
            else
                ampMix = current.on ? math::Min(ampMix + mixStep, 1.0) : math::Max(ampMix - mixStep, 0.0);

            cabMix = current.cabinetOn ? math::Min(cabMix + mixStep, 1.0) : math::Max(cabMix - mixStep, 0.0);

            double wetL = 0.0, wetR = 0.0;
            if (runCab)
            {
                double velocity = ampVelocity;
                if (ampMix < 1.0)
                {
                    const double directVel =
                        rig.ProcessDirectCabinet(config.directCabinetVoltsPerInput * dry, !runAmp);
                    velocity = directVel + ampMix * (ampVelocity - directVel);
                }
                double l = 0.0, r = 0.0;
                rig.Process(velocity, l, r);
                const double targetCabScale = TargetCabScale();
                if (cabScaleCurrent != targetCabScale)
                {
                    const double step = 12.0 * mixStep;
                    cabScaleCurrent = targetCabScale > cabScaleCurrent
                                          ? math::Min(cabScaleCurrent + step, targetCabScale)
                                          : math::Max(cabScaleCurrent - step, targetCabScale);
                }
                const double scale = config.outputVoltsPerPascal * cabScaleCurrent;
                wetL = scale * l;
                wetR = scale * r;
                if (config.useCaptureRoom && captureRoom)
                {
                    const double targetRoom = current.room;
                    const double returnTarget = targetRoom > 0.0 ? 1.0 : 0.0;
                    const bool roomWaking = roomReturnMix == 0.0 && returnTarget > 0.0;
                    roomAmount = targetRoom > roomAmount ? math::Min(roomAmount + mixStep, targetRoom)
                                                         : math::Max(roomAmount - mixStep, targetRoom);
                    roomReturnMix = returnTarget > roomReturnMix ? math::Min(roomReturnMix + mixStep, returnTarget)
                                                                 : math::Max(roomReturnMix - mixStep, returnTarget);
                    if (roomWaking)
                    {
                        captureRoom->Reset();
                        roomSendHpf.Reset();
                        roomSendLpf.Reset();
                    }
                    if (roomAmount > 0.0 || roomReturnMix > 0.0)
                    {
                        if (roomAmount != roomSendFor)
                        {
                            roomSendFor = roomAmount;
                            roomSendGain = roomAmount > 0.0 ? 0.79432823 * math::Pow(roomAmount, 1.66) : 0.0;
                        }
                        const double midIn = roomSendGain * 0.5 * (wetL + wetR);
                        const double send = roomSendHpf.High(roomSendLpf.Low(midIn));
                        double revL = 0.0, revR = 0.0;
                        captureRoom->Process(send, revL, revR);
                        const double revScale = roomReturnMix * kCaptureRoomTrim;
                        double l0 = 0.0, r0 = 0.0, l1 = 0.0, r1 = 0.0;
                        rig.MicRoutingGains(0, l0, r0);
                        rig.MicRoutingGains(1, l1, r1);
                        wetL += revScale * (l0 * revL + l1 * revR);
                        wetR += revScale * (r0 * revL + r1 * revR);
                    }
                }
            }

            if (cabMix >= 1.0 && ampMix >= 1.0)
            {
                left[i] = static_cast<float>(wetL);
                right[i] = static_cast<float>(wetR);
            }
            else
            {
                const double directSig = dry + ampMix * (config.directOutPerSpeakerVolt * ampDirect - dry);
                if (!runCab)
                {
                    left[i] = static_cast<float>(directSig);
                    right[i] = static_cast<float>(directSig);
                }
                else
                {
                    left[i] = static_cast<float>(directSig + cabMix * (wetL - directSig));
                    right[i] = static_cast<float>(directSig + cabMix * (wetR - directSig));
                }
            }
        }
    }

private:
    static constexpr int kControlStepSamples = 16;
    static constexpr double kCaptureRoomTrim = 0.55;

    using KaiserHalfband2x = oversampling::KaiserHalfband2x<6>;
    using KaiserHalfband2xStage2 = oversampling::KaiserHalfband2x<4>;

    void ResetCaptureRoomState() noexcept
    {
        if (captureRoom)
            captureRoom->Reset();
        roomSendHpf.Reset();
        roomSendLpf.Reset();
        roomAmount = current.room;
        roomReturnMix = (config.useCaptureRoom && current.room > 0.0) ? 1.0 : 0.0;
        roomSendFor = -1.0;
        roomSendGain = 0.0;
    }

    static bool IsGuitarAmp(Amp a) noexcept
    {
        return a == Amp::HotRod || a == Amp::BritishCrunch || a == Amp::CaliforniaLead;
    }

    bool AdaptiveLeadActive() const noexcept
    {
        return config.hybridPowerAmpRate && config.adaptiveLeadPreamp && factor == 1 && rate < 88200.0;
    }

    int EffectivePreampFactor(Amp a) const noexcept
    {
        if (IsGuitarAmp(a) && AdaptiveLeadActive())
            return (a == Amp::CaliforniaLead) ? 2 : 1;
        return factor;
    }

    void ClearResamplers() noexcept
    {
        up.Clear();
        down.Clear();
        downDirect.Clear();
        up2.Clear();
        down2.Clear();
        downDirect2.Clear();
        delay2xVel = 0.0;
        delay2xDirect = 0.0;
    }

    void PrepareRig() noexcept
    {
        AmpRigOptions opts;
        opts.guitarPowerAmpMode = config.fastPowerAmp ? amps::PowerAmpMode::FastImplicit
                                                      : amps::PowerAmpMode::FullCircuit;
        opts.powerAmpAtRoomRate = config.hybridPowerAmpRate;
        opts.adaptiveLeadOnlyPreamp = AdaptiveLeadActive();
        const int maxFactor = AdaptiveLeadActive() ? 2 : factor;
        rig.Prepare(static_cast<double>(maxFactor) * rate, rate, opts);
    }

    static double CleanUnit(double v, double fallback) noexcept
    {
        return math::IsFinite(v) ? math::Clamp(v, 0.0, 1.0) : fallback;
    }

    static AmpStageSettings Sanitize(const AmpStageSettings& s) noexcept
    {
        AmpStageSettings out = s;
        const int ampIdx = static_cast<int>(s.amp);
        out.amp = (ampIdx >= 0 && ampIdx <= static_cast<int>(Amp::CaliforniaLead)) ? s.amp : Amp::HotRod;
        const int cabIdx = static_cast<int>(s.cabinet);
        out.cabinet = (cabIdx >= 0 && cabIdx <= static_cast<int>(Cabinet::Bass410)) ? s.cabinet : Cabinet::OpenCombo;
        out.controls.channel = math::Clamp(s.controls.channel, 0, 2);
        out.controls.gain = CleanUnit(s.controls.gain, 0.5);
        out.controls.bass = CleanUnit(s.controls.bass, 0.5);
        out.controls.middle = CleanUnit(s.controls.middle, 0.5);
        out.controls.treble = CleanUnit(s.controls.treble, 0.5);
        out.controls.presence = CleanUnit(s.controls.presence, 0.5);
        out.controls.master = CleanUnit(s.controls.master, 0.5);
        out.controls.contour = CleanUnit(s.controls.contour, 0.5);
        out.room = CleanUnit(s.room, 1.0);
        out.oversampling = (s.oversampling <= 0) ? 0
                         : (s.oversampling == 1 ? 1
                         : (s.oversampling == 2 ? 2 : 4));
        for (std::size_t side = 0; side < 2; ++side)
        {
            auto& m = out.mics[side];
            m.type = math::Clamp(m.type, 0, kMicrophoneTypes - 1);
            m.position = math::IsFinite(m.position) ? math::Clamp(m.position, 0.0, 0.15) : 0.0;
            m.distance = math::IsFinite(m.distance) ? math::Clamp(m.distance, 0.01, 1.0) : 0.03;
            m.angle = math::IsFinite(m.angle) ? math::Clamp(m.angle, 0.0, math::kHalfPi) : 0.0;
            m.volume = math::IsFinite(m.volume) ? math::Clamp(m.volume, 0.0, 2.0) : 1.0;
            m.pan = math::IsFinite(m.pan) ? math::Clamp(m.pan, -1.0, 1.0) : 0.0;
        }
        return out;
    }

    double TargetCabScale() const noexcept
    {
        return config.useCabinetNormalization ? AmpRig::NominalCabinetScale(rig.ActiveAmp(), rig.ActiveCabinet()) : 1.0;
    }

    static bool SameKnobs(const AmpControls& a, const AmpControls& b) noexcept
    {
        return a.gain == b.gain && a.bass == b.bass && a.middle == b.middle && a.treble == b.treble
            && a.presence == b.presence && a.master == b.master && a.contour == b.contour;
    }

    static bool SameControls(const AmpControls& a, const AmpControls& b) noexcept
    {
        return a.channel == b.channel && SameKnobs(a, b);
    }

    static bool SameMic(const MicPlacement& a, const MicPlacement& b) noexcept
    {
        return a.on == b.on && a.type == b.type && a.position == b.position && a.distance == b.distance
            && a.angle == b.angle && a.volume == b.volume && a.pan == b.pan && a.phaseInvert == b.phaseInvert;
    }

    void SyncControls() noexcept
    {
        slewedControls = current.controls;
        controlsMoving = false;
        controlCountdown = 0;
        if (applied.amp != current.amp || !SameControls(slewedControls, applied.controls))
        {
            rig.SetAmp(current.amp, slewedControls);
            applied.amp = current.amp;
            applied.controls = slewedControls;
        }
    }

    void StepControls(double coeff) noexcept
    {
        const auto advance = [coeff](double& value, double target) noexcept {
            value += coeff * (target - value);
            if (math::Abs(target - value) < 1.0e-5)
                value = target;
        };
        slewedControls.channel = current.controls.channel;
        advance(slewedControls.gain, current.controls.gain);
        advance(slewedControls.bass, current.controls.bass);
        advance(slewedControls.middle, current.controls.middle);
        advance(slewedControls.treble, current.controls.treble);
        advance(slewedControls.presence, current.controls.presence);
        advance(slewedControls.master, current.controls.master);
        advance(slewedControls.contour, current.controls.contour);
        controlsMoving = !SameControls(slewedControls, current.controls);
        if (applied.amp != current.amp || !SameControls(slewedControls, applied.controls))
        {
            rig.SetAmp(current.amp, slewedControls);
            applied.amp = current.amp;
            applied.controls = slewedControls;
        }
    }

    void Apply(bool snap) noexcept
    {
        if (fresh || snap || !Engaged())
        {
            slewedControls = current.controls;
            controlsMoving = false;
            controlCountdown = 0;
            rig.SnapState(current.amp, slewedControls, current.cabinet);
            for (int side = 0; side < 2; ++side)
            {
                const auto idx = static_cast<std::size_t>(side);
                if (fresh || !SameMic(current.mics[idx], applied.mics[idx]))
                    rig.SetMicrophone(side, current.mics[idx]);
            }
            if (fresh || current.room != applied.room)
            {
                rig.SetRoom(config.useCaptureRoom ? 0.0 : current.room);
                ResetCaptureRoomState();
            }
            rig.SnapMicrophones();
            cabScaleCurrent = TargetCabScale();
            applied = current;
            fresh = false;
            return;
        }

        if (current.amp != applied.amp || current.controls.channel != applied.controls.channel)
        {
            slewedControls = current.controls;
            controlsMoving = false;
            controlCountdown = 0;
            rig.SetAmp(current.amp, slewedControls);
            applied.amp = current.amp;
            applied.controls = slewedControls;
        }
        else if (!SameKnobs(current.controls, slewedControls))
        {
            controlsMoving = true;
        }

        if (current.cabinet != applied.cabinet)
            rig.SetCabinet(current.cabinet);
        for (int side = 0; side < 2; ++side)
        {
            const auto idx = static_cast<std::size_t>(side);
            if (!SameMic(current.mics[idx], applied.mics[idx]))
                rig.SetMicrophone(side, current.mics[idx]);
        }
        if (current.room != applied.room)
            rig.SetRoom(config.useCaptureRoom ? 0.0 : current.room);

        const Amp savedAmp = applied.amp;
        const AmpControls savedControls = applied.controls;
        applied = current;
        applied.amp = savedAmp;
        applied.controls = savedControls;
    }

    AmpStageConfig config {};
    double rate = 48000.0;
    AmpRig rig;
    std::unique_ptr<reverbs::LongCaptureRoom> captureRoom;
    filters::OnePole roomSendHpf, roomSendLpf;
    double roomAmount = 1.0, roomReturnMix = 0.0;
    double roomSendFor = -1.0, roomSendGain = 0.0;
    AmpStageSettings current {}, applied {};
    AmpControls slewedControls {};
    bool fresh = true;
    bool controlsMoving = false;
    KaiserHalfband2x up, down, downDirect;
    KaiserHalfband2xStage2 up2, down2, downDirect2;
    double delay2xVel = 0.0, delay2xDirect = 0.0;
    int factor = 2;
    int lastPreampFactor = 2;
    int controlCountdown = 0;
    double controlCoeff1 = 1.0, controlCoeff16 = 1.0;
    double ampMix = 0.0, cabMix = 0.0, mixStep = 0.0;
    double cabScaleCurrent = 1.0;
    int warm = 0, warmSamples = 0;
};

} // namespace protocodus::dsp::rigs
