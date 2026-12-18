#pragma once

// Host-rate stereo wrapper around Rigs/AmpRig.h, shared by instruments so no
// product carries its own halfband, control smoothing, warmup, bypass
// crossfade, or NaN sanitization:
//
//   - Selectable 1x/2x/4x Kaiser halfband oversampling (plus adaptive lead mode).
//   - 10 ms (configurable) continuous control smoothing (per-sample for bass
//     biquad tone stacks, every 16 samples for tube circuits so moving pots
//     never clicks or overworks circuit refactorization).
//   - Glitch-free bypass crossfade (10 ms) with optional warmup silence and
//     zero CPU when bypassed.
//   - Amp and cabinet mix: each section's share of its dry and wet signals,
//     with the dry signal's polarity switchable and, past an oversampled
//     amp, delayed to line up with the amp.
//   - Optional pre-cabinet physical 3-spring guitar reverb (`useSpringReverb`),
//     voiced studio/hall DiffuseRoom capture (`useCaptureRoom`), single-mic
//     automatic mono centering (`monoSingleMic`), and true dual-mono two-rig
//     processing (`enableDualMono` + `ProcessDual`) with opposite-side room bleed.
//   - Non-finite input and parameter sanitization.
//   - Optional per-cabinet nominal output normalization (for bass cabinets
//     calibrated to nominal DI level) alongside caller input/output scales.
//
// Large: allocate on the heap once at setup; zero heap allocations or libm
// calls after Prepare().

#include "ProtocodusDSP/Control/Smoother.h"
#include "ProtocodusDSP/Filters/OnePole.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Oversampling/LinearPhaseHalfband.h"
#include "ProtocodusDSP/Reverbs/Room.h"
#include "ProtocodusDSP/Reverbs/SpringReverb.h"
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
    bool useSpringReverb = false;
    bool enableDualMono = false;
    bool monoSingleMic = false;
    bool buildBassAmps = true;
    bool bassEq = false;
};

// Output gains are independent of drive. The amp power switch selects the
// cabinet source, so a zero direct level can still feed a driven cabinet.
struct AmpOutputMixer
{
    bool enabled = false;
    double di = 1.0;
    double amp = 1.0;
    double cab = 1.0;
    bool followChain = false;

    bool operator==(const AmpOutputMixer& o) const noexcept
    {
        return enabled == o.enabled && di == o.di && amp == o.amp && cab == o.cab
            && followChain == o.followChain;
    }
};

// Optional input taps, in the same units as the DI. The caller aligns
// the post-amp cabinet send with DelaySamples().
struct AmpSends
{
    const float* amp = nullptr;
    const float* cab = nullptr;

    double Amp(int i) const noexcept
    {
        return (amp && math::IsFinite(amp[i])) ? static_cast<double>(math::Clamp(amp[i], -1000.0f, 1000.0f)) : 0.0;
    }
    double Cab(int i) const noexcept
    {
        return (cab && math::IsFinite(cab[i])) ? static_cast<double>(math::Clamp(cab[i], -1000.0f, 1000.0f)) : 0.0;
    }
};

// Host-owned, optional recording buffers. They must be distinct from the main
// buffers (which may alias the input). Record a stage once, before its mixer
// trim and master gain. Preserve the power/bypass fade on the wet branches.
struct StereoTap
{
    float* left = nullptr;
    float* right = nullptr;
    explicit operator bool() const noexcept { return left || right; }
    StereoTap Offset(int n) const noexcept { return {left ? left + n : nullptr, right ? right + n : nullptr}; }
    void Write(int i, double l, double r) const noexcept
    {
        if (left) left[i] = static_cast<float>(l);
        if (right) right[i] = static_cast<float>(r);
    }
};

struct AmpTaps
{
    StereoTap di, amp, cab;
    AmpTaps Offset(int n) const noexcept { return {di.Offset(n), amp.Offset(n), cab.Offset(n)}; }
    void Bypass(int i, double l, double r) const noexcept
    {
        di.Write(i, l, r);
        amp.Write(i, 0.0, 0.0);
        cab.Write(i, 0.0, 0.0);
    }
};

// Positions are linear in dB. The centre detent is exactly flat.
struct ToneSettings
{
    double low = 0.5, high = 0.5;
    bool operator==(const ToneSettings& other) const noexcept
    {
        return low == other.low && high == other.high;
    }
};

// Two inverting, buffered active RC sections in series, with ideal op amps.
// The first shapes bass, the second treble. Their inversions cancel.
// The amp feeds its normal preamp and tone stack. The mic pair feeds a
// separate stereo circuit after the room return, before the cab fader.
class RigToneCircuit
{
public:
    void Prepare(double rate, bool bass, bool mic) noexcept
    {
        const double safeRate = (math::IsFinite(rate) && rate > 0.0)
            ? math::Clamp(rate, 8000.0, 1536000.0)
            : 48000.0;
        lowScale = 2.0 * safeRate * (bass ? (mic ? 120e-9 : 100e-9) : (mic ? 68e-9 : 56e-9));
        highScale = 2.0 * safeRate * (bass ? (mic ? 2.7e-9 : 3.3e-9) : (mic ? 1.5e-9 : 2.2e-9));
        rampSamples = math::RoundToInt(0.008 * safeRate);
        Reset({});
    }

    void Reset(ToneSettings knobs) noexcept
    {
        left = {};
        right = {};
        Set(knobs, true);
    }

    void ResetRight() noexcept { right = {}; }

    void Set(ToneSettings knobs, bool snap = false) noexcept
    {
        knobs.low = math::IsFinite(knobs.low) ? math::Clamp(knobs.low, 0.0, 1.0) : 0.5;
        knobs.high = math::IsFinite(knobs.high) ? math::Clamp(knobs.high, 0.0, 1.0) : 0.5;
        if (!snap && knobs == current)
            return;
        current = knobs;
        // Low: equal capacitors across the input and feedback arms of a
        // 10k pot with 10k end stops. Zf/Zi = (1/Ri + sC)/(1/Rf + sC).
        const double lowGain = Gain(knobs.low);
        const double rf = 30000.0 * lowGain / (1.0 + lowGain);
        // High: equal 30k input and feedback resistors. A 20k pot with
        // 10k stops spans input to output. Its wiper goes via C to virtual
        // earth. With a = Ri/(Ri+Rf), the pole uses Rp + 30k*a, the zero
        // Rp + 30k*(1-a), where Rp = Ri || Rf. Solve for the pot position
        // giving the requested asymptotic gain.
        const double highGain = Gain(knobs.high);
        const double b = (highGain - 1.0) / (highGain + 1.0);
        const double a = 0.5 - 5.0 * b / (3.0 + math::Sqrt(9.0 + 40.0 * b * b));
        const double rp = 40000.0 * a * (1.0 - a);
        // Bilinear transform: TPT integrator step = 1/(1 + 2*fs*RC).
        // Slew the two pole positions and gains without clearing history.
        const int n = snap ? 0 : rampSamples;
        lowStep.Aim(1.0 / (1.0 + lowScale * rf), n);
        highStep.Aim(1.0 / (1.0 + highScale * (rp + 30000.0 * a)), n);
        lowDelta.Aim(lowGain - 1.0, n);
        highDelta.Aim(highGain - 1.0, n);
    }

    double Mono(double input) noexcept
    {
        Advance();
        return Filter(input, left);
    }

    void Stereo(double& l, double& r) noexcept
    {
        Advance();
        l = Filter(l, left);
        r = Filter(r, right);
    }

private:
    struct History { double low = 0.0, high = 0.0; };
    History left, right;
    ToneSettings current {};
    control::LinearRamp lowStep, highStep, lowDelta, highDelta;
    double lowScale = 0.0, highScale = 0.0;
    int rampSamples = 0;

    static double Gain(double position) noexcept
    {
        return position == 0.5 ? 1.0 : math::Exp10((position - 0.5) * 0.6);
    }

    void Advance() noexcept
    {
        if (lowStep.Settled())
            return;
        lowStep.Next();
        highStep.Next();
        lowDelta.Next();
        highDelta.Next();
    }

    double Filter(double x, History& h) const noexcept
    {
        // Keep the capacitor states warm even at unity. A zero delta
        // passes the original sample exactly, including legacy patches.
        const double y = x + lowDelta.value * filters::OnePole::StepLow(x, lowStep.value, h.low);
        return y + highDelta.value * filters::OnePole::StepHigh(y, highStep.value, h.high);
    }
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

    double spring = 0.0;
    bool doubleMode = false;

    // Each section's share of the signal while it is on, 0 to 1; the rest is
    // its dry signal. The amp's dry signal is the instrument, straight into
    // the cabinet (or out, with the cabinet off); the cabinet's is what feeds
    // it, straight out. At 1 the section is all wet, as with no mix at all.
    double ampBlend = 1.0;
    double cabBlend = 1.0;
    // Inverts a section's dry signal while the section is on, for a blend
    // whose two parts cancel.
    bool ampDryInvert = false;
    bool cabDryInvert = false;
    AmpOutputMixer mixer {};
    ToneSettings inputEq {}, cabEq {};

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
            && oversampling == o.oversampling && spring == o.spring && doubleMode == o.doubleMode
            && ampBlend == o.ampBlend && cabBlend == o.cabBlend && ampDryInvert == o.ampDryInvert
            && cabDryInvert == o.cabDryInvert && mixer == o.mixer
            && inputEq == o.inputEq && cabEq == o.cabEq;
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

    static reverbs::DiffuseRoomConfig StudioRoom() noexcept
    {
        reverbs::DiffuseRoomConfig roomCfg;
        roomCfg.rt60 = 0.825;
        roomCfg.trebleShare = 0.250;
        roomCfg.width = 0.72;
        roomCfg.earlyCornerHz = 2000.0;
        roomCfg.lateCornerHz = 3000.0;
        roomCfg.diffuserGain = 0.7;
        roomCfg.earCoherenceHz = 220.0;
        roomCfg.useMultiAnchor = false;
        roomCfg.scatterDepth = 0.0;
        return roomCfg;
    }

    void Prepare(double hostRate, const AmpStageConfig& cfg = {}) noexcept
    {
        config = cfg;
        // Delay taps and warm-up lengths are converted to integer indices.
        // Clamp alone lets NaN reach those conversions.
        rate = math::IsFinite(hostRate) && hostRate > 0.0 ? math::Clamp(hostRate, 8000.0, 384000.0) : 48000.0;
        factor = ResolveOversampling(current.oversampling, rate);

        if (config.useCaptureRoom)
        {
            captureRoom.Prepare(rate, StudioRoom());
        }
        else
        {
            captureRoom.Release();
        }

        if (config.useSpringReverb)
            springReverb.Prepare(rate);
        else
            springReverb.Release();

        if (config.enableDualMono)
        {
            if (!dual)
                dual = std::make_unique<DualChannel>();
            if (config.useSpringReverb)
                dual->springReverb.Prepare(rate);
            else
                dual->springReverb.Release();
            dual->roomSendHpfR.Set(160.0, rate);
            dual->crossLpfL.Set(2000.0, rate);
            dual->crossLpfR.Set(2000.0, rate);
            dual->crossDelaySamples = math::Clamp(math::RoundToInt(0.0115 * rate), 1, kCrossRoomMaxDelay);
            dual->up.Design();
            dual->down.Design();
            dual->downDirect.Design();
            dual->up2.Design();
            dual->down2.Design();
            dual->downDirect2.Design();
        }
        else
        {
            dual.reset();
        }

        inputTone.Prepare(rate, config.bassEq, false);
        cabTone.Prepare(rate, config.bassEq, true);
        roomSendHpf.Set(160.0, rate);
        PrepareRig();
        up.Design();
        down.Design();
        downDirect.Design();
        up2.Design();
        down2.Design();
        downDirect2.Design();
        delay2xVel = 0.0;
        delay2xDirect = 0.0;
        const double fadeSec = math::IsFinite(config.fadeSeconds) ? math::Clamp(config.fadeSeconds, 1.0e-4, 10.0) : 0.01;
        const double warmSec = math::IsFinite(config.warmSeconds) ? math::Clamp(config.warmSeconds, 0.0, 10.0) : 0.08;
        const double smoothSec = math::IsFinite(config.controlSmoothSeconds) ? math::Clamp(config.controlSmoothSeconds, 1.0e-4, 10.0) : 0.01;
        mixStep = 1.0 / (fadeSec * rate);
        warmSamples = static_cast<int>(warmSec * rate);
        const double tauSamples = smoothSec * rate;
        controlCoeff1 = 1.0 - math::Exp(-1.0 / tauSamples);
        controlCoeff16 = 1.0 - math::Exp(-static_cast<double>(kControlStepSamples) / tauSamples);
        controlCountdown = 0;
        controlsMoving = false;
        fresh = true;
        Apply(true);
        Reset();
        // Pre-settle only the other reachable rates. The adaptive 1x
        // guitar path needs a distinct circuit even when Lead runs at 2x.
        const int maximum = ResolveOversampling(4, rate);
        for (int f = 1; f <= 4; f *= 2)
        {
            const bool needed = f != factor && f <= maximum;
            const auto opts = RigOptions(f);
            rig.PrepareAlternate(f, needed, opts);
            if (dual)
                dual->rig.PrepareAlternate(f, needed, opts);
        }
    }

    void Reset() noexcept
    {
        inputTone.Reset(current.inputEq);
        cabTone.Reset(current.cabEq);
        ClearResamplers();
        rig.Reset();
        if (dual)
        {
            dual->Reset();
            dual->lastPreampFactor = EffectivePreampFactor(dual->rig.ActiveAmp());
        }
        lastPreampFactor = EffectivePreampFactor(rig.ActiveAmp());
        ampMix = 0.0;
        coneMix = {};
        cabMix = 0.0;
        coneWake = 1.0;
        primeOutputs = true;
        ampBlendNow = current.ampBlend;
        cabBlendNow = current.cabBlend;
        ampDrySign = TargetAmpDrySign();
        cabDrySign = TargetCabDrySign();
        dryAlign.Reset(DryDelaySamples());
        if (dual)
            dual->dryAlign.Reset(DryDelaySamples());
        cabScaleCurrent = TargetCabScale();
        singleMicGain = TargetSingleMicGain();
        warm = current.on ? warmSamples : 0;
        ResetCaptureRoomState();
        ResetSpringState();
        SyncControls();
    }

    void SetSettings(const AmpStageSettings& s) noexcept
    {
        const bool wasBypassed = !Engaged();
        const AmpStageSettings clean = Sanitize(s);
        const int newFactor = ResolveOversampling(clean.oversampling, rate);
        if (!rig.built)
        {
            current = clean;
            return;
        }
        const bool factorChanged = newFactor != factor;
        const bool ampWaking = clean.on && !current.on && ampMix == 0.0;
        const bool cabWaking = clean.cabinetOn && !current.cabinetOn && cabMix == 0.0;
        const bool doubleWaking = clean.doubleMode && !current.doubleMode;
        if (clean.on != current.on && ampMix > 0.0 && ampMix < 1.0 && cabMix > 0.0)
            coneMix.Turn(clean.on ? 1.0 - ampMix : ampMix, mixStep);
        current = clean;
        if (ampWaking || factorChanged || primeOutputs)
            inputTone.Reset(clean.inputEq);
        else
            inputTone.Set(clean.inputEq);
        if (cabWaking || factorChanged || primeOutputs)
            cabTone.Reset(clean.cabEq);
        else
            cabTone.Set(clean.cabEq);
        if (factorChanged)
        {
            factor = newFactor;
            ClearResamplers();
            SelectRigRate();
            warm = clean.on ? warmSamples : 0;
            fresh = true;
        }
        else if (ampWaking)
        {
            warm = warmSamples;
            ClearResamplers();
            rig.ResetAmp();
            if (dual)
                dual->rig.ResetAmp();
        }
        if (cabWaking)
            coneWake = !wasBypassed && (AmpShare() > 0.0 || springAmount > 0.0) ? 0.0 : 1.0;
        if (cabWaking && !factorChanged)
        {
            rig.ClearRoom();
            if (dual)
            {
                dual->rig.ClearRoom();
                dual->ClearCross();
            }
            ResetCaptureRoomState();
        }
        if (doubleWaking && dual && !factorChanged)
        {
            inputTone.ResetRight();
            dual->ClearResamplers();
            dual->ClearCross();
            dual->springReverb.Reset();
            dual->rig.Reset();
            dual->dryAlign.Reset(DryDelaySamples());
        }
        if (wasBypassed && (clean.on || clean.cabinetOn) && !factorChanged)
            ResetSpringState();
        Apply(wasBypassed || factorChanged);
        if (wasBypassed || factorChanged)
        {
            lastPreampFactor = EffectivePreampFactor(rig.ActiveAmp());
            if (dual)
                dual->lastPreampFactor = EffectivePreampFactor(dual->rig.ActiveAmp());
        }
        else if (doubleWaking && dual)
        {
            dual->lastPreampFactor = EffectivePreampFactor(dual->rig.ActiveAmp());
        }
        dryAlign.Target(DryDelaySamples());
        if (dual)
            dual->dryAlign.Target(DryDelaySamples());
    }

    const AmpStageSettings& Settings() const noexcept { return current; }
    bool Engaged() const noexcept
    {
        return current.on || current.cabinetOn || ampMix > 0.0 || cabMix > 0.0 || ampDrySign != 1.0
            || cabDrySign != 1.0;
    }
    int DelaySamples() const noexcept
    {
        if (!current.on)
            return 0;
        const int ampFactor = EffectivePreampFactor(current.amp);
        const int osDelay = OversamplingDelaySamples(ampFactor);
        const int ampInternal = config.buildBassAmps ? AmpRig::AmpLatencySamples(current.amp) : 0;
        return osDelay + (ampInternal + ampFactor / 2) / ampFactor;
    }

    AmpRig& Rig() noexcept { return rig; }
    const AmpRig& Rig() const noexcept { return rig; }

    // `input` may alias `left`. Non-finite inputs are sanitized to 0.
    void Process(const float* input, float* left, float* right, int samples, AmpSends sends = {},
                 AmpTaps taps = {}) noexcept
    {
        if (!input || !left || !right || samples <= 0)
            return;
        if (!rig.built)
        {
            for (int i = 0; i < samples; ++i)
            {
                const float v = math::IsFinite(input[i]) ? input[i] : 0.0f;
                taps.Bypass(i, v, v);
                left[i] = right[i] = v;
            }
            return;
        }
        PrimeOutputs();
        if (!Engaged())
        {
            if (controlsMoving)
                SyncControls();
            for (int i = 0; i < samples; ++i)
            {
                const float v = math::IsFinite(input[i]) ? input[i] : 0.0f;
                taps.Bypass(i, v, v);
                // A short on/off gesture can end warm-up before the dry
                // tap has finished returning to zero delay.
                left[i] = right[i] = static_cast<float>(BypassGain() * dryAlign.Process(v, mixStep));
            }
            return;
        }
        for (int i = 0; i < samples; ++i)
        {
            const bool runAmp = current.on || ampMix > 0.0;
            const bool runCab = current.cabinetOn || cabMix > 0.0;
            StepControlsIfNeeded(runAmp);

            const float dryF = math::IsFinite(input[i]) ? math::Clamp(input[i], -kMaxStageInput, kMaxStageInput) : 0.0f;
            const double dry = static_cast<double>(dryF);
            taps.di.Write(i, dry, dry);
            const double aligned = dryAlign.Process(dry, mixStep);

            double ampVelocity = 0.0;
            double ampDirect = 0.0;
            if (runAmp)
                ProcessMonoAmpSample(rig, *this, inputTone.Mono(dry + sends.Amp(i)), !taps.amp && WetOnly(CabShare(), AmpShare()), ampVelocity, ampDirect);

            AdvanceMixes();
            AdvanceSpring();
            const double ampShare = AmpShare();
            const double cabShare = CabShare();
            const double ampDry = AmpDry(dry, aligned);

            double wetL = 0.0, wetR = 0.0;
            double springRev = 0.0;
            if (runCab)
            {
                const double levelMix = CabinetAmpMix();
                const double coneShare = levelMix * ampBlendNow;
                const double outScale = rig.OutputScale() * levelMix + (1.0 - levelMix);
                double velocity = ampVelocity;
                // Keep driving the cone with the full blend through the
                // cabinet bypass fade. Cutting its dry feed clicks.
                if (coneShare < 1.0)
                {
                    // At the amp's scale, ungated, so Master's gate takes the
                    // dry guitar to silence with the amp (AmpRig::DryBlendScale).
                    const double dryScale = rig.DryBlendScale() * levelMix + (1.0 - levelMix);
                    const double directVel =
                        rig.ProcessDirectCabinet(config.directCabinetVoltsPerInput * ampDry, !runAmp) / dryScale;
                    velocity = directVel + coneShare * (ampVelocity - directVel);
                }
                velocity += CabinetSend(rig, sends.Cab(i), levelMix);
                if (config.useSpringReverb)
                {
                    springRev = StepSpringVelocity(springReverb, velocity);
                    velocity += springMixGain * kSpringVelScale * springRev;
                }
                if (coneWake < 1.0)
                    velocity *= NextConeGain();
                double l = 0.0, r = 0.0;
                const double roomSend = rig.ProcessWithRoomSend(velocity, l, r);
                const double micGain = NextSingleMicGain();
                const double cabScale = NextCabScale() * outScale;
                const double scale = cabScale * micGain;
                wetL = scale * l;
                wetR = scale * r;
                if (config.useCaptureRoom)
                    ApplySingleCaptureRoom(cabScale * roomSend, wetL, wetR, micGain);
                cabTone.Stereo(wetL, wetR);
            }

            if (taps.cab)
                taps.cab.Write(i, wetL * cabMix, wetR * cabMix);
            const bool wetOnly = WetOnly(cabShare, ampShare);
            if (wetOnly && !taps.amp)
            {
                left[i] = static_cast<float>(wetL);
                right[i] = static_cast<float>(wetR);
            }
            else
            {
                double directAmpOut = rig.OutputScale() * config.directOutPerSpeakerVolt * ampDirect;
                if (runAmp && config.useSpringReverb)
                {
                    if (!runCab)
                        directAmpOut = ApplySpringToDirect(springReverb, directAmpOut);
                    else
                        directAmpOut += springMixGain * kSpringDirectScale * springRev;
                }
                if (taps.amp)
                    taps.amp.Write(i, directAmpOut * ampMix, directAmpOut * ampMix);
                left[i] = wetOnly ? static_cast<float>(wetL) : Output(aligned, ampDry, directAmpOut, wetL);
                right[i] = wetOnly ? static_cast<float>(wetR) : Output(aligned, ampDry, directAmpOut, wetR);
            }
        }
    }

    // Dual-mono processing for Double Mode: left/right inputs run through two
    // independent mono amp rigs and two opposite-side cabinets (Left Cab -> Left Mic,
    // Right Cab -> Right Mic) sharing the studio DiffuseRoom and cross-room bleed.
    // Falls back cleanly to Process(inL, outL, outR, samples) when dual is disabled.
    void ProcessDual(const float* inL, const float* inR, float* outL, float* outR, int samples,
                     AmpSends left = {}, AmpSends right = {}, AmpTaps taps = {}) noexcept
    {
        if (!inL || !inR || !outL || !outR || samples <= 0)
            return;
        if (!rig.built)
        {
            for (int i = 0; i < samples; ++i)
            {
                const float l = math::IsFinite(inL[i]) ? inL[i] : 0.0f;
                const float r = math::IsFinite(inR[i]) ? inR[i] : 0.0f;
                taps.Bypass(i, l, r);
                outL[i] = l;
                outR[i] = r;
            }
            return;
        }
        if (!dual)
        {
            Process(inL, outL, outR, samples, left, taps);
            return;
        }
        PrimeOutputs();
        if (!Engaged())
        {
            if (controlsMoving)
                SyncControls();
            for (int i = 0; i < samples; ++i)
            {
                const float l = math::IsFinite(inL[i]) ? inL[i] : 0.0f;
                const float r = math::IsFinite(inR[i]) ? inR[i] : 0.0f;
                taps.Bypass(i, l, r);
                const double gain = BypassGain();
                outL[i] = static_cast<float>(gain * dryAlign.Process(l, mixStep));
                outR[i] = static_cast<float>(gain * dual->dryAlign.Process(r, mixStep));
            }
            return;
        }
        for (int i = 0; i < samples; ++i)
        {
            const bool runAmp = current.on || ampMix > 0.0;
            const bool runCab = current.cabinetOn || cabMix > 0.0;
            StepControlsIfNeeded(runAmp);

            const double dryL = static_cast<double>(math::IsFinite(inL[i]) ? math::Clamp(inL[i], -kMaxStageInput, kMaxStageInput) : 0.0f);
            const double dryR = static_cast<double>(math::IsFinite(inR[i]) ? math::Clamp(inR[i], -kMaxStageInput, kMaxStageInput) : 0.0f);
            taps.di.Write(i, dryL, dryR);
            const double alignedL = dryAlign.Process(dryL, mixStep);
            const double alignedR = dual->dryAlign.Process(dryR, mixStep);

            double ampVelL = 0.0, ampDirL = 0.0;
            double ampVelR = 0.0, ampDirR = 0.0;
            if (runAmp)
            {
                double inputL = dryL + left.Amp(i), inputR = dryR + right.Amp(i);
                inputTone.Stereo(inputL, inputR);
                ProcessMonoAmpSample(rig, *this, inputL, !taps.amp && WetOnly(CabShare(), AmpShare()), ampVelL, ampDirL);
                ProcessMonoAmpSample(dual->rig, *dual, inputR, !taps.amp && WetOnly(CabShare(), AmpShare()), ampVelR, ampDirR);
            }

            AdvanceMixes();
            AdvanceSpring();
            const double ampShare = AmpShare();
            const double cabShare = CabShare();
            const double ampDryL = AmpDry(dryL, alignedL);
            const double ampDryR = AmpDry(dryR, alignedR);

            double wetL = 0.0, wetR = 0.0;
            double springRevL = 0.0, springRevR = 0.0;
            if (runCab)
            {
                const double levelMix = CabinetAmpMix();
                const double coneShare = levelMix * ampBlendNow;
                const double outScaleL = rig.OutputScale() * levelMix + (1.0 - levelMix);
                const double outScaleR = dual->rig.OutputScale() * levelMix + (1.0 - levelMix);
                double velL = ampVelL;
                double velR = ampVelR;
                // Keep driving the cone with the full blend through the
                // cabinet bypass fade. Cutting its dry feed clicks.
                if (coneShare < 1.0)
                {
                    const double dryScaleL = rig.DryBlendScale() * levelMix + (1.0 - levelMix);
                    const double dryScaleR = dual->rig.DryBlendScale() * levelMix + (1.0 - levelMix);
                    const double dirVelL =
                        rig.ProcessDirectCabinet(config.directCabinetVoltsPerInput * ampDryL, !runAmp) / dryScaleL;
                    const double dirVelR =
                        dual->rig.ProcessDirectCabinet(config.directCabinetVoltsPerInput * ampDryR, !runAmp) / dryScaleR;
                    velL = dirVelL + coneShare * (ampVelL - dirVelL);
                    velR = dirVelR + coneShare * (ampVelR - dirVelR);
                }
                velL += CabinetSend(rig, left.Cab(i), levelMix);
                velR += CabinetSend(dual->rig, right.Cab(i), levelMix);
                if (config.useSpringReverb)
                {
                    springRevL = StepSpringVelocity(springReverb, velL);
                    springRevR = StepSpringVelocity(dual->springReverb, velR);
                    velL += springMixGain * kSpringVelScale * springRevL;
                    velR += springMixGain * kSpringVelScale * springRevR;
                }
                if (coneWake < 1.0)
                {
                    const double gain = NextConeGain();
                    velL *= gain;
                    velR *= gain;
                }
                double ll = 0.0, lr = 0.0, rl = 0.0, rr = 0.0;
                const double roomSendL = rig.ProcessWithRoomSend(velL, ll, lr);
                const double roomSendR = dual->rig.ProcessWithRoomSend(velR, rl, rr);
                const double cabScale = NextCabScale();
                const double micGain = NextSingleMicGain();
                const double scaleL = cabScale * outScaleL * micGain;
                const double scaleR = cabScale * outScaleR * micGain;
                wetL = scaleL * ll + scaleR * rl;
                wetR = scaleL * lr + scaleR * rr;
                if (config.useCaptureRoom)
                {
                    const double roomSendScale = cabScale;
                    ApplyDualCaptureRoom(roomSendScale * outScaleL * roomSendL,
                                         roomSendScale * outScaleR * roomSendR,
                                         wetL, wetR, micGain);
                }
                cabTone.Stereo(wetL, wetR);
            }

            if (taps.cab)
                taps.cab.Write(i, wetL * cabMix, wetR * cabMix);
            const bool wetOnly = WetOnly(cabShare, ampShare);
            if (wetOnly && !taps.amp)
            {
                outL[i] = static_cast<float>(wetL);
                outR[i] = static_cast<float>(wetR);
            }
            else
            {
                double dirAmpL = rig.OutputScale() * config.directOutPerSpeakerVolt * ampDirL;
                double dirAmpR = dual->rig.OutputScale() * config.directOutPerSpeakerVolt * ampDirR;
                if (runAmp && config.useSpringReverb)
                {
                    if (!runCab)
                    {
                        dirAmpL = ApplySpringToDirect(springReverb, dirAmpL);
                        dirAmpR = ApplySpringToDirect(dual->springReverb, dirAmpR);
                    }
                    else
                    {
                        dirAmpL += springMixGain * kSpringDirectScale * springRevL;
                        dirAmpR += springMixGain * kSpringDirectScale * springRevR;
                    }
                }
                if (taps.amp)
                    taps.amp.Write(i, dirAmpL * ampMix, dirAmpR * ampMix);
                outL[i] = wetOnly ? static_cast<float>(wetL) : Output(alignedL, ampDryL, dirAmpL, wetL);
                outR[i] = wetOnly ? static_cast<float>(wetR) : Output(alignedR, ampDryR, dirAmpR, wetR);
            }
        }
    }

private:
    static constexpr float kMaxStageInput = 1000.0f;
    static constexpr double kMaxAmpInputVolts = 200.0;
    static constexpr int kControlStepSamples = 16;
    static constexpr double kCaptureRoomTrim = 0.48;
    static constexpr double kCrossRoomBleed = 0.14;
    static constexpr int kCrossRoomMaxDelay = 4416; // 11.5 ms at 384 kHz
    static constexpr double kSpringVelScale = 0.35;
    static constexpr double kSpringMixTrim = 0.95;
    static constexpr double kSpringDirectScale = 0.35;
    // Exact sqrt(2) (+3.01 dB) compensation for AmpRig::PanGains(0.0) = 1/sqrt(2)
    // when config.monoSingleMic centers a single enabled microphone to both channels.
    static constexpr double kSingleMicMonoGain = 1.4142135623730950488;

    using KaiserHalfband2x = oversampling::KaiserHalfband2x<6>;
    using KaiserHalfband2xStage2 = oversampling::KaiserHalfband2x<4>;

    // The dry instrument, delayed by what the oversampled amp delays its own
    // signal (DelaySamples), so a blend of the two does not comb. A change of
    // delay crossfades from the old tap to the new one over the bypass fade.
    // With the amp all wet the dry signal is heard only through the bypass
    // and warm-up fades, which take it undelayed as they always have.
    struct DryAlign
    {
        static constexpr int kSize = 32; // above OversamplingDelaySamples(4), 15
        std::array<double, kSize> ring {};
        int write = 0;
        int from = 0, to = 0, requested = 0;
        double fade = 1.0;

        void Reset(int delay) noexcept
        {
            ring.fill(0.0);
            write = 0;
            from = to = requested = delay;
            fade = 1.0;
        }

        void Target(int delay) noexcept
        {
            // Reverse a bypass fade at its current position. If the
            // oversampling changes to a third tap, finish this fade first.
            requested = delay;
            if (delay == to || (fade < 1.0 && delay != from))
                return;
            from = to;
            to = delay;
            fade = 1.0 - fade;
        }

        double Process(double x, double fadeStep) noexcept
        {
            ring[static_cast<std::size_t>(write)] = x;
            const double next = ring[static_cast<std::size_t>((write - to) & (kSize - 1))];
            const double last = ring[static_cast<std::size_t>((write - from) & (kSize - 1))];
            write = (write + 1) & (kSize - 1);
            if (fade >= 1.0)
                return next;
            fade = math::Min(fade + fadeStep, 1.0);
            const double value = last + fade * (next - last);
            if (fade == 1.0 && requested != to)
                Target(requested);
            return value;
        }
    };

    // Choose the buffer sizes at preparation only. A 384 kHz host needs
    // twice the delay samples for the same room and spring lengths. Each
    // instance owns just one set of buffers, including in Double mode.
    template <template <int> class Reverb>
    struct HostReverb
    {
        std::unique_ptr<Reverb<1>> standard;
        std::unique_ptr<Reverb<2>> expanded;

        template <class... Settings>
        void Prepare(double hostRate, const Settings&... settings)
        {
            if (hostRate > 192000.0)
            {
                standard.reset();
                if (!expanded)
                    expanded = std::make_unique<Reverb<2>>();
                expanded->Prepare(settings..., hostRate);
            }
            else
            {
                expanded.reset();
                if (!standard)
                    standard = std::make_unique<Reverb<1>>();
                standard->Prepare(settings..., hostRate);
            }
        }

        void Release() noexcept
        {
            standard.reset();
            expanded.reset();
        }

        void Reset() noexcept
        {
            if (standard)
                standard->Reset();
            else if (expanded)
                expanded->Reset();
        }

        bool Prepared() const noexcept { return standard != nullptr || expanded != nullptr; }

        template <class... Args>
        auto Process(Args&&... args) noexcept
        {
            return standard ? standard->Process(args...) : expanded->Process(args...);
        }
    };
    using Spring = HostReverb<reverbs::SpringReverbSized>;
    template <int Capacity>
    using CaptureRoom = reverbs::DiffuseRoomSized<Capacity>;

public:
    // The same room model with its own stereo return. A source in the
    // studio remains audible when both cabinet microphones are switched off.
    class RoomSend
    {
    public:
        void Prepare(double sampleRate)
        {
            const double safeRate = (math::IsFinite(sampleRate) && sampleRate > 0.0)
                ? math::Clamp(sampleRate, 8000.0, 384000.0) : 48000.0;
            room.Prepare(safeRate, StudioRoom());
            hpfL.Set(160.0, safeRate);
            hpfR.Set(160.0, safeRate);
            tailLength = static_cast<int>(safeRate * 1.5);
            Reset();
        }

        void Reset() noexcept
        {
            room.Reset();
            hpfL.Reset();
            hpfR.Reset();
            tail = 0;
        }

        bool Active() const noexcept { return tail > 0; }

        void Process(double sendL, double sendR, double& outL, double& outR) noexcept
        {
            if (!room.Prepared() || tailLength <= 0)
                return;
            const double sL = math::IsFinite(sendL) ? math::Clamp(sendL, -1000.0, 1000.0) : 0.0;
            const double sR = math::IsFinite(sendR) ? math::Clamp(sendR, -1000.0, 1000.0) : 0.0;
            if (sL != 0.0 || sR != 0.0)
                tail = tailLength;
            else if (tail == 0)
                return;
            else
                --tail;
            double l = 0.0, r = 0.0;
            room.Process(hpfL.High(sL), hpfR.High(sR), l, r);
            if (math::IsFinite(l) && math::IsFinite(r))
            {
                outL += kCaptureRoomTrim * l;
                outR += kCaptureRoomTrim * r;
            }
            else
            {
                Reset();
            }
        }

    private:
        HostReverb<CaptureRoom> room;
        filters::OnePole hpfL, hpfR;
        int tail = 0, tailLength = 0;
    };

private:

    struct DualChannel
    {
        AmpRig rig;
        DryAlign dryAlign;
        Spring springReverb;
        KaiserHalfband2x up, down, downDirect;
        KaiserHalfband2xStage2 up2, down2, downDirect2;
        double delay2xVel = 0.0, delay2xDirect = 0.0;
        filters::OnePole roomSendHpfR {};
        filters::OnePole crossLpfL {}, crossLpfR {};
        std::array<float, kCrossRoomMaxDelay> crossBufL {};
        std::array<float, kCrossRoomMaxDelay> crossBufR {};
        int crossDelaySamples = 552;
        int crossWrite = 0;
        int crossWritten = 0;
        int lastPreampFactor = 2;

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

        void ClearCross() noexcept
        {
            roomSendHpfR.Reset();
            crossLpfL.Reset();
            crossLpfR.Reset();
            crossWrite = 0;
            crossWritten = 0;
        }

        void Reset() noexcept
        {
            ClearResamplers();
            rig.Reset();
            springReverb.Reset();
            ClearCross();
        }
    };

    void StepControlsIfNeeded(bool runAmp) noexcept
    {
        if (runAmp && controlsMoving)
        {
            if (controlCountdown <= 0)
            {
                StepControls(controlCoeff16);
                controlCountdown = kControlStepSamples;
            }
            --controlCountdown;
        }
    }

    template <typename ResamplerHolder>
    void ProcessMonoAmpSample(AmpRig& targetRig, ResamplerHolder& res, double dry,
                              bool skipDirect,
                              double& ampVelocity, double& ampDirect) noexcept
    {
        const double rawAmpIn = config.ampVoltsPerInput * dry;
        const double ampIn = math::IsFinite(rawAmpIn) ? math::Clamp(rawAmpIn, -kMaxAmpInputVolts, kMaxAmpInputVolts) : 0.0;
        const Amp activeAmp = targetRig.ActiveAmp();
        const int preampFactor = EffectivePreampFactor(activeAmp);
        if (&targetRig == &rig && preampFactor != lastPreampFactor)
        {
            ClearMainResamplers();
            lastPreampFactor = preampFactor;
        }
        else if (dual && &targetRig == &dual->rig && preampFactor != dual->lastPreampFactor)
        {
            dual->ClearResamplers();
            dual->lastPreampFactor = preampFactor;
        }
        if (config.hybridPowerAmpRate && IsGuitarAmp(activeAmp))
        {
            double drive = ampIn;
            double preampAmps = 0.0;
            if (preampFactor == 4)
            {
                double mid0 = 0.0, mid1 = 0.0;
                res.up.Upsample(ampIn, mid0, mid1);
                double q0 = 0.0, q1 = 0.0, q2 = 0.0, q3 = 0.0;
                res.up2.Upsample(mid0, q0, q1);
                res.up2.Upsample(mid1, q2, q3);
                double i0 = 0.0, i1 = 0.0, i2 = 0.0, i3 = 0.0;
                const double d0 = targetRig.ProcessPreamp(q0, &i0);
                const double d1 = targetRig.ProcessPreamp(q1, &i1);
                const double d2 = targetRig.ProcessPreamp(q2, &i2);
                const double d3 = targetRig.ProcessPreamp(q3, &i3);
                const double s0 = res.down2.Decimate(d0, d1);
                const double s1 = res.down2.Decimate(d2, d3);
                drive = res.down.Decimate(res.delay2xVel, s0);
                res.delay2xVel = s1;
                preampAmps = 0.25 * (i0 + i1 + i2 + i3);
            }
            else if (preampFactor == 2)
            {
                double first = 0.0, second = 0.0;
                res.up.Upsample(ampIn, first, second);
                double i0 = 0.0, i1 = 0.0;
                const double d0 = targetRig.ProcessPreamp(first, &i0);
                const double d1 = targetRig.ProcessPreamp(second, &i1);
                drive = res.down.Decimate(d0, d1);
                preampAmps = 0.5 * (i0 + i1);
            }
            else
            {
                drive = targetRig.ProcessPreamp(ampIn, &preampAmps);
            }
            ampVelocity = targetRig.ProcessPowerAmp(drive, preampAmps, &ampDirect);
        }
        else if (preampFactor == 4)
        {
            double mid0 = 0.0, mid1 = 0.0;
            res.up.Upsample(ampIn, mid0, mid1);
            double q0 = 0.0, q1 = 0.0, q2 = 0.0, q3 = 0.0;
            res.up2.Upsample(mid0, q0, q1);
            res.up2.Upsample(mid1, q2, q3);
            double d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
            const double v0 = targetRig.ProcessAmp(q0, &d0);
            const double v1 = targetRig.ProcessAmp(q1, &d1);
            const double v2 = targetRig.ProcessAmp(q2, &d2);
            const double v3 = targetRig.ProcessAmp(q3, &d3);
            const double s0 = res.down2.Decimate(v0, v1);
            const double s1 = res.down2.Decimate(v2, v3);
            ampVelocity = res.down.Decimate(res.delay2xVel, s0);
            res.delay2xVel = s1;
            const double ds0 = res.downDirect2.Decimate(d0, d1);
            const double ds1 = res.downDirect2.Decimate(d2, d3);
            if (skipDirect)
            {
                res.downDirect.Push(res.delay2xDirect);
                res.downDirect.Push(ds0);
            }
            else
            {
                ampDirect = res.downDirect.Decimate(res.delay2xDirect, ds0);
            }
            res.delay2xDirect = ds1;
        }
        else if (preampFactor == 2)
        {
            double first = 0.0, second = 0.0;
            res.up.Upsample(ampIn, first, second);
            double d0 = 0.0, d1 = 0.0;
            const double v0 = targetRig.ProcessAmp(first, &d0);
            const double v1 = targetRig.ProcessAmp(second, &d1);
            ampVelocity = res.down.Decimate(v0, v1);
            if (skipDirect)
            {
                res.downDirect.Push(d0);
                res.downDirect.Push(d1);
            }
            else
            {
                ampDirect = res.downDirect.Decimate(d0, d1);
            }
        }
        else
        {
            ampVelocity = targetRig.ProcessAmp(ampIn, &ampDirect);
        }
    }

    int DryDelaySamples() const noexcept { return (current.mixer.enabled || current.ampBlend < 1.0) ? DelaySamples() : 0; }

    static double Toward(double value, double target, double step) noexcept
    {
        return target > value ? math::Min(value + step, target) : math::Max(value - step, target);
    }

    double TargetAmpDrySign() const noexcept { return current.on && current.ampDryInvert ? -1.0 : 1.0; }
    double TargetCabDrySign() const noexcept { return current.cabinetOn && current.cabDryInvert ? -1.0 : 1.0; }

    double CabinetSend(AmpRig& target, double input, double levelMix) noexcept
    {
        const double v = target.ProcessCabinetSend(config.directCabinetVoltsPerInput * input);
        if (v == 0.0)
            return 0.0;
        return v / (target.DryBlendScale() * levelMix + (1.0 - levelMix));
    }

    bool WetOnly(double cab, double amp) const noexcept
    {
        return cab >= 1.0 && amp >= 1.0 && !current.mixer.enabled && mixerFade == 0.0;
    }

    // The host can load the entire patch after Reset and before audio.
    // Start on that path without fading through an unrelated routing.
    void PrimeOutputs() noexcept
    {
        if (!primeOutputs)
            return;
        mixerNow = current.mixer;
        mixerFade = current.mixer.enabled ? 1.0 : 0.0;
        follow = current.mixer.followChain ? 1.0 : 0.0;
        primeOutputs = false;
    }

    void AdvanceOutputs() noexcept
    {
        const auto& target = current.mixer;
        // During a legacy transition, fade only between the two audible
        // routes. Simultaneously moving follow would add a third signal.
        if (target.enabled)
        {
            const double chain = target.followChain ? 1.0 : 0.0;
            follow = mixerFade == 0.0 ? chain : Toward(follow, chain, mixStep);
        }
        mixerFade = Toward(mixerFade, target.enabled ? 1.0 : 0.0, mixStep);
        mixerNow.di = Toward(mixerNow.di, target.di, mixStep);
        mixerNow.amp = Toward(mixerNow.amp, target.amp, mixStep);
        mixerNow.cab = Toward(mixerNow.cab, target.cab, mixStep);
    }

    double BypassGain() noexcept
    {
        if (!current.mixer.enabled && mixerFade == 0.0)
            return 1.0;
        AdvanceOutputs();
        return 1.0 + mixerFade * (mixerNow.di - 1.0);
    }

    float Output(double aligned, double dry, double amp, double cab) const noexcept
    {
        // The stage fades also gate the corresponding tap. Muting DI never
        // changes what drives the amp or the direct-to-cabinet path.
        // In chain mode the final enabled stage wins. Follow the actual
        // bypass fades, including the amp's warm-up, without dipping to zero.
        const double di = aligned * mixerNow.di;
        const double head = amp * (ampMix * mixerNow.amp);
        const double speaker = cab * (cabMix * mixerNow.cab);
        const double chain = (di * (1.0 - ampMix) + head) * (1.0 - cabMix) + speaker;
        const double sum = di + head + speaker;
        const double mixed = follow == 1.0 ? chain : sum + follow * (chain - sum);
        if (mixerFade >= 1.0)
            return static_cast<float>(mixed);
        const double direct = cabDrySign * (dry + AmpShare() * (amp - dry));
        const double serial = direct + CabShare() * (cab - direct);
        if (mixerFade == 0.0)
            return static_cast<float>(serial);
        return static_cast<float>(serial + mixerFade * (mixed - serial));
    }

    void AdvanceMixes() noexcept
    {
        if (current.mixer.enabled || mixerFade > 0.0)
            AdvanceOutputs();
        const double targetAmp = current.on ? 1.0 : 0.0;
        const double targetCab = current.cabinetOn ? 1.0 : 0.0;
        const double targetAmpSign = TargetAmpDrySign();
        const double targetCabSign = TargetCabDrySign();
        if (warm == 0 && ampMix == targetAmp && cabMix == targetCab && ampBlendNow == current.ampBlend
            && cabBlendNow == current.cabBlend && ampDrySign == targetAmpSign && cabDrySign == targetCabSign)
            return;
        if (warm > 0 && current.on)
            --warm;
        else
            ampMix = Toward(ampMix, targetAmp, mixStep);
        coneMix.Advance(ampMix);
        cabMix = Toward(cabMix, targetCab, mixStep);
        ampBlendNow = Toward(ampBlendNow, current.ampBlend, mixStep);
        cabBlendNow = Toward(cabBlendNow, current.cabBlend, mixStep);
        // A flip passes through silence over one bypass fade, never a step.
        ampDrySign = Toward(ampDrySign, targetAmpSign, 2.0 * mixStep);
        cabDrySign = Toward(cabDrySign, targetCabSign, 2.0 * mixStep);
    }

    // Each section's share of its output: its on/off fade times its blend.
    // The cabinet's input keeps the scale the on/off fade gives it, so a
    // moving blend reaches the cone as a straight line between its two parts.
    double AmpShare() const noexcept { return ampMix * ampBlendNow; }
    double CabShare() const noexcept { return cabMix * cabBlendNow; }

    // The amp's dry signal: the instrument lined up with the amp, at its
    // polarity. Where the amp is all there is (share 1) the dry signal's
    // weight is zero, and the undelayed one keeps the blend's rounding what
    // it was before the mix existed.
    double AmpDry(double dry, double aligned) const noexcept
    {
        // A parallel DI tap needs alignment at the output only. Keep the
        // original undelayed drive during amp wake and bypass fades.
        return ampDrySign * (AmpShare() >= 1.0 || (current.mixer.enabled && ampBlendNow == 1.0)
                                ? dry : aligned);
    }

    // Reversing a live bypass fade creates a corner in the cone velocity.
    // Blend the outgoing tangent into the returning ramp over its remaining
    // travel. The return still reaches its endpoint at the original time.
    // Keep the instantaneous slope for a second reversal during this turn.
    struct ConeMix
    {
        double value = 0.0, slope = 0.0;
        double tangent = 0.0, delta = 0.0, progress = 1.0, step = 0.0;

        void Turn(double remaining, double mixStep) noexcept
        {
            tangent = value;
            delta = slope;
            progress = 0.0;
            step = mixStep / math::Max(mixStep, remaining);
        }

        void Advance(double target) noexcept
        {
            double next = target;
            if (progress < 1.0)
            {
                progress = (target == 0.0 || target == 1.0) ? 1.0 : math::Min(1.0, progress + step);
                tangent += delta;
                const double w = progress * progress * (3.0 - 2.0 * progress);
                next = math::Clamp(w * target + (1.0 - w) * tangent, 0.0, 1.0);
            }
            slope = next - value;
            value = next;
        }
    };

    // The microphones hear acceleration. Ease both the amp share at
    // the cone and its level compensation to zero slope at each end of
    // bypass. The blend knob and direct output keep their linear fades.
    double CabinetAmpMix() const noexcept
    {
        const double mix = coneMix.value;
        return mix * mix * (3.0 - 2.0 * mix);
    }

    // When the amp is already sounding, a cleared cone sees a velocity
    // step. Its acceleration impulse can reach a distant microphone well
    // into the bypass fade. Ease the source in with zero slope at each end.
    double NextConeGain() noexcept
    {
        coneWake = math::Min(1.0, coneWake + mixStep);
        return coneWake * coneWake * (3.0 - 2.0 * coneWake);
    }

    void AdvanceSpring() noexcept
    {
        if (!config.useSpringReverb)
            return;
        const double targetSpring = current.spring;
        if (springAmount == targetSpring && springAmount == springMixFor)
            return;
        const bool springWaking = springAmount == 0.0 && targetSpring > 0.0;
        springAmount = targetSpring > springAmount ? math::Min(springAmount + mixStep, targetSpring)
                                                   : math::Max(springAmount - mixStep, targetSpring);
        if (springWaking)
        {
            springReverb.Reset();
            if (dual)
                dual->springReverb.Reset();
        }
        if (springAmount != springMixFor)
        {
            springMixFor = springAmount;
            springMixGain = springAmount > 0.0 ? kSpringMixTrim * math::Pow(springAmount, 1.35) : 0.0;
        }
    }

    double StepSpringVelocity(Spring& tank, double velocity) const noexcept
    {
        return (springAmount > 0.0 && tank.Prepared()) ? tank.Process(velocity / kSpringVelScale) : 0.0;
    }

    double ApplySpringToDirect(Spring& tank, double directSig) const noexcept
    {
        if (springAmount <= 0.0 || !tank.Prepared())
            return directSig;
        const double rev = tank.Process(directSig / kSpringDirectScale);
        return directSig + springMixGain * kSpringDirectScale * rev;
    }

    double TargetSingleMicGain() const noexcept
    {
        return (config.monoSingleMic && (current.mics[0].on != current.mics[1].on)) ? kSingleMicMonoGain : 1.0;
    }

    double NextSingleMicGain() noexcept
    {
        const double target = TargetSingleMicGain();
        if (singleMicGain != target)
        {
            const double step = (kSingleMicMonoGain - 1.0) * mixStep;
            singleMicGain = target > singleMicGain
                                ? math::Min(singleMicGain + step, target)
                                : math::Max(singleMicGain - step, target);
        }
        return singleMicGain;
    }

    double NextCabScale() noexcept
    {
        const double targetCabScale = TargetCabScale();
        if (cabScaleCurrent != targetCabScale)
        {
            const double step = 12.0 * mixStep;
            cabScaleCurrent = targetCabScale > cabScaleCurrent
                                  ? math::Min(cabScaleCurrent + step, targetCabScale)
                                  : math::Max(cabScaleCurrent - step, targetCabScale);
        }
        return config.outputVoltsPerPascal * cabScaleCurrent;
    }

    void StepRoomEnvelope() noexcept
    {
        const double targetRoom = current.room;
        const double returnTarget = targetRoom > 0.0 ? 1.0 : 0.0;
        if (roomAmount == targetRoom && roomReturnMix == returnTarget && roomAmount == roomSendFor)
            return;
        const bool roomWaking = roomReturnMix == 0.0 && returnTarget > 0.0;
        roomAmount = targetRoom > roomAmount ? math::Min(roomAmount + mixStep, targetRoom)
                                             : math::Max(roomAmount - mixStep, targetRoom);
        roomReturnMix = returnTarget > roomReturnMix ? math::Min(roomReturnMix + mixStep, returnTarget)
                                                     : math::Max(roomReturnMix - mixStep, returnTarget);
        if (roomWaking)
        {
            captureRoom.Reset();
            roomSendHpf.Reset();
            if (dual)
                dual->ClearCross();
        }
        if (roomAmount != roomSendFor)
        {
            roomSendFor = roomAmount;
            roomSendGain = roomAmount > 0.0 ? math::Pow(roomAmount, 1.5) : 0.0;
        }
    }

    void ApplySingleCaptureRoom(double pressure, double& wetL, double& wetR, double micGain) noexcept
    {
        StepRoomEnvelope();
        if (roomAmount <= 0.0 && roomReturnMix <= 0.0)
            return;
        if (!captureRoom.Prepared())
            return;
        // Average active capsules independently of the mixer's optional
        // centre compensation. Below one capsule keep the last mute fade.
        const auto a = rig.MicOutputGains(0);
        const auto b = rig.MicOutputGains(1);
        const double mono = pressure / math::Max(1.0, a.fade + b.fade);
        const double send = roomSendHpf.High(roomSendGain * mono);
        double revL = 0.0, revR = 0.0;
        captureRoom.Process(send, send, revL, revR);
        const double revScale = roomReturnMix * kCaptureRoomTrim * micGain;
        // Distinct captures hear their respective sides of the room.
        // Identical coincident capsules share the stereo field: equal
        // and opposite mixer gains must cancel its return too. Fade
        // between these routings when a capsule moves or changes type.
        if (sharedCapture != sharedTarget)
            sharedCapture = Toward(sharedCapture, sharedTarget, mixStep);
        const double share = sharedCapture * a.fade * b.fade;
        const double leftOfB = (1.0 - share) * revR + share * revL;
        const double rightOfA = (1.0 - share) * revL + share * revR;
        wetL += revScale * (a.left * revL + b.left * leftOfB);
        wetR += revScale * (a.right * rightOfA + b.right * revR);
    }

    void ApplyDualCaptureRoom(double monoCabL, double monoCabR, double& wetL, double& wetR, double micGain) noexcept
    {
        StepRoomEnvelope();
        if (roomAmount <= 0.0 && roomReturnMix <= 0.0)
            return;
        if (!captureRoom.Prepared())
            return;

        // Both cabinets feed the room before the mic mixer. Bleed is
        // controlled by the receiving microphone's fader and polarity.
        const auto a = rig.MicOutputGains(0);
        const auto b = dual->rig.MicOutputGains(1);

        // Opposite-side cabinet room cross-bleed (~11.5 ms, dark 2 kHz, scaled by room).
        const int readIdx = dual->crossWrite;
        const bool crossValid = dual->crossDelaySamples <= dual->crossWritten;
        const double delayedL = crossValid ? static_cast<double>(dual->crossBufL[static_cast<std::size_t>(readIdx)]) : 0.0;
        const double delayedR = crossValid ? static_cast<double>(dual->crossBufR[static_cast<std::size_t>(readIdx)]) : 0.0;
        dual->crossBufL[static_cast<std::size_t>(dual->crossWrite)] = static_cast<float>(monoCabL);
        dual->crossBufR[static_cast<std::size_t>(dual->crossWrite)] = static_cast<float>(monoCabR);
        if (++dual->crossWrite == dual->crossDelaySamples)
            dual->crossWrite = 0;
        if (dual->crossWritten < dual->crossDelaySamples)
            ++dual->crossWritten;

        const double bleedScale = kCrossRoomBleed * roomSendGain * roomReturnMix * micGain;
        const double bleedToRightMic = bleedScale * dual->crossLpfL.Low(delayedL);
        const double bleedToLeftMic = bleedScale * dual->crossLpfR.Low(delayedR);
        wetL += a.left * bleedToLeftMic + b.left * bleedToRightMic;
        wetR += a.right * bleedToLeftMic + b.right * bleedToRightMic;

        const double sendL = roomSendHpf.High(roomSendGain * monoCabL);
        const double sendR = dual->roomSendHpfR.High(roomSendGain * monoCabR);
        double revL = 0.0, revR = 0.0;
        captureRoom.Process(sendL, sendR, revL, revR);
        const double revScale = roomReturnMix * kCaptureRoomTrim * micGain;
        wetL += revScale * (a.left * revL + b.left * revR);
        wetR += revScale * (a.right * revL + b.right * revR);
    }

    MicPlacement EffectiveMic(int side) const noexcept
    {
        MicPlacement m = current.mics[static_cast<std::size_t>(side)];
        if (config.monoSingleMic && (current.mics[0].on != current.mics[1].on) && m.on)
            m.pan = 0.0;
        return m;
    }

    void ApplyMicrophonesToRigs(bool forceMain, bool forceDual) noexcept
    {
        const MicPlacement m0 = EffectiveMic(0);
        const MicPlacement m1 = EffectiveMic(1);
        const MicPlacement offMic {false, 5, 0.0, 0.03, 0.0, 1.0, 0.0, false};

        // Position and rotation point in opposite directions on each side.
        sharedTarget = !current.doubleMode && m0.type == m1.type && m0.distance == m1.distance
            && m0.position == 0.0 && m1.position == 0.0 && m0.angle == 0.0 && m1.angle == 0.0 ? 1.0 : 0.0;
        if (forceMain)
            sharedCapture = sharedTarget;

        if (current.doubleMode && dual)
        {
            rig.SetMicrophone(0, m0);
            rig.SetMicrophone(1, offMic);
            dual->rig.SetMicrophone(0, offMic);
            dual->rig.SetMicrophone(1, m1);
            if (forceMain)
                rig.SnapMicrophones();
            if (forceDual)
                dual->rig.SnapMicrophones();
            return;
        }
        rig.SetMicrophone(0, m0);
        rig.SetMicrophone(1, m1);
        if (forceMain)
            rig.SnapMicrophones();
    }

    void ResetCaptureRoomState() noexcept
    {
        captureRoom.Reset();
        roomSendHpf.Reset();
        if (dual)
            dual->ClearCross();
        roomAmount = current.room;
        sharedCapture = sharedTarget;
        roomReturnMix = (config.useCaptureRoom && current.room > 0.0) ? 1.0 : 0.0;
        roomSendFor = -1.0;
        roomSendGain = 0.0;
    }

    void ResetSpringState() noexcept
    {
        springReverb.Reset();
        if (dual)
            dual->springReverb.Reset();
        springAmount = (config.useSpringReverb) ? current.spring : 0.0;
        springMixFor = -1.0;
        springMixGain = 0.0;
    }

    static bool IsGuitarAmp(Amp a) noexcept
    {
        return a == Amp::HotRod || a == Amp::BritishCrunch || a == Amp::CaliforniaLead;
    }

    bool AdaptiveLeadActive(int requestedFactor) const noexcept
    {
        return config.hybridPowerAmpRate && config.adaptiveLeadPreamp && requestedFactor == 1 && rate < 88200.0;
    }

    int EffectivePreampFactor(Amp a) const noexcept
    {
        if (IsGuitarAmp(a) && AdaptiveLeadActive(factor))
            return (a == Amp::CaliforniaLead) ? 2 : 1;
        return factor;
    }

    void ClearMainResamplers() noexcept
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

    void ClearResamplers() noexcept
    {
        ClearMainResamplers();
        if (dual)
            dual->ClearResamplers();
    }

    AmpRigOptions RigOptions(int requestedFactor) const noexcept
    {
        AmpRigOptions opts;
        opts.guitarPowerAmpMode = config.fastPowerAmp ? amps::PowerAmpMode::FastImplicit
                                                      : amps::PowerAmpMode::FullCircuit;
        opts.powerAmpAtRoomRate = config.hybridPowerAmpRate;
        opts.adaptiveLeadOnlyPreamp = AdaptiveLeadActive(requestedFactor);
        opts.buildBassAmps = config.buildBassAmps;
        return opts;
    }

    void PrepareRig()
    {
        const auto opts = RigOptions(factor);
        const double ampRate = (opts.adaptiveLeadOnlyPreamp ? 2 : factor) * rate;
        rig.Prepare(ampRate, rate, opts);
        if (dual)
            dual->rig.Prepare(ampRate, rate, opts);
    }

    void SelectRigRate() noexcept
    {
        rig.SelectRate(factor);
        if (dual)
            dual->rig.SelectRate(factor);
    }

    static double CleanUnit(double v, double fallback) noexcept
    {
        return AmpRig::CleanUnit(v, fallback);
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
        out.spring = CleanUnit(s.spring, 0.0);
        out.inputEq = {CleanUnit(s.inputEq.low, 0.5), CleanUnit(s.inputEq.high, 0.5)};
        out.cabEq = {CleanUnit(s.cabEq.low, 0.5), CleanUnit(s.cabEq.high, 0.5)};
        out.mixer.di = CleanUnit(s.mixer.di, 1.0);
        out.mixer.amp = CleanUnit(s.mixer.amp, 1.0);
        out.mixer.cab = CleanUnit(s.mixer.cab, 1.0);
        out.ampBlend = CleanUnit(s.ampBlend, 1.0);
        out.cabBlend = CleanUnit(s.cabBlend, 1.0);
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
        if (applied.amp != current.amp || !SameControls(slewedControls, applied.controls)
            || applied.doubleMode != current.doubleMode)
        {
            rig.SetAmp(current.amp, slewedControls);
            if (dual)
                dual->rig.SetAmp(current.amp, slewedControls);
            applied.amp = current.amp;
            applied.controls = slewedControls;
            applied.doubleMode = current.doubleMode;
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
            if (dual && current.doubleMode)
                dual->rig.SetAmp(current.amp, slewedControls);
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
            if (dual)
                dual->rig.SnapState(current.amp, slewedControls, current.cabinet);
            ApplyMicrophonesToRigs(true, true);
            if (fresh || current.room != applied.room)
            {
                rig.SetRoom(config.useCaptureRoom ? 0.0 : current.room);
                if (dual)
                    dual->rig.SetRoom(0.0);
                ResetCaptureRoomState();
            }
            if (fresh || current.spring != applied.spring)
                ResetSpringState();
            cabScaleCurrent = TargetCabScale();
            singleMicGain = TargetSingleMicGain();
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
            if (dual && current.doubleMode)
                dual->rig.SetAmp(current.amp, slewedControls);
            applied.amp = current.amp;
            applied.controls = slewedControls;
        }
        else if (!SameKnobs(current.controls, slewedControls))
        {
            controlsMoving = true;
        }

        if (current.cabinet != applied.cabinet)
        {
            rig.SetCabinet(current.cabinet);
            if (dual)
                dual->rig.SetCabinet(current.cabinet);
        }

        const bool doubleChanged = current.doubleMode != applied.doubleMode;
        if (doubleChanged && dual && current.doubleMode)
        {
            dual->rig.SnapState(current.amp, slewedControls, current.cabinet);
            dual->rig.SetRoom(0.0);
        }

        const bool micsChanged = !SameMic(current.mics[0], applied.mics[0])
                              || !SameMic(current.mics[1], applied.mics[1])
                              || doubleChanged;
        if (micsChanged)
            ApplyMicrophonesToRigs(false, doubleChanged && current.doubleMode);

        if (current.room != applied.room)
        {
            rig.SetRoom(config.useCaptureRoom ? 0.0 : current.room);
            if (dual)
                dual->rig.SetRoom(0.0);
        }

        const Amp savedAmp = applied.amp;
        const AmpControls savedControls = applied.controls;
        applied = current;
        applied.amp = savedAmp;
        applied.controls = savedControls;
    }

    RigToneCircuit inputTone, cabTone;
    AmpStageConfig config {};
    double rate = 48000.0;
    AmpRig rig;
    std::unique_ptr<DualChannel> dual;
    HostReverb<CaptureRoom> captureRoom;
    Spring springReverb;
    filters::OnePole roomSendHpf;
    double roomAmount = 1.0, roomReturnMix = 0.0;
    double sharedCapture = 0.0, sharedTarget = 0.0;
    double roomSendFor = -1.0, roomSendGain = 0.0;
    double springAmount = 0.0, springMixFor = -1.0, springMixGain = 0.0;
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
    ConeMix coneMix;
    double coneWake = 1.0;
    bool primeOutputs = true;
    AmpOutputMixer mixerNow {};
    double mixerFade = 0.0, follow = 0.0;
    double ampBlendNow = 1.0, cabBlendNow = 1.0;
    double ampDrySign = 1.0, cabDrySign = 1.0;
    DryAlign dryAlign;
    double cabScaleCurrent = 1.0;
    double singleMicGain = 1.0;
    int warm = 0, warmSamples = 0;
};

} // namespace protocodus::dsp::rigs
