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

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Rigs/AmpRig.h"

#include <array>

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
            && cabinet == o.cabinet && sameMic(mics[0], o.mics[0]) && sameMic(mics[1], o.mics[1]) && room == o.room;
    }
};

class AmpStage
{
public:
    void Prepare(double hostRate, const AmpStageConfig& cfg = {}) noexcept
    {
        config = cfg;
        rate = math::Clamp(hostRate, 8000.0, 384000.0);
        factor = rate < 88200.0 ? 2 : 1;
        rig.Prepare(factor * rate, rate);
        up.Design();
        down.Design();
        downDirect.Design();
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
        up.Clear();
        down.Clear();
        downDirect.Clear();
        rig.Reset();
        ampMix = 0.0;
        cabMix = 0.0;
        warm = current.on ? warmSamples : 0;
        SyncControls();
    }

    void SetSettings(const AmpStageSettings& s) noexcept
    {
        const bool wasBypassed = !Engaged();
        const AmpStageSettings clean = Sanitize(s);
        const bool ampWaking = clean.on && !current.on && ampMix == 0.0;
        const bool cabWaking = clean.cabinetOn && !current.cabinetOn && cabMix == 0.0;
        current = clean;
        if (ampWaking)
        {
            warm = warmSamples;
            up.Clear();
            down.Clear();
            downDirect.Clear();
            if (current.amp != Amp::HotRod)
                rig.ResetAmp();
        }
        if (cabWaking)
            rig.ClearRoom();
        Apply(wasBypassed);
    }

    const AmpStageSettings& Settings() const noexcept { return current; }
    bool Engaged() const noexcept { return current.on || current.cabinetOn || ampMix > 0.0 || cabMix > 0.0; }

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
                if (current.amp == Amp::HotRod)
                {
                    if (controlCountdown <= 0)
                    {
                        StepControls(controlCoeff16);
                        controlCountdown = kControlStepSamples;
                    }
                    --controlCountdown;
                }
                else
                {
                    StepControls(controlCoeff1);
                }
            }
            const float dryF = math::IsFinite(input[i]) ? input[i] : 0.0f;
            const double dry = static_cast<double>(dryF);
            double ampVelocity = 0.0;
            double ampDirect = 0.0;
            if (runAmp)
            {
                const double ampIn = config.ampVoltsPerInput * dry;
                if (factor == 2)
                {
                    double first = 0.0, second = 0.0;
                    up.Upsample(ampIn, first, second);
                    double d0 = 0.0, d1 = 0.0;
                    const double v0 = rig.ProcessAmp(first, &d0);
                    const double v1 = rig.ProcessAmp(second, &d1);
                    ampVelocity = down.Decimate(v0, v1);
                    ampDirect = downDirect.Decimate(d0, d1);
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
                const double cabScale = config.useCabinetNormalization
                                            ? AmpRig::NominalCabinetScale(rig.ActiveAmp(), rig.ActiveCabinet())
                                            : 1.0;
                const double scale = config.outputVoltsPerPascal * cabScale;
                wetL = scale * l;
                wetR = scale * r;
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

    // 23-tap Kaiser (beta 7.5) halfband interpolator/decimator, normalized to
    // unity at DC (stopband > 80 dB).
    struct KaiserHalfband2x
    {
        static constexpr int kOddTaps = 6;
        static constexpr int kSpan = 2 * kOddTaps - 1;
        static constexpr int kSize = 32;
        std::array<double, kOddTaps> taps {};
        std::array<double, 2 * kSize> history {};
        int write = 0;

        static double BesselI0(double x) noexcept
        {
            const double halfSquare = 0.25 * x * x;
            double term = 1.0, sum = 1.0;
            for (int k = 1; k < 64 && term >= 1.0e-18 * sum; ++k)
            {
                term *= halfSquare / (static_cast<double>(k) * k);
                sum += term;
            }
            return sum;
        }

        void Design() noexcept
        {
            constexpr double kBeta = 7.5;
            const double edge = kSpan + 1.0;
            const double denom = BesselI0(kBeta);
            double sum = 0.0;
            for (int m = 1; m <= kOddTaps; ++m)
            {
                const double distance = 2.0 * m - 1.0;
                const double ratio = distance / edge;
                const double window = BesselI0(kBeta * math::Sqrt(1.0 - ratio * ratio)) / denom;
                taps[static_cast<std::size_t>(m - 1)] =
                    window * ((m & 1) ? 1.0 : -1.0) / (math::kPi * distance);
                sum += taps[static_cast<std::size_t>(m - 1)];
            }
            const double scale = 0.25 / sum;
            for (double& tap : taps)
                tap *= scale;
            Clear();
        }

        void Clear() noexcept
        {
            history.fill(0.0);
            write = 0;
        }

        double At(int ago) const noexcept { return history[static_cast<std::size_t>(write - 1 - ago + kSize)]; }

        void Push(double x) noexcept
        {
            history[static_cast<std::size_t>(write)] = history[static_cast<std::size_t>(write + kSize)] = x;
            write = (write + 1) & (kSize - 1);
        }

        void Upsample(double x, double& first, double& second) noexcept
        {
            Push(x);
            first = At(kOddTaps);
            double sum = 0.0;
            for (int m = 1; m <= kOddTaps; ++m)
                sum += taps[static_cast<std::size_t>(m - 1)] * (At(kOddTaps + m - 1) + At(kOddTaps - m));
            second = 2.0 * sum;
        }

        double Decimate(double first, double second) noexcept
        {
            Push(first);
            Push(second);
            double sum = 0.5 * At(kSpan);
            for (int m = 1; m <= kOddTaps; ++m)
                sum += taps[static_cast<std::size_t>(m - 1)] * (At(kSpan + 2 * m - 1) + At(kSpan - 2 * m + 1));
            return sum;
        }
    };

    static double CleanUnit(double v, double fallback) noexcept
    {
        return math::IsFinite(v) ? math::Clamp(v, 0.0, 1.0) : fallback;
    }

    static AmpStageSettings Sanitize(const AmpStageSettings& s) noexcept
    {
        AmpStageSettings out = s;
        const int ampIdx = static_cast<int>(s.amp);
        out.amp = (ampIdx >= 0 && ampIdx <= static_cast<int>(Amp::BassSolidPunch)) ? s.amp : Amp::HotRod;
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
                rig.SetRoom(current.room);
            rig.SnapMicrophones();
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
            rig.SetRoom(current.room);

        const Amp savedAmp = applied.amp;
        const AmpControls savedControls = applied.controls;
        applied = current;
        applied.amp = savedAmp;
        applied.controls = savedControls;
    }

    AmpStageConfig config {};
    double rate = 48000.0;
    AmpRig rig;
    AmpStageSettings current {}, applied {};
    AmpControls slewedControls {};
    bool fresh = true;
    bool controlsMoving = false;
    KaiserHalfband2x up, down, downDirect;
    int factor = 2;
    int controlCountdown = 0;
    double controlCoeff1 = 1.0, controlCoeff16 = 1.0;
    double ampMix = 0.0, cabMix = 0.0, mixStep = 0.0;
    int warm = 0, warmSamples = 0;
};

} // namespace protocodus::dsp::rigs
