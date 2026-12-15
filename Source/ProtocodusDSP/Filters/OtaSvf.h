#pragma once

// Nonlinear trapezoidal 2-integrator OTA state-variable filter (after Yamaha's
// IG00156 differential-pair SVF in Ceres):
//   h = z - 2*b - l
//   C db/dt = gm * Vs * tanh(h / Vs) + h / R
//   C dl/dt = gm * Vs * tanh(b / Vs) + b / R
//   tau dz/dt = u - z + (2 - damping) * b - ratio * y
//   T dy/dt = u / ratio - z + 2 * b - y
//
// Features per-stage Newton solver with warm-started tanh(b) and monotone
// bracketed fallback, high-frequency prewarp knee + least-squares decramping,
// Double2 ProcessPair for stereo/dual-voice lanes, alignof <= 8, and zero
// cmath / cstring / vector dependencies.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"

namespace protocodus::dsp::filters {

struct OtaSvfNetwork
{
    static constexpr double kFeedbackCapacitance = 180.0e-12; // spec: CS-50/CS-60 M-board 180 pF BP-to-pin feedback cap
    static constexpr double kSourceCapacitance = 1.0e-6;       // spec: CS-50/CS-60 M-board 1 uF series source capacitor
    static constexpr double kDefaultIntegratorCapacitance = 1.5e-9; // spec: CS-50 M-board 1.5 nF integrator cap
    static constexpr double kDefaultFeedResistance = 4.7e6;         // spec: CS-50 M-board 4.7 Mohm variable-gm bypass resistor
    static constexpr double kDefaultSourceConductance = 1.0 / 150.0e3; // spec: nominal source conductance (150k)
    static constexpr double kFeedbackConductance = 1.0 / 33.0e3 + 1.0 / 1.2e6; // spec: 33k feedback + 1.2M bias path

    double fs = 0.0;
    double conductance = 0.0;
    double referenceConductance = 0.0;
    double ratio = 0.0;
    double qBlend = 0.0;
    double sourceBlend = 0.0;
    double divisor = 1.0;
    double linear = 0.0;
    double frequencyFloor = 0.0;
    double sourceInput = 0.0;
    enum class PendingMode : std::uint8_t
    {
        None,
        Resonance,
        Damping
    };

    double resonance = 0.0;
    double damping = 0.0;
    double qBand = 0.0;
    double effectiveDamping = 0.0;
    double pendingControl = 0.0;
    PendingMode pendingMode = PendingMode::None;
    bool resonanceReady = false;

    void Configure(double sampleRate,
                   double sourceConductance = kDefaultSourceConductance,
                   double referenceSourceConductance = kDefaultSourceConductance,
                   double integratorCapacitance = kDefaultIntegratorCapacitance,
                   double feedResistance = kDefaultFeedResistance) noexcept
    {
        fs = sampleRate > 0.0 && math::IsFinite(sampleRate) ? sampleRate : 48000.0;
        const double safeSourceG = math::IsFinite(sourceConductance) && sourceConductance >= 0.0
                                 ? sourceConductance : kDefaultSourceConductance;
        const double safeRefG = math::IsFinite(referenceSourceConductance) && referenceSourceConductance >= 0.0
                              ? referenceSourceConductance : kDefaultSourceConductance;
        conductance = safeSourceG + kFeedbackConductance;
        referenceConductance = safeRefG + kFeedbackConductance;
        ratio = safeSourceG / conductance;
        qBlend = conductance / (conductance + 2.0 * fs * kFeedbackCapacitance);
        sourceBlend = safeSourceG / (safeSourceG + 2.0 * fs * kSourceCapacitance);
        divisor = 1.0 - qBlend * ratio * sourceBlend;
        const bool hasFeed = math::IsFinite(integratorCapacitance) && integratorCapacitance > 0.0
                          && math::IsFinite(feedResistance) && feedResistance > 0.0;
        linear = hasFeed ? (1.0 / (2.0 * fs * integratorCapacitance * feedResistance)) : 0.0;
        frequencyFloor = hasFeed ? (1.0 / (math::kTwoPi * integratorCapacitance * feedResistance)) : 0.0;
        sourceInput = conductance / (safeSourceG + 2.0 * fs * kSourceCapacitance);
        resonanceReady = false;
        if (pendingMode == PendingMode::Resonance)
            SetResonance(pendingControl);
        else if (pendingMode == PendingMode::Damping)
            SetDamping(pendingControl);
    }

    // Normalized resonance in [0, 1]: d = 2 * 10^(-resonance), matching Q = 0.5..5.
    void SetResonance(double value) noexcept
    {
        const double safeValue = math::IsFinite(value) ? value : 0.0;
        const double clamped = math::Clamp(safeValue, 0.0, 1.0);
        if (resonanceReady && pendingMode == PendingMode::Resonance && clamped == resonance)
            return;
        pendingMode = PendingMode::Resonance;
        pendingControl = clamped;
        if (!(conductance > 0.0) || !(divisor > 0.0))
        {
            damping = 2.0 * math::Exp10(-clamped);
            qBand = 0.0;
            effectiveDamping = damping;
            resonance = clamped;
            resonanceReady = false;
            return;
        }
        damping = 2.0 * math::Exp10(-clamped) * referenceConductance / conductance;
        qBand = qBlend * (2.0 - damping - 2.0 * ratio * sourceBlend) / divisor;
        effectiveDamping = (2.0 * (1.0 - qBlend) + qBlend * damping) / divisor;
        resonance = clamped;
        resonanceReady = true;
    }

    // Direct damping (1/Q) control for general SVF usage.
    void SetDamping(double dampingValue) noexcept
    {
        const double safeD = math::IsFinite(dampingValue) ? dampingValue : 2.0;
        const double d = math::Max(safeD, 1.0e-4);
        if (resonanceReady && pendingMode == PendingMode::Damping && d == pendingControl)
            return;
        pendingMode = PendingMode::Damping;
        pendingControl = d;
        if (!(conductance > 0.0) || !(divisor > 0.0))
        {
            damping = d;
            qBand = 0.0;
            effectiveDamping = d;
            resonance = -math::Log10(math::Clamp(0.5 * d, 0.05, 1.0));
            resonanceReady = false;
            return;
        }
        damping = d * referenceConductance / conductance;
        qBand = qBlend * (2.0 - damping - 2.0 * ratio * sourceBlend) / divisor;
        effectiveDamping = (2.0 * (1.0 - qBlend) + qBlend * damping) / divisor;
        resonance = -math::Log10(math::Clamp(0.5 * d, 0.05, 1.0));
        resonanceReady = true;
    }
};

struct OtaSvfOutputs
{
    double high = 0.0;
    double band = 0.0;
    double low = 0.0;
    double lowDecramped = 0.0;
};

struct OtaSvf
{
    // estimate: prewarp knee/ceiling and decramping law fitted to 768 kHz oversampled reference (Ceres).
    static constexpr double kPrewarpKnee = 0.22;
    static constexpr double kPrewarpCeiling = 0.88;
    static constexpr double kTolerance = 1.0e-9;

    double sb = 0.0;
    double sl = 0.0;
    double sz = 0.0;
    double sy = 0.0;
    double previousB = 0.0;
    double previousTanhB = 0.0;
    bool previousTanhReady = true;

    double cachedCutoff = 0.0;
    double cachedRate = 0.0;
    double cachedDamping = 0.0;
    double cachedLinear = 0.0;
    double cachedG = 0.0;
    double cachedNonlinear = 0.0;
    double cachedDecramp = 0.0;

    void Reset() noexcept
    {
        sb = 0.0;
        sl = 0.0;
        sz = 0.0;
        sy = 0.0;
        previousB = 0.0;
        previousTanhB = 0.0;
        previousTanhReady = true;
        cachedCutoff = 0.0;
        cachedRate = 0.0;
        cachedDamping = 0.0;
        cachedLinear = 0.0;
        cachedG = 0.0;
        cachedNonlinear = 0.0;
        cachedDecramp = 0.0;
    }

    double NonlinearGain(double frequency, const OtaSvfNetwork& network) noexcept
    {
        if (!(network.fs > 0.0) || !math::IsFinite(network.fs))
        {
            cachedDecramp = 0.0;
            return 0.0;
        }
        const double safeFreq = frequency == frequency ? frequency : 0.0;
        const double cutoff = math::Clamp(safeFreq, 0.0, kPrewarpCeiling * network.fs);
        if (cutoff != cachedCutoff || network.fs != cachedRate
            || network.damping != cachedDamping || network.linear != cachedLinear)
        {
            const double knee = kPrewarpKnee * network.fs;
            cachedG = cutoff <= knee
                    ? math::Tan(math::kPi * cutoff / network.fs)
                    : math::Tan(math::kPi * kPrewarpKnee) * (cutoff / knee);
            cachedNonlinear = math::Max(0.0, cachedG - network.linear);
            const double t = math::kPi * cutoff / network.fs;
            const double t2 = t * t;
            cachedDecramp = 0.69 * t2 / (1.0 + 0.63 * network.damping * network.damping * t2 + 0.18 * t2 * t2);
            cachedCutoff = cutoff;
            cachedRate = network.fs;
            cachedDamping = network.damping;
            cachedLinear = network.linear;
        }
        if (!previousTanhReady)
        {
            previousTanhB = math::Tanh(previousB);
            previousTanhReady = true;
        }
        return cachedNonlinear;
    }

    OtaSvfOutputs ProcessOutputs(double sourceVoltage, double frequency, const OtaSvfNetwork& network) noexcept
    {
        if (!(network.fs > 0.0) || !math::IsFinite(network.fs) || !(network.divisor > 0.0))
            return {};
        if (!math::IsFinite(sourceVoltage))
            sourceVoltage = 0.0;
        if (!(frequency == frequency))
            frequency = 0.0;

        const double ratio = network.ratio;
        const double qBlend = network.qBlend;
        const double sourceBlend = network.sourceBlend;
        const double divisor = network.divisor;
        const double input = 2.0 * ratio * sourceVoltage;
        const double qConstant = ((1.0 - qBlend) * sz + qBlend * (1.0 - sourceBlend) * (input - ratio * sy)) / divisor;

        const double effectiveDamping = network.effectiveDamping;
        const double linear = network.linear;
        double b = previousB;
        double l = 0.0;
        double decramp = 0.0;

        if (frequency <= network.frequencyFloor)
        {
            const double derivative = 1.0 + linear * (effectiveDamping + linear);
            for (int iteration = 0; iteration < 7; ++iteration)
            {
                const double lIter = sl + linear * b;
                const double h = qConstant - effectiveDamping * b - lIter;
                const double residual = b - sb - linear * h;
                const double delta = residual / derivative;
                b -= delta;
                if (math::Abs(delta) < kTolerance)
                    break;
            }
            l = sl + linear * b;
            previousTanhReady = false;
        }
        else
        {
            const double nonlinear = NonlinearGain(frequency, network);
            decramp = cachedDecramp;
            double tanhArgument = previousB;
            double tanhValue = previousTanhB;
            Solve(0, b, tanhArgument, tanhValue, nonlinear, qConstant, effectiveDamping, linear);
            l = SettledLow(b, tanhArgument, tanhValue, nonlinear, linear);
        }

        const double z = qConstant + network.qBand * b;
        const double h = z - 2.0 * b - l;
        const double y = (1.0 - sourceBlend) * sy + sourceBlend * (-z + 2.0 * b) + network.sourceInput * input;
        const double nextSb = 2.0 * b - sb;
        const double nextSl = 2.0 * l - sl;
        const double nextSz = 2.0 * z - sz;
        const double nextSy = 2.0 * y - sy;
        if (!math::IsFinite(b) || !math::IsFinite(l) || !math::IsFinite(h)
            || !math::IsFinite(nextSb) || !math::IsFinite(nextSl)
            || !math::IsFinite(nextSz) || !math::IsFinite(nextSy))
        {
            Reset();
            return {};
        }
        sb = nextSb;
        sl = nextSl;
        sz = nextSz;
        sy = nextSy;
        previousB = b;
        return { h, b, l, l - decramp * h };
    }

    double Process(double sourceVoltage, double frequency, bool highPass, const OtaSvfNetwork& network) noexcept
    {
        const OtaSvfOutputs out = ProcessOutputs(sourceVoltage, frequency, network);
        return highPass ? out.high : out.lowDecramped;
    }

    double Process(double sourceVoltage, double frequency, double resonance, double sampleRate,
                   bool highPass, double sourceConductance = OtaSvfNetwork::kDefaultSourceConductance,
                   double referenceSourceConductance = OtaSvfNetwork::kDefaultSourceConductance) noexcept
    {
        OtaSvfNetwork network;
        network.Configure(sampleRate, sourceConductance, referenceSourceConductance);
        network.SetResonance(resonance);
        return Process(sourceVoltage, frequency, highPass, network);
    }

    // Two filters solved side-by-side in Double2 lanes with exact scalar parity
    // and per-lane fallback for floor frequencies or unconverged Newton steps.
    static void ProcessPair(OtaSvf& first, OtaSvf& second,
                            double firstSource, double secondSource,
                            double firstFrequency, double secondFrequency,
                            bool highPass, const OtaSvfNetwork& network,
                            double& firstOut, double& secondOut) noexcept
    {
        if (!(network.fs > 0.0) || !math::IsFinite(network.fs) || !(network.divisor > 0.0))
        {
            firstOut = 0.0;
            secondOut = 0.0;
            return;
        }
        if (!math::IsFinite(firstSource))
            firstSource = 0.0;
        if (!math::IsFinite(secondSource))
            secondSource = 0.0;
        if (!(firstFrequency == firstFrequency))
            firstFrequency = 0.0;
        if (!(secondFrequency == secondFrequency))
            secondFrequency = 0.0;
        if (firstFrequency <= network.frequencyFloor || secondFrequency <= network.frequencyFloor)
        {
            firstOut = first.Process(firstSource, firstFrequency, highPass, network);
            secondOut = second.Process(secondSource, secondFrequency, highPass, network);
            return;
        }

        const double ratio = network.ratio;
        const double qBlend = network.qBlend;
        const double sourceBlend = network.sourceBlend;
        const double divisor = network.divisor;
        const double effectiveDamping = network.effectiveDamping;
        const double linear = network.linear;

        const math::Double2 sz = math::Double2::Of(first.sz, second.sz);
        const math::Double2 sy = math::Double2::Of(first.sy, second.sy);
        const math::Double2 input = (2.0 * ratio) * math::Double2::Of(firstSource, secondSource);
        const math::Double2 qConstant = ((1.0 - qBlend) * sz + qBlend * (1.0 - sourceBlend) * (input - ratio * sy))
                                      / divisor;

        const math::Double2 nonlinear = NonlinearGainPair(first, second, firstFrequency, secondFrequency, network);
        const double firstNonlinear = nonlinear[0];
        const double secondNonlinear = nonlinear[1];
        const math::Double2 decramp = math::Double2::Of(first.cachedDecramp, second.cachedDecramp);
        const math::Double2 sl = math::Double2::Of(first.sl, second.sl);
        const math::Double2 sb = math::Double2::Of(first.sb, second.sb);
        math::Double2 tb = math::Double2::Of(first.previousTanhB, second.previousTanhB);
        math::Double2 b = math::Double2::Of(first.previousB, second.previousB);
        math::Double2 tanhArgument = b;
        math::Double2 tanhValue = tb;

        int iteration = 0;
        bool conv0 = false;
        bool conv1 = false;
        while (iteration < 7)
        {
            tanhArgument = b;
            tanhValue = tb;
            const math::Double2 lIter = sl + nonlinear * tb + linear * b;
            const math::Double2 h = qConstant - effectiveDamping * b - lIter;
            const math::Double2 th = math::Tanh(h);
            const math::Double2 residual = b - sb - nonlinear * th - linear * h;
            const math::Double2 dl = nonlinear * (1.0 - tb * tb) + linear;
            const math::Double2 derivative = 1.0 + (nonlinear * (1.0 - th * th) + linear) * (effectiveDamping + dl);
            const math::Double2 delta = residual / derivative;
            b -= delta;
            ++iteration;
            conv0 = math::Abs(delta[0]) < kTolerance;
            conv1 = math::Abs(delta[1]) < kTolerance;
            if (conv0 || conv1 || iteration == 7)
                break;
            tb = math::Tanh(b);
        }

        if (!conv0)
        {
            double lane = b[0];
            double arg = tanhArgument[0];
            double val = tanhValue[0];
            first.Solve(iteration, lane, arg, val, firstNonlinear, qConstant[0], effectiveDamping, linear);
            b.v[0] = lane;
            tanhArgument.v[0] = arg;
            tanhValue.v[0] = val;
        }
        if (!conv1)
        {
            double lane = b[1];
            double arg = tanhArgument[1];
            double val = tanhValue[1];
            second.Solve(iteration, lane, arg, val, secondNonlinear, qConstant[1], effectiveDamping, linear);
            b.v[1] = lane;
            tanhArgument.v[1] = arg;
            tanhValue.v[1] = val;
        }

        const math::Double2 step = b - tanhArgument;
        math::Double2 tanhB = tanhValue + (1.0 - tanhValue * tanhValue) * step;
        if (!(math::Abs(step[0]) < kTolerance))
            tanhB.v[0] = math::Tanh(b[0]);
        if (!(math::Abs(step[1]) < kTolerance))
            tanhB.v[1] = math::Tanh(b[1]);

        first.previousTanhB = tanhB[0];
        second.previousTanhB = tanhB[1];
        const math::Double2 l = sl + nonlinear * tanhB + linear * b;
        const math::Double2 z = qConstant + network.qBand * b;
        const math::Double2 h = z - 2.0 * b - l;
        const math::Double2 y = (1.0 - sourceBlend) * sy + sourceBlend * (-z + 2.0 * b) + network.sourceInput * input;
        const math::Double2 nextSb = 2.0 * b - sb;
        const math::Double2 nextSl = 2.0 * l - sl;
        const math::Double2 nextSz = 2.0 * z - sz;
        const math::Double2 nextSy = 2.0 * y - sy;
        const math::Double2 out = highPass ? h : (l - decramp * h);
        if (!math::IsFinite(nextSb[0]) || !math::IsFinite(nextSl[0])
            || !math::IsFinite(nextSz[0]) || !math::IsFinite(nextSy[0]) || !math::IsFinite(out[0]))
        {
            first.Reset();
            firstOut = 0.0;
        }
        else
        {
            first.sb = nextSb[0];
            first.sl = nextSl[0];
            first.sz = nextSz[0];
            first.sy = nextSy[0];
            first.previousB = b[0];
            firstOut = out[0];
        }
        if (!math::IsFinite(nextSb[1]) || !math::IsFinite(nextSl[1])
            || !math::IsFinite(nextSz[1]) || !math::IsFinite(nextSy[1]) || !math::IsFinite(out[1]))
        {
            second.Reset();
            secondOut = 0.0;
        }
        else
        {
            second.sb = nextSb[1];
            second.sl = nextSl[1];
            second.sz = nextSz[1];
            second.sy = nextSy[1];
            second.previousB = b[1];
            secondOut = out[1];
        }
    }

    static math::Double2 ProcessPair(OtaSvf& first, OtaSvf& second,
                                     math::Double2 source, math::Double2 frequency,
                                     bool highPass, const OtaSvfNetwork& network) noexcept
    {
        double o0 = 0.0;
        double o1 = 0.0;
        ProcessPair(first, second, source[0], source[1], frequency[0], frequency[1], highPass, network, o0, o1);
        return math::Double2::Of(o0, o1);
    }

    // Four filters as two interleaved Double2 Newton chains using division-free
    // TanhEstrin (with bracketed fallback), falling back to ProcessPair when
    // any channel is at or below the frequency floor.
    static void ProcessQuad(OtaSvf* const filters[4],
                            const double* source,
                            const double* frequency,
                            bool highPass,
                            const OtaSvfNetwork& network,
                            double* out) noexcept
    {
        if (!(network.fs > 0.0) || !math::IsFinite(network.fs) || !(network.divisor > 0.0))
        {
            out[0] = out[1] = out[2] = out[3] = 0.0;
            return;
        }
        double safeSource[4];
        double safeFreq[4];
        for (int i = 0; i < 4; ++i)
        {
            safeSource[i] = math::IsFinite(source[i]) ? source[i] : 0.0;
            safeFreq[i] = (frequency[i] == frequency[i]) ? frequency[i] : 0.0;
        }
        const bool low0 = safeFreq[0] <= network.frequencyFloor || safeFreq[1] <= network.frequencyFloor;
        const bool low1 = safeFreq[2] <= network.frequencyFloor || safeFreq[3] <= network.frequencyFloor;
        if (low0 || low1)
        {
            auto runActivePair = [&](int offset) noexcept {
                PairSolve p;
                BeginPair(p, *filters[offset], *filters[offset + 1],
                          safeSource[offset], safeSource[offset + 1],
                          safeFreq[offset], safeFreq[offset + 1], network);
                const double effectiveDamping = network.effectiveDamping;
                const double linear = network.linear;
                do
                {
                    StepPairEstrin(p, effectiveDamping, linear);
                } while (p.running);
                EndPairEstrin(p, highPass, network, out[offset], out[offset + 1]);
            };
            if (low0)
                ProcessPair(*filters[0], *filters[1], safeSource[0], safeSource[1], safeFreq[0], safeFreq[1],
                            highPass, network, out[0], out[1]);
            else
                runActivePair(0);
            if (low1)
                ProcessPair(*filters[2], *filters[3], safeSource[2], safeSource[3], safeFreq[2], safeFreq[3],
                            highPass, network, out[2], out[3]);
            else
                runActivePair(2);
            return;
        }
        PairSolve x;
        PairSolve y;
        BeginPair(x, *filters[0], *filters[1], safeSource[0], safeSource[1], safeFreq[0], safeFreq[1], network);
        BeginPair(y, *filters[2], *filters[3], safeSource[2], safeSource[3], safeFreq[2], safeFreq[3], network);
        const double effectiveDamping = network.effectiveDamping;
        const double linear = network.linear;
        do
        {
            if (x.running)
                StepPairEstrin(x, effectiveDamping, linear);
            if (y.running)
                StepPairEstrin(y, effectiveDamping, linear);
        } while (x.running || y.running);
        EndPairEstrin(x, highPass, network, out[0], out[1]);
        EndPairEstrin(y, highPass, network, out[2], out[3]);
    }

private:
    static math::Double2 NonlinearGainPair(OtaSvf& first, OtaSvf& second,
                                           double firstFrequency, double secondFrequency,
                                           const OtaSvfNetwork& network) noexcept
    {
        if (!(network.fs > 0.0) || !math::IsFinite(network.fs))
        {
            first.cachedDecramp = 0.0;
            second.cachedDecramp = 0.0;
            return math::Double2::Splat(0.0);
        }
        const double maxCutoff = kPrewarpCeiling * network.fs;
        const double c0 = math::Clamp(firstFrequency == firstFrequency ? firstFrequency : 0.0, 0.0, maxCutoff);
        const double c1 = math::Clamp(secondFrequency == secondFrequency ? secondFrequency : 0.0, 0.0, maxCutoff);
        const bool miss0 = (c0 != first.cachedCutoff || network.fs != first.cachedRate
                            || network.damping != first.cachedDamping || network.linear != first.cachedLinear);
        const bool miss1 = (c1 != second.cachedCutoff || network.fs != second.cachedRate
                            || network.damping != second.cachedDamping || network.linear != second.cachedLinear);
        if (miss0 && miss1)
        {
            const double knee = kPrewarpKnee * network.fs;
            const math::Double2 cut = math::Double2::Of(c0, c1);
            const math::Double2 t = (math::kPi / network.fs) * cut;
            math::Double2 g {};
            if (c0 <= knee && c1 <= knee)
            {
                g = math::Tan(t);
            }
            else
            {
                const double kneeTan = math::Tan(math::kPi * kPrewarpKnee);
                const double invKnee = 1.0 / knee;
                g = math::Double2::Of(
                    c0 <= knee ? math::Tan(t[0]) : kneeTan * (c0 * invKnee),
                    c1 <= knee ? math::Tan(t[1]) : kneeTan * (c1 * invKnee));
            }
            const math::Double2 nonlin = math::Max(math::Double2::Splat(0.0), g - network.linear);
            const math::Double2 t2 = t * t;
            const math::Double2 dec = (0.69 * t2)
                / math::MulAdd(math::MulAdd(math::Double2::Splat(1.0), math::Double2::Splat(0.63 * network.damping * network.damping), t2),
                               math::Double2::Splat(0.18), t2 * t2);
            first.cachedG = g[0];
            first.cachedNonlinear = nonlin[0];
            first.cachedDecramp = dec[0];
            first.cachedCutoff = c0;
            first.cachedRate = network.fs;
            first.cachedDamping = network.damping;
            first.cachedLinear = network.linear;
            second.cachedG = g[1];
            second.cachedNonlinear = nonlin[1];
            second.cachedDecramp = dec[1];
            second.cachedCutoff = c1;
            second.cachedRate = network.fs;
            second.cachedDamping = network.damping;
            second.cachedLinear = network.linear;
            if (!first.previousTanhReady && !second.previousTanhReady)
            {
                const math::Double2 th = math::Tanh(math::Double2::Of(first.previousB, second.previousB));
                first.previousTanhB = th[0];
                second.previousTanhB = th[1];
                first.previousTanhReady = true;
                second.previousTanhReady = true;
            }
            else
            {
                if (!first.previousTanhReady)
                {
                    first.previousTanhB = math::Tanh(first.previousB);
                    first.previousTanhReady = true;
                }
                if (!second.previousTanhReady)
                {
                    second.previousTanhB = math::Tanh(second.previousB);
                    second.previousTanhReady = true;
                }
            }
            return nonlin;
        }
        return math::Double2::Of(first.NonlinearGain(firstFrequency, network),
                                 second.NonlinearGain(secondFrequency, network));
    }

    struct PairSolve
    {
        OtaSvf* first;
        OtaSvf* second;
        double firstNonlinear;
        double secondNonlinear;
        math::Double2 input;
        math::Double2 nonlinear;
        math::Double2 decramp;
        math::Double2 qConstant;
        math::Double2 sl;
        math::Double2 sb;
        math::Double2 sz;
        math::Double2 sy;
        math::Double2 b;
        math::Double2 tb;
        math::Double2 tanhArgument;
        math::Double2 tanhValue;
        bool converged0;
        bool converged1;
        int iteration;
        bool running;
    };

    static void BeginPair(PairSolve& p, OtaSvf& first, OtaSvf& second,
                          double firstSource, double secondSource,
                          double firstFrequency, double secondFrequency,
                          const OtaSvfNetwork& network) noexcept
    {
        p.first = &first;
        p.second = &second;
        const double ratio = network.ratio;
        const double qBlend = network.qBlend;
        const double sourceBlend = network.sourceBlend;
        const double divisor = network.divisor;
        p.sz = math::Double2::Of(first.sz, second.sz);
        p.sy = math::Double2::Of(first.sy, second.sy);
        p.input = math::Double2::Splat(2.0 * ratio) * math::Double2::Of(firstSource, secondSource);
        p.qConstant = math::MulAdd(math::Double2::Splat(1.0 - qBlend) * p.sz,
                                   math::Double2::Splat(qBlend * (1.0 - sourceBlend)),
                                   math::MulSub(p.input, math::Double2::Splat(ratio), p.sy))
                    / math::Double2::Splat(divisor);
        p.nonlinear = NonlinearGainPair(first, second, firstFrequency, secondFrequency, network);
        p.firstNonlinear = p.nonlinear[0];
        p.secondNonlinear = p.nonlinear[1];
        p.decramp = math::Double2::Of(first.cachedDecramp, second.cachedDecramp);
        p.sl = math::Double2::Of(first.sl, second.sl);
        p.sb = math::Double2::Of(first.sb, second.sb);
        p.tb = math::Double2::Of(first.previousTanhB, second.previousTanhB);
        p.b = math::Double2::Of(first.previousB, second.previousB);
        p.tanhArgument = p.b;
        p.tanhValue = p.tb;
        p.converged0 = false;
        p.converged1 = false;
        p.iteration = 0;
        p.running = true;
    }

    static void StepPairEstrin(PairSolve& p, double effectiveDamping, double linear) noexcept
    {
        const math::Double2 vLinear = math::Double2::Splat(linear);
        const math::Double2 vDamping = math::Double2::Splat(effectiveDamping);
        const math::Double2 vOne = math::Double2::Splat(1.0);
        p.tanhArgument = p.b;
        p.tanhValue = p.tb;
        const math::Double2 lIter = math::MulAdd(math::MulAdd(p.sl, p.nonlinear, p.tb), vLinear, p.b);
        const math::Double2 h = math::MulSub(p.qConstant, vDamping, p.b) - lIter;
        const math::Double2 th = math::TanhEstrin(h);
        const math::Double2 residual = math::MulSub(math::MulSub(p.b - p.sb, p.nonlinear, th), vLinear, h);
        const math::Double2 dl = math::MulAdd(vLinear, p.nonlinear, math::MulSub(vOne, p.tb, p.tb));
        const math::Double2 derivative = math::MulAdd(
            vOne, math::MulAdd(vLinear, p.nonlinear, math::MulSub(vOne, th, th)), vDamping + dl);
        const math::Double2 delta = residual / derivative;
        p.b -= delta;
        ++p.iteration;
        const math::Double2 absDelta = math::Abs(delta);
        p.converged0 = absDelta[0] < kTolerance;
        p.converged1 = absDelta[1] < kTolerance;
        if (p.converged0 || p.converged1 || p.iteration == 7)
            p.running = false;
        else
            p.tb = math::TanhEstrin(p.b);
    }

    static void EndPairEstrin(PairSolve& p, bool highPass, const OtaSvfNetwork& network,
                              double& firstOut, double& secondOut) noexcept
    {
        const double effectiveDamping = network.effectiveDamping;
        const double linear = network.linear;
        OtaSvf& first = *p.first;
        OtaSvf& second = *p.second;
        math::Double2 b = p.b;
        math::Double2 tanhArgument = p.tanhArgument;
        math::Double2 tanhValue = p.tanhValue;
        if (!p.converged0)
        {
            double lane = b[0];
            double arg = tanhArgument[0];
            double val = tanhValue[0];
            first.Solve<true>(p.iteration, lane, arg, val, p.firstNonlinear, p.qConstant[0], effectiveDamping, linear);
            b.v[0] = lane;
            tanhArgument.v[0] = arg;
            tanhValue.v[0] = val;
        }
        if (!p.converged1)
        {
            double lane = b[1];
            double arg = tanhArgument[1];
            double val = tanhValue[1];
            second.Solve<true>(p.iteration, lane, arg, val, p.secondNonlinear, p.qConstant[1], effectiveDamping, linear);
            b.v[1] = lane;
            tanhArgument.v[1] = arg;
            tanhValue.v[1] = val;
        }
        const math::Double2 step = b - tanhArgument;
        math::Double2 tanhB = math::MulAdd(
            tanhValue, math::MulSub(math::Double2::Splat(1.0), tanhValue, tanhValue), step);
        const math::Double2 absStep = math::Abs(step);
        const bool near0 = absStep[0] < kTolerance;
        const bool near1 = absStep[1] < kTolerance;
        if (!(near0 && near1))
        {
            tanhB = math::Double2::Of(near0 ? tanhB[0] : math::TanhEstrin(b[0]),
                                      near1 ? tanhB[1] : math::TanhEstrin(b[1]));
        }
        first.previousTanhB = tanhB[0];
        second.previousTanhB = tanhB[1];
        const math::Double2 vLinear = math::Double2::Splat(linear);
        const math::Double2 l = math::MulAdd(math::MulAdd(p.sl, p.nonlinear, tanhB), vLinear, b);
        const double sourceBlend = network.sourceBlend;
        const math::Double2 z = math::MulAdd(p.qConstant, math::Double2::Splat(network.qBand), b);
        const math::Double2 vTwo = math::Double2::Splat(2.0);
        const math::Double2 h = math::MulSub(z, vTwo, b) - l;
        const math::Double2 y = math::MulAdd(
            math::MulAdd(math::Double2::Splat(1.0 - sourceBlend) * p.sy,
                         math::Double2::Splat(sourceBlend), math::MulAdd(-z, vTwo, b)),
            math::Double2::Splat(network.sourceInput), p.input);
        const math::Double2 nextSb = vTwo * b - p.sb;
        const math::Double2 nextSl = vTwo * l - p.sl;
        const math::Double2 nextSz = vTwo * z - p.sz;
        const math::Double2 nextSy = vTwo * y - p.sy;
        const math::Double2 out = highPass ? h : math::MulSub(l, p.decramp, h);
        if (!math::IsFinite(nextSb[0]) || !math::IsFinite(nextSl[0])
            || !math::IsFinite(nextSz[0]) || !math::IsFinite(nextSy[0]) || !math::IsFinite(out[0]))
        {
            first.Reset();
            firstOut = 0.0;
        }
        else
        {
            first.sb = nextSb[0];
            first.sl = nextSl[0];
            first.sz = nextSz[0];
            first.sy = nextSy[0];
            first.previousB = b[0];
            firstOut = out[0];
        }
        if (!math::IsFinite(nextSb[1]) || !math::IsFinite(nextSl[1])
            || !math::IsFinite(nextSz[1]) || !math::IsFinite(nextSy[1]) || !math::IsFinite(out[1]))
        {
            second.Reset();
            secondOut = 0.0;
        }
        else
        {
            second.sb = nextSb[1];
            second.sl = nextSl[1];
            second.sz = nextSz[1];
            second.sy = nextSy[1];
            second.previousB = b[1];
            secondOut = out[1];
        }
    }

    double SettledLow(double b, double tanhArgument, double tanhValue,
                      double nonlinear, double linear) noexcept
    {
        const double step = b - tanhArgument;
        const double tanhB = math::Abs(step) < kTolerance
                           ? tanhValue + (1.0 - tanhValue * tanhValue) * step
                           : math::Tanh(b);
        previousTanhB = tanhB;
        return sl + nonlinear * tanhB + linear * b;
    }

    template <bool UseEstrin = false>
    void Solve(int iteration, double& b, double& tanhArgument, double& tanhValue,
               double nonlinear, double qConstant, double effectiveDamping, double linear) const noexcept
    {
        const auto evalTanh = [](double x) noexcept {
            if constexpr (UseEstrin)
                return math::TanhEstrin(x);
            else
                return math::Tanh(x);
        };
        for (; iteration < 7; ++iteration)
        {
            const double tb = (iteration == 0) ? previousTanhB : evalTanh(b);
            tanhArgument = b;
            tanhValue = tb;
            const double lIter = sl + nonlinear * tb + linear * b;
            const double h = qConstant - effectiveDamping * b - lIter;
            const double th = evalTanh(h);
            const double residual = b - sb - nonlinear * th - linear * h;
            const double dl = nonlinear * (1.0 - tb * tb) + linear;
            const double derivative = 1.0 + (nonlinear * (1.0 - th * th) + linear) * (effectiveDamping + dl);
            const double delta = residual / derivative;
            b -= delta;
            if (math::Abs(delta) < kTolerance)
                return;
        }
        b = SolveBracketed<UseEstrin>(b, nonlinear, qConstant, effectiveDamping, linear);
        tanhArgument = b;
        tanhValue = evalTanh(b);
    }

    template <bool UseEstrin = false>
    double SolveBracketed(double b, double nonlinear, double qConstant,
                          double effectiveDamping, double linear) const noexcept
    {
        const auto evalTanh = [](double x) noexcept {
            if constexpr (UseEstrin)
                return math::TanhEstrin(x);
            else
                return math::Tanh(x);
        };
        const auto evaluate = [&](double x, double& derivative) noexcept {
            const double tx = evalTanh(x);
            const double h = qConstant - effectiveDamping * x - (sl + nonlinear * tx + linear * x);
            const double th = evalTanh(h);
            derivative = 1.0 + (nonlinear * (1.0 - th * th) + linear)
                             * (effectiveDamping + nonlinear * (1.0 - tx * tx) + linear);
            return x - sb - nonlinear * th - linear * h;
        };

        double derivative = 1.0;
        double residual = evaluate(b, derivative);
        double low = residual > 0.0 ? (b - residual) : b;
        double high = residual > 0.0 ? b : (b - residual);
        double delta = high - low;
        for (int iteration = 0; iteration < 64; ++iteration)
        {
            const double newton = residual / derivative;
            double next = b - newton;
            if (!(next > low && next < high) || math::Abs(2.0 * newton) > math::Abs(delta))
                next = 0.5 * (low + high);
            delta = next - b;
            b = next;
            if (math::Abs(delta) < kTolerance)
                break;
            residual = evaluate(b, derivative);
            if (residual > 0.0)
                high = b;
            else
                low = b;
        }
        return b;
    }
};

} // namespace protocodus::dsp::filters
