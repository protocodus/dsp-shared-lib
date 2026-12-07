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
    double resonance = 0.0;
    double damping = 0.0;
    double qBand = 0.0;
    double effectiveDamping = 0.0;
    bool resonanceReady = false;

    void Configure(double sampleRate,
                   double sourceConductance = kDefaultSourceConductance,
                   double referenceSourceConductance = kDefaultSourceConductance,
                   double integratorCapacitance = kDefaultIntegratorCapacitance,
                   double feedResistance = kDefaultFeedResistance) noexcept
    {
        fs = sampleRate > 0.0 && math::IsFinite(sampleRate) ? sampleRate : 48000.0;
        conductance = sourceConductance + kFeedbackConductance;
        referenceConductance = referenceSourceConductance + kFeedbackConductance;
        ratio = sourceConductance / conductance;
        qBlend = conductance / (conductance + 2.0 * fs * kFeedbackCapacitance);
        sourceBlend = sourceConductance / (sourceConductance + 2.0 * fs * kSourceCapacitance);
        divisor = 1.0 - qBlend * ratio * sourceBlend;
        const bool hasFeed = integratorCapacitance > 0.0 && feedResistance > 0.0;
        linear = hasFeed ? (1.0 / (2.0 * fs * integratorCapacitance * feedResistance)) : 0.0;
        frequencyFloor = hasFeed ? (1.0 / (math::kTwoPi * integratorCapacitance * feedResistance)) : 0.0;
        sourceInput = conductance / (sourceConductance + 2.0 * fs * kSourceCapacitance);
        resonanceReady = false;
    }

    // Normalized resonance in [0, 1]: d = 2 * 10^(-resonance), matching Q = 0.5..5.
    void SetResonance(double value) noexcept
    {
        const double clamped = math::Clamp(value, 0.0, 1.0);
        if (resonanceReady && clamped == resonance)
            return;
        damping = 2.0 * math::Exp10(-clamped) * referenceConductance / conductance;
        qBand = qBlend * (2.0 - damping - 2.0 * ratio * sourceBlend) / divisor;
        effectiveDamping = (2.0 * (1.0 - qBlend) + qBlend * damping) / divisor;
        resonance = clamped;
        resonanceReady = true;
    }

    // Direct damping (1/Q) control for general SVF usage.
    void SetDamping(double dampingValue) noexcept
    {
        const double d = math::Max(1.0e-4, dampingValue);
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
        cachedG = 0.0;
        cachedNonlinear = 0.0;
        cachedDecramp = 0.0;
    }

    double NonlinearGain(double frequency, const OtaSvfNetwork& network) noexcept
    {
        const double cutoff = math::Clamp(frequency, 0.0, kPrewarpCeiling * network.fs);
        if (cutoff != cachedCutoff || network.fs != cachedRate || network.damping != cachedDamping)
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
        sb = 2.0 * b - sb;
        sl = 2.0 * l - sl;
        sz = 2.0 * z - sz;
        sy = 2.0 * y - sy;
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

        const double firstNonlinear = first.NonlinearGain(firstFrequency, network);
        const double secondNonlinear = second.NonlinearGain(secondFrequency, network);
        const math::Double2 nonlinear = math::Double2::Of(firstNonlinear, secondNonlinear);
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
        first.sb = nextSb[0];
        second.sb = nextSb[1];
        first.sl = nextSl[0];
        second.sl = nextSl[1];
        first.sz = nextSz[0];
        second.sz = nextSz[1];
        first.sy = nextSy[0];
        second.sy = nextSy[1];
        first.previousB = b[0];
        second.previousB = b[1];

        const math::Double2 out = highPass ? h : (l - decramp * h);
        firstOut = out[0];
        secondOut = out[1];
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

private:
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

    void Solve(int iteration, double& b, double& tanhArgument, double& tanhValue,
               double nonlinear, double qConstant, double effectiveDamping, double linear) const noexcept
    {
        for (; iteration < 7; ++iteration)
        {
            const double tb = (iteration == 0) ? previousTanhB : math::Tanh(b);
            tanhArgument = b;
            tanhValue = tb;
            const double lIter = sl + nonlinear * tb + linear * b;
            const double h = qConstant - effectiveDamping * b - lIter;
            const double th = math::Tanh(h);
            const double residual = b - sb - nonlinear * th - linear * h;
            const double dl = nonlinear * (1.0 - tb * tb) + linear;
            const double derivative = 1.0 + (nonlinear * (1.0 - th * th) + linear) * (effectiveDamping + dl);
            const double delta = residual / derivative;
            b -= delta;
            if (math::Abs(delta) < kTolerance)
                return;
        }
        b = SolveBracketed(b, nonlinear, qConstant, effectiveDamping, linear);
        tanhArgument = b;
        tanhValue = math::Tanh(b);
    }

    double SolveBracketed(double b, double nonlinear, double qConstant,
                          double effectiveDamping, double linear) const noexcept
    {
        const auto evaluate = [&](double x, double& derivative) noexcept {
            const double tx = math::Tanh(x);
            const double h = qConstant - effectiveDamping * x - (sl + nonlinear * tx + linear * x);
            const double th = math::Tanh(h);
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
