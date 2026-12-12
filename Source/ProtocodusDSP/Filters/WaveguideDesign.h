#pragma once

// A travelling string's measured loss and stiff-string dispersion.
// Coefficients are designed in double and stored at the loop's float precision.
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/Complex.h"
#include "ProtocodusDSP/Math/FastMath.h"

#include <array>
#include <cstddef>
#include <initializer_list>

namespace protocodus::dsp::filters {

// Decay times to -60 dB in seconds, before the extra winding loss in dB/s.
struct WaveguideLossTargets
{
    double openHz, t60Fundamental, t60EighthHarmonic, highHz, t60High;
    double wrapHz, wrapLoss;
};

// gain (1 + zero z^-1) / (1 + pole z^-1) followed by the winding lowpass.
struct WaveguideLoss
{
    float gain = 0.0f, zero = 0.0f, pole = 0.0f, wrapPole = 0.0f;
};

// Limit the fitted ratio before solving for the root, or allow the root
// itself to approach the unit circle for low corners at high sample rates.
enum class WaveguideRootLimit { Ratio, Root };

// Phase delays in samples at positive angular frequency omega, in radians/sample.
inline double WaveguideAllpassDelay(double omega, double s, double c, double a) noexcept
{
    const double phase = -math::Atan2(s, a + c) + math::Atan2(a * s, 1.0 + a * c);
    return -phase / omega;
}

inline double WaveguideLossDelay(double omega, double s, double c, double zero, double pole) noexcept
{
    return (math::Atan2(zero * s, 1.0 + zero * c) - math::Atan2(pole * s, 1.0 + pole * c)) / omega;
}

inline math::Complex WaveguideWrapResponse(double s, double c, double p) noexcept
{
    return (1.0 - p) / (1.0 - p * math::Complex(c, -s));
}

// Fit the fundamental, eighth harmonic and high-frequency decay per round
// trip. The caller supplies the fraction of the open-string loss at this
// tension and length. Rejected inputs and exact singularities give
// zero gain. The caller must supply physically consistent decay targets
// and check passivity for its operating range before closing the loop.
inline WaveguideLoss DesignWaveguideLoss(const WaveguideLossTargets& spec, double share,
                                         double sampleRate, WaveguideRootLimit limit) noexcept
{
    for (double value : {spec.openHz, spec.t60Fundamental, spec.t60EighthHarmonic,
                         spec.highHz, spec.t60High, sampleRate, share})
        if (!(value > 0.0 && math::IsFinite(value)))
            return {};
    if (spec.openHz >= sampleRate / 16.0 || !(spec.wrapLoss >= 0.0 && math::IsFinite(spec.wrapLoss))
        || (spec.wrapLoss > 0.0 && !(spec.wrapHz > 0.0 && math::IsFinite(spec.wrapHz))))
        return {};
    constexpr double pi = math::kPi;
    // Keep poles strictly inside the unit circle after rounding to float.
    constexpr double floatEdge = 1.0 - 1.0 / 16777216.0;
    WaveguideLoss result;
    const double period = 1.0 / spec.openHz;
    {
        // |1 - p e^-jw|^2 / (1 - p)^2 = 1 + 4 p sin^2(w/2) / (1 - p)^2 is the
        // lowpass's loss at w; set to the wraps' share of a trip at wrapHz,
        // it is a quadratic in p with one root inside the circle.
        const double trip = spec.wrapLoss * share * period;
        double p = 0.0;
        if (trip > 0.0)
        {
            const double s = math::Sin(pi * math::Min(spec.wrapHz, 0.45 * sampleRate) / sampleRate);
            const double k = math::Expm1(trip * (math::Log(10.0) / 10.0)) / (4.0 * s * s);
            if (k > 0.0 && math::IsFinite(k))
            {
                // Rationalized root avoids 0/0 near trip -> 0 and clamps tiny
                // underflow/subnormal poles cleanly to 0.
                p = (2.0 * k) / ((2.0 * k + 1.0) + math::Sqrt(4.0 * k + 1.0));
                if (!(p >= 1e-9))
                    p = 0.0;
            }
        }
        result.wrapPole = static_cast<float>(math::Min(p, floatEdge));
    }
    const double d1 = -60.0 / spec.t60Fundamental;
    const double d8 = -60.0 / spec.t60EighthHarmonic;
    const double dh = -60.0 / spec.t60High;
    const auto perTrip = [&](double decibelsPerSecond) {
        return math::Pow(10.0, decibelsPerSecond * share * period / 20.0);
    };
    const double w1 = 2.0 * pi * spec.openHz / sampleRate;
    // |H|^2 (1 + a^2 + 2a cos w) = k^2 (1 + b^2) + 2 k^2 b cos w at the
    // three points is linear in P = 1 + a^2, Q = 2a and S = 2 k^2 b once
    // k^2 (1 + b^2) is set to 1; the roots inside the unit circle follow.
    const double w[3] = {w1, 8.0 * w1, 2.0 * pi * math::Min(spec.highHz, 0.45 * sampleRate) / sampleRate};
    if (w[2] == w[1] || w[2] == w[0])
        return {};
    const double d[3] = {d1, d8, dh};
    double c[3], g[3];
    for (int i = 0; i < 3; ++i)
    {
        c[i] = math::Cos(w[i]);
        const double amplitude = perTrip(d[i]);
        g[i] = amplitude * amplitude;
    }
    double m[3][4];
    for (int i = 0; i < 3; ++i)
    {
        m[i][0] = g[i];
        m[i][1] = g[i] * c[i];
        m[i][2] = -c[i];
        m[i][3] = 1.0;
    }
    for (int col = 0; col < 3; ++col)
    {
        int best = col;
        for (int row = col + 1; row < 3; ++row)
            if (math::Abs(m[row][col]) > math::Abs(m[best][col]))
                best = row;
        if (m[best][col] == 0.0 || !math::IsFinite(m[best][col]))
            return {};
        for (int k = 0; k < 4; ++k)
        {
            const double t = m[col][k];
            m[col][k] = m[best][k];
            m[best][k] = t;
        }
        for (int row = 0; row < 3; ++row)
            if (row != col)
            {
                const double f = m[row][col] / m[col][col];
                for (int k = col; k < 4; ++k)
                    m[row][k] -= f * m[col][k];
            }
    }
    const double p = m[0][3] / m[0][0], q = m[1][3] / m[1][1], s = m[2][3] / m[2][2];
    const auto root = [&](double ratio) {
        // Solve ratio = 2x / (1 + x^2) for the root inside the unit circle.
        if (!math::IsFinite(ratio) || ratio == 0.0)
            return 0.0;
        constexpr double edge = 1.0 - 1e-9;
        if (limit == WaveguideRootLimit::Ratio)
            ratio = math::Clamp(ratio, -0.9999, 0.9999);
        else if (math::Abs(ratio) >= 1.0)
            return ratio > 0.0 ? edge : -edge;
        const double x = (1.0 - math::Sqrt(math::Max(0.0, 1.0 - ratio * ratio))) / ratio;
        const double bound = limit == WaveguideRootLimit::Ratio ? floatEdge : edge;
        return math::Clamp(x, -bound, bound);
    };
    if (!(p > 0.0 && math::IsFinite(p) && math::IsFinite(q) && math::IsFinite(s)))
        return {};
    const double pole = root(q / p);
    const double scale = (1.0 + pole * pole) / p;
    const double zero = root(s);
    result.gain = static_cast<float>(math::Sqrt(scale / (1.0 + zero * zero)));
    result.zero = static_cast<float>(math::Clamp(zero, -floatEdge, floatEdge));
    result.pole = static_cast<float>(math::Clamp(pole, -floatEdge, floatEdge));
    return math::IsFinite(result.gain) ? result : WaveguideLoss {};
}

// Minimise squared fractional period error over harmonics 2..15 below
// 4 kHz in harmonic frequency. Subtract the filter delays to tune the
// fundamental. A nonpositive section count or negative stiffness disables
// the fit. Use a negative search limit strictly inside the unit circle.
// Keep the bound constant. A runtime value can round the initial
// golden-section point differently on x86-64 and change close decisions.
template<int LowerNumerator, int Denominator = 1000>
inline float FitWaveguideDispersion(double sampleRate, double f0, double stiffnessNow,
                                    const WaveguideLoss& loss, int dispersionSections) noexcept
{
    static_assert(Denominator > 0 && LowerNumerator < 0 && LowerNumerator > -Denominator,
                  "Dispersion bound must lie strictly between -1 and 0");
    constexpr double minimumCoefficient = static_cast<double>(LowerNumerator) / Denominator;
    if (!(f0 > 0.0 && math::IsFinite(f0) && sampleRate > 0.0 && math::IsFinite(sampleRate)
          && stiffnessNow >= 0.0 && math::IsFinite(stiffnessNow) && dispersionSections > 0))
        return 0.0f;
    // Bound the harmonic count before conversion for very low fundamentals.
    const int upper = static_cast<int>(math::Min(15.0, 4000.0 / f0));
    if (upper < 2 || f0 > 0.45 * sampleRate)
        return 0.0f;
    constexpr double pi = math::kPi;
    const double ideal = f0 / math::Sqrt(1.0 + stiffnessNow);
    const double w1 = 2.0 * pi * f0 / sampleRate;
    const double zero = loss.zero, pole = loss.pole;
    double s1 = 0.0, c1 = 0.0;
    math::SinCos(w1, s1, c1);
    const bool hasWrap = loss.wrapPole != 0.0f;
    // Compute the fixed phases once for all 42 trials. Keep loss and
    // wrap separate to preserve (base + loss) - wrap + dispersion.
    const double fundamentalDelay = sampleRate / f0 - WaveguideLossDelay(w1, s1, c1, zero, pole)
        + (hasWrap ? math::Arg(WaveguideWrapResponse(s1, c1, loss.wrapPole)) / w1 : 0.0);
    struct Partial
    {
        double omega, sine, cosine, lossDelay, wrapDelay, period;
    };
    std::array<Partial, 14> partials {};
    int partialCount = 0;
    for (int n = 2; n <= upper; ++n)
    {
        const double fn = n * ideal * math::Sqrt(1.0 + stiffnessNow * n * n);
        if (fn > 0.45 * sampleRate)
            break;
        const double wn = 2.0 * pi * fn / sampleRate;
        double sn = 0.0, cn = 0.0;
        math::SinCos(wn, sn, cn);
        partials[static_cast<std::size_t>(partialCount++)] = {
            wn, sn, cn, WaveguideLossDelay(wn, sn, cn, zero, pole),
            hasWrap ? math::Arg(WaveguideWrapResponse(sn, cn, loss.wrapPole)) / wn : 0.0, n * sampleRate / fn};
    }
    // If stretching puts every target above the cutoff, retain the
    // original zero-error tie break in the search. At low sample rates
    // an exact zero here changes the saved allpass state on retuning.
    const auto error = [&](double a) {
        const double base = fundamentalDelay - dispersionSections * WaveguideAllpassDelay(w1, s1, c1, a);
        double sum = 0.0;
        for (int k = 0; k < partialCount; ++k)
        {
            const Partial& partial = partials[static_cast<std::size_t>(k)];
            const double loop = base + partial.lossDelay - partial.wrapDelay
                + dispersionSections * WaveguideAllpassDelay(partial.omega, partial.sine, partial.cosine, a);
            // A loop delay off by d samples puts partial n off by d/loop of
            // its frequency.
            const double relative = loop / partial.period - 1.0;
            sum += relative * relative;
        }
        return sum;
    };
    double low = minimumCoefficient, high = 0.0;
    constexpr double golden = 0.6180339887498949;
    double x1 = high - golden * (high - low), x2 = low + golden * (high - low);
    double e1 = error(x1), e2 = error(x2);
    for (int i = 0; i < 40; ++i)
    {
        if (e1 < e2)
        {
            high = x2; x2 = x1; e2 = e1;
            x1 = high - golden * (high - low); e1 = error(x1);
        }
        else
        {
            low = x1; x1 = x2; e1 = e2;
            x2 = low + golden * (high - low); e2 = error(x2);
        }
    }
    return static_cast<float>(0.5 * (low + high));
}

} // namespace protocodus::dsp::filters
