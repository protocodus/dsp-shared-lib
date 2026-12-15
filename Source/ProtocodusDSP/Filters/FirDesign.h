#pragma once

// Clean-room general windowed-sinc linear-phase FIR filter designer and
// symmetric/antisymmetric linear-phase FIR processors (scalar + Double2).
//
// References:
//   - A. V. Oppenheim & R. W. Schafer, "Discrete-Time Signal Processing",
//     Ch. 7 (Windowed FIR design, Type I-IV linear-phase systems).
//   - J. F. Kaiser, "Nonrecursive Digital Filter Design Using the I_0-sinh
//     Window Function", Proc. IEEE ISCAS, pp. 20-23, 1974.
//   - F. J. Harris, "On the Use of Windows for Harmonic Analysis with the
//     Discrete Fourier Transform", Proc. IEEE, Vol. 66, No. 1, 1978.
//   - A. H. Nuttall, "Some Windows with Very Good Sidelobe Behavior",
//     IEEE Trans. ASSP, Vol. 29, No. 1, pp. 84-91, 1981.
//
// Invariants:
//   - Header-only C++17, JUCE-free, zero <cmath>/<cstring>/<complex>/<vector>.
//   - Zero cross-folder dependency on Spectral/ (self-contained windows using
//     Math/FastMath.h::Cos and Math/FastMath.h::BesselI0).
//   - Zero load-time globals, alignof <= 8, O(1) audio-thread-safe Reset().
//   - NaN/+-Inf sanitized on all design parameters and audio inputs.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace protocodus::dsp::filters {

enum class FirWindow
{
    Hann,
    Hamming,
    Blackman,
    BlackmanHarris4,
    BlackmanNuttall4,
    Kaiser,
};

enum class FirSymmetry
{
    Symmetric,     // h[k] == +h[N - 1 - k] (Type I odd / Type II even: LP, HP, BP, BS)
    Antisymmetric, // h[k] == -h[N - 1 - k] (Type III odd / Type IV even: Hilbert, Differentiator)
};

namespace detail {

[[nodiscard]] inline double FirSinc(double x) noexcept
{
    if (!math::IsFinite(x))
        return 0.0;
    if (math::Abs(x) < 1.0e-12)
        return 1.0;
    const double arg = math::kPi * x;
    return math::Sin(arg) / arg;
}

// [estimate] Matches Spectral/Windows.h::detail::kMaxKaiserBeta so FastMath::BesselI0 stays strictly finite.
constexpr double kMaxKaiserBeta = 700.0;

[[nodiscard]] inline double SanitizeKaiserBeta(double beta) noexcept
{
    if (!math::IsFinite(beta) || beta <= 0.0)
        return 0.0;
    return math::Min(beta, kMaxKaiserBeta);
}

[[nodiscard]] inline double FirWindowAt(FirWindow window, std::size_t index, std::size_t numTaps,
                                        double safeBeta, double invI0Beta) noexcept
{
    if (numTaps == 0u || index >= numTaps)
        return 0.0;
    if (numTaps == 1u)
        return 1.0;

    // Fold symmetrically so w[n] == w[N - 1 - n] bit-for-bit.
    const std::size_t mirror = numTaps - 1u - index;
    const std::size_t sym = index < mirror ? index : mirror;
    const double denom = static_cast<double>(numTaps - 1u);

    if (window == FirWindow::Kaiser)
    {
        if (safeBeta <= 0.0)
            return 1.0;
        const double t = (2.0 * static_cast<double>(sym) / denom) - 1.0;
        const double radicand = math::Max(0.0, 1.0 - t * t);
        return math::BesselI0(safeBeta * math::Sqrt(radicand)) * invI0Beta;
    }

    const double phase = math::kTwoPi * static_cast<double>(sym) / denom;
    const double c1 = math::Cos(phase);
    switch (window)
    {
    case FirWindow::Hann:
        return 0.5 - 0.5 * c1;
    case FirWindow::Hamming:
        return 0.54 - 0.46 * c1;
    case FirWindow::Blackman:
    {
        const double c2 = 2.0 * c1 * c1 - 1.0;
        return 0.42 - 0.5 * c1 + 0.08 * c2;
    }
    case FirWindow::BlackmanHarris4:
    {
        const double c2 = 2.0 * c1 * c1 - 1.0;
        const double c3 = c1 * (2.0 * c2 - 1.0);
        return 0.35875 - 0.48829 * c1 + 0.14128 * c2 - 0.01168 * c3;
    }
    case FirWindow::BlackmanNuttall4:
    {
        const double c2 = 2.0 * c1 * c1 - 1.0;
        const double c3 = c1 * (2.0 * c2 - 1.0);
        return 0.3635819 - 0.4891775 * c1 + 0.1365995 * c2 - 0.0106411 * c3;
    }
    case FirWindow::Kaiser:
        break;
    }
    return 1.0;
}

inline void ZeroTaps(double* taps, std::size_t numTaps) noexcept
{
    for (std::size_t i = 0; i < numTaps; ++i)
        taps[i] = 0.0;
}

[[nodiscard]] constexpr std::size_t NextPow2AtLeast8(std::size_t n) noexcept
{
    std::size_t p = 8u;
    while (p < n)
        p <<= 1u;
    return p;
}

template <typename T>
[[nodiscard]] inline T SanitizeFirSample(T x) noexcept
{
    if constexpr (std::is_same_v<T, float>)
        return math::IsFinite(x) ? x : 0.0f;
    else
        return math::IsFinite(x) ? x : 0.0;
}

[[nodiscard]] inline math::Double2 SanitizeFirDouble2(math::Double2 x) noexcept
{
    const double l = math::IsFinite(x.v[0]) ? x.v[0] : 0.0;
    const double r = math::IsFinite(x.v[1]) ? x.v[1] : 0.0;
    return math::Double2::Of(l, r);
}

} // namespace detail

// Evaluate a symmetric window sample w[index] for length numTaps.
[[nodiscard]] inline double EvaluateFirWindow(FirWindow window, std::size_t index,
                                              std::size_t numTaps,
                                              double kaiserBeta = 8.0) noexcept
{
    const double safeBeta = detail::SanitizeKaiserBeta(kaiserBeta);
    const double invI0 = (window == FirWindow::Kaiser && safeBeta > 0.0)
                             ? (1.0 / math::BesselI0(safeBeta))
                             : 1.0;
    return detail::FirWindowAt(window, index, numTaps, safeBeta, invI0);
}

// Kaiser (1974) / Oppenheim & Schafer Eq. 7.63 closed-form beta estimate
// from desired stopband attenuation in dB (positive value, e.g. 60.0 -> ~5.65).
[[nodiscard]] inline double EstimateKaiserBeta(double stopbandDb) noexcept
{
    if (!math::IsFinite(stopbandDb) || stopbandDb <= 21.0)
        return 0.0;
    if (stopbandDb > 50.0)
    {
        const double beta = 0.1102 * (stopbandDb - 8.7);
        return math::Min(beta, 700.0);
    }
    const double excess = stopbandDb - 21.0;
    return 0.5842 * math::Pow(excess, 0.4) + 0.07886 * excess;
}

// Kaiser (1974) / Oppenheim & Schafer Eq. 7.64 closed-form tap-count estimate
// rounded up to an odd Type-I linear-phase tap count (>= 3).
[[nodiscard]] inline std::size_t EstimateKaiserTaps(double stopbandDb,
                                                    double transitionHz,
                                                    double sampleRate) noexcept
{
    if (!math::IsFinite(stopbandDb) || !math::IsFinite(transitionHz)
        || !math::IsFinite(sampleRate) || sampleRate <= 0.0 || transitionHz <= 0.0)
        return 3u;

    if (stopbandDb <= 8.0)
        return 3u;

    const double normTrans = math::Min(transitionHz / sampleRate, 0.5);
    const double deltaOmega = math::kTwoPi * normTrans;
    const double orderF = (stopbandDb - 8.0) / (2.285 * deltaOmega);
    if (!math::IsFinite(orderF) || orderF >= 1048574.0)
        return 1048575u;

    const int orderInt = math::CeilToInt(orderF);
    std::size_t taps = orderInt > 2 ? (static_cast<std::size_t>(orderInt) + 1u) : 3u;
    if ((taps & 1u) == 0u)
        ++taps;
    return taps;
}

// Evaluate complex frequency response H(e^{j 2 pi f / fs}) of an FIR kernel.
inline void EvaluateFirResponse(const double* taps, std::size_t numTaps,
                                double freqHz, double sampleRate,
                                double& realOut, double& imagOut) noexcept
{
    realOut = 0.0;
    imagOut = 0.0;
    if (taps == nullptr || numTaps == 0u || !math::IsFinite(freqHz)
        || !math::IsFinite(sampleRate) || sampleRate <= 0.0)
        return;

    const double omega = math::kTwoPi * (freqHz / sampleRate);
    double re = 0.0;
    double im = 0.0;
    for (std::size_t n = 0; n < numTaps; ++n)
    {
        double s = 0.0;
        double c = 1.0;
        math::SinCos(omega * static_cast<double>(n), s, c);
        re += taps[n] * c;
        im -= taps[n] * s;
    }
    realOut = re;
    imagOut = im;
}

// Design a linear-phase windowed-sinc low-pass FIR filter normalized to exact
// unity DC gain. Supports odd (Type I) and even (Type II) tap counts.
inline bool DesignLowPass(double* taps, std::size_t numTaps,
                          double cutoffHz, double sampleRate,
                          FirWindow window = FirWindow::Kaiser,
                          double kaiserBeta = 8.0) noexcept
{
    if (taps == nullptr || numTaps == 0u)
        return false;
    if (!math::IsFinite(cutoffHz) || !math::IsFinite(sampleRate)
        || sampleRate <= 0.0 || cutoffHz <= 0.0 || cutoffHz >= 0.5 * sampleRate)
    {
        detail::ZeroTaps(taps, numTaps);
        return false;
    }

    if (numTaps == 1u)
    {
        taps[0] = 1.0;
        return true;
    }

    const double fc = cutoffHz / sampleRate;
    const double twoFc = 2.0 * fc;
    const double alpha = 0.5 * static_cast<double>(numTaps - 1u);
    const double safeBeta = detail::SanitizeKaiserBeta(kaiserBeta);
    const double invI0 = (window == FirWindow::Kaiser && safeBeta > 0.0)
                             ? (1.0 / math::BesselI0(safeBeta))
                             : 1.0;

    const std::size_t half = numTaps / 2u;
    double dcSum = 0.0;
    for (std::size_t n = 0; n < half; ++n)
    {
        const double m = static_cast<double>(n) - alpha;
        const double w = detail::FirWindowAt(window, n, numTaps, safeBeta, invI0);
        const double h = twoFc * detail::FirSinc(twoFc * m) * w;
        taps[n] = h;
        taps[numTaps - 1u - n] = h;
        dcSum += 2.0 * h;
    }
    if ((numTaps & 1u) != 0u)
    {
        const double h = twoFc;
        taps[half] = h;
        dcSum += h;
    }

    if (math::Abs(dcSum) <= 1.0e-15 || !math::IsFinite(dcSum))
    {
        detail::ZeroTaps(taps, numTaps);
        return false;
    }

    const double invSum = 1.0 / dcSum;
    for (std::size_t n = 0; n < half; ++n)
    {
        const double scaled = taps[n] * invSum;
        taps[n] = scaled;
        taps[numTaps - 1u - n] = scaled;
    }
    if ((numTaps & 1u) != 0u)
        taps[half] *= invSum;
    return true;
}

// Design a Type-I linear-phase windowed-sinc high-pass FIR filter normalized to
// exact unity Nyquist gain. Requires an odd tap count (Type II even-length
// symmetric filters have a forced zero at Nyquist).
inline bool DesignHighPass(double* taps, std::size_t numTaps,
                           double cutoffHz, double sampleRate,
                           FirWindow window = FirWindow::Kaiser,
                           double kaiserBeta = 8.0) noexcept
{
    if (taps == nullptr || numTaps == 0u || (numTaps & 1u) == 0u)
    {
        if (taps != nullptr)
            detail::ZeroTaps(taps, numTaps);
        return false;
    }
    if (!math::IsFinite(cutoffHz) || !math::IsFinite(sampleRate)
        || sampleRate <= 0.0 || cutoffHz <= 0.0 || cutoffHz >= 0.5 * sampleRate)
    {
        detail::ZeroTaps(taps, numTaps);
        return false;
    }

    if (numTaps == 1u)
    {
        taps[0] = 1.0;
        return true;
    }

    const double fc = cutoffHz / sampleRate;
    const double twoFc = 2.0 * fc;
    const std::size_t half = numTaps / 2u;
    const double alpha = static_cast<double>(half);
    const double safeBeta = detail::SanitizeKaiserBeta(kaiserBeta);
    const double invI0 = (window == FirWindow::Kaiser && safeBeta > 0.0)
                             ? (1.0 / math::BesselI0(safeBeta))
                             : 1.0;

    // Zero-phase response at Nyquist: sum_n h[n] * (-1)^(n - alpha).
    double nyqSum = 0.0;
    for (std::size_t n = 0; n < half; ++n)
    {
        const double m = static_cast<double>(n) - alpha;
        const double w = detail::FirWindowAt(window, n, numTaps, safeBeta, invI0);
        const double h = -twoFc * detail::FirSinc(twoFc * m) * w;
        taps[n] = h;
        taps[numTaps - 1u - n] = h;
        const double sign = (((half - n) & 1u) == 0u) ? 1.0 : -1.0;
        nyqSum += 2.0 * sign * h;
    }
    taps[half] = 1.0 - twoFc;
    nyqSum += taps[half];

    if (math::Abs(nyqSum) <= 1.0e-15 || !math::IsFinite(nyqSum))
    {
        detail::ZeroTaps(taps, numTaps);
        return false;
    }

    const double invSum = 1.0 / nyqSum;
    for (std::size_t n = 0; n < half; ++n)
    {
        const double scaled = taps[n] * invSum;
        taps[n] = scaled;
        taps[numTaps - 1u - n] = scaled;
    }
    taps[half] *= invSum;
    return true;
}

// Design a linear-phase windowed-sinc band-pass FIR filter normalized to exact
// unity gain at the passband arithmetic center frequency 0.5 * (low + high).
inline bool DesignBandPass(double* taps, std::size_t numTaps,
                           double lowCutoffHz, double highCutoffHz, double sampleRate,
                           FirWindow window = FirWindow::Kaiser,
                           double kaiserBeta = 8.0) noexcept
{
    if (taps == nullptr || numTaps == 0u)
        return false;
    if (!math::IsFinite(lowCutoffHz) || !math::IsFinite(highCutoffHz)
        || !math::IsFinite(sampleRate) || sampleRate <= 0.0
        || lowCutoffHz <= 0.0 || highCutoffHz <= lowCutoffHz
        || highCutoffHz >= 0.5 * sampleRate)
    {
        detail::ZeroTaps(taps, numTaps);
        return false;
    }

    if (numTaps == 1u)
    {
        taps[0] = 1.0;
        return true;
    }

    const double twoF1 = 2.0 * (lowCutoffHz / sampleRate);
    const double twoF2 = 2.0 * (highCutoffHz / sampleRate);
    const double omega0 = math::kTwoPi * (0.5 * (lowCutoffHz + highCutoffHz) / sampleRate);
    const double alpha = 0.5 * static_cast<double>(numTaps - 1u);
    const double safeBeta = detail::SanitizeKaiserBeta(kaiserBeta);
    const double invI0 = (window == FirWindow::Kaiser && safeBeta > 0.0)
                             ? (1.0 / math::BesselI0(safeBeta))
                             : 1.0;

    const std::size_t half = numTaps / 2u;
    double centerGain = 0.0;
    for (std::size_t n = 0; n < half; ++n)
    {
        const double m = static_cast<double>(n) - alpha;
        const double w = detail::FirWindowAt(window, n, numTaps, safeBeta, invI0);
        const double ideal = twoF2 * detail::FirSinc(twoF2 * m) - twoF1 * detail::FirSinc(twoF1 * m);
        const double h = ideal * w;
        taps[n] = h;
        taps[numTaps - 1u - n] = h;
        centerGain += 2.0 * h * math::Cos(omega0 * m);
    }
    if ((numTaps & 1u) != 0u)
    {
        const double h = twoF2 - twoF1;
        taps[half] = h;
        centerGain += h;
    }

    if (math::Abs(centerGain) <= 1.0e-15 || !math::IsFinite(centerGain))
    {
        detail::ZeroTaps(taps, numTaps);
        return false;
    }

    const double invGain = 1.0 / centerGain;
    for (std::size_t n = 0; n < half; ++n)
    {
        const double scaled = taps[n] * invGain;
        taps[n] = scaled;
        taps[numTaps - 1u - n] = scaled;
    }
    if ((numTaps & 1u) != 0u)
        taps[half] *= invGain;
    return true;
}

// Design a Type-I linear-phase windowed-sinc band-stop (notch) FIR filter
// normalized to exact unity DC gain. Requires an odd tap count.
inline bool DesignBandStop(double* taps, std::size_t numTaps,
                           double lowCutoffHz, double highCutoffHz, double sampleRate,
                           FirWindow window = FirWindow::Kaiser,
                           double kaiserBeta = 8.0) noexcept
{
    if (taps == nullptr || numTaps == 0u || (numTaps & 1u) == 0u)
    {
        if (taps != nullptr)
            detail::ZeroTaps(taps, numTaps);
        return false;
    }
    if (!math::IsFinite(lowCutoffHz) || !math::IsFinite(highCutoffHz)
        || !math::IsFinite(sampleRate) || sampleRate <= 0.0
        || lowCutoffHz <= 0.0 || highCutoffHz <= lowCutoffHz
        || highCutoffHz >= 0.5 * sampleRate)
    {
        detail::ZeroTaps(taps, numTaps);
        return false;
    }

    if (numTaps == 1u)
    {
        taps[0] = 1.0;
        return true;
    }

    const double twoF1 = 2.0 * (lowCutoffHz / sampleRate);
    const double twoF2 = 2.0 * (highCutoffHz / sampleRate);
    const std::size_t half = numTaps / 2u;
    const double alpha = static_cast<double>(half);
    const double safeBeta = detail::SanitizeKaiserBeta(kaiserBeta);
    const double invI0 = (window == FirWindow::Kaiser && safeBeta > 0.0)
                             ? (1.0 / math::BesselI0(safeBeta))
                             : 1.0;

    double dcSum = 0.0;
    for (std::size_t n = 0; n < half; ++n)
    {
        const double m = static_cast<double>(n) - alpha;
        const double w = detail::FirWindowAt(window, n, numTaps, safeBeta, invI0);
        const double ideal = -(twoF2 * detail::FirSinc(twoF2 * m) - twoF1 * detail::FirSinc(twoF1 * m));
        const double h = ideal * w;
        taps[n] = h;
        taps[numTaps - 1u - n] = h;
        dcSum += 2.0 * h;
    }
    taps[half] = 1.0 - (twoF2 - twoF1);
    dcSum += taps[half];

    if (math::Abs(dcSum) <= 1.0e-15 || !math::IsFinite(dcSum))
    {
        detail::ZeroTaps(taps, numTaps);
        return false;
    }

    const double invSum = 1.0 / dcSum;
    for (std::size_t n = 0; n < half; ++n)
    {
        const double scaled = taps[n] * invSum;
        taps[n] = scaled;
        taps[numTaps - 1u - n] = scaled;
    }
    taps[half] *= invSum;
    return true;
}

// Design an antisymmetric linear-phase FIR differentiator approximating
// H(e^{j omega}) = j * omega * e^{-j omega alpha} for |omega| < 2*pi*bandEdgeNormalized
// (default bandEdgeNormalized = 0.5 -> full-band differentiator).
// Odd numTaps produces a Type-III filter (zero at Nyquist); even numTaps
// produces a Type-IV filter (linear all the way to Nyquist).
inline bool DesignDifferentiator(double* taps, std::size_t numTaps,
                                 FirWindow window = FirWindow::Kaiser,
                                 double kaiserBeta = 8.0,
                                 double bandEdgeNormalized = 0.5) noexcept
{
    if (taps == nullptr || numTaps < 2u)
    {
        if (taps != nullptr)
            detail::ZeroTaps(taps, numTaps);
        return false;
    }
    if (!math::IsFinite(bandEdgeNormalized) || bandEdgeNormalized <= 0.0 || bandEdgeNormalized > 0.5)
    {
        detail::ZeroTaps(taps, numTaps);
        return false;
    }

    const double omegaC = math::kTwoPi * bandEdgeNormalized;
    const double alpha = 0.5 * static_cast<double>(numTaps - 1u);
    const double safeBeta = detail::SanitizeKaiserBeta(kaiserBeta);
    const double invI0 = (window == FirWindow::Kaiser && safeBeta > 0.0)
                             ? (1.0 / math::BesselI0(safeBeta))
                             : 1.0;

    const std::size_t half = numTaps / 2u;
    const bool fullBand = (bandEdgeNormalized == 0.5);
    const bool isOdd = (numTaps & 1u) != 0u;

    for (std::size_t n = 0; n < half; ++n)
    {
        const double m = static_cast<double>(n) - alpha; // m <= -0.5
        const double w = detail::FirWindowAt(window, n, numTaps, safeBeta, invI0);
        double ideal = 0.0;
        if (fullBand && isOdd)
        {
            // Exact integer offset m: cos(pi*m)/m = (-1)^m / m, sin(pi*m) = 0.
            const std::size_t dist = half - n;
            const double sign = ((dist & 1u) == 0u) ? 1.0 : -1.0;
            ideal = sign / m;
        }
        else
        {
            double s = 0.0;
            double c = 1.0;
            math::SinCos(omegaC * m, s, c);
            ideal = (omegaC * c) / (math::kPi * m) - s / (math::kPi * m * m);
        }
        const double h = ideal * w;
        taps[n] = h;
        taps[numTaps - 1u - n] = -h;
    }
    if (isOdd)
        taps[half] = 0.0;
    return true;
}

// Design an antisymmetric linear-phase FIR Hilbert transformer approximating
// H(e^{j omega}) = -j * sgn(omega) * e^{-j omega alpha} (-90 deg phase shift).
// Odd numTaps (Type III) zeroes all even offsets from center; even numTaps
// (Type IV) yields nonzero taps at all half-integer offsets.
inline bool DesignHilbert(double* taps, std::size_t numTaps,
                          FirWindow window = FirWindow::Kaiser,
                          double kaiserBeta = 8.0) noexcept
{
    if (taps == nullptr || numTaps < 2u)
    {
        if (taps != nullptr)
            detail::ZeroTaps(taps, numTaps);
        return false;
    }

    const double alpha = 0.5 * static_cast<double>(numTaps - 1u);
    const double safeBeta = detail::SanitizeKaiserBeta(kaiserBeta);
    const double invI0 = (window == FirWindow::Kaiser && safeBeta > 0.0)
                             ? (1.0 / math::BesselI0(safeBeta))
                             : 1.0;

    const std::size_t half = numTaps / 2u;
    const bool isOdd = (numTaps & 1u) != 0u;

    for (std::size_t n = 0; n < half; ++n)
    {
        const double m = static_cast<double>(n) - alpha; // m <= -0.5
        const double w = detail::FirWindowAt(window, n, numTaps, safeBeta, invI0);
        double ideal = 0.0;
        if (isOdd)
        {
            const std::size_t dist = half - n;
            ideal = ((dist & 1u) != 0u) ? (2.0 / (math::kPi * m)) : 0.0;
        }
        else
        {
            // Half-integer m: cos(pi*m) = 0 -> (1 - cos(pi*m)) / (pi*m) = 1 / (pi*m).
            ideal = 1.0 / (math::kPi * m);
        }
        const double h = ideal * w;
        taps[n] = h;
        taps[numTaps - 1u - n] = -h;
    }
    if (isOdd)
        taps[half] = 0.0;
    return true;
}

// Fast scalar linear-phase FIR processor exploiting tap symmetry or
// antisymmetry to halve multiplications, backed by a mirrored ring buffer for
// zero-branch SIMD dot products and O(1) lazy Reset().
template <typename Sample, std::size_t MaxTaps>
class SymmetricFir
{
    static_assert(std::is_same_v<Sample, float> || std::is_same_v<Sample, double>,
                  "SymmetricFir supports float or double; use SymmetricFirPair for Double2");
    static_assert(MaxTaps >= 1u, "SymmetricFir requires MaxTaps >= 1");

public:
    static constexpr std::size_t kMaxTaps = MaxTaps;
    static constexpr std::size_t kRingSize = detail::NextPow2AtLeast8(MaxTaps);
    static constexpr std::size_t kRingMask = kRingSize - 1u;
    static constexpr std::size_t kMaxHalfTaps = (MaxTaps / 2u) + 1u;

    SymmetricFir() noexcept = default;

    // Load a symmetric or antisymmetric FIR kernel of length numTaps <= MaxTaps.
    // Preserves ring history for glitch-free updates; call Reset() or Clear() if
    // starting a fresh stream.
    bool SetTaps(const double* taps, std::size_t numTaps,
                 FirSymmetry symmetry = FirSymmetry::Symmetric) noexcept
    {
        if (taps == nullptr || numTaps == 0u || numTaps > MaxTaps)
            return false;

        for (std::size_t i = 0; i < numTaps; ++i)
        {
            if (!math::IsFinite(taps[i]))
                return false;
            if constexpr (std::is_same_v<Sample, float>)
            {
                if (math::Abs(taps[i]) > 3.4028234663852886e+38)
                    return false;
            }
        }

        numTaps_ = numTaps;
        halfTaps_ = numTaps / 2u;
        symmetry_ = symmetry;
        hasCenter_ = ((numTaps & 1u) != 0u) && (symmetry == FirSymmetry::Symmetric);
        centerTap_ = hasCenter_ ? static_cast<Sample>(taps[halfTaps_]) : Sample(0);

        for (std::size_t k = 0; k < halfTaps_; ++k)
            halfCoeffs_[k] = static_cast<Sample>(taps[k]);
        return true;
    }

    // O(1) audio-thread-safe state reset (lazy horizon counter; bit-equivalent
    // to a freshly constructed instance).
    void Reset() noexcept
    {
        write_ = 0u;
        validSamples_ = 0u;
        silentSamples_ = kRingSize;
    }

    // Setup-time O(N) physical buffer zeroing.
    void Clear() noexcept
    {
        history_.fill(Sample(0));
        Reset();
    }

    [[nodiscard]] std::size_t TapCount() const noexcept { return numTaps_; }
    [[nodiscard]] FirSymmetry Symmetry() const noexcept { return symmetry_; }
    [[nodiscard]] double GroupDelaySamples() const noexcept
    {
        return 0.5 * static_cast<double>(numTaps_ - 1u);
    }
    [[nodiscard]] bool IsSilent() const noexcept { return silentSamples_ >= numTaps_; }

    [[nodiscard]] Sample Process(Sample input) noexcept
    {
        const Sample x = detail::SanitizeFirSample(input);
        write_ = (write_ - 1u) & kRingMask;
        history_[write_] = x;
        history_[write_ + kRingSize] = x;

        if (validSamples_ < kRingSize)
            ++validSamples_;

        constexpr Sample kSilenceFloor = std::is_same_v<Sample, float>
                                             ? static_cast<Sample>(1.0e-20f)
                                             : static_cast<Sample>(1.0e-100);
        if (math::Abs(x) >= kSilenceFloor)
            silentSamples_ = 0u;
        else if (silentSamples_ < kRingSize)
            ++silentSamples_;

        if (silentSamples_ >= numTaps_)
            return Sample(0);

        const Sample* const recent = &history_[write_];
        if (validSamples_ < numTaps_)
            return ProcessWarmup(recent);

        return ProcessSteady(recent);
    }

    void ProcessBlock(const Sample* in, Sample* out, std::size_t count) noexcept
    {
        if (in == nullptr || out == nullptr)
            return;
        for (std::size_t i = 0; i < count; ++i)
            out[i] = Process(in[i]);
    }

private:
    [[nodiscard]] Sample ProcessWarmup(const Sample* recent) const noexcept
    {
        Sample acc = (hasCenter_ && halfTaps_ < validSamples_)
                         ? (centerTap_ * recent[halfTaps_])
                         : Sample(0);
        const std::size_t last = numTaps_ - 1u;
        if (symmetry_ == FirSymmetry::Symmetric)
        {
            for (std::size_t k = 0; k < halfTaps_; ++k)
            {
                const Sample front = (k < validSamples_) ? recent[k] : Sample(0);
                const std::size_t backIdx = last - k;
                const Sample back = (backIdx < validSamples_) ? recent[backIdx] : Sample(0);
                acc += halfCoeffs_[k] * (front + back);
            }
        }
        else
        {
            for (std::size_t k = 0; k < halfTaps_; ++k)
            {
                const Sample front = (k < validSamples_) ? recent[k] : Sample(0);
                const std::size_t backIdx = last - k;
                const Sample back = (backIdx < validSamples_) ? recent[backIdx] : Sample(0);
                acc += halfCoeffs_[k] * (front - back);
            }
        }
        return math::FlushDenormal(acc);
    }

    [[nodiscard]] Sample ProcessSteady(const Sample* recent) const noexcept
    {
        const Sample* const tail = recent + (numTaps_ - 1u);
        Sample acc = hasCenter_ ? (centerTap_ * recent[halfTaps_]) : Sample(0);
        std::size_t k = 0u;

        if constexpr (std::is_same_v<Sample, double>)
        {
            math::Double2 acc2 = math::Double2::Splat(0.0);
            if (symmetry_ == FirSymmetry::Symmetric)
            {
                for (; k + 1u < halfTaps_; k += 2u)
                {
                    const math::Double2 h2 = math::Double2::Load(&halfCoeffs_[k]);
                    const math::Double2 front2 = math::Double2::Load(&recent[k]);
                    const math::Double2 back2 = math::Swapped(
                        math::Double2::Load(tail - static_cast<std::ptrdiff_t>(k) - 1));
                    acc2 = math::MulAdd(acc2, h2, front2 + back2);
                }
                acc += math::Sum(acc2);
                if (k < halfTaps_)
                    acc += halfCoeffs_[k] * (recent[k] + tail[-static_cast<std::ptrdiff_t>(k)]);
            }
            else
            {
                for (; k + 1u < halfTaps_; k += 2u)
                {
                    const math::Double2 h2 = math::Double2::Load(&halfCoeffs_[k]);
                    const math::Double2 front2 = math::Double2::Load(&recent[k]);
                    const math::Double2 back2 = math::Swapped(
                        math::Double2::Load(tail - static_cast<std::ptrdiff_t>(k) - 1));
                    acc2 = math::MulAdd(acc2, h2, front2 - back2);
                }
                acc += math::Sum(acc2);
                if (k < halfTaps_)
                    acc += halfCoeffs_[k] * (recent[k] - tail[-static_cast<std::ptrdiff_t>(k)]);
            }
        }
        else
        {
            math::Float4 acc4 = math::Float4::Splat(0.0f);
            if (symmetry_ == FirSymmetry::Symmetric)
            {
                for (; k + 3u < halfTaps_; k += 4u)
                {
                    const math::Float4 h4 = math::Float4::Load(&halfCoeffs_[k]);
                    const math::Float4 front4 = math::Float4::Load(&recent[k]);
                    const std::ptrdiff_t sk = static_cast<std::ptrdiff_t>(k);
                    const math::Float4 back4 = math::Float4::Of(
                        tail[-sk], tail[-sk - 1], tail[-sk - 2], tail[-sk - 3]);
                    acc4 = math::MulAdd(acc4, h4, front4 + back4);
                }
                acc += math::Sum(acc4);
                for (; k < halfTaps_; ++k)
                    acc += halfCoeffs_[k] * (recent[k] + tail[-static_cast<std::ptrdiff_t>(k)]);
            }
            else
            {
                for (; k + 3u < halfTaps_; k += 4u)
                {
                    const math::Float4 h4 = math::Float4::Load(&halfCoeffs_[k]);
                    const math::Float4 front4 = math::Float4::Load(&recent[k]);
                    const std::ptrdiff_t sk = static_cast<std::ptrdiff_t>(k);
                    const math::Float4 back4 = math::Float4::Of(
                        tail[-sk], tail[-sk - 1], tail[-sk - 2], tail[-sk - 3]);
                    acc4 = math::MulAdd(acc4, h4, front4 - back4);
                }
                acc += math::Sum(acc4);
                for (; k < halfTaps_; ++k)
                    acc += halfCoeffs_[k] * (recent[k] - tail[-static_cast<std::ptrdiff_t>(k)]);
            }
        }
        return math::FlushDenormal(acc);
    }

    std::array<Sample, 2u * kRingSize> history_ {};
    std::array<Sample, kMaxHalfTaps> halfCoeffs_ {};
    Sample centerTap_ = Sample(1);
    std::size_t numTaps_ = 1u;
    std::size_t halfTaps_ = 0u;
    std::size_t write_ = 0u;
    std::size_t validSamples_ = 0u;
    std::size_t silentSamples_ = kRingSize;
    FirSymmetry symmetry_ = FirSymmetry::Symmetric;
    bool hasCenter_ = true;
};

// Dual-channel (Double2) linear-phase symmetric/antisymmetric FIR processor
// sharing one tap table across two lanes (alignof <= 8, O(1) Reset()).
template <std::size_t MaxTaps>
class SymmetricFirPair
{
    static_assert(MaxTaps >= 1u, "SymmetricFirPair requires MaxTaps >= 1");

public:
    static constexpr std::size_t kMaxTaps = MaxTaps;
    static constexpr std::size_t kRingSize = detail::NextPow2AtLeast8(MaxTaps);
    static constexpr std::size_t kRingMask = kRingSize - 1u;
    static constexpr std::size_t kMaxHalfTaps = (MaxTaps / 2u) + 1u;

    SymmetricFirPair() noexcept = default;

    bool SetTaps(const double* taps, std::size_t numTaps,
                 FirSymmetry symmetry = FirSymmetry::Symmetric) noexcept
    {
        if (taps == nullptr || numTaps == 0u || numTaps > MaxTaps)
            return false;

        for (std::size_t i = 0; i < numTaps; ++i)
        {
            if (!math::IsFinite(taps[i]))
                return false;
        }

        numTaps_ = numTaps;
        halfTaps_ = numTaps / 2u;
        symmetry_ = symmetry;
        hasCenter_ = ((numTaps & 1u) != 0u) && (symmetry == FirSymmetry::Symmetric);
        centerTap_ = hasCenter_ ? taps[halfTaps_] : 0.0;

        for (std::size_t k = 0; k < halfTaps_; ++k)
            halfCoeffs_[k] = taps[k];
        return true;
    }

    // O(1) audio-thread-safe state reset.
    void Reset() noexcept
    {
        write_ = 0u;
        validSamples_ = 0u;
        silentSamples_ = kRingSize;
    }

    // Setup-time O(N) physical buffer zeroing.
    void Clear() noexcept
    {
        history_.fill(math::Double2::Splat(0.0));
        Reset();
    }

    [[nodiscard]] std::size_t TapCount() const noexcept { return numTaps_; }
    [[nodiscard]] FirSymmetry Symmetry() const noexcept { return symmetry_; }
    [[nodiscard]] double GroupDelaySamples() const noexcept
    {
        return 0.5 * static_cast<double>(numTaps_ - 1u);
    }
    [[nodiscard]] bool IsSilent() const noexcept { return silentSamples_ >= numTaps_; }

    [[nodiscard]] math::Double2 Process(math::Double2 input) noexcept
    {
        const math::Double2 x = detail::SanitizeFirDouble2(input);
        write_ = (write_ - 1u) & kRingMask;
        history_[write_] = x;
        history_[write_ + kRingSize] = x;

        if (validSamples_ < kRingSize)
            ++validSamples_;

        if (math::Abs(x.v[0]) >= 1.0e-100 || math::Abs(x.v[1]) >= 1.0e-100)
            silentSamples_ = 0u;
        else if (silentSamples_ < kRingSize)
            ++silentSamples_;

        if (silentSamples_ >= numTaps_)
            return math::Double2::Splat(0.0);

        const math::Double2* const recent = &history_[write_];
        if (validSamples_ < numTaps_)
            return ProcessWarmup(recent);

        return ProcessSteady(recent);
    }

    void ProcessBlock(const math::Double2* in, math::Double2* out, std::size_t count) noexcept
    {
        if (in == nullptr || out == nullptr)
            return;
        for (std::size_t i = 0; i < count; ++i)
            out[i] = Process(in[i]);
    }

    void ProcessStereoBlock(const double* inL, const double* inR,
                            double* outL, double* outR, std::size_t count) noexcept
    {
        if (inL == nullptr || inR == nullptr || outL == nullptr || outR == nullptr)
            return;
        for (std::size_t i = 0; i < count; ++i)
        {
            const math::Double2 y = Process(math::Double2::Of(inL[i], inR[i]));
            outL[i] = y.v[0];
            outR[i] = y.v[1];
        }
    }

private:
    [[nodiscard]] math::Double2 ProcessWarmup(const math::Double2* recent) const noexcept
    {
        const math::Double2 zero = math::Double2::Splat(0.0);
        math::Double2 acc = (hasCenter_ && halfTaps_ < validSamples_)
                                ? (math::Double2::Splat(centerTap_) * recent[halfTaps_])
                                : zero;
        const std::size_t last = numTaps_ - 1u;
        if (symmetry_ == FirSymmetry::Symmetric)
        {
            for (std::size_t k = 0; k < halfTaps_; ++k)
            {
                const math::Double2 front = (k < validSamples_) ? recent[k] : zero;
                const std::size_t backIdx = last - k;
                const math::Double2 back = (backIdx < validSamples_) ? recent[backIdx] : zero;
                acc = math::MulAdd(acc, math::Double2::Splat(halfCoeffs_[k]), front + back);
            }
        }
        else
        {
            for (std::size_t k = 0; k < halfTaps_; ++k)
            {
                const math::Double2 front = (k < validSamples_) ? recent[k] : zero;
                const std::size_t backIdx = last - k;
                const math::Double2 back = (backIdx < validSamples_) ? recent[backIdx] : zero;
                acc = math::MulAdd(acc, math::Double2::Splat(halfCoeffs_[k]), front - back);
            }
        }
        return math::FlushDenormal(acc);
    }

    [[nodiscard]] math::Double2 ProcessSteady(const math::Double2* recent) const noexcept
    {
        const math::Double2* const tail = recent + (numTaps_ - 1u);
        math::Double2 acc = hasCenter_
                                ? (math::Double2::Splat(centerTap_) * recent[halfTaps_])
                                : math::Double2::Splat(0.0);
        if (symmetry_ == FirSymmetry::Symmetric)
        {
            for (std::size_t k = 0; k < halfTaps_; ++k)
            {
                acc = math::MulAdd(acc, math::Double2::Splat(halfCoeffs_[k]),
                                   recent[k] + tail[-static_cast<std::ptrdiff_t>(k)]);
            }
        }
        else
        {
            for (std::size_t k = 0; k < halfTaps_; ++k)
            {
                acc = math::MulAdd(acc, math::Double2::Splat(halfCoeffs_[k]),
                                   recent[k] - tail[-static_cast<std::ptrdiff_t>(k)]);
            }
        }
        return math::FlushDenormal(acc);
    }

    std::array<math::Double2, 2u * kRingSize> history_ {};
    std::array<double, kMaxHalfTaps> halfCoeffs_ {};
    double centerTap_ = 1.0;
    std::size_t numTaps_ = 1u;
    std::size_t halfTaps_ = 0u;
    std::size_t write_ = 0u;
    std::size_t validSamples_ = 0u;
    std::size_t silentSamples_ = kRingSize;
    FirSymmetry symmetry_ = FirSymmetry::Symmetric;
    bool hasCenter_ = true;
};

static_assert(alignof(SymmetricFir<double, 64>) <= 8,
              "SymmetricFir alignment must stay <= 8 bytes for Rack heap");
static_assert(alignof(SymmetricFir<float, 64>) <= 8,
              "SymmetricFir<float> alignment must stay <= 8 bytes for Rack heap");
static_assert(alignof(SymmetricFirPair<64>) <= 8,
              "SymmetricFirPair alignment must stay <= 8 bytes for Rack heap");

} // namespace protocodus::dsp::filters
