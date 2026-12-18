#pragma once

// Real ACN/SN3D Spherical Harmonics Encoder & Magnitude-Least-Squares (MagLS)
// Ambisonic-to-Binaural Decoder.
//
// Acoustic & mathematical basis [reported]:
//   - MagLS formulation: Schorkhuber, C., Zaunschirm, M., and Holdrich, R.,
//     "Binaural Rendering of Ambisonic Signals via Magnitude Least Squares",
//     Proc. DAGA, pp. 339-342, 2018; Zaunschirm, M., Schorkhuber, C., and
//     Holdrich, R., JASA 143(6):3616-3627, 2018.
//     DOI: https://doi.org/10.1121/1.5040489
//   - Magnitude-corrected HRTF interpolation & MagLS advances:
//     Arend, J. M., Porschmann, C., Weinzierl, S., and Brinkmann, F.,
//     "Magnitude-Corrected and Time-Aligned Interpolation of Head-Related
//     Transfer Functions", IEEE/ACM Trans. Audio, Speech, and Language
//     Processing, vol. 31, pp. 3783-3799, 2023.
//     DOI: https://doi.org/10.1109/TASLP.2023.3313908
//
//   Low-order Spherical Harmonics Domain (SHD) binaural decoders suffer
//   severe high-frequency comb filtering and spatial rolloff when matching
//   complex HRTFs in the least-squares (LS) sense above the spatial aliasing
//   limit (typically ~1.5 kHz for order 3). Because human hearing relies on
//   ITD/phase primarily at low frequencies (< 1.5 kHz) and interaural level /
//   spectral envelope cues above ~1.5 kHz, MagLS relaxes the high-frequency
//   phase target during setup optimization:
//     - Below crossover f_c: exact complex least squares D = (Y^T W Y + l I)^{-1} Y^T W H
//       preserving exact ITD and phase.
//     - Above f_c: iterative phase-projected MagLS updates
//         H_target <- |H| * exp(j * arg(Y * D^{(t)})),
//       blended smoothly across [0.7 f_c, 1.4 f_c], yielding accurate diffuse
//       magnitude spectra at high frequencies without spatial aliasing notches.
//
// Real-time invariants:
//   - Header-only C++17, zero <cmath>/<cstring>/<complex>/<vector>, alignof <= 8.
//   - Zero heap allocations after setup; O(1) Reset(); NaN/Inf safe.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/Complex.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/LinearAlgebra.h"
#include "ProtocodusDSP/Math/Simd.h"
#include "ProtocodusDSP/Spatial/HeadModel.h"
#include "ProtocodusDSP/Spectral/Fft.h"

#include <array>
#include <cstddef>

namespace protocodus::dsp::spatial {

// Evaluate real ACN/SN3D spherical harmonics up to `order` (0 <= order <= 3)
// at Ambisonic angles `azimuthRad` (0 = front, +pi/2 = left) and
// `elevationRad` (+pi/2 = up). Writes (order + 1)^2 floats/doubles.
inline int EvaluateSn3d(int order, double azimuthRad, double elevationRad, double* outCoeffs) noexcept
{
    if (outCoeffs == nullptr)
        return 0;
    const int nOrd = math::Clamp(order, 0, 3);
    const int count = (nOrd + 1) * (nOrd + 1);
    if (!math::IsFinite(azimuthRad) || !math::IsFinite(elevationRad))
    {
        for (int i = 0; i < count; ++i)
            outCoeffs[i] = (i == 0) ? 1.0 : 0.0;
        return count;
    }

    double sAz = 0.0, cAz = 1.0, sEl = 0.0, cEl = 1.0;
    math::SinCos(azimuthRad, sAz, cAz);
    math::SinCos(elevationRad, sEl, cEl);
    const double x = cEl * cAz;
    const double y = cEl * sAz;
    const double z = sEl;

    outCoeffs[0] = 1.0; // ACN 0: Y_0^0
    if (nOrd >= 1)
    {
        outCoeffs[1] = y; // ACN 1: Y_1^{-1}
        outCoeffs[2] = z; // ACN 2: Y_1^0
        outCoeffs[3] = x; // ACN 3: Y_1^1
    }
    if (nOrd >= 2)
    {
        constexpr double kSqrt3 = 1.7320508075688772;
        constexpr double kHalfSqrt3 = 0.8660254037844386;
        outCoeffs[4] = kSqrt3 * x * y;
        outCoeffs[5] = kSqrt3 * y * z;
        outCoeffs[6] = 0.5 * (3.0 * z * z - 1.0);
        outCoeffs[7] = kSqrt3 * x * z;
        outCoeffs[8] = kHalfSqrt3 * (x * x - y * y);
    }
    if (nOrd >= 3)
    {
        constexpr double kSqrt5Over8 = 0.7905694150420948;   // sqrt(5/8)
        constexpr double kSqrt15 = 3.872983346207417;      // sqrt(15)
        constexpr double kSqrt3Over8 = 0.6123724356957945; // sqrt(3/8)
        constexpr double kSqrt15Over4 = 1.9364916731037085; // sqrt(15)/2
        const double x2 = x * x;
        const double y2 = y * y;
        const double z2 = z * z;
        outCoeffs[9] = kSqrt5Over8 * y * (3.0 * x2 - y2);
        outCoeffs[10] = kSqrt15 * x * y * z;
        outCoeffs[11] = kSqrt3Over8 * y * (5.0 * z2 - 1.0);
        outCoeffs[12] = 0.5 * z * (5.0 * z2 - 3.0);
        outCoeffs[13] = kSqrt3Over8 * x * (5.0 * z2 - 1.0);
        outCoeffs[14] = kSqrt15Over4 * z * (x2 - y2);
        outCoeffs[15] = kSqrt5Over8 * x * (x2 - 3.0 * y2);
    }
    return count;
}

template <int Order = 3>
class AmbisonicEncoder
{
    static_assert(Order >= 0 && Order <= 3, "AmbisonicEncoder Order must lie in [0, 3]");

public:
    static constexpr int kOrder = Order;
    static constexpr int kChannels = (Order + 1) * (Order + 1);

    void Encode(float monoSample, double azimuthRad, double elevationRad, float* outSh) const noexcept
    {
        if (outSh == nullptr)
            return;
        const float x = math::FlushTiny(monoSample, 1.0e-24f);
        double gains[kChannels] {};
        EvaluateSn3d(Order, azimuthRad, elevationRad, gains);
        for (int c = 0; c < kChannels; ++c)
            outSh[c] = x * static_cast<float>(gains[c]);
    }

    void Accumulate(float monoSample, double azimuthRad, double elevationRad, float* accumSh) const noexcept
    {
        if (accumSh == nullptr)
            return;
        const float x = math::FlushTiny(monoSample, 1.0e-24f);
        if (math::Abs(x) <= 1.0e-24f)
            return;
        double gains[kChannels] {};
        EvaluateSn3d(Order, azimuthRad, elevationRad, gains);
        for (int c = 0; c < kChannels; ++c)
            accumSh[c] += x * static_cast<float>(gains[c]);
    }
};

template <int Order = 3, std::size_t FirTaps = 64>
class MagLsDecoder
{
    static_assert(Order >= 0 && Order <= 3, "MagLsDecoder Order must lie in [0, 3]");
    static_assert(FirTaps >= 16 && FirTaps <= 256 && ((FirTaps & (FirTaps - 1u)) == 0u),
                  "MagLsDecoder FirTaps must be a power of 2 in [16, 256]");

public:
    static constexpr int kOrder = Order;
    static constexpr int kChannels = (Order + 1) * (Order + 1);
    static constexpr std::size_t kFirTaps = FirTaps;
    static constexpr std::size_t kBins = FirTaps / 2u + 1u;
    static constexpr std::size_t kFftSize = 2u * FirTaps;
    static constexpr std::size_t kConvBins = FirTaps + 1u;
    static constexpr std::size_t kConvVectors = (kConvBins + 3u) / 4u;

    // Prepare from caller-supplied complex HRTF grid of `numDirections` points:
    //   `azimuthRad[q]`, `elevationRad[q]`, `weights[q]`,
    //   `hrtfL[q * kBins + b]`, `hrtfR[q * kBins + b]`.
    bool PrepareFromHrtfGrid(double sampleRate,
                             int numDirections,
                             const double* azimuthRad,
                             const double* elevationRad,
                             const double* weights,
                             const math::Complex* hrtfL,
                             const math::Complex* hrtfR,
                             double crossoverHz = 1500.0,
                             bool useMagLs = true,
                             double regularization = 1.0e-3) noexcept
    {
        if (numDirections < kChannels || azimuthRad == nullptr || elevationRad == nullptr
            || hrtfL == nullptr || hrtfR == nullptr)
            return false;

        sampleRate_ = (math::IsFinite(sampleRate) && sampleRate > 0.0)
            ? math::Clamp(sampleRate, 8000.0, 1536000.0)
            : 48000.0;
        crossoverHz_ = (math::IsFinite(crossoverHz) && crossoverHz > 100.0)
            ? math::Clamp(crossoverHz, 100.0, 0.4 * sampleRate_)
            : 1500.0;
        useMagLs_ = useMagLs;
        const double reg = (math::IsFinite(regularization) && regularization > 1.0e-9)
            ? regularization
            : 1.0e-3;

        // Build real SN3D design matrix Y^T W Y + reg * I (kChannels x kChannels).
        std::array<std::array<double, kChannels>, kChannels> normal {};
        for (int q = 0; q < numDirections; ++q)
        {
            const double w = (weights != nullptr && math::IsFinite(weights[q]) && weights[q] > 0.0)
                ? weights[q]
                : (1.0 / static_cast<double>(numDirections));
            double y[kChannels] {};
            EvaluateSn3d(Order, azimuthRad[q], elevationRad[q], y);
            for (int r = 0; r < kChannels; ++r)
                for (int c = 0; c < kChannels; ++c)
                    normal[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)] += w * y[r] * y[c];
        }
        for (int c = 0; c < kChannels; ++c)
            normal[static_cast<std::size_t>(c)][static_cast<std::size_t>(c)] += reg;

        std::array<std::array<double, kChannels>, kChannels> invNormal {};
        if (!math::Inverse<double, kChannels>(normal, invNormal, 1.0e-18))
            return false;

        // Solve per frequency bin for complex decoder weights D_L(k), D_R(k)
        // in SN3D diffuse-energy scaling (sqrt(4*pi / (2n+1)) normalized by grid).
        std::array<std::array<math::Complex, kChannels>, kBins> specL {};
        std::array<std::array<math::Complex, kChannels>, kBins> specR {};

        const double fcLo = 0.7 * crossoverHz_;
        const double fcHi = 1.4 * crossoverHz_;

        std::array<math::Complex, kChannels> prevBinL {};
        std::array<math::Complex, kChannels> prevBinR {};

        for (std::size_t b = 0; b < kBins; ++b)
        {
            const double freqHz = (static_cast<double>(b) * sampleRate_) / static_cast<double>(FirTaps);
            double magBlend = 0.0;
            if (useMagLs_)
            {
                if (freqHz >= fcHi)
                    magBlend = 1.0;
                else if (freqHz > fcLo)
                {
                    const double u = (freqHz - fcLo) / (fcHi - fcLo);
                    magBlend = 0.5 * (1.0 - math::Cos(math::kPi * u));
                }
            }

            auto solveEar = [&](const math::Complex* earGrid,
                                std::array<math::Complex, kChannels>& outD,
                                std::array<math::Complex, kChannels>& prevD) noexcept {
                // Step 0: standard complex LS solution D = invNormal * Y^T * W * H.
                std::array<math::Complex, kChannels> rhs {};
                for (int q = 0; q < numDirections; ++q)
                {
                    const double w = (weights != nullptr && math::IsFinite(weights[q]) && weights[q] > 0.0)
                        ? weights[q]
                        : (1.0 / static_cast<double>(numDirections));
                    double y[kChannels] {};
                    EvaluateSn3d(Order, azimuthRad[q], elevationRad[q], y);
                    const math::Complex hq = earGrid[static_cast<std::size_t>(q) * kBins + b];
                    for (int r = 0; r < kChannels; ++r)
                    {
                        rhs[static_cast<std::size_t>(r)].re += w * y[r] * hq.re;
                        rhs[static_cast<std::size_t>(r)].im += w * y[r] * hq.im;
                    }
                }
                for (int r = 0; r < kChannels; ++r)
                {
                    math::Complex sum {};
                    for (int c = 0; c < kChannels; ++c)
                    {
                        const double inv = invNormal[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)];
                        sum.re += inv * rhs[static_cast<std::size_t>(c)].re;
                        sum.im += inv * rhs[static_cast<std::size_t>(c)].im;
                    }
                    outD[static_cast<std::size_t>(r)] = sum;
                }

                // Frequency-marching MagLS iterative phase-relaxation updates above fcLo:
                // start phase from previous bin's decoder so phase stays spatially coherent.
                if (magBlend > 0.0 && b > 0 && b + 1 < kBins)
                {
                    std::array<math::Complex, kChannels> magSeed = prevD;
                    const int iters = 12;
                    for (int it = 0; it < iters; ++it)
                    {
                        rhs.fill(math::Complex {});
                        for (int q = 0; q < numDirections; ++q)
                        {
                            const double w = (weights != nullptr && math::IsFinite(weights[q]) && weights[q] > 0.0)
                                ? weights[q]
                                : (1.0 / static_cast<double>(numDirections));
                            double y[kChannels] {};
                            EvaluateSn3d(Order, azimuthRad[q], elevationRad[q], y);

                            // Synthesize current rendered HRTF H_hat = sum_c y_c * D_c.
                            math::Complex hHat {};
                            for (int c = 0; c < kChannels; ++c)
                            {
                                hHat.re += y[c] * magSeed[static_cast<std::size_t>(c)].re;
                                hHat.im += y[c] * magSeed[static_cast<std::size_t>(c)].im;
                            }
                            const math::Complex hOrig = earGrid[static_cast<std::size_t>(q) * kBins + b];
                            const double targetMag = math::Abs(hOrig);
                            const double hatMag = math::Abs(hHat);
                            math::Complex hPhaseTarget = hOrig;
                            if (hatMag > 1.0e-12)
                            {
                                const double scale = targetMag / hatMag;
                                const math::Complex hMagLs { hHat.re * scale, hHat.im * scale };
                                hPhaseTarget.re = (1.0 - magBlend) * hOrig.re + magBlend * hMagLs.re;
                                hPhaseTarget.im = (1.0 - magBlend) * hOrig.im + magBlend * hMagLs.im;
                            }
                            for (int r = 0; r < kChannels; ++r)
                            {
                                rhs[static_cast<std::size_t>(r)].re += w * y[r] * hPhaseTarget.re;
                                rhs[static_cast<std::size_t>(r)].im += w * y[r] * hPhaseTarget.im;
                            }
                        }
                        for (int r = 0; r < kChannels; ++r)
                        {
                            math::Complex sum {};
                            for (int c = 0; c < kChannels; ++c)
                            {
                                const double inv = invNormal[static_cast<std::size_t>(r)][static_cast<std::size_t>(c)];
                                sum.re += inv * rhs[static_cast<std::size_t>(c)].re;
                                sum.im += inv * rhs[static_cast<std::size_t>(c)].im;
                            }
                            magSeed[static_cast<std::size_t>(r)] = sum;
                        }
                    }

                    // Diffuse-field covariance / energy compensation: ensure total decoded
                    // SH power matches mean HRTF magnitude squared at high frequencies.
                    double targetPower = 0.0;
                    double decodedPower = 0.0;
                    for (int q = 0; q < numDirections; ++q)
                    {
                        const double w = (weights != nullptr && math::IsFinite(weights[q]) && weights[q] > 0.0)
                            ? weights[q]
                            : (1.0 / static_cast<double>(numDirections));
                        double y[kChannels] {};
                        EvaluateSn3d(Order, azimuthRad[q], elevationRad[q], y);
                        math::Complex hHat {};
                        for (int c = 0; c < kChannels; ++c)
                        {
                            hHat.re += y[c] * magSeed[static_cast<std::size_t>(c)].re;
                            hHat.im += y[c] * magSeed[static_cast<std::size_t>(c)].im;
                        }
                        targetPower += w * math::Norm(earGrid[static_cast<std::size_t>(q) * kBins + b]);
                        decodedPower += w * math::Norm(hHat);
                    }
                    if (decodedPower > 1.0e-18 && targetPower > 1.0e-18)
                    {
                        const double eq = math::Clamp(math::Sqrt(targetPower / decodedPower), 0.5, 2.5);
                        const double blendedEq = 1.0 + magBlend * (eq - 1.0);
                        for (int c = 0; c < kChannels; ++c)
                        {
                            magSeed[static_cast<std::size_t>(c)].re *= blendedEq;
                            magSeed[static_cast<std::size_t>(c)].im *= blendedEq;
                        }
                    }
                    outD = magSeed;
                }
                prevD = outD;
            };

            solveEar(hrtfL, specL[b], prevBinL);
            solveEar(hrtfR, specR[b], prevBinR);
        }

        // Convert complex half-spectra to causal shifted real FIR impulse responses
        // (center delay = FirTaps / 2 samples so non-causal ITDs remain causal).
        const int halfTap = static_cast<int>(FirTaps / 2u);
        const double invN = 1.0 / static_cast<double>(FirTaps);
        for (int c = 0; c < kChannels; ++c)
        {
            for (std::size_t t = 0; t < FirTaps; ++t)
            {
                const int nShift = static_cast<int>(t) - halfTap;
                double accL = specL[0][static_cast<std::size_t>(c)].re;
                double accR = specR[0][static_cast<std::size_t>(c)].re;
                for (std::size_t b = 1; b + 1 < kBins; ++b)
                {
                    const double angle = math::kTwoPi * static_cast<double>(b) * static_cast<double>(nShift) * invN;
                    double sn = 0.0, cs = 1.0;
                    math::SinCos(angle, sn, cs);
                    const auto& cl = specL[b][static_cast<std::size_t>(c)];
                    const auto& cr = specR[b][static_cast<std::size_t>(c)];
                    accL += 2.0 * (cl.re * cs - cl.im * sn);
                    accR += 2.0 * (cr.re * cs - cr.im * sn);
                }
                const double nyqSign = ((nShift & 1) != 0) ? -1.0 : 1.0;
                accL += nyqSign * specL[kBins - 1u][static_cast<std::size_t>(c)].re;
                accR += nyqSign * specR[kBins - 1u][static_cast<std::size_t>(c)].re;

                // Raised-cosine Hann taper over outer 4 taps to suppress wraparound ringing.
                const double edgeDist = static_cast<double>(math::Min(t, FirTaps - 1u - t));
                const double win = (edgeDist < 4.0)
                    ? 0.5 * (1.0 - math::Cos(math::kPi * (edgeDist + 0.5) / 4.0))
                    : 1.0;

                firL_[static_cast<std::size_t>(c)][t] = static_cast<float>(accL * invN * win);
                firR_[static_cast<std::size_t>(c)][t] = static_cast<float>(accR * invN * win);
            }
        }

        // Precompute zero-padded overlap-save FFT spectra (size 2 * FirTaps) in packed Float4 SoA layout.
        convFft_.Prepare();
        for (std::size_t c = 0; c < static_cast<std::size_t>(kChannels); ++c)
        {
            firLSpecRe_[c].fill(math::Float4::Splat(0.0f));
            firLSpecIm_[c].fill(math::Float4::Splat(0.0f));
            firRSpecRe_[c].fill(math::Float4::Splat(0.0f));
            firRSpecIm_[c].fill(math::Float4::Splat(0.0f));

            std::array<float, kFftSize> re {};
            std::array<float, kFftSize> im {};
            for (std::size_t t = 0; t < FirTaps; ++t)
            {
                re[t] = firL_[c][t];
                im[t] = firR_[c][t];
            }
            convFft_.Forward(re.data(), im.data());

            auto setBin = [&](std::size_t k, float lRe, float lIm, float rRe, float rIm) noexcept {
                const std::size_t v = k >> 2;
                const int lane = static_cast<int>(k & 3u);
                firLSpecRe_[c][v].v[lane] = lRe;
                firLSpecIm_[c][v].v[lane] = lIm;
                firRSpecRe_[c][v].v[lane] = rRe;
                firRSpecIm_[c][v].v[lane] = rIm;
            };
            setBin(0u, re[0], 0.0f, im[0], 0.0f);
            setBin(FirTaps, re[FirTaps], 0.0f, im[FirTaps], 0.0f);
            for (std::size_t k = 1u; k < FirTaps; ++k)
            {
                const std::size_t nk = kFftSize - k;
                const float ar = re[k], ai = im[k], br = re[nk], bi = im[nk];
                setBin(k,
                       0.5f * (ar + br), 0.5f * (ai - bi),
                       0.5f * (ai + bi), 0.5f * (br - ar));
            }
        }

        prepared_ = true;
        Reset();
        return true;
    }

    // Convenience setup generating an analytic spherical-head HRTF grid
    // (Woodworth ITD + Brown & Duda 1998 shadow shelf) over a 64-point spherical
    // Fibonacci quadrature grid. Allows MagLS decoding with zero external HRTF tables.
    bool PrepareAnalyticHeadModel(double sampleRate, double headRadiusM = 0.087,
                                  double crossoverHz = 1500.0, bool useMagLs = true) noexcept
    {
        const double sr = (math::IsFinite(sampleRate) && sampleRate > 0.0)
            ? math::Clamp(sampleRate, 8000.0, 1536000.0)
            : 48000.0;
        const double radius = (math::IsFinite(headRadiusM) && headRadiusM > 0.02)
            ? math::Clamp(headRadiusM, 0.04, 0.15)
            : 0.087;

        constexpr int kGridPts = 64;
        constexpr double kGoldenAngle = 2.39996322972865332; // pi * (3 - sqrt(5))

        std::array<double, kGridPts> az {};
        std::array<double, kGridPts> el {};
        std::array<double, kGridPts> w {};
        std::array<math::Complex, static_cast<std::size_t>(kGridPts) * kBins> hL {};
        std::array<math::Complex, static_cast<std::size_t>(kGridPts) * kBins> hR {};

        const double w0Head = kSpeedOfSound / radius;
        const Head head = MakeHead(radius / detail::kAverageHeadRadius);
        for (int q = 0; q < kGridPts; ++q)
        {
            const double z = 1.0 - 2.0 * (static_cast<double>(q) + 0.5) / static_cast<double>(kGridPts);
            const double rxy = math::Sqrt(math::Max(0.0, 1.0 - z * z));
            const double phi = static_cast<double>(q) * kGoldenAngle;
            double sp = 0.0, cp = 1.0;
            math::SinCos(phi, sp, cp);
            const Vec3 u { rxy * cp, rxy * sp, z };

            az[static_cast<std::size_t>(q)] = math::Atan2(u.y, u.x);
            el[static_cast<std::size_t>(q)] = math::Asin(math::Clamp(u.z, -1.0, 1.0));
            w[static_cast<std::size_t>(q)] = 1.0 / static_cast<double>(kGridPts);

            // Convert Ambisonic (u.x front, u.y left, u.z up) to HeadModel (+x right, +y front, +z up).
            const Vec3 headDir { -u.y, u.x, u.z };
            const EarPath pathL = ComputeEarPath(head, 1.5 * headDir, 0);
            const EarPath pathR = ComputeEarPath(head, 1.5 * headDir, 1);
            const double alphaL = HeadShadowAlpha(pathL.incidence);
            const double alphaR = HeadShadowAlpha(pathR.incidence);

            for (std::size_t b = 0; b < kBins; ++b)
            {
                const double omega = math::kTwoPi * (static_cast<double>(b) * sr) / static_cast<double>(FirTaps);
                const math::Complex jw { 0.0, omega / w0Head };
                const math::Complex den { 1.0 + jw.re, jw.im };
                const math::Complex numL { 1.0 + alphaL * jw.re, alphaL * jw.im };
                const math::Complex numR { 1.0 + alphaR * jw.re, alphaR * jw.im };
                const math::Complex shadowL = numL / den;
                const math::Complex shadowR = numR / den;

                const math::Complex delayL = math::ExpI(-omega * pathL.delay);
                const math::Complex delayR = math::ExpI(-omega * pathR.delay);

                hL[static_cast<std::size_t>(q) * kBins + b] = shadowL * delayL;
                hR[static_cast<std::size_t>(q) * kBins + b] = shadowR * delayR;
            }
        }

        return PrepareFromHrtfGrid(sr, kGridPts, az.data(), el.data(), w.data(),
                                   hL.data(), hR.data(), crossoverHz, useMagLs);
    }

    // O(1) audio-thread-safe reset using validity horizon.
    void Reset() noexcept
    {
        revPos_ = 0;
        validSamples_ = 0;
        silentTicks_ = static_cast<int>(FirTaps) + 1;
        silent_ = true;
    }

    void Clear() noexcept
    {
        for (int c = 0; c < kChannels; ++c)
            ring_[static_cast<std::size_t>(c)].fill(0.0f);
        Reset();
    }

    // Real-time sample-by-sample convolution of `kChannels` SN3D input channels to stereo binaural output.
    void DecodeSample(const float* shIn, float& outL, float& outR) noexcept
    {
        if (shIn == nullptr || !prepared_)
        {
            outL = 0.0f;
            outR = 0.0f;
            return;
        }

        float maxIn = 0.0f;
        float clean[kChannels] {};
        for (int c = 0; c < kChannels; ++c)
        {
            const float raw = shIn[c];
            const float x = math::IsFinite(raw) ? math::FlushTiny(raw, 1.0e-24f) : 0.0f;
            clean[c] = x;
            const float ax = math::Abs(x);
            if (ax > maxIn)
                maxIn = ax;
        }

        if (silent_ && !(maxIn > 1.0e-18f))
        {
            outL = 0.0f;
            outR = 0.0f;
            return;
        }

        constexpr std::size_t mask = FirTaps - 1u;
        const std::size_t wp = (revPos_ - 1u) & mask;
        for (int c = 0; c < kChannels; ++c)
        {
            auto& r = ring_[static_cast<std::size_t>(c)];
            const float x = clean[c];
            r[wp] = x;
            r[wp + FirTaps] = x;
        }
        revPos_ = wp;

        const std::size_t activeLen = math::Min(validSamples_ + 1u, FirTaps);

        math::Float4 accL0 = math::Float4::Splat(0.0f);
        math::Float4 accL1 = math::Float4::Splat(0.0f);
        math::Float4 accR0 = math::Float4::Splat(0.0f);
        math::Float4 accR1 = math::Float4::Splat(0.0f);
        double remL = 0.0;
        double remR = 0.0;

        if ((FirTaps & 7u) == 0u && activeLen == FirTaps)
        {
            for (int c = 0; c < kChannels; ++c)
            {
                const float* rp = ring_[static_cast<std::size_t>(c)].data() + wp;
                const float* fLp = firL_[static_cast<std::size_t>(c)].data();
                const float* fRp = firR_[static_cast<std::size_t>(c)].data();
                for (std::size_t k = 0; k < FirTaps; k += 8u)
                {
                    const math::Float4 x0 = math::Float4::Load(rp + k);
                    const math::Float4 x1 = math::Float4::Load(rp + k + 4u);
                    accL0 = math::MulAdd(accL0, x0, math::Float4::Load(fLp + k));
                    accL1 = math::MulAdd(accL1, x1, math::Float4::Load(fLp + k + 4u));
                    accR0 = math::MulAdd(accR0, x0, math::Float4::Load(fRp + k));
                    accR1 = math::MulAdd(accR1, x1, math::Float4::Load(fRp + k + 4u));
                }
            }
        }
        else
        {
            for (int c = 0; c < kChannels; ++c)
            {
                const float* rp = ring_[static_cast<std::size_t>(c)].data() + wp;
                const float* fLp = firL_[static_cast<std::size_t>(c)].data();
                const float* fRp = firR_[static_cast<std::size_t>(c)].data();
                std::size_t k = 0;
                for (; k + 4u <= activeLen; k += 4u)
                {
                    const math::Float4 x0 = math::Float4::Load(rp + k);
                    accL0 = math::MulAdd(accL0, x0, math::Float4::Load(fLp + k));
                    accR0 = math::MulAdd(accR0, x0, math::Float4::Load(fRp + k));
                }
                for (; k < activeLen; ++k)
                {
                    const double x = static_cast<double>(rp[k]);
                    remL += x * static_cast<double>(fLp[k]);
                    remR += x * static_cast<double>(fRp[k]);
                }
            }
        }

        const math::Float4 sumL4 = accL0 + accL1;
        const math::Float4 sumR4 = accR0 + accR1;
        const double accL = remL
            + (static_cast<double>(sumL4[0]) + static_cast<double>(sumL4[1]))
            + (static_cast<double>(sumL4[2]) + static_cast<double>(sumL4[3]));
        const double accR = remR
            + (static_cast<double>(sumR4[0]) + static_cast<double>(sumR4[1]))
            + (static_cast<double>(sumR4[2]) + static_cast<double>(sumR4[3]));

        if (validSamples_ < FirTaps)
            ++validSamples_;

        outL = math::FlushTiny(static_cast<float>(accL), 1.0e-24f);
        outR = math::FlushTiny(static_cast<float>(accR), 1.0e-24f);

        if (maxIn > 1.0e-15f || math::Abs(outL) > 1.0e-15f || math::Abs(outR) > 1.0e-15f)
        {
            silentTicks_ = 0;
            silent_ = false;
        }
        else
        {
            if (silentTicks_ <= static_cast<int>(FirTaps))
                ++silentTicks_;
            if (silentTicks_ > static_cast<int>(FirTaps))
                silent_ = true;
        }
    }

    // Zero-latency block convolution via 2 * FirTaps overlap-save FFT + dual-real channel packing.
    // Interleaves seamlessly with DecodeSample and preserves O(1) Reset() and IsSilent() contracts.
    void DecodeBlock(const float* const* shChannels, float* outL, float* outR, std::size_t frames) noexcept
    {
        if (outL == nullptr || outR == nullptr || frames == 0u)
            return;
        if (shChannels == nullptr || !prepared_)
        {
            for (std::size_t i = 0; i < frames; ++i)
            {
                outL[i] = 0.0f;
                outR[i] = 0.0f;
            }
            return;
        }

        std::size_t offset = 0;
        while (offset < frames)
        {
            const std::size_t chunk = math::Min(frames - offset, FirTaps);
            if (chunk < 16u)
            {
                for (std::size_t i = 0; i < chunk; ++i)
                {
                    float shSample[kChannels] {};
                    for (int c = 0; c < kChannels; ++c)
                    {
                        const float* chPtr = shChannels[c];
                        shSample[c] = (chPtr != nullptr) ? chPtr[offset + i] : 0.0f;
                    }
                    DecodeSample(shSample, outL[offset + i], outR[offset + i]);
                }
                offset += chunk;
                continue;
            }

            std::array<float, FirTaps> sampleMaxIn {};
            math::Float4 blockMaxVec = math::Float4::Splat(0.0f);
            float blockMaxIn = 0.0f;
            for (int c = 0; c < kChannels; ++c)
            {
                const float* chPtr = shChannels[c];
                if (chPtr == nullptr)
                    continue;
                std::size_t i = 0;
                for (; i + 4u <= chunk; i += 4u)
                {
                    const math::Float4 ax = math::Abs(math::Float4::Load(chPtr + offset + i));
                    const math::Float4 prev = math::Float4::Load(sampleMaxIn.data() + i);
                    math::Max(prev, ax).Store(sampleMaxIn.data() + i);
                    blockMaxVec = math::Max(blockMaxVec, ax);
                }
                for (; i < chunk; ++i)
                {
                    const float ax = math::Abs(chPtr[i + offset]);
                    if (ax > sampleMaxIn[i])
                        sampleMaxIn[i] = ax;
                    if (ax > blockMaxIn)
                        blockMaxIn = ax;
                }
            }
            blockMaxIn = math::Max(blockMaxIn,
                math::Max(math::Max(blockMaxVec[0], blockMaxVec[1]), math::Max(blockMaxVec[2], blockMaxVec[3])));

            if (silent_ && !(blockMaxIn > 1.0e-18f))
            {
                for (std::size_t i = 0; i < chunk; ++i)
                {
                    outL[offset + i] = 0.0f;
                    outR[offset + i] = 0.0f;
                }
                offset += chunk;
                continue;
            }

            constexpr std::size_t mask = FirTaps - 1u;
            const std::size_t histLen = math::Min(validSamples_, FirTaps - 1u);
            const std::size_t zeroHead = FirTaps - histLen;
            const std::size_t newWp = (revPos_ - chunk) & mask;

            std::array<math::Float4, kConvVectors> yLRe {};
            std::array<math::Float4, kConvVectors> yLIm {};
            std::array<math::Float4, kConvVectors> yRRe {};
            std::array<math::Float4, kConvVectors> yRIm {};

            auto loadChannelFrame = [&](std::size_t c, float* dst) noexcept {
                for (std::size_t k = 0; k < zeroHead; ++k)
                    dst[k] = 0.0f;
                const float* rp = ring_[c].data() + revPos_;
                {
                    std::size_t k = 0;
                    for (; k + 4u <= histLen; k += 4u)
                        math::Reverse(math::Float4::Load(rp + k)).Store(dst + FirTaps - 4u - k);
                    for (; k < histLen; ++k)
                        dst[FirTaps - 1u - k] = rp[k];
                }

                const float* src = shChannels[c];
                auto& chRing = ring_[c];
                const math::Float4 zero4 = math::Float4::Splat(0.0f);
                const std::size_t seg1 = math::Min(chunk, FirTaps - newWp);
                if (src != nullptr)
                {
                    const math::UInt4 magMask = math::UInt4::Splat(0x7fffffffu);
                    const math::UInt4 infBits = math::UInt4::Splat(0x7f800000u);
                    const math::UInt4 tinyBits = math::UInt4::Splat(math::BitsOf(1.0e-24f));
                    std::size_t i = 0;
                    for (; i + 4u <= chunk; i += 4u)
                    {
                        const math::Float4 raw = math::Float4::Load(src + offset + i);
                        const math::UInt4 mag = math::BitsOf(raw) & magMask;
                        const math::Int4 keep = (mag >= tinyBits) & (mag < infBits);
                        math::Select(keep, raw, zero4).Store(dst + FirTaps + i);
                    }
                    for (; i < chunk; ++i)
                    {
                        const float raw = src[offset + i];
                        dst[FirTaps + i] = math::IsFinite(raw) ? math::FlushTiny(raw, 1.0e-24f) : 0.0f;
                    }

                    const float* dEnd = dst + FirTaps + chunk;
                    auto writeRingSeg = [&](std::size_t ringStart, std::size_t segLen, std::size_t srcTailOff) noexcept {
                        std::size_t t = 0;
                        for (; t + 4u <= segLen; t += 4u)
                        {
                            const math::Float4 rev = math::Reverse(math::Float4::Load(dEnd - srcTailOff - t - 4u));
                            rev.Store(chRing.data() + ringStart + t);
                            rev.Store(chRing.data() + ringStart + FirTaps + t);
                        }
                        for (; t < segLen; ++t)
                        {
                            const float x = dEnd[-static_cast<std::ptrdiff_t>(srcTailOff + t + 1u)];
                            chRing[ringStart + t] = x;
                            chRing[ringStart + FirTaps + t] = x;
                        }
                    };
                    writeRingSeg(newWp, seg1, 0u);
                    if (seg1 < chunk)
                        writeRingSeg(0u, chunk - seg1, seg1);
                }
                else
                {
                    std::size_t i = 0;
                    for (; i + 4u <= chunk; i += 4u)
                        zero4.Store(dst + FirTaps + i);
                    for (; i < chunk; ++i)
                        dst[FirTaps + i] = 0.0f;

                    auto zeroRingSeg = [&](std::size_t ringStart, std::size_t segLen) noexcept {
                        std::size_t t = 0;
                        for (; t + 4u <= segLen; t += 4u)
                        {
                            zero4.Store(chRing.data() + ringStart + t);
                            zero4.Store(chRing.data() + ringStart + FirTaps + t);
                        }
                        for (; t < segLen; ++t)
                        {
                            chRing[ringStart + t] = 0.0f;
                            chRing[ringStart + FirTaps + t] = 0.0f;
                        }
                    };
                    zeroRingSeg(newWp, seg1);
                    if (seg1 < chunk)
                        zeroRingSeg(0u, chunk - seg1);
                }
                for (std::size_t i = FirTaps + chunk; i < kFftSize; ++i)
                    dst[i] = 0.0f;
            };

            auto accumChannel = [&](std::size_t c, const float* xRe, const float* xIm) noexcept {
                const auto* hLRe = firLSpecRe_[c].data();
                const auto* hLIm = firLSpecIm_[c].data();
                const auto* hRRe = firRSpecRe_[c].data();
                const auto* hRIm = firRSpecIm_[c].data();
                for (std::size_t v = 0; v < kConvVectors; ++v)
                {
                    const math::Float4 xr = math::Float4::Load(xRe + v * 4u);
                    const math::Float4 xi = math::Float4::Load(xIm + v * 4u);
                    const math::Float4 hlR = hLRe[v];
                    const math::Float4 hlI = hLIm[v];
                    const math::Float4 hrR = hRRe[v];
                    const math::Float4 hrI = hRIm[v];
                    yLRe[v] = math::MulSub(math::MulAdd(yLRe[v], xr, hlR), xi, hlI);
                    yLIm[v] = math::MulAdd(math::MulAdd(yLIm[v], xr, hlI), xi, hlR);
                    yRRe[v] = math::MulSub(math::MulAdd(yRRe[v], xr, hrR), xi, hrI);
                    yRIm[v] = math::MulAdd(math::MulAdd(yRIm[v], xr, hrI), xi, hrR);
                }
            };

            std::array<float, kFftSize> fftRe;
            std::array<float, kFftSize> fftIm;
            constexpr std::size_t kPadBins = kConvVectors * 4u;
            const math::Float4 half4 = math::Float4::Splat(0.5f);

            for (std::size_t c0 = 0; c0 < static_cast<std::size_t>(kChannels); c0 += 2u)
            {
                const bool hasSecond = (c0 + 1u < static_cast<std::size_t>(kChannels));
                loadChannelFrame(c0, fftRe.data());
                if (hasSecond)
                    loadChannelFrame(c0 + 1u, fftIm.data());
                else
                    fftIm.fill(0.0f);

                convFft_.Forward(fftRe.data(), fftIm.data());

                std::array<float, kPadBins> xaRe {};
                std::array<float, kPadBins> xaIm {};
                xaRe[0] = fftRe[0];
                xaRe[FirTaps] = fftRe[FirTaps];

                if (hasSecond)
                {
                    std::array<float, kPadBins> xbRe {};
                    std::array<float, kPadBins> xbIm {};
                    xbRe[0] = fftIm[0];
                    xbRe[FirTaps] = fftIm[FirTaps];
                    std::size_t k = 1u;
                    for (; k + 4u <= FirTaps; k += 4u)
                    {
                        const std::size_t nk = kFftSize - k - 3u;
                        const math::Float4 ar = math::Float4::Load(fftRe.data() + k);
                        const math::Float4 ai = math::Float4::Load(fftIm.data() + k);
                        const math::Float4 br = math::Reverse(math::Float4::Load(fftRe.data() + nk));
                        const math::Float4 bi = math::Reverse(math::Float4::Load(fftIm.data() + nk));
                        ((ar + br) * half4).Store(xaRe.data() + k);
                        ((ai - bi) * half4).Store(xaIm.data() + k);
                        ((ai + bi) * half4).Store(xbRe.data() + k);
                        ((br - ar) * half4).Store(xbIm.data() + k);
                    }
                    for (; k < FirTaps; ++k)
                    {
                        const std::size_t nk = kFftSize - k;
                        const float ar = fftRe[k], ai = fftIm[k], br = fftRe[nk], bi = fftIm[nk];
                        xaRe[k] = 0.5f * (ar + br);
                        xaIm[k] = 0.5f * (ai - bi);
                        xbRe[k] = 0.5f * (ai + bi);
                        xbIm[k] = 0.5f * (br - ar);
                    }
                    accumChannel(c0, xaRe.data(), xaIm.data());
                    accumChannel(c0 + 1u, xbRe.data(), xbIm.data());
                }
                else
                {
                    for (std::size_t k = 1u; k < FirTaps; ++k)
                    {
                        xaRe[k] = fftRe[k];
                        xaIm[k] = fftIm[k];
                    }
                    accumChannel(c0, xaRe.data(), xaIm.data());
                }
            }

            // Pack conjugate-symmetric YL + j*YR into one inverse complex FFT.
            std::array<float, kPadBins> yrBufRe {};
            std::array<float, kPadBins> yrBufIm {};
            std::array<float, kPadBins> ylBufRe {};
            std::array<float, kPadBins> ylBufIm {};
            for (std::size_t v = 0; v < kConvVectors; ++v)
            {
                yLRe[v].Store(ylBufRe.data() + v * 4u);
                yLIm[v].Store(ylBufIm.data() + v * 4u);
                yRRe[v].Store(yrBufRe.data() + v * 4u);
                yRIm[v].Store(yrBufIm.data() + v * 4u);
            }
            fftRe[0] = ylBufRe[0];
            fftIm[0] = yrBufRe[0];
            fftRe[FirTaps] = ylBufRe[FirTaps];
            fftIm[FirTaps] = yrBufRe[FirTaps];
            {
                std::size_t k = 1u;
                for (; k + 4u <= FirTaps; k += 4u)
                {
                    const std::size_t nk = kFftSize - k - 3u;
                    const math::Float4 r0 = math::Float4::Load(ylBufRe.data() + k);
                    const math::Float4 i0 = math::Float4::Load(ylBufIm.data() + k);
                    const math::Float4 r1 = math::Float4::Load(yrBufRe.data() + k);
                    const math::Float4 i1 = math::Float4::Load(yrBufIm.data() + k);
                    (r0 - i1).Store(fftRe.data() + k);
                    (i0 + r1).Store(fftIm.data() + k);
                    math::Reverse(r0 + i1).Store(fftRe.data() + nk);
                    math::Reverse(r1 - i0).Store(fftIm.data() + nk);
                }
                for (; k < FirTaps; ++k)
                {
                    const std::size_t nk = kFftSize - k;
                    const float r0 = ylBufRe[k], i0 = ylBufIm[k], r1 = yrBufRe[k], i1 = yrBufIm[k];
                    fftRe[k] = r0 - i1;
                    fftIm[k] = i0 + r1;
                    fftRe[nk] = r0 + i1;
                    fftIm[nk] = r1 - i0;
                }
            }

            convFft_.Inverse(fftRe.data(), fftIm.data());

            {
                std::size_t i = 0;
                for (; i + 4u <= chunk; i += 4u)
                {
                    math::FlushTiny(math::Float4::Load(fftRe.data() + FirTaps + i), 1.0e-24f).Store(outL + offset + i);
                    math::FlushTiny(math::Float4::Load(fftIm.data() + FirTaps + i), 1.0e-24f).Store(outR + offset + i);
                }
                for (; i < chunk; ++i)
                {
                    outL[offset + i] = math::FlushTiny(fftRe[FirTaps + i], 1.0e-24f);
                    outR[offset + i] = math::FlushTiny(fftIm[FirTaps + i], 1.0e-24f);
                }
            }

            if (sampleMaxIn[chunk - 1u] > 1.0e-15f
                || math::Abs(outL[offset + chunk - 1u]) > 1.0e-15f
                || math::Abs(outR[offset + chunk - 1u]) > 1.0e-15f)
            {
                silentTicks_ = 0;
                silent_ = false;
            }
            else
            {
                for (std::size_t i = 0; i < chunk; ++i)
                {
                    if (sampleMaxIn[i] > 1.0e-15f || math::Abs(outL[offset + i]) > 1.0e-15f || math::Abs(outR[offset + i]) > 1.0e-15f)
                    {
                        silentTicks_ = 0;
                        silent_ = false;
                    }
                    else
                    {
                        if (silentTicks_ <= static_cast<int>(FirTaps))
                            ++silentTicks_;
                        if (silentTicks_ > static_cast<int>(FirTaps))
                            silent_ = true;
                    }
                }
            }

            revPos_ = newWp;
            validSamples_ = math::Min(validSamples_ + chunk, FirTaps);
            offset += chunk;
        }
    }

    // Evaluate decoded left/right complex frequency response at bin `b` for direction (az, el).
    void EvaluateDecodedResponse(double azimuthRad, double elevationRad, std::size_t bin,
                                 math::Complex& outL, math::Complex& outR) const noexcept
    {
        outL = {};
        outR = {};
        if (!prepared_ || bin >= kBins)
            return;

        double y[kChannels] {};
        EvaluateSn3d(Order, azimuthRad, elevationRad, y);
        const double invN = 1.0 / static_cast<double>(FirTaps);
        const int halfTap = static_cast<int>(FirTaps / 2u);

        for (std::size_t t = 0; t < FirTaps; ++t)
        {
            double tapL = 0.0;
            double tapR = 0.0;
            for (int c = 0; c < kChannels; ++c)
            {
                tapL += y[c] * static_cast<double>(firL_[static_cast<std::size_t>(c)][t]);
                tapR += y[c] * static_cast<double>(firR_[static_cast<std::size_t>(c)][t]);
            }
            const double angle = -math::kTwoPi * static_cast<double>(bin) * static_cast<double>(static_cast<int>(t) - halfTap) * invN;
            double sn = 0.0, cs = 1.0;
            math::SinCos(angle, sn, cs);
            outL.re += tapL * cs;
            outL.im += tapL * sn;
            outR.re += tapR * cs;
            outR.im += tapR * sn;
        }
    }

    int LatencySamples() const noexcept { return static_cast<int>(FirTaps / 2u); }
    bool IsPrepared() const noexcept { return prepared_; }
    bool IsSilent() const noexcept { return silent_; }
    double SampleRate() const noexcept { return sampleRate_; }

private:
    double sampleRate_ = 48000.0;
    double crossoverHz_ = 1500.0;
    bool useMagLs_ = true;
    bool prepared_ = false;
    bool silent_ = true;
    std::size_t revPos_ = 0;
    std::size_t validSamples_ = 0;
    int silentTicks_ = static_cast<int>(FirTaps) + 1;

    std::array<std::array<float, FirTaps>, kChannels> firL_ {};
    std::array<std::array<float, FirTaps>, kChannels> firR_ {};
    std::array<std::array<float, 2u * FirTaps>, kChannels> ring_ {};
    spectral::ComplexFft<float, kFftSize> convFft_ {};
    std::array<std::array<math::Float4, kConvVectors>, kChannels> firLSpecRe_ {};
    std::array<std::array<math::Float4, kConvVectors>, kChannels> firLSpecIm_ {};
    std::array<std::array<math::Float4, kConvVectors>, kChannels> firRSpecRe_ {};
    std::array<std::array<math::Float4, kConvVectors>, kChannels> firRSpecIm_ {};
};

} // namespace protocodus::dsp::spatial
