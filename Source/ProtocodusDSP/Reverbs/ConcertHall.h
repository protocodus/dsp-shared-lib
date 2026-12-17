#pragma once

// A golden-ratio (phi) and Fibonacci concert hall reverb extracted from Keyra.
//
// Architecture (golden-ratio 1 : phi : phi^2 proportions and Fibonacci scaling):
// 1. Pre-delay (0.5..13 ms quadratic in Size) and a fixed 42 Hz sub-bass
//    clarity shelf (-2.1 dB, 1/sqrt(phi)) before the input diffuser [estimate].
// 2. Four-stage allpass input diffuser per channel (2.1, 3.73, 4.98, 8.9 ms,
//    scaled by cbrt(phi) on right) with golden-ratio orthogonal L/R bloom
//    rotation between stages 2 and 3 [estimate]. These delays alone are kept
//    off the golden ratio; kDiffuserSeconds says why.
// 3. 32-line Hadamard feedback delay network with Fibonacci prime lengths
//    (21..89 ms at Size = 0.5, spanning sqrt(phi)^3 down and sqrt(phi) up,
//    RT60 = 0.89 s * phi^(4 * Size - 2) from 0.340 s to 2.330 s) [estimate],
//    dual one-pole air/bass decay shelves (250 Hz / 3913 Hz), 16 incommensurate
//    golden-angle modulated lines (0.144..0.610 Hz, 4-point Hermite cubic),
//    and 8 alternating-L/R Fibonacci in-loop dispersion allpasses [estimate].
// 4. Symmetrical Thue-Morse pair alternation across Walsh rows for orthogonal
//    multi-microphone or stereo decorrelated outputs [spec: Walsh orthogonality].
// 5. Geometric 13-reflection early-reflection hall (5 primary walls + overhead
//    stage canopy gated smoothly above Size 0.25 + 7 second-order bounces)
//    with wall absorption shelf and continuous L/R Fibonacci micro-diffusion
//    [reported: ISO 9613-1 air absorption ratio; estimate: hall dimensions].

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <array>
#include <cstddef>

namespace protocodus::dsp::reverbs {

namespace detail {

struct ConcertHallSizing
{
    static constexpr double kPhi = 1.6180339887498948482;
    static constexpr double kInvPhi = 0.6180339887498948482;
    static constexpr double kInvPhi2 = 0.3819660112501051518;
    static constexpr double kInvPhi3 = 0.2360679774997896964;
    static constexpr double kSqrtPhi = 1.2720196495140690;
    static constexpr double kCbrtPhi = 1.1739849967053284;
    static constexpr double kScaleSpan = kPhi * kPhi;

    static constexpr double kSoundSpeed = 343.0; // m/s (estimate, ~20 C)
    static constexpr double kReferenceRate = 48000.0;

    static constexpr int kLines = 32;
    static constexpr int kMaxChunk = 32;
    static constexpr int kDiffuserStages = 4;
    static constexpr int kInnerDiffuserLines = 8;
    static constexpr int kModulatedLines = 16;
    static constexpr int kModulatedStart = kLines - kModulatedLines;
    static constexpr int kEarlyReflections = 13;

    static constexpr double kMiddleT60 = 0.89; // s at Size = 0.5 (Fibonacci)
    static constexpr double kHighDecayRate = 283.9;
    static constexpr double kAirCrossoverHz = 4500.0 / 1.15;
    static constexpr double kBassCrossoverHz = 250.0;
    static constexpr double kSubClarityHz = 42.0;

    static constexpr float kRoomLevel = 0.556f;
    static constexpr float kRoomMix = 0.17677670f;  // 1 / sqrt(32)
    static constexpr float kRoomFeed = 0.35355339f; // 2 / sqrt(32)
    static constexpr double kWallReflection = 0.854;
    static constexpr double kEarlySpecular = 0.24;
    static constexpr double kEarlyWallCap = 0.15;

    static constexpr int kPreCapacity48k = 2048;
    static constexpr int kDiffCapacity48k = 1024;
    static constexpr int kInnerDiffCapacity48k = 512;
    static constexpr int kEarlyDiffCapacity48k = 256;
    static constexpr int kEarlyCapacity48k = 8192;

    static constexpr std::array<double, kLines> kLineSeconds { {
        0.021000, 0.022205, 0.023887, 0.024562, 0.025257, 0.027170, 0.027939, 0.030055,
        0.030905, 0.031779, 0.034187, 0.035154, 0.036148, 0.038886, 0.039986, 0.043015,
        0.044232, 0.045483, 0.048928, 0.050312, 0.054123, 0.055654, 0.057228, 0.061563,
        0.063304, 0.065095, 0.070026, 0.072006, 0.077461, 0.079652, 0.081905, 0.089000
    } };
    // Never in golden-ratio (Fibonacci) proportion: there every stage is the sum
    // of the two before it (2.1 + 3.4 = 5.5, 3.4 + 5.5 = 8.9 ms), so an echo
    // through two stages lands on one through the third, and the hall's onset
    // holds fewer separate echoes than four allpasses can give. The two middle
    // delays are the pair that measured denser on the complete hall: at 48 kHz
    // and Size 0.25 to 1, 37..68% of the eighth-millisecond slots from 40 to
    // 80 ms held an echo, against 37..61% in golden proportion, and more at each
    // size but the smallest, where they are level; the colour (1/12-octave
    // ripple) stayed within 0.05 dB. Chosen by ear over 2.1/3.4/5.5/8.9 in
    // Keyra (owner, 2026-12-16).
    static constexpr std::array<double, kDiffuserStages> kDiffuserSeconds { {
        0.0021, 0.00373, 0.00498, 0.0089
    } };
    static constexpr std::array<float, kDiffuserStages> kDiffuserSign { {
        1.0f, -1.0f, 1.0f, -1.0f
    } };
    static constexpr std::array<double, kInnerDiffuserLines> kInnerDiffuserSeconds { {
        0.00089, 0.00144, 0.00183, 0.00233, 0.00297, 0.00377, 0.00481, 0.00610
    } };
    static constexpr std::array<double, kModulatedLines> kLfoHz { {
        0.14400, 0.16099, 0.18630, 0.19698, 0.20828, 0.24101, 0.25483, 0.29489,
        0.31180, 0.32968, 0.38151, 0.40338, 0.42652, 0.49356, 0.52187, 0.61000
    } };

    static constexpr bool IsPrime(int n) noexcept
    {
        if (n <= 1)
            return false;
        for (int d = 2; d * d <= n; ++d)
        {
            if (n % d == 0)
                return false;
        }
        return true;
    }

    static constexpr int LineLength48k(int line, double lenScaleFactor) noexcept
    {
        int n = static_cast<int>(kLineSeconds[static_cast<std::size_t>(line)]
                                 * (lenScaleFactor * kReferenceRate)) | 1;
        while (!IsPrime(n))
            n += 2;
        return n;
    }

    static constexpr int LineRingCapacity48k(int line) noexcept
    {
        int size = 1;
        const int refPrime = LineLength48k(line, kSqrtPhi);
        const int need = static_cast<int>(refPrime + 0.5 + 0.001 * kReferenceRate) + 16;
        while (size < need)
            size <<= 1;
        return size;
    }

    static constexpr int TotalRingSamples48k() noexcept
    {
        int total = 0;
        for (int k = 0; k < kLines; ++k)
            total += LineRingCapacity48k(k);
        return total;
    }
};

} // namespace detail

struct ConcertHallConstants : detail::ConcertHallSizing
{
    static constexpr int kLongestRing48k = detail::ConcertHallSizing::LineRingCapacity48k(kLines - 1);
    static constexpr int kTotalRingSamples48k = detail::ConcertHallSizing::TotalRingSamples48k();

    static constexpr float WalshSign(int row, int line) noexcept
    {
        int bits = row & (line >> 1);
        int odd = 0;
        while (bits)
        {
            odd ^= bits & 1;
            bits >>= 1;
        }
        return odd ? -1.0f : 1.0f;
    }

    static constexpr bool HasInnerDiffuser(int line) noexcept
    {
        return (line & 3) == ((line >> 2) & 1);
    }

    static inline double DecayScale(float size) noexcept
    {
        const double r = math::Clamp(static_cast<double>(size), 0.0, 1.0);
        return math::Pow(kScaleSpan, 2.0 * r - 1.0);
    }

    static inline double LengthScale(float size) noexcept
    {
        const double r = math::Clamp(static_cast<double>(size), 0.0, 1.0);
        return r <= 0.5 ? math::Pow(kPhi, 3.0 * (r - 0.5)) : math::Pow(kPhi, r - 0.5);
    }

    static inline double ReverberationTimeSeconds(float size) noexcept
    {
        return kMiddleT60 * DecayScale(size);
    }
};

// Pure 3D golden-ratio hall early-reflection geometry solver (5 primary walls,
// stage canopy, and 7 second-order bounces).
struct ConcertHallGeometry
{
    struct Vec3
    {
        double x = 0.0, y = 0.0, z = 0.0;
    };

    struct Plane3
    {
        Vec3 normal {};
        double distance = 0.0;
    };

    struct HallBox
    {
        Vec3 along { 1.0, 0.0, 0.0 };
        Vec3 across { 0.0, 1.0, 0.0 };
        Vec3 up { 0.0, 0.0, 1.0 };
        double behind = 3.4;
        double beyond = 11.0;
        double lowSide = -4.45;
        double highSide = 4.45;
        double ceiling = 4.8;
        double canopyHeight = 3.07;
    };

    struct EarlyTapSet
    {
        std::array<double, ConcertHallConstants::kEarlyReflections> delaySamples {};
        std::array<double, ConcertHallConstants::kEarlyReflections> gain {};
    };

    static constexpr double Dot(Vec3 a, Vec3 b) noexcept
    {
        return a.x * b.x + a.y * b.y + a.z * b.z;
    }

    static inline double Norm(Vec3 v) noexcept
    {
        return math::Sqrt(Dot(v, v));
    }

    static inline Vec3 Unit(Vec3 v) noexcept
    {
        const double len = Norm(v);
        if (len <= 0.0)
            return { 1.0, 0.0, 0.0 };
        const double inv = 1.0 / len;
        return { v.x * inv, v.y * inv, v.z * inv };
    }

    static constexpr Vec3 Mirror(Vec3 p, Plane3 m) noexcept
    {
        const double h = 2.0 * (Dot(m.normal, p) - m.distance);
        return { p.x - h * m.normal.x, p.y - h * m.normal.y, p.z - h * m.normal.z };
    }

    static inline HallBox MakeDefaultHallBox(float size) noexcept
    {
        const double scale = ConcertHallConstants::DecayScale(size);
        const double lenScale = ConcertHallConstants::LengthScale(size);
        HallBox box {};
        box.along = { 1.0, 0.0, 0.0 };
        box.across = { 0.0, 1.0, 0.0 };
        box.up = { 0.0, 0.0, 1.0 };
        box.behind = 3.4 * scale;
        box.beyond = 11.0 * scale;
        box.lowSide = -4.45 * scale;
        box.highSide = 4.45 * scale;
        box.ceiling = 5.5 * scale - 0.7;
        box.canopyHeight = 3.77 * lenScale - 0.7;
        return box;
    }

    static inline EarlyTapSet ComputeReflections(const HallBox& box, Vec3 source, Vec3 micPos,
                                                 Vec3 micAxis, double cardioid, float size,
                                                 double sampleRate, int maxDelaySamples) noexcept
    {
        EarlyTapSet out {};
        const double r = math::Clamp(static_cast<double>(size), 0.0, 1.0);
        const double hallBlend = math::Clamp((r - 0.25) / 0.75, 0.0, 1.0);
        const Plane3 primary[5] {
            { { -box.along.x, -box.along.y, -box.along.z }, box.behind },
            { box.along, box.beyond },
            { { -box.across.x, -box.across.y, -box.across.z }, -box.lowSide },
            { box.across, box.highSide },
            { box.up, box.ceiling }
        };
        const double canopyW = hallBlend * math::Clamp((box.ceiling - box.canopyHeight - 0.2) / 0.8, 0.0, 1.0);
        const Plane3 canopyPlane { box.up, box.canopyHeight };
        constexpr int secondPairs[7][2] {
            { 2, 3 }, { 3, 2 }, { 2, 4 }, { 3, 4 }, { 0, 2 }, { 0, 3 }, { 1, 4 }
        };

        const Vec3 aim = Unit(micAxis);
        const double patternWeight = math::Clamp(cardioid, 0.0, 1.0);
        const auto pattern = [&](Vec3 from) noexcept -> double {
            const Vec3 delta { from.x - micPos.x, from.y - micPos.y, from.z - micPos.z };
            const double len = Norm(delta);
            const double cosAngle = len > 0.0 ? Dot(delta, aim) / len : 1.0;
            return 1.0 - patternWeight + patternWeight * 0.5 * (1.0 + cosAngle);
        };

        const Vec3 directVec { source.x - micPos.x, source.y - micPos.y, source.z - micPos.z };
        const double direct = math::Max(1.0e-6, Norm(directVec));
        const double facing = math::Max(0.05, pattern(source));
        const double maxDelay = static_cast<double>(math::Max(1, maxDelaySamples));
        const double rateOverSound = sampleRate / ConcertHallConstants::kSoundSpeed;

        for (int w = 0; w < 5; ++w)
        {
            const Vec3 image = Mirror(source, primary[w]);
            const double path = Norm({ image.x - micPos.x, image.y - micPos.y, image.z - micPos.z });
            out.delaySamples[static_cast<std::size_t>(w)] = math::Clamp((path - direct) * rateOverSound, 0.0, maxDelay);
            out.gain[static_cast<std::size_t>(w)] = math::Min(
                ConcertHallConstants::kEarlyWallCap,
                ConcertHallConstants::kEarlySpecular * ConcertHallConstants::kWallReflection
                    * (direct / math::Max(path, direct)) * (pattern(image) / facing));
        }

        if (canopyW > 0.0 && Dot(source, box.up) < box.canopyHeight && Dot(micPos, box.up) < box.canopyHeight)
        {
            const Vec3 image = Mirror(source, canopyPlane);
            const double path = Norm({ image.x - micPos.x, image.y - micPos.y, image.z - micPos.z });
            if (path > direct)
            {
                out.delaySamples[5] = math::Clamp((path - direct) * rateOverSound, 0.0, maxDelay);
                out.gain[5] = math::Min(
                    ConcertHallConstants::kEarlyWallCap,
                    ConcertHallConstants::kEarlySpecular * ConcertHallConstants::kWallReflection
                        * ConcertHallConstants::kInvPhi * canopyW * (direct / path) * (pattern(image) / facing));
            }
        }

        if (hallBlend > 0.0)
        {
            const double bounceCoeff = ConcertHallConstants::kEarlySpecular
                * ConcertHallConstants::kWallReflection * ConcertHallConstants::kWallReflection
                * ConcertHallConstants::kInvPhi * hallBlend;
            for (int j = 0; j < 7; ++j)
            {
                const Vec3 image = Mirror(Mirror(source, primary[secondPairs[j][0]]), primary[secondPairs[j][1]]);
                const double path = Norm({ image.x - micPos.x, image.y - micPos.y, image.z - micPos.z });
                const std::size_t slot = static_cast<std::size_t>(6 + j);
                out.delaySamples[slot] = math::Clamp((path - direct) * rateOverSound, 0.0, maxDelay);
                out.gain[slot] = math::Min(
                    ConcertHallConstants::kEarlyWallCap,
                    bounceCoeff * (direct / math::Max(path, direct)) * (pattern(image) / facing));
            }
        }
        return out;
    }
};

// Shared time-varying filter, delay, diffuser, LFO and glide parameters for one
// Golden-Ratio concert hall instance (reusable by single or multi-mic engines).
struct ConcertHallDesign
{
    using C = ConcertHallConstants;

    template <typename Pred>
    static inline int NearestPrime(int approx, int lo, int hi, Pred&& used) noexcept
    {
        const int base = math::Max(lo | 1, math::Min(hi - ((hi & 1) == 0 ? 1 : 0), approx | 1));
        for (int off = 0;; off += 2)
        {
            const int up = base + off;
            const int dn = base - off;
            bool any = false;
            if (up <= hi)
            {
                any = true;
                if (C::IsPrime(up) && !used(up))
                    return up;
            }
            if (off > 0 && dn >= lo)
            {
                any = true;
                if (C::IsPrime(dn) && !used(dn))
                    return dn;
            }
            if (!any)
                break;
        }
        return base;
    }

    void ResetPhase() noexcept
    {
        for (int i = 0; i < C::kModulatedLines; ++i)
        {
            const double ph = math::kTwoPi * static_cast<double>(i) * C::kInvPhi2;
            double sn = 0.0, cs = 1.0;
            math::SinCos(ph, sn, cs);
            lfoRe[static_cast<std::size_t>(i)] = cs;
            lfoIm[static_cast<std::size_t>(i)] = sn;
        }
    }

    void Prepare(double sampleRateIn, int maxRateMultipleIn) noexcept
    {
        maxRateMultiple = maxRateMultipleIn >= 4 ? 4 : 1;
        const double maxSupported = C::kReferenceRate * static_cast<double>(maxRateMultiple);
        sampleRate = (math::IsFinite(sampleRateIn) && sampleRateIn > 0.0)
            ? math::Clamp(sampleRateIn, 8000.0, maxSupported)
            : C::kReferenceRate;

        preMask = C::kPreCapacity48k * maxRateMultiple - 1;
        diffMask = C::kDiffCapacity48k * maxRateMultiple - 1;
        innerDiffMask = C::kInnerDiffCapacity48k * maxRateMultiple - 1;
        earlyDiffMask = C::kEarlyDiffCapacity48k * maxRateMultiple - 1;
        earlyMask = C::kEarlyCapacity48k * maxRateMultiple - 1;
        longestRingMask = C::kLongestRing48k * maxRateMultiple - 1;

        const double rateScale = sampleRate / C::kReferenceRate;

        int diff48[2][C::kDiffuserStages] {};
        for (int ch = 0; ch < 2; ++ch)
        {
            for (int st = 0; st < C::kDiffuserStages; ++st)
            {
                const int approx = static_cast<int>(C::kDiffuserSeconds[static_cast<std::size_t>(st)]
                                                    * (ch == 0 ? 1.0 : C::kCbrtPhi) * C::kReferenceRate);
                const int p48 = NearestPrime(approx, 3, 1021, [&](int cand) noexcept {
                    for (int c0 = 0; c0 <= ch; ++c0)
                    {
                        const int lim = c0 == ch ? st : C::kDiffuserStages;
                        for (int s0 = 0; s0 < lim; ++s0)
                        {
                            if (diff48[c0][s0] == cand)
                                return true;
                        }
                    }
                    return false;
                });
                diff48[ch][st] = p48;
                diffDelay[static_cast<std::size_t>(ch)][static_cast<std::size_t>(st)] = math::Clamp(
                    math::RoundToInt(static_cast<double>(p48) * rateScale), 3, diffMask - 2);
            }
        }

        for (int idx = 0; idx < C::kInnerDiffuserLines; ++idx)
        {
            const int approx = static_cast<int>(C::kInnerDiffuserSeconds[static_cast<std::size_t>(idx)]
                                                * C::kReferenceRate);
            const int p48 = NearestPrime(approx, 3, 509, [&](int cand) noexcept {
                for (int j = 0; j < idx; ++j)
                {
                    if (innerDiff48[static_cast<std::size_t>(j)] == cand)
                        return true;
                }
                return false;
            });
            innerDiff48[static_cast<std::size_t>(idx)] = p48;
            innerDiffDelay[static_cast<std::size_t>(idx)] = math::Clamp(
                math::RoundToInt(static_cast<double>(p48) * rateScale), 3, innerDiffMask - 2);
        }

        int early48[2] {};
        for (int ch = 0; ch < 2; ++ch)
        {
            const int approx = static_cast<int>(0.0021 * (ch == 0 ? 1.0 : C::kSqrtPhi) * C::kReferenceRate);
            const int p48 = NearestPrime(approx, 3, 253, [&](int cand) noexcept {
                return ch == 1 && cand == early48[0];
            });
            early48[ch] = p48;
            earlyDiffDelay[static_cast<std::size_t>(ch)] = math::Clamp(
                math::RoundToInt(static_cast<double>(p48) * rateScale), 3, earlyDiffMask - 2);
        }

        // Fixed 42 Hz sub-bass clarity shelf (-2.1 dB) and fixed air/bass crossovers
        // so Size glides never shift filter poles.
        const double subGain = 1.0 / C::kSqrtPhi;
        const double wSub = math::Tan(math::kPi * math::Min(C::kSubClarityHz, 0.45 * sampleRate) / sampleRate);
        const double a1Sub = (wSub - 1.0) / (wSub + 1.0);
        subA1 = static_cast<float>(a1Sub);
        subB0 = static_cast<float>(0.5 * (subGain * (1.0 + a1Sub) + (1.0 - a1Sub)));
        subB1 = static_cast<float>(0.5 * (subGain * (1.0 + a1Sub) - (1.0 - a1Sub)));

        const double wAir = math::Tan(math::kPi * math::Min(C::kAirCrossoverHz, 0.45 * sampleRate) / sampleRate);
        const double a1Air = (wAir - 1.0) / (wAir + 1.0);
        airA1 = static_cast<float>(a1Air);

        const double wLo = math::Tan(math::kPi * math::Min(C::kBassCrossoverHz, 0.45 * sampleRate) / sampleRate);
        loA1 = static_cast<float>((wLo - 1.0) / (wLo + 1.0));

        constexpr double lowRate = 60.0 / C::kMiddleT60;
        const double wallHighOverLow = math::Exp(
            -0.5 * (C::kHighDecayRate / lowRate) * (-math::Log(C::kWallReflection * C::kWallReflection)))
            / C::kWallReflection;
        earlyA1 = static_cast<float>(a1Air);
        earlyB0 = static_cast<float>(0.5 * (1.0 + a1Air + wallHighOverLow * (1.0 - a1Air)));
        earlyB1 = static_cast<float>(0.5 * (1.0 + a1Air - wallHighOverLow * (1.0 - a1Air)));

        for (int i = 0; i < C::kModulatedLines; ++i)
        {
            const double w = math::kTwoPi * C::kLfoHz[static_cast<std::size_t>(i)] / sampleRate;
            double sn = 0.0, cs = 1.0;
            math::SinCos(w, sn, cs);
            lfoStepRe[static_cast<std::size_t>(i)] = cs;
            lfoStepIm[static_cast<std::size_t>(i)] = sn;
        }
        ResetPhase();

        int offset = 0;
        for (int k = 0; k < C::kLines; ++k)
        {
            ringStart[static_cast<std::size_t>(k)] = offset;
            const int cap = C::LineRingCapacity48k(k) * maxRateMultiple;
            ringMask[static_cast<std::size_t>(k)] = cap - 1;
            offset += cap;
        }

        preAt = 0;
        diffAt = 0;
        innerDiffAt = 0;
        ringAt = 0;
        earlyAt = 0;
        earlyDiffAt = 0;
        const float keepSize = (sized >= 0.0f) ? sized : 0.5f;
        sized = -1.0f;
        gliding = 0;
        SetSize(keepSize, false);
    }

    void SetSize(float sizeIn, bool glide = true) noexcept
    {
        const float room = math::Clamp(math::IsFinite(sizeIn) ? sizeIn : 0.5f, 0.0f, 1.0f);
        if (room == sized)
            return;
        sized = room;

        const double r = static_cast<double>(room);
        const double rateScale = sampleRate / C::kReferenceRate;
        const double scale = C::DecayScale(room);
        const double lenScale = C::LengthScale(room);
        const double low = 60.0 / (C::kMiddleT60 * scale);
        const double high = C::kHighDecayRate / scale;
        const double a1 = static_cast<double>(airA1);
        const double a1Lo = static_cast<double>(loA1);
        const double bassRatio = C::kInvPhi + (C::kPhi * 1.08 - C::kInvPhi) * r;

        int p48[C::kLines] {};
        int target[C::kLines] {};
        double b0T[C::kLines] {}, b1T[C::kLines] {}, lb0T[C::kLines] {}, lb1T[C::kLines] {};
        double furthest = 0.0;

        for (int k = 0; k < C::kLines; ++k)
        {
            const std::size_t ks = static_cast<std::size_t>(k);
            const bool hasInner = C::HasInnerDiffuser(k);
            const int maxRingNeed = ringMask[ks] + 1 - static_cast<int>(0.001 * sampleRate) - 6;
            const int approx48 = static_cast<int>(C::kLineSeconds[ks] * lenScale * C::kReferenceRate)
                - (hasInner ? innerDiff48[static_cast<std::size_t>(k >> 2)] : 0);
            p48[k] = NearestPrime(approx48, 37, 6500, [&](int cand) noexcept {
                for (int j = 0; j < k; ++j)
                {
                    if (p48[j] == cand)
                        return true;
                }
                return false;
            });
            target[k] = math::Clamp(
                math::RoundToInt(static_cast<double>(p48[k]) * rateScale),
                C::kMaxChunk + 4,
                math::Max(C::kMaxChunk + 6, maxRingNeed));

            const int innerExtra = hasInner ? innerDiffDelay[static_cast<std::size_t>(k >> 2)] : 0;
            const double pass = static_cast<double>(target[k] + innerExtra) / sampleRate;
            const double lowGain = math::Pow(10.0, -low * pass / 20.0);
            const double highGain = math::Pow(10.0, -high * pass / 20.0);
            b0T[k] = 0.5 * (lowGain * (1.0 + a1) + highGain * (1.0 - a1));
            b1T[k] = 0.5 * (lowGain * (1.0 + a1) - highGain * (1.0 - a1));

            const double maxRel = 0.9999 / math::Max(1.0e-6, lowGain);
            const double rel = math::Min(maxRel, math::Pow(10.0, -(low / bassRatio - low) * pass / 20.0));
            lb0T[k] = 0.5 * (rel * (1.0 + a1Lo) + (1.0 - a1Lo));
            lb1T[k] = 0.5 * (rel * (1.0 + a1Lo) - (1.0 - a1Lo));

            const double from = gliding > 0 ? glideAt[ks] : static_cast<double>(delay[ks]);
            furthest = math::Max(furthest, math::Abs(static_cast<double>(target[k]) - from));
        }

        const double preTargetD = math::Clamp(
            (0.0005 + (0.013 - 0.0005) * (r * r)) * sampleRate,
            1.0,
            static_cast<double>(preMask - 3));
        const double diffGTargetD = C::kInvPhi2 + (C::kInvPhi - C::kInvPhi2) * r;
        const double diffRotTargetD = r * C::kInvPhi3;
        const double innerGTargetD = C::kInvPhi2 * r;
        const double earlyDiffGTargetD = C::kInvPhi2 * r;
        const double earlyCrossTargetD = C::kInvPhi3 * r;
        const double modDepthTargetD = math::Min(
            (0.000055 + (0.00055 - 0.000055) * (r * r)) * sampleRate,
            0.15 * static_cast<double>(target[C::kModulatedStart]));
        const double feedScaleTargetD = math::Sqrt((0.8 / C::kMiddleT60) * (lenScale / scale));

        const int samples = glide
            ? static_cast<int>(math::Clamp(32.0 * furthest, 0.02 * sampleRate, 0.15 * sampleRate))
            : 0;
        const double invN = samples > 0 ? 1.0 / static_cast<double>(samples) : 0.0;

        for (int k = 0; k < C::kLines; ++k)
        {
            const std::size_t ks = static_cast<std::size_t>(k);
            b0Target[ks] = b0T[k];
            b1Target[ks] = b1T[k];
            loB0Target[ks] = lb0T[k];
            loB1Target[ks] = lb1T[k];
            if (samples == 0)
            {
                delay[ks] = target[k];
                glideAt[ks] = static_cast<double>(target[k]);
                glideStep[ks] = 0.0;
                b0[ks] = b0T[k];
                b0Step[ks] = 0.0;
                b1[ks] = b1T[k];
                b1Step[ks] = 0.0;
                loB0[ks] = lb0T[k];
                loB0Step[ks] = 0.0;
                loB1[ks] = lb1T[k];
                loB1Step[ks] = 0.0;
            }
            else
            {
                if (gliding == 0)
                    glideAt[ks] = static_cast<double>(delay[ks]);
                delay[ks] = target[k];
                glideStep[ks] = (static_cast<double>(target[k]) - glideAt[ks]) * invN;
                b0Step[ks] = (b0T[k] - b0[ks]) * invN;
                b1Step[ks] = (b1T[k] - b1[ks]) * invN;
                loB0Step[ks] = (lb0T[k] - loB0[ks]) * invN;
                loB1Step[ks] = (lb1T[k] - loB1[ks]) * invN;
            }
        }

        preTarget = preTargetD;
        diffGTarget = diffGTargetD;
        diffRotTarget = diffRotTargetD;
        innerGTarget = innerGTargetD;
        earlyDiffGTarget = earlyDiffGTargetD;
        earlyCrossTarget = earlyCrossTargetD;
        modDepthTarget = modDepthTargetD;
        feedScaleTarget = feedScaleTargetD;

        if (samples == 0)
        {
            preDelay = preTarget;
            preStep = 0.0;
            diffGNow = diffGTarget;
            diffGStep = 0.0;
            diffRotNow = diffRotTarget;
            diffRotStep = 0.0;
            innerGNow = innerGTarget;
            innerGStep = 0.0;
            earlyDiffGNow = earlyDiffGTarget;
            earlyDiffGStep = 0.0;
            earlyCrossNow = earlyCrossTarget;
            earlyCrossStep = 0.0;
            modDepthNow = modDepthTarget;
            modDepthStep = 0.0;
            feedScaleNow = feedScaleTarget;
            feedScaleStep = 0.0;
        }
        else
        {
            preStep = (preTarget - preDelay) * invN;
            diffGStep = (diffGTarget - diffGNow) * invN;
            diffRotStep = (diffRotTarget - diffRotNow) * invN;
            innerGStep = (innerGTarget - innerGNow) * invN;
            earlyDiffGStep = (earlyDiffGTarget - earlyDiffGNow) * invN;
            earlyCrossStep = (earlyCrossTarget - earlyCrossNow) * invN;
            modDepthStep = (modDepthTarget - modDepthNow) * invN;
            feedScaleStep = (feedScaleTarget - feedScaleNow) * invN;
        }
        gliding = samples;
    }

    void Settle() noexcept
    {
        gliding = 0;
        for (int k = 0; k < C::kLines; ++k)
        {
            const std::size_t ks = static_cast<std::size_t>(k);
            glideAt[ks] = static_cast<double>(delay[ks]);
            glideStep[ks] = 0.0;
            b0[ks] = b0Target[ks];
            b0Step[ks] = 0.0;
            b1[ks] = b1Target[ks];
            b1Step[ks] = 0.0;
            loB0[ks] = loB0Target[ks];
            loB0Step[ks] = 0.0;
            loB1[ks] = loB1Target[ks];
            loB1Step[ks] = 0.0;
        }
        preDelay = preTarget;
        preStep = 0.0;
        diffGNow = diffGTarget;
        diffGStep = 0.0;
        diffRotNow = diffRotTarget;
        diffRotStep = 0.0;
        innerGNow = innerGTarget;
        innerGStep = 0.0;
        earlyDiffGNow = earlyDiffGTarget;
        earlyDiffGStep = 0.0;
        earlyCrossNow = earlyCrossTarget;
        earlyCrossStep = 0.0;
        modDepthNow = modDepthTarget;
        modDepthStep = 0.0;
        feedScaleNow = feedScaleTarget;
        feedScaleStep = 0.0;
    }

    void AdvanceBlock(int frames) noexcept
    {
        preAt = (preAt + frames) & preMask;
        diffAt = (diffAt + frames) & diffMask;
        innerDiffAt = (innerDiffAt + frames) & innerDiffMask;
        for (int i = 0; i < C::kModulatedLines; ++i)
        {
            const std::size_t is = static_cast<std::size_t>(i);
            double re = lfoRe[is];
            double im = lfoIm[is];
            const double sr = lfoStepRe[is];
            const double si = lfoStepIm[is];
            for (int s = 0; s < frames; ++s)
            {
                const double nr = re * sr - im * si;
                im = re * si + im * sr;
                re = nr;
            }
            lfoRe[is] = re;
            lfoIm[is] = im;
        }

        if (gliding > 0)
        {
            const int glideSteps = math::Min(frames, gliding);
            for (int s = 0; s < glideSteps; ++s)
            {
                for (int k = 0; k < C::kLines; ++k)
                {
                    const std::size_t ks = static_cast<std::size_t>(k);
                    glideAt[ks] += glideStep[ks];
                    b0[ks] += b0Step[ks];
                    b1[ks] += b1Step[ks];
                    loB0[ks] += loB0Step[ks];
                    loB1[ks] += loB1Step[ks];
                }
                preDelay += preStep;
                diffGNow += diffGStep;
                diffRotNow += diffRotStep;
                innerGNow += innerGStep;
                earlyDiffGNow += earlyDiffGStep;
                earlyCrossNow += earlyCrossStep;
                modDepthNow += modDepthStep;
                feedScaleNow += feedScaleStep;
            }
            gliding -= glideSteps;
            if (gliding == 0)
                Settle();
        }

        ringAt = (ringAt + frames) & longestRingMask;
        earlyAt = (earlyAt + frames) & earlyMask;
        earlyDiffAt = (earlyDiffAt + frames) & earlyDiffMask;
    }

    int maxRateMultiple = 1;
    double sampleRate = C::kReferenceRate;
    int preMask = C::kPreCapacity48k - 1;
    int diffMask = C::kDiffCapacity48k - 1;
    int innerDiffMask = C::kInnerDiffCapacity48k - 1;
    int earlyDiffMask = C::kEarlyDiffCapacity48k - 1;
    int earlyMask = C::kEarlyCapacity48k - 1;
    int longestRingMask = C::kLongestRing48k - 1;

    int preAt = 0, diffAt = 0, innerDiffAt = 0, ringAt = 0, earlyAt = 0, earlyDiffAt = 0;
    int gliding = 0;
    float sized = -1.0f;

    float airA1 = 0.0f, loA1 = 0.0f;
    float subB0 = 1.0f, subB1 = 0.0f, subA1 = 0.0f;
    float earlyB0 = 1.0f, earlyB1 = 0.0f, earlyA1 = 0.0f;

    std::array<int, C::kLines> ringStart {}, ringMask {}, delay {};
    std::array<std::array<int, C::kDiffuserStages>, 2> diffDelay {};
    std::array<int, C::kInnerDiffuserLines> innerDiff48 {}, innerDiffDelay {};
    std::array<int, 2> earlyDiffDelay {};

    std::array<double, C::kLines> glideAt {}, glideStep {};
    std::array<double, C::kLines> b0 {}, b1 {}, b0Target {}, b1Target {}, b0Step {}, b1Step {};
    std::array<double, C::kLines> loB0 {}, loB1 {}, loB0Target {}, loB1Target {}, loB0Step {}, loB1Step {};

    double preDelay = 0.0, preTarget = 0.0, preStep = 0.0;
    double diffGNow = 0.0, diffGTarget = 0.0, diffGStep = 0.0;
    double diffRotNow = 0.0, diffRotTarget = 0.0, diffRotStep = 0.0;
    double innerGNow = 0.0, innerGTarget = 0.0, innerGStep = 0.0;
    double earlyDiffGNow = 0.0, earlyDiffGTarget = 0.0, earlyDiffGStep = 0.0;
    double earlyCrossNow = 0.0, earlyCrossTarget = 0.0, earlyCrossStep = 0.0;
    double modDepthNow = 0.0, modDepthTarget = 0.0, modDepthStep = 0.0;
    double feedScaleNow = 1.0, feedScaleTarget = 1.0, feedScaleStep = 0.0;

    std::array<double, C::kModulatedLines> lfoRe {}, lfoIm {}, lfoStepRe {}, lfoStepIm {};
};

// Audio-rate delay and filter state for the Golden-Ratio 32-line FDN tank.
// Supports both standalone stereo readout and multi-mic Walsh-row taps.
template <int MaximumRateMultiple>
struct ConcertHallTankState
{
    static_assert(MaximumRateMultiple == 1 || MaximumRateMultiple == 4);
    using C = ConcertHallConstants;

    struct TankTap
    {
        int walshRow = 2;
        float* outLeft = nullptr;
        float* outRight = nullptr;
    };

    // Strictly O(1) audio-thread-safe reset via horizon tracking.
    void Reset() noexcept
    {
        airIn.fill(0.0f);
        airState.fill(0.0f);
        loIn.fill(0.0f);
        loState.fill(0.0f);
        subIn.fill(0.0f);
        subState.fill(0.0f);
        validFrames = 0;
    }

    // Setup-time full zeroing of all delay buffers and filter states.
    void Clear() noexcept
    {
        Reset();
        ring.fill(0.0f);
        for (auto& ch : preBuf)
            ch.fill(0.0f);
        for (auto& ch : diffBuf)
            for (auto& st : ch)
                st.fill(0.0f);
        for (auto& line : innerDiffBuf)
            line.fill(0.0f);
    }

    void FlushTiny(float threshold = 1.0e-18f) noexcept
    {
        for (int k = 0; k < C::kLines; ++k)
        {
            const std::size_t ks = static_cast<std::size_t>(k);
            if (math::Abs(airIn[ks]) < threshold)
                airIn[ks] = 0.0f;
            if (math::Abs(airState[ks]) < threshold)
                airState[ks] = 0.0f;
            if (math::Abs(loIn[ks]) < threshold)
                loIn[ks] = 0.0f;
            if (math::Abs(loState[ks]) < threshold)
                loState[ks] = 0.0f;
        }
        for (int c = 0; c < 2; ++c)
        {
            const std::size_t cs = static_cast<std::size_t>(c);
            if (math::Abs(subIn[cs]) < threshold)
                subIn[cs] = 0.0f;
            if (math::Abs(subState[cs]) < threshold)
                subState[cs] = 0.0f;
        }
    }

    void CopyBlockFrom(const ConcertHallTankState& src, const ConcertHallDesign& design, int frames) noexcept
    {
        const auto copyRing = [frames](float* dst, const float* from, int at, int capacity) noexcept {
            const int first = math::Min(frames, capacity - at);
            for (int i = 0; i < first; ++i)
                dst[at + i] = from[at + i];
            for (int i = 0; i < frames - first; ++i)
                dst[i] = from[i];
        };

        for (int k = 0; k < C::kLines; ++k)
        {
            const std::size_t ks = static_cast<std::size_t>(k);
            const int start = design.ringStart[ks];
            const int mask = design.ringMask[ks];
            copyRing(ring.data() + start, src.ring.data() + start, design.ringAt & mask, mask + 1);
        }
        airIn = src.airIn;
        airState = src.airState;
        loIn = src.loIn;
        loState = src.loState;
        subIn = src.subIn;
        subState = src.subState;
        validFrames = src.validFrames;

        const int preCap = design.preMask + 1;
        for (int c = 0; c < 2; ++c)
        {
            const std::size_t cs = static_cast<std::size_t>(c);
            copyRing(preBuf[cs].data(), src.preBuf[cs].data(), design.preAt & design.preMask, preCap);
        }
        const int diffCap = design.diffMask + 1;
        for (int c = 0; c < 2; ++c)
        {
            const std::size_t cs = static_cast<std::size_t>(c);
            for (int st = 0; st < C::kDiffuserStages; ++st)
            {
                const std::size_t ss = static_cast<std::size_t>(st);
                copyRing(diffBuf[cs][ss].data(), src.diffBuf[cs][ss].data(),
                         design.diffAt & design.diffMask, diffCap);
            }
        }
        const int innerCap = design.innerDiffMask + 1;
        for (int idx = 0; idx < C::kInnerDiffuserLines; ++idx)
        {
            const std::size_t is = static_cast<std::size_t>(idx);
            copyRing(innerDiffBuf[is].data(), src.innerDiffBuf[is].data(),
                     design.innerDiffAt & design.innerDiffMask, innerCap);
        }
    }

    void ProcessChunk(const ConcertHallDesign& design,
                      const float* inLeft, const float* inRight,
                      const float* auxSpreadFeed,
                      const TankTap* taps, int tapCount,
                      int frames) noexcept
    {
        if (frames <= 0)
            return;
        if (frames > C::kMaxChunk)
            frames = C::kMaxChunk;

        const int gliding = math::Min(frames, design.gliding);
        const int baseValid = validFrames;
        const bool preFull = baseValid > design.preMask;
        const bool diffFull = baseValid > design.diffMask;
        const bool ringFull = baseValid > design.longestRingMask;
        const bool innerFull = baseValid > design.innerDiffMask;
        float diffFeed[2][C::kMaxChunk];

        // Stage 0: golden-ratio pre-delay + fixed 42 Hz sub-bass clarity shelf.
        const float sb0 = design.subB0;
        const float sb1 = design.subB1;
        const float sa1 = design.subA1;
        const int preMask = design.preMask;
        for (int c = 0; c < 2; ++c)
        {
            const float* in = c == 0 ? inLeft : inRight;
            float* pre = preBuf[static_cast<std::size_t>(c)].data();
            float sIn = subIn[static_cast<std::size_t>(c)];
            float sSt = subState[static_cast<std::size_t>(c)];
            double preD = design.preDelay;
            for (int s = 0; s < gliding; ++s)
            {
                preD += design.preStep;
                const int pa = design.preAt + s;
                const int whole = static_cast<int>(preD);
                const float pt = static_cast<float>(preD - static_cast<double>(whole));
                pre[pa & preMask] = in[s];
                const float a = (preFull || baseValid + s >= whole) ? pre[(pa - whole) & preMask] : 0.0f;
                const float b = (preFull || baseValid + s >= whole + 1) ? pre[(pa - whole - 1) & preMask] : 0.0f;
                const float x = a + (b - a) * pt;
                sSt = sb0 * x + sb1 * sIn - sa1 * sSt;
                sIn = x;
                diffFeed[c][s] = sSt;
            }
            if (gliding < frames)
            {
                const int whole = static_cast<int>(design.preTarget);
                const float pt = static_cast<float>(design.preTarget - static_cast<double>(whole));
                if (preFull)
                {
                    for (int s = gliding; s < frames; ++s)
                    {
                        const int pa = design.preAt + s;
                        pre[pa & preMask] = in[s];
                        const float a = pre[(pa - whole) & preMask];
                        const float b = pre[(pa - whole - 1) & preMask];
                        const float x = a + (b - a) * pt;
                        sSt = sb0 * x + sb1 * sIn - sa1 * sSt;
                        sIn = x;
                        diffFeed[c][s] = sSt;
                    }
                }
                else
                {
                    for (int s = gliding; s < frames; ++s)
                    {
                        const int pa = design.preAt + s;
                        pre[pa & preMask] = in[s];
                        const float a = (baseValid + s >= whole) ? pre[(pa - whole) & preMask] : 0.0f;
                        const float b = (baseValid + s >= whole + 1) ? pre[(pa - whole - 1) & preMask] : 0.0f;
                        const float x = a + (b - a) * pt;
                        sSt = sb0 * x + sb1 * sIn - sa1 * sSt;
                        sIn = x;
                        diffFeed[c][s] = sSt;
                    }
                }
            }
            subIn[static_cast<std::size_t>(c)] = math::FlushTiny(sIn, 1.0e-18f);
            subState[static_cast<std::size_t>(c)] = math::FlushTiny(sSt, 1.0e-18f);
        }

        // Stage 1: 4 Fibonacci allpasses per channel with golden-ratio orthogonal
        // L/R bloom rotation between stages 2 and 3.
        const int dMask = design.diffMask;
        for (int c = 0; c < 2; ++c)
        {
            float* out = diffFeed[c];
            for (int st = 0; st < 2; ++st)
            {
                float* buf = diffBuf[static_cast<std::size_t>(c)][static_cast<std::size_t>(st)].data();
                const int delayLen = design.diffDelay[static_cast<std::size_t>(c)][static_cast<std::size_t>(st)];
                const float sgn = C::kDiffuserSign[static_cast<std::size_t>(st)];
                double gNow = design.diffGNow;
                for (int s = 0; s < gliding; ++s)
                {
                    gNow += design.diffGStep;
                    const float g = sgn * static_cast<float>(gNow);
                    const int pos = (design.diffAt + s) & dMask;
                    const float delayed = (diffFull || baseValid + s >= delayLen) ? buf[(pos - delayLen) & dMask] : 0.0f;
                    const float w = out[s] + g * delayed;
                    buf[pos] = math::FlushTiny(w, 1.0e-18f);
                    out[s] = delayed - g * w;
                }
                const float gFixed = sgn * static_cast<float>(design.diffGTarget);
                if (diffFull)
                {
                    for (int s = gliding; s < frames; ++s)
                    {
                        const int pos = (design.diffAt + s) & dMask;
                        const float delayed = buf[(pos - delayLen) & dMask];
                        const float w = out[s] + gFixed * delayed;
                        buf[pos] = math::FlushTiny(w, 1.0e-18f);
                        out[s] = delayed - gFixed * w;
                    }
                }
                else
                {
                    for (int s = gliding; s < frames; ++s)
                    {
                        const int pos = (design.diffAt + s) & dMask;
                        const float delayed = (baseValid + s >= delayLen) ? buf[(pos - delayLen) & dMask] : 0.0f;
                        const float w = out[s] + gFixed * delayed;
                        buf[pos] = math::FlushTiny(w, 1.0e-18f);
                        out[s] = delayed - gFixed * w;
                    }
                }
            }
        }

        double rot = design.diffRotNow;
        for (int s = 0; s < gliding; ++s)
        {
            rot += design.diffRotStep;
            double sn = 0.0, cs = 1.0;
            math::SinCos(rot, sn, cs);
            const float csf = static_cast<float>(cs);
            const float snf = static_cast<float>(sn);
            const float l = diffFeed[0][s];
            const float r = diffFeed[1][s];
            diffFeed[0][s] = csf * l - snf * r;
            diffFeed[1][s] = snf * l + csf * r;
        }
        if (gliding < frames)
        {
            double sn = 0.0, cs = 1.0;
            math::SinCos(design.diffRotTarget, sn, cs);
            const float csf = static_cast<float>(cs);
            const float snf = static_cast<float>(sn);
            for (int s = gliding; s < frames; ++s)
            {
                const float l = diffFeed[0][s];
                const float r = diffFeed[1][s];
                diffFeed[0][s] = csf * l - snf * r;
                diffFeed[1][s] = snf * l + csf * r;
            }
        }

        for (int c = 0; c < 2; ++c)
        {
            float* out = diffFeed[c];
            for (int st = 2; st < C::kDiffuserStages; ++st)
            {
                float* buf = diffBuf[static_cast<std::size_t>(c)][static_cast<std::size_t>(st)].data();
                const int delayLen = design.diffDelay[static_cast<std::size_t>(c)][static_cast<std::size_t>(st)];
                const float sgn = C::kDiffuserSign[static_cast<std::size_t>(st)];
                double gNow = design.diffGNow;
                for (int s = 0; s < gliding; ++s)
                {
                    gNow += design.diffGStep;
                    const float g = sgn * static_cast<float>(gNow);
                    const int pos = (design.diffAt + s) & dMask;
                    const float delayed = (diffFull || baseValid + s >= delayLen) ? buf[(pos - delayLen) & dMask] : 0.0f;
                    const float w = out[s] + g * delayed;
                    buf[pos] = math::FlushTiny(w, 1.0e-18f);
                    out[s] = delayed - g * w;
                }
                const float gFixed = sgn * static_cast<float>(design.diffGTarget);
                if (diffFull)
                {
                    for (int s = gliding; s < frames; ++s)
                    {
                        const int pos = (design.diffAt + s) & dMask;
                        const float delayed = buf[(pos - delayLen) & dMask];
                        const float w = out[s] + gFixed * delayed;
                        buf[pos] = math::FlushTiny(w, 1.0e-18f);
                        out[s] = delayed - gFixed * w;
                    }
                }
                else
                {
                    for (int s = gliding; s < frames; ++s)
                    {
                        const int pos = (design.diffAt + s) & dMask;
                        const float delayed = (baseValid + s >= delayLen) ? buf[(pos - delayLen) & dMask] : 0.0f;
                        const float w = out[s] + gFixed * delayed;
                        buf[pos] = math::FlushTiny(w, 1.0e-18f);
                        out[s] = delayed - gFixed * w;
                    }
                }
            }
        }

        // Stage 2: 32 FDN lines (16 unmodulated in 4-line Float4 groups +
        // 16 modulated with Hermite cubic interpolation / LFO in 4-line Float4
        // groups), dual air/bass decay shelves, and 8 alternating-L/R Fibonacci
        // inner dispersion allpasses.
        float back[C::kLines][C::kMaxChunk];
        const math::Float4 airA1_4 = math::Float4::Splat(design.airA1);
        const math::Float4 loA1_4 = math::Float4::Splat(design.loA1);

        // 16 unmodulated lines in 4-line Float4 groups (k = 0..15).
        for (int kBase = 0; kBase < C::kModulatedStart; kBase += 4)
        {
            const std::size_t kb = static_cast<std::size_t>(kBase);
            const float* const ring0 = ring.data() + design.ringStart[kb + 0];
            const float* const ring1 = ring.data() + design.ringStart[kb + 1];
            const float* const ring2 = ring.data() + design.ringStart[kb + 2];
            const float* const ring3 = ring.data() + design.ringStart[kb + 3];
            const int mask0 = design.ringMask[kb + 0];
            const int mask1 = design.ringMask[kb + 1];
            const int mask2 = design.ringMask[kb + 2];
            const int mask3 = design.ringMask[kb + 3];
            const int delay0 = design.delay[kb + 0];
            const int delay1 = design.delay[kb + 1];
            const int delay2 = design.delay[kb + 2];
            const int delay3 = design.delay[kb + 3];
            const int read0 = design.ringAt - delay0;
            const int read1 = design.ringAt - delay1;
            const int read2 = design.ringAt - delay2;
            const int read3 = design.ringAt - delay3;
            const math::Int4 masks4 = math::Int4::Of(mask0, mask1, mask2, mask3);
            const math::Int4 maxNoWrap4 = masks4 - math::Int4::Splat(3);

            math::Float4 in = math::Float4::Load(airIn.data() + kb);
            math::Float4 state = math::Float4::Load(airState.data() + kb);
            math::Float4 lIn = math::Float4::Load(loIn.data() + kb);
            math::Float4 lState = math::Float4::Load(loState.data() + kb);

            if (gliding > 0)
            {
                math::Double2 b0_01 = math::Double2::Load(design.b0.data() + kb);
                math::Double2 b0_23 = math::Double2::Load(design.b0.data() + kb + 2);
                math::Double2 b1_01 = math::Double2::Load(design.b1.data() + kb);
                math::Double2 b1_23 = math::Double2::Load(design.b1.data() + kb + 2);
                math::Double2 lb0_01 = math::Double2::Load(design.loB0.data() + kb);
                math::Double2 lb0_23 = math::Double2::Load(design.loB0.data() + kb + 2);
                math::Double2 lb1_01 = math::Double2::Load(design.loB1.data() + kb);
                math::Double2 lb1_23 = math::Double2::Load(design.loB1.data() + kb + 2);
                math::Double2 dNow01 = math::Double2::Load(design.glideAt.data() + kb);
                math::Double2 dNow23 = math::Double2::Load(design.glideAt.data() + kb + 2);

                for (int s = 0; s < gliding; ++s)
                {
                    dNow01 += math::Double2::Load(design.glideStep.data() + kb);
                    dNow23 += math::Double2::Load(design.glideStep.data() + kb + 2);
                    b0_01 += math::Double2::Load(design.b0Step.data() + kb);
                    b0_23 += math::Double2::Load(design.b0Step.data() + kb + 2);
                    b1_01 += math::Double2::Load(design.b1Step.data() + kb);
                    b1_23 += math::Double2::Load(design.b1Step.data() + kb + 2);
                    lb0_01 += math::Double2::Load(design.loB0Step.data() + kb);
                    lb0_23 += math::Double2::Load(design.loB0Step.data() + kb + 2);
                    lb1_01 += math::Double2::Load(design.loB1Step.data() + kb);
                    lb1_23 += math::Double2::Load(design.loB1Step.data() + kb + 2);
                    const math::Float4 d4 = math::ToFloat4(dNow01, dNow23);
                    const math::Float4 x = SampleHermiteGroup4(
                        ring0, ring1, ring2, ring3, mask0, mask1, mask2, mask3,
                        masks4, maxNoWrap4, design.ringAt + s, d4, ringFull, baseValid + s);
                    const math::Float4 y = StepDecayFilters4(
                        x,
                        math::ToFloat4(b0_01, b0_23), math::ToFloat4(b1_01, b1_23), airA1_4,
                        math::ToFloat4(lb0_01, lb0_23), math::ToFloat4(lb1_01, lb1_23), loA1_4,
                        in, state, lIn, lState);
                    back[kBase + 0][s] = y[0];
                    back[kBase + 1][s] = y[1];
                    back[kBase + 2][s] = y[2];
                    back[kBase + 3][s] = y[3];
                }
            }

            if (gliding < frames)
            {
                const math::Float4 b0T = math::Float4::Of(
                    static_cast<float>(design.b0Target[kb + 0]), static_cast<float>(design.b0Target[kb + 1]),
                    static_cast<float>(design.b0Target[kb + 2]), static_cast<float>(design.b0Target[kb + 3]));
                const math::Float4 b1T = math::Float4::Of(
                    static_cast<float>(design.b1Target[kb + 0]), static_cast<float>(design.b1Target[kb + 1]),
                    static_cast<float>(design.b1Target[kb + 2]), static_cast<float>(design.b1Target[kb + 3]));
                const math::Float4 lb0T = math::Float4::Of(
                    static_cast<float>(design.loB0Target[kb + 0]), static_cast<float>(design.loB0Target[kb + 1]),
                    static_cast<float>(design.loB0Target[kb + 2]), static_cast<float>(design.loB0Target[kb + 3]));
                const math::Float4 lb1T = math::Float4::Of(
                    static_cast<float>(design.loB1Target[kb + 0]), static_cast<float>(design.loB1Target[kb + 1]),
                    static_cast<float>(design.loB1Target[kb + 2]), static_cast<float>(design.loB1Target[kb + 3]));

                if (ringFull)
                {
                    const int rStart0 = (read0 + gliding) & mask0;
                    const int rStart1 = (read1 + gliding) & mask1;
                    const int rStart2 = (read2 + gliding) & mask2;
                    const int rStart3 = (read3 + gliding) & mask3;
                    const int rem = frames - gliding;
                    const bool noWrap = (rStart0 + rem <= mask0 + 1)
                                     && (rStart1 + rem <= mask1 + 1)
                                     && (rStart2 + rem <= mask2 + 1)
                                     && (rStart3 + rem <= mask3 + 1);
                    if (noWrap)
                    {
                        const float* const src0 = ring0 + rStart0;
                        const float* const src1 = ring1 + rStart1;
                        const float* const src2 = ring2 + rStart2;
                        const float* const src3 = ring3 + rStart3;
                        int s = gliding;
                        int off = 0;
                        for (; s + 4 <= frames; s += 4, off += 4)
                        {
                            math::Float4 x0 = math::Float4::Load(src0 + off);
                            math::Float4 x1 = math::Float4::Load(src1 + off);
                            math::Float4 x2 = math::Float4::Load(src2 + off);
                            math::Float4 x3 = math::Float4::Load(src3 + off);
                            math::Transpose4x4(x0, x1, x2, x3);
                            math::Float4 y0 = StepDecayFilters4(x0, b0T, b1T, airA1_4, lb0T, lb1T, loA1_4, in, state, lIn, lState);
                            math::Float4 y1 = StepDecayFilters4(x1, b0T, b1T, airA1_4, lb0T, lb1T, loA1_4, in, state, lIn, lState);
                            math::Float4 y2 = StepDecayFilters4(x2, b0T, b1T, airA1_4, lb0T, lb1T, loA1_4, in, state, lIn, lState);
                            math::Float4 y3 = StepDecayFilters4(x3, b0T, b1T, airA1_4, lb0T, lb1T, loA1_4, in, state, lIn, lState);
                            math::Transpose4x4(y0, y1, y2, y3);
                            y0.Store(back[kBase + 0] + s);
                            y1.Store(back[kBase + 1] + s);
                            y2.Store(back[kBase + 2] + s);
                            y3.Store(back[kBase + 3] + s);
                        }
                        for (; s < frames; ++s, ++off)
                        {
                            const math::Float4 x = math::Float4::Of(src0[off], src1[off], src2[off], src3[off]);
                            const math::Float4 y = StepDecayFilters4(x, b0T, b1T, airA1_4, lb0T, lb1T, loA1_4, in, state, lIn, lState);
                            back[kBase + 0][s] = y[0];
                            back[kBase + 1][s] = y[1];
                            back[kBase + 2][s] = y[2];
                            back[kBase + 3][s] = y[3];
                        }
                    }
                    else
                    {
                        int s = gliding;
                        for (; s + 4 <= frames; s += 4)
                        {
                            math::Float4 yCol[4];
                            for (int q = 0; q < 4; ++q)
                            {
                                const int sq = s + q;
                                const math::Float4 x = math::Float4::Of(
                                    ring0[(read0 + sq) & mask0],
                                    ring1[(read1 + sq) & mask1],
                                    ring2[(read2 + sq) & mask2],
                                    ring3[(read3 + sq) & mask3]);
                                yCol[q] = StepDecayFilters4(x, b0T, b1T, airA1_4, lb0T, lb1T, loA1_4, in, state, lIn, lState);
                            }
                            math::Transpose4x4(yCol[0], yCol[1], yCol[2], yCol[3]);
                            yCol[0].Store(back[kBase + 0] + s);
                            yCol[1].Store(back[kBase + 1] + s);
                            yCol[2].Store(back[kBase + 2] + s);
                            yCol[3].Store(back[kBase + 3] + s);
                        }
                        for (; s < frames; ++s)
                        {
                            const math::Float4 x = math::Float4::Of(
                                ring0[(read0 + s) & mask0],
                                ring1[(read1 + s) & mask1],
                                ring2[(read2 + s) & mask2],
                                ring3[(read3 + s) & mask3]);
                            const math::Float4 y = StepDecayFilters4(x, b0T, b1T, airA1_4, lb0T, lb1T, loA1_4, in, state, lIn, lState);
                            back[kBase + 0][s] = y[0];
                            back[kBase + 1][s] = y[1];
                            back[kBase + 2][s] = y[2];
                            back[kBase + 3][s] = y[3];
                        }
                    }
                }
                else
                {
                    for (int s = gliding; s < frames; ++s)
                    {
                        const int avail = baseValid + s;
                        const math::Float4 x = math::Float4::Of(
                            (avail >= delay0) ? ring0[(read0 + s) & mask0] : 0.0f,
                            (avail >= delay1) ? ring1[(read1 + s) & mask1] : 0.0f,
                            (avail >= delay2) ? ring2[(read2 + s) & mask2] : 0.0f,
                            (avail >= delay3) ? ring3[(read3 + s) & mask3] : 0.0f);
                        const math::Float4 y = StepDecayFilters4(x, b0T, b1T, airA1_4, lb0T, lb1T, loA1_4, in, state, lIn, lState);
                        back[kBase + 0][s] = y[0];
                        back[kBase + 1][s] = y[1];
                        back[kBase + 2][s] = y[2];
                        back[kBase + 3][s] = y[3];
                    }
                }
            }

            math::FlushTiny(in, 1.0e-18f).Store(airIn.data() + kb);
            math::FlushTiny(state, 1.0e-18f).Store(airState.data() + kb);
            math::FlushTiny(lIn, 1.0e-18f).Store(loIn.data() + kb);
            math::FlushTiny(lState, 1.0e-18f).Store(loState.data() + kb);
        }

        // 16 modulated lines with Hermite cubic interpolation and LFOs in 4-line Float4 groups (k = 16..31).
        const math::Float4 minModDelay4 = math::Float4::Splat(static_cast<float>(C::kMaxChunk + 2));
        for (int kBase = C::kModulatedStart; kBase < C::kLines; kBase += 4)
        {
            const std::size_t kb = static_cast<std::size_t>(kBase);
            const std::size_t mb = static_cast<std::size_t>(kBase - C::kModulatedStart);
            const float* const ring0 = ring.data() + design.ringStart[kb + 0];
            const float* const ring1 = ring.data() + design.ringStart[kb + 1];
            const float* const ring2 = ring.data() + design.ringStart[kb + 2];
            const float* const ring3 = ring.data() + design.ringStart[kb + 3];
            const int mask0 = design.ringMask[kb + 0];
            const int mask1 = design.ringMask[kb + 1];
            const int mask2 = design.ringMask[kb + 2];
            const int mask3 = design.ringMask[kb + 3];
            const math::Int4 masks4 = math::Int4::Of(mask0, mask1, mask2, mask3);
            const math::Int4 maxNoWrap4 = masks4 - math::Int4::Splat(3);

            math::Float4 in = math::Float4::Load(airIn.data() + kb);
            math::Float4 state = math::Float4::Load(airState.data() + kb);
            math::Float4 lIn = math::Float4::Load(loIn.data() + kb);
            math::Float4 lState = math::Float4::Load(loState.data() + kb);

            math::Double2 lRe01 = math::Double2::Load(design.lfoRe.data() + mb);
            math::Double2 lRe23 = math::Double2::Load(design.lfoRe.data() + mb + 2);
            math::Double2 lIm01 = math::Double2::Load(design.lfoIm.data() + mb);
            math::Double2 lIm23 = math::Double2::Load(design.lfoIm.data() + mb + 2);
            const auto stepLfo4 = [&]() noexcept {
                const math::Double2 sRe01 = math::Double2::Load(design.lfoStepRe.data() + mb);
                const math::Double2 sRe23 = math::Double2::Load(design.lfoStepRe.data() + mb + 2);
                const math::Double2 sIm01 = math::Double2::Load(design.lfoStepIm.data() + mb);
                const math::Double2 sIm23 = math::Double2::Load(design.lfoStepIm.data() + mb + 2);
                const math::Double2 nr01 = math::MulAdd(-(lIm01 * sIm01), lRe01, sRe01);
                lIm01 = math::MulAdd(lIm01 * sRe01, lRe01, sIm01);
                lRe01 = nr01;
                const math::Double2 nr23 = math::MulAdd(-(lIm23 * sIm23), lRe23, sRe23);
                lIm23 = math::MulAdd(lIm23 * sRe23, lRe23, sIm23);
                lRe23 = nr23;
            };

            if (gliding > 0)
            {
                math::Double2 b0_01 = math::Double2::Load(design.b0.data() + kb);
                math::Double2 b0_23 = math::Double2::Load(design.b0.data() + kb + 2);
                math::Double2 b1_01 = math::Double2::Load(design.b1.data() + kb);
                math::Double2 b1_23 = math::Double2::Load(design.b1.data() + kb + 2);
                math::Double2 lb0_01 = math::Double2::Load(design.loB0.data() + kb);
                math::Double2 lb0_23 = math::Double2::Load(design.loB0.data() + kb + 2);
                math::Double2 lb1_01 = math::Double2::Load(design.loB1.data() + kb);
                math::Double2 lb1_23 = math::Double2::Load(design.loB1.data() + kb + 2);
                math::Double2 dNow01 = math::Double2::Load(design.glideAt.data() + kb);
                math::Double2 dNow23 = math::Double2::Load(design.glideAt.data() + kb + 2);
                double depth = design.modDepthNow;

                for (int s = 0; s < gliding; ++s)
                {
                    dNow01 += math::Double2::Load(design.glideStep.data() + kb);
                    dNow23 += math::Double2::Load(design.glideStep.data() + kb + 2);
                    depth += design.modDepthStep;
                    b0_01 += math::Double2::Load(design.b0Step.data() + kb);
                    b0_23 += math::Double2::Load(design.b0Step.data() + kb + 2);
                    b1_01 += math::Double2::Load(design.b1Step.data() + kb);
                    b1_23 += math::Double2::Load(design.b1Step.data() + kb + 2);
                    lb0_01 += math::Double2::Load(design.loB0Step.data() + kb);
                    lb0_23 += math::Double2::Load(design.loB0Step.data() + kb + 2);
                    lb1_01 += math::Double2::Load(design.loB1Step.data() + kb);
                    lb1_23 += math::Double2::Load(design.loB1Step.data() + kb + 2);
                    const math::Float4 dClamped = math::Max(
                        minModDelay4,
                        math::ToFloat4(math::MulAdd(dNow01, math::Double2::Splat(depth), lRe01),
                                       math::MulAdd(dNow23, math::Double2::Splat(depth), lRe23)));
                    const math::Float4 x = SampleHermiteGroup4(
                        ring0, ring1, ring2, ring3, mask0, mask1, mask2, mask3,
                        masks4, maxNoWrap4, design.ringAt + s, dClamped, ringFull, baseValid + s);
                    const math::Float4 y = StepDecayFilters4(
                        x,
                        math::ToFloat4(b0_01, b0_23), math::ToFloat4(b1_01, b1_23), airA1_4,
                        math::ToFloat4(lb0_01, lb0_23), math::ToFloat4(lb1_01, lb1_23), loA1_4,
                        in, state, lIn, lState);
                    back[kBase + 0][s] = y[0];
                    back[kBase + 1][s] = y[1];
                    back[kBase + 2][s] = y[2];
                    back[kBase + 3][s] = y[3];
                    stepLfo4();
                }
            }

            if (gliding < frames)
            {
                const math::Float4 b0T = math::Float4::Of(
                    static_cast<float>(design.b0Target[kb + 0]), static_cast<float>(design.b0Target[kb + 1]),
                    static_cast<float>(design.b0Target[kb + 2]), static_cast<float>(design.b0Target[kb + 3]));
                const math::Float4 b1T = math::Float4::Of(
                    static_cast<float>(design.b1Target[kb + 0]), static_cast<float>(design.b1Target[kb + 1]),
                    static_cast<float>(design.b1Target[kb + 2]), static_cast<float>(design.b1Target[kb + 3]));
                const math::Float4 lb0T = math::Float4::Of(
                    static_cast<float>(design.loB0Target[kb + 0]), static_cast<float>(design.loB0Target[kb + 1]),
                    static_cast<float>(design.loB0Target[kb + 2]), static_cast<float>(design.loB0Target[kb + 3]));
                const math::Float4 lb1T = math::Float4::Of(
                    static_cast<float>(design.loB1Target[kb + 0]), static_cast<float>(design.loB1Target[kb + 1]),
                    static_cast<float>(design.loB1Target[kb + 2]), static_cast<float>(design.loB1Target[kb + 3]));
                const math::Float4 baseDelay4 = math::Float4::Of(
                    static_cast<float>(design.delay[kb + 0]), static_cast<float>(design.delay[kb + 1]),
                    static_cast<float>(design.delay[kb + 2]), static_cast<float>(design.delay[kb + 3]));
                const math::Float4 modT4 = math::Float4::Splat(static_cast<float>(design.modDepthTarget));

                int s = gliding;
                for (; s + 4 <= frames; s += 4)
                {
                    math::Float4 yCol[4];
                    for (int q = 0; q < 4; ++q)
                    {
                        const int sq = s + q;
                        const math::Float4 dClamped = math::Max(
                            minModDelay4,
                            math::MulAdd(baseDelay4, modT4, math::ToFloat4(lRe01, lRe23)));
                        const math::Float4 x = SampleHermiteGroup4(
                            ring0, ring1, ring2, ring3, mask0, mask1, mask2, mask3,
                            masks4, maxNoWrap4, design.ringAt + sq, dClamped, ringFull, baseValid + sq);
                        yCol[q] = StepDecayFilters4(x, b0T, b1T, airA1_4, lb0T, lb1T, loA1_4, in, state, lIn, lState);
                        stepLfo4();
                    }
                    math::Transpose4x4(yCol[0], yCol[1], yCol[2], yCol[3]);
                    yCol[0].Store(back[kBase + 0] + s);
                    yCol[1].Store(back[kBase + 1] + s);
                    yCol[2].Store(back[kBase + 2] + s);
                    yCol[3].Store(back[kBase + 3] + s);
                }
                for (; s < frames; ++s)
                {
                    const math::Float4 dClamped = math::Max(
                        minModDelay4,
                        math::MulAdd(baseDelay4, modT4, math::ToFloat4(lRe01, lRe23)));
                    const math::Float4 x = SampleHermiteGroup4(
                        ring0, ring1, ring2, ring3, mask0, mask1, mask2, mask3,
                        masks4, maxNoWrap4, design.ringAt + s, dClamped, ringFull, baseValid + s);
                    const math::Float4 y = StepDecayFilters4(x, b0T, b1T, airA1_4, lb0T, lb1T, loA1_4, in, state, lIn, lState);
                    back[kBase + 0][s] = y[0];
                    back[kBase + 1][s] = y[1];
                    back[kBase + 2][s] = y[2];
                    back[kBase + 3][s] = y[3];
                    stepLfo4();
                }
            }

            math::FlushTiny(in, 1.0e-18f).Store(airIn.data() + kb);
            math::FlushTiny(state, 1.0e-18f).Store(airState.data() + kb);
            math::FlushTiny(lIn, 1.0e-18f).Store(loIn.data() + kb);
            math::FlushTiny(lState, 1.0e-18f).Store(loState.data() + kb);
        }

        // 8 alternating-L/R Fibonacci inner dispersion allpasses.
        for (int idx = 0; idx < C::kInnerDiffuserLines; ++idx)
        {
            const std::size_t is = static_cast<std::size_t>(idx);
            const int k = (idx << 2) + (idx & 1);
            float* buf = innerDiffBuf[is].data();
            const int dLen = design.innerDiffDelay[is];
            const int iMask = design.innerDiffMask;
            const float sgn = ((idx >> 1) & 1) ? -1.0f : 1.0f;
            double gNow = design.innerGNow;
            float* bk = back[k];
            for (int s = 0; s < gliding; ++s)
            {
                gNow += design.innerGStep;
                const float g = sgn * static_cast<float>(gNow);
                const int pos = (design.innerDiffAt + s) & iMask;
                const float delayed = (innerFull || baseValid + s >= dLen) ? buf[(pos - dLen) & iMask] : 0.0f;
                const float w = bk[s] + g * delayed;
                buf[pos] = math::FlushTiny(w, 1.0e-18f);
                bk[s] = delayed - g * w;
            }
            const float gFixed = sgn * static_cast<float>(design.innerGTarget);
            const math::Float4 gFixed4 = math::Float4::Splat(gFixed);
            if (innerFull)
            {
                int s = gliding;
                if (dLen >= 4 && dLen <= iMask - 4)
                {
                    for (; s + 4 <= frames; s += 4)
                    {
                        const int pos = (design.innerDiffAt + s) & iMask;
                        const int readPos = (pos - dLen) & iMask;
                        if (pos <= iMask - 3 && readPos <= iMask - 3)
                        {
                            const math::Float4 delayed = math::Float4::Load(buf + readPos);
                            const math::Float4 bkv = math::Float4::Load(bk + s);
                            const math::Float4 w = math::MulAdd(bkv, gFixed4, delayed);
                            math::FlushTiny(w, 1.0e-18f).Store(buf + pos);
                            math::MulSub(delayed, gFixed4, w).Store(bk + s);
                        }
                        else
                        {
                            for (int q = 0; q < 4; ++q)
                            {
                                const int pq = (design.innerDiffAt + s + q) & iMask;
                                const float delayed = buf[(pq - dLen) & iMask];
                                const float w = bk[s + q] + gFixed * delayed;
                                buf[pq] = math::FlushTiny(w, 1.0e-18f);
                                bk[s + q] = delayed - gFixed * w;
                            }
                        }
                    }
                }
                for (; s < frames; ++s)
                {
                    const int pos = (design.innerDiffAt + s) & iMask;
                    const float delayed = buf[(pos - dLen) & iMask];
                    const float w = bk[s] + gFixed * delayed;
                    buf[pos] = math::FlushTiny(w, 1.0e-18f);
                    bk[s] = delayed - gFixed * w;
                }
            }
            else
            {
                for (int s = gliding; s < frames; ++s)
                {
                    const int pos = (design.innerDiffAt + s) & iMask;
                    const float delayed = (baseValid + s >= dLen) ? buf[(pos - dLen) & iMask] : 0.0f;
                    const float w = bk[s] + gFixed * delayed;
                    buf[pos] = math::FlushTiny(w, 1.0e-18f);
                    bk[s] = delayed - gFixed * w;
                }
            }
        }

        // Stage 3: Symmetrical Thue-Morse pair alternation across L/R preserves
        // exact Walsh orthogonality while eliminating L/R mean-delay skew.
        for (int t = 0; t < tapCount; ++t)
        {
            const TankTap& tap = taps[t];
            for (int c = 0; c < 2; ++c)
            {
                float* sum = c == 0 ? tap.outLeft : tap.outRight;
                if (!sum)
                    continue;
                for (int s = 0; s < frames; ++s)
                    sum[s] = 0.0f;
                for (int p = 0; p < C::kLines / 2; ++p)
                {
                    const int k = 2 * p + ((p & 1) ^ c);
                    const float sign = C::WalshSign(tap.walshRow, k);
                    const float* bk = back[k];
                    for (int s = 0; s < frames; ++s)
                        sum[s] += sign * bk[s];
                }
            }
        }

        // Stage 4: Hadamard-32 butterflies across adjacent frames.
        for (int span = 1; span < C::kLines; span *= 2)
        {
            for (int i = 0; i < C::kLines; i += 2 * span)
            {
                for (int k = i; k < i + span; ++k)
                {
                    float* bk = back[k];
                    float* bs = back[k + span];
                    int s = 0;
                    for (; s + 4 <= frames; s += 4)
                    {
                        const math::Float4 a = math::Float4::Load(bk + s);
                        const math::Float4 b = math::Float4::Load(bs + s);
                        (a + b).Store(bk + s);
                        (a - b).Store(bs + s);
                    }
                    for (; s < frames; ++s)
                    {
                        const float a = bk[s];
                        const float b = bs[s];
                        bk[s] = a + b;
                        bs[s] = a - b;
                    }
                }
            }
        }

        // Stage 5: Feedback injection + ring writes in Float4 across 4 frames at a time.
        float feedScalePerSample[C::kMaxChunk];
        double fs = design.feedScaleNow;
        for (int s = 0; s < gliding; ++s)
        {
            fs += design.feedScaleStep;
            feedScalePerSample[s] = static_cast<float>(fs);
        }
        const float fsT = static_cast<float>(design.feedScaleTarget);
        for (int s = gliding; s < frames; ++s)
            feedScalePerSample[s] = fsT;

        const math::Float4 roomMix4 = math::Float4::Splat(C::kRoomMix);
        if (!auxSpreadFeed)
        {
            float scaledFeed[2][C::kMaxChunk];
            const math::Float4 roomFeed4 = math::Float4::Splat(C::kRoomFeed);
            for (int c = 0; c < 2; ++c)
            {
                int s = 0;
                for (; s + 4 <= frames; s += 4)
                {
                    const math::Float4 fd4 = math::Float4::Load(diffFeed[c] + s);
                    const math::Float4 fs4 = math::Float4::Load(feedScalePerSample + s);
                    ((fd4 * roomFeed4) * fs4).Store(scaledFeed[c] + s);
                }
                for (; s < frames; ++s)
                    scaledFeed[c][s] = (diffFeed[c][s] * C::kRoomFeed) * feedScalePerSample[s];
            }

            for (int k = 0; k < C::kLines; ++k)
            {
                const std::size_t ks = static_cast<std::size_t>(k);
                float* lineRing = ring.data() + design.ringStart[ks];
                const int mask = design.ringMask[ks];
                const float* sf = scaledFeed[(k ^ (k >> 1) ^ (k >> 3)) & 1];
                const bool negFeed = (k & 2) != 0;
                const float* bk = back[k];
                const int writeAt = design.ringAt & mask;
                const int first = math::Min(frames, mask + 1 - writeAt);
                const auto writeSliceNoAux = [&](int dstOff, int srcOff, int count) noexcept {
                    int s = 0;
                    if (negFeed)
                    {
                        for (; s + 4 <= count; s += 4)
                        {
                            const int i = srcOff + s;
                            const math::Float4 bk4 = math::Float4::Load(bk + i);
                            const math::Float4 sf4 = math::Float4::Load(sf + i);
                            const math::Float4 v = math::MulAdd(-sf4, roomMix4, bk4);
                            math::FlushTiny(v, 1.0e-18f).Store(lineRing + dstOff + s);
                        }
                        for (; s < count; ++s)
                        {
                            const int i = srcOff + s;
                            const float v = C::kRoomMix * bk[i] - sf[i];
                            lineRing[dstOff + s] = math::FlushTiny(v, 1.0e-18f);
                        }
                    }
                    else
                    {
                        for (; s + 4 <= count; s += 4)
                        {
                            const int i = srcOff + s;
                            const math::Float4 bk4 = math::Float4::Load(bk + i);
                            const math::Float4 sf4 = math::Float4::Load(sf + i);
                            const math::Float4 v = math::MulAdd(sf4, roomMix4, bk4);
                            math::FlushTiny(v, 1.0e-18f).Store(lineRing + dstOff + s);
                        }
                        for (; s < count; ++s)
                        {
                            const int i = srcOff + s;
                            const float v = C::kRoomMix * bk[i] + sf[i];
                            lineRing[dstOff + s] = math::FlushTiny(v, 1.0e-18f);
                        }
                    }
                };
                writeSliceNoAux(writeAt, 0, first);
                if (first < frames)
                    writeSliceNoAux(0, first, frames - first);
            }
        }
        else
        {
            for (int k = 0; k < C::kLines; ++k)
            {
                const std::size_t ks = static_cast<std::size_t>(k);
                float* lineRing = ring.data() + design.ringStart[ks];
                const int mask = design.ringMask[ks];
                const float* feed = diffFeed[(k ^ (k >> 1) ^ (k >> 3)) & 1];
                const float kf = (k & 2) ? -C::kRoomFeed : C::kRoomFeed;
                const float sf = ((k ^ (k >> 1)) & 2) ? -C::kRoomFeed : C::kRoomFeed;
                const math::Float4 kf4 = math::Float4::Splat(kf);
                const math::Float4 sf4 = math::Float4::Splat(sf);
                const float* bk = back[k];
                const int writeAt = design.ringAt & mask;
                const int first = math::Min(frames, mask + 1 - writeAt);
                const auto writeSlice = [&](int dstOff, int srcOff, int count) noexcept {
                    int s = 0;
                    for (; s + 4 <= count; s += 4)
                    {
                        const int i = srcOff + s;
                        const math::Float4 bk4 = math::Float4::Load(bk + i);
                        const math::Float4 fd4 = math::Float4::Load(feed + i);
                        const math::Float4 ax4 = math::Float4::Load(auxSpreadFeed + i);
                        const math::Float4 fs4 = math::Float4::Load(feedScalePerSample + i);
                        const math::Float4 term = math::MulAdd(ax4 * sf4, fd4, kf4) * fs4;
                        const math::Float4 v = math::MulAdd(term, roomMix4, bk4);
                        math::FlushTiny(v, 1.0e-18f).Store(lineRing + dstOff + s);
                    }
                    for (; s < count; ++s)
                    {
                        const int i = srcOff + s;
                        const float v = C::kRoomMix * bk[i]
                            + (feed[i] * kf + auxSpreadFeed[i] * sf) * feedScalePerSample[i];
                        lineRing[dstOff + s] = math::FlushTiny(v, 1.0e-18f);
                    }
                };
                writeSlice(writeAt, 0, first);
                if (first < frames)
                    writeSlice(0, first, frames - first);
            }
        }
        validFrames = math::Min(baseValid + frames, C::kLongestRing48k * MaximumRateMultiple + 8);
    }

#if defined(__clang__) || defined(__GNUC__)
#define PROTOCODUSDSP_CH_FORCE_INLINE __attribute__((always_inline)) inline
#else
#define PROTOCODUSDSP_CH_FORCE_INLINE inline
#endif

    static PROTOCODUSDSP_CH_FORCE_INLINE math::Float4 HermiteCubic4(
        math::Float4 xm1, math::Float4 x0, math::Float4 x1, math::Float4 x2, math::Float4 part) noexcept
    {
        const math::Float4 half = math::Float4::Splat(0.5f);
        const math::Float4 two = math::Float4::Splat(2.0f);
        const math::Float4 c1p5 = math::Float4::Splat(1.5f);
        const math::Float4 c2p5 = math::Float4::Splat(2.5f);
        const math::Float4 c1 = half * (x1 - xm1);
        const math::Float4 c2 = math::MulSub(math::MulAdd(math::MulSub(xm1, c2p5, x0), two, x1), half, x2);
        const math::Float4 c3 = math::MulAdd(c1p5 * (x0 - x1), half, x2 - xm1);
        const math::Float4 h1 = math::MulAdd(c2, c3, part);
        const math::Float4 h2 = math::MulAdd(c1, h1, part);
        return math::MulAdd(x0, h2, part);
    }

    static inline void LoadHermiteSlow4(
        const float* ring0, const float* ring1, const float* ring2, const float* ring3,
        int mask0, int mask1, int mask2, int mask3,
        math::Int4 idx2, math::Int4 whole, bool ringFull, int avail,
        math::Float4& r0, math::Float4& r1, math::Float4& r2, math::Float4& r3) noexcept
    {
        if (ringFull)
        {
            const auto loadWrap = [](const float* r, int i2, int m) noexcept {
                return math::Float4::Of(r[i2], r[(i2 + 1) & m], r[(i2 + 2) & m], r[(i2 + 3) & m]);
            };
            r0 = loadWrap(ring0, idx2[0], mask0);
            r1 = loadWrap(ring1, idx2[1], mask1);
            r2 = loadWrap(ring2, idx2[2], mask2);
            r3 = loadWrap(ring3, idx2[3], mask3);
        }
        else
        {
            const auto loadCold = [avail](const float* r, int i2, int m, int w) noexcept {
                const float v2 = (avail >= w + 2) ? r[i2] : 0.0f;
                const float v1 = (avail >= w + 1) ? r[(i2 + 1) & m] : 0.0f;
                const float v0 = (avail >= w) ? r[(i2 + 2) & m] : 0.0f;
                const float vm1 = (avail >= w - 1) ? r[(i2 + 3) & m] : 0.0f;
                return math::Float4::Of(v2, v1, v0, vm1);
            };
            r0 = loadCold(ring0, idx2[0], mask0, whole[0]);
            r1 = loadCold(ring1, idx2[1], mask1, whole[1]);
            r2 = loadCold(ring2, idx2[2], mask2, whole[2]);
            r3 = loadCold(ring3, idx2[3], mask3, whole[3]);
        }
    }

    static PROTOCODUSDSP_CH_FORCE_INLINE math::Float4 SampleHermiteGroup4(
        const float* ring0, const float* ring1, const float* ring2, const float* ring3,
        int mask0, int mask1, int mask2, int mask3,
        math::Int4 masks4, math::Int4 maxNoWrap4,
        int ringAtS, math::Float4 d, bool ringFull, int avail) noexcept
    {
        const math::Int4 whole = math::ToInt4(d);
        const math::Float4 part = d - math::ToFloat4(whole);
        const math::Int4 index = math::Int4::Splat(ringAtS) - whole;
        const math::Int4 idx2 = (index - math::Int4::Splat(2)) & masks4;
        const math::Int4 noWrap = idx2 <= maxNoWrap4;
        const math::Int4 fastOk = ringFull
            ? noWrap
            : (noWrap & (math::Int4::Splat(avail) >= (whole + math::Int4::Splat(2))));
        std::uint64_t okLanes[2] {};
        math::MemCopy(okLanes, &fastOk, sizeof okLanes);
        math::Float4 r0, r1, r2, r3;
        if ((okLanes[0] & okLanes[1]) == 0xffffffffffffffffull)
        {
            r0 = math::Float4::Load(ring0 + idx2[0]);
            r1 = math::Float4::Load(ring1 + idx2[1]);
            r2 = math::Float4::Load(ring2 + idx2[2]);
            r3 = math::Float4::Load(ring3 + idx2[3]);
        }
        else
        {
            LoadHermiteSlow4(ring0, ring1, ring2, ring3, mask0, mask1, mask2, mask3,
                             idx2, whole, ringFull, avail, r0, r1, r2, r3);
        }
        math::Transpose4x4(r0, r1, r2, r3);
        return HermiteCubic4(r3, r2, r1, r0, part);
    }

    static PROTOCODUSDSP_CH_FORCE_INLINE math::Float4 StepDecayFilters4(
        math::Float4 x,
        math::Float4 b0, math::Float4 b1, math::Float4 airA1,
        math::Float4 lb0, math::Float4 lb1, math::Float4 loA1,
        math::Float4& in, math::Float4& state,
        math::Float4& lIn, math::Float4& lState) noexcept
    {
        state = math::MulSub(math::MulAdd(b1 * in, b0, x), airA1, state);
        in = x;
        lState = math::MulSub(math::MulAdd(lb1 * lIn, lb0, state), loA1, lState);
        lIn = state;
        return lState;
    }

#undef PROTOCODUSDSP_CH_FORCE_INLINE

    // Scalar state kept compact; large delay buffers placed last.
    int validFrames = 0;
    std::array<float, C::kLines> airIn {}, airState {}, loIn {}, loState {};
    std::array<float, 2> subIn {}, subState {};
    std::array<std::array<float, C::kPreCapacity48k * MaximumRateMultiple>, 2> preBuf {};
    std::array<std::array<std::array<float, C::kDiffCapacity48k * MaximumRateMultiple>, C::kDiffuserStages>, 2> diffBuf {};
    std::array<std::array<float, C::kInnerDiffCapacity48k * MaximumRateMultiple>, C::kInnerDiffuserLines> innerDiffBuf {};
    std::array<float, C::kTotalRingSamples48k * MaximumRateMultiple> ring {};
};

// Complete stereo Golden-Ratio concert hall processor combining the 13-tap
// early-reflection geometry with the 32-line Fibonacci FDN late tank.
// The delay storage lives in the instance; construct it off the audio stack.
template <int MaximumRateMultiple>
class ConcertHallNetwork
{
    static_assert(MaximumRateMultiple == 1 || MaximumRateMultiple == 4);

public:
    using C = ConcertHallConstants;
    using G = ConcertHallGeometry;

    static constexpr int kDefaultWalshRow = 2;

    struct Parameters
    {
        float size = 0.5f;
        float earlyLevel = 1.0f;
        float lateLevel = 1.0f;
        float mix = 1.0f;
        bool earlyEnabled = true;
    };

    void Prepare(double sampleRate) noexcept
    {
        design.Prepare(sampleRate, MaximumRateMultiple);
        design.SetSize(parameters.size, false);
        Reset();
        UpdateEarlyGeometry(parameters.size, false);
    }

    // Strictly O(1) audio-thread-safe reset via horizon tracking.
    void Reset() noexcept
    {
        tank.Reset();
        earlyShelfIn.fill(0.0f);
        earlyShelfState.fill(0.0f);
        earlyValidFrames = 0;
        design.ResetPhase();
        design.preAt = 0;
        design.diffAt = 0;
        design.innerDiffAt = 0;
        design.ringAt = 0;
        design.earlyAt = 0;
        design.earlyDiffAt = 0;
        Settle();
    }

    // Setup-time full zeroing of all delay buffers and filter states.
    void Clear() noexcept
    {
        tank.Clear();
        for (auto& ch : earlyHistory)
            ch.fill(0.0f);
        for (auto& ch : earlyDiffBuf)
            ch.fill(0.0f);
        Reset();
    }

    void SetSize(float size, bool glide = true) noexcept
    {
        const float clamped = math::Clamp(math::IsFinite(size) ? size : 0.5f, 0.0f, 1.0f);
        if (clamped == parameters.size && clamped == design.sized)
            return;
        parameters.size = clamped;
        design.SetSize(clamped, glide);
        UpdateEarlyGeometry(clamped, glide && design.gliding > 0);
        if (design.gliding == 0)
            SettleEarly();
    }

    void SetParameters(const Parameters& params, bool glide = true) noexcept
    {
        parameters.earlyLevel = math::IsFinite(params.earlyLevel) ? math::Max(0.0f, params.earlyLevel) : 1.0f;
        parameters.lateLevel = math::IsFinite(params.lateLevel) ? math::Max(0.0f, params.lateLevel) : 1.0f;
        parameters.mix = math::Clamp(math::IsFinite(params.mix) ? params.mix : 1.0f, 0.0f, 1.0f);
        parameters.earlyEnabled = params.earlyEnabled;
        SetSize(params.size, glide);
    }

    void Settle() noexcept
    {
        design.Settle();
        SettleEarly();
    }

    void FlushTiny(float threshold = 1.0e-18f) noexcept
    {
        tank.FlushTiny(threshold);
        for (int c = 0; c < 2; ++c)
        {
            const std::size_t cs = static_cast<std::size_t>(c);
            if (math::Abs(earlyShelfIn[cs]) < threshold)
                earlyShelfIn[cs] = 0.0f;
            if (math::Abs(earlyShelfState[cs]) < threshold)
                earlyShelfState[cs] = 0.0f;
        }
    }

    void ProcessBlock(const float* inLeft, const float* inRight,
                      float* outLeft, float* outRight, int frames) noexcept
    {
        if (frames <= 0 || !outLeft || !outRight)
            return;

        int offset = 0;
        while (offset < frames)
        {
            const int n = math::Min(C::kMaxChunk, frames - offset);
            float dryL[C::kMaxChunk] {};
            float dryR[C::kMaxChunk] {};
            for (int s = 0; s < n; ++s)
            {
                const float l = inLeft ? inLeft[offset + s] : 0.0f;
                const float r = inRight ? inRight[offset + s] : l;
                dryL[s] = math::IsFinite(l) ? l : 0.0f;
                dryR[s] = math::IsFinite(r) ? r : 0.0f;
            }

            float lateRawL[C::kMaxChunk] {};
            float lateRawR[C::kMaxChunk] {};
            const typename ConcertHallTankState<MaximumRateMultiple>::TankTap tap {
                kDefaultWalshRow, lateRawL, lateRawR
            };
            tank.ProcessChunk(design, dryL, dryR, nullptr, &tap, 1, n);

            float earlyOutL[C::kMaxChunk] {};
            float earlyOutR[C::kMaxChunk] {};
            ProcessEarlyChunk(dryL, dryR, earlyOutL, earlyOutR, n);

            const int glidingNow = design.gliding;
            if (glidingNow > 0)
            {
                const int glideSteps = math::Min(n, glidingNow);
                AdvanceEarlyGlides(glideSteps);
                design.AdvanceBlock(n);
                if (design.gliding == 0)
                    SettleEarly();
            }
            else
            {
                design.AdvanceBlock(n);
            }

            const float dryGain = 1.0f - parameters.mix;
            const float wetMix = parameters.mix;
            const float earlyG = parameters.earlyLevel;
            const float lateG = parameters.lateLevel * C::kRoomLevel;
            for (int s = 0; s < n; ++s)
            {
                const float wetL = earlyG * earlyOutL[s] + lateG * lateRawL[s];
                const float wetR = earlyG * earlyOutR[s] + lateG * lateRawR[s];
                outLeft[offset + s] = dryGain * dryL[s] + wetMix * wetL;
                outRight[offset + s] = dryGain * dryR[s] + wetMix * wetR;
            }
            offset += n;
        }
    }

    void ProcessBlock(const float* inMono, float* outLeft, float* outRight, int frames) noexcept
    {
        ProcessBlock(inMono, inMono, outLeft, outRight, frames);
    }

    double SampleRate() const noexcept { return design.sampleRate; }
    double ReverberationTimeSeconds() const noexcept { return C::ReverberationTimeSeconds(parameters.size); }
    bool IsGliding() const noexcept { return design.gliding > 0; }
    const ConcertHallDesign& Design() const noexcept { return design; }
    const ConcertHallTankState<MaximumRateMultiple>& Tank() const noexcept { return tank; }

private:
    void SettleEarly() noexcept
    {
        earlyDelay = earlyTarget;
        earlyGain = earlyGainTarget;
        for (int c = 0; c < 2; ++c)
        {
            earlyStep[static_cast<std::size_t>(c)].fill(0.0);
            earlyGainStep[static_cast<std::size_t>(c)].fill(0.0);
        }
    }

    void AdvanceEarlyGlides(int glideSteps) noexcept
    {
        for (int s = 0; s < glideSteps; ++s)
        {
            for (int c = 0; c < 2; ++c)
            {
                const std::size_t cs = static_cast<std::size_t>(c);
                for (int w = 0; w < C::kEarlyReflections; ++w)
                {
                    const std::size_t ws = static_cast<std::size_t>(w);
                    earlyDelay[cs][ws] += earlyStep[cs][ws];
                    earlyGain[cs][ws] += earlyGainStep[cs][ws];
                }
            }
        }
    }

    void UpdateEarlyGeometry(float size, bool glide) noexcept
    {
        const typename G::HallBox box = G::MakeDefaultHallBox(size);
        const typename G::Vec3 source { 0.0, 0.0, 0.0 };
        // Symmetric wide-cardioid ORTF concert-hall listener pair facing the stage.
        const typename G::Vec3 micPos[2] {
            { 1.5, 0.35, 0.25 },
            { 1.5, -0.35, 0.25 }
        };
        const typename G::Vec3 micAxis[2] {
            G::Unit({ -0.866, -0.50, -0.15 }),
            G::Unit({ -0.866, 0.50, -0.15 })
        };
        const int maxDelay = design.earlyMask - 2;
        const double invN = (glide && design.gliding > 0)
            ? 1.0 / static_cast<double>(design.gliding)
            : 0.0;

        for (int c = 0; c < 2; ++c)
        {
            const std::size_t cs = static_cast<std::size_t>(c);
            const typename G::EarlyTapSet taps = G::ComputeReflections(
                box, source, micPos[c], micAxis[c], 0.35, size, design.sampleRate, maxDelay);
            for (int w = 0; w < C::kEarlyReflections; ++w)
            {
                const std::size_t ws = static_cast<std::size_t>(w);
                earlyTarget[cs][ws] = taps.delaySamples[ws];
                earlyGainTarget[cs][ws] = taps.gain[ws];
                if (invN == 0.0)
                {
                    earlyDelay[cs][ws] = taps.delaySamples[ws];
                    earlyGain[cs][ws] = taps.gain[ws];
                    earlyStep[cs][ws] = 0.0;
                    earlyGainStep[cs][ws] = 0.0;
                }
                else
                {
                    earlyStep[cs][ws] = (taps.delaySamples[ws] - earlyDelay[cs][ws]) * invN;
                    earlyGainStep[cs][ws] = (taps.gain[ws] - earlyGain[cs][ws]) * invN;
                }
            }
        }
    }

    void ProcessEarlyChunk(const float* inL, const float* inR,
                           float* outL, float* outR, int frames) noexcept
    {
        const int eMask = design.earlyMask;
        const int edMask = design.earlyDiffMask;
        const int baseValid = earlyValidFrames;
        const bool earlyFull = baseValid > eMask;
        const bool earlyDiffFull = baseValid > edMask;
        float* eh0 = earlyHistory[0].data();
        float* eh1 = earlyHistory[1].data();

        if (!parameters.earlyEnabled)
        {
            for (int s = 0; s < frames; ++s)
            {
                const int ea = (design.earlyAt + s) & eMask;
                const int eda = (design.earlyDiffAt + s) & edMask;
                eh0[ea] = inL[s];
                eh1[ea] = inR[s];
                earlyDiffBuf[0][static_cast<std::size_t>(eda)] = 0.0f;
                earlyDiffBuf[1][static_cast<std::size_t>(eda)] = 0.0f;
                outL[s] = 0.0f;
                outR[s] = 0.0f;
            }
            earlyShelfIn.fill(0.0f);
            earlyShelfState.fill(0.0f);
            earlyValidFrames = math::Min(baseValid + frames, C::kEarlyCapacity48k * MaximumRateMultiple + 8);
            return;
        }

        const int gliding = math::Min(frames, design.gliding);
        const float eb0 = design.earlyB0;
        const float eb1 = design.earlyB1;
        const float ea1 = design.earlyA1;
        const int edDelay0 = design.earlyDiffDelay[0];
        const int edDelay1 = design.earlyDiffDelay[1];
        float shIn0 = earlyShelfIn[0], shSt0 = earlyShelfState[0];
        float shIn1 = earlyShelfIn[1], shSt1 = earlyShelfState[1];
        float* edBuf0 = earlyDiffBuf[0].data();
        float* edBuf1 = earlyDiffBuf[1].data();

        if (gliding > 0)
        {
            double curDelay[2][C::kEarlyReflections] {};
            double curGain[2][C::kEarlyReflections] {};
            for (int c = 0; c < 2; ++c)
            {
                const std::size_t cs = static_cast<std::size_t>(c);
                for (int w = 0; w < C::kEarlyReflections; ++w)
                {
                    const std::size_t ws = static_cast<std::size_t>(w);
                    curDelay[c][w] = earlyDelay[cs][ws];
                    curGain[c][w] = earlyGain[cs][ws];
                }
            }
            double edGNow = design.earlyDiffGNow;
            double eCrossNow = design.earlyCrossNow;

            for (int s = 0; s < gliding; ++s)
            {
                const int ea = design.earlyAt + s;
                const int eda = (design.earlyDiffAt + s) & edMask;
                const int avail = baseValid + s;
                eh0[ea & eMask] = inL[s];
                eh1[ea & eMask] = inR[s];

                edGNow += design.earlyDiffGStep;
                eCrossNow += design.earlyCrossStep;
                const float edGN = static_cast<float>(edGNow);
                const float eCross = static_cast<float>(eCrossNow);

                for (int c = 0; c < 2; ++c)
                {
                    const std::size_t cs = static_cast<std::size_t>(c);
                    float* selfEh = c == 0 ? eh0 : eh1;
                    float* otherEh = c == 0 ? eh1 : eh0;
                    float sum = 0.0f;
                    for (int w = 0; w < C::kEarlyReflections; ++w)
                    {
                        const std::size_t ws = static_cast<std::size_t>(w);
                        curDelay[c][w] += earlyStep[cs][ws];
                        curGain[c][w] += earlyGainStep[cs][ws];
                        const float wg = static_cast<float>(curGain[c][w]);
                        if (wg == 0.0f)
                            continue;
                        const float at = static_cast<float>(curDelay[c][w]);
                        const int wh = static_cast<int>(at);
                        const float pt = at - static_cast<float>(wh);
                        const float a = (earlyFull || avail >= wh) ? selfEh[(ea - wh) & eMask] : 0.0f;
                        const float b = (earlyFull || avail >= wh + 1) ? selfEh[(ea - wh - 1) & eMask] : 0.0f;
                        float tap = a + (b - a) * pt;
                        if (w == 2 || w == 3 || (w >= 6 && w <= 11))
                        {
                            const float cross = w >= 6 ? static_cast<float>(C::kInvPhi2) : eCross;
                            if (cross != 0.0f)
                            {
                                const float oa = (earlyFull || avail >= wh) ? otherEh[(ea - wh) & eMask] : 0.0f;
                                const float ob = (earlyFull || avail >= wh + 1) ? otherEh[(ea - wh - 1) & eMask] : 0.0f;
                                tap = (1.0f - cross) * tap + cross * (oa + (ob - oa) * pt);
                            }
                        }
                        sum += wg * tap;
                    }
                    if (c == 0)
                    {
                        float y = eb0 * sum + eb1 * shIn0 - ea1 * shSt0;
                        shIn0 = sum;
                        shSt0 = y;
                        const float delayed = (earlyDiffFull || avail >= edDelay0) ? edBuf0[(eda - edDelay0) & edMask] : 0.0f;
                        const float wAp = y + edGN * delayed;
                        edBuf0[eda] = math::FlushTiny(wAp, 1.0e-18f);
                        outL[s] = delayed - edGN * wAp;
                    }
                    else
                    {
                        float y = eb0 * sum + eb1 * shIn1 - ea1 * shSt1;
                        shIn1 = sum;
                        shSt1 = y;
                        const float delayed = (earlyDiffFull || avail >= edDelay1) ? edBuf1[(eda - edDelay1) & edMask] : 0.0f;
                        const float wAp = y - edGN * delayed;
                        edBuf1[eda] = math::FlushTiny(wAp, 1.0e-18f);
                        outR[s] = delayed + edGN * wAp;
                    }
                }
            }
        }

        if (gliding < frames)
        {
            int wWhole[2][C::kEarlyReflections] {};
            float wPart[2][C::kEarlyReflections] {};
            float wGain[2][C::kEarlyReflections] {};
            for (int c = 0; c < 2; ++c)
            {
                const std::size_t cs = static_cast<std::size_t>(c);
                for (int w = 0; w < C::kEarlyReflections; ++w)
                {
                    const std::size_t ws = static_cast<std::size_t>(w);
                    const float at = static_cast<float>(earlyTarget[cs][ws]);
                    wWhole[c][w] = static_cast<int>(at);
                    wPart[c][w] = at - static_cast<float>(wWhole[c][w]);
                    wGain[c][w] = static_cast<float>(earlyGainTarget[cs][ws]);
                }
            }
            const float edG = static_cast<float>(design.earlyDiffGTarget);
            const float eCross = static_cast<float>(design.earlyCrossTarget);

            for (int s = gliding; s < frames; ++s)
            {
                const int ea = design.earlyAt + s;
                const int eda = (design.earlyDiffAt + s) & edMask;
                const int avail = baseValid + s;
                eh0[ea & eMask] = inL[s];
                eh1[ea & eMask] = inR[s];

                {
                    float sum = 0.0f;
                    for (int w = 0; w < C::kEarlyReflections; ++w)
                    {
                        const float wg = wGain[0][w];
                        if (wg == 0.0f)
                            continue;
                        const int wh = wWhole[0][w];
                        const float pt = wPart[0][w];
                        const float a = (earlyFull || avail >= wh) ? eh0[(ea - wh) & eMask] : 0.0f;
                        const float b = (earlyFull || avail >= wh + 1) ? eh0[(ea - wh - 1) & eMask] : 0.0f;
                        float tap = a + (b - a) * pt;
                        if (w == 2 || w == 3 || (w >= 6 && w <= 11))
                        {
                            const float cross = w >= 6 ? static_cast<float>(C::kInvPhi2) : eCross;
                            if (cross != 0.0f)
                            {
                                const float oa = (earlyFull || avail >= wh) ? eh1[(ea - wh) & eMask] : 0.0f;
                                const float ob = (earlyFull || avail >= wh + 1) ? eh1[(ea - wh - 1) & eMask] : 0.0f;
                                tap = (1.0f - cross) * tap + cross * (oa + (ob - oa) * pt);
                            }
                        }
                        sum += wg * tap;
                    }
                    const float y = eb0 * sum + eb1 * shIn0 - ea1 * shSt0;
                    shIn0 = sum;
                    shSt0 = y;
                    const float delayed = (earlyDiffFull || avail >= edDelay0) ? edBuf0[(eda - edDelay0) & edMask] : 0.0f;
                    const float wAp = y + edG * delayed;
                    edBuf0[eda] = math::FlushTiny(wAp, 1.0e-18f);
                    outL[s] = delayed - edG * wAp;
                }
                {
                    float sum = 0.0f;
                    for (int w = 0; w < C::kEarlyReflections; ++w)
                    {
                        const float wg = wGain[1][w];
                        if (wg == 0.0f)
                            continue;
                        const int wh = wWhole[1][w];
                        const float pt = wPart[1][w];
                        const float a = (earlyFull || avail >= wh) ? eh1[(ea - wh) & eMask] : 0.0f;
                        const float b = (earlyFull || avail >= wh + 1) ? eh1[(ea - wh - 1) & eMask] : 0.0f;
                        float tap = a + (b - a) * pt;
                        if (w == 2 || w == 3 || (w >= 6 && w <= 11))
                        {
                            const float cross = w >= 6 ? static_cast<float>(C::kInvPhi2) : eCross;
                            if (cross != 0.0f)
                            {
                                const float oa = (earlyFull || avail >= wh) ? eh0[(ea - wh) & eMask] : 0.0f;
                                const float ob = (earlyFull || avail >= wh + 1) ? eh0[(ea - wh - 1) & eMask] : 0.0f;
                                tap = (1.0f - cross) * tap + cross * (oa + (ob - oa) * pt);
                            }
                        }
                        sum += wg * tap;
                    }
                    const float y = eb0 * sum + eb1 * shIn1 - ea1 * shSt1;
                    shIn1 = sum;
                    shSt1 = y;
                    const float delayed = (earlyDiffFull || avail >= edDelay1) ? edBuf1[(eda - edDelay1) & edMask] : 0.0f;
                    const float wAp = y - edG * delayed;
                    edBuf1[eda] = math::FlushTiny(wAp, 1.0e-18f);
                    outR[s] = delayed + edG * wAp;
                }
            }
        }

        earlyShelfIn[0] = math::FlushTiny(shIn0, 1.0e-18f);
        earlyShelfState[0] = math::FlushTiny(shSt0, 1.0e-18f);
        earlyShelfIn[1] = math::FlushTiny(shIn1, 1.0e-18f);
        earlyShelfState[1] = math::FlushTiny(shSt1, 1.0e-18f);
        earlyValidFrames = math::Min(baseValid + frames, C::kEarlyCapacity48k * MaximumRateMultiple + 8);
    }

    int earlyValidFrames = 0;
    Parameters parameters {};
    ConcertHallDesign design {};
    std::array<std::array<double, C::kEarlyReflections>, 2> earlyDelay {}, earlyStep {}, earlyTarget {};
    std::array<std::array<double, C::kEarlyReflections>, 2> earlyGain {}, earlyGainStep {}, earlyGainTarget {};
    std::array<float, 2> earlyShelfIn {}, earlyShelfState {};
    std::array<std::array<float, C::kEarlyDiffCapacity48k * MaximumRateMultiple>, 2> earlyDiffBuf {};
    std::array<std::array<float, C::kEarlyCapacity48k * MaximumRateMultiple>, 2> earlyHistory {};
    ConcertHallTankState<MaximumRateMultiple> tank {};
};

using ConcertHall = ConcertHallNetwork<4>;
using ConcertHall48k = ConcertHallNetwork<1>;

static_assert(alignof(ConcertHall) <= 8);
static_assert(alignof(ConcertHall48k) <= 8);

} // namespace protocodus::dsp::reverbs
