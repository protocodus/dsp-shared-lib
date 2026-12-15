#pragma once

// A cruciform church heard from the nave and crossing.
//
// Cruciform two-box model (Nave + Transept/Crossing) parameterized from real
// ecclesiastical proportions and the golden ratio (phi ~ 1.618). First come
// geometric early reflections from both volumes: Box 1 (nave side walls gated
// outside the crossing, west and east/apse end walls, pew floor, nave vault)
// plus Box 2 (transept end/side walls gated through the crossing bay, taller
// crossing dome or lantern, and four crossing stone piers) with two-bus
// spectral warmth (warm pew/air vs bright stone) so large cathedrals bloom
// smoothly from onset and sounds originating "from the top" (an organ loft
// under the vault) carry natural overhead canopy cues. Per-source stereo
// differential buffers keep left/right localization synced across Distance.
//
// Early reflections pass through a mono-compatible three-stage common stone
// Schroeder diffuser (zero comb filtering at Width = 0 or L+R sum) followed by
// an orthogonal M/S >160 Hz Side diffuser (zero crossover notches).
//
// Then the coupled reverberant field: two 16-line Hadamard networks (16 Nave
// lines + 16 longer Transept/Crossing lines interleaved around golden-ratio
// prime lengths) mixed via exact double-bent non-Walsh sign masks and coupled
// through an energy-preserving unitary frequency-aware Givens crossing
// aperture for natural two-slope decay. Each line includes Decay, Decay Bass,
// surface Decay Treble, ISO 9613-1 air absorption, cubic-interpolated drift
// modulation, low-frequency stereo coherence (<150 Hz), and clickless Freeze.

#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"
#include "ProtocodusDSP/Oscillators/Quadrature.h"

#if defined(__clang__) || defined(__GNUC__)
#define PROTOCODUSDSP_CHURCH_ALWAYS_INLINE __attribute__((always_inline))
#define PROTOCODUSDSP_CHURCH_FORCE_INLINE __attribute__((always_inline)) inline
#else
#define PROTOCODUSDSP_CHURCH_ALWAYS_INLINE
#define PROTOCODUSDSP_CHURCH_FORCE_INLINE inline
#endif

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace protocodus::dsp::reverbs {

// The default geometry seats the listener opposite an organ loft. SetArchitecture
// selects a chapel, church, basilica or cathedral for a movable source/listener.
// The delay lines are stored in the instance; construct it off the audio stack.
template <int MaximumRateMultiple>
class ChurchNetwork {
    static_assert(MaximumRateMultiple == 1 || MaximumRateMultiple == 4);

public:
    enum Architecture { kArchChapel, kArchChurch, kArchBasilica, kArchCathedral, kArchitectures };

    struct BuildingSpec {
        double naveWide, naveLong, naveHigh, fromWall;
        double tranWide, tranLong, crossHigh, crossAt;
        double loftHeight, refDist;
        double floorFactor, wallFactor, vaultFactor;
        double scatterGain, coupling, tranDecayRatio;
    };

    // Real ecclesiastical & golden-ratio (1.618) cruciform proportions.
    // Preserves Oregana's 14 m wide x 18 m vault benchmark gallery for kArchChurch.
    static constexpr std::array<BuildingSpec, kArchitectures> kArchitecturesSpec { {
        { 7.5,  19.64,  9.0,  1.4, 12.14,  4.64, 10.6, 0.618,  4.6,  8.5,   0.42, 0.88, 0.72, 0.38, 0.14, 1.06 },
        { 14.0, 36.65, 18.0,  2.0, 22.65,  8.65, 21.6, 0.618,  8.0, 19.242, 0.45, 0.90, 0.74, 0.41, 0.18, 1.16 },
        { 17.5, 45.82, 24.75, 2.6, 28.32, 10.82, 30.2, 0.618, 10.5, 22.0,   0.40, 0.91, 0.78, 0.45, 0.20, 1.30 },
        { 22.0, 64.00, 35.6,  3.2, 39.55, 15.00, 44.5, 0.618, 13.5, 30.0,   0.38, 0.92, 0.80, 0.48, 0.24, 1.42 },
    } };

    // 32 lines split across Nave (0..15) and Transept/Crossing (16..31) with
    // golden-ratio interleaved primes. Tiered power-of-2 buffers keep Size 2
    // dense (size^0.65 above Size 1). The capacities below are for the 48 kHz grid.
    static constexpr int kBoxLines = 16, kLines = 32;
    static constexpr std::array<int, kLines> kLineSamples { {
        2017, 2239, 2477, 2741, 3037, 3361, 3727, 4129,
        4567, 5059, 5623, 6229, 6907, 7643, 8461, 9371,
        2131, 2371, 2633, 2927, 3251, 3613, 4019, 4463,
        4957, 5479, 6053, 6689, 7393, 8171, 9029, 9973 } };
    static constexpr int kShortCap = 8192, kLongCap = 16384;
    static constexpr double kLineSizeExponent = 0.65;
    // Nominal 0.1 ms peak drift at 0.07..0.5 Hz (scaled by modDepth / 0.25).
    static constexpr double kDriftSamples = 4.8, kSlowestDrift = 0.07, kFastestDrift = 0.5;
    static constexpr int kTurn = 32;

    // Common mono-safe 3-stage early stone/pew diffuser + orthogonal >160 Hz Side diffuser.
    static constexpr std::array<int, 3> kEarlyCommonSamples { { 59, 127, 239 } };
    static constexpr int kEarlySidePreDelay = 139;
    static constexpr std::array<int, 2> kEarlySideSamples { { 173, 331 } };
    static constexpr std::array<float, 2> kEarlySideGains { { -0.52f, 0.52f } };
    static constexpr int kEarlyDiffSize = 512;
    static constexpr double kEarlySideCorner = 160.0, kOverShelfCorner = 5200.0;

    // Independent 4-stage L/R input diffusers into the two 16-line boxes.
    static constexpr std::array<int, 4> kDiffuserSamplesL { { 101, 179, 283, 397 } };
    static constexpr std::array<int, 4> kDiffuserSamplesR { { 109, 193, 293, 419 } };
    static constexpr int kDiffuserSize = 1024;
    static constexpr float kDiffuserGain = 0.6f;

    // Architectural & coupling constants kept public for Churech calibration.
    static constexpr double kNaveWide = 14.0, kToListener = 18.0, kFromWall = 2.0, kSoundSpeed = 343.0;
    static constexpr double kSeatMost = 5.5;
    static constexpr int kSources = 4;
    static constexpr int kMostOrder = 3, kMostReflections = 64;
    static constexpr double kHeadSamples = 30.0;
    static constexpr int kEarlySize = 16384;
    static constexpr int kAhead = 16;
    static constexpr double kEarlyCorner = 12000.0, kEarlyWarmCorner = 3200.0;
    static constexpr double kLateCorner = 4600.0, kLateArchCorner = 9200.0;
    static constexpr double kBassCorner = 250.0, kArchBassCorner = 170.0;
    static constexpr double kTrebleFit = 4000.0, kTrebleShare = 0.17;
    static constexpr double kAirRt4k = 40.0, kArchAirRt4k = 20.0, kAirRtTop = 1.3;
    static constexpr double kSideBassCorner = 150.0, kCoupCrossHz = 2200.0, kFreezeTiltHz = 5500.0;
    static constexpr float kSideBassMix = 0.45f;
    static constexpr double kRefDist = 19.242, kNearSoft = 3.5;
    static constexpr float kEarlyGain = 0.140f, kLateGain = 0.118f;
    static constexpr float kLateDirectFeed = 0.94f, kLateEarlyFeed = 0.08f;
    static constexpr float kArchLateDirectFeed = 0.88f, kArchLateEarlyFeed = 0.14f;
    static constexpr int kFadeSamples = 2400;

    static double LineScale(double size) { return size <= 1.0 ? size : math::Pow(size, kLineSizeExponent); }
    bool IsResting() const { return resting; }

    void SetSampleRate(double hz) {
        const double safeHz = math::IsFinite(hz)
            ? math::Clamp(hz, 22050.0, kReferenceRate * MaximumRateMultiple)
            : kReferenceRate;
        if (math::Abs(safeHz - sampleRate) < 0.1) return;
        sampleRate = safeHz;
        rateRatio = sampleRate / kReferenceRate;
        designValid = false;
        const int nextScale = StorageScale(rateRatio);
        if (nextScale != storageScale) {
            // Previous sample history belongs to different ring lengths and time steps.
            storageScale = nextScale;
            asked.rateRatio = rateRatio;
            Clear();
        }
    }

    void SetArchitecture(int arch) {
        const int clamped = math::Clamp(arch, 0, kArchitectures - 1);
        architecture = clamped;
        useArchScale = true;
    }

    void SetCharacter(double newModDepth, double newEarlyScale, double newLateScale, double newElevation,
                      bool newFreeze, double newDistance = 0.0) {
        modDepth = math::IsFinite(newModDepth) ? math::Clamp(newModDepth, 0.0, 1.0) : 0.0;
        earlyScaleAsked = static_cast<float>(math::IsFinite(newEarlyScale) ? math::Clamp(newEarlyScale, 0.0, 2.5) : 1.0);
        lateScaleAsked = static_cast<float>(math::IsFinite(newLateScale) ? math::Clamp(newLateScale, 0.0, 2.5) : 1.0);
        elevationAsked = static_cast<float>((math::IsFinite(newElevation) ? math::Clamp(newElevation, 0.0, 1.0) : 0.0) * 0.32);
        freezeAsked = newFreeze;
        const double d = math::IsFinite(newDistance) ? math::Clamp(newDistance, 0.0, 1.0) : 0.0;
        if (useArchScale) {
            naveFeedAsked = static_cast<float>(0.98 + 0.24 * d);
            tranFeedAsked = static_cast<float>(1.02 - 0.36 * d);
        } else {
            naveFeedAsked = 1.08f;
            tranFeedAsked = 0.90f;
        }
        glidesLeft = static_cast<int>(0.14 * sampleRate) + 16;
    }

    void Set(double rt60, double bass, double treble, double size, double width, double seat = 0.0) {
        if (!math::IsFinite(rt60) || rt60 <= 0.0) rt60 = 2.0;
        rt60 = math::Clamp(rt60, 0.05, 1000.0);
        if (!math::IsFinite(bass) || bass <= 0.0) bass = 1.0;
        bass = math::Clamp(bass, 0.05, 20.0);
        if (!math::IsFinite(treble)) treble = 0.5;
        treble = math::Clamp(treble, 0.0, 2.0);
        size = (math::IsFinite(size) && size > 0.0) ? math::Clamp(size, 0.05, 2.0) : 1.0;
        if (!math::IsFinite(width)) width = 0.0;
        if (!math::IsFinite(seat)) seat = 0.0;
        const BuildingSpec& spec = SpecFor(architecture, useArchScale);
        const double sr = sampleRate;
        const double modOver = math::Max(0.0, (modDepth - 0.25) / 0.75);
        // Preserve <= 0.25 mod scaling bit-exact for Oregana while opening Churech up to 12x (+-12.4 cents).
        const double modScale = modDepth <= 0.25 ? (modDepth * 4.0) : (1.0 + 3.0 * modOver + 8.0 * modOver * modOver);
        const double speedScale = 1.0 + 0.6 * modOver;

        const bool needDesign = !designValid || architecture != lastDesignArch || useArchScale != lastDesignUseArch
                                || rt60 != lastDesignRt60 || bass != lastDesignBass || treble != lastDesignTreble
                                || size != lastDesignSize || modDepth != lastDesignMod || sr != lastDesignSr;
        if (needDesign) {
            const double lineScale = LineScale(size);
            const double bassHz = useArchScale ? kArchBassCorner : kBassCorner;
            const double baseAir4k = useArchScale ? kArchAirRt4k : kAirRt4k;
            const double k = math::Tan(math::kPi * bassHz / sr), fit = math::Tan(math::kPi * kTrebleFit / sr);
            const double surfFactor = math::Clamp(treble * 1.15, 0.05, 0.96);
            const double tranFactor = math::Sqrt(spec.tranDecayRatio);
            const double rtNave = math::Max(0.2, rt60 / tranFactor);
            const double rtTran = math::Max(0.2, rt60 * tranFactor);
            // Preserve calibrated 1.3 s air HF ceiling at <= 0.25 treble while relaxing up to 8.0 s for bright halls.
            const double trebleOver = math::Clamp((treble - 0.25) / 0.35, 0.0, 1.0);
            const double airTopRt = kAirRtTop + 6.7 * trebleOver * trebleOver;
            const double air4kRt = useArchScale ? (baseAir4k + 20.0 * trebleOver * trebleOver) : baseAir4k;

            for (std::size_t i = 0; i < kLines; ++i) {
                const double lineRt = i < kBoxLines ? rtNave : rtTran;
                const double surfTopRt = lineRt * surfFactor;
                const double surf4kRt = lineRt / (1.0 + kTrebleShare * (1.0 / surfFactor - 1.0));
                const double eff4kRt = 1.0 / (1.0 / surf4kRt + 1.0 / air4kRt);
                const double effTopRt = 1.0 / (1.0 / surfTopRt + 1.0 / airTopRt);
                const double safe4kRt = math::Min(eff4kRt, lineRt * 0.98);
                const double safeTopRt = math::Min(effTopRt, safe4kRt * 0.75);

                const double lenSec = lineScale * kLineSamples[i] / kReferenceRate;
                const double cost = -3.0 * lenSec / lineRt, mid = PowerOfTen(cost);
                const double low = math::Max(1.0e-12, math::Sqrt(PowerOfTen(cost * (1.0 / bass - 1.0))));
                const double a0 = 1.0 + k / low;
                const double top = PowerOfTen(-3.0 * lenSec * (1.0 / safeTopRt - 1.0 / lineRt));
                const double at = PowerOfTen(-3.0 * lenSec * (1.0 / safe4kRt - 1.0 / lineRt));
                const double num = math::Max(at * at - top * top, 1.0e-12);
                const double den = math::Max(1.0 - at * at, 1.0e-12);
                const double corner = fit * math::Sqrt(num / den);
                const double designed[kLossTerms] = { mid * (1.0 + k * low) / a0, mid * (k * low - 1.0) / a0, (k / low - 1.0) / a0,
                                                      (top + corner) / (1.0 + corner), (corner - top) / (1.0 + corner),
                                                      (corner - 1.0) / (1.0 + corner) };
                for (std::size_t term = 0; term < kLossTerms; ++term) wanted[term][i] = static_cast<float>(designed[term]);

                const double share = static_cast<double>((i * 7u) % kLines) / (kLines - 1);
                const double step = math::kTwoPi * (kSlowestDrift + share * (kFastestDrift - kSlowestDrift)) * speedScale * kTurn / sr;
                math::SinCos(step, turnSin[i], turnCos[i]);
            }

            const double lateHz = useArchScale ? kLateArchCorner : kLateCorner;
            earlyPole = static_cast<float>(math::Exp(-math::kTwoPi * kEarlyCorner / sr));
            earlyWarmPole = static_cast<float>(math::Exp(-math::kTwoPi * kEarlyWarmCorner / sr));
            latePole = static_cast<float>(math::Exp(-math::kTwoPi * lateHz / sr));
            sideBassPole = static_cast<float>(math::Exp(-math::kTwoPi * kSideBassCorner / sr));
            sideScatPole = static_cast<float>(math::Exp(-math::kTwoPi * kEarlySideCorner / sr));
            overShelfPole = static_cast<float>(math::Exp(-math::kTwoPi * kOverShelfCorner / sr));
            freezeTiltPole = static_cast<float>(math::Exp(-math::kTwoPi * kFreezeTiltHz / sr));
            const double tCoup = math::Tan(math::kPi * kCoupCrossHz / sr);
            coupApCoeff = static_cast<float>((tCoup - 1.0) / (tCoup + 1.0));
            widthGlide = static_cast<float>(1.0 / (0.01 * sr));
            fadeStep = static_cast<float>(1.0 / (0.05 * sr));
            freezeStep = static_cast<float>(1.0 / (0.04 * sr));
            freezeCaptureLimit = math::Clamp(
                static_cast<int>(math::Clamp((useArchScale ? 0.16 * math::Sqrt(math::Max(1.0, lineScale)) : 0.16) * sr,
                                             1.0, 1.0e8)),
                1, 100000000);

            const int earlyDiffCap = RingSize(kEarlyDiffSize) - 1;
            earlySidePreDelayLag = math::Clamp(static_cast<int>(math::Clamp(kEarlySidePreDelay * rateRatio + 0.5, 1.0, static_cast<double>(earlyDiffCap))), 1, earlyDiffCap);
            for (std::size_t kStage = 0; kStage < kEarlyCommonSamples.size(); ++kStage)
                earlyCommonLag[kStage] = math::Clamp(static_cast<int>(math::Clamp(kEarlyCommonSamples[kStage] * rateRatio + 0.5, 1.0, static_cast<double>(earlyDiffCap))), 1, earlyDiffCap);
            for (std::size_t kStage = 0; kStage < kEarlySideSamples.size(); ++kStage)
                earlySideLag[kStage] = math::Clamp(static_cast<int>(math::Clamp(kEarlySideSamples[kStage] * rateRatio + 0.5, 1.0, static_cast<double>(earlyDiffCap))), 1, earlyDiffCap);
            const double diffScale = useArchScale ? math::Sqrt(lineScale) : 1.0;
            const int diffCap = RingSize(kDiffuserSize) - 1;
            for (std::size_t kStage = 0; kStage < 4; ++kStage) {
                diffuserLagL[kStage] = math::Clamp(static_cast<int>(math::Clamp(kDiffuserSamplesL[kStage] * diffScale * rateRatio + 0.5, 1.0, static_cast<double>(diffCap))), 1, diffCap);
                diffuserLagR[kStage] = math::Clamp(static_cast<int>(math::Clamp(kDiffuserSamplesR[kStage] * diffScale * rateRatio + 0.5, 1.0, static_cast<double>(diffCap))), 1, diffCap);
            }

            lastDesignArch = architecture;
            lastDesignUseArch = useArchScale;
            lastDesignRt60 = rt60;
            lastDesignBass = bass;
            lastDesignTreble = treble;
            lastDesignSize = size;
            lastDesignMod = modDepth;
            lastDesignSr = sr;
            designValid = true;
            lossStepsLeft = 64;
        }

        const double w = math::Clamp(width, 0.0, 1.0);
        const double rho = w < 1.0 ? math::Pow(1.0 - w, 1.5) : 0.0;
        const double m0 = math::Sqrt(0.5 * (1.0 + rho));
        const double s0 = math::Sqrt(0.5 * (1.0 - rho));
        const double lostSideShare = 1.0 - (1.0 - kSideBassMix) * (1.0 - kSideBassMix);
        midBassBoostAsked = static_cast<float>(0.5 * (math::Sqrt(1.0 + lostSideShare * (s0 * s0) / (m0 * m0)) - 1.0));
        lateM0Asked = m0;
        lateS0Asked = s0;
        ApplyWidthForSize((!resting && freezeMix > 0.5f && shapes[activeShape].size > 0.0) ? shapes[activeShape].size : size);
        lateInWidthAsked = static_cast<float>(w);

        // Orthogonal zero-comb early width: th = 0.82 * w keeps M and S flat with constant stereo power.
        const double th = 0.82 * w;
        double sTh = 0.0, cTh = 1.0;
        math::SinCos(th, sTh, cTh);
        earlyMidShelfAsked = static_cast<float>(1.0 - cTh);
        earlySideNatAsked = static_cast<float>(w);
        earlySideScatAsked = static_cast<float>(sTh);
        earlyScatAsked = static_cast<float>(spec.scatterGain);
        if (useArchScale) {
            const double halfTh = 0.5 * math::Clamp(1.35 * spec.coupling, 0.0, 0.48 * math::kPi);
            double sHalf = 0.0, cHalf = 1.0;
            math::SinCos(halfTh, sHalf, cHalf);
            coupCosAsked = static_cast<float>(cHalf);
            coupSinAsked = static_cast<float>(sHalf);
        } else {
            double sCoup = 0.0, cCoup = 1.0;
            math::SinCos(spec.coupling, sCoup, cCoup);
            coupCosAsked = static_cast<float>(cCoup);
            coupSinAsked = static_cast<float>(sCoup);
        }
        driftPeak = static_cast<float>(modScale * kDriftSamples * rateRatio);
        headSpan = kHeadSamples * rateRatio;

        const double maxSeat = useArchScale ? math::Max(2.5, 0.5 * spec.naveWide - 1.5) : kSeatMost;
        asked = { size, w, math::Clamp(seat, -maxSeat, maxSeat), architecture, useArchScale, rateRatio, placesRev };
        glidesLeft = static_cast<int>(0.14 * sr) + 16;

        if (resting) {
            loss = wanted;
            lossStepsLeft = 0;
            activeShape = 1;
            Build(shapes[1], asked);
            fade = 1.0f;
            lateMid = lateMidAsked;
            lateSide = lateSideAsked;
            lateInWidth = lateInWidthAsked;
            midBassBoost = midBassBoostAsked;
            earlyMidShelf = earlyMidShelfAsked;
            earlySideNat = earlySideNatAsked;
            earlySideScat = earlySideScatAsked;
            earlyScat = earlyScatAsked;
            earlyScale = earlyScaleAsked;
            lateScale = lateScaleAsked;
            elevation = elevationAsked;
            coupCos = coupCosAsked;
            coupSin = coupSinAsked;
            naveFeed = naveFeedAsked;
            tranFeed = tranFeedAsked;
            glidesLeft = 0;
            freezeMix = 0.0f;
            freezeLatched = false;
            freezeCaptureCount = 0;
        }
    }

    void Stand(int source, double forward, double higher) {
        if (source < 0 || source >= kSources) return;
        const BuildingSpec& spec = SpecFor(architecture, useArchScale);
        const double safeForward = math::IsFinite(forward) ? math::Clamp(forward, -1.0e4, 1.0e4) : 0.0;
        const double safeHigher = math::IsFinite(higher) ? math::Clamp(higher, -1.0e4, 1.0e4) : 0.0;
        const Place next { math::Max(safeForward, 0.5 - spec.fromWall), safeHigher, -1.0 };
        Place& cur = places[static_cast<std::size_t>(source)];
        if (next.forward != cur.forward || next.higher != cur.higher || next.listenerY != cur.listenerY) {
            cur = next;
            ++placesRev;
            asked.placesRev = placesRev;
        }
    }

    void StandPair(int source, double srcY, double listenerY, double higher) {
        if (source < 0 || source >= kSources) return;
        const BuildingSpec& spec = SpecFor(architecture, useArchScale);
        const double safeSrcY = math::IsFinite(srcY) ? math::Clamp(srcY, -1.0e4, 1.0e4) : spec.fromWall;
        const double safeListenerY = math::IsFinite(listenerY) ? math::Clamp(listenerY, 0.5, 1.0e4) : 0.5;
        const double safeHigher = math::IsFinite(higher) ? math::Clamp(higher, -1.0e4, 1.0e4) : 0.0;
        const Place next { math::Max(safeSrcY - spec.fromWall, 0.5 - spec.fromWall), safeHigher, math::Max(0.5, safeListenerY) };
        Place& cur = places[static_cast<std::size_t>(source)];
        if (next.forward != cur.forward || next.higher != cur.higher || next.listenerY != cur.listenerY) {
            cur = next;
            ++placesRev;
            asked.placesRev = placesRev;
        }
    }

    // Strictly O(1) audio-thread-safe reset via horizon tracking (zeroes scalar
    // state and resets write/filled horizons; stale delay slots are never read).
    void Reset() noexcept {
        for (std::size_t i = 0; i < kLines; ++i) {
            airIn[i] = airOut[i] = shelfOut[i] = freezeApState[i] = freezeApA[i] = 0.0f;
            coupApV[i] = 0.0f;
            freezeApC[i] = 1.0f;
            for (std::size_t term = 0; term < kLossTerms; ++term) loss[term][i] = wanted[term][i];
            math::SinCos(2.399963229728653 * static_cast<double>(i), driftSin[i], driftCos[i]);
            offset[i] = static_cast<float>(driftPeak * driftSin[i]);
            offsetStep[i] = 0.0f;
        }
        earlyQuiet.fill(RingSize(kEarlySize));
        earlyDiffQuiet.fill(RingSize(kEarlySize));
        reflected = {};
        reflectedWarm = {};
        overhead = {};
        write = 0;
        directAt = 0;
        directWritten = 0;
        shortFilled = longFilled = false;
        untilTurn = 0;
        stEarlyL = stEarlyR = stEarlyWarmL = stEarlyWarmR = stOverL = stOverR = 0.0f;
        stMidLow = stLateL = stLateR = stMidBass = stSideBass = stFreezeL = stFreezeR = 0.0f;
        activeShape = 1;
        Build(shapes[1], asked);
        fade = 1.0f;
        lateMid = lateMidAsked;
        lateSide = lateSideAsked;
        lateInWidth = lateInWidthAsked;
        midBassBoost = midBassBoostAsked;
        earlyMidShelf = earlyMidShelfAsked;
        earlySideNat = earlySideNatAsked;
        earlySideScat = earlySideScatAsked;
        earlyScat = earlyScatAsked;
        earlyScale = earlyScaleAsked;
        lateScale = lateScaleAsked;
        elevation = elevationAsked;
        coupCos = coupCosAsked;
        coupSin = coupSinAsked;
        naveFeed = naveFeedAsked;
        tranFeed = tranFeedAsked;
        glidesLeft = 0;
        lossStepsLeft = 0;
        freezeMix = 0.0f;
        freezeLatched = false;
        freezeCaptureCount = 0;
        fdnRmsSq = 0.0f;
        resting = true;
        quietFor = 0;
    }

    // Setup-time full zeroing of all delay buffers and scalar state.
    void Clear() {
        for (auto& ch : diffuserBuffer)
            for (auto& b : ch) b.fill(0.0f);
        for (auto& b : earlyCommonBuf)
            for (auto& sub : b) sub.fill(0.0f);
        for (auto& b : earlySideBuf) b.fill(0.0f);
        earlySidePreBuf.fill(0.0f);
        for (auto& b : earlyBuffer) b.fill(0.0f);
        for (auto& b : earlyDiffBuffer) b.fill(0.0f);
        for (auto& ear : directBuffer) ear.fill(0.0f);
        Reset();
    }

    void Process(float left, float right, float& roomLeft, float& roomRight,
                 const float* others = nullptr, const float* othersDiff = nullptr) {
        if (!math::IsFinite(left)) left = 0.0f;
        if (!math::IsFinite(right)) right = 0.0f;
        const bool hasInput = left != 0.0f || right != 0.0f || HasSourceInput(others) || HasSourceInput(othersDiff);
        if (resting) {
            if (!hasInput) {
                roomLeft = roomRight = 0.0f;
                return;
            }
            resting = false;
        }
        if (untilTurn == 0) {
            Turn();
            untilTurn = kTurn;
        }
        --untilTurn;

        const std::size_t ahead = static_cast<std::size_t>(write & (kAhead - 1));
        if (ahead == 0) {
            Shape& curCheck = shapes[activeShape];
            if (fade >= 1.0f && freezeMix <= 0.5f && (asked.size != curCheck.size || asked.width != curCheck.width
                                                      || asked.seat != curCheck.seat || asked.arch != curCheck.arch
                                                      || asked.useArch != curCheck.useArch
                                                      || asked.rateRatio != curCheck.rateRatio
                                                      || asked.placesRev != curCheck.placesRev)) {
                activeShape = 1u - activeShape;
                Build(shapes[activeShape], asked);
                ApplyWidthForSize(shapes[activeShape].size);
                glidesLeft = static_cast<int>(0.14 * sampleRate) + 16;
                fade = 0.0f;
            }
            Reflect(shapes[activeShape], reflected[0], reflectedWarm[0], overhead[0]);
            if (fade < 1.0f) Reflect(shapes[1u - activeShape], reflected[1], reflectedWarm[1], overhead[1]);
        }
        const Shape& curShape = shapes[activeShape];
        const Shape& prevShape = shapes[1u - activeShape];
        const bool fading = fade < 1.0f;
        const bool archMode = curShape.useArch;

        float freezeTarget = 0.0f;
        if (!freezeAsked) {
            freezeLatched = false;
            freezeCaptureCount = 0;
        } else if (freezeLatched) {
            freezeTarget = 1.0f;
        } else if (freezeCaptureCount == 0 && fdnRmsSq > 1.0e-7f) {
            freezeLatched = true;
            freezeTarget = 1.0f;
        } else {
            ++freezeCaptureCount;
            if (freezeCaptureCount >= freezeCaptureLimit) {
                freezeLatched = true;
                freezeTarget = 1.0f;
            }
        }
        freezeMix += freezeStep * (freezeTarget - freezeMix);
        if (math::Abs(freezeTarget - freezeMix) < freezeStep) freezeMix = freezeTarget;
        const float freezeKeep = freezeMix;
        const float dryFeedScale = 1.0f - freezeKeep;

#if defined(PROTOCODUSDSP_VECTOR_LANES)
        Float4 out[kLines / 4];
        auto runFdnGroup = [&](auto tagFilled, auto tagFreeze, auto tagCubic, std::size_t g) PROTOCODUSDSP_CHURCH_ALWAYS_INLINE {
            const std::size_t i = g << 2;
            const Float4 drifted = Lanes(offset, i) + Lanes(offsetStep, i);
            Keep(offset, i, drifted);
            Float4 heard = LinesGroup<decltype(tagFilled), decltype(tagCubic)>(g, drifted, curShape.length, freezeKeep);
            if (fading) {
                const Float4 before = LinesGroup<decltype(tagFilled), decltype(tagCubic)>(g, drifted, prevShape.length, freezeKeep);
                heard = before + fade * (heard - before);
            }
            const Float4 airBefore = Lanes(airOut, i);
            const Float4 air = Lanes(loss[kT0], i) * heard + Lanes(loss[kT1], i) * Lanes(airIn, i) - Lanes(loss[kTa], i) * airBefore;
            const Float4 shelved = Lanes(loss[kB0], i) * air + Lanes(loss[kB1], i) * airBefore - Lanes(loss[kA1], i) * Lanes(shelfOut, i);
            Keep(airIn, i, heard);
            Keep(airOut, i, air);
            Keep(shelfOut, i, shelved);
            if constexpr (decltype(tagFreeze)::value) {
                const Float4 fa = Lanes(freezeApA, i), fc = Lanes(freezeApC, i), fz = Lanes(freezeApState, i);
                const Float4 fy = fa * heard + fc * fz;
                const Float4 fzNext = fc * heard - fa * fz;
                Keep(freezeApState, i, math::FlushTiny(math::Float4 { fzNext }, 1.0e-20f).v);
                out[g] = shelved + freezeKeep * (fy - shelved);
            } else {
                Keep(freezeApState, i, heard);
                out[g] = shelved;
            }
        };
        auto runGroups = [&](auto tagFilled, auto tagFreeze) PROTOCODUSDSP_CHURCH_ALWAYS_INLINE {
            if (!decltype(tagFreeze)::value && decltype(tagFilled)::value && archMode && modDepth > 0.0) {
#if defined(__clang__)
#pragma unroll
#endif
                for (std::size_t g = 0; g < kLines / 4; ++g)
                    runFdnGroup(tagFilled, tagFreeze, std::true_type {}, g);
            } else {
#if defined(__clang__)
#pragma unroll
#endif
                for (std::size_t g = 0; g < kLines / 4; ++g)
                    runFdnGroup(tagFilled, tagFreeze, std::false_type {}, g);
            }
        };
        if (longFilled) {
            if (freezeKeep > 0.0f) runGroups(std::true_type {}, std::true_type {});
            else runGroups(std::true_type {}, std::false_type {});
        } else {
            if (freezeKeep > 0.0f) runGroups(std::false_type {}, std::true_type {});
            else runGroups(std::false_type {}, std::false_type {});
        }
#else
        std::array<float, kLines> out;
        const bool useCubic = archMode && longFilled && modDepth > 0.0 && freezeKeep <= 0.0f;
        for (std::size_t i = 0; i < kLines; ++i) {
            offset[i] += offsetStep[i];
            float heard = Line(i, curShape.length[i], freezeKeep, useCubic);
            if (fading) {
                const float before = Line(i, prevShape.length[i], freezeKeep, useCubic);
                heard = before + fade * (heard - before);
            }
            const float air = loss[kT0][i] * heard + loss[kT1][i] * airIn[i] - loss[kTa][i] * airOut[i];
            const float shelved = loss[kB0][i] * air + loss[kB1][i] * airOut[i] - loss[kA1][i] * shelfOut[i];
            airIn[i] = heard;
            airOut[i] = air;
            shelfOut[i] = shelved;
            if (freezeKeep > 0.0f) {
                const float fa = freezeApA[i], fc = freezeApC[i], fz = freezeApState[i];
                const float fy = fa * heard + fc * fz;
                freezeApState[i] = Settled(fc * heard - fa * fz);
                out[i] = shelved + freezeKeep * (fy - shelved);
            } else {
                freezeApState[i] = heard;
                out[i] = shelved;
            }
        }
#endif

        const float inL = dryFeedScale * left, inR = dryFeedScale * right;
        const float input = 0.5f * (inL + inR), inputDiff = 0.5f * (inL - inR);
        float first = input, firstDiff = inputDiff;
        for (std::size_t source = 1; source < kSources; ++source) {
            const float rawFrom = (others != nullptr && math::IsFinite(others[source - 1])) ? others[source - 1] : 0.0f;
            const float rawDiff = (othersDiff != nullptr && math::IsFinite(othersDiff[source - 1])) ? othersDiff[source - 1] : 0.0f;
            const float from = dryFeedScale * rawFrom;
            const float fromDiff = dryFeedScale * rawDiff;
            first -= from;
            firstDiff -= fromDiff;
            Hear(source, from, fromDiff);
        }
        Hear(0, first, firstDiff);

        float refL = reflected[0][0][ahead], refR = reflected[0][1][ahead];
        float refWarmL = reflectedWarm[0][0][ahead], refWarmR = reflectedWarm[0][1][ahead];
        float ovrL = overhead[0][0][ahead], ovrR = overhead[0][1][ahead];
        if (fading) {
            refL = reflected[1][0][ahead] + fade * (refL - reflected[1][0][ahead]);
            refR = reflected[1][1][ahead] + fade * (refR - reflected[1][1][ahead]);
            refWarmL = reflectedWarm[1][0][ahead] + fade * (refWarmL - reflectedWarm[1][0][ahead]);
            refWarmR = reflectedWarm[1][1][ahead] + fade * (refWarmR - reflectedWarm[1][1][ahead]);
            ovrL = overhead[1][0][ahead] + fade * (ovrL - overhead[1][0][ahead]);
            ovrR = overhead[1][1][ahead] + fade * (ovrR - overhead[1][1][ahead]);
            fade += fadeStep;
        }

        if (glidesLeft > 0) {
            if (--glidesLeft == 0) {
                elevation = elevationAsked;
                earlyScat = earlyScatAsked;
                earlyMidShelf = earlyMidShelfAsked;
                earlySideNat = earlySideNatAsked;
                earlySideScat = earlySideScatAsked;
                earlyScale = earlyScaleAsked;
                lateScale = lateScaleAsked;
                lateInWidth = lateInWidthAsked;
                coupCos = coupCosAsked;
                coupSin = coupSinAsked;
                naveFeed = naveFeedAsked;
                tranFeed = tranFeedAsked;
                lateMid = lateMidAsked;
                lateSide = lateSideAsked;
                midBassBoost = midBassBoostAsked;
            } else {
                elevation += widthGlide * (elevationAsked - elevation);
                earlyScat += widthGlide * (earlyScatAsked - earlyScat);
                earlyMidShelf += widthGlide * (earlyMidShelfAsked - earlyMidShelf);
                earlySideNat += widthGlide * (earlySideNatAsked - earlySideNat);
                earlySideScat += widthGlide * (earlySideScatAsked - earlySideScat);
                earlyScale += widthGlide * (earlyScaleAsked - earlyScale);
                lateScale += widthGlide * (lateScaleAsked - lateScale);
                lateInWidth += widthGlide * (lateInWidthAsked - lateInWidth);
                coupCos += widthGlide * (coupCosAsked - coupCos);
                coupSin += widthGlide * (coupSinAsked - coupSin);
                naveFeed += widthGlide * (naveFeedAsked - naveFeed);
                tranFeed += widthGlide * (tranFeedAsked - tranFeed);
                lateMid += widthGlide * (lateMidAsked - lateMid);
                lateSide += widthGlide * (lateSideAsked - lateSide);
                midBassBoost += widthGlide * (midBassBoostAsked - midBassBoost);
            }
        }

        // Apply gentle overhead high-frequency presence and warm pew/air filtering.
        stOverL = Settled(ovrL + overShelfPole * (stOverL - ovrL));
        stOverR = Settled(ovrR + overShelfPole * (stOverR - ovrR));
        const float warmL = stEarlyWarmL = archMode ? Settled(refWarmL + earlyWarmPole * (stEarlyWarmL - refWarmL)) : 0.0f;
        const float warmR = stEarlyWarmR = archMode ? Settled(refWarmR + earlyWarmPole * (stEarlyWarmR - refWarmR)) : 0.0f;
        const float combL = refL + warmL + ovrL + elevation * (ovrL - stOverL);
        const float combR = refR + warmR + ovrR + elevation * (ovrR - stOverR);

        stEarlyL = Settled(combL + earlyPole * (stEarlyL - combL));
        stEarlyR = Settled(combR + earlyPole * (stEarlyR - combR));

        // Common mono-safe 3-stage stone/statuary Schroeder allpass (0 dB flat, zero mono comb).
        float cL = stEarlyL, cR = stEarlyR;
        const int earlyDiffMask = RingSize(kEarlyDiffSize) - 1;
        for (std::size_t st = 0; st < kEarlyCommonSamples.size(); ++st) {
            const float gEarly = (archMode && (st & 1u)) ? -earlyScat : earlyScat;
            const int lag = earlyCommonLag[st];
            const bool valid = longFilled || write >= lag;
            auto& bL = earlyCommonBuf[0][st];
            const float dL = valid ? bL[static_cast<std::size_t>((write - lag) & earlyDiffMask)] : 0.0f;
            const float vL = cL - gEarly * dL;
            bL[static_cast<std::size_t>(write & earlyDiffMask)] = Settled(vL);
            cL = dL + gEarly * vL;

            auto& bR = earlyCommonBuf[1][st];
            const float dR = valid ? bR[static_cast<std::size_t>((write - lag) & earlyDiffMask)] : 0.0f;
            const float vR = cR - gEarly * dR;
            bR[static_cast<std::size_t>(write & earlyDiffMask)] = Settled(vR);
            cR = dR + gEarly * vR;
        }

        // Orthogonal M/S Side-only >160 Hz scattering: zero crossover notch and zero mono-sum comb.
        const float eMid = 0.5f * (cL + cR), eSide = 0.5f * (cL - cR);
        stMidLow = Settled(eMid + sideScatPole * (stMidLow - eMid));
        const float eMidHi = eMid - stMidLow;
        earlySidePreBuf[static_cast<std::size_t>(write & earlyDiffMask)] = Settled(eMidHi);
        float scatSide = (longFilled || write >= earlySidePreDelayLag)
            ? earlySidePreBuf[static_cast<std::size_t>((write - earlySidePreDelayLag) & earlyDiffMask)]
            : 0.0f;
        for (std::size_t st = 0; st < kEarlySideSamples.size(); ++st) {
            auto& bS = earlySideBuf[st];
            const float gS = kEarlySideGains[st];
            const float dS = (longFilled || write >= earlySideLag[st])
                ? bS[static_cast<std::size_t>((write - earlySideLag[st]) & earlyDiffMask)]
                : 0.0f;
            const float vS = scatSide - gS * dS;
            bS[static_cast<std::size_t>(write & earlyDiffMask)] = Settled(vS);
            scatSide = dS + gS * vS;
        }

        const float mOut = eMid - earlyMidShelf * eMidHi;
        const float sOut = earlySideNat * eSide + earlySideScat * scatSide;
        const float earEarlyL = mOut + sOut, earEarlyR = mOut - sOut;

        // Width-aware stereo feed so pure-Side input collapses cleanly at Width = 0.
        const float directFeed = archMode ? kArchLateDirectFeed : kLateDirectFeed;
        const float earlyFeed = archMode ? kArchLateEarlyFeed : kLateEarlyFeed;
        const float rawFeedL = directFeed * inL + earlyFeed * earEarlyL;
        const float rawFeedR = directFeed * inR + earlyFeed * earEarlyR;
        const float rawFeedM = 0.5f * (rawFeedL + rawFeedR), rawFeedS = 0.5f * (rawFeedL - rawFeedR);
        const float feedL = rawFeedM + lateInWidth * rawFeedS;
        const float feedR = rawFeedM - lateInWidth * rawFeedS;

        stLateL = Settled(feedL + latePole * (stLateL - feedL));
        stLateR = Settled(feedR + latePole * (stLateR - feedR));
        float spreadL = stLateL, spreadR = stLateR;
        static constexpr std::array<float, 4> kArchDiffGains { { 0.60f, -0.58f, 0.55f, -0.52f } };
        const int diffMask = RingSize(kDiffuserSize) - 1;
        for (std::size_t st = 0; st < 4; ++st) {
            const float gDiff = archMode ? kArchDiffGains[st] : kDiffuserGain;
            auto& bL = diffuserBuffer[0][st];
            const float dL = (longFilled || write >= diffuserLagL[st])
                ? bL[static_cast<std::size_t>((write - diffuserLagL[st]) & diffMask)]
                : 0.0f;
            const float vL = spreadL + gDiff * dL;
            bL[static_cast<std::size_t>(write & diffMask)] = Settled(vL);
            spreadL = dL - gDiff * vL;

            auto& bR = diffuserBuffer[1][st];
            const float dR = (longFilled || write >= diffuserLagR[st])
                ? bR[static_cast<std::size_t>((write - diffuserLagR[st]) & diffMask)]
                : 0.0f;
            const float vR = spreadR + gDiff * dR;
            bR[static_cast<std::size_t>(write & diffMask)] = Settled(vR);
            spreadR = dR - gDiff * vR;
        }

        // Read balanced even/odd taps across coupled Nave (0..15) and Transept/Crossing (16..31) boxes.
        float even = 0.0f, odd = 0.0f;
#if defined(PROTOCODUSDSP_VECTOR_LANES)
        {
            Float4 tapAcc = Four(0.0f);
            for (std::size_t g = 0; g < kLines / 4; ++g)
                tapAcc += (Float4)((UInt4)out[g] ^ SignMask4(kOutputSigns, g << 2));
            if (archMode) {
                // XOR (i & 2) parity swap matches input feed parity to balance L/R delay lengths.
                even = tapAcc[0] + tapAcc[3];
                odd = tapAcc[1] + tapAcc[2];
            } else {
                even = tapAcc[0] + tapAcc[2];
                odd = tapAcc[1] + tapAcc[3];
            }
        }
        MixBox(out, 0);
        MixBox(out, 4);

        // Energy-preserving unitary Givens crossing aperture coupling between Nave and Transept boxes.
        Float4 fb[kLines / 4];
        for (std::size_t g = 0; g < kLines / 4; ++g)
            fb[g] = (Float4)((UInt4)out[g] ^ SignMask4(kFeedbackSigns, g << 2));

        if (archMode) {
            // Exact paraunitary frequency-aware Givens: R(theta/2) * diag(1, A(z)) * R(theta/2).
            // Couples at theta at DC and rolls off smoothly to 0 cross-coupling at Nyquist with 0.0 dB energy error.
            const Float4 ap4 = Four(coupApCoeff);
            const Float4 hc = Four(coupCos), hs = Four(coupSin);
            for (std::size_t g = 0; g < 4; ++g) {
                const Float4 u = fb[g], v = fb[g + 4];
                const Float4 u1 = hc * u - hs * v;
                const Float4 v1 = hs * u + hc * v;
                const std::size_t i = g << 2;
                const Float4 sv = Lanes(coupApV, i);
                const Float4 v2 = ap4 * v1 + sv;
                const Float4 svNext = v1 - ap4 * v2;
                Keep(coupApV, i, math::FlushTiny(math::Float4 { svNext }, 1.0e-20f).v);
                fb[g]     = hc * u1 - hs * v2;
                fb[g + 4] = hs * u1 + hc * v2;
            }
        } else {
            const Float4 c4 = Four(coupCos), s4 = Four(coupSin);
            for (std::size_t g = 0; g < 4; ++g) {
                const Float4 u = fb[g], v = fb[g + 4];
                fb[g]     = c4 * u - s4 * v;
                fb[g + 4] = s4 * u + c4 * v;
            }
        }

        bool quiet = !hasInput && freezeKeep == 0.0f;
        Int4 sounding = { 0, 0, 0, 0 };
        Float4 spNave, spTran;
        if (archMode) {
            const float trL = 0.85f * spreadL + 0.15f * spreadR;
            const float trR = 0.85f * spreadR + 0.15f * spreadL;
            spNave = naveFeed * Float4 { spreadL, spreadR, spreadR, spreadL };
            spTran = tranFeed * Float4 { trL, trR, trR, trL };
        } else {
            spNave = 1.08f * Float4 { spreadL, spreadR, spreadL, spreadR };
            spTran = 0.90f * Float4 { spreadL, spreadR, spreadL, spreadR };
        }
        const Float4 zero4 = Four(0.0f);
        const std::size_t wShort = static_cast<std::size_t>(write & (RingSize(kShortCap) - 1));
        const std::size_t wLong = static_cast<std::size_t>(write & (RingSize(kLongCap) - 1));

        auto writeGroup = [&](auto& tierArr, std::size_t g, std::size_t laneOff, std::size_t wAt, const Float4& sp) PROTOCODUSDSP_CHURCH_ALWAYS_INLINE {
            const Float4 mixed = fb[g] + (Float4)((UInt4)sp ^ SignMask4(kInputSigns, g << 2));
            const Float4 in = math::FlushTiny(math::Float4 { mixed }, 1.0e-20f).v;
            tierArr[laneOff + 0][wAt] = in[0];
            tierArr[laneOff + 1][wAt] = in[1];
            tierArr[laneOff + 2][wAt] = in[2];
            tierArr[laneOff + 3][wAt] = in[3];
            sounding |= in != zero4;
        };
        writeGroup(naveShort, 0, 0, wShort, spNave);
        writeGroup(naveShort, 1, 4, wShort, spNave);
        writeGroup(naveLong,  2, 0, wLong,  spNave);
        writeGroup(naveLong,  3, 4, wLong,  spNave);
        writeGroup(tranShort, 4, 0, wShort, spTran);
        writeGroup(tranShort, 5, 4, wShort, spTran);
        writeGroup(tranLong,  6, 0, wLong,  spTran);
        writeGroup(tranLong,  7, 4, wLong,  spTran);
        if (wShort == 0) {
            for (std::size_t l = 0; l < 8; ++l) {
                naveShort[l][RingSize(kShortCap)] = naveShort[l][0];
                tranShort[l][RingSize(kShortCap)] = tranShort[l][0];
            }
        }
        if (wLong == 0) {
            for (std::size_t l = 0; l < 8; ++l) {
                naveLong[l][RingSize(kLongCap)] = naveLong[l][0];
                tranLong[l][RingSize(kLongCap)] = tranLong[l][0];
            }
        }
        quiet = quiet && (sounding[0] | sounding[1] | sounding[2] | sounding[3]) == 0;
#else
        for (std::size_t i = 0; i < kLines; ++i) {
            const float tapped = ((kOutputSigns >> i) & 1u) ? -out[i] : out[i];
            const std::size_t parity = archMode ? ((i ^ (i >> 1)) & 1u) : (i & 1u);
            if (parity) odd += tapped;
            else even += tapped;
        }
        MixBox(out, 0);
        MixBox(out, kBoxLines);

        std::array<float, kLines> fb;
        for (std::size_t i = 0; i < kLines; ++i)
            fb[i] = ((kFeedbackSigns >> i) & 1u) ? -out[i] : out[i];
        if (archMode) {
            for (std::size_t i = 0; i < kBoxLines; ++i) {
                const float u = fb[i], v = fb[i + kBoxLines];
                const float u1 = coupCos * u - coupSin * v;
                const float v1 = coupCos * v + coupSin * u;
                const float v2 = coupApCoeff * v1 + coupApV[i];
                coupApV[i] = Settled(v1 - coupApCoeff * v2);
                fb[i]             = coupCos * u1 - coupSin * v2;
                fb[i + kBoxLines] = coupSin * u1 + coupCos * v2;
            }
        } else {
            for (std::size_t i = 0; i < kBoxLines; ++i) {
                const float u = fb[i], v = fb[i + kBoxLines];
                fb[i]             = coupCos * u - coupSin * v;
                fb[i + kBoxLines] = coupSin * u + coupCos * v;
            }
        }

        bool quiet = !hasInput && freezeKeep == 0.0f;
        const float trL = 0.85f * spreadL + 0.15f * spreadR;
        const float trR = 0.85f * spreadR + 0.15f * spreadL;
        for (std::size_t i = 0; i < kLines; ++i) {
            const std::size_t parity = archMode ? ((i ^ (i >> 1)) & 1u) : (i & 1u);
            const float boxL = (archMode && i >= kBoxLines) ? trL : spreadL;
            const float boxR = (archMode && i >= kBoxLines) ? trR : spreadR;
            const float baseSp = parity ? boxR : boxL;
            const float sp = (i < kBoxLines ? naveFeed : tranFeed) * baseSp;
            const float in = Settled(fb[i] + (((kInputSigns >> i) & 1u) ? -sp : sp));
            const int cap = LineCap(i);
            const auto writeAt = static_cast<std::size_t>(write & (cap - 1));
            float* const buf = LinePtr(i);
            buf[writeAt] = in;
            if (writeAt == 0) buf[static_cast<std::size_t>(cap)] = in;
            quiet = quiet && in == 0.0f;
        }
#endif

        ++write;
        if (write >= RingSize(kShortCap)) shortFilled = true;
        if (write >= RingSize(kLongCap)) {
            write = 0;
            longFilled = true;
        }

        const float lateGainScaled = kLateGain * lateScale;
        const float rawMid = lateGainScaled * lateMid * (even + odd);
        const float rawApart = lateGainScaled * lateSide * (even - odd);
        stMidBass = Settled(rawMid + sideBassPole * (stMidBass - rawMid));
        stSideBass = Settled(rawApart + sideBassPole * (stSideBass - rawApart));
        const float mid = rawMid + midBassBoost * stMidBass;
        const float apart = rawApart - kSideBassMix * stSideBass;
        float lateL = mid + apart, lateR = mid - apart;
        if (archMode && freezeKeep > 0.0f) {
            stFreezeL = Settled(lateL + freezeTiltPole * (stFreezeL - lateL));
            stFreezeR = Settled(lateR + freezeTiltPole * (stFreezeR - lateR));
            const float tiltAmt = 0.35f * freezeKeep * static_cast<float>(math::Clamp(1.0 - lastDesignTreble, 0.25, 0.90));
            lateL += tiltAmt * (stFreezeL - lateL);
            lateR += tiltAmt * (stFreezeR - lateR);
        } else {
            stFreezeL = lateL;
            stFreezeR = lateR;
        }
        const float earlyGainScaled = kEarlyGain * earlyScale;
        roomLeft = earlyGainScaled * earEarlyL + lateL;
        roomRight = earlyGainScaled * earEarlyR + lateR;

        quiet = quiet && !(math::Abs(earEarlyL) >= 1.1754944e-38f) && !(math::Abs(earEarlyR) >= 1.1754944e-38f)
                      && !(math::Abs(stEarlyWarmL) >= 1.1754944e-38f) && !(math::Abs(stEarlyWarmR) >= 1.1754944e-38f)
                      && !(math::Abs(stOverL) >= 1.1754944e-38f) && !(math::Abs(stOverR) >= 1.1754944e-38f)
                      && !(math::Abs(stMidLow) >= 1.1754944e-38f) && !(math::Abs(scatSide) >= 1.1754944e-38f);
        quietFor = quiet ? quietFor + 1 : 0;
        if (quietFor >= RingSize(kLongCap)) {
            resting = true;
            quietFor = 0;
            write = 0;
            shortFilled = longFilled = false;
            earlyQuiet.fill(RingSize(kEarlySize));
            earlyDiffQuiet.fill(RingSize(kEarlySize));
            airIn.fill(0.0f);
            airOut.fill(0.0f);
            shelfOut.fill(0.0f);
            freezeApState.fill(0.0f);
            freezeApA.fill(0.0f);
            freezeApC.fill(1.0f);
            coupApV.fill(0.0f);
            stEarlyL = stEarlyR = stEarlyWarmL = stEarlyWarmR = stOverL = stOverR = 0.0f;
            stMidLow = stLateL = stLateR = stMidBass = stSideBass = stFreezeL = stFreezeR = 0.0f;
        }
    }

    void Direct(float& left, float& right) {
        const auto at = static_cast<std::size_t>(directAt);
        directBuffer[0][at] = left;
        directBuffer[1][at] = right;
        directAt = (directAt + 1) & (kDirectSize - 1);
        const int writtenNow = directWritten;
        if (directWritten < kDirectSize) ++directWritten;
        const bool fading = fade < 1.0f;
        if (!fading && shapes[activeShape].seat == 0.0) return;
        float* const ears[2] = { &left, &right };
        for (std::size_t ear = 0; ear < 2; ++ear) {
            const auto heard = [&](const Shape& shape) {
                const int lag = shape.directLate[ear];
                const float sample = (lag <= writtenNow)
                    ? directBuffer[ear][(at - static_cast<std::size_t>(lag)) & (kDirectSize - 1)]
                    : 0.0f;
                return shape.directGain[ear] * sample;
            };
            float now = heard(shapes[activeShape]);
            if (fading) {
                const float before = heard(shapes[1u - activeShape]);
                now = before + fade * (now - before);
            }
            *ears[ear] = now;
        }
    }

private:
    // The delay lengths and diffuser tables are specified in samples at 48 kHz.
    static constexpr double kReferenceRate = 48000.0;
    static double PowerOfTen(double x) { return math::Exp2(x * 3.32192809488736234787); }
#if defined(PROTOCODUSDSP_VECTOR_LANES)
    // Raw lanes are register temporaries only; loads and stores use the shared
    // unaligned-safe wrapper. Integer lanes address four independent delay taps.
    using Float4 = math::Float4::Lanes;
    typedef std::int32_t Int4 __attribute__((vector_size(16)));
    typedef std::uint32_t UInt4 __attribute__((vector_size(16)));
    static Float4 Four(float x) { return math::Float4::Splat(x).v; }
    static Float4 ToFloat(Int4 x) { return __builtin_convertvector(x, Float4); }
    static Int4 Truncated(Float4 x) { return __builtin_convertvector(x, Int4); }
    static Float4 Where(Int4 mask, Float4 value) { return (Float4)(mask & (Int4)value); }
    static Float4 Load4(const float* p) { return math::Float4::Load(p).v; }
    static void Store4(float* p, Float4 v) { math::Float4 { v }.Store(p); }
#endif
    static int StorageScale(double ratio) {
        if constexpr (MaximumRateMultiple == 1) return 1;
        return ratio <= 1.0 ? 1 : ratio <= 2.0 ? 2 : 4;
    }

    int RingSize(int referenceCapacity) const {
        if constexpr (MaximumRateMultiple == 1) return referenceCapacity;
        return referenceCapacity * storageScale;
    }

    static bool HasSourceInput(const float* sources) {
        if (sources == nullptr) return false;
        for (int i = 0; i < kSources - 1; ++i)
            if (math::IsFinite(sources[i]) && sources[i] != 0.0f) return true;
        return false;
    }

    static constexpr int kDirectSize = 128;
    // Balanced double-bent sign masks: Nave (0x1BE4 / 0x03CF) and Transept (0xA3CA / 0x1BD8).
    static constexpr std::uint32_t kInputSigns    = 0xA3C596E1u;
    static constexpr std::uint32_t kFeedbackSigns = 0xA3CA1BE4u;
    static constexpr std::uint32_t kOutputSigns   = 0x1BD803CFu;

    static constexpr BuildingSpec kOrganLoftSpec {
        14.0, 22.65, 18.0, 2.0, 22.65, 8.65, 22.0, 0.62, 8.0, 19.242, 0.45, 0.90, 0.74, 0.50, 0.22, 1.10
    };
    static const BuildingSpec& SpecFor(int arch, bool useArch) {
        return useArch ? kArchitecturesSpec[static_cast<std::size_t>(arch)] : kOrganLoftSpec;
    }

    struct Reflection { int left, right; float leftGain, rightGain, warmth; std::uint8_t overhead; };
    struct Shape {
        double size = 0.0, width = 0.0, seat = 0.0, rateRatio = 1.0;
        int arch = kArchChurch;
        bool useArch = false;
        std::uint32_t placesRev = 0;
        std::array<int, 2> directLate {};
        std::array<float, 2> directGain { { 1.0f, 1.0f } };
        std::array<std::array<Reflection, kMostReflections>, kSources> reflections {};
        std::array<int, kSources> wallCount {};
        std::array<int, kSources> tapCount {};
        int count = 0;
        std::array<float, kLines> length {};
    };
    struct Asked {
        double size = 1.0, width = 1.0, seat = 0.0;
        int arch = kArchChurch;
        bool useArch = false;
        double rateRatio = 1.0;
        std::uint32_t placesRev = 0;
    };
    struct Place { double forward = 0.0, higher = 0.0, listenerY = -1.0; };
    enum : std::size_t { kB0, kB1, kA1, kT0, kT1, kTa, kLossTerms };

    static float Settled(float x) { return math::IsFinite(x) ? math::FlushTiny(x, 1.0e-20f) : 0.0f; }
    int LineCap(std::size_t i) const { return (i & 8u) ? RingSize(kLongCap) : RingSize(kShortCap); }
#if defined(PROTOCODUSDSP_VECTOR_LANES)
    static constexpr UInt4 SignMask4(std::uint32_t bits, std::size_t base) {
        return UInt4 {
            ((bits >> (base + 0)) & 1u) ? 0x80000000u : 0u,
            ((bits >> (base + 1)) & 1u) ? 0x80000000u : 0u,
            ((bits >> (base + 2)) & 1u) ? 0x80000000u : 0u,
            ((bits >> (base + 3)) & 1u) ? 0x80000000u : 0u
        };
    }
#endif
    float* LinePtr(std::size_t i) {
        if (i < kBoxLines) return (i & 8u) ? naveLong[i & 7u].data() : naveShort[i & 7u].data();
        return (i & 8u) ? tranLong[i & 7u].data() : tranShort[i & 7u].data();
    }
    const float* LinePtr(std::size_t i) const {
        if (i < kBoxLines) return (i & 8u) ? naveLong[i & 7u].data() : naveShort[i & 7u].data();
        return (i & 8u) ? tranLong[i & 7u].data() : tranShort[i & 7u].data();
    }

    void ApplyWidthForSize(double s) {
        const double safeS = (math::IsFinite(s) && s > 0.0) ? s : 1.0;
        const double sizeEnergyNorm = math::Sqrt(LineScale(safeS) / safeS);
        lateMidAsked = static_cast<float>(sizeEnergyNorm * lateM0Asked);
        lateSideAsked = static_cast<float>(sizeEnergyNorm * lateS0Asked);
    }

    void Build(Shape& shape, const Asked& to) const {
        const BuildingSpec& spec = SpecFor(to.arch, to.useArch);
        shape.size = to.size;
        shape.width = to.width;
        shape.seat = to.seat;
        shape.arch = to.arch;
        shape.useArch = to.useArch;
        shape.rateRatio = to.rateRatio;
        shape.placesRev = to.placesRev;

        const double baseAhead = (to.useArch && places[0].listenerY >= 0.0)
                                     ? math::Abs(places[0].listenerY - spec.fromWall)
                                     : kToListener;
        const double ahead = (to.useArch && places[0].listenerY >= 0.0)
                                 ? math::Max(1.0, math::Abs(places[0].listenerY - (spec.fromWall + places[0].forward)))
                                 : math::Max(1.0, baseAhead - places[0].forward);
        const double top = math::Max(0.3, (spec.loftHeight - 1.2) + places[0].higher);
        const double hSpan = kHeadSamples * to.rateRatio;
        const double far = to.width * math::Abs(to.seat) / math::Sqrt(to.seat * to.seat + ahead * ahead + top * top);
        const std::size_t farEar = to.seat > 0.0 ? 1 : 0;
        shape.directLate = {};
        shape.directGain = { { 1.0f, 1.0f } };
        shape.directLate[farEar] = math::Clamp(
            static_cast<int>(math::Clamp(hSpan * far + 0.5, 0.0, static_cast<double>(kDirectSize - 1))),
            0, kDirectSize - 1);
        shape.directGain[farEar] = static_cast<float>(1.0 - far);

        for (std::size_t source = 0; source < kSources; ++source) {
            BuildSource(shape.reflections[source], shape.tapCount[source], places[source], to, spec);
            std::array<Reflection, kMostReflections> overTmp {};
            int wCount = 0, oCount = 0;
            for (int k = 0; k < shape.tapCount[source]; ++k) {
                const Reflection& r = shape.reflections[source][static_cast<std::size_t>(k)];
                if (r.overhead) overTmp[static_cast<std::size_t>(oCount++)] = r;
                else shape.reflections[source][static_cast<std::size_t>(wCount++)] = r;
            }
            for (int k = 0; k < oCount; ++k)
                shape.reflections[source][static_cast<std::size_t>(wCount + k)] = overTmp[static_cast<std::size_t>(k)];
            shape.wallCount[source] = wCount;
            shape.count = shape.tapCount[source];
        }
        const double lineScale = LineScale(to.size) * to.rateRatio;
        for (std::size_t i = 0; i < kLines; ++i) shape.length[i] = static_cast<float>(lineScale * kLineSamples[i]);
    }

    void BuildSource(std::array<Reflection, kMostReflections>& reflections, int& count, const Place& place,
                            const Asked& asked, const BuildingSpec& spec) const {
        count = 0;
        const double sr = kReferenceRate * asked.rateRatio;
        const double hSpan = kHeadSamples * asked.rateRatio;
        const double earZ = 1.2;
        const double srcZ = math::Max(1.3, spec.loftHeight + place.higher);
        const double top = srcZ - earZ;

        if (!asked.useArch) {
            // Exact OreganaEngine geometry path (preserves EngineTests bit-for-bit).
            const double listenerY = kFromWall + kToListener;
            const double srcY = math::Max(0.5, spec.fromWall + place.forward);
            const double ahead = math::Max(1.0, listenerY - srcY);
            const double direct = math::Sqrt(asked.seat * asked.seat + ahead * ahead + top * top);

            const struct Vert { double rise; int order; double factor; std::uint8_t overhead; } verts[5] = {
                { srcZ - earZ,                       0, 1.0,                                 0 },
                { srcZ + earZ,                       1, spec.floorFactor,                    0 },
                { 2.0 * spec.naveHigh - srcZ - earZ, 1, spec.vaultFactor,                    1 },
                { 2.0 * spec.naveHigh + srcZ - earZ, 2, spec.floorFactor * spec.vaultFactor, 1 },
                { 2.0 * spec.naveHigh - srcZ + earZ, 2, spec.floorFactor * spec.vaultFactor, 0 },
            };

            auto push = [&](double across, double along, double rise, double atten, std::uint8_t isOver) {
                if (count >= kMostReflections) return;
                const double path = math::Sqrt(across * across + along * along + rise * rise);
                if (!math::IsFinite(path) || path <= direct + 0.05) return;
                const double samples = (path - direct) * asked.size / kSoundSpeed * sr;
                const double aside = asked.width * across / path, far = aside < 0.0 ? -aside : aside;
                const double maxEarly = static_cast<double>(RingSize(kEarlySize) - kAhead);
                if (!math::IsFinite(samples) || samples < 0.0 || samples + hSpan * far + 0.5 >= maxEarly) return;
                const int near = math::Max(kAhead, static_cast<int>(samples + 0.5));
                const int late = math::Max(kAhead, static_cast<int>(samples + hSpan * far + 0.5));
                if (late >= RingSize(kEarlySize) - kAhead) return;
                const double level = (spec.refDist + kNearSoft) / (path + kNearSoft) * atten;
                const auto strong = static_cast<float>(level), weak = static_cast<float>(level * (1.0 - far));
                reflections[static_cast<std::size_t>(count++)] =
                    aside < 0.0 ? Reflection { near, late, strong, weak, 0.0f, isOver }
                                : Reflection { late, near, weak, strong, 0.0f, isOver };
            };

            for (int side = -2; side <= 2; ++side)
                for (int behind = 0; behind <= 1; ++behind)
                    for (const Vert& v : verts) {
                        const int walls = (side < 0 ? -side : side) + behind, order = walls + v.order;
                        if (order == 0 || order > kMostOrder) continue;
                        const double across = spec.naveWide * side - asked.seat;
                        const double along = ahead + 2.0 * srcY * behind;
                        double wallAtten = 1.0;
                        for (int w = 0; w < walls; ++w) wallAtten *= spec.wallFactor;
                        push(across, along, v.rise, wallAtten * v.factor, v.overhead);
                    }
            for (int side : { -1, 1 }) {
                const double across = spec.tranWide * side - asked.seat;
                const double aperture = 0.72;
                push(across, ahead, srcZ - earZ, aperture * spec.wallFactor, 0);
                push(across, ahead, srcZ + earZ, aperture * spec.wallFactor * spec.floorFactor, 0);
                push(across, ahead, 2.0 * spec.crossHigh - srcZ - earZ, aperture * spec.wallFactor * spec.vaultFactor, 1);
            }
            push(-asked.seat, ahead, 2.0 * spec.crossHigh - srcZ - earZ, 1.15 * spec.vaultFactor, 1);
            push(-asked.seat, ahead + 2.0 * srcY, 2.0 * spec.crossHigh - srcZ - earZ, spec.wallFactor * spec.vaultFactor, 1);
            const double crossY = spec.crossAt * spec.naveLong;
            const double pierX = 0.5 * spec.naveWide;
            for (int sx : { -1, 1 }) {
                for (int sy : { -1, 1 }) {
                    const double px = sx * pierX, py = crossY + sy * 0.5 * spec.tranLong;
                    const double dy1 = py - srcY;
                    const double dx2 = asked.seat - px, dy2 = listenerY - py;
                    const double d1 = math::Sqrt(px * px + dy1 * dy1);
                    const double d2 = math::Sqrt(dx2 * dx2 + dy2 * dy2);
                    const double totalHoriz = d1 + d2;
                    const double bearingAcross = (px - asked.seat) * (totalHoriz / math::Max(d2, 0.5));
                    const double pierAtten = 0.35 * spec.wallFactor;
                    push(bearingAcross, math::Sqrt(math::Max(1.0, totalHoriz * totalHoriz - bearingAcross * bearingAcross)),
                         srcZ - earZ, pierAtten, 0);
                }
            }
            return;
        }

        // Churech golden-ratio cruciform geometry with East Chancel choir -> Seated Nave Pews.
        const double listenerY = place.listenerY >= 0.0 ? place.listenerY : (0.45 * spec.naveLong);
        const double srcY = math::Clamp(spec.fromWall + place.forward, 0.5, spec.naveLong - 0.5);
        const double ahead = math::Max(1.0, math::Abs(listenerY - srcY));
        const double direct = math::Sqrt(asked.seat * asked.seat + ahead * ahead + top * top);
        const double crossY = spec.crossAt * spec.naveLong;
        const double crossMinY = crossY - 0.5 * spec.tranLong;
        const double crossMaxY = crossY + 0.5 * spec.tranLong;

        // Slight architectural asymmetry (+/- 0.35..0.55 m) breaks L=R collapse at seat=0 while
        // keeping width=0 bit-exact mono (aside=0 -> near==late, strong==weak).
        const double asymNaveL = 0.5 * spec.naveWide + 0.35;
        const double asymNaveR = 0.5 * spec.naveWide + 0.45;
        const double asymTranL = 0.5 * spec.tranWide + 0.45;
        const double asymTranR = 0.5 * spec.tranWide + 0.55;

        const struct ArchVert { double rise; int order; double factor; double baseWarmth; std::uint8_t overhead; } verts[5] = {
            { srcZ - earZ,                       0, 1.0,                                 0.00, 0 },
            { srcZ + earZ,                       1, spec.floorFactor,                    0.46, 0 },
            { 2.0 * spec.naveHigh - srcZ - earZ, 1, spec.vaultFactor,                    0.12, 1 },
            { 2.0 * spec.naveHigh + srcZ - earZ, 2, spec.floorFactor * spec.vaultFactor, 0.34, 1 },
            { 2.0 * spec.naveHigh - srcZ + earZ, 2, spec.floorFactor * spec.vaultFactor, 0.36, 0 },
        };

        auto pushArch = [&](double across, double along, double rise, double atten, std::uint8_t isOver, double warmth) {
            if (count >= kMostReflections) return;
            const double path = math::Sqrt(across * across + along * along + rise * rise);
            if (!math::IsFinite(path) || path <= direct + 0.05) return;
            const double samples = (path - direct) / kSoundSpeed * sr;
            const double aside = asked.width * across / path, far = aside < 0.0 ? -aside : aside;
            const double maxEarly = static_cast<double>(RingSize(kEarlySize) - kAhead);
            if (!math::IsFinite(samples) || samples < 0.0 || samples + hSpan * far + 0.5 >= maxEarly) return;
            const int near = math::Max(kAhead, static_cast<int>(samples + 0.5));
            const int late = math::Max(kAhead, static_cast<int>(samples + hSpan * far + 0.5));
            if (late >= RingSize(kEarlySize) - kAhead) return;
            double lateTaper = 1.0;
            const double tMs = samples * 1000.0 / sr;
            if (tMs > 160.0) {
                const double u = math::Clamp((tMs - 160.0) / 140.0, 0.0, 1.0);
                lateTaper = 0.25 + 0.75 * 0.5 * (1.0 + math::Cos(math::kPi * u));
            }
            const double level = math::Min(0.95, (spec.refDist + kNearSoft) / (path + kNearSoft)) * atten * lateTaper;
            const auto strong = static_cast<float>(level);
            const auto weak = static_cast<float>(level * (1.0 - 0.65 * far));
            const float airWarm = static_cast<float>(math::Clamp(warmth + (path - direct) / 65.0, 0.0, 0.90));
            reflections[static_cast<std::size_t>(count++)] =
                aside < 0.0 ? Reflection { near, late, strong, weak, airWarm, isOver }
                            : Reflection { late, near, weak, strong, airWarm, isOver };
        };

        // Check whether the 1st-order nave vault ray hits inside the open crossing bay.
        const double tNaveCeil = (spec.naveHigh - srcZ) / math::Max(1.0, 2.0 * spec.naveHigh - srcZ - earZ);
        const double yNaveCeil = srcY + tNaveCeil * (listenerY - srcY);
        const bool naveCeilInCrossing = (yNaveCeil >= crossMinY && yNaveCeil <= crossMaxY);

        // Box 1: Main Nave (side walls gated outside crossing, west wall + east/apse wall, pew floor, nave vault).
        for (int end : { -1, 0, 1 }) {
            const int maxSide = (end == 0) ? 2 : 1;
            for (int side = -maxSide; side <= maxSide; ++side) {
                const double imgX = (side == 0) ? 0.0
                                  : (side == -1) ? (-2.0 * asymNaveL)
                                  : (side == 1)  ? (2.0 * asymNaveR)
                                  : (side < 0 ? -2.0 * (asymNaveL + asymNaveR) : 2.0 * (asymNaveL + asymNaveR));
                const double across = imgX - asked.seat;
                const double along = (end == 0) ? ahead
                                   : (end < 0)  ? (listenerY + srcY)
                                                : math::Max(1.0, 2.0 * spec.naveLong - srcY - listenerY);
                double wallGate = 1.0;
                if (end == 0 && (side == -1 || side == 1)) {
                    const double tWall = (side < 0 ? asymNaveL : asymNaveR) / math::Max(0.5, math::Abs(across));
                    const double yWall = srcY + tWall * (listenerY - srcY);
                    if (yWall >= crossMinY && yWall <= crossMaxY) wallGate = 0.35;
                }
                for (const ArchVert& v : verts) {
                    if (end == 0 && side == 0 && v.order == 1 && v.overhead == 1 && naveCeilInCrossing) continue;
                    const int walls = (side < 0 ? -side : side) + (end < 0 ? -end : end);
                    const int order = walls + v.order;
                    if (order == 0 || order > kMostOrder) continue;
                    const double warm = v.baseWarmth + 0.14 * walls;
                    double wallAtten = 1.0;
                    for (int w = 0; w < walls; ++w) wallAtten *= spec.wallFactor;
                    pushArch(across, along, v.rise, wallGate * wallAtten * v.factor, v.overhead, warm);
                }
            }
        }

        // Box 2A: Transept end walls (using naveHigh ceiling, gated through crossing bay) + transept y-side corners.
        for (int side : { -1, 1 }) {
            const double halfSpan = (side < 0 ? asymTranL : asymTranR);
            const double across = (side < 0 ? -2.0 * asymTranL : 2.0 * asymTranR) - asked.seat;
            const double tBounce = halfSpan / math::Max(0.5, math::Abs(across));
            const double yBounce = srcY + tBounce * (listenerY - srcY);
            const double aperture = 0.72;
            if (yBounce >= crossMinY && yBounce <= crossMaxY) {
                pushArch(across, ahead, srcZ - earZ, aperture * spec.wallFactor, 0, 0.14);
                pushArch(across, ahead, srcZ + earZ, aperture * spec.wallFactor * spec.floorFactor, 0, 0.56);
                pushArch(across, ahead, 2.0 * spec.naveHigh - srcZ - earZ, aperture * spec.wallFactor * spec.vaultFactor, 1, 0.25);
            }
            if (yBounce >= crossMinY - 2.0 && yBounce <= crossMaxY + 2.0) {
                for (double wallY : { crossMinY, crossMaxY }) {
                    const double imgY = 2.0 * wallY - srcY;
                    const double alongCorner = math::Abs(listenerY - imgY);
                    pushArch(across, alongCorner, srcZ - earZ, aperture * spec.wallFactor * spec.wallFactor, 0, 0.28);
                }
            }
        }

        // Box 2B: Taller Crossing Lantern Vault overhead return (replaces nave vault inside crossing bay).
        const double crossRise = 2.0 * spec.crossHigh - srcZ - earZ;
        const double tLantern = (spec.crossHigh - srcZ) / math::Max(1.0, crossRise);
        const double yLantern = srcY + tLantern * (listenerY - srcY);
        if (yLantern >= crossMinY && yLantern <= crossMaxY) {
            pushArch(-asked.seat, ahead, crossRise, 1.15 * spec.vaultFactor, 1, 0.14);
            pushArch(-asked.seat, ahead, 2.0 * spec.crossHigh + srcZ - earZ, spec.floorFactor * spec.vaultFactor, 1, 0.36);
        }

        // Box 2C: Four crossing stone piers (natural column/statue scatter density).
        for (int sx : { -1, 1 }) {
            const double px = sx * 0.5 * spec.naveWide + (sx < 0 ? -0.20 : 0.25);
            for (int sy : { -1, 1 }) {
                const double py = crossY + sy * 0.5 * spec.tranLong;
                const double dy1 = py - srcY;
                const double dx2 = asked.seat - px, dy2 = listenerY - py;
                const double d1 = math::Sqrt(px * px + dy1 * dy1);
                const double d2 = math::Sqrt(dx2 * dx2 + dy2 * dy2);
                const double totalHoriz = d1 + d2;
                const double rawBearing = (px - asked.seat) * (totalHoriz / math::Max(d2, 0.5));
                const double bearingAcross = math::Clamp(rawBearing, -0.99 * totalHoriz, 0.99 * totalHoriz);
                const double pierAlong = math::Sqrt(math::Max(1.0, totalHoriz * totalHoriz - bearingAcross * bearingAcross));
                const double pierAtten = 0.55 * spec.wallFactor;
                pushArch(bearingAcross, pierAlong, srcZ - earZ, pierAtten, 0, 0.22);
            }
        }
    }

    void Hear(std::size_t source, float sound, float diff) {
        const auto at = static_cast<std::size_t>(write & (RingSize(kEarlySize) - 1));
        earlyBuffer[source][at] = sound;
        earlyDiffBuffer[source][at] = diff;
        if (at < kAhead) {
            earlyBuffer[source][at + RingSize(kEarlySize)] = sound;
            earlyDiffBuffer[source][at + RingSize(kEarlySize)] = diff;
        }
        earlyQuiet[source] = sound != 0.0f ? 0 : math::Min(earlyQuiet[source] + 1, RingSize(kEarlySize));
        earlyDiffQuiet[source] = diff != 0.0f ? 0 : math::Min(earlyDiffQuiet[source] + 1, RingSize(kEarlySize));
    }

#if defined(PROTOCODUSDSP_VECTOR_LANES)
    static Float4 Lanes(const std::array<float, kLines>& from, std::size_t i) {
        return math::Float4::Load(from.data() + i).v;
    }
    static void Keep(std::array<float, kLines>& to, std::size_t i, Float4 lanes) {
        math::Float4 { lanes }.Store(to.data() + i);
    }

    template <typename TagFilled, typename TagCubic>
    PROTOCODUSDSP_CHURCH_FORCE_INLINE Float4 LinesGroup(std::size_t g, Float4 drifted, const std::array<float, kLines>& length, float freezeKeep) const {
        const std::size_t i = g << 2;
        const int cap = (g & 2u) ? RingSize(kLongCap) : RingSize(kShortCap);
        const int mask = cap - 1;
        const int wAt = write & mask;
        const Float4 len = Lanes(length, i);
        Float4 read;
        if (freezeKeep <= 0.0f) {
            read = Four(static_cast<float>(wAt)) - len - drifted;
        } else {
            const Float4 rounded = ToFloat(Truncated(len - Four(0.5f)));
            const Float4 effLen = rounded + Four(1.0f - freezeKeep) * (len - rounded + drifted);
            read = Four(static_cast<float>(wAt)) - effLen;
        }
        read += Where(read < Four(0.0f), Four(static_cast<float>(cap)));
        read += Where(read < Four(0.0f), Four(static_cast<float>(cap)));
        const Int4 at = Truncated(read);
        const Float4 between = read - ToFloat(at);
        const Int4 first = at & mask;
        std::int32_t from[4];
        __builtin_memcpy(from, &first, sizeof from);
        const std::size_t laneOff = (g & 1u) << 2;
        const auto& sArr = (g < 4) ? naveShort : tranShort;
        const auto& lArr = (g < 4) ? naveLong : tranLong;

        if constexpr (TagFilled::value && TagCubic::value) {
            const Int4 prevIdx = (at - 1) & mask;
            const Int4 next2Idx = (at + 2) & mask;
            std::int32_t pFrom[4], n2From[4];
            __builtin_memcpy(pFrom, &prevIdx, sizeof pFrom);
            __builtin_memcpy(n2From, &next2Idx, sizeof n2From);
            float ym1A[4], y0A[4], y1A[4], y2A[4];
#if defined(__clang__)
#pragma unroll
#endif
            for (std::size_t lane = 0; lane < 4; ++lane) {
                const float* const buffer = (g & 2u) ? lArr[laneOff + lane].data() : sArr[laneOff + lane].data();
                ym1A[lane] = buffer[pFrom[lane]];
                y0A[lane]  = buffer[from[lane]];
                y1A[lane]  = buffer[from[lane] + 1];
                y2A[lane]  = buffer[n2From[lane]];
            }
            return math::CatmullRom(math::Float4::Load(ym1A), math::Float4::Load(y0A),
                              math::Float4::Load(y1A), math::Float4::Load(y2A),
                              math::Float4 { between }).v;
        }

        float stored[8];
#if defined(__clang__)
#pragma unroll
#endif
        for (std::size_t lane = 0; lane < 4; ++lane) {
            const float* const buffer = (g & 2u) ? lArr[laneOff + lane].data() : sArr[laneOff + lane].data();
            stored[lane] = buffer[from[lane]];
            stored[lane + 4] = buffer[from[lane] + 1];
        }
        if constexpr (!TagFilled::value) {
            const bool filled = (g & 2u) ? longFilled : shortFilled;
            if (!filled) {
                for (int lane = 0; lane < 4; ++lane) {
                    if (from[lane] >= wAt) stored[lane] = 0.0f;
                    if (((from[lane] + 1) & mask) >= wAt) stored[lane + 4] = 0.0f;
                }
            }
        }
        const Float4 older = math::Float4::Load(stored).v;
        const Float4 newer = math::Float4::Load(stored + 4).v;
        return older + between * (newer - older);
    }
#endif

    float Line(std::size_t i, float length, float freezeKeep, bool cubic) const {
        const int cap = LineCap(i);
        const int mask = cap - 1;
        const int wAt = write & mask;
        const bool filled = cap == RingSize(kShortCap) ? shortFilled : longFilled;
        float read;
        if (freezeKeep <= 0.0f) {
            read = static_cast<float>(wAt) - length - offset[i];
        } else {
            const float rounded = static_cast<float>(static_cast<int>(length - 0.5f));
            const float effLen = rounded + (1.0f - freezeKeep) * (length - rounded + offset[i]);
            read = static_cast<float>(wAt) - effLen;
        }
        while (read < 0.0f) read += static_cast<float>(cap);
        const int at = static_cast<int>(read);
        const float between = read - static_cast<float>(at);
        const float* const buffer = LinePtr(i);
        const auto first = static_cast<std::size_t>(at & mask);
        if (filled && cubic) {
            const float ym1 = buffer[(at - 1) & mask];
            const float y0  = buffer[first];
            const float y1  = buffer[first + 1];
            const float y2  = buffer[(at + 2) & mask];
            return math::CatmullRom(ym1, y0, y1, y2, between);
        }
        const float older = filled || static_cast<int>(first) < wAt ? buffer[first] : 0.0f;
        const float newer = filled || ((at + 1) & mask) < wAt ? buffer[first + 1] : 0.0f;
        return older + between * (newer - older);
    }

    void Reflect(const Shape& shape, std::array<std::array<float, kAhead>, 2>& walls,
                 std::array<std::array<float, kAhead>, 2>& wallsWarm,
                 std::array<std::array<float, kAhead>, 2>& over) const {
        const int earlyMask = RingSize(kEarlySize) - 1;
        // During the first RingSize(kEarlySize) samples after O(1) Reset(),
        // only slots [0 .. write - 1] hold fresh samples; unread slots read 0.
        if (!longFilled) {
            walls[0].fill(0.0f);     walls[1].fill(0.0f);
            wallsWarm[0].fill(0.0f); wallsWarm[1].fill(0.0f);
            over[0].fill(0.0f);      over[1].fill(0.0f);
            auto addHorizon = [&](float* dst, float gain, const float* buf, int lag) noexcept {
                const int start = write - lag;
                if (start + kAhead <= 0)
                    return;
                if (start >= 0) {
                    const float* src = buf + (start & earlyMask);
                    for (int k = 0; k < kAhead; ++k) dst[k] += gain * src[k];
                } else {
                    const int firstValid = -start;
                    for (int k = firstValid; k < kAhead; ++k)
                        dst[k] += gain * buf[(start + k) & earlyMask];
                }
            };
            for (std::size_t source = 0; source < kSources; ++source) {
                const int wEnd = shape.wallCount[source];
                const int tEnd = shape.tapCount[source];
                const Reflection* const taps = shape.reflections[source].data();
                if (earlyQuiet[source] < RingSize(kEarlySize)) {
                    const float* const buffer = earlyBuffer[source].data();
                    for (int i = 0; i < wEnd; ++i) {
                        const Reflection& r = taps[i];
                        const float w = r.warmth, b = 1.0f - w;
                        addHorizon(walls[0].data(), b * r.leftGain, buffer, r.left);
                        addHorizon(walls[1].data(), b * r.rightGain, buffer, r.right);
                        if (w != 0.0f) {
                            addHorizon(wallsWarm[0].data(), w * r.leftGain, buffer, r.left);
                            addHorizon(wallsWarm[1].data(), w * r.rightGain, buffer, r.right);
                        }
                    }
                    for (int i = wEnd; i < tEnd; ++i) {
                        const Reflection& r = taps[i];
                        addHorizon(over[0].data(), r.leftGain, buffer, r.left);
                        addHorizon(over[1].data(), r.rightGain, buffer, r.right);
                    }
                }
                if (earlyDiffQuiet[source] < RingSize(kEarlySize)) {
                    const float* const dbuf = earlyDiffBuffer[source].data();
                    const float sideScale = static_cast<float>(0.65 * shape.width);
                    for (int i = 0; i < wEnd; ++i) {
                        const Reflection& r = taps[i];
                        const float w = r.warmth, b = 1.0f - w;
                        const float gl = sideScale * r.leftGain, gr = -sideScale * r.rightGain;
                        addHorizon(walls[0].data(), b * gl, dbuf, r.left);
                        addHorizon(walls[1].data(), b * gr, dbuf, r.right);
                        if (w != 0.0f) {
                            addHorizon(wallsWarm[0].data(), w * gl, dbuf, r.left);
                            addHorizon(wallsWarm[1].data(), w * gr, dbuf, r.right);
                        }
                    }
                    for (int i = wEnd; i < tEnd; ++i) {
                        const Reflection& r = taps[i];
                        addHorizon(over[0].data(), sideScale * r.leftGain, dbuf, r.left);
                        addHorizon(over[1].data(), -sideScale * r.rightGain, dbuf, r.right);
                    }
                }
            }
            return;
        }
#if defined(PROTOCODUSDSP_VECTOR_LANES)
        Float4 l0 = Four(0.0f), l1 = Four(0.0f), l2 = Four(0.0f), l3 = Four(0.0f);
        Float4 r0 = Four(0.0f), r1 = Four(0.0f), r2 = Four(0.0f), r3 = Four(0.0f);
        Float4 wl0 = Four(0.0f), wl1 = Four(0.0f), wl2 = Four(0.0f), wl3 = Four(0.0f);
        Float4 wr0 = Four(0.0f), wr1 = Four(0.0f), wr2 = Four(0.0f), wr3 = Four(0.0f);
        Float4 ol0 = Four(0.0f), ol1 = Four(0.0f), ol2 = Four(0.0f), ol3 = Four(0.0f);
        Float4 or0 = Four(0.0f), or1 = Four(0.0f), or2 = Four(0.0f), or3 = Four(0.0f);
        const bool splitWarm = shape.useArch;
        for (std::size_t source = 0; source < kSources; ++source) {
            const int wEnd = shape.wallCount[source];
            const int tEnd = shape.tapCount[source];
            const Reflection* const taps = shape.reflections[source].data();
            if (earlyQuiet[source] < RingSize(kEarlySize)) {
                const float* const buffer = earlyBuffer[source].data();
                if (splitWarm) {
                    for (int i = 0; i < wEnd; ++i) {
                        const Reflection& r = taps[i];
                        const float* const fl = buffer + ((write - r.left) & (RingSize(kEarlySize) - 1));
                        const float* const fr = buffer + ((write - r.right) & (RingSize(kEarlySize) - 1));
                        const float w = r.warmth, b = 1.0f - w;
                        const float bl = b * r.leftGain, br = b * r.rightGain;
                        const float wl = w * r.leftGain, wr = w * r.rightGain;
                        const Float4 x0 = Load4(fl), x1 = Load4(fl + 4), x2 = Load4(fl + 8), x3 = Load4(fl + 12);
                        const Float4 y0 = Load4(fr), y1 = Load4(fr + 4), y2 = Load4(fr + 8), y3 = Load4(fr + 12);
                        l0 += bl * x0;  l1 += bl * x1;  l2 += bl * x2;  l3 += bl * x3;
                        r0 += br * y0;  r1 += br * y1;  r2 += br * y2;  r3 += br * y3;
                        wl0 += wl * x0; wl1 += wl * x1; wl2 += wl * x2; wl3 += wl * x3;
                        wr0 += wr * y0; wr1 += wr * y1; wr2 += wr * y2; wr3 += wr * y3;
                    }
                } else {
                    for (int i = 0; i < wEnd; ++i) {
                        const Reflection& r = taps[i];
                        const float* const fl = buffer + ((write - r.left) & (RingSize(kEarlySize) - 1));
                        const float* const fr = buffer + ((write - r.right) & (RingSize(kEarlySize) - 1));
                        l0 += r.leftGain * Load4(fl);   l1 += r.leftGain * Load4(fl + 4);
                        l2 += r.leftGain * Load4(fl + 8); l3 += r.leftGain * Load4(fl + 12);
                        r0 += r.rightGain * Load4(fr);  r1 += r.rightGain * Load4(fr + 4);
                        r2 += r.rightGain * Load4(fr + 8); r3 += r.rightGain * Load4(fr + 12);
                    }
                }
                for (int i = wEnd; i < tEnd; ++i) {
                    const Reflection& r = taps[i];
                    const float* const fl = buffer + ((write - r.left) & (RingSize(kEarlySize) - 1));
                    const float* const fr = buffer + ((write - r.right) & (RingSize(kEarlySize) - 1));
                    ol0 += r.leftGain * Load4(fl);      ol1 += r.leftGain * Load4(fl + 4);
                    ol2 += r.leftGain * Load4(fl + 8);  ol3 += r.leftGain * Load4(fl + 12);
                    or0 += r.rightGain * Load4(fr);     or1 += r.rightGain * Load4(fr + 4);
                    or2 += r.rightGain * Load4(fr + 8); or3 += r.rightGain * Load4(fr + 12);
                }
            }
            if (earlyDiffQuiet[source] < RingSize(kEarlySize)) {
                const float* const dbuf = earlyDiffBuffer[source].data();
                const float sideScale = static_cast<float>(0.65 * shape.width);
                if (splitWarm) {
                    for (int i = 0; i < wEnd; ++i) {
                        const Reflection& r = taps[i];
                        const float* const fl = dbuf + ((write - r.left) & (RingSize(kEarlySize) - 1));
                        const float* const fr = dbuf + ((write - r.right) & (RingSize(kEarlySize) - 1));
                        const float w = r.warmth, b = 1.0f - w;
                        const float gl = sideScale * r.leftGain, gr = -sideScale * r.rightGain;
                        const float bl = b * gl, br = b * gr, wl = w * gl, wr = w * gr;
                        const Float4 x0 = Load4(fl), x1 = Load4(fl + 4), x2 = Load4(fl + 8), x3 = Load4(fl + 12);
                        const Float4 y0 = Load4(fr), y1 = Load4(fr + 4), y2 = Load4(fr + 8), y3 = Load4(fr + 12);
                        l0 += bl * x0;  l1 += bl * x1;  l2 += bl * x2;  l3 += bl * x3;
                        r0 += br * y0;  r1 += br * y1;  r2 += br * y2;  r3 += br * y3;
                        wl0 += wl * x0; wl1 += wl * x1; wl2 += wl * x2; wl3 += wl * x3;
                        wr0 += wr * y0; wr1 += wr * y1; wr2 += wr * y2; wr3 += wr * y3;
                    }
                } else {
                    for (int i = 0; i < wEnd; ++i) {
                        const Reflection& r = taps[i];
                        const float* const fl = dbuf + ((write - r.left) & (RingSize(kEarlySize) - 1));
                        const float* const fr = dbuf + ((write - r.right) & (RingSize(kEarlySize) - 1));
                        const float gl = sideScale * r.leftGain, gr = -sideScale * r.rightGain;
                        l0 += gl * Load4(fl);   l1 += gl * Load4(fl + 4);
                        l2 += gl * Load4(fl + 8); l3 += gl * Load4(fl + 12);
                        r0 += gr * Load4(fr);   r1 += gr * Load4(fr + 4);
                        r2 += gr * Load4(fr + 8); r3 += gr * Load4(fr + 12);
                    }
                }
                for (int i = wEnd; i < tEnd; ++i) {
                    const Reflection& r = taps[i];
                    const float* const fl = dbuf + ((write - r.left) & (RingSize(kEarlySize) - 1));
                    const float* const fr = dbuf + ((write - r.right) & (RingSize(kEarlySize) - 1));
                    const float gl = sideScale * r.leftGain, gr = -sideScale * r.rightGain;
                    ol0 += gl * Load4(fl);     ol1 += gl * Load4(fl + 4);
                    ol2 += gl * Load4(fl + 8); ol3 += gl * Load4(fl + 12);
                    or0 += gr * Load4(fr);     or1 += gr * Load4(fr + 4);
                    or2 += gr * Load4(fr + 8); or3 += gr * Load4(fr + 12);
                }
            }
        }
        Store4(walls[0].data(), l0);      Store4(walls[0].data() + 4, l1);
        Store4(walls[0].data() + 8, l2);  Store4(walls[0].data() + 12, l3);
        Store4(walls[1].data(), r0);      Store4(walls[1].data() + 4, r1);
        Store4(walls[1].data() + 8, r2);  Store4(walls[1].data() + 12, r3);
        Store4(wallsWarm[0].data(), wl0); Store4(wallsWarm[0].data() + 4, wl1);
        Store4(wallsWarm[0].data() + 8, wl2); Store4(wallsWarm[0].data() + 12, wl3);
        Store4(wallsWarm[1].data(), wr0); Store4(wallsWarm[1].data() + 4, wr1);
        Store4(wallsWarm[1].data() + 8, wr2); Store4(wallsWarm[1].data() + 12, wr3);
        Store4(over[0].data(), ol0);      Store4(over[0].data() + 4, ol1);
        Store4(over[0].data() + 8, ol2);  Store4(over[0].data() + 12, ol3);
        Store4(over[1].data(), or0);      Store4(over[1].data() + 4, or1);
        Store4(over[1].data() + 8, or2);  Store4(over[1].data() + 12, or3);
#else
        walls[0].fill(0.0f);     walls[1].fill(0.0f);
        wallsWarm[0].fill(0.0f); wallsWarm[1].fill(0.0f);
        over[0].fill(0.0f);      over[1].fill(0.0f);
        for (std::size_t source = 0; source < kSources; ++source) {
            const int wEnd = shape.wallCount[source];
            const int tEnd = shape.tapCount[source];
            const Reflection* const taps = shape.reflections[source].data();
            if (earlyQuiet[source] < RingSize(kEarlySize)) {
                const float* const buffer = earlyBuffer[source].data();
                for (int i = 0; i < wEnd; ++i) {
                    const Reflection& r = taps[i];
                    const float w = r.warmth, b = 1.0f - w;
                    const float* const fl = buffer + ((write - r.left) & (RingSize(kEarlySize) - 1));
                    const float* const fr = buffer + ((write - r.right) & (RingSize(kEarlySize) - 1));
                    Add(walls[0].data(), b * r.leftGain, fl);
                    Add(walls[1].data(), b * r.rightGain, fr);
                    if (w != 0.0f) {
                        Add(wallsWarm[0].data(), w * r.leftGain, fl);
                        Add(wallsWarm[1].data(), w * r.rightGain, fr);
                    }
                }
                for (int i = wEnd; i < tEnd; ++i) {
                    const Reflection& r = taps[i];
                    Add(over[0].data(), r.leftGain, buffer + ((write - r.left) & (RingSize(kEarlySize) - 1)));
                    Add(over[1].data(), r.rightGain, buffer + ((write - r.right) & (RingSize(kEarlySize) - 1)));
                }
            }
            if (earlyDiffQuiet[source] < RingSize(kEarlySize)) {
                const float* const dbuf = earlyDiffBuffer[source].data();
                const float sideScale = static_cast<float>(0.65 * shape.width);
                for (int i = 0; i < wEnd; ++i) {
                    const Reflection& r = taps[i];
                    const float w = r.warmth, b = 1.0f - w;
                    const float gl = sideScale * r.leftGain, gr = -sideScale * r.rightGain;
                    const float* const fl = dbuf + ((write - r.left) & (RingSize(kEarlySize) - 1));
                    const float* const fr = dbuf + ((write - r.right) & (RingSize(kEarlySize) - 1));
                    Add(walls[0].data(), b * gl, fl);
                    Add(walls[1].data(), b * gr, fr);
                    if (w != 0.0f) {
                        Add(wallsWarm[0].data(), w * gl, fl);
                        Add(wallsWarm[1].data(), w * gr, fr);
                    }
                }
                for (int i = wEnd; i < tEnd; ++i) {
                    const Reflection& r = taps[i];
                    Add(over[0].data(), sideScale * r.leftGain, dbuf + ((write - r.left) & (RingSize(kEarlySize) - 1)));
                    Add(over[1].data(), -sideScale * r.rightGain, dbuf + ((write - r.right) & (RingSize(kEarlySize) - 1)));
                }
            }
        }
#endif
    }

#if defined(PROTOCODUSDSP_VECTOR_LANES)
    // Orthonormal 16-point fast Walsh-Hadamard transform using math::Hadamard16.
    PROTOCODUSDSP_CHURCH_FORCE_INLINE static void MixBox(Float4 (&fours)[kLines / 4], std::size_t start) {
        math::Float4 r0 { fours[start + 0] }, r1 { fours[start + 1] }, r2 { fours[start + 2] }, r3 { fours[start + 3] };
        math::Hadamard16(r0, r1, r2, r3);
        fours[start + 0] = r0.v;
        fours[start + 1] = r1.v;
        fours[start + 2] = r2.v;
        fours[start + 3] = r3.v;
    }
#else
    static void Add(float* sum, float gain, const float* from) {
        for (int i = 0; i < kAhead; ++i) sum[i] += gain * from[i];
    }

    static void MixBox(std::array<float, kLines>& v, std::size_t start) {
        math::Float4 r0 = math::Float4::Load(&v[start + 0]);
        math::Float4 r1 = math::Float4::Load(&v[start + 4]);
        math::Float4 r2 = math::Float4::Load(&v[start + 8]);
        math::Float4 r3 = math::Float4::Load(&v[start + 12]);
        math::Hadamard16(r0, r1, r2, r3);
        r0.Store(&v[start + 0]);
        r1.Store(&v[start + 4]);
        r2.Store(&v[start + 8]);
        r3.Store(&v[start + 12]);
    }
#endif

    void Turn() {
        const double apDepth = 0.22 + 0.36 * modDepth;
        const bool freezeActiveNow = freezeMix > 0.0f;
        const bool glideLoss = lossStepsLeft > 0;
        if (glideLoss) --lossStepsLeft;
        double rmsSum = 0.0;
        for (std::size_t i = 0; i < kLines; ++i) {
            const double ai = static_cast<double>(airIn[i]);
            rmsSum += ai * ai;
            const auto next = oscillators::RotateQuadrature(driftCos[i], driftSin[i], turnCos[i], turnSin[i]);
            driftCos[i] = next.cosine;
            driftSin[i] = next.sine;
            offsetStep[i] = (static_cast<float>(driftPeak * driftSin[i]) - offset[i]) * (1.0f / kTurn);
            if (freezeActiveNow) {
                const double apA = static_cast<double>(freezeMix) * apDepth * driftSin[i];
                const double apC = math::Sqrt(math::Max(0.0, 1.0 - apA * apA));
                freezeApA[i] = static_cast<float>(apA);
                freezeApC[i] = static_cast<float>(apC);
            }
            if (glideLoss) {
                for (std::size_t term = 0; term < kLossTerms; ++term) loss[term][i] += 0.25f * (wanted[term][i] - loss[term][i]);
            }
        }
        fdnRmsSq = static_cast<float>(rmsSum / static_cast<double>(kLines));
    }

    // Hot scalar state FIRST so offsets fit in small ARM64/x86 immediate displacements.
    int write = 0, untilTurn = 0, quietFor = 0, storageScale = 1;
    int directAt = 0, directWritten = 0, glidesLeft = 0, lossStepsLeft = 0, freezeCaptureLimit = 7680;
    std::size_t activeShape = 1;
    bool shortFilled = false, longFilled = false, resting = true;
    int earlySidePreDelayLag = kEarlySidePreDelay;
    std::array<int, 3> earlyCommonLag { { 59, 127, 239 } };
    std::array<int, 2> earlySideLag { { 173, 331 } };
    std::array<int, 4> diffuserLagL { { 101, 179, 283, 397 } };
    std::array<int, 4> diffuserLagR { { 109, 193, 293, 419 } };
    std::array<int, kSources> earlyQuiet {}, earlyDiffQuiet {};

    float earlyPole = 0.0f, earlyWarmPole = 0.0f, latePole = 0.0f, sideBassPole = 0.0f;
    float sideScatPole = 0.0f, overShelfPole = 0.0f, freezeTiltPole = 0.0f, coupApCoeff = 0.0f;
    float stEarlyL = 0.0f, stEarlyR = 0.0f, stEarlyWarmL = 0.0f, stEarlyWarmR = 0.0f;
    float stOverL = 0.0f, stOverR = 0.0f, stMidLow = 0.0f, stLateL = 0.0f, stLateR = 0.0f;
    float stMidBass = 0.0f, stSideBass = 0.0f, stFreezeL = 0.0f, stFreezeR = 0.0f;
    float widthGlide = 1.0f / 480.0f;
    float lateMid = 0.7071f, lateSide = 0.7071f, lateMidAsked = 0.7071f, lateSideAsked = 0.7071f;
    float lateInWidth = 1.0f, lateInWidthAsked = 1.0f;
    float midBassBoost = 0.0f, midBassBoostAsked = 0.0f;
    float earlyMidShelf = 0.0f, earlyMidShelfAsked = 0.0f;
    float earlySideNat = 1.0f, earlySideNatAsked = 1.0f;
    float earlySideScat = 0.0f, earlySideScatAsked = 0.0f;
    float earlyScat = 0.50f, earlyScatAsked = 0.50f;
    float earlyScale = 1.0f, earlyScaleAsked = 1.0f, lateScale = 1.0f, lateScaleAsked = 1.0f;
    float elevation = 0.0f, elevationAsked = 0.0f;
    float coupCos = 1.0f, coupSin = 0.0f, coupCosAsked = 1.0f, coupSinAsked = 0.0f;
    float naveFeed = 1.08f, tranFeed = 0.90f, naveFeedAsked = 1.08f, tranFeedAsked = 0.90f;
    float driftPeak = static_cast<float>(kDriftSamples);
    float fade = 1.0f, fadeStep = 1.0f / kFadeSamples;
    float freezeMix = 0.0f, freezeStep = 1.0f / 1920.0f, fdnRmsSq = 0.0f;
    bool freezeAsked = false, freezeLatched = false;
    int freezeCaptureCount = 0;

    std::array<std::array<float, kLines>, kLossTerms> loss {}, wanted {};
    std::array<float, kLines> airIn {}, airOut {}, shelfOut {}, freezeApState {}, freezeApA {}, freezeApC {};
    std::array<float, kLines> coupApV {}, offset {}, offsetStep {};
    std::array<double, kLines> driftCos {}, driftSin {}, turnCos {}, turnSin {};

    std::array<std::array<std::array<float, kAhead>, 2>, 2> reflected {}, reflectedWarm {}, overhead {};
    std::array<std::array<std::array<float, kEarlyDiffSize * MaximumRateMultiple>, 3>, 2> earlyCommonBuf {};
    std::array<std::array<float, kEarlyDiffSize * MaximumRateMultiple>, 2> earlySideBuf {};
    std::array<float, kEarlyDiffSize * MaximumRateMultiple> earlySidePreBuf {};
    std::array<std::array<std::array<float, kDiffuserSize * MaximumRateMultiple>, 4>, 2> diffuserBuffer {};
    std::array<std::array<float, kDirectSize>, 2> directBuffer {};

    double lateM0Asked = 0.7071067811865476, lateS0Asked = 0.7071067811865476;
    std::array<Place, kSources> places {};
    std::array<Shape, 2> shapes {};
    Asked asked {};
    int architecture = kArchChurch;
    bool useArchScale = false;
    bool designValid = false, lastDesignUseArch = false;
    int lastDesignArch = -1;
    double lastDesignRt60 = 0.0, lastDesignBass = 0.0, lastDesignTreble = 0.0;
    double lastDesignSize = 0.0, lastDesignMod = -1.0, lastDesignSr = 0.0;
    std::uint32_t placesRev = 0;
    double sampleRate = kReferenceRate, rateRatio = 1.0, modDepth = 0.25, headSpan = kHeadSamples;

    // Large delay buffers placed last. The 48 kHz FDN uses 1.50 MiB; the 192 kHz grid uses 6 MiB.
    std::array<std::array<float, kShortCap * MaximumRateMultiple + 1>, 8> naveShort {}, tranShort {};
    std::array<std::array<float, kLongCap * MaximumRateMultiple + 1>, 8> naveLong {}, tranLong {};
    std::array<std::array<float, kEarlySize * MaximumRateMultiple + kAhead>, kSources> earlyBuffer {}, earlyDiffBuffer {};
};

// Full host-rate processor, or the compact specialization for engines that
// convert their input to a grid at or below 48 kHz before reverberation.
using Church = ChurchNetwork<4>;
using Church48k = ChurchNetwork<1>;

} // namespace protocodus::dsp::reverbs

#undef PROTOCODUSDSP_CHURCH_ALWAYS_INLINE
#undef PROTOCODUSDSP_CHURCH_FORCE_INLINE
