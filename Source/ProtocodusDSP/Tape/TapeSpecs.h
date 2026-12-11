#pragma once

// What a tape machine is set to and built from, with no state and no audio
// code: the enums, Parameters, the formulation, machine, iron and emphasis
// tables, the quality plan (which engine, solver, oversampling factor and
// filter lengths a setting resolves to), and the curves that map each macro
// control onto its physical quantity. Docs/TAPE_MODEL.md is the specification.
//
// The five machines are generic archetypes. They carry no maker's name and
// are not claimed to match a unit.
//
// Every constant is tagged where it is written: [spec] a standard's or
// maker's document, [reported] a published measurement or fit, [sibling] a
// related part's documented value, [estimate] an engineering judgement with
// its reasoning. The equalisation time constants were checked against the
// table in IASA TC-04 (2nd ed.), 5.4.10 "Replay equalisation"; a value that
// could not be checked against a source is an estimate.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"

#include <cstdint>

namespace protocodus::dsp::tape {

// Products store these as integers: an enumerator keeps its value for good,
// and new ones are appended.

enum class SignalPath
{
    Thru = 0,
    Input,
    Sync,
    Repro
};

enum class EngineMode
{
    Physical = 0,
    Behavioral
};

// Ips3_75 was appended, so the enumerators are not in speed order: compare
// SpeedMetresPerSecond, never the enumerators.
enum class TapeSpeed
{
    Ips7_5 = 0,
    Ips15,
    Ips30,
    Ips3_75
};

// Reference fluxivity grades in nWb/m at operating level.
enum class TapeFormulation
{
    Flux185 = 0, // Vintage low-output formulation
    Flux250,     // Classic medium-high-output studio formulation
    Flux355,     // High-output modern formulation
    Flux510,     // Ultra-high-output mastering formulation
    Flux400,     // Classic +3 dB medium-output studio formulation (406 archetype)
    Flux468      // European broadcast & archival formulation (SM468 archetype)
};

// Equalisation time-constant standards (GetEmphasisSpec has the table).
enum class EmphasisStandard
{
    Nab = 0,
    Iec1,
    Iec2
};

enum class MachineModel
{
    Swiss24 = 0, // 2 in, 24 track, transformer coupled: 0.27.1's voicing
    Classic60s,  // 1/2 in, 4 track, 1960s discrete/tube electronics
    MasterHalf,  // 1/2 in, 2 track mastering, transformerless
    OpAmp24,     // 2 in, 24 track, op-amp electronics, transformerless
    Broadcast,   // 1/4 in, 2 track
    SwissMaster, // 1/2 in, 2 track Swiss discrete-transformer mastering deck
    Tube351,     // 1/4 in, 2 track vintage class-A all-tube mastering deck
    ConsumerReel,// 1/4 in, 4 track vintage domestic reel-to-reel deck
    OxideBus     // 1/2 in, 2 track punchy forward tracking / mix-bus deck
};

enum class QualityMode
{
    Eco = 0,
    Studio,
    Master
};

enum class StereoMode
{
    TrueStereo = 0, // lanes are left and right, with component spread
    Linked,         // lanes are left and right, identical components
    MidSide         // lanes are mid and side
};

enum class HysteresisSolver
{
    Auto = 0, // Nr4 in Studio, Nr8 in Master
    Rk2,
    Rk4,
    Nr4,
    Nr8
};

enum class AmpTopology
{
    DiscreteTransformer = 0,
    VintageTubeClassA,
    CleanOpAmp
};

// [spec] 3.75, 7.5, 15 and 30 in/s, at 1 in = 25.4 mm exactly.
constexpr double SpeedMetresPerSecond(TapeSpeed speed) noexcept
{
    switch (speed)
    {
        case TapeSpeed::Ips3_75: return 0.09525;
        case TapeSpeed::Ips7_5:  return 0.1905;
        case TapeSpeed::Ips15:   return 0.381;
        case TapeSpeed::Ips30:   return 0.762;
    }
    return 0.381;
}

// The first 26 fields are 0.27.1's, in its order, with its defaults.
struct Parameters
{
    SignalPath       path               = SignalPath::Repro;
    EngineMode       engine             = EngineMode::Physical;
    TapeSpeed        speed              = TapeSpeed::Ips15;
    TapeFormulation  formulation        = TapeFormulation::Flux250;
    EmphasisStandard emphasis           = EmphasisStandard::Nab;

    double           calibrationLevelDb = 6.0;   // +3, +6, +7.5, +9 dB relative to 0 VU = -18 dBFS
    double           inputDb            = 0.0;   // [-18, +24] dB, the line level into the machine
    double           outputDb           = 0.0;   // [-24, +18] dB
    bool             linkIo             = true;

    double           flux               = 0.35;  // [0, 1] tape drive macro (FluxDriveDb)
    double           bias               = 0.0;   // [-1, +1], 0 = nominal AC bias
    bool             autoCal            = true;  // realign the playback equaliser to the speed, tape and head
    double           hfRecordTrim       = 5.0;   // [0, 10], 5 = 0 dB
    double           syncLfTrim         = 5.0;   // [0, 10], 5 = 0 dB
    double           syncHfTrim         = 5.0;   // [0, 10], 5 = 0 dB
    double           reproLfTrim        = 5.0;   // [0, 10], 5 = 0 dB
    double           reproHfTrim        = 5.0;   // [0, 10], 5 = 0 dB

    bool             noiseEnabled       = true;
    double           hissDb             = 0.0;   // Trim around formulation hiss floor
    double           modulationNoiseDb  = 0.0;   // Trim around signal-dependent asperity noise
    double           humDb              = -12.0; // Trim around mains hum floor
    double           mainsHz            = 60.0;  // 50 or 60 Hz

    double           wowFlutterDepth    = 0.12;  // [0, 1] master depth of all transport modulation (WowFlutterMultiplier)
    double           amFlutterDepth     = 0.08;  // [0, 1] (AmFlutterPeak)
    double           stereoDeviation    = 0.35;  // [0, 1] analog tolerance spread between the lanes
    double           crosstalkDb        = -58.0; // [-120, -35] dB adjacent-track HF bleed

    // 0.28.0
    MachineModel     machine            = MachineModel::Swiss24;
    QualityMode      quality            = QualityMode::Studio;
    HysteresisSolver solver             = HysteresisSolver::Auto;
    StereoMode       stereo             = StereoMode::TrueStereo;
    double           mix                = 1.0;   // [0, 1] wet against the latency-aligned dry input
    double           transformerDrive   = 0.5;   // [0, 1], 0.5 = the machine's nominal core level; no effect without iron
    double           tiltDb             = 0.0;   // [-6, +6] pre-tilt high-band gain; the post-tilt is its reciprocal
    double           tiltPivotHz        = 800.0; // [200, 3000]
    double           compression        = 0.0;   // [0, 1], 0 = off
    double           compressionAttackMs  = 5.0;   // [0.1, 50]
    double           compressionReleaseMs = 200.0; // [20, 2000]
    double           wowFlutterBalance  = 0.0;   // [-1, +1]: -1 wow only, +1 flutter only
    double           scrapeDepth        = 0.5;   // [0, 1], 0.5 = the machine's nominal scrape, scaled by wowFlutterDepth
    double           azimuthDegrees     = 0.0;   // [-1, +1] degrees of head tilt
    double           headSpacingMicrons = 0.0;   // [0, 20] spacing added to the machine's nominal
    double           headGapMicrons     = 0.0;   // 0 = the machine's head for the path, else [0.5, 25]
    double           coatingMicrons     = 0.0;   // 0 = the formulation's coating, else [1, 30]
    double           age                = 0.0;   // [0, 1], 0 = off: dropouts, static spacing, hiss
    double           chew               = 0.0;   // [0, 1], 0 = off: long dropouts across both tracks
    bool             transportRun       = true;  // false engages the brake
    double           stopSeconds        = 0.6;   // [0.05, 4], capped by the brake buffer
    double           startSeconds       = 0.35;  // [0.05, 4]
    double           varispeed          = 1.0;   // [0.5, 1.5] continuous capstan speed multiplier
    std::uint64_t    seed               = 0;     // 0 = the fixed seeds of 0.27.1
};

inline bool ParametersEqual(const Parameters& a, const Parameters& b) noexcept
{
    return a.path == b.path
        && a.engine == b.engine
        && a.speed == b.speed
        && a.formulation == b.formulation
        && a.emphasis == b.emphasis
        && a.calibrationLevelDb == b.calibrationLevelDb
        && a.inputDb == b.inputDb
        && a.outputDb == b.outputDb
        && a.linkIo == b.linkIo
        && a.flux == b.flux
        && a.bias == b.bias
        && a.autoCal == b.autoCal
        && a.hfRecordTrim == b.hfRecordTrim
        && a.syncLfTrim == b.syncLfTrim
        && a.syncHfTrim == b.syncHfTrim
        && a.reproLfTrim == b.reproLfTrim
        && a.reproHfTrim == b.reproHfTrim
        && a.noiseEnabled == b.noiseEnabled
        && a.hissDb == b.hissDb
        && a.modulationNoiseDb == b.modulationNoiseDb
        && a.humDb == b.humDb
        && a.mainsHz == b.mainsHz
        && a.wowFlutterDepth == b.wowFlutterDepth
        && a.amFlutterDepth == b.amFlutterDepth
        && a.stereoDeviation == b.stereoDeviation
        && a.crosstalkDb == b.crosstalkDb
        && a.machine == b.machine
        && a.quality == b.quality
        && a.solver == b.solver
        && a.stereo == b.stereo
        && a.mix == b.mix
        && a.transformerDrive == b.transformerDrive
        && a.tiltDb == b.tiltDb
        && a.tiltPivotHz == b.tiltPivotHz
        && a.compression == b.compression
        && a.compressionAttackMs == b.compressionAttackMs
        && a.compressionReleaseMs == b.compressionReleaseMs
        && a.wowFlutterBalance == b.wowFlutterBalance
        && a.scrapeDepth == b.scrapeDepth
        && a.azimuthDegrees == b.azimuthDegrees
        && a.headSpacingMicrons == b.headSpacingMicrons
        && a.headGapMicrons == b.headGapMicrons
        && a.coatingMicrons == b.coatingMicrons
        && a.age == b.age
        && a.chew == b.chew
        && a.transportRun == b.transportRun
        && a.stopSeconds == b.stopSeconds
        && a.startSeconds == b.startSeconds
        && a.varispeed == b.varispeed
        && a.seed == b.seed;
}

// The record signal's level in the oxide's field units: it puts the 3 % MOL
// at 1 kHz, 15 in/s, where the formulations' sheets have it over 0 VU
// (-18 dBFS), given their M_s and a below. [fit] Re-pinned in 0.32.0 for the
// sheared curve (kOxideDemagnetising) so each MOL stays where 0.31.1 had it
// (T88). Standalone JilesAthertonCore keeps 2.8, as its unit tests expect.
constexpr double kCalibratedOxideDriveScale = 3.402;

// The coating's demagnetising field, N M_s / a in the Langevin curve's
// units: TapeMachine's oxide sees H - N M, a negative mean-field alpha.
// With AC bias the recording follows the anhysteretic curve, and the
// coating's own field shears that curve: nearly straight to most of the way
// up, then a short knee, which is the shape a tape's distortion against
// level has. [fit to spec] 20, with FormulationSpec::coercivityK four times
// 0.31.1's, is the least-squares fit to RMG SM 468's sheet at 38 cm/s
// (third harmonic 0.12 % at the reference level, 0.28 % 4 dB above it, 1 %
// 3.5 dB under the 3 % MOL, about 10 % 2.6 dB over it): 1.7 dB rms over the
// sheet's ten points, where 0.31.1's weak positive coupling was 5.2 dB off
// (twice the distortion at the reference level and 4.4 dB from 1 % to 3 %).
constexpr double kOxideDemagnetising = 20.0;

// The 3 % MOL at 1 kHz against speed, dB re 15 in/s. [spec] RMG SM 468:
// 12.0, 12.0 and 7.5 dB over 320 nWb/m at 76, 38 and 19 cm/s, each at its
// own recommended bias. [estimate] 9.5 cm/s takes the same step again; no
// studio tape's sheet gives it.
constexpr double SpeedMolDb(TapeSpeed speed) noexcept
{
    return speed == TapeSpeed::Ips7_5 ? -4.5 : (speed == TapeSpeed::Ips3_75 ? -9.0 : 0.0);
}

struct FormulationSpec
{
    double saturationMs;
    double anhystereticA;
    double coercivityK;
    double reversibilityC;
    double hfClipThreshold;
    double polyC3;
    double polyC5;
    double hissOffsetDb;
    double coatingThicknessM = 14.0e-6;
    double referenceFluxNWbM = 250.0;
    double overbiasDrop15IpsDb = 2.5; // 10 kHz output drop at bias = +1, 15 in/s
    double solCorner15IpsHz = 19000.0; // idle HF self-erasure corner at 15 in/s
    double solSensitivity = 0.90;      // HF-weighted envelope slope
};

// Formulation archetypes after published tape data sheets (3M/Scotch 250 /
// 185 nWb class, Ampex 456 / 250 nWb class, Quantegy GP9 / 355 nWb class,
// RTM SM900 / 510 nWb class, Ampex 406 and RMG SM 468), by clean-room
// black-box fit:
// - Coating thickness: [spec] 12.7 um, 14.0 um, 16.0 um, 17.5 um, 13.5 um
//   and 14.5 um.
// - MOL @ 1 kHz (3% THD, 15 in/s NAB): +7.3, +10.0, +11.9, +13.8, +8.6 and
//   +11.5 dB VU (T88, T89). [spec] The 468's is 1.5 dB over the 456's: their
//   sheets give 12.0 dB over 320 nWb/m and 12.3 dB over 250 nWb/m (260 as
//   the 468's sheet measures flux).
// - saturationMs and anhystereticA: [fit, 0.32.0] re-pinned for the sheared
//   curve (kOxideDemagnetising) to hold those MOLs. coercivityK: [fit to
//   spec] four times 0.31.1's on every formulation, from the SM 468 sheet's
//   knee (see kOxideDemagnetising); no other sheet here gives a knee, so the
//   others take the 468's shape [sibling].
// - 10 kHz overbias drop (bias = +1 re 0, 15 in/s): 2.0, 2.5, 3.5, 4.0 dB.
// - solSensitivity: [fit to spec] on the 468, the SM 468 sheet's treble
//   ceilings at 7.5, 15 and 30 in/s (T91: each within 1 dB); the others keep
//   0.31.1's ratios to it [sibling], which puts every formulation's 10 kHz
//   ceiling within 0.5 dB of its own MOL3 at 15 in/s.
// - hfClipThreshold (the Behavioral engine's HF ceiling): [fit] to the
//   Jiles-Atherton engine's treble ceilings (BehavioralSaturator::HfCeiling).
constexpr FormulationSpec GetFormulationSpec(TapeFormulation f) noexcept
{
    switch (f)
    {
        case TapeFormulation::Flux185: return { 0.790, 0.3623, 0.96, 0.72, 0.569, 0.00, 0.00, +3.0, 12.7e-6, 185.0, 1.06, 18500.0, 1.29 };
        case TapeFormulation::Flux250: return { 1.00, 0.4800, 0.88, 0.75, 0.860, 0.12, 0.00,  0.0, 14.0e-6, 250.0, 1.88, 21000.0, 0.89 };
        case TapeFormulation::Flux355: return { 1.224, 0.5858, 0.80, 0.80, 1.221, 0.20, 0.04, -2.0, 16.0e-6, 355.0, 3.05, 23000.0, 0.65 };
        case TapeFormulation::Flux510: return { 1.508, 0.7604, 0.72, 0.84, 1.780, 0.28, 0.06, -3.5, 17.5e-6, 510.0, 3.66, 25500.0, 0.48 };
        case TapeFormulation::Flux400: return { 0.883, 0.4128, 0.92, 0.74, 0.689, 0.06, 0.00, +1.2, 13.5e-6, 220.0, 1.48, 19800.0, 1.09 };
        case TapeFormulation::Flux468: return { 1.200, 0.5689, 1.00, 0.77, 1.072, 0.14, 0.01, -1.0, 14.5e-6, 250.0, 2.25, 22200.0, 0.77 };
    }
    return GetFormulationSpec(TapeFormulation::Flux250);
}

// A coupling transformer's magnetising branch (TapeHysteresis.h, IronPair) and winding silk.
struct IronSpec
{
    bool   present;
    double cornerHz;     // small-signal high-pass corner, R_source / (2 pi L_0)
    double kneeVuAt30Hz; // level, dB re 0 VU, at which a 30 Hz sine reaches normalised flux 1
    double cubic;        // beta in g(u) = u + beta u^3, the inverse B-H curve
    double offset;       // u_0: standing magnetisation, which gives the even harmonics
    double hfSilkHz = 0.0; // winding/eddy high-shelf corner (0 = off)
    double hfSilkDb = 0.0; // winding/eddy HF contour in dB (0 = off)
};

struct MachineSpec
{
    // Format and heads.
    double trackWidthM, trackPitchM;
    double reproGapM, syncGapM, nominalSpacingM;
    double bumpWavelengthM, bumpGainDb, bumpQ, dipGainDb, dipQ;
    // Iron.
    IronSpec inputIron, outputIron;
    // Electronics: record amplifier, repro amplifier.
    double recThreshold, recAsymmetry, recWet, recClip;
    double reproThreshold, reproAsymmetry, reproWetBase, reproWetPerFlux;
    // Transport: speed deviation as a fraction, at 15 in/s.
    double wowSigma, reelDeviation, capstanDeviation, rollerDeviation, flutterSigma;
    double reelRadiusM, capstanDiameterM, rollerDiameterM;
    double scrapeHz, scrapeQ, scrapeSigmaSeconds, weaveSigmaRadians;
    // Noise.
    double electronicsNoiseDb, humOffsetDb, hum2, hum3, hum4;
    // Amplifier circuit topology and bandwidth.
    AmpTopology ampTopology = AmpTopology::DiscreteTransformer;
    double ampBandwidthHz = 42000.0;
};

namespace detail {

// [estimate] The cubic term of a tangent-like inverse magnetisation curve:
// with a 5 Hz corner it puts 1.4 % third harmonic on a 30 Hz sine at the
// knee, the order a line transformer's data sheet quotes at its rated level.
constexpr double kIronCubic = 1.0 / 3.0;

constexpr double kArcMinute = 2.908882086657216e-4; // radians: pi / (180 * 60)

constexpr IronSpec Iron(double cornerHz, double kneeVu, double offset,
                        double hfSilkHz = 0.0, double hfSilkDb = 0.0) noexcept
{
    return { true, cornerHz, kneeVu, kIronCubic, offset, hfSilkHz, hfSilkDb };
}

constexpr IronSpec NoIron() noexcept { return { false, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 }; }

} // namespace detail

// Every figure is an [estimate] unless its group says otherwise; none was
// tuned by ear against a product. Reasoning by group:
// - Track width and pitch: the order of each tape format's tracks. A 2 in
//   24 track head is quoted between 0.037 and 0.043 in wide on 0.084 in
//   centres, a 1/2 in 4 track at 0.070 in, a 1/4 in 2 track between 0.075
//   and 0.082 in. The sources disagree, so these are not specifications.
// - Gaps: repro gaps of 100 to 200 microinches, record (sync) gaps of a
//   quarter to half a mil.
// - Spacing: a lapped head and clean tape sit a fraction of a micron apart.
// - Head bump: a wider pole face lowers the bump. Four machines' wavelengths
//   (and Swiss24's gain) are set, with the Q, the dip and the rolloff ratio
//   of HeadBump as they were, so that the whole machine's bass re 1 kHz
//   meets a document (T92):
//     Swiss24     +1.5 dB at 100 Hz and -2.5 dB at 40 Hz at 30 in/s
//                 [reported, sibling: J. Endino's measured Studer A80 Mk II
//                 24 track, endino.com/graphs; the same maker's 2 in head
//                 one generation earlier]
//     OpAmp24     -1 dB at 40 Hz at 30 in/s [reported: Endino's Otari
//                 MTR-90 24 track "aligned in customary manner"]
//     Tube351     inside +/-2 dB from 30 Hz at 15 in/s [spec: Ampex 351
//                 manual, October 1959], set 1.5 dB down at 30 Hz
//     Classic60s  inside +/-2 dB from 30 Hz at 15 in/s [spec: Ampex AG-440B,
//                 Professional Audio Catalog 1970], set 1.5 dB down at 30 Hz
//   Before 0.33.0 they were 5.6, 5.0, 6.2 and 6.9 mm, which put Swiss24 and
//   OpAmp24 3.5 and 4 dB down at 40 Hz at 30 in/s and the two Ampex-like
//   decks 2.5 and 2.0 dB down at 30 Hz. The other five are estimates.
// - Iron: a good line transformer reaches about 1 % distortion at 20 to
//   30 Hz near +20 dBu, 16 dB over a 0 VU of +4 dBu, which places the better
//   knees; the 1960s archetype has smaller cores and more standing
//   magnetisation.
// - Electronics: Swiss24's rows are 0.27.1's constants. Op-amp stages are
//   symmetrical (odd harmonics only) with a high, harder ceiling. The
//   asymmetry of the two VintageTubeClassA decks (Classic60s, Tube351) sets
//   their second harmonic, which the makers' documents bound: "less than
//   0.4 %" of a 500 Hz tone at peak record level, where the third reaches
//   3 % [spec, sibling: Ampex Professional Audio Catalog 1970, MM-800, the
//   same family's electronics], and "negligible; measured distortion is
//   predominately third order" [spec: Ampex 351 manual, October 1959,
//   p. 2-6]. It is linear in the asymmetry; these give 0.17 and 0.19 %
//   there, half the limit [estimate of where under it: at the limit Tube351's
//   second harmonic at 0 VU would be half its third, which is not
//   negligible; here it is a quarter].
//   Before 0.33.0 they were 0.42/-0.32 and 0.48/-0.38: 1.2 and 1.3 %.
//   Their amplifier bandwidths (50 and 36 kHz; 30 and 28 until 0.33.0) are
//   as low as keeps the whole machine inside the same documents' +/-2 dB:
//   to 18 kHz at 15 in/s for Classic60s, to 15 kHz for Tube351 (T92).
// - Transport: professional machines are specified at 0.02 to 0.04 %
//   weighted peak wow and flutter at 15 in/s, older or smaller ones at 0.06
//   to 0.1 %; each machine's rows sum to that order. Swiss24's reel radius
//   and roller diameter give 0.27.1's 0.55 and 3.80 Hz at 15 in/s within
//   10 %. A large servo capstan gives MasterHalf the lowest figures.
// - Noise: 0.27.1's hum weights are Swiss24's 2nd and 4th; the 3rd is new.
constexpr MachineSpec GetMachineSpec(MachineModel model) noexcept
{
    MachineSpec m {};
    switch (model)
    {
        case MachineModel::Classic60s:
            m.trackWidthM = 1.78e-3;  m.trackPitchM = 3.30e-3;
            m.reproGapM = 4.5e-6;     m.syncGapM = 11.0e-6;   m.nominalSpacingM = 0.50e-6;
            m.bumpWavelengthM = 8.0e-3; m.bumpGainDb = 2.2;   m.bumpQ = 1.2;
            m.dipGainDb = -0.8;       m.dipQ = 1.6;
            m.inputIron = detail::Iron(8.0, 12.0, 0.05, 15000.0, -0.45);
            m.outputIron = detail::Iron(11.0, 10.5, 0.05, 15000.0, -0.45);
            m.recThreshold = 0.72;    m.recAsymmetry = 0.063; m.recWet = 0.10;  m.recClip = 1.35;
            m.reproThreshold = 0.85;  m.reproAsymmetry = -0.048; m.reproWetBase = 0.06; m.reproWetPerFlux = 0.07;
            m.wowSigma = 0.043e-2;    m.reelDeviation = 0.026e-2; m.capstanDeviation = 0.030e-2;
            m.rollerDeviation = 0.022e-2; m.flutterSigma = 0.022e-2;
            m.reelRadiusM = 0.090;    m.capstanDiameterM = 0.0127; m.rollerDiameterM = 0.038;
            m.scrapeHz = 3000.0;      m.scrapeQ = 4.0;        m.scrapeSigmaSeconds = 120.0e-9;
            m.weaveSigmaRadians = 1.5 * detail::kArcMinute;
            m.electronicsNoiseDb = 4.0; m.humOffsetDb = 6.0;  m.hum2 = 0.50; m.hum3 = 0.25; m.hum4 = 0.15;
            m.ampTopology = AmpTopology::VintageTubeClassA;
            m.ampBandwidthHz = 50000.0;
            return m;
        case MachineModel::MasterHalf:
            m.trackWidthM = 5.0e-3;   m.trackPitchM = 7.0e-3;
            m.reproGapM = 2.5e-6;     m.syncGapM = 6.0e-6;    m.nominalSpacingM = 0.22e-6;
            m.bumpWavelengthM = 9.5e-3; m.bumpGainDb = 1.2;   m.bumpQ = 1.3;
            m.dipGainDb = -0.4;       m.dipQ = 1.6;
            m.inputIron = detail::NoIron();
            m.outputIron = detail::NoIron();
            m.recThreshold = 1.15;    m.recAsymmetry = 0.0;   m.recWet = 0.0;   m.recClip = 1.85;
            m.reproThreshold = 1.25;  m.reproAsymmetry = 0.0; m.reproWetBase = 0.0; m.reproWetPerFlux = 0.0;
            m.wowSigma = 0.015e-2;    m.reelDeviation = 0.007e-2; m.capstanDeviation = 0.014e-2;
            m.rollerDeviation = 0.007e-2; m.flutterSigma = 0.011e-2;
            m.reelRadiusM = 0.100;    m.capstanDiameterM = 0.050; m.rollerDiameterM = 0.060;
            m.scrapeHz = 5200.0;      m.scrapeQ = 8.0;        m.scrapeSigmaSeconds = 20.0e-9;
            m.weaveSigmaRadians = 0.3 * detail::kArcMinute;
            m.electronicsNoiseDb = -2.0; m.humOffsetDb = -6.0; m.hum2 = 0.30; m.hum3 = 0.08; m.hum4 = 0.10;
            m.ampTopology = AmpTopology::CleanOpAmp;
            m.ampBandwidthHz = 60000.0;
            return m;
        case MachineModel::OpAmp24:
            m.trackWidthM = 1.09e-3;  m.trackPitchM = 2.13e-3;
            m.reproGapM = 2.8e-6;     m.syncGapM = 7.0e-6;    m.nominalSpacingM = 0.32e-6;
            m.bumpWavelengthM = 11.2e-3; m.bumpGainDb = 1.4;  m.bumpQ = 1.5;
            m.dipGainDb = -0.4;       m.dipQ = 1.7;
            m.inputIron = detail::NoIron();
            m.outputIron = detail::NoIron();
            m.recThreshold = 1.25;    m.recAsymmetry = 0.0;   m.recWet = 0.0;   m.recClip = 1.95;
            m.reproThreshold = 1.35;  m.reproAsymmetry = 0.0; m.reproWetBase = 0.0; m.reproWetPerFlux = 0.0;
            m.wowSigma = 0.025e-2;    m.reelDeviation = 0.012e-2; m.capstanDeviation = 0.025e-2;
            m.rollerDeviation = 0.015e-2; m.flutterSigma = 0.018e-2;
            m.reelRadiusM = 0.100;    m.capstanDiameterM = 0.0095; m.rollerDiameterM = 0.030;
            m.scrapeHz = 4200.0;      m.scrapeQ = 6.0;        m.scrapeSigmaSeconds = 50.0e-9;
            m.weaveSigmaRadians = 0.6 * detail::kArcMinute;
            m.electronicsNoiseDb = -1.0; m.humOffsetDb = -4.0; m.hum2 = 0.30; m.hum3 = 0.05; m.hum4 = 0.10;
            m.ampTopology = AmpTopology::CleanOpAmp;
            m.ampBandwidthHz = 52000.0;
            return m;
        case MachineModel::Broadcast:
            m.trackWidthM = 2.1e-3;   m.trackPitchM = 4.2e-3;
            m.reproGapM = 3.2e-6;     m.syncGapM = 7.5e-6;    m.nominalSpacingM = 0.45e-6;
            m.bumpWavelengthM = 6.35e-3; m.bumpGainDb = 1.9;  m.bumpQ = 1.4;
            m.dipGainDb = -0.6;       m.dipQ = 1.7;
            m.inputIron = detail::Iron(6.0, 15.0, 0.04, 16500.0, -0.35);
            m.outputIron = detail::Iron(9.0, 13.5, 0.04, 16500.0, -0.35);
            m.recThreshold = 0.88;    m.recAsymmetry = 0.18;  m.recWet = 0.022; m.recClip = 1.65;
            m.reproThreshold = 0.98;  m.reproAsymmetry = -0.14; m.reproWetBase = 0.014; m.reproWetPerFlux = 0.020;
            m.wowSigma = 0.048e-2;    m.reelDeviation = 0.024e-2; m.capstanDeviation = 0.036e-2;
            m.rollerDeviation = 0.024e-2; m.flutterSigma = 0.024e-2;
            m.reelRadiusM = 0.060;    m.capstanDiameterM = 0.006; m.rollerDiameterM = 0.025;
            m.scrapeHz = 3400.0;      m.scrapeQ = 5.0;        m.scrapeSigmaSeconds = 90.0e-9;
            m.weaveSigmaRadians = 1.2 * detail::kArcMinute;
            m.electronicsNoiseDb = 2.0; m.humOffsetDb = 3.0;  m.hum2 = 0.40; m.hum3 = 0.20; m.hum4 = 0.12;
            m.ampTopology = AmpTopology::DiscreteTransformer;
            m.ampBandwidthHz = 38000.0;
            return m;
        case MachineModel::SwissMaster:
            m.trackWidthM = 5.0e-3;   m.trackPitchM = 7.0e-3;
            m.reproGapM = 2.6e-6;     m.syncGapM = 6.2e-6;    m.nominalSpacingM = 0.24e-6;
            m.bumpWavelengthM = 8.6e-3; m.bumpGainDb = 1.35;  m.bumpQ = 1.35;
            m.dipGainDb = -0.45;      m.dipQ = 1.65;
            m.inputIron = detail::Iron(3.5, 16.0, 0.015, 19500.0, -0.15);
            m.outputIron = detail::Iron(5.0, 15.0, 0.015, 19500.0, -0.15);
            m.recThreshold = 1.12;    m.recAsymmetry = 0.10;  m.recWet = 0.012; m.recClip = 2.60;
            m.reproThreshold = 1.22;  m.reproAsymmetry = -0.08; m.reproWetBase = 0.006; m.reproWetPerFlux = 0.010;
            m.wowSigma = 0.014e-2;    m.reelDeviation = 0.008e-2; m.capstanDeviation = 0.015e-2;
            m.rollerDeviation = 0.008e-2; m.flutterSigma = 0.012e-2;
            m.reelRadiusM = 0.105;    m.capstanDiameterM = 0.016; m.rollerDiameterM = 0.044;
            m.scrapeHz = 4600.0;      m.scrapeQ = 7.0;        m.scrapeSigmaSeconds = 26.0e-9;
            m.weaveSigmaRadians = 0.35 * detail::kArcMinute;
            m.electronicsNoiseDb = -1.8; m.humOffsetDb = -5.0; m.hum2 = 0.32; m.hum3 = 0.08; m.hum4 = 0.10;
            m.ampTopology = AmpTopology::DiscreteTransformer;
            m.ampBandwidthHz = 52000.0;
            return m;
        case MachineModel::Tube351:
            m.trackWidthM = 2.08e-3;  m.trackPitchM = 4.2e-3;
            m.reproGapM = 3.8e-6;     m.syncGapM = 9.5e-6;    m.nominalSpacingM = 0.42e-6;
            m.bumpWavelengthM = 8.0e-3; m.bumpGainDb = 2.4;   m.bumpQ = 1.15;
            m.dipGainDb = -0.85;      m.dipQ = 1.5;
            m.inputIron = detail::Iron(9.0, 11.0, 0.065, 14500.0, -0.55);
            m.outputIron = detail::Iron(12.0, 10.0, 0.065, 14500.0, -0.55);
            m.recThreshold = 0.68;    m.recAsymmetry = 0.072; m.recWet = 0.11;  m.recClip = 1.28;
            m.reproThreshold = 0.78;  m.reproAsymmetry = -0.057; m.reproWetBase = 0.07; m.reproWetPerFlux = 0.08;
            m.wowSigma = 0.045e-2;    m.reelDeviation = 0.028e-2; m.capstanDeviation = 0.032e-2;
            m.rollerDeviation = 0.024e-2; m.flutterSigma = 0.023e-2;
            m.reelRadiusM = 0.090;    m.capstanDiameterM = 0.0127; m.rollerDiameterM = 0.036;
            m.scrapeHz = 2900.0;      m.scrapeQ = 3.8;        m.scrapeSigmaSeconds = 130.0e-9;
            m.weaveSigmaRadians = 1.6 * detail::kArcMinute;
            m.electronicsNoiseDb = 3.5; m.humOffsetDb = 5.5;  m.hum2 = 0.55; m.hum3 = 0.22; m.hum4 = 0.14;
            m.ampTopology = AmpTopology::VintageTubeClassA;
            m.ampBandwidthHz = 36000.0;
            return m;
        case MachineModel::ConsumerReel:
            m.trackWidthM = 1.09e-3;  m.trackPitchM = 2.13e-3;
            m.reproGapM = 5.2e-6;     m.syncGapM = 12.0e-6;   m.nominalSpacingM = 0.65e-6;
            m.bumpWavelengthM = 5.8e-3; m.bumpGainDb = 2.1;   m.bumpQ = 1.25;
            m.dipGainDb = -0.9;       m.dipQ = 1.5;
            m.inputIron = detail::Iron(14.0, 9.5, 0.04, 13000.0, -0.75);
            m.outputIron = detail::Iron(16.0, 9.0, 0.04, 13000.0, -0.75);
            m.recThreshold = 0.76;    m.recAsymmetry = 0.22;  m.recWet = 0.055; m.recClip = 1.40;
            m.reproThreshold = 0.84;  m.reproAsymmetry = -0.18; m.reproWetBase = 0.035; m.reproWetPerFlux = 0.045;
            m.wowSigma = 0.062e-2;    m.reelDeviation = 0.036e-2; m.capstanDeviation = 0.044e-2;
            m.rollerDeviation = 0.032e-2; m.flutterSigma = 0.030e-2;
            m.reelRadiusM = 0.064;    m.capstanDiameterM = 0.005; m.rollerDiameterM = 0.022;
            m.scrapeHz = 2600.0;      m.scrapeQ = 3.5;        m.scrapeSigmaSeconds = 160.0e-9;
            m.weaveSigmaRadians = 2.1 * detail::kArcMinute;
            m.electronicsNoiseDb = 5.0; m.humOffsetDb = 6.5;  m.hum2 = 0.45; m.hum3 = 0.28; m.hum4 = 0.18;
            m.ampTopology = AmpTopology::DiscreteTransformer;
            m.ampBandwidthHz = 22000.0;
            return m;
        case MachineModel::OxideBus:
            m.trackWidthM = 4.2e-3;   m.trackPitchM = 6.4e-3;
            m.reproGapM = 3.0e-6;     m.syncGapM = 7.2e-6;    m.nominalSpacingM = 0.32e-6;
            m.bumpWavelengthM = 5.4e-3; m.bumpGainDb = 2.0;   m.bumpQ = 1.3;
            m.dipGainDb = -0.65;      m.dipQ = 1.6;
            m.inputIron = detail::Iron(5.0, 12.5, 0.03, 16500.0, -0.25);
            m.outputIron = detail::Iron(7.5, 11.8, 0.03, 16500.0, -0.25);
            m.recThreshold = 0.86;    m.recAsymmetry = 0.18;  m.recWet = 0.030; m.recClip = 1.80;
            m.reproThreshold = 0.96;  m.reproAsymmetry = -0.14; m.reproWetBase = 0.016; m.reproWetPerFlux = 0.025;
            m.wowSigma = 0.024e-2;    m.reelDeviation = 0.012e-2; m.capstanDeviation = 0.026e-2;
            m.rollerDeviation = 0.015e-2; m.flutterSigma = 0.018e-2;
            m.reelRadiusM = 0.100;    m.capstanDiameterM = 0.012; m.rollerDiameterM = 0.034;
            m.scrapeHz = 3600.0;      m.scrapeQ = 5.5;        m.scrapeSigmaSeconds = 52.0e-9;
            m.weaveSigmaRadians = 0.65 * detail::kArcMinute;
            m.electronicsNoiseDb = 0.5; m.humOffsetDb = -1.0; m.hum2 = 0.38; m.hum3 = 0.14; m.hum4 = 0.12;
            m.ampTopology = AmpTopology::DiscreteTransformer;
            m.ampBandwidthHz = 40000.0;
            return m;
        case MachineModel::Swiss24:
            break;
    }
    m.trackWidthM = 1.09e-3;  m.trackPitchM = 2.13e-3;
    m.reproGapM = 3.0e-6;     m.syncGapM = 7.0e-6;    m.nominalSpacingM = 0.30e-6;
    m.bumpWavelengthM = 7.1e-3; m.bumpGainDb = 2.1;   m.bumpQ = 1.4;
    m.dipGainDb = -0.5;       m.dipQ = 1.7;
    m.inputIron = detail::Iron(4.0, 14.5, 0.02, 18000.0, -0.20);
    m.outputIron = detail::Iron(6.0, 13.0, 0.02, 18000.0, -0.20);
    m.recThreshold = 1.05;    m.recAsymmetry = 0.14;  m.recWet = 0.015; m.recClip = 2.40;
    m.reproThreshold = 1.15;  m.reproAsymmetry = -0.10; m.reproWetBase = 0.008; m.reproWetPerFlux = 0.014;
    m.wowSigma = 0.020e-2;    m.reelDeviation = 0.010e-2; m.capstanDeviation = 0.024e-2;
    m.rollerDeviation = 0.014e-2; m.flutterSigma = 0.016e-2;
    m.reelRadiusM = 0.100;    m.capstanDiameterM = 0.010; m.rollerDiameterM = 0.032;
    m.scrapeHz = 3800.0;      m.scrapeQ = 6.0;        m.scrapeSigmaSeconds = 40.0e-9;
    m.weaveSigmaRadians = 0.5 * detail::kArcMinute;
    m.electronicsNoiseDb = 0.0; m.humOffsetDb = 0.0;  m.hum2 = 0.35; m.hum3 = 0.10; m.hum4 = 0.12;
    m.ampTopology = AmpTopology::DiscreteTransformer;
    m.ampBandwidthHz = 44000.0;
    return m;
}

// An equalisation standard as EmphasisFilter realises it. An optional LF
// boost in the record chain (zero lfZeroHz, bounded by a pole at lfPoleHz
// below it) and the turnover of the flux the tape must carry for a flat
// input: flat to hfTurnoverHz and falling above it.
struct EmphasisSpec
{
    double lfZeroHz;
    double lfPoleHz;
    double hfTurnoverHz;
    bool   hasLf;
};

namespace detail {

constexpr double TurnoverHz(double tauSeconds) noexcept { return 1.0 / (math::kTwoPi * tauSeconds); }

// [estimate, as 0.27.1] The 3180 us shelf is bounded at 18 Hz.
constexpr double kEmphasisLfBoundHz = 18.0;

// [spec] NAB's 3180 us is a bass boost in the record chain (+3 dB at 50 Hz)
// and the matching cut on playback, which is what it was for: playback hum.
constexpr EmphasisSpec EmphasisWithLf(double hfTauSeconds) noexcept
{
    return { TurnoverHz(3180.0e-6), kEmphasisLfBoundHz, TurnoverHz(hfTauSeconds), true };
}

constexpr EmphasisSpec EmphasisHfOnly(double hfTauSeconds) noexcept
{
    return { 0.0, 0.0, TurnoverHz(hfTauSeconds), false };
}

} // namespace detail

// Time constants (turnover = 1 / (2 pi tau): 3180 us 50.05 Hz, 120 us
// 1326.29 Hz, 90 us 1768.39 Hz, 70 us 2273.64 Hz, 50 us 3183.10 Hz, 35 us
// 4547.28 Hz, 17.5 us 9094.57 Hz):
//
//            3.75 in/s      7.5 in/s      15 in/s       30 in/s
//   Nab      3180 + 90      3180 + 50     3180 + 50     17.5
//   Iec1     3180 + 90      70            35            17.5
//   Iec2     3180 + 120     3180 + 50     3180 + 50     17.5
constexpr EmphasisSpec GetEmphasisSpec(EmphasisStandard standard, TapeSpeed speed) noexcept
{
    // [spec] AES / IEC2 at 76 cm/s: 17.5 us, no LF constant. Every standard
    // takes it here, which is 0.27.1's contract; the IEC1 (CCIR) curve at
    // 30 in/s was 35 us.
    if (speed == TapeSpeed::Ips30)
        return detail::EmphasisHfOnly(17.5e-6);

    if (speed == TapeSpeed::Ips3_75)
    {
        // [sibling] 3180 + 120 us is the early DIN 45513 curve for
        // 9.5 cm/s, used here for the darker slow-speed alignment; IEC
        // 60094-1 and NAB at 3.75 in/s are 3180 + 90 us.
        if (standard == EmphasisStandard::Iec2)
            return detail::EmphasisWithLf(120.0e-6);
        // [spec] IEC 60094-1 and NAB at 9.5 cm/s: 3180 + 90 us.
        return detail::EmphasisWithLf(90.0e-6);
    }

    // [spec] IEC1 (CCIR): 70 us at 19 cm/s, 35 us at 38 cm/s, no LF constant.
    if (standard == EmphasisStandard::Iec1)
        return detail::EmphasisHfOnly(speed == TapeSpeed::Ips7_5 ? 70.0e-6 : 35.0e-6);

    // [spec] NAB (1965), which IEC 60094-1 names IEC2: 3180 + 50 us at 19
    // and 38 cm/s.
    return detail::EmphasisWithLf(50.0e-6);
}

// What a quality setting resolves to. ResolveQualityPlan is the single place
// the mapping lives.
struct QualityPlan
{
    EngineMode       engine;         // the saturation engine that runs
    QualityMode      tier;
    HysteresisSolver solver;         // never Auto in Studio and Master; unused in Eco
    int              factor;         // oversampling: 1, 2, 4 or 8
    bool             linearPhase;    // the FIR oversampler (Master) or the IIR one
    int              lossTaps;       // loss FIR length: 33, 65 or 129
    int              transportTaps;  // transport interpolator: 4 (Hermite), 16 or 32 (Kaiser sinc)
    int              ironIterations; // Newton steps per sample in a transformer
};

// engine and quality resolve to one tier: Behavioral or Eco gives Eco (the
// Behavioral engine has no Studio or Master form, and Eco has no physical
// one), otherwise the quality asked for. Eco and Studio factors are those of
// 0.27.1's Behavioral and Physical engines.
constexpr QualityPlan ResolveQualityPlan(EngineMode engine, QualityMode quality,
                                         HysteresisSolver solver, double hostFs) noexcept
{
    const QualityMode tier = (engine == EngineMode::Behavioral || quality == QualityMode::Eco)
        ? QualityMode::Eco
        : (quality == QualityMode::Master ? QualityMode::Master : QualityMode::Studio);

    QualityPlan plan {};
    plan.tier = tier;
    plan.engine = tier == QualityMode::Eco ? EngineMode::Behavioral : EngineMode::Physical;
    plan.linearPhase = tier == QualityMode::Master;
    plan.lossTaps = hostFs <= 50000.0 ? 33 : (hostFs <= 100000.0 ? 65 : 129);

    if (tier == QualityMode::Eco)
    {
        plan.solver = HysteresisSolver::Auto;
        plan.factor = hostFs <= 60000.0 ? 2 : 1;
        plan.transportTaps = 4;
        plan.ironIterations = 2;
    }
    else if (tier == QualityMode::Studio)
    {
        plan.solver = solver == HysteresisSolver::Auto ? HysteresisSolver::Nr4 : solver;
        plan.factor = hostFs <= 50000.0 ? 4 : (hostFs <= 100000.0 ? 2 : 1);
        plan.transportTaps = 16;
        plan.ironIterations = 2;
    }
    else
    {
        plan.solver = solver == HysteresisSolver::Auto ? HysteresisSolver::Nr8 : solver;
        plan.factor = hostFs <= 50000.0 ? 8 : (hostFs <= 100000.0 ? 4 : (hostFs <= 200000.0 ? 2 : 1));
        plan.transportTaps = 32;
        plan.ironIterations = 3;
    }
    return plan;
}

// The perceptual curves: each macro control to its physical quantity. They
// are evaluated when parameters are set, never per sample. The shapes are
// [estimate]s, chosen so 5 to 20 % of a control is the mastering range and
// 100 % is full degradation.

namespace detail {
constexpr double Unit(double u) noexcept { return u < 0.0 ? 0.0 : (u > 1.0 ? 1.0 : u); }
} // namespace detail

// Tape drive in dB: 3u + 15u^2. 0.35 gives 2.9 dB (0.27.1 gave 3.15), 1 gives
// 18 dB where 0.27.1 stopped at 9.
constexpr double FluxDriveDb(double flux) noexcept
{
    const double u = detail::Unit(flux);
    return 3.0 * u + 15.0 * u * u;
}

// Multiplier of the machine's nominal speed deviation: (u / 0.12)^1.75. The
// default 0.12 is the machine's own figure, 0.05 a quarter of it, 1 about 41
// times it (a nominal 0.03 % becomes 1.2 %).
inline double WowFlutterMultiplier(double depth) noexcept
{
    const double u = detail::Unit(depth);
    return u > 0.0 ? math::Pow(u / 0.12, 1.75) : 0.0;
}

// Peak amplitude modulation: 0.03 u^1.5, 3 % at full.
inline double AmFlutterPeak(double depth) noexcept
{
    const double u = detail::Unit(depth);
    return 0.03 * u * math::Sqrt(u);
}

// The compressor's threshold in dB VU, its ratio, and its knee.
constexpr double CompressionThresholdVu(double compression) noexcept { return 6.0 - 18.0 * detail::Unit(compression); }
constexpr double CompressionRatio(double compression) noexcept
{
    const double u = detail::Unit(compression);
    return 1.0 + 3.0 * u * u;
}
constexpr double kCompressionKneeDb = 12.0;

// Core level offset of both transformers in dB: 24 (u - 0.5).
constexpr double TransformerDriveDb(double drive) noexcept { return 24.0 * (detail::Unit(drive) - 0.5); }

// Age: dropout events per second per lane at 15 in/s, the static spacing it
// adds, and the hiss it adds.
constexpr double AgeEventsPerSecond(double age) noexcept { return 3.0 * detail::Unit(age) * detail::Unit(age); }
constexpr double AgeSpacingMetres(double age) noexcept { return 2.5e-6 * detail::Unit(age) * detail::Unit(age); }
constexpr double AgeHissDb(double age) noexcept { return 3.0 * detail::Unit(age); }

// Chew: events per second at 15 in/s, and the deepest spacing an event lifts
// the tape to.
constexpr double ChewEventsPerSecond(double chew) noexcept { return 1.5 * detail::Unit(chew) * detail::Unit(chew); }
constexpr double ChewMaxSpacingMetres(double chew) noexcept { return (5.0 + 45.0 * detail::Unit(chew)) * 1.0e-6; }

namespace detail {

constexpr double kDenormalFloor = 1.0e-18;

// [estimate] The common alignment convention: 0 VU is 18 dB under digital
// full scale (the EBU R68 alignment level).
constexpr double kZeroVuDbfs = -18.0;
constexpr double kZeroVuPeak = 0.12589254117941673; // 10^(-18 / 20)

inline double FlushDenormal(double x) noexcept
{
    return (math::Abs(x) < kDenormalFloor) ? 0.0 : x;
}

inline float NarrowToFloat(double x) noexcept
{
    // The conversion must read the flushed double. Narrowing x before the
    // selection would raise underflow even for a sample that returns zero.
    const volatile double flushed = math::Abs(x) < 1.0e-20 ? 0.0 : x;
    return static_cast<float>(flushed);
}

// A parameter as the machine uses it: a NaN is the default, anything else is
// held to its range.
constexpr double CleanParameter(double value, double low, double high, double fallback) noexcept
{
    return value != value ? fallback : (value < low ? low : (value > high ? high : value));
}

template <typename Enum>
constexpr Enum CleanEnum(Enum value, Enum last, Enum fallback) noexcept
{
    const int v = static_cast<int>(value);
    return (v >= 0 && v <= static_cast<int>(last)) ? value : fallback;
}

} // namespace detail

// Every field held to its range, a NaN replaced by its default, an
// enumerator outside its enum by its default.
inline Parameters SanitizeParameters(const Parameters& in) noexcept
{
    const Parameters d {};
    Parameters p = in;
    p.path        = detail::CleanEnum(in.path, SignalPath::Repro, d.path);
    p.engine      = detail::CleanEnum(in.engine, EngineMode::Behavioral, d.engine);
    p.speed       = detail::CleanEnum(in.speed, TapeSpeed::Ips3_75, d.speed);
    p.formulation = detail::CleanEnum(in.formulation, TapeFormulation::Flux468, d.formulation);
    p.emphasis    = detail::CleanEnum(in.emphasis, EmphasisStandard::Iec2, d.emphasis);
    p.machine     = detail::CleanEnum(in.machine, MachineModel::OxideBus, d.machine);
    p.quality     = detail::CleanEnum(in.quality, QualityMode::Master, d.quality);
    p.solver      = detail::CleanEnum(in.solver, HysteresisSolver::Nr8, d.solver);
    p.stereo      = detail::CleanEnum(in.stereo, StereoMode::MidSide, d.stereo);

    p.calibrationLevelDb = detail::CleanParameter(in.calibrationLevelDb, 0.0, 12.0, d.calibrationLevelDb);
    p.inputDb            = detail::CleanParameter(in.inputDb, -18.0, 24.0, d.inputDb);
    p.outputDb           = detail::CleanParameter(in.outputDb, -24.0, 18.0, d.outputDb);
    p.flux               = detail::CleanParameter(in.flux, 0.0, 1.0, d.flux);
    p.bias               = detail::CleanParameter(in.bias, -1.0, 1.0, d.bias);
    p.hfRecordTrim       = detail::CleanParameter(in.hfRecordTrim, 0.0, 10.0, d.hfRecordTrim);
    p.syncLfTrim         = detail::CleanParameter(in.syncLfTrim, 0.0, 10.0, d.syncLfTrim);
    p.syncHfTrim         = detail::CleanParameter(in.syncHfTrim, 0.0, 10.0, d.syncHfTrim);
    p.reproLfTrim        = detail::CleanParameter(in.reproLfTrim, 0.0, 10.0, d.reproLfTrim);
    p.reproHfTrim        = detail::CleanParameter(in.reproHfTrim, 0.0, 10.0, d.reproHfTrim);
    p.hissDb             = detail::CleanParameter(in.hissDb, -60.0, 30.0, d.hissDb);
    p.modulationNoiseDb  = detail::CleanParameter(in.modulationNoiseDb, -60.0, 30.0, d.modulationNoiseDb);
    p.humDb              = detail::CleanParameter(in.humDb, -60.0, 30.0, d.humDb);
    p.mainsHz            = detail::CleanParameter(in.mainsHz, 40.0, 70.0, d.mainsHz);
    p.wowFlutterDepth    = detail::CleanParameter(in.wowFlutterDepth, 0.0, 1.0, d.wowFlutterDepth);
    p.amFlutterDepth     = detail::CleanParameter(in.amFlutterDepth, 0.0, 1.0, d.amFlutterDepth);
    p.stereoDeviation    = detail::CleanParameter(in.stereoDeviation, 0.0, 1.0, d.stereoDeviation);
    p.crosstalkDb        = detail::CleanParameter(in.crosstalkDb, -120.0, -35.0, d.crosstalkDb);

    p.mix                  = detail::CleanParameter(in.mix, 0.0, 1.0, d.mix);
    p.transformerDrive     = detail::CleanParameter(in.transformerDrive, 0.0, 1.0, d.transformerDrive);
    p.tiltDb               = detail::CleanParameter(in.tiltDb, -6.0, 6.0, d.tiltDb);
    p.tiltPivotHz          = detail::CleanParameter(in.tiltPivotHz, 200.0, 3000.0, d.tiltPivotHz);
    p.compression          = detail::CleanParameter(in.compression, 0.0, 1.0, d.compression);
    p.compressionAttackMs  = detail::CleanParameter(in.compressionAttackMs, 0.1, 50.0, d.compressionAttackMs);
    p.compressionReleaseMs = detail::CleanParameter(in.compressionReleaseMs, 20.0, 2000.0, d.compressionReleaseMs);
    p.wowFlutterBalance    = detail::CleanParameter(in.wowFlutterBalance, -1.0, 1.0, d.wowFlutterBalance);
    p.scrapeDepth          = detail::CleanParameter(in.scrapeDepth, 0.0, 1.0, d.scrapeDepth);
    p.azimuthDegrees       = detail::CleanParameter(in.azimuthDegrees, -1.0, 1.0, d.azimuthDegrees);
    p.headSpacingMicrons   = detail::CleanParameter(in.headSpacingMicrons, 0.0, 20.0, d.headSpacingMicrons);
    p.headGapMicrons       = in.headGapMicrons > 0.0 ? detail::CleanParameter(in.headGapMicrons, 0.5, 25.0, 0.0) : 0.0;
    p.coatingMicrons       = in.coatingMicrons > 0.0 ? detail::CleanParameter(in.coatingMicrons, 1.0, 30.0, 0.0) : 0.0;
    p.age                  = detail::CleanParameter(in.age, 0.0, 1.0, d.age);
    p.chew                 = detail::CleanParameter(in.chew, 0.0, 1.0, d.chew);
    p.stopSeconds          = detail::CleanParameter(in.stopSeconds, 0.05, 4.0, d.stopSeconds);
    p.startSeconds         = detail::CleanParameter(in.startSeconds, 0.05, 4.0, d.startSeconds);
    p.varispeed            = detail::CleanParameter(in.varispeed, 0.5, 1.5, d.varispeed);
    return p;
}

} // namespace protocodus::dsp::tape
