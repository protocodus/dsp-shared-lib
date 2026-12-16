# Tape model: architecture specification

Target: ProtocodusDSP 0.28.0. Status: design, nothing implemented. Baseline:
`Tape/TapeMachine.h` at 0.27.1 (1354 lines, one header, scalar per channel).

This document specifies the upgrade of `protocodus::dsp::tape` into one machine
that serves two jobs with the same code:

- **Mastering**: sweetening, glue, low-order harmonics, clean headroom, and
  micro-fluctuation that is felt and not heard as pitch.
- **Degrading**: audible wow and flutter, hiss, hum, modulation noise, hard
  hysteresis saturation, slow-speed HF loss, azimuth error, dropouts, tape stop.

A builder should be able to implement from this document without reading any
other tape product's source.

## 0. Provenance and clean-room rule

The physics comes from published papers and standards. No source code from any
GPL or proprietary product is read, ported or paraphrased; in particular the
ChowDSP AnalogTapeModel repository (GPLv3) is off limits to whoever implements
this. Products named in the brief (ChowDSP AnalogTapeModel, IK T-RackS Tape
Machine Collection, UAD Studer A800 and Oxide) are sources of *feature ideas
and workflows* only. The five machine presets are generic archetypes, carry no
maker's name, and are not claimed to match a specific unit.

Sources for equations (confirm bibliographic details when citing in code):

| Topic | Source |
|---|---|
| Hysteresis | Jiles and Atherton, "Theory of ferromagnetic hysteresis", J. Magn. Magn. Mater. 61, 1986 |
| Tape application, solver comparison | Chowdhury, "Real-time physical modelling for analog tape machines", DAFx-19, 2019 (the paper only) |
| Playback losses | Wallace, "The reproduction of magnetically recorded signals", Bell Syst. Tech. J. 30, 1951 |
| Gap function, effective gap | Westmijze, "Studies on magnetic recording", Philips Res. Rep. 8, 1953 |
| Equalisation time constants | IEC 60094-1, NAB reel-to-reel standard (1965), AES 30 in/s curve |
| Wow and flutter measurement | IEC 60386 / DIN 45507 (3150 Hz tone) |
| Compressor curve and ballistics | Giannoulis, Massberg, Reiss, "Digital dynamic range compressor design", JAES 60(6), 2012 |
| Ornstein-Uhlenbeck exact update | Gillespie, "Exact numerical simulation of the Ornstein-Uhlenbeck process and its integral", Phys. Rev. E 54, 1996 |
| Trapezoidal one-pole (TPT) | Zavalishin, "The Art of VA Filter Design" |

Constant tags used throughout, as CLAUDE.md requires: **[spec]** a maker's or
standard's document, **[reported]** a published measurement or fit, **[sibling]**
a related part's documented value, **[estimate]** an engineering judgement with
its reasoning. Rule for this document: every [spec] and [reported] value below
was written from memory of the source and must be re-checked against the
document when the constant is typed into code. A value that cannot be confirmed
is downgraded to [estimate] with its reasoning, never silently kept.

## 1. Goals, non-goals, decisions

### Goals

1. One machine, five archetypes, four speeds, four formulations, three quality
   tiers, three stereo modes.
2. Every optional stage costs zero when off (a branch per block, no per-sample
   work), so a mastering patch pays only for what it uses.
3. Low settings have fine resolution. 5 to 20 % of a macro is the mastering
   range; 100 % is full degradation.
4. Wet and dry stay aligned for `mix`, exactly in Master, phase-matched in Eco
   and Studio.
5. Source compatibility with 0.27.1: every public symbol keeps its name,
   namespace, signature, default and enumerator value. The 14 existing checks
   in `Tests/TapeTests.cpp` pass unedited.
6. Faster than 0.27.1 at equal settings (section 8).

### Non-goals

- No explicit AC bias carrier (it would need megahertz rates). Bias acts
  through the hysteresis parameters, as it does today.
- No hysteresis in the transformer cores, no leakage-inductance resonance. The
  iron model is saturation of the magnetising branch only.
- No static varispeed (pitch change at constant running speed). The brake
  covers stop and start only.
- No print-through, no bias rocks, no record-head gap loss, no per-reel pack
  radius drift.
- No bit-identical output with 0.27.1. Output moves; the version bumps.

### Approaches considered

| | Approach | Trade-off |
|---|---|---|
| A (chosen) | One oversampled block holds the record amplifier, emphasis, hysteresis, de-emphasis and repro amplifier. Everything linear on the playback side (loss FIR, head bump, calibration, transport) and both transformers run at host rate. | One up/down round trip. The repro amplifier's weak nonlinearity sees the signal before the playback losses instead of after. The error is second order (repro THD times loss depth) and is bounded by test T70. |
| B | Playback losses as IIR inside the oversampled block, physical order kept. | No FIR latency, but the Wallace factors are zero-phase and exponential in frequency; an IIR match is poor and its phase is wrong. Retune cannot be an exact crossfade. |
| C | Two oversampled blocks (record side, repro side) with the losses between them at host rate. | Physically ordered, but two round trips double the oversampler cost and latency for a second-order gain. |

Decisions made here that change today's behaviour (each is revisited in section 10):

- D1. The Physical engine drops `hfSplit` + `SoftClipP4` and `DualContourMorph`.
  Pre-emphasis into the hysteresis and the self-erasure pole already do that
  job (one implementation per job). Both stay in the Behavioral engine, which
  has neither.
- D2. Wow and flutter are common to both channels (one tape). Today the right
  channel runs its own phase-offset oscillators, which moves the stereo image.
- D3. Hum enters at the repro/line amplifier (after the tape), not at the input.
- D4. Head bump frequency scales exactly with speed (`f = v / lambda`). Today's
  per-speed table (42 / 68 / 115 Hz) does not.
- D5. `Reset()` also restores noise seeds and oscillator phases, so a render
  after `Reset()` repeats the render after `Prepare()` bit for bit.

## 2. Header modularization

Five headers under `Source/ProtocodusDSP/Tape/`, all in
`namespace protocodus::dsp::tape`. `TapeMachine.h` includes the other four, so
`#include "ProtocodusDSP/Tape/TapeMachine.h"` keeps exposing every symbol it
exposes today.

| Header | Holds | Rate | Includes |
|---|---|---|---|
| `Tape/TapeSpecs.h` | All enums (`HysteresisSolver` aliased from `Circuits/Transformer.h`); `Parameters`; `FormulationSpec`, `MachineSpec`, `IronSpec` (aliased from `Circuits/Transformer.h`), `EmphasisSpec`, `QualityPlan`; `GetFormulationSpec`, `GetMachineSpec`, `GetEmphasisSpec`, `SpeedMetresPerSecond`, `ResolveQualityPlan`; the perceptual curves; `detail::kDenormalFloor`, `detail::FlushDenormal`, `detail::NarrowToFloat`. No state, no audio code. | none | `Circuits/Transformer.h`, `Math/Builtins.h`, `Math/FastMath.h` |
| `Tape/TapeHysteresis.h` | Magnetic nonlinearities, oxide and iron: `Langevin`, `HysteresisPair` (Jiles-Atherton, `Double2`, four solvers), and `IronPair` (transformer) promoted to `Circuits/Transformer.h` and re-exported as `tape::` aliases; `SelfErasure`, `JilesAthertonCore` (scalar facade over lane 0), and the Behavioral engine's parts (`Allpass1`, `Allpass2`, `ComplementarySplit3`, `BandPassSplit2`, `SoftClipP4`, `PolyAtanClip`, `BehavioralSaturator`). | Nx (iron: 1x) | `TapeSpecs.h`, `Circuits/Transformer.h`, `Math/Simd.h`, `Filters/OnePole.h` |
| `Tape/TapeLoss.h` | Linear frequency response: `Biquad` (tape's wrapper), `EmphasisFilter`, `CalibrationEq`, `TiltPair`, `WallaceLoss` (closed forms), `LossFir` (designer, folded `Double2` runner, crossfaded retune), `HeadBump`, `HeadContourFilter` (kept for the Behavioral engine and existing callers), `DualContourMorph`. | 1x and Nx | `TapeSpecs.h`, `Filters/Biquad.h`, `Filters/OnePole.h`, `Control/Smoother.h`, `Math/Simd.h` |
| `Tape/TapeTransport.h` | Everything that moves: `OuProcess` and `LeakyIntegral` promoted to `Control/Drift.h`, `detail::LazyRing` and `TransportDelay` promoted to `Filters/DelayLine.h` (all re-exported in `tape::`); `QuadratureOsc`, `TransportModulator` (wow, flutter, scrape, weave), `AmFlutter`, `Dropouts` (age, chew), `TapeBrake`, `WowFlutterAndAm` (kept, deprecated). | 1x | `TapeSpecs.h`, `Control/Drift.h`, `Filters/DelayLine.h`, `Filters/OnePole.h`, `Filters/Biquad.h`, `Math/Random.h` |
| `Tape/TapeMachine.h` | Electronics and orchestration: `TapeCompressor` (delegating to `Dynamics/Compressor.h::FeedForwardCompressor`), `VuMeter`/`VuMeterT` (aliased from `Dynamics/VuMeter.h`, true 2.15 Hz ANSI ballistics), `ParallelHarmonicExciter`, `InputCircuitStage`, `EnvelopeFollower`, `TapeNoiseAndHum`, `StereoCrosstalk`, `ChannelOffsets`, `DryPath`, `HalfBand2x`, `AdaptiveOversampler`, `TapeMachine`. | both | the four above, `Dynamics/Compressor.h`, `Dynamics/VuMeter.h`, `Oversampling/PolyphaseHalfband.h`, `Oversampling/LinearPhaseHalfband.h` |

### Where today's symbols land

Every row stays reachable through `TapeMachine.h` in the same namespace.

| Symbol (0.27.1) | New home | Change |
|---|---|---|
| `SignalPath`, `EngineMode`, `TapeSpeed`, `TapeFormulation`, `EmphasisStandard`, `Parameters`, `FormulationSpec`, `GetFormulationSpec`, `detail::*` | `TapeSpecs.h` | Enumerators and fields appended only (section 4) |
| `Biquad`, `EmphasisFilter`, `CalibrationEq`, `HeadContourFilter`, `DualContourMorph` | `TapeLoss.h` | `EmphasisFilter::Configure` gains the 3.75 in/s rows and `Iec2`; interface unchanged |
| `Allpass1`, `Allpass2`, `ComplementarySplit3`, `BandPassSplit2`, `SoftClipP4`, `PolyAtanClip`, `JilesAthertonCore` | `TapeHysteresis.h` | `JilesAthertonCore` keeps `Prepare`, `Configure`, `Reset`, `UpdateBias`, `Process(double)` and its public fields; it forwards to `HysteresisPair` |
| `QuadratureOsc`, `WowFlutterAndAm` | `TapeTransport.h` | `WowFlutterAndAm` unchanged, no longer used by `TapeMachine` |
| `EnvelopeFollower`, `ParallelHarmonicExciter`, `InputCircuitStage`, `TapeNoiseAndHum`, `StereoCrosstalk`, `ChannelOffsets`, `VuMeter`, `HalfBand2x`, `AdaptiveOversampler`, `TapeMachine` | `TapeMachine.h` | `TapeMachine` gains methods (section 4.4) |

### Code rules that bind every header

1. Header-only C++17, JUCE-free, compiles under `-fno-builtin -fno-exceptions
   -fno-rtti` with warnings as errors (`ProtocodusDSPCxx17`).
2. No `<cmath>`, `<cstring>`, `<complex>`, `<vector>`. Maths through
   `Math/Builtins.h`, `Math/FastMath.h`, `Math/Simd.h`. No `memcpy`.
3. Every namespace-scope constant is `constexpr` (`ProtocodusDSP.NoLoadTimeGlobals`).
   Tables that need run-time maths (Kaiser sinc, the designer's cosine table)
   are members filled in `Prepare()`.
4. `alignof(T) <= 8` for every type. Two-channel state is `math::Double2`
   (lane 0 = left or mid, lane 1 = right or side). No `Float4` members.
5. No allocation, file I/O, locks or exceptions after `Prepare()`.
6. `Prepare()` runs at setup time only. `SetParameters()`, `Reset()` and the
   `Process*` calls are audio-thread safe.
7. `Reset()` is O(1): it touches a bounded amount of state (under 16 KB)
   independent of sample rate. Large rings (transport, dry, brake) are not
   cleared; they carry a `filled` count and read zero beyond it (section 5.12).
   The settled idle state of every stage is all-zero (the iron subtracts its
   own offset term, section 5.2), so no `SaveIdle`/`RestoreIdle` pair is needed.
8. No operation raises `FE_UNDERFLOW` on a decaying tail. Every recursive
   state flushes below `1e-100`; every power chain has an early return (as
   `SoftClipP4` has); float output goes through `detail::NarrowToFloat`.
9. Every physical constant is tagged beside the code that uses it.

### Changes outside `Tape/`

| File | Change |
|---|---|
| `Math/Simd.h` | Add a lane-wise select for `Double2`, which has none today: `Double2 SelectGreater(Double2 a, Double2 b, Double2 ifTrue, Double2 ifFalse)` (per lane `a > b ? ifTrue : ifFalse`), in both the vector-extension and the scalar-fallback halves. Needed for the Langevin series fallback, the direction masks and the guards. Covered in `MathTests.cpp`. |
| `Oversampling/PolyphaseHalfband.h` | None expected. Verify `AdaptivePolyphaseOversampler<math::Double2, Elliptic12Halfband2x<math::Double2>>` instantiates; if not, fix there. |
| `README.md` | Four new rows in "In the library" (`Tape/TapeSpecs.h`, `Tape/TapeHysteresis.h`, `Tape/TapeLoss.h`, `Tape/TapeTransport.h`), the `Tape/TapeMachine.h` row rewritten, a 0.28.0 row in Version history. `ProtocodusDSP.Index` (`Tests/check_index.py`) fails until all five are listed. |
| `llms.txt`, `Docs/CATALOG.md`, `CLAUDE.md` | Header count 59 to 63; the Tape rows list the new symbols; CATALOG's heap-allocation note gives the new size. |
| `CMakeLists.txt` | `project(ProtocodusDSP VERSION 0.28.0)`. The suite stays one, `protocodusdsp_suite(Tape)`. |
| `Tools/Benchmark.cpp` | A Tape section (section 8). |

## 3. Signal flow, rate domains, latency

### 3.1 Block diagram

Lanes are `Double2` from S1 to S21. "T" marks stages that run only in Sync and
Repro (tape in the path); the Input path is the electronics alone.

```
in L,R ──┬──────────────────────────────► dry ring (integer delay) ─► phase twin ──┐
         │                                                                         │
 1x      ▼                                                                         │
 S1   sanitize · stereo encode (MidSide) · line gain g_line · channel offsets      │
 S2   input transformer            (machines with input iron; else not executed)   │
 S3 T pre-tilt                     (skipped at 0 dB)                               │
 S4 T compressor                   (skipped when off) · record gain g_rec          │
         ▼  upsample xN  (N = 1, 2, 4, 8)                                          │
 Nx   S5    record amplifier: subsonic HPF, exciter, soft clip, ultrasonic LPF     │
      S6 T  record EQ: pre-emphasis tau(standard, speed) + HF record trim          │
      S7 T  + oxide grain                                                          │
      S8 T  Physical: Jiles-Atherton pair + DC blocker   | Behavioral: split       │
      S9 T  Physical: self-erasure pole                  | p-norm chain            │
            de-emphasis (exact reciprocal of S6's emphasis)                        │
      S10   repro amplifier: exciter, soft clip                                    │
         ▼  downsample                                                             │
 1x   S11 T loss FIR: Wallace x azimuth aperture / alignment   (identity fast path)│
      S12 T head bump: peak, dip, LF roll-off                                      │
      S13 T calibration EQ (LF and HF trims) · Behavioral: level contour           │
      S14 T dropouts: age, chew        (skipped when off)                          │
      S15 T brake                      (skipped when running)                      │
      S16 T transport delay: wow, flutter, scrape, weave, azimuth skew · AM flutter│
      S17 T + hiss + modulation noise                                              │
      S18   + hum · crosstalk                                                      │
      S19 T post-tilt (exact reciprocal of S3)                                     │
      S20   output gain g_out · output transformer (machines with output iron)     │
      S21   stereo decode · VU                                                     │
         ▼                                                                         │
      out = mix * wet + (1 - mix) * dry ◄──────────────────────────────────────────┘
```

Notes on the order:

- Post-tilt sits after the noise injection on purpose: a bright pre-tilt then
  cuts hiss on the way out and costs HF headroom on the way in, which is what
  emphasis does on a real machine.
- `inputDb` is the line level into the machine, so it drives the input
  transformer and the record amplifier. `flux` and `calibrationLevelDb` form the
  record gain after the transformer and drive the tape only.
- The output gain precedes the output transformer. With `linkIo` the
  transformer therefore sees a near-constant level however hard the tape is hit.
- `SignalPath::Thru` bypasses everything, including `mix`, and only feeds the
  VU meters, as today.

### 3.2 Rate domains and the quality plan

`ResolveQualityPlan(engine, quality, solver, hostFs)` is `constexpr` and is the
single place the mapping lives.

Engine and quality resolve to one tier:

```
tier = (engine == Behavioral || quality == Eco) ? Eco : quality     // Studio or Master
```

So a 0.27.1 caller that sets only `engine = Behavioral` gets Eco, a new caller
that sets only `quality = Eco` gets the Behavioral engine, and the defaults
(`Physical`, `Studio`) give Studio. `Behavioral` with `Master` is Eco: the
Behavioral engine has no Master form.

| | Eco | Studio | Master |
|---|---|---|---|
| Saturation engine | Behavioral (allpass-split p-norm) | Jiles-Atherton | Jiles-Atherton |
| Solver when `Auto` | none | `Nr4` | `Nr8` |
| Oversampler | IIR, `AdaptivePolyphaseOversampler<Double2, Elliptic12Halfband2x<Double2>>` | same | FIR linear phase, `StereoFirOversampler` |
| Factor, host <= 50 kHz | 2 | 4 | 8 |
| Factor, host <= 100 kHz | 2 up to 60 kHz, else 1 | 2 | 4 |
| Factor, host <= 200 kHz | 1 | 1 | 2 |
| Factor above | 1 | 1 | 1 |
| Transport interpolation | Hermite, 4 points | Kaiser sinc, 16 taps | Kaiser sinc, 32 taps |
| Iron Newton iterations | 2 | 2 | 3 |
| Level contour (`DualContourMorph`) | yes | no | no |

Eco and Studio factors equal today's `AdaptivePolyphaseOversampler::Prepare`
choices exactly. An explicit `solver` (`Rk2`, `Rk4`, `Nr4`, `Nr8`) overrides
`Auto` in Studio and Master and is ignored in Eco.

What runs where:

- **Host rate (1x)**: S1 to S4, S11 to S21, the dry path, all control-rate work.
- **Oversampled (Nx)**: S5 to S10 only.
- **Control rate**: transport modulators and the compressor's gain computer
  every 16 host samples; the self-erasure pole coefficient every 16 Nx samples;
  dropout events every 32 host samples. Each drives a per-sample linear ramp.

The loss FIR length follows the host rate so its span in time stays constant
(the spacing-loss impulse is a Lorentzian whose tails set the accuracy):

| Host rate | Taps | Half length L |
|---|---|---|
| up to 50 kHz | 33 | 16 |
| up to 100 kHz | 65 | 32 |
| above | 129 | 64 |

### 3.3 Latency

`LatencySamples()` is a function of path, tier and host rate only. No
continuous parameter moves it.

```
Thru          0
Input         L_os
Sync, Repro   L_os + L_loss + L_transport + L_sat

L_os        IIR: 0 / 6 / 8 at factor 1 / 2 / 4   (low-frequency group delay 0 / 5.50 / 8.25, rounded, as today)
            FIR: 0 / 31 / 37 / 39 at factor 1 / 2 / 4 / 8   (exact integers)
L_loss      16 / 32 / 64  (section 3.2)
L_transport Ceil(0.002 * fs) + 4   (today's formula: 93 at 44.1 kHz, 100 at 48, 196 at 96, 388 at 192)
L_sat       8 / factor on Eco Sync/Repro (4 at 2x, 8 at 1x) from dual PolyAdaaShaper (Cubic4/Gauss4 + LinearPhaseFir5); 0 otherwise
```

Zero-latency stages: both transformers, tilt, the compressor (no look-ahead),
head bump, calibration EQ, dropouts, the brake at running speed, noise, hum,
crosstalk.

Repro and Sync totals:

| Host rate | Eco | Studio | Master |
|---|---|---|---|
| 44.1 kHz | 6 + 16 + 93 + 4 = 119 | 8 + 16 + 93 = 117 | 39 + 16 + 93 = 148 |
| 48 kHz | 6 + 16 + 100 + 4 = 126 | 8 + 16 + 100 = 124 | 39 + 16 + 100 = 155 |
| 96 kHz | 0 + 32 + 196 + 8 = 236 | 6 + 32 + 196 = 234 | 37 + 32 + 196 = 265 |
| 192 kHz | 0 + 64 + 388 + 8 = 460 | 0 + 64 + 388 = 452 | 31 + 64 + 388 = 483 |

At heavy wow settings the wet signal lags the reported figure by a slowly
slewed centre offset (section 5.12). That is deliberate: the reported latency
stays fixed, and the mastering range has no offset.

### 3.4 Dry path and `mix`

```
out = mix * wet + (1 - mix) * dry          // linear, the signals are correlated
```

`DryPath` holds a lazy-clear `Double2` ring (capacity 1024) and, for the IIR
tiers, a *phase twin*: a second `AdaptivePolyphaseOversampler<Double2>` run
with an identity kernel. An IIR half-band's delay rises toward the band edge
(at 44.1 kHz and 4x: 8.25 samples at low frequency, 19.4 at 18 kHz), so an
integer delay alone would comb the top octave when mixed. The twin gives the
dry signal the same phase as the wet path's small-signal response.

| Tier | Dry delay (integer ring) | Twin |
|---|---|---|
| Eco, Studio | `L_loss + L_transport + L_sat` (Input path: 0) | yes, when factor > 1 |
| Master | `L_os + L_loss + L_transport` (Input path: `L_os`) | no, the FIR delay is an exact integer |

The ring is always written (two stores a frame). The twin and the mix
multiply run only while `mix < 1` or its smoother is unsettled. With
`mix == 1` the dry path costs the two stores.

## 4. Public interface

### 4.1 Enums

Existing enumerators keep their values. New ones are appended, because products
store these as integers.

```cpp
enum class SignalPath       { Thru = 0, Input, Sync, Repro };
enum class EngineMode       { Physical = 0, Behavioral };
enum class TapeSpeed        { Ips7_5 = 0, Ips15, Ips30, Ips3_75 };          // Ips3_75 appended: not in speed order
enum class TapeFormulation  { Flux185 = 0, Flux250, Flux355, Flux510 };
enum class EmphasisStandard { Nab = 0, Iec1, Iec2 };                        // Iec2 appended
enum class MachineModel     { Swiss24 = 0, Classic60s, MasterHalf, OpAmp24, Broadcast };
enum class QualityMode      { Eco = 0, Studio, Master };
enum class StereoMode       { TrueStereo = 0, Linked, MidSide };
enum class HysteresisSolver { Auto = 0, Rk2, Rk4, Nr4, Nr8 };
```

`constexpr double SpeedMetresPerSecond(TapeSpeed)` returns 0.09525, 0.1905,
0.381, 0.762 [spec: 1 in = 25.4 mm exactly]. Code never compares `TapeSpeed`
values for order; it compares metres per second.

`MachineModel::Swiss24` is the value-initialised default and carries today's
voicing constants (exciter, clip, head bump at 15 in/s), so a 0.27.1 caller's
defaults stay closest to what they had.

### 4.2 `Parameters`

Existing fields keep name, type, default and relative order. New fields are
appended, so positional aggregate initialisation of the first 26 still works.
`SetParameters` clamps every field to its range and replaces a NaN by the
default.

```cpp
struct Parameters
{
    // ---- 0.27.1, unchanged ----
    SignalPath       path               = SignalPath::Repro;
    EngineMode       engine             = EngineMode::Physical;
    TapeSpeed        speed              = TapeSpeed::Ips15;
    TapeFormulation  formulation        = TapeFormulation::Flux250;
    EmphasisStandard emphasis           = EmphasisStandard::Nab;
    double           calibrationLevelDb = 6.0;    // +3, +6, +7.5, +9
    double           inputDb            = 0.0;    // [-18, +24]
    double           outputDb           = 0.0;    // [-24, +18]
    bool             linkIo             = true;
    double           flux               = 0.35;   // [0, 1]   curve 4.5
    double           bias               = 0.0;    // [-1, +1]
    bool             autoCal            = true;
    double           hfRecordTrim       = 5.0;    // [0, 10], 5 = 0 dB
    double           syncLfTrim         = 5.0;
    double           syncHfTrim         = 5.0;
    double           reproLfTrim        = 5.0;
    double           reproHfTrim        = 5.0;
    bool             noiseEnabled       = true;
    double           hissDb             = 0.0;
    double           modulationNoiseDb  = 0.0;
    double           humDb              = -12.0;
    double           mainsHz            = 60.0;   // 50 or 60
    double           wowFlutterDepth    = 0.12;   // [0, 1]   curve 4.5; master depth of all transport modulation
    double           amFlutterDepth     = 0.08;   // [0, 1]   curve 4.5
    double           stereoDeviation    = 0.35;   // [0, 1]   TrueStereo only
    double           crosstalkDb        = -58.0;  // [-120, -35]

    // ---- 0.28.0, appended ----
    MachineModel     machine            = MachineModel::Swiss24;
    QualityMode      quality            = QualityMode::Studio;
    HysteresisSolver solver             = HysteresisSolver::Auto;
    StereoMode       stereo             = StereoMode::TrueStereo;
    double           mix                = 1.0;    // [0, 1]
    double           transformerDrive   = 0.5;    // [0, 1], 0.5 = the machine's nominal core level; no effect without iron
    double           tiltDb             = 0.0;    // [-6, +6] pre-tilt high-band gain; post-tilt is its reciprocal
    double           tiltPivotHz        = 800.0;  // [200, 3000]
    double           compression        = 0.0;    // [0, 1]   curve 4.5; 0 = off
    double           compressionAttackMs  = 5.0;  // [0.1, 50]
    double           compressionReleaseMs = 200.0;// [20, 2000]
    double           wowFlutterBalance  = 0.0;    // [-1, +1]: -1 wow only, +1 flutter only
    double           scrapeDepth        = 0.5;    // [0, 1], 0.5 = the machine's nominal scrape, scaled by wowFlutterDepth
    double           azimuthDegrees     = 0.0;    // [-1, +1] degrees of head tilt
    double           headSpacingMicrons = 0.0;    // [0, 20] spacing added to the machine's nominal
    double           headGapMicrons     = 0.0;    // 0 = the machine's head for the path, else [0.5, 25]
    double           coatingMicrons     = 0.0;    // 0 = the formulation's coating, else [1, 30]
    double           age                = 0.0;    // [0, 1]   curve 4.5; 0 = off
    double           chew               = 0.0;    // [0, 1]   curve 4.5; 0 = off
    bool             transportRun       = true;   // false engages the brake
    double           stopSeconds        = 0.6;    // [0.05, 4], capped by the brake buffer
    double           startSeconds       = 0.35;   // [0.05, 4]
    std::uint64_t    seed               = 0;      // 0 = today's fixed seeds
};
```

### 4.3 Spec structs

```cpp
struct FormulationSpec            // first eight fields as 0.27.1, same values
{
    double saturationMs, anhystereticA, coercivityK, reversibilityC;
    double hfClipThreshold, polyC3, polyC5, hissOffsetDb;
    double coatingThicknessM  = 14.0e-6;
    double referenceFluxNWbM  = 250.0;
};

struct IronSpec
{
    bool   present;
    double cornerHz;        // small-signal high-pass corner, R_source / (2 pi L_0)
    double kneeVuAt30Hz;    // level, dB re 0 VU, at which a 30 Hz sine reaches u = 1
    double cubic;           // beta in g(u) = u + beta u^3
    double offset;          // u_0: remanent / DC magnetisation, gives even harmonics
};

struct MachineSpec
{
    // format and heads
    double trackWidthM, trackPitchM;
    double reproGapM, syncGapM, nominalSpacingM;
    double bumpWavelengthM, bumpGainDb, bumpQ, dipGainDb, dipQ;
    // iron
    IronSpec inputIron, outputIron;
    // electronics (record amplifier, repro amplifier)
    double recThreshold, recAsymmetry, recWet, recClip;
    double reproThreshold, reproAsymmetry, reproWetBase, reproWetPerFlux;
    // transport, speed deviation as a fraction at 15 in/s
    double wowSigma, reelDeviation, capstanDeviation, rollerDeviation, flutterSigma;
    double reelRadiusM, capstanDiameterM, rollerDiameterM;
    double scrapeHz, scrapeQ, scrapeSigmaSeconds, weaveSigmaRadians;
    // noise
    double electronicsNoiseDb, humOffsetDb, hum2, hum3, hum4;
};

struct EmphasisSpec { double lfZeroHz, lfPoleHz, hfTurnoverHz; bool hasLf; };

struct QualityPlan
{
    EngineMode engine; QualityMode tier; HysteresisSolver solver;
    int factor; bool linearPhase; int lossTaps; int transportTaps; int ironIterations;
};

constexpr FormulationSpec GetFormulationSpec(TapeFormulation) noexcept;   // signature unchanged
constexpr MachineSpec     GetMachineSpec(MachineModel) noexcept;
constexpr EmphasisSpec    GetEmphasisSpec(EmphasisStandard, TapeSpeed) noexcept;
constexpr QualityPlan     ResolveQualityPlan(EngineMode, QualityMode, HysteresisSolver, double hostFs) noexcept;
```

All tables are in section 6.

### 4.4 `TapeMachine`

Unchanged signatures:

```cpp
void Prepare(double hostSampleRate) noexcept;          // setup thread; fills tables, resolves the plan
void Reset() noexcept;                                 // O(1), audio-thread safe
void SetParameters(const Parameters& p) noexcept;      // audio-thread safe, click-free (section 5.19)
const Parameters& GetParameters() const noexcept;
int  LatencySamples() const noexcept;
double VuDecibelsLeft() const noexcept;
double VuDecibelsRight() const noexcept;
void ProcessStereo(double* left, double* right, int numSamples) noexcept;
void ProcessStereo(float* left, float* right, int numSamples) noexcept;
void ProcessMono(float* samples, int numSamples) noexcept;
```

Added:

```cpp
double GainReductionDb() const noexcept;     // >= 0, larger lane, held over the last block; 0 when the compressor is off
double TransportSpeed() const noexcept;      // 1 running, 0 stopped, the ramp between
int    OversamplingFactor() const noexcept;
const QualityPlan& Plan() const noexcept;
static constexpr int kMaxLatencySamples = 39 + 64 + 772;   // 384 kHz Master
```

`ProcessMono` runs the pair kernel with lane 1 fed zero and its noise gains
zero; crosstalk, stereo decode and the differential transport terms are skipped.

### 4.5 Perceptual curves

Each macro maps through one `inline` function in `TapeSpecs.h`, evaluated in
`SetParameters` (never per sample). `u` is the parameter clamped to [0, 1].

| Parameter | Mapping | 5 % | 12 % | 20 % | 35 % | 50 % | 100 % |
|---|---|---|---|---|---|---|---|
| `flux` | drive dB `= 3u + 15u^2` | 0.19 | 0.58 | 1.2 | 2.9 | 5.3 | 18 |
| `wowFlutterDepth` | multiplier of the machine's nominal deviation `m = (u / 0.12)^1.75` | 0.22 | 1.0 | 2.4 | 6.5 | 12 | 41 |
| `amFlutterDepth` | peak AM `= 0.03 u^1.5` | 0.03 % | 0.12 % | 0.27 % | 0.62 % | 1.1 % | 3 % |
| `compression` | threshold `= +6 - 18u` dB VU, ratio `= 1 + 3u^2`, knee 12 dB | 1.01:1 | 1.04:1 | 1.12:1 | 1.37:1 | 1.75:1 | 4:1 |
| `transformerDrive` | core level offset `= 24 (u - 0.5)` dB | -10.8 | -9.1 | -7.2 | -3.6 | 0 | +12 |
| `age` | event rate `3u^2` /s per lane at 15 in/s, static spacing `2.5u^2` um, hiss `+3u` dB | 0.0075 /s | 0.043 | 0.12 | 0.37 | 0.75 | 3 |
| `chew` | event rate `1.5u^2` /s, depth to `5 + 45u` um | 0.004 /s | 0.02 | 0.06 | 0.18 | 0.38 | 1.5 |

Reasoning for the shapes [estimate]: `flux` 0.35 lands at 2.9 dB, within
0.3 dB of today's 3.15 dB, while the top reaches 18 dB instead of 9. The wow
exponent is set so the default 0.12 is the machine's own figure, 0.05 is a
quarter of it, and 1.0 reaches about 40 times (a nominal 0.03 % becomes 1.2 %).
`linkIo` compensation stays `-inputDb - 0.65 * driveDb` [estimate, as today].

## 5. Formulations

Conventions: amplitude 1.0 is 0 dBFS; 0 VU is -18 dBFS (0.1259 peak);
`fs` is the host rate, `fsN = N * fs`; `v` is tape speed in m/s;
`k = 2 pi f / v` is the recorded wavenumber; `sinc(x) = sin(pi x) / (pi x)`.

### 5.1 Levels

```
g_line = dB(inputDb)
g_cal  = dB(18 - calibrationLevelDb)                    // as today
g_rec  = dB(driveDb(flux)) * g_cal
g_out  = dB(outputDb + (linkIo ? -inputDb - 0.65 * driveDb(flux) : 0)) / g_cal
```

All four are smoothed per sample (`control::OnePoleSmoother`, 15 ms, as today).
TrueStereo multiplies lane gains by `dB(-/+ 0.12 * stereoDeviation)` [estimate,
as today].

### 5.2 Iron transformer (`IronPair`, 1x)

A transformer driven from a zero-impedance source does not distort: the
secondary voltage follows the primary whatever the core does. Distortion comes
from the magnetising current, nonlinear in flux, dropping across the source
resistance. With core flux `phi`, magnetising current `i_m(phi)` and source
resistance `R`:

```
d(phi)/dt = x - R * i_m(phi)          flux integrator
y         = d(phi)/dt                 the differentiator: the output is the flux derivative
```

The output is the derivative of the flux, obtained algebraically from the state
equation; no numerical differentiator exists to ring or lose precision. In the
normalised state `u = phi / phi_s`:

```
du/dt = x / phi_s - w_c * (g(u + u_0) - g(u_0))
y     = x - w_c * phi_s * (g(u + u_0) - g(u_0))
g(u)  = u + beta * u^3                                   // inverse B-H curve of the magnetising branch
w_c   = 2 pi * cornerHz
phi_s = 0.1259 * dB(kneeVuAt30Hz - 24 (transformerDrive - 0.5)) / (2 pi * 30)
```

`u_0` is the core's standing magnetisation (remanence, or DC in a single-ended
stage); subtracting `g(u_0)` keeps the idle state at zero and leaves the
asymmetry, which is what produces even harmonics.

Small-signal behaviour is a first-order high-pass at `cornerHz`. For a sine of
frequency `f` reaching normalised flux `u`, first-order perturbation gives

```
HD3 ~ (f_c / f) * beta * u^2 / 4            HD2 ~ (f_c / f) * 3 * beta * u_0 * u / 2
```

Since `u` falls as `1/f`, HD3 falls as `1/f^3`: the colour is low-frequency
thickening and nothing at 1 kHz. This is the "transformer sweetening" range.
Driven far past the knee the flux stops growing and the output collapses
between polarity reversals, as a saturated core does.

Discretisation, trapezoidal with `h = 1 / (2 fs)`, state `s`:

```
solve   F(u) = u - s - h * (x / phi_s - w_c (g(u + u_0) - g(u_0))) = 0
start   u = (s + h x / phi_s) / (1 + h w_c)                 // the linear solution
Newton  u <- u - F / F',   F' = 1 + h w_c (1 + 3 beta (u + u_0)^2)     // F' >= 1 always
        ironIterations times (2, or 3 in Master)
y = x - w_c phi_s (g(u + u_0) - g(u_0))                     // from the converged u, no cancellation
s <- u + h * (y / phi_s)
```

It runs at host rate without oversampling. The nonlinear term is weighted by
`1/f^3`, so its products sit at low frequency; test T14 holds the aliases under
-120 dBFS.

**Zero-cost bypass.** `MachineSpec::inputIron.present == false` (OpAmp24,
MasterHalf) means the stage is not executed: one branch per block, no state
touched.

Constants: `beta = 1/3` [estimate: the cubic term of a tangent-like inverse
magnetisation curve; it puts 1.4 % HD3 at the knee with a 5 Hz corner at
30 Hz, the order a line transformer's data sheet quotes at its rated level].
Corner, knee and offset per machine in section 6.3, all [estimate].

### 5.3 Record amplifier and record EQ (Nx)

`InputCircuitStage` and `ParallelHarmonicExciter` keep their equations. They
move to `Double2` and take threshold, asymmetry, wet gain and clip level from
`MachineSpec` (Swiss24 = today's constants: 0.65, 0.22, 0.06, 1.35).

`EmphasisFilter` keeps its structure (`OnePoleSection` pole-zero pairs,
`SetReciprocalOf` for the exact inverse) and reads `GetEmphasisSpec`:

| Standard | 3.75 in/s | 7.5 in/s | 15 in/s | 30 in/s |
|---|---|---|---|---|
| `Nab` | 3180 + 90 us | 3180 + 50 us | 3180 + 50 us | 17.5 us |
| `Iec1` | 3180 + 90 us | 70 us | 35 us | 17.5 us |
| `Iec2` | 3180 + 120 us | 3180 + 50 us | 3180 + 50 us | 17.5 us |

Turnover frequencies `1 / (2 pi tau)`: 3180 us = 50.05 Hz, 120 us = 1326.29 Hz,
90 us = 1768.39 Hz, 70 us = 2273.64 Hz, 50 us = 3183.10 Hz, 35 us = 4547.28 Hz,
17.5 us = 9094.57 Hz.

Tags: 50, 70, 35, 3180 us [spec: NAB 1965, IEC 60094-1]. 17.5 us at 30 in/s
[spec: AES], used for all three standards as today (0.27.1's contract; the
historical IEC1 value at 30 in/s is 35 us, see section 10). 90 us at 3.75 in/s
[spec: IEC 60094-1 and NAB]. 120 us at 3.75 in/s [spec: the earlier DIN 45513
curve for 9.5 cm/s; confirm the edition before typing it in]. `Iec2` at 7.5 and
15 in/s equals `Nab` [spec: IEC 60094 names the NAB curve IEC2]. The 3180 us
shelf is bounded at 18 Hz and the HF zero's pole sits at `min(38 kHz, 0.42 fsN)`
[estimate, both as today].

What the table gives is the flux the tape must carry for a flat input, and the
filter is the record current that leaves it (0.31.0; until then both sections
ran the other way between standards):

- **3180 us** is a bass boost in the record chain, bounded at 18 Hz: zero at
  50.05 Hz, pole at 18 Hz, unity above (+2.5 dB at 50 Hz, +8.9 dB at DC).
  Playback takes it off again. So a NAB machine drives the oxide harder in the
  bass than an IEC1 machine and plays back with less low-frequency noise.
- **The HF zero** is the record current's. The flux curve is flat to
  `1 / (2 pi tau)` and falls above it; the current is that curve over the
  record loss, and the loss belongs to the speed. Each speed has a reference
  constant, NAB's (90, 50, 50, 17.5 us), whose zero sits at its own turnover:
  the alignment T88 and T89 hold. Another constant at that speed asks for the
  reference current times the ratio of the two flux curves, whose asymptote is
  a zero at `f_ref^2 / f_std` (`RecordZeroHz`): IEC1 at 15 in/s 2228.17 Hz,
  IEC1 at 7.5 in/s 4456.34 Hz, the 120 us curve at 3.75 in/s 2357.85 Hz. A
  shorter constant so puts more HF on the tape: it saturates sooner there and
  its playback boosts the oxide's noise less.

Why emphasis before the hysteresis is the right abstraction: the reference
constant grows as speed falls, so the slower the tape, the more HF the record
side must push into the oxide, and the earlier HF saturates. HF headroom
against speed comes from this table and needs no extra stage.

**Since 0.32.0** the HF section is the standard's flux curve over the
coating's thickness loss, and the two paragraphs above on the HF zero and
its 38 kHz pole no longer describe it. A standard fixes the flux for a flat
input: flat to its turnover `f_std = 1 / (2 pi tau)` and falling above. The
flux a coating `d` thick leaves is its magnetisation less the thickness loss,
which Wallace's `(1 - e^-kd) / kd` is within 1 dB of a pole at
`f_T = v / (2 pi d)`. So the drive an aligned machine gives the oxide is

```
E(f) = (1 + j f / f_T) / (1 + j f / f_std)          preHF; deHF is its exact reciprocal
```

At 15 in/s on 14 um, `f_T` is 4331 Hz against NAB's 3183 Hz: the oxide is
driven 2.2 dB less at 10 kHz than at 1 kHz. At 7.5 in/s `f_T` halves and it
is driven 2.7 dB more. The earlier zero at the turnover with a 38 kHz pole
drove it 10.4 dB more at 10 kHz at 15 in/s, and the treble saturated about
4 dB under the tape makers' sheets (T91).

`eraseMakeUp`, record side only, makes up what the self-erasure pole takes at
rest (5.5): a zero at that pole's resting corner `f_se` (bias 0, nominal
speed) and a pole at `min(2 f_se, 0.42 fsN)` [estimate: 6 dB of make-up at
most], so an aligned machine plays back flat to within the closing pole:
0.7 dB down at 16 kHz at 15 in/s and 2.1 dB at 7.5 in/s. **Since 0.33.0** the
pole is at `kEraseMakeUpRatio f_se`, 3 (9.5 dB at most; 0.3 and 1.0 dB down):
with the pole an octave up, Classic60s and its electronics stood outside
Ampex's +/-2 dB to 15 kHz at 7.5 in/s for the AG-440B (T92). The three corners
(`EmphasisHfCorners`) glide over 20 ms when speed, standard or coating
changes (5.19).

### 5.4 Hysteresis (`HysteresisPair`, Nx, `Double2`)

State per lane: magnetisation `M`, previous field `H_prev`. Field
`H = driveScale * x` with `driveScale = 2.8` [estimate, as today].

**Since 0.32.0** `TapeMachine` sets the coating's demagnetising field in
place of the weak positive coupling: `alpha = -kOxideDemagnetising a / M_s`
with `kOxideDemagnetising = 20`, and `coercivityK` four times 0.31.1's (the
recording is nearly anhysteretic, as AC bias leaves it). The sheared curve is
straight most of the way up and then turns over a short knee, the shape a
tape's distortion against level has. Both are the least-squares fit to RMG
SM 468's sheet at 15 in/s [fit to spec]: 1.7 dB rms over its ten points of
third harmonic against level, where the earlier curve was 5.2 dB off (twice
the sheet's distortion at reference level, and 4.4 dB from 1 % to 3 % where
the sheet has 3.5). `driveScale` is `kCalibratedOxideDriveScale = 3.402`
times `SpeedMolDb` undone ([spec] the sheet's 3 % MOL is 4.5 dB lower at
7.5 in/s; [estimate] 9 dB at 3.75), and `M_s` and `a` are re-pinned so every
formulation's MOL at 15 in/s stays where it was, except the 468's, which its
sheet puts 1.5 dB over the 456's. `JilesAthertonCore` keeps 0.015 and 2.8.

With the knee this short, a hot treble tone can move the field by many `a`
in one sample, where Newton's four steps no longer converge (0.022 M_s left
at 20 kHz, 12 dB over the alignment level, 4x). `Process` takes any lane's
step larger than `kMaxFieldStep = 6 a` in up to `kMaxParts = 8` equal parts
(T23: within 0.02 M_s of a 64 times finer path to 18 dB over, Nr4 and Nr8
alike). Ordinary programme never takes the branch.

**Equations** (Jiles-Atherton 1986, in the arrangement of Chowdhury 2019):

```
Q      = (H + alpha * M) / a
M_an   = M_s * L(Q)
Delta  = M_an - M
delta  = sign(dH)                               // +1 or -1
delta_M = 1 if delta * Delta > 0 else 0
D1     = (1 - c) * delta * k - alpha * Delta
phi1   = (1 - c) * delta_M * Delta / D1
phi2   = c * (M_s / a) * L'(Q)
D2     = 1 - alpha * phi2
g(H, M, delta) = dM/dH = (phi1 + phi2) / D2
```

`M_s, a, k, c` come from `FormulationSpec` and the bias mapping below;
`alpha = 0.015` [reported: mean-field coupling in the range fitted for tape
oxides; as today].

**Langevin function and derivatives.** With `E = Exp(-2 |Q|)`, which lies in
(0, 1] and cannot overflow, and `r = 1 / (1 - E)`:

```
coth|Q|  = (1 + E) * r                           // the overflow-safe 1 / Tanh
csch^2 Q = 4 * E * r^2                           // no cancellation at large |Q|
L(Q)   = sign(Q) * (1 + E) * r - 1 / Q
L'(Q)  = 1 / Q^2 - 4 E r^2
L''(Q) = sign(Q) * 8 E (1 + E) r^3 - 2 / Q^3
```

Series fallback for `|Q| < 0.05`, where the closed form divides by a vanishing
`1 - E` and `Q`:

```
L(Q)   = Q * (1/3 - Q^2 * (1/45 - Q^2 * (2/945 - Q^2 / 4725)))
L'(Q)  = 1/3 - Q^2 * (1/15 - Q^2 * (2/189 - Q^2 / 675))
L''(Q) = -Q * (2/15 - Q^2 * (8/189 - Q^2 * (2/225)))
```

The truncation error at 0.05 is below 1e-16. In `Double2` both branches are
computed, the closed form on `Q` moved to 0.05 in magnitude where it is
smaller, and `SelectGreater(Abs(Q), 0.05, closed, series)` picks per lane. One
`math::Exp(Double2)` and two divisions per evaluation.

**Analytic Jacobian** (`delta`, `delta_M` held):

```
kappa        = alpha * M_s * L'(Q) / a
d(phi1)/dM   = (1 - c)^2 * delta_M * delta * k * (kappa - 1) / D1^2
d(phi2)/dM   = c * alpha * M_s * L''(Q) / a^2
dg/dM        = (d(phi1)/dM + (1 + alpha * g) * d(phi2)/dM) / D2
```

**Integration over the field, not over time.** `dM = g dH`, so one sample is
an integral from `H_0 = H_prev` to `H_1 = H`, with `dH = H_1 - H_0` and
`delta = sign(dH)`. No time-derivative estimator of `H` is needed, which removes
the Nyquist ringing a trapezoidal differentiator has. `dH = 0` leaves `M` alone.

```
Rk2   k1 = dH g(H_0, M_0);  M_1 = M_0 + dH g(H_0 + dH/2, M_0 + k1/2)            // today's midpoint rule
Rk4   k1 = dH g(H_0, M_0);          k2 = dH g(H_0 + dH/2, M_0 + k1/2)
      k3 = dH g(H_0 + dH/2, M_0 + k2/2);  k4 = dH g(H_1, M_0 + k3)
      M_1 = M_0 + (k1 + 2 k2 + 2 k3 + k4) / 6
Nr    implicit trapezoid:  F(M) = M - M_0 - (dH/2) (g_0 + g(H_1, M))
                           F'(M) = 1 - (dH/2) dg/dM(H_1, M)
      g_0 = g(H_0, M_0, delta), from L and L' cached at the end of the previous sample
      predictor M = M_0 + dH g_0
      iterate M <- M - F / F'      4 times (Nr4) or 8 times (Nr8)
```

Both lanes always run the same number of iterations. An early exit is allowed
after the second iteration when both lanes have `|step| <= 1e-12 M_s`; the
result must match the full count within that tolerance, and budgets in
section 8 are stated without the exit.

**Guards** (each lane-wise, by select, no branches):

- `|D1| < 1e-6` takes `+/-1e-6` with the sign of `delta` (as today).
- `g` is clamped to `[0, 4 M_s / a]` (as today): Jiles-Atherton can return a
  negative susceptibility just after a reversal, which is unphysical.
  Where the clamp is active `dg/dM = 0`.
- `M` is clamped to `+/-1.25 M_s` and flushed below `1e-18`.

**Bias mapping** [estimate, as today]:

```
a = a_spec * Max(0.3, 1 + 0.30 bias)      k = k_spec * Max(0.2, 1 - 0.25 bias)
c = Clamp(c_spec + 0.08 bias, 0.45, 0.92)
outScale = 1 / (driveScale * chi),  chi = chi_0 / Max(0.1, 1 - alpha chi_0),  chi_0 = c M_s / (3 a)
```

TrueStereo offsets bias by `-/+ 0.03 * stereoDeviation` per lane (as today).
Output: `y = outScale * DcBlock3Hz(M)`.

### 5.5 Self-erasure pole (`SelfErasure`, Nx)

At short wavelengths and high level the recording erases itself. It is a
one-pole low-pass whose corner falls with the envelope:

```
env   = follower(|x|), attack 2.5 ms, release 45 ms                  // per sample, as today
f_0   = Clamp(16500 - 4500 bias, 7500, 26000) * (v / 0.381)          // a wavelength: scales with speed
f_c   = Min(0.45 fsN, Max(f_0 * 4500 / 16500, f_0 / (1 + 1.2 env)))
```

Today `dynHfShelf.SetLowPass(fsOs, dynCut)` runs once per oversampled sample
per channel and calls `math::Tan` each time. The replacement is a trapezoidal
(TPT) one-pole, `filters::OnePolePair`, whose coefficient is refreshed at
control rate:

```
every 16 Nx samples:  g = Tan(pi f_c / fsN) per lane (exact prewarp);  G_target = g / (1 + g)
per sample:           G += (G_target - G_start) / 16;  y = lowpass.Low(x) with SetStep(G)
```

A TPT state is the integrator's own, so moving `G` does not click. The envelope
has a 2.5 ms attack; a 16-sample hold at 192 kHz is 0.08 ms. Cost falls from
one `Tan` per lane per sample to one per lane per 16. Constants [estimate, as
today], the speed scaling [estimate: self-demagnetisation depends on
wavelength, so its corner frequency is proportional to speed].

**Since 0.32.0** the corner is `f_0 / sqrt(1 + (sensitivity env)^2)`: it
leaves `f_0` as the square of the level and then falls in proportion to it,
where `f_0 / (1 + sensitivity env)` starts falling at once. The
sensitivities are 8 times 0.31.1's [fit to spec]: on the 468 they put the
most a 10 and a 16 kHz tone play back at within 1 dB of RMG SM 468's sheet at
7.5, 15 and 30 in/s (T91), and the other formulations keep their ratios to it
[sibling]. With the first-order law that sensitivity took 0.9 dB at 16 kHz
from a tone 12 dB under the alignment level, where a tape is still linear.
The record equaliser makes up the pole at rest (5.3).

### 5.6 Behavioral engine (Eco)

Unchanged equations: `ComplementarySplit3` HF band through `SoftClipP4`, two
`BandPassSplit2` bands through `SoftClipP4`, `PolyAtanClip`, then
`DualContourMorph` at host rate. Packed as `Double2`. Its head response uses
the same S11 and S12 as the Physical engine.

Since 0.31.0 its level follows the Physical engine's: the signal enters the
shapers scaled by `driveScale = 0.3126 * saturationMs^0.367` and leaves
divided by it [fit to the Jiles-Atherton engine], which puts 3 % THD at 1 kHz
within 0.4 dB of that engine's on all six formulations (T88), and the HF
band's ceiling is 1.10 times `hfClipThreshold` (10 kHz squash within 1.3 dB
of the self-erasure pole's from 7.5 to 30 in/s). Until then Eco reached 3 %
about 10 dB early, so one patch sounded far more driven at Eco.

Since 0.31.1 its small-signal treble follows the Physical engine's too: the
shapers' output passes a one-pole low-pass at `SelfErasure`'s resting corner
(matched to the analogue pole at 10 kHz, since at 30 in/s the corner is near
Eco's Nyquist) and then `OverbiasShelf`. Eco minus Physical at -40 VU is
within 0.5 dB from 5 to 16 kHz at every speed and bias (T88); it was 2.6 dB
bright at 16 kHz at 15 in/s, 6 dB at 7.5 and 11 dB at 3.75.

Since 0.32.0 it follows the refitted Physical engine [fit]: `driveScale =
0.2825 * saturationMs^0.112` with `SpeedMolDb` undone (3 % THD at 1 kHz
within 0.4 dB of that engine's on every formulation and at every speed, T88
and T91), and the HF band's ceiling is `hfClipThreshold * HfCeiling(speed)`,
which centres the most a treble tone plays back at on that engine's: within
1.5 dB at 10 kHz and at the next tone the sheets give, on the four
higher-output formulations (1.8 dB on all six). Its ceiling is one level for
the whole band, so it sits about 1 dB under the Physical engine's at 10 kHz
and 1 dB over it at 16 kHz.

### 5.7 Loss FIR (`WallaceLoss`, `LossFir`, 1x)

**Wallace's three factors**, zero-phase and real:

```
W(f; d, t, g, v) = Exp(-k d) * (-Expm1(-k t) / (k t)) * sinc(1.12 g f / v),      k = 2 pi f / v
```

- Spacing `d`: `Exp(-k d)`, 54.6 dB per wavelength of separation [reported: Wallace].
- Coating thickness `t`: `(1 - e^(-kt)) / (kt)`, 1 as `kt` goes to 0 [reported: Wallace].
- Gap `g`: nulls where the wavelength equals the effective gap. Effective gap
  is 1.12 times the mechanical gap [reported: Westmijze].

**Azimuth aperture.** A gap tilted by `theta` spans `w sin(theta)` along the
tape across a track of width `w`:

```
S_az(f) = sinc(w * sin|theta| * f / v)              first null at f = v / (w sin|theta|)
```

Example: `w` = 2.1 mm, `theta` = 0.5 degrees, 3.75 in/s gives a null at 5.2 kHz.

**Alignment.** A machine's playback equaliser is aligned to cancel its own
nominal losses; what one hears is the *deviation* from the aligned state. The
FIR realises

```
A(f) = W(f; d, t, g, v) * S_az(f) * C(f)
C(f) = Min(1 / W(f; d_ref, t_ref, g_ref, v_ref), dB(24))
d    = nominalSpacing + headSpacingMicrons + 2.5 age^2 um  (+/- 0.05 um * stereoDeviation per lane)
g    = headGapMicrons, or the machine's repro gap (Repro) or sync gap (Sync)
t    = coatingMicrons, or the formulation's coating
```

| `autoCal` | Reference geometry | Effect |
|---|---|---|
| true | The machine's nominal spacing, the path's head, the formulation's coating, at the **current** speed | Realigned on every speed, formulation or path change. A clean machine is flat until the 24 dB ceiling is reached: at 15 and 30 in/s to beyond 20 kHz, at 7.5 in/s to about 20 kHz, at 3.75 in/s to about 11 kHz, then drooping. Azimuth, added spacing and age are never compensated. |
| false | Nominal spacing, repro head, Flux250 coating, at **15 in/s** | Aligned once and left. Slowing to 3.75 in/s exposes `W(v/4) / W(v)`: about -10 dB at 5 kHz and -14 dB at 10 kHz (Swiss24, Flux250), the slow-speed HF loss. 30 in/s runs bright up to the ceiling. The trim dials act as today. |

The 24 dB ceiling [estimate: the lift a playback equaliser has at the top of
the band, the standard's shelf plus its trimmer; a 50 us shelf alone is 16 dB
at 20 kHz]. When `A(f)` is 1 within 1e-9 at every design point the FIR takes
its **identity path**: one ring read at delay `L`, bit-exact, no multiplies.
This is the case for a clean, aligned machine at 15 and 30 in/s, the mastering
default.

**Design.** Type-I linear phase, `N = 2L + 1` taps, on a grid of `K = 4(N - 1)`
intervals, `w_j = pi j / K`, `f_j = w_j fs / (2 pi)`:

```
h_m = (1/K) * ( A_0 / 2 + sum_{j=1}^{K-1} A_j cos(m w_j) + A_K (-1)^m / 2 ),     m = 0 .. L
scale all h_m so that h_0 + 2 sum_{m=1}^{L} h_m = A(0) = 1
```

This is the truncated cosine series of `A`, the least-squares fit for the
length. `cos(m w_j)` comes from a `2K`-entry table filled in `Prepare()`
(index `m j mod 2K`), so the design makes no trigonometric call beyond the
`K + 1` evaluations of `A`. Cost at 33 taps: 129 response points and about
2200 multiply-adds. The design runs at the start of a block, at most once per
crossfade; if `Tools/Benchmark.cpp` shows it above 25 us at 129 taps, split it
across blocks before starting the fade.

Accuracy. The spacing term has a cusp at DC (its impulse response is a
Lorentzian with `1/t^2` tails), so truncation error grows with
`a = d_eff fs / v`, the excess spacing in samples of tape travel:

| Regime | Bound on `|A_fir - A|`, where `A >= -40 dB` |
|---|---|
| `a <= 0.4` (mastering: up to 3 um at 15 in/s, 48 kHz) | 0.1 dB |
| `0.4 < a <= 3` (degradation) | 1.0 dB |

**Runner.** History is a `Double2` ring (capacity 256, mirrored so reads are
contiguous). Taps are `Double2` because lanes differ in spacing.

```
y[n] = c_0 x[n - L] + sum_{m=1}^{L} c_m (x[n - L - m] + x[n - L + m])         // L + 1 multiplies, 2L adds
```

**Retune.** A new tap set fades in over 20 ms on `control::PendingCrossfader`
(smoothstep weight `w`, one pending request held while a fade runs):
`c_m = c_old + w (c_new - c_old)`, updated per sample. A FIR is linear in its
taps, so this *is* the crossfade of the two filters' outputs, at the cost of
one extra multiply-add per tap during the fade and nothing after it.

### 5.8 Head bump (`HeadBump`, 1x)

The contour effect is a wavelength effect of the head's pole face:

```
f_b    = v / bumpWavelength * (Sync ? 1.2 : 1) * (1 -/+ 0.015 stereoDeviation)
peak   : peaking EQ at f_b,        bumpGainDb, bumpQ
dip    : peaking EQ at 2.25 f_b,   dipGainDb,  dipQ
rolloff: first-order high-pass at 0.3 f_b
```

Two `filters::BiquadPair` and one `filters::OnePolePair`. Retunes use
`Retune`, which keeps state. Swiss24's 5.6 mm gave 68 Hz at 15 in/s (0.27.1's
value), 34 Hz at 7.5, 136 Hz at 30, 17 Hz at 3.75; since 0.33.0 it is 7.1 mm,
54 Hz at 15 in/s (6.2). The 1.2 Sync factor is the
mean of today's table (82/68, 135/115, 50/42) [estimate: a record head's
shorter pole face]. The 2.25 ratio [estimate, as today]. The roll-off at
`0.3 f_b` [estimate: output falls once the wavelength exceeds the head, giving
the 40 Hz corner 30 in/s machines are known for and 20 Hz at 15 in/s].

### 5.9 Azimuth skew

Two gaps a distance `p` apart along the head's gap line, tilted by `theta`,
meet the same recorded instant at different times:

```
dt_LR = trackPitch * sin(theta) / v                   // seconds, signed
```

`sin` is exact when `p` is the head's own track pitch (measured along the gap
line), which is how `MachineSpec::trackPitchM` is defined. It is realised in
the transport delay's read positions (lane 0 at `-dt/2`, lane 1 at `+dt/2`), so
it costs nothing. Example: Broadcast, 0.25 degrees, 7.5 in/s gives 96 us, 4.6
samples at 48 kHz. Changes slew at no more than 0.05 % of a sample per sample.
The same `theta` feeds `S_az` in 5.7. In MidSide the skew lies between the mid
and side tracks, as it would on tape.

### 5.10 Tilt (`TiltPair`, 1x)

```
H_pre(s)  = (G s + w_p) / (s + G w_p),   G = dB(tiltDb),  w_p = 2 pi tiltPivotHz
H_post(s) = 1 / H_pre(s)                 // the same form with 1/G
```

Gain `1/G` at DC, `G` at high frequency, exactly 1 at the pivot. Bilinear with
prewarp at the pivot, on `OnePoleSection` pairs; the post filter is
`SetReciprocalOf(pre)`, the algebraic inverse, so pre times post is 1 to
rounding (as the emphasis pair is, checked to 1e-9 dB). Positive tilt pushes HF
into the tape and takes it back afterwards: flat small-signal response, more HF
saturation, less hiss. `tiltDb` is ramped per block. Both filters are skipped
at 0 dB with the ramp settled.

### 5.11 Compressor (`TapeCompressor`, 1x)

Feed-forward, log domain, computed every 16 samples from the block's peak
`p = Max(|x|)`; lanes separate in TrueStereo, the larger lane for both in
Linked and MidSide.

```
x_G = 20 log10(p),   via math::Log2Fast
static curve (Giannoulis et al.), threshold T, ratio R, knee W = 12 dB:
    2 (x_G - T) < -W      y_G = x_G
    2 |x_G - T| <= W      y_G = x_G + (1/R - 1) (x_G - T + W/2)^2 / (2 W)
    otherwise             y_G = T + (x_G - T) / R
c   = x_G - y_G                                      // >= 0, wanted reduction in dB
fast = c > fast ? a_A fast + (1 - a_A) c : a_R fast + (1 - a_R) c
slow = AR(fast; attack 150 ms, release 6 * compressionReleaseMs)
GR   = Max(fast, 0.7 slow)                           // dB
gain = Exp2((makeup - GR) / 6.0206),  ramped linearly across the 16 samples
```

`a_A`, `a_R` are the exact one-pole coefficients for the control interval.
The slow follower is what makes release program dependent: after a sustained
passage the gain recovers on the slow time constant, after a transient on the
fast one. `T = -18 + (6 - 18u)` dBFS and `R = 1 + 3u^2` (section 4.5);
`makeup` is half the static reduction at +6 dB VU. Knee 12 dB, the 0.7 weight
and the 150 ms slow attack [estimate: a wide knee and low ratio are how tape
compresses; the dual release follows the "auto release" practice of bus
compressors].

**Zero CPU when off.** `compression == 0` and `GR < 1e-6` skips the stage; one
branch per block. `GainReductionDb()` reports the block's largest `GR`.

### 5.12 Transport (`TransportModulator`, `TransportDelay`, 1x)

**Speed deviation becomes delay.** With fractional speed error `e(t)`, the
time displacement is its integral. All amplitudes are speed deviations taken
from `MachineSpec` at 15 in/s and scaled by

```
A = m(wowFlutterDepth) * Sqrt(0.381 / v)          // slower tape flutters more [estimate: data sheets quote 1.4 to 2x per halving]
g_w = Min(1, 1 - wowFlutterBalance),  g_f = Min(1, 1 + wowFlutterBalance)
```

Components, all **common to both lanes** (one tape, one capstan):

| Component | Speed deviation | Delay contribution |
|---|---|---|
| Wow, random | Ornstein-Uhlenbeck, `sigma = A g_w wowSigma`, corner 0.5 Hz | leaky integral, leak corner 0.1 Hz |
| Wow, reel once-around | `A g_w reelDeviation` at `f_r = v / (2 pi reelRadius)` | sine, amplitude `e / (2 pi f_r)` |
| Flutter, capstan | `A g_f capstanDeviation` at `f_c = v / (pi capstanDiameter)`, plus 0.3 of it at `2 f_c` | sines |
| Flutter, pinch roller | `A g_f rollerDeviation` at `f_p = v / (pi rollerDiameter)` | sine |
| Flutter, random | Ornstein-Uhlenbeck, `sigma = A g_f flutterSigma`, corner 12 Hz | leaky integral, leak corner 0.1 Hz |

Rotation rates follow from geometry, so they scale with speed: Swiss24 at
15 in/s gives 0.61 Hz (reel), 12.1 Hz (capstan), 3.79 Hz (roller); today's
fixed 0.55 and 3.80 Hz are these at one speed.

Exact updates at the control interval `T_c = 16 / fs` (Gillespie), so the
statistics do not depend on the sample rate:

```
e   <- e * Exp(-T_c / tau) + sigma * Sqrt(1 - Exp(-2 T_c / tau)) * N(0, 1)        // math::Random::Gaussian
tau_d <- tau_d * Exp(-T_c / T_l) + T_l * (1 - Exp(-T_c / T_l)) * e                // leaky integral
stationary sigma of tau_d = sigma * T_l * Sqrt(tau / (tau + T_l))                 // used for the excursion budget
```

**Differential terms** (TrueStereo only, scaled by `stereoDeviation`; zero in
Linked and MidSide):

- Weave: the tape wanders across the head, which is a moving azimuth. An
  Ornstein-Uhlenbeck angle, `sigma = A weaveSigmaRadians stereoDeviation`,
  corner 1.5 Hz, added to `theta` in the skew formula of 5.9. At Swiss24
  defaults this is well under 1 us between lanes: stereo life without image
  movement.
- Scrape: the tape's longitudinal resonance excited by friction at the head.
  White noise through a resonator (`BiquadPair`, `scrapeHz`, `scrapeQ`),
  per sample, rms time displacement `A * 2 scrapeDepth * scrapeSigmaSeconds`.
  Lane noise is `Sqrt(1 - rho^2)` independent plus `rho` common with
  `rho = 1 - 0.5 stereoDeviation` (TrueStereo), 1 otherwise. A 40 ns rms
  displacement is 2.5 mrad rms of phase on a 10 kHz tone: sideband power
  52 dB under the tone, and 20 dB lower per decade down in frequency.

**Delay per lane:**

```
delay_j = L_transport + O + tau_common +/- (dt_LR + dt_weave) / 2 + tau_scrape_j        // in samples
```

Slow terms are computed at control rate and ramped linearly per sample; scrape
is per sample.

**Excursion budget.** `P = 4 sigma(tau_d, wow) + 4 sigma(tau_d, flutter) +`
the periodic amplitudes. Negative excursion available without added delay is
`E = L_transport - guard`, `guard = transportTaps / 2 + 1` (83 samples, 1.7 ms,
at 48 kHz in Master). The centre offset is `O = Max(0, P - E)`, slewed at no
more than 0.5 % of a sample per sample. For Swiss24 at 15 in/s, `P` stays
under `E` up to depth 0.22: the mastering range has no offset and the wet
signal sits exactly at the reported latency. `tau_common` passes through
`x / Sqrt(1 + (x / P_max)^2)` with `P_max = (capacity - L_transport - 2 guard) / 2`,
so the read can never leave the ring. Capacity is 16384 samples per lane
(`P_max` 169 ms at 48 kHz, 83 ms at 96 kHz, 41 ms at 192 kHz). The heaviest
settings, 3.75 in/s at depth 1, need about 51 ms each way on Swiss24 and about
130 ms on Classic60s; where that exceeds `P_max` the soft limit acts and the
wow is proportionally shallower.

**Reads.**

| Condition | Read |
|---|---|
| Every modulator zero, `theta` = 0, `O` = 0 | Integer tap at `L_transport`: one load, bit-exact delay |
| Eco | 4-point Hermite (`filters::InterpolateHermite3`) |
| Studio | Kaiser sinc, 16 taps x 256 phases |
| Master | Kaiser sinc, 32 taps x 256 phases |

The two `filters::KaiserSincTable` members are filled in `Prepare()`.

**Lazy-clear ring.** `detail::LazyRing<T, Capacity>`: a ring with a `filled`
count that saturates at `Capacity`. `Reset()` sets the write index and `filled`
to zero and returns. While `filled < Capacity` a read takes a guarded path that
returns zero for any tap older than `filled`; afterwards it takes the plain
path. Transport, dry and brake rings all use it. This is what makes `Reset()`
O(1) (today it fills 131 KB).

### 5.13 AM contact flutter (`AmFlutter`, 1x)

```
gain = 1 + amPeak * (0.6 * sin(2 pi f_c t) + 0.4 * n(t)),   amPeak = 0.03 * amFlutterDepth^1.5
```

`n` is a unit-variance Ornstein-Uhlenbeck process, corner 8 Hz; `f_c` is the
capstan rate. Common to both lanes. One multiply per frame; skipped at depth 0.
The 0.6/0.4 split [estimate].

### 5.14 Dropouts (`Dropouts`, 1x)

A dropout is a moment of extra head-to-tape spacing, so it follows Wallace's
spacing law: `Exp(-2 pi f d / v)`, HF first. Realised per event as a morph
between the signal and a two-pole low-pass:

```
y = x + w(t) * (LP2(x) - x)
LP2: two cascaded TPT one-poles (OnePolePair), corner f_x = 0.0857 * v / d_peak      // -3 dB where the spacing law is -3 dB
w(t): raised cosine over the event's duration T = length / v
```

The two-pole form matches the exponential within 3 dB up to
`f = v / (2 pi d_peak)` and is shallower above; that is accepted for a
transient. Events are drawn every 32 samples, probability `rate * 32 / fs`.

| | `age` (per lane, independent) | `chew` (both lanes, lane depth x 0.7 to 1.0) |
|---|---|---|
| Rate | `3 age^2 * (v / 0.381)` per second | `1.5 chew^2 * (v / 0.381)` per second |
| Peak spacing | log-uniform in [1, 1 + 14 age] um | log-uniform in [5, 5 + 45 chew] um |
| Length on tape | log-uniform in [0.3, 3] mm | log-uniform in [5, 60] mm |

One slot per lane for age, one shared slot for chew; an event arriving on a busy
slot is dropped. `age` also adds static spacing (5.7) and 3 dB of hiss at full.
All figures [estimate: a dust particle of tens of microns lifts the tape over
about a millimetre; a crease spans centimetres and both tracks]. Duration
scales with `1/v`, so slow speeds suffer longer dropouts, as they do.

**Zero CPU when off.** `age == 0 && chew == 0` with no event active skips the
stage and its random draws.

### 5.15 Brake (`TapeBrake`, 1x)

States: Running, Stopping, Stopped, Starting, Resync.

```
Running    not executed. No write, no read, no latency.
Stopping   write x into the brake ring; read at rate r = 1 - t / stopSeconds (constant deceleration)
           lag grows by (1 - r) per sample to stopSeconds * fs / 2;  pitch follows r
Stopped    r = 0, output exactly 0, nothing written
Starting   ring restarted; r = t / startSeconds;  lag grows to startSeconds * fs / 2
Resync     equal-power crossfade over 30 ms from the lagging read to the live input, then Running
```

Output gain during a ramp is `Min(1, r / 0.08)`: the repro equaliser integrates
the head's voltage, so level holds until the tape is nearly still [estimate].
Tape hiss and modulation noise are scaled by `r`; electronics hum is not.
`TransportSpeed()` returns `r`. Reversing mid-ramp continues from the current
`r` and lag. The ring is 131072 `float` per lane (4-point Hermite read; `r <= 1`
only shifts content down, so there is no aliasing). Stop time is capped at
`2 * 131072 / fs`: 5.4 s at 48 kHz, 1.36 s at 192 kHz.

The resync at the end of a start is a splice: a live insert cannot play audio
it has not yet received, so the catch-up cannot be continuous. This is inherent
and is stated in the header.

### 5.16 Noise and hum (`TapeNoiseAndHum`)

Equations as today, in `Double2`, with independent `math::Random` streams per
lane (seeds as today when `Parameters::seed == 0`, else mixed from it).

```
oxide grain (Nx, before the hysteresis)   -73.0 dB + hissOffset,  cubed uniform (0.32.0: the level that keeps its A-weighted share after playback where -66.9 dB had it under 0.31's equaliser)
hiss (1x)   -74 dB + hissDb + hissOffset(formulation) + 3 age - 10 log10(trackWidth / 1.09 mm) + electronicsNoiseDb
            + 1.5 * log2(0.381 / v) dB,  through a 9 kHz low-pass, scaled by TransportSpeed
modulation noise (1x)   audio x band-limited noise, two bands (180 Hz, 2.4 kHz), -34 / -30 dB + modulationNoiseDb, as today
hum (1x, S18)   -78 dB + humDb + humOffsetDb:  s1 + hum2 s2 + hum3 s3 + hum4 s4
                s2 = 2 s1 c1,  s3 = s1 (3 - 4 s1^2),  s4 = 2 s2 (2 c1^2 - 1)
```

Track-width law [reported: tape noise power is inversely proportional to track
width, 3 dB per doubling]. The 1.5 dB per halving of speed [estimate]. A mains
change keeps the oscillator's phase. `noiseEnabled == false` zeroes every gain
and skips the draws, so silence in gives exact zeros out.

### 5.17 Stereo modes and crosstalk

| | TrueStereo | Linked | MidSide |
|---|---|---|---|
| Lanes | L, R | L, R | `M = (L + R) / 2`, `S = (L - R) / 2`; decode `L = M + S`, `R = M - S` |
| Component spread (`stereoDeviation`) | gain, bias, bump, spacing | none | gain, bias, bump, spacing on M and S |
| Compressor detector | per lane | larger lane | larger lane |
| Wow and flutter | common | common | common |
| Weave, scrape decorrelation | yes | none | none |
| Noise streams | independent | independent | independent |

Linked with identical inputs and noise off gives bit-identical outputs: the
mastering-safe mode. `StereoCrosstalk` keeps its equation (1.2 kHz high-pass
bleed between lanes at `crosstalkDb`), as a `Swapped` `Double2` step; skipped
at -119 dB and below.

### 5.18 Meters

`VuMeter`: a 2nd-order low-pass at 2.15 Hz, Q 0.615, the VU standard's 99 %
in 0.3 s with 1.24 % overshoot [spec: ANSI C16.5, IEC 60268-17], fed
from the decoded wet output after `g_out`. `GainReductionDb()` and
`TransportSpeed()` are plain member reads.

### 5.19 Parameter changes and `Reset()`

`SetParameters` resolves the new parameters into a bundle of targets and
compares it with the current one. **Setting the same parameters again changes
nothing, bit for bit** (existing test).

| Class | Mechanism | Parameters |
|---|---|---|
| A. Smoothed scalars | per-sample one-pole or ramp | all gains, `mix`, `wowFlutterDepth`, `wowFlutterBalance`, `scrapeDepth`, `amFlutterDepth`, `tiltDb`, `compression` and its times, `transformerDrive`, `azimuthDegrees` (delay slew), noise and hum trims |
| B. Coefficients, state kept | retune in place | `bias`, `formulation` (hysteresis parameters, `M` kept), the 3180 us section and `hfRecordTrim` at fixed rate, head bump, calibration trims (state carry as today), `crosstalkDb`, `mainsHz` |
| B2. Record equaliser's HF corners | 20 ms glide at the control rate, by equal ratios (0.32.0) | what moves `f_T`, `f_std` or `f_se`: `speed`, `emphasis`, the formulation's coating and erasure corner |
| C. Crossfaded bundle | 20 ms tap fade (5.7) | everything that feeds `A(f)`: `speed`, `autoCal`, spacing, gap, coating, azimuth aperture, `age`, Sync or Repro |
| D. Topology | 5 ms fade to silence at a block boundary, reconfigure and clear the affected state, 5 ms fade in | `quality`, `engine`, `solver`, `machine`, `stereo`, Input against Sync/Repro |
| E. Immediate | no fade | to or from `Thru` (existing test requires an exact pass-through at once) |

`speed` touches three classes: emphasis coefficients (B), the loss FIR (C), and
transport rates (A, the oscillators keep phase).

`Reset()` clears filter, hysteresis, iron, compressor and FIR state (bounded,
under 16 KB), zeroes the `filled` counts of the three rings, returns the brake
to Running, restores noise seeds and oscillator phases, and leaves parameters
and smoother targets alone.

## 6. Constant tables

### 6.1 Formulations

First eight columns are 0.27.1's values, unchanged [estimate: archetypes fitted
for AC-biased behaviour, as tagged today].

| | `Ms` | `a` | `k` | `c` | HF clip | `c3` | `c5` | hiss dB | coating um | reference nWb/m |
|---|---|---|---|---|---|---|---|---|---|---|
| Flux185 | 0.78 | 0.44 | 0.24 | 0.70 | 0.65 | 0.00 | 0.00 | +3.0 | 12.7 | 185 |
| Flux250 | 1.00 | 0.48 | 0.22 | 0.75 | 0.85 | 0.12 | 0.00 | 0.0 | 14.0 | 250 |
| Flux355 | 1.22 | 0.52 | 0.20 | 0.80 | 1.08 | 0.20 | 0.04 | -2.0 | 15.5 | 355 |
| Flux510 | 1.38 | 0.56 | 0.18 | 0.84 | 1.25 | 0.28 | 0.06 | -3.5 | 17.0 | 510 |

The code's table (`GetFormulationSpec`) has moved on from these rows: 0.30.0
added Flux400 and Flux468 and re-fitted the levels, and 0.32.0 re-pinned
`Ms`, `a`, `k` and the self-erasure sensitivities to the SM 468 sheet (5.4,
5.5). Its header gives each column's source.

Reference fluxivities [spec: the standard operating levels]. Coating
thicknesses [estimate: studio tapes carry 0.5 to 0.7 mil of oxide, the
higher-output grades the thicker; replace with data-sheet values as each is
confirmed].

### 6.2 Machines: format and heads

| | Swiss24 | Classic60s | MasterHalf | OpAmp24 | Broadcast |
|---|---|---|---|---|---|
| Archetype | 2 in, 24 track | 1/2 in, 4 track, 1960s discrete | 1/2 in, 2 track mastering | 2 in, 24 track, op-amp | 1/4 in, 2 track |
| Track width mm | 1.09 | 1.78 | 5.0 | 1.09 | 2.1 |
| Track pitch mm | 2.13 | 3.30 | 7.0 | 2.13 | 4.2 |
| Repro gap um | 3.0 | 5.0 | 2.5 | 3.0 | 3.5 |
| Sync gap um | 7.0 | 12.7 | 6.0 | 7.5 | 8.0 |
| Nominal spacing um | 0.30 | 0.60 | 0.25 | 0.35 | 0.50 |
| Bump wavelength mm (Hz at 15 in/s) | 5.6 (68) | 7.0 (54) | 9.5 (40) | 5.0 (76) | 6.4 (60) |
| Bump dB / Q | +1.6 / 1.4 | +2.4 / 1.2 | +1.2 / 1.3 | +1.3 / 1.5 | +2.0 / 1.4 |
| Dip dB / Q | -0.5 / 1.7 | -0.8 / 1.6 | -0.4 / 1.6 | -0.4 / 1.7 | -0.6 / 1.7 |

Track dimensions [spec: the tape format standards; 2 in 24 track is 0.043 in
tracks on 0.084 in centres, 1/4 in 2 track about 0.082 in tracks; confirm each
against IEC 60094-1 or the NAB standard, the 1/2 in figures especially]. Gaps
[estimate: repro gaps of 100 to 200 microinches, record gaps of a quarter to
half a mil]. Spacing [estimate: a lapped head and clean tape sit a fraction of
a micron apart]. Bump figures [estimate; Swiss24's are today's 15 in/s values].
All five machines accept all four speeds, whether or not the archetype was
built with them.

**Since 0.33.0** four bumps are set to documents, with the Q, the dip and
the `0.3 f_b` roll-off as they were, so that the whole machine's bass against
1 kHz meets them (T92; `GetMachineSpec` has the sources). The other five
machines' bumps are still estimates.

| | Bump wavelength mm (Hz at 15 in/s), gain | Was | Set to |
|---|---|---|---|
| Swiss24 | 7.1 (54), +2.1 dB | 5.6, +1.6 dB | +1.5 dB at 100 Hz and -2.5 dB at 40 Hz at 30 in/s [reported, sibling: J. Endino's measured Studer A80 Mk II 24 track] |
| OpAmp24 | 11.2 (34), +1.4 dB | 5.0 | -1 dB at 40 Hz at 30 in/s [reported: Endino's Otari MTR-90] |
| Tube351 | 8.0 (48), +2.4 dB | 6.2 | inside +/-2 dB from 30 Hz at 15 in/s [spec: Ampex 351 manual, 1959]; 1.5 dB down at 30 Hz |
| Classic60s | 8.0 (48), +2.2 dB | 6.9 | inside +/-2 dB from 30 Hz at 15 in/s [spec: Ampex AG-440B, 1970 catalogue]; 1.5 dB down at 30 Hz |

### 6.3 Machines: iron and electronics

| | Swiss24 | Classic60s | MasterHalf | OpAmp24 | Broadcast |
|---|---|---|---|---|---|
| Input iron | yes | yes | no | no | yes |
| Output iron | yes | yes | no | no | yes |
| Corner Hz, in / out | 4 / 6 | 8 / 12 | | | 6 / 10 |
| Knee dB VU at 30 Hz, in / out | +20 / +18 | +12 / +10 | | | +16 / +14 |
| Offset `u_0` | 0.02 | 0.06 | | | 0.04 |
| Record amp threshold / asymmetry / wet / clip | 0.65 / 0.22 / 0.06 / 1.35 | 0.55 / 0.35 / 0.10 / 1.20 | 0.90 / 0.12 / 0.03 / 1.60 | 1.10 / 0.04 / 0.02 / 1.80 | 0.70 / 0.18 / 0.05 / 1.30 |
| Repro amp threshold / asymmetry / wet / wet per flux | 0.85 / -0.18 / 0.04 / 0.05 | 0.75 / -0.28 / 0.06 / 0.07 | 1.00 / -0.10 / 0.02 / 0.03 | 1.20 / -0.03 / 0.015 / 0.02 | 0.85 / -0.15 / 0.04 / 0.05 |
| Electronics noise dB | 0 | +4 | -2 | -1 | +2 |
| Hum offset dB; weights 2nd / 3rd / 4th | 0; 0.35 / 0.10 / 0.12 | +6; 0.50 / 0.25 / 0.15 | -6; 0.30 / 0.08 / 0.10 | -4; 0.30 / 0.05 / 0.10 | +3; 0.40 / 0.20 / 0.12 |

All [estimate]. Reasoning: Swiss24's amplifier rows are today's constants.
A good line transformer reaches about 1 % distortion at 20 to 30 Hz near
+20 dBu, 16 dB over 0 VU at +4 dBu, which places the better knees; the 1960s
archetype is given smaller cores and more standing magnetisation. Op-amp stages
are symmetrical (asymmetry near zero, odd harmonics only) with a high, harder
ceiling. Today's hum weights are Swiss24's 2nd and 4th; the 3rd is new.

**Since 0.33.0** the asymmetry of the two `VintageTubeClassA` decks is bound
by the makers' documents: the second harmonic of a 500 Hz tone "less than
0.4 %" at peak record level, where the third reaches 3 % [spec, sibling:
Ampex Professional Audio Catalog 1970, MM-800], and "negligible; measured
distortion is predominately third order" [spec: Ampex 351 manual, October
1959, p. 2-6]. The second harmonic is linear in the asymmetry. Classic60s'
record / repro asymmetry is 0.063 / -0.048 and Tube351's 0.072 / -0.057,
which give 0.17 and 0.19 % there, half the limit [estimate of where under
it], and a quarter of the third harmonic at 0 VU. They were 0.42 / -0.32
and 0.48 / -0.38: 1.2 and 1.3 %, three times the limit (T92).

The same two decks' `ampBandwidthHz` is 50 and 36 kHz (30 and 28 before):
[estimate, bounded by spec] as low as keeps the whole machine inside the
documents' +/-2 dB, to 18 kHz at 15 in/s and 15 kHz at 7.5 in/s for
Classic60s (AG-440B), to 15 kHz at 15 in/s and 10 kHz at 7.5 in/s for
Tube351 (351 manual).

### 6.4 Machines: transport (speed deviation at 15 in/s)

| | Swiss24 | Classic60s | MasterHalf | OpAmp24 | Broadcast |
|---|---|---|---|---|---|
| Wow sigma % | 0.020 | 0.050 | 0.012 | 0.025 | 0.040 |
| Reel once-around % | 0.010 | 0.030 | 0.006 | 0.012 | 0.020 |
| Capstan % | 0.015 | 0.035 | 0.008 | 0.020 | 0.030 |
| Pinch roller % | 0.010 | 0.025 | 0.004 | 0.012 | 0.020 |
| Flutter sigma % | 0.010 | 0.025 | 0.006 | 0.012 | 0.020 |
| Reel pack radius mm | 100 | 90 | 100 | 100 | 60 |
| Capstan diameter mm | 10 | 12.7 | 50 | 9.5 | 6 |
| Roller diameter mm | 32 | 38 | 60 | 30 | 25 |
| Scrape Hz / Q | 3800 / 6 | 3000 / 4 | 5200 / 8 | 4200 / 6 | 3400 / 5 |
| Scrape sigma ns | 40 | 120 | 20 | 50 | 90 |
| Weave sigma arc-minutes | 0.5 | 1.5 | 0.3 | 0.6 | 1.2 |

All [estimate]. Reasoning: professional machines are specified at 0.02 to
0.04 % weighted peak at 15 in/s and older or smaller ones at 0.06 to 0.1 %; the
rows sum to that order. Swiss24's reel radius and roller diameter reproduce
today's 0.55 and 3.80 Hz. A servo capstan of large diameter gives MasterHalf
the lowest figures.

### 6.5 Other constants

| Constant | Value | Tag |
|---|---|---|
| 0 VU | -18 dBFS | [spec, as today] |
| `alpha` | 0.015 in `JilesAthertonCore`; `-kOxideDemagnetising a / M_s`, 20, in `TapeMachine` | [reported]; [fit to spec, 5.4] |
| `driveScale` | 2.8 in `JilesAthertonCore`; 3.402 less `SpeedMolDb` in `TapeMachine` | [estimate]; [fit, 5.4] |
| Series threshold for the Langevin function | 0.05 | [estimate: truncation below 1e-16 there] |
| Effective gap factor | 1.12 | [reported: Westmijze] |
| Spacing loss | 54.6 dB per wavelength | [reported: Wallace] |
| Alignment ceiling | 24 dB | [estimate, 5.7] |
| Self-erasure base corner, slope, floor | 16.5 kHz at 15 in/s, 1.2 per unit envelope, 4.5 kHz (defaults; the formulations' own in 6.1) | [estimate, as today] |
| Iron `beta` | 1/3 | [estimate, 5.2] |
| Compressor knee, slow weight | 12 dB, 0.7 | [estimate, 5.11] |
| Wow, flutter, weave, AM corners; leak | 0.5, 12, 1.5, 8 Hz; 0.1 Hz | [estimate] |
| Retune fade, topology fade, resync fade | 20, 5, 30 ms | [estimate] |
| W&F test tone | 3150 Hz | [spec: IEC 60386] |

## 7. Verification matrix

One suite, `Tests/TapeTests.cpp`, registered as `ProtocodusDSP.Tape`, tier
`unit`, runtime budget 15 s in Release. The 14 existing checks stay and are not
edited. Every new check compares against independent maths: the C library,
`long double` closed forms, a test-side reference integrator, or a published
curve. A bound is never loosened to get green; a wrong bound is corrected with
the reason beside it.

Helpers to add on the test side: single-bin DFT harmonic meter, impulse to
DTFT magnitude and group delay, phase demodulator for the 3150 Hz tone,
cross-correlation delay estimator, a `long double` Jiles-Atherton reference
(RK4 at 256 substeps per sample), a counting `operator new`.

### Structure and compatibility

| ID | Check | Reference | Bound |
|---|---|---|---|
| T01 | The 14 checks of 0.27.1 | as they are | unchanged |
| T02 | Enumerator values (`Ips7_5 == 0`, `Ips3_75 == 3`, `Iec2 == 2`, ...), defaults of the 26 old fields, `alignof <= 8` for every new type, `sizeof(TapeMachine)` | `static_assert` | size <= 1.5 MB |
| T03 | `ResolveQualityPlan` over engine x quality x solver x {44.1, 48, 60, 88.2, 96, 176.4, 192, 384 kHz} | the table of 3.2 | exact |
| T04 | `SpeedMetresPerSecond`, emphasis turnover frequencies | `1 / (2 pi tau)`, 25.4 mm | 1e-12 relative |
| T05 | Pre-emphasis magnitude, 3 standards x 4 speeds; pre then de | analog pole-zero form in `std::complex` | 0.25 dB; round trip 1e-9 dB |
| T06 | `LatencySamples()` against measured group delay at 1 kHz, every path x tier x 6 rates | impulse response | exact (FIR, Master); 0.5 sample (IIR) |
| T07 | No allocation in `SetParameters`, `Reset`, `Process*` | counting `operator new` | 0 |

### Iron

| ID | Check | Reference | Bound |
|---|---|---|---|
| T10 | Small-signal response | first-order high-pass at `cornerHz` | 0.05 dB from 2 Hz; 1e-4 dB at 1 kHz |
| T11 | HD3 at the knee, 30 Hz; HD3 against frequency | `(f_c / f) beta u^2 / 4`; the `1/f^3` law | 2 dB; 18 +/- 1 dB per octave |
| T12 | HD2 with `u_0 = 0` and at spec | 0; `(f_c / f) 3 beta u_0 u / 2` | under -120 dB; 2 dB |
| T13 | Waveform against a test-side RK4 of the same ODE at 64 substeps | independent integrator | -100 dB at 0 VU; -60 dB at knee + 12 dB |
| T14 | Aliasing: 30 Hz at knee + 6 dB with 15 kHz at -20 dB | spectrum off the harmonic and intermodulation grid | under -120 dBFS |
| T15 | OpAmp24 and MasterHalf: no iron corner in the Input path response; no DC at rest for any machine | closed form of the remaining filters | 0.01 dB; exact zero |

### Hysteresis

| ID | Check | Reference | Bound |
|---|---|---|---|
| T20 | `L`, `L'`, `L''` on `Q` from 1e-9 to 1e4, both signs, across 0.05 | `long double` closed form and series | 1e-12, 1e-12, 1e-10; finite everywhere |
| T21 | `dg/dM` at 1000 random `(H, M, delta)` | central difference, step 1e-6 | 1e-6 relative where no clamp is active |
| T22 | Each solver, 1 kHz sine at -18, -6, 0, +6 dBFS, at 2x, 4x, 8x | `long double` RK4, 256 substeps | error re signal at 4x: Rk2 -50, Nr4 -60, Rk4 -70, Nr8 -70 dB; error falls at least 3.5x per halving of step |
| T23 | Newton residual after the fixed count, 20 Hz to 20 kHz at +12 dBFS | `F` evaluated in the test | Nr4 1e-6 `Ms`; Nr8 1e-9 `Ms` |
| T24 | Lane isolation: the pair against two single runs; lanes swapped | itself, bit for bit | exact |
| T25 | Odd symmetry: `-x` gives `-y`; HD2 of the core alone | exact negation | bit-exact; under -120 dB |
| T26 | Passivity: `sum(H dM) >= 0` over each closed cycle; remanence positive on the descending branch; loop closes after 20 cycles | sign and closure | 0; 1e-9 `Ms` |
| T27 | Maximum output level: level of 3 % HD3 at 1 kHz rises Flux185 < 250 < 355 < 510 | `20 log10` of the `Ms` ratios | 1 dB |
| T28 | Overdrive: +/-10 alternating (existing), +24 dBFS noise, DC steps, NaN and infinity in | finite and bounded | `|y| < 5`; NaN gives 0 |
| T29 | Self-erasure: static response; corner against level; control-rate against a per-sample `std::tan` reference | one-pole closed form; the formula of 5.5 | 0.05 dB; 2 %; -80 dB |

### Loss, bump, azimuth

| ID | Check | Reference | Bound |
|---|---|---|---|
| T30 | Each Wallace factor alone, then the product, at 64 frequencies | 54.6 `d / lambda` dB; the thickness form; the null at `lambda = 1.12 g` | the tiers of 5.7 |
| T31 | Taps symmetric; group delay; identity path | `c[m] == c[-m]`; `L`; input delayed | bit-exact; exact; bit-exact |
| T32 | Retune 15 to 3.75 in/s under a 1 kHz + 10 kHz tone; tap blend against two filters crossfaded | largest sample step; the two-filter output | 1.25x the steady step; 1e-12 |
| T33 | `autoCal` on: clean machine, bump divided out | flat | 0.25 dB to 16 kHz at 15 and 30 in/s; 1 dB to 15 kHz at 7.5 |
| T34 | `autoCal` off at 3.75 in/s | `W(v/4) / W(v)` with the 24 dB ceiling | the tiers of 5.7 |
| T35 | Bump peak frequency, gain, Sync factor, across speeds | `v / lambda`, x2 per doubling, x1.2 | 2 %, 0.1 dB |
| T36 | Azimuth delay at +/-0.05, 0.25, 1 degree x 4 speeds; sign; zero | `pitch sin(theta) / v` by cross-correlation | 0.02 sample; leading lane swaps; bit-identical to no azimuth |
| T37 | Azimuth aperture | `sinc(w sin(theta) f / v)`, first null | the tiers of 5.7; null within 3 % |

### Tilt and compressor

| ID | Check | Reference | Bound |
|---|---|---|---|
| T40 | Pre-tilt magnitude; pre then post; 0 dB | analog form; identity | 0.1 dB; 1e-9 dB; bit-identical |
| T41 | Static curve from steady sines, 6 settings | the three-branch law | 0.1 dB; continuous slope across the knee |
| T42 | Attack reaches 63 % of the reduction; release after a 50 ms and after a 2 s burst | one-pole forms | 10 % of the time constant; ratio of recovery times at least 1.5 |
| T43 | Off; meter; linked lanes | input; measured gain change; equal gains | bit-identical and 0 dB; 0.1 dB; bit-equal |
| T44 | Control-rate gain against a per-sample reference | test-side per-sample compressor | -70 dB |

### Transport

| ID | Check | Reference | Bound |
|---|---|---|---|
| T50 | Ornstein-Uhlenbeck variance and lag-`tau` autocorrelation over 600 s, at 44.1 and 192 kHz | `sigma^2`, `1/e` | 5 %, 0.05, both rates |
| T51 | Speed deviation (rms and spectral lines) from the demodulated 3150 Hz tone, 5 machines x 4 speeds x depths 0.05, 0.12, 0.5, 1 | the tables of 6.4 times `m`; `v / (2 pi r)`, `v / (pi D)` | 10 %; 1 % in frequency |
| T52 | Mastering guard: depth <= 0.2 on Swiss24, MasterHalf, OpAmp24 at 15 and 30 in/s | peak deviation; inter-channel delay wander | 0.1 % (1.7 cents); 5 us TrueStereo, 0 Linked |
| T53 | Depth 0 | pure delay of `L_transport` | bit-exact |
| T54 | Interpolator: tone near the band edge under depth 0.5 | amplitude ripple; images | Master, 19 kHz at 44.1 kHz: 0.1 dB, -90 dB. Studio, 16 kHz: 0.5 dB, -70 dB |
| T55 | Excursion safety: depth 1, all machines, speeds and rates to 192 kHz, 10 s | read stays in the ring | always; output finite |
| T56 | Scrape sidebands on a 5 kHz tone; lane correlation | narrow-band FM: sideband power equals the phase variance `(2 pi f sigma)^2`, centred `scrapeHz` either side; `rho` | 2 dB; 0.05 |
| T57 | AM depth | `0.03 u^1.5` | 10 % |
| T58 | Dropouts: off; rate over 120 s; HF against LF loss; duration against speed; clicks; age lanes independent, chew common | bit-identical; Poisson mean; the spacing law to `f = v / (2 pi d)`; `1 / v`; step bound; envelope correlation | 3 sigma; 3 dB; 10 %; 1.25x steady; under 0.1 and over 0.9 |
| T59 | Brake: pitch of a 1 kHz tone through stop and start; silence when stopped; running; reversal mid-ramp; cap at 192 kHz | `r(t)` x 1 kHz; exact zero; bit-identical to no brake, zero latency | 1 %; exact; exact; no step over 1.25x steady |

### Noise

| ID | Check | Reference | Bound |
|---|---|---|---|
| T60 | Hiss rms per formulation, machine, speed; lane correlation; `noiseEnabled` off | the sum of 5.16; 0; exact zeros | 0.5 dB; 0.02; exact |
| T61 | Hum lines at 50 and 60 Hz and harmonics; mains change | the weights of 6.3; phase continuous | 0.2 dB; no step |
| T62 | Modulation noise against signal level | 6 dB per 6 dB; zero with zero signal | 0.5 dB; exact |

### Whole machine: mastering

| ID | Check | Reference | Bound |
|---|---|---|---|
| T70 | Transparency: Master, MasterHalf, 30 in/s, Flux510, +9 dB, flux 0.1, noise and transport off. THD at 1 kHz, 0 VU; response 20 Hz to 20 kHz with bump divided out; SMPTE IMD; sweep aliasing; and the order approximation of section 1 against a test-side chain in physical order at 8x | measured; flat; measured; off-grid spectrum; the reference chain | 0.05 %; 0.3 dB; 0.1 %; -100 dBFS at 0 VU; -70 dB re signal |
| T71 | Sweetening: Swiss24 defaults. THD at 1 kHz, 0 VU; harmonic order; LF against mid; bump | measured | 0.05 to 0.5 %; HD3 over HD2 on the tape path; THD(40 Hz) > THD(1 kHz); +1 to +2 dB |
| T72 | Glue: `compression` 0.25 on pink bursts at +6 VU | meter and crest factor | 1 to 2 dB reduction; crest falls |
| T73 | Aliasing per tier, full-scale sweep 20 Hz to 20 kHz, flux 0.5 | off-grid spectrum | Eco -60, Studio -90, Master -100 dBFS |
| T74 | Linked: identical inputs, noise off. MidSide: mono in | `L == R` out | bit-exact; bit-exact |
| T75 | `mix`: 0; 0.5 with the wet path linearised (flux 0, -60 dBFS, noise and transport off) | input delayed by `LatencySamples()`; flat sum | Master bit-exact, Eco and Studio 0.01 dB to 20 kHz; 0.1 dB ripple to 20 kHz |
| T76 | Rate invariance: responses and THD of T71 at 44.1 to 192 kHz | the 48 kHz result | 0.5 dB; 1 dB |

### Whole machine: degradation and abuse

| ID | Check | Reference | Bound |
|---|---|---|---|
| T80 | Full degradation: Broadcast, 3.75 in/s, Flux185, flux 1, wow 1, age 0.8, chew 0.6, azimuth 0.5 degrees, `autoCal` off, 60 s | finite, bounded; HF loss at 5 and 10 kHz against 5.7 | `|y| < 4`; 2 dB |
| T81 | Overdrive: +24 dBFS square, noise, DC and impulses, 5 machines x 3 tiers; then silence, noise off | bounded; returns to exact zeros | `|y| < 4`; within 3 s; `FE_UNDERFLOW` clear |
| T82 | Fuzz: random valid and out-of-range parameters every block for 60 s, block sizes 1 to 4096 | finite; no allocation; no underflow flag | always |
| T83 | Each class A and B parameter stepped under a 440 Hz tone (generalises the existing bias test); each class D change | largest sample step | 1.25x steady; silence reached within 5 ms, no step over the bound |
| T84 | `Reset()`: rings primed with noise, `Reset`, then an impulse, against a fresh instance; a render repeated after `Reset` | bit for bit | exact |
| T85 | Float tails (existing check) extended to Physical, all machines, iron and bump included | exact zero at the end; no value under 1e-20; no underflow flag | exact |
| T86 | Mono: `ProcessMono` against lane 0 of `ProcessStereo` with a silent right input, crosstalk off, Linked | bit for bit | exact |

Added since the matrix was written: T88 and T89 (calibration and the added
archetypes, 0.30.0), T90 (varispeed, 0.31.0), T91 (0.32.0) and T92 (0.33.0):

| ID | Check | Reference | Bound |
|---|---|---|---|
| T91 | The oxide against RMG SM 468's sheet, MasterHalf on Flux468 at 7.5, 15 and 30 in/s: the 3 % MOL against speed, the 1 % level under it, the third harmonic 12 and 8 dB under it at 15 in/s, and the most a 10 kHz and a 16 kHz (12.5 kHz at 7.5 in/s) tone play back at; then Eco against Physical | the sheet [spec]; the Physical engine | levels 1 dB, distortion a quarter; Eco's MOL 0.75 dB and treble ceilings 1.5 dB |
| T92 | The decks against their documents: Swiss24 and OpAmp24 bass against 1 kHz at 30 in/s; Tube351 and Classic60s bass at 15 in/s from 30 Hz and their second harmonic of 500 Hz at peak record level and at 0 VU | Endino's measured machines [reported]; the Ampex 351 manual and 1970 catalogue [spec] | reported points 0.5 dB; the documents' +/-2 dB bands, bass and treble; under 0.4 %; under the third at 0 VU |

Build-level checks that must stay green: `ProtocodusDSPCxx17` (the Rack's
flags, warnings as errors), `ProtocodusDSP.NoLoadTimeGlobals`,
`ProtocodusDSP.Index` (five Tape rows), the suite under
`-DPROTOCODUSDSP_ENABLE_SANITIZERS=ON`.

## 8. CPU and memory budgets

### Measured baseline (0.27.1)

Measured for this document: Apple Silicon (arm64), `clang++ -O3 -DNDEBUG
-fno-builtin -fno-exceptions -fno-rtti`, `ProcessStereo(double*)`, 512-sample
blocks, two-tone input, default parameters, best of five, the test's own tone
generation (25 ns) subtracted.

| Configuration | ns per stereo frame | % of one core |
|---|---|---|
| Physical, Repro, 48 kHz (4x, midpoint rule) | 1325 | 6.4 |
| Behavioral, Repro, 48 kHz (2x) | 710 | 3.4 |
| Physical, Input, 48 kHz | 415 | 2.0 |
| Physical, Repro, 96 kHz (2x) | 715 | 6.9 |
| Behavioral, Repro, 96 kHz (1x) | 455 | 4.4 |

`sizeof(TapeMachine)` is 138 KB.

### Targets

Same machine, same flags, default parameters unless stated, 48 kHz. These are
targets; the commit records the measured figures beside them, as CLAUDE.md
requires of a replacement.

| Configuration | Target ns per frame | % of one core | Against baseline |
|---|---|---|---|
| Thru | 5 | 0.02 | equal |
| Eco, Repro | 450 | 2.2 | 0.63x of Behavioral |
| Studio, Repro, solver `Rk2` (like for like) | 700 | 3.4 | 0.53x of Physical |
| Studio, Repro, default (`Nr4`) | 1000 | 4.8 | 0.75x of Physical |
| Studio, Repro, `Rk4` | 1000 | 4.8 | 0.75x of Physical |
| Master, Repro (`Nr8`, 8x, linear phase) | 3000 | 14.4 | new |
| Studio, Input path | 350 | 1.7 | 0.84x |

**Hard gates** (the replacement rule): Eco is no slower than 0.27.1 Behavioral,
Studio with `Rk2` is no slower than 0.27.1 Physical, and Studio at its default
is no slower than 0.27.1 Physical. If the default `Nr4` misses the last gate,
`Auto` in Studio resolves to `Rk4` and the Version history says so.

Where the gain comes from: two channels in one `Double2` pass through the
oversampler, emphasis, exciters and hysteresis; one `Tan` per 16 samples in the
self-erasure pole where there was one per sample per channel; `hfSplit` and
`DualContourMorph` out of the Physical path; one `Exp` and two divisions per
Langevin evaluation.

Increments for optional stages, added to the rows above (zero when off):

| Stage | Target ns per frame at 48 kHz |
|---|---|
| Input and output iron, both (2 iterations) | 25 |
| Tilt, both filters | 6 |
| Compressor | 8 |
| Loss FIR, 33 taps (identity path: 2) | 12 |
| Loss FIR during a retune fade | 24 |
| Head bump | 10 |
| Transport, integer read | 3 |
| Transport, Hermite / 16-tap / 32-tap | 15 / 40 / 70 |
| Scrape | 10 |
| Dropouts with an event active | 12 |
| Brake while ramping | 15 |
| Phase twin and mix, at 4x | 40 |
| Hiss, modulation noise, hum | 45 |

Setup-rate work: `SetParameters` without a loss change under 2 us; a 33-tap
design under 10 us, 129 taps under 25 us, at most one per 20 ms.

`Tools/Benchmark.cpp` gains a Tape section that prints every row of the two
target tables for 44.1, 48, 96 and 192 kHz, with the baseline rows kept beside
them for one release.

### Memory

| Member | Size |
|---|---|
| Transport rings, 2 x 16384 `double` | 256 KB |
| Kaiser sinc tables, 16 x 257 and 32 x 257 `double` | 99 KB |
| Brake rings, 2 x 131072 `float` | 1024 KB |
| Dry ring, 1024 `Double2` | 16 KB |
| Loss FIR history, taps (two banks), designer table and scratch | 24 KB |
| Oversamplers (IIR, twin, FIR), filters, everything else | under 40 KB |
| **Total** | **about 1.46 MB** (budget 1.5 MB) |

`TapeMachine` stays on the heap-allocate list in `llms.txt` and
`Docs/CATALOG.md`.

## 9. Order of work

Each step leaves the suite green and is one commit with its measured figures.

1. Baseline: add the Tape section to `Tools/Benchmark.cpp`, record 0.27.1.
2. Split `TapeMachine.h` into the five headers with no change in behaviour
   (output bit-identical, the 14 checks green), add the four README rows.
3. `TapeSpecs.h`: new enums, appended `Parameters` fields (inert), the tables,
   `ResolveQualityPlan`. T02 to T05.
4. `Math/Simd.h` select; `Langevin`, `HysteresisPair`, four solvers,
   `SelfErasure`; `JilesAthertonCore` becomes the facade. T20 to T29.
5. `Double2` machine kernel: paired oversampler, record and repro amplifiers,
   emphasis, noise. Quality tiers, Master's FIR oversampler. T06, T73.
6. `LossFir`, `HeadBump`, alignment, azimuth aperture. T30 to T35, T37.
7. `TransportModulator`, `TransportDelay`, lazy rings, azimuth skew,
   `AmFlutter`. T36, T50 to T57, T84.
8. `IronPair`, machine presets. T10 to T15.
9. `TiltPair`, `TapeCompressor`, `DryPath` and `mix`, stereo modes. T40 to T44,
   T74, T75.
10. `Dropouts`, `TapeBrake`. T58, T59.
11. Whole-machine checks T70 to T86, fuzz, sanitizer run, final benchmark,
    version 0.28.0, README Version history, `llms.txt`, `Docs/CATALOG.md`,
    `CLAUDE.md` header count.

Products take the change by advancing their pin and running their own suites;
their output moves, so each bumps its own version.

## 10. Open items for the owner

1. **D1, dropping `hfSplit` and `DualContourMorph` from the Physical engine.**
   Recommended: drop. The alternative keeps today's Physical voicing closer at
   about 60 ns a frame.
2. **Brake memory.** The 1 MB of brake ring is 70 % of the object. Recommended:
   keep. The alternative is 32768 samples per lane (256 KB, stops up to 1.3 s
   at 48 kHz).
3. **`Iec1` at 30 in/s.** 0.27.1 forces 17.5 us for every standard. The
   historical IEC1 value is 35 us. Recommended: keep 0.27.1's contract; changing
   it is one table entry.
4. **120 us at 3.75 in/s.** The brief asks for it under `Iec2`; the current
   standard for that speed is 90 us and 120 us is the earlier DIN curve as far
   as memory serves. The edition needs confirming before the constant is typed.
5. **Machine tables.** Every figure in 6.2 to 6.4 except the format dimensions
   is an estimate. Each can be promoted to [reported] as a service manual or a
   published measurement is brought in; none should be tuned by ear against a
   product.
