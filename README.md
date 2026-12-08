# Protocodus DSP

The building blocks the Protocodus instruments and effects share: fast maths,
oversampling, the output limiter, circuit and tube solvers, amplifiers,
speakers, microphones and rooms. Each is written once, tested here, and used
by every product that needs it, so a better implementation improves all of
them. Header-only C++17, free of JUCE, and built the way Reason's Rack
Extension toolchain builds a device, so the same code runs in the plug-ins
and in the Rack Extensions.

> **Quick orientation:** See [llms.txt](llms.txt) for a compact LLM-ready header index and hard invariants, or [Docs/CATALOG.md](Docs/CATALOG.md) for domain decision matrices, reverb comparisons, latency/RT contracts, and copy-paste integration examples.

## What belongs here

A component belongs here when it is **neutral**: it computes something
general (a tanh, a halfband filter, a 12AX7, a loudspeaker, a room) and
carries no instrument's voice. Two rules keep the products independent:

- **The best implementation wins.** There is one implementation of each job.
  A new one replaces it only when the tests show it at least as accurate and
  the benchmark at least as fast; every product then gains it.
- **Nothing reaches a product until it asks.** Each product pins a commit of
  this library. A change here reaches an instrument only when that instrument
  advances its pin, runs its own suites, and bumps its version if its sound
  changed. Two products never change each other.

What stays in the products: strings, bodies, pipes, reeds and bellows,
performers and articulations, presets and controls, measured or fitted
tables, chip cores and firmware. They are each instrument's own sound, and
sharing them would make one instrument's fix another's regression.

## Layout

```
Source/ProtocodusDSP/   the library (56 headers across 18 active folders)
  Math/                 elementary functions, in-line IEEE operations, vector lanes
  Filters/              biquads, TPT 1-pole/SVF/OTA SVF, analog S-domain discretizer, Thiran/allpass/string loss, delay lines, Hilbert
  Control/              ramps, glides, triangular/quintic/pending smoothers, normalized parameter curves
  Oversampling/         IIR polyphase & linear-phase FIR halfband up/down-samplers, IEEE-754 rate bridges
  Spectral/             radix-2/4 complex & packed real FFTs, WOLA windows, uniform partitioned convolution
  Dynamics/             output compressor/limiter (`OutputStage`), peak guards, sliding min/max window
  Circuits/             circuit solvers: bilinear RLC networks, Padé-13 ramp-invariant state-space, passive/piezo circuits
  Waveshapers/          tabulated ADAA1/ADAA2 waveshapers with allpass droop compensation
  Oscillators/          analytic PolyBLEP/PolyBLAMP, EdgeLevel compensator, 4-point Lagrange BLEP, fixed-ring Kaiser-sinc step buffer
  Modal/                SoA SIMD modal resonator bank with run-skipping, Nyquist-tail precision mode, and phase-preserving retune
  Semiconductors/       diodes and junctions for the circuit solvers
  Tubes/                vacuum tube models (triodes and pentodes)
  Pickups/              piezo and magnetic pickups (planned)
  Amps/                 tube circuit solver, preamps, push-pull power amps, bass amp heads
  Speakers/             loudspeaker drivers, enclosures, and off-axis cone radiation
  Microphones/          measured microphone capsules, patterns, and near-field proximity
  Reverbs/              rooms, halls, and cruciform church models
  Rigs/                 integrated amp, cabinet, room, microphones, and host-rate stage wrapper
  Tape/                 analog magnetic tape machine models
  Testing/              the portfolio's test harnesses (planned)
Scripts/                the portfolio's build and validation scripts
Tests/                  one suite per folder: Tests/<Folder>Tests.cpp is ProtocodusDSP.<Folder>
Tools/                  benchmarks and table generators
Docs/                   catalog (`CATALOG.md`) and model documentation
```

Code lives in `namespace protocodus::dsp::<folder>`, in lower case
(`protocodus::dsp::math::Tanh`; `Dynamics/OutputStage.h` defines its types in
`protocodus::dsp::dynamics` and re-exports them via `using` in
`namespace protocodus`). A folder appears when its first component does.

## Quick selector

| Need | Primary component | Key symbols |
|---|---|---|
| Fast audio math, dB/gain, bit casts, SIMD | `Math/` | `Tanh`, `Exp`, `DecibelsToGain`, `Double2`, `Float4`, `Hadamard8` |
| Static or live-modulated EQ / 1-pole / SVF / OTA / Thiran / loss / delay / Hilbert | `Filters/` | `OnePole`, `AnalogFilter`, `Biquad`, `BiquadCascade2`/`4`, `TptSvfSection`, `OtaSvf`, `Thiran1`/`2`, `SecondOrderAllpass`, `UnitDcSection`, `DelayLine`, `KaiserSincTable`, `CrossfadeTap`, `HilbertTransformer` |
| Parameter smoothing, crossfading & curve mapping | `Control/` | `LinearRamp`, `OnePoleSmoother`, `SettlingGlide`, `BatchGlide`, `TriangularSmoother`, `QuinticGlide`, `PendingCrossfader`, `ControlCurve` |
| IIR/FIR halfband oversampling & rate bridging | `Oversampling/` | `Fast2Halfband2x`, `Elliptic12Halfband2x`, `Hiir19Halfband2x`, `LinearPhaseOversampler8x`, `KaiserHalfband2x`, `StereoFirOversampler`, `RateBridge`, `WindowedSincResampler` |
| Complex / real FFT, WOLA windows & partitioned convolution | `Spectral/` | `ComplexFft`, `RealFft`, `RealPairFft`, `BuildHannWindow`/`BuildSqrtHannWindow`/`BuildSkewedHannWindow`, `PartitionedConvolver` |
| Output protection / true-ISP limiting / sliding window | `Dynamics/` | `OutputStage`, `kVuGuard`, `kTruePeakLimiter`, `StereoPeakGuard`, `SlidingMinimum`, `SlidingMaximum` |
| Bilinear RLC + pot solver / Padé-13 state-space / piezo DI | `Circuits/` | `LinearCircuit`, `PairedRows`, `MatrixExpPade13`, `StateSpaceCircuit`, `PiezoPreamp` |
| Tabulated ADAA1/ADAA2 waveshaping & BLEP/BLAMP antialiasing | `Waveshapers/`, `Oscillators/` | `AdaaTable`, `Adaa1`/`Adaa2`/`Adaa1Pair`/`Adaa2Pair`, `DroopCompensator`, `PolyBlep`, `PolyBlamp`, `EdgeLevel`, `PolyBlep4`, `SincStepBuffer` |
| SoA SIMD modal resonator bank & rate-invariant retuning | `Modal/` | `ModalBank`, `ResonatorDenominatorAt`, `RateInvariantResonatorGain`, `ModalResonatorPoles` |
| Nonlinear diodes, tubes, guitar/bass amps | `Semiconductors/`, `Tubes/`, `Amps/` | `DiodeModel`, `TriodeModel`, `PentodeModel`, `TubeCircuit`, `HotRodPreamp`, `PushPullAmp`, `BassAmplifier` |
| Speaker impedance, cone radiation, mics | `Speakers/`, `Microphones/` | `Load`, `ConePath`, `Microphone` (8 studio mic presets) |
| Rooms, church, concert hall reverb | `Reverbs/` | `DiffuseRoom`, `StudioRoom` (`kLivingRoom`), `HouseholderRoom`, `AcousticCaptureRoom`, `LongCaptureRoom`, `Church`, `ConcertHall` |
| Complete amp rig / host-rate stereo stage | `Rigs/` | `AmpRig`, `AmpStage` |
| Analog magnetic tape emulation | `Tape/` | `TapeMachine` |

## In the library

Every header, what it gives you, where it came from and who includes it directly (within this library or across the products).
`ProtocodusDSP.Index` fails when this table and `Source/` disagree.

| File | What it gives you | From | Used by |
| --- | --- | --- | --- |
| `Math/Builtins.h` | `Sqrt`, `Abs`, `Copysign`, `IsFinite`, `IsSubnormal`, `NextAfter`, `MemCopy`/`MemMove`/`MemSet`/`MemCmp` (`__builtin_mem*`), `NarrowAbove`, `Sanitize`, bit casts, `FloorToInt`, `CeilToInt`, `RoundToInt`, `RoundToInt64`, `Lround`, `PowerOfTwo`, `Min`/`Max`/`Clamp` and constants: each one instruction under the Rack's `-fno-builtin`; `Trunc`, `Floor`, `Ceil` and `Round`, bit for bit the C library's without its call; `FlushDenormal` and NaN-zeroing `FlushTiny` | the `DspMath.h` of Oregana, Respira and Aculyre, Binaurel's `Builtins.h`, Retra's `RetraMath.h`; Press78's round; Aculyre (`NarrowAbove`) | Library-wide; all 15 instruments; Binaurel, Lamer, Recut, Reform, Remit, Remix, Retra, Unrest |
| `Math/CpuFeatures.h` | `HasAvx2()` and `HasAvx2Fma()`: freestanding `cpuid`/`xgetbv` runtime detection with zero runtime-library dependency or load-time globals | Aculyre and Acukoto `CpuFeatures.h` | `ModalBank`, Acukoto, Aculele, Aculyre, Acustra |
| `Math/FastMath.h` | `Exp2`, `Exp`, `Expm1`, `Log`, `Log2`, `Log2Fast`, `Log1p`, `Log10`, `Exp10`, `Pow`, `Softplus`, `Tanh`, `TanhFast`, `TanhEstrin`, `Sinh`, `Asinh`, `Atanh`, `Asin`, `Acos`, `Atan`, `Atan2`, `Cbrt`, `Hypot`, `Erfc`, `BesselI0`, `Sin`, `Cos`, `SinCos`, `SinTurns`, `CosTurns`, `SinCosTurns`, `SinTurnsFast`, `CosTurnsFast`, `Tan`, `DecibelsToGain`, `GainToDecibels`, and `float` overloads (`Exp2`, `Exp`, `Log`, `Log2`, `SinCos`, `Atan2`), each with a tested error bound and no libm call | Ceres's table exp2 (on 128 entries) and Estrin tanh, ARM's table log, fdlibm's sin and cos, Cephes's tan, tanh and atan, YouKnow's PolyZoned tanh with its Hermite tail, Unrest's fast log2 | Library-wide; all 15 instruments and all 10 Rack FX/utils (`Churech` included) |
| `Math/Complex.h` | Libm-free `Complex` double arithmetic (`+`, `-`, `*`, Smith overflow-safe `/`, `Conj`, `Norm`, `Abs`, `Arg`, `Polar`, `ExpI`, `Exp`, `Sqrt`, `IsFinite`) with zero `<complex>` or `__divdc3` calls under `-fno-builtin` and `alignof <= 8` | Extracted across 11 instruments and Binaurel | Acukoto, Aculele, Aculyre, Acustra, Basstra, Binaurel, Electry, Keyra, Maremba, Press78, Trancera, YouKnow |
| `Math/ConstexprMath.h` | `ConstexprSqrt` (correctly rounded), `ConstexprExp` and `ConstexprLog` for tables built at compile time, the same on every platform | YouKnow's OTA noise and Retra's `RetraMath.h` each carried their own | `Random` |
| `Math/FastMathTables.h` | the tables `FastMath.h` reads, written by `Tools/generate_math_tables.py` from exact arithmetic; `ProtocodusDSP.MathTables` fails when they differ | new | `ConstexprMath`, `FastMath` |
| `Math/HermiteTable.h` | a smooth function of one variable as a table of cubic pieces, built at setup from the function and its slope, read per sample for both | new | `Diode`, `Pentode`, `Triode` |
| `Math/Random.h` | `Random`: SplitMix64 noise with `Uniform` and `Bipolar` on open ranges, a ziggurat `Gaussian` from one draw (`GaussianOf(word)` on one word of a product's own stream), `Skip(n)` that jumps n draws exactly in one addition, and decoupled `Ziggurat::Gaussian` accepting any 64-bit uniform bit generator | Ceres's SplitMix64 with skip, YouKnow's ziggurat; the xorshift and LCG noise of Acukoto, Aculyre, Aculele, Acustra, Electry, Keyra, Oregana, Respira, Binaurel, Remit and Retra | `TapeMachine`, Ceres, Electry, Respira, YouKnow |
| `Math/Simd.h` | `Double2`, `Float2`, `Float2Fast` (omits `KeepFloat2Width` barriers for FMA/throughput in dependent chains, trading cross-target rounding identity and x86 upper-lane scrubbing), `Float4`, `Int4` and `UInt4` at lane alignment (`<= 8`) for the Rack's heap; scalar-broadcast ops, comparison masks + `Select`, `ToInt4`/`ToFloat4`, `MulAdd`, `MulSub`, `Min`, `Max`, `Clamp`, `Abs`, `FlushDenormal`, NaN-zeroing `FlushTiny`, `AnyMagBitsExceed`, `Sanitize`, `Sqrt`, `Sum`, `Low`, `High`, `Swapped`, `Transpose4x4`, `Hadamard4`, `Hadamard8`, `Hadamard8Unscaled`, `Hadamard16`, `CatmullRom`, and vectorized `TanhFast`/`Tanh`/`TanhEstrin`/`Exp2`/`Exp`/`Log2`/`Log2Fast`/`DecibelsToGain`/`GainToDecibels` | Keyra's `Four.h`, Maremba's `SimdLanes.h`, Aculyre's `Pair.h`, Oregana's `DspMath.h`, YouKnow's `Double2`, Basstra/Electry's `Float2`, Binaurel's, Remit's and Unrest's `Simd.h` | Library-wide; Acukoto, Aculyre, Acustra, Basstra, Binaurel, Ceres, Electry, Keyra, Maremba, Oregana, Reboot, Recut, Reform, Remit, Respira, Retra, Trancera, Unrest, YouKnow |
| `Circuits/LinearCircuit.h` | any circuit of resistors, capacitors, inductors and pots, driven by voltage and current inputs, as a discrete state space (trapezoidal, the bilinear transform); `PairedRows` for parallel vector accumulation; re-discretised when a pot moves, keeping its charge; the steady state for constant inputs | new | `TubeCircuit`, `PowerAmp`, `BassAmp`, Basstra, Electry |
| `Circuits/PiezoPreamp.h` | physical DI voltage from an open-circuit piezo element, including the loaded cable, diode protection, bootstrapped preamp and seven-sample band-limited rail clipping | Acustra, Aculele, Aculyre | Aculele, Aculyre, Acustra |
| `Circuits/StateSpaceCircuit.h` | Template-bounded `MatrixExpPade13<MaxN>` (degree-13 Padé scaling-and-squaring `expm`) and `StateSpaceCircuit<MaxStates, MaxInputs, MaxOutputs>` ramp-invariant active-subspace solver for stiff passive/pickup/pot networks | Electry `StratCircuit.cpp`, Basstra `BassCircuit.cpp` | Basstra, Electry, YouKnow |
| `Circuits/PiezoBlampTable.h` | 129 fractional positions of the twelve-sample integrated sinc correction for the preamp’s rail crossings | the three instruments’ identical generated tables | `PiezoPreamp` |
| `Semiconductors/Diode.h` | a junction diode's current and its slope for a Newton solver: Shockley's law behind the bulk's series resistance, tabulated (`HermiteTable<4096>`), continuing as straight lines beyond the table; `kR3000` and `k1N4148` | new | `TubeCircuit`, `HotRodPreamp`, `PowerAmp`, `Pentode` |
| `Tubes/Triode.h` | a triode's plate and grid currents and their slopes for a Newton solver (Dempwolf and Zölzer's law); two measured 12AX7s | new (Retra's 12AX7 and Electry's tube tables are earlier work) | `TubeCircuit`, `HotRodPreamp`, `PowerAmp`, `BassAmp`, `AmpRig` |
| `Tubes/Pentode.h` | a pentode's or beam tetrode's plate, screen and grid currents and their slopes (Koren's law and grid diode), a plate below its cathode drawing nothing; tubes in parallel as one (`InParallel`); the 6L6GC, EL34 and 6550 | new | `TubeCircuit`, `PowerAmp`, `BassAmp`, `AmpRig` |
| `Amps/TubeCircuit.h` | triodes, pentodes and diodes inside any linear circuit, solved by Newton's method each sample from the last sample's currents, each step held to Armijo's rule on the residuals' squares and a sample's last step on the last factors, or for the tubes' voltages where a current meets a large impedance; grid loads for chaining circuits at tube grids, the operating point, O(1) idle state snapshots (`SaveIdle`/`RestoreIdle`), and the small-signal gain for Miller capacitances | new | `HotRodPreamp`, `PowerAmp`, `BassAmp` |
| `Amps/HotRodPreamp.h` | Fender's Hot Rod Deluxe preamp from its schematic: four 12AX7 stages, the Volume and Drive paths, the tone stack, the relays and JFETs of Normal, Drive and More Drive, and the zeners at its output; its tapers and audio-taper pots | new | `AmpRig` |
| `Amps/PowerAmp.h` | a push-pull power amp from its phase inverter to the speaker, solved as one circuit with its feedback, presence and grid blocking, the output transformer and a speaker or resistive load, on a supply that sags by the rectifier's own law, biased as a technician biases it; Fender's Hot Rod Deluxe, B-15N studio bass (2x 6L6GC), and SVT rock bass (6x 6550) designs | new | `BassAmp`, `AmpRig` |
| `Amps/BassAmp.h` | `BassAmplifier`: `TubeStudio` (12AX7 + 6L6GC `PushPullAmp`), `RockStack` (12AX7 + 6x 6550 `PushPullAmp`) and `SolidPunch` electric bass heads with Clean/Overdrive/Distortion channels (parallel sub retention), 3-band EQ + Contour, and loudspeaker coupling | Basstra's `BassAmp` | `AmpRig` |
| `Filters/AnalogFilter.h` | `AnalogFilter<MaxOrder>`: arbitrary-order continuous `b(s)/a(s)` bilinear discretizer with `matchHz` prewarp, settled-tail detection, and denormal flush | Press78 `AnalogFilter.h` | Press78 |
| `Filters/Biquad.h` | `Biquad`, `BiquadPair` (`Double2`), and staggered-wavefront serial cascades `BiquadCascade2` (`Double2`) & `BiquadCascade4` (`Float4`) with zero added latency, in-place block processing, denormal-safe tails, and prewarped cookbook designs (`Shape::BandPassConstSkirt`, `DesignResonator`). `SetCoefficients`/`SetBoth` preserve delay state; `DesignPeakFromAmplitude`/`DesignShelfFromAmplitude` retain poles at 0 dB | Keyra's `PianoModel.cpp`, Respira, Maremba | `BassAmp`, `Microphone`, `Radiation`, `TapeMachine`, Keyra, Maremba, Respira, Retra |
| `Filters/DelayLine.h` | Fixed-storage power-of-two delay line (`DelayLine<T, Capacity>`) supporting `float`, `double`, and `Double2`, free fractional polynomial interpolators (`InterpolateLinear`, `InterpolateHermite3`, `InterpolateBSpline3`, `InterpolateLagrange3`, `InterpolateLagrange5`, `InterpolateLagrange7`, plus `Lagrange3Weights`/`Lagrange7Weights`), `KaiserSincTable<Taps, Phases>`, and smoothstep integer `CrossfadeTap` | Retra, Binaurel, Basstra, Electry, Oregana, YouKnow | Basstra, Electry, Oregana, Respira, Retra, YouKnow |
| `Filters/Hilbert.h` | 17th-order elliptic halfband polyphase allpass network (`HilbertTransformer`) packed in `Double2` lanes for wideband 90-degree quadrature `AnalyticSample` pairs and ripple-free `Envelope` detection | new | — |
| `Filters/OnePole.h` | `OnePole` & `OnePolePair` (FP64 TPT low/high/allpass/shelf), `OnePoleSection` (bilinear shelves/emphasis/reciprocal), `MatchedPole` & `MatchedPolePair` & `MatchedPoleZero` (Nyquist-matched), `VicanekOnePole` (difference-form), `DcBlocker`, `PoleAtRate`, `SmootherAtRate`, and `CascadeVariance` | Retra `Filters.h`, YouKnow `YouKnowEngine.h` & `YouKnowOutputJack.h`, Maremba `DspMath.h`, Respira `DspMath.h`, and `Tape/TapeMachine.h` | `Room`, `TapeMachine`, Maremba, Oregana, Press78, Reboot, Respira, Retra, Unrest, YouKnow |
| `Filters/OtaSvf.h` | Nonlinear trapezoidal 2-integrator OTA SVF (`OtaSvf`, `OtaSvfNetwork`) with per-stage `tanh` Newton solver + monotone bracketed fallback, prewarp knee/decramping, `Double2` `ProcessPair`, and `TanhEstrin`-accelerated 4-voice `ProcessQuad` | Ceres `ceres.cpp` | Ceres |
| `Filters/SecondOrderAllpass.h` | Difference-form 2nd-order dispersion allpass `SecondOrderAllpass<T>` (`float`, `double`, `Float2`, `Double2`) with exact `H(1) = 1` across retuning, plus `SecondOrderAllpassCoefficients` and `SecondOrderAllpassPhase` | Aculele `SecondOrderAllpass` | Aculele, Aculyre, Acustra |
| `Filters/StringLoss.h` | Waveguide string HF loss sections: `DesignBendingLoss` (20/160 dB/s collocation), `DesignConstantLoss` (two-relaxation passive fit + `airRoot` + optional `viscous`), and `UnitDcSection<T>` (`float`, `double`, `Float2`, `Double2`) with exact `H(1) = 1` | Aculele & Aculyre `bendingLossSection` / `constantLossSection` / `UnitDcSection`, Acukoto `viscous` loss | Acukoto, Aculele, Aculyre, Acustra |
| `Filters/Thiran.h` | Difference-form 1st- and 2nd-order Thiran fractional-delay allpasses `Thiran1<T>` and `Thiran2<T>` (`float`, `double`, `Float2`, `Double2`) with exact `H(1) = 1`, `Thiran1Coefficient`, `Thiran2Coefficients`, `Thiran1DelayAnchor`, `Thiran2DelayAnchor`, and `Thiran2PhaseLag` | Aculele (`H(1)=1` difference form), Aculyre, Remit `MovingReadPair` | Acukoto, Aculele, Aculyre, Acustra, Maremba, Remit |
| `Filters/TptStateVariable.h` | Prewarped topology-preserving state-variable filter, integrator reconstruction on retune, scalar or `Double2` SIMD updates (`TptSvfCoefficients<T>`), plus multi-mode trapezoidal `TptSvfSection<T>` / `TptSvf<T>` (`LowPass`, `BandPass`, `HighPass`, `Notch`, `AllPass`, `Peak`, `LowShelf`, `HighShelf`) safe for per-sample sweeps | Convretor, Lamer, Recut, Unrest `LowLatencyBank` | Binaurel, Convretor, Lamer, Oregana, Recut, Retra, Unrest, YouKnow |
| `Oversampling/LinearPhaseHalfband.h` | Linear-phase FIR half-band & arbitrary integer-factor oversampling: Remez 129/33/17-tap `LinearPhaseOversampler8x` & `LinearPhaseDownsampler8x`, `KaiserHalfband2x`, multi-channel `float`/`double`/`Float2`/`Double2` `KaiserHalfband2xN` & `KaiserHalfbandUpsampler2xN`, `kKaiser127Taps`, `IntegerFactorDecimator` (including symmetric-folded `Double2` odd-tap `PrepareSymmetric`), and `StereoFirOversampler` (`Double2` 1x/2x/4x/8x, exact `0/31/37/39` base-rate latency, `ProcessDualIn`, L==R detection) | Unrest `Oversampler.h`, Trancera `Oversampling.h`, Acustra/Aculele `OutputRate.h`, Lamer `Halfband.h`, Recut 8x stage, Ceres `Decimator`, and `Rigs/AmpStage.h` | `AmpStage`, `RateBridge`, Acukoto, Aculyre, Basstra, Ceres, Electry, Lamer, Reboot, Recut, Retra, Trancera, Unrest, YouKnow |
| `Oversampling/PolyphaseHalfband.h` | Low-latency IIR polyphase allpass half-bands: `Fast2Halfband2x` (1x..16x `PolyphaseDecimator` with `KeepStages` & `FlushTiny`), `Elliptic12Halfband2x` (>159 dB stopband, `AdaptivePolyphaseOversampler`), `Hiir19Halfband2x` (`Double2` 19th-order HIIR), and `PolyphaseHalfband2x::ClearLane` + `Float2` lane support | Respira `Decimator.h`, Maremba `Oversampler.h`, Recut `HiirHalfband2x`, and `Tape/TapeMachine.h` | `TapeMachine`, Maremba, Recut, Respira |
| `Oversampling/RateBridge.h` | Fixed-rate <-> host-rate conversion: exact 128-bit IEEE-754 `ComputeGridPosition` & `ExactLatencySamples`, 64-tap `Float4` `RateBridge` scatter/gather, and zero-vector `WindowedSincResampler` (`TicksNeededForFrames`, `AdvanceIdle`, silence skip) | Press78 `OutputSRC`, Oregana `RateBridge.h`, and Trancera `Resampler.h` | Oregana, Press78, Trancera |
| `Control/ControlCurve.h` | `ControlCurve` (`Linear`, `Log`, `Stepped`, `Sigmoid`), `ControlRange`, `Sigmoid`/`InverseSigmoid`, and `FromNormalized`/`ToNormalized` parameter mappers | Oregana `OreganaControls.h` & Respira `RespiraControls.h` | Oregana, Respira |
| `Control/Smoother.h` | `LinearRamp`, `OnePoleSmoother`, `SettlingGlide`, `BatchGlide`, `TriangularSmoother<MaxHalfLength>`, `QuinticGlide` (`QuinticStep`, `QuinticDerivative`), and `PendingCrossfader<T>` | Remix `Glide`, Lamer `ControlSmoother.h`, Remit `Fading<T>`, Aculele `settlingGlide`, Electry `reach`, Retra `Ramp`, and `Tape/TapeMachine.h` | `TapeMachine`, Acukoto, Aculele, Acustra, Ceres, Lamer, Maremba, Press78, Reboot, Remit, Remix, YouKnow |
| `Dynamics/OutputStage.h` | `OutputStage<Channels>` in `protocodus::dsp::dynamics` (with `protocodus` alias) with linked look-ahead peak limiting, exact `<= ceiling` enforcement, configurable ceiling, multi-bus link masks (`SetLinkMasks`, `SetGroupCeiling`, `ResetGroup`, `ResetChannel`), optional L1-guarded 4x polyphase true-ISP peak detection + 30 ms LF hold (`kTruePeakLimiter`), and optional soft-knee compression (`kVuGuard`) | the Rack portfolio's shared output stage & Maremba's true-ISP detector | Acukoto, Aculele, Aculyre, Acustra, Basstra, Electry, Keyra, Maremba, Oregana, Reboot, Respira |
| `Dynamics/SlidingMinimum.h` | Fixed-storage monotonic deque `SlidingExtrema<T, Capacity, Compare>` (`SlidingMinimum`, `SlidingMaximum`) over fixed or variable-width (`PushAt`/`ExpireBefore`) sliding windows; supports float/double, custom comparators, and non-power-of-two capacities | Maremba true-peak protection, portfolio output stage, Reform `MorphEngine` | `OutputStage`, Reform |
| `Dynamics/StereoPeakGuard.h` | Zero-latency linked peak gain with instant attack, exponential recovery and gain-reduction metering | Ceres and Press78 Rack output protection | Ceres, Press78 |
| `Microphones/Microphone.h` | a microphone after its capsule: the first-order pattern, the gradient's lift near a source, its loss off axis, its maker's on-axis curve and its amplifier's second harmonic; the DPA 4006A, Schoeps MK 4 and MK 2S, Neumann M 150, Telefunken ELA M 251E, Shure SM57, Royer R-121 and Neumann U 87 Ai | Keyra's microphones in `PianoModel.cpp`, with the lift's leak made trapezoidal | `AmpRig`, Keyra |
| `Reverbs/AcousticCaptureRoom.h` | `AcousticCaptureRoom` renders the 5.2 × 4.1 × 2.7 m stereo room, including fractional image paths, four input diffusers, eight damped feedback lines, weighted-energy calibration and the host-rate wet-side high-pass. `AcousticCaptureRoomDesign` exposes the underlying acoustic coefficients | Acustra and Aculele | `LongCaptureRoom`, Acustra and Aculele |
| `Reverbs/Church.h` | `Church` (up to 192 kHz) and compact `Church48k`: stereo early reflections, four source positions and coupled 16-line nave and transept feedback networks, with independent architecture, modulation and freeze controls | Oregana and Churech’s two-volume church | Oregana |
| `Reverbs/ConcertHall.h` | `ConcertHall` (up to 192 kHz) and compact `ConcertHall48k`: golden-ratio and Fibonacci 32-line Hadamard tank, 4-stage diffuser, 16-line Hermite drift modulation, 8-line inner dispersion, symmetrical Thue-Morse/Walsh readout, and 13-tap geometric early reflections (`ConcertHallDesign`, `ConcertHallTankState`, `ConcertHallGeometry`) | Keyra’s concert-hall reverb in `PianoModel.cpp` | Keyra |
| `Reverbs/HouseholderRoom.h` | Six early taps per side, four input diffusers and an eight-line Householder feedback network with 1.1 s bass and 0.45 s treble decay | Aculyre and Acukoto's shared stereo room response | — |
| `Reverbs/LongCaptureRoom.h` | Full-rate directional capture room with a 1.1 s bass decay, 0.45 s decay at 4 kHz and a 150 Hz wet-side high-pass. Its 22.05–192 kHz delay storage and rate-specific level calibration are independent of the guitar and ukulele adapters. | Same capture room algorithm, with the original lyre and koto decay targets | Aculyre and Acukoto |
| `Reverbs/Room.h` | Parameterized `DiffuseRoom` (16-line Householder FDN, golden-angle drift, 4 Schroeder diffusers, 5 XY early reflections, O(1) `Reset()`, zero-input sleep), `AbsorptionFilter`/`AbsorptionPair<Anchors, Order>` (`DesignBoundFixed` ceiling relaxation, dual-bank crossfading, 2/4-pair interleaved block loops), `CayleyScatter<Pairs>` (exact `c^2+s^2=1` rotation), and optional LF ear coherence | Respira `Room.h`, Binaurel `LateReverb.h`, Remit `Absorption.h`, and Maremba `RoomScatterMotion.h` | Remit, Respira |
| `Reverbs/StudioRoom.h` | the amp's living room (5 by 4 by 2.5 m, 0.5 s, the air's treble loss): image sources for each surface's first reflection, and the later reflections' diffuse field at Sabine's level, heard by two microphones as one field below the frequency their spacing parts it and two above | new | `AmpRig` |
| `Speakers/Loudspeaker.h` | a speaker cabinet as the electrical load an amp drives (Small's equivalent circuit, closed or open back, any series and parallel wiring) and its cones' velocity; Celestion's Vintage 30, G12T-75 and A-Type from their published specifications, plus 15-inch and 10-inch bass drivers | new | `BassAmp`, `PowerAmp`, `Radiation`, `StudioRoom`, `AmpRig` |
| `Speakers/Radiation.h` | what a cone sends 1 m along its axis (a rigid piston, with sections fitted to the maker's chart for the breakup and the coil's real inductance), split at its breakup into the whole cone's part and the inner cone's, each reaching a point at any distance and angle as a baffled piston of its radius does; the Vintage 30, G12T-75, A-Type and 1x15/8x10/4x10 bass cones | new | `AmpRig` |
| `Rigs/AmpRig.h` | guitar and bass amps on a living room's floor, heard by two microphones: `HotRod` or `BassTubeStudio`/`BassRockStack`/`BassSolidPunch` at an oversampled rate to the speaker's cone, then open 1x12, closed 4x12, or bass 1x15/8x10/4x10 cones, their reflections and the room's later field reaching each microphone at the host's; each microphone's type, position, distance and angle, its level kept as it moves, and one off putting the other on both sides; the room's share, from none to the whole room; amp, channel and cabinet switched under a fade | new | `AmpStage` |
| `Rigs/AmpStage.h` | `AmpStage`: shared host-rate stereo wrapper around `AmpRig` with 2x Kaiser (23-tap) halfband upsampling/decimation, 10 ms continuous control smoothing, warmup, glitch-free bypass crossfade, per-cabinet normalization, and non-finite input sanitization | Electry's `StratAmp` and Basstra's `BassAmp` | Basstra, Electry |
| `Tape/TapeMachine.h` | `TapeMachine`: stereo and mono magnetic tape machine processor with `Thru`/`Input`/`Sync`/`Repro` paths, adaptive 12-pole elliptic halfband oversampling, prewarped NAB/IEC1/IEC2 emphasis and exact reciprocal de-emphasis, AC-biased Jiles-Atherton hysteresis plus a fast allpass-split p-norm behavioral engine, speed-dependent head contour, modulation and cubic oxide noise, quadrature hum, Hermite wow/flutter, AM flutter, crosstalk and VU ballistics | new | — |
| `Spectral/Fft.h` | Fixed-size zero-allocation `ComplexFft<T, Size>` and packed `RealFft<T, Size>` (`ForwardUnordered`/`InverseUnordered`), runtime `RealPairFft<MaxSize>` with `Double2` radix-4 butterflies & dual-real packing, and WOLA windows (`BuildHannWindow`, `BuildSqrtHannWindow`, `BuildSkewedHannWindow`) | Unrest `Fft.h` / `SpectralEngine`, Reform `Fft.h` | Maremba, Reform, Unrest |
| `Spectral/PartitionedConvolver.h` | Fixed-capacity zero-allocation uniform partitioned overlap-save convolver (`PartitionedConvolver<T, MaxBlockSize, MaxPartitions>`) with runtime `Prepare(blockSize)` and `alignof <= 8` | Maremba `CloseCapture.h`, Binaurel | — |
| `Waveshapers/AdaaShaper.h` | Tabulated ADAA1/ADAA2 waveshapers (`AdaaTable<MaxSize>`, `Adaa1`/`Adaa1Pair`, `Adaa2`/`Adaa2Pair`, `DroopCompensator`) with Simpson + Hermite F1/F2 tables, `r = 2 - sqrt(3)` allpass droop compensator, and `Double2` SIMD lanes | Retra `Shaper.h`, Unrest `AnalogStage.cpp` | Retra, Trancera |
| `Oscillators/Blep.h` | Analytic 2-sample `PolyBlep`/`PolyBlamp`, 3-tap minimum-phase `1/sinc^2` `EdgeLevel` compensator, 4-point Lagrange `PolyBlep4`, fixed-ring Kaiser-sinc `SincStepBuffer<HalfWidth, Phases>`, and 64-bit fixed-point `FixedPointSincStepBuffer` | Ceres `ceres.cpp`, YouKnow `YouKnowChorus.cpp`, Reboot `StepBuffer.h` | Ceres, Reboot, YouKnow |
| `Modal/ModalBank.h` | SoA `lanes=4/8` SIMD modal resonator bank (`ModalBank<MaxModes, Lanes, MaxCoordinates, Outputs>`) with `Float4`/`Double2` execution, x86-64 AVX2/FMA3 runtime dispatch (`HasAvx2Fma`), optional 4-channel quadrature radiation (`Process4`, `RunModesPrecise4`, `SetModeQuadrature`), `RunModesPrecise` Nyquist-tail precision mode, `GroupKind` run-skipping, phase-preserving retune, and `RateInvariantResonatorGain` | Aculyre `ModeBank.h`, Acukoto `ModeBank`, Aculele `AculeleEngine.cpp`, Maremba `DspMath.h` | Maremba |

## Planned

Components that already exist, often more than once, in the products. Each
moves here by the same steps: bring in the best of the copies with its tests,
switch every product that carries one (identical output, or a version bump
when the better copy changes its sound), and delete the product's copy.

| File | What it will give you | Today in |
| --- | --- | --- |
| `Pickups/MagneticPickup.h` | a magnetic pickup reading a string by the flux law | Electry, Basstra's copy |
| `Amps/` | the other two preamps and power amps, and three guitar amp models with clean, overdrive and distortion channels | new, for Electry; Basstra adds its bass amps |
| `Speakers/` | ported cabinets | new (Retra's `Speaker.h` is earlier work) |
| `Microphones/` | the ELA M 251E's loss off axis, once a polar plot of it is published | new |
| `Testing/` | `ParameterMatrix.h`, `FuzzHarness.h`, `PresetDemoRenderer.h` | the Rack repo's `Tools/portfolio/`, copied into every product |
| `Scripts/` | `update_readme_blocks.py`, `validate-plugins.sh` | the Rack repo's `Tools/portfolio/`, copied into every product |

> **Scope & invariants:** Rack-only Jukebox SDK glue (`FadeForMute`, 100 ms key-only lamp tracker, `Snapshot` rewind, `cvGateInhibited_` / pitch-before-gate CV coalescing, and `Tests/HostMock/Jukebox.h`) belongs in `reason-rack-extension/Examples/Common/`, not `ProtocodusDSP`. All promoted modules preserve `ProtocodusDSP`'s zero-`<vector>`, zero-`<cmath>` (plus zero-`<cstring>` via `Builtins.h` `__builtin_mem*` wrappers), and `alignof <= 8` invariants.

## Using it in a product

A product mounts this repository as the submodule `External/ProtocodusDSP`,
pinned to a commit, and includes headers by their path under `Source/`:

```cmake
add_subdirectory(External/ProtocodusDSP)
target_link_libraries(<Name>DSP PUBLIC Protocodus::DSP)
```

```cpp
#include "ProtocodusDSP/Math/FastMath.h"
```

The Rack adapter compiles the product's sources with
`Instrument/External/ProtocodusDSP/Source` on its include path; the Rack
checkout fetches the nested submodule with `git submodule update --init
--recursive`. Never put a folder below `Source/` on an include path.

## Build and test

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
ctest --test-dir build -L unit --output-on-failure
build/ProtocodusDSPBenchmark
```

`ProtocodusDSPCxx17` compiles every header as the Rack does (C++17,
`-fno-builtin -fno-exceptions -fno-rtti`, warnings as errors), and
`ProtocodusDSP.NoLoadTimeGlobals` asks Clang that no header needs code to run
when a device loads. `-DPROTOCODUSDSP_ENABLE_SANITIZERS=ON` builds the suites
under ASan and UBSan. `ProtocodusDSPBenchmark` times each function against the
C library on this machine.

## Version history

| Version | Change |
| --- | --- |
| 0.1.0 | The library's layout, rules and checks; fast maths, Hermite tables, linear circuits, and the 12AX7, 6L6GC, EL34 and 6550. |
| 0.2.0 | Fast maths gathered from the products: `Exp2` and `Exp` on a 128-entry table (within 0.52 ulp, where `Exp` was 441 ulp out near 700) and `Log` and `Log2` on another (0.75 and 0.85 ulp, from 2.9 and 3.9), all faster; `Sin`, `Cos`, `Tan` and the turns forms, and `SinTurnsFast`; `TanhFast` without an exponential up to 19; exact `Trunc`, `Floor`, `Ceil` and `Round`; `RoundToInt` no longer rounds 0.49999999999999994 up. Every result of `Exp`, `Exp2`, `Log`, `Log2`, `Pow`, `Softplus`, `Tanh` and `TanhFast` at or above 1 may move in its last bits. |
| 0.3.0 | `ConstexprSqrt` (correctly rounded), `ConstexprExp` and `ConstexprLog` (within 0.76 and 0.83 ulp) for tables built at compile time, the same on every platform. `Random`: one generator in place of the products' ten, with exact skip-ahead and a Gaussian about ten times faster than Box-Muller. `Double2` and `Float4` in place of eight copies, safe as members on the Rack's heap. |
| 0.4.0 | A speaker cabinet as the load an amp drives, with Celestion's Vintage 30, G12T-75 and A-Type; junction diodes and the R3000; the push-pull power amp on its sagging supply, with Fender's Hot Rod Deluxe. `TubeCircuit` solves diodes too, and its Newton steps now keep to Armijo's rule on the sum of the residuals' squares, so a stage clipped hard into its flyback diodes converges; a pentode's plate below its cathode draws nothing (Koren's arctangent ran it backwards); tubes in parallel as one; the 6L6GC's capacitances from SED's data sheet (10, 0.6 and 6.5 pF, where they were the 6550's). On `main`, `Tape/TapeMachine.h` added stereo/mono magnetic tape machine modeling (`Thru`/`Input`/`Sync`/`Repro` paths, adaptive 4x/2x/1x polyphase halfband oversampling, NAB/IEC1/IEC2 emphasis, AC-biased Jiles-Atherton and behavioral saturation, head contour, noise, hum, wow/flutter, crosstalk, and VU metering). |
| 0.5.0 | Cookbook biquads, and microphones: Keyra's five (DPA 4006A, Schoeps MK 4 and MK 2S, Neumann M 150, Telefunken ELA M 251E) and the Shure SM57, Royer R-121 and Neumann U 87 Ai, each on its maker's curve, with the first-order pattern, the lift near a source (its leak now trapezoidal, which takes 0.3 dB of Keyra's lift off at 2 kHz 5 cm from a source) and the loss off axis, one shelf fitted to each published polar plot (the ELA M 251E has none) under a 1 - cos law. |
| 0.6.0 | A cone's sound at any distance and angle: what it sends along its axis, from the rigid piston and Celestion's charts, the whole cone below its breakup and the inner cone above, each with a baffled piston's level and angle, and the power it sends round a room. The amp's living room: first reflections from image sources, the later field at Sabine's level, 0.5 s in the bass and the air's 0.38 s at 8 kHz. A microphone takes a room's arrivals beside its source, each lifted near it as the source is, and a diffuse field through its pattern. The Hot Rod Deluxe's preamp, its three channels from its schematic, each stage within 10 % of the gain the drawing reads; a second 12AX7, the one those readings bear out. The amp rig: the Hot Rod Deluxe at the amp's rate into an open 1x12 or a closed 4x12, the room and two microphones at the host's, and how much of the room they hear. `TubeCircuit` and `LinearCircuit` take two rows or columns to an instruction where the order of the sums allows it (the same output, bit for bit), and a sample's last Newton step reuses the last factors: a Hot Rod Deluxe a fifth faster, as close to a fully converged solve as before. A sample now runs to 100 Newton steps where it ran to 12: a power amp clipped into its flyback diodes needs up to that a few samples a cycle, and the errors left at 12 rumbled at 40-70 Hz under a driven note, as loud as the note; the mean cost is unchanged. A power amp solves for its tubes' voltages, where its output transformer made the currents a poor unknown: the Hot Rod Deluxe's rig takes 37 % of a core where it took 51 to 63 % (2x rate, Strat strums through each channel, development machine), and lands nearer a fully converged solve than before. Merged with `Tape/TapeMachine.h` from `main`; added `BiquadPair` + FastMath biquad design, `FlushDenormal`, `Cone::ReadPair` precomputed Lagrange taps, `Double2`-packed `DiffuseField` Hadamard/FDN, `TubeCircuit` 1x1/2x2 Jacobian fast paths and `LinearCircuit` 2-pair unrolling, and `AmpRig` silent-wake and zero-room pruning. |
| 0.7.0 | Generalized shared amp/cabinet/room simulator for both guitar and bass: added 15-inch and 10-inch bass drivers and cones (`Speakers/Loudspeaker.h`, `Speakers/Radiation.h`), `Amps/BassAmp.h` (`TubeStudio`, `RockStack`, `SolidPunch` with Clean/Overdrive/Distortion, 3-band EQ + Contour, B+ sag, and `LinearCircuit` speaker load), extended `Rigs/AmpRig.h` with bass amps/cabs (1x15, 8x10, 4x10) and `SnapState`/`Reset`, and added `Rigs/AmpStage.h` (shared 2x Kaiser halfband, 10 ms continuous control smoothing, warmup, glitch-free bypass crossfade, cabinet normalization, and non-finite sanitization). |
| 0.7.1 | Bass realism & cabinet voicing overhaul (`Speakers/Loudspeaker.h`, `Speakers/Radiation.h`, `Amps/BassAmp.h`, `Rigs/AmpRig.h`): deepened 15-inch/10-inch bass driver Fs and enclosure air compliance, added ported/body weight and tamed 1.5–4 kHz cone breakup peaks on `kBass115Cone`/`kBass810Cone`/`kBass410Cone`, lowered `BassAmplifier` rumble cutoff to 18 Hz, moved `preEmphasis` and tone-stack mids to warmer bass/low-mid centers, and added subtle even-harmonic preamp/transformer warmth. |
| 0.8.0 | Per-microphone volume, constant-power pan, and phase invert (`Microphones/Microphone.h`, `Rigs/AmpRig.h`). |
| 0.8.1 | Added `FlushDenormal(Float4)`, `Clamp` (`Double2`, `Float4`, scalar bounds), `Transpose4x4`, orthonormal `Hadamard4`/`Hadamard16`, and `CatmullRom` (`float`, `double`, `Float4`) to `Math/Simd.h`, with full vector/scalar lane parity tests. |
| 0.10.0 | Added the portfolio output guard and its existing contract to `Dynamics/OutputStage.h`, preserving the original arithmetic, channel linking and latency. |
| 0.11.0 | Extracted the church model used by Oregana and Churech. The organ loft and four selectable buildings retain their geometry, reflection paths and decay laws. |
| 0.12.0 | Extracted Aculyre and Acukoto’s small stereo room with its existing delays, damping and bounded history reset. |
| 0.13.0 | Shared the acoustic capture room design used by Acustra and Aculele. Each engine retains its delay storage, converter and render path. |
| 0.14.0 | Shared the complete wet processor and its SIMD kernels for Acustra and Aculele. Each host adapter retains its rate converter. |
| 0.15.0 | Added scalar and SIMD topology-preserving state-variable sections and the band-detector state update used by the Rack effects. |
| 0.16.0 | Shared the piezo pickup’s electrical circuit and its rail-clipping correction across Acustra, Aculele and Aculyre. |
| 0.17.1 | Corrected the church delay lengths at high sample rates and the wake-up of cancelling spatial sources. Added a 48 kHz storage specialization and cleared inaudible feedback in the Householder room. |
| 0.17.0 | Added the long capture room for Aculyre and Acukoto, with native-rate delay lines and calibration shared by preset engines at the same sample rate. |
| 0.18.0 | Shared the look-ahead minimum with Maremba and the zero-latency stereo peak guard between the Ceres and Press78 Rack adapters. |
| 0.19.0 | Extracted the golden-ratio (`phi`) and Fibonacci concert-hall reverb (`Reverbs/ConcertHall.h`) from Keyra, offering room, hall, and church reverbs together with `StudioRoom`/`AcousticCaptureRoom`/`LongCaptureRoom` and `Church`. |
| 0.20.0 | Added `Float2`, two-lane swaps, eight-point Walsh-Hadamard transforms and four-quadrant `Atan2`. StudioRoom shares the unscaled transform. Biquads gained a Q-parameterized low shelf, state-preserving coefficient setters and `DesignShelfFromAmplitude` for live retuning through 0 dB. TapeMachine uses the shared biquads and their `1e-100` state floor, preserves calibration EQ history across trim changes and flushes processed mono and stereo float output below `1e-20` in magnitude to zero. `Dynamics/OutputStage.h` added opt-in L1-guarded 4x polyphase true-ISP detection and 30 ms LF hold (`LimiterSettings` / `kTruePeakLimiter`) while keeping default mode bit-exact. `Amps/BassAmp.h` and `Amps/PowerAmp.h` upgraded `TubeStudio` (B-15N 12AX7 + 2x 6L6GC) and `RockStack` (SVT 12AX7 + 6x 6550) from behavioral waveshapers to schematic `TubeCircuit` + `PushPullAmp` models. Added staggered-wavefront serial biquad cascades (`BiquadCascade2`, `BiquadCascade4`), multi-mode modulation-safe `TptSvfSection`/`TptSvf`, `Filters/DelayLine.h` (`Linear`, `Hermite3`, `BSpline3`, `Lagrange5`), `Filters/Hilbert.h` (`HilbertTransformer`), and `Spectral/Fft.h` (`ComplexFft` with unordered DIF/DIT convolution and `RealFft`). |
| 0.21.0 | Core Math & `OutputStage` cleanup: zero `<cmath>` / `<cstring>` across all 38 headers (`Source/ProtocodusDSP/`). Extended `Math/Builtins.h` (`MemCopy`, `MemMove`, `MemSet`, `MemCmp`, `IsSubnormal`, `NextAfter`, `RoundToInt64`, `Lround`, `CeilToInt`, `FE_UNDERFLOW`-safe `NarrowAbove`, `Sanitize`); added `Math/CpuFeatures.h` (`HasAvx2`, `HasAvx2Fma`); decoupled `Ziggurat::Gaussian` in `Math/Random.h` from `SplitMix64` while keeping `Random::Gaussian()` bit-identical; added `Expm1`, `Log10`, `Exp10`, `Sinh`, `Asinh`, `Atanh`, `Asin`, `Acos`, `Cbrt`, `Hypot`, `Erfc` (`double`) and `Exp2`, `Exp`, `Log`, `Log2`, `SinCos`, `Atan2` (`float`) to `Math/FastMath.h`; added `Int4`/`UInt4`, comparisons + `Select`, `ToInt4`/`ToFloat4`, scalar-broadcast operators, `AnyMagBitsExceed`/`FlushTiny`/`Sanitize`, `CatmullRom(Double2)`, and vectorized `TanhFast`/`Tanh`/`Exp2`/`Exp`/`Log2`/`DecibelsToGain`/`GainToDecibels` to `Math/Simd.h`. Removed `<cmath>` across `Triode.h`, `Pentode.h`, `PiezoPreamp.h`, `StereoPeakGuard.h`, `Diode.h`, `AcousticCaptureRoom.h`, `HouseholderRoom.h`, and `OutputStage.h`. Hardened `Dynamics/OutputStage.h`: moved symbols into `protocodus::dsp::dynamics` (with `protocodus` `using` aliases), enforced exact `<= ceiling` output bounds, and added configurable ceiling plus multi-bus link masks (`SetLinkMasks`, `SetGroupCeiling`, `ResetGroup`, `ResetChannel`). |

| 0.22.0 | High-impact cross-line extractions (49 headers across 15 folders, zero `<cmath>`/`<cstring>`/`<vector>`, `alignof <= 8`): added `Filters/OnePole.h` (`OnePole`, `OnePolePair`, `OnePoleSection`, `MatchedPole`, `MatchedPolePair`, `MatchedPoleZero`, `VicanekOnePole`, `DcBlocker`, `PoleAtRate`, `SmootherAtRate`, `CascadeVariance`) and `Filters/AnalogFilter.h` (`AnalogFilter<MaxOrder>`); added `Control/Smoother.h` (`LinearRamp`, `OnePoleSmoother`, `SettlingGlide`, `BatchGlide`, `TriangularSmoother`, `QuinticGlide`, `PendingCrossfader`) and `Control/ControlCurve.h` (`ControlCurve`, `FromNormalized`/`ToNormalized`); added `Oversampling/PolyphaseHalfband.h` (`Fast2Halfband2x`, `PolyphaseDecimator`, `Elliptic12Halfband2x`, `AdaptivePolyphaseOversampler`, `Hiir19Halfband2x`), `Oversampling/LinearPhaseHalfband.h` (`LinearPhaseOversampler8x`, `LinearPhaseDownsampler8x`, `KaiserHalfband2x`, `StereoFirOversampler`), and `Oversampling/RateBridge.h` (exact IEEE-754 grid `ComputeGridPosition`/`ExactLatencySamples`, `Float4` `RateBridge`, `WindowedSincResampler`); added difference-form `Filters/Thiran.h` (`Thiran1`/`Thiran2`), `Filters/StringLoss.h` (`DesignBendingLoss`, `DesignConstantLoss`, `UnitDcSection`), and `Filters/SecondOrderAllpass.h`; added `Reverbs/Room.h` (`DiffuseRoom` 16-line Householder FDN + golden-angle drift + 4 Schroeder diffusers + XY early reflections with O(1) `Reset()`, `AbsorptionFilter`/`AbsorptionPair`, `CayleyScatter`, and ear coherence). Retired internal `OnePole`, `ParamSmoother`, `HalfBand2x`/`AdaptiveOversampler` in `Tape/TapeMachine.h` and `KaiserHalfband2x` in `Rigs/AmpStage.h`. |
| 0.22.1 | `GaussianOf(word)`: `Random`'s Gaussian on one 64-bit word of a product's own generator, taking exactly that word, so a product keeps its stream and its skip-ahead and gains the faster, exact Gaussian. `Random::Gaussian` is unchanged to the bit. |
| 0.23.0 | Specialized & SIMD portfolio extractions (55 headers across 18 folders, zero `<cmath>`/`<cstring>`/`<vector>`, `alignof <= 8`): extended `Spectral/Fft.h` with runtime `RealPairFft<MaxSize>` (`Double2` radix-4/radix-2 butterflies + `ForwardPair`/`InversePair`) and WOLA window builders (`BuildHannWindow`, `BuildSqrtHannWindow`, `BuildSkewedHannWindow`), and added `Spectral/PartitionedConvolver.h` (`PartitionedConvolver<T, MaxBlockSize, MaxPartitions>`); generalized `Dynamics/SlidingMinimum.h` (`SlidingExtrema`, `SlidingMaximum`); extended `Filters/TptStateVariable.h` (`Double2` coefficients/sections/SVF), `Filters/Biquad.h` (`Shape::BandPassConstSkirt`, `DesignResonator`), `Filters/DelayLine.h` (`Double2` interpolation, `KaiserSincTable`, `CrossfadeTap`), and added `Filters/OtaSvf.h` (nonlinear trapezoidal 2-integrator OTA SVF with `tanh` Newton + bracketed fallback, prewarp decramping, and `Double2` `ProcessPair`); added `Circuits/StateSpaceCircuit.h` (`MatrixExpPade13` + ramp-invariant active-subspace `StateSpaceCircuit`); added `Waveshapers/AdaaShaper.h` (`AdaaTable`, `Adaa1`/`Adaa2`/`Adaa1Pair`/`Adaa2Pair`, `DroopCompensator` `r=2-sqrt(3)`), `Oscillators/Blep.h` (`PolyBlep`, `PolyBlamp`, `EdgeLevel`, `PolyBlep4`, fixed-ring `SincStepBuffer`), and `Modal/ModalBank.h` (SoA `lanes=4/8` `ModalBank` with `RunModesPrecise`, `GroupKind` run-skipping, phase-preserving retune, and `RateInvariantResonatorGain`). |
| 0.24.0 | Multi-instrument reuse unlocks (56 headers across 18 folders, zero `<cmath>`/`<cstring>`/`<complex>`/`<vector>`, `alignof <= 8`): added `Math/Complex.h` (`math::Complex`, overflow-safe Smith division, `Polar`, `Exp`, `Sqrt`, `Abs`, `Arg`) and promoted `math::BesselI0` in `Math/FastMath.h` (removing 3 duplicate `detail::BesselI0` copies); extended `Oversampling/LinearPhaseHalfband.h` with multi-channel `float`/`double`/`Float2`/`Double2` `KaiserHalfband2xN` (`LoadOuterToInnerTaps`, `SetQuietBypass`, `DecimateBlock`/`DecimatePlanar`) and arbitrary integer-factor `IntegerFactorDecimator`; extended `Filters/DelayLine.h` with `Lagrange3Weights`/`InterpolateLagrange3`/`ReadLagrange3` and `Lagrange7Weights`/`InterpolateLagrange7`/`ReadLagrange7`; extended `Modal/ModalBank.h` with runtime x86-64 AVX2/FMA3 dispatch and 4-channel quadrature radiation (`Outputs = 4`, `SetModeQuadrature`, `Process4`, `RunModesPrecise4`); added O(1) `HotRodPreamp::Reset()` via `TubeCircuit::RestoreIdle` and wired it through `AmpRig::Reset`/`ResetAmp` and `AmpStage`. |
| 0.25.0 | Portfolio-to-DSP transfers (56 headers across 18 folders, zero `<cmath>`/`<cstring>`/`<complex>`/`<vector>`, `alignof <= 8`): unified `Math/Builtins.h` & `Math/Simd.h::FlushTiny` across all scalar (`float`, `double`) and vector (`Float2`, `Float2Fast`, `Double2`, `Float4`) types to zero `NaN`s in addition to `-0.0` and sub-threshold magnitudes (affects `OnePole`, `PolyphaseHalfband2x`, and `TapeMachine` on `NaN` inputs); added barrier-free `Float2Fast` (omits `KeepFloat2Width` barriers, trading cross-target rounding identity and x86 upper-lane scrubbing for FMA throughput in dependent loops), division-free `TanhEstrin`, and endpoint-exact monotonic `Log2Fast` (`FastMath.h` + `Simd.h`, exact at `2^k`, `< 5.0e-7` error); added `OtaSvf::ProcessQuad` (`Double2` 4-voice `TanhEstrin` solver) and optional `viscous` loss on `Filters/StringLoss.h::DesignConstantLoss`; extended `Oversampling/LinearPhaseHalfband.h` with symmetric-folded `Double2` odd-tap `IntegerFactorDecimator::PrepareSymmetric`, `StereoFirOversampler` `8x` mode (`0/31/37/39` latency), and `KaiserHalfbandUpsampler2xN`; added `PolyphaseHalfband2x::ClearLane` + `Float2` support; extended `Reverbs/Room.h` with `AbsorptionFilter::DesignBoundFixed` (preserving `DesignFixed` for `DiffuseRoom`) and `AbsorptionPair` `DesignBoundCoeffs`, dual-bank crossfading, flat-shelf state reset, and 2/4-pair interleaved block ops with per-block denormal flush; added 64-bit `SlidingExtrema::PushAt`/`ExpireBefore` for variable-width windows; and added 64-bit `Oscillators/Blep.h::FixedPointSincStepBuffer`. |

## References

Other open-source audio DSP libraries and curated directories available as
alternatives:

- [lsp-dsp-lib](https://github.com/lsp-plugins/lsp-dsp-lib) — SIMD-accelerated
  C++ audio DSP kernels for math, filtering, FFT, and dynamics.
- [Cycfi Q](https://github.com/cycfi/q) — Header-only C++ audio DSP library
  covering filters, dynamics, envelopes, and synthesis utilities.
- [awesome-audio-dsp](https://github.com/BillyDM/awesome-audio-dsp) — Curated
  collection of open-source audio DSP libraries, papers, and resources.

## Licensing

Source-available under the PolyForm Noncommercial License 1.0.0, with an
additional permission for official Protocodus builds (`LICENSE`). Third-party
attributions are in `THIRD_PARTY_NOTICES.md`.
