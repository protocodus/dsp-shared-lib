# Protocodus DSP Catalog (`v0.105.0`)

Reference guide for choosing, placing, and integrating the 178 headers across 24 folders in `Source/ProtocodusDSP/`. See [llms.txt](../llms.txt) for a compact overview and [README.md](../README.md) for the CI-checked header index and planned modules.

---

## 1. Decision Matrices by Domain

### Math (`namespace protocodus::dsp::math`)

| When to choose | Header | Key symbols |
|---|---|---|
| Libm-free scalar IEEE ops, bit casts (`-fno-builtin`-safe), memory ops, rounding, subnormal/sanitization, pi/ln constants | `Math/Builtins.h` | `Sqrt`, `Abs`, `Copysign`, `IsFinite`, `IsSubnormal`, `NextAfter`, `MemCopy`, `MemMove`, `MemSet`, `MemCmp`, `NarrowAbove`, `Sanitize`, `BitsOf`, `DoubleFromBits`, `FloatFromBits`, `FloorToInt`, `CeilToInt`, `RoundToInt`, `RoundToInt64`, `Lround`, `Trunc`, `Floor`, `Ceil`, `Round`, `FlushDenormal`, `FlushTiny`, `PowerOfTwo`, `Min`, `Max`, `Clamp`, `MonotonicLerp`, `LowestBit`, `kPi`, `kTwoPi`, `kHalfPi`, `kLn2`, `kLog2e`, `kSqrt2` |
| Compile-time / `constexpr` square root, exponential, and natural log for static tables | `Math/ConstexprMath.h` | `ConstexprSqrt`, `ConstexprExp`, `ConstexprLog`, `kConstexprInfinity`, `kConstexprNaN` |
| Libm-free complex arithmetic (`+`, `-`, `*`, Smith `/`, `Polar`, `Exp`, `Sqrt`, `Abs`, `Arg`) replacing `<complex>` | `Math/Complex.h` | `Complex`, `Conj`, `Norm`, `Abs`, `Arg`, `ExpI`, `Polar`, `Exp`, `Sqrt`, `IsFinite` |
| Setup-time freestanding x86-64 AVX2 / FMA3 runtime feature detection | `Math/CpuFeatures.h` | `HasAvx2`, `HasAvx2Fma` |
| High-throughput transcendental math, waveshaping, dB conversion (`double` + `float` overloads) | `Math/FastMath.h` | `Exp2`, `Exp2Fast`, `Exp`, `Expm1`, `Log`, `Log2`, `Log2Fast`, `Log1p`, `Log10`, `Exp10`, `Pow`, `PowFast`, `Softplus`, `Tanh`, `TanhFast`, `TanhEstrin`, `Sinh`, `Cosh`, `Asinh`, `Atanh`, `Asin`, `Acos`, `Atan`, `Atan2`, `Cbrt`, `Hypot`, `Erfc`, `BesselI0`, `Sin`, `Cos`, `SinCos`, `SinTurns`, `CosTurns`, `SinCosTurns`, `SinTurnsFast`, `CosTurnsFast`, `Tan`, `DecibelsToGain`, `GainToDecibels`, `GainToDecibelsFast`, `DecibelsToPower`, `PowerToDecibels`, `PowerToDecibelsFast`, `LogParts` |
| Internal `constexpr` lookup tables backing `FastMath.h` (`math::detail`) | `Math/FastMathTables.h` | `kExp2Table`, `kLogTable`, `kLog2Table`, `kTanhFastFine`, `kTanhFastTail` |
| Smooth $C^1$ cubic Hermite lookup table evaluated for `{value, slope}` at runtime | `Math/HermiteTable.h` | `HermiteTable<Size>` |
| Compile-time O(log k) GF(2) affine matrix-squaring jump-ahead for <= 31-bit XOR/XNOR LFSR noise generators | `Math/Lfsr.h` | `LfsrStepFn`, `LfsrJumpT<Powers>`, `LfsrJump` |
| `constexpr` O(log k) GF(2) affine matrix-squaring jump-ahead for <=31-bit XOR/XNOR LFSR noise generators | `Math/Lfsr.h` | `LfsrJumpT<Powers>`, `LfsrJump`, `LfsrStepFn` |
| Reproduce a seeded noise stream or a counter hash | `Math/RandomBits.h` | `Mix32` mixes one word. Assign the result of `XorShift32` or `Lcg32` back to the state. Only the latter accepts `UInt4`. `XorShift32Noise` owns one seed for unit, bipolar and three-draw sums. `SignedXorShift32` and `SignedXorShift32Sum3` update a caller-owned word for signed float draws. |
| Two-word clipped Box–Muller noise or an existing SplitMix64 counter | `Math/Random.h` | `BoxMullerNoise` with `Seed`, `Bipolar`, `ClippedGaussian`. Use `Random::FromState` for a raw counter. |
| Deterministic SplitMix64 uniform/bipolar PRNG + decoupled ziggurat Gaussian noise with O(1) `Skip(n)` | `Math/Random.h` | `Random`, `BoundedGaussianOf`, `Ziggurat` (`Gaussian`, `Sample`), `ZigguratProposal` |
| Stack-allocated streaming Givens-QR least-squares solver (`alignof <= 8`) with weights and `AddRidge` | `Math/LinearAlgebra.h` | `GivensQrSolver<MaxCols>` (`Reset`, `AddRow`, `AddRidge`, `Solve`, `ResidualRms`) |
| Reproduce bounded continuous variation at arbitrary times | `Math/NoiseCurve.h` | `NoiseCurve` and `Sample(axis)` |
| A bank of modes, partials, taps or unison voices whose sum peaks too high: choose each one's polarity at setup (inaudible alone, free at run time) | `Math/SignBalance.h` | `BalanceSigns` |
| Colored & sparse noise generators (−3 dB/oct pink, −6 dB/oct brown, sparse ±1 velvet) | `Math/ColoredNoise.h` | `PinkNoise` (Accurate/Economy), `BrownNoise`, `VelvetNoise`, `NoisePrng`, `PinkMode` |
| Solve a small square real system with partial pivoting | `Math/LinearAlgebra.h` | `math::SolveLinearSystem(matrix, rhs, result, minPivot)` uses fixed-size double arrays and an absolute pivot floor. Failure leaves the output untouched. |
| Invert a finite nonsingular real or complex matrix at setup (or pivot-floored `bool` overload) | `Math/LinearAlgebra.h` | `math::Inverse(matrix)` for guaranteed nonsingular inputs, or `math::Inverse(matrix, out, minPivot = 1e-18)` returning `false` cleanly on singular/near-singular/non-finite matrices without modifying `out`. |
| Portable SIMD lanes (`alignof <= 8`), integer masks/select, scalar-broadcast ops, 4x4 transpose, FDN Hadamard, Catmull-Rom, full `Double2` + `Float4` vectorized math | `Math/Simd.h` | `Double2`, `Float2`, `Float2Fast` (no width barrier), `Float4`, `WidenLow`, `WidenHigh`, `ToFloat4(low, high)`, `ToFloat4Clamped`, `Int4`, `UInt4`, `Select`, `ToInt4`/`ToFloat4`, `MulAdd`, `MulSub`, `Min`, `Max`, `Clamp`, `Abs`, `Copysign`, `FlushDenormal`, `FlushTiny`, `AnyMagBitsExceed`, `Sanitize`, `Sqrt`, `Sum`, `Low`, `High`, `Swapped`, `SwapPairs`, `Transpose4x4`, `Hadamard4`, `Hadamard8`, `Hadamard8Unscaled`, `Hadamard16`, `CatmullRom`, `Exp2`, `Exp2Fast`, `Exp`, `Expm1`, `Log2`, `Log2Fast`, `Log`, `Log1p`, `Log10`, `Pow`, `PowFast`, `Tanh`, `TanhFast`, `TanhEstrin`, `Sinh`, `Cosh`, `Sin`, `Cos`, `SinCos`, `SinTurns`, `CosTurns`, `SinCosTurns`, `Tan`, `Atan`, `Atan2`, `DecibelsToGain`, `GainToDecibels`, `GainToDecibelsFast`, `DecibelsToPower`, `PowerToDecibels`, `PowerToDecibelsFast` |
| Analytic Shockley diode / series resistor-exponential junction solve (`y + ln(y) = v` to `1e-15`), tail-accelerated & Hermite LUT `Double2` pair evaluation | `Math/WrightOmega.h` | `WrightOmega`, `WrightOmegaFast`, `WrightOmegaCache`, `WrightOmegaTable<Steps>` (`Eval`, `EvalPair`) |
| Stateless, modulo-free invertible butterfly permutation over power-of-two arrays or index spaces ($N = 2^d$, $d \in [1, 30]$; [openai/math family 238](https://github.com/openai/math/blob/main/CONTENTS.md#family-238)) | `Math/ThorpShuffle.h` | `ThorpForwardPass`, `ThorpInversePass`, `ThorpPermuteIndex`, `ThorpInverseIndex`, `ThorpRecommendedPasses`, `ThorpShuffle`, `ThorpUnshuffle` |
| Exact order-6 complex Hadamard ($T_6$) & maximal 3-MUB unitary scattering for 6 stereo pairs / 12 real channels, zero trig/tables ([openai/math family 266](https://github.com/openai/math/blob/main/CONTENTS.md#family-266)) | `Math/UnitaryMixers.h` | `TaoCubic6`, `TaoCubic6Adjoint`, `TaoCubic12`, `TaoCubic12Adjoint`, `Mub6Basis`, `Mub6Transform`, `Mub6Adjoint`, `Mub6Transition` |
| Setup-time Crouzeix / Lyapunov contractive balancing for non-normal Schur-stable state-space systems ($\|\tilde{A}\|_2 < 1$, $\kappa(S) \le 2$ when $W(A)\subset\mathbb{D}$; [openai/math family 325](https://github.com/openai/math/blob/main/CONTENTS.md#family-325)) | `Math/ContractiveBalance.h` | `ContractiveBalanceReport`, `EstimateNumericalRadius`, `SolveDiscreteLyapunov`, `ComputeContractiveBasis`, `ApplyStateSimilarity` |

### Filters (`namespace protocodus::dsp::filters`)

| When to choose | Header | Key symbols |
|---|---|---|
| Continuous `b(s)/a(s)` up to order 3, bilinear discretizer with prewarp and `< 1e-60` tail settling | `Filters/AnalogFilter.h` | `AnalogFilter<MaxOrder>` (`Design`, `Reset`, `Settled`, `CopyStateFrom`, `Follow`, `Process`) |
| Axial string waves and uniform stretch | `Filters/AxialWave.h` | `AxialString`, `AxialTuning`, `AxialWave` |
| Integrate squared transverse slopes along a string | `Filters/AxialStretch.h` | `AxialStretch`, `AxialCellTable`, `AxialReduction` |
| Static or live-modulated RBJ EQ / filter stages (`Biquad`, stereo `BiquadPair` on `Double2`, or staggered-wavefront serial cascades `BiquadCascade2` / `BiquadCascade4`) | `Filters/Biquad.h` | `Biquad`, `BiquadPair`, `BiquadCascade2`, `BiquadCascade4`, `ProcessCascade` (any number of `double` sections, two to a `BiquadCascade2`), `Shape` (`HighPass`, `LowPass`, `BandPass`, `BandPassConstSkirt`, `Notch`, `Peak`, `HighShelf`, `LowShelf`), `Section`, `BiquadDesignMethod` (`Cookbook`, `OneSided`, `Vicanek`), `Design`, `DesignOneSided`, `DesignVicanek`, `DesignWithMethod`, `DesignPeakFromAmplitude`, `DesignShelfFromAmplitude`, `DesignResonator`, `SetCoefficients`, `SetBoth`, `Retune`, `RetuneBoth`, `Clear`, `FlushDenormals` |
| Ratio-gain relinearized ZDF 4-pole Moog transistor ladder with optional ADAA1 `tanh` & bracketed Newton | `Filters/MoogLadder.h` | `MoogLadderMode` (`Lp4`, `Lp2`, `Hp4`, `Hp2`, `Bp4`, `Bp2`, `Notch`), `MoogLadderQuality` (`Static`, `Relinearized`, `TwoPass`), `MoogLadder`, `MoogLadderPair`, `MoogLadderTanh`, `MoogLadderTanhPair` |
| Phase-coherent 24 dB/oct 3-band Linkwitz-Riley stereo `Double2` crossover (exact 0.000 dB flat sum + DC `Prime()`) and zero-latency 12 dB/oct 3-band dynamic shelf EQ | `Filters/Crossover.h` | `Lr4ThreeBandSplitter` (`Prepare`, `PrepareCharacter`, `SetCrossoverFrequencies`, `UpdateCrossovers`, `Prime`, `Process`, `Settle`, `Reset`), `DynamicThreeBandEq` (`Prepare`, `SetCrossoverFrequencies`, `Prime`, `Process`, `Settle`, `Reset`) |
| Many equal echoes for few delays, or a mono-to-stereo spread, with the outputs' power summing exactly to the input's at every frequency (no colouration of the total, no ringing) | `Filters/ComplementaryLattice.h` | `ComplementaryLattice<MaxStages>` (`RequiredSamples`, `GeometricDelays`, `Prepare`, `SetGeometric`, `Process`, `ProcessMono`, `Reset`, `Clear`, `IsSilent`, `Span`) |
| Fixed-storage fractional delay line (`float`, `double`, `Double2`), O(1)-reset `LazyRing`, `TransportDelay` (stereo Hermite / 16- / 32-tap Kaiser-sinc modulated delay), polynomial & Kaiser-sinc interpolation + smoothstep tap crossfader | `Filters/DelayLine.h` | `DelayLine<T, Capacity>`, `LazyRing<T, Capacity>`, `TransportDelay`, `DelayInterpolation`, `InterpolateLinear`, `InterpolateHermite3`, `InterpolateBSpline3`, `InterpolateLagrange3`, `InterpolateLagrange5`, `InterpolateLagrange7`, `Lagrange3Weights`, `Lagrange7Weights`, `Lagrange7TapPair`, `KaiserSincTable<Taps, Phases>`, `CrossfadeTap` (`Read` over `DelayLine` or `LazyRing`) |
| General windowed-sinc linear-phase FIR designer (LP/HP/BP/BS/Differentiator/Hilbert, 6 self-contained windows, Kaiser 1974 estimators) + halved-multiply mirrored-ring symmetric/antisymmetric FIR processors | `Filters/FirDesign.h` | `FirWindow`, `FirSymmetry`, `EvaluateFirWindow`, `EstimateKaiserBeta`, `EstimateKaiserTaps`, `EvaluateFirResponse`, `DesignLowPass`, `DesignHighPass`, `DesignBandPass`, `DesignBandStop`, `DesignDifferentiator`, `DesignHilbert`, `SymmetricFir<Sample, MaxTaps>`, `SymmetricFirPair<MaxTaps>` |
| Difference over a reference period at varying sample rates | `Filters/FixedDerivative.h` | `FixedDerivative<MaxDelaySamples>` takes the sample rate divided by the reference rate. Use `ProcessAcrossRelease` for a level change or `ProcessAcrossStep` to preserve the preceding slope. |
| Sliding friction and transverse contact waves | `Filters/FretFriction.h` | `FretFriction`, `FretFriction::Rates` |
| Normalized Hann-windowed sinc fractional-delay FIR tap designer (unit DC gain, exact integer delta) | `Filters/HannSincDesign.h` | `NormalizedSinc`, `DesignHannSincTaps<TapCount>` |
| DC-normalized Hann-windowed sinc fractional-delay FIR kernel designer | `Filters/HannSincDesign.h` | `NormalizedSinc`, `DesignHannSincTaps<TapCount>` |
| Wideband 90-degree quadrature analytic signal `(inPhase, quadrature)` and ripple-free instantaneous envelope (`Double2` polyphase allpass) | `Filters/Hilbert.h` | `AnalyticSample`, `HilbertTransformer` (`Process`, `Envelope`, `Clear`) |
| Classical high-order IIR prototypes (Butterworth, Chebyshev I/II, Elliptic, Bessel, Legendre) across LP/HP/BP/BS/Shelves with distributed-gain SOS cascades | `Filters/IirDesign.h` | `IirFamily`, `IirResponse`, `BesselNorm`, `IirSpec`, `BiquadCoefficients`, `IirSosLayout`, `IirCascade`, `SosBank`, `IirStereoCascade`, `DesignIir`, `DesignButterworth`, `DesignChebyshevI`, `DesignChebyshevII`, `DesignElliptic`, `DesignBessel`, `DesignLegendre` |
| FP64/FP32 TPT one-pole, FOH ramp-invariant low-pass, DF-II shelves/emphasis/reciprocal (scalar & `Double2`), Nyquist-matched poles, Vicanek difference-form LP, DC blocker, and rate scaling | `Filters/OnePole.h` | `OnePoleT<T>`, `OnePole`, `OnePolePair`, `OnePoleFoh`, `OnePoleSection`, `OnePoleSectionPair`, `MatchedPole`, `MatchedPolePair`, `MatchedPoleZero`, `VicanekOnePole`, `VicanekOnePolePair`, `DcBlocker`, `BilinearPoleRemap`, `RestoreOnePoleState`, `DesignZeroFreeMatchedPole`, `PoleAtRate`, `SmootherAtRate`, `CascadeVariance` |
| Zero-allocation sliding median filter (impulse/click rejection, `NaN`-immune, odd/even windows) | `Filters/MovingMedian.h` | `MovingMedian<T, MaxWindow>` |
| Solve Bernoulli flow with a linear load | `Filters/OrificeFlow.h` | `OrificeFlow` |
| Continuous-time 4-pole nonlinear OTA ladder ODE (`sizeof == 504`, adaptive RK4/Merson, `ControlTrajectory` `uniform*`, `Double2` pair & `Float4` quad SIMD w/ sweep fast paths, history/noise getters & seeders, zero-noise early-out + `Double2` `PrepareStageNoise`, `double`/proportional loop headroom, Early effect, stage mismatch) | `Filters/OtaLadder.h` | `OtaCascade`, `OtaLadderSolverMode`, `OtaLadderTanhMode`, `OtaLadderSettledOptions`, `SeedHistory`, `SeedParameterHistory`, `SeedStageNoiseHistory`, `PrepareStageNoise`, `TryProcessSettledPair`, `ProcessSettledPair`, `TryProcessSettledQuad`, `ProcessSettledQuad` |
| Nonlinear trapezoidal 2-integrator OTA SVF (`tanh` Newton + bracketed fallback, prewarp decramping, `Double2` `ProcessPair` & `TanhEstrin` `ProcessQuad`) | `Filters/OtaSvf.h` | `OtaSvfNetwork`, `OtaSvfOutputs`, `OtaSvf` (`Process`, `ProcessPair`, `ProcessQuad`) |
| Finger lifts with persistent waveguide arrivals | `Filters/ReleaseTouch.h` | `ReleaseEnvelope`, `ReleaseTouch`, `ReleaseTravel` |
| Condition a ringing string and add a new release at its current period | `Filters/Repluck.h` | `RepluckCycle`, `RepluckGain` |
| Difference-form 2nd-order dispersion allpass with exact `H(1) = 1` across retuning (`MulAdd` `Double2` FMA parity) | `Filters/SecondOrderAllpass.h` | `SecondOrderAllpass<T>`, `ProcessPair`, `SecondOrderAllpassCoefficients`, `SecondOrderAllpassBasis`, `SecondOrderAllpassPhase` |
| Sparse stereo EQ with fitted peak and shelf sections | `Filters/StereoContour.h` | `StereoContour`, `DesignContour`, `kFlatContour` |
| Tune one round trip with a variable Thiran delay | `Filters/WaveguideLine.h` | `WaveguideLineTuning` keeps filter lag and bridge reflection fixed during bisection. Use `WaveguideLineTap` with the same crossover in the reader. |
| Retune two-rail strings without holes or stale bend targets | `Filters/WaveguideSplit.h` | `WaveguideSplit<Capacity, LeftOffset>` |
| Ring storage and pending wave transfers for repeated plucks | `Filters/WaveguideStorage.h` | `ActiveDelayHistory`, `WaveguideTravel`, `WaveguideArrivals` |
| Track string energy through bends and glides | `Filters/WaveguideLine.h` | `WaveguideHistory<Capacity>` maintains a one-period sum with `EnergySum`, `ResizeEnergyWindow` and `PushEnergy`. |
| Add a pluck and clear only reachable wave history | `Filters/WaveguideLine.h` | `WaveguideHistory<Capacity>` uses the logical power-of-two capacity, excluding padding. `AddFirstTrip` takes the original double wave and an energy function. Each `Consume` clears one arrival. On reset `Clear` discards pending slots at the old cursor before rewinding. |
| Three measured decay times plus winding loss and stiff-string partial spacing | `Filters/WaveguideDesign.h` | `DesignWaveguideLoss`, `FitWaveguideDispersion` |
| Matched fret termination and tuning, including state transfer on refits | `Filters/WaveguideFret.h` | `WaveguideFret<Sections, Bypass>`, `WrapBypass` |
| Two-plane waveguide mute with fractional contact and tuning correction | `Filters/WaveguideDamper.h` | `WaveguideDamper` |
| Period-energy measurement and feedback at a rigid saddle | `Filters/WaveguideBridge.h` | `WaveguideBridge<ControlPeriod>` |
| Hand contact, hammer-ons and pull-offs on a folded delay line | `Filters/WaveguideContact.h` | `WaveguideContact`, `AddContactSlopeEnergy`, `LegatoPulse`, `RetainRepluckArrivals` |
| Four-lane point force injection and magnetic pickup apertures on two circular rails per plane | `Filters/WaveguideTap.h` | `WaveguideTap<4>`, `WaveguideTap<8>` |
| Evaluate a stiff-string trial with first-order allpasses and conjugate pole pairs | `Filters/StringDispersion.h` | `StringDispersionErrors` reports cents for partials 2 through N. Pass the minimum line delay in samples. `FirstOrderAllpassLag` and `FirstOrderAllpassGroupDelay` also work independently. |
| Evaluate string loss and dispersion on a tuning grid | `Filters/StringFilterResponse.h` | `StringFilterResponse`, `StringAllpassPhase` |
| Varieschi & Gower compensated nut + saddle setback least-squares solver, string action geometry, rest tension & axial stiffness | `Filters/StringIntonation.h` | `kSteelYoungsModulusPa`, `RestTension`, `AxialStiffness`, `ActionSpec`, `PreparedActionGeometry`, `PrepareActionGeometry`, `ActionMetres`, `ActionStretchMetres`, `IntonationSolution`, `SpeakingLengthMetres`, `IntonationErrorCents`, `SolveCompensatedIntonation` |
| Keep pitch through loss, read and dispersion changes | `Filters/StringLoopTuning.h` | `StringDamping`, `StringLoopLoss`, `StringAllpasses`, `StringLoopTuning` |
| Fit a Thiran delay and one pole pair at three phase anchors | `Filters/StringDispersion.h` | `StringDispersionCollocation(omega0, maxDelay, omega, fixedLag).Refine(fit)` updates the delay, decay ratio and pole ratio. Frequencies are radians per sample. Keep the unwrapped upper anchor at low rates. |
| Jointly tune a Thiran delay and selected allpass pairs | `Filters/StringDispersion.h` | `RefineThiranDispersion<Order, Capacity>` fits the delay and `(Order - 1) / 2` pole pairs. Supply a partial evaluator for `DispersionFitPass` and choose the existing calibration’s `DispersionPull` rounding. |
| Choose dispersion order for a stiff string | `Filters/StringDispersion.h` | `DesignStringDispersion` searches first-order stages, then adds pole pairs for longer strings and retries at maximum order when needed. `StringDispersionOptions` holds product-specific bounds and initial frequencies. |
| Fit a stiff-string cascade at setup | `Filters/StringDispersion.h` | `SearchFirstOrderDispersion` returns the fewest stages within tolerance, the best feasible alternative or infinite error. Pass `FitStringDispersion` the starting coefficient, radius/angle pairs and a `DispersionBoundary` policy. A false return means the seed was invalid. Check the final cents before accepting a design. |
| Waveguide string HF bending & constant-angle/viscous loss sections with exact `H(1) = 1` (`MulAdd`/`MulSub` `Double2` FMA parity) | `Filters/StringLoss.h` | `LossSectionDesign`, `DesignBendingLoss`, `DesignConstantLoss` (optional `viscous`), `UnitDcState` (moving coefficients, `Take` and `TakePair` return the loss), `UnitDcSection<T>`, `ProcessPair` |
| Split a fixed delay into a whole offset and a fractional allpass | `Filters/Thiran.h` | `ThiranDelayTap` for external history. `ThiranFractionalPair` shares two samples between two taps. Apply each whole offset in the external queue. |
| Difference-form 1st/2nd-order Thiran maximally-flat fractional-delay allpass (`H(1) = 1`) | `Filters/Thiran.h` | `Thiran1<T>`, `Thiran2<T>`, `Thiran1Coefficient`, `Thiran2Coefficients`, `Thiran1DelayAnchor`, `Thiran2DelayAnchor`, `Thiran2PhaseLag` |
| Zero-delay topology-preserving SVF with core bands (`FromPrewarped` / Nyquist-clamped `FromFrequency`) and multi-mode trapezoidal EQ sections (`float`, `double`, `Double2`, folded `TptSvfFoldedQuad`) safe for audio-rate sweeps | `Filters/TptStateVariable.h` | `TptSvfBands`, `DefaultTptProducts`, `TptSvfOutput`, `TptSvfStep`, `TptBandpassStep`, `TptSvfCoefficients<T>` (`FromPrewarped`, `FromFrequency`), `TptSvfMode`, `TptSvfSection<T>`, `TptSvf<T>`, `TptSvfFoldedSection<T>`, `TptSvfFoldedQuad` |
| Zero-phase forward-backward offline IIR filtering (Gustafsson 1996 odd-reflected boundary padding + steady-state DC initial conditions, exact zero phase & `|H(w)|^2`, in-place safe, zero heap allocs) | `Filters/ZeroPhaseIir.h` | `FiltFiltPadMode`, `FiltFiltOptions`, `ComputeBiquadSteadyStateZi`, `FiltFilt` |
| CQLF-certified audio-rate FM state-variable & bounded 4-pole ladder filters (McClellan DAFx26) | `Filters/LyapunovFilterGuard.h` | `VerifyTptSvfCqlf`, `LyapunovSvf<T>`, `LyapunovLadder4<T>` |

### Control, Effects, Envelopes & Oversampling (`control`, `effects`, `envelopes`, `oversampling`)

| When to choose | Header | Key symbols |
|---|---|---|
| Accents, round robins, orders or slow modulation that must never loop yet stay organised and repeatable, with no random generator and no state | `Control/AperiodicPattern.h` | `AperiodicStep`, `AperiodicPattern`, `AperiodicLfo<Outputs>` (`SetBase`, `SetGlide`, `SetWeight`, `SetInvert`, `Raw`, `Evaluate`) |
| Exact, invertible piecewise-linear dyadic phase/timeline warps on $[0, 1]$ with exact power-of-two octave slopes (Thompson's group $F$; [openai/math family 248](https://github.com/openai/math/blob/main/CONTENTS.md#family-248)) | `Control/DyadicWarp.h` | `DyadicWarp<MaxKnots>` (`Identity`, `GeneratorX0`, `GeneratorX1`, `Compose`, `Invert`, `Power`, `FromWord`, `Evaluate`, `Inverse`, `SlopeAt`) |
| Zero-allocation fractional-tick tempo-synced arpeggiator (Up/Down/UpDown/Random/Played, 1–4 octaves, hold/sustain/gate, `TicksUntilEvent`) | `Control/Arpeggiator.h` | `ArpMode`, `ArpParams`, `ArpEvent`, `Arpeggiator` |
| Normalized `0..1` <-> physical unit mapping (`Linear`, `Log`, `Stepped`, `Sigmoid`) | `Control/ControlCurve.h` | `ControlCurve`, `ControlRange`, `Sigmoid`, `InverseSigmoid`, `FromNormalized`, `ToNormalized` |
| Symmetrical & shaped crossfade laws, skew/tension warp, constant-power/gain normalization, and Fritsch-Carlson PCHIP curve morphing | `Control/CrossfadeCurves.h` | `CrossfadeGains`, `CrossfadeMixMode`, `CrossfadeCurveType`, `ApplySkewWarp`, `ApplyTension`, `InterpolateMorphCurve`, `NormalizeCrossfadeGains`, `EvaluateShapedCrossfade`, `EvaluateCrossfade` |
| Smooth stochastic drift, Ornstein-Uhlenbeck / leaky-integral modulators, unit-RMS 2-pole drift, physiological tremor, `Double2` wander, and $C^2$ cubic B-spline modulators | `Control/Drift.h` | `OuProcess`, `LeakyIntegral`, `UnitDrift2`, `PhysiologicalTremor`, `Wander`, `WanderPair`, `CubicSplineDriftT<Streams>`, `CubicSplineDrift` |
| Click-free dual-slot `Linked`/`DualLR`/`Mid`/`Side`/`DualMS` stereo router with latency-matched warmup crossfade, O(1) lazy dry ring, and bit-exact dry-delta M/S nulling | `Control/StereoRouter.h` | `StereoRoutingMode`, `StereoRouter<Processor, MaxLatency, BlockSize>` |
| `constexpr` historical keyboard temperaments (9 tunings re A=0) and 7 traditional mallet scales with deterministic 3-draw `KeyScatter` | `Control/Temperament.h` | `HistoricalTemperament`, `kHistoricalTemperaments`, `TemperamentCentsForMidiNote`, `MalletScale`, `KeyScatter`, `MalletOffsetCents`, `MalletFrequencyRatio` |
| Exact RC capacitor ADSR (continuous retrigger, configurable headroom, finite silence floor, optional current-limited `tanh` attack) & analytical RC sample-and-hold trajectories | `Envelopes/AnalogAdsr.h` | `AnalogAdsr`, `AnalogAdsrCoefficients`, `LogSinh`, `AsinhExp`, `RcHoldTrajectory`, `RcHoldConfig`, `RcSampleHold` |
| Generic N-stage two-phase clocked BBD shift register with `PolyBlep4` reconstruction, clock-tracking CTI pole, MOSFET transfer curve, & Thornber (1974) bucket noise | `Effects/BbdLine.h` | `BbdLine<Stages>`, `BbdBucketNoise`, `BbdAsymmetricTransfer`, `BbdLinearTransfer` |
| Click-free stereo modulated delay (chorus/flanger), ping-pong dual-tap delay with slew-limited glide, & 16-bit companded delay RAM codec | `Effects/ModDelay.h` | `StereoModDelay`, `PingPongDelay`, `CompandedDelayRing`, `PackDelay16`, `UnpackDelay16` |
| Limit the gain change per sample, including immediate reversals | `Control/Smoother.h` | `Slew(value, target, step)` advances a scalar. `ApplySlewedGain(channels, frames, gain, target, step)` updates gain before multiplying the planar channels. |
| Parameter ramps, settling glides, 3-pole S-curves, O(1) drift-free ring box/Gaussian stack smoothers, quintic eases, and pending crossfaders | `Control/Smoother.h` | `LinearRamp`, `LinearRampT<Sample>`, `OnePoleSmoother`, `SettlingGlide`, `BatchGlide`, `TriangularSmoother<MaxHalfLength>`, `BoxSum<Sample, MaxLength>`, `BoxStackFilter<Sample, MaxLength, MaxLayers>`, `QuinticStep`, `QuinticDerivative`, `QuinticGlide`, `PendingCrossfader<T>` |
| 20 kHz bandwidth from 44.1 kHz with 31 host samples of delay at 2× and 4× | `Oversampling/LinearPhaseHalfband.h` | `Kaiser31::Decimator<4, math::Double2> filter` and `Kaiser31::Prepare(filter, factor)`. At 1× the caller handles alignment. |
| Linear-phase FIR halfband 2x..8x & integer-factor up/down-samplers (`0/31/37/39` latency, `Double2` `ProcessDualIn`, multi-channel `KaiserHalfband2xN` / `KaiserHalfbandUpsampler2xN` w/ `UpsampleInterpolatedFirst`, `KaiserHalfbandDecimatorChain`, `IntegerFactorDecimator` w/ `PrepareSymmetric`) | `Oversampling/LinearPhaseHalfband.h` | `LinearPhaseOversampler8x<T>`, `LinearPhaseDownsampler8x<T>`, `KaiserHalfband2x`, `KaiserHalfband2xN`, `KaiserHalfbandUpsampler2xN`, `KaiserHalfbandDecimatorChain`, `IntegerFactorDecimator`, `kKaiser67Beta10Taps`, `kKaiser127Taps`, `StereoFirOversampler` |
| Low-latency IIR polyphase halfband 2x..16x stages (`KeepStages`, `FlushTiny`, `PolyphaseHalfband2x::ClearLane`, 12-pole elliptic, `Double2` 19th-order HIIR) | `Oversampling/PolyphaseHalfband.h` | compact float `Fast2Decimator2x` and `Hiir19Decimator2x`, `Fast2Halfband2x`, `PolyphaseDecimator`, `Elliptic12Halfband2x`, `AdaptivePolyphaseOversampler`, `Hiir19Halfband2x` |
| Fixed-rate <-> host-rate conversion with exact 128-bit IEEE-754 grid tracking and windowed-sinc FIRs | `Oversampling/RateBridge.h` | `GridPosition`, `ComputeGridPosition`, `ExactLatencySamples`, `RateBridge<Outputs, EngineRate, Taps, MinHostRate>`, `WindowedSincResampler<Taps, Phases>` |
| Zero-ripple Pascal binomial FIR 2x decimator & 2^Stages cascade (`float`/`double`/`Double2`/`Float4`) | `Oversampling/BinomialDecimator.h` | `BinomialDecimator2x<Sample, Taps>` (`Taps` in `2..5`, `GroupDelayInputSamples`), `BinomialDecimatorChain<Sample, Stages, Taps>` |
| Streaming push/pull arbitrary-ratio & live varispeed polyphase Kaiser-sinc resampler (`Draft`/`Normal`/`High`/`Mastering`, `float`/`double`/`Double2`, automatic anti-alias cutoff & capped-`MaxTaps` beta scaling, O(1) `Reset()`) | `Oversampling/PolyphaseResampler.h` | `ResamplerQuality`, `ResamplerQualitySpec`, `QualitySpec`, `ResampleCounts`, `PolyphaseResampler<Sample, MaxTaps, Phases>` (`Prepare`, `PrepareVarispeed`, `SetRatio`, `Process`, `IsKernelTruncated`, `DesiredTaps`, `EffectiveBeta`, `GroupDelayInputSamples`, `GroupDelayOutputSamples`, `Reset`, `Clear`) |
| Mirrored-ring polyphase Kaiser-sinc local 1x/2x/4x rate island with synchronized delayed-midpoint control context ring | `Oversampling/RateIsland.h` | `RateIslandKernel`, `RateIsland<double|Double2>`, `ContextRing`, `ContextualRateIsland` |

> [!TIP]
> For modulated parametric EQs, call `DesignPeakFromAmplitude` or `DesignShelfFromAmplitude` with `amplitudeSqrt` ($10^{\text{dB}/40}$) and apply coefficients via `SetCoefficients` / `SetBoth` so poles are preserved at 0 dB and delay state stays intact.

### Dynamics (`namespace protocodus::dsp::dynamics`)

| When to choose | Header | Key symbols |
|---|---|---|
| Full output protection stage: optional VU-ballistic soft compressor + 2 ms lookahead ceiling limiter (or 4x Kaiser FIR true-ISP limiter), exact `<= ceiling`, multi-bus link masks | `Dynamics/OutputStage.h` | **Defined in `protocodus::dsp::dynamics`, re-exported via `using` in `protocodus`**: `OutputStage<Channels>`, `CompressorSettings`, `kVuGuard`, `LimiterSettings`, `kTruePeakLimiter`, `SetLinkMasks`, `SetGroupCeiling`, `ResetGroup`, `ResetChannel` |
| Feed-forward stereo `Double2` glue/bus compressor with Giannoulis-Massberg-Reiss soft knee, linked/independent detector, programme-dependent release, and 16-sample gain ramp | `Dynamics/Compressor.h` | `FeedForwardCompressor` |
| Dual-capacitor stereo-linked musical rectifier limiter with $C^1$ quadratic knee, automatic `-3 dBFS` makeup, 2 ms engagement crossfade, and exact unity bypass | `Dynamics/AnalogLimiter.h` | `AnalogLimiter` |
| Clean-room ITU-R BS.1770-4 / EBU R128 loudness meter (momentary, short-term, `-70 LKFS`/`-10 LU` gated integrated LUFS, arbitrary sample rates, O(1) `Reset()`) & IEC 61672-1 A/B/C-weighting | `Dynamics/Loudness.h` | `LoudnessMeter`, `KWeightingCoefficients`, `KWeightingFilter`, `KWeightingStereoFilter`, `AWeightingDb`, `BWeightingDb`, `CWeightingDb` |
| ANSI C16.5 / IEC 60268-17 VU meter (full-wave rectifier + 2.15 Hz Q=0.615 second-order ballistics, 99% rise in 0.300 s, 1.24% overshoot) | `Dynamics/VuMeter.h` | `VuMeterT<T>`, `VuMeter`, `VuMeterPair`, `kDefaultZeroVuDbfs` |
| Zero-latency stereo-linked sample-peak gain reducer when the caller owns trim, bypass, and output rounding | `Dynamics/StereoPeakGuard.h` | `PeakRecovery` (`Decay`, `Increment`), `StereoPeakGuard<PeakRecovery>` |
| Fixed-capacity O(1) sliding-window minimum/maximum/custom-comparator tracker (fixed or variable-width via `PushAt`/`ExpireBefore`/`CurrentIndex`) | `Dynamics/SlidingMinimum.h` | `SlidingExtrema<Sample, Capacity, Compare>`, `SlidingMinimum<Sample, Capacity>`, `SlidingMaximum<Sample, Capacity>` |

### Circuits (`namespace protocodus::dsp::circuits`)

| When to choose | Header | Key symbols |
|---|---|---|
| Exact bilinear (trapezoidal) state-space solver for any RLC + transformer + pot network with charge preservation and O(1) DC steady state | `Circuits/LinearCircuit.h` | `Taper` (`Linear`, `Audio`, `ReverseAudio`), `TaperFraction`, `PairedRows<Rows, Columns>`, `LinearCircuit<MaxNodes, MaxReactive, MaxInputs, MaxOutputs>` |
| Impedance-scaled (`Z0 = sqrt(L/C)`) passive 1–3 coil guitar/bass pickup + pot + cable state-space network with disconnected-coil tank tracking & cover eddy filter | `Circuits/PickupNetwork.h` | `CoilSpec`, `PickupNetworkLoad`, `CoverEddyFilter`, `FeedFromX`, `SwitchBusPickupNetwork`, `DualVolumePickupNetwork` |
| Exact 2x2 matrix-exponential PVDF piezo film + dominant-pole op-amp charge amplifier with rail/slew KCL overload recovery | `Circuits/PiezoChargeAmp.h` | `ReferencePVDFPatch`, `ReferenceChargeAmp` |
| Fixed-point truncation, branchless 0.5-LSB zero-deadzone stochastic rounding, +6 dB/step PGA gain-ranging quantizers, and deterministic zero-mean R-2R MSB DNL ladder | `Circuits/DacQuantizer.h` | `StoreTruncated`, `StoreStochasticZeroDeadzone`, `QuantizeUniform`, `QuantizeGainRanging`, `GuardQuantBits`, `QuantizeCoeff8`, `R2rLadderTable`, `ConvertDacClean18`, `ConvertDacColored18`, `ConvertDacCleanQ23To18`, `ConvertDacColoredQ23To18` |
| ITU-T G.711 μ-law & A-law PCM codecs and continuous `float`/`double` companders | `Circuits/Compander.h` | `MuLawEncode`, `MuLawDecode`, `ALawEncode`, `ALawDecode`, `MuLawCompress`, `MuLawExpand`, `ALawCompress`, `ALawExpand` |
| Ramp-invariant continuous-to-discrete solver (`expm` Padé-13) for stiff pickup/switch/cable networks with zero Nyquist ringing | `Circuits/StateSpaceCircuit.h` | `MatrixExpPade13<MaxN>`, `StateSpaceCircuit<MaxStates, MaxInputs, MaxOutputs>` |
| Jiles-Atherton magnetic core hysteresis (`Rk2`/`Rk4`/`Nr4`/`Nr8` solvers, 2-lane `HysteresisPair` & 4-lane `Float4` `HysteresisQuad`) and 2x sub-stepped coupling transformer magnetising branch | `Circuits/Transformer.h` | `HysteresisSolver`, `HysteresisCoreSpec`, `IronSpec`, `Langevin`, `HysteresisPair`, `HysteresisQuad`, `IronPair` |
| Open-circuit piezo transducer + cable + bootstrapped OPA2134 DI preamp with 7-sample BLAMP rail clipping (`GatedPiezoPreamp` quiet gate) | `Circuits/PiezoPreamp.h` | `PiezoPreamp`, `GatedPiezoPreamp` (`latencySamples = 7`) |
| Prepare a piezo saddle bank from mass, resonance, loss and bridge conductance | `Circuits/PiezoSaddle.h` | `PiezoSaddle::DesignDirect`, `DesignDelayed`, `Filter::Interpolate` |
| Non-iterative 2-stage L-stable Rosenbrock-Wanner stiff circuit ODE solver (`StepAdaptive`) & augmented Padé-13 exponential integrator | `Circuits/RosenbrockSolver.h` | `Rosenbrock23<MaxDim>`, `ExponentialRosenbrockStep<MaxDim>` |
| Internal 129-position 12-sample integrated-sinc BLAMP correction table (`circuits::detail`) | `Circuits/PiezoBlampTable.h` | Internal table consumed by `PiezoPreamp` |

### Semiconductors & Tubes (`protocodus::dsp::semiconductors`, `protocodus::dsp::tubes`)

| When to choose | Header | Key symbols |
|---|---|---|
| Tabulated Shockley diode + series resistance with exact C1 slope and linear continuation for Newton solvers (`Double2` `EvaluatePair`) | `Semiconductors/Diode.h` | `DiodeParameters`, `DiodeCurrent`, `DiodeCurrentPair`, `DiodeModel` (`HermiteTable<4096>`, `EvaluatePair`), `kR3000`, `k1N4148` |
| Dempwolf & Zölzer triode plate/grid currents and derivatives for circuit solvers (`Double2` `EvaluatePair`/`EvaluateGridPair`) | `Tubes/Triode.h` | `TriodeParameters`, `TriodeGridCurrent`, `TriodeGridCurrentPair`, `TriodeCurrents`, `TriodeCurrentsPair`, `TriodeModel`, `k12AX7`, `k12AX7EHX`, `k6SL7`, `k12AU7` |
| Koren pentode / beam-tetrode plate/screen/grid currents (`InParallel` scaling, `Double2` `EvaluatePair`) | `Tubes/Pentode.h` | `PentodeParameters`, `PentodeCurrents`, `PentodeCurrentsPair`, `PentodeModel`, `k6L6GC`, `kEL34`, `k6550`, `InParallel` |

### Amps (`namespace protocodus::dsp::amps`)

| When to choose | Header | Key symbols |
|---|---|---|
| Armijo-damped Newton solver with fixed bounds for full 3–5 current stages, embedding triodes, pentodes, and diodes inside `LinearCircuit` | `Amps/TubeCircuit.h` | `TubeCircuit<MaxNodes, MaxReactive, MaxInputs, MaxOutputs, MaxCurrents=2>` (`AddTriode`, `AddPentode`, `AddDiode`, `Settle`, `SaveIdle`, `RestoreIdle`, `MarkRuntimeOutputs`) |
| Complete Fender Hot Rod Deluxe preamp (4x 12AX7, Normal/Drive/MoreDrive, tone stack, zeners) | `Amps/HotRodPreamp.h` | `AudioTaper`, `HotRodPreamp` (`Channel::{Normal, Drive, MoreDrive}`) |
| British 50 W master-volume tube guitar preamp (2x `TubeCircuit`, cathode follower, FMV TMB) | `Amps/BritishPreamp.h` | `BritishPreamp` (`Channel::{Normal, Drive, MoreDrive}`) |
| California 100 W high-gain tube guitar preamp (2x `TubeCircuit`, 39k cold clipper, CF, FMV TMB) | `Amps/CaliforniaPreamp.h` | `CaliforniaPreamp` (`Channel::{Normal, Drive, MoreDrive}`) |
| Class-AB push-pull power stage with sagging rectifier supply, phase inverter, OT, and loudspeaker coupling | `Amps/PowerAmp.h` | `PushPullDesign`, `PushPullAmp`, `HotRodDeluxe()`, `British50()`, `California100()`, `BassTubeStudioDesign()`, `BassRockStackDesign()` |
| Complete electric bass amplifier heads with Clean/Overdrive/Distortion, passive James EQ, Contour, `ProcessBlock` (`ProcessCascade`), and PolyADAA SolidPunch | `Amps/BassAmp.h` | `BassModel` (`TubeStudio` 6SL7 + 2x 6L6GC, `RockStack` 12AX7/12AU7 + 6x 6550, `SolidPunch`), `BassChannel`, `BassAmplifier` |

### Pickups, Speakers, Microphones & Rigs (`pickups`, `speakers`, `microphones`, `rigs`)

| When to choose | Header | Key symbols |
|---|---|---|
| Loudspeaker electromechanical voice-coil + open/closed/vented enclosure impedance load | `Speakers/Loudspeaker.h` | `DriverParameters`, `Cabinet`, `LoadElements`, `LoudspeakerParts`, `Load`, `AddLoudspeaker`, `SetLoudspeaker`, `kCelestionAType`, `kCelestionG12T75`, `kCelestionVintage30`, `kCelestionF12X200`, `kBass15Driver`, `kBass10SealedDriver`, `kBass10StudioDriver` |
| Klippel nonlinear moving-coil loudspeaker (`Le(x)`, `Bl(x)`, midpoint Newton `K(x)`), rate-consistent cone Doppler allpass cascade, and Beranek horn throat shock | `Speakers/NonlinearSpeaker.h` | `KlippelDriverConfig`, `KlippelDriverPair`, `ConeDopplerCascade`, `HornThroatShock` (`Prepare`, `SetFlareCutoff`), `NonlinearSpeakerPair` |
| Off-axis cone diffraction, breakup radiation, O(1) `Clear()`, and distance attenuation (`ConePath`) | `Speakers/Radiation.h` | `ConeParameters`, `Cone`, `ConePath`, `ConePower`, `PistonLevel`, `kATypeCone`, `kG12T75Cone`, `kVintage30Cone`, `kBass115Cone`, `kBass810Cone`, `kBass410Cone` |
| Magnetic pickup voltage from two planes of string motion | `Pickups/MagneticPickup.h` | `MagneticPickup`, with motion state supplied per sensing point |
| Regenerate the common 641-point aperture table | `Pickups/GaussianApertureData.h` | `detail::kGaussianCorner`, `Tools/generate_gaussian_aperture.py` |
| Write a finite-width pluck into a cleared string history | `Pickups/GaussianAperture.h` | `GaussianPluck`, `GaussianUnitCorner` |
| Stiff-string compliance under a Gaussian pick | `Pickups/PickBendingProfile.h` | `PickBendingProfile(sigma, width).Corner(phase)` gives one periodic corner. Use round-trip units and combine mirrored corners in the instrument. |
| Pick slip, calibrated release velocity and slope energies | `Pickups/PickRelease.h` | `PickRelease` |
| Analytical continuous-time 1-pole slip pluck release & closed-form O(N) sigma=0 stiff-string point-pluck bending compliance | `Pickups/ContinuousPluckRelease.h` | `ReleasedTriangle`, `ReleasedStart`, `ReleasedPluck<Capacity>`, `ApplyPointPluckBending<Capacity>`, `ReleaseUnloading`, `ComputeReleaseUnloading` |
| Measured studio microphone capsule (polar pattern, proximity lift, off-axis tilt, bounded 2nd harmonic, >10 Pa high-SPL transformer saturation) | `Microphones/Microphone.h` | `MicrophoneParameters`, `Microphone`, `kDpa4006A`, `kSchoepsMk4`, `kSchoepsMk2S`, `kNeumannM150`, `kTelefunkenElaM251E`, `kShureSm57`, `kRoyerR121`, `kNeumannU87Ai`, `kLargeBassDynamic`, `kHighSplFetCondenser` |
| Relative cardioid/first-order proximity filter for moving microphones (Zadvitskiy DAGA 2024, exact unity at reference distance) | `Microphones/ProximityMotion.h` | `ProximityMotion` (`CardioidPole`, `Pole`, `Configure`, `ConfigureFromPoles`) |
| Integrated amp + cabinet (open/closed/ported) + dual-mic + living-room processor | `Rigs/AmpRig.h` | `Amp` (`HotRod`, `BritishCrunch`, `CaliforniaLead`, `Bass*`), `Cabinet`, `AmpControls`, `kMicrophoneTypes` (`10`), `kMicrophoneList`, `MicPlacement`, `AmpRig`. `AmpRig::ProcessWithRoomSend` returns the summed capsule pressure after on/off fades and before mixing. `AmpRig::MicOutputGains` includes signed volume, pan and fade. Legacy `MicRoutingGains` excludes volume magnitude. |
| Turnkey stereo host-rate amp/cab stage with auto 2x Kaiser oversampling (`DelaySamples()`), 16-sample circuit slew, delay-aligned bypass, amp and cabinet dry/wet mix (`ampBlend`, `cabBlend`) with dry polarity switches, and optional pre-fader DI/amp/cabinet taps | `Rigs/AmpStage.h` | `StereoTap`, `AmpTaps`, `AmpStageConfig`, `AmpStageSettings`, `AmpStage` (`DelaySamples`) |
| Separate pre-fader recording buffers for stage, string microphone, and open-circuit pickup coil voltages with independent anti-alias decimation | `Rigs/InstrumentTaps.h` | `InstrumentTaps`, `PickupRecorder` |

### Reverbs & Tape (`protocodus::dsp::reverbs`, `protocodus::dsp::tape`)

| When to choose | Header | Key symbols |
|---|---|---|
| Physically calibrated living room reflections + 8-line Hadamard diffuse field (pairs with `AmpRig`) | `Reverbs/StudioRoom.h` | `Point`, `Room`, `DiffuseField`, `kLivingRoom`, `Image`, `Turn`, `Reflection` |
| Small room with 6 early taps/side + 4 Dattorro input diffusers + 8-line Householder FDN | `Reverbs/HouseholderRoom.h` | `HouseholderRoom` |
| Convert a mono send and stereo return around the 64 kHz capture grid | `Reverbs/AcousticCaptureRoom.h` | `MultirateCaptureRoom::Prepare(hostRate, directional, corrected)` supports 8–768 kHz. Enable corrected conversion for delay-compensated Blackman FIRs. Call `coherentSide` after reconstruction if needed. |
| Small acoustic capture room with 10 image paths to spaced cardioids + 8-line FDN | `Reverbs/AcousticCaptureRoom.h` | `AcousticCaptureRoomDesign`, `AcousticCaptureRoomCore`, `AcousticCaptureRoom`, `MultirateCaptureRoom` |
| Native-grid long-decay acoustic room variant calibrated to match capture-room wet return balance | `Reverbs/LongCaptureRoom.h` | `LongCaptureRoom` |
| Parameterized 16-line diffuse room + multi-anchor RT60 absorption (`DesignBoundFixed`, `DesignBoundCoeffs`, dual-bank crossfade, 2/4-pair block ops) + lossless Cayley scatter + LF ear coherence | `Reverbs/Room.h` | `DiffuseRoom`, `DiffuseRoomConfig`, `RoomReflection`, `AbsorptionFilter`, `AbsorptionPair<Anchors, Order>`, `CayleyScatter<Pairs, Coefficient>` (float or double, default double). `DiffuseRoomSized<Capacity>` uses 1 for hosts through 192 kHz and 2 through 384 kHz. `DiffuseRoom` uses 1. |
| Three-spring guitar combo tank with dispersive lines and live controls | `Reverbs/SpringReverb.h` | `SpringReverbConfig`, `SpringReverb`. `SpringReverbSized<Capacity>` uses 1 for hosts through 192 kHz and 2 through 384 kHz. `SpringReverb` uses 1. |
| Cruciform two-volume cathedral/church reverb with coupled 16+16 Hadamard FDN and M/S diffusers | `Reverbs/Church.h` | `ChurchNetwork<MaxStages>`, `Church` (up to 192 kHz), `Church48k` (`<= 48 kHz`) |
| Golden-ratio / Fibonacci concert hall with 13 geometric reflections + 32-line modulated Hadamard FDN | `Reverbs/ConcertHall.h` | `ConcertHallSizing`, `ConcertHallGeometry`, `ConcertHallDesign`, `ConcertHallNetwork<...>`, `ConcertHall` (up to 192 kHz), `ConcertHall48k` (`<= 48 kHz`) |
| Lossless paraunitary FIR filter-feedback matrix for colorless FDNs & diffusers | `Reverbs/ParaunitaryScatter.h` | `ParaunitaryScatter<Channels, MaxStages>`, `ColorlessDelays`, `DefaultAngles` |
| Sparse waveguide scattering mesh on verified nonbipartite 4-regular Ramanujan graphs ($V \in \{8, 12, 16\}$) with `Float4` Grover junctions & O(1) `Reset()` ([openai/math family 178](https://github.com/openai/math/blob/main/CONTENTS.md#family-178)) | `Reverbs/RamanujanMesh.h` | `RamanujanGraph4<8\|12\|16>`, `ScatterGrover4`, `RamanujanMesh<Vertices>` |
| Energy-preserving pitch-shift / harmonic-fold shimmer FDN (DAFx26 Best Paper; heap-allocate) | `Reverbs/ShimmerFdn.h` | `ShimmerFdn<Lines, MaxDelaySamples>`, `ShimmerFdnConfig`, `ShimmerMode` |
| ISO 9613-1 atmospheric absorption & 3-section `TptSvfSection<float>` high-shelf cascade across 44.1–192 kHz and 0–28 m | `Reverbs/AirAbsorption.h` | `AirAbsorptionDbPerMetre`, `AirAbsorptionSections`, `AirAbsorption`, `AirAbsorption::Filter` |
| 4-stage pi-ratio allpass diffuser over caller-supplied memory with custom delay/gain budgets and O(1) dirty-memory-safe `Reset()` | `Reverbs/EarlyReflectionScatter.h` | `EarlyReflectionScatter` (`Delays`, `RequiredSamplesForBudget`, `Prepare`, `PrepareForBudget`, `Configure`, `SetGains`, `Process`, `StageGain`, `StageDelaySeconds`, `MeanGroupDelaySamples`) |
| Analog magnetic tape machine for mastering and for degrading (Thru/Input/Sync/Repro; five machine archetypes, 3.75 to 30 in/s, four formulations; Eco, Studio and Master tiers; TrueStereo, Linked, MidSide; transformers, tilt, glue compressor, mix; wow, flutter, scrape, azimuth, dropouts, tape stop; hiss, hum, VU). Heap-allocate: ~1.47 MB. Latency at 48 kHz Repro: 126 / 124 / 155 samples. Cost at 48 kHz: Eco 371, Studio 929, Master 1546 ns per stereo frame. Specification: `Docs/TAPE_MODEL.md` | `Tape/TapeMachine.h` | `TapeMachine`, `TapeCompressor`, `TapeNoiseAndHum`, `StereoCrosstalk`, `VuMeter`, `DryPath` |
| Tape settings, tables and control curves with no state (include alone to store or show parameters) | `Tape/TapeSpecs.h` | `Parameters`, `SignalPath`, `EngineMode`, `TapeSpeed`, `TapeFormulation`, `EmphasisStandard`, `MachineModel`, `QualityMode`, `StereoMode`, `HysteresisSolver`, `MachineSpec`, `FormulationSpec`, `IronSpec`, `QualityPlan`, `ResolveQualityPlan`, `SanitizeParameters` |
| Tape playback losses and equalisers (Wallace spacing, thickness and gap loss, azimuth aperture, alignment, head bump, emphasis, tilt) | `Tape/TapeLoss.h` | `WallaceLoss`, `LossGeometry`, `LossFir`, `HeadBump`, `EmphasisFilter`, `CalibrationEq`, `TiltPair` |
| Magnetic nonlinearities on their own (Jiles-Atherton pair with four solvers, self-erasure, coupling transformer, the p-norm engine) | `Tape/TapeHysteresis.h` | `Langevin`, `HysteresisPair`, `SelfErasure`, `JilesAthertonCore`, `IronPair`, `BehavioralSaturator` |
| Tape transport on its own (wow, flutter, scrape, weave, fractional delay, dropouts, brake) | `Tape/TapeTransport.h` | `TransportModulator`, `TransportDelay`, `OuProcess`, `AmFlutter`, `Dropouts`, `TapeBrake` |

### Spectral, Waveshapers, Oscillators & Modal (`spectral`, `waveshapers`, `oscillators`, `modal`)

| When to choose | Header | Key symbols |
|---|---|---|
| Bluestein chirp-Z arbitrary-size DFT/IDFT (`1..MaxSize`: primes, 480, 960, 1536, 3072) with zero RT allocs (heap-allocate large instances) | `Spectral/ArbitraryFft.h` | `ArbitraryFft<T, MaxSize>` (`Prepare`, `Forward`, `Inverse`, `ForwardReal`, `InverseReal`) |
| Fast O(N log N) DCT-II/III (ortho & unscaled) and Princen-Bradley TDAC MDCT/IMDCT (Sine & KBD windows, O(1) `Reset()`) | `Spectral/Dct.h` | `DctNorm`, `Dct<T, Size>`, `MdctWindow`, `Mdct<T, BlockSize>` |
| Psychophysical frequency scales (Bark, ERB-rate, HTK/Slaney Mel) & MPEG-7/Peeters spectral descriptors (moments, rolloff, slope, crest, flux, flatness) | `Spectral/Descriptors.h` | `HzToBark`, `BarkToHz`, `HzToErbRate`, `ErbRateToHz`, `HzToMel`, `MelToHz`, `SpectralMoments`, `ComputeSpectralMoments`, `SpectralRolloff`, `SpectralSlope`, `SpectralCrest`, `SpectralFlux`, `SpectralFlatness` |
| Fixed-size/runtime zero-alloc complex & real FFTs, `Double2` `RealPairFft`, WOLA windows, and DIF/DIT unordered convolution | `Spectral/Fft.h` | `ComplexFft<T, Size>`, `RealFft<T, Size>`, `RealPairFft<MaxSize>`, `BuildHannWindow`, `BuildSqrtHannWindow`, `BuildSkewedHannWindow` |
| Generalized Reinsch-conditioned integer & non-integer-bin Goertzel single-frequency complex DTFT, magnitude, and power detector (scalar & `Double2`) | `Spectral/Goertzel.h` | `GoertzelDetector`, `GoertzelDetectorPair` |
| Packed-stereo real-cepstrum minimum-phase causal FIR synthesizer with truncation tapers | `Spectral/MinPhaseCepstrum.h` | `MinPhaseCepstrum<MaxFftSize>` (`SynthesizeStereo`, `SynthesizeMono`) |
| Stockham `{2,3,5}`-smooth mixed-radix complex FFT & modified odd-half-bin real FFT | `Spectral/MixedRadixFft.h` | `IsSmoothFftSize`, `SmoothFftSizeAtLeast`, `SmoothFftSizeAtMost`, `MixedRadixFft<T, MaxSize>`, `ModifiedRealFft<T, MaxSize>` |
| Gardner (1995) zero-added-latency multi-tier (`B`/`4B`/`16B`) non-uniform partitioned overlap-save convolver with O(1) lazy `Reset()` (heap-allocate large instances) | `Spectral/NonUniformConvolver.h` | `NonUniformConvolver<T, BaseBlock, MaxIrLength>` |
| Fixed-capacity uniform partitioned overlap-save convolver | `Spectral/PartitionedConvolver.h` | `PartitionedConvolver<T, MaxBlockSize, MaxPartitions>` |
| 64-bit XOR `PopCount64` sub-sample monophonic pitch detector (Schmitt collector + dual-slope refinement, O(1) `Reset()`) | `Spectral/PitchDetector.h` | `BitstreamPitchDetector<MaxWindowSamples>` |
| O(1)/bin prefix-sum variable-width ERB/log-frequency running mean & arithmetic/geometric spectral flatness (scalar + `Double2`) | `Spectral/PrefixAverage.h` | `ErbBandwidthHz`, `BuildPrefixSum`, `QueryBoxMean`, `UniformBoxAverage`, `BuildPrefixSumPair`, `UniformBoxAveragePair`, `LogFrequencyAveragePlan<MaxBins>`, `BuildFlatnessPrefixes`, `EvaluateSpectralFlatness` |
| Four-wide `Float4` SoA 128-point real FFT for batched 64-sample partitioned convolution | `Spectral/RealFft4.h` | `RealFft4`, `RealFft4::Spectrum` (`Forward`, `Inverse`, `MultiplyAccumulate`) |
| Ring-buffered 2x/4x/8x COLA stereo WOLA STFT engine with unity/silent fast paths, O(1) `Reset()`, and sub-frame transient pre-echo guard | `Spectral/StereoWola.h` | `StereoWola<MaxFftSize>`, `StereoWola::HopFrame` |
| Standard periodic/symmetric analysis & FIR window builders (Harris/Nuttall/FlatTop/Kaiser/Tukey) + `KaiserBetaForBandwidth`, `ForcePerfectReconstruction`, `CoherentGain` & `EquivalentNoiseBandwidth` | `Spectral/Windows.h` | `WindowType`, `BuildWindow`, `BuildKaiserWindow`, `BuildTukeyWindow`, `KaiserBetaForBandwidth`, `ForcePerfectReconstruction`, `CoherentGain`, `EquivalentNoiseBandwidth`, `ApplyWindow` |
| Banded 1D Unbalanced Optimal Transport (Sinkhorn-Knopp) spectral envelope morphing with WFR mass birth/death | `Spectral/UnbalancedTransport.h` | `UnbalancedTransport1D<MaxBins>` |
| Tabulated ADAA1/ADAA2 + cancellation-free `Adaa1Algebraic<T>` waveshaping with `r = 2 - sqrt(3)` allpass droop compensator (`double` + `Double2`) | `Waveshapers/AdaaShaper.h` | `AdaaTable<MaxSize>`, `DroopCompensator<T>`, `Adaa1`, `Adaa1Pair`, `Adaa2`, `Adaa2Pair`, `Adaa1Algebraic<T>` |
| Lagrange-interpolated PolyADAA (`Quadratic3`/`Cubic4`, `Gauss4`/`6`/`8`) + Clenshaw `ChebyshevPoly` waveshaping | `Waveshapers/PolyAdaa.h` | `ChebyshevPoly<MaxDegree>`, `PolyAdaaShaper`, `PolyAdaaConfig` |
| Generalized algebraic p-norm soft limiters (`p=2/4/8/asym10`), closed-form Beta-integral `CubicRailAdaa2`, and residual `Double2` ADAA1 + `(1.32, -0.32)` droop compensator | `Waveshapers/SoftClip.h` | `AlgebraicSoftClip`, `AlgebraicSoftClip2`/`4`/`8`, `AlgebraicSoftClipAsym10`, `CubicRailAdaa2`, `ResidualAdaa1Algebraic` |
| Analytic PolyBLEP/PolyBLAMP, 3-tap `EdgeLevel`, 4-point Lagrange `PolyBlep4`, fixed-ring `SincStepBuffer`, and 64-bit `FixedPointSincStepBuffer` | `Oscillators/Blep.h` | `PolyBlep`, `PolyBlamp`, `EdgeLevel`, `PolyBlep4`, `SincStepBuffer<HalfWidth, Phases>`, `FixedPointSincStepBuffer`, `BandlimitedTrack` |
| Parameterized polyphonic percussive & friction hand/body gesture synthesizer (quartic pulses, rebound, multi-finger contacts or `equalPulses`/`impact` blend, customizable trigger-law fields, rate-invariant friction noise, Nyquist-faded winding ridges) | `Oscillators/ContactGestures.h` | `ContactGestureProfile` (`impact`, `equalPulses`, `durationBase`/`durationVelScale`, `colourBase`/`colourVelScale`, `levelJitter`/`airJitter`/`armJitter`, `roundContactLength`), `ContactGestureDrive`, `ContactGestures<MaxVoices>` |
| Drift-corrected sine and cosine from a unit phasor and a fixed or varying unit step | `Oscillators/Quadrature.h` | `RotateQuadrature`, `RotationOrder` |
| Sliding fingertip excitation for plain or wound strings | `Oscillators/StringRub.h` | `StringRub` |
| SoA `lanes=4/8` SIMD modal resonator bank with 3-partition parity grouping, persistent `SetUseAvx2Fma` AVX2/FMA3 dispatch, 4-ch quadrature, `Preload`/`ComputePull`/`ComputePullFloat` (`Resting` groups included), strike velocity feedback, `RunModesPrecise`, `GroupKind` run-skipping, phase-preserving retune, and rate-invariant gain | `Modal/ModalBank.h` | `ModalBank<MaxModes, Lanes, MaxCoordinates, Outputs>`, `Preload`, `ComputePull`, `ComputePullFloat`, `SetUseAvx2Fma`, `Process(..., outStrikeVelocity)`, `SetParityPartitions`, `GroupKind`, `ResonatorDenominatorAt`, `RateInvariantResonatorGain`, `ModalResonatorPoles` |
| Yielding fretboard/neck modal admittance solver (prewarped double-precision TPT SVF resonators with cached-inverse `(I + B M)^-1` `Float4` bearing readout, continuous coupling & `double ModeVelocity(std::ptrdiff_t)`) and bilinear fret phase delay | `Modal/FretboardAdmittance.h` | `FretboardAdmittance<ModeCount, StringSlots>`, `ModeVelocity`, `NeckResonanceSpec`, `NeckPhaseDelay` |
| 4-lane `Float4` SoA complex-phasor sympathetic resonator bank with coast/active/duplex paths & live retuning | `Modal/SympatheticBank.h` | `SympatheticBank<MaxGroups, SlotsPerGroup>`, `ComputeComplexPoleLag` |
| 64x2 Gauss-Legendre Rayleigh surface radiation, dipole bar scale, Euler-Bernoulli bar shapes & 5-point contact footprint | `Modal/SurfaceRadiation.h` | `PrepareModalRadiationPaths`, `ProjectModalSurface`, `BarDirectRadiationScale`, `UniformBarShape`, `FootprintAverage`, `FootprintMeanSquare` |
| Two- and four-mode bandpass feedback for scaled drives | `Modal/ResonatorBlock.h` | `AdvanceModePair`, `AdvanceModes4`, `ModeProducts` |
| Solve a loaded bridge junction and apply its stored columns (portable or setup-gated AVX2/AVX2+FMA) | `Modal/BridgeMatrix.h` | `BridgeMatrix`, `BridgeProducts`, `BridgeSimd`, `DetectBridgeSimd`, `ApplyColumnsDispatch` |
| Two-coordinate saddle and body mobility | `Modal/BridgeMobility.h` | `BridgeDrive`, `SaddleDrive`, `BridgeMode`, `BridgeMobility`, `MobilityPrototype` |
| Bridge preparation and heave/rock projection | `Modal/BridgeResponse.h` | `BridgeTarget`, `BridgeDesign`, `BridgeResponse`, `BridgePortMobility` |
| Project two mechanical drives through complex poles onto stereo outputs | `Modal/ForceMomentBank.h` | `ForceMomentMode`, `ForceMomentBank`, `ForceMomentTier`, `WideResidueOrder` |
| Conjugate-pole response and top-octave spectral continuation | `Modal/Radiation.h` | `AccumulateRadiation`, `ContinueRadiation` |
| Retune the A0 and T1 modes from box geometry and top material | `Modal/StringBody.h` | `BodyGeometry`, `MorphStringBody`, `BodyShapeMorph`, `NearestModeDetune`, `PlayerLoadedQ` |
| Nonlinear contact mechanics: implicit 2-layer Hertz + Hunt-Crossley mallet, 2-layer Stulov piano-hammer unison solver (rank-1 Sherman-Morrison `Double2`), and unilateral Hunt-Crossley fret-crown obstacle (non-resetting `UpdateParameters`, `LastTouchSeconds`) | `Physics/HertzContact.h` | `MalletContact`, `StulovFeltShape`, `EvaluateTwoLayerStulovFelt`, `StulovUnisonContact`, `UnilateralFretObstacle` (`UpdateParameters`, `LastTouchSeconds`) |
| Non-iterative power-balanced drift-regulated SAV & $O(M)$ Sherman-Morrison modal solvers for nonlinear strings, contacts & reeds | `Physics/SavOscillator.h` | `SavNonlinearOscillator`, `SavModalSystem<MaxModes>`, `SavOscillatorParams` |

### Spatial (`protocodus::dsp::spatial`)

| When to choose | Header | Key symbols |
|---|---|---|
| Spherical head creeping-wave ear path, Brown & Duda head shadow, and Algazi snowman torso reflection & shadow | `Spatial/HeadModel.h` | `Vec3`, `Direction`, `Spread`, `Head`, `MakeHead`, `ComputeEarPath`, `SpreadingFrom`, `HeadShadowAlpha`, `HeadShadowDiffuseAlpha`, `ComputeTorsoReflection`, `TorsoShadowAlpha` |
| Rigid-sphere near-field ILD, spectral tilt, and arrival-time compensation relative to 1.2 m | `Spatial/NearField.h` | `NearFieldCue`, `NearField`, `NearField::Filter` |
| Shoebox 6 first-order image sources, Eyring RT60 + Hopkins-Stryker diffuse field, Lindevald-Benade binaural coherence, tilted `Plane`, and `FirstOrderMicPair` coherence | `Spatial/RoomGeometry.h` | `ShoeboxRoom`, `MakeShoeboxRoom`, `MakeScaledShoeboxRoom`, `ClampRoomSource`, `FirstOrderImageSources`, `DiffuseCoherenceHz`, `ComputeDiffuseField`, `Plane`, `FirstOrderMicPair` |
| Real ACN/SN3D spherical harmonics (orders 0–3) & Magnitude-Least-Squares (MagLS) binaural decoder (`DecodeSample` & overlap-save `DecodeBlock`) | `Spatial/SphericalHarmonics.h` | `EvaluateSn3d`, `AmbisonicEncoder<Order>`, `MagLsDecoder<Order, FirTaps>` |

### Timing (`namespace protocodus::dsp::timing`)

| When to choose | Header | Key symbols |
|---|---|---|
| Drift-free 64-bit integer master-clock-to-host-sample timebase (0.01 ppm trim, bidirectional sub-sample `Position`), O(1) catch-up cycle divider, and GCD-reduced rational ratio stepping | `Timing/RationalClock.h` | `Gcd64`, `RationalRate`, `ReduceRational`, `ApproximateRationalRate`, `RationalRatioStepper`, `RationalClock`, `ClockDivider`, `EarliestCycle` |

### Timing (`namespace protocodus::dsp::timing`)

| When to choose | Header | Key symbols |
|---|---|---|
| Drift-free 64-bit integer master-clock timebase (0.01 ppm crystal trim, bidirectional sub-sample `Position`), O(1) `ClockDivider::CatchUp`, `Gcd64`, and rational ratio stepping | `Timing/RationalClock.h` | `Gcd64`, `RationalRate`, `ReduceRational`, `ApproximateRationalRate`, `RationalRatioStepper`, `RationalClock`, `ClockDivider`, `EarliestCycle` |

---

## 2. Seven rooms and halls

For a mechanical tank, use `Reverbs/SpringReverb.h`. Its three coupled springs model the dispersion and decay of a guitar amplifier’s reverb tank.

| Reverb | Acoustic Space & Origin | Early Field | Late Network | Sample-Rate Variants / Decay |
|---|---|---|---|---|
| `Reverbs/Room.h` | Diffuse room (Respira). Remit uses the absorption filters separately. | 5 geometric XY reflections + 2 kHz absorption | 4 Schroeder diffusers + 16-line golden-angle Householder FDN + optional Cayley scatter & multi-anchor RT60 | 8–192 kHz or up to 384 kHz with `DiffuseRoomSized<2>`. Default `0.825 s` LF / `0.250` treble share, O(1) `Reset()` |
| `Reverbs/StudioRoom.h` | `5 x 4 x 2.5 m` living room (paired with `Speakers::ConePath` & `AmpRig`) | 6 image-source first reflections | 8-line Hadamard FDN + ISO 9613-1 air loss | Arbitrary host/oversampled rate; `0.5 s` LF / `0.384 s` @ 8 kHz |
| `Reverbs/HouseholderRoom.h` | Original small room from Aculyre and Acukoto | 6 early reflections per side | 4 Dattorro allpass diffusers + 8-line Householder FDN | Up to `192 kHz`; `1.1 s` low / `0.45 s` high RT60 |
| `Reverbs/AcousticCaptureRoom.h` | `5.2 x 4.1 x 2.7 m` capture room (Acustra / Aculele) | 10 image paths to spaced cardioid pair | 4 allpasses + 8 prime-length FDN lines | `AcousticCaptureRoomDesign::Decay` (`Capture`, `Long`); up to `64 kHz` control design / oversampled buffer variants |
| `Reverbs/LongCaptureRoom.h` | Native-grid capture geometry (Aculyre and Acukoto) | Shared `AcousticCaptureRoomCore<true>` geometry + 150 Hz HPF | 8-line FDN with `-1.10 dB` (`kReturnTrim`) return match | `22.05..192 kHz`; `1.1 s` DC / `0.45 s` @ 4 kHz RT60 |
| `Reverbs/Church.h` | Cruciform church (Nave + Transept/Crossing) | Geometric Nave + Crossing early reflections + 3-stage Schroeder + `>160 Hz` M/S Side diffuser | Coupled 16+16 Hadamard networks via unitary Givens aperture + freeze | `Church` (`MaxStages=4`, up to 192 kHz), `Church48k` (`MaxStages=1`, `<= 48 kHz`) |
| `Reverbs/ConcertHall.h` | Golden-ratio (`1 : phi : phi^2`) Concert Hall (Keyra) | 13 geometric reflections (5 walls + canopy + 7 second-order) + 4-stage diffuser (delays kept off the golden ratio) | 32-line Hadamard FDN (16 modulated lines, 8 dispersion allpasses, Thue-Morse outputs) | `ConcertHall` (up to 192 kHz), `ConcertHall48k` (`<= 48 kHz`); `0.340 s .. 2.330 s` RT60 |

---

## 3. Placement, Latency & Real-Time Contract

- **Alignment**: Every member in every header aligns to at most `8` bytes (`Double2` is `alignof == 8`; `Float2`, `Float4`, `Int4`, and `UInt4` are `alignof == 4`), compatible with Reason's 8-byte Rack heap allocator.
- **Heap vs. Stack**: Heap-allocate (`std::make_unique`) large stateful processors once in `Prepare()` / construction: `AmpRig`, `AmpStage` (~300 KB inside `AmpRig`), `BassAmplifier`, `PushPullAmp`, `HotRodPreamp`, `DiffuseRoom`, `ConcertHall` / `ConcertHall48k`, `Church` / `Church48k`, `TapeMachine` (~1.47 MB, 1 MB of it the brake's ring: a stack instance overflows a thread's stack and ASan's at once), `HouseholderRoom`, `AcousticCaptureRoom`, `LongCaptureRoom`, `RateBridge`, `WindowedSincResampler`, and large `DelayLine` / `ComplexFft` / `RealFft` instances. Small primitives (`OnePole`, `Biquad`, `BiquadPair`, `BiquadCascade2`, `BiquadCascade4`, `TptSvf`, `Thiran1`/`2`, `HilbertTransformer`, `Random`, `Microphone`, `StereoPeakGuard`, `OutputStage`, `PendingCrossfader`) may live by value inside owning structs.
- **Latency**:
  - Zero-latency: `Math/*`, `Filters/*` (including `BiquadCascade2`, `BiquadCascade4`, `TptSvf`, `HilbertTransformer`), `Control/*`, `StereoPeakGuard`, `LinearCircuit`, `TubeCircuit`, `Microphone`, and direct `Reverbs/*` paths (except internal pre-delay where musical).
  - `Oversampling/LinearPhaseHalfband.h`: `StereoFirOversampler` adds exact `0 / 31 / 37 / 39` base-rate samples (`1x / 2x / 4x / 8x`).
  - `Oversampling/RateBridge.h`: `ExactLatencySamples(hostRate, engineRate, nominalEngineTicks)` tracks exact rational group delay.
  - `Circuits/PiezoPreamp.h`: `PiezoPreamp::latencySamples` (`7` samples).
  - `Circuits/PiezoSaddle.h` adds 0 samples for `Direct` and 7 for `Delayed`, independent of the electrical preamp.
  - `Dynamics/OutputStage.h`: `OutputStage::DelaySamples()` = `DelayFor(sampleRate)` (`2 ms` rounded down to a multiple of 4 samples, clamped `[4, 1536]`). Same lookahead budget covers `kTruePeakLimiter` mode when active.
  - `Rigs/AmpStage.h`: Introduces halfband upsampler/decimator group delay when `hostRate < 88200` Hz (1x bypass at `>= 88200` Hz).
- **Real-Time Call Rules**:
  - **Setup-time only**: `Prepare(...)`, `Settle(...)`, `Build(...)`, `SaveIdle(...)`.
  - **Audio-thread O(1) safe**: `Process(...)`, `Reset()` (including `BassAmplifier::Reset()`, `PushPullAmp::Reset()`, `TubeCircuit::Reset()`/`RestoreIdle()`, `OutputStage::Reset()`, `ModalBank::Reset()`, `BridgeMobility::Reset()`, `PartitionedConvolver::Reset()`, `Church::Reset()`, `ConcertHall::Reset()`, `AcousticCaptureRoom::Reset()`, `RateBridge::Reset()`, `RateIsland::Reset()`, `BbdLine::Reset()`, and `WowFlutterAndAm::Reset()`, which use horizon/epoch tracking or saved idle snapshots instead of O(N) zeroing; use setup-time `Clear()` when explicit full-buffer zeroing is desired), `Retune(...)`, `SetCoefficients(...)`.
- **NaN / Non-Finite Contract (`W1`)**:
  - **High-level processors gate audio entry**: Processors at module/stage boundaries (`OutputStage`, `FeedForwardCompressor`, `AnalogLimiter`, `AmpRig`, `AmpStage`, `TapeMachine`, `Reverbs/*`, `ModalBank`, `BridgeMobility`, `OtaCascade`, `OtaSvf`, `PartitionedConvolver`, `NonUniformConvolver`, `StereoWola`, `RateBridge`, `RateIsland`, `PolyphaseResampler`, etc.) sanitize `NaN`/`±Inf` audio inputs and recover internal state without latching non-finite outputs.
  - **Raw IIR/filter primitives are caller-sanitized**: Hot inner-loop primitives (`Biquad`, `OnePole`, `AnalogFilter`, `Thiran1`/`2`, `SecondOrderAllpass`, `UnitDcSection`, `TptSvf`, raw `DelayLine` rings) assume finite audio-stream inputs from their enclosing processor to avoid redundant per-sample `IsFinite` branches, while still guarding parameter setters/designers and offering NaN-safe flushes (`FlushDenormal`/`FlushTiny`) and resets.

---

## 4. Integration Recipes

### CMake (`Native VST3 / AU / CLAP / Standalone`)

```cmake
add_subdirectory(External/ProtocodusDSP)
target_link_libraries(MyProductDSP PRIVATE Protocodus::DSP)
```

For Reason Rack Extensions (`build45.py`), add `External/ProtocodusDSP/Source` to the include path (never a subfolder of `Source/`) and include `"ProtocodusDSP/<Folder>/<Header>.h"`.

### Live EQ Retuning (`Filters/Biquad.h`)

```cpp
#include "ProtocodusDSP/Filters/Biquad.h"

namespace filters = protocodus::dsp::filters;
filters::Biquad eq;
// Inside SetParameters (audio thread, keeps delay state and 0 dB poles):
const auto designed = filters::DesignPeakFromAmplitude(1200.0, 0.9, 1.4125375446, sampleRate);
eq.SetCoefficients(designed);
const float out = static_cast<float>(eq.Process(static_cast<double>(in)));
```

### Stereo Master Safety Limiter with True-Peak Mode (`Dynamics/OutputStage.h`)

```cpp
#include "ProtocodusDSP/Dynamics/OutputStage.h"

namespace dyn = protocodus::dsp::dynamics;
dyn::OutputStage<2> stage;
// Setup thread:
stage.Prepare(sampleRate, dyn::kVuGuard, dyn::kTruePeakLimiter);
// Audio thread per frame:
std::array<float, 2> frame { left, right };
stage.Process(frame);
```

### Host-Rate Guitar / Bass Amp Stage (`Rigs/AmpStage.h`)

```cpp
#include "ProtocodusDSP/Rigs/AmpStage.h"

auto amp = std::make_unique<protocodus::dsp::rigs::AmpStage>();
protocodus::dsp::rigs::AmpStageConfig config;
amp->Prepare(sampleRate, config); // setup thread only
```

### Measured Microphone Capsule (`Microphones/Microphone.h`)

```cpp
#include "ProtocodusDSP/Microphones/Microphone.h"

namespace mics = protocodus::dsp::microphones;
mics::Microphone mic;
mic.Prepare(mics::kNeumannU87Ai, sampleRate);
mic.SetNearField(0.25, 343.2);
mic.SetAngle(0.8660254); // 30 deg off axis
const double signal = mic.Process(pascals);
```

### Staggered Serial Biquad Cascade (`Filters/Biquad.h`)

Zero added latency, safe for in-place buffers (`in == out`), ~1.94× (`BiquadCascade2`) and ~1.97× (`BiquadCascade4`) block throughput over scalar chains:

```cpp
#include "ProtocodusDSP/Filters/Biquad.h"

namespace filters = protocodus::dsp::filters;
filters::BiquadCascade4 chain;
chain.Set(0, filters::Design(filters::Shape::HighPass, 80.0, 0.707, 0.0, sampleRate));
chain.Set(1, filters::Design(filters::Shape::Peak, 1200.0, 1.4, 4.5, sampleRate));
chain.Set(2, filters::Design(filters::Shape::Peak, 3500.0, 2.0, -3.5, sampleRate));
chain.Set(3, filters::Design(filters::Shape::HighShelf, 8000.0, 0.707, 2.5, sampleRate));
chain.ProcessBlock(block, block, numSamples); // in-place safe
```

### Modulation-Safe Multi-Mode TPT SVF (`Filters/TptStateVariable.h`)

Safe for per-sample cutoff/gain sweeps in `float` or `double` without resetting integrator state:

```cpp
#include "ProtocodusDSP/Filters/TptStateVariable.h"

namespace filters = protocodus::dsp::filters;
filters::TptSvf<float> svf;
svf.SetCoefficients(filters::TptSvfSection<float>::Design(filters::TptSvfMode::Peak, 1200.0, 1.2, 4.0, sampleRate));
const float y = svf.Process(x);
```

### Fractional Delay & Quadrature Envelope (`Filters/DelayLine.h`, `Filters/Hilbert.h`)

```cpp
#include "ProtocodusDSP/Filters/DelayLine.h"
#include "ProtocodusDSP/Filters/Hilbert.h"

namespace filters = protocodus::dsp::filters;
auto delay = std::make_unique<filters::DelayLine<double, 256>>();
delay->Write(x);
const double delayed = delay->Read(12.375, filters::DelayInterpolation::Lagrange5);

filters::HilbertTransformer hilbert;
const double envelope = hilbert.Envelope(delayed); // ripple-free analytic magnitude
```

### Unordered DIF/DIT Convolution & Thread-Safe Real FFT (`Spectral/Fft.h`)

```cpp
#include "ProtocodusDSP/Spectral/Fft.h"

namespace spectral = protocodus::dsp::spectral;
auto cfft = std::make_unique<spectral::ComplexFft<float, 256>>();
cfft->ForwardUnordered(aRe, aIm);
cfft->ForwardUnordered(bRe, bIm);
spectral::ComplexFft<float, 256>::Multiply(aRe, aIm, bRe, bIm, aRe, aIm);
cfft->InverseUnordered(aRe, aIm); // omits bit-reversal on both forward and inverse

auto rfft = std::make_unique<spectral::RealFft<float, 256>>();
rfft->Forward(timeIn, re, im); // single-owner convenience: rfft->Inverse(re, im, timeOut);
const auto& constRfft = *rfft;
constRfft.Inverse(re, im, timeOut, workRe, workIm); // thread-safe stateless overload
```

---

## 5. Adoption Guide by Product Class (FX & Synths)

- **Spectral & Convolution FX (`Unrest`, `Reform`, `Binaurel`, `Maremba` close capture)**
  - `Spectral/Fft.h`: `ComplexFft` (`ForwardUnordered` / `Multiply` / `MultiplyAccumulate` / `InverseUnordered`) removes bit-reversal permutations from partitioned convolution and WOLA spectral paths; `RealFft` provides packed real transforms with a stateless `const` `Inverse(..., workRe, workIm)` overload for shared multi-voice/multi-thread engines.
  - `Filters/Biquad.h`: `BiquadCascade2` (`Double2`) and `BiquadCascade4` (`Float4`) accelerate multi-band serial EQ and tilt banks on block boundaries with zero latency.
  - `Filters/TptStateVariable.h` & `Filters/Hilbert.h`: `TptSvfSection` supports click-free modulated dynamic resonant cuts; `HilbertTransformer` gives low-latency ripple-free band/envelope detection.
- **Spatial, Modulation, & Lo-Fi / Tape FX (`Binaurel`, `Retra`, `Remit`, `Lamer`)**
  - `Filters/DelayLine.h`: `DelayInterpolation::BSpline3` provides smooth $C^2$ LFO-modulated chorus/wobble reads, while `Lagrange5` preserves high-frequency accuracy in fractional ITD, room-reflection, and acoustic delay taps.
  - `Filters/TptStateVariable.h`: Control-rate/audio-rate `LowShelf`, `HighShelf`, `Peak`, `Notch`, `AllPass`, `LowPass`, and `HighPass` sections run libm-free via `Math/FastMath.h` and preserve state across cutoff sweeps.
  - `Filters/Hilbert.h`: `AnalyticSample` `(inPhase, quadrature)` enables single-sideband frequency shifting and Barberpole phasing with ~16 MACs/sample and zero FFT latency.
- **Dynamics, Envelope & CV FX (`Remix`, `Unrest`)**
  - `Filters/Hilbert.h` & `Filters/TptStateVariable.h`: `HilbertTransformer::Envelope` tracks instantaneous analytic magnitude $\sqrt{I^2 + Q^2}$ without zero-crossing bass ripple ahead of threshold/CV outputs, paired with `TptSvf<double>` pre-filtering.
- **Synths & Physical-Modeling Instruments (`Trancera`, `YouKnow`, `Ceres`, `Press78`, `Keyra`, `Electry`, `Basstra`, `Oregana`, `Acustra`, `Aculele`, `Aculyre`, `Acukoto`, `Respira`)**
  - `Filters/TptStateVariable.h`: Modulation-safe `TptSvfSection` for audio-rate synth filters (including `float` voice paths with guaranteed post-quantization pole stability).
  - `Filters/DelayLine.h`: `Lagrange5` sharpens fractional waveguide string/pipe tuning in high registers without allpass dispersion jumps; `BSpline3` handles smooth chorus/flanger modulation.
  - `Filters/Biquad.h`: `BiquadCascade2` and `BiquadCascade4` speed up serial tone stacks, chorus anti-aliasing chains, and 4–7 section mic/cabinet EQ filters in block-processed engines.
