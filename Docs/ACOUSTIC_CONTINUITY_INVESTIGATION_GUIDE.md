# Acoustic Instrument Continuity & Calibration — Cross-Repo Investigation Guide

> **Audience**: Autonomous LLM engineers auditing and fixing systemic per-key, per-variant, per-mic, and reverb/FDN discontinuities across the Protocodus acoustic physical-modeling instrument portfolio.  
> **Companion skill**: `/Users/vojta/.gemini/config/skills/dsp-verification-checklist/SKILL.md` (`## Acoustic Physical-Model Continuity & Calibration`).  
> **Reference fix commit**: `virtual-instrument-keyra` `da344daaacd8efa4c8b94b35c74f05ea443c83e0` (`3.5.2`, `External/ProtocodusDSP` pinned at `f7616933373f94f4da314f1c5e4d8e5fd2cbcee2`).  
> **Audit snapshot date**: `2026-12-18`.

---

## 1. Mission, Operating Principles & Hard Invariants

Investigate and fix **root physical/algorithmic causes** of note-to-note outliers, variant scaling cliffs, microphone cancellation nulls, and legacy FDN/diffuser artifacts — never paper over a single note with a one-off multiplier or loosen a failing test.

### Non-Negotiable Rules
1. **No one-off fixes, no loosened tests**: If a single key/fret/note jumps relative to its neighbours, trace *which* branch, ramp, clamp, mode node, or voicing table flips at that boundary. Fix the shared physical law, recalibrate dependent tables, and keep existing strict test assertions intact.
2. **Reason MIDI octave convention**: **Reason Middle C (`MIDI 60`) = `C3`** (one octave below scientific `C4`). Always verify and state MIDI note numbers alongside scientific pitch when comparing DAW reports to DSP tables (e.g., Keyra's Studio Grand "Reason `C4`" = `MIDI 72` = scientific `C5`, key index `51`).
3. **Freestanding C++17 / `phdsp64` invariants** (`Source/DSP/` across all instruments and `ProtocodusDSP`):
   - Zero JUCE, zero heap allocation, zero locks, zero I/O, zero exceptions after `prepare()` / `Configure()`.
   - `alignof(T) <= 8` on Rack heap types (`-fno-aligned-allocation`).
   - Zero external `libm`, compiler-rt 128-bit/complex helpers, or `__cxa_guard_acquire` / load-time global constructors under `-std=c++17 -O2 -fno-builtin -fno-exceptions -fno-rtti -Wglobal-constructors -Wexit-time-destructors` on **both** `arm64` and `x86_64`, and **both** default SIMD and `-DPROTOCODUSDSP_SCALAR_LANES` (note: **exact** macro name is `PROTOCODUSDSP_SCALAR_LANES`; CMake option in `dsp-shared-lib` is `-DPROTOCODUSDSP_USE_SCALAR_LANES=ON`).
   - **Never** modify portfolio master files or hand-edit auto-generated `README.md` demo blocks.
   - **Never** hand-edit `verified` entries in `reason-rack-extension/Tests/instrument_sources.json` — let `Tools/sync_instruments.py` update it after running the device's test suite.
4. **Runtime & calibration parity**: Whenever runtime DSP changes a voicing/drive scale, update the offline calibration tool (`*Levels.cpp` / table generator) to match the exact same physical law, regenerate tables, and re-check levels.
5. **Do not hide regressions by shifting them**: Always run a full chromatic + multi-variant + multi-mic + velocity sweep (plus any recording benchmarks) after a fix. Passing one check alone can push an outlier onto another note, mic pair, or variant.

---

## 2. Keyra 3.5.2 Reference Case Study

Repo: `/Users/vojta/Dev/virtual-instrument-keyra`  
Pushed commit: `da344daaacd8efa4c8b94b35c74f05ea443c83e0` (`Keyra 3.5.2`)  
`External/ProtocodusDSP` pin: `f7616933373f94f4da314f1c5e4d8e5fd2cbcee2` (`SignBalance.h` + primed-path `ParaunitaryScatter`)

### Root Causes Found & Physical Fixes Applied

| Symptom | Root Cause | Physical Fix (`PianoModel.cpp` / `KeyraLevels.cpp`) | Verified Result |
|---|---|---|---|
| **Studio Grand Reason `C4`** (`MIDI 72`, sci `C5`, `k=51`) abrupt release-ring spike (`+13.40 dB` above `B4`/`C#5` with `Close + XY`) | **Two compounding defects**: (1) hard duplex onset at `duplexFrom = 51` in `tuneBank()`; (2) `standardVoicing[i]` drove the physical bridge/open strings (`bridged`) using `micClose`'s per-key radiation compensation (`sqrt(target/unshaped)`), inverting `Close`'s `-12.71 dB` spatial cancellation null at `MIDI 72` into a **`+12.7 dB` (~4.3×)** open-string/duplex boost that radiated straight out of `XY`. | (1) Added 5-semitone `duplexRamp` (`cosineRamp((i-(duplexFrom-1))/5.)`) in `tuneBank()`. (2) Set `standardVoicing[i] = trim` in `PianoModel.cpp:5433-5439` and matching `open = static_cast<float>(trim)` in `Tools/KeyraLevels.cpp:548-561` (`own.bridge` already cancels self-excitation, so `bridged` drives only *other* strings/duplex at different frequencies). | Studio Grand `B4/C5/C#5` release-ring continuity **PASS** (`< 5.0 dB`). Studio Grand mixed softest-blow worst key dropped **`+2.28 dB (MIDI 80) → -1.40 dB (MIDI 90)`**. |
| **Baby Grand Reason `C2/C#2`** (`MIDI 48/49`, sci `C3/C#3`, `k=27/28`) discontinuity across wound-to-plain break | Short-scale plain break tension fell to `565.3 N` (below the `645..759 N` range of the other 4 pianos), combined with hard steps in `keyStray`, `acrossLimit`, and `lfPointGain`. | Added `breakBoost` (`tBreak < 645.` → `min(1.10, sqrt(645./tBreak))`, lifting **only** Baby Grand `565.3 N → 645.0 N` while leaving Concert `651.8 N`, Parlor `648.6 N`, Upright `710.8 N`, Studio `759.3 N` bit-identical), plus 4-semitone `keyStray`/`acrossLimit` ramps at `d.plain` and 1.5-point `bassBlend` ramp on `lfPointGain`. | Baby Grand `C#3` tension `>= 640 N` & attack continuity `< 2.0 dB` **PASS**. Concert `Restrike 100 ms` stays intact (`-57.99 / -58.21 vs -57.83 dB`). |
| **Single-key modal cancellation nulls across 5 mic pairs** (`23` `keyAttackPullRatios` entries, `11` on `Tube`) | Random `±1` diffuse tap polarities stacked constructively/destructively at single notes; auxiliary mics had unconditioned narrowband cancellation holes. | Added frequency-local (`fk >= 350. && fk in [0.75*hz, 1.35*hz]`), phase-preserving (`turn = 0`, `if (curTot >= minTot) continue;`) `calibrateMicNulls(t)` across `micClose..micTube` (`-10.5 dB` extreme-null-only floor on `micClose`, `-4.5 dB` on aux mics), keeping consistent `anchor[mic]` `micLevel` across all 5 mics; applied symmetric L/R `math::BalanceSigns` (`ProtocodusDSP/Math/SignBalance.h`) reusing `pointFlip = diffSign[0][p][0]` (zero extra RNG consumption). | `keyAttackPullRatios`: **`23 → 6`** total, **`11 → 1`** Tube. Strict Tube attack-pull test **PASS**. `KeyraPianoModelTests`: `piano_model_failures=0`. `KeyraLevels --check`: all checks passed (`pascalScale x1.00000`). Salamander Grand (`<= 0.05 dB`) & Helsinki Upright (`<= 0.06 dB`) benchmarks neutral. `8/8` freestanding checks clean. |

### Pitfalls & Abandoned Approaches (Do NOT Repeat)
1. **HF soundboard 4-line `ParaunitaryScatter<4,2>`**: A 3-way A/B ablation showed it shifted 3.5 kHz HF FDN poles, regressing `A6 vel 95 H2-H1` Hall by **`+3.68 dB`** (`-20.73 → -17.05 dB`, failing `<= -18.0 dB`) and losing 4× SIMD unrolling. **Reverted** — keep `ParaunitaryScatter` in `harpScatter` and `DiffuseRoom` where delay subtraction and broadband gain norm are validated, and always A/B-test any inner resonator FDN replacement.
2. **Changing `compactClosePoints` from `5` to `7`**: Diverged from `ClosePickup.h` inside `calibrateClosePair(t)` and flipped `Case knock Close L-R balance` (`C1 < C7`). **Reverted** — restored `C1=0.129 > C7=0.063 dB`.
3. **Full-band `maxLrRatio = 1.45`**: Clamped the Concert Grand `1469.48 Hz` FEM bridge-mode probe by **`-2.22 dB`**. **Reverted**.
4. **Over-broad `breakBoost` threshold (`680 N`)**: Unnecessarily boosted Concert (`651.8 N`) and Parlor (`648.6 N`), regressing Concert `C4` `Restrike 100 ms key-up 0` to `-0.061 dB` (missing `-0.10 dB`). Lowering threshold to `645 N` isolated Baby Grand cleanly.
5. **Spurious `taps.uniform()` calls for `SignBalance`**: Shifted the RNG stream across mics. Reuse an existing polarity draw (`pointFlip = diffSign[0][p][0]`) instead.
6. **Changing runtime `standardVoicing[i]` without updating `KeyraLevels.cpp` (`open`)**: Creates runtime/calibration drift in `keySoft`. Always keep runtime and calibration formulas identical.
7. **Removing per-key open-string voicing in `standardVoicing[i]` without analyzing board vs single-mic nulls**: Document why `own.bridge` already cancels self-excitation and confirm both `keySoft` and `B4/C5/C#5` release-ring checks + multi-mic checks pass.

---

## 3. The 5 Systemic Issue Classes (Taxonomy & What to Look For)

| Class | Name | Typical Code Smells | Musical Symptom |
|---|---|---|---|
| **1** | **Hard discrete splits, step functions & C0 slope corners** | `if (stringIndex >= N)`, `if (note >= 84)`, `if (extensionKey >= 0)`, rectangular `f >= lo && f < hi` gates, `Floor(...)` section counts, `Pow(x, x > 1 ? a : b)`, discrete per-key lookup multipliers | Sudden timbre, attack, stereo, or level jumps between adjacent semitones, strings, frets, or registers |
| **2** | **Model-variant / body-size physical scaling cliffs** | Short-scale/small-body variants sharing flagship formulas or hitting hard clamps (`[min, max]` length/width/Q/inharmonicity) at different MIDI notes than the flagship | Outlier notes appearing only on one build/size (e.g., Baby Grand, Balafon, Irish/Balkan accordion, Low-G uke) |
| **3** | **Multi-mic nulls & voicing-trim coupling into shared resonators** | Shared physical resonator/box/open-string/sympathetic bus scaled by a single microphone's pull or by `bassGain / trebleGain` trims; mono piezo summed without per-ear HRTF alignment; deep single-mic spatial comb holes | Sudden release-ring or sympathetic spikes when blending mics, or tone shifts across the whole box when changing a register/side trim |
| **4** | **Legacy scalar Householder/Hadamard FDNs, unbalanced diffuse signs & integer-truncated delays** | `useParaunitaryScatter = false` (default in `DiffuseRoomConfig`!), `useComplementaryDiffuser = false`, raw scalar `I - (2/N) 11^T` Householder, unscaled Hadamard4, hardcoded `kInputSign`/`±1` tables, `FloorToInt` / `static_cast<int>(rate * seconds)` delays, missing `ProtocodusDSP/Math/SignBalance.h`, stale `External/ProtocodusDSP` pins | Comb stacking, single-note modal dropouts, metallic/sparse early tails, sample-rate-dependent reverb coloration |
| **5** | **Verification blind spots** | `*KeyboardSurvey` / `*Evenness` / `*NoteSurvey` / `*Probe` tools omitted from `add_test`; tests asserting only `IsFinite && rms > -60 dB`; chromatic tests run on only 1 variant/1 mic/1 articulation; sparse velocity sweeps (e.g., 7 values); `MeasureNoteEvenness.py` run with `--self-test` only | Real per-key/per-variant outliers ship undetected while CTest stays green |

---

## 4. Portfolio-Wide Audit Findings So Far (All 7 Acoustic Repos)

Read-only audit conducted across `Source/DSP/`, `Tests/`, `Tools/`, `CMakeLists.txt`, and `External/ProtocodusDSP` on `2026-12-18`. **No files were modified in any of these 7 repos yet.**

### Priority Ranking Table

| Priority | Repo | `ProtocodusDSP` Pin (index / checkout) | Highest-Impact Findings |
|---|---|---|---|
| **Tier A-1** | `virtual-instrument-respira` | `e4b422c` (stale vs `f761693`+) | `DiffuseRoomSized` leaves `useParaunitaryScatter = false` & `useComplementaryDiffuser = false`; bass/treble trim coupled via shared `NearField` box FDN; `kHighestReed=97` break-back & `MakeChamber` discrete steps; `RespiraKeyboardSurvey` unwired |
| **Tier A-2** | `virtual-instrument-maremba` | `bf28784` (stale vs `f761693`+) | Balafon mirlitons drop at `>=84` & toggle `2/3` per semitone; Kalimba C-major snap causes stereo jumps; `HaloSourceNote` octave-boundary jumps; `MIDI 78→81` overtone drop; legacy `AcousticRoom`/`HallRoom` Householder/Hadamard4 + integer delays; no whole-engine chromatic test |
| **Tier A-3** | `virtual-instrument-electry` | `00d27c9` (latest!) | **`AmpStage::StudioRoom()` leaves `useParaunitaryScatter = false`** (16-line scalar Householder FDN + hardcoded `kInputSign`); fret 12/21 corners; **zero chromatic neighbor/fret survey tool or test** |
| **Tier B-1** | `virtual-instrument-acukoto` | index `f761693` / **checkout dirty `58bc6e2`** | Hard step at `extensionKey >= 0` (disables `axialSpeakingWaves`, switches `measuredOn`, `line < 8.0` fallback at C8); `AcukotoKeyTouches.h` `0.563–2.837` per-key jumps; missing `SignBalance`; `AcukotoKeyboardSurvey` unwired |
| **Tier B-2** | `virtual-instrument-acustra` | index `f761693` / **checkout dirty `58bc6e2`** | `stringIndex >= 3/4` & fret-4 kink; rectangular `[300,3000) Hz` gate; C#5 near-field antiresonance noted; missing `SignBalance`; chromatic evenness test covers `steel Dreadnought` Finger only |
| **Tier B-3** | `virtual-instrument-aculele` | index `f761693` / **checkout dirty `58bc6e2`** | Fret-4 corner; hard C4/LowG string swap; `[1000,4400) Hz` gate; uniform `scalePlateBridgeResidues`; missing `SignBalance`; 4 survey/evenness binaries built but unwired |
| **Tier B-4** | `virtual-instrument-aculyre` | index `f761693` / **checkout dirty `58bc6e2`** | `wound` split gives copper-wrapped nylon `kWoundSteelAxialLoss`; extension keys; discrete `leverTouch`; missing `SignBalance`; `SurveyKeyboard.cpp` asserts only `attack > 1e-20` |

> **Submodule Hygiene Warning**: In `acustra`, `aculele`, `acukoto`, and `aculyre`, the git **index** pins `f7616933373f94f4da314f1c5e4d8e5fd2cbcee2`, while the local **working-tree** submodule checkout is dirty/behind at `+58bc6e2e21141a7048aede026cc2e402504e703c`. Reconcile submodule checkout state cleanly (check `git status` / `git submodule update`) before profiling or building!

---

### 4.1 `virtual-instrument-respira` (Tier A-1)
- **`External/ProtocodusDSP`**: `e4b422c786ccb9beb7b227ff7735dbd13f673177` (no `SignBalance.h`, no `ParaunitaryScatter.h` enabled).
- **Class 1 — Hard step functions / abrupt piecewise boundaries**:
  - `Source/DSP/RespiraEngine.cpp:253-256` (`Sounds`) & `Source/DSP/ReedBank.h:46, 238-242` (`kHighestReed`, `RankNote`): Hard break-back at `kHighestReed = 97` (`C#7`): `RankNote` folds `kRankH` down an octave (`note - 12`) when `key + 12 > 97`, and `Sounds()` mutes `kRankH` entirely whenever `kRankM` is also active.
  - `Source/DSP/RespiraEngine.cpp:1061-1067` (`Engine::GroupOf`): Hard keyboard split boundaries at MIDI `36` (`kBassButtons`), `48` (`kChordButtons`), and `>= 48` (`kTreble`).
  - `Source/DSP/RespiraEngine.cpp:1268-1297`: Manual-mode bellows velocity and air-flow shaping switches across piecewise thresholds at `speed < 0.095` (`kManualRefSpeed`) vs `speed < 0.115`, `signedP < 220.0`, `signedP >= -20.0 && signedP < 180.0`, and `signedP > 150.0`.
  - `Source/DSP/RespiraEngine.cpp:1051-1055`: Boolean `primaryRank` gate (`rank == kRankM || rank == kRankBass8 || rank == kRankChord8`) toggles ±16% (at default Life) `rankSkew` pallet-opening scatter on/off per rank.
  - `Source/DSP/ReedModel.h:122, 135` (`MakeReed`): `profileMass` has C0 clamp corners at `r.length = 0.019` and `0.030` m (`Min(1.0, Max(0.0, ...))`), and `stiffness = Max(tongueMass * w0 * w0, r.area * 1000.0 / (0.125 * basePlate))` switches abruptly where the static tip-weight floor dominates.
  - `Source/DSP/ReedModel.h:340-349` (`MakeChamber`): Discrete geometric depth steps (`for (int i = 0; i < 40 ...)` multiplying `depth *= 0.9`) and discrete `Floor(...)` chamber section count `n` clamped to `[1, 16]`, stepping chamber geometry along pitch/build/stepRate.
- **Class 2 — Model-variant / size scaling cliffs**:
  - `Source/DSP/ReedBank.h:199-214` (`kBuilds`) & `Source/DSP/ReedModel.h:93-94` (`MakeReed`): Builds apply distinct geometry/chamber/cassotto scaling (`Irish`: `lengthScale=0.90, widthScale=0.92, bellowsVolume=2.7e-3`; `German`: `clearanceScale=1.35`; `Balkan`: `lengthScale=1.08, widthScale=1.12, cassotto={true,true,false,false,false}`). In `MakeReed`, `r.length` and `r.width` clamp to `[0.008, 0.075]` m and `[0.0014, 0.0052]` m, so different builds hit saturation ceilings/floors at different MIDI notes.
- **Class 3 — Multi-mic cancellation & shared resonator drive coupling**:
  - **Shared bellows-box resonator coupling with per-side voicing/mix trims**: `Source/DSP/RespiraEngine.cpp:1519, 1587-1589` passes `bassReeds * bassGain / Max(trebleGain, 1.0e-6)` into `nearField.Process(ranks, ..., bass, ...)` (`Source/DSP/NearField.h:246-251, 285-292`), mixing `bassGain`-scaled bass reeds with `ranks[0..4]` inside the shared 3-way bellows box FDN (`way[0..2]`). `Engine::Render` then multiplies the shared box output `near.box` by `trebleGain` (`bellowsAir = near.box * trebleGain`) and sums it via `foldsPanL/R`. Register/build switches rescale stored treble box energy in `way` while pre-dividing newly injected bass energy by `trebleGain`.
  - Coincident XY stereo pair (`RespiraEngine.cpp:275-281` `MicPair`, `691-740` `UpdateMicrophones`, `Source/DSP/MicrophoneMotion.h:39-70` `(s+a)/(s+a0)`) has no inter-mic delay lines; `NearField` early-reflection comb notches are bounded by `Tests/EngineTests.cpp:2437-2480` (`NoPhaserCombNotches`).
- **Class 4 — Diffuse ray polarities, scalar FDNs & sample-rate invariance**:
  - `Source/DSP/Room.h:60-69, 88` & `External/ProtocodusDSP/Source/ProtocodusDSP/Reverbs/Room.h:1453-1454, 1480-1485, 1536-1550, 1863-1877`: Instantiates `DiffuseRoomSized<1, Scalar>` without setting `config.useParaunitaryScatter = true` or `config.useComplementaryDiffuser = true`. Uses 16-line scalar Householder (`out[idx] - (2.0 / 16.0) * sum`), raw ±1 sign tables (`kInputSign`, `kSideSign`), and `FloorToInt` integer delay lengths for the 4 Schroeder input diffusers and 5 early reflection taps.
  - `Source/DSP/NearField.h:100-103, 287`: Uses raw signed coupling table `kShare` and scalar 3×3 Householder reflection (`back[i] - 2.0 / kWays * sum`) in the bellows box loop (delay taps use `InterpolateBSpline3`).
- **Class 5 — Verification gaps**:
  - `Tests/EngineTests.cpp:1089-1134` (`EveryKeySounds`) only tests A0..C8 minimum RMS (`> -60 dBFS`), C3..C8 pitch (`±10 cents`), and sub-octave suppression (`< -20 dB`) on Default — no neighbor continuity across splits, `kHighestReed`, `MakeChamber` steps, or builds.
  - `Tools/RespiraKeyboardSurvey.cpp:280-294, 380-393` computes chromatic neighbor-median standout jumps, but is **not** wired to `add_test` (`CMakeLists.txt:129-131`).
  - `Tests/TouchTests.cpp:179-263` tests only discrete velocities (`1, 8, 16, 20, 115, 127`) and a 3-point manual speed test (`0.045 / 0.11 / 0.040`), skipping the `0.095`/`0.115` shaping thresholds.
  - Unregistered/excluded: `ProbeReed`, `CompareHarmonics`, `CompareAttacks`, `CompareBandoneon`, `RespiraKeyboardSurvey` (`CMakeLists.txt:103-138`); `Tools/promo/SongRender.cpp` excluded from CMake.
- **Recommended starting points**: Wire & run `RespiraKeyboardSurvey` across **all builds & registers** first; decouple `bassGain`/`trebleGain` from `NearField`'s internal `way[0..2]` state (apply trims outside the shared FDN, or feed unscaled physical energy and split box outputs cleanly); test `useParaunitaryScatter = true` & `useComplementaryDiffuser = true` after advancing `ProtocodusDSP` (with RT60/spectral A/B); replace discrete `MakeChamber` loop/floor steps if audible in the survey.

---

### 4.2 `virtual-instrument-maremba` (Tier A-2)
- **`External/ProtocodusDSP`**: `bf28784a869310290c7920f3bb565120d43a8f24` (no `SignBalance.h`, no `ParaunitaryScatter.h` enabled).
- **Class 1 — Hard step functions / abrupt piecewise boundaries**:
  - `Source/DSP/MarembaVoice.cpp:102-109` (`GetMembraneVoicing`): Balafon mirliton count drops abruptly to `0` at `noteNumber >= 84` (`noteNumber >= 84 ? 0 : ((noteNumber * 7) % 5) < 2 ? 2 : 3`) and toggles discontinuously between `2` and `3` per semitone.
  - `Source/DSP/KalimbaBody.h:43-51` (`KalimbaTineSide`) & `Source/DSP/SympatheticMesh.h:292-304` (`kTineNoteSlots`): Chromatic notes snap to nearest of 17 C-major tines (`kNotes[17]`, ties picking lowest index), causing stereo/bridge-position jumps between adjacent semitones (e.g., MIDI `71` → slot `11` `+0.375` vs MIDI `72` → slot `4` `-0.5`).
  - `Source/DSP/CaptureGeometry.h:54-68, 79-82` (`CaptureSourcePosition`, `HaloSourceNote`): `CaptureSourcePosition` clamps `midiNote` to `[36, 96]`; `HaloSourceNote` quantizes sympathetic receivers into 12-note octave buckets (`36 + 12 * ((note - 36) / 12) + 5`), jumping spatial position at every C boundary (`48, 60, 72, 84`) and isolating `96`.
  - `Source/DSP/MarembaVoice.cpp:580` (`TuneOnResonator`): Hard Hann window length step `1.0 s → 0.3 s` at `target < kTwoPiD * 130.8` (`~130.8 Hz`).
  - `Source/DSP/MarembaVoice.cpp:1233-1238`: Cavity-to-bar coupling snaps to the single nearest symmetric bar mode index (`for (int m = 0; m < mNumModes; m += 2)`), switching `mCavityBarIndex[i]` discretely with note or `resonatorTuneCents`.
  - C0 / slope kinks: `MarembaVoice.cpp:129-132` (`MembraneFormantScale`), `1270-1273` (`mMembraneGapScale`), `1448-1449` (`register_`), `MarimbaModel.h:220-223` (`TubeRadius`) at `C4` (`261.625565 Hz`, e.g. `Pow(ratio, ratio > 1.0 ? 0.43 : 0.06)`); `MarembaVoice.cpp:913-916` (`ImperialRosewood` `bassCord` corners at MIDI `36`/`48`); `MarembaVoice.cpp:757-758` (`voicedDecay` 7:1 slope change at `decayControl == 1.0` for `mTine`); `MarembaVoice.cpp:979-980` (`kUpperBendingRadiationGain` step for `m >= 2`); `KalimbaBody.h:120-121` (`KalimbaHoleCover` `Max(added, gap * ...)` corner).
  - `Tests/generate_bar_modes.py:131-148, 165-171`: `rosewood_targets(midi)` switches piecewise at `<= 56` (`1:4:10`), `<= 78` (`1:4`), `> 78` (`None`); `balafon` switches length exponent at `622.25 Hz` (`0.17` vs `0.5`) and randomizes `balafon_first_overtone` per 3-semitone anchor via `sha256`.
- **Class 2 — Model-variant / size scaling cliffs**:
  - `Source/DSP/KalimbaBody.h:26-37` (`MinimumTineGeometryFrequency`, `GetTineGeometry`), `Source/DSP/KalimbaModes.h:125-126` (`GetKalimbaMount`), `Source/DSP/KalimbaMountShapes.h:155-156` (`GetKalimbaMountShape`): `GetTineGeometry` clamps tine length to `[0.015, 0.14] m` (`[20, 20000] Hz`), whereas `GetKalimbaMount` and `GetKalimbaMountShape` clamp `hz` to `[130.8128, 880.0]` (`C3..A5`), freezing mount mode ratios/shapes outside `C3..A5` while tine length/mass keep varying.
  - `Source/DSP/BarModes.h:246-258`: At ImperialRosewood's `<= 78` boundary (`MIDI 78 → 81`), `ratio[1]` drops `3.643 → 3.082` and `ratio[2]` drops `7.238 → 6.100`.
  - `Source/DSP/MarembaVoice.cpp:1226`: `Max(1.5, InSituResonatorQ(...) * ...)` hard Q floor of `1.5` in upper treble.
- **Class 3 — Multi-mic cancellation & shared drive coupling**:
  - Clean on shared drive: `MarembaEngine::StemTrimsFor` (`Source/DSP/MarembaEngine.cpp:318-322, 1045`) applies `mStemTrim` post-capture strictly to direct stem outputs (`frame[k + 2]`).
  - `CaptureScene::Mix` (`Source/DSP/CaptureScene.h:217-218`) adds `piezo * .707f * piezoGain` symmetrically into `dryL`/`dryR` alongside binaural HRTF-filtered `closeL`/`closeR`; `MainPickupAlignment::SetSampleRate` (`Source/DSP/MainPickupAlignment.h:36-38`) delays mono piezo to `CloseHeadCentre()`, not per-ear arrival/HRTF phase. `KalimbaBody::Process` (`Source/DSP/KalimbaBody.h:296-297`) emits inverted hole phase `emitted[1] = -(...)` vs board `emitted[0]` into binaural paths (check whether physical dipole radiation or unintended inversion).
- **Class 4 — Diffuse ray polarities, scalar FDNs & sample-rate invariance**:
  - `Source/DSP/AcousticRoom.h:328-367` (`FeedbackNetwork`): Raw scalar 3×3 Householder per 3-line group + unscaled scalar 4-point Hadamard (`0.5` folded into `FitAbsorption` at line 453), raw alternating `kLoopDiffuserCoefficients` (`{.31f, -.33f, .35f, -.30f, ...}` at lines 469-470), fixed injection/readout polarities (`v[3..5]+=x`, `left = v[3]+x`, `right = v[8]-x`), optional `CayleyScatter<6, float>`.
  - `Source/DSP/RoomCapture.h:565-577` (`ProcessTail`): Sums two `FeedbackNetwork` branches with `fieldReadout = .70710678f`.
  - `Source/DSP/RoomAlgorithms.h:20-24, 67, 109-174` (`RoomDelay`, `ChamberRoom`, `HallRoom`): `ChamberRoom` leaves fractional timing off (integer-rounded `FeedbackNetwork::Samples`, `AcousticRoom.h:420-422`); `HallRoom` uses `ComplementaryLattice<10>` input into an 8-delay tank with integer-truncated `static_cast<int>(rate * seconds)`, raw `.55f` cross-feedback, and fixed tap sign vector.
- **Class 5 — Verification gaps**:
  - `Tests/BarModesTest.cpp:37-61` checks modal table `ratio` jumps at `0.25`-semitone steps, **exempting Balafon** (`model != 2`) from monotonic `lengthM`/`massKg` checks (lines 53-55). `Tests/ExtremeRangeTest.cpp:9` explicitly skips equal timbre/level checks. No whole-engine chromatic audio test guards Balafon `GetMembraneVoicing`, `KalimbaTineSide` stereo jumps, or `HaloSourceNote` octave buckets.
  - `Tests/SoftVelocityTest.cpp:20, 183-186` tests only 7 coarse velocities (`{1, 8, 16, 32, 64, 96, 127}`) on 3 notes per model.
  - Excluded from `CMakeLists.txt`/CTest: `Tools/CpuEquivalenceRender.cpp`, `Tools/CpuSparseRestrikeEquivalence.cpp`, `Tools/OptimizationRender.cpp`, `Tools/Demos/Showcase/render_showcase.cpp`, `Tools/Demos/Baselines/touch-5438b10-maremba_renderer.cpp`, and `Tools/Demos/{performance_review,render_limiter_comparison,render_physics_review,render_realism_review,render_tone_review}.cpp`.
- **Recommended starting points**: Build a whole-engine chromatic survey across **every** model (`Rosewood`, `Balafon`, `Kalimba`, etc.) measuring level, spectral centroid, stereo pan, and decay jumps; smooth `HaloSourceNote` and `KalimbaTineSide` spatial positions (continuous interpolation rather than snapping); investigate the `MIDI 78→81` `BarModes.h` overtone drop & `GetMembraneVoicing` cutoff at `84`; evaluate whether `HallRoom`/`ChamberRoom` benefit from `ProtocodusDSP` `ParaunitaryScatter` + `SignBalance` + fractional delays (with A/B room-quality probe).

---

### 4.3 `virtual-instrument-electry` (Tier A-3)
- **`External/ProtocodusDSP`**: `00d27c915de5cdeb4552c76298af77cb8839375d` (latest!).
- **Class 1 — Hard step functions / abrupt piecewise boundaries**:
  - `Source/DSP/StratString.cpp:479-489` (`designLoss`): `if (!spec->wound && fundamental > 2.0 * spec->openHz)` applies `excessScale` only to plain strings (`G3/B3/E4`) above fret 12 (C0 derivative corner; wound `E2/A2/D3` skip it).
  - `Source/DSP/StratString.cpp:277-286, 1200-1201, 1239` & `Source/DSP/StratPerformer.cpp:1156-1179, 1462, 2997-3095`: Discrete `spec->wound` branching (`0..2` vs `3..5`) for `pickLossRemaining`, palm damper geometry/resistance, chug brace/release cushion, and wrap scrape; `StratPerformer.cpp:2966` switches pinch reference bounds at `frets = 21`; `StratEngine.cpp:788-790, 803-805` switches fret obstacle/coil gap formula at `fret >= gapSetFret` (`21`) and `fret > 0.0`.
- **Class 2 — Model-variant / size scaling cliffs**:
  - `Guitar::strat` and `Guitar::tele` (`StratEngine.cpp:20-40, 1096`) share `scaleMetres = 0.6477`, `10-46` strings, and `StratBody`; `StratEngine::setArm` (`738-739`) clamps positive pull-up arm to `0.0` on Tele (intentional fixed bridge). No short-scale/baritone cliff exists.
- **Class 3 — Multi-mic cancellation & shared drive coupling**:
  - Clean: `StratBody` couples at `fretPort` (`StratEngine.cpp:989`) independent of `StratCircuit` and `StratAmp`. Parallel pickup combinations create intentional comb notches (`StratCircuit.cpp:70-120`); `AmpStage` (`AmpStage.h:1383, 1508`) handles `monoSingleMic`.
- **Class 4 — Diffuse ray polarities, scalar FDNs & sample-rate invariance**:
  - **Highest-leverage single-line check in `electry`**: `StratAmp.cpp:89` (`config.useCaptureRoom = true`) and `StratPerformer.h:423` (`AmpStage::RoomSend micRoom`) use `reverbs::DiffuseRoomSized<Capacity>` (`AmpStage.h:313-340, 941, 996`). `AmpStage::StudioRoom()` (`AmpStage.h:313-327`) leaves `useParaunitaryScatter` at `DiffuseRoomConfig`'s default **`false`** (`Room.h:1453`), running a 16-line scalar Householder FDN with hardcoded `kInputSign` (`{1, 1, -1, -1, ...}`, `Room.h:1480-1482`). Neither `AmpStage` nor `Source/DSP/` uses `SignBalance.h`.
- **Class 5 — Verification gaps**:
  - **Zero chromatic neighbor key/fret uniformity test or `*KeyboardSurvey`/`*Evenness` executable exists.** `Tools/StratLevels.cpp` (`CMakeLists.txt:177-178`, lines `77-92`) checks only 12 sparse events (`note = 40..76` step 4 + 8 chords). `ElectryRenderStrat` (`CMakeLists.txt:131`) has no `add_test`.
- **Recommended starting points**: Write a chromatic per-string fret `0..21/22` survey (both `strat` and `tele`, all 5 pickup positions, clean + driven); inspect fret-12 `excessScale` and fret-21 transitions; A/B-test `useParaunitaryScatter = true` in `AmpStage::StudioRoom()` (checking Modern412/chug/room benchmarks and CPU budget — remember Keyra's pitfall: verify pole/RT60/H2-H1 neutrality before enabling!).

---

### 4.4 `virtual-instrument-acukoto` (Tier B-1)
- **`External/ProtocodusDSP`**: Index pins `f761693`, **local checkout dirty at `58bc6e2`**.
- **Class 1**:
  - `Source/DSP/AcukotoEngine.cpp:4165, 4168, 5053`: Hard step between open/oshide (`extensionKey < 0`) and moved-ji extension keys (`extensionKey >= 0`): disables `axialSpeakingWaves` for `extensionKey >= 0`, switches `measuredOn` abruptly between `voice.length` and `rings.pitch.length`, and `tune(..., false)` (`3974`) skips bend reflection-lead solves.
  - `Source/DSP/AcukotoKeyTouches.h:20-56` + `AcukotoEngine.cpp:5108`: Discrete per-key `keyTouch` multipliers (`0.563f` to `2.837f`, fitted at velocity `0.7`) create up to ~2–3× force jumps across adjacent chromatic keys! Investigate whether these compensate a real physical unevenness (like Keyra's `keyAttackPullRatios` masking `micTube` nulls!) that should be fixed at the source.
- **Class 2**: `kotoHirajoshi` / `kotoHankumoijoshi` (`AcukotoPresets.h:223-235`) share the `1.83 m` `kotoBody` and `silk` strings (`D3..A5`). Synthetic moved-ji extension keys up to C8 (`AcukotoEngine.cpp:3762-3765`, ~4–5 cm speaking length) clamp `speakLen` (`4165`), disable `axialSpeakingWaves` (`4168`), hit `line < 8.0` fallback (`3937-3945`), and saturate loop gain at `std::min(..., 0.9999)` (`3699-3700`).
- **Class 3**: Clean (`ModalBank` + `solveTransposed` at `3837, 6350-6359`; pre-capsule room feed `6399`; symmetric ORTF mics `3575-3594, 6420-6421`).
- **Class 4**: Uses `LongCaptureRoom` (`AcukotoEngine.cpp:28, 3432`, `ParaunitaryScatter` on + `Hadamard8`). Missing `SignBalance.h`.
- **Class 5**: `AcukotoKeyboardSurvey` (`Tools/KeyboardSurvey.cpp`, `CMakeLists.txt:101-102`) is built **but NOT wired to `add_test`** (`CMakeLists.txt:206` only runs `AcukotoLevels --check` at velocity `0.7`).
- **Recommended starting points**: Reconcile `External/ProtocodusDSP` checkout; run `AcukotoKeyboardSurvey` across velocities `0.2..1.0` and through the `extensionKey == -1 → 0` boundary; investigate why `AcukotoKeyTouches.h` needs a 5× range (`0.563..2.837`) — classic symptom of an underlying per-key modal/capture quirk.

---

### 4.5 `virtual-instrument-acustra` (Tier B-2)
- **`External/ProtocodusDSP`**: Index pins `f761693`, **local checkout dirty at `58bc6e2`**.
- **Class 1**:
  - `Source/DSP/AcustraEngine.cpp:5175-5178` (`initialisePluck`, `effectivePluckLength`): `Finger && stringIndex >= 3 && soundingLength < highRegisterLength` causes an abrupt D3 (`2`) → G3 (`3`) step and fret-4 slope corner.
  - `Source/DSP/AcustraEngine.cpp:6093-6105` (`contactGrip`): Hard step `!voice.strumming && stringIndex >= 4` (`finiteGrip(100.0f)` on B3/E4 vs continuous `smooth(...)` on E2..G3), and `Pick` branch `stringIndex < 4 ? 1.0f : smooth(...)`.
  - `Source/DSP/AcustraEngine.cpp:4447, 4473-4491, 6252, 9464, 9589, 9610`: Physical `wound = stringIndex <= 3` split.
  - `Source/DSP/AcustraEngine.cpp:3741, 3786` (`buildBodyConfiguration`): Sharp rectangular `[300.0f, 3000.0f)` Hz gate for `typicalRadiation` / `radiationPowerConservation`.
  - `Source/DSP/AcustraEngine.cpp:3579-3582, 3607-3608`: Discrete cutoffs at `lowBodyGroupUpperHz` (`150.0f`) and `morph.t1UpperHz`.
- **Class 2**: Clean (`Parlor`, `Auditorium`, `Dreadnought`, `Jumbo` share `0.648 m` scale, clamp `[45 Hz, 0.46*fs]`).
- **Class 3**: Sympathetic/body coupling is clean (`bridgeLoad_`, independent of `CaptureFilter`/`piezoMix_`). `locateMidBand` (`3909-3950`) searches `summedMicrophoneMagnitude` (`3906`) for cancellation holes and inserts a compensating EQ peak (`10603`); `Tests/BodyShapeTests.cpp:1320` notes the remaining near-field C#5 antiresonance (g21's 515/589 Hz pair). `10654` aliases `output.upper = output.right`.
- **Class 4**: Uses `MultirateCaptureRoom` (`ParaunitaryScatter<kLineCount, 3>` on + `Hadamard8`). Missing `SignBalance.h` (`AcousticCaptureRoom` uses fixed alternating signs `((line >> 1u) & 1u) == 0u ? 1.0f : -1.0f`).
- **Class 5**: `Tests/BodyShapeTests.cpp:1326-1396` tests E2..C6 **only** on `steel Dreadnought` Finger (other shapes, woods, Pick/Thumb, Piezo/MonoMic untested). `CMakeLists.txt:881-885` runs `Tools/MeasureNoteEvenness.py --self-test` only. Six `Tools/` probes lack CMake targets; `AcustraRenderRealismQuickWins` (`CMakeLists.txt:1185`) has no `add_test`.

---

### 4.6 `virtual-instrument-aculele` (Tier B-3)
- **`External/ProtocodusDSP`**: Index pins `f761693`, **local checkout dirty at `58bc6e2`**.
- **Class 1**:
  - `Source/DSP/AculeleEngine.cpp:6452-6455` (`initialisePluck`): Fret-4 slope corner (`highRegisterFretPivot`) + `knee` at `0.36f` (`6474-6481`).
  - `Source/DSP/AculeleEngine.cpp:820-830, 798-800` (`stringConstruction`): Hard C4 Nylon→Fluorocarbon swap (`stringIndex == 1`) and Low-G swap (`stringIndex == 0`).
  - `Source/DSP/AculeleEngine.cpp:675-679, 1094-1102`: Cutoffs at `150.0f` and `morph.t1UpperHz`; `4415, 4578`: rectangular `[1000, 4400)` Hz window.
- **Class 2**: `Soprano`/`Concert`/`Tenor` (`0.3461/0.3759/0.4318 m`); `ukuleleStringLoss` (`952-954`) clamps `B` to `[0, 0.004f]`. `scalePlateBridgeResidues` (`1062-1082`) pins uniform `1/A_p` scaling to avoid a 638 Hz rocking spike; `constructionLoudnessCell` (`1008-1012`) hardcodes guitar `Dreadnought` reference cell (compensated by `LevelMatchData.h`).
- **Class 3**: Clean (`bridgeLoad_`, `studioSpatialObservation = false`, independent L/R/mono capture).
- **Class 4**: Uses `AcousticCaptureRoom` (`ParaunitaryScatter` on + `Hadamard8`). Missing `SignBalance.h`.
- **Class 5**: `AculeleEvenness`, `AculeleNoteSurvey`, `AculeleBodyModes`, `AculeleProbe` (`CMakeLists.txt:81-101`) are built **but NOT wired to `add_test`** (`CMakeLists.txt:312-320` only checks `AculeleLevels`, `AculeleBridgeMobility`, `AculeleRadiation`).

---

### 4.7 `virtual-instrument-aculyre` (Tier B-4)
- **`External/ProtocodusDSP`**: Index pins `f761693`, **local checkout dirty at `58bc6e2`**.
- **Class 1**:
  - `Source/DSP/AculyreEngine.cpp:2182-2222`: Discrete `wound = spec.coreDiameter > 0.0` split; `stringAxialLoss` (`2192-2195`) assigns `kWoundSteelAxialLoss` even to `lyreHarpNylon`'s copper-wrapped nylon core.
  - `Source/DSP/AculyreEngine.cpp:2320-2332`: Extension keys below lowest / above highest string drop to `designPitch(..., false, ...)` / `tune(..., false)`.
  - `Source/DSP/AculyreEngine.cpp:3292-3303`: Discrete per-string `leverTouch[at]` array (`AculyrePresets.h:274, 281, 288`).
- **Class 2**: Clean (`lyreHarpSteel`, `lyreHarpNylon`, `gutLyre` with 114 MPa / 30 N slanted-yoke scaling).
- **Class 3**: Clean (`ModalBank` sympathetic coupling; `studioMics` and `piezo` applied post-room).
- **Class 4**: Uses `LongCaptureRoom` (`ParaunitaryScatter` on + `Hadamard8`). Missing `SignBalance.h`.
- **Class 5**: `Aculyre.Keyboard0/1/2` (`CMakeLists.txt:195-199`) runs `Tools/SurveyKeyboard.cpp` **but only asserts finiteness and `attack > 1.0e-20`** (`SurveyKeyboard.cpp:109-111`). `Tools/analyze_keyboard_survey.py`, `MeasureAculyreDesign`, `AculyreCpuProbe` have no `add_test`.

---

### 4.8 Separate Shared-Lib Static-Analyzer Finding
During Keyra `3.5.2d1`'s Jukebox SDK `local45` build (`clang` static analyzer), one unrelated warning appeared in `dsp-shared-lib`:
- `Source/ProtocodusDSP/Physics/HertzContact.h:507:64`: `warning: 1st function call argument is an uninitialized value [core.CallAndMessage]` inside `const double yFree = (freeStringDisp != nullptr && math::IsFinite(freeStringDisp[j]))`. Inspect callers/guards in `dsp-shared-lib` separately when advancing pins.

---

## 5. Step-by-Step Execution Playbook for the Investigating LLM

Work **one repo at a time** in priority order (`respira` → `maremba` → `electry` → `acukoto` → `acustra` → `aculele` → `aculyre`).

### Phase 1 — Baseline Measurement (Zero DSP Edits)
1. Check `git status`, `git -C External/ProtocodusDSP rev-parse HEAD`, and `git -C External/ProtocodusDSP status -s`. Reconcile dirty submodules first.
2. Build and run **every** existing survey/evenness/probe binary (including targets excluded from default build / `add_test`).
3. Sweep **all** model variants/builds, **all** mics/pickups (solo and default blend), **full chromatic range**, and **soft-to-hard velocities** (e.g., `pp`, `mf`, `ff` plus fine ramp across any threshold). Log neighbor-to-neighbor jumps in:
   - sustained RMS / loudness (dB),
   - attack crest / early-to-body ratio (dB),
   - release-ring / damper decay (dB and dB/s),
   - spectral centroid (octaves / Hz),
   - L/R stereo balance / pan (dB).
4. Rank the worst outliers and map each one to an exact `file:line` from Section 4 (or newly discovered root cause).

### Phase 2 — Systemic Physical Root-Cause Fixes
1. Fix **only** the root physical/algorithmic cause (smooth ramps across boundaries, physically grounded variant floors/scaling, decoupled resonator/box drive, `SignBalance` / `ParaunitaryScatter` where A/B-proven neutral/better).
2. **Preserve invariants**: If runtime voicing or drive changes, update the matching calibration tool (`*Levels.cpp` / Python generator) and regenerate tables in the same pass.
3. **A/B-ablate** every FDN/diffuser change (remember Keyra's HF soundboard `ParaunitaryScatter<4,2>` regression!). Never merge an FDN swap without comparing RT60, broadband gain norm, HF partial ratios, and CPU budget against the repo's reference benchmark.

### Phase 3 — Verification & Prevention Gates
1. **Wire existing survey tools** into `add_test` (or add compact chromatic/variant/pickup regression guards modelled on Keyra's `Tests/piano_model_tests.cpp:4632-4670`) with tight physical bounds that fail if an outlier regresses or moves elsewhere.
2. Run full **CTest** (unit, audio/levels, perf), **benchmark suites**, and **all-variant chromatic sweeps**.
3. Run the **8-way freestanding `-fno-builtin` symbol gate** (`arm64` + `x86_64` × default SIMD + `-DPROTOCODUSDSP_SCALAR_LANES`, `-fno-exceptions -fno-rtti -Wall -Wextra -Werror -Wglobal-constructors -Wexit-time-destructors`), checking `nm -u` and `objdump -dr -C` relocations against the forbidden list in `dsp-verification-checklist/SKILL.md`.
4. Confirm zero `alignas(16/32/64)` regressions on Rack-eligible heap types and clean `ASan + UBSan + float-cast-overflow` if available.

### Phase 4 — Cross-Model Review, Push & Rack Sync
1. Save `git diff` and invoke Claude CLI Opus review (`/Users/vojta/.local/bin/claude`) adversarially checking physical correctness, unintended side effects, runtime/calibration parity, and test integrity. Resolve every HIGH and valid MED finding and re-verify.
2. Bump instrument version (if audible behavior changed), add a concise changelog entry under `## Version history` (never touch auto-generated demo blocks), commit cleanly, and `git push origin main`.
3. In `/Users/vojta/Dev/reason-rack-extension`, sync with:
   ```bash
   python3 Tools/sync_instruments.py <Device>=origin/main --stage d
   ```
   (never edit `verified` by hand), build/install locally to Reason Recon for owner ear check when requested, and report before/after metrics clearly.
