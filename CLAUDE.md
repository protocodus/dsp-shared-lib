# Working conventions

This is Protocodus DSP, the library of neutral building blocks every
Protocodus instrument and effect shares (README: What belongs here). Its
public repository is `protocodus/dsp-shared-lib`; products mount it as the
pinned submodule `External/ProtocodusDSP`. Repository layout, naming, CI, versions and the `Docs/` taxonomy follow the
Protocodus portfolio standard kept in the project, not in this repository.

## Quick orientation for agents

- Start with `llms.txt` for a compact map of the headers, namespaces,
  presets, and hard real-time/Rack invariants.
- Read `Docs/CATALOG.md` for domain decision matrices, the 7-reverb comparison
  table, placement (`alignof <= 8` vs `std::make_unique`), latency, and
  copy-paste integration recipes.
- Keep `README.md` (`## In the library` -> `## Planned`) synchronized whenever a
  header is added, renamed, or removed (`ProtocodusDSP.Index` enforces 1:1
  coverage via `Tests/check_index.py`).

## What goes in, and what stays out

- A component belongs here when it computes something general and carries no
  instrument's voice: maths, filters, oversampling, FFTs, the output limiter,
  circuit and tube solvers, pickups, amps, speakers, microphones, rooms, the
  portfolio's test harnesses. Strings, bodies, pipes, reeds, performers,
  presets, controls, fitted tables and chip cores stay in their products.
- Model data that describes a real, general thing (a 12AX7, a speaker's
  Thiele-Small values, an amplifier's schematic) belongs here with its
  component. A value fitted to make one product sound right does not.
- One implementation per job. A replacement must be at least as accurate in
  its suite and at least as fast in `ProtocodusDSPBenchmark`; record the
  figures in the commit. Where an accurate and a cheaper form both earn a
  place, the cheaper one is named for what it gives up (`TanhFast`).
- Moving a component in from products: bring the best copy with its tests,
  switch every product that carries one (bit-identical output, or a version
  bump with the change in its Version history), then delete the copies.

## Code rules

- Header-only, C++17, JUCE-free. `Source/ProtocodusDSP/<Folder>/<Component>.h`,
  `namespace protocodus::dsp::<folder>` (`Dynamics/OutputStage.h` defines its
  symbols in `namespace protocodus::dsp::dynamics` and re-exports them via
  `using` in `namespace protocodus`); include by the path under
  `Source/`. Never name a header after a C library header (`Math.h`, `Complex.h`):
  a disk that ignores case would serve it for `<math.h>` if a folder were ever
  put on an include path.
- It compiles the way the Rack builds a device: `-fno-builtin
  -fno-exceptions -fno-rtti`, warnings as errors (`ProtocodusDSPCxx17`). Zero
  `<cmath>` or `<cstring>` across `Source/ProtocodusDSP/`: use `Math/Builtins.h`
  and `Math/FastMath.h`. No `memcpy` (a call under `-fno-builtin`): `MemCopy`
  and bit casts are in `Builtins.h`.
- Every namespace-scope constant is `constexpr`: the Rack refuses a global
  whose value is computed when the device loads
  (`ProtocodusDSP.NoLoadTimeGlobals`).
- No allocation, file I/O, locks or exceptions after `prepare`. Members are
  aligned as a double at most: the Rack's heap gives 8 bytes, and a member
  that asks for 16 faults on x86 there.
- Setup vs. audio thread: `Prepare(...)` and `Settle(...)` run at setup time
  only. `Reset()` must stay O(1) audio-thread safe via horizon/epoch tracking
  (keep O(N) physical clearing in `Clear()` for setup time; nonlinear tube/amp
  models save settled idle state during `Prepare()` via `SaveIdle()` and
  restore it in `Reset()` via `RestoreIdle()`). Every stateful class must be
  safe if `Set*()` is called before `Prepare()` and must re-enter
  `IsSilent() == true` after a pulse drains to silence.
- **Freestanding symbol gate (`-fno-builtin`)**: Never rely on `IncludeAll.cpp`
  alone (which instantiates zero templates). Verify compiled instantiated test
  objects on `arm64` and `x86_64` with `objdump -dr -C` and `nm -u` to assert
  zero libm (`_sin`, `_pow`, `_log10`, `_lround`, `_fabs`, etc.), zero
  compiler-rt 128-bit/complex helpers (`___divti3`, `___udivti3`, `___divdc3`,
  `___muldc3`), and zero `___cxa_guard_acquire` (Mach-O) / `__cxa_guard_acquire`
  (ELF) inside `protocodus::dsp::*`.
- **Compiler-guard & MSVC rule**: Every `__builtin_*` (including
  `__builtin_isgreater*`) must live inside `#if defined(__GNUC__) || defined(__clang__)`
  with a portable `#else` fallback; avoid untagged inner lambdas inside
  `target("avx2")` functions; grep new headers for misspelled `PROTOCODUSDSP_*`
  macros (`SCALAR_LANES`, `VECTOR_LANES`).
- **NaN / Inf / Clamp discipline**: `math::Clamp(NaN, lo, hi)` returns `NaN`,
  and `math::Max(acc, x)` propagates `NaN` when `x` is the *second* argument.
  Always sanitize/check `math::IsFinite(...)` before `Clamp`, `Max`
  accumulation, `Sqrt(a - b)` radicands, and `static_cast<int/size_t>(...)`
  index casts.
- **No silent spec-violating clamps**: Never hard-code arbitrary lower
  frequency clamps (e.g. `5.0 Hz`) in general filters; clamp only to
  physical/numerical stability bounds (`> 0` / `< 0.495 * fs`) or document
  caller-configured bounds.
- Tag every physical constant beside the code that uses it: **spec** (a
  maker's document or schematic), **reported** (a published measurement or
  fit, cited), **sibling** (a closely related part's documented value, with
  the reason it transfers) or **estimate** (an engineering judgement, with
  its reasoning). Never invent a number to make a difference audible.

## Tests

Every CTest test is `ProtocodusDSP.<Suite>` with exactly one tier label
(`unit`, `audio`, `perf`). Each folder of `Source/ProtocodusDSP` has a
primary suite, `Tests/<Folder>Tests.cpp` (with optional sub-suites such as
`Tests/AmpsPowerAmpTests.cpp` and `Tests/AmpsBassAmpTests.cpp` for parallel
CTest execution), registered by `protocodusdsp_suite()` in
`CMakeLists.txt`; it checks results against independent maths (the C
library, closed forms, published curves), never against the code's own
earlier output alone. Checks use `CHECK` from `Tests/Check.h`, which runs in
Release builds. A test is never loosened to get green: diagnose against the
baseline, and when a bound was wrong, fix it and say why beside it.
`ProtocodusDSP.Index` holds the README's "In the library" table to the
headers on disk: add a row with every new header.

New and modified headers and their `Tests/<Folder>Tests.cpp` suites must cover
the **Mandatory Adversarial Test Matrix** (see the shared
`dsp-verification-checklist` skill for the full 8-point pre-commit gate):

- `NaN` / `±Inf` / hot float bus (`+36 dBFS` / `1e20f`) injection followed by
  recovery to clean finite audio;
- Sample rates `8000` Hz and `192000` Hz, DAW block sizes `1`, `64`, `4096`,
  and `Set*()` called before `Prepare()`;
- `Reset()`-vs-fresh-instance bit-exact equivalence and post-pulse silence
  re-entry (`IsSilent() == true` after a pulse drains);
- Build and run under `-DPROTOCODUSDSP_ENABLE_SANITIZERS=ON` (ASan + UBSan +
  `float-cast-overflow`) AND `-DPROTOCODUSDSP_SCALAR_LANES`.

## Build and verify

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
ctest --test-dir build -L unit --output-on-failure
```

`-DPROTOCODUSDSP_ENABLE_SANITIZERS=ON` builds under ASan and UBSan.
`build/ProtocodusDSPBenchmark` times `Math/` against the C library.

## Versions and the products

`project(ProtocodusDSP VERSION X.Y.Z)` is the library's version, and the
README's Version history its ledger. Bump it with any change a product could
hear or build against differently. A product takes a change only by
advancing its pin and running its own suites; when its output moves, it
bumps its own version.
