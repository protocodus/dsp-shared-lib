#!/usr/bin/env python3
"""ProtocodusDSP.FreestandingSymbols: verify compiled DSP objects stay
freestanding (-fno-builtin -fno-exceptions -fno-rtti) with zero libm calls,
zero 128-bit/complex compiler-rt helpers, zero __cxa_guard_acquire static-local
guards, and zero load-time global initializers (__mod_init_func / .init_array).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile


# Exact libm names (with optional f/l suffix and optional leading underscores,
# plus Mach-O/glibc stret/exp10 variants and ELF @GLIBC symbol versions).
LIBM_STEMS = (
    "sin", "cos", "tan",
    "asin", "acos", "atan", "atan2",
    "sinh", "cosh", "tanh",
    "asinh", "acosh", "atanh",
    "exp", "exp2", "expm1", "exp10",
    "log", "log2", "log10", "log1p",
    "pow", "sqrt", "cbrt", "hypot",
    "erf", "erfc", "tgamma", "lgamma",
    "fabs", "fmax", "fmin", "fma", "fdim",
    "floor", "ceil", "round", "lround", "llround",
    "rint", "nearbyint", "lrint", "llrint",
    "trunc", "fmod", "remainder", "modf",
    "copysign", "ldexp", "frexp", "scalbn", "scalbln", "sincos",
)

FORBIDDEN_SYMBOL_RE = re.compile(
    r"^(?:"
    r"_{0,3}(?:" + "|".join(LIBM_STEMS) + r")[fl]?"
    r"|___?sincosf?_stret"
    r"|___?exp10f?"
    r"|_*u?(?:div|mod)ti3"
    r"|_{2,3}multi3"
    r"|_{2,3}powi[ds]f2"
    r"|_{2,3}fix(?:uns)?dfti"
    r"|_{2,3}float(?:un)?tidf"
    r"|_*(?:mul|div)[ds]c3"
    r"|___?cxa_guard_(?:acquire|release|abort)"
    r")(?:@.*)?$"
)

# Match relocation lines in GNU objdump / llvm-objdump output across Mach-O & ELF.
RELOC_LINE_RE = re.compile(
    r"(?:ARM64_RELOC_|X86_64_RELOC_|RELOC_|R_X86_64_|R_AARCH64_|R_ARM_|R_386_)"
)


def run_cmd(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, text=True, errors="replace", capture_output=True)


def is_clang(cxx: str) -> bool:
    res = run_cmd([cxx, "--version"])
    out = (res.stdout or "") + (res.stderr or "")
    return "clang" in out.lower()


def extract_nm_symbol(line: str) -> str | None:
    stripped = line.strip()
    if not stripped:
        return None
    parts = stripped.split()
    # `nm -u` prints either "                 U _foo" or "_foo" (Apple nm -u)
    return parts[-1]


def check_nm_undefined(obj: pathlib.Path) -> list[str]:
    nm = shutil.which("nm")
    if not nm:
        return ["required tool 'nm' not found in PATH"]
    res = run_cmd([nm, "-u", str(obj)])
    if res.returncode != 0:
        return [f"nm -u failed ({res.returncode}): {res.stderr.strip()}"]
    violations: list[str] = []
    for line in res.stdout.splitlines():
        sym = extract_nm_symbol(line)
        if sym and FORBIDDEN_SYMBOL_RE.match(sym):
            violations.append(f"nm -u forbidden symbol: {sym}")
    return violations


def check_objdump_relocations(obj: pathlib.Path) -> list[str]:
    objdump = shutil.which("objdump") or shutil.which("llvm-objdump")
    if not objdump:
        return ["required tool 'objdump' (or 'llvm-objdump') not found in PATH"]
    res = run_cmd([objdump, "-dr", "-C", str(obj)])
    if res.returncode != 0:
        return [f"{objdump} -dr -C failed ({res.returncode}): {res.stderr.strip()}"]
    violations: list[str] = []
    for line in res.stdout.splitlines():
        if not RELOC_LINE_RE.search(line):
            continue
        # Extract candidate symbol tokens from the relocation target portion
        # e.g. "0000000000000018:  ARM64_RELOC_BRANCH26	_sin"
        # or   "  1c: R_X86_64_PLT32	sin-0x4"
        parts = line.split()
        if not parts:
            continue
        target = parts[-1]
        # Strip addends like "-0x4" or "+0x0"
        target_sym = re.split(r"[+-]0x[0-9a-fA-F]+$", target)[0]
        if target_sym and FORBIDDEN_SYMBOL_RE.match(target_sym):
            violations.append(f"objdump relocation forbidden symbol: {line.strip()}")
    return violations


def check_load_time_initializers(obj: pathlib.Path) -> list[str]:
    violations: list[str] = []
    if sys.platform == "darwin":
        otool = shutil.which("otool")
        if otool:
            res = run_cmd([otool, "-l", str(obj)])
            if res.returncode != 0:
                return [f"otool -l failed ({res.returncode}): {res.stderr.strip()}"]
            in_init_sect = False
            sect_name = ""
            for line in res.stdout.splitlines():
                s = line.strip()
                if s.startswith("sectname "):
                    sect_name = s.split(None, 1)[1].strip()
                    in_init_sect = sect_name in ("__mod_init_func", "__mod_term_func")
                elif in_init_sect and s.startswith("size "):
                    size_str = s.split(None, 1)[1].strip()
                    size_val = int(size_str, 0)
                    if size_val > 0:
                        violations.append(
                            f"non-empty load-time initializer section {sect_name} (size={size_str})"
                        )
                    in_init_sect = False
            return violations

    # ELF (Linux) or fallback via readelf / objdump -h
    readelf = shutil.which("readelf")
    if readelf:
        res = run_cmd([readelf, "-W", "-S", str(obj)])
        if res.returncode != 0:
            return [f"readelf -W -S failed ({res.returncode}): {res.stderr.strip()}"]
        for line in res.stdout.splitlines():
            m = re.search(
                r"\[\s*\d+\]\s+(\.(?:init_array|fini_array|ctors|dtors)(?:\.[^\s]*)?)\s+\S+\s+[0-9a-fA-F]+\s+[0-9a-fA-F]+\s+([0-9a-fA-F]+)",
                line,
            )
            if m:
                sec_name, hex_size = m.group(1), m.group(2)
                if int(hex_size, 16) > 0:
                    violations.append(
                        f"non-empty load-time initializer section {sec_name} (size=0x{hex_size})"
                    )
        return violations

    objdump = shutil.which("objdump") or shutil.which("llvm-objdump")
    if objdump:
        res = run_cmd([objdump, "-h", str(obj)])
        if res.returncode != 0:
            return [f"{objdump} -h failed ({res.returncode}): {res.stderr.strip()}"]
        for line in res.stdout.splitlines():
            m = re.search(
                r"(?<!\S)(__mod_init_func|__mod_term_func|\.(?:init_array|fini_array|ctors|dtors)(?:\.[^\s]*)?)\s+([0-9a-fA-F]+)",
                line,
            )
            if m:
                sec_name, hex_size = m.group(1), m.group(2)
                if int(hex_size, 16) > 0:
                    violations.append(
                        f"non-empty load-time initializer section {sec_name} (size=0x{hex_size})"
                    )
        return violations

    return ["no section inspection tool (otool / readelf / objdump) found in PATH"]


def generate_include_all(repo_root: pathlib.Path, out_dir: pathlib.Path) -> None:
    source_root = repo_root / "Source"
    dsp_root = source_root / "ProtocodusDSP"
    headers = sorted(p.relative_to(source_root).as_posix() for p in dsp_root.rglob("*.h"))
    content = "#pragma once\n" + "".join(f'#include "{h}"\n' for h in headers)
    (out_dir / "IncludeAll.h").write_text(content, encoding="utf-8")


def main() -> int:
    default_root = pathlib.Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=pathlib.Path, default=default_root)
    parser.add_argument(
        "--source",
        type=pathlib.Path,
        default=None,
        help="C++ translation unit to compile and audit (default: Tests/FreestandingGate.cpp)",
    )
    parser.add_argument(
        "--include-dir",
        action="append",
        type=pathlib.Path,
        default=[],
        help="Additional include directories (repeatable)",
    )
    parser.add_argument(
        "--cxx",
        default=None,
        help="C++ compiler executable (default: clang++ if found, else c++)",
    )
    parser.add_argument(
        "--objects",
        nargs="+",
        type=pathlib.Path,
        default=None,
        help="Audit existing object files instead of recompiling --source",
    )
    parser.add_argument(
        "--load-time-only",
        action="store_true",
        help="Only check load-time initializer sections (used with --objects)",
    )
    args = parser.parse_args()

    if args.load_time_only and not args.objects:
        parser.error("--load-time-only requires --objects")

    if args.objects:
        all_ok = True
        for obj_path in args.objects:
            obj = obj_path.resolve()
            if not obj.is_file():
                print(f"FAIL [{obj.name}]: object file not found: {obj}", file=sys.stderr)
                all_ok = False
                continue
            violations: list[str] = []
            if not args.load_time_only:
                violations.extend(check_nm_undefined(obj))
                violations.extend(check_objdump_relocations(obj))
            violations.extend(check_load_time_initializers(obj))
            if violations:
                lines = [f"FAIL [{obj.name}]:"] + [f"  - {v}" for v in violations]
                print("\n".join(lines), file=sys.stderr)
                all_ok = False
            else:
                print(f"PASS [{obj.name}]: clean")
        return 0 if all_ok else 1

    repo_root = args.repo_root.resolve()
    source_file = (args.source or (repo_root / "Tests" / "FreestandingGate.cpp")).resolve()
    if not source_file.is_file():
        print(f"FAIL: source file not found: {source_file}", file=sys.stderr)
        return 1

    cxx = args.cxx or shutil.which("clang++") or shutil.which("c++")
    if not cxx:
        print("FAIL: no C++ compiler found", file=sys.stderr)
        return 1

    clang = is_clang(cxx)

    include_dirs: list[pathlib.Path] = [repo_root / "Source"]
    for d in args.include_dir:
        if d not in include_dirs:
            include_dirs.append(d)

    arches: list[str | None]
    if sys.platform == "darwin" and clang:
        arches = ["arm64", "x86_64"]
    else:
        arches = [None]

    lane_modes = [
        ("vector", []),
        ("scalar-lanes", ["-DPROTOCODUSDSP_SCALAR_LANES"]),
    ]

    base_flags = [
        "-std=c++17",
        "-O2",
        "-fno-builtin",
        "-fno-math-errno",
        "-fno-exceptions",
        "-fno-rtti",
        "-Wall",
        "-Wextra",
        "-Werror",
    ]
    if clang:
        base_flags += ["-Wglobal-constructors", "-Wexit-time-destructors"]

    all_ok = True
    with tempfile.TemporaryDirectory(prefix="protocodusdsp_gate_") as tmp:
        tmp_dir = pathlib.Path(tmp)
        has_include_all = any((d / "IncludeAll.h").is_file() for d in include_dirs)
        if not has_include_all:
            generate_include_all(repo_root, tmp_dir)
            include_dirs.append(tmp_dir)

        inc_flags = [f"-I{d}" for d in include_dirs]

        jobs = [
            (arch if arch else "host", ["-arch", arch] if arch else [], lane_name, lane_flags)
            for arch in arches
            for lane_name, lane_flags in lane_modes
        ]

        def run_one(job: tuple[str, list[str], str, list[str]]) -> tuple[bool, str, str]:
            arch_label, arch_flags, lane_name, lane_flags = job
            obj = tmp_dir / f"gate_{arch_label}_{lane_name}.o"
            cmd = [cxx] + base_flags + arch_flags + lane_flags + inc_flags + [
                "-c", str(source_file), "-o", str(obj),
            ]
            res = run_cmd(cmd)
            if res.returncode != 0:
                err = (
                    f"FAIL [{arch_label} / {lane_name}]: compilation failed\n"
                    f"  cmd: {' '.join(cmd)}\n{res.stderr}"
                )
                return False, "", err

            violations: list[str] = []
            violations.extend(check_nm_undefined(obj))
            violations.extend(check_objdump_relocations(obj))
            violations.extend(check_load_time_initializers(obj))

            if violations:
                lines = [f"FAIL [{arch_label} / {lane_name}]:"] + [f"  - {v}" for v in violations]
                return False, "", "\n".join(lines) + "\n"

            msg = (
                f"PASS [{arch_label} / {lane_name}]: "
                "nm -u, objdump -dr -C, and initializer sections clean\n"
            )
            return True, msg, ""

        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            for ok, out, err in pool.map(run_one, jobs):
                if out:
                    sys.stdout.write(out)
                if err:
                    sys.stderr.write(err)
                if not ok:
                    all_ok = False

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
