#!/usr/bin/env python3
"""Writes or checks the tables in Source/ProtocodusDSP/Oscillators/Blep.h:
kFixedBlepTable, the band-limited step FixedPointSincStepBuffer renders level
steps with, and kBandlimitedStepResponse and kBandlimitedSlopeResidual, the
residuals BandlimitedTrack corrects edges with. With --check it compares the
tables with what it would write and fails on any difference:
ProtocodusDSP.BlepTable.

A sound chip's output is piecewise constant: a list of (time, level) steps.
A step at fractional time f, band-limited to the host rate, is the integral of
a band-limited impulse placed at f. The step buffer adds this table's taps to
a difference buffer and sums it, so each tap is what the band-limited step
gains over one sample: the impulse's integral over that sample, [j - 1, j].
Summing the impulse's point samples instead would differentiate with a
first difference and integrate with a running sum, which is not the inverse
of the continuous integral: the steps would come out with a 1/sinc(f/fs)
tilt, +0.6 dB at 10 kHz and +1.65 dB at 16 kHz at 48 kHz. The integral over
each sample is the band-limited step's exact first difference, so the sum
gives the band-limited step's samples and the response is flat.

The impulse is a Kaiser-windowed sinc with its cutoff at half the host rate
(fc = 0.5), spanning 2 * HALF_WIDTH samples. Integrated over a sample it
touches 2 * HALF_WIDTH + 1 taps at every phase only if its centre sits
CENTRE = HALF_WIDTH - 1 + f samples after the block's tap 0 (tap j covers
[j - 1, j]; the span then runs from f - 1 to 2 * HALF_WIDTH - 1 + f, inside
taps 0 to 32). The summed step's midpoint is therefore 15 + f samples after
tap 0. Its 32-sample window gives a transition band from about 0.4 to 0.6 of
the host rate: content above 0.6 x rate is removed by the window's stopband,
and what lies between 0.5 and 0.6 folds into 0.4 to 0.5 attenuated by the
transition (above 19.2 kHz at 48 kHz).

Each phase is scaled to sum to exactly 2**kFixedBlepUnitBits, so a step
integrates to its exact level with no drift however many steps are added: the
rounding remainder goes to the phase's largest tap. Every phase sums, before
rounding, to the impulse's whole integral, by which it is divided. Pure
standard-library Python (the Bessel function is its series, the integrals
Gauss-Legendre quadrature on the smooth pieces), so every machine writes the
same table.

BandlimitedTrack's tables are YouKnow's correctionTables() (YouKnowEngine.cpp,
1.4.16), computed the way it computes them so that YouKnow keeps its bits: a
Blackman-windowed sinc with cutoff 0.985 of Nyquist over -24..+24 samples at 64
points a sample (the window spans the whole table), integrated by the trapezoid
rule and divided by its total so the step ends at 1, then integrated again and
the ideal ramp max(t, 0) subtracted. The values are rounded to float, so a
last-bit difference in the platform's sin or cos could move one; the check
would say so.

  generate_blep_table.py --write <repository root>
  generate_blep_table.py --check <repository root>
"""
import argparse
import math
import os
import struct
import sys

HALF_WIDTH = 16          # kFixedBlepDelay: the taps either side of tap 16
TAPS = 2 * HALF_WIDTH + 1
WINDOW = HALF_WIDTH      # the impulse's half-span
CENTRE = HALF_WIDTH - 1  # the latest centre whose integrals stay within 33 taps
NODES = 24               # Gauss-Legendre points a piece: exact to the double
PHASE_BITS = 8
PHASES = 1 << PHASE_BITS
UNIT_BITS = 20
CUTOFF = 0.5             # of the host rate
BETA = 10.0              # Kaiser shape: about 100 dB stopband for this width


def bessel_i0(x):
    total, term, k = 1.0, 1.0, 1
    while True:
        term *= (x / (2.0 * k)) ** 2
        total += term
        if term < 1e-17 * total:
            return total
        k += 1


def impulse(t):
    """The continuous band-limited impulse at t samples from its centre."""
    if abs(t) >= WINDOW:
        return 0.0
    x = 2.0 * CUTOFF * t
    sinc = 1.0 if t == 0.0 else math.sin(math.pi * x) / (math.pi * x)
    window = bessel_i0(BETA * math.sqrt(1.0 - (t / WINDOW) ** 2)) / bessel_i0(BETA)
    return 2.0 * CUTOFF * sinc * window


def gauss_legendre(n):
    """Nodes and weights on [-1, 1], by Newton's method on P_n."""
    rule = []
    for i in range(1, n + 1):
        x = math.cos(math.pi * (i - 0.25) / (n + 0.5))
        for _ in range(100):
            p0, p1 = 1.0, x
            for k in range(2, n + 1):
                p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
            dp = n * (x * p1 - p0) / (x * x - 1.0)
            dx = p1 / dp
            x -= dx
            if abs(dx) < 1e-16:
                break
        rule.append((x, 2.0 / ((1.0 - x * x) * dp * dp)))
    return rule


RULE = gauss_legendre(NODES)


def integral(a, b):
    """The impulse's integral from a to b samples from its centre. The
    window is cut off at +-WINDOW, so the pieces are split there and at 0,
    where each is smooth."""
    a, b = max(a, -WINDOW), min(b, WINDOW)
    if a >= b:
        return 0.0
    cuts = [a] + ([0.0] if a < 0.0 < b else []) + [b]
    total = 0.0
    for lo, hi in zip(cuts, cuts[1:]):
        mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        total += half * sum(w * impulse(mid + half * x) for x, w in RULE)
    return total


def table():
    unit = 1 << UNIT_BITS
    whole = integral(-WINDOW, WINDOW)
    rows = []
    for phase in range(PHASES + 1):
        f = phase / PHASES
        # Tap j is the step's gain from sample base + j - 1 to base + j; the
        # impulse's centre is at base + CENTRE + f.
        values = [integral(j - 1 - CENTRE - f, j - CENTRE - f) for j in range(TAPS)]
        taps = [int(round(v / whole * unit)) for v in values]
        taps[max(range(TAPS), key=lambda j: abs(values[j]))] += unit - sum(taps)
        rows.append(taps)
    return rows


EDGE_HALF_WIDTH = 24     # kBandlimitedHalfWidth
EDGE_OVERSAMPLE = 64     # kBandlimitedOversample
EDGE_CUTOFF = 0.985      # of Nyquist


def edge_tables():
    length = 2 * EDGE_HALF_WIDTH * EDGE_OVERSAMPLE + 1
    step = 1.0 / EDGE_OVERSAMPLE
    impulse = []
    for i in range(length):
        t = i * step - EDGE_HALF_WIDTH
        sinc = EDGE_CUTOFF if abs(t) < 1e-12 else math.sin(math.pi * EDGE_CUTOFF * t) / (math.pi * t)
        phase = i / (length - 1)
        window = 0.42 - 0.5 * math.cos(2.0 * math.pi * phase) + 0.08 * math.cos(4.0 * math.pi * phase)
        impulse.append(sinc * window)
    response = [0.0] * length
    total = 0.0
    for i in range(1, length):
        total += 0.5 * step * (impulse[i - 1] + impulse[i])
        response[i] = total
    whole = response[-1]
    response = [v / whole for v in response]
    ramp = [0.0] * length
    total = 0.0
    for i in range(1, length):
        total += 0.5 * step * (response[i - 1] + response[i])
        ramp[i] = total
    residual = [ramp[i] - max(i * step - EDGE_HALF_WIDTH, 0.0) for i in range(length)]
    return [to_float(v) for v in response], [to_float(v) for v in residual]


def to_float(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def float_literal(x):
    if x == 0.0:
        return "-0x0p+0f" if math.copysign(1.0, x) < 0 else "0x0p+0f"
    mantissa, exponent = x.hex().split("p")
    mantissa = mantissa.rstrip("0").rstrip(".")
    return f"{mantissa}p{exponent}f"


def float_rows(values):
    per_line = 6
    return "".join("    " + ", ".join(float_literal(v) for v in values[i:i + per_line]) + ",\n"
                   for i in range(0, len(values), per_line))


HEADER = "Source/ProtocodusDSP/Oscillators/Blep.h"
OPENING = "inline constexpr std::int32_t kFixedBlepTable[kFixedBlepPhases + 1][kFixedBlepTaps] = {\n"
STEP_OPENING = "inline constexpr std::array<float, kBandlimitedTableLength> kBandlimitedStepResponse = {{\n"
SLOPE_OPENING = "inline constexpr std::array<float, kBandlimitedTableLength> kBandlimitedSlopeResidual = {{\n"


def rows():
    return "".join("    { " + ", ".join(str(v) for v in row) + " },\n" for row in table())


def replace(text, opening, closing, body):
    start = text.index(opening) + len(opening)
    end = text.index(closing, start)
    return text[:start] + body + text[end:]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", metavar="ROOT")
    group.add_argument("--check", metavar="ROOT")
    args = parser.parse_args()
    path = os.path.join(args.write or args.check, HEADER)
    with open(path, newline="") as f:
        text = f.read()
    step_response, slope_residual = edge_tables()
    written = replace(text, OPENING, "};\n", rows())
    written = replace(written, STEP_OPENING, "}};\n", float_rows(step_response))
    written = replace(written, SLOPE_OPENING, "}};\n", float_rows(slope_residual))
    if args.write:
        with open(path, "w", newline="\n") as f:
            f.write(written)
        return 0
    if written != text:
        print(f"{HEADER}: a table differs from what Tools/generate_blep_table.py writes", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
