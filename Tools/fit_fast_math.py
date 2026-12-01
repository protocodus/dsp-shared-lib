"""Fits the polynomials of FastMath.h's Fast forms, whose coefficients are
written beside their code; MathTests holds each to the error printed here.
Needs mpmath (pip install mpmath), so no test runs it.

SinTurnsFast: sin(t)/t as a polynomial of degree 4 in u = t^2 on
|t| <= pi/2, by Chebyshev interpolation (mpmath.chebyfit), so that
t P(t^2) is odd and the error, near minimax, is largest at the ends.
"""

import mpmath as mp

mp.mp.dps = 40


def sin_turns_fast() -> None:
    def sinc(u):
        return mp.sin(mp.sqrt(u)) / mp.sqrt(u) if u > 0 else mp.mpf(1)

    poly, error = mp.chebyfit(sinc, [0, (mp.pi / 2) ** 2], 5, error=True)
    print("SinTurnsFast, lowest power first:", ", ".join(mp.nstr(c, 20) for c in reversed(poly)))
    print("  absolute error of sin at most", mp.nstr(error * mp.pi / 2, 3))


if __name__ == "__main__":
    sin_turns_fast()
