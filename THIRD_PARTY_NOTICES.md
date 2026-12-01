# Third-party notices

Protocodus DSP's own source code is covered by `LICENSE`. It bundles no
third-party source code. The published work below supplies numbers or
equations that the code uses, and is credited beside the code that uses it.

- Cephes Mathematical Library, Stephen L. Moshier: the polynomial and
  rational coefficients of `Tanh`, `Tan` and `Atan` in
  `Source/ProtocodusDSP/Math/FastMath.h`. Cephes states that it "may be used
  freely"; its author has also permitted its redistribution under the
  3-clause BSD licence (as SciPy carries it).
- fdlibm (Sun Microsystems, as FreeBSD's msun carries it): the polynomial
  coefficients of `Sin` and `Cos` (`__kernel_sin`, `__kernel_cos`) and the
  three-part pi/2 of their reduction (`__ieee754_rem_pio2`), in
  `Source/ProtocodusDSP/Math/FastMath.h`. "Copyright (C) 1993 by Sun
  Microsystems, Inc. All rights reserved. Developed at SunSoft, a Sun
  Microsystems, Inc. business. Permission to use, copy, modify, and
  distribute this software is freely granted, provided that this notice is
  preserved."
