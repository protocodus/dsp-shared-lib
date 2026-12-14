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
- SplitMix64 (Guy L. Steele Jr., Doug Lea and Christopher H. Flood, "Fast
  splittable pseudorandom number generators", OOPSLA 2014) with the mixing
  constants of Sebastiano Vigna's `splitmix64.c`, which he dedicated to the
  public domain (CC0): `Random` in `Source/ProtocodusDSP/Math/Random.h`.
- The ziggurat method (George Marsaglia and Wai Wan Tsang, "The Ziggurat
  Method for Generating Random Variables", Journal of Statistical Software
  5(8), 2000) in Jurgen A. Doornik's layout ("An Improved Ziggurat Method to
  Generate Normal Random Samples", 2005): the 128-layer constants of
  `Random::Gaussian`, in the same header.
- Rod Elliott, ESP Project 202 Figure 1, and Texas Instruments, OPA2134
  datasheet SBOS058B, supply the preamp topology and component limits in
  `Circuits/PiezoPreamp.h`. Manfred Zollner, *Physics of the Electric Guitar*,
  chapter 6, supplies the measured Ovation piezo element characteristics.
- DSPFilters ("A Collection of Useful C++ Classes for Digital Signal
  Processing"), Copyright (c) 2009 Vinnie Falco
  (`https://github.com/vinniefalco/DSPFilters`), MIT License: analog prototype
  pole/zero layouts, Laguerre complex polynomial root finder, Constantinides
  s-to-z frequency transforms, and Papoulis Optimum 'L' Legendre polynomial
  synthesis (after C. Bond / A. Papoulis, Proc. IRE 1959) adapted in
  `Source/ProtocodusDSP/Filters/IirDesign.h`. Closed-form Landen-transformation
  Jacobi elliptic synthesis and Type I/II/Elliptic shelving equations follow
  S. J. Orfanidis (*Lecture Notes on Elliptic Filter Design*, 2005; *High-Order
  Digital Parametric Equalizer Design*, 2005).
