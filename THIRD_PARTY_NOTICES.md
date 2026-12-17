# Third-party notices

Protocodus DSP's own source code is covered by `LICENSE`. Apart from the
MIT-licensed DSPFilters prototype synthesis adapted in
`Source/ProtocodusDSP/Filters/IirDesign.h` (reproduced with its copyright and
permission notice below), the library bundles no third-party source code; the
other published works below supply numbers or equations that the code uses, and
are credited beside the code that uses them.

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
  Processing"), Copyright (c) 2009 by Vinnie Falco
  (`https://github.com/vinniefalco/DSPFilters`), MIT License: analog prototype
  pole/zero layouts, Laguerre complex polynomial root finder, Constantinides
  s-to-z frequency transforms, and Papoulis Optimum 'L' Legendre polynomial
  synthesis (after C. Bond / A. Papoulis, Proc. IRE 1959) adapted in
  `Source/ProtocodusDSP/Filters/IirDesign.h`. Closed-form Landen-transformation
  Jacobi elliptic synthesis and Type I/II/Elliptic shelving equations follow
  S. J. Orfanidis (*Lecture Notes on Elliptic Filter Design*, 2005; *High-Order
  Digital Parametric Equalizer Design*, 2005).

  > MIT License — Copyright (c) 2009 by Vinnie Falco
  >
  > Permission is hereby granted, free of charge, to any person obtaining a copy
  > of this software and associated documentation files (the "Software"), to deal
  > in the Software without restriction, including without limitation the rights
  > to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
  > copies of the Software, and to permit persons to whom the Software is
  > furnished to do so, subject to the following conditions:
  >
  > The above copyright notice and this permission notice shall be included in
  > all copies or substantial portions of the Software.
  >
  > THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
  > IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
  > FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
  > AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
  > LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
  > OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
  > THE SOFTWARE.

- **Signalsmith Audio DSP** — Modified real-time mixed-radix / Stockham FFT
  (`MixedRadixFft`, `ModifiedRealFft` in
  `Source/ProtocodusDSP/Spectral/MixedRadixFft.h`), Kaiser bandwidth &
  perfect-reconstruction window scaling (`KaiserBetaForBandwidth`,
  `ForcePerfectReconstruction` in `Source/ProtocodusDSP/Spectral/Windows.h`),
  drift-free ring box filter & cascaded box-stack smoother (`BoxSum`,
  `BoxStackFilter` in `Source/ProtocodusDSP/Control/Smoother.h`), and
  one-sided / Nyquist-matched biquad designs (`DesignOneSided`, `DesignVicanek`,
  `DesignWithMethod` in `Source/ProtocodusDSP/Filters/Biquad.h`), adapted from
  Geraint Luff's Signalsmith Audio C++ DSP library.

  > MIT License — Copyright (c) 2020–2024 Geraint Luff / Signalsmith Audio
  >
  > Permission is hereby granted, free of charge, to any person obtaining a copy
  > of this software and associated documentation files (the "Software"), to deal
  > in the Software without restriction, including without limitation the rights
  > to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
  > copies of the Software, and to permit persons to whom the Software is
  > furnished to do so, subject to the following conditions:
  >
  > The above copyright notice and this permission notice shall be included in
  > all copies or substantial portions of the Software.
  >
  > THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
  > IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
  > FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
  > AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
  > LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
  > OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
  > THE SOFTWARE.

- **Cycfi Q DSP Library** — Bitstream XOR autocorrelation sub-sample pitch
  detector (`BitstreamPitchDetector` in
  `Source/ProtocodusDSP/Spectral/PitchDetector.h`) and Pascal binomial
  FIR 2x decimators (`BinomialDecimator2x`, `BinomialDecimatorChain` in
  `Source/ProtocodusDSP/Oversampling/BinomialDecimator.h`), adapted from
  Joel de Guzman's Cycfi Q DSP Library (`zero_crossing_collector.hpp`,
  `bitstream_acf.hpp`, `bacf_period_detector.hpp`, `fast_downsample.hpp`).

  > MIT License — Copyright (c) 2014–2024 Joel de Guzman / Cycfi Research
  >
  > Permission is hereby granted, free of charge, to any person obtaining a copy
  > of this software and associated documentation files (the "Software"), to deal
  > in the Software without restriction, including without limitation the rights
  > to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
  > copies of the Software, and to permit persons to whom the Software is
  > furnished to do so, subject to the following conditions:
  >
  > The above copyright notice and this permission notice shall be included in
  > all copies or substantial portions of the Software.
  >
  > THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
  > IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
  > FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
  > AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
  > LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
  > OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
  > THE SOFTWARE.

- **MoogLadders (HyperionModel)** — Ratio-gain relinearized ZDF transistor ladder
  equations (`MoogLadderT`, `MoogLadder`, `MoogLadderPair`, `MoogLadderTanh`,
  `MoogLadderTanhPair` in `Source/ProtocodusDSP/Filters/MoogLadder.h`)
  adapted from Dimitri Diakopoulos's `MoogLadders` (`HyperionModel.h`),
  released under the Unlicense (public domain).
