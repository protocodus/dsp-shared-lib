#pragma once

// Classical IIR analog-prototype filter designer and second-order section (SOS)
// cascade bank: Butterworth, Chebyshev Type I, Chebyshev Type II, Elliptic
// (Cauer), Bessel (Thomson), and Legendre (Papoulis Optimum 'L'), supporting
// LowPass, HighPass, BandPass, BandStop, LowShelf, HighShelf, and BandShelf.
//
// Attribution:
//   - Analog prototype layouts, Laguerre polynomial root finder, Constantinides
//     s-to-z frequency transforms (LP/HP/BP/BS), and Papoulis Legendre polynomial
//     synthesis are adapted from Vinnie Falco's DSPFilters (MIT License,
//     Copyright (c) 2009 Vinnie Falco, https://github.com/vinniefalco/DSPFilters)
//     and C. Bond's Optimum 'L' algorithm (after A. Papoulis, Proc. IRE 1959).
//   - Closed-form Landen-transformation Jacobi elliptic synthesis and Type I /
//     Type II / Elliptic shelving prototypes follow S. J. Orfanidis ("Lecture
//     Notes on Elliptic Filter Design", 2005; "High-Order Digital Parametric
//     Equalizer Design", 2005).
//
// Invariants:
//   - Header-only C++17, JUCE-free, zero <cmath>/<cstring>/<complex>/<vector>.
//   - Compiles with -Wall -Wextra -Werror -fno-builtin -fno-exceptions -fno-rtti.
//   - Zero load-time globals, alignof <= 8, O(1) audio-thread-safe Reset().
//   - All prototype synthesis runs in IEEE-754 double; every output biquad is
//     verified strictly Jury-stable (|p| < 1) with gain distributed evenly
//     across sections for optimal internal dynamic range.

#include "ProtocodusDSP/Filters/Biquad.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/Complex.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace protocodus::dsp::filters {

// Maximum supported analog prototype order. BandPass, BandStop, and BandShelf
// double the digital pole count (up to 2 * kIirMaxOrder poles -> kIirMaxOrder SOS).
constexpr int kIirMaxOrder = 10;
constexpr int kIirMaxSections = kIirMaxOrder;

enum class IirFamily
{
    Butterworth, // Maximally flat passband, monotonic rolloff, -3 dB at cutoff
    ChebyshevI,  // Equiripple passband, monotonic stopband
    ChebyshevII, // Monotonic passband, equiripple stopband with transmission zeros
    Elliptic,    // Equiripple passband & stopband (Cauer), steepest transition
    Bessel,      // Maximally flat group delay (Thomson)
    Legendre,    // Steepest monotonic magnitude rolloff (Papoulis Optimum 'L')
};

enum class IirResponse
{
    LowPass,
    HighPass,
    BandPass,
    BandStop,
    LowShelf,
    HighShelf,
    BandShelf,
};

enum class BesselNorm
{
    Magnitude, // Scaled so |H(cutoffHz)| = -3.0103 dB (matches Butterworth / SciPy norm='mag')
    Delay,     // Asymptotic DC group delay 1 / (2*pi*cutoffHz) (classic reverse-Bessel / SciPy norm='delay')
};

struct IirSpec
{
    IirFamily family = IirFamily::Butterworth;
    IirResponse response = IirResponse::LowPass;
    int order = 4;                  // Analog prototype order in [1, kIirMaxOrder]; out-of-range returns valid=false
    double sampleRate = 48000.0;    // Sampling frequency in Hz (> 0)
    double cutoffHz = 1000.0;       // Corner Hz (-3 dB for Butterworth/Legendre/Bessel-Magnitude; passband edge for ChebI/Elliptic; stopband edge at -stopbandDb for ChebII) or center Hz (BP/BS/BandShelf)
    double widthHz = 500.0;         // Bandwidth Hz for BandPass / BandStop / BandShelf
    double rippleDb = 1.0;          // Passband ripple dB (ChebI/Elliptic LP..BS & Shelf; default stopband ripple for ChebII Shelf)
    double stopbandDb = 40.0;       // Stopband attenuation dB (ChebII/Elliptic LP/HP/BP/BS)
    double gainDb = 0.0;            // Shelf gain in dB (LowShelf / HighShelf / BandShelf; supported by Butterworth/ChebI/ChebII/Elliptic)
    double selectivity = 0.0;       // Optional Elliptic transition ratio ws/wp > 1; when > 1, overrides stopbandDb (LP/HP/BP/BS)
    BesselNorm besselNorm = BesselNorm::Magnitude;
    double stopbandRippleDb = 0.0;  // Optional explicit stopband ripple dB from 0 dB for ChebII/Elliptic shelves (0 = use rippleDb)
};

// Compact state-free biquad coefficient pack (a0 normalized to 1).
struct BiquadCoefficients
{
    double b0 = 1.0;
    double b1 = 0.0;
    double b2 = 0.0;
    double a1 = 0.0;
    double a2 = 0.0;

    constexpr Biquad ToBiquad() const noexcept { return {b0, b1, b2, a1, a2, 0.0, 0.0}; }

    static constexpr BiquadCoefficients FromBiquad(const Biquad& b) noexcept
    {
        return {b.b0, b.b1, b.b2, b.a1, b.a2};
    }
};

static_assert(alignof(BiquadCoefficients) <= 8, "BiquadCoefficients alignment must stay <= 8 bytes for Rack heap");

// Designed second-order section (SOS) bank returned by DesignIir*().
template <std::size_t MaxSections = kIirMaxSections>
struct IirSosLayout
{
    std::array<Biquad, MaxSections> sections {};
    std::size_t numSections = 0;
    int order = 0;
    bool valid = false;

    BiquadCoefficients Coefficients(std::size_t index) const noexcept
    {
        return index < numSections ? BiquadCoefficients::FromBiquad(sections[index]) : BiquadCoefficients {};
    }

    // Complex transfer function H(e^{j 2 pi f}) for normalized frequency f = Hz / sampleRate in [0, 0.5].
    math::Complex Response(double normalizedFrequency) const noexcept
    {
        const double w = math::kTwoPi * normalizedFrequency;
        const math::Complex z1 = math::ExpI(-w);
        const math::Complex z2 = math::ExpI(-2.0 * w);
        math::Complex total(1.0, 0.0);
        for (std::size_t i = 0; i < numSections; ++i)
        {
            const Biquad& s = sections[i];
            const math::Complex num = math::Complex(s.b0, 0.0) + s.b1 * z1 + s.b2 * z2;
            const math::Complex den = math::Complex(1.0, 0.0) + s.a1 * z1 + s.a2 * z2;
            total *= num / den;
        }
        return total;
    }

    double Magnitude(double normalizedFrequency) const noexcept
    {
        return math::Abs(Response(normalizedFrequency));
    }

    double MagnitudeDb(double normalizedFrequency) const noexcept
    {
        const double mag = Magnitude(normalizedFrequency);
        return mag > 1.0e-300 ? math::GainToDecibels(mag) : -6000.0;
    }

    // Exact analytical group delay tau(w) = -d(arg H(e^{jw}))/dw in samples.
    double GroupDelaySamples(double normalizedFrequency) const noexcept
    {
        const double w = math::kTwoPi * normalizedFrequency;
        const math::Complex z1 = math::ExpI(-w);
        const math::Complex z2 = math::ExpI(-2.0 * w);
        double delay = 0.0;
        for (std::size_t i = 0; i < numSections; ++i)
        {
            const Biquad& s = sections[i];
            const math::Complex bPoly = math::Complex(s.b0, 0.0) + s.b1 * z1 + s.b2 * z2;
            const math::Complex bDeriv = s.b1 * z1 + (2.0 * s.b2) * z2;
            const math::Complex aPoly = math::Complex(1.0, 0.0) + s.a1 * z1 + s.a2 * z2;
            const math::Complex aDeriv = s.a1 * z1 + (2.0 * s.a2) * z2;
            const double numNorm = math::Norm(bPoly);
            const double denNorm = math::Norm(aPoly);
            if (numNorm > 1.0e-300)
                delay += (bDeriv / bPoly).re;
            if (denNorm > 1.0e-300)
                delay -= (aDeriv / aPoly).re;
        }
        return delay;
    }

    // Returns true if every active section has finite coefficients, passes strict
    // Jury stability, and has both poles strictly inside |p| < maxRadius.
    bool AllPolesStable(double maxRadius = 1.0) const noexcept
    {
        if (!valid || numSections == 0 || numSections > MaxSections)
            return false;
        const double rLim = maxRadius > 0.0 ? maxRadius : 1.0;
        for (std::size_t i = 0; i < numSections; ++i)
        {
            const Biquad& s = sections[i];
            if (!math::IsFinite(s.b0) || !math::IsFinite(s.b1) || !math::IsFinite(s.b2)
                || !math::IsFinite(s.a1) || !math::IsFinite(s.a2))
                return false;
            if ((s.a1 != 0.0 || s.a2 != 0.0) && !detail::IsJuryStable(s.a1, s.a2))
                return false;
            if (s.a2 == 0.0)
            {
                if (!(math::Abs(s.a1) < rLim))
                    return false;
            }
            else
            {
                const double disc = s.a1 * s.a1 - 4.0 * s.a2;
                if (disc <= 0.0)
                {
                    if (!(s.a2 >= 0.0 && math::Sqrt(s.a2) < rLim))
                        return false;
                }
                else
                {
                    const double root = math::Sqrt(disc);
                    const double r1 = 0.5 * math::Abs(-s.a1 + root);
                    const double r2 = 0.5 * math::Abs(-s.a1 - root);
                    if (!(r1 < rLim && r2 < rLim))
                        return false;
                }
            }
        }
        return true;
    }
};

static_assert(alignof(IirSosLayout<kIirMaxSections>) <= 8,
              "IirSosLayout alignment must stay <= 8 bytes for Rack heap");

// Compact mono SOS cascade processor built on Filters/Biquad.h (alignof <= 8,
// O(1) audio-thread-safe Reset/Clear, zero allocations).
template <std::size_t MaxSections = kIirMaxSections>
class IirCascade
{
public:
    static constexpr std::size_t kMaxSections = MaxSections;

    void SetLayout(const IirSosLayout<MaxSections>& layout, bool resetState = false) noexcept
    {
        const std::size_t count = layout.numSections <= MaxSections ? layout.numSections : MaxSections;
        numSections_ = count;
        for (std::size_t i = 0; i < count; ++i)
        {
            sections_[i].SetCoefficients(layout.sections[i]);
            if (resetState)
                sections_[i].Clear();
        }
        for (std::size_t i = count; i < MaxSections; ++i)
        {
            sections_[i].SetCoefficients({});
            sections_[i].Clear();
        }
    }

    // Discontinuous cutoff update using Biquad::Retune to keep decay states bounded.
    void Retune(const IirSosLayout<MaxSections>& layout) noexcept
    {
        const std::size_t count = layout.numSections <= MaxSections ? layout.numSections : MaxSections;
        numSections_ = count;
        for (std::size_t i = 0; i < count; ++i)
            sections_[i].Retune(layout.sections[i]);
        for (std::size_t i = count; i < MaxSections; ++i)
        {
            sections_[i].SetCoefficients({});
            sections_[i].Clear();
        }
    }

    void Clear() noexcept
    {
        for (std::size_t i = 0; i < MaxSections; ++i)
            sections_[i].Clear();
    }

    void Reset() noexcept { Clear(); }

    void FlushDenormals() noexcept
    {
        for (std::size_t i = 0; i < numSections_; ++i)
            sections_[i].FlushDenormals();
    }

    double Process(double x) noexcept
    {
        double y = x;
        for (std::size_t i = 0; i < numSections_; ++i)
            y = sections_[i].Process(y);
        return y;
    }

    void ProcessBlock(const double* in, double* out, std::size_t count) noexcept
    {
        if (count == 0)
            return;
        if (numSections_ == 0)
        {
            if (in != out)
                math::MemCopy(out, in, count * sizeof(double));
            return;
        }
        // Pair adjacent biquads through BiquadCascade2's staggered Double2 wavefront
        // for fast zero-latency in-place block processing.
        std::size_t sec = 0;
        const double* src = in;
        while (sec + 1 < numSections_)
        {
            BiquadCascade2 pair;
            pair.Set(0, sections_[sec]);
            pair.Set(1, sections_[sec + 1]);
            pair.z1 = math::Double2::Of(sections_[sec].z1, sections_[sec + 1].z1);
            pair.z2 = math::Double2::Of(sections_[sec].z2, sections_[sec + 1].z2);
            pair.ProcessBlock(src, out, count);
            sections_[sec].z1 = pair.z1[0];
            sections_[sec].z2 = pair.z2[0];
            sections_[sec + 1].z1 = pair.z1[1];
            sections_[sec + 1].z2 = pair.z2[1];
            src = out;
            sec += 2;
        }
        if (sec < numSections_)
        {
            Biquad& last = sections_[sec];
            for (std::size_t n = 0; n < count; ++n)
                out[n] = last.Process(src[n]);
        }
    }

    std::size_t NumSections() const noexcept { return numSections_; }
    const Biquad& Section(std::size_t index) const noexcept { return sections_[index]; }

private:
    std::array<Biquad, MaxSections> sections_ {};
    std::size_t numSections_ = 0;
};

template <std::size_t MaxSections = kIirMaxSections>
using SosBank = IirCascade<MaxSections>;

static_assert(alignof(IirCascade<kIirMaxSections>) <= 8,
              "IirCascade alignment must stay <= 8 bytes for Rack heap");

// Compact stereo SOS cascade using Double2 BiquadPair lanes (alignof <= 8).
template <std::size_t MaxSections = kIirMaxSections>
class IirStereoCascade
{
public:
    static constexpr std::size_t kMaxSections = MaxSections;

    void SetLayout(const IirSosLayout<MaxSections>& layout, bool resetState = false) noexcept
    {
        const std::size_t count = layout.numSections <= MaxSections ? layout.numSections : MaxSections;
        numSections_ = count;
        for (std::size_t i = 0; i < count; ++i)
        {
            sections_[i].SetBoth(layout.sections[i]);
            if (resetState)
                sections_[i].Clear();
        }
        for (std::size_t i = count; i < MaxSections; ++i)
        {
            sections_[i].SetBoth({});
            sections_[i].Clear();
        }
    }

    void SetLaneLayout(int lane, const IirSosLayout<MaxSections>& layout, bool resetState = false) noexcept
    {
        if (lane < 0 || lane > 1)
            return;
        const std::size_t count = layout.numSections <= MaxSections ? layout.numSections : MaxSections;
        if (count > numSections_)
            numSections_ = count;
        for (std::size_t i = 0; i < MaxSections; ++i)
        {
            sections_[i].Set(lane, i < count ? layout.sections[i] : Biquad {});
            if (resetState || i >= count)
            {
                sections_[i].z1.v[lane] = 0.0;
                sections_[i].z2.v[lane] = 0.0;
            }
        }
    }

    void Retune(const IirSosLayout<MaxSections>& layout) noexcept
    {
        const std::size_t count = layout.numSections <= MaxSections ? layout.numSections : MaxSections;
        numSections_ = count;
        for (std::size_t i = 0; i < count; ++i)
            sections_[i].RetuneBoth(layout.sections[i]);
        for (std::size_t i = count; i < MaxSections; ++i)
        {
            sections_[i].SetBoth({});
            sections_[i].Clear();
        }
    }

    void Clear() noexcept
    {
        for (std::size_t i = 0; i < MaxSections; ++i)
            sections_[i].Clear();
    }

    void Reset() noexcept { Clear(); }

    void FlushDenormals() noexcept
    {
        for (std::size_t i = 0; i < numSections_; ++i)
            sections_[i].FlushDenormals();
    }

    math::Double2 Process(math::Double2 x) noexcept
    {
        math::Double2 y = x;
        for (std::size_t i = 0; i < numSections_; ++i)
            y = sections_[i].Process(y);
        return y;
    }

    std::size_t NumSections() const noexcept { return numSections_; }
    const BiquadPair& Section(std::size_t index) const noexcept { return sections_[index]; }

private:
    std::array<BiquadPair, MaxSections> sections_ {};
    std::size_t numSections_ = 0;
};

static_assert(alignof(IirStereoCascade<kIirMaxSections>) <= 8,
              "IirStereoCascade alignment must stay <= 8 bytes for Rack heap");

namespace detail {

inline double IirCosh(double x) noexcept
{
    const double a = math::Abs(x);
    if (a <= 709.0)
        return 0.5 * (math::Exp(a) + math::Exp(-a));
    const double half = math::Exp(0.5 * a);
    return (0.5 * half) * half;
}

// Explicit pole/zero element with dedicated infinity flag (avoids IEEE Inf arithmetic in Complex).
struct SPlanePoint
{
    math::Complex value {};
    bool isInfinity = false;

    static constexpr SPlanePoint Finite(math::Complex z) noexcept { return {z, false}; }
    static constexpr SPlanePoint Real(double x) noexcept { return {math::Complex(x, 0.0), false}; }
    static constexpr SPlanePoint Inf() noexcept { return {math::Complex(0.0, 0.0), true}; }
};

struct SPlanePair
{
    SPlanePoint p1 {};
    SPlanePoint p2 {};
    SPlanePoint z1 {};
    SPlanePoint z2 {};
    bool isSingle = false; // true: only p1/z1 are active (real 1st-order factor)
};

template <int MaxPoles>
struct PoleZeroLayout
{
    static constexpr int kMaxPairs = (MaxPoles + 1) / 2;
    std::array<SPlanePair, kMaxPairs> pairs {};
    int numPoles = 0;
    double normalW = 0.0;
    double normalGain = 1.0;

    void Reset() noexcept
    {
        numPoles = 0;
        normalW = 0.0;
        normalGain = 1.0;
    }

    int NumPairs() const noexcept { return (numPoles + 1) / 2; }

    void AddSingle(SPlanePoint pole, SPlanePoint zero) noexcept
    {
        if (numPoles >= MaxPoles)
            return;
        const int idx = numPoles / 2;
        pairs[static_cast<std::size_t>(idx)] = {pole, SPlanePoint::Real(0.0), zero, SPlanePoint::Real(0.0), true};
        numPoles += 1;
    }

    void AddConjugatePair(SPlanePoint pole, SPlanePoint zero) noexcept
    {
        if (numPoles + 2 > MaxPoles)
            return;
        const int idx = numPoles / 2;
        const SPlanePoint p2 = pole.isInfinity ? SPlanePoint::Inf() : SPlanePoint::Finite(math::Conj(pole.value));
        const SPlanePoint z2 = zero.isInfinity ? SPlanePoint::Inf() : SPlanePoint::Finite(math::Conj(zero.value));
        pairs[static_cast<std::size_t>(idx)] = {pole, p2, zero, z2, false};
        numPoles += 2;
    }

    void AddPair(SPlanePoint p1, SPlanePoint p2, SPlanePoint z1, SPlanePoint z2) noexcept
    {
        if (numPoles + 2 > MaxPoles)
            return;
        const int idx = numPoles / 2;
        pairs[static_cast<std::size_t>(idx)] = {p1, p2, z1, z2, false};
        numPoles += 2;
    }
};

// Laguerre complex polynomial root finder with deflation and root polishing
// (adapted from Vinnie Falco's DSPFilters RootFinder, MIT License, exception-free).
template <int MaxDegree>
struct LaguerreRootFinder
{
    std::array<math::Complex, MaxDegree + 1> coef {};
    std::array<math::Complex, MaxDegree + 1> deflated {};
    std::array<math::Complex, MaxDegree> roots {};

    static bool LaguerreStep(int degree, const math::Complex* a, math::Complex& x) noexcept
    {
        constexpr int kMR = 8;
        constexpr int kMT = 15;
        constexpr int kMaxIter = kMT * kMR;
        constexpr double kEps = std::numeric_limits<double>::epsilon();
        constexpr double kFrac[kMR + 1] = {0.0, 0.5, 0.25, 0.75, 0.13, 0.38, 0.62, 0.88, 1.0};

        for (int iter = 1; iter <= kMaxIter; ++iter)
        {
            math::Complex b = a[degree];
            double err = math::Abs(b);
            math::Complex d(0.0, 0.0);
            math::Complex f(0.0, 0.0);
            const double abx = math::Abs(x);
            for (int j = degree - 1; j >= 0; --j)
            {
                f = x * f + d;
                d = x * d + b;
                b = x * b + a[j];
                err = math::Abs(b) + abx * err;
            }
            err *= kEps;
            if (math::Abs(b) <= err)
                return true;

            const math::Complex g = d / b;
            const math::Complex g2 = g * g;
            const math::Complex h = g2 - 2.0 * (f / b);
            const math::Complex sq = math::Sqrt(static_cast<double>(degree - 1) * (static_cast<double>(degree) * h - g2));
            math::Complex gp = g + sq;
            const math::Complex gm = g - sq;
            const double abp = math::Abs(gp);
            const double abm = math::Abs(gm);
            if (abp < abm)
                gp = gm;
            const double maxDen = math::Max(abp, abm);
            const math::Complex dx = maxDen > 0.0
                ? (static_cast<double>(degree) / gp)
                : math::Polar(1.0 + abx, static_cast<double>(iter));
            const math::Complex x1 = x - dx;
            if (x == x1)
                return true;
            if (iter % kMT != 0)
                x = x1;
            else
                x -= kFrac[iter / kMT] * dx;
            if (!math::IsFinite(x))
                return false;
        }
        return false;
    }

    bool Solve(int degree, bool polish = true) noexcept
    {
        if (degree <= 0 || degree > MaxDegree)
            return false;
        constexpr double kTinyImag = 1.0e-12;
        for (int j = 0; j <= degree; ++j)
            deflated[static_cast<std::size_t>(j)] = coef[static_cast<std::size_t>(j)];

        for (int j = degree - 1; j >= 0; --j)
        {
            math::Complex x(0.0, 0.0);
            if (j == 0)
            {
                if (math::Abs(deflated[1]) <= 1.0e-300)
                    return false;
                x = -deflated[0] / deflated[1];
            }
            else if (!LaguerreStep(j + 1, deflated.data(), x))
            {
                return false;
            }
            if (math::Abs(x.im) <= 2.0 * kTinyImag * math::Max(1.0, math::Abs(x.re)))
                x.im = 0.0;
            roots[static_cast<std::size_t>(j)] = x;

            math::Complex b = deflated[static_cast<std::size_t>(j + 1)];
            for (int jj = j; jj >= 0; --jj)
            {
                const math::Complex c = deflated[static_cast<std::size_t>(jj)];
                deflated[static_cast<std::size_t>(jj)] = b;
                b = x * b + c;
            }
        }

        if (polish)
        {
            for (int j = 0; j < degree; ++j)
            {
                math::Complex polished = roots[static_cast<std::size_t>(j)];
                if (LaguerreStep(degree, coef.data(), polished) && math::IsFinite(polished))
                {
                    if (math::Abs(polished.im) <= 2.0 * kTinyImag * math::Max(1.0, math::Abs(polished.re)))
                        polished.im = 0.0;
                    roots[static_cast<std::size_t>(j)] = polished;
                }
            }
        }
        return true;
    }
};

// Group a real-coefficient polynomial's roots into second-order pairs
// (complex conjugate pairs + paired real roots) and an optional trailing single real root.
template <int MaxRoots>
struct GroupedRoots
{
    static constexpr int kMaxPairs = (MaxRoots + 1) / 2;
    std::array<std::array<SPlanePoint, 2>, kMaxPairs> pairs {};
    int numPairs = 0;
    bool hasSingle = false;
    SPlanePoint single {};

    bool FromRoots(const math::Complex* inRoots, int count) noexcept
    {
        numPairs = 0;
        hasSingle = false;
        std::array<bool, MaxRoots> used {};
        std::array<double, MaxRoots> reals {};
        int numReals = 0;

        // First collect complex conjugate pairs (Im > 0 paired with closest conjugate Im < 0).
        for (int i = 0; i < count; ++i)
        {
            if (used[static_cast<std::size_t>(i)])
                continue;
            const math::Complex r = inRoots[i];
            if (!math::IsFinite(r))
                return false;
            const double imagTol = 1.0e-7 * math::Max(1.0, math::Abs(r.re));
            if (math::Abs(r.im) <= imagTol)
            {
                used[static_cast<std::size_t>(i)] = true;
                reals[static_cast<std::size_t>(numReals++)] = r.re;
                continue;
            }
            if (r.im < 0.0)
                continue;
            int bestMatch = -1;
            double bestDist = 1.0e300;
            const math::Complex target = math::Conj(r);
            for (int j = 0; j < count; ++j)
            {
                if (j == i || used[static_cast<std::size_t>(j)])
                    continue;
                const double dist = math::Abs(inRoots[j] - target);
                if (dist < bestDist)
                {
                    bestDist = dist;
                    bestMatch = j;
                }
            }
            if (bestMatch < 0)
                return false;
            used[static_cast<std::size_t>(i)] = true;
            used[static_cast<std::size_t>(bestMatch)] = true;
            const math::Complex avg(0.5 * (r.re + inRoots[bestMatch].re),
                                    0.5 * (r.im - inRoots[bestMatch].im));
            pairs[static_cast<std::size_t>(numPairs++)] = {
                SPlanePoint::Finite(avg), SPlanePoint::Finite(math::Conj(avg))
            };
        }

        // Any unmatched negative-imag root near the real axis is treated as real.
        for (int i = 0; i < count; ++i)
        {
            if (!used[static_cast<std::size_t>(i)])
            {
                reals[static_cast<std::size_t>(numReals++)] = inRoots[i].re;
                used[static_cast<std::size_t>(i)] = true;
            }
        }

        // Sort real roots descending (most negative last -> paired cleanly).
        for (int i = 1; i < numReals; ++i)
        {
            const double key = reals[static_cast<std::size_t>(i)];
            int j = i - 1;
            while (j >= 0 && reals[static_cast<std::size_t>(j)] < key)
            {
                reals[static_cast<std::size_t>(j + 1)] = reals[static_cast<std::size_t>(j)];
                --j;
            }
            reals[static_cast<std::size_t>(j + 1)] = key;
        }

        int rIdx = 0;
        while (rIdx + 1 < numReals)
        {
            pairs[static_cast<std::size_t>(numPairs++)] = {
                SPlanePoint::Real(reals[static_cast<std::size_t>(rIdx)]),
                SPlanePoint::Real(reals[static_cast<std::size_t>(rIdx + 1)])
            };
            rIdx += 2;
        }
        if (rIdx < numReals)
        {
            hasSingle = true;
            single = SPlanePoint::Real(reals[static_cast<std::size_t>(rIdx)]);
        }
        return true;
    }
};

// --- Jacobi Elliptic / Landen Transformation Utilities (Orfanidis 2005) ---

struct LandenChain
{
    static constexpr int kMaxDepth = 24;
    std::array<double, kMaxDepth> k {};
    int depth = 0;

    // Build descending Landen sequence carrying the complementary modulus k' explicitly
    // so k' stays accurate even when k -> 1 (kp0 << 1e-8, where 1 - k^2 cancels in float64):
    //   k[m+1]  = (1 - kp[m]) / (1 + kp[m]) = (k[m] / (1 + kp[m]))^2
    //   kp[m+1] = 2 * sqrt(kp[m]) / (1 + kp[m]).
    void Build(double k0, double kp0) noexcept
    {
        depth = 0;
        double curK = math::Clamp(k0, 0.0, 1.0);
        double curKp = math::Clamp(kp0, 0.0, 1.0);
        k[0] = curK;
        while (curK > 1.0e-15 && depth + 1 < kMaxDepth)
        {
            const double denom = 1.0 + curKp;
            double nextK = 0.0;
            if (curKp < 0.5)
            {
                nextK = (1.0 - curKp) / denom;
            }
            else
            {
                const double t = curK / denom;
                nextK = t * t;
            }
            const double nextKp = (2.0 * math::Sqrt(curKp)) / denom;
            curK = nextK;
            curKp = nextKp;
            k[static_cast<std::size_t>(++depth)] = curK;
        }
    }

    // Evaluate cd(u * K(k0), k0) for complex u via ascending Landen recursion.
    math::Complex Cd(math::Complex u) const noexcept
    {
        const double xr = u.re * math::kHalfPi;
        const double xi = u.im * math::kHalfPi;
        double sr = 0.0, cr = 0.0;
        math::SinCos(xr, sr, cr);
        math::Complex w(cr * IirCosh(xi), -sr * math::Sinh(xi));
        for (int m = depth - 1; m >= 0; --m)
        {
            const double km1 = k[static_cast<std::size_t>(m + 1)];
            w = ((1.0 + km1) * w) / (math::Complex(1.0, 0.0) + km1 * (w * w));
        }
        return w;
    }

    // Evaluate sn(u * K(k0), k0) for complex u via ascending Landen recursion.
    math::Complex Sn(math::Complex u) const noexcept
    {
        const double xr = u.re * math::kHalfPi;
        const double xi = u.im * math::kHalfPi;
        double sr = 0.0, cr = 0.0;
        math::SinCos(xr, sr, cr);
        math::Complex w(sr * IirCosh(xi), cr * math::Sinh(xi));
        for (int m = depth - 1; m >= 0; --m)
        {
            const double km1 = k[static_cast<std::size_t>(m + 1)];
            w = ((1.0 + km1) * w) / (math::Complex(1.0, 0.0) + km1 * (w * w));
        }
        return w;
    }

    // Real cd(u * K(k0), k0) for real u.
    double CdReal(double u) const noexcept
    {
        double w = math::Cos(u * math::kHalfPi);
        for (int m = depth - 1; m >= 0; --m)
        {
            const double km1 = k[static_cast<std::size_t>(m + 1)];
            w = ((1.0 + km1) * w) / (1.0 + km1 * w * w);
        }
        return w;
    }

    // Solve sn(j * beta * K(k0), k0) = j * y0 for real beta > 0 (purely real Landen descent).
    double InverseSnImag(double y0) const noexcept
    {
        double y = y0;
        for (int m = 0; m < depth; ++m)
        {
            const double km = k[static_cast<std::size_t>(m)];
            const double km1 = k[static_cast<std::size_t>(m + 1)];
            const double ky = km * y;
            y = (2.0 * y) / ((1.0 + km1) * (1.0 + math::Sqrt(1.0 + ky * ky)));
        }
        return (2.0 / math::kPi) * math::Asinh(y);
    }
};

// Arithmetic-geometric mean AGM(a, b) for positive a, b (quadratically convergent to < 1e-15).
inline double Agm(double a, double b) noexcept
{
    for (int i = 0; i < 32; ++i)
    {
        const double nextA = 0.5 * (a + b);
        const double nextB = math::Sqrt(a * b);
        if (math::Abs(nextA - nextB) <= 1.0e-15 * nextA)
            return nextA;
        a = nextA;
        b = nextB;
    }
    return 0.5 * (a + b);
}

// Compute modulus k from nome q <= exp(-pi) (~0.0432) via Jacobi theta ratio (theta2/theta3)^2.
inline double ModulusFromSmallNome(double q) noexcept
{
    const double q2 = q * q;
    const double q4 = q2 * q2;
    const double q6 = q4 * q2;
    const double q9 = q4 * q4 * q;
    const double q12 = q6 * q6;
    const double q16 = q4 * q4 * q4 * q4;
    const double num = 1.0 + q2 + q6 + q12;
    const double den = 1.0 + 2.0 * (q + q4 + q9 + q16);
    const double ratio = num / den;
    return 4.0 * math::Sqrt(q) * ratio * ratio;
}

// Exact elliptic degree equation:
//   K'(k) / K(k) = (1 / N) * K'(k1) / K(k1).
// Splits at r/N == 1 so the nome is always <= exp(-pi) and outputs BOTH k and k'
// without 1 - k^2 cancellation even when k' << 1e-8.
inline void EllipticModulusFromDiscrimination(int order, double k1, double k1p,
                                              double& kOut, double& kpOut) noexcept
{
    const double k1c = math::Clamp(k1, 1.0e-150, 1.0);
    const double k1pc = math::Clamp(k1p, 1.0e-150, 1.0);
    const double ratioK1 = Agm(1.0, k1pc) / Agm(1.0, k1c); // K'(k1) / K(k1)
    const double targetRatio = ratioK1 / static_cast<double>(order);
    if (targetRatio >= 1.0)
    {
        const double q = math::Exp(-math::kPi * targetRatio);
        kOut = math::Clamp(ModulusFromSmallNome(q), 1.0e-150, 1.0);
        kpOut = math::Sqrt(math::Max(0.0, (1.0 - kOut) * (1.0 + kOut)));
        return;
    }
    const double qPrime = math::Exp(-math::kPi / targetRatio);
    kpOut = math::Clamp(ModulusFromSmallNome(qPrime), 0.0, 1.0);
    kOut = math::Sqrt(math::Max(0.0, (1.0 - kpOut) * (1.0 + kpOut)));
}

// Inverse elliptic degree equation: given selectivity modulus (k, k'), find (k1, k1').
inline void EllipticDiscriminationFromModulus(int order, double k, double kp,
                                              double& k1Out, double& k1pOut) noexcept
{
    const double kc = math::Clamp(k, 1.0e-150, 1.0);
    const double kpc = math::Clamp(kp, 1.0e-150, 1.0);
    const double ratioK = Agm(1.0, kpc) / Agm(1.0, kc); // K'(k) / K(k)
    const double targetRatio = ratioK * static_cast<double>(order);
    if (targetRatio >= 1.0)
    {
        const double q = math::Exp(-math::kPi * targetRatio);
        k1Out = math::Clamp(ModulusFromSmallNome(q), 1.0e-150, 1.0);
        k1pOut = math::Sqrt(math::Max(0.0, (1.0 - k1Out) * (1.0 + k1Out)));
        return;
    }
    const double qPrime = math::Exp(-math::kPi / targetRatio);
    k1pOut = math::Clamp(ModulusFromSmallNome(qPrime), 0.0, 1.0);
    k1Out = math::Sqrt(math::Max(0.0, (1.0 - k1pOut) * (1.0 + k1pOut)));
}

// --- Analog Prototype Synthesizers ---

inline bool DesignButterworthLowPass(int order, PoleZeroLayout<kIirMaxOrder>& out) noexcept
{
    out.Reset();
    const double n2 = static_cast<double>(2 * order);
    const int pairs = order / 2;
    for (int i = 0; i < pairs; ++i)
    {
        const double angle = math::kHalfPi + static_cast<double>(2 * i + 1) * math::kPi / n2;
        out.AddConjugatePair(SPlanePoint::Finite(math::Polar(1.0, angle)), SPlanePoint::Inf());
    }
    if ((order & 1) != 0)
        out.AddSingle(SPlanePoint::Real(-1.0), SPlanePoint::Inf());
    out.normalW = 0.0;
    out.normalGain = 1.0;
    return true;
}

inline bool DesignButterworthLowShelf(int order, double gainDb, PoleZeroLayout<kIirMaxOrder>& out) noexcept
{
    out.Reset();
    const double n2 = static_cast<double>(2 * order);
    const double g = math::Pow(math::DecibelsToGain(gainDb), 1.0 / n2);
    const double rp = 1.0 / g;
    const double rz = g;
    const int pairs = order / 2;
    for (int i = 0; i < pairs; ++i)
    {
        const double angle = math::kHalfPi + static_cast<double>(2 * i + 1) * math::kPi / n2;
        out.AddConjugatePair(SPlanePoint::Finite(math::Polar(rp, angle)),
                             SPlanePoint::Finite(math::Polar(rz, angle)));
    }
    if ((order & 1) != 0)
        out.AddSingle(SPlanePoint::Real(-rp), SPlanePoint::Real(-rz));
    out.normalW = math::kPi;
    out.normalGain = 1.0;
    return true;
}

inline bool DesignChebyshevILowPass(int order, double rippleDb, PoleZeroLayout<kIirMaxOrder>& out) noexcept
{
    out.Reset();
    if (!math::IsFinite(rippleDb) || !(rippleDb > 0.0) || rippleDb > 40.0)
        return false;
    const double rDb = math::Clamp(rippleDb, 1.0e-4, 40.0);
    const double eps = math::Sqrt(math::Max(1.0e-16, math::DecibelsToPower(rDb) - 1.0));
    const double v0 = math::Asinh(1.0 / eps) / static_cast<double>(order);
    const double sinhV0 = -math::Sinh(v0);
    const double coshV0 = IirCosh(v0);

    const double n2 = static_cast<double>(2 * order);
    const int pairs = order / 2;
    for (int i = 0; i < pairs; ++i)
    {
        const double angle = static_cast<double>(2 * i + 1 - order) * math::kPi / n2;
        double sn = 0.0, cs = 0.0;
        math::SinCos(angle, sn, cs);
        out.AddConjugatePair(SPlanePoint::Finite(math::Complex(sinhV0 * cs, coshV0 * sn)), SPlanePoint::Inf());
    }
    if ((order & 1) != 0)
    {
        out.AddSingle(SPlanePoint::Real(sinhV0), SPlanePoint::Inf());
        out.normalW = 0.0;
        out.normalGain = 1.0;
    }
    else
    {
        out.normalW = 0.0;
        out.normalGain = math::DecibelsToGain(-rDb);
    }
    return true;
}

// Orfanidis (2005) Type I Chebyshev low-shelf: equiripple in the shelf passband,
// monotonic 0 dB stopband, works uniformly for boost (gainDb > 0) and cut (gainDb < 0).
inline bool DesignChebyshevILowShelf(int order, double gainDb, double rippleDb,
                                     PoleZeroLayout<kIirMaxOrder>& out) noexcept
{
    out.Reset();
    const double absGain = math::Abs(gainDb);
    if (!math::IsFinite(rippleDb) || !(rippleDb > 0.0) || !(rippleDb < absGain))
        return false;
    const double G = math::DecibelsToGain(gainDb);
    const double Gp = math::DecibelsToGain(gainDb > 0.0 ? (gainDb - rippleDb) : (gainDb + rippleDb));
    const double denom = Gp * Gp - 1.0;
    const double numer = G * G - Gp * Gp;
    if (!(denom != 0.0 && numer / denom > 0.0))
        return false;
    const double eps = math::Sqrt(numer / denom);
    const double vp = math::Asinh(1.0 / eps) / static_cast<double>(order);
    const double vz = math::Asinh(G / eps) / static_cast<double>(order);
    const double sinhVp = math::Sinh(vp);
    const double coshVp = IirCosh(vp);
    const double sinhVz = math::Sinh(vz);
    const double coshVz = IirCosh(vz);

    const double n2 = static_cast<double>(2 * order);
    const int pairs = order / 2;
    for (int i = 1; i <= pairs; ++i)
    {
        const double a = math::kPi * static_cast<double>(2 * i - 1) / n2;
        double sn = 0.0, cs = 0.0;
        math::SinCos(a, sn, cs);
        out.AddConjugatePair(
            SPlanePoint::Finite(math::Complex(-sn * sinhVp, cs * coshVp)),
            SPlanePoint::Finite(math::Complex(-sn * sinhVz, cs * coshVz)));
    }
    if ((order & 1) != 0)
        out.AddSingle(SPlanePoint::Real(-sinhVp), SPlanePoint::Real(-sinhVz));
    out.normalW = math::kPi;
    out.normalGain = 1.0;
    return true;
}

inline bool DesignChebyshevIILowPass(int order, double stopbandDb, PoleZeroLayout<kIirMaxOrder>& out) noexcept
{
    out.Reset();
    if (!math::IsFinite(stopbandDb) || !(stopbandDb > 0.0) || stopbandDb > 160.0)
        return false;
    const double sDb = math::Clamp(stopbandDb, 0.5, 160.0);
    const double eps = 1.0 / math::Sqrt(math::Max(1.0e-16, math::DecibelsToPower(sDb) - 1.0));
    const double v0 = math::Asinh(1.0 / eps) / static_cast<double>(order);
    const double sinhV0 = -math::Sinh(v0);
    const double coshV0 = IirCosh(v0);
    const double fn = math::kPi / static_cast<double>(2 * order);

    const int pairs = order / 2;
    for (int i = 0; i < pairs; ++i)
    {
        const int k = 2 * i + 1;
        double sn = 0.0, cs = 0.0;
        math::SinCos(static_cast<double>(k - order) * fn, sn, cs);
        const double a = sinhV0 * cs;
        const double b = coshV0 * sn;
        const double d2 = a * a + b * b;
        const double zeroIm = 1.0 / math::Cos(static_cast<double>(k) * fn);
        out.AddConjugatePair(
            SPlanePoint::Finite(math::Complex(a / d2, b / d2)),
            SPlanePoint::Finite(math::Complex(0.0, zeroIm)));
    }
    if ((order & 1) != 0)
        out.AddSingle(SPlanePoint::Real(1.0 / sinhV0), SPlanePoint::Inf());
    out.normalW = 0.0;
    out.normalGain = 1.0;
    return true;
}

// Orfanidis (2005) Type II Chebyshev low-shelf: monotonic shelf passband (exact
// gainDb at DC for all orders), equiripple stopband between 0 dB and +/-rippleDb.
inline bool DesignChebyshevIILowShelf(int order, double gainDb, double stopbandRippleDb,
                                      PoleZeroLayout<kIirMaxOrder>& out) noexcept
{
    out.Reset();
    const double absGain = math::Abs(gainDb);
    if (!math::IsFinite(stopbandRippleDb) || !(stopbandRippleDb > 0.0) || !(stopbandRippleDb < absGain))
        return false;
    const double G = math::DecibelsToGain(gainDb);
    const double Gs = math::DecibelsToGain(gainDb > 0.0 ? stopbandRippleDb : -stopbandRippleDb);
    const double denom = G * G - Gs * Gs;
    const double numer = Gs * Gs - 1.0;
    if (!(denom != 0.0 && numer / denom > 0.0))
        return false;
    const double eps2 = math::Sqrt(numer / denom);
    const double vp = math::Asinh(1.0 / eps2) / static_cast<double>(order);
    const double vz = math::Asinh(1.0 / (eps2 * G)) / static_cast<double>(order);
    const double sinhVp = math::Sinh(vp);
    const double coshVp = IirCosh(vp);
    const double sinhVz = math::Sinh(vz);
    const double coshVz = IirCosh(vz);

    const double n2 = static_cast<double>(2 * order);
    const int pairs = order / 2;
    for (int i = 1; i <= pairs; ++i)
    {
        const double a = math::kPi * static_cast<double>(2 * i - 1) / n2;
        double sn = 0.0, cs = 0.0;
        math::SinCos(a, sn, cs);
        const math::Complex ip(-sn * sinhVp, cs * coshVp);
        const math::Complex iz(-sn * sinhVz, cs * coshVz);
        out.AddConjugatePair(
            SPlanePoint::Finite(1.0 / ip),
            SPlanePoint::Finite(1.0 / iz));
    }
    if ((order & 1) != 0)
        out.AddSingle(SPlanePoint::Real(-1.0 / sinhVp), SPlanePoint::Real(-1.0 / sinhVz));
    out.normalW = 0.0;
    out.normalGain = G;
    return true;
}

// Closed-form Jacobi elliptic low-pass prototype via Landen transformation (Orfanidis 2005).
inline bool DesignEllipticLowPass(int order, double rippleDb, double stopbandDb, double selectivity,
                                  PoleZeroLayout<kIirMaxOrder>& out) noexcept
{
    out.Reset();
    if (!math::IsFinite(rippleDb) || !(rippleDb > 0.0) || rippleDb > 40.0)
        return false;
    const double epsP2 = math::DecibelsToPower(rippleDb) - 1.0;
    if (!(epsP2 > 0.0 && math::IsFinite(epsP2)))
        return false;
    const double epsP = math::Sqrt(epsP2);

    if (order == 1)
    {
        out.AddSingle(SPlanePoint::Real(-1.0 / epsP), SPlanePoint::Inf());
        out.normalW = 0.0;
        out.normalGain = 1.0;
        return true;
    }

    double k = 0.5;
    double kp = 0.5;
    double k1 = 0.01;
    double k1p = 0.99;
    if (selectivity > 0.0)
    {
        if (!math::IsFinite(selectivity) || !(selectivity > 1.0001) || selectivity > 1.0e4)
            return false;
        k = 1.0 / selectivity;
        kp = math::Sqrt((selectivity - 1.0) * (selectivity + 1.0)) / selectivity;
        EllipticDiscriminationFromModulus(order, k, kp, k1, k1p);
    }
    else
    {
        if (!math::IsFinite(stopbandDb) || !(stopbandDb > rippleDb) || stopbandDb > 160.0)
            return false;
        const double epsS2 = math::DecibelsToPower(stopbandDb) - 1.0;
        if (!(epsS2 > epsP2 && math::IsFinite(epsS2)))
            return false;
        k1 = math::Sqrt(epsP2 / epsS2);
        k1p = math::Sqrt(math::Max(0.0, (epsS2 - epsP2) / epsS2));
        if (!(k1p > 1.0e-14))
            return false;
        EllipticModulusFromDiscrimination(order, k1, k1p, k, kp);
    }

    if (!(k > 1.0e-15 && kp > 1.0e-14 && k1 > 0.0 && k1p > 1.0e-14))
        return false;

    LandenChain chainK;
    chainK.Build(k, kp);
    LandenChain chainK1;
    chainK1.Build(k1, k1p);

    const double v0 = chainK1.InverseSnImag(1.0 / epsP) / static_cast<double>(order);
    if (!math::IsFinite(v0) || !(v0 > 0.0))
        return false;
    const int pairs = order / 2;
    for (int i = 1; i <= pairs; ++i)
    {
        const double ui = static_cast<double>(2 * i - 1) / static_cast<double>(order);
        const double zeta = chainK.CdReal(ui);
        if (!(zeta > 1.0e-15))
            return false;
        const double zeroIm = 1.0 / (k * zeta);
        const math::Complex cdVal = chainK.Cd(math::Complex(ui, -v0));
        // p = j * cd((u_i - j v0) * K, k); strictly in LHP for valid elliptic specs.
        const math::Complex pole(-cdVal.im, cdVal.re);
        if (!math::IsFinite(pole) || !(pole.re < 0.0))
            return false;
        out.AddConjugatePair(
            SPlanePoint::Finite(pole),
            SPlanePoint::Finite(math::Complex(0.0, zeroIm)));
    }
    if ((order & 1) != 0)
    {
        const math::Complex snVal = chainK.Sn(math::Complex(0.0, v0));
        const double p0 = -math::Abs(snVal.im);
        if (!math::IsFinite(p0) || !(p0 < 0.0))
            return false;
        out.AddSingle(SPlanePoint::Real(p0), SPlanePoint::Inf());
        out.normalW = 0.0;
        out.normalGain = 1.0;
    }
    else
    {
        out.normalW = 0.0;
        out.normalGain = math::DecibelsToGain(-rippleDb);
    }
    return true;
}

// Orfanidis (2005) Elliptic low-shelf: equiripple in both passband and stopband.
// Passband ripple `rippleDb` is measured from `gainDb` toward 0 dB; stopband ripple
// `stopbandRippleDb` is measured from 0 dB toward `gainDb` (0 = symmetric `rippleDb`).
// Requires `rippleDb > 0`, `stopbandRippleDb > 0`, and `rippleDb + stopbandRippleDb < |gainDb|`.
inline bool DesignEllipticLowShelf(int order, double gainDb, double rippleDb, double stopbandRippleDb,
                                   PoleZeroLayout<kIirMaxOrder>& out) noexcept
{
    out.Reset();
    const double absGain = math::Abs(gainDb);
    if (!math::IsFinite(rippleDb) || !(rippleDb > 0.0))
        return false;
    if (!math::IsFinite(stopbandRippleDb) || stopbandRippleDb < 0.0)
        return false;
    const double rp = rippleDb;
    const double rs = (stopbandRippleDb > 0.0) ? stopbandRippleDb : rp;
    if (!(rp + rs < absGain))
        return false;

    const double G = math::DecibelsToGain(gainDb);
    const double Gp = math::DecibelsToGain(gainDb > 0.0 ? (gainDb - rp) : (gainDb + rp));
    const double Gs = math::DecibelsToGain(gainDb > 0.0 ? rs : -rs);

    const double epsP2 = (G * G - Gp * Gp) / (Gp * Gp - 1.0);
    const double epsS2 = (G * G - Gs * Gs) / (Gs * Gs - 1.0);
    if (!(epsP2 > 0.0 && epsS2 > epsP2 && math::IsFinite(epsP2) && math::IsFinite(epsS2)))
        return false;

    const double epsP = math::Sqrt(epsP2);
    const double k1 = math::Sqrt(epsP2 / epsS2);
    const double k1p = math::Sqrt(math::Max(0.0, (epsS2 - epsP2) / epsS2));
    if (!(k1 > 1.0e-150 && k1p > 1.0e-14))
        return false;

    double k = 0.5;
    double kp = 0.5;
    EllipticModulusFromDiscrimination(order, k1, k1p, k, kp);
    if (!(k > 1.0e-15 && kp > 1.0e-14))
        return false;

    LandenChain chainK;
    chainK.Build(k, kp);
    LandenChain chainK1;
    chainK1.Build(k1, k1p);

    const double vp = chainK1.InverseSnImag(1.0 / epsP) / static_cast<double>(order);
    const double vz = chainK1.InverseSnImag(G / epsP) / static_cast<double>(order);
    if (!math::IsFinite(vp) || !math::IsFinite(vz) || !(vp > 0.0 && vz > 0.0))
        return false;
    const int pairs = order / 2;
    for (int i = 1; i <= pairs; ++i)
    {
        const double ui = static_cast<double>(2 * i - 1) / static_cast<double>(order);
        const math::Complex cdP = chainK.Cd(math::Complex(ui, -vp));
        const math::Complex cdZ = chainK.Cd(math::Complex(ui, -vz));
        const math::Complex pole(-cdP.im, cdP.re);
        const math::Complex zero(-cdZ.im, cdZ.re);
        if (!math::IsFinite(pole) || !math::IsFinite(zero) || !(pole.re < 0.0) || !(zero.re < 0.0))
            return false;
        out.AddConjugatePair(SPlanePoint::Finite(pole), SPlanePoint::Finite(zero));
    }
    if ((order & 1) != 0)
    {
        const double p0 = -math::Abs(chainK.Sn(math::Complex(0.0, vp)).im);
        const double z0 = -math::Abs(chainK.Sn(math::Complex(0.0, vz)).im);
        if (!math::IsFinite(p0) || !math::IsFinite(z0) || !(p0 < 0.0 && z0 < 0.0))
            return false;
        out.AddSingle(SPlanePoint::Real(p0), SPlanePoint::Real(z0));
        out.normalW = 0.0;
        out.normalGain = G;
    }
    else
    {
        out.normalW = 0.0;
        out.normalGain = Gp;
    }
    return true;
}

// Reverse Bessel polynomial coefficient a_k of theta_n(s) = sum_{k=0}^n a_k s^k.
inline double ReverseBesselCoeff(int k, int n) noexcept
{
    double num = 1.0;
    for (int i = 2; i <= 2 * n - k; ++i)
        num *= static_cast<double>(i);
    double den = 1.0;
    for (int i = 2; i <= n - k; ++i)
        den *= static_cast<double>(i);
    for (int i = 2; i <= k; ++i)
        den *= static_cast<double>(i);
    return num / (den * math::PowerOfTwo(n - k));
}

// Find analog -3 dB angular frequency w3dB of reverse Bessel polynomial theta_n(s)
// where |theta_n(0) / theta_n(j w)|^2 = 0.5, via monotone bisection to < 1e-14.
inline double BesselHalfPowerOmega(int order) noexcept
{
    if (order <= 1)
        return 1.0;
    std::array<double, kIirMaxOrder + 1> c {};
    for (int k = 0; k <= order; ++k)
        c[static_cast<std::size_t>(k)] = ReverseBesselCoeff(k, order);
    const double targetSq = 2.0 * c[0] * c[0];

    auto evalMagSq = [&](double w) noexcept {
        double re = 0.0;
        double im = 0.0;
        double wp = 1.0;
        for (int k = 0; k <= order; ++k)
        {
            const double term = c[static_cast<std::size_t>(k)] * wp;
            switch (k & 3)
            {
            case 0: re += term; break;
            case 1: im += term; break;
            case 2: re -= term; break;
            default: im -= term; break;
            }
            wp *= w;
        }
        return re * re + im * im;
    };

    double lo = 0.5;
    double hi = 2.0 * static_cast<double>(order) + 2.0;
    for (int iter = 0; iter < 64; ++iter)
    {
        const double mid = 0.5 * (lo + hi);
        if (evalMagSq(mid) < targetSq)
            lo = mid;
        else
            hi = mid;
    }
    return 0.5 * (lo + hi);
}

inline bool DesignBesselLowPass(int order, BesselNorm norm, PoleZeroLayout<kIirMaxOrder>& out) noexcept
{
    out.Reset();
    LaguerreRootFinder<kIirMaxOrder> solver;
    for (int k = 0; k <= order; ++k)
        solver.coef[static_cast<std::size_t>(k)] = math::Complex(ReverseBesselCoeff(k, order), 0.0);
    if (!solver.Solve(order, true))
        return false;

    const double scale = (norm == BesselNorm::Magnitude) ? (1.0 / BesselHalfPowerOmega(order)) : 1.0;
    for (int i = 0; i < order; ++i)
        solver.roots[static_cast<std::size_t>(i)] *= scale;

    GroupedRoots<kIirMaxOrder> grouped;
    if (!grouped.FromRoots(solver.roots.data(), order))
        return false;

    for (int i = 0; i < grouped.numPairs; ++i)
    {
        out.AddPair(grouped.pairs[static_cast<std::size_t>(i)][0],
                    grouped.pairs[static_cast<std::size_t>(i)][1],
                    SPlanePoint::Inf(), SPlanePoint::Inf());
    }
    if (grouped.hasSingle)
        out.AddSingle(grouped.single, SPlanePoint::Inf());
    out.normalW = 0.0;
    out.normalGain = 1.0;
    return true;
}

// Bessel has no monotone shelving prototype (adding a constant to a high-order
// reverse-Bessel polynomial causes phase-wrap dips outside [0, gainDb]); callers
// should use Butterworth, ChebyshevI, ChebyshevII, or Elliptic for shelves.

// Papoulis Optimum 'L' (Legendre) polynomial coefficients w[0..n] of L_n(w^2)
// (adapted from C. Bond / Vinnie Falco's DSPFilters Legendre.cpp, with bounds fixed).
inline void ComputeLegendreFilterPolynomial(int n, std::array<double, kIirMaxOrder + 1>& w) noexcept
{
    w.fill(0.0);
    std::array<double, kIirMaxOrder + 1> a {};
    std::array<double, kIirMaxOrder + 2> p {};
    std::array<double, kIirMaxOrder + 2> aa {};
    std::array<double, kIirMaxOrder + 2> bb {};
    std::array<double, kIirMaxOrder + 3> s {};
    std::array<double, kIirMaxOrder + 4> v {};

    auto legendreP = [&](int deg) noexcept {
        p.fill(0.0);
        if (deg == 0) { p[0] = 1.0; return; }
        if (deg == 1) { p[1] = 1.0; return; }
        p[0] = -0.5;
        p[2] = 1.5;
        if (deg == 2) return;
        aa.fill(0.0);
        bb.fill(0.0);
        bb[1] = 1.0;
        for (int i = 3; i <= deg; ++i)
        {
            for (int j = 0; j <= i; ++j)
            {
                aa[static_cast<std::size_t>(j)] = bb[static_cast<std::size_t>(j)];
                bb[static_cast<std::size_t>(j)] = p[static_cast<std::size_t>(j)];
                p[static_cast<std::size_t>(j)] = 0.0;
            }
            for (int j = i - 2; j >= 0; j -= 2)
                p[static_cast<std::size_t>(j)] -= static_cast<double>(i - 1) * aa[static_cast<std::size_t>(j)] / static_cast<double>(i);
            for (int j = i - 1; j >= 0; j -= 2)
                p[static_cast<std::size_t>(j + 1)] += static_cast<double>(2 * i - 1) * bb[static_cast<std::size_t>(j)] / static_cast<double>(i);
        }
    };

    const int k = (n - 1) / 2;
    if ((n & 1) != 0)
    {
        for (int i = 0; i <= k; ++i)
            a[static_cast<std::size_t>(i)] = static_cast<double>(2 * i + 1) / (math::kSqrt2 * static_cast<double>(k + 1));
    }
    else
    {
        const double denom = math::Sqrt(static_cast<double>((k + 1) * (k + 2)));
        for (int i = (k & 1); i <= k; i += 2)
            a[static_cast<std::size_t>(i)] = static_cast<double>(2 * i + 1) / denom;
    }

    s[0] = a[0];
    if (k >= 1)
        s[1] = a[1];
    for (int i = 2; i <= k; ++i)
    {
        legendreP(i);
        for (int j = 0; j <= i; ++j)
            s[static_cast<std::size_t>(j)] += a[static_cast<std::size_t>(i)] * p[static_cast<std::size_t>(j)];
    }

    for (int i = 0; i <= k; ++i)
        for (int j = 0; j <= k; ++j)
            v[static_cast<std::size_t>(i + j)] += s[static_cast<std::size_t>(i)] * s[static_cast<std::size_t>(j)];

    v[static_cast<std::size_t>(2 * k + 1)] = 0.0;
    if ((n & 1) == 0)
    {
        for (int i = n; i >= 0; --i)
            v[static_cast<std::size_t>(i + 1)] += v[static_cast<std::size_t>(i)];
    }

    for (int i = n + 1; i >= 0; --i)
        v[static_cast<std::size_t>(i + 1)] = v[static_cast<std::size_t>(i)] / static_cast<double>(i + 1);
    v[0] = 0.0;

    s.fill(0.0);
    s[0] = -1.0;
    s[1] = 2.0;
    for (int i = 1; i <= n; ++i)
    {
        if (i > 1)
        {
            double c0 = -s[0];
            for (int j = 1; j <= i; ++j)
            {
                const double c1 = -s[static_cast<std::size_t>(j)] + 2.0 * s[static_cast<std::size_t>(j - 1)];
                s[static_cast<std::size_t>(j - 1)] = c0;
                c0 = c1;
            }
            const double c1 = 2.0 * s[static_cast<std::size_t>(i)];
            s[static_cast<std::size_t>(i)] = c0;
            s[static_cast<std::size_t>(i + 1)] = c1;
        }
        for (int j = i; j > 0; --j)
            w[static_cast<std::size_t>(j)] += v[static_cast<std::size_t>(i)] * s[static_cast<std::size_t>(j)];
    }
    if ((n & 1) == 0)
        w[1] = 0.0;
}

inline bool DesignLegendreLowPass(int order, PoleZeroLayout<kIirMaxOrder>& out) noexcept
{
    out.Reset();
    if (order == 1)
    {
        out.AddSingle(SPlanePoint::Real(-1.0), SPlanePoint::Inf());
        out.normalW = 0.0;
        out.normalGain = 1.0;
        return true;
    }

    std::array<double, kIirMaxOrder + 1> w {};
    ComputeLegendreFilterPolynomial(order, w);

    // 1 + L_n(-s^2) = (1 + w[0]) + sum_{i=1}^n (-1)^i w[i] s^(2i), degree 2*order.
    const int degree = 2 * order;
    LaguerreRootFinder<2 * kIirMaxOrder> solver;
    solver.coef.fill(math::Complex(0.0, 0.0));
    solver.coef[0] = math::Complex(1.0 + w[0], 0.0);
    for (int i = 1; i <= order; ++i)
        solver.coef[static_cast<std::size_t>(2 * i)] = math::Complex(((i & 1) != 0 ? -w[static_cast<std::size_t>(i)] : w[static_cast<std::size_t>(i)]), 0.0);

    if (!solver.Solve(degree, true))
        return false;

    std::array<math::Complex, kIirMaxOrder> lhp {};
    int lhpCount = 0;
    for (int i = 0; i < degree; ++i)
    {
        if (solver.roots[static_cast<std::size_t>(i)].re < 0.0 && lhpCount < order)
            lhp[static_cast<std::size_t>(lhpCount++)] = solver.roots[static_cast<std::size_t>(i)];
    }
    if (lhpCount != order)
        return false;

    GroupedRoots<kIirMaxOrder> grouped;
    if (!grouped.FromRoots(lhp.data(), order))
        return false;

    for (int i = 0; i < grouped.numPairs; ++i)
    {
        out.AddPair(grouped.pairs[static_cast<std::size_t>(i)][0],
                    grouped.pairs[static_cast<std::size_t>(i)][1],
                    SPlanePoint::Inf(), SPlanePoint::Inf());
    }
    if (grouped.hasSingle)
        out.AddSingle(grouped.single, SPlanePoint::Inf());
    out.normalW = 0.0;
    out.normalGain = 1.0;
    return true;
}

// --- S-Plane to Z-Plane Frequency Transforms (Bilinear + Constantinides) ---

inline bool IsConjugatePair(const SPlanePoint& a, const SPlanePoint& b) noexcept
{
    if (a.isInfinity || b.isInfinity)
        return a.isInfinity && b.isInfinity;
    return math::Abs(a.value.im) > 0.0 && math::Abs(a.value.re - b.value.re) <= 1.0e-12 * math::Max(1.0, math::Abs(a.value.re))
        && math::Abs(a.value.im + b.value.im) <= 1.0e-12 * math::Max(1.0, math::Abs(a.value.im));
}

inline SPlanePoint BilinearLowPassPoint(SPlanePoint s, double f) noexcept
{
    if (s.isInfinity)
        return SPlanePoint::Real(-1.0);
    const math::Complex c = f * s.value;
    return SPlanePoint::Finite((math::Complex(1.0, 0.0) + c) / (math::Complex(1.0, 0.0) - c));
}

inline SPlanePoint BilinearHighPassPoint(SPlanePoint s, double f) noexcept
{
    if (s.isInfinity)
        return SPlanePoint::Real(1.0);
    const math::Complex c = f * s.value;
    return SPlanePoint::Finite(-((math::Complex(1.0, 0.0) + c) / (math::Complex(1.0, 0.0) - c)));
}

inline void TransformLowPass(double fcNorm, const PoleZeroLayout<kIirMaxOrder>& analog,
                             PoleZeroLayout<2 * kIirMaxOrder>& digital) noexcept
{
    digital.Reset();
    const double f = math::Tan(math::kPi * fcNorm);
    const int nPairs = analog.numPoles / 2;
    for (int i = 0; i < nPairs; ++i)
    {
        const SPlanePair& p = analog.pairs[static_cast<std::size_t>(i)];
        const SPlanePoint p1 = BilinearLowPassPoint(p.p1, f);
        const SPlanePoint p2 = IsConjugatePair(p.p1, p.p2)
            ? SPlanePoint::Finite(math::Conj(p1.value))
            : BilinearLowPassPoint(p.p2, f);
        const SPlanePoint z1 = BilinearLowPassPoint(p.z1, f);
        const SPlanePoint z2 = IsConjugatePair(p.z1, p.z2)
            ? SPlanePoint::Finite(math::Conj(z1.value))
            : BilinearLowPassPoint(p.z2, f);
        digital.AddPair(p1, p2, z1, z2);
    }
    if ((analog.numPoles & 1) != 0)
    {
        const SPlanePair& p = analog.pairs[static_cast<std::size_t>(nPairs)];
        digital.AddSingle(BilinearLowPassPoint(p.p1, f), BilinearLowPassPoint(p.z1, f));
    }
    digital.normalW = analog.normalW;
    digital.normalGain = analog.normalGain;
}

inline void TransformHighPass(double fcNorm, const PoleZeroLayout<kIirMaxOrder>& analog,
                              PoleZeroLayout<2 * kIirMaxOrder>& digital) noexcept
{
    digital.Reset();
    const double f = 1.0 / math::Tan(math::kPi * fcNorm);
    const int nPairs = analog.numPoles / 2;
    for (int i = 0; i < nPairs; ++i)
    {
        const SPlanePair& p = analog.pairs[static_cast<std::size_t>(i)];
        const SPlanePoint p1 = BilinearHighPassPoint(p.p1, f);
        const SPlanePoint p2 = IsConjugatePair(p.p1, p.p2)
            ? SPlanePoint::Finite(math::Conj(p1.value))
            : BilinearHighPassPoint(p.p2, f);
        const SPlanePoint z1 = BilinearHighPassPoint(p.z1, f);
        const SPlanePoint z2 = IsConjugatePair(p.z1, p.z2)
            ? SPlanePoint::Finite(math::Conj(z1.value))
            : BilinearHighPassPoint(p.z2, f);
        digital.AddPair(p1, p2, z1, z2);
    }
    if ((analog.numPoles & 1) != 0)
    {
        const SPlanePair& p = analog.pairs[static_cast<std::size_t>(nPairs)];
        digital.AddSingle(BilinearHighPassPoint(p.p1, f), BilinearHighPassPoint(p.z1, f));
    }
    digital.normalW = math::kPi - analog.normalW;
    digital.normalGain = analog.normalGain;
}

inline void TransformBandPassPoint(SPlanePoint s, double a2, double b, double b2, double ab2,
                                   SPlanePoint& out1, SPlanePoint& out2) noexcept
{
    if (s.isInfinity)
    {
        out1 = SPlanePoint::Real(-1.0);
        out2 = SPlanePoint::Real(1.0);
        return;
    }
    const math::Complex c = (math::Complex(1.0, 0.0) + s.value) / (math::Complex(1.0, 0.0) - s.value);
    const double kA = 4.0 * (b2 * (a2 - 1.0) + 1.0);
    const double kB = 8.0 * (b2 * (a2 - 1.0) - 1.0);
    math::Complex disc = (kA * c + kB) * c + kA;
    const math::Complex v = math::Sqrt(disc);
    const math::Complex numBase = ab2 * c + ab2;
    const math::Complex u = numBase - v;
    const math::Complex w = numBase + v;
    const math::Complex d = 2.0 * (b - 1.0) * c + 2.0 * (1.0 + b);
    out1 = SPlanePoint::Finite(u / d);
    out2 = SPlanePoint::Finite(w / d);
}

inline void TransformBandPass(double fcNorm, double fwNorm, bool isShelf,
                              const PoleZeroLayout<kIirMaxOrder>& analog,
                              PoleZeroLayout<2 * kIirMaxOrder>& digital) noexcept
{
    digital.Reset();
    const double ww = math::kTwoPi * fwNorm;
    double wc2 = math::kTwoPi * fcNorm - 0.5 * ww;
    double wc = wc2 + ww;
    wc2 = math::Clamp(wc2, 1.0e-6, math::kPi - 2.0e-6);
    wc = math::Clamp(wc, wc2 + 1.0e-6, math::kPi - 1.0e-6);

    const double a = math::Cos(0.5 * (wc + wc2)) / math::Cos(0.5 * (wc - wc2));
    const double b = 1.0 / math::Tan(0.5 * (wc - wc2));
    const double a2 = a * a;
    const double b2 = b * b;
    const double ab2 = 2.0 * a * b;

    const int nPairs = analog.numPoles / 2;
    for (int i = 0; i < nPairs; ++i)
    {
        const SPlanePair& pair = analog.pairs[static_cast<std::size_t>(i)];
        SPlanePoint pA1, pA2;
        TransformBandPassPoint(pair.p1, a2, b, b2, ab2, pA1, pA2);

        if (IsConjugatePair(pair.p1, pair.p2) && !pair.p1.isInfinity)
        {
            if (pair.z1.isInfinity && pair.z2.isInfinity)
            {
                digital.AddPair(pA1, SPlanePoint::Finite(math::Conj(pA1.value)),
                                SPlanePoint::Real(-1.0), SPlanePoint::Real(1.0));
                digital.AddPair(pA2, SPlanePoint::Finite(math::Conj(pA2.value)),
                                SPlanePoint::Real(-1.0), SPlanePoint::Real(1.0));
            }
            else if (IsConjugatePair(pair.z1, pair.z2))
            {
                SPlanePoint zA1, zA2;
                TransformBandPassPoint(pair.z1, a2, b, b2, ab2, zA1, zA2);
                digital.AddConjugatePair(pA1, zA1);
                digital.AddConjugatePair(pA2, zA2);
            }
            else
            {
                SPlanePoint zA1, zA2, zB1, zB2;
                TransformBandPassPoint(pair.z1, a2, b, b2, ab2, zA1, zA2);
                TransformBandPassPoint(pair.z2, a2, b, b2, ab2, zB1, zB2);
                digital.AddPair(pA1, SPlanePoint::Finite(math::Conj(pA1.value)), zA1, zA2);
                digital.AddPair(pA2, SPlanePoint::Finite(math::Conj(pA2.value)), zB1, zB2);
            }
        }
        else
        {
            SPlanePoint pB1, pB2, zA1, zA2, zB1, zB2;
            TransformBandPassPoint(pair.p2, a2, b, b2, ab2, pB1, pB2);
            TransformBandPassPoint(pair.z1, a2, b, b2, ab2, zA1, zA2);
            TransformBandPassPoint(pair.z2, a2, b, b2, ab2, zB1, zB2);
            digital.AddPair(pA1, pA2, zA1, zA2);
            digital.AddPair(pB1, pB2, zB1, zB2);
        }
    }
    if ((analog.numPoles & 1) != 0)
    {
        const SPlanePair& pair = analog.pairs[static_cast<std::size_t>(nPairs)];
        SPlanePoint p1, p2, z1, z2;
        TransformBandPassPoint(pair.p1, a2, b, b2, ab2, p1, p2);
        TransformBandPassPoint(pair.z1, a2, b, b2, ab2, z1, z2);
        digital.AddPair(p1, p2, z1, z2);
    }

    if (isShelf && analog.normalW > 0.5 * math::kPi)
    {
        digital.normalW = (fcNorm < 0.25) ? math::kPi : 0.0;
        digital.normalGain = analog.normalGain;
    }
    else
    {
        digital.normalW = math::Acos(math::Clamp(a, -1.0, 1.0));
        digital.normalGain = analog.normalGain;
    }
}

inline void TransformBandStopPoint(SPlanePoint s, double a, double a2, double b, double b2,
                                   SPlanePoint& out1, SPlanePoint& out2) noexcept
{
    const math::Complex c = s.isInfinity
        ? math::Complex(-1.0, 0.0)
        : (math::Complex(1.0, 0.0) + s.value) / (math::Complex(1.0, 0.0) - s.value);

    const double kA = 4.0 * (b2 + a2 - 1.0);
    const double kB = 8.0 * (b2 - a2 + 1.0);
    const math::Complex disc = (kA * c + kB) * c + kA;
    const math::Complex u = math::Sqrt(disc);
    const math::Complex base = math::Complex(a, 0.0) - a * c;
    const math::Complex d = math::Complex(b + 1.0, 0.0) + (b - 1.0) * c;
    out1 = SPlanePoint::Finite((base + 0.5 * u) / d);
    out2 = SPlanePoint::Finite((base - 0.5 * u) / d);
}

inline void TransformBandStop(double fcNorm, double fwNorm,
                              const PoleZeroLayout<kIirMaxOrder>& analog,
                              PoleZeroLayout<2 * kIirMaxOrder>& digital) noexcept
{
    digital.Reset();
    const double ww = math::kTwoPi * fwNorm;
    double wc2 = math::kTwoPi * fcNorm - 0.5 * ww;
    double wc = wc2 + ww;
    wc2 = math::Clamp(wc2, 1.0e-6, math::kPi - 2.0e-6);
    wc = math::Clamp(wc, wc2 + 1.0e-6, math::kPi - 1.0e-6);

    const double a = math::Cos(0.5 * (wc + wc2)) / math::Cos(0.5 * (wc - wc2));
    const double b = math::Tan(0.5 * (wc - wc2));
    const double a2 = a * a;
    const double b2 = b * b;

    const int nPairs = analog.numPoles / 2;
    for (int i = 0; i < nPairs; ++i)
    {
        const SPlanePair& pair = analog.pairs[static_cast<std::size_t>(i)];
        SPlanePoint pA1, pA2;
        TransformBandStopPoint(pair.p1, a, a2, b, b2, pA1, pA2);

        if (IsConjugatePair(pair.p1, pair.p2) && !pair.p1.isInfinity)
        {
            if (pair.z1.isInfinity && pair.z2.isInfinity)
            {
                SPlanePoint zN1, zN2;
                TransformBandStopPoint(SPlanePoint::Inf(), a, a2, b, b2, zN1, zN2);
                digital.AddPair(pA1, SPlanePoint::Finite(math::Conj(pA1.value)), zN1, zN2);
                digital.AddPair(pA2, SPlanePoint::Finite(math::Conj(pA2.value)), zN1, zN2);
            }
            else if (IsConjugatePair(pair.z1, pair.z2))
            {
                SPlanePoint zA1, zA2;
                TransformBandStopPoint(pair.z1, a, a2, b, b2, zA1, zA2);
                if (math::Abs(zA1.value - zA2.value) <= 1.0e-12)
                    zA2 = SPlanePoint::Finite(math::Conj(zA1.value));
                digital.AddConjugatePair(pA1, zA1);
                digital.AddConjugatePair(pA2, zA2);
            }
            else
            {
                SPlanePoint zA1, zA2, zB1, zB2;
                TransformBandStopPoint(pair.z1, a, a2, b, b2, zA1, zA2);
                TransformBandStopPoint(pair.z2, a, a2, b, b2, zB1, zB2);
                digital.AddPair(pA1, SPlanePoint::Finite(math::Conj(pA1.value)), zA1, zA2);
                digital.AddPair(pA2, SPlanePoint::Finite(math::Conj(pA2.value)), zB1, zB2);
            }
        }
        else
        {
            SPlanePoint pB1, pB2, zA1, zA2, zB1, zB2;
            TransformBandStopPoint(pair.p2, a, a2, b, b2, pB1, pB2);
            TransformBandStopPoint(pair.z1, a, a2, b, b2, zA1, zA2);
            TransformBandStopPoint(pair.z2, a, a2, b, b2, zB1, zB2);
            digital.AddPair(pA1, pA2, zA1, zA2);
            digital.AddPair(pB1, pB2, zB1, zB2);
        }
    }
    if ((analog.numPoles & 1) != 0)
    {
        const SPlanePair& pair = analog.pairs[static_cast<std::size_t>(nPairs)];
        SPlanePoint p1, p2, z1, z2;
        TransformBandStopPoint(pair.p1, a, a2, b, b2, p1, p2);
        TransformBandStopPoint(pair.z1, a, a2, b, b2, z1, z2);
        digital.AddPair(p1, p2, z1, z2);
    }

    digital.normalW = (fcNorm < 0.25) ? math::kPi : 0.0;
    digital.normalGain = analog.normalGain;
}

// Realize a single digital pole/zero pair into a strictly stable Biquad.
// Rejects any non-finite root, pole with |p| >= 1 - 1e-11, or Jury-unstable
// denominator rather than silently clamping poles and distorting the response.
inline bool SectionFromDigitalPair(const SPlanePair& pair, Biquad& bOut, double& poleRadiusOut) noexcept
{
    constexpr double kMaxPoleRadius = 1.0 - 1.0e-11;
    Biquad b {};
    if (pair.isSingle)
    {
        if (!math::IsFinite(pair.p1.value) || !math::IsFinite(pair.z1.value))
            return false;
        const double p = pair.p1.value.re;
        const double z = pair.z1.value.re;
        if (!(math::Abs(p) < kMaxPoleRadius))
            return false;
        // H(z) = (1 - z * z^-1) / (1 - p * z^-1).
        b.b0 = 1.0;
        b.b1 = -z;
        b.b2 = 0.0;
        b.a1 = -p;
        b.a2 = 0.0;
        if (!IsJuryStable(b.a1, b.a2))
            return false;
        poleRadiusOut = math::Abs(p);
        bOut = b;
        return true;
    }

    const math::Complex p1 = pair.p1.value;
    const math::Complex p2 = pair.p2.value;
    const math::Complex z1 = pair.z1.value;
    const math::Complex z2 = pair.z2.value;
    if (!math::IsFinite(p1) || !math::IsFinite(p2) || !math::IsFinite(z1) || !math::IsFinite(z2))
        return false;
    const double r1 = math::Abs(p1);
    const double r2 = math::Abs(p2);
    if (!(r1 < kMaxPoleRadius && r2 < kMaxPoleRadius))
        return false;

    if (math::Abs(p1.im) > 1.0e-12 * math::Max(1.0, math::Abs(p1.re)))
    {
        b.a1 = -2.0 * p1.re;
        b.a2 = math::Norm(p1);
        poleRadiusOut = r1;
    }
    else
    {
        b.a1 = -(p1.re + p2.re);
        b.a2 = p1.re * p2.re;
        poleRadiusOut = math::Max(r1, r2);
    }

    if (!IsJuryStable(b.a1, b.a2))
        return false;

    b.b0 = 1.0;
    if (math::Abs(z1.im) > 1.0e-12 * math::Max(1.0, math::Abs(z1.re)))
    {
        b.b1 = -2.0 * z1.re;
        b.b2 = math::Norm(z1);
    }
    else
    {
        b.b1 = -(z1.re + z2.re);
        b.b2 = z1.re * z2.re;
    }
    bOut = b;
    return true;
}

inline bool RealizeDigitalLayout(const PoleZeroLayout<2 * kIirMaxOrder>& digital,
                                 IirSosLayout<kIirMaxSections>& out) noexcept
{
    out = {};
    const int nSec = digital.NumPairs();
    if (nSec <= 0 || nSec > kIirMaxSections)
        return false;

    std::array<double, kIirMaxSections> radii {};
    for (int i = 0; i < nSec; ++i)
    {
        if (!SectionFromDigitalPair(digital.pairs[static_cast<std::size_t>(i)],
                                    out.sections[static_cast<std::size_t>(i)],
                                    radii[static_cast<std::size_t>(i)]))
        {
            out = {};
            return false;
        }
    }

    // Order sections by ascending pole radius (lowest Q first, highest Q last)
    // to minimize internal peaking in TDF-II cascades.
    for (int i = 1; i < nSec; ++i)
    {
        const Biquad keySec = out.sections[static_cast<std::size_t>(i)];
        const double keyRad = radii[static_cast<std::size_t>(i)];
        int j = i - 1;
        while (j >= 0 && radii[static_cast<std::size_t>(j)] > keyRad)
        {
            out.sections[static_cast<std::size_t>(j + 1)] = out.sections[static_cast<std::size_t>(j)];
            radii[static_cast<std::size_t>(j + 1)] = radii[static_cast<std::size_t>(j)];
            --j;
        }
        out.sections[static_cast<std::size_t>(j + 1)] = keySec;
        radii[static_cast<std::size_t>(j + 1)] = keyRad;
    }

    out.numSections = static_cast<std::size_t>(nSec);
    out.order = digital.numPoles;

    // Normalize each section individually at digital.normalW (when non-vanishing)
    // and distribute the target gain evenly across sections so internal states stay
    // well-scaled even for 10th-order low-cutoff or narrowband filters.
    const double normFreq = digital.normalW / math::kTwoPi;
    const math::Complex z1 = math::ExpI(-digital.normalW);
    const math::Complex z2 = math::ExpI(-2.0 * digital.normalW);
    const double perStageGain = math::Pow(math::Max(digital.normalGain, 1.0e-30), 1.0 / static_cast<double>(nSec));

    for (std::size_t i = 0; i < out.numSections; ++i)
    {
        Biquad& s = out.sections[i];
        const math::Complex num = math::Complex(s.b0, 0.0) + s.b1 * z1 + s.b2 * z2;
        const math::Complex den = math::Complex(1.0, 0.0) + s.a1 * z1 + s.a2 * z2;
        const double mag = math::Abs(num / den);
        if (mag > 1.0e-12 && math::IsFinite(mag))
        {
            const double scale = perStageGain / mag;
            s.b0 *= scale;
            s.b1 *= scale;
            s.b2 *= scale;
        }
    }

    // Apply residual overall gain correction distributed geometrically.
    const double totalMag = out.Magnitude(normFreq);
    if (!(totalMag > 1.0e-300 && math::IsFinite(totalMag)))
        return false;
    const double residual = digital.normalGain / totalMag;
    if (math::Abs(residual - 1.0) > 1.0e-15)
    {
        const double stageCorr = math::Pow(residual, 1.0 / static_cast<double>(nSec));
        for (std::size_t i = 0; i < out.numSections; ++i)
        {
            out.sections[i].b0 *= stageCorr;
            out.sections[i].b1 *= stageCorr;
            out.sections[i].b2 *= stageCorr;
        }
    }

    out.valid = true;
    if (!out.AllPolesStable(1.0))
    {
        out = {};
        return false;
    }
    return true;
}

inline IirSosLayout<kIirMaxSections> MakeUnityLayout(int order) noexcept
{
    IirSosLayout<kIirMaxSections> layout {};
    layout.numSections = 1;
    layout.order = order;
    layout.sections[0] = {};
    layout.valid = true;
    return layout;
}

} // namespace detail

// Unified classical IIR filter designer. Returns an IirSosLayout with valid == true
// on success; invalid parameters (order outside [1, kIirMaxOrder], fc <= 0 or >= fs/2,
// band edges outside (0, fs/2), NaN/non-positive ripple/stopband, or unsupported
// family/response combinations such as Bessel/Legendre shelves) return valid == false
// with unity bypass sections.
inline IirSosLayout<kIirMaxSections> DesignIir(const IirSpec& spec) noexcept
{
    IirSosLayout<kIirMaxSections> result {};
    if (spec.order < 1 || spec.order > kIirMaxOrder)
        return result;
    if (!math::IsFinite(spec.sampleRate) || !(spec.sampleRate > 0.0)
        || !math::IsFinite(spec.cutoffHz) || !(spec.cutoffHz > 0.0))
        return result;

    const int order = spec.order;
    const double fcNorm = spec.cutoffHz / spec.sampleRate;
    if (!math::IsFinite(fcNorm) || !(fcNorm >= 1.0e-6 && fcNorm < 0.499))
        return result;

    const bool isBand = (spec.response == IirResponse::BandPass
                         || spec.response == IirResponse::BandStop
                         || spec.response == IirResponse::BandShelf);
    const bool isShelf = (spec.response == IirResponse::LowShelf
                          || spec.response == IirResponse::HighShelf
                          || spec.response == IirResponse::BandShelf);

    double fwNorm = 0.0;
    if (isBand)
    {
        if (!math::IsFinite(spec.widthHz) || !(spec.widthHz > 0.0))
            return result;
        fwNorm = spec.widthHz / spec.sampleRate;
        if (!math::IsFinite(fwNorm) || !(fwNorm >= 1.0e-6))
            return result;
        const double fLow = fcNorm - 0.5 * fwNorm;
        const double fHigh = fcNorm + 0.5 * fwNorm;
        if (!(fLow >= 1.0e-6 && fHigh <= 0.499))
            return result;
    }

    if (isShelf)
    {
        if (!math::IsFinite(spec.gainDb))
            return result;
        if (spec.family == IirFamily::Legendre || spec.family == IirFamily::Bessel)
            return result;
        if (spec.family == IirFamily::ChebyshevI || spec.family == IirFamily::Elliptic)
        {
            if (!math::IsFinite(spec.rippleDb) || !(spec.rippleDb > 0.0))
                return result;
        }
        if (spec.family == IirFamily::ChebyshevII || spec.family == IirFamily::Elliptic)
        {
            if (!math::IsFinite(spec.stopbandRippleDb) || spec.stopbandRippleDb < 0.0)
                return result;
            if (spec.family == IirFamily::ChebyshevII && spec.stopbandRippleDb == 0.0
                && (!math::IsFinite(spec.rippleDb) || !(spec.rippleDb > 0.0)))
                return result;
        }
        const double gainClamped = math::Clamp(spec.gainDb, -80.0, 80.0);
        if (math::Abs(gainClamped) < 1.0e-7)
            return detail::MakeUnityLayout(isBand ? 2 * order : order);
    }

    detail::PoleZeroLayout<kIirMaxOrder> analog {};
    bool ok = false;
    if (isShelf)
    {
        const double gainDb = math::Clamp(spec.gainDb, -80.0, 80.0);
        switch (spec.family)
        {
        case IirFamily::Butterworth:
            ok = detail::DesignButterworthLowShelf(order, gainDb, analog);
            break;
        case IirFamily::ChebyshevI:
            ok = detail::DesignChebyshevILowShelf(order, gainDb, spec.rippleDb, analog);
            break;
        case IirFamily::ChebyshevII:
        {
            const double stopRipple = (spec.stopbandRippleDb > 0.0) ? spec.stopbandRippleDb : spec.rippleDb;
            ok = detail::DesignChebyshevIILowShelf(order, gainDb, stopRipple, analog);
            break;
        }
        case IirFamily::Elliptic:
            ok = detail::DesignEllipticLowShelf(order, gainDb, spec.rippleDb, spec.stopbandRippleDb, analog);
            break;
        case IirFamily::Bessel:
        case IirFamily::Legendre:
        default:
            ok = false;
            break;
        }
    }
    else
    {
        switch (spec.family)
        {
        case IirFamily::Butterworth:
            ok = detail::DesignButterworthLowPass(order, analog);
            break;
        case IirFamily::ChebyshevI:
            if (!math::IsFinite(spec.rippleDb) || !(spec.rippleDb > 0.0) || spec.rippleDb > 40.0)
                return result;
            ok = detail::DesignChebyshevILowPass(order, spec.rippleDb, analog);
            break;
        case IirFamily::ChebyshevII:
            if (!math::IsFinite(spec.stopbandDb) || !(spec.stopbandDb > 0.0) || spec.stopbandDb > 160.0)
                return result;
            ok = detail::DesignChebyshevIILowPass(order, spec.stopbandDb, analog);
            break;
        case IirFamily::Elliptic:
            if (!math::IsFinite(spec.selectivity) || spec.selectivity < 0.0)
                return result;
            ok = detail::DesignEllipticLowPass(order, spec.rippleDb, spec.stopbandDb, spec.selectivity, analog);
            break;
        case IirFamily::Bessel:
            if (spec.besselNorm != BesselNorm::Magnitude && spec.besselNorm != BesselNorm::Delay)
                return result;
            ok = detail::DesignBesselLowPass(order, spec.besselNorm, analog);
            break;
        case IirFamily::Legendre:
            ok = detail::DesignLegendreLowPass(order, analog);
            break;
        default:
            ok = false;
            break;
        }
    }

    if (!ok)
        return result;

    detail::PoleZeroLayout<2 * kIirMaxOrder> digital {};
    switch (spec.response)
    {
    case IirResponse::LowPass:
    case IirResponse::LowShelf:
        detail::TransformLowPass(fcNorm, analog, digital);
        break;
    case IirResponse::HighPass:
    case IirResponse::HighShelf:
        detail::TransformHighPass(fcNorm, analog, digital);
        break;
    case IirResponse::BandPass:
        detail::TransformBandPass(fcNorm, fwNorm, false, analog, digital);
        break;
    case IirResponse::BandShelf:
        detail::TransformBandPass(fcNorm, fwNorm, true, analog, digital);
        break;
    case IirResponse::BandStop:
        detail::TransformBandStop(fcNorm, fwNorm, analog, digital);
        break;
    default:
        return result;
    }

    if (!detail::RealizeDigitalLayout(digital, result))
        return {};
    return result;
}

// Convenience family-specific design helpers.
inline IirSosLayout<kIirMaxSections> DesignButterworth(IirResponse response, int order, double sampleRate,
                                                       double cutoffHz, double widthHz = 0.0,
                                                       double gainDb = 0.0) noexcept
{
    IirSpec spec {};
    spec.family = IirFamily::Butterworth;
    spec.response = response;
    spec.order = order;
    spec.sampleRate = sampleRate;
    spec.cutoffHz = cutoffHz;
    spec.widthHz = widthHz;
    spec.gainDb = gainDb;
    return DesignIir(spec);
}

inline IirSosLayout<kIirMaxSections> DesignChebyshevI(IirResponse response, int order, double sampleRate,
                                                      double cutoffHz, double rippleDb,
                                                      double widthHz = 0.0, double gainDb = 0.0) noexcept
{
    IirSpec spec {};
    spec.family = IirFamily::ChebyshevI;
    spec.response = response;
    spec.order = order;
    spec.sampleRate = sampleRate;
    spec.cutoffHz = cutoffHz;
    spec.widthHz = widthHz;
    spec.rippleDb = rippleDb;
    spec.gainDb = gainDb;
    return DesignIir(spec);
}

inline IirSosLayout<kIirMaxSections> DesignChebyshevII(IirResponse response, int order, double sampleRate,
                                                       double cutoffHz, double stopbandOrRippleDb,
                                                       double widthHz = 0.0, double gainDb = 0.0) noexcept
{
    IirSpec spec {};
    spec.family = IirFamily::ChebyshevII;
    spec.response = response;
    spec.order = order;
    spec.sampleRate = sampleRate;
    spec.cutoffHz = cutoffHz;
    spec.widthHz = widthHz;
    const bool isShelf = (response == IirResponse::LowShelf
                          || response == IirResponse::HighShelf
                          || response == IirResponse::BandShelf);
    if (isShelf)
        spec.stopbandRippleDb = stopbandOrRippleDb;
    else
        spec.stopbandDb = stopbandOrRippleDb;
    spec.gainDb = gainDb;
    return DesignIir(spec);
}

inline IirSosLayout<kIirMaxSections> DesignElliptic(IirResponse response, int order, double sampleRate,
                                                    double cutoffHz, double rippleDb, double stopbandOrRippleDb,
                                                    double widthHz = 0.0, double gainDb = 0.0,
                                                    double selectivity = 0.0) noexcept
{
    IirSpec spec {};
    spec.family = IirFamily::Elliptic;
    spec.response = response;
    spec.order = order;
    spec.sampleRate = sampleRate;
    spec.cutoffHz = cutoffHz;
    spec.widthHz = widthHz;
    spec.rippleDb = rippleDb;
    const bool isShelf = (response == IirResponse::LowShelf
                          || response == IirResponse::HighShelf
                          || response == IirResponse::BandShelf);
    if (isShelf)
        spec.stopbandRippleDb = stopbandOrRippleDb;
    else
        spec.stopbandDb = stopbandOrRippleDb;
    spec.gainDb = gainDb;
    spec.selectivity = selectivity;
    return DesignIir(spec);
}

inline IirSosLayout<kIirMaxSections> DesignBessel(IirResponse response, int order, double sampleRate,
                                                  double cutoffHz, double widthHz = 0.0, double gainDb = 0.0,
                                                  BesselNorm norm = BesselNorm::Magnitude) noexcept
{
    IirSpec spec {};
    spec.family = IirFamily::Bessel;
    spec.response = response;
    spec.order = order;
    spec.sampleRate = sampleRate;
    spec.cutoffHz = cutoffHz;
    spec.widthHz = widthHz;
    spec.gainDb = gainDb;
    spec.besselNorm = norm;
    return DesignIir(spec);
}

inline IirSosLayout<kIirMaxSections> DesignLegendre(IirResponse response, int order, double sampleRate,
                                                    double cutoffHz, double widthHz = 0.0) noexcept
{
    IirSpec spec {};
    spec.family = IirFamily::Legendre;
    spec.response = response;
    spec.order = order;
    spec.sampleRate = sampleRate;
    spec.cutoffHz = cutoffHz;
    spec.widthHz = widthHz;
    return DesignIir(spec);
}

} // namespace protocodus::dsp::filters
