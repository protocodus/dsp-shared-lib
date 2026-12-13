#pragma once

// Noise and random draws for the audio path: SplitMix64 (Steele, Lea and
// Flood, "Fast splittable pseudorandom number generators", OOPSLA 2014,
// with Vigna's published constants), and a ziggurat Gaussian.
//
// SplitMix64 was chosen over the portfolio's xorshift32, xorshift64,
// xorshift64* and LCGs because it is the only one whose state moves by a
// constant per draw. So Skip(n) jumps n draws exactly in one addition (catch
// a silent voice up, or reach the value at any index for a fixed per-key or
// per-pipe character), and the draw itself is the fastest of them: the state
// chain is one addition and the mixing overlaps from draw to draw (0.97 ns
// a draw against xorshift32's 1.6 and the LCG's 1.15). Its output passes
// BigCrush, where a power-of-two LCG's low bits are short cycles (bit k
// repeats every 2^(k+1) draws).
//
// Gathered from Ceres's Random (SplitMix64 with skip), YouKnow's OTA shot
// noise (the ziggurat), and the xorshift and LCG noise of Acukoto, Aculyre,
// Aculele, Acustra, Electry, Keyra, Oregana, Respira, Binaurel, Remit and
// Retra.

#include "ProtocodusDSP/Math/ConstexprMath.h"
#include "ProtocodusDSP/Math/FastMath.h"

#include <cstdint>

// The ziggurat's rare branch must stay a branch: inlined, clang computes it
// on every draw, logarithms included.
#if defined(_MSC_VER)
#define PROTOCODUSDSP_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define PROTOCODUSDSP_NOINLINE __attribute__((noinline))
#else
#define PROTOCODUSDSP_NOINLINE
#endif

namespace protocodus::dsp::math {

namespace detail {

constexpr std::uint64_t kSplitMixGamma = 0x9e3779b97f4a7c15u;

// SplitMix64's output function, a bijection of 64-bit words.
constexpr std::uint64_t SplitMix(std::uint64_t z) noexcept
{
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9u;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebu;
    return z ^ (z >> 31);
}

// Keep the midpoint mapping of the high 53 bits. The top midpoint is
// 1 - 2^-54, which rounds to 1 in binary64. Limit only that cell so the
// draw and its complement stay positive, including for all-ones input.
constexpr double OpenUnit(std::uint64_t bits) noexcept
{
    const double midpoint = (static_cast<double>(bits >> 11) + 0.5) * 0x1.0p-53;
    return Min(midpoint, 0x1.fffffffffffffp-1);
}

// Marsaglia and Tsang's ziggurat ("The Ziggurat Method for Generating
// Random Variables", J. Stat. Softw. 5(8), 2000) in Doornik's layout ("An
// Improved Ziggurat Method to Generate Normal Random Samples", 2005): 128
// layers of equal area kArea under exp(-x^2/2), edge[0] = kArea / f(kTail),
// edge[1] = kTail, each further edge where the layer above closes its area,
// edge[128] = 0. kTail and kArea are the published pair for 128 layers.
} // namespace detail

struct Ziggurat
{
    static constexpr int kLayers = 128;
    static constexpr double kTail = 3.442619855899;
    static constexpr double kArea = 9.91256303526217e-3;
    double edge[kLayers + 1] = {};
    double density[kLayers + 1] = {}; // exp(-edge^2 / 2)
    double core[kLayers] = {};        // edge[i + 1] / edge[i]: below it a layer always accepts

    // Standard normal (mean 0, variance 1) from any uniform bit generator of
    // 64-bit words, or of 32-bit words (two to a word).
    template <typename NextWord>
    static double Gaussian(NextWord&& nextWord) noexcept;

    template <typename NextWord>
    static double Sample(NextWord&& nextWord) noexcept
    {
        return Gaussian(nextWord);
    }
};

namespace detail {

using math::Ziggurat;

constexpr Ziggurat MakeZiggurat() noexcept
{
    Ziggurat z;
    const auto f = [](double x) { return ConstexprExp(-0.5 * x * x); };
    z.edge[0] = Ziggurat::kArea / f(Ziggurat::kTail);
    z.edge[1] = Ziggurat::kTail;
    for (int i = 2; i < Ziggurat::kLayers; ++i)
        z.edge[i] = ConstexprSqrt(-2.0 * ConstexprLog(Ziggurat::kArea / z.edge[i - 1] + f(z.edge[i - 1])));
    z.edge[Ziggurat::kLayers] = 0.0;
    for (int i = 0; i <= Ziggurat::kLayers; ++i)
        z.density[i] = f(z.edge[i]);
    for (int i = 0; i < Ziggurat::kLayers; ++i)
        z.core[i] = z.edge[i + 1] / z.edge[i];
    return z;
}

inline constexpr Ziggurat kZiggurat = MakeZiggurat();

// The next 64-bit word from a generator of 64-bit words, or two draws of one
// that returns 32 (an xorshift32), high word first. Cast alone, a 32-bit word
// would leave the top bits, which set the abscissa, at 0, and every Gaussian
// within 1e-9 of 0. A 32-bit generator must fill all 32 bits.
template <typename NextWord>
inline std::uint64_t NextWord64(NextWord& next) noexcept
{
    constexpr std::size_t bytes = sizeof(decltype(next()));
    static_assert(bytes == 8 || bytes == 4, "the ziggurat needs a generator of 64-bit or 32-bit words");
    if constexpr (bytes == 8)
        return static_cast<std::uint64_t>(next());
    else
    {
        const std::uint64_t high = static_cast<std::uint32_t>(next());
        return (high << 32) | static_cast<std::uint32_t>(next());
    }
}

// A layer from the word's low 7 bits and a signed abscissa from its top 53:
// (j + 1/2) / 2^52 in (-1, 1), symmetric, never 0.
struct ZigguratProposal
{
    int layer;
    double u;
};

constexpr ZigguratProposal Propose(std::uint64_t word) noexcept
{
    return {static_cast<int>(word & 127u),
            (static_cast<double>(static_cast<std::int64_t>(word) >> 11) + 0.5) * 0x1.0p-52};
}

// The ziggurat beyond a layer's core, about 1.2% of draws, taking any further
// 64-bit uniform words from `more`. Each attempt is an independent trial of
// the exact method; after 8 rejected attempts (probability below 1e-17) or 16
// rejected tail proposals (below 1e-19) the last proposal is returned, which
// bounds the work.
template <typename NextWord>
PROTOCODUSDSP_NOINLINE inline double GaussianBeyondCore(std::uint64_t word, NextWord&& more) noexcept
{
    const Ziggurat& z = kZiggurat;
    ZigguratProposal p = Propose(word);
    double x = 0.0;
    for (int attempt = 0; attempt < 8; ++attempt)
    {
        if (attempt > 0)
        {
            p = Propose(NextWord64(more));
            if (Abs(p.u) < z.core[p.layer])
                return p.u * z.edge[p.layer];
        }
        if (p.layer == 0)
        {
            // Marsaglia's tail beyond kTail (the same paper): an exponential
            // proposal accepted against the Gaussian.
            double excess = 0.0;
            for (int proposal = 0; proposal < 16; ++proposal)
            {
                excess = -Log(OpenUnit(NextWord64(more))) / Ziggurat::kTail;
                if (-2.0 * Log(OpenUnit(NextWord64(more))) >= excess * excess)
                    break;
            }
            return Copysign(Ziggurat::kTail + excess, p.u);
        }
        // The wedge between the layer's core and its edge: a uniform height
        // within the layer, accepted under the curve.
        x = p.u * z.edge[p.layer];
        const double height = z.density[p.layer]
                              + OpenUnit(NextWord64(more)) * (z.density[p.layer + 1] - z.density[p.layer]);
        if (height < Exp(-0.5 * x * x))
            return x;
    }
    return x;
}

} // namespace detail

template <typename NextWord>
inline double Ziggurat::Gaussian(NextWord&& nextWord) noexcept
{
    const std::uint64_t word = detail::NextWord64(nextWord);
    const detail::ZigguratProposal p = detail::Propose(word);
    if (Abs(p.u) < detail::kZiggurat.core[p.layer])
        return p.u * detail::kZiggurat.edge[p.layer];
    return detail::GaussianBeyondCore(word, nextWord);
}

// Standard normal (mean 0, variance 1) from one 64-bit word whose bits are
// uniform and independent, for a product that keeps its own stream of words
// and needs each Gaussian to take exactly one of them (so skipping n words
// passes n Gaussians). The ziggurat's rare further words come from a
// SplitMix stream keyed by this word, not from the product's stream; that is
// what Ziggurat::Gaussian(nextWord) does instead. Random::Gaussian is this
// on Next().
inline double GaussianOf(std::uint64_t word) noexcept
{
    const detail::ZigguratProposal p = detail::Propose(word);
    if (Abs(p.u) < detail::kZiggurat.core[p.layer])
        return p.u * detail::kZiggurat.edge[p.layer];
    std::uint64_t key = word;
    return detail::GaussianBeyondCore(word, [&key]() noexcept {
        key += detail::kSplitMixGamma;
        return detail::SplitMix(key);
    });
}

class Random
{
public:
    // Any seed: it is mixed first, so seeds 1, 2, 3, or a seed and the seed
    // with a few bits flipped, start unrelated streams.
    constexpr explicit Random(std::uint64_t seed = 0) noexcept : state(detail::SplitMix(seed)) {}

    // Resume a saved SplitMix64 counter, including zero, without applying
    // the constructor's seed permutation a second time.
    static constexpr Random FromState(std::uint64_t counter) noexcept
    {
        Random random;
        random.state = counter;
        return random;
    }

    constexpr std::uint64_t Next() noexcept
    {
        state += detail::kSplitMixGamma;
        return detail::SplitMix(state);
    }

    // Exactly as if Next() (or any of the draws below, one each) had been
    // called n times. Random(seed) then Skip(i) gives the i-th draw directly.
    constexpr void Skip(std::uint64_t n) noexcept { state += n * detail::kSplitMixGamma; }

    // Open interval (0, 1), safe for Log(u) and Log(1 - u).
    constexpr double Uniform() noexcept { return detail::OpenUnit(Next()); }

    // One draw mapped to the open interval (-1, 1).
    constexpr double Bipolar() noexcept { return 2.0 * Uniform() - 1.0; }

    // Standard normal (mean 0, variance 1), from one draw.
    double Gaussian() noexcept { return GaussianOf(Next()); }

    // Clamped normal sample in [-limitSigma, +limitSigma], from one draw.
    inline double BoundedGaussian(double limitSigma) noexcept;

private:
    std::uint64_t state;
};

// Standard normal clamped to [-limitSigma, +limitSigma] (returns 0 if limitSigma <= 0 or NaN).
inline double BoundedGaussianOf(std::uint64_t word, double limitSigma) noexcept
{
    if (!(limitSigma > 0.0))
        return 0.0;
    const double g = GaussianOf(word);
    return g < -limitSigma ? -limitSigma : (g > limitSigma ? limitSigma : g);
}

inline double Random::BoundedGaussian(double limitSigma) noexcept
{
    return BoundedGaussianOf(Next(), limitSigma);
}

// For calibrated streams that need the (13, 7, 17) xorshift64 transition
// and two draws per normal. No cached spare sample. Each draw uses 53 bits.
class BoxMullerNoise
{
public:
    constexpr void Seed(std::uint64_t seed) noexcept { state_ = seed ? seed : kSeed; }

    // Uniform in [-1, 1).
    constexpr double Bipolar() noexcept
    {
        return static_cast<double>(Next() >> 11) * 0x1.0p-52 - 1.0;
    }

    // Standard normal, clipped to three deviations. The radius uses (0, 1]
    // to avoid log(0), then the second word supplies the phase.
    double ClippedGaussian() noexcept
    {
        const double u = (static_cast<double>(Next() >> 11) + 1.0) * 0x1.0p-53;
        return Clamp(Sqrt(-2.0 * Log(u)) * Cos(kPi * Bipolar()), -3.0, 3.0);
    }

private:
    static constexpr std::uint64_t kSeed = 0x9e3779b97f4a7c15ull;
    std::uint64_t state_ = kSeed;

    constexpr std::uint64_t Next() noexcept
    {
        state_ ^= state_ << 13;
        state_ ^= state_ >> 7;
        state_ ^= state_ << 17;
        return state_;
    }
};

} // namespace protocodus::dsp::math
