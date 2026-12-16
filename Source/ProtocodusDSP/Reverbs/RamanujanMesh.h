#pragma once

// Sparse waveguide scattering network built on deterministic simple,
// connected, nonbipartite 4-regular Ramanujan graphs (Vertices in {8, 12, 16}).
//
// Each vertex runs an orthogonal 4x4 Float4 Grover/Householder scatterer
// (G = 0.5 * 1*1^T - I_4), and each undirected graph edge hosts bidirectional
// prime-spaced delay lines with length-proportional RT60 attenuation and
// per-vertex 1-pole HF damping. Because every nontrivial adjacency eigenvalue
// satisfies |lambda| < 2*sqrt(3) (~3.4641) and lambda_min > -4 (nonbipartite),
// the mesh maximizes echo-density buildup per hop at O(V) cost without
// bipartite alternating-sign flutter.
//
// [reported] Source: https://github.com/openai/math (family 178:
// https://github.com/openai/math/blob/main/CONTENTS.md#family-178).
// A. Lubotzky, R. Phillips, P. Sarnak (1988), Combinatorica 8; A. Marcus,
// D. A. Spielman, N. Srivastava (2015); deterministic nonbipartite d-regular
// Ramanujan graphs (2026); embedded V = 8, 12, 16 topologies verified to
// max|lambda_nontrivial| = 2.7321, 2.5648, 2.8111 < 2*sqrt(3).
//
// Real-time invariants:
//   - Caller-supplied flat float storage (zero heap allocations).
//   - O(1) audio-thread-safe Reset() via per-line validity horizons.
//   - Non-finite inputs sanitized to 0; IsSilent() re-enters true after drain.
//
// Header-only C++17, zero <cmath>/<cstring>, zero load-time globals, alignof <= 8.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace protocodus::dsp::reverbs {

// Exact orthogonal 4x4 Grover / Householder scattering: 0.5 * sum(in) - in.
[[nodiscard]] inline math::Float4 ScatterGrover4(math::Float4 in) noexcept
{
    const float halfSum = 0.5f * math::Sum(in);
    return math::Float4::Splat(halfSum) - in;
}

template <int Vertices>
struct RamanujanGraph4;

template <>
struct RamanujanGraph4<8>
{
    static constexpr int kVertices = 8;
    static constexpr int kDegree = 4;
    static constexpr int kEdges = 16;
    static constexpr int kHalfEdges = 32;
    // Verified max|lambda_nontrivial| = 2.732051 < 2*sqrt(3), lambda_min = -2.732051.
    static constexpr std::array<int, 32> kOppositePort {{
        8, 16, 24, 28, 9, 12, 17, 20, 0, 4, 21, 25, 5, 18, 22, 26,
        1, 6, 13, 29, 7, 10, 14, 30, 2, 11, 15, 31, 3, 19, 23, 27
    }};
    static constexpr std::array<int, 32> kEdgeIndex {{
        0, 1, 2, 3, 4, 5, 6, 7, 0, 4, 8, 9, 5, 10, 11, 12,
        1, 6, 10, 13, 7, 8, 11, 14, 2, 9, 12, 15, 3, 13, 14, 15
    }};
};

template <>
struct RamanujanGraph4<12>
{
    static constexpr int kVertices = 12;
    static constexpr int kDegree = 4;
    static constexpr int kEdges = 24;
    static constexpr int kHalfEdges = 48;
    // Verified max|lambda_nontrivial| = 2.564787 < 2*sqrt(3), lambda_min = -2.564787.
    static constexpr std::array<int, 48> kOppositePort {{
        4, 8, 32, 44, 0, 9, 20, 24, 1, 5, 21, 40, 25, 28, 41, 45,
        26, 33, 36, 42, 6, 10, 29, 37, 7, 12, 16, 38, 13, 22, 34, 46,
        2, 17, 30, 39, 18, 23, 27, 35, 11, 14, 19, 47, 3, 15, 31, 43
    }};
    static constexpr std::array<int, 48> kEdgeIndex {{
        0, 1, 2, 3, 0, 4, 5, 6, 1, 4, 7, 8, 9, 10, 11, 12,
        13, 14, 15, 16, 5, 7, 17, 18, 6, 9, 13, 19, 10, 17, 20, 21,
        2, 14, 20, 22, 15, 18, 19, 22, 8, 11, 16, 23, 3, 12, 21, 23
    }};
};

template <>
struct RamanujanGraph4<16>
{
    static constexpr int kVertices = 16;
    static constexpr int kDegree = 4;
    static constexpr int kEdges = 32;
    static constexpr int kHalfEdges = 64;
    // Verified max|lambda_nontrivial| = 2.811135 < 2*sqrt(3), lambda_min = -2.811135.
    static constexpr std::array<int, 64> kOppositePort {{
        4, 16, 48, 60, 0, 8, 24, 28, 5, 25, 40, 44, 20, 29, 32, 36,
        1, 26, 41, 49, 12, 42, 52, 61, 6, 9, 17, 33, 7, 13, 34, 37,
        14, 27, 30, 45, 15, 31, 50, 53, 10, 18, 21, 54, 11, 35, 56, 62,
        2, 19, 38, 57, 22, 39, 43, 58, 46, 51, 55, 63, 3, 23, 47, 59
    }};
    static constexpr std::array<int, 64> kEdgeIndex {{
        0, 1, 2, 3, 0, 4, 5, 6, 4, 7, 8, 9, 10, 11, 12, 13,
        1, 14, 15, 16, 10, 17, 18, 19, 5, 7, 14, 20, 6, 11, 21, 22,
        12, 20, 21, 23, 13, 22, 24, 25, 8, 15, 17, 26, 9, 23, 27, 28,
        2, 16, 24, 29, 18, 25, 26, 30, 27, 29, 30, 31, 3, 19, 28, 31
    }};
};

namespace detail {

// Prime delays (in 48 kHz reference samples) spread logarithmically from ~3.7 ms
// to ~33 ms, avoiding golden-ratio and small-integer resonances.
inline constexpr std::array<int, 32> kRamanujanBaseDelays48k {{
    179, 211, 241, 277, 313, 353, 397, 439,
    487, 541, 599, 653, 709, 769, 829, 887,
    953, 1019, 1087, 1151, 1217, 1283, 1361, 1433,
    1499, 1567, 1637, 1709, 1783, 1847, 1913, 1979
}};

} // namespace detail

template <int Vertices = 12>
class RamanujanMesh
{
    static_assert(Vertices == 8 || Vertices == 12 || Vertices == 16,
                  "RamanujanMesh Vertices must be 8, 12, or 16");

public:
    using Graph = RamanujanGraph4<Vertices>;
    static constexpr int kVertices = Graph::kVertices;
    static constexpr int kDegree = Graph::kDegree;
    static constexpr int kEdges = Graph::kEdges;
    static constexpr int kHalfEdges = Graph::kHalfEdges;
    static constexpr double kMinSampleRate = 1000.0;
    static constexpr double kMaxSampleRate = 1536000.0;
    static constexpr double kMinSizeScale = 0.25;
    static constexpr double kMaxSizeScale = 4.0;
    static constexpr int kMaxLineDelay = 1 << 20;

    // Required floats of caller-owned storage for the given sampleRate and sizeScale.
    static std::size_t RequiredSamples(double sampleRate, double sizeScale = 1.0) noexcept
    {
        const double sr = SanitizeRate(sampleRate);
        const double sc = SanitizeScale(sizeScale);
        std::size_t total = 0;
        for (int p = 0; p < kHalfEdges; ++p)
            total += static_cast<std::size_t>(ComputePortDelay(p, sr, sc));
        return total;
    }

    // Configures RT60 decay time in seconds (0 = instant, capped to [0, 120] s).
    // Safe to call before or after Prepare().
    void SetDecaySeconds(double rt60Seconds) noexcept
    {
        if (!math::IsFinite(rt60Seconds))
            return;
        decaySeconds_ = math::Clamp(rt60Seconds, 0.0, 120.0);
        if (prepared_)
            UpdateCoefficients();
    }

    // Configures per-vertex 1-pole lowpass damping cutoff (clamped to (0, 0.495 * fs)).
    // Safe to call before or after Prepare().
    void SetDampingHz(double cutoffHz) noexcept
    {
        if (!math::IsFinite(cutoffHz) || cutoffHz <= 0.0)
            return;
        dampingHz_ = cutoffHz;
        if (prepared_)
            UpdateCoefficients();
    }

    // Configures room scale multiplier [0.25, 4.0] applied on Prepare().
    // Safe to call before or after Prepare().
    void SetSize(double sizeScale) noexcept
    {
        if (!math::IsFinite(sizeScale))
            return;
        sizeScale_ = SanitizeScale(sizeScale);
    }

    // Enables exact unity feedback with no HF damping (useful for lossless energy tests).
    // Safe to call before or after Prepare().
    void SetLossless(bool lossless) noexcept
    {
        lossless_ = lossless;
        if (prepared_)
            UpdateCoefficients();
    }

    void Prepare(double sampleRate) noexcept
    {
        sampleRate_ = SanitizeRate(sampleRate);
        std::size_t offset = 0;
        int maxLen = 1;
        for (int p = 0; p < kHalfEdges; ++p)
        {
            const std::size_t idx = static_cast<std::size_t>(p);
            const int len = ComputePortDelay(p, sampleRate_, sizeScale_);
            lengths_[idx] = len;
            offsets_[idx] = offset;
            offset += static_cast<std::size_t>(len);
            if (len > maxLen)
                maxLen = len;
        }
        totalSamples_ = offset;
        maxDelay_ = maxLen;
        prepared_ = true;
        UpdateCoefficients();
        Reset();
    }

    // O(1) audio-thread-safe reset: resets write cursors, validity horizons,
    // damping states, and silence counter without touching caller memory.
    void Reset() noexcept
    {
        write_.fill(0);
        filled_.fill(0);
        lpState_.fill(0.0f);
        quietSamples_ = silenceHorizon();
    }

    // Optional setup-time zero-fill of caller storage.
    void Clear(float* memory) noexcept
    {
        Reset();
        if (memory != nullptr && totalSamples_ > 0u)
            math::MemSet(memory, 0, totalSamples_ * sizeof(float));
    }

    // Processes one stereo frame using caller-owned `memory` (>= TotalSamples() floats).
    void Process(float inL, float inR, float& outL, float& outR, float* memory) noexcept
    {
        const float cleanL = math::IsFinite(inL) ? inL : 0.0f;
        const float cleanR = math::IsFinite(inR) ? inR : 0.0f;
        if (!prepared_ || memory == nullptr)
        {
            outL = 0.0f;
            outR = 0.0f;
            return;
        }

        const int horizon = silenceHorizon();
        if (quietSamples_ >= horizon && cleanL == 0.0f && cleanR == 0.0f)
        {
            outL = 0.0f;
            outR = 0.0f;
            return;
        }

        // Read all kHalfEdges incoming samples (from each port's opposite half-edge).
        std::array<float, static_cast<std::size_t>(kHalfEdges)> incoming {};
        for (int p = 0; p < kHalfEdges; ++p)
        {
            const std::size_t opp = static_cast<std::size_t>(Graph::kOppositePort[static_cast<std::size_t>(p)]);
            const int len = lengths_[opp];
            if (filled_[opp] >= len)
            {
                const float* ring = memory + offsets_[opp];
                const float raw = ring[write_[opp]];
                incoming[static_cast<std::size_t>(p)] = math::IsFinite(raw) ? raw : 0.0f;
            }
            else
            {
                incoming[static_cast<std::size_t>(p)] = 0.0f;
            }
        }

        // Balanced orthogonal injection across vertices; scatter with Grover4,
        // apply 1-pole damping + RT60 edge gain, write outgoing half-edges, and tap stereo out.
        const float injScale = 0.5f / static_cast<float>(math::Sqrt(static_cast<double>(kVertices)));
        const float outScale = 1.0f / static_cast<float>(math::Sqrt(static_cast<double>(kVertices)));
        const float lpAlpha = lpAlpha_;
        const float lpOneMinus = 1.0f - lpAlpha;
        const bool lossless = lossless_;

        float sumL = 0.0f;
        float sumR = 0.0f;
        float maxActive = math::Max(math::Abs(cleanL), math::Abs(cleanR));

        for (int v = 0; v < kVertices; ++v)
        {
            const std::size_t base = static_cast<std::size_t>(v * 4);
            const math::Float4 in4 = math::Float4::Of(
                incoming[base],
                incoming[base + 1u],
                incoming[base + 2u],
                incoming[base + 3u]);

            // Alternate stereo injection polarities across vertices for decorrelation.
            const float signL = ((v & 1) == 0) ? 1.0f : -1.0f;
            const float signR = (((v >> 1) & 1) == 0) ? 1.0f : -1.0f;
            const float inj = (cleanL * signL + cleanR * signR) * injScale;

            const math::Float4 scattered = ScatterGrover4(in4) + math::Float4::Splat(inj);
            const float nodeSum = math::Sum(scattered);

            if ((v & 1) == 0)
                sumL += nodeSum * signR;
            else
                sumR += nodeSum * signL;

            // Per-port 1-pole HF damping (bypassed when lossless) + RT60 edge gain.
            for (int k = 0; k < 4; ++k)
            {
                const std::size_t p = base + static_cast<std::size_t>(k);
                float sample = scattered[k];
                if (!lossless)
                {
                    const float prev = lpState_[p];
                    const float filtered = lpAlpha * prev + lpOneMinus * sample;
                    lpState_[p] = math::FlushTiny(filtered, 1.0e-18f);
                    sample = lpState_[p];
                }
                else
                {
                    lpState_[p] = 0.0f;
                }
                sample *= gains_[p];
                sample = math::FlushTiny(sample, 1.0e-18f);
                const float mag = math::Abs(sample);
                if (mag > maxActive)
                    maxActive = mag;

                float* ring = memory + offsets_[p];
                const int w = write_[p];
                ring[w] = sample;
                const int nextW = w + 1;
                write_[p] = (nextW >= lengths_[p]) ? 0 : nextW;
                if (filled_[p] < lengths_[p])
                    ++filled_[p];
            }
        }

        outL = math::FlushTiny(sumL * outScale, 1.0e-18f);
        outR = math::FlushTiny(sumR * outScale, 1.0e-18f);

        if (maxActive <= 1.0e-12f && !lossless)
        {
            if (quietSamples_ < horizon)
                ++quietSamples_;
            if (quietSamples_ >= horizon)
                lpState_.fill(0.0f);
        }
        else
        {
            quietSamples_ = 0;
        }
    }

    void ProcessBlock(const float* inL,
                      const float* inR,
                      float* outL,
                      float* outR,
                      std::size_t frames,
                      float* memory) noexcept
    {
        if (outL == nullptr || outR == nullptr)
            return;
        for (std::size_t i = 0; i < frames; ++i)
        {
            const float l = (inL != nullptr) ? inL[i] : 0.0f;
            const float r = (inR != nullptr) ? inR[i] : 0.0f;
            Process(l, r, outL[i], outR[i], memory);
        }
    }

    bool IsSilent() const noexcept { return quietSamples_ >= silenceHorizon(); }
    bool IsPrepared() const noexcept { return prepared_; }
    std::size_t TotalSamples() const noexcept { return totalSamples_; }
    int DelaySamples(int halfEdge) const noexcept
    {
        return (halfEdge >= 0 && halfEdge < kHalfEdges)
            ? lengths_[static_cast<std::size_t>(halfEdge)]
            : 0;
    }

private:
    static double SanitizeRate(double sampleRate) noexcept
    {
        return (math::IsFinite(sampleRate) && sampleRate > 0.0)
            ? math::Clamp(sampleRate, kMinSampleRate, kMaxSampleRate)
            : 48000.0;
    }

    static double SanitizeScale(double sizeScale) noexcept
    {
        return (math::IsFinite(sizeScale) && sizeScale > 0.0)
            ? math::Clamp(sizeScale, kMinSizeScale, kMaxSizeScale)
            : 1.0;
    }

    static int ComputePortDelay(int halfEdge, double sampleRate, double sizeScale) noexcept
    {
        const int e = Graph::kEdgeIndex[static_cast<std::size_t>(halfEdge)];
        const int base = detail::kRamanujanBaseDelays48k[static_cast<std::size_t>(e % 32)];
        // Give opposite half-edges on the same undirected edge a slight prime offset
        // so forward and return wave paths differ.
        const bool isReturn = (Graph::kOppositePort[static_cast<std::size_t>(halfEdge)] < halfEdge);
        const double offsetSamples = isReturn ? 11.0 : 0.0;
        const double scaled = (static_cast<double>(base) + offsetSamples) * sizeScale * (sampleRate / 48000.0);
        return math::Clamp(math::RoundToInt(scaled), 2, kMaxLineDelay);
    }

    void UpdateCoefficients() noexcept
    {
        if (lossless_)
        {
            lpAlpha_ = 0.0f;
            gains_.fill(1.0f);
            return;
        }

        const double clampedCutoff = math::Clamp(dampingHz_, 1.0, 0.495 * sampleRate_);
        const double w = math::kTwoPi * clampedCutoff / sampleRate_;
        lpAlpha_ = static_cast<float>(math::Clamp(math::Exp(-w), 0.0, 0.9999));

        if (decaySeconds_ <= 0.0)
        {
            gains_.fill(0.0f);
            return;
        }

        constexpr double kLn1000 = 6.907755278982137;
        const double denom = decaySeconds_ * sampleRate_;
        for (int p = 0; p < kHalfEdges; ++p)
        {
            const std::size_t idx = static_cast<std::size_t>(p);
            const double exponent = -kLn1000 * static_cast<double>(lengths_[idx]) / denom;
            gains_[idx] = static_cast<float>(math::Clamp(math::Exp(exponent), 0.0, 1.0));
        }
    }

    int silenceHorizon() const noexcept { return maxDelay_ + 8; }

    bool prepared_ = false;
    bool lossless_ = false;
    double sampleRate_ = 48000.0;
    double decaySeconds_ = 2.2;
    double dampingHz_ = 6500.0;
    double sizeScale_ = 1.0;
    float lpAlpha_ = 0.0f;
    int maxDelay_ = 1;
    int quietSamples_ = 9;
    std::size_t totalSamples_ = 0;

    std::array<std::size_t, static_cast<std::size_t>(kHalfEdges)> offsets_ {};
    std::array<int, static_cast<std::size_t>(kHalfEdges)> lengths_ {};
    std::array<int, static_cast<std::size_t>(kHalfEdges)> write_ {};
    std::array<int, static_cast<std::size_t>(kHalfEdges)> filled_ {};
    std::array<float, static_cast<std::size_t>(kHalfEdges)> gains_ {};
    std::array<float, static_cast<std::size_t>(kHalfEdges)> lpState_ {};
};

static_assert(alignof(RamanujanMesh<8>) <= 8, "RamanujanMesh<8> alignment must stay <= 8 bytes");
static_assert(alignof(RamanujanMesh<12>) <= 8, "RamanujanMesh<12> alignment must stay <= 8 bytes");
static_assert(alignof(RamanujanMesh<16>) <= 8, "RamanujanMesh<16> alignment must stay <= 8 bytes");

} // namespace protocodus::dsp::reverbs
