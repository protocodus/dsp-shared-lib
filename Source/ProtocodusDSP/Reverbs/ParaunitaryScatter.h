#pragma once

// Lossless Paraunitary Filter-Feedback Matrix (FFM) scattering stage for
// colorless Feedback Delay Networks (FDNs).
//
// Acoustic & mathematical basis [reported]:
//   Dal Santo, G., Prawda, K., Schlecht, S. J., and Valimaki, V.,
//   "Optimizing Tiny Colorless Feedback Delay Networks", EURASIP Journal on
//   Audio, Speech, and Music Processing, 2025:13 (Mar. 2025).
//   DOI:   https://doi.org/10.1186/s13636-025-00401-w
//   arXiv: https://arxiv.org/abs/2402.11216 (FLAMO framework)
//
//   A scalar orthogonal mixing matrix Q has zero temporal spread. Replacing Q
//   with a paraunitary FIR matrix polynomial of order K-1:
//     U(z) = Q_{K-1} D_{K-2}(z) ... Q_1 D_0(z) Q_0
//   where each Q_s is orthonormal (Walsh-Hadamard butterfly + pairwise Givens
//   rotations) and each D_s(z) = diag(z^{-d_{s,0}}, ..., z^{-d_{s,N-1}}) applies
//   short integer channel delays, guarantees exact losslessness at every
//   frequency:
//     U^H(e^{jw}) U(e^{jw}) = I   for all w in [-pi, pi].
//
//   Using U(z) as an FDN feedback matrix (or input/output diffuser) multiplies
//   early echo density exponentially per stage while eliminating metallic modal
//   coloration even with small channel counts (N = 4, 8, 16).
//
// Real-time invariants:
//   - Header-only C++17, zero <cmath>/<cstring>/<vector>, alignof <= 8.
//   - Caller-supplied flat float storage (zero heap allocations).
//   - O(1) audio-thread-safe Reset() via per-channel validity horizons;
//     setup-time Clear() zeroes the caller's storage.
//   - Non-finite inputs sanitize to 0.0f; IsSilent() re-enters true once the
//     delay span has drained to silence.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace protocodus::dsp::reverbs {

template <std::size_t Channels = 8, std::size_t MaxStages = 4>
class ParaunitaryScatter
{
    static_assert(Channels == 4 || Channels == 8 || Channels == 16,
                  "ParaunitaryScatter Channels must be 4, 8, or 16");
    static_assert(MaxStages >= 1 && MaxStages <= 8,
                  "ParaunitaryScatter MaxStages must lie in [1, 8]");

public:
    static constexpr std::size_t kChannels = Channels;
    static constexpr std::size_t kMaxStages = MaxStages;
    static constexpr std::size_t kPairs = Channels / 2;
    static constexpr int kMaxStageDelay = 65536; // [estimate] bounds total Span() well inside int32

    // Required float elements in caller storage for `stages` mixing matrices
    // interleaved with `stages - 1` delay layers (`delays` has (stages - 1) * Channels ints).
    static std::size_t RequiredSamples(const int* delays, std::size_t stages) noexcept
    {
        if (delays == nullptr || stages <= 1)
            return 0;
        const std::size_t nStages = math::Min(stages, kMaxStages);
        std::size_t total = 0;
        for (std::size_t s = 0; s + 1 < nStages; ++s)
        {
            for (std::size_t c = 0; c < Channels; ++c)
            {
                const int d = math::Clamp(delays[s * Channels + c], 0, kMaxStageDelay);
                total += static_cast<std::size_t>(d);
            }
        }
        return total;
    }

    // Generate coprime short scattering delays scaled to `sampleRate` for
    // `stages - 1` delay layers (`outDelays` must hold (stages - 1) * Channels ints).
    static void ColorlessDelays(double sampleRate, std::size_t stages, int* outDelays) noexcept
    {
        if (outDelays == nullptr || stages <= 1)
            return;
        const double sr = (math::IsFinite(sampleRate) && sampleRate > 0.0)
            ? math::Clamp(sampleRate, 8000.0, 1536000.0)
            : 48000.0;
        const double scale = sr / 48000.0;
        const std::size_t nStages = math::Min(stages, kMaxStages);

        // [estimate] Small prime-spaced offsets at 48 kHz; channel 0 stays 0 in each
        // layer so minimum path latency remains zero while echo spread grows rapidly.
        static constexpr std::array<int, 16> kBasePrimes {
            0, 5, 13, 23, 37, 53, 71, 97,
            11, 19, 29, 43, 61, 83, 107, 131
        };

        for (std::size_t s = 0; s + 1 < nStages; ++s)
        {
            const double stageScale = scale * (1.0 + 0.65 * static_cast<double>(s));
            for (std::size_t c = 0; c < Channels; ++c)
            {
                const std::size_t idx = (c + s * 3u) % Channels;
                const int base = kBasePrimes[idx];
                const int d = (c == 0) ? 0 : math::Max(1, math::RoundToInt(static_cast<double>(base) * stageScale));
                outDelays[s * Channels + c] = math::Clamp(d, 0, kMaxStageDelay);
            }
        }
    }

    // Deterministic quasi-golden Givens angles (radians) yielding well-mixed
    // non-sparse paraunitary matrices (`outAngles` holds stages * kPairs floats).
    static void DefaultAngles(std::size_t stages, float* outAngles) noexcept
    {
        if (outAngles == nullptr || stages == 0)
            return;
        const std::size_t nStages = math::Min(stages, kMaxStages);
        // [estimate] Incommensurate steps around pi/4 avoid degenerate identity/swap pairs.
        constexpr double kGolden = 2.39996322972865332; // pi * (3 - sqrt(5))
        for (std::size_t s = 0; s < nStages; ++s)
        {
            for (std::size_t p = 0; p < kPairs; ++p)
            {
                const double idx = static_cast<double>(s * kPairs + p + 1u);
                const double raw = 0.37 + 0.55 * (idx * kGolden - static_cast<double>(math::FloorToInt(idx * kGolden / math::kTwoPi)) * math::kTwoPi) / math::kTwoPi;
                outAngles[s * kPairs + p] = static_cast<float>(raw);
            }
        }
    }

    // Prepare with explicit caller-owned delay storage, delay table, and angles.
    // `delays` has (stages - 1) * Channels ints (may be null when stages <= 1).
    // `angles` has stages * kPairs floats (if null, DefaultAngles is used).
    bool Prepare(float* storage, std::size_t storageCapacity,
                 const int* delays, const float* angles,
                 std::size_t stages = MaxStages) noexcept
    {
        stages_ = (stages == 0) ? 1u : math::Min(stages, kMaxStages);
        storage_ = storage;
        storageCapacity_ = storageCapacity;
        span_ = 0;
        maxDelay_ = 0;
        totalDelaySamples_ = 0;

        const std::size_t required = RequiredSamples(delays, stages_);
        if (required > 0 && (storage_ == nullptr || storageCapacity_ < required))
        {
            prepared_ = false;
            stages_ = 0;
            return false;
        }

        std::array<float, kMaxStages * kPairs> fallbackAngles {};
        if (angles == nullptr)
            DefaultAngles(stages_, fallbackAngles.data());
        const float* angleSrc = (angles != nullptr) ? angles : fallbackAngles.data();
        SetAngles(angleSrc, stages_);

        std::size_t offset = 0;
        for (std::size_t s = 0; s + 1 < stages_; ++s)
        {
            bool allPos = true;
            for (std::size_t c = 0; c < Channels; ++c)
            {
                const int d = (delays != nullptr)
                    ? math::Clamp(delays[s * Channels + c], 0, kMaxStageDelay)
                    : 0;
                delayLen_[s][c] = d;
                delayOffset_[s][c] = offset;
                offset += static_cast<std::size_t>(d);
                if (d <= 0)
                    allPos = false;
                if (d > span_)
                    span_ = d; // conservative upper bound updated below
                if (d > maxDelay_)
                    maxDelay_ = d;
            }
            allDelaysPositive_[s] = allPos;
        }
        totalDelaySamples_ = offset;
        // Tight impulse-response tail span: sum of max delay per layer.
        std::size_t totalSpan = 0;
        for (std::size_t s = 0; s + 1 < stages_; ++s)
        {
            int maxLayer = 0;
            for (std::size_t c = 0; c < Channels; ++c)
                maxLayer = math::Max(maxLayer, delayLen_[s][c]);
            totalSpan += static_cast<std::size_t>(maxLayer);
        }
        span_ = (totalSpan > static_cast<std::size_t>(kMaxStageDelay * 8))
            ? kMaxStageDelay * 8
            : static_cast<int>(totalSpan);

        prepared_ = true;
        Reset();
        return true;
    }

    // Convenience setup generating colorless prime delays and default angles.
    bool PrepareColorless(float* storage, std::size_t storageCapacity,
                          double sampleRate, std::size_t stages = MaxStages) noexcept
    {
        const std::size_t nStages = (stages == 0) ? 1u : math::Min(stages, kMaxStages);
        std::array<int, kMaxStages * Channels> delays {};
        ColorlessDelays(sampleRate, nStages, delays.data());
        std::array<float, kMaxStages * kPairs> angles {};
        DefaultAngles(nStages, angles.data());
        return Prepare(storage, storageCapacity, delays.data(), angles.data(), nStages);
    }

    // Update Givens rotation angles without resetting delay lines.
    // Safe to call before Prepare().
    void SetAngles(const float* angles, std::size_t stages) noexcept
    {
        if (angles == nullptr)
            return;
        const std::size_t n = math::Min(stages, kMaxStages);
        for (std::size_t s = 0; s < n; ++s)
        {
            for (std::size_t p = 0; p < kPairs; ++p)
            {
                const float raw = angles[s * kPairs + p];
                const double theta = math::IsFinite(raw) ? static_cast<double>(raw) : 0.0;
                double sv = 0.0, cv = 1.0;
                math::SinCos(theta, sv, cv);
                rotCos_[s][p] = static_cast<float>(cv);
                rotSin_[s][p] = static_cast<float>(sv);
            }
            for (std::size_t ch = 0; ch < kChunks; ++ch)
            {
                const std::size_t p0 = ch * 2u;
                const std::size_t p1 = p0 + 1u;
                const float c0 = rotCos_[s][p0], s0 = rotSin_[s][p0];
                const float c1 = rotCos_[s][p1], s1 = rotSin_[s][p1];
                pairCos_[s][ch] = math::Float4::Of(c0, c0, c1, c1);
                pairSin_[s][ch] = math::Float4::Of(-s0, s0, -s1, s1);
            }
        }
    }

    // O(1) audio-thread-safe reset using validity horizons.
    void Reset() noexcept
    {
        for (std::size_t s = 0; s + 1 < kMaxStages; ++s)
        {
            for (std::size_t c = 0; c < Channels; ++c)
            {
                writePos_[s][c] = 0;
                validCount_[s][c] = 0;
            }
        }
        primedTicks_ = 0;
        silentTicks_ = span_ + 1;
        silent_ = true;
    }

    // Setup-time zero-fill of caller storage.
    void Clear() noexcept
    {
        if (storage_ != nullptr && storageCapacity_ > 0)
        {
            for (std::size_t i = 0; i < storageCapacity_; ++i)
                storage_[i] = 0.0f;
        }
        Reset();
    }

    // In-place safe one-frame Channels-to-Channels paraunitary transform.
    void Process(const float* in, float* out) noexcept
    {
        if (in == nullptr || out == nullptr)
            return;

        const math::UInt4 magMask = math::UInt4::Splat(0x7fffffffu);
        const math::UInt4 infBits = math::UInt4::Splat(0x7f800000u);
        const math::UInt4 tinyBits = math::UInt4::Splat(math::BitsOf(1.0e-24f));
        const math::Float4 zero = math::Float4::Splat(0.0f);

        math::Float4 vWork[kChunks] {};
        math::Float4 maxInVec = zero;
        for (std::size_t ch = 0; ch < kChunks; ++ch)
        {
            const math::Float4 raw = math::Float4::Load(in + ch * 4u);
            const math::UInt4 mag = math::BitsOf(raw) & magMask;
            const math::Int4 keep = (mag >= tinyBits) & (mag < infBits);
            const math::Float4 clean = math::Select(keep, raw, zero);
            vWork[ch] = clean;
            maxInVec = math::Max(maxInVec, math::Abs(clean));
        }
        const float maxAbsIn = math::Max(math::Max(maxInVec[0], maxInVec[1]), math::Max(maxInVec[2], maxInVec[3]));

        if (!prepared_ || stages_ == 0)
        {
            for (std::size_t ch = 0; ch < kChunks; ++ch)
                vWork[ch].Store(out + ch * 4u);
            silent_ = !(maxAbsIn > 1.0e-15f);
            return;
        }

        if (silent_ && !(maxAbsIn > 1.0e-18f))
        {
            for (std::size_t ch = 0; ch < kChunks; ++ch)
                zero.Store(out + ch * 4u);
            return;
        }

        const bool fullyPrimed = (primedTicks_ >= maxDelay_);
        if (fullyPrimed)
        {
            for (std::size_t s = 0; s < stages_; ++s)
            {
                ApplyOrthogonalStageVec(vWork, s);
                if (s + 1 < stages_)
                {
                    float work[Channels];
                    for (std::size_t ch = 0; ch < kChunks; ++ch)
                        vWork[ch].Store(work + ch * 4u);
                    if (allDelaysPositive_[s])
                        ApplyDelayStagePrimedAllPos(work, s);
                    else
                        ApplyDelayStagePrimed(work, s);
                    for (std::size_t ch = 0; ch < kChunks; ++ch)
                        vWork[ch] = math::Float4::Load(work + ch * 4u);
                }
            }
        }
        else
        {
            ++primedTicks_;
            for (std::size_t s = 0; s < stages_; ++s)
            {
                ApplyOrthogonalStageVec(vWork, s);
                if (s + 1 < stages_)
                {
                    float work[Channels];
                    for (std::size_t ch = 0; ch < kChunks; ++ch)
                        vWork[ch].Store(work + ch * 4u);
                    ApplyDelayStage(work, s);
                    for (std::size_t ch = 0; ch < kChunks; ++ch)
                        vWork[ch] = math::Float4::Load(work + ch * 4u);
                }
            }
        }

        if (maxAbsIn > 1.0e-15f)
        {
            for (std::size_t ch = 0; ch < kChunks; ++ch)
                math::FlushTiny(vWork[ch], 1.0e-24f).Store(out + ch * 4u);
            silentTicks_ = 0;
            silent_ = false;
        }
        else
        {
            math::Float4 maxOutVec = zero;
            for (std::size_t ch = 0; ch < kChunks; ++ch)
            {
                const math::Float4 y = math::FlushTiny(vWork[ch], 1.0e-24f);
                y.Store(out + ch * 4u);
                maxOutVec = math::Max(maxOutVec, math::Abs(y));
            }
            const float maxAbsOut = math::Max(math::Max(maxOutVec[0], maxOutVec[1]), math::Max(maxOutVec[2], maxOutVec[3]));

            if (maxAbsOut <= 1.0e-15f)
            {
                if (silentTicks_ <= span_)
                    ++silentTicks_;
                if (silentTicks_ > span_)
                    silent_ = true;
            }
            else
            {
                if (silentTicks_ <= span_)
                    ++silentTicks_;
            }
        }
    }

    int Span() const noexcept { return span_; }
    double MeanDelay() const noexcept
    {
        return prepared_
            ? (static_cast<double>(totalDelaySamples_) / static_cast<double>(Channels))
            : 0.0;
    }
    static double ColorlessMeanDelay(double sampleRate, std::size_t stages = MaxStages) noexcept
    {
        const std::size_t nStages = (stages == 0) ? 1u : math::Min(stages, kMaxStages);
        std::array<int, kMaxStages * Channels> delays {};
        ColorlessDelays(sampleRate, nStages, delays.data());
        return static_cast<double>(RequiredSamples(delays.data(), nStages))
            / static_cast<double>(Channels);
    }
    std::size_t Stages() const noexcept { return stages_; }
    bool IsPrepared() const noexcept { return prepared_; }
    bool IsSilent() const noexcept { return silent_; }

private:
    static constexpr std::size_t kChunks = Channels / 4u;

    static math::Float4 RotLeft1(math::Float4 a, math::Float4 b) noexcept
    {
#if defined(PROTOCODUSDSP_VECTOR_LANES) && defined(__clang__)
        return {__builtin_shufflevector(a.v, b.v, 1, 2, 3, 4)};
#else
        return math::Float4::Of(a[1], a[2], a[3], b[0]);
#endif
    }

    static math::Float4 RotRight1(math::Float4 a, math::Float4 b) noexcept
    {
#if defined(PROTOCODUSDSP_VECTOR_LANES) && defined(__clang__)
        return {__builtin_shufflevector(a.v, b.v, 3, 4, 5, 6)};
#else
        return math::Float4::Of(a[3], b[0], b[1], b[2]);
#endif
    }

    void ApplyOrthogonalStageVec(math::Float4 (&v)[kChunks], std::size_t stage) const noexcept
    {
        if constexpr (Channels == 4)
        {
            v[0] = math::Hadamard4(v[0]);
        }
        else if constexpr (Channels == 8)
        {
            math::Hadamard8(v[0], v[1]);
        }
        else
        {
            math::Hadamard16(v[0], v[1], v[2], v[3]);
        }

        if ((stage & 1u) == 0u)
        {
            for (std::size_t ch = 0; ch < kChunks; ++ch)
                v[ch] = math::MulAdd(pairCos_[stage][ch] * v[ch], pairSin_[stage][ch], math::SwapPairs(v[ch]));
        }
        else
        {
            math::Float4 rotated[kChunks];
            for (std::size_t ch = 0; ch < kChunks; ++ch)
                rotated[ch] = RotLeft1(v[ch], v[(ch + 1u) % kChunks]);
            for (std::size_t ch = 0; ch < kChunks; ++ch)
                rotated[ch] = math::MulAdd(pairCos_[stage][ch] * rotated[ch], pairSin_[stage][ch], math::SwapPairs(rotated[ch]));
            for (std::size_t ch = 0; ch < kChunks; ++ch)
                v[ch] = RotRight1(rotated[(ch + kChunks - 1u) % kChunks], rotated[ch]);
        }
    }

    void ApplyDelayStagePrimedAllPos(float (&v)[Channels], std::size_t stage) noexcept
    {
        float* const base = storage_;
        for (std::size_t c = 0; c < Channels; ++c)
        {
            const int len = delayLen_[stage][c];
            float* ring = base + delayOffset_[stage][c];
            const int wp = writePos_[stage][c];
            const float delayed = ring[wp];
            ring[wp] = v[c];
            v[c] = delayed;
            const int nextWp = wp + 1;
            writePos_[stage][c] = (nextWp >= len) ? 0 : nextWp;
        }
    }

    void ApplyDelayStagePrimed(float (&v)[Channels], std::size_t stage) noexcept
    {
        for (std::size_t c = 0; c < Channels; ++c)
        {
            const int len = delayLen_[stage][c];
            if (len <= 0)
                continue;
            float* ring = storage_ + delayOffset_[stage][c];
            const int wp = writePos_[stage][c];
            const float delayed = ring[wp];
            ring[wp] = v[c];
            v[c] = delayed;
            const int nextWp = wp + 1;
            writePos_[stage][c] = (nextWp >= len) ? 0 : nextWp;
        }
    }

    void ApplyDelayStage(float (&v)[Channels], std::size_t stage) noexcept
    {
        for (std::size_t c = 0; c < Channels; ++c)
        {
            const int len = delayLen_[stage][c];
            if (len <= 0)
                continue;
            float* ring = storage_ + delayOffset_[stage][c];
            int wp = writePos_[stage][c];
            const float delayed = (validCount_[stage][c] >= len) ? ring[wp] : 0.0f;
            ring[wp] = v[c];
            v[c] = delayed;
            ++wp;
            if (wp >= len)
                wp = 0;
            writePos_[stage][c] = wp;
            if (validCount_[stage][c] < len)
                ++validCount_[stage][c];
        }
    }

    float* storage_ = nullptr;
    std::size_t storageCapacity_ = 0;
    std::size_t stages_ = 0;
    std::size_t totalDelaySamples_ = 0;
    int span_ = 0;
    int maxDelay_ = 0;
    int primedTicks_ = 0;
    int silentTicks_ = 1;
    bool prepared_ = false;
    bool silent_ = true;

    std::array<std::array<float, kPairs>, kMaxStages> rotCos_ {};
    std::array<std::array<float, kPairs>, kMaxStages> rotSin_ {};
    std::array<std::array<math::Float4, kChunks>, kMaxStages> pairCos_ {};
    std::array<std::array<math::Float4, kChunks>, kMaxStages> pairSin_ {};
    std::array<std::array<int, Channels>, kMaxStages> delayLen_ {};
    std::array<std::array<std::size_t, Channels>, kMaxStages> delayOffset_ {};
    std::array<std::array<int, Channels>, kMaxStages> writePos_ {};
    std::array<std::array<int, Channels>, kMaxStages> validCount_ {};
    std::array<bool, kMaxStages> allDelaysPositive_ {};
};

} // namespace protocodus::dsp::reverbs
