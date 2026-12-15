#pragma once

// Fixed-rate <-> host-rate sample-rate bridges (header-only, libm/cstring/vector-free,
// no load-time globals, alignof <= 8):
//
// - GridPosition / ComputeGridPosition / ExactLatencySamples: exact IEEE-754
//   binary64 rational grid tracking (Press78 OutputSRC contract) with 128-bit
//   integer division avoiding floating-point phase drift.
// - RateBridge<Outputs, EngineRate, Taps, MinHostRate>: bidirectional 64-tap
//   Kaiser-sinc Float4 scatter/gather bridge between an arbitrary host rate and
//   a fixed engine rate (Oregana contract), using Builtins MemMove/MemSet.
// - WindowedSincResampler<Taps, Phases>: fixed-storage (zero-vector) output
//   resampler with exact rational phase table fast-path, interpolated Kaiser-sinc
//   fallback, silence skip, TicksNeededForFrames(), and AdvanceIdle() (Trancera
//   Resampler contract).

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"
#include "ProtocodusDSP/Oversampling/LinearPhaseHalfband.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace protocodus::dsp::oversampling {

struct GridPosition
{
    std::uint64_t floor = 0;
    std::uint64_t ceil = 0;
    double fraction = 0.0;
};

namespace detail {

inline double ClampHostRate(double fs, double minHz = 8000.0, double maxHz = 384000.0,
                            double fallback = 48000.0) noexcept
{
    return math::IsFinite(fs) ? math::Clamp(fs, minHz, maxHz) : fallback;
}

inline std::uint64_t Gcd64(std::uint64_t a, std::uint64_t b) noexcept
{
    while (b != 0)
    {
        const std::uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a ? a : 1;
}

inline void Multiply64x64(std::uint64_t a, std::uint64_t b,
                          std::uint64_t& hi, std::uint64_t& lo) noexcept
{
    const std::uint64_t aLo = a & 0xffffffffULL;
    const std::uint64_t aHi = a >> 32;
    const std::uint64_t bLo = b & 0xffffffffULL;
    const std::uint64_t bHi = b >> 32;
    const std::uint64_t p0 = aLo * bLo;
    const std::uint64_t p1 = aLo * bHi;
    const std::uint64_t p2 = aHi * bLo;
    const std::uint64_t p3 = aHi * bHi;
    const std::uint64_t mid = (p0 >> 32) + (p1 & 0xffffffffULL) + (p2 & 0xffffffffULL);
    lo = (p0 & 0xffffffffULL) | (mid << 32);
    hi = p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);
}

inline std::uint64_t Divide128By64(std::uint64_t high, std::uint64_t low,
                                   std::uint64_t divisor, std::uint64_t& remainder,
                                   bool& overflow) noexcept
{
    remainder = 0;
    std::uint64_t quotient = 0;
    overflow = false;
    for (int bit = 127; bit >= 0; --bit)
    {
        const std::uint64_t digit = bit >= 64
            ? ((high >> (bit - 64)) & 1ULL)
            : ((low >> bit) & 1ULL);
        remainder = (remainder << 1) | digit;
        if (remainder >= divisor)
        {
            remainder -= divisor;
            if (bit >= 64)
                overflow = true;
            else
                quotient |= 1ULL << bit;
        }
    }
    return quotient;
}

} // namespace detail

// Exact 128-bit IEEE-754 binary64 rational grid position for `frame * engineRate / hostRate`.
// Avoids floating-point phase drift over arbitrarily long sessions.
inline GridPosition ComputeGridPosition(std::uint64_t frame, double hostRate,
                                        std::uint64_t engineRate = 48000ULL) noexcept
{
    if (engineRate == 0ULL)
        return { 0ULL, 0ULL, 0.0 };
    const double fs = detail::ClampHostRate(hostRate, 8000.0, 384000.0, static_cast<double>(engineRate));
    if (fs == math::Floor(fs))
    {
        const auto rate = static_cast<std::uint64_t>(fs);
        const auto seconds = frame / rate;
        const auto remainder = frame % rate;
        if (seconds > (0xffffffffffffffffULL - engineRate) / engineRate)
            return { 0xfffffffffffffffeULL, 0xfffffffffffffffeULL, 0.0 };
        const auto product = remainder * engineRate;
        const auto quotient = product / rate;
        const auto rem = product % rate;
        const auto lower = seconds * engineRate + quotient;
        return { lower, lower + (rem != 0 ? 1ULL : 0ULL),
                 static_cast<double>(rem) / static_cast<double>(rate) };
    }

    const std::uint64_t bits = math::BitsOf(fs);
    const std::uint64_t denominator = (bits & ((1ULL << 52) - 1ULL)) | (1ULL << 52);
    const unsigned exponent = static_cast<unsigned>((bits >> 52) & 2047U);
    // For fs in [8000, 384000], exponent is in [1035, 1041] so shift is in [34, 40].
    const unsigned shift = 1075U - exponent;
    std::uint64_t productHigh = 0;
    std::uint64_t productLow = 0;
    detail::Multiply64x64(frame, engineRate, productHigh, productLow);
    const std::uint64_t high = (productHigh << shift) | (productLow >> (64U - shift));
    const std::uint64_t low = productLow << shift;
    std::uint64_t remainder = 0;
    bool overflow = false;
    const std::uint64_t quotient = detail::Divide128By64(high, low, denominator, remainder, overflow);
    if (overflow || quotient >= 0xfffffffffffffffeULL)
        return { 0xfffffffffffffffeULL, 0xfffffffffffffffeULL, 0.0 };
    return { quotient, quotient + (remainder != 0 ? 1ULL : 0ULL),
             static_cast<double>(remainder) / static_cast<double>(denominator) };
}

// Exact ceil(nominalEngineTicks * hostRate / engineRate) using 128-bit binary64 arithmetic.
inline int ExactLatencySamples(double hostRate, std::uint64_t engineRate, int nominalEngineTicks) noexcept
{
    if (nominalEngineTicks <= 0 || engineRate == 0ULL)
        return 0;
    const double fs = detail::ClampHostRate(hostRate, 8000.0, 384000.0, static_cast<double>(engineRate));
    const std::uint64_t bits = math::BitsOf(fs);
    std::uint64_t significand = (bits & ((1ULL << 52) - 1ULL)) | (1ULL << 52);
    unsigned shift = 1075U - static_cast<unsigned>((bits >> 52) & 2047U);
    while (shift > 0 && (significand & 1ULL) == 0ULL)
    {
        significand >>= 1;
        --shift;
    }

    std::uint64_t prodHi = 0;
    std::uint64_t prodLo = 0;
    detail::Multiply64x64(significand, static_cast<std::uint64_t>(nominalEngineTicks), prodHi, prodLo);

    while (shift > 0 && engineRate > (0xffffffffffffffffULL >> shift))
    {
        --shift;
        prodLo = (prodLo >> 1) | (prodHi << 63);
        prodHi >>= 1;
    }

    const std::uint64_t denominator = engineRate << shift;
    std::uint64_t remainder = 0;
    bool overflow = false;
    std::uint64_t quotient = detail::Divide128By64(prodHi, prodLo, denominator, remainder, overflow);
    if (overflow || quotient >= 0x7fffffffULL)
        return 0x7fffffff;
    if (remainder != 0ULL)
        ++quotient;
    return static_cast<int>(quotient);
}

// Bidirectional fixed-rate <-> host-rate bridge with Float4 Kaiser-sinc scatter/gather.
// Zero allocations, libm/cstring-free, alignof <= 8.
template <int Outputs = 2, std::uint32_t EngineRate = 48000U,
          int Taps = 64, int MinHostRate = 22050>
class RateBridge
{
    static_assert(Outputs >= 1, "RateBridge requires Outputs >= 1");
    static_assert(Taps >= 16 && (Taps % 8) == 0, "RateBridge Taps must be a multiple of 8 >= 16");
    static_assert(MinHostRate >= 8000, "RateBridge MinHostRate >= 8000");

public:
    static constexpr std::uint32_t kEngineRate = EngineRate;
    static constexpr int kTaps = Taps;

    // The host rate is clamped to [MinHostRate, 384000], the range the other
    // bridges here take; MinHostRate sizes the buffers, and a higher rate
    // only asks for fewer engine frames per chunk.
    void Prepare(double hostRate, double passbandMaxHz = 22000.0) noexcept
    {
        const double clamped = detail::ClampHostRate(
            hostRate, static_cast<double>(MinHostRate), 384000.0, static_cast<double>(kEngineRate));
        rate_ = static_cast<std::uint32_t>(clamped + 0.5);
        direct_ = (rate_ == kEngineRate);
        if (!direct_)
            Design(passbandMaxHz);
        Reset();
    }

    // Strictly O(1) audio-thread-safe reset via lazy ring horizon tracking.
    void Reset() noexcept
    {
        phase_ = 0;
        inboxClean_ = 0;
        historyClean_.fill(false);
    }

    // Setup-time full zeroing of history and inbox buffers.
    void Clear() noexcept
    {
        for (auto& channel : history_)
            channel.fill(0.0f);
        for (auto& channel : inbox_)
            channel.fill(0.0f);
        Reset();
    }

    bool Direct() const noexcept { return direct_; }
    std::uint32_t Rate() const noexcept { return rate_; }

    int LatencySamples() const noexcept
    {
        return direct_ ? 0
                       : math::RoundToInt(static_cast<double>(kTaps) * static_cast<double>(rate_) /
                                          static_cast<double>(kEngineRate));
    }

    float* History(int n) noexcept { return history_[static_cast<std::size_t>(n)].data(); }

    // Renders `frames` host frames. `process(in, out, engineFrames)` reads 2 input channels
    // (`in[0..1]`, non-null off-direct) and writes `outputs` channels of `engineFrames` samples.
    template <typename ProcessFn>
    void Render(const float* const* in, float* const* out, int outputs, int frames,
                ProcessFn&& process) noexcept
    {
        if (frames <= 0 || outputs <= 0)
            return;
        outputs = math::Min(outputs, Outputs);
        if (direct_)
        {
            process(in, out, frames);
            return;
        }
        float* fresher[Outputs] {};
        for (int n = 0; n < outputs; ++n)
            fresher[n] = &history_[static_cast<std::size_t>(n)][kTaps];
        const float* const taken[2] = { inbox_[0].data(), inbox_[1].data() };

        int done = 0;
        while (frames > 0)
        {
            const int count = math::Min(frames, kChunk);
            const int fresh = static_cast<int>(
                (phase_ + static_cast<std::uint64_t>(count) * kEngineRate) / rate_);
            const int needInbox = fresh + kTaps;
            if (inboxClean_ < needInbox)
            {
                const std::size_t zeroCount = static_cast<std::size_t>(needInbox - inboxClean_);
                math::MemSet(inbox_[0].data() + inboxClean_, 0, zeroCount * sizeof(float));
                math::MemSet(inbox_[1].data() + inboxClean_, 0, zeroCount * sizeof(float));
                inboxClean_ = needInbox;
            }

            if (in != nullptr)
            {
                Walk(count, [&](int i, int passed, const float* a, const float* b, float mix) noexcept {
                    const float l = inputScale_ * in[0][done + i];
                    const float r = inputScale_ * in[1][done + i];
                    float* x = &inbox_[0][static_cast<std::size_t>(passed)];
                    float* y = &inbox_[1][static_cast<std::size_t>(passed)];
                    const math::Float4 l4 = math::Float4::Splat(l);
                    const math::Float4 r4 = math::Float4::Splat(r);
                    if (mix == 0.0f)
                    {
                        for (int k = 0; k < kTaps; k += 4)
                        {
                            const math::Float4 c = math::Float4::Load(a + k);
                            math::MulAdd(math::Float4::Load(x + k), c, l4).Store(x + k);
                            math::MulAdd(math::Float4::Load(y + k), c, r4).Store(y + k);
                        }
                    }
                    else
                    {
                        const math::Float4 mix4 = math::Float4::Splat(mix);
                        for (int k = 0; k < kTaps; k += 4)
                        {
                            const math::Float4 ak = math::Float4::Load(a + k);
                            const math::Float4 c = math::MulAdd(ak, mix4, math::Float4::Load(b + k) - ak);
                            math::MulAdd(math::Float4::Load(x + k), c, l4).Store(x + k);
                            math::MulAdd(math::Float4::Load(y + k), c, r4).Store(y + k);
                        }
                    }
                });
            }

            process(taken, fresher, fresh);

            const int keepInbox = inboxClean_ - fresh;
            for (auto& channel : inbox_)
                math::MemMove(channel.data(), channel.data() + fresh, static_cast<std::size_t>(keepInbox) * sizeof(float));
            inboxClean_ = keepInbox;

            for (int n = 0; n < outputs; ++n)
            {
                const std::size_t ns = static_cast<std::size_t>(n);
                if (!historyClean_[ns])
                {
                    math::MemSet(history_[ns].data(), 0, static_cast<std::size_t>(kTaps) * sizeof(float));
                    historyClean_[ns] = true;
                }
            }

            Walk(count, [&](int i, int passed, const float* a, const float* b, float mix) noexcept {
                if (outputs == 2)
                {
                    const float* z0 = &history_[0][static_cast<std::size_t>(passed)];
                    const float* z1 = &history_[1][static_cast<std::size_t>(passed)];
                    math::Float4 s0a = math::Float4::Splat(0.0f);
                    math::Float4 s0b = math::Float4::Splat(0.0f);
                    math::Float4 s1a = math::Float4::Splat(0.0f);
                    math::Float4 s1b = math::Float4::Splat(0.0f);
                    if (mix == 0.0f)
                    {
                        for (int k = 0; k < kTaps; k += 8)
                        {
                            const math::Float4 c0 = math::Float4::Load(a + k);
                            const math::Float4 c1 = math::Float4::Load(a + k + 4);
                            s0a = math::MulAdd(s0a, c0, math::Float4::Load(z0 + k));
                            s0b = math::MulAdd(s0b, c1, math::Float4::Load(z0 + k + 4));
                            s1a = math::MulAdd(s1a, c0, math::Float4::Load(z1 + k));
                            s1b = math::MulAdd(s1b, c1, math::Float4::Load(z1 + k + 4));
                        }
                    }
                    else
                    {
                        const math::Float4 mix4 = math::Float4::Splat(mix);
                        for (int k = 0; k < kTaps; k += 8)
                        {
                            const math::Float4 a0 = math::Float4::Load(a + k);
                            const math::Float4 a1 = math::Float4::Load(a + k + 4);
                            const math::Float4 c0 = math::MulAdd(a0, mix4, math::Float4::Load(b + k) - a0);
                            const math::Float4 c1 = math::MulAdd(a1, mix4, math::Float4::Load(b + k + 4) - a1);
                            s0a = math::MulAdd(s0a, c0, math::Float4::Load(z0 + k));
                            s0b = math::MulAdd(s0b, c1, math::Float4::Load(z0 + k + 4));
                            s1a = math::MulAdd(s1a, c0, math::Float4::Load(z1 + k));
                            s1b = math::MulAdd(s1b, c1, math::Float4::Load(z1 + k + 4));
                        }
                    }
                    out[0][done + i] = math::Sum(s0a + s0b);
                    out[1][done + i] = math::Sum(s1a + s1b);
                }
                else
                {
                    for (int n = 0; n < outputs; ++n)
                    {
                        const float* z = &history_[static_cast<std::size_t>(n)][static_cast<std::size_t>(passed)];
                        math::Float4 sa = math::Float4::Splat(0.0f);
                        math::Float4 sb = math::Float4::Splat(0.0f);
                        const math::Float4 mix4 = math::Float4::Splat(mix);
                        for (int k = 0; k < kTaps; k += 8)
                        {
                            const math::Float4 a0 = math::Float4::Load(a + k);
                            const math::Float4 a1 = math::Float4::Load(a + k + 4);
                            const math::Float4 c0 = math::MulAdd(a0, mix4, math::Float4::Load(b + k) - a0);
                            const math::Float4 c1 = math::MulAdd(a1, mix4, math::Float4::Load(b + k + 4) - a1);
                            sa = math::MulAdd(sa, c0, math::Float4::Load(z + k));
                            sb = math::MulAdd(sb, c1, math::Float4::Load(z + k + 4));
                        }
                        out[n][done + i] = math::Sum(sa + sb);
                    }
                }
            });

            for (int n = 0; n < outputs; ++n)
            {
                float* samples = history_[static_cast<std::size_t>(n)].data();
                math::MemMove(samples, samples + fresh, static_cast<std::size_t>(kTaps) * sizeof(float));
            }
            for (int i = 0; i < count; ++i)
            {
                phase_ += kEngineRate;
                while (phase_ >= rate_)
                    phase_ -= rate_;
            }
            done += count;
            frames -= count;
        }
    }

private:
    static constexpr int kPhases = 256;
    static constexpr int kChunk = 64;
    static constexpr int kFresh = (kChunk * static_cast<int>(kEngineRate)) / MinHostRate + 4;

    template <typename FrameFn>
    void Walk(int count, FrameFn&& frame) const noexcept
    {
        std::uint64_t at = phase_;
        int passed = 0;
        for (int i = 0; i < count; ++i)
        {
            at += kEngineRate;
            while (at >= rate_)
            {
                at -= rate_;
                ++passed;
            }
            const float place = static_cast<float>(at) * phaseScale_;
            const int row = math::Clamp(static_cast<int>(place), 0, kPhases - 1);
            const float* a = &kernel_[static_cast<std::size_t>(row * kTaps)];
            frame(i, passed, a, a + kTaps, place - static_cast<float>(row));
        }
    }

    void Design(double passbandMaxHz) noexcept
    {
        constexpr double kBeta = 8.0;
        const double half = 0.5 * kTaps;
        const double engineF = static_cast<double>(kEngineRate);
        // The stopband (1900 Hz above the corner: half the Kaiser transition,
        // (A - 7.95) / (14.36 N) fs with A = 8 / 0.1102 + 8.7 = 81 dB, N = 64)
        // starts where an image of either rate would fold into the audio band:
        // the lower rate less 20 kHz [reported: the upper limit of hearing].
        // Below 40 kHz every fold lands in the audio band, so there it starts
        // at that rate's Nyquist.
        const double lower = math::Min(static_cast<double>(rate_), engineF);
        const double stop = math::Max(lower - 20000.0, 0.5 * lower);
        const double safePassband = (math::IsFinite(passbandMaxHz) && passbandMaxHz > 0.0) ? passbandMaxHz : 22000.0;
        const double corner = math::Clamp(math::Min(safePassband, stop - 1900.0) / engineF, 0.005, 0.49);
        const double denom = math::BesselI0(kBeta);
        for (int row = 0; row <= kPhases; ++row)
        {
            double taps[kTaps] {};
            double sum = 0.0;
            for (int k = 0; k < kTaps; ++k)
            {
                const double d = static_cast<double>(k) - half + 1.0 -
                                 static_cast<double>(row) / static_cast<double>(kPhases);
                const double edge = 1.0 - (d / half) * (d / half);
                const double window = edge > 0.0 ? math::BesselI0(kBeta * math::Sqrt(edge)) / denom : 0.0;
                const double turn = math::kTwoPi * corner * d;
                taps[k] = window * (math::Abs(turn) < 1.0e-9 ? 1.0 : math::Sin(turn) / turn);
                sum += taps[k];
            }
            const double invSum = 1.0 / sum;
            for (int k = 0; k < kTaps; ++k)
                kernel_[static_cast<std::size_t>(row * kTaps + k)] = static_cast<float>(taps[k] * invSum);
        }
        phaseScale_ = static_cast<float>(kPhases) / static_cast<float>(rate_);
        inputScale_ = static_cast<float>(kEngineRate) / static_cast<float>(rate_);
    }

    std::uint32_t rate_ = kEngineRate;
    bool direct_ = true;
    std::uint64_t phase_ = 0;
    float phaseScale_ = 0.0f;
    float inputScale_ = 1.0f;
    int inboxClean_ = 0;
    std::array<bool, Outputs> historyClean_ {};
    std::array<std::array<float, kTaps + kFresh>, Outputs> history_ {};
    std::array<std::array<float, kTaps + kFresh>, 2> inbox_ {};
    std::array<float, (kPhases + 1) * kTaps> kernel_ {};
};

// Fixed-storage stereo output resampler from a fixed engine rate to any host rate.
// Supports exact rational fast-path (when reduced denominator <= Phases), interpolated
// Kaiser-sinc fallback, silence skip, TicksNeededForFrames, and AdvanceIdle.
// libm/cstring/vector-free, alignof <= 8.
template <int Taps = 64, int Phases = 256>
class WindowedSincResampler
{
    static_assert(Taps >= 16 && (Taps & (Taps - 1)) == 0, "WindowedSincResampler Taps must be power of two >= 16");
    static_assert(Phases >= 16, "WindowedSincResampler Phases must be >= 16");

public:
    static constexpr int kTaps = Taps;
    static constexpr int kHalf = Taps / 2;
    static constexpr int kPhases = Phases;

    void Prepare(double engineRate, double hostRate, double beta = 9.0, double maxCutoffHz = 40000.0) noexcept
    {
        engineRate_ = (math::IsFinite(engineRate) && engineRate > 0.0)
            ? math::Clamp(engineRate, 1000.0, 1536000.0)
            : 48000.0;
        hostRate_ = detail::ClampHostRate(hostRate, 8000.0, 384000.0,
                                          math::Clamp(engineRate_, 8000.0, 384000.0));
        step_ = engineRate_ / hostRate_;
        passthrough_ = math::Abs(hostRate_ - engineRate_) < 1.0e-3;
        rational_ = false;
        ratNum_ = 1;
        ratDen_ = 1;

        if (!passthrough_)
        {
            const std::uint64_t engInt = static_cast<std::uint64_t>(math::Round(engineRate_));
            const std::uint64_t hostInt = static_cast<std::uint64_t>(math::Round(hostRate_));
            if (engInt > 0 && hostInt > 0 &&
                math::Abs(engineRate_ - static_cast<double>(engInt)) < 1.0e-6 &&
                math::Abs(hostRate_ - static_cast<double>(hostInt)) < 1.0e-6)
            {
                const std::uint64_t g = detail::Gcd64(engInt, hostInt);
                const std::uint64_t num = engInt / g;
                const std::uint64_t den = hostInt / g;
                if (den <= static_cast<std::uint64_t>(Phases) && num <= 2147483647ull)
                {
                    rational_ = true;
                    ratNum_ = static_cast<int>(num);
                    ratDen_ = static_cast<int>(den);
                }
            }
        }

        const double safeBeta = (math::IsFinite(beta) && beta >= 0.0) ? math::Min(beta, 700.0) : 9.0;
        const double safeMaxCutoff = (math::IsFinite(maxCutoffHz) && maxCutoffHz > 0.0) ? maxCutoffHz : 40000.0;
        const double cutoff = math::Min(0.5 * hostRate_ - 1300.0,
                                        math::Min(safeMaxCutoff, 0.5 * engineRate_ - 500.0)) / engineRate_;
        const double clampedCutoff = math::Clamp(cutoff, 0.01, 0.49);
        const double denom = math::BesselI0(safeBeta);
        auto buildRow = [&](double frac, float* row) noexcept {
            double sum = 0.0;
            for (int i = 0; i < Taps; ++i)
            {
                const double x = static_cast<double>(i - (kHalf - 1)) - frac;
                const double u = math::Clamp(x / static_cast<double>(kHalf), -1.0, 1.0);
                const double angle = math::kTwoPi * clampedCutoff * x;
                const double sinc = math::Abs(angle) < 1.0e-9 ? 1.0 : math::Sin(angle) / angle;
                const double v = sinc * math::BesselI0(safeBeta * math::Sqrt(1.0 - u * u)) / denom;
                row[i] = static_cast<float>(v);
                sum += v;
            }
            const double invSum = (math::IsFinite(sum) && math::Abs(sum) > 1.0e-30) ? (1.0 / sum) : 0.0;
            for (int i = 0; i < Taps; ++i)
                row[i] = static_cast<float>(row[i] * invSum);
        };

        if (rational_)
        {
            for (int phase = 0; phase < ratDen_; ++phase)
            {
                buildRow(static_cast<double>(phase) / static_cast<double>(ratDen_),
                         &aTable_[static_cast<std::size_t>(phase * Taps)]);
            }
        }
        else if (!passthrough_)
        {
            std::array<float, Taps> prevRow {};
            std::array<float, Taps> nextRow {};
            buildRow(0.0, prevRow.data());
            for (int phase = 0; phase < Phases; ++phase)
            {
                buildRow(static_cast<double>(phase + 1) / static_cast<double>(Phases), nextRow.data());
                float* aRow = &aTable_[static_cast<std::size_t>(phase * Taps)];
                float* dRow = &dTable_[static_cast<std::size_t>(phase * Taps)];
                for (int i = 0; i < Taps; ++i)
                {
                    aRow[i] = prevRow[static_cast<std::size_t>(i)];
                    dRow[i] = nextRow[static_cast<std::size_t>(i)] - prevRow[static_cast<std::size_t>(i)];
                }
                prevRow = nextRow;
            }
        }
        Reset();
    }

    // Strictly O(1) audio-thread-safe reset via mirrored-ring horizon tracking.
    void Reset() noexcept
    {
        position_ = 0.0;
        ratPhase_ = 0;
        write_ = 0;
        historyValid_ = 0;
        silentSamples_ = Taps;
    }

    // Setup-time full zeroing of history ring.
    void Clear() noexcept
    {
        history_.fill(0.0f);
        Reset();
    }

    void ResetHistoryOnly() noexcept
    {
        historyValid_ = 0;
        silentSamples_ = Taps;
    }

    bool IsPassthrough() const noexcept { return passthrough_; }
    bool IsRational() const noexcept { return rational_; }
    bool IsSilent() const noexcept { return silentSamples_ >= Taps; }
    // In engine-rate samples, the kernel's half length. A host needs its own
    // samples: ExactLatencySamples(hostRate, engineRate, LatencySamples()).
    // Measured group delay, flat to 10 kHz (Taps 64, Phases 256): 31.9
    // engine samples (29.3 host) at 48 -> 44.1 kHz, 32.5 (65.0) at 48 -> 96,
    // 31.0 (15.5) at 88.2 -> 44.1; the half-sample spread is where the host
    // frames fall between engine samples.
    int LatencySamples() const noexcept { return passthrough_ ? 0 : kHalf; }

    int TicksNeededForFrames(int frames) const noexcept
    {
        if (frames <= 0)
            return 0;
        if (passthrough_)
            return frames;
        if (rational_)
        {
            const std::int64_t total = static_cast<std::int64_t>(ratPhase_) +
                                       static_cast<std::int64_t>(frames) * ratNum_;
            return static_cast<int>(total / ratDen_);
        }
        double p = position_;
        int needed = 0;
        for (int i = 0; i < frames; ++i)
        {
            p += step_;
            while (p >= 1.0)
            {
                p -= 1.0;
                ++needed;
            }
        }
        return needed;
    }

    int AdvanceIdle(int frames) noexcept
    {
        if (frames <= 0)
            return 0;
        if (passthrough_)
            return frames;
        if (rational_)
        {
            const std::int64_t total = static_cast<std::int64_t>(ratPhase_) +
                                       static_cast<std::int64_t>(frames) * ratNum_;
            ratPhase_ = static_cast<int>(total % ratDen_);
            return static_cast<int>(total / ratDen_);
        }
        int needed = 0;
        for (int i = 0; i < frames; ++i)
        {
            position_ += step_;
            while (position_ >= 1.0)
            {
                position_ -= 1.0;
                ++needed;
            }
        }
        return needed;
    }

    template <typename SourceFn>
    void Process(SourceFn&& source, float& outL, float& outR) noexcept
    {
        if (passthrough_)
        {
            double l = 0.0, r = 0.0;
            source(l, r);
            outL = static_cast<float>(l);
            outR = static_cast<float>(r);
            return;
        }
        if (rational_)
        {
            ratPhase_ += ratNum_;
            while (ratPhase_ >= ratDen_)
            {
                ratPhase_ -= ratDen_;
                double l = 0.0, r = 0.0;
                source(l, r);
                PushSample(static_cast<float>(l), static_cast<float>(r));
            }
            ConvolveRow(&aTable_[static_cast<std::size_t>(ratPhase_ * Taps)], outL, outR);
            return;
        }
        position_ += step_;
        while (position_ >= 1.0)
        {
            position_ -= 1.0;
            double l = 0.0, r = 0.0;
            source(l, r);
            PushSample(static_cast<float>(l), static_cast<float>(r));
        }
        ConvolveInterpolated(outL, outR);
    }

    void ProcessBlockFromTicks(const float* tickL, const float* tickR,
                               float* outL, float* outR, int frames, float gain = 1.0f) noexcept
    {
        if (passthrough_)
        {
            for (int f = 0; f < frames; ++f)
            {
                outL[f] = gain * tickL[f];
                outR[f] = gain * tickR[f];
            }
            return;
        }
        int ti = 0;
        if (rational_)
        {
            int phase = ratPhase_;
            for (int f = 0; f < frames; ++f)
            {
                phase += ratNum_;
                while (phase >= ratDen_)
                {
                    phase -= ratDen_;
                    PushSample(tickL[ti], tickR[ti]);
                    ++ti;
                }
                float l = 0.0f, r = 0.0f;
                ConvolveRow(&aTable_[static_cast<std::size_t>(phase * Taps)], l, r);
                outL[f] = gain * l;
                outR[f] = gain * r;
            }
            ratPhase_ = phase;
            return;
        }
        for (int f = 0; f < frames; ++f)
        {
            position_ += step_;
            while (position_ >= 1.0)
            {
                position_ -= 1.0;
                PushSample(tickL[ti], tickR[ti]);
                ++ti;
            }
            float l = 0.0f, r = 0.0f;
            ConvolveInterpolated(l, r);
            outL[f] = gain * l;
            outR[f] = gain * r;
        }
    }

private:
    void PushSample(float l, float r) noexcept
    {
        if (l == 0.0f && r == 0.0f)
        {
            if (silentSamples_ < Taps)
                ++silentSamples_;
        }
        else
        {
            silentSamples_ = 0;
        }
        const int w2 = write_ * 2;
        history_[static_cast<std::size_t>(w2)] = l;
        history_[static_cast<std::size_t>(w2 + 1)] = r;
        history_[static_cast<std::size_t>(w2 + 2 * Taps)] = l;
        history_[static_cast<std::size_t>(w2 + 2 * Taps + 1)] = r;
        write_ = (write_ + 1) & (Taps - 1);
        if (historyValid_ < Taps)
            ++historyValid_;
    }

    void ConvolveRow(const float* w, float& outL, float& outR) const noexcept
    {
        if (silentSamples_ >= Taps || historyValid_ <= 0)
        {
            outL = 0.0f;
            outR = 0.0f;
            return;
        }
        const float* h = history_.data() + write_ * 2;
        if (historyValid_ < Taps)
        {
            const int firstValid = Taps - historyValid_;
            math::Float4 s0 = math::Float4::Splat(0.0f);
            math::Float4 s1 = math::Float4::Splat(0.0f);
            math::Float4 s2 = math::Float4::Splat(0.0f);
            math::Float4 s3 = math::Float4::Splat(0.0f);
            auto loadPair = [&](int idx) noexcept {
                const float l0 = (idx >= firstValid) ? h[2 * idx] : 0.0f;
                const float r0 = (idx >= firstValid) ? h[2 * idx + 1] : 0.0f;
                const float l1 = (idx + 1 >= firstValid) ? h[2 * idx + 2] : 0.0f;
                const float r1 = (idx + 1 >= firstValid) ? h[2 * idx + 3] : 0.0f;
                return math::Float4::Of(l0, r0, l1, r1);
            };
            for (int i = 0; i < Taps; i += 8)
            {
                s0 = math::MulAdd(s0, math::Float4::Of(w[i],     w[i],     w[i + 1], w[i + 1]), loadPair(i));
                s1 = math::MulAdd(s1, math::Float4::Of(w[i + 2], w[i + 2], w[i + 3], w[i + 3]), loadPair(i + 2));
                s2 = math::MulAdd(s2, math::Float4::Of(w[i + 4], w[i + 4], w[i + 5], w[i + 5]), loadPair(i + 4));
                s3 = math::MulAdd(s3, math::Float4::Of(w[i + 6], w[i + 6], w[i + 7], w[i + 7]), loadPair(i + 6));
            }
            const math::Float4 sum = (s0 + s1) + (s2 + s3);
            outL = sum[0] + sum[2];
            outR = sum[1] + sum[3];
            return;
        }
        math::Float4 s0 = math::Float4::Splat(0.0f);
        math::Float4 s1 = math::Float4::Splat(0.0f);
        math::Float4 s2 = math::Float4::Splat(0.0f);
        math::Float4 s3 = math::Float4::Splat(0.0f);
        for (int i = 0; i < Taps; i += 8)
        {
            s0 = math::MulAdd(s0, math::Float4::Of(w[i],     w[i],     w[i + 1], w[i + 1]), math::Float4::Load(h + 2 * i));
            s1 = math::MulAdd(s1, math::Float4::Of(w[i + 2], w[i + 2], w[i + 3], w[i + 3]), math::Float4::Load(h + 2 * i + 4));
            s2 = math::MulAdd(s2, math::Float4::Of(w[i + 4], w[i + 4], w[i + 5], w[i + 5]), math::Float4::Load(h + 2 * i + 8));
            s3 = math::MulAdd(s3, math::Float4::Of(w[i + 6], w[i + 6], w[i + 7], w[i + 7]), math::Float4::Load(h + 2 * i + 12));
        }
        const math::Float4 sum = (s0 + s1) + (s2 + s3);
        outL = sum[0] + sum[2];
        outR = sum[1] + sum[3];
    }

    void ConvolveInterpolated(float& outL, float& outR) const noexcept
    {
        if (silentSamples_ >= Taps || historyValid_ <= 0)
        {
            outL = 0.0f;
            outR = 0.0f;
            return;
        }
        const double at = position_ * static_cast<double>(Phases);
        const int phase = math::Clamp(static_cast<int>(at), 0, Phases - 1);
        const float f32 = static_cast<float>(at - static_cast<double>(phase));
        const float* a = &aTable_[static_cast<std::size_t>(phase * Taps)];
        const float* d = &dTable_[static_cast<std::size_t>(phase * Taps)];
        const float* h = history_.data() + write_ * 2;
        if (historyValid_ < Taps)
        {
            const int firstValid = Taps - historyValid_;
            math::Float4 s0 = math::Float4::Splat(0.0f);
            math::Float4 s1 = math::Float4::Splat(0.0f);
            math::Float4 s2 = math::Float4::Splat(0.0f);
            math::Float4 s3 = math::Float4::Splat(0.0f);
            auto loadPair = [&](int idx) noexcept {
                const float l0 = (idx >= firstValid) ? h[2 * idx] : 0.0f;
                const float r0 = (idx >= firstValid) ? h[2 * idx + 1] : 0.0f;
                const float l1 = (idx + 1 >= firstValid) ? h[2 * idx + 2] : 0.0f;
                const float r1 = (idx + 1 >= firstValid) ? h[2 * idx + 3] : 0.0f;
                return math::Float4::Of(l0, r0, l1, r1);
            };
            for (int i = 0; i < Taps; i += 8)
            {
                const float w0 = a[i]     + f32 * d[i];
                const float w1 = a[i + 1] + f32 * d[i + 1];
                const float w2 = a[i + 2] + f32 * d[i + 2];
                const float w3 = a[i + 3] + f32 * d[i + 3];
                const float w4 = a[i + 4] + f32 * d[i + 4];
                const float w5 = a[i + 5] + f32 * d[i + 5];
                const float w6 = a[i + 6] + f32 * d[i + 6];
                const float w7 = a[i + 7] + f32 * d[i + 7];
                s0 = math::MulAdd(s0, math::Float4::Of(w0, w0, w1, w1), loadPair(i));
                s1 = math::MulAdd(s1, math::Float4::Of(w2, w2, w3, w3), loadPair(i + 2));
                s2 = math::MulAdd(s2, math::Float4::Of(w4, w4, w5, w5), loadPair(i + 4));
                s3 = math::MulAdd(s3, math::Float4::Of(w6, w6, w7, w7), loadPair(i + 6));
            }
            const math::Float4 sum = (s0 + s1) + (s2 + s3);
            outL = sum[0] + sum[2];
            outR = sum[1] + sum[3];
            return;
        }
        math::Float4 s0 = math::Float4::Splat(0.0f);
        math::Float4 s1 = math::Float4::Splat(0.0f);
        math::Float4 s2 = math::Float4::Splat(0.0f);
        math::Float4 s3 = math::Float4::Splat(0.0f);
        for (int i = 0; i < Taps; i += 8)
        {
            const float w0 = a[i]     + f32 * d[i];
            const float w1 = a[i + 1] + f32 * d[i + 1];
            const float w2 = a[i + 2] + f32 * d[i + 2];
            const float w3 = a[i + 3] + f32 * d[i + 3];
            const float w4 = a[i + 4] + f32 * d[i + 4];
            const float w5 = a[i + 5] + f32 * d[i + 5];
            const float w6 = a[i + 6] + f32 * d[i + 6];
            const float w7 = a[i + 7] + f32 * d[i + 7];
            s0 = math::MulAdd(s0, math::Float4::Of(w0, w0, w1, w1), math::Float4::Load(h + 2 * i));
            s1 = math::MulAdd(s1, math::Float4::Of(w2, w2, w3, w3), math::Float4::Load(h + 2 * i + 4));
            s2 = math::MulAdd(s2, math::Float4::Of(w4, w4, w5, w5), math::Float4::Load(h + 2 * i + 8));
            s3 = math::MulAdd(s3, math::Float4::Of(w6, w6, w7, w7), math::Float4::Load(h + 2 * i + 12));
        }
        const math::Float4 sum = (s0 + s1) + (s2 + s3);
        outL = sum[0] + sum[2];
        outR = sum[1] + sum[3];
    }

    std::array<float, Phases * Taps> aTable_ {};
    std::array<float, Phases * Taps> dTable_ {};
    std::array<float, 4 * Taps> history_ {};
    double engineRate_ = 48000.0;
    double hostRate_ = 48000.0;
    double position_ = 0.0;
    double step_ = 1.0;
    int ratPhase_ = 0;
    int ratNum_ = 1;
    int ratDen_ = 1;
    int write_ = 0;
    int historyValid_ = 0;
    int silentSamples_ = Taps;
    bool passthrough_ = true;
    bool rational_ = false;
};

} // namespace protocodus::dsp::oversampling
