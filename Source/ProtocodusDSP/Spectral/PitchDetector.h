#pragma once

// Sub-sample pitch period detector via 1-bit XOR bitstream autocorrelation:
// - BitstreamPitchDetector<MaxWindowSamples>: zero-allocation, O(1)-Reset()
//   monophonic period/frequency estimator combining a Schmitt-trigger zero-
//   crossing collector, peak-filtered 64-bit bitset autocorrelation using
//   math::PopCount64, first-minimum subharmonic suppression, and dual-slope
//   (rising/falling) zero-crossing sub-sample interpolation.
//
// Zero heap allocations, zero <cmath>/<cstring>/<vector>/<complex>, alignof <= 8.
//
// Third-party credit: algorithm adapted from Joel de Guzman's Cycfi Q DSP Library
// (`zero_crossing_collector.hpp`, `bitstream_acf.hpp`, `bacf_period_detector.hpp`,
// MIT License).

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace protocodus::dsp::spectral {

template <std::size_t MaxWindowSamples = 4096>
class BitstreamPitchDetector
{
    static_assert(MaxWindowSamples >= 256 && (MaxWindowSamples % 128) == 0,
                  "MaxWindowSamples must be a multiple of 128 and >= 256");

    static constexpr std::size_t kWordBits = 64u;
    static constexpr std::size_t kMaxWords = MaxWindowSamples / kWordBits;
    static constexpr std::size_t kMaxEdges = MaxWindowSamples / 2u + 4u;
    static constexpr float kPulsePeakRatio = 0.6f;

    struct PulseEdge
    {
        std::int32_t leadingEdge = 0;
        std::int32_t trailingEdge = 0;
        float peak = 0.0f;
        float fracLeading = 0.0f;
        float fracTrailing = 0.0f;
        std::uint8_t completeLead = 0u;
        std::uint8_t completeTrail = 0u;
    };

public:
    BitstreamPitchDetector() noexcept
    {
        Prepare(48000.0, 50.0, 1200.0, -40.0);
    }

    void Prepare(double sampleRate,
                 double minHz = 50.0,
                 double maxHz = 1200.0,
                 double hysteresisDb = -40.0) noexcept
    {
        sampleRate_ = (math::IsFinite(sampleRate) && sampleRate >= 1000.0)
                          ? math::Clamp(sampleRate, 1000.0, 768000.0)
                          : 48000.0;

        const double safeMin = (math::IsFinite(minHz) && minHz > 1.0) ? minHz : 50.0;
        const double safeMax = (math::IsFinite(maxHz) && maxHz > 1.0) ? maxHz : 1200.0;
        minHz_ = math::Clamp(safeMin, 10.0, 0.40 * sampleRate_);
        maxHz_ = math::Clamp(safeMax,
                             math::Min(minHz_ * 1.1, 0.45 * sampleRate_),
                             0.45 * sampleRate_);

        // Pick windowSize_ as a multiple of 128 >= 2.25 * maxPeriod so the half-window
        // correlation span (mid = windowSize_ / 2) is an exact multiple of 64 bits.
        const double targetSamples = (sampleRate_ / minHz_) * 2.25 + 64.0;
        const std::size_t rawNeeded = static_cast<std::size_t>(math::Max(256.0, targetSamples));
        const std::size_t rounded = ((rawNeeded + 127u) / 128u) * 128u;
        windowSize_ = math::Clamp<std::size_t>(rounded, 256u, MaxWindowSamples);
        windowWords_ = windowSize_ / kWordBits;

        const std::size_t halfWindow = windowSize_ / 2u;
        const std::size_t rawMinPeriod = static_cast<std::size_t>(sampleRate_ / maxHz_);
        const std::size_t rawMaxPeriod = static_cast<std::size_t>(sampleRate_ / minHz_ + 0.999999);
        const std::size_t maxAllowedMin = (halfWindow > 4u) ? (halfWindow / 2u) : 2u;
        minPeriod_ = math::Clamp<std::size_t>(rawMinPeriod, 2u, maxAllowedMin);
        maxPeriod_ = math::Clamp<std::size_t>(rawMaxPeriod, minPeriod_ + 2u, halfWindow);

        const double safeDb = math::IsFinite(hysteresisDb)
                                  ? math::Clamp(hysteresisDb, -120.0, -6.0)
                                  : -40.0;
        noiseFloor_ = static_cast<float>(math::DecibelsToGain(safeDb));

        Reset();
    }

    // Strictly O(1) audio-thread reset (never clears full storage arrays).
    void Reset() noexcept
    {
        framePos_ = 0;
        edgeCount_ = 0u;
        windowPeak_ = 0.0f;
        prevSample_ = 0.0f;
        armed_ = true;
        inPulse_ = false;
        hasPendingLead_ = false;
        hasPendingTrail_ = false;
        pendingCompleteLead_ = 0u;
        curPulseCompleteLead_ = 0u;
        pendingLead_ = 0;
        pendingTrail_ = 0;
        curPulseStart_ = 0;
        pendingFracLead_ = 0.0f;
        pendingFracTrail_ = 0.0f;
        curPulseFracStart_ = 0.0f;
        pendingPeak_ = 0.0f;
        curPulsePeak_ = 0.0f;
        frequencyHz_ = 0.0f;
        periodSamples_ = 0.0f;
        confidence_ = 0.0f;
        locked_ = false;
        silent_ = true;
        silentFrames_ = 0u;
    }

    // Setup-time deep clear including fixed bitset/edge buffers.
    void Clear() noexcept
    {
        Reset();
        bits_.fill(0ull);
        edges_.fill(PulseEdge{});
    }

    bool Process(float sample) noexcept
    {
        const float s = math::Sanitize(sample, 1.0e20f);
        const float absS = math::Abs(s);
        windowPeak_ = math::Max(windowPeak_, absS);

        if (absS >= noiseFloor_)
        {
            silentFrames_ = 0u;
            silent_ = false;
        }
        else if (++silentFrames_ >= windowSize_)
        {
            silentFrames_ = windowSize_;
            silent_ = true;
            locked_ = false;
            frequencyHz_ = 0.0f;
            periodSamples_ = 0.0f;
            confidence_ = 0.0f;
        }

        const std::int32_t idx = framePos_;

        if (!inPulse_)
        {
            if (idx == 0 && s > 0.0f)
            {
                // Window begins mid-positive-lobe: include [0..firstNeg) in the
                // bitstream for full head coverage, while excluding index 0 from
                // sub-sample rising-edge timing statistics.
                pendingLead_ = 0;
                pendingFracLead_ = 0.0f;
                pendingPeak_ = s;
                pendingCompleteLead_ = 0u;
                hasPendingLead_ = true;
            }
            else if (s < -noiseFloor_)
            {
                armed_ = true;
                hasPendingLead_ = false;
            }

            if (idx > 0 && armed_ && prevSample_ <= 0.0f && s > 0.0f)
            {
                const float denom = s - prevSample_;
                pendingLead_ = idx - 1;
                pendingFracLead_ = (denom > 0.0f) ? (-prevSample_ / denom) : 0.0f;
                pendingPeak_ = s;
                pendingCompleteLead_ = 1u;
                hasPendingLead_ = true;
            }
            else if (hasPendingLead_)
            {
                if (s <= 0.0f)
                {
                    hasPendingLead_ = false;
                }
                else
                {
                    pendingPeak_ = math::Max(pendingPeak_, s);
                }
            }

            if (hasPendingLead_ && pendingPeak_ >= noiseFloor_)
            {
                inPulse_ = true;
                curPulseStart_ = pendingLead_;
                curPulseFracStart_ = pendingFracLead_;
                curPulsePeak_ = pendingPeak_;
                curPulseCompleteLead_ = pendingCompleteLead_;
                armed_ = false;
                hasPendingLead_ = false;
                hasPendingTrail_ = false;
            }
        }
        else
        {
            curPulsePeak_ = math::Max(curPulsePeak_, s);

            if (prevSample_ >= 0.0f && s < 0.0f)
            {
                const float denom = prevSample_ - s;
                pendingTrail_ = (idx > 0) ? (idx - 1) : 0;
                pendingFracTrail_ = (denom > 0.0f && idx > 0) ? (prevSample_ / denom) : 0.0f;
                hasPendingTrail_ = true;
            }
            else if (s >= 0.0f)
            {
                hasPendingTrail_ = false;
            }

            if (s < -noiseFloor_)
            {
                if (edgeCount_ < kMaxEdges)
                {
                    const std::int32_t trail = hasPendingTrail_
                                                   ? math::Max<std::int32_t>(curPulseStart_ + 1, pendingTrail_)
                                                   : math::Max<std::int32_t>(curPulseStart_ + 1, idx);
                    edges_[edgeCount_++] = PulseEdge{
                        curPulseStart_,
                        trail,
                        curPulsePeak_,
                        curPulseFracStart_,
                        hasPendingTrail_ ? pendingFracTrail_ : 0.0f,
                        curPulseCompleteLead_,
                        hasPendingTrail_ ? std::uint8_t{1u} : std::uint8_t{0u},
                    };
                }
                inPulse_ = false;
                hasPendingTrail_ = false;
                armed_ = true;
            }
        }

        prevSample_ = s;
        ++framePos_;

        if (static_cast<std::size_t>(framePos_) < windowSize_)
            return false;

        if (inPulse_ && edgeCount_ < kMaxEdges)
        {
            edges_[edgeCount_++] = PulseEdge{
                curPulseStart_,
                static_cast<std::int32_t>(windowSize_),
                curPulsePeak_,
                curPulseFracStart_,
                0.0f,
                curPulseCompleteLead_,
                0u,
            };
        }

        AnalyzeWindow();

        // Preserve arming across clean window boundaries when already below zero so
        // slow rising segments inside [-noiseFloor_, 0] do not lose their next pulse.
        armed_ = inPulse_ ? (s < -noiseFloor_) : (armed_ || (s < -noiseFloor_));
        framePos_ = 0;
        edgeCount_ = 0u;
        windowPeak_ = 0.0f;
        inPulse_ = false;
        hasPendingLead_ = false;
        hasPendingTrail_ = false;
        return true;
    }

    float FrequencyHz() const noexcept { return frequencyHz_; }
    float PeriodSamples() const noexcept { return periodSamples_; }
    float Confidence() const noexcept { return confidence_; }
    bool IsLocked() const noexcept { return locked_; }
    bool IsSilent() const noexcept { return silent_; }
    std::size_t WindowSize() const noexcept { return windowSize_; }

private:
    void SetBitRange(std::int32_t begin, std::int32_t end) noexcept
    {
        if (begin < 0)
            begin = 0;
        if (end > static_cast<std::int32_t>(windowSize_))
            end = static_cast<std::int32_t>(windowSize_);
        if (begin >= end)
            return;

        const std::size_t uBegin = static_cast<std::size_t>(begin);
        const std::size_t uEnd = static_cast<std::size_t>(end);
        const std::size_t wStart = uBegin >> 6u;
        const std::size_t bStart = uBegin & 63u;
        const std::size_t wLast = (uEnd - 1u) >> 6u;
        const std::size_t bEnd = uEnd & 63u; // 0 means bit 63 (inclusive) -> full word mask

        const std::uint64_t startMask = ~0ull << bStart;
        const std::uint64_t endMask = (bEnd == 0u) ? ~0ull : ((1ull << bEnd) - 1ull);

        if (wStart == wLast)
        {
            bits_[wStart] |= (startMask & endMask);
            return;
        }

        bits_[wStart] |= startMask;
        for (std::size_t w = wStart + 1u; w < wLast; ++w)
            bits_[w] = ~0ull;
        bits_[wLast] |= endMask;
    }

    float ComputeDissim(std::size_t tau,
                        std::size_t halfWords,
                        std::uint64_t onesA) const noexcept
    {
        const std::size_t wordShift = tau >> 6u;
        const std::size_t bitShift = tau & 63u;
        std::uint64_t xorCount = 0u;
        std::uint64_t onesB = 0u;

        if (bitShift == 0u)
        {
            for (std::size_t w = 0u; w < halfWords; ++w)
            {
                const std::uint64_t b = bits_[w + wordShift];
                xorCount += static_cast<std::uint64_t>(math::PopCount64(bits_[w] ^ b));
                onesB += static_cast<std::uint64_t>(math::PopCount64(b));
            }
        }
        else
        {
            const std::size_t invShift = 64u - bitShift;
            for (std::size_t w = 0u; w < halfWords; ++w)
            {
                const std::uint64_t b = (bits_[w + wordShift] >> bitShift)
                                      | (bits_[w + wordShift + 1u] << invShift);
                xorCount += static_cast<std::uint64_t>(math::PopCount64(bits_[w] ^ b));
                onesB += static_cast<std::uint64_t>(math::PopCount64(b));
            }
        }

        const std::uint64_t denom = onesA + onesB;
        return denom > 0u
                   ? static_cast<float>(xorCount) / static_cast<float>(denom)
                   : 1.0f;
    }

    void ClearEstimate() noexcept
    {
        locked_ = false;
        frequencyHz_ = 0.0f;
        periodSamples_ = 0.0f;
        confidence_ = 0.0f;
    }

    void AnalyzeWindow() noexcept
    {
        if (windowPeak_ < noiseFloor_ || edgeCount_ < 2u || silentFrames_ >= windowSize_)
        {
            ClearEstimate();
            if (windowPeak_ < noiseFloor_)
                silent_ = true;
            return;
        }

        for (std::size_t w = 0u; w < windowWords_; ++w)
            bits_[w] = 0ull;

        const float pulseThresh = kPulsePeakRatio * windowPeak_;
        std::size_t strongCount = 0u;
        for (std::size_t i = 0u; i < edgeCount_; ++i)
        {
            const PulseEdge& e = edges_[i];
            if (e.peak >= pulseThresh)
            {
                SetBitRange(e.leadingEdge, e.trailingEdge);
                ++strongCount;
            }
        }

        if (strongCount < 2u)
        {
            ClearEstimate();
            return;
        }

        const std::size_t halfWords = windowWords_ / 2u;
        std::uint64_t onesA = 0u;
        for (std::size_t w = 0u; w < halfWords; ++w)
            onesA += static_cast<std::uint64_t>(math::PopCount64(bits_[w]));

        if (onesA < 2u)
        {
            ClearEstimate();
            return;
        }

        // Pass 1: find global minimum dissimilarity across [minPeriod_, maxPeriod_].
        float bestRatio = 1.0f;
        std::size_t bestLag = minPeriod_;
        for (std::size_t tau = minPeriod_; tau <= maxPeriod_; ++tau)
        {
            const float d = ComputeDissim(tau, halfWords, onesA);
            if (d < bestRatio)
            {
                bestRatio = d;
                bestLag = tau;
            }
        }

        if (bestRatio > 0.25f)
        {
            locked_ = false;
            frequencyHz_ = 0.0f;
            periodSamples_ = 0.0f;
            confidence_ = math::Max(0.0f, 1.0f - 2.0f * bestRatio);
            return;
        }

        // Pass 2: select the earliest local minimum within acceptThresh (augmented by
        // the O(1/tau) 1-bit grid quantization bound at short periods) so short-period
        // fundamentals T are preferred over integer multiples 2*T, 3*T, ...
        const float acceptThresh = math::Clamp(
            math::Max(bestRatio + 0.03f, bestRatio * 1.5f),
            0.025f,
            0.25f);

        std::size_t tauEst = bestLag;
        float estRatio = bestRatio;
        float dPrev = (minPeriod_ > 1u) ? ComputeDissim(minPeriod_ - 1u, halfWords, onesA) : 1.0f;
        float dCur = ComputeDissim(minPeriod_, halfWords, onesA);
        float dNext = (minPeriod_ < maxPeriod_)
                          ? ComputeDissim(minPeriod_ + 1u, halfWords, onesA)
                          : 1.0f;
        float valleyPrev = 1.0f;
        float valleyNext = 1.0f;

        for (std::size_t tau = minPeriod_; tau <= maxPeriod_; ++tau)
        {
            const bool leLeft = (dCur <= dPrev);
            const bool leRight = (tau == maxPeriod_) || (dCur <= dNext);
            const float quantAllowance = math::Min(0.28f, 1.5f / static_cast<float>(tau));
            const float localThresh = math::Clamp(
                math::Max(acceptThresh, bestRatio + quantAllowance),
                0.025f,
                0.30f);
            if (leLeft && leRight && dCur <= localThresh)
            {
                tauEst = tau;
                estRatio = dCur;
                valleyPrev = (tau > minPeriod_) ? dPrev : dCur;
                valleyNext = (tau < maxPeriod_) ? dNext : dCur;
                break;
            }

            dPrev = dCur;
            dCur = dNext;
            dNext = (tau + 2u <= maxPeriod_) ? ComputeDissim(tau + 2u, halfWords, onesA) : 1.0f;
        }

        // Sub-sample refinement via zero-crossing period spacing across strong pulses.
        // Comparing variance between rising and falling crossings handles both rising
        // and falling sawtooth waves without jump-interpolation bias.
        const double tauF = static_cast<double>(tauEst);
        const double loSpan = 0.80 * tauF;
        const double hiSpan = 1.20 * tauF;

        double sumDeltaLead = 0.0;
        double sumSqLead = 0.0;
        std::size_t countLead = 0u;

        double sumDeltaTrail = 0.0;
        double sumSqTrail = 0.0;
        std::size_t countTrail = 0u;

        for (std::size_t i = 0u; i + 1u < edgeCount_; ++i)
        {
            const PulseEdge& ei = edges_[i];
            if (ei.peak < pulseThresh)
                continue;

            const double tiLead = static_cast<double>(ei.leadingEdge) + static_cast<double>(ei.fracLeading);
            const double tiTrail = static_cast<double>(ei.trailingEdge) + static_cast<double>(ei.fracTrailing);

            double bestDiff = 1e12;
            std::size_t matchIdx = i;
            for (std::size_t j = i + 1u; j < edgeCount_; ++j)
            {
                const PulseEdge& ej = edges_[j];
                if (ej.peak < pulseThresh)
                    continue;
                const double approxSpan = static_cast<double>(ej.leadingEdge - ei.leadingEdge);
                if (approxSpan > hiSpan + 4.0)
                    break;
                if (approxSpan >= loSpan - 4.0 && approxSpan <= hiSpan + 4.0)
                {
                    const double err = math::Abs(approxSpan - tauF);
                    if (err < bestDiff)
                    {
                        bestDiff = err;
                        matchIdx = j;
                    }
                }
            }

            if (matchIdx > i)
            {
                const PulseEdge& em = edges_[matchIdx];
                if (ei.completeLead != 0u && em.completeLead != 0u)
                {
                    const double dtLead = (static_cast<double>(em.leadingEdge) + static_cast<double>(em.fracLeading)) - tiLead;
                    if (dtLead >= loSpan && dtLead <= hiSpan)
                    {
                        const double delta = dtLead - tauF;
                        sumDeltaLead += delta;
                        sumSqLead += delta * delta;
                        ++countLead;
                    }
                }
                if (ei.completeTrail != 0u && em.completeTrail != 0u)
                {
                    const double dtTrail = (static_cast<double>(em.trailingEdge) + static_cast<double>(em.fracTrailing)) - tiTrail;
                    if (dtTrail >= loSpan && dtTrail <= hiSpan)
                    {
                        const double delta = dtTrail - tauF;
                        sumDeltaTrail += delta;
                        sumSqTrail += delta * delta;
                        ++countTrail;
                    }
                }
            }
        }

        double refinedPeriod = tauF;
        if (countLead >= 1u || countTrail >= 1u)
        {
            const double meanDeltaLead = countLead > 0u ? sumDeltaLead / static_cast<double>(countLead) : 0.0;
            const double meanDeltaTrail = countTrail > 0u ? sumDeltaTrail / static_cast<double>(countTrail) : 0.0;
            const double varLead = countLead >= 2u
                                       ? (sumSqLead / static_cast<double>(countLead) - meanDeltaLead * meanDeltaLead)
                                       : 1e9;
            const double varTrail = countTrail >= 2u
                                        ? (sumSqTrail / static_cast<double>(countTrail) - meanDeltaTrail * meanDeltaTrail)
                                        : 1e9;

            if (countTrail >= 2u && (countLead < 2u || varTrail < varLead))
                refinedPeriod = tauF + meanDeltaTrail;
            else if (countLead >= 1u)
                refinedPeriod = tauF + meanDeltaLead;
            else
                refinedPeriod = tauF + meanDeltaTrail;
        }
        else if (tauEst > minPeriod_ && tauEst < maxPeriod_)
        {
            const double a = static_cast<double>(valleyPrev);
            const double b = static_cast<double>(estRatio);
            const double c = static_cast<double>(valleyNext);
            const double denom = 2.0 * (a - 2.0 * b + c);
            if (denom > 1e-12)
                refinedPeriod = tauF + math::Clamp((a - c) / denom, -0.5, 0.5);
        }

        refinedPeriod = math::Clamp(refinedPeriod,
                                    static_cast<double>(minPeriod_) * 0.9,
                                    static_cast<double>(maxPeriod_) * 1.1);

        periodSamples_ = static_cast<float>(refinedPeriod);
        frequencyHz_ = static_cast<float>(sampleRate_ / refinedPeriod);
        confidence_ = math::Clamp(1.0f - 2.0f * estRatio, 0.0f, 1.0f);
        locked_ = true;
    }

    double sampleRate_ = 48000.0;
    double minHz_ = 50.0;
    double maxHz_ = 1200.0;
    std::size_t windowSize_ = MaxWindowSamples;
    std::size_t windowWords_ = kMaxWords;
    std::size_t minPeriod_ = 40u;
    std::size_t maxPeriod_ = 960u;
    std::size_t silentFrames_ = 0u;
    std::size_t edgeCount_ = 0u;

    std::int32_t framePos_ = 0;
    std::int32_t pendingLead_ = 0;
    std::int32_t pendingTrail_ = 0;
    std::int32_t curPulseStart_ = 0;

    float noiseFloor_ = 0.01f;
    float windowPeak_ = 0.0f;
    float prevSample_ = 0.0f;
    float pendingFracLead_ = 0.0f;
    float pendingFracTrail_ = 0.0f;
    float curPulseFracStart_ = 0.0f;
    float pendingPeak_ = 0.0f;
    float curPulsePeak_ = 0.0f;
    float frequencyHz_ = 0.0f;
    float periodSamples_ = 0.0f;
    float confidence_ = 0.0f;

    bool armed_ = true;
    bool inPulse_ = false;
    bool hasPendingLead_ = false;
    bool hasPendingTrail_ = false;
    bool locked_ = false;
    bool silent_ = true;
    std::uint8_t pendingCompleteLead_ = 0u;
    std::uint8_t curPulseCompleteLead_ = 0u;

    std::array<std::uint64_t, kMaxWords> bits_{};
    std::array<PulseEdge, kMaxEdges> edges_{};
};

} // namespace protocodus::dsp::spectral
