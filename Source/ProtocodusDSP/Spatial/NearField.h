#pragma once

// Rigid-sphere near-field distance compensation relative to a 1.2 m HRTF
// measurement distance (Duda & Martens 1998 rigid-sphere parallax/diffraction).
//
// Physics:
//   When a point source moves closer than ~1.2 m to a spherical head, rigid-
//   sphere acoustic diffraction creates strong ILD boost on the ipsilateral
//   ear, low-frequency proximity boost, high-frequency spectral tilt, and small
//   ear-relative arrival-time parallax shifts beyond straight-line 1/r
//   spreading (which is divided out of the fitted target).
//
//   The cue is parameterized over (headScale in [0.8, 1.2], log(metres) for
//   metres in [0.2, 20.0], incidence in [0, pi]) via trilinear interpolation
//   into the pre-fitted ideal-sphere LUT (`NearFieldData.h`):
//     - Broadband gain (linear)
//     - Two fixed-pole (Q = 0.5) second-order TPT SVF high shelves at
//       300 Hz / scale and 3000 Hz / scale: H(s) = 1 + (high - 1) * HP2(s),
//       minimum-phase for all positive `high` gains
//     - Ear-relative arrival time offset in [-15 us, +100 us] (no bulk r/c delay)
//   At `metres == kReferenceMetres` (1.2 m) the output is exact unity identity.
//
// Extracted from Binaurel's NearField.{h,cpp} and NearFieldData.h.

#include "ProtocodusDSP/Filters/TptStateVariable.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Spatial/NearFieldData.h"

#include <array>
#include <cstddef>

namespace protocodus::dsp::spatial {

constexpr std::size_t kNearFieldSections = 2;

struct NearFieldCue
{
    float gain = 1.0f;
    double arrivalSeconds = 0.0;
    std::array<filters::TptSvfSection<float>, kNearFieldSections> sections{};
};

class NearField
{
public:
    static constexpr double kReferenceMetres = 1.2;            // [spec] KU100 / standard HRTF measurement distance (m)
    static constexpr double kMinMetres = 0.2;                  // [estimate] LUT minimum fitted distance (m)
    static constexpr double kMaxMetres = 20.0;                 // [estimate] LUT maximum fitted distance (m)
    static constexpr double kMinHeadScale = 0.8;               // [estimate] LUT minimum adult head scale
    static constexpr double kMaxHeadScale = 1.2;               // [estimate] LUT maximum adult head scale
    static constexpr double kMinimumArrivalSeconds = -0.000015; // [estimate] conservative lower arrival clamp (-15 us)
    static constexpr double kMaximumArrivalSeconds = 0.000100;  // [estimate] upper arrival clamp (+100 us)

    NearField() noexcept { Prepare(48000.0); }

    explicit NearField(double sampleRate) noexcept { Prepare(sampleRate); }

    void Prepare(double sampleRate) noexcept
    {
        rate_ = (math::IsFinite(sampleRate) && sampleRate >= 1000.0) ? sampleRate : 48000.0;
        scale_ = -1.0; // force pole precompute on next Design()
        TouchLookupTable();
    }

    // Real-time-safe trilinear LUT lookup and 2-section TPT SVF coefficient design.
    // All inputs are sanitized (NaN/Inf fall back to reference defaults).
    NearFieldCue Design(double metres, double incidenceRadians, double headScale = 1.0) noexcept
    {
        const double m = math::IsFinite(metres)
                             ? math::Clamp(metres, kMinMetres, kMaxMetres)
                             : kReferenceMetres;
        const double inc = math::IsFinite(incidenceRadians)
                               ? math::Clamp(incidenceRadians, 0.0, math::kPi)
                               : 0.0;
        const double sc = math::IsFinite(headScale)
                              ? math::Clamp(headScale, kMinHeadScale, kMaxHeadScale)
                              : 1.0;

        if (sc != scale_)
        {
            const double limit = 0.49 * rate_;
            for (std::size_t k = 0; k < kNearFieldSections; ++k)
            {
                const double fc = math::Min(detail::kNearFieldHz[k] / sc, limit);
                const float g = static_cast<float>(math::Tan(math::kPi * fc / rate_));
                const auto c = filters::TptSvfCoefficients<float>::FromPrewarped(g, 2.0f);
                poles_[k] = filters::TptSvfSection<float>{c.a1, c.a2, c.a3, 1.0f, 0.0f, 0.0f};
            }
            scale_ = sc;
        }

        NearFieldCue result;
        result.sections = poles_;
        // At the measurement reference distance the cue is exact identity.
        if (m == kReferenceMetres)
            return result;

        const double logMetres = math::Log(m);
        const std::size_t s = Interval(detail::kNearFieldScales, sc);
        const std::size_t d = Interval(detail::kNearFieldLogDistances, logMetres);
        const std::size_t a = Interval(detail::kNearFieldAngles, inc);

        const double ws = math::Clamp(
            (sc - detail::kNearFieldScales[s]) /
                (detail::kNearFieldScales[s + 1] - detail::kNearFieldScales[s]),
            0.0, 1.0);
        const double wd = math::Clamp(
            (logMetres - detail::kNearFieldLogDistances[d]) /
                (detail::kNearFieldLogDistances[d + 1] - detail::kNearFieldLogDistances[d]),
            0.0, 1.0);
        const double wa = math::Clamp(
            (inc - detail::kNearFieldAngles[a]) /
                (detail::kNearFieldAngles[a + 1] - detail::kNearFieldAngles[a]),
            0.0, 1.0);

        double value[4]{};
        for (std::size_t i = 0; i < 2; ++i)
        {
            const double wi = i ? ws : (1.0 - ws);
            for (std::size_t j = 0; j < 2; ++j)
            {
                const double wij = wi * (j ? wd : (1.0 - wd));
                for (std::size_t k = 0; k < 2; ++k)
                {
                    const double w = wij * (k ? wa : (1.0 - wa));
                    for (std::size_t q = 0; q < 4; ++q)
                        value[q] += w * static_cast<double>(
                                            detail::kNearFieldParameters[s + i][d + j][a + k][q]);
                }
            }
        }

        result.gain = static_cast<float>(math::DecibelsToGain(value[0]));
        result.arrivalSeconds =
            math::Clamp(value[3], kMinimumArrivalSeconds, kMaximumArrivalSeconds);

        for (std::size_t k = 0; k < kNearFieldSections; ++k)
        {
            const float high = static_cast<float>(math::DecibelsToGain(value[k + 1]));
            auto& sec = result.sections[k];
            // H = 1 + (high - 1) * HP2; positive `high` yields minimum-phase zeros
            // while poles stay shared, fixed-Q (Q = 0.5), independent of gain.
            sec.m0 = high;
            sec.m1 = 2.0f * (1.0f - high);
            sec.m2 = 1.0f - high;
        }
        return result;
    }

    // Conservative integer guard samples needed to accommodate the negative
    // arrival-time bound (-15 us, padded to 20 us for integer safety).
    static std::size_t GuardSamples(double sampleRate) noexcept
    {
        const double sr = (math::IsFinite(sampleRate) && sampleRate > 0.0) ? sampleRate : 48000.0;
        return static_cast<std::size_t>(math::Ceil(0.000020 * sr));
    }

    // Convenience stateful 2-section cascade filter for applying a NearFieldCue.
    struct Filter
    {
        std::array<float, kNearFieldSections> ic1{};
        std::array<float, kNearFieldSections> ic2{};

        void Reset() noexcept
        {
            ic1.fill(0.0f);
            ic2.fill(0.0f);
        }

        float Process(float input, const NearFieldCue& cue) noexcept
        {
            float x = (math::IsFinite(input) ? input : 0.0f) * cue.gain;
            for (std::size_t k = 0; k < kNearFieldSections; ++k)
                x = cue.sections[k].Process(x, ic1[k], ic2[k]);
            return x;
        }
    };

private:
    template <std::size_t N>
    static std::size_t Interval(const double (&grid)[N], double v) noexcept
    {
        std::size_t low = 0;
        std::size_t high = N - 1;
        while (high - low > 1)
        {
            const std::size_t mid = (low + high) / 2;
            if (v < grid[mid])
                high = mid;
            else
                low = mid;
        }
        return low;
    }

    static void TouchLookupTable() noexcept
    {
        // Bounded read-only first touches at Prepare() time to avoid first-hit
        // page faults on the audio thread.
        constexpr std::size_t kCount = 3 * 33 * 37 * 4;
        for (std::size_t i = 0; i < kCount; i += 1024)
        {
            const volatile float* p =
                &detail::kNearFieldParameters[i / (33 * 37 * 4)][(i / (37 * 4)) % 33]
                                             [(i / 4) % 37][i % 4];
            const float v = *p;
            (void)v;
        }
        const volatile float* last = &detail::kNearFieldParameters[2][32][36][3];
        const float vLast = *last;
        (void)vLast;
    }

    double rate_ = 48000.0;
    double scale_ = -1.0;
    std::array<filters::TptSvfSection<float>, kNearFieldSections> poles_{};
};

static_assert(alignof(NearFieldCue) <= 8, "NearFieldCue alignment must stay <= 8 bytes");
static_assert(alignof(NearField) <= 8, "NearField alignment must stay <= 8 bytes");
static_assert(alignof(NearField::Filter) <= 8, "NearField::Filter alignment must stay <= 8 bytes");

} // namespace protocodus::dsp::spatial
