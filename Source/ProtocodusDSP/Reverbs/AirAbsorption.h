#pragma once

// Atmospheric sound absorption (ISO 9613-1:1993) and continuous three-shelf
// TPT SVF approximation across native audio sample rates (44.1 to 192 kHz)
// and propagation distances from 0 to 28 metres.
//
// Physics (ISO 9613-1:1993, "Acoustics -- Attenuation of sound during
// propagation outdoors -- Part 1: Calculation of the absorption of sound by
// the atmosphere"):
//   Pure-tone attenuation alpha(f) in dB/m combines three mechanisms:
//   - Classical (viscous + thermal) and rotational relaxation: proportional
//     to f^2, independent of humidity.
//   - Oxygen (O2) vibrational relaxation around f_rO (~25-40 kHz at 50% RH).
//   - Nitrogen (N2) vibrational relaxation around f_rN (~200-500 Hz at 50% RH).
//
// Extracted from Binaurel's AirAbsorption.h and RoomModel.cpp.

#include "ProtocodusDSP/Filters/TptStateVariable.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"

#include <array>
#include <cstddef>

namespace protocodus::dsp::reverbs {

// ISO 9613-1:1993 pure-tone atmospheric attenuation in dB/m at standard sea-
// level pressure (101.325 kPa). Default environment: 20 C, 50% relative humidity.
// Inputs are sanitized: non-finite or non-positive frequency returns 0.0;
// temperature is clamped to [-40, 80] C; relative humidity to [0, 100] %.
inline double AirAbsorptionDbPerMetre(double frequencyHz, double celsius = 20.0,
                                      double relativeHumidityPercent = 50.0) noexcept
{
    if (!math::IsFinite(frequencyHz) || !(frequencyHz > 0.0))
        return 0.0;

    // [spec] ISO 9613-1:1993 Section 5: reference temperature T0 = 293.15 K (20 C),
    // triple-point temperature T01 = 273.16 K, reference pressure p_r = 101.325 kPa.
    const double tC = math::IsFinite(celsius) ? math::Clamp(celsius, -40.0, 80.0) : 20.0;
    const double rh = math::IsFinite(relativeHumidityPercent)
                          ? math::Clamp(relativeHumidityPercent, 0.0, 100.0)
                          : 50.0;

    const double T = tC + 273.15;
    constexpr double kT0 = 293.15;   // [spec] ISO 9613-1:1993 ref temp (K)
    constexpr double kT01 = 273.16;  // [spec] ISO 9613-1:1993 triple-point temp (K)

    // [spec] ISO 9613-1:1993 Annex B eq. (B.2)-(B.3): saturation vapour pressure
    // ratio C = -6.8346 * (T01 / T)^1.261 + 4.6151, molar concentration h (%).
    const double cSat = -6.8346 * math::Pow(kT01 / T, 1.261) + 4.6151;
    const double h = rh * math::Exp10(cSat); // p_a / p_r = 1 at standard pressure

    // [spec] ISO 9613-1:1993 eq. (3)-(4): O2 and N2 relaxation frequencies (Hz).
    const double frO = 24.0 + 4.04e4 * h * (0.02 + h) / (0.391 + h);
    const double frN = math::Pow(T / kT0, -0.5) *
                       (9.0 + 280.0 * h * math::Exp(-4.170 * (math::Pow(T / kT0, -1.0 / 3.0) - 1.0)));

    // [spec] ISO 9613-1:1993 eq. (5): alpha in dB/m at p_a / p_r = 1.
    const double f2 = frequencyHz * frequencyHz;
    const double tr = T / kT0;
    const double classical = 1.84e-11 * math::Sqrt(tr);
    const double vibO2 = 0.01275 * math::Exp(-2239.1 / T) / (frO + f2 / frO);
    const double vibN2 = 0.1068 * math::Exp(-3352.0 / T) / (frN + f2 / frN);
    return 8.686 * f2 * (classical + math::Pow(tr, -2.5) * (vibO2 + vibN2));
}

constexpr std::size_t kAirAbsorptionSections = 3;
using AirAbsorptionSections = std::array<filters::TptSvfSection<float>, kAirAbsorptionSections>;

// Fitted 3-section high-shelf parameters for one native sample rate at 20 C / 50% RH.
struct AirAbsorptionFit
{
    double sampleRate;
    std::array<double, kAirAbsorptionSections> hz;
    std::array<double, kAirAbsorptionSections> q;
    std::array<double, kAirAbsorptionSections> slope0;
    std::array<double, kAirAbsorptionSections> slope28;
};

// Pre-fitted continuous 3-section TPT SVF high-shelf cascade approximating
// ISO 9613-1 atmospheric absorption at 20 C / 50% RH over 0..28 metres and
// 20 Hz..20 kHz across {44.1, 48, 88.2, 96, 192} kHz.
//
// Zero allocations, real-time-safe Design(), and stateful 3-section Process()
// with O(1) Reset().
class AirAbsorption
{
public:
    static constexpr double kMaximumMetres = 28.0; // [estimate] Binaurel fitted distance ceiling (m)

    AirAbsorption() noexcept { Prepare(48000.0); }

    explicit AirAbsorption(double sampleRate) noexcept { Prepare(sampleRate); }

    void Prepare(double sampleRate) noexcept
    {
        rate_ = (math::IsFinite(sampleRate) && sampleRate > 0.0) ? sampleRate : 48000.0;
        fit_ = FitFor(rate_);
        const double limit = 0.49 * rate_;
        for (std::size_t k = 0; k < kAirAbsorptionSections; ++k)
        {
            const double fc = fit_.hz[k] < limit ? fit_.hz[k] : limit;
            g_[k] = static_cast<float>(math::Tan(math::kPi * fc / rate_));
        }
    }

    // Nearest native-rate table entry. Accuracy is verified at the five native
    // host rates {44.1, 48, 88.2, 96, 192} kHz; intermediate rates remain
    // stable with cutoff clamped below Nyquist.
    static const AirAbsorptionFit& FitFor(double sampleRate) noexcept
    {
        // [estimate] Binaurel native-rate least-squares fits against ISO 9613-1
        // at 20 C / 50% RH over 0..28 m (Docs/research/air-fit-2026-10-24.json).
        static constexpr std::array<AirAbsorptionFit, 5> kFits{{
            {44100.0,
             {{1860.6495053276253, 13153.030805640072, 15309.910631787126}},
             {{0.16399606638836331, 0.50523089139028565, 0.39076718270619321}},
             {{0.0078356268977165591, 0.27959054783356424, 0.28727599124088066}},
             {{0.0060607849692494477, 0.30214408274407839, 0.26321397985375811}}},
            {48000.0,
             {{2023.6923762100155, 14091.221931410209, 16514.852477414763}},
             {{0.150000006026733, 0.50825544321969751, 0.39273807136798616}},
             {{0.0070033487583317615, 0.27842556042166383, 0.37872425724680703}},
             {{0.006202356123867, 0.34216222246668448, 0.29940518682851069}}},
            {88200.0,
             {{1094.6638590065049, 14131.713906216135, 20773.080663713554}},
             {{0.27166682153975324, 0.54135800674472356, 0.7051586561353953}},
             {{0.0079257520655780407, 0.50940984290519598, 0.31029860932926839}},
             {{0.0060863745680279678, 0.4716520535059584, 0.38473169301223242}}},
            {96000.0,
             {{1071.1077615347881, 20922.37914110603, 14261.037281049048}},
             {{0.2776202588888258, 0.7324065435360172, 0.54424632311924526}},
             {{0.0080456140330769799, 0.3025412810603943, 0.52668703564250485}},
             {{0.0060619741722562487, 0.37860744821198672, 0.48822128024876943}}},
            {192000.0,
             {{1024.9150882168838, 21408.621806536179, 14731.260710782684}},
             {{0.30170502350649037, 0.85328676507732315, 0.55675836388603084}},
             {{0.0088454226214734651, 0.27318661339044797, 0.59147455175696972}},
             {{0.0061236260071434855, 0.35420796504422192, 0.55040986342228548}}},
        }};
        const double sr = (math::IsFinite(sampleRate) && sampleRate > 0.0) ? sampleRate : 48000.0;
        std::size_t best = 0;
        for (std::size_t i = 1; i < kFits.size(); ++i)
        {
            if (math::Abs(sr - kFits[i].sampleRate) < math::Abs(sr - kFits[best].sampleRate))
                best = i;
        }
        return kFits[best];
    }

    // Compute the 3 cascaded TPT SVF high-shelf sections for propagation
    // distance `metres` (sanitized to [0, kMaximumMetres]; 0 m gives unity).
    void Design(double metres, AirAbsorptionSections& output) const noexcept
    {
        if (!math::IsFinite(metres) || !(metres > 0.0))
            metres = 0.0;
        if (metres > kMaximumMetres)
            metres = kMaximumMetres;

        const double t = metres / kMaximumMetres;
        for (std::size_t k = 0; k < kAirAbsorptionSections; ++k)
        {
            const double db = -metres * ((1.0 - t) * fit_.slope0[k] + t * fit_.slope28[k]);
            const double a = math::DecibelsToGain(0.5 * math::Clamp(db, -120.0, 120.0));
            output[k] = filters::TptSvfSection<float>::FromPrewarped(
                filters::TptSvfMode::HighShelf, g_[k], static_cast<float>(fit_.q[k]),
                static_cast<float>(a));
        }
    }

    // Convenience stateful cascade filter applying an AirAbsorptionSections bank.
    struct Filter
    {
        std::array<float, kAirAbsorptionSections> ic1{};
        std::array<float, kAirAbsorptionSections> ic2{};

        void Reset() noexcept
        {
            ic1.fill(0.0f);
            ic2.fill(0.0f);
        }

        float Process(float input, const AirAbsorptionSections& sections) noexcept
        {
            float x = math::IsFinite(input) ? input : 0.0f;
            for (std::size_t k = 0; k < kAirAbsorptionSections; ++k)
                x = sections[k].Process(x, ic1[k], ic2[k]);
            return x;
        }
    };

private:
    double rate_ = 48000.0;
    AirAbsorptionFit fit_{};
    std::array<float, kAirAbsorptionSections> g_{};
};

static_assert(alignof(AirAbsorption) <= 8, "AirAbsorption alignment must stay <= 8 bytes");
static_assert(alignof(AirAbsorption::Filter) <= 8, "AirAbsorption::Filter alignment must stay <= 8 bytes");

} // namespace protocodus::dsp::reverbs
