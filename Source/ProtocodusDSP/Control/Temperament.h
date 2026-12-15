#pragma once

// Historical keyboard temperaments and traditional mallet tuning scales.
//
// Part 1: Nine historical keyboard temperaments referenced to A = 0 cents
// (Equal, Pythagorean, 5-limit Just Intonation, Quarter-Comma Meantone,
// Werckmeister III, Kirnberger III, Vallotti, Kellner, and Young No. 2).
// All tables are exact compile-time constexpr expressions from the Pythagorean
// fifth deviation and syntonic comma, gathered from Keyra (PianoModel.cpp) and
// Oregana (Temperament.h).
//
// Part 2: Seven traditional mallet tuning scales (Equal, Bala 7-equal, Chopi
// timbila, Pentatonic 5-equal, Sambla, Birifor kogyil, and Sena valimba) plus
// deterministic 3-draw per-key scatter (KeyScatter), gathered from Maremba
// (Tunings.h).
//
// Header-only C++17, zero <cmath>/<cstring>/<vector>, constexpr tables,
// alignof <= 8.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"

#include <array>
#include <cstdint>

namespace protocodus::dsp::control {

// ---------------------------------------------------------------------------
// Historical keyboard temperaments (A = 0 cents, pitch class 0 = C .. 11 = B)
// ---------------------------------------------------------------------------

// [spec] Pythagorean fifth deviation from 12-TET: 1200 * log2(3/2) - 700 cents.
inline constexpr double kPythagoreanFifthCents = 1.955000865387433;
// [spec] Syntonic comma: 1200 * log2(81/80) cents.
inline constexpr double kSyntonicCommaCents = 21.506289596714828;
// [spec] Quarter-comma meantone fifth deviation from 12-TET: P - SC / 4.
inline constexpr double kQuarterCommaFifthCents = kPythagoreanFifthCents - 0.25 * kSyntonicCommaCents;

enum class HistoricalTemperament : int
{
    Equal = 0,
    Pythagorean = 1,
    Just = 2,
    QuarterCommaMeantone = 3,
    WerckmeisterIII = 4,
    KirnbergerIII = 5,
    Vallotti = 6,
    Kellner = 7,
    Young = 8,
    Count = 9
};

inline constexpr int kHistoricalTemperamentCount = static_cast<int>(HistoricalTemperament::Count);

struct TemperamentSpec
{
    const char* name;
    // Deviation in cents from 12-TET for pitch classes C, C#, D, D#, E, F, F#,
    // G, G#, A, A#, B, anchored so A (index 9) is 0.0 cents.
    std::array<double, 12> cents;
};

namespace detail {

inline constexpr double kP = kPythagoreanFifthCents;
inline constexpr double kM = kQuarterCommaFifthCents;

} // namespace detail

// Each temperament keeps A (pitch class 9) at 0.0 cents so a pitch reference
// control always sets A4 directly.
// - Equal: 12-TET [spec].
// - Pythagorean: pure 3:2 fifths around the circle from Eb to G# [spec].
// - Just: C-major 5-limit Ptolemy/standard chromatic ratios (1/1, 16/15, 9/8,
//   6/5, 5/4, 4/3, 45/32, 3/2, 8/5, 5/3, 9/5, 15/8) shifted to A = 0 [spec].
// - Quarter-comma meantone: Pietro Aron (1523), fifths narrowed by 1/4
//   syntonic comma giving eight pure 5:4 thirds and a wolf G#-Eb [reported].
// - Werckmeister III: Andreas Werckmeister, Musicalische Temperatur (1691),
//   four 1/4-Pythagorean-comma fifths (C-G-D-A and B-F#) [reported].
// - Kirnberger III: Johann Philipp Kirnberger (1779), four 1/4-syntonic-comma
//   fifths (C-G-D-A-E) yielding pure C-E, pure fifths elsewhere, and a schisma
//   fifth F#-C# [reported].
// - Vallotti: Francesco Antonio Vallotti (c. 1754), six 1/6-Pythagorean-comma
//   fifths (F-C-G-D-A-E-B) and six pure fifths [reported].
// - Kellner: Herbert Anton Kellner (1975), five 1/5-Pythagorean-comma fifths
//   (C-G-D-A-E and B-F#) and seven pure fifths [reported].
// - Young: Thomas Young No. 2 (1799), six 1/6-Pythagorean-comma fifths
//   (C-G-D-A-E-B-F#) and six pure fifths [reported].
inline constexpr std::array<TemperamentSpec, kHistoricalTemperamentCount> kHistoricalTemperaments {{
    {
        "Equal",
        { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 }
    },
    {
        "Pythagorean",
        { -3.0 * detail::kP, 4.0 * detail::kP, -detail::kP, -6.0 * detail::kP,
          detail::kP, -4.0 * detail::kP, 3.0 * detail::kP, -2.0 * detail::kP,
          5.0 * detail::kP, 0.0, -5.0 * detail::kP, 2.0 * detail::kP }
    },
    {
        "Just",
        { 15.641287000552548, 27.37257227033032, 19.551288731327414, 31.282574001105096,
          1.955000865387388, 13.686286135165115, 5.865002596162254, 17.59628786593998,
          29.327573135717708, 0.0, 33.23757486649253, 3.910001730774778 }
    },
    {
        "Quarter-Comma Meantone",
        { -3.0 * detail::kM, 4.0 * detail::kM, -detail::kM, -6.0 * detail::kM,
          detail::kM, -4.0 * detail::kM, 3.0 * detail::kM, -2.0 * detail::kM,
          5.0 * detail::kM, 0.0, -5.0 * detail::kM, 2.0 * detail::kM }
    },
    {
        "Werckmeister III",
        { 6.0 * detail::kP, detail::kP, 2.0 * detail::kP, 3.0 * detail::kP,
          detail::kP, 5.0 * detail::kP, 0.0, 4.0 * detail::kP,
          2.0 * detail::kP, 0.0, 4.0 * detail::kP, 2.0 * detail::kP }
    },
    {
        "Kirnberger III",
        { -3.0 * detail::kM, -3.0 * detail::kM - 5.0 * detail::kP, -detail::kM,
          -3.0 * detail::kM - 3.0 * detail::kP, detail::kM,
          -3.0 * detail::kM - detail::kP, detail::kM + 2.0 * detail::kP,
          -2.0 * detail::kM, -3.0 * detail::kM - 4.0 * detail::kP,
          0.0, -3.0 * detail::kM - 2.0 * detail::kP, detail::kM + detail::kP }
    },
    {
        "Vallotti",
        { 3.0 * detail::kP, 0.0, detail::kP, 2.0 * detail::kP,
          -detail::kP, 4.0 * detail::kP, -detail::kP, 2.0 * detail::kP,
          detail::kP, 0.0, 3.0 * detail::kP, -2.0 * detail::kP }
    },
    {
        "Kellner",
        { 4.2 * detail::kP, -0.8 * detail::kP, 1.4 * detail::kP, 1.2 * detail::kP,
          -1.4 * detail::kP, 3.2 * detail::kP, -1.8 * detail::kP, 2.8 * detail::kP,
          0.2 * detail::kP, 0.0, 2.2 * detail::kP, -0.4 * detail::kP }
    },
    {
        "Young",
        { 3.0 * detail::kP, -2.0 * detail::kP, detail::kP, 0.0,
          -detail::kP, 2.0 * detail::kP, -3.0 * detail::kP, 2.0 * detail::kP,
          -detail::kP, 0.0, detail::kP, -2.0 * detail::kP }
    }
}};

[[nodiscard]] constexpr const TemperamentSpec& GetHistoricalTemperament(HistoricalTemperament temperament) noexcept
{
    const int idx = static_cast<int>(temperament);
    if (idx < 0 || idx >= kHistoricalTemperamentCount)
        return kHistoricalTemperaments[0];
    return kHistoricalTemperaments[static_cast<std::size_t>(idx)];
}

// Deviation in cents from 12-TET for pitch class `pitchClass` (0 = C .. 9 = A .. 11 = B).
[[nodiscard]] constexpr double TemperamentCentsForPitchClass(HistoricalTemperament temperament,
                                                             int pitchClass) noexcept
{
    if (temperament == HistoricalTemperament::Equal)
        return 0.0;
    const int pc = ((pitchClass % 12) + 12) % 12;
    return GetHistoricalTemperament(temperament).cents[static_cast<std::size_t>(pc)];
}

// Deviation in cents from 12-TET for a MIDI note number (60 = C4, 69 = A4).
[[nodiscard]] constexpr double TemperamentCentsForMidiNote(HistoricalTemperament temperament,
                                                           int midiNote) noexcept
{
    return TemperamentCentsForPitchClass(temperament, midiNote);
}

// Deviation in cents from 12-TET for an 88-key piano index (key 0 = A0, key 48 = A4).
[[nodiscard]] constexpr double TemperamentCentsForPianoKey(HistoricalTemperament temperament,
                                                           int keyIndex) noexcept
{
    return TemperamentCentsForPitchClass(temperament, ((keyIndex % 12) + 21) % 12);
}

// Frequency multiplier 2^(cents / 1200) relative to 12-TET for a MIDI note.
[[nodiscard]] inline double TemperamentFrequencyRatio(HistoricalTemperament temperament,
                                                      int midiNote) noexcept
{
    const double cents = TemperamentCentsForMidiNote(temperament, midiNote);
    return cents == 0.0 ? 1.0 : math::Exp2(cents / 1200.0);
}

// ---------------------------------------------------------------------------
// Traditional mallet tuning scales & deterministic per-key scatter
// ---------------------------------------------------------------------------
//
// The scale's degrees sit on the keys a player would reach for (heptatonic
// scales on the white keys, pentatonic ones on C D E G A); the remaining keys
// fall linearly between their neighbours so chromatic runs stay monotonic.
//
// * Bala 7-equal [reported]: Malinke/Mandinka balafons measured equiheptatonic,
//   171.4 cents per step (Rouget & Schwarz 1969: three 18-key instruments,
//   steps 172 cents on average; Jessup 1983, "not as accurate as some have
//   stated"). Their keys sit 5-7 cents (SD) off the equal grid.
// * Timbila [reported]: H. Tracey's Chopi timbila of the Zavala orchestra,
//   252 276 304 336 368 408 456 504 Hz (157-193 cent steps). Makers tune the
//   octave, then copy it: "as a rule their octaves are true and exact"
//   (Tracey 1948).
// * Pentatonic 5-equal [reported]: 240-cent steps, the equipentatonic tuning
//   of the Kiganda amadinda and akadinda (Kubik 1969; Cooke 1992: measured
//   keys stray "from a few cents to more than 60 cents"; the Senufo balafon is
//   equipentatonic too, Zemp & Soro 2010). Keys stray 25 cents (SD).
// * Sambla [reported]: degrees 1, flat 3 (just under 300 c), 3 (just over
//   100 c above it), 5 and 6 (McPherson 2018), on C, D#, E, G, A.
// * Gyil [reported]: Godsey's averaged Birifor kogyil (1980, reproduced by
//   Hogan 2015), fourteen keys from 102.75 Hz, about 238-cent steps and
//   slightly narrow octaves (1169-1205 c), key 1 on C3. An individual gyil
//   strays about 30 cents more (Wiggins 2011: steps 100-320 c, SD 35).
// * Valimba [reported]: the Sena xylophone A. Tracey measured key by key
//   (1991): 170-cent steps, uneven octaves (1111-1273 c) and flat top keys;
//   key 4 (128 Hz) on C3.
// Measured keyboards continue beyond their range in exact octaves.

enum class MalletScale : int
{
    Equal = 0,
    BalaSevenEqual = 1,
    ChopiTimbila = 2,
    PentatonicFiveEqual = 3,
    Sambla = 4,
    Gyil = 5,
    Valimba = 6,
    Count = 7
};

inline constexpr int kMalletScaleCount = static_cast<int>(MalletScale::Count);

namespace detail {

inline constexpr std::array<std::array<double, 12>, kMalletScaleCount> kMalletPitchClassCents {{
    // C     C#     D      D#     E      F      F#     G      G#     A      A#      B
    { 0.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0, 900.0, 1000.0, 1100.0 },
    { 0.0,  85.7, 171.4, 257.1, 342.9, 514.3, 600.0, 685.7, 771.4, 857.1,  942.9, 1028.6 },
    { 0.0,  78.8, 157.5, 241.2, 324.8, 498.0, 576.8, 655.6, 745.0, 834.4,  930.7, 1026.9 },
    { 0.0, 120.0, 240.0, 360.0, 480.0, 600.0, 660.0, 720.0, 840.0, 960.0, 1020.0, 1080.0 },
    { 0.0,  98.3, 196.7, 295.0, 400.0, 500.0, 600.0, 700.0, 800.0, 900.0, 1000.0, 1100.0 },
    // Gyil keys 6-10 (C4..A4) re key 6, and Valimba keys 11-17 (C4..B4) re key 11.
    { 0.0, 106.5, 213.1, 338.5, 464.0, 541.0, 618.0, 695.0, 817.5, 940.0, 1019.7, 1099.4 },
    { 0.0,  86.3, 172.7, 264.4, 356.2, 498.0, 572.6, 647.1, 715.7, 784.3,  899.8, 1015.4 }
}};

// [reported] Godsey 1980, averaged Birifor kogyil: 102.75 116.88 134.26 154.67
// 179.42 204.79 231.61 267.74 305.96 352.47 404.65 463.03 537.03 611.92 Hz, on
// C3 D3 E3 G3 A3 C4 ... G5.
inline constexpr double kGyilMeasuredCents[14] = {
    0.0, 223.1, 463.1, 708.1, 965.0, 1194.0, 1407.1,
    1658.0, 1889.0, 2134.0, 2373.0, 2606.4, 2863.0, 3089.0
};

// [reported] A. Tracey 1991, Sena valimba keys 4-24: 128 146 162 178 194 220
// 240 267 295 328 356 388 420 480 524 584 640 712 776 864 912 Hz, on C3..B5.
// (Key 2, 89 Hz, is an octave below key 7; key 3 is the unpitched rattle key.)
inline constexpr double kValimbaMeasuredCents[21] = {
    0.0, 227.8, 407.8, 570.9, 719.9, 937.6, 1088.3, 1272.8, 1445.5, 1629.1, 1770.9,
    1919.9, 2057.1, 2288.3, 2440.1, 2627.8, 2786.3, 2970.9, 3119.9, 3305.9, 3399.5
};

struct MeasuredMalletKeyboard
{
    int firstNote;
    int lastNote;
    int count;
    const double* cents;
};

inline constexpr MeasuredMalletKeyboard kGyilKeyboard { 48, 79, 14, kGyilMeasuredCents };
inline constexpr MeasuredMalletKeyboard kValimbaKeyboard { 48, 83, 21, kValimbaMeasuredCents };

inline constexpr const MeasuredMalletKeyboard* GetMeasuredMalletKeyboard(int scale) noexcept
{
    if (scale == static_cast<int>(MalletScale::Gyil))
        return &kGyilKeyboard;
    if (scale == static_cast<int>(MalletScale::Valimba))
        return &kValimbaKeyboard;
    return nullptr;
}

inline constexpr bool IsMalletDegreeKeyInt(int scale, int noteNumber) noexcept
{
    const int pc = ((noteNumber % 12) + 12) % 12;
    constexpr bool kAll[12] = { true, true, true, true, true, true, true, true, true, true, true, true };
    constexpr bool kWhite[12] = { true, false, true, false, true, true, false, true, false, true, false, true };
    constexpr bool kFive[12] = { true, false, true, false, true, false, false, true, false, true, false, false };
    constexpr bool kSambla[12] = { true, false, false, true, true, false, false, true, false, true, false, false };
    switch (scale)
    {
        case 1:
        case 2:
        case 6:
            return kWhite[pc];
        case 3:
        case 5:
            return kFive[pc];
        case 4:
            return kSambla[pc];
        default:
            return kAll[pc];
    }
}

inline constexpr double MeasuredMalletOffsetCents(int scale, const MeasuredMalletKeyboard& keys, int note) noexcept
{
    // Whole octaves outside the measured range keep the nearest measured octave's offset.
    if (note > keys.lastNote)
    {
        const int octavesUp = (note - keys.lastNote + 11) / 12;
        note -= octavesUp * 12;
    }
    else if (note < keys.firstNote)
    {
        const int octavesDown = (keys.firstNote - note + 11) / 12;
        note += octavesDown * 12;
    }
    int key = 0;
    for (int n = keys.firstNote; n < note; ++n)
    {
        if (IsMalletDegreeKeyInt(scale, n + 1))
            ++key;
    }
    return keys.cents[math::Min(key, keys.count - 1)] - 100.0 * static_cast<double>(note - keys.firstNote);
}

} // namespace detail

// Absolute cents of each pitch class above C for a traditional mallet scale,
// before any key's own deviation (the measured keyboards list their middle octave).
[[nodiscard]] constexpr const std::array<double, 12>& MalletPitchClassCents(MalletScale scale) noexcept
{
    const int idx = math::Clamp(static_cast<int>(scale), 0, kMalletScaleCount - 1);
    return detail::kMalletPitchClassCents[static_cast<std::size_t>(idx)];
}

[[nodiscard]] constexpr bool IsMalletDegreeKey(MalletScale scale, int midiNote) noexcept
{
    const int idx = math::Clamp(static_cast<int>(scale), 0, kMalletScaleCount - 1);
    return detail::IsMalletDegreeKeyInt(idx, midiNote);
}

// Deterministic per-key deviation, approximately normally distributed with unit
// standard deviation (sum of three uniform draws on [-1, 1), whose variance is
// 3 * (2^2 / 12) = 1.0), identical across strikes, resets, and sample rates.
[[nodiscard]] constexpr double KeyScatter(int scaleIndex, int midiNote) noexcept
{
    std::uint32_t state = static_cast<std::uint32_t>(midiNote & 127) * 0x9E3779B1u
        ^ (static_cast<std::uint32_t>(scaleIndex) + 11u) * 0xC2B2AE35u;
    double sum = 0.0;
    for (int k = 0; k < 3; ++k)
    {
        state += 0x9E3779B9u;
        std::uint32_t z = state;
        z = (z ^ (z >> 16)) * 0x21F0AAADu;
        z = (z ^ (z >> 15)) * 0x735A2D97u;
        z ^= z >> 15;
        sum += static_cast<double>(z >> 8) * (2.0 / 16777216.0) - 1.0;
    }
    return sum;
}

// Standard deviation (cents) of per-key hand-tuning scatter for each tradition;
// Timbila copies its octave accurately and Valimba lists its own keys.
[[nodiscard]] constexpr double MalletKeyScatterCents(MalletScale scale) noexcept
{
    switch (scale)
    {
        case MalletScale::BalaSevenEqual:
            return 6.0;   // [reported] Rouget & Schwarz (1969) balafons (5-7 cents SD)
        case MalletScale::PentatonicFiveEqual:
            return 25.0;  // [reported] Kiganda amadinda keys (Cooke 1992)
        case MalletScale::Gyil:
            return 30.0;  // [reported] individual gyil vs Godsey average (Wiggins 2011)
        case MalletScale::Equal:
        case MalletScale::ChopiTimbila:
        case MalletScale::Sambla:
        case MalletScale::Valimba:
        case MalletScale::Count:
        default:
            return 0.0;
    }
}

namespace detail {

inline constexpr double MalletDegreeOffsetCents(int scale, int noteNumber) noexcept
{
    const double scatter = MalletKeyScatterCents(static_cast<MalletScale>(scale)) * KeyScatter(scale, noteNumber);
    if (const MeasuredMalletKeyboard* keys = GetMeasuredMalletKeyboard(scale))
        return MeasuredMalletOffsetCents(scale, *keys, noteNumber) + scatter;
    const int pc = ((noteNumber % 12) + 12) % 12;
    return kMalletPitchClassCents[static_cast<std::size_t>(scale)][static_cast<std::size_t>(pc)]
        - 100.0 * static_cast<double>(pc) + scatter;
}

} // namespace detail

// Offset in cents of a MIDI note from 12-TET under the given mallet scale:
// a degree key's own tuning, or linearly interpolated between the surrounding
// degree keys so chromatic runs remain monotonic.
[[nodiscard]] constexpr double MalletOffsetCents(MalletScale scale, int midiNote) noexcept
{
    const int idx = math::Clamp(static_cast<int>(scale), 0, kMalletScaleCount - 1);
    // Clamp away from INT_MIN/INT_MAX so +/-11 neighbour search cannot overflow.
    const int note = math::Clamp(midiNote, -1000000, 1000000);
    if (detail::IsMalletDegreeKeyInt(idx, note))
        return detail::MalletDegreeOffsetCents(idx, note);
    int lo = note - 1;
    int hi = note + 1;
    while (!detail::IsMalletDegreeKeyInt(idx, lo))
        --lo;
    while (!detail::IsMalletDegreeKeyInt(idx, hi))
        ++hi;
    const double a = 100.0 * static_cast<double>(lo) + detail::MalletDegreeOffsetCents(idx, lo);
    const double b = 100.0 * static_cast<double>(hi) + detail::MalletDegreeOffsetCents(idx, hi);
    return a + (b - a) * static_cast<double>(note - lo) / static_cast<double>(hi - lo)
        - 100.0 * static_cast<double>(note);
}

// Frequency multiplier 2^(cents / 1200) relative to 12-TET for a mallet scale.
[[nodiscard]] inline double MalletFrequencyRatio(MalletScale scale, int midiNote) noexcept
{
    const double cents = MalletOffsetCents(scale, midiNote);
    return cents == 0.0 ? 1.0 : math::Exp2(cents / 1200.0);
}

} // namespace protocodus::dsp::control
