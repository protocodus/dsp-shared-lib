#pragma once

// A moving-coil loudspeaker as the electrical load an amplifier drives, and
// its cone's velocity, from the driver's Thiele-Small parameters.
//
// Small, "Direct-radiator loudspeaker system analysis", JAES 20(5), 1972:
// seen from the voice coil, the cone's mass, suspension and losses are a
// parallel resonator,
//
//   Cmes = Mms / Bl^2,   Lces = Bl^2 Cms,   Res = Bl^2 / Rms,
//
// in series with the coil's resistance Re and inductance Le, and the
// voltage across the resonator is Bl times the cone's velocity. The air in
// a closed box is a second spring, Cmb = Vb / (rho c^2 Sd^2), which joins
// the suspension as Lceb = Bl^2 Cmb in parallel with Lces. Stamped into a
// LinearCircuit behind an output transformer, the speaker loads the amp as
// a real one does: the bass resonance and the coil's rising treble shape
// what a tube amp with little feedback delivers.
//
// Drivers wired as `series` in each string and `parallel` strings carry one
// voltage and one current each, so the cabinet is one driver's network
// scaled by series/parallel, and each cone moves with the voltage across
// the resonator divided by series times Bl.

#include "ProtocodusDSP/Math/Builtins.h"

namespace protocodus::dsp::speakers {

// Dry air at 20 C and sea-level pressure (reported: ISO 9613-1 conditions).
constexpr double kAirDensity = 1.204;  // kg/m^3
constexpr double kSoundSpeed = 343.2;  // m/s

struct DriverParameters
{
    double fs;  // free-air resonance, Hz
    double re;  // voice-coil DC resistance, ohms
    double le;  // voice-coil inductance, henries
    double bl;  // force factor, T m
    double mms; // moving mass with its air load, kg
    double qms; // mechanical Q
    double sd;  // effective cone area, m^2

    constexpr double Omega() const noexcept { return math::kTwoPi * fs; }
    constexpr double Cms() const noexcept { return 1.0 / (Omega() * Omega() * mms); }
    constexpr double Rms() const noexcept { return Omega() * mms / qms; }
    constexpr double Qes() const noexcept { return Omega() * mms * re / (bl * bl); }
    constexpr double Qts() const noexcept { return Qes() * qms / (Qes() + qms); }
};

// A cabinet's drivers and the air behind each one: zero volume for an
// open back, zero portHz for a closed box, non-zero portHz for a vented
// (Helmholtz bass-reflex) enclosure (Small, JAES 21, 1973).
struct Cabinet
{
    int series = 1, parallel = 1;
    double volumePerDriver = 0.0; // m^3
    double portHz = 0.0;          // box tuning, Hz (0 = unported)
    double portQ = 0.0;           // port loss Q (defaults to 6.0 when > 0 Hz)
};

// The speaker as circuit elements, ready to stamp.
struct LoadElements
{
    double re, le;                // ohms, henries
    double cmes, lces, res;       // the resonator: farads, henries, ohms
    double velocityPerVolt;       // each cone's m/s per volt across the resonator
    double lceb = 1.0e6;          // box compliance inductance (only used when ported)
    double cPort = 1.0e-12;       // port acoustic mass capacitance (0-disabled)
    double rPort = 0.1;           // port damping resistor
    bool ported = false;
};

constexpr LoadElements Load(const DriverParameters& p, const Cabinet& cabinet) noexcept
{
    const double scale = static_cast<double>(cabinet.series) / cabinet.parallel;
    const double bl2 = p.bl * p.bl;
    double lces = bl2 * p.Cms();
    double lceb = 1.0e6;
    double cPort = 1.0e-12;
    double rPort = 0.1;
    bool ported = false;
    if (cabinet.volumePerDriver > 0.0)
    {
        const double cmb = cabinet.volumePerDriver / (kAirDensity * kSoundSpeed * kSoundSpeed * p.sd * p.sd);
        const double boxL = bl2 * cmb;
        if (cabinet.portHz > 0.0)
        {
            const double omegaB = math::kTwoPi * cabinet.portHz;
            const double qPort = cabinet.portQ > 0.0 ? cabinet.portQ : 6.0;
            const double rawCPort = 1.0 / (omegaB * omegaB * boxL);
            const double rawRPort = qPort * omegaB * boxL;
            lceb = boxL * scale;
            cPort = rawCPort / scale;
            rPort = rawRPort * scale;
            ported = true;
        }
        else
        {
            lces = lces * boxL / (lces + boxL);
        }
    }
    return {p.re * scale,
            p.le * scale,
            p.mms / bl2 / scale,
            lces * scale,
            bl2 / p.Rms() * scale,
            1.0 / (cabinet.series * p.bl),
            lceb,
            cPort,
            rPort,
            ported};
}

// The stamped cabinet's parts, to change them later, and the output index
// of the net radiating velocity (cone minus port back-wave).
struct LoudspeakerParts
{
    int re, le, cmes, lces, res;
    int lceb = -1, cPort = -1, rPort = -1;
    int motional;
};

// Stamps the cabinet between `plus` and `minus`, through the two nodes the
// caller gives it (after the coil's resistance, after its inductance). When
// `portNode >= 0`, stamps the Small (1973) vented-box mobility branch so the
// same circuit topology can switch live between open, closed, and ported.
template <class Circuit>
LoudspeakerParts AddLoudspeaker(Circuit& circuit, int plus, int minus, int coilNode, int motionalNode,
                                const LoadElements& load, int portNode = -1) noexcept
{
    LoudspeakerParts parts {};
    parts.re = circuit.AddResistor(plus, coilNode, load.re);
    parts.le = circuit.AddInductor(coilNode, motionalNode, load.le);
    parts.cmes = circuit.AddCapacitor(motionalNode, minus, load.cmes);
    parts.lces = circuit.AddInductor(motionalNode, minus, load.lces);
    parts.res = circuit.AddResistor(motionalNode, minus, load.res);
    if (portNode >= 0)
    {
        parts.lceb = circuit.AddInductor(motionalNode, portNode, load.lceb);
        parts.cPort = circuit.AddCapacitor(portNode, minus, load.cPort);
        parts.rPort = circuit.AddResistor(portNode, minus, load.rPort);
        parts.motional = circuit.AddVoltageOutput(motionalNode, portNode);
    }
    else
    {
        parts.motional = circuit.AddVoltageOutput(motionalNode, minus);
    }
    return parts;
}

// Another cabinet in the same place, at control rate: the circuit needs an
// Update after it.
template <class Circuit>
void SetLoudspeaker(Circuit& circuit, const LoudspeakerParts& parts, const LoadElements& load) noexcept
{
    circuit.SetResistance(parts.re, load.re);
    circuit.SetReactance(parts.le, load.le);
    circuit.SetReactance(parts.cmes, load.cmes);
    circuit.SetReactance(parts.lces, load.lces);
    circuit.SetResistance(parts.res, load.res);
    if (parts.lceb >= 0)
    {
        circuit.SetReactance(parts.lceb, load.lceb);
        circuit.SetReactance(parts.cPort, load.cPort);
        circuit.SetResistance(parts.rPort, load.rPort);
    }
}

// ---- Drivers -----------------------------------------------------------
//
// Celestion publishes full Thiele-Small parameters for one 12-inch guitar
// speaker, the F12-X200 (2020 catalogue, p. 34): Fs 69.8 Hz, Mms 50.19 g,
// Qms 12.007, Qes 0.831, Re 5.91 ohms, Bl 12.52 T m, D 0.26 m, 97 dB. For
// its other guitar speakers it publishes Fs, Re, sensitivity and the
// frequency response. So each driver below takes those as spec and the
// F12-X200's force factor and mechanical Q as sibling values (the same
// maker's 12-inch ceramic guitar chassis); its moving mass then follows
// from its sensitivity. SPL at 2.83 V goes as 20 log(Bl Sd / (Re Mms)), so
// with Bl and Sd shared,
//
//   Mms = 50.19 g (5.91 ohms / Re) 10^((97 dB - SPL) / 20).
//
// Celestion's 12-inch drivers all give D = 0.26 m, Sd = pi 0.13^2 (spec).
// No Celestion guitar speaker publishes Le; the PULSE 12, its 12-inch
// ceramic bass driver with a 2-inch coil, gives 1.0 mH at 1 kHz (sibling).

constexpr double kTwelveInchArea = math::kPi * 0.13 * 0.13;
constexpr double kSiblingBl = 12.52;
constexpr double kSiblingQms = 12.007;
constexpr double kSiblingLe = 1.0e-3;

// The F12-X200 itself, as Celestion gives it (spec).
constexpr DriverParameters kCelestionF12X200 {69.8, 5.91, kSiblingLe, kSiblingBl, 50.19e-3, kSiblingQms,
                                              kTwelveInchArea};

// Vintage 30, 8 ohms: Fs 75 Hz, Re 7.3 ohms, 100 dB (spec); in Mesa/Boogie's
// Rectifier 4x12 and countless others. Mms = 50.19 g (5.91/7.3) 10^(-3/20).
constexpr DriverParameters kCelestionVintage30 {75.0, 7.3, kSiblingLe, kSiblingBl,
                                                50.19e-3 * (5.91 / 7.3) * 0.70794578438413791, kSiblingQms,
                                                kTwelveInchArea};

// G12T-75, 8 ohms: Fs 85 Hz, Re 6.77 ohms, 97 dB (spec); in Marshall's 1960
// 4x12s. Mms = 50.19 g (5.91/6.77).
constexpr DriverParameters kCelestionG12T75 {85.0, 6.77, kSiblingLe, kSiblingBl, 50.19e-3 * (5.91 / 6.77),
                                             kSiblingQms, kTwelveInchArea};

// A-Type, 8 ohms: Fs 75 Hz, Re 6.2 ohms, 98 dB (spec); in Fender's Hot Rod
// Deluxe IV. Mms = 50.19 g (5.91/6.2) 10^(-1/20).
constexpr DriverParameters kCelestionAType {75.0, 6.2, kSiblingLe, kSiblingBl,
                                            50.19e-3 * (5.91 / 6.2) * 0.89125093813374556, kSiblingQms,
                                            kTwelveInchArea};

// ---- Bass Drivers ------------------------------------------------------
//
// Neutral bass drivers scaled from typical ceramic 15-inch and 10-inch bass
// speakers (estimate: typical Fs, Re, voice-coil inductance, force factor,
// moving mass, and mechanical Q for 1x15, sealed 8x10, and modern 4x10
// bass enclosures; effective piston radii 16.5 cm and 10.5 cm).

constexpr double kFifteenInchArea = math::kPi * 0.165 * 0.165;
constexpr double kTenInchArea = math::kPi * 0.105 * 0.105;

// 15-inch warm studio bass driver, 8 ohms (estimate: low Fs 38 Hz for E1/B0 sub authority).
constexpr DriverParameters kBass15Driver {38.0, 6.2, 1.40e-3, 16.5, 0.088, 4.8, kFifteenInchArea};

// 10-inch classic sealed rock bass driver, 8 ohms (estimate).
constexpr DriverParameters kBass10SealedDriver {50.0, 5.8, 0.90e-3, 12.8, 0.036, 4.2, kTenInchArea};

// 10-inch modern studio bass driver, 8 ohms (estimate: low Fs 42 Hz for deep fundamental).
constexpr DriverParameters kBass10StudioDriver {42.0, 6.0, 0.85e-3, 13.5, 0.038, 4.5, kTenInchArea};

} // namespace protocodus::dsp::speakers
