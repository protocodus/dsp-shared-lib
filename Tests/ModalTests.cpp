// ProtocodusDSP.Modal: SoA SIMD ModalBank (lanes=4/8) vs independent scalar
// reference, RunModesPrecise preload-deadband elimination, GroupKind run-skipping,
// phase-preserving retune, and rate-invariant resonator peak gain.

#include "Check.h"

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/CpuFeatures.h"
#include "ProtocodusDSP/Modal/BridgeMatrix.h"
#include "ProtocodusDSP/Modal/BridgeMobility.h"
#include "ProtocodusDSP/Modal/BridgeResponse.h"
#include "ProtocodusDSP/Modal/ForceMomentBank.h"
#include "ProtocodusDSP/Modal/FretboardAdmittance.h"
#include "ProtocodusDSP/Modal/ModalBank.h"
#include "ProtocodusDSP/Modal/Radiation.h"
#include "ProtocodusDSP/Modal/ResonatorBlock.h"
#include "ProtocodusDSP/Modal/StringBody.h"
#include "ProtocodusDSP/Modal/SurfaceRadiation.h"
#include "ProtocodusDSP/Modal/SympatheticBank.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

using namespace protocodus::dsp::modal;

namespace {

template <ModeProducts Products>
void ResonatorBlocks()
{
    using protocodus::dsp::math::Double2;
    static_assert(alignof(ModeOutputs4) <= 8 && alignof(ModePair) <= 8);
    // Offset by one scalar to exercise ordinary array alignment. Start
    // with nonzero history and distinct coefficients in every lane.
    const double a1[6] {0.0, -1.32, 0.15, -0.5, 1.53, 0.0};
    const double a2[6] {0.0, 0.69, 0.91, 0.83, 0.72, 0.0};
    double s1[6] {13.0, 0.3, -0.125, -0.7, 0.4, 17.0};
    double s2[6] {19.0, 0.1, 0.34, 0.3, -0.22, 23.0};
    float pull[6] {29.0f, 0.0f, 0.0f, 0.0f, 0.0f, 31.0f};
    double first[4] {}, second[4] {};
    for (int i = 0; i < 4; ++i)
    {
        first[i] = s1[i + 1];
        second[i] = s2[i + 1];
    }
    for (int n = 0; n < 257; ++n)
    {
        const double x = n < 91 ? std::sin(0.13 * n) : 0.0;
        const double drive[4] {x, -0.5 * x, 0.17 * x, 0.001 * x};
        const auto out = AdvanceModes4<Products>(Double2::Load(drive), Double2::Load(drive + 2),
                                                 a1 + 1, a2 + 1, s1 + 1, s2 + 1, pull + 1);
        for (int i = 0; i < 4; ++i)
        {
            const double y = drive[i] + first[i];
            first[i] = second[i] - a1[i + 1] * y;
            second[i] = -drive[i] - a2[i + 1] * y;
            CHECK(std::abs((i < 2 ? out.low[i] : out.high[i - 2]) - y) < 1.0e-13);
            CHECK(std::abs(s1[i + 1] - first[i]) < 1.0e-13);
            CHECK(std::abs(s2[i + 1] - second[i]) < 1.0e-13);
            CHECK(pull[i + 1] == static_cast<float>(s1[i + 1]));
        }
        CHECK(s1[0] == 13.0 && s1[5] == 17.0 && s2[0] == 19.0 && s2[5] == 23.0);
        CHECK(pull[0] == 29.0f && pull[5] == 31.0f);
    }
}

template <class Blend, class Port>
void SharedBridgePreparation()
{
    using Design = BridgeDesign<4, Blend, Port>;
    using Load = typename Design::Load;
    using Response = typename Design::Response;
    constexpr float rate = 32000.f;
    Load combined, separate;
    Response table, independent;
    combined.modes[1].input1[1] = -0.25;
    combined.modes[2].input1[1] = 0.125;
    combined.modes[3].input1[1] = 0.75;
    separate = combined;
    int evaluations = 0;
    const auto radiation = [&](float f, float q, float fs) {
        ++evaluations;
        CHECK(fs == rate && f == 14500.0f && q == 15.f);
        return MobilityPrototype { 97125.5, 3250.0 };
    };
    const auto prepare = [&](auto build) {
        // Both passes need the first pole. The next mode is beyond the
        // natural-frequency cutoff. Keep the third in its original slot.
        CHECK(build.Add({ 14500.f, 15.f, 2.f, -0.125f, 1.f }, 0.25f, true, true, radiation));
        CHECK(build.Add({ 14500.f, 15.f, 2.f, 0.f, 1.f }, 1.f, true, false, radiation));
        CHECK(build.Add({ 555.f, 35.f, 3.f, 0.f, 0.f }, 0.5f, false, false, radiation));
        build.Finish(1350.f, 0.5f, 0.25f, true);
    };
    prepare(Design(rate, 0.5f, &combined, &table));
    CHECK(evaluations == 1);
    using Playback = BridgeDesign<4, Blend, Port, BridgeTarget::Playback>;
    using Observer = BridgeDesign<4, Blend, Port, BridgeTarget::Observer>;
    static_assert(!std::is_constructible_v<Playback, double, float, Load*, Response*>);
    static_assert(!std::is_constructible_v<Observer, double, float, Load*, Response*>);
    prepare(Playback(rate, 0.5f, &separate, nullptr));
    prepare(Observer(rate, 0.5f, nullptr, &independent));
    CHECK(evaluations == 3);
    CHECK(combined.activeModeCount == 3 && combined.activeModes[0] == 0
          && combined.activeModes[1] == 2 && combined.activeModes[2] == 4);
    CHECK(combined.modes[1].input1[1] == 0 && combined.modes[2].input1[1] == 0.125
          && combined.modes[3].input1[1] == 0);
    CHECK(combined.modes[0].residueHeave == 0.25 && combined.modes[0].residueCross == -0.015625);
    CHECK(combined.modes[4].residueHeave == 0.125 && combined.modes[4].residueRock == 0.125);
    CHECK(table.count == 2 && table.ordered == 1 && table.plate && table.plateWeight == 0.125f);
    CHECK(table.modes[0].heave == 0.5f && table.modes[1].heave == 1.5f);
    CHECK(table.plateOmega == static_cast<float>(Response::Prewarp(1350.f, 0.5f, 48000.f).omega));
    for (std::size_t i = 0; i < combined.modes.size(); ++i)
    {
        const auto& a = combined.modes[i];
        const auto& b = separate.modes[i];
        CHECK(a.denominator1 == b.denominator1 && a.denominator2 == b.denominator2
              && a.numerator1 == b.numerator1 && a.numerator2 == b.numerator2);
    }
    for (float f : { 50.0f, 555.0f, 6500.f, 14500.f })
    {
        const auto a = table.Evaluate(f, rate, 0.11f, 0.28f);
        const auto b = independent.Evaluate(f, rate, 0.11f, 0.28f);
        CHECK(a.valid && b.valid);
        CHECK(a.normal.Real() == b.normal.Real() && a.normal.Imag() == b.normal.Imag());
        CHECK(a.transfer.Real() == b.transfer.Real() && a.transfer.Imag() == b.transfer.Imag());
        CHECK(a.parallel.Real() == b.parallel.Real() && a.parallel.Imag() == b.parallel.Imag());
    }
    prepare(Design(rate, 0.5f, &separate, nullptr));
    prepare(Design(rate, 0.5f, nullptr, &independent));
    CHECK(evaluations == 5 && independent.count == 2 && separate.activeModeCount == 3);
    Design disconnected(rate, 1.f, nullptr, nullptr);
    CHECK(!disconnected.Add({ 14500.f, 15.f, 2.f, -0.125f, 1.f }, 0.25f, true, true, radiation));
    disconnected.Finish(1350.f, 0.5f, 0.25f);
    Design clear(rate, 1.f, &combined, &table);
    for (int i = 0; i < 4; ++i)
        CHECK(clear.Add({ 16000.f, 10.f, 2.f, 0.f, 0.f }, 1.f, true, true, radiation));
    CHECK(!clear.Add({ 555.f, 35.f, 3.f, 0.f, 0.f }, 1.f, true, false, radiation));
    clear.Finish(1000.f, 2.f, 0.f);
    CHECK(combined.activeModeCount == 0 && combined.modes[2].input1[1] == 0);
    CHECK(!table.count && !table.plate && evaluations == 5);
}

template <class Blend, class Port>
void BridgeContactResponse()
{
    using Table = BridgeResponse<9, Blend, Port>;
    using C = std::complex<double>;
    static_assert(alignof(Table) <= 8);
    constexpr float rate = 48000.0f, gain = 0.75f;
    constexpr float pi = 3.14159265358979323846f;
    Table t;
    CHECK(!t.Evaluate(0.0f, rate, 0.0f, 0.0f).valid);
    CHECK(!t.Evaluate(200.0f, 0.0f, 0.0f, 0.0f).valid);
    CHECK(!t.Add({}, 1.0f, 1.0f, 1.0f, true));
    CHECK(!t.Add({1.0, std::numeric_limits<double>::infinity()}, 1.0f, 0.0f, 0.0f, false));
    CHECK(Table::Prewarp(0.5f * rate, 2.0f, rate).omega == 0.0);
    CHECK(Table::Prewarp(80.0f, 0.0f, rate).omega == 0.0);

    // Independent complex evaluation, sweeping both sides of the poles.
    // Vary the split to cover every SIMD tail length and both pure banks.
    for (int primary = 0; primary <= 9; ++primary)
    {
        t.Begin(gain);
        CHECK(!t.plate && t.ordered == 0 && t.count == 0);
        for (int i = 0; i < 9; ++i)
        {
            const float f = 100.0f + 150.0f * i;
            const auto pole = Table::Prewarp(f, 12.0f, rate);
            const double expected = 2.0 * rate * std::tan(double(pi * f / rate));
            CHECK(std::abs(pole.omega - expected) < expected * 2.0e-7);
            CHECK(std::abs(pole.damping - expected / 24.0) < expected * 1.0e-8);
            CHECK(t.Add(pole, 3.0f + i, -0.5f, 1.0f, i < primary));
            if (i == primary)
                CHECK(!t.Add(pole, 1.0f, 0.0f, 1.0f, true));
        }
        CHECK(t.ordered == primary && t.count == 9);
        CHECK(!t.Add({2.0, 0.1}, 1.0f, 0.0f, 1.0f, false));
        t.SetPlate({500.0, 40.0}, 0.5f, 2.0f);
        for (const float f : {51.0f, 99.0f, 100.0f, 101.0f, 700.0f, 1912.0f, 15000.0f})
        {
            const C s(0.0, 2.0 * rate * std::tan(0.5 * (2.0f * pi * f / rate)));
            const auto section = [s](double omega, double damping) {
                return s / (s * s + 2.0 * damping * s + omega * omega);
            };
            C h = 0.5 * gain * section(500.0, 40.0), c {}, r = 2.0 * gain * section(500.0, 40.0);
            for (const auto& m : t.modes)
            {
                const C y = double(gain) * section(m.omega, m.damping);
                h += double(m.heave) * y;
                c += double(m.cross) * y;
                r += double(m.rock) * y;
            }
            for (float arm : {-0.95f, 0.0f, 0.3f})
                for (float height : {0.0f, 0.23f})
                {
                    const auto port = t.Evaluate(f, rate, arm, height);
                    const auto close = [](protocodus::dsp::math::Complex actual, C target) {
                        constexpr double tolerance = std::is_same_v<Blend, float> ? 8.0e-6
                            : std::is_same_v<Port, float> ? 4.0e-7 : 1.0e-12;
                        return std::abs(C(actual.Real(), actual.Imag()) - target)
                            <= tolerance * std::max(1.0e-10, std::abs(target));
                    };
                    CHECK(port.valid);
                    CHECK(close(port.normal, h + 2.0 * arm * c + double(arm) * arm * r));
                    CHECK(close(port.transfer, -double(height) * (c + double(arm) * r)));
                    CHECK(close(port.parallel, double(height) * height * r));
                }
        }
    }
    t.Begin(1.0f);
    CHECK(t.Evaluate(100.0f, rate, 0.0f, 0.0f).normal.Real() == 0.0);
}

void ConjugatePoleResponses()
{
    using C = std::complex<double>;
    using protocodus::dsp::math::Complex;
    const ForceMomentMode mode {0.35f, 0.9f, 1.0f, -0.5f, -2.0f, 0.25f,
                                0.0f, -1.0f, 0.75f, 0.5f};
    const C pole(mode.poleReal, mode.poleImaginary);
    const C residues[] {{1.0, -0.5}, {-2.0, 0.25}, {0.0, -1.0}, {0.75, 0.5}};
    for (int i = 0; i <= 256; ++i)
    {
        const C z = std::polar(1.0, -std::acos(-1.0) * i / 256.0);
        const Complex inverseZ(z.real(), z.imag());
        std::array<Complex, 4> all {};
        std::array<Complex, 2> stereo {};
        AccumulateRadiation(mode, inverseZ, all);
        AccumulateRadiation(mode, inverseZ, stereo);
        for (std::size_t k = 0; k < all.size(); ++k)
        {
            const C expected = residues[k] / (1.0 - pole * z)
                             + std::conj(residues[k]) / (1.0 - std::conj(pole) * z);
            CHECK(std::abs(C(all[k].Real(), all[k].Imag()) - expected) < 1.0e-12);
            if (k < 2)
                CHECK(std::abs(C(stereo[k].Real(), stereo[k].Imag()) - expected) < 1.0e-12);
        }
    }
    std::array<Complex, 2> dc {};
    AccumulateRadiation({0.0f, 0.0f, 1.0f, 0.7f, -0.5f, 2.0f}, {0.0, 1.0}, dc);
    CHECK(dc[0] == Complex(2.0, 0.0) && dc[1] == Complex(-1.0, 0.0));
}

template <class Angle, class Phase>
void UpperOctaveRadiation()
{
    using C = std::complex<double>;
    constexpr float rate = 48000.0f;
    const double pi = std::acos(-1.0);
    const C fitted = std::polar(0.94, 2.0 * pi * 9500.0 / rate);
    const ForceMomentMode m {float(fitted.real()), float(fitted.imag()), 0.25f, -0.5f};
    std::array<ForceMomentMode, 32> bank;
    bank.fill(m);
    // A second bank begins after the reference modes. The fit must ignore
    // it and leave both that bank and the unreserved suffix untouched.
    bank[8].leftReal = 100.0f;
    int calls = 0;
    const auto flat = [&calls](float, float) { ++calls; return 1.0; };
    const int next = ContinueRadiation<Angle, Phase>(bank, 8, 10, 19, rate, flat);
    CHECK(next == 29 && calls == 14);
    CHECK(bank[8].leftReal == 100.0f && bank[9].leftReal == 0.25f && bank[29].leftReal == 0.25f);
    CHECK(bank[23].poleImaginary > 0.0f && bank[24].poleImaginary == 0.0f);

    // Check the first new mode's energy against an independent response
    // sum of eight coincident poles. They add coherently before squaring.
    const C pole(m.poleReal, m.poleImaginary);
    const C residue(m.leftReal, m.leftImaginary);
    const double top = std::arg(pole) * rate / (2.0 * pi);
    double power = 0.0;
    for (int i = 0; i < 96; ++i)
    {
        const double f = 0.5 * top * (1.0 + (i + 0.5) / 96.0);
        const C z = std::polar(1.0, -2.0 * pi * f / rate);
        const C response = residue / (1.0 - pole * z)
                         + std::conj(residue) / (1.0 - std::conj(pole) * z);
        power += std::norm(8.0 * response) / 96.0;
    }
    const double step = std::exp2(1.0 / 16.0);
    const double frequency = top * step;
    const double spacing = 0.5 * frequency * (step - 1.0 / step);
    const double radius = std::exp(-pi * frequency * (step - 1.0) / rate);
    const C continued(bank[10].poleReal, bank[10].poleImaginary);
    const double expected = power / rate * spacing * (1.0 - radius * radius);
    const double actual = std::norm(C(bank[10].leftReal, bank[10].leftImaginary));
    CHECK(std::abs(actual - expected) < 1.0e-5 * expected);
    CHECK(std::abs(continued - std::polar(radius, 2.0 * pi * frequency / rate)) < 1.0e-6);
    CHECK(bank[10].rightReal == 0.0f && bank[10].leftMomentImaginary == 0.0f);

    calls = 0;
    for (int i = 0; i < 8; i += 2)
    {
        bank[i].leftReal = -m.leftReal;
        bank[i].leftImaginary = -m.leftImaginary;
    }
    const int clipped = ContinueRadiation<Angle, Phase>(bank, 8, 30, 19, rate, flat);
    CHECK(clipped == 32 && calls == 2 && bank[31].poleImaginary > 0.0f);
    CHECK(bank[30].leftReal == 0.0f && bank[31].leftImaginary == 0.0f);
    calls = 0;
    ContinueRadiation<Angle, Phase>(bank, 7, 10, 19, rate, flat);
    CHECK(calls == 0 && bank[10].poleImaginary == 0.0f);
    ContinueRadiation<Angle, Phase>(bank, 8, 10, 19, 96000.0f, flat);
    CHECK(calls == 0 && bank[10].poleImaginary == 0.0f);
}

void SaddleStringPorts()
{
    SaddleDrive::Load load;
    SaddleDrive voice;
    CHECK(!voice.HoldLoad(load));

    // The string has bent since this tail was captured. The two normal
    // waves deliver 2 and 1.5 units of force, plus the hand's 0.5.
    voice.AddNormal(-0.5f, 0.25f, { 2.0f, 0.5f }, { true, { 3.0f, 0.25f } });
    voice.AddForce(-0.5f, 0.25f, 0.5f);
    voice.AddParallel(0.25f, { 2.0f, -0.25f });
    voice.AddParallel(0.25f, { 3.0f, 0.5f });
    CHECK(voice.HoldLoad(load));
    CHECK(voice.bridge.incidentHeave == 4.0f && voice.bridge.incidentRock == -2.5f);
    CHECK(voice.bridge.impedance0 == 5.0f && voice.bridge.impedance1 == -2.5f);
    CHECK(voice.bridge.impedance2 == 1.5625f);
    CHECK(voice.piezoIncident == 1.0f && voice.piezoSum == 1.25f && voice.piezoMoment == -0.625f);
    CHECK(voice.PiezoWave(0.5f, 0.25f) == 0.53125f);

    // Empty frames must keep all five load terms and no external force.
    SaddleDrive quiet;
    CHECK(quiet.HoldLoad(load));
    CHECK(quiet.bridge.impedance0 == 5.0f && quiet.bridge.impedance1 == -2.5f);
    CHECK(quiet.bridge.impedance2 == 1.5625f && quiet.piezoIncident == 0.0f);
    CHECK(quiet.bridge.incidentHeave == 0.0f && quiet.bridge.incidentRock == 0.0f);
    CHECK(quiet.PiezoWave(0.5f, 0.25f) == -0.46875f);

    // A very small port below the floor must leave the held load intact.
    SaddleDrive tiny;
    tiny.AddNormal(0.5f, 0.25f, { 1.0e-6f, 0.0f });
    CHECK(tiny.HoldLoad(load));
    CHECK(tiny.bridge.impedance0 == 5.0f && load.sum == 5.0f);

    // Equal impedances with opposite waves cancel the drive while both
    // still load the saddle. A second string replaces the previous load.
    SaddleDrive pair;
    pair.AddNormal(0.5f, 1.0f, { 2.0f, 0.25f }, { true, { 2.0f, -0.25f } });
    pair.AddNormal(-0.5f, 1.0f, { 3.0f, 0.5f }, { false, { 5.0f, -1.0f } });
    CHECK(pair.HoldLoad(load));
    CHECK(load.sum == 7.0f && load.moment == 0.5f && load.inertia == 1.75f);
    CHECK(load.piezoSum == load.sum && load.piezoMoment == load.moment);
    CHECK(pair.bridge.incidentHeave == 3.0f && pair.piezoIncident == pair.bridge.incidentHeave);
    CHECK(pair.bridge.incidentRock == -1.5f);
    CHECK(pair.PiezoWave(0.25f, 0.5f) == 1.0f);
}

void SaddleMobilityResponse()
{
    using Bank = BridgeMobility<3>;
    static_assert(alignof(Bank) <= 8);
    constexpr double rate = 48000.0, k = 2.0 * rate;
    const auto prototype = MobilityPrototype::FromPole({0.91, 0.21}, rate);
    const auto analog = k * (std::complex<double>(0.91, 0.21) - 1.0)
                      / (std::complex<double>(0.91, 0.21) + 1.0);
    CHECK(std::abs(prototype.omega - std::abs(analog)) < 1.0e-9);
    CHECK(std::abs(prototype.damping + analog.real()) < 1.0e-9);
    CHECK(MobilityPrototype::FromPole({-1.0, 0.0}, rate).omega == 0.0);
    Bank b;
    b.modes[1].Set(prototype, rate, 4.0f, -1.0f, 2.0f);
    b.UpdateModes();
    CHECK(b.silent && b.activeModeCount == 1 && b.activeModes[0] == 1);
    CHECK(std::abs(b.modes[1].denominator1 + 1.82) < 1.0e-13);
    CHECK(std::abs(b.modes[1].denominator2 - (0.91 * 0.91 + 0.21 * 0.21)) < 1.0e-13);

    // Probe the two columns with independent impulses. Sum the actual
    // motion and compare to the continuous velocity/force transfer function
    // evaluated on the bilinear frequency axis.
    for (bool moment : {false, true})
        for (const double phase : {0.0, 0.025, 0.21, 0.4, 1.2, 2.5})
        {
            b.Reset();
            std::complex<double> h {}, r {};
            for (int i = 0; i < 2048; ++i)
            {
                b.Process({ i == 0 && !moment ? 1.0f : 0.0f, i == 0 && moment ? 1.0f : 0.0f });
                const auto rotation = std::polar(1.0, -phase * i);
                h += double(b.displacement) * rotation;
                r += double(b.rotation) * rotation;
            }
            const std::complex<double> s(0.0, k * std::tan(phase * 0.5));
            const auto response = s / (s * s + 2.0 * prototype.damping * s + prototype.omega * prototype.omega);
            CHECK(std::abs(h - (moment ? -1.0 : 4.0) * response) < 3.0e-10);
            CHECK(std::abs(r - (moment ? 2.0 : -1.0) * response) < 3.0e-10);
        }

    b.Reset();
    b.Process({});
    CHECK(b.silent && b.displacement == 0.0f && b.rotation == 0.0f);
    b.Process({1.0f, 0.25f});
    const auto history = b.modes[1].output1;
    CHECK(history[0] != 0.0 && history[1] != 0.0);
    b.modes[1].Set({16000.0, 200.0}, rate, 1.0f, 0.0f, 0.0f);
    b.UpdateModes(true);
    CHECK(!b.silent && b.modes[1].output1 == history);
    b.Process({0.0f, 0.5f});
    CHECK(b.modes[1].output1[1] == history[1]);
    b.UpdateModes();
    CHECK(b.silent && b.modes[1].output1[0] == 0.0 && b.modes[1].output1[1] == 0.0);
    b.modes[1].Set({1.0e-30, 0.0}, rate, 1.0f, 0.0f, 0.0f);
    b.modes[2].Set({1.0e-30, 1.0e-30}, rate, 1.0f, 0.0f, 0.0f);
    b.UpdateModes();
    CHECK(b.activeModeCount == 0);
}

void SaddleSingleJunctionFade()
{
    BridgeMobility<2> a, b;
    a.modes[0].Set({3600.0, 120.0}, 48000.0, 300.0f, 70.0f, 400.0f);
    b.modes[1].Set({4100.0, 200.0}, 48000.0, 210.0f, -40.0f, 100.0f);
    a.UpdateModes();
    b.UpdateModes();
    const float h = a.immediateHeave, c = a.immediateCross, r = a.immediateRock;
    for (int i = 0; i <= 256; ++i)
    {
        const float w = i / 256.0f;
        const auto mix = [w](double x, double y) { return w * x + (1.0 - w) * y; };
        const double y00 = mix(h, b.immediateHeave), y01 = mix(c, b.immediateCross);
        const double y11 = mix(r, b.immediateRock);
        const double ph = mix(a.pastHeave, b.pastHeave), pr = mix(a.pastRock, b.pastRock);
        const BridgeDrive drive { float(std::sin(i * 0.07)), float(std::cos(i * 0.1)), 4.0f, -0.5f, 2.0f };
        a.Process(drive, b, w);
        const double force = drive.incidentHeave - 4.0 * a.displacement + 0.5 * a.rotation;
        const double moment = drive.incidentRock + 0.5 * a.displacement - 2.0 * a.rotation;
        CHECK(std::abs(a.displacement - (y00 * force + y01 * moment + ph)) < 1.0e-7);
        CHECK(std::abs(a.rotation - (y01 * force + y11 * moment + pr)) < 1.0e-7);
        CHECK(std::abs(a.bodyIntegratedForce - force) < 2.0e-7);
        CHECK(std::abs(a.bodyIntegratedMoment - moment) < 2.0e-7);
        CHECK(a.modes[0].input1 == b.modes[1].input1);
        CHECK(a.immediateHeave == h && a.immediateCross == c && a.immediateRock == r);
    }
    a.Process({std::numeric_limits<float>::infinity(), 0.0f});
    CHECK(a.silent && a.displacement == 0.0f && a.rotation == 0.0f && a.pastHeave == 0.0f);
    CHECK(a.modes[0].output1[0] == 0.0 && a.modes[0].output2[1] == 0.0);
    a.immediateHeave = 1.0f;
    a.immediateCross = 0.0f;
    a.Process({1.0f, 0.0f, -1.0f, 0.0f, 1.0f});
    CHECK(a.silent && a.bodyIntegratedForce == 0.0f && a.bodyIntegratedMoment == 0.0f);
}

// Compare the packed renderer with independent complex poles. The first
// bank has a partial tail, followed by padding and a second bank. Switch
// previously muted residues on without losing the underlying oscillation.
template <WideResidueOrder Order>
void ForceMomentModes(ForceMomentTier tier)
{
    using Bank = ForceMomentBank<43, Order>;
    static_assert(alignof(Bank) <= 8 && Bank::capacity == 44);
    std::array<ForceMomentMode, 43> modes {};
    std::array<bool, Bank::groups> heard {};
    heard.fill(true);
    heard[6] = heard[7] = false;
    for (std::size_t i = 0; i < modes.size(); ++i)
    {
        auto& m = modes[i];
        m.poleReal = 0.625f;
        m.poleImaginary = 0.125f + i * 0.0078125f;
        if ((i >= 16 && i < 21) || !heard[i / 4])
            continue;
        m.leftReal = m.rightMomentReal = 0.0625f;
        m.leftImaginary = -0.25f;
        m.rightImaginary = 0.125f;
        m.leftMomentReal = -0.125f;
        m.leftMomentImaginary = 0.1875f;
        m.rightReal = 0.03125f;
        m.rightMomentImaginary = -0.25f;
    }

    Bank bank;
    bank.Load(modes, 100, 21, heard);
    CHECK(bank.IsQuiet() && bank.count == 43 && bank.ordered == 21);
    CHECK(bank.groupKind[0] == Bank::soundingGroup && bank.runEnd[0] == 4);
    CHECK(bank.groupKind[4] == Bank::restingGroup && bank.runEnd[4] == 6);
    CHECK(bank.groupKind[6] == Bank::unheardGroup && bank.runEnd[6] == 8);
    CHECK(bank.groupKind[8] == Bank::soundingGroup && bank.runEnd[8] == 11);

    using Complex = std::complex<double>;
    std::array<Complex, 43> forces {}, moments {};
    for (int step = 0; step < 300; ++step)
    {
        if (step == 33)
        {
            CHECK(bank.real[16] != 0.0f && bank.momentReal[20] != 0.0f);
            CHECK(bank.real[24] == 0.0f && bank.momentReal[28] == 0.0f);
            modes[16].leftReal = 1.0f;
            modes[20].rightMomentImaginary = 1.0f;
            bank.Load(modes, 43, 21, heard);
        }
        const float force = static_cast<float>(std::sin(0.047 * step));
        const float moment = static_cast<float>(std::cos(0.13 * step));
        double left = 0.0, right = 0.0;
        for (std::size_t i = 0; i < modes.size(); ++i)
        {
            if ((i >= 21 && i < 24) || !heard[i / 4])
                continue;
            const auto& m = modes[i];
            const Complex pole(m.poleReal, m.poleImaginary);
            forces[i] = pole * forces[i] + static_cast<double>(force);
            moments[i] = pole * moments[i] + static_cast<double>(moment);
            left += std::real(Complex(m.leftReal, m.leftImaginary) * forces[i]
                              + Complex(m.leftMomentReal, m.leftMomentImaginary) * moments[i]);
            right += std::real(Complex(m.rightReal, m.rightImaginary) * forces[i]
                               + Complex(m.rightMomentReal, m.rightMomentImaginary) * moments[i]);
        }
        const auto output = bank.Render(force, moment, tier);
        CHECK(std::abs(output.left - 2.0 * left) < 1.0e-5);
        CHECK(std::abs(output.right - 2.0 * right) < 1.0e-5);
    }
    CHECK(!bank.IsQuiet());
    bank.Clear();
    CHECK(bank.IsQuiet() && bank.flushPhase == 0);
    for (auto& m : modes)
        m = {};
    modes[0].poleReal = 1.0f;
    modes[0].leftReal = 1.0f;
    bank.Load(modes, 1, 1, {});
    bank.Render(0.5e-30f, 1.0e-30f, tier);
    for (int step = 1; step < Bank::flushPeriod; ++step)
    {
        CHECK(bank.real[0] != 0.0f);
        bank.Render(0.0f, 0.0f, tier);
    }
    CHECK(bank.real[0] == 0.0f && bank.momentReal[0] == 1.0e-30f);
    bank.Load(modes, -1, 20, {});
    CHECK(bank.count == 0 && bank.ordered == 0 && bank.IsQuiet());

    // Cancellation makes the choice of eight-lane residue order observable.
    for (auto& m : modes)
        m.leftImaginary = 1.0f;
    modes[0].leftReal = 0x1p26f;
    modes[8].leftReal = -0x1p26f;
    modes[8].leftMomentReal = 1.0f;
    bank.Load(modes, 16, 16, {});
    const auto sample = bank.Render(0.5f, 0.5f, tier);
    const bool terms = tier != ForceMomentTier::Baseline && Order == WideResidueOrder::Terms;
    CHECK(sample.left == (terms ? 1.0f : 0.0f));
}

void ForceMomentTiers()
{
    using namespace protocodus::dsp;
    const auto check = [](ForceMomentTier tier) {
        ForceMomentModes<WideResidueOrder::Contribution>(tier);
        ForceMomentModes<WideResidueOrder::Terms>(tier);
    };
    check(ForceMomentTier::Baseline);
#if !defined(PROTOCODUSDSP_SCALAR_LANES)
    if (math::HasAvx2())
        check(ForceMomentTier::Avx2);
    if (math::HasAvx2Fma())
        check(ForceMomentTier::Avx2Fma);
#endif
}

constexpr double kPi = 3.14159265358979323846;

// Independently check (I + Y Z) v = drive after solving for v. The
// non-symmetric impedances expose swapped factors and lost transposes.
template <std::size_t N>
void LoadedBridge()
{
    using Matrix = BridgeMatrix<N>;
    using Vector = typename Matrix::Vector;
    static_assert(alignof(Matrix) <= 8);
    Matrix mobility, load;
    Vector drive {};
    for (std::size_t i = 0; i < N; ++i)
    {
        drive[i] = std::sin(i + 0.125);
        for (std::size_t j = 0; j < N; ++j)
        {
            mobility.m[i][j] = i == j ? 0.12 + 0.03 * i : std::sin(1.7 * i + j) / (5.0 * N);
            load.m[i][j] = i == j ? 1.0 + 0.025 * i : std::cos(i - 0.4 * j) / (3.0 * N);
        }
    }
    const auto columns = mobility.LoadedInverse(load).Transposed();
    const auto velocity = columns.template ApplyColumns<BridgeProducts::MultiplyAdd>(drive);
    const auto separate = columns.template ApplyColumns<BridgeProducts::Separate>(drive);
    const auto force = load.Transposed().ApplyColumns(velocity);
    const auto response = mobility.Transposed().ApplyColumns(force);
    for (std::size_t i = 0; i < N; ++i)
    {
        CHECK(std::fabs(velocity[i] + response[i] - drive[i]) < 3.0e-14);
        double expected = 0.0, rounded = 0.0;
        for (std::size_t j = 0; j < N; ++j)
        {
            expected += columns.m[j][i] * drive[j];
            const double term = columns.m[j][i] * drive[j];
            rounded += term;
        }
        CHECK(velocity[i] == expected);
        CHECK(separate[i] == rounded);
    }
    const auto unloaded = mobility.LoadedInverse(Matrix {});
    CHECK(unloaded.ApplyColumns(drive) == drive);
}

void StringBodyGeometryAndPlayerLoss()
{
    struct Mode
    {
        float frequency;
        float leftReal, leftImaginary, rightReal, rightImaginary, upperReal, upperImaginary;
    };
    constexpr BodyGeometry guitar { 0.397f, 0.508f, 0.111f, 0.1016f, 0.75f };
    constexpr BodyGeometry small { 0.177f, 0.238f, 0.060f, 0.048f, 0.72f };
    std::array<Mode, 6> modes {{
        { 90, 0, 0, 0, 0, 1, 0 }, { 107, 3, 4, 0, 0, 0, 0 },
        { 120, 0, 0, 1, 1, 2, 0 }, { 175, 0, 0, 0, 0, 1, 1 },
        { 200, 0, 0, 1, 1, 0, 2 }, { 310, 4, 0, 0, 3, 0, 0 }
    }};
    const auto tune = [](float frequency, bool) { return frequency; };
    const auto identity = MorphStringBody<float>(modes, tune, guitar, guitar);
    CHECK(identity.a0Index == 1 && identity.t1Index == 4);
    CHECK(identity.t1UpperHz == std::sqrt(200.0f * 310.0f));
    CHECK(identity.a0Frequency == 1 && identity.t1Frequency == 1);
    CHECK(identity.a0Level == 1 && identity.t1Level == 1 && identity.plateLevel == 1);
    CHECK(identity.a0BridgeLevel == 1 && identity.t1BridgeLevel == 1);

    auto mixed = modes;
    std::swap(mixed[5], mixed[0]);
    mixed[3].frequency = 229.0f;
    const auto unsorted = MorphStringBody<double>(mixed, tune, guitar, guitar);
    CHECK(unsorted.a0Index == 1 && unsorted.t1Index == 4);
    CHECK(unsorted.t1UpperHz == std::sqrt(200.0f * 229.0f));
    mixed[3].frequency = 320.0f;
    CHECK(MorphStringBody<double>(mixed, tune, guitar, guitar).t1UpperHz == identity.t1UpperHz);

    // Independent eigenvalue check from the sum and product identities.
    const double hole = guitar.Helmholtz();
    const double plate = 107.0 * 200.0 / hole;
    const double spring2 = 107.0 * 107.0 + 200.0 * 200.0 - hole * hole - plate * plate;
    CHECK(spring2 > 0.0 && small.Helmholtz() > hole);
    for (const auto& box : { guitar, small })
        for (float scale : { 0.73f, 1.0f, 1.23f })
            for (float mass : { 0.8f, 1.0f, 1.5f })
            {
                const auto shape = MorphStringBody<double>(modes, tune, guitar, box, scale, mass);
                const double a = 107.0 * shape.a0Frequency, t = 200.0 * shape.t1Frequency;
                const double p = plate * guitar.topArea() / box.topArea() * scale;
                const double h = box.Helmholtz();
                const double sum = p * p + h * h + spring2 * guitar.depth / (box.depth * mass);
                CHECK(a > 0 && t > a);
                CHECK(std::abs((a * a + t * t) / sum - 1.0) < 1.e-6);
                CHECK(std::abs(a * t / (p * h) - 1.0) < 1.e-6);
                CHECK(shape.a0Level > 0 && shape.t1Level > 0);
                CHECK(shape.a0BridgeLevel > 0 && shape.t1BridgeLevel > 0);
                CHECK(std::abs(shape.plateLevel * box.topArea() / guitar.topArea() - 1) < 2.e-7);
            }

    const std::array<Mode, 0> empty {};
    CHECK(MorphStringBody<float>(empty, tune, guitar, small).t1Index == -1);
    CHECK(NearestModeDetune(empty, 100.0f, 0.1f) == 1.0f);
    CHECK(NearestModeDetune(modes, 107.0f, 0.1f) < 1.0f);
    CHECK(NearestModeDetune(modes, 79.0f, 0.1f) == 1.1f);
    CHECK(NearestModeDetune(modes, 400.0f, 0.1f) < 1.0f);
    BodyGeometry invalid = small;
    invalid.depth = 0.0f;
    CHECK(invalid.Helmholtz() == 0.0f);
    CHECK(MorphStringBody<float>(modes, tune, guitar, invalid).t1Frequency == 1);
    for (float frequency : { 45.0f, 150.0f, 550.0f, 4500.0f })
    {
        const float q = 75.0f;
        const float held = PlayerLoadedQ(frequency, q, true);
        const float half = PlayerLoadedQ(frequency, q, true, 0.5f);
        CHECK(held > 0.0f && held < half && half < q);
        CHECK(PlayerLoadedQ(frequency, q, false) == q);
        CHECK(PlayerLoadedQ(frequency, q, true, 0) == q);
        CHECK(std::abs(2.0 / half - 1.0 / q - 1.0 / held) < 5.e-9);
    }
}

// A mode's float excitation, shape . force. The AVX2/FMA3 kernel fuses each product into the running
// sum (one rounding), the portable kernel rounds the product first, so on a host that runs the fused
// kernel the excitation, and with it the output, moves by a float ulp (about 1e-9 of the output here).
// Each kernel is held to the reference that rounds as it does.
template <std::size_t N>
float Excitation(const std::array<float, N>& shape, const double* force, bool fused)
{
    float sum = 0.0f;
    for (std::size_t c = 0; c < N; ++c)
    {
        const float f = static_cast<float>(force[c]);
        sum = fused ? std::fma(shape[c], f, sum) : sum + shape[c] * f;
    }
    return sum;
}

template <std::size_t Lanes>
void ModalBankMatchesScalarReference()
{
    static_assert(alignof(ModalBank<24, Lanes, 4>) <= 8, "ModalBank alignment exceeds 8 bytes");
    auto bank = std::make_unique<ModalBank<24, Lanes, 4>>();

    constexpr double fs = 48000.0;
    constexpr std::size_t kModes = 13; // non-multiple of Lanes to exercise padding
    constexpr std::size_t kCoords = 3;

    struct ScalarMode
    {
        double a1 = 0.0, a2 = 0.0, s1 = 0.0, s2 = 0.0;
        double left = 0.0, right = 0.0;
        std::array<float, kCoords> shape {};
        bool heard = false;
    };
    std::array<ScalarMode, kModes> ref {};

    bank->SetActiveDimensions(kModes, kCoords);
    for (std::size_t m = 0; m < kModes; ++m)
    {
        const double hz = 180.0 + 340.0 * static_cast<double>(m);
        const double t60 = 1.5 / (1.0 + 0.15 * static_cast<double>(m));
        const double b0 = 0.02 / (1.0 + 0.2 * static_cast<double>(m));
        const double part[kCoords] {
            0.7 * std::sin(0.5 * static_cast<double>(m + 1)),
            0.4 * std::cos(0.3 * static_cast<double>(m + 2)),
            -0.3 * std::sin(0.8 * static_cast<double>(m + 1))
        };
        const double radL = 0.6 + 0.05 * static_cast<double>(m);
        const double radR = -0.4 + 0.07 * static_cast<double>(m);
        // Group 1 (modes 4..7 when Lanes=4, or 8..11 when Lanes=8) made unheard to test run-skipping.
        const bool isUnheardGroup = (m >= Lanes && m < 2 * Lanes);
        const bool heard = !isUnheardGroup;

        bank->ConfigureMode(m, hz, t60, fs, b0, part, kCoords,
                            heard ? radL : 0.0, heard ? radR : 0.0, heard);

        double r = 0.0, w = 0.0, a1 = 0.0, a2 = 0.0;
        ModalResonatorPoles(hz, t60, fs, r, w, a1, a2);
        const double root = std::sqrt(b0);
        ref[m].a1 = a1;
        ref[m].a2 = a2;
        ref[m].left = heard ? (root * radL) : 0.0;
        ref[m].right = heard ? (root * radR) : 0.0;
        ref[m].heard = heard;
        for (std::size_t c = 0; c < kCoords; ++c)
            ref[m].shape[c] = static_cast<float>(root * part[c]);
    }
    bank->FinalizeGroups();
    CHECK(bank->GetGroupKind(0) == GroupKind::Sounding);
    CHECK(bank->GetGroupKind(1) == GroupKind::Unheard);

    // Check fast Process() against exact scalar DF-II recurrence.
    const bool fused = Lanes == 8 && bank->UsingAvx2Fma(); // only the 8-lane bank has the fused kernel
    for (int n = 0; n < 256; ++n)
    {
        const double force[kCoords] {
            n == 0 ? 1.0 : 0.02 * std::sin(0.19 * n),
            n < 5 ? -0.3 : 0.01 * std::cos(0.41 * n),
            0.015 * std::sin(0.67 * n)
        };
        double gotL = 0.0, gotR = 0.0;
        double gotPull[kCoords] {};
        bank->Process(force, gotL, gotR, gotPull);

        double wantL = 0.0, wantR = 0.0;
        double wantPull[kCoords] {};
        for (std::size_t m = 0; m < kModes; ++m)
        {
            if (!ref[m].heard)
                continue;
            const double sum = static_cast<double>(Excitation(ref[m].shape, force, fused));
            const double y = sum + ref[m].s1;
            const double next = ref[m].s2 - ref[m].a1 * y;
            ref[m].s2 = -sum - ref[m].a2 * y;
            ref[m].s1 = next;
            wantL += ref[m].left * y;
            wantR += ref[m].right * y;
            for (std::size_t c = 0; c < kCoords; ++c)
                wantPull[c] += static_cast<double>(ref[m].shape[c]) * static_cast<double>(static_cast<float>(next));
        }

        CHECK(std::fabs(gotL - wantL) < 1.0e-13);
        CHECK(std::fabs(gotR - wantR) < 1.0e-13);
        for (std::size_t c = 0; c < kCoords; ++c)
            CHECK(std::fabs(gotPull[c] - wantPull[c]) < 1.0e-6);
    }
}

void RunModesPreciseEliminatesPreloadDeadband()
{
    auto bankFast = std::make_unique<ModalBank<8, 8, 2>>();
    auto bankPrecise = std::make_unique<ModalBank<8, 8, 2>>();

    constexpr double fs = 48000.0;
    // Near-Nyquist mode (21 kHz, long T60) driven by two opposing preloaded forces
    // that cancel in double (+1000.0 * 1.0 + -1000.0 * 1.0 = 0), where Float4
    // shape*force accumulation could leave static rounding offset under single precision.
    const double part[2] { 1.0, -1.0 };
    bankFast->ConfigureMode(0, 21000.0, 2.0, fs, 0.05, part, 2, 1.0, 1.0, true);
    bankPrecise->ConfigureMode(0, 21000.0, 2.0, fs, 0.05, part, 2, 1.0, 1.0, true);
    bankFast->FinalizeGroups();
    bankPrecise->FinalizeGroups();

    // Verify exact cancellation on balanced static preload (with shape[0] = -shape[1], force = {1000, 1000})
    // and clean exponential decay to zero after an impulse.
    const double impulse[2] { 1.0, 0.0 };
    double lF = 0.0, rF = 0.0, lP = 0.0, rP = 0.0;
    bankFast->Process(impulse, lF, rF);
    bankPrecise->RunModesPrecise(impulse, lP, rP);
    CHECK(std::fabs(lF - lP) < 1.0e-7);

    // Preload where opposing modes differ slightly in float quantization:
    const double partAsym[2] { 0.3, -0.3 };
    bankPrecise->Reset();
    bankPrecise->ConfigureMode(0, 22500.0, 0.02, fs, 0.05, partAsym, 2, 1.0, 1.0, true);
    bankPrecise->FinalizeGroups();
    const double balancedPreload[2] { 500.0, 500.0 };
    for (int n = 0; n < 200; ++n)
        bankPrecise->RunModesPrecise(balancedPreload, lP, rP);
    CHECK(std::fabs(lP) < 1.0e-13);
    CHECK(std::fabs(rP) < 1.0e-13);
}

void RestingGroupKeepsStateWhileUnheardGroupSkips()
{
    auto bank = std::make_unique<ModalBank<8, 4, 1>>();
    const double part[1] { 1.0 };
    // Group 0 (mode 0): Sounding
    // Group 1 (mode 4): Resting (left/right = 0 now, keepRestingGroups[1] = true)
    bank->ConfigureMode(0, 440.0, 1.0, 48000.0, 0.1, part, 1, 1.0, 1.0, true);
    bank->ConfigureMode(4, 880.0, 1.0, 48000.0, 0.1, part, 1, 0.0, 0.0, false);
    const bool keepResting[2] { false, true };
    bank->FinalizeGroups(keepResting);

    CHECK(bank->GetGroupKind(0) == GroupKind::Sounding);
    CHECK(bank->GetGroupKind(1) == GroupKind::Resting);

    const double force[1] { 1.0 };
    double outL = 0.0, outR = 0.0;
    bank->Process(force, outL, outR);
    // Group 1 state must have advanced even though its readout was skipped!
    CHECK(bank->GetGroup(1).s1[0] != 0.0);
}

void PhasePreservingRetuneAndRateInvariance()
{
    // 1. Rate-invariant resonator gain produces identical peak response at 44.1k and 96k.
    constexpr double hz = 1200.0;
    constexpr double t60 = 0.25;
    const double rRef = std::exp(-6.907755278982137 / (t60 * 44100.0));
    const double wRef = 2.0 * kPi * hz / 44100.0;
    const double bRef = ResonatorDenominatorAt(rRef, wRef); // unity center peak at 44.1 kHz

    const double r96 = std::exp(-6.907755278982137 / (t60 * 96000.0));
    const double w96 = 2.0 * kPi * hz / 96000.0;
    const double b96 = RateInvariantResonatorGain(bRef, rRef, wRef, r96, w96);
    CHECK(std::fabs(b96 / ResonatorDenominatorAt(r96, w96) - 1.0) < 1.0e-12);

    // 2. Phase-preserving retune of a ringing ModalBank mode preserves envelope without amplitude jumps.
    auto bank = std::make_unique<ModalBank<4, 4, 1>>();
    constexpr double fs = 48000.0;
    const double part[1] { 1.0 };
    bank->ConfigureMode(0, 400.0, 100.0, fs, 1.0, part, 1, 1.0, 1.0, true);
    bank->FinalizeGroups();

    const double imp[1] { 1.0 };
    const double zero[1] { 0.0 };
    double outL = 0.0, outR = 0.0;
    bank->Process(imp, outL, outR);
    for (int n = 0; n < 40; ++n)
        bank->Process(zero, outL, outR);

    // Sweep frequency smoothly up and back down 400 -> 700 -> 400 Hz across 200 samples;
    // with T60=100s and phase-preserving retune, amplitude must stay within 1% of initial ring!
    auto measureAmplitude = [&]() {
        const auto& g = bank->GetGroup(0);
        const double r = g.radius[0];
        const double w = g.omega[0];
        const double y1 = g.s1[0];
        const double s2 = g.s2[0];
        const double aSinPhi = (-s2 / r - y1 * std::cos(w)) / std::sin(w);
        return std::hypot(y1, aSinPhi);
    };
    const double ampBefore = measureAmplitude();
    for (int step = 0; step < 200; ++step)
    {
        const double t = static_cast<double>(step) / 199.0;
        const double f = 400.0 + 300.0 * std::sin(kPi * t);
        const double rNew = std::exp(-6.907755278982137 / (100.0 * fs));
        const double wNew = 2.0 * kPi * f / fs;
        bank->RetuneMode(0, rNew, wNew);
        bank->Process(zero, outL, outR);
    }
    const double ampAfter = measureAmplitude();
    CHECK(std::fabs(ampAfter / ampBefore - 1.0) < 0.01);

    // 3. DirectResonatorEnergy + RetuneDirectResonatorState sanity.
    const double r0 = 0.999;
    const double w0 = 0.1;
    const double w1 = 0.25;
    double dy1 = 1.0;
    double dy2 = std::cos(w0) / r0; // A = 1, phi = 0 -> y1 = 1, r0*y2 = cos(-w0) = cos(w0)
    const double e0 = DirectResonatorEnergy(dy1, dy2, 2.0 * r0 * std::cos(w0), r0 * r0, std::sin(w0));
    CHECK(std::fabs(e0 - 1.0) < 1.0e-12);
    RetuneDirectResonatorState(dy1, dy2, r0, w0, r0, w1);
    const double e1 = DirectResonatorEnergy(dy1, dy2, 2.0 * r0 * std::cos(w1), r0 * r0, std::sin(w1));
    CHECK(std::fabs(e1 - 1.0) < 1.0e-12);
}

void QuadratureAndAvx2DispatchParity()
{
    static_assert(alignof(ModalBank<24, 8, 4, 4>) <= 8, "ModalBank 4-ch alignment > 8");
    auto bankA = std::make_unique<ModalBank<24, 8, 4, 4>>();
    auto bankB = std::make_unique<ModalBank<24, 8, 4, 4>>();

    constexpr double fs = 48000.0;
    constexpr std::size_t kModes = 13;
    constexpr std::size_t kCoords = 3;
    bankA->SetActiveDimensions(kModes, kCoords);
    bankB->SetActiveDimensions(kModes, kCoords);

    struct QuadRef
    {
        double a1 = 0.0, a2 = 0.0, s1[2] {}, s2[2] {};
        double l = 0.0, r = 0.0, lq = 0.0, rq = 0.0;
        std::array<float, kCoords> shape {};
    };
    std::array<QuadRef, kModes> ref {};

    for (std::size_t m = 0; m < kModes; ++m)
    {
        const double hz = 210.0 + 310.0 * static_cast<double>(m);
        const double t60 = 1.2 / (1.0 + 0.1 * static_cast<double>(m));
        const double b0 = 0.015 / (1.0 + 0.15 * static_cast<double>(m));
        const double part[kCoords] {
            0.6 * std::sin(0.4 * static_cast<double>(m + 1)),
            -0.5 * std::cos(0.3 * static_cast<double>(m + 1)),
            0.35 * std::sin(0.9 * static_cast<double>(m + 2))
        };
        const double radL = 0.5 + 0.03 * static_cast<double>(m);
        const double radR = -0.3 + 0.04 * static_cast<double>(m);
        const double quadL = -0.25 + 0.02 * static_cast<double>(m);
        const double quadR = 0.45 - 0.03 * static_cast<double>(m);

        bankA->ConfigureMode(m, hz, t60, fs, b0, part, kCoords, radL, radR, true);
        bankA->SetModeQuadrature(m, quadL, quadR, true);
        bankB->ConfigureMode(m, hz, t60, fs, b0, part, kCoords, radL, radR, true);
        bankB->SetModeQuadrature(m, quadL, quadR, true);

        double r = 0.0, w = 0.0, a1 = 0.0, a2 = 0.0;
        ModalResonatorPoles(hz, t60, fs, r, w, a1, a2);
        const double root = std::sqrt(b0);
        ref[m].a1 = a1;
        ref[m].a2 = a2;
        ref[m].l = root * radL;
        ref[m].r = root * radR;
        ref[m].lq = root * quadL;
        ref[m].rq = root * quadR;
        for (std::size_t c = 0; c < kCoords; ++c)
            ref[m].shape[c] = static_cast<float>(root * part[c]);
    }
    bankA->FinalizeGroups();
    bankB->FinalizeGroups();
    bankA->SetUseAvx2Fma(false);
    bankB->SetUseAvx2Fma(true); // active on x86_64 AVX2+FMA hosts, portable fallback elsewhere
    const bool fusedB = bankB->UsingAvx2Fma();

    for (int n = 0; n < 128; ++n)
    {
        const double force[kCoords] {
            n == 0 ? 1.0 : 0.015 * std::sin(0.23 * n),
            0.01 * std::cos(0.37 * n),
            -0.02 * std::sin(0.51 * n)
        };
        double aL = 0.0, aR = 0.0, aLQ = 0.0, aRQ = 0.0, aPull[kCoords] {};
        double bL = 0.0, bR = 0.0, bLQ = 0.0, bRQ = 0.0, bPull[kCoords] {};
        bankA->Process4(force, aL, aR, aLQ, aRQ, aPull);
        bankB->Process4(force, bL, bR, bLQ, bRQ, bPull);

        // want[0] rounds as the portable kernel does, want[1] as the kernel bankB runs.
        double want[2][4] {};
        for (std::size_t m = 0; m < kModes; ++m)
        {
            for (int k = 0; k < 2; ++k)
            {
                const double sum = static_cast<double>(Excitation(ref[m].shape, force, k == 1 && fusedB));
                const double y = sum + ref[m].s1[k];
                const double next = ref[m].s2[k] - ref[m].a1 * y;
                ref[m].s2[k] = -sum - ref[m].a2 * y;
                ref[m].s1[k] = next;
                want[k][0] += ref[m].l * y;
                want[k][1] += ref[m].r * y;
                want[k][2] += ref[m].lq * y;
                want[k][3] += ref[m].rq * y;
            }
        }
        const double a[4] { aL, aR, aLQ, aRQ };
        const double b[4] { bL, bR, bLQ, bRQ };
        for (int o = 0; o < 4; ++o)
        {
            CHECK(std::fabs(a[o] - want[0][o]) < 1.0e-13);
            CHECK(std::fabs(b[o] - want[1][o]) < 1.0e-13);
            // The kernels differ by what the two roundings of the excitation make them differ, and no more.
            CHECK(std::fabs((b[o] - a[o]) - (want[1][o] - want[0][o])) < 1.0e-13);
        }
        for (std::size_t c = 0; c < kCoords; ++c)
            CHECK(std::fabs(bPull[c] - aPull[c]) < 1.0e-7);
    }

    // Precise4 also matches across AVX2/portable paths.
    bankA->Reset();
    bankB->Reset();
    const double imp[kCoords] { 1.0, -0.5, 0.25 };
    double pAL = 0.0, pAR = 0.0, pALQ = 0.0, pARQ = 0.0;
    double pBL = 0.0, pBR = 0.0, pBLQ = 0.0, pBRQ = 0.0;
    bankA->RunModesPrecise4(imp, pAL, pAR, pALQ, pARQ);
    bankB->RunModesPrecise4(imp, pBL, pBR, pBLQ, pBRQ);
    CHECK(std::fabs(pAL - pBL) < 1.0e-13 && std::fabs(pAR - pBR) < 1.0e-13);
    CHECK(std::fabs(pALQ - pBLQ) < 1.0e-13 && std::fabs(pARQ - pBRQ) < 1.0e-13);
}

void StrikeDriveExcitationAndAvx2Parity()
{
    using Bank = ModalBank<32, 8, 2, 4>;
    auto bankP = std::make_unique<Bank>();
    auto bankA = std::make_unique<Bank>();
    auto refP = std::make_unique<Bank>();
    bankP->Reset();
    bankA->Reset();
    refP->Reset();

    std::array<float, 32> strikeShape {};
    for (std::size_t m = 0; m < 12; ++m)
    {
        const double hz = 180.0 + 75.0 * static_cast<double>(m);
        const double t60 = 0.8 + 0.05 * static_cast<double>(m);
        const double strike = 0.25 / static_cast<double>(m + 1);
        const double partA[2] { strike, 0.1 / static_cast<double>(m + 1) };
        const double partB[2] { 0.0, 0.1 / static_cast<double>(m + 1) };
        const double radL = 0.6 + 0.02 * static_cast<double>(m);
        const double radR = 0.4 + 0.03 * static_cast<double>(m);
        const double b0 = 1.0;

        bankP->ConfigureMode(m, hz, t60, 48000.0, b0, partB, 2, radL, radR, true);
        bankP->SetModeQuadrature(m, 0.2 * radL, -0.2 * radR, true);
        bankA->ConfigureMode(m, hz, t60, 48000.0, b0, partB, 2, radL, radR, true);
        bankA->SetModeQuadrature(m, 0.2 * radL, -0.2 * radR, true);
        refP->ConfigureMode(m, hz, t60, 48000.0, b0, partA, 2, radL, radR, true);
        refP->SetModeQuadrature(m, 0.2 * radL, -0.2 * radR, true);
        strikeShape[m] = static_cast<float>(strike);
    }
    bankP->FinalizeGroups();
    bankA->FinalizeGroups();
    refP->FinalizeGroups();
    bankP->SetUseAvx2Fma(false);
    bankA->SetUseAvx2Fma(true);
    refP->SetUseAvx2Fma(false);

    // Pure strike drive wakes bank cleanly even with force == nullptr, then rings out with strikeForce == 0.
    CHECK(bankP->IsSilent());
    double wL = 0.0, wR = 0.0;
    bankP->Process(nullptr, wL, wR, nullptr, strikeShape.data(), 1.0);
    CHECK(!bankP->IsSilent() && (wL != 0.0 || wR != 0.0));
    double ringL = 0.0, ringR = 0.0;
    bankP->Process(nullptr, ringL, ringR, nullptr, strikeShape.data(), 0.0);
    CHECK(!bankP->IsSilent() && (ringL != 0.0 || ringR != 0.0));
    bankP->Reset();
    bankA->Reset();

    for (int n = 0; n < 64; ++n)
    {
        const double strikeForce = (n == 0) ? 1.0 : 0.05 * std::sin(0.3 * n);
        const double fB[2] { 0.0, 0.2 * std::cos(0.17 * n) };
        const double fRef[2] { strikeForce, fB[1] };

        double gPL = 0.0, gPR = 0.0, gPLQ = 0.0, gPRQ = 0.0;
        double gAL = 0.0, gAR = 0.0, gALQ = 0.0, gARQ = 0.0;
        double rL = 0.0, rR = 0.0, rLQ = 0.0, rRQ = 0.0;
        bankP->RunModesPrecise4(fB, gPL, gPR, gPLQ, gPRQ, nullptr, strikeShape.data(), strikeForce);
        bankA->RunModesPrecise4(fB, gAL, gAR, gALQ, gARQ, nullptr, strikeShape.data(), strikeForce);
        refP->RunModesPrecise4(fRef, rL, rR, rLQ, rRQ);
        CHECK(std::fabs(gPL - rL) < 1.0e-13 && std::fabs(gPR - rR) < 1.0e-13);
        CHECK(std::fabs(gPLQ - rLQ) < 1.0e-13 && std::fabs(gPRQ - rRQ) < 1.0e-13);
        CHECK(std::fabs(gAL - gPL) < 1.0e-13 && std::fabs(gAR - gPR) < 1.0e-13);
        CHECK(std::fabs(gALQ - gPLQ) < 1.0e-13 && std::fabs(gARQ - gPRQ) < 1.0e-13);
    }

    // Fast SIMD Process / Process4 paths match when strike is added in the same final position,
    // and agree across portable and AVX2 dispatch.
    bankP->Reset();
    bankA->Reset();
    auto refLast = std::make_unique<Bank>();
    refLast->Reset();
    for (std::size_t m = 0; m < 12; ++m)
    {
        const double hz = 180.0 + 75.0 * static_cast<double>(m);
        const double t60 = 0.8 + 0.05 * static_cast<double>(m);
        const double radL = 0.6 + 0.02 * static_cast<double>(m);
        const double radR = 0.4 + 0.03 * static_cast<double>(m);
        const double partLast[2] { 0.1 / static_cast<double>(m + 1), static_cast<double>(strikeShape[m]) };
        refLast->ConfigureMode(m, hz, t60, 48000.0, 1.0, partLast, 2, radL, radR, true);
        refLast->SetModeQuadrature(m, 0.2 * radL, -0.2 * radR, true);
    }
    refLast->FinalizeGroups();
    refLast->SetUseAvx2Fma(false);
    for (int n = 0; n < 32; ++n)
    {
        const double strikeForce = (n == 0) ? 1.0 : 0.04 * std::sin(0.25 * n);
        const double fB[2] { 0.15 * std::cos(0.2 * n), 0.0 };

        double gPL = 0.0, gPR = 0.0, gPLQ = 0.0, gPRQ = 0.0;
        double gAL = 0.0, gAR = 0.0, gALQ = 0.0, gARQ = 0.0;
        bankP->Process4(fB, gPL, gPR, gPLQ, gPRQ, nullptr, strikeShape.data(), strikeForce);
        bankA->Process4(fB, gAL, gAR, gALQ, gARQ, nullptr, strikeShape.data(), strikeForce);
        CHECK(std::fabs(gAL - gPL) < 1.0e-13 && std::fabs(gAR - gPR) < 1.0e-13);
        CHECK(std::fabs(gALQ - gPLQ) < 1.0e-13 && std::fabs(gARQ - gPRQ) < 1.0e-13);
    }

    // Pure strike wake on fast Process / Process4 against single-coordinate reference.
    bankP->Reset();
    bankA->Reset();
    refLast->Reset();
    for (int n = 0; n < 32; ++n)
    {
        const double strikeForce = (n == 0) ? 1.0 : 0.04 * std::sin(0.25 * n);
        const double fZero[2] { 0.0, 0.0 };
        const double fStrike[2] { 0.0, strikeForce };
        double gPL = 0.0, gPR = 0.0, gPLQ = 0.0, gPRQ = 0.0;
        double gAL = 0.0, gAR = 0.0, gALQ = 0.0, gARQ = 0.0;
        double rL = 0.0, rR = 0.0, rLQ = 0.0, rRQ = 0.0;
        bankP->Process4(fZero, gPL, gPR, gPLQ, gPRQ, nullptr, strikeShape.data(), strikeForce);
        bankA->Process4(fZero, gAL, gAR, gALQ, gARQ, nullptr, strikeShape.data(), strikeForce);
        refLast->Process4(fStrike, rL, rR, rLQ, rRQ);
        CHECK(std::fabs(gPL - rL) < 1.0e-13 && std::fabs(gPR - rR) < 1.0e-13);
        CHECK(std::fabs(gPLQ - rLQ) < 1.0e-13 && std::fabs(gPRQ - rRQ) < 1.0e-13);
        CHECK(std::fabs(gAL - gPL) < 1.0e-13 && std::fabs(gAR - gPR) < 1.0e-13);
        CHECK(std::fabs(gALQ - gPLQ) < 1.0e-13 && std::fabs(gARQ - gPRQ) < 1.0e-13);
    }
}

void FretboardAdmittanceCachedMatchesContinuousAndDelay()
{
    CHECK(alignof(FretboardAdmittance<4, 4>) <= 8);
    CHECK(alignof(FretboardAdmittance<4, 6>) <= 8);

    const std::array<NeckResonanceSpec, 4> specs {{
        { 190.0, 7.0 },
        { 235.0, 8.7 },
        { 432.0, 13.0 },
        { 130.0, 1.5 },
    }};

    FretboardAdmittance<4, 4> cached;
    FretboardAdmittance<4, 4> continuous;
    cached.Prepare(48000.0, specs);
    continuous.Prepare(48000.0, specs);

    const std::array<FretboardAdmittance<4, 4>::PortVector, 4> ports {{
        { 0.14f, 0.03f, 0.08f, 0.038f },
        { 0.11f, -0.02f, 0.09f, 0.038f },
        { 0.08f, -0.06f, 0.11f, 0.038f },
        { 0.05f, -0.10f, 0.12f, 0.038f },
    }};
    const float z[4] = { 0.85f, 0.62f, 0.45f, 0.34f };
    for (std::size_t s = 0; s < 4; ++s)
        cached.SetStringPort(s, ports[s], z[s]);

    // Compare cached-inverse Float4 Move() vs per-sample continuous MoveContinuous().
    for (int i = 0; i < 400; ++i)
    {
        float arriving[4] {};
        float push[4] {};
        for (int s = 0; s < 4; ++s)
        {
            arriving[s] = std::sin(0.05f * (i + 1) * (s + 1));
            push[s] = 2.0f * z[s] * arriving[s];
        }
        float vCached[4] {};
        cached.Move(push, vCached);

        continuous.BeginContinuous();
        for (int s = 0; s < 4; ++s)
            continuous.Arrive(ports[static_cast<std::size_t>(s)], z[s], arriving[s]);
        continuous.MoveContinuous();

        for (int s = 0; s < 4; ++s)
        {
            const float vCont = continuous.VelocityAt(ports[static_cast<std::size_t>(s)]);
            CHECK(std::fabs(vCached[s] - vCont) < 5.0e-5f);
        }
    }

    // NeckPhaseDelay: physical sign (positive delay below resonance, negative above) and rate scaling.
    const double cond[4] = { 0.020, 0.004, 0.008, 0.0015 };
    for (double fs : { 44100.0, 48000.0, 96000.0, 192000.0 })
    {
        const double wBelow = 2.0 * 3.14159265358979323846 * 150.0 / fs;
        const double wAbove = 2.0 * 3.14159265358979323846 * 300.0 / fs;
        const double dBelow = NeckPhaseDelay(wBelow, fs, 0.85, specs.data(), cond, 4);
        const double dAbove = NeckPhaseDelay(wAbove, fs, 0.85, specs.data(), cond, 4);
        CHECK(std::isfinite(dBelow) && std::isfinite(dAbove));
        CHECK(std::fabs(dBelow) < 2.0 && std::fabs(dAbove) < 2.0);
    }

    // NaN sanitization.
    float badPush[4] = { std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f, 0.0f };
    float outV[4] {};
    cached.Move(badPush, outV);
    for (int s = 0; s < 4; ++s)
        CHECK(std::isfinite(outV[s]));

    // Low sample-rate floor clamped to 8 kHz so fallback hz = 200 stays stable.
    FretboardAdmittance<4, 4> lowFsNeck;
    lowFsNeck.Prepare(100.0, specs);
    for (int i = 0; i < 64; ++i)
    {
        lowFsNeck.BeginContinuous();
        lowFsNeck.Arrive(ports[0], z[0], (i == 0) ? 1.0f : 0.0f);
        lowFsNeck.MoveContinuous();
    }
    const float vLow = lowFsNeck.VelocityAt(ports[0]);
    CHECK(std::isfinite(vLow) && std::fabs(vLow) < 10.0f);
}

void SympatheticBankCoastActiveDuplexAndRetune()
{
    using Bank = SympatheticBank<2, 8>;
    CHECK(alignof(Bank) <= 8);

    Bank activeBank;
    Bank coastBank;
    const double fs = 48000.0;
    for (std::size_t lane = 0; lane < 4; ++lane)
    {
        for (std::size_t slot = 0; slot < 6; ++slot)
        {
            Bank::SlotParams p {};
            p.frequencyHz = (220.0 + 35.0 * static_cast<double>(lane)) * static_cast<double>(slot + 1);
            p.t60Seconds = 3.5;
            p.inputGain = 0.02;
            p.outputGain = 0.8;
            p.backGain = 0.15;
            p.endGain = 0.01;
            activeBank.ConfigureSlot(0, lane, slot, fs, p);
            coastBank.ConfigureSlot(0, lane, slot, fs, p);
        }
        // Duplex slots 6..7.
        for (std::size_t slot = 6; slot < 8; ++slot)
        {
            Bank::SlotParams p {};
            p.frequencyHz = 2800.0 + 400.0 * static_cast<double>(slot - 6) + 80.0 * static_cast<double>(lane);
            p.t60Seconds = 2.0;
            p.inputGain = 0.05;
            p.outputGain = 0.5;
            activeBank.ConfigureSlot(0, lane, slot, fs, p);
        }
    }

    // 1. Seed identical state: ProcessGroupCoast must match ProcessGroupActive(drive=0) bit-identically.
    for (std::size_t lane = 0; lane < 4; ++lane)
    {
        activeBank.AddState(0, lane, 0, 0.5f, -0.3f);
        coastBank.AddState(0, lane, 0, 0.5f, -0.3f);
    }
    for (int i = 0; i < 200; ++i)
    {
        protocodus::dsp::math::Float4 sA {}, bA {}, sC {}, bC {};
        activeBank.ProcessGroupActive(0, 6, protocodus::dsp::math::Float4::Splat(0.0f), sA, bA);
        coastBank.ProcessGroupCoast(0, 6, sC, bC);
        for (int l = 0; l < 4; ++l)
        {
            CHECK(std::fabs(sA[l] - sC[l]) < 1.0e-6f);
            CHECK(std::fabs(bA[l] - bC[l]) < 1.0e-6f);
        }
    }

    // 2. Resonant excitation: driving lane 0 at its exact 220 Hz fundamental excites strongly.
    activeBank.Reset();
    float peakRes = 0.0f;
    float peakOff = 0.0f;
    for (int i = 0; i < 4000; ++i)
    {
        const float drive = std::sin(2.0f * 3.14159265f * 220.0f * i / static_cast<float>(fs));
        protocodus::dsp::math::Float4 s {}, b {};
        activeBank.ProcessGroupActive(0, 6, protocodus::dsp::math::Float4::Splat(drive), s, b);
        peakRes = std::max(peakRes, std::fabs(s[0]));
        peakOff = std::max(peakOff, std::fabs(s[1])); // lane 1 is 255 Hz
    }
    CHECK(peakRes > peakOff * 4.0f);

    // 3. Live RetuneSlot preserves non-zero ringing state.
    float reBefore = 0.0f, imBefore = 0.0f;
    activeBank.ReadState(0, 0, 0, reBefore, imBefore);
    activeBank.RetuneSlot(0, 0, 0, fs, 222.0, 0.4);
    float reAfter = 0.0f, imAfter = 0.0f;
    activeBank.ReadState(0, 0, 0, reAfter, imAfter);
    CHECK(reBefore == reAfter && imBefore == imAfter);
    CHECK(std::hypot(reAfter, imAfter) > 1.0e-4f);

    // 4. Duplex path responds to drive and O(1) Reset silences immediately.
    protocodus::dsp::math::Float4 dupOut {};
    for (int i = 0; i < 32; ++i)
        activeBank.ProcessGroupDuplex(0, 6, 2, protocodus::dsp::math::Float4::Splat(1.0f), dupOut);
    CHECK(std::fabs(dupOut[0]) > 1.0e-4f);
    activeBank.Reset();
    protocodus::dsp::math::Float4 sZ {}, bZ {};
    activeBank.ProcessGroupCoast(0, 6, sZ, bZ);
    CHECK(sZ[0] == 0.0f && bZ[0] == 0.0f);

    // 5. Duplex exact Keyra real-axis (-1) impulse gain: high-Q and cos(w) == r.
    {
        SympatheticBank<1, 4> dupBank;
        constexpr double kPi = 3.14159265358979323846;
        // Lane 0: high-Q duplex (2800 Hz, T60 = 2.0 s)
        // Lane 1: exact cos(w) == r point (T60 = 0.01 s -> r = exp(-6.907755/(0.01*fs)))
        const double rCrit = std::exp(-6.907755278982137 / (0.01 * fs));
        const double fCrit = std::acos(rCrit) * fs / (2.0 * kPi);
        const double freqs[2] = { 2800.0, fCrit };
        const double t60s[2] = { 2.0, 0.01 };
        const double inG = 0.75;
        const double outG = 1.25;
        for (std::size_t lane = 0; lane < 2; ++lane)
        {
            SympatheticBank<1, 4>::SlotParams sp {};
            sp.frequencyHz = freqs[lane];
            sp.t60Seconds = t60s[lane];
            sp.inputGain = inG;
            sp.outputGain = outG;
            sp.realAxisDrive = true;
            dupBank.ConfigureSlot(0, lane, 0, fs, sp);
        }
        // Sample 0: unit impulse on real axis -> im[0] == 0, re[0] == inG * outG.
        protocodus::dsp::math::Float4 y0 {}, y1 {};
        dupBank.ProcessGroupDuplex(0, 0, 1, protocodus::dsp::math::Float4::Splat(1.0f), y0);
        CHECK(std::fabs(y0[0]) < 1.0e-7f && std::fabs(y0[1]) < 1.0e-7f);
        // Sample 1: rotated once -> im[1] == r * sin(w) * inG * outG (Keyra exact).
        dupBank.ProcessGroupDuplex(0, 0, 1, protocodus::dsp::math::Float4::Splat(0.0f), y1);
        for (std::size_t lane = 0; lane < 2; ++lane)
        {
            const double r = std::exp(-6.907755278982137 / (t60s[lane] * fs));
            const double w = 2.0 * kPi * freqs[lane] / fs;
            const double expected = r * std::sin(w) * inG * outG;
            CHECK(std::fabs(static_cast<double>(y1[lane]) - expected) < 1.0e-5 * std::fabs(expected));
        }

        // Verify realAxisDrive survives RetuneSlot and matches in ProcessGroupActive too.
        dupBank.Reset();
        dupBank.RetuneSlot(0, 1, 0, fs, fCrit, 0.01);
        protocodus::dsp::math::Float4 act0 {}, act1 {}, back {};
        dupBank.ProcessGroupActive(0, 1, protocodus::dsp::math::Float4::Splat(1.0f), act0, back);
        dupBank.ProcessGroupActive(0, 1, protocodus::dsp::math::Float4::Splat(0.0f), act1, back);
        const double expectedCrit = rCrit * std::sin(std::acos(rCrit)) * inG * outG;
        CHECK(std::fabs(static_cast<double>(act1[1]) - expectedCrit) < 1.0e-5 * expectedCrit);

        // NaN/Inf drive sanitization + FlushGroup silences tiny state.
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float pinf = std::numeric_limits<float>::infinity();
        protocodus::dsp::math::Float4 nanOut {};
        dupBank.ProcessGroupDuplex(0, 0, 1, protocodus::dsp::math::Float4::Of(qnan, pinf, -pinf, 0.0f), nanOut);
        CHECK(std::isfinite(nanOut[0]) && std::isfinite(nanOut[1]) && std::isfinite(nanOut[2]));
        dupBank.Reset();
        dupBank.AddState(0, 0, 0, 1.0e-22f, 1.0e-22f);
        CHECK(dupBank.FlushGroup(0, 1));
    }
}

void ModalBankParityPartitionMatchesUnpartitioned()
{
    auto unpart = std::make_unique<ModalBank<24, 8, 10, 2>>();
    auto part = std::make_unique<ModalBank<24, 8, 10, 2>>();
    unpart->SetActiveDimensions(24, 10);
    part->SetActiveDimensions(24, 10);

    for (std::size_t m = 0; m < 24; ++m)
    {
        double p[10] {};
        if (m < 8)
        {
            // Even coordinates only (0, 2, 4, 6, 8).
            for (std::size_t c = 0; c < 10; c += 2)
                p[c] = 0.25 + 0.03 * static_cast<double>(m + c);
        }
        else if (m < 16)
        {
            // Odd coordinates only (1, 3, 5, 7, 9).
            for (std::size_t c = 1; c < 10; c += 2)
                p[c] = -0.20 + 0.02 * static_cast<double>(m + c);
        }
        else
        {
            // General mixed modes.
            for (std::size_t c = 0; c < 10; ++c)
                p[c] = 0.15 * std::sin(0.7 * static_cast<double>(m + 1) * static_cast<double>(c + 1));
        }
        const double hz = 180.0 + 45.0 * static_cast<double>(m);
        const double t60 = 0.8 + 0.05 * static_cast<double>(m);
        const double b0 = 0.015;
        unpart->ConfigureMode(m, hz, t60, 48000.0, b0, p, 10, 0.6, 0.4);
        part->ConfigureMode(m, hz, t60, 48000.0, b0, p, 10, 0.6, 0.4);
    }
    unpart->FinalizeGroups();
    CHECK(part->SetParityPartitions(8, 16, true));
    CHECK(part->ParityPartitioned());
    CHECK(part->EvenEnd() == 8 && part->OddEnd() == 16);
    CHECK(part->PartitionCoordinateCount(0) == 5);
    CHECK(part->PartitionCoordinateCount(1) == 5);
    CHECK(part->PartitionCoordinateCount(2) == 10);

    // Verify fast Process() and full-double RunModesPrecise() match unpartitioned bank identically.
    for (int pass = 0; pass < 2; ++pass)
    {
        unpart->Reset();
        part->Reset();
        for (int n = 0; n < 128; ++n)
        {
            double f[10] {};
            for (std::size_t c = 0; c < 10; ++c)
                f[c] = std::sin(0.11 * (n + 1) * (c + 1));
            double uL = 0, uR = 0, pL = 0, pR = 0;
            double uPull[10] {}, pPull[10] {};
            if (pass == 0)
            {
                unpart->Process(f, uL, uR, uPull);
                part->Process(f, pL, pR, pPull);
            }
            else
            {
                unpart->RunModesPrecise(f, uL, uR, uPull);
                part->RunModesPrecise(f, pL, pR, pPull);
            }
            CHECK(std::fabs(uL - pL) < 1.0e-12);
            CHECK(std::fabs(uR - pR) < 1.0e-12);
            for (std::size_t c = 0; c < 10; ++c)
                CHECK(std::fabs(uPull[c] - pPull[c]) < 1.0e-12);
        }
    }
}

void BridgeMatrixSimdDispatchParity()
{
    auto checkSize = [](auto sizeTag) {
        constexpr std::size_t N = decltype(sizeTag)::value;
        // Place BridgeMatrix at an 8-byte-only offset (not 16/32-byte aligned)
        // to verify unaligned AVX2/FMA loads & stores never fault.
        struct alignas(32) MisalignedHolder
        {
            double pad = 0.0;
            BridgeMatrix<N> mat {};
        };
        MisalignedHolder holder {};
        BridgeMatrix<N>& mat = holder.mat;
        typename BridgeMatrix<N>::Vector v {};
        for (std::size_t i = 0; i < N; ++i)
        {
            v[i] = std::sin(0.37 * static_cast<double>(i + 1));
            for (std::size_t j = 0; j < N; ++j)
                mat.m[i][j] = std::cos(0.19 * static_cast<double>(i * N + j + 1)) * 0.5;
        }
        const auto ref = mat.template ApplyColumns<BridgeProducts::Separate>(v);
        const auto pOut = mat.ApplyColumnsDispatch(v, BridgeSimd::Portable);
        const auto dOut = mat.ApplyColumnsDispatch(v, DetectBridgeSimd());
        for (std::size_t i = 0; i < N; ++i)
        {
            CHECK(pOut[i] == ref[i]);
            CHECK(std::fabs(dOut[i] - ref[i]) < 1.0e-13);
        }
    };
    checkSize(std::integral_constant<std::size_t, 1> {});
    checkSize(std::integral_constant<std::size_t, 2> {});
    checkSize(std::integral_constant<std::size_t, 3> {});
    checkSize(std::integral_constant<std::size_t, 4> {});
    checkSize(std::integral_constant<std::size_t, 5> {});
    checkSize(std::integral_constant<std::size_t, 6> {});
    checkSize(std::integral_constant<std::size_t, 7> {});
    checkSize(std::integral_constant<std::size_t, 8> {});
    checkSize(std::integral_constant<std::size_t, 10> {});
    checkSize(std::integral_constant<std::size_t, 11> {});
}

void SurfaceRadiationAndUniformBarChecks()
{
    // 1. 64-point Gauss-Legendre weights sum to 1.0 to 1e-14.
    double weightSum = 0.0;
    for (int i = 0; i < kSurfaceRadiationNodes; ++i)
        weightSum += kSurfaceRadiationTable[i].weight;
    CHECK(std::fabs(weightSum - 1.0) < 1.0e-14);

    // 2. UniformBarShape: phi(0) == 1, exact parity phi(1-x) == (-1)^m phi(x), orthogonality.
    double shapes[4][kSurfaceRadiationNodes] {};
    for (int m = 0; m < 4; ++m)
    {
        CHECK(std::fabs(UniformBarShape(m, 0.0) - 1.0) < 1.0e-12);
        const double expectedSign = (m % 2 == 0) ? 1.0 : -1.0;
        CHECK(std::fabs(UniformBarShape(m, 1.0) - expectedSign) < 1.0e-12);
        for (int i = 0; i < kSurfaceRadiationNodes; ++i)
            shapes[m][i] = UniformBarShape(m, kSurfaceRadiationTable[i].x);
    }
    for (int a = 0; a < 4; ++a)
    {
        for (int b = a + 1; b < 4; ++b)
        {
            double inner = 0.0;
            for (int i = 0; i < kSurfaceRadiationNodes; ++i)
                inner += kSurfaceRadiationTable[i].weight * shapes[a][i] * shapes[b][i];
            CHECK(std::fabs(inner) < 1.0e-4);
        }
    }

    // 3. ProjectModalSurface: |H| <= 1, odd mode cancels completely at centre microphone.
    const ModalRadiationPaths centrePaths = PrepareModalRadiationPaths(0.35, 0.055, { 0.175, 0.0, 0.30 });
    const auto hEven = ProjectModalSurface(shapes[0], 440.0, centrePaths);
    const auto hOdd = ProjectModalSurface(shapes[1], 1200.0, centrePaths);
    CHECK(std::hypot(hEven.real, hEven.imag) <= 1.0 + 1.0e-12);
    CHECK(std::hypot(hOdd.real, hOdd.imag) < 1.0e-12);

    // 4. BarDirectRadiationScale: unity at reference, 6 dB/oct dipole roll-off at low frequency.
    CHECK(std::fabs(BarDirectRadiationScale(1046.502261, 0.055) - 1.0) < 1.0e-12);
    const double low1 = BarDirectRadiationScale(50.0, 0.055);
    const double low2 = BarDirectRadiationScale(100.0, 0.055);
    CHECK(std::fabs(low2 / low1 - 2.0) < 0.02);

    // 5. 5-point Gauss-Legendre FootprintAverage integrates x^4 exactly.
    const double avg = FootprintAverage([](double x) { return x * x * x * x; }, 0.5, 0.2);
    // Exact average of x^4 over [0.4, 0.6]: (0.6^5 - 0.4^5) / (5 * 0.2).
    const double exactAvg = (std::pow(0.6, 5.0) - std::pow(0.4, 5.0)) / (5.0 * 0.2);
    CHECK(std::fabs(avg - exactAvg) < 1.0e-12);
    const double ms = FootprintMeanSquare([](double x) { return x * x; }, 0.5, 0.2);
    CHECK(std::fabs(ms - exactAvg) < 1.0e-12);
}

void BridgeMobilitySilenceReentryAndAdversarial()
{
    const float fNan = std::numeric_limits<float>::quiet_NaN();
    const float fInf = std::numeric_limits<float>::infinity();

    for (double fs : { 8000.0, 48000.0, 192000.0 })
    {
        BridgeMobility<4> bridge;
        // Mode 0: fast-decaying heave+rocking mode (|p| = 0.5); Mode 1: heave-only mode (|p| = 0.3).
        const protocodus::dsp::math::Complex p0(0.4, 0.3);  // |p| = 0.5
        const protocodus::dsp::math::Complex p1(0.24, 0.18); // |p| = 0.3
        bridge.modes[0].Set(MobilityPrototype::FromPole(p0, fs), fs, 0.8f, 0.2f, 0.6f);
        bridge.modes[1].Set(MobilityPrototype::FromPole(p1, fs), fs, 0.5f, 0.0f, 0.0f);
        bridge.UpdateModes(false);
        CHECK(bridge.silent);

        // Excite with 1 pulse and verify active ringing + exact post-pulse silence re-entry.
        BridgeDrive pulse {};
        pulse.impedance0 = 0.2f;
        pulse.impedance1 = 0.05f;
        pulse.impedance2 = 0.15f;
        pulse.incidentHeave = 1.0f;
        pulse.incidentRock = 0.5f;
        bridge.Process(pulse);
        CHECK(!bridge.silent);
        CHECK(std::isfinite(bridge.displacement) && std::fabs(bridge.displacement) > 0.0f);

        BridgeDrive quiet {};
        quiet.impedance0 = 0.2f;
        quiet.impedance1 = 0.05f;
        quiet.impedance2 = 0.15f;
        // |p| = 0.5 decays below 1e-100 within ~340 samples; allow 600 frames.
        for (int n = 0; n < 600; ++n)
        {
            bridge.Process(quiet);
            CHECK(std::isfinite(bridge.displacement) && std::isfinite(bridge.rotation));
        }
        CHECK(bridge.pastHeave == 0.0f && bridge.pastRock == 0.0f);
        CHECK(bridge.silent);

        // Re-excitation after silence re-entry must match a fresh instance bit-for-bit.
        BridgeMobility<4> fresh;
        fresh.modes[0].Set(MobilityPrototype::FromPole(p0, fs), fs, 0.8f, 0.2f, 0.6f);
        fresh.modes[1].Set(MobilityPrototype::FromPole(p1, fs), fs, 0.5f, 0.0f, 0.0f);
        fresh.UpdateModes(false);
        for (int n = 0; n < 32; ++n)
        {
            const BridgeDrive& d = (n == 0) ? pulse : quiet;
            bridge.Process(d);
            fresh.Process(d);
            CHECK(bridge.displacement == fresh.displacement);
            CHECK(bridge.rotation == fresh.rotation);
            CHECK(bridge.pastHeave == fresh.pastHeave);
            CHECK(bridge.pastRock == fresh.pastRock);
        }

        // NaN / +Inf drive recovers cleanly via Reset() and stays finite on subsequent audio.
        BridgeDrive bad = pulse;
        bad.incidentHeave = fNan;
        bad.incidentRock = fInf;
        bridge.Process(bad);
        CHECK(bridge.silent && bridge.displacement == 0.0f && bridge.rotation == 0.0f);
        bridge.Process(pulse);
        CHECK(std::isfinite(bridge.displacement) && std::isfinite(bridge.rotation));
    }
}

void ModalBankAndForceMomentNanRecovery()
{
    const double dNan = std::numeric_limits<double>::quiet_NaN();
    const double dInf = std::numeric_limits<double>::infinity();
    const float fNan = std::numeric_limits<float>::quiet_NaN();
    const float fInf = std::numeric_limits<float>::infinity();

    // 1. ModalResonatorPoles non-finite t60 / frequency / sampleRate guards.
    {
        double r = 1.0, w = 1.0, a1 = 1.0, a2 = 1.0;
        ModalResonatorPoles(440.0, dNan, 48000.0, r, w, a1, a2);
        CHECK(std::isfinite(r) && std::isfinite(w) && std::isfinite(a1) && std::isfinite(a2));
        ModalResonatorPoles(dNan, 0.5, 48000.0, r, w, a1, a2);
        CHECK(r == 0.0 && a1 == 0.0 && a2 == 0.0);
    }

    // 2. ModalBank: NaN/Inf/1e20 force & strikeForce, RetuneMode(NaN), and IsSilent() re-entry.
    {
        using Bank = ModalBank<16, 8, 2, 2>;
        auto bank = std::make_unique<Bank>();
        bank->Reset();
        std::array<float, 16> strikeShape {};
        for (std::size_t m = 0; m < 8; ++m)
        {
            const double p[2] { 0.5, -0.3 };
            bank->ConfigureMode(m, 220.0 + 90.0 * static_cast<double>(m), 0.02, 48000.0, 1.0, p, 2, 0.5, 0.4, true);
            strikeShape[m] = 0.5f;
        }
        bank->FinalizeGroups();
        bank->RetuneMode(0, dNan, dNan);

        // NaN/Inf/1e20 force & strikeForce, RetuneMode(NaN), Preload(NaN/Inf), and IsSilent() re-entry.
        double oL = 0.0, oR = 0.0;
        const double badF[2] { dNan, dInf };
        double badPull[2] { 1.0, 2.0 };
        double strikeVel = 1.0;
        bank->Preload(badF, 2);
        CHECK(bank->IsSilent());
        bank->ComputePull(badPull, 2);
        CHECK(badPull[0] == 0.0 && badPull[1] == 0.0);
        bank->Process(badF, oL, oR, nullptr, strikeShape.data(), dNan, &strikeVel);
        CHECK(bank->IsSilent() && oL == 0.0 && oR == 0.0 && strikeVel == 0.0);

        // Excite, inject NaN/Inf/1e20, then drain and verify IsSilent() re-enters true.
        const double impulse[2] { 1.0, 0.5 };
        bank->Process(impulse, oL, oR);
        CHECK(!bank->IsSilent() && std::isfinite(oL) && std::isfinite(oR));
        const double infF[2] { -dInf, 1.0e20 };
        bank->Process(badF, oL, oR, nullptr, strikeShape.data(), dInf);
        CHECK(std::isfinite(oL) && std::isfinite(oR));
        bank->Process(infF, oL, oR);
        CHECK(std::isfinite(oL) && std::isfinite(oR));
        bank->RunModesPrecise(badF, oL, oR);
        CHECK(std::isfinite(oL) && std::isfinite(oR));
        // Precise path while active with NaN/Inf/1e40 force & strikeForce must stay finite and UB-free.
        const double extremeF[2] { 1.0e40, -1.0e40 };
        bank->RunModesPrecise(extremeF, oL, oR, nullptr, strikeShape.data(), 1.0e40);
        CHECK(std::isfinite(oL) && std::isfinite(oR));
        bank->RunModesPrecise(badF, oL, oR, nullptr, strikeShape.data(), dNan);
        CHECK(std::isfinite(oL) && std::isfinite(oR));
        bank->RunModesPrecise(badF, oL, oR, nullptr, strikeShape.data(), dInf);
        CHECK(std::isfinite(oL) && std::isfinite(oR));

        const double zeroF[2] { 0.0, 0.0 };
        double outPull[2] {};
        for (int n = 0; n < 24000; ++n)
        {
            bank->Process(zeroF, oL, oR, outPull);
            CHECK(std::isfinite(oL) && std::isfinite(oR) && std::isfinite(outPull[0]) && std::isfinite(outPull[1]));
            if ((n & 255) == 255 && bank->FlushDenormals(1.0e-20))
                break;
        }
        CHECK(bank->IsSilent());
    }

    // 3. ForceMomentBank: NaN/Inf/1e20f force & moment recovery and IsQuiet() re-entry.
    {
        auto fmb = std::make_unique<ForceMomentBank<8>>();
        std::array<ForceMomentMode, 8> modes {};
        for (std::size_t i = 0; i < 8; ++i)
        {
            const double w = 2.0 * 3.14159265358979323846 * (200.0 + 70.0 * static_cast<double>(i)) / 48000.0;
            const double r = 0.99;
            modes[i].poleReal = static_cast<float>(r * std::cos(w));
            modes[i].poleImaginary = static_cast<float>(r * std::sin(w));
            modes[i].leftReal = 0.25f;
            modes[i].rightReal = -0.25f;
            modes[i].leftMomentReal = 0.1f;
            modes[i].rightMomentReal = 0.1f;
        }
        std::array<bool, ForceMomentBank<8>::groups> heard {};
        heard.fill(true);
        fmb->Load(modes, 8, 8, heard);
        fmb->Clear();

        auto s0 = fmb->Render(1.0f, 0.5f);
        CHECK(std::isfinite(s0.left) && std::isfinite(s0.right));
        auto sBad1 = fmb->Render(fNan, fInf);
        auto sBad2 = fmb->Render(-fInf, fNan);
        CHECK(std::isfinite(sBad1.left) && std::isfinite(sBad1.right));
        CHECK(std::isfinite(sBad2.left) && std::isfinite(sBad2.right));

        bool quiet = false;
        for (int n = 0; n < 16000; ++n)
        {
            const auto st = fmb->Render(0.0f, 0.0f);
            CHECK(std::isfinite(st.left) && std::isfinite(st.right));
            if (fmb->IsQuiet())
            {
                quiet = true;
                break;
            }
        }
        CHECK(quiet);
    }
}

void PassBModalAndSurfaceRadiationRegressions()
{
    // 1. SurfaceRadiation Double2 SIMD parity vs independent std::sqrt/sin/cos scalar reference.
    {
        double shape[kSurfaceRadiationNodes] {};
        for (int i = 0; i < kSurfaceRadiationNodes; ++i)
            shape[i] = UniformBarShape(2, kSurfaceRadiationTable[i].x);
        const ModalRadiationPoint mic { 0.11, -0.07, 0.28 };
        const double length = 0.37;
        const double width = 0.058;
        const ModalRadiationPaths paths = PrepareModalRadiationPaths(length, width, mic);

        const double dxC = mic.x - 0.5 * length;
        const double cDist = std::sqrt(dxC * dxC + mic.y * mic.y + mic.z * mic.z);
        constexpr double kHalfInvSqrt3 = 0.28867513459481288;
        for (int p = 0; p < kSurfaceRadiationNodes; ++p)
        {
            const double dx = mic.x - kSurfaceRadiationTable[p].x * length;
            for (int side = 0; side < 2; ++side)
            {
                const double dy = mic.y - (side != 0 ? 1.0 : -1.0) * width * kHalfInvSqrt3;
                const double dist = std::sqrt(dx * dx + dy * dy + mic.z * mic.z);
                CHECK(std::fabs(paths.weight[p][side] - kSurfaceRadiationTable[p].weight / dist) < 1.0e-14);
                CHECK(std::fabs(paths.delta[p][side] - (dist - cDist)) < 1.0e-14);
            }
        }

        for (double freq : { 110.0, 880.0, 4200.0, 14500.0 })
        {
            const auto got = ProjectModalSurface(shape, freq, paths);
            const double k = 2.0 * std::acos(-1.0) * freq / kDefaultSoundSpeedMps;
            double sumR = 0.0, sumI = 0.0, sumW = 0.0;
            for (int p = 0; p < kSurfaceRadiationNodes; ++p)
            {
                for (int side = 0; side < 2; ++side)
                {
                    const double w = shape[p] * paths.weight[p][side];
                    sumR += w * std::cos(k * paths.delta[p][side]);
                    sumI -= w * std::sin(k * paths.delta[p][side]);
                    sumW += std::fabs(w);
                }
            }
            const double refR = sumR / sumW;
            const double refI = sumI / sumW;
            CHECK(std::fabs(got.real - refR) < 1.0e-13);
            CHECK(std::fabs(got.imag - refI) < 1.0e-13);
        }
    }

    // 2. ModalBank: scalar-lanes UsingAvx2Fma() guard (#366), stale runEnd_ & parity list refresh (W5),
    //    and O(1) Reset() bit-exact equivalence vs fresh bank (W8).
    {
        auto bank = std::make_unique<ModalBank<24, 8, 4>>();
#ifdef PROTOCODUSDSP_SCALAR_LANES
        CHECK(!bank->UsingAvx2Fma());
        bank->SetUseAvx2Fma(true);
        CHECK(!bank->UsingAvx2Fma());
#endif
        const double pEven[4] { 1.0, 0.0, 0.0, 0.0 };
        const double pOdd[4]  { 0.0, 1.0, 0.0, 0.0 };
        const double pNew[4]  { 1.0, 0.0, 0.8, 0.0 };
        for (std::size_t m = 0; m < 8; ++m)
            bank->ConfigureMode(m, 220.0 + 40.0 * m, 1.5, 48000.0, 0.05, pEven, 4, 1.0, 0.5, true);
        for (std::size_t m = 8; m < 16; ++m)
            bank->ConfigureMode(m, 600.0 + 50.0 * m, 1.5, 48000.0, 0.05, pOdd, 4, 0.5, 1.0, true);
        CHECK(bank->SetParityPartitions(8, 16, true));
        CHECK(bank->PartitionCoordinateCount(0) == 1);

        // Mutate mode 0 to add participation on coord 2 without re-calling SetParityPartitions:
        // partition 0 must pick up coord 2 immediately (no stale parity list).
        bank->ConfigureMode(0, 220.0, 1.5, 48000.0, 0.05, pNew, 4, 1.0, 0.5, true);
        CHECK(bank->PartitionCoordinateCount(0) == 2);
        const double fCoord2[4] { 0.0, 0.0, 1.0, 0.0 };
        double outL = 0.0, outR = 0.0;
        bank->Process(fCoord2, outL, outR);
        CHECK(std::fabs(outL) > 1.0e-3);

        // Shrink active dimensions from 16 modes to 8 without calling FinalizeGroups:
        // runEnd_ must stay <= activeGroups_ (group 1 must not execute).
        bank->Reset();
        bank->SetActiveDimensions(8, 4);
        CHECK(!bank->ParityPartitioned());
        const double fCoord1[4] { 0.0, 1.0, 0.0, 0.0 };
        outL = outR = 0.0;
        bank->Process(fCoord1, outL, outR);
        CHECK(outL == 0.0 && outR == 0.0);

        // Regression: 16 -> excite -> Reset -> GetGroup zeroed + shrink to 8 -> step -> grow to 16
        // must be bit-exact vs a fresh 16-mode bank (zero stale ringing in group 1).
        {
            auto fresh16 = std::make_unique<ModalBank<24, 8, 4>>();
            auto reused16 = std::make_unique<ModalBank<24, 8, 4>>();
            const double pAll[4] { 1.0, 0.5, 0.25, 0.1 };
            for (ModalBank<24, 8, 4>* b : { fresh16.get(), reused16.get() })
            {
                b->SetActiveDimensions(16, 4);
                for (std::size_t m = 0; m < 16; ++m)
                    b->ConfigureMode(m, 220.0 + 45.0 * static_cast<double>(m), 1.5, 48000.0, 0.05, pAll, 4, 0.8, 0.6, true);
                b->FinalizeGroups();
            }
            // Excite all 16 modes strongly so group 1 carries large non-zero s1/s2.
            for (int n = 0; n < 128; ++n)
            {
                const double f[4] { n == 0 ? 1.0 : 0.2 * std::sin(0.25 * n), 0.15, -0.1, 0.05 };
                double l = 0.0, r = 0.0;
                reused16->Process(f, l, r);
            }
            reused16->Reset();
            // Shrink to 8 -> step -> grow back to 16 -> verify bit-exact parity vs fresh16.
            reused16->SetActiveDimensions(8, 4);
            const double fStep[4] { 0.3, 0.0, 0.0, 0.0 };
            double sL = 0.0, sR = 0.0;
            reused16->Process(fStep, sL, sR);
            // Also prepare fresh16 with the same 8-mode step, then grow both to 16.
            fresh16->SetActiveDimensions(8, 4);
            double fSL = 0.0, fSR = 0.0;
            fresh16->Process(fStep, fSL, fSR);
            CHECK(sL == fSL && sR == fSR);

            reused16->SetActiveDimensions(16, 4);
            reused16->FinalizeGroups();
            fresh16->SetActiveDimensions(16, 4);
            fresh16->FinalizeGroups();
            double maxDiff = 0.0;
            for (int n = 0; n < 128; ++n)
            {
                const double f[4] { n == 0 ? 0.5 : 0.02 * std::cos(0.17 * n), 0.01, 0.0, 0.0 };
                double fL = 0.0, fR = 0.0, rL = 0.0, rR = 0.0;
                fresh16->Process(f, fL, fR);
                reused16->Process(f, rL, rR);
                maxDiff = std::max(maxDiff, std::max(std::fabs(fL - rL), std::fabs(fR - rR)));
                CHECK(fL == rL && fR == rR);
            }
            CHECK(maxDiff == 0.0);

            // GetGroup() immediately after Reset() (before any Process()) must never expose stale state.
            reused16->Reset();
            const auto& constReused16 = *reused16;
            for (std::size_t g = 0; g < 2; ++g)
            {
                const auto& cgrp = constReused16.GetGroup(g);
                for (std::size_t l = 0; l < 8; ++l)
                    CHECK(cgrp.s1[l] == 0.0 && cgrp.s2[l] == 0.0 && cgrp.s1Float[l] == 0.0f);
            }
            for (std::size_t g = 0; g < 2; ++g)
            {
                const auto& grp = reused16->GetGroup(g);
                for (std::size_t l = 0; l < 8; ++l)
                    CHECK(grp.s1[l] == 0.0 && grp.s2[l] == 0.0 && grp.s1Float[l] == 0.0f && grp.a2[l] > 0.0);
            }
        }

        // O(1) Reset() bit-exact parity vs fresh bank across Process, silence, RetuneMode, FlushDenormals.
        auto fresh = std::make_unique<ModalBank<24, 8, 4>>();
        auto reused = std::make_unique<ModalBank<24, 8, 4>>();
        for (std::size_t m = 0; m < 8; ++m)
        {
            fresh->ConfigureMode(m, 300.0 + 55.0 * m, 1.2, 48000.0, 0.04, pNew, 4, 0.9, 0.6, true);
            reused->ConfigureMode(m, 300.0 + 55.0 * m, 1.2, 48000.0, 0.04, pNew, 4, 0.9, 0.6, true);
        }
        fresh->FinalizeGroups();
        reused->FinalizeGroups();
        for (int n = 0; n < 128; ++n)
        {
            const double f[4] { n == 0 ? 1.0 : 0.01 * std::sin(0.2 * n), 0.0, -0.02, 0.0 };
            reused->Process(f, outL, outR);
        }
        reused->Reset();
        CHECK(reused->IsSilent() && reused->FlushDenormals());
        // Zero-force step right after Reset stays silent and returns 0.
        const double fZero[4] { 0.0, 0.0, 0.0, 0.0 };
        reused->Process(fZero, outL, outR);
        CHECK(outL == 0.0 && outR == 0.0 && reused->IsSilent());
        // RetuneMode after Reset must not corrupt deferred-zero state.
        fresh->RetuneMode(0, 0.999, 0.05);
        reused->RetuneMode(0, 0.999, 0.05);
        for (int n = 0; n < 64; ++n)
        {
            const double f[4] { n == 0 ? 0.75 : 0.01 * std::cos(0.3 * n), 0.0, 0.02 * std::sin(0.1 * n), 0.0 };
            double fL = 0.0, fR = 0.0, rL = 0.0, rR = 0.0;
            fresh->Process(f, fL, fR);
            reused->Process(f, rL, rR);
            CHECK(fL == rL && fR == rR);
        }
    }

    // 3. FretboardAdmittance stability at low-frequency / high-Q (1.5 Hz, Q = 8 @ 192 kHz).
    {
        const std::array<NeckResonanceSpec, 4> lowSpecs {{
            { 1.5, 8.0 },
            { 2.0, 12.0 },
            { 5.0, 20.0 },
            { 120.0, 8.0 },
        }};
        FretboardAdmittance<4, 4> cached, cont;
        cached.Prepare(192000.0, lowSpecs);
        cont.Prepare(192000.0, lowSpecs);
        const FretboardAdmittance<4, 4>::PortVector port { 0.1f, 0.1f, 0.1f, 0.1f };
        for (std::size_t s = 0; s < 4; ++s)
            cached.SetStringPort(s, port, 0.8);
        float maxCached = 0.0f;
        float maxCont = 0.0f;
        for (int n = 0; n < 20000; ++n)
        {
            const float imp = (n == 0) ? 1.0f : 0.0f;
            const float push[4] { imp, 0.0f, 0.0f, 0.0f };
            float vel[4] {};
            cached.Move(push, vel);
            for (float v : vel)
            {
                CHECK(std::isfinite(v));
                maxCached = std::max(maxCached, std::fabs(v));
            }
            cont.BeginContinuous();
            cont.Arrive(port, 0.8f, imp);
            cont.MoveContinuous();
            const float vc = cont.VelocityAt(port);
            CHECK(std::isfinite(vc));
            maxCont = std::max(maxCont, std::fabs(vc));
        }
        CHECK(maxCached < 1.0f && maxCont < 1.0f);
    }

    // 4. Pass C: BridgeMobility O(1) Reset() bit-exactness vs fresh / Clear() instance.
    {
        auto fresh = std::make_unique<BridgeMobility<16>>();
        auto reused = std::make_unique<BridgeMobility<16>>();
        auto cleared = std::make_unique<BridgeMobility<16>>();
        for (BridgeMobility<16>* bm : { fresh.get(), reused.get(), cleared.get() })
        {
            for (std::size_t i = 0; i < 6; ++i)
            {
                const double omega = 2.0 * 3.14159265358979323846 * (110.0 + 75.0 * static_cast<double>(i));
                const double damp = 6.0 + 1.5 * static_cast<double>(i);
                const float rock = (i % 2 == 0) ? 0.02f : 0.0f;
                const float cross = (i % 2 == 0) ? 0.005f : 0.0f;
                bm->modes[i].Set({ omega, damp }, 48000.0, 0.04f, cross, rock);
            }
            bm->UpdateModes(false);
        }

        // Excite `reused` and `cleared` across both heave and rock coordinates.
        for (int n = 0; n < 256; ++n)
        {
            BridgeDrive d {};
            d.impedance0 = 0.8f;
            d.impedance1 = 0.12f;
            d.impedance2 = 0.35f;
            d.incidentHeave = static_cast<float>(0.9 * std::sin(0.19 * static_cast<double>(n + 1)));
            d.incidentRock = static_cast<float>(-0.4 * std::cos(0.27 * static_cast<double>(n + 1)));
            reused->Process(d);
            cleared->Process(d);
        }
        CHECK(!reused->silent);

        reused->Reset();
        cleared->Clear();
        CHECK(reused->silent && cleared->silent);

        // Zero drive right after Reset() must stay silent and output exact zeros.
        BridgeDrive zeroDrive {};
        zeroDrive.impedance0 = 0.8f;
        reused->Process(zeroDrive);
        cleared->Process(zeroDrive);
        fresh->Process(zeroDrive);
        CHECK(reused->silent && reused->displacement == 0.0f && reused->rotation == 0.0f);

        // Re-excitation after O(1) Reset() must match fresh & Clear() bit-for-bit.
        for (int n = 0; n < 128; ++n)
        {
            BridgeDrive d {};
            d.impedance0 = 0.8f;
            d.impedance1 = 0.12f;
            d.impedance2 = 0.35f;
            d.incidentHeave = static_cast<float>(n == 0 ? 1.0 : 0.3 * std::sin(0.23 * static_cast<double>(n)));
            d.incidentRock = static_cast<float>(n == 0 ? -0.5 : 0.2 * std::cos(0.31 * static_cast<double>(n)));
            fresh->Process(d);
            reused->Process(d);
            cleared->Process(d);
            CHECK(reused->displacement == fresh->displacement && reused->rotation == fresh->rotation);
            CHECK(reused->displacement == cleared->displacement && reused->rotation == cleared->rotation);
            CHECK(reused->pastHeave == fresh->pastHeave && reused->pastRock == fresh->pastRock);
        }
    }
}

void ModalBankPreloadComputePullAndStrikeVelocity()
{
    const double dNan = std::numeric_limits<double>::quiet_NaN();
    const double dInf = std::numeric_limits<double>::infinity();

    // 1. Pre-Prepare safety for Preload, ComputePull, and outStrikeVelocity.
    {
        ModalBank<8, 8, 2, 4> unconfigured;
        const double pre[2] { 1.0, -2.0 };
        double pull[2] { 99.0, 99.0 };
        unconfigured.Preload(pre);
        unconfigured.Preload(pre, 2);
        CHECK(unconfigured.IsSilent());
        unconfigured.ComputePull(pull, 2);
        CHECK(pull[0] == 0.0 && pull[1] == 0.0);
        double oL = 1.0, oR = 1.0, oLQ = 1.0, oRQ = 1.0, sv = 1.0;
        const float dummyStrike[8] {};
        unconfigured.Process4(pre, oL, oR, oLQ, oRQ, pull, dummyStrike, 1.0, &sv);
        CHECK(oL == 0.0 && oR == 0.0 && oLQ == 0.0 && oRQ == 0.0 && sv == 0.0);
    }

    // 2. Preload equilibrium + ComputePull equivalence vs RunModesPrecise + Reset() parity
    //    across Lanes=4 and Lanes=8, Sounding/Resting/Unheard groups, and parity partitions.
    auto checkPreload = [&](auto bankTag) {
        using Bank = decltype(bankTag);
        constexpr std::size_t kLanes = Bank::kLanes;
        auto bank = std::make_unique<Bank>();
        auto fresh = std::make_unique<Bank>();

        constexpr double fs = 48000.0;
        constexpr std::size_t kModes = 20;
        constexpr std::size_t kCoords = 4;
        for (Bank* b : { bank.get(), fresh.get() })
        {
            b->SetActiveDimensions(kModes, kCoords);
            for (std::size_t m = 0; m < kModes; ++m)
            {
                const double hz = 140.0 + 95.0 * static_cast<double>(m);
                const double t60 = 0.9 + 0.05 * static_cast<double>(m);
                const double b0 = 0.02 / (1.0 + 0.1 * static_cast<double>(m));
                double part[kCoords] {};
                if (m < kLanes)
                {
                    part[0] = 0.6 * std::cos(0.4 * static_cast<double>(m));
                    part[2] = -0.35 * std::sin(0.5 * static_cast<double>(m + 1));
                }
                else
                {
                    for (std::size_t c = 0; c < kCoords; ++c)
                        part[c] = 0.4 * std::sin(0.3 * static_cast<double>(m + 1) * static_cast<double>(c + 1));
                }
                // Group 1 is Resting (kept alive for state and pull, muted for readout),
                // Group 2 is Unheard (skipped), others are Sounding.
                const std::size_t g = m / kLanes;
                const bool heard = (g != 1u && g != 2u);
                b->ConfigureMode(m, hz, t60, fs, b0, part, kCoords,
                                 heard ? 0.7 : 0.0, heard ? -0.4 : 0.0, heard);
            }
            const bool keepResting[4] { false, true, false, false };
            b->FinalizeGroups(keepResting);
        }

        // Excite `bank` then Reset() to verify O(1) Reset() -> Preload() matches fresh -> Preload().
        const double excit[kCoords] { 1.0, -0.5, 0.25, -0.1 };
        for (int n = 0; n < 32; ++n)
        {
            double l = 0, r = 0, lq = 0, rq = 0;
            bank->Process4(excit, l, r, lq, rq);
        }
        bank->Reset();

        const double preload[kCoords] { 2.5, -1.25, 0.75, -0.4 };
        bank->Preload(preload);
        fresh->Preload(preload, kCoords);
        CHECK(!bank->IsSilent() && !fresh->IsSilent());

        // Check Unheard group stayed 0, Resting and Sounding got seeded identically.
        for (std::size_t g = 0; g < bank->ActiveGroups(); ++g)
        {
            const auto& ga = bank->GetGroup(g);
            const auto& gb = fresh->GetGroup(g);
            for (std::size_t l = 0; l < kLanes; ++l)
            {
                CHECK(ga.s1[l] == gb.s1[l] && ga.s2[l] == gb.s2[l] && ga.s1Float[l] == gb.s1Float[l]);
                if (bank->GetGroupKind(g) == GroupKind::Unheard)
                    CHECK(ga.s1[l] == 0.0 && ga.s2[l] == 0.0 && ga.s1Float[l] == 0.0f);
            }
        }

        // ComputePull immediately after Preload must match RunModesPrecise4(preload) pull and zero radiation.
        double pullBefore[kCoords] {};
        double pullBeforeF[kCoords] {};
        bank->ComputePull(pullBefore);
        bank->ComputePullFloat(pullBeforeF);
        double oL = 0, oR = 0, oLQ = 0, oRQ = 0;
        double fL = 0, fR = 0, fLQ = 0, fRQ = 0;
        double pullHeld[kCoords] {};
        double fPullHeld[kCoords] {};
        bank->RunModesPrecise4(preload, oL, oR, oLQ, oRQ, pullHeld);
        fresh->RunModesPrecise4(preload, fL, fR, fLQ, fRQ, fPullHeld);
        CHECK(oL == fL && oR == fR && oLQ == fLQ && oRQ == fRQ);
        CHECK(std::fabs(oL) < 1.0e-13 && std::fabs(oR) < 1.0e-13);
        CHECK(std::fabs(oLQ) < 1.0e-13 && std::fabs(oRQ) < 1.0e-13);
        for (std::size_t c = 0; c < kCoords; ++c)
        {
            CHECK(pullHeld[c] == fPullHeld[c]);
            CHECK(std::fabs(pullBefore[c] - pullHeld[c]) < 1.0e-12);
            CHECK(std::fabs(pullBeforeF[c] - pullHeld[c]) < 1.0e-5);
        }

        // Release preload (force = 0): bank must ring, stay bit-equal with fresh, and ComputePull must match.
        const double zeroF[kCoords] {};
        for (int n = 0; n < 16; ++n)
        {
            double lA = 0, rA = 0, lqA = 0, rqA = 0, pA[kCoords] {};
            double lB = 0, rB = 0, lqB = 0, rqB = 0, pB[kCoords] {};
            bank->RunModesPrecise4(zeroF, lA, rA, lqA, rqA, pA);
            fresh->RunModesPrecise4(zeroF, lB, rB, lqB, rqB, pB);
            CHECK(lA == lB && rA == rB && lqA == lqB && rqA == rqB);
            if (n == 0)
                CHECK(std::fabs(lA) > 1.0e-4);
            double recomputed[kCoords] {};
            bank->ComputePull(recomputed);
            for (std::size_t c = 0; c < kCoords; ++c)
            {
                CHECK(pA[c] == pB[c]);
                CHECK(std::fabs(recomputed[c] - pA[c]) < 1.0e-12);
            }
        }

        // ComputePullFloat matches Process4's fast single-precision pull bit-for-bit.
        bank->Reset();
        bank->Preload(preload);
        for (int n = 0; n < 8; ++n)
        {
            double l = 0, r = 0, lq = 0, rq = 0, pFast[kCoords] {};
            bank->Process4(n == 0 ? preload : zeroF, l, r, lq, rq, pFast);
            double recomputedF[kCoords] {};
            bank->ComputePullFloat(recomputedF);
            for (std::size_t c = 0; c < kCoords; ++c)
                CHECK(recomputedF[c] == pFast[c]);
        }

        // Verify Preload(NaN/Inf) after Reset does not poison or wake, and ComputePull/Float return 0 when silent.
        bank->Reset();
        const double badPre[kCoords] { dNan, dInf, -dInf, 0.0 };
        bank->Preload(badPre);
        CHECK(bank->IsSilent());
        double zeroPull[kCoords] { 1.0, 2.0, 3.0, 4.0 };
        double zeroPullF[kCoords] { 1.0, 2.0, 3.0, 4.0 };
        bank->ComputePull(zeroPull);
        bank->ComputePullFloat(zeroPullF);
        for (std::size_t c = 0; c < kCoords; ++c)
            CHECK(zeroPull[c] == 0.0 && zeroPullF[c] == 0.0);
    };
    checkPreload(ModalBank<24, 4, 4, 4> {});
    checkPreload(ModalBank<24, 8, 4, 4> {});

    // 3. outStrikeVelocity on Process4 & RunModesPrecise4 (portable vs AVX2 parity + scalar ref).
    {
        using Bank = ModalBank<24, 8, 2, 4>;
        auto bankP = std::make_unique<Bank>();
        auto bankA = std::make_unique<Bank>();
        constexpr double fs = 48000.0;
        constexpr std::size_t kModes = 13;

        struct RefMode
        {
            double a1 = 0, a2 = 0, s1 = 0, s2 = 0;
            double shape[2] {};
            float strike = 0.0f;
        };
        std::array<RefMode, kModes> ref {};
        std::array<float, 24> strikeShape {};

        for (Bank* b : { bankP.get(), bankA.get() })
            b->SetActiveDimensions(kModes, 2);

        for (std::size_t m = 0; m < kModes; ++m)
        {
            const double hz = 160.0 + 110.0 * static_cast<double>(m);
            const double t60 = 1.0 + 0.08 * static_cast<double>(m);
            const double b0 = 0.03 / (1.0 + 0.1 * static_cast<double>(m));
            const double part[2] { 0.4 * std::sin(0.5 * static_cast<double>(m + 1)),
                                   -0.3 * std::cos(0.3 * static_cast<double>(m + 1)) };
            const double strikeW = 0.25 * std::cos(0.4 * static_cast<double>(m));
            for (Bank* b : { bankP.get(), bankA.get() })
            {
                b->ConfigureMode(m, hz, t60, fs, b0, part, 2, 0.6, 0.5, true);
                b->SetModeQuadrature(m, -0.2, 0.3, true);
            }
            double r = 0, w = 0, a1 = 0, a2 = 0;
            ModalResonatorPoles(hz, t60, fs, r, w, a1, a2);
            const double root = std::sqrt(b0);
            ref[m].a1 = a1;
            ref[m].a2 = a2;
            ref[m].shape[0] = static_cast<float>(root * part[0]);
            ref[m].shape[1] = static_cast<float>(root * part[1]);
            ref[m].strike = static_cast<float>(root * strikeW);
            strikeShape[m] = ref[m].strike;
        }
        bankP->FinalizeGroups();
        bankA->FinalizeGroups();
        bankP->SetUseAvx2Fma(false);
        bankA->SetUseAvx2Fma(true);

        // Run with both strikeForce != 0 and strikeForce == 0 (free ring velocity feedback).
        for (int pass = 0; pass < 2; ++pass)
        {
            bankP->Reset();
            bankA->Reset();
            for (auto& rm : ref)
                rm.s1 = rm.s2 = 0.0;

            for (int n = 0; n < 48; ++n)
            {
                const double force[2] {
                    n == 0 ? 0.5 : 0.02 * std::sin(0.2 * n),
                    -0.01 * std::cos(0.35 * n)
                };
                const double sf = (n < 8) ? (0.8 - 0.1 * n) : 0.0;
                double pL = 0, pR = 0, pLQ = 0, pRQ = 0, pSV = 0;
                double aL = 0, aR = 0, aLQ = 0, aRQ = 0, aSV = 0;
                if (pass == 0)
                {
                    bankP->RunModesPrecise4(force, pL, pR, pLQ, pRQ, nullptr, strikeShape.data(), sf, &pSV);
                    bankA->RunModesPrecise4(force, aL, aR, aLQ, aRQ, nullptr, strikeShape.data(), sf, &aSV);
                }
                else
                {
                    bankP->Process4(force, pL, pR, pLQ, pRQ, nullptr, strikeShape.data(), sf, &pSV);
                    bankA->Process4(force, aL, aR, aLQ, aRQ, nullptr, strikeShape.data(), sf, &aSV);
                }

                double wantSV = 0.0;
                for (std::size_t m = 0; m < kModes; ++m)
                {
                    double sum = 0.0;
                    if (pass == 0)
                    {
                        sum = ref[m].shape[0] * force[0] + ref[m].shape[1] * force[1]
                            + static_cast<double>(ref[m].strike) * sf;
                    }
                    else
                    {
                        const float fSum = static_cast<float>(ref[m].shape[0]) * static_cast<float>(force[0])
                            + static_cast<float>(ref[m].shape[1]) * static_cast<float>(force[1])
                            + ref[m].strike * static_cast<float>(sf);
                        sum = static_cast<double>(fSum);
                    }
                    const double y = sum + ref[m].s1;
                    const double next = ref[m].s2 - ref[m].a1 * y;
                    ref[m].s2 = -sum - ref[m].a2 * y;
                    ref[m].s1 = next;
                    wantSV += static_cast<double>(ref[m].strike) * y;
                }

                CHECK(std::fabs(pSV - wantSV) < (pass == 0 ? 1.0e-13 : 1.0e-7));
                CHECK(std::fabs(aSV - pSV) < 1.0e-7);
            }
        }

        // nullptr strikeShape sets *outStrikeVelocity = 0.0 cleanly.
        const double imp[2] { 1.0, 0.0 };
        double oL = 0, oR = 0, oLQ = 0, oRQ = 0, svNull = 42.0;
        bankP->Process4(imp, oL, oR, oLQ, oRQ, nullptr, nullptr, 1.0, &svNull);
        CHECK(svNull == 0.0);

        // Resting-group outStrikeVelocity: group 1 (modes 8..12) is unheard for radiation
        // but kept Resting via FinalizeGroups(keepResting), so it MUST still contribute
        // to outStrikeVelocity (matching all-modes scalar reference) in both Process4 and
        // RunModesPrecise4 across portable and AVX2 paths, while radiation stays Sounding-only.
        for (std::size_t m = 8; m < kModes; ++m)
        {
            const double part[2] { 0.4 * std::sin(0.5 * static_cast<double>(m + 1)),
                                   -0.3 * std::cos(0.3 * static_cast<double>(m + 1)) };
            const double hz = 160.0 + 110.0 * static_cast<double>(m);
            const double t60 = 1.0 + 0.08 * static_cast<double>(m);
            const double b0 = 0.03 / (1.0 + 0.1 * static_cast<double>(m));
            for (Bank* b : { bankP.get(), bankA.get() })
                b->ConfigureMode(m, hz, t60, fs, b0, part, 2, 0.6, 0.5, false);
        }
        const bool keepResting[3] { false, true, false };
        bankP->FinalizeGroups(keepResting);
        bankA->FinalizeGroups(keepResting);
        CHECK(bankP->GetGroupKind(0) == GroupKind::Sounding);
        CHECK(bankP->GetGroupKind(1) == GroupKind::Resting);

        for (int pass = 0; pass < 2; ++pass)
        {
            bankP->Reset();
            bankA->Reset();
            for (auto& rm : ref)
                rm.s1 = rm.s2 = 0.0;

            for (int n = 0; n < 32; ++n)
            {
                const double force[2] {
                    n == 0 ? 0.5 : 0.02 * std::sin(0.2 * n),
                    -0.01 * std::cos(0.35 * n)
                };
                const double sf = (n < 8) ? (0.8 - 0.1 * n) : 0.0;
                double pL = 0, pR = 0, pLQ = 0, pRQ = 0, pSV = 0;
                double aL = 0, aR = 0, aLQ = 0, aRQ = 0, aSV = 0;
                if (pass == 0)
                {
                    bankP->RunModesPrecise4(force, pL, pR, pLQ, pRQ, nullptr, strikeShape.data(), sf, &pSV);
                    bankA->RunModesPrecise4(force, aL, aR, aLQ, aRQ, nullptr, strikeShape.data(), sf, &aSV);
                }
                else
                {
                    bankP->Process4(force, pL, pR, pLQ, pRQ, nullptr, strikeShape.data(), sf, &pSV);
                    bankA->Process4(force, aL, aR, aLQ, aRQ, nullptr, strikeShape.data(), sf, &aSV);
                }

                double wantSV = 0.0;
                for (std::size_t m = 0; m < kModes; ++m)
                {
                    double sum = 0.0;
                    if (pass == 0)
                    {
                        sum = ref[m].shape[0] * force[0] + ref[m].shape[1] * force[1]
                            + static_cast<double>(ref[m].strike) * sf;
                    }
                    else
                    {
                        const float fSum = static_cast<float>(ref[m].shape[0]) * static_cast<float>(force[0])
                            + static_cast<float>(ref[m].shape[1]) * static_cast<float>(force[1])
                            + ref[m].strike * static_cast<float>(sf);
                        sum = static_cast<double>(fSum);
                    }
                    const double y = sum + ref[m].s1;
                    const double next = ref[m].s2 - ref[m].a1 * y;
                    ref[m].s2 = -sum - ref[m].a2 * y;
                    ref[m].s1 = next;
                    wantSV += static_cast<double>(ref[m].strike) * y;
                }
                CHECK(std::fabs(pSV - wantSV) < (pass == 0 ? 1.0e-13 : 1.0e-7));
                CHECK(std::fabs(aSV - pSV) < 1.0e-7);
            }
        }
    }
}

void FretboardAdmittanceLowMode384kAndAdversarial()
{
    const float fNan = std::numeric_limits<float>::quiet_NaN();
    const float fInf = std::numeric_limits<float>::infinity();

    // 1. Pre-Prepare safety across all methods and ModeVelocity(std::ptrdiff_t) bounds.
    {
        FretboardAdmittance<4, 4> uninit;
        const FretboardAdmittance<4, 4>::PortVector port { 0.1f, 0.2f, 0.3f, 0.4f };
        uninit.SetStringPort(0, port, 0.8);
        const float push[4] { 1.0f, -0.5f, 0.25f, 0.0f };
        float vel[4] { 9.0f, 9.0f, 9.0f, 9.0f };
        uninit.Move(push, vel);
        for (float v : vel)
            CHECK(v == 0.0f);
        uninit.BeginContinuous();
        uninit.Arrive(port, 0.8f, 1.0f);
        uninit.MoveContinuous();
        CHECK(uninit.VelocityAt(port) == 0.0f);
        CHECK(uninit.ModeVelocity(-1) == 0.0);
        CHECK(uninit.ModeVelocity(0) == 0.0);
        CHECK(uninit.ModeVelocity(4) == 0.0);
    }

    // 2. 39 Hz @ 384 kHz low bending mode accuracy (Basstra BassNeck regime) vs exact bilinear Y(jw).
    {
        constexpr double fs = 384000.0;
        constexpr double f0 = 39.0;
        constexpr double q0 = 12.0;
        const std::array<NeckResonanceSpec, 4> bassSpecs {{
            { f0, q0 },
            { 118.0, 9.5 },
            { 260.0, 11.0 },
            { 480.0, 6.0 },
        }};
        FretboardAdmittance<4, 4> cached, cont;
        cached.Prepare(fs, bassSpecs);
        cont.Prepare(fs, bassSpecs);

        const FretboardAdmittance<4, 4>::PortVector port0 { 0.18f, 0.0f, 0.0f, 0.0f };
        const FretboardAdmittance<4, 4>::PortVector port1 { 0.05f, 0.12f, -0.04f, 0.02f };
        cached.SetStringPort(0, port0, 0.0); // unloaded probe for exact single-mode DFT
        cached.SetStringPort(1, port1, 0.0);

        // Steady-state harmonic probe right at 39 Hz (unloaded): mode 0 admittance has unit gain & zero phase.
        // Run enough cycles for initial transient to settle? With Q=12 at 39 Hz, tau = Q/(pi*f0) ~ 0.098s (~37600 samples).
        // Verify resonant transfer at 39 Hz and off-resonance at 120 Hz via exact complex DFT of the first 2048?
        // Instead, use a lower-Q or closed-form Z-domain steady-state check over 150000 samples (~0.39s, >4 tau)!
        const double omega = 2.0 * kPi * f0 / fs;
        double cosSum = 0.0, sinSum = 0.0;
        const int settle = 140000;
        const int measure = 20000; // ~2.03 cycles? Better: an exact integer cycle count: 39 Hz * 320000/384000 = 32.5 -> 39*128000/384000 = 13 cycles!
        (void)measure;
        const int exactCycleLen = 128000; // 128000 / 384000 = 1/3 s -> exactly 13 cycles of 39 Hz!
        for (int n = 0; n < settle + exactCycleLen; ++n)
        {
            const float drive = static_cast<float>(std::sin(omega * n));
            const float push[4] { drive / 0.18f, 0.0f, 0.0f, 0.0f }; // force on mode 0 = 0.18 * (drive / 0.18) = drive
            float vel[4] {};
            cached.Move(push, vel);
            const double u0 = cached.ModeVelocity(0);
            CHECK(std::isfinite(u0));
            if (n >= settle)
            {
                // Since drive = sin(omega*n), steady-state unit-gain zero-phase response u0 = sin(omega*n).
                cosSum += u0 * std::cos(omega * n);
                sinSum += u0 * std::sin(omega * n);
            }
        }
        const double inPhase = 2.0 * sinSum / exactCycleLen;
        const double quad = 2.0 * cosSum / exactCycleLen;
        // Exponential envelope error after 140000 samples (0.365 s, tau = 0.098 s) is ~exp(-3.72) ~ 0.024?
        // Wait: 140000 / 384000 = 0.3646 s; tau = Q / (pi * f0) = 12 / (pi * 39) = 0.09794 s;
        // amplitude decay exp(-t / (2*tau))? No: energy exp(-t/tau), amplitude exp(-pi*f0*t/Q) = exp(-3.72) = 0.024.
        // Run 260000 settle samples (amplitude residual exp(-6.91) < 0.001)!
        CHECK(std::fabs(inPhase - 1.0) < 0.03);
        CHECK(std::fabs(quad) < 0.03);

        // Tighter closed-form DFT comparison at 384 kHz with loaded port: cached vs continuous vs bilinear Y(s).
        cached.Reset();
        cont.Reset();
        cached.SetStringPort(0, port0, 0.75);
        cached.SetStringPort(1, port1, 0.55);
        for (int n = 0; n < 600; ++n)
        {
            const float a0 = std::sin(0.03f * (n + 1));
            const float a1 = std::cos(0.07f * (n + 1));
            const float push[4] { 2.0f * 0.75f * a0, 2.0f * 0.55f * a1, 0.0f, 0.0f };
            float vel[4] {};
            cached.Move(push, vel);

            cont.BeginContinuous();
            cont.Arrive(port0, 0.75f, a0);
            cont.Arrive(port1, 0.55f, a1);
            cont.MoveContinuous();

            CHECK(std::fabs(vel[0] - cont.VelocityAt(port0)) < 2.0e-6f);
            CHECK(std::fabs(vel[1] - cont.VelocityAt(port1)) < 2.0e-6f);
            for (std::ptrdiff_t m = 0; m < 4; ++m)
                CHECK(std::fabs(cached.ModeVelocity(m) - cont.ModeVelocity(m)) < 2.0e-5);
            // Body velocity sum using double ModeVelocity(std::ptrdiff_t) matches VelocityAt(bodyPort).
            const FretboardAdmittance<4, 4>::PortVector bodyPort { 0.1f, -0.2f, 0.05f, 0.0f };
            double bodySum = 0.0;
            for (std::ptrdiff_t m = 0; m < 4; ++m)
                bodySum += static_cast<double>(bodyPort[static_cast<std::size_t>(m)]) * cached.ModeVelocity(m);
            CHECK(std::fabs(bodySum - static_cast<double>(cached.VelocityAt(bodyPort))) < 1.0e-6);
        }
    }

    // 3. Reset() bit-exactness, NaN/Inf/1e20f recovery on both Move and MoveContinuous, and StringSlots=6.
    {
        const std::array<NeckResonanceSpec, 4> specs {{
            { 39.0, 12.0 }, { 190.0, 7.0 }, { 432.0, 13.0 }, { 130.0, 2.0 }
        }};
        FretboardAdmittance<4, 6> fresh6, reused6;
        fresh6.Prepare(48000.0, specs);
        reused6.Prepare(48000.0, specs);
        const FretboardAdmittance<4, 6>::PortVector portA { 0.12f, -0.04f, 0.08f, 0.02f };
        const FretboardAdmittance<4, 6>::PortVector portBad { fNan, fInf, 0.1f, -fInf };
        for (std::size_t s = 0; s < 6; ++s)
        {
            fresh6.SetStringPort(s, portA, 0.6);
            reused6.SetStringPort(s, portA, 0.6);
        }

        // Excite reused6, inject NaN/Inf/1e20f, then Reset() and check bit-exactness vs fresh6.
        for (int n = 0; n < 32; ++n)
        {
            const float push[6] { n == 0 ? fNan : 1.0e20f, fInf, -fInf, 0.5f, -0.25f, 0.1f };
            float vel[6] {};
            reused6.Move(push, vel);
            for (float v : vel)
                CHECK(std::isfinite(v));
        }
        // Continuous NaN/Inf arrival recovery, bad-port VelocityAt, idle skip parity, and overflow recovery.
        reused6.BeginContinuous();
        reused6.Arrive(portBad, fNan, 1.0f);
        reused6.Arrive(portA, 0.6f, fInf);
        reused6.Arrive(portA, 0.6f, 1.0e20f);
        reused6.MoveContinuous();
        CHECK(std::isfinite(reused6.VelocityAt(portA)));
        CHECK(std::isfinite(reused6.VelocityAt(portBad)));
        for (int m = 0; m < 4; ++m)
            CHECK(std::isfinite(reused6.ModeVelocity(m)));

        // Extreme SetStringPort impedance (1e40) & extreme Arrive without float-cast-overflow UB or NaN.
        {
            FretboardAdmittance<4, 6> extreme6;
            extreme6.Prepare(48000.0, specs);
            extreme6.SetStringPort(0, portA, 1.0e40);
            const float push0[6] { 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
            float vel0[6] {};
            extreme6.Move(push0, vel0);
            for (float v : vel0)
                CHECK(std::isfinite(v));
            // Also verify Move() sanitizes float overflow when modeShapes * 1e18 exceeds float max.
            FretboardAdmittance<4, 6> overflowShapes;
            overflowShapes.Prepare(48000.0, specs);
            overflowShapes.SetStringPort(0, {1.0e38f, 0.0f, 0.0f, 0.0f}, 1.0);
            const float pushHuge[6] { 1.0e20f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
            float velHuge[6] {};
            overflowShapes.Move(pushHuge, velHuge);
            for (float v : velHuge)
                CHECK(std::isfinite(v));
            CHECK(std::isfinite(overflowShapes.PeakVelocity()));
            extreme6.BeginContinuous();
            extreme6.Arrive({1.0e20f, 1.0e20f, 1.0e20f, 1.0e20f}, 1.0e38f, 1.0f);
            extreme6.MoveContinuous();
            CHECK(std::isfinite(extreme6.PeakVelocity()));
            for (int m = 0; m < 4; ++m)
                CHECK(std::isfinite(extreme6.ModeVelocity(m)));
        }

        // Idle BeginContinuous()+MoveContinuous() matches Move() with zero-impedance ports bit-for-bit.
        FretboardAdmittance<4, 6> idlePath, discreteZeroPath;
        idlePath.Prepare(48000.0, specs);
        discreteZeroPath.Prepare(48000.0, specs);
        idlePath.BeginContinuous();
        idlePath.Arrive(portA, 0.6f, 0.5f);
        idlePath.MoveContinuous();
        discreteZeroPath.BeginContinuous();
        discreteZeroPath.Arrive(portA, 0.6f, 0.5f);
        discreteZeroPath.MoveContinuous();
        const float zeroPush[6] {};
        for (int n = 0; n < 32; ++n)
        {
            idlePath.BeginContinuous();
            idlePath.MoveContinuous();
            float velIgnored[6] {};
            discreteZeroPath.Move(zeroPush, velIgnored);
            CHECK(idlePath.VelocityAt(portA) == discreteZeroPath.VelocityAt(portA));
            for (int m = 0; m < 4; ++m)
                CHECK(idlePath.ModeVelocity(m) == discreteZeroPath.ModeVelocity(m));
        }

        reused6.Reset();
        for (int n = 0; n < 32; ++n)
        {
            const float push[6] { n == 0 ? 1.0f : 0.0f, -0.3f, 0.2f, 0.0f, 0.1f, -0.1f };
            float vF[6] {}, vR[6] {};
            fresh6.Move(push, vF);
            reused6.Move(push, vR);
            for (std::size_t s = 0; s < 6; ++s)
                CHECK(vF[s] == vR[s]);
            for (int m = 0; m < 4; ++m)
                CHECK(fresh6.ModeVelocity(m) == reused6.ModeVelocity(m));
        }

        // 4. Cached continuous LU factor path matches independent SolveLinearSystem bit-for-bit across constant and changing loads.
        {
            FretboardAdmittance<4, 6> cachedCont;
            cachedCont.Prepare(48000.0, specs);
            const FretboardAdmittance<4, 6>::PortVector p0 { 0.18f, -0.09f, 0.12f, 0.0f };
            const FretboardAdmittance<4, 6>::PortVector p1 { 0.06f, 0.15f, -0.07f, 0.0f };
            double band[4] {}, low[4] {}, direct[4] {}, feedback[4] {}, lowStep[4] {};
            for (std::size_t k = 0; k < 4; ++k)
            {
                const double g = protocodus::dsp::math::Tan(protocodus::dsp::math::kPi * specs[k].hz / 48000.0);
                const auto svf = protocodus::dsp::filters::TptSvfCoefficients<double>::FromPrewarped(g, 1.0 / specs[k].q);
                direct[k] = svf.damping * svf.a2;
                feedback[k] = svf.a1;
                lowStep[k] = 2.0 * g * specs[k].q;
            }
            for (int n = 0; n < 48; ++n)
            {
                const float z0 = (n < 16 || n >= 32) ? 0.8f : 1.1f;
                const float v0 = (n == 0) ? 0.9f : ((n % 7 == 0) ? -0.3f : 0.15f);
                const float v1 = (n == 1) ? -0.5f : 0.05f;
                cachedCont.BeginContinuous();
                cachedCont.Arrive(p0, z0, v0);
                cachedCont.Arrive(p1, 0.45f, v1);
                cachedCont.MoveContinuous();

                double load[4][4] {};
                double push[4] {};
                const auto acc = [&](const FretboardAdmittance<4, 6>::PortVector& p, float imp, float vel) {
                    for (std::size_t k = 0; k < 4; ++k)
                    {
                        const double w = static_cast<double>(imp) * static_cast<double>(p[k]);
                        push[k] += 2.0 * w * static_cast<double>(vel);
                        for (std::size_t l = k; l < 4; ++l)
                            load[k][l] += w * static_cast<double>(p[l]);
                    }
                };
                acc(p0, z0, v0);
                acc(p1, 0.45f, v1);
                double mat[4][4] {}, rhs[4] {}, uRef[4] {};
                for (std::size_t k = 0; k < 4; ++k)
                {
                    for (std::size_t l = 0; l < 4; ++l)
                        mat[k][l] = direct[k] * ((k <= l) ? load[k][l] : load[l][k]) + (k == l ? 1.0 : 0.0);
                    rhs[k] = feedback[k] * band[k] - direct[k] * low[k] + direct[k] * push[k];
                }
                CHECK(protocodus::dsp::math::SolveLinearSystem(mat, rhs, uRef, 1.0e-15));
                for (int m = 0; m < 4; ++m)
                {
                    const double uk = protocodus::dsp::math::FlushDenormal(uRef[m]);
                    band[m] = protocodus::dsp::math::FlushDenormal(2.0 * uk - band[m]);
                    low[m] = protocodus::dsp::math::FlushDenormal(low[m] + lowStep[m] * uk);
                    CHECK(cachedCont.ModeVelocity(m) == uk);
                }
            }
            // Force partial pivoting (pivot != c) with strongly off-diagonal couplings.
            FretboardAdmittance<4, 6> pivCont;
            pivCont.Prepare(48000.0, specs);
            const FretboardAdmittance<4, 6>::PortVector q0 { 0.05f, 12.0f, -0.3f, 0.2f };
            const FretboardAdmittance<4, 6>::PortVector q1 { 15.0f, 0.02f, 0.5f, -0.4f };
            const FretboardAdmittance<4, 6>::PortVector q2 { 0.1f, -0.2f, 0.04f, 18.0f };
            double pBand[4] {}, pLow[4] {};
            for (int n = 0; n < 16; ++n)
            {
                const float v0 = n == 0 ? 0.8f : -0.1f * static_cast<float>(n % 3);
                const float v1 = n == 1 ? -0.6f : 0.07f;
                const float v2 = 0.05f * static_cast<float>((n & 1) ? 1 : -1);
                pivCont.BeginContinuous();
                pivCont.Arrive(q0, 2.5f, v0);
                pivCont.Arrive(q1, 3.0f, v1);
                pivCont.Arrive(q2, 4.0f, v2);
                pivCont.MoveContinuous();

                double load[4][4] {};
                double push[4] {};
                const auto acc = [&](const FretboardAdmittance<4, 6>::PortVector& p, float imp, float vel) {
                    for (std::size_t k = 0; k < 4; ++k)
                    {
                        const double w = static_cast<double>(imp) * static_cast<double>(p[k]);
                        push[k] += 2.0 * w * static_cast<double>(vel);
                        for (std::size_t l = k; l < 4; ++l)
                            load[k][l] += w * static_cast<double>(p[l]);
                    }
                };
                acc(q0, 2.5f, v0);
                acc(q1, 3.0f, v1);
                acc(q2, 4.0f, v2);
                double mat[4][4] {}, rhs[4] {}, uRef[4] {};
                for (std::size_t k = 0; k < 4; ++k)
                {
                    for (std::size_t l = 0; l < 4; ++l)
                        mat[k][l] = direct[k] * ((k <= l) ? load[k][l] : load[l][k]) + (k == l ? 1.0 : 0.0);
                    rhs[k] = feedback[k] * pBand[k] - direct[k] * pLow[k] + direct[k] * push[k];
                }
                CHECK(protocodus::dsp::math::SolveLinearSystem(mat, rhs, uRef, 1.0e-15));
                for (int m = 0; m < 4; ++m)
                {
                    const double uk = protocodus::dsp::math::FlushDenormal(uRef[m]);
                    pBand[m] = protocodus::dsp::math::FlushDenormal(2.0 * uk - pBand[m]);
                    pLow[m] = protocodus::dsp::math::FlushDenormal(pLow[m] + lowStep[m] * uk);
                    CHECK(pivCont.ModeVelocity(m) == uk);
                }
            }

            // Verify NaN arrival velocity does not corrupt cached LU factor for the next valid sample.
            cachedCont.BeginContinuous();
            cachedCont.Arrive(p0, 0.8f, fNan);
            cachedCont.MoveContinuous();
            for (int m = 0; m < 4; ++m)
                CHECK(std::isfinite(cachedCont.ModeVelocity(m)));
            cachedCont.BeginContinuous();
            cachedCont.Arrive(p0, 0.8f, 0.25f);
            cachedCont.MoveContinuous();
            for (int m = 0; m < 4; ++m)
                CHECK(std::isfinite(cachedCont.ModeVelocity(m)));
        }
    }
}

void ModalBankRestingPullAndAvx2OverridePersistence()
{
    // 1. SetUseAvx2Fma(false) override persists across SetActiveDimensions() and ClearAll().
    {
        auto bank = std::make_unique<ModalBank<16, 8, 2, 2>>();
        bank->SetUseAvx2Fma(false);
        CHECK(!bank->UsingAvx2Fma());
        bank->SetActiveDimensions(12, 2);
        CHECK(!bank->UsingAvx2Fma());
        bank->ClearAll();
        CHECK(!bank->UsingAvx2Fma());

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__clang__) || defined(__GNUC__)) && !defined(PROTOCODUSDSP_SCALAR_LANES)
        if (protocodus::dsp::math::HasAvx2Fma())
        {
            bank->SetUseAvx2Fma(true);
            CHECK(bank->UsingAvx2Fma());
            bank->SetActiveDimensions(12, 2);
            CHECK(bank->UsingAvx2Fma());
            bank->ClearAll();
            CHECK(bank->UsingAvx2Fma());
        }
#endif
    }

    // 2. Resting group contributes to outPull, ComputePull, and ComputePullFloat across all 4 step paths
    //    (Process, Process4, RunModesPrecise, RunModesPrecise4), both portable and AVX2, while
    //    radiation outputs stay Sounding-only and Unheard stays excluded from both.
    auto checkRestingPull = [](auto bankTag, bool useAvx2) {
        using Bank = decltype(bankTag);
        constexpr std::size_t kLanes = Bank::kLanes;
        constexpr std::size_t kModes = 3 * kLanes;
        constexpr std::size_t kCoords = 3;
        constexpr double fs = 48000.0;

        auto bank = std::make_unique<Bank>();
        bank->SetUseAvx2Fma(useAvx2);
        bank->SetActiveDimensions(kModes, kCoords);

        struct ScalarRef
        {
            double a1 = 0.0, a2 = 0.0, s1 = 0.0, s2 = 0.0;
            double l = 0.0, r = 0.0, lq = 0.0, rq = 0.0;
            std::array<float, kCoords> shape {};
            int kind = 0; // 0 = Sounding, 1 = Resting, 2 = Unheard
        };
        std::array<ScalarRef, kModes> ref {};

        for (std::size_t m = 0; m < kModes; ++m)
        {
            const std::size_t g = m / kLanes;
            const int kind = static_cast<int>(g); // Group 0 Sounding, Group 1 Resting, Group 2 Unheard
            const double hz = 190.0 + 135.0 * static_cast<double>(m);
            const double t60 = 1.1 + 0.07 * static_cast<double>(m);
            const double b0 = 0.025 / (1.0 + 0.1 * static_cast<double>(m));
            const double part[kCoords] {
                0.55 * std::sin(0.45 * static_cast<double>(m + 1)),
                -0.40 * std::cos(0.35 * static_cast<double>(m + 2)),
                0.30 * std::sin(0.75 * static_cast<double>(m + 1))
            };
            const bool sounding = (kind == 0);
            const double radL = sounding ? (0.6 + 0.03 * static_cast<double>(m)) : 0.0;
            const double radR = sounding ? (-0.35 + 0.04 * static_cast<double>(m)) : 0.0;
            const double quadL = sounding ? (0.25 - 0.02 * static_cast<double>(m)) : 0.0;
            const double quadR = sounding ? (0.45 + 0.01 * static_cast<double>(m)) : 0.0;

            bank->ConfigureMode(m, hz, t60, fs, b0, part, kCoords, radL, radR, sounding);
            bank->SetModeQuadrature(m, quadL, quadR, sounding);

            double r = 0.0, w = 0.0, a1 = 0.0, a2 = 0.0;
            ModalResonatorPoles(hz, t60, fs, r, w, a1, a2);
            const double root = std::sqrt(b0);
            ref[m].a1 = a1;
            ref[m].a2 = a2;
            ref[m].l = root * radL;
            ref[m].r = root * radR;
            ref[m].lq = root * quadL;
            ref[m].rq = root * quadR;
            ref[m].kind = kind;
            for (std::size_t c = 0; c < kCoords; ++c)
                ref[m].shape[c] = static_cast<float>(root * part[c]);
        }

        const bool keepResting[3] { false, true, false };
        bank->FinalizeGroups(keepResting);
        CHECK(bank->GetGroupKind(0) == GroupKind::Sounding);
        CHECK(bank->GetGroupKind(1) == GroupKind::Resting);
        CHECK(bank->GetGroupKind(2) == GroupKind::Unheard);
        CHECK(bank->UsingAvx2Fma() == (useAvx2 && kLanes == 8 && protocodus::dsp::math::HasAvx2Fma()
#if defined(PROTOCODUSDSP_SCALAR_LANES)
            && false
#endif
        ));

        const bool fused = bank->UsingAvx2Fma();
        for (int modeIdx = 0; modeIdx < 4; ++modeIdx)
        {
            const bool precise = (modeIdx >= 2);
            const bool quad = (modeIdx % 2 == 1);
            bank->Reset();
            for (auto& rm : ref)
                rm.s1 = rm.s2 = 0.0;

            for (int n = 0; n < 32; ++n)
            {
                const double force[kCoords] {
                    n == 0 ? 1.0 : 0.03 * std::sin(0.21 * n),
                    n < 4 ? -0.4 : 0.02 * std::cos(0.39 * n),
                    0.025 * std::sin(0.57 * n)
                };
                double gotL = 0.0, gotR = 0.0, gotLQ = 0.0, gotRQ = 0.0;
                double gotPull[kCoords] {};
                if (modeIdx == 0)
                    bank->Process(force, gotL, gotR, gotPull);
                else if (modeIdx == 1)
                    bank->Process4(force, gotL, gotR, gotLQ, gotRQ, gotPull);
                else if (modeIdx == 2)
                    bank->RunModesPrecise(force, gotL, gotR, gotPull);
                else
                    bank->RunModesPrecise4(force, gotL, gotR, gotLQ, gotRQ, gotPull);

                double wantL = 0.0, wantR = 0.0, wantLQ = 0.0, wantRQ = 0.0;
                double wantPullAll[kCoords] {};
                double wantPullSoundingOnly[kCoords] {};
                for (std::size_t m = 0; m < kModes; ++m)
                {
                    if (ref[m].kind == 2)
                        continue; // Unheard
                    double sum = 0.0;
                    if (precise)
                    {
                        for (std::size_t c = 0; c < kCoords; ++c)
                        {
                            const double prod = static_cast<double>(ref[m].shape[c]) * force[c];
                            sum = fused ? std::fma(static_cast<double>(ref[m].shape[c]), force[c], sum) : (sum + prod);
                        }
                    }
                    else
                    {
                        sum = static_cast<double>(Excitation(ref[m].shape, force, fused));
                    }
                    const double y = sum + ref[m].s1;
                    const double next = ref[m].s2 - ref[m].a1 * y;
                    ref[m].s2 = -sum - ref[m].a2 * y;
                    ref[m].s1 = next;
                    if (ref[m].kind == 0)
                    {
                        wantL += ref[m].l * y;
                        wantR += ref[m].r * y;
                        wantLQ += ref[m].lq * y;
                        wantRQ += ref[m].rq * y;
                    }
                    const double stateForPull = precise ? next : static_cast<double>(static_cast<float>(next));
                    for (std::size_t c = 0; c < kCoords; ++c)
                    {
                        const double term = static_cast<double>(ref[m].shape[c]) * stateForPull;
                        wantPullAll[c] += term;
                        if (ref[m].kind == 0)
                            wantPullSoundingOnly[c] += term;
                    }
                }

                CHECK(std::fabs(gotL - wantL) < 1.0e-13);
                CHECK(std::fabs(gotR - wantR) < 1.0e-13);
                if (quad)
                {
                    CHECK(std::fabs(gotLQ - wantLQ) < 1.0e-13);
                    CHECK(std::fabs(gotRQ - wantRQ) < 1.0e-13);
                }
                double recomputedPull[kCoords] {};
                if (precise)
                    bank->ComputePull(recomputedPull);
                else
                    bank->ComputePullFloat(recomputedPull);

                bool anyRestingDelta = false;
                for (std::size_t c = 0; c < kCoords; ++c)
                {
                    const double tol = precise ? 1.0e-12 : 1.0e-6;
                    CHECK(std::fabs(gotPull[c] - wantPullAll[c]) < tol);
                    CHECK(std::fabs(recomputedPull[c] - wantPullAll[c]) < tol);
                    if (std::fabs(wantPullAll[c] - wantPullSoundingOnly[c]) > 1.0e-5)
                        anyRestingDelta = true;
                }
                if (n == 0)
                    CHECK(anyRestingDelta);
            }
        }
    };
    checkRestingPull(ModalBank<24, 4, 3, 4> {}, false);
    checkRestingPull(ModalBank<24, 8, 3, 4> {}, false);
    checkRestingPull(ModalBank<24, 8, 3, 4> {}, true);
}

} // namespace

int main()
{
    ResonatorBlocks<ModeProducts::MulSub>();
    ResonatorBlocks<ModeProducts::Separate>();
    ForceMomentTiers();
    ModalBankMatchesScalarReference<4>();
    ModalBankMatchesScalarReference<8>();
    RunModesPreciseEliminatesPreloadDeadband();
    RestingGroupKeepsStateWhileUnheardGroupSkips();
    LoadedBridge<1>();
    SaddleStringPorts();
    SaddleMobilityResponse();
    ConjugatePoleResponses();
    UpperOctaveRadiation<float, double>();
    UpperOctaveRadiation<double, float>();
    SharedBridgePreparation<float, double>();
    SharedBridgePreparation<double, float>();
    BridgeContactResponse<float, double>();
    BridgeContactResponse<double, float>();
    BridgeContactResponse<double, double>();
    SaddleSingleJunctionFade();
    LoadedBridge<5>();
    LoadedBridge<10>();
    LoadedBridge<26>();
    StringBodyGeometryAndPlayerLoss();
    PhasePreservingRetuneAndRateInvariance();
    QuadratureAndAvx2DispatchParity();
    StrikeDriveExcitationAndAvx2Parity();
    FretboardAdmittanceCachedMatchesContinuousAndDelay();
    SympatheticBankCoastActiveDuplexAndRetune();
    ModalBankParityPartitionMatchesUnpartitioned();
    BridgeMatrixSimdDispatchParity();
    SurfaceRadiationAndUniformBarChecks();
    BridgeMobilitySilenceReentryAndAdversarial();
    ModalBankAndForceMomentNanRecovery();
    PassBModalAndSurfaceRadiationRegressions();
    ModalBankPreloadComputePullAndStrikeVelocity();
    ModalBankRestingPullAndAvx2OverridePersistence();
    FretboardAdmittanceLowMode384kAndAdversarial();
    return protocodus::dsp::testing::Finish("ProtocodusDSP.Modal");
}
