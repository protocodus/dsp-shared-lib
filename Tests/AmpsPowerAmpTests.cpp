// ProtocodusDSP.AmpsPowerAmp: Hot Rod Deluxe, British50, and California100
// power amps against the schematic readings, output test, resting into a
// speaker, and FastImplicit / FullCircuit mode switching.

#include "AmpsTestHelpers.h"

using namespace protocodus::dsp;
using namespace protocodus::dsp::amps_testing;

namespace {

// ---- The Hot Rod Deluxe's power amp ------------------------------------
//
// Schematic 050397 rev B prints its voltages with no signal (B+, Z, Y, X
// and the inverter's tail at TP26), its AC readings with a 1 kHz sine and
// the controls at half (TP23 into the inverter, TP24 on its plate, TP27 on
// a power tube's plate, TP29 on the speaker), and its output test: 16.3 V
// into 8 ohms at 5% distortion with presence at its lowest. Note 4 lets
// every reading vary 20%.


struct HotRod
{
    tubes::TriodeModel inverterTube;
    tubes::PentodeModel powerTube;
    amps::PushPullAmp amp;

    explicit HotRod(const speakers::DriverParameters* driver = nullptr)
    {
        inverterTube.Prepare(tubes::k12AX7);
        powerTube.Prepare(tubes::k6L6GC);
        amp.Build(inverterTube, powerTube, amps::HotRodDeluxe(), driver, speakers::Cabinet {});
        amp.Prepare(kAmpRate, kPreampAmps);
    }
};


void PowerAmpIdlesAsDrawn()
{
    const auto rod = std::make_unique<HotRod>();
    const auto& amp = rod->amp;
    const double cathode = amp.PlateCurrent(0) + amp.ScreenCurrent(0);
    std::printf("Hot Rod Deluxe idle: %.2f mA a tube at %.2f V bias; B+ %.1f V (431), Z %.1f (430), Y %.1f (392), "
                "X %.1f (345), tail %.2f (37.2)\n",
                cathode * 1e3, amp.BiasVolts(), amp.BPlus(), amp.ScreenSupply(), amp.InverterSupply(),
                amp.PreampSupply(), amp.InverterTail());
    // The secant sets the bias for side A; side B, with its own plate
    // resistor upstream, idles at the same grid voltage and so the same
    // current, to the secant's precision.
    CHECK(std::fabs(cathode - 0.030) < 1e-9);
    CHECK(std::fabs(amp.PlateCurrent(1) + amp.ScreenCurrent(1) - 0.030) < 1e-9);
    // The bias pot's wiper reads -50 V "for reference only".
    CHECK(Near(amp.BiasVolts(), -50.0, kDrawnTolerance));
    // 290UX's no-load voltage is good to 2%, and the leakage the model
    // leaves out only lowers the real B+: within 3% of the drawn figure.
    CHECK(Near(amp.BPlus(), 431.0, 0.03));
    CHECK(Near(amp.ScreenSupply(), 430.0, kDrawnTolerance));
    CHECK(Near(amp.InverterSupply(), 392.0, kDrawnTolerance));
    CHECK(Near(amp.PreampSupply(), 345.0, kDrawnTolerance));
    CHECK(Near(amp.InverterTail(), 37.2, kDrawnTolerance));
}

// Fundamental amplitudes by correlation over whole periods, after the
// supply and the coupling capacitors have settled.
struct Tone
{
    double in, inverterPlate, powerPlate, speaker, distortion;
};

Tone PlayTone(amps::PushPullAmp& amp, double peak)
{
    amp.Settle();
    const int settle = static_cast<int>(0.3 * kAmpRate) / kAmpPeriod * kAmpPeriod, measured = 20 * kAmpPeriod;
    std::complex<double> in = 0.0, inverterPlate = 0.0, powerPlate = 0.0, speaker = 0.0;
    double sum = 0.0, squares = 0.0;
    for (int n = 0; n < settle + measured; ++n)
    {
        const double phase = 2.0 * kPi * n / kAmpPeriod;
        const double drive = peak * std::sin(phase);
        const double out = amp.Process(drive, kPreampAmps);
        if (n < settle)
            continue;
        const std::complex<double> turn = std::polar(1.0, -phase);
        in += drive * turn;
        inverterPlate += amp.InverterPlate(0) * turn;
        powerPlate += amp.PowerPlate(0) * turn;
        speaker += out * turn;
        sum += out;
        squares += out * out;
    }
    const auto rms = [&](std::complex<double> z) { return std::abs(z) * 2.0 / measured / std::sqrt(2.0); };
    const double mean = sum / measured, total = std::sqrt(squares / measured - mean * mean);
    const double fundamental = rms(speaker);
    return {rms(in), rms(inverterPlate), rms(powerPlate), fundamental,
            std::sqrt(std::fmax(total * total - fundamental * fundamental, 0.0)) / fundamental};
}

void PowerAmpGainsAsDrawn()
{
    const auto rod = std::make_unique<HotRod>();
    rod->amp.SetPresence(0.5);
    const Tone t = PlayTone(rod->amp, 0.744 * std::sqrt(2.0));
    std::printf("Hot Rod Deluxe at 1 kHz: %.3f V in (TP23 0.744) gives %.2f V on the inverter's plate (TP24 11.5), "
                "%.2f V on a power plate (TP27 66.5), %.3f V on the speaker (TP29 5.34)\n",
                t.in, t.inverterPlate, t.powerPlate, t.speaker);
    CHECK(Near(t.inverterPlate, 11.5, kDrawnTolerance));
    CHECK(Near(t.powerPlate, 66.5, kDrawnTolerance));
    CHECK(Near(t.speaker, 5.34, kDrawnTolerance));
}

// The output test: the drive raised in 5% steps until distortion reaches
// 5%, with presence at its lowest, into 8 ohms.
void PowerAmpMeetsItsOutputTest()
{
    const auto rod = std::make_unique<HotRod>();
    rod->amp.SetPresence(0.0);
    Tone t {};
    for (double peak = 2.0; peak < 20.0; peak *= 1.05)
    {
        t = PlayTone(rod->amp, peak);
        if (t.distortion >= 0.05)
            break;
    }
    std::printf("Hot Rod Deluxe output test: %.2f V into 8 ohms (%.1f W) at %.2f%% distortion (16.3 V at 5%%)\n",
                t.speaker, t.speaker * t.speaker / 8.0, 100.0 * t.distortion);
    CHECK(t.distortion >= 0.05 && t.distortion < 0.08);
    CHECK(Near(t.speaker, 16.3, kDrawnTolerance));
}

// Into a speaker, settled silence stays still, and a second of hard
// clipping comes back to rest without ringing on. The rest is read as it
// stands: the solve's rounding leaves the speaker a constant 0.1 mV or so
// off zero, 80 dB below the 1 kHz reading above.
void PowerAmpRestsIntoASpeaker()
{
    const auto rod = std::make_unique<HotRod>(&speakers::kCelestionVintage30);
    auto& amp = rod->amp;
    const double idle = amp.BPlus();
    const double rest = amp.Process(0.0, kPreampAmps);
    double still = 0.0;
    for (int n = 0; n < static_cast<int>(kAmpRate); ++n)
        still = std::fmax(still, std::fabs(amp.Process(0.0, kPreampAmps) - rest));
    bool finite = true;
    for (int n = 0; n < static_cast<int>(kAmpRate); ++n)
        finite = finite && std::isfinite(amp.Process(20.0 * std::sin(2.0 * kPi * 110.0 * n / kAmpRate), kPreampAmps));
    double tail = 0.0;
    for (int n = 0; n < static_cast<int>(2.0 * kAmpRate); ++n)
    {
        const double out = amp.Process(0.0, kPreampAmps);
        finite = finite && std::isfinite(out);
        if (n >= static_cast<int>(1.5 * kAmpRate))
            tail = std::fmax(tail, std::fabs(out - rest));
    }
    std::printf("Hot Rod Deluxe into a Vintage 30: rest at %.2g V moves %.2g V in a second, and %.2g V half a second "
                "after a second of clipping; B+ back to %.2f V (%.2f)\n",
                rest, still, tail, amp.BPlus(), idle);
    CHECK(std::fabs(rest) < 1e-3);
    CHECK(still < 1e-9);
    CHECK(finite);
    CHECK(tail < 1e-3);
    CHECK(std::fabs(amp.BPlus() - idle) < 0.1);
}

// Development-machine figure, never a pass or fail.
void PowerAmpCost()
{
    const auto rod = std::make_unique<HotRod>(&speakers::kCelestionVintage30);
    const int n = static_cast<int>(kAmpRate);
    double sink = 0.0;
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i)
        sink += rod->amp.Process(3.0 * std::sin(2.0 * kPi * 220.0 * i / kAmpRate), kPreampAmps);
    const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count() / n;
    std::printf("The Hot Rod Deluxe's power amp costs %.0f ns a sample here (%g)\n", ns, sink * 0.0);
}


template <typename PreampType, typename ChannelType>
void VerifyAmpDesign(const char* label, const tubes::TriodeModel& preampTube, const tubes::TriodeModel& invTube,
                     const tubes::PentodeModel& pwrTubes, const amps::PushPullDesign& design, double minBPlus,
                     double maxBPlus)
{
    auto preamp = std::make_unique<PreampType>();
    auto power = std::make_unique<amps::PushPullAmp>();
    preamp->Build(preampTube);
    power->Build(invTube, pwrTubes, design, &speakers::kCelestionG12T75, {2, 2, 0.03});
    power->Prepare(96000.0, 3.0e-3);
    preamp->Prepare(96000.0, power->PreampSupply());
    power->SetPresence(0.5);
    CHECK(power->BPlus() > minBPlus && power->BPlus() < maxBPlus);

    double thd[3] {};
    int chIdx = 0;
    for (ChannelType ch : {ChannelType::Normal, ChannelType::Drive, ChannelType::MoreDrive})
    {
        preamp->Reset();
        power->Reset();
        preamp->SetChannel(ch);
        preamp->SetControls({0.7, 0.7, 0.5, 0.5, 0.5, 0.5});
        const int period = 960;
        const int settle = 8 * period, measure = 6 * period;
        std::complex<double> fund = 0.0;
        double sum = 0.0, sq = 0.0;
        for (int n = 0; n < settle + measure; ++n)
        {
            const double ph = 2.0 * kPi * n / period;
            preamp->SetSupply(power->PreampSupply());
            const double drv = preamp->Process(0.28 * std::sin(ph));
            const double v = power->Process(drv, preamp->SupplyCurrent());
            CHECK(std::isfinite(v));
            if (n < settle)
                continue;
            fund += v * std::polar(1.0, -ph);
            sum += v;
            sq += v * v;
        }
        const double mean = sum / measure;
        const double totalRms = std::sqrt(std::fmax(sq / measure - mean * mean, 0.0));
        const double fundRms = std::abs(fund) * 2.0 / measure / std::sqrt(2.0);
        thd[chIdx++] = std::sqrt(std::fmax(totalRms * totalRms - fundRms * fundRms, 0.0)) / std::fmax(fundRms, 1.0e-12);
    }
    std::printf("%s THD: Normal %.2f%%, Drive %.2f%%, MoreDrive %.2f%%\n",
                label, 100.0 * thd[0], 100.0 * thd[1], 100.0 * thd[2]);
    CHECK(thd[0] < thd[1] && thd[1] < thd[2]);

    // Tone stack response: boosting treble lifts 2.5 kHz relative to 0 treble.
    auto runTone = [&](double f, double bass, double treble) {
        preamp->Reset();
        power->Reset();
        preamp->SetChannel(ChannelType::Normal);
        preamp->SetControls({0.35, 0.35, treble, bass, 0.5, 0.5});
        double rms = 0.0;
        for (int n = 0; n < 9600; ++n)
        {
            preamp->SetSupply(power->PreampSupply());
            const double drv = preamp->Process(0.08 * std::sin(2.0 * kPi * f * n / 96000.0));
            const double v = power->Process(drv, preamp->SupplyCurrent());
            if (n >= 4800)
                rms += v * v;
        }
        return std::sqrt(rms / 4800);
    };
    CHECK(runTone(2500.0, 0.5, 1.0) > runTone(2500.0, 0.5, 0.0));
    CHECK(runTone(80.0, 1.0, 0.5) > runTone(80.0, 0.0, 0.5));

    // O(1) Reset determinism.
    preamp->Reset();
    power->Reset();
    const double a = preamp->Process(0.0);
    preamp->Reset();
    power->Reset();
    const double b = preamp->Process(0.0);
    CHECK(std::fabs(a - b) < 1.0e-12);
}

void BritishAndCaliforniaAmpsWork()
{
    tubes::TriodeModel preampTube, invTube;
    preampTube.Prepare(tubes::k12AX7EHX);
    invTube.Prepare(tubes::k12AX7);
    tubes::PentodeModel el34, l6x2;
    el34.Prepare(tubes::kEL34);
    l6x2.Prepare(tubes::InParallel(tubes::k6L6GC, 2));

    VerifyAmpDesign<amps::BritishPreamp, amps::BritishPreamp::Channel>(
        "British50", preampTube, invTube, el34, amps::British50(), 400.0, 470.0);
    VerifyAmpDesign<amps::CaliforniaPreamp, amps::CaliforniaPreamp::Channel>(
        "California100", preampTube, invTube, l6x2, amps::California100(), 450.0, 520.0);
}


void PowerAmpFastImplicitAndModeSwitch()
{
    static_assert(alignof(amps::PushPullAmp) <= 8, "Rack heap alignment");
    tubes::TriodeModel inv;
    inv.Prepare(tubes::k12AX7);
    tubes::PentodeModel p6l6, pEl34, pQuad;
    p6l6.Prepare(tubes::k6L6GC);
    pEl34.Prepare(tubes::kEL34);
    pQuad.Prepare(tubes::InParallel(tubes::k6L6GC, 2));

    struct DesignCase
    {
        const tubes::PentodeModel* tubes;
        amps::PushPullDesign design;
        const speakers::DriverParameters* driver;
        speakers::Cabinet cab;
    };
    const DesignCase cases[3] = {
        {&p6l6, amps::HotRodDeluxe(), &speakers::kCelestionAType, {}},
        {&pEl34, amps::British50(), &speakers::kCelestionG12T75, {2, 2, 0.03}},
        {&pQuad, amps::California100(), &speakers::kCelestionVintage30, {2, 2, 0.03}},
    };

    for (const auto& c : cases)
    {
        auto full = std::make_unique<amps::PushPullAmp>();
        auto fast = std::make_unique<amps::PushPullAmp>();
        CHECK(full->Mode() == amps::PowerAmpMode::FullCircuit);
        full->Build(inv, *c.tubes, c.design, c.driver, c.cab);
        fast->Build(inv, *c.tubes, c.design, c.driver, c.cab);
        fast->SetMode(amps::PowerAmpMode::FastImplicit);
        CHECK(fast->Mode() == amps::PowerAmpMode::FastImplicit);
        full->Prepare(48000.0, 3.5e-3);
        fast->Prepare(48000.0, 3.5e-3);
        full->SetPresence(0.5);
        fast->SetPresence(0.5);

        CHECK(std::fabs(fast->BPlus() - full->BPlus()) < 2.0);
        CHECK(std::fabs(fast->BiasVolts() - full->BiasVolts()) < 0.5);

        // 1 kHz gain match within tolerance
        constexpr int period = 48;
        constexpr int settle = 10 * period;
        constexpr int measure = 10 * period;
        std::complex<double> fundFull = 0.0, fundFast = 0.0;
        for (int n = 0; n < settle + measure; ++n)
        {
            const double ph = 2.0 * kPi * n / period;
            const double drv = 1.0 * std::sin(ph);
            const double vFull = full->Process(drv, 3.5e-3);
            const double vFast = fast->Process(drv, 3.5e-3);
            CHECK(std::isfinite(vFull) && std::isfinite(vFast));
            if (n >= settle)
            {
                const auto turn = std::polar(1.0, -ph);
                fundFull += vFull * turn;
                fundFast += vFast * turn;
            }
        }
        const double gainFull = std::abs(fundFull);
        const double gainFast = std::abs(fundFast);
        CHECK(gainFull > 1.0 && Near(gainFast, gainFull, 0.10));

        // Heavy-drive stability + O(1) Reset determinism
        for (int n = 0; n < 2400; ++n)
        {
            const double v = fast->Process(35.0 * std::sin(2.0 * kPi * 110.0 * n / 48000.0), 4.0e-3);
            CHECK(std::isfinite(v));
        }
        fast->Reset();
        const double r0 = fast->Process(0.0, 3.5e-3);
        fast->Reset();
        const double r1 = fast->Process(0.0, 3.5e-3);
        CHECK(std::fabs(r0 - r1) < 1.0e-12);

        // NaN recovery on drive and preampAmps
        const double nanVal = std::numeric_limits<double>::quiet_NaN();
        (void)fast->Process(nanVal, nanVal);
        for (int n = 0; n < 128; ++n)
        {
            const double rec = fast->Process(0.5 * std::sin(2.0 * kPi * 220.0 * n / 48000.0), 3.5e-3);
            CHECK(std::isfinite(rec));
        }
    }

    // Switching FastImplicit -> update load & presence -> SetMode(FullCircuit) syncs dirty full circuit cleanly.
    auto sw = std::make_unique<amps::PushPullAmp>();
    sw->Build(inv, p6l6, amps::HotRodDeluxe(), &speakers::kCelestionAType, {});
    sw->SetMode(amps::PowerAmpMode::FastImplicit);
    sw->Prepare(48000.0, 3.5e-3);
    sw->SetPresence(0.9);
    sw->SetLoad(speakers::kCelestionVintage30, {2, 2, 0.03});
    for (int n = 0; n < 256; ++n)
        CHECK(std::isfinite(sw->Process(2.0 * std::sin(2.0 * kPi * 220.0 * n / 48000.0), 3.5e-3)));
    sw->SetMode(amps::PowerAmpMode::FullCircuit);
    CHECK(sw->Mode() == amps::PowerAmpMode::FullCircuit);
    for (int n = 0; n < 256; ++n)
        CHECK(std::isfinite(sw->Process(2.0 * std::sin(2.0 * kPi * 220.0 * n / 48000.0), 3.5e-3)));
    std::printf("PowerAmp FastImplicit & FullCircuit mode switching verified\n");
}

} // namespace

int main()
{
    PowerAmpIdlesAsDrawn();
    PowerAmpGainsAsDrawn();
    PowerAmpMeetsItsOutputTest();
    PowerAmpRestsIntoASpeaker();
    PowerAmpCost();
    BritishAndCaliforniaAmpsWork();
    PowerAmpFastImplicitAndModeSwitch();
    return protocodus::dsp::testing::Finish("ProtocodusDSP.AmpsPowerAmp");
}
