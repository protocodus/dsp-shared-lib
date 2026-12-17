// ProtocodusDSP.AmpsBassAmp: BassAmplifier models, channels, EQ slew,
// SolidPunch PolyADAA aliasing reduction, and ProcessBlock parity.

#include "AmpsTestHelpers.h"

using namespace protocodus::dsp;
using namespace protocodus::dsp::amps_testing;

namespace {

void BassAmplifierModelsAndChannels()
{
    static_assert(alignof(amps::BassAmplifier) <= 8, "Rack heap alignment");
    tubes::TriodeModel preampTube, inverterTube, studioPreampTube, rockDriverTube;
    tubes::PentodeModel tube6L6, tube6550;
    preampTube.Prepare(tubes::k12AX7EHX);
    inverterTube.Prepare(tubes::k12AX7);
    studioPreampTube.Prepare(tubes::k6SL7);
    rockDriverTube.Prepare(tubes::k12AU7);
    tube6L6.Prepare(tubes::k6L6GC);
    tube6550.Prepare(tubes::InParallel(tubes::k6550, 3));

    double studioIdleBPlus = 0.0, rockIdleBPlus = 0.0;
    double studioIdleScreen = 0.0, rockIdleScreen = 0.0;
    {
        auto amp = std::make_unique<amps::BassAmplifier>();
        amp->Build(preampTube, inverterTube, tube6L6, tube6550, speakers::kBass15Driver, {1, 1, 0.14},
                   &studioPreampTube, &rockDriverTube);
        amp->Prepare(96000.0);

        amp->SetModel(amps::BassModel::TubeStudio);
        const auto& studioPwr = amp->ActivePowerAmp();
        studioIdleBPlus = studioPwr.BPlus();
        studioIdleScreen = studioPwr.ScreenSupply();
        const double studioCathode = studioPwr.PlateCurrent(0) + studioPwr.ScreenCurrent(0);
        CHECK(std::fabs(studioCathode - 0.035) < 1.0e-9);
        CHECK(std::isfinite(studioPwr.BiasVolts()) && studioIdleBPlus > 350.0 && studioIdleBPlus < 450.0);

        amp->SetModel(amps::BassModel::RockStack);
        const auto& rockPwr = amp->ActivePowerAmp();
        rockIdleBPlus = rockPwr.BPlus();
        rockIdleScreen = rockPwr.ScreenSupply();
        const double rockPerTubeCathode = (rockPwr.PlateCurrent(0) + rockPwr.ScreenCurrent(0)) / 3.0;
        CHECK(std::fabs(rockPerTubeCathode - 0.035) < 1.0e-9);
        CHECK(std::isfinite(rockPwr.BiasVolts()) && rockIdleBPlus > 500.0 && rockIdleBPlus < 600.0);
        std::printf("Bass power idle: TubeStudio B+ %.1f V (35 mA/tube, bias %.2f V); "
                    "RockStack B+ %.1f V (35 mA/tube x6, bias %.2f V)\n",
                    studioIdleBPlus, studioPwr.BiasVolts(), rockIdleBPlus, rockPwr.BiasVolts());
    }

    auto measureThd = [](amps::BassAmplifier& amp, double driveVolts) {
        const int period = 960; // 100 Hz at 96 kHz
        const int settle = 10 * period, measure = 8 * period;
        std::complex<double> fund = 0.0;
        double sum = 0.0, squares = 0.0;
        for (int n = 0; n < settle + measure; ++n)
        {
            const double phase = 2.0 * kPi * n / period;
            const double v = amp.Process(driveVolts * std::sin(phase));
            CHECK(std::isfinite(v));
            if (n < settle)
                continue;
            fund += v * std::polar(1.0, -phase);
            sum += v;
            squares += v * v;
        }
        const double mean = sum / measure;
        const double totalRms = std::sqrt(std::fmax(squares / measure - mean * mean, 0.0));
        const double fundRms = std::abs(fund) * 2.0 / measure / std::sqrt(2.0);
        return std::sqrt(std::fmax(totalRms * totalRms - fundRms * fundRms, 0.0)) / std::fmax(fundRms, 1.0e-12);
    };

    double studioSagDrop = 0.0, rockSagDrop = 0.0;
    for (auto model : {amps::BassModel::TubeStudio, amps::BassModel::RockStack, amps::BassModel::SolidPunch})
    {
        auto amp = std::make_unique<amps::BassAmplifier>();
        amp->Build(preampTube, inverterTube, tube6L6, tube6550, speakers::kBass15Driver, {1, 1, 0.14},
                   &studioPreampTube, &rockDriverTube);
        amp->Prepare(96000.0);
        amp->SetModel(model);
        double cleanRms = 0.0, odRms = 0.0, distRms = 0.0;
        const int n = 9600;
        auto runChannel = [&](amps::BassChannel ch, double gain) {
            amp->Reset();
            amp->SetChannel(ch);
            amp->SetControls({gain, 0.5, 0.5, 0.5, 0.5, 0.5});
            double sum = 0.0;
            bool finite = true;
            for (int i = 0; i < n; ++i)
            {
                const double v = amp->Process(0.32 * std::sin(2.0 * kPi * 82.4 * i / 96000.0));
                finite = finite && std::isfinite(v);
                if (i >= n / 2)
                    sum += v * v;
            }
            CHECK(finite);
            return std::sqrt(sum / (n / 2));
        };
        cleanRms = runChannel(amps::BassChannel::Clean, 0.5);
        odRms = runChannel(amps::BassChannel::Overdrive, 0.7);
        distRms = runChannel(amps::BassChannel::Distortion, 0.8);
        CHECK(cleanRms > 1.0e-4 && odRms > 1.0e-4 && distRms > 1.0e-4);

        // Harmonic distortion progression: Clean < Overdrive < Distortion.
        amp->Reset();
        amp->SetChannel(amps::BassChannel::Clean);
        amp->SetControls({0.5, 0.5, 0.5, 0.5, 0.5, 0.5});
        const double thdClean = measureThd(*amp, 0.35);
        amp->SetChannel(amps::BassChannel::Overdrive);
        amp->SetControls({0.7, 0.5, 0.5, 0.5, 0.5, 0.5});
        const double thdOd = measureThd(*amp, 0.35);
        amp->SetChannel(amps::BassChannel::Distortion);
        amp->SetControls({0.9, 0.5, 0.5, 0.5, 0.5, 0.65});
        const double thdDist = measureThd(*amp, 0.55);
        std::printf("  BassAmp THD (model %d): Clean %.2f%%, OD %.2f%%, Dist %.2f%%\n",
                    static_cast<int>(model), 100.0 * thdClean, 100.0 * thdOd, 100.0 * thdDist);
        CHECK(thdClean < thdOd && thdOd < thdDist);

        if (model == amps::BassModel::TubeStudio)
            studioSagDrop = studioIdleScreen - amp->ActivePowerAmp().ScreenSupply();
        else if (model == amps::BassModel::RockStack)
            rockSagDrop = rockIdleScreen - amp->ActivePowerAmp().ScreenSupply();

        // Contour scoops ~400 Hz when turned up.
        auto run400 = [&](double contour) {
            amp->Reset();
            amp->SetChannel(amps::BassChannel::Clean);
            amp->SetControls({0.3, 0.5, 0.5, 0.5, contour, 0.5});
            double sum = 0.0;
            for (int i = 0; i < n; ++i)
            {
                const double v = amp->Process(0.1 * std::sin(2.0 * kPi * 400.0 * i / 96000.0));
                if (i >= n / 2)
                    sum += v * v;
            }
            return std::sqrt(sum / (n / 2));
        };
        CHECK(run400(1.0) < run400(0.0));

        if (model == amps::BassModel::SolidPunch)
        {
            // A sealed 8x10 has two cones in series per branch. At the
            // terminals V/2 = Bl u + (Re + jw Le) i, with Bl i = Zm u.
            // Test the complex ratio so preamp gain, sag and distortion
            // cancel. The 0.25 ohm source resistor is outside this load.
            constexpr auto d = speakers::kBass10SealedDriver;
            constexpr speakers::Cabinet cab {2, 4, 0.028};
            amp->SetLoad(d, cab);
            amp->Reset();
            constexpr int period = 240; // 400 Hz at 96 kHz
            std::complex<double> volts {}, velocity {};
            for (int i = 0; i < 96000; ++i)
            {
                const double phase = 2.0 * kPi * i / period;
                double terminal = 0.0;
                const double u = amp->Process(0.1 * std::sin(phase), &terminal);
                if (i >= 86400)
                {
                    const auto basis = std::polar(1.0, -phase);
                    volts += terminal * basis;
                    velocity += u * basis;
                }
            }
            const std::complex<double> jw(0.0, 2.0 * 96000.0 * std::tan(kPi / period));
            const double stiffness = 1.0 / d.Cms() + speakers::kAirDensity * speakers::kSoundSpeed
                * speakers::kSoundSpeed * d.sd * d.sd / cab.volumePerDriver;
            const auto zm = jw * d.mms + d.Rms() + stiffness / jw;
            const auto expected = double(cab.series) * (d.bl + (d.re + jw * d.le) * zm / d.bl);
            const double error = std::abs(volts / velocity / expected - 1.0);
            std::printf("SolidPunch terminal voltage relative error %.3g\n", error);
            CHECK(std::abs(velocity) > 1e-3);
            CHECK(error < 1e-6);
        }
        else
        {
            amp->Settle();
            amp->Reset();
            amp->SetChannel(amps::BassChannel::Clean);
            amp->SetControls({0.5, 0.5, 0.5, 0.5, 0.5, 0.5});
            double sink = 0.0;
            const auto start = std::chrono::steady_clock::now();
            for (int i = 0; i < 48000; ++i)
                sink += amp->Process(0.3 * std::sin(2.0 * kPi * 82.4 * i / 96000.0));
            const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count() / 48000.0;
            std::printf("  BassAmp model %d costs %.0f ns/sample at 96 kHz (%g)\n",
                        static_cast<int>(model), ns, sink * 0.0);
        }
    }
    std::printf("Bass B+ screen sag under heavy drive: TubeStudio -%.2f V vs RockStack -%.2f V\n",
                studioSagDrop, rockSagDrop);
    CHECK(studioSagDrop > 1.0 && rockSagDrop > 0.1 && studioSagDrop > rockSagDrop);
    std::printf("BassAmplifier: TubeStudio/RockStack/SolidPunch Clean/OD/Dist and Contour verified\n");
}


void BassAmpEqSlewIsClickFree()
{
    tubes::TriodeModel preampTube, invTube, t6sl7, t12au7;
    preampTube.Prepare(tubes::k12AX7EHX);
    invTube.Prepare(tubes::k12AX7);
    t6sl7.Prepare(tubes::k6SL7);
    t12au7.Prepare(tubes::k12AU7);
    tubes::PentodeModel p6l6, p6550;
    p6l6.Prepare(tubes::k6L6GC);
    p6550.Prepare(tubes::InParallel(tubes::k6550, 3));

    auto amp = std::make_unique<amps::BassAmplifier>();
    amp->Build(preampTube, invTube, p6l6, p6550, speakers::kBass15Driver, {1, 1, 0.16, 42.0, 5.5}, &t6sl7, &t12au7);
    amp->Prepare(96000.0);

    for (auto model : {amps::BassModel::TubeStudio, amps::BassModel::RockStack, amps::BassModel::SolidPunch})
    {
        amp->SetModel(model);
        amp->Reset();
        double prev = 0.0, maxDiff = 0.0;
        for (int n = 0; n < 4800; ++n)
        {
            const double t = static_cast<double>(n) / 4800.0;
            if ((n % 16) == 0)
                amp->SetControls({0.5, t, 1.0 - t, t, 0.5, 0.5});
            const double y = amp->Process(0.2 * std::sin(2.0 * kPi * 110.0 * n / 96000.0));
            CHECK(std::isfinite(y));
            if (n > 200)
                maxDiff = std::fmax(maxDiff, std::fabs(y - prev));
            prev = y;
        }
        CHECK(maxDiff < 0.08);
    }

    // Switching TubeStudio -> RockStack -> TubeStudio preserves exact TubeStudio idle point.
    amp->SetModel(amps::BassModel::TubeStudio);
    amp->Reset();
    const double s0 = amp->Process(0.0);
    amp->SetModel(amps::BassModel::RockStack);
    for (int i = 0; i < 64; ++i)
        (void)amp->Process(0.3 * std::sin(2.0 * kPi * 100.0 * i / 96000.0));
    amp->SetModel(amps::BassModel::TubeStudio);
    amp->Reset();
    const double s1 = amp->Process(0.0);
    CHECK(std::fabs(s0 - s1) < 1.0e-12);
}


void SolidPunchPolyAdaaAndProcessBlockParity()
{
    static_assert(alignof(amps::BassAmplifier) <= 8, "Rack heap alignment");
    tubes::TriodeModel preampTube, inverterTube, t6sl7, t12au7;
    preampTube.Prepare(tubes::k12AX7EHX);
    inverterTube.Prepare(tubes::k12AX7);
    t6sl7.Prepare(tubes::k6SL7);
    t12au7.Prepare(tubes::k12AU7);
    tubes::PentodeModel p6l6, p6550;
    p6l6.Prepare(tubes::k6L6GC);
    p6550.Prepare(tubes::InParallel(tubes::k6550, 3));

    // 1. LatencySamples() per model + O(1) Reset() bit-exact equivalence.
    auto amp = std::make_unique<amps::BassAmplifier>();
    auto fresh = std::make_unique<amps::BassAmplifier>();
    amp->Build(preampTube, inverterTube, p6l6, p6550, speakers::kBass10StudioDriver, {2, 2, 0.042, 44.0, 3.5},
               &t6sl7, &t12au7);
    fresh->Build(preampTube, inverterTube, p6l6, p6550, speakers::kBass10StudioDriver, {2, 2, 0.042, 44.0, 3.5},
                 &t6sl7, &t12au7);
    amp->Prepare(96000.0);
    fresh->Prepare(96000.0);

    amp->SetModel(amps::BassModel::TubeStudio);
    CHECK(amp->LatencySamples() == 0);
    amp->SetModel(amps::BassModel::RockStack);
    CHECK(amp->LatencySamples() == 0);
    amp->SetModel(amps::BassModel::SolidPunch);
    fresh->SetModel(amps::BassModel::SolidPunch);
    CHECK(amp->LatencySamples() == 8);

    // True wet-path impulse delay on SolidPunch: 4 (preamp FIR5) + 4 (power FIR5) = 8 samples.
    {
        auto imp = std::make_unique<amps::BassAmplifier>();
        imp->Build(preampTube, inverterTube, p6l6, p6550, speakers::kBass10StudioDriver, {2, 2, 0.042, 44.0, 3.5},
                   &t6sl7, &t12au7);
        imp->Prepare(48000.0);
        imp->SetModel(amps::BassModel::SolidPunch);
        imp->SetChannel(amps::BassChannel::Clean);
        imp->SetControls({0.5, 0.5, 0.5, 0.5, 0.5, 0.5});
        imp->Reset();
        double peakTerm = -1.0;
        double preMax = 0.0;
        int peakIdx = -1;
        for (int i = 0; i < 20; ++i)
        {
            double vTerm = 0.0;
            (void)imp->Process(i == 0 ? 1.0e-6 : 0.0, &vTerm);
            if (i < 8)
                preMax = std::fmax(preMax, std::fabs(vTerm));
            if (std::fabs(vTerm) > peakTerm)
            {
                peakTerm = std::fabs(vTerm);
                peakIdx = i;
            }
        }
        CHECK(peakIdx == imp->LatencySamples());
        CHECK(preMax < 0.4 * peakTerm);
    }

    // SetModel into SolidPunch clears stale PolyADAA / dry / sub-blend / speaker histories (no spike on re-entry).
    {
        auto sw = std::make_unique<amps::BassAmplifier>();
        auto ref = std::make_unique<amps::BassAmplifier>();
        for (auto* a : { sw.get(), ref.get() })
        {
            a->Build(preampTube, inverterTube, p6l6, p6550, speakers::kBass10StudioDriver, {2, 2, 0.042, 44.0, 3.5},
                     &t6sl7, &t12au7);
            a->Prepare(48000.0);
        }
        sw->SetModel(amps::BassModel::SolidPunch);
        sw->SetChannel(amps::BassChannel::Distortion);
        sw->SetControls({0.9, 0.5, 0.5, 0.5, 0.5, 0.8});
        ref->SetModel(amps::BassModel::SolidPunch);
        ref->SetChannel(amps::BassChannel::Distortion);
        ref->SetControls({0.9, 0.5, 0.5, 0.5, 0.5, 0.8});
        for (int i = 0; i < 64; ++i)
            (void)sw->Process(0.5 * std::sin(2.0 * kPi * 110.0 * i / 48000.0));
        sw->SetModel(amps::BassModel::TubeStudio);
        ref->SetModel(amps::BassModel::TubeStudio);
        for (int i = 0; i < 96000; ++i)
        {
            (void)sw->Process(0.0);
            (void)ref->Process(0.0);
        }
        sw->SetModel(amps::BassModel::SolidPunch);
        ref->SetModel(amps::BassModel::SolidPunch);
        for (int i = 0; i < 8; ++i)
        {
            double vSw = 0.0, vRef = 0.0;
            const double velSw = sw->Process(0.0, &vSw);
            const double velRef = ref->Process(0.0, &vRef);
            CHECK(std::fabs(vSw - vRef) < 1.0e-4 && std::fabs(velSw - velRef) < 1.0e-5);
        }
    }

    // Small-signal 48 kHz vs 192 kHz magnitude flatness on SolidPunch (LinearPhaseFir5 PolyADAA: <= 0.45 dB up to 16 kHz),
    // plus bounded heavy-drive 5 kHz & 10 kHz output (zero residual HF bypass overshoot).
    {
        auto measureDb = [&](double fs, double f) {
            auto m = std::make_unique<amps::BassAmplifier>();
            m->Build(preampTube, inverterTube, p6l6, p6550, speakers::kBass10StudioDriver, {2, 2, 0.042, 44.0, 3.5},
                     &t6sl7, &t12au7);
            m->Prepare(fs);
            m->SetModel(amps::BassModel::SolidPunch);
            m->SetChannel(amps::BassChannel::Clean);
            m->SetControls({0.5, 0.5, 0.5, 0.5, 0.5, 0.5});
            const int settle = static_cast<int>(0.2 * fs);
            const int win = static_cast<int>(0.05 * fs);
            const double w = 2.0 * kPi * f / fs;
            std::complex<double> acc { 0.0, 0.0 };
            for (int i = 0; i < settle + win; ++i)
            {
                double vT = 0.0;
                (void)m->Process(1.0e-4 * std::sin(w * static_cast<double>(i)), &vT);
                if (i >= settle)
                    acc += vT * std::polar(1.0, -w * static_cast<double>(i));
            }
            return 20.0 * std::log10(std::abs(acc) * (2.0 / static_cast<double>(win)) / 1.0e-4);
        };
        double maxFlatErr = 0.0;
        for (double f : { 1000.0, 5000.0, 10000.0, 16000.0 })
            maxFlatErr = std::fmax(maxFlatErr, std::fabs(measureDb(48000.0, f) - measureDb(192000.0, f)));
        std::printf("SolidPunch small-signal 48k vs 192k max magnitude diff (1..16 kHz): %.4f dB\n", maxFlatErr);
        CHECK(maxFlatErr < 0.45);

        for (double freqHz : { 5000.0, 10000.0 })
        {
            auto hot48 = std::make_unique<amps::BassAmplifier>();
            hot48->Build(preampTube, inverterTube, p6l6, p6550, speakers::kBass10StudioDriver, {2, 2, 0.042, 44.0, 3.5},
                         &t6sl7, &t12au7);
            hot48->Prepare(48000.0);
            hot48->SetModel(amps::BassModel::SolidPunch);
            hot48->SetChannel(amps::BassChannel::Distortion);
            hot48->SetControls({1.0, 0.5, 0.5, 0.5, 0.0, 1.0});
            hot48->Reset();

            double peakV = 0.0;
            for (int i = 0; i < 4800; ++i)
            {
                double vT = 0.0;
                (void)hot48->Process(15.0 * std::sin(2.0 * kPi * freqHz * i / 48000.0), &vT);
                if (i >= 2400)
                    peakV = std::fmax(peakV, std::fabs(vT));
            }
            CHECK(std::isfinite(peakV) && peakV < 40.0);
        }
    }

    amp->SetChannel(amps::BassChannel::Distortion);
    fresh->SetChannel(amps::BassChannel::Distortion);
    amp->SetControls({0.9, 0.6, 0.4, 0.7, 0.5, 0.8});
    fresh->SetControls({0.9, 0.6, 0.4, 0.7, 0.5, 0.8});
    for (int i = 0; i < 1024; ++i)
        (void)amp->Process(0.6 * std::sin(2.0 * kPi * 110.0 * i / 96000.0));
    amp->Reset();
    for (int i = 0; i < 256; ++i)
    {
        const double x = 0.4 * std::sin(2.0 * kPi * 220.0 * i / 96000.0);
        double vA = 0.0, vF = 0.0;
        const double yA = amp->Process(x, &vA);
        const double yF = fresh->Process(x, &vF);
        CHECK(yA == yF && vA == vF);
    }

    // 2. Bare SolidPunch waveshaper aliasing reduction (without tone-stack/speaker filtering masking it):
    //    PolyADAA residual (Cubic4/Gauss4, Bartlett, no droop) vs legacy (Adaa1 + raw) vs naive at 96 kHz.
    {
        constexpr std::size_t kM = 4096;
        constexpr std::size_t kSettle = 2048;
        constexpr int kBin = 298; // 298 * 96000 / 4096 = 6984.375 Hz
        constexpr double fs = 96000.0;
        const double w = 2.0 * kPi * static_cast<double>(kBin) / static_cast<double>(kM);

        auto algebraicClip = [](double u) noexcept {
            const double au = std::fabs(u);
            const double d = (au > 1.0e10) ? au : std::sqrt(1.0 + u * u);
            return u / d;
        };

        waveshapers::PolyAdaaShaper polyPre, polyPwr;
        const waveshapers::PolyAdaaConfig pCfg {
            waveshapers::PolyAdaaOrder::Cubic4,
            waveshapers::PolyAdaaQuadrature::Gauss4,
            true,
            false
        };
        polyPre.Configure(pCfg);
        polyPwr.Configure(pCfg);
        polyPre.Reset();
        polyPwr.Reset();
        double preDry1 = 0.0, preDry2 = 0.0, pwrDry1 = 0.0, pwrDry2 = 0.0;

        waveshapers::Adaa1Algebraic<double> legacyJfet {}, legacyPower {};
        legacyJfet.Reset();
        legacyPower.Reset();
        const double taper = 0.6 * (0.28 + 0.72 * 0.6 * 0.6);
        const double driveScale = 2.3 + 33.0 * taper;
        const double masterDrive = (0.35 + 2.6 * 0.7 * 0.7) * 0.96;

        std::vector<double> sigPoly(kM), sigLegacy(kM), sigNaive(kM);
        for (std::size_t i = 0; i < kSettle + kM; ++i)
        {
            const double xIn = 0.35 * std::sin(w * static_cast<double>(i));
            const double x = xIn * driveScale;

            const double preDelayed = preDry2;
            preDry2 = preDry1;
            preDry1 = x;
            const double preRes = polyPre.Process(x, [&](double u) noexcept {
                const double asym = u + 0.28 * u * u / (1.0 + math::Abs(u));
                const double s1 = algebraicClip(asym);
                return algebraicClip(s1 * 2.1) - 2.1 * u;
            });
            const double s2Poly = 2.1 * preDelayed + preRes;
            const double pwrInPoly = s2Poly * 0.88 * masterDrive * 0.25;
            const double pwrDelayed = pwrDry2;
            pwrDry2 = pwrDry1;
            pwrDry1 = pwrInPoly;
            const double pwrRes = polyPwr.Process(pwrInPoly, [&](double d) noexcept {
                const double asymPwr = d + 0.04 * d * d / (1.0 + math::Abs(d));
                return algebraicClip(asymPwr) - d;
            });
            const double vPoly = 14.0 * (pwrDelayed + pwrRes);

            const double asym = x + 0.28 * x * x / (1.0 + std::fabs(x));
            const double s1 = legacyJfet.Process(asym);
            const double s2 = legacyPower.Process(s1 * 2.1);
            const double pwrDrive = s2 * 0.88 * masterDrive * 0.25;
            const double asymPwr = pwrDrive + 0.04 * pwrDrive * pwrDrive / (1.0 + std::fabs(pwrDrive));
            const double vLeg = 14.0 * algebraicClip(asymPwr);

            const double n1 = algebraicClip(asym);
            const double n2 = algebraicClip(n1 * 2.1);
            const double np = n2 * 0.88 * masterDrive * 0.25;
            const double vNaive = 14.0 * algebraicClip(np + 0.04 * np * np / (1.0 + std::fabs(np)));

            if (i >= kSettle)
            {
                sigPoly[i - kSettle] = vPoly;
                sigLegacy[i - kSettle] = vLeg;
                sigNaive[i - kSettle] = vNaive;
            }
        }

        auto measureAudioAliasDb = [&](const std::vector<double>& sig) -> double {
            spectral::RealFft<double, kM> fft;
            std::vector<double> timeBuf(kM, 0.0), re(kM, 0.0), im(kM, 0.0);
            for (std::size_t i = 0; i < kM; ++i)
            {
                const double win = 0.5 * (1.0 - std::cos(2.0 * kPi * static_cast<double>(i) / static_cast<double>(kM)));
                timeBuf[i] = sig[i] * win;
            }
            fft.Forward(timeBuf.data(), re.data(), im.data());
            double fundP = 0.0, aliasP = 0.0;
            for (std::size_t b = 1; b < kM / 2; ++b)
            {
                const double f = static_cast<double>(b) * fs / static_cast<double>(kM);
                if (f < 20.0 || f > 20000.0)
                    continue;
                const double p = re[b] * re[b] + im[b] * im[b];
                if (std::abs(static_cast<int>(b) - kBin) <= 3)
                {
                    fundP += p;
                    continue;
                }
                bool isHarm = false;
                for (int h = 2; h * kBin < static_cast<int>(kM / 2); ++h)
                {
                    if (std::abs(static_cast<int>(b) - h * kBin) <= 3)
                    {
                        isHarm = true;
                        break;
                    }
                }
                if (!isHarm)
                    aliasP += p;
            }
            return 10.0 * std::log10((aliasP + 1.0e-30) / (fundP + 1.0e-30));
        };

        const double polyAliasDb = measureAudioAliasDb(sigPoly);
        const double legacyAliasDb = measureAudioAliasDb(sigLegacy);
        const double naiveAliasDb = measureAudioAliasDb(sigNaive);
        std::printf("Bare SolidPunch @ 6.98 kHz/96 kHz audio-band (<=20k) alias-to-fund: PolyADAA=%.1f dB vs legacy(Adaa1+raw)=%.1f dB vs naive=%.1f dB\n",
                    polyAliasDb, legacyAliasDb, naiveAliasDb);
        CHECK(polyAliasDb < legacyAliasDb - 6.0);
        CHECK(polyAliasDb < naiveAliasDb - 15.0);
        CHECK(polyAliasDb < -38.0);
    }

    // 3. ProcessBlock vs Process parity across all 3 models (variable block sizes, in-place, NaN recovery).
    for (auto model : {amps::BassModel::TubeStudio, amps::BassModel::RockStack, amps::BassModel::SolidPunch})
    {
        auto single = std::make_unique<amps::BassAmplifier>();
        auto block = std::make_unique<amps::BassAmplifier>();
        auto inplace = std::make_unique<amps::BassAmplifier>();
        for (auto* a : {single.get(), block.get(), inplace.get()})
        {
            a->Build(preampTube, inverterTube, p6l6, p6550, speakers::kBass15Driver, {1, 1, 0.14},
                     &t6sl7, &t12au7);
            a->Prepare(96000.0);
            a->SetModel(model);
            a->SetChannel(amps::BassChannel::Overdrive);
            a->SetControls({0.75, 0.65, 0.35, 0.7, 0.8, 0.6});
        }

        constexpr int kTotal = 600;
        std::vector<double> in(kTotal), velSingle(kTotal), spkSingle(kTotal);
        std::vector<double> velBlock(kTotal), spkBlock(kTotal), bufInplace(kTotal);
        for (int i = 0; i < kTotal; ++i)
            in[static_cast<std::size_t>(i)] = 0.35 * std::sin(2.0 * kPi * 123.4 * i / 96000.0)
                                            + 0.12 * std::cos(2.0 * kPi * 987.6 * i / 96000.0);
        bufInplace = in;

        for (int i = 0; i < kTotal; ++i)
            velSingle[static_cast<std::size_t>(i)] =
                single->Process(in[static_cast<std::size_t>(i)], &spkSingle[static_cast<std::size_t>(i)]);

        const int chunks[] = { 1, 7, 64, 512, 16 };
        int pos = 0;
        int chunkIdx = 0;
        while (pos < kTotal)
        {
            const int n = std::min(chunks[chunkIdx++ % 5], kTotal - pos);
            block->ProcessBlock(in.data() + pos, velBlock.data() + pos, n, spkBlock.data() + pos);
            inplace->ProcessBlock(bufInplace.data() + pos, bufInplace.data() + pos, n, nullptr);
            pos += n;
        }

        double maxVelErr = 0.0, maxSpkErr = 0.0, maxInplaceErr = 0.0;
        for (int i = 0; i < kTotal; ++i)
        {
            const auto k = static_cast<std::size_t>(i);
            maxVelErr = std::fmax(maxVelErr, std::fabs(velBlock[k] - velSingle[k]));
            maxSpkErr = std::fmax(maxSpkErr, std::fabs(spkBlock[k] - spkSingle[k]));
            maxInplaceErr = std::fmax(maxInplaceErr, std::fabs(bufInplace[k] - velSingle[k]));
        }
        CHECK(maxVelErr < 1.0e-12);
        CHECK(maxSpkErr < 1.0e-12);
        CHECK(maxInplaceErr < 1.0e-12);

        // NaN / Inf / 1e20 recovery in ProcessBlock
        std::vector<double> bad(128, 0.0), outV(128, 0.0), outS(128, 0.0);
        bad[0] = std::numeric_limits<double>::quiet_NaN();
        bad[1] = std::numeric_limits<double>::infinity();
        bad[2] = -std::numeric_limits<double>::infinity();
        bad[3] = 1.0e20;
        for (int i = 16; i < 128; ++i)
            bad[static_cast<std::size_t>(i)] = 0.2 * std::sin(2.0 * kPi * 110.0 * i / 96000.0);
        block->ProcessBlock(bad.data(), outV.data(), 128, outS.data());
        for (int i = 0; i < 128; ++i)
            CHECK(std::isfinite(outV[static_cast<std::size_t>(i)]) && std::isfinite(outS[static_cast<std::size_t>(i)]));
    }
    std::printf("SolidPunch PolyADAA aliasing & BassAmplifier ProcessBlock parity verified\n");
}

} // namespace

int main()
{
    BassAmplifierModelsAndChannels();
    BassAmpEqSlewIsClickFree();
    SolidPunchPolyAdaaAndProcessBlockParity();
    return protocodus::dsp::testing::Finish("ProtocodusDSP.AmpsBassAmp");
}
