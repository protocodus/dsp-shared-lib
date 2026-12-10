// ProtocodusDSP.Tape: independent mathematical checks for emphasis curves,
// half-band oversampling, complementary crossovers, quadrature stability,
// harmonic symmetry, AC-biased Jiles-Atherton gain/compression, wow/flutter
// bounds, and end-to-end TapeMachine processing.

#include "Check.h"

#include "ProtocodusDSP/Tape/TapeMachine.h"

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <complex>
#include <cstdio>
#include <limits>
#include <vector>

using namespace protocodus::dsp::tape;
namespace math = protocodus::dsp::math;

namespace {

constexpr double kPi = 3.14159265358979323846;

template <typename Fn>
double MeasureSineGainDb(double fs, double freqHz, int settleSamples, int measureSamples,
                         Fn&& fn)
{
    // Exact 2x2 least-squares fit of y[i] = a*cos(w*i) + b*sin(w*i) over any window length.
    double cc = 0.0, ss = 0.0, cs = 0.0, yc = 0.0, ys = 0.0;
    const double w = 2.0 * kPi * freqHz / fs;
    for (int i = 0; i < settleSamples + measureSamples; ++i)
    {
        const double angle = w * static_cast<double>(i);
        const double x = std::sin(angle);
        const double y = fn(x);
        if (i >= settleSamples)
        {
            const double c = std::cos(angle);
            const double s = x;
            cc += c * c;
            ss += s * s;
            cs += c * s;
            yc += y * c;
            ys += y * s;
        }
    }
    const double det = cc * ss - cs * cs;
    const double a = (ss * yc - cs * ys) / det;
    const double b = (cc * ys - cs * yc) / det;
    const double mag = std::hypot(a, b);
    return 20.0 * std::log10(std::fmax(1.0e-12, mag));
}

void CheckAlignmentAndLayout()
{
    CHECK(alignof(Parameters) <= 8);
    CHECK(alignof(TapeMachine) <= 8);
}

void CheckThruBypass()
{
    TapeMachine tape;
    tape.Prepare(48000.0);
    Parameters p;
    p.path = SignalPath::Thru;
    tape.SetParameters(p);
    CHECK(tape.LatencySamples() == 0);

    std::vector<float> l(128), r(128), origL(128), origR(128);
    for (int i = 0; i < 128; ++i)
    {
        origL[i] = l[i] = static_cast<float>(std::sin(0.1 * i) * 0.5);
        origR[i] = r[i] = static_cast<float>(std::cos(0.13 * i) * 0.4);
    }
    tape.ProcessStereo(l.data(), r.data(), 128);

    double maxErr = 0.0;
    for (int i = 0; i < 128; ++i)
    {
        maxErr = std::fmax(maxErr, std::fabs(l[i] - origL[i]));
        maxErr = std::fmax(maxErr, std::fabs(r[i] - origR[i]));
    }
    CHECK(maxErr == 0.0);
}

void CheckEmphasisCurvesAndCancellation()
{
    const double fs = 192000.0;
    const double fPole = std::min(38000.0, fs * 0.42);
    auto analogMagDb = [&](double f, double fz, double fp) {
        const std::complex<double> s(0.0, 2.0 * kPi * f);
        const std::complex<double> h = (1.0 + s / (2.0 * kPi * fz)) / (1.0 + s / (2.0 * kPi * fp));
        return 20.0 * std::log10(std::abs(h));
    };

    // NAB 15 IPS: 3180 us (18..50.05 Hz) + 50 us (3183.1 Hz)
    {
        EmphasisFilter emph;
        emph.Configure(fs, TapeSpeed::Ips15, EmphasisStandard::Nab, 5.0);
        for (double f : {30.0, 100.0, 1000.0, 3183.1, 10000.0, 16000.0})
        {
            emph.Reset();
            const double gotPre = MeasureSineGainDb(fs, f, 96000, 16000,
                                                    [&](double x) { return emph.ProcessPre(x); });
            const double expected = analogMagDb(f, 18.0, 50.05) + analogMagDb(f, 3183.1, fPole);
            CHECK(std::fabs(gotPre - expected) < 0.25);

            emph.Reset();
            const double gotRoundTrip = MeasureSineGainDb(fs, f, 96000, 16000,
                                                          [&](double x) { return emph.ProcessDe(emph.ProcessPre(x)); });
            CHECK(std::fabs(gotRoundTrip) < 1.0e-9);
        }
    }

    // IEC1 15 IPS (35 us = 4547.28 Hz), IEC1 7.5 IPS (70 us = 2273.64 Hz), AES 30 IPS (17.5 us = 9094.57 Hz)
    struct Case { TapeSpeed spd; EmphasisStandard std; double fz; };
    const Case cases[] = {
        { TapeSpeed::Ips15,  EmphasisStandard::Iec1, 4547.28 },
        { TapeSpeed::Ips7_5, EmphasisStandard::Iec1, 2273.64 },
        { TapeSpeed::Ips30,  EmphasisStandard::Nab,  9094.57 },
    };
    for (const auto& c : cases)
    {
        EmphasisFilter emph;
        emph.Configure(fs, c.spd, c.std, 5.0);
        for (double f : {100.0, 2000.0, 8000.0, 15000.0})
        {
            emph.Reset();
            const double gotPre = MeasureSineGainDb(fs, f, 8000, 8000,
                                                    [&](double x) { return emph.ProcessPre(x); });
            const double expected = analogMagDb(f, c.fz, fPole);
            CHECK(std::fabs(gotPre - expected) < 0.25);

            emph.Reset();
            const double gotRt = MeasureSineGainDb(fs, f, 8000, 8000,
                                                   [&](double x) { return emph.ProcessDe(emph.ProcessPre(x)); });
            CHECK(std::fabs(gotRt) < 1.0e-9);
        }
    }
}

void CheckHalfBandOversampler()
{
    HalfBand2x hb;
    // Passband flatness at 0.15 * Fs_1x (and 0.40 * Fs_1x = 19.2 kHz @ 48 kHz)
    for (double normFreq : {0.05, 0.15, 0.40})
    {
        hb.Reset();
        const double gainDb = MeasureSineGainDb(1.0, normFreq, 256, 512, [&](double x) {
            double u0 = 0.0, u1 = 0.0;
            hb.Upsample(x, u0, u1);
            return hb.Downsample(u0, u1);
        });
        CHECK(std::fabs(gainDb) < 0.01);
    }

    // Stopband rejection of 2x half-band filter at 0.35 * Fs_2x (>120 dB required)
    hb.Reset();
    double sumSq = 0.0;
    const int settle = 512, meas = 1024;
    const double w = 2.0 * kPi * 0.35; // 0.35 * Fs_2x
    for (int i = 0; i < settle + meas; ++i)
    {
        const double x0 = std::sin(w * static_cast<double>(2 * i));
        const double x1 = std::sin(w * static_cast<double>(2 * i + 1));
        const double y = hb.Downsample(x0, x1);
        if (i >= settle)
            sumSq += y * y;
    }
    const double stopDb = 20.0 * std::log10(std::fmax(1.0e-12, std::sqrt(sumSq / meas) * std::sqrt(2.0)));
    std::printf("HalfBand2x stopband @ 0.35 Fs_2x: %.1f dB\n", stopDb);
    CHECK(stopDb < -120.0);
}

void CheckComplementaryCrossovers()
{
    const double fs = 96000.0;
    ComplementarySplit3 ap3;
    ap3.Prepare(fs, 3500.0);
    BandPassSplit2 bp2;
    bp2.Prepare(fs, 1200.0, 1.1);

    for (double f : {100.0, 1200.0, 3500.0, 12000.0})
    {
        ap3.Reset();
        const double gAp3 = MeasureSineGainDb(fs, f, 2000, 2000, [&](double x) {
            double lo = 0.0, hi = 0.0;
            ap3.Process(x, lo, hi);
            return lo + hi;
        });
        CHECK(std::fabs(gAp3) < 1.0e-9);

        bp2.Reset();
        const double gBp2 = MeasureSineGainDb(fs, f, 2000, 2000, [&](double x) {
            double bp = 0.0, n = 0.0;
            bp2.Process(x, bp, n);
            return bp + n;
        });
        CHECK(std::fabs(gBp2) < 1.0e-9);
    }
}

void CheckQuadratureOscStability()
{
    QuadratureOsc osc;
    osc.Prepare(48000.0, 60.0, 0.25);
    double maxRadiusErr = 0.0;
    for (int i = 0; i < 100000; ++i)
    {
        osc.Tick();
        const double r = std::sqrt(osc.c * osc.c + osc.s * osc.s);
        maxRadiusErr = std::fmax(maxRadiusErr, std::fabs(r - 1.0));
    }
    CHECK(maxRadiusErr < 1.0e-12);
}

void CheckHarmonicExciterSymmetry()
{
    const double fs = 96000.0;
    const double f = 1000.0;
    const int n = 3840; // Exact 40 cycles at 96 kHz

    auto measureHarmonics = [&](double asym, double& h2, double& h3) {
        ParallelHarmonicExciter ex;
        ex.Prepare(fs, 85.0, 0.0, 250.0, 0.0, 7500.0, 0.0);
        ex.threshold = 0.5;
        ex.asymmetry = asym;
        ex.wetGain   = 0.25;

        double re2 = 0.0, im2 = 0.0, re3 = 0.0, im3 = 0.0;
        const int settle = 48000; // 0.5 s (>15 time constants of 5 Hz DC blocker)
        for (int i = 0; i < settle + n; ++i)
        {
            const double x = 0.4 * std::sin(2.0 * kPi * f * i / fs);
            const double y = ex.Process(x);
            if (i >= settle)
            {
                const int k = i - settle;
                const double a2 = 2.0 * kPi * (2.0 * f) * k / fs;
                const double a3 = 2.0 * kPi * (3.0 * f) * k / fs;
                re2 += y * std::cos(a2);
                im2 -= y * std::sin(a2);
                re3 += y * std::cos(a3);
                im3 -= y * std::sin(a3);
            }
        }
        h2 = std::hypot(re2, im2) * (2.0 / n);
        h3 = std::hypot(re3, im3) * (2.0 / n);
    };

    double h2Sym = 0.0, h3Sym = 0.0;
    measureHarmonics(0.0, h2Sym, h3Sym);
    CHECK(h3Sym > 1.0e-4);
    CHECK(h2Sym < h3Sym * 1.0e-5);

    double h2Asym = 0.0, h3Asym = 0.0;
    measureHarmonics(0.35, h2Asym, h3Asym);
    CHECK(h2Asym > h3Asym * 0.25);
}

void CheckJilesAthertonLinearityAndCompression()
{
    const double fsOs = 192000.0;
    const FormulationSpec spec = GetFormulationSpec(TapeFormulation::Flux250);

    auto measureAtDb = [&](double dbfs) {
        JilesAthertonCore ja;
        ja.Prepare(fsOs, spec, 0.0);
        const double amp = std::pow(10.0, dbfs / 20.0);
        double sumSq = 0.0;
        const int settle = 2000, meas = 2000;
        for (int i = 0; i < settle + meas; ++i)
        {
            const double x = amp * std::sin(2.0 * kPi * 1000.0 * i / fsOs);
            const double y = ja.Process(x);
            if (i >= settle)
                sumSq += y * y;
        }
        const double rmsOut = std::sqrt(sumSq / meas);
        const double rmsIn = amp / std::sqrt(2.0);
        return 20.0 * std::log10(rmsOut / rmsIn);
    };

    const double gLow  = measureAtDb(-36.0);
    const double g0Vu  = measureAtDb(-18.0);
    const double gHot  = measureAtDb(-6.0);
    const double gClip = measureAtDb(0.0);
    std::printf("JA gain curve: -36=%.2f dB, -18=%.2f dB, -6=%.2f dB, 0=%.2f dB\n",
                gLow, g0Vu, gHot, gClip);

    // AC-biased JA must stay near unity without a dead-zone expansion jump
    CHECK(std::fabs(gLow - g0Vu) < 0.4);
    CHECK(std::fabs(g0Vu) < 1.0);
    // Smooth saturation compression at hot levels
    CHECK(gHot < g0Vu - 0.5);
    CHECK(gClip < gHot - 1.0);

    // Extreme overdrive stability check
    JilesAthertonCore ja;
    ja.Prepare(fsOs, spec, -0.8);
    for (int i = 0; i < 500; ++i)
    {
        const double y = ja.Process((i & 1) ? 10.0 : -10.0);
        CHECK(std::isfinite(y));
        CHECK(std::fabs(y) < 5.0);
    }
}

void CheckCalibrationEqRetune()
{
    constexpr double fs = 48000.0, input = 0.25;
    struct Trim { double lfDial, hfDial, dcLevel, maxStep; };
    const Trim trims[] = {
        {10.0, 5.0, input * std::pow(10.0, 4.0 / 20.0), 0.002}, // +4 dB at DC
        {5.0, 10.0, input, 1.0e-12},                            // +4 dB at Nyquist
    };
    for (SignalPath path : {SignalPath::Sync, SignalPath::Repro})
        for (const auto& trim : trims)
        {
            CalibrationEq eq;
            eq.Configure(fs, trim.lfDial, trim.hfDial, trim.lfDial, trim.hfDial);
            double previous = 0.0;
            for (int i = 0; i < 4096; ++i)
                previous = eq.Process(input, path);
            CHECK(std::fabs(previous - trim.dcLevel) < 1.0e-9);

            eq.Configure(fs, 5.0, 5.0, 5.0, 5.0);
            double maxStep = 0.0;
            for (int i = 0; i < 4096; ++i)
            {
                const double next = eq.Process(input, path);
                maxStep = std::fmax(maxStep, std::fabs(next - previous));
                previous = next;
            }
            CHECK(maxStep < trim.maxStep);
            CHECK(std::fabs(previous - input) < 1.0e-9);
        }

    // Retune during the high shelf's step response, while it still has a transient.
    CalibrationEq eq;
    eq.Configure(fs, 5.0, 5.0, 5.0, 10.0);
    eq.Process(input, SignalPath::Repro);
    CalibrationEq running = eq;
    const double expected = running.Process(input, SignalPath::Repro);
    CHECK(std::fabs(expected - input) > 1.0e-3);
    eq.Configure(fs, 5.0, 5.0, 5.0, 5.0);
    CHECK(std::fabs(eq.Process(input, SignalPath::Repro) - expected) < 1.0e-12);
}

void CheckCalibrationEqPathSwitch()
{
    constexpr int fs = 48000, block = fs / 10;
    Parameters p;
    p.engine = EngineMode::Behavioral;
    p.path = SignalPath::Repro;
    p.autoCal = false;
    p.reproLfTrim = p.reproHfTrim = p.syncLfTrim = p.syncHfTrim = 10.0; // +4 dB
    p.noiseEnabled = false;
    p.wowFlutterDepth = p.amFlutterDepth = 0.0;

    TapeMachine tape;
    tape.Prepare(fs);
    tape.SetParameters(p);
    std::array<double, block> left, right;
    for (int i = 0; i < block; ++i)
    {
        left[i] = 0.25 * std::cos(2.0 * kPi * 100.0 * i / fs);
        right[i] = -left[i];
    }
    tape.ProcessStereo(left.data(), right.data(), block);
    CHECK(std::fabs(left.back()) > 1.0e-3 && std::fabs(right.back()) > 1.0e-3);

    const auto processSilence = [&] {
        left.fill(0.0);
        right.fill(0.0);
        tape.ProcessStereo(left.data(), right.data(), block);
    };
    p.path = SignalPath::Sync;
    tape.SetParameters(p);
    for (int i = 0; i < fs; i += block)
        processSilence();
    p.path = SignalPath::Repro;
    tape.SetParameters(p);
    processSilence();

    for (int i = 0; i < block; ++i)
    {
        CHECK(math::IsFinite(left[i]) && math::IsFinite(right[i]));
        CHECK(std::fabs(left[i]) < 1.0e-12 && std::fabs(right[i]) < 1.0e-12);
    }
}

void CheckPeakingEqRetune()
{
    constexpr double fs = 48000.0, freq = 100.0, q = 0.707, amplitude = 0.25;
    constexpr int samples = 4800; // Ten periods at 100 Hz.
    const double w = 2.0 * kPi * freq / fs;
    Biquad peak;
    peak.SetPeakingEq(fs, freq, q, 6.0);
    double previous = 0.0;
    for (int i = 0; i <= samples; ++i)
        previous = peak.Process(amplitude * std::cos(w * i));
    CHECK(std::fabs(previous - amplitude * std::pow(10.0, 6.0 / 20.0)) < 1.0e-9);

    peak.SetPeakingEq(fs, freq, q, 0.0);
    double maxStep = 0.0;
    for (int i = 1; i <= samples; ++i)
    {
        const double next = peak.Process(amplitude * std::cos(w * i));
        maxStep = std::fmax(maxStep, std::fabs(next - previous));
        previous = next;
    }
    // The retune at the crest stays within the boosted tone's maximum slope.
    std::printf("100 Hz tape peak retune: largest sample step %.3g\n", maxStep);
    CHECK(maxStep < 2.0 * amplitude * w);
    CHECK(std::fabs(previous - amplitude) < 1.0e-9);
}

// A parameter change while playing must not clear the emphasis, the core, the
// head contour or the HF split: each SetParameters once did, which clicked.
// Setting the same parameters again changes nothing, bit for bit, and a small
// bias change steps no further than the tone itself does.
void CheckParameterChangeKeepsState()
{
    Parameters p;
    p.noiseEnabled = false;
    p.wowFlutterDepth = 0.0;
    p.amFlutterDepth = 0.0;
    constexpr int kBlock = 480, kBlocks = 20, kChange = 10;
    for (const EngineMode engine : { EngineMode::Physical, EngineMode::Behavioral })
    {
        p.engine = engine;
        p.bias = 0.0;
        TapeMachine steady, same, retuned;
        for (TapeMachine* tape : { &steady, &same, &retuned })
        {
            tape->Prepare(48000.0);
            tape->SetParameters(p);
        }
        std::vector<float> a(kBlock), b(kBlock), c(kBlock), al(kBlock), bl(kBlock), cl(kBlock);
        bool identical = true;
        double steadyStep = 0.0, changeStep = 0.0;
        float lastC = 0.0f;
        for (int block = 0; block < kBlocks; ++block)
        {
            if (block == kChange)
            {
                same.SetParameters(p);
                Parameters q = p;
                q.bias = 0.05;
                retuned.SetParameters(q);
            }
            for (int i = 0; i < kBlock; ++i)
            {
                const float x = static_cast<float>(0.3 * std::sin(2.0 * kPi * 440.0 * (block * kBlock + i) / 48000.0));
                a[static_cast<std::size_t>(i)] = b[static_cast<std::size_t>(i)] = c[static_cast<std::size_t>(i)] = x;
                al[static_cast<std::size_t>(i)] = bl[static_cast<std::size_t>(i)] = cl[static_cast<std::size_t>(i)] = -x;
            }
            steady.ProcessStereo(a.data(), al.data(), kBlock);
            same.ProcessStereo(b.data(), bl.data(), kBlock);
            retuned.ProcessStereo(c.data(), cl.data(), kBlock);
            for (int i = 0; i < kBlock; ++i)
            {
                identical = identical && a[static_cast<std::size_t>(i)] == b[static_cast<std::size_t>(i)];
                const double step = std::fabs(static_cast<double>(c[static_cast<std::size_t>(i)] - lastC));
                lastC = c[static_cast<std::size_t>(i)];
                if (block >= 4 && block < kChange)
                    steadyStep = std::fmax(steadyStep, step);
                else if (block >= kChange && block < kChange + 2)
                    changeStep = std::fmax(changeStep, step);
            }
        }
        std::printf("Tape parameter change (%s): steady step %.3g, step after a bias change %.3g\n",
                    engine == EngineMode::Physical ? "physical" : "behavioral", steadyStep, changeStep);
        CHECK(identical);
        CHECK(changeStep < 1.25 * steadyStep);
    }
}

void CheckFloatOutputTails()
{
#if defined(__clang__)
#pragma STDC FENV_ACCESS ON
#endif
    struct Sample { double input; float expected; };
    constexpr Sample cases[] = {
        {5.0e-21, 0.0f}, {1.0e-20, 1.0e-20f}, {2.0e-20, 2.0e-20f},
        {1.0e-300, 0.0f}, {std::numeric_limits<double>::denorm_min(), 0.0f}
    };
    for (const auto& sample : cases)
        for (float sign : {-1.0f, 1.0f})
        {
            const volatile double input = sign * sample.input;
            std::feclearexcept(FE_UNDERFLOW);
            const volatile float output = detail::NarrowToFloat(input);
            CHECK(std::fetestexcept(FE_UNDERFLOW) == 0);
            CHECK(output == sign * sample.expected);
        }

    constexpr int fs = 48000, burst = fs / 20, length = burst + 2 * fs;
    Parameters p;
    p.engine = EngineMode::Behavioral;
    p.path = SignalPath::Repro;
    p.noiseEnabled = false;
    p.wowFlutterDepth = 0.0;
    p.amFlutterDepth = 0.0;

    std::vector<float> left(length), right(length), mono(length);
    for (int i = 0; i < burst; ++i)
    {
        left[i] = mono[i] = static_cast<float>(0.25 * std::sin(2.0 * kPi * 4000.0 * i / fs));
        right[i] = -left[i];
    }
    TapeMachine tape;
    tape.Prepare(fs);
    tape.SetParameters(p);
    std::feclearexcept(FE_UNDERFLOW);
    tape.ProcessStereo(left.data(), right.data(), length);
    CHECK(std::fetestexcept(FE_UNDERFLOW) == 0);
    tape.Reset();
    std::feclearexcept(FE_UNDERFLOW);
    tape.ProcessMono(mono.data(), length);
    CHECK(std::fetestexcept(FE_UNDERFLOW) == 0);

    for (const auto* channel : {&left, &right, &mono})
    {
        const auto tail = channel->begin() + burst, end = channel->end();
        CHECK(std::any_of(tail, end, [](float x) { return std::fabs(x) > 1.0e-3f; }));
        for (float x : *channel)
            CHECK(x == 0.0f || std::fabs(x) >= 1.0e-20f);
        CHECK(channel->back() == 0.0f);
    }
}

void CheckEndToEndEnginesPathsAndCrosstalk()
{
    for (EngineMode eng : {EngineMode::Physical, EngineMode::Behavioral})
    {
        for (SignalPath path : {SignalPath::Input, SignalPath::Sync, SignalPath::Repro})
        {
            for (TapeSpeed spd : {TapeSpeed::Ips7_5, TapeSpeed::Ips15, TapeSpeed::Ips30})
            {
                for (TapeFormulation form : {TapeFormulation::Flux185, TapeFormulation::Flux250,
                                             TapeFormulation::Flux355, TapeFormulation::Flux510})
                {
                    TapeMachine tape;
                    tape.Prepare(48000.0);
                    Parameters p;
                    p.engine = eng;
                    p.path = path;
                    p.speed = spd;
                    p.formulation = form;
                    p.wowFlutterDepth = 1.0; // Stress max negative wow excursion
                    p.amFlutterDepth = 1.0;
                    p.flux = 0.7;
                    tape.SetParameters(p);
                    CHECK(tape.LatencySamples() > 0);

                    std::vector<float> l(512), r(512);
                    for (int i = 0; i < 512; ++i)
                    {
                        const float s = static_cast<float>(0.35 * std::sin(2.0 * kPi * 1000.0 * i / 48000.0));
                        l[i] = s;
                        r[i] = -s;
                    }
                    tape.ProcessStereo(l.data(), r.data(), 512);
                    for (int i = 0; i < 512; ++i)
                    {
                        CHECK(std::isfinite(l[i]) && std::fabs(l[i]) < 4.0f);
                        CHECK(std::isfinite(r[i]) && std::fabs(r[i]) < 4.0f);
                    }
                }
            }
        }
    }

    // Mono + silence DC / denormal decay + crosstalk test
    {
        TapeMachine tape;
        tape.Prepare(48000.0);
        Parameters p;
        p.noiseEnabled = false;
        p.crosstalkDb = -40.0;
        p.wowFlutterDepth = 0.0;
        p.amFlutterDepth = 0.0;
        tape.SetParameters(p);

        std::vector<float> l(26400, 0.0f), r(26400, 0.0f);
        for (int i = 0; i < 2400; ++i)
            l[i] = static_cast<float>(0.25 * std::sin(2.0 * kPi * 4000.0 * i / 48000.0));
        tape.ProcessStereo(l.data(), r.data(), 26400);

        // Right channel should receive HF crosstalk bleed while Left is driven
        double rRms = 0.0;
        for (int i = 500; i < 2400; ++i)
            rRms += static_cast<double>(r[i]) * static_cast<double>(r[i]);
        rRms = std::sqrt(rRms / 1900.0);
        CHECK(rRms > 1.0e-4 && rRms < 2.0e-2);

        // After 0.5 s of silence (>9 time constants of 3 Hz DC blocker), DC tail decays cleanly
        double dcTail = 0.0;
        for (int i = 25600; i < 26400; ++i)
            dcTail += static_cast<double>(l[i]);
        dcTail /= 800.0;
        CHECK(std::fabs(dcTail) < 1.0e-3);

        // ProcessMono finite & VU meter responsiveness
        std::vector<float> mono(1024, 0.0f);
        for (int i = 0; i < 1024; ++i)
            mono[i] = static_cast<float>(0.18 * std::sin(2.0 * kPi * 440.0 * i / 48000.0));
        tape.ProcessMono(mono.data(), 1024);
        CHECK(std::isfinite(mono[1023]));
        CHECK(tape.VuDecibelsLeft() > -40.0 && tape.VuDecibelsLeft() < 12.0);
    }
}

} // namespace

int main()
{
    CheckAlignmentAndLayout();
    CheckThruBypass();
    CheckEmphasisCurvesAndCancellation();
    CheckHalfBandOversampler();
    CheckComplementaryCrossovers();
    CheckQuadratureOscStability();
    CheckHarmonicExciterSymmetry();
    CheckJilesAthertonLinearityAndCompression();
    CheckCalibrationEqRetune();
    CheckCalibrationEqPathSwitch();
    CheckPeakingEqRetune();
    CheckParameterChangeKeepsState();
    CheckFloatOutputTails();
    CheckEndToEndEnginesPathsAndCrosstalk();
    return protocodus::dsp::testing::Finish("ProtocodusDSP.Tape");
}
