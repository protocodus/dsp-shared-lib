// Nanoseconds per call of each Math/ function against the C library's, on
// arguments in the range the function is used over, and of Random against
// the forms the products carried; then TapeMachine's cost per stereo frame
// by quality tier. A development-machine figure for choosing between
// implementations, never a pass or fail.

#include "ProtocodusDSP/Filters/Biquad.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Random.h"
#include "ProtocodusDSP/Math/Simd.h"
#include "ProtocodusDSP/Oversampling/PolyphaseHalfband.h"
#include "ProtocodusDSP/Reverbs/AcousticCaptureRoom.h"
#include "ProtocodusDSP/Reverbs/HouseholderRoom.h"
#include "ProtocodusDSP/Reverbs/LongCaptureRoom.h"
#include "ProtocodusDSP/Reverbs/Room.h"
#include "ProtocodusDSP/Reverbs/StudioRoom.h"
#include "ProtocodusDSP/Tape/TapeMachine.h"
#include "ProtocodusDSP/Waveshapers/AdaaShaper.h"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

namespace m = protocodus::dsp::math;

namespace {

volatile double sink = 0.0;

template <typename F, typename Argument>
double NanosecondsPerCall(F f, const std::vector<Argument>& arguments)
{
    double best = 1.0e30;
    for (int round = 0; round < 7; ++round)
    {
        const auto start = std::chrono::steady_clock::now();
        double sum = 0.0;
        for (const auto& x : arguments)
            sum += f(x);
        const auto stop = std::chrono::steady_clock::now();
        sink = sink + sum;
        const double ns = std::chrono::duration<double, std::nano>(stop - start).count() / arguments.size();
        best = ns < best ? ns : best;
    }
    return best;
}

std::vector<double> Range(double from, double to)
{
    std::vector<double> v(1 << 20);
    for (std::size_t i = 0; i < v.size(); ++i)
        v[i] = from + (to - from) * static_cast<double>((i * 2654435761u) % v.size()) / v.size();
    return v;
}

template <typename Fast, typename Lib, typename Argument>
void Row(const char* name, Fast fast, Lib lib, const std::vector<Argument>& arguments)
{
    const double a = NanosecondsPerCall(fast, arguments);
    const double b = NanosecondsPerCall(lib, arguments);
    std::printf("%-13s %7.2f ns   libm %7.2f ns   %5.2fx\n", name, a, b, b / a);
}

template <typename Fast, typename Lib>
void Row(const char* name, Fast fast, Lib lib, double from, double to)
{
    Row(name, fast, lib, Range(from, to));
}

void Atan2Row()
{
    struct Point { double y, x; };
    std::vector<Point> points(1 << 20);
    m::Random random(13);
    for (auto& p : points)
        p = {random.Bipolar(), random.Bipolar()};
    Row("Atan2", [](const Point& p) { return m::Atan2(p.y, p.x); },
        [](const Point& p) { return std::atan2(p.y, p.x); }, points);
}

template <typename Ours, typename Theirs>
void Versus(const char* name, Ours ours, const char* theirName, Theirs theirs)
{
    const auto arguments = Range(0.0, 1.0);
    const double a = NanosecondsPerCall([&](double) { return ours(); }, arguments);
    const double b = NanosecondsPerCall([&](double) { return theirs(); }, arguments);
    std::printf("%-13s %7.2f ns   %s %7.2f ns   %5.2fx\n", name, a, theirName, b, b / a);
}

// Oversampling: nanoseconds per 1x sample (Upsample+Downsample round-trip for
// halfband stages; Decimate for down-only Fast2Decimator2x), buffer-driven.
void OversamplingSection()
{
    namespace os = protocodus::dsp::oversampling;
    constexpr std::size_t kSamples = 1 << 18;
    std::vector<double> dIn(kSamples);
    std::vector<float> fIn(kSamples);
    std::vector<m::Double2> d2In(kSamples);
    std::vector<float> fEven(kSamples), fOdd(kSamples);
    for (std::size_t i = 0; i < kSamples; ++i)
    {
        const double x = 0.35 * std::sin(0.09 * static_cast<double>(i));
        const double y = 0.35 * std::cos(0.13 * static_cast<double>(i));
        dIn[i] = x;
        fIn[i] = static_cast<float>(x);
        d2In[i] = m::Double2::Of(x, y);
        fEven[i] = static_cast<float>(x);
        fOdd[i] = static_cast<float>(y);
    }

    auto benchSamples = [&](auto fn) {
        double best = 1.0e30;
        for (int round = 0; round < 7; ++round)
        {
            const auto start = std::chrono::steady_clock::now();
            const double acc = fn();
            const auto stop = std::chrono::steady_clock::now();
            sink = sink + acc;
            const double ns = std::chrono::duration<double, std::nano>(stop - start).count()
                            / static_cast<double>(kSamples);
            best = ns < best ? ns : best;
        }
        return best;
    };

    os::Hiir19Halfband2x<m::Double2> hiirD2;
    const double hiirD2Ns = benchSamples([&] {
        hiirD2.Reset();
        m::Double2 acc = m::Double2::Splat(0.0);
        for (std::size_t i = 0; i < kSamples; ++i)
        {
            m::Double2 u0 {}, u1 {};
            hiirD2.Upsample(d2In[i], u0, u1);
            acc += hiirD2.Downsample(u0, u1);
        }
        return m::Sum(acc);
    });

    os::Elliptic12Halfband2x<double> ellipD;
    const double ellipDNs = benchSamples([&] {
        ellipD.Reset();
        double acc = 0.0;
        for (std::size_t i = 0; i < kSamples; ++i)
        {
            double u0 = 0.0, u1 = 0.0;
            ellipD.Upsample(dIn[i], u0, u1);
            acc += ellipD.Downsample(u0, u1);
        }
        return acc;
    });

    os::Hiir19Halfband2x<float> hiirF;
    const double hiirFNs = benchSamples([&] {
        hiirF.Reset();
        float acc = 0.0f;
        for (std::size_t i = 0; i < kSamples; ++i)
        {
            float u0 = 0.0f, u1 = 0.0f;
            hiirF.Upsample(fIn[i], u0, u1);
            acc += hiirF.Downsample(u0, u1);
        }
        return static_cast<double>(acc);
    });

    os::Fast2Decimator2x fast2Dec;
    const double fast2Ns = benchSamples([&] {
        fast2Dec.Reset();
        float acc = 0.0f;
        for (std::size_t i = 0; i < kSamples; ++i)
            acc += fast2Dec.Decimate(fEven[i], fOdd[i]);
        return static_cast<double>(acc);
    });

    std::printf("\nOversampling (ns per 1x sample)\n");
    std::printf("%-26s %7.2f ns   (2x Up+Down, stereo Double2)\n", "Hiir19Halfband2x<Double2>", hiirD2Ns);
    std::printf("%-26s %7.2f ns   (2x Up+Down, mono double)\n", "Elliptic12Halfband2x<dbl>", ellipDNs);
    std::printf("%-26s %7.2f ns   (2x Up+Down, mono float)\n", "Hiir19Halfband2x<float>", hiirFNs);
    std::printf("%-26s %7.2f ns   (2x Decimate, mono float)\n", "Fast2Decimator2x", fast2Ns);
}

// TapeMachine: nanoseconds per stereo frame of ProcessStereo(double*) and the
// share of one core that is at the rate, for the rows of Docs/TAPE_MODEL.md,
// section 8. 512-frame blocks of a two-tone input at 0 VU, default
// parameters but for the row's own, best of five passes of one second of
// audio after one to settle. The 0.27.1 figures beside them were measured
// the same way on the same machine before the engine was replaced.
void TapeSection()
{
    namespace tape = protocodus::dsp::tape;
    struct Row
    {
        const char* name;
        tape::SignalPath path;
        tape::QualityMode quality;
        tape::HysteresisSolver solver;
        double was48; // 0.27.1 at 48 kHz, ns per frame; 0 where there was no such row
    };
    const Row rows[] = {
        { "Thru", tape::SignalPath::Thru, tape::QualityMode::Studio, tape::HysteresisSolver::Auto, 0.0 },
        { "Eco, Repro", tape::SignalPath::Repro, tape::QualityMode::Eco, tape::HysteresisSolver::Auto, 697.0 },
        { "Studio, Repro (Nr4)", tape::SignalPath::Repro, tape::QualityMode::Studio, tape::HysteresisSolver::Nr4, 1321.0 },
        { "Studio, Repro, Rk2", tape::SignalPath::Repro, tape::QualityMode::Studio, tape::HysteresisSolver::Rk2, 1321.0 },
        { "Studio, Repro, Rk4", tape::SignalPath::Repro, tape::QualityMode::Studio, tape::HysteresisSolver::Rk4, 0.0 },
        { "Master, Repro (Nr8)", tape::SignalPath::Repro, tape::QualityMode::Master, tape::HysteresisSolver::Auto, 0.0 },
        { "Studio, Input path", tape::SignalPath::Input, tape::QualityMode::Studio, tape::HysteresisSolver::Auto, 0.0 },
    };

    // About 1.47 MB: on the heap, as every caller must hold it.
    const auto machine = std::make_unique<tape::TapeMachine>();
    std::printf("\nTapeMachine (%zu bytes), ns per stereo frame and %% of one core\n", sizeof(tape::TapeMachine));
    std::printf("%-22s %10s %7s   %10s %7s   %s\n", "", "48 kHz", "", "96 kHz", "", "0.27.1 at 48 kHz");
    for (const Row& row : rows)
    {
        double ns[2] = { 0.0, 0.0 };
        int factor[2] = { 0, 0 };
        const double rates[2] = { 48000.0, 96000.0 };
        for (int r = 0; r < 2; ++r)
        {
            const double fs = rates[r];
            constexpr int kBlock = 512;
            const int blocks = static_cast<int>(fs) / kBlock;
            std::vector<double> inLeft(kBlock * static_cast<std::size_t>(blocks)), inRight(inLeft.size());
            for (std::size_t i = 0; i < inLeft.size(); ++i)
            {
                const double t = static_cast<double>(i) / fs;
                inLeft[i] = 0.089 * (std::sin(m::kTwoPi * 220.0 * t) + std::sin(m::kTwoPi * 3100.0 * t));
                inRight[i] = 0.089 * (std::sin(m::kTwoPi * 330.0 * t) + std::sin(m::kTwoPi * 4700.0 * t));
            }
            tape::Parameters p;
            p.path = row.path;
            p.quality = row.quality;
            p.solver = row.solver;
            machine->Prepare(fs);
            machine->SetParameters(p);
            factor[r] = machine->OversamplingFactor();
            std::vector<double> left(kBlock), right(kBlock);
            double best = 1.0e30;
            for (int pass = 0; pass < 6; ++pass)
            {
                const auto start = std::chrono::steady_clock::now();
                double acc = 0.0;
                for (int b = 0; b < blocks; ++b)
                {
                    const std::size_t at = static_cast<std::size_t>(b) * kBlock;
                    for (int i = 0; i < kBlock; ++i)
                    {
                        left[static_cast<std::size_t>(i)] = inLeft[at + static_cast<std::size_t>(i)];
                        right[static_cast<std::size_t>(i)] = inRight[at + static_cast<std::size_t>(i)];
                    }
                    machine->ProcessStereo(left.data(), right.data(), kBlock);
                    acc += left[kBlock - 1] + right[kBlock - 1];
                }
                const auto stop = std::chrono::steady_clock::now();
                sink = sink + acc;
                const double perFrame = std::chrono::duration<double, std::nano>(stop - start).count()
                                      / (static_cast<double>(blocks) * kBlock);
                if (pass > 0 && perFrame < best) // the first pass settles the machine
                    best = perFrame;
            }
            ns[r] = best;
        }
        std::printf("%-22s %7.0f ns %6.2f %%   %7.0f ns %6.2f %%   ", row.name, ns[0], ns[0] * 48000.0 * 1.0e-7, ns[1],
                    ns[1] * 96000.0 * 1.0e-7);
        if (row.was48 > 0.0)
            std::printf("%.0f ns (%.2fx)", row.was48, ns[0] / row.was48);
        else
            std::printf("-");
        std::printf("   [%dx, %dx]\n", row.path == tape::SignalPath::Thru ? 1 : factor[0],
                    row.path == tape::SignalPath::Thru ? 1 : factor[1]);
    }
}

void ReverbsSection()
{
    std::printf("\nReverbs @ 48 kHz, steady-state Process() ns per stereo frame (default ON vs legacy OFF)\n");
    constexpr std::size_t kFrames = 1 << 16;
    std::vector<double> dIn(kFrames);
    std::vector<float> fIn(kFrames);
    for (std::size_t i = 0; i < kFrames; ++i)
    {
        dIn[i] = 0.25 * std::sin(0.073 * static_cast<double>(i));
        fIn[i] = static_cast<float>(dIn[i]);
    }

    auto measure = [&](auto& room, auto resetFn, auto runFn) {
        double best = 1.0e30;
        for (int pass = 0; pass < 7; ++pass)
        {
            resetFn(*room);
            const auto start = std::chrono::steady_clock::now();
            const double acc = runFn(*room);
            const auto stop = std::chrono::steady_clock::now();
            sink = sink + acc;
            const double ns = std::chrono::duration<double, std::nano>(stop - start).count() / static_cast<double>(kFrames);
            if (pass > 0 && ns < best)
                best = ns;
        }
        return best;
    };

    auto report = [&](const char* name, double onNs, double offNs, const char* baseline = "legacy") {
        std::printf("%-24s %7.1f ns (%.2f%%)   %-7s %7.1f ns   %5.2fx\n",
                    name, onNs, onNs * 48000.0 * 1.0e-7, baseline, offNs, onNs / offNs);
    };

    {
        auto rOn = std::make_unique<protocodus::dsp::reverbs::HouseholderRoom>();
        rOn->Prepare(48000.0);
        auto rOff = std::make_unique<protocodus::dsp::reverbs::HouseholderRoom>();
        rOff->SetUseParaunitaryScatter(false);
        rOff->SetUseComplementaryDiffuser(false);
        rOff->Prepare(48000.0);
        auto resetFn = [](auto& r) { r.Reset(); };
        auto runFn = [&](auto& r) {
            double acc = 0.0, l = 0.0, rr = 0.0;
            for (std::size_t i = 0; i < kFrames; ++i) { r.Process(dIn[i], l, rr); acc += l + rr; }
            return acc;
        };
        report("HouseholderRoom", measure(rOn, resetFn, runFn), measure(rOff, resetFn, runFn));
    }
    {
        auto rOn = std::make_unique<protocodus::dsp::reverbs::DiffuseField>();
        rOn->Prepare(protocodus::dsp::reverbs::kLivingRoom, 48000.0);
        auto rOff = std::make_unique<protocodus::dsp::reverbs::DiffuseField>();
        rOff->SetUseParaunitaryScatter(false);
        rOff->Prepare(protocodus::dsp::reverbs::kLivingRoom, 48000.0);
        auto resetFn = [](auto& r) { r.Clear(); };
        auto runFn = [&](auto& r) {
            double acc = 0.0, l = 0.0, rr = 0.0;
            for (std::size_t i = 0; i < kFrames; ++i) { r.Process(dIn[i], l, rr); acc += l + rr; }
            return acc;
        };
        report("StudioRoom::DiffuseField", measure(rOn, resetFn, runFn), measure(rOff, resetFn, runFn));
    }
    {
        auto rOn = std::make_unique<protocodus::dsp::reverbs::MultirateCaptureRoom>();
        rOn->Prepare(48000.0, true, true);
        auto rOff = std::make_unique<protocodus::dsp::reverbs::MultirateCaptureRoom>();
        rOff->SetUseParaunitaryScatter(false);
        rOff->SetUseComplementaryDiffuser(false);
        rOff->Prepare(48000.0, true, true);
        auto resetFn = [](auto& r) { r.Reset(); };
        auto runFn = [&](auto& r) {
            double acc = 0.0; float l = 0.0f, rr = 0.0f;
            for (std::size_t i = 0; i < kFrames; ++i) { r.Process(fIn[i], l, rr); acc += l + rr; }
            return acc;
        };
        report("MultirateCaptureRoom", measure(rOn, resetFn, runFn), measure(rOff, resetFn, runFn));
    }
    {
        auto rOn = std::make_unique<protocodus::dsp::reverbs::LongCaptureRoom>();
        rOn->Prepare(48000.0);
        auto rOff = std::make_unique<protocodus::dsp::reverbs::LongCaptureRoom>();
        rOff->SetUseParaunitaryScatter(false);
        rOff->SetUseComplementaryDiffuser(false);
        rOff->Prepare(48000.0);
        auto resetFn = [](auto& r) { r.Reset(); };
        auto runFn = [&](auto& r) {
            double acc = 0.0, l = 0.0, rr = 0.0;
            for (std::size_t i = 0; i < kFrames; ++i) { r.Process(dIn[i], l, rr); acc += l + rr; }
            return acc;
        };
        report("LongCaptureRoom", measure(rOn, resetFn, runFn), measure(rOff, resetFn, runFn));
    }
    {
        auto rOpt = std::make_unique<protocodus::dsp::reverbs::DiffuseRoom>();
        protocodus::dsp::reverbs::DiffuseRoomConfig optCfg {};
        optCfg.useParaunitaryScatter = true;
        optCfg.useComplementaryDiffuser = true;
        rOpt->Prepare(optCfg, 48000.0);
        auto rDef = std::make_unique<protocodus::dsp::reverbs::DiffuseRoom>();
        rDef->Prepare(48000.0);
        auto resetFn = [](auto& r) { r.Reset(); };
        auto runFn = [&](auto& r) {
            double acc = 0.0; float l = 0.0f, rr = 0.0f;
            for (std::size_t i = 0; i < kFrames; ++i) { r.Process(fIn[i], fIn[i], l, rr); acc += l + rr; }
            return acc;
        };
        report("DiffuseRoom (opt-in)", measure(rOpt, resetFn, runFn), measure(rDef, resetFn, runFn), "default");
    }
}

} // namespace

int main()
{
    Row("Exp2", [](double x) { return m::Exp2(x); }, [](double x) { return std::exp2(x); }, -20.0, 20.0);
    Row("Exp", [](double x) { return m::Exp(x); }, [](double x) { return std::exp(x); }, -20.0, 20.0);
    Row("Log", [](double x) { return m::Log(x); }, [](double x) { return std::log(x); }, 1.0e-3, 1.0e3);
    Row("Log2", [](double x) { return m::Log2(x); }, [](double x) { return std::log2(x); }, 1.0e-3, 1.0e3);
    Row("Log2Fast", [](double x) { return m::Log2Fast(x); }, [](double x) { return std::log2(x); }, 1.0e-3, 1.0e3);
    Row("Log1p", [](double x) { return m::Log1p(x); }, [](double x) { return std::log1p(x); }, -0.5, 4.0);
    Row("Pow", [](double x) { return m::Pow(x, 1.4); }, [](double x) { return std::pow(x, 1.4); }, 1.0e-3, 1.0e3);
    Row("Softplus", [](double x) { return m::Softplus(x); },
        [](double x) { return x > 0 ? x + std::log1p(std::exp(-x)) : std::log1p(std::exp(x)); }, -20.0, 20.0);
    Row("Tanh", [](double x) { return m::Tanh(x); }, [](double x) { return std::tanh(x); }, -4.0, 4.0);
    Row("TanhFast", [](double x) { return m::TanhFast(x); }, [](double x) { return std::tanh(x); }, -4.0, 4.0);
    Row("TanhEstrin", [](double x) { return m::TanhEstrin(x); }, [](double x) { return std::tanh(x); }, -0.62, 0.62);
    Row("Atan", [](double x) { return m::Atan(x); }, [](double x) { return std::atan(x); }, -10.0, 10.0);
    Atan2Row();
    Row("Sin", [](double x) { return m::Sin(x); }, [](double x) { return std::sin(x); }, -10.0, 10.0);
    Row("Cos", [](double x) { return m::Cos(x); }, [](double x) { return std::cos(x); }, -10.0, 10.0);
    Row("SinTurns", [](double p) { return m::SinTurns(p); }, [](double p) { return std::sin(m::kTwoPi * p); }, 0.0, 1.0);
    Row("SinTurnsFast", [](double p) { return m::SinTurnsFast(p); }, [](double p) { return std::sin(m::kTwoPi * p); }, 0.0, 1.0);
    Row("Tan", [](double x) { return m::Tan(x); }, [](double x) { return std::tan(x); }, 0.0, 0.7);

    m::Random random(1);
    std::uint32_t xorshift = 1;
    Versus("Bipolar", [&] { return random.Bipolar(); }, "xorshift32", [&] {
        xorshift ^= xorshift << 13;
        xorshift ^= xorshift >> 17;
        xorshift ^= xorshift << 5;
        return xorshift * (2.0 / 4294967296.0) - 1.0;
    });
    Versus("Gaussian", [&] { return random.Gaussian(); }, "Box-Muller", [&] {
        const double radius = std::sqrt(-2.0 * std::log(random.Uniform()));
        return radius * std::cos(m::kTwoPi * random.Uniform());
    });

    std::vector<protocodus::dsp::filters::Section> sections(1 << 20);
    for (std::size_t i = 0; i < sections.size(); ++i)
    {
        const double u = static_cast<double>((i * 2654435761u) % sections.size()) / sections.size();
        const double db = u < 0.5 ? (-12.0 + 22.0 * u) : (1.0 + 22.0 * (u - 0.5));
        sections[i] = {protocodus::dsp::filters::Shape::HighShelf, 200.0 + 15800.0 * u, 0.4 + 1.6 * u, db};
    }
    Row("PeakDesign",
        [&](const protocodus::dsp::filters::Section& s) {
            const auto f = protocodus::dsp::filters::Design(
                protocodus::dsp::filters::Shape::Peak, s.hertz, s.q, s.decibels, 48000.0);
            return f.b0 + f.b1 + f.b2 + f.a1 + f.a2;
        },
        [&](const protocodus::dsp::filters::Section& s) {
            const double a = std::pow(10.0, s.decibels / 40.0);
            const double w = protocodus::dsp::math::kTwoPi * s.hertz / 48000.0;
            const double cw = std::cos(w), alpha = std::sin(w) / (2.0 * s.q);
            const double invA0 = 1.0 / (1.0 + alpha / a);
            const double b0 = (1.0 + alpha * a) * invA0;
            const double b1 = -2.0 * cw * invA0;
            const double b2 = (1.0 - alpha * a) * invA0;
            const double a1 = b1;
            const double a2 = (1.0 - alpha / a) * invA0;
            return b0 + b1 + b2 + a1 + a2;
        },
        sections);
    Row("ShelfDesign",
        [&](const protocodus::dsp::filters::Section& s) {
            const auto f = protocodus::dsp::filters::Design(s, 48000.0);
            return f.b0 + f.b1 + f.b2 + f.a1 + f.a2;
        },
        [&](const protocodus::dsp::filters::Section& s) {
            const double a = std::pow(10.0, s.decibels / 40.0);
            const double w = protocodus::dsp::math::kTwoPi * s.hertz / 48000.0;
            const double cw = std::cos(w), alpha = std::sin(w) / (2.0 * s.q);
            const double r = 2.0 * std::sqrt(a) * alpha;
            const double invA0 = 1.0 / ((a + 1.0) - (a - 1.0) * cw + r);
            const double b0 = a * ((a + 1.0) + (a - 1.0) * cw + r) * invA0;
            const double b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cw) * invA0;
            const double b2 = a * ((a + 1.0) + (a - 1.0) * cw - r) * invA0;
            const double a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cw) * invA0;
            const double a2 = ((a + 1.0) - (a - 1.0) * cw - r) * invA0;
            return b0 + b1 + b2 + a1 + a2;
        },
        sections);
    Row("LowPassDesign",
        [&](const protocodus::dsp::filters::Section& s) {
            const auto f = protocodus::dsp::filters::Design(
                protocodus::dsp::filters::Shape::LowPass, s.hertz, s.q, 0.0, 48000.0);
            return f.b0 + f.b1 + f.b2 + f.a1 + f.a2;
        },
        [&](const protocodus::dsp::filters::Section& s) {
            const double w = protocodus::dsp::math::kTwoPi * s.hertz / 48000.0;
            const double cw = std::cos(w), alpha = std::sin(w) / (2.0 * s.q);
            const double invA0 = 1.0 / (1.0 + alpha);
            const double b0 = 0.5 * (1.0 - cw) * invA0;
            const double b1 = (1.0 - cw) * invA0;
            const double b2 = b0;
            const double a1 = -2.0 * cw * invA0;
            const double a2 = (1.0 - alpha) * invA0;
            return b0 + b1 + b2 + a1 + a2;
        },
        sections);

    // Block serial cascade speedup: BiquadCascade2/4 vs chained scalar sections.
    {
        constexpr std::size_t kBlock = 4096;
        std::vector<double> dIn(kBlock);
        std::vector<double> dOut(kBlock);
        std::vector<float> fIn(kBlock);
        std::vector<float> fOut(kBlock);
        for (std::size_t i = 0; i < kBlock; ++i)
        {
            dIn[i] = 0.25 * std::sin(0.11 * static_cast<double>(i));
            fIn[i] = static_cast<float>(dIn[i]);
        }

        const auto f0 = protocodus::dsp::filters::Design(protocodus::dsp::filters::Shape::HighPass, 80.0, 0.707, 0.0, 48000.0);
        const auto f1 = protocodus::dsp::filters::Design(protocodus::dsp::filters::Shape::Peak, 1200.0, 1.4, 5.0, 48000.0);
        const auto f2 = protocodus::dsp::filters::Design(protocodus::dsp::filters::Shape::Peak, 3500.0, 2.0, -4.0, 48000.0);
        const auto f3 = protocodus::dsp::filters::Design(protocodus::dsp::filters::Shape::HighShelf, 8000.0, 0.707, 3.0, 48000.0);

        protocodus::dsp::filters::BiquadCascade2 cascade2;
        cascade2.Set(0, f0);
        cascade2.Set(1, f1);
        protocodus::dsp::filters::Biquad scalar2a = f0;
        protocodus::dsp::filters::Biquad scalar2b = f1;

        auto benchBlock = [](auto fn) {
            double best = 1.0e30;
            for (int r = 0; r < 9; ++r)
            {
                const auto start = std::chrono::steady_clock::now();
                double acc = 0.0;
                for (int rep = 0; rep < 256; ++rep)
                    acc += fn();
                const auto stop = std::chrono::steady_clock::now();
                sink = sink + acc;
                const double nsPerSample =
                    std::chrono::duration<double, std::nano>(stop - start).count() / (256.0 * kBlock);
                best = nsPerSample < best ? nsPerSample : best;
            }
            return best;
        };

        const double c2Ns = benchBlock([&] {
            cascade2.ProcessBlock(dIn.data(), dOut.data(), kBlock);
            return dOut[kBlock - 1];
        });
        const double s2Ns = benchBlock([&] {
            for (std::size_t i = 0; i < kBlock; ++i)
                dOut[i] = scalar2b.Process(scalar2a.Process(dIn[i]));
            return dOut[kBlock - 1];
        });
        std::printf("%-13s %7.2f ns   scalar2 %7.2f ns   %5.2fx\n", "Cascade2/smp", c2Ns, s2Ns, s2Ns / c2Ns);

        protocodus::dsp::filters::BiquadCascade4 cascade4;
        cascade4.Set(0, f0);
        cascade4.Set(1, f1);
        cascade4.Set(2, f2);
        cascade4.Set(3, f3);
        protocodus::dsp::filters::Biquad s4a = f0, s4b = f1, s4c = f2, s4d = f3;

        const double c4Ns = benchBlock([&] {
            cascade4.ProcessBlock(fIn.data(), fOut.data(), kBlock);
            return static_cast<double>(fOut[kBlock - 1]);
        });
        const double s4Ns = benchBlock([&] {
            for (std::size_t i = 0; i < kBlock; ++i)
                fOut[i] = static_cast<float>(s4d.Process(s4c.Process(s4b.Process(s4a.Process(fIn[i])))));
            return static_cast<double>(fOut[kBlock - 1]);
        });
        std::printf("%-13s %7.2f ns   scalar4 %7.2f ns   %5.2fx\n", "Cascade4/smp", c4Ns, s4Ns, s4Ns / c4Ns);

        // ProcessCascade: 4 and 8 double sections, bit for bit the Biquad chain.
        const auto f4 = protocodus::dsp::filters::Design(protocodus::dsp::filters::Shape::LowPass, 12000.0, 0.9, 0.0, 48000.0);
        const auto f5 = protocodus::dsp::filters::Design(protocodus::dsp::filters::Shape::Peak, 250.0, 1.1, 2.0, 48000.0);
        const auto f6 = protocodus::dsp::filters::Design(protocodus::dsp::filters::Shape::LowShelf, 150.0, 0.707, -3.0, 48000.0);
        const auto f7 = protocodus::dsp::filters::Design(protocodus::dsp::filters::Shape::Peak, 6000.0, 3.0, 1.5, 48000.0);
        const protocodus::dsp::filters::Biquad designs[8] = { f0, f1, f2, f3, f4, f5, f6, f7 };
        for (const std::size_t sections : { std::size_t(4), std::size_t(8) })
        {
            protocodus::dsp::filters::BiquadCascade2 stages[4];
            protocodus::dsp::filters::Biquad chain[8];
            for (std::size_t k = 0; k < sections; ++k)
            {
                stages[k / 2].Set(static_cast<int>(k % 2), designs[k]);
                chain[k] = designs[k];
            }
            const double cascadeNs = benchBlock([&] {
                protocodus::dsp::filters::ProcessCascade(stages, sections, dIn.data(), dOut.data(), kBlock);
                return dOut[kBlock - 1];
            });
            const double chainNs = benchBlock([&] {
                for (std::size_t i = 0; i < kBlock; ++i)
                {
                    double x = dIn[i];
                    for (std::size_t k = 0; k < sections; ++k)
                        x = chain[k].Process(x);
                    dOut[i] = x;
                }
                return dOut[kBlock - 1];
            });
            std::printf("Cascade x%zu/smp %6.2f ns   chain%zu  %7.2f ns   %5.2fx\n", sections, cascadeNs, sections, chainNs,
                        chainNs / cascadeNs);
        }
    }

    // Barrier-free Float2Fast vs cross-target Float2 on a 24-step dependent FMA recurrence
    // (representative of dual-polarization waveguide string allpass/filter steps).
    {
        constexpr std::size_t kSamples = 1 << 18;
        std::vector<float> in(kSamples);
        for (std::size_t i = 0; i < kSamples; ++i)
            in[i] = 0.25f * std::sin(0.07f * static_cast<float>(i));

        auto benchRecurrence = [&](auto fn) {
            double best = 1.0e30;
            for (int r = 0; r < 9; ++r)
            {
                const auto start = std::chrono::steady_clock::now();
                const float acc = fn();
                const auto stop = std::chrono::steady_clock::now();
                sink = sink + static_cast<double>(acc);
                const double ns = std::chrono::duration<double, std::nano>(stop - start).count() / kSamples;
                best = ns < best ? ns : best;
            }
            return best;
        };

        const double fastNs = benchRecurrence([&] {
            m::Float2Fast a = m::Float2Fast::Splat(0.0f);
            const m::Float2Fast c = m::Float2Fast::Of(0.991f, 0.987f);
            const m::Float2Fast d = m::Float2Fast::Of(0.11f, -0.09f);
            for (std::size_t i = 0; i < kSamples; ++i)
            {
                const m::Float2Fast x = m::Float2Fast::Splat(in[i]);
                for (int k = 0; k < 16; ++k)
                    a = m::MulAdd(x, a, c) - d * a;
            }
            return a[0] + a[1];
        });
        const double strictNs = benchRecurrence([&] {
            m::Float2 a = m::Float2::Splat(0.0f);
            const m::Float2 c = m::Float2::Of(0.991f, 0.987f);
            const m::Float2 d = m::Float2::Of(0.11f, -0.09f);
            for (std::size_t i = 0; i < kSamples; ++i)
            {
                const m::Float2 x = m::Float2::Splat(in[i]);
                for (int k = 0; k < 16; ++k)
                    a = m::MulAdd(x, a, c) - d * a;
            }
            return a[0] + a[1];
        });
        std::printf("%-13s %7.2f ns   Float2  %7.2f ns   %5.2fx\n", "Float2Fast", fastNs, strictNs, strictNs / fastNs);

        // Compare NaN-zeroing FlushTiny(Double2 / Float4) against old Abs<thr ? 0 : x.
        std::vector<m::Double2> dVec(kSamples);
        std::vector<m::Float4> fVec(kSamples);
        for (std::size_t i = 0; i < kSamples; ++i)
        {
            dVec[i] = m::Double2::Of(in[i], (i & 3) == 0 ? 1.0e-120 : -in[i]);
            fVec[i] = m::Float4::Of(in[i], -in[i], (i & 3) == 0 ? 1.0e-25f : 0.2f, 0.5f);
        }
        auto oldFlushD2 = [](m::Double2 x) noexcept {
            return m::Double2::Of(m::Abs(x[0]) < 1.0e-100 ? 0.0 : x[0],
                                  m::Abs(x[1]) < 1.0e-100 ? 0.0 : x[1]);
        };
        auto oldFlushF4 = [](m::Float4 x) noexcept {
            return m::Select(m::Abs(x) < m::Float4::Splat(1.0e-18f), m::Float4::Splat(0.0f), x);
        };
        const double ftD2New = benchRecurrence([&] {
            m::Double2 s = m::Double2::Splat(0.0);
            for (const auto& v : dVec)
                s += m::FlushTiny(v, 1.0e-100);
            return static_cast<float>(s[0] + s[1]);
        });
        const double ftD2Old = benchRecurrence([&] {
            m::Double2 s = m::Double2::Splat(0.0);
            for (const auto& v : dVec)
                s += oldFlushD2(v);
            return static_cast<float>(s[0] + s[1]);
        });
        std::printf("%-13s %7.2f ns   oldCmp  %7.2f ns   %5.2fx\n", "FlushTinyD2", ftD2New, ftD2Old, ftD2Old / ftD2New);

        const double ftF4New = benchRecurrence([&] {
            m::Float4 s = m::Float4::Splat(0.0f);
            for (const auto& v : fVec)
                s += m::FlushTiny(v, 1.0e-18f);
            return s[0] + s[1] + s[2] + s[3];
        });
        const double ftF4Old = benchRecurrence([&] {
            m::Float4 s = m::Float4::Splat(0.0f);
            for (const auto& v : fVec)
                s += oldFlushF4(v);
            return s[0] + s[1] + s[2] + s[3];
        });
        std::printf("%-13s %7.2f ns   oldCmp  %7.2f ns   %5.2fx\n", "FlushTinyF4", ftF4New, ftF4Old, ftF4Old / ftF4New);

        using namespace protocodus::dsp::waveshapers;
        static AdaaTable<1025> adaaTable;
        adaaTable.Build([](double u) { return u / std::sqrt(1.0 + u * u); }, -12.0, 12.0);
        Adaa1Algebraic<double> adaaAlg;
        adaaAlg.Reset();
        Adaa1 adaaTab;
        adaaTab.Reset(adaaTable);

        const double algNs = benchRecurrence([&] {
            double s = 0.0;
            for (const auto& v : dVec)
                s += adaaAlg.Process(v[0]);
            return static_cast<float>(s);
        });
        const double tabNs = benchRecurrence([&] {
            double s = 0.0;
            for (const auto& v : dVec)
                s += adaaTab.Process(adaaTable, v[0]);
            return static_cast<float>(s);
        });
        std::printf("%-13s %7.2f ns   Adaa1Tbl %6.2f ns   %5.2fx\n", "Adaa1Alg", algNs, tabNs, tabNs / algNs);
    }

    // SIMD (Float4 & Double2) vs scalar FastMath throughput (ns per scalar lane).
    {
        constexpr std::size_t kLanes = 1 << 20;
        std::vector<float> fx(kLanes), fy(kLanes);
        std::vector<double> dx(kLanes), dy(kLanes);
        for (std::size_t i = 0; i < kLanes; ++i)
        {
            const double u = static_cast<double>((i * 2654435761u) % kLanes) / static_cast<double>(kLanes);
            dx[i] = -3.0 + 6.0 * u;
            dy[i] = 0.25 + 4.0 * u;
            fx[i] = static_cast<float>(dx[i]);
            fy[i] = static_cast<float>(dy[i]);
        }

        auto benchPerLane = [](auto fn) {
            double best = 1.0e30;
            for (int round = 0; round < 7; ++round)
            {
                const auto start = std::chrono::steady_clock::now();
                const double acc = fn();
                const auto stop = std::chrono::steady_clock::now();
                sink = sink + acc;
                const double ns = std::chrono::duration<double, std::nano>(stop - start).count() / static_cast<double>(kLanes);
                best = ns < best ? ns : best;
            }
            return best;
        };

        std::printf("\nSIMD vs scalar FastMath (ns per lane)\n");
        auto rowF4 = [&](const char* name, auto simdFn, auto scalarFn) {
            const double sNs = benchPerLane([&] {
                m::Float4 acc = m::Float4::Splat(0.0f);
                for (std::size_t i = 0; i < kLanes; i += 4)
                    acc += simdFn(m::Float4::Load(fx.data() + i), m::Float4::Load(fy.data() + i));
                return static_cast<double>(m::Sum(acc));
            });
            const double cNs = benchPerLane([&] {
                float acc = 0.0f;
                for (std::size_t i = 0; i < kLanes; ++i)
                    acc += scalarFn(fx[i], fy[i]);
                return static_cast<double>(acc);
            });
            std::printf("%-13s %7.2f ns   scalar  %7.2f ns   %5.2fx\n", name, sNs, cNs, cNs / sNs);
        };
        auto rowD2 = [&](const char* name, auto simdFn, auto scalarFn) {
            const double sNs = benchPerLane([&] {
                m::Double2 acc = m::Double2::Splat(0.0);
                for (std::size_t i = 0; i < kLanes; i += 2)
                    acc += simdFn(m::Double2::Load(dx.data() + i), m::Double2::Load(dy.data() + i));
                return m::Sum(acc);
            });
            const double cNs = benchPerLane([&] {
                double acc = 0.0;
                for (std::size_t i = 0; i < kLanes; ++i)
                    acc += scalarFn(dx[i], dy[i]);
                return acc;
            });
            std::printf("%-13s %7.2f ns   scalar  %7.2f ns   %5.2fx\n", name, sNs, cNs, cNs / sNs);
        };

        rowF4("F4 Exp", [](m::Float4 x, m::Float4) { return m::Exp(x); }, [](float x, float) { return m::Exp(x); });
        rowF4("F4 Log", [](m::Float4, m::Float4 y) { return m::Log(y); }, [](float, float y) { return m::Log(y); });
        rowF4("F4 Pow", [](m::Float4, m::Float4 y) { return m::Pow(y, 1.4f); }, [](float, float y) { return m::Exp2(1.4f * m::Log2(y)); });
        rowF4("F4 Tanh", [](m::Float4 x, m::Float4) { return m::Tanh(x * 0.2f); }, [](float x, float) { return static_cast<float>(m::Tanh(static_cast<double>(x * 0.2f))); });
        rowF4("F4 SinCos", [](m::Float4 x, m::Float4) { m::Float4 s, c; m::SinCos(x, s, c); return s + c; },
              [](float x, float) { float s, c; m::SinCos(x, s, c); return s + c; });
        rowF4("F4 SinCosTrn", [](m::Float4 x, m::Float4) { m::Float4 s, c; m::SinCosTurns(x, s, c); return s + c; },
              [](float x, float) { double s, c; m::SinCosTurns(static_cast<double>(x), s, c); return static_cast<float>(s + c); });
        rowF4("F4 Tan", [](m::Float4 x, m::Float4) { return m::Tan(x * 0.25f); }, [](float x, float) { return static_cast<float>(m::Tan(static_cast<double>(x * 0.25f))); });
        rowF4("F4 Atan2", [](m::Float4 x, m::Float4 y) { return m::Atan2(x, y); }, [](float x, float y) { return m::Atan2(x, y); });

        rowD2("D2 Exp", [](m::Double2 x, m::Double2) { return m::Exp(x); }, [](double x, double) { return m::Exp(x); });
        rowD2("D2 Log2", [](m::Double2, m::Double2 y) { return m::Log2(y); }, [](double, double y) { return m::Log2(y); });
        rowD2("D2 Tanh", [](m::Double2 x, m::Double2) { return m::Tanh(x * 0.2); }, [](double x, double) { return m::Tanh(x * 0.2); });
        rowD2("D2 TanhFast", [](m::Double2 x, m::Double2) { return m::TanhFast(x * 0.2); }, [](double x, double) { return m::TanhFast(x * 0.2); });
        rowD2("D2 TanhEst", [](m::Double2 x, m::Double2) { return m::TanhEstrin(x * 0.2); }, [](double x, double) { return m::TanhEstrin(x * 0.2); });
        rowD2("D2 Expm1", [](m::Double2 x, m::Double2) { return m::Expm1(x * 0.2); }, [](double x, double) { return m::Expm1(x * 0.2); });
        rowD2("D2 Log1p", [](m::Double2 x, m::Double2) { return m::Log1p(x * 0.08); }, [](double x, double) { return m::Log1p(x * 0.08); });
        rowD2("D2 Sinh", [](m::Double2 x, m::Double2) { return m::Sinh(x); }, [](double x, double) { return m::Sinh(x); });
        rowD2("D2 Cosh", [](m::Double2 x, m::Double2) { return m::Cosh(x); }, [](double x, double) { return m::Cosh(x); });
        rowD2("D2 SinCos", [](m::Double2 x, m::Double2) { m::Double2 s, c; m::SinCos(x, s, c); return s + c; },
              [](double x, double) { double s, c; m::SinCos(x, s, c); return s + c; });
        rowD2("D2 SinCosTrn", [](m::Double2 x, m::Double2) { m::Double2 s, c; m::SinCosTurns(x, s, c); return s + c; },
              [](double x, double) { double s, c; m::SinCosTurns(x, s, c); return s + c; });
        rowD2("D2 Tan", [](m::Double2 x, m::Double2) { return m::Tan(x * 0.25); }, [](double x, double) { return m::Tan(x * 0.25); });
        rowD2("D2 Atan2", [](m::Double2 x, m::Double2 y) { return m::Atan2(x, y); }, [](double x, double y) { return m::Atan2(x, y); });
    }

    OversamplingSection();
    TapeSection();
    ReverbsSection();

    return 0;
}
