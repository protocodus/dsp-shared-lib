// Instantiated freestanding Rack/plug-in compilation & symbol gate.
//
// Includes every library header via the CMake-generated IncludeAll.h, enforces
// compile-time Rack alignment invariants (alignof <= 8) across all stateful DSP
// classes, and instantiates non-inline external-linkage entrypoints across all
// 24 library domains so `-O2` emits real machine code for verification by
// Tools/check_freestanding_symbols.py and ProtocodusDSP.NoLoadTimeGlobals.
//
// Must compile cleanly with:
//   -std=c++17 -O2 -fno-builtin -fno-exceptions -fno-rtti
//   -Wall -Wextra -Werror (-Wglobal-constructors -Wexit-time-destructors on Clang)
// in both default SIMD and -DPROTOCODUSDSP_SCALAR_LANES configurations,
// producing zero libm calls, zero 128-bit/complex compiler-rt helpers,
// zero __cxa_guard_acquire guards, and zero load-time initializer entries.

#include "IncludeAll.h"

namespace protocodus::dsp::gate {

// ---------------------------------------------------------------------------
// 1. Comprehensive Rack heap alignment gate (alignof <= 8)
// ---------------------------------------------------------------------------

// Reverbs
static_assert(alignof(reverbs::Church) <= 8);
static_assert(alignof(reverbs::Church48k) <= 8);
static_assert(alignof(reverbs::ConcertHall) <= 8);
static_assert(alignof(reverbs::ConcertHall48k) <= 8);
static_assert(alignof(reverbs::ConcertHallTankState<4>) <= 8);
static_assert(alignof(reverbs::ConcertHallTankState<1>) <= 8);
static_assert(alignof(reverbs::AcousticCaptureRoom) <= 8);
static_assert(alignof(reverbs::MultirateCaptureRoom) <= 8);
static_assert(alignof(reverbs::HouseholderRoom) <= 8);
static_assert(alignof(reverbs::LongCaptureRoom) <= 8);
static_assert(alignof(reverbs::DiffuseRoom) <= 8);
static_assert(alignof(reverbs::SpringReverb) <= 8);
static_assert(alignof(reverbs::Room) <= 8);
static_assert(alignof(reverbs::DiffuseField) <= 8);

// Modal (2ch and 4ch outputs; 1/4/8 coordinate/lane shapes)
static_assert(alignof(modal::ModalBank<64, 4, 1, 2>) <= 8);
static_assert(alignof(modal::ModalBank<64, 8, 4, 2>) <= 8);
static_assert(alignof(modal::ModalBank<64, 8, 4, 4>) <= 8);
static_assert(alignof(modal::BridgeMobility<16>) <= 8);
static_assert(alignof(modal::BridgeResponse<16>) <= 8);
static_assert(alignof(modal::detail::BodyPair) <= 8);
static_assert(alignof(modal::BodyGeometry) <= 8);
static_assert(alignof(modal::BodyShapeMorph) <= 8);
static_assert(alignof(modal::FretboardAdmittance<4, 4>) <= 8);
static_assert(alignof(modal::SympatheticBank<4, 4>) <= 8);

// Rigs & Amps
static_assert(alignof(rigs::AmpStage) <= 8);
static_assert(alignof(rigs::AmpRig) <= 8);
static_assert(alignof(amps::BritishPreamp) <= 8);
static_assert(alignof(amps::CaliforniaPreamp) <= 8);
static_assert(alignof(amps::HotRodPreamp) <= 8);
static_assert(alignof(amps::BassAmplifier) <= 8);
static_assert(alignof(amps::PushPullAmp) <= 8);
static_assert(alignof(amps::TubeCircuit<8, 4, 2, 2>) <= 8);

// Circuits & Pickups
static_assert(alignof(circuits::PiezoPreamp) <= 8);
static_assert(alignof(circuits::GatedPiezoPreamp) <= 8);
static_assert(alignof(circuits::ReferenceChargeAmp) <= 8);
static_assert(alignof(circuits::SwitchBusPickupNetwork<>) <= 8);
static_assert(alignof(circuits::DualVolumePickupNetwork) <= 8);
static_assert(alignof(circuits::StateSpaceCircuit<6, 2, 1>) <= 8);
static_assert(alignof(circuits::StateSpaceCircuit<20, 1, 1>) <= 8);
static_assert(alignof(circuits::HysteresisPair) <= 8);
static_assert(alignof(circuits::HysteresisQuad) <= 8);
static_assert(alignof(circuits::CoverEddyFilter) <= 8);
static_assert(alignof(pickups::MagneticPickup) <= 8);
static_assert(alignof(pickups::GaussianPluck) <= 8);
static_assert(alignof(pickups::PickRelease) <= 8);

// Microphones, Speakers & Tape
static_assert(alignof(microphones::Microphone) <= 8);
static_assert(alignof(speakers::NonlinearSpeakerPair) <= 8);
static_assert(alignof(speakers::KlippelDriverPair) <= 8);
static_assert(alignof(tape::TapeMachine) <= 8);

// Tubes & Semiconductors
static_assert(alignof(tubes::TriodeModel) <= 8);
static_assert(alignof(tubes::PentodeModel) <= 8);
static_assert(alignof(semiconductors::DiodeModel) <= 8);

// Oversampling
static_assert(alignof(oversampling::Hiir19Halfband2x<math::Double2>) <= 8);
static_assert(alignof(oversampling::Hiir19Halfband2x<float>) <= 8);
static_assert(alignof(oversampling::Elliptic12Halfband2x<double>) <= 8);
static_assert(alignof(oversampling::Fast2Decimator2x) <= 8);
static_assert(alignof(oversampling::Hiir19Decimator2x) <= 8);
static_assert(alignof(oversampling::PolyphaseResampler<math::Double2, 64, 64>) <= 8);
static_assert(alignof(oversampling::PolyphaseResampler<double, 64, 64>) <= 8);
static_assert(alignof(oversampling::PolyphaseResampler<float, 64, 64>) <= 8);

// Filters & Math (Pass C)
static_assert(alignof(filters::OtaCascade) <= 8);
static_assert(alignof(filters::ComplementaryLattice<12>) <= 8);
static_assert(alignof(filters::ComplementaryLattice<20>) <= 8);
static_assert(alignof(filters::LyapunovSvf<float>) <= 8);
static_assert(alignof(filters::LyapunovSvf<double>) <= 8);
static_assert(alignof(filters::LyapunovSvf<math::Double2>) <= 8);
static_assert(alignof(filters::LyapunovLadder4<double>) <= 8);
static_assert(alignof(filters::LyapunovLadder4<math::Double2>) <= 8);
static_assert(alignof(reverbs::ParaunitaryScatter<8, 4>) <= 8);
static_assert(alignof(reverbs::ShimmerFdn<8>) <= 8);
static_assert(alignof(physics::SavNonlinearOscillator) <= 8);
static_assert(alignof(physics::SavModalSystem<16>) <= 8);
static_assert(alignof(waveshapers::ChebyshevPoly<15>) <= 8);
static_assert(alignof(waveshapers::PolyAdaaShaper) <= 8);
static_assert(alignof(circuits::Rosenbrock23<8>) <= 8);
static_assert(alignof(spectral::UnbalancedTransport1D<128>) <= 8);
static_assert(alignof(spatial::AmbisonicEncoder<3>) <= 8);
static_assert(alignof(spatial::MagLsDecoder<3, 64>) <= 8);
static_assert(alignof(control::AperiodicLfo<8>) <= 8);
static_assert(alignof(math::ContractiveBalanceReport) <= 8);
static_assert(alignof(control::DyadicWarp<64>) <= 8);
static_assert(alignof(reverbs::RamanujanMesh<8>) <= 8);
static_assert(alignof(filters::MoogLadder) <= 8);
static_assert(alignof(filters::MoogLadderPair) <= 8);
static_assert(alignof(filters::MoogLadderTanh) <= 8);
static_assert(alignof(filters::MoogLadderTanhPair) <= 8);
static_assert(alignof(control::BoxSum<double, 64>) <= 8);
static_assert(alignof(control::BoxStackFilter<double, 64, 4>) <= 8);
static_assert(alignof(spectral::MixedRadixFft<double, 128>) <= 8);
static_assert(alignof(spectral::ModifiedRealFft<double, 128>) <= 8);
static_assert(alignof(spectral::BitstreamPitchDetector<256>) <= 8);
static_assert(alignof(oversampling::BinomialDecimator2x<double, 4>) <= 8);
static_assert(alignof(oversampling::BinomialDecimator2x<math::Float4, 5>) <= 8);
static_assert(alignof(oversampling::BinomialDecimatorChain<math::Double2, 3, 4>) <= 8);
static_assert(alignof(reverbs::RamanujanMesh<12>) <= 8);
static_assert(alignof(reverbs::RamanujanMesh<16>) <= 8);
static_assert(sizeof(filters::OtaCascade) <= 504);
static_assert(alignof(math::WrightOmegaCache) <= 8);
static_assert(alignof(math::WrightOmegaTable<2048>) <= 8);

// Dynamics & Spectral
static_assert(alignof(dynamics::SlidingMaximum<double, 64>) <= 8);
static_assert(alignof(spectral::LogFrequencyAveragePlan<64>) <= 8);

// ---------------------------------------------------------------------------
// 2. Non-inline external-linkage instantiation probes across all 24 domains
// ---------------------------------------------------------------------------

// Domain 1: Math (scalar + SIMD Float4/Double2 + Complex + Noise + LinearAlgebra)
double ProbeMath(double x, double y, float fx, float fy,
                 math::Random* rng, math::PinkNoise* pink,
                 math::BrownNoise* brown, math::VelvetNoise* velvet,
                 math::GivensQrSolver<4>* qr,
                 math::WrightOmegaCache* omegaCache,
                 math::WrightOmegaTable<2048>* omegaTable) noexcept
{
    double s = 0.0;
    s += math::Exp(x) + math::Exp2(x) + math::Expm1(x) + math::Exp10(x);
    s += math::Log(math::Abs(x) + 1.0) + math::Log2(math::Abs(x) + 1.0)
       + math::Log2Fast(math::Abs(x) + 1.0) + math::Log1p(math::Abs(x))
       + math::Log10(math::Abs(x) + 1.0);
    s += math::Pow(math::Abs(x) + 0.5, y) + math::PowFast(math::Abs(x) + 0.5, y);
    s += math::Softplus(x) + math::Tanh(x) + math::TanhFast(x) + math::TanhEstrin(x);
    s += math::Sinh(x * 0.25) + math::Cosh(x * 0.25) + math::Asinh(x) + math::Atanh(math::Clamp(x, -0.9, 0.9));
    s += math::Sin(x) + math::Cos(x) + math::Tan(x * 0.25) + math::Atan(x) + math::Atan2(y, x);
    s += math::Asin(math::Clamp(x, -0.9, 0.9)) + math::Acos(math::Clamp(x, -0.9, 0.9));
    s += math::SinTurns(x) + math::CosTurns(x) + math::SinTurnsFast(x) + math::CosTurnsFast(x);
    s += math::Cbrt(x) + math::Hypot(x, y) + math::Erfc(x) + math::BesselI0(x * 0.5)
       + math::WrightOmega(x) + math::WrightOmegaFast(x);
    if (omegaCache != nullptr)
        s += math::WrightOmegaFast(x, *omegaCache);
    if (omegaTable != nullptr)
    {
        omegaTable->Prepare();
        s += omegaTable->Eval(x, omegaCache);
        const math::Double2 wp0 = omegaTable->EvalPair(math::Double2::Of(x, y));
        s += math::Sum(wp0);
        if (omegaCache != nullptr)
        {
            math::WrightOmegaCache cacheB = *omegaCache;
            const math::Double2 wp1 = omegaTable->EvalPair(math::Double2::Of(x, y), *omegaCache, cacheB);
            s += math::Sum(wp1);
        }
    }
    s += math::DecibelsToGain(x) + math::GainToDecibels(math::Abs(x) + 1.0e-3);
    s += math::Floor(x) + math::Ceil(x) + math::Round(x) + math::Trunc(x) + static_cast<double>(math::Lround(x));

    float fs = 0.0f, fc = 0.0f;
    math::SinCos(fx, fs, fc);
    s += static_cast<double>(math::Exp(fx) + math::Exp2(fx) + math::Log(math::Abs(fx) + 1.0f)
                           + math::Log2(math::Abs(fx) + 1.0f) + math::Atan2(fy, fx) + fs + fc);

    const math::Double2 d2x = math::Double2::Of(x, y);
    const math::Double2 d2y = math::Double2::Of(math::Abs(y) + 0.5, math::Abs(x) + 0.5);
    math::Double2 d2s {}, d2c {};
    math::SinCos(d2x, d2s, d2c);
    const math::Double2 d2acc = math::Exp(d2x) + math::Expm1(d2x) + math::Log(d2y) + math::Log2(d2y)
                              + math::Log1p(d2y) + math::Pow(d2y, math::Double2::Splat(1.3))
                              + math::Tanh(d2x) + math::TanhFast(d2x) + math::TanhEstrin(d2x)
                              + math::Sinh(d2x * 0.25) + math::Cosh(d2x * 0.25)
                              + math::Tan(d2x * 0.25) + math::Atan(d2x) + math::Atan2(d2x, d2y)
                              + math::FlushTiny(d2s + d2c, 1.0e-100);
    s += math::Sum(d2acc);

    const math::Float4 f4x = math::Float4::Of(fx, fy, fx + 0.2f, fy - 0.3f);
    const math::Float4 f4y = math::Float4::Of(math::Abs(fx) + 0.5f, math::Abs(fy) + 0.5f, 1.2f, 2.3f);
    math::Float4 f4s {}, f4c {};
    math::SinCos(f4x, f4s, f4c);
    math::Float4 f4acc = math::Exp(f4x) + math::Log(f4y) + math::Pow(f4y, 1.4f)
                       + math::Tanh(f4x * 0.2f) + math::Tan(f4x * 0.2f) + math::Atan2(f4x, f4y)
                       + math::FlushTiny(f4s + f4c, 1.0e-18f);
    f4acc = math::Hadamard4(f4acc);
    s += static_cast<double>(math::Sum(f4acc));

    const math::Complex z1 { x, y };
    const math::Complex z2 { math::Abs(y) + 1.0, x };
    const math::Complex zr = math::Exp(z1) + math::Sqrt(z2) + (z1 / z2);
    s += zr.re + zr.im;

    if (rng != nullptr)
        s += rng->Uniform() + rng->Gaussian();
    if (pink != nullptr)
        s += pink->Next();
    if (brown != nullptr)
        s += brown->Next();
    if (velvet != nullptr)
        s += velvet->Next();
    if (qr != nullptr)
    {
        const double row[4] = { x, y, 1.0, 0.5 };
        qr->AddRow(row, x + y, 1.0);
        double sol[4] {};
        if (qr->Solve(sol))
            s += sol[0];
    }
    {
        std::array<std::array<double, 8>, 8> m8 {}, inv8 {};
        double sys8[8][8] {}, rhs8[8] {}, sol8[8] {};
        for (std::size_t i = 0; i < 8; ++i)
        {
            m8[i][i] = 2.0 + x;
            sys8[i][i] = 2.0 + x;
            rhs8[i] = y + static_cast<double>(i);
        }
        if ((math::Inverse<double, 8>(m8, inv8, 1.0e-18)))
            s += inv8[0][0];
        if (math::SolveLinearSystem<8>(sys8, rhs8, sol8, 1.0e-18))
            s += sol8[0];
        std::uint32_t rngWord = 0u;
        s += static_cast<double>(math::SignedXorShift32(rngWord));
        math::XorShift32Noise noise(0u);
        s += noise.Bipolar();
        math::Double2 th[4] { math::Double2::Of(x, y), math::Double2::Of(y, x),
                               math::Double2::Of(x, -y), math::Double2::Of(-x, y) };
        math::Hadamard8Unscaled(th[0], th[1], th[2], th[3]);
        s += math::Sum(th[0]);
        s += static_cast<double>(math::FlushTiny(math::Sanitize(fx, 4.0f), 1.0e-18f));
        s += math::FlushTiny(math::Sanitize(x, 4.0), 1.0e-18);
        math::Double2 st {}, ct {};
        math::SinCosTurns(math::Double2::Of(x, y), st, ct);
        s += math::Sum(st + ct);
        const float balanceRows[8] { fx, fy, -fx, fy, fy, fx, fx, -fy };
        std::int8_t balanceSigns[4] {};
        float balanceSum[2] {};
        s += static_cast<double>(math::BalanceSigns(balanceRows, 4, 2, balanceSigns, balanceSum))
           + static_cast<double>(balanceSigns[3]);

        // ThorpShuffle
        const std::uint32_t thorpIdx = math::ThorpPermuteIndex(3u, 4, math::ThorpRecommendedPasses(4), 0x123456789ull);
        const std::uint32_t thorpInv = math::ThorpInverseIndex(thorpIdx, 4, math::ThorpRecommendedPasses(4), 0x123456789ull);
        float thorpSrc[16] {}, thorpDst[16] {}, thorpOut[16] {};
        thorpSrc[0] = fx;
        thorpSrc[1] = fy;
        math::ThorpShuffle(thorpSrc, thorpDst, 4, 8, 99ull);
        math::ThorpUnshuffle(thorpDst, thorpOut, 4, 8, 99ull);
        s += static_cast<double>(thorpOut[0] + static_cast<float>(thorpInv));

        // UnitaryMixers
        math::Double2 mubVec[6] {
            math::Double2::Of(x, y), math::Double2::Of(y, -x), math::Double2::Of(0.5, 0.25),
            math::Double2::Of(-0.5, 0.75), math::Double2::Of(0.125, -0.25), math::Double2::Of(0.3, 0.4)
        };
        math::TaoCubic6(mubVec);
        math::TaoCubic6Adjoint(mubVec);
        math::Mub6Transition(math::Mub6Basis::Fourier, math::Mub6Basis::Quadratic, mubVec);
        math::Mub6Adjoint(math::Mub6Basis::Fourier, mubVec);
        math::Complex c6[6] { {x, y}, {y, x}, {0.5, -0.5}, {0.2, 0.3}, {-0.1, 0.4}, {0.6, -0.2} };
        math::TaoCubic6(c6);
        math::TaoCubic6Adjoint(c6);
        double real12[12] { x, y, -x, -y, 0.5, 0.25, -0.5, 0.75, 0.1, 0.2, -0.3, 0.4 };
        math::TaoCubic12(real12);
        math::TaoCubic12Adjoint(real12);
        s += math::Sum(mubVec[0]) + c6[0].re + real12[0];

        // ContractiveBalance
        const double cbA[4] { 0.75, 1.5, 0.0, 0.75 };
        const double cbB[2] { 0.0, 1.0 };
        const double cbC[2] { 1.0, 0.0 };
        double cbS[4] {}, cbSInv[4] {}, cbAOut[4] {}, cbBOut[2] {}, cbCOut[2] {};
        math::ContractiveBalanceReport cbRep {};
        double fastNorm = 0.0;
        const bool fastOk = math::detail::IsContractiveFast<4>(cbAOut, 2u, fastNorm);
        if (fastOk)
            s += fastNorm;
        if (math::ComputeContractiveBasis<4>(cbA, 2u, cbS, cbSInv, &cbRep)
            && math::ApplyStateSimilarity<4>(cbA, cbB, cbC, 2u, 1u, 1u, cbS, cbSInv, cbAOut, cbBOut, cbCOut))
        {
            const bool fastBal = math::detail::IsContractiveFast<4>(cbAOut, 2u, fastNorm);
            s += cbRep.balancedSpectralNorm + cbRep.conditionNumber + cbRep.numericalRadius + cbAOut[0] + cbBOut[0] + cbCOut[0]
                + (fastBal ? fastNorm : 0.0);
        }
    }
    {
        const std::uint32_t u32 = math::BitsOf(fx);
        const std::uint64_t u64 = math::BitsOf(x);
        s += static_cast<double>(math::PopCount32(u32) + math::PopCount64(u64)
                                 + math::detail::PopCount32Portable(u32)
                                 + math::detail::PopCount64Portable(u64));
    }
    return s;
}

// Domain 2: Filters (Biquad, IIR, FIR, ZeroPhase, SVF, OTA, Delay, Hilbert, Crossover, Median)
double ProbeFilters(double sampleRate, double x,
                    filters::BiquadCascade2* c2,
                    filters::BiquadCascade4* c4,
                    filters::IirCascade<filters::kIirMaxSections>* iir,
                    filters::SymmetricFir<double, 65>* fir,
                    filters::TptSvf<math::Double2>* svf,
                    filters::OtaSvf* otaSvf,
                    filters::OtaCascade* otaLadder,
                    filters::OtaCascade* otaLadder2,
                    filters::OtaCascade* otaLadder3,
                    filters::OtaCascade* otaLadder4,
                    filters::DelayLine<math::Double2, 256>* delay,
                    filters::HilbertTransformer* hilbert,
                    filters::Lr4ThreeBandSplitter* xover,
                    filters::MovingMedian<double, 15>* median,
                    double* buf, float* fbuf, std::size_t n) noexcept
{
    double acc = 0.0;
    const auto bq = filters::Design(filters::Shape::Peak, 1000.0, 1.2, 3.0, sampleRate);
    if (c2 != nullptr && buf != nullptr && n > 0u)
    {
        c2->Set(0, bq);
        c2->Set(1, bq);
        c2->ProcessBlock(buf, buf, n);
        acc += buf[0];
    }
    if (c4 != nullptr && fbuf != nullptr && n > 0u)
    {
        c4->Set(0, bq);
        c4->ProcessBlock(fbuf, fbuf, n);
        acc += static_cast<double>(fbuf[0]);
    }
    if (iir != nullptr)
    {
        const auto layout = filters::DesignElliptic(filters::IirResponse::LowPass, 4, 1500.0, sampleRate, 0.5, 60.0);
        iir->SetLayout(layout, false);
        acc += iir->Process(x);
        if (buf != nullptr && n >= 16u)
            (void)filters::FiltFilt(layout, buf, buf, n);
    }
    if (fir != nullptr && buf != nullptr && n > 0u)
    {
        double taps[33] {};
        filters::DesignLowPass(taps, 33u, 6000.0, sampleRate, filters::FirWindow::Kaiser, 7.0);
        fir->SetTaps(taps, 33u);
        fir->ProcessBlock(buf, buf, n);
        acc += buf[0];
    }
    if (svf != nullptr)
    {
        const auto sec = filters::TptSvfSection<math::Double2>::Design(
            filters::TptSvfMode::LowPass, math::Double2::Splat(1200.0), math::Double2::Splat(0.707),
            math::Double2::Splat(0.0), sampleRate);
        svf->SetCoefficients(sec);
        acc += math::Sum(svf->Process(math::Double2::Splat(x)));

        const auto cfF = filters::TptSvfCoefficients<float>::FromFrequency(1200.0, 1.414, sampleRate);
        const auto cfD = filters::TptSvfCoefficients<double>::FromFrequency(1200.0, 1.414, sampleRate);
        const auto cfP = filters::TptSvfCoefficients<math::Double2>::FromFrequency(
            math::Double2::Of(1200.0, 2400.0), math::Double2::Splat(1.414), sampleRate);
        float ic1F = 0.0f, ic2F = 0.0f;
        double ic1D = 0.0, ic2D = 0.0;
        math::Double2 ic1P {}, ic2P {};
        acc += static_cast<double>(cfF.Process(static_cast<float>(x), ic1F, ic2F,
                                               [](float v) noexcept { return math::FlushDenormal(v); }).low);
        acc += cfD.Process(x, ic1D, ic2D, [](double v) noexcept { return math::FlushDenormal(v); }).low;
        acc += math::Sum(cfP.Process(math::Double2::Splat(x), ic1P, ic2P,
                                     [](math::Double2 v) noexcept { return math::FlushDenormal(v); }).low);

        filters::OnePoleSectionPair dcPair;
        dcPair.SetDcBlocker(sampleRate, 5.0);
        acc += math::Sum(dcPair.Process(math::Double2::Splat(x)));
        filters::MatchedPolePair mpp;
        mpp.Set(1000.0, 4000.0, sampleRate);
        acc += math::Sum(mpp.Low(math::Double2::Splat(x)));
    }
    if (otaSvf != nullptr)
        acc += otaSvf->Process(x, 1200.0, 0.5, sampleRate, false);
    if (otaLadder != nullptr)
    {
        otaLadder->SeedHistory({ 0.1 * x, -0.05 * x, 0.02 * x }, 2);
        otaLadder->SeedParameterHistory(0.18, 1.5, 6.366286f, true);
        otaLadder->SeedStageNoiseHistory({ { { 1.0e-5, 0.0, 0.0, 0.0 },
                                             { -1.0e-5, 0.0, 0.0, 0.0 },
                                             { 0.5e-5, 0.0, 0.0, 0.0 },
                                             { -0.5e-5, 0.0, 0.0, 0.0 } } }, 3);
        otaLadder->PrepareStageNoise();
        otaLadder->SetStageNoise({ 0.0, 0.0, 0.0, 0.0 });
        acc += filters::OtaCascade::ReconstructInput(x, otaLadder->InputHistory(), 0.5);
        acc += filters::OtaCascade::ClampOmegaStep(x) + otaLadder->LoopHeadroomFor(6.366286);
        acc += otaLadder->LastInput() + otaLadder->PreviousOmegaStep()
             + otaLadder->PreviousFeedback() + otaLadder->PreviousHeadroom()
             + otaLadder->StageNoiseAt()[3][0]
             + static_cast<double>(otaLadder->InputHistoryCount() + otaLadder->StageNoiseHistoryCount())
             + (otaLadder->ParameterHistoryPrimed() && otaLadder->StageNoiseActive() ? 1.0 : 0.0);
        acc += otaLadder->Process(x, 0.15, 0.5);
        acc += otaLadder->Process(x, 0.15, 0.5, 6.366286, nullptr,
                                  filters::OtaLadderTanhMode::Fast,
                                  filters::OtaLadderSolverMode::Rk4Single,
                                  0.0035, true);
        otaLadder->Retime(0.15, 0.075);
    }
    if (otaLadder != nullptr && otaLadder2 != nullptr)
    {
        double o0 = 0.0, o1 = 0.0;
        (void)filters::OtaCascade::TryProcessSettledRk4Pair(
            *otaLadder, x, 0.18, 1.5, 1.0, *otaLadder2, -x, 0.22, 1.8, 1.0, o0, o1);
        (void)filters::OtaCascade::TryProcessSettledMersonPair(
            *otaLadder, x, 2.0, 3.8, 1.0, *otaLadder2, -x, 2.1, 3.9, 1.0, o0, o1);
        filters::OtaCascade::ProcessSettledPair(
            *otaLadder, x, 0.25, 2.0, 1.0, *otaLadder2, -x, 0.25, 2.0, 1.0, o0, o1);
        acc += o0 + o1;
        if (otaLadder3 != nullptr && otaLadder4 != nullptr)
        {
            const std::array<filters::OtaCascade*, 4> quadPtrs { otaLadder, otaLadder2, otaLadder3, otaLadder4 };
            const std::array<double, 4> qIn { x, -x, 0.5 * x, -0.5 * x };
            const std::array<double, 4> qOm { 0.20, 0.21, 0.19, 0.22 };
            const std::array<double, 4> qFb { 1.5, 1.6, 1.4, 1.7 };
            const std::array<double, 4> qHd { 1.0, 1.0, 1.0, 1.0 };
            std::array<double, 4> qOut {};
            (void)filters::OtaCascade::TryProcessSettledQuad(quadPtrs, qIn, qOm, qFb, qHd, qOut);
            (void)filters::OtaCascade::TryProcessSettledMersonQuad(
                quadPtrs, qIn, { 2.0, 2.0, 2.0, 2.0 }, { 3.8, 3.8, 3.8, 3.8 }, qHd, qOut);
            filters::OtaCascade::ProcessSettledQuad(quadPtrs, qIn, qOm, qFb, qHd, qOut);
            acc += qOut[0] + qOut[1] + qOut[2] + qOut[3];
        }
    }
    if (delay != nullptr)
    {
        delay->Write(math::Double2::Splat(x));
        acc += math::Sum(delay->Read(12.35, filters::DelayInterpolation::Lagrange5));
        filters::LazyRing<math::Double2, 256> lazyRing;
        lazyRing.Write(math::Double2::Splat(x));
        filters::CrossfadeTap xtap;
        xtap.Jump(10u);
        xtap.Retarget(20u);
        acc += math::Sum(xtap.Read(lazyRing, 0.05));
    }
    if (hilbert != nullptr)
    {
        const auto a = hilbert->Process(x);
        acc += a.inPhase + a.quadrature;
    }
    if (xover != nullptr)
    {
        xover->Prepare(sampleRate, 250.0, 2500.0);
        const auto bands = xover->Process(math::Double2::Splat(x));
        acc += math::Sum(bands.low + bands.mid + bands.high);
    }
    if (median != nullptr)
    {
        median->Prepare(7u);
        acc += median->Process(x);
    }
    {
        filters::SecondOrderAllpass<math::Double2> ap2;
        acc += math::Sum(ap2.Process(math::Double2::Splat(x), math::Double2::Of(-0.3, -0.4), math::Double2::Of(0.5, 0.6)));
        filters::UnitDcSection<math::Double2> udc2;
        const auto loss = filters::DesignConstantLoss(2.5e-4, 0.012, 3.0e-4, 220.0, sampleRate);
        udc2.Design(loss);
        acc += math::Sum(udc2.Process(math::Double2::Splat(x)));
    }
    {
        filters::ComplementaryLattice<12> lattice;
        float latticeMemory[64] {};
        lattice.SetGeometric(0.0005 * sampleRate, 0.5437, 4);
        float la = 0.0f, lb = 0.0f;
        lattice.ProcessMono(static_cast<float>(x), la, lb, latticeMemory);
        lattice.Process(la, lb, latticeMemory);
        lattice.Reset();
        lattice.Clear(latticeMemory);
        acc += static_cast<double>(la + lb) + static_cast<double>(lattice.Span())
             + (lattice.IsSilent() ? 1.0 : 0.0);
    }
    {
        const auto cqlf = filters::VerifyTptSvfCqlf(0.01, 2.0, 0.05, 1.4, 8);
        filters::LyapunovSvf<double> lsvf;
        lsvf.Prepare(sampleRate);
        lsvf.SetParameters(filters::TptSvfMode::BandPass, 1000.0, 8.0, 0.0);
        acc += lsvf.Process(x) + lsvf.Energy() + (cqlf.stable ? 1.0 : 0.0);

        filters::LyapunovSvf<math::Double2> lsvf2;
        lsvf2.Prepare(sampleRate);
        lsvf2.SetParametersPair(filters::TptSvfMode::LowPass, math::Double2::Of(500.0, 1500.0),
                                math::Double2::Of(1.0, 4.0));
        acc += math::Sum(lsvf2.Process(math::Double2::Splat(x))) + lsvf2.Energy();

        filters::LyapunovLadder4<double> llad;
        llad.Prepare(sampleRate);
        llad.SetParameters(1200.0, 3.2, 1.5);
        acc += llad.Process(x) + llad.Energy();
    }
    {
        filters::Biquad vic = filters::DesignVicanek(filters::Shape::LowPass, 1500.0, 0.9, 3.0, sampleRate);
        filters::Biquad vicPk = filters::DesignVicanek(filters::Shape::Peak, 3000.0, 2.0, -6.0, sampleRate);
        filters::Biquad one = filters::DesignOneSided(filters::Shape::HighPass, 1200.0, 0.8, 2.0, sampleRate);
        filters::Biquad onePk = filters::DesignOneSided(filters::Shape::Peak, 2500.0, 1.5, 4.0, sampleRate);
        filters::Biquad notch = filters::DesignWithMethod(
            filters::BiquadDesignMethod::Cookbook, filters::Shape::Notch, 1000.0, 2.0, 0.0, sampleRate);
        acc += vic.Process(x) + vicPk.Process(x) + one.Process(x) + onePk.Process(x) + notch.Process(x);

        filters::MoogLadder moog;
        moog.Prepare(sampleRate);
        moog.SetCutoff(1200.0);
        moog.SetResonance(0.65);
        moog.SetDrive(1.4);
        moog.SetMode(filters::MoogLadderMode::Lp4);
        moog.SetQuality(filters::MoogLadderQuality::Relinearized);
        acc += moog.Process(x) + (moog.IsSilent() ? 1.0 : 0.0);
        moog.Reset();

        filters::MoogLadderPair moogPair;
        moogPair.Prepare(sampleRate);
        moogPair.SetCutoff(1400.0);
        moogPair.SetResonance(0.5);
        acc += math::Sum(moogPair.Process(math::Double2::Splat(x)));

        filters::MoogLadderTanh moogTanh;
        moogTanh.Prepare(sampleRate);
        moogTanh.SetQuality(filters::MoogLadderQuality::TwoPass);
        acc += moogTanh.Process(x);

        filters::MoogLadderTanhPair moogTanhPair;
        moogTanhPair.Prepare(sampleRate);
        moogTanhPair.SetQuality(filters::MoogLadderQuality::Static);
        acc += math::Sum(moogTanhPair.Process(math::Double2::Splat(x)));
    }
    return acc;
}

// Domain 3: Oversampling (Hiir19, Elliptic12, Fast2, PolyphaseResampler, RateBridge, RateIsland, StereoFir)
double ProbeOversampling(double sampleRate, math::Double2 x, float fx,
                         oversampling::Hiir19Halfband2x<math::Double2>* hiirD2,
                         oversampling::Hiir19Halfband2x<float>* hiirF,
                         oversampling::Elliptic12Halfband2x<double>* ellipD,
                         oversampling::Fast2Decimator2x* fast2,
                         oversampling::Hiir19Decimator2x* hiirDec,
                         oversampling::PolyphaseResampler<math::Double2, 64, 64>* resampler,
                         oversampling::PolyphaseResampler<double, 64, 64>* resamplerD,
                         oversampling::PolyphaseResampler<float, 64, 64>* resamplerF,
                         oversampling::RateBridge<2, 48000u, 32>* bridge,
                         oversampling::RateIsland<math::Double2, 16, 4>* island,
                         oversampling::StereoFirOversampler* firOs,
                         math::Double2* outBuf, double* outBufD, float* outBufF) noexcept
{
    double acc = 0.0;
    if (hiirD2 != nullptr)
    {
        math::Double2 u0 {}, u1 {};
        hiirD2->Upsample(x, u0, u1);
        acc += math::Sum(hiirD2->Downsample(u0, u1));
    }
    if (hiirF != nullptr)
    {
        float u0 = 0.0f, u1 = 0.0f;
        hiirF->Upsample(fx, u0, u1);
        acc += static_cast<double>(hiirF->Downsample(u0, u1));
    }
    if (ellipD != nullptr)
    {
        double u0 = 0.0, u1 = 0.0;
        ellipD->Upsample(x[0], u0, u1);
        acc += ellipD->Downsample(u0, u1);
    }
    if (fast2 != nullptr)
        acc += static_cast<double>(fast2->Decimate(fx, fx * 0.5f));
    if (hiirDec != nullptr)
        acc += static_cast<double>(hiirDec->Decimate(fx, fx * 0.5f));
    if (resampler != nullptr && outBuf != nullptr)
    {
        resampler->Prepare(48000.0, sampleRate, oversampling::ResamplerQuality::High);
        const auto counts = resampler->Process(&x, 1u, outBuf, 4u);
        if (counts.produced > 0u)
            acc += math::Sum(outBuf[0]);
    }
    if (resamplerD != nullptr && outBufD != nullptr)
    {
        const double inD = x[0];
        resamplerD->Prepare(48000.0, sampleRate, oversampling::ResamplerQuality::High);
        const auto counts = resamplerD->Process(&inD, 1u, outBufD, 4u);
        if (counts.produced > 0u)
            acc += outBufD[0];
    }
    if (resamplerF != nullptr && outBufF != nullptr)
    {
        resamplerF->Prepare(48000.0, sampleRate, oversampling::ResamplerQuality::High);
        const auto counts = resamplerF->Process(&fx, 1u, outBufF, 4u);
        if (counts.produced > 0u)
            acc += static_cast<double>(outBufF[0]);
    }
    if (bridge != nullptr)
    {
        bridge->Prepare(sampleRate);
        float inL = fx, inR = -fx, outL = 0.0f, outR = 0.0f;
        const float* inPtrs[2] = { &inL, &inR };
        float* outPtrs[2] = { &outL, &outR };
        bridge->Render(inPtrs, outPtrs, 2, 1, [](const float* const* in, float* const* out, int frames) noexcept {
            for (int i = 0; i < frames; ++i)
            {
                out[0][i] = in[0][i];
                out[1][i] = in[1][i];
            }
        });
        acc += static_cast<double>(outL + outR);
    }
    if (island != nullptr)
    {
        const auto kernel = oversampling::RateIslandKernel<16, 4>::Prepare(sampleRate);
        const math::Double2 y = island->Process(x, kernel, [](math::Double2 s, int) noexcept { return math::TanhFast(s); });
        acc += math::Sum(y);
    }
    if (firOs != nullptr)
    {
        firOs->Reset();
        acc += math::Sum(firOs->Process(x, 2, [](math::Double2 s) noexcept { return s; }));
    }
    {
        oversampling::BinomialDecimator2x<float, 2> bd2;
        oversampling::BinomialDecimator2x<double, 3> bd3;
        oversampling::BinomialDecimator2x<math::Double2, 4> bd4;
        oversampling::BinomialDecimator2x<math::Float4, 5> bd5;
        acc += static_cast<double>(bd2.Process(fx, fx * 0.5f));
        acc += bd3.Process(x[0], x[1]);
        acc += math::Sum(bd4.Process(x, x));
        const math::Float4 vf = math::Float4::Splat(fx);
        const math::Float4 bf = bd5.Process(vf, vf);
        acc += static_cast<double>(bf.v[0]);

        oversampling::BinomialDecimatorChain<double, 3, 4> chain;
        const double in8[8] { x[0], x[1], x[0], x[1], x[0], x[1], x[0], x[1] };
        double out1 = 0.0;
        chain.ProcessBlock(in8, &out1, 1u);
        acc += out1 + chain.GroupDelayInputSamples();
        chain.Reset();
    }
    return acc;
}

// Domain 4: Reverbs
double ProbeReverbs(double sampleRate, float inL, float inR,
                    reverbs::Church* church,
                    reverbs::Church48k* church48,
                    reverbs::ConcertHall* hall,
                    reverbs::ConcertHall48k* hall48,
                    reverbs::ConcertHallTankState<4>* auxTank,
                    reverbs::ConcertHallDesign* auxDesign,
                    reverbs::MultirateCaptureRoom* capture,
                    reverbs::HouseholderRoom* hh,
                    reverbs::LongCaptureRoom* longCap,
                    reverbs::DiffuseRoom* diffuse,
                    reverbs::SpringReverb* spring,
                    reverbs::DiffuseField* field,
                    const reverbs::Room* room,
                    reverbs::AirAbsorption::Filter* air) noexcept
{
    double acc = 0.0;
    if (church != nullptr)
    {
        church->SetSampleRate(sampleRate);
        float rl = 0.0f, rr = 0.0f;
        church->Process(inL, inR, rl, rr);
        acc += static_cast<double>(rl + rr);
    }
    if (church48 != nullptr)
    {
        church48->SetSampleRate(48000.0);
        float rl = 0.0f, rr = 0.0f;
        church48->Process(inL, inR, rl, rr);
        acc += static_cast<double>(rl + rr);
    }
    if (hall != nullptr)
    {
        hall->Prepare(sampleRate);
        hall->SetSize(0.75f, true);
        float ol = 0.0f, orr = 0.0f;
        hall->ProcessBlock(&inL, &inR, &ol, &orr, 1);
        acc += static_cast<double>(ol + orr);
    }
    if (auxTank != nullptr && auxDesign != nullptr)
    {
        auxDesign->Prepare(sampleRate, 4);
        auxDesign->SetSize(0.85f, true);
        float auxFeed[8] { inL, inR, inL, inR, inL, inR, inL, inR };
        float auxOutL[8] {}, auxOutR[8] {};
        const reverbs::ConcertHallTankState<4>::TankTap auxTap { 2, auxOutL, auxOutR };
        auxTank->ProcessChunk(*auxDesign, auxFeed, auxFeed, auxFeed, &auxTap, 1, 8);
        auxDesign->AdvanceBlock(8);
        acc += static_cast<double>(auxOutL[7] + auxOutR[7]);
    }
    if (hall48 != nullptr)
    {
        hall48->Prepare(48000.0);
        float ol = 0.0f, orr = 0.0f;
        hall48->ProcessBlock(&inL, &inR, &ol, &orr, 1);
        acc += static_cast<double>(ol + orr);
    }
    if (capture != nullptr)
    {
        capture->SetUseParaunitaryScatter(true);
        capture->SetUseComplementaryDiffuser(true);
        capture->Prepare(sampleRate);
        float ol = 0.0f, orr = 0.0f;
        capture->Process(inL, ol, orr);
        acc += static_cast<double>(ol + orr);
    }
    if (hh != nullptr)
    {
        hh->SetUseParaunitaryScatter(true);
        hh->SetUseComplementaryDiffuser(true);
        hh->Prepare(sampleRate);
        double ol = 0.0, orr = 0.0;
        hh->Process(static_cast<double>(inL), ol, orr);
        acc += ol + orr;
    }
    if (longCap != nullptr)
    {
        longCap->Prepare(sampleRate);
        double ol = 0.0, orr = 0.0;
        longCap->Process(static_cast<double>(inL), ol, orr);
        acc += ol + orr;
    }
    if (diffuse != nullptr)
    {
        reverbs::DiffuseRoomConfig optCfg {};
        optCfg.useParaunitaryScatter = true;
        optCfg.useComplementaryDiffuser = true;
        diffuse->Prepare(optCfg, sampleRate);
        float ol = 0.0f, orr = 0.0f;
        diffuse->Process(inL, inR, ol, orr);
        acc += static_cast<double>(ol + orr);
    }
    if (spring != nullptr)
    {
        spring->Prepare(sampleRate);
        acc += spring->Process(static_cast<double>(inL));
        float springIn[8] { inL, inR, inL, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        float springOut[8] {};
        spring->ProcessBlock(springIn, springOut, 8);
        acc += static_cast<double>(springOut[7]);
    }
    if (field != nullptr)
    {
        field->SetUseParaunitaryScatter(true);
        field->Prepare(reverbs::kLivingRoom, sampleRate);
        double f0 = 0.0, f1 = 0.0;
        field->Process(static_cast<double>(inL), f0, f1);
        acc += f0 + f1;
    }
    if (room != nullptr)
    {
        acc += room->Volume() + room->Constant() + room->MeanFreePath() + reverbs::Reflection(*room);
    }
    if (air != nullptr)
    {
        reverbs::AirAbsorption model(sampleRate);
        reverbs::AirAbsorptionSections sections {};
        model.Design(8.0, sections);
        acc += static_cast<double>(air->Process(inL, sections));
    }
    {
        reverbs::EarlyReflectionScatter scatter;
        float scatterMem[512] {};
        const std::array<float, 4> gains { 0.7071f, 0.7071f, 0.5f, 0.35355f };
        scatter.PrepareForBudget(sampleRate, 0.002, gains, 1.0);
        scatter.Configure(sampleRate, 0.002, gains);
        scatter.SetScale(1.0);
        acc += static_cast<double>(scatter.Process(inL, scatterMem, gains))
             + static_cast<double>(scatter.MeanGroupDelaySamples())
             + static_cast<double>(reverbs::EarlyReflectionScatter::RequiredSamplesForBudget(sampleRate, 0.002, 1.0));
    }
    {
        reverbs::ParaunitaryScatter<8, 3> pScatter;
        float pStorage[4096] {};
        if (pScatter.PrepareColorless(pStorage, 4096u, sampleRate, 3u))
        {
            float vec[8] { inL, inR, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
            pScatter.Process(vec, vec);
            pScatter.Reset();
            acc += static_cast<double>(vec[0] + vec[7]);
        }
    }
    {
        reverbs::RamanujanMesh<8> mesh;
        mesh.SetDecaySeconds(1.8);
        mesh.SetDampingHz(5500.0);
        mesh.SetSize(0.5);
        mesh.Prepare(sampleRate);
        float mem[8192] {};
        if (mesh.TotalSamples() <= 8192u)
        {
            mesh.Clear(mem);
            float ml = 0.0f, mr = 0.0f;
            mesh.Process(inL, inR, ml, mr, mem);
            mesh.Reset();
            acc += static_cast<double>(ml + mr);
        }
    }
    return acc;
}

double ProbeShimmerFdn(double sampleRate, float inL, float inR,
                       reverbs::ShimmerFdn<8>* shimmer) noexcept
{
    if (shimmer == nullptr)
        return 0.0;
    shimmer->Prepare(sampleRate);
    reverbs::ShimmerFdnConfig cfg {};
    cfg.mode = reverbs::ShimmerMode::Hybrid;
    shimmer->SetConfig(cfg);
    float ol = 0.0f, orr = 0.0f;
    shimmer->Process(inL, inR, ol, orr);
    shimmer->Reset();
    return static_cast<double>(ol + orr);
}

// Domains 5, 6, 7, 8: Amps, Tubes, Semiconductors, Rigs
double ProbeAmpsTubesRigs(double sampleRate, double x, float fx,
                          semiconductors::DiodeModel* diode,
                          tubes::TriodeModel* triode,
                          tubes::PentodeModel* pentode,
                          amps::TubeCircuit<6, 3, 1, 1>* tubeCircuit,
                          amps::TubeCircuit<8, 4, 2, 2>* tubeCircuit8,
                          amps::HotRodPreamp* hotRod,
                          amps::BritishPreamp* british,
                          amps::CaliforniaPreamp* cali,
                          amps::PushPullAmp* powerAmp,
                          amps::BassAmplifier* bassAmp,
                          rigs::AmpRig* rig,
                          rigs::AmpStage* stage) noexcept
{
    double acc = 0.0;
    if (diode != nullptr)
    {
        diode->Prepare(semiconductors::k1N4148, -2.0, 2.0);
        acc += diode->Evaluate(x).current;
    }
    if (triode != nullptr)
    {
        triode->Prepare(tubes::k12AX7);
        acc += triode->Evaluate(x, 180.0).plate;
    }
    if (pentode != nullptr)
    {
        pentode->Prepare(tubes::k6L6GC);
        acc += pentode->Evaluate(-20.0 + x, 400.0, 380.0).plate;
    }
    if (tubeCircuit != nullptr)
    {
        tubeCircuit->Prepare(sampleRate);
        tubeCircuit->Process();
        acc += tubeCircuit->Output(0);
    }
    if (tubeCircuit8 != nullptr)
    {
        tubeCircuit8->Prepare(sampleRate);
        tubeCircuit8->Process();
        acc += tubeCircuit8->Output(0) + tubeCircuit8->Output(1);
    }
    if (hotRod != nullptr)
    {
        hotRod->Prepare(sampleRate, 280.0);
        acc += hotRod->Process(x);
    }
    if (british != nullptr)
    {
        british->Prepare(sampleRate, 280.0);
        acc += british->Process(x);
    }
    if (cali != nullptr)
    {
        cali->Prepare(sampleRate, 280.0);
        acc += cali->Process(x);
    }
    if (powerAmp != nullptr)
    {
        powerAmp->Prepare(sampleRate, 0.002);
        acc += powerAmp->Process(x, 0.002);
    }
    if (bassAmp != nullptr)
    {
        bassAmp->Prepare(sampleRate);
        bassAmp->SetModel(amps::BassModel::SolidPunch);
        double blkIn[4] { x, -x, 0.5 * x, -0.5 * x };
        double blkV[4] {}, blkS[4] {};
        bassAmp->ProcessBlock(blkIn, blkV, 4, blkS);
        acc += bassAmp->Process(x) + blkV[3] + blkS[3] + static_cast<double>(bassAmp->LatencySamples());
    }
    if (rig != nullptr)
    {
        rig->Prepare(sampleRate * 2.0, sampleRate);
        double l = 0.0, r = 0.0;
        rig->Process(x, l, r);
        acc += l + r + static_cast<double>(rig->LatencySamples());
    }
    if (stage != nullptr)
    {
        stage->Prepare(sampleRate);
        float ol = 0.0f, orr = 0.0f;
        stage->Process(&fx, &ol, &orr, 1);
        acc += static_cast<double>(ol + orr);
    }
    return acc;
}

// Domain 9: Tape
double ProbeTape(double sampleRate, double x,
                 tape::TapeMachine* machine,
                 tape::WowFlutterAndAm* wow) noexcept
{
    double acc = 0.0;
    if (machine != nullptr)
    {
        machine->Prepare(sampleRate);
        tape::Parameters p {};
        p.quality = tape::QualityMode::Eco;
        p.path = tape::SignalPath::Repro;
        machine->SetParameters(p);
        double l = x, r = -x;
        machine->ProcessStereo(&l, &r, 1);
        acc += l + r;
    }
    if (wow != nullptr)
    {
        wow->Prepare(sampleRate);
        acc += wow->Process(x, 0.3, 0.2);
    }
    return acc;
}

// Domains 10, 11, 12: Modal, Physics, Spatial
double ProbeModalPhysicsSpatial(double sampleRate, double x, float fx,
                                modal::ModalBank<16, 8, 4, 2>* modalBank,
                                modal::ModalBank<64, 4, 1, 2>* modalBank64s,
                                modal::ModalBank<64, 8, 4, 2>* modalBank64m,
                                modal::ModalBank<64, 8, 4, 4>* modalBank64q,
                                modal::BridgeMobility<8>* bridge,
                                modal::BridgeResponse<16>* bridgeResp,
                                const modal::BodyGeometry* bodyGeo,
                                modal::FretboardAdmittance<4, 4>* fretAdm,
                                modal::SympatheticBank<2, 4>* symp,
                                physics::MalletContact* mallet,
                                physics::StulovUnisonContact* stulov,
                                physics::UnilateralFretObstacle* fretObs,
                                spatial::NearField::Filter* nearField) noexcept
{
    double acc = 0.0;
    if (modalBank != nullptr)
    {
        modalBank->Reset();
        const double part[4] = { 1.0, 0.5, 0.25, 0.1 };
        modalBank->ConfigureMode(0u, 220.0, 1.5, sampleRate, 1.0, part, 4u, 0.5, 0.5);
        double forces[4] = { x, 0.0, 0.0, 0.0 };
        double outL = 0.0, outR = 0.0;
        modalBank->Process(forces, outL, outR);
        acc += outL + outR;
    }
    if (modalBank64s != nullptr)
    {
        modalBank64s->Reset();
        const double part[1] = { 1.0 };
        modalBank64s->ConfigureMode(0u, 196.0, 1.2, sampleRate, 1.0, part, 1u, 0.5, 0.5);
        double force = x, outL = 0.0, outR = 0.0;
        modalBank64s->Process(&force, outL, outR);
        acc += outL + outR;
    }
    if (modalBank64m != nullptr)
    {
        modalBank64m->Reset();
        const double part[4] = { 1.0, 0.5, 0.25, 0.1 };
        modalBank64m->ConfigureMode(0u, 220.0, 1.5, sampleRate, 1.0, part, 4u, 0.5, 0.5);
        double forces[4] = { x, 0.0, 0.0, 0.0 };
        double outL = 0.0, outR = 0.0;
        modalBank64m->Process(forces, outL, outR);
        acc += outL + outR;
    }
    if (modalBank64q != nullptr)
    {
        modalBank64q->Reset();
        const double part[4] = { 1.0, 0.5, 0.25, 0.1 };
        modalBank64q->ConfigureMode(0u, 220.0, 1.5, sampleRate, 1.0, part, 4u, 0.5, 0.5);
        double forces[4] = { x, 0.0, 0.0, 0.0 };
        double pull[4] {};
        modalBank64q->Preload(forces);
        modalBank64q->Preload(forces, 2u);
        modalBank64q->ComputePull(pull);
        modalBank64q->ComputePull(pull, 2u);
        modalBank64q->ComputePullFloat(pull);
        modalBank64q->ComputePullFloat(pull, 2u);
        float strikeShape[64] {};
        strikeShape[0] = 0.5f;
        double outL = 0.0, outR = 0.0, outLQ = 0.0, outRQ = 0.0, strikeVel = 0.0;
        modalBank64q->Process4(forces, outL, outR, outLQ, outRQ, pull, strikeShape, x, &strikeVel);
        acc += outL + outR + outLQ + outRQ + strikeVel + pull[0];
        modalBank64q->RunModesPrecise4(forces, outL, outR, outLQ, outRQ, pull, strikeShape, x, &strikeVel);
        acc += outL + outR + outLQ + outRQ + strikeVel + pull[1];
    }
    if (bridge != nullptr)
    {
        bridge->Reset();
        modal::BridgeDrive drive {};
        drive.incidentHeave = fx;
        drive.impedance0 = 1.0f;
        bridge->Process(drive);
        acc += static_cast<double>(bridge->displacement + bridge->rotation);
    }
    if (bridgeResp != nullptr)
    {
        const float srF = static_cast<float>(sampleRate);
        bridgeResp->Begin(1.0f);
        const auto pole = modal::BridgeResponse<16>::Prewarp(220.0f, 15.0f, srF);
        (void)bridgeResp->Add(pole, 1.0f, 0.1f, 0.2f, true);
        const auto mob = bridgeResp->Evaluate(440.0f, srF, 0.3f, 0.2f);
        acc += mob.normal.re + mob.transfer.im + mob.parallel.re;
    }
    if (bodyGeo != nullptr)
    {
        struct ProbeMode
        {
            float frequency, leftReal, leftImaginary, rightReal, rightImaginary, upperReal, upperImaginary;
        };
        const std::array<ProbeMode, 2> bank {{
            { 100.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.5f, 0.0f },
            { 200.0f, 0.8f, 0.2f, 0.8f, 0.2f, 0.4f, 0.1f },
        }};
        const modal::BodyGeometry scaled {
            bodyGeo->width * 1.05f, bodyGeo->length, bodyGeo->depth * 0.95f,
            bodyGeo->soundhole, bodyGeo->outline
        };
        const modal::BodyShapeMorph morph = modal::MorphStringBody<double>(
            bank, [](float f, bool) noexcept { return f; }, *bodyGeo, scaled, 1.05f, 0.95f);
        acc += static_cast<double>(bodyGeo->Helmholtz() + morph.a0Frequency + morph.t1Level);
    }
    if (fretAdm != nullptr)
    {
        std::array<modal::NeckResonanceSpec, 4> specs {};
        fretAdm->Prepare(sampleRate, specs);
        fretAdm->Reset();
        const modal::FretboardAdmittance<4, 4>::PortVector port { 0.1f, 0.2f, 0.05f, -0.05f };
        fretAdm->SetStringPort(0u, port, 0.8);
        const float push[4] { fx, 0.0f, 0.0f, 0.0f };
        float vel[4] {};
        fretAdm->Move(push, vel);
        fretAdm->BeginContinuous();
        fretAdm->Arrive(port, 0.8f, fx);
        fretAdm->MoveContinuous();
        acc += static_cast<double>(vel[0] + fretAdm->VelocityAt(port))
             + fretAdm->ModeVelocity(0) + fretAdm->ModeVelocity(std::ptrdiff_t { 1 });
    }
    if (symp != nullptr)
    {
        symp->Reset();
        modal::SympatheticBank<2, 4>::SlotParams params {};
        params.frequencyHz = 440.0;
        params.t60Seconds = 2.0;
        symp->ConfigureSlot(0u, 0u, 0u, sampleRate, params);
        math::Float4 outSum {}, outBack {};
        symp->ProcessGroupCoast(0u, 1u, outSum, outBack);
        acc += static_cast<double>(math::Sum(outSum + outBack));
    }
    if (mallet != nullptr)
    {
        mallet->Reset();
        acc += mallet->Step(x);
    }
    if (stulov != nullptr)
    {
        stulov->Reset();
        acc += stulov->Position();
    }
    if (fretObs != nullptr)
    {
        physics::UnilateralFretObstacle::Setup setup {};
        setup.sampleRate = sampleRate;
        fretObs->Prepare(setup);
        setup.stiffness *= 2.0;
        setup.characteristicImpedance = 1.5;
        fretObs->UpdateParameters(setup);
        acc += fretObs->Step(x, 0.0, 1.0) + fretObs->LastTouchSeconds();
    }
    if (nearField != nullptr)
    {
        nearField->Reset();
        spatial::NearField nf(sampleRate);
        const auto head = spatial::MakeHead(0.0875);
        const auto path = spatial::ComputeEarPath(head, { 0.4, 0.5, 0.1 }, 0);
        const auto cue = nf.Design(0.65, path.incidence);
        acc += static_cast<double>(nearField->Process(fx, cue));
    }
    {
        double barShape[modal::kSurfaceRadiationNodes] {};
        for (int i = 0; i < modal::kSurfaceRadiationNodes; ++i)
            barShape[i] = modal::UniformBarShape(1, modal::kSurfaceRadiationTable[i].x);
        const modal::ModalRadiationPaths paths = modal::PrepareModalRadiationPaths(
            0.35, 0.055, modal::ModalRadiationPoint { x * 0.1, -0.04, 0.25 });
        const modal::ModalRadiationCoefficient coeff = modal::ProjectModalSurface(barShape, 440.0, paths);
        acc += coeff.Read(x, static_cast<double>(fx)) + modal::BarDirectRadiationScale(440.0, 0.055);
    }
    {
        physics::SavNonlinearOscillator savOsc;
        savOsc.Prepare(sampleRate);
        physics::SavOscillatorParams p {};
        p.cubicStiffness = 1.0e6;
        p.contactStiffness = 1.0e5;
        savOsc.SetParameters(p);
        savOsc.Excite(0.5);
        acc += savOsc.Step(x) + savOsc.Energy();

        physics::SavModalSystem<8> savModal;
        savModal.Prepare(sampleRate, 3u);
        savModal.SetMode(0u, 220.0, 1.0, 0.001, 1.0);
        savModal.SetMode(1u, 610.0, 2.0, 0.001, -0.5);
        savModal.SetMode(2u, 1180.0, 3.0, 0.001, 0.25);
        savModal.SetNonlinearPotential(1.0e5, 1.0e4, 0.001, 2.0);
        savModal.StrikeContact(0.01);
        acc += savModal.Step() + savModal.Energy();

        spatial::AmbisonicEncoder<3> ambiEnc;
        float sh[16] {};
        ambiEnc.Encode(fx, x, 0.25, sh);
        acc += static_cast<double>(sh[0] + sh[15]);
    }
    return acc;
}

double ProbeMagLsDecoder(double sampleRate, const float* shIn,
                         spatial::MagLsDecoder<3, 64>* decoder) noexcept
{
    if (decoder == nullptr || shIn == nullptr)
        return 0.0;
    decoder->PrepareAnalyticHeadModel(sampleRate, 0.087, 1500.0, true);
    float ol = 0.0f, orr = 0.0f;
    decoder->DecodeSample(shIn, ol, orr);
    float blockShData[16][4] {};
    const float* blockShPtrs[16] {};
    for (std::size_t ch = 0; ch < 16; ++ch)
    {
        blockShData[ch][0] = shIn[ch];
        blockShPtrs[ch] = blockShData[ch];
    }
    float outL[4] {}, outR[4] {};
    decoder->DecodeBlock(blockShPtrs, outL, outR, 4u);
    math::Complex cl {}, cr {};
    decoder->EvaluateDecodedResponse(0.5, 0.1, 8u, cl, cr);
    decoder->Reset();
    return static_cast<double>(ol + orr + outL[3] + outR[3]) + cl.re + cr.im;
}

// Domain 13: Spectral
double ProbeSpectral(double sampleRate, double x, float fx,
                     spectral::ArbitraryFft<double, 64>* arbFft,
                     spectral::NonUniformConvolver<float, 32, 256>* conv,
                     spectral::StereoWola<256>* wola,
                     spectral::GoertzelDetectorPair* goertzel,
                     spectral::Dct<double, 64>* dct,
                     spectral::Mdct<double, 64>* mdct,
                     spectral::MixedRadixFft<double, 128>* mixedFft,
                     spectral::ModifiedRealFft<float, 128>* modRealFft,
                     spectral::BitstreamPitchDetector<256>* pitchDet,
                     double* re, double* im,
                     math::Double2* wolaIn, math::Double2* wolaOut) noexcept
{
    double acc = 0.0;
    if (arbFft != nullptr && re != nullptr && im != nullptr)
    {
        if (arbFft->Prepare(48u))
        {
            arbFft->Forward(re, im);
            arbFft->Inverse(re, im);
            acc += re[0] + im[0];
        }
    }
    if (conv != nullptr)
    {
        conv->Prepare();
        acc += static_cast<double>(conv->ProcessSample(fx));
    }
    if (wola != nullptr && wolaIn != nullptr && wolaOut != nullptr)
    {
        wola->Prepare(128u, 4u);
        wola->ProcessBlockUnity(wolaIn, wolaOut, 16u);
        acc += math::Sum(wolaOut[0]);
    }
    if (goertzel != nullptr)
    {
        goertzel->Prepare(sampleRate, 440.0, 880.0);
        goertzel->ProcessSample(math::Double2::Splat(x));
        acc += math::Sum(goertzel->Magnitude());
    }
    if (dct != nullptr && re != nullptr && im != nullptr)
    {
        dct->Prepare();
        dct->Forward(re, im);
        dct->Inverse(im, re);
        acc += re[0];
    }
    if (mdct != nullptr && re != nullptr && im != nullptr)
    {
        mdct->Prepare(spectral::MdctWindow::Kbd);
        mdct->Forward(re, im);
        mdct->Inverse(im, re);
        acc += re[0];
    }
    if (re != nullptr)
    {
        acc += spectral::BuildKaiserWindow(re, 32u, 6.0);
        acc += spectral::KaiserBetaForBandwidth(2.0, false);
        (void)spectral::ForcePerfectReconstruction(re, 32u, 8u, false);
        const auto moments = spectral::ComputeSpectralMoments(re, 32u, sampleRate);
        acc += moments.centroidHz + spectral::HzToBark(440.0) + spectral::HzToMel(440.0);
    }
    {
        acc += spectral::IsSmoothFftSize(60u) ? 1.0 : 0.0;
        acc += static_cast<double>(spectral::SmoothFftSizeAtLeast(47u) + spectral::SmoothFftSizeAtMost(100u));
        if (mixedFft != nullptr && re != nullptr && im != nullptr && mixedFft->Prepare(60u))
        {
            mixedFft->Forward(re, im);
            mixedFft->Inverse(re, im);
            acc += re[0];
        }
        if (modRealFft != nullptr && modRealFft->Prepare(60u))
        {
            float mIn[60] {};
            float mSpecRe[30] {};
            float mSpecIm[30] {};
            mIn[0] = fx;
            modRealFft->Forward(mIn, mSpecRe, mSpecIm);
            modRealFft->Inverse(mSpecRe, mSpecIm, mIn);
            acc += static_cast<double>(mIn[0]);
        }
        if (pitchDet != nullptr)
        {
            pitchDet->Prepare(sampleRate, 100.0, 2000.0, -40.0);
            (void)pitchDet->Process(fx);
            acc += static_cast<double>(pitchDet->FrequencyHz() + pitchDet->PeriodSamples() + pitchDet->Confidence())
                 + (pitchDet->IsLocked() ? 1.0 : 0.0)
                 + (pitchDet->IsSilent() ? 1.0 : 0.0);
            pitchDet->Reset();
        }
    }
    return acc;
}

double ProbeUnbalancedTransport(spectral::UnbalancedTransport1D<64>* uot,
                                const double* envA, const double* envB, double* out) noexcept
{
    if (uot == nullptr || envA == nullptr || envB == nullptr || out == nullptr)
        return 0.0;
    uot->Prepare(32, 0.005, 0.05, 16, 4);
    uot->Interpolate(envA, envB, 0.5, out);
    uot->Reset();
    return out[0] + out[15];
}

// Domains 14, 15, 16, 17: Circuits, Pickups, Speakers, Microphones
double ProbeCircuitsPickupsSpeakersMics(double sampleRate, double x, float fx,
                                        circuits::StateSpaceCircuit<4, 1, 1>* ss,
                                        circuits::HysteresisPair* hyst,
                                        circuits::IronPair* iron,
                                        circuits::PiezoPreamp* piezo,
                                        circuits::GatedPiezoPreamp* gatedPiezo,
                                        circuits::ReferenceChargeAmp* chargeAmp,
                                        circuits::SwitchBusPickupNetwork<>* switchNet,
                                        circuits::DualVolumePickupNetwork* dualNet,
                                        circuits::CoverEddyFilter* eddy,
                                        pickups::MagneticPickup* magPickup,
                                        speakers::KlippelDriverPair* klippel,
                                        speakers::NonlinearSpeakerPair* nlSpeaker,
                                        speakers::Cone* cone,
                                        microphones::Microphone* mic,
                                        microphones::ProximityMotion* prox) noexcept
{
    double acc = 0.0;
    if (ss != nullptr)
    {
        const double a[4] { -10.0, 2000.0, 0.0, -10.0 };
        const double b[2] { 0.0, 10.0 };
        if (ss->Discretize(sampleRate, a, b, 2, 1, 1))
        {
            math::ContractiveBalanceReport ssRep {};
            (void)ss->BalanceContractive(&ssRep);
            (void)ss->PhysicalSetState(0, x);
            acc += ss->Process(x) + ss->PhysicalState(0) + ssRep.balancedSpectralNorm;
            (void)ss->UnbalanceContractive();
        }
    }
    if (hyst != nullptr)
    {
        circuits::HysteresisCoreSpec spec {};
        hyst->Configure(spec);
        acc += math::Sum(hyst->Process(math::Double2::Splat(x)));
        circuits::HysteresisQuad hystQ;
        hystQ.Configure(spec, -0.04f, 0.04f, -0.02f, 0.02f);
        hystQ.Reset();
        const math::Float4 qOut = hystQ.Process(math::Float4::Splat(fx));
        acc += static_cast<double>(qOut[0] + qOut[1] + qOut[2] + qOut[3]);
    }
    if (iron != nullptr)
    {
        circuits::IronSpec spec {};
        iron->Configure(spec, sampleRate, 0.0);
        math::Double2 io = math::Double2::Splat(x);
        double peak = 0.0;
        iron->ProcessBlock(&io, 1, peak);
        acc += math::Sum(io) + peak;
    }
    if (piezo != nullptr)
    {
        piezo->Prepare(sampleRate);
        acc += piezo->Process(x);
    }
    if (gatedPiezo != nullptr)
    {
        gatedPiezo->Prepare(sampleRate);
        acc += gatedPiezo->Process(x);
    }
    if (chargeAmp != nullptr)
    {
        circuits::ReferencePVDFPatch patch {};
        circuits::ReferenceChargeAmp::Components parts {};
        (void)chargeAmp->Configure(sampleRate, patch, parts);
        acc += chargeAmp->ProcessCharge(x * 1.0e-12);
    }
    if (switchNet != nullptr)
    {
        circuits::SwitchBusPickupNetwork<>::Configuration swCfg {};
        (void)switchNet->SetContractiveBalanced(true);
        if (switchNet->Prepare(sampleRate, swCfg))
        {
            const double emf[3] = { x, 0.0, 0.0 };
            acc += switchNet->Process(emf) + switchNet->State(4);
            (void)switchNet->SetContractiveBalanced(false);
        }
    }
    if (dualNet != nullptr)
    {
        circuits::DualVolumePickupNetwork::Configuration dvCfg {};
        (void)dualNet->SetContractiveBalanced(true);
        if (dualNet->Prepare(sampleRate, dvCfg))
        {
            acc += dualNet->Process(x, -x) + dualNet->State(5);
            (void)dualNet->SetContractiveBalanced(false);
        }
    }
    if (eddy != nullptr)
    {
        eddy->Prepare(sampleRate);
        acc += eddy->Process(x);
    }
    if (magPickup != nullptr)
    {
        magPickup->Prepare(sampleRate, 0.003, 0.0002, 5.0, 1.0, 0.2f);
        float swing = 0.0f, swingTop = 0.0f;
        acc += static_cast<double>(magPickup->Process(fx, 0.0f, 1.0f, 0.0f, 0.5f, swing, swingTop));
        acc += static_cast<double>(magPickup->ProcessTrusted(fx, 0.0f, 1.0f, 0.0f, 0.5f, swing, swingTop));
    }
    {
        const pickups::GaussianPluck pluck(0.25f, 0.02f);
        std::array<float, 32> pluckRing {};
        pluck.Write(pluckRing, 32, fx);
        acc += static_cast<double>(pluckRing[0]);

        const pickups::PickRelease release(0.25f, 0.02f);
        const auto wave = release.At(32, 4);
        const double pole = pickups::PickRelease::SlipPole(sampleRate, 300.0f, fx, 0.1f, 0.65f, 0.001f);
        const auto refGrid = release.ReferenceAt48k(sampleRate, 32, pole, 32.0f, 0.0f, 64);
        acc += static_cast<double>(wave.displacement + wave.velocity + refGrid.position) + refGrid.pole;
    }
    if (klippel != nullptr)
    {
        klippel->Prepare(sampleRate);
        acc += math::Sum(klippel->ProcessSample(math::Double2::Splat(x)));
    }
    if (nlSpeaker != nullptr)
    {
        nlSpeaker->Prepare(sampleRate);
        acc += math::Sum(nlSpeaker->ProcessSample(math::Double2::Splat(x)));
    }
    {
        speakers::HornThroatShock throat;
        throat.Prepare(sampleRate, 1500.0);
        throat.SetFlareCutoff(sampleRate, 1800.0);
        acc += math::Sum(throat.ProcessSample(math::Double2::Splat(x)));
    }
    if (cone != nullptr)
    {
        cone->Prepare(speakers::kATypeCone, speakers::kCelestionAType, sampleRate);
        cone->Process(x);
    }
    if (mic != nullptr)
    {
        mic->Prepare(microphones::kShureSm57, sampleRate);
        acc += mic->Process(x);
    }
    if (prox != nullptr)
    {
        prox->Prepare(sampleRate);
        acc += prox->Process(x);
    }
    acc += circuits::MuLawExpand(circuits::MuLawCompress(x))
         + circuits::ALawExpand(circuits::ALawCompress(x));
    {
        circuits::Rosenbrock23<4> row;
        double st[2] { x, -x };
        auto rhs = [](const double* s, double* f) noexcept {
            f[0] = -10.0 * s[0] + s[1];
            f[1] = -2.0 * s[1] - s[0] * s[0] * s[0];
        };
        auto jac = [](const double* s, double* j) noexcept {
            j[0] = -10.0;
            j[1] = 1.0;
            j[2] = -3.0 * s[0] * s[0];
            j[3] = -2.0;
        };
        (void)row.StepAdaptive(st, 2, 1.0 / sampleRate, 1.0e-5, 4, rhs, jac);
        (void)circuits::ExponentialRosenbrockStep<4>(st, 2, 1.0 / sampleRate, rhs, jac);
        acc += st[0] + st[1];
    }
    return acc;
}

// Domains 18..24: Waveshapers, Dynamics, Effects, Envelopes, Oscillators, Timing, Control
double ProbeRestOfDomains(double sampleRate, double x, float fx,
                          waveshapers::AdaaTable<65>* adaaTable,
                          waveshapers::Adaa1* adaa1,
                          waveshapers::Adaa1Algebraic<double>* adaaAlg,
                          dynamics::OutputStage<2>* outputStage,
                          dynamics::FeedForwardCompressor* comp,
                          dynamics::AnalogLimiter* limiter,
                          dynamics::LoudnessMeter* lufs,
                          dynamics::VuMeterPair* vu,
                          dynamics::StereoPeakGuard<dynamics::PeakRecovery::Decay>* peakGuard,
                          effects::BbdLine<64>* bbd,
                          effects::StereoModDelay<256>* modDelay,
                          effects::PingPongDelay<256>* pingPong,
                          envelopes::AnalogAdsr* adsr,
                          envelopes::RcSampleHold* sh,
                          oscillators::SincStepBuffer<8, 32>* sincStep,
                          oscillators::StringRub* rub,
                          timing::RationalClock* clock,
                          timing::ClockDivider* divider,
                          control::Arpeggiator* arp,
                          control::OnePoleSmoother* smoother,
                          control::CubicSplineDrift* drift) noexcept
{
    double acc = 0.0;
    if (adaaTable != nullptr && adaa1 != nullptr)
    {
        adaaTable->Build([](double u) noexcept { return math::Tanh(u); }, -8.0, 8.0);
        adaa1->Reset(*adaaTable);
        acc += adaa1->Process(*adaaTable, x);
    }
    if (adaaAlg != nullptr)
        acc += adaaAlg->Process(x) + waveshapers::AlgebraicSoftClip4(x, 1.0);
    {
        waveshapers::ChebyshevPoly<11> poly;
        poly.Fit([](double u) noexcept { return math::Tanh(3.0 * u); }, 2.0, 11u);
        waveshapers::PolyAdaaShaper shaper;
        shaper.Configure({});
        acc += shaper.Process(x, poly);
        const math::Double2 yPair = shaper.ProcessPair(math::Double2::Splat(x), poly);
        acc += math::Sum(yPair);
    }
    if (outputStage != nullptr)
    {
        outputStage->Prepare(sampleRate);
        std::array<float, 2> frame { fx, -fx };
        outputStage->Process(frame);
        acc += static_cast<double>(frame[0] + frame[1]);
    }
    if (comp != nullptr)
    {
        comp->Prepare(sampleRate);
        math::Double2 io = math::Double2::Splat(x);
        comp->Process(&io, 1);
        acc += math::Sum(io);
    }
    if (limiter != nullptr)
    {
        limiter->Prepare(sampleRate);
        float outL = 0.0f, outR = 0.0f;
        limiter->Process(fx, -fx, outL, outR);
        acc += static_cast<double>(outL + outR);
    }
    if (lufs != nullptr)
    {
        lufs->Prepare(sampleRate);
        lufs->ProcessSample(x, -x);
        acc += lufs->MomentaryLufs();
    }
    if (vu != nullptr)
    {
        vu->Prepare(sampleRate);
        vu->Push(math::Double2::Splat(x));
        acc += vu->Decibels(0);
    }
    if (peakGuard != nullptr)
        acc += peakGuard->GainFor(x, -x, 0.95, 0.999);
    {
        dynamics::SlidingMaximum<double, 8> sm;
        (void)sm.PushAt(0, x);
        (void)sm.PushAt(1, 2.0 * x);
        sm.ExpireBefore(1);
        acc += sm.Current() + static_cast<double>(sm.CurrentIndex());
        sm.Reset();

        math::Double2 boxSrc[4] { math::Double2::Splat(x), math::Double2::Splat(x * 0.5),
                                  math::Double2::Splat(-x), math::Double2::Splat(x * 0.25) };
        math::Double2 boxDst[4] {};
        math::Double2 boxPre[5] {};
        const int boxLo[4] { 0, 0, 1, 2 };
        const int boxHi[4] { 2, 3, 4, 4 };
        spectral::UniformBoxAveragePair(boxSrc, boxDst, boxPre, 4u, boxLo, boxHi);
        acc += math::Sum(boxDst[1]);
    }
    if (bbd != nullptr)
    {
        bbd->Reset();
        acc += bbd->Process(x, 40000.0, sampleRate);
    }
    if (modDelay != nullptr)
    {
        modDelay->Prepare(sampleRate);
        acc += math::Sum(modDelay->ProcessMix(math::Double2::Splat(x)));
    }
    if (pingPong != nullptr)
    {
        pingPong->Prepare(sampleRate);
        acc += math::Sum(pingPong->ProcessMix(math::Double2::Splat(x)));
    }
    if (adsr != nullptr)
    {
        const auto coeffs = envelopes::AnalogAdsrCoefficients::Design(sampleRate, 0.01, 0.2, 0.5, 0.3);
        adsr->NoteOn();
        acc += adsr->Advance(0.0, 1.0, 0.5, coeffs);
    }
    if (sh != nullptr)
    {
        envelopes::RcHoldTrajectory traj {};
        traj.constant = 1.0;
        traj.exponential = -1.0;
        traj.tau = 0.01;
        sh->Advance(traj, 1.0 / sampleRate);
        acc += sh->Volts() + traj.ThroughOnePole(0.0, 0.001, 0.005);
    }
    if (sincStep != nullptr)
    {
        sincStep->Prepare();
        sincStep->AddStep(0.35, x);
        acc += sincStep->ProcessSample() + oscillators::PolyBlep(0.25, 0.01) + oscillators::PolyBlamp(0.25, 0.01);
    }
    if (rub != nullptr)
    {
        rub->Reset();
        acc += static_cast<double>(rub->Process(0.15f, 0.0005, 0.5, 0.25));
    }
    {
        oscillators::ContactGestures<8> gestures;
        oscillators::ContactGestureProfile profile {};
        profile.seconds = 0.008f;
        profile.colourHz = 1200.0f;
        profile.extraContacts = 2;
        profile.impact = 0.65f;
        profile.equalPulses = true;
        gestures.Trigger(profile, 0.5f, 0, sampleRate);
        acc += static_cast<double>(gestures.Render().force);
    }
    if (clock != nullptr && divider != nullptr)
    {
        clock->Set(1000000, 1, static_cast<int>(sampleRate));
        divider->Reset(0, 64);
        acc += static_cast<double>(divider->CatchUp(clock->Position(1, 0)));
    }
    if (arp != nullptr)
    {
        arp->Prepare(sampleRate);
        arp->NoteOn(60, 100);
        acc += static_cast<double>(arp->TicksUntilEvent());
    }
    if (smoother != nullptr)
    {
        smoother->Prepare(sampleRate, 10.0, 0.0);
        smoother->SetTarget(x);
        acc += smoother->Next();
    }
    if (drift != nullptr)
    {
        drift->Prepare(sampleRate);
        drift->Advance(1u);
        acc += static_cast<double>(drift->Value()[0]);
    }
    const auto gains = control::EvaluateCrossfade(0.35, control::CrossfadeCurveType::EqualPower, 0.5, 0.5, 0.0, false);
    acc += gains.a + gains.b + control::TemperamentCentsForMidiNote(control::HistoricalTemperament::Vallotti, 69);
    acc += static_cast<double>(control::SettlingGlide(fx, 0.5f, 0.05f))
         + control::SettlingGlide(x, 0.5, 0.05);
    const control::AperiodicStep step = control::AperiodicPattern(static_cast<std::uint64_t>(math::RoundToInt64(sampleRate)), 3u);
    acc += static_cast<double>(step.level) + static_cast<double>(step.digit);
    control::AperiodicLfo<8> aperiodic;
    aperiodic.SetBase(5u);
    aperiodic.SetGlide(fx);
    aperiodic.SetWeight(1, fx);
    aperiodic.SetInvert(2, true);
    float aperiodicOut[8] {};
    aperiodic.Evaluate(x * sampleRate, aperiodicOut);
    acc += static_cast<double>(aperiodicOut[0] + aperiodicOut[7]) + static_cast<double>(aperiodic.Raw(3, x));

    const auto w0 = control::DyadicWarp<64>::GeneratorX0();
    const auto w1 = control::DyadicWarp<64>::GeneratorX1();
    control::DyadicWarp<64> wComp, wInv;
    if (control::DyadicWarp<64>::Compose(w0, w1, wComp) && control::DyadicWarp<64>::Invert(wComp, wInv))
    {
        acc += wComp.Evaluate(0.625) + wInv.Inverse(0.375) + wComp.SlopeAt(0.5);
    }
    {
        control::BoxSum<double, 32> boxSum;
        boxSum.Reset();
        acc += boxSum.ReadWrite(x, 8u);

        control::BoxSum<float, 32> boxSumF;
        boxSumF.Reset();
        acc += static_cast<double>(boxSumF.ReadWrite(fx, 8u));

        control::BoxStackFilter<double, 32, 3> boxStack;
        boxStack.Prepare(6u, 3u);
        acc += boxStack.Process(x);
        boxStack.Reset();

        control::BoxStackFilter<float, 32, 3> boxStackF;
        boxStackF.Prepare(6u, 3u);
        acc += static_cast<double>(boxStackF.Process(fx));
        boxStackF.Reset();
    }
    return acc;
}

} // namespace protocodus::dsp::gate
