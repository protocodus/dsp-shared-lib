#pragma once

// Fast O(N log N) Discrete Cosine Transform (DCT-II / DCT-III) and Modified
// Discrete Cosine Transform (MDCT / IMDCT) with exact Time-Domain Aliasing
// Cancellation (TDAC).
//
// References:
//   - J. Makhoul, "A Fast Cosine Transform in One and Two Dimensions", IEEE
//     Trans. ASSP, Vol. 28, No. 1, Feb. 1980, pp. 27-34 (N-point DCT-II /
//     DCT-III via one N-point real FFT).
//   - J. P. Princen and A. B. Bradley, "Analysis/Synthesis Filter Bank Design
//     Based on Time Domain Aliasing Cancellation", IEEE Trans. ASSP, Vol. 34,
//     No. 5, Oct. 1986, pp. 1153-1161.
//   - P. Duhamel, Y. Mahieux, and J. P. Petit, "A Fast Algorithm for the
//     Implementation of Filter Banks Based on 'Time Domain Aliasing
//     Cancellation'", Proc. IEEE ICASSP, 1991, pp. 2209-2212 (N-point MDCT /
//     IMDCT via one (N/4)-point complex FFT).
//   - L. D. Fielder et al., "AC-2 and AC-3: Low-Complexity Transform-Based
//     Audio Coding", AES 1996 (Kaiser-Bessel-Derived KBD window).
//
// Zero heap allocations (heap-allocate large instances), O(1) Reset(),
// NaN/Inf sanitization, zero banned headers (<cmath>/<cstring>/<vector>),
// alignof <= 8.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"
#include "ProtocodusDSP/Spectral/Fft.h"

#include <array>
#include <cstddef>
#include <type_traits>

namespace protocodus::dsp::spectral {

enum class DctNorm
{
    Ortho,   // Orthonormal (unitary): alpha_0 = sqrt(1/N), alpha_{k>0} = sqrt(2/N)
    Unscaled // Makhoul DCT-II sum x[n]*cos(...) & exact inverse (1/N C[0] + 2/N sum C[k]*cos(...))
};

// Makhoul (1980) O(N log N) DCT-II and inverse DCT-III built over
// `RealFft<T, Size>`. Supports both orthonormal (`DctNorm::Ortho`) and
// unscaled (`DctNorm::Unscaled`) conventions where `Inverse(Forward(x)) == x`.
//
// Formulas:
//   DctNorm::Unscaled:
//     Forward: C[k] = sum_{n=0..N-1} x[n] * cos(pi * (2n + 1) * k / (2N))
//     Inverse: x[n] = (1/N)*C[0] + (2/N)*sum_{k=1..N-1} C[k] * cos(pi * (2n + 1) * k / (2N))
//   DctNorm::Ortho:
//     Forward: C[k] = alpha_k * sum_{n=0..N-1} x[n] * cos(pi * (2n + 1) * k / (2N))
//     Inverse: x[n] = sum_{k=0..N-1} alpha_k * C[k] * cos(pi * (2n + 1) * k / (2N))
//     where alpha_0 = sqrt(1/N) and alpha_k = sqrt(2/N) for k >= 1.
template <typename T, std::size_t Size>
class Dct
{
    static_assert(Size >= 16 && (Size & (Size - 1)) == 0,
                  "Dct Size must be a power of two >= 16");

public:
    static constexpr std::size_t kSize = Size;
    static constexpr std::size_t kHalf = Size / 2;

    Dct() noexcept { Prepare(); }

    void Prepare() noexcept
    {
        realFft_.Prepare();
        const double invFourN = 0.25 / static_cast<double>(Size);
        if constexpr (std::is_same<T, float>::value)
        {
            const float step = static_cast<float>(invFourN);
            for (std::size_t k = 0; k < kHalf; k += 4)
            {
                const float base = static_cast<float>(k);
                math::Float4 s = math::Float4::Splat(0.0f);
                math::Float4 c = math::Float4::Splat(1.0f);
                math::SinCosTurns(math::Float4::Of(base, base + 1.0f, base + 2.0f, base + 3.0f) * step, s, c);
                c.Store(twCos_.data() + k);
                s.Store(twSin_.data() + k);
            }
        }
        else
        {
            for (std::size_t k = 0; k < kHalf; k += 2)
            {
                const double base = static_cast<double>(k);
                math::Double2 s = math::Double2::Splat(0.0);
                math::Double2 c = math::Double2::Splat(1.0);
                math::SinCosTurns(math::Double2::Of(base, base + 1.0) * invFourN, s, c);
                twCos_[k] = static_cast<T>(c[0]);
                twCos_[k + 1] = static_cast<T>(c[1]);
                twSin_[k] = static_cast<T>(s[0]);
                twSin_[k + 1] = static_cast<T>(s[1]);
            }
        }
        const double nD = static_cast<double>(Size);
        orthoScale0_ = static_cast<T>(math::Sqrt(1.0 / nD));
        orthoScaleK_ = static_cast<T>(math::Sqrt(2.0 / nD));
        invOrthoScale0_ = static_cast<T>(math::Sqrt(nD));
        invOrthoScaleK_ = static_cast<T>(math::Sqrt(0.5 * nD));
    }

    // Forward DCT-II: `in[0..Size-1]` -> `out[0..Size-1]`.
    // Aliasing `in == out` is safe. Non-finite inputs are sanitized to 0.
    void Forward(const T* in, T* out, DctNorm norm = DctNorm::Ortho) noexcept
    {
        if (in == nullptr || out == nullptr)
            return;

        // Makhoul (1980) Eq. (19) even/odd mirrored permutation.
        for (std::size_t n = 0; n < kHalf; ++n)
        {
            const T even = in[2 * n];
            const T odd = in[2 * n + 1];
            timeScratch_[n] = math::IsFinite(even) ? even : T(0);
            timeScratch_[Size - 1 - n] = math::IsFinite(odd) ? odd : T(0);
        }

        realFft_.Forward(timeScratch_.data(), specRe_.data(), specIm_.data());

        // C[k] = Re(exp(-j * pi * k / (2*N)) * V[k])
        // C[N - k] = -Im(exp(-j * pi * k / (2*N)) * V[k])
        out[0] = specRe_[0];
        out[kHalf] = static_cast<T>(0.5 * math::kSqrt2) * specRe_[kHalf];
        for (std::size_t k = 1; k < kHalf; ++k)
        {
            const T vr = specRe_[k];
            const T vi = specIm_[k];
            const T c = twCos_[k];
            const T s = twSin_[k];
            out[k] = vr * c + vi * s;
            out[Size - k] = vr * s - vi * c;
        }

        if (norm == DctNorm::Ortho)
        {
            out[0] *= orthoScale0_;
            for (std::size_t k = 1; k < Size; ++k)
                out[k] *= orthoScaleK_;
        }
    }

    // Inverse DCT-III: `in[0..Size-1]` -> `out[0..Size-1]`.
    // Exact inverse of `Forward(..., norm)`. Aliasing `in == out` is safe.
    void Inverse(const T* in, T* out, DctNorm norm = DctNorm::Ortho) noexcept
    {
        if (in == nullptr || out == nullptr)
            return;

        const T scale0 = (norm == DctNorm::Ortho) ? invOrthoScale0_ : T(1);
        const T scaleK = (norm == DctNorm::Ortho) ? invOrthoScaleK_ : T(1);

        const T c0 = math::IsFinite(in[0]) ? (in[0] * scale0) : T(0);
        const T cHalf = math::IsFinite(in[kHalf]) ? (in[kHalf] * scaleK) : T(0);

        specRe_[0] = c0;
        specIm_[0] = T(0);
        specRe_[kHalf] = static_cast<T>(math::kSqrt2) * cHalf;
        specIm_[kHalf] = T(0);

        // Invert Z[k] = exp(-j * pi * k / (2*N)) * V[k] where Z[k] = C[k] - j * C[N - k].
        for (std::size_t k = 1; k < kHalf; ++k)
        {
            const T ck = math::IsFinite(in[k]) ? (in[k] * scaleK) : T(0);
            const T cnk = math::IsFinite(in[Size - k]) ? (in[Size - k] * scaleK) : T(0);
            const T c = twCos_[k];
            const T s = twSin_[k];
            specRe_[k] = ck * c + cnk * s;
            specIm_[k] = ck * s - cnk * c;
        }

        realFft_.Inverse(specRe_.data(), specIm_.data(), timeScratch_.data());

        // Undo Makhoul permutation.
        for (std::size_t n = 0; n < kHalf; ++n)
        {
            out[2 * n] = timeScratch_[n];
            out[2 * n + 1] = timeScratch_[Size - 1 - n];
        }
    }

private:
    RealFft<T, Size> realFft_ {};
    std::array<T, kHalf> twCos_ {};
    std::array<T, kHalf> twSin_ {};
    std::array<T, Size> timeScratch_ {};
    std::array<T, RealFft<T, Size>::kBins> specRe_ {};
    std::array<T, RealFft<T, Size>::kBins> specIm_ {};
    T orthoScale0_ = T(1);
    T orthoScaleK_ = T(1);
    T invOrthoScale0_ = T(1);
    T invOrthoScaleK_ = T(1);
};

static_assert(alignof(Dct<double, 64>) <= 8, "Dct alignment must stay <= 8 bytes for Rack heap");
static_assert(alignof(Dct<float, 64>) <= 8, "Dct alignment must stay <= 8 bytes for Rack heap");

enum class MdctWindow
{
    Sine, // Princen-Bradley sine window: sin(pi * (n + 0.5) / N)
    Kbd   // Fielder et al. / AAC Kaiser-Bessel-Derived window (parameterized by alpha)
};

// Princen-Bradley (1986) fast O(N log N) MDCT / IMDCT filterbank with exact
// Time-Domain Aliasing Cancellation (TDAC) and Sine or KBD windows.
//
// `BlockSize` is the full analysis/synthesis frame length N = 2*M (power of
// two >= 32). Each hop advances by `kHopSize = BlockSize / 2` samples and
// produces `kBins = BlockSize / 2` real MDCT coefficients.
//
// Formulas (M = BlockSize / 2):
//   Forward MDCT: X[k] = sum_{n=0..2M-1} x_w[n] * cos(pi/M * (n + 0.5 + M/2) * (k + 0.5))
//   Inverse IMDCT: y[n] = (2/M) * sum_{k=0..M-1} X[k] * cos(pi/M * (n + 0.5 + M/2) * (k + 0.5))
//   With Princen-Bradley window w (symmetric and w[n]^2 + w[n + M]^2 == 1),
//   streaming ForwardHop -> InverseHop yields exact perfect reconstruction
//   with latency `LatencySamples() == kHopSize`.
template <typename T, std::size_t BlockSize>
class Mdct
{
    static_assert(BlockSize >= 32 && (BlockSize & (BlockSize - 1)) == 0,
                  "Mdct BlockSize must be a power of two >= 32");

public:
    static constexpr std::size_t kBlockSize = BlockSize;
    static constexpr std::size_t kHopSize = BlockSize / 2;
    static constexpr std::size_t kBins = BlockSize / 2;
    static constexpr std::size_t kQuarter = BlockSize / 4;
    static constexpr double kDefaultKbdAlpha = 4.0; // [spec] MPEG-2 AAC long-block KBD alpha
    static constexpr double kSilenceThreshold = 1.0e-12; // [estimate] streaming hop silence floor

    Mdct() noexcept { Prepare(MdctWindow::Sine, kDefaultKbdAlpha); }

    // Configure Princen-Bradley window (`Sine` or `Kbd` with parameter `kbdAlpha`,
    // where Kaiser prototype beta = pi * kbdAlpha). Setup-time only.
    void Prepare(MdctWindow windowType = MdctWindow::Sine, double kbdAlpha = kDefaultKbdAlpha) noexcept
    {
        windowType_ = windowType;
        kbdAlpha_ = (math::IsFinite(kbdAlpha) && kbdAlpha >= 0.0) ? kbdAlpha : kDefaultKbdAlpha;

        quarterFft_.Prepare();

        // Precompute DCT-IV pre/post twiddles for L = BlockSize / 4:
        //   exp(-j * pi / (2*L) * (r + 1/8)) = exp(-j * 2*pi * (r + 0.125) / (4*L))
        const double invFourL = 1.0 / static_cast<double>(BlockSize);
        if constexpr (std::is_same<T, float>::value)
        {
            const float step = static_cast<float>(invFourL);
            for (std::size_t r = 0; r < kQuarter; r += 4)
            {
                const float base = static_cast<float>(r) + 0.125f;
                math::Float4 s = math::Float4::Splat(0.0f);
                math::Float4 c = math::Float4::Splat(1.0f);
                math::SinCosTurns(math::Float4::Of(base, base + 1.0f, base + 2.0f, base + 3.0f) * step, s, c);
                c.Store(twCos_.data() + r);
                s.Store(twSin_.data() + r);
            }
        }
        else
        {
            for (std::size_t r = 0; r < kQuarter; r += 2)
            {
                const double base = static_cast<double>(r) + 0.125;
                math::Double2 s = math::Double2::Splat(0.0);
                math::Double2 c = math::Double2::Splat(1.0);
                math::SinCosTurns(math::Double2::Of(base, base + 1.0) * invFourL, s, c);
                twCos_[r] = static_cast<T>(c[0]);
                twCos_[r + 1] = static_cast<T>(c[1]);
                twSin_[r] = static_cast<T>(s[0]);
                twSin_[r + 1] = static_cast<T>(s[1]);
            }
        }

        BuildWindowTable();
        Reset();
    }

    // O(1) audio-thread-safe reset via lazy validity flags (zero buffer scan).
    void Reset() noexcept
    {
        hasPrevIn_ = false;
        hasPrevOut_ = false;
        prevInSilent_ = true;
        prevOutSilent_ = true;
    }

    // Setup-time physical zeroing of overlap buffers.
    void Clear() noexcept
    {
        Reset();
        prevIn_.fill(T(0));
        prevOut_.fill(T(0));
    }

    // Block forward MDCT: `frameIn[0..BlockSize-1]` -> `mdctOut[0..kBins-1]`.
    // When `applyWindow` is true, applies the configured Princen-Bradley window.
    void Forward(const T* frameIn, T* mdctOut, bool applyWindow = true) noexcept
    {
        if (frameIn == nullptr || mdctOut == nullptr)
            return;

        for (std::size_t n = 0; n < BlockSize; ++n)
        {
            const T v = math::IsFinite(frameIn[n]) ? frameIn[n] : T(0);
            frameScratch_[n] = applyWindow ? (v * window_[n]) : v;
        }

        // Fold 2M samples into M-point DCT-IV input u[0..M-1] (M = 2*L).
        constexpr std::size_t L = kQuarter;
        for (std::size_t r = 0; r < L; ++r)
        {
            folded_[r] = -frameScratch_[3 * L - 1 - r] - frameScratch_[3 * L + r];
            folded_[L + r] = frameScratch_[r] - frameScratch_[2 * L - 1 - r];
        }

        ComputeDct4(folded_.data(), mdctOut, T(1));
    }

    // Block inverse IMDCT: `mdctIn[0..kBins-1]` -> `frameOut[0..BlockSize-1]`.
    // When `applyWindow` is true, multiplies output by the Princen-Bradley
    // synthesis window ready for 50%-overlap TDAC addition.
    void Inverse(const T* mdctIn, T* frameOut, bool applyWindow = true) noexcept
    {
        if (mdctIn == nullptr || frameOut == nullptr)
            return;

        for (std::size_t k = 0; k < kBins; ++k)
            specScratch_[k] = math::IsFinite(mdctIn[k]) ? mdctIn[k] : T(0);

        const T scale = T(2) / static_cast<T>(kBins);
        ComputeDct4(specScratch_.data(), folded_.data(), scale);

        // Unfold M-point DCT-IV output v[0..M-1] via exact transpose of forward fold.
        constexpr std::size_t L = kQuarter;
        for (std::size_t r = 0; r < L; ++r)
        {
            const T vr = folded_[r];
            const T vlr = folded_[L + r];
            frameOut[r] = vlr;
            frameOut[2 * L - 1 - r] = -vlr;
            frameOut[3 * L - 1 - r] = -vr;
            frameOut[3 * L + r] = -vr;
        }

        if (applyWindow)
        {
            for (std::size_t n = 0; n < BlockSize; ++n)
                frameOut[n] *= window_[n];
        }
    }

    // Streaming analysis hop: accepts `hopIn[0..kHopSize-1]`, combines with the
    // previous hop (or zeros immediately after `Reset()`), and outputs
    // `mdctOut[0..kBins-1]`.
    void ForwardHop(const T* hopIn, T* mdctOut) noexcept
    {
        if (hopIn == nullptr || mdctOut == nullptr)
            return;

        for (std::size_t n = 0; n < kHopSize; ++n)
            frameScratch_[n] = hasPrevIn_ ? prevIn_[n] : T(0);
        bool hopActive = false;
        for (std::size_t n = 0; n < kHopSize; ++n)
        {
            const T v = math::IsFinite(hopIn[n]) ? hopIn[n] : T(0);
            frameScratch_[kHopSize + n] = v;
            prevIn_[n] = v;
            if (math::Abs(static_cast<double>(v)) > kSilenceThreshold)
                hopActive = true;
        }
        hasPrevIn_ = true;
        prevInSilent_ = !hopActive;

        Forward(frameScratch_.data(), mdctOut, true);
    }

    // Streaming TDAC synthesis hop: accepts `mdctIn[0..kBins-1]`, computes the
    // windowed IMDCT, overlap-adds with the previous hop's second half (or zeros
    // immediately after `Reset()`), and emits `hopOut[0..kHopSize-1]`.
    void InverseHop(const T* mdctIn, T* hopOut) noexcept
    {
        if (mdctIn == nullptr || hopOut == nullptr)
            return;

        Inverse(mdctIn, frameScratch_.data(), true);

        bool tailActive = false;
        for (std::size_t n = 0; n < kHopSize; ++n)
        {
            const T prev = hasPrevOut_ ? prevOut_[n] : T(0);
            hopOut[n] = prev + frameScratch_[n];
            const T tail = frameScratch_[kHopSize + n];
            prevOut_[n] = tail;
            if (math::Abs(static_cast<double>(tail)) > kSilenceThreshold)
                tailActive = true;
        }
        hasPrevOut_ = true;
        prevOutSilent_ = !tailActive;
    }

    // True when both analysis and synthesis overlap histories are silent
    // (drains within at most 2 consecutive all-zero streaming hops).
    bool IsSilent() const noexcept { return prevInSilent_ && prevOutSilent_; }

    const T* Window() const noexcept { return window_.data(); }
    MdctWindow WindowType() const noexcept { return windowType_; }
    double KbdAlpha() const noexcept { return kbdAlpha_; }
    static constexpr std::size_t LatencySamples() noexcept { return kHopSize; }

private:
    void BuildWindowTable() noexcept
    {
        if (windowType_ == MdctWindow::Sine)
        {
            // [spec] Princen-Bradley (1986) sine window: sin(pi * (n + 0.5) / N).
            const double invTwoN = 0.5 / static_cast<double>(BlockSize);
            if constexpr (std::is_same<T, float>::value)
            {
                const float step = static_cast<float>(invTwoN);
                for (std::size_t n = 0; n < BlockSize; n += 4)
                {
                    const float base = static_cast<float>(n) + 0.5f;
                    math::SinTurns(math::Float4::Of(base, base + 1.0f, base + 2.0f, base + 3.0f) * step)
                        .Store(window_.data() + n);
                }
            }
            else
            {
                for (std::size_t n = 0; n < BlockSize; n += 2)
                {
                    const double base = static_cast<double>(n) + 0.5;
                    const math::Double2 w = math::SinTurns(math::Double2::Of(base, base + 1.0) * invTwoN);
                    window_[n] = static_cast<T>(w[0]);
                    window_[n + 1] = static_cast<T>(w[1]);
                }
            }
            return;
        }

        // [spec] Fielder et al. (1996) / AAC Kaiser-Bessel-Derived (KBD) window:
        // symmetric Kaiser prototype of length M + 1 with beta = pi * alpha.
        const double beta = math::Clamp(math::kPi * kbdAlpha_, 0.0, 700.0);
        constexpr std::size_t M = kHopSize;
        const double invM = 1.0 / static_cast<double>(M);

        double total = 0.0;
        for (std::size_t m = 0; m <= M; ++m)
        {
            const double u = 2.0 * static_cast<double>(m) * invM - 1.0;
            const double rad = math::Max(0.0, 1.0 - u * u);
            const double kVal = math::BesselI0(beta * math::Sqrt(rad));
            total += kVal;
            if (m < M)
                kbdCum_[m] = total;
        }

        const double invTotal = (total > 0.0) ? (1.0 / total) : 0.0;
        for (std::size_t n = 0; n < M; ++n)
        {
            const T w = static_cast<T>(math::Sqrt(math::Max(0.0, kbdCum_[n] * invTotal)));
            window_[n] = w;
            window_[BlockSize - 1 - n] = w;
        }
    }

    // Fast O(M log M) M-point DCT-IV via L = M/2 complex FFT (Duhamel et al. 1991).
    void ComputeDct4(const T* in, T* out, T outScale) noexcept
    {
        constexpr std::size_t L = kQuarter;
        constexpr std::size_t M = kBins;

        // Pre-twiddle: z[r] = (in[2r] + j * in[M - 1 - 2r]) * exp(-j * theta_r)
        for (std::size_t r = 0; r < L; ++r)
        {
            const T a = in[2 * r];
            const T b = in[M - 1 - 2 * r];
            const T c = twCos_[r];
            const T s = twSin_[r];
            fftRe_[r] = a * c + b * s;
            fftIm_[r] = b * c - a * s;
        }

        quarterFft_.Forward(fftRe_.data(), fftIm_.data());

        // Post-twiddle: Z[q] = FFT(z)[q] * exp(-j * theta_q)
        //   out[2q] = Re(Z[q]), out[M - 1 - 2q] = -Im(Z[q])
        for (std::size_t q = 0; q < L; ++q)
        {
            const T zr = fftRe_[q];
            const T zi = fftIm_[q];
            const T c = twCos_[q];
            const T s = twSin_[q];
            const T re = zr * c + zi * s;
            const T im = zi * c - zr * s;
            out[2 * q] = outScale * re;
            out[M - 1 - 2 * q] = -outScale * im;
        }
    }

    ComplexFft<T, kQuarter> quarterFft_ {};
    MdctWindow windowType_ = MdctWindow::Sine;
    double kbdAlpha_ = kDefaultKbdAlpha;
    bool hasPrevIn_ = false;
    bool hasPrevOut_ = false;
    bool prevInSilent_ = true;
    bool prevOutSilent_ = true;

    std::array<T, kQuarter> twCos_ {};
    std::array<T, kQuarter> twSin_ {};
    std::array<T, BlockSize> window_ {};
    std::array<double, kHopSize> kbdCum_ {};

    std::array<T, kHopSize> prevIn_ {};
    std::array<T, kHopSize> prevOut_ {};
    std::array<T, BlockSize> frameScratch_ {};
    std::array<T, kBins> folded_ {};
    std::array<T, kBins> specScratch_ {};
    std::array<T, kQuarter> fftRe_ {};
    std::array<T, kQuarter> fftIm_ {};
};

static_assert(alignof(Mdct<double, 64>) <= 8, "Mdct alignment must stay <= 8 bytes for Rack heap");
static_assert(alignof(Mdct<float, 64>) <= 8, "Mdct alignment must stay <= 8 bytes for Rack heap");

} // namespace protocodus::dsp::spectral
