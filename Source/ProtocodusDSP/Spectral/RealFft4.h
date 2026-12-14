#pragma once

// Four-wide 128-point real FFT (`RealFft4`) operating on structure-of-arrays
// `math::Float4` lanes, designed for four-channel partitioned convolution
// (e.g. stereo L/R binaural HRTF filter banks on 64-sample blocks against
// 64-tap partitions).
//
// Layout:
//   - Time domain input/output: `math::Float4 x[128]`, where `x[n][lane]` is
//     sample `n` of transform `lane` (0..3).
//   - Frequency domain: `RealFft4::Spectrum out[4]`, where `out[lane]` holds
//     the 65 non-negative complex bins packed 4 bins per `Float4` across 17
//     vectors (`re[k / 4][k % 4]`), with the 3 trailing lanes past bin 64
//     guaranteed zero so `MultiplyAccumulate` is branchless across all 17 vectors.
//
// Zero allocations, zero load-time globals, `alignof <= 8`, identical in both
// vector and `PROTOCODUSDSP_SCALAR_LANES` builds.
//
// Extracted from Binaurel's Fft.h.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <array>
#include <cstddef>

namespace protocodus::dsp::spectral {

class RealFft4
{
public:
    static constexpr std::size_t kSize = 128;
    static constexpr std::size_t kHalf = kSize / 2;
    static constexpr std::size_t kBins = kHalf + 1;
    static constexpr std::size_t kVectors = (kBins + 3) / 4; // 17 vectors (bins 0..64 + 3 zero lanes)

    // Packed 65-bin complex spectrum for one transform: bin k lives at
    // `re[k / 4][k % 4]`, `im[k / 4][k % 4]`. Aggregate without default
    // initialisers so `Spectrum{}` zero-initialises accumulators while
    // transform outputs avoid redundant zeroing.
    struct Spectrum
    {
        std::array<math::Float4, kVectors> re;
        std::array<math::Float4, kVectors> im;
    };

    RealFft4() noexcept { Prepare(); }

    void Prepare() noexcept
    {
        for (std::size_t k = 0; k < kHalf / 2; ++k)
        {
            double s = 0.0;
            double c = 1.0;
            math::SinCos(-math::kTwoPi * static_cast<double>(k) / static_cast<double>(kHalf), s, c);
            wr_[k] = static_cast<float>(c);
            wi_[k] = static_cast<float>(s);
        }
        for (std::size_t k = 0; k < kHalf; ++k)
        {
            double s = 0.0;
            double c = 1.0;
            math::SinCos(-math::kTwoPi * static_cast<double>(k) / static_cast<double>(kSize), s, c);
            sr_[k] = static_cast<float>(c);
            si_[k] = static_cast<float>(s);
        }
        for (std::size_t i = 0; i < kHalf; ++i)
        {
            std::size_t r = 0;
            for (std::size_t b = 0; b < 6; ++b)
                r |= ((i >> b) & 1u) << (5u - b);
            reverse_[i] = static_cast<unsigned char>(r);
        }
    }

    // Four 128-point real forward transforms in parallel.
    // `x` has 128 elements (`x[n][l]` = sample n of lane l);
    // `out` has 4 `Spectrum` outputs (one per lane).
    void Forward(const math::Float4* x, Spectrum* out) const noexcept
    {
        if (x == nullptr || out == nullptr)
            return;

        math::Float4 zr[kHalf];
        math::Float4 zi[kHalf];
        for (std::size_t k = 0; k < kHalf; ++k)
        {
            zr[k] = x[2 * k];
            zi[k] = x[2 * k + 1];
        }
        Complex64x4(zr, zi, false);

        const math::Float4 half = math::Float4::Splat(0.5f);
        const math::Float4 negHalf = math::Float4::Splat(-0.5f);
        for (std::size_t k = 0; k <= kHalf; ++k)
        {
            const std::size_t a = k % kHalf;
            const std::size_t b = (kHalf - k) % kHalf;
            const math::Float4 er = half * (zr[a] + zr[b]);
            const math::Float4 ei = half * (zi[a] - zi[b]);
            const math::Float4 orr = half * (zi[a] + zi[b]);
            const math::Float4 oi = negHalf * (zr[a] - zr[b]);
            const math::Float4 tr = math::Float4::Splat(k < kHalf ? sr_[k] : -1.0f);
            const math::Float4 ti = math::Float4::Splat(k < kHalf ? si_[k] : 0.0f);
            const math::Float4 re = er + (orr * tr - oi * ti);
            const math::Float4 im = ei + (orr * ti + oi * tr);
            const std::size_t vec = k >> 2;
            const int sub = static_cast<int>(k & 3u);
            for (std::size_t l = 0; l < 4; ++l)
            {
                out[l].re[vec].v[sub] = re[static_cast<int>(l)];
                out[l].im[vec].v[sub] = im[static_cast<int>(l)];
            }
        }
        // Keep the three unused lanes past bin 64 identically zero.
        for (std::size_t l = 0; l < 4; ++l)
        {
            for (int lane = 1; lane < 4; ++lane)
            {
                out[l].re[kVectors - 1].v[lane] = 0.0f;
                out[l].im[kVectors - 1].v[lane] = 0.0f;
            }
        }
    }

    // Four 128-point real inverse transforms in parallel.
    // Scaled by 1 / kSize so `Inverse(Forward(x)) == x`.
    void Inverse(const Spectrum* in, math::Float4* x) const noexcept
    {
        if (in == nullptr || x == nullptr)
            return;

        math::Float4 zr[kHalf];
        math::Float4 zi[kHalf];
        const math::Float4 half = math::Float4::Splat(0.5f);
        for (std::size_t k = 0; k < kHalf; ++k)
        {
            const std::size_t b = kHalf - k;
            const std::size_t kv = k >> 2;
            const int ks = static_cast<int>(k & 3u);
            const std::size_t bv = b >> 2;
            const int bs = static_cast<int>(b & 3u);

            math::Float4 rk = math::Float4::Splat(0.0f);
            math::Float4 ik = math::Float4::Splat(0.0f);
            math::Float4 rb = math::Float4::Splat(0.0f);
            math::Float4 ib = math::Float4::Splat(0.0f);
            for (int l = 0; l < 4; ++l)
            {
                rk.v[l] = in[static_cast<std::size_t>(l)].re[kv][ks];
                ik.v[l] = in[static_cast<std::size_t>(l)].im[kv][ks];
                rb.v[l] = in[static_cast<std::size_t>(l)].re[bv][bs];
                ib.v[l] = in[static_cast<std::size_t>(l)].im[bv][bs];
            }
            const math::Float4 er = half * (rk + rb);
            const math::Float4 ei = half * (ik - ib);
            const math::Float4 orr = half * (rk - rb);
            const math::Float4 oi = half * (ik + ib);
            const math::Float4 sr = math::Float4::Splat(sr_[k]);
            const math::Float4 si = math::Float4::Splat(si_[k]);
            const math::Float4 pr = orr * sr + oi * si;
            const math::Float4 pi = oi * sr - orr * si;
            zr[k] = er - pi;
            zi[k] = ei + pr;
        }
        Complex64x4(zr, zi, true);
        const math::Float4 scale = math::Float4::Splat(1.0f / static_cast<float>(kHalf));
        for (std::size_t k = 0; k < kHalf; ++k)
        {
            x[2 * k] = zr[k] * scale;
            x[2 * k + 1] = zi[k] * scale;
        }
    }

    // Complex bin-by-bin multiply-accumulate: `out += x * h`.
    static void MultiplyAccumulate(const Spectrum& x, const Spectrum& h, Spectrum& out) noexcept
    {
        for (std::size_t v = 0; v < kVectors; ++v)
        {
            out.re[v] += x.re[v] * h.re[v] - x.im[v] * h.im[v];
            out.im[v] += x.re[v] * h.im[v] + x.im[v] * h.re[v];
        }
    }

private:
    void Complex64x4(math::Float4* re, math::Float4* im, bool inverse) const noexcept
    {
        for (std::size_t i = 0; i < kHalf; ++i)
        {
            const std::size_t r = reverse_[i];
            if (r > i)
            {
                const math::Float4 tr = re[i];
                re[i] = re[r];
                re[r] = tr;
                const math::Float4 ti = im[i];
                im[i] = im[r];
                im[r] = ti;
            }
        }
        for (std::size_t len = 2; len <= kHalf; len <<= 1)
        {
            const std::size_t step = kHalf / len;
            const std::size_t halfLen = len >> 1;
            for (std::size_t j = 0; j < halfLen; ++j)
            {
                const math::Float4 tr = math::Float4::Splat(wr_[j * step]);
                const math::Float4 ti = math::Float4::Splat(inverse ? -wi_[j * step] : wi_[j * step]);
                for (std::size_t i = j; i < kHalf; i += len)
                {
                    const std::size_t b = i + halfLen;
                    const math::Float4 xr = re[b] * tr - im[b] * ti;
                    const math::Float4 xi = re[b] * ti + im[b] * tr;
                    re[b] = re[i] - xr;
                    im[b] = im[i] - xi;
                    re[i] += xr;
                    im[i] += xi;
                }
            }
        }
    }

    std::array<float, kHalf / 2> wr_{};
    std::array<float, kHalf / 2> wi_{};
    std::array<float, kHalf> sr_{};
    std::array<float, kHalf> si_{};
    std::array<unsigned char, kHalf> reverse_{};
};

static_assert(alignof(RealFft4::Spectrum) <= 8, "RealFft4::Spectrum alignment must stay <= 8 bytes");
static_assert(alignof(RealFft4) <= 8, "RealFft4 alignment must stay <= 8 bytes");

} // namespace protocodus::dsp::spectral
