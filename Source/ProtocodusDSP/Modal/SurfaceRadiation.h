#pragma once

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"

namespace protocodus::dsp::modal {

// -----------------------------------------------------------------------------
// Modal surface radiation & contact footprint projection
// -----------------------------------------------------------------------------
// Setup-time / note-on acoustic surface projection and Euler-Bernoulli beam
// mode-shape helpers ported from Maremba's ModalRadiation.h & ModalExcitation.h:
//   - 64x2 Gauss-Legendre Rayleigh top-face directional coherence projection
//     `ProjectModalSurface` (bounded |H| <= 1, common flight time removed)
//   - `BarDirectRadiationScale`: acoustically short-circuited bar dipole
//     efficiency kd / sqrt(1 + (kd)^2)
//   - `UniformBarShape`: free-free Euler-Bernoulli bar eigenfunctions (parity-
//     mirrored to prevent growing-exponential cancellation)
//   - 5-point Gauss-Legendre contact patch `FootprintAverage` and
//     `FootprintMeanSquare`

inline constexpr int kSurfaceRadiationNodes = 64;
inline constexpr double kDefaultSoundSpeedMps = 343.0; // [spec] speed of sound in air at 20 C (m/s)

struct SurfaceRadiationNode
{
    double x;
    double weight;
};

// 64-point Gauss-Legendre rule on [0, 1].
inline constexpr SurfaceRadiationNode kSurfaceRadiationTable[kSurfaceRadiationNodes] = {
    { 0.00034747913211391479, 0.00089164036084813389 },
    { 0.0018299416140223901,  0.0020735166302812604  },
    { 0.0044933142616278565,  0.003252228984489184   },
    { 0.0083318730576870115,  0.0044233799131819674  },
    { 0.013336586105044512,   0.0055840697300655381  },
    { 0.019495600173973116,   0.0067315239483593681  },
    { 0.026794312570798617,   0.0078630152380123938  },
    { 0.035215413934030215,   0.0089758578878486681  },
    { 0.044738931460748588,   0.01006741157676511    },
    { 0.05534227700244293,    0.011135086904191606   },
    { 0.06700030092295356,    0.012176351284355466   },
    { 0.079685351873709787,   0.013188734857527322   },
    { 0.093367342438601231,   0.01416983630712973    },
    { 0.10801382052832931,    0.015117328536201213   },
    { 0.12359004636973403,    0.016028964177425803   },
    { 0.14005907491419456,    0.016902580918570807   },
    { 0.15738184347288336,    0.017736106628441179   },
    { 0.17551726437267134,    0.018527564270120034   },
    { 0.19442232241380336,    0.019275076589307799   },
    { 0.214052176898683,      0.019976870566360182   },
    { 0.23436026799005272,    0.020631281621311774   },
    { 0.25529842714647355,    0.021236757561826813   },
    { 0.27681699137326798,    0.021791862264661736   },
    { 0.29886492101800421,    0.02229527908187829    },
    { 0.32138992083116591,    0.022745813963709061   },
    { 0.34433856400489449,    0.023142398290657198   },
    { 0.36765641889561629,    0.023484091408104996   },
    { 0.39128817812999644,    0.023770082857415158   },
    { 0.41517778978800357,    0.023999694298229166   },
    { 0.43926859035193971,    0.024172381117401449   },
    { 0.46350343910610048,    0.024287733720751697   },
    { 0.48782485366828776,    0.024345478504569865   },
    { 0.51217514633171224,    0.024345478504569865   },
    { 0.53649656089389952,    0.024287733720751697   },
    { 0.56073140964806023,    0.024172381117401449   },
    { 0.58482221021199643,    0.023999694298229166   },
    { 0.6087118218700035,     0.023770082857415158   },
    { 0.63234358110438371,    0.023484091408104996   },
    { 0.65566143599510551,    0.023142398290657198   },
    { 0.67861007916883409,    0.022745813963709061   },
    { 0.70113507898199579,    0.02229527908187829    },
    { 0.72318300862673202,    0.021791862264661736   },
    { 0.74470157285352645,    0.021236757561826813   },
    { 0.76563973200994728,    0.020631281621311774   },
    { 0.78594782310131706,    0.019976870566360182   },
    { 0.80557767758619669,    0.019275076589307799   },
    { 0.82448273562732866,    0.018527564270120034   },
    { 0.84261815652711669,    0.017736106628441179   },
    { 0.85994092508580544,    0.016902580918570807   },
    { 0.87640995363026597,    0.016028964177425803   },
    { 0.89198617947167069,    0.015117328536201213   },
    { 0.90663265756139877,    0.01416983630712973    },
    { 0.92031464812629027,    0.013188734857527322   },
    { 0.93299969907704638,    0.012176351284355466   },
    { 0.94465772299755701,    0.011135086904191606   },
    { 0.95526106853925141,    0.01006741157676511    },
    { 0.96478458606596984,    0.0089758578878486681  },
    { 0.97320568742920144,    0.0078630152380123938  },
    { 0.98050439982602688,    0.0067315239483593681  },
    { 0.98666341389495549,    0.0055840697300655381  },
    { 0.99166812694231299,    0.0044233799131819674  },
    { 0.99550668573837209,    0.003252228984489184   },
    { 0.99817005838597761,    0.0020735166302812604  },
    { 0.99965252086788614,    0.00089164036084813389 },
};

struct ModalRadiationCoefficient
{
    double real = 1.0;
    double imag = 0.0;

    // For y = A cos(phase), quadrature = A sin(phase), the spatial transfer
    // exp(-i k delta) gives Re{H * (y + i * quadrature)} = real*y - imag*quadrature.
    double Read(double y, double quadrature) const noexcept
    {
        return real * y - imag * quadrature;
    }
};

struct ModalRadiationPoint
{
    double x = 0.0;
    double y = 0.0;
    double z = 0.1; // metres; x = 0 at bar's left end
};

struct ModalRadiationPaths
{
    double weight[kSurfaceRadiationNodes][2] {}; // quadrature weight / distance, per width side
    double delta[kSurfaceRadiationNodes][2] {};  // distance - centre distance (m)
};

// Precompute path weights and centre-relative path differences from a
// rectangular vibrating face (length x width, metres) to a listener/microphone.
inline ModalRadiationPaths PrepareModalRadiationPaths(double lengthMeters,
                                                      double widthMeters,
                                                      const ModalRadiationPoint& microphone) noexcept
{
    ModalRadiationPaths paths {};
    const double length = (math::IsFinite(lengthMeters) && lengthMeters > 0.001) ? lengthMeters : 0.001;
    const double width = (math::IsFinite(widthMeters) && widthMeters > 0.0001) ? widthMeters : 0.0001;
    const double mx = math::IsFinite(microphone.x) ? microphone.x : 0.5 * length;
    const double my = math::IsFinite(microphone.y) ? microphone.y : 0.0;
    const double mz = math::IsFinite(microphone.z) ? math::Max(math::Abs(microphone.z), 0.002) : 0.1;

    const double dxCentre = mx - 0.5 * length;
    const double centreDistance = math::Sqrt(dxCentre * dxCentre + my * my + mz * mz);
    // 2-point Gauss-Legendre abscissae across [-width/2, +width/2]: +/- width / (2 * sqrt(3)).
    constexpr double kHalfInvSqrt3 = 0.28867513459481288;
    const double dy0 = my + width * kHalfInvSqrt3;
    const double dy1 = my - width * kHalfInvSqrt3;
    const math::Double2 dy2 = math::Double2::Of(dy0 * dy0, dy1 * dy1);
    const math::Double2 mz2 = math::Double2::Splat(mz * mz);
    const math::Double2 centreDist2 = math::Double2::Splat(centreDistance);
    for (int point = 0; point < kSurfaceRadiationNodes; ++point)
    {
        const double dx = mx - kSurfaceRadiationTable[point].x * length;
        const math::Double2 distance = math::Sqrt((math::Double2::Splat(dx * dx) + dy2) + mz2);
        const math::Double2 w = math::Double2::Splat(kSurfaceRadiationTable[point].weight) / distance;
        const math::Double2 d = distance - centreDist2;
        w.Store(paths.weight[point]);
        d.Store(paths.delta[point]);
    }
    return paths;
}

// Bounded directional coherence of signed surface motion (|H| <= 1):
//   H = sum(phi_j * exp(-i * k * (R_j - R_c)) / R_j) / sum(|phi_j| / R_j)
// `shapeAtNodes` must hold `kSurfaceRadiationNodes` (64) mode-shape samples
// evaluated at `kSurfaceRadiationTable[j].x`.
inline ModalRadiationCoefficient ProjectModalSurface(const double* shapeAtNodes,
                                                     double frequencyHz,
                                                     const ModalRadiationPaths& paths,
                                                     double soundSpeedMps = kDefaultSoundSpeedMps) noexcept
{
    if (shapeAtNodes == nullptr)
        return { 0.0, 0.0 };
    const double c = (math::IsFinite(soundSpeedMps) && soundSpeedMps > 1.0) ? soundSpeedMps : kDefaultSoundSpeedMps;
    const double f = (math::IsFinite(frequencyHz) && frequencyHz > 0.0) ? frequencyHz : 0.0;
    const double k = math::kTwoPi * f / c;

    const math::Double2 kVec = math::Double2::Splat(k);
    math::Double2 sumReal = math::Double2::Splat(0.0);
    math::Double2 sumImag = math::Double2::Splat(0.0);
    math::Double2 sumWeight = math::Double2::Splat(0.0);
    for (int point = 0; point < kSurfaceRadiationNodes; ++point)
    {
        const double shape = math::IsFinite(shapeAtNodes[point]) ? shapeAtNodes[point] : 0.0;
        const math::Double2 delta = math::Double2::Load(paths.delta[point]);
        const math::Double2 pathWeight = math::Double2::Load(paths.weight[point]);
        math::Double2 sine = math::Double2::Splat(0.0);
        math::Double2 cosine = math::Double2::Splat(0.0);
        math::SinCos(kVec * delta, sine, cosine);
        const math::Double2 weight = math::Double2::Splat(shape) * pathWeight;
        sumReal = math::MulAdd(sumReal, weight, cosine);
        sumImag = math::MulSub(sumImag, weight, sine);
        sumWeight += math::Abs(weight);
    }

    const double normalization = sumWeight[0] + sumWeight[1];
    if (!(normalization >= 1.0e-20) || !math::IsFinite(normalization))
        return { 0.0, 0.0 };

    double real = (sumReal[0] + sumReal[1]) / normalization;
    double imag = (sumImag[0] + sumImag[1]) / normalization;
    if (!math::IsFinite(real) || !math::IsFinite(imag))
        return { 0.0, 0.0 };
    const double magnitude = math::Sqrt(real * real + imag * imag);
    if (magnitude > 1.0)
    {
        real /= magnitude;
        imag /= magnitude;
    }
    return { real, imag };
}

inline ModalRadiationCoefficient ProjectModalSurface(const double* shapeAtNodes,
                                                     double frequencyHz,
                                                     double lengthMeters,
                                                     double widthMeters,
                                                     const ModalRadiationPoint& microphone,
                                                     double soundSpeedMps = kDefaultSoundSpeedMps) noexcept
{
    return ProjectModalSurface(shapeAtNodes,
                               frequencyHz,
                               PrepareModalRadiationPaths(lengthMeters, widthMeters, microphone),
                               soundSpeedMps);
}

// Acoustically short-circuited bare-bar direct radiation efficiency relative
// to a reference frequency and bar width (default: C4's 4:1 partial at
// 1046.502261 Hz, 55 mm width, [estimate] edge path 1.6 * width from Maremba).
inline double BarDirectRadiationScale(double frequencyHz,
                                      double widthMeters,
                                      double referenceHz = 1046.502261,
                                      double referenceWidthMeters = 0.055,
                                      double edgePathFactor = 1.6,
                                      double soundSpeedMps = kDefaultSoundSpeedMps) noexcept
{
    const double c = (math::IsFinite(soundSpeedMps) && soundSpeedMps > 1.0) ? soundSpeedMps : kDefaultSoundSpeedMps;
    const double factor = (math::IsFinite(edgePathFactor) && edgePathFactor > 0.0) ? edgePathFactor : 1.6;
    const auto efficiency = [&](double f, double w) noexcept {
        if (!math::IsFinite(f) || f <= 0.0 || !math::IsFinite(w) || w <= 0.0)
            return 0.0;
        const double kd = (math::kTwoPi * f / c) * (factor * w);
        return kd / math::Sqrt(1.0 + kd * kd);
    };
    const double ref = efficiency(referenceHz, referenceWidthMeters);
    if (!(ref > 0.0))
        return 0.0;
    return efficiency(frequencyHz, widthMeters) / ref;
}

// Free-free Euler-Bernoulli uniform bar eigenfunction for mode m (0 = fundamental)
// at normalized coordinate x in [0, 1], normalized to max |phi| = 1 and phi(0) = +1.
// Parity is enforced by mirroring across x = 0.5, keeping the exponentials bounded.
inline double UniformBarShape(int mode, double x) noexcept
{
    // Exact roots of cos(beta)*cosh(beta) = 1 for free-free Euler-Bernoulli beam.
    static constexpr double kRoot[8] = {
        4.730040744862704,  7.853204624095838,  10.995607838001671, 14.137165491257464,
        17.278759657399481, 20.420352245626061, 23.561944902040455, 26.703537555508186,
    };
    static constexpr double kSigma[4] = {
        0.982502214576238, 1.00077731190727, 0.999966450125409, 1.00000144989766,
    };
    const int m = mode < 0 ? 0 : mode;
    const double beta = (m < 8) ? kRoot[m] : (static_cast<double>(m) + 1.5) * math::kPi;
    const double sigma = (m < 4) ? kSigma[m] : 1.0;
    double u = math::IsFinite(x) ? math::Clamp(x, 0.0, 1.0) : 0.0;
    double sign = 1.0;
    if (u > 0.5)
    {
        u = 1.0 - u;
        if ((m & 1) != 0)
            sign = -1.0;
    }
    const double z = beta * u;
    const double growing = (sigma == 1.0) ? 0.0 : (1.0 - sigma) * math::Exp(z);
    const double hyperbolic = 0.5 * (growing + (1.0 + sigma) * math::Exp(-z));
    double sine = 0.0;
    double cosine = 1.0;
    math::SinCos(z, sine, cosine);
    return sign * 0.5 * (hyperbolic + cosine - sigma * sine);
}

// 5-point Gauss-Legendre force projection averaged over a contact footprint of
// normalized `width` centered at `x` in [0, 1].
template <typename Shape>
inline double FootprintAverage(Shape&& shape, double x, double width) noexcept
{
    static constexpr double kNode[5] = {
        -0.9061798459386640, -0.5384693101056831, 0.0, 0.5384693101056831, 0.9061798459386640,
    };
    static constexpr double kWeight[5] = {
        0.2369268850561891, 0.4786286704993665, 0.5688888888888889, 0.4786286704993665, 0.2369268850561891,
    };
    const double cx = math::IsFinite(x) ? math::Clamp(x, 0.0, 1.0) : 0.5;
    const double half = 0.5 * (math::IsFinite(width) ? math::Clamp(width, 0.0, 0.3) : 0.0);
    if (half < 1.0e-9)
        return shape(cx);
    double sum = 0.0;
    for (int i = 0; i < 5; ++i)
        sum += kWeight[i] * shape(math::Clamp(cx + half * kNode[i], 0.0, 1.0));
    return 0.5 * sum;
}

// Mean square of a mode shape over a contact footprint (the part a contact can
// damp even where opposite lobes cancel its signed force projection).
template <typename Shape>
inline double FootprintMeanSquare(Shape&& shape, double x, double width) noexcept
{
    return FootprintAverage([&shape](double y) noexcept {
        const double v = shape(y);
        return v * v;
    }, x, width);
}

} // namespace protocodus::dsp::modal
