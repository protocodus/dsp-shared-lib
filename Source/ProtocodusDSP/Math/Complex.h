#pragma once

// Libm-free complex double arithmetic for DSP filter, impedance, and modal
// design without <complex> or compiler-rt __divdc3 calls under -fno-builtin.
// Zero <cmath>/<cstring>, zero load-time globals, alignof <= 8.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"

namespace protocodus::dsp::math {

struct Complex
{
    double re = 0.0;
    double im = 0.0;

    constexpr Complex() noexcept = default;
    constexpr Complex(double r, double i = 0.0) noexcept : re(r), im(i) {}

    constexpr double Real() const noexcept { return re; }
    constexpr double Imag() const noexcept { return im; }

    constexpr Complex operator+() const noexcept { return *this; }
    constexpr Complex operator-() const noexcept { return {-re, -im}; }

    constexpr Complex& operator+=(Complex rhs) noexcept
    {
        re += rhs.re;
        im += rhs.im;
        return *this;
    }

    constexpr Complex& operator-=(Complex rhs) noexcept
    {
        re -= rhs.re;
        im -= rhs.im;
        return *this;
    }

    constexpr Complex& operator*=(double s) noexcept
    {
        re *= s;
        im *= s;
        return *this;
    }

    constexpr Complex& operator/=(double s) noexcept
    {
        re /= s;
        im /= s;
        return *this;
    }

    constexpr Complex& operator*=(Complex rhs) noexcept
    {
        const double nextRe = re * rhs.re - im * rhs.im;
        const double nextIm = re * rhs.im + im * rhs.re;
        re = nextRe;
        im = nextIm;
        return *this;
    }

    constexpr Complex& operator/=(Complex rhs) noexcept;
};

static_assert(alignof(Complex) <= 8, "Complex alignment must stay <= 8 bytes for Rack heap");

constexpr Complex operator+(Complex a, Complex b) noexcept { return {a.re + b.re, a.im + b.im}; }
constexpr Complex operator+(Complex a, double b) noexcept { return {a.re + b, a.im}; }
constexpr Complex operator+(double a, Complex b) noexcept { return {a + b.re, b.im}; }

constexpr Complex operator-(Complex a, Complex b) noexcept { return {a.re - b.re, a.im - b.im}; }
constexpr Complex operator-(Complex a, double b) noexcept { return {a.re - b, a.im}; }
constexpr Complex operator-(double a, Complex b) noexcept { return {a - b.re, -b.im}; }

constexpr Complex operator*(Complex a, Complex b) noexcept
{
    return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}
constexpr Complex operator*(Complex a, double s) noexcept { return {a.re * s, a.im * s}; }
constexpr Complex operator*(double s, Complex b) noexcept { return {s * b.re, s * b.im}; }

// Overflow-safe Smith's formula without calling __divdc3.
constexpr Complex operator/(Complex a, Complex b) noexcept
{
    const double ar = b.re < 0.0 ? -b.re : b.re;
    const double ai = b.im < 0.0 ? -b.im : b.im;
    if (ar >= ai)
    {
        const double r = b.im / b.re;
        const double d = b.re + b.im * r;
        return {(a.re + a.im * r) / d, (a.im - a.re * r) / d};
    }
    const double r = b.re / b.im;
    const double d = b.im + b.re * r;
    return {(a.re * r + a.im) / d, (a.im * r - a.re) / d};
}

constexpr Complex operator/(Complex a, double s) noexcept { return {a.re / s, a.im / s}; }
constexpr Complex operator/(double s, Complex b) noexcept { return Complex(s, 0.0) / b; }

constexpr Complex& Complex::operator/=(Complex rhs) noexcept
{
    *this = *this / rhs;
    return *this;
}

constexpr bool operator==(Complex a, Complex b) noexcept { return a.re == b.re && a.im == b.im; }
constexpr bool operator!=(Complex a, Complex b) noexcept { return !(a == b); }

constexpr Complex Conj(Complex z) noexcept { return {z.re, -z.im}; }
constexpr double Norm(Complex z) noexcept { return z.re * z.re + z.im * z.im; }

inline bool IsFinite(Complex z) noexcept { return math::IsFinite(z.re) && math::IsFinite(z.im); }
inline double Abs(Complex z) noexcept { return math::Hypot(z.re, z.im); }
inline double Arg(Complex z) noexcept { return math::Atan2(z.im, z.re); }

inline Complex ExpI(double theta) noexcept
{
    double s = 0.0, c = 0.0;
    math::SinCos(theta, s, c);
    return {c, s};
}

inline Complex Polar(double magnitude, double angleRadians) noexcept
{
    double s = 0.0, c = 0.0;
    math::SinCos(angleRadians, s, c);
    return {magnitude * c, magnitude * s};
}

inline Complex Exp(Complex z) noexcept
{
    const double r = math::Exp(z.re);
    double s = 0.0, c = 0.0;
    math::SinCos(z.im, s, c);
    return {r * c, r * s};
}

inline Complex Sqrt(Complex z) noexcept
{
    if (z.re == 0.0 && z.im == 0.0)
        return {0.0, 0.0};
    const double mag = math::Hypot(z.re, z.im);
    if (z.re >= 0.0)
    {
        const double realPart = math::Sqrt(0.5 * mag + 0.5 * z.re);
        return {realPart, (0.5 * z.im) / realPart};
    }
    const double imagMag = math::Sqrt(0.5 * mag - 0.5 * z.re);
    const double imagPart = z.im < 0.0 ? -imagMag : imagMag;
    return {(0.5 * z.im) / imagPart, imagPart};
}

} // namespace protocodus::dsp::math
