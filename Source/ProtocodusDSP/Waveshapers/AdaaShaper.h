#pragma once

// Tabulated antiderivative anti-aliasing waveshapers (Parker, Zavalishin, and
// Le Bihan, "Reducing the aliasing of nonlinear waveshaping using continuous-time
// convolution", DAFx-16):
//   - AdaaTable<MaxSize>: zero-allocation Simpson + Hermite F1 and exact cubic F2
//     antiderivative lookup table over [lo, hi], with linear slope extension.
//   - Adaa1 / Adaa1Pair: first-order ADAA (scalar & Double2) for low-latency stages.
//   - Adaa2 / Adaa2Pair: second-order ADAA (scalar & Double2) with exact allpass
//     droop compensation (r = 2 - sqrt(3), 0.000 dB magnitude to Nyquist).
//   - DroopCompensator<T>: standalone 2-pole r = 2 - sqrt(3) compensator.
//
// Zero cmath/cstring/vector, alignof <= 8.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <array>
#include <cstddef>
#include <type_traits>

namespace protocodus::dsp::waveshapers {

// Fixed-capacity table storing f(x), first antiderivative F1(x) via Simpson's
// rule + cubic Hermite cells, and exact second antiderivative F2(x).
template <std::size_t MaxSize = 2048>
class AdaaTable
{
    static_assert(MaxSize >= 2, "AdaaTable MaxSize must be >= 2");

public:
    static constexpr std::size_t kMaxSize = MaxSize;

    struct Integrals
    {
        double f1 = 0.0;
        double f2 = 0.0;
    };

    struct IntegralsPair
    {
        math::Double2 f1 {};
        math::Double2 f2 {};
    };

    template <class Function>
    bool Build(Function&& fn, double lo, double hi, std::size_t size = MaxSize) noexcept
    {
        if (size < 2 || size > MaxSize || !(hi > lo) || !math::IsFinite(lo) || !math::IsFinite(hi))
            return false;

        size_ = size;
        lo_ = lo;
        hi_ = hi;
        step_ = (hi - lo) / static_cast<double>(size - 1);
        scale_ = 1.0 / step_;

        double previous = fn(lo);
        value_[0] = previous;
        integral_[0] = 0.0;
        for (std::size_t i = 1; i < size; ++i)
        {
            const double x = lo + static_cast<double>(i) * step_;
            const double middle = fn(x - 0.5 * step_);
            const double current = fn(x);
            value_[i] = current;
            integral_[i] = integral_[i - 1] + (step_ / 6.0) * (previous + 4.0 * middle + current);
            previous = current;
        }

        slopeLo_ = (value_[1] - value_[0]) * scale_;
        slopeHi_ = (value_[size - 1] - value_[size - 2]) * scale_;
        BuildCubics();

        // Anchor integration constants at x = 0 to keep F1 and F2 small near the origin.
        const double f1AtZero = Integral(0.0);
        for (std::size_t i = 0; i < size_; ++i)
            integral_[i] -= f1AtZero;
        BuildCubics();

        integral2_[0] = 0.0;
        for (std::size_t i = 0; i + 1 < size_; ++i)
        {
            const Cell& c = cells_[i];
            integral2_[i + 1] = integral2_[i]
                              + step_ * (c.a + 0.5 * c.b + (1.0 / 3.0) * c.c + 0.25 * c.d);
        }
        const double f2AtZero = GetIntegrals(0.0).f2;
        for (std::size_t i = 0; i < size_; ++i)
            integral2_[i] -= f2AtZero;

        return true;
    }

    double Value(double x) const noexcept
    {
        if (size_ < 2)
            return 0.0;
        if (x <= lo_)
            return value_[0] + slopeLo_ * (x - lo_);
        // Written so that a NaN takes this branch and comes out NaN: it fails
        // both range tests, and cast to an index it would read out of bounds.
        if (!(x < hi_))
            return value_[size_ - 1] + slopeHi_ * (x - hi_);
        const double p = (x - lo_) * scale_;
        const std::size_t i = static_cast<std::size_t>(p);
        const std::size_t j = (i + 1 < size_) ? (i + 1) : i;
        return value_[i] + (value_[j] - value_[i]) * (p - static_cast<double>(i));
    }

    double Integral(double x) const noexcept
    {
        if (size_ < 2)
            return 0.0;
        if (x <= lo_)
        {
            const double d = x - lo_;
            return integral_[0] + d * (value_[0] + 0.5 * slopeLo_ * d);
        }
        if (!(x < hi_)) // a NaN too, as in Value
        {
            const double d = x - hi_;
            return integral_[size_ - 1] + d * (value_[size_ - 1] + 0.5 * slopeHi_ * d);
        }
        const double p = (x - lo_) * scale_;
        std::size_t i = static_cast<std::size_t>(p);
        if (i > size_ - 2)
            i = size_ - 2;
        const double t = p - static_cast<double>(i);
        const Cell& c = cells_[i];
        return c.a + t * (c.b + t * (c.c + t * c.d));
    }

    Integrals GetIntegrals(double x) const noexcept
    {
        if (size_ < 2)
            return {};
        if (x <= lo_)
        {
            const double d = x - lo_;
            return {
                integral_[0] + d * (value_[0] + 0.5 * slopeLo_ * d),
                integral2_[0] + d * (integral_[0] + d * (0.5 * value_[0] + (1.0 / 6.0) * slopeLo_ * d))
            };
        }
        if (!(x < hi_)) // a NaN too, as in Value
        {
            const double d = x - hi_;
            return {
                integral_[size_ - 1] + d * (value_[size_ - 1] + 0.5 * slopeHi_ * d),
                integral2_[size_ - 1]
                    + d * (integral_[size_ - 1] + d * (0.5 * value_[size_ - 1] + (1.0 / 6.0) * slopeHi_ * d))
            };
        }
        const double p = (x - lo_) * scale_;
        std::size_t i = static_cast<std::size_t>(p);
        if (i > size_ - 2)
            i = size_ - 2;
        const double t = p - static_cast<double>(i);
        const Cell& c = cells_[i];
        return {
            c.a + t * (c.b + t * (c.c + t * c.d)),
            integral2_[i] + step_ * t * (c.a + t * (0.5 * c.b + t * ((1.0 / 3.0) * c.c + t * (0.25 * c.d))))
        };
    }

    math::Double2 Value(math::Double2 x) const noexcept
    {
        if (size_ < 2 || !(x[0] > lo_ && x[0] < hi_ && x[1] > lo_ && x[1] < hi_))
            return math::Double2::Of(Value(x[0]), Value(x[1]));
        const math::Double2 p = (x - lo_) * scale_;
        const std::size_t i = static_cast<std::size_t>(p[0]);
        const std::size_t j = static_cast<std::size_t>(p[1]);
        if (i >= size_ - 1 || j >= size_ - 1)
            return math::Double2::Of(Value(x[0]), Value(x[1]));
        const math::Double2 t = p - math::Double2::Of(static_cast<double>(i), static_cast<double>(j));
        const math::Double2 vL = math::Double2::Load(value_.data() + i);
        const math::Double2 vR = math::Double2::Load(value_.data() + j);
        const math::Double2 a = math::Low(vL, vR);
        const math::Double2 b = math::High(vL, vR);
        return a + (b - a) * t;
    }

    math::Double2 Integral(math::Double2 x) const noexcept
    {
        if (size_ < 2 || !(x[0] > lo_ && x[0] < hi_ && x[1] > lo_ && x[1] < hi_))
            return math::Double2::Of(Integral(x[0]), Integral(x[1]));
        const math::Double2 p = (x - lo_) * scale_;
        std::size_t i = static_cast<std::size_t>(p[0]);
        std::size_t j = static_cast<std::size_t>(p[1]);
        if (i > size_ - 2)
            i = size_ - 2;
        if (j > size_ - 2)
            j = size_ - 2;
        const math::Double2 t = p - math::Double2::Of(static_cast<double>(i), static_cast<double>(j));
        const Cell& l = cells_[i];
        const Cell& r = cells_[j];
        const math::Double2 abL = math::Double2::Load(&l.a);
        const math::Double2 cdL = math::Double2::Load(&l.c);
        const math::Double2 abR = math::Double2::Load(&r.a);
        const math::Double2 cdR = math::Double2::Load(&r.c);
        const math::Double2 a = math::Low(abL, abR);
        const math::Double2 b = math::High(abL, abR);
        const math::Double2 c = math::Low(cdL, cdR);
        const math::Double2 d = math::High(cdL, cdR);
        return a + t * (b + t * (c + t * d));
    }

    IntegralsPair GetIntegrals(math::Double2 x) const noexcept
    {
        if (size_ < 2 || !(x[0] > lo_ && x[0] < hi_ && x[1] > lo_ && x[1] < hi_))
        {
            const Integrals l = GetIntegrals(x[0]);
            const Integrals r = GetIntegrals(x[1]);
            return { math::Double2::Of(l.f1, r.f1), math::Double2::Of(l.f2, r.f2) };
        }
        const math::Double2 p = (x - lo_) * scale_;
        std::size_t i = static_cast<std::size_t>(p[0]);
        std::size_t j = static_cast<std::size_t>(p[1]);
        if (i > size_ - 2)
            i = size_ - 2;
        if (j > size_ - 2)
            j = size_ - 2;
        const math::Double2 t = p - math::Double2::Of(static_cast<double>(i), static_cast<double>(j));
        const Cell& l = cells_[i];
        const Cell& r = cells_[j];
        const math::Double2 abL = math::Double2::Load(&l.a);
        const math::Double2 cdL = math::Double2::Load(&l.c);
        const math::Double2 abR = math::Double2::Load(&r.a);
        const math::Double2 cdR = math::Double2::Load(&r.c);
        const math::Double2 a = math::Low(abL, abR);
        const math::Double2 b = math::High(abL, abR);
        const math::Double2 c = math::Low(cdL, cdR);
        const math::Double2 d = math::High(cdL, cdR);
        const math::Double2 f1 = a + t * (b + t * (c + t * d));
        const math::Double2 i2 = math::Double2::Of(integral2_[i], integral2_[j]);
        const math::Double2 f2 = i2
                               + step_ * t * (a + t * (0.5 * b + t * ((1.0 / 3.0) * c + t * (0.25 * d))));
        return { f1, f2 };
    }

    double SlopeAt(double x) const noexcept { return (Value(x + step_) - Value(x - step_)) * 0.5 * scale_; }
    double Range() const noexcept { return hi_ - lo_; }
    double Low() const noexcept { return lo_; }
    double High() const noexcept { return hi_; }
    std::size_t Size() const noexcept { return size_; }

private:
    struct Cell
    {
        double a = 0.0;
        double b = 0.0;
        double c = 0.0;
        double d = 0.0;
    };

    void BuildCubics() noexcept
    {
        for (std::size_t i = 0; i + 1 < size_; ++i)
        {
            const double rise = integral_[i + 1] - integral_[i];
            const double from = step_ * value_[i];
            const double to = step_ * value_[i + 1];
            cells_[i] = {
                integral_[i],
                from,
                3.0 * rise - 2.0 * from - to,
                from + to - 2.0 * rise
            };
        }
    }

    std::size_t size_ = 0;
    double lo_ = -1.0;
    double hi_ = 1.0;
    double step_ = 1.0;
    double scale_ = 1.0;
    double slopeLo_ = 0.0;
    double slopeHi_ = 0.0;
    std::array<double, MaxSize> value_ {};
    std::array<double, MaxSize> integral_ {};
    std::array<double, MaxSize> integral2_ {};
    std::array<Cell, MaxSize - 1> cells_ {};
};

// Standalone two-pole allpass ADAA2 droop compensator:
//   ((1 + r) / (1 + r z^-1))^2 with r = 2 - sqrt(3) = 0.2679491924311227.
// Restores exact 0.000 dB magnitude to Nyquist on a linear curve.
template <typename T = double>
struct DroopCompensator
{
    static constexpr double kPole = 0.2679491924311227; // 2 - sqrt(3)

    T y1 = Zero();
    T y2 = Zero();

    void Reset(T rest = Zero()) noexcept
    {
        y1 = rest;
        y2 = rest;
    }

    T Process(T x) noexcept
    {
        if constexpr (std::is_same<T, math::Double2>::value)
        {
            const bool fin0 = math::IsFinite(x[0]);
            const bool fin1 = math::IsFinite(x[1]);
            if (!fin0 || !fin1)
            {
                if (!fin0 && !fin1)
                {
                    Reset();
                    return Zero();
                }
                const double x0 = fin0 ? x[0] : 0.0;
                const double x1 = fin1 ? x[1] : 0.0;
                if (!fin0)
                {
                    y1 = math::Double2::Of(0.0, y1[1]);
                    y2 = math::Double2::Of(0.0, y2[1]);
                }
                else
                {
                    y1 = math::Double2::Of(y1[0], 0.0);
                    y2 = math::Double2::Of(y2[0], 0.0);
                }
                const math::Double2 safeX = math::Double2::Of(x0, x1);
                y1 = safeX + kPole * (safeX - y1);
                y2 = y1 + kPole * (y1 - y2);
                return math::Double2::Of(fin0 ? y2[0] : 0.0, fin1 ? y2[1] : 0.0);
            }
            y1 = x + kPole * (x - y1);
            y2 = y1 + kPole * (y1 - y2);
            if (!math::IsFinite(y2[0]) || !math::IsFinite(y2[1]))
            {
                if (!math::IsFinite(y2[0]))
                {
                    y1 = math::Double2::Of(0.0, y1[1]);
                    y2 = math::Double2::Of(0.0, y2[1]);
                }
                if (!math::IsFinite(y2[1]))
                {
                    y1 = math::Double2::Of(y1[0], 0.0);
                    y2 = math::Double2::Of(y2[0], 0.0);
                }
            }
            return y2;
        }
        else
        {
            if (!math::IsFinite(x))
            {
                Reset();
                return Zero();
            }
            y1 = x + kPole * (x - y1);
            y2 = y1 + kPole * (y1 - y2);
            if (!math::IsFinite(y2))
            {
                Reset();
                return Zero();
            }
            return y2;
        }
    }

    void Flush() noexcept
    {
        y1 = math::FlushTiny(y1);
        y2 = math::FlushTiny(y2);
    }

private:
    static T Zero() noexcept
    {
        if constexpr (std::is_same<T, math::Double2>::value)
            return math::Double2::Splat(0.0);
        else
            return static_cast<T>(0.0);
    }
};

// First-order ADAA processor (scalar double).
class Adaa1
{
public:
    static constexpr double kDefaultCompensation = 0.7;

    template <class Table>
    void Reset(const Table& table, double rest = 0.0) noexcept
    {
        x1_ = rest;
        f1_ = table.Integral(rest);
        y1_ = table.Value(rest);
        tolerance_ = table.Range() * 1.0e-7;
    }

    template <class Table>
    double Process(const Table& table, double x, double compensation = kDefaultCompensation) noexcept
    {
        if (!math::IsFinite(x))
        {
            Reset(table, 0.0);
            return 0.0;
        }
        const double comp = math::IsFinite(compensation) ? compensation : kDefaultCompensation;
        const double f = table.Integral(x);
        const double d = x - x1_;
        const double averaged = math::Abs(d) > tolerance_
                              ? (f - f1_) / d
                              : table.Value(0.5 * (x + x1_));
        if (!math::IsFinite(f) || !math::IsFinite(averaged))
        {
            Reset(table, 0.0);
            return 0.0;
        }
        x1_ = x;
        f1_ = f;
        y1_ = (1.0 + comp) * averaged - comp * y1_;
        if (!math::IsFinite(y1_))
        {
            Reset(table, 0.0);
            return 0.0;
        }
        return y1_;
    }

    void Flush() noexcept { y1_ = math::FlushTiny(y1_); }

private:
    double x1_ = 0.0;
    double f1_ = 0.0;
    double y1_ = 0.0;
    double tolerance_ = 1.0e-7;
};

// First-order ADAA processor in packed Double2 lanes.
class Adaa1Pair
{
public:
    template <class Table>
    void Reset(const Table& table, double rest = 0.0) noexcept
    {
        x1_ = math::Double2::Splat(rest);
        f1_ = math::Double2::Splat(table.Integral(rest));
        y1_ = math::Double2::Splat(table.Value(rest));
        tolerance_ = table.Range() * 1.0e-7;
    }

    template <class Table>
    math::Double2 Process(const Table& table, math::Double2 x,
                          double compensation = Adaa1::kDefaultCompensation) noexcept
    {
        const double comp = math::IsFinite(compensation) ? compensation : Adaa1::kDefaultCompensation;
        const bool fin0 = math::IsFinite(x[0]);
        const bool fin1 = math::IsFinite(x[1]);
        if (!fin0 || !fin1)
        {
            if (!fin0 && !fin1)
            {
                Reset(table, 0.0);
                return math::Double2::Splat(0.0);
            }
            const double f0 = table.Integral(0.0);
            const double v0 = table.Value(0.0);
            if (!fin0)
            {
                x1_ = math::Double2::Of(0.0, x1_[1]);
                f1_ = math::Double2::Of(f0, f1_[1]);
                y1_ = math::Double2::Of(v0, y1_[1]);
            }
            else
            {
                x1_ = math::Double2::Of(x1_[0], 0.0);
                f1_ = math::Double2::Of(f1_[0], f0);
                y1_ = math::Double2::Of(y1_[0], v0);
            }
            const math::Double2 out = Process(table, math::Double2::Of(fin0 ? x[0] : 0.0, fin1 ? x[1] : 0.0), comp);
            return math::Double2::Of(fin0 ? out[0] : 0.0, fin1 ? out[1] : 0.0);
        }
        const math::Double2 f = table.Integral(x);
        const math::Double2 d = x - x1_;
        const math::Double2 ad = math::Abs(d);
        math::Double2 averaged {};
        if (ad[0] > tolerance_ && ad[1] > tolerance_)
        {
            averaged = (f - f1_) / d;
        }
        else if (!(ad[0] > tolerance_ || ad[1] > tolerance_))
        {
            averaged = table.Value(0.5 * (x + x1_));
        }
        else
        {
            averaged = math::Double2::Of(
                ad[0] > tolerance_ ? (f[0] - f1_[0]) / d[0] : table.Value(0.5 * (x[0] + x1_[0])),
                ad[1] > tolerance_ ? (f[1] - f1_[1]) / d[1] : table.Value(0.5 * (x[1] + x1_[1])));
        }
        const math::Double2 nextY = (1.0 + comp) * averaged - comp * y1_;
        const bool ok0 = math::IsFinite(f[0]) && math::IsFinite(nextY[0]);
        const bool ok1 = math::IsFinite(f[1]) && math::IsFinite(nextY[1]);
        if (!ok0 || !ok1)
        {
            const double f0 = table.Integral(0.0);
            const double v0 = table.Value(0.0);
            x1_ = math::Double2::Of(ok0 ? x[0] : 0.0, ok1 ? x[1] : 0.0);
            f1_ = math::Double2::Of(ok0 ? f[0] : f0, ok1 ? f[1] : f0);
            y1_ = math::Double2::Of(ok0 ? nextY[0] : v0, ok1 ? nextY[1] : v0);
            return math::Double2::Of(ok0 ? nextY[0] : 0.0, ok1 ? nextY[1] : 0.0);
        }
        x1_ = x;
        f1_ = f;
        y1_ = nextY;
        return y1_;
    }

    void Flush() noexcept { y1_ = math::FlushTiny(y1_); }

private:
    math::Double2 x1_ = math::Double2::Splat(0.0);
    math::Double2 f1_ = math::Double2::Splat(0.0);
    math::Double2 y1_ = math::Double2::Splat(0.0);
    double tolerance_ = 1.0e-7;
};

// Exact cancellation-free first-order ADAA waveshaper for f(u) = u / sqrt(1 + u^2).
// Antiderivative difference (sqrt(1 + u^2) - sqrt(1 + u1^2)) / (u - u1) algebraicizes
// identically to (u + u1) / (sqrt(1 + u^2) + sqrt(1 + u1^2)), eliminating divide-by-zero
// and small-difference switching artifacts for scalar double and Double2 pairs.
template <typename T = double>
class Adaa1Algebraic
{
public:
    static T Zero() noexcept
    {
        if constexpr (std::is_same<T, math::Double2>::value)
            return math::Double2::Splat(0.0);
        else
            return 0.0;
    }

    static T One() noexcept
    {
        if constexpr (std::is_same<T, math::Double2>::value)
            return math::Double2::Splat(1.0);
        else
            return 1.0;
    }

    static T Splat(double v) noexcept
    {
        if constexpr (std::is_same<T, math::Double2>::value)
            return math::Double2::Splat(v);
        else
            return static_cast<T>(v);
    }

    void Reset(T rest = Zero()) noexcept
    {
        u1_ = rest;
        s1_ = math::Sqrt(One() + rest * rest);
        y1_ = rest / s1_;
    }

    // Evaluates mean f across [u1, u] where u is already pre-gained.
    T Process(T u, double droopCompensation = DroopCompensator<double>::kPole) noexcept
    {
        T sN {};
        T averaged {};
        if constexpr (std::is_same<T, math::Double2>::value)
        {
            const bool fin0 = math::IsFinite(u[0]);
            const bool fin1 = math::IsFinite(u[1]);
            if (!fin0 || !fin1)
            {
                if (!fin0 && !fin1)
                {
                    Reset();
                    return Zero();
                }
                const double u0 = fin0 ? u[0] : 0.0;
                const double u1 = fin1 ? u[1] : 0.0;
                if (!fin0)
                {
                    u1_ = math::Double2::Of(0.0, u1_[1]);
                    s1_ = math::Double2::Of(1.0, s1_[1]);
                    y1_ = math::Double2::Of(0.0, y1_[1]);
                }
                else
                {
                    u1_ = math::Double2::Of(u1_[0], 0.0);
                    s1_ = math::Double2::Of(s1_[0], 1.0);
                    y1_ = math::Double2::Of(y1_[0], 0.0);
                }
                const math::Double2 out = Process(math::Double2::Of(u0, u1), droopCompensation);
                return math::Double2::Of(fin0 ? out[0] : 0.0, fin1 ? out[1] : 0.0);
            }
            const math::Double2 absU = math::Abs(u);
            if (!(absU[0] > 1.0e10) && !(absU[1] > 1.0e10))
            {
                sN = math::Sqrt(math::MulAdd(One(), u, u));
            }
            else
            {
                sN = math::Double2::Of(
                    absU[0] > 1.0e10 ? absU[0] : math::Sqrt(1.0 + u[0] * u[0]),
                    absU[1] > 1.0e10 ? absU[1] : math::Sqrt(1.0 + u[1] * u[1]));
            }
            averaged = (u + u1_) / (sN + s1_);
            u1_ = u;
            s1_ = sN;
            if (droopCompensation == 0.0)
            {
                y1_ = averaged;
                return averaged;
            }
            const T comp = Splat(droopCompensation);
            y1_ = math::MulAdd(-(comp * y1_), One() + comp, averaged);
            return y1_;
        }
        else
        {
            if (!math::IsFinite(u))
            {
                Reset();
                return 0.0;
            }
            const double absU = math::Abs(u);
            sN = absU > 1.0e10 ? absU : math::Sqrt(1.0 + u * u);
            averaged = (u + u1_) / (sN + s1_);
            u1_ = u;
            s1_ = sN;
            if (droopCompensation == 0.0)
            {
                y1_ = averaged;
                return averaged;
            }
            const T comp = Splat(droopCompensation);
            y1_ = (One() + comp) * averaged - comp * y1_;
            return y1_;
        }
    }

    // Scaled helper guarding gain <= 0 or non-finite inputs (returns 0 and clears state cleanly).
    template <typename Gain = T>
    T ProcessGain(T x, Gain gain, double droopCompensation = DroopCompensator<double>::kPole) noexcept
    {
        if constexpr (std::is_same<T, math::Double2>::value)
        {
            math::Double2 gv {};
            if constexpr (std::is_same<Gain, math::Double2>::value)
                gv = gain;
            else
                gv = math::Double2::Splat(static_cast<double>(gain));
            const bool active0 = gv[0] > 0.0 && math::IsFinite(x[0]) && math::IsFinite(gv[0]);
            const bool active1 = gv[1] > 0.0 && math::IsFinite(x[1]) && math::IsFinite(gv[1]);
            if (!active0 && !active1)
            {
                Reset();
                return Zero();
            }
            if (!active0)
            {
                u1_ = math::Double2::Of(0.0, u1_[1]);
                s1_ = math::Double2::Of(1.0, s1_[1]);
                y1_ = math::Double2::Of(0.0, y1_[1]);
            }
            else if (!active1)
            {
                u1_ = math::Double2::Of(u1_[0], 0.0);
                s1_ = math::Double2::Of(s1_[0], 1.0);
                y1_ = math::Double2::Of(y1_[0], 0.0);
            }
            const math::Double2 u = math::Double2::Of(active0 ? x[0] * gv[0] : 0.0,
                                                      active1 ? x[1] * gv[1] : 0.0);
            const math::Double2 out = Process(u, droopCompensation);
            return math::Double2::Of(active0 ? out[0] : 0.0, active1 ? out[1] : 0.0);
        }
        else
        {
            if (!(gain > 0.0) || !math::IsFinite(x) || !math::IsFinite(static_cast<double>(gain)))
            {
                Reset();
                return 0.0;
            }
            return Process(x * static_cast<T>(gain), droopCompensation);
        }
    }

    void Flush() noexcept
    {
        u1_ = math::FlushTiny(u1_);
        y1_ = math::FlushTiny(y1_);
    }

private:
    T u1_ = Zero();
    T s1_ = One();
    T y1_ = Zero();
};

// Second-order ADAA processor with r = 2 - sqrt(3) allpass droop compensation.
class Adaa2
{
public:
    static constexpr double kCompensation = DroopCompensator<double>::kPole;

    template <class Table>
    void Reset(const Table& table, double rest = 0.0) noexcept
    {
        const auto init = table.GetIntegrals(rest);
        const double v = table.Value(rest);
        x1_ = rest;
        f1_ = init.f1;
        f2_ = init.f2;
        leftHalf_ = 0.5 * v;
        droop_.Reset(v);
        tolerance_ = table.Range() * 1.0e-4;
    }

    template <class Table>
    double Process(const Table& table, double x, bool compensate = true) noexcept
    {
        if (!math::IsFinite(x))
        {
            Reset(table, 0.0);
            return 0.0;
        }
        const auto cur = table.GetIntegrals(x);
        const double d = x - x1_;
        double rightHalf = 0.0;
        double nextLeft = 0.0;
        if (math::Abs(d) > tolerance_)
        {
            const double invD = 1.0 / d;
            const double d2 = (cur.f2 - f2_) * invD;
            rightHalf = (d2 - f1_) * invD;
            nextLeft = (cur.f1 - d2) * invD;
        }
        else
        {
            rightHalf = 0.5 * table.Value(x1_ + (1.0 / 3.0) * d);
            nextLeft = 0.5 * table.Value(x - (1.0 / 3.0) * d);
        }
        const double averaged = leftHalf_ + rightHalf;
        if (!math::IsFinite(cur.f1) || !math::IsFinite(cur.f2)
            || !math::IsFinite(averaged) || !math::IsFinite(nextLeft))
        {
            Reset(table, 0.0);
            return 0.0;
        }
        leftHalf_ = nextLeft;
        x1_ = x;
        f1_ = cur.f1;
        f2_ = cur.f2;
        if (!compensate)
            return averaged;
        return droop_.Process(averaged);
    }

    void Flush() noexcept
    {
        droop_.Flush();
        leftHalf_ = math::FlushTiny(leftHalf_);
    }

private:
    double x1_ = 0.0;
    double f1_ = 0.0;
    double f2_ = 0.0;
    double leftHalf_ = 0.0;
    DroopCompensator<double> droop_;
    double tolerance_ = 1.0e-4;
};

// Second-order ADAA processor in packed Double2 lanes.
class Adaa2Pair
{
public:
    template <class Table>
    void Reset(const Table& table, double rest = 0.0) noexcept
    {
        const auto init = table.GetIntegrals(rest);
        const double v = table.Value(rest);
        x1_ = math::Double2::Splat(rest);
        f1_ = math::Double2::Splat(init.f1);
        f2_ = math::Double2::Splat(init.f2);
        leftHalf_ = math::Double2::Splat(0.5 * v);
        droop_.Reset(math::Double2::Splat(v));
        tolerance_ = table.Range() * 1.0e-4;
    }

    template <class Table>
    math::Double2 Process(const Table& table, math::Double2 x, bool compensate = true) noexcept
    {
        const bool fin0 = math::IsFinite(x[0]);
        const bool fin1 = math::IsFinite(x[1]);
        if (!fin0 || !fin1)
        {
            if (!fin0 && !fin1)
            {
                Reset(table, 0.0);
                return math::Double2::Splat(0.0);
            }
            const auto init = table.GetIntegrals(0.0);
            const double v0 = table.Value(0.0);
            if (!fin0)
            {
                x1_ = math::Double2::Of(0.0, x1_[1]);
                f1_ = math::Double2::Of(init.f1, f1_[1]);
                f2_ = math::Double2::Of(init.f2, f2_[1]);
                leftHalf_ = math::Double2::Of(0.5 * v0, leftHalf_[1]);
                droop_.y1 = math::Double2::Of(v0, droop_.y1[1]);
                droop_.y2 = math::Double2::Of(v0, droop_.y2[1]);
            }
            else
            {
                x1_ = math::Double2::Of(x1_[0], 0.0);
                f1_ = math::Double2::Of(f1_[0], init.f1);
                f2_ = math::Double2::Of(f2_[0], init.f2);
                leftHalf_ = math::Double2::Of(leftHalf_[0], 0.5 * v0);
                droop_.y1 = math::Double2::Of(droop_.y1[0], v0);
                droop_.y2 = math::Double2::Of(droop_.y2[0], v0);
            }
            const math::Double2 out = Process(table, math::Double2::Of(fin0 ? x[0] : 0.0, fin1 ? x[1] : 0.0), compensate);
            return math::Double2::Of(fin0 ? out[0] : 0.0, fin1 ? out[1] : 0.0);
        }
        const auto cur = table.GetIntegrals(x);
        const math::Double2 d = x - x1_;
        const math::Double2 ad = math::Abs(d);
        math::Double2 rightHalf {};
        math::Double2 nextLeft {};
        if (ad[0] > tolerance_ && ad[1] > tolerance_)
        {
            const math::Double2 invD = 1.0 / d;
            const math::Double2 d2 = (cur.f2 - f2_) * invD;
            rightHalf = (d2 - f1_) * invD;
            nextLeft = (cur.f1 - d2) * invD;
        }
        else if (!(ad[0] > tolerance_ || ad[1] > tolerance_))
        {
            rightHalf = 0.5 * table.Value(x1_ + (1.0 / 3.0) * d);
            nextLeft = 0.5 * table.Value(x - (1.0 / 3.0) * d);
        }
        else
        {
            double r[2] {};
            double nl[2] {};
            for (int ch = 0; ch < 2; ++ch)
            {
                if (ad[ch] > tolerance_)
                {
                    const double invD = 1.0 / d[ch];
                    const double d2 = (cur.f2[ch] - f2_[ch]) * invD;
                    r[ch] = (d2 - f1_[ch]) * invD;
                    nl[ch] = (cur.f1[ch] - d2) * invD;
                }
                else
                {
                    r[ch] = 0.5 * table.Value(x1_[ch] + (1.0 / 3.0) * d[ch]);
                    nl[ch] = 0.5 * table.Value(x[ch] - (1.0 / 3.0) * d[ch]);
                }
            }
            rightHalf = math::Double2::Of(r[0], r[1]);
            nextLeft = math::Double2::Of(nl[0], nl[1]);
        }
        const math::Double2 averaged = leftHalf_ + rightHalf;
        const bool ok0 = math::IsFinite(cur.f1[0]) && math::IsFinite(cur.f2[0])
                      && math::IsFinite(averaged[0]) && math::IsFinite(nextLeft[0]);
        const bool ok1 = math::IsFinite(cur.f1[1]) && math::IsFinite(cur.f2[1])
                      && math::IsFinite(averaged[1]) && math::IsFinite(nextLeft[1]);
        if (!ok0 || !ok1)
        {
            const auto init = table.GetIntegrals(0.0);
            const double v0 = table.Value(0.0);
            leftHalf_ = math::Double2::Of(ok0 ? nextLeft[0] : 0.5 * v0, ok1 ? nextLeft[1] : 0.5 * v0);
            x1_ = math::Double2::Of(ok0 ? x[0] : 0.0, ok1 ? x[1] : 0.0);
            f1_ = math::Double2::Of(ok0 ? cur.f1[0] : init.f1, ok1 ? cur.f1[1] : init.f1);
            f2_ = math::Double2::Of(ok0 ? cur.f2[0] : init.f2, ok1 ? cur.f2[1] : init.f2);
            const math::Double2 safeAvg = math::Double2::Of(ok0 ? averaged[0] : 0.0, ok1 ? averaged[1] : 0.0);
            if (!ok0)
            {
                droop_.y1 = math::Double2::Of(v0, droop_.y1[1]);
                droop_.y2 = math::Double2::Of(v0, droop_.y2[1]);
            }
            if (!ok1)
            {
                droop_.y1 = math::Double2::Of(droop_.y1[0], v0);
                droop_.y2 = math::Double2::Of(droop_.y2[0], v0);
            }
            const math::Double2 out = compensate ? droop_.Process(safeAvg) : safeAvg;
            return math::Double2::Of(ok0 ? out[0] : 0.0, ok1 ? out[1] : 0.0);
        }
        leftHalf_ = nextLeft;
        x1_ = x;
        f1_ = cur.f1;
        f2_ = cur.f2;
        if (!compensate)
            return averaged;
        return droop_.Process(averaged);
    }

    void Flush() noexcept
    {
        droop_.Flush();
        leftHalf_ = math::FlushTiny(leftHalf_);
    }

private:
    math::Double2 x1_ = math::Double2::Splat(0.0);
    math::Double2 f1_ = math::Double2::Splat(0.0);
    math::Double2 f2_ = math::Double2::Splat(0.0);
    math::Double2 leftHalf_ = math::Double2::Splat(0.0);
    DroopCompensator<math::Double2> droop_;
    double tolerance_ = 1.0e-4;
};

} // namespace protocodus::dsp::waveshapers
