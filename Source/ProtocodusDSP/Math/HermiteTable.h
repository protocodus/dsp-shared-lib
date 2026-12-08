#pragma once

// A smooth function of one variable as a table of cubic Hermite pieces,
// built once from the function and its derivative and read per sample for
// the value and its slope, which a Newton solver needs together. Between
// the knots the value and slope are continuous; outside [from, to] the
// table continues as the straight line of its end value and slope.
//
// The table lives in the object, filled by Build at setup time (Build may
// call libm freely), so nothing is computed when a device loads.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <array>

namespace protocodus::dsp::math {

template <int Intervals>
class HermiteTable
{
public:
    struct Sample
    {
        double value = 0.0;
        double slope = 0.0;
    };

    struct PairSample
    {
        Double2 value {};
        Double2 slope {};
    };

    // `function(x)` returns {f(x), f'(x)}.
    template <typename Function>
    void Build(Function function, double from_, double to_) noexcept
    {
        from = from_;
        to = to_;
        step = (to - from) / Intervals;
        scale = 1.0 / step;
        Sample left = function(from);
        first = left;
        for (int i = 0; i < Intervals; ++i)
        {
            const Sample right = function(from + (i + 1) * step);
            // Cubic in t = (x - x_i)/h through the two ends' values and slopes.
            const double m0 = left.slope * step, m1 = right.slope * step;
            const double dy = right.value - left.value;
            pieces[i] = {left.value, m0, 3.0 * dy - 2.0 * m0 - m1, -2.0 * dy + m0 + m1};
            left = right;
        }
        last = left;
    }

    Sample Evaluate(double x) const noexcept
    {
        if (!(x > from))
            return {first.value + first.slope * (x - from), first.slope};
        if (x >= to)
            return {last.value + last.slope * (x - to), last.slope};
        const double position = (x - from) * scale;
        int i = static_cast<int>(position);
        i = i < Intervals ? i : Intervals - 1;
        const double t = position - i;
        const Piece& p = pieces[i];
        const double value = ((p.c3 * t + p.c2) * t + p.c1) * t + p.c0;
        const double slope = ((3.0 * p.c3 * t + 2.0 * p.c2) * t + p.c1) * scale;
        return {value, slope};
    }

    PairSample EvaluatePair(Double2 x) const noexcept
    {
        if (x[0] > from && x[0] < to && x[1] > from && x[1] < to)
        {
            const Double2 position = (x - from) * scale;
            int i0 = static_cast<int>(position[0]);
            int i1 = static_cast<int>(position[1]);
            i0 = i0 < Intervals ? i0 : Intervals - 1;
            i1 = i1 < Intervals ? i1 : Intervals - 1;
            const Double2 t = position - Double2::Of(static_cast<double>(i0), static_cast<double>(i1));
            const Piece& p0 = pieces[i0];
            const Piece& p1 = pieces[i1];
            const Double2 c0 = Double2::Of(p0.c0, p1.c0);
            const Double2 c1 = Double2::Of(p0.c1, p1.c1);
            const Double2 c2 = Double2::Of(p0.c2, p1.c2);
            const Double2 c3 = Double2::Of(p0.c3, p1.c3);
            const Double2 value = MulAdd(c0, MulAdd(c1, MulAdd(c2, c3, t), t), t);
            const Double2 slope = MulAdd(c1, MulAdd(2.0 * c2, 3.0 * c3, t), t) * scale;
            return {value, slope};
        }
        const Sample s0 = Evaluate(x[0]), s1 = Evaluate(x[1]);
        return {Double2::Of(s0.value, s1.value), Double2::Of(s0.slope, s1.slope)};
    }

    double Value(double x) const noexcept { return Evaluate(x).value; }

private:
    struct Piece
    {
        double c0 = 0.0, c1 = 0.0, c2 = 0.0, c3 = 0.0;
    };

    double from = 0.0, to = 1.0, step = 1.0, scale = 1.0;
    Sample first {}, last {};
    std::array<Piece, Intervals> pieces {};
};

} // namespace protocodus::dsp::math
