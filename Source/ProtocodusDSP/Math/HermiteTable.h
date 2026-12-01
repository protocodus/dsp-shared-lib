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

    double Value(double x) const noexcept { return Evaluate(x).value; }

private:
    struct Piece
    {
        double c0 = 0.0, c1 = 0.0, c2 = 0.0, c3 = 0.0;
    };

    std::array<Piece, Intervals> pieces {};
    Sample first {}, last {};
    double from = 0.0, to = 1.0, step = 1.0, scale = 1.0;
};

} // namespace protocodus::dsp::math
