#pragma once

// Setup-time phase, tuning error and fitting for a dispersive string waveguide.
#include "ProtocodusDSP/Filters/SecondOrderAllpass.h"
#include "ProtocodusDSP/Filters/StringLoss.h"
#include "ProtocodusDSP/Filters/Thiran.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/Complex.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/LinearAlgebra.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>

namespace protocodus::dsp::filters {

namespace detail {

// Reuse the same unit-circle rotation for both the lag and its derivative.
inline double AllpassLagAt(double a, double omega, math::Complex rotation) noexcept
{
    return omega - 2.0 * math::Atan2(a * rotation.im, 1.0 + a * rotation.re);
}

inline double AllpassGroupDelayAt(double a, double cosine) noexcept
{
    return (1.0 - a * a) / (1.0 + 2.0 * a * cosine + a * a);
}

} // namespace detail

// Phase lag in radians and group delay in samples for (a + z^-1)/(1 + a z^-1).
inline double FirstOrderAllpassLag(double a, double omega) noexcept
{
    return detail::AllpassLagAt(a, omega, math::ExpI(omega));
}

inline double FirstOrderAllpassGroupDelay(double a, double omega) noexcept
{
    return detail::AllpassGroupDelayAt(a, math::Cos(omega));
}

namespace detail {

// Both the bounded first-order search and the mixed-order fit use the
// same loop equation. A visitor can stop at the first uncompetitive error.
template <bool FirstOrderSearch, std::size_t Parameters, class Visit>
inline bool VisitDispersionErrors(const std::array<double, Parameters>& fit,
                                  int stages, int pairs, double omega1, double inharmonicity,
                                  int partials, double minimumDelay, Visit visit) noexcept
{
    static_assert(Parameters >= 1, "The fit needs a first-order coefficient");
    constexpr std::size_t capacity = (Parameters - 1) / 2;
    constexpr double pi = math::kPi;
    if (stages < 0 || pairs < 0 || static_cast<std::size_t>(pairs) > capacity
        || partials < 2 || partials == std::numeric_limits<int>::max()
        || !(omega1 > 0.0 && omega1 < pi && inharmonicity >= 0.0 && minimumDelay >= 0.0)
        || !(math::Abs(fit[0]) < 1.0))
        return false;

    // Poles are constant for the entire trial. Each lag evaluation also
    // shares one rotation among all the second-order sections.
    const auto count = static_cast<std::size_t>(pairs);
    std::array<math::Complex, capacity> poles {};
    for (std::size_t k = 0; k < count; ++k)
    {
        const double r = fit[1 + 2 * k], theta = fit[2 + 2 * k];
        if (!(r >= 0.0 && r < 1.0 && theta >= 0.0 && theta <= pi))
            return false;
        poles[k] = math::Polar(r, theta);
    }
    const auto lag = [&] (double omega, math::Complex rotation)
    {
        double total = stages * detail::AllpassLagAt(fit[0], omega, rotation);
        if (count > 0)
        {
            const math::Complex z1 = math::Conj(rotation);
            for (std::size_t k = 0; k < count; ++k)
            {
                const auto pole = poles[k];
                total += 2.0 * omega + 2.0 * (math::Arg(1.0 - pole * z1)
                                            + math::Arg(1.0 - math::Conj(pole) * z1));
            }
        }
        return total;
    };
    const auto groupDelay = [&] (double omega, math::Complex rotation)
    {
        double total = stages * detail::AllpassGroupDelayAt(fit[0], rotation.re);
        for (std::size_t k = 0; k < count; ++k)
        {
            const double r = fit[1 + 2 * k], theta = fit[2 + 2 * k];
            total += (1.0 - r * r) / (1.0 - 2.0 * r * math::Cos(omega - theta) + r * r)
                   + (1.0 - r * r) / (1.0 - 2.0 * r * math::Cos(omega + theta) + r * r);
        }
        return total;
    };

    // The original grid search contracts the multiply and subtraction
    // where supported. The mixed-order solver rounds the complete lag
    // first, including its initial trial with zero pole pairs.
    static_assert(!FirstOrderSearch || Parameters == 1);
    const double delay = FirstOrderSearch
        ? (2.0 * pi - stages * FirstOrderAllpassLag(fit[0], omega1)) / omega1
        : (2.0 * pi - lag(omega1, math::ExpI(omega1))) / omega1;
    if (!(delay >= minimumDelay) || !math::IsFinite(delay))
        return false;
    for (int n = 2; n <= partials; ++n)
    {
        const double target = omega1 * StretchedPartial(n, inharmonicity);
        if (!(target > 0.0 && target < pi))
            return false;
        // Solve for a round-trip lag of n cycles. The derivative of the
        // allpass lag is its group delay. Keep the four fixed Newton steps.
        double omega = target;
        for (int iteration = 0; iteration < 4; ++iteration)
        {
            const auto rotation = math::ExpI(omega);
            omega -= (omega * delay + lag(omega, rotation) - 2.0 * pi * n)
                   / (delay + groupDelay(omega, rotation));
        }
        // Keep large positive misses as penalties for the outer fit, even
        // when an intermediate trial puts a resonance above Nyquist.
        if (!(omega > 0.0) || !math::IsFinite(omega))
            return false;
        if (!visit(n, 1200.0 * math::Log2(omega / target)))
            break;
    }
    return true;
}

} // namespace detail

// Tune a pure delay plus allpasses to omega1 (radians/sample). fit[0] is
// the coefficient of each of 'stages' first-order sections, followed by
// 'pairs' (radius, angle in radians) conjugate pole pairs. The caller picks
// the trial parameters, highest partial and minimum remaining delay in samples.
// On success cents[n - 2] holds the signed error for n = 2 through partials.
// Discard the trial on failure, including any partially written errors.
template <std::size_t Parameters, std::size_t Errors>
inline bool StringDispersionErrors(const std::array<double, Parameters>& fit,
                                   int stages, int pairs, double omega1, double inharmonicity,
                                   int partials, double minimumDelay,
                                   std::array<double, Errors>& cents) noexcept
{
    if (partials < 2 || static_cast<std::size_t>(partials - 1) > Errors)
        return false;
    return detail::VisitDispersionErrors<false>(fit, stages, pairs, omega1, inharmonicity, partials,
                                         minimumDelay, [&] (int n, double error) {
        cents[static_cast<std::size_t>(n - 2)] = error;
        return true;
    });
}

struct FirstOrderDispersion
{
    int stages = 1;
    double coefficient = 0.0;
    double worstCents = std::numeric_limits<double>::infinity();
};

// Search the fewest identical sections meeting tolerance, or the smallest
// worst error if none qualifies. Set firstStage == lastStage to retry at
// a fixed order. Infinite worstCents indicates no feasible section count.
inline FirstOrderDispersion SearchFirstOrderDispersion(double omega1, double inharmonicity,
                                                       int partials, double minimumDelay,
                                                       int firstStage, int lastStage,
                                                       double toleranceCents) noexcept
{
    FirstOrderDispersion best;
    if (firstStage < 1 || firstStage > lastStage || !(toleranceCents >= 0.0)
        || partials < 2 || !(omega1 > 0.0 && omega1 < math::kPi && inharmonicity >= 0.0)
        || !(omega1 * StretchedPartial(partials, inharmonicity) < math::kPi))
        return best;

    // Coarse grid from 0 to -0.95 at 0.02 spacing, then refine at 0.0025
    // around its winner. A tie keeps the earlier (coarser) candidate.
    constexpr int lastStep = 380, coarse = 8;
    for (int stages = firstStage; ; ++stages)
    {
        FirstOrderDispersion found;
        const auto tryStep = [&] (int step) {
            const std::array<double, 1> fit {-0.0025 * step};
            double worst = 0.0;
            const bool valid = detail::VisitDispersionErrors<true>(fit, stages, 0, omega1,
                inharmonicity, partials, minimumDelay, [&] (int, double error) {
                    worst = std::max(worst, math::Abs(error));
                    return worst < found.worstCents;
                });
            if (valid && worst < found.worstCents)
                found = { stages, fit[0], worst };
            return valid;
        };

        int centre = 0;
        for (int step = 0; step <= lastStep; step += coarse)
        {
            const double previous = found.worstCents;
            if (!tryStep(step))
                break;
            if (found.worstCents < previous)
                centre = step;
        }
        for (int step = std::max(0, centre - coarse + 1); step < std::min(lastStep + 1, centre + coarse); ++step)
            tryStep(step);
        if (found.worstCents < best.worstCents)
            best = found;
        if (best.worstCents <= toleranceCents || stages == lastStage
            || !math::IsFinite(found.worstCents))
            return best;
    }
}

namespace detail {

// Solve the damped normal equations by elimination with partial pivoting.
// Only the leading active columns of the fit and residuals rows of J are used.
template <std::size_t Parameters, std::size_t Errors>
inline bool DispersionStep(const std::array<std::array<double, Errors>, Parameters>& jacobian,
                           const std::array<double, Errors>& cents,
                           std::size_t active, std::size_t residuals, double damping,
                           std::array<double, Parameters>& delta) noexcept
{
    std::array<std::array<double, Parameters + 1>, Parameters> system {};
    for (std::size_t row = 0; row < active; ++row)
    {
        const auto& u = jacobian[row];
        for (std::size_t column = 0; column < active; ++column)
        {
            double sum = 0.0;
            for (std::size_t i = 0; i < residuals; ++i)
                sum += u[i] * jacobian[column][i];
            system[row][column] = sum;
        }
        double gradient = 0.0;
        for (std::size_t i = 0; i < residuals; ++i)
            gradient += u[i] * cents[i];
        system[row][active] = -gradient;
        system[row][row] *= 1.0 + damping;
    }
    for (std::size_t column = 0; column < active; ++column)
    {
        std::size_t pivot = column;
        for (std::size_t row = column + 1; row < active; ++row)
            if (math::Abs(system[row][column]) > math::Abs(system[pivot][column]))
                pivot = row;
        std::swap(system[column], system[pivot]);
        const double diagonal = system[column][column];
        if (!(math::Abs(diagonal) > 1.0e-300))
            return false;
        for (std::size_t row = column + 1; row < active; ++row)
        {
            const double factor = system[row][column] / diagonal;
            for (std::size_t k = column; k <= active; ++k)
                system[row][k] -= factor * system[column][k];
        }
    }
    for (std::size_t row = active; row-- > 0; )
    {
        double sum = system[row][active];
        for (std::size_t k = row + 1; k < active; ++k)
            sum -= system[row][k] * delta[k];
        delta[row] = sum / system[row][row];
    }
    return true;
}

} // namespace detail

// Positive first-order coefficients flatten the upper partials. A trial
// crossing zero can either be rejected or projected onto the boundary.
enum class DispersionBoundary { RejectPositive, ClampToZero };

// Levenberg-Marquardt refinement of a caller-seeded StringDispersionErrors
// cascade. False means the starting fit was invalid. Otherwise keep the
// best accepted fit and its errors, even when the solve stalls. The caller
// decides whether to add more sections or keep the first-order design.
template <std::size_t Parameters, std::size_t Errors>
inline bool FitStringDispersion(std::array<double, Parameters>& fit, int stages, int pairs,
                                double omega1, double inharmonicity, int partials, double minimumDelay,
                                DispersionBoundary boundary, std::array<double, Errors>& cents) noexcept
{
    static_assert(Parameters >= 1, "The fit needs a first-order coefficient");
    if (pairs < 0 || static_cast<std::size_t>(pairs) > (Parameters - 1) / 2
        || partials < 2 || static_cast<std::size_t>(partials - 1) > Errors)
        return false;

    const std::size_t active = 1 + 2 * static_cast<std::size_t>(pairs);
    const auto residuals = static_cast<std::size_t>(partials - 1);
    const auto cost = [&] (const auto& p, auto& errors) {
        constexpr double invalid = std::numeric_limits<double>::infinity();
        // Keep the search away from unit poles and real-axis pole pairs.
        if (!(p[0] <= 0.0 && p[0] > -0.98))
            return invalid;
        for (std::size_t k = 1; k < active; k += 2)
            if (!(p[k] >= 0.0 && p[k] < 0.99 && p[k + 1] > 0.0 && p[k + 1] < math::kPi))
                return invalid;
        if (!StringDispersionErrors(p, stages, pairs, omega1, inharmonicity, partials, minimumDelay, errors))
            return invalid;
        double sum = 0.0;
        for (std::size_t i = 0; i < residuals; ++i)
            sum += errors[i] * errors[i];
        return sum;
    };
    double current = cost(fit, cents);
    if (!math::IsFinite(current))
        return false;
    double damping = 1.0e-3;
    std::array<std::array<double, Errors>, Parameters> jacobian {};
    std::array<double, Errors> trial {};
    bool refresh = true;
    for (int iteration = 0; iteration < 100 && damping < 1.0e10; ++iteration)
    {
        // A rejected step changes only damping. Reuse the derivatives at
        // the unchanged fit until the next accepted update.
        if (refresh)
        {
            for (std::size_t j = 0; j < active; ++j)
            {
                constexpr double step = 1.0e-7;
                auto& column = jacobian[j];
                auto nudged = fit;
                nudged[j] += step;
                double sign = 1.0;
                if (!math::IsFinite(cost(nudged, trial)))
                {
                    nudged[j] -= 2.0 * step;
                    sign = -1.0;
                    if (!math::IsFinite(cost(nudged, trial)))
                    {
                        column.fill(0.0);
                        continue;
                    }
                }
                for (std::size_t i = 0; i < residuals; ++i)
                    column[i] = sign * (trial[i] - cents[i]) / step;
            }
            refresh = false;
        }
        std::array<double, Parameters> delta {};
        if (detail::DispersionStep(jacobian, cents, active, residuals, damping, delta))
        {
            auto next = fit;
            for (std::size_t k = 0; k < active; ++k)
                next[k] += delta[k];
            if (boundary == DispersionBoundary::ClampToZero)
                next[0] = std::min(0.0, next[0]);
            const double candidate = cost(next, trial);
            if (candidate < current)
            {
                const bool settled = current - candidate < 1.0e-6 * current;
                fit = next;
                cents = trial;
                current = candidate;
                damping = std::max(1.0e-9, damping / 3.0);
                if (settled)
                    break;
                refresh = true;
                continue;
            }
        }
        damping *= 4.0;
    }
    return true;
}

struct StringDispersionDesign
{
    static constexpr std::size_t maxPairs = 4;
    int stages = 1;
    double coefficient = 0.0;
    double worstCents = std::numeric_limits<double>::infinity();
    int pairs = 0;
    // Denominator coefficients { c1, c2 } of each second-order allpass.
    std::array<std::array<double, 2>, maxPairs> pair {};
};

struct StringDispersionOptions
{
    int maximumStages;
    double minimumDelay;
    double bandLimitHz;
    double poleWidthHz;
    std::array<double, StringDispersionDesign::maxPairs> poleFrequenciesHz;
    DispersionBoundary boundary;
    double retryCents;
};

// First search identical first-order stages over at most twelve harmonics.
// For longer strings, refine over the stretched partials below the band
// limit. Infinite worstCents means no feasible design.
inline StringDispersionDesign DesignStringDispersion(double fundamental, double inharmonicity,
                                                     double sampleRate, const StringDispersionOptions& options,
                                                     bool refine = true) noexcept
{
    if (!(fundamental > 0.0 && math::IsFinite(fundamental) && sampleRate > 0.0 && math::IsFinite(sampleRate)
          && options.bandLimitHz > 0.0 && math::IsFinite(options.bandLimitHz)
          && inharmonicity >= 0.0 && math::IsFinite(inharmonicity)
          && options.minimumDelay >= 0.0 && math::IsFinite(options.minimumDelay)
          && options.maximumStages >= 1 && options.retryCents >= 0.0))
        return {};
    if (refine)
    {
        if (!(options.poleWidthHz > 0.0 && math::IsFinite(options.poleWidthHz)))
            return {};
        for (double hz : options.poleFrequenciesHz)
            if (!(hz > 0.0 && math::IsFinite(hz)))
                return {};
    }
    const double omega1 = 2.0 * math::kPi * fundamental / sampleRate;
    const double count = std::clamp(options.bandLimitHz / fundamental, 2.0, 12.0);
    const auto search = [&](int firstStage) {
        const auto best = SearchFirstOrderDispersion(omega1, inharmonicity, static_cast<int>(count),
            options.minimumDelay, firstStage, options.maximumStages, 1.0);
        return StringDispersionDesign { best.stages, best.coefficient, best.worstCents };
    };
    const auto chosen = search(1);
    if (!refine)
        return chosen;

    // Count once for both the initial design and a possible fixed-order retry.
    constexpr int maxErrors = 64;
    int partials = 1;
    while (partials < maxErrors + 1
           && fundamental * StretchedPartial(partials + 1, inharmonicity) < options.bandLimitHz)
        ++partials;
    const double radius = partials > 12 ? math::Exp(-2.0 * math::kPi * options.poleWidthHz / sampleRate) : 0.0;
    const auto extend = [&](StringDispersionDesign best) {
        if (partials <= 12)
            return best;
        std::array<double, maxErrors> cents {};
        std::array<double, 1 + 2 * StringDispersionDesign::maxPairs> fit {};
        fit[0] = best.coefficient;
        if (!StringDispersionErrors(fit, best.stages, 0, omega1, inharmonicity, partials,
                                    options.minimumDelay, cents))
            return best;
        const auto worst = [&] {
            double error = 0.0;
            for (int n = 2; n <= partials; ++n)
                error = std::max(error, math::Abs(cents[static_cast<std::size_t>(n - 2)]));
            return error;
        };
        best.worstCents = worst();
        // Start with two pairs. Append one seed at a time to the last
        // accepted fit, even if an earlier order still has the best peak error.
        for (std::size_t pairs = 2; pairs <= best.pair.size(); ++pairs)
        {
            for (std::size_t k = pairs == 2 ? 0 : pairs - 1; k < pairs; ++k)
            {
                fit[1 + 2 * k] = radius;
                fit[2 + 2 * k] = 2.0 * math::kPi * options.poleFrequenciesHz[k] / sampleRate;
            }
            if (!FitStringDispersion(fit, best.stages, static_cast<int>(pairs), omega1, inharmonicity,
                                     partials, options.minimumDelay, options.boundary, cents))
                break;
            const double error = worst();
            if (error < best.worstCents)
            {
                best.coefficient = fit[0];
                best.pairs = static_cast<int>(pairs);
                best.worstCents = error;
                for (std::size_t k = 0; k < pairs; ++k)
                {
                    const double r = fit[1 + 2 * k];
                    best.pair[k] = { -2.0 * r * math::Cos(fit[2 + 2 * k]), r * r };
                }
            }
            if (best.worstCents <= 2.0)
                break;
        }
        return best;
    };
    auto best = extend(chosen);
    if (best.worstCents > options.retryCents && chosen.stages < options.maximumStages)
    {
        const auto most = search(options.maximumStages);
        if (math::IsFinite(most.worstCents))
        {
            const auto retry = extend(most);
            if (retry.worstCents < best.worstCents)
                best = retry;
        }
    }
    return best;
}

// Fit a Thiran read and one or more allpass pairs to weighted partial
// errors. The model owns the partials, lag, weights and phase derivatives.
// A trial requests only errors (null Jacobian). After acceptance the errors
// already contain that trial, so a model can update just the Jacobian.
enum class DispersionFitPass { Initial, Trial, Accepted };

// Equivalent relative penalties can round differently near convergence.
// Preserve the calibration's order of operations when comparing costs.
enum class DispersionPull { PreScaled, DivideLast };

namespace detail {

// Keep the reduction independent of the model's buffer capacity. Inlining
// a small fixed bound into Clang's reduction can switch the combination of
// vector products and scalar FMAs and change which trial is accepted.
template <int Order, int Capacity, DispersionPull Pull, int Values, class Evaluate>
#if defined(__clang__)
__attribute__((noinline))
#endif
inline void FitThiranPartials(double (&x)[Values], int count, double omega0,
                              int delayCapacity, double pull, Evaluate& evaluate) noexcept
{
    double start[Order] {};
    double scale[Order] {};
    for (int i = 1; i < Order; ++i)
    {
        start[i] = x[i];
        scale[i] = pull / start[i];
    }

    const double maxDecay = Order == 3 ? 40.0 : std::min(100.0, 4.0 / omega0);
    const double maxPole = Order == 3 ? 20.0 : 0.95 * math::kPi / omega0;
    const auto cost = [&](const double* errors, const double* values) {
        double sum = 0.0;
        for (int i = 0; i < count; ++i)
            sum += errors[i] * errors[i];
        for (int i = 1; i < Order; ++i)
        {
            const double delta = values[i] - start[i];
            const double offset = Pull == DispersionPull::DivideLast
                ? pull * delta / start[i] : scale[i] * delta;
            sum += offset * offset;
        }
        return sum;
    };

    // Hold the integer tap fixed during a damped solve. If the delay moved
    // across a tap boundary, evaluate the new read before fitting again.
    constexpr int iterations = Order == 3 ? 60 : 8;
    for (int round = 0; round < 4; ++round)
    {
        const int anchor = Thiran2DelayAnchor(x[0]);
        double errors[Capacity] {};
        double jacobian[Capacity][Order] {};
        evaluate(x, anchor, errors, jacobian, DispersionFitPass::Initial);
        double current = cost(errors, x);
        double damping = 1.0e-4;
        for (int iteration = 0; iteration < iterations; ++iteration)
        {
            // Form J^T J once per accepted step, retaining the per-partial
            // summation order. Retry with different damping on rejection.
            double normal[Order][Order] {};
            double gradient[Order] {};
            for (int row = 0; row < Order; ++row)
            {
                for (int column = 0; column <= row; ++column)
                {
                    for (int i = 0; i < count; ++i)
                        normal[row][column] += jacobian[i][row] * jacobian[i][column];
                    normal[column][row] = normal[row][column];
                }
                for (int i = 0; i < count; ++i)
                    gradient[row] -= jacobian[i][row] * errors[i];
                normal[row][row] += scale[row] * scale[row];
                if (row > 0)
                    gradient[row] -= scale[row] * scale[row] * (x[row] - start[row]);
            }

            double improvement = 0.0;
            for (int attempt = 0; attempt < 10; ++attempt)
            {
                double damped[Order][Order] {};
                for (int row = 0; row < Order; ++row)
                    for (int column = 0; column < Order; ++column)
                        damped[row][column] = normal[row][column]
                            + (row == column ? damping * normal[row][row] + 1.0e-15 : 0.0);
                double step[Order] {};
                if (!math::SolveLinearSystem(damped, gradient, step, 1.0e-13))
                {
                    damping *= 8.0;
                    continue;
                }
                double trial[Values] {};
                std::copy(x, x + Values, trial);
                for (int i = 0; i < Order; ++i)
                    trial[i] += step[i];
                trial[0] = std::clamp(trial[0], 3.0, static_cast<double>(delayCapacity - 3));
                for (int i = 1; i < Order; i += 2)
                {
                    trial[i] = std::clamp(trial[i], 0.1, maxDecay);
                    trial[i + 1] = std::clamp(trial[i + 1], 0.05, maxPole);
                }
                double next[Capacity] {};
                evaluate(trial, anchor, next, nullptr, DispersionFitPass::Trial);
                const double candidate = cost(next, trial);
                if (candidate < current)
                {
                    improvement = (current - candidate) / current;
                    std::copy(trial, trial + Order, x);
                    std::copy(next, next + count, errors);
                    current = candidate;
                    damping = std::max(damping * 0.2, 1.0e-12);
                    break;
                }
                damping *= 8.0;
            }
            if (improvement < 1.0e-10 || iteration + 1 == iterations)
                break;
            evaluate(x, anchor, errors, jacobian, DispersionFitPass::Accepted);
        }
        if (Thiran2DelayAnchor(x[0]) == anchor)
            break;
    }
}

} // namespace detail

// x = { delay in samples, decay ratio, pole ratio, ... }. Vary the first
// Order entries and leave the remaining sections fixed. The delay must
// have room for the Thiran read at both ends of the line. Positive seeds
// and pull keep the fit close to its starting ratios through bends.
// Call evaluate(values, tap, errors, jacobian, pass). Initial requests
// count weighted errors and their derivatives. Trial requests only errors.
// Accepted reuses those errors and requests derivatives at the new values.
// Invalid counts, rates, bounds or seeds leave the design unchanged.
// No dynamic storage. Each solve is bounded even for a rejected trial.
template <int Order, int Capacity, DispersionPull Pull = DispersionPull::PreScaled,
          int Values, class Evaluate>
inline void RefineThiranDispersion(double (&x)[Values], int count, double omega0,
                                   int delayCapacity, double pull, Evaluate evaluate) noexcept
{
    static_assert(Order >= 3 && Order % 2 == 1 && Order <= Values && Capacity > 0);
    if (count < 1 || count > Capacity || delayCapacity < 6
        || !(omega0 > 0.0 && omega0 < math::kPi) || !(pull >= 0.0 && math::IsFinite(pull))
        || !(x[0] >= 3.0 && x[0] <= delayCapacity - 3))
        return;
    for (int i = 1; i < Order; ++i)
        if (!(x[i] > 0.0 && math::IsFinite(x[i])))
            return;
    detail::FitThiranPartials<Order, Capacity, Pull>(
        x, count, omega0, delayCapacity, pull, evaluate);
}

// Match the loop phase at three frequencies with a Thiran read and one
// dispersive allpass. fixedLag is the remaining filter lag less the target
// phase at each point, in radians. Reuse this setup for different seeds.
class StringDispersionCollocation
{
    using Triple = std::array<double, 3>;

public:
    StringDispersionCollocation(double omega0, double maximumDelay, const Triple& omega,
                                const Triple& fixedLag) noexcept
        : omega0_(omega0), maximumDelay_(maximumDelay), omega_(omega), fixedLag_(fixedLag),
          basis_ { SecondOrderAllpassBasis(omega[0]), SecondOrderAllpassBasis(omega[1]),
                   SecondOrderAllpassBasis(omega[2]) } {}

    // Fit { delay in samples, decay ratio, pole ratio } and return the
    // maximum absolute residual at the final tap. Invalid inputs return
    // infinity without changing the seed.
    double Refine(Triple& fit) const noexcept
    {
        constexpr double invalid = std::numeric_limits<double>::infinity();
        if (!(omega0_ > 0.0 && math::IsFinite(omega0_) && maximumDelay_ <= std::numeric_limits<int>::max()
              && fit[0] >= 3.0 && fit[0] <= maximumDelay_ && fit[1] >= 0.1 && fit[1] <= 30.0
              && fit[2] >= 0.05 && fit[2] <= 15.0))
            return invalid;
        // A stretched upper point can exceed pi at low host rates. Keep
        // its unwrapped frequency in the integer tap's phase.
        for (std::size_t i = 0; i < 3; ++i)
            if (!(omega_[i] > 0.0) || !math::IsFinite(omega_[i]) || !math::IsFinite(fixedLag_[i]))
                return invalid;

        // A fixed integer tap keeps the residual smooth during Newton
        // steps. If the delay moves to another tap, fit again there.
        int tap = Thiran2DelayAnchor(fit[0]);
        for (int round = 0; round < 4; ++round)
        {
            const double error = RefineAtTap(fit, tap);
            const int next = Thiran2DelayAnchor(fit[0]);
            if (next == tap)
                return error;
            tap = next;
        }
        return Worst(Residual(Read(fit[0], tap), Section(fit)));
    }

private:
    Triple Read(double delay, int tap) const noexcept
    {
        double a1, a2;
        Thiran2Coefficients(delay - tap, a1, a2);
        Triple lag;
        for (std::size_t i = 0; i < 3; ++i)
            lag[i] = tap * omega_[i] + basis_[i].Phase(a1, a2);
        return lag;
    }

    Triple Section(const Triple& fit) const noexcept
    {
        double a1, a2;
        SecondOrderAllpassCoefficients(omega0_, fit[1], fit[2], a1, a2);
        Triple lag;
        for (std::size_t i = 0; i < 3; ++i)
            lag[i] = basis_[i].Phase(a1, a2);
        return lag;
    }

    Triple Residual(const Triple& read, const Triple& section) const noexcept
    {
        Triple r;
        for (std::size_t i = 0; i < 3; ++i)
            r[i] = read[i] + section[i] + fixedLag_[i];
        return r;
    }

    static double Worst(const Triple& r) noexcept
    {
        return std::max({ math::Abs(r[0]), math::Abs(r[1]), math::Abs(r[2]) });
    }

    double RefineAtTap(Triple& fit, int tap) const noexcept
    {
        constexpr Triple step { 0.02, 0.01, 0.01 };
        auto read = Read(fit[0], tap);
        auto section = Section(fit);
        auto residual = Residual(read, section);
        double error = Worst(residual);
        for (int iteration = 0; iteration < 9 && error >= 1.0e-10; ++iteration)
        {
            // Delay changes only the read, either ratio only the section.
            // Difference complete residuals to preserve rounding.
            double jacobian[3][3];
            for (std::size_t j = 0; j < 3; ++j)
            {
                const auto moved = [&](double delta) {
                    if (j == 0)
                        return Residual(Read(fit[0] + delta, tap), section);
                    auto trial = fit;
                    trial[j] += delta;
                    return Residual(read, Section(trial));
                };
                const auto high = moved(step[j]);
                const auto low = moved(-step[j]);
                for (std::size_t i = 0; i < 3; ++i)
                    jacobian[i][j] = (high[i] - low[i]) / (2.0 * step[j]);
            }
            const double rhs[] { -residual[0], -residual[1], -residual[2] };
            double update[3];
            if (!math::SolveLinearSystem(jacobian, rhs, update, 1.0e-13))
                break;

            const double previous = error;
            for (double amount = 1.0; amount >= 0.03125; amount *= 0.5)
            {
                const Triple trial {
                    std::clamp(fit[0] + amount * update[0], 3.0, maximumDelay_),
                    std::clamp(fit[1] + amount * update[1], 0.1, 30.0),
                    std::clamp(fit[2] + amount * update[2], 0.05, 15.0)
                };
                const auto nextRead = Read(trial[0], tap);
                const auto nextSection = Section(trial);
                const auto next = Residual(nextRead, nextSection);
                const double norm = Worst(next);
                if (norm < previous)
                {
                    fit = trial;
                    read = nextRead;
                    section = nextSection;
                    residual = next;
                    error = norm;
                    break;
                }
            }
            if (error == previous)
                break;
        }
        return error;
    }

    double omega0_, maximumDelay_;
    Triple omega_, fixedLag_;
    SecondOrderAllpassBasis basis_[3];
};

} // namespace protocodus::dsp::filters
