#pragma once

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"

namespace protocodus::dsp::physics {

// -----------------------------------------------------------------------------
// 1. MalletContact
// -----------------------------------------------------------------------------
// A mallet head (lumped mass) meeting a vibrating surface through a nonlinear
// two-layer Hertz + Hunt-Crossley contact law:
//
//     F(d, d') = [K d^p + Kc max(0, d - dc)^pc] * max(0, 1 + lambda * d'),  F >= 0
//
// where d is compression (head position minus surface position) and the second
// term represents a harder inner core reached on firm strokes (yarn/cord/wrapped
// mallets). The struck body enters through its instantaneous driving-point
// compliance (metres per newton within one step). Integrating with the
// trapezoidal rule conserves energy for a lossless collision (lambda = 0) and
// yields a rate-invariant impulse across host sample rates.
//
// Ported from Maremba's MalletContact.h.
class MalletContact
{
public:
    struct Setup
    {
        double mass = 0.028;             // [estimate] kg, typical marimba mallet head (Maremba)
        double stiffness = 2.0e10;       // [estimate] N / m^p outer-layer stiffness (Maremba)
        double exponent = 2.5;           // [estimate] outer-layer Hertz exponent p >= 1 (Maremba)
        double coreDepth = 0.0;          // [estimate] m, compression depth where core engages
        double coreStiffness = 0.0;      // [estimate] N / m^pc inner-core stiffness (0 = single layer)
        double coreExponent = 1.5;       // [estimate] inner-core Hertz exponent pc >= 1
        double hysteresis = 0.4;         // [estimate] s/m Hunt-Crossley damping coefficient lambda
        double velocity = 1.0;           // approach speed (m/s)
        double compliance = 0.0;         // struck body displacement per newton within one step (m/N)
        double dt = 1.0 / 88200.0;       // step size (s)
    };

    // O(1) audio-thread-safe reset.
    void Reset() noexcept
    {
        active_ = false;
        inContact_ = false;
        force_ = 0.0;
        previous_ = 0.0;
        position_ = 0.0;
        velocity_ = 0.0;
        samples_ = 0;
        separated_ = false;
        hold_ = 0.0;
        grip_ = 0.0;
        liftPole_ = 1.0;
        lifting_ = false;
    }

    // Start a stroke: the mallet head arrives at barDisplacement with setup.velocity.
    void Start(const Setup& setup, double barDisplacement) noexcept
    {
        setup_.mass = (math::IsFinite(setup.mass) && setup.mass > 1.0e-4) ? setup.mass : 1.0e-4;
        setup_.stiffness = (math::IsFinite(setup.stiffness) && setup.stiffness > 0.0) ? setup.stiffness : 0.0;
        setup_.exponent = (math::IsFinite(setup.exponent) && setup.exponent >= 1.0) ? setup.exponent : 1.0;
        setup_.coreDepth = (math::IsFinite(setup.coreDepth) && setup.coreDepth > 0.0) ? setup.coreDepth : 0.0;
        setup_.coreStiffness = (math::IsFinite(setup.coreStiffness) && setup.coreStiffness > 0.0) ? setup.coreStiffness : 0.0;
        setup_.coreExponent = (math::IsFinite(setup.coreExponent) && setup.coreExponent >= 1.0) ? setup.coreExponent : 1.0;
        setup_.hysteresis = (math::IsFinite(setup.hysteresis) && setup.hysteresis > 0.0) ? setup.hysteresis : 0.0;
        setup_.velocity = (math::IsFinite(setup.velocity) && setup.velocity > 0.0) ? setup.velocity : 0.0;
        setup_.dt = (math::IsFinite(setup.dt) && setup.dt > 1.0e-7) ? setup.dt : 1.0e-7;

        SetCompliance(setup.compliance);

        const double safeDisp = math::IsFinite(barDisplacement) ? barDisplacement : 0.0;
        position_ = safeDisp;
        velocity_ = setup_.velocity;
        previous_ = 0.0;
        force_ = 0.0;
        samples_ = 0;
        separated_ = false;
        // Not touching until the head meets the surface: a ringing bar may be
        // swinging away when the stroke arrives and meet the head later.
        inContact_ = false;
        active_ = velocity_ > 0.0;
        const double rawLimit = kTrackingSeconds / setup_.dt;
        limit_ = static_cast<int>(math::Clamp(rawLimit, 1.0, 10000000.0));
        hold_ = 0.0;
        grip_ = 0.0;
        liftPole_ = 1.0;
        lifting_ = false;
    }

    // Update the struck body's instantaneous driving-point compliance (m/N)
    // without restarting an active contact or held dead stroke.
    void SetCompliance(double compliance) noexcept
    {
        setup_.compliance = (math::IsFinite(compliance) && compliance > 0.0) ? compliance : 0.0;
        // Trapezoidal rule: over each step the head and surface both feel
        // 0.5 * (F_prev + F_new), giving effective step compliance
        // dt^2 / (4 m) + 0.5 * compliance.
        stepCompliance_ = 0.25 * setup_.dt * setup_.dt / setup_.mass + 0.5 * setup_.compliance;
    }

    // Dead stroke: press the head into the bar with `force` (N) and stick damper
    // `grip` (N*s/m) until Lift().
    void Hold(double force, double grip) noexcept
    {
        hold_ = (math::IsFinite(force) && force > 0.0) ? force : 0.0;
        grip_ = (math::IsFinite(grip) && grip > 0.0) ? grip : 0.0;
        lifting_ = false;
    }

    // Ease off a dead stroke smoothly over kLiftSeconds and let the wrist lift.
    void Lift() noexcept
    {
        if (hold_ <= 0.0 || lifting_)
            return;
        lifting_ = true;
        liftPole_ = math::Exp(-setup_.dt / kLiftSeconds);
    }

    bool Holding() const noexcept { return active_ && hold_ > 0.0; }
    double HoldForce() const noexcept { return active_ ? hold_ : 0.0; }
    bool Active() const noexcept { return active_; }
    bool InContact() const noexcept { return inContact_; }
    double Force() const noexcept { return force_; }
    double Velocity() const noexcept { return velocity_; }
    double Position() const noexcept { return position_; }
    double Compression() const noexcept { return previous_; }
    bool IsFinite() const noexcept
    {
        return math::IsFinite(position_) && math::IsFinite(velocity_) && math::IsFinite(force_);
    }
    void Stop() noexcept
    {
        active_ = false;
        inContact_ = false;
        force_ = 0.0;
    }

    // Advance one sample.
    // freeDisplacement: surface position at the contact point this sample
    // without this step's force.
    // texture: small relative contact-law modulation (e.g. yarn fibre slip).
    // Returns the trapezoidal mean force applied to the surface over the step.
    double Step(double freeDisplacement, double texture = 0.0) noexcept
    {
        if (!active_)
            return 0.0;
        const double safeFreeDisp = math::IsFinite(freeDisplacement) ? freeDisplacement : 0.0;
        const double safeTexture = math::IsFinite(texture) ? texture : 0.0;

        const double dt = setup_.dt;
        const double push = 0.5 * hold_ / setup_.mass * dt * dt;
        const double free = position_ + velocity_ * dt + push - safeFreeDisp - stepCompliance_ * force_;
        double force = 0.0;

        if (free > 0.0 && (setup_.stiffness > 0.0 || setup_.coreStiffness > 0.0))
        {
            const double textureScale = math::Max(0.0, 1.0 + safeTexture);
            if (textureScale > 0.0)
            {
                // h(d) = d + A * Phi(d) - free is monotone increasing in d on [0, free].
                double lo = 0.0;
                double hi = free;
                double hLo = -free;
                double hHi = 0.0;
                bool hiKnown = false;
                double d = math::Clamp(free - stepCompliance_ * force_, lo, hi);

                for (int iteration = 0; iteration < 60; ++iteration)
                {
                    double slope = 0.0;
                    const double h = d + stepCompliance_ * (textureScale * Law(d, slope)) - free;
                    if (h == 0.0)
                        break;
                    if (h > 0.0)
                    {
                        hi = d;
                        hHi = h;
                        hiKnown = true;
                    }
                    else
                    {
                        lo = d;
                        hLo = h;
                    }
                    const double denom = 1.0 + stepCompliance_ * (textureScale * slope);
                    double next = (denom > 0.0) ? (d - h / denom) : 0.5 * (lo + hi);
                    // Safeguard: fall back to upper bracket endpoint (for damping-cancelled
                    // rebound root) or secant / bisection if Newton steps outside (lo, hi).
                    if (!(next > lo && next < hi))
                    {
                        if (!hiKnown && next >= hi)
                        {
                            next = hi;
                        }
                        else
                        {
                            next = (hiKnown && hHi != hLo)
                                ? (lo - hLo * (hi - lo) / (hHi - hLo))
                                : (0.5 * (lo + hi));
                            if (!(next > lo && next < hi))
                                next = 0.5 * (lo + hi);
                        }
                    }
                    const bool done = math::Abs(next - d) <= 1.0e-12 * free;
                    d = next;
                    if (done || (hi - lo) <= 1.0e-14 * free)
                        break;
                }
                double slope = 0.0;
                force = Law(d, slope) * textureScale;
            }
        }

        const double compression = free - stepCompliance_ * force;
        const double applied = 0.5 * (force_ + force);
        const double oldVelocity = velocity_;
        velocity_ -= (applied - hold_) / setup_.mass * dt;
        // Implicit grip damper: stable at any step size.
        if (grip_ > 0.0)
            velocity_ /= (1.0 + grip_ * dt / setup_.mass);
        if (separated_ && hold_ <= 0.0)
            velocity_ -= kRetraction * dt;
        position_ += 0.5 * (oldVelocity + velocity_) * dt;

        if (lifting_)
        {
            hold_ *= liftPole_;
            if (hold_ < kLiftDone)
            {
                hold_ = 0.0;
                grip_ = 0.0;
                lifting_ = false;
                separated_ = true;
                samples_ = 0;
            }
        }

        previous_ = compression;
        force_ = force;
        const bool touching = force > 0.0;
        if (!touching && inContact_)
            separated_ = true;
        inContact_ = touching;

        if (hold_ <= 0.0 && (++samples_ > limit_ || (separated_ && compression < -kClearance)))
        {
            active_ = false;
            inContact_ = false;
            force_ = 0.0;
        }
        return applied;
    }

private:
    static constexpr double kTrackingSeconds = 0.030; // [estimate] post-strike tracking window (Maremba)
    static constexpr double kRetraction = 60.0;       // [estimate] m/s^2 wrist lift after separation (Maremba)
    static constexpr double kClearance = 2.5e-3;      // [estimate] m clearance above bar to end stroke (Maremba)
    static constexpr double kLiftSeconds = 0.015;     // [estimate] s dead-stroke hold ease-off tau (Maremba)
    static constexpr double kLiftDone = 1.0e-3;       // [estimate] N dead-stroke lift release floor (Maremba)

    static double Power(double d, double p) noexcept
    {
        if (p == 1.0)
            return d;
        if (p == 1.5)
            return d * math::Sqrt(d);
        if (p == 2.0)
            return d * d;
        if (p == 2.5)
            return d * d * math::Sqrt(d);
        return math::Pow(d, p);
    }

    double Law(double d, double& slope) const noexcept
    {
        slope = 0.0;
        if (d <= 0.0)
            return 0.0;
        const double rate = (d - previous_) / setup_.dt;
        const double damping = math::Max(0.0, 1.0 + setup_.hysteresis * rate);
        const double dampDeriv = (damping > 0.0) ? (setup_.hysteresis / setup_.dt) : 0.0;

        double force = 0.0;
        if (setup_.stiffness > 0.0)
        {
            const double base = setup_.stiffness * Power(d, setup_.exponent);
            force += base * damping;
            slope += setup_.exponent * base / d * damping + base * dampDeriv;
        }
        if (setup_.coreStiffness > 0.0 && d > setup_.coreDepth)
        {
            const double e = d - setup_.coreDepth;
            const double core = setup_.coreStiffness * Power(e, setup_.coreExponent);
            force += core * damping;
            slope += setup_.coreExponent * core / math::Max(e, 1.0e-12) * damping + core * dampDeriv;
        }
        return math::Max(force, 0.0);
    }

    Setup setup_ {};
    double hold_ = 0.0;
    double grip_ = 0.0;
    double liftPole_ = 1.0;
    double stepCompliance_ = 1.0;
    double position_ = 0.0;
    double velocity_ = 0.0;
    double force_ = 0.0;
    double previous_ = 0.0;
    int samples_ = 0;
    int limit_ = 0;
    bool lifting_ = false;
    bool active_ = false;
    bool inContact_ = false;
    bool separated_ = false;
};

// -----------------------------------------------------------------------------
// 2. StulovUnisonContact
// -----------------------------------------------------------------------------
// Piecewise-smooth two-layer Stulov viscoelastic piano-hammer felt coupled
// simultaneously to 1..3 unison strings via exact rank-1 Sherman-Morrison
// inversion of the Newton Jacobian (D + a * 1 * dF^T) dx = r, using Double2
// vectorised powers and reciprocals for the first two unison strings.
//
// Felt force law (Stulov, JASA 97(4), 1995, extended with compliant outer wool
// nap + cubic inner core stiffening from Keyra's PianoModel.cpp):
//   felt(x)  = x^p * (layer(x / coreDepth) + coreCoeff * (x / coreDepth)^3)
//   F_j(x_j) = max(0, instant_j * felt(x_j) - memory_j * hist_j)
//   hist_j'  = alpha * hist_j + (1 - alpha) * felt(x_j)
//
// Hammer integration uses Keyra's passive implicit-position / trapezoidal-velocity
// update:
//   v_{n+1} = v_n + 0.5 * dt * (a_n + a_{n+1})
//   x_{n+1} = x_n + dt * v_{n+1}
// which is unconditionally passive and converges at O(dt) as dt -> 0.
//
// Ported from Keyra's PianoModel.cpp (L1895-1917, L3486-3781).

struct StulovFeltShape
{
    double napSoft = 0.68;   // [estimate] compliant outer wool nap relative stiffness (Keyra)
    double napKnee = 0.45;   // [estimate] outer nap knee as share of core depth (Keyra)
    double coreCoeff = 1.24; // [estimate] cubic inner-core stiffening weight (Keyra)
};

// Evaluate the two-layer Stulov felt basis `felt(x)` and exact analytical
// derivative `dFelt/dx` given precomputed `powerPm1 = x^(p - 1)`.
inline void EvaluateTwoLayerStulovFelt(double x,
                                       double powerPm1,
                                       double exponent,
                                       double invCore,
                                       double& felt,
                                       double& dFelt,
                                       const StulovFeltShape& shape = {}) noexcept
{
    if (!(x > 0.0) || !math::IsFinite(x) || !math::IsFinite(powerPm1))
    {
        felt = 0.0;
        dFelt = 0.0;
        return;
    }
    const double uC = x * invCore;
    double layer = 1.0;
    double xLayerPrime = 0.0;
    if (shape.napKnee > 0.0 && uC < shape.napKnee)
    {
        const double u = uC / shape.napKnee;
        const double u2 = u * u;
        const double span = 1.0 - shape.napSoft;
        layer = shape.napSoft + span * u2 * (3.0 - 2.0 * u);
        // x * d(layer)/dx = u * d(layer)/du = span * 6 * u^2 * (1 - u).
        xLayerPrime = span * 6.0 * u2 * (1.0 - u);
    }
    const double u3 = shape.coreCoeff * uC * uC * uC;
    felt = powerPm1 * x * (layer + u3);
    dFelt = powerPm1 * (exponent * layer + xLayerPrime + (exponent + 3.0) * u3);
}

inline double EvaluateTwoLayerStulovFeltValue(double x,
                                              double exponent,
                                              double invCore,
                                              const StulovFeltShape& shape = {}) noexcept
{
    if (!(x > 0.0) || !math::IsFinite(x))
        return 0.0;
    const double uC = x * invCore;
    double layer = 1.0;
    if (shape.napKnee > 0.0 && uC < shape.napKnee)
    {
        const double u = uC / shape.napKnee;
        layer = shape.napSoft + (1.0 - shape.napSoft) * u * u * (3.0 - 2.0 * u);
    }
    return math::Pow(x, exponent) * (layer + shape.coreCoeff * uC * uC * uC);
}

class StulovUnisonContact
{
public:
    static constexpr int kMaxStrings = 3;

    struct Setup
    {
        int stringCount = 1;                             // 1..3 unison strings
        double mass = 0.008;                             // [estimate] kg hammer head mass
        double exponent = 2.5;                           // [estimate] Stulov felt exponent p >= 1
        double invCore = 500.0;                          // [estimate] 1 / coreDepth (m^-1)
        double alpha = 0.85;                             // viscoelastic memory decay exp(-dt / tau) in [0, 1)
        double instant[kMaxStrings] = { 1.0e9, 1.0e9, 1.0e9 }; // per-string instantaneous stiffness K_j
        double memory[kMaxStrings] = { 0.3e9, 0.3e9, 0.3e9 };  // per-string relaxation memory eps_j * K_j
        double givePerString = 0.0;                      // per-string driving-point compliance within step (m/N)
        double giveCommon = 0.0;                         // common unison driving-point compliance within step (m/N)
        double dt = 1.0 / 96000.0;                       // substep period (s)
        StulovFeltShape feltShape {};
    };

    struct StepResult
    {
        double force[kMaxStrings] = { 0.0, 0.0, 0.0 };
        double totalForce = 0.0;
        double compression[kMaxStrings] = { 0.0, 0.0, 0.0 };
        int iterations = 0;
        bool converged = true;
    };

    // O(1) audio-thread-safe reset.
    void Reset() noexcept
    {
        position_ = 0.0;
        velocity_ = 0.0;
        lastAccel_ = 0.0;
        deepest_ = 0.0;
        for (int j = 0; j < kMaxStrings; ++j)
        {
            hist_[j] = 0.0;
            prevX_[j] = 0.0;
        }
    }

    // Configure hammer and unison parameters, and place the hammer at initial
    // position/velocity.
    void Start(const Setup& setup, double initialPosition, double initialVelocity) noexcept
    {
        Reset();
        setup_.stringCount = math::Clamp(setup.stringCount, 1, kMaxStrings);
        setup_.mass = (math::IsFinite(setup.mass) && setup.mass > 1.0e-5) ? setup.mass : 1.0e-5;
        setup_.exponent = (math::IsFinite(setup.exponent) && setup.exponent >= 1.0) ? setup.exponent : 1.0;
        setup_.invCore = (math::IsFinite(setup.invCore) && setup.invCore >= 0.0) ? setup.invCore : 0.0;
        setup_.alpha = math::IsFinite(setup.alpha) ? math::Clamp(setup.alpha, 0.0, 1.0) : 0.0;
        for (int j = 0; j < kMaxStrings; ++j)
        {
            setup_.instant[j] = (math::IsFinite(setup.instant[j]) && setup.instant[j] >= 0.0)
                ? setup.instant[j]
                : 0.0;
            setup_.memory[j] = (math::IsFinite(setup.memory[j]) && setup.memory[j] >= 0.0)
                ? setup.memory[j]
                : 0.0;
        }
        setup_.givePerString = (math::IsFinite(setup.givePerString) && setup.givePerString >= 0.0)
            ? setup.givePerString
            : 0.0;
        setup_.giveCommon = (math::IsFinite(setup.giveCommon) && setup.giveCommon >= 0.0)
            ? setup.giveCommon
            : 0.0;
        setup_.dt = (math::IsFinite(setup.dt) && setup.dt > 1.0e-7) ? setup.dt : 1.0e-7;
        setup_.feltShape.napSoft = math::IsFinite(setup.feltShape.napSoft)
            ? math::Clamp(setup.feltShape.napSoft, 0.0, 1.0)
            : 0.68;
        setup_.feltShape.napKnee = (math::IsFinite(setup.feltShape.napKnee) && setup.feltShape.napKnee >= 0.0)
            ? setup.feltShape.napKnee
            : 0.45;
        setup_.feltShape.coreCoeff = (math::IsFinite(setup.feltShape.coreCoeff) && setup.feltShape.coreCoeff >= 0.0)
            ? setup.feltShape.coreCoeff
            : 1.24;

        position_ = math::IsFinite(initialPosition) ? initialPosition : 0.0;
        velocity_ = math::IsFinite(initialVelocity) ? initialVelocity : 0.0;
        lastAccel_ = 0.0;
    }

    // Advance one substep given each unison string's free (unforced) predicted
    // displacement at the hammer strike point.
    StepResult Step(const double freeStringDisp[kMaxStrings]) noexcept
    {
        StepResult out {};
        const int sCount = setup_.stringCount;
        const double dt = setup_.dt;
        const double halfDt = 0.5 * dt;
        const double halfDt2 = 0.5 * dt * dt;
        const double invMass = 1.0 / setup_.mass;
        const double g = setup_.givePerString;
        const double a = halfDt2 * invMass + setup_.giveCommon / static_cast<double>(sCount);
        const double p = setup_.exponent;
        const double pMinus1 = p - 1.0;
        const double oneMinusAlpha = 1.0 - setup_.alpha;

        const double vHalf = velocity_ + halfDt * lastAccel_;
        const double posPred = position_ + dt * vHalf;

        double u[kMaxStrings] = { 0.0, 0.0, 0.0 };
        double x[kMaxStrings] = { 0.0, 0.0, 0.0 };
        bool any = false;
        for (int j = 0; j < sCount; ++j)
        {
            const double yFree = (freeStringDisp != nullptr && math::IsFinite(freeStringDisp[j]))
                ? freeStringDisp[j]
                : 0.0;
            u[j] = posPred - yFree;
            if (u[j] > 0.0)
            {
                x[j] = (prevX_[j] > 0.0 && prevX_[j] <= u[j]) ? prevX_[j] : u[j];
                any = true;
            }
        }

        double lastFelt[kMaxStrings] = { 0.0, 0.0, 0.0 };
        double lastDFelt[kMaxStrings] = { 0.0, 0.0, 0.0 };
        double lastDx[kMaxStrings] = { 0.0, 0.0, 0.0 };
        bool hasLast[kMaxStrings] = { false, false, false };
        bool converged = !any;

        if (any)
        {
            for (int iter = 0; iter < kMaxNewtonIterations; ++iter)
            {
                out.iterations = iter + 1;
                double sumF = 0.0;
                double F[kMaxStrings] = { 0.0, 0.0, 0.0 };
                double dF[kMaxStrings] = { 0.0, 0.0, 0.0 };

                if (sCount >= 2 && u[0] > 0.0 && u[1] > 0.0 && x[0] > 0.0 && x[1] > 0.0)
                {
                    const math::Double2 pw01 = math::Pow(math::Double2::Of(x[0], x[1]), pMinus1);
                    for (int j = 0; j < 2; ++j)
                    {
                        double felt = 0.0;
                        double dFelt = 0.0;
                        EvaluateTwoLayerStulovFelt(x[j], pw01[j], p, setup_.invCore, felt, dFelt, setup_.feltShape);
                        lastFelt[j] = felt;
                        lastDFelt[j] = dFelt;
                        hasLast[j] = true;
                        const double fj = setup_.instant[j] * felt - setup_.memory[j] * hist_[j];
                        if (fj > 0.0)
                        {
                            F[j] = fj;
                            dF[j] = setup_.instant[j] * dFelt;
                            sumF += fj;
                        }
                    }
                    if (sCount == 3 && u[2] > 0.0 && x[2] > 0.0)
                    {
                        double felt = 0.0;
                        double dFelt = 0.0;
                        EvaluateTwoLayerStulovFelt(
                            x[2], math::Pow(x[2], pMinus1), p, setup_.invCore, felt, dFelt, setup_.feltShape);
                        lastFelt[2] = felt;
                        lastDFelt[2] = dFelt;
                        hasLast[2] = true;
                        const double fj = setup_.instant[2] * felt - setup_.memory[2] * hist_[2];
                        if (fj > 0.0)
                        {
                            F[2] = fj;
                            dF[2] = setup_.instant[2] * dFelt;
                            sumF += fj;
                        }
                    }
                    else
                    {
                        hasLast[2] = false;
                    }
                }
                else
                {
                    for (int j = 0; j < sCount; ++j)
                    {
                        if (u[j] <= 0.0 || x[j] <= 0.0)
                        {
                            hasLast[j] = false;
                            continue;
                        }
                        double felt = 0.0;
                        double dFelt = 0.0;
                        EvaluateTwoLayerStulovFelt(
                            x[j], math::Pow(x[j], pMinus1), p, setup_.invCore, felt, dFelt, setup_.feltShape);
                        lastFelt[j] = felt;
                        lastDFelt[j] = dFelt;
                        hasLast[j] = true;
                        const double fj = setup_.instant[j] * felt - setup_.memory[j] * hist_[j];
                        if (fj > 0.0)
                        {
                            F[j] = fj;
                            dF[j] = setup_.instant[j] * dFelt;
                            sumF += fj;
                        }
                    }
                }

                // Rank-1 Sherman-Morrison solve of (D + a * 1 * dF^T) dx = r,
                // where D = diag(1 + g * dF_j).
                double sumW = 0.0;
                double sumWV = 0.0;
                double invD[kMaxStrings] = { 0.0, 0.0, 0.0 };
                double V[kMaxStrings] = { 0.0, 0.0, 0.0 };

                if (sCount >= 2 && u[0] > 0.0 && u[1] > 0.0)
                {
                    const math::Double2 invD01 = math::Double2::Splat(1.0)
                        / math::Double2::Of(1.0 + g * dF[0], 1.0 + g * dF[1]);
                    invD[0] = invD01[0];
                    invD[1] = invD01[1];
                    for (int j = 0; j < 2; ++j)
                    {
                        const double rj = x[j] + g * F[j] + a * sumF - u[j];
                        V[j] = rj * invD[j];
                        sumW += dF[j] * invD[j];
                        sumWV += dF[j] * V[j];
                    }
                    if (sCount == 3 && u[2] > 0.0)
                    {
                        const double rj = x[2] + g * F[2] + a * sumF - u[2];
                        invD[2] = 1.0 / (1.0 + g * dF[2]);
                        V[2] = rj * invD[2];
                        sumW += dF[2] * invD[2];
                        sumWV += dF[2] * V[2];
                    }
                }
                else
                {
                    for (int j = 0; j < sCount; ++j)
                    {
                        if (u[j] <= 0.0)
                            continue;
                        const double rj = x[j] + g * F[j] + a * sumF - u[j];
                        invD[j] = 1.0 / (1.0 + g * dF[j]);
                        V[j] = rj * invD[j];
                        sumW += dF[j] * invD[j];
                        sumWV += dF[j] * V[j];
                    }
                }

                const double coeff = a * sumWV / (1.0 + a * sumW);
                double maxStep = 0.0;
                bool changed = false;
                for (int j = 0; j < sCount; ++j)
                {
                    if (u[j] <= 0.0)
                        continue;
                    const double dx = V[j] - coeff * invD[j];
                    lastDx[j] = dx;
                    // Any root satisfies 0 <= x_j <= u_j because g, a, F >= 0.
                    const double nextX = math::Clamp(x[j] - dx, 0.0, u[j]);
                    if (nextX <= 0.0)
                        hasLast[j] = false;
                    if (nextX != x[j])
                        changed = true;
                    x[j] = nextX;
                    maxStep = math::Max(maxStep, math::Abs(dx));
                }
                if (maxStep < 1.0e-12 || !changed)
                {
                    converged = true;
                    break;
                }
            }
        }

        double totalForce = 0.0;
        for (int j = 0; j < sCount; ++j)
        {
            double felt = 0.0;
            double fj = 0.0;
            if (u[j] > 0.0)
            {
                if (x[j] <= 0.0)
                {
                    felt = 0.0;
                }
                else if (converged && hasLast[j] && math::Abs(lastDx[j]) <= 1.0e-10 * x[j])
                {
                    felt = math::Max(0.0, lastFelt[j] - lastDFelt[j] * lastDx[j]);
                }
                else
                {
                    felt = EvaluateTwoLayerStulovFeltValue(x[j], p, setup_.invCore, setup_.feltShape);
                }
                fj = setup_.instant[j] * felt - setup_.memory[j] * hist_[j];
                if (fj < 0.0)
                    fj = 0.0;
                deepest_ = math::Max(deepest_, x[j]);
                prevX_[j] = x[j];
                out.compression[j] = x[j];
            }
            else
            {
                prevX_[j] = 0.0;
            }
            hist_[j] = setup_.alpha * hist_[j] + oneMinusAlpha * felt;
            out.force[j] = fj;
            totalForce += fj;
        }

        const double accel = -totalForce * invMass;
        position_ = posPred + halfDt2 * accel;
        velocity_ = vHalf + halfDt * accel;
        lastAccel_ = accel;
        out.totalForce = totalForce;
        out.converged = converged;
        return out;
    }

    StepResult Step(double y0, double y1 = 0.0, double y2 = 0.0) noexcept
    {
        const double freeDisp[kMaxStrings] = { y0, y1, y2 };
        return Step(freeDisp);
    }

    double Position() const noexcept { return position_; }
    double Velocity() const noexcept { return velocity_; }
    double LastAcceleration() const noexcept { return lastAccel_; }
    double DeepestCompression() const noexcept { return deepest_; }
    double MemoryHistory(int stringIndex) const noexcept
    {
        return (stringIndex >= 0 && stringIndex < kMaxStrings) ? hist_[stringIndex] : 0.0;
    }
    int StringCount() const noexcept { return setup_.stringCount; }
    bool IsFinite() const noexcept
    {
        return math::IsFinite(position_) && math::IsFinite(velocity_) && math::IsFinite(lastAccel_);
    }

private:
    static constexpr int kMaxNewtonIterations = 16;

    Setup setup_ {};
    double position_ = 0.0;
    double velocity_ = 0.0;
    double lastAccel_ = 0.0;
    double deepest_ = 0.0;
    double hist_[kMaxStrings] = { 0.0, 0.0, 0.0 };
    double prevX_[kMaxStrings] = { 0.0, 0.0, 0.0 };
};

// -----------------------------------------------------------------------------
// 3. UnilateralFretObstacle
// -----------------------------------------------------------------------------
// Rate-invariant unilateral passive fret-crown collision for a travelling-wave
// string of characteristic wave impedance Z:
//
//     F(p, v) = K * p^2 * (1 + lambda * v),   F >= 0   (unilateral, never pulls)
//
// where p = max(0, y - clearance) is penetration past the fret crown row and
// lambda is Hunt & Crossley's (1975) hysteresis damping coefficient
// (J. Appl. Mech. 42(2): lambda = 3 (1 - e) / (2 v)).
//
// Within each sample of duration dt, the obstacle solves the analytical
// exponential relaxation of the string against the crown's effective stiffness
// k(p) = K * max(p, grazeMeters) and damping c(p) = lambda * k(p) * p using a
// two-pass midpoint refinement, including exact within-sample touch and
// departure times, and maintains double-precision displacement integration with
// a gentle DC leak.
//
// Ported from Basstra's BassString.h (L242-286) & BassString.cpp (L3201-3273).
class UnilateralFretObstacle
{
public:
    // [estimate] Basstra crownRowStiffness (N/m^2, low-E reference): voiced to
    // P-bass fret-buzz benchmark so 8-velocity steps grow <= 5.7 dB across
    // 44.1/48/96/192 kHz within 0.3 dB.
    static constexpr double kDefaultCrownRowStiffness = 1.6e6;
    // [estimate] Basstra crownGrazeMetres (m): minimum stiffness read depth so
    // an initial graze still relaxes (K * 9 um = 14.4 N/m on low E).
    static constexpr double kDefaultCrownGrazeMeters = 9.0e-6;
    // [estimate] Basstra crownHuntCrossley (s/m): Hunt & Crossley (1975)
    // lambda = 3 (1 - e) / (2 v) for steel on nickel-silver (e ~ 0.8 at 0.3 m/s).
    static constexpr double kDefaultHuntCrossley = 1.0;
    // [estimate] Basstra 5 Hz DC displacement leak corner.
    static constexpr double kDefaultLeakHz = 5.0;

    struct Setup
    {
        double sampleRate = 48000.0;
        double characteristicImpedance = 1.0; // string wave impedance Z (kg/s)
        double clearanceMeters = 0.0;         // > 0 enables collision; 0 disables
        double stiffness = kDefaultCrownRowStiffness;
        double huntCrossley = kDefaultHuntCrossley;
        double grazeMeters = kDefaultCrownGrazeMeters;
        double leakHz = kDefaultLeakHz;
    };

    void Prepare(const Setup& setup) noexcept
    {
        UpdateParameters(setup);
        Reset();
    }

    // Non-resetting parameter update: updates sample-rate/leak, impedance (2Z),
    // clearance, stiffness, Hunt-Crossley damping, and graze depth without
    // clearing live contact/displacement state (inContact_, displacement_,
    // echo_, lastTouchSeconds_). Safe to call before Prepare().
    void UpdateParameters(const Setup& setup) noexcept
    {
        const double fs = (math::IsFinite(setup.sampleRate) && setup.sampleRate > 1.0)
            ? setup.sampleRate
            : 48000.0;
        dt_ = 1.0 / fs;
        twoZ_ = 2.0 * ((math::IsFinite(setup.characteristicImpedance) && setup.characteristicImpedance > 1.0e-9)
            ? setup.characteristicImpedance
            : 1.0);
        clearance_ = (math::IsFinite(setup.clearanceMeters) && setup.clearanceMeters > 0.0)
            ? setup.clearanceMeters
            : 0.0;
        stiffness_ = (math::IsFinite(setup.stiffness) && setup.stiffness > 0.0)
            ? setup.stiffness
            : kDefaultCrownRowStiffness;
        huntCrossley_ = (math::IsFinite(setup.huntCrossley) && setup.huntCrossley >= 0.0)
            ? setup.huntCrossley
            : kDefaultHuntCrossley;
        grazeMeters_ = (math::IsFinite(setup.grazeMeters) && setup.grazeMeters > 1.0e-12)
            ? setup.grazeMeters
            : kDefaultCrownGrazeMeters;
        const double leakHz = (math::IsFinite(setup.leakHz) && setup.leakHz >= 0.0)
            ? setup.leakHz
            : kDefaultLeakHz;
        leak_ = (leakHz > 0.0) ? math::Exp(-math::kTwoPi * leakHz * dt_) : 1.0;
    }

    // O(1) audio-thread-safe reset.
    void Reset() noexcept
    {
        displacement_ = 0.0;
        echo_ = 0.0;
        lastTouchSeconds_ = 0.0;
        inContact_ = false;
    }

    bool Enabled() const noexcept { return clearance_ > 0.0; }
    bool InContact() const noexcept { return inContact_; }
    double Displacement() const noexcept { return displacement_; }
    double Echo() const noexcept { return echo_; }
    double LastTouchSeconds() const noexcept { return lastTouchSeconds_; }
    double SamplePeriod() const noexcept { return dt_; }
    double LeakCoefficient() const noexcept { return leak_; }

    // Advance one sample given the arriving free string velocity `v` (m/s)
    // toward the fingerboard (positive = toward the frets).
    // Optional dynamic modulation:
    //   clearanceScale: multiplier on clearance (>= 0.05; 1.0 = nominal)
    //   stiffnessBoost: additive N/m^2 boost (e.g. slap transient; >= 0.0)
    //   pressLineOffset: displacement offset from fretting finger line (m)
    // Returns velocity correction `dv <= 0` (m/s) to inject equally into both
    // travelling-wave rails. Never pulls (strictly unilateral).
    double Step(double stringVelocity,
                double clearanceScale = 1.0,
                double stiffnessBoost = 0.0,
                double pressLineOffset = 0.0) noexcept
    {
        if (clearance_ <= 0.0)
        {
            echo_ = 0.0;
            inContact_ = false;
            return 0.0;
        }
        const double v = math::IsFinite(stringVelocity) ? stringVelocity : 0.0;
        const double safeScale = math::IsFinite(clearanceScale) ? math::Max(0.05, clearanceScale) : 1.0;
        const double safeBoost = (math::IsFinite(stiffnessBoost) && stiffnessBoost > 0.0) ? stiffnessBoost : 0.0;
        const double safePress = math::IsFinite(pressLineOffset) ? pressLineOffset : 0.0;

        const double effClearance = clearance_ * safeScale;
        const double effStiffness = stiffness_ + safeBoost;
        const double start = displacement_ * leak_ - effClearance - safePress;
        const double free = start + v * dt_;
        double dv = 0.0;
        double end = free;
        double touch = 0.0;

        if (free > 0.0)
        {
            touch = (start >= 0.0) ? 0.0 : math::Clamp(-start / v, 0.0, dt_);
            const double from = (start > 0.0) ? start : 0.0;
            const double span = math::Max(0.0, dt_ - touch);

            auto stiff = [&](double p) noexcept {
                return effStiffness * math::Max(p, grazeMeters_);
            };
            auto relax = [&](double k, double c) noexcept {
                const double rest = twoZ_ * v / k;
                return rest + (from - rest) * math::Exp(-k * span / (twoZ_ + c));
            };

            // Pass 1: evaluate at entry penetration `from`.
            double k = stiff(from);
            end = relax(k, huntCrossley_ * k * from);
            // Pass 2: refine at midpoint penetration over the in-contact span.
            const double mean = 0.5 * (from + math::Max(end, 0.0));
            k = stiff(mean);
            const double c = huntCrossley_ * k * mean;
            end = relax(k, c);

            if (end < 0.0)
            {
                // Left the crown within the step (v < 0, rest < 0 < from):
                // solve exact departure time along the relaxation curve and
                // resume free motion for the remainder of the sample.
                const double rest = twoZ_ * v / k;
                if (rest < 0.0 && from > 0.0)
                {
                    const double away = (twoZ_ + c) / k * math::Log((from - rest) / (-rest));
                    end = v * math::Max(span - away, 0.0);
                }
                else
                {
                    end = 0.0;
                }
            }

            if (end < free)
                dv = (end - free) / dt_;
            else
                end = free;
        }

        displacement_ = end + effClearance + safePress;
        echo_ = dv;
        const bool wasInContact = inContact_;
        inContact_ = (dv < 0.0);
        if (inContact_ && !wasInContact)
            lastTouchSeconds_ = touch;
        return dv;
    }

private:
    double dt_ = 1.0 / 48000.0;
    double leak_ = 1.0;
    double twoZ_ = 2.0;
    double clearance_ = 0.0;
    double stiffness_ = kDefaultCrownRowStiffness;
    double huntCrossley_ = kDefaultHuntCrossley;
    double grazeMeters_ = kDefaultCrownGrazeMeters;
    double displacement_ = 0.0;
    double echo_ = 0.0;
    double lastTouchSeconds_ = 0.0;
    bool inContact_ = false;
};

} // namespace protocodus::dsp::physics
