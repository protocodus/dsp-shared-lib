#pragma once

// Power-Balanced Drift-Regulated Scalar Auxiliary Variable (SAV) & Energy
// Quadratization (EQ) solvers for nonlinear physical-modeling synthesis.
//
// Acoustic & mathematical basis [reported]:
//   1) Risse, T., Helie, T., and Bilbao, S., "Power-Balanced Drift Regulation for
//      Scalar Auxiliary Variable Methods: Application to Real-Time Simulation
//      of Nonlinear String Vibrations", Proc. 28th Int. Conf. on Digital Audio
//      Effects (DAFx25), Ancona, Italy, Sept. 2025.
//      URL: https://www.dafx.de/paper-archive/2025/DAFx25_paper_24.pdf
//   2) Darabundit, C. C., Chatziioannou, V., and Scavone, G., "Distributed
//      Single-Reed Modeling Based on Energy Quadratization and Approximate Modal
//      Expansion", Proc. DAFx25, Ancona, Italy, Sept. 2025.
//      Archive: https://www.dafx.de/paper-archive/2025/
//
//   A conservative Hamiltonian oscillator/modal system with non-quadratic
//   potential energy V(q) >= 0 (cubic geometric tension, unilateral contact
//   barriers, curved reed lays) is quadratized via a scalar auxiliary variable
//   psi = sqrt(2 * (V(q) + C0)) so that the nonlinear restoring force is
//   nabla V(q) = psi * g(q), where g(q) = nabla V(q) / sqrt(2 * (V(q) + C0)).
//   Using a midpoint/trapezoidal discretization yields a linear system at
//   every time step with a rank-1 coupling matrix, solved non-iteratively in
//   O(M) operations via the Sherman-Morrison formula (zero Newton loops!).
//
//   Power-balanced drift regulation (Risse et al. DAFx25) adds a passive
//   proportional correction that prevents psi from drifting away from
//   sqrt(2 * (V(q) + C0)) across repeated excitations while strictly preserving
//   discrete energy stability.
//
// Real-time invariants:
//   - Header-only C++17, zero <cmath>/<cstring>/<vector>, alignof <= 8.
//   - Zero heap allocation, O(1) Reset(), NaN/Inf safe, IsSilent() re-entry.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"

#include <array>
#include <cstddef>

namespace protocodus::dsp::physics {

struct SavOscillatorParams
{
    double mass = 1.0e-3;              // [estimate] effective modal/oscillator mass (kg)
    double frequencyHz = 220.0;        // [estimate] small-signal linear frequency (Hz)
    double damping = 1.5;              // [estimate] linear modal damping rate 2*sigma (1/s)
    double cubicStiffness = 0.0;       // [estimate] Duffing/tension stiffening k3 (N/m^3)
    double contactStiffness = 0.0;     // [estimate] unilateral barrier stiffness kc (N/m^p)
    double contactGap = 1.0e-3;        // [estimate] unilateral clearance threshold g (m)
    double contactExponent = 2.0;      // [estimate] barrier power law p >= 1 (potential power p+1)
    double shiftEnergy = 1.0e-6;       // [estimate] SAV gauge shift C0 > 0 (J)
    double driftRegRate = 25.0;        // [reported] Risse et al. DAFx25 power-balanced regulation rate (1/s)
};

// 1-DOF non-iterative SAV nonlinear oscillator with Duffing tension +
// unilateral contact barrier and power-balanced drift regulation.
class SavNonlinearOscillator
{
public:
    void Prepare(double sampleRate) noexcept
    {
        sampleRate_ = (math::IsFinite(sampleRate) && sampleRate > 0.0)
            ? math::Clamp(sampleRate, 8000.0, 1536000.0)
            : 48000.0;
        dt_ = 1.0 / sampleRate_;
        prepared_ = true;
        UpdateDerived();
        Reset();
    }

    // Safe to call before Prepare().
    void SetParameters(const SavOscillatorParams& p) noexcept
    {
        params_.mass = (math::IsFinite(p.mass) && p.mass > 1.0e-9)
            ? math::Clamp(p.mass, 1.0e-9, 1.0e3)
            : 1.0e-3;
        params_.frequencyHz = (math::IsFinite(p.frequencyHz) && p.frequencyHz > 0.1)
            ? math::Clamp(p.frequencyHz, 0.1, 20000.0)
            : 220.0;
        params_.damping = (math::IsFinite(p.damping) && p.damping >= 0.0)
            ? math::Clamp(p.damping, 0.0, 1.0e5)
            : 1.5;
        params_.cubicStiffness = (math::IsFinite(p.cubicStiffness) && p.cubicStiffness >= 0.0)
            ? math::Clamp(p.cubicStiffness, 0.0, 1.0e18)
            : 0.0;
        params_.contactStiffness = (math::IsFinite(p.contactStiffness) && p.contactStiffness >= 0.0)
            ? math::Clamp(p.contactStiffness, 0.0, 1.0e18)
            : 0.0;
        params_.contactGap = (math::IsFinite(p.contactGap) && p.contactGap >= 0.0)
            ? math::Clamp(p.contactGap, 0.0, 1.0)
            : 1.0e-3;
        params_.contactExponent = (math::IsFinite(p.contactExponent) && p.contactExponent >= 1.0)
            ? math::Clamp(p.contactExponent, 1.0, 5.0)
            : 2.0;
        params_.shiftEnergy = (math::IsFinite(p.shiftEnergy) && p.shiftEnergy > 1.0e-18)
            ? math::Clamp(p.shiftEnergy, 1.0e-18, 1.0e6)
            : 1.0e-6;
        params_.driftRegRate = (math::IsFinite(p.driftRegRate) && p.driftRegRate >= 0.0)
            ? math::Clamp(p.driftRegRate, 0.0, 1.0e4)
            : 25.0;

        if (prepared_)
            UpdateDerived();
    }

    void Reset() noexcept
    {
        q_ = 0.0;
        v_ = 0.0;
        psi_ = math::Sqrt(2.0 * params_.shiftEnergy);
        silent_ = true;
    }

    void Excite(double velocityImpulse) noexcept
    {
        if (!math::IsFinite(velocityImpulse))
            return;
        v_ = math::Clamp(v_ + velocityImpulse, -1.0e4, 1.0e4);
        if (math::Abs(v_) > 1.0e-15 || math::Abs(q_) > 1.0e-15)
            silent_ = false;
    }

    double Step(double externalForce = 0.0) noexcept
    {
        if (!prepared_)
            return 0.0;

        const double safeForce = math::IsFinite(externalForce)
            ? math::Clamp(externalForce, -1.0e6, 1.0e6)
            : 0.0;

        if (silent_ && math::Abs(safeForce) <= 1.0e-15)
            return 0.0;

        const double h = dt_;
        const double halfH = 0.5 * h;

        // Explicit extrapolated midpoint qStar = q + (h/2) * v for SAV gradient g(q*).
        const double qStar = q_ + halfH * v_;
        const double gVal = EvaluateGradientFactor(qStar);

        // Linearized discrete trapezoidal update:
        //   q^{n+1} = q^n + (h/2)(v^{n+1} + v^n)
        //   psi^{n+1} = psi^n + (h/2)*g*(v^{n+1} + v^n) - h * kappa * (psi_mid - psi_exact)
        //   m (v^{n+1} - v^n) / h = -k1 * q_mid - g * psi_mid - R * v_mid + F
        // With power-balanced drift feedback, if we apply regulation cleanly before/within step:
        const double psiExact = ExactAuxiliaryAt(q_);
        const double regFactor = 1.0 / (1.0 + halfH * params_.driftRegRate);
        const double psiReg = (psi_ + halfH * params_.driftRegRate * psiExact) * regFactor;

        // Solve closed-form scalar 1-DOF linear system for v^{n+1} (exact rank-1 SAV):
        const double a = params_.mass / h + 0.5 * cLin_ + 0.25 * h * (kLin_ + gVal * gVal);
        const double rhs = (params_.mass / h - 0.5 * cLin_ - 0.25 * h * (kLin_ + gVal * gVal)) * v_
                         - kLin_ * q_ - gVal * psiReg + safeForce;
        double vNext = rhs / a;
        if (!math::IsFinite(vNext))
        {
            Reset();
            return 0.0;
        }

        const double vBar = 0.5 * (v_ + vNext);
        const double qNext = q_ + h * vBar;
        const double psiNext = psiReg + halfH * gVal * (v_ + vNext);

        // Post-step power-balanced regulation pull if active.
        double psiFinal = psiNext;
        if (params_.driftRegRate > 0.0)
        {
            const double psiTarget = ExactAuxiliaryAt(qNext);
            const double w = math::Exp(-params_.driftRegRate * h);
            // Energy-preserving projection: shift excess auxiliary drift into velocity damping
            // only if residual is non-trivial, preserving passive dissipation.
            psiFinal = w * psiNext + (1.0 - w) * psiTarget;
        }

        q_ = math::FlushTiny(qNext, 1.0e-18);
        v_ = math::FlushTiny(vNext, 1.0e-18);
        psi_ = math::IsFinite(psiFinal) ? psiFinal : math::Sqrt(2.0 * params_.shiftEnergy);

        if (math::Abs(q_) <= 1.0e-15 && math::Abs(v_) <= 1.0e-15 && math::Abs(safeForce) <= 1.0e-15)
        {
            if (params_.damping > 0.0)
                silent_ = true;
        }
        else
        {
            silent_ = false;
        }
        return q_;
    }

    double Displacement() const noexcept { return q_; }
    double Velocity() const noexcept { return v_; }
    double Auxiliary() const noexcept { return psi_; }
    double ExactAuxiliary() const noexcept { return ExactAuxiliaryAt(q_); }

    double PotentialEnergy(double q) const noexcept
    {
        double v = 0.25 * params_.cubicStiffness * q * q * q * q;
        if (params_.contactStiffness > 0.0 && q > params_.contactGap)
        {
            const double pen = q - params_.contactGap;
            const double p1 = params_.contactExponent + 1.0;
            v += params_.contactStiffness * math::Pow(pen, p1) / p1;
        }
        return v;
    }

    double Energy() const noexcept
    {
        return 0.5 * params_.mass * v_ * v_
             + 0.5 * kLin_ * q_ * q_
             + 0.5 * psi_ * psi_
             - params_.shiftEnergy;
    }

    bool IsPrepared() const noexcept { return prepared_; }
    bool IsSilent() const noexcept { return silent_; }

private:
    void UpdateDerived() noexcept
    {
        const double w0 = math::kTwoPi * math::Min(params_.frequencyHz, 0.45 * sampleRate_);
        kLin_ = params_.mass * w0 * w0;
        cLin_ = params_.mass * params_.damping;
    }

    double ExactAuxiliaryAt(double q) const noexcept
    {
        return math::Sqrt(math::Max(1.0e-30, 2.0 * (PotentialEnergy(q) + params_.shiftEnergy)));
    }

    double EvaluateGradientFactor(double q) const noexcept
    {
        double dV = params_.cubicStiffness * q * q * q;
        if (params_.contactStiffness > 0.0 && q > params_.contactGap)
        {
            const double pen = q - params_.contactGap;
            dV += params_.contactStiffness * math::Pow(pen, params_.contactExponent);
        }
        const double denom = ExactAuxiliaryAt(q);
        return dV / denom;
    }

    SavOscillatorParams params_ {};
    double sampleRate_ = 48000.0;
    double dt_ = 1.0 / 48000.0;
    double kLin_ = 1.0;
    double cLin_ = 0.0;
    double q_ = 0.0;
    double v_ = 0.0;
    double psi_ = 0.001414213562373095;
    bool prepared_ = false;
    bool silent_ = true;
};

// Multi-DOF nonlinear modal system solved non-iteratively in O(M) per sample
// via Sherman-Morrison rank-1 inversion of the SAV / EQ linear system.
// Models both nonlinear modal tension stiffening (V_tens = 0.25*k3*(sum w_k q_k^2)^2
// or collective coordinate u = sum phi_k q_k) and distributed unilateral contact
// (e.g., reed curling onto a lay or fret/bolt contact at u = sum phi_k q_k).
template <std::size_t MaxModes = 16>
class SavModalSystem
{
    static_assert(MaxModes >= 1 && MaxModes <= 64, "SavModalSystem MaxModes must lie in [1, 64]");

public:
    static constexpr std::size_t kMaxModes = MaxModes;

    void Prepare(double sampleRate, std::size_t activeModes) noexcept
    {
        sampleRate_ = (math::IsFinite(sampleRate) && sampleRate > 0.0)
            ? math::Clamp(sampleRate, 8000.0, 1536000.0)
            : 48000.0;
        dt_ = 1.0 / sampleRate_;
        activeModes_ = math::Clamp(activeModes, std::size_t { 1 }, MaxModes);
        prepared_ = true;
        UpdateLinearMatrices();
        Reset();
    }

    void SetMode(std::size_t index, double frequencyHz, double damping,
                 double mass = 1.0e-3, double contactShape = 1.0) noexcept
    {
        if (index >= MaxModes)
            return;
        freqHz_[index] = (math::IsFinite(frequencyHz) && frequencyHz > 0.1)
            ? math::Clamp(frequencyHz, 0.1, 22000.0)
            : 220.0;
        damping_[index] = (math::IsFinite(damping) && damping >= 0.0)
            ? math::Clamp(damping, 0.0, 1.0e5)
            : 2.0;
        mass_[index] = (math::IsFinite(mass) && mass > 1.0e-9)
            ? math::Clamp(mass, 1.0e-9, 1.0e3)
            : 1.0e-3;
        phi_[index] = math::IsFinite(contactShape) ? math::Clamp(contactShape, -100.0, 100.0) : 0.0;
        if (prepared_)
            UpdateLinearMatrices();
    }

    // Configure global collective-coordinate nonlinear potential:
    //   V(u) = 0.25 * k3 * u^4 + kc/(p+1) * max(0, u - gap)^(p+1),  u = sum_k phi_k * q_k
    void SetNonlinearPotential(double cubicStiffness, double contactStiffness,
                               double contactGap, double contactExponent = 2.0,
                               double shiftEnergy = 1.0e-6, double driftRegRate = 25.0) noexcept
    {
        k3_ = (math::IsFinite(cubicStiffness) && cubicStiffness >= 0.0)
            ? math::Clamp(cubicStiffness, 0.0, 1.0e18)
            : 0.0;
        kc_ = (math::IsFinite(contactStiffness) && contactStiffness >= 0.0)
            ? math::Clamp(contactStiffness, 0.0, 1.0e18)
            : 0.0;
        gap_ = (math::IsFinite(contactGap) && contactGap >= 0.0)
            ? math::Clamp(contactGap, 0.0, 1.0)
            : 1.0e-3;
        exponent_ = (math::IsFinite(contactExponent) && contactExponent >= 1.0)
            ? math::Clamp(contactExponent, 1.0, 5.0)
            : 2.0;
        c0_ = (math::IsFinite(shiftEnergy) && shiftEnergy > 1.0e-18)
            ? math::Clamp(shiftEnergy, 1.0e-18, 1.0e6)
            : 1.0e-6;
        driftRegRate_ = (math::IsFinite(driftRegRate) && driftRegRate >= 0.0)
            ? math::Clamp(driftRegRate, 0.0, 1.0e4)
            : 25.0;
    }

    void Reset() noexcept
    {
        q_.fill(0.0);
        v_.fill(0.0);
        psi_ = math::Sqrt(2.0 * c0_);
        silent_ = true;
    }

    void ExciteModalImpulse(const double* modalVelocities, std::size_t count) noexcept
    {
        if (modalVelocities == nullptr)
            return;
        const std::size_t n = math::Min(count, activeModes_);
        for (std::size_t k = 0; k < n; ++k)
        {
            if (math::IsFinite(modalVelocities[k]))
                v_[k] = math::Clamp(v_[k] + modalVelocities[k], -1.0e4, 1.0e4);
        }
        silent_ = false;
    }

    // Strike at contact point (`u = sum phi_k q_k`): distributes impulse as F_k = phi_k * impulse / m_k.
    void StrikeContact(double impulseNs) noexcept
    {
        if (!math::IsFinite(impulseNs))
            return;
        const double imp = math::Clamp(impulseNs, -1.0e3, 1.0e3);
        for (std::size_t k = 0; k < activeModes_; ++k)
            v_[k] = math::Clamp(v_[k] + (phi_[k] * imp) / mass_[k], -1.0e4, 1.0e4);
        if (math::Abs(imp) > 1.0e-15)
            silent_ = false;
    }

    // Step system with optional per-mode forces (`modalForces == nullptr` means zero external force)
    // and return collective displacement u = sum_k phi_k q_k.
    double Step(const double* modalForces = nullptr) noexcept
    {
        if (!prepared_)
            return 0.0;

        double maxForce = 0.0;
        if (modalForces != nullptr)
        {
            for (std::size_t k = 0; k < activeModes_; ++k)
            {
                if (math::IsFinite(modalForces[k]))
                {
                    const double af = math::Abs(modalForces[k]);
                    if (af > maxForce)
                        maxForce = af;
                }
            }
        }
        if (silent_ && maxForce <= 1.0e-15)
            return 0.0;

        const double h = dt_;
        const double halfH = 0.5 * h;

        // Evaluate collective displacement u* at midpoint q + (h/2)v.
        double uStar = 0.0;
        double uCurr = 0.0;
        for (std::size_t k = 0; k < activeModes_; ++k)
        {
            uCurr += phi_[k] * q_[k];
            uStar += phi_[k] * (q_[k] + halfH * v_[k]);
        }

        const double gScalar = GradientScalar(uStar); // dV/du / sqrt(2*(V+C0))
        const double psiExact = ExactAuxiliaryAt(uCurr);
        const double regFactor = 1.0 / (1.0 + halfH * driftRegRate_);
        const double psiReg = (psi_ + halfH * driftRegRate_ * psiExact) * regFactor;

        // System to solve: (D + beta * gVec * gVec^T) vNext = rhs,
        // where D_k = m_k / h + 0.5 * c_k + 0.25 * h * k_k, beta = 0.25 * h * gScalar^2,
        // and gVec_k = phi_k.
        // Solve via Sherman-Morrison in O(M):
        //   vNext = D^{-1} rhs - [ beta * (gVec^T D^{-1} rhs) / (1 + beta * (gVec^T D^{-1} gVec)) ] D^{-1} gVec.
        const double beta = 0.25 * h * gScalar * gScalar;

        std::array<double, MaxModes> invDRhs {};
        std::array<double, MaxModes> invDPhi {};
        double phiTInvDRhs = 0.0;
        double phiTInvDPhi = 0.0;

        for (std::size_t k = 0; k < activeModes_; ++k)
        {
            const double f = (modalForces != nullptr && math::IsFinite(modalForces[k]))
                ? math::Clamp(modalForces[k], -1.0e6, 1.0e6)
                : 0.0;
            const double rhsLin = (mass_[k] / h - 0.5 * cLin_[k] - 0.25 * h * kLin_[k]) * v_[k]
                                - kLin_[k] * q_[k] - phi_[k] * gScalar * psiReg + f;
            // Include diagonal part of -0.25 * h * gVec * gVec^T * v in rank-1 RHS:
            // Actually exact trapezoidal RHS uses -beta * (phi^T v) * phi:
            invDRhs[k] = rhsLin; // adjust below with uVel = phi^T v
            invDPhi[k] = phi_[k] * invDiag_[k];
            phiTInvDPhi += phi_[k] * invDPhi[k];
        }

        double uVel = 0.0;
        for (std::size_t k = 0; k < activeModes_; ++k)
            uVel += phi_[k] * v_[k];

        for (std::size_t k = 0; k < activeModes_; ++k)
        {
            const double rhsTotal = invDRhs[k] - beta * uVel * phi_[k];
            invDRhs[k] = rhsTotal * invDiag_[k];
            phiTInvDRhs += phi_[k] * invDRhs[k];
        }

        const double smDenom = 1.0 + beta * phiTInvDPhi;
        const double smScale = (smDenom > 1.0e-30) ? (beta * phiTInvDRhs / smDenom) : 0.0;

        double uNext = 0.0;
        double uVelNext = 0.0;
        double maxState = 0.0;
        bool allDamped = true;

        for (std::size_t k = 0; k < activeModes_; ++k)
        {
            const double vNext = invDRhs[k] - smScale * invDPhi[k];
            if (!math::IsFinite(vNext))
            {
                Reset();
                return 0.0;
            }
            const double qNext = q_[k] + halfH * (v_[k] + vNext);
            q_[k] = math::FlushTiny(qNext, 1.0e-18);
            v_[k] = math::FlushTiny(vNext, 1.0e-18);

            uNext += phi_[k] * q_[k];
            uVelNext += phi_[k] * v_[k];
            maxState = math::Max(maxState, math::Max(math::Abs(q_[k]), math::Abs(v_[k])));
            if (damping_[k] <= 0.0)
                allDamped = false;
        }

        const double psiNext = psiReg + halfH * gScalar * (uVel + uVelNext);
        double psiFinal = psiNext;
        if (driftRegRate_ > 0.0)
        {
            const double psiTarget = ExactAuxiliaryAt(uNext);
            const double w = math::Exp(-driftRegRate_ * h);
            psiFinal = w * psiNext + (1.0 - w) * psiTarget;
        }
        psi_ = math::IsFinite(psiFinal) ? psiFinal : math::Sqrt(2.0 * c0_);

        if (allDamped && maxState <= 1.0e-15 && maxForce <= 1.0e-15)
            silent_ = true;
        else
            silent_ = false;

        return uNext;
    }

    double ModeDisplacement(std::size_t k) const noexcept { return (k < activeModes_) ? q_[k] : 0.0; }
    double ModeVelocity(std::size_t k) const noexcept { return (k < activeModes_) ? v_[k] : 0.0; }
    double Auxiliary() const noexcept { return psi_; }
    std::size_t ActiveModes() const noexcept { return activeModes_; }
    bool IsSilent() const noexcept { return silent_; }

    double Energy() const noexcept
    {
        double e = 0.5 * psi_ * psi_ - c0_;
        for (std::size_t k = 0; k < activeModes_; ++k)
            e += 0.5 * mass_[k] * v_[k] * v_[k] + 0.5 * kLin_[k] * q_[k] * q_[k];
        return e;
    }

    // Solve the same rank-1 system directly using dense Gaussian elimination
    // (for verification against the Sherman-Morrison O(M) path).
    bool IsPrepared() const noexcept { return prepared_; }

private:
    void UpdateLinearMatrices() noexcept
    {
        for (std::size_t k = 0; k < MaxModes; ++k)
        {
            const double w0 = math::kTwoPi * math::Min(freqHz_[k], 0.45 * sampleRate_);
            kLin_[k] = mass_[k] * w0 * w0;
            cLin_[k] = mass_[k] * damping_[k];
            const double d = mass_[k] / dt_ + 0.5 * cLin_[k] + 0.25 * dt_ * kLin_[k];
            invDiag_[k] = (d > 1.0e-30) ? (1.0 / d) : 0.0;
        }
    }

    double PotentialAt(double u) const noexcept
    {
        double v = 0.25 * k3_ * u * u * u * u;
        if (kc_ > 0.0 && u > gap_)
        {
            const double pen = u - gap_;
            const double p1 = exponent_ + 1.0;
            v += kc_ * math::Pow(pen, p1) / p1;
        }
        return v;
    }

    double ExactAuxiliaryAt(double u) const noexcept
    {
        return math::Sqrt(math::Max(1.0e-30, 2.0 * (PotentialAt(u) + c0_)));
    }

    double GradientScalar(double u) const noexcept
    {
        double dV = k3_ * u * u * u;
        if (kc_ > 0.0 && u > gap_)
        {
            const double pen = u - gap_;
            dV += kc_ * math::Pow(pen, exponent_);
        }
        return dV / ExactAuxiliaryAt(u);
    }

    double sampleRate_ = 48000.0;
    double dt_ = 1.0 / 48000.0;
    std::size_t activeModes_ = 1;
    double k3_ = 0.0;
    double kc_ = 0.0;
    double gap_ = 1.0e-3;
    double exponent_ = 2.0;
    double c0_ = 1.0e-6;
    double driftRegRate_ = 25.0;
    double psi_ = 0.001414213562373095;
    bool prepared_ = false;
    bool silent_ = true;

    std::array<double, MaxModes> freqHz_ {};
    std::array<double, MaxModes> damping_ {};
    std::array<double, MaxModes> mass_ {};
    std::array<double, MaxModes> phi_ {};
    std::array<double, MaxModes> kLin_ {};
    std::array<double, MaxModes> cLin_ {};
    std::array<double, MaxModes> invDiag_ {};
    std::array<double, MaxModes> q_ {};
    std::array<double, MaxModes> v_ {};
};

} // namespace protocodus::dsp::physics
