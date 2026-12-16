#include "ProtocodusDSP/Physics/HertzContact.h"
#include "ProtocodusDSP/Physics/SavOscillator.h"
#include "ProtocodusDSP/Math/LinearAlgebra.h"
#include "Check.h"

#include <algorithm>

#include <array>
#include <cmath>
#include <limits>

namespace {

using namespace protocodus::dsp;

void CheckAlignment()
{
    CHECK(alignof(physics::MalletContact) <= 8);
    CHECK(alignof(physics::StulovUnisonContact) <= 8);
    CHECK(alignof(physics::UnilateralFretObstacle) <= 8);
    CHECK(alignof(physics::SavNonlinearOscillator) <= 8);
    CHECK(alignof(physics::SavModalSystem<16>) <= 8);
}

void CheckMalletContact()
{
    // 1. Lossless Hertz impact on a rigid surface (compliance = 0, hysteresis = 0):
    //    trapezoidal integration conserves kinetic energy and impulse = 2 m v.
    {
        physics::MalletContact mallet;
        physics::MalletContact::Setup s {};
        s.mass = 0.028;
        s.stiffness = 2.0e10;
        s.exponent = 2.5;
        s.hysteresis = 0.0;
        s.velocity = 1.5;
        s.compliance = 0.0;
        s.dt = 1.0 / 96000.0;

        mallet.Start(s, 0.0);
        CHECK(mallet.Active());
        double impulse = 0.0;
        double peakForce = 0.0;
        double reboundVelocity = 0.0;
        bool leftSurface = false;
        for (int i = 0; i < 4000 && mallet.Active(); ++i)
        {
            const bool wasIn = mallet.InContact();
            const double f = mallet.Step(0.0);
            impulse += f * s.dt;
            if (f > peakForce)
                peakForce = f;
            if (wasIn && !mallet.InContact() && !leftSurface)
            {
                reboundVelocity = mallet.Velocity();
                leftSurface = true;
                break;
            }
        }
        CHECK(leftSurface);
        CHECK(peakForce > 10.0);
        // Energy conservation: |v_out| == v_in to < 1e-3.
        CHECK(std::fabs(-reboundVelocity - s.velocity) < 1.0e-3 * s.velocity);
        // Momentum conservation: integral F dt == m * (v_in - v_out).
        const double expectedImpulse = s.mass * (s.velocity - reboundVelocity);
        CHECK(std::fabs(impulse - expectedImpulse) < 1.0e-4 * expectedImpulse);
    }

    // 2. Rate invariance across 44.1 / 48 / 96 / 192 kHz (with Hunt-Crossley hysteresis).
    {
        double impulses[4] {};
        double peaks[4] {};
        const double rates[4] = { 44100.0, 48000.0, 96000.0, 192000.0 };
        for (int r = 0; r < 4; ++r)
        {
            physics::MalletContact mallet;
            physics::MalletContact::Setup s {};
            s.mass = 0.025;
            s.stiffness = 1.5e10;
            s.exponent = 2.5;
            s.hysteresis = 0.35;
            s.velocity = 1.2;
            s.compliance = 1.5e-7;
            s.dt = 1.0 / rates[r];
            mallet.Start(s, 0.0);
            const int maxSteps = static_cast<int>(0.02 * rates[r]);
            double imp = 0.0;
            double pk = 0.0;
            for (int i = 0; i < maxSteps && mallet.Active(); ++i)
            {
                const double f = mallet.Step(0.0);
                imp += f * s.dt;
                if (f > pk)
                    pk = f;
            }
            impulses[r] = imp;
            peaks[r] = pk;
            // Hysteresis must strictly dissipate energy (rebound slower than approach).
            CHECK(imp > s.mass * s.velocity);
            CHECK(imp < 2.0 * s.mass * s.velocity);
        }
        for (int r = 0; r < 3; ++r)
        {
            CHECK(std::fabs(impulses[r] - impulses[3]) < 5.0e-3 * impulses[3]);
            CHECK(std::fabs(peaks[r] - peaks[3]) < 1.5e-2 * peaks[3]);
        }
    }

    // 3. Two-layer core engagement increases peak force and shortens contact.
    {
        auto runStroke = [](double coreStiff) {
            physics::MalletContact mallet;
            physics::MalletContact::Setup s {};
            s.mass = 0.028;
            s.stiffness = 1.0e9;
            s.exponent = 2.5;
            s.coreDepth = 2.0e-4;
            s.coreStiffness = coreStiff;
            s.coreExponent = 1.5;
            s.hysteresis = 0.2;
            s.velocity = 2.5;
            s.dt = 1.0 / 96000.0;
            mallet.Start(s, 0.0);
            double peak = 0.0;
            int contactSamples = 0;
            for (int i = 0; i < 4000 && mallet.Active(); ++i)
            {
                const double f = mallet.Step(0.0);
                if (f > peak)
                    peak = f;
                if (mallet.InContact())
                    ++contactSamples;
            }
            return std::array<double, 2> { peak, static_cast<double>(contactSamples) };
        };
        const auto soft = runStroke(0.0);
        const auto cored = runStroke(5.0e8);
        CHECK(cored[0] > soft[0] * 1.15);
        CHECK(cored[1] < soft[1]);
    }

    // 4. Dead-stroke Hold + Lift smoothly releases contact.
    {
        physics::MalletContact mallet;
        physics::MalletContact::Setup s {};
        s.dt = 1.0 / 48000.0;
        s.velocity = 0.8;
        mallet.Start(s, 0.0);
        mallet.Hold(2.5, 4.0);
        CHECK(mallet.Holding());
        for (int i = 0; i < 8000; ++i)
            mallet.Step(0.0);
        CHECK(mallet.Active());
        CHECK(mallet.Holding());
        CHECK(mallet.InContact());
        CHECK(std::fabs(mallet.Force() - 2.5) < 1.0e-3);

        mallet.Lift();
        for (int i = 0; i < 12000 && mallet.Active(); ++i)
            mallet.Step(0.0);
        CHECK(!mallet.Holding());
        CHECK(!mallet.Active());
    }

    // 5. NaN / Inf sanitization.
    {
        physics::MalletContact mallet;
        physics::MalletContact::Setup s {};
        s.dt = 1.0 / 48000.0;
        mallet.Start(s, std::numeric_limits<double>::quiet_NaN());
        CHECK(mallet.IsFinite());
        const double f = mallet.Step(std::numeric_limits<double>::quiet_NaN(),
                                     std::numeric_limits<double>::infinity());
        CHECK(std::isfinite(f));
        CHECK(mallet.IsFinite());
    }
}

void CheckStulovUnisonContact()
{
    // 1. Exact analytical derivative of two-layer Stulov felt across napKnee boundary.
    {
        const double p = 2.6;
        const double invCore = 500.0;
        const physics::StulovFeltShape shape {};
        const double kneeX = shape.napKnee / invCore;
        for (double x : { 0.2 * kneeX, 0.999 * kneeX, kneeX, 1.001 * kneeX, 2.5 * kneeX })
        {
            double felt = 0.0;
            double dFelt = 0.0;
            physics::EvaluateTwoLayerStulovFelt(x, std::pow(x, p - 1.0), p, invCore, felt, dFelt, shape);
            const double val = physics::EvaluateTwoLayerStulovFeltValue(x, p, invCore, shape);
            CHECK(std::fabs(felt - val) <= 1.0e-12 * std::fabs(val) + 1.0e-20);

            const double h = x * 1.0e-6;
            const double fPlus = physics::EvaluateTwoLayerStulovFeltValue(x + h, p, invCore, shape);
            const double fMinus = physics::EvaluateTwoLayerStulovFeltValue(x - h, p, invCore, shape);
            const double fd = (fPlus - fMinus) / (2.0 * h);
            CHECK(std::fabs(dFelt - fd) < 1.0e-6 * std::fabs(fd));
        }
    }

    // 2. 3-string asymmetric Sherman-Morrison solve vs independent dense 3x3 Newton solve.
    {
        physics::StulovUnisonContact contact;
        physics::StulovUnisonContact::Setup s {};
        s.stringCount = 3;
        s.mass = 0.0085;
        s.exponent = 2.5;
        s.invCore = 480.0;
        s.alpha = 0.90;
        s.instant[0] = 1.1e9;
        s.instant[1] = 1.4e9;
        s.instant[2] = 0.9e9;
        s.memory[0] = 0.25e9;
        s.memory[1] = 0.30e9;
        s.memory[2] = 0.20e9;
        s.givePerString = 3.5e-6;
        s.giveCommon = 2.0e-6;
        s.dt = 1.0 / 96000.0;

        contact.Start(s, 0.0004, 2.8);
        const double freeDisp[3] = { 0.00010, -0.00005, 0.00022 };

        // Step a few times so memory history is non-zero, then compare next step
        // against an independent dense 3x3 Newton solver.
        for (int warm = 0; warm < 4; ++warm)
            contact.Step(freeDisp);

        // Snapshot pre-step state to run the independent dense solver.
        const double dt = s.dt;
        const double halfDt = 0.5 * dt;
        const double halfDt2 = 0.5 * dt * dt;
        const double g = s.givePerString;
        const double a = halfDt2 / s.mass + s.giveCommon / 3.0;
        const double vHalf = contact.Velocity() + halfDt * contact.LastAcceleration();
        const double posPred = contact.Position() + dt * vHalf;
        double u[3] {};
        double hist[3] {};
        for (int j = 0; j < 3; ++j)
        {
            u[j] = posPred - freeDisp[j];
            hist[j] = contact.MemoryHistory(j);
        }

        const auto res = contact.Step(freeDisp);
        CHECK(res.converged);
        CHECK(res.totalForce > 0.0);

        // Verify exact coupled nonlinear residual r_j = x_j + g F_j + a sumF - u_j == 0.
        for (int j = 0; j < 3; ++j)
        {
            const double felt = physics::EvaluateTwoLayerStulovFeltValue(
                res.compression[j], s.exponent, s.invCore, s.feltShape);
            const double fj = std::max(0.0, s.instant[j] * felt - s.memory[j] * hist[j]);
            CHECK(std::fabs(fj - res.force[j]) < 1.0e-9 * (1.0 + fj));
            const double rj = res.compression[j] + g * fj + a * res.totalForce - u[j];
            CHECK(std::fabs(rj) < 1.0e-11);
        }

        // Independent dense 3x3 Newton solve using math::SolveLinearSystem.
        double xd[3] = { u[0], u[1], u[2] };
        for (int it = 0; it < 20; ++it)
        {
            double F[3] {};
            double dF[3] {};
            double sumF = 0.0;
            for (int j = 0; j < 3; ++j)
            {
                double felt = 0.0;
                double dFelt = 0.0;
                physics::EvaluateTwoLayerStulovFelt(
                    xd[j], std::pow(xd[j], s.exponent - 1.0), s.exponent, s.invCore, felt, dFelt, s.feltShape);
                const double fj = s.instant[j] * felt - s.memory[j] * hist[j];
                if (fj > 0.0)
                {
                    F[j] = fj;
                    dF[j] = s.instant[j] * dFelt;
                    sumF += fj;
                }
            }
            double J[3][3] {};
            double rhs[3] {};
            for (int r = 0; r < 3; ++r)
            {
                rhs[r] = xd[r] + g * F[r] + a * sumF - u[r];
                for (int c = 0; c < 3; ++c)
                    J[r][c] = (r == c ? (1.0 + g * dF[r]) : 0.0) + a * dF[c];
            }
            double dx[3] {};
            CHECK(math::SolveLinearSystem(J, rhs, dx, 1.0e-15));
            for (int j = 0; j < 3; ++j)
                xd[j] = std::clamp(xd[j] - dx[j], 0.0, u[j]);
        }
        for (int j = 0; j < 3; ++j)
            CHECK(std::fabs(res.compression[j] - xd[j]) < 1.0e-10);
    }

    // 3. Symmetry on identical 3-string unison + viscoelastic hysteresis vs lossless.
    {
        auto runBounce = [](double memoryRatio, double rate) {
            physics::StulovUnisonContact contact;
            physics::StulovUnisonContact::Setup s {};
            s.stringCount = 3;
            s.mass = 0.008;
            s.exponent = 2.5;
            s.invCore = 500.0;
            s.alpha = std::exp(-(1.0 / rate) / 0.0003);
            for (int j = 0; j < 3; ++j)
            {
                s.instant[j] = 1.0e9;
                s.memory[j] = memoryRatio * 1.0e9;
            }
            s.dt = 1.0 / rate;
            contact.Start(s, 0.0, 2.0);
            double impulse = 0.0;
            const int n = static_cast<int>(0.01 * rate);
            for (int i = 0; i < n; ++i)
            {
                const auto res = contact.Step(0.0, 0.0, 0.0);
                CHECK(std::fabs(res.force[0] - res.force[1]) < 1.0e-12 * (1.0 + res.force[0]));
                CHECK(std::fabs(res.force[1] - res.force[2]) < 1.0e-12 * (1.0 + res.force[1]));
                impulse += res.totalForce * s.dt;
                if (i > 10 && contact.Position() < 0.0 && contact.Velocity() < 0.0)
                    break;
            }
            return std::array<double, 2> { impulse, -contact.Velocity() };
        };

        const auto elastic96 = runBounce(0.0, 96000.0);
        const auto elastic192 = runBounce(0.0, 192000.0);
        const auto elastic384 = runBounce(0.0, 384000.0);
        // Exact momentum conservation: impulse == m * (v_in + v_out).
        CHECK(std::fabs(elastic96[0] - 0.008 * (2.0 + elastic96[1])) < 1.0e-12);
        CHECK(std::fabs(elastic192[0] - 0.008 * (2.0 + elastic192[1])) < 1.0e-12);
        // Passive Newmark integrator converges linearly toward exact elastic rebound 2.0 as dt halves.
        const double err96 = 2.0 - elastic96[1];
        const double err192 = 2.0 - elastic192[1];
        const double err384 = 2.0 - elastic384[1];
        CHECK(err96 > 0.0 && err192 > 0.0 && err384 > 0.0);
        CHECK(err192 < 0.55 * err96);
        CHECK(err384 < 0.55 * err192);
        CHECK(err384 < 0.02);

        const auto damped96 = runBounce(0.45, 96000.0);
        const auto damped192 = runBounce(0.45, 192000.0);
        CHECK(damped96[1] < elastic96[1] * 0.92);
        CHECK(damped96[1] > 0.5);
        CHECK(std::fabs(damped96[0] - damped192[0]) < 1.5e-2 * damped192[0]);
    }

    // 4. NaN / +-Inf recovery and passive energy bounds.
    {
        const double dNan = std::numeric_limits<double>::quiet_NaN();
        const double dInf = std::numeric_limits<double>::infinity();

        physics::StulovUnisonContact contact;
        physics::StulovUnisonContact::Setup s {};
        s.stringCount = 2;
        contact.Start(s, dNan, 1.0);
        const auto res = contact.Step(dNan, dInf);
        CHECK(std::isfinite(res.totalForce));
        CHECK(contact.IsFinite());

        // Start with +-Inf in position/velocity/setup and Step with -Inf/+Inf/NaN, then run clean rebound.
        physics::StulovUnisonContact::Setup badS {};
        badS.stringCount = 3;
        badS.mass = dNan;
        badS.exponent = dInf;
        badS.invCore = -dInf;
        badS.alpha = dNan;
        badS.dt = dInf;
        badS.instant[0] = dInf;
        badS.memory[1] = dNan;
        contact.Start(badS, -dInf, dInf);
        const double badFree[3] { -dInf, dNan, dInf };
        const auto resBad = contact.Step(badFree);
        CHECK(std::isfinite(resBad.totalForce) && contact.IsFinite());

        // Normal strike after non-finite probes: passive energy bound (KE_out <= KE_in) for elastic & damped.
        for (double memoryRatio : { 0.0, 0.45 })
        {
            physics::StulovUnisonContact::Setup p {};
            p.stringCount = 3;
            p.mass = 0.0085;
            p.exponent = 2.5;
            p.invCore = 480.0;
            p.alpha = std::exp(-(1.0 / 96000.0) / 0.0003);
            p.givePerString = 2.0e-6;
            p.giveCommon = 1.0e-6;
            p.dt = 1.0 / 96000.0;
            for (int j = 0; j < 3; ++j)
            {
                p.instant[j] = (1.0 + 0.1 * j) * 1.0e9;
                p.memory[j] = memoryRatio * p.instant[j];
            }
            const double v0 = 2.5;
            const double keIn = 0.5 * p.mass * v0 * v0;
            contact.Start(p, 0.0, v0);
            // Inject one non-finite free-string vector mid-approach, then verify clean contact & energy bound.
            (void)contact.Step(badFree);
            CHECK(contact.IsFinite());

            const double zeroFree[3] {};
            double totalImpulse = 0.0;
            for (int step = 0; step < 2000; ++step)
            {
                const auto r = contact.Step(zeroFree);
                CHECK(std::isfinite(r.totalForce) && r.totalForce >= 0.0);
                for (int j = 0; j < 3; ++j)
                    CHECK(r.compression[j] >= 0.0 && r.force[j] >= 0.0);
                totalImpulse += r.totalForce * p.dt;
                if (step > 10 && contact.Position() < 0.0 && contact.Velocity() < 0.0)
                    break;
            }
            const double vOut = -contact.Velocity();
            const double keOut = 0.5 * p.mass * vOut * vOut;
            CHECK(totalImpulse > 0.0);
            CHECK(vOut > 0.0);
            CHECK(keOut <= keIn + 1.0e-12);
        }
    }
}

void CheckUnilateralFretObstacle()
{
    // 1. Deadzone below clearance and strict unilaterality (dv <= 0 always).
    {
        physics::UnilateralFretObstacle obs;
        physics::UnilateralFretObstacle::Setup s {};
        s.sampleRate = 48000.0;
        s.characteristicImpedance = 0.85;
        s.clearanceMeters = 1.0e-3;
        obs.Prepare(s);
        CHECK(obs.Enabled());

        // Gentle swing staying strictly below clearance (peak disp ~ 0.3 mm < 1.0 mm).
        const double omega = 2.0 * math::kPi * 100.0;
        for (int i = 0; i < 480; ++i)
        {
            const double v = 0.15 * std::sin(omega * i / s.sampleRate);
            const double dv = obs.Step(v);
            CHECK(dv == 0.0);
            CHECK(!obs.InContact());
        }

        // Larger swing hitting the frets: dv must be <= 0 on every sample and contact must occur.
        obs.Reset();
        bool hit = false;
        bool exited = false;
        for (int i = 0; i < 960; ++i)
        {
            const double v = 1.8 * std::sin(omega * i / s.sampleRate);
            const double dv = obs.Step(v);
            CHECK(std::isfinite(dv));
            CHECK(dv <= 0.0);
            if (dv < 0.0)
                hit = true;
            if (hit && dv == 0.0 && !obs.InContact())
                exited = true;
        }
        CHECK(hit);
        CHECK(exited);
    }

    // 2. Rate invariance across 44.1 / 48 / 96 / 192 kHz for a smooth half-sine impact pulse.
    {
        const double rates[4] = { 44100.0, 48000.0, 96000.0, 192000.0 };
        double impulses[4] {};
        for (int r = 0; r < 4; ++r)
        {
            physics::UnilateralFretObstacle obs;
            physics::UnilateralFretObstacle::Setup s {};
            s.sampleRate = rates[r];
            s.characteristicImpedance = 0.85;
            s.clearanceMeters = 0.8e-3;
            s.stiffness = physics::UnilateralFretObstacle::kDefaultCrownRowStiffness;
            s.huntCrossley = physics::UnilateralFretObstacle::kDefaultHuntCrossley;
            obs.Prepare(s);

            const double dt = 1.0 / rates[r];
            const int n = static_cast<int>(std::llround(0.015 * rates[r]));
            double impulse = 0.0;
            double netEnergyDelta = 0.0;
            for (int i = 0; i < n; ++i)
            {
                const double t = (i + 0.5) * dt;
                const double v = 1.4 * std::sin(2.0 * math::kPi * 80.0 * t);
                const double dv = obs.Step(v);
                CHECK(dv <= 0.0);
                // Travelling-wave passivity: reflected correction reduces wave energy.
                netEnergyDelta += 2.0 * s.characteristicImpedance * (v + 0.5 * dv) * dv * dt;
                impulse += -dv * dt;
            }
            CHECK(impulse > 0.0);
            CHECK(netEnergyDelta < 0.0);
            impulses[r] = impulse;
        }
        for (int r = 0; r < 3; ++r)
            CHECK(std::fabs(impulses[r] - impulses[3]) < 2.0e-2 * impulses[3]);
    }

    // 3. Disabled (clearance = 0) and NaN sanitization.
    {
        physics::UnilateralFretObstacle obs;
        physics::UnilateralFretObstacle::Setup s {};
        s.sampleRate = 48000.0;
        s.clearanceMeters = 0.0;
        obs.Prepare(s);
        CHECK(!obs.Enabled());
        CHECK(obs.Step(5.0) == 0.0);

        s.clearanceMeters = 1.0e-3;
        obs.Prepare(s);
        const double dv = obs.Step(std::numeric_limits<double>::quiet_NaN(),
                                   std::numeric_limits<double>::quiet_NaN(),
                                   std::numeric_limits<double>::infinity(),
                                   std::numeric_limits<double>::quiet_NaN());
        CHECK(std::isfinite(dv));
        CHECK(dv == 0.0);
        CHECK(std::isfinite(obs.Displacement()));
    }

    // 4. LastTouchSeconds() accuracy across strike onset, sustained contact, separation & re-strike.
    {
        physics::UnilateralFretObstacle pre;
        CHECK(pre.LastTouchSeconds() == 0.0);
        CHECK(pre.Step(10.0) == 0.0);

        physics::UnilateralFretObstacle obs;
        physics::UnilateralFretObstacle::Setup s {};
        s.sampleRate = 48000.0;
        s.characteristicImpedance = 0.85;
        s.clearanceMeters = 1.0e-3;
        s.stiffness = physics::UnilateralFretObstacle::kDefaultCrownRowStiffness;
        s.huntCrossley = physics::UnilateralFretObstacle::kDefaultHuntCrossley;
        s.leakHz = 0.0; // exact zero-leak displacement for closed-form touch verification
        obs.Prepare(s);
        CHECK(obs.LastTouchSeconds() == 0.0);

        const double dt = obs.SamplePeriod();
        // Below clearance: no contact, LastTouchSeconds stays 0.0.
        CHECK(obs.Step(0.0) == 0.0);
        CHECK(!obs.InContact());
        CHECK(obs.LastTouchSeconds() == 0.0);

        // Strike onset at exact sub-sample fraction 0.35 * dt.
        const double vStrike1 = s.clearanceMeters / (0.35 * dt);
        const double dv1 = obs.Step(vStrike1);
        CHECK(dv1 < 0.0);
        CHECK(obs.InContact());
        CHECK(std::fabs(obs.LastTouchSeconds() - 0.35 * dt) < 1.0e-14);

        // Sustained contact (start > 0): LastTouchSeconds must retain strike onset time, not overwrite with 0.0.
        const double dv2 = obs.Step(0.5);
        CHECK(dv2 < 0.0);
        CHECK(obs.InContact());
        CHECK(std::fabs(obs.LastTouchSeconds() - 0.35 * dt) < 1.0e-14);

        // Pull back until separated, then strike again at exact fraction 0.75 * dt.
        for (int i = 0; i < 64 && obs.InContact(); ++i)
            (void)obs.Step(-2.0);
        CHECK(!obs.InContact());
        // Place displacement cleanly at 0.0 by resetting, or step to known negative displacement:
        obs.Reset();
        CHECK(obs.LastTouchSeconds() == 0.0);
        const double vStrike2 = s.clearanceMeters / (0.75 * dt);
        const double dv3 = obs.Step(vStrike2);
        CHECK(dv3 < 0.0);
        CHECK(obs.InContact());
        CHECK(std::fabs(obs.LastTouchSeconds() - 0.75 * dt) < 1.0e-14);

        // Re-strike from rest after non-Reset separation via negative velocity return.
        obs.Prepare(s);
        (void)obs.Step(vStrike1);
        CHECK(obs.InContact());
        for (int i = 0; i < 200; ++i)
            (void)obs.Step(-1.0);
        CHECK(!obs.InContact());
        // LastTouchSeconds persists after separation until next strike onset or Reset().
        CHECK(std::fabs(obs.LastTouchSeconds() - 0.35 * dt) < 1.0e-14);
        // Strike again via pressLineOffset step-in (start > 0 on onset -> touch == 0.0).
        const double dv4 = obs.Step(0.2, 1.0, 0.0, obs.Displacement() - s.clearanceMeters - 1.0e-4);
        CHECK(dv4 < 0.0);
        CHECK(obs.InContact());
        CHECK(obs.LastTouchSeconds() == 0.0);
    }

    // 5. Adversarial NaN / +-Inf / hot float bus recovery across input and all modulation args.
    {
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        const double pinf = std::numeric_limits<double>::infinity();
        const double ninf = -pinf;

        physics::UnilateralFretObstacle obs;
        physics::UnilateralFretObstacle::Setup s {};
        s.sampleRate = 48000.0;
        s.characteristicImpedance = 0.85;
        s.clearanceMeters = 1.0e-3;
        obs.Prepare(s);

        const double badVals[4] = { qnan, pinf, ninf, 1.0e20 };
        for (int i = 0; i < 4; ++i)
        {
            const double dv = obs.Step(badVals[i], badVals[(i + 1) % 4], badVals[(i + 2) % 4], badVals[(i + 3) % 4]);
            CHECK(std::isfinite(dv));
            CHECK(dv <= 0.0);
            CHECK(std::isfinite(obs.Displacement()));
            CHECK(std::isfinite(obs.Echo()));
            CHECK(std::isfinite(obs.LastTouchSeconds()));
        }

        // Reset and verify clean recovery to normal collision physics.
        obs.Reset();
        bool recoveredHit = false;
        for (int i = 0; i < 960; ++i)
        {
            const double v = 1.8 * std::sin(2.0 * math::kPi * 100.0 * i / s.sampleRate);
            const double dv = obs.Step(v);
            CHECK(std::isfinite(dv));
            CHECK(dv <= 0.0);
            if (dv < 0.0)
                recoveredHit = true;
        }
        CHECK(recoveredHit);

        // Also verify recovery without calling Reset() after NaN/Inf injection.
        obs.Reset();
        (void)obs.Step(50.0); // enter contact
        CHECK(obs.InContact());
        (void)obs.Step(qnan, qnan, qnan, qnan);
        (void)obs.Step(pinf, ninf, pinf, ninf);
        CHECK(std::isfinite(obs.Displacement()));
        CHECK(std::isfinite(obs.Echo()));
        CHECK(std::isfinite(obs.LastTouchSeconds()));
        for (int i = 0; i < 480; ++i)
        {
            const double dv = obs.Step(1.5 * std::sin(2.0 * math::kPi * 120.0 * i / s.sampleRate));
            CHECK(std::isfinite(dv));
            CHECK(dv <= 0.0);
        }
    }

    // 6. Mid-sample departure & rest < 0 log-div guard (from > 0 && rest < 0 vs rest >= 0).
    {
        physics::UnilateralFretObstacle obs;
        physics::UnilateralFretObstacle::Setup s {};
        s.sampleRate = 48000.0;
        s.characteristicImpedance = 0.85;
        s.clearanceMeters = 1.0e-3;
        s.stiffness = 1.6e6;
        s.huntCrossley = 0.0;
        s.leakHz = 0.0;
        obs.Prepare(s);

        // Case A: from > 0 && rest < 0 with mid-sample crown departure (end < 0 before log-div branch).
        // Drive into positive penetration first.
        const double dvEnter = obs.Step(80.0);
        CHECK(dvEnter < 0.0);
        CHECK(obs.Displacement() > s.clearanceMeters);
        const double pen = obs.Displacement() - s.clearanceMeters;
        const double dt = obs.SamplePeriod();
        // Choose negative velocity v so free = pen + v * dt > 0 (stays inside free > 0 branch)
        // while strong rebound stiffness relaxes end < 0 within dt (v = -0.8 * pen / dt).
        const double vDepart = -0.8 * pen / dt;
        const double dvDepart = obs.Step(vDepart, 1.0, 1.0e10, 0.0);
        CHECK(std::isfinite(dvDepart));
        CHECK(dvDepart <= 0.0);
        CHECK(std::isfinite(obs.Displacement()));
        CHECK(obs.Displacement() < s.clearanceMeters); // departed crown within the sample

        // Case B: rest >= 0 boundary (v == 0.0 from positive penetration, and grazing from == 0 with v > 0).
        obs.Reset();
        (void)obs.Step(80.0);
        CHECK(obs.Displacement() > s.clearanceMeters);
        // v == 0 -> rest == 0.0 (>= 0): must not divide by 0 or take log(inf).
        const double dvZeroV = obs.Step(0.0);
        CHECK(std::isfinite(dvZeroV));
        CHECK(dvZeroV <= 0.0);
        CHECK(std::isfinite(obs.Displacement()));

        // Grazing from == 0 with tiny positive v -> rest > 0.
        obs.Reset();
        const double dvGraze = obs.Step(s.clearanceMeters / (0.99 * dt));
        CHECK(std::isfinite(dvGraze));
        CHECK(dvGraze <= 0.0);
        CHECK(std::isfinite(obs.Displacement()));
    }

    // 7. Non-resetting UpdateParameters() preserves live contact state while updating stiffness & impedance.
    {
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        const double pinf = std::numeric_limits<double>::infinity();
        const double ninf = -pinf;

        // Safe before Prepare() (with valid and non-finite inputs).
        physics::UnilateralFretObstacle pre;
        physics::UnilateralFretObstacle::Setup preSetup {};
        preSetup.sampleRate = 96000.0;
        preSetup.characteristicImpedance = 1.25;
        preSetup.clearanceMeters = 1.0e-3;
        preSetup.stiffness = 2.0e6;
        preSetup.huntCrossley = 0.8;
        preSetup.grazeMeters = 5.0e-6;
        preSetup.leakHz = 4.0;
        pre.UpdateParameters(preSetup);
        CHECK(pre.Enabled());
        CHECK(!pre.InContact());
        CHECK(pre.Displacement() == 0.0);
        CHECK(pre.Echo() == 0.0);
        CHECK(pre.LastTouchSeconds() == 0.0);
        CHECK(std::fabs(pre.SamplePeriod() - 1.0 / 96000.0) < 1.0e-15);

        physics::UnilateralFretObstacle::Setup badSetup {};
        badSetup.sampleRate = qnan;
        badSetup.characteristicImpedance = ninf;
        badSetup.clearanceMeters = qnan;
        badSetup.stiffness = pinf;
        badSetup.huntCrossley = qnan;
        badSetup.grazeMeters = -1.0;
        badSetup.leakHz = qnan;
        pre.UpdateParameters(badSetup);
        CHECK(std::isfinite(pre.SamplePeriod()) && pre.SamplePeriod() > 0.0);
        CHECK(std::isfinite(pre.LeakCoefficient()));
        CHECK(pre.Step(10.0) == 0.0); // clearanceMeters = NaN -> disabled safely

        // Live contact preservation across stiffness & impedance updates.
        physics::UnilateralFretObstacle obsA;
        physics::UnilateralFretObstacle obsB;
        physics::UnilateralFretObstacle::Setup s {};
        s.sampleRate = 48000.0;
        s.characteristicImpedance = 0.85;
        s.clearanceMeters = 1.0e-3;
        s.stiffness = 1.6e6;
        s.huntCrossley = 1.0;
        s.grazeMeters = 9.0e-6;
        s.leakHz = 5.0;
        obsA.Prepare(s);
        obsB.Prepare(s);

        // Drive both identically into sustained fret contact (mid-sample onset on sample 3 at v=20 m/s).
        for (int i = 0; i < 4; ++i)
        {
            const double dvA = obsA.Step(20.0);
            const double dvB = obsB.Step(20.0);
            CHECK(dvA == dvB);
        }
        CHECK(obsA.InContact());
        const double dispBefore = obsA.Displacement();
        const double echoBefore = obsA.Echo();
        const double touchBefore = obsA.LastTouchSeconds();
        CHECK(dispBefore > s.clearanceMeters);
        CHECK(echoBefore < 0.0);
        CHECK(touchBefore > 0.0);

        // Update stiffness (8x), characteristic impedance (2.5x), graze, and damping without resetting.
        physics::UnilateralFretObstacle::Setup updated = s;
        updated.stiffness = 1.28e7;
        updated.characteristicImpedance = 2.125;
        updated.huntCrossley = 1.5;
        updated.grazeMeters = 1.5e-5;
        obsA.UpdateParameters(updated);

        CHECK(obsA.InContact());
        CHECK(obsA.Displacement() == dispBefore);
        CHECK(obsA.Echo() == echoBefore);
        CHECK(obsA.LastTouchSeconds() == touchBefore);

        // Next sample reflects updated stiffness & impedance cleanly without losing contact state.
        const double dvUpdated = obsA.Step(0.5);
        const double dvBaseline = obsB.Step(0.5);
        CHECK(std::isfinite(dvUpdated) && dvUpdated < 0.0);
        CHECK(std::fabs(dvUpdated - dvBaseline) > 1.0e-2);
        CHECK(obsA.InContact());
        CHECK(obsA.LastTouchSeconds() == touchBefore);

        // Non-finite UpdateParameters during live contact keeps state finite and recovers cleanly.
        obsA.UpdateParameters(badSetup);
        CHECK(obsA.InContact());
        CHECK(std::isfinite(obsA.Displacement()) && std::isfinite(obsA.Echo()) && std::isfinite(obsA.LastTouchSeconds()));
        obsA.UpdateParameters(updated);
        const double dvAfterRecover = obsA.Step(0.5);
        CHECK(std::isfinite(dvAfterRecover) && dvAfterRecover <= 0.0);
    }
}

} // namespace

void CheckSavOscillatorAndModalSystem()
{
    // 1. Exact discrete Hamiltonian conservation in lossless, unforced, unregulated Duffing + contact mode.
    {
        physics::SavNonlinearOscillator osc;
        physics::SavOscillatorParams p {};
        p.mass = 0.002;
        p.frequencyHz = 220.0;
        p.damping = 0.0;
        p.cubicStiffness = 2.0e8;
        p.contactStiffness = 5.0e6;
        p.contactGap = 0.0004;
        p.contactExponent = 2.0;
        p.shiftEnergy = 1.0e-5;
        p.driftRegRate = 0.0;
        osc.SetParameters(p); // pre-Prepare safety
        osc.Prepare(48000.0);
        CHECK(osc.IsSilent());

        osc.Excite(1.8);
        CHECK(!osc.IsSilent());
        const double e0 = osc.Energy();
        double maxDriftErr = 0.0;
        for (int n = 0; n < 48000; ++n)
        {
            const double q = osc.Step(0.0);
            CHECK(std::isfinite(q));
            const double de = std::fabs(osc.Energy() - e0);
            if (de > maxDriftErr)
                maxDriftErr = de;
        }
        CHECK(maxDriftErr < 1.0e-10);
    }

    // 2. Power-balanced drift regulation keeps psi close to sqrt(2*(V+C0)) across repeated strikes.
    {
        physics::SavNonlinearOscillator osc;
        osc.Prepare(48000.0);
        physics::SavOscillatorParams p {};
        p.frequencyHz = 330.0;
        p.damping = 45.0;
        p.cubicStiffness = 5.0e8;
        p.driftRegRate = 80.0;
        osc.SetParameters(p);

        for (int strike = 0; strike < 20; ++strike)
        {
            osc.Excite(1.2);
            for (int n = 0; n < 2400; ++n)
                (void)osc.Step(0.0);
        }
        const double psiErr = std::fabs(osc.Auxiliary() - osc.ExactAuxiliary());
        CHECK(psiErr < 1.0e-4);

        // Drain to silence and verify IsSilent() re-entry + Reset() parity.
        for (int n = 0; n < 96000; ++n)
            (void)osc.Step(0.0);
        CHECK(osc.IsSilent());

        osc.Step(std::numeric_limits<double>::quiet_NaN());
        CHECK(std::isfinite(osc.Displacement()) && std::isfinite(osc.Velocity()));
    }

    // 3. SavModalSystem<8>: lossless conservation, Sherman-Morrison accuracy, and damped silence.
    {
        physics::SavModalSystem<8> modal;
        modal.Prepare(48000.0, 4u);
        const double freqs[4] { 220.0, 606.0, 1190.0, 1980.0 };
        const double shapes[4] { 1.0, -0.7, 0.45, -0.25 };
        for (std::size_t k = 0; k < 4; ++k)
            modal.SetMode(k, freqs[k], 0.0, 0.001, shapes[k]);
        modal.SetNonlinearPotential(1.0e7, 2.0e6, 0.0005, 2.0, 1.0e-5, 0.0);
        modal.StrikeContact(0.003);
        const double e0 = modal.Energy();
        double maxE = 0.0;
        for (int n = 0; n < 12000; ++n)
        {
            const double u = modal.Step();
            CHECK(std::isfinite(u));
            maxE = std::max(maxE, std::fabs(modal.Energy() - e0));
        }
        CHECK(maxE < 1.0e-10);

        // Damped mode decays cleanly to IsSilent().
        for (std::size_t k = 0; k < 4; ++k)
            modal.SetMode(k, freqs[k], 80.0, 0.001, shapes[k]);
        for (int n = 0; n < 48000; ++n)
            (void)modal.Step();
        CHECK(modal.IsSilent());
    }
}

int main()
{
    CheckAlignment();
    CheckMalletContact();
    CheckStulovUnisonContact();
    CheckUnilateralFretObstacle();
    CheckSavOscillatorAndModalSystem();
    return protocodus::dsp::testing::Finish("ProtocodusDSP.Physics");
}
