#pragma once

#include "ProtocodusDSP/Circuits/LinearCircuit.h"
#include "ProtocodusDSP/Circuits/StateSpaceCircuit.h"
#include "ProtocodusDSP/Filters/OnePole.h"
#include "ProtocodusDSP/Math/Builtins.h"

#include <array>
#include <cstddef>

namespace protocodus::dsp::circuits {

// -----------------------------------------------------------------------------
// Passive magnetic pickup + pot + cable state-space network
// -----------------------------------------------------------------------------
// Unified impedance-scaled (Z0 = sqrt(L / C)) ramp-invariant state-space solver
// for passive 1..3-coil guitar and bass wiring topologies, unifying Electry's
// StratCircuit/TeleCoils and Basstra's BassCircuit.
//
// Each pickup coil is modelled as its induced EMF in series with DC winding
// resistance R and inductance L, with winding capacitance C and parallel
// eddy-current/core loss resistance R_eddy across the coil terminals.
//
// Coil currents are carried scaled by the coil's characteristic impedance
// Z0 = sqrt(L / C) so every state variable has units of Volts; unscaled, the
// continuous-time matrix spans ~10 decades and Padé-13 squarings lose ~6
// digits of accuracy.

struct CoilSpec
{
    double ohms = 5950.0;       // DC winding resistance R (Ohm)
    double henries = 2.47;      // coil inductance L (H)
    double farads = 100.0e-12;  // winding capacitance C (F)
    double eddyOhms = 1.0e6;    // parallel eddy/core loss resistance (Ohm)

    bool Valid() const noexcept
    {
        return math::IsFinite(ohms) && ohms > 0.0
            && math::IsFinite(henries) && henries > 0.0
            && math::IsFinite(farads) && farads > 0.0
            && math::IsFinite(eddyOhms) && eddyOhms > 0.0;
    }

    double CharacteristicImpedance() const noexcept
    {
        return Valid() ? math::Sqrt(henries / farads) : 1.0;
    }
};

// Published / reported reference coil specifications (preserved from Electry & Basstra).
// [spec] Fender Pure Vintage '57 Stratocaster (0992385000): 5.95 kOhm, 2.47 H;
// [reported] 100 pF winding C (Lemme 80-200 pF, 10.1 kHz unloaded);
// [reported] 1.0 MOhm parallel eddy loss (Zollner 5.15, Strat-72).
inline constexpr CoilSpec kVintageSingleCoilSpec { 5950.0, 2.47, 100.0e-12, 1.0e6 };

// [spec] Fender Pure Vintage '52 Telecaster neck (0992119000): 7.2 kOhm, 2.4 H;
// [reported] 150 pF & 320 kOhm under 0.5 mm nickel-silver cover (Zollner 5.15).
inline constexpr CoilSpec kCoveredSingleCoilNeckSpec { 7200.0, 2.4, 150.0e-12, 320.0e3 };

// [spec] Fender Pure Vintage '52 Telecaster bridge (0992119000): 6.6 kOhm, 3.8 H;
// [estimate] 120 pF (Lemme 80-200 pF); [reported] 340 kOhm on steel base plate (Zollner 5.1).
inline constexpr CoilSpec kSteelPlateSingleCoilBridgeSpec { 6600.0, 3.8, 120.0e-12, 340.0e3 };

// [spec] Fender Pure Vintage '62 Precision split coil (0992046000): 10.5 kOhm, 5.9 H;
// [sibling] 40 pF from two UIUC Jazz halves in series (Errede); [estimate] 380 kOhm eddy loss.
inline constexpr CoilSpec kSplitCoilBassSpec { 10500.0, 5.9, 40.0e-12, 380.0e3 };

// [spec] Fender Pure Vintage '62 Jazz Bass neck/bridge (0992123000): 7.25/7.5 kOhm, 3.2/3.35 H;
// [reported] UIUC Physics 406 (Errede): 86/76 pF, 0.85/0.91 MOhm parallel eddy loss.
inline constexpr CoilSpec kDualCoilBassNeckSpec { 7250.0, 3.2, 86.0e-12, 0.85e6 };
inline constexpr CoilSpec kDualCoilBassBridgeSpec { 7500.0, 3.35, 76.0e-12, 0.91e6 };

struct PickupNetworkLoad
{
    double potOhms = 250.0e3;       // [spec] standard 250 kOhm audio-taper Volume/Tone pots
    double toneFarads = 0.1e-6;     // [spec] vintage tone capacitor (0.1 uF / 0.05 uF / 0.047 uF)
    double cableFarads = 650.0e-12; // [estimate] ~6.5 m guitar cable at ~100 pF/m (Lemme 300-1000 pF)
    double ampInputOhms = 1.0e6;    // [spec] standard 1 MOhm guitar/bass amp input
    double contactOhms = 1.0;       // numerical convention: closed switch contact (<= 0.005 dB vs ideal 0 Ohm)
    double potEndOhms = 1.0;        // numerical convention: pot end-stop resistance (~-108 dB at Volume 0)
    Taper volumeTaper = Taper::Audio;
    Taper toneTaper = Taper::Audio;

    bool Valid() const noexcept
    {
        return math::IsFinite(potOhms) && potOhms > 0.0
            && math::IsFinite(toneFarads) && toneFarads > 0.0
            && math::IsFinite(cableFarads) && cableFarads > 0.0
            && math::IsFinite(ampInputOhms) && ampInputOhms > 0.0
            && math::IsFinite(contactOhms) && contactOhms > 0.0
            && math::IsFinite(potEndOhms) && potEndOhms > 0.0;
    }
};

// First-order ramp-invariant eddy-current shield filter modelling a thin
// conductive pickup cover (e.g. 0.5 mm nickel-silver over a Tele neck coil,
// where skin depth is ~2.7 mm at 10 kHz). Zollner Fig. 5.10.15 [reported]:
// corner at 13 kHz tracks laser cover-on/off measurements within 0.15 dB RMS.
class CoverEddyFilter
{
public:
    static constexpr double kDefaultCornerHz = 13000.0; // [reported] Zollner Fig. 5.10.15 (Electry TeleCoils)

    void Prepare(double sampleRate, double cornerHz = kDefaultCornerHz) noexcept
    {
        const double fs = (math::IsFinite(sampleRate) && sampleRate > 1.0) ? sampleRate : 48000.0;
        const double fc = (math::IsFinite(cornerHz) && cornerHz > 0.0) ? cornerHz : kDefaultCornerHz;
        filter_.SetCutoff(fc, fs);
        filter_.Reset();
    }

    void Reset() noexcept { filter_.Reset(); }

    double Process(double input) noexcept
    {
        const double x = math::IsFinite(input) ? input : 0.0;
        return filter_.Process(x);
    }

private:
    filters::OnePoleFoh filter_;
};

// Stamp a branch of conductance `g` from algebraic summing node X (whose
// voltage is `sum_j nodeX[j] * x[j]`) into capacitor `capacitance` at state
// index `row`: dV_row/dt += (g / C) * (V_X - V_row).
template <std::size_t StateCount>
inline void FeedFromX(double (&a)[StateCount * StateCount],
                      const double (&nodeX)[StateCount],
                      std::size_t row,
                      double conductance,
                      double capacitance) noexcept
{
    if (conductance <= 0.0 || capacitance <= 0.0)
        return;
    const double invC = conductance / capacitance;
    for (std::size_t j = 0; j < StateCount; ++j)
        a[row * StateCount + j] += invC * nodeX[j];
    a[row * StateCount + row] -= invC;
}

// -----------------------------------------------------------------------------
// SwitchBusPickupNetwork<MaxCoils, MaxTones>
// -----------------------------------------------------------------------------
// General 1..3-coil switched passive bus with 0..2 tone branches, master
// Volume pot, cable capacitance, and amplifier input load.
//
// State layout (StateCount = 2 * MaxCoils + MaxTones + 1):
//   [0 .. MaxCoils-1]                       : Z0-scaled coil currents
//   [MaxCoils .. 2*MaxCoils-1]              : coil terminal voltages
//   [2*MaxCoils .. 2*MaxCoils+MaxTones-1]   : tone capacitor voltages
//   [2*MaxCoils+MaxTones]                   : jack / amplifier input voltage
//
// Covers:
//   - Stratocaster 5-way (MaxCoils=3, MaxTones=2; 9 states)
//   - Telecaster 3-way   (MaxCoils=3, MaxTones=2 or MaxCoils=2, MaxTones=1)
//   - Precision Bass     (MaxCoils=1, MaxTones=1; 4 states)
//
// Disconnected coils continue to track their own 2-state RLC tank in the
// background so mid-note pickup selector switching needs no state mapping.
template <std::size_t MaxCoils = 3, std::size_t MaxTones = 2>
class SwitchBusPickupNetwork
{
public:
    static_assert(MaxCoils >= 1 && MaxCoils <= 4, "MaxCoils must be in [1, 4]");
    static_assert(MaxTones >= 1 && MaxTones <= 3, "MaxTones must be in [1, 3]");

    static constexpr std::size_t kCoilCount = MaxCoils;
    static constexpr std::size_t kToneCount = MaxTones;
    static constexpr std::size_t kStateCount = 2 * MaxCoils + MaxTones + 1;
    static constexpr std::size_t kJackState = 2 * MaxCoils + MaxTones;

    struct Configuration
    {
        std::array<CoilSpec, MaxCoils> coils {};
        std::array<bool, MaxCoils> coilConnected {};
        std::array<double, MaxTones> toneRotation {};
        std::array<bool, MaxTones> toneConnected {};
        double volumeRotation = 1.0;
        PickupNetworkLoad load {};

        Configuration() noexcept
        {
            for (std::size_t k = 0; k < MaxCoils; ++k)
            {
                coils[k] = kVintageSingleCoilSpec;
                coilConnected[k] = (k == 0);
            }
            for (std::size_t t = 0; t < MaxTones; ++t)
            {
                toneRotation[t] = 1.0;
                toneConnected[t] = (t == 0);
            }
        }
    };

    bool Prepare(double sampleRate, const Configuration& config) noexcept
    {
        const double prevRate = sampleRate_;
        const double nextRate = SanitizeRate(sampleRate);
        if (nextRate != prevRate)
            hasCachedBasis_ = false;
        sampleRate_ = nextRate;
        if (!Configure(config))
        {
            sampleRate_ = prevRate;
            return false;
        }
        Reset();
        return true;
    }

    bool Configure(const Configuration& config) noexcept
    {
        if (!config.load.Valid())
            return false;
        for (std::size_t k = 0; k < MaxCoils; ++k)
        {
            if (!config.coils[k].Valid())
                return false;
        }

        const PickupNetworkLoad& load = config.load;
        const double volRot = SanitizeUnit(config.volumeRotation, 1.0);
        const double volFrac = TaperFraction(load.volumeTaper, volRot);

        double coilConductance[MaxCoils] {};
        for (std::size_t k = 0; k < MaxCoils; ++k)
            coilConductance[k] = config.coilConnected[k] ? (1.0 / load.contactOhms) : 0.0;

        double toneConductance[MaxTones] {};
        for (std::size_t t = 0; t < MaxTones; ++t)
        {
            const double tRot = SanitizeUnit(config.toneRotation[t], 1.0);
            const double tFrac = TaperFraction(load.toneTaper, tRot);
            toneConductance[t] = config.toneConnected[t]
                ? (1.0 / (load.contactOhms + tFrac * load.potOhms))
                : 0.0;
        }

        const double topConductance = 1.0 / ((1.0 - volFrac) * load.potOhms + load.potEndOhms);
        const double groundConductance = 1.0 / (volFrac * load.potOhms + load.potEndOhms) + 1.0 / load.ampInputOhms;

        double total = topConductance;
        for (std::size_t k = 0; k < MaxCoils; ++k)
            total += coilConductance[k];
        for (std::size_t t = 0; t < MaxTones; ++t)
            total += toneConductance[t];

        // Algebraic node X voltage as conductance weights over the state vector.
        double nodeX[kStateCount] {};
        for (std::size_t k = 0; k < MaxCoils; ++k)
            nodeX[MaxCoils + k] = coilConductance[k] / total;
        for (std::size_t t = 0; t < MaxTones; ++t)
            nodeX[2 * MaxCoils + t] = toneConductance[t] / total;
        nodeX[kJackState] = topConductance / total;

        double a[kStateCount * kStateCount] {};
        double b[kStateCount * MaxCoils] {};

        for (std::size_t k = 0; k < MaxCoils; ++k)
        {
            const CoilSpec& coil = config.coils[k];
            const double z0 = coil.CharacteristicImpedance();
            const std::size_t iRow = k;
            const std::size_t vRow = MaxCoils + k;

            a[iRow * kStateCount + iRow] = -coil.ohms / coil.henries;
            a[iRow * kStateCount + vRow] = -z0 / coil.henries;
            a[vRow * kStateCount + iRow] = 1.0 / (z0 * coil.farads);
            a[vRow * kStateCount + vRow] -= 1.0 / (coil.eddyOhms * coil.farads);
            FeedFromX(a, nodeX, vRow, coilConductance[k], coil.farads);

            b[iRow * MaxCoils + k] = z0 / coil.henries;
        }

        for (std::size_t t = 0; t < MaxTones; ++t)
            FeedFromX(a, nodeX, 2 * MaxCoils + t, toneConductance[t], load.toneFarads);

        FeedFromX(a, nodeX, kJackState, topConductance, load.cableFarads);
        a[kJackState * kStateCount + kJackState] -= groundConductance / load.cableFarads;

        if (!solver_.Discretize(sampleRate_, a, b, kStateCount, MaxCoils, 1))
            return false;

        double c[kStateCount] {};
        c[kJackState] = 1.0;
        solver_.SetOutputMatrices(c, nullptr);

        std::array<std::size_t, kStateCount> activeStates {};
        std::size_t activeStateCount = 0;
        std::array<std::size_t, MaxCoils> activeInputs {};
        std::size_t activeInputCount = 0;

        for (std::size_t k = 0; k < MaxCoils; ++k)
        {
            connectedCoil_[k] = config.coilConnected[k];
            const double w = math::Sqrt(config.coils[k].farads / load.cableFarads);
            energyWeights_[k] = w;
            energyWeights_[MaxCoils + k] = w;
            if (config.coilConnected[k])
            {
                activeInputs[activeInputCount++] = k;
                activeStates[activeStateCount++] = k;
                activeStates[activeStateCount++] = MaxCoils + k;
            }
        }
        const double wTone = math::Sqrt(load.toneFarads / load.cableFarads);
        for (std::size_t t = 0; t < MaxTones; ++t)
        {
            connectedTone_[t] = config.toneConnected[t];
            energyWeights_[2 * MaxCoils + t] = wTone;
            if (config.toneConnected[t])
                activeStates[activeStateCount++] = 2 * MaxCoils + t;
        }
        energyWeights_[kJackState] = 1.0;
        activeStates[activeStateCount++] = kJackState;
        if (!solver_.SetActiveSubspace(activeStates.data(), activeStateCount, activeInputs.data(), activeInputCount))
            return false;
        for (std::size_t t = 0; t < MaxTones; ++t)
            solver_.SetIdleIgnored(2 * MaxCoils + t, !config.toneConnected[t]);
        if (contractiveBalanced_)
            (void)ApplyContractiveBalance();
        else
            balanceReport_ = math::ContractiveBalanceReport {};
        prepared_ = true;
        return true;
    }

    // Opt-in setup-time Crouzeix / Lyapunov contractive balancing.
    // Balances the active connected subspace and each decoupled 2x2 disconnected
    // coil block separately (leaving inactive tone caps at identity), so
    // mid-note selector switching and disconnected-coil tracking stay exact
    // and click-free.
    bool SetContractiveBalanced(bool enabled) noexcept
    {
        contractiveBalanced_ = enabled;
        if (!prepared_)
            return true;
        if (enabled)
            return ApplyContractiveBalance();
        balanceReport_ = math::ContractiveBalanceReport {};
        return solver_.UnbalanceContractive();
    }

    bool BalanceContractive(math::ContractiveBalanceReport* report = nullptr) noexcept
    {
        contractiveBalanced_ = true;
        if (!prepared_)
        {
            if (report != nullptr)
                *report = math::ContractiveBalanceReport {};
            return true;
        }
        const bool ok = ApplyContractiveBalance();
        if (report != nullptr)
            *report = balanceReport_;
        return ok;
    }

    bool IsContractiveBalanced() const noexcept
    {
        return contractiveBalanced_ && solver_.IsContractiveBalanced();
    }

    const math::ContractiveBalanceReport& ContractiveReport() const noexcept { return balanceReport_; }
    const StateSpaceCircuit<kStateCount, MaxCoils, 1>& Solver() const noexcept { return solver_; }

    // O(1) audio-thread-safe reset.
    void Reset() noexcept
    {
        solver_.Reset();
        lastInput_.fill(0.0);
    }

    // Process one sample of per-coil induced EMF voltages; returns jack voltage.
    double Process(const double coilEmf[MaxCoils]) noexcept
    {
        if (!prepared_)
            return 0.0;

        double input[MaxCoils] {};
        bool anyNonZero = false;
        for (std::size_t k = 0; k < MaxCoils; ++k)
        {
            const double v = (coilEmf != nullptr && math::IsFinite(coilEmf[k])) ? coilEmf[k] : 0.0;
            input[k] = v;
            if (v != 0.0)
                anyNonZero = true;
        }

        if (solver_.IsIdle() && !anyNonZero)
            return 0.0;

        // Disconnected coils continue tracking their own 2-state RLC tank so
        // mid-note selector switching stays click-free with zero state mapping.
        for (std::size_t k = 0; k < MaxCoils; ++k)
        {
            if (connectedCoil_[k])
                continue;
            const std::size_t r0 = k;
            const std::size_t r1 = MaxCoils + k;
            const double s0 = solver_.State(r0);
            const double s1 = solver_.State(r1);
            const double u0 = lastInput_[k];
            const double u1 = input[k];
            if (s0 != 0.0 || s1 != 0.0 || u0 != 0.0 || u1 != 0.0)
            {
                const double sum0 = solver_.Phi(r0, r0) * s0
                    + solver_.Phi(r0, r1) * s1
                    + solver_.PreviousInputGain(r0, k) * u0
                    + solver_.CurrentInputGain(r0, k) * u1;
                const double sum1 = solver_.Phi(r1, r0) * s0
                    + solver_.Phi(r1, r1) * s1
                    + solver_.PreviousInputGain(r1, k) * u0
                    + solver_.CurrentInputGain(r1, k) * u1;
                solver_.SetState(r0, math::Abs(sum0) < 1.0e-30 ? 0.0 : sum0);
                solver_.SetState(r1, math::Abs(sum1) < 1.0e-30 ? 0.0 : sum1);
            }
        }

        double out = 0.0;
        solver_.Process(input, &out);
        for (std::size_t k = 0; k < MaxCoils; ++k)
            lastInput_[k] = input[k];
        return out;
    }

    double State(std::size_t index) const noexcept { return solver_.PhysicalState(index); }
    bool IsPrepared() const noexcept { return prepared_; }
    double SampleRate() const noexcept { return sampleRate_; }

private:
    bool ApplyContractiveBalance() noexcept
    {
        if (solver_.IsContractiveBalanced() && !solver_.UnbalanceContractive())
            return false;

        const std::size_t activeCount = solver_.ActiveStateCount();
        if (activeCount == 0 || activeCount > kStateCount)
            return false;

        bool sameTopology = hasCachedBasis_;
        if (sameTopology)
        {
            for (std::size_t k = 0; k < MaxCoils; ++k)
            {
                if (prevCoilConnected_[k] != connectedCoil_[k])
                {
                    sameTopology = false;
                    break;
                }
            }
        }
        if (sameTopology)
        {
            for (std::size_t t = 0; t < MaxTones; ++t)
            {
                if (prevToneConnected_[t] != connectedTone_[t])
                {
                    sameTopology = false;
                    break;
                }
            }
        }

        std::array<double, kStateCount * kStateCount> phiAct {};
        for (std::size_t i = 0; i < activeCount; ++i)
        {
            const std::size_t r = solver_.ActiveRow(i);
            for (std::size_t j = 0; j < activeCount; ++j)
                phiAct[i * activeCount + j] = solver_.Phi(r, solver_.ActiveRow(j));
        }

        std::array<double, kStateCount * kStateCount> sFull {};
        std::array<double, kStateCount * kStateCount> sFullInv {};
        for (std::size_t i = 0; i < kStateCount; ++i)
        {
            sFull[i * kStateCount + i] = 1.0;
            sFullInv[i * kStateCount + i] = 1.0;
        }

        // Handle decoupled 2x2 disconnected-coil blocks (fast norm check / cache reuse / 2x2 basis).
        for (std::size_t k = 0; k < MaxCoils; ++k)
        {
            if (connectedCoil_[k])
                continue;
            const std::size_t r0 = k;
            const std::size_t r1 = MaxCoils + k;
            const double phiCoil[4] = {
                solver_.Phi(r0, r0), solver_.Phi(r0, r1),
                solver_.Phi(r1, r0), solver_.Phi(r1, r1)
            };
            double coilNorm = 0.0;
            if (math::detail::IsContractiveFast<2>(phiCoil, 2, coilNorm))
                continue;

            bool reusedCoil = false;
            double sCoil[4] {};
            double sCoilInv[4] {};
            if (sameTopology)
            {
                sCoil[0] = cachedS_[r0 * kStateCount + r0];
                sCoil[1] = cachedS_[r0 * kStateCount + r1];
                sCoil[2] = cachedS_[r1 * kStateCount + r0];
                sCoil[3] = cachedS_[r1 * kStateCount + r1];
                sCoilInv[0] = cachedSInv_[r0 * kStateCount + r0];
                sCoilInv[1] = cachedSInv_[r0 * kStateCount + r1];
                sCoilInv[2] = cachedSInv_[r1 * kStateCount + r0];
                sCoilInv[3] = cachedSInv_[r1 * kStateCount + r1];
                double phiCoilTilde[4] {};
                double coilTildeNorm = 0.0;
                if (math::ApplyStateSimilarity<2>(phiCoil, nullptr, nullptr, 2, 0, 0,
                                                  sCoil, sCoilInv, phiCoilTilde, nullptr, nullptr)
                    && math::detail::IsContractiveFast<2>(phiCoilTilde, 2, coilTildeNorm))
                {
                    reusedCoil = true;
                }
            }
            if (!reusedCoil && !math::ComputeContractiveBasis<2>(phiCoil, 2, sCoil, sCoilInv, nullptr))
                continue;

            sFull[r0 * kStateCount + r0] = sCoil[0];
            sFull[r0 * kStateCount + r1] = sCoil[1];
            sFull[r1 * kStateCount + r0] = sCoil[2];
            sFull[r1 * kStateCount + r1] = sCoil[3];
            sFullInv[r0 * kStateCount + r0] = sCoilInv[0];
            sFullInv[r0 * kStateCount + r1] = sCoilInv[1];
            sFullInv[r1 * kStateCount + r0] = sCoilInv[2];
            sFullInv[r1 * kStateCount + r1] = sCoilInv[3];
        }

        // Fast path 1: physical active subspace is already contractive -> keep S_act = I.
        double origNormEst = 0.0;
        if (math::detail::IsContractiveFast<kStateCount>(phiAct.data(), activeCount, origNormEst))
        {
            balanceReport_.originalSpectralNorm = origNormEst;
            balanceReport_.balancedSpectralNorm = origNormEst;
            balanceReport_.conditionNumber = 1.0;
            balanceReport_.numericalRadius = 0.0;
            balanceReport_.converged = true;
            if (!sameTopology)
                hasCachedBasis_ = false;
            return solver_.ApplySimilarityTransform(sFull.data(), sFullInv.data());
        }

        // Fast path 2: unchanged topology -> test cached (S, S^{-1}) on Phi_new,
        // and if that misses on a large pot move, test the passive capacitance
        // energy metric D = diag(sqrt(C_i / C_cable)) before full Lyapunov/Jacobi.
        if (sameTopology)
        {
            std::array<double, kStateCount * kStateCount> sActCached {};
            std::array<double, kStateCount * kStateCount> sActInvCached {};
            for (std::size_t i = 0; i < activeCount; ++i)
            {
                const std::size_t r = solver_.ActiveRow(i);
                for (std::size_t j = 0; j < activeCount; ++j)
                {
                    const std::size_t c = solver_.ActiveRow(j);
                    sActCached[i * activeCount + j] = cachedS_[r * kStateCount + c];
                    sActInvCached[i * activeCount + j] = cachedSInv_[r * kStateCount + c];
                }
            }
            std::array<double, kStateCount * kStateCount> phiActTilde {};
            double tildeNorm = 0.0;
            if (math::ApplyStateSimilarity<kStateCount>(
                    phiAct.data(), nullptr, nullptr, activeCount, 0, 0,
                    sActCached.data(), sActInvCached.data(), phiActTilde.data(), nullptr, nullptr)
                && math::detail::IsContractiveFast<kStateCount>(phiActTilde.data(), activeCount, tildeNorm))
            {
                for (std::size_t i = 0; i < activeCount; ++i)
                {
                    const std::size_t r = solver_.ActiveRow(i);
                    for (std::size_t j = 0; j < activeCount; ++j)
                    {
                        const std::size_t c = solver_.ActiveRow(j);
                        sFull[r * kStateCount + c] = sActCached[i * activeCount + j];
                        sFullInv[r * kStateCount + c] = sActInvCached[i * activeCount + j];
                    }
                }
                if (solver_.ApplySimilarityTransform(sFull.data(), sFullInv.data()))
                {
                    balanceReport_.originalSpectralNorm = origNormEst;
                    balanceReport_.balancedSpectralNorm = tildeNorm;
                    balanceReport_.conditionNumber = cachedConditionNumber_;
                    balanceReport_.numericalRadius = cachedNumericalRadius_;
                    balanceReport_.converged = true;
                    return true;
                }
            }

            double minW = 1.0e300;
            double maxW = 0.0;
            for (std::size_t i = 0; i < activeCount; ++i)
            {
                const double wi = energyWeights_[solver_.ActiveRow(i)];
                if (wi < minW)
                    minW = wi;
                if (wi > maxW)
                    maxW = wi;
                for (std::size_t j = 0; j < activeCount; ++j)
                {
                    const double wj = energyWeights_[solver_.ActiveRow(j)];
                    phiActTilde[i * activeCount + j] = (wi / wj) * phiAct[i * activeCount + j];
                }
            }
            if (minW > 0.0
                && math::detail::IsContractiveFast<kStateCount>(phiActTilde.data(), activeCount, tildeNorm))
            {
                for (std::size_t i = 0; i < activeCount; ++i)
                {
                    const std::size_t r = solver_.ActiveRow(i);
                    for (std::size_t j = 0; j < activeCount; ++j)
                    {
                        const std::size_t c = solver_.ActiveRow(j);
                        sFull[r * kStateCount + c] = (i == j) ? energyWeights_[r] : 0.0;
                        sFullInv[r * kStateCount + c] = (i == j) ? (1.0 / energyWeights_[r]) : 0.0;
                    }
                }
                if (solver_.ApplySimilarityTransform(sFull.data(), sFullInv.data()))
                {
                    cachedS_ = sFull;
                    cachedSInv_ = sFullInv;
                    cachedConditionNumber_ = maxW / minW;
                    cachedNumericalRadius_ = 0.0;
                    balanceReport_.originalSpectralNorm = origNormEst;
                    balanceReport_.balancedSpectralNorm = tildeNorm;
                    balanceReport_.conditionNumber = cachedConditionNumber_;
                    balanceReport_.numericalRadius = 0.0;
                    balanceReport_.converged = true;
                    return true;
                }
            }
        }

        // Slow path: topology changed or cached basis did not contract Phi_new.
        std::array<double, kStateCount * kStateCount> sAct {};
        std::array<double, kStateCount * kStateCount> sActInv {};
        if (!math::ComputeContractiveBasis<kStateCount>(phiAct.data(), activeCount,
                                                        sAct.data(), sActInv.data(),
                                                        &balanceReport_))
        {
            return false;
        }
        for (std::size_t i = 0; i < activeCount; ++i)
        {
            const std::size_t r = solver_.ActiveRow(i);
            for (std::size_t j = 0; j < activeCount; ++j)
            {
                const std::size_t c = solver_.ActiveRow(j);
                sFull[r * kStateCount + c] = sAct[i * activeCount + j];
                sFullInv[r * kStateCount + c] = sActInv[i * activeCount + j];
            }
        }

        if (!solver_.ApplySimilarityTransform(sFull.data(), sFullInv.data()))
            return false;

        cachedS_ = sFull;
        cachedSInv_ = sFullInv;
        prevCoilConnected_ = connectedCoil_;
        prevToneConnected_ = connectedTone_;
        cachedConditionNumber_ = balanceReport_.conditionNumber;
        cachedNumericalRadius_ = balanceReport_.numericalRadius;
        hasCachedBasis_ = true;
        return true;
    }

    static double SanitizeRate(double rate) noexcept
    {
        if (!math::IsFinite(rate) || rate <= 0.0)
            return 48000.0;
        return math::Clamp(rate, 8000.0, 1536000.0);
    }

    static double SanitizeUnit(double v, double fallback) noexcept
    {
        return math::IsFinite(v) ? math::Clamp(v, 0.0, 1.0) : fallback;
    }

    double sampleRate_ = 48000.0;
    bool prepared_ = false;
    bool contractiveBalanced_ = false;
    bool hasCachedBasis_ = false;
    double cachedConditionNumber_ = 1.0;
    double cachedNumericalRadius_ = 0.0;
    math::ContractiveBalanceReport balanceReport_ {};
    StateSpaceCircuit<kStateCount, MaxCoils, 1> solver_;
    std::array<double, MaxCoils> lastInput_ {};
    std::array<bool, MaxCoils> connectedCoil_ {};
    std::array<bool, MaxTones> connectedTone_ {};
    std::array<bool, MaxCoils> prevCoilConnected_ {};
    std::array<bool, MaxTones> prevToneConnected_ {};
    std::array<double, kStateCount * kStateCount> cachedS_ {};
    std::array<double, kStateCount * kStateCount> cachedSInv_ {};
    std::array<double, kStateCount> energyWeights_ {};
};

// -----------------------------------------------------------------------------
// DualVolumePickupNetwork
// -----------------------------------------------------------------------------
// Two-coil independent-volume passive network (classic Jazz Bass / dual-volume
// wiring): each coil's hot lead feeds its own Volume pot wiper, the lower track
// runs to ground, and the upper tracks join at the jack with a shared master
// Tone pot/capacitor, cable capacitance, and amplifier input load.
//
// State layout (6 states):
//   0: neck Z0-scaled coil current,   1: neck terminal voltage
//   2: bridge Z0-scaled coil current, 3: bridge terminal voltage
//   4: tone capacitor voltage,        5: jack / amplifier input voltage
class DualVolumePickupNetwork
{
public:
    static constexpr std::size_t kStateCount = 6;
    static constexpr std::size_t kInputCount = 2;

    struct Configuration
    {
        CoilSpec neckCoil = kDualCoilBassNeckSpec;
        CoilSpec bridgeCoil = kDualCoilBassBridgeSpec;
        double neckVolume = 1.0;
        double bridgeVolume = 1.0;
        double toneRotation = 1.0;
        PickupNetworkLoad load {};

        Configuration() noexcept
        {
            load.toneFarads = 0.047e-6;
            load.cableFarads = 680.0e-12;
        }
    };

    bool Prepare(double sampleRate, const Configuration& config) noexcept
    {
        const double prevRate = sampleRate_;
        const double nextRate = (math::IsFinite(sampleRate) && sampleRate > 0.0)
            ? math::Clamp(sampleRate, 8000.0, 1536000.0)
            : 48000.0;
        if (nextRate != prevRate)
            hasCachedBasis_ = false;
        sampleRate_ = nextRate;
        if (!Configure(config))
        {
            sampleRate_ = prevRate;
            return false;
        }
        Reset();
        return true;
    }

    bool Configure(const Configuration& config) noexcept
    {
        if (!config.neckCoil.Valid() || !config.bridgeCoil.Valid() || !config.load.Valid())
            return false;

        const PickupNetworkLoad& load = config.load;
        const double neckVol = TaperFraction(
            load.volumeTaper, math::IsFinite(config.neckVolume) ? math::Clamp(config.neckVolume, 0.0, 1.0) : 1.0);
        const double bridgeVol = TaperFraction(
            load.volumeTaper, math::IsFinite(config.bridgeVolume) ? math::Clamp(config.bridgeVolume, 0.0, 1.0) : 1.0);
        const double toneFrac = TaperFraction(
            load.toneTaper, math::IsFinite(config.toneRotation) ? math::Clamp(config.toneRotation, 0.0, 1.0) : 1.0);

        const double neckTop = 1.0 / ((1.0 - neckVol) * load.potOhms + load.potEndOhms);
        const double bridgeTop = 1.0 / ((1.0 - bridgeVol) * load.potOhms + load.potEndOhms);
        const double neckLow = 1.0 / (neckVol * load.potOhms + load.potEndOhms);
        const double bridgeLow = 1.0 / (bridgeVol * load.potOhms + load.potEndOhms);
        const double toneConductance = 1.0 / (load.contactOhms + toneFrac * load.potOhms);
        const double jackToGround = 1.0 / load.ampInputOhms;

        constexpr std::size_t n = kStateCount;
        double a[n * n] {};
        double b[n * kInputCount] {};

        const auto stampCoil = [&](std::size_t i, std::size_t v, const CoilSpec& coil,
                                   double top, double low, std::size_t inputIndex) noexcept {
            const double z = coil.CharacteristicImpedance();
            a[i * n + i] = -coil.ohms / coil.henries;
            a[i * n + v] = -z / coil.henries;
            a[v * n + i] = 1.0 / (z * coil.farads);
            a[v * n + v] = -(1.0 / coil.eddyOhms + top + low) / coil.farads;
            a[v * n + 5] = top / coil.farads;
            b[i * kInputCount + inputIndex] = z / coil.henries;
            a[5 * n + v] += top / load.cableFarads;
            a[5 * n + 5] -= top / load.cableFarads;
        };

        stampCoil(0, 1, config.neckCoil, neckTop, neckLow, 0);
        stampCoil(2, 3, config.bridgeCoil, bridgeTop, bridgeLow, 1);

        a[4 * n + 4] = -toneConductance / load.toneFarads;
        a[4 * n + 5] = toneConductance / load.toneFarads;
        a[5 * n + 4] += toneConductance / load.cableFarads;
        a[5 * n + 5] -= (toneConductance + jackToGround) / load.cableFarads;

        if (!solver_.Discretize(sampleRate_, a, b, n, kInputCount, 1))
            return false;

        const double c[n] = { 0.0, 0.0, 0.0, 0.0, 0.0, 1.0 };
        solver_.SetOutputMatrices(c, nullptr);
        const double wNeck = math::Sqrt(config.neckCoil.farads / load.cableFarads);
        const double wBridge = math::Sqrt(config.bridgeCoil.farads / load.cableFarads);
        const double wTone = math::Sqrt(load.toneFarads / load.cableFarads);
        energyWeights_ = { wNeck, wNeck, wBridge, wBridge, wTone, 1.0 };
        if (contractiveBalanced_)
            (void)ApplyContractiveBalance();
        else
            balanceReport_ = math::ContractiveBalanceReport {};
        prepared_ = true;
        return true;
    }

    // Opt-in setup-time Crouzeix / Lyapunov contractive balancing (all 6 states active).
    bool SetContractiveBalanced(bool enabled) noexcept
    {
        contractiveBalanced_ = enabled;
        if (!prepared_)
            return true;
        if (enabled)
            return ApplyContractiveBalance();
        balanceReport_ = math::ContractiveBalanceReport {};
        return solver_.UnbalanceContractive();
    }

    bool BalanceContractive(math::ContractiveBalanceReport* report = nullptr) noexcept
    {
        contractiveBalanced_ = true;
        if (!prepared_)
        {
            if (report != nullptr)
                *report = math::ContractiveBalanceReport {};
            return true;
        }
        const bool ok = ApplyContractiveBalance();
        if (report != nullptr)
            *report = balanceReport_;
        return ok;
    }

    bool IsContractiveBalanced() const noexcept
    {
        return contractiveBalanced_ && solver_.IsContractiveBalanced();
    }

    const math::ContractiveBalanceReport& ContractiveReport() const noexcept { return balanceReport_; }
    const StateSpaceCircuit<kStateCount, kInputCount, 1>& Solver() const noexcept { return solver_; }
    double State(std::size_t index) const noexcept { return solver_.PhysicalState(index); }

    // O(1) audio-thread-safe reset.
    void Reset() noexcept { solver_.Reset(); }

    double Process(double neckEmf, double bridgeEmf) noexcept
    {
        if (!prepared_)
            return 0.0;
        const double in[kInputCount] = {
            math::IsFinite(neckEmf) ? neckEmf : 0.0,
            math::IsFinite(bridgeEmf) ? bridgeEmf : 0.0,
        };
        double out = 0.0;
        solver_.Process(in, &out);
        return out;
    }

    bool IsPrepared() const noexcept { return prepared_; }
    double SampleRate() const noexcept { return sampleRate_; }

private:
    bool ApplyContractiveBalance() noexcept
    {
        if (solver_.IsContractiveBalanced() && !solver_.UnbalanceContractive())
            return false;

        std::array<double, kStateCount * kStateCount> phi {};
        for (std::size_t r = 0; r < kStateCount; ++r)
            for (std::size_t c = 0; c < kStateCount; ++c)
                phi[r * kStateCount + c] = solver_.Phi(r, c);

        // Fast path 1: physical Phi is already contractive -> keep S = I.
        double origNormEst = 0.0;
        if (math::detail::IsContractiveFast<kStateCount>(phi.data(), kStateCount, origNormEst))
        {
            std::array<double, kStateCount * kStateCount> id {};
            for (std::size_t i = 0; i < kStateCount; ++i)
                id[i * kStateCount + i] = 1.0;
            balanceReport_.originalSpectralNorm = origNormEst;
            balanceReport_.balancedSpectralNorm = origNormEst;
            balanceReport_.conditionNumber = 1.0;
            balanceReport_.numericalRadius = 0.0;
            balanceReport_.converged = true;
            return solver_.ApplySimilarityTransform(id.data(), id.data());
        }

        // Fast path 2: reuse cached (S, S^{-1}) if ||S_cached * Phi_new * S_cached^{-1}||_2 < 1.0;
        // on pot moves that exit the previous Lyapunov ball, try the passive capacitance
        // energy metric D = diag(sqrt(C_i / C_cable)) before running full Lyapunov/Jacobi.
        if (hasCachedBasis_)
        {
            std::array<double, kStateCount * kStateCount> phiTilde {};
            double tildeNorm = 0.0;
            if (math::ApplyStateSimilarity<kStateCount>(
                    phi.data(), nullptr, nullptr, kStateCount, 0, 0,
                    cachedS_.data(), cachedSInv_.data(), phiTilde.data(), nullptr, nullptr)
                && math::detail::IsContractiveFast<kStateCount>(phiTilde.data(), kStateCount, tildeNorm))
            {
                if (solver_.ApplySimilarityTransform(cachedS_.data(), cachedSInv_.data()))
                {
                    balanceReport_.originalSpectralNorm = origNormEst;
                    balanceReport_.balancedSpectralNorm = tildeNorm;
                    balanceReport_.conditionNumber = cachedConditionNumber_;
                    balanceReport_.numericalRadius = cachedNumericalRadius_;
                    balanceReport_.converged = true;
                    return true;
                }
            }

            double minW = 1.0e300;
            double maxW = 0.0;
            for (std::size_t i = 0; i < kStateCount; ++i)
            {
                const double wi = energyWeights_[i];
                if (wi < minW)
                    minW = wi;
                if (wi > maxW)
                    maxW = wi;
                for (std::size_t j = 0; j < kStateCount; ++j)
                    phiTilde[i * kStateCount + j] = (wi / energyWeights_[j]) * phi[i * kStateCount + j];
            }
            if (minW > 0.0
                && math::detail::IsContractiveFast<kStateCount>(phiTilde.data(), kStateCount, tildeNorm))
            {
                std::array<double, kStateCount * kStateCount> dMat {};
                std::array<double, kStateCount * kStateCount> dInv {};
                for (std::size_t i = 0; i < kStateCount; ++i)
                {
                    dMat[i * kStateCount + i] = energyWeights_[i];
                    dInv[i * kStateCount + i] = 1.0 / energyWeights_[i];
                }
                if (solver_.ApplySimilarityTransform(dMat.data(), dInv.data()))
                {
                    cachedS_ = dMat;
                    cachedSInv_ = dInv;
                    cachedConditionNumber_ = maxW / minW;
                    cachedNumericalRadius_ = 0.0;
                    balanceReport_.originalSpectralNorm = origNormEst;
                    balanceReport_.balancedSpectralNorm = tildeNorm;
                    balanceReport_.conditionNumber = cachedConditionNumber_;
                    balanceReport_.numericalRadius = 0.0;
                    balanceReport_.converged = true;
                    return true;
                }
            }
        }

        // Slow path: compute full contractive basis and cache (S, S^{-1}).
        std::array<double, kStateCount * kStateCount> sNew {};
        std::array<double, kStateCount * kStateCount> sNewInv {};
        if (!math::ComputeContractiveBasis<kStateCount>(phi.data(), kStateCount,
                                                        sNew.data(), sNewInv.data(), &balanceReport_))
        {
            return false;
        }
        if (!solver_.ApplySimilarityTransform(sNew.data(), sNewInv.data()))
            return false;

        cachedS_ = sNew;
        cachedSInv_ = sNewInv;
        cachedConditionNumber_ = balanceReport_.conditionNumber;
        cachedNumericalRadius_ = balanceReport_.numericalRadius;
        hasCachedBasis_ = true;
        return true;
    }

    double sampleRate_ = 48000.0;
    bool prepared_ = false;
    bool contractiveBalanced_ = false;
    bool hasCachedBasis_ = false;
    double cachedConditionNumber_ = 1.0;
    double cachedNumericalRadius_ = 0.0;
    math::ContractiveBalanceReport balanceReport_ {};
    StateSpaceCircuit<kStateCount, kInputCount, 1> solver_;
    std::array<double, kStateCount * kStateCount> cachedS_ {};
    std::array<double, kStateCount * kStateCount> cachedSInv_ {};
    std::array<double, kStateCount> energyWeights_ {};
};

} // namespace protocodus::dsp::circuits
