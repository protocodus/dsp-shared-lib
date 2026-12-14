#pragma once

// Triodes, pentodes and diodes inside a linear circuit, solved every sample.
//
// The linear part is a LinearCircuit, so each node voltage a tube sees is
// an offset (the reactive parts' history and the external inputs) plus a
// fixed matrix D times the tubes' own currents. Each sample Newton's method
// solves x = f(v0 + D x) for the tube currents x, starting from the last
// sample's, with the Jacobian I - f'(v) D; then the circuit advances with
// those currents. Two or three iterations are typical. A circuit whose
// currents meet a large impedance solves for the tubes' voltages instead
// (SolveForVoltages).
//
// A whole amplifier is a chain of such circuits joined at tube grids. The
// circuit that drives a grid holds that grid's current as a load
// (AddTriodeGrid, AddPentodeGrid), so grid conduction into a stopper clips
// implicitly; the driven circuit takes the grid voltage as a voltage input.
// The load needs the driven tube's cathode voltage, which the driven circuit
// supplies one sample late: through a cathode's low impedance against the
// grid path's high one, that lag is stable. The grid's Miller capacitance
// belongs in the driving circuit, as a capacitor to the cathode's AC ground.
//
// The tube and diode models are shared and must outlive the circuit.

#include "ProtocodusDSP/Circuits/LinearCircuit.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Semiconductors/Diode.h"
#include "ProtocodusDSP/Tubes/Pentode.h"
#include "ProtocodusDSP/Tubes/Triode.h"

#include <array>

namespace protocodus::dsp::amps {

// MaxInputs and MaxOutputs count only the circuit's own inputs and outputs;
// room for the devices' currents (two a triode, two or three a pentode, one
// a grid or a diode) and the voltages they sense is added.
template <int MaxNodes, int MaxReactive, int MaxInputs, int MaxOutputs, int MaxCurrents = 2>
class TubeCircuit
{
public:
    static constexpr int kMaxCurrents = MaxCurrents;
    static constexpr int kMaxDevices = MaxCurrents;
    static constexpr int kMaxSensed = (3 * MaxCurrents + 1) / 2;
    static constexpr int kSensedPairs = (kMaxSensed + 1) / 2;
    static constexpr int kCurrentLanes = 2 * ((kMaxCurrents + 1) / 2);
    using Network = circuits::LinearCircuit<MaxNodes, MaxReactive, MaxInputs + kMaxCurrents, MaxOutputs + kMaxSensed>;

    // ---- Describing it (setup time) -------------------------------------

    // Resistors, capacitors, pots, the external inputs and the outputs are
    // added here directly.
    Network& Circuit() noexcept { return network; }

    // A triode between nodes; returns the device's index.
    int AddTriode(const tubes::TriodeModel& model, int grid, int plate, int cathode) noexcept
    {
        Device& device = NewDevice(Kind::Triode);
        device.triode = &model;
        AddCurrent(device, cathode, plate);  // Ip, plate to cathode
        AddCurrent(device, cathode, grid);   // Ig, grid to cathode
        AddSensed(device, grid, cathode);    // Vgk
        AddSensed(device, plate, cathode);   // Vpk
        return deviceCount++;
    }

    // A pentode or beam tetrode. A grid driven by another circuit's voltage
    // input with the cathode grounded can leave its current to the driving
    // circuit (withGrid false): here it would only flow from that source to
    // ground.
    int AddPentode(const tubes::PentodeModel& model, int grid, int plate, int screen, int cathode,
                   bool withGrid = true) noexcept
    {
        Device& device = NewDevice(withGrid ? Kind::Pentode : Kind::PentodeNoGrid);
        device.pentode = &model;
        AddCurrent(device, cathode, plate);  // Ip
        AddCurrent(device, cathode, screen); // Ig2
        if (withGrid)
            AddCurrent(device, cathode, grid); // Ig1
        AddSensed(device, grid, cathode);
        AddSensed(device, plate, cathode);
        AddSensed(device, screen, cathode);
        return deviceCount++;
    }

    // The grid of a tube solved in another circuit, drawing its current from
    // `grid`; that circuit's cathode voltage comes in through SetCathode.
    int AddTriodeGrid(const tubes::TriodeModel& model, int grid) noexcept
    {
        Device& device = NewDevice(Kind::TriodeGrid);
        device.triode = &model;
        AddCurrent(device, 0, grid);
        AddSensed(device, grid, 0);
        return deviceCount++;
    }

    int AddPentodeGrid(const tubes::PentodeModel& model, int grid) noexcept
    {
        Device& device = NewDevice(Kind::PentodeGrid);
        device.pentode = &model;
        AddCurrent(device, 0, grid);
        AddSensed(device, grid, 0);
        return deviceCount++;
    }

    // A diode conducting from anode to cathode.
    int AddDiode(const semiconductors::DiodeModel& model, int anode, int cathode) noexcept
    {
        Device& device = NewDevice(Kind::Diode);
        device.diode = &model;
        AddCurrent(device, cathode, anode);
        AddSensed(device, anode, cathode);
        return deviceCount++;
    }

    // Solve each sample for the tubes' voltages, v = v0 + D f(v), rather
    // than their currents. Where a current meets a large impedance, such as
    // an output transformer's primary, a small error in the current is a
    // large one in a voltage: each sample's start on the currents lands on
    // the wrong side of a tube's cutoff, and the line search halves step
    // after step. A Hot Rod Deluxe's power amp took 4.5 to 5.5 Jacobians and
    // 9 to 12 evaluations a sample on its currents and takes 2.3 and 2.7 on
    // its voltages, and it lands nearer a solve run to convergence (rig at
    // 96 kHz, ten seconds of Strat strums through each channel: within -60
    // to -86 dB of it, where the currents came within -54 to -67 dB). The
    // preamps' small stages take two iterations on their currents and are
    // cheaper as they are. A sample the voltages do not settle in
    // kVoltageIterations is solved for its currents as before.
    void SolveForVoltages() noexcept { forVoltages = true; }

    // Discretises at the rate and settles at the operating point the
    // external inputs set now.
    void Prepare(double sampleRate) noexcept
    {
        network.Prepare(sampleRate);
        Settle();
    }

    // ---- Running it -----------------------------------------------------

    void SetInput(int input, double value) noexcept
    {
        u[input] = math::IsFinite(value) ? math::Clamp(value, -kMaxInputVolts, kMaxInputVolts) : 0.0;
    }
    void SetCathode(int device, double volts) noexcept
    {
        devices[device].cathode = math::IsFinite(volts) ? math::Clamp(volts, -kMaxInputVolts, kMaxInputVolts) : 0.0;
    }

    // After a pot or resistor change on Circuit(); cheap when nothing changed.
    void Update() noexcept { network.Update(); }

    // Marks the end of per-sample runtime outputs; outputs added later are evaluated lazily on Output().
    void MarkRuntimeOutputs() noexcept { readyOutputs = network.Outputs(); }

    void Process() noexcept
    {
        if (readyOutputs >= 0)
            network.ReadyFirst(readyOutputs);
        else
            network.Ready();
        if (network.Version() != version)
            Refresh();
        // v = base + D x, where base holds everything but the tube currents.
        double baseMag = 0.0;
        for (int s = 0; s < sensedCount; ++s)
        {
            double sum = network.Offset(sensed[s]);
            for (int e = 0; e < externalCount; ++e)
                sum += network.D(sensed[s], external[e]) * u[external[e]];
            base[s] = sum;
            baseMag += math::Abs(sum);
        }
        if (!math::IsFinite(baseMag) || baseMag >= kMaxStateMagnitude)
        {
            RecoverFromNonFinite();
            return;
        }
        if (forVoltages)
            ProcessForVoltages();
        else
        {
            // Start from the straight line through the last two samples' currents.
            for (int k = 0; k < currentCount; ++k)
            {
                const double last = x[k];
                x[k] = 2.0 * last - before[k];
                before[k] = last;
            }
            Solve(kSampleIterations, true);
        }
        double stateMag = 0.0;
        for (int k = 0; k < currentCount; ++k)
        {
            const double cur = x[k];
            u[currentInput[k]] = cur;
            stateMag += math::Abs(cur);
        }
        for (int s = 0; s < sensedCount; ++s)
            stateMag += math::Abs(voltage[s]);
        if (!math::IsFinite(stateMag) || stateMag >= kMaxStateMagnitude)
        {
            RecoverFromNonFinite();
            return;
        }
        if (readyOutputs >= 0)
            prevState = network.SaveState();
        network.Advance(u.data());
    }

    // An output added on Circuit(), for this sample (after Process).
    double Output(int output) const noexcept
    {
        if (readyOutputs >= 0 && output >= readyOutputs)
            return network.OutputFrom(output, u.data(), prevState);
        return network.Output(output, u.data());
    }

    // A device's k-th current (Ip, Ig or Ip, Ig2, Ig1, or a grid load's Ig).
    double Current(int device, int k) const noexcept { return x[devices[device].firstCurrent + k]; }

    // The voltage across a device's k-th sensed pair (Vgk, Vpk, Vg2k), this sample.
    double Sensed(int device, int k) const noexcept { return voltage[devices[device].firstSensed + k]; }

    // The small-signal gain from an external input to an output at the last
    // sample's operating point, through the tubes: for a Miller capacitance.
    // Call it after Process.
    double IncrementalGain(int input, int output) noexcept
    {
        Linearise();
        Jacobian();
        Factor();
        // dx/du = J^-1 f'(v) dv/du, with dv/du the input's column of D.
        std::array<double, kMaxCurrents> rhs {};
        for (int k = 0; k < currentCount; ++k)
        {
            double sum = 0.0;
            for (int s = 0; s < sensedCount; ++s)
                sum += slope[k][s] * network.D(sensed[s], input);
            rhs[k] = sum;
        }
        Substitute(rhs);
        double g = network.D(output, input);
        for (int k = 0; k < currentCount; ++k)
            g += network.D(output, currentInput[k]) * rhs[k];
        return g;
    }

    struct IdleState
    {
        typename Network::State networkState {};
        std::array<double, MaxInputs + kMaxCurrents> u {};
        std::array<double, kMaxCurrents> x {};
        std::array<double, kMaxSensed> voltage {};
    };

    IdleState SaveIdle() const noexcept
    {
        IdleState s;
        s.networkState = network.SaveState();
        s.u = u;
        s.x = x;
        for (int i = 0; i < kMaxSensed; ++i)
            s.voltage[i] = voltage[i];
        return s;
    }

    void RestoreIdle(const IdleState& s) noexcept
    {
        network.RestoreState(s.networkState);
        if (readyOutputs >= 0)
            prevState = s.networkState;
        u = s.u;
        x = s.x;
        before = s.x;
        for (int i = 0; i < kMaxSensed; ++i)
            voltage[i] = s.voltage[i];
        started = false;
        factored = false;
    }

    // The operating point for the external inputs as they are: the tube
    // currents that the circuit's steady state (capacitors open, inductors
    // shorted) agrees with, then the reactive parts' history to match.
    void Settle() noexcept
    {
        network.SteadyGains(steady);
        for (int s = 0; s < sensedCount; ++s)
        {
            double sum = 0.0;
            for (int i = 0; i < network.Inputs(); ++i)
                if (!isCurrent[i])
                    sum += steady[sensed[s]][i] * u[i];
            base[s] = sum;
            for (int k = 0; k < currentCount; ++k)
                SetGain(s, k, steady[sensed[s]][currentInput[k]]);
        }
        Reach();
        x.fill(0.0);
        Solve(kSettleIterations, false);
        before = x;
        for (int k = 0; k < currentCount; ++k)
            u[currentInput[k]] = x[k];
        network.Settle(u.data());
        if (readyOutputs >= 0)
            prevState = network.SaveState();
        version = -1;
        started = false;
        factored = false;
        settledIdle = SaveIdle();
        hasSettledIdle = true;
    }

private:
    enum class Kind
    {
        Triode,
        Pentode,
        PentodeNoGrid,
        TriodeGrid,
        PentodeGrid,
        Diode,
    };

    struct Device
    {
        Kind kind = Kind::Triode;
        const tubes::TriodeModel* triode = nullptr;
        const tubes::PentodeModel* pentode = nullptr;
        const semiconductors::DiodeModel* diode = nullptr;
        int firstCurrent = 0, currents = 0;
        int firstSensed = 0, sensedPairs = 0;
        double cathode = 0.0; // a grid load's cathode, from its own circuit
    };

    // A sample stopped short of converging leaves its error in the
    // circuit's history, and the next sample starts from it. Where a power
    // amp clips into its flyback diodes, one tube's plate flying to twice
    // the supply while the other's diode takes a quarter of an amp, a few
    // samples a cycle need 20 to 100 iterations; a Hot Rod Deluxe's drive
    // channel at 96 kHz, a steady 1234.5 Hz note at 0.5 V and master at 2,
    // a sample in 27 needs more than 12. Capped at 12, those errors fed back
    // through the output transformer and the speaker into a 40-70 Hz rumble
    // louder than the note; at 30 it was 30 dB under the note, at 50 and
    // 100 it was gone (only the aliasing, at multiples of 290 Hz, 35 dB
    // under). The mean cost does not grow: a converged sample hands the
    // next a better start (plucked chords at 0.5 and 1 V through every
    // channel, 17 to 35% of a core for the power amp at either cap, on the
    // development machine).
    static constexpr int kSampleIterations = 100;
    static constexpr int kSettleIterations = 200;

    // After the circuit is discretised anew: which inputs are external, and
    // D between the tubes' currents and their voltages.
    void Refresh() noexcept
    {
        version = network.Version();
        factored = false; // the factors were of the last D
        externalCount = 0;
        for (int i = 0; i < network.Inputs(); ++i)
            if (!isCurrent[i])
                external[externalCount++] = i;
        for (int s = 0; s < sensedCount; ++s)
            for (int k = 0; k < currentCount; ++k)
                SetGain(s, k, network.D(sensed[s], currentInput[k]));
        Reach();
    }

    // D between the currents and the sensed voltages is kept twice: in pairs
    // of sensed rows for Linearise's product, and a row each, padded to whole
    // pairs, for the Jacobian's rows.
    void SetGain(int s, int k, double value) noexcept
    {
        gain(s, k) = value;
        gainRows[s][k] = value;
    }

    // The most volts a unit of any current makes at each sensed pair.
    void Reach() noexcept
    {
        for (int s = 0; s < sensedCount; ++s)
        {
            reach[s] = 0.0;
            for (int k = 0; k < currentCount; ++k)
                reach[s] = math::Max(reach[s], math::Abs(gain(s, k)));
        }
    }

    Device& NewDevice(Kind kind) noexcept
    {
        Device& device = devices[deviceCount];
        device = {};
        device.kind = kind;
        device.firstCurrent = currentCount;
        device.firstSensed = sensedCount;
        return device;
    }

    void AddCurrent(Device& device, int into, int from) noexcept
    {
        const int input = network.AddCurrentInput(into, from);
        isCurrent[input] = true;
        owner[currentCount] = deviceCount;
        currentInput[currentCount++] = input;
        ++device.currents;
    }

    void AddSensed(Device& device, int plus, int minus) noexcept
    {
        sensed[sensedCount++] = network.AddVoltageOutput(plus, minus);
        ++device.sensedPairs;
    }

    // The currents each device draws at `voltage`, into model, and their
    // slopes into slope[current][sensed]. A slope a device's kind never
    // writes (a triode's grid current by its plate voltage, say) keeps the
    // zero it was built with.
    void Evaluate() noexcept
    {
        for (int n = 0; n < deviceCount; ++n)
        {
            const Device& device = devices[n];
            const int c = device.firstCurrent, s = device.firstSensed;
            if constexpr (kMaxCurrents >= 4)
            {
                if ((device.kind == Kind::Pentode || device.kind == Kind::PentodeNoGrid)
                    && n + 1 < deviceCount && devices[n + 1].kind == device.kind
                    && device.pentode == devices[n + 1].pentode)
                {
                    const Device& next = devices[n + 1];
                    const int cn = next.firstCurrent, sn = next.firstSensed;
                    const auto t = device.pentode->EvaluatePair(math::Double2::Of(voltage[s], voltage[sn]),
                                                                math::Double2::Of(voltage[s + 1], voltage[sn + 1]),
                                                                math::Double2::Of(voltage[s + 2], voltage[sn + 2]));
                    model[c] = t.plate[0];
                    model[cn] = t.plate[1];
                    model[c + 1] = t.screen[0];
                    model[cn + 1] = t.screen[1];
                    slope[c][s] = t.plateByGrid[0];
                    slope[cn][sn] = t.plateByGrid[1];
                    slope[c][s + 1] = t.plateByPlate[0];
                    slope[cn][sn + 1] = t.plateByPlate[1];
                    slope[c][s + 2] = t.plateByScreen[0];
                    slope[cn][sn + 2] = t.plateByScreen[1];
                    slope[c + 1][s] = t.screenByGrid[0];
                    slope[cn + 1][sn] = t.screenByGrid[1];
                    slope[c + 1][s + 2] = t.screenByScreen[0];
                    slope[cn + 1][sn + 2] = t.screenByScreen[1];
                    if (device.kind == Kind::Pentode)
                    {
                        model[c + 2] = t.grid[0];
                        model[cn + 2] = t.grid[1];
                        slope[c + 2][s] = t.gridByGrid[0];
                        slope[cn + 2][sn] = t.gridByGrid[1];
                    }
                    ++n;
                    continue;
                }
            }
            switch (device.kind)
            {
            case Kind::Triode:
            {
                const auto t = device.triode->Evaluate(voltage[s], voltage[s + 1]);
                model[c] = t.plate;
                model[c + 1] = t.grid;
                slope[c][s] = t.plateByGrid;
                slope[c][s + 1] = t.plateByPlate;
                slope[c + 1][s] = t.gridByGrid;
                break;
            }
            case Kind::Pentode:
            case Kind::PentodeNoGrid:
            {
                const auto t = device.pentode->Evaluate(voltage[s], voltage[s + 1], voltage[s + 2]);
                model[c] = t.plate;
                model[c + 1] = t.screen;
                slope[c][s] = t.plateByGrid;
                slope[c][s + 1] = t.plateByPlate;
                slope[c][s + 2] = t.plateByScreen;
                slope[c + 1][s] = t.screenByGrid;
                slope[c + 1][s + 2] = t.screenByScreen;
                if (device.kind == Kind::Pentode)
                {
                    model[c + 2] = t.grid;
                    slope[c + 2][s] = t.gridByGrid;
                }
                break;
            }
            case Kind::TriodeGrid:
            {
                const auto t = device.triode->EvaluateGrid(voltage[s] - device.cathode);
                model[c] = t.grid;
                slope[c][s] = t.gridByGrid;
                break;
            }
            case Kind::PentodeGrid:
            {
                const auto t = device.pentode->Evaluate(voltage[s] - device.cathode, 0.0, 1.0);
                model[c] = t.grid;
                slope[c][s] = t.gridByGrid;
                break;
            }
            case Kind::Diode:
            {
                const auto t = device.diode->Evaluate(voltage[s]);
                model[c] = t.current;
                slope[c][s] = t.slope;
                break;
            }
            }
        }
    }

    // Specialized Linearise for 1- or 2-current circuits (avoids PairedRows loop overhead).
    void LineariseAt1(double x0) noexcept
    {
        if (sensedCount > 0)
        {
            const math::Double2 xv0 = math::Double2::Splat(x0);
            math::Double2 v0 = math::MulAdd(math::Double2::Load(base.data()), gain.Pair(0, 0), xv0);
            v0.Store(voltage.data());
            if (sensedCount > 2)
            {
                math::Double2 v1 = math::MulAdd(math::Double2::Load(base.data() + 2), gain.Pair(1, 0), xv0);
                v1.Store(voltage.data() + 2);
            }
        }
        Evaluate();
    }

    void LineariseAt2(double x0, double x1) noexcept
    {
        if (sensedCount > 0)
        {
            const math::Double2 xv0 = math::Double2::Splat(x0);
            const math::Double2 xv1 = math::Double2::Splat(x1);
            math::Double2 v0 = math::Double2::Load(base.data());
            v0 = math::MulAdd(v0, gain.Pair(0, 0), xv0);
            v0 = math::MulAdd(v0, gain.Pair(0, 1), xv1);
            v0.Store(voltage.data());
            if (sensedCount > 2)
            {
                math::Double2 v1 = math::Double2::Load(base.data() + 2);
                v1 = math::MulAdd(v1, gain.Pair(1, 0), xv0);
                v1 = math::MulAdd(v1, gain.Pair(1, 1), xv1);
                v1.Store(voltage.data() + 2);
            }
        }
        Evaluate();
    }

    template <int K>
    bool BuildJacobianRow2(math::Double2& rowOut) const noexcept
    {
        const Device& device = devices[owner[K]];
        const int first = device.firstSensed, end = first + device.sensedPairs;
        bool firstTerm = true;
        math::Double2 rowVec = math::Double2::Splat(0.0);
        for (int s = first; s < end; ++s)
        {
            const double by = slope[K][s];
            if (math::Abs(by) * reach[s] < kNegligible)
                continue;
            const math::Double2 minus = math::Double2::Splat(-by);
            const math::Double2 dVec = math::Double2::Load(gainRows[s].data());
            if (firstTerm)
            {
                rowVec = minus * dVec;
                rowVec.v[K] += 1.0;
                firstTerm = false;
            }
            else
            {
                rowVec = math::MulAdd(rowVec, minus, dVec);
            }
        }
        rowOut = rowVec;
        return !firstTerm;
    }

    // The voltages at x, and the devices' currents and slopes there.
    void Linearise() noexcept
    {
        if constexpr (kMaxCurrents <= 2)
        {
            if constexpr (kMaxCurrents == 2)
            {
                if (currentCount == 2)
                {
                    LineariseAt2(x[0], x[1]);
                    return;
                }
            }
            if (currentCount == 1)
            {
                LineariseAt1(x[0]);
                return;
            }
            Evaluate();
            return;
        }
        gain.MultiplyAdd(base.data(), x.data(), currentCount, voltage.data(), (sensedCount + 1) / 2);
        Evaluate();
    }

    // The Jacobian J = I - f'(v) D at the slopes Linearise left; a
    // current's slopes are zero but at its own device's voltages. A slope
    // whose entries in J would all be under kNegligible is left out, and a
    // current left with none is passive: its row is the identity's, so its
    // step is its own residual, the elimination skips it and its row is
    // never written. Most of the time every grid that is off and every
    // diode that blocks is passive, a third of a power amp's currents, and
    // the elimination's cost goes with the cube of the rest. The steps move
    // by about a part in 1e12.
    void Jacobian() noexcept
    {
        activeCount = passiveCount = 0;
        if constexpr (kMaxCurrents <= 2)
        {
            if (currentCount >= 1)
            {
                math::Double2 row0 {};
                if (BuildJacobianRow2<0>(row0))
                {
                    row0.Store(jacobian[activeCount].data());
                    active[activeCount++] = 0;
                }
                else
                {
                    passive[passiveCount++] = 0;
                }
            }
            if constexpr (kMaxCurrents == 2)
            {
                if (currentCount == 2)
                {
                    math::Double2 row1 {};
                    if (BuildJacobianRow2<1>(row1))
                    {
                        row1.Store(jacobian[activeCount].data());
                        active[activeCount++] = 1;
                    }
                    else
                    {
                        passive[passiveCount++] = 1;
                    }
                }
            }
            return;
        }
        for (int k = 0; k < currentCount; ++k)
        {
            const Device& device = devices[owner[k]];
            const int first = device.firstSensed, end = first + device.sensedPairs;
            // The first significant slope establishes both the active
            // row and its first term. Do not scan the sensed pairs twice.
            int firstCoupled = first;
            while (firstCoupled < end
                   && !(math::Abs(slope[k][firstCoupled]) * reach[firstCoupled] >= kNegligible))
                ++firstCoupled;
            if (firstCoupled == end)
            {
                passive[passiveCount++] = k;
                continue;
            }
            const int rowIdx = activeCount;
            active[activeCount++] = k;
            double* row = jacobian[rowIdx].data();
            for (int s = firstCoupled; s < end; ++s)
            {
                const double by = slope[k][s];
                if (s != firstCoupled && math::Abs(by) * reach[s] < kNegligible)
                    continue;
                // row - by D, two columns to an instruction.
                const math::Double2 minus = math::Double2::Splat(-by);
                const double* d = gainRows[s].data();
                if (s == firstCoupled)
                {
                    for (int j = 0; j < currentCount; j += 2)
                        (minus * math::Double2::Load(d + j)).Store(row + j);
                    row[k] += 1.0;
                }
                else
                {
                    for (int j = 0; j < currentCount; j += 2)
                        math::MulAdd(math::Double2::Load(row + j), minus, math::Double2::Load(d + j)).Store(row + j);
                }
            }
        }
    }

    template <int FixedN>
    void FactorBlock() noexcept
    {
        const int n = FixedN > 0 ? FixedN : activeCount;
        static constexpr int kBuf = FixedN > 0 ? FixedN : kMaxCurrents;
        static constexpr int kPad = kBuf + (kBuf & 1);
        double m[kBuf][kPad];
        for (int r = 0; r < n; ++r)
        {
            const double* row = jacobian[r].data();
            for (int c = 0; c < n; ++c)
                m[r][c] = row[active[c]];
            if constexpr (FixedN == 0 || (FixedN & 1) != 0)
                if (n & 1)
                    m[r][n] = 0.0;
        }
        for (int col = 0; col < n; ++col)
        {
            int pivot = col;
            double best = math::Abs(m[col][col]);
            for (int r = col + 1; r < n; ++r)
            {
                const double cand = math::Abs(m[r][col]);
                if (cand > best)
                {
                    best = cand;
                    pivot = r;
                }
            }
            pivots[col] = pivot;
            if (pivot != col)
            {
                int k = col;
                for (; k + 2 <= n; k += 2)
                {
                    const auto a = math::Double2::Load(&m[col][k]);
                    math::Double2::Load(&m[pivot][k]).Store(&m[col][k]);
                    a.Store(&m[pivot][k]);
                }
                if (k < n)
                {
                    const double t = m[col][k];
                    m[col][k] = m[pivot][k];
                    m[pivot][k] = t;
                }
            }
            const double inverse = 1.0 / m[col][col];
            invDiag[col] = inverse;
            double* lrow = lu[col].data();
            for (int k = col + 1; k < n; ++k)
                lrow[k] = m[col][k];
            double* lcol = lowerCols[col].data();
            for (int r = col + 1; r < n; ++r)
            {
                const double factor = m[r][col] * inverse;
                lcol[r] = factor;
                const math::Double2 minus = math::Double2::Splat(-factor);
                for (int k = (col + 1) & ~1; k < n; k += 2)
                    math::MulAdd(math::Double2::Load(&m[r][k]), minus, math::Double2::Load(&m[col][k])).Store(&m[r][k]);
            }
        }
    }

    void Factor() noexcept
    {
        if constexpr (kMaxCurrents <= 2)
        {
            if (activeCount == 2)
            {
                double m00 = jacobian[0][0], m01 = jacobian[0][1];
                double m10 = jacobian[1][0], m11 = jacobian[1][1];
                const int piv = math::Abs(m10) > math::Abs(m00) ? 1 : 0;
                pivots[0] = piv;
                if (piv != 0)
                {
                    const double t0 = m00, t1 = m01;
                    m00 = m10;
                    m01 = m11;
                    m10 = t0;
                    m11 = t1;
                }
                const double inv0 = 1.0 / m00;
                const double factor = m10 * inv0;
                m11 -= factor * m01;
                lu[0][1] = m01;
                lowerCols[0][1] = factor;
                invDiag[0] = inv0;
                invDiag[1] = 1.0 / m11;
            }
            else if (activeCount == 1)
            {
                invDiag[0] = 1.0 / jacobian[0][active[0]];
            }
            return;
        }
        switch (activeCount)
        {
        case 0: return;
        case 1:
            invDiag[0] = 1.0 / jacobian[0][active[0]];
            return;
        case 2:
        {
            const int a0 = active[0], a1 = active[1];
            double m00 = jacobian[0][a0], m01 = jacobian[0][a1];
            double m10 = jacobian[1][a0], m11 = jacobian[1][a1];
            const int piv = math::Abs(m10) > math::Abs(m00) ? 1 : 0;
            pivots[0] = piv;
            if (piv != 0)
            {
                const double t0 = m00, t1 = m01;
                m00 = m10;
                m01 = m11;
                m10 = t0;
                m11 = t1;
            }
            const double inv0 = 1.0 / m00;
            const double factor = m10 * inv0;
            m11 -= factor * m01;
            lu[0][1] = m01;
            lowerCols[0][1] = factor;
            invDiag[0] = inv0;
            invDiag[1] = 1.0 / m11;
            return;
        }
        case 3: if constexpr (kMaxCurrents >= 3) { FactorBlock<3>(); return; } break;
        case 4: if constexpr (kMaxCurrents >= 4) { FactorBlock<4>(); return; } break;
        case 5: if constexpr (kMaxCurrents >= 5) { FactorBlock<5>(); return; } break;
        case 6: if constexpr (kMaxCurrents >= 6) { FactorBlock<6>(); return; } break;
        case 7: if constexpr (kMaxCurrents >= 7) { FactorBlock<7>(); return; } break;
        case 8: if constexpr (kMaxCurrents >= 8) { FactorBlock<8>(); return; } break;
        default: break;
        }
        if constexpr (kMaxCurrents > 8)
            FactorBlock<0>();
    }

    template <int FixedN>
    void SubstituteLU(double* b, std::array<double, kMaxCurrents>& rhs) const noexcept
    {
        const int n = FixedN > 0 ? FixedN : activeCount;
        for (int col = 0; col < n; ++col)
        {
            const int pivot = pivots[col];
            if (pivot != col)
            {
                const double t = b[col];
                b[col] = b[pivot];
                b[pivot] = t;
            }
            const double bc = b[col];
            const double* lcol = lowerCols[col].data();
            const math::Double2 bcVec = math::Double2::Splat(bc);
            int r = col + 1;
            for (; r + 2 <= n; r += 2)
                math::MulSub(math::Double2::Load(&b[r]), bcVec, math::Double2::Load(&lcol[r])).Store(&b[r]);
            if (r < n)
                b[r] -= lcol[r] * bc;
        }
        for (int r = n - 1; r >= 0; --r)
        {
            double sum = b[r];
            const double* lrow = lu[r].data();
            for (int k = r + 1; k < n; ++k)
                sum -= lrow[k] * b[k];
            b[r] = sum * invDiag[r];
        }
        for (int r = 0; r < n; ++r)
            rhs[active[r]] = b[r];
    }

    void Substitute(std::array<double, kMaxCurrents>& rhs) const noexcept
    {
        if constexpr (kMaxCurrents <= 2)
        {
            if (activeCount == 2)
            {
                double b0 = rhs[0], b1 = rhs[1];
                if (pivots[0] != 0)
                {
                    const double t = b0;
                    b0 = b1;
                    b1 = t;
                }
                b1 -= lowerCols[0][1] * b0;
                b1 *= invDiag[1];
                b0 = (b0 - lu[0][1] * b1) * invDiag[0];
                rhs[0] = b0;
                rhs[1] = b1;
            }
            else if (activeCount == 1)
            {
                const int a0 = active[0];
                double sum = rhs[a0];
                if (passiveCount > 0)
                {
                    const int p0 = passive[0];
                    sum -= jacobian[0][p0] * rhs[p0];
                }
                rhs[a0] = sum * invDiag[0];
            }
            return;
        }
        const int n = activeCount;
        if (n == 0)
            return;
        if (n == 1)
        {
            const int a0 = active[0];
            const auto& row = jacobian[0];
            double sum = rhs[a0];
            for (int p = 0; p < passiveCount; ++p)
                sum -= row[passive[p]] * rhs[passive[p]];
            rhs[a0] = sum * invDiag[0];
            return;
        }
        if (n == 2)
        {
            const int a0 = active[0], a1 = active[1];
            const auto& r0 = jacobian[0];
            const auto& r1 = jacobian[1];
            double b0 = rhs[a0], b1 = rhs[a1];
            for (int p = 0; p < passiveCount; ++p)
            {
                const int cp = passive[p];
                const double rp = rhs[cp];
                b0 -= r0[cp] * rp;
                b1 -= r1[cp] * rp;
            }
            if (pivots[0] != 0)
            {
                const double t = b0;
                b0 = b1;
                b1 = t;
            }
            b1 -= lowerCols[0][1] * b0;
            b1 *= invDiag[1];
            b0 = (b0 - lu[0][1] * b1) * invDiag[0];
            rhs[a0] = b0;
            rhs[a1] = b1;
            return;
        }
        double b[kMaxCurrents];
        if (passiveCount == 0)
        {
            // Active currents are appended in circuit order.
            for (int r = 0; r < n; ++r)
                b[r] = rhs[r];
        }
        else
        {
            std::array<double, kMaxCurrents> rp;
            for (int p = 0; p < passiveCount; ++p)
                rp[p] = rhs[passive[p]];
            for (int r = 0; r < n; ++r)
            {
                const auto& row = jacobian[r];
                double sum = rhs[active[r]];
                for (int p = 0; p < passiveCount; ++p)
                    sum -= row[passive[p]] * rp[p];
                b[r] = sum;
            }
        }
        switch (n)
        {
        case 3: if constexpr (kMaxCurrents >= 3) { SubstituteLU<3>(b, rhs); return; } break;
        case 4: if constexpr (kMaxCurrents >= 4) { SubstituteLU<4>(b, rhs); return; } break;
        case 5: if constexpr (kMaxCurrents >= 5) { SubstituteLU<5>(b, rhs); return; } break;
        case 6: if constexpr (kMaxCurrents >= 6) { SubstituteLU<6>(b, rhs); return; } break;
        case 7: if constexpr (kMaxCurrents >= 7) { SubstituteLU<7>(b, rhs); return; } break;
        case 8: if constexpr (kMaxCurrents >= 8) { SubstituteLU<8>(b, rhs); return; } break;
        default: break;
        }
        if constexpr (kMaxCurrents > 8)
            SubstituteLU<0>(b, rhs);
    }

    // Newton's method on x = f(base + gain x) from the current x. A step
    // must lower the sum of the residuals' squares by its share of what
    // Newton's method promises (Armijo's rule), else it is halved. Along the
    // Newton direction that sum always falls at first; the largest residual
    // need not, and a search on it stalls where a stiff plate or a diode
    // trades one current's error for another's. A non-finite result keeps
    // the last sample's currents. Per sample a step under a millionth of
    // the currents is taken without checking: Newton's next step would be
    // some 1e-12 of them.
    //
    // After a whole step under kChordStep of the currents, the next step
    // reuses the last factors (the chord method), never twice running: the
    // Jacobian has moved by that step's share of its curvature, so the step
    // misses Newton's by about that share of itself. Most samples end with
    // such a step, and it saves a Jacobian and its elimination: a fifth of
    // a Hot Rod Deluxe's time, which stays as close to a solve run to 1e-13
    // as before (rig at 96 kHz, clean, mid and heavy drive). A chord step
    // that fails Armijo's test is taken again with a fresh Jacobian.
    void SolveOneCurrent(int iterations, bool sample) noexcept
    {
        const auto residual = [&](double c0) noexcept {
            LineariseAt1(c0);
            const double r0 = c0 - model[0];
            worst = math::Max(0.0, math::Abs(r0));
            return r0 * r0;
        };
        double x0 = x[0];
        double squares = residual(x0);
        bool chord = false;
        bool active = false;
        double fInv0 = 0.0;

        for (int n = 0; n < iterations && worst > kTolerance; ++n)
        {
            double step0 = model[0] - x0;
            if (!chord)
            {
                math::Double2 row0 {};
                active = BuildJacobianRow2<0>(row0);
                if (active)
                    fInv0 = 1.0 / row0[0];
            }
            if (active)
                step0 *= fInv0;

            const double start0 = x0;
            const double size = math::Max(0.0, math::Abs(step0));
            const double scale = math::Max(0.0, math::Abs(start0));
            if (sample && size < kTolerance + kQuadraticTolerance * scale)
            {
                x0 += step0;
                break;
            }
            double fraction = 1.0;
            bool accepted = false;
            for (int halving = 0; halving < 30; ++halving, fraction *= 0.5)
            {
                x0 = start0 + fraction * step0;
                const double next = residual(x0);
                if (next <= (1.0 - 2.0 * kArmijo * fraction) * squares || worst <= kTolerance)
                {
                    squares = next;
                    accepted = true;
                    break;
                }
                if (chord)
                    break;
            }
            if (chord && !accepted)
            {
                x0 = start0;
                squares = residual(x0);
                chord = false;
                continue;
            }
            if (size * fraction < kTolerance + kRelativeTolerance * scale)
                break;
            const double chordLim = sample ? kSampleChordStep : kChordStep;
            chord = !chord && sample && fraction == 1.0 && size < chordLim * scale;
        }
        if (!math::IsFinite(x0))
        {
            x = before;
            return;
        }
        x[0] = x0;
    }

    void SolveTwoCurrents(int iterations, bool sample) noexcept
    {
        const auto residual = [&](double c0, double c1) noexcept {
            LineariseAt2(c0, c1);
            const double r0 = c0 - model[0];
            const double r1 = c1 - model[1];
            double sq = r0 * r0;
            sq += r1 * r1;
            const double w = math::Max(0.0, math::Abs(r0));
            worst = math::Max(w, math::Abs(r1));
            return sq;
        };
        double x0 = x[0], x1 = x[1];
        double squares = residual(x0, x1);
        bool chord = false;
        int activeMask = 0, piv = 0;
        double fInv0 = 0.0, fInv1 = 0.0, fFactor = 0.0, fU01 = 0.0;

        for (int n = 0; n < iterations && worst > kTolerance; ++n)
        {
            double step0 = model[0] - x0;
            double step1 = model[1] - x1;
            if (!chord)
            {
                math::Double2 row0 {}, row1 {};
                const bool a0 = BuildJacobianRow2<0>(row0);
                const bool a1 = BuildJacobianRow2<1>(row1);
                if (a0 && a1)
                {
                    activeMask = 3;
                    double m00 = row0[0], m01 = row0[1];
                    double m10 = row1[0], m11 = row1[1];
                    piv = math::Abs(m10) > math::Abs(m00) ? 1 : 0;
                    if (piv != 0)
                    {
                        const double t0 = m00, t1 = m01;
                        m00 = m10;
                        m01 = m11;
                        m10 = t0;
                        m11 = t1;
                    }
                    fInv0 = 1.0 / m00;
                    fFactor = m10 * fInv0;
                    m11 -= fFactor * m01;
                    fU01 = m01;
                    fInv1 = 1.0 / m11;
                }
                else if (a0)
                {
                    activeMask = 1;
                    fInv0 = 1.0 / row0[0];
                    fU01 = row0[1];
                }
                else if (a1)
                {
                    activeMask = 2;
                    fInv0 = 1.0 / row1[1];
                    fU01 = row1[0];
                }
                else
                {
                    activeMask = 0;
                }
            }
            if (activeMask == 3)
            {
                double b0 = step0, b1 = step1;
                if (piv != 0)
                {
                    const double t = b0;
                    b0 = b1;
                    b1 = t;
                }
                b1 -= fFactor * b0;
                b1 *= fInv1;
                b0 = (b0 - fU01 * b1) * fInv0;
                step0 = b0;
                step1 = b1;
            }
            else if (activeMask == 1)
            {
                step0 = (step0 - fU01 * step1) * fInv0;
            }
            else if (activeMask == 2)
            {
                step1 = (step1 - fU01 * step0) * fInv0;
            }

            const double start0 = x0, start1 = x1;
            double size = math::Max(0.0, math::Abs(step0));
            size = math::Max(size, math::Abs(step1));
            double scale = math::Max(0.0, math::Abs(start0));
            scale = math::Max(scale, math::Abs(start1));
            if (sample && size < kTolerance + kQuadraticTolerance * scale)
            {
                x0 += step0;
                x1 += step1;
                break;
            }
            double fraction = 1.0;
            bool accepted = false;
            for (int halving = 0; halving < 30; ++halving, fraction *= 0.5)
            {
                x0 = start0 + fraction * step0;
                x1 = start1 + fraction * step1;
                const double next = residual(x0, x1);
                if (next <= (1.0 - 2.0 * kArmijo * fraction) * squares || worst <= kTolerance)
                {
                    squares = next;
                    accepted = true;
                    break;
                }
                if (chord)
                    break;
            }
            if (chord && !accepted)
            {
                x0 = start0;
                x1 = start1;
                squares = residual(x0, x1);
                chord = false;
                continue;
            }
            if (size * fraction < kTolerance + kRelativeTolerance * scale)
                break;
            const double chordLim = sample ? kSampleChordStep : kChordStep;
            chord = !chord && sample && fraction == 1.0 && size < chordLim * scale;
        }
        if (!math::IsFinite(x0) || !math::IsFinite(x1))
        {
            x = before;
            return;
        }
        x[0] = x0;
        x[1] = x1;
    }

    void Solve(int iterations, bool sample) noexcept
    {
        if constexpr (kMaxCurrents <= 2)
        {
            if constexpr (kMaxCurrents == 2)
            {
                if (currentCount == 2)
                {
                    SolveTwoCurrents(iterations, sample);
                    return;
                }
            }
            if (currentCount == 1)
            {
                SolveOneCurrent(iterations, sample);
                return;
            }
            worst = 0.0;
            return;
        }
        // A preamp usually fills its current slots. Fix the inner loop
        // bounds once per solve, keeping partial circuits on the same algorithm.
        // Limit specialization to small stages to bound generated code.
        if constexpr (kMaxCurrents >= 3 && kMaxCurrents <= 5)
        {
            if (currentCount == kMaxCurrents && sensedCount == kMaxCurrents)
            {
                SolveCurrents<true>(iterations, sample);
                return;
            }
        }
        SolveCurrents<false>(iterations, sample);
    }

    template <bool Full>
    void SolveCurrents(int iterations, bool sample) noexcept
    {
        const int count = Full ? kMaxCurrents : currentCount;
        double squares = Residual<Full>();
        bool chord = false;
        for (int n = 0; n < iterations && worst > kTolerance; ++n)
        {
            std::array<double, kMaxCurrents> step;
            for (int k = 0; k < count; ++k)
                step[k] = model[k] - x[k];
            if (!chord)
            {
                Jacobian();
                Factor();
            }
            Substitute(step);
            const auto start = x;
            double size = 0.0, scale = 0.0;
            for (int k = 0; k < count; ++k)
            {
                size = math::Max(size, math::Abs(step[k]));
                scale = math::Max(scale, math::Abs(start[k]));
            }
            if (sample && size < kTolerance + kQuadraticTolerance * scale)
            {
                for (int k = 0; k < count; ++k)
                    x[k] += step[k];
                break;
            }
            double fraction = 1.0;
            bool accepted = false;
            for (int halving = 0; halving < 30; ++halving, fraction *= 0.5)
            {
                for (int k = 0; k < count; ++k)
                    x[k] = start[k] + fraction * step[k];
                const double next = Residual<Full>();
                if (next <= (1.0 - 2.0 * kArmijo * fraction) * squares || worst <= kTolerance)
                {
                    squares = next;
                    accepted = true;
                    break;
                }
                if (chord)
                    break;
            }
            if (chord && !accepted)
            {
                x = start;
                squares = Residual<Full>();
                chord = false;
                continue;
            }
            if (size * fraction < kTolerance + kRelativeTolerance * scale)
                break;
            const double chordLim = sample ? kSampleChordStep : kChordStep;
            chord = !chord && sample && fraction == 1.0 && size < chordLim * scale;
        }
        for (int k = 0; k < count; ++k)
            if (!math::IsFinite(x[k]))
            {
                x = before;
                break;
            }
    }

    // ---- Solving for the voltages (SolveForVoltages) ----------------------
    //
    // Newton's method on R(v) = v - base - D f(v), whose Jacobian
    // I - D f'(v) is inverted through the currents' J = I - f'(v) D
    // (Woodbury): J_v^-1 r = r + D J^-1 f'(v) r, so the step needs only the
    // currents' factors.

    void ProcessForVoltages() noexcept
    {
        if (!started)
        {
            Linearise();
            voltageLast = voltageBefore = voltage;
            baseLast = baseBefore = base;
            before = x;
            started = true;
        }
        const auto last = x;
        // The straight line through the last two samples' voltages, moved by
        // how far the linear part's own offset strays from its straight line,
        // through the last factors: the step Newton's method would take for
        // that change from the last solution.
        std::array<double, 2 * kSensedPairs> change {};
        for (int s = 0; s < sensedCount; ++s)
        {
            voltage[s] = 2.0 * voltageLast[s] - voltageBefore[s];
            change[s] = base[s] - (2.0 * baseLast[s] - baseBefore[s]);
        }
        if (factored)
        {
            ThroughVoltageJacobian(change);
            for (int s = 0; s < sensedCount; ++s)
                voltage[s] += change[s];
        }
        baseBefore = baseLast;
        baseLast = base;
        if (!SolveVoltages())
        {
            for (int k = 0; k < currentCount; ++k)
                x[k] = 2.0 * last[k] - before[k];
            before = last;
            Solve(kSampleIterations, true);
            Linearise();
        }
        before = last;
        voltageBefore = voltageLast;
        voltageLast = voltage;
    }

    template <bool AddToOut>
    static double Accum1(double init, double s0, double i0) noexcept
    {
        double sum = AddToOut ? init : 0.0;
        sum += s0 * i0;
        return sum;
    }
    template <bool AddToOut>
    static double Accum2(double init, double s0, double i0, double s1, double i1) noexcept
    {
        double sum = AddToOut ? init : 0.0;
        sum += s0 * i0;
        sum += s1 * i1;
        return sum;
    }
    template <bool AddToOut>
    static double Accum3(double init, double s0, double i0, double s1, double i1, double s2, double i2) noexcept
    {
        double sum = AddToOut ? init : 0.0;
        sum += s0 * i0;
        sum += s1 * i1;
        sum += s2 * i2;
        return sum;
    }

    template <bool AddToOut>
    void ApplySlopes(const double* in, double* out) const noexcept
    {
        for (int n = 0; n < deviceCount; ++n)
        {
            const Device& device = devices[n];
            const int c = device.firstCurrent, s = device.firstSensed;
            switch (device.kind)
            {
            case Kind::Triode:
                out[c] = Accum2<AddToOut>(out[c], slope[c][s], in[s], slope[c][s + 1], in[s + 1]);
                out[c + 1] = Accum1<AddToOut>(out[c + 1], slope[c + 1][s], in[s]);
                break;
            case Kind::Pentode:
            case Kind::PentodeNoGrid:
                out[c] = Accum3<AddToOut>(out[c], slope[c][s], in[s], slope[c][s + 1], in[s + 1], slope[c][s + 2], in[s + 2]);
                out[c + 1] = Accum3<AddToOut>(out[c + 1], slope[c + 1][s], in[s], slope[c + 1][s + 1], in[s + 1], slope[c + 1][s + 2], in[s + 2]);
                if (device.kind == Kind::Pentode)
                    out[c + 2] = Accum1<AddToOut>(out[c + 2], slope[c + 2][s], in[s]);
                break;
            case Kind::TriodeGrid:
            case Kind::PentodeGrid:
            case Kind::Diode:
                out[c] = Accum1<AddToOut>(out[c], slope[c][s], in[s]);
                break;
            }
        }
    }

    // r through J_v^-1 at the last factors and slopes, in place.
    void ThroughVoltageJacobian(std::array<double, 2 * kSensedPairs>& r) noexcept
    {
        std::array<double, kMaxCurrents> z;
        ApplySlopes<false>(r.data(), z.data());
        Substitute(z);
        gain.MultiplyAdd(r.data(), z.data(), currentCount, r.data(), (sensedCount + 1) / 2);
    }

    // The residuals R(v) at voltage, their sum of squares and the largest in
    // worstVolts, leaving the model and slopes at voltage.
    double VoltageResidual() noexcept
    {
        Evaluate();
        std::array<double, 2 * kSensedPairs> predicted;
        gain.MultiplyAdd(base.data(), model.data(), currentCount, predicted.data(), (sensedCount + 1) / 2);
        double squares = 0.0;
        worstVolts = 0.0;
        for (int s = 0; s < sensedCount; ++s)
        {
            const double r = voltage[s] - predicted[s];
            residual[s] = r;
            squares += r * r;
            worstVolts = math::Max(worstVolts, math::Abs(r));
        }
        return squares;
    }

    // Newton's method on the voltages from voltage, with Armijo's rule as
    // in Solve. False, leaving the currents as they were, when a step finds
    // no fall in kVoltageHalvings halvings, kVoltageIterations pass, or a
    // current is not finite: a pentode's grid starting to conduct, say,
    // where the exponential's curvature cuts the steps to a sixty-fourth
    // and the search creeps for a hundred iterations or more either way.
    bool SolveVoltages() noexcept
    {
        double squares = VoltageResidual();
        bool settled = worstVolts <= kVoltTolerance;
        for (int n = 0; n < kVoltageIterations && !settled; ++n)
        {
            Jacobian();
            Factor();
            factored = true;
            std::array<double, 2 * kSensedPairs> step = residual, start = voltage;
            ThroughVoltageJacobian(step);
            double size = 0.0;
            for (int s = 0; s < sensedCount; ++s)
            {
                step[s] = -step[s];
                size = math::Max(size, math::Abs(step[s]));
            }
            if (!math::IsFinite(size))
            {
                factored = false;
                return false;
            }
            if (size < kQuickVolts)
            {
                // Newton's next step would be of the order of this one's
                // square times the curvature: the currents follow their
                // slopes, unchecked.
                ApplySlopes<true>(step.data(), model.data());
                for (int s = 0; s < sensedCount; ++s)
                    voltage[s] = start[s] + step[s];
                settled = true;
                break;
            }
            double fraction = 1.0;
            bool accepted = false;
            for (int halving = 0; halving < kVoltageHalvings && !accepted; ++halving, fraction *= 0.5)
            {
                for (int s = 0; s < sensedCount; ++s)
                    voltage[s] = start[s] + fraction * step[s];
                const double next = VoltageResidual();
                if (next <= (1.0 - 2.0 * kArmijo * fraction) * squares || worstVolts <= kVoltTolerance)
                {
                    squares = next;
                    accepted = true;
                    break;
                }
            }
            if (!accepted)
                return false;
            settled = worstVolts <= kVoltTolerance;
        }
        if (!settled)
            return false;
        for (int k = 0; k < currentCount; ++k)
            if (!math::IsFinite(model[k]))
                return false;
        x = model;
        return true;
    }

    // A nanovolt; a step under 10 mV is taken unchecked. Against a solve run
    // to convergence (a sample's currents to 2000 iterations), that cap
    // moved the rig's output by under -140 dB; 0.1 V moved it by -99 to -109
    // dB, for a sixth fewer Jacobians (rig at 96 kHz, as above).
    static constexpr double kVoltTolerance = 1.0e-9;
    static constexpr double kQuickVolts = 1.0e-2;
    static constexpr int kVoltageIterations = 12;
    static constexpr int kVoltageHalvings = 8;

    // The sum of the residuals' squares at x, and the largest in worst,
    // leaving the model and slopes at x.
    template <bool Full>
    double Residual() noexcept
    {
        if constexpr (Full)
        {
            gain.MultiplyAdd(base.data(), x.data(), kMaxCurrents, voltage.data(), (kMaxCurrents + 1) / 2);
            Evaluate();
        }
        else
            Linearise();
        double squares = 0.0;
        worst = 0.0;
        const int count = Full ? kMaxCurrents : currentCount;
        for (int k = 0; k < count; ++k)
        {
            const double r = x[k] - model[k];
            squares += r * r;
            worst = math::Max(worst, math::Abs(r));
        }
        return squares;
    }

    void RecoverFromNonFinite() noexcept
    {
        if (hasSettledIdle)
        {
            RestoreIdle(settledIdle);
        }
        else
        {
            network.Reset();
            if (readyOutputs >= 0)
                prevState = network.SaveState();
            x.fill(0.0);
            before.fill(0.0);
            model.fill(0.0);
            voltage.fill(0.0);
            voltageLast.fill(0.0);
            voltageBefore.fill(0.0);
            base.fill(0.0);
            baseLast.fill(0.0);
            baseBefore.fill(0.0);
            started = false;
            factored = false;
        }
        for (int k = 0; k < currentCount; ++k)
            u[currentInput[k]] = x[k];
    }

    // Physical safety bounds: well above any vacuum-tube supply or flyback
    // excursion (so in-range samples are bit-identical), while containing
    // non-finite or runaway inputs before they corrupt reactive history.
    static constexpr double kMaxInputVolts = 2000.0;
    static constexpr double kMaxStateMagnitude = 1.0e9;

    // Currents to a picoamp, or a part in 1e9 of the largest.
    static constexpr double kTolerance = 1.0e-12;
    static constexpr double kRelativeTolerance = 1.0e-9;
    static constexpr double kQuadraticTolerance = 1.0e-6;
    static constexpr double kChordStep = 1.0e-4;
    static constexpr double kSampleChordStep = 1.0e-3;
    // Armijo's rule as usual: a step keeps 1e-4 of the fall it promised,
    // which for a sum of squares along Newton's direction is twice the sum.
    static constexpr double kArmijo = 1.0e-4;
    static constexpr double kNegligible = 1.0e-12;

    Network network;
    std::array<Device, kMaxDevices> devices {};
    int deviceCount = 0, currentCount = 0, sensedCount = 0;
    std::array<int, kMaxCurrents> currentInput {}, owner {}, active {}, passive {};
    int activeCount = 0, passiveCount = 0;
    double worst = 0.0;
    std::array<int, kMaxSensed> sensed {};
    std::array<bool, MaxInputs + kMaxCurrents> isCurrent {};

    std::array<double, MaxInputs + kMaxCurrents> u {};
    std::array<double, kMaxCurrents> x {}, before {}, model {};
    std::array<int, MaxInputs> external {};
    int externalCount = 0, version = -1, readyOutputs = -1;
    typename Network::State prevState {};

    // base and voltage are padded to whole pairs for Linearise.
    std::array<double, 2 * kSensedPairs> base {};
    std::array<double, 2 * kSensedPairs> voltage {};
    std::array<double, kMaxSensed> reach {};

    // The voltage solve's (SolveForVoltages).
    bool forVoltages = false, started = false, factored = false;
    double worstVolts = 0.0;
    std::array<double, 2 * kSensedPairs> voltageLast {}, voltageBefore {}, residual {};
    std::array<double, 2 * kSensedPairs> baseLast {}, baseBefore {};
    circuits::PairedRows<kMaxSensed, kMaxCurrents> gain;
    std::array<std::array<double, kCurrentLanes>, kMaxSensed> gainRows {};
    std::array<std::array<double, kMaxSensed>, kMaxCurrents> slope {};
    std::array<std::array<double, kCurrentLanes>, kMaxCurrents> jacobian {}, lu {};
    std::array<std::array<double, kCurrentLanes>, kMaxCurrents> lowerCols {};
    std::array<double, kMaxCurrents> invDiag {};
    std::array<int, kMaxCurrents> pivots {};
    std::array<std::array<double, MaxInputs + kMaxCurrents>, MaxOutputs + kMaxSensed> steady {};
    IdleState settledIdle {};
    bool hasSettledIdle = false;
};

} // namespace protocodus::dsp::amps
