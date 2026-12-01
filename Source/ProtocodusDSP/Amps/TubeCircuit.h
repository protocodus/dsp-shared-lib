#pragma once

// Triodes and pentodes inside a linear circuit, solved every sample.
//
// The linear part is a LinearCircuit, so each node voltage a tube sees is
// an offset (the reactive parts' history and the external inputs) plus a
// fixed matrix D times the tubes' own currents. Each sample Newton's method
// solves x = f(v0 + D x) for the tube currents x, starting from the last
// sample's, with the Jacobian I - f'(v) D; then the circuit advances with
// those currents. Two or three iterations are typical.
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
// The tube models are shared and must outlive the circuit.

#include "ProtocodusDSP/Circuits/LinearCircuit.h"
#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Tubes/Pentode.h"
#include "ProtocodusDSP/Tubes/Triode.h"

#include <array>

namespace protocodus::dsp::amps {

// MaxInputs and MaxOutputs count only the circuit's own inputs and outputs;
// room for the tubes' currents (two a triode, two or three a pentode, one a
// grid) and the voltages they sense is added.
template <int MaxNodes, int MaxReactive, int MaxInputs, int MaxOutputs, int MaxCurrents = 2>
class TubeCircuit
{
public:
    static constexpr int kMaxCurrents = MaxCurrents;
    static constexpr int kMaxDevices = MaxCurrents;
    static constexpr int kMaxSensed = (3 * MaxCurrents + 1) / 2;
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

    // Discretises at the rate and settles at the operating point the
    // external inputs set now.
    void Prepare(double sampleRate) noexcept
    {
        network.Prepare(sampleRate);
        Settle();
    }

    // ---- Running it -----------------------------------------------------

    void SetInput(int input, double value) noexcept { u[input] = value; }
    void SetCathode(int device, double volts) noexcept { devices[device].cathode = volts; }

    // After a pot or resistor change on Circuit(); cheap when nothing changed.
    void Update() noexcept { network.Update(); }

    void Process() noexcept
    {
        network.Ready();
        if (network.Version() != version)
            Refresh();
        // v = base + D x, where base holds everything but the tube currents.
        for (int s = 0; s < sensedCount; ++s)
        {
            double sum = network.Offset(sensed[s]);
            for (int e = 0; e < externalCount; ++e)
                sum += network.D(sensed[s], external[e]) * u[external[e]];
            base[s] = sum;
        }
        // Start from the straight line through the last two samples' currents.
        for (int k = 0; k < currentCount; ++k)
        {
            const double last = x[k];
            x[k] = 2.0 * last - before[k];
            before[k] = last;
        }
        Solve(kSampleIterations, true);
        for (int k = 0; k < currentCount; ++k)
            u[currentInput[k]] = x[k];
        network.Advance(u.data());
    }

    // An output added on Circuit(), for this sample (after Process).
    double Output(int output) const noexcept { return network.Output(output, u.data()); }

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
        // dx/du = J^-1 f'(v) dv/du, with dv/du the input's column of D.
        std::array<double, kMaxCurrents> rhs {};
        for (int k = 0; k < currentCount; ++k)
        {
            double sum = 0.0;
            for (int s = 0; s < sensedCount; ++s)
                sum += slope[k][s] * network.D(sensed[s], input);
            rhs[k] = sum;
        }
        SolveLinear(rhs);
        double g = network.D(output, input);
        for (int k = 0; k < currentCount; ++k)
            g += network.D(output, currentInput[k]) * rhs[k];
        return g;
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
                gain[s][k] = steady[sensed[s]][currentInput[k]];
        }
        x.fill(0.0);
        Solve(kSettleIterations, false);
        before = x;
        for (int k = 0; k < currentCount; ++k)
            u[currentInput[k]] = x[k];
        network.Settle(u.data());
        version = -1;
    }

private:
    enum class Kind
    {
        Triode,
        Pentode,
        PentodeNoGrid,
        TriodeGrid,
        PentodeGrid,
    };

    struct Device
    {
        Kind kind = Kind::Triode;
        const tubes::TriodeModel* triode = nullptr;
        const tubes::PentodeModel* pentode = nullptr;
        int firstCurrent = 0, currents = 0;
        int firstSensed = 0, sensedPairs = 0;
        double cathode = 0.0; // a grid load's cathode, from its own circuit
    };

    static constexpr int kSampleIterations = 8;
    static constexpr int kSettleIterations = 200;

    // After the circuit is discretised anew: which inputs are external, and
    // D between the tubes' currents and their voltages.
    void Refresh() noexcept
    {
        version = network.Version();
        externalCount = 0;
        for (int i = 0; i < network.Inputs(); ++i)
            if (!isCurrent[i])
                external[externalCount++] = i;
        for (int s = 0; s < sensedCount; ++s)
            for (int k = 0; k < currentCount; ++k)
                gain[s][k] = network.D(sensed[s], currentInput[k]);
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
        currentInput[currentCount++] = input;
        ++device.currents;
    }

    void AddSensed(Device& device, int plus, int minus) noexcept
    {
        sensed[sensedCount++] = network.AddVoltageOutput(plus, minus);
        ++device.sensedPairs;
    }

    // The currents each device draws at `voltage`, into model, and their
    // slopes into slope[current][sensed].
    void Evaluate() noexcept
    {
        for (int k = 0; k < currentCount; ++k)
            for (int s = 0; s < sensedCount; ++s)
                slope[k][s] = 0.0;
        for (int n = 0; n < deviceCount; ++n)
        {
            const Device& device = devices[n];
            const int c = device.firstCurrent, s = device.firstSensed;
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
                const auto t = device.triode->Evaluate(voltage[s] - device.cathode, 0.0);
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
            }
        }
    }

    void Linearise() noexcept
    {
        for (int s = 0; s < sensedCount; ++s)
        {
            double sum = base[s];
            for (int k = 0; k < currentCount; ++k)
                sum += gain[s][k] * x[k];
            voltage[s] = sum;
        }
        Evaluate();
        // J = I - f'(v) D
        for (int k = 0; k < currentCount; ++k)
            for (int j = 0; j < currentCount; ++j)
            {
                double sum = k == j ? 1.0 : 0.0;
                for (int s = 0; s < sensedCount; ++s)
                    sum -= slope[k][s] * gain[s][j];
                jacobian[k][j] = sum;
            }
    }

    // Solves J z = rhs in place (Gaussian elimination, partial pivoting).
    // J is diagonally dominant in practice, as every tube current falls as
    // its own current raises the voltage drops that feed it.
    void SolveLinear(std::array<double, kMaxCurrents>& rhs) noexcept
    {
        const int n = currentCount;
        double m[kMaxCurrents][kMaxCurrents];
        for (int r = 0; r < n; ++r)
            for (int c = 0; c < n; ++c)
                m[r][c] = jacobian[r][c];
        for (int col = 0; col < n; ++col)
        {
            int pivot = col;
            for (int r = col + 1; r < n; ++r)
                if (math::Abs(m[r][col]) > math::Abs(m[pivot][col]))
                    pivot = r;
            if (pivot != col)
            {
                for (int k = col; k < n; ++k)
                {
                    const double t = m[col][k];
                    m[col][k] = m[pivot][k];
                    m[pivot][k] = t;
                }
                const double t = rhs[col];
                rhs[col] = rhs[pivot];
                rhs[pivot] = t;
            }
            const double inverse = 1.0 / m[col][col];
            for (int r = col + 1; r < n; ++r)
            {
                const double factor = m[r][col] * inverse;
                for (int k = col; k < n; ++k)
                    m[r][k] -= factor * m[col][k];
                rhs[r] -= factor * rhs[col];
            }
        }
        for (int r = n - 1; r >= 0; --r)
        {
            double sum = rhs[r];
            for (int k = r + 1; k < n; ++k)
                sum -= m[r][k] * rhs[k];
            rhs[r] = sum / m[r][r];
        }
    }

    // Newton's method on x = f(base + gain x) from the current x. A step that
    // would raise the residual is halved, which only the operating point's
    // cold start needs; a non-finite result keeps the last sample's currents.
    // Per sample a step under a millionth of the currents is taken without
    // checking: Newton's next step would be some 1e-12 of them.
    void Solve(int iterations, bool sample) noexcept
    {
        double residual = Residual();
        for (int n = 0; n < iterations && residual > kTolerance; ++n)
        {
            std::array<double, kMaxCurrents> step;
            for (int k = 0; k < currentCount; ++k)
                step[k] = model[k] - x[k];
            SolveLinear(step); // the Jacobian Residual left at x
            std::array<double, kMaxCurrents> start;
            for (int k = 0; k < currentCount; ++k)
                start[k] = x[k];
            double size = 0.0, scale = 0.0;
            for (int k = 0; k < currentCount; ++k)
            {
                size = math::Max(size, math::Abs(step[k]));
                scale = math::Max(scale, math::Abs(start[k]));
            }
            if (sample && size < kTolerance + kQuadraticTolerance * scale)
            {
                for (int k = 0; k < currentCount; ++k)
                    x[k] += step[k];
                break;
            }
            double fraction = 1.0;
            for (int halving = 0; halving < 30; ++halving, fraction *= 0.5)
            {
                for (int k = 0; k < currentCount; ++k)
                    x[k] = start[k] + fraction * step[k];
                const double next = Residual();
                if (next <= residual || next <= kTolerance)
                {
                    residual = next;
                    break;
                }
            }
            if (size * fraction < kTolerance + kRelativeTolerance * scale)
                break;
        }
        for (int k = 0; k < currentCount; ++k)
            if (!math::IsFinite(x[k]))
            {
                x = before;
                break;
            }
    }

    // max |x - f(base + gain x)|, leaving the model, slopes and Jacobian at x.
    double Residual() noexcept
    {
        Linearise();
        double worst = 0.0;
        for (int k = 0; k < currentCount; ++k)
            worst = math::Max(worst, math::Abs(x[k] - model[k]));
        return worst;
    }

    // Currents to a picoamp, or a part in 1e9 of the largest.
    static constexpr double kTolerance = 1.0e-12;
    static constexpr double kRelativeTolerance = 1.0e-9;
    static constexpr double kQuadraticTolerance = 1.0e-6;

    Network network;
    std::array<Device, kMaxDevices> devices {};
    int deviceCount = 0, currentCount = 0, sensedCount = 0;
    std::array<int, kMaxCurrents> currentInput {};
    std::array<int, kMaxSensed> sensed {};
    std::array<bool, MaxInputs + kMaxCurrents> isCurrent {};

    std::array<double, MaxInputs + kMaxCurrents> u {};
    std::array<double, kMaxCurrents> x {}, before {}, model {};
    std::array<int, MaxInputs> external {};
    int externalCount = 0, version = -1;
    std::array<double, kMaxSensed> base {}, voltage {};
    std::array<std::array<double, kMaxCurrents>, kMaxSensed> gain {};
    std::array<std::array<double, kMaxSensed>, kMaxCurrents> slope {};
    std::array<std::array<double, kMaxCurrents>, kMaxCurrents> jacobian {};
    std::array<std::array<double, MaxInputs + kMaxCurrents>, MaxOutputs + kMaxSensed> steady {};
};

} // namespace protocodus::dsp::amps
