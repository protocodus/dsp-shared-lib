#pragma once

// Any linear circuit of resistors, capacitors, inductors and potentiometers,
// driven by voltage and current inputs, as a discrete state space.
//
// The circuit is described once, by its parts and the nodes they join
// (node 0 is ground), and discretised by the trapezoidal rule: each
// capacitor and inductor becomes a conductance G and a history source J
// (modified nodal analysis with companion models):
//
//   capacitor  G = 2C/T, i = G v - J, next J = 2 G v - J
//   inductor   G = T/2L, i = G v + J, next J = 2 G v + J
//
// The nodal equations M x = P_J J + P_u u then give, with E taking each
// reactive part's voltage and O each output from x,
//
//   y      = C J + D u,     C = O M^-1 P_J,  D = O M^-1 P_u
//   next J = A J + B u,     A = diag(s) + 2 diag(G) E M^-1 P_J,
//                           B = 2 diag(G) E M^-1 P_u,   s = -1 (C), +1 (L)
//
// so a sample costs (R + O)(R + I) multiply-adds for R reactive parts, I
// inputs and O outputs, whatever the number of resistors, two rows of C, A
// and B to an instruction. Outputs are node
// voltages and the currents the voltage inputs deliver. A nonlinear part
// (a tube, a diode) connects through a current input and a voltage output:
// its solver reads Offset() + D() u, solves, then calls Advance(u).
//
// Moving a potentiometer or changing a resistor re-discretises the circuit
// (Update), keeping the history sources, which stay valid because they are
// the reactive parts' own currents and voltages. Update is bounded and
// allocates nothing: call it at control rate, not per sample, when a knob
// moves.

#include "ProtocodusDSP/Math/Builtins.h"
#include "ProtocodusDSP/Math/FastMath.h"
#include "ProtocodusDSP/Math/Simd.h"

#include <array>

namespace protocodus::dsp::circuits {

// How a potentiometer's resistance follows its knob. Audio is the common
// log taper, 10 % of the track at half rotation (a^p - 1)/(a - 1) with a = 81;
// ReverseAudio mirrors it.
enum class Taper
{
    Linear,
    Audio,
    ReverseAudio,
};

inline double TaperFraction(Taper taper, double position) noexcept
{
    const double p = math::IsFinite(position) ? math::Clamp(position, 0.0, 1.0) : 0.0;
    switch (taper)
    {
    case Taper::Linear:
        return p;
    case Taper::Audio:
        return (math::Exp2(p * 6.3398500028846252) - 1.0) / 80.0; // log2(81)
    case Taper::ReverseAudio:
        return 1.0 - (math::Exp2((1.0 - p) * 6.3398500028846252) - 1.0) / 80.0;
    }
    return p;
}

// A matrix kept two rows at a time, the pair's entries interleaved column
// by column, so that its product with a vector takes two rows to an
// instruction (math::Double2), each row summed in the scalar loop's order.
// Four pairs run side by side: a row's sum is a chain of additions, and one
// chain at a time would wait on each addition's latency.
template <int Rows, int Columns>
class PairedRows
{
public:
    static constexpr int kPairs = (Rows + 1) / 2;

    double& operator()(int row, int column) noexcept { return pairs[row / 2][2 * column + (row & 1)]; }
    double operator()(int row, int column) const noexcept { return pairs[row / 2][2 * column + (row & 1)]; }

    // sums[p] += rows 2p and 2p + 1 times x, over the first `columns`
    // columns, for the first `pairCount` pairs.
    void Accumulate(const double* x, int columns, math::Double2* sums, int pairCount) const noexcept
    {
        AccumulateCore<2>(nullptr, x, columns, sums, nullptr, pairCount);
    }

    // dst[2p .. 2p+1] = rows 2p and 2p+1 times x (dst has >= 2*pairCount doubles).
    void Multiply(const double* x, int columns, double* dst, int pairCount) const noexcept
    {
        AccumulateCore<0>(nullptr, x, columns, nullptr, dst, pairCount);
    }

    // dst[2p .. 2p+1] = src[2p .. 2p+1] + rows 2p and 2p+1 times x (src may alias dst).
    void MultiplyAdd(const double* src, const double* x, int columns, double* dst, int pairCount) const noexcept
    {
        AccumulateCore<1>(src, x, columns, nullptr, dst, pairCount);
    }

    math::Double2 Pair(int p, int column) const noexcept { return math::Double2::Load(&pairs[p][2 * column]); }

private:
    template <int Mode>
    void AccumulateCore(const double* src, const double* x, int columns, math::Double2* sums, double* dst,
                        int pairCount) const noexcept
    {
        const auto loadInit = [&](int p) noexcept {
            if constexpr (Mode == 0)
                return math::Double2::Splat(0.0);
            else if constexpr (Mode == 1)
                return math::Double2::Load(&src[2 * p]);
            else
                return sums[p];
        };
        const auto storeOut = [&](int p, math::Double2 v) noexcept {
            if constexpr (Mode == 2)
                sums[p] = v;
            else
                v.Store(&dst[2 * p]);
        };
        int p = 0;
        // Under four pairs there is nothing to unroll, and GCC would warn
        // of the fourth pair's index past the array.
        if constexpr (kPairs >= 4)
            for (; p + 4 <= pairCount; p += 4)
            {
                math::Double2 s0 = loadInit(p), s1 = loadInit(p + 1), s2 = loadInit(p + 2), s3 = loadInit(p + 3);
                for (int k = 0; k < columns; ++k)
                {
                    const math::Double2 xk = math::Double2::Splat(x[k]);
                    s0 = math::MulAdd(s0, Pair(p, k), xk);
                    s1 = math::MulAdd(s1, Pair(p + 1, k), xk);
                    s2 = math::MulAdd(s2, Pair(p + 2, k), xk);
                    s3 = math::MulAdd(s3, Pair(p + 3, k), xk);
                }
                storeOut(p, s0);
                storeOut(p + 1, s1);
                storeOut(p + 2, s2);
                storeOut(p + 3, s3);
            }
        if constexpr (kPairs >= 2)
            if (p + 2 <= pairCount)
            {
                math::Double2 s0 = loadInit(p), s1 = loadInit(p + 1);
                for (int k = 0; k < columns; ++k)
                {
                    const math::Double2 xk = math::Double2::Splat(x[k]);
                    s0 = math::MulAdd(s0, Pair(p, k), xk);
                    s1 = math::MulAdd(s1, Pair(p + 1, k), xk);
                }
                storeOut(p, s0);
                storeOut(p + 1, s1);
                p += 2;
            }
        for (; p < pairCount; ++p)
        {
            math::Double2 s = loadInit(p);
            for (int k = 0; k < columns; ++k)
                s = math::MulAdd(s, Pair(p, k), math::Double2::Splat(x[k]));
            storeOut(p, s);
        }
    }

    std::array<std::array<double, 2 * Columns>, kPairs> pairs {};
};

template <int MaxNodes, int MaxReactive, int MaxInputs, int MaxOutputs>
class LinearCircuit
{
public:
    static constexpr int kMaxResistors = 4 * MaxNodes;
    static constexpr int kMaxPots = 8;
    static constexpr int kMaxTransformers = 4;
    static constexpr int kMaxUnknowns = MaxNodes + MaxInputs + kMaxTransformers;

    // ---- Describing the circuit (setup time) ----------------------------

    // Returns the resistor's index, for SetResistance (or -1 on invalid args / full capacity).
    int AddResistor(int a, int b, double ohms) noexcept
    {
        if (resistorCount >= kMaxResistors || a < 0 || a > MaxNodes || b < 0 || b > MaxNodes
            || !math::IsFinite(ohms) || !(ohms > 0.0))
            return -1;
        Resistor& r = resistors[resistorCount];
        r = {a, b, ohms};
        Touch(a, b);
        dirty = true;
        return resistorCount++;
    }

    // Each returns the part's index, for SetReactance.
    int AddCapacitor(int a, int b, double farads) noexcept { return AddReactive(a, b, farads, -1.0); }
    int AddInductor(int a, int b, double henries) noexcept { return AddReactive(a, b, henries, 1.0); }

    // An ideal transformer: V(p1) - V(p2) = turns (V(s1) - V(s2)), and the
    // current into p1 is 1/turns of the current out of s1. Its windings'
    // resistances, leakage and magnetising inductance are parts of their own.
    void AddTransformer(int p1, int p2, int s1, int s2, double turns) noexcept
    {
        if (transformerCount >= kMaxTransformers
            || p1 < 0 || p1 > MaxNodes || p2 < 0 || p2 > MaxNodes
            || s1 < 0 || s1 > MaxNodes || s2 < 0 || s2 > MaxNodes
            || !math::IsFinite(turns) || turns == 0.0)
            return;
        transformers[transformerCount++] = {p1, p2, s1, s2, turns};
        Touch(p1, p2);
        Touch(s1, s2);
        dirty = true;
    }

    // A potentiometer from `ccw` through `wiper` to `cw`; position 0 puts the
    // wiper at `ccw`. Its ends keep 1 ohm, as a real track's do. Returns the
    // pot's index, for SetPot (or -1 on invalid args / full capacity).
    int AddPot(int ccw, int wiper, int cw, double ohms, Taper taper, double position) noexcept
    {
        if (potCount >= kMaxPots || resistorCount + 2 > kMaxResistors
            || ccw < 0 || ccw > MaxNodes || wiper < 0 || wiper > MaxNodes || cw < 0 || cw > MaxNodes
            || !math::IsFinite(ohms) || !(ohms > 0.0))
            return -1;
        Pot& pot = pots[potCount];
        pot.ohms = ohms;
        pot.taper = taper;
        pot.ccwSide = AddResistor(ccw, wiper, ohms);
        pot.cwSide = AddResistor(wiper, cw, ohms);
        SetPotResistances(pot, position);
        return potCount++;
    }

    // An ideal voltage source between `plus` and `minus`; returns its input index.
    int AddVoltageInput(int plus, int minus = 0) noexcept
    {
        if (inputCount >= MaxInputs || plus < 0 || plus > MaxNodes || minus < 0 || minus > MaxNodes)
            return -1;
        InputSpec& in = inputs[inputCount];
        in = {true, plus, minus, voltageInputCount++};
        Touch(plus, minus);
        dirty = true;
        return inputCount++;
    }

    // A current pushed into `into` and drawn from `from`; returns its input index.
    int AddCurrentInput(int into, int from = 0) noexcept
    {
        if (inputCount >= MaxInputs || into < 0 || into > MaxNodes || from < 0 || from > MaxNodes)
            return -1;
        InputSpec& in = inputs[inputCount];
        in = {false, into, from, -1};
        Touch(into, from);
        dirty = true;
        return inputCount++;
    }

    // The voltage of `plus` against `minus`; returns its output index.
    int AddVoltageOutput(int plus, int minus = 0) noexcept
    {
        if (outputCount >= MaxOutputs || plus < 0 || plus > MaxNodes || minus < 0 || minus > MaxNodes)
            return -1;
        outputs[outputCount] = {plus, minus, -1};
        dirty = true;
        return outputCount++;
    }

    // The current a voltage input delivers out of its plus terminal into the
    // circuit; returns its output index.
    int AddSourceCurrentOutput(int voltageInput) noexcept
    {
        if (outputCount >= MaxOutputs || voltageInput < 0 || voltageInput >= inputCount
            || inputs[voltageInput].voltageIndex < 0)
            return -1;
        outputs[outputCount] = {0, 0, inputs[voltageInput].voltageIndex};
        dirty = true;
        return outputCount++;
    }

    // ---- Changing it while it runs (control rate) -----------------------

    void SetPot(int index, double position) noexcept
    {
        if (index < 0 || index >= potCount)
            return;
        if (SetPotResistances(pots[index], position))
            dirty = true;
    }

    void SetResistance(int index, double ohms) noexcept
    {
        if (index < 0 || index >= resistorCount || !math::IsFinite(ohms) || !(ohms > 0.0))
            return;
        if (resistors[index].ohms == ohms)
            return;
        resistors[index].ohms = ohms;
        dirty = true;
    }

    // A capacitor's farads or an inductor's henries, at setup: the history
    // is meaningless afterwards until Settle or Reset.
    void SetReactance(int index, double value) noexcept
    {
        if (index < 0 || index >= reactiveCount || !math::IsFinite(value) || !(value > 0.0))
            return;
        if (reactive[index].value == value)
            return;
        reactive[index].value = value;
        dirty = true;
    }

    void Prepare(double sampleRate) noexcept
    {
        const double safeRate = (math::IsFinite(sampleRate) && sampleRate > 0.0) ? sampleRate : 48000.0;
        period = 1.0 / safeRate;
        dirty = true;
        Update();
        Reset();
    }

    // Re-discretises after a change; does nothing when nothing changed.
    void Update() noexcept
    {
        if (dirty)
            Discretise();
    }

    using State = std::array<double, MaxReactive>;

    State SaveState() const noexcept
    {
        State s;
        for (int r = 0; r < MaxReactive; ++r)
            s[r] = history[r];
        return s;
    }

    void RestoreState(const State& s) noexcept
    {
        for (int r = 0; r < MaxReactive; ++r)
            history[r] = s[r];
        Ready();
    }

    void Reset() noexcept
    {
        history.fill(0.0);
        offset.fill(0.0);
    }

    // The history for constant inputs held forever: the steady state, so a
    // circuit starts at its operating point instead of charging up audibly.
    void Settle(const double* u) noexcept
    {
        // (I - A) J = B u
        std::array<std::array<double, MaxReactive + 1>, MaxReactive> system {};
        for (int r = 0; r < reactiveCount; ++r)
        {
            for (int c = 0; c < reactiveCount; ++c)
                system[r][c] = (r == c ? 1.0 : 0.0) - a(r, c);
            double rhs = 0.0;
            for (int i = 0; i < inputCount; ++i)
                rhs += b(r, i) * u[i];
            system[r][reactiveCount] = rhs;
        }
        if (Eliminate<MaxReactive, MaxReactive + 1>(system, reactiveCount, reactiveCount + 1))
            for (int r = 0; r < reactiveCount; ++r)
                history[r] = system[r][reactiveCount];
        Ready();
    }

    // The outputs' response to inputs held forever, y = (C (I - A)^-1 B + D) u,
    // into gains[output][input]: what an operating-point solver needs.
    void SteadyGains(std::array<std::array<double, MaxInputs>, MaxOutputs>& gains) const noexcept
    {
        std::array<std::array<double, MaxReactive + MaxInputs>, MaxReactive> system {};
        for (int r = 0; r < reactiveCount; ++r)
        {
            for (int c = 0; c < reactiveCount; ++c)
                system[r][c] = (r == c ? 1.0 : 0.0) - a(r, c);
            for (int i = 0; i < inputCount; ++i)
                system[r][reactiveCount + i] = b(r, i);
        }
        const bool solved = Eliminate<MaxReactive, MaxReactive + MaxInputs>(system, reactiveCount, reactiveCount + inputCount);
        for (int o = 0; o < outputCount; ++o)
            for (int i = 0; i < inputCount; ++i)
            {
                double sum = d[o][i];
                if (solved)
                    for (int r = 0; r < reactiveCount; ++r)
                        sum += c(o, r) * system[r][reactiveCount + i];
                gains[o][i] = sum;
            }
    }

    // ---- Running it (per sample) ----------------------------------------

    // Computes the first `count` sample offsets C J; call once before reading outputs.
    void ReadyFirst(int count) noexcept
    {
        c.Multiply(history.data(), reactiveCount, offset.data(), (count + 1) / 2);
    }

    // Computes all sample offsets C J; call once before reading outputs.
    void Ready() noexcept
    {
        c.Multiply(history.data(), reactiveCount, offset.data(), (outputCount + 1) / 2);
    }

    // Output o = Offset(o) + sum over i of D(o, i) u_i.
    double Offset(int o) const noexcept { return offset[o]; }
    double D(int o, int i) const noexcept { return d[o][i]; }

    double Output(int o, const double* u) const noexcept
    {
        double y = offset[o];
        for (int i = 0; i < inputCount; ++i)
            y += d[o][i] * u[i];
        return y;
    }

    // Output o evaluated directly from an explicitly saved pre-Advance state.
    double OutputFrom(int o, const double* u, const State& state) const noexcept
    {
        double y = 0.0;
        for (int k = 0; k < reactiveCount; ++k)
            y += c(o, k) * state[k];
        for (int i = 0; i < inputCount; ++i)
            y += d[o][i] * u[i];
        return y;
    }

    // Moves the history on by one sample with this sample's inputs.
    void Advance(const double* u) noexcept
    {
        const int pairs = (reactiveCount + 1) / 2;
        std::array<double, 2 * kReactivePairs> next;
        a.Multiply(history.data(), reactiveCount, next.data(), pairs);
        b.MultiplyAdd(next.data(), u, inputCount, history.data(), pairs);
    }

    // One whole sample: outputs into y, then the history moves on.
    void Process(const double* u, double* y) noexcept
    {
        Ready();
        for (int o = 0; o < outputCount; ++o)
            y[o] = Output(o, u);
        Advance(u);
    }

    int Inputs() const noexcept { return inputCount; }
    // Changes whenever the circuit is discretised anew, so a solver can
    // cache what it takes from C and D.
    int Version() const noexcept { return version; }
    int Outputs() const noexcept { return outputCount; }
    int Reactive() const noexcept { return reactiveCount; }

private:
    struct Resistor
    {
        int a = 0, b = 0;
        double ohms = 1.0;
    };
    struct ReactivePart
    {
        int a = 0, b = 0;
        double value = 0.0; // farads or henries
        double sign = -1.0; // -1 capacitor, +1 inductor
    };
    struct Pot
    {
        double ohms = 0.0;
        Taper taper = Taper::Linear;
        int ccwSide = 0, cwSide = 0;
    };
    struct InputSpec
    {
        bool voltage = false;
        int plus = 0, minus = 0;
        int voltageIndex = -1;
    };
    struct TransformerSpec
    {
        int p1 = 0, p2 = 0, s1 = 0, s2 = 0;
        double turns = 1.0;
    };
    struct OutputSpec
    {
        int plus = 0, minus = 0;
        int sourceCurrent = -1; // a voltage input's index, or -1 for a node voltage
    };

    using Matrix = std::array<std::array<double, kMaxUnknowns + MaxReactive + MaxInputs>, kMaxUnknowns>;

    int AddReactive(int a_, int b_, double value, double sign) noexcept
    {
        if (reactiveCount >= MaxReactive || a_ < 0 || a_ > MaxNodes || b_ < 0 || b_ > MaxNodes
            || !math::IsFinite(value) || !(value > 0.0))
            return -1;
        reactive[reactiveCount] = {a_, b_, value, sign};
        Touch(a_, b_);
        dirty = true;
        return reactiveCount++;
    }

    void Touch(int x, int y) noexcept
    {
        nodeCount = math::Max(nodeCount, math::Max(x, y));
    }

    bool SetPotResistances(const Pot& pot, double position) noexcept
    {
        if (pot.ccwSide < 0 || pot.ccwSide >= resistorCount || pot.cwSide < 0 || pot.cwSide >= resistorCount)
            return false;
        const double fraction = TaperFraction(pot.taper, position);
        const double ccwOhms = math::Max(pot.ohms * fraction, 1.0);
        const double cwOhms = math::Max(pot.ohms * (1.0 - fraction), 1.0);
        if (resistors[pot.ccwSide].ohms == ccwOhms && resistors[pot.cwSide].ohms == cwOhms)
            return false;
        resistors[pot.ccwSide].ohms = ccwOhms;
        resistors[pot.cwSide].ohms = cwOhms;
        return true;
    }

    // Gauss-Jordan elimination with partial pivoting on the first n columns
    // of an n x width augmented matrix; the right-hand columns become the
    // solutions. False when the matrix is singular.
    template <int Rows, int Columns>
    static bool Eliminate(std::array<std::array<double, Columns>, Rows>& m, int n, int width) noexcept
    {
        for (int col = 0; col < n; ++col)
        {
            int pivot = col;
            double best = math::Abs(m[col][col]);
            if (!math::IsFinite(best))
                return false;
            for (int r = col + 1; r < n; ++r)
            {
                const double mag = math::Abs(m[r][col]);
                if (!math::IsFinite(mag))
                    return false;
                if (mag > best)
                {
                    best = mag;
                    pivot = r;
                }
            }
            if (!(best >= 1.0e-300) || !math::IsFinite(best))
                return false;
            if (pivot != col)
                for (int k = col; k < width; ++k)
                {
                    const double t = m[col][k];
                    m[col][k] = m[pivot][k];
                    m[pivot][k] = t;
                }
            const double inverse = 1.0 / m[col][col];
            if (!math::IsFinite(inverse))
                return false;
            const math::Double2 invVec = math::Double2::Splat(inverse);
            int k = col + 1;
            for (; k + 2 <= width; k += 2)
                (math::Double2::Load(&m[col][k]) * invVec).Store(&m[col][k]);
            for (; k < width; ++k)
                m[col][k] *= inverse;
            for (int r = 0; r < n; ++r)
            {
                if (r == col || m[r][col] == 0.0)
                    continue;
                const double factor = m[r][col];
                const math::Double2 factorVec = math::Double2::Splat(factor);
                int c = col + 1;
                for (; c + 2 <= width; c += 2)
                    math::MulSub(math::Double2::Load(&m[r][c]), factorVec, math::Double2::Load(&m[col][c]))
                        .Store(&m[r][c]);
                for (; c < width; ++c)
                    m[r][c] -= factor * m[col][c];
            }
        }
        return true;
    }

    void Discretise() noexcept
    {
        dirty = false;
        ++version;
        const int n = nodeCount + voltageInputCount + transformerCount;
        const int width = n + reactiveCount + inputCount;
        Matrix m;
        for (int r = 0; r < n; ++r)
            for (int k = 0; k < width; ++k)
                m[r][k] = 0.0;

        const auto stamp = [&](int x, int y, double g) {
            if (x > 0)
                m[x - 1][x - 1] += g;
            if (y > 0)
                m[y - 1][y - 1] += g;
            if (x > 0 && y > 0)
            {
                m[x - 1][y - 1] -= g;
                m[y - 1][x - 1] -= g;
            }
        };
        for (int i = 0; i < resistorCount; ++i)
        {
            if (!math::IsFinite(resistors[i].ohms) || !(resistors[i].ohms > 0.0))
                return;
            const double g = 1.0 / resistors[i].ohms;
            if (!math::IsFinite(g))
                return;
            stamp(resistors[i].a, resistors[i].b, g);
        }
        for (int r = 0; r < reactiveCount; ++r)
        {
            const ReactivePart& p = reactive[r];
            if (!math::IsFinite(p.value) || !(p.value > 0.0))
                return;
            const double g = p.sign < 0.0 ? 2.0 * p.value / period : period / (2.0 * p.value);
            if (!math::IsFinite(g))
                return;
            conductance[r] = g;
            stamp(p.a, p.b, g);
            // The history source's current s J leaves through the part from
            // a to b, so it enters the right-hand side as -s J at a, +s J at b.
            if (p.a > 0)
                m[p.a - 1][n + r] -= p.sign;
            if (p.b > 0)
                m[p.b - 1][n + r] += p.sign;
        }
        for (int i = 0; i < inputCount; ++i)
        {
            const InputSpec& in = inputs[i];
            const int column = n + reactiveCount + i;
            if (in.voltage)
            {
                // The source's own current, from plus through the source to
                // minus, is unknown nodeCount + voltageIndex.
                const int row = nodeCount + in.voltageIndex;
                if (in.plus > 0)
                {
                    m[in.plus - 1][row] += 1.0;
                    m[row][in.plus - 1] += 1.0;
                }
                if (in.minus > 0)
                {
                    m[in.minus - 1][row] -= 1.0;
                    m[row][in.minus - 1] -= 1.0;
                }
                m[row][column] = 1.0;
            }
            else
            {
                if (in.plus > 0)
                    m[in.plus - 1][column] += 1.0;
                if (in.minus > 0)
                    m[in.minus - 1][column] -= 1.0;
            }
        }

        for (int t = 0; t < transformerCount; ++t)
        {
            // The primary's current, into p1 and out of p2, is unknown
            // nodeCount + voltageInputCount + t; the secondary carries -turns
            // times it, and the row holds the voltage ratio.
            const TransformerSpec& x = transformers[t];
            const int row = nodeCount + voltageInputCount + t;
            const int ends[4] = {x.p1, x.p2, x.s1, x.s2};
            const double weights[4] = {1.0, -1.0, -x.turns, x.turns};
            for (int e = 0; e < 4; ++e)
                if (ends[e] > 0)
                {
                    m[ends[e] - 1][row] += weights[e];
                    m[row][ends[e] - 1] += weights[e];
                }
        }

        if (!Eliminate<kMaxUnknowns, kMaxUnknowns + MaxReactive + MaxInputs>(m, n, width))
            return; // a floating node: keep the last good discretisation

        // x = X [J; u] with X the solved right-hand columns.
        const auto solved = [&](int unknown, int column) { return unknown < 0 ? 0.0 : m[unknown][n + column]; };
        const auto voltage = [&](int plus, int minus, int column) {
            return solved(plus - 1, column) - solved(minus - 1, column);
        };
        for (int r = 0; r < reactiveCount; ++r)
        {
            const ReactivePart& p = reactive[r];
            const double twoG = 2.0 * conductance[r];
            for (int k = 0; k < reactiveCount; ++k)
                a(r, k) = twoG * voltage(p.a, p.b, k) + (r == k ? p.sign : 0.0);
            for (int i = 0; i < inputCount; ++i)
                b(r, i) = twoG * voltage(p.a, p.b, reactiveCount + i);
        }
        for (int o = 0; o < outputCount; ++o)
        {
            const OutputSpec& out = outputs[o];
            for (int k = 0; k < reactiveCount + inputCount; ++k)
            {
                const double value = out.sourceCurrent >= 0 ? -solved(nodeCount + out.sourceCurrent, k)
                                                            : voltage(out.plus, out.minus, k);
                if (k < reactiveCount)
                    c(o, k) = value;
                else
                    d[o][k - reactiveCount] = value;
            }
        }
    }

    std::array<Resistor, kMaxResistors> resistors {};
    std::array<ReactivePart, MaxReactive> reactive {};
    std::array<Pot, kMaxPots> pots {};
    std::array<InputSpec, MaxInputs> inputs {};
    std::array<OutputSpec, MaxOutputs> outputs {};
    std::array<TransformerSpec, kMaxTransformers> transformers {};
    int resistorCount = 0, reactiveCount = 0, potCount = 0, transformerCount = 0;
    int inputCount = 0, voltageInputCount = 0, outputCount = 0, nodeCount = 0;

    double period = 1.0 / 48000.0;
    bool dirty = true;
    int version = 0;

    static constexpr int kReactivePairs = (MaxReactive + 1) / 2;
    static constexpr int kOutputPairs = (MaxOutputs + 1) / 2;

    std::array<double, MaxReactive> conductance {};
    PairedRows<MaxReactive, MaxReactive> a;
    PairedRows<MaxReactive, MaxInputs> b;
    PairedRows<MaxOutputs, MaxReactive> c;
    std::array<std::array<double, MaxInputs>, MaxOutputs> d {};
    std::array<double, 2 * kReactivePairs> history {};
    std::array<double, 2 * kOutputPairs> offset {};
};

} // namespace protocodus::dsp::circuits
