#pragma once

#include "ProtocodusDSP/Circuits/PiezoPreamp.h"

#include <array>
#include <vector>

namespace protocodus::dsp::circuits {
struct PiezoPreampTestAccess
{
    // C3's, C4's and C5's voltages (C4 and C5 seven samples back, with the
    // output) and U1B's clipped output seven samples back.
    static std::array<double, 4> SlowStates(const PiezoPreamp& engine)
    {
        return { engine.piezoC3_, engine.piezoC4_, engine.piezoC5_, engine.piezoLastStage_ };
    }
    static std::vector<double> States(const PiezoPreamp& engine)
    {
        std::vector<double> all { engine.piezoFrontW_, engine.piezoFrontC2_,
            engine.piezoLastOpen_, engine.piezoLastClamp_, engine.piezoC3_,
            engine.piezoC4_, engine.piezoC5_, engine.piezoLastBuffer_,
            engine.piezoLastStage_, engine.piezoOutputVolts_ };
        all.insert(all.end(), engine.piezoDrive_.begin(), engine.piezoDrive_.end());
        all.insert(all.end(), engine.piezoStage_.begin(), engine.piezoStage_.end());
        return all;
    }
    static double FreeDrive(const PiezoPreamp& p) { return p.piezoDrive_[3]; }
    static double InputClamp(const PiezoPreamp& p) { return p.piezoLastClamp_; }
    static double LastBuffer(const PiezoPreamp& p) { return p.piezoLastBuffer_; }
    static double LastStage(const PiezoPreamp& p) { return p.piezoLastStage_; }
};
} // namespace protocodus::dsp::circuits
