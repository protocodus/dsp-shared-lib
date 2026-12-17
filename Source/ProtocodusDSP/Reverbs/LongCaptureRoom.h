#pragma once

#include "ProtocodusDSP/Reverbs/AcousticCaptureRoom.h"

namespace protocodus::dsp::reverbs {

// Native-grid version for the lyre and koto. Their fully wet room uses a
// 1.1 s RT60 at DC and 0.45 s at 4 kHz. Directional reflections and the
// 150 Hz wet-side filter share the guitar/ukulele's image-source geometry.
class LongCaptureRoom : private AcousticCaptureRoomCore<true>
{
    friend struct AcousticCaptureRoomTestAccess;

    // The previous room returns -1.378 dB on a 1 kHz-weighted stereo impulse
    // at 48 kHz. This room before trim returns -0.278 dB. Match that balance
    // at the wet return without changing the feedback decay or image gains.
    static constexpr double kReturnTrim = 0.881048873008014; // -1.10 dB
    Calibration calibration {};

public:
    using AcousticCaptureRoomCore<true>::SetUseParaunitaryScatter;
    using AcousticCaptureRoomCore<true>::UseParaunitaryScatter;
    using AcousticCaptureRoomCore<true>::SetUseComplementaryDiffuser;
    using AcousticCaptureRoomCore<true>::UseComplementaryDiffuser;
    using AcousticCaptureRoomCore<true>::ScatterMeanDelay;

    void Prepare(double rate, const LongCaptureRoom* prepared = nullptr) noexcept
    {
        if (!(rate >= 22050.0 && rate <= 192000.0))
            rate = 48000.0;
        if (prepared && prepared->calibration.rate == rate
            && prepared->calibration.scatter == UseParaunitaryScatter()
            && prepared->calibration.lattice == UseComplementaryDiffuser())
            calibration = prepared->calibration;
        prepareWetCalibrated(rate, rate, 0, true, true, &calibration);
    }
    void Reset() noexcept { resetWet(); }

    void Process(double input, double& left, double& right) noexcept
    {
        if (!prepared)
        {
            left = right = 0.0;
            return;
        }
        if (!math::IsFinite(input))
            input = 0.0;
        else
            input = math::Clamp(input, -1.0e18, 1.0e18);
        if (!active && input == 0.0)
        {
            left = right = 0.0;
            return;
        }
        active = true;
        step(filterInput(static_cast<float>(input)));
        const double mid = 0.5 * (static_cast<double>(currentLeft) + currentRight);
        const double side = coherentSide(0.5f * (currentLeft - currentRight));
        left = kReturnTrim * (mid + side);
        right = kReturnTrim * (mid - side);
    }
};

} // namespace protocodus::dsp::reverbs
