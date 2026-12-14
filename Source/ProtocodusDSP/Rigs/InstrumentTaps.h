#pragma once

#include "ProtocodusDSP/Rigs/AmpStage.h"

namespace protocodus::dsp::rigs {

// One pass through the strings supplies both the wired instrument and
// optional open-circuit coil voltages. The outer two indices are always
// neck (or split P) and bridge. A two-coil instrument omits the middle.
struct InstrumentTaps
{
    AmpTaps rig;
    StereoTap stringMic;
    std::array<StereoTap, 3> pickups {};

    InstrumentTaps Offset(int n) const noexcept
    {
        return {rig.Offset(n), stringMic.Offset(n),
                {pickups[0].Offset(n), pickups[1].Offset(n), pickups[2].Offset(n)}};
    }

    template<std::size_t N>
    std::array<float*, N> Coils(bool right, bool single) const noexcept
    {
        static_assert(N == 2 || N == 3);
        std::array<float*, N> result {};
        for (std::size_t k = 0; k < N; ++k)
        {
            const StereoTap& pair = pickups[k == N - 1 ? 2 : k];
            result[k] = right || (single && !pair.left) ? pair.right : pair.left;
        }
        return result;
    }

    void MirrorCoils(int n) const noexcept
    {
        for (const auto& pair : pickups)
            if (pair.left && pair.right)
                for (int i = 0; i < n; ++i)
                    pair.right[i] = pair.left[i];
    }
};

// Copy the jack's FIR design at prepare time. Each pickup needs its own
// history, but a disconnected output does no filtering.
template<std::size_t N, class First, class Second>
class PickupRecorder
{
public:
    using Buffers = std::array<float*, N>;

    void Prepare(const First& first, const Second& second) noexcept
    {
        first_.fill(first);
        second_.fill(second);
        Reset();
    }
    void Reset() noexcept
    {
        active_.fill(false);
        for (auto& f : first_) f.Reset();
        for (auto& f : second_) f.Reset();
    }
    bool Begin(const Buffers& buffers) noexcept
    {
        bool any = false;
        for (std::size_t k = 0; k < N; ++k)
        {
            if (active_[k] && !buffers[k])
            {
                first_[k].Reset();
                second_[k].Reset();
            }
            active_[k] = buffers[k] != nullptr;
            any |= active_[k];
        }
        return any;
    }
    void Push(const Buffers& buffers, int i, int sub, int factor, const float (&emf)[N]) noexcept
    {
        if (i < 0 || (factor != 1 && factor != 2 && factor != 4) || sub < 0 || sub >= factor)
            return;
        for (std::size_t k = 0; k < N; ++k)
        {
            if (!buffers[k]) continue;
            const float x = math::IsFinite(emf[k]) ? emf[k] : 0.0f;
            if (factor == 1)
            {
                buffers[k][i] = x;
                continue;
            }
            auto& v = values_[k];
            v[static_cast<std::size_t>(sub)] = x;
            if (sub + 1 != factor) continue;
            if (factor == 4)
            {
                v[0] = second_[k].Decimate(v[0], v[1]);
                v[1] = second_[k].Decimate(v[2], v[3]);
            }
            buffers[k][i] = first_[k].Decimate(v[0], v[1]);
        }
    }

private:
    std::array<First, N> first_ {};
    std::array<Second, N> second_ {};
    std::array<bool, N> active_ {};
    std::array<std::array<float, 4>, N> values_ {};
};

} // namespace protocodus::dsp::rigs
