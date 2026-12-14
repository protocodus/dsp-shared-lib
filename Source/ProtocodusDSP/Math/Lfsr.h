#pragma once

// Compile-time O(log k) jump-ahead for linear and affine GF(2) shift registers
// (up to 31 bits of state), built via matrix squaring at compile time.
//
// Extracted from Reboot (Chips/Lfsr.h).
//
// A shift register whose step is affine over GF(2) (XOR taps, optional NOT
// feedback such as XNOR, and optional constant bit injection) is represented
// in homogeneous form by attaching bit 31 = 1 to the 31-bit state:
//   next = step(0) ^ XOR_{i where bit i of state is 1} (step(1 << i) ^ step(0)).
// Precomputing M^(2^p) for p = 0 .. Powers-1 at compile time advances any
// state by k steps in O(log k) with zero runtime table initialization and zero
// load-time globals. For k >= 2^Powers, the upper bits square dynamically so
// even 64-bit jumps up to UINT64_MAX remain strictly O(log k).
//
// Header-only C++17, zero <cmath>/<cstring>/<vector>, constexpr, alignof <= 8.

#include <cstdint>

namespace protocodus::dsp::math {

using LfsrStepFn = std::uint32_t (*)(std::uint32_t);

template <int Powers = 40>
class LfsrJumpT
{
    static_assert(Powers >= 1 && Powers <= 62, "LfsrJumpT Powers must lie in [1, 62]");

public:
    static constexpr int kPowers = Powers;
    // Bit 31 carries the homogeneous constant 1, supporting affine (e.g. XNOR) steps.
    static constexpr std::uint32_t kOne = 0x80000000u;
    static constexpr std::uint32_t kStateMask = 0x7fffffffu;

    // Builds the transition matrix M and its power-of-two squares M^(2^p) from
    // any affine GF(2) step function on <= 31 state bits.
    template <typename StepFn>
    explicit constexpr LfsrJumpT(StepFn step) noexcept
        : m_ {}
    {
        const std::uint32_t zero = static_cast<std::uint32_t>(step(0u)) & kStateMask;
        for (int i = 0; i < 31; ++i)
            m_[0][i] = (static_cast<std::uint32_t>(step(1u << i)) & kStateMask) ^ zero;
        m_[0][31] = zero | kOne;

        for (int p = 1; p < kPowers; ++p)
            Square(m_[p - 1], m_[p]);
    }

    // Advances a <= 31-bit register state by `steps` iterations in O(log steps).
    [[nodiscard]] constexpr std::uint32_t Advance(std::uint32_t state, std::uint64_t steps) const noexcept
    {
        std::uint32_t s = (state & kStateMask) | kOne;
        for (int p = 0; p < kPowers && steps != 0ull; ++p, steps >>= 1)
        {
            if (steps & 1ull)
                s = Apply(m_[p], s);
        }
        if (steps != 0ull)
        {
            std::uint32_t cur[32] {};
            std::uint32_t next[32] {};
            Square(m_[kPowers - 1], cur); // cur = M^(2^kPowers)
            while (steps != 0ull)
            {
                if (steps & 1ull)
                    s = Apply(cur, s);
                steps >>= 1;
                if (steps != 0ull)
                {
                    Square(cur, next);
                    for (int i = 0; i < 32; ++i)
                        cur[i] = next[i];
                }
            }
        }
        return s & kStateMask;
    }

    // Applies a single step M^1 (useful for verifying table parity).
    [[nodiscard]] constexpr std::uint32_t StepOnce(std::uint32_t state) const noexcept
    {
        return Apply(m_[0], (state & kStateMask) | kOne) & kStateMask;
    }

private:
    static constexpr std::uint32_t Apply(const std::uint32_t (&cols)[32], std::uint32_t v) noexcept
    {
        std::uint32_t out = 0u;
        for (int i = 0; v != 0u; ++i, v >>= 1)
        {
            if (v & 1u)
                out ^= cols[i];
        }
        return out;
    }

    static constexpr void Square(const std::uint32_t (&in)[32], std::uint32_t (&out)[32]) noexcept
    {
        for (int i = 0; i < 32; ++i)
            out[i] = Apply(in, in[i]);
    }

    std::uint32_t m_[kPowers][32];
};

using LfsrJump = LfsrJumpT<40>;

} // namespace protocodus::dsp::math
