#pragma once

// Setup-time x86-64 SIMD ISA detection with zero runtime-library dependency
// and zero load-time globals. The freestanding Rack Extension toolchain lacks
// libgcc's CPU cache (`__cpu_indicator_init`). AVX instructions are safe only
// when both CPUID advertises the feature and the OS enables XMM + YMM state
// saving via XGETBV(0).
//
// Gathered from Aculyre and Acukoto's CpuFeatures.h.

namespace protocodus::dsp::math {

inline bool HasAvx2() noexcept
{
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    unsigned int a = 0, b = 0, c = 0, d = 0;
    __asm__ volatile("cpuid" : "=a"(a), "=b"(b), "=c"(c), "=d"(d) : "a"(0u), "c"(0u));
    if (a < 7u)
        return false;
    __asm__ volatile("cpuid" : "=a"(a), "=b"(b), "=c"(c), "=d"(d) : "a"(1u), "c"(0u));
    constexpr unsigned int kRequired = (1u << 27) | (1u << 28); // OSXSAVE, AVX
    if ((c & kRequired) != kRequired)
        return false;
    __asm__ volatile("xgetbv" : "=a"(a), "=d"(d) : "c"(0u));
    if ((a & 6u) != 6u) // OS saves XMM (bit 1) and YMM (bit 2)
        return false;
    __asm__ volatile("cpuid" : "=a"(a), "=b"(b), "=c"(c), "=d"(d) : "a"(7u), "c"(0u));
    return (b & (1u << 5)) != 0u; // AVX2
#else
    return false;
#endif
}

inline bool HasAvx2Fma() noexcept
{
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    if (!HasAvx2())
        return false;
    unsigned int a = 0, b = 0, c = 0, d = 0;
    __asm__ volatile("cpuid" : "=a"(a), "=b"(b), "=c"(c), "=d"(d) : "a"(1u), "c"(0u));
    return (c & (1u << 12)) != 0u; // FMA3
#else
    return false;
#endif
}

} // namespace protocodus::dsp::math
