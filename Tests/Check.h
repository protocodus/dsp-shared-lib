#pragma once

// The always-on check every suite uses: it runs in Release builds, where
// assert() does not, prints what failed and where, and the suite's exit
// status is the number of failures.

#include <cstdio>

namespace protocodus::dsp::testing {

inline int& Failures() noexcept
{
    static int failures = 0;
    return failures;
}

inline void Check(bool passed, const char* what, const char* file, int line)
{
    if (passed)
        return;
    ++Failures();
    std::fprintf(stderr, "%s:%d: check failed: %s\n", file, line, what);
}

inline int Finish(const char* suite)
{
    if (Failures() == 0)
        std::printf("%s: all checks passed\n", suite);
    else
        std::fprintf(stderr, "%s: %d check(s) failed\n", suite, Failures());
    return Failures() == 0 ? 0 : 1;
}

} // namespace protocodus::dsp::testing

#define CHECK(condition) ::protocodus::dsp::testing::Check((condition), #condition, __FILE__, __LINE__)
