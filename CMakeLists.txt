cmake_minimum_required(VERSION 3.22)

# The library's version. A change that moves any product's output bumps it;
# products pin a commit, so nothing reaches them until they advance the pin.
project(ProtocodusDSP VERSION 0.102.0 LANGUAGES CXX)

# Header-only: a product links this target (CMake) or adds Source/ to its
# include path (the Rack's build45.py), and includes
# "ProtocodusDSP/<Folder>/<Header>.h". Never put a subfolder of Source/ on an
# include path: a header could then shadow a C library header on a disk that
# ignores case.
add_library(ProtocodusDSP INTERFACE)
add_library(Protocodus::DSP ALIAS ProtocodusDSP)
target_include_directories(ProtocodusDSP INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/Source")
target_compile_features(ProtocodusDSP INTERFACE cxx_std_17)

# Everything below is the library's own checks, built only when it is the
# top-level project: a product that adds it as a subdirectory gets the target
# above and nothing else.
if(NOT PROJECT_IS_TOP_LEVEL)
    return()
endif()

include(CTest)
option(PROTOCODUSDSP_ENABLE_SANITIZERS "Build the checks under ASan and UBSan (Clang or GCC)" OFF)
option(PROTOCODUSDSP_USE_SCALAR_LANES "Force scalar lane fallback across all runtime tests" OFF)

if(PROTOCODUSDSP_USE_SCALAR_LANES)
    target_compile_definitions(ProtocodusDSP INTERFACE PROTOCODUSDSP_SCALAR_LANES)
endif()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

if(PROTOCODUSDSP_ENABLE_SANITIZERS)
    # float-cast-overflow is not part of undefined: it catches a NaN or an
    # out-of-range double cast to a table index.
    add_compile_options(-fsanitize=address,undefined,float-cast-overflow -fno-sanitize-recover=all -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address,undefined,float-cast-overflow)
endif()

find_package(Python3 COMPONENTS Interpreter)

file(GLOB_RECURSE PROTOCODUSDSP_HEADERS CONFIGURE_DEPENDS
     RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}/Source"
     "${CMAKE_CURRENT_SOURCE_DIR}/Source/ProtocodusDSP/*.h")

# One translation unit that includes every header, compiled the way the Rack
# toolchain compiles a device: C++17, no builtins, no exceptions, no RTTI,
# every warning an error. A new header is covered as soon as it exists.
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    set(PROTOCODUSDSP_ALL_HEADERS "")
    foreach(header IN LISTS PROTOCODUSDSP_HEADERS)
        string(APPEND PROTOCODUSDSP_ALL_HEADERS "#include \"${header}\"\n")
    endforeach()
    file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/IncludeAll.h"
         CONTENT "#pragma once\n${PROTOCODUSDSP_ALL_HEADERS}")
    file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/IncludeAll.cpp"
         CONTENT "#include \"IncludeAll.h\"\nint protocodusDspIncludeAll() { return 0; }\n")
    add_library(ProtocodusDSPCxx17 OBJECT
        "${CMAKE_CURRENT_BINARY_DIR}/IncludeAll.cpp"
        "Tests/FreestandingGate.cpp")
    target_link_libraries(ProtocodusDSPCxx17 PRIVATE ProtocodusDSP)
    target_include_directories(ProtocodusDSPCxx17 PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
    set_target_properties(ProtocodusDSPCxx17 PROPERTIES
        CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
    target_compile_options(ProtocodusDSPCxx17 PRIVATE
        -Wall -Wextra -Werror -fno-exceptions -fno-rtti -fno-builtin)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        target_compile_options(ProtocodusDSPCxx17 PRIVATE -Wglobal-constructors -Wexit-time-destructors)
    endif()
    if(PROTOCODUSDSP_ENABLE_SANITIZERS)
        target_compile_options(ProtocodusDSPCxx17 PRIVATE -fno-sanitize=all)
    endif()

    # Again with Simd.h's arrays, which compilers without GNU vectors (MSVC,
    # for the plug-ins) get.
    add_library(ProtocodusDSPScalarLanes OBJECT
        "${CMAKE_CURRENT_BINARY_DIR}/IncludeAll.cpp"
        "Tests/FreestandingGate.cpp")
    target_link_libraries(ProtocodusDSPScalarLanes PRIVATE ProtocodusDSP)
    target_include_directories(ProtocodusDSPScalarLanes PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
    set_target_properties(ProtocodusDSPScalarLanes PROPERTIES
        CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
    target_compile_options(ProtocodusDSPScalarLanes PRIVATE
        -Wall -Wextra -Werror -fno-exceptions -fno-rtti -fno-builtin)
    if(PROTOCODUSDSP_ENABLE_SANITIZERS)
        target_compile_options(ProtocodusDSPScalarLanes PRIVATE -fno-sanitize=all)
    endif()
    target_compile_definitions(ProtocodusDSPScalarLanes PRIVATE PROTOCODUSDSP_SCALAR_LANES)

    # The Rack's SDK refuses a global whose value is computed when the device
    # loads (a namespace-scope constant that needs std::exp, say), and GCC
    # does not warn about one; Clang's -Wglobal-constructors checks that at
    # build time on ProtocodusDSPCxx17. When built with Clang, this test audits
    # the emitted ProtocodusDSPCxx17 objects for zero __mod_init_func/.init_array
    # sections without recompiling FreestandingGate.cpp a second time; on GCC,
    # it falls back to compiling FreestandingGate.cpp with clang++ if present.
    # Separately, FreestandingSymbols compiles FreestandingGate.cpp with
    # -Wglobal-constructors -Wexit-time-destructors when clang++ is available
    # (dual-arch on macOS, host arch on Linux).
    find_program(PROTOCODUSDSP_CLANGXX NAMES clang++)
    if(BUILD_TESTING)
        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND Python3_FOUND)
            add_test(NAME ProtocodusDSP.NoLoadTimeGlobals
                     COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/Tools/check_freestanding_symbols.py"
                             --load-time-only --objects $<TARGET_OBJECTS:ProtocodusDSPCxx17>
                     COMMAND_EXPAND_LISTS)
            set_tests_properties(ProtocodusDSP.NoLoadTimeGlobals PROPERTIES LABELS unit)
        elseif(PROTOCODUSDSP_CLANGXX)
            add_test(NAME ProtocodusDSP.NoLoadTimeGlobals
                     COMMAND "${PROTOCODUSDSP_CLANGXX}" -std=c++17 -O2 -c
                             -fno-builtin -fno-exceptions -fno-rtti
                             -Wall -Wextra -Werror -Wglobal-constructors -Wexit-time-destructors
                             "-I${CMAKE_CURRENT_SOURCE_DIR}/Source"
                             "-I${CMAKE_CURRENT_BINARY_DIR}"
                             "${CMAKE_CURRENT_SOURCE_DIR}/Tests/FreestandingGate.cpp"
                             -o "${CMAKE_CURRENT_BINARY_DIR}/FreestandingGate.NoLoadTimeGlobals.o")
            set_tests_properties(ProtocodusDSP.NoLoadTimeGlobals PROPERTIES LABELS unit)
        endif()
    endif()
endif()

# Each folder of Source/ProtocodusDSP has a primary test suite
# Tests/<Folder>Tests.cpp (with optional sub-suites such as AmpsPowerAmp and
# AmpsBassAmp for parallel CTest execution), registered as ProtocodusDSP.<Suite>
# in the unit tier.
function(protocodusdsp_suite folder)
    add_executable(ProtocodusDSP${folder}Tests "Tests/${folder}Tests.cpp")
    target_link_libraries(ProtocodusDSP${folder}Tests PRIVATE ProtocodusDSP)
    target_include_directories(ProtocodusDSP${folder}Tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/Tests")
    set_target_properties(ProtocodusDSP${folder}Tests PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    if(BUILD_TESTING)
        add_test(NAME ProtocodusDSP.${folder} COMMAND ProtocodusDSP${folder}Tests)
        set_tests_properties(ProtocodusDSP.${folder} PROPERTIES LABELS unit)
    endif()
endfunction()

protocodusdsp_suite(Math)
protocodusdsp_suite(Filters)
protocodusdsp_suite(Control)
protocodusdsp_suite(Effects)
protocodusdsp_suite(Envelopes)
protocodusdsp_suite(Oversampling)
protocodusdsp_suite(Dynamics)
protocodusdsp_suite(Circuits)
protocodusdsp_suite(Semiconductors)
protocodusdsp_suite(Tubes)
protocodusdsp_suite(Amps)
protocodusdsp_suite(AmpsPowerAmp)
protocodusdsp_suite(AmpsBassAmp)
protocodusdsp_suite(Tape)
protocodusdsp_suite(Speakers)
protocodusdsp_suite(Microphones)
protocodusdsp_suite(Pickups)
protocodusdsp_suite(Reverbs)
protocodusdsp_suite(Rigs)
protocodusdsp_suite(Spectral)
protocodusdsp_suite(Waveshapers)
protocodusdsp_suite(Oscillators)
protocodusdsp_suite(Modal)
protocodusdsp_suite(Physics)
protocodusdsp_suite(Spatial)
protocodusdsp_suite(Timing)

# Speed against the C library, for choosing between implementations. A
# development-machine figure, never a pass or fail.
add_executable(ProtocodusDSPBenchmark Tools/Benchmark.cpp)
target_link_libraries(ProtocodusDSPBenchmark PRIVATE ProtocodusDSP)
set_target_properties(ProtocodusDSPBenchmark PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)

# The README's index must name every header, and every header it names must
# exist, so the index always says exactly what the library holds.
if(BUILD_TESTING AND Python3_FOUND)
    add_test(NAME ProtocodusDSP.Index
             COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/Tests/check_index.py"
                     "${CMAKE_CURRENT_SOURCE_DIR}")
    set_tests_properties(ProtocodusDSP.Index PROPERTIES LABELS unit)

    # Generated tables must be what their generator writes now.
    add_test(NAME ProtocodusDSP.MathTables
             COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/Tools/generate_math_tables.py"
                     --check "${CMAKE_CURRENT_SOURCE_DIR}")
    set_tests_properties(ProtocodusDSP.MathTables PROPERTIES LABELS unit)
    add_test(NAME ProtocodusDSP.BlepTable
             COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/Tools/generate_blep_table.py"
                     --check "${CMAKE_CURRENT_SOURCE_DIR}")
    set_tests_properties(ProtocodusDSP.BlepTable PROPERTIES LABELS unit)
    add_test(NAME ProtocodusDSP.GaussianAperture
             COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/Tools/generate_gaussian_aperture.py"
                     --check)
    set_tests_properties(ProtocodusDSP.GaussianAperture PROPERTIES LABELS unit)

    # Freestanding symbol & load-time-initializer gate on instantiated codegen
    # across all 24 domains (both vector and scalar-lanes; dual-arch on macOS).
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        set(PROTOCODUSDSP_FREESTANDING_CXX "${CMAKE_CXX_COMPILER}")
        if(PROTOCODUSDSP_CLANGXX)
            set(PROTOCODUSDSP_FREESTANDING_CXX "${PROTOCODUSDSP_CLANGXX}")
        endif()
        add_test(NAME ProtocodusDSP.FreestandingSymbols
                 COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/Tools/check_freestanding_symbols.py"
                         --repo-root "${CMAKE_CURRENT_SOURCE_DIR}"
                         --include-dir "${CMAKE_CURRENT_BINARY_DIR}"
                         --cxx "${PROTOCODUSDSP_FREESTANDING_CXX}")
        set_tests_properties(ProtocodusDSP.FreestandingSymbols PROPERTIES LABELS unit)
    endif()
endif()
