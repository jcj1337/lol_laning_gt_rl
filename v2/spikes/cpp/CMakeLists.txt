# S0 C++ feasibility spike. Throwaway code, like everything under v2/spikes/.
# Configure through the presets in CMakePresets.json after `source env.sh`.
cmake_minimum_required(VERSION 3.25)
project(lanesim_cpp_spike LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)  # compile_commands.json, which clang-tidy reads

option(TOY_BUILD_PYTHON "Build the pybind11 extension module" OFF)
option(TOY_HARDENED "Bounds-check standard containers in optimized builds" OFF)
option(TOY_LTO "Optimize across source files at link time" ON)
set(TOY_SANITIZE "" CACHE STRING "Value for -fsanitize=, for example address,undefined")

if(TOY_SANITIZE)
  # Sanitizers instrument every source file, the hash library included, and the linker
  # must add their runtime. So these are global, not per target.
  add_compile_options(-fsanitize=${TOY_SANITIZE} -fno-sanitize-recover=all -fno-omit-frame-pointer)
  add_link_options(-fsanitize=${TOY_SANITIZE})
elseif(TOY_LTO)
  include(CheckIPOSupported)
  check_ipo_supported(RESULT lto_supported OUTPUT lto_message)
  if(lto_supported)
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
  endif()
endif()

# Flags for our own code. An INTERFACE library holds no code. Targets that link it inherit its flags.
add_library(toy_flags INTERFACE)
if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
  # /fp:precise: no reordering of float arithmetic. It has not fused a*b+c since Visual Studio 2022.
  target_compile_options(toy_flags INTERFACE /W4 /WX /permissive- /utf-8 /fp:precise)
else()
  target_compile_options(toy_flags INTERFACE
    -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Werror
    # A float that silently becomes a double changes results. Make it an error.
    -Wdouble-promotion
    # Clang may fuse a*b+c into one instruction with a different rounding. Forbid it.
    -ffp-contract=off
    # Lets sqrt compile to the single hardware instruction with no call to set errno.
    -fno-math-errno)
endif()
# For experiments only, such as showing that -ffast-math changes the digests. Applied last, so it overrides.
set(TOY_EXTRA_FLAGS "" CACHE STRING "Extra compiler flags for our own code")
separate_arguments(toy_extra_flags NATIVE_COMMAND "${TOY_EXTRA_FLAGS}")
target_compile_options(toy_flags INTERFACE ${toy_extra_flags})
if(TOY_HARDENED)
  target_compile_definitions(toy_flags INTERFACE
    _MSVC_STL_HARDENING=1
    _LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_FAST)
endif()

# BLAKE3, the official C implementation, portable code path only. Pinned by tag.
include(FetchContent)
FetchContent_Declare(blake3
  GIT_REPOSITORY https://github.com/BLAKE3-team/BLAKE3.git
  GIT_TAG 1.8.2
  GIT_SHALLOW TRUE
  SOURCE_SUBDIR no-cmake-here)  # we compile three files ourselves instead of using its build
FetchContent_MakeAvailable(blake3)
add_library(blake3 STATIC
  ${blake3_SOURCE_DIR}/c/blake3.c
  ${blake3_SOURCE_DIR}/c/blake3_dispatch.c
  ${blake3_SOURCE_DIR}/c/blake3_portable.c)
target_include_directories(blake3 PUBLIC ${blake3_SOURCE_DIR}/c)
target_compile_definitions(blake3 PRIVATE BLAKE3_NO_SSE2 BLAKE3_NO_SSE41 BLAKE3_NO_AVX2 BLAKE3_NO_AVX512 BLAKE3_USE_NEON=0)

add_library(toy STATIC toy/toy.cpp)
target_include_directories(toy PUBLIC toy)
target_link_libraries(toy PRIVATE toy_flags blake3)
set_target_properties(toy PROPERTIES POSITION_INDEPENDENT_CODE ON)

set(RECORDED_RUST_DIGESTS ${CMAKE_CURRENT_SOURCE_DIR}/../../../artifacts/v2/s0/toy_digests_native.txt)
enable_testing()

add_executable(toy_digests apps/digests.cpp)
target_link_libraries(toy_digests PRIVATE toy toy_flags)

add_executable(toy_tests tests/toy_tests.cpp)
target_include_directories(toy_tests PRIVATE apps)
target_link_libraries(toy_tests PRIVATE toy toy_flags)
add_test(NAME toy_tests COMMAND toy_tests ${RECORDED_RUST_DIGESTS})

if(TOY_SANITIZE)
  add_executable(sanitizer_canary tests/sanitizer_canary.cpp)
  target_link_libraries(sanitizer_canary PRIVATE toy toy_flags)
  set(canary_modes heap-overflow use-after-free signed-overflow float-to-int array-index)
  if(TOY_SANITIZE MATCHES "float-divide-by-zero")
    list(APPEND canary_modes divide-by-zero)
  endif()
  foreach(mode IN LISTS canary_modes)
    add_test(NAME canary_${mode} COMMAND ${CMAKE_COMMAND} "-DEMULATOR=${CMAKE_CROSSCOMPILING_EMULATOR}"
      -DPROGRAM=$<TARGET_FILE:sanitizer_canary> -DMODE=${mode} -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/expect_failure.cmake)
  endforeach()
endif()

if(EMSCRIPTEN)
  # The browser build is single-threaded. Node runs the test program, so it may read the recorded file.
  target_compile_definitions(toy_tests PRIVATE TOY_NO_THREADS)
  target_link_options(toy_tests PRIVATE -sNODERAWFS=1)

  add_executable(toy_wasm wasm/exports.cpp)
  target_link_libraries(toy_wasm PRIVATE toy toy_flags)
  target_link_options(toy_wasm PRIVATE --no-entry -sSTANDALONE_WASM=1)
  set_target_properties(toy_wasm PROPERTIES OUTPUT_NAME toy_cpp SUFFIX .wasm)
else()
  find_package(Threads REQUIRED)
  target_sources(toy PRIVATE toy/worker_pool.cpp)
  target_link_libraries(toy PUBLIC Threads::Threads)

  add_executable(toy_bench apps/bench.cpp)
  target_link_libraries(toy_bench PRIVATE toy toy_flags)
endif()

if(TOY_BUILD_PYTHON)
  find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
  find_package(pybind11 3 CONFIG REQUIRED)
  pybind11_add_module(lanesim_spike_cpp py/module.cpp)
  target_link_libraries(lanesim_spike_cpp PRIVATE toy toy_flags)
  install(TARGETS lanesim_spike_cpp DESTINATION .)
endif()
