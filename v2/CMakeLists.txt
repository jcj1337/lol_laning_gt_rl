# The V2 engine: one C++20 source tree built as a native library with tests, a Python
# extension module and a WebAssembly module. Configure through CMakePresets.json after
# `source v2/env.sh`. docs/v2/walkthroughs/s1.md explains this file.
cmake_minimum_required(VERSION 3.25)
project(lanesim VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)  # compile_commands.json, which clang-tidy reads

option(LANESIM_BUILD_TESTS "Build the C++ tests, the benchmark and the replay tool" ON)
option(LANESIM_BUILD_PYTHON "Build the pybind11 extension module" OFF)
option(LANESIM_LTO "Optimize across source files at link time" ON)
set(LANESIM_SANITIZE "" CACHE STRING "Value for -fsanitize=, for example address,undefined")

if(LANESIM_SANITIZE)
  # Sanitizers instrument every source file, the libraries we fetch included, and the
  # linker must add their runtime. So these are global, not per target.
  add_compile_options(-fsanitize=${LANESIM_SANITIZE} -fno-sanitize-recover=all -fno-omit-frame-pointer)
  add_link_options(-fsanitize=${LANESIM_SANITIZE})
elseif(LANESIM_LTO)
  include(CheckIPOSupported)
  check_ipo_supported(RESULT lto_supported OUTPUT lto_message)
  if(lto_supported)
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
  endif()
endif()

# Flags for our own code. An INTERFACE library holds no code. Targets that link it inherit its flags.
add_library(lanesim_flags INTERFACE)
if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
  # /fp:precise: no reordering of float arithmetic, and no fusing of a*b+c.
  target_compile_options(lanesim_flags INTERFACE /W4 /WX /permissive- /utf-8 /fp:precise)
else()
  target_compile_options(lanesim_flags INTERFACE
    -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Werror
    # A float that silently becomes a double changes results. Make it an error.
    -Wdouble-promotion
    # The compiler may fuse a*b+c into one instruction with a different rounding. Forbid it.
    -ffp-contract=off
    # Lets sqrt compile to the single hardware instruction with no call to set errno.
    -fno-math-errno)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND LANESIM_SANITIZE)
    # With a sanitizer, GCC 14 believes that copying a vector of one element reads past its end.
    # Its manual advises against -Werror there. The optimized build keeps the warning as an error.
    target_compile_options(lanesim_flags INTERFACE -Wno-error=array-bounds)
  endif()
endif()
# Bounds-checked standard containers in every build, optimized ones included (decision D-44).
# One definition per standard library: Microsoft's, LLVM's libc++, GNU's libstdc++.
target_compile_definitions(lanesim_flags INTERFACE
  _MSVC_STL_HARDENING=1
  _LIBCPP_HARDENING_MODE=_LIBCPP_HARDENING_MODE_FAST
  _GLIBCXX_ASSERTIONS)

include(FetchContent)

# BLAKE3, the official C implementation, portable code path only. Pinned by tag.
FetchContent_Declare(blake3
  GIT_REPOSITORY https://github.com/BLAKE3-team/BLAKE3.git
  GIT_TAG 1.8.2
  GIT_SHALLOW TRUE
  SOURCE_SUBDIR no-cmake-here)  # we compile three files ourselves instead of using its build
# toml++, a header-only TOML parser. Pinned by tag.
FetchContent_Declare(tomlplusplus
  GIT_REPOSITORY https://github.com/marzer/tomlplusplus.git
  GIT_TAG v3.4.0
  GIT_SHALLOW TRUE
  SOURCE_SUBDIR no-cmake-here)
FetchContent_MakeAvailable(blake3 tomlplusplus)

add_library(blake3 STATIC
  ${blake3_SOURCE_DIR}/c/blake3.c
  ${blake3_SOURCE_DIR}/c/blake3_dispatch.c
  ${blake3_SOURCE_DIR}/c/blake3_portable.c)
target_include_directories(blake3 SYSTEM PUBLIC ${blake3_SOURCE_DIR}/c)
target_compile_definitions(blake3 PRIVATE BLAKE3_NO_SSE2 BLAKE3_NO_SSE41 BLAKE3_NO_AVX2 BLAKE3_NO_AVX512 BLAKE3_USE_NEON=0)
set_target_properties(blake3 PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(lanesim_core STATIC
  engine/core/champion.cpp
  engine/core/combat.cpp
  engine/core/digest.cpp
  engine/core/float_env.cpp
  engine/core/game.cpp
  engine/core/movement.cpp
  engine/core/replay.cpp
  engine/core/ruleset.cpp
  engine/core/ruleset_toml.cpp
  engine/core/state.cpp
  engine/core/targeting.cpp
  engine/core/tick.cpp
  engine/core/view.cpp
  # The full map. It is a part of the core, because both run the same phases.
  engine/rift/rift_game.cpp
  engine/rift/rift_items.cpp
  engine/rift/rift_map.cpp
  engine/rift/rift_monsters.cpp
  engine/rift/rift_replay.cpp
  engine/rift/rift_rules.cpp
  engine/rift/rift_state.cpp
  engine/rift/rift_tick.cpp
  engine/rift/rift_view.cpp
  engine/rift/rift_vision.cpp
  engine/rift/rift_world.cpp)
target_include_directories(lanesim_core PUBLIC engine/core engine/rift)
# SYSTEM: warnings inside the parser's header are not ours to fix.
target_include_directories(lanesim_core SYSTEM PRIVATE ${tomlplusplus_SOURCE_DIR}/include)
target_link_libraries(lanesim_core PRIVATE lanesim_flags blake3)
set_target_properties(lanesim_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

# The scripted controllers, outside the core (design.md section 5.1).
add_library(lanesim_bots STATIC engine/bots/bots.cpp engine/bots/rift_bots.cpp engine/bots/rift_shop.cpp)
target_include_directories(lanesim_bots PUBLIC engine/bots)
target_link_libraries(lanesim_bots PUBLIC lanesim_core PRIVATE lanesim_flags)
set_target_properties(lanesim_bots PROPERTIES POSITION_INDEPENDENT_CODE ON)

# The learning interface, outside the core: observations, actions, episodes, and many
# games stepped together (docs/v2/learning_interface.md). The browser build has no threads,
# so it leaves the batch out.
add_library(lanesim_env STATIC
  engine/env/observation.cpp engine/env/lane_env.cpp engine/env/rift_observation.cpp engine/env/rift_record.cpp)
if(NOT EMSCRIPTEN)
  find_package(Threads REQUIRED)
  target_sources(lanesim_env PRIVATE engine/env/worker_pool.cpp engine/env/vec_env.cpp engine/env/rift_env.cpp)
  target_link_libraries(lanesim_env PUBLIC Threads::Threads)
endif()
target_include_directories(lanesim_env PUBLIC engine/env)
target_link_libraries(lanesim_env PUBLIC lanesim_core lanesim_bots PRIVATE lanesim_flags)
set_target_properties(lanesim_env PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(LANESIM_BUILD_TESTS)
  enable_testing()
  add_subdirectory(engine/tests)

  add_executable(lanesim_replay apps/replay_tool.cpp)
  target_include_directories(lanesim_replay PRIVATE engine/tests)
  target_link_libraries(lanesim_replay PRIVATE lanesim_core lanesim_flags)
  add_executable(lanesim_rift apps/rift_tool.cpp)
  target_link_libraries(lanesim_rift PRIVATE lanesim_core lanesim_bots lanesim_flags)
  if(EMSCRIPTEN)
    target_link_options(lanesim_replay PRIVATE -sNODERAWFS=1)
    target_link_options(lanesim_rift PRIVATE -sNODERAWFS=1 -sSTACK_SIZE=1MB -sALLOW_MEMORY_GROWTH=1)
  else()
    add_executable(lanesim_bench apps/bench.cpp)
    target_link_libraries(lanesim_bench PRIVATE lanesim_core lanesim_bots lanesim_flags)
    # What the learning interface costs beside the tick (criterion B2 of learning_interface.md).
    add_executable(lanesim_env_bench apps/env_bench.cpp)
    target_link_libraries(lanesim_env_bench PRIVATE lanesim_env lanesim_flags)
    # The full map, scene by scene (docs/v2/rift_benchmark.md).
    add_executable(lanesim_rift_bench apps/rift_bench.cpp)
    target_link_libraries(lanesim_rift_bench PRIVATE lanesim_env lanesim_flags)
  endif()
endif()

if(EMSCRIPTEN)
  add_subdirectory(bindings/wasm)
endif()

if(LANESIM_BUILD_PYTHON)
  add_subdirectory(bindings/python)
endif()
