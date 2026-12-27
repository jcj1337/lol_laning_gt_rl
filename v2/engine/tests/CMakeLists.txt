# doctest, a single-header test framework. Pinned by tag.
FetchContent_Declare(doctest
  GIT_REPOSITORY https://github.com/doctest/doctest.git
  GIT_TAG v2.4.12
  GIT_SHALLOW TRUE
  SOURCE_SUBDIR no-cmake-here)
FetchContent_MakeAvailable(doctest)

add_executable(lanesim_tests
  main.cpp
  test_bots.cpp
  test_champions.cpp
  test_combat.cpp
  test_commands.cpp
  test_determinism.cpp
  test_env.cpp
  test_float_env.cpp
  test_golden.cpp
  test_movement.cpp
  test_properties.cpp
  test_replay.cpp
  test_ruleset.cpp
  test_snapshot.cpp
  test_symmetry.cpp
  test_targeting.cpp
  test_towers.cpp
  test_waves.cpp)
target_include_directories(lanesim_tests SYSTEM PRIVATE ${doctest_SOURCE_DIR})
target_compile_definitions(lanesim_tests PRIVATE LANESIM_RULESET_PATH="${PROJECT_SOURCE_DIR}/data/ruleset.toml")
target_link_libraries(lanesim_tests PRIVATE lanesim_core lanesim_bots lanesim_env lanesim_flags)
if(EMSCRIPTEN)
  # Node runs the test program, so it may read the ruleset file from disk.
  # Memory may grow: the sanitizer build keeps freed memory aside and needs more than the fixed default.
  target_link_options(lanesim_tests PRIVATE -sNODERAWFS=1 -sSTACK_SIZE=1MB -sALLOW_MEMORY_GROWTH=1)
else()
  find_package(Threads REQUIRED)
  target_sources(lanesim_tests PRIVATE test_threads.cpp test_vec_env.cpp)
  target_link_libraries(lanesim_tests PRIVATE Threads::Threads)
endif()
add_test(NAME lanesim_tests COMMAND lanesim_tests)

# The canary commits one deliberate error per mode. CTest passes only if the program is stopped.
add_executable(safety_canary safety_canary.cpp)
target_link_libraries(safety_canary PRIVATE lanesim_core lanesim_flags)
if(NOT EMSCRIPTEN)
  target_link_libraries(safety_canary PRIVATE Threads::Threads)
endif()
set(canary_modes array-index)  # caught by the bounds-checked containers in every build
if(LANESIM_SANITIZE MATCHES "address")
  list(APPEND canary_modes heap-overflow use-after-free)
endif()
if(LANESIM_SANITIZE MATCHES "undefined")
  list(APPEND canary_modes signed-overflow float-to-int)
endif()
if(LANESIM_SANITIZE MATCHES "float-divide-by-zero")
  list(APPEND canary_modes divide-by-zero)
endif()
if(LANESIM_SANITIZE MATCHES "thread")
  list(APPEND canary_modes data-race)
endif()
foreach(mode IN LISTS canary_modes)
  add_test(NAME canary_${mode} COMMAND ${CMAKE_COMMAND} "-DEMULATOR=${CMAKE_CROSSCOMPILING_EMULATOR}"
    -DPROGRAM=$<TARGET_FILE:safety_canary> -DMODE=${mode} -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_failure.cmake)
endforeach()
