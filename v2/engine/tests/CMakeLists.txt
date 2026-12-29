# doctest, a single-header test framework. Pinned by tag.
FetchContent_Declare(doctest
  GIT_REPOSITORY https://github.com/doctest/doctest.git
  GIT_TAG v2.4.12
  GIT_SHALLOW TRUE
  SOURCE_SUBDIR no-cmake-here)
FetchContent_MakeAvailable(doctest)

set(TEST_SOURCES
  test_bots.cpp
  test_champions.cpp
  test_combat.cpp
  test_commands.cpp
  test_determinism.cpp
  test_env.cpp
  test_float_env.cpp
  test_golden.cpp
  test_items.cpp
  test_movement.cpp
  test_orb.cpp
  test_properties.cpp
  test_replay.cpp
  test_rift_bots.cpp
  test_rift_edges.cpp
  test_rift_env.cpp
  test_rift_game.cpp
  test_rift_items.cpp
  test_rift_map.cpp
  test_rift_rules.cpp
  test_rift_view.cpp
  test_ruleset.cpp
  test_snapshot.cpp
  test_symmetry.cpp
  test_targeting.cpp
  test_towers.cpp
  test_waves.cpp)
if(NOT EMSCRIPTEN)
  list(APPEND TEST_SOURCES test_threads.cpp test_vec_env.cpp)
endif()
add_executable(lanesim_tests main.cpp rift_support.cpp ${TEST_SOURCES})
target_include_directories(lanesim_tests SYSTEM PRIVATE ${doctest_SOURCE_DIR})
target_compile_definitions(lanesim_tests PRIVATE
  LANESIM_RULESET_PATH="${PROJECT_SOURCE_DIR}/data/ruleset.toml"
  LANESIM_DATA_PATH="${PROJECT_SOURCE_DIR}/data")
target_link_libraries(lanesim_tests PRIVATE lanesim_core lanesim_bots lanesim_env lanesim_flags)
if(EMSCRIPTEN)
  # Node runs the test program, so it may read the ruleset file from disk.
  # Memory may grow: the sanitizer build keeps freed memory aside and needs more than the fixed default.
  target_link_options(lanesim_tests PRIVATE -sNODERAWFS=1 -sSTACK_SIZE=1MB -sALLOW_MEMORY_GROWTH=1)
else()
  find_package(Threads REQUIRED)
  target_link_libraries(lanesim_tests PRIVATE Threads::Threads)
endif()
# One CTest entry per source file, so that CTest can run them side by side.
foreach(source IN LISTS TEST_SOURCES)
  cmake_path(GET source STEM name)
  add_test(NAME ${name} COMMAND lanesim_tests --source-file=*${source} "--test-case-exclude=random rulesets*,*keeps every invariant for*")
endforeach()
# These games are most of the time under the sanitizers, so each has an entry of its own.
add_test(NAME standard_game COMMAND lanesim_tests "--test-case=the standard game keeps every invariant for*")
add_test(NAME scripted_scene COMMAND lanesim_tests "--test-case=the scripted scene keeps every invariant for*")
foreach(part 1 2 3 4)
  add_test(NAME random_games_${part} COMMAND lanesim_tests "--test-case=random rulesets*part ${part}")
endforeach()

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
