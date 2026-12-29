# The Python extension module lanesim._core (decision D-42). `pip install ./v2` runs this
# through scikit-build-core. The clang-release preset also builds it, so that it is compiled
# with the engine's warnings and seen by clang-tidy.
find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 3 CONFIG REQUIRED)
pybind11_add_module(lanesim_python module.cpp rift_module.cpp)
target_link_libraries(lanesim_python PRIVATE lanesim_core lanesim_bots lanesim_env lanesim_flags)
set_target_properties(lanesim_python PROPERTIES OUTPUT_NAME _core)
install(TARGETS lanesim_python DESTINATION lanesim)
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND LANESIM_SANITIZE)
  # GCC 14 with sanitizers reports an out-of-bounds copy inside pybind11's own headers
  # (a one-element initializer list copied into a vector). The code is correct: the
  # instrumentation hides the length from the optimizer. It stays a warning here only.
  target_compile_options(lanesim_python PRIVATE -Wno-error=array-bounds)
endif()
