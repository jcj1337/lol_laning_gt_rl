# The Python extension module lanesim._core (decision D-42). `pip install ./v2` runs this
# through scikit-build-core. The clang-release preset also builds it, so that it is compiled
# with the engine's warnings and seen by clang-tidy.
find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 3 CONFIG REQUIRED)
pybind11_add_module(lanesim_python module.cpp)
target_link_libraries(lanesim_python PRIVATE lanesim_core lanesim_flags)
set_target_properties(lanesim_python PROPERTIES OUTPUT_NAME _core)
install(TARGETS lanesim_python DESTINATION lanesim)
