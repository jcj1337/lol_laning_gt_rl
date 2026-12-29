# The browser module: the engine behind a plain C interface, with no JavaScript glue
# (decision D-43). The viewer loads lanesim.wasm and calls its functions directly: the ls_ functions
# for the lane and the rift_ functions for the full map.
add_executable(lanesim_wasm exports.cpp rift_exports.cpp)
target_link_libraries(lanesim_wasm PRIVATE lanesim_core lanesim_bots lanesim_flags)
# A state of the full map has 26 kB and a step holds several on the stack. The default stack of
# 64 kB overflows into the module's data without a word, so it needs a larger one.
target_link_options(lanesim_wasm PRIVATE --no-entry -sSTANDALONE_WASM=1 -sALLOW_MEMORY_GROWTH=1 -sSTACK_SIZE=1MB)
set_target_properties(lanesim_wasm PROPERTIES OUTPUT_NAME lanesim SUFFIX .wasm)
