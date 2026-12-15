# The browser module: the engine behind a plain C interface, with no JavaScript glue
# (decision D-43). The viewer loads lanesim.wasm and calls the ls_ functions directly.
add_executable(lanesim_wasm exports.cpp)
target_link_libraries(lanesim_wasm PRIVATE lanesim_core lanesim_bots lanesim_flags)
target_link_options(lanesim_wasm PRIVATE --no-entry -sSTANDALONE_WASM=1 -sALLOW_MEMORY_GROWTH=1)
set_target_properties(lanesim_wasm PROPERTIES OUTPUT_NAME lanesim SUFFIX .wasm)
