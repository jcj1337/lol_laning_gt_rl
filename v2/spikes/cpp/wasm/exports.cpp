// The toy scene behind a plain C interface, for the native-against-browser digest test.
// The function names match the Rust toy-wasm crate, so one page and one script load either.
#include <cstdint>

#include <emscripten/emscripten.h>

#include "../apps/script.hpp"
#include "toy.hpp"

namespace {
toy::State g_state{};
toy::Digest g_digest{};
}  // namespace

extern "C" {

EMSCRIPTEN_KEEPALIVE void toy_init() { g_state = toy::State::initial(); }

// Step `n` ticks with the same command script as the native toy_digests program.
EMSCRIPTEN_KEEPALIVE void toy_step(std::uint32_t n) {
    for (std::uint32_t i = 0; i < n; ++i) {
        g_state.step(toy::replay_drift(g_state.tick));
    }
}

EMSCRIPTEN_KEEPALIVE const std::uint8_t* toy_digest() {
    g_digest = g_state.digest();
    return g_digest.data();
}

EMSCRIPTEN_KEEPALIVE float toy_unit_x(std::uint32_t i) { return g_state.units[i].pos.x; }
EMSCRIPTEN_KEEPALIVE float toy_unit_y(std::uint32_t i) { return g_state.units[i].pos.y; }
EMSCRIPTEN_KEEPALIVE std::uint32_t toy_unit_alive(std::uint32_t i) { return g_state.units[i].alive; }

}  // extern "C"
