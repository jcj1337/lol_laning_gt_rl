// Each mode commits one deliberate error. The sanitizer builds must stop on every one of
// them, which proves the sanitizers are switched on and watching. CTest expects failure.
#include <array>
#include <climits>
#include <cstdio>
#include <string_view>
#include <thread>
#include <vector>

#include "toy.hpp"

int main(int argc, char** argv) {
    const std::string_view mode = argc > 1 ? argv[1] : "";
    // volatile: the compiler may not assume these values, so it cannot remove the error.
    volatile std::size_t four = 4;
    volatile int int_max = INT_MAX;
    volatile float huge = 1e20f;
    volatile float zero = 0.0f;
    int result = 0;

    if (mode == "heap-overflow") {
        std::vector<int> v(4, 1);
        const int* p = v.data();
        result = p[four];
    } else if (mode == "use-after-free") {
        int* p = new int(7);
        // A second, volatile copy of the address, or GCC sees the error and refuses to compile it.
        int* volatile stale = p;
        delete p;
        result = *stale;
    } else if (mode == "signed-overflow") {
        result = int_max + 1;
    } else if (mode == "float-to-int") {
        result = static_cast<int>(huge);
    } else if (mode == "divide-by-zero") {
        result = 1.0f / zero > 0.0f ? 1 : 0;
    } else if (mode == "array-index") {
        toy::State s = toy::State::initial();
        result = s.units[toy::UNITS + four].hp;
#ifndef __EMSCRIPTEN__
    } else if (mode == "data-race") {
        // Two threads write one plain int with no lock. Only ThreadSanitizer (Linux) sees this.
        int shared = 0;
        {
            const auto bump = [&shared] {
                for (int i = 0; i < 100'000; ++i) {
                    shared = shared + 1;
                }
            };
            const std::jthread a(bump);
            const std::jthread b(bump);
        }
        result = shared;
#endif
    } else {
        std::printf("unknown mode\n");
        return 0;
    }
    std::printf("the error in mode %.*s went unnoticed (%d)\n", static_cast<int>(mode.size()), mode.data(), result);
    return 0;
}
