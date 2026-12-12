// Print a state digest every 100 ticks for 30,000 ticks, with a fixed command script.
#include <cstdint>
#include <cstdio>

#include "script.hpp"
#include "toy.hpp"

int main() {
    toy::State s = toy::State::initial();
    for (std::uint32_t t = 0; t < 30'000; ++t) {
        s.step(toy::replay_drift(t));
        if ((t + 1) % 100 == 0) {
            for (const std::uint8_t b : s.digest()) {
                std::printf("%02x", static_cast<unsigned>(b));
            }
            std::printf("\n");
        }
    }
    std::fprintf(stderr, "deaths %u shots %u hits %u\n", s.deaths, s.shots, s.hits);
    return 0;
}
