#include "view.hpp"

namespace lanesim {

std::size_t collect_minions(const State& state, MinionViews& out) {
    std::size_t count = 0;
    for (std::size_t team = 0; team < TEAMS; ++team) {
        for (const Minion& m : state.minions[team]) {
            if (m.alive == 1) {
                out[count] = {.x = m.pos.x,
                              .y = m.pos.y,
                              .serial = m.serial,
                              .team = static_cast<std::uint8_t>(team),
                              .kind = static_cast<std::uint8_t>(m.kind),
                              .reserved = 0};
                count += 1;
            }
        }
    }
    return count;
}

}  // namespace lanesim
