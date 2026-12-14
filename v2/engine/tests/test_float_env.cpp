// The engine must give the same result whatever floating-point mode its caller left behind.
#include <doctest/doctest.h>

#include "support.hpp"

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>

using namespace lanesim;

namespace {

// A new game's digest after each of its first 3,000 ticks.
std::vector<Digest> digests_of_a_new_game() {
    Game game(support::standard_rules());
    std::vector<Digest> digests;
    for (int t = 0; t < 3000; ++t) {
        game.step();
        digests.push_back(game.digest());
    }
    return digests;
}

}  // namespace

TEST_CASE("a caller's rounding mode and flush-to-zero setting do not change the game, and are put back") {
    const std::vector<Digest> expected = digests_of_a_new_game();
    const unsigned int callers = _mm_getcsr();

    // Round toward zero, flush tiny results to zero, treat tiny inputs as zero.
    const unsigned int hostile = callers | 0x6000u | 0x8000u | 0x0040u;
    _mm_setcsr(hostile);
    // The game is created under the hostile mode too, not only stepped under it.
    const std::vector<Digest> under_hostile_mode = digests_of_a_new_game();
    const unsigned int afterwards = _mm_getcsr();
    _mm_setcsr(callers);

    CHECK(under_hostile_mode == expected);
    CHECK((afterwards & 0xE040u) == (hostile & 0xE040u));
}

TEST_CASE("the hostile rounding mode really changes float sums, so the test above can fail") {
    volatile float step = 350.0f / 30.0f;
    const auto sum = [&step] {
        volatile float x = -8400.0f;
        for (int i = 0; i < 700; ++i) {
            x = x + step;
        }
        return x;
    };
    const float nearest = sum();
    const unsigned int callers = _mm_getcsr();
    _mm_setcsr(callers | 0x6000u);
    const float toward_zero = sum();
    _mm_setcsr(callers);
    CHECK(nearest != toward_zero);
}
#endif
