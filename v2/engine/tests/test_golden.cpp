// Golden digests. They guard against a change of behaviour nobody intended, and because
// every compiler and the browser build run this same test, they also prove that all builds
// compute the same game.
//
// These values may change only together with MECHANICS_VERSION or the standard ruleset, and
// that change needs an entry in docs/v2/decisions.md.
#include <doctest/doctest.h>

#include "support.hpp"

using namespace lanesim;

TEST_CASE("the standard ruleset has its pinned hash") {
    CHECK(to_hex(support::standard_rules().hash()) == "73beb91488f480a82e5784cf583216a01f6d3f6ddddfc381f5e3282b28146f47");
}

TEST_CASE("the scripted scene reaches its pinned digests") {
    Game game(support::standard_rules());
    support::Rng rng(20261214);
    for (int t = 0; t < 36'000; ++t) {
        REQUIRE(game.step(support::scene_commands(rng)) == StepResult::Advanced);
        if (game.state().tick == 3000) {
            CHECK(to_hex(game.digest()) == "6c05306b87b8d773ecc49c3c4572e48b526a907368793f667ff941c2bdf73e32");
        }
    }
    CHECK(to_hex(game.digest()) == "c86d4206f7909af9aa32d4958fd7f7a16bbfb1bddab7db25d5f008fbf9056269");
}
