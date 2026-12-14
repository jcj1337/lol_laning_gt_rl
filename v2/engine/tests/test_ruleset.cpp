#include <doctest/doctest.h>

#include "support.hpp"

using namespace lanesim;

namespace {

// The standard file with one piece of text replaced.
std::string edited(const std::string& from, const std::string& to) {
    std::string text = support::standard_ruleset_text();
    const std::size_t at = text.find(from);
    REQUIRE_MESSAGE(at != std::string::npos, from);
    text.replace(at, from.size(), to);
    return text;
}

std::string error_of(const std::string& text) {
    std::string error;
    CHECK_FALSE(parse_ruleset(text, error).has_value());
    return error;
}

bool mentions(const std::string& error, const char* part) { return error.find(part) != std::string::npos; }

}  // namespace

TEST_CASE("the standard ruleset loads with the values in the file") {
    const RulesetValues v = support::standard_rules().values();
    CHECK(v.lane_half_width == 600);
    CHECK(v.lane_minion_spawn_x == 8400);
    CHECK(v.waves_first_spawn_ms == 30'000);
    CHECK(v.waves_spacing_ms == 792);
    CHECK(v.waves_late_interval_ms == 25'000);
    CHECK(v.minion_move_speed == 350);
    CHECK(v.minion_siege_radius == 65);
}

TEST_CASE("the ruleset hash depends on the values and on nothing else in the file") {
    const Digest standard = support::standard_rules().hash();
    std::string error;

    std::string crlf;
    for (const char c : support::standard_ruleset_text()) {
        if (c == '\n') {
            crlf += '\r';
        }
        crlf += c;
    }
    const std::string notes = edited("source = \"P-05. A guess. To be measured.\"", "source = \"measured by hand\"  # a comment");
    CHECK(parse_ruleset(crlf, error)->hash() == standard);
    CHECK(parse_ruleset(notes, error)->hash() == standard);

    const std::string faster = edited("value = 350", "value = 351");
    CHECK(parse_ruleset(faster, error)->hash() != standard);
}

TEST_CASE("a ruleset file with a mistake is refused with a message that names the mistake") {
    CHECK(mentions(error_of("lane = ["), "TOML"));
    CHECK(mentions(error_of(edited("[lane.half_width]", "[lane.half_wdith]")), "lane.half_wdith"));
    CHECK(mentions(error_of(support::standard_ruleset_text() + "\n[minion.hp]\nvalue = 1\n"), "minion.hp"));
    CHECK(mentions(error_of(edited("value = 600", "value = 600.5")), "lane.half_width"));
    CHECK(mentions(error_of(edited("value = 600", "value = \"600\"")), "integer"));
    CHECK(mentions(error_of(edited("provenance = \"assumed\"", "provenance = \"tuned\"")), "provenance"));
    CHECK(mentions(error_of(edited("provenance = \"assumed\"\n", "")), "provenance"));
    CHECK(mentions(error_of(edited("source = \"P-05. A guess. To be measured.\"", "source = \"\"")), "source"));
    CHECK(mentions(error_of(edited("unit = \"units\"\n", "")), "unit"));
    CHECK(mentions(error_of(edited("value = 600\n", "value = 600\nnote = \"extra\"\n")), "only"));
    CHECK(mentions(error_of(edited("value = 600", "value = 0")), "outside"));
    CHECK(mentions(error_of(edited("value = 600", "value = 99999999999")), "32 bits"));
    CHECK(mentions(error_of("lane = 3\n"), "table"));
}

TEST_CASE("values that contradict each other are refused") {
    std::string error;
    RulesetValues v = support::standard_rules().values();
    CHECK(Ruleset::from_values(v, error).has_value());

    RulesetValues towers_swapped = v;
    towers_swapped.lane_outer_tower_x = 4000;
    CHECK_FALSE(Ruleset::from_values(towers_swapped, error).has_value());

    RulesetValues waves_overlap = v;
    waves_overlap.waves_spacing_ms = 5000;
    CHECK_FALSE(Ruleset::from_values(waves_overlap, error).has_value());
    CHECK(mentions(error, "finish"));

    RulesetValues late_waves_overlap = v;
    late_waves_overlap.waves_late_interval_ms = 4000;
    CHECK_FALSE(Ruleset::from_values(late_waves_overlap, error).has_value());
}
