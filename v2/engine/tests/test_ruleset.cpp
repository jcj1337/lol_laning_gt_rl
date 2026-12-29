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
    CHECK(RULESET_FIELDS.size() == 225);
    CHECK(RULE_COUNT == 305);
    CHECK(rule_key(RULE_COUNT - 1) == "item.ludens_echo.most_owned");
    CHECK(rule_value(v, RULE_COUNT - 10) == 275'000);
    CHECK(v.items[3].move_speed == 25);
    CHECK(v.items[3].hp == 0);  // left out of the file
    CHECK(v.lane_half_width == 600);
    CHECK(v.lane_minion_spawn_x == 7632);
    CHECK(v.lane_outer_tower_y == 321);
    CHECK(v.waves_first_spawn_ms == 30'000);
    CHECK(v.waves_spacing_ms == 800);
    CHECK(v.waves_late_interval_ms == 25'000);
    CHECK(v.waves_late_siege_melee_count == 2);
    CHECK(v.minion_move_speed == 350);
    CHECK(v.siege_radius == 65);
    CHECK(v.caster_attack_period_ms == 1499);
    CHECK(v.melee_tower_shot_share == 4500);
    CHECK(v.tower_missile_speed == 1200);
    // The three kinds read through one function hold the same values.
    CHECK(kind_values(v, MinionKind::Siege).radius == 65);
    CHECK(kind_values(v, MinionKind::Caster).missile_speed == 650);
    CHECK(kind_values(v, MinionKind::Melee).armor_growth == 85);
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
    const std::string notes = edited("source = \"A melee attack has no missile.\"", "source = \"measured by hand\"  # a comment");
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
    CHECK(mentions(error_of(edited("source = \"A melee attack has no missile.\"", "source = \"\"")), "source"));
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

    RulesetValues tower_outside = v;
    tower_outside.lane_inner_tower_y = 601;
    CHECK_FALSE(Ruleset::from_values(tower_outside, error).has_value());
    CHECK(mentions(error, "outside the lane"));

    RulesetValues more_late_melee = v;
    more_late_melee.waves_late_siege_melee_count = 4;
    CHECK_FALSE(Ruleset::from_values(more_late_melee, error).has_value());

    RulesetValues hp_above_cap = v;
    hp_above_cap.caster_hp = v.caster_hp_max + 1;
    CHECK_FALSE(Ruleset::from_values(hp_above_cap, error).has_value());
    CHECK(mentions(error, "maximum"));

    RulesetValues damage_above_cap = v;
    damage_above_cap.siege_ad = v.siege_ad_max + 1;
    CHECK_FALSE(Ruleset::from_values(damage_above_cap, error).has_value());

    RulesetValues windup_too_long = v;
    windup_too_long.melee_attack_windup_ms = v.melee_attack_period_ms;
    CHECK_FALSE(Ruleset::from_values(windup_too_long, error).has_value());
    CHECK(mentions(error, "windup"));

    RulesetValues tower_windup_too_long = v;
    tower_windup_too_long.tower_attack_windup_ms = v.tower_attack_period_ms;
    CHECK_FALSE(Ruleset::from_values(tower_windup_too_long, error).has_value());

    RulesetValues collision_too_wide = v;
    collision_too_wide.siege_collision_radius = v.siege_radius + 1;
    CHECK_FALSE(Ruleset::from_values(collision_too_wide, error).has_value());
    CHECK(mentions(error, "collision"));
}
