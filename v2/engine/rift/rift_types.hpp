// Constants and small types of the full map. What it shares with the lane is in core/types.hpp.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "types.hpp"

namespace lanesim {

// Changes whenever a rule of the full map changes in code. It is counted apart from the lane's
// MECHANICS_VERSION. A rule that both share changes both (decision D-147).
// 1: three lanes, ten champions, jungle, objectives, vision, structures.
// 2: what an independent review corrected in the rules of a tick and in what they pay (decision D-157).
inline constexpr std::uint32_t RIFT_MECHANICS_VERSION = 3;

// Lanes are named as a map shows them, with team 0's base at the bottom left: the top lane runs
// along the left and the upper edge. The half turn that swaps the teams swaps top and bottom too.
inline constexpr std::size_t LANE_COUNT = 3;
enum class LaneName : std::uint8_t { Top = 0, Mid = 1, Bot = 2 };
inline constexpr std::uint8_t mirrored_lane(std::uint8_t lane) { return static_cast<std::uint8_t>(2 - lane); }

// The champions of a team, by role. A role is a line of numbers in the rules, not a kit.
inline constexpr std::size_t TEAM_SIZE = 5;
enum class Role : std::uint8_t { Top = 0, Jungle = 1, Mid = 2, Carry = 3, Support = 4 };
inline constexpr std::array<std::string_view, TEAM_SIZE> ROLE_KEYS{"top", "jungle", "mid", "carry", "support"};

// A team's structures. They fill one array of the type Tower, though the last four do not shoot.
//   0 to 8: lane * 3 + tier, the tier being 0 outer, 1 inner, 2 inhibitor tower
//   9, 10: the Nexus towers, on the side of the top lane and of the bottom lane
//   11 to 13: the inhibitors of the three lanes. 14: the Nexus.
inline constexpr std::size_t STRUCTURES = 15;
inline constexpr std::size_t LANE_TOWERS = 9;
inline constexpr std::size_t FIRST_NEXUS_TOWER = 9;
inline constexpr std::size_t FIRST_INHIBITOR = 11;
inline constexpr std::size_t NEXUS = 14;
inline constexpr std::size_t INHIBITOR_TOWER_TIER = 2;
inline constexpr std::size_t lane_tower(std::size_t lane, std::size_t tier) { return lane * 3 + tier; }
// The slot whose place is the image of `slot`'s under the half turn.
inline constexpr std::size_t mirrored_structure(std::size_t slot) {
    if (slot < LANE_TOWERS) {
        return lane_tower(2 - slot / 3, slot % 3);
    }
    return slot < FIRST_INHIBITOR ? 2 * FIRST_NEXUS_TOWER + 1 - slot : slot < NEXUS ? 2 * FIRST_INHIBITOR + 2 - slot : slot;
}

inline constexpr std::size_t MONSTER_KINDS = 15;
enum class MonsterKind : std::uint8_t {
    Blue = 0, Gromp = 1, GreaterWolf = 2, Wolf = 3, CrimsonRaptor = 4, Raptor = 5, Red = 6, AncientKrug = 7,
    Krug = 8, Scuttler = 9, Dragon = 10, Elder = 11, Grub = 12, Herald = 13, Baron = 14,
};
inline constexpr std::array<std::string_view, MONSTER_KINDS> MONSTER_KEYS{
    "blue", "gromp", "greater_wolf", "wolf", "crimson_raptor", "raptor", "red", "ancient_krug",
    "krug", "scuttler", "dragon", "elder", "grub", "herald", "baron"};
inline constexpr bool is_epic(MonsterKind kind) { return kind >= MonsterKind::Dragon; }

// A camp is a place where monsters appear together, and it owns a fixed range of monster slots.
// Camps 0 to 5 are in team 0's jungle and 6 to 11 in team 1's, in the order of CampKind.
enum class CampKind : std::uint8_t { Blue = 0, Gromp = 1, Wolves = 2, Raptors = 3, Red = 4, Krugs = 5, Scuttler = 6, Dragon = 7, Pit = 8 };
inline constexpr std::size_t JUNGLE_CAMPS = 6;  // of one team
inline constexpr std::size_t CAMPS = 16;
inline constexpr std::size_t TOP_SCUTTLER = 12;
inline constexpr std::size_t BOT_SCUTTLER = 13;
inline constexpr std::size_t DRAGON_CAMP = 14;
inline constexpr std::size_t PIT_CAMP = 15;  // the grubs, then the Herald, then the Baron
inline constexpr CampKind camp_kind(std::size_t camp) {
    return camp < 2 * JUNGLE_CAMPS ? static_cast<CampKind>(camp % JUNGLE_CAMPS)
           : camp <= BOT_SCUTTLER  ? CampKind::Scuttler
           : camp == DRAGON_CAMP   ? CampKind::Dragon
                                   : CampKind::Pit;
}
// The first monster slot of each camp. A camp's slots end where the next one's begin.
inline constexpr std::size_t MONSTER_SLOTS = 34;
inline constexpr std::array<std::uint8_t, CAMPS + 1> CAMP_SLOTS{0, 1, 2, 5, 11, 12, 14, 15, 16, 19, 25, 26, 28, 29, 30, 31, 34};
static_assert(CAMP_SLOTS[CAMPS] == MONSTER_SLOTS);
// The camp whose place is the image of `camp`'s.
inline constexpr std::size_t mirrored_camp(std::size_t camp) {
    return camp < 2 * JUNGLE_CAMPS ? (camp + JUNGLE_CAMPS) % (2 * JUNGLE_CAMPS) : camp <= BOT_SCUTTLER ? TOP_SCUTTLER + BOT_SCUTTLER - camp : camp;
}

// The elements of the dragon. The reference has a sixth, whose two effects, on crowd control and
// on healing by others, have nothing to act on here (docs/v2/full_map.md section 5).
inline constexpr std::size_t ELEMENTS = 5;
enum class Element : std::uint8_t { None = 0, Infernal = 1, Mountain = 2, Ocean = 3, Cloud = 4, Hextech = 5 };

inline constexpr std::size_t WARDS_PER_CHAMPION = 3;
// The last two slots of a team are not wards but the sight that a dead scuttler leaves in the river.
inline constexpr std::size_t WARD_SLOTS = TEAM_SIZE * WARDS_PER_CHAMPION + 2;
inline constexpr std::size_t FIRST_SHRINE = TEAM_SIZE * WARDS_PER_CHAMPION;

// Which sources a champion's gold came from. Their sum is Champion::gold.
enum class GoldSource : std::uint8_t { Minions = 0, Monsters = 1, Kills = 2, Assists = 3, Structures = 4, Income = 5 };
inline constexpr std::size_t GOLD_SOURCES = 6;
// What a champion's damage went to.
enum class DamageTo : std::uint8_t { Champions = 0, Minions = 1, Monsters = 2, Structures = 3 };
inline constexpr std::size_t DAMAGE_TARGETS = 4;

}  // namespace lanesim
