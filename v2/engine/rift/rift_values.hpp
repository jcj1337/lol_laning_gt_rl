// Written by v2/tools/gen_rift_values.py from v2/data/rift/rules.toml, which says what each number
// means and where it comes from. Do not edit by hand.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <type_traits>

namespace lanesim {

struct GameValues {
    std::int32_t champion_top;
    std::int32_t champion_jungle;
    std::int32_t champion_mid;
    std::int32_t champion_carry;
    std::int32_t champion_support;
    std::int32_t lane_top;
    std::int32_t lane_mid;
    std::int32_t lane_bot;
    std::int32_t jungle;
    std::int32_t objectives;
    std::int32_t fog;
    std::int32_t wards;
};
struct RewardsValues {
    std::int32_t first_blood_gold;
    std::int32_t assist_share;
    std::int32_t minion_xp_share_1;
    std::int32_t minion_xp_share_2;
    std::int32_t minion_xp_share_3;
    std::int32_t minion_xp_share_4;
    std::int32_t minion_xp_share_5;
    std::int32_t assist_window_ms;
    std::int32_t shared_kill_xp_share;
};
struct DeathValues {
    std::int32_t step_ms;
    std::int32_t from_1_ms;
    std::int32_t step_1_share;
    std::int32_t from_2_ms;
    std::int32_t step_2_share;
    std::int32_t from_3_ms;
    std::int32_t step_3_share;
    std::int32_t most_share;
};
struct StructuresValues {
    std::int32_t inner_hp;
    std::int32_t inhibitor_tower_hp;
    std::int32_t nexus_tower_hp;
    std::int32_t inhibitor_hp;
    std::int32_t nexus_hp;
    std::int32_t base_armor;
    std::int32_t inhibitor_radius;
    std::int32_t nexus_radius;
    std::int32_t inhibitor_respawn_ms;
    std::int32_t inhibitor_regen_per_5s;
    std::int32_t nexus_regen_per_5s;
    std::int32_t outer_gold;
    std::int32_t inner_gold;
    std::int32_t inhibitor_tower_gold;
    std::int32_t nexus_tower_gold;
    std::int32_t inhibitor_gold;
    std::int32_t first_tower_gold;
    std::int32_t plate_gold;
    std::int32_t plate_gold_decay_per_minute;
    std::int32_t plate_gold_decay_from_ms;
    std::int32_t plate_gold_decay_max;
    std::int32_t plate_1_missing;
    std::int32_t plate_2_missing;
    std::int32_t plate_3_missing;
    std::int32_t plate_4_missing;
    std::int32_t plate_5_missing;
    std::int32_t share_range;
    std::int32_t backdoor_share;
    std::int32_t backdoor_range;
};
struct SuperValues {
    std::int32_t radius;
    std::int32_t collision_radius;
    std::int32_t attack_range;
    std::int32_t acquisition_range;
    std::int32_t attack_period_ms;
    std::int32_t attack_windup_ms;
    std::int32_t hp;
    std::int32_t hp_per_upgrade;
    std::int32_t hp_max;
    std::int32_t ad;
    std::int32_t ad_per_upgrade;
    std::int32_t ad_max;
    std::int32_t armor;
    std::int32_t gold;
    std::int32_t gold_per_upgrade;
    std::int32_t xp;
    std::int32_t tower_shot_share;
    std::int32_t tower_damage_share;
    std::int32_t base_damage_share;
};
struct HomeguardValues {
    std::int32_t start_share;
    std::int32_t end_share;
    std::int32_t decay_ms;
    std::int32_t late_from_ms;
    std::int32_t late_start_share;
    std::int32_t late_end_share;
    std::int32_t reach;
};
struct VisionValues {
    std::int32_t champion;
    std::int32_t structure;
    std::int32_t minion;
    std::int32_t ward;
    std::int32_t reveal_ms;
    std::int32_t ward_range;
    std::int32_t ward_charges;
    std::int32_t ward_recharge_ms;
    std::int32_t ward_recharge_per_level_ms;
    std::int32_t ward_ms;
    std::int32_t ward_per_level_ms;
};
struct CampsValues {
    std::int32_t first_ms;
    std::int32_t first_outer_ms;
    std::int32_t respawn_ms;
    std::int32_t buff_respawn_ms;
    std::int32_t scuttle_first_ms;
    std::int32_t scuttle_respawn_ms;
    std::int32_t leash;
    std::int32_t gromp_leash;
    std::int32_t reset_heal_per_s;
    std::int32_t buff_ms;
    std::int32_t blue_haste;
    std::int32_t blue_regen;
    std::int32_t blue_regen_share;
    std::int32_t red_damage;
    std::int32_t red_damage_per_level;
    std::int32_t red_regen_share;
    std::int32_t shrine_ms;
    std::int32_t shrine_radius;
    std::int32_t return_speed_share;
};
struct SmiteValues {
    std::int32_t range;
    std::int32_t damage;
    std::int32_t damage_2;
    std::int32_t damage_3;
    std::int32_t kills_2;
    std::int32_t kills_3;
    std::int32_t recharge_ms;
    std::int32_t first_ms;
    std::int32_t charges;
};
struct PetValues {
    std::int32_t damage;
    std::int32_t damage_per_level;
    std::int32_t heal;
    std::int32_t heal_per_level;
    std::int32_t large_heal;
    std::int32_t large_heal_per_level;
    std::int32_t large_heal_max;
    std::int32_t damage_taken_share;
    std::int32_t large_xp;
    std::int32_t first_xp;
    std::int32_t large_mana;
    std::int32_t large_mana_per_level;
    std::int32_t minion_xp_share;
    std::int32_t minion_xp_full_ms;
};
struct DragonValues {
    std::int32_t first_ms;
    std::int32_t respawn_ms;
    std::int32_t to_soul;
    std::int32_t elder_ms;
    std::int32_t slayer_share;
    std::int32_t slayer_max;
    std::int32_t infernal_share;
    std::int32_t mountain_share;
    std::int32_t ocean_missing_share;
    std::int32_t cloud_share;
    std::int32_t hextech_attack_speed;
    std::int32_t hextech_haste;
    std::int32_t soul_infernal_damage;
    std::int32_t soul_infernal_ms;
    std::int32_t soul_mountain_block;
    std::int32_t soul_mountain_ms;
    std::int32_t soul_ocean_heal;
    std::int32_t soul_ocean_ms;
    std::int32_t soul_cloud_share;
    std::int32_t soul_hextech_damage;
    std::int32_t soul_hextech_damage_per_level;
    std::int32_t soul_hextech_ms;
    std::int32_t elder_buff_ms;
    std::int32_t elder_burn;
    std::int32_t elder_burn_max;
    std::int32_t elder_burn_from_ms;
    std::int32_t elder_burn_until_ms;
    std::int32_t elder_execute_share;
    std::int32_t leash;
};
struct PitValues {
    std::int32_t grubs_ms;
    std::int32_t grubs_leave_ms;
    std::int32_t herald_ms;
    std::int32_t herald_leave_ms;
    std::int32_t baron_ms;
    std::int32_t baron_respawn_ms;
    std::int32_t grub_burn_1;
    std::int32_t grub_burn_2;
    std::int32_t grub_burn_3;
    std::int32_t eye_ms;
    std::int32_t charge_damage;
    std::int32_t charge_decay;
    std::int32_t charge_cost;
    std::int32_t baron_buff_ms;
    std::int32_t baron_ad;
    std::int32_t baron_ad_max;
    std::int32_t baron_ap;
    std::int32_t baron_ap_max;
    std::int32_t baron_from_ms;
    std::int32_t baron_until_ms;
    std::int32_t baron_recall_ms;
    std::int32_t baron_aura;
    std::int32_t baron_minion_melee_range;
    std::int32_t baron_minion_caster_range;
    std::int32_t baron_minion_siege_range;
    std::int32_t baron_minion_caster_ad;
    std::int32_t baron_minion_siege_ad;
    std::int32_t baron_minion_melee_guard;
    std::int32_t baron_minion_champion_guard;
    std::int32_t herald_leash;
    std::int32_t baron_reach;
    std::int32_t grub_leash;
};
struct HeraldMinionValues {
    std::int32_t radius;
    std::int32_t attack_range;
    std::int32_t acquisition_range;
    std::int32_t move_speed;
    std::int32_t attack_period_ms;
    std::int32_t attack_windup_ms;
    std::int32_t hp;
    std::int32_t hp_growth;
    std::int32_t ad;
    std::int32_t ad_growth;
    std::int32_t armor;
    std::int32_t gold;
    std::int32_t collision_radius;
    std::int32_t tower_shot_share;
};
struct CampGrowthValues {
    std::array<std::int32_t, 18> hp;
    std::array<std::int32_t, 18> ad;
    std::array<std::int32_t, 18> xp;
};
struct MonsterValues {
    std::int32_t hp;
    std::int32_t hp_per_level;
    std::int32_t ad;
    std::int32_t ad_per_level;
    std::int32_t armor;
    std::int32_t armor_per_level;
    std::int32_t magic_resist;
    std::int32_t magic_resist_per_level;
    std::int32_t attack_period_ms;
    std::int32_t attack_windup_ms;
    std::int32_t attack_range;
    std::int32_t move_speed;
    std::int32_t radius;
    std::int32_t gold;
    std::int32_t xp;
    std::int32_t team_gold;
    std::int32_t team_xp;
    std::int32_t on_hit_share;
    std::int32_t growth;
    std::int32_t min_level;
    std::int32_t large;
};
struct RoleValues {
    std::int32_t hp_share;
    std::int32_t ad_share;
    std::int32_t orb_share;
    std::int32_t attack_range;
    std::int32_t monster_share;
    std::int32_t smite;
    std::int32_t pet;
    std::int32_t income;
};

struct RiftValues {
    GameValues game;
    RewardsValues rewards;
    DeathValues death;
    StructuresValues structures;
    SuperValues super;
    HomeguardValues homeguard;
    VisionValues vision;
    CampsValues camps;
    SmiteValues smite;
    PetValues pet;
    DragonValues dragon;
    PitValues pit;
    HeraldMinionValues herald_minion;
    CampGrowthValues camp_growth;
    std::array<MonsterValues, 15> monster;
    std::array<RoleValues, 5> role;
};

// The name of every number, in the order in which RiftValues holds them. RiftValues has nothing
// but 32-bit integers in it, so number i of the struct is the one that name i describes.
inline constexpr std::size_t RIFT_VALUE_COUNT = 621;
inline constexpr std::array<std::string_view, RIFT_VALUE_COUNT> RIFT_KEYS{
    "game.champion_top",
    "game.champion_jungle",
    "game.champion_mid",
    "game.champion_carry",
    "game.champion_support",
    "game.lane_top",
    "game.lane_mid",
    "game.lane_bot",
    "game.jungle",
    "game.objectives",
    "game.fog",
    "game.wards",
    "rewards.first_blood_gold",
    "rewards.assist_share",
    "rewards.minion_xp_share_1",
    "rewards.minion_xp_share_2",
    "rewards.minion_xp_share_3",
    "rewards.minion_xp_share_4",
    "rewards.minion_xp_share_5",
    "rewards_assumed.assist_window_ms",
    "rewards_assumed.shared_kill_xp_share",
    "death.step_ms",
    "death.from_1_ms",
    "death.step_1_share",
    "death.from_2_ms",
    "death.step_2_share",
    "death.from_3_ms",
    "death.step_3_share",
    "death.most_share",
    "structures.inner_hp",
    "structures.inhibitor_tower_hp",
    "structures.nexus_tower_hp",
    "structures.inhibitor_hp",
    "structures.nexus_hp",
    "structures.base_armor",
    "structures.inhibitor_radius",
    "structures.nexus_radius",
    "structures.inhibitor_respawn_ms",
    "structures.inhibitor_regen_per_5s",
    "structures.nexus_regen_per_5s",
    "structures.outer_gold",
    "structures.inner_gold",
    "structures.inhibitor_tower_gold",
    "structures.nexus_tower_gold",
    "structures.inhibitor_gold",
    "structures.first_tower_gold",
    "structures.plate_gold",
    "structures.plate_gold_decay_per_minute",
    "structures.plate_gold_decay_from_ms",
    "structures.plate_gold_decay_max",
    "structures.plate_1_missing",
    "structures.plate_2_missing",
    "structures.plate_3_missing",
    "structures.plate_4_missing",
    "structures.plate_5_missing",
    "structures.share_range",
    "structures.backdoor_share",
    "structures_assumed.backdoor_range",
    "super.radius",
    "super.collision_radius",
    "super.attack_range",
    "super.acquisition_range",
    "super.attack_period_ms",
    "super.attack_windup_ms",
    "super.hp",
    "super.hp_per_upgrade",
    "super.hp_max",
    "super.ad",
    "super.ad_per_upgrade",
    "super.ad_max",
    "super.armor",
    "super.gold",
    "super.gold_per_upgrade",
    "super.xp",
    "super.tower_shot_share",
    "super.tower_damage_share",
    "super.base_damage_share",
    "homeguard.start_share",
    "homeguard.end_share",
    "homeguard.decay_ms",
    "homeguard.late_from_ms",
    "homeguard.late_start_share",
    "homeguard.late_end_share",
    "homeguard_assumed.reach",
    "vision.champion",
    "vision.structure",
    "vision.minion",
    "vision.ward",
    "vision.reveal_ms",
    "vision.ward_range",
    "vision.ward_charges",
    "vision.ward_recharge_ms",
    "vision.ward_recharge_per_level_ms",
    "vision.ward_ms",
    "vision.ward_per_level_ms",
    "camps.first_ms",
    "camps.first_outer_ms",
    "camps.respawn_ms",
    "camps.buff_respawn_ms",
    "camps.scuttle_first_ms",
    "camps.scuttle_respawn_ms",
    "camps.leash",
    "camps.gromp_leash",
    "camps.reset_heal_per_s",
    "camps.buff_ms",
    "camps.blue_haste",
    "camps.blue_regen",
    "camps.blue_regen_share",
    "camps.red_damage",
    "camps.red_damage_per_level",
    "camps.red_regen_share",
    "camps.shrine_ms",
    "camps.shrine_radius",
    "camps_simplified.return_speed_share",
    "smite.range",
    "smite.damage",
    "smite.damage_2",
    "smite.damage_3",
    "smite.kills_2",
    "smite.kills_3",
    "smite.recharge_ms",
    "smite.first_ms",
    "smite.charges",
    "pet.damage",
    "pet.damage_per_level",
    "pet.heal",
    "pet.heal_per_level",
    "pet.large_heal",
    "pet.large_heal_per_level",
    "pet.large_heal_max",
    "pet.damage_taken_share",
    "pet.large_xp",
    "pet.first_xp",
    "pet.large_mana",
    "pet.large_mana_per_level",
    "pet.minion_xp_share",
    "pet.minion_xp_full_ms",
    "dragon.first_ms",
    "dragon.respawn_ms",
    "dragon.to_soul",
    "dragon.elder_ms",
    "dragon.slayer_share",
    "dragon.slayer_max",
    "dragon.infernal_share",
    "dragon.mountain_share",
    "dragon.ocean_missing_share",
    "dragon.cloud_share",
    "dragon.hextech_attack_speed",
    "dragon.hextech_haste",
    "dragon.soul_infernal_damage",
    "dragon.soul_infernal_ms",
    "dragon.soul_mountain_block",
    "dragon.soul_mountain_ms",
    "dragon.soul_ocean_heal",
    "dragon.soul_ocean_ms",
    "dragon.soul_cloud_share",
    "dragon.soul_hextech_damage",
    "dragon.soul_hextech_damage_per_level",
    "dragon.soul_hextech_ms",
    "dragon.elder_buff_ms",
    "dragon.elder_burn",
    "dragon.elder_burn_max",
    "dragon.elder_burn_from_ms",
    "dragon.elder_burn_until_ms",
    "dragon.elder_execute_share",
    "dragon_assumed.leash",
    "pit.grubs_ms",
    "pit.grubs_leave_ms",
    "pit.herald_ms",
    "pit.herald_leave_ms",
    "pit.baron_ms",
    "pit.baron_respawn_ms",
    "pit.grub_burn_1",
    "pit.grub_burn_2",
    "pit.grub_burn_3",
    "pit.eye_ms",
    "pit.charge_damage",
    "pit.charge_decay",
    "pit.charge_cost",
    "pit.baron_buff_ms",
    "pit.baron_ad",
    "pit.baron_ad_max",
    "pit.baron_ap",
    "pit.baron_ap_max",
    "pit.baron_from_ms",
    "pit.baron_until_ms",
    "pit.baron_recall_ms",
    "pit.baron_aura",
    "pit.baron_minion_melee_range",
    "pit.baron_minion_caster_range",
    "pit.baron_minion_siege_range",
    "pit.baron_minion_caster_ad",
    "pit.baron_minion_siege_ad",
    "pit.baron_minion_melee_guard",
    "pit.baron_minion_champion_guard",
    "pit.herald_leash",
    "pit.baron_reach",
    "pit_assumed.grub_leash",
    "herald_minion.radius",
    "herald_minion.attack_range",
    "herald_minion.acquisition_range",
    "herald_minion.move_speed",
    "herald_minion.attack_period_ms",
    "herald_minion.attack_windup_ms",
    "herald_minion.hp",
    "herald_minion.hp_growth",
    "herald_minion.ad",
    "herald_minion.ad_growth",
    "herald_minion.armor",
    "herald_minion.gold",
    "herald_minion_assumed.collision_radius",
    "herald_minion_assumed.tower_shot_share",
    "camp_growth.hp.0",
    "camp_growth.hp.1",
    "camp_growth.hp.2",
    "camp_growth.hp.3",
    "camp_growth.hp.4",
    "camp_growth.hp.5",
    "camp_growth.hp.6",
    "camp_growth.hp.7",
    "camp_growth.hp.8",
    "camp_growth.hp.9",
    "camp_growth.hp.10",
    "camp_growth.hp.11",
    "camp_growth.hp.12",
    "camp_growth.hp.13",
    "camp_growth.hp.14",
    "camp_growth.hp.15",
    "camp_growth.hp.16",
    "camp_growth.hp.17",
    "camp_growth.ad.0",
    "camp_growth.ad.1",
    "camp_growth.ad.2",
    "camp_growth.ad.3",
    "camp_growth.ad.4",
    "camp_growth.ad.5",
    "camp_growth.ad.6",
    "camp_growth.ad.7",
    "camp_growth.ad.8",
    "camp_growth.ad.9",
    "camp_growth.ad.10",
    "camp_growth.ad.11",
    "camp_growth.ad.12",
    "camp_growth.ad.13",
    "camp_growth.ad.14",
    "camp_growth.ad.15",
    "camp_growth.ad.16",
    "camp_growth.ad.17",
    "camp_growth.xp.0",
    "camp_growth.xp.1",
    "camp_growth.xp.2",
    "camp_growth.xp.3",
    "camp_growth.xp.4",
    "camp_growth.xp.5",
    "camp_growth.xp.6",
    "camp_growth.xp.7",
    "camp_growth.xp.8",
    "camp_growth.xp.9",
    "camp_growth.xp.10",
    "camp_growth.xp.11",
    "camp_growth.xp.12",
    "camp_growth.xp.13",
    "camp_growth.xp.14",
    "camp_growth.xp.15",
    "camp_growth.xp.16",
    "camp_growth.xp.17",
    "monster.blue.hp",
    "monster.blue.hp_per_level",
    "monster.blue.ad",
    "monster.blue.ad_per_level",
    "monster.blue.armor",
    "monster.blue.armor_per_level",
    "monster.blue.magic_resist",
    "monster.blue.magic_resist_per_level",
    "monster.blue.attack_period_ms",
    "monster.blue.attack_windup_ms",
    "monster.blue.attack_range",
    "monster.blue.move_speed",
    "monster.blue.radius",
    "monster.blue.gold",
    "monster.blue.xp",
    "monster.blue.team_gold",
    "monster.blue.team_xp",
    "monster.blue.on_hit_share",
    "monster.blue.growth",
    "monster.blue.min_level",
    "monster.blue.large",
    "monster.gromp.hp",
    "monster.gromp.hp_per_level",
    "monster.gromp.ad",
    "monster.gromp.ad_per_level",
    "monster.gromp.armor",
    "monster.gromp.armor_per_level",
    "monster.gromp.magic_resist",
    "monster.gromp.magic_resist_per_level",
    "monster.gromp.attack_period_ms",
    "monster.gromp.attack_windup_ms",
    "monster.gromp.attack_range",
    "monster.gromp.move_speed",
    "monster.gromp.radius",
    "monster.gromp.gold",
    "monster.gromp.xp",
    "monster.gromp.team_gold",
    "monster.gromp.team_xp",
    "monster.gromp.on_hit_share",
    "monster.gromp.growth",
    "monster.gromp.min_level",
    "monster.gromp.large",
    "monster.greater_wolf.hp",
    "monster.greater_wolf.hp_per_level",
    "monster.greater_wolf.ad",
    "monster.greater_wolf.ad_per_level",
    "monster.greater_wolf.armor",
    "monster.greater_wolf.armor_per_level",
    "monster.greater_wolf.magic_resist",
    "monster.greater_wolf.magic_resist_per_level",
    "monster.greater_wolf.attack_period_ms",
    "monster.greater_wolf.attack_windup_ms",
    "monster.greater_wolf.attack_range",
    "monster.greater_wolf.move_speed",
    "monster.greater_wolf.radius",
    "monster.greater_wolf.gold",
    "monster.greater_wolf.xp",
    "monster.greater_wolf.team_gold",
    "monster.greater_wolf.team_xp",
    "monster.greater_wolf.on_hit_share",
    "monster.greater_wolf.growth",
    "monster.greater_wolf.min_level",
    "monster.greater_wolf.large",
    "monster.wolf.hp",
    "monster.wolf.hp_per_level",
    "monster.wolf.ad",
    "monster.wolf.ad_per_level",
    "monster.wolf.armor",
    "monster.wolf.armor_per_level",
    "monster.wolf.magic_resist",
    "monster.wolf.magic_resist_per_level",
    "monster.wolf.attack_period_ms",
    "monster.wolf.attack_windup_ms",
    "monster.wolf.attack_range",
    "monster.wolf.move_speed",
    "monster.wolf.radius",
    "monster.wolf.gold",
    "monster.wolf.xp",
    "monster.wolf.team_gold",
    "monster.wolf.team_xp",
    "monster.wolf.on_hit_share",
    "monster.wolf.growth",
    "monster.wolf.min_level",
    "monster.wolf.large",
    "monster.crimson_raptor.hp",
    "monster.crimson_raptor.hp_per_level",
    "monster.crimson_raptor.ad",
    "monster.crimson_raptor.ad_per_level",
    "monster.crimson_raptor.armor",
    "monster.crimson_raptor.armor_per_level",
    "monster.crimson_raptor.magic_resist",
    "monster.crimson_raptor.magic_resist_per_level",
    "monster.crimson_raptor.attack_period_ms",
    "monster.crimson_raptor.attack_windup_ms",
    "monster.crimson_raptor.attack_range",
    "monster.crimson_raptor.move_speed",
    "monster.crimson_raptor.radius",
    "monster.crimson_raptor.gold",
    "monster.crimson_raptor.xp",
    "monster.crimson_raptor.team_gold",
    "monster.crimson_raptor.team_xp",
    "monster.crimson_raptor.on_hit_share",
    "monster.crimson_raptor.growth",
    "monster.crimson_raptor.min_level",
    "monster.crimson_raptor.large",
    "monster.raptor.hp",
    "monster.raptor.hp_per_level",
    "monster.raptor.ad",
    "monster.raptor.ad_per_level",
    "monster.raptor.armor",
    "monster.raptor.armor_per_level",
    "monster.raptor.magic_resist",
    "monster.raptor.magic_resist_per_level",
    "monster.raptor.attack_period_ms",
    "monster.raptor.attack_windup_ms",
    "monster.raptor.attack_range",
    "monster.raptor.move_speed",
    "monster.raptor.radius",
    "monster.raptor.gold",
    "monster.raptor.xp",
    "monster.raptor.team_gold",
    "monster.raptor.team_xp",
    "monster.raptor.on_hit_share",
    "monster.raptor.growth",
    "monster.raptor.min_level",
    "monster.raptor.large",
    "monster.red.hp",
    "monster.red.hp_per_level",
    "monster.red.ad",
    "monster.red.ad_per_level",
    "monster.red.armor",
    "monster.red.armor_per_level",
    "monster.red.magic_resist",
    "monster.red.magic_resist_per_level",
    "monster.red.attack_period_ms",
    "monster.red.attack_windup_ms",
    "monster.red.attack_range",
    "monster.red.move_speed",
    "monster.red.radius",
    "monster.red.gold",
    "monster.red.xp",
    "monster.red.team_gold",
    "monster.red.team_xp",
    "monster.red.on_hit_share",
    "monster.red.growth",
    "monster.red.min_level",
    "monster.red.large",
    "monster.ancient_krug.hp",
    "monster.ancient_krug.hp_per_level",
    "monster.ancient_krug.ad",
    "monster.ancient_krug.ad_per_level",
    "monster.ancient_krug.armor",
    "monster.ancient_krug.armor_per_level",
    "monster.ancient_krug.magic_resist",
    "monster.ancient_krug.magic_resist_per_level",
    "monster.ancient_krug.attack_period_ms",
    "monster.ancient_krug.attack_windup_ms",
    "monster.ancient_krug.attack_range",
    "monster.ancient_krug.move_speed",
    "monster.ancient_krug.radius",
    "monster.ancient_krug.gold",
    "monster.ancient_krug.xp",
    "monster.ancient_krug.team_gold",
    "monster.ancient_krug.team_xp",
    "monster.ancient_krug.on_hit_share",
    "monster.ancient_krug.growth",
    "monster.ancient_krug.min_level",
    "monster.ancient_krug.large",
    "monster.krug.hp",
    "monster.krug.hp_per_level",
    "monster.krug.ad",
    "monster.krug.ad_per_level",
    "monster.krug.armor",
    "monster.krug.armor_per_level",
    "monster.krug.magic_resist",
    "monster.krug.magic_resist_per_level",
    "monster.krug.attack_period_ms",
    "monster.krug.attack_windup_ms",
    "monster.krug.attack_range",
    "monster.krug.move_speed",
    "monster.krug.radius",
    "monster.krug.gold",
    "monster.krug.xp",
    "monster.krug.team_gold",
    "monster.krug.team_xp",
    "monster.krug.on_hit_share",
    "monster.krug.growth",
    "monster.krug.min_level",
    "monster.krug.large",
    "monster.scuttler.hp",
    "monster.scuttler.hp_per_level",
    "monster.scuttler.ad",
    "monster.scuttler.ad_per_level",
    "monster.scuttler.armor",
    "monster.scuttler.armor_per_level",
    "monster.scuttler.magic_resist",
    "monster.scuttler.magic_resist_per_level",
    "monster.scuttler.attack_period_ms",
    "monster.scuttler.attack_windup_ms",
    "monster.scuttler.attack_range",
    "monster.scuttler.move_speed",
    "monster.scuttler.radius",
    "monster.scuttler.gold",
    "monster.scuttler.xp",
    "monster.scuttler.team_gold",
    "monster.scuttler.team_xp",
    "monster.scuttler.on_hit_share",
    "monster.scuttler.growth",
    "monster.scuttler.min_level",
    "monster.scuttler.large",
    "monster.dragon.hp",
    "monster.dragon.hp_per_level",
    "monster.dragon.ad",
    "monster.dragon.ad_per_level",
    "monster.dragon.armor",
    "monster.dragon.armor_per_level",
    "monster.dragon.magic_resist",
    "monster.dragon.magic_resist_per_level",
    "monster.dragon.attack_period_ms",
    "monster.dragon.attack_windup_ms",
    "monster.dragon.attack_range",
    "monster.dragon.move_speed",
    "monster.dragon.radius",
    "monster.dragon.gold",
    "monster.dragon.xp",
    "monster.dragon.team_gold",
    "monster.dragon.team_xp",
    "monster.dragon.on_hit_share",
    "monster.dragon.growth",
    "monster.dragon.min_level",
    "monster.dragon.large",
    "monster.elder.hp",
    "monster.elder.hp_per_level",
    "monster.elder.ad",
    "monster.elder.ad_per_level",
    "monster.elder.armor",
    "monster.elder.armor_per_level",
    "monster.elder.magic_resist",
    "monster.elder.magic_resist_per_level",
    "monster.elder.attack_period_ms",
    "monster.elder.attack_windup_ms",
    "monster.elder.attack_range",
    "monster.elder.move_speed",
    "monster.elder.radius",
    "monster.elder.gold",
    "monster.elder.xp",
    "monster.elder.team_gold",
    "monster.elder.team_xp",
    "monster.elder.on_hit_share",
    "monster.elder.growth",
    "monster.elder.min_level",
    "monster.elder.large",
    "monster.grub.hp",
    "monster.grub.hp_per_level",
    "monster.grub.ad",
    "monster.grub.ad_per_level",
    "monster.grub.armor",
    "monster.grub.armor_per_level",
    "monster.grub.magic_resist",
    "monster.grub.magic_resist_per_level",
    "monster.grub.attack_period_ms",
    "monster.grub.attack_windup_ms",
    "monster.grub.attack_range",
    "monster.grub.move_speed",
    "monster.grub.radius",
    "monster.grub.gold",
    "monster.grub.xp",
    "monster.grub.team_gold",
    "monster.grub.team_xp",
    "monster.grub.on_hit_share",
    "monster.grub.growth",
    "monster.grub.min_level",
    "monster.grub.large",
    "monster.herald.hp",
    "monster.herald.hp_per_level",
    "monster.herald.ad",
    "monster.herald.ad_per_level",
    "monster.herald.armor",
    "monster.herald.armor_per_level",
    "monster.herald.magic_resist",
    "monster.herald.magic_resist_per_level",
    "monster.herald.attack_period_ms",
    "monster.herald.attack_windup_ms",
    "monster.herald.attack_range",
    "monster.herald.move_speed",
    "monster.herald.radius",
    "monster.herald.gold",
    "monster.herald.xp",
    "monster.herald.team_gold",
    "monster.herald.team_xp",
    "monster.herald.on_hit_share",
    "monster.herald.growth",
    "monster.herald.min_level",
    "monster.herald.large",
    "monster.baron.hp",
    "monster.baron.hp_per_level",
    "monster.baron.ad",
    "monster.baron.ad_per_level",
    "monster.baron.armor",
    "monster.baron.armor_per_level",
    "monster.baron.magic_resist",
    "monster.baron.magic_resist_per_level",
    "monster.baron.attack_period_ms",
    "monster.baron.attack_windup_ms",
    "monster.baron.attack_range",
    "monster.baron.move_speed",
    "monster.baron.radius",
    "monster.baron.gold",
    "monster.baron.xp",
    "monster.baron.team_gold",
    "monster.baron.team_xp",
    "monster.baron.on_hit_share",
    "monster.baron.growth",
    "monster.baron.min_level",
    "monster.baron.large",
    "role.top.hp_share",
    "role.top.ad_share",
    "role.top.orb_share",
    "role.top.attack_range",
    "role.top.monster_share",
    "role.top.smite",
    "role.top.pet",
    "role.top.income",
    "role.jungle.hp_share",
    "role.jungle.ad_share",
    "role.jungle.orb_share",
    "role.jungle.attack_range",
    "role.jungle.monster_share",
    "role.jungle.smite",
    "role.jungle.pet",
    "role.jungle.income",
    "role.mid.hp_share",
    "role.mid.ad_share",
    "role.mid.orb_share",
    "role.mid.attack_range",
    "role.mid.monster_share",
    "role.mid.smite",
    "role.mid.pet",
    "role.mid.income",
    "role.carry.hp_share",
    "role.carry.ad_share",
    "role.carry.orb_share",
    "role.carry.attack_range",
    "role.carry.monster_share",
    "role.carry.smite",
    "role.carry.pet",
    "role.carry.income",
    "role.support.hp_share",
    "role.support.ad_share",
    "role.support.orb_share",
    "role.support.attack_range",
    "role.support.monster_share",
    "role.support.smite",
    "role.support.pet",
    "role.support.income",
};
static_assert(sizeof(RiftValues) == RIFT_VALUE_COUNT * sizeof(std::int32_t));
static_assert(std::is_trivially_copyable_v<RiftValues> && std::is_standard_layout_v<RiftValues>);

}  // namespace lanesim
