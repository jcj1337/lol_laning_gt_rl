// The full map's C interface for the browser, beside the lane's in exports.cpp. It plays a replay
// (engine/rift/rift_replay.hpp) back and forth and shows what it holds. One replay is open at a time.
//
// Bytes and results cross as in exports.cpp, through two buffers of this file's own: rift_input
// and rift_output. A function that can fail returns 1 on success and 0 on failure, with the
// reason as text in the output buffer.
//
// Two games of the same replay run here. The player is the one on show. The scout runs ahead when
// the page has time for it (rift_scan) and finds the events for the timeline. Whichever comes
// first to a multiple of SNAPSHOT_EVERY leaves a snapshot there, which is what makes it quick to
// go to another tick.
//
// RiftPlayer stops at the first digest that does not match. A person who watches a game wants to
// see the rest of it and to be told, so this file compares the digests itself and plays on.
#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <emscripten/emscripten.h>

#include "rift_replay.hpp"
#include "rift_view.hpp"

namespace {

using namespace lanesim;

inline constexpr std::uint32_t SNAPSHOT_EVERY = 300;  // ten seconds. About 26 kB each.

inline constexpr std::uint32_t NO_MISMATCH = 0xFFFFFFFF;

struct Session {
    RiftPlayer player;
    RiftPlayer scout;
    std::vector<Digest> digests;  // the state after every digest_interval ticks, as recorded
    std::uint32_t digest_interval;
    std::uint32_t first_mismatch;  // the first tick at which either game was found to differ
    std::vector<RiftSnapshot> snapshots;  // number i was taken at tick i * SNAPSHOT_EVERY
    std::vector<RiftEvent> events;
};

// Everything the page draws of one tick, in the order of RecordKind.
struct Records {
    RiftGameView game;
    RiftChampionViews champions;
    RiftMinionViews minions;
    RiftStructureViews structures;
    RiftMonsterViews monsters;
    RiftCampViews camps;
    RiftWardViews wards;
    RiftProjectileViews projectiles;
    RiftAreaViews areas;
    RiftSightingViews sightings;
};

enum class RecordKind : std::uint32_t { Game = 0, Champion = 1, Minion = 2, Structure = 3, Monster = 4, Camp = 5, Ward = 6, Projectile = 7, Area = 8, Sighting = 9, Event = 10 };
inline constexpr std::size_t RECORD_KINDS = 11;

struct GroundCells {
    std::vector<std::uint8_t> ground;  // Ground as a number
    std::vector<std::uint8_t> brush;   // the patch, 0 outside brush
};

std::vector<std::byte> g_input;
std::vector<std::byte> g_output;
std::optional<Session> g_session;
Records g_records{};
std::array<std::uint32_t, RECORD_KINDS> g_counts{};
GroundCells g_cells;
SightGrid g_sight{};
Digest g_digest{};

int fail(std::string_view message) {
    const std::span<const std::byte> bytes = std::as_bytes(std::span(message));
    g_output.assign(bytes.begin(), bytes.end());
    return 0;
}

void remember(Session& session, const RiftGame& game) {
    if (game.state().tick == session.snapshots.size() * SNAPSHOT_EVERY) {
        session.snapshots.push_back(game.snapshot());
    }
}

void compare(Session& session, const RiftPlayer& player) {
    const std::uint32_t tick = player.game().state().tick;
    const std::uint32_t interval = session.digest_interval;
    const bool differs = tick != 0 && tick % interval == 0 && player.game().digest() != session.digests[tick / interval - 1];
    if (differs || player.status() == RiftPlayback::Diverged) {
        session.first_mismatch = std::min(session.first_mismatch, tick);
    }
}

// Steps up to `ticks` ticks and returns how many were completed.
std::uint32_t play(Session& session, RiftPlayer& player, std::uint32_t ticks) {
    const std::uint32_t from = player.game().state().tick;
    for (std::uint32_t i = 0; i < ticks && player.status() == RiftPlayback::Playing; ++i) {
        player.step();
        compare(session, player);
        remember(session, player.game());
    }
    return player.game().state().tick - from;
}

// 0: playing. 1: at the replay's end. 2: stopped earlier, because the engine refused a recorded order
// or ended the game.
std::uint32_t status_of(const RiftPlayer& player) {
    if (player.status() == RiftPlayback::Playing) {
        return 0;
    }
    return player.game().state().tick == player.replay().tick_count ? 1 : 2;
}

const RiftTuning* tuning() { return g_session ? &g_session->player.game().tuning() : nullptr; }

void read_cells(const RiftMap& map) {
    g_cells.ground.clear();
    g_cells.brush.clear();
    for (int row = -RiftMap::MIDDLE; row <= RiftMap::MIDDLE; ++row) {
        for (int col = -RiftMap::MIDDLE; col <= RiftMap::MIDDLE; ++col) {
            const Vec2 p{static_cast<float>(col) * RiftMap::CELL, static_cast<float>(row) * RiftMap::CELL};
            g_cells.ground.push_back(static_cast<std::uint8_t>(map.ground_at(p)));
            g_cells.brush.push_back(map.brush_at(p));
        }
    }
}

}  // namespace

extern "C" {

EMSCRIPTEN_KEEPALIVE std::uint8_t* rift_input(std::uint32_t size) {
    g_input.assign(size, std::byte{0});
    return reinterpret_cast<std::uint8_t*>(g_input.data());
}
EMSCRIPTEN_KEEPALIVE const std::uint8_t* rift_output() { return reinterpret_cast<const std::uint8_t*>(g_output.data()); }
EMSCRIPTEN_KEEPALIVE std::uint32_t rift_output_size() { return static_cast<std::uint32_t>(g_output.size()); }

EMSCRIPTEN_KEEPALIVE std::uint32_t rift_mechanics_version() { return RIFT_MECHANICS_VERSION; }
EMSCRIPTEN_KEEPALIVE std::uint32_t rift_ticks_per_second() { return TICKS_PER_SECOND; }
EMSCRIPTEN_KEEPALIVE std::uint32_t rift_subticks_per_tick() { return SUBTICKS_PER_TICK; }

// ---------------------------------------------------------------------------------------- playback

// Opens a replay at tick 0 in place of the one before. Input: the bytes of a replay file.
// When it fails, the replay that was open stays.
EMSCRIPTEN_KEEPALIVE int rift_open_replay() {
    std::string error;
    std::optional<RiftReplay> replay = decode_rift_replay(g_input, error);
    if (!replay) {
        return fail(error);
    }
    std::vector<Digest> digests = std::move(replay->digests);
    const std::uint32_t digest_interval = replay->digest_interval;
    replay->digests.clear();
    replay->digest_interval = MAX_TICK + 1;  // no tick is a multiple of it, so the player checks only the end
    std::optional<RiftPlayer> player = RiftPlayer::open(std::move(*replay), error);
    if (!player) {
        return fail(error);
    }
    read_cells(*player->game().tuning().map);
    g_session.emplace(Session{.player = *player,
                              .scout = *player,
                              .digests = std::move(digests),
                              .digest_interval = digest_interval,
                              .first_mismatch = NO_MISMATCH,
                              .snapshots = {},
                              .events = {}});
    compare(*g_session, g_session->player);
    remember(*g_session, g_session->player.game());
    g_counts = {};
    return 1;
}

EMSCRIPTEN_KEEPALIVE int rift_is_open() { return g_session ? 1 : 0; }

// Advances the game on show by up to `ticks` ticks and returns how many were completed. It stops
// early at the replay's end.
EMSCRIPTEN_KEEPALIVE std::uint32_t rift_step(std::uint32_t ticks) { return g_session ? play(*g_session, g_session->player, ticks) : 0; }

// Goes toward `tick`, forward or back, and returns the tick reached. It plays at most `most` ticks,
// so a page can call it again until it is there and draw in between.
EMSCRIPTEN_KEEPALIVE std::uint32_t rift_seek(std::uint32_t tick, std::uint32_t most) {
    if (!g_session) {
        return 0;
    }
    Session& session = *g_session;
    const std::uint32_t target = std::min(tick, session.player.replay().tick_count);
    const std::size_t number = std::min<std::size_t>(target / SNAPSHOT_EVERY, session.snapshots.size() - 1);
    const std::uint32_t now = session.player.game().state().tick;
    if (target < now || number * SNAPSHOT_EVERY > now) {
        session.player.jump(session.snapshots[number]);
    }
    play(session, session.player, std::min(target - session.player.game().state().tick, most));
    return session.player.game().state().tick;
}

// Lets the scout play up to `ticks` more ticks and returns the tick it has reached. Snapshots and
// events exist up to there.
EMSCRIPTEN_KEEPALIVE std::uint32_t rift_scan(std::uint32_t ticks) {
    if (!g_session) {
        return 0;
    }
    Session& session = *g_session;
    for (std::uint32_t i = 0; i < ticks && session.scout.status() == RiftPlayback::Playing; ++i) {
        const RiftState before = session.scout.game().state();
        play(session, session.scout, 1);
        if (session.scout.game().state().tick != before.tick) {
            append_events(before, session.scout.game().state(), session.scout.game().tuning(), session.events);
        }
    }
    return session.scout.game().state().tick;
}

EMSCRIPTEN_KEEPALIVE std::uint32_t rift_tick() { return g_session ? g_session->player.game().state().tick : 0; }
EMSCRIPTEN_KEEPALIVE std::uint32_t rift_replay_ticks() { return g_session ? g_session->player.replay().tick_count : 0; }
// The two answer with a number of status_of.
EMSCRIPTEN_KEEPALIVE std::uint32_t rift_playback_status() { return g_session ? status_of(g_session->player) : 0; }
EMSCRIPTEN_KEEPALIVE std::uint32_t rift_scan_status() { return g_session ? status_of(g_session->scout) : 0; }
// The first tick at which this engine's game was found to differ from the recorded one, or
// 0xFFFFFFFF. The recording is verified when this is still so after the scout reached the end.
EMSCRIPTEN_KEEPALIVE std::uint32_t rift_mismatch_tick() { return g_session ? g_session->first_mismatch : NO_MISMATCH; }

// 32 bytes: the digest of the state on show.
EMSCRIPTEN_KEEPALIVE const std::uint8_t* rift_digest() {
    g_digest = g_session ? g_session->player.game().digest() : Digest{};
    return g_digest.data();
}

// ----------------------------------------------------------------------------------------- records

// Reads the state on show into the record arrays of rift_view.hpp. The three functions below give
// an array's length, address and record size by RecordKind. The sizes let the page check that it
// reads the layout this module wrote. The events are those the scout has found, of all ticks so far.
EMSCRIPTEN_KEEPALIVE int rift_collect() {
    if (!g_session) {
        return fail("no replay is open");
    }
    const RiftState& s = g_session->player.game().state();
    const RiftTuning& t = g_session->player.game().tuning();
    g_records.game = game_view(s, t);
    const std::array<std::size_t, RECORD_KINDS> counts{1,
                                                       collect_champions(s, t, g_records.champions),
                                                       collect_minions(s, t, g_records.minions),
                                                       collect_structures(s, t, g_records.structures),
                                                       collect_monsters(s, t, g_records.monsters),
                                                       collect_camps(s, t, g_records.camps),
                                                       collect_wards(s, t, g_records.wards),
                                                       collect_projectiles(s, g_records.projectiles),
                                                       collect_areas(s, t, g_records.areas),
                                                       collect_sightings(s, g_records.sightings),
                                                       g_session->events.size()};
    for (std::size_t kind = 0; kind < RECORD_KINDS; ++kind) {
        g_counts[kind] = static_cast<std::uint32_t>(counts[kind]);
    }
    return 1;
}

EMSCRIPTEN_KEEPALIVE std::uint32_t rift_record_count(std::uint32_t kind) { return kind < RECORD_KINDS ? g_counts[kind] : 0; }

EMSCRIPTEN_KEEPALIVE const void* rift_records(std::uint32_t kind) {
    switch (static_cast<RecordKind>(kind)) {
        case RecordKind::Game: return &g_records.game;
        case RecordKind::Champion: return g_records.champions.data();
        case RecordKind::Minion: return g_records.minions.data();
        case RecordKind::Structure: return g_records.structures.data();
        case RecordKind::Monster: return g_records.monsters.data();
        case RecordKind::Camp: return g_records.camps.data();
        case RecordKind::Ward: return g_records.wards.data();
        case RecordKind::Projectile: return g_records.projectiles.data();
        case RecordKind::Area: return g_records.areas.data();
        case RecordKind::Sighting: return g_records.sightings.data();
        case RecordKind::Event: return g_session ? g_session->events.data() : nullptr;
    }
    return nullptr;
}

EMSCRIPTEN_KEEPALIVE std::uint32_t rift_record_size(std::uint32_t kind) {
    constexpr std::array<std::size_t, RECORD_KINDS> SIZES{sizeof(RiftGameView),       sizeof(RiftChampionView), sizeof(RiftMinionView), sizeof(RiftStructureView),
                                                          sizeof(RiftMonsterView),    sizeof(RiftCampView),     sizeof(RiftWardView),   sizeof(RiftProjectileView),
                                                          sizeof(RiftAreaView),       sizeof(RiftSightingView), sizeof(RiftEvent)};
    return kind < RECORD_KINDS ? static_cast<std::uint32_t>(SIZES[kind]) : 0;
}

// --------------------------------------------------------------------------------- the map and rules

// The ground is a square of cells, the bottom row first. Cell (col, row) from the middle is centred
// on (col, row) times the cell's size.
EMSCRIPTEN_KEEPALIVE std::uint32_t rift_map_side() { return static_cast<std::uint32_t>(RiftMap::SIZE); }
EMSCRIPTEN_KEEPALIVE float rift_map_cell() { return RiftMap::CELL; }
EMSCRIPTEN_KEEPALIVE const std::uint8_t* rift_ground() { return g_cells.ground.data(); }
EMSCRIPTEN_KEEPALIVE const std::uint8_t* rift_brush() { return g_cells.brush.data(); }

// The way a team's minions walk along a lane: pairs of x and y.
EMSCRIPTEN_KEEPALIVE std::uint32_t rift_path_points(std::uint32_t team, std::uint32_t lane) {
    return g_session && team < TEAMS && lane < LANE_COUNT ? static_cast<std::uint32_t>(tuning()->paths[team][lane].count) : 0;
}
EMSCRIPTEN_KEEPALIVE const Vec2* rift_path(std::uint32_t team, std::uint32_t lane) {
    return g_session && team < TEAMS && lane < LANE_COUNT ? tuning()->paths[team][lane].points.data() : nullptr;
}
// One x and y.
EMSCRIPTEN_KEEPALIVE const Vec2* rift_fountain(std::uint32_t team) { return g_session && team < TEAMS ? &tuning()->fountains[team] : nullptr; }

// What a team sees now, as a grid of 1 and 0 with the bottom row first (collect_sight in rift_view.hpp).
EMSCRIPTEN_KEEPALIVE std::uint32_t rift_sight_side() { return static_cast<std::uint32_t>(SIGHT_SIDE); }
EMSCRIPTEN_KEEPALIVE const std::uint8_t* rift_sight(std::uint32_t team) {
    if (!g_session || team >= TEAMS) {
        return nullptr;
    }
    collect_sight(g_session->player.game().state(), *tuning(), static_cast<Team>(team), g_sight);
    return g_sight.data();
}

// The values of the open replay's rules by position: first the lane ruleset's, then the full map's.
// rift_rule_key leaves the key in the output buffer.
EMSCRIPTEN_KEEPALIVE std::uint32_t rift_rule_count() { return static_cast<std::uint32_t>(RULE_COUNT + RIFT_VALUE_COUNT); }

EMSCRIPTEN_KEEPALIVE int rift_rule_key(std::uint32_t index) {
    if (index >= RULE_COUNT + RIFT_VALUE_COUNT) {
        return fail("no such value");
    }
    const std::string key = index < RULE_COUNT ? rule_key(index) : std::string(RIFT_KEYS[index - RULE_COUNT]);
    const std::span<const std::byte> bytes = std::as_bytes(std::span(key));
    g_output.assign(bytes.begin(), bytes.end());
    return 1;
}

EMSCRIPTEN_KEEPALIVE std::int32_t rift_rule_value(std::uint32_t index) {
    if (!g_session || index >= RULE_COUNT + RIFT_VALUE_COUNT) {
        return 0;
    }
    if (index < RULE_COUNT) {
        return rule_value(tuning()->values, index);
    }
    return std::bit_cast<std::array<std::int32_t, RIFT_VALUE_COUNT>>(tuning()->rift)[index - RULE_COUNT];
}

}  // extern "C"
