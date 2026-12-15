// The engine's C interface for the browser. One session lives in this module at a time:
// either a live game that is being recorded, or the playback of a replay.
//
// Bytes cross the boundary through two buffers that this module owns. JavaScript asks for
// an input buffer with ls_input(size), writes into the module's memory there, and calls a
// function that reads it. A function that produces bytes (a replay, an error message)
// leaves them in the output buffer: ls_output() and ls_output_size().
//
// Functions that can fail return 1 on success and 0 on failure, with the reason as text
// in the output buffer.
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <emscripten/emscripten.h>

#include "replay.hpp"
#include "view.hpp"

namespace {

using namespace lanesim;

std::vector<std::byte> g_input;
std::vector<std::byte> g_output;
std::optional<Recorder> g_recorder;
std::optional<Player> g_player;
std::vector<Command> g_pending;  // placed since the last step, applied by the next one
MinionViews g_minions{};
TowerViews g_towers{};
ProjectileViews g_projectiles{};
Digest g_digest{};

const Game* current_game() {
    if (g_recorder) {
        return &g_recorder->game();
    }
    if (g_player) {
        return &g_player->game();
    }
    return nullptr;
}

int fail(std::string_view message) {
    const std::span<const std::byte> bytes = std::as_bytes(std::span(message));
    g_output.assign(bytes.begin(), bytes.end());
    return 0;
}

// Queues a command for the next step of the live game, after the engine's own check.
int queue(const Command& command) {
    const Game& game = g_recorder->game();
    const std::string_view error = command_error(command, game.rules(), game.state());
    if (!error.empty()) {
        return fail(error);
    }
    g_pending.push_back(command);
    return 1;
}

std::string_view input_text() { return {reinterpret_cast<const char*>(g_input.data()), g_input.size()}; }

}  // namespace

extern "C" {

EMSCRIPTEN_KEEPALIVE std::uint8_t* ls_input(std::uint32_t size) {
    g_input.assign(size, std::byte{0});
    return reinterpret_cast<std::uint8_t*>(g_input.data());
}

EMSCRIPTEN_KEEPALIVE const std::uint8_t* ls_output() { return reinterpret_cast<const std::uint8_t*>(g_output.data()); }
EMSCRIPTEN_KEEPALIVE std::uint32_t ls_output_size() { return static_cast<std::uint32_t>(g_output.size()); }

EMSCRIPTEN_KEEPALIVE std::uint32_t ls_mechanics_version() { return MECHANICS_VERSION; }
EMSCRIPTEN_KEEPALIVE std::uint32_t ls_ticks_per_second() { return TICKS_PER_SECOND; }
EMSCRIPTEN_KEEPALIVE std::uint32_t ls_minions_per_team() { return MINIONS_PER_TEAM; }

// Starts a live, recorded game at tick 0. Input: the ruleset's TOML text.
EMSCRIPTEN_KEEPALIVE int ls_start(std::uint32_t digest_interval) {
    std::string error;
    std::optional<Recorder> recorder = Recorder::start(input_text(), digest_interval, error);
    if (!recorder) {
        return fail(error);
    }
    g_player.reset();
    g_pending.clear();
    g_recorder = std::move(recorder);
    return 1;
}

// Starts the playback of a replay at tick 0. Input: the bytes of a replay file.
EMSCRIPTEN_KEEPALIVE int ls_open_replay() {
    std::string error;
    std::optional<Replay> replay = decode_replay(g_input, error);
    if (!replay) {
        return fail(error);
    }
    std::optional<Player> player = Player::open(std::move(*replay), error);
    if (!player) {
        return fail(error);
    }
    g_recorder.reset();
    g_pending.clear();
    g_player = std::move(player);
    return 1;
}

// 0: no session. 1: a live game. 2: a playback.
EMSCRIPTEN_KEEPALIVE int ls_mode() { return g_recorder ? 1 : g_player ? 2 : 0; }

// Queues a minion for the next step of a live game. Refuses a placement the engine would refuse.
EMSCRIPTEN_KEEPALIVE int ls_place_minion(std::uint32_t team, std::uint32_t kind, float x, float y) {
    if (!g_recorder) {
        return fail("minions can be placed in a live game only");
    }
    if (team >= TEAMS || kind >= MINION_KINDS) {
        return fail("no such team or minion kind");
    }
    return queue({.tag = CommandTag::PlaceMinion,
                  .team = static_cast<Team>(team),
                  .kind = static_cast<MinionKind>(kind),
                  .reserved = 0,
                  .pos = {x, y},
                  .serial = 0,
                  .amount = 0});
}

// The hand tools. Each queues a command for the next step of a live game and refuses a
// minion that is not alive now. `amount` is in hundredths of a hit point.
EMSCRIPTEN_KEEPALIVE int ls_remove_minion(std::uint32_t team, std::uint32_t serial) {
    if (!g_recorder || team >= TEAMS) {
        return fail("minions can be removed in a live game only, from a team that exists");
    }
    return queue({.tag = CommandTag::RemoveMinion, .team = static_cast<Team>(team), .kind = MinionKind::Melee, .reserved = 0, .pos = {}, .serial = serial, .amount = 0});
}

EMSCRIPTEN_KEEPALIVE int ls_damage_minion(std::uint32_t team, std::uint32_t serial, std::int32_t amount) {
    if (!g_recorder || team >= TEAMS) {
        return fail("minions can be damaged in a live game only, on a team that exists");
    }
    return queue({.tag = CommandTag::DamageMinion, .team = static_cast<Team>(team), .kind = MinionKind::Melee, .reserved = 0, .pos = {}, .serial = serial, .amount = amount});
}

// Advances up to `ticks` ticks and returns how many were completed. It stops early when a
// live game fails, or when a playback ends or diverges.
EMSCRIPTEN_KEEPALIVE std::uint32_t ls_step(std::uint32_t ticks) {
    std::uint32_t done = 0;
    if (ticks == 0) {
        return 0;  // queued minions wait for a step that runs
    }
    if (g_recorder) {
        while (done < ticks && g_recorder->step(g_pending) == StepResult::Advanced) {
            g_pending.clear();
            done += 1;
        }
        g_pending.clear();
    } else if (g_player) {
        while (done < ticks && g_player->status() == PlaybackStatus::Playing) {
            const std::uint32_t before = g_player->game().state().tick;
            g_player->step();
            done += g_player->game().state().tick - before;
        }
    }
    return done;
}

EMSCRIPTEN_KEEPALIVE std::uint32_t ls_tick() {
    const Game* game = current_game();
    return game != nullptr ? game->state().tick : 0;
}

// The Failure code of the game: 0 while it runs.
EMSCRIPTEN_KEEPALIVE std::uint32_t ls_failure() {
    const Game* game = current_game();
    return game != nullptr ? static_cast<std::uint32_t>(game->state().failure) : 0;
}

// For a playback. 0: playing. 1: finished, every digest matched. 2: diverged.
EMSCRIPTEN_KEEPALIVE std::uint32_t ls_playback_status() {
    return g_player ? static_cast<std::uint32_t>(g_player->status()) : 0;
}

EMSCRIPTEN_KEEPALIVE std::uint32_t ls_replay_ticks() { return g_player ? g_player->replay().tick_count : 0; }

EMSCRIPTEN_KEEPALIVE std::uint32_t ls_waves_started() {
    const Game* game = current_game();
    return game != nullptr ? game->state().spawner.waves_started : 0;
}

// When the next wave starts to spawn, in sub-ticks (ls_subticks_per_tick of them per tick).
EMSCRIPTEN_KEEPALIVE std::uint32_t ls_next_wave_due() {
    const Game* game = current_game();
    return game != nullptr ? game->state().spawner.next_wave_due : 0;
}

EMSCRIPTEN_KEEPALIVE std::uint32_t ls_subticks_per_tick() { return SUBTICKS_PER_TICK; }

// 32 bytes: the digest of the current state.
EMSCRIPTEN_KEEPALIVE const std::uint8_t* ls_digest() {
    const Game* game = current_game();
    g_digest = game != nullptr ? game->digest() : Digest{};
    return g_digest.data();
}

// 32 bytes: the hash of the session's ruleset.
EMSCRIPTEN_KEEPALIVE const std::uint8_t* ls_ruleset_hash() {
    const Game* game = current_game();
    g_digest = game != nullptr ? game->rules().hash() : Digest{};
    return g_digest.data();
}

// Ruleset values by position in RULESET_FIELDS. ls_rule_key leaves the key in the output buffer.
EMSCRIPTEN_KEEPALIVE std::uint32_t ls_rule_count() { return static_cast<std::uint32_t>(RULESET_FIELDS.size()); }

EMSCRIPTEN_KEEPALIVE int ls_rule_key(std::uint32_t index) {
    if (index >= RULESET_FIELDS.size()) {
        return fail("no such ruleset value");
    }
    const std::span<const std::byte> bytes = std::as_bytes(std::span(RULESET_FIELDS[index].key));
    g_output.assign(bytes.begin(), bytes.end());
    return 1;
}

EMSCRIPTEN_KEEPALIVE std::int32_t ls_rule_value(std::uint32_t index) {
    const Game* game = current_game();
    if (game == nullptr || index >= RULESET_FIELDS.size()) {
        return 0;
    }
    return game->rules().values().*RULESET_FIELDS[index].member;
}

// Each collect function fills its buffer with one record per unit and returns how many.
// The record layouts are MinionView, TowerView and ProjectileView in engine/core/view.hpp,
// and the size functions let the page check that it reads the layout this module wrote.
EMSCRIPTEN_KEEPALIVE std::uint32_t ls_collect_minions() {
    const Game* game = current_game();
    return game != nullptr ? static_cast<std::uint32_t>(collect_minions(game->state(), game->rules().values(), g_minions)) : 0;
}
EMSCRIPTEN_KEEPALIVE const MinionView* ls_minion_buffer() { return g_minions.data(); }
EMSCRIPTEN_KEEPALIVE std::uint32_t ls_minion_view_size() { return sizeof(MinionView); }

EMSCRIPTEN_KEEPALIVE std::uint32_t ls_collect_towers() {
    const Game* game = current_game();
    return game != nullptr ? static_cast<std::uint32_t>(collect_towers(game->state(), game->rules().values(), g_towers)) : 0;
}
EMSCRIPTEN_KEEPALIVE const TowerView* ls_tower_buffer() { return g_towers.data(); }
EMSCRIPTEN_KEEPALIVE std::uint32_t ls_tower_view_size() { return sizeof(TowerView); }

EMSCRIPTEN_KEEPALIVE std::uint32_t ls_collect_projectiles() {
    const Game* game = current_game();
    return game != nullptr ? static_cast<std::uint32_t>(collect_projectiles(game->state(), g_projectiles)) : 0;
}
EMSCRIPTEN_KEEPALIVE const ProjectileView* ls_projectile_buffer() { return g_projectiles.data(); }
EMSCRIPTEN_KEEPALIVE std::uint32_t ls_projectile_view_size() { return sizeof(ProjectileView); }

// Leaves the replay of the live game so far in the output buffer.
EMSCRIPTEN_KEEPALIVE int ls_save_replay() {
    if (!g_recorder) {
        return fail("only a live game can be saved");
    }
    g_output = encode_replay(g_recorder->replay());
    return 1;
}

}  // extern "C"
