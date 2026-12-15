// Replays: a ruleset, the commands of each tick, and state digests to check a playback against.
//
// A replay file is self-contained. It embeds the ruleset's TOML text, so it plays back
// under the rules it was recorded with, and it names the mechanics version, so an engine
// with different rules in code refuses it. The same file plays in Python and in the browser.
//
// File layout, all integers little-endian:
//   "LSRP"  format version  mechanics version  tick count  outcome  digest interval
//   ruleset length  command count  digest count                    (the name, then 8 fields of 4 bytes)
//   the ruleset text
//   the commands, 24 bytes each: tick, tag, team, kind, 0, x, y, serial, amount
//   the digests, 32 bytes each: the state after every `digest interval` ticks
//   the digest of the final state
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "command.hpp"
#include "digest.hpp"
#include "game.hpp"

namespace lanesim {

inline constexpr std::uint32_t REPLAY_FORMAT_VERSION = 2;  // 2: commands grew to 24 bytes at stage S2

struct Replay {
    std::string ruleset_text;
    std::uint32_t tick_count = 0;
    // Failure::None for a game that was still running. Otherwise the game failed during the
    // step after `tick_count`, and a playback must fail there in the same way.
    Failure outcome = Failure::None;
    std::uint32_t digest_interval = 30;
    // commands[i] is applied at the start of the step that leaves tick command_ticks[i].
    // Both are ordered by tick.
    std::vector<Command> commands;
    std::vector<std::uint32_t> command_ticks;
    std::vector<Digest> digests;
    Digest final_digest{};
};

std::vector<std::byte> encode_replay(const Replay& replay);

// Returns nothing and writes the reason into `error` when the bytes are not a replay this
// engine can play: damaged, another format version, or another mechanics version.
std::optional<Replay> decode_replay(std::span<const std::byte> bytes, std::string& error);

// A game that remembers its commands and digests, so that it can be saved as a replay.
class Recorder {
public:
    static std::optional<Recorder> start(std::string_view ruleset_text, std::uint32_t digest_interval, std::string& error);

    const Game& game() const { return game_; }
    StepResult step(std::span<const Command> commands = {});

    // The replay of everything up to now.
    Replay replay() const;

private:
    Recorder(const Ruleset& rules, std::string_view ruleset_text, std::uint32_t digest_interval);

    Game game_;
    Replay replay_;
};

enum class PlaybackStatus : std::uint8_t {
    Playing,
    Finished,  // every tick was played and every digest matched
    Diverged,  // a digest did not match: this engine does not reproduce the recorded game
};

// Plays a replay one tick at a time and checks the recorded digests on the way.
class Player {
public:
    static std::optional<Player> open(Replay replay, std::string& error);

    const Game& game() const { return game_; }
    const Replay& replay() const { return replay_; }
    PlaybackStatus status() const { return status_; }

    PlaybackStatus step();
    PlaybackStatus run_to_end();

private:
    Player(const Ruleset& rules, Replay replay);
    void finish_if_at_end();

    Game game_;
    Replay replay_;
    std::size_t next_command_ = 0;
    PlaybackStatus status_ = PlaybackStatus::Playing;
};

}  // namespace lanesim
