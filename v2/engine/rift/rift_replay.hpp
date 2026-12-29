// Replays of the full map. As for the lane (core/replay.hpp), a file is self-contained: it carries
// the texts of its rules and its map, the seed, every command, and digests to check a playback.
//
// File layout, all integers little-endian:
//   "RFTR"  format version  mechanics version  seed (8 bytes)  tick count  outcome  digest interval
//   five text lengths  command count  digest count      (the name, then 14 fields of 4 bytes)
//   the texts: ruleset, rules, map, terrain, overrides
//   the commands, 24 bytes each: tick, tag, team, champion, target kind, x, y, serial, amount
//   the digests, 32 bytes each: the state after every `digest interval` ticks
//   the digest of the final state
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "digest.hpp"
#include "rift_game.hpp"

namespace lanesim {

inline constexpr std::uint32_t RIFT_REPLAY_FORMAT_VERSION = 1;

struct RiftReplay {
    RiftSources sources;
    std::uint64_t seed = 0;
    std::uint32_t tick_count = 0;
    Failure outcome = Failure::None;  // as Replay::outcome
    std::uint32_t digest_interval = 300;
    std::vector<RiftCommand> commands;
    std::vector<std::uint32_t> command_ticks;  // commands[i] belongs to the step that leaves this tick
    std::vector<Digest> digests;
    Digest final_digest{};
};

std::vector<std::byte> encode_rift_replay(const RiftReplay& replay);
std::optional<RiftReplay> decode_rift_replay(std::span<const std::byte> bytes, std::string& error);

// A game that remembers its commands and digests.
class RiftRecorder {
public:
    RiftRecorder(std::shared_ptr<const RiftSetup> setup, std::uint64_t seed, std::uint32_t digest_interval);

    const RiftGame& game() const { return game_; }
    RiftStep step(std::span<const RiftCommand> commands = {});
    RiftReplay replay() const;

private:
    RiftGame game_;
    RiftReplay replay_;
};

enum class RiftPlayback : std::uint8_t {
    Playing,
    Finished,  // every tick was played and every digest matched
    Diverged,  // a digest did not match: this engine does not reproduce the recorded game
};

class RiftPlayer {
public:
    static std::optional<RiftPlayer> open(RiftReplay replay, std::string& error);

    const RiftGame& game() const { return game_; }
    const RiftReplay& replay() const { return replay_; }
    RiftPlayback status() const { return status_; }
    // The commands of the step that comes next, for a viewer that shows orders.
    std::span<const RiftCommand> next_commands() const;

    RiftPlayback step();
    RiftPlayback run_to_end();
    // Goes to another tick of the same game, from a snapshot taken there earlier.
    std::string_view jump(std::span<const std::byte> snapshot);

private:
    RiftPlayer(std::shared_ptr<const RiftSetup> setup, RiftReplay replay);
    void check_digest();

    RiftGame game_;
    RiftReplay replay_;
    std::size_t next_command_ = 0;
    RiftPlayback status_ = RiftPlayback::Playing;
};

}  // namespace lanesim
