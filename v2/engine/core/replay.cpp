#include "replay.hpp"

#include <cstring>
#include <utility>

#include "bytes.hpp"
#include "ruleset_toml.hpp"

namespace lanesim {
namespace {

constexpr std::string_view MAGIC = "LSRP";
constexpr std::size_t HEADER_SIZE = 36;
constexpr std::size_t COMMAND_SIZE = 24;
constexpr std::size_t DIGEST_SIZE = 32;

}  // namespace

std::vector<std::byte> encode_replay(const Replay& replay) {
    ByteWriter out(HEADER_SIZE + replay.ruleset_text.size() + COMMAND_SIZE * replay.commands.size() +
                DIGEST_SIZE * (replay.digests.size() + 1));
    out.text(MAGIC);
    out.u32(REPLAY_FORMAT_VERSION);
    out.u32(MECHANICS_VERSION);
    out.u32(replay.tick_count);
    out.u32(static_cast<std::uint32_t>(replay.outcome));
    out.u32(replay.digest_interval);
    out.u32(static_cast<std::uint32_t>(replay.ruleset_text.size()));
    out.u32(static_cast<std::uint32_t>(replay.commands.size()));
    out.u32(static_cast<std::uint32_t>(replay.digests.size()));
    out.text(replay.ruleset_text);
    for (std::size_t i = 0; i < replay.commands.size(); ++i) {
        const Command& command = replay.commands[i];
        out.u32(replay.command_ticks[i]);
        out.u8(static_cast<std::uint8_t>(command.tag));
        out.u8(command.team);
        out.u8(static_cast<std::uint8_t>(command.kind));
        out.u8(static_cast<std::uint8_t>(command.target_kind));
        out.f32(command.pos.x);
        out.f32(command.pos.y);
        out.u32(command.serial);
        out.u32(static_cast<std::uint32_t>(command.amount));
    }
    for (const Digest& digest : replay.digests) {
        out.digest(digest);
    }
    out.digest(replay.final_digest);
    return std::move(out).take();
}

std::optional<Replay> decode_replay(std::span<const std::byte> bytes, std::string& error) {
    if (bytes.size() < HEADER_SIZE || std::memcmp(bytes.data(), MAGIC.data(), MAGIC.size()) != 0) {
        error = "not a lanesim replay";
        return std::nullopt;
    }
    ByteReader in(bytes.subspan(MAGIC.size()));
    const std::uint32_t format_version = in.u32();
    const std::uint32_t mechanics_version = in.u32();
    if (format_version != REPLAY_FORMAT_VERSION) {
        error = "replay format version " + std::to_string(format_version) + " is not supported";
        return std::nullopt;
    }
    if (mechanics_version != MECHANICS_VERSION) {
        error = "the replay was recorded under mechanics version " + std::to_string(mechanics_version) +
                ", and this engine is version " + std::to_string(MECHANICS_VERSION);
        return std::nullopt;
    }
    Replay replay;
    replay.tick_count = in.u32();
    const std::uint32_t outcome = in.u32();
    replay.digest_interval = in.u32();
    const std::uint64_t ruleset_length = in.u32();
    const std::uint64_t command_count = in.u32();
    const std::uint64_t digest_count = in.u32();

    const std::uint64_t expected_size =
        HEADER_SIZE + ruleset_length + COMMAND_SIZE * command_count + DIGEST_SIZE * (digest_count + 1);
    if (bytes.size() != expected_size) {
        error = "the replay is truncated or has trailing bytes";
        return std::nullopt;
    }
    if (replay.tick_count > MAX_TICK || outcome >= FAILURE_COUNT || replay.digest_interval == 0 ||
        digest_count != replay.tick_count / replay.digest_interval) {
        error = "the replay header is inconsistent";
        return std::nullopt;
    }
    replay.outcome = static_cast<Failure>(outcome);
    replay.ruleset_text = in.text(static_cast<std::size_t>(ruleset_length));

    // A failed game's last commands belong to the step that failed, the one after its last full tick.
    const std::uint32_t command_tick_end = replay.outcome == Failure::None ? replay.tick_count : replay.tick_count + 1;
    replay.commands.reserve(static_cast<std::size_t>(command_count));
    replay.command_ticks.reserve(static_cast<std::size_t>(command_count));
    std::uint32_t previous_tick = 0;
    for (std::uint64_t i = 0; i < command_count; ++i) {
        const std::uint32_t tick = in.u32();
        const auto tag = static_cast<CommandTag>(in.u8());
        const Team team = in.u8();
        const auto kind = static_cast<MinionKind>(in.u8());
        const auto target_kind = static_cast<RefKind>(in.u8());
        const float x = in.f32();
        const float y = in.f32();
        const std::uint32_t serial = in.u32();
        const auto amount = static_cast<std::int32_t>(in.u32());
        const Command command{.tag = tag, .team = team, .kind = kind, .target_kind = target_kind, .pos = {x, y}, .serial = serial, .amount = amount};
        if (tick < previous_tick || tick >= command_tick_end) {
            error = "the replay's commands are out of order or beyond its end";
            return std::nullopt;
        }
        previous_tick = tick;
        replay.commands.push_back(command);
        replay.command_ticks.push_back(tick);
    }
    replay.digests.reserve(static_cast<std::size_t>(digest_count));
    for (std::uint64_t i = 0; i < digest_count; ++i) {
        replay.digests.push_back(in.digest());
    }
    replay.final_digest = in.digest();
    return replay;
}

std::optional<Recorder> Recorder::start(std::string_view ruleset_text, std::uint32_t digest_interval, std::string& error) {
    if (digest_interval == 0) {
        error = "the digest interval must be at least one tick";
        return std::nullopt;
    }
    const std::optional<Ruleset> rules = parse_ruleset(ruleset_text, error);
    if (!rules) {
        return std::nullopt;
    }
    return Recorder(*rules, ruleset_text, digest_interval);
}

Recorder::Recorder(const Ruleset& rules, std::string_view ruleset_text, std::uint32_t digest_interval) : game_(rules) {
    replay_.ruleset_text = ruleset_text;
    replay_.digest_interval = digest_interval;
}

StepResult Recorder::step(std::span<const Command> commands) {
    if (game_.state().failure != Failure::None) {
        return StepResult::Failed;
    }
    const std::uint32_t tick = game_.state().tick;
    const StepResult result = game_.step(commands);
    if (result == StepResult::InvalidCommand) {
        return result;
    }
    // The commands of a step that failed are kept too: a playback needs them to fail the same way.
    for (const Command& command : commands) {
        replay_.commands.push_back(command);
        replay_.command_ticks.push_back(tick);
    }
    if (result == StepResult::Advanced && game_.state().tick % replay_.digest_interval == 0) {
        replay_.digests.push_back(game_.digest());
    }
    return result;
}

Replay Recorder::replay() const {
    Replay out = replay_;
    out.tick_count = game_.state().tick;
    out.outcome = game_.state().failure;
    out.final_digest = game_.digest();
    return out;
}

std::optional<Player> Player::open(Replay replay, std::string& error) {
    const std::optional<Ruleset> rules = parse_ruleset(replay.ruleset_text, error);
    if (!rules) {
        return std::nullopt;
    }
    Player player(*rules, std::move(replay));
    player.finish_if_at_end();
    return player;
}

Player::Player(const Ruleset& rules, Replay replay) : game_(rules), replay_(std::move(replay)) {}

PlaybackStatus Player::step() {
    if (status_ != PlaybackStatus::Playing) {
        return status_;
    }
    const std::uint32_t tick = game_.state().tick;
    const std::size_t first = next_command_;
    while (next_command_ < replay_.commands.size() && replay_.command_ticks[next_command_] == tick) {
        next_command_ += 1;
    }
    const StepResult result = game_.step(std::span(replay_.commands).subspan(first, next_command_ - first));

    if (tick == replay_.tick_count) {
        // Only a failed game has a step after its last full tick, and that step must fail again.
        const bool same_failure = result == StepResult::Failed && game_.state().failure == replay_.outcome;
        status_ = same_failure && game_.digest() == replay_.final_digest ? PlaybackStatus::Finished : PlaybackStatus::Diverged;
        return status_;
    }
    if (result != StepResult::Advanced) {
        status_ = PlaybackStatus::Diverged;
        return status_;
    }
    const std::uint32_t now = game_.state().tick;
    if (now % replay_.digest_interval == 0 && game_.digest() != replay_.digests[now / replay_.digest_interval - 1]) {
        status_ = PlaybackStatus::Diverged;
        return status_;
    }
    finish_if_at_end();
    return status_;
}

void Player::finish_if_at_end() {
    if (game_.state().tick == replay_.tick_count && replay_.outcome == Failure::None) {
        status_ = game_.digest() == replay_.final_digest ? PlaybackStatus::Finished : PlaybackStatus::Diverged;
    }
}

PlaybackStatus Player::run_to_end() {
    while (step() == PlaybackStatus::Playing) {
    }
    return status_;
}

}  // namespace lanesim
