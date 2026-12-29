#include "rift_replay.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <string_view>
#include <utility>

#include "bytes.hpp"

namespace lanesim {
namespace {

constexpr std::string_view MAGIC = "RFTR";
constexpr std::size_t HEADER_SIZE = 4 + 14 * 4;
constexpr std::size_t COMMAND_SIZE = 24;
constexpr std::size_t DIGEST_SIZE = 32;

}  // namespace

std::vector<std::byte> encode_rift_replay(const RiftReplay& replay) {
    const RiftSources& src = replay.sources;
    const std::array<std::string_view, 5> texts{src.ruleset, src.rules, src.map, src.terrain, src.overrides};
    std::size_t text_size = 0;
    for (const std::string_view text : texts) {
        text_size += text.size();
    }
    ByteWriter out(HEADER_SIZE + text_size + COMMAND_SIZE * replay.commands.size() + DIGEST_SIZE * (replay.digests.size() + 1));
    out.text(MAGIC);
    out.u32(RIFT_REPLAY_FORMAT_VERSION);
    out.u32(RIFT_MECHANICS_VERSION);
    out.u32(static_cast<std::uint32_t>(replay.seed));
    out.u32(static_cast<std::uint32_t>(replay.seed >> 32U));
    out.u32(replay.tick_count);
    out.u32(static_cast<std::uint32_t>(replay.outcome));
    out.u32(replay.digest_interval);
    for (const std::string_view text : texts) {
        out.u32(static_cast<std::uint32_t>(text.size()));
    }
    out.u32(static_cast<std::uint32_t>(replay.commands.size()));
    out.u32(static_cast<std::uint32_t>(replay.digests.size()));
    for (const std::string_view text : texts) {
        out.text(text);
    }
    for (std::size_t i = 0; i < replay.commands.size(); ++i) {
        const RiftCommand& c = replay.commands[i];
        out.u32(replay.command_ticks[i]);
        out.u8(static_cast<std::uint8_t>(c.tag));
        out.u8(c.team);
        out.u8(c.champion);
        out.u8(static_cast<std::uint8_t>(c.target_kind));
        out.f32(c.pos.x);
        out.f32(c.pos.y);
        out.u32(c.serial);
        out.u32(static_cast<std::uint32_t>(c.amount));
    }
    for (const Digest& digest : replay.digests) {
        out.digest(digest);
    }
    out.digest(replay.final_digest);
    return std::move(out).take();
}

std::optional<RiftReplay> decode_rift_replay(std::span<const std::byte> bytes, std::string& error) {
    if (bytes.size() < HEADER_SIZE || std::memcmp(bytes.data(), MAGIC.data(), MAGIC.size()) != 0) {
        error = "not a replay of the full map";
        return std::nullopt;
    }
    ByteReader in(bytes.subspan(MAGIC.size()));
    const std::uint32_t format_version = in.u32();
    const std::uint32_t mechanics_version = in.u32();
    if (format_version != RIFT_REPLAY_FORMAT_VERSION || mechanics_version != RIFT_MECHANICS_VERSION) {
        error = "the replay has format " + std::to_string(format_version) + " and mechanics version " + std::to_string(mechanics_version) + ", and this engine reads " +
                std::to_string(RIFT_REPLAY_FORMAT_VERSION) + " and " + std::to_string(RIFT_MECHANICS_VERSION);
        return std::nullopt;
    }
    RiftReplay replay;
    const std::uint64_t low = in.u32();
    replay.seed = low | (std::uint64_t{in.u32()} << 32U);
    replay.tick_count = in.u32();
    const std::uint32_t outcome = in.u32();
    replay.digest_interval = in.u32();
    std::array<std::uint64_t, 5> lengths{};
    std::uint64_t text_size = 0;
    for (std::uint64_t& length : lengths) {
        length = in.u32();
        text_size += length;
    }
    const std::uint64_t command_count = in.u32();
    const std::uint64_t digest_count = in.u32();
    if (bytes.size() != HEADER_SIZE + text_size + COMMAND_SIZE * command_count + DIGEST_SIZE * (digest_count + 1)) {
        error = "the replay is truncated or has trailing bytes";
        return std::nullopt;
    }
    if (replay.tick_count > MAX_TICK || outcome >= FAILURE_COUNT || replay.digest_interval == 0 || digest_count != replay.tick_count / replay.digest_interval) {
        error = "the replay header is inconsistent";
        return std::nullopt;
    }
    replay.outcome = static_cast<Failure>(outcome);
    replay.sources.ruleset = in.text(static_cast<std::size_t>(lengths[0]));
    replay.sources.rules = in.text(static_cast<std::size_t>(lengths[1]));
    replay.sources.map = in.text(static_cast<std::size_t>(lengths[2]));
    replay.sources.terrain = in.text(static_cast<std::size_t>(lengths[3]));
    replay.sources.overrides = in.text(static_cast<std::size_t>(lengths[4]));
    // A failed game's last commands belong to the step that failed, the one after its last full tick.
    const std::uint32_t tick_end = replay.outcome == Failure::None ? replay.tick_count : replay.tick_count + 1;
    std::uint32_t previous_tick = 0;
    for (std::uint64_t i = 0; i < command_count; ++i) {
        const std::uint32_t tick = in.u32();
        // A braced list reads its members in the order in which they are written.
        const RiftCommand c{.tag = static_cast<RiftTag>(in.u8()), .team = in.u8(), .champion = in.u8(), .target_kind = static_cast<RefKind>(in.u8()),
                            .pos = Vec2{in.f32(), in.f32()}, .serial = in.u32(), .amount = static_cast<std::int32_t>(in.u32())};
        if (tick < previous_tick || tick >= tick_end) {
            error = "the replay's commands are out of order or beyond its end";
            return std::nullopt;
        }
        previous_tick = tick;
        replay.commands.push_back(c);
        replay.command_ticks.push_back(tick);
    }
    for (std::uint64_t i = 0; i < digest_count; ++i) {
        replay.digests.push_back(in.digest());
    }
    replay.final_digest = in.digest();
    return replay;
}

RiftRecorder::RiftRecorder(std::shared_ptr<const RiftSetup> setup, std::uint64_t seed, std::uint32_t digest_interval) : game_(std::move(setup), seed) {
    replay_.sources = game_.setup()->rules().sources();
    replay_.seed = seed;
    replay_.digest_interval = digest_interval;
}

RiftStep RiftRecorder::step(std::span<const RiftCommand> commands) {
    if (game_.state().failure != Failure::None) {
        return RiftStep::Failed;
    }
    const std::uint32_t tick = game_.state().tick;
    const RiftStep result = game_.step(commands);
    if (result == RiftStep::InvalidCommand || result == RiftStep::Over) {
        return result;
    }
    for (const RiftCommand& command : commands) {
        replay_.commands.push_back(command);
        replay_.command_ticks.push_back(tick);
    }
    if (result == RiftStep::Advanced && game_.state().tick % replay_.digest_interval == 0) {
        replay_.digests.push_back(game_.digest());
    }
    return result;
}

RiftReplay RiftRecorder::replay() const {
    RiftReplay out = replay_;
    out.tick_count = game_.state().tick;
    out.outcome = game_.state().failure;
    out.final_digest = game_.digest();
    return out;
}

std::optional<RiftPlayer> RiftPlayer::open(RiftReplay replay, std::string& error) {
    std::shared_ptr<const RiftSetup> setup = RiftSetup::make(replay.sources, error);
    if (setup == nullptr) {
        return std::nullopt;
    }
    return RiftPlayer(std::move(setup), std::move(replay));
}

RiftPlayer::RiftPlayer(std::shared_ptr<const RiftSetup> setup, RiftReplay replay) : game_(std::move(setup), replay.seed), replay_(std::move(replay)) {
    check_digest();
}

std::span<const RiftCommand> RiftPlayer::next_commands() const {
    std::size_t end = next_command_;
    while (end < replay_.commands.size() && replay_.command_ticks[end] == game_.state().tick) {
        end += 1;
    }
    return std::span(replay_.commands).subspan(next_command_, end - next_command_);
}

RiftPlayback RiftPlayer::step() {
    if (status_ != RiftPlayback::Playing) {
        return status_;
    }
    const std::span<const RiftCommand> commands = next_commands();
    const std::uint32_t tick = game_.state().tick;
    const RiftStep result = game_.step(commands);
    next_command_ += commands.size();
    if (tick == replay_.tick_count) {
        // Only a failed game has a step after its last full tick, and that step must fail again.
        const bool same = result == RiftStep::Failed && game_.state().failure == replay_.outcome && game_.digest() == replay_.final_digest;
        status_ = same ? RiftPlayback::Finished : RiftPlayback::Diverged;
    } else if (result != RiftStep::Advanced) {
        status_ = RiftPlayback::Diverged;
    } else {
        check_digest();
    }
    return status_;
}

void RiftPlayer::check_digest() {
    const std::uint32_t now = game_.state().tick;
    if (now != 0 && now % replay_.digest_interval == 0 && game_.digest() != replay_.digests[now / replay_.digest_interval - 1]) {
        status_ = RiftPlayback::Diverged;
    } else if (now == replay_.tick_count && replay_.outcome == Failure::None) {
        status_ = game_.digest() == replay_.final_digest ? RiftPlayback::Finished : RiftPlayback::Diverged;
    }
}

RiftPlayback RiftPlayer::run_to_end() {
    while (step() == RiftPlayback::Playing) {
    }
    return status_;
}

std::string_view RiftPlayer::jump(std::span<const std::byte> snapshot) {
    const std::string_view error = game_.restore(snapshot);
    if (error.empty()) {
        const auto first = std::lower_bound(replay_.command_ticks.begin(), replay_.command_ticks.end(), game_.state().tick);
        next_command_ = static_cast<std::size_t>(first - replay_.command_ticks.begin());
        status_ = RiftPlayback::Playing;
        check_digest();
    }
    return error;
}

}  // namespace lanesim
