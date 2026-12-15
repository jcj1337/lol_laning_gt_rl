#include <array>
#include <bit>
#include <stdexcept>

#include <doctest/doctest.h>

#include "replay.hpp"
#include "support.hpp"

using namespace lanesim;

namespace {

Recorder recorded_scene(int ticks, std::uint64_t seed) {
    std::string error;
    std::optional<Recorder> recorder = Recorder::start(support::standard_ruleset_text(), 30, error);
    REQUIRE_MESSAGE(recorder.has_value(), error);
    support::Rng rng(seed);
    for (int t = 0; t < ticks; ++t) {
        REQUIRE(recorder->step(support::scene_commands(rng, recorder->game().state())) == StepResult::Advanced);
    }
    return *recorder;
}

PlaybackStatus play(const std::vector<std::byte>& bytes) {
    std::string error;
    std::optional<Replay> replay = decode_replay(bytes, error);
    REQUIRE_MESSAGE(replay.has_value(), error);
    std::optional<Player> player = Player::open(*replay, error);
    REQUIRE_MESSAGE(player.has_value(), error);
    return player->run_to_end();
}

void set_u32(std::vector<std::byte>& bytes, std::size_t offset, std::uint32_t value) {
    for (std::size_t i = 0; i < 4; ++i) {
        bytes[offset + i] = static_cast<std::byte>(value >> (8 * i));
    }
}

Command& first_command(Replay& replay, CommandTag tag) {
    for (Command& c : replay.commands) {
        if (c.tag == tag) {
            return c;
        }
    }
    throw std::runtime_error("the replay has no such command");
}

std::size_t count_commands(const Replay& replay, CommandTag tag) {
    std::size_t count = 0;
    for (const Command& c : replay.commands) {
        count += c.tag == tag ? 1 : 0;
    }
    return count;
}

}  // namespace

TEST_CASE("a recorded game plays back to the same digests") {
    const Recorder recorder = recorded_scene(4000, 31);
    const Replay replay = recorder.replay();
    CHECK(replay.tick_count == 4000);
    CHECK(replay.digests.size() == 4000 / 30);
    CHECK(count_commands(replay, CommandTag::PlaceMinion) > 20);
    CHECK(count_commands(replay, CommandTag::RemoveMinion) > 3);
    CHECK(count_commands(replay, CommandTag::DamageMinion) > 3);

    const std::vector<std::byte> bytes = encode_replay(replay);
    std::string error;
    std::optional<Player> player = Player::open(*decode_replay(bytes, error), error);
    REQUIRE(player.has_value());
    CHECK(player->run_to_end() == PlaybackStatus::Finished);
    CHECK(player->game().digest() == recorder.game().digest());
    CHECK(player->game().state().tick == 4000);
}

TEST_CASE("encoding a decoded replay gives the same bytes") {
    const std::vector<std::byte> bytes = encode_replay(recorded_scene(1000, 32).replay());
    std::string error;
    const std::optional<Replay> decoded = decode_replay(bytes, error);
    REQUIRE(decoded.has_value());
    CHECK(encode_replay(*decoded) == bytes);
}

TEST_CASE("an empty replay and a replay that ends between checkpoints both verify") {
    CHECK(play(encode_replay(recorded_scene(0, 33).replay())) == PlaybackStatus::Finished);
    CHECK(play(encode_replay(recorded_scene(1234, 33).replay())) == PlaybackStatus::Finished);
}

TEST_CASE("a playback that does not reproduce the recording is reported as diverged") {
    const Replay replay = recorded_scene(3000, 34).replay();

    Replay moved_command = replay;
    first_command(moved_command, CommandTag::PlaceMinion).pos.y += 1.0f;
    std::string error;
    CHECK(Player::open(moved_command, error)->run_to_end() == PlaybackStatus::Diverged);

    Replay other_amount = replay;
    first_command(other_amount, CommandTag::DamageMinion).amount += 1;
    CHECK(Player::open(other_amount, error)->run_to_end() == PlaybackStatus::Diverged);

    Replay wrong_final = replay;
    wrong_final.final_digest[5] ^= 0x10;
    CHECK(Player::open(wrong_final, error)->run_to_end() == PlaybackStatus::Diverged);

    Replay wrong_checkpoint = replay;
    wrong_checkpoint.digests[40][0] ^= 1;
    std::optional<Player> player = Player::open(wrong_checkpoint, error);
    CHECK(player->run_to_end() == PlaybackStatus::Diverged);
    CHECK(player->game().state().tick == 41 * 30);
}

TEST_CASE("a replay embeds its ruleset, so it plays under the rules it was recorded with") {
    std::string text = support::standard_ruleset_text();
    const std::string original = "value = 350";
    const std::size_t at = text.find(original);
    REQUIRE(at != std::string::npos);
    text.replace(at, original.size(), "value = 500");

    std::string error;
    std::optional<Recorder> recorder = Recorder::start(text, 30, error);
    REQUIRE_MESSAGE(recorder.has_value(), error);
    for (int t = 0; t < 2000; ++t) {
        recorder->step();
    }
    CHECK(recorder->game().rules().values().minion_move_speed == 500);
    CHECK(recorder->game().rules().hash() != support::standard_rules().hash());
    CHECK(play(encode_replay(recorder->replay())) == PlaybackStatus::Finished);
}

TEST_CASE("a game that failed is recorded with its failing step and plays back to the same failure") {
    std::string error;
    std::optional<Recorder> recorder = Recorder::start(support::standard_ruleset_text(), 30, error);
    REQUIRE(recorder.has_value());
    const Command c = support::place(0, MinionKind::Siege, -50.0f, 5.0f);
    StepResult result = StepResult::Advanced;
    int steps = 0;
    while (result == StepResult::Advanced) {
        result = recorder->step(std::span(&c, 1));
        steps += 1;
    }
    CHECK(result == StepResult::Failed);
    CHECK(steps == 49);
    const Replay replay = recorder->replay();
    CHECK(replay.outcome == Failure::MinionCapacity);
    CHECK(replay.tick_count == 48);
    CHECK(replay.commands.size() == 49);
    CHECK(play(encode_replay(replay)) == PlaybackStatus::Finished);
}

TEST_CASE("a game that ran out of missile slots is recorded and plays back to the same failure") {
    std::string text = support::standard_ruleset_text();
    const std::string original = "[caster.missile_speed]\nvalue = 650";
    const std::size_t at = text.find(original);
    REQUIRE(at != std::string::npos);
    text.replace(at, original.size(), "[caster.missile_speed]\nvalue = 1");

    std::string error;
    std::optional<Recorder> recorder = Recorder::start(text, 30, error);
    REQUIRE_MESSAGE(recorder.has_value(), error);
    std::vector<Command> commands{support::place(1, MinionKind::Siege, 300.0f, 0.0f)};
    for (int i = 0; i < 40; ++i) {
        commands.push_back(support::place(0, MinionKind::Caster, -300.0f, 20.0f * static_cast<float>(i) - 400.0f));
    }
    StepResult result = recorder->step(commands);
    while (result == StepResult::Advanced && recorder->game().state().tick < 600) {
        result = recorder->step();
    }
    REQUIRE(result == StepResult::Failed);
    const Replay replay = recorder->replay();
    CHECK(replay.outcome == Failure::ProjectileCapacity);
    const std::vector<std::byte> bytes = encode_replay(replay);
    std::optional<Replay> decoded = decode_replay(bytes, error);
    REQUIRE_MESSAGE(decoded.has_value(), error);
    CHECK(decoded->outcome == Failure::ProjectileCapacity);
    CHECK(play(bytes) == PlaybackStatus::Finished);
}

TEST_CASE("a replay keeps every field of every kind of command") {
    std::string error;
    std::optional<Recorder> recorder = Recorder::start(support::standard_ruleset_text(), 30, error);
    REQUIRE(recorder.has_value());
    const std::vector<Command> first{support::place(0, MinionKind::Siege, -50.25f, 5.5f), support::place(1, MinionKind::Caster, 900.0f, -0.0f)};
    const std::vector<Command> second{support::damage(0, 1, 123'456), support::remove(1, 1)};
    REQUIRE(recorder->step(first) == StepResult::Advanced);
    REQUIRE(recorder->step(second) == StepResult::Advanced);
    const std::vector<std::byte> bytes = encode_replay(recorder->replay());
    const std::optional<Replay> decoded = decode_replay(bytes, error);
    REQUIRE(decoded.has_value());
    REQUIRE(decoded->commands.size() == 4);
    CHECK(decoded->command_ticks == std::vector<std::uint32_t>{0, 0, 1, 1});
    for (std::size_t i = 0; i < 4; ++i) {
        const Command& expected = i < 2 ? first[i] : second[i - 2];
        using Bytes = std::array<std::uint8_t, sizeof(Command)>;
        CHECK(std::bit_cast<Bytes>(decoded->commands[i]) == std::bit_cast<Bytes>(expected));
    }
    // 36 bytes of header, the ruleset, four commands of 24 bytes, and the final digest.
    CHECK(bytes.size() == 36 + support::standard_ruleset_text().size() + std::size_t{4} * 24 + 32);
    CHECK(play(bytes) == PlaybackStatus::Finished);
}

TEST_CASE("decode refuses bytes that are not a replay this engine can play") {
    const std::vector<std::byte> good = encode_replay(recorded_scene(600, 35).replay());
    std::string error;

    CHECK_FALSE(decode_replay(std::span(good).first(20), error).has_value());
    CHECK_FALSE(decode_replay(std::span(good).first(good.size() - 1), error).has_value());

    std::vector<std::byte> extra = good;
    extra.push_back(std::byte{0});
    CHECK_FALSE(decode_replay(extra, error).has_value());

    std::vector<std::byte> wrong_name = good;
    wrong_name[0] = std::byte{'X'};
    CHECK_FALSE(decode_replay(wrong_name, error).has_value());

    std::vector<std::byte> future_format = good;
    set_u32(future_format, 4, REPLAY_FORMAT_VERSION + 1);
    CHECK_FALSE(decode_replay(future_format, error).has_value());

    std::vector<std::byte> other_mechanics = good;
    set_u32(other_mechanics, 8, MECHANICS_VERSION + 1);
    CHECK_FALSE(decode_replay(other_mechanics, error).has_value());
    CHECK(error.find("mechanics version") != std::string::npos);

    std::vector<std::byte> huge_counts = good;
    set_u32(huge_counts, 28, 0xFFFFFFFFu);
    CHECK_FALSE(decode_replay(huge_counts, error).has_value());

    std::vector<std::byte> zero_interval = good;
    set_u32(zero_interval, 20, 0);
    CHECK_FALSE(decode_replay(zero_interval, error).has_value());

    std::vector<std::byte> unknown_outcome = good;
    set_u32(unknown_outcome, 16, FAILURE_COUNT);
    CHECK_FALSE(decode_replay(unknown_outcome, error).has_value());

    std::vector<std::byte> older_format = good;
    set_u32(older_format, 4, 1);
    CHECK_FALSE(decode_replay(older_format, error).has_value());

    CHECK(decode_replay(good, error).has_value());
}

TEST_CASE("a replay whose commands the engine refuses is reported as diverged") {
    Replay replay = recorded_scene(3000, 36).replay();
    std::string error;
    Replay outside_the_lane = replay;
    first_command(outside_the_lane, CommandTag::PlaceMinion).pos.y = 9999.0f;
    CHECK(Player::open(outside_the_lane, error)->run_to_end() == PlaybackStatus::Diverged);

    Replay nobody_there = replay;
    first_command(nobody_there, CommandTag::RemoveMinion).serial = 4'000'000;
    CHECK(Player::open(nobody_there, error)->run_to_end() == PlaybackStatus::Diverged);
}

TEST_CASE("a recorder refuses an invalid ruleset and an invalid command") {
    std::string error;
    CHECK_FALSE(Recorder::start("this is not toml = = =", 30, error).has_value());
    CHECK_FALSE(error.empty());
    CHECK_FALSE(Recorder::start(support::standard_ruleset_text(), 0, error).has_value());

    std::optional<Recorder> recorder = Recorder::start(support::standard_ruleset_text(), 30, error);
    const Command bad = support::place(5, MinionKind::Melee, 0.0f, 0.0f);
    CHECK(recorder->step(std::span(&bad, 1)) == StepResult::InvalidCommand);
    CHECK(recorder->replay().commands.empty());
    CHECK(recorder->replay().tick_count == 0);
}
