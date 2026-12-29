// Helpers shared by the tests of the learning interface.
#pragma once

#include <array>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <stdexcept>
#include <vector>

#include "bots.hpp"
#include "lane_env.hpp"
#include "scene.hpp"

namespace env_support {

using namespace lanesim::env;

// The arrays one game writes into, owned by the test.
struct Output {
    std::array<float, SEATS * OBS_SIZE> obs{};
    std::array<std::uint8_t, SEATS * MASK_SIZE> mask{};
    std::array<float, SEATS> reward{};
    std::array<float, SEATS * INFO_SIZE> info{};
    std::array<float, SEATS * OBS_SIZE> final_obs{};
    std::array<float, SEATS * INFO_SIZE> final_info{};
    EpisodeEnd ended = EpisodeEnd::None;

    GameArrays arrays() {
        return {.obs = obs, .mask = mask, .reward = reward, .info = info, .final_obs = final_obs, .final_info = final_info, .ended = &ended};
    }
    float seat_obs(std::size_t seat, std::size_t index) const { return obs[seat * OBS_SIZE + index]; }
    float seat_info(std::size_t seat, std::size_t field) const { return info[seat * INFO_SIZE + field]; }
    float seat_final_info(std::size_t seat, std::size_t field) const { return final_info[seat * INFO_SIZE + field]; }
    std::uint8_t seat_mask(std::size_t seat, std::size_t choice) const { return mask[seat * MASK_SIZE + choice]; }
};

using Actions = std::array<std::int32_t, SEATS * ACTION_HEADS>;

inline constexpr std::array<std::int32_t, ACTION_HEADS> CONTINUE{0, 0, 0, 0};

inline Actions both(std::array<std::int32_t, ACTION_HEADS> seat0, std::array<std::int32_t, ACTION_HEADS> seat1) {
    return {seat0[0], seat0[1], seat0[2], seat0[3], seat1[0], seat1[1], seat1[2], seat1[3]};
}

// Any action a head allows, whether or not the mask does.
inline std::array<std::int32_t, ACTION_HEADS> random_action(support::Rng& rng) {
    std::array<std::int32_t, ACTION_HEADS> action{};
    for (std::size_t head = 0; head < ACTION_HEADS; ++head) {
        action[head] = rng.between(0, static_cast<std::int32_t>(HEAD_SIZES[head]) - 1);
    }
    return action;
}

// The states a game between two scripted controllers has reached at these ticks, in order.
inline std::vector<lanesim::State> states_of_a_bot_game(const lanesim::Ruleset& rules, std::initializer_list<std::uint32_t> ticks) {
    lanesim::Game game(rules);
    std::vector<lanesim::State> states;
    for (const std::uint32_t tick : ticks) {
        while (game.state().tick < tick) {
            std::vector<lanesim::Command> commands;
            const lanesim::bots::BotKind kinds[2] = {lanesim::bots::BotKind::LastHitter, lanesim::bots::BotKind::Pusher};
            for (lanesim::Team team = 0; team < lanesim::TEAMS; ++team) {
                if (const std::optional<lanesim::Command> c = lanesim::bots::decide(kinds[team], game.state(), game.rules().values(), team)) {
                    commands.push_back(*c);
                }
            }
            if (game.step(commands) != lanesim::StepResult::Advanced) {
                throw std::runtime_error("the game failed while a test was building a start book");
            }
        }
        states.push_back(game.state());
    }
    return states;
}

}  // namespace env_support
