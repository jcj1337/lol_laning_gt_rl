// Helpers shared by the tests of the learning interface.
#pragma once

#include <array>
#include <cstdint>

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

}  // namespace env_support
