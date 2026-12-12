// S0 batching spike: many toy games stepped from Python on C++-owned threads.
//
// Python allocates NumPy arrays and passes them in. C++ checks their type and shape once,
// then writes observations, rewards and flags straight into their memory with the
// interpreter lock released.
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "toy.hpp"
#include "worker_pool.hpp"

namespace py = pybind11;

namespace {

template <typename T>
using Array = py::array_t<T, py::array::c_style>;

template <typename T>
T* checked_data(Array<T>& array, std::initializer_list<std::size_t> shape, const char* name) {
    bool ok = array.writeable() && static_cast<std::size_t>(array.ndim()) == shape.size();
    std::size_t axis = 0;
    for (const std::size_t extent : shape) {
        ok = ok && static_cast<std::size_t>(array.shape(static_cast<py::ssize_t>(axis++))) == extent;
    }
    if (!ok) {
        throw std::invalid_argument(std::string(name) + " has the wrong shape or is read-only");
    }
    return array.mutable_data();
}

class Batch {
public:
    Batch(std::size_t n_games, std::size_t threads, std::uint32_t game_length)
        : games_(n_games, toy::State::initial()), limits_(n_games), pool_(threads), game_length_(game_length) {
        if (game_length == 0 || threads == 0) {
            throw std::invalid_argument("game_length and threads must be positive");
        }
        // Stagger the first cut so that games do not all end on the same step.
        for (std::size_t g = 0; g < n_games; ++g) {
            limits_[g] = 1 + (static_cast<std::uint32_t>(g) * 7919u) % game_length;
        }
    }

    // Advance every game by `k` ticks.
    //
    // `actions`: int8, shape (n_games, 2). `obs` and `final_obs`: float32, shape
    // (n_games, 2, OBS_LEN). `reward`: float32, shape (n_games,). `done`: uint8, shape
    // (n_games,). When a game is cut, `final_obs` holds its last observation and `obs`
    // holds the first observation of the new game.
    std::uint64_t step(Array<std::int8_t> actions, Array<float> obs, Array<float> final_obs, Array<float> reward,
                       Array<std::uint8_t> done, std::uint32_t k) {
        const std::size_t n = games_.size();
        const std::int8_t* const actions_p = checked_data(actions, {n, 2}, "actions");
        float* const obs_p = checked_data(obs, {n, 2, toy::OBS_LEN}, "obs");
        float* const final_p = checked_data(final_obs, {n, 2, toy::OBS_LEN}, "final_obs");
        float* const reward_p = checked_data(reward, {n}, "reward");
        std::uint8_t* const done_p = checked_data(done, {n}, "done");

        const py::gil_scoped_release release;
        // Each game writes only its own rows, so the threads share no written memory.
        pool_.parallel_for(n, [&](std::size_t g) {
            toy::State& s = games_[g];
            const toy::Drift drift{actions_p[2 * g], actions_p[2 * g + 1]};
            const std::uint32_t before = s.deaths;
            for (std::uint32_t i = 0; i < k; ++i) {
                s.step(drift);
            }
            reward_p[g] = static_cast<float>(s.deaths - before);
            const auto row = [g](float* p, std::size_t team) {
                return std::span<float, toy::OBS_LEN>(p + (2 * g + team) * toy::OBS_LEN, toy::OBS_LEN);
            };
            const bool cut = s.tick >= limits_[g];
            done_p[g] = cut ? 1 : 0;
            if (cut) {
                s.observe(0, row(final_p, 0));
                s.observe(1, row(final_p, 1));
                s = toy::State::initial();
                limits_[g] = game_length_;
            }
            s.observe(0, row(obs_p, 0));
            s.observe(1, row(obs_p, 1));
        });
        return static_cast<std::uint64_t>(n) * k;
    }

    std::uint64_t total_deaths() const {
        std::uint64_t total = 0;
        for (const toy::State& s : games_) {
            total += s.deaths;
        }
        return total;
    }

private:
    std::vector<toy::State> games_;
    std::vector<std::uint32_t> limits_;
    toy::WorkerPool pool_;
    std::uint32_t game_length_;
};

}  // namespace

PYBIND11_MODULE(lanesim_spike_cpp, m) {
    using namespace py::literals;
    py::class_<Batch>(m, "Batch")
        .def(py::init<std::size_t, std::size_t, std::uint32_t>(), "n_games"_a, "threads"_a, "game_length"_a)
        .def_property_readonly("obs_len", [](const Batch&) { return toy::OBS_LEN; })
        .def("step", &Batch::step, "actions"_a.noconvert(), "obs"_a.noconvert(), "final_obs"_a.noconvert(),
             "reward"_a.noconvert(), "done"_a.noconvert(), "k"_a)
        .def("total_deaths", &Batch::total_deaths);
}
