// The full map in Python: its rules, one game, a recorded game and many games stepped together.
// The two rules at the top of module.cpp hold here too.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <pybind11/native_enum.h>

#include "rift_bots.hpp"
#include "rift_env.hpp"
#include "rift_replay.hpp"
#include "shared.hpp"

namespace lanesim::python {
namespace {

using namespace py::literals;
// Python holds a setup by this pointer. Nothing here changes a setup after it was made.
using Setup = std::shared_ptr<RiftSetup>;
using Rows = py::array_t<double>;

Setup setup_from(const std::string& ruleset, const std::string& rules, const std::string& map, const std::string& terrain, const std::string& overrides) {
    std::string error;
    const std::shared_ptr<const RiftSetup> setup = RiftSetup::make({.ruleset = ruleset, .rules = rules, .map = map, .terrain = terrain, .overrides = overrides}, error);
    if (setup == nullptr) {
        throw py::value_error(error);
    }
    return std::const_pointer_cast<RiftSetup>(setup);
}

py::tuple place_of(Vec2 p) { return py::make_tuple(p.x, p.y); }

template <std::size_t N>
py::list places_of(const std::array<Vec2, N>& places) {
    py::list out;
    for (const Vec2 p : places) {
        out.append(place_of(p));
    }
    return out;
}

template <std::size_t N>
py::tuple names_of(const std::array<std::string_view, N>& names) {
    py::list out;
    for (const std::string_view name : names) {
        out.append(std::string(name));
    }
    return out;
}

// What each champion is told to do, by seat, in the engine's own numbering of lanes and camps. None
// leaves the champion to the plan of its team's script.
using JobList = std::vector<std::optional<std::tuple<bots::Task, std::uint8_t, float, float>>>;

const RiftGame& game_of(const RiftGame& game) { return game; }
const RiftGame& game_of(RiftGame&&) = delete;  // the reference would outlive the game
const RiftGame& game_of(const RiftRecorder& recorder) { return recorder.game(); }

void throw_refusal(const RiftGame& game, const std::vector<RiftCommand>& commands) {
    throw py::value_error("the engine refused a command, and the game did not advance: " + std::string(game.commands_error(commands)));
}

// Steps up to `ticks` times, with `commands` in the first one, and returns how many were done. It
// stops when a Nexus falls or the game fails.
template <typename Stepper>
std::uint32_t step_rift(Guarded<Stepper>& self, const std::vector<RiftCommand>& commands, std::uint32_t ticks) {
    const InUse in_use(self.in_use);
    if (ticks == 0 && !commands.empty()) {
        throw py::value_error("commands need at least one tick to be applied in");
    }
    std::uint32_t done = 0;
    RiftStep result = RiftStep::Advanced;
    {
        const py::gil_scoped_release release;
        while (done < ticks) {
            result = done == 0 ? self.value.step(commands) : self.value.step();
            if (result != RiftStep::Advanced) {
                break;
            }
            done += 1;
        }
    }
    if (result == RiftStep::InvalidCommand) {
        throw_refusal(game_of(self.value), commands);
    }
    return done;
}

// The same with the scripted players at work. The scripts look at the game every DECIDE_EVERY ticks.
template <typename Stepper>
std::uint32_t play_rift(Guarded<Stepper>& self, std::uint32_t ticks, const JobList& jobs, const std::array<bool, TEAMS>& teams, const std::array<bots::Style, TEAMS>& styles, bool gather) {
    const InUse in_use(self.in_use);
    if (!jobs.empty() && jobs.size() != env::RIFT_SEATS) {
        throw py::value_error("jobs are a list of ten, one for each seat, or an empty list");
    }
    std::array<std::optional<bots::Job>, env::RIFT_SEATS> given{};
    for (std::size_t seat = 0; seat < jobs.size(); ++seat) {
        if (const auto& job = jobs[seat]; job.has_value()) {
            const auto& [task, which, x, y] = *job;
            const std::size_t choices = task == bots::Task::Farm || task == bots::Task::Push ? LANE_COUNT : task == bots::Task::Clear ? CAMPS : task == bots::Task::Hunt ? TEAM_SIZE : 1;
            if (which >= choices) {
                throw py::value_error("a job names a lane, a camp or an enemy that does not exist");
            }
            given[seat] = {.task = task, .which = which, .place = {x, y}, .party = gather ? bots::WHOLE_TEAM : std::uint8_t{0}};
        }
    }
    std::uint32_t done = 0;
    RiftStep result = RiftStep::Advanced;
    std::vector<RiftCommand> orders;
    {
        const py::gil_scoped_release release;
        while (done < ticks) {
            const RiftGame& game = game_of(self.value);
            const RiftState& s = game.state();
            orders.clear();
            if (s.tick % bots::DECIDE_EVERY == 0) {
                for (std::size_t team = 0; team < TEAMS; ++team) {
                    if (!teams[team]) {
                        continue;
                    }
                    const bots::Jobs plan = bots::plan(s, game.tuning(), static_cast<Team>(team), styles[team]);
                    for (std::size_t i = 0; i < TEAM_SIZE; ++i) {
                        bots::act(s, game.tuning(), static_cast<Team>(team), i, given[team * TEAM_SIZE + i].value_or(plan[i]), orders);
                    }
                }
            }
            result = self.value.step(orders);
            if (result != RiftStep::Advanced) {
                break;
            }
            done += 1;
        }
    }
    if (result == RiftStep::InvalidCommand) {
        throw_refusal(game_of(self.value), orders);
    }
    return done;
}

Rows champion_rows(const RiftGame& game) {
    Rows out({static_cast<py::ssize_t>(env::RIFT_SEATS), static_cast<py::ssize_t>(env::CHAMPION_FIELD_COUNT)});
    const std::span<double> all(out.mutable_data(), static_cast<std::size_t>(out.size()));
    for (std::size_t seat = 0; seat < env::RIFT_SEATS; ++seat) {
        env::write_champion_row(game.state(), game.tuning(), static_cast<Team>(seat / TEAM_SIZE), seat % TEAM_SIZE,
                                all.subspan(seat * env::CHAMPION_FIELD_COUNT).first<env::CHAMPION_FIELD_COUNT>());
    }
    return out;
}

Rows team_rows(const RiftGame& game) {
    Rows out({static_cast<py::ssize_t>(TEAMS), static_cast<py::ssize_t>(env::TEAM_FIELD_COUNT)});
    const std::span<double> all(out.mutable_data(), static_cast<std::size_t>(out.size()));
    for (std::size_t team = 0; team < TEAMS; ++team) {
        env::write_team_row(game.state(), game.tuning(), static_cast<Team>(team), all.subspan(team * env::TEAM_FIELD_COUNT).first<env::TEAM_FIELD_COUNT>());
    }
    return out;
}

double seconds_until(std::uint32_t at, std::uint32_t now) {
    return at > now ? static_cast<double>(at - now) / static_cast<double>(SUBTICKS_PER_TICK * TICKS_PER_SECOND) : 0.0;
}

// Camps as (monsters alive, their HP, seconds until the camp appears), without fog.
Rows camp_rows(const RiftGame& game) {
    Rows out({static_cast<py::ssize_t>(CAMPS), py::ssize_t{3}});
    double* at = out.mutable_data();
    const RiftState& s = game.state();
    for (std::size_t camp = 0; camp < CAMPS; ++camp) {
        int alive = 0;
        double hp = 0.0;
        for (std::size_t slot = CAMP_SLOTS[camp]; slot < CAMP_SLOTS[camp + 1]; ++slot) {
            alive += s.monsters[slot].alive;
            hp += static_cast<double>(s.monsters[slot].hp) / HP_SCALE;
        }
        *at++ = alive;
        *at++ = hp;
        *at++ = seconds_until(s.camps[camp].spawns_at, now_subticks(s));
    }
    return out;
}

// Living minions as (team, lane, kind, x, y, hp), without fog.
Rows minion_rows(const RiftGame& game) {
    std::vector<double> values;
    for (std::size_t team = 0; team < TEAMS; ++team) {
        for (const Minion& m : game.state().minions[team]) {
            if (m.alive == 1) {
                values.insert(values.end(), {static_cast<double>(team), static_cast<double>(m.lane), static_cast<double>(m.kind), static_cast<double>(m.pos.x), static_cast<double>(m.pos.y),
                                             static_cast<double>(m.hp) / HP_SCALE});
            }
        }
    }
    return Rows({static_cast<py::ssize_t>(values.size() / 6), py::ssize_t{6}}, values.data());
}

// Living monsters as (serial, camp, x, y, hp), without fog. An Attack or Smite command names a monster by its serial.
Rows monster_rows(const RiftGame& game) {
    std::vector<double> values;
    for (std::size_t slot = 0; slot < MONSTER_SLOTS; ++slot) {
        const Monster& m = game.state().monsters[slot];
        if (m.alive == 1) {
            values.insert(values.end(), {static_cast<double>(m.serial), static_cast<double>(camp_of_slot(slot)), static_cast<double>(m.pos.x), static_cast<double>(m.pos.y),
                                         static_cast<double>(m.hp) / HP_SCALE});
        }
    }
    return Rows({static_cast<py::ssize_t>(values.size() / 5), py::ssize_t{5}}, values.data());
}

// What a game and a recorded game have in common.
template <typename T>
void add_game(py::class_<Guarded<T>>& cls) {
    const auto read = [](auto&& get) {
        return [get](Guarded<T>& self) {
            const InUse in_use(self.in_use);
            return get(game_of(self.value));
        };
    };
    cls.def("step", &step_rift<T>, "commands"_a = std::vector<RiftCommand>{}, "ticks"_a = 1,
            "Steps the game, with `commands` in the first tick. Returns the number of ticks done, fewer when a Nexus fell.")
        .def("play", &play_rift<T>, "ticks"_a, "jobs"_a = JobList{}, "teams"_a = std::array<bool, TEAMS>{true, true}, "styles"_a = std::array<bots::Style, TEAMS>{}, "gather"_a = true,
             "Steps the game with scripted players. `jobs` is a list of ten with (Task, which, x, y) or None for each seat, and "
             "`styles` says how each team is led where no job is given. With `gather`, a champion sent to the dragon or the pit "
             "by `jobs` waits in front of it for teammates near by, as the script does. Control.JOB of a batch never waits.")
        .def("digest", read([](const RiftGame& g) { return to_bytes(g.digest()); }))
        .def("snapshot", read([](const RiftGame& g) {
                 const RiftSnapshot bytes = g.snapshot();
                 return to_bytes(std::span<const std::byte>(bytes));
             }))
        .def("champions", read(&champion_rows), "An array (10, fields of CHAMPION_FIELDS). Everything is shown, without fog.")
        .def("teams", read(&team_rows), "An array (2, fields of TEAM_FIELDS).")
        .def("camps", read(&camp_rows), "An array (16, 3): monsters alive, their HP, seconds until the camp appears.")
        .def("minions", read(&minion_rows), "An array (living minions, 6): team, lane, kind, x, y, HP.")
        .def("monsters", read(&monster_rows), "An array (living monsters, 5): serial, camp, x, y, HP.")
        .def("plan", [](Guarded<T>& self, std::uint8_t team, bots::Style style) {
                 const InUse in_use(self.in_use);
                 if (team >= TEAMS) {
                     throw py::index_error("a team is 0 or 1");
                 }
                 const RiftGame& game = game_of(self.value);
                 JobList out;
                 for (const bots::Job& job : bots::plan(game.state(), game.tuning(), team, style)) {
                     out.emplace_back(std::tuple(job.task, job.which, job.place.x, job.place.y));
                 }
                 return out;
             }, "team"_a, "style"_a = bots::Style::First, "The jobs that the script gives to the five champions of a team now.")
        .def_property_readonly("tick", read([](const RiftGame& g) { return g.state().tick; }))
        .def_property_readonly("winner", read([](const RiftGame& g) -> std::optional<int> {
                 return g.state().winner == 0 ? std::nullopt : std::optional<int>(g.state().winner - 1);
             }), "None while the game runs, then the team that won, or 2 when both Nexus fell in one tick.")
        .def_property_readonly("failure", read([](const RiftGame& g) { return g.state().failure; }))
        .def_property_readonly("setup", read([](const RiftGame& g) { return std::const_pointer_cast<RiftSetup>(g.setup()); }));
}

// Built in place, because a batch owns threads and cannot be moved into a Guarded.
struct Batch {
    Batch(const Setup& setup, std::size_t games, const env::RiftEnvConfig& config, std::size_t threads, std::vector<RiftState> starts, std::vector<std::uint32_t> lengths)
        : value(setup, games, config, threads, std::move(starts), std::move(lengths)) {}
    env::RiftVecEnv value;
    std::atomic_flag in_use;
};

std::vector<RiftState> rift_starts(const std::vector<std::string>& snapshots, const Setup& setup) {
    std::vector<RiftState> starts(snapshots.size());
    RiftGame game(setup, 0);
    for (std::size_t i = 0; i < snapshots.size(); ++i) {
        if (const std::string_view error = game.restore(as_span(snapshots[i])); !error.empty()) {
            throw py::value_error("start " + std::to_string(i) + ": " + std::string(error));
        }
        if (game.state().winner != 0) {
            throw py::value_error("start " + std::to_string(i) + ": the game is over");
        }
        starts[i] = game.state();
    }
    return starts;
}

void add_batch(py::module_& m) {
    const auto view = [](auto get, const std::vector<py::ssize_t>& shape) {
        return [get, shape](const py::object& self) {
            const env::RiftVecEnv& b = self.cast<Batch&>().value;
            std::vector<py::ssize_t> whole{static_cast<py::ssize_t>(b.games())};
            whole.insert(whole.end(), shape.begin(), shape.end());
            return view_of((b.*get)(), whole, self);
        };
    };
    using Env = env::RiftVecEnv;
    const auto size = [](std::size_t n) { return static_cast<py::ssize_t>(n); };
    const std::vector<py::ssize_t> obs{size(env::RIFT_SEATS), size(env::RIFT_OBS_SIZE)};
    const std::vector<py::ssize_t> champions{size(env::RIFT_SEATS), size(env::CHAMPION_FIELD_COUNT)};
    const std::vector<py::ssize_t> teams{size(TEAMS), size(env::TEAM_FIELD_COUNT)};
    py::class_<Batch>(m, "RiftVecEnv",
                      "Many games on the full map stepped together. The arrays are read-only views that change at every step. "
                      "There is no reward: compute one from `champions` and `teams` with lanesim.rift.rewards.")
        .def(py::init([](const Setup& setup, std::size_t games, std::uint32_t decision_interval, std::uint32_t episode_ticks, std::uint64_t seed, std::size_t threads,
                         const std::vector<std::string>& starts, const std::vector<std::uint32_t>& lengths) {
                 const env::RiftEnvConfig config{.decision_interval = decision_interval, .episode_ticks = episode_ticks, .seed = seed};
                 if (const std::string_view error = env::rift_config_error(config); !error.empty()) {
                     throw py::value_error(std::string(error));
                 }
                 if (games < 1 || games > 4096 || threads < 1 || threads > 64) {
                     throw py::value_error("a batch holds from 1 to 4096 games and runs on 1 to 64 threads");
                 }
                 if (!lengths.empty() && (lengths.size() != starts.size() || *std::min_element(lengths.begin(), lengths.end()) < decision_interval)) {
                     throw py::value_error("`lengths` holds one episode length for each start, at least one step long");
                 }
                 return std::make_unique<Batch>(setup, games, config, threads, rift_starts(starts, setup), lengths);
             }),
             "setup"_a, "games"_a, py::kw_only(), "decision_interval"_a = 8, "episode_ticks"_a = 81'000, "seed"_a = 0, "threads"_a = 1, "starts"_a = std::vector<std::string>{},
             "lengths"_a = std::vector<std::uint32_t>{})
        .def("reset", [](Batch& self) {
                 const InUse in_use(self.in_use);
                 const py::gil_scoped_release release;
                 self.value.reset();
             })
        .def("step", [](Batch& self, const py::array_t<std::int32_t, py::array::c_style>& actions) {
                 const InUse in_use(self.in_use);
                 const std::span<const std::int32_t> flat(actions.data(), static_cast<std::size_t>(actions.size()));
                 if (const std::string_view error = self.value.action_error(flat); !error.empty()) {
                     throw py::value_error(std::string(error));
                 }
                 const py::gil_scoped_release release;
                 self.value.step(flat);
             }, "actions"_a, "One environment step of every game. `actions` is an int32 array of shape (games, 10, 4).")
        .def("set_control", [](Batch& self, std::size_t game, std::size_t seat, env::Control control) {
                 const InUse in_use(self.in_use);
                 if (game >= self.value.games() || seat >= env::RIFT_SEATS) {
                     throw py::index_error("no such game or seat");
                 }
                 self.value.set_control(game, seat, control);
             }, "game"_a, "seat"_a, "control"_a)
        .def("set_style", [](Batch& self, std::size_t game, std::size_t team, bots::Style style) {
                 const InUse in_use(self.in_use);
                 if (game >= self.value.games() || team >= TEAMS) {
                     throw py::index_error("no such game or team");
                 }
                 self.value.set_style(game, team, style);
             }, "game"_a, "team"_a, "style"_a, "How the script leads this team where it gives the jobs, from the next step on.")
        .def("snapshot", [](Batch& self, std::size_t game) {
                 const InUse in_use(self.in_use);
                 if (game >= self.value.games()) {
                     throw py::index_error("no such game");
                 }
                 const RiftSnapshot bytes = self.value.game(game).snapshot();
                 return to_bytes(std::span<const std::byte>(bytes));
             }, "game"_a, "The present state of one game, as RiftGame.snapshot gives it.")
        .def_property_readonly("games", [](const Batch& self) { return self.value.games(); })
        .def_property_readonly("decision_interval", [](const Batch& self) { return self.value.config().decision_interval; })
        .def_property_readonly("obs", view(&Env::obs, obs))
        .def_property_readonly("final_obs", view(&Env::final_obs, obs))
        .def_property_readonly("mask", view(&Env::mask, {size(env::RIFT_SEATS), size(env::RIFT_MASK_SIZE)}))
        .def_property_readonly("champions", view(&Env::champions, champions))
        .def_property_readonly("final_champions", view(&Env::final_champions, champions))
        .def_property_readonly("teams", view(&Env::teams, teams))
        .def_property_readonly("final_teams", view(&Env::final_teams, teams))
        .def_property_readonly("ended", [](const py::object& self) {
                 const std::span<const env::RiftEnd> ended = self.cast<Batch&>().value.ended();
                 return view_of(std::span(reinterpret_cast<const std::uint8_t*>(ended.data()), ended.size()), {static_cast<py::ssize_t>(ended.size())}, self);
             })
        .def_property_readonly("counts", [](const py::object& self) {
                 const std::span<const env::SeatCounts> counts = self.cast<Batch&>().value.counts();
                 static_assert(sizeof(env::SeatCounts) == env::SEAT_COUNTS * sizeof(std::int32_t));
                 return view_of(std::span(reinterpret_cast<const std::int32_t*>(counts.data()), counts.size() * env::SEAT_COUNTS),
                                {static_cast<py::ssize_t>(counts.size() / env::RIFT_SEATS), static_cast<py::ssize_t>(env::RIFT_SEATS), static_cast<py::ssize_t>(env::SEAT_COUNTS)}, self);
             }, "An array (games, 10, 3): orders taken, masked and refused in the running episode.");
}

}  // namespace

void add_rift(py::module_& m) {
    m.attr("RIFT_MECHANICS_VERSION") = RIFT_MECHANICS_VERSION;
    m.attr("RIFT_STATE_SIZE") = sizeof(RiftState);
    m.attr("RIFT_SEATS") = env::RIFT_SEATS;
    m.attr("RIFT_OBS_SIZE") = env::RIFT_OBS_SIZE;
    m.attr("RIFT_MASK_SIZE") = env::RIFT_MASK_SIZE;
    m.attr("RIFT_HEAD_SIZES") = py::make_tuple(env::RIFT_HEAD_SIZES[0], env::RIFT_HEAD_SIZES[1], env::RIFT_HEAD_SIZES[2], env::RIFT_HEAD_SIZES[3]);
    m.attr("JOB_CHOICES") = env::JOB_CHOICES;
    m.attr("CHAMPION_FIELDS") = names_of(env::CHAMPION_FIELDS);
    m.attr("TEAM_FIELDS") = names_of(env::TEAM_FIELDS);
    m.attr("ROLES") = names_of(ROLE_KEYS);
    py::list sections;
    for (std::size_t i = 0; i < env::RIFT_SECTIONS.size(); ++i) {
        sections.append(py::make_tuple(std::string(env::RIFT_SECTIONS[i].name), env::rift_section_at(i), env::RIFT_SECTIONS[i].rows, env::RIFT_SECTIONS[i].width));
    }
    m.attr("RIFT_SECTIONS") = py::tuple(sections);

    py::native_enum<RiftTag>(m, "RiftTag", "enum.IntEnum")
        .value("MOVE", RiftTag::Move).value("ATTACK", RiftTag::Attack).value("STOP", RiftTag::Stop).value("RECALL", RiftTag::Recall)
        .value("PLACE_CHAMPION", RiftTag::PlaceChampion).value("SET_CHAMPION_LEVEL", RiftTag::SetChampionLevel).value("CAST_ORB", RiftTag::CastOrb)
        .value("BUY_ITEM", RiftTag::BuyItem).value("PLACE_WARD", RiftTag::PlaceWard).value("SMITE", RiftTag::Smite).value("CALL_HERALD", RiftTag::CallHerald)
        .value("SET_HP", RiftTag::SetHp).value("GIVE_GOLD", RiftTag::GiveGold).value("PLACE_MINION", RiftTag::PlaceMinion)
        .value("REMOVE_STRUCTURE", RiftTag::RemoveStructure).value("SPAWN_CAMP", RiftTag::SpawnCamp).value("CLEAR_CAMP", RiftTag::ClearCamp)
        .value("SET_SPAWN_TIMES", RiftTag::SetSpawnTimes).value("GIVE_DRAGON", RiftTag::GiveDragon)
        .finalize();
    py::native_enum<bots::Task>(m, "Task", "enum.IntEnum")
        .value("REST", bots::Task::Rest).value("FARM", bots::Task::Farm).value("PUSH", bots::Task::Push)
        .value("CLEAR", bots::Task::Clear).value("GUARD", bots::Task::Guard).value("HUNT", bots::Task::Hunt)
        .finalize();
    py::native_enum<bots::Style>(m, "Style", "enum.IntEnum")
        .value("FIRST", bots::Style::First).value("REACTIVE", bots::Style::Reactive).value("AGGRESSIVE", bots::Style::Aggressive).value("QUIET", bots::Style::Quiet)
        .finalize();
    py::native_enum<env::Control>(m, "Control", "enum.IntEnum")
        .value("ORDERS", env::Control::Orders).value("JOB", env::Control::Job).value("SCRIPT", env::Control::Script)
        .finalize();
    py::native_enum<env::RiftEnd>(m, "RiftEnd", "enum.IntEnum")
        .value("NONE", env::RiftEnd::None).value("WON", env::RiftEnd::Won).value("TRUNCATED", env::RiftEnd::Truncated).value("FAILED", env::RiftEnd::Failed)
        .finalize();

    py::class_<RiftSetup, std::shared_ptr<RiftSetup>>(m, "RiftSetup", "The rules and the map, read once and shared by all games.")
        .def(py::init(&setup_from), "ruleset"_a, "rules"_a, "map"_a, "terrain"_a, "overrides"_a = "",
             "Reads the four texts. `overrides` has lines of the form `group.key = number`. Raises ValueError.")
        .def_property_readonly("hash", [](const RiftSetup& self) { return to_bytes(self.rules().hash()); })
        .def_property_readonly("fountains", [](const RiftSetup& self) { return places_of(self.tuning().fountains); })
        .def_property_readonly("camps", [](const RiftSetup& self) { return places_of(self.tuning().camps); })
        .def("structures", [](const RiftSetup& self, std::size_t team) { return places_of(self.tuning().structures.at(team)); }, "team"_a)
        .def("lane_path", [](const RiftSetup& self, std::size_t team, std::size_t lane) {
                 const LanePath& path = self.tuning().paths.at(team).at(lane);
                 py::list out;
                 for (std::size_t i = 0; i < path.count; ++i) {
                     out.append(place_of(path.points[i]));
                 }
                 return out;
             }, "team"_a, "lane"_a)
        .def("walking_distance", [](const RiftSetup& self, std::pair<float, float> from, std::pair<float, float> to) {
                 return self.tuning().map->walking_distance({from.first, from.second}, {to.first, to.second});
             }, "from_place"_a, "to_place"_a)
        .def("nearest_open", [](const RiftSetup& self, float x, float y) { return place_of(self.tuning().map->nearest_open({x, y}, 1.0f)); }, "x"_a, "y"_a);

    py::class_<RiftCommand>(m, "RiftCommand", "One command for one tick. The engine checks it when it is given.")
        .def(py::init([](RiftTag tag, std::uint8_t team, std::uint8_t champion, float x, float y, RefKind target_kind, std::uint32_t serial, std::int32_t amount) {
                 return RiftCommand{.tag = tag, .team = team, .champion = champion, .target_kind = target_kind, .pos = {x, y}, .serial = serial, .amount = amount};
             }),
             "tag"_a, "team"_a, "champion"_a = 0, py::kw_only(), "x"_a = 0.0f, "y"_a = 0.0f, "target_kind"_a = RefKind::None, "serial"_a = 0, "amount"_a = 0);

    py::class_<Guarded<RiftGame>> game(m, "RiftGame", "One game on the full map. It is not recorded: use RiftRecorder for a replay.");
    game.def(py::init([](const Setup& setup, std::uint64_t seed) { return std::make_unique<Guarded<RiftGame>>(RiftGame(setup, seed)); }), "setup"_a, "seed"_a = 0)
        .def("restore", [](Guarded<RiftGame>& self, const std::string& snapshot) {
                 const InUse in_use(self.in_use);
                 if (const std::string_view error = self.value.restore(as_span(snapshot)); !error.empty()) {
                     throw py::value_error(std::string(error));
                 }
             }, "snapshot"_a, "Continues from the bytes of snapshot(). Raises ValueError and changes nothing when they do not fit.");
    add_game(game);
    py::class_<Guarded<RiftRecorder>> recorder(m, "RiftRecorder", "A game that can be saved as a replay.");
    recorder.def(py::init([](const Setup& setup, std::uint64_t seed, std::uint32_t digest_interval) {
                     if (digest_interval == 0) {
                         throw py::value_error("a replay needs a digest interval of at least one tick");
                     }
                     return std::make_unique<Guarded<RiftRecorder>>(RiftRecorder(setup, seed, digest_interval));
                 }), "setup"_a, "seed"_a = 0, "digest_interval"_a = 300)
        .def("save", [](Guarded<RiftRecorder>& self) {
                 const InUse in_use(self.in_use);
                 return to_bytes(std::span<const std::byte>(encode_rift_replay(self.value.replay())));
             }, "The replay so far, as bytes.");
    add_game(recorder);
    m.def("verify_rift_replay", [](const std::string& bytes) {
              std::string error;
              std::optional<RiftReplay> replay = decode_rift_replay(as_span(bytes), error);
              std::optional<RiftPlayer> player = replay ? RiftPlayer::open(std::move(*replay), error) : std::nullopt;
              if (!player) {
                  throw py::value_error(error);
              }
              const py::gil_scoped_release release;
              return player->run_to_end() == RiftPlayback::Finished;
          }, "replay"_a, "Plays a replay to its end. True when every recorded digest matched.");
    add_batch(m);
}

}  // namespace lanesim::python
