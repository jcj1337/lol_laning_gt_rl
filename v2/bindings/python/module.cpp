// The Python module lanesim._core: one game, a recorder and a replay player.
//
// Two rules hold for every class here.
//
// The interpreter lock is released while the engine steps, so other Python threads run
// during a long step. That would let two threads enter the same game at once, which is a
// data race and would also make the game depend on thread timing. So each object carries
// an "in use" flag, and a call that finds it set raises RuntimeError instead of going in.
//
// Everything that comes from Python is checked here, at the boundary: a bad ruleset, an
// invalid command, a damaged snapshot or replay raises ValueError and changes nothing.
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <pybind11/native_enum.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "bots.hpp"
#include "replay.hpp"
#include "ruleset_toml.hpp"
#include "vec_env.hpp"
#include "view.hpp"

namespace py = pybind11;
using namespace lanesim;

namespace {

// Held for the length of one call into an object. Raises if another call is inside.
class InUse {
public:
    explicit InUse(std::atomic_flag& flag) : flag_(flag) {
        if (flag_.test_and_set(std::memory_order_acquire)) {
            throw std::runtime_error("this object is in use by another thread");
        }
    }
    ~InUse() { flag_.clear(std::memory_order_release); }
    InUse(const InUse&) = delete;
    InUse& operator=(const InUse&) = delete;
    InUse(InUse&&) = delete;
    InUse& operator=(InUse&&) = delete;

private:
    std::atomic_flag& flag_;
};

// An engine object together with its "in use" flag. The flag cannot be copied or moved, so
// neither can a Guarded: the factories below build each one in place behind a unique_ptr.
template <typename T>
struct Guarded {
    explicit Guarded(T initial) : value(std::move(initial)) {}
    T value;
    std::atomic_flag in_use;
};

Ruleset ruleset_from_text(std::string_view text) {
    std::string error;
    std::optional<Ruleset> rules = parse_ruleset(text, error);
    if (!rules) {
        throw py::value_error(error);
    }
    return *rules;
}

py::bytes to_bytes(std::span<const std::byte> bytes) {
    return py::bytes(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

py::bytes to_bytes(const Digest& digest) { return to_bytes(std::as_bytes(std::span(digest))); }

std::span<const std::byte> as_span(const std::string& bytes) { return std::as_bytes(std::span(bytes)); }

py::array_t<MinionView> minions_of(const Game& game) {
    MinionViews views{};
    const std::size_t count = collect_minions(game.state(), game.rules().values(), views);
    return py::array_t<MinionView>(static_cast<py::ssize_t>(count), views.data());
}

py::array_t<TowerView> towers_of(const Game& game) {
    TowerViews views{};
    const std::size_t count = collect_towers(game.state(), game.rules().values(), views);
    return py::array_t<TowerView>(static_cast<py::ssize_t>(count), views.data());
}

py::array_t<ProjectileView> projectiles_of(const Game& game) {
    ProjectileViews views{};
    const std::size_t count = collect_projectiles(game.state(), views);
    return py::array_t<ProjectileView>(static_cast<py::ssize_t>(count), views.data());
}

py::array_t<ChampionView> champions_of(const Game& game) {
    ChampionViews views{};
    const std::size_t count = collect_champions(game.state(), game.rules().values(), views);
    return py::array_t<ChampionView>(static_cast<py::ssize_t>(count), views.data());
}

py::array_t<AreaView> areas_of(const Game& game) {
    AreaViews views{};
    const std::size_t count = collect_areas(game.state(), game.rules().values(), views);
    return py::array_t<AreaView>(static_cast<py::ssize_t>(count), views.data());
}

py::dict values_of(const Ruleset& rules) {
    py::dict out;
    for (std::size_t index = 0; index < RULE_COUNT; ++index) {
        out[py::str(rule_key(index))] = rule_value(rules.values(), index);
    }
    return out;
}

const char* status_name(PlaybackStatus status) {
    switch (status) {
        case PlaybackStatus::Playing:
            return "playing";
        case PlaybackStatus::Finished:
            return "finished";
        case PlaybackStatus::Diverged:
            return "diverged";
    }
    return "unknown";
}

// The scripted controller of each team's champion, or none.
using Controllers = std::array<std::optional<bots::BotKind>, TEAMS>;

// The Game inside each of the three classes.
const Game& game_of(const Guarded<Game>& self) { return self.value; }
const Game& game_of(const Guarded<Recorder>& self) { return self.value.game(); }
const Game& game_of(const Guarded<Player>& self) { return self.value.game(); }

// Steps a Game or a Recorder up to `ticks` times with the interpreter lock released.
// `commands` are applied on the first tick. Before every tick each controller adds its
// command, unless `commands` already orders or places that champion on that tick. Returns how many
// ticks were completed.
template <typename Stepper>
std::uint32_t step_many(Guarded<Stepper>& self, const std::vector<Command>& commands, std::uint32_t ticks, const Controllers& controllers) {
    const InUse in_use(self.in_use);
    if (ticks == 0 && !commands.empty()) {
        throw py::value_error("commands need at least one tick to be applied in");
    }
    std::uint32_t done = 0;
    StepResult result = StepResult::Advanced;
    {
        const py::gil_scoped_release release;
        std::vector<Command> now;
        while (done < ticks) {
            now.clear();
            if (done == 0) {
                now = commands;
            }
            const Game& game = game_of(self);
            for (Team team = 0; team < TEAMS; ++team) {
                bool ordered = false;
                for (const Command& c : now) {
                    ordered = ordered || ((is_champion_order(c.tag) || c.tag == CommandTag::PlaceChampion) && c.team == team);
                }
                const std::optional<bots::BotKind> controller = controllers[team];
                if (controller && !ordered) {
                    if (const std::optional<Command> c = bots::decide(*controller, game.state(), game.rules().values(), team)) {
                        now.push_back(*c);
                    }
                }
            }
            result = self.value.step(now);
            if (result != StepResult::Advanced) {
                break;
            }
            done += 1;
        }
    }
    if (result == StepResult::InvalidCommand) {
        throw py::value_error("the engine refused a command, and the game did not advance");
    }
    return done;
}

std::unique_ptr<Guarded<Recorder>> start_recorder(const std::string& ruleset_text, std::uint32_t digest_interval) {
    std::string error;
    std::optional<Recorder> recorder = Recorder::start(ruleset_text, digest_interval, error);
    if (!recorder) {
        throw py::value_error(error);
    }
    return std::make_unique<Guarded<Recorder>>(std::move(*recorder));
}

std::unique_ptr<Guarded<Player>> open_player(const std::string& replay_bytes) {
    std::string error;
    std::optional<Replay> replay = decode_replay(as_span(replay_bytes), error);
    if (!replay) {
        throw py::value_error(error);
    }
    std::optional<Player> player = Player::open(std::move(*replay), error);
    if (!player) {
        throw py::value_error(error);
    }
    return std::make_unique<Guarded<Player>>(std::move(*player));
}

// The read-only properties every game-like class shares.
template <typename T>
void add_game_properties(py::class_<Guarded<T>>& cls) {
    cls.def_property_readonly("tick", [](Guarded<T>& self) {
           const InUse in_use(self.in_use);
           return game_of(self).state().tick;
       })
        .def_property_readonly("failure", [](Guarded<T>& self) {
            const InUse in_use(self.in_use);
            return game_of(self).state().failure;
        }, "Why the game stopped. Failure.NONE while it runs.")
        .def_property_readonly("waves_started", [](Guarded<T>& self) {
            const InUse in_use(self.in_use);
            return game_of(self).state().spawner.waves_started;
        })
        .def_property_readonly("ruleset", [](Guarded<T>& self) {
            const InUse in_use(self.in_use);
            return game_of(self).rules();
        })
        .def("digest", [](Guarded<T>& self) {
            const InUse in_use(self.in_use);
            return to_bytes(game_of(self).digest());
        }, "BLAKE3 of the state bytes, 32 bytes.")
        .def("minions", [](Guarded<T>& self) {
            const InUse in_use(self.in_use);
            return minions_of(game_of(self));
        }, "A structured array with one record per living minion, team 0 first: position, serial, HP, "
           "stats, target, attack timers in sub-ticks, team, kind, action. HP and damage are in hundredths.")
        .def("champions", [](Guarded<T>& self) {
            const InUse in_use(self.in_use);
            return champions_of(game_of(self));
        }, "A structured array with the two champions, team 0 first: position, HP, gold, experience, level, "
           "order, target, attack and respawn timers in sub-ticks. A dead champion has alive 0.")
        .def("towers", [](Guarded<T>& self) {
            const InUse in_use(self.in_use);
            return towers_of(game_of(self));
        }, "A structured array with the four towers: team 0's outer and inner, then team 1's. A fallen tower has alive 0.")
        .def("projectiles", [](Guarded<T>& self) {
            const InUse in_use(self.in_use);
            return projectiles_of(game_of(self));
        }, "A structured array with one record per missile in flight, by the team that fired it.")
        .def("areas", [](Guarded<T>& self) {
            const InUse in_use(self.in_use);
            return areas_of(game_of(self));
        }, "A structured array with one record per marked area that has not landed yet: place, radius, landing time, damage, team.");
}

// A batch of games with its "in use" flag. A VecEnv owns threads and cannot be moved, so
// it is built in place.
struct Batch {
    Batch(const Ruleset& rules, std::size_t games, const env::EnvConfig& config, std::size_t threads, std::vector<State> starts)
        : value(rules, games, config, threads, std::move(starts)) {}
    env::VecEnv value;
    std::atomic_flag in_use;
};

// A read-only NumPy array over memory the batch owns. It copies nothing, so it shows the
// latest step, and it keeps the batch alive.
template <typename T>
py::array_t<T> view_of(std::span<const T> values, std::vector<py::ssize_t> shape, py::handle owner) {
    py::array_t<T> array(std::move(shape), values.data(), owner);
    array.attr("setflags")(false);
    return array;
}

// The start book of a batch from the snapshots Python gave. Raises ValueError for an entry
// the engine would not restore.
std::vector<State> starts_from(const std::vector<std::string>& snapshots, const Ruleset& rules) {
    if (snapshots.size() > env::MAX_STARTS) {
        throw py::value_error("a start book holds at most 65536 states");
    }
    std::vector<State> starts(snapshots.size());
    for (std::size_t i = 0; i < snapshots.size(); ++i) {
        if (snapshots[i].size() != sizeof(State)) {
            throw py::value_error("start " + std::to_string(i) + ": the snapshot has the wrong size");
        }
        std::memcpy(&starts[i], snapshots[i].data(), sizeof(State));
        if (const std::string_view error = env::start_error(starts[i], rules); !error.empty()) {
            throw py::value_error("start " + std::to_string(i) + ": " + std::string(error));
        }
    }
    return starts;
}

py::array_t<std::uint8_t> ended_of(const env::VecEnv& batch, py::handle owner) {
    static_assert(sizeof(env::EpisodeEnd) == 1);
    const std::span<const env::EpisodeEnd> ended = batch.ended();
    return view_of(std::span(reinterpret_cast<const std::uint8_t*>(ended.data()), ended.size()), {static_cast<py::ssize_t>(ended.size())}, owner);
}

}  // namespace

PYBIND11_MODULE(_core, m) {
    using namespace py::literals;
    m.doc() = "The lanesim engine (V2), compiled from v2/engine/core.";
    m.attr("MECHANICS_VERSION") = MECHANICS_VERSION;
    m.attr("TICKS_PER_SECOND") = TICKS_PER_SECOND;
    m.attr("SUBTICKS_PER_TICK") = SUBTICKS_PER_TICK;
    m.attr("MINIONS_PER_TEAM") = MINIONS_PER_TEAM;
    m.attr("TOWERS_PER_TEAM") = TOWERS_PER_TEAM;
    m.attr("PROJECTILES_PER_TEAM") = PROJECTILES_PER_TEAM;
    m.attr("OUTER_TOWER") = OUTER_TOWER;
    m.attr("INNER_TOWER") = INNER_TOWER;
    m.attr("HP_SCALE") = HP_SCALE;
    m.attr("SHARE_SCALE") = SHARE_SCALE;
    m.attr("REPLAY_FORMAT_VERSION") = REPLAY_FORMAT_VERSION;
    m.attr("MAX_TICK") = MAX_TICK;
    m.attr("STATE_SIZE") = sizeof(State);

    py::native_enum<MinionKind>(m, "MinionKind", "enum.IntEnum")
        .value("MELEE", MinionKind::Melee)
        .value("CASTER", MinionKind::Caster)
        .value("SIEGE", MinionKind::Siege)
        .finalize();
    py::native_enum<Failure>(m, "Failure", "enum.IntEnum")
        .value("NONE", Failure::None)
        .value("MINION_CAPACITY", Failure::MinionCapacity)
        .value("TICK_LIMIT", Failure::TickLimit)
        .value("SERIAL_EXHAUSTED", Failure::SerialExhausted)
        .value("PROJECTILE_CAPACITY", Failure::ProjectileCapacity)
        .finalize();
    py::native_enum<RefKind>(m, "RefKind", "enum.IntEnum")
        .value("NONE", RefKind::None)
        .value("MINION", RefKind::Minion)
        .value("TOWER", RefKind::Tower)
        .value("CHAMPION", RefKind::Champion)
        .finalize();
    py::native_enum<Order>(m, "Order", "enum.IntEnum")
        .value("NONE", Order::None)
        .value("MOVE", Order::Move)
        .value("ATTACK", Order::Attack)
        .value("RECALL", Order::Recall)
        .finalize();
    py::native_enum<bots::BotKind>(m, "BotKind", "enum.IntEnum")
        .value("STILL", bots::BotKind::Still)
        .value("PASSIVE", bots::BotKind::Passive)
        .value("LAST_HITTER", bots::BotKind::LastHitter)
        .value("PUSHER", bots::BotKind::Pusher)
        .value("HARASSER", bots::BotKind::Harasser)
        .finalize();
    py::native_enum<Action>(m, "Action", "enum.IntEnum")
        .value("FREE", Action::Free)
        .value("WINDING_UP", Action::WindingUp)
        .finalize();
    py::native_enum<ProjectileSource>(m, "ProjectileSource", "enum.IntEnum")
        .value("CASTER", ProjectileSource::Caster)
        .value("SIEGE", ProjectileSource::Siege)
        .value("TOWER", ProjectileSource::Tower)
        .value("CHAMPION", ProjectileSource::Champion)
        .finalize();
    py::native_enum<CommandTag>(m, "CommandTag", "enum.IntEnum")
        .value("PLACE_MINION", CommandTag::PlaceMinion)
        .value("REMOVE_MINION", CommandTag::RemoveMinion)
        .value("DAMAGE_MINION", CommandTag::DamageMinion)
        .value("MOVE", CommandTag::Move)
        .value("ATTACK", CommandTag::Attack)
        .value("STOP", CommandTag::Stop)
        .value("RECALL", CommandTag::Recall)
        .value("PLACE_CHAMPION", CommandTag::PlaceChampion)
        .value("SET_CHAMPION_LEVEL", CommandTag::SetChampionLevel)
        .value("CAST_ORB", CommandTag::CastOrb)
        .value("BUY_ITEM", CommandTag::BuyItem)
        .finalize();

    PYBIND11_NUMPY_DTYPE(MinionView, x, y, serial, hp, max_hp, attack_damage, target_serial, attack_ready_at, windup_ends_at, retarget_at, team,
                         kind, action, engaged, upgrades, target_kind, target_slot, doomed);
    PYBIND11_NUMPY_DTYPE(TowerView, x, y, hp, max_hp, target_serial, attack_ready_at, windup_ends_at, team, slot, alive, action, target_kind,
                         exposed, ramp, reserved);
    PYBIND11_NUMPY_DTYPE(ChampionView, x, y, destination_x, destination_y, hp, max_hp, attack_damage, armor, gold, xp, xp_for_next, creep_score,
                         target_serial, attack_ready_at, windup_began_at, windup_ends_at, attack_period, respawn_at, recall_ends_at, help_until,
                         mana, max_mana, orb_ready_at, orb_damage, orb_mana, orb_cooldown, ability_power, move_speed,
                         spendable_gold, items, team, alive, level, order, action, target_kind, target_slot, orb_rank);
    PYBIND11_NUMPY_DTYPE(AreaView, x, y, radius, lands_at, damage, team);
    PYBIND11_NUMPY_DTYPE(ProjectileView, x, y, target_serial, team, source, target_kind, target_slot);

    py::class_<Ruleset>(m, "Ruleset", "A validated set of game constants.")
        .def_static("parse", &ruleset_from_text, "toml_text"_a, "Reads a ruleset from TOML text. Raises ValueError.")
        .def_property_readonly("hash", [](const Ruleset& self) { return to_bytes(self.hash()); })
        .def_property_readonly("values", &values_of, "The constants as a dict keyed by their TOML path.")
        .def("canonical_text", &Ruleset::canonical_text, "The text the hash is computed over.");

    py::class_<Command>(m, "Command", "One command for one tick. Build it with place_minion, remove_minion or damage_minion.")
        .def_property_readonly("tag", [](const Command& self) { return self.tag; })
        .def_property_readonly("team", [](const Command& self) { return self.team; })
        .def_property_readonly("kind", [](const Command& self) { return self.kind; })
        .def_property_readonly("target_kind", [](const Command& self) { return self.target_kind; })
        .def_property_readonly("x", [](const Command& self) { return self.pos.x; })
        .def_property_readonly("y", [](const Command& self) { return self.pos.y; })
        .def_property_readonly("serial", [](const Command& self) { return self.serial; })
        .def_property_readonly("amount", [](const Command& self) { return self.amount; });

    m.def("place_minion", [](std::uint8_t team, MinionKind kind, float x, float y) {
        return Command{.tag = CommandTag::PlaceMinion, .team = team, .kind = kind, .target_kind = lanesim::RefKind::None, .pos = {x, y}, .serial = 0, .amount = 0};
    }, "team"_a, "kind"_a, "x"_a, "y"_a, "The sandbox command that puts a new minion on the lane.");
    m.def("remove_minion", [](std::uint8_t team, std::uint32_t serial) {
        return Command{.tag = CommandTag::RemoveMinion, .team = team, .kind = MinionKind::Melee, .target_kind = lanesim::RefKind::None, .pos = {0.0f, 0.0f}, .serial = serial, .amount = 0};
    }, "team"_a, "serial"_a, "The sandbox command that takes a team's minion off the lane. The minion must be alive.");
    m.def("damage_minion", [](std::uint8_t team, std::uint32_t serial, std::int32_t amount) {
        return Command{.tag = CommandTag::DamageMinion, .team = team, .kind = MinionKind::Melee, .target_kind = lanesim::RefKind::None, .pos = {0.0f, 0.0f}, .serial = serial, .amount = amount};
    }, "team"_a, "serial"_a, "amount"_a,
          "The sandbox command that takes `amount` hundredths of a hit point from a team's minion. The minion must be alive.");

    const auto champion_command = [](CommandTag tag, std::uint8_t team) {
        return Command{.tag = tag, .team = team, .kind = MinionKind::Melee, .target_kind = RefKind::None, .pos = {0.0f, 0.0f}, .serial = 0, .amount = 0};
    };
    m.def("move", [champion_command](std::uint8_t team, float x, float y) {
        Command c = champion_command(CommandTag::Move, team);
        c.pos = {x, y};
        return c;
    }, "team"_a, "x"_a, "y"_a, "The order that walks a team's champion to a point.");
    m.def("attack_minion", [champion_command](std::uint8_t team, std::uint32_t serial) {
        Command c = champion_command(CommandTag::Attack, team);
        c.target_kind = RefKind::Minion;
        c.serial = serial;
        return c;
    }, "team"_a, "serial"_a, "The order that makes a team's champion attack the enemy minion with this serial.");
    m.def("attack_tower", [champion_command](std::uint8_t team, std::uint32_t slot) {
        Command c = champion_command(CommandTag::Attack, team);
        c.target_kind = RefKind::Tower;
        c.serial = slot;
        return c;
    }, "team"_a, "slot"_a, "The order that makes a team's champion attack an enemy tower.");
    m.def("attack_champion", [champion_command](std::uint8_t team) {
        Command c = champion_command(CommandTag::Attack, team);
        c.target_kind = RefKind::Champion;
        return c;
    }, "team"_a, "The order that makes a team's champion attack the enemy champion.");
    m.def("stop", [champion_command](std::uint8_t team) { return champion_command(CommandTag::Stop, team); }, "team"_a,
          "The order that makes a team's champion drop what it is doing and stand still.");
    m.def("recall", [champion_command](std::uint8_t team) { return champion_command(CommandTag::Recall, team); }, "team"_a,
          "The order that starts a team's champion's recall to its fountain.");
    m.def("cast_orb", [champion_command](std::uint8_t team, float x, float y) {
        Command c = champion_command(CommandTag::CastOrb, team);
        c.pos = {x, y};
        return c;
    }, "team"_a, "x"_a, "y"_a, "The cast of a team's champion at a point in range. It leaves the champion's order as it is.");
    m.def("buy_item", [champion_command](std::uint8_t team, std::int32_t item) {
        Command c = champion_command(CommandTag::BuyItem, team);
        c.amount = item;
        return c;
    }, "team"_a, "item"_a, "The order that buys an item, by its place in ITEM_KEYS, in the fountain or while dead.");
    m.def("place_champion", [champion_command](std::uint8_t team, float x, float y) {
        Command c = champion_command(CommandTag::PlaceChampion, team);
        c.pos = {x, y};
        return c;
    }, "team"_a, "x"_a, "y"_a, "The sandbox command that puts a team's champion at a point.");
    m.def("set_champion_level", [champion_command](std::uint8_t team, std::int32_t level) {
        Command c = champion_command(CommandTag::SetChampionLevel, team);
        c.amount = level;
        return c;
    }, "team"_a, "level"_a, "The sandbox command that gives a team's champion a level, with full HP and mana.");

    py::class_<Guarded<Game>> game(m, "Game", "One game. Not recorded: use Recorder to make a replay.");
    game.def(py::init([](const Ruleset& rules) { return std::make_unique<Guarded<Game>>(Game(rules)); }), "ruleset"_a)
        .def("reset", [](Guarded<Game>& self) {
            const InUse in_use(self.in_use);
            self.value.reset();
        }, "Back to tick 0.")
        .def("step", &step_many<Game>, "commands"_a = std::vector<Command>{}, "ticks"_a = 1, "bots"_a = Controllers{},
             "Advances up to `ticks` ticks, applying `commands` on the first. `bots` is a pair of BotKind or None: "
             "the scripted controller of each team's champion, which adds its command before every tick. Returns "
             "the ticks completed, which is fewer when the game fails. Raises ValueError for a refused command.")
        .def("bot_command", [](Guarded<Game>& self, bots::BotKind kind, std::uint8_t team) {
            const InUse in_use(self.in_use);
            if (team >= TEAMS) {
                throw py::value_error("a team is 0 or 1");
            }
            return bots::decide(kind, self.value.state(), self.value.rules().values(), team);
        }, "kind"_a, "team"_a,
             "The command a scripted controller gives for a team's champion in this game as it is now, or None. "
             "Nothing is changed: `step(bots=...)` is what applies a controller's commands.")
        .def("bot_purchase", [](Guarded<Game>& self, std::uint8_t team) {
            const InUse in_use(self.in_use);
            if (team >= TEAMS) {
                throw py::value_error("a team is 0 or 1");
            }
            return bots::shop(self.value.state(), self.value.rules().values(), team);
        }, "team"_a,
             "What a scripted opponent of `VecEnv` buys next for a team's champion, or None. `bot_command` and "
             "`step(bots=...)` never buy.")
        .def("snapshot", [](Guarded<Game>& self) {
            const InUse in_use(self.in_use);
            return to_bytes(self.value.snapshot());
        }, "A copy of the state bytes.")
        .def("restore", [](Guarded<Game>& self, const std::string& snapshot) {
            const InUse in_use(self.in_use);
            const std::string_view error = self.value.restore(as_span(snapshot));
            if (!error.empty()) {
                throw py::value_error(std::string(error));
            }
        }, "snapshot"_a, "Replaces the state after checking every field. Raises ValueError and changes nothing otherwise.");
    add_game_properties(game);

    py::class_<Guarded<Recorder>> recorder(m, "Recorder", "A game that can be saved as a replay.");
    recorder.def(py::init(&start_recorder), "ruleset_text"_a, "digest_interval"_a = 30)
        .def("step", &step_many<Recorder>, "commands"_a = std::vector<Command>{}, "ticks"_a = 1, "bots"_a = Controllers{})
        .def("save", [](Guarded<Recorder>& self) {
            const InUse in_use(self.in_use);
            return to_bytes(encode_replay(self.value.replay()));
        }, "The replay of everything so far, as the bytes of a replay file.");
    add_game_properties(recorder);

    py::class_<Guarded<Player>> player(m, "Player", "Plays a replay and checks its recorded digests.");
    player.def(py::init(&open_player), "replay_bytes"_a)
        .def("step", [](Guarded<Player>& self, std::uint32_t ticks) {
            const InUse in_use(self.in_use);
            {
                const py::gil_scoped_release release;
                for (std::uint32_t i = 0; i < ticks && self.value.step() == PlaybackStatus::Playing; ++i) {
                }
            }
            return status_name(self.value.status());
        }, "ticks"_a = 1, "Plays up to `ticks` ticks. Returns 'playing', 'finished' or 'diverged'.")
        .def("run_to_end", [](Guarded<Player>& self) {
            const InUse in_use(self.in_use);
            {
                const py::gil_scoped_release release;
                self.value.run_to_end();
            }
            return status_name(self.value.status());
        })
        .def_property_readonly("status", [](Guarded<Player>& self) {
            const InUse in_use(self.in_use);
            return status_name(self.value.status());
        })
        .def_property_readonly("tick_count", [](Guarded<Player>& self) {
            const InUse in_use(self.in_use);
            return self.value.replay().tick_count;
        })
        .def_property_readonly("command_count", [](Guarded<Player>& self) {
            const InUse in_use(self.in_use);
            return self.value.replay().commands.size();
        });
    add_game_properties(player);

    m.attr("OBS_SIZE") = env::OBS_SIZE;
    m.attr("MASK_SIZE") = env::MASK_SIZE;
    m.attr("INFO_SIZE") = env::INFO_SIZE;
    m.attr("ACTION_HEADS") = env::ACTION_HEADS;
    m.attr("HEAD_SIZES") = py::make_tuple(env::VERBS, env::DIRECTIONS, env::DISTANCES, env::UNIT_CHOICES);
    m.attr("SEATS") = env::SEATS;
    py::list item_keys;
    for (const std::string_view key : ITEM_KEYS) {
        item_keys.append(std::string(key));
    }
    m.attr("ITEM_KEYS") = py::tuple(item_keys);
    m.attr("REWARD_GOLD_SCALE") = env::REWARD_GOLD_SCALE;
    py::native_enum<env::Verb>(m, "Verb", "enum.IntEnum")
        .value("CONTINUE", env::Verb::Continue)
        .value("STOP", env::Verb::Stop)
        .value("MOVE", env::Verb::Move)
        .value("ATTACK", env::Verb::Attack)
        .value("RECALL", env::Verb::Recall)
        .value("CAST_AT_UNIT", env::Verb::CastAtUnit)
        .value("CAST_AT_POINT", env::Verb::CastAtPoint)
        .value("BUY_FIRST", env::Verb::BuyFirst)
        .finalize();
    py::native_enum<env::EpisodeEnd>(m, "EpisodeEnd", "enum.IntEnum")
        .value("NONE", env::EpisodeEnd::None)
        .value("TRUNCATED", env::EpisodeEnd::Truncated)
        .value("FAILED", env::EpisodeEnd::Failed)
        .value("REFUSED", env::EpisodeEnd::Refused)
        .finalize();
    m.def("obs_sections", [] {
        py::list out;
        for (const env::ObsSection& section : env::OBS_SECTIONS) {
            out.append(py::make_tuple(std::string(section.name), section.offset, section.rows, section.width, section.delayed));
        }
        return out;
    }, "The observation's sections as (name, offset, rows, width, delayed).");
    m.def("info_fields", [] {
        py::list out;
        for (const std::string_view name : env::INFO_FIELDS) {
            out.append(std::string(name));
        }
        return py::tuple(out);
    }, "The names of the values in a row of `info` and `final_info`, in order.");

    py::class_<Batch>(m, "VecEnv",
                      "Many games stepped together for a learning agent. `obs`, `mask`, `reward`, `info` and `ended` are "
                      "read-only views of the batch's own arrays: they change at every step, so copy what must be kept.")
        .def(py::init([](const Ruleset& rules, std::size_t games, std::uint32_t decision_interval, std::uint32_t observation_delay,
                         std::uint32_t episode_ticks, std::uint64_t seed, bool random_phases, bool stagger_first_episode,
                         std::size_t threads, const std::vector<std::string>& starts, bool starts_in_order) {
            const env::EnvConfig config{.decision_interval = decision_interval, .observation_delay = observation_delay,
                                        .episode_ticks = episode_ticks, .seed = seed, .random_phases = random_phases,
                                        .stagger_first_episode = stagger_first_episode, .starts_in_order = starts_in_order};
            if (const std::string_view error = env::config_error(config); !error.empty()) {
                throw py::value_error(std::string(error));
            }
            if (games < 1 || games > env::MAX_GAMES || threads < 1 || threads > env::MAX_THREADS) {
                throw py::value_error("a batch holds from 1 to 65536 games and runs on 1 to 64 threads");
            }
            return std::make_unique<Batch>(rules, games, config, threads, starts_from(starts, rules));
        }), "rules"_a, "games"_a, py::kw_only(), "decision_interval"_a = 4, "observation_delay"_a = 5, "episode_ticks"_a = 18000, "seed"_a = 0,
             "random_phases"_a = true, "stagger_first_episode"_a = false, "threads"_a = 1, "starts"_a = std::vector<std::string>{},
             "starts_in_order"_a = false,
             "`starts` is a list of Game.snapshot() bytes under the same ruleset. When it is not empty, every episode begins "
             "from one of them, chosen by a fixed scramble of the seed, the game's index and the episode's number, and is cut "
             "`episode_ticks` after it began. With `starts_in_order` the entry is (game index + episode number) modulo the "
             "number of entries. Raises ValueError for a snapshot the engine would not restore.")
        .def("reset", [](Batch& self) {
            const InUse in_use(self.in_use);
            const py::gil_scoped_release release;
            self.value.reset();
        }, "Starts every game again from its first episode.")
        .def("step", [](Batch& self, const py::array_t<std::int32_t, py::array::c_style>& actions) {
            const InUse in_use(self.in_use);
            if (actions.ndim() != 3 || static_cast<std::size_t>(actions.shape(0)) != self.value.games() ||
                actions.shape(1) != static_cast<py::ssize_t>(env::SEATS) || actions.shape(2) != static_cast<py::ssize_t>(env::ACTION_HEADS)) {
                throw py::value_error("the action array must have the shape (games, 2, 4)");
            }
            const std::span<const std::int32_t> flat(actions.data(), static_cast<std::size_t>(actions.size()));
            if (const std::string_view error = self.value.action_error(flat); !error.empty()) {
                throw py::value_error(std::string(error));
            }
            const py::gil_scoped_release release;
            self.value.step(flat);
        }, "actions"_a, "One environment step of every game. `actions` is an int32 array of shape (games, 2, 4): verb, direction, distance, unit.")
        .def("set_opponent", [](Batch& self, std::size_t index, std::optional<bots::BotKind> kind, bool timed) {
            const InUse in_use(self.in_use);
            if (index >= self.value.games()) {
                throw py::index_error("no such game");
            }
            self.value.set_opponent(index, kind, timed);
        }, "game"_a, "kind"_a, "timed"_a = false,
             "Seat 1 of a game is played by a scripted controller, or by an agent again when `kind` is None. The controller "
             "decides on every tick from the present game. With `timed` it decides once per environment step, on the tick of "
             "seat 1's phase, from the game as it was `observation_delay` ticks before, as an agent at that seat must.")
        .def("snapshot", [](Batch& self) {
            const InUse in_use(self.in_use);
            const std::vector<std::byte> bytes = self.value.snapshot();
            return to_bytes(bytes);
        }, "Every game with its episode, opponent and delay history, as bytes for this build on this machine.")
        .def("restore", [](Batch& self, const std::string& snapshot) {
            const InUse in_use(self.in_use);
            const std::string error = self.value.restore(as_span(snapshot));
            if (!error.empty()) {
                throw py::value_error(error);
            }
        }, "snapshot"_a,
             "Continues from a snapshot of a batch built with the same ruleset, games, configuration and start book. The steps "
             "that follow are the steps the saved batch would have taken. Raises ValueError and changes nothing otherwise.")
        .def("phases", [](Batch& self, std::size_t index) {
            const InUse in_use(self.in_use);
            if (index >= self.value.games()) {
                throw py::index_error("no such game");
            }
            const std::array<std::uint32_t, env::SEATS> phases = self.value.game(index).phases();
            return py::make_tuple(phases[0], phases[1]);
        }, "game"_a, "The tick of a step at which each seat's order takes effect in the game's running episode.")
        .def("digest", [](Batch& self, std::size_t index) {
            const InUse in_use(self.in_use);
            if (index >= self.value.games()) {
                throw py::index_error("no such game");
            }
            return to_bytes(self.value.game(index).game().digest());
        }, "game"_a)
        .def("tick", [](Batch& self, std::size_t index) {
            const InUse in_use(self.in_use);
            if (index >= self.value.games()) {
                throw py::index_error("no such game");
            }
            return self.value.game(index).game().state().tick;
        }, "game"_a)
        .def_property_readonly("games", [](const Batch& self) { return self.value.games(); })
        .def_property_readonly("decision_interval", [](const Batch& self) { return self.value.config().decision_interval; })
        .def_property_readonly("obs", [](const py::object& self) {
            const env::VecEnv& b = self.cast<Batch&>().value;
            return view_of(b.obs(), {static_cast<py::ssize_t>(b.games()), env::SEATS, env::OBS_SIZE}, self);
        })
        .def_property_readonly("final_obs", [](const py::object& self) {
            const env::VecEnv& b = self.cast<Batch&>().value;
            return view_of(b.final_obs(), {static_cast<py::ssize_t>(b.games()), env::SEATS, env::OBS_SIZE}, self);
        })
        .def_property_readonly("mask", [](const py::object& self) {
            const env::VecEnv& b = self.cast<Batch&>().value;
            return view_of(b.mask(), {static_cast<py::ssize_t>(b.games()), env::SEATS, env::MASK_SIZE}, self);
        })
        .def_property_readonly("reward", [](const py::object& self) {
            const env::VecEnv& b = self.cast<Batch&>().value;
            return view_of(b.reward(), {static_cast<py::ssize_t>(b.games()), env::SEATS}, self);
        })
        .def_property_readonly("info", [](const py::object& self) {
            const env::VecEnv& b = self.cast<Batch&>().value;
            return view_of(b.info(), {static_cast<py::ssize_t>(b.games()), env::SEATS, env::INFO_SIZE}, self);
        })
        .def_property_readonly("final_info", [](const py::object& self) {
            const env::VecEnv& b = self.cast<Batch&>().value;
            return view_of(b.final_info(), {static_cast<py::ssize_t>(b.games()), env::SEATS, env::INFO_SIZE}, self);
        })
        .def_property_readonly("ended", [](const py::object& self) { return ended_of(self.cast<Batch&>().value, self); });
}
