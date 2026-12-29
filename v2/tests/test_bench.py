"""The arithmetic of the benchmark program (v2/bench/f0_bench.py). Nothing here measures anything."""

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import f0_bench  # noqa: E402

from lanesim.rl import selfplay  # noqa: E402

QUIET_MACHINE = {
    "before": {"cpu_utilization_percent": 3.0, "gpus": []},
    "during": {"gpu_temperature_c_max": None, "gpu_throttle_reasons": 0, "cpu_frequency_share_min": 1.0},
    "after": {},
    "own_gpu_memory_gb_before": 0.0,
}


def result(benchmark, values, **options):
    return f0_bench.result_of(benchmark, {}, "agent transitions per second", "everyday", [{"value": value} for value in values], QUIET_MACHINE, **options)


def test_a_steady_soak_is_not_flagged_and_a_drifting_one_is():
    # A hundred iterations around 10,000 with 3% of noise: their extremes are more than 10% of the median apart.
    steady = (10_000 * (1 + 0.03 * np.random.default_rng(0).standard_normal(100))).tolist()
    by_the_rule_for_five_repeats = result("train", steady)
    assert by_the_rule_for_five_repeats["spread"] > 0.10 and by_the_rule_for_five_repeats["flags"]["contended"]

    soak = result("soak", steady, blocks=f0_bench.SOAK_BLOCKS)
    assert soak["spread"] < 0.03 and not soak["flags"]["contended"]
    assert len(soak["spread_over"]["block_medians"]) == 5
    assert (soak["min"], soak["max"]) == (min(steady), max(steady)), "the extremes stay those of all iterations"

    # The same machine losing a fifth of its speed over the soak.
    drifting = (np.array(steady) * np.linspace(1.0, 0.8, 100)).tolist()
    slowed = result("soak", drifting, blocks=f0_bench.SOAK_BLOCKS)
    assert slowed["spread"] > 0.10 and slowed["flags"]["contended"]
    assert "consecutive blocks" in slowed["flags"]["reasons"][0]


def test_the_blocks_of_a_soak_are_equal_and_consecutive():
    assert f0_bench.block_medians([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 5) == [1.5, 3.5, 5.5, 7.5, 9.5]
    assert f0_bench.block_medians([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 99], 5) == [1.5, 3.5, 5.5, 7.5, 9.5], "what is left over belongs to no block"
    assert f0_bench.block_medians([3, 1, 2], 5) == [3, 1, 2], "fewer iterations than blocks: each is its own block"


def test_five_repeats_keep_their_rule():
    assert result("train", [100, 104, 108, 96, 100])["spread"] == pytest.approx(0.12)
    assert result("train", [100, 104, 108, 96, 100])["flags"]["contended"]
    assert not result("train", [100, 101, 102, 99, 100])["flags"]["contended"]


def test_the_training_benchmark_can_put_a_controller_in_every_game():
    spec = {"games": 8, "rollout": 16, "threads": 1, "device": "cpu", "width": 32, "iterations": 4}
    args = argparse.Namespace(ruleset="ruleset.toml", seed=0, episode_ticks=18000, controller_share=None, controllers=None, start_book=None)
    default = f0_bench.train_config(spec, args)
    assert (default.controller_share, default.controllers) == (0.25, ("LAST_HITTER", "PUSHER"))
    assert selfplay.agent_rows(default) == 14

    args.controller_share, args.controllers = 1.0, ["STILL"]
    pilot = f0_bench.train_config(spec, args)
    assert (pilot.controller_share, pilot.controllers) == (1.0, ("STILL",))
    assert selfplay.agent_rows(pilot) == 8, "one agent transition per game and step"


def test_the_load_of_other_programs_during_a_run_is_told_from_the_benchmarks_own():
    # 4 of 12 logical cores for 10 s are the benchmark's third of the machine. The rest of the 60% is not.
    quiet = f0_bench.split_cpu(busy_percent=36.0, own_core_seconds=40.0, wall_s=10.0, logical_cores=12)
    busy = f0_bench.split_cpu(busy_percent=60.0, own_core_seconds=40.0, wall_s=10.0, logical_cores=12)
    assert quiet["other_cpu_utilization_percent_mean"] == pytest.approx(36 - 100 / 3)
    assert busy["other_cpu_utilization_percent_mean"] == pytest.approx(60 - 100 / 3)
    assert f0_bench.split_cpu(None, 40.0, 10.0, 12)["other_cpu_utilization_percent_mean"] is None

    def flags(split):
        watch = copy.deepcopy(QUIET_MACHINE)
        watch["during"] |= split
        return f0_bench.result_of("train", {}, "", "everyday", [{"value": 100}] * 5, watch)["flags"]

    assert not flags(quiet)["contended"]
    assert flags(busy)["contended"] and "other processes used 27% of the CPU" in flags(busy)["reasons"][0]


def test_a_slow_clock_raises_the_thermal_flag():
    watch = copy.deepcopy(QUIET_MACHINE)
    watch["during"]["cpu_frequency_share_min"] = 0.7
    assert f0_bench.result_of("train", {}, "", "everyday", [{"value": 100}] * 5, watch)["flags"]["thermal"]
    watch["during"]["cpu_frequency_share_min"] = 1.18
    assert not f0_bench.result_of("train", {}, "", "everyday", [{"value": 100}] * 5, watch)["flags"]["thermal"]


def test_a_projection_states_what_each_budget_holds():
    assert f0_bench.in_minutes(10_000) == {"5": 3e6, "15": 9e6, "30": 1.8e7, "60": 3.6e7, "120": 7.2e7}


def test_each_result_is_on_disk_before_the_next_measurement(tmp_path, monkeypatch):
    monkeypatch.setattr(f0_bench, "OUT", tmp_path)
    monkeypatch.setattr(f0_bench, "print_result", lambda result: None)
    doc = {"file": "run.json", "complete": False, "results": []}
    f0_bench.keep(doc, {"median": 1.0})
    f0_bench.keep(doc, {"median": 2.0})
    on_disk = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert [r["median"] for r in on_disk["results"]] == [1.0, 2.0] and on_disk["complete"] is False


def test_a_results_file_that_another_program_holds_does_not_end_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr(f0_bench, "OUT", tmp_path)
    monkeypatch.setattr(f0_bench, "print_result", lambda result: None)
    monkeypatch.setattr(f0_bench.time, "sleep", lambda seconds: None)
    replace, refusals = Path.replace, [2]

    def held_for_a_moment(self, target):
        if refusals[0] > 0:
            refusals[0] -= 1
            raise PermissionError("held")
        return replace(self, target)

    monkeypatch.setattr(Path, "replace", held_for_a_moment)
    doc = {"file": "run.json", "results": []}
    f0_bench.keep(doc, {"median": 1.0})
    assert len(json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))["results"]) == 1

    def held_for_good(doc, patience_s=0.0):
        raise PermissionError("held")

    monkeypatch.setattr(f0_bench, "save", held_for_good)
    f0_bench.keep(doc, {"median": 2.0})
    assert len(doc["results"]) == 2, "the result stays in memory for the next save"
