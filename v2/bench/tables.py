"""Markdown tables from benchmark records, so that no number in a document is copied by hand.

    python v2/bench/tables.py artifacts/v2/f0/b1_benchmark/everyday_*.json

Give it the files of one profile. Each table states the median with the range of its repeats
and marks a flagged measurement with C (contended) or T (thermal). NumPy, PyTorch and the
engine are not needed.
"""

import json
import sys
from pathlib import Path

BUDGET_MINUTES = (5, 15, 30, 60, 120)


def mark(result: dict) -> str:
    flags = result["flags"]
    return "".join(letter for letter, name in (("C", "contended"), ("T", "thermal")) if flags[name]) or "-"


def thousands(value: float) -> str:
    return f"{value:,.0f}"


def with_range(result: dict) -> str:
    return f"{thousands(result['median'])} ({thousands(result['min'])} to {thousands(result['max'])})"


def millions(value: float) -> str:
    return f"{value / 1e6:,.1f} M"


def table(head: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


def interface(results: list[dict]) -> str:
    rows = []
    for r in results:
        detail = r["interface"]
        whole, ticks = detail["overhead_of_the_whole_interface"], detail["simulation_ticks_per_s"]
        rows.append([r["params"]["matchup"], thousands(ticks["engine"]), thousands(ticks["environment"]),
                     f"{r['median']:.3f} ({r['min']:.3f} to {r['max']:.3f})", f"{whole['median']:.2f} ({whole['min']:.2f} to {whole['max']:.2f})", mark(r)])
    return table(["Kind of game", "Engine alone, ticks/s", "Environment, ticks/s", "Observe and mask / engine (B2)", "Whole interface / engine", "Flags"], rows)


def env(results: list[dict]) -> str:
    rows = []
    for r in results:
        steps = r["median"] / r["params"]["decision_interval"]
        scaling = r.get("scaling")
        rows.append([str(r["params"]["games"]), str(r["params"]["threads"]), with_range(r), thousands(steps),
                     f"{scaling['speed_up_against_one_thread']:.2f}" if scaling else "", f"{100 * scaling['efficiency']:.0f}%" if scaling else "", mark(r)])
    return table(["Games", "Threads", "Simulation ticks/s", "Environment steps/s", "Speed-up", "Per thread", "Flags"], rows)


def inference(results: list[dict]) -> str:
    rows = [[r["params"]["device"].split(":")[0], str(r["params"]["width"]), str(r["params"]["rows"]), f"{1000 * r['seconds_per_batch']:.2f}", with_range(r), mark(r)] for r in results]
    return table(["Device", "Width", "Rows", "ms per batch", "Agent transitions/s", "Flags"], rows)


def train(results: list[dict]) -> str:
    rows = []
    for r in results:
        p, share, during = r["params"], r["wall_share"], r["machine"]["during"]
        rows.append([r["benchmark"], p["start_book"] or "0:00", f"{p['episode_ticks'] / 30:.0f} s", str(p["games"]), str(p["width"]), with_range(r),
                     f"{100 * share['environment']:.0f} / {100 * share['inference']:.0f} / {100 * share['update']:.0f}",
                     f"{during['gpu_utilization_percent_mean']:.0f}%", f"{r['peak_gpu_memory_gb']:.2f}", mark(r)])
    return table(["Run", "Starts", "Episode", "Games", "Width", "Agent transitions/s", "Environment / inference / update, %", "GPU busy", "GPU GB", "Flags"], rows)


def budgets(results: list[dict]) -> str:
    rows = [[r["benchmark"], r["params"]["start_book"] or "0:00", str(r["params"]["games"]), str(r["params"]["width"])]
            + [millions(r["median"] * 60 * count) for count in BUDGET_MINUTES] for r in results]
    return table(["Run", "Starts", "Games", "Width"] + [f"{count} min" for count in BUDGET_MINUTES], rows)


def machine_states(results: list[dict]) -> str:
    def span(read, form):
        values = [value for value in map(read, results) if value is not None]
        return f"{min(values):{form}} to {max(values):{form}}" if values else "unknown"

    during = lambda name: lambda r: r["machine"]["during"].get(name)  # noqa: E731
    rows = [["CPU used by other programs during a measurement, %", span(during("other_cpu_utilization_percent_mean"), ".0f")],
            ["Lowest CPU clock, share of nominal", span(during("cpu_frequency_share_min"), ".2f")],
            ["Free memory, lowest, GB", span(during("available_ram_gb_min"), ".1f")],
            ["GPU temperature, highest, C", span(during("gpu_temperature_c_max"), ".0f")],
            ["GPU power, mean, W", span(during("gpu_power_w_mean"), ".0f")],
            ["Spread of the repeats, %", span(lambda r: 100 * r["spread"], ".1f")]]
    return table(["Over all measurements", "Range"], rows)


def main(paths: list[str]) -> int:
    docs = [json.loads(Path(path).read_text(encoding="utf-8")) for path in paths]
    if not docs or len({doc["profile"] for doc in docs}) != 1:
        print("give the records of one profile", file=sys.stderr)
        return 2
    results = [result for doc in docs for result in doc["results"]]
    trained = [r for r in results if r["benchmark"] in ("train", "soak")]
    print(f"Profile {docs[0]['profile']}. Commits: {', '.join(sorted({doc['git_commit'][:8] for doc in docs}))}. "
          f"{len(results)} measurements, {sum(not r['work_ran'] for r in results)} with a failed check.\n")
    for name, make in (("interface", interface), ("env", env), ("inference", inference)):
        chosen = [r for r in results if r["benchmark"] == name]
        if chosen:
            print(f"### {name}\n\n{make(chosen)}\n")
    if trained:
        print(f"### train\n\n{train(trained)}\n\n### budgets, training alone\n\n{budgets(trained)}\n")
    print(f"### machine\n\n{machine_states(results)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
