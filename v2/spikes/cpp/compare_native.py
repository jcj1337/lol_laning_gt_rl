"""S0: run the Rust and C++ toy benchmarks in alternation and summarize them.

Each benchmark program already times 5 runs per thread count. This script runs the
programs in rounds (A, B, C, A, B, C, ...) so that drift in the machine's load falls on
every side, then reports the median and range of the per-program medians.

From the repository root, after `source v2/spikes/cpp/env.sh` and building:
    $LANESIM_PY v2/spikes/cpp/compare_native.py
"""

import argparse
import json
import os
import re
import statistics
import subprocess
from pathlib import Path

LINE = re.compile(r"^(single core|\d+ threads): (\d+) ticks/s.*?(?:deaths per run (\d+), digest byte (\d+))?$")


def run(path):
    text = subprocess.run([path], capture_output=True, text=True, check=True).stdout
    rates, work = {}, None
    for line in text.splitlines():
        m = LINE.match(line.strip())
        if not m:
            continue
        threads = 1 if m.group(1) == "single core" else int(m.group(1).split()[0])
        rates[threads] = int(m.group(2))
        if m.group(3):
            work = (int(m.group(3)), int(m.group(4)))
    assert set(rates) == {1, 5, 6, 12} and work, f"unexpected output from {path}:\n{text}"
    return rates, work


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--out", default="runs/v2/spikes/native_compare.json")
    args = ap.parse_args()
    build = Path(os.environ["LANESIM_BUILD_ROOT"])
    sides = {
        "rust": Path("C:/Users/light/.cache/lanesim-target/release/toy-bench.exe"),
        "cpp clang": build / "clang-release/toy_bench.exe",
        "cpp msvc": build / "msvc-release/Release/toy_bench.exe",
        "cpp clang hardened": build / "clang-hardened/toy_bench.exe",
    }
    samples = {name: {1: [], 5: [], 6: [], 12: []} for name in sides}
    works = set()
    for r in range(args.rounds):
        for name, path in sides.items():
            rates, work = run(path)
            works.add(work)
            for threads, rate in rates.items():
                samples[name][threads].append(rate)
            print(f"round {r + 1} {name:>18}: " + "  ".join(f"{t}t {v:>9,}" for t, v in rates.items()), flush=True)
    assert len(works) == 1, f"the sides did different work: {works}"
    rows = []
    for name in sides:
        for threads, values in samples[name].items():
            rows.append({"side": name, "threads": threads, "ticks_per_s_median": statistics.median(values),
                         "ticks_min": min(values), "ticks_max": max(values), "program_runs": len(values)})
    print()
    for row in rows:
        print(f'{row["side"]:>18} {row["threads"]:>2} threads: {row["ticks_per_s_median"]:>11,.0f} ticks/s '
              f'(range {row["ticks_min"]:,} to {row["ticks_max"]:,})')
    deaths, digest_byte = works.pop()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"rounds": args.rounds, "ticks_per_run": 300000, "runs_inside_each_program": 5,
                               "deaths_per_run": deaths, "digest_byte": digest_byte, "rows": rows}, indent=1),
                   encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
