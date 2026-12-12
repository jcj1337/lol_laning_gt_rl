"""S0 batching spike: step many toy games from Python with no Python loop over games.

Throwaway code. Build an extension first. The C++ one, from v2/spikes/cpp:
    cmake --build --preset clang-release && cmake --install "$LANESIM_BUILD_ROOT/clang-release" --prefix "$LANESIM_SITE"
The Rust one, from v2/spikes/rust/crates/toy-py:
    maturin develop --release
Then, from the repository root:
    C:/Users/light/.venvs/lanesim/Scripts/python.exe v2/spikes/batch_spike.py --backend cpp
"""

import argparse

import json
import statistics
import time
from pathlib import Path

import numpy as np

from toy_backend import load

K = 4  # ticks per decision
lanesim_spike = None  # the chosen extension module, set in main


def arrays(n, obs_len):
    return (np.zeros((n, 2, obs_len), np.float32), np.zeros((n, 2, obs_len), np.float32),
            np.zeros(n, np.float32), np.zeros(n, np.uint8))


def step(batch, actions, obs, final_obs, reward, done):
    return lanesim_spike.step(batch, actions, obs, final_obs, reward, done, K)


def check_behaviour():
    """The work is real: actions change the game, and a cut returns both observations."""
    n = 64
    a, b = lanesim_spike.Batch(n, 4, 50), lanesim_spike.Batch(n, 4, 50)
    buf_a, buf_b = arrays(n, a.obs_len), arrays(n, b.obs_len)
    up, down = np.ones((n, 2), np.int8), -np.ones((n, 2), np.int8)
    fresh = arrays(1, a.obs_len)
    step(lanesim_spike.Batch(1, 1, 10**9), np.zeros((1, 2), np.int8), *fresh)
    cuts = 0
    for _ in range(40):
        ticks = step(a, up, *buf_a)
        step(b, down, *buf_b)
        assert ticks == n * K
        for g in np.flatnonzero(buf_a[3]):
            cuts += 1
            assert not np.array_equal(buf_a[1][g], buf_a[0][g]), "final observation equals the reset observation"
            assert np.abs(buf_a[1][g]).sum() > 0
    assert cuts >= n, f"expected every game to be cut at least once, saw {cuts}"
    assert not np.array_equal(buf_a[0], buf_b[0]), "actions had no effect on the observations"
    assert np.isfinite(buf_a[0]).all()
    return cuts


def measure(n, threads, calls=300, runs=5):
    rng = np.random.default_rng(0)
    pool = [rng.integers(-1, 2, (n, 2), dtype=np.int8) for _ in range(16)]
    rates, deaths = [], 0
    for r in range(runs + 1):
        batch = lanesim_spike.Batch(n, threads, 8100 * K)
        obs, final_obs, reward, done = arrays(n, batch.obs_len)
        checksum = 0.0
        t0 = time.perf_counter()
        ticks = 0
        for i in range(calls):
            ticks += step(batch, pool[i % 16], obs, final_obs, reward, done)
            checksum += float(obs[0, 0, 0])
        dt = time.perf_counter() - t0
        assert ticks == n * K * calls and np.isfinite(checksum)
        deaths = batch.total_deaths()
        assert deaths > 0, "the games never fought"
        if r > 0:
            rates.append(ticks / dt)
    med = statistics.median(rates)
    return {"games": n, "threads": threads, "ticks_per_s": med, "ticks_min": min(rates), "ticks_max": max(rates),
            "agent_decisions_per_s": med / K * 2, "ms_per_call": 1000 * n * K / med, "deaths": deaths}


def main():
    global lanesim_spike
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["rust", "cpp"], default="rust")
    args = ap.parse_args()
    lanesim_spike = load(args.backend)
    cuts = check_behaviour()
    print(f"behaviour checks passed ({cuts} cuts returned a final observation)")
    rows = []
    for n, threads in [(256, 1), (256, 5), (1024, 5), (1024, 6), (1024, 12), (4096, 5)]:
        row = measure(n, threads)
        rows.append(row)
        print(f'{row["games"]:>5} games, {row["threads"]:>2} threads: {row["ticks_per_s"]:>10,.0f} ticks/s '
              f'(range {row["ticks_min"]:,.0f} to {row["ticks_max"]:,.0f})  '
              f'{row["agent_decisions_per_s"]:>9,.0f} agent decisions/s  {row["ms_per_call"]:.2f} ms per call', flush=True)
    out = Path("runs/v2/spikes/batch_spike_cpp.json" if args.backend == "cpp" else "runs/v2/spikes/batch_spike.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"k": K, "backend": args.backend, "rows": rows}, indent=1), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
