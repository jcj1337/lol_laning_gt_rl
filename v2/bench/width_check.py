"""One batched decision at several network widths, in alternation, in about a minute on the GPU.

    "$LANESIM_PY" v2/bench/width_check.py

The benchmark measures one width after another, so a change of the machine between them can
pass for an effect of the width. Here the widths take turns. Each case times the whole
decision of the benchmark, and one GRU step alone. No game is played.
"""

import statistics
import subprocess
import time

import torch

import lanesim
from lanesim.rl import policy

WIDTHS, ROWS, STEPS, PASSES = (64, 96, 120, 128, 136, 192, 256), (1024, 2048), 60, 7


def timed(work, steps: int) -> float:
    """Milliseconds per step of `work`."""
    torch.cuda.synchronize()
    begun = time.perf_counter()
    for _ in range(steps):
        work()
    torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - begun) / steps


def case(width: int, rows: int, device: torch.device) -> dict:
    actor, critic = policy.Actor(width).to(device), policy.Critic(width).to(device)
    obs, mask = torch.randn(rows, lanesim.OBS_SIZE), torch.ones(rows, lanesim.MASK_SIZE, dtype=torch.uint8)
    h, no_reset = torch.zeros(rows, width, device=device), torch.zeros(1, rows, device=device)
    x = torch.randn(1, rows, width, device=device)
    generator = torch.Generator(device=device).manual_seed(0)

    def decide():
        o, m = obs.to(device)[None], mask.to(device)
        logits, _ = actor(o, h, no_reset)
        critic(o, h, no_reset)
        policy.sample(policy.head_log_probs(logits[0], m), generator).cpu()

    return {"decision": decide, "GRU step": lambda: actor.gru(x, h[None])}


def main() -> int:
    if not torch.cuda.is_available():
        print("this check needs a GPU")
        return 1
    device = torch.device("cuda")
    cases = {(rows, width): case(width, rows, device) for rows in ROWS for width in WIDTHS}
    milliseconds = {(key, name): [] for key, works in cases.items() for name in works}
    with torch.no_grad():
        for number in range(PASSES + 1):
            for key, works in cases.items():
                for name, work in works.items():
                    value = timed(work, STEPS)
                    if number:  # the first pass is the warm-up
                        milliseconds[key, name].append(value)
    for (key, name), values in sorted(milliseconds.items(), key=lambda item: (item[0][1], item[0][0])):
        print(f"{name:<9} {key[0]:>5} rows, width {key[1]:>3}: {statistics.median(values):6.3f} ms ({min(values):.3f} to {max(values):.3f})")
    print("GPU clock MHz, power W, after:", subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,power.draw", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
