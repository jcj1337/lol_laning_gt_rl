"""S0 check: the C++ and Rust batch engines give the same bytes for the same commands.

Throwaway code. Needs both extensions installed. From the repository root:
    C:/Users/light/.venvs/lanesim/Scripts/python.exe v2/spikes/compare_backends.py
"""

import numpy as np

from toy_backend import load

K = 4


def arrays(n, obs_len):
    return [np.zeros((n, 2, obs_len), np.float32), np.zeros((n, 2, obs_len), np.float32),
            np.zeros(n, np.float32), np.zeros(n, np.uint8)]


def main():
    rust, cpp = load("rust"), load("cpp")
    n, calls = 96, 400
    # A short game length, so that cuts, final observations and resets are compared too.
    a, b = rust.Batch(n, 5, 600), cpp.Batch(n, 3, 600)
    buf_a, buf_b = arrays(n, a.obs_len), arrays(n, b.obs_len)
    rng = np.random.default_rng(0)
    cuts = 0
    for call in range(calls):
        actions = rng.integers(-1, 2, (n, 2), dtype=np.int8)
        assert rust.step(a, actions, *buf_a, K) == cpp.step(b, actions, *buf_b, K) == n * K
        for name, x, y in zip(("obs", "final_obs", "reward", "done"), buf_a, buf_b):
            assert x.tobytes() == y.tobytes(), f"{name} differs at call {call}"
        cuts += int(buf_a[3].sum())
    assert cuts > n and a.total_deaths() == b.total_deaths() > 0
    print(f"identical bytes over {calls} calls of {n} games ({cuts} cuts, {a.total_deaths()} deaths), "
          f"with 5 Rust threads against 3 C++ threads")

    # The C++ boundary refuses arrays it would otherwise have to copy or misread.
    good = [np.zeros((n, 2), np.int8), *arrays(n, b.obs_len)]
    bad = {"float64 obs": (1, np.zeros((n, 2, b.obs_len), np.float64)),
           "short reward": (3, np.zeros(n - 1, np.float32)),
           "strided done": (4, np.zeros(2 * n, np.uint8)[::2])}
    for name, (slot, array) in bad.items():
        args = list(good)
        args[slot] = array
        try:
            b.step(*args, K)
        except (TypeError, ValueError) as error:
            print(f"refused {name}: {type(error).__name__}")
        else:
            raise AssertionError(f"the C++ engine accepted {name}")
    read_only = np.zeros(n, np.float32)
    read_only.setflags(write=False)
    args = list(good)
    args[3] = read_only
    try:
        b.step(*args, K)
    except (TypeError, ValueError) as error:
        print(f"refused read-only reward: {type(error).__name__}")
    else:
        raise AssertionError("the C++ engine accepted a read-only array")


if __name__ == "__main__":
    main()
