"""Pick the toy engine extension for the S0 spikes: the Rust build or the C++ build.

Both expose the same Batch class. They differ in how arrays cross the boundary: the Rust
spike takes raw addresses, the C++ spike takes the NumPy arrays and checks them.
"""

from types import SimpleNamespace


def load(backend):
    if backend == "cpp":
        import lanesim_spike_cpp as module

        def step(batch, actions, obs, final_obs, reward, done, k):
            return batch.step(actions, obs, final_obs, reward, done, k)
    else:
        import lanesim_spike as module

        def step(batch, actions, obs, final_obs, reward, done, k):
            return batch.step(actions.ctypes.data, obs.ctypes.data, final_obs.ctypes.data,
                              reward.ctypes.data, done.ctypes.data, k)

    return SimpleNamespace(Batch=module.Batch, step=step)
