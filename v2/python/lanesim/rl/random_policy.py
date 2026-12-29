"""The uniform-random policy that respects the masks. NumPy only.

It is the floor in evaluation and the driver of the environment benchmark.
"""

import numpy as np

import lanesim

VERBS, DIRECTIONS, DISTANCES, UNITS = lanesim.HEAD_SIZES


def random_actions(mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One action per mask row, each allowed choice equally likely.

    `mask` has shape (..., MASK_SIZE). The result has shape (..., 4) and dtype int32. Where
    no unit is allowed the unit head is 0, and the mask then allows no verb that reads it.
    """
    lead = mask.shape[:-1]
    actions = np.empty((*lead, 4), dtype=np.int32)
    # The largest of independent uniform draws over the allowed choices is a uniform pick.
    actions[..., 0] = (rng.random((*lead, VERBS)) * mask[..., :VERBS]).argmax(-1)
    actions[..., 1] = rng.integers(0, DIRECTIONS, lead)
    actions[..., 2] = rng.integers(0, DISTANCES, lead)
    actions[..., 3] = (rng.random((*lead, UNITS)) * mask[..., VERBS:]).argmax(-1)
    return actions
