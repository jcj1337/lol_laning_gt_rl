"""The scripted players of the F1.5 study (docs/v2/f1_5_economy.md section 3): the player of F1, which now shops.

It buys Doran's Ring, then Luden's Echo part by part, then boots and a rod: the list of
`bots::shop` in v2/engine/bots. A second version also walks home when it can finish an item.
"""

import sys
from pathlib import Path

import numpy as np

import lanesim

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / folder) for folder in ("f1_orb", "f0_decisions", "f0_pilots")]
from laner import Casting, Laner  # noqa: E402
from scripts import SECTION, VALUES, Script, View, order  # noqa: E402

BUY = int(lanesim.Verb.BUY_FIRST)
ITEM = {key: index for index, key in enumerate(lanesim.ITEM_KEYS)}
COST = {key: VALUES[f"item.{key}.cost"] / 100.0 for key in ITEM}
TOME, SAPPHIRE, RING, CHAPTER, LUDENS, BOOTS, ROD = (ITEM[key] for key in ("amplifying_tome", "sapphire_crystal", "dorans_ring", "lost_chapter", "ludens_echo", "boots", "needlessly_large_rod"))
ARMS = ("none", "shop", "trips")


def purse(v: View) -> np.ndarray:
    return v.obs[:, SECTION["inventory"]][:, 0] * 1000.0


def owned(v: View) -> np.ndarray:
    return v.obs[:, SECTION["inventory"]][:, 1:]


def shop(v: View, actions: np.ndarray) -> np.ndarray:
    """Replaces an action by the next purchase, when there is one. The order the champion carries out goes on."""
    can, has = v.mask[:, BUY:BUY + len(ITEM)] > 0, owned(v) > 0
    if not can.any():
        return actions
    building = ~has[:, LUDENS]
    chapter = building & ~has[:, CHAPTER]
    # In the order of preference. A part is bought only while the whole is out of reach, because the wholes stand first.
    wants = np.stack([~has[:, RING], building, chapter, chapter & ~has[:, TOME], chapter & ~has[:, SAPPHIRE], building & has[:, CHAPTER] & ~has[:, TOME],
                      ~building & ~has[:, BOOTS], ~building & has[:, BOOTS] & ~has[:, ROD]], axis=1)
    buys = np.array([RING, LUDENS, CHAPTER, TOME, SAPPHIRE, TOME, BOOTS, ROD])
    wants &= can[:, buys]
    return np.where(wants.any(1)[:, None], order(len(v.x), BUY + buys[wants.argmax(1)]), actions).astype(np.int32)


def finishes_an_item(v: View) -> np.ndarray:
    """Whether the purse pays for Lost Chapter, or for Luden's Echo once the chapter is owned, with the parts in the bag taken off."""
    has = owned(v)
    parts = np.minimum(has[:, TOME], 1) * COST["amplifying_tome"]
    chapter = COST["lost_chapter"] - parts - np.minimum(has[:, SAPPHIRE], 1) * COST["sapphire_crystal"]
    ludens = COST["ludens_echo"] - COST["lost_chapter"] - parts
    price = np.where(has[:, LUDENS] > 0, np.inf, np.where(has[:, CHAPTER] > 0, ludens, chapter))
    return purse(v) >= price - 0.01


class Shopper(Laner):
    """The player of F1 with the mixed rule for the Orb. `arm` says whether it shops, and whether it goes home for an item."""

    def __init__(self, rows: int, arm: str):
        super().__init__(rows, "mixed")
        self.arm = arm

    def act(self, obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
        v = View(obs, mask)
        if self.arm == "trips":
            self.home.leaving |= v.alive & finishes_an_item(v) & ~self.home.healing & ~at_home(v)
        out = super().act(obs, mask)
        return out if self.arm == "none" else shop(v, out)


def at_home(v: View) -> np.ndarray:
    return v.x < 850.0 - VALUES["lane.fountain_x"]


class Shopping(Casting):
    """An alternative of the window with the mixed rule for the Orb, which also shops when it is at home."""

    def __init__(self, script: Script, arm: str):
        super().__init__(script, "mixed")
        self.arm = arm

    def act(self, step: int, v: View) -> np.ndarray:
        out = super().act(step, v)
        return out if self.arm == "none" else shop(v, out)
