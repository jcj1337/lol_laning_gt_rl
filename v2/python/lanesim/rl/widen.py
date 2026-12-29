"""Carries a trained actor over to a later, wider interface.

    python -m lanesim.rl.widen --from f0 --actor runs/.../000261.pt --out widened.pt

A stage adds columns at the end of a section, sections at the end of the observation and
verbs after the last verb. The weights of what the actor knew are copied to their new
places. The weights of a new input are zero, so the actor at first behaves as it did. A new
verb gets the same fixed logit in every state, so that it is tried from time to time.
"""

import argparse

import torch

import lanesim

# The interfaces that trained actors were saved under: (rows, width) of each section in order, and the number of verbs.
LAYOUTS = {
    "f0": ({"clock": (1, 2), "private": (1, 12), "self": (1, 7), "enemy_champion": (1, 12), "towers": (4, 6),
            "ally_minions": (16, 10), "enemy_minions": (16, 10), "projectiles": (12, 9)}, 5),
    "f1": ({"clock": (1, 2), "private": (1, 17), "self": (1, 7), "enemy_champion": (1, 14), "towers": (4, 6),
            "ally_minions": (16, 10), "enemy_minions": (16, 10), "projectiles": (12, 9), "areas": (2, 4)}, 7),
}


def places_of(sections: dict[str, tuple[int, int]]) -> list[int]:
    """For each input of the old observation, its index in the present one."""
    now = {name: (start, rows, width) for name, start, rows, width, _ in lanesim.obs_sections()}
    places = []
    for name, (rows, width) in sections.items():
        start, rows_now, width_now = now[name]
        if rows_now != rows or width_now < width:
            raise ValueError(f"the section {name} has not only grown at its end")
        places += [start + row * width_now + column for row in range(rows) for column in range(width)]
    return places


def widen(weights: dict[str, torch.Tensor], layout: str, new_verb_logit: float) -> dict[str, torch.Tensor]:
    sections, verbs = LAYOUTS[layout]
    places = places_of(sections)
    encoder, heads, bias = weights["encoder.weight"], weights["heads.weight"], weights["heads.bias"]
    if encoder.shape[1] != len(places):
        raise ValueError(f"the actor reads {encoder.shape[1]} inputs, and the interface {layout} has {len(places)}")
    out = dict(weights)
    out["encoder.weight"] = torch.zeros(encoder.shape[0], lanesim.OBS_SIZE)
    out["encoder.weight"][:, places] = encoder.cpu()
    added = lanesim.HEAD_SIZES[0] - verbs
    out["heads.weight"] = torch.cat([heads[:verbs].cpu(), torch.zeros(added, heads.shape[1]), heads[verbs:].cpu()])
    out["heads.bias"] = torch.cat([bias[:verbs].cpu(), torch.full((added,), new_verb_logit), bias[verbs:].cpu()])
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from", dest="layout", choices=LAYOUTS, required=True)
    parser.add_argument("--actor", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--new-verb-logit", type=float, default=0.0)
    args = parser.parse_args()
    torch.save(widen(torch.load(args.actor, map_location="cpu", weights_only=True), args.layout, args.new_verb_logit), args.out)
    print(f"written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
