# Records of F0 Checkpoint D, 2026-12-28

The method and the reading are in `docs/v2/f0_decisions.md`. All scripts are in `v2/studies/f0_decisions/`.

| File | What it is |
|---|---|
| `values.json` | One row per situation and policy: the mean difference between two branches and half its 95% interval, every 20 s. `A-B`, `own-A` and `own-B`. Quantities are leads of the side that decides, except `front`, `own_hp` and `in_reach`. |
| `values.txt` | The printed tables, with the call of every cell and the comparisons chosen afterwards |
| `values.svg` | The figure of the report |
| `script_against_agents.txt` | The last-hitting script against each greedy agent for 300 s |
| `replays/` | Branches for the viewer, each the median game of 16 |

The readings of every game (`runs/v2/f0_decisions/*.npz`, 34 MB) stay outside git. The commands of section 15 of the report rebuild them.
