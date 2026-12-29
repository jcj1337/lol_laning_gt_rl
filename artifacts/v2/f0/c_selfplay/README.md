# Records of F0 Checkpoint C, 2026-12-28

The reading is in `docs/v2/f0_selfplay.md`. All scripts are in `v2/studies/f0_selfplay/`.

| File | What it is |
|---|---|
| `readiness_candidate_rules.txt`, `candidate_rules.patch` | The mechanical review with two tower rules that the owner declined, and the patch that held them |
| `step0_panel.*` | The P1b agent, the untrained and the random policy against the four timed controllers, before any training |
| `run1/`, `run1_learning_curve.svg` | The run from scratch, paused by hand at iteration 178 |
| `exposure_run1.*`, `attacks_run1.jsonl`, `first_signal.jsonl` | Its diagnosis: `exposure.py`, `attacks.py`, `first_signal.py`. In the last one HP is in hundredths. |
| `run2/`, `run2_learning_curve.svg`, `run2_command.sh` | The run from the P1b agent, stopped by criterion C1 at iteration 261 |
| `panel_*.json`, `versus_*.json` | The final agent, the agent at iteration 174 and the P1b agent against the controllers, and head to head |
| `behaviour_*.json` | `behaviour.py`, one file per player and opponent. `sampled` means actions drawn as in training. |
| `branches.txt` | `branches.py` for the final agent and the P1b agent |
| `deaths_by_age_of_running_games.txt` | Deaths and kills in the games that each run's last checkpoint holds, by their age |
| `replays/` | Games for the viewer |
| `decision_log.tsv` | What was decided during the work and why |

Checkpoints, actors and start books stay outside git, in `runs/v2/f0_selfplay`.

Run 1, from the repository root with `B=runs/v2/f0_selfplay/books`:

```bash
"$LANESIM_PY" -m lanesim.rl.train --out runs/v2/f0_selfplay/seed0 --seed 0 --device cuda --iterations 1000 --checkpoint-every 87 \
  --games 1024 --rollout 128 --width 128 --threads 4 --episode-ticks 18000 --start-book $B/c_training.book \
  --controller-share 0.25 --controllers LAST_HITTER PUSHER --controllers-timed --eval-every 87 \
  --eval-book $B/c_held_out_stopping.book --eval-controllers STILL PASSIVE LAST_HITTER PUSHER --pass-score lead_low --pass-line 1 \
  --plateau-gain 50 --pause-on-plateau --max-minutes 34 --confirm-long-run
```
