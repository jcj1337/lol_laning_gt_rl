# Records of F0 Checkpoint B2, 2026-12-28

The reading is in `docs/v2/f0_pilots.md` section 10.9.

| File | What it is |
|---|---|
| `p1a/evaluation.jsonl`, `p1a/metrics.jsonl` | The run of pilot P1a: its learning curve and its training metrics |
| `p1a_learning_curve.svg` | Drawn from the first by `v2/studies/f0_pilots/learning_curves.py` |
| `p1a_behaviour.txt` | Output of `p1a_behaviour.py` on the run's saved actors |
| `p1a_cut_value.txt` | Output of `p1a_cut_value.py`, the diagnosis in two arms |

The checkpoint and the actors stay outside git, in `runs/v2/f0_b2/p1a`. The command, from the repository root with
`B=runs/v2/f0_pilots/books`:

```bash
"$LANESIM_PY" -m lanesim.rl.train --out runs/v2/f0_b2/p1a --confirm-long-run --device cuda --seed 0 --threads 4 \
  --games 256 --rollout 64 --width 128 --iterations 183 --episode-ticks 150 --controller-share 1 --controllers STILL \
  --start-book $B/p1a_two_training.book --eval-every 8 --eval-book $B/p1a_two_held_out_stopping.book \
  --pass-score gold_share --pass-line 0.95 --pause-on-plateau --max-minutes 5
```
