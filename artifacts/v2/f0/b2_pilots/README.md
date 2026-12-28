# Records of F0 Checkpoint B2, 2026-12-28

The reading is in `docs/v2/f0_pilots.md`, section 10.9 for the first round and 10.10 for the second.

| File | What it is |
|---|---|
| `p1a/evaluation.jsonl`, `p1a/metrics.jsonl` | The run of pilot P1a: its learning curve and its training metrics |
| `p1a_learning_curve.svg` | Drawn from the first by `v2/studies/f0_pilots/learning_curves.py` |
| `p1a_behaviour.txt` | Output of `p1a_behaviour.py` on the run's saved actors |
| `p1a_cut_value.txt` | Output of `p1a_cut_value.py`, the diagnosis in two arms |
| `p1a_terminal/`, `p1a_terminal_learning_curve.svg`, `p1a_terminal_behaviour.txt` | P1a repeated with its time limit as a real end |
| `p1b/`, `p1b_learning_curve.svg` | The run of pilot P1b |
| `p1b_agent_and_baselines.txt` | P1b's final agent and the scripts over 12 seeds of the phases: `p1b_baselines.py --book held_out_stopping --threads 4 --run runs/v2/f0_b2/p1b` |
| `p1b_attack_timing.txt` | `attack_timing.py --run runs/v2/f0_b2/p1b --example 0 --history` |
| `p1c_baselines.txt` | The pass line of P1c: `p1b_baselines.py --pilot p1c --book held_out_stopping --seeds 8 --threads 4` |
| `p1c_transfer.txt` | P1b's agent on the whole lane: `p1c_transfer.py --run runs/v2/f0_b2/p1b` |

The checkpoints and the actors stay outside git, in `runs/v2/f0_b2`. The commands, from the repository root with
`B=runs/v2/f0_pilots/books`:

```bash
"$LANESIM_PY" -m lanesim.rl.train --out runs/v2/f0_b2/p1a --confirm-long-run --device cuda --seed 0 --threads 4 \
  --games 256 --rollout 64 --width 128 --iterations 183 --episode-ticks 150 --controller-share 1 --controllers STILL \
  --start-book $B/p1a_two_training.book --eval-every 8 --eval-book $B/p1a_two_held_out_stopping.book \
  --pass-score gold_share --pass-line 0.95 --pause-on-plateau --max-minutes 5
# The repeat is the same command with --out runs/v2/f0_b2/p1a_terminal --time-limit-is-terminal.
"$LANESIM_PY" -m lanesim.rl.train --out runs/v2/f0_b2/p1b --confirm-long-run --device cuda --seed 0 --threads 4 \
  --games 1024 --rollout 128 --width 128 --iterations 763 --checkpoint-every 38 --episode-ticks 1200 \
  --controller-share 1 --controllers STILL --start-book $B/p1b_training.book --eval-every 19 \
  --eval-book $B/p1b_held_out_stopping.book --pass-score creep_score --pass-line 4.45 --pause-on-plateau --max-minutes 30
```
