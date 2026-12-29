#!/usr/bin/env bash
# The acceptance script of stage F0, Checkpoint A.1 (docs/v2/roadmap.md). Run it from Git Bash:
#
#   source v2/env.sh && bash v2/tools/accept_f0.sh
#
# It first runs accept_s3.sh, which holds every check of the earlier stages. Because the
# learning interface is a library of the same build, that run already covers its C++ tests
# in every preset (test_env.cpp everywhere, test_vec_env.cpp natively) and its Python tests
# (tests/test_vec_env.py, tests/test_rl.py). This script then adds what accept_s3.sh does
# not reach: the lint of v2/engine/env, the start books of the pilots at smoke size, a
# two-iteration training run from a book with a resume that must continue its games, the
# trainer's two refusals, an evaluation with the baselines, and the benchmark program at
# smoke size.
#
# Nothing here is a benchmark or a training run in the sense of docs/v2/learning_interface.md
# section 9: the sizes are a few games for a few seconds, on the CPU. Their numbers prove
# that the programs run and say nothing about speed or learning.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${LANESIM_BUILD_ROOT:?source v2/env.sh first}"

step() { printf '\n=== %s\n' "$*"; }

# `--interface` runs only what follows, when the checks of the engine have just passed.
[ "${1:-}" = "--interface" ] || bash tools/accept_s3.sh

step "lint: the learning interface"
clang-tidy --quiet -p "$LANESIM_BUILD_ROOT/clang-release" engine/env/*.cpp
echo "clean"

smoke="$LANESIM_BUILD_ROOT/f0-smoke"
rm -rf "$smoke" && mkdir -p "$smoke"

step "start books of pilots P1a and P1b, smoke size"
"$LANESIM_PY" studies/f0_pilots/build_books.py --smoke --out "$smoke/books" | tail -10
test -s "$smoke/books/p1a_one_training.book" && test -s "$smoke/books/p1b_held_out_final.book" \
  || { echo "FAILED: the start books were not written"; exit 1; }

step "start books of the self-play run, smoke size, each held-out start beside its mirror image"
"$LANESIM_PY" studies/f0_selfplay/build_books.py --smoke --out "$smoke/books_c" | tail -4

step "trainer: two tiny iterations on the CPU from a start book, and a resume to four that continues the games"
train_args=(--ruleset data/ruleset.toml --games 8 --rollout 16 --episode-ticks 600 --width 32 --device cpu --seed 0
  --start-book "$smoke/books/p1b_training.book" --eval-every 2 --eval-book "$smoke/books/p1b_held_out_stopping.book")
"$LANESIM_PY" -m lanesim.rl.train "${train_args[@]}" --iterations 2 --out "$smoke/train" | tail -3
"$LANESIM_PY" -m lanesim.rl.train --resume "$smoke/train" --iterations 4 | tail -3
"$LANESIM_PY" -m lanesim.rl.train "${train_args[@]}" --iterations 4 --out "$smoke/unbroken" | tail -1
test "$(wc -l < "$smoke/train/metrics.jsonl")" = 4 || { echo "FAILED: the trainer did not write four lines of metrics"; exit 1; }
test "$(wc -l < "$smoke/train/evaluation.jsonl")" = 2 || { echo "FAILED: the trainer did not write two evaluations"; exit 1; }
# The resumed run must be the unbroken run: the same games at the same age, and the same parameters.
"$LANESIM_PY" tools/same_run.py "$smoke/train" "$smoke/unbroken"

step "decision experiment: a branch repeats, forcing a champion changes nothing by itself, scripts play the mirror image alike"
"$LANESIM_PY" studies/f0_decisions/rollout.py --check

step "evaluation: the checkpoint and the baselines on a held-out book, timed and untimed controllers"
"$LANESIM_PY" -m lanesim.rl.evaluate --checkpoint "$smoke/train/checkpoint.pt" --ruleset data/ruleset.toml \
  --book "$smoke/books/p1b_held_out_final.book" --mirror-book "$smoke/books/p1b_held_out_final_mirror.book" \
  --controllers STILL LAST_HITTER --device cpu --out "$smoke/evaluation.json" | tail -11
"$LANESIM_PY" -m lanesim.rl.evaluate --ruleset data/ruleset.toml --book "$smoke/books/p1a_one_held_out_final.book" \
  --episode-ticks 150 --controllers STILL --timing untimed --device cpu --out "$smoke/baselines.json" | tail -4

step "trainer: a new run into the folder of an earlier run is refused"
if "$LANESIM_PY" -m lanesim.rl.train "${train_args[@]}" --iterations 2 --out "$smoke/train" >/dev/null 2>&1; then
  echo "FAILED: the trainer started a new run in a folder that holds one"; exit 1
fi
test "$(wc -l < "$smoke/train/metrics.jsonl")" = 4 || { echo "FAILED: the refused run changed the metrics of the earlier one"; exit 1; }
echo "refused"

step "trainer: a run above 200,000 agent transitions is refused without the owner's flag"
if "$LANESIM_PY" -m lanesim.rl.train --ruleset data/ruleset.toml --games 64 --rollout 64 --iterations 100 --device cpu \
  --out "$smoke/refused" >/dev/null 2>&1; then
  echo "FAILED: the trainer started a long run without --confirm-long-run"; exit 1
fi
echo "refused"

step "benchmark program, smoke size (numbers are not representative)"
"$LANESIM_PY" bench/f0_bench.py all --smoke --device cpu | tail -12

printf '\nF0 CHECKPOINT A.1 ACCEPTANCE PASSED\n'
