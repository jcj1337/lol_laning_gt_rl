#!/usr/bin/env bash
# The acceptance script of stage F0, Checkpoint A (docs/v2/roadmap.md). Run it from Git Bash:
#
#   source v2/env.sh && bash v2/tools/accept_f0.sh
#
# It first runs accept_s3.sh, which holds every check of the earlier stages. Because the
# learning interface is a library of the same build, that run already covers its C++ tests
# in every preset (test_env.cpp everywhere, test_vec_env.cpp natively) and its Python tests
# (tests/test_vec_env.py, tests/test_rl.py). This script then adds what accept_s3.sh does
# not reach: the lint of v2/engine/env, a two-iteration training run with a resume and an
# evaluation, and the benchmark program at smoke size.
#
# Nothing here is a benchmark or a training run in the sense of docs/v2/learning_interface.md
# section 9: the sizes are a few games for a few seconds, on the CPU. Their numbers prove
# that the programs run and say nothing about speed or learning.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${LANESIM_BUILD_ROOT:?source v2/env.sh first}"

step() { printf '\n=== %s\n' "$*"; }

bash tools/accept_s3.sh

step "lint: the learning interface"
clang-tidy --quiet -p "$LANESIM_BUILD_ROOT/clang-release" engine/env/*.cpp
echo "clean"

smoke="$LANESIM_BUILD_ROOT/f0-smoke"
rm -rf "$smoke" && mkdir -p "$smoke"

step "trainer: two tiny iterations on the CPU, a resume to four, and an evaluation"
"$LANESIM_PY" -m lanesim.rl.train --ruleset data/ruleset.toml --games 8 --rollout 16 --iterations 2 --episode-ticks 600 \
  --width 32 --device cpu --seed 0 --out "$smoke/train" | tail -2
"$LANESIM_PY" -m lanesim.rl.train --resume "$smoke/train" --iterations 4 | tail -2
test "$(wc -l < "$smoke/train/metrics.jsonl")" = 4 || { echo "FAILED: the trainer did not write four lines of metrics"; exit 1; }
"$LANESIM_PY" -m lanesim.rl.evaluate --checkpoint "$smoke/train/checkpoint.pt" --ruleset data/ruleset.toml --games 4 \
  --episode-ticks 600 --device cpu --out "$smoke/evaluation.json" | tail -6

step "trainer: a run above 200,000 agent transitions is refused without the owner's flag"
if "$LANESIM_PY" -m lanesim.rl.train --ruleset data/ruleset.toml --games 64 --rollout 64 --iterations 100 --device cpu \
  --out "$smoke/refused" >/dev/null 2>&1; then
  echo "FAILED: the trainer started a long run without --confirm-long-run"; exit 1
fi
echo "refused"

step "benchmark program, smoke size (numbers are not representative)"
"$LANESIM_PY" bench/f0_bench.py all --smoke --device cpu | tail -12

printf '\nF0 CHECKPOINT A ACCEPTANCE PASSED\n'
