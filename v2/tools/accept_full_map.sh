#!/usr/bin/env bash
# The acceptance script of the full map (docs/v2/full_map.md). Run it from Git Bash:
#
#   source v2/env.sh && bash v2/tools/accept_full_map.sh
#
# It first runs accept_f0.sh, which builds every preset of this machine, runs all C++ and
# Python tests in them, the tests of the full map included, and repeats every check of the
# lane. `--map` leaves that out and runs only what follows, when those checks have just passed.
#
# Then come the checks that only the full map has. A program that measures, such as
# lanesim_rift_bench, is not among them, because a timing is not a pass or a fail.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${LANESIM_BUILD_ROOT:?source v2/env.sh first}"

step() { printf '\n=== %s\n' "$*"; }

[ "${1:-}" = "--map" ] || bash tools/accept_f0.sh

step "lint: the full map, its environment, its scripts and its bindings"
ls engine/rift/*.cpp engine/env/rift_*.cpp engine/bots/rift_*.cpp apps/rift_*.cpp bindings/python/rift_module.cpp \
  | xargs -P 5 -n 3 clang-tidy --quiet -p "$LANESIM_BUILD_ROOT/clang-release"
echo "clean"

step "the generated header holds what the rules file says"
"$LANESIM_PY" tools/gen_rift_values.py --check

cross="$LANESIM_BUILD_ROOT/cross-build/rift"
rm -rf "$cross" && mkdir -p "$cross"
clang_tool="$LANESIM_BUILD_ROOT/clang-release/lanesim_rift.exe"
msvc_tool="$LANESIM_BUILD_ROOT/msvc-release/Release/lanesim_rift.exe"

step "replays: Clang and the Microsoft compiler play a game of twenty minutes alike, byte for byte"
"$clang_tool" play data 1 20 "$cross/clang.rift" | tail -2
"$msvc_tool" play data 1 20 "$cross/msvc.rift" | tail -2
cmp "$cross/clang.rift" "$cross/msvc.rift"

step "replays: each native build and the browser module verify them"
"$clang_tool" verify "$cross"/*.rift
"$msvc_tool" verify "$cross"/*.rift
node bindings/wasm/check.mjs "$LANESIM_BUILD_ROOT/wasm-release/bindings/wasm/lanesim.wasm" data/ruleset.toml rift "$cross"

step "distances, waves, objectives and two hours of open bases are what is on record"
"$LANESIM_PY" studies/rift_map/measure.py --check | tail -1

step "the first jungle clear is as close to the published times as on record"
"$LANESIM_PY" studies/rift_map/first_clear.py --check | tail -1

step "the 720 orders of the first jungle clear are what is on record"
"$LANESIM_PY" studies/rift_macro/routes.py --check | grep -E "record|FAILED"

if [ -d viewer/node_modules ]; then
  step "viewer: the page of the full map in headless Edge"
  # The page opens files of its own library, which git ignores.
  library=viewer/public/replays/rift
  mkdir -p "$library" && cp "$cross/clang.rift" "$library/acceptance.rift"
  (cd viewer && npm run --silent build 2>&1 | tail -1)
  (cd viewer && exec node node_modules/vite/bin/vite.js preview --port 5185 --strictPort >/dev/null 2>&1) &
  preview=$!
  trap 'kill $preview 2>/dev/null || true' EXIT
  sleep 3
  (cd viewer && node scripts/check-rift-page.mjs http://localhost:5185/rift.html "$(cygpath -m "$cross")/shots" acceptance.rift | tail -40)
  kill $preview 2>/dev/null || true
  rm -f "$library/acceptance.rift"
else
  echo "FAILED: the viewer is not installed. Run 'npm install' in v2/viewer first."
  exit 1
fi

printf '\nFULL MAP ACCEPTANCE PASSED\n'
