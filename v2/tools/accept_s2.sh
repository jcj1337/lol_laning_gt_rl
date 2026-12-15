#!/usr/bin/env bash
# The acceptance script of stage S2 (docs/v2/roadmap.md). From stage S3 on, run
# v2/tools/accept_s3.sh instead: it holds every check below and the lint of the newer files.
# Run it from Git Bash:
#
#   source v2/env.sh && bash v2/tools/accept_s2.sh
#
# It builds every preset this machine can build, runs the C++ tests in each, runs the lint
# with its probe, installs the Python package and runs its tests, checks that a replay
# recorded by any build (Clang, the Microsoft compiler, the browser module, Python) verifies
# in every other, and checks the viewer. It stops at the first failure. The Linux presets
# run in v2/tools/linux_checks.sh and in continuous integration.
#
# The C++ tests hold the stage's low-level calibration targets: spawn times, attack periods
# and windups, missile speeds, damage per hit, tower shots to kill. The speed baseline is a
# separate program, lanesim_bench, because a timing is not a pass or a fail.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${LANESIM_BUILD_ROOT:?source v2/env.sh first}"
source "$EMSDK/emsdk_env.sh" >/dev/null 2>&1

step() { printf '\n=== %s\n' "$*"; }

for preset in clang-release msvc-release clang-sanitize wasm-release wasm-sanitize; do
  step "build and test: $preset"
  cmake --preset "$preset" >/dev/null
  cmake --build --preset "$preset" | tail -1
  ctest --preset "$preset" | tail -3
done

step "lint: the engine, the bindings, the apps and the tests"
clang-tidy --quiet -p "$LANESIM_BUILD_ROOT/clang-release" \
  engine/core/*.cpp engine/bots/*.cpp engine/tests/test_*.cpp engine/tests/safety_canary.cpp apps/*.cpp bindings/python/module.cpp
echo "clean"

step "lint probe: the float lint must report six banned calls"
reports=$(clang-tidy --quiet engine/tests/lint_probe.cpp -- -std=c++20 2>/dev/null | grep -c "bugprone-unsafe-functions" || true)
[ "$reports" = 6 ] || { echo "FAILED: the float lint reported $reports of 6 banned calls"; exit 1; }
echo "6 of 6 reported"

step "Python package: pip install through scikit-build-core"
"$LANESIM_PY" -m pip install --quiet ./

cross="$LANESIM_BUILD_ROOT/cross-build"
rm -rf "$cross" && mkdir -p "$cross"
clang_tool="$LANESIM_BUILD_ROOT/clang-release/lanesim_replay.exe"
msvc_tool="$LANESIM_BUILD_ROOT/msvc-release/Release/lanesim_replay.exe"
wasm="$LANESIM_BUILD_ROOT/wasm-release/bindings/wasm/lanesim.wasm"

step "replays: record one in each build"
"$clang_tool" record data/ruleset.toml "$cross/native_clang.lsreplay" 36000
"$msvc_tool" record data/ruleset.toml "$cross/native_msvc.lsreplay" 36000
cmp "$cross/native_clang.lsreplay" "$cross/native_msvc.lsreplay"
echo "the Clang and Microsoft builds wrote identical replay files"
node bindings/wasm/check.mjs "$wasm" data/ruleset.toml record "$cross"

step "Python tests, which verify the native and browser replays and record one more"
LANESIM_CROSS_BUILD_DIR="$cross" "$LANESIM_PY" -m pytest -q -rs

step "the wave validation book: every scenario still measures what is on record"
"$LANESIM_PY" studies/s2_waves/run_book.py --check

step "replays: verify every file in every build"
for file in "$cross"/*.lsreplay; do
  "$clang_tool" verify "$file" | sed "s|^|clang  $(basename "$file"): |"
  "$msvc_tool" verify "$file" | sed "s|^|msvc   $(basename "$file"): |"
done
node bindings/wasm/check.mjs "$wasm" data/ruleset.toml verify "$cross"

if [ -d viewer/node_modules ]; then
  step "viewer: copy the module, typecheck, test, build"
  (cd viewer && npm run --silent typecheck && npm test --silent 2>&1 | tail -6 && npm run --silent build 2>&1 | tail -2)

  step "viewer: the built page in headless Edge, with the replay that Python recorded"
  (cd viewer && exec node node_modules/vite/bin/vite.js preview --port 5184 --strictPort >/dev/null 2>&1) &
  preview=$!
  trap 'kill $preview 2>/dev/null || true' EXIT
  sleep 3
  (cd viewer && LANESIM_PYTHON_REPLAY="$cross/python_scene.lsreplay" node scripts/check-page.mjs | tail -8)
  kill $preview 2>/dev/null || true
else
  echo "FAILED: the viewer is not installed. Run 'npm install' in v2/viewer first."
  exit 1
fi

printf '\nS2 ACCEPTANCE PASSED\n'
