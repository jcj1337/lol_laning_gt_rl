#!/usr/bin/env bash
# S0 float-determinism probe. Builds the toy with compiler settings that the engine forbids
# or that might matter, and reports whether the replay digests still equal the recorded ones.
# Run from v2/spikes/cpp after `source env.sh`.
set -u
recorded=../../../artifacts/v2/s0/toy_digests_native.txt

probe() {
  local name="$1" base="$2" flags="$3" dir="$LANESIM_BUILD_ROOT/fp-probe-$1" exe
  cmake --preset "$base" -B "$dir" -DTOY_BUILD_PYTHON=OFF -DTOY_LTO=OFF "-DTOY_EXTRA_FLAGS=$flags" >/dev/null 2>&1 || { echo "$name: configure failed"; return; }
  cmake --build "$dir" --config Release --target toy_digests >/dev/null 2>&1 || { echo "$name: build failed"; return; }
  exe="$dir/toy_digests.exe"
  [ -f "$exe" ] || exe="$dir/Release/toy_digests.exe"
  local same
  same=$("$exe" 2>/dev/null | tr -d '\r' | paste -d' ' - "$recorded" | awk '$1 == $2' | wc -l)
  echo "$name ($base, flags: ${flags:-none}): $same of 300 checkpoints equal the recorded digests"
}

probe baseline       clang-release ""
probe avx2-fma       clang-release "-march=haswell"
probe contract-on    clang-release "-march=haswell -ffp-contract=on"
probe contract-fast  clang-release "-march=haswell -ffp-contract=fast"
probe fast-math      clang-release "-ffast-math"
probe msvc-avx2      msvc-release  "/arch:AVX2"
probe msvc-fp-fast   msvc-release  "/fp:fast"
probe msvc-contract  msvc-release  "/arch:AVX2 /fp:contract"
