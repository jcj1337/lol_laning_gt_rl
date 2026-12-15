#!/usr/bin/env bash
# The checks that need Linux: a build with GCC (a third native compiler for the digests),
# ThreadSanitizer (it does not exist on Windows), and the Python module under
# AddressSanitizer. Run it in a container from Git Bash, with Docker Desktop started:
#
#   source v2/env.sh
#   docker run --rm --security-opt seccomp=unconfined \
#     -v "$(cd v2 && pwd -W):/src:ro" -v "$LANESIM_BUILD_ROOT/cross-build:/cross" \
#     gcc:14 bash /src/tools/linux_checks.sh
#
# /cross holds the replays that v2/tools/accept_s3.sh recorded on Windows. This script
# verifies them with the GCC build and adds one recorded on Linux.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq >/dev/null
apt-get install -y -qq cmake ninja-build git python3-dev python3-venv >/dev/null
g++ --version | head -1
cmake --version | head -1

export LANESIM_BUILD_ROOT=/build
cd /src
step() { printf '\n=== %s\n' "$*"; }
# ThreadSanitizer needs a fixed memory layout, which setarch -R provides.
fixed_layout="setarch $(uname -m) -R"

for preset in gcc-release gcc-sanitize gcc-tsan; do
  step "build and test: $preset"
  cmake --preset "$preset" >/dev/null
  # A failed build prints its errors. A good one prints its last line only.
  cmake --build --preset "$preset" >/tmp/build.log 2>&1 || { grep -E -A6 "error|FAILED" /tmp/build.log; exit 1; }
  tail -1 /tmp/build.log
  $fixed_layout ctest --preset "$preset" | tail -12
done

step "replays: GCC records the scene and verifies the files from Windows"
tool=/build/gcc-release/lanesim_replay
"$tool" record data/ruleset.toml /cross/native_gcc.lsreplay 36000
if [ -f /cross/native_clang.lsreplay ]; then
  cmp /cross/native_gcc.lsreplay /cross/native_clang.lsreplay
  echo "the GCC build on Linux and the Clang build on Windows wrote identical replay files"
fi
for file in /cross/*.lsreplay; do
  "$tool" verify "$file" | sed "s|^|gcc    $(basename "$file"): |"
done

step "Python module under AddressSanitizer and UndefinedBehaviorSanitizer"
python3 -m venv /venv
/venv/bin/pip install --quiet pybind11 numpy pytest
cmake -S /src -B /build/python-sanitize -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DLANESIM_SANITIZE=address,undefined -DLANESIM_BUILD_PYTHON=ON -DLANESIM_BUILD_TESTS=OFF \
  -DPython_EXECUTABLE=/venv/bin/python -Dpybind11_DIR="$(/venv/bin/python -m pybind11 --cmakedir)" >/dev/null
cmake --build /build/python-sanitize >/tmp/build.log 2>&1 || { grep -E -A6 "error|FAILED" /tmp/build.log; exit 1; }
tail -1 /tmp/build.log
mkdir -p /package && cp -r /src/python/lanesim /package/ && cp /build/python-sanitize/bindings/python/_core*.so /package/lanesim/
# The interpreter itself is not instrumented, so the sanitizer runtime is loaded first by
# hand, and leak checking is off: CPython keeps memory until exit by design.
LD_PRELOAD="$(gcc -print-file-name=libasan.so)" ASAN_OPTIONS=detect_leaks=0 PYTHONPATH=/package \
  LANESIM_CROSS_BUILD_DIR=/cross /venv/bin/python -m pytest -q -rs -p no:cacheprovider tests

printf '\nALL LINUX CHECKS PASSED\n'
