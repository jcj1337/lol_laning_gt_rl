#!/usr/bin/env bash
# S0 checks that need Linux: ThreadSanitizer (it does not exist on Windows) and a build
# with GCC, a fourth compiler for the digest comparison. Runs inside a container:
#
#   source env.sh
#   docker run --rm --security-opt seccomp=unconfined \
#     -v "$(pwd -W):/src:ro" -v "$LANESIM_BUILD_ROOT/clang-release/_deps/blake3-src/c:/blake3:ro" \
#     -v "$(cd ../../../artifacts/v2/s0 && pwd -W):/recorded:ro" gcc:15 bash /src/linux_checks.sh
set -eu
mkdir -p /build && cd /build
g++ --version | head -1

for f in blake3 blake3_dispatch blake3_portable; do
  gcc -O2 -c "/blake3/$f.c" -o "$f.o" -DBLAKE3_NO_SSE2 -DBLAKE3_NO_SSE41 -DBLAKE3_NO_AVX2 -DBLAKE3_NO_AVX512 -DBLAKE3_USE_NEON=0
done

flags="-std=c++20 -I/src/toy -I/src/apps -I/blake3 -pthread -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Wdouble-promotion -Werror -ffp-contract=off -fno-math-errno"
toy="/src/toy/toy.cpp /src/toy/worker_pool.cpp blake3.o blake3_dispatch.o blake3_portable.o"

echo "== GCC release: tests and digests"
g++ $flags -O3 -DNDEBUG /src/tests/toy_tests.cpp $toy -o tests_release
./tests_release /recorded/toy_digests_native.txt
g++ $flags -O3 -DNDEBUG /src/apps/digests.cpp $toy -o digests
./digests 2>/dev/null | cmp - /recorded/toy_digests_native.txt && echo "GCC digests equal the recorded Rust digests"

echo "== ThreadSanitizer: tests"
g++ $flags -O1 -g -fsanitize=thread /src/tests/toy_tests.cpp $toy -o tests_tsan
setarch "$(uname -m)" -R ./tests_tsan /recorded/toy_digests_native.txt

echo "== ThreadSanitizer: the canary must be caught"
g++ $flags -O1 -g -fsanitize=thread /src/tests/sanitizer_canary.cpp $toy -o canary_tsan
if setarch "$(uname -m)" -R ./canary_tsan data-race 2>canary.log; then
  echo "FAILED: ThreadSanitizer missed a deliberate data race"; exit 1
fi
grep -m1 "WARNING: ThreadSanitizer: data race" canary.log

echo "== AddressSanitizer and UndefinedBehaviorSanitizer: tests"
g++ $flags -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all /src/tests/toy_tests.cpp $toy -o tests_asan
./tests_asan /recorded/toy_digests_native.txt
echo "ALL LINUX CHECKS PASSED"
