# Source this from Git Bash before running cmake: `source v2/spikes/cpp/env.sh`.
# It puts the C++ tools on PATH and names the directories the presets read.
# Every value can be set beforehand to override the default for this machine.

: "${LANESIM_TOOLS:=$HOME/.cache/lanesim-tools}"
: "${LANESIM_LLVM:=$(ls -d "$LANESIM_TOOLS"/clang+llvm-* 2>/dev/null | tail -1)}"
: "${VS_ROOT:=/c/Program Files (x86)/Microsoft Visual Studio/18/BuildTools}"

# Build output stays outside the repository, which is inside a OneDrive folder.
export LANESIM_BUILD_ROOT="${LANESIM_BUILD_ROOT:-C:/Users/$USERNAME/.cache/lanesim-build}"
export EMSDK="${EMSDK:-$(cygpath -m "$LANESIM_TOOLS/emsdk")}"
export LANESIM_PY="${LANESIM_PY:-C:/Users/$USERNAME/.venvs/lanesim/Scripts/python.exe}"
export LANESIM_PYBIND11_DIR="$("$LANESIM_PY" -m pybind11 --cmakedir | tr '\\' '/' | tr -d '\r')"
export LANESIM_SITE="$("$LANESIM_PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])' | tr '\\' '/' | tr -d '\r')"

cmake_root="$VS_ROOT/Common7/IDE/CommonExtensions/Microsoft/CMake"
# The sanitizer runtime is a DLL that instrumented programs load at start.
asan_dir="$(ls -d "$LANESIM_LLVM"/lib/clang/*/lib/windows | tail -1)"
export PATH="$LANESIM_LLVM/bin:$cmake_root/CMake/bin:$cmake_root/Ninja:$asan_dir:$PATH"
