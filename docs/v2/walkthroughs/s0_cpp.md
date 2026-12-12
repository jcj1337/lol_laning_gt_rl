# S0 walkthrough: the C++ feasibility spike

Written 2026-12-12 for the owner, who is new to C++. It explains the throwaway C++ code in `v2/spikes/cpp/` and how we checked it. The measured results and the decision they support are in [decisions.md](../decisions.md) under "Measurements" and D-40.

The spike is a port of the Rust toy scene. Sixty units in two mirrored teams march, pick the nearest enemy, push apart when they overlap, and attack in melee or with homing projectiles. It is not the game. It has the same kind of arithmetic and memory layout the game will have, so it can answer whether C++ is fast enough, whether replays agree between Windows and the browser, and whether Python can drive it.

## 1. The files

```text
v2/spikes/cpp/
  CMakeLists.txt        what to build
  CMakePresets.json     named ways to build it (compiler, flags)
  env.sh                puts the tools on PATH for this machine
  toy/toy.hpp           the state and the functions on it (declarations)
  toy/toy.cpp           the tick function and the rest (definitions)
  toy/worker_pool.*     threads that step many games at once
  apps/bench.cpp        the speed benchmark
  apps/digests.cpp      prints 300 state digests of a fixed replay
  tests/toy_tests.cpp   determinism, restore, symmetry, the pool, the Rust digests
  tests/sanitizer_canary.cpp   deliberate errors the sanitizers must catch
  tests/lint_probe.cpp  banned float calls the lint must report
  linux_checks.sh       GCC and ThreadSanitizer, run in a Linux container
  fp_probe.sh           which compiler settings change the digests
  compare_native.py     Rust and C++ benchmarks in alternation
  py/module.cpp         the Python extension (pybind11)
  wasm/exports.cpp      the browser interface (Emscripten)
```

## 2. How C++ source becomes a program

A C++ build has three steps.

1. **Preprocess.** Every `#include "toy.hpp"` is replaced by the text of that file. A header (`.hpp`) holds declarations: what types and functions exist. `toy.hpp` is pasted into six source files.
2. **Compile.** The compiler turns each `.cpp` file, alone, into an object file of machine code. `toy.cpp` becomes `toy.cpp.obj`. The compiler never sees two `.cpp` files at once, which is why declarations live in headers that each file includes.
3. **Link.** The linker joins object files and libraries into one executable or library, and connects each call to the function it names.

The command Ninja runs for one file looks like this (shortened):

```text
clang++ -Itoy -O3 -DNDEBUG -std=c++20 -flto=thin -Wall -Wextra -Werror -ffp-contract=off -c toy/toy.cpp -o toy.cpp.obj
```

`-O3` asks for full optimization. `-std=c++20` picks the language version. `-I` says where to look for headers. `-c` means compile only. `-flto=thin` postpones part of the optimization to the link step, so a function in `toy.cpp` can be inlined into `bench.cpp`.

The outputs of this spike are three kinds of file.

| Output | Made from | What it is |
|---|---|---|
| `toy.lib` | `toy.cpp`, `worker_pool.cpp` | A static library: object files in one archive, copied into whatever links it |
| `toy_bench.exe`, `toy_digests.exe`, `toy_tests.exe` | one `.cpp` each, plus `toy.lib` | Programs |
| `lanesim_spike_cpp.cp313-win_amd64.pyd` | `py/module.cpp`, plus `toy.lib` | A dynamic library that Python loads on `import` |

Rust hides these steps behind `cargo build`. C++ has no standard build tool and no standard package manager, which is the reason for the next section.

## 3. What CMake does

CMake does not compile anything. It reads `CMakeLists.txt`, which lists targets and their relations, and writes the build files for another tool (Ninja here), which then runs the compiler.

```cmake
add_library(toy STATIC toy/toy.cpp)                  # a library made from this file
target_include_directories(toy PUBLIC toy)           # users of toy may #include from toy/
add_executable(toy_bench apps/bench.cpp)             # a program
target_link_libraries(toy_bench PRIVATE toy toy_flags)   # it needs the library
```

Working with it takes three commands.

```bash
source v2/spikes/cpp/env.sh           # once per shell
cd v2/spikes/cpp
cmake --preset clang-release          # configure: find the compiler, write build files
cmake --build --preset clang-release  # build: compile what changed, link
ctest --preset clang-release          # run the tests
```

A preset is a named set of choices. `CMakePresets.json` defines six.

| Preset | Compiler | Purpose |
|---|---|---|
| `clang-release` | Clang 23 | The optimized build that is benchmarked. Also builds the Python module. |
| `msvc-release` | Microsoft C++ 19.51 | A second compiler: other warnings, a speed comparison, a second set of digests |
| `clang-hardened` | Clang | Optimized, with every `array[i]` bounds-checked |
| `clang-sanitize` | Clang | Instrumented to stop on memory errors and undefined behaviour |
| `wasm-release` | Emscripten 7.0.5 | The WebAssembly build |
| `wasm-sanitize` | Emscripten | The same instrumentation, run under Node |

Build output goes to `C:\Users\light\.cache\lanesim-build\<preset>`, outside the OneDrive folder.

The one dependency, the BLAKE3 hash, comes through `FetchContent`: CMake downloads the pinned tag 1.8.2 at configure time and we compile three of its C files. This is the closest C++ equivalent of a line in `Cargo.toml`.

## 4. How the state sits in memory

The whole simulation state is one struct of 3,344 bytes (`toy/toy.hpp`).

```cpp
struct Unit {
    Vec2 pos;                    // bytes 0-7    two floats
    std::int32_t hp;             // bytes 8-11
    std::uint32_t attack_timer;  // bytes 12-15
    std::uint16_t target;        // bytes 16-17
    std::uint8_t alive;          // byte  18
    std::uint8_t ranged;         // byte  19
};                               // 20 bytes, no gaps

struct State {
    std::uint32_t tick, deaths, shots, hits;   // 16 bytes
    std::array<Unit, UNITS> units;             // 64 x 20 bytes, stored inline
    std::array<Proj, PROJS> projs;             // 128 x 16 bytes, stored inline
};
```

A struct is laid out field after field in declaration order. `std::array<Unit, 64>` is 64 units side by side inside the struct. It is not a pointer to memory elsewhere. So a `State` is one solid block, and a tick touches about 3 KB that fits in the processor's first-level cache.

The compiler may insert unused padding bytes between fields to align them. Padding would break two things here. Its contents are unspecified, so hashing the bytes would give different digests for equal states. And a snapshot would carry garbage. The fields are ordered so that none is needed, and the build fails if that changes:

```cpp
static_assert(sizeof(Unit) == 20 && alignof(Unit) == 4);
static_assert(sizeof(State) == 16 + 20 * UNITS + 16 * PROJS);
static_assert(std::is_trivially_copyable_v<State> && std::is_standard_layout_v<State>);
```

"Trivially copyable" means copying the bytes copies the value. That makes a snapshot a `memcpy`, and the test `same_inputs_give_same_digests_and_a_restore_continues_identically` restores one exactly that way.

The layout is byte-for-byte the layout of the Rust struct. That is why the C++ digests can equal the Rust digests (section 10).

## 5. Stack and heap

A program has two places for data.

- **The stack** holds local variables. Space appears when a function is entered and vanishes when it returns. It costs nothing to allocate.
- **The heap** is memory requested at run time, for data whose size or lifetime is not known when the code is compiled. Requesting it costs time, and something must give it back.

The tick function uses only the stack. This line in `State::step` copies all 64 units (1,280 bytes) into a local variable, so that every phase can read the positions from the start of the phase while writing new ones:

```cpp
const std::array<Unit, UNITS> prev = units;
```

No allocation happens in a tick. That was a design requirement (design.md §5.3), and in C++ it is visible in the code: there is no `new`, no `std::vector` and no `std::string` anywhere in `toy.cpp`.

The heap appears in one place that matters, the batch of games in `py/module.cpp`:

```cpp
std::vector<toy::State> games_;
```

A `std::vector` owns one heap block holding its elements side by side. For 1,024 games that is one block of 3.4 MB. The Rust spike used `Vec<Box<State>>`, which is 1,024 separate heap blocks and a list of pointers to them. Both work. The C++ form keeps the games contiguous.

## 6. Values, references, pointers and ownership

C++ gives several ways to refer to data. The spike uses each for one job.

**A value** is the data itself. Assigning it copies it.

```cpp
Vec2 pos = prev[i].pos;      // a private copy, about to be modified
```

**A reference** (`&`) is another name for data that lives elsewhere. Nothing is copied. A `const` reference may read but not write.

```cpp
const Unit& u = prev[i];     // read unit i without copying 20 bytes
for (Proj& p : projs) { ... }   // p is each projectile itself, so `p = Proj{}` clears the real one
```

**A pointer** (`*`) is an address. It can be null, can be moved along an array, and says nothing about how much memory is behind it. The spike uses raw pointers only at the Python boundary, where NumPy hands over the address of its buffer:

```cpp
float* const obs_p = checked_data(obs, {n, 2, toy::OBS_LEN}, "obs");
```

**A span** is a pointer together with a length, so a function knows how much it may touch. `observe` takes `std::span<float, OBS_LEN>`: exactly 64 floats, located anywhere.

**Ownership** answers the question of who frees the memory. The rule in this code: an owner is always a value or a standard container, and references, pointers and spans never own anything.

- `Batch` owns `games_`, `limits_` and `pool_` as members. When a `Batch` is destroyed, its members are destroyed in reverse order, and the vector frees its block.
- `WorkerPool` owns its threads as `std::jthread` values. A `jthread` waits for its thread to finish when it is destroyed.

This pattern is called RAII: a resource is tied to an object's lifetime, and the destructor releases it. There is no `delete` in the spike and no cleanup code to forget. Look at `WorkerPool::~WorkerPool` in `toy/worker_pool.cpp`: it sets a flag and wakes the threads, and the member destructors do the rest. The comment on `workers_` in the header explains why that member is declared last.

Here is the difference from Rust that matters most. The Rust compiler proves that no reference outlives its data. The C++ compiler does not. `const Unit& u = prev[i]` is safe because `prev` lives to the end of the function, and nothing checks that. Section 10 shows what we use in place of the compiler's proof.

## 7. How Python talks to C++

`py/module.cpp` compiles to a `.pyd` file, which is a Windows DLL with one known entry function. `import lanesim_spike_cpp` loads the DLL and calls it. The macro `PYBIND11_MODULE` writes that entry function, and the lines inside it register the `Batch` class with Python:

```cpp
py::class_<Batch>(m, "Batch")
    .def(py::init<std::size_t, std::size_t, std::uint32_t>(), "n_games"_a, "threads"_a, "game_length"_a)
    .def("step", &Batch::step, "actions"_a.noconvert(), "obs"_a.noconvert(), ...);
```

pybind11 is a header-only C++ library. From the C++ signature of `Batch::step` it generates the code that converts Python arguments to C++ values and back.

```mermaid
sequenceDiagram
    participant P as Python
    participant B as Batch.step, C++
    participant W as Worker threads
    P->>B: five NumPy arrays and k
    Note over B: check dtype, shape and writeability,<br/>take the address of each buffer
    Note over B: release the interpreter lock
    B->>W: parallel_for over the games
    Note over W: step each game k ticks,<br/>write observations, rewards and flags<br/>straight into NumPy's memory
    W->>B: all games done
    Note over B: take the lock again
    B->>P: the number of ticks stepped
```

Three points to notice in `Batch::step`.

- **No copies.** `py::array_t<float>` is a view of NumPy's own buffer. C++ writes results where Python will read them.
- **The boundary checks everything once.** `.noconvert()` makes pybind11 refuse an array of the wrong dtype instead of silently converting a copy, which would send the results into a temporary. `checked_data` verifies the shape. After that, the inner code trusts its pointers. The Rust spike skipped this and took raw addresses.
- **The interpreter lock is released** (`py::gil_scoped_release`) for the duration of the stepping, so the worker threads run while Python waits.

## 8. How the parallel stepping works

`WorkerPool` (`toy/worker_pool.hpp` and `.cpp`, 130 lines together) keeps N threads alive for the life of the batch. Each thread sleeps until there is work.

```mermaid
flowchart LR
    C["Caller<br/>parallel_for(count, body)"] -->|"1. publish the job, wake everyone"| P["Shared job<br/>body, count, next index"]
    P --> W1["Worker 1"]
    P --> W2["Worker 2"]
    P --> W3["Worker N"]
    W1 -->|"2. claim a chunk of indices,<br/>run body(i) for each, repeat"| P
    W3 -->|"3. last one out wakes the caller"| C
```

Two mechanisms keep this correct.

- A **mutex** with two **condition variables** guards the job description and the count of active workers. A thread takes the mutex to read or change them, and sleeps on a condition variable to wait for a change.
- An **atomic counter** (`next_`) hands out work. `next_.fetch_add(chunk)` gives each caller a different range of game indices in one indivisible step, without the mutex.

The games themselves need no lock. Game `g` is stepped by exactly one thread per call, and it writes only row `g` of each output array. Threads that never write the same memory cannot race. This is the same reasoning the Rust version needed an `unsafe` block to assert.

The result does not depend on the number of threads or on which thread takes which game, because games do not interact. Two checks confirm it: the test `the_pool_runs_every_index_once_and_parallel_games_match_serial_games`, and `v2/spikes/compare_backends.py`, where 3 C++ threads and 5 Rust threads produce identical bytes.

We wrote the pool by hand because it is small, has no dependency, and shows the mechanism. Decision D-45 names the libraries that could replace it in the real engine.

## 9. How C++ compiles to WebAssembly

WebAssembly is a compact instruction set for a simple virtual machine that browsers and Node run. Emscripten is Clang with a WebAssembly back end and a C++ standard library built for it. The same `toy.cpp` compiles for both targets. Only the last step differs: the compiler emits WebAssembly instructions in place of x86 instructions.

`wasm/exports.cpp` is the whole browser interface:

```cpp
extern "C" {
EMSCRIPTEN_KEEPALIVE void toy_init() { g_state = toy::State::initial(); }
EMSCRIPTEN_KEEPALIVE const std::uint8_t* toy_digest() { ... return g_digest.data(); }
}
```

`extern "C"` gives the functions plain names that JavaScript can look up. `EMSCRIPTEN_KEEPALIVE` stops the linker from removing them as unused. The result, `toy_cpp.wasm`, is 17 KB and imports nothing from JavaScript.

A WebAssembly module's memory is one array of bytes that JavaScript can also see. A C++ pointer is an index into that array. So when `toy_digest` returns a pointer, the page reads 32 bytes at that index (`v2/spikes/web/digests.mjs`):

```js
new Uint8Array(w.memory.buffer, pointer, 32)
```

WebAssembly defines `+ - * /` and square root on 32-bit floats exactly as the IEEE 754 standard does, and so does x86-64. So the two builds agree as long as the compiler performs the operations we wrote, in the order we wrote them. Three build settings protect that.

| Setting | What it prevents |
|---|---|
| `-ffp-contract=off` | Clang fusing `a * b + c` into one instruction that rounds once instead of twice |
| no `-ffast-math`, and `/fp:precise` on the Microsoft compiler | Reordering of float arithmetic |
| `-Wdouble-promotion` with `-Werror` | A `float` silently widened to `double` in the middle of a formula |

We tested that the first two matter. Section 10 has the result.

One trap on Windows: a C++ program that prints text writes CRLF line endings. A digest file written that way differs from the recorded file in its line endings only. The real engine must write replay and digest files in binary mode.

## 10. How we verified performance and correctness

Every claim below was run on this machine on 2026-12-12. The numbers are in decisions.md.

**The same game.** `toy_tests` replays 30,000 ticks and compares 300 digests with the file the Rust toy recorded (`artifacts/v2/s0/toy_digests_native.txt`). The C++ build matches it under Clang, under the Microsoft compiler, under GCC on Linux, as WebAssembly in Node, and as WebAssembly in headless Edge. Two languages and four compilers produce one byte sequence.

**The same properties.** The three Rust tests are ported: equal inputs give equal digests and a restored snapshot continues identically, mirrored commands keep the teams mirrored for 30,000 ticks, no position is ever NaN. Two were added: observations mirror between the teams, and the pool matches serial stepping.

**Memory errors and undefined behaviour.** C++ does not stop a program that reads past an array or overflows a signed integer. The behaviour is undefined, and usually the program just continues with wrong data. Three tools take the place of the Rust compiler's guarantees.

- **AddressSanitizer** instruments every memory access and stops at the first out-of-bounds or use-after-free.
- **UndefinedBehaviorSanitizer** stops at signed overflow, an out-of-range float-to-integer conversion, a bad array index and similar errors.
- **Hardened containers** (`TOY_HARDENED`) make `array[i]` check its index in optimized builds too.

The tests pass under all three, natively and as WebAssembly. A passing run alone would not show that the tools were on. So `tests/sanitizer_canary.cpp` commits one deliberate error per mode, and the test suite requires each one to be caught.

**Data races.** ThreadSanitizer detects two threads touching the same memory without synchronization. It does not exist on Windows. `linux_checks.sh` builds the spike with GCC in a Linux container and runs the tests under it, with a deliberate race as its canary. The pool passed. This check is run by hand for now (open question O-20).

**Banned float functions.** `.clang-tidy` lists the functions the simulation must not call (`sin`, `pow`, `fmin`, `fma` and others), and `clang-tidy` reports any call as an error. This replaces the Rust `disallowed-methods` lint. `tests/lint_probe.cpp` calls six of them on purpose. Our first version of the pattern matched nothing and reported a clean result, and only the probe showed it.

**Float settings.** `fp_probe.sh` rebuilds the toy with settings the design forbids. With fused multiply-add or fast-math switched on, the digests diverge within 200 ticks, on both compilers. With the spike's flags they hold even in a build that may use AVX2 and FMA instructions.

**Speed.** `compare_native.py` runs the Rust and C++ benchmark programs in alternation, so that background load falls on both. Each program checks that every run produced the same death count and digest, which shows the timed work was real and identical.

## 11. Reading order

1. `toy/toy.hpp`, 90 lines. The data. Read the structs and the `static_assert` lines.
2. `toy/toy.cpp`, `State::step`. The six phases of a tick. Compare a phase with the same phase in `v2/spikes/rust/crates/toy/src/lib.rs` to see the two languages side by side.
3. `tests/toy_tests.cpp`. What the code promises.
4. `apps/bench.cpp`. A complete small program: `main`, timing, threads.
5. `CMakeLists.txt`, then `CMakePresets.json`. How the pieces are built.
6. `toy/worker_pool.hpp`, then `worker_pool.cpp`. Threads, mutex, condition variable, atomic.
7. `py/module.cpp`. The Python boundary.
8. `wasm/exports.cpp` and `v2/spikes/web/digests.mjs`. The browser boundary.

## 12. Exercises

Each takes under an hour. Build with `cmake --build --preset clang-release` and test with `ctest --preset clang-release`.

1. **Break the layout.** In `toy.hpp`, move `std::uint8_t alive` to be the first field of `Unit`. Build. Read the `static_assert` failure and work out where the compiler put padding and why. The compiler will also ask you to reorder one initializer in `toy.cpp`, because C++ requires named initializers in declaration order.
2. **Break determinism on purpose.** In `State::step`, replace one `std::sqrt(dx * dx + dy * dy)` with `std::hypot(dx, dy)`. Run the tests. Then run `clang-tidy` with the command at the top of `.clang-tidy` and see the lint name the call.
3. **Meet the sanitizer.** In phase 5 of `step`, change `placed[p.target]` to `placed[p.target + 100]`. Build and test with the `clang-release` preset, then with `clang-sanitize`. Compare what each tells you.
4. **Add a counter.** Add a `std::uint32_t respawns` field to `State` that counts respawns. The size assertions and the Rust digest test will fail. Decide which failures are expected, and say why the digest test must fail.
5. **Measure the copy.** `step` copies the unit array three times per tick (`prev`, `moved`, `placed`). Remove the `moved` copy by reading from `units` directly in phase 3. Before running the tests, predict which ones fail. The digest test should. Does the symmetry test? Explain what you see, and say which unit now has an advantage over which. Then time both versions with `toy_bench`.
6. **Change the thread count.** In `v2/spikes/compare_backends.py`, change the C++ thread count from 3 to 1 and to 12. The output must not change. Explain why from `worker_pool.cpp`.

## 13. Worth studying

- **Undefined behaviour.** The idea that separates C++ from Rust and from Python. A good start: "What Every C Programmer Should Know About Undefined Behavior" on the LLVM blog.
- **RAII and the rule of zero.** Why the spike has no `delete` and almost no destructors. See the C++ Core Guidelines, sections R and C.20.
- **Data-oriented layout.** Why the state is flat arrays and not objects with pointers. Mike Acton's talk "Data-Oriented Design and C++" (CppCon 2014).
- **IEEE 754 and compiler flags.** Why `-ffp-contract` and `-ffast-math` change results. Bruce Dawson's blog series on floating-point determinism.
