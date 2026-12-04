# CHALPX

CHALPX (Compiler-guided Heterogeneity-Aware Loop Parallelism on HPX) extends
[HPX](https://github.com/STEllAR-GROUP/hpx)'s loop scheduling for asymmetric
(big/LITTLE) multicores. It adapts each parallel loop to the execution
capacity its cores actually deliver while the program runs, not to their
nominal speed, so loops stay fast when cores are shared with other processes.
This repository holds the runtime, the Clang plugin, the benchmark programs,
the LLM co-location experiments, and the scripts that build, test and
benchmark everything.

For each group of loops, CHALPX:
- learns, while the program runs, how to split the work between the big and
  LITTLE cores;
- learns whether to **stick** (each core keeps the same rows on every call) or
  **steal** (a core that finishes early takes work from a class-mate, never
  from the other core type);
- lets a core that keeps losing its time slices to other processes **sit out**,
  using per-call CPU clocks and the kernel's run-queue wait time;
- **moves the calling thread** off a core that keeps losing its time slices;
- inside one HPX process, **lends cores** to a co-located service (llama.cpp)
  per request and keeps a learned plan per lent core set.

## Quick start

Three scripts at the top do everything. Run each one inside a job that has
the whole node (`srun ... --exclusive`); the benchmark scripts refuse to start
if another process already keeps a core busy.

| script | where | what | time |
|---|---|---|---|
| `run-tests.sh` | Spark or x86 | builds, then runs every test program and correctness check; PASS / FAIL per test | ~10 min + build |
| `run-benchmarks-arm.sh` | DGX Spark (GB10, aarch64), e.g. one whole GB10 node | builds, then runs every benchmark; `--with-llm` adds the llama.cpp experiments | ~6 h (~10 h with LLM) |
| `run-benchmarks-x86.sh` | symmetric x86 node with SMT off, e.g. 2x EPYC 7352 | builds, then runs every benchmark | ~2 h |

    # on a Spark node
    srun -p <spark partition> -w <node> -N 1 --exclusive --time=10:00:00 --pty bash
    bash run-tests.sh
    nohup bash run-benchmarks-arm.sh > run-benchmarks-arm.txt 2>&1 &

    # on the x86 node
    srun -p <x86 partition> -w <node> -N 1 --exclusive --time=4:00:00 --pty bash
    module load gcc/14.2.0          # if HPX was built with it
    bash run-tests.sh
    nohup bash run-benchmarks-x86.sh > run-benchmarks-x86.txt 2>&1 &

Options of both benchmark scripts: `--quick` (every step at tiny sizes in a
few minutes, to check the setup; the numbers mean nothing), `--only=a,b`
(pick steps), `--help`. `run-tests.sh` takes `--only=a,b`, `--no-build` and
`--llm`.

**Results only.** The benchmark scripts never check results (the programs
run with `--no-check` / `--check-steps=0`). All correctness checks are in
`run-tests.sh`, so run it once after building on a new machine or after a
code change.

## Where the results go

Everything lands in `results/` (or `$CHALPX_RESULTS`):

| path | what |
|---|---|
| `results/<step>-<host>-<date>/` | one folder per benchmark step: raw CSVs, one `.txt` per process, `env.txt` (machine, compiler, HPX version, governors), `summary.md` (tables with bootstrap confidence intervals) |
| `results/<step>-<host>-<date>.tar.gz` | the same folder packed, to copy elsewhere |
| `results/SUMMARY-arm.md`, `results/SUMMARY-x86.md` | every step's summary in one file |
| `results/logs/` | the console output of each step |
| `results/tests-<host>-<date>/` | `run-tests.sh`: one `.txt` per test and `summary.txt` |

Re-create a step's tables from its folder (or an unpacked `.tar.gz`) with
`python3 analysis/analyze.py <folder>` (`analysis/analyze-extra.py` for the
extras step).

## What the benchmarks run

The benchmark programs are NAS CG, EP, IS, MG, FT (class B), ten PolyBench/C
kernels (LARGE) and LULESH 2.0, each under CHALPX (`chalpx` and its
ablations), HPX's stock `for_loop` (`hpx-seq20`), OpenMP (static, dynamic,
AID-static, AID-hybrid) and oneTBB (simple, affinity, and the core-type
arenas tbb-big and tbb-types). Every configuration runs in fresh processes,
and the order of the runtimes rotates between processes.

**DGX Spark** (`run-benchmarks-arm.sh`):

| step | script | what |
|---|---|---|
| `main` | `scripts/arm-main.sh` | quiet node (NAS + PolyBench, all runtimes); a busy big core (cpu 17); a busy big + LITTLE core (12+17); a busy core under the caller; a neighbour that arrives late |
| `extras` | `scripts/arm-extras.sh` | real neighbour programs (STREAM triad, bursty triad, 4-core triad); big/LITTLE core mixes 5+5 ... 0+10; threshold sweep; loop-call overhead |
| `tbb` | `scripts/arm-tbb.sh` | oneTBB's core-type arenas next to CHALPX; the 8+2 and 2+8 mixes |
| `lulesh` | `scripts/arm-lulesh.sh` | LULESH quiet, at other sizes and with the three neighbours; cost of the run-queue windows (`chalpx` vs `chalpx-norq`) |
| `overhead` | `scripts/arm-overhead.sh` | one loop call's cost next to HPX's `for_loop` and `fork_join_executor`; code versions on a big vs a LITTLE core (`variants`) |
| `llm1` | `llm/step1-stock/` | stock llama.cpp on the GB10: core sets, busy cores, a second llama.cpp (with `--with-llm`) |
| `llm3` | `llm/step3-chalpx/` | CHALPX's sit-out and caller move inside llama.cpp's thread pool (with `--with-llm`) |
| `llm4` | `llm/step4-colo/` | LULESH and an LLM service in one HPX process, cores lent per request (with `--with-llm`) |

**Symmetric x86** (`run-benchmarks-x86.sh`):

| step | script | what |
|---|---|---|
| `main` | `scripts/x86-main.sh` | quiet node (NAS, PolyBench, LULESH); one busy core; one busy core per socket; a late neighbour; loop-call overhead |
| `caller` | `scripts/x86-caller.sh` | a busy core under the caller (`chalpx` vs `chalpx-norq`); syr2k and fdtd-2d with and without NUMA interleaving |

Each script in `scripts/` also runs alone (`bash scripts/arm-main.sh
[--quick] [--part=a,b]`); its header lists its parts.

## What the tests check (`run-tests.sh`)

| test | what |
|---|---|
| `selftest` | the runtime without HPX: layouts, split and graph runners, learners, plan files |
| `learner_check` | the quick learner on a model machine finds a plan within 3% of the best |
| `sites_check` | the Clang plugin's loop and graph records in the binary (skipped without the plugin) |
| `loops` | every loop in every mode: each item runs once, the serial result |
| `programs`, `lulesh` | NAS (class S), PolyBench (SMALL), LULESH in every CHALPX and HPX mode give the serial result, bit for bit |
| `verify` | NAS's own verification after a full run (CHALPX and HPX) |
| `omp`, `omp-verify`, `tbb`, `tbb-verify` | the same for the OpenMP and oneTBB versions |
| `exec` | HPX's `for_loop`, `for_each`, `transform_reduce` through the CHALPX executor give the serial result; an item that throws reaches the caller |
| `llm3-identity`, `llm4-identity` | (`--llm`, Spark) llama.cpp with CHALPX's changes writes the same tokens as upstream |

## Using CHALPX from HPX algorithms

CHALPX is also an HPX executor (`include/chalpx/executor.hpp`), so HPX's own
parallel algorithms reach its loop runner. Inside a step:

    prog.step("mp", [&](chalpx::step_runner& R) {
        chalpx::chalpx_executor ex(R);
        hpx::experimental::for_loop(hpx::execution::par.on(ex), 0, n,
            [&](std::size_t i) { y[i] += a * x[i]; });
        // HPX's annotation names the loop (its own plan, its plugin record):
        hpx::experimental::for_loop(hpx::execution::par.on(
            hpx::execution::experimental::with_annotation(ex, "diffuse")), ...);
    });

The executor answers HPX's chunking customization points itself (at most
4096 chunks, `CHALPX_EXEC_ITEMS`), and `bulk_sync_execute` hands the chunks to
the runner as one loop. CHALPX then decides which core runs which chunk.

## Layout

| path | what |
|---|---|
| `run-benchmarks-arm.sh`, `run-benchmarks-x86.sh`, `run-tests.sh` | the three top-level scripts |
| `include/chalpx/` | the runtime: topology discovery, learner (`sticky.hpp`), split runner and in-class stealing (`split.hpp`, `steal.hpp`), hot team (`team.hpp`), plan files, HPX executor (`executor.hpp`) |
| `plugin/` | Clang plugin: classifies every parallel loop and writes loop records into the binary |
| `programs/chalpx_bench.cpp` | the benchmark driver for CHALPX and HPX's stock `for_loop` (modes `chalpx`, `chalpx-nohop`, `chalpx-nopre`, `chalpx-nosteal`, `chalpx-norq`, `hpx-seq20`; `--colo` for LULESH + LLM in one process; `--exec-check`, `--exec-overhead`) |
| `programs/omp_bench.cpp`, `programs/tbb_bench.cpp` | the same programs under OpenMP and oneTBB |
| `programs/selftest.cpp`, `programs/learner_check.cpp`, `programs/sites_check.cpp` | the test programs |
| `programs/variants.cpp` | code versions (unroll x prefetch) on one big and one LITTLE core |
| `programs/suites/` | NAS CG, EP, IS, MG, FT (from NPB-CPP), ten PolyBench/C kernels, LULESH 2.0; licences next to them |
| `programs/corunner.cpp` | the neighbour programs (STREAM triad, bursty triad) |
| `programs/llm/` | `llm_drive`: an LLM serving loop replaying a request trace (built only with `-DCHALPX_LLAMA_SRC=...`) |
| `scripts/` | one script per benchmark step (called by the top-level scripts) |
| `llm/` | the llama.cpp experiments: `chalpx.patch` and build/run/analysis scripts per step (see `llm/README.md`) |
| `analysis/` | turns a results folder into Markdown tables with bootstrap confidence intervals |
| `tests/` | plugin and graph test inputs (compiled into `sites_check`) |
| `tools/port_lulesh.py` | how `programs/suites/lulesh/` was made from the original LULESH source |

## Requirements

- Linux, CMake 3.20 or newer, Python 3.
- HPX 2.x, built with the compiler you build CHALPX with.
- Clang (for the plugin; on x86 the plugin is off and GCC works).
- For the baselines: libomp (or libgomp with GCC) and oneTBB. The scripts
  build oneTBB 2022.1 into `/work/$USER/install/__tbb` (x86:
  `__tbb-x86_64`) if they don't find one.
- For the LLM experiments: git and internet access once (llama.cpp commit
  `c82b798`, two GGUF models, the Azure LLM inference trace).

The scripts look for the toolchain in `/work/$USER/install/` (a shared-cluster
layout). Point them elsewhere with environment variables:

| variable | meaning |
|---|---|
| `CHALPX_CXX` | the C++ compiler (Spark default: `/work/$USER/install/__llvm/bin/clang++`; x86 default: the compiler HPX was built with) |
| `HPX_DIR` | `<HPX prefix>/lib/cmake/HPX` (Spark default: `/work/$USER/install/__hpx-clang/lib/cmake/HPX`; x86: the first x86 HPX found) |
| `TBB_DIR` | `<oneTBB prefix>/lib/cmake/TBB` |
| `CHALPX_OMP_PREFIX` | prefix of an LLVM install with `libomp.so` (default: next to the clang) |
| `CHALPX_RESULTS` | results folder (default `results/`) |
| `REPS` | fewer (or more) fresh processes per case |
| `MODEL_DIR`, `TRACE` | LLM models folder and trace file (default `/work/$USER/llm-models`, `/work/$USER/llm-traces/azure_conv.csv`) |

On the Spark, run outside any Python venv whose `cmake` is broken (or set
`CMAKE_BIN=/usr/bin/cmake`).

## Building by hand

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++ \
          -DHPX_DIR=<HPX prefix>/lib/cmake/HPX -DTBB_DIR=<oneTBB prefix>/lib/cmake/TBB
    cmake --build build -j 8
    ./build/chalpx_bench --hpx:threads=all --pools=1 --suites=poly --programs=pb-gemm \
          --poly-size=LARGE --prog-modes=chalpx,hpx-seq20

Add `-DCHALPX_LLAMA_SRC=<llama.cpp with llm/step4-colo/chalpx.patch applied>`
for `llm_drive` and `chalpx_bench --colo`.

## Licence

CHALPX is released under the Boost Software License 1.0 (`LICENSE_1_0.txt`), the
licence HPX uses. Third-party code keeps its licence:
`programs/suites/LICENSE-NPB-CPP`, `programs/suites/LICENSE-PolyBench`,
`programs/suites/lulesh/LICENSE-LULESH`; `llm/*/chalpx.patch` is a patch to
llama.cpp (MIT).
