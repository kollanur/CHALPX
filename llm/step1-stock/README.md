# LLM Step 1: stock llama.cpp on the GB10 (CPU only)

This step answers one question: does llama.cpp, the most widely used CPU LLM engine, lose speed on the GB10 because its cores are unequal and because they can be taken away? It uses no CHALPX code and no GPU. llama.cpp is built without CUDA, and every run uses `-ngl 0`.

## Run it (on a whole GB10 node, outside any Python venv with a broken cmake)

```bash
# 1. models (about 1 GB + 5 GB), any node with internet; they go to /work/$USER/llm-models
./get-models.sh
# 2. a job on the Spark
srun -p spark -w <node> --exclusive -t 3:00:00 --pty bash
cd llm/step1-stock
./build.sh                 # clones llama.cpp into /work/$USER/llama.cpp, builds 2 CPU-only variants (~5 min)
QUICK=1 ./run-step1.sh     # optional 10-minute check: small model, 1 process
./run-step1.sh             # full run, about 1 to 1.5 hours
```

At the end the script prints `results: results/llm1-<host>-<date>.tar.gz`. Send me that file.

- **Pinning a version.** `LLAMA_REF=<tag or commit> ./build.sh` builds a specific llama.cpp version. By default it builds the latest master, and the commit is recorded in `llama-commit.txt` and in the results.
- **If the Spark node has no internet,** run `git clone https://github.com/ggml-org/llama.cpp /work/$USER/llama.cpp` and `./get-models.sh` on the login node first. `build.sh` then reuses the clone.
- **If a model download fails,** `get-models.sh` tries a Qwen 2.5 model of the same size instead. Either works, and the model name is recorded.
- **Compiler.** `build.sh` uses whatever `cc` and `c++` are in your PATH. gcc 16 (`/opt/apps/gcc/16.2.0`) gives the stock OpenMP build. With clang, put `/work/$USER/install/__llvm/lib` on `LD_LIBRARY_PATH` so libomp is found.

## What it runs

There are two llama.cpp builds:

- **omp**, the default build. ggml runs on OpenMP threads. This is "stock llama.cpp".
- **pool**, ggml's own thread pool. This build is needed for strict pinning (`--cpu-mask`, `--cpu-strict 1`). Thread *i* goes to the *i*-th core of the mask, and thread 0, the main thread, goes to the lowest-numbered core.

Each run is `llama-bench -p 512 -n 128`. That gives prompt processing (pp512, compute-bound) and generation (tg128, memory-bound) in tokens per second. Every run is a fresh process, and the order of configurations is rotated between processes.

**Part `cores`** (quiet node, 10 configurations, both models):

| name | cores |
|---|---|
| omp-all20 / 16 / 14 / 12 | 20, 16, 14 or 12 threads on all 20 cores (stock; the OS places threads) |
| omp-big10, omp-little10 | 10 threads restricted to the big or the LITTLE cores |
| pool-all20, pool-big10, pool-little10 | the same, but each thread pinned to its own core |
| pool-mix5+5 | 5 big + 5 LITTLE, spread over both clusters, pinned |

**Part `noise`.** The same quiet run is paired with each neighbour, inside the same process slot:

| neighbour | what |
|---|---|
| spin-big | a spinning process on cpu 17 (big), as in the benchmark scripts |
| spin-big+little | spinning on cpus 12 (LITTLE) and 17 (big) |
| spin-main | spinning on the core of llama.cpp's main thread (pinned builds only) |
| llama-2core | a second llama.cpp (small model, 2 threads) on cpus 12 and 17, generating in a loop: a real LLM neighbour |

The small model runs all four main configurations (omp-all20, omp-big10, pool-all20, pool-big10) for 3 processes. The large model runs omp-all20 and pool-big10 for 1 process, to save time.

Every 2 seconds the script also logs which core the main thread is on (the `.cpu` files), so the spin-main placement can be checked.

## Pass criteria (computed by `analyze_step1.py`, in `summary.md`)

1. 10 big cores beat stock 20 threads for generation (the equal split hurts).
2. The best core set differs between prompt processing and generation (no single fixed setting is right).
3. One busy core costs llama.cpp 20% or more.

If any of these hold for a model, Step 1 passes and Step 3 (CHALPX inside llama.cpp) is worth building.

## Options

`PARTS="cores"` or `PARTS="noise"` runs one part only. `PROCS_SMALL=3`, `PROCS_LARGE=2` and `NOISE_PROCS_LARGE=1` set the number of processes. `MODEL_DIR` sets where the models are. The script refuses to start if any process on the node uses 30% or more of a core.
