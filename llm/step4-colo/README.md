# LLM Step 4: an LLM beside LULESH, in one HPX runtime (GB10, CPU only)

llama.cpp's graphs run as HPX tasks inside the CHALPX process that runs LULESH. The runtime lends the
LLM a core set (big, LITTLE, all, or a learned one) for each request and gives it back afterwards.
Compared with the two-process ways of doing this today: OpenMP LULESH + llama.cpp on all cores, the
same with nice, a static big/LITTLE split, and CHALPX + CHALPX as two uncoordinated processes.

## Run (inside a whole-node job on the GB10)

    srun -p spark -w <node> --exclusive -t 2:00:00 --pty bash
    cd llm/step4-colo
    ./build.sh          # ~10 min
    ./run-step4.sh      # diag + 3 repeats of the 1B sweep, ~2 h

Needs Step 1's models (`/work/$USER/llm-models/small.gguf`, `large.gguf`) and Step 3's trace
(`/work/$USER/llm-traces/azure_conv.csv`). Toolchain as the CHALPX repo: `/work/$USER/install/__llvm`
(clang, libomp) and `/work/$USER/install/__hpx-clang` (HPX); override with CHALPX_CXX, HPX_DIR.
At the end: `results: results/llm4-<host>-<time>.tar.gz`.

## Files

| file | what |
|---|---|
| `chalpx.patch` | llama.cpp c82b798 + CHALPX: the step 3 patch + `ggml_chalpx_set_launcher` (graphs as host tasks) and `ggml_chalpx_set_allowed` (the lent cores) |
| (repository root) | the CHALPX code this step uses: `--colo` in `programs/chalpx_bench.cpp`, `--colo-s` in `programs/omp_bench.cpp`, `programs/llm/llm_drive.{hpp,cpp}`, `executor_on_big_stack` in `include/chalpx/pools.hpp`, `CHALPX_LLAMA_SRC` in `CMakeLists.txt` |
| `build.sh` | exports llama.cpp at c82b798 to `/work/$USER/llama-chalpx4`, applies the patch, builds chalpx_bench, omp_bench, llm_drive in `build-aarch64/` |
| `run-step4.sh` | default: diag + 3 repeats of the 1B sweep; other parts by PARTS |
| `analyze_step4.py` | summary.md: LLM speed, LULESH speed and their sum per case |

## Switches

| variable | default | meaning |
|---|---|---|
| RATE_S / RATE_L | 0.5 / 0.1 | requests per second (1B / 8B) |
| DUR_S / DUR_L | 90 / 150 | seconds of arrivals |
| LULESH_S | 48 | LULESH mesh size |
| PARTS | diag final | parts: identity (same tokens, a test; run-tests.sh --llm runs it), small, large, diag, sweep, final |
| FINAL_REPS / FINAL_CASES | 3 / llm-all 2p-split 2p-split-chalpx 1p-auto 1p-auto-nomem | repeats and cases of part final |
| RATES | 0.1 0.25 0.5 | sweep: requests per second (1B) |
| `--llm-lease` | auto | chalpx_bench: big, little, all, auto (expected sum), auto-slack, cpus:LIST |
| `--llm-slack` | 0.10 | auto-slack: ms/token allowed above the fastest set |
