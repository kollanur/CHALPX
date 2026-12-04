# LLM co-location experiments (GB10, CPU only)

Three steps that put an LLM inference service (llama.cpp) next to CHALPX on
the DGX Spark. They need llama.cpp at commit
`c82b7988662405e595b2ac5ac4bafd2915606db8` (each `build.sh` clones it into
`/work/$USER/llama.cpp` and exports that commit), CPU only (`-ngl 0`, no
CUDA).

| folder | what it measures |
|---|---|
| `step1-stock/` | stock llama.cpp on the GB10: core sets, one busy core, a second llama.cpp as neighbour. Also downloads the two models (`get-models.sh`) |
| `step3-chalpx/` | `chalpx.patch` puts CHALPX's sit-out and caller move into ggml's own CPU thread pool (`GGML_CHALPX=1`; off = upstream behaviour). Neighbours: busy cores, a moving neighbour, `llama-server` replaying the Azure LLM trace |
| `step4-colo/` | `chalpx.patch` adds `ggml_chalpx_set_launcher` (ggml graphs run as HPX tasks) and `ggml_chalpx_set_allowed` (the lent cores). LULESH and the LLM run in ONE HPX process (`chalpx_bench --colo`), and CHALPX lends cores per request |

Step 4 builds the CHALPX code from the repository root (`build.sh` runs CMake
on `../..` with `-DCHALPX_LLAMA_SRC=<patched llama.cpp>`), which adds
`llm_drive` and the `--colo` mode of `chalpx_bench`. Without
`CHALPX_LLAMA_SRC` the repository builds exactly as for the other benchmarks.

## Run

The easy way: `bash run-benchmarks-arm.sh --with-llm` in the repository root
runs all three steps after the other benchmarks (about 4 more hours) and
copies their results into `results/`. By hand, on the GB10 (whole node):

    ./step1-stock/get-models.sh        # once, any node with internet: 1B and 8B GGUF models -> /work/$USER/llm-models
    ./step3-chalpx/get-trace.sh         # once: Azure LLM inference trace (conversation) -> /work/$USER/llm-traces
    cd step1-stock && ./build.sh && ./run-step1.sh && cd ..     # ~1.5 h
    cd step3-chalpx && ./build.sh && ./run-step3.sh && cd ..     # ~85 min
    cd step4-colo  && ./build.sh && ./run-step4.sh && cd ..     # ~2 h

Each run script takes its parts from `PARTS` (see its header). Every run
ends with `results/<name>.tar.gz` in the step's folder and a `summary.md`
written by the step's `analyze_stepN.py <results folder>`.
