# LLM Step 3: CHALPX inside llama.cpp (CPU only, GB10)

CHALPX's ideas, ported into ggml's own CPU thread pool as one patch (`chalpx.patch`, 4 files) on the
same llama.cpp commit as Step 1 (c82b798). Switched on per run with `GGML_CHALPX=1`; without it the
patched build behaves exactly as upstream. The neighbours include llama-server as a real neighbour,
replaying the Azure LLM inference trace.

Core classes are read from MIDR first (X925 = 0xd85, A725 = 0xd87); cpu_capacity or frequency count
only with a gap over 15%. `build.sh` prints the init line: expect `big=10 little=10`.

## Run (inside a whole-node job on the GB10)

    srun -p spark -w <node> --exclusive -t 3:00:00 --pty bash
    cd llm/step3-chalpx
    ./build.sh          # ~10 min: build-omp (stock), build-pool (pinned upstream), build-chalpx
    ./get-trace.sh      # Azure trace to /work/$USER/llm-traces (720 KB)
    ./run-step3.sh      # ~85 min; QUICK=1 ./run-step3.sh first if you like (~12 min)

Models come from Step 1 (`/work/$USER/llm-models/small.gguf`, `large.gguf`). At the end the script
prints `results: results/llm3-<host>-<time>.tar.gz`.

## What runs

| part | what | time |
|---|---|---|
| identity | greedy tokens (128 small, 64 large) of CHALPX quiet, with a busy core and with a busy caller core, against upstream pinned 20 | ~4 min |
| small | 1B model, 2 processes x 7 neighbours x (stock 20, pinned 20, pinned 10 big, CHALPX 20, CHALPX 10 big, 2 oracles); process 1 also 4 ablations | ~42 min |
| large | 8B model, 1 process x 4 neighbours (quiet, busy big core, server, moving) x the same configurations + no learner | ~36 min |
| solo | llama-server neighbour alone (its own speed, for the fairness table) | ~3 min |

Neighbours: quiet; spin on cpu 17 (big); spin on 12+17; spin on the calling thread's core (19, the
LAST core of the mask: that is where ggml puts its calling thread); a second llama.cpp on 12+17 (as
Step 1); llama-server (1B, 4 threads on 12,13,17,18) serving requests at the Azure trace's arrival
times, rescaled to 0.15 requests/s, prompts capped at 256 and outputs at 64 tokens; a MOVING
neighbour: one spinning core that jumps every 3 s through cores 17, 8, 13, 6, 18, 2 (no fixed core
choice avoids it).

Oracle = upstream pinned on the cores the neighbour leaves free (big minus busy, all minus busy),
best of the two, chosen with hindsight. It is the bound for "avoid the busy cores". For the moving
neighbour the oracle leaves out all six cores it visits (the best a fixed choice can do).

## The CHALPX switches (environment)

| variable | default | meaning |
|---|---|---|
| GGML_CHALPX | 0 | 1 = on |
| GGML_CHALPX_SITOUT | 1 | 0 = no sit-out (and no caller move) |
| GGML_CHALPX_HOP | 1 | 0 = no caller move |
| GGML_CHALPX_LEARN | 1 | 0 = generation always uses all members |
| GGML_CHALPX_THR | 0.15 | lost-time fraction that counts as "preempted" |
| GGML_CHALPX_BUSY | 0.2 | core busy fraction (from /proc/stat) that keeps a member out |
| GGML_CHALPX_SEED | 1 | 0 = no start-up check of busy cores |
| GGML_CHALPX_LOG | 0 | 1 = every decision on stderr (the run script sets it) |
| GGML_CHALPX_BIG | - | e.g. "5-9,15-19": override the core-class detection |

Files: `chalpx.patch`, `build.sh`, `get-trace.sh`, `run-step3.sh`, `analyze_step3.py`,
`tools/trace_client.py`, `tools/spin.c`.
