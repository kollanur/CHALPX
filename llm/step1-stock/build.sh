#!/usr/bin/env bash
# Copyright (c) 2026 Bharath Kollanur
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

# Builds two CPU-only llama.cpp variants on the Spark (aarch64), no GPU:
#   omp  = the default build (ggml uses OpenMP threads)  -> "stock llama.cpp"
#   pool = ggml's own thread pool (GGML_OPENMP=OFF)       -> needed for --cpu-mask / --cpu-strict pinning
# Usage: ./build.sh            (LLAMA_REF=<commit or tag> for another version; default: c82b798, the commit all LLM results use)
set -eu
cd "$(dirname "$0")"
SRC=${LLAMA_SRC:-/work/$USER/llama.cpp}
if [ ! -d "$SRC/.git" ]; then git clone https://github.com/ggml-org/llama.cpp "$SRC"; fi
LLAMA_REF=${LLAMA_REF:-c82b7988662405e595b2ac5ac4bafd2915606db8}   # the commit all LLM results use
if [ -n "$LLAMA_REF" ]; then git -C "$SRC" fetch --all --tags -q; git -C "$SRC" checkout -q "$LLAMA_REF"; fi
git -C "$SRC" rev-parse HEAD > llama-commit.txt
echo "llama.cpp commit: $(cat llama-commit.txt)"
if [ "$(uname -m)" != "aarch64" ]; then echo "run this on the Spark node (aarch64), not on $(uname -m)"; exit 1; fi
# Use make, not ninja: a ninja in ~/.local/bin may be an x86 binary from the login node.
GEN=(-G "Unix Makefiles")
cmake --version | head -1 || { echo "cmake does not run on this node; put a working aarch64 cmake first in PATH"; exit 1; }
rm -rf build-omp build-pool
common=(-DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DGGML_NATIVE=ON -DLLAMA_CURL=OFF
        -DLLAMA_BUILD_TESTS=OFF -DBUILD_SHARED_LIBS=OFF)
cmake -S "$SRC" -B build-omp  "${GEN[@]}" "${common[@]}" -DGGML_OPENMP=ON
cmake --build build-omp  --target llama-bench llama-cli -j 20
cmake -S "$SRC" -B build-pool "${GEN[@]}" "${common[@]}" -DGGML_OPENMP=OFF
cmake --build build-pool --target llama-bench -j 20
cc -O1 -o spin spin.c
if ldd build-omp/bin/llama-bench | grep -q -E "gomp|libomp"; then echo "omp build: linked to OpenMP"; else echo "WARNING: omp build is not linked to OpenMP (compiler found none); it then equals the pool build"; fi
ls -la build-omp/bin/llama-bench build-pool/bin/llama-bench spin
