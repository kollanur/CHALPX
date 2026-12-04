#!/usr/bin/env bash
# Copyright (c) 2026 Bharath Kollanur
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

# Step 3 build, on the Spark node (aarch64), CPU only. Three llama.cpp builds of ONE commit:
#   build-omp   : default build, OpenMP threads              -> "stock llama.cpp"
#   build-pool  : ggml thread pool (GGML_OPENMP=OFF), pinned  -> upstream, pinned
#   build-chalpx : build-pool + chalpx.patch                    -> CHALPX inside ggml (GGML_CHALPX=1)
# plus the spin neighbour. Sources: /work/$USER/llama.cpp (Step 1 clone) is reused; the patched
# copy goes to /work/$USER/llama-chalpx. Usage: ./build.sh
set -eu
cd "$(dirname "$0")"
REF=${LLAMA_REF:-c82b7988662405e595b2ac5ac4bafd2915606db8}   # the Step 1 commit
SRC=${LLAMA_SRC:-/work/$USER/llama.cpp}
HSRC=${CHALPX_SRC:-/work/$USER/llama-chalpx}
if [ "$(uname -m)" != "aarch64" ]; then echo "run this on the Spark node (aarch64), not on $(uname -m)"; exit 1; fi
[ -d "$SRC/.git" ] || git clone https://github.com/ggml-org/llama.cpp "$SRC"
git -C "$SRC" cat-file -e "$REF^{commit}" 2>/dev/null || git -C "$SRC" fetch -q origin
# pristine sources: a worktree-free export of REF (the Step 1 clone may sit on another commit)
PSRC=/work/$USER/llama-pristine
rm -rf "$PSRC" "$HSRC"; mkdir -p "$PSRC" "$HSRC"
git -C "$SRC" archive "$REF" | tar -x -C "$PSRC"
git -C "$SRC" archive "$REF" | tar -x -C "$HSRC"
P=$(pwd)/chalpx.patch; ( cd "$HSRC" && git apply "$P" )
echo "$REF" > llama-commit.txt
GEN=(-G "Unix Makefiles")     # not ninja: ~/.local/bin/ninja may be an x86 binary
cmake --version | head -1
common=(-DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DGGML_NATIVE=ON -DLLAMA_CURL=OFF
        -DLLAMA_BUILD_TESTS=OFF -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_NUMBER=0)
T=(--target llama-bench llama-completion llama-server -j 20)
rm -rf build-omp build-pool build-chalpx
cmake -S "$PSRC" -B build-omp   "${GEN[@]}" "${common[@]}" -DGGML_OPENMP=ON  && cmake --build build-omp   "${T[@]}"
cmake -S "$PSRC" -B build-pool  "${GEN[@]}" "${common[@]}" -DGGML_OPENMP=OFF && cmake --build build-pool  "${T[@]}"
cmake -S "$HSRC" -B build-chalpx "${GEN[@]}" "${common[@]}" -DGGML_OPENMP=OFF && cmake --build build-chalpx "${T[@]}"
cc -O1 -o spin tools/spin.c
ldd build-omp/bin/llama-bench | grep -q -E "gomp|libomp" && echo "omp build: linked to OpenMP" || echo "WARNING: omp build has no OpenMP"
# core classes as CHALPX sees them (expect big=10 little=10)
M=${MODEL_DIR:-/work/$USER/llm-models}/small.gguf
if [ -s "$M" ]; then
  GGML_CHALPX=1 GGML_CHALPX_LOG=1 build-chalpx/bin/llama-bench -m "$M" -p 0 -n 4 -r 1 -t 20 \
    -C 0xfffff --cpu-strict 1 2>&1 >/dev/null | grep -m1 "init n=" || echo "WARNING: no chalpx init line"
fi
ls -la build-*/bin/llama-bench build-*/bin/llama-completion build-pool/bin/llama-server spin
echo "build done ($REF)"
