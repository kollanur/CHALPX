#!/usr/bin/env bash
# Copyright (c) 2026 Bharath Kollanur
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

# Downloads the two GGUF models for Step 1. Run on any machine with internet
# (login node is fine: models go to shared /work). Safe to re-run.
set -u
MODEL_DIR=${MODEL_DIR:-/work/$USER/llm-models}
mkdir -p "$MODEL_DIR"
fetch() {  # fetch <target-name> <url> [<url> ...]  (tries each URL in turn)
  local out="$MODEL_DIR/$1"; shift
  if [ -s "$out" ]; then echo "have $out"; return 0; fi
  for u in "$@"; do
    echo "downloading $u"
    if curl -fL --retry 3 -o "$out.part" "$u"; then mv "$out.part" "$out"; echo "ok $out"; return 0; fi
  done
  rm -f "$out.part"; echo "FAILED: $out (try another source, see README)"; return 1
}
HF=https://huggingface.co
fetch small.gguf \
  $HF/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf \
  $HF/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf
fetch large.gguf \
  $HF/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF/resolve/main/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf \
  $HF/Qwen/Qwen2.5-7B-Instruct-GGUF/resolve/main/qwen2.5-7b-instruct-q4_k_m.gguf
ls -la "$MODEL_DIR"
