#!/usr/bin/env bash
# Copyright (c) 2026 Bharath Kollanur
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

# LLM Step 4 build, on the Spark node (aarch64): one CMake build of the CHALPX repository (two folders up) with
# llama.cpp (commit c82b798 + chalpx.patch) inside it, all with your clang:
#   chalpx_bench  CHALPX on HPX; --colo runs LULESH and (optionally) the LLM in the SAME process
#   omp_bench    the OpenMP baseline (LULESH --colo-s mode)
#   llm_drive    the LLM serving loop as a process of its own (ggml's thread pool, CHALPX by GGML_CHALPX)
# Toolchain as in the CHALPX repo: CHALPX_CXX (default /work/$USER/install/__llvm/bin/clang++),
# HPX_DIR (default /work/$USER/install/__hpx-clang/lib/cmake/HPX), libomp next to the clang.
# Usage: ./build.sh            (~10 min)
set -eu
cd "$(dirname "$0")"
here=$(pwd)
if [ "$(uname -m)" != "aarch64" ] && [ "${ANY_MACHINE:-0}" != 1 ]; then echo "run this on the Spark node, not on $(uname -m)"; exit 1; fi
inst=/work/$USER/install
cxx=${CHALPX_CXX:-$inst/__llvm/bin/clang++}
cc=$(dirname "$cxx")/clang
hpx_dir=${HPX_DIR:-$inst/__hpx-clang/lib/cmake/HPX}
[ -x "$cxx" ] || { echo "no compiler at $cxx (set CHALPX_CXX=...)"; exit 1; }
[ -x "$cc" ] || { echo "no C compiler at $cc"; exit 1; }
[ -d "$hpx_dir" ] || { echo "no HPX at $hpx_dir (set HPX_DIR=...)"; exit 1; }
unset CXX CC
CMAKE=
for c in ${CMAKE_BIN:-} /usr/bin/cmake /usr/local/bin/cmake cmake; do "$c" --version >/dev/null 2>&1 && { CMAKE=$c; break; }; done
[ -n "$CMAKE" ] || { echo "no working cmake (deactivate your venv, or CMAKE_BIN=...)"; exit 1; }

# llama.cpp: the Step 1 clone, exported at the commit, patched
REF=${LLAMA_REF:-c82b7988662405e595b2ac5ac4bafd2915606db8}
SRC=${LLAMA_SRC:-/work/$USER/llama.cpp}
LSRC=${CHALPX4_SRC:-/work/$USER/llama-chalpx4}
[ -d "$SRC/.git" ] || git clone https://github.com/ggml-org/llama.cpp "$SRC"
git -C "$SRC" cat-file -e "$REF^{commit}" 2>/dev/null || git -C "$SRC" fetch -q origin
rm -rf "$LSRC"; mkdir -p "$LSRC"
git -C "$SRC" archive "$REF" | tar -x -C "$LSRC"
( cd "$LSRC" && git apply "$here/chalpx.patch" )
echo "$REF" > llama-commit.txt

# libomp next to the clang (for omp_bench)
omp_prefix=${CHALPX_OMP_PREFIX:-$(cd "$(dirname "$cxx")/.." && pwd)}
omp_arg=
omp_lib=$(ls "$omp_prefix"/lib/libomp.so "$omp_prefix"/lib64/libomp.so "$omp_prefix"/lib/*-linux-gnu/libomp.so 2>/dev/null | head -1)
[ -n "$omp_lib" ] || omp_lib=$(find "$omp_prefix" -maxdepth 4 -name 'libomp.so' 2>/dev/null | head -1)
if [ -z "$omp_lib" ]; then
  echo "no libomp.so under $omp_prefix (needed for the OpenMP baseline omp_bench)."
  echo "  find it:  find /work/$USER/install -name 'libomp.so*'"
  echo "  then:     CHALPX_OMP_PREFIX=<the folder above its lib/> ./build.sh"
  exit 1
fi
echo "libomp: $omp_lib"
# CMake looks in <prefix>/lib, lib64 and lib/*-linux-gnu: give the prefix that holds it
case "$omp_lib" in
  */lib/*-linux-gnu/libomp.so) omp_prefix=${omp_lib%/lib/*} ;;
  *) omp_prefix=$(dirname "$(dirname "$omp_lib")") ;;
esac
omp_arg="-DCHALPX_OMP_PREFIX=$omp_prefix"

B=build-$(uname -m)
rm -rf "$B"
"$CMAKE" -S "$here/../.." -B "$B" -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="$cxx" \
  -DCMAKE_C_COMPILER="$cc" -DHPX_DIR="$hpx_dir" $omp_arg -DCHALPX_LLAMA_SRC="$LSRC" > build.txt 2>&1 \
  || { echo "cmake failed, see build.txt"; tail -30 build.txt; exit 1; }
"$CMAKE" --build "$B" -j 20 --target chalpx_bench omp_bench llm_drive >> build.txt 2>&1 \
  || { echo "build failed, see build.txt"; grep -m5 -E "error" build.txt; tail -20 build.txt; exit 1; }
grep -E "CHALPX plugin|OpenMP baselines|LLM co-run" build.txt | sed 's/^/   /' | head -5
ls -la "$B"/chalpx_bench "$B"/omp_bench "$B"/llm_drive
echo "build done ($REF + chalpx.patch $(md5sum chalpx.patch | cut -c1-8))"
