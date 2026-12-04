#!/usr/bin/env bash
# Copyright (c) 2026 Bharath Kollanur
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

# run-tests.sh: the correctness tests, on the Spark (aarch64) or an x86 node.
# Builds the code (same build folder as the benchmark scripts), runs every
# test program and check, and prints PASS / FAIL per test. The benchmark
# scripts never check results; this script is where that happens.
#
#   srun ... --exclusive --pty bash          (a whole node: the HPX tests use every core)
#   bash run-tests.sh                        (~10 minutes plus the build)
#
# Tests:
#   selftest        the runtime without HPX: layouts, split and graph runners, learners, plan files
#   learner_check   the quick learner (sticky.hpp) on a model machine: within 3% of the best plan
#   sites_check     the Clang plugin's loop and graph records in the binary (skipped without the plugin)
#   loops           chalpx_bench --check-only: every loop in every mode, each item once, serial result
#   programs        NAS (class S) + PolyBench (SMALL) in every CHALPX and HPX mode: the serial result, bit for bit
#   lulesh          the same for LULESH (s=16)
#   verify          NAS's own verification (class S) after a full run, CHALPX and HPX modes
#   omp, omp-verify the OpenMP versions: serial result, NAS verification   (skipped without OpenMP)
#   tbb, tbb-verify the oneTBB versions: the same                          (skipped without oneTBB)
#   exec            chalpx_bench --exec-check: HPX's for_loop / for_each / transform_reduce through the
#                   CHALPX executor give the serial result, bit for bit; an item that throws reaches the caller
#   llm3-identity   (--llm, Spark only) llama.cpp with CHALPX writes the same tokens as upstream
#   llm4-identity   (--llm, Spark only) the LLM as HPX tasks writes the same tokens as ggml's thread pool
#
# Options: --only=a,b (test names above), --llm (add the two LLM tests; needs the models, see llm/README.md),
#          --no-build (use the existing build folder)
# Environment: CHALPX_CXX, HPX_DIR, TBB_DIR, CHALPX_OMP_PREFIX (see README.md), CHALPX_RESULTS.
# Results: results/tests-<host>-<date>/ (one .txt per test, summary.txt); exit code 1 if any test failed.
set -u
here=$(cd "$(dirname "$0")" && pwd)
only=; llm=0; nobuild=0
for a in "$@"; do
  case $a in
    --only=*) only=${a#*=} ;;
    --llm) llm=1 ;;
    --no-build) nobuild=1 ;;
    -h|--help) sed -n '2,31p' "$0"; exit 0 ;;
    *) echo "unknown option $a (see: bash $0 --help)"; exit 1 ;;
  esac
done
arch=$(uname -m)
inst=/work/${USER:-$(id -un)}/install
out="${CHALPX_RESULTS:-$here/results}/tests-$(hostname)-$(date +%Y%m%d-%H%M)"
mkdir -p "$out"
echo "results go to $out"

# ---- toolchain (the same rules as scripts/arm-main.sh and scripts/x86-main.sh)
if [[ $arch == aarch64 ]]; then
  cxx=${CHALPX_CXX:-$inst/__llvm/bin/clang++}
  hpx_dir=${HPX_DIR:-$inst/__hpx-clang/lib/cmake/HPX}
  tbb_prefix=$inst/__tbb
  extra_cmake=()
  pools_exec=2
else
  is_x86_lib() {  # is_x86_lib <cmake dir>: libhpx next to it is an x86-64 ELF
    local root lib; root=$(cd "$1/../../.." 2>/dev/null && pwd) || return 1
    lib=$(ls "$root"/lib64/libhpx.so* "$root"/lib/libhpx.so* "$root"/lib64/libhpx_core.so* "$root"/lib/libhpx_core.so* 2>/dev/null | head -1)
    [[ -n $lib ]] || return 1
    python3 -c "import sys,struct; d=open(sys.argv[1],'rb').read(20); sys.exit(0 if d[:4]==b'\x7fELF' and struct.unpack('<H',d[18:20])[0]==62 else 1)" "$lib"
  }
  hpx_dir=${HPX_DIR:-}
  if [[ -z $hpx_dir ]]; then
    for d in "$inst"/__hpx_release_tcmalloc/lib64/cmake/HPX "$inst"/__hpx_release_tcmalloc/lib/cmake/HPX \
             "$inst"/__hpx/lib64/cmake/HPX "$inst"/__hpx/lib/cmake/HPX "$HOME"/HPX/lib64/cmake/HPX "$HOME"/HPX/lib/cmake/HPX; do
      [[ -f $d/HPXConfig.cmake ]] && is_x86_lib "$d" && { hpx_dir=$d; break; }
    done
  fi
  [[ -n $hpx_dir && -f $hpx_dir/HPXConfig.cmake ]] || { echo "no x86 HPX found (set HPX_DIR=<prefix>/lib64/cmake/HPX)"; exit 1; }
  hpx_cxx=$(sed -n '/^set(HPX_CXX_COMPILER$/{n;p}' "$hpx_dir/HPXConfig.cmake" | tr -d ' "')
  cxx=${CHALPX_CXX:-$hpx_cxx}
  for d in "$(dirname "$cxx")/../lib64" "$(dirname "$cxx")/../lib"; do
    [[ -e $d/libstdc++.so.6 ]] && { d=$(cd "$d" && pwd); export LD_LIBRARY_PATH="$d${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; break; }
  done
  tbb_prefix=$inst/__tbb-x86_64
  extra_cmake=(-DCHALPX_PLUGIN=${CHALPX_PLUGIN:-OFF} -DCHALPX_NATIVE=ON)
  pools_exec=1
fi
unset CXX
[[ -x $cxx ]] || { echo "no compiler at $cxx (set CHALPX_CXX=...)"; exit 1; }
[[ -d $hpx_dir ]] || { echo "no HPX at $hpx_dir (set HPX_DIR=...)"; exit 1; }
CMAKE=
for c in ${CMAKE_BIN:-} /usr/bin/cmake /usr/local/bin/cmake cmake; do
  "$c" --version >/dev/null 2>&1 && { CMAKE=$c; break; }
done
[[ -n $CMAKE ]] || { echo "no working cmake (try: deactivate, or CMAKE_BIN=/path/to/cmake)"; exit 1; }
gen=
for n in /usr/bin/ninja ninja; do
  "$n" --version >/dev/null 2>&1 && { gen="-G Ninja -DCMAKE_MAKE_PROGRAM=$(command -v $n)"; break; }
done
omp_prefix=${CHALPX_OMP_PREFIX:-$(cd "$(dirname "$cxx")/.." && pwd)}
omp_lib=$(ls "$omp_prefix"/lib/libomp.so "$omp_prefix"/lib64/libomp.so "$omp_prefix"/lib/*-linux-gnu/libomp.so 2>/dev/null | head -1)
omp_arg=
if [[ -n $omp_lib ]]; then
  omp_arg="-DCHALPX_OMP_PREFIX=$omp_prefix"
  export LD_LIBRARY_PATH="$(dirname "$omp_lib")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
tbb_cmake=${TBB_DIR:-}
if [[ -z $tbb_cmake ]]; then
  for d in "$tbb_prefix"/lib/cmake/TBB "$tbb_prefix"/lib64/cmake/TBB "$tbb_prefix"/lib/cmake/tbb; do
    [[ -f $d/TBBConfig.cmake ]] && { tbb_cmake=$d; break; }
  done
fi
tbb_arg=
if [[ -n $tbb_cmake ]]; then
  tbb_arg="-DTBB_DIR=$tbb_cmake"
  troot=$(cd "$tbb_cmake/../../.." && pwd)
  tlib=$(ls -d "$troot"/lib/libtbb.so "$troot"/lib64/libtbb.so 2>/dev/null | head -1)
  [[ -n $tlib ]] && export LD_LIBRARY_PATH="$(dirname "$tlib")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
else
  echo "   no oneTBB found (run a benchmark script once to build it, or set TBB_DIR): the tbb tests are skipped"
fi

# ---- build
B="$here/build-$arch"
if (( nobuild )) && [[ -x $B/chalpx_bench ]]; then
  echo "== build: using $B"
else
  echo "== build (CXX=$cxx, HPX_DIR=$hpx_dir)   ($(date +%H:%M:%S))"
  { "$CMAKE" -S "$here" -B "$B" $gen -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="$cxx" -DHPX_DIR="$hpx_dir" \
        ${extra_cmake[@]+"${extra_cmake[@]}"} $omp_arg $tbb_arg &&
    "$CMAKE" --build "$B" -j 16; } > "$out/build.txt" 2>&1 \
    || { echo "build failed, see $out/build.txt"; tail -30 "$out/build.txt"; exit 1; }
fi
{ echo "date: $(date -Is)"; uname -a; echo "nproc: $(nproc)"; "$cxx" --version | head -1
  echo "HPX_DIR: $hpx_dir"; echo "OpenMP: ${omp_lib:-compiler default}"; echo "TBB: ${tbb_cmake:-none}"; } > "$out/env.txt" 2>&1

# ---- tests
H="--hpx:threads=all"
small="--npb-class=S --poly-size=SMALL --run-steps=0 --reps=1 --rep-s=0.05 --learn-s=2"
CM="seq,graph,hpx-seq20,hpx-graph20,chalpx,chalpx-nopre,chalpx-nosteal,chalpx-norq"
export OMP_NUM_THREADS=$(nproc) OMP_PLACES=cores OMP_PROC_BIND=spread TBB_NUM_THREADS=$(nproc)
pass=0; fail=0; skip=0
: > "$out/summary.txt"
want() { [[ -z $only || ",$only," == *",$1,"* ]]; }
note() { printf '%-15s %s\n' "$1" "$2" | tee -a "$out/summary.txt"; }
t() {  # t <name> <command...>: PASS = exit code 0 and no FAIL / FAILED / WRONG line
  local name=$1; shift
  want "$name" || return 0
  if [[ ! -x $1 ]]; then note "$name" "skipped ($(basename "$1") not built)"; skip=$((skip+1)); return 0; fi
  echo "== $name   ($(date +%H:%M:%S))"
  timeout ${TEST_TIMEOUT:-1800} "$@" > "$out/$name.txt" 2>&1
  local rc=$?
  if (( rc == 0 )) && ! grep -q -E '\bFAIL(ED)?\b|\bWRONG\b' "$out/$name.txt"; then
    note "$name" "PASS"; pass=$((pass+1))
  else
    note "$name" "FAIL (exit code $rc; see $out/$name.txt)"; fail=$((fail+1))
    grep -E '\bFAIL(ED)?\b|\bWRONG\b' "$out/$name.txt" | head -5 | sed 's/^/     /'
  fi
  mv "$out"/*.csv "$out/csv/" 2>/dev/null
}
mkdir -p "$out/csv"

t selftest      "$B/selftest"
t learner_check "$B/learner_check"
plugin=0
if [[ -f $out/build.txt ]]; then grep -q 'CHALPX plugin: ON' "$out/build.txt" && plugin=1
else [[ $arch == aarch64 || ${CHALPX_PLUGIN:-OFF} == ON ]] && plugin=1; fi
if (( plugin )); then
  t sites_check "$B/sites_check"
else
  want sites_check && { note sites_check "skipped (built without the Clang plugin)"; skip=$((skip+1)); }
fi
t loops    "$B/chalpx_bench" $H --pools=1 --check-only --out="$out"
t programs "$B/chalpx_bench" $H --pools=1 --programs --suites=npb,poly $small --prog-modes=seq --check-modes=$CM --out="$out"
LULESH_S=16 t lulesh "$B/chalpx_bench" $H --pools=1 --programs --suites=lulesh $small --prog-modes=seq --check-modes=$CM --out="$out"
t verify   "$B/chalpx_bench" $H --pools=1 --programs --verify --suites=npb $small --no-check --prog-modes=chalpx,hpx-seq20 --out="$out"
t omp        "$B/omp_bench" --what=programs --suites=npb,poly $small --out="$out"
t omp-verify "$B/omp_bench" --what=programs --verify --suites=npb --npb-class=S --run-steps=0 --reps=1 --rep-s=0.05 --out="$out"
t tbb        "$B/tbb_bench" --what=programs --suites=npb,poly $small --out="$out"
t tbb-verify "$B/tbb_bench" --what=programs --verify --suites=npb --npb-class=S --run-steps=0 --reps=1 --rep-s=0.05 --out="$out"
t exec     "$B/chalpx_bench" $H --pools=$pools_exec --exec-check --out="$out"

# ---- the LLM tests (Spark, --llm): same tokens with and without CHALPX's changes
llm_identity() {  # llm_identity <name> <step folder> <run script>
  local name=$1 dir="$here/llm/$2" script=$3
  want "$name" || return 0
  echo "== $name   ($(date +%H:%M:%S))"
  ( cd "$dir" && { [[ -n ${LLM_NO_BUILD:-} ]] || bash ./build.sh; } && PARTS=identity bash "./$script" ) > "$out/$name.txt" 2>&1
  local d; d=$(ls -dt "$dir"/results/llm*-*/ 2>/dev/null | head -1)
  if [[ -n $d && -f $d/summary.md ]]; then
    mv "${d%/}" "$out/$name-run" && rm -f "${d%/}.tar.gz"
    note "$name" "ran: compare the token hashes in $out/$name-run/summary.md"
  else
    note "$name" "FAIL (no result; see $out/$name.txt)"; fail=$((fail+1))
  fi
}
if (( llm )); then
  if [[ $arch == aarch64 ]]; then
    llm_identity llm3-identity step3-chalpx run-step3.sh
    llm_identity llm4-identity step4-colo run-step4.sh
  else
    note llm "skipped (the LLM tests need the Spark)"
  fi
fi

echo "== $pass passed, $fail failed, $skip skipped   (summary: $out/summary.txt)" | tee -a "$out/summary.txt"
(( fail )) && exit 1
exit 0
