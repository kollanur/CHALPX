#!/usr/bin/env bash
# Copyright (c) 2026 Bharath Kollanur
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

# run-benchmarks-arm.sh: every benchmark on the NVIDIA DGX Spark (GB10, aarch64,
# 10 Cortex-X925 + 10 Cortex-A725), in one go. Builds the code, runs all
# benchmark groups one after the other in fresh processes, and saves the
# results in results/. Results only: no correctness checks (see run-tests.sh).
#
#   srun -p <spark partition> -w <node> -N 1 --exclusive --time=8:00:00 --pty bash
#   nohup bash run-benchmarks-arm.sh > run-benchmarks-arm.txt 2>&1 &
#   tail -f run-benchmarks-arm.txt
#
# About 6 hours without the LLM steps, about 10 hours with them.
#
# Steps (in this order):
#   main      scripts/arm-main.sh      quiet node (NAS B, PolyBench LARGE, all runtimes), busy big core,
#                                      busy big + LITTLE core, busy core under the caller, late neighbour (~3 h)
#   extras    scripts/arm-extras.sh    real neighbour programs, other core mixes, threshold sweep,
#                                      loop-call overhead (~1.5 h)
#   tbb       scripts/arm-tbb.sh       oneTBB core-type arenas (tbb-big, tbb-types), 8+2 / 2+8 mixes (~40 min)
#   lulesh    scripts/arm-lulesh.sh    LULESH quiet / sizes / neighbours, run-queue window cost (~50 min)
#   overhead  scripts/arm-overhead.sh  loop-call cost next to HPX's for_loop and fork_join_executor,
#                                      code versions on big vs LITTLE (~5 min)
#   llm1      llm/step1-stock          stock llama.cpp on the GB10 (~1.5 h)          } only with --with-llm
#   llm3      llm/step3-chalpx          CHALPX inside llama.cpp (~85 min)               } or when named in
#   llm4      llm/step4-colo           LULESH + LLM service in one HPX process (~2 h) } --only=
#
# Options:
#   --quick          every step at tiny sizes (a few minutes; checks the setup, the numbers mean nothing)
#   --only=a,b       run only these steps (names above), e.g. --only=main,lulesh
#   --with-llm       also run llm1, llm3, llm4 (downloads llama.cpp, two models and a trace once;
#                    needs internet the first time)
# Environment: CHALPX_CXX, HPX_DIR, TBB_DIR, CHALPX_OMP_PREFIX (toolchain, see README.md),
#   CHALPX_RESULTS (results folder, default ./results), REPS (fewer processes per case),
#   IGNORE_BUSY=1 (run even if another process already keeps a core busy).
# Stop: pkill -f run-benchmarks-arm.sh; pkill -f 'scripts/arm-'; pkill -f run-step; pkill -f chalpx_bench; pkill -f "while :"
set -u
here=$(cd "$(dirname "$0")" && pwd)
export USER=${USER:-$(id -un)}
only=; llm=0; quick=0; pass=()
for a in "$@"; do
  case $a in
    --only=*) only=${a#*=} ;;
    --with-llm) llm=1 ;;
    --quick) quick=1; pass+=("$a") ;;
    --any-machine) pass+=("$a") ;;
    -h|--help) sed -n '2,36p' "$0"; exit 0 ;;
    *) echo "unknown option $a (see: bash $0 --help)"; exit 1 ;;
  esac
done
if [[ -z $only ]]; then
  only=main,extras,tbb,lulesh,overhead
  (( llm )) && only=$only,llm1,llm3,llm4
fi
if [[ $(uname -m) != aarch64 ]] && [[ " ${pass[*]:-} " != *" --any-machine "* ]]; then
  echo "STOP: this is $(uname -m) ($(hostname)), not the Spark (aarch64). For x86 use run-benchmarks-x86.sh."
  exit 1
fi
export CHALPX_RESULTS=${CHALPX_RESULTS:-$here/results}
mkdir -p "$CHALPX_RESULTS/logs"
start=$(date +%s); built=0
echo "run-benchmarks-arm: steps $only; results in $CHALPX_RESULTS   ($(date '+%F %T'), $(hostname))"

# ---- the CHALPX benchmark groups (each builds into build-aarch64/ the first time, then reuses it)
for step in main:arm-main.sh extras:arm-extras.sh tbb:arm-tbb.sh lulesh:arm-lulesh.sh overhead:arm-overhead.sh; do
  n=${step%%:*}; s=${step#*:}
  [[ ",$only," == *",$n,"* ]] || continue
  log="$CHALPX_RESULTS/logs/$n-arm.txt"
  echo "==== $n ($s) $(date '+%F %T')   log: $log"
  if (( built )); then reuse=1; else reuse=; fi
  CHALPX_REUSE_BUILD=$reuse bash "$here/scripts/$s" ${pass[@]+"${pass[@]}"} > "$log" 2>&1
  rc=$?
  grep -q -E "^results go to" "$log" && ! grep -q -E "build failed|^no compiler|^no HPX|^no working cmake" "$log" && built=1
  grep -E "^results go to|^send back|STOP|build failed|^no " "$log" | sed 's/^/   /'
  (( rc )) && { echo "   $n ended with exit code $rc (see the log); its last lines:"; tail -3 "$log" | sed 's/^/     /'; }
done

# ---- the LLM steps (llama.cpp next to CHALPX)
llm_step() {  # llm_step <name> <folder> <run script> [VAR=value ...]
  local n=$1 dir="$here/llm/$2" script=$3; shift 3
  local log="$CHALPX_RESULTS/logs/$n-arm.txt"
  echo "==== $n (llm/$(basename "$dir")) $(date '+%F %T')   log: $log"
  local q=0; (( quick )) && q=1
  (
    cd "$dir" || exit 1
    echo "== build   ($(date +%H:%M:%S))"
    bash ./build.sh || { echo "build failed"; exit 1; }
    echo "== run   ($(date +%H:%M:%S))"
    env QUICK=$q "$@" bash "./$script"
  ) > "$log" 2>&1
  local rc=$?
  # move the step's newest results folder and .tar.gz into the results folder
  local d; d=$(ls -dt "$dir"/results/llm*-*/ 2>/dev/null | head -1)
  if [[ -n $d ]]; then
    d=${d%/}
    mv "$d" "$CHALPX_RESULTS/" && [[ -f $d.tar.gz ]] && mv "$d.tar.gz" "$CHALPX_RESULTS/"
    echo "   results: $CHALPX_RESULTS/$(basename "$d")"
  fi
  grep -E "build failed|^missing|STOP" "$log" | sed 's/^/   /' | head -3
  (( rc )) && echo "   $n ended with exit code $rc (see the log)"
  return 0
}
if [[ ",$only," == *",llm"* ]]; then
  MD=${MODEL_DIR:-/work/$USER/llm-models}; TR=${TRACE:-/work/$USER/llm-traces/azure_conv.csv}
  if [[ ! -s $MD/small.gguf || ! -s $MD/large.gguf ]]; then
    echo "==== llm: downloading the two models into $MD (once)"
    MODEL_DIR=$MD bash "$here/llm/step1-stock/get-models.sh" > "$CHALPX_RESULTS/logs/llm-models.txt" 2>&1 \
      || echo "   model download failed (no internet on this node? run llm/step1-stock/get-models.sh on a login node)"
  fi
  if [[ ! -s $TR ]]; then
    echo "==== llm: downloading the Azure LLM trace (once)"
    bash "$here/llm/step3-chalpx/get-trace.sh" > "$CHALPX_RESULTS/logs/llm-trace.txt" 2>&1 \
      || echo "   trace download failed (step 3 then uses seeded Poisson arrivals)"
  fi
  export MODEL_DIR=$MD TRACE=$TR
  [[ ",$only," == *",llm1,"* ]] && llm_step llm1 step1-stock run-step1.sh PARTS="cores noise"
  [[ ",$only," == *",llm3,"* ]] && llm_step llm3 step3-chalpx run-step3.sh PARTS="small large solo" QUICK_PARTS="small solo"
  [[ ",$only," == *",llm4,"* ]] && llm_step llm4 step4-colo run-step4.sh PARTS="diag final"
fi

# ---- one file with every summary
sum="$CHALPX_RESULTS/SUMMARY-arm.md"
{ echo "# CHALPX on the DGX Spark: all results ($(date '+%F %T'), $(hostname))"; echo
  for d in main extras tbb lulesh overhead llm1 llm3 llm4; do
    for f in "$CHALPX_RESULTS"/$d-*/; do
      [[ -d $f ]] || continue
      for m in "$f"*summary*.md; do [[ -f $m ]] && { echo; echo "<!-- $m -->"; cat "$m"; }; done
    done
  done; } > "$sum"
echo "==== done in $(( ($(date +%s) - start) / 60 )) min. Results: $CHALPX_RESULTS   Tables: $sum"
