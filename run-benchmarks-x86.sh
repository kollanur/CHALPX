#!/usr/bin/env bash
# Copyright (c) 2026 Bharath Kollanur
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

# run-benchmarks-x86.sh: every benchmark on a symmetric x86 server (every core
# the same, SMT off; e.g. 2x AMD EPYC 7352, 48 cores), in one go.
# Builds the code, runs all benchmark groups in fresh processes, and saves the
# results in results/. Results only: no correctness checks (see run-tests.sh).
#
#   srun -p <x86 partition> -w <node> -N 1 --exclusive --time=4:00:00 --pty bash
#   module load gcc/14.2.0          # if HPX was built with it (the scripts find HPX's compiler)
#   nohup bash run-benchmarks-x86.sh > run-benchmarks-x86.txt 2>&1 &
#   tail -f run-benchmarks-x86.txt
#
# About 2 hours. Steps (in this order):
#   main      scripts/x86-main.sh    quiet node (NAS, PolyBench, LULESH), one busy core, one busy core
#                                    per socket, late neighbour, loop-call overhead (~1.5 h)
#   caller    scripts/x86-caller.sh  busy core under the caller (chalpx vs chalpx-norq),
#                                    syr2k / fdtd-2d with and without NUMA interleaving (~30 min)
#
# Options:
#   --quick          every step at tiny sizes (a few minutes; checks the setup, the numbers mean nothing)
#   --only=a,b       run only these steps (main, caller)
# Environment: HPX_DIR (default: the first x86 HPX in /work/$USER/install or ~/HPX), CHALPX_CXX
#   (default: the compiler HPX was built with), TBB_DIR, CHALPX_OMP_PREFIX, CHALPX_RESULTS, REPS,
#   IGNORE_BUSY=1, ALLOW_SMT=1, CPU_A / CPU_B (the busy cores).
# Stop: pkill -f run-benchmarks-x86.sh; pkill -f 'scripts/x86-'; pkill -f chalpx_bench; pkill -f "while :"
set -u
here=$(cd "$(dirname "$0")" && pwd)
export USER=${USER:-$(id -un)}
only=main,caller; pass=()
for a in "$@"; do
  case $a in
    --only=*) only=${a#*=} ;;
    --quick|--any-machine) pass+=("$a") ;;
    -h|--help) sed -n '2,25p' "$0"; exit 0 ;;
    *) echo "unknown option $a (see: bash $0 --help)"; exit 1 ;;
  esac
done
if [[ $(uname -m) != x86_64 ]] && [[ " ${pass[*]:-} " != *" --any-machine "* ]]; then
  echo "STOP: this is $(uname -m) ($(hostname)), not x86_64. For the Spark use run-benchmarks-arm.sh."
  exit 1
fi
export CHALPX_RESULTS=${CHALPX_RESULTS:-$here/results}
mkdir -p "$CHALPX_RESULTS/logs"
start=$(date +%s); built=0
echo "run-benchmarks-x86: steps $only; results in $CHALPX_RESULTS   ($(date '+%F %T'), $(hostname))"
for step in main:x86-main.sh caller:x86-caller.sh; do
  n=${step%%:*}; s=${step#*:}
  [[ ",$only," == *",$n,"* ]] || continue
  log="$CHALPX_RESULTS/logs/$n-x86.txt"
  echo "==== $n ($s) $(date '+%F %T')   log: $log"
  if (( built )); then reuse=1; else reuse=; fi
  CHALPX_REUSE_BUILD=$reuse bash "$here/scripts/$s" ${pass[@]+"${pass[@]}"} > "$log" 2>&1
  rc=$?
  grep -q -E "^results go to" "$log" && ! grep -q -E "build failed|^no x86 HPX|^no working cmake" "$log" && built=1
  grep -E "^results go to|^send back|STOP|build failed|^no " "$log" | sed 's/^/   /'
  (( rc )) && { echo "   $n ended with exit code $rc (see the log); its last lines:"; tail -3 "$log" | sed 's/^/     /'; }
done
sum="$CHALPX_RESULTS/SUMMARY-x86.md"
{ echo "# CHALPX on a symmetric x86 server: all results ($(date '+%F %T'), $(hostname))"; echo
  for d in x86-main x86-caller; do
    for f in "$CHALPX_RESULTS"/$d-*/; do
      [[ -d $f ]] || continue
      for m in "$f"*summary*.md; do [[ -f $m ]] && { echo; echo "<!-- $m -->"; cat "$m"; }; done
    done
  done; } > "$sum"
echo "==== done in $(( ($(date +%s) - start) / 60 )) min. Results: $CHALPX_RESULTS   Tables: $sum"
