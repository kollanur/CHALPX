#!/usr/bin/env bash
# Copyright (c) 2026 Bharath Kollanur
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

# Step 1: stock llama.cpp on the GB10, CPU only. Run inside your Spark job, e.g.
#   srun -p spark -w <node> --exclusive -t 3:00:00 --pty bash
#   cd llm/step1-stock && ./build.sh && ./run-step1.sh
# Options (environment): MODEL_DIR (default /work/$USER/llm-models), PARTS="cores noise",
#   QUICK=1 (1 process, 1 repetition, small model only: ~10 min), PROCS_SMALL, PROCS_LARGE.
set -u
cd "$(dirname "$0")"
MODEL_DIR=${MODEL_DIR:-/work/$USER/llm-models}
PARTS=${PARTS:-"cores noise"}
QUICK=${QUICK:-0}
PROCS_SMALL=${PROCS_SMALL:-3}; PROCS_LARGE=${PROCS_LARGE:-2}
REPS_SMALL=3; REPS_LARGE=2
MODELS="small large"
if [ "$QUICK" = 1 ]; then PROCS_SMALL=1; PROCS_LARGE=1; REPS_SMALL=1; MODELS="small"; fi
OMP=build-omp/bin/llama-bench; POOL=build-pool/bin/llama-bench
for f in $OMP $POOL ./spin; do [ -x "$f" ] || { echo "missing $f: run ./build.sh first"; exit 1; }; done
for m in $MODELS; do [ -s "$MODEL_DIR/$m.gguf" ] || { echo "missing $MODEL_DIR/$m.gguf: run ./get-models.sh"; exit 1; }; done

# --- core map, read from the machine (MIDR part: 0xd85 = X925 big, 0xd87 = A725 LITTLE) ---
BIG=""; LIT=""
while read -r n part; do
  case "$part" in 0xd85) BIG="$BIG $n";; 0xd87) LIT="$LIT $n";; esac
done < <(awk -F: '/^processor/{gsub(/ /,"",$2); p=$2} /CPU part/{gsub(/ /,"",$2); print p, $2}' /proc/cpuinfo)
[ -n "${BIG_CPUS:-}" ] && BIG=$BIG_CPUS; [ -n "${LITTLE_CPUS:-}" ] && LIT=$LITTLE_CPUS   # override (testing only)
BIG=$(echo $BIG | tr ' ' '\n' | sort -n | tr '\n' ' '); LIT=$(echo $LIT | tr ' ' '\n' | sort -n | tr '\n' ' ')
[ $(echo $BIG | wc -w) = 10 ] && [ $(echo $LIT | wc -w) = 10 ] || { echo "expected 10 big + 10 LITTLE, got big=[$BIG] LITTLE=[$LIT]"; exit 1; }
list() { echo "$@" | tr ' ' ','; }
mask() { local m=0; for c in "$@"; do m=$(( m | (1 << c) )); done; printf '0x%X' $m; }
B=($BIG); L=($LIT)
ALL="$BIG $LIT"
BIG5="${B[0]} ${B[1]} ${B[2]} ${B[5]} ${B[6]}"; LIT5="${L[0]} ${L[1]} ${L[2]} ${L[5]} ${L[6]}"   # both clusters
NB_BIG=17; NB_LIT=12          # the neighbour cores (one big, one LITTLE)
NB_LLAMA="12 17"              # a second llama.cpp on one LITTLE + one big core

# --- configurations: name | binary | threads | taskset cpus | extra llama-bench args | "main" core ---
# omp-* : stock build, OpenMP threads, only the process's core set is restricted (taskset)
# pool-*: ggml thread pool, each thread pinned (--cpu-mask, --cpu-strict 1); thread 0 = main thread on the first core of the mask
declare -a CORES_CFG=(
 "omp-all20|$OMP|20|$(list $ALL)||"
 "omp-all16|$OMP|16|$(list $ALL)||"
 "omp-all14|$OMP|14|$(list $ALL)||"
 "omp-all12|$OMP|12|$(list $ALL)||"
 "omp-big10|$OMP|10|$(list $BIG)||"
 "omp-little10|$OMP|10|$(list $LIT)||"
 "pool-all20|$POOL|20|$(list $ALL)|-C $(mask $ALL) --cpu-strict 1|$(echo $ALL | tr ' ' '\n' | sort -n | head -1)"
 "pool-big10|$POOL|10|$(list $BIG)|-C $(mask $BIG) --cpu-strict 1|${B[0]}"
 "pool-little10|$POOL|10|$(list $LIT)|-C $(mask $LIT) --cpu-strict 1|${L[0]}"
 "pool-mix5+5|$POOL|10|$(list $BIG5 $LIT5)|-C $(mask $BIG5 $LIT5) --cpu-strict 1|$(echo $BIG5 $LIT5 | tr ' ' '\n' | sort -n | head -1)"
)
NOISE_CFG_NAMES="omp-all20 omp-big10 pool-all20 pool-big10"   # small model
NOISE_CFG_LARGE="omp-all20 pool-big10"                         # large model (time)
NOISE_PROCS_LARGE=${NOISE_PROCS_LARGE:-1}
NOISES="spin-big spin-big+little spin-main llama-2core"

HOST=$(hostname -s); STAMP=$(date -u +%Y%m%d-%H%M)
OUT=results/llm1-$HOST-$STAMP; mkdir -p $OUT/raw
{
  echo "host $HOST  start $(date -u)  kernel $(uname -r)"
  echo "big: $BIG"; echo "LITTLE: $LIT"
  echo "llama.cpp commit: $(cat llama-commit.txt 2>/dev/null)"
  ldd $OMP | grep -E "gomp|libomp" || echo "omp build: no OpenMP library linked"
  for m in $MODELS; do echo "model $m: $(ls -la $MODEL_DIR/$m.gguf)"; done
  echo "PARTS=$PARTS QUICK=$QUICK PROCS_SMALL=$PROCS_SMALL PROCS_LARGE=$PROCS_LARGE REPS_SMALL=$REPS_SMALL REPS_LARGE=$REPS_LARGE"
} | tee $OUT/info.txt

# refuse to start on a busy node (same rule as the benchmark scripts)
busy=$(ps -eo pcpu=,pid=,user=,comm= --sort=-pcpu | awk '$1>=30' | head -5)
if [ -n "$busy" ]; then echo "node is busy, not starting:"; echo "$busy"; exit 1; fi
ps -eo pcpu=,pid=,user=,comm= --sort=-pcpu | head -8 > $OUT/top-at-start.txt

NBPIDS=""
# Every neighbour runs in its own process group (setsid), so stopping it also stops any
# llama-bench it started; then we wait until nothing of it is left before the next measurement.
stop_nb() {
  local q
  for q in $NBPIDS; do kill -TERM -- -"$q" 2>/dev/null; done
  for q in $NBPIDS; do while kill -0 -- -"$q" 2>/dev/null; do sleep 0.2; done; done
  NBPIDS=""; sleep 1
}
trap 'stop_nb; exit 1' INT TERM
spawn() { setsid "$@" > /dev/null 2>&1 < /dev/null & NBPIDS="$NBPIDS $!"; }
start_nb() {  # start_nb <noise> <main core of this config>
  case "$1" in
    quiet) ;;
    spin-big) spawn taskset -c $NB_BIG ./spin;;
    spin-big+little) spawn taskset -c $NB_BIG ./spin; spawn taskset -c $NB_LIT ./spin;;
    spin-main) spawn taskset -c "$2" ./spin;;
    llama-2core) spawn bash -c "while :; do taskset -c $(list $NB_LLAMA) $POOL -m $MODEL_DIR/small.gguf -p 0 -n 64 -r 3 -t 2 \
                     -C $(mask $NB_LLAMA) --cpu-strict 1 -ngl 0 -o jsonl >> $OUT/raw/neighbour-llama.jsonl 2>/dev/null; done"
                 sleep 3;;
  esac
}
# before any measurement: no stray neighbour from an earlier, interrupted run
if pgrep -u "$(id -un)" -x spin >/dev/null || pgrep -u "$(id -un)" -f "neighbour-llama" >/dev/null; then
  echo "stray neighbour processes from an earlier run are still alive; stop them first:"; pgrep -a -u "$(id -un)" -f "spin|neighbour-llama"; exit 1
fi

run_one() {  # run_one <part> <proc#> <model> <reps> <noise> <cfg line>
  local part=$1 proc=$2 model=$3 reps=$4 noise=$5 cfg=$6
  IFS='|' read -r name bin thr cpus extra main <<< "$cfg"
  if [ "$noise" = spin-main ] && [ -z "$main" ]; then return; fi      # main core only known when pinned
  local tag="$part|$model|$name|$noise|$proc"
  local f="$OUT/raw/$(echo "$part-$model-$name-$noise-p$proc" | tr '|+' '_p').jsonl"
  start_nb "$noise" "$main"
  # shellcheck disable=SC2086
  timeout 1800 taskset -c "$cpus" $bin -m "$MODEL_DIR/$model.gguf" -p 512 -n 128 -r "$reps" -t "$thr" -ngl 0 $extra -o jsonl \
      > "$f.tmp" 2> "$f.err" &
  local bp=$!
  # log where the main thread and the other threads actually run (sampled every 2 s)
  ( sleep 4; while kill -0 $bp 2>/dev/null; do
      bpid=$(pgrep -P $bp llama-bench | head -1); [ -z "$bpid" ] && bpid=$bp
      echo "$(date +%s) main=$(awk '{print $39}' /proc/$bpid/stat 2>/dev/null) threads=$(ls /proc/$bpid/task 2>/dev/null | wc -l)"
      sleep 2; done ) > "$f.cpu" 2>/dev/null &
  local mp=$!
  wait $bp; local rc=$?
  kill $mp 2>/dev/null; wait $mp 2>/dev/null
  stop_nb
  awk -v t="$tag" '{print t"\t"$0}' "$f.tmp" > "$f"; rm -f "$f.tmp"
  printf '%-6s %-5s %-14s %-16s p%s rc=%s  %s\n' "$part" "$model" "$name" "$noise" "$proc" "$rc" \
     "$(grep -o '"avg_ts": [0-9.]*' "$f" | awk '{printf "%.1f ", $2}') tok/s (pp, tg)" | tee -a $OUT/progress.txt
}

rotate() { local k=$1; shift; local a=("$@"); local n=${#a[@]}; for ((i=0;i<n;i++)); do echo "${a[$(( (i+k) % n ))]}"; done; }

T0=$(date +%s)
for model in $MODELS; do
  if [ $model = small ]; then procs=$PROCS_SMALL; reps=$REPS_SMALL; else procs=$PROCS_LARGE; reps=$REPS_LARGE; fi
  for ((p=1; p<=procs; p++)); do
    if [[ " $PARTS " == *" cores "* ]]; then
      mapfile -t order < <(rotate $p "${CORES_CFG[@]}")
      for cfg in "${order[@]}"; do run_one cores $p $model $reps quiet "$cfg"; done
    fi
    if [[ " $PARTS " == *" noise "* ]]; then
      if [ $model = large ]; then names=$NOISE_CFG_LARGE; [ $p -gt $NOISE_PROCS_LARGE ] && continue; else names=$NOISE_CFG_NAMES; fi
      for cfg in "${CORES_CFG[@]}"; do
        nm=${cfg%%|*}; [[ " $names " == *" $nm "* ]] || continue
        run_one noise $p $model $reps quiet "$cfg"
        for nz in $NOISES; do run_one noise $p $model $reps $nz "$cfg"; done
      done
    fi
  done
done
echo "total $(( ($(date +%s)-T0)/60 )) min" | tee -a $OUT/info.txt
ps -eo pcpu=,pid=,user=,comm= --sort=-pcpu | head -8 > $OUT/top-at-end.txt
python3 analyze_step1.py $OUT | tee $OUT/summary.md
tar czf $OUT.tar.gz -C results $(basename $OUT)
echo "results: $OUT.tar.gz"
