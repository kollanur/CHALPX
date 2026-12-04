#!/usr/bin/env bash
# Copyright (c) 2026 Bharath Kollanur
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

# LLM Step 4: an LLM serving requests beside a simulation (LULESH) on the GB10, CPU only.
#   srun -p spark -w <node> --exclusive -t 2:00:00 --pty bash
#   cd llm/step4-colo && ./build.sh && ./run-step4.sh
# Every co-run case runs the LLM (requests at the Azure trace's arrival times) and LULESH at the same time:
#   two processes (what one can do today)
#     2p-shared      LULESH with OpenMP on 20 threads  +  llama.cpp pinned on 20 cores
#     2p-shared-dyn  the same, OpenMP dynamic schedule
#     2p-nice        the same, LULESH at nice 19
#     2p-split       LULESH with OpenMP on the 10 LITTLE cores  +  llama.cpp on the 10 big cores (static split)
#     2p-chalpx       LULESH under CHALPX (20 cores)  +  llama.cpp with CHALPX (20 cores): both adapt, nobody coordinates
#   one process (CHALPX on HPX: llama.cpp's graphs are HPX tasks, the runtime lends cores per request)
#     1p-big / 1p-little / 1p-all   the LLM borrows that core set while it serves a request
#     1p-auto        the runtime learns which set to lend: the best expected sum (queueing model, see chalpx_bench)
#   diagnostics (part diag): sim-hold-big   CHALPX LULESH with the big cores lent the whole run, no LLM
#                            sim-omp-little OpenMP LULESH on the 10 LITTLE cores alone
#   alone: sim-chalpx, sim-omp (LULESH), llm-all, llm-big (the LLM) - the 1.00x references
# Parts: identity, small (Llama 3.2 1B, all cases), large (Llama 3.1 8B, main cases) (~45 min);
#        diag + sweep (1B at RATES req/s: llm-all, 2p-split, 1p-big, 1p-auto) (~35 min)
#        diag + final = the default (~2 h): final = FINAL_REPS (3) repeats of the 1B sweep with FINAL_CASES:
#        llm-all, 2p-split, 2p-split-chalpx (CHALPX LULESH on LITTLE), 1p-auto, 1p-auto-nomem (no plan memory)
# Options: MODEL_DIR, TRACE, RATE_S (0.5 req/s), RATE_L (0.1), DUR_S (90 s), DUR_L (150 s), LULESH_S (48),
#          PARTS ("diag sweep"), RATES ("0.1 0.25 0.5"), SWEEP_CASES, QUICK=1 (short runs)
set -u
set +m
cd "$(dirname "$0")"
here=$(pwd)
MODEL_DIR=${MODEL_DIR:-/work/${USER:-$(id -un)}/llm-models}
TRACE=${TRACE:-/work/${USER:-$(id -un)}/llm-traces/azure_conv.csv}
RATE_S=${RATE_S:-0.5}; RATE_L=${RATE_L:-0.1}
DUR_S=${DUR_S:-90}; DUR_L=${DUR_L:-150}
GRACE=${GRACE:-30}
export LULESH_S=${LULESH_S:-48}
PARTS=${PARTS:-"diag final"}
RATES=${RATES:-"0.1 0.25 0.5"}
SWEEP_CASES=${SWEEP_CASES:-"llm-all 2p-split 1p-big 1p-auto"}
FINAL_CASES=${FINAL_CASES:-"llm-all 2p-split 2p-split-chalpx 1p-auto 1p-auto-nomem"}
QUICK=${QUICK:-0}
CASES_S="sim-chalpx sim-omp llm-all llm-big 2p-shared 2p-shared-dyn 2p-nice 2p-split 2p-chalpx 1p-big 1p-little 1p-all 1p-auto"
CASES_L="llm-all llm-big 2p-shared 2p-split 2p-chalpx 1p-big 1p-auto"
if [ "$QUICK" = 1 ]; then DUR_S=30; GRACE=15; PARTS=${QUICK_PARTS:-"identity diag final"}; FINAL_REPS=${FINAL_REPS:-1}
  CASES_S="sim-chalpx sim-omp llm-all 2p-shared 2p-split 2p-chalpx 1p-big 1p-auto"; fi
B=$here/build-$(uname -m)
for f in $B/chalpx_bench $B/omp_bench $B/llm_drive; do [ -x "$f" ] || { echo "missing $f: run ./build.sh first"; exit 1; }; done
for m in small large; do [ -s "$MODEL_DIR/$m.gguf" ] || { echo "missing $MODEL_DIR/$m.gguf (Step 1's get-models.sh)"; exit 1; }; done
[ -s "$TRACE" ] || echo "note: no trace at $TRACE (Step 3's get-trace.sh): seeded Poisson arrivals instead"
inst=/work/${USER:-$(id -un)}/install
omp_lib=$(ls ${CHALPX_OMP_PREFIX:-$inst/__llvm}/lib/libomp.so ${CHALPX_OMP_PREFIX:-$inst/__llvm}/lib/*-linux-gnu/libomp.so 2>/dev/null | head -1)
[ -n "$omp_lib" ] && export LD_LIBRARY_PATH="$(dirname "$omp_lib")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# --- core map (MIDR part: 0xd85 = X925 big, 0xd87 = A725 LITTLE) ---
BIG=""; LIT=""
while read -r n part; do
  case "$part" in 0xd85) BIG="$BIG $n";; 0xd87) LIT="$LIT $n";; esac
done < <(awk -F: '/^processor/{gsub(/ /,"",$2); p=$2} /CPU part/{gsub(/ /,"",$2); print p, $2}' /proc/cpuinfo)
[ -n "${BIG_CPUS:-}" ] && BIG=$BIG_CPUS; [ -n "${LITTLE_CPUS:-}" ] && LIT=$LITTLE_CPUS   # override (testing only)
BIG=$(echo $BIG | tr ' ' '\n' | sort -n | tr '\n' ' '); LIT=$(echo $LIT | tr ' ' '\n' | sort -n | tr '\n' ' ')
NBIG=$(echo $BIG | wc -w); NLIT=$(echo $LIT | wc -w)
[ "${ALLOW_ANY:-0}" = 1 ] || { [ $NBIG = 10 ] && [ $NLIT = 10 ] || { echo "expected 10 big + 10 LITTLE, got big=[$BIG] LITTLE=[$LIT]"; exit 1; }; }
list() { echo "$@" | tr ' ' ','; }
ALL=$(echo $BIG $LIT | tr ' ' '\n' | sort -n | tr '\n' ' ')
NALL=$(echo $ALL | wc -w)
places() { local p="" c; for c in "$@"; do p="$p{$c},"; done; echo "${p%,}"; }
if [ "${ALLOW_ANY:-0}" = 1 ] && [ -n "${BIG_CPUS:-}" ]; then
  export CHALPX="big=$(list $BIG);little=$(list $LIT)" GGML_CHALPX_BIG=$(list $BIG); fi

HOST=$(hostname -s); STAMP=$(date -u +%Y%m%d-%H%M)
OUT=$here/results/llm4-$HOST-$STAMP; mkdir -p $OUT/raw
{
  echo "host $HOST  start $(date -u)  kernel $(uname -r)"
  echo "big: $BIG"; echo "LITTLE: $LIT"
  echo "llama.cpp commit: $(cat llama-commit.txt 2>/dev/null)  chalpx.patch md5: $(md5sum chalpx.patch | cut -c1-32)"
  for m in small large; do echo "model $m: $(ls -la $MODEL_DIR/$m.gguf)"; done
  echo "trace: $(ls -la $TRACE 2>/dev/null || echo none)"
  echo "RATE_S=$RATE_S RATE_L=$RATE_L DUR_S=$DUR_S DUR_L=$DUR_L GRACE=$GRACE LULESH_S=$LULESH_S QUICK=$QUICK PARTS=$PARTS"
  echo "RATES=$RATES SWEEP_CASES=$SWEEP_CASES FINAL_CASES=$FINAL_CASES FINAL_REPS=${FINAL_REPS:-3}"
  echo "cases small: $CASES_S"; echo "cases large: $CASES_L"
} | tee $OUT/info.txt

busy=$(ps -eo pcpu=,pid=,user=,comm= --sort=-pcpu | awk '$1>=30' | head -5)
if [ -n "$busy" ] && [ "${IGNORE_BUSY:-0}" != 1 ]; then echo "node is busy, not starting (IGNORE_BUSY=1 to run anyway):"; echo "$busy"; exit 1; fi
ps -eo pcpu=,pid=,user=,comm= --sort=-pcpu | head -8 > $OUT/top-at-start.txt

PIDS=""
stop_all() { local q; for q in $PIDS; do kill -TERM -- -"$q" 2>/dev/null; done
  for q in $PIDS; do local n=0; while kill -0 -- -"$q" 2>/dev/null; do sleep 0.2; n=$((n+1)); [ $n = 100 ] && kill -KILL -- -"$q" 2>/dev/null; done; done; PIDS=""; }
trap 'stop_all; exit 1' INT TERM
HPXA="--hpx:threads=all --pools=1"
HCOLO="--colo --programs=lulesh --suites=lulesh --prog-modes=chalpx --learn-s=20 --no-check"
OMPENV="OMP_NUM_THREADS=$NALL OMP_PLACES=cores OMP_PROC_BIND=spread OMP_WAIT_POLICY=active"
OMPLIT="OMP_NUM_THREADS=$NLIT OMP_PLACES=$(places $LIT) OMP_PROC_BIND=close OMP_WAIT_POLICY=active"

# sim_bg <kind> <file prefix> <seconds> <extra env/prefix>: LULESH in the background, ready file when warm
sim_bg() {
  local kind=$1 f=$2 s=$3 pre=${4:-}
  rm -f $f.ready
  case $kind in
    omp)     setsid env $OMPENV $pre $B/omp_bench --programs=lulesh --suites=lulesh --modes=omp-aid-static --colo-s=$s \
                 --colo-out=$f.steps --colo-ready=$f.ready > $f.sim.txt 2>&1 < /dev/null & ;;
    omp-dyn) setsid env $OMPENV $pre $B/omp_bench --programs=lulesh --suites=lulesh --modes=omp-dynamic --colo-s=$s \
                 --colo-out=$f.steps --colo-ready=$f.ready > $f.sim.txt 2>&1 < /dev/null & ;;
    omp-nice) setsid env $OMPENV nice -n 19 $B/omp_bench --programs=lulesh --suites=lulesh --modes=omp-aid-static --colo-s=$s \
                 --colo-out=$f.steps --colo-ready=$f.ready > $f.sim.txt 2>&1 < /dev/null & ;;
    omp-lit) setsid env $OMPLIT taskset -c $(list $LIT) $B/omp_bench --programs=lulesh --suites=lulesh --modes=omp-aid-static \
                 --colo-s=$s --colo-out=$f.steps --colo-ready=$f.ready > $f.sim.txt 2>&1 < /dev/null & ;;
    chalpx)   setsid $B/chalpx_bench $HPXA $HCOLO --colo-s=$s --colo-out=$f.steps --colo-ready=$f.ready \
                 > $f.sim.txt 2>&1 < /dev/null & ;;
    chalpx-lit) setsid taskset -c $(list $LIT) $B/chalpx_bench --hpx:use-process-mask $HPXA $HCOLO --colo-s=$s \
                 --colo-out=$f.steps --colo-ready=$f.ready > $f.sim.txt 2>&1 < /dev/null & ;;
  esac
  PIDS="$PIDS $!"
}
# llm <model> <tag> <cpus> <env> <rate> <dur> [wait file]
llm() {
  local model=$1 tag=$2 cpus=$3 envs=$4 rate=$5 dur=$6 wf=${7:-}
  local n; n=$(echo $cpus | tr ',' ' ' | wc -w)
  # shellcheck disable=SC2086
  env $envs GGML_CHALPX_SUMMARY=1 timeout $((dur + GRACE + 900)) $B/llm_drive --model=$MODEL_DIR/$model.gguf --trace=$TRACE --rate=$rate \
      --dur=$dur --grace=$GRACE --threads=$n --cpus=$cpus --tag=$tag --out=$OUT/raw/$KEY-$tag.jsonl ${wf:+--wait-file=$wf} \
      > $OUT/raw/$KEY-$tag.llm.txt 2>&1
}
row() { printf '%-5s %-14s %s\n' "$1" "$2" "$3" | tee -a $OUT/progress.txt; }
simrate() { grep -o 'co-run .*' "$1" 2>/dev/null | tail -1; }
llmrate() { grep -o 'llm_drive .*' "$1" 2>/dev/null | tail -1; }

case_run() {  # case_run <model> <case> <rate> <dur> [key: file names, default the model]
  local m=$1 c=$2 rate=$3 dur=$4
  KEY=${5:-$m}
  local f=$OUT/raw/$KEY-$c
  local sim_s=$((dur + GRACE + 20))
  case $c in
    sim-chalpx) timeout 900 $B/chalpx_bench $HPXA $HCOLO --colo-s=60 --colo-out=$f.steps > $f.sim.txt 2>&1; row $m $c "$(simrate $f.sim.txt)";;
    sim-omp)   env $OMPENV timeout 900 $B/omp_bench --programs=lulesh --suites=lulesh --modes=omp-aid-static --colo-s=60 \
                   --colo-out=$f.steps > $f.sim.txt 2>&1; row $m $c "$(simrate $f.sim.txt)";;
    sim-hold-big) timeout 900 $B/chalpx_bench $HPXA $HCOLO --colo-s=60 --colo-hold=big --colo-out=$f.steps > $f.sim.txt 2>&1
               row $KEY $c "$(simrate $f.sim.txt)";;
    sim-omp-little) env $OMPLIT timeout 900 taskset -c $(list $LIT) $B/omp_bench --programs=lulesh --suites=lulesh \
                   --modes=omp-aid-static --colo-s=60 --colo-out=$f.steps > $f.sim.txt 2>&1; row $KEY $c "$(simrate $f.sim.txt)";;
    llm-all)   llm $m $c "$(list $ALL)" "" $rate $dur; row $KEY $c "$(llmrate $OUT/raw/$KEY-$c.llm.txt)";;
    llm-big)   llm $m $c "$(list $BIG)" "" $rate $dur; row $KEY $c "$(llmrate $OUT/raw/$KEY-$c.llm.txt)";;
    2p-shared|2p-shared-dyn|2p-nice|2p-split|2p-chalpx)
      local kind=omp cpus=$(list $ALL) envs=""
      case $c in 2p-shared-dyn) kind=omp-dyn;; 2p-nice) kind=omp-nice;; 2p-split) kind=omp-lit; cpus=$(list $BIG);;
                 2p-chalpx) kind=chalpx; envs="GGML_CHALPX=1";; esac
      sim_bg $kind $f $sim_s
      llm $m $c "$cpus" "$envs" $rate $dur $f.ready
      wait_sim
      row $KEY $c "$(llmrate $OUT/raw/$KEY-$c.llm.txt) | $(simrate $f.sim.txt)";;
    2p-split-chalpx)
      # static split with CHALPX: CHALPX LULESH in its own process on the 10 LITTLE cores only (HPX takes
      # the process mask), llama.cpp on the 10 big cores
      sim_bg chalpx-lit $f $sim_s
      llm $m $c "$(list $BIG)" "" $rate $dur $f.ready
      wait_sim
      row $KEY $c "$(llmrate $OUT/raw/$KEY-$c.llm.txt) | $(simrate $f.sim.txt)";;
    1p-big|1p-little|1p-all|1p-auto|1p-auto-nomem)
      local lease=${c#1p-} mem=1
      [ "$c" = 1p-auto-nomem ] && { lease=auto; mem=0; }
      GGML_CHALPX_SUMMARY=1 timeout $((sim_s + 900)) $B/chalpx_bench $HPXA $HCOLO --colo-s=$dur --colo-out=$f.steps \
          --lease-memory=$mem \
          --llm-model=$MODEL_DIR/$m.gguf --llm-trace=$TRACE --llm-rate=$rate --llm-dur=$dur --llm-lease=$lease \
          --llm-out=$OUT/raw/$KEY-$c.jsonl --llm-tag=$c > $f.sim.txt 2>&1
      cp $f.sim.txt $OUT/raw/$KEY-$c.llm.txt
      row $KEY $c "$(llmrate $f.sim.txt) | $(simrate $f.sim.txt) $(grep -o 'lease auto.*' $f.sim.txt | head -1)";;
  esac
}
wait_sim() { local q; for q in $PIDS; do wait $q 2>/dev/null; done; PIDS=""; }

T0=$(date +%s)
if [[ " $PARTS " == *" identity "* ]]; then
  # the same tokens: greedy, 64 tokens of a fixed prompt, ggml's thread pool vs HPX tasks (lease big, all)
  for m in small large; do
    $B/llm_drive --model=$MODEL_DIR/$m.gguf --dur=0 --threads=$NALL --cpus=$(list $ALL) --greedy=64 \
        --greedy-out=$OUT/raw/identity-$m-pool.txt --tag=identity > /dev/null 2>&1
    for l in big all; do
      timeout 900 $B/chalpx_bench $HPXA $HCOLO --colo-s=2 --llm-model=$MODEL_DIR/$m.gguf --llm-dur=0 --llm-greedy=64 \
          --llm-greedy-out=$OUT/raw/identity-$m-hpx-$l.txt --llm-lease=$l > $OUT/raw/identity-$m-hpx-$l.log 2>&1
    done
    row $m identity "pool $(md5sum < $OUT/raw/identity-$m-pool.txt | cut -c1-12)  hpx-big $(md5sum < $OUT/raw/identity-$m-hpx-big.txt | cut -c1-12)  hpx-all $(md5sum < $OUT/raw/identity-$m-hpx-all.txt | cut -c1-12)"
  done
fi
if [[ " $PARTS " == *" small "* ]]; then for c in $CASES_S; do case_run small $c $RATE_S $DUR_S; done; fi
if [[ " $PARTS " == *" large "* ]]; then for c in $CASES_L; do case_run large $c $RATE_L $DUR_L; done; fi
if [[ " $PARTS " == *" diag "* ]]; then for c in sim-chalpx sim-omp sim-hold-big sim-omp-little; do case_run small $c 0 0; done; fi
if [[ " $PARTS " == *" final "* ]]; then
  # FINAL_REPS repeats of the 1B sweep, cases interleaved per repeat
  for rp in $(seq 1 ${FINAL_REPS:-3}); do
    for r in $RATES; do d=$(awk -v r=$r -v d=$DUR_S -v q=$QUICK 'BEGIN{x=12/r; if (x<d || q==1) x=d; printf "%d", x}')
      for c in $FINAL_CASES; do case_run small $c $r $d small@$r#$rp; done; done; done
fi
if [[ " $PARTS " == *" sweep "* ]]; then
  # at least ~15 requests per rate: 150 s at 0.1 req/s
  for r in $RATES; do d=$(awk -v r=$r -v d=$DUR_S -v q=$QUICK 'BEGIN{x=15/r; if (x<d || q==1) x=d; printf "%d", x}')
    for c in $SWEEP_CASES; do case_run small $c $r $d small@$r; done; done; fi
echo "total $(( ($(date +%s)-T0)/60 )) min" | tee -a $OUT/info.txt
ps -eo pcpu=,pid=,user=,comm= --sort=-pcpu | head -8 > $OUT/top-at-end.txt
python3 analyze_step4.py $OUT > $OUT/summary.md && echo "summary: $OUT/summary.md"
tar czf $OUT.tar.gz -C $here/results $(basename $OUT) && echo "results: $OUT.tar.gz"
