#!/usr/bin/env bash
# Copyright (c) 2026 Bharath Kollanur
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

# Step 3: CHALPX inside llama.cpp on the GB10, CPU only. Run inside your Spark job, e.g.
#   srun -p spark -w <node> --exclusive -t 3:00:00 --pty bash
#   cd llm/step3-chalpx && ./build.sh && ./get-trace.sh && ./run-step3.sh
# Parts (PARTS="identity small large solo", default all): ~85 min in total.
#   identity : greedy tokens of CHALPX (quiet and with busy cores) vs upstream          (~4 min)
#   small    : Llama 3.2 1B, 2 processes, every configuration x every neighbour      (~42 min)
#   large    : Llama 3.1 8B, 1 process, main configurations + no-learner x 4 neighbours (~36 min)
#   solo     : the llama-server neighbour alone (its own speed without us)            (~3 min)
# QUICK=1: small model only, 1 process, 1 repetition, 5 neighbours, no ablations (~14 min).
# Options: MODEL_DIR (default /work/$USER/llm-models), TRACE (default /work/$USER/llm-traces/azure_conv.csv),
#   RATE (server requests per second, default 0.15), PROCS_SMALL (2).
set -u
set +m            # no job control: background neighbours must not become group leaders (setsid must not fork)
cd "$(dirname "$0")"
MODEL_DIR=${MODEL_DIR:-/work/$USER/llm-models}
TRACE=${TRACE:-/work/$USER/llm-traces/azure_conv.csv}
RATE=${RATE:-0.15}
PARTS=${PARTS:-"identity small large solo"}
QUICK=${QUICK:-0}
PROCS_SMALL=${PROCS_SMALL:-2}
REPS_SMALL=3; REPS_LARGE=2
if [ "$QUICK" = 1 ]; then PROCS_SMALL=1; REPS_SMALL=1; PARTS=${QUICK_PARTS:-"identity small solo"}; fi
OMP=build-omp/bin; POOL=build-pool/bin; HX=build-chalpx/bin
for f in $OMP/llama-bench $POOL/llama-bench $HX/llama-bench $POOL/llama-server $POOL/llama-completion $HX/llama-completion ./spin; do
  [ -x "$f" ] || { echo "missing $f: run ./build.sh first"; exit 1; }; done
for m in small large; do [ -s "$MODEL_DIR/$m.gguf" ] || { echo "missing $MODEL_DIR/$m.gguf (Step 1's get-models.sh)"; exit 1; }; done
[ -s "$TRACE" ] || echo "note: no trace at $TRACE (./get-trace.sh); the server neighbour then uses seeded Poisson arrivals"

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
mask() { local m=0; for c in "$@"; do m=$(( m | (1 << c) )); done; printf '0x%X' $m; }
minus() { local out="" c b; for c in $1; do for b in $2; do [ "$c" = "$b" ] && continue 2; done; out="$out $c"; done; echo $out; }
last() { echo "$@" | tr ' ' '\n' | sort -n | tail -1; }
ALL=$(echo $BIG $LIT | tr ' ' '\n' | sort -n | tr '\n' ' ')
MAIN=$(last $ALL)                       # ggml puts the calling thread on the LAST core of the mask
[ "$(last $BIG)" = "$MAIN" ] || echo "note: last core of big ($(last $BIG)) differs from last core of all ($MAIN)"
NB_BIG=${NB_BIG:-17}; NB_LIT=${NB_LIT:-12}
NB_LLAMA=${NB_LLAMA:-"12 17"}           # Step 1's second llama.cpp: one LITTLE + one big core
SRV=${SRV:-"12 13 17 18"}               # llama-server neighbour: 2 LITTLE + 2 big cores
MOVE=${MOVE:-"17 8 13 6 18 2"}          # moving neighbour: one spinning core that jumps every MOVE_S seconds
MOVE_S=${MOVE_S:-3}
busy_of() { case "$1" in quiet) echo "";; spin-big) echo $NB_BIG;; spin-big+little) echo $NB_LIT $NB_BIG;;
            spin-main) echo $MAIN;; llama-2core) echo $NB_LLAMA;; server) echo $SRV;; spin-moving) echo $MOVE;; esac; }

# --- configurations: name | bin dir | threads | cpus | env ---
pinned() { echo "-C $(mask $1) --cpu-strict 1"; }
cfg() { echo "$1|$2|$(echo $3 | wc -w)|$3|$4"; }
MAINCFG=(
 "$(cfg stock-all20 $OMP "$ALL" "")"
 "$(cfg pool-all20  $POOL "$ALL" "")"
 "$(cfg pool-big10  $POOL "$BIG" "")"
 "$(cfg chalpx-all20 $HX "$ALL" "GGML_CHALPX=1")"
 "$(cfg chalpx-big10 $HX "$BIG" "GGML_CHALPX=1")"
)
ABLCFG=(
 "$(cfg chalpx-all20-nosit   $HX "$ALL" "GGML_CHALPX=1 GGML_CHALPX_SITOUT=0")"
 "$(cfg chalpx-all20-nohop   $HX "$ALL" "GGML_CHALPX=1 GGML_CHALPX_HOP=0")"
 "$(cfg chalpx-all20-nolearn $HX "$ALL" "GGML_CHALPX=1 GGML_CHALPX_LEARN=0")"
 "$(cfg chalpx-all20-noseed  $HX "$ALL" "GGML_CHALPX=1 GGML_CHALPX_SEED=0")"
)
oracle_cfgs() {  # pinned upstream runs that avoid the busy cores (chosen with hindsight)
  local b; b=$(busy_of "$1"); [ -z "$b" ] && return
  cfg oracle-big $POOL "$(minus "$BIG" "$b")" ""
  cfg oracle-all $POOL "$(minus "$ALL" "$b")" ""
}
NOISES_SMALL="quiet spin-big spin-big+little spin-main llama-2core server spin-moving"
NOISES_LARGE="quiet spin-big server spin-moving"
[ "$QUICK" = 1 ] && NOISES_SMALL="quiet spin-big spin-main server spin-moving"

HOST=$(hostname -s); STAMP=$(date -u +%Y%m%d-%H%M)
OUT=results/llm3-$HOST-$STAMP; mkdir -p $OUT/raw
{
  echo "host $HOST  start $(date -u)  kernel $(uname -r)"
  echo "big: $BIG"; echo "LITTLE: $LIT"; echo "calling thread core (last of mask): $MAIN"
  echo "llama.cpp commit: $(cat llama-commit.txt 2>/dev/null)"
  echo "chalpx.patch md5: $(md5sum chalpx.patch | cut -c1-32)"
  for m in small large; do echo "model $m: $(ls -la $MODEL_DIR/$m.gguf)"; done
  echo "trace: $(ls -la $TRACE 2>/dev/null || echo none)  rate $RATE req/s  server cores $SRV"
  echo "PARTS=$PARTS QUICK=$QUICK PROCS_SMALL=$PROCS_SMALL REPS_SMALL=$REPS_SMALL REPS_LARGE=$REPS_LARGE"
} | tee $OUT/info.txt

busy=$(ps -eo pcpu=,pid=,user=,comm= --sort=-pcpu | awk '$1>=30' | head -5)
if [ -n "$busy" ]; then echo "node is busy, not starting:"; echo "$busy"; exit 1; fi
ps -eo pcpu=,pid=,user=,comm= --sort=-pcpu | head -8 > $OUT/top-at-start.txt
if pgrep -u "$(id -un)" -x spin >/dev/null || pgrep -u "$(id -un)" -x llama-server >/dev/null \
   || pgrep -u "$(id -un)" -f "tools/trace_client[.]py --url|# neighbour-llama|# moving-spin" >/dev/null; then
  echo "stray neighbour processes from an earlier run are still alive; stop them first:"
  pgrep -a -u "$(id -un)" -x spin; pgrep -a -u "$(id -un)" -x llama-server; pgrep -a -u "$(id -un)" -f "tools/trace_client[.]py --url|# neighbour-llama|# moving-spin"; exit 1
fi

NBPIDS=""
stop_nb() {
  local q
  for q in $NBPIDS; do kill -TERM -- -"$q" 2>/dev/null; done
  for q in $NBPIDS; do local n=0; while kill -0 -- -"$q" 2>/dev/null; do sleep 0.2; n=$((n+1)); [ $n = 150 ] && kill -KILL -- -"$q" 2>/dev/null; done; done
  NBPIDS=""; sleep 1
}
trap 'stop_nb; exit 1' INT TERM
spawn() { setsid "$@" > /dev/null 2>&1 < /dev/null & NBPIDS="$NBPIDS $!"; }
PORT=${PORT:-8090}
start_server() {  # start_server <client output file>
  setsid taskset -c "$(list $SRV)" $POOL/llama-server -m $MODEL_DIR/small.gguf -t $(echo $SRV | wc -w) $(pinned "$SRV") \
      --port $PORT -np 2 -c 4096 --no-webui > "$1.server.log" 2>&1 < /dev/null &
  NBPIDS="$NBPIDS $!"
  local n=0; until curl -sf "http://127.0.0.1:$PORT/health" > /dev/null 2>&1; do sleep 0.25; n=$((n+1)); [ $n = 240 ] && break; done
  spawn python3 tools/trace_client.py --url "http://127.0.0.1:$PORT" --trace "$TRACE" --rate "$RATE" --out "$1"
  sleep 5   # let the first requests arrive
}
start_nb() {  # start_nb <noise> <tag file>
  case "$1" in
    quiet) ;;
    spin-big) spawn taskset -c $NB_BIG ./spin;;
    spin-big+little) spawn taskset -c $NB_BIG ./spin; spawn taskset -c $NB_LIT ./spin;;
    spin-main) spawn taskset -c $MAIN ./spin;;
    llama-2core) spawn bash -c "while :; do taskset -c $(list $NB_LLAMA) $POOL/llama-bench -m $MODEL_DIR/small.gguf -p 0 -n 64 -r 3 -t 2 \
                     $(pinned "$NB_LLAMA") -ngl 0 -o jsonl >> $2.neighbour.jsonl 2>/dev/null; done  # neighbour-llama"
                 sleep 3;;
    server) start_server "$2.server.jsonl";;
    spin-moving) spawn bash -c "while :; do for c in $MOVE; do timeout $MOVE_S taskset -c \$c ./spin; done; done  # moving-spin";;
  esac
}

bench() {  # bench <part> <proc#> <model> <reps> <noise> <cfg line>
  local part=$1 proc=$2 model=$3 reps=$4 noise=$5 cfg=$6
  IFS='|' read -r name bin thr cpus envs <<< "$cfg"
  local tag="$part|$model|$name|$noise|$proc"
  local f="$OUT/raw/$(echo "$part-$model-$name-$noise-p$proc" | tr '|+' '_p').jsonl"
  start_nb "$noise" "$f"
  # shellcheck disable=SC2086
  env $envs GGML_CHALPX_LOG=1 timeout 1800 taskset -c "$(list $cpus)" $bin/llama-bench -m "$MODEL_DIR/$model.gguf" \
      -p 512 -n 128 -r "$reps" -t "$thr" -ngl 0 $(pinned "$cpus") -o jsonl > "$f.tmp" 2> "$f.err"
  local rc=$?
  stop_nb
  awk -v t="$tag" '{print t"\t"$0}' "$f.tmp" > "$f"; rm -f "$f.tmp"
  printf '%-6s %-5s %-20s %-16s p%s rc=%s  %s\n' "$part" "$model" "$name" "$noise" "$proc" "$rc" \
     "$(grep -o '"avg_ts": [0-9.]*' "$f" | awk '{printf "%.1f ", $2}') tok/s (pp, tg)  $(grep -o 'gen-choice=[^ ]* .*' "$f.err" | tail -1)" | tee -a $OUT/progress.txt
}

PROMPT="Explain in simple words why the sky is blue and why sunsets are red. Then give three short examples from everyday life."
complete() {  # complete <model> <n> <noise> <cfg line>
  local model=$1 n=$2 noise=$3 cfg=$4
  IFS='|' read -r name bin thr cpus envs <<< "$cfg"
  local f="$OUT/raw/identity-$model-$name-$noise"; f=$(echo "$f" | tr '+' 'p')
  start_nb "$noise" "$f"
  # shellcheck disable=SC2086
  env $envs GGML_CHALPX_LOG=1 timeout 900 taskset -c "$(list $cpus)" $bin/llama-completion -m "$MODEL_DIR/$model.gguf" -p "$PROMPT" \
      -n $n --temp 0 -s 1 -t "$thr" $(pinned "$cpus") -no-cnv --no-display-prompt --simple-io -ngl 0 > "$f.txt" 2> "$f.err"
  stop_nb
  printf 'identity %-5s %-20s %-16s md5 %s\n' "$model" "$name" "$noise" "$(md5sum < "$f.txt" | cut -c1-12)" | tee -a $OUT/progress.txt
}

rotate() { local k=$1; shift; local a=("$@"); local n=${#a[@]}; for ((i=0;i<n;i++)); do echo "${a[$(( (i+k) % n ))]}"; done; }
T0=$(date +%s)
by_name() { local c; for c in "${MAINCFG[@]}" "${ABLCFG[@]}"; do [ "${c%%|*}" = "$1" ] && { echo "$c"; return; }; done; }

if [[ " $PARTS " == *" identity "* ]]; then
  complete small 128 quiet "$(by_name pool-all20)"
  complete small 128 quiet "$(by_name stock-all20)"
  complete small 128 quiet "$(by_name pool-big10)"
  complete small 128 quiet "$(by_name chalpx-all20)"
  complete small 128 spin-big "$(by_name chalpx-all20)"
  complete small 128 spin-main "$(by_name chalpx-all20)"
  complete small 128 spin-big "$(by_name chalpx-big10)"
  complete small 128 spin-moving "$(by_name chalpx-all20)"
  if [ "$QUICK" != 1 ]; then
    complete large 64 quiet "$(by_name pool-all20)"
    complete large 64 spin-big "$(by_name chalpx-all20)"
  fi
fi

if [[ " $PARTS " == *" small "* ]]; then
  for ((p=1; p<=PROCS_SMALL; p++)); do
    for nz in $NOISES_SMALL; do
      cfgs=("${MAINCFG[@]}")
      [ $p = 1 ] && [ "$QUICK" != 1 ] && cfgs+=("${ABLCFG[@]}")
      while IFS= read -r c; do [ -n "$c" ] && cfgs+=("$c"); done < <(oracle_cfgs $nz)
      mapfile -t order < <(rotate $p "${cfgs[@]}")
      for c in "${order[@]}"; do bench small $p small $REPS_SMALL $nz "$c"; done
    done
  done
fi

if [[ " $PARTS " == *" large "* ]]; then
  for nz in $NOISES_LARGE; do
    cfgs=("${MAINCFG[@]}" "$(by_name chalpx-all20-nolearn)")   # is the learner worth its cost on 8B?
    while IFS= read -r c; do [ -n "$c" ] && cfgs+=("$c"); done < <(oracle_cfgs $nz)
    for c in "${cfgs[@]}"; do bench large 1 large $REPS_LARGE $nz "$c"; done
  done
fi

if [[ " $PARTS " == *" solo "* ]]; then
  f=$OUT/raw/solo-server; start_nb server "$f"; sleep ${SOLO_S:-150}; stop_nb
  echo "solo server: $(wc -l < $f.server.jsonl) requests" | tee -a $OUT/progress.txt
fi

echo "total $(( ($(date +%s)-T0)/60 )) min" | tee -a $OUT/info.txt
ps -eo pcpu=,pid=,user=,comm= --sort=-pcpu | head -8 > $OUT/top-at-end.txt
python3 analyze_step3.py $OUT > $OUT/summary.md && echo "summary: $OUT/summary.md"
tar czf $OUT.tar.gz -C results $(basename $OUT) && echo "results: $OUT.tar.gz"
