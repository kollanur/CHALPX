#!/usr/bin/env bash
# Copyright (c) 2026 Bharath Kollanur
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

# arm-tbb.sh: oneTBB's core-type arenas (tbb-big, tbb-types) next to CHALPX
# on NAS + PolyBench, and the 8+2 / 2+8 core mixes, about 40 minutes.
#
# Normally started by ../run-benchmarks-arm.sh. Alone:
#   bash scripts/arm-tbb.sh [--quick] [--part=a,b]      (REPS=n for fewer processes)
# Results: results/tbb-<host>-<date>/ and a .tar.gz of it (summary .md inside).
# Toolchain: CHALPX_CXX, HPX_DIR, TBB_DIR, CHALPX_OMP_PREFIX (see README.md).
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
quick=0; any=0
parts=tbb,mix
for a in "$@"; do
  case $a in --quick|-quick|quick) quick=1 ;; --any-machine|-any-machine) any=1 ;;
    --part=*|-part=*|--parts=*|-parts=*) parts=${a#*=} ;;
    *) echo "unknown option $a (use --quick or --part=...)"; exit 1 ;; esac
done
if [[ $(uname -m) != aarch64 ]] && (( ! any )); then
  echo "STOP: this is $(uname -m) ($(hostname)), not the Spark. Run it inside your srun job on a Spark node."
  exit 1
fi
inst=/work/$USER/install
cxx=${CHALPX_CXX:-$inst/__llvm/bin/clang++}
[[ -n ${CXX:-} && ${CXX} != "$cxx" ]] && echo "note: ignoring CXX=$CXX from your shell; using $cxx (set CHALPX_CXX=... to change)"
unset CXX
hpx_dir=${HPX_DIR:-$inst/__hpx-clang/lib/cmake/HPX}
[[ -x $cxx ]] || { echo "no compiler at $cxx (set CHALPX_CXX=...)"; exit 1; }
[[ -d $hpx_dir ]] || { echo "no HPX at $hpx_dir (set HPX_DIR=...)"; exit 1; }
out="${CHALPX_RESULTS:-$here/results}/tbb-$(hostname)-$(date +%Y%m%d-%H%M)"
mkdir -p "$out"
echo "results go to $out"

CMAKE=
for c in ${CMAKE_BIN:-} /usr/bin/cmake /usr/local/bin/cmake cmake; do
  "$c" --version >/dev/null 2>&1 && { CMAKE=$c; break; }
done
[[ -n $CMAKE ]] || { echo "no working cmake (try: deactivate, or CMAKE_BIN=/path/to/cmake)"; exit 1; }
gen=
for n in /usr/bin/ninja ninja; do
  "$n" --version >/dev/null 2>&1 && { gen="-G Ninja -DCMAKE_MAKE_PROGRAM=$(command -v $n)"; break; }
done

# ---- libomp (installed next to the clang)
omp_prefix=${CHALPX_OMP_PREFIX:-$(cd "$(dirname "$cxx")/.." && pwd)}
omp_lib=$(ls "$omp_prefix"/lib/libomp.so "$omp_prefix"/lib64/libomp.so "$omp_prefix"/lib/*-linux-gnu/libomp.so 2>/dev/null | head -1)
omp_arg=; omp_how=none
if [[ -n $omp_lib ]]; then
  omp_arg="-DCHALPX_OMP_PREFIX=$omp_prefix"
  export LD_LIBRARY_PATH="$(dirname "$omp_lib")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  omp_how="libomp ($omp_lib)"
  echo "   libomp: $omp_lib"
else
  echo "   no libomp under $omp_prefix: the OpenMP lines and NPB-OMP are skipped"
fi

# ---- oneTBB: TBB_DIR, else /work/$USER/install/__tbb, else build it there
tbb_prefix=$inst/__tbb
tbb_cmake=${TBB_DIR:-}
find_tbb() {
  for d in "$tbb_prefix"/lib/cmake/TBB "$tbb_prefix"/lib64/cmake/TBB "$tbb_prefix"/lib/cmake/tbb; do
    [[ -f $d/TBBConfig.cmake ]] && { tbb_cmake=$d; return 0; }
  done
  return 1
}
if [[ -z $tbb_cmake ]] && ! find_tbb; then
  echo "== oneTBB: none found; building it in $tbb_prefix (once; log in $out/tbb-build.txt)"
  src=/work/$USER/src/oneTBB
  {
    mkdir -p /work/$USER/src
    if [[ ! -d $src ]]; then
      git clone --depth 1 --branch ${TBB_TAG:-v2022.1.0} https://github.com/uxlfoundation/oneTBB.git "$src" ||
        git clone --depth 1 https://github.com/uxlfoundation/oneTBB.git "$src"
    fi
    "$CMAKE" -S "$src" -B "$src/build" $gen -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="$cxx" \
      -DCMAKE_C_COMPILER="$(dirname "$cxx")/clang" -DTBB_TEST=OFF -DTBB_EXAMPLES=OFF -DTBB_STRICT=OFF \
      -DCMAKE_INSTALL_PREFIX="$tbb_prefix" -DCMAKE_INSTALL_LIBDIR=lib &&
    "$CMAKE" --build "$src/build" -j 16 && "$CMAKE" --install "$src/build"
  } > "$out/tbb-build.txt" 2>&1
  find_tbb || echo "   oneTBB build failed (no network?): the TBB lines and NPB-TBB are skipped; see $out/tbb-build.txt"
fi
tbb_arg=; tbb_how=none; tbb_root=-
if [[ -n $tbb_cmake ]]; then
  tbb_arg="-DTBB_DIR=$tbb_cmake"
  tbb_root=$(cd "$tbb_cmake/../../.." && pwd)
  tlib=$(ls -d "$tbb_root"/lib/libtbb.so "$tbb_root"/lib64/libtbb.so 2>/dev/null | head -1)
  [[ -n $tlib ]] && export LD_LIBRARY_PATH="$(dirname "$tlib")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  tbb_how="oneTBB ($tbb_cmake)"
  echo "   oneTBB: $tbb_cmake"
fi

# ---- build
echo "== build (CXX=$cxx, HPX_DIR=$hpx_dir, cmake $CMAKE)"
if [[ -n ${CHALPX_REUSE_BUILD:-} && -x "$here/build-$(uname -m)/chalpx_bench" ]]; then skip_build=1; else skip_build=0; rm -rf "$here/build-$(uname -m)"; fi
(( skip_build )) || { "$CMAKE" -S "$here" -B "$here/build-$(uname -m)" $gen -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CXX_COMPILER="$cxx" -DHPX_DIR="$hpx_dir" $omp_arg $tbb_arg &&
  "$CMAKE" --build "$here/build-$(uname -m)" -j 8 -v; } > "$out/build.txt" 2>&1 \
  || { echo "build failed, see $out/build.txt"; tail -30 "$out/build.txt"; exit 1; }
grep -E 'CHALPX plugin|OpenMP baselines|TBB baselines|oneTBB not found' "$out/build.txt" | sed 's/^/   /' | head -5
B="$here/build-$(uname -m)"
[[ -x $B/omp_bench ]] || omp_how=none
[[ -x $B/tbb_bench ]] || tbb_how=none
H="--hpx:threads=all"
P1="--pools=1"

{ echo "date: $(date -Is)"; uname -a; echo "nproc: $(nproc)"; "$cxx" --version | head -1
  echo "slurm job: ${SLURM_JOB_ID:-none} cpus: $(taskset -pc $$ 2>/dev/null)"
  echo "HPX_DIR: $hpx_dir"
  grep -h -E '#define HPX_VERSION_(FULL|STR|DATE|TAG)' "$hpx_dir"/../../../include/hpx/config/version.hpp 2>/dev/null
  echo "governors:"; cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor 2>/dev/null | sort | uniq -c
  echo "max freq (kHz):"; cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_max_freq 2>/dev/null | sort | uniq -c
  echo "OpenMP: $omp_how"
  echo "TBB: $tbb_how"
  echo "memory:"; free -g | head -2
  echo "vLLM / other users of the node:"; ps -eo user,pid,pcpu,comm --sort=-pcpu | head -8; } > "$out/env.txt" 2>&1
cp "$B"/suite_*_sites.cpp "$out/" 2>/dev/null

run() {  # run <name> <command...>   (output: $out/<name>.txt)
  local name=$1; shift
  echo "== $name   ($(date +%H:%M:%S))"
  mkdir -p "$(dirname "$out/$name.txt")"
  # RUN_TIMEOUT=<s>: a step that hangs is stopped after that long (default 0 = off)
  timeout ${RUN_TIMEOUT:-0} "$@" > "$out/$name.txt" 2>&1
  local rc=$?
  grep -E 'PROBLEM|omp_bench: |tbb_bench: |terminate|Segmentation|Aborted' "$out/$name.txt" | sed 's/^/   /' | head -6
  tail -1 "$out/$name.txt" | sed 's/^/   /'
  (( rc )) && echo "   (exit code $rc)"
}
keep() {  # keep <folder>: move the CSVs the last command wrote
  mkdir -p "$out/$1"
  local f d k
  for f in "$out"/*.csv; do
    [[ -f $f ]] || continue
    d="$out/$1/$(basename "$f")"; k=1
    while [[ -e $d ]]; do d="$out/$1/$(basename "$f" .csv)-$k.csv"; k=$((k+1)); done  # never overwrite
    mv "$f" "$d"
  done
}
has() { [[ ",$parts," == *",$1,"* ]]; }

# OpenMP: all 20 cores, one thread per core, spinning between loops
export OMP_NUM_THREADS=20 OMP_PLACES=cores OMP_PROC_BIND=spread OMP_WAIT_POLICY=active
# NPB-TBB reads this
export TBB_NUM_THREADS=20
OMP=; [[ $omp_how != none ]] && OMP="$B/omp_bench"
TBB=; [[ $tbb_how != none ]] && TBB="$B/tbb_bench"
[[ -z $OMP ]] && echo "   note: no omp_bench: the OpenMP lines are skipped"
[[ -z $TBB ]] && echo "   note: no tbb_bench: the TBB lines are skipped"

# A process that already keeps a core busy (for example a runaway system
# daemon at 100%) slows every parallel runtime here ~10x: each loop waits
# for the core that loses its time slices. Look before starting (2 s sample).
busy=$(top -b -n 2 -d 1 -o %CPU 2>/dev/null | awk '/^top -/{n++} n==2 && $1 ~ /^[0-9]+$/ && $9+0 >= 30 {print "     pid " $1 " user " $2 " " $9 "% " $12}')
if [[ -n $busy ]]; then
  echo "   WARNING: these processes already use a core (timings will be much slower):"
  echo "$busy"
  echo "$busy" > "$out/busy-processes.txt"
  if [[ -z ${IGNORE_BUSY:-} ]]; then
    echo "   STOP: use another node, or IGNORE_BUSY=1 bash scripts/arm-tbb.sh ... to run anyway"
    exit 1
  fi
fi

if (( quick )); then
  REPS=1; CLS=S; PSZ=SMALL; LEARN=2; REP_S=0.1; JSTEPS=200; CSTEPS=20; DSLEEP=1; export LULESH_S=${LULESH_S:-16}
else
  REPS=${REPS:-5}; CLS=B; PSZ=LARGE; LEARN=15; REP_S=0.5; JSTEPS=${DRIFT_JSTEPS:-30000}; CSTEPS=${DRIFT_CSTEPS:-150}; DSLEEP=3
fi
POLY=pb-gemm,pb-2mm,pb-atax,pb-bicg,pb-mvt,pb-gesummv,pb-syr2k,pb-jacobi-2d,pb-heat-3d,pb-fdtd-2d
NPB=npb-cg,npb-ep,npb-is,npb-mg,npb-ft
NOISY_POLY=pb-jacobi-2d,pb-heat-3d,pb-atax,pb-gemm,pb-syr2k
NOISY_NPB=npb-cg,npb-mg,npb-ft
QM="chalpx,chalpx-nopre,chalpx-nosteal,hpx-seq20"
XM="chalpx,chalpx-nohop,chalpx-nopre,hpx-seq20"
OM="omp-static,omp-dynamic,omp-aid-static,omp-aid-hybrid"
XO="omp-static,omp-dynamic,omp-aid-hybrid"
export CHALPX_LOOP_TIMES=1
TM="tbb-simple,tbb-affinity,tbb-big,tbb-types"
TT="tbb-big,tbb-types"
APP=lulesh,lulesh-c4
export LULESH_S=${LULESH_S:-48}
echo "   PolyBench $PSZ and NAS class $CLS, $REPS fresh processes each; parts: $parts"

# the neighbour: a spin loop on given cores (always killed when the script ends)
spin_pids=
spin_on()  { local c; for c in "$@"; do taskset -c "$c" sh -c 'while :; do :; done' & spin_pids="$spin_pids $!"; done
             echo "   spin loop on cpu $* (pid$spin_pids)"; }
spin_off() { [[ -n $spin_pids ]] && { { kill $spin_pids; wait $spin_pids; } 2>/dev/null; spin_pids=; }; return 0; }
trap spin_off EXIT INT TERM

# rot <list> <k>: the list rotated by k (each process runs the modes in another order)
rot() { local IFS=,; local a=($1); local n=${#a[@]} k=$(( $2 % ${#a[@]} )); echo "${a[*]:k} ${a[*]:0:k}" | tr ' ' ',' | sed 's/,,*/,/g; s/^,//; s/,$//'; }

# chalpx|omp|tbb <name> <suites> <programs> <modes> [more options]
chalpx() {
  local name=$1 su=$2 pr=$3 m=$4; shift 4
  run $name "$B/chalpx_bench" $H $P1 --programs=$pr --suites=$su --npb-class=$CLS --poly-size=$PSZ --no-check \
      --reps=3 --rep-s=$REP_S --learn-s=$LEARN --prog-modes=$m --out="$out" "$@"
}
omp() {
  local name=$1 su=$2 pr=$3 m=$4; shift 4
  [[ -n $OMP ]] && run $name "$OMP" --what=programs --programs=$pr --suites=$su --npb-class=$CLS --poly-size=$PSZ \
      --check-steps=0 --reps=3 --rep-s=$REP_S --modes=$m --out="$out" "$@"
}
tbb() {
  local name=$1 su=$2 pr=$3 m=$4; shift 4
  [[ -n $TBB ]] && run $name "$TBB" --what=programs --programs=$pr --suites=$su --npb-class=$CLS --poly-size=$PSZ \
      --check-steps=0 --reps=3 --rep-s=$REP_S --modes=$m --out="$out" "$@"
}
# (no correctness checks here: --no-check / --check-steps=0; run-tests.sh does them)

# ---- quiet: LULESH on the node as it is
if has quiet; then
  for r in $(seq 1 $REPS); do
    chalpx app/rep$r lulesh $APP $(rot $QM $((r-1))) --run-steps=-1 --plans="$out/app/plans-rep$r.txt"; keep app/rep$r
    omp app/omp-rep$r lulesh $APP $(rot $OM $((r-1))) --run-steps=-1; keep app/base
    tbb app/tbb-rep$r lulesh $APP $(rot $TM $((r-1))) --run-steps=-1; keep app/base
  done
fi

# ---- tbb: oneTBB's core-type arenas on NAS and PolyBench, next to chalpx and
# tbb-simple in the same processes (the other baselines are in arm-main.sh)
if has tbb; then
  for r in $(seq 1 $(( REPS > 3 ? 3 : REPS ))); do
    chalpx poly/rep$r poly $POLY chalpx --run-steps=-1; keep poly/rep$r
    chalpx npb/rep$r npb $NPB chalpx --run-steps=-1; keep npb/rep$r
    tbb poly/tbb-rep$r poly $POLY $(rot tbb-simple,$TT $((r-1))) --run-steps=-1; keep poly/base
    tbb npb/tbb-rep$r npb $NPB $(rot tbb-simple,$TT $((r-1))) --run-steps=-1; keep npb/base
  done
fi

# noisy_set <tag> <extra options>: one neighbour condition, REPS processes
noisy_set() {
  local tag=$1; shift
  for r in $(seq 1 $REPS); do
    chalpx noisy/$tag-app-rep$r lulesh $APP $(rot $XM $((r-1))) --run-steps=-1 "$@"; keep noisy/$tag
    omp noisy/$tag-omp-app-rep$r lulesh $APP $(rot $XO $((r-1))) --run-steps=-1 "$@"; keep noisy/$tag
    tbb noisy/$tag-tbb-app-rep$r lulesh $APP $(rot tbb-simple,tbb-types $((r-1))) --run-steps=-1 "$@"; keep noisy/$tag
  done
}

# ---- noisy: a busy neighbour for the whole run (big cpu 17; then one big + one LITTLE)
if has noisy; then
  REPS_SAVE=$REPS; REPS=$(( REPS > 3 ? 3 : REPS ))
  for cs in 17 "12 17"; do
    spin_on $cs
    noisy_set cpu${cs// /+}
    spin_off
  done
  REPS=$REPS_SAVE
fi

# ---- caller: a spinner on the core of each mode's caller (main thread)
if has caller; then
  REPS_SAVE=$REPS; REPS=$(( REPS > 3 ? 3 : REPS ))
  noisy_set cpucaller --spin-caller
  REPS=$REPS_SAVE
fi

# ---- sizes: LULESH at s=30 and s=64 (chalpx and the usual best baselines)
if has sizes; then
  S_SAVE=$LULESH_S
  for sz in 30 64; do
    (( quick )) && sz=$(( sz / 3 ))
    export LULESH_S=$sz
    for r in 1 2; do
      chalpx sizes/s$sz-rep$r lulesh lulesh $(rot chalpx,hpx-seq20 $((r-1))) --run-steps=-1; keep sizes/s$sz
      omp sizes/s$sz-omp-rep$r lulesh lulesh $(rot omp-static,omp-dynamic,omp-aid-hybrid $((r-1))) --run-steps=-1; keep sizes/s$sz
      tbb sizes/s$sz-tbb-rep$r lulesh lulesh $(rot tbb-simple,tbb-affinity,tbb-types $((r-1))) --run-steps=-1; keep sizes/s$sz
    done
  done
  export LULESH_S=$S_SAVE
fi

# ---- mix: the 8+2 and 2+8 core mixes (a class of only 2 cores).
# Same as arm-extras.sh's mix part.
if has mix; then
  MP=pb-jacobi-2d,pb-gemm,pb-atax
  MN=npb-cg,npb-mg
  for mx in 8+2 2+8; do
    cpus=$("$B/chalpx_bench" $H $P1 --mix=$mx --print-mix 2>/dev/null | sed -n 's/^mix cpus: //p')
    [[ -n $cpus ]] || { echo "   (no cpu list for mix $mx: skipped)"; continue; }
    nt=$(echo "$cpus" | tr ',' '\n' | wc -l)
    echo "   mix $mx: cpus $cpus"
    for r in $(seq 1 $(( REPS > 1 ? 1 : REPS ))); do
      chalpx mix/$mx-poly-rep$r poly $MP chalpx --run-steps=-1 --mix=$mx; keep mix/$mx
      chalpx mix/$mx-npb-rep$r npb $MN chalpx --run-steps=-1 --mix=$mx; keep mix/$mx
      places=$(echo "$cpus" | sed 's/\([0-9]*\)/{\1}/g')
      OMP_NUM_THREADS=$nt OMP_PLACES="$places" omp mix/$mx-omp-poly-rep$r poly $MP omp-static,omp-dynamic --run-steps=-1; keep mix/$mx
      OMP_NUM_THREADS=$nt OMP_PLACES="$places" omp mix/$mx-omp-npb-rep$r npb $MN omp-static,omp-dynamic --run-steps=-1; keep mix/$mx
      [[ -n $TBB ]] && { run mix/$mx-tbb-poly-rep$r taskset -c $cpus "$TBB" --what=programs --programs=$MP --suites=poly \
          --npb-class=$CLS --poly-size=$PSZ --check-steps=0 --reps=3 --rep-s=$REP_S --modes=tbb-simple --threads=$nt \
          --run-steps=-1 --out="$out"; keep mix/$mx; }
      [[ -n $TBB ]] && { run mix/$mx-tbb-npb-rep$r taskset -c $cpus "$TBB" --what=programs --programs=$MN --suites=npb \
          --npb-class=$CLS --poly-size=$PSZ --check-steps=0 --reps=3 --rep-s=$REP_S --modes=tbb-simple --threads=$nt \
          --run-steps=-1 --out="$out"; keep mix/$mx; }
    done
  done
fi

echo "== pack   ($(date +%H:%M:%S))"
python3 "$here/analysis/analyze.py" "$out" > "$out/summary.md" 2>&1 && echo "   summary: $out/summary.md"
cp "$here/analysis/analyze.py" "$out/" 2>/dev/null
has mix && python3 "$here/analysis/analyze-extra.py" "$out" > "$out/mix-summary.md" 2>&1 && echo "   mixes: $out/mix-summary.md"
tar czf "$out.tar.gz" -C "$(dirname "$out")" "$(basename "$out")"
echo "send back: $out.tar.gz"
