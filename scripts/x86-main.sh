#!/usr/bin/env bash
# Copyright (c) 2026 Bharath Kollanur
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

# x86-main.sh: the interference study on a SYMMETRIC x86 server (every core
# the same; SMT off), about 1.5 hours: quiet node (NAS, PolyBench, LULESH),
# one busy core and one busy core per socket, the late neighbour, and the
# loop-call overhead.
#
# Normally started by ../run-benchmarks-x86.sh. Alone:
#   bash scripts/x86-main.sh [--quick] [--part=a,b]      (REPS=n for fewer processes)
# Results: results/x86-main-<host>-<date>/ and a .tar.gz of it (summary .md inside).
# Toolchain: CHALPX_CXX, HPX_DIR, TBB_DIR, CHALPX_OMP_PREFIX (see README.md).
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
quick=0; any=0
parts=quiet,noisy,drift,overhead
for a in "$@"; do
  case $a in --quick|-quick|quick) quick=1 ;; --any-machine|-any-machine) any=1 ;;
    --part=*|-part=*|--parts=*|-parts=*) parts=${a#*=} ;;
    *) echo "unknown option $a (use --quick or --part=...)"; exit 1 ;; esac
done
if [[ $(uname -m) != x86_64 ]] && (( ! any )); then
  echo "STOP: this is $(uname -m) ($(hostname)). This script is for an x86 node."
  exit 1
fi
# one hardware thread per core: with SMT on, HPX, OpenMP and TBB would share cores
tpc=$(lscpu 2>/dev/null | awk -F: '/^Thread\(s\) per core/ {gsub(/ /, "", $2); print $2}')
if [[ ${tpc:-1} != 1 ]] && [[ -z ${ALLOW_SMT:-} ]]; then
  echo "STOP: $(hostname) has $tpc hardware threads per core (SMT on). Use a node without SMT"
  echo "      (try the other partition), or ALLOW_SMT=1 bash scripts/x86-main.sh to run anyway."
  exit 1
fi
inst=/work/$USER/install

# ---- HPX for x86: HPX_DIR, else the first x86-64 install found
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
# the compiler HPX was built with (a C++ library must be used with its own compiler)
hpx_cxx=$(sed -n '/^set(HPX_CXX_COMPILER$/{n;p}' "$hpx_dir/HPXConfig.cmake" | tr -d ' "')
cxx=${CHALPX_CXX:-$hpx_cxx}
[[ -n ${CXX:-} && ${CXX} != "$cxx" ]] && echo "note: ignoring CXX=$CXX from your shell; using $cxx (set CHALPX_CXX=... to change)"
unset CXX
if [[ ! -x $cxx ]]; then
  echo "HPX at $hpx_dir was built with $hpx_cxx, which is not here."
  echo "Load that compiler (module load ...) or set CHALPX_CXX=/path/to/the/same/compiler."
  exit 1
fi
# a compiler outside /usr brings its own libstdc++: the programs (and HPX)
# need it at run time, not the older one in /lib64
for d in "$(dirname "$cxx")/../lib64" "$(dirname "$cxx")/../lib"; do
  [[ -e $d/libstdc++.so.6 ]] && { d=$(cd "$d" && pwd); export LD_LIBRARY_PATH="$d${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; echo "   libstdc++: $d"; break; }
done
NC=$(nproc)
out="${CHALPX_RESULTS:-$here/results}/x86-main-$(hostname)-$(date +%Y%m%d-%H%M)"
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
omp_how="the compiler's own OpenMP"
omp_lib=$(ls "$omp_prefix"/lib/libomp.so "$omp_prefix"/lib64/libomp.so "$omp_prefix"/lib/*-linux-gnu/libomp.so 2>/dev/null | head -1)
omp_arg=
if [[ -n $omp_lib ]]; then
  omp_arg="-DCHALPX_OMP_PREFIX=$omp_prefix"
  export LD_LIBRARY_PATH="$(dirname "$omp_lib")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  omp_how="libomp ($omp_lib)"
  echo "   libomp: $omp_lib"
else
  echo "   no libomp under $omp_prefix: OpenMP comes from the compiler (libgomp with gcc)"
fi

# ---- oneTBB: TBB_DIR, else /work/$USER/install/__tbb, else build it there
tbb_prefix=$inst/__tbb-x86_64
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
    # oneTBB is a C++ library with a C interface to its runtime: build it with
    # the system compiler (matches the system C library; a module gcc can
    # leave __stack_chk_guard undefined). TBB_CXX=... to choose another.
    tcxx=${TBB_CXX:-$( [[ -x /usr/bin/g++ ]] && echo /usr/bin/g++ || echo "$cxx")}
    ccomp=$(dirname "$tcxx")/$(basename "$tcxx" | sed 's/clang++/clang/; s/g++/gcc/; s/icpx/icx/')
    echo "   (oneTBB compiler: $tcxx)"
    "$CMAKE" -S "$src" -B "$src/build-x86_64" $gen -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="$tcxx" \
      -DCMAKE_C_COMPILER="$ccomp" -DTBB_TEST=OFF -DTBB_EXAMPLES=OFF -DTBB_STRICT=OFF \
      -DCMAKE_INSTALL_PREFIX="$tbb_prefix" -DCMAKE_INSTALL_LIBDIR=lib &&
    "$CMAKE" --build "$src/build-x86_64" -j 16 && "$CMAKE" --install "$src/build-x86_64"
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
    -DCMAKE_CXX_COMPILER="$cxx" -DHPX_DIR="$hpx_dir" -DCHALPX_PLUGIN=${CHALPX_PLUGIN:-OFF} -DCHALPX_NATIVE=ON $omp_arg $tbb_arg &&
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
  echo "lscpu:"; lscpu
  echo "other users of the node:"; ps -eo user,pid,pcpu,comm --sort=-pcpu | head -8; } > "$out/env.txt" 2>&1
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

# OpenMP: every core, one thread per core, spinning between loops
export OMP_NUM_THREADS=$NC OMP_PLACES=cores OMP_PROC_BIND=spread OMP_WAIT_POLICY=active
export TBB_NUM_THREADS=$NC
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
    echo "   STOP: use another node, or IGNORE_BUSY=1 bash scripts/x86-main.sh ... to run anyway"
    exit 1
  fi
fi

if (( quick )); then
  REPS=1; CLS=S; PSZ=SMALL; LEARN=2; REP_S=0.1; JSTEPS=200; CSTEPS=20; DSLEEP=1; export LULESH_S=${LULESH_S:-16}
else
  REPS=${REPS:-3}; CLS=B; PSZ=LARGE; LEARN=15; REP_S=0.5; JSTEPS=${DRIFT_JSTEPS:-30000}; CSTEPS=${DRIFT_CSTEPS:-150}; DSLEEP=3
fi
POLY=pb-gemm,pb-2mm,pb-atax,pb-bicg,pb-mvt,pb-gesummv,pb-syr2k,pb-jacobi-2d,pb-heat-3d,pb-fdtd-2d
NPB=npb-cg,npb-ep,npb-is,npb-mg,npb-ft
NOISY_POLY=pb-jacobi-2d,pb-heat-3d,pb-atax,pb-gemm,pb-syr2k
NOISY_NPB=npb-cg,npb-mg,npb-ft
QM="chalpx,chalpx-nopre,hpx-seq20"
XM="chalpx,chalpx-nohop,chalpx-nopre,hpx-seq20"
OM="omp-static,omp-dynamic"
XO="omp-static,omp-dynamic"
APP=lulesh,lulesh-c4
export LULESH_S=${LULESH_S:-48}
export CHALPX_LOOP_TIMES=1
TM="tbb-simple,tbb-affinity"
echo "   PolyBench $PSZ and NAS class $CLS, $REPS fresh processes each; parts: $parts"

# the neighbour: a spin loop on given cores (always killed when the script ends)
spin_pids=
spin_on()  { local c; for c in "$@"; do taskset -c "$c" sh -c 'while :; do :; done' & spin_pids="$spin_pids $!"; done
             echo "   spin loop on cpu $* (pid$spin_pids)"; }
spin_off() { [[ -n $spin_pids ]] && { { kill $spin_pids; wait $spin_pids; } 2>/dev/null; spin_pids=; }; return 0; }
trap spin_off EXIT INT TERM

# The busy cores: the 4th core of the first socket (A), and the 4th core of
# the last socket (B; on one socket, the core half way up). Never cpu 0.
pkg_cpus() { local c; for c in /sys/devices/system/cpu/cpu[0-9]*; do
  [[ $(cat $c/topology/physical_package_id 2>/dev/null) == $1 ]] && echo ${c##*cpu}; done | sort -n; }
pkgs=($(cat /sys/devices/system/cpu/cpu[0-9]*/topology/physical_package_id 2>/dev/null | sort -nu))
first=($(pkg_cpus ${pkgs[0]:-0}))
CPU_A=${CPU_A:-${first[3]:-3}}
if (( ${#pkgs[@]} > 1 )); then last=($(pkg_cpus ${pkgs[-1]})); CPU_B=${CPU_B:-${last[3]}}
else CPU_B=${CPU_B:-$(( NC / 2 + 3 ))}; fi
echo "   $NC cores, ${#pkgs[@]} socket(s); busy cores for the noisy parts: $CPU_A and $CPU_B"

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
      --check-steps=0 --reps=3 --rep-s=$REP_S --modes=$m --threads=$NC --out="$out" "$@"
}
# (no correctness checks here: --no-check / --check-steps=0; run-tests.sh does them)

# ---- quiet: the node as it is (no neighbour)
if has quiet; then
  for r in $(seq 1 $REPS); do
    chalpx poly/rep$r poly $POLY $(rot $QM $((r-1))) --run-steps=-1 --plans="$out/poly/plans-rep$r.txt"; keep poly/rep$r
    chalpx npb/rep$r npb $NPB $(rot $QM $((r-1))) --run-steps=-1 --plans="$out/npb/plans-rep$r.txt"; keep npb/rep$r
    chalpx app/rep$r lulesh $APP $(rot $QM $((r-1))) --run-steps=-1 --plans="$out/app/plans-rep$r.txt"; keep app/rep$r
    omp app/omp-rep$r lulesh $APP $(rot $OM $((r-1))) --run-steps=-1; keep app/base
    tbb app/tbb-rep$r lulesh $APP $(rot $TM $((r-1))) --run-steps=-1; keep app/base
    omp poly/omp-rep$r poly $POLY $(rot $OM $((r-1))) --run-steps=-1; keep poly/base
    omp npb/omp-rep$r npb $NPB $(rot $OM $((r-1))) --run-steps=-1; keep npb/base
    tbb poly/tbb-rep$r poly $POLY $(rot $TM $((r-1))) --run-steps=-1; keep poly/base
    tbb npb/tbb-rep$r npb $NPB $(rot $TM $((r-1))) --run-steps=-1; keep npb/base
  done
fi

# noisy_set <tag> <extra options>: one neighbour condition, REPS processes
noisy_set() {
  local tag=$1; shift
  for r in $(seq 1 $REPS); do
    chalpx noisy/$tag-poly-rep$r poly $NOISY_POLY $(rot $XM $((r-1))) --run-steps=-1 "$@"; keep noisy/$tag
    chalpx noisy/$tag-npb-rep$r npb $NOISY_NPB $(rot $XM $((r-1))) --run-steps=-1 "$@"; keep noisy/$tag
    omp noisy/$tag-omp-poly-rep$r poly $NOISY_POLY $(rot $XO $((r-1))) --run-steps=-1 "$@"; keep noisy/$tag
    omp noisy/$tag-omp-npb-rep$r npb $NOISY_NPB $(rot $XO $((r-1))) --run-steps=-1 "$@"; keep noisy/$tag
    tbb noisy/$tag-tbb-poly-rep$r poly $NOISY_POLY tbb-simple --run-steps=-1 "$@"; keep noisy/$tag
    tbb noisy/$tag-tbb-npb-rep$r npb $NOISY_NPB tbb-simple --run-steps=-1 "$@"; keep noisy/$tag
    chalpx noisy/$tag-app-rep$r lulesh lulesh $(rot $XM $((r-1))) --run-steps=-1 "$@"; keep noisy/$tag
    omp noisy/$tag-omp-app-rep$r lulesh lulesh $(rot $XO $((r-1))) --run-steps=-1 "$@"; keep noisy/$tag
    tbb noisy/$tag-tbb-app-rep$r lulesh lulesh tbb-simple --run-steps=-1 "$@"; keep noisy/$tag
  done
}

# ---- noisy: a busy neighbour for the whole run (core A; then core A and core B)
if has noisy; then
  REPS_SAVE=$REPS; REPS=$(( REPS > 2 ? 2 : REPS ))
  for cs in $CPU_A "$CPU_A $CPU_B"; do
    spin_on $cs
    noisy_set cpu${cs// /+}
    spin_off
  done
  REPS=$REPS_SAVE
fi

# ---- caller: a spinner on the core of each mode's caller (main thread)
if has caller; then
  REPS_SAVE=$REPS; REPS=$(( REPS > 2 ? 2 : REPS ))
  noisy_set cpucaller --spin-caller
  REPS=$REPS_SAVE
fi

# ---- drift: the neighbour (core A) arrives DSLEEP s into a run.
# Each mode its own process, once without and once with the late neighbour.
if has drift; then
  for k in 1 2; do
    for w in quiet late; do
      for pr in pb-jacobi-2d:$JSTEPS:poly npb-cg:$CSTEPS:npb; do
        IFS=: read -r p st su <<< "$pr"
        for m in chalpx chalpx-nopre hpx-seq20 omp-static omp-dynamic tbb-simple; do
          if [[ $w == late ]]; then taskset -c $CPU_A sh -c "sleep $DSLEEP; while :; do :; done" & spin_pids=" $!"; disown $!; fi
          case $m in
            omp-*) omp drift/$w-$p-$m-$k $su $p $m --run-steps=$st ;;
            tbb-*) tbb drift/$w-$p-$m-$k $su $p $m --run-steps=$st ;;
            *) chalpx drift/$w-$p-$m-$k $su $p $m --run-steps=$st ;;
          esac
          keep drift/$w
          if [[ $w == late ]]; then { pkill -P ${spin_pids# }; kill $spin_pids; } 2>/dev/null; spin_pids=; fi
        done
      done
    done
  done
fi

# ---- overhead: one loop call's cost (CHALPX's own table, then HPX's for_loop
# and fork_join_executor next to CHALPX through R.loop and its HPX executor)
if has overhead; then
  oreps=2000; (( quick )) && oreps=200
  run overhead/chalpx "$B/chalpx_bench" $H $P1 --overhead --overhead-reps=$oreps --out="$out"; keep overhead
  run overhead/exec "$B/chalpx_bench" $H $P1 --exec-overhead --overhead-reps=$oreps --out="$out"; keep overhead
fi

echo "== pack   ($(date +%H:%M:%S))"
python3 "$here/analysis/analyze.py" "$out" > "$out/summary.md" 2>&1 && echo "   summary: $out/summary.md"
if has overhead; then
  { echo; echo "## What one loop call costs (overhead/chalpx.txt)"; echo; echo '```'
    sed -n '/== overhead/,$p' "$out/overhead/chalpx.txt" 2>/dev/null | head -80; echo '```'
    echo; echo "## Next to HPX's for_loop and fork_join_executor (overhead/exec.txt)"; echo; echo '```'
    sed -n '/== exec-overhead/,/^sit-out/p' "$out/overhead/exec.txt" 2>/dev/null | grep -v '^sit-out check'; echo '```'
  } >> "$out/summary.md"
fi
cp "$here/analysis/analyze.py" "$out/" 2>/dev/null
tar czf "$out.tar.gz" -C "$(dirname "$out")" "$(basename "$out")"
echo "send back: $out.tar.gz"
