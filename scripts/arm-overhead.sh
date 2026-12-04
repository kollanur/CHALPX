#!/usr/bin/env bash
# Copyright (c) 2026 Bharath Kollanur
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

# arm-overhead.sh: what one loop call costs on the DGX Spark, about 5 minutes
# (plus the build when run alone):
#   exec-overhead: HPX's default for_loop, for_loop on HPX's fork_join_executor
#      (static and dynamic), the CHALPX runner with its hot team, the whole
#      CHALPX system through R.loop and through for_loop on the CHALPX executor
#      (include/chalpx/executor.hpp). One pool of all 20 cores (--pools=1), so
#      the fork_join_executor (which serves one pool) spans every core too.
#   variants: two kernels in 12 code versions (unroll x prefetch), each timed
#      alone on one big and one LITTLE core.
# (The executor's correctness check, --exec-check, is in ../run-tests.sh.)
#
# Normally started by ../run-benchmarks-arm.sh. Alone:
#   bash scripts/arm-overhead.sh            (--quick: fewer calls, ~1 min)
# Results: results/overhead-<host>-<date>/ and a .tar.gz of it (summary.md inside).
# Toolchain: CHALPX_CXX, HPX_DIR (see README.md), as the other scripts.
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
quick=0; any=0
for a in "$@"; do
  case $a in --quick|-quick|quick) quick=1 ;; --any-machine|-any-machine) any=1 ;;
    *) echo "unknown option $a (use --quick)"; exit 1 ;; esac
done
if [[ $(uname -m) != aarch64 ]] && (( ! any )); then
  echo "STOP: this is $(uname -m) ($(hostname)), not the Spark. Run it inside your srun job on a Spark node."
  exit 1
fi
inst=/work/${USER:-$(id -un)}/install
cxx=${CHALPX_CXX:-$inst/__llvm/bin/clang++}
[[ -n ${CXX:-} && ${CXX} != "$cxx" ]] && echo "note: ignoring CXX=$CXX from your shell; using $cxx (set CHALPX_CXX=... to change)"
unset CXX
hpx_dir=${HPX_DIR:-$inst/__hpx-clang/lib/cmake/HPX}
[[ -x $cxx ]] || { echo "no compiler at $cxx (set CHALPX_CXX=...)"; exit 1; }
[[ -d $hpx_dir ]] || { echo "no HPX at $hpx_dir (set HPX_DIR=...)"; exit 1; }
out="${CHALPX_RESULTS:-$here/results}/overhead-$(hostname)-$(date +%Y%m%d-%H%M)"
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

# ---- build (chalpx_bench and variants), unless run-benchmarks-arm.sh built already
B="$here/build-$(uname -m)"
if [[ -n ${CHALPX_REUSE_BUILD:-} && -x $B/chalpx_bench && -x $B/variants ]]; then
  echo "== build: reusing $B"
else
  echo "== build chalpx_bench, variants (CXX=$cxx, HPX_DIR=$hpx_dir)   ($(date +%H:%M:%S))"
  { "$CMAKE" -S "$here" -B "$B" $gen -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="$cxx" -DHPX_DIR="$hpx_dir" &&
    "$CMAKE" --build "$B" -j 16 --target chalpx_bench variants -v; } > "$out/build.txt" 2>&1 \
    || { echo "build failed, see $out/build.txt"; tail -30 "$out/build.txt"; exit 1; }
fi
H="--hpx:threads=all"

{ echo "date: $(date -Is)"; uname -a; echo "nproc: $(nproc)"; "$cxx" --version | head -1
  echo "slurm job: ${SLURM_JOB_ID:-none} cpus: $(taskset -pc $$ 2>/dev/null)"
  echo "HPX_DIR: $hpx_dir"
  grep -h -E '#define HPX_VERSION_(FULL|STR|DATE|TAG)' "$hpx_dir"/../../../include/hpx/config/version.hpp 2>/dev/null
  echo "governors:"; cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor 2>/dev/null | sort | uniq -c
  echo "vLLM / other users of the node:"; ps -eo user,pid,pcpu,comm --sort=-pcpu | head -8; } > "$out/env.txt" 2>&1

run() {  # run <name> <command...>   (output: $out/<name>.txt)
  local name=$1; shift
  echo "== $name   ($(date +%H:%M:%S))"
  timeout ${RUN_TIMEOUT:-900} "$@" > "$out/$name.txt" 2>&1
  local rc=$?
  (( rc )) && echo "   (exit code $rc, see $out/$name.txt)"
  return 0
}

reps=2000
(( quick )) && reps=200
run exec-overhead "$B/chalpx_bench" $H --pools=1 --exec-overhead --overhead-reps=$reps --out="$out"
sed -n '/== exec-overhead/,/^$/p' "$out/exec-overhead.txt" | sed 's/^/   /'
# variants: picks one big and one LITTLE core itself (by cpuinfo_max_freq)
run variants "$B/variants"

# ---- summary
{ echo "# Loop-call overhead on $(hostname), $(date '+%F %H:%M')"
  echo; echo "## exec-overhead (us per loop call, median of $reps)"; echo; echo '```'
  sed -n '/== exec-overhead/,/^sit-out/p' "$out/exec-overhead.txt" | grep -v '^sit-out check'; echo '```'
  echo; echo "## variants (code versions on one big and one LITTLE core)"; echo; echo '```'
  cat "$out/variants.txt"; echo '```'
} > "$out/summary.md" 2>&1
echo "   summary: $out/summary.md"
tar czf "$out.tar.gz" -C "$(dirname "$out")" "$(basename "$out")"
echo "send back: $out.tar.gz"
