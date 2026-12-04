#!/usr/bin/env python3
# Copyright (c) 2026 Bharath Kollanur
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

"""analyze-extra.py <extras folder>: the results of scripts/arm-extras.sh (and the
mix part of scripts/arm-tbb.sh) in Markdown tables. Standard library only."""
import csv
import glob
import math
import os
import re
import statistics as st
import sys

D = sys.argv[1] if len(sys.argv) > 1 else "."


def rows(pattern):
    out = []
    for f in sorted(glob.glob(os.path.join(D, pattern), recursive=True)):
        with open(f) as fh:
            for r in csv.DictReader(fh):
                if "ms_per_step" in r and r.get("what"):
                    r["_file"] = f
                    out.append(r)
    return out


def steady(rs):
    by = {}
    for r in rs:
        by.setdefault((r["what"], r["mode"]), []).append(float(r["ms_per_step"]))
    return {k: st.median(v) for k, v in by.items()}


def gmean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float("nan")


def table(head, body):
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for b in body:
        print("| " + " | ".join(b) + " |")
    print()


def order(modes):
    return sorted(modes, key=lambda m: (not m.startswith("chalpx"), not m.startswith("hpx"), m))


print(f"# Extras: {os.path.basename(os.path.abspath(D))}\n")
env = os.path.join(D, "env.txt")
if os.path.exists(env):
    print("```\n" + "".join(open(env).readlines()[:3]) + "```\n")

# ---------------------------------------------------------------- corun
for tag, what in (("triad-12+17", "STREAM triad on cpu 12 (LITTLE) and 17 (big)"),
                  ("burst-17", "bursty triad service on cpu 17 (20 ms on, 20 ms off)"),
                  ("triad4", "STREAM triad on cpus 2, 7, 12, 17 (2 LITTLE, 2 big)")):
    S = steady(rows(f"corun/{tag}/*.csv"))
    if not S:
        continue
    progs = sorted({k[0] for k in S})
    modes = order({k[1] for k in S})
    print(f"## A real neighbour: {what}. ms/step (chalpx's speedup over the mode in brackets)\n")
    body = []
    for p in progs:
        h = S.get((p, "chalpx"))
        line = [p]
        for m in modes:
            v = S.get((p, m))
            line.append("-" if v is None else f"{v:.3f}" + (f" ({v / h:.2f})" if h and m != "chalpx" else ""))
        best = min((S[(p, m)] for m in modes if not m.startswith("chalpx") and (p, m) in S), default=None)
        line.append(f"{best / h:.2f}" if best and h else "-")
        body.append(line)
    table(["program"] + modes + ["chalpx vs best other"], body)
    g = gmean([min(S[(p, m)] for m in modes if not m.startswith("chalpx") and (p, m) in S) / S[(p, "chalpx")]
               for p in progs if (p, "chalpx") in S])
    gn = gmean([S[(p, "chalpx-nopre")] / S[(p, "chalpx")] for p in progs if (p, "chalpx") in S and (p, "chalpx-nopre") in S])
    print(f"Geomean: chalpx vs the best other runtime {g:.2f}x; chalpx-nopre / chalpx {gn:.2f}x\n")
    # the neighbour's own progress
    rates = {}
    for f, key in ((f"corun/{tag}-neighbour.txt", None), (f"corun/{tag}-alone.txt", "alone")):
        fp = os.path.join(D, f)
        if not os.path.exists(fp):
            continue
        cur = key
        for line in open(fp, errors="replace"):
            m = re.match(r"== neighbour rate during (chalpx modes|OpenMP/TBB)", line)
            if m:
                cur = "CHALPX" if m.group(1) == "chalpx modes" else "OpenMP/TBB"
                continue
            m = re.search(r"([\d.]+) work units/s", line)
            if m and cur:
                rates.setdefault(cur, []).append(float(m.group(1)))
    if rates:
        al = st.median(rates["alone"]) if rates.get("alone") else None
        parts = []
        for k in ("alone", "CHALPX", "OpenMP/TBB"):
            if rates.get(k):
                v = st.median(rates[k])
                parts.append(f"{k} {v:.1f}" + (f" ({v / al:.2f} of alone)" if al and k != "alone" else ""))
        print("The neighbour's own work rate (median of 10 s samples): " + ", ".join(parts) + "\n")

# ---------------------------------------------------------------- mix
mixes = sorted({os.path.basename(os.path.dirname(f)) for f in glob.glob(os.path.join(D, "mix/*/*.csv"))},
               key=lambda m: (-sum(map(int, m.split("+"))), m))
if mixes:
    print("## Other big/LITTLE mixes (B+L cores, the same cpus for every runtime): ms/step\n")
    body, gs = [], {}
    for mx in mixes:
        S = steady(rows(f"mix/{mx}/*.csv"))
        for p in sorted({k[0] for k in S}):
            h = S.get((p, "chalpx"))
            others = {m: v for (pp, m), v in S.items() if pp == p and m != "chalpx"}
            if not others:
                continue
            bm = min(others, key=others.get)
            r = others[bm] / h if h else None
            gs.setdefault(mx, []).append(r)
            body.append([mx, p, f"{h:.3f}" if h else "-", bm, f"{others[bm]:.3f}", f"{r:.2f}" if r else "-"])
    table(["mix", "program", "chalpx ms", "best other", "its ms", "chalpx speedup"], body)
    print("Geomean chalpx speedup over the best other runtime per mix: " +
          ", ".join(f"{mx} {gmean(v):.2f}x" for mx, v in gs.items()) + "\n")

# ---------------------------------------------------------------- sweep
conds = [c for c in ("quiet", "cpu17", "caller") if glob.glob(os.path.join(D, f"sweep/{c}/*/*.csv"))]
if conds:
    print("## Threshold sensitivity (chalpx, one threshold changed at a time): ms/step, ratio to the defaults\n")
    variants = ["base", "lvl0.08", "lvl0.30", "retry64", "retry1024", "hop0.15", "hop0.60"]
    names = {"base": "defaults (0.15, 256, 0.30)", "lvl0.08": "sit-out level 0.08", "lvl0.30": "sit-out level 0.30",
             "retry64": "retry after 64", "retry1024": "retry after 1024", "hop0.15": "caller level 0.15",
             "hop0.60": "caller level 0.60"}
    for c in conds:
        S = {v: steady(rows(f"sweep/{c}/{v}/*.csv")) for v in variants}
        progs = sorted({k[0] for v in S.values() for k in v})
        body = []
        for v in variants:
            if not S[v]:
                continue
            line = [names[v]]
            rs = []
            for p in progs:
                x, b = S[v].get((p, "chalpx")), S["base"].get((p, "chalpx"))
                line.append("-" if x is None else f"{x:.3f}" + (f" ({x / b:.2f})" if b and v != "base" else ""))
                if x and b:
                    rs.append(x / b)
            line.append(f"{gmean(rs):.2f}" if v != "base" and rs else "-")
            body.append(line)
        print(f"### {c}\n")
        table(["thresholds"] + progs + ["geomean ratio"], body)

# ---------------------------------------------------------------- overhead
of = os.path.join(D, "overhead/chalpx.txt")
if os.path.exists(of):
    lines = [l.rstrip() for l in open(of, errors="replace")]
    try:
        i = next(k for k, l in enumerate(lines) if "== overhead" in l or "what one loop call costs" in l)
        print("## What one loop call costs (--overhead)\n\n```")
        print("\n".join(lines[i:i + 40]))
        print("```\n")
    except StopIteration:
        print("## Overhead: see overhead/chalpx.txt\n")
