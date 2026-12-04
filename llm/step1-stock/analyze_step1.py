#!/usr/bin/env python3
# Copyright (c) 2026 Bharath Kollanur
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

"""Step 1 analysis: python3 analyze_step1.py results/llm1-<host>-<stamp>  -> Markdown on stdout."""
import glob, json, os, statistics as st, sys
from collections import defaultdict

out = sys.argv[1]
runs = defaultdict(list)      # (part, model, cfg, noise, phase) -> [avg tok/s per process]
for f in sorted(glob.glob(os.path.join(out, "raw", "*.jsonl"))):
    if os.path.basename(f).startswith("neighbour"):
        continue
    for line in open(f):
        if "\t" not in line:
            continue
        tag, js = line.split("\t", 1)
        try:
            d = json.loads(js)
        except ValueError:
            continue
        part, model, cfg, noise, proc = tag.split("|")
        phase = "pp" if int(d.get("n_prompt", 0)) > 0 else "tg"
        runs[(part, model, cfg, noise, phase)].append(float(d["avg_ts"]))

def med(k):
    v = runs.get(k)
    return st.median(v) if v else None

def fmt(x, nd=1):
    return "n/a" if x is None else f"{x:.{nd}f}"

models = sorted({k[1] for k in runs}, key=lambda m: (m != "small", m))
cfgs = ["omp-all20", "omp-all16", "omp-all14", "omp-all12", "omp-big10", "omp-little10",
        "pool-all20", "pool-big10", "pool-little10", "pool-mix5+5"]
print(f"# Step 1 results: stock llama.cpp on the GB10 ({os.path.basename(out)})\n")
info = os.path.join(out, "info.txt")
if os.path.exists(info):
    print("```\n" + open(info).read().strip() + "\n```\n")

verdict = []
for m in models:
    print(f"## Model: {m}\n")
    print("### Quiet node, by core set (median tokens/s over processes; ratio to stock 20 threads)\n")
    print("| configuration | prompt (pp512) | ratio | generation (tg128) | ratio | processes |")
    print("|---|--:|--:|--:|--:|--:|")
    base = {ph: med(("cores", m, "omp-all20", "quiet", ph)) for ph in ("pp", "tg")}
    best = {}
    for c in cfgs:
        row = {ph: med(("cores", m, c, "quiet", ph)) for ph in ("pp", "tg")}
        if row["pp"] is None and row["tg"] is None:
            continue
        for ph in ("pp", "tg"):
            if row[ph] is not None and (ph not in best or row[ph] > best[ph][1]):
                best[ph] = (c, row[ph])
        r = {ph: (row[ph] / base[ph] if row[ph] and base[ph] else None) for ph in ("pp", "tg")}
        n = len(runs.get(("cores", m, c, "quiet", "tg"), []))
        print(f"| {c} | {fmt(row['pp'])} | {fmt(r['pp'],2)} | {fmt(row['tg'])} | {fmt(r['tg'],2)} | {n} |")
    print()
    # criterion 1: fewer (big) cores beat all 20 for generation
    b10 = max([x for x in (med(("cores", m, "omp-big10", "quiet", "tg")), med(("cores", m, "pool-big10", "quiet", "tg"))) if x] or [0])
    c1 = base["tg"] and b10 > base["tg"]
    # criterion 2: best core set differs between phases
    c2 = "pp" in best and "tg" in best and best["pp"][0] != best["tg"][0]
    print("### Pass criteria\n")
    print(f"1. 10 big cores beat stock 20 threads for generation: **{'YES' if c1 else 'no'}** "
          f"(best 10-big {fmt(b10)} vs 20 threads {fmt(base['tg'])} tok/s"
          + (f", {b10/base['tg']:.2f}x" if c1 or (b10 and base['tg']) else "") + ")")
    if "pp" in best and "tg" in best:
        print(f"2. Best core set differs between phases: **{'YES' if c2 else 'no'}** "
              f"(prompt: {best['pp'][0]} {fmt(best['pp'][1])}; generation: {best['tg'][0]} {fmt(best['tg'][1])} tok/s)")
    # criterion 3: one busy core costs >= 20%
    print("\n### Neighbours: slowdown = quiet tok/s / tok/s with the neighbour (paired, same processes)\n")
    print("| configuration | neighbour | prompt slowdown | generation slowdown |")
    print("|---|---|--:|--:|")
    worst = 0.0; worst_one_core = 0.0
    for c in cfgs:
        q = {ph: med(("noise", m, c, "quiet", ph)) for ph in ("pp", "tg")}
        if q["tg"] is None:
            continue
        for nz in ("spin-big", "spin-big+little", "spin-main", "llama-2core"):
            v = {ph: med(("noise", m, c, nz, ph)) for ph in ("pp", "tg")}
            if v["tg"] is None:
                continue
            s = {ph: (q[ph] / v[ph] if q[ph] and v[ph] else None) for ph in ("pp", "tg")}
            print(f"| {c} | {nz} | {fmt(s['pp'],2)}x | {fmt(s['tg'],2)}x |")
            for ph in ("pp", "tg"):
                if s[ph]:
                    worst = max(worst, s[ph])
                    if nz in ("spin-big", "spin-main"):
                        worst_one_core = max(worst_one_core, s[ph])
    c3 = worst_one_core >= 1.20
    print(f"\n3. One busy core costs 20% or more: **{'YES' if c3 else 'no'}** "
          f"(worst one-core slowdown {worst_one_core:.2f}x; worst of all neighbours {worst:.2f}x)\n")
    verdict.append((m, c1, c2, c3))

nb = os.path.join(out, "raw", "neighbour-llama.jsonl")
if os.path.exists(nb):
    ts = [float(json.loads(l)["avg_ts"]) for l in open(nb) if l.strip().startswith("{")]
    if ts:
        print(f"Neighbour llama.cpp (2 threads, cpus 12+17) generation: median {st.median(ts):.1f} tok/s over {len(ts)} runs.\n")

print("## Verdict\n")
for m, c1, c2, c3 in verdict:
    n = sum([bool(c1), bool(c2), bool(c3)])
    print(f"- {m}: {n} of 3 criteria hold -> " + ("**Step 1 passes**: the problem is real for llama.cpp on the GB10." if n else "no criterion holds."))
