#!/usr/bin/env python3
# Copyright (c) 2026 Bharath Kollanur
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

"""analyze_step3.py <results/llm3-...>: summary.md for the Step 3 run (standard library only)."""
import glob, json, math, os, re, statistics as st, sys

R = sys.argv[1]
raw = os.path.join(R, "raw")

def gmean(v):
    v = [x for x in v if x and x > 0]
    return math.exp(sum(map(math.log, v)) / len(v)) if v else float("nan")

def med(v):
    v = [x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return st.median(v) if v else float("nan")

# ---------------------------------------------------------------- llama-bench rows
B = {}   # (part, model, name, noise, proc) -> {"pp": ts, "tg": ts, "tg_s": [...], "err": text}
for f in sorted(glob.glob(os.path.join(raw, "*.jsonl"))):
    if f.endswith((".server.jsonl", ".neighbour.jsonl")):
        continue
    for line in open(f):
        if "\t" not in line:
            continue
        tag, js = line.rstrip("\n").split("\t", 1)
        try:
            d = json.loads(js)
        except ValueError:
            continue
        part, model, name, noise, proc = tag.split("|")
        k = (part, model, name, noise, proc)
        e = B.setdefault(k, {"file": f})
        if d.get("n_prompt", 0) > 0 and d.get("n_gen", 0) == 0:
            e["pp"] = d["avg_ts"]
        elif d.get("n_gen", 0) > 0:
            e["tg"] = d["avg_ts"]; e["tg_s"] = d.get("samples_ts", [])
for k, e in B.items():
    try:
        e["err"] = open(e["file"] + ".err").read()
    except OSError:
        e["err"] = ""

def val(model, name, noise, what, part=None):
    return med([e.get(what) for k, e in B.items() if k[1] == model and k[2] == name and k[3] == noise
                and (part is None or k[0] == part)])

def oracle(model, noise, what):
    v = [val(model, n, noise, what) for n in ("oracle-big", "oracle-all")]
    v = [x for x in v if not math.isnan(x)]
    if noise == "quiet":
        v = [x for x in (val(model, "pool-all20", "quiet", what), val(model, "pool-big10", "quiet", what)) if not math.isnan(x)]
    return max(v) if v else float("nan")

def f1(x):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.1f}"

def f2(x):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.2f}x"

out = []
P = out.append
info = open(os.path.join(R, "info.txt")).read() if os.path.exists(os.path.join(R, "info.txt")) else ""
P(f"# Step 3 results: CHALPX inside llama.cpp ({os.path.basename(R.rstrip('/'))})\n")
P("```\n" + info.strip() + "\n```\n")

# ---------------------------------------------------------------- identity
ids = sorted(glob.glob(os.path.join(raw, "identity-*.txt")))
if ids:
    P("## 1. Same tokens? (greedy decoding, fixed prompt)\n")
    P("| model | configuration | neighbour | tokens identical to upstream pinned all-20 | first difference (char) |")
    P("|---|---|---|---|--:|")
    refs = {}
    for f in ids:
        m = re.match(r"identity-(small|large)-(.+)-(quiet|spin-big|spin-main|spin-bigplittle|server|llama-2core|spin-moving)\.txt$", os.path.basename(f))
        if m and m.group(2) == "pool-all20" and m.group(3) == "quiet":
            refs[m.group(1)] = open(f, errors="replace").read()
    for f in ids:
        m = re.match(r"identity-(small|large)-(.+)-(quiet|spin-big|spin-main|spin-bigplittle|server|llama-2core|spin-moving)\.txt$", os.path.basename(f))
        if not m:
            continue
        model, name, noise = m.groups()
        if name == "pool-all20" and noise == "quiet":
            continue
        t = open(f, errors="replace").read(); r = refs.get(model)
        if r is None:
            P(f"| {model} | {name} | {noise} | no reference | - |"); continue
        same = t == r and len(t) > 0
        diff = next((i for i, (a, b) in enumerate(zip(t, r)) if a != b), min(len(t), len(r))) if not same else "-"
        P(f"| {model} | {name} | {noise} | {'**yes**' if same else 'NO'} | {diff} |")
    P("")

# ---------------------------------------------------------------- per model tables
MAINN = ["stock-all20", "pool-all20", "pool-big10", "chalpx-all20", "chalpx-big10"]
for model in ("small", "large"):
    noises = [n for n in ("quiet", "spin-big", "spin-big+little", "spin-main", "llama-2core", "server", "spin-moving")
              if any(k[1] == model and k[3] == n for k in B)]
    if not noises:
        continue
    label = {"small": "Llama 3.2 1B Q4_K_M", "large": "Llama 3.1 8B Q4_K_M"}[model]
    P(f"## Model {model} ({label})\n")
    for what, wname in (("tg", "generation (tg128)"), ("pp", "prompt (pp512)")):
        P(f"### {wname}: tokens/s (median over processes)\n")
        P("| neighbour | stock 20 | pinned 20 | pinned 10 big | oracle | **CHALPX 20** | CHALPX 10 big | CHALPX 20 / stock | CHALPX 20 / best pinned | CHALPX 20 / oracle |")
        P("|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
        r_stock, r_pin, r_or = [], [], []
        for nz in noises:
            v = {n: val(model, n, nz, what) for n in MAINN}
            o = oracle(model, nz, what)
            bp = max([x for x in (v["pool-all20"], v["pool-big10"]) if not math.isnan(x)] or [float("nan")])
            h = v["chalpx-all20"]
            a, b, c = h / v["stock-all20"], h / bp, h / o
            if nz != "quiet":
                r_stock.append(a); r_pin.append(b); r_or.append(c)
            P(f"| {nz} | {f1(v['stock-all20'])} | {f1(v['pool-all20'])} | {f1(v['pool-big10'])} | {f1(o)} | **{f1(h)}** | {f1(v['chalpx-big10'])} | {f2(a)} | {f2(b)} | {f2(c)} |")
        P(f"| geomean of the busy cases | | | | | | | {f2(gmean(r_stock))} | {f2(gmean(r_pin))} | {f2(gmean(r_or))} |")
        P("")
    P("Oracle = upstream pinned on the cores the neighbour leaves free (best of big-only and all, chosen with hindsight); quiet: best of pinned 20 / pinned 10 big. "
      "For spin-moving no fixed set avoids the neighbour: the oracle there leaves out every core the neighbour visits (a static choice).\n")

    P("### Slowdown with the neighbour (quiet tokens/s / tokens/s with it, generation)\n")
    P("| neighbour | stock 20 | pinned 20 | pinned 10 big | CHALPX 20 | CHALPX 10 big |")
    P("|---|--:|--:|--:|--:|--:|")
    for nz in noises:
        if nz == "quiet":
            continue
        P("| " + nz + " | " + " | ".join(f2(val(model, n, "quiet", "tg") / val(model, n, nz, "tg")) for n in MAINN) + " |")
    P("")

    abl = [n for n in ("chalpx-all20-nosit", "chalpx-all20-nohop", "chalpx-all20-nolearn", "chalpx-all20-noseed") if any(k[1] == model and k[2] == n for k in B)]
    if abl:
        P("### Ablations (process 1, generation tokens/s)\n")
        P("| neighbour | CHALPX 20 | no sit-out (and no caller move) | no caller move | no learner | no start-up check |")
        P("|---|--:|--:|--:|--:|--:|")
        for nz in noises:
            P(f"| {nz} | {f1(val(model, 'chalpx-all20', nz, 'tg', model))} | " +
              " | ".join(f1(val(model, n, nz, 'tg')) for n in ("chalpx-all20-nosit", "chalpx-all20-nohop", "chalpx-all20-nolearn", "chalpx-all20-noseed")) + " |")
        P("")

    # CHALPX decisions
    P("### What CHALPX did (generation runs, summed over processes)\n")
    P("| configuration | neighbour | learner choice(s) | sit-outs | probes | caller moves | of which at start-up (sit-outs / moves) |")
    P("|---|---|---|--:|--:|--:|--:|")
    for n in ("chalpx-all20", "chalpx-big10"):
        for nz in noises:
            ch, so, pr, hp, ss, sh = {}, 0, 0, 0, 0, 0
            for k, e in B.items():
                if k[1] != model or k[2] != n or k[3] != nz:
                    continue
                for m in re.finditer(r"chalpx summary: .*graphs gen=(\d+) batch=(\d+) gen-choice=(\S+) checks=(\d+) sitouts=(\d+) probes=(\d+) hops=(\d+)(?: seed-sits=(\d+) seed-hops=(\d+))?", e["err"]):
                    if int(m.group(1)) > 0:
                        ch[m.group(3)] = ch.get(m.group(3), 0) + 1
                    so += int(m.group(5)); pr += int(m.group(6)); hp += int(m.group(7))
                    ss += int(m.group(8) or 0); sh += int(m.group(9) or 0)
            if ch or so or hp:
                P(f"| {n} | {nz} | {', '.join(f'{a} x{b}' for a, b in sorted(ch.items()))} | {so} | {pr} | {hp} | {ss} / {sh} |")
    P("")

    # learning cost: first repetition vs the rest
    s1, sr = [], []
    for k, e in B.items():
        if k[1] == model and k[2] == "chalpx-all20" and k[3] == "quiet" and len(e.get("tg_s", [])) >= 2:
            s1.append(e["tg_s"][0]); sr += e["tg_s"][1:]
    if s1:
        P(f"Learning cost (CHALPX 20, quiet, generation): first repetition {f1(med(s1))} tok/s, later repetitions {f1(med(sr))} tok/s.\n")

# ---------------------------------------------------------------- the server neighbour
srv = sorted(glob.glob(os.path.join(raw, "*.server.jsonl")))
if srv:
    P("## The llama-server neighbour (Azure trace replay): its own speed\n")
    P("| run | requests | median latency (s) | median generation tok/s | relative speed vs solo |")
    P("|---|--:|--:|--:|--:|")
    def load(f):
        r = [json.loads(l) for l in open(f) if l.strip()]
        r = [x for x in r if x.get("ok")]
        return r
    solo = [f for f in srv if "solo-server" in f]
    solo_lat = med([x["latency"] for x in load(solo[0])]) if solo else float("nan")
    rows = {}
    for f in srv:
        b = os.path.basename(f).replace(".jsonl.server.jsonl", "").replace(".server.jsonl", "")
        r = load(f)
        if not r:
            continue
        m = re.match(r"(small|large)-(small|large)-(.+)-server-p(\d+)$", b)
        name = f"{m.group(2)} {m.group(3)}" if m else b
        rows.setdefault(name, []).append(r)
    for name, rs in sorted(rows.items()):
        allr = [x for r in rs for x in r]
        lat = med([x["latency"] for x in allr]); tps = med([x.get("gen_tps") for x in allr])
        P(f"| {name} | {len(allr)} | {lat:.2f} | {f1(tps)} | {f2(solo_lat / lat) if lat == lat else '-'} |")
    P("\nRelative speed = solo median latency / median latency during the run (1.00x = not slowed down). "
      f"Source: {load(srv[0])[0].get('source', '?') if load(srv[0]) else '?'}.\n")

print("\n".join(out))
