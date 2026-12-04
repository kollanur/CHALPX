#!/usr/bin/env python3
# Copyright (c) 2026 Bharath Kollanur
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

"""analyze_step4.py <results/llm4-...>: summary.md for the LLM + LULESH co-run (standard library only)."""
import glob, hashlib, json, math, os, re, statistics as st, sys

R = sys.argv[1]
raw = os.path.join(R, "raw")


def pct(v, p):
    v = sorted(v)
    if not v:
        return float("nan")
    k = (len(v) - 1) * p
    a, b = int(math.floor(k)), int(math.ceil(k))
    return v[a] + (v[b] - v[a]) * (k - a)


def f(x, d=2, suf=""):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}{suf}"


def llm(model, case):
    p = os.path.join(raw, f"{model}-{case}.jsonl")
    if not os.path.exists(p):
        return None
    reqs, win = [], None
    for l in open(p):
        try:
            d = json.loads(l)
        except ValueError:
            continue
        if d.get("window"):
            win = d
        elif d.get("ok"):
            reqs.append(d)
    if not reqs:
        return {"n": 0, "win": win}
    lat = [d["latency"] for d in reqs]
    return {"n": len(reqs), "win": win, "lat": st.median(lat), "p95": pct(lat, 0.95),
            "ttft": st.median(d["ttft"] for d in reqs), "tpot": st.median(d["tpot"] for d in reqs),
            "dropped": (win or {}).get("dropped", 0),
            "cores": sorted(set(d.get("cores", "") for d in reqs))}


def steps(model, case):
    p = os.path.join(raw, f"{model}-{case}.steps")
    if not os.path.exists(p):
        return []
    return [float(l) for l in open(p) if l.strip() and not l.startswith("#")]


def rate_in(ts, t0=None, t1=None):
    if t0 is None:
        return (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 1 else float("nan")
    n = sum(1 for t in ts if t0 <= t <= t1)
    return n / (t1 - t0) if t1 > t0 else float("nan")


out = []
P = out.append
info = open(os.path.join(R, "info.txt")).read() if os.path.exists(os.path.join(R, "info.txt")) else ""
P(f"# LLM Step 4: an LLM beside LULESH on the GB10 ({os.path.basename(R.rstrip('/'))})\n")
P("```\n" + info.strip() + "\n```\n")

ids = sorted(glob.glob(os.path.join(raw, "identity-*.txt")))
if ids:
    P("## Same tokens? (greedy, 64 tokens, fixed prompt)\n")
    P("| model | ggml thread pool | HPX tasks, lease big | HPX tasks, lease all | identical |")
    P("|---|---|---|---|---|")
    for m in ("small", "large"):
        h = {}
        for k in ("pool", "hpx-big", "hpx-all"):
            p = os.path.join(raw, f"identity-{m}-{k}.txt")
            h[k] = hashlib.md5(open(p, "rb").read()).hexdigest()[:10] if os.path.exists(p) and os.path.getsize(p) else None
        if any(h.values()):
            same = h["pool"] is not None and h["pool"] == h["hpx-big"] == h["hpx-all"]
            P(f"| {m} | {h['pool']} | {h['hpx-big']} | {h['hpx-all']} | {'**yes**' if same else 'NO'} |")
    P("")

NAMES = {
    "2p-shared": "2 processes: OpenMP LULESH (20) + llama.cpp (20)",
    "2p-shared-dyn": "2 processes: the same, OpenMP dynamic",
    "2p-nice": "2 processes: the same, LULESH at nice 19",
    "2p-split": "2 processes: LULESH on 10 LITTLE, llama.cpp on 10 big",
    "2p-chalpx": "2 processes: CHALPX LULESH (20) + CHALPX llama.cpp (20)",
    "1p-big": "1 process: lend big cores per request",
    "1p-little": "1 process: lend LITTLE cores per request",
    "1p-all": "1 process: lend all cores per request",
    "1p-auto": "1 process: lend the learned set",
}
for model, label in (("small", "Llama 3.2 1B Q4_K_M"), ("large", "Llama 3.1 8B Q4_K_M")):
    ref = llm(model, "llm-all") or {}
    refb = llm(model, "llm-big") or {}
    sim_ts = {k: steps(model, k) or steps("small", k) for k in ("sim-chalpx", "sim-omp")}
    sim_ref = {k: rate_in(v) if v else float("nan") for k, v in sim_ts.items()}
    best_sim = max([x for x in sim_ref.values() if not math.isnan(x)] or [float("nan")])
    cases = [c for c in NAMES if os.path.exists(os.path.join(raw, f"{model}-{c}.jsonl"))]
    if not cases and not ref:
        continue
    P(f"## {label}\n")
    P("Alone (the 1.00x references):\n")
    P("| run | requests | median latency (s) | p95 (s) | median TTFT (s) | ms/token | LULESH steps/s |")
    P("|---|--:|--:|--:|--:|--:|--:|")
    for k, d in (("llm-all (llama.cpp pinned, 20 cores)", ref), ("llm-big (10 big cores)", refb)):
        if d.get("n"):
            P(f"| {k} | {d['n']} | {f(d['lat'],3)} | {f(d['p95'],3)} | {f(d['ttft'],3)} | {f(d['tpot']*1e3)} | |")
    for k in ("sim-chalpx", "sim-omp"):
        if sim_ts[k]:
            P(f"| {k} (LULESH s={os.environ.get('LULESH_S', '48')}, alone) | | | | | | {f(sim_ref[k])} |")
    P("")
    P("Both at once (LULESH steps/s counted only while the LLM is serving its trace window):\n")
    P("| case | requests (dropped) | median latency (s) | p95 (s) | ms/token | **LLM speed** | LULESH steps/s | **LULESH speed** | **sum** | cores lent |")
    P("|---|--:|--:|--:|--:|--:|--:|--:|--:|---|")
    for c in cases:
        d = llm(model, c)
        if not d or not d.get("n"):
            P(f"| {NAMES[c]} | 0 | - | - | - | - | - | - | - | |")
            continue
        w = d["win"] or {}
        ts = steps(model, c)
        sr = rate_in(ts, w.get("t0"), w.get("t1")) if ts and w else float("nan")
        ls = ref.get("lat", float("nan")) / d["lat"] if ref.get("lat") else float("nan")
        ss = sr / best_sim if best_sim == best_sim else float("nan")
        cores = ",".join(x for x in d["cores"] if x)
        if c.startswith("2p"):
            cores = "-"
        P(f"| {NAMES[c]} | {d['n']} ({d['dropped']}) | {f(d['lat'],3)} | {f(d['p95'],3)} | {f(d['tpot']*1e3)} | **{f(ls, 2, 'x')}** | {f(sr)} | **{f(ss, 2, 'x')}** | **{f(ls + ss)}** | {cores} |")
    P("")
    P("LLM speed = median latency alone (llm-all) / median latency here (latency = arrival to last token, queueing included). "
      "LULESH speed = steps/s here / the better of CHALPX and OpenMP alone. Sum: 2.00 = neither slowed down; "
      "1.00 = like running one after the other.\n")
    for c in cases:
        p = os.path.join(raw, f"{model}-{c}.sim.txt")
        if c == "1p-auto" and os.path.exists(p):
            for l in open(p):
                if "lease auto" in l:
                    P("    " + l.strip())
            P("")

# ---- diagnostics and the rate sweep
diag = {k: steps("small", k) for k in ("sim-chalpx", "sim-omp", "sim-hold-big", "sim-omp-little")}
if any(diag.values()):
    P("## Diagnostics: LULESH on part of the node, no LLM (60 s each)\n")
    P("| run | steps/s | vs the better of CHALPX and OpenMP on 20 cores |")
    P("|---|--:|--:|")
    rr = {k: rate_in(v) if v else float("nan") for k, v in diag.items()}
    b20 = max([rr[k] for k in ("sim-chalpx", "sim-omp") if not math.isnan(rr[k])] or [float("nan")])
    what = {"sim-chalpx": "CHALPX, 20 cores", "sim-omp": "OpenMP (AID static), 20 threads",
            "sim-hold-big": "CHALPX, big cores lent the whole run (LITTLE + the caller's core)",
            "sim-omp-little": "OpenMP, 10 LITTLE threads alone"}
    for k in what:
        if diag[k]:
            P(f"| {what[k]} | {f(rr[k])} | {f(rr[k] / b20, 2, 'x')} |")
    P("")
    P("If CHALPX with big lent is well below OpenMP on LITTLE, LULESH's loss during requests "
      "(76 vs 97 steps/s) is CHALPX's own cost on a reduced core set, not the LLM's interference.\n")

keys = sorted({os.path.basename(x)[:-len("-llm-all.jsonl")] for x in glob.glob(os.path.join(raw, "*@*-llm-all.jsonl"))
               if "#" not in os.path.basename(x)},
              key=lambda k: float(k.split("@")[1]))
if keys:
    sims = {k: steps("small", k) for k in ("sim-chalpx", "sim-omp")}
    sref = max([rate_in(v) for v in sims.values() if v] or [float("nan")])
    P("## Rate sweep: Llama 3.2 1B beside LULESH, by request rate\n")
    P(f"LULESH reference: {f(sref)} steps/s (the better of CHALPX and OpenMP alone, part diag). "
      "LLM reference: llm-all at the same rate. Each cell: LLM speed + LULESH speed = **sum**.\n")
    sc = ["2p-split", "2p-nice", "1p-big", "1p-little", "1p-all", "1p-auto"]
    present = [c for c in sc if any(os.path.exists(os.path.join(raw, f"{k}-{c}.jsonl")) for k in keys)]
    P("| req/s | LLM busy | " + " | ".join(present) + " |")
    P("|--:|--:|" + "--:|" * len(present))
    for k in keys:
        ref = llm(k, "llm-all") or {}
        w = (ref.get("win") or {})
        busy = float("nan")
        p = os.path.join(raw, f"{k}-llm-all.jsonl")
        if ref.get("n") and w.get("t1") and w.get("t0"):
            tot = sum(json.loads(l).get("latency", 0) - json.loads(l).get("queue", 0) for l in open(p)
                      if l.strip().startswith("{") and json.loads(l).get("ok"))
            busy = tot / (w["t1"] - w["t0"])
        cells = []
        for c in present:
            d = llm(k, c)
            if not d or not d.get("n") or not ref.get("lat"):
                cells.append("-")
                continue
            ww = d["win"] or {}
            ts = steps(k, c)
            sr = rate_in(ts, ww.get("t0"), ww.get("t1")) if ts and ww else float("nan")
            ls = ref["lat"] / d["lat"]
            ss = sr / sref if sref == sref else float("nan")
            cells.append(f"{f(ls)} + {f(ss)} = **{f(ls + ss)}**")
        P(f"| {k.split('@')[1]} | {f(busy)} | " + " | ".join(cells) + " |")
    P("")
    P("LLM busy = time spent serving requests alone (llm-all) / the trace window: how much of the time a "
      "static split leaves the big cores to an LLM that has nothing to do is 1 - busy.\n")
    for k in keys:
        pth = os.path.join(raw, f"{k}-1p-auto.sim.txt")
        if os.path.exists(pth):
            for l in open(pth):
                if "lease auto" in l:
                    P(f"    {k}: " + l.strip())
    P("")

# ---- the repeated sweep (part final)
fk = sorted({os.path.basename(x)[:-len("-llm-all.jsonl")] for x in glob.glob(os.path.join(raw, "*@*#*-llm-all.jsonl"))})
if fk:
    sims = {k: steps("small", k) for k in ("sim-chalpx", "sim-omp")}
    sref = max([rate_in(v) for v in sims.values() if v] or [float("nan")])
    rates = sorted({k.split("@")[1].split("#")[0] for k in fk}, key=float)
    fc = ["2p-split", "2p-split-chalpx", "1p-auto", "1p-auto-nomem", "1p-big"]
    fc = [c for c in fc if glob.glob(os.path.join(raw, f"*#*-{c}.jsonl"))]
    nrep = len({k.split("#")[1] for k in fk})
    P(f"## Final: Llama 3.2 1B beside LULESH, {nrep} repeats\n")
    P("Each cell: **median sum** [min-max] over the repeats, then median LLM speed + LULESH speed. "
      f"LULESH reference {f(sref)} steps/s; LLM reference llm-all of the same repeat and rate.\n")
    P("| req/s | LLM busy | " + " | ".join(fc) + " |")
    P("|--:|--:|" + "--:|" * len(fc))
    for r in rates:
        ks = [k for k in fk if k.split("@")[1].split("#")[0] == r]
        busys, cells = [], []
        for k in ks:
            ref = llm(k, "llm-all") or {}
            w = ref.get("win") or {}
            p = os.path.join(raw, f"{k}-llm-all.jsonl")
            if ref.get("n") and w.get("t1"):
                tot = 0.0
                for l in open(p):
                    try:
                        d = json.loads(l)
                    except ValueError:
                        continue
                    if d.get("ok"):
                        tot += d.get("latency", 0) - d.get("queue", 0)
                busys.append(tot / (w["t1"] - w["t0"]))
        for c in fc:
            S, Ls, Ss = [], [], []
            for k in ks:
                ref = llm(k, "llm-all") or {}
                d = llm(k, c)
                if not d or not d.get("n") or not ref.get("lat"):
                    continue
                ww = d["win"] or {}
                ts = steps(k, c)
                sr = rate_in(ts, ww.get("t0"), ww.get("t1")) if ts and ww else float("nan")
                ls, ss = ref["lat"] / d["lat"], sr / sref
                if ss == ss:
                    S.append(ls + ss); Ls.append(ls); Ss.append(ss)
            cells.append(f"**{f(st.median(S))}** [{f(min(S))}-{f(max(S))}] {f(st.median(Ls))} + {f(st.median(Ss))}" if S else "-")
        P(f"| {r} | {f(st.median(busys)) if busys else '-'} | " + " | ".join(cells) + " |")
    P("")
    P("2p-split: OpenMP LULESH on the 10 LITTLE cores + llama.cpp on the 10 big. 2p-split-chalpx: CHALPX LULESH "
      "in its own process on the 10 LITTLE cores only + llama.cpp on the 10 big. 1p-auto: one process, "
      "the learned lease with plan memory; 1p-auto-nomem: the same without plan memory (one plan, reset when the lent set changes).\n")
    for k in sorted(fk):
        pth = os.path.join(raw, f"{k}-1p-auto.sim.txt")
        if os.path.exists(pth):
            for l in open(pth):
                if "lease auto after" in l:
                    P(f"    {k}: " + l.strip())
                    break
    P("")

print("\n".join(out))
