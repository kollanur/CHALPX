#!/usr/bin/env python3
# Copyright (c) 2026 Bharath Kollanur
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

"""analyze.py <results folder>: a results folder in tables (Markdown).
Standard library only. The scripts call it at the end; it can be run again
on the unpacked folder."""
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
                r["_file"] = f
                out.append(r)
    return out


def gmean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float("nan")


def table(head, body):
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for b in body:
        print("| " + " | ".join(b) + " |")
    print()


def f2(x, d=2):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def steady(rs):
    """(program, mode) -> median ms/step over every repeat of every process"""
    by = {}
    for r in rs:
        by.setdefault((r["what"], r["mode"]), []).append(float(r["ms_per_step"]))
    return {k: st.median(v) for k, v in by.items()}


def fresh(rs):
    """(program, mode) -> median whole-run seconds (learning included)"""
    by = {}
    for r in rs:
        if r.get("rep") == "0" and float(r.get("run_s", 0) or 0) > 0:
            by.setdefault((r["what"], r["mode"]), []).append(float(r["run_s"]))
    return {k: st.median(v) for k, v in by.items()}


def learned(pattern):
    """parse 'learned <prog> <mode>:' blocks in the logs:
    (prog, mode) -> {'sets': [...], 'relearns': n, 'callstat': {loop: (calls, wall, maxb, meanb, steals)}}"""
    out = {}
    for f in sorted(glob.glob(os.path.join(D, pattern), recursive=True)):
        cur = None
        for line in open(f, errors="replace"):
            m = re.match(r"\s*learned (\S+) (\S+):", line)
            if m:
                cur = out.setdefault((m.group(1), m.group(2)), {"sets": [], "steal": [], "relearns": 0, "callstat": {}})
                continue
            if cur is None:
                continue
            if not line.startswith("    "):
                cur = None
                continue
            g = re.search(r"group (\S+): (both classes|big only|LITTLE only)", line)
            if g:
                cur["sets"].append(g.group(2).split()[0])
                cur["steal"].append(("steal" if "steal in class" in line else "stick") +
                                    ((" " + re.search(r"versions (big v\d+ LITTLE v\d+)", line).group(1))
                                     if "versions big" in line else ""))
                rl = re.search(r"(\d+) relearns", line)
                if rl:
                    cur["relearns"] += int(rl.group(1))
            pr = re.search(r"preempt: (.*)", line)
            if pr:
                cur["preempt"] = pr.group(1).strip()
            c = re.search(r"callstat (\S+) calls (\d+) wall_us (\S+) maxbusy_us (\S+) meanbusy_us (\S+) steals (\S+)", line)
            if c:
                cur["callstat"][c.group(1)] = tuple(float(c.group(i)) for i in range(2, 7))
    return out


print(f"# CHALPX results: {os.path.basename(os.path.abspath(D))}\n")
env = os.path.join(D, "env.txt")
if os.path.exists(env):
    print("```\n" + "".join(open(env).readlines()[:3]) + "```\n")

# ---------------------------------------------------------------- 1, 2
for part, title in (("poly", "PolyBench"), ("npb", "NAS"), ("app", "LULESH")):
    H = rows(f"{part}/rep*/programs-*.csv")
    if not H:
        continue
    B = rows(f"{part}/base/omp-*.csv") + rows(f"{part}/base/tbb-*.csv")
    s, fr = steady(H), fresh(H)
    sb, fb = steady(B), fresh(B)
    progs = sorted({k[0] for k in s})
    ORDER = ("sticky", "quick", "l10", "l10-tail", "l10-class", "l10b", "l10b-nopre", "l10b-trial", "l10b-cv", "l10c", "l10c-cv", "l10c-nopre", "l10d", "l10d-cv", "l10d-nopre", "l10e", "l10e-cv", "l10e-nopre", "chalpx", "chalpx-nohop", "chalpx-nopre", "chalpx-nosteal", "chalpx-norq", "hpx-seq20",
             "l10b-loop", "set-big", "set-little", "set-both")
    modes = [m for m in ORDER if any((p, m) == k for p in progs for k in s)]
    main = "chalpx" if any(k[1] == "chalpx" for k in s) else "l10e" if any(k[1] == "l10e" for k in s) else "l10d" if any(k[1] == "l10d" for k in s) else "l10c" if any(k[1] == "l10c" for k in s) else "l10b" if any(k[1] == "l10b" for k in s) else "l10"
    print(f"## {title}: steady ms/step (speedup vs sticky in brackets)\n")
    body = []
    for p in progs:
        ref = s.get((p, "sticky"))
        line = [p]
        for m in modes:
            v = s.get((p, m))
            line.append("-" if v is None else f"{v:.3f} ({ref / v:.2f})" if ref else f"{v:.3f}")
        bo = min((v for (pp, mm), v in sb.items() if pp == p and "aid" not in mm), default=None)
        ba = min((v for (pp, mm), v in sb.items() if pp == p and "aid" in mm), default=None)
        line.append(f2(bo, 3))
        line.append(f2(ba, 3))
        line.append(f2(min(x for x in (bo, ba) if x) / s[(p, main)]) if (bo or ba) and (p, main) in s else "-")
        body.append(line)
    table(["program"] + modes + ["best OMP/TBB", "best AID", f"{main} vs best of them"], body)
    gl = []
    for m in modes:
        gl.append(f"{m} {gmean([s[(p, 'sticky')] / s[(p, m)] for p in progs if (p, m) in s and (p, 'sticky') in s]):.3f}")
    best_of = gmean([s[(p, "sticky")] / min(s.get((p, "sticky"), 1e9), s.get((p, "quick"), 1e9)) for p in progs
                     if (p, "sticky") in s])
    if any(k[1] == "sticky" for k in s):
        print("Geomean speedup vs sticky: " + ", ".join(gl) + f"; best-of(sticky, quick) {best_of:.3f}\n")
    if sb:
        for m in modes:
            vs = [min(v for (pp, mm), v in sb.items() if pp == p) / s[(p, m)] for p in progs
                  if (p, m) in s and any(pp == p for pp, _ in sb)]
            if vs:
                print(f"- {m} vs best of OpenMP/AID/TBB per program: geomean {gmean(vs):.3f}, worst {min(vs):.2f}")
        aid = [min(v for (pp, mm), v in sb.items() if pp == p and "aid" in mm) /
               min(v for (pp, mm), v in sb.items() if pp == p and "aid" not in mm) for p in progs
               if any(pp == p and "aid" in mm for pp, mm in sb)]
        if aid:
            print(f"- best AID vs best OpenMP/TBB (time ratio, < 1 = AID faster): geomean {gmean(aid):.3f}")
        print()

    print(f"## {title}: fresh whole run, seconds (learning included)\n")
    body = []
    for p in progs:
        line = [p] + [f2(fr.get((p, m)), 3) for m in modes]
        line.append(f2(min((v for (pp, mm), v in fb.items() if pp == p), default=None), 3))
        body.append(line)
    table(["program"] + modes + ["best OMP/TBB"], body)

    # forced core sets: which set is really best, and what the learners chose
    L = learned(f"{part}/rep*.txt")
    if any((p, "set-big") in s for p in progs):
        print(f"## {title}: core set check (forced sets vs what the learner chose)\n")
        body = []
        for p in progs:
            t = {k: s.get((p, f"set-{k}")) for k in ("big", "little", "both")}
            if not all(t.values()):
                continue
            best = min(t, key=t.get)
            ch = {m: "/".join(sorted(set(L.get((p, m), {}).get("sets", [])))) or "-" for m in ("sticky", main)}
            l10 = s.get((p, main))
            body.append([p] + [f"{t[k]:.3f}" for k in ("big", "little", "both")] +
                        [best, ch["sticky"], ch[main], f2(l10 / t[best] if l10 else None)])
        table(["program", "big", "LITTLE", "both", "best set", "sticky chose", f"{main} chose", f"{main} / best set"], body)
    if any(m == main for (_, m) in L):
        print(f"## {title}: what {main} chose per group (stick or steal, core set)\n")
        body = []
        for p in progs:
            v = L.get((p, main))
            if not v:
                continue
            body.append([p, ", ".join(f"{a}/{b}" for a, b in zip(v["sets"], v["steal"])), v.get("preempt", "-")])
        table(["program", "groups (set/stick-or-steal)", "preempt"], body)

    # where a call's time goes
    if L:
        print(f"## {title}: where a loop call's time goes ({main}, last process)\n")
        print("dispatch = (wall - slowest core's busy) / wall: what one dispatch per step and neighbour sync can")
        print("win at most; imbalance = (slowest - mean busy) / wall: what better splitting can win at most.\n")
        body = []
        for (p, m), v in sorted(L.items()):
            if m != main:
                continue
            for loop, (calls, wall, mx, mean, steals) in sorted(v["callstat"].items()):
                if wall <= 0:
                    continue
                body.append([p, loop, f"{calls:.0f}", f"{wall:.1f}", f"{100 * (wall - mx) / wall:.0f}%",
                             f"{100 * (mx - mean) / wall:.0f}%", f"{steals:.1f}"])
        table(["program", "loop", "calls", "wall us", "dispatch", "imbalance", "steals/call"], body)
        rl = [(p, m, v["relearns"]) for (p, m), v in sorted(L.items()) if v["relearns"] and m.startswith(("l10", "sticky"))]
        if rl:
            print("Relearns in the steady part: " + ", ".join(f"{p} {m} {n}" for p, m, n in rl) + "\n")

# ---------------------------------------------------------------- per-loop times
def looptimes(pattern):
    """(prog, mode) -> {loop: mean us} from omp_bench / tbb_bench logs (CHALPX_LOOP_TIMES=1)"""
    out, cur = {}, None
    for f in sorted(glob.glob(os.path.join(D, pattern))):
        for line in open(f, errors="replace"):
            m = re.match(r"\s+((?:npb|pb)-\S+)\s+((?:omp|tbb)-\S+)\s+[\d.]+", line)
            if m:
                cur = out.setdefault((m.group(1), m.group(2)), {})
                continue
            t = re.match(r"\s+looptime (\S+) calls (\d+) mean_us (\S+)", line)
            if t and cur is not None:
                cur[t.group(1)] = float(t.group(3))
    return out
for part in ("npb", "poly", "app"):
    LT = looptimes(f"{part}/omp.txt") ; LT.update(looptimes(f"{part}/tbb.txt"))
    LH = learned(f"{part}/rep*.txt")
    if not LT:
        continue
    progs = sorted({p for p, _ in LT})
    print(f"## {part}: mean time per loop call, us (CHALPX from callstat, OpenMP/TBB from CHALPX_LOOP_TIMES)\n")
    for p in progs:
        hm = [m for m in ("sticky", "l10b", "l10c", "l10d", "l10e", "chalpx", "chalpx-nopre", "chalpx-nosteal") if (p, m) in LH]
        om = sorted(m for (pp, m) in LT if pp == p)
        loops = sorted({l for m in om for l in LT[(p, m)]})
        body = []
        for l in loops:
            row = [l]
            for m in hm:
                c = LH[(p, m)]["callstat"].get(l)
                row.append(f2(c[1] if c else None, 1))
            for m in om:
                row.append(f2(LT[(p, m)].get(l), 1))
            body.append(row)
        print(f"### {p}\n")
        table(["loop"] + hm + om, body)


# ---------------------------------------------------------------- 2b process-to-process spread
for part, title in (("poly", "PolyBench"), ("npb", "NAS"), ("app", "LULESH")):
    H = rows(f"{part}/rep*/programs-*.csv")
    per = {}
    for r in H:
        rep = re.search(r"/rep(\d+)/", r["_file"])
        per.setdefault((r["what"], r["mode"]), {}).setdefault(rep.group(1) if rep else "?", []).append(float(r["ms_per_step"]))
    if not per or max(len(v) for v in per.values()) < 3:
        continue
    modes = sorted({k[1] for k in per})
    progs = sorted({k[0] for k in per})
    print(f"## {title}: process-to-process spread (median ms/step of each process; max/min)\n")
    body = []
    for pr in progs:
        line = [pr]
        for m in modes:
            v = per.get((pr, m))
            if not v:
                line.append("-")
                continue
            meds = [st.median(x) for x in v.values()]
            line.append(f"{st.median(meds):.3f} ({max(meds) / min(meds):.2f})")
        body.append(line)
    table(["program"] + [f"{m} (spread)" for m in modes], body)
    # paired: per process, mode vs l10b in the same process (removes process luck)
    ref = "chalpx" if any(k[1] == "chalpx" for k in per) else "l10b"
    if any(k[1] == ref for k in per):
        print(f"Paired with {ref} in the same process (geomean over programs of the median per-process ratio; < 1 = faster):\n")
        out = []
        for m in modes:
            if m == ref:
                continue
            rs = []
            for pr in progs:
                a, b = per.get((pr, m)), per.get((pr, ref))
                if not a or not b:
                    continue
                ratios = [st.median(a[k]) / st.median(b[k]) for k in a if k in b]
                if ratios:
                    rs.append(st.median(ratios))
            if rs:
                out.append(f"{m} {gmean(rs):.3f}")
        print("- " + ", ".join(out) + "\n")


# ---------------------------------------------------------------- 2c headline: chalpx vs the best baseline, 95% CI
import random
random.seed(1)
def per_proc(rs):
    d = {}
    for r in rs:
        rep = re.search(r"rep(\d+)", os.path.basename(os.path.dirname(r["_file"])) + "/" + os.path.basename(r["_file"]))
        d.setdefault((r["what"], r["mode"]), {}).setdefault(r["_file"], []).append(float(r["ms_per_step"]))
    return {k: [st.median(x) for x in v.values()] for k, v in d.items()}
for part, title in (("poly", "PolyBench"), ("npb", "NAS"), ("app", "LULESH")):
    H = per_proc(rows(f"{part}/rep*/programs-*.csv"))
    B = per_proc(rows(f"{part}/base/*.csv"))
    if not any(k[1] == "chalpx" for k in H) or not B:
        continue
    progs = sorted({k[0] for k in H if k[1] == "chalpx"})
    print(f"## {title}: chalpx vs the best baseline per program, median over processes, 95% bootstrap CI\n")
    body, logs = [], []
    for pr in progs:
        h = H[(pr, "chalpx")]
        cands = {m: v for (pp, m), v in B.items() if pp == pr}
        if pr in [k[0] for k in H if k[1] == "hpx-seq20"]:
            cands["hpx-seq20"] = H[(pr, "hpx-seq20")]
        if not cands:
            continue
        bm = min(cands, key=lambda m: st.median(cands[m]))
        b = cands[bm]
        boot = sorted(st.median(random.choices(b, k=len(b))) / st.median(random.choices(h, k=len(h))) for _ in range(2000))
        r = st.median(b) / st.median(h)
        logs.append((h, b))
        body.append([pr, f"{st.median(h):.3f}", bm, f"{st.median(b):.3f}", f"{r:.3f}", f"[{boot[50]:.3f}, {boot[1949]:.3f}]",
                     str(len(h)) + "/" + str(len(b))])
    table(["program", "chalpx ms", "best baseline", "its ms", "speedup", "95% CI", "processes"], body)
    gs = []
    for _ in range(2000):
        gs.append(gmean([st.median(random.choices(b, k=len(b))) / st.median(random.choices(h, k=len(h))) for h, b in logs]))
    gs.sort()
    print(f"Geomean speedup {gmean([st.median(b) / st.median(h) for h, b in logs]):.3f}, 95% CI [{gs[50]:.3f}, {gs[1949]:.3f}]\n")

# ---------------------------------------------------------------- 3 noisy
base_s = {}
for part in ("poly", "npb", "app"):
    base_s.update(steady(rows(f"{part}/rep*/programs-*.csv")))
    base_s.update(steady(rows(f"{part}/base/*.csv")))
_noisy = sorted({os.path.basename(os.path.dirname(f))[3:] for f in glob.glob(os.path.join(D, "noisy/cpu*/*.csv"))},
                key=lambda c: (c == "caller", c.count("+"), c))
for c in _noisy:
    N = steady(rows(f"noisy/cpu{c}/*.csv"))
    if not N:
        continue
    kind = {"12": "LITTLE", "17": "big", "12+17": "one LITTLE and one big",
            "caller": "the core of each mode's caller"}.get(c, "one busy core" if "+" not in c else "busy cores on both sockets")
    print(f"## A neighbour on cpu {c} ({kind}) for the whole run: ms/step, slowdown vs the quiet run\n" if c != "caller" else
          "## A neighbour on the caller's own core (each mode: the core its main thread is on when it starts): "
          "ms/step, slowdown vs the quiet run\n")
    progs = sorted({k[0] for k in N})
    modes = sorted({k[1] for k in N}, key=lambda m: (not m.startswith(("l10", "sticky")), m))
    body = []
    for p in progs:
        line = [p]
        for m in modes:
            v, q = N.get((p, m)), base_s.get((p, m))
            line.append("-" if v is None else f"{v:.3f} ({v / q:.2f}x)" if q else f"{v:.3f}")
        body.append(line)
    table(["program"] + modes, body)
    g = []
    for m in modes:
        xs = [N[(p, m)] / base_s[(p, m)] for p in progs if (p, m) in N and (p, m) in base_s]
        if xs:
            g.append(f"{m} {gmean(xs):.2f}x")
    print("Geomean slowdown: " + ", ".join(g) + "\n")
    Ln = learned(f"noisy/cpu{c}-*.txt")
    pl = [f"{p} {m}: {v['preempt']}" for (p, m), v in sorted(Ln.items()) if v.get("preempt")]
    if pl:
        print("Preemption awareness: " + "; ".join(pl) + "\n")

# ---------------------------------------------------------------- 4 drift
q, l = fresh(rows("drift/quiet/*.csv")), fresh(rows("drift/late/*.csv"))
if q or l:
    print("## A neighbour arrives a few seconds into a run: whole-run seconds (learning included)\n")
    body = []
    for k in sorted(set(q) | set(l)):
        a, b = q.get(k), l.get(k)
        body.append([k[0], k[1], f2(a, 3), f2(b, 3), f2(b / a if a and b else None)])
    table(["program", "mode", "quiet", "neighbour arrives", "slowdown"], body)
    ql, ll = steady(rows("drift/quiet/*.csv")), steady(rows("drift/late/*.csv"))
    if ll:
        print("Steady state with the neighbour present (ms/step, slowdown vs quiet):\n")
        table(["program", "mode", "quiet", "neighbour", "slowdown"],
              [[k[0], k[1], f2(ql.get(k), 3), f2(ll[k], 3), f2(ll[k] / ql[k] if ql.get(k) else None)] for k in sorted(ll)])
    Ld = learned("drift/late-*.txt")
    rl = [f"{p} {m}: {v['relearns']} relearns" + (f", preempt {v['preempt']}" if v.get("preempt") else "")
          for (p, m), v in sorted(Ld.items())]
    if rl:
        print("Steady part with the neighbour present:\n\n" + "\n".join("- " + x for x in rl) + "\n")

# ---------------------------------------------------------------- 5 variants
vf = os.path.join(D, "variants.csv")
if os.path.exists(vf):
    V = {}
    with open(vf) as fh:
        for line in fh:
            p = line.strip().split(",")
            if len(p) == 5 and p[0] in ("gemm", "jacobi"):
                V[(p[0], p[1], p[2])] = float(p[4])
    print("## Code versions: ms per call on one core (unroll x prefetch distance)\n")
    body = []
    for k in ("gemm", "jacobi"):
        for c in ("big", "little"):
            vs = {n: t for (kk, n, cc), t in V.items() if kk == k and cc == c}
            if not vs:
                continue
            b = min(vs, key=vs.get)
            body.append([k, c, f"{vs.get('default', float('nan')):.3f}", b, f"{vs[b]:.3f}",
                         f2(vs.get("default", float("nan")) / vs[b])])
    table(["kernel", "class", "default ms", "best version", "best ms", "gain"], body)
    for k in ("gemm", "jacobi"):
        bb = {c: min((n for (kk, n, cc) in V if kk == k and cc == c), key=lambda n: V[(k, n, c)], default=None)
              for c in ("big", "little")}
        if all(bb.values()):
            cross = V[(k, bb["big"], "little")] / V[(k, bb["little"], "little")]
            print(f"- {k}: big's best version run on LITTLE is {cross:.2f}x LITTLE's own best "
                  f"({'a per-class version pays' if cross > 1.05 else 'one version serves both'})")
    print()

# ---------------------------------------------------------------- 6 sizes (run-app.sh)
_sizes = sorted({os.path.basename(os.path.dirname(f)) for f in glob.glob(os.path.join(D, "sizes/s*/*.csv"))},
                key=lambda x: int(x[1:]) if x[1:].isdigit() else 0)
if _sizes:
    print("## LULESH at other sizes: ms/step (steady state), CHALPX vs the best other runtime\n")
    body = []
    for sz in _sizes:
        S = steady(rows(f"sizes/{sz}/*.csv"))
        for p in sorted({k[0] for k in S}):
            h = S.get((p, "chalpx"))
            others = {m: v for (pp, m), v in S.items() if pp == p and m != "chalpx"}
            if not h or not others:
                continue
            bm = min(others, key=others.get)
            body.append([sz[1:] + "^3", p, f"{h:.3f}", bm, f"{others[bm]:.3f}", f"{others[bm] / h:.2f}",
                         ", ".join(f"{m} {v:.3f}" for m, v in sorted(others.items()))])
    table(["size", "program", "chalpx ms", "best other", "its ms", "chalpx speedup", "all others (ms)"], body)
