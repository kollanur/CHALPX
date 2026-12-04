#!/usr/bin/env python3
# Copyright (c) 2026 Bharath Kollanur
#
# SPDX-License-Identifier: BSL-1.0
# Distributed under the Boost Software License, Version 1.0. (See accompanying
# file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

"""Replay an LLM request trace against llama-server (the 'real neighbour').

Arrival times come from the Azure LLM inference trace (Patel et al., Splitwise,
ISCA 2024: AzureLLMInferenceTrace_conv.csv, columns TIMESTAMP, ContextTokens,
GeneratedTokens). Inter-arrival gaps are rescaled to a mean rate (--rate, req/s);
prompt and output lengths are taken from the trace and capped (--max-ctx,
--max-gen) so that a small CPU server keeps up. Without a trace file the client
uses a seeded Poisson process with log-normal lengths and says so in its output.
Runs until SIGTERM/SIGINT or --duration; one JSON line per finished request.
Standard library only."""
import argparse, csv, json, math, random, signal, sys, threading, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8090")
ap.add_argument("--trace", default="")
ap.add_argument("--rate", type=float, default=0.5)
ap.add_argument("--max-ctx", type=int, default=256)
ap.add_argument("--max-gen", type=int, default=64)
ap.add_argument("--duration", type=float, default=0)
ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--start", type=int, default=2000, help="first trace row to replay (the first minutes of the trace are sparse)")
a = ap.parse_args()

rng = random.Random(a.seed)
reqs, source = [], "synthetic"
if a.trace:
    try:
        with open(a.trace) as f:
            rows = list(csv.DictReader(f))
        ts = []
        for r in rows:
            t = r.get("TIMESTAMP") or r.get("Timestamp")
            # "2023-11-16 18:15:46.6805900" -> seconds
            hh, mm, ss = t.split(" ")[1].split(":")
            ts.append(int(hh) * 3600 + int(mm) * 60 + float(ss))
        gaps = [max(0.0, ts[i + 1] - ts[i]) for i in range(len(ts) - 1)]
        mean = sum(gaps) / len(gaps)
        for i, r in enumerate(rows[:-1]):
            reqs.append((gaps[i] / mean / a.rate, int(r["ContextTokens"]), int(r["GeneratedTokens"])))
        source = "azure-trace"
    except Exception as e:
        print("trace_client: cannot read trace (%s), using synthetic arrivals" % e, file=sys.stderr)
if not reqs:
    for _ in range(100000):
        reqs.append((rng.expovariate(a.rate), int(rng.lognormvariate(6.0, 1.0)), int(rng.lognormvariate(5.0, 0.8))))

stop = threading.Event()
signal.signal(signal.SIGTERM, lambda *x: stop.set())
signal.signal(signal.SIGINT, lambda *x: stop.set())
out = open(a.out, "a")
lock = threading.Lock()
words = ["the", "a", "of", "and", "to", "in", "is", "it", "that", "for"]

def one(i, ctx, gen):
    n_ctx = max(8, min(ctx, a.max_ctx)); n_gen = max(4, min(gen, a.max_gen))
    prompt = " ".join(words[(i + k) % len(words)] for k in range(n_ctx))
    body = json.dumps({"prompt": prompt, "n_predict": n_gen, "temperature": 0, "cache_prompt": False,
                       "ignore_eos": True}).encode()
    t0 = time.time()
    rec = {"i": i, "t_send": t0, "ctx": n_ctx, "gen": n_gen, "source": source}
    try:
        req = urllib.request.Request(a.url + "/completion", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            d = json.loads(r.read())
        tm = d.get("timings", {})
        rec.update(ok=1, latency=time.time() - t0, prompt_ms=tm.get("prompt_ms"), predicted_ms=tm.get("predicted_ms"),
                   prompt_n=tm.get("prompt_n"), predicted_n=tm.get("predicted_n"),
                   gen_tps=tm.get("predicted_per_second"), prompt_tps=tm.get("prompt_per_second"))
    except Exception as e:
        rec.update(ok=0, latency=time.time() - t0, err=str(e)[:200])
    with lock:
        out.write(json.dumps(rec) + "\n"); out.flush()

t_start = time.time(); i = 0; th = []
base = a.start % len(reqs)
while not stop.is_set():
    gap, ctx, gen = reqs[(base + i) % len(reqs)]
    if stop.wait(gap):
        break
    if a.duration and time.time() - t_start > a.duration:
        break
    t = threading.Thread(target=one, args=(i, ctx, gen), daemon=True); t.start(); th.append(t); i += 1
# let requests in flight finish (bounded), so their records are written
deadline = time.time() + 30
for t in th:
    t.join(timeout=max(0.0, deadline - time.time()))
out.close()
