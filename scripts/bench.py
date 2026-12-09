#!/usr/bin/env python3
"""Tiny closed-loop load generator, stdlib only.

    python3 scripts/bench.py --url http://localhost:8080 --concurrency 32 --seconds 10

Each worker keeps one keep-alive connection and sends one sentence per request,
which is the case dynamic batching is built for.
"""
import argparse, http.client, json, random, statistics, threading, time
from urllib.parse import urlparse

SENTENCES = [
    "The quick brown fox jumps over the lazy dog.",
    "Rust gives you memory safety without a garbage collector.",
    "Candle is a minimalist machine learning framework for Rust.",
    "Embedding models map text to dense vectors for semantic search.",
    "How do I reset my password if I no longer have access to my email?",
    "Serverless inference benefits from small binaries and fast cold starts.",
]

def worker(url, deadline, lat, errors, inputs_per_req):
    u = urlparse(url)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=30)
    while time.perf_counter() < deadline:
        body = json.dumps({"input": random.sample(SENTENCES * 4, inputs_per_req)})
        t = time.perf_counter()
        try:
            conn.request("POST", "/v1/embeddings", body, {"Content-Type": "application/json"})
            r = conn.getresponse(); r.read()
            if r.status != 200:
                errors.append(r.status); continue
            lat.append(time.perf_counter() - t)
        except Exception as e:
            errors.append(str(e)); conn.close()
            conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=30)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--inputs-per-request", type=int, default=1)
    a = ap.parse_args()
    lat, errors = [], []
    deadline = time.perf_counter() + a.seconds
    ts = [threading.Thread(target=worker, args=(a.url, deadline, lat, errors, a.inputs_per_request))
          for _ in range(a.concurrency)]
    t0 = time.perf_counter(); [t.start() for t in ts]; [t.join() for t in ts]
    dt = time.perf_counter() - t0
    if not lat:
        print("no successful requests", errors[:5]); return
    q = statistics.quantiles(lat, n=100)
    print(f"concurrency={a.concurrency} requests={len(lat)} errors={len(errors)} "
          f"rps={len(lat)/dt:.0f} embeddings/s={len(lat)*a.inputs_per_request/dt:.0f} "
          f"p50={q[49]*1e3:.1f}ms p95={q[94]*1e3:.1f}ms p99={q[98]*1e3:.1f}ms")

if __name__ == "__main__":
    main()
