#!/usr/bin/env python3
"""Check the server's vectors against the reference sentence-transformers implementation.

    pip install sentence-transformers requests
    cargo run --release &          # serves all-MiniLM-L6-v2 on :8080
    python3 scripts/parity.py --model sentence-transformers/all-MiniLM-L6-v2

Expect cosine similarity > 0.9999 for every sentence with f32 weights.
"""
import argparse
import numpy as np
import requests
from sentence_transformers import SentenceTransformer

SENTENCES = [
    "The quick brown fox jumps over the lazy dog.",
    "Candle is a minimalist ML framework for Rust.",
    "short",
    "A much longer sentence that forces the shorter ones in the same batch to be padded, "
    "which is exactly where pooling bugs like to hide.",
]

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
ap.add_argument("--url", default="http://localhost:8080")
a = ap.parse_args()

ref = SentenceTransformer(a.model, device="cpu").encode(SENTENCES, normalize_embeddings=True)
got = np.array(requests.post(f"{a.url}/embed", json={"inputs": SENTENCES}).json())
cos = (ref * got).sum(1) / (np.linalg.norm(ref, axis=1) * np.linalg.norm(got, axis=1))
for s, c in zip(SENTENCES, cos):
    print(f"{c:.6f}  {s[:60]}")
assert (cos > 0.9999).all(), "mismatch against sentence-transformers"
print("OK: matches sentence-transformers")
