#!/usr/bin/env python3
"""
Clio Phase 3: base clusters with k-means on the request embeddings (CLIO_SPEC.md section 5).

k defaults to round(N / 50). Also prints silhouette (cosine) at 0.5x / 1x / 2x k as a sanity check.

    .venv/bin/python clio_cluster.py --run pilot [--k 20] [--dry-run] [--limit N]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from clio_common import SEED, run_dir


def kmeans(X: np.ndarray, k: int, seed: int = SEED, n_init: int = 10) -> KMeans:
    return KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(X)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="pilot", choices=["pilot", "main"])
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--no-silhouette", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    out = run_dir(a.run)
    X = np.load(out / "embeddings.npy")
    ids = pd.read_parquet(out / "embeddings_ids.parquet").conv_id.to_numpy()
    if a.limit:
        X, ids = X[:a.limit], ids[:a.limit]
    k = a.k or max(2, round(len(X) / 50))
    print(f"N={len(X)}  k={k}")
    if a.dry_run:
        return
    km = kmeans(X, k)
    pd.DataFrame({"conv_id": ids, "level0_cluster": km.labels_}).to_parquet(
        out / "assignments.parquet", index=False)
    np.save(out / "centroids_level0.npy", km.cluster_centers_.astype(np.float32))
    sizes = np.bincount(km.labels_)
    info = {"k": k, "n": len(X), "seed": SEED, "size_min": int(sizes.min()),
            "size_median": float(np.median(sizes)), "size_max": int(sizes.max())}
    if not a.no_silhouette:
        rng = np.random.default_rng(SEED)
        sub = rng.choice(len(X), min(len(X), 10_000), replace=False)
        sil = {}
        for mult in (0.5, 1, 2):
            kk = max(2, round(k * mult))
            if kk >= len(X):
                continue
            # comparison k values use 3 restarts (sanity check only, per spec)
            lab = km.labels_ if kk == k else kmeans(X, kk, n_init=3).labels_
            sil[str(kk)] = round(float(silhouette_score(X[sub], lab[sub], metric="cosine")), 4)
        info["silhouette"] = sil
    (out / "cluster_info.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
