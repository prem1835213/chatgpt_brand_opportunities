#!/usr/bin/env python3
"""
Clio validation (CLIO_SPEC.md section 11). No Gemini calls.

  --prepare  writes reviewer task files to data/clio[/pilot]/validation/:
               facet_tasks.jsonl     50 random conversations (transcript excerpt + facets)
               coherence_tasks.jsonl 20 random reported base clusters: name + 15 shuffled summaries
                                     (10 members, 5 from the nearest other clusters)
             and runs the stability check (k-means with seeds 1, 2, 3 vs 42 -> adjusted Rand index).
  --score    reads the reviewer answers (facet_answers.jsonl, coherence_answers.jsonl) and writes
             validation.md.

Reviewer answer formats (one JSON object per line):
  facet_answers.jsonl:     {"conv_id": ..., "request_ok": true, "industry_ok": true, "role_ok": false, "note": "..."}
  coherence_answers.jsonl: {"cluster_id": ..., "picked": [1, 4, ...]}   (indexes of the 10 chosen items)

    .venv/bin/python clio_validate.py --run pilot --prepare
    .venv/bin/python clio_validate.py --run pilot --score
"""
from __future__ import annotations

import argparse
import json
import random

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from clio_cluster import kmeans
from clio_common import SEED, load_us, render, run_dir


def prepare(out, n_facet, n_coh):
    vd = out / "validation"
    vd.mkdir(exist_ok=True)
    fac = pd.read_parquet(out / "facets.parquet")
    rnd = random.Random(SEED)
    pick = fac.sample(min(n_facet, len(fac)), random_state=SEED)
    msgs = load_us("main", ["messages_json"]).set_index("conv_id").messages_json
    with (vd / "facet_tasks.jsonl").open("w") as f:
        for r in pick.itertuples():
            f.write(json.dumps({"conv_id": r.conv_id, "transcript": render(msgs[r.conv_id])[:4000],
                                "request": r.request, "industry": r.industry,
                                "commercial_role": r.commercial_role}, ensure_ascii=False) + "\n")

    asg = pd.read_parquet(out / "assignments.parquet").merge(fac[["conv_id", "request"]], on="conv_id")
    priv = pd.read_csv(out / "privacy_audit.csv").set_index("cluster_id")
    names = pd.read_parquet(out / "clusters_level0.parquet").set_index("cluster_id").name
    cents = np.load(out / "centroids_level0.npy")
    ok = [c for c in names.index if c in priv.index and priv.loc[c, "meets_size"]
          and (asg.level0_cluster == c).sum() >= 10]
    key = {}
    with (vd / "coherence_tasks.jsonl").open("w") as f:
        for c in rnd.sample(ok, min(n_coh, len(ok))):
            k = int(c.split("_")[1])
            near = [f"L0_{j}" for j in np.argsort(-(cents @ cents[k])) if j != k][:5]
            mem = asg[asg.level0_cluster == c].sample(10, random_state=SEED).request.tolist()
            non = asg[asg.level0_cluster.isin(near)].sample(5, random_state=SEED).request.tolist()
            items = [(t, True) for t in mem] + [(t, False) for t in non]
            rnd.shuffle(items)
            key[c] = [i for i, (_, m) in enumerate(items) if m]
            f.write(json.dumps({"cluster_id": c, "name": names[c],
                                "items": [t for t, _ in items]}, ensure_ascii=False) + "\n")
    (vd / "coherence_key.json").write_text(json.dumps(key))

    X = np.load(out / "embeddings.npy")
    base = pd.read_parquet(out / "assignments.parquet").level0_cluster.str[3:].astype(int).to_numpy()
    k = len(np.unique(base))
    ari = {s: round(float(adjusted_rand_score(base, kmeans(X, k, s).labels_)), 4) for s in (1, 2, 3)}
    (vd / "stability.json").write_text(json.dumps({"k": k, "ari_vs_seed42": ari}))
    print(f"wrote reviewer tasks to {vd}; stability ARI {ari}")


def score(out, run):
    vd = out / "validation"
    lines = [f"# Clio validation ({run})\n"]
    fa = vd / "facet_answers.jsonl"
    if fa.exists():
        a = pd.DataFrame([json.loads(l) for l in fa.open() if l.strip()])
        lines += ["## 1. Facet accuracy\n", f"{len(a)} conversations checked by a reviewer agent.\n",
                  "| Field | % correct |", "|---|---:|"]
        for col, lab in [("request_ok", "request"), ("industry_ok", "industry"), ("role_ok", "commercial_role")]:
            lines.append(f"| {lab} | {100 * a[col].mean():.0f}% |")
        bad = a[~(a.request_ok & a.industry_ok & a.role_ok)]
        if len(bad):
            lines += ["", "Reviewer notes on errors:", ""] + [f"- `{r.conv_id}`: {r.note}" for r in bad.itertuples()]
        lines.append("")
    ca = vd / "coherence_answers.jsonl"
    if ca.exists():
        key = json.loads((vd / "coherence_key.json").read_text())
        prec = []
        for l in ca.open():
            if l.strip():
                r = json.loads(l)
                picked = set(r["picked"][:10])
                prec.append(len(picked & set(key[r["cluster_id"]])) / max(1, len(picked)))
        lines += ["## 2. Cluster coherence\n",
                  f"{len(prec)} base clusters; reviewer picked the 10 members out of 15 (5 from nearby clusters). "
                  f"Mean precision **{100 * np.mean(prec):.0f}%** (chance = 67%).\n"]
    st = vd / "stability.json"
    if st.exists():
        s = json.loads(st.read_text())
        lines += ["## 3. Stability\n", f"k-means (k={s['k']}) rerun with other seeds; adjusted Rand index vs seed 42: "
                  + ", ".join(f"seed {k}: {v}" for k, v in s["ari_vs_seed42"].items()) + "\n"]
    lines += ["## 4. Commercial cross-check\n",
              "Not available: no Jev or codebook labels exist for these conversations (codebook reset 2026-12-05).\n"]
    (out / "validation.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="pilot", choices=["pilot", "main"])
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="facet sample size (default 50)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    out = run_dir(a.run)
    if a.dry_run:
        print(f"would use {out}")
        return
    if a.prepare:
        prepare(out, a.limit or 50, 20)
    if a.score:
        score(out, a.run)


if __name__ == "__main__":
    main()
