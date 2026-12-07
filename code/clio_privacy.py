#!/usr/bin/env python3
"""
Clio Phase 6: size threshold, privacy audit, power-user check (CLIO_SPEC.md section 8).

- Reported only if >= --min-users unique users and >= --min-convs conversations (default 5 / 10).
- One LLM call per reported cluster rates name+description 1-5 (temperature 0); < 3 is hidden.
- top_user_share / top3_user_share per cluster; flag when one user > 50%.
Writes privacy_audit.csv.

    .venv/bin/python clio_privacy.py --run pilot --min-users 2 --min-convs 3 [--dry-run]
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from clio_facets import SAFETY_OFF
from clio_common import common_args, gen_body, phash, prompt, run_dir, run_jobs

SCHEMA = {"type": "OBJECT", "properties": {"reason": {"type": "STRING"},
                                           "rating": {"type": "STRING", "enum": ["1", "2", "3", "4", "5"]}},
          "required": ["reason", "rating"], "propertyOrdering": ["reason", "rating"]}
KEEP = 3


def cluster_table(out) -> pd.DataFrame:
    tree = json.loads((out / "hierarchy.json").read_text())
    fac = pd.read_parquet(out / "facets.parquet", columns=["conv_id", "user_id"])
    asg = pd.read_parquet(out / "assignments.parquet").merge(fac, on="conv_id")
    parent = {c: p["id"] for p in tree["nodes"].values() for c in p["children"]}
    rows = []
    for lv_col in [c for c in asg.columns if c.startswith("level")]:
        for cid, g in asg.groupby(lv_col):
            vc = g.user_id.value_counts()
            n = tree["nodes"][cid]
            rows.append({"cluster_id": cid, "level": n["level"], "parent_id": parent.get(cid, "root"),
                         "name": n["name"], "description": n["description"],
                         "n_conversations": len(g), "n_users": len(vc),
                         "top_user_share": round(vc.iloc[0] / len(g), 4),
                         "top3_user_share": round(vc.iloc[:3].sum() / len(g), 4)})
    return pd.DataFrame(rows)


def main():
    ap = common_args(argparse.ArgumentParser(description=__doc__,
                                             formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--min-users", type=int, default=5)
    ap.add_argument("--min-convs", type=int, default=10)
    a = ap.parse_args()
    out = run_dir(a.run)
    df = cluster_table(out)
    df["meets_size"] = (df.n_users >= a.min_users) & (df.n_conversations >= a.min_convs)
    df["power_user_flag"] = df.top_user_share > 0.5
    rep = df[df.meets_size]
    if a.limit:
        rep = rep.head(a.limit)
    tmpl = prompt("clio_privacy_audit")
    jobs = []
    for r in rep.itertuples():
        text = tmpl.format(name=r.name, description=r.description)
        jobs.append({"key": f"{a.run}:{r.cluster_id}", "prompt_hash": phash(text, SCHEMA, 0.0),
                     "body": gen_body(text, SCHEMA, 0.0, a.thinking or None)})
    for j in jobs:
        j["body"]["safetySettings"] = SAFETY_OFF
    res = run_jobs("privacy", jobs, a.model, a.rpm, a.workers, a.dry_run, 120)
    if a.dry_run:
        return
    def get(c, k):
        r = res.get(f"{a.run}:{c}", {})
        return r.get(k) if "_blocked" not in r else None
    df["privacy_rating"] = df.cluster_id.map(lambda c: int(get(c, "rating")) if get(c, "rating") else None)
    df["privacy_reason"] = df.cluster_id.map(
        lambda c: get(c, "reason") or ("audit refused by safety filter" if f"{a.run}:{c}" in res else ""))
    l0 = pd.read_parquet(out / "clusters_level0.parquet")
    refused = set(l0.loc[l0.get("naming_refused", False) == True, "cluster_id"])  # noqa: E712
    df["reported"] = df.meets_size & (df.privacy_rating.fillna(0) >= KEEP) & ~df.cluster_id.isin(refused)
    df["min_users"], df["min_convs"] = a.min_users, a.min_convs
    df.to_csv(out / "privacy_audit.csv", index=False)
    l0 = df[df.level == 0]
    hidden = l0.loc[~l0.meets_size, "n_conversations"].sum()
    print(f"base clusters: {len(l0)}, below size threshold: {(~l0.meets_size).sum()} "
          f"({hidden} conversations grouped as 'Other (small clusters)')")
    print(f"privacy-audited: {len(jobs)}, rated < {KEEP}: {(df.privacy_rating < KEEP).sum()}")
    print(f"power-user flags (one user > 50%): {df.power_user_flag.sum()}")
    print(f"wrote {out / 'privacy_audit.csv'}")


if __name__ == "__main__":
    main()
