#!/usr/bin/env python3
"""
Clio Phase 7: per-cluster statistics (CLIO_SPEC.md section 9). No API calls.

Writes cluster_stats.csv (one row per cluster at every level) and commercial_landscape.csv
(clusters ranked by buyer and by seller-marketer conversations, with parents).

    .venv/bin/python clio_stats.py --run pilot
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

import pandas as pd

from clio_common import SEED, run_dir
from clio_facets import ASST, FLAGS


def model_family(m: str) -> str:
    m = (m or "").lower()
    if m.startswith("gpt-4o-mini"):
        return "gpt-4o-mini"
    if m.startswith("gpt-4o"):
        return "gpt-4o"
    if m.startswith("gpt-4.1-mini"):
        return "gpt-4.1-mini"
    if m.startswith("gpt-3.5"):
        return "gpt-3.5"
    if m.startswith("gpt-4"):
        return "gpt-4"
    return "other"


def load(out):
    fac = pd.read_parquet(out / "facets.parquet")
    asg = pd.read_parquet(out / "assignments.parquet")
    df = asg.merge(fac, on="conv_id")
    df["model_family"] = df.chat_model.map(model_family)
    df["bu"] = df.brands_user.map(json.loads)
    df["ba"] = df.brands_assistant.map(json.loads)
    df["br"] = df.brands_recommended.map(json.loads)
    tree = json.loads((out / "hierarchy.json").read_text())
    return df, tree


def stats_for(g: pd.DataFrame, total: int) -> dict:
    vc = g.user_id.value_counts()
    role = g.commercial_role.value_counts(normalize=True)
    ind = g.industry.value_counts(normalize=True)
    fam = g.model_family.value_counts(normalize=True)
    bu = Counter(b for L in g.bu for b in dict.fromkeys(L))
    ba = Counter(b for L in g.ba for b in dict.fromkeys(L))
    br = Counter(b for L in g.br for b in dict.fromkeys(L))
    ex = g.sample(min(3, len(g)), random_state=SEED).request.tolist()
    d = {"n_conversations": len(g), "share_of_sample": round(len(g) / total, 5),
         "n_users": len(vc), "top_user_share": round(vc.iloc[0] / len(g), 4),
         "top3_user_share": round(vc.iloc[:3].sum() / len(g), 4),
         "pct_buyer": round(role.get("buyer", 0), 4),
         "pct_seller_marketer": round(role.get("seller_marketer", 0), 4),
         "pct_none": round(role.get("none", 0), 4),
         "pct_with_assistant_brands": round((g.ba.map(len) > 0).mean(), 4),
         "top_brands_assistant": "; ".join(f"{b} ({n})" for b, n in ba.most_common(10)),
         "top_brands_user": "; ".join(f"{b} ({n})" for b, n in bu.most_common(10)),
         "pct_with_recommended_brands": round((g.br.map(len) > 0).mean(), 4),
         "top_brands_recommended": "; ".join(f"{b} ({n})" for b, n in br.most_common(10)),
         "top_topics": "; ".join(f"{t} ({n})" for t, n in g.topic.str.lower().value_counts().head(5).items()),
         "top_product_categories": "; ".join(
             f"{t} ({n})" for t, n in g.product_category[g.product_category != ""].str.lower()
             .value_counts().head(5).items()),
         "mean_turns": round(g.n_turns.mean(), 2)}
    for col, short in [("intent_category", "intent"), ("interaction_mode", "mode")]:
        vc = g[col].value_counts(normalize=True)
        for i in range(3):
            d[f"{short}_{i + 1}"] = vc.index[i] if len(vc) > i else ""
            d[f"{short}_{i + 1}_share"] = round(vc.iloc[i], 4) if len(vc) > i else None
    for f in FLAGS + ASST:
        d[f"pct_{f}"] = round(g[f].mean(), 4)
    for i in range(3):
        d[f"industry_{i + 1}"] = ind.index[i] if len(ind) > i else ""
        d[f"industry_{i + 1}_share"] = round(ind.iloc[i], 4) if len(ind) > i else None
    for f in ["gpt-4o", "gpt-4o-mini", "gpt-3.5", "gpt-4", "gpt-4.1-mini", "other"]:
        d[f"model_{f}"] = round(fam.get(f, 0), 4)
    for i in range(3):
        d[f"example_{i + 1}"] = ex[i] if len(ex) > i else ""
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="pilot", choices=["pilot", "main"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, help="only the first N clusters per level")
    a = ap.parse_args()
    out = run_dir(a.run)
    df, tree = load(out)
    priv = pd.read_csv(out / "privacy_audit.csv").set_index("cluster_id")
    parent = {c: p["id"] for p in tree["nodes"].values() for c in p["children"]}
    cols = [c for c in df.columns if c.startswith("level") and c.endswith("_cluster")]
    print(f"{len(df)} conversations, levels {cols}")
    if a.dry_run:
        return
    rows = []
    for col in cols:
        groups = list(df.groupby(col))
        if a.limit:
            groups = groups[:a.limit]
        for cid, g in groups:
            n = tree["nodes"][cid]
            p = priv.loc[cid] if cid in priv.index else None
            rows.append({"level": n["level"], "cluster_id": cid, "parent_id": parent.get(cid, "root"),
                         "name": n["name"], "description": n["description"],
                         **stats_for(g, len(df)),
                         "reported": bool(p["reported"]) if p is not None else None,
                         "privacy_rating": p["privacy_rating"] if p is not None else None,
                         "power_user_flag": bool(p["power_user_flag"]) if p is not None else None})
    st = pd.DataFrame(rows).sort_values(["level", "n_conversations"], ascending=[False, False])
    st.to_csv(out / "cluster_stats.csv", index=False)
    print(f"wrote {out / 'cluster_stats.csv'} ({len(st)} clusters)")

    # Commercial landscape: base clusters ranked by buyer / seller conversations, with parents.
    name = {k: v["name"] for k, v in tree["nodes"].items()}
    l0 = st[st.level == 0].copy()
    l0["n_buyer"] = (l0.pct_buyer * l0.n_conversations).round().astype(int)
    l0["n_seller_marketer"] = (l0.pct_seller_marketer * l0.n_conversations).round().astype(int)
    l0["parent_name"] = l0.parent_id.map(name)
    l0["grandparent_name"] = l0.parent_id.map(lambda p: name.get(parent.get(p, ""), ""))
    keep = ["cluster_id", "name", "parent_name", "grandparent_name", "n_conversations",
            "n_buyer", "pct_buyer", "n_seller_marketer", "pct_seller_marketer", "industry_1",
            "top_brands_assistant", "reported", "power_user_flag"]
    land = pd.concat([
        l0.sort_values("n_buyer", ascending=False).head(25)[keep].assign(ranking="buyer"),
        l0.sort_values("n_seller_marketer", ascending=False).head(25)[keep].assign(ranking="seller_marketer"),
    ])
    land.to_csv(out / "commercial_landscape.csv", index=False)
    print(f"wrote {out / 'commercial_landscape.csv'}")
    top = st[st.level == st.level.max()]
    print(top[["name", "n_conversations", "share_of_sample", "pct_buyer",
               "pct_seller_marketer"]].to_string(index=False))


if __name__ == "__main__":
    main()
