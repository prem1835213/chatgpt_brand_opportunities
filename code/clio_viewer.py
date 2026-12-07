#!/usr/bin/env python3
"""
Clio Phase 8: build the self-contained explorer (CLIO_SPEC.md section 10). No API calls.

Inlines the hierarchy, per-conversation facets (request summaries only, never raw transcripts)
and a 2-D layout of the base clusters into clio_viewer_template.html.

    .venv/bin/python clio_viewer.py --run pilot      # -> clio_explorer_pilot.html
    .venv/bin/python clio_viewer.py --run main       # -> clio_explorer.html
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from clio_common import HERE, SEED, run_dir
from clio_facets import ASST, FLAGS, INTENTS, MODES
from clio_stats import load


def layout_2d(cents: np.ndarray) -> np.ndarray:
    """2-D map of base-cluster centroids: UMAP if installed, else t-SNE (cosine)."""
    n = len(cents)
    if n < 4:
        return np.c_[np.linspace(0, 1, n), np.full(n, .5)], "none"
    try:
        import umap  # type: ignore
        xy = umap.UMAP(n_neighbors=min(15, n - 1), metric="cosine", random_state=SEED).fit_transform(cents)
        method = "UMAP"
    except Exception:  # noqa: BLE001
        from sklearn.manifold import TSNE
        xy = TSNE(n_components=2, metric="cosine", init="pca", random_state=SEED,
                  perplexity=max(2, min(30, (n - 1) // 3))).fit_transform(cents)
        method = "t-SNE"
    xy = (xy - xy.min(0)) / np.ptp(xy, 0).clip(1e-9)
    print(f"map layout: {method} on {n} centroids")
    return xy, method


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="pilot", choices=["pilot", "main"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, help="only the first N conversations (smoke test)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    out = run_dir(a.run)
    df, tree = load(out)
    if a.limit:
        df = df.head(a.limit)
    priv = pd.read_csv(out / "privacy_audit.csv").set_index("cluster_id")
    meta_embed = json.loads((out / "embed_meta.json").read_text())
    info = json.loads((out / "cluster_info.json").read_text())
    dest = HERE / (a.out or ("clio_explorer.html" if a.run == "main" else "clio_explorer_pilot.html"))
    print(f"{len(df)} conversations, {len(tree['nodes'])} clusters -> {dest.name}")
    if a.dry_run:
        return

    parent = {c: p["id"] for p in tree["nodes"].values() for c in p["children"]}
    for c in tree["root"]["children"]:
        parent[c] = "root"
    nodes = {}
    for cid, n in tree["nodes"].items():
        p = priv.loc[cid] if cid in priv.index else None
        rating = None if p is None or pd.isna(p["privacy_rating"]) else int(p["privacy_rating"])
        # "reported" = size threshold met, privacy audit >= 3 and the naming was not refused
        meets = bool(p["reported"]) if p is not None else False
        hidden_priv = rating is not None and rating < 3
        nodes[cid] = {"id": cid, "level": n["level"],
                      "name": "Hidden for privacy" if hidden_priv else n["name"],
                      "description": "" if hidden_priv else n["description"],
                      "children": n["children"], "parent": parent.get(cid),
                      "meets_size": meets, "privacy": rating,
                      "power_user": bool(p["power_user_flag"]) if p is not None else False}
    root = dict(tree["root"], parent=None, meets_size=True, privacy=None, power_user=False)
    nodes["root"] = root

    l0_ids = sorted([k for k, v in nodes.items() if v["level"] == 0],
                    key=lambda s: int(s.split("_")[1]))
    l0_pos = {c: i for i, c in enumerate(l0_ids)}
    cents = np.load(out / "centroids_level0.npy")
    xy, method = layout_2d(cents[[int(c.split("_")[1]) for c in l0_ids]])

    roles = ["buyer", "seller_marketer", "none"]
    inds = sorted(df.industry.unique())
    mods = ["gpt-4o", "gpt-4o-mini", "gpt-4.1-mini", "gpt-4", "gpt-3.5", "other"]
    users = {u: i for i, u in enumerate(df.user_id.unique())}
    conv = {
        "id": df.conv_id.tolist(),
        "l0": df.level0_cluster.map(l0_pos).tolist(),
        "role": df.commercial_role.map(roles.index).tolist(),
        "ind": df.industry.map(inds.index).tolist(),
        "mod": df.model_family.map(mods.index).tolist(),
        "turns": df.n_turns.astype(int).tolist(),
        "user": df.user_id.map(users).tolist(),
        "req": df.request.str.replace(r"^The user's overall request for the assistant is to ",
                                      "", regex=True).tolist(),
        "task": df.task.tolist(),
        "bu": df.bu.tolist(), "ba": df.ba.tolist(), "br": df.br.tolist(),
        "intent": df.intent_category.map(INTENTS.index).tolist(),
        "mode": df.interaction_mode.map(MODES.index).tolist(),
        "goal": df.intent.tolist(), "topic": df.topic.tolist(), "pcat": df.product_category.tolist(),
        # bit i set = FLAGS+ASST[i] is true
        "flags": sum(df[f].astype(int) * (1 << i) for i, f in enumerate(FLAGS + ASST)).tolist(),
    }
    data = {
        "meta": {"run": a.run, "n_convs": len(df), "n_users": len(users),
                 "facet_model": df.facet_model.iloc[0], "cluster_model": tree.get("model"),
                 "embed_model": meta_embed["model"], "levels": tree["levels"],
                 "silhouette": info.get("silhouette"), "map_method": method,
                 "min_users": int(priv.min_users.iloc[0]), "min_convs": int(priv.min_convs.iloc[0]),
                 "generated": time.strftime("%Y-%m-%d %H:%M")},
        "nodes": nodes, "l0": l0_ids, "xy": np.round(xy, 4).tolist(),
        "dict": {"roles": roles, "industries": inds, "models": mods, "intents": INTENTS,
                 "modes": MODES, "flags": FLAGS + ASST},
        "conv": conv,
    }
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = (HERE / "clio_viewer_template.html").read_text().replace("/*__DATA__*/null", blob)
    dest.write_text(html)
    print(f"wrote {dest} ({dest.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
