#!/usr/bin/env python3
"""
Clio Phases 4-5: name the base clusters, then build the hierarchy (CLIO_SPEC.md sections 6-7).

Phase 4 (G.5): one call per base cluster with up to 50 random member requests and the 50
non-member requests closest to the centroid (contrast). Temperature 1.0.
Phase 5 (G.7), per level: embed child name+description -> k-means into neighbourhoods of ~40
-> propose parent names per neighbourhood (with ~10 nearby outside clusters as context)
-> deduplicate into the target count -> assign each child (options shuffled per call)
-> rename each parent from the children it received; drop empty parents.

    .venv/bin/python clio_hierarchy.py --run pilot --dry-run
    .venv/bin/python clio_hierarchy.py --run main                # levels default: k0 -> /7 ... until <= 12
    .venv/bin/python clio_hierarchy.py --run main --levels 70,10
"""
from __future__ import annotations

import argparse
import json
import random

import numpy as np
import pandas as pd

from clio_cluster import kmeans
from clio_common import SEED, common_args, gen_body, phash, prompt, run_dir, run_jobs
from clio_embed import embed
from clio_facets import SAFETY_OFF

NAME_SCHEMA = {"type": "OBJECT",
               "properties": {"description": {"type": "STRING"}, "name": {"type": "STRING"}},
               "required": ["description", "name"], "propertyOrdering": ["description", "name"]}
PROPOSE_SCHEMA = {"type": "OBJECT",
                  "properties": {"names": {"type": "ARRAY", "items": {"type": "STRING"}}},
                  "required": ["names"]}
DEDUPE_SCHEMA = {"type": "OBJECT", "properties": {"clusters": {"type": "ARRAY", "items": {
    "type": "OBJECT", "properties": {"name": {"type": "STRING"}, "description": {"type": "STRING"}},
    "required": ["name", "description"]}}}, "required": ["clusters"]}
T_CREATIVE, T_ASSIGN = 1.0, 0.2
NEIGHBOURHOOD = 40
RATIO = 7


def clean_name(s: str) -> str:
    return s.strip().strip('"').rstrip(".").strip()


def job(stage, key, text, schema, temp, thinking):
    body = gen_body(text, schema, temp, thinking or None)
    body["safetySettings"] = SAFETY_OFF          # not in the hash: only affects refusals
    return {"key": key, "prompt_hash": phash(text, schema, temp, thinking), "body": body}


def run(stage, jobs, a, out_tokens):
    """run_jobs, then retry refusals once under a new hash. Still-refused results keep '_blocked'."""
    res = run_jobs(stage, jobs, a.model, a.rpm, a.workers, a.dry_run, out_tokens)
    if a.dry_run:
        return res
    blocked = [j for j in jobs if "_blocked" in res.get(j["key"], {})]
    if blocked:
        retry = [dict(j, key=j["key"] + ":retry", prompt_hash=j["prompt_hash"] + "-retry")
                 for j in blocked]
        res2 = run_jobs(stage, retry, a.model, a.rpm, a.workers, False, out_tokens)
        for j in blocked:
            res[j["key"]] = res2.get(j["key"] + ":retry", res[j["key"]])
        still = sum("_blocked" in res[j["key"]] for j in blocked)
        print(f"  [{stage}] {len(blocked)} refused by the safety filter; {still} still refused after retry")
    return res


# ---------------------------------------------------------------- Phase 4

def name_base_clusters(a, out, fac, asg, X):
    tmpl = prompt("clio_name_cluster")
    req = fac.set_index("conv_id").request
    conv = asg.conv_id.to_numpy()
    lab = asg.level0_cluster.to_numpy()
    cents = np.load(out / "centroids_level0.npy")
    rng = random.Random(SEED)
    jobs, sizes = [], {}
    for c in sorted(np.unique(lab)):
        idx = np.where(lab == c)[0]
        sizes[int(c)] = len(idx)
        members = [req[conv[i]] for i in rng.sample(list(idx), min(50, len(idx)))]
        others = np.where(lab != c)[0]
        sim = X[others] @ cents[c]
        near = others[np.argsort(-sim)[:50]]
        contrast = [req[conv[i]] for i in near]
        text = tmpl.format(members="\n".join(f"- {m}" for m in members),
                           contrast="\n".join(f"- {m}" for m in contrast))
        jobs.append(job("name_l0", f"{a.run}:L0:{c}", text, NAME_SCHEMA, T_CREATIVE, a.thinking))
    res = run("name_l0", jobs, a, 250)
    if a.dry_run:
        return None
    topics = pd.read_parquet(out / "facets.parquet", columns=["conv_id", "topic"]).set_index("conv_id").topic
    rows = []
    for c in sorted(sizes):
        r = res[f"{a.run}:L0:{c}"]
        refused = "_blocked" in r
        if refused:   # placeholder from the cluster's most common topics; withheld from the report
            top = topics.reindex(conv[lab == c]).str.lower().value_counts().head(3).index
            r = {"name": "Unnamed cluster (naming refused by model)",
                 "description": "The naming model's safety filter refused to describe this cluster. "
                                "Most common topics: " + "; ".join(top) + "."}
        rows.append({"cluster_id": f"L0_{c}", "level": 0, "name": clean_name(r["name"]),
                     "description": r["description"].strip(), "size": sizes[c],
                     "naming_refused": refused})
    df = pd.DataFrame(rows)
    df.to_parquet(out / "clusters_level0.parquet", index=False)
    print(f"named {len(df)} base clusters")
    return df


# ---------------------------------------------------------------- Phase 5

def fmt(c):
    return f"- {c['name']}: {c['description']}"


def build_level(a, out, level, children: pd.DataFrame, target: int):
    """children: cluster_id, name, description, size. Returns (parents_df, child->parent map)."""
    n = len(children)
    tag = f"{a.run}:L{level}"
    _, E = embed((children.name + ". " + children.description).tolist())
    n_nb = max(1, round(n / NEIGHBOURHOOD))
    nb = kmeans(E, n_nb).labels_ if n_nb > 1 else np.zeros(n, int)
    recs = children.to_dict("records")

    # 1. propose
    tmpl = prompt("clio_propose_parents")
    jobs = []
    for g in range(n_nb):
        inside = np.where(nb == g)[0]
        cen = E[inside].mean(0)
        outside = np.where(nb != g)[0]
        nearby = outside[np.argsort(-(E[outside] @ cen))[:10]] if len(outside) else []
        want = max(2, round(len(inside) * target / n))
        text = tmpl.format(n=want, clusters="\n".join(fmt(recs[i]) for i in inside),
                           nearby="\n".join(fmt(recs[i]) for i in nearby) or "(none)")
        jobs.append(job("propose", f"{tag}:nb{g}", text, PROPOSE_SCHEMA, T_CREATIVE, a.thinking))
    res = run(f"propose_l{level}", jobs, a, 200)
    if a.dry_run:
        print(f"  (dry run) level {level}: {n} children -> {n_nb} neighbourhoods -> {target} parents; "
              f"then 1 dedupe + {n} assign + ~{target} rename calls")
        return None, None
    cands = sorted({clean_name(x) for r in res.values() if "names" in r for x in r["names"] if x.strip()})

    # 2. dedupe
    lo, hi = max(2, round(target * 0.8)), round(target * 1.2) + 1
    text = prompt("clio_dedupe_parents").format(n=target, lo=lo, hi=hi,
                                                candidates="\n".join(f"- {c}" for c in cands))
    r = run(f"dedupe_l{level}", [job("dedupe", f"{tag}:dedupe", text, DEDUPE_SCHEMA,
                                     T_CREATIVE, a.thinking)], a, 1500)[f"{tag}:dedupe"]
    if "_blocked" in r:
        raise SystemExit(f"dedupe at level {level} refused by the safety filter: {r['_blocked']}")
    parents, seen = [], set()
    for p in r["clusters"]:
        nm = clean_name(p["name"])
        if nm and nm.lower() not in seen:
            seen.add(nm.lower())
            parents.append({"name": nm, "description": p["description"].strip()})
    print(f"  level {level}: {len(cands)} candidates -> {len(parents)} parents (target {target})")

    # 3. assign (shuffled options each call; enum forces an exact name)
    tmpl = prompt("clio_assign_parent")
    pnames = [p["name"] for p in parents]
    jobs = []
    for i, c in enumerate(recs):
        order = pnames[:]
        random.Random(f"{SEED}:{level}:{i}").shuffle(order)
        desc = {p["name"]: p["description"] for p in parents}
        text = tmpl.format(child=fmt(c), options="\n".join(f"- {o}: {desc[o]}" for o in order))
        schema = {"type": "OBJECT", "properties": {"parent": {"type": "STRING", "enum": order}},
                  "required": ["parent"]}
        jobs.append(job("assign", f"{tag}:assign:{c['cluster_id']}", text, schema, T_ASSIGN,
                        a.thinking))
    res = run(f"assign_l{level}", jobs, a, 30)
    _, PE = embed([p["name"] + ". " + p["description"] for p in parents])
    child_parent_name = {}
    for i, c in enumerate(recs):
        r = res[f"{tag}:assign:{c['cluster_id']}"]
        # refused -> nearest parent by embedding similarity
        child_parent_name[c["cluster_id"]] = (r["parent"] if "parent" in r
                                              else pnames[int(np.argmax(PE @ E[i]))])

    # 4. rename from actual children; drop empty parents
    tmpl = prompt("clio_rename_parent")
    groups = {}
    for c in recs:
        groups.setdefault(child_parent_name[c["cluster_id"]], []).append(c)
    used = [p for p in pnames if p in groups]
    jobs = []
    for j, pn in enumerate(used):
        kids = sorted(groups[pn], key=lambda c: -c["size"])
        text = tmpl.format(children="\n".join(f"- ({c['size']}) {c['name']}: {c['description']}"
                                              for c in kids))
        jobs.append(job("rename", f"{tag}:rename:{phash([c['cluster_id'] for c in kids])}", text,
                        NAME_SCHEMA, T_CREATIVE, a.thinking))
    res = run(f"rename_l{level}", jobs, a, 250)
    pdesc = {p["name"]: p["description"] for p in parents}
    rows, pid_of = [], {}
    for j, (pn, jb) in enumerate(zip(used, jobs)):
        r = res[jb["key"]]
        if "_blocked" in r:   # keep the deduplicated name
            r = {"name": pn, "description": pdesc[pn]}
        pid = f"L{level}_{j}"
        pid_of[pn] = pid
        rows.append({"cluster_id": pid, "level": level, "name": clean_name(r["name"]),
                     "description": r["description"].strip(), "proposed_name": pn,
                     "size": int(sum(c["size"] for c in groups[pn])),
                     "n_children": len(groups[pn])})
    dropped = len(pnames) - len(used)
    print(f"  level {level}: {len(rows)} parents with children ({dropped} empty dropped)")
    return pd.DataFrame(rows), {cid: pid_of[pn] for cid, pn in child_parent_name.items()}


def default_levels(k0: int) -> list[int]:
    lv, n = [], k0
    while n > 12:
        n = max(2, round(n / RATIO))
        lv.append(n)
    return lv


def main():
    ap = common_args(argparse.ArgumentParser(description=__doc__,
                                             formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--levels", default=None, help="target sizes above level 0, e.g. 70,10")
    a = ap.parse_args()
    out = run_dir(a.run)
    fac = pd.read_parquet(out / "facets.parquet", columns=["conv_id", "request"])
    asg = pd.read_parquet(out / "assignments.parquet")
    X = np.load(out / "embeddings.npy")
    ids = pd.read_parquet(out / "embeddings_ids.parquet").conv_id
    assert (ids.to_numpy() == asg.conv_id.to_numpy()).all(), "assignments/embeddings out of order"

    l0 = name_base_clusters(a, out, fac, asg, X)
    k0 = asg.level0_cluster.nunique()
    levels = [int(x) for x in a.levels.split(",")] if a.levels else default_levels(k0)
    print(f"levels: {k0} -> {' -> '.join(map(str, levels))}")
    if a.dry_run:
        return

    asg = asg[["conv_id", "level0_cluster"]].copy()
    asg["level0_cluster"] = "L0_" + asg.level0_cluster.astype(str)
    nodes = {r.cluster_id: {"id": r.cluster_id, "level": 0, "name": r.name,
                            "description": r.description, "size": int(r.size), "children": []}
             for r in l0.itertuples()}
    children = l0
    for li, target in enumerate(levels, 1):
        if len(children) <= 2:
            break
        parents, cmap = build_level(a, out, li, children[["cluster_id", "name", "description",
                                                          "size"]], target)
        parents.to_parquet(out / f"clusters_level{li}.parquet", index=False)
        asg[f"level{li}_cluster"] = asg[f"level{li - 1}_cluster"].map(cmap)
        for r in parents.itertuples():
            nodes[r.cluster_id] = {"id": r.cluster_id, "level": li, "name": r.name,
                                   "description": r.description, "size": int(r.size),
                                   "children": [c for c, p in cmap.items() if p == r.cluster_id]}
        children = parents
    asg.to_parquet(out / "assignments.parquet", index=False)
    top = list(children.cluster_id)
    tree = {"root": {"id": "root", "level": len(levels) + 1, "name": "All US conversations",
                     "description": "", "size": int(sum(nodes[t]["size"] for t in top)),
                     "children": top},
            "nodes": nodes, "levels": [k0] + levels, "model": a.model}
    (out / "hierarchy.json").write_text(json.dumps(tree, indent=1, ensure_ascii=False))
    print(f"wrote {out / 'hierarchy.json'}; top level:")
    for t in sorted(top, key=lambda t: -nodes[t]["size"]):
        print(f"  {nodes[t]['size']:>6}  {nodes[t]['name']}")


if __name__ == "__main__":
    main()
