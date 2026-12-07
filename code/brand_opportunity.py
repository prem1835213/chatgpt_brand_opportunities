#!/usr/bin/env python3
"""
Brand Opportunity Gap: where a brand would help the user but the assistant doesn't recommend one (no API calls).

Inputs: the deep-dive codes (data/clio/buyer_deepdive/deepdive_rows.parquet) and the opportunity ratings
(data/clio/buyer_deepdive/opp/labels*.jsonl: 0-3 from the user's request alone, plus a product category).

Conversation level
  opportunity  0-3 (3 = the brand is the answer, 2 = a product would materially help, 1 = incidental, 0 = none)
  strong       opportunity >= 2
  unmet        strong and the assistant recommended no brand
  invisible    strong and the assistant named no brand at all
Entity level (industry, need, industry x need, Clio topic cluster, product category)
  opportunity rate   strong / n
  fulfilment         recommended / strong  (with a 95% interval)
  visibility         named any brand / strong
  unmet              count of unmet conversations  -> where the volume is
  gap rate           unmet / n                     -> how much of the entity's traffic is unserved

Writes data/clio/buyer_deepdive/opportunity_data.json and, if brand_opportunity_template.html exists,
brand_opportunity.html.

    .venv/bin/python brand_opportunity.py
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering

from clio_common import run_dir

D_DIR = run_dir("main") / "buyer_deepdive"
MIN_N = 8          # smallest entity shown
CAT_DIST = 0.32    # cosine distance for merging category phrases


def wilson(k, n, z=1.96):
    if n == 0:
        return None, None
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return round(100 * (c - h), 1), round(100 * (c + h), 1)


def pct(s):
    return round(100 * float(np.mean(s)), 1) if len(s) else None


def load():
    x = pd.read_parquet(D_DIR / "deepdive_rows.parquet")
    lab = pd.concat([pd.read_json(f, lines=True, dtype={"conv_id": str})
                     for f in sorted((D_DIR / "opp").glob("labels*.jsonl"))]).drop_duplicates("conv_id")
    x = x.merge(lab, on="conv_id", how="inner")
    x["opportunity"] = x.opportunity.astype(int)
    x["strong"] = x.opportunity >= 2
    x["unmet"] = x.strong & ~x.r
    x["invisible"] = x.strong & ~x.a
    x["category"] = x.category.fillna("").str.strip().str.lower()
    return x


def group_categories(x):
    """Merge near-duplicate category phrases ("calorie tracking app" / "calorie counting app")."""
    from clio_embed import embed
    phrases = sorted({c for c in x.category if c})
    _, E = embed(phrases)
    E = np.asarray(E, dtype=np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    lab = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                  distance_threshold=CAT_DIST).fit_predict(E)
    freq = x.category.value_counts()
    name = {}
    idx = {p: i for i, p in enumerate(phrases)}
    for g in set(lab):
        members = [p for p, l in zip(phrases, lab) if l == g]
        # label = the member closest to the frequency-weighted centre, which tends to be the most generic phrase
        w = np.array([freq.get(p, 1) for p in members], dtype=np.float32)
        M = E[[idx[p] for p in members]]
        c = (M * w[:, None]).sum(0)
        name[g] = members[int(np.argmax(M @ c))]
    m = {p: name[l] for p, l in zip(phrases, lab)}
    x["cat_group"] = x.category.map(lambda c: m.get(c, "") if c else "")
    return x


def stats(g):
    s = g[g.strong]
    lo, hi = wilson(int(s.r.sum()), len(s))
    no_brand = s[~s.a]
    return {"n": len(g), "strong": len(s), "opp_rate": pct(g.strong), "mean_opp": round(float(g.opportunity.mean()), 2),
            "fulfil": pct(s.r), "f_lo": lo, "f_hi": hi, "visibility": pct(s.a),
            "named_only": int((s.a & ~s.r).sum()), "unmet": int(s.unmet.sum()), "invisible": int(s.invisible.sum()),
            "gap_rate": pct(g.unmet),
            "reasons": {k: int(c) for k, c in no_brand.no_brand_reason.value_counts().items()},
            "top_brands": [b for b, _ in Counter(b for L in s.assistant_recommended for b in dict.fromkeys(L)).most_common(6)],
            "top_cats": [c for c, _ in Counter(c for c in s.cat_group if c).most_common(4)]}


def entity_table(x, key, label_fn=lambda k: k, min_n=MIN_N):
    rows = []
    for k, g in x.groupby(key):
        if not k or (isinstance(k, tuple) and not all(k)) or len(g) < min_n:
            continue
        rows.append({"k": label_fn(k), **stats(g)})
    return sorted(rows, key=lambda r: -r["unmet"])


def reliability(x):
    """Agreement between the original raters and a blind second rating of 150 conversations (30 per original rater)."""
    from sklearn.metrics import cohen_kappa_score
    d = D_DIR / "opp" / "recheck"
    files = sorted(d.glob("labels*.jsonl"))
    if not files or not (d / "key.json").exists():
        return None
    k = pd.DataFrame(json.loads((d / "key.json").read_text()))
    k["conv_id"] = k.conv_id.astype(str)
    s = pd.concat([pd.read_json(f, lines=True, dtype={"conv_id": str}) for f in files])[["conv_id", "opportunity"]]
    m = k.merge(s.rename(columns={"opportunity": "second"}), on="conv_id").merge(x[["conv_id", "r"]], on="conv_id")
    a, b = m.opportunity.astype(int), m.second.astype(int)
    sa, sb = a >= 2, b >= 2
    per = [{"rater": int(r), "n": len(g), "first_mean": round(float(g.opportunity.mean()), 2),
            "second_mean": round(float(g.second.mean()), 2), "first_strong": pct(g.opportunity >= 2),
            "second_strong": pct(g.second >= 2), "exact": pct(g.opportunity == g.second)} for r, g in m.groupby("rater")]
    return {"n": len(m), "exact": pct(a == b), "within1": pct((a - b).abs() <= 1),
            "kappa_w": round(float(cohen_kappa_score(a, b, weights="quadratic")), 2),
            "strong_agree": pct(sa == sb), "kappa_strong": round(float(cohen_kappa_score(sa, sb)), 2),
            "first_strong": pct(sa), "second_strong": pct(sb),
            "fulfil_first": pct(m[sa].r), "fulfil_second": pct(m[sb].r),
            "unmet_first": int((sa & ~m.r).sum()), "unmet_second": int((sb & ~m.r).sum()),
            "confusion": pd.crosstab(a, b).to_dict(), "per_rater": per}


def serp_check():
    """Blind search-intent check: share of commercial results for queries derived from a tiered sample."""
    d = D_DIR / "serp"
    files = sorted(d.glob("results*.jsonl"))
    if not files:
        return None
    k = pd.read_csv(d / "key.csv", dtype={"conv_id": str})
    r = pd.concat([pd.read_json(f, lines=True, dtype={"id": str}) for f in files]).rename(columns={"id": "conv_id"})
    m = k.merge(r, on="conv_id")
    tot = (m.commercial + m.informational + m.other).clip(lower=1)
    m["share"] = m.commercial / tot
    out = []
    for t in ("expected", "likely", "could", "baseline"):
        g = m[m.tier == t]
        if not len(g):
            continue
        out.append({"k": t, "n": len(g), "share": pct(g.share), "commercial": pct(g.intent == "commercial"),
                    "mixed": pct(g.intent == "mixed"), "informational": pct(g.intent == "informational"),
                    "examples": g[["query", "intent"]].head(4).to_dict("records")})
    rho = float(m[["opportunity", "share"]].corr(method="spearman").iloc[0, 1])
    return {"n": len(m), "tiers": out, "spearman_opp": round(rho, 2)}


def main():
    x = group_categories(load())
    x["v_need"] = list(zip(x.v, x.need))
    # Tier: agreement between the request-only opportunity rating and the transcript coder's "brand invited" judgement.
    x["tier"] = np.select([(x.opportunity == 3) & (x.brand_invited == "yes"),
                           ((x.opportunity == 3) & (x.brand_invited == "partly")) | ((x.opportunity == 2) & (x.brand_invited == "yes")),
                           x.strong], ["expected", "likely", "could"], "")
    by_def = {}
    for name, keep in (("expected", ["expected"]), ("likely", ["expected", "likely"])):
        y = x.copy()
        y["strong"] = y.tier.isin(keep)
        y["unmet"] = y.strong & ~y.r
        y["invisible"] = y.strong & ~y.a
        by_def[name] = {"overall": stats(y), "levels": {
            "industry": entity_table(y, "v"), "need": entity_table(y, "need"),
            "industry_need": entity_table(y, "v_need", lambda k: f"{k[0]}|{k[1]}"),
            "topic_l2": entity_table(y, "L2"), "topic_l1": entity_table(y, "L1"),
            "category": entity_table(y[y.cat_group != ""], "cat_group", min_n=5)}}
    levels = {
        "industry": entity_table(x, "v"),
        "need": entity_table(x, "need"),
        "industry_need": entity_table(x, "v_need", lambda k: f"{k[0]}|{k[1]}"),
        "topic_l2": entity_table(x, "L2"),
        "topic_l1": entity_table(x, "L1"),
        "category": entity_table(x[x.cat_group != ""], "cat_group", min_n=5),
    }
    mem = x[x.cat_group != ""].groupby("cat_group").category.agg(lambda s: [c for c, _ in Counter(s).most_common(5)])
    for r in levels["category"]:
        r["members"] = mem.get(r["k"], [])
    strong = x[x.strong]
    D = {"n": len(x), "overall": stats(x),
         "dist": {int(k): int(c) for k, c in x.opportunity.value_counts().sort_index().items()},
         "levels": levels,
         "by_model": [{"k": k, **stats(g)} for k, g in x.groupby("fam") if g.strong.sum() >= 25],
         "by_stage": [{"k": k, **stats(g)} for k, g in x.groupby("stage") if len(g) >= 15],
         "sensitivity": {t: {"opp": int((x.opportunity >= t).sum()),
                             "fulfil": pct(x[x.opportunity >= t].r),
                             "unmet": int(((x.opportunity >= t) & ~x.r).sum())} for t in (1, 2, 3)},
         "agreement": {"with_invited": pd.crosstab(x.opportunity, x.brand_invited).to_dict()},
         "unmet_reasons": {k: int(c) for k, c in strong[~strong.r].assign(
             why=lambda d: np.where(d.a, "named_not_recommended", d.no_brand_reason)).why.value_counts().items()}}
    D["reliability"] = reliability(x)
    D["by_def"] = by_def
    D["serp"] = serp_check()
    D["tiers"] = [{"k": t, "n": int((x.tier == t).sum()), "fulfil": pct(x[x.tier == t].r), "named": pct(x[x.tier == t].a),
                   "unmet": int(((x.tier == t) & ~x.r).sum()), "pushed": int(x[x.tier == t].user_pushed_for_specifics.sum())}
                  for t in ("expected", "likely", "could")]
    keep = ["conv_id", "v", "need", "stage", "L1", "L2", "cat_group", "category", "opportunity", "tier", "a", "r", "summary",
            "assistant_recommended", "assistant_brands", "no_brand_reason", "fam"]
    rows = x[keep].copy()
    rows["assistant_recommended"] = rows.assistant_recommended.map(lambda L: list(L)[:4])
    rows["assistant_brands"] = rows.assistant_brands.map(lambda L: list(L)[:4])
    D["rows"] = rows.to_dict("records")
    out = D_DIR / "opportunity_data.json"
    out.write_text(json.dumps(D, ensure_ascii=False, default=str))
    x.to_parquet(D_DIR / "opportunity_rows.parquet")
    print(f"wrote {out}: {len(x)} conversations, {int(x.strong.sum())} strong, {int(x.unmet.sum())} unmet")
    tmpl = Path(__file__).with_name("brand_opportunity_template.html")
    if tmpl.exists():
        html = tmpl.read_text().replace("/*__DATA__*/null", json.dumps(D, ensure_ascii=False, default=str).replace("</", "<\\/"))
        Path(__file__).with_name("brand_opportunity.html").write_text(html)
        print("wrote brand_opportunity.html")


if __name__ == "__main__":
    main()
