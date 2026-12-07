#!/usr/bin/env python3
"""
Build the narrative story page (story.html) from the analysis outputs. No API calls.

Reads
  data/clio/report_data.json                          Clio findings (use types, buyer share)
  data/clio/buyer_deepdive/opportunity_rows.parquet   buyer + implicit-buyer conversations with tiers
  data/clio/buyer_deepdive/deepdive_rows.parquet      reviewer codes (brands named / recommended, needs)
  data/clio/buyer_deepdive/opportunity_data.json      reliability + search-intent checks
  data/clio/buyer_deepdive/software/labels*.jsonl     how software recommendations are presented
Writes data/clio/story_data.json and story.html (from story_template.html).

    .venv/bin/python story_build.py
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from clio_common import run_dir

OUT = run_dir("main")
DD = OUT / "buyer_deepdive"
STYLE = {"recommend_options": "shop", "where_to_buy_or_book": "shop", "compare_options": "choose",
         "reviews_or_legitimacy": "choose", "price_or_cost": "price", "product_details": "about",
         "how_to_use_or_set_up": "use", "troubleshoot_or_fix": "use", "general_need_advice": "advice",
         "efficacy_or_fit": "works", "safety_or_side_effects": "works", "ingredient_or_component": "works",
         "write_to_provider": "write", "refund_cancel_complain": "write", "other": "other"}
STYLE_LABEL = {"shop": "What should I get? Where can I buy it?", "choose": "Which of these is better?",
               "price": "How much does it cost?", "about": "Tell me about this product",
               "use": "How do I use or fix it?", "advice": "Advice on a need",
               "works": "Does it work? Is it safe?", "write": "Help me write to a company",
               "other": "Other"}
STRIP = "The user's overall request for the assistant is to "


def pct(s):
    return round(100 * float(np.mean(s)), 1) if len(s) else None


def load():
    x = pd.read_parquet(DD / "opportunity_rows.parquet")
    x["tier"] = x.tier.fillna("")
    x["moment"] = x.tier == "expected"
    x["qs"] = x.need.map(STYLE).fillna("other")
    x["nb"] = x.assistant_brands.map(len)
    x["nr"] = x.assistant_recommended.map(len)
    return x


def ex(g, k=3, seed=4):
    g = g[g.summary.str.len() < 140]
    return g.sample(min(k, len(g)), random_state=seed).summary.tolist() if len(g) else []


def software(x):
    sw = x[x.v == "software_saas"]
    mom = sw[sw.moment]
    rec = sw[sw.r]
    rc = Counter(b for L in rec.assistant_recommended for b in dict.fromkeys(L))
    S = {"n": len(sw), "user_names": pct(sw.u), "named": pct(sw.a), "moments": len(mom),
         "moment_named": pct(mom.a), "moment_rec": pct(mom.r),
         "median_named_moment": float(mom[mom.a].nb.median()), "median_rec_moment": float(mom[mom.r].nr.median()),
         "single_moment": pct(mom[mom.r].nr == 1), "five_plus_moment": pct(mom[mom.a].nb >= 5),
         "rec_convs": len(rec), "distinct_rec": len(rc),
         "top_rec": [{"k": b, "n": c, "p": round(100 * c / len(rec), 1)} for b, c in rc.most_common(10)],
         "hist": [int(((mom.nb >= lo) & (mom.nb <= hi)).sum()) for lo, hi in
                  ((1, 1), (2, 3), (4, 6), (7, 9), (10, 14), (15, 99))],
         "hist_labels": ["1", "2–3", "4–6", "7–9", "10–14", "15+"],
         "other_median_named_moment": float(x[(x.v != "software_saas") & x.moment & x.a].nb.median())}
    files = sorted((DD / "software").glob("labels*.jsonl"))
    if files:
        L = pd.concat([pd.read_json(f, lines=True, dtype={"conv_id": str}) for f in files])
        S["coded"] = len(L)
        S["format"] = {k: int(c) for k, c in L.format.value_counts().items()}
        S["crowned"] = pct(L.crowned.fillna("").str.len() > 0)
        S["options_median"] = float(L.options_listed.median())
        tags = Counter(t for R in L.reasons for ts in (R or {}).values() for t in set(ts or []))
        nb = sum(len(R or {}) for R in L.reasons)
        S["reasons"] = [{"k": k, "n": c, "p": round(100 * c / max(1, nb), 1)} for k, c in tags.most_common()]
        S["reasons_brands"] = nb
        cons = Counter(t for C in L.user_constraints for t in (C or []) if t != "none")
        S["constraints"] = {k: int(c) for k, c in cons.most_common()}
        S["constraint_share"] = pct(L.user_constraints.map(lambda C: bool([t for t in (C or []) if t != "none"])))
        S["caveat"] = pct(L.caveat.fillna(False).astype(bool))
        # crowned brand: is it the user's own constraint fit? keep simple: list crowned names
        S["crowned_names"] = [c for c, _ in Counter(c for c in L.crowned.fillna("") if c).most_common(8)]
    return S


def main():
    R = json.loads((OUT / "report_data.json").read_text())
    O = json.loads((DD / "opportunity_data.json").read_text())
    x = load()
    N = R["N"]
    D = {"N": N, "users": R["users"], "period": R["period"]}
    # 1. how people use AI
    D["use"] = R["use_group"]
    D["buyers"] = {"tagged": R["buyer_n"], "tagged_p": round(100 * R["buyer_n"] / N, 1),
                   "genuine": int((x.source == "tagged").sum()), "implicit": int((x.source == "screened").sum()),
                   "union": len(x), "union_p": round(100 * len(x) / N, 1)}
    D["units"] = [{"qs": r.qs, "v": r.v, "r": bool(r.r), "a": bool(r.a), "m": bool(r.moment), "t": r.summary}
                  for r in x.itertuples()]
    # 2. the brand moment
    m, nm = x[x.moment], x[~x.moment]
    D["moment"] = {"n": len(m), "share": pct(x.moment), "rec": pct(m.r), "named": pct(m.a),
                   "rec_else": pct(nm.r), "named_else": pct(nm.a), "pushed_moment": int(m.user_pushed_for_specifics.sum())
                   if "user_pushed_for_specifics" in m else None}
    styles = []
    for k, g in x.groupby("qs"):
        styles.append({"k": k, "label": STYLE_LABEL[k], "n": len(g), "share": pct(x.qs == k), "named": pct(g.a),
                       "rec": pct(g.r), "moment": pct(g.moment), "examples": ex(g)})
    D["styles"] = sorted(styles, key=lambda r: -r["rec"])
    # 3. industries
    inds = []
    for v, g in x.groupby("v"):
        gm = g[g.moment]
        inds.append({"k": v, "n": len(g), "rec": pct(g.r), "named": pct(g.a), "moment": pct(g.moment),
                     "moment_n": len(gm), "delivered": pct(gm.r), "rec_else": pct(g[~g.moment].r),
                     "user_names": pct(g.u),
                     "styles": {k: round(100 * c / len(g), 1) for k, c in g["qs"].value_counts().items()},
                     "referral": pct(g.no_brand_reason == "professional_referral"),
                     "ex_moment": ex(gm, 2), "ex_other": ex(g[~g.moment], 2)})
    D["industries"] = sorted(inds, key=lambda r: -r["moment"])
    # 4. health
    h = x[x.v == "health_wellness"]
    D["health"] = {"n": len(h), "moments": int(h.moment.sum()), "rec": pct(h.r), "named": pct(h.a),
                   "referral": pct(h.no_brand_reason == "professional_referral"),
                   "referral_n": int((h.no_brand_reason == "professional_referral").sum()),
                   "user_names": pct(h.u),
                   "intro_when_none": pct(h[~h.u].introduced),
                   "units": [{"s": r.qs, "m": bool(r.moment), "r": bool(r.r), "a": bool(r.a),
                              "ref": r.no_brand_reason == "professional_referral", "t": r.summary}
                             for r in h.sort_values(["qs", "r"]).itertuples()]}
    sw_intro = x[(x.v == "software_saas") & ~x.u].introduced
    D["health"]["intro_software"] = pct(sw_intro)
    # 5. software
    D["software"] = software(x)
    # 6. education
    e = x[x.v == "education"]
    er = e[e.r]
    ec = Counter(b for L in er.assistant_recommended for b in dict.fromkeys(L))
    D["education"] = {"n": len(e), "moment": pct(e.moment), "delivered": pct(e[e.moment].r),
                      "top": [{"k": b, "n": c, "p": round(100 * c / max(1, len(er)), 1)} for b, c in ec.most_common(6)],
                      "rec_convs": len(er), "moment_n": int(e.moment.sum()),
                      "missed": int((e.moment & ~e.r).sum()),
                      "missed_institution": int((e.moment & ~e.r & (e.no_brand_reason == "not_brand_entity")).sum()),
                      "institution_share": pct(e[~e.a].no_brand_reason == "not_brand_entity")}
    # 7. comparisons
    c = x[x.qs == "choose"]
    cm = x[(x.need == "compare_options") & x.moment]
    D["compare"] = {"n": len(c), "named": pct(c.a), "rec": pct(c.r), "moment_n": len(cm), "moment_rec": pct(cm.r),
                    "examples": ex(x[x.need == "compare_options"], 3),
                    "by_ind": sorted([{"k": v, "n": len(g), "named": pct(g.a), "rec": pct(g.r)}
                                      for v, g in c.groupby("v") if len(g) >= 5], key=lambda r: -r["n"]),
                    "tech_n": int(c.v.isin(["software_saas", "consumer_electronics"]).sum()),
                    "sw_examples": ex(c[c.v == "software_saas"], 4, seed=2)}
    # validation
    D["validation"] = {"reliability": O.get("reliability"), "serp": O.get("serp")}
    out = OUT / "story_data.json"
    out.write_text(json.dumps(D, ensure_ascii=False, default=str))
    print(f"wrote {out}")
    tmpl = Path(__file__).with_name("story_template.html")
    if tmpl.exists():
        html = tmpl.read_text().replace("/*__DATA__*/null", json.dumps(D, ensure_ascii=False, default=str).replace("</", "<\\/"))
        Path(__file__).with_name("story.html").write_text(html)
        print(f"wrote story.html ({len(html) // 1024} KB)")


if __name__ == "__main__":
    main()
