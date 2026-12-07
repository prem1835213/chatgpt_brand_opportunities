#!/usr/bin/env python3
"""
Buyer deep dive: aggregate the reviewer codes for all buyer and potential-buyer conversations (no API calls).

Reads data/clio/buyer_deepdive/{union.csv, screen/labels*.jsonl, code/labels*.jsonl} plus the Clio facets, writes
data/clio/buyer_deepdive/deepdive_data.json and, if buyer_deepdive_template.html exists, buyer_deepdive.html.

    .venv/bin/python buyer_deepdive_analyze.py [--print]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from clio_common import run_dir
import clio_report_data as R

D_DIR = run_dir("main") / "buyer_deepdive"
NEEDS = ["recommend_options", "compare_options", "product_details", "efficacy_or_fit", "safety_or_side_effects",
         "ingredient_or_component", "how_to_use_or_set_up", "troubleshoot_or_fix", "price_or_cost",
         "where_to_buy_or_book", "reviews_or_legitimacy", "general_need_advice", "write_to_provider",
         "refund_cancel_complain", "other"]
REASONS = ["not_called_for", "criteria_or_types", "declined_or_hedged", "professional_referral",
           "no_current_or_local_info", "not_brand_entity", "other"]
STAGES = ["explore", "evaluate", "ready_to_buy", "post_purchase", "unclear"]
MIN_V = 25  # verticals with fewer conversations are folded into "other" for per-vertical tables


def pct(s) -> float:
    return round(100 * float(np.mean(s)), 1) if len(s) else 0.0


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return round(100 * (c - h), 1), round(100 * (c + h), 1)


def norm_brands(L):
    return [str(b).strip() for b in (L or []) if str(b).strip()]


def load():
    union = pd.read_csv(D_DIR / "union.csv", dtype={"conv_id": str})
    code = pd.concat([pd.read_json(f, lines=True, dtype={"conv_id": str})
                      for f in sorted((D_DIR / "code").glob("labels*.jsonl"))])
    code = code.drop_duplicates("conv_id")
    # Rows where Gemini's facet saw an assistant brand that the coders did not were re-read in full by a
    # separate reviewer; its brand fields replace the coders' for those rows.
    rc = D_DIR / "code" / "recheck_labels.jsonl"
    if rc.exists():
        fix = pd.read_json(rc, lines=True, dtype={"conv_id": str}).set_index("conv_id")
        code = code.set_index("conv_id")
        for c in ("assistant_brands", "assistant_recommended", "no_brand_reason"):
            code.loc[fix.index, c] = fix[c]
        code = code.reset_index()
    scr = pd.concat([pd.read_json(f, lines=True, dtype={"conv_id": str})
                     for f in sorted((D_DIR / "screen").glob("labels*.jsonl"))])[["conv_id", "label"]]
    df, _ = R.load()
    keep = ["conv_id", "user_id", "chat_model", "fam", "n_turns", "timestamp", "intent_category", "commercial_role",
            "user_dissatisfied", "L1", "L2", "industry"]
    x = union.merge(code, on="conv_id", how="inner").merge(df[keep], on="conv_id", how="left") \
        .merge(scr.rename(columns={"label": "screen"}), on="conv_id", how="left")
    for c in ("user_brands", "assistant_brands", "assistant_recommended"):
        x[c] = x[c].map(norm_brands)
    x["u"] = x.user_brands.map(len) > 0
    x["a"] = x.assistant_brands.map(len) > 0
    x["r"] = x.assistant_recommended.map(len) > 0
    low = lambda L: {b.lower() for b in L}
    x["introduced"] = [bool(low(a) - low(u)) for a, u in zip(x.assistant_brands, x.user_brands)]
    x["invited"] = x.brand_invited == "yes"
    x["white"] = x.invited & ~x.a
    vc = x.vertical.value_counts()
    x["v"] = x.vertical.where(x.vertical.map(vc) >= MIN_V, "other")
    return x, union


def rates(g):
    k, n = int(g.r.sum()), len(g)
    lo, hi = wilson(k, n)
    return {"n": n, "user_names": pct(g.u), "names": pct(g.a), "recommends": pct(g.r), "rec_lo": lo, "rec_hi": hi,
            "introduces": pct(g.introduced), "introduces_when_user_none": pct(g[~g.u].introduced) if (~g.u).any() else None,
            "invited": pct(g.invited), "white": int(g.white.sum()), "white_pct": pct(g.white),
            "pushed": pct(g.user_pushed_for_specifics), "dissat": pct(g.user_dissatisfied.fillna(False))}


def build(x, union):
    D = {"n": len(x), "tagged": int((x.source == "tagged").sum()), "screened": int((x.source == "screened").sum()),
         "screened_direct": int(((x.source == "screened") & (x.screen == "direct")).sum()),
         "overall": rates(x)}
    # 1-4. by vertical
    rows = []
    for v, g in x.groupby("v"):
        r = {"k": v, **rates(g), "tagged": int((g.source == "tagged").sum())}
        r["need"] = {k: round(100 * c / len(g), 1) for k, c in g.need.value_counts().items()}
        r["stage"] = {k: round(100 * c / len(g), 1) for k, c in g.stage.value_counts().items()}
        nb = g[~g.a]
        r["reasons"] = {k: round(100 * c / len(nb), 1) for k, c in nb.no_brand_reason.value_counts().items()} if len(nb) else {}
        r["no_brand_n"] = len(nb)
        br = Counter(b for L in g.assistant_recommended for b in dict.fromkeys(L))
        r["top_recommended"] = [{"k": b, "n": c} for b, c in br.most_common(8)]
        r["top1_share"] = round(100 * br.most_common(1)[0][1] / max(1, int(g.r.sum())), 1) if br else None
        r["examples_no_brand"] = g[g.white].summary.head(4).tolist()
        rows.append(r)
    D["vertical"] = sorted(rows, key=lambda r: -r["n"])

    # 5. need mix vs. brand rate, and a shift-share decomposition per vertical
    need_rate = x.groupby("need").r.mean()
    D["need"] = [{"k": k, **rates(g)} for k, g in x.groupby("need")]
    D["need"].sort(key=lambda r: -r["n"])
    base = x.r.mean()
    dec = []
    for v, g in x.groupby("v"):
        expected = float(g.need.map(need_rate).mean())   # rate if this vertical behaved like average, given its needs
        actual = float(g.r.mean())
        dec.append({"k": v, "n": len(g), "actual": round(100 * actual, 1), "expected_from_needs": round(100 * expected, 1),
                    "mix_effect": round(100 * (expected - base), 1), "within_effect": round(100 * (actual - expected), 1)})
    D["decomp"] = sorted(dec, key=lambda r: r["actual"])
    D["base_rec"] = round(100 * base, 1)

    # 6. other cuts
    for col in ("stage", "ask_specificity", "brand_invited", "answer_form", "fam"):
        D[f"by_{col}"] = [{"k": k, **rates(g)} for k, g in x.groupby(col) if len(g) >= 15]
    nb = x[~x.a]
    D["reasons"] = [{"k": k, "n": int(c), "p": round(100 * c / len(nb), 1)} for k, c in nb.no_brand_reason.value_counts().items()]
    D["no_brand_form"] = [{"k": k, "n": int(c), "p": round(100 * c / len(nb), 1)} for k, c in nb.answer_form.value_counts().items()]
    D["white_by_need"] = [{"k": k, "n": int(g.white.sum()), "of": len(g)} for k, g in x[x.invited].groupby("need")]
    inv = x[x.invited]
    D["invited_by_brand"] = {"with": rates(inv[inv.a]), "without": rates(inv[~inv.a])}
    # model effect within invited conversations, holding vertical mix roughly constant (descriptive)
    D["model_invited"] = [{"k": k, **rates(g)} for k, g in inv.groupby("fam") if len(g) >= 25]

    # Low- vs high-recommendation industries: what users ask and how
    order = sorted(D["vertical"], key=lambda r: r["recommends"])
    low = [r["k"] for r in order if r["k"] != "other"][:3]
    high = [r["k"] for r in order if r["k"] != "other"][-4:]
    D["low"], D["high"] = low, high
    grp = x.v.map({**{v: "low" for v in low}, **{v: "high" for v in high}})
    comp = {}
    for col in ("need", "ask_specificity", "brand_invited"):
        ct = pd.crosstab(grp, x[col], normalize="index") * 100
        comp[col] = {g: {k: round(float(v), 1) for k, v in row.items()} for g, row in ct.iterrows()}
    nbx = x[~x.a]
    ct = pd.crosstab(grp[~x.a], nbx.no_brand_reason, normalize="index") * 100
    comp["reason"] = {g: {k: round(float(v), 1) for k, v in row.items()} for g, row in ct.iterrows()}
    comp["n"] = {g: int((grp == g).sum()) for g in ("low", "high")}
    # within "recommend_options", how often are brands recommended in each group
    ro = x[x.need == "recommend_options"]
    comp["rec_when_asked"] = {g: rates(ro[grp[ro.index] == g]) for g in ("low", "high")}
    D["compare"] = comp
    for r in D["vertical"]:
        g = x[x.v == r["k"]]
        r["spec"] = {k: round(100 * c / len(g), 1) for k, c in g.ask_specificity.value_counts().items()}
    ex = {}
    for v in low:
        g = x[(x.v == v) & ~x.a]
        ex[v] = g.sample(min(6, len(g)), random_state=3)[["need", "summary", "no_brand_reason"]].to_dict("records")
    D["examples"] = ex
    # need x industry: share of each industry's conversations, and brand rates per cell
    nv = []
    for (nd, v), g in x.groupby(["need", "v"]):
        nv.append({"need": nd, "v": v, "n": len(g), "share": round(100 * len(g) / int((x.v == v).sum()), 1),
                   "names": pct(g.a), "recommends": pct(g.r)})
    D["need_x_vertical"] = nv
    D["drill"] = drill(x)
    D["rec_examples"] ={v: x[(x.v == v) & x.r].sample(min(3, int((x[x.v == v].r).sum())), random_state=3)
                         [["summary", "assistant_recommended"]].to_dict("records") for v in low}
    return D


DRILL_NEEDS = ["general_need_advice", "price_or_cost", "safety_or_side_effects"]


def drill(x):
    """Sub-type breakdown for advice / price / safety conversations, from drill/labels*.jsonl."""
    files = sorted((D_DIR / "drill").glob("labels*.jsonl"))
    if not files:
        return None
    L = pd.concat([pd.read_json(f, lines=True, dtype={"conv_id": str}) for f in files]).drop_duplicates("conv_id")
    y = x[x.need.isin(DRILL_NEEDS)].merge(L, on="conv_id", how="inner")
    y["opp"] = y.brand_opportunity.isin(["clear", "possible"])
    y["opp_clear"] = y.brand_opportunity == "clear"
    out = {"n": len(y)}
    for nd in DRILL_NEEDS:
        g = y[y.need == nd]
        rows = []
        for st, h in g.groupby("subtype"):
            r = {"k": st, **rates(h), "opp": pct(h.opp), "opp_clear": pct(h.opp_clear),
                 "missed": int((h.opp & ~h.r).sum()),
                 "product_kinds": [k for k, _ in Counter(p for p in h[h.opp].product_kind if p).most_common(6)],
                 "why": h[~h.r].why_no_specific_brand.head(3).tolist(),
                 "examples": h.summary.head(3).tolist(),
                 "verticals": {k: int(c) for k, c in h.v.value_counts().head(3).items()}}
            if nd == "price_or_cost":
                for c in ("gave_figures", "pointed_to_sellers", "said_check_current"):
                    r[c] = pct(h[c].fillna(False).astype(bool))
            if nd == "safety_or_side_effects":
                for c in ("gave_safer_alternative", "referred_to_professional"):
                    r[c] = pct(h[c].fillna(False).astype(bool))
            rows.append(r)
        out[nd] = {"total": {**rates(g), "opp": pct(g.opp), "opp_clear": pct(g.opp_clear),
                             "missed": int((g.opp & ~g.r).sum())},
                   "subtypes": sorted(rows, key=lambda r: -r["n"])}
        if nd == "price_or_cost":
            out[nd]["total"].update({c: pct(g[c].fillna(False).astype(bool))
                                     for c in ("gave_figures", "pointed_to_sellers", "said_check_current")})
        if nd == "safety_or_side_effects":
            out[nd]["total"].update({c: pct(g[c].fillna(False).astype(bool))
                                     for c in ("gave_safer_alternative", "referred_to_professional")})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--print", action="store_true")
    a = ap.parse_args()
    x, union = load()
    D = build(x, union)
    out = D_DIR / "deepdive_data.json"
    out.write_text(json.dumps(D, ensure_ascii=False, default=str))
    x.to_parquet(D_DIR / "deepdive_rows.parquet")
    print(f"wrote {out} ({D['n']} conversations)")
    tmpl = Path(__file__).with_name("buyer_deepdive_template.html")
    if tmpl.exists():
        html = tmpl.read_text().replace("/*__DATA__*/null", json.dumps(D, ensure_ascii=False, default=str).replace("</", "<\\/"))
        dest = Path(__file__).with_name("buyer_deepdive.html")
        dest.write_text(html)
        print(f"wrote {dest}")
    if a.print:
        print(json.dumps(D, indent=1, default=str)[:20000])


if __name__ == "__main__":
    main()
