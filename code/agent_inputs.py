#!/usr/bin/env python3
"""
Regenerate the input files for every reviewer-agent wave used in the buyer analysis (no API calls).

Each subcommand writes the exact chunk files the agents received (same seeds, same fields). The agent
instructions for each wave are in agents/*.md; the rubrics and codebooks sit next to the chunks.

  neighbours        buyer share among each conversation's 20 nearest neighbours (needs embeddings.npy)
  buyer-review      wave 1: 645 Gemini-tagged buyers, 3 chunks          -> buyer_labels/
  latent-sample     wave 2: stratified sample of untagged + 40 controls -> latent_buyer/
  (screen, code)    waves 3-4: run buyer_deepdive_prep.py --screen / --code
  brand-recheck     wave 5: rows where Gemini saw an assistant brand but coders didn't -> buyer_deepdive/code/
  opportunity       wave 6: 0-3 brand-opportunity rating of 1,533 conversations, 5 chunks -> buyer_deepdive/opp/
  opportunity-recheck wave 7: blind second rating of 150 (30 per first rater)        -> buyer_deepdive/opp/recheck/
  search-check      wave 8: 55 conversations by tier for the web-search check       -> buyer_deepdive/serp/
  software          wave 9: software conversations with a recommendation, 2 chunks  -> buyer_deepdive/software/

    .venv/bin/python agent_inputs.py neighbours
    .venv/bin/python agent_inputs.py buyer-review [--root data/clio]
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from clio_common import load_us, run_dir

STRIP = "The user's overall request for the assistant is to "
STRATA_TAKE = {"A_product_dense": 60, "B_product_sparse": 80, "C_noproduct_dense": 60, "D_noproduct_some": 60,
               "E_noproduct_none": 90}


def write_chunks(rows, folder: Path, n: int, interleave=True, size=None, prefix="chunk"):
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        part = rows[i::n] if interleave else rows[i * size:(i + 1) * size]
        (folder / f"{prefix}{i}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in part) + "\n")
    print(f"wrote {n} chunk(s), {len(rows)} rows -> {folder}")


def clio_df():
    import clio_report_data as R
    df, _ = R.load()
    return df


def neighbours(root: Path):
    """Share of tagged buyers among each conversation's 20 nearest neighbours (cosine, request embeddings)."""
    df = clio_df()
    X = np.load(run_dir("main") / "embeddings.npy").astype(np.float32)
    ids = pd.read_parquet(run_dir("main") / "embeddings_ids.parquet").conv_id.astype(str).tolist()
    pos = {c: i for i, c in enumerate(ids)}
    df = df[df.conv_id.isin(pos)].copy()
    Xd = X[np.array([pos[c] for c in df.conv_id])]
    isb = (df.commercial_role == "buyer").to_numpy()
    K, dens = 20, np.zeros(len(df))
    for s in range(0, len(df), 2000):
        S = Xd[s:s + 2000] @ Xd.T
        for j in range(S.shape[0]):
            S[j, s + j] = -1  # exclude self
        top = np.argpartition(-S, K, axis=1)[:, :K]
        dens[s:s + 2000] = isb[top].mean(1)
    df["bdens"] = dens
    out = root / "latent_buyer" / "neighbour_signal.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df[["conv_id", "bdens"]].to_parquet(out)
    print(f"wrote {out}")


def buyer_review(root: Path):
    df = clio_df()
    b = df[df.commercial_role == "buyer"].sort_values("conv_id")
    rows = [{"conv_id": str(r.conv_id), "request": r.request.replace(STRIP, ""), "task": r.task, "intent": r.intent,
             "industry": r.industry, "product_category": r.product_category} for r in b.itertuples()]
    write_chunks(rows, root / "buyer_labels", 3, interleave=False, size=215)


def latent_sample(root: Path):
    df = clio_df()
    sig = pd.read_parquet(root / "latent_buyer" / "neighbour_signal.parquet")
    df = df.merge(sig[["conv_id", "bdens"]], on="conv_id")
    pc = df.product_category.str.len() > 0

    def stratum(has_pc, d):
        if has_pc:
            return "A_product_dense" if d > 0.1 else "B_product_sparse"
        if d > 0.1:
            return "C_noproduct_dense"
        return "D_noproduct_some" if d > 0 else "E_noproduct_none"

    df["stratum"] = [stratum(p, d) for p, d in zip(pc, df.bdens)]
    pool = df[df.commercial_role == "none"]
    samp = pd.concat([pool[pool.stratum == s].sample(n, random_state=42) for s, n in STRATA_TAKE.items()])
    ctrl = df[df.commercial_role == "buyer"].sample(40, random_state=42).assign(stratum="Z_tagged_buyer")
    allr = pd.concat([samp, ctrl]).sample(frac=1, random_state=7)
    d = root / "latent_buyer"
    d.mkdir(parents=True, exist_ok=True)
    allr[["conv_id", "stratum"]].to_csv(d / "sample_key.csv", index=False)
    (d / "strata_sizes.json").write_text(json.dumps({k: int(v) for k, v in pool.stratum.value_counts().sort_index().items()}))
    rows = [{"conv_id": r.conv_id, "request": r.request.replace(STRIP, ""), "task": r.task, "intent": r.intent,
             "topic": r.topic} for r in allr.itertuples()]
    write_chunks(rows, d, 4)


def brand_recheck(root: Path):
    """Rows where Gemini's facet saw an assistant brand but the transcript coders recorded none."""
    import buyer_deepdive_prep as P
    d = root / "buyer_deepdive" / "code"
    labels = [json.loads(l) for i in range(24) for l in open(d / f"labels{i}.jsonl") if l.strip()]
    X = pd.DataFrame(labels)
    X["conv_id"] = X.conv_id.astype(str)
    df = clio_df()
    X = X.merge(df[["conv_id", "brands_assistant"]], on="conv_id")
    flag = X[(X.brands_assistant.map(len) > 0) & (X.assistant_brands.map(len) == 0)]
    flag[["conv_id"]].to_csv(d / "recheck_ids.csv", index=False)
    P.ASST_CUT, P.TOTAL_CUT = 9000, 20000
    cand = df.set_index("conv_id").brands_assistant
    msgs = load_us("main", ["messages_json"]).set_index("conv_id").messages_json
    rows = [{"conv_id": i, "candidate_names": list(cand[i]), "transcript": P.transcript(msgs[i])} for i in flag.conv_id]
    (d / "recheck.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    print(f"wrote {len(rows)} rows -> {d / 'recheck.jsonl'}")


def opportunity(root: Path):
    x = pd.read_parquet(root / "buyer_deepdive" / "deepdive_rows.parquet")
    f = pd.read_parquet(run_dir("main") / "facets.parquet")[["conv_id", "request"]]
    x = x.merge(f, on="conv_id").sample(frac=1, random_state=21)
    rows = [{"conv_id": r.conv_id, "request": r.request.replace(STRIP, ""), "summary": r.summary, "need": r.need,
             "industry": r.vertical} for r in x.itertuples()]
    write_chunks(rows, root / "buyer_deepdive" / "opp", 5)


def opportunity_recheck(root: Path):
    d = root / "buyer_deepdive" / "opp"
    rows, key = [], []
    random.seed(7)
    for i in range(5):
        ch = [json.loads(l) for l in open(d / f"chunk{i}.jsonl") if l.strip()]
        lab = {str(json.loads(l)["conv_id"]): json.loads(l) for l in open(d / f"labels{i}.jsonl") if l.strip()}
        for r in random.sample(ch, 30):
            rows.append(r)
            key.append({"conv_id": r["conv_id"], "rater": i, "opportunity": lab[str(r["conv_id"])]["opportunity"]})
    random.shuffle(rows)
    out = d / "recheck"
    write_chunks(rows, out, 2)
    (out / "key.json").write_text(json.dumps(key))


def search_check(root: Path):
    x = pd.read_parquet(root / "buyer_deepdive" / "opportunity_rows.parquet")
    x["tier"] = x.tier.fillna("")
    parts = [x[x.tier == t].sample(15, random_state=3) for t in ("expected", "likely", "could")]
    parts.append(x[x.opportunity <= 1].sample(10, random_state=3).assign(tier="baseline"))
    s = pd.concat(parts).sample(frac=1, random_state=9)
    d = root / "buyer_deepdive" / "serp"
    d.mkdir(parents=True, exist_ok=True)
    s[["conv_id", "tier", "opportunity"]].to_csv(d / "key.csv", index=False)
    write_chunks([{"id": r.conv_id, "summary": r.summary} for r in s.itertuples()], d, 3)


def software(root: Path):
    import buyer_deepdive_prep as P
    P.USER_CUT, P.ASST_CUT, P.TOTAL_CUT = 1500, 9000, 16000
    x = pd.read_parquet(root / "buyer_deepdive" / "deepdive_rows.parquet")
    sw = x[(x.v == "software_saas") & x.r].sample(frac=1, random_state=2)
    msgs = load_us("main", ["messages_json"]).set_index("conv_id").messages_json
    rows = [{"conv_id": r.conv_id, "recommended": list(r.assistant_recommended), "transcript": P.transcript(msgs[r.conv_id])}
            for r in sw.itertuples()]
    write_chunks(rows, root / "buyer_deepdive" / "software", 2)


CMDS = {"neighbours": neighbours, "buyer-review": buyer_review, "latent-sample": latent_sample,
        "brand-recheck": brand_recheck, "opportunity": opportunity, "opportunity-recheck": opportunity_recheck,
        "search-check": search_check, "software": software}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=list(CMDS))
    ap.add_argument("--root", default=str(run_dir("main")), help="folder that holds the agent files (default data/clio)")
    a = ap.parse_args()
    CMDS[a.cmd](Path(a.root))


if __name__ == "__main__":
    main()
