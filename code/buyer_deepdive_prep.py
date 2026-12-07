#!/usr/bin/env python3
"""
Buyer deep dive: prepare work files for the reviewer subagents (no API calls).

  --screen   write data/clio/buyer_deepdive/screen/chunk{i}.jsonl: every untagged conversation that has a product
             category or any buyer among its 20 nearest neighbours (summaries only), for the potential-buyer screen.
  --code     after screening, write data/clio/buyer_deepdive/code/chunk{i}.jsonl: full transcripts (user and
             assistant turns) of every tagged buyer judged genuine plus every screened potential buyer.

    .venv/bin/python buyer_deepdive_prep.py --screen
    .venv/bin/python buyer_deepdive_prep.py --code --per-chunk 55
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from clio_common import load_us, run_dir
import clio_report_data as R

OUT = run_dir("main") / "buyer_deepdive"
STRIP = "The user's overall request for the assistant is to "
USER_CUT, ASST_CUT, TOTAL_CUT, USER_TURNS = 1_500, 4_000, 9_000, 4


def transcript(messages_json: str) -> str:
    msgs, blocks, users = json.loads(messages_json), [], 0
    for m in msgs:
        c = (m.get("content") or "").strip()
        if m["role"] == "user":
            users += 1
            if users > USER_TURNS:
                break
            blocks.append("USER: " + (c[:USER_CUT] + " […]" if len(c) > USER_CUT else c))
        elif m["role"] == "assistant" and users:
            blocks.append("ASSISTANT: " + (c[:ASST_CUT] + " […]" if len(c) > ASST_CUT else c))
    t = "\n\n".join(blocks)
    return t[:TOTAL_CUT] + ("\n[…]" if len(t) > TOTAL_CUT else "")


def write_chunks(rows: list[dict], folder, n_chunks: int):
    folder.mkdir(parents=True, exist_ok=True)
    for f in folder.glob("chunk*.jsonl"):
        f.unlink()
    for i in range(n_chunks):
        part = rows[i::n_chunks]
        (folder / f"chunk{i}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in part) + "\n")
    print(f"wrote {n_chunks} chunks ({len(rows)} rows) to {folder}")


def screen(n_chunks: int):
    df, _ = R.load()
    sig = pd.read_parquet(run_dir("main") / "latent_buyer" / "neighbour_signal.parquet")
    df = df.merge(sig[["conv_id", "bdens"]], on="conv_id")
    cand = df[(df.commercial_role == "none") & ((df.product_category.str.len() > 0) | (df.bdens > 0))]
    cand = cand.sample(frac=1, random_state=11)
    rows = [{"conv_id": r.conv_id, "request": r.request.replace(STRIP, ""), "task": r.task, "intent": r.intent,
             "topic": r.topic} for r in cand.itertuples()]
    write_chunks(rows, OUT / "screen", n_chunks)


def code(per_chunk: int):
    df, _ = R.load()
    lab = R.load_buyer_labels()
    genuine = set(lab[lab.is_buyer].conv_id)
    scr = pd.concat([pd.read_json(f, lines=True, dtype={"conv_id": str}) for f in sorted((OUT / "screen").glob("labels*.jsonl"))])
    found = set(scr[scr.label.isin(["direct", "adjacent"])].conv_id)
    ids = sorted(genuine | found)
    msgs = load_us("main", ["messages_json"]).set_index("conv_id").messages_json
    pd.DataFrame({"conv_id": ids, "source": ["tagged" if i in genuine else "screened" for i in ids]}) \
        .to_csv(OUT / "union.csv", index=False)
    rows = [{"conv_id": i, "transcript": transcript(msgs[i])} for i in ids]
    n = -(-len(rows) // per_chunk)
    write_chunks(rows, OUT / "code", n)
    print(f"union: {len(genuine)} tagged buyers judged genuine + {len(found - genuine)} screened = {len(ids)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--screen", action="store_true")
    ap.add_argument("--code", action="store_true")
    ap.add_argument("--chunks", type=int, default=10)
    ap.add_argument("--per-chunk", type=int, default=55)
    a = ap.parse_args()
    if a.screen:
        screen(a.chunks)
    if a.code:
        code(a.per_chunk)


if __name__ == "__main__":
    main()
