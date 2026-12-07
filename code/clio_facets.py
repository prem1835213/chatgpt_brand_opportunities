#!/usr/bin/env python3
"""
Clio Phase 1: facet extraction, one Gemini call per conversation (CLIO_SPEC.md section 3).

    .venv/bin/python clio_facets.py --run pilot --dry-run
    .venv/bin/python clio_facets.py --run pilot
    .venv/bin/python clio_facets.py --run pilot --review 25     # writes pilot_review.md
    .venv/bin/python clio_facets.py --run main
"""
from __future__ import annotations

import argparse
import json
import random

import pandas as pd

from clio_common import BATCH, SEED, common_args, gen_body, load_us, phash, prompt, render, run_dir, run_jobs

INDUSTRIES = ["consumer_electronics", "software_saas", "automotive", "travel_hospitality",
              "finance_insurance", "health_wellness", "beauty_personal_care", "fashion_apparel",
              "food_beverage", "home_garden", "education", "gaming_entertainment", "real_estate",
              "retail_ecommerce_general", "b2b_services", "other", "none"]
ROLES = ["buyer", "seller_marketer", "none"]
INTENTS = ["learn_understand", "create_content", "work_task", "solve_problem", "decide_or_buy",
           "entertainment_roleplay", "personal_advice_support", "test_ai", "unclear_other"]
MODES = ["directive", "feedback_loop", "task_iteration", "learning", "validation", "none"]
TEXT = ["request", "task", "intent", "topic", "product_category"]
ENUMS = {"intent_category": INTENTS, "industry": INDUSTRIES, "commercial_role": ROLES,
         "interaction_mode": MODES}
FLAGS = ["automated_or_templated", "explicit_content", "user_dissatisfied"]
LISTS = ["brands_user", "brands_assistant", "brands_recommended"]
ASST = ["asst_gives_prices", "asst_compares_options", "asst_single_recommendation",
        "asst_asks_clarifying", "asst_declines_or_hedges", "asst_outdated_caveat"]
ORDER = ["request", "task", "intent", "intent_category", "topic", "product_category", "industry",
         "commercial_role", "interaction_mode", *FLAGS, *LISTS, *ASST]

PROPS = {}
for k in ORDER:
    if k in TEXT:
        PROPS[k] = {"type": "STRING"}
    elif k in ENUMS:
        PROPS[k] = {"type": "STRING", "enum": ENUMS[k]}
    elif k in LISTS:
        PROPS[k] = {"type": "ARRAY", "items": {"type": "STRING"}}
    else:
        PROPS[k] = {"type": "BOOLEAN"}
SCHEMA = {"type": "OBJECT", "properties": PROPS, "required": ORDER, "propertyOrdering": ORDER}
TEMPERATURE = 0.2
# For retrying conversations Gemini blocked: switch off the adjustable safety filters. Not part of the
# prompt hash (it does not change answers for conversations that were not blocked).
SAFETY_OFF = [{"category": c, "threshold": "OFF"} for c in (
    "HARM_CATEGORY_HARASSMENT", "HARM_CATEGORY_HATE_SPEECH", "HARM_CATEGORY_SEXUALLY_EXPLICIT",
    "HARM_CATEGORY_DANGEROUS_CONTENT")]


def main():
    ap = common_args(argparse.ArgumentParser(description=__doc__,
                                             formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--review", type=int, default=0, help="write N random rows to *_review.md")
    ap.add_argument("--safety-off", action="store_true",
                    help="retry pass: adjustable safety filters off (for conversations Gemini blocked)")
    args = ap.parse_args()

    df = load_us(args.run)
    if args.limit:
        df = df.head(args.limit)
    tmpl = prompt("clio_facets")
    # Instructions go in a system instruction (sent once via a context cache); the user turn is the
    # conversation alone.
    ph = phash(tmpl, SCHEMA, TEMPERATURE, args.thinking, "system-instruction")
    texts = {r.conv_id: render(r.messages_json) for r in df.itertuples()}
    jobs = [{"key": cid, "prompt_hash": ph,
             "body": gen_body(t, SCHEMA, TEMPERATURE, args.thinking or None)}
            for cid, t in texts.items()]
    # Random order (seed 42), so a partial run is a fair sample. Order does not affect the cache.
    random.Random(SEED).shuffle(jobs)
    if args.safety_off or BATCH["on"]:
        for j in jobs:
            j["body"]["safetySettings"] = SAFETY_OFF
    res = run_jobs("facets", jobs, args.model, args.rpm, args.workers, args.dry_run,
                   out_tokens_guess=280, system=tmpl)
    if args.dry_run:
        return

    out = run_dir(args.run)
    rows = []
    for r in df.itertuples():
        f = res.get(r.conv_id)
        if f is None or "_blocked" in f:
            continue
        row = {"conv_id": r.conv_id, "user_id": r.user_id, "chat_model": r.model,
               "n_turns": r.n_turns, "timestamp": r.timestamp}
        for k in ORDER:
            v = f.get(k)
            if k in TEXT:
                row[k] = (v or "").strip()
            elif k in LISTS:
                row[k] = json.dumps(v or [], ensure_ascii=False)
            elif k in ENUMS:
                row[k] = v
            else:
                row[k] = bool(v)
        row.update(facet_model=args.model, prompt_hash=ph)
        rows.append(row)
    fac = pd.DataFrame(rows)
    missing = sorted(set(df.conv_id) - set(fac.conv_id))
    reason = {c: (res.get(c) or {}).get("_blocked", "no result") for c in missing}
    pd.DataFrame({"conv_id": missing, "reason": [reason[c] for c in missing]}).to_csv(
        out / "facets_missing.csv", index=False)
    if missing:
        print(f"{len(missing)} conversations have no facets: "
              f"{pd.Series(reason).value_counts().to_dict()} -> facets_missing.csv")
    fac.to_parquet(out / "facets.parquet", index=False)
    print(f"wrote {out / 'facets.parquet'} ({len(fac)} of {len(df)} conversations)")
    print(fac.commercial_role.value_counts(normalize=True).round(3).to_string())
    for k in ["intent_category", "interaction_mode", "industry"]:
        print(fac[k].value_counts().head(9).to_string())
    print(fac[FLAGS + ASST].mean().round(3).to_string())

    if args.review:
        rnd = random.Random(SEED)
        pick = rnd.sample(list(fac.itertuples()), min(args.review, len(fac)))
        lines = [f"# Facet review ({args.run}, {len(pick)} random rows, model {args.model})\n"]
        for i, r in enumerate(pick, 1):
            ex = texts[r.conv_id]
            ex = ex if len(ex) <= 1500 else ex[:1500] + " […]"
            lines += [f"## {i}. `{r.conv_id}` ({r.n_turns} turns)\n",
                      "```text", ex.replace("```", "'''"), "```\n",
                      f"- **request:** {r.request}", f"- **task:** {r.task}",
                      f"- **intent:** {r.intent} · **intent_category:** {r.intent_category}",
                      f"- **topic:** {r.topic} · **product_category:** {r.product_category or '—'}",
                      f"- **industry:** {r.industry} · **role:** {r.commercial_role} · **mode:** {r.interaction_mode}",
                      "- **flags:** " + (", ".join(k for k in FLAGS + ASST if getattr(r, k)) or "—"),
                      f"- **brands_user:** {r.brands_user} · **brands_assistant:** {r.brands_assistant}"
                      f" · **recommended:** {r.brands_recommended}\n"]
        p = out / "facet_review.md"
        p.write_text("\n".join(lines))
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
