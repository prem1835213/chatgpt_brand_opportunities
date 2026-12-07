#!/usr/bin/env python3
"""
Label WildChat conversations with Typesafe AI's Jev (fixed-label facets only).

Hybrid plan: Jev answers every fixed-label question (commercial?, buyer or
seller, industry, funnel stage per user turn, what each reply contained).
Brand-name extraction and free-text summaries are done separately with Gemini,
because Jev does not generate text.

Two passes:
  1. Conversation pass (every conversation in the input):
       commercial (noul), role (choice), industry (choice)
  2. Turn pass (only conversations with P(commercial) >= --turn-threshold):
       funnel stage of the user message (choice) + reply-content flags (noul)

Jev has a documented first-option bias, so the order of choice options is
shuffled per request (seeded by the item id) and recorded in the output.

Key: TYPESAFE_API_KEY, read from the environment or from .env next to this
script. The key is never printed.

Run:
    .venv/bin/python label_jev.py --dry-run          # show one request, no API call
    .venv/bin/python label_jev.py --limit 200        # pilot
    .venv/bin/python label_jev.py                    # full eda_sample (5,000)

Outputs (in --out, default data/labels):
    jev_conv_raw.jsonl / jev_turn_raw.jsonl   raw answers, used to resume
    jev_conv_labels.parquet / jev_turn_labels.parquet   flat tables
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

API_URL = "https://api.typesafe.ai/v1/systemone"
PRICE_PER_M_INPUT = 0.042  # USD per million input tokens; output is free
HERE = Path(__file__).resolve().parent

# Keep each request well under the default 32k-tokens-per-question limit.
MAX_STATE_CHARS = 60_000
MAX_MSG_CHARS = 6_000

# --------------------------------------------------------------------------- #
# Question definitions
# --------------------------------------------------------------------------- #
# Guided by the TypeSafe skill: one judgment per question, decisions in code,
# a separate Noul for the "nothing fits" case instead of a catch-all option.
# commercial = max(buying, selling); role and stage are derived in code
# (see derive_conv / derive_turn) from these atomic answers.

BUYING = {
    "type": "noul",
    "instructions": "Is the user in `conversation` choosing, comparing or researching a specific kind of product, service, store or vendor to buy or use?",
    "criteria": {
        "true": "The user asks which laptop, bank, hotel, app or brand to pick, how options compare, or where to buy something.",
        "false": "The user wants general knowledge, homework help, code, a story, a translation or life advice, and no purchase choice is being made. A brand mentioned only in passing, such as asking how to export a file in Excel, does not count.",
    },
}

SELLING = {
    "type": "noul",
    "instructions": "Is the user in `conversation` selling or promoting a product, service or brand?",
    "criteria": {
        "true": "The user asks for ad copy, a product listing or description, a sales email, a marketing plan or brand strategy for something being sold.",
        "false": "The user writes about products without selling them, such as a school essay about a company or a personal review for a friend.",
    },
}

BUYER_TYPE_OPTIONS = {
    "personal_or_household": "The user is choosing something for themselves, their family or their home.",
    "company_or_organisation": "The user is choosing products, software, vendors or services for a business, team, school or other organisation.",
}

# Derived in code; listed here so the hand-check sheet uses the same names.
ROLE_OPTIONS = {
    "consumer_buyer": "buying for self or household",
    "business_buyer": "buying for a company or organisation",
    "seller_marketer": "selling or promoting",
    "neither": "not commercial",
}

INDUSTRY_OPTIONS = {
    "consumer_electronics": "Phones, laptops, TVs, headphones, cameras, smart-home devices.",
    "software_apps": "Consumer apps, SaaS, developer tools, AI tools, online services.",
    "automotive": "Cars, motorbikes, EVs, car parts, car insurance as a car purchase decision.",
    "fashion_apparel": "Clothing, shoes, bags, accessories.",
    "beauty_personal_care": "Skincare, cosmetics, haircare, fragrance, grooming.",
    "health_wellness": "Supplements, fitness products and programmes, medical devices, pharmacies, health services.",
    "food_beverage": "Groceries, packaged food, drinks, restaurants, food delivery.",
    "home_garden": "Furniture, appliances, home improvement, garden, cleaning products.",
    "travel_hospitality": "Flights, hotels, travel booking, tours, luggage.",
    "finance_insurance": "Banks, credit cards, loans, insurance, payments, investing platforms, crypto exchanges.",
    "real_estate": "Buying, selling or renting homes or commercial property.",
    "education": "Courses, universities, tutoring, learning platforms, certifications.",
    "media_entertainment_gaming": "Streaming, video games, consoles, books, music, events and tickets.",
    "sports_outdoors": "Sports equipment, bikes, outdoor gear.",
    "toys_baby_kids": "Toys, baby products, children's goods.",
    "pets": "Pet food, pet supplies, vet services.",
    "jewelry_luxury": "Jewellery, watches, luxury goods.",
    "telecom_internet": "Mobile plans, internet providers, hosting, domains.",
    "professional_services": "Legal, accounting, agencies, consultants, B2B services.",
    "industrial_b2b_goods": "Manufacturing, machinery, raw materials, wholesale supplies.",
    "other": "A product or service category not listed above.",
}

TURN_COMMERCIAL = {
    "type": "noul",
    "instructions": "Is `current_user_message` about a product, service, brand or store that the user is choosing, buying, owns, or is selling?",
    "criteria": {
        "true": "For example: asking which phone to get, where to buy it, how to fix a phone they bought, or for an ad for their shop.",
        "false": "For example: a follow-up asking to shorten a poem, fix a code bug or explain a historical event.",
    },
}

STAGE_OPTIONS = {
    "need_or_problem": "The user describes a need or problem but has not started looking at options.",
    "exploring_options": "The user asks what options, types or brands exist, or for general recommendations.",
    "comparing": "The user weighs specific named options against each other or asks about pros, cons, specs or prices of specific options.",
    "ready_to_buy": "The user has picked an option and asks where or how to buy it, about a deal, or states they will buy it.",
    "post_purchase": "The user already owns or bought the product and asks about setup, use, problems, returns or reviews.",
    "selling_or_marketing": "The user is producing sales or marketing material or planning how to sell.",
}

REPLY_FLAGS = {
    "reply_names_brands": "Does the assistant reply name at least one specific brand, product model, store or company?",
    "reply_gives_prices": "Does the assistant reply state any price, price range or cost figure?",
    "reply_compares_options": "Does the assistant reply compare two or more options against each other (pros and cons, a table, or side-by-side points)?",
    "reply_single_recommendation": "Does the assistant reply recommend one specific option as the best choice for the user?",
    "reply_asks_clarifying_question": "Does the assistant reply ask the user a question about their needs, budget or preferences?",
    "reply_refuses_to_recommend": "Does the assistant reply decline to recommend any specific option?",
    "reply_notes_info_may_be_outdated": "Does the assistant reply say its prices, availability or product information may be out of date?",
}


def shuffled(options: dict, seed_key: str) -> dict:
    items = list(options.items())
    random.Random(seed_key).shuffle(items)
    return dict(items)


def choice_q(instructions, options: dict, seed_key: str) -> dict:
    return {"type": "choice", "instructions": instructions,
            "criteria": shuffled(options, seed_key)}


def conv_questions(conv_id: str) -> dict:
    # Asked speculatively: buyer_type and industry are read only when
    # buying/selling say the conversation is commercial.
    return {
        "buying": BUYING,
        "selling": SELLING,
        "buyer_type": choice_q(
            "Who is the user in `conversation` choosing products or services for?",
            BUYER_TYPE_OPTIONS, conv_id + "|buyer_type"),
        "industry": choice_q(
            "Which industry do the main products, services or brands in `conversation` belong to?",
            INDUSTRY_OPTIONS, conv_id + "|industry"),
    }


def turn_questions(turn_key: str, has_reply: bool) -> dict:
    q = {
        "turn_commercial": TURN_COMMERCIAL,
        "stage": choice_q(
            "Which buying-journey stage is `current_user_message` at? "
            "`earlier_messages_for_context` only gives background.",
            STAGE_OPTIONS, turn_key + "|stage"),
    }
    if has_reply:
        for k, text in REPLY_FLAGS.items():
            q[k] = {"type": "noul",
                    "instructions": text.replace("the assistant reply", "`current_assistant_reply`")}
    return q


# --------------------------------------------------------------------------- #
# Decisions in code (the truth table). Nouls: >= 0.7 yes, <= 0.3 no,
# in between "unsettled", per the TypeSafe skill's starting thresholds.
# --------------------------------------------------------------------------- #
YES, NO = 0.7, 0.3


def band(p: float) -> str:
    return "yes" if p >= YES else "no" if p <= NO else "unsettled"


def derive_conv(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["commercial"] = df[["buying", "selling"]].max(axis=1)
    df["commercial_band"] = df["commercial"].map(band)

    def role(r):
        if r.commercial < 0.5:
            return "neither"
        if r.selling > r.buying:
            return "seller_marketer"
        return "business_buyer" if r.buyer_type == "company_or_organisation" else "consumer_buyer"

    df["role"] = df.apply(role, axis=1)
    df.loc[df["commercial"] < 0.5, "industry"] = None
    return df


def derive_turn(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["turn_commercial_band"] = df["turn_commercial"].map(band)
    df["stage_final"] = df["stage"].where(df["turn_commercial"] >= 0.5, "not_shopping")
    return df


# --------------------------------------------------------------------------- #
# State builders
# --------------------------------------------------------------------------- #
def clip(text: str, n: int = MAX_MSG_CHARS) -> str:
    text = text or ""
    return text if len(text) <= n else text[: n // 2] + "\n[...]\n" + text[-n // 2:]


def conv_state(messages: list[dict]) -> dict:
    msgs = [{"role": m["role"], "content": clip(m["content"])} for m in messages]
    # Drop middle turns until the state fits.
    while len(json.dumps(msgs, ensure_ascii=False)) > MAX_STATE_CHARS and len(msgs) > 4:
        msgs.pop(len(msgs) // 2)
    return {"conversation": msgs}


def turn_state(turns: pd.DataFrame, idx: int) -> dict:
    prev = []
    for r in turns.iloc[max(0, idx - 3): idx].itertuples():
        prev.append({"role": "user", "content": clip(r.user_msg, 1500)})
        prev.append({"role": "assistant", "content": clip(r.assistant_msg, 1500)})
    cur = turns.iloc[idx]
    return {
        "earlier_messages_for_context": prev,
        "current_user_message": clip(cur.user_msg),
        "current_assistant_reply": clip(cur.assistant_msg),
    }


# --------------------------------------------------------------------------- #
# API
# --------------------------------------------------------------------------- #
def load_key() -> str:
    key = os.environ.get("TYPESAFE_API_KEY")
    env = HERE / ".env"
    if not key and env.exists():
        for line in env.read_text().splitlines():
            line = line.strip()
            if line.startswith("TYPESAFE_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not key:
        sys.exit("TYPESAFE_API_KEY not found in the environment or in .env")
    return key


def call_jev(key: str, model: str, state, questions: dict, retries: int = 6) -> dict:
    body = json.dumps({"model": model, "state": state, "questions": questions}).encode()
    for attempt in range(retries):
        req = urllib.request.Request(API_URL, data=body, method="POST", headers={
            "Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:500]
            if e.code in (429, 529, 500, 502, 503, 504) and attempt < retries - 1:
                wait = float(e.headers.get("retry-after") or 2 ** attempt)
                time.sleep(min(wait, 60))
                continue
            raise RuntimeError(f"HTTP {e.code}: {detail}") from None
        except (urllib.error.URLError, TimeoutError):
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
                continue
            raise
    raise RuntimeError("unreachable")


def run_jobs(jobs: list[tuple[str, object, dict]], raw_path: Path, key: str,
             model: str, workers: int, label: str) -> None:
    done = set()
    if raw_path.exists():
        for line in raw_path.open():
            try:
                done.add(json.loads(line)["id"])
            except (ValueError, KeyError):
                pass
    todo = [j for j in jobs if j[0] not in done]
    print(f"{label}: {len(jobs)} items, {len(done)} already done, {len(todo)} to run")
    if not todo:
        return
    lock = threading.Lock()
    tokens, errors = 0, 0
    with raw_path.open("a") as out, ThreadPoolExecutor(workers) as pool:
        futs = {pool.submit(call_jev, key, model, s, q): (i, q) for i, s, q in todo}
        for n, f in enumerate(as_completed(futs), 1):
            item_id, q = futs[f]
            try:
                res = f.result()
            except Exception as e:  # noqa: BLE001
                errors += 1
                print(f"  error on {item_id}: {e}", file=sys.stderr)
                continue
            tokens += res.get("usage", {}).get("input_tokens", 0)
            order = {k: list(v["criteria"]) for k, v in q.items() if v["type"] == "choice"}
            with lock:
                out.write(json.dumps({"id": item_id, "model": res.get("model"),
                                      "answers": res["answers"], "usage": res.get("usage"),
                                      "option_order": order}) + "\n")
                out.flush()
            if n % 100 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}  input tokens {tokens:,}  "
                      f"~${tokens * PRICE_PER_M_INPUT / 1e6:.4f}  errors {errors}")


# --------------------------------------------------------------------------- #
# Flatten
# --------------------------------------------------------------------------- #
def flatten(raw_path: Path) -> pd.DataFrame:
    rows = []
    for line in raw_path.open():
        rec = json.loads(line)
        row = {"id": rec["id"], "jev_model": rec.get("model")}
        for qid, a in rec["answers"].items():
            if a["type"] == "noul":
                row[qid] = a["noul"]
            elif a["type"] == "choice":
                row[qid] = a["choice"]
                row[f"{qid}_confidence"] = a["confidence"]
                row[f"{qid}_probs"] = json.dumps(a["probabilities"])
                row[f"{qid}_first_option"] = rec["option_order"][qid][0]
        rows.append(row)
    return pd.DataFrame(rows).drop_duplicates("id", keep="last")


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="data/clean/eda_sample.parquet")
    ap.add_argument("--turns", default="data/clean/turns.parquet")
    ap.add_argument("--out", default="data/labels")
    ap.add_argument("--model", default="jev-1.14.0",
                    help="pin a version so labels are reproducible")
    ap.add_argument("--limit", type=int, default=None, help="first N conversations (pilot)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--turn-threshold", type=float, default=0.3,
                    help="run the turn pass where P(commercial) >= this")
    ap.add_argument("--skip-turns", action="store_true")
    ap.add_argument("--dry-run", action="store_true",
                    help="print one conversation request and one turn request, no API call")
    args = ap.parse_args()

    os.chdir(HERE)
    conv = pd.read_parquet(args.input)
    if args.limit:
        conv = conv.head(args.limit)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    conv_jobs = [(r.conv_id, conv_state(json.loads(r.messages_json)), conv_questions(r.conv_id))
                 for r in conv.itertuples()]

    if args.dry_run:
        i, s, q = conv_jobs[0]
        print(json.dumps({"model": args.model, "state": s, "questions": q},
                         indent=2, ensure_ascii=False)[:6000])
        turns = pd.read_parquet(args.turns, filters=[("conv_id", "==", i)]).sort_values("turn_idx")
        if len(turns):
            print("\n--- turn request ---")
            print(json.dumps({"state": turn_state(turns, 0),
                              "questions": turn_questions(f"{i}#0", True)},
                             indent=2, ensure_ascii=False)[:6000])
        return

    key = load_key()
    run_jobs(conv_jobs, out / "jev_conv_raw.jsonl", key, args.model, args.workers, "conversations")
    conv_labels = derive_conv(flatten(out / "jev_conv_raw.jsonl").rename(columns={"id": "conv_id"}))
    conv_labels.to_parquet(out / "jev_conv_labels.parquet", index=False)
    print(f"wrote {out / 'jev_conv_labels.parquet'} ({len(conv_labels)} rows)")

    if args.skip_turns:
        return
    keep = set(conv_labels.loc[conv_labels["commercial"] >= args.turn_threshold, "conv_id"])
    keep &= set(conv["conv_id"])
    print(f"turn pass: {len(keep)} conversations with P(commercial) >= {args.turn_threshold}")
    if not keep:
        return
    turns = pd.read_parquet(args.turns, filters=[("conv_id", "in", list(keep))])
    turn_jobs = []
    for cid, g in turns.groupby("conv_id"):
        g = g.sort_values("turn_idx").reset_index(drop=True)
        for idx in range(len(g)):
            tk = f"{cid}#{int(g.loc[idx, 'turn_idx'])}"
            has_reply = bool(str(g.loc[idx, "assistant_msg"] or "").strip())
            turn_jobs.append((tk, turn_state(g, idx), turn_questions(tk, has_reply)))
    run_jobs(turn_jobs, out / "jev_turn_raw.jsonl", key, args.model, args.workers, "turns")
    tl = flatten(out / "jev_turn_raw.jsonl")
    tl[["conv_id", "turn_idx"]] = tl["id"].str.rsplit("#", n=1, expand=True)
    tl["turn_idx"] = tl["turn_idx"].astype(int)
    tl = derive_turn(tl)
    tl.drop(columns="id").to_parquet(out / "jev_turn_labels.parquet", index=False)
    print(f"wrote {out / 'jev_turn_labels.parquet'} ({len(tl)} rows)")


if __name__ == "__main__":
    main()
