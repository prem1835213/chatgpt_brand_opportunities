#!/usr/bin/env python3
"""
Gemini pass of the hybrid labelling: the two things Jev cannot do.

For each conversation that Jev marks commercial (P >= --threshold) it asks
Gemini, with a JSON response schema, for:
  - user_brands:      brands / products / stores the USER names
  - assistant_brands: brands / products / stores the ASSISTANT names
  - summary:          one-sentence neutral summary of what the user wanted
                      (this is what gets embedded and clustered later)

Key: GEMINI_API_KEY, read from the environment or from .env next to this
script. The key is sent in a header, never in the URL, and never printed.

Run (after label_jev.py):
    .venv/bin/python label_gemini.py --model <model-id> --dry-run
    .venv/bin/python label_gemini.py --model <model-id> --limit 50
    .venv/bin/python label_gemini.py --model <model-id>

On the free tier keep --rpm at or under your model's requests-per-minute limit.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
MAX_CHARS = 40_000

PROMPT = """You are annotating a chat between a user and an AI assistant for a study of how AI assistants mention brands.

Return JSON with:
- user_brands: every brand, company, store, product line or specific product model that the USER mentions. Use the canonical brand name (e.g. "Apple iPhone 15" -> brand "Apple", product "iPhone 15").
- assistant_brands: the same, for names the ASSISTANT mentions, in the order they first appear.
- summary: one neutral sentence (max 30 words) saying what the user wanted, without naming brands.

Rules: include only real, named brands/products/stores. Do not include generic categories ("a laptop"), the AI assistant itself, or the user's own unnamed business. Empty lists are fine.

Conversation:
"""

SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "user_brands": {"type": "ARRAY", "items": {
            "type": "OBJECT",
            "properties": {"brand": {"type": "STRING"}, "product": {"type": "STRING"}},
            "required": ["brand"]}},
        "assistant_brands": {"type": "ARRAY", "items": {
            "type": "OBJECT",
            "properties": {"brand": {"type": "STRING"}, "product": {"type": "STRING"}},
            "required": ["brand"]}},
        "summary": {"type": "STRING"},
    },
    "required": ["user_brands", "assistant_brands", "summary"],
}


def load_key() -> str:
    key = os.environ.get("GEMINI_API_KEY")
    env = HERE / ".env"
    if not key and env.exists():
        for line in env.read_text().splitlines():
            line = line.strip()
            if line.startswith("GEMINI_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not key:
        sys.exit("GEMINI_API_KEY not found in the environment or in .env")
    return key


def render(messages: list[dict]) -> str:
    parts = [f"[{m['role'].upper()}]\n{m['content']}" for m in messages]
    text = "\n\n".join(parts)
    return text if len(text) <= MAX_CHARS else text[: MAX_CHARS // 2] + "\n[...]\n" + text[-MAX_CHARS // 2:]


def body_for(messages: list[dict]) -> dict:
    return {
        "contents": [{"role": "user", "parts": [{"text": PROMPT + render(messages)}]}],
        "generationConfig": {"temperature": 0, "responseMimeType": "application/json",
                             "responseSchema": SCHEMA},
    }


class RateLimiter:
    def __init__(self, rpm: float):
        self.gap = 60.0 / rpm
        self.next = 0.0
        self.lock = threading.Lock()

    def wait(self):
        with self.lock:
            now = time.monotonic()
            t = max(now, self.next)
            self.next = t + self.gap
        time.sleep(max(0.0, t - now))


def call(key: str, model: str, body: dict, limiter: RateLimiter, retries: int = 6) -> dict:
    data = json.dumps(body).encode()
    for attempt in range(retries):
        limiter.wait()
        req = urllib.request.Request(URL.format(model=model), data=data, method="POST",
                                     headers={"x-goog-api-key": key,
                                              "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                res = json.loads(resp.read())
            text = res["candidates"][0]["content"]["parts"][0]["text"]
            out = json.loads(text)
            out["_usage"] = res.get("usageMetadata", {})
            return out
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:400]
            if e.code in (429, 500, 503) and attempt < retries - 1:
                time.sleep(min(60, 5 * 2 ** attempt))
                continue
            raise RuntimeError(f"HTTP {e.code}: {detail}") from None
        except (KeyError, IndexError, ValueError) as e:
            if attempt < retries - 1:
                continue
            raise RuntimeError(f"bad response: {e}") from None
    raise RuntimeError("unreachable")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Gemini model id, e.g. from the models list")
    ap.add_argument("--input", default="data/clean/eda_sample.parquet")
    ap.add_argument("--jev", default="data/labels/jev_conv_labels.parquet")
    ap.add_argument("--out", default="data/labels")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--rpm", type=float, default=10, help="requests per minute cap")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    os.chdir(HERE)
    conv = pd.read_parquet(args.input, columns=["conv_id", "messages_json"])
    jev = pd.read_parquet(args.jev, columns=["conv_id", "commercial"])
    ids = set(jev.loc[jev["commercial"] >= args.threshold, "conv_id"])
    conv = conv[conv["conv_id"].isin(ids)]
    if args.limit:
        conv = conv.head(args.limit)
    print(f"{len(conv)} commercial conversations (P >= {args.threshold})")

    if args.dry_run:
        if len(conv):
            b = body_for(json.loads(conv.iloc[0].messages_json))
            print(json.dumps(b, indent=2, ensure_ascii=False)[:5000])
        return

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    raw = out / "gemini_raw.jsonl"
    done = set()
    if raw.exists():
        done = {json.loads(l)["conv_id"] for l in raw.open() if l.strip()}
    todo = conv[~conv["conv_id"].isin(done)]
    print(f"{len(done)} already done, {len(todo)} to run")

    key = load_key()
    limiter = RateLimiter(args.rpm)
    lock = threading.Lock()
    errors = 0
    with raw.open("a") as f, ThreadPoolExecutor(args.workers) as pool:
        futs = {pool.submit(call, key, args.model, body_for(json.loads(r.messages_json)), limiter): r.conv_id
                for r in todo.itertuples()}
        for n, fut in enumerate(as_completed(futs), 1):
            cid = futs[fut]
            try:
                res = fut.result()
            except Exception as e:  # noqa: BLE001
                errors += 1
                print(f"  error on {cid}: {e}", file=sys.stderr)
                continue
            with lock:
                f.write(json.dumps({"conv_id": cid, "model": args.model, **res},
                                   ensure_ascii=False) + "\n")
                f.flush()
            if n % 25 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)}  errors {errors}")

    rows = [json.loads(l) for l in raw.open() if l.strip()]
    df = pd.DataFrame(rows).drop_duplicates("conv_id", keep="last")
    for col in ("user_brands", "assistant_brands"):
        df[col] = df[col].apply(lambda x: json.dumps(x, ensure_ascii=False))
    df.drop(columns=["_usage"], errors="ignore").to_parquet(out / "gemini_labels.parquet", index=False)
    print(f"wrote {out / 'gemini_labels.parquet'} ({len(df)} rows)")


if __name__ == "__main__":
    main()
