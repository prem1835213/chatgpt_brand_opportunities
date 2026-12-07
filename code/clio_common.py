"""
Shared helpers for the Clio pipeline (see CLIO_SPEC.md).

- Loading the US analysis set and drawing the pilot sample.
- Rendering a conversation into the text the LLM sees (spec section 2).
- A cached, resumable, rate-limited Gemini runner built on label_gemini.py's
  load_key / RateLimiter / call (the key goes in a header, never printed).
- Token and cost accounting (every call's usageMetadata is logged).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import sys
import threading
import time
import urllib.error
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from label_gemini import RateLimiter, call, load_key  # noqa: E402  (reuse, per spec)

SEED = 42
CONV = HERE / "data/clean/conversations.parquet"
CLIO = Path(os.environ.get("CLIO_DIR", HERE / "data/clio"))  # override only for offline tests
CACHE = CLIO / "cache"            # shared by every run, so the pilot is never paid twice
PROMPTS = HERE / "prompts"
DEFAULT_MODEL = "gemini-3.8-flash"

# Cached input (implicit prefix caching) is billed at 10% of the input price.
CACHE_FRACTION = 0.10
BATCH_DISCOUNT = 0.5          # Batch API: half the standard price
# Set from --batch / --batch-tokens by common_args(); read by run_jobs().
BATCH = {"on": False, "tokens": 2_400_000, "poll": 30}
# USD per 1M tokens, standard paid tier, from Google's pricing page (read 2026-12-05).
# gemini-3.8-flash is introductory until 2026-12-31, then 1.50 / 7.50.
# Output includes thinking tokens.
PRICES = {
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-3.5-flash": (1.50, 9.00),   # third-party listing; not on Google's page any more
    "gemini-4-neon": (3.00, 15.00),
}


# ---------------------------------------------------------------- data

def run_dir(run: str) -> Path:
    d = CLIO if run == "main" else CLIO / run
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_us(run: str, columns: list[str] | None = None) -> pd.DataFrame:
    """US conversations in the per-user-capped analysis set; 'pilot' = 200 random (seed 42)."""
    cols = ["conv_id", "user_id", "country", "in_analysis_sample", "model", "n_turns",
            "timestamp", "messages_json"]
    if columns:
        cols = list(dict.fromkeys(["conv_id", "country", "in_analysis_sample"] + columns))
    df = pd.read_parquet(CONV, columns=cols)
    df = df[df.in_analysis_sample & (df.country == "United States")]
    df = df.sort_values("conv_id").reset_index(drop=True)
    if run == "pilot":
        df = df.sample(200, random_state=SEED).reset_index(drop=True)
    return df


# ---------------------------------------------------------------- transcript (spec section 2)

_MARK = re.compile(r"^[ \t]*(User|Assistant|System)[ \t]*:", re.M)
_USER = re.compile(r"^[ \t]*User[ \t]*:", re.M)
MAX_MSG, MAX_TOTAL, MAX_USER_TURNS = 2_000, 12_000, 5


def strip_pasted(text: str) -> str:
    """Pasted chat scaffolding: keep only what follows the last 'User:' line marker."""
    kinds = {m.group(1) for m in _MARK.finditer(text)}
    if "User" in kinds and (kinds & {"Assistant", "System"}):
        last = list(_USER.finditer(text))[-1]
        tail = text[last.end():].strip()
        if tail:
            return tail
    return text


def cut(text: str, n: int) -> str:
    text = text.strip()
    return text if len(text) <= n else text[:n].rstrip() + " […]"


def render(messages_json: str) -> str:
    msgs = json.loads(messages_json)
    blocks, users = [], 0
    for m in msgs:
        if m["role"] == "user":
            users += 1
            if users > MAX_USER_TURNS:
                break
            blocks.append("User: " + cut(strip_pasted(m["content"] or ""), MAX_MSG))
        elif m["role"] == "assistant" and users:
            blocks.append("Assistant: " + cut(m["content"] or "", MAX_MSG))
    text = "\n\n".join(blocks)
    if len(text) > MAX_TOTAL:
        text = text[:MAX_TOTAL].rstrip() + "\n[…]"
    return text


# ---------------------------------------------------------------- prompts & hashing

def prompt(name: str) -> str:
    return (PROMPTS / f"{name}.txt").read_text()


def phash(*parts) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(json.dumps(p, sort_keys=True, ensure_ascii=False).encode())
    return h.hexdigest()[:12]


def gen_body(text: str, schema: dict, temperature: float, thinking: str | None) -> dict:
    cfg = {"temperature": temperature, "responseMimeType": "application/json",
           "responseSchema": schema}
    if thinking:
        cfg["thinkingConfig"] = {"thinkingLevel": thinking}
    return {"contents": [{"role": "user", "parts": [{"text": text}]}], "generationConfig": cfg}


def est_tokens(text: str) -> int:
    return len(text) // 4 + 1


def cost(model: str, tin: int, tout: int, tcached: int = 0) -> float:
    pin, pout = PRICES.get(model, (float("nan"), float("nan")))
    return (tin - tcached) / 1e6 * pin + tcached / 1e6 * pin * CACHE_FRACTION + tout / 1e6 * pout


def usage_tokens(u: dict) -> tuple[int, int, int]:
    tin = int(u.get("promptTokenCount", 0))
    tout = int(u.get("candidatesTokenCount", 0)) + int(u.get("thoughtsTokenCount", 0))
    return tin, tout, int(u.get("cachedContentTokenCount", 0))


# ---------------------------------------------------------------- cached runner

class Cache:
    """JSONL cache keyed by (key, prompt_hash, model). Append-only, safe to resume."""

    def __init__(self, stage: str):
        CACHE.mkdir(parents=True, exist_ok=True)
        self.path = CACHE / f"{stage}.jsonl"
        self.rows: dict[tuple, dict] = {}
        if self.path.exists():
            for line in self.path.open():
                if line.strip():
                    r = json.loads(line)
                    self.rows[(r["key"], r["prompt_hash"], r["model"])] = r
        self.lock = threading.Lock()
        self.f = None

    def get(self, key, ph, model):
        return self.rows.get((key, ph, model))

    def put(self, row: dict):
        with self.lock:
            if self.f is None:
                self.f = self.path.open("a")
            self.f.write(json.dumps(row, ensure_ascii=False) + "\n")
            self.f.flush()
            self.rows[(row["key"], row["prompt_hash"], row["model"])] = row


def estimate(jobs: list[dict], model: str, out_tokens: int, system: str | None = None) -> dict:
    sys_t = est_tokens(system) * len(jobs) if system else 0
    tin = sum(est_tokens(j["body"]["contents"][0]["parts"][0]["text"]) for j in jobs) + sys_t
    tout = out_tokens * len(jobs)
    return {"calls": len(jobs), "in_tokens": tin, "out_tokens": tout,
            "usd": round(cost(model, tin, tout, sys_t), 2)}


API = "https://generativelanguage.googleapis.com/v1beta/"


def _api(key, path, body=None, method="POST"):
    req = urllib.request.Request(API + path, method=method,
                                 data=json.dumps(body).encode() if body is not None else None,
                                 headers={"x-goog-api-key": key, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        raw = r.read()
    return json.loads(raw) if raw else {}


class PromptCache:
    """Explicit Gemini context cache for an instruction block shared by every call.
    Cached input is billed at ~10% of the input price. Falls back to an inline system instruction."""

    def __init__(self, key, model, system, ttl_s):
        self.key, self.name, self.system = key, None, system
        try:
            r = _api(key, "cachedContents", {"model": f"models/{model}", "ttl": f"{ttl_s}s",
                                             "systemInstruction": {"parts": [{"text": system}]}})
            self.name = r["name"]
            print(f"  prompt cache created ({r.get('usageMetadata', {}).get('totalTokenCount')} tokens)")
        except Exception as e:  # noqa: BLE001
            print(f"  prompt cache unavailable ({str(e)[:120]}); sending instructions inline")

    def apply(self, body):
        body = dict(body)
        if self.name:
            body["cachedContent"] = self.name
        else:
            body["systemInstruction"] = {"parts": [{"text": self.system}]}
        return body

    def extend(self, ttl_s=3600):
        if self.name:
            try:
                _api(self.key, f"{self.name}?updateMask=ttl", {"ttl": f"{ttl_s}s"}, "PATCH")
            except Exception as e:  # noqa: BLE001
                print(f"  could not extend prompt cache: {str(e)[:120]}", file=sys.stderr)

    def close(self):
        if self.name:
            try:
                _api(self.key, self.name, None, "DELETE")
            except Exception:  # noqa: BLE001
                pass


def run_jobs(stage: str, jobs: list[dict], model: str, rpm: float, workers: int,
             dry_run: bool, out_tokens_guess: int = 300, max_consec_errors: int = 15,
             system: str | None = None) -> dict:
    """jobs: [{key, prompt_hash, body}]. Returns {key: parsed_json} for all done jobs.
    system: instruction block shared by every job; sent once via an explicit context cache."""
    cache = Cache(stage)
    todo = [j for j in jobs if cache.get(j["key"], j["prompt_hash"], model) is None]
    est = estimate(todo, model, out_tokens_guess, system)
    print(f"[{stage}] {len(jobs)} jobs, {len(jobs) - len(todo)} cached, {len(todo)} to run; "
          f"estimate ~{est['in_tokens']:,} in + ~{est['out_tokens']:,} out tokens "
          f"≈ ${est['usd']:.2f} on {model}; ~{len(todo) / rpm:.0f} min at {rpm:g} rpm")
    if dry_run:
        if todo:
            print("---- first request body ----")
            print(json.dumps(todo[0]["body"], ensure_ascii=False, indent=1)[:6000])
        return {"_estimate": est}

    if todo and BATCH["on"]:
        run_batch(stage, todo, model, system, cache)
        todo = []
    if todo:
        key = load_key()
        limiter = RateLimiter(rpm)
        pcache = PromptCache(key, model, system, 3600) if system else None
        tin_sum = tout_sum = tc_sum = errors = consec = 0
        t0 = time.time()
        stop = False
        done_n = 0

        def one(j):
            last = None
            for attempt in range(4):  # outer retry for network errors label_gemini.call doesn't catch
                try:
                    return call(key, model, j["body"], limiter)
                except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                    last = e
                    time.sleep(10 * (attempt + 1))
            raise RuntimeError(f"network: {last}")

        # A SIGTERM (e.g. pkill) becomes SystemExit so the finally block still logs the spend.
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        try:
          with ThreadPoolExecutor(workers) as pool:
              it = iter(todo)
              running = {}
              while True:
                  while not stop and len(running) < workers * 2:
                      j = next(it, None)
                      if j is None:
                          break
                      if pcache:
                          j = dict(j, body=pcache.apply(j["body"]))
                      running[pool.submit(one, j)] = j
                  if not running:
                      break
                  fin, _ = wait(running, return_when=FIRST_COMPLETED)
                  for fut in fin:
                      j = running.pop(fut)
                      done_n += 1
                      try:
                          res = fut.result()
                      except Exception as e:  # noqa: BLE001
                          errors += 1
                          consec += 1
                          msg = str(e)
                          print(f"  error on {j['key']}: {msg[:200]}", file=sys.stderr)
                          quota = ("PerDay" in msg or "per day" in msg.lower()
                                   or "exceeded your current quota" in msg)
                          if quota or consec >= max_consec_errors:
                              print("  stopping: daily quota or repeated errors. Rerun to resume.",
                                    file=sys.stderr)
                              stop = True
                          continue
                      consec = 0
                      u = res.pop("_usage", {})
                      tin, tout, tc = usage_tokens(u)
                      tin_sum += tin
                      tout_sum += tout
                      tc_sum += tc
                      cache.put({"key": j["key"], "prompt_hash": j["prompt_hash"], "model": model,
                                 "result": res, "tokens_in": tin, "tokens_out": tout, "tokens_cached": tc,
                                 "ts": time.strftime("%Y-%m-%dT%H:%M:%S")})
                      if pcache and done_n % 1000 == 0:
                          pcache.extend()
                      if done_n % 50 == 0 or done_n == len(todo):
                          print(f"  {done_n}/{len(todo)}  errors {errors}  "
                                f"tokens {tin_sum:,} in ({tc_sum:,} cached)/{tout_sum:,} out  "
                                f"${cost(model, tin_sum, tout_sum, tc_sum):.2f}  "
                                f"{(time.time() - t0) / 60:.1f} min", flush=True)
        finally:
            if pcache:
                pcache.close()
            log_cost(stage, model, done_n - errors, tin_sum, tout_sum, time.time() - t0, tc_sum)
        if stop:
            sys.exit(2)

    out = {}
    for j in jobs:
        r = cache.get(j["key"], j["prompt_hash"], model)
        if r is not None:
            out[j["key"]] = r["result"]
    return out


def log_cost(stage, model, calls, tin, tout, secs, tcached=0):
    CLIO.mkdir(parents=True, exist_ok=True)
    row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "stage": stage, "model": model,
           "calls": calls, "tokens_in": tin, "tokens_cached": tcached, "tokens_out": tout,
           "usd": round(cost(model, tin, tout, tcached), 4), "minutes": round(secs / 60, 1)}
    with (CLIO / "cost_log.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")
    print(f"[{stage}] spent ${row['usd']:.2f} ({calls} calls, {tin:,} in incl. {tcached:,} cached / {tout:,} out)")


def common_args(ap, rpm=60, workers=8):
    ap.add_argument("--batch", action="store_true",
                    help="use the Gemini Batch API (half price, own quota, slower)")
    ap.add_argument("--batch-tokens", type=int, default=2_400_000,
                    help="max estimated tokens queued in batches at once (Tier 1 limit: 3M)")
    orig = ap.parse_args

    def parse(*a, **k):
        ns = orig(*a, **k)
        BATCH.update(on=ns.batch, tokens=ns.batch_tokens)
        return ns
    ap.parse_args = parse
    ap.add_argument("--run", default="pilot", choices=["pilot", "main"],
                    help="pilot = 200 random US conversations; main = all 24,377")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--thinking", default="low",
                    help="thinkingLevel sent to Gemini ('' to omit)")
    ap.add_argument("--rpm", type=float, default=rpm)
    ap.add_argument("--workers", type=int, default=workers)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    return ap


# ---------------------------------------------------------------- Batch API

BLOCK_REASONS = {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "IMAGE_SAFETY"}


def _parse_response(res: dict) -> dict:
    """Parsed JSON answer, or {"_blocked": reason} when Gemini's safety filter refused."""
    block = (res.get("promptFeedback") or {}).get("blockReason")
    finish = [c.get("finishReason") for c in res.get("candidates", [])]
    if block or (finish and finish[0] in BLOCK_REASONS and not res["candidates"][0].get("content", {}).get("parts")):
        return {"_blocked": block or finish[0], "_usage": res.get("usageMetadata", {})}
    text = res["candidates"][0]["content"]["parts"][0]["text"]
    out = json.loads(text)
    out["_usage"] = res.get("usageMetadata", {})
    return out


def _find(d, name):
    """First value under key `name` anywhere in a nested JSON object."""
    if isinstance(d, dict):
        if name in d:
            return d[name]
        for v in d.values():
            r = _find(v, name)
            if r is not None:
                return r
    elif isinstance(d, list):
        for v in d:
            r = _find(v, name)
            if r is not None:
                return r
    return None


def run_batch(stage, todo, model, system, cache):
    """Submit jobs as Gemini batches sized to BATCH['tokens'], poll, and write results to the cache.
    Submitted batches are recorded in cache/batches_<stage>.jsonl so a restart collects them
    instead of paying again."""
    key = load_key()
    state_path = CACHE / f"batches_{stage}.jsonl"
    batches = {}
    if state_path.exists():
        for line in state_path.open():
            if line.strip():
                b = json.loads(line)
                batches[b["name"]] = {**batches.get(b["name"], {}), **b}

    def save(b):
        with state_path.open("a") as f:
            f.write(json.dumps(b) + "\n")

    all_jobs = {j["key"]: j for j in todo}
    pending = {n: b for n, b in batches.items() if b.get("status") == "active"}
    in_flight = {k for b in pending.values() for k in b["keys"]}
    todo = [j for j in todo if j["key"] not in in_flight]
    pcache = PromptCache(key, model, system, 48 * 3600) if system else None
    sys_tokens = est_tokens(system) if system else 0

    # chunk by estimated tokens (system prompt counted in full, to be safe)
    chunks, cur, cur_t = [], [], 0
    for j in todo:
        t = est_tokens(j["body"]["contents"][0]["parts"][0]["text"]) + sys_tokens
        if cur and cur_t + t > BATCH["tokens"] // 2:
            chunks.append((cur, cur_t))
            cur, cur_t = [], 0
        cur.append(j)
        cur_t += t
    if cur:
        chunks.append((cur, cur_t))
    print(f"[{stage}] batch mode: {len(todo)} new jobs in {len(chunks)} batches, "
          f"{len(pending)} batches already submitted")

    tin_sum = tout_sum = tc_sum = n_ok = n_err = 0
    t0 = time.time()
    try:
        while chunks or pending:
            # submit while the queue has room
            while chunks and sum(b["tokens"] for b in pending.values()) + chunks[0][1] <= BATCH["tokens"]:
                jobs, toks = chunks.pop(0)
                reqs = []
                for j in jobs:
                    body = pcache.apply(j["body"]) if pcache else dict(j["body"])
                    reqs.append({"request": body, "metadata": {"key": str(j["key"])}})
                try:
                    r = _api(key, f"models/{model}:batchGenerateContent",
                             {"batch": {"displayName": f"clio-{stage}-{int(time.time())}",
                                        "inputConfig": {"requests": {"requests": reqs}}}})
                except urllib.error.HTTPError as e:
                    detail = e.read().decode(errors="replace")[:300]
                    if e.code == 429:   # queue full: wait for a batch to finish
                        chunks.insert(0, (jobs, toks))
                        print(f"  batch queue full, waiting ({detail[:120]})")
                        break
                    raise RuntimeError(f"batch submit HTTP {e.code}: {detail}") from None
                b = {"name": r["name"], "status": "active", "tokens": toks,
                     "keys": [j["key"] for j in jobs],
                     "hashes": {str(j["key"]): j["prompt_hash"] for j in jobs},
                     "submitted": time.strftime("%Y-%m-%dT%H:%M:%S")}
                pending[b["name"]] = b
                save(b)
                print(f"  submitted {b['name']} ({len(jobs)} requests, ~{toks:,} tokens)", flush=True)
            if not pending:
                continue
            time.sleep(BATCH["poll"])
            for name, b in list(pending.items()):
                try:
                    r = _api(key, name, None, "GET")
                except Exception as e:  # noqa: BLE001
                    print(f"  poll error {name}: {str(e)[:120]}", file=sys.stderr)
                    continue
                state = _find(r, "state") or ""
                if not (r.get("done") or state in ("BATCH_STATE_SUCCEEDED", "BATCH_STATE_FAILED",
                                                   "BATCH_STATE_CANCELLED", "BATCH_STATE_EXPIRED")):
                    continue
                items = _find(r, "inlinedResponses")
                if isinstance(items, dict):
                    items = items.get("inlinedResponses", [])
                if state != "BATCH_STATE_SUCCEEDED" or items is None:
                    print(f"  {name} ended {state or 'without results'}; its jobs will be resubmitted",
                          file=sys.stderr)
                    b["status"] = "failed"
                    save({"name": name, "status": "failed"})
                    pending.pop(name)
                    retry = [all_jobs[k] for k in b["keys"] if k in all_jobs]
                    if retry:
                        chunks.append((retry, b["tokens"]))
                    continue
                ok = err = 0
                for i, it in enumerate(items):
                    k = (it.get("metadata") or {}).get("key") or str(b["keys"][i])
                    k = next((x for x in b["keys"] if str(x) == k), k)
                    try:
                        res = _parse_response(it["response"])
                    except Exception as e:  # noqa: BLE001
                        err += 1
                        print(f"  no result for {k}: {str(it.get('error') or e)[:150]}", file=sys.stderr)
                        continue
                    u = res.pop("_usage", {})
                    tin, tout, tc = usage_tokens(u)
                    tin_sum, tout_sum, tc_sum = tin_sum + tin, tout_sum + tout, tc_sum + tc
                    cache.put({"key": k, "prompt_hash": b["hashes"][str(k)], "model": model,
                               "result": res, "tokens_in": tin, "tokens_out": tout,
                               "tokens_cached": tc, "batch": name,
                               "ts": time.strftime("%Y-%m-%dT%H:%M:%S")})
                    ok += 1
                n_ok, n_err = n_ok + ok, n_err + err
                save({"name": name, "status": "done", "ok": ok, "errors": err})
                pending.pop(name)
                print(f"  {name} done: {ok} ok, {err} without result; total {n_ok} ok "
                      f"${cost(model, tin_sum, tout_sum, tc_sum) * BATCH_DISCOUNT:.2f} "
                      f"{(time.time() - t0) / 60:.0f} min", flush=True)
    finally:
        if pcache and not pending:
            pcache.close()
        CLIO.mkdir(parents=True, exist_ok=True)
        row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "stage": stage + " (batch)", "model": model,
               "calls": n_ok, "tokens_in": tin_sum, "tokens_cached": tc_sum, "tokens_out": tout_sum,
               "usd": round(cost(model, tin_sum, tout_sum, tc_sum) * BATCH_DISCOUNT, 4),
               "minutes": round((time.time() - t0) / 60, 1)}
        with (CLIO / "cost_log.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"[{stage}] batch spend ${row['usd']:.2f} ({n_ok} results, {n_err} without result)")
