#!/usr/bin/env python3
"""
Download a time-spread slice of WildChat and build a cleaned analysis dataset.

Default source: allenai/WildChat-4.8M (non-toxic release, Apr 2023 - Jul 2025,
GPT-3.5 / GPT-4 / GPT-4o / GPT-4.1-mini / o1). Use --dataset allenai/WildChat-1M
for the older 2023-24 release.

Setup (once):
    python -m pip install -U "huggingface_hub[hf_xet]" pandas pyarrow tqdm

Run:
    python prepare_wildchat.py                 # 20% of shards, English only
    python prepare_wildchat.py --fraction 0.5  # more data
    python prepare_wildchat.py --languages all # keep every language

If the download returns 401/403: open the dataset page on huggingface.co while
logged in, accept the terms if asked, then run `hf auth login`
(older installs: `huggingface-cli login`) and try again.

Outputs (in --out, default data/clean):
    conversations.parquet   one row per kept conversation, with flags and the
                            full message list as JSON (messages_json)
    turns.parquet           one row per user turn + the assistant reply to it
                            (for per-turn labelling such as funnel stage)
    eda_sample.parquet      fixed random sample from the analysis set, for
                            estimating how common commercial conversations are
    cleaning_report.md      what each step removed, and why

Cleaning rules (each is reported with counts):
    1. Language filter (default: English).
    2. Drop empty user turns and the assistant reply that followed them
       (the dataset card notes empty inputs got hallucinated replies);
       drop conversations left with no user turns.
    3. Exact duplicates: identical sequence of user messages after
       normalisation. Keep the earliest; record how many copies and how many
       distinct users sent it (a demand signal, not just noise).
    4. Same-user near duplicates: one user re-sending the same opening prompt
       (first 12 normalised words). Keep the richest conversation (most turns).
       This removes the "power user regenerating one prompt thousands of
       times" pattern without touching popular questions asked by many people.
    5. Shared long templates: openings of 25+ words reused verbatim across
       users (copied prompt templates). Capped at --template-cap per template,
       size recorded.
    6. Per-user cap for the analysis set: at most --user-cap conversations per
       user are flagged in_analysis_sample. Nothing is deleted at this step, so
       a user's full history stays available for cross-session analysis.

A "user" is approximated as hashed_ip + user-agent + accept-language, as the
dataset card suggests. Shared IPs and people on several networks make this
imperfect; treat it as a proxy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KEEP_COLUMNS = [
    "conversation_hash", "model", "timestamp", "conversation", "turn",
    "language", "redacted", "state", "country", "hashed_ip", "header",
]

_NON_WORD = re.compile(r"[^\w]+", re.UNICODE)
_DIGITS = re.compile(r"\d+")


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def normalise(text: str) -> str:
    """Lower-case, digits -> 0, punctuation -> space, collapse whitespace."""
    text = (text or "").lower()
    text = _DIGITS.sub("0", text)
    text = _NON_WORD.sub(" ", text)
    return " ".join(text.split())


def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8", "ignore")).hexdigest()


def _as_dict(x) -> dict:
    if isinstance(x, dict):
        return x
    if isinstance(x, str):
        try:
            v = json.loads(x)
            return v if isinstance(v, dict) else {}
        except ValueError:
            return {}
    return {}


def user_key(hashed_ip, header) -> str | None:
    h = _as_dict(header)
    ua = h.get("user-agent") or h.get("User-Agent") or ""
    al = h.get("accept-language") or h.get("Accept-Language") or ""
    if not hashed_ip and not ua:
        return None
    return sha1(f"{hashed_ip}|{ua}|{al}")[:16]


# --------------------------------------------------------------------------- #
# Download
# --------------------------------------------------------------------------- #
def download_shards(dataset: str, fraction: float, raw_dir: Path) -> list[Path]:
    from huggingface_hub import HfApi, hf_hub_download

    files = sorted(
        f for f in HfApi().list_repo_files(dataset, repo_type="dataset")
        if f.endswith(".parquet")
    )
    if not files:
        sys.exit(f"No parquet files found in {dataset}.")
    n_pick = max(1, round(len(files) * fraction))
    # Evenly spaced shards, so the slice covers the whole time range
    # whether or not shards are written in time order.
    idx = sorted(set(np.linspace(0, len(files) - 1, n_pick).round().astype(int)))
    picked = [files[i] for i in idx]
    print(f"{dataset}: {len(files)} shards, downloading {len(picked)} "
          f"(fraction={fraction}).")
    paths = []
    for i, f in enumerate(picked, 1):
        print(f"  [{i}/{len(picked)}] {f}")
        p = hf_hub_download(dataset, f, repo_type="dataset", local_dir=raw_dir)
        paths.append(Path(p))
    return paths


def read_shard(path: Path) -> pd.DataFrame:
    import pyarrow.parquet as pq

    names = set(pq.read_schema(path).names)
    cols = [c for c in KEEP_COLUMNS if c in names]
    return pq.read_table(path, columns=cols).to_pandas()


# --------------------------------------------------------------------------- #
# Per-shard processing: language filter, turn parsing, empty-turn removal
# --------------------------------------------------------------------------- #
def process_frame(df: pd.DataFrame, languages: set[str] | None,
                  stats: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    stats["raw"] = stats.get("raw", 0) + len(df)
    if languages is not None and "language" in df.columns:
        df = df[df["language"].isin(languages)]
    stats["after_language"] = stats.get("after_language", 0) + len(df)

    conv_rows, turn_rows = [], []
    dropped_empty_turns = 0
    dropped_empty_convs = 0

    for rec in df.itertuples(index=False):
        rec = rec._asdict()
        msgs = list(rec.get("conversation") if rec.get("conversation") is not None else [])

        # Pair user turns with the assistant reply that follows each one.
        pairs, i = [], 0
        while i < len(msgs):
            m = msgs[i] or {}
            if m.get("role") != "user":
                i += 1
                continue
            reply = None
            if i + 1 < len(msgs) and (msgs[i + 1] or {}).get("role") == "assistant":
                reply = msgs[i + 1]
                i += 2
            else:
                i += 1
            if not str(m.get("content") or "").strip():
                dropped_empty_turns += 1
                continue
            pairs.append((m, reply))

        if not pairs:
            dropped_empty_convs += 1
            continue

        first_user = pairs[0][0]
        conv_id = str(first_user.get("turn_identifier") or "") or \
            f"{rec.get('conversation_hash')}_{len(conv_rows)}"
        header = rec.get("header")
        if header is None or (isinstance(header, float) and np.isnan(header)):
            header = first_user.get("header")
        hashed_ip = rec.get("hashed_ip") or first_user.get("hashed_ip")
        uid = user_key(hashed_ip, header) or f"anon_{conv_id}"

        messages = []
        user_texts, asst_chars = [], 0
        for t, (u, a) in enumerate(pairs):
            u_text = str(u.get("content") or "")
            a_text = str((a or {}).get("content") or "")
            user_texts.append(u_text)
            asst_chars += len(a_text)
            messages.append({"role": "user", "content": u_text})
            if a is not None:
                messages.append({"role": "assistant", "content": a_text})
            turn_rows.append({
                "conv_id": conv_id, "user_id": uid, "turn_idx": t,
                "user_msg": u_text, "assistant_msg": a_text,
                "assistant_timestamp": (a or {}).get("timestamp"),
            })

        conv_rows.append({
            "conv_id": conv_id,
            "user_id": uid,
            "timestamp": rec.get("timestamp"),
            "model": rec.get("model"),
            "language": rec.get("language"),
            "country": rec.get("country"),
            "state": rec.get("state"),
            "redacted": bool(rec.get("redacted")) if rec.get("redacted") is not None else None,
            "n_turns": len(pairs),
            "first_user_msg": user_texts[0],
            "user_chars": sum(len(x) for x in user_texts),
            "assistant_chars": asst_chars,
            # exact key: case/whitespace only, so "$500" vs "$1000" stay distinct
            "_exact_key": sha1("\x1f".join(" ".join(x.lower().split()) for x in user_texts)),
            "_first_norm": normalise(user_texts[0]),
            "messages_json": json.dumps(messages, ensure_ascii=False),
        })

    stats["empty_user_turns_dropped"] = stats.get("empty_user_turns_dropped", 0) + dropped_empty_turns
    stats["empty_convs_dropped"] = stats.get("empty_convs_dropped", 0) + dropped_empty_convs
    return pd.DataFrame(conv_rows), pd.DataFrame(turn_rows)


# --------------------------------------------------------------------------- #
# Global de-duplication and flags
# --------------------------------------------------------------------------- #
def top_user_share(conv: pd.DataFrame, pct: float = 0.01) -> float:
    counts = conv["user_id"].value_counts()
    k = max(1, int(len(counts) * pct))
    return float(counts.iloc[:k].sum() / max(1, counts.sum()))


def dedupe(conv: pd.DataFrame, template_cap: int, user_cap: int,
           seed: int, stats: dict, examples: dict) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    conv = conv.copy()
    conv["timestamp"] = pd.to_datetime(conv["timestamp"], utc=True, errors="coerce")
    stats["before_dedup"] = len(conv)
    stats["users_before_dedup"] = conv["user_id"].nunique()
    stats["top1pct_user_share_before"] = top_user_share(conv)

    # 3. Exact duplicates of the user side of the conversation.
    g = conv.groupby("_exact_key")
    conv["exact_dup_count"] = g["conv_id"].transform("size")
    conv["exact_dup_users"] = g["user_id"].transform("nunique")
    conv = conv.sort_values(["timestamp", "conv_id"], na_position="last")
    conv = conv.drop_duplicates("_exact_key", keep="first")
    stats["after_exact_dedup"] = len(conv)

    # 4. Same user re-sending the same opening prompt.
    conv["_key12"] = conv["_first_norm"].str.split().str[:12].str.join(" ")
    g = conv.groupby(["user_id", "_key12"])
    conv["user_neardup_count"] = g["conv_id"].transform("size")
    heavy = (conv[conv["user_neardup_count"] >= 20]
             .drop_duplicates(["user_id", "_key12"])
             .nlargest(15, "user_neardup_count"))
    examples["user_repeats"] = [
        (int(r.user_neardup_count), r.first_user_msg[:100].replace("\n", " "))
        for r in heavy.itertuples()
    ]
    conv = conv.sort_values(["n_turns", "timestamp"], ascending=[False, True],
                            na_position="last")
    conv = conv.drop_duplicates(["user_id", "_key12"], keep="first")
    stats["after_user_neardup"] = len(conv)

    # 5. Long templates shared across users.
    n_words = conv["_first_norm"].str.split().str.len().fillna(0)
    conv["_key25"] = np.where(
        n_words >= 25,
        conv["_first_norm"].str.split().str[:25].str.join(" "),
        None,
    )
    tmpl = conv["_key25"].notna()
    conv["global_template_size"] = 1
    conv.loc[tmpl, "global_template_size"] = (
        conv[tmpl].groupby("_key25")["conv_id"].transform("size"))
    big = (conv[conv["global_template_size"] > template_cap]
           .drop_duplicates("_key25")
           .nlargest(15, "global_template_size"))
    examples["templates"] = [
        (int(r.global_template_size), r.first_user_msg[:100].replace("\n", " "))
        for r in big.itertuples()
    ]
    conv["_rand"] = rng.random(len(conv))
    conv = conv.sort_values("_rand")
    tmpl = conv["_key25"].notna()
    conv["_tmpl_rank"] = 0
    conv.loc[tmpl, "_tmpl_rank"] = conv.loc[tmpl].groupby("_key25").cumcount()
    conv = conv[conv["_tmpl_rank"] < template_cap]
    stats["after_template_cap"] = len(conv)

    # 6. Per-user cap (flag only).
    conv["user_total_convs"] = conv.groupby("user_id")["conv_id"].transform("size")
    conv["_user_rank"] = conv.groupby("user_id").cumcount()  # random order
    conv["in_analysis_sample"] = conv["_user_rank"] < user_cap
    stats["users_after_dedup"] = conv["user_id"].nunique()
    stats["top1pct_user_share_after_dedup"] = top_user_share(conv)
    stats["in_analysis_sample"] = int(conv["in_analysis_sample"].sum())
    stats["top1pct_user_share_analysis"] = top_user_share(conv[conv["in_analysis_sample"]])

    conv = conv.sort_values(["timestamp", "conv_id"], na_position="last")
    return conv.drop(columns=[c for c in conv.columns if c.startswith("_")])


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def write_report(path: Path, args, stats: dict, examples: dict,
                 conv: pd.DataFrame) -> None:
    a = conv[conv["in_analysis_sample"]]
    L = []
    L.append("# WildChat cleaning report\n")
    L.append(f"- Source: `{args.dataset}`, shard fraction {args.fraction}")
    L.append(f"- Languages kept: {args.languages}")
    L.append(f"- Template cap: {args.template_cap}; per-user cap: {args.user_cap}; seed {args.seed}\n")
    L.append("## Funnel\n")
    L.append("| Step | Conversations |")
    L.append("|---|---:|")
    for label, key in [
        ("Raw rows in downloaded shards", "raw"),
        ("After language filter", "after_language"),
        ("Before de-duplication (empty turns/convs removed)", "before_dedup"),
        ("After exact-duplicate removal", "after_exact_dedup"),
        ("After same-user near-duplicate removal", "after_user_neardup"),
        ("After shared-template cap", "after_template_cap"),
        ("Flagged in_analysis_sample (per-user cap)", "in_analysis_sample"),
    ]:
        L.append(f"| {label} | {stats.get(key, 0):,} |")
    L.append("")
    L.append(f"- Empty user turns dropped: {stats.get('empty_user_turns_dropped', 0):,}; "
             f"conversations with no user text dropped: {stats.get('empty_convs_dropped', 0):,}")
    L.append(f"- Users (proxy): {stats['users_before_dedup']:,} before, "
             f"{stats['users_after_dedup']:,} after de-duplication")
    L.append(f"- Share of conversations from the top 1% of users: "
             f"{stats['top1pct_user_share_before']:.1%} before → "
             f"{stats['top1pct_user_share_after_dedup']:.1%} after de-dup → "
             f"{stats['top1pct_user_share_analysis']:.1%} in analysis sample\n")

    L.append("## Biggest same-user repeats removed (count, opening)\n")
    for n, t in examples.get("user_repeats", []) or [("-", "none ≥ 20")]:
        L.append(f"- {n}: {t}")
    L.append("\n## Biggest shared templates capped (count, opening)\n")
    for n, t in examples.get("templates", []) or [("-", "none over cap")]:
        L.append(f"- {n}: {t}")

    L.append("\n## Analysis sample profile\n")
    L.append("Turns per conversation:\n")
    tb = pd.cut(a["n_turns"], [0, 1, 2, 3, 5, 10, 10**6],
                labels=["1", "2", "3", "4-5", "6-10", "11+"]).value_counts(normalize=True).sort_index()
    L += [f"- {k}: {v:.1%}" for k, v in tb.items()]
    L.append("\nModels:\n")
    L += [f"- {k}: {v:,}" for k, v in a["model"].value_counts().head(10).items()]
    L.append("\nTop countries:\n")
    L += [f"- {k}: {v:,}" for k, v in a["country"].value_counts().head(10).items()]
    L.append("\nConversations per month:\n")
    month = a["timestamp"].dt.tz_localize(None).dt.to_period("M").value_counts().sort_index()
    L += [f"- {k}: {v:,}" for k, v in month.items()]
    L.append("\nConversations per user in the analysis sample (percentiles):\n")
    q = a["user_id"].value_counts().quantile([.5, .9, .99, 1.0])
    L += [f"- p{int(k*100)}: {v:.0f}" for k, v in q.items()]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="allenai/WildChat-4.8M")
    ap.add_argument("--fraction", type=float, default=0.2,
                    help="share of parquet shards to download (default 0.2)")
    ap.add_argument("--languages", default="English",
                    help="comma-separated language names, or 'all'")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/clean")
    ap.add_argument("--template-cap", type=int, default=25)
    ap.add_argument("--user-cap", type=int, default=20)
    ap.add_argument("--eda-size", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-download", action="store_true",
                    help="use parquet files already in --raw")
    args = ap.parse_args(argv)

    random.seed(args.seed)
    raw_dir, out_dir = Path(args.raw), Path(args.out)
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    languages = None if args.languages.lower() == "all" else \
        {x.strip() for x in args.languages.split(",") if x.strip()}

    if args.skip_download:
        shards = sorted(raw_dir.rglob("*.parquet"))
    else:
        shards = download_shards(args.dataset, args.fraction, raw_dir)
    if not shards:
        sys.exit("No shards to process.")

    try:
        from tqdm import tqdm
    except ImportError:
        def tqdm(x, **_):
            return x

    stats: dict = {}
    convs, turns = [], []
    for p in tqdm(shards, desc="processing shards"):
        c, t = process_frame(read_shard(p), languages, stats)
        convs.append(c)
        turns.append(t)
    conv = pd.concat(convs, ignore_index=True)
    turn = pd.concat(turns, ignore_index=True)
    del convs, turns

    examples: dict = {}
    conv = dedupe(conv, args.template_cap, args.user_cap, args.seed, stats, examples)
    turn = turn[turn["conv_id"].isin(set(conv["conv_id"]))]
    turn = turn.merge(conv[["conv_id", "in_analysis_sample"]], on="conv_id", how="left")

    conv.to_parquet(out_dir / "conversations.parquet", index=False)
    turn.to_parquet(out_dir / "turns.parquet", index=False)
    pool = conv[conv["in_analysis_sample"]]
    eda = pool.sample(n=min(args.eda_size, len(pool)), random_state=args.seed)
    eda.to_parquet(out_dir / "eda_sample.parquet", index=False)
    write_report(out_dir / "cleaning_report.md", args, stats, examples, conv)
    (out_dir / "cleaning_stats.json").write_text(json.dumps(stats, indent=2, default=str))

    print(f"\nKept {len(conv):,} conversations "
          f"({stats['in_analysis_sample']:,} in analysis sample), "
          f"{len(turn):,} turns.")
    print(f"Wrote {out_dir}/conversations.parquet, turns.parquet, "
          f"eda_sample.parquet, cleaning_report.md")


if __name__ == "__main__":
    main()
