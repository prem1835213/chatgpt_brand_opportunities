#!/usr/bin/env python3
"""
Clio Phase 2: embed each conversation's `request` summary (CLIO_SPEC.md section 4).

Model: sentence-transformers/all-mpnet-base-v2 (Clio's), fallback BAAI/bge-small-en-v1.5
(cached under ~/data). L2-normalised. Writes embeddings.npy + embeddings_ids.parquet + embed_meta.json.

    .venv/bin/python clio_embed.py --run pilot [--dry-run] [--limit N]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from clio_common import HERE, run_dir

PRIMARY = "sentence-transformers/all-mpnet-base-v2"
FALLBACK = "BAAI/bge-small-en-v1.5"
MAX_LEN = 384  # all-mpnet-base-v2's max_seq_length


class OnnxEncoder:
    """sentence-transformers model run through ONNX Runtime: mean pooling + L2 norm.
    (This Intel Mac can't run torch >= 2.6, which current sentence-transformers needs.)"""

    def __init__(self, repo: str):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        kw = {"cache_dir": str(HERE.parent)} if repo == FALLBACK else {}
        self.tok = Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json", **kw))
        self.tok.enable_truncation(MAX_LEN)
        self.tok.enable_padding()
        so = ort.SessionOptions()
        so.intra_op_num_threads = 0
        self.sess = ort.InferenceSession(hf_hub_download(repo, "onnx/model.onnx", **kw), so,
                                         providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.sess.get_inputs()}

    def encode(self, texts, batch_size=64):
        out = []
        for i in range(0, len(texts), batch_size):
            enc = self.tok.encode_batch(texts[i:i + batch_size])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.inputs:
                feed["token_type_ids"] = np.zeros_like(ids)
            h = self.sess.run(None, feed)[0]                     # (b, t, d)
            m = mask[..., None].astype(np.float32)
            v = (h * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
            out.append(v / np.linalg.norm(v, axis=1, keepdims=True))
            if len(texts) > 2000 and (i // batch_size) % 50 == 0:
                print(f"  embedded {i + len(enc)}/{len(texts)}", flush=True)
        return np.vstack(out).astype(np.float32)


def load_model(name: str | None = None):
    for n in ([name] if name else [PRIMARY, FALLBACK]):
        try:
            return n, OnnxEncoder(n)
        except Exception as e:  # noqa: BLE001
            print(f"could not load {n}: {e}")
    raise SystemExit("no embedding model available")


def embed(texts: list[str], model_name: str | None = None) -> tuple[str, np.ndarray]:
    name, m = load_model(model_name)
    return name, m.encode(texts)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="pilot", choices=["pilot", "main"])
    ap.add_argument("--model", default=None, help="force an embedding model")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    out = run_dir(a.run)
    fac = pd.read_parquet(out / "facets.parquet", columns=["conv_id", "request"])
    if a.limit:
        fac = fac.head(a.limit)
    print(f"{len(fac)} requests to embed")
    if a.dry_run:
        print(fac.head(3).to_string())
        return
    name, X = embed(fac.request.tolist(), a.model)
    np.save(out / "embeddings.npy", X)
    fac[["conv_id"]].to_parquet(out / "embeddings_ids.parquet", index=False)
    (out / "embed_meta.json").write_text(json.dumps({"model": name, "dim": X.shape[1],
                                                     "n": len(fac), "normalized": True}))
    print(f"embedded {len(fac)} with {name} -> {X.shape}")


if __name__ == "__main__":
    main()
