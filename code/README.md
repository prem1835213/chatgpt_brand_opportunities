# Code and data

A runnable copy of the project behind `story.html`, `methods.html` and `clio_explorer.html` (one folder up).
`../methods.html` explains every step with diagrams. This file lists what to run.

## Setup

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The Clio stages call Gemini and need a key in `.env` (`GEMINI_API_KEY=...`). No key is included. The key is sent in
a request header only, never in a URL.

## What is included and what is not

| Included | Not included (regenerate) |
|---|---|
| Every script, the Clio prompts (`prompts/`), the reviewer-agent instructions (`agents/`) | Raw WildChat text: `run_prepare.sh` downloads it |
| Gemini facets for all 24,367 US conversations (`data/clio/facets.parquet`); they hold privacy-preserving summaries, not user text | The Gemini response cache |
| Cluster assignments, hierarchy, cluster stats, privacy audit, validation answers | `data/clio/embeddings.npy` (71 MB): `clio_embed.py --run main` |
| Every reviewer-agent output (labels) and the inputs that hold only summaries | Agent inputs that contain transcripts: `agent_inputs.py` / `buyer_deepdive_prep.py` |

## Rebuild every number in the story (no API calls, about a minute)

```bash
.venv/bin/python clio_report_data.py        # use types, buyer share, implicit-buyer estimate -> data/clio/report_data.json
.venv/bin/python buyer_deepdive_analyze.py  # aggregates the transcript coding -> data/clio/buyer_deepdive/deepdive_rows.parquet
.venv/bin/python brand_opportunity.py       # opportunity tiers, reliability, search check -> opportunity_rows.parquet
.venv/bin/python story_build.py             # -> story.html (copy it next to methods.html to replace the shipped one)
```

`brand_opportunity.py` downloads the all-mpnet-base-v2 ONNX model the first time it runs, to group category phrases.

## Full pipeline from scratch

1. **Data.** `bash run_prepare.sh` downloads 17 of 86 WildChat-4.8M shards and runs `prepare_wildchat.py`:
   English only, exact and same-user de-duplication, shared-template cap of 25, per-user cap of 20.
   Output: `data/clean/conversations.parquet` (100,989 in the analysis set) and `cleaning_report.md`.
2. **Clio** (Gemini 3.8 Flash, about $31 in total). Run each with `--run main`. Add `--dry-run` first to see the
   call count and estimated cost, and `--batch` to use the Batch API at half price.
   - `clio_facets.py` writes one structured summary per US conversation (`prompts/clio_facets.txt`).
   - `clio_embed.py` embeds the request summaries (all-mpnet-base-v2 through ONNX Runtime).
   - `clio_cluster.py` runs k-means with k = N/50 = 487.
   - `clio_hierarchy.py` names the clusters and builds the 487 → 70 → 10 hierarchy.
   - `clio_privacy.py` applies the size thresholds and the privacy audit.
   - `clio_stats.py`, `clio_viewer.py` and `clio_validate.py` produce the statistics, `clio_explorer.html` and the
     validation tasks.
3. **Buyer analysis** (Claude reviewer agents; see `agents/README.md`). Each wave's inputs are regenerated
   exactly (verified byte-identical) by:
   ```bash
   .venv/bin/python agent_inputs.py neighbours           # nearest-neighbour buyer share (needs embeddings.npy)
   .venv/bin/python agent_inputs.py buyer-review         # wave 1
   .venv/bin/python agent_inputs.py latent-sample        # wave 2
   .venv/bin/python buyer_deepdive_prep.py --screen      # wave 3
   .venv/bin/python buyer_deepdive_prep.py --code --per-chunk 64   # wave 4 (after wave 3)
   .venv/bin/python agent_inputs.py brand-recheck        # wave 5 (after wave 4)
   .venv/bin/python agent_inputs.py opportunity          # wave 6 (after buyer_deepdive_analyze.py)
   .venv/bin/python agent_inputs.py opportunity-recheck  # wave 7
   .venv/bin/python agent_inputs.py search-check         # wave 8 (after brand_opportunity.py)
   .venv/bin/python agent_inputs.py software             # wave 9
   ```
   Give each chunk to one agent with the prompt in `agents/0N_*.md`. Their outputs (`labels*.jsonl`,
   `results*.jsonl`) are already included.
4. **Numbers and pages**: as in "Rebuild every number" above.

## File map

| File | Role |
|---|---|
| `prepare_wildchat.py`, `run_prepare.sh` | Download and cleaning |
| `clio_common.py` | Shared loader, transcript rendering, cached Gemini runner with Batch API support, cost log |
| `label_gemini.py`, `label_jev.py` | Low-level Gemini client and shared label lists used by `clio_common.py` |
| `clio_facets.py` … `clio_validate.py`, `clio_viewer_template.html` | Clio stages |
| `clio_report_data.py` | Rule-based use types, buyer review loader, implicit-buyer estimate |
| `agent_inputs.py`, `buyer_deepdive_prep.py` | Inputs for every reviewer-agent wave |
| `buyer_deepdive_analyze.py` | Aggregates the transcript coding (applies the brand recheck) |
| `brand_opportunity.py` | Opportunity rating, tiers (brand moments), reliability and search-check scoring |
| `story_build.py`, `story_template.html` | Builds `story.html` |
| `package_submission.py` | Builds this folder |
| `prompts/` | Every Gemini prompt (facets, naming, hierarchy, privacy audit) |
| `agents/` | Instructions and exact prompts for the nine reviewer-agent waves |
| `docs/` | The Clio spec written at the start |
| `data/clio/buyer_deepdive/*/RUBRIC.md`, `CODEBOOK.md` | The rubrics and codebooks the agents applied |
