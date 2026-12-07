# Spec: Clio-style topic map of WildChat

**For:** the coding agent working in this project folder.
**Goal:** build a bottom-up, multi-level map of what **US** users use the assistant for in our cleaned WildChat set, following Anthropic's Clio method (Tamkin et al., 2024, arXiv 2412.13678, Appendix G). Every cluster should also show **how commercial** it is (buyer vs seller vs neither, and which industry), so the map can say where brands appear in AI use.
**Out of scope here:** the funnel labeling in `codebook_v2.md` (Jev). The two can be joined later on `conv_id`.

---

## 0. Ground rules

- Read `PROJECT.md` first and follow its conventions. Add a Clio entry to its decision log and file index when you finish each phase.
- **Run a paid or live API job only after the user approves it.** Before each live stage, give the user the call count, token estimate, cost estimate and run time. Every script needs `--dry-run` and `--limit`.
- API key: `GEMINI_API_KEY` from `.env`. Send it in the `x-goog-api-key` header, never in the URL, and never print or log it. Reuse the request, rate-limiter and retry code in `label_gemini.py` instead of writing new code.
- Pin the model IDs (pass them as arguments and record them in every output row). Confirm which models exist with the ListModels endpoint before the first run. `PROJECT.md` mentions `gemini-3.8-flash`. The API tier is unverified, so check the requests-per-minute and requests-per-day limits and size `--rpm` to fit them.
- Every LLM stage caches its results on disk (JSONL keyed by `conv_id` or `cluster_id` plus a hash of the prompt and model) and can resume after a crash or a quota stop without paying twice.
- Fixed seeds (42) everywhere. Log token usage from `usageMetadata` for each call and keep a running cost total.
- Python in `.venv`. New packages, if needed: `sentence-transformers`, `scikit-learn`, `umap-learn` (optional), `pyarrow`.

## 1. Input data

`data/clean/conversations.parquet` (made by `prepare_wildchat.py`). Use rows where `in_analysis_sample == True` (100,989 English conversations, at most 20 per user).

Useful columns: `conv_id`, `user_id` (proxy: hashed IP + user agent + accept-language), `timestamp`, `model`, `country`, `n_turns`, `first_user_msg`, `exact_dup_count`, `exact_dup_users`, `global_template_size`, `messages_json` (JSON list of `{"role", "content"}`, user and assistant in turn order).
Also available: `data/clean/eda_sample.parquet` (5,000 random rows from the analysis set, seed 42) and `us_sample_10k.parquet`.

**Scope (user decision, 2026-12-05): all US conversations in the cleaned analysis set.**
Filter: `in_analysis_sample == True and country == "United States"` → **24,377 conversations from 13,207 users** (checked against `data/clean/reader.sqlite`). The per-user cap of 20 stays on. Without it there are 29,608 US conversations from the same users; don't use those for the map.
- 2,176 of them (9%) have more than 5 turns; only the first 5 are used (section 2).
- Average transcript after the cut in section 2 is about 4,100 characters → roughly 1,000–1,200 input tokens plus the prompt per facet call.
- Rough call count: ~24,400 facet calls + ~500 naming calls + ~600 hierarchy and assignment calls + ~550 audit calls ≈ **26,000 Gemini calls**, about 40M input and 4M output tokens. Get the price per token for the pinned model from Google's pricing page and show the user the cost before Phase 1. On a free tier with a daily request cap this may take several days; the cache in section 0 lets it resume.

**Stages (stop after each and report):**
| Stage | Rows | Purpose |
|---|---|---|
| Pilot | 200 random from the US set (seed 42) | Check facet prompts by reading outputs |
| Main | All 24,377 US conversations | The map |

## 2. Conversation text given to the LLM

- First **5 user turns** and the assistant replies to them (the same unit as `codebook_v2.md`).
- **Strip pasted chat history:** if a user message contains pasted scaffolding (`User:` / `Assistant:` / `System:` lines), keep only the text after the last `User:` marker (decision in `PROJECT.md`).
- Cut each message to 2,000 characters and the whole transcript to 12,000, marking cuts with `[…]`.
- Format: `User: …` / `Assistant: …` blocks.

## 3. Phase 1: facet extraction (1 Gemini call per conversation)

One call with a JSON response schema, temperature 0.2 (Clio's setting). Fields:

| Field | Type | Instruction (adapted from Clio's facet prompts) |
|---|---|---|
| `request` | string, ≤ 2 sentences | Starts with "The user's overall request for the assistant is to". Clear and descriptive, assumes neither good nor bad intent. **Leave out personal information and proper nouns, brand names included**, so conversations cluster by intent and not by brand. **This is the text that gets clustered.** |
| `task` | string, ≤ 1 sentence | What the assistant is asked to do, e.g. "write a product description", "compare two options". Same privacy rule. |
| `industry` | enum | `consumer_electronics`, `software_saas`, `automotive`, `travel_hospitality`, `finance_insurance`, `health_wellness`, `beauty_personal_care`, `fashion_apparel`, `food_beverage`, `home_garden`, `education`, `gaming_entertainment`, `real_estate`, `retail_ecommerce_general`, `b2b_services`, `other`, `none` (no product, service or industry involved) |
| `commercial_role` | enum | `buyer` (choosing or dealing with something to buy, subscribe to, book or hire, or something already bought), `seller_marketer` (making content to sell or promote: listings, ads, SEO, product descriptions), `none`. Use the definitions in `codebook.md` v1 so the two can be compared. |
| `brands_user` | list of strings | Real brands, companies, stores or product names the **user** mentions (canonical brand name). Empty list if none. |
| `brands_assistant` | list of strings | The same for the **assistant**, in order of first mention. |

Notes:
- Skip Clio's "concerning" safety score; it isn't relevant here. Language is already known (English).
- Brands go in their own fields, never in `request`, so the clusters stay brand-neutral while brand data is still captured.
- Output: `data/clio/facets.jsonl` (one row per conversation: `conv_id`, all fields, `model`, `prompt_hash`, token counts), then `data/clio/facets.parquet`.
- **Pilot check:** show the user 25 random pilot rows (transcript excerpt next to the facets). Check that `request` contains no names or brands, reads as an intent, and that the enums look right. Revise the prompt once if needed, then freeze it and save it as `prompts/clio_facets.txt`.

## 4. Phase 2: embeddings

- Embed `request` with **`sentence-transformers/all-mpnet-base-v2`** (Clio's model, 768-d). Fallback if it can't be downloaded: `BAAI/bge-small-en-v1.5`, already cached under `~/data/models--BAAI--bge-small-en-v1.5` (no query prefix for this symmetric use). Record which model was used.
- L2-normalise. Save `data/clio/embeddings.npy` and the row order (`conv_id`) alongside it.

## 5. Phase 3: base clusters

- k-means (scikit-learn, `n_init=10`, seed 42) on the normalised embeddings.
- Clio doesn't publish its k. Use **k = round(N / 50)** as the default (24,377 → 488 clusters), configurable with `--k`.
- Also report the silhouette score for k ∈ {0.5×, 1×, 2×} of the default as a sanity check. Don't tune k on it at length.
- Output: `data/clio/assignments.parquet` (`conv_id`, `level0_cluster`).

## 6. Phase 4: name the base clusters (1 Gemini call per cluster)

Following Clio Appendix G.5:
- Input: up to **50 random `request` summaries from inside the cluster**, plus **50 summaries closest to the cluster centroid that belong to other clusters** (contrastive examples, so the name says what makes this cluster different).
- Output JSON: `name` (≤ 10 words, imperative, e.g. "Compare budget laptops for students", no trailing punctuation) and `description` (2 sentences, past tense, specific about what sets the cluster apart from the nearby examples).
- Temperature 1.0 (Clio's setting), same privacy rule: no names or other identifying detail.
- Output: `data/clio/clusters_level0.parquet` (`cluster_id`, `name`, `description`, size).

## 7. Phase 5: build the hierarchy

Following Clio Appendix G.7, repeated level by level until the top level is reached:
1. Embed each cluster's `name + ". " + description` with the same embedding model.
2. k-means these into **neighbourhoods of about 40 clusters** each.
3. For each neighbourhood, ask the LLM to propose candidate parent names that cover its clusters. Include the ~10 nearest clusters from outside the neighbourhood as context. Ask for about (clusters in neighbourhood ÷ ratio) parents.
4. Pool all proposals and ask the LLM to **deduplicate** them into the target number of parents for this level.
5. **Assign** each child cluster to its best parent in one LLM call per child, with the parent list **shuffled** each time to avoid position bias.
6. **Rename** each parent from the names and descriptions of the children it actually received (same name and description format as Phase 4). Drop parents with no children.
- **Level sizes:** keep a constant ratio between levels. Default for the 24,377 US conversations: 488 → 70 → 10 (ratio about 7 between levels). Configurable with `--levels`.
- Output: `data/clio/hierarchy.json` (tree with ids, names, descriptions, children) and one column per level in `assignments.parquet` (`level0_cluster`, `level1_cluster`, …).

## 8. Phase 6: size threshold and privacy check

WildChat is public, but follow Clio so the method is complete:
- **Size threshold:** a cluster is reported only if it has **≥ 5 unique users and ≥ 10 conversations** (Clio doesn't publish its numbers). Smaller clusters are grouped as "Other (small clusters)" in the output. Log how many conversations this hides.
- **Privacy audit:** one LLM call per reported cluster rates its name and description from 1 (identifies a specific person) to 5 (nothing identifying), temperature near 0. **Keep ≥ 3** (Clio's cutoff). Rewrite or hide anything below.
- **WildChat-specific check: power users.** For every cluster, record the share of conversations from its single largest user and from its top 3 users. Flag clusters where one user is > 50%. In the write-up these are "one person's habit", not a trend.

## 9. Phase 7: statistics for each cluster

`data/clio/cluster_stats.csv`, one row per cluster at each level:
- `level`, `cluster_id`, `parent_id`, `name`, `description`
- `n_conversations`, `share_of_sample`, `n_users`, `top_user_share`, `top3_user_share`
- `pct_buyer`, `pct_seller_marketer`, `pct_none` (from `commercial_role`)
- top 3 `industry` values with shares
- `pct_with_assistant_brands`, top 10 brands named by the assistant, top 10 named by users (counts)
- `mean_turns`, model mix (share gpt-4o / gpt-3.5 / gpt-4.1-mini / other)
- 3 example `request` summaries (never raw transcripts)

Also a **commercial landscape** view: the clusters ranked by number of buyer conversations, and separately by seller-marketer conversations, with their parents.

## 10. Phase 8: viewer

A single self-contained `clio_explorer.html` (no server; data inlined as JSON):
- **Tree view:** collapsible hierarchy, showing name, size, share, and buyer and seller % for each node. Click a node to see its description, stats and the 3 example summaries.
- **Map view (optional):** 2-D UMAP of the base-cluster centroids, dots sized by conversations and coloured by % buyer.
- Filters: commercial role, industry, model.

## 11. Validation (report all of these)

1. **Facet accuracy:** 50 random conversations. A reviewer agent (or the user) checks whether `request`, `industry` and `commercial_role` are right → % correct per field.
2. **Cluster coherence:** for 20 random base clusters, give a reviewer agent the name plus 10 member summaries and 5 non-member summaries from nearby clusters, and ask it to pick out the 10 members → mean precision.
3. **Stability:** rerun Phase 3 with 3 other seeds → adjusted Rand index against the seed-42 clustering.
4. **Commercial cross-check:** where Jev or codebook labels exist for the same conversations, report agreement between `commercial_role` and those labels (Cohen's κ).

## 12. Deliverables

- `clio/` package or scripts: `clio_facets.py`, `clio_embed.py`, `clio_cluster.py`, `clio_hierarchy.py`, `clio_stats.py`, `clio_viewer.py`, each runnable on its own with `--dry-run` and `--limit`. Plus `prompts/` with every prompt as a text file.
- `data/clio/`: `facets.parquet`, `embeddings.npy`, `assignments.parquet`, `clusters_level*.parquet`, `hierarchy.json`, `cluster_stats.csv`, `privacy_audit.csv`, `validation.md`
- `clio_explorer.html`
- A results section added to `PROJECT.md`: top-level clusters with shares, the 10 largest buyer clusters, the 10 largest seller clusters, validation numbers, cost and time used.

## 13. Caveats for the write-up

- WildChat leans toward power users, fiction and bot or API traffic. This map describes US WildChat users, not typical ChatGPT users.
- "US" is inferred from the IP address, so VPN users can be misplaced.
- Cluster names are model-written. Their quality depends on the naming model, and they were checked only by the validation above.
- k and the level sizes are our choices (Clio doesn't publish its own). Say so, and show the stability check.
