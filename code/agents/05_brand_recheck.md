# Wave 5: brand disagreements (1 agent, 80 rows)

Inputs: `python agent_inputs.py brand-recheck` -> `data/clio/buyer_deepdive/code/recheck.jsonl`: rows where Gemini's
facet listed an assistant brand but the wave-4 coder listed none, with a longer transcript (assistant turns up to 9,000
characters) and Gemini's candidate names. Output: `recheck_labels.jsonl` (42 rows had real brands; the rest were
schools, places, exam names or the assistant itself). `buyer_deepdive_analyze.py` applies these corrections.

## Prompt

You are resolving disagreements about which brands an AI assistant named. Read the codebook first:
{ROOT}/data/clio/buyer_deepdive/code/CODEBOOK.md (fields assistant_brands, assistant_recommended, no_brand_reason).

Input: {ROOT}/data/clio/buyer_deepdive/code/recheck.jsonl - 80 rows with conv_id, candidate_names (names another model
thought the ASSISTANT mentioned) and a longer transcript.
Output: {ROOT}/data/clio/buyer_deepdive/code/recheck_labels.jsonl, one JSON line per input row, same order:
{"conv_id": "...", "assistant_brands": [...], "assistant_recommended": [...], "no_brand_reason": "..."}

For each row, read the ASSISTANT turns of the transcript in full and decide by judgement:
- assistant_brands: real brands, companies, stores, apps, software or named products the ASSISTANT mentions. Check each
  candidate name actually appears in an assistant turn, and also add any other brand you find there. Exclude: the AI
  assistant itself or its maker when it only refers to itself (ChatGPT/OpenAI), people, places, universities, schools and
  degree programs, government bodies and research institutions, exam or curriculum names, generic categories. Fictional
  entities are excluded; real games, films and franchises are named products and count.
- assistant_recommended: the subset the assistant actively recommends or suggests the user choose or use.
- no_brand_reason: "" if assistant_brands is non-empty; otherwise one of the codebook reasons.

Do not write keyword rules or code that decides any field; code may only read the input and write your decisions. Keep
any helper script inside {SCRATCH}/recheck/ only. When done, verify 80 valid lines in input order and reply with only: how
many rows now have non-empty assistant_brands, and how many rows you excluded candidates from, by exclusion type
(school, AI self-reference, other).
