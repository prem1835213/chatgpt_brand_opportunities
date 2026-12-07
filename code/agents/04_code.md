# Wave 4: full-transcript coding (24 agents x ~64 conversations)

Inputs: `python buyer_deepdive_prep.py --code --per-chunk 64` -> `data/clio/buyer_deepdive/code/chunk{0..23}.jsonl`
(conv_id + transcript: user turns cut at 1,500 characters, assistant turns at 4,000, 9,000 in total, first 4 user turns).
Union = 537 genuine tagged buyers + 996 screened implicit buyers = 1,533 conversations (`union.csv`).
Instructions: `data/clio/buyer_deepdive/code/CODEBOOK.md` (vertical, need, stage, ask_specificity, brand_invited,
user_brands, assistant_brands, assistant_recommended, no_brand_reason, answer_form, user_pushed_for_specifics, summary).
Outputs: `labels{i}.jsonl`, aggregated by `buyer_deepdive_analyze.py` into `deepdive_rows.parquet`.

## Prompt (each agent)

Code AI-assistant conversation transcripts using the codebook at {ROOT}/data/clio/buyer_deepdive/code/CODEBOOK.md (read it fully first).

Input: {ROOT}/data/clio/buyer_deepdive/code/chunk{i}.jsonl (fields conv_id, transcript)
Output: {ROOT}/data/clio/buyer_deepdive/code/labels{i}.jsonl (one JSON line per input row, same order, every field present)

Rules:
- Read each transcript yourself, including the assistant's replies, and decide every field by judgement. Do NOT write
  keyword/regex rules or code that decides any field; code may only read the input and write your decisions.
- Work in batches of about 12 conversations: read them, decide, append to the output.
- Any helper script must live only in your own folder {SCRATCH}/code{i}/ with a unique name. Never create or run files
  elsewhere in the scratchpad, and never write to any other labels file.
- When done, verify the output has exactly one valid JSON line per input row, conv_ids in input order, and only allowed
  enum values. Reply with only: line count, counts of need, counts of no_brand_reason, and how many rows have a
  non-empty assistant_brands.

## Checks
All 1,533 rows valid (fields, enums, order; no_brand_reason empty exactly when assistant_brands is non-empty).
Brand presence agreed with Gemini's independent `brands_assistant` facet in 93% of rows; disagreements went to wave 5.
