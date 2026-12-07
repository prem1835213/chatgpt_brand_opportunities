# Wave 6: brand-opportunity rating (5 agents x ~307 rows)

Inputs: `python agent_inputs.py opportunity` -> `data/clio/buyer_deepdive/opp/chunk{0..4}.jsonl`
(conv_id, request, summary, need, industry; no assistant text, so the answer cannot bias the rating).
Instructions: `data/clio/buyer_deepdive/opp/RUBRIC.md` (opportunity 0-3 + product category).
Outputs: `labels{i}.jsonl`, used by `brand_opportunity.py`. A brand moment (the "expected" tier) = opportunity 3 here
AND brand_invited = "yes" from the wave-4 transcript coder.

## Prompt (each agent)

Rate conversations using the rubric at {ROOT}/data/clio/buyer_deepdive/opp/RUBRIC.md (read it first).

Input: {ROOT}/data/clio/buyer_deepdive/opp/chunk{i}.jsonl
Output: {ROOT}/data/clio/buyer_deepdive/opp/labels{i}.jsonl (one JSON line per input row, same order)

Read every row yourself and decide by judgement. Do NOT write keyword/regex rules or code that decides any field; code
may only read the input and write your decisions. Work in batches of about 50 rows. Keep any helper script only in
{SCRATCH}/opp{i}/ with a unique name; never write anywhere else except your output file. When done, verify one valid
JSON line per input row in input order with opportunity in 0-3. Reply with only: line count and counts per opportunity value.
