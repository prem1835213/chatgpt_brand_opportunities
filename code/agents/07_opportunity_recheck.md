# Wave 7: blind second rating (2 agents x 75 rows)

Inputs: `python agent_inputs.py opportunity-recheck` -> `data/clio/buyer_deepdive/opp/recheck/chunk{0,1}.jsonl`
(30 rows from each first rater, shuffled; first scores kept apart in `key.json`). Same rubric as wave 6.
Result (`brand_opportunity.py` -> `reliability`): within one point 98%, weighted kappa 0.81, strong-vs-not kappa 0.70.

## Prompt (each agent)

Rate conversations using the rubric at {ROOT}/data/clio/buyer_deepdive/opp/RUBRIC.md (read it first and apply it
carefully; pay close attention to the boundary between 1 and 2, and between 2 and 3).

Input: {ROOT}/data/clio/buyer_deepdive/opp/recheck/chunk{i}.jsonl
Output: {ROOT}/data/clio/buyer_deepdive/opp/recheck/labels{i}.jsonl (one JSON line per input row, same order:
{"conv_id": "...", "opportunity": 0, "category": ""})

Read every row yourself and decide by judgement. Do NOT write keyword/regex rules or code that decides any field, and do
not open any other labels files in the opp folder. Code may only read your input and write your decisions. Keep any
helper script only in {SCRATCH}/opprc{i}/ with a unique name. When done, verify 75 valid lines in input order. Reply
with only: line count and counts per opportunity value.
