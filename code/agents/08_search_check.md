# Wave 8: web-search intent check (3 agents, 55 conversations)

Inputs: `python agent_inputs.py search-check` -> `data/clio/buyer_deepdive/serp/chunk{0,1,2}.jsonl`
(15 conversations from each tier - expected, likely, could - plus 10 with opportunity 0-1; tiers hidden in `key.csv`).
Instructions: `data/clio/buyer_deepdive/serp/RUBRIC.md`. Agents wrote a plain search query per summary, ran it with a
web-search tool and labelled the top organic results commercial / informational / other.
Result: commercial share of results 77% (expected) vs 25% (likely), 32% (could), 20% (baseline).

## Prompt (each agent)

Follow the instructions in {ROOT}/data/clio/buyer_deepdive/serp/RUBRIC.md (read it first).

Input: {ROOT}/data/clio/buyer_deepdive/serp/chunk{i}.jsonl
Output: {ROOT}/data/clio/buyer_deepdive/serp/results{i}.jsonl (one JSON line per input row, same order)

Use the WebSearch tool for every row. Write the query and label every result yourself by judgement; do not write keyword
rules or code that decides labels. Do not open any other files in the serp folder. Keep any helper script only in
{SCRATCH}/serp{i}/ with a unique name. When done, verify one valid JSON line per input row in input order. Reply with
only: line count and counts of intent.
