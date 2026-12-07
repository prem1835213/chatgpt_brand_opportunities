# Wave 3: screening every candidate (10 agents x ~414 rows)

Inputs: `python buyer_deepdive_prep.py --screen` -> `data/clio/buyer_deepdive/screen/chunk{0..9}.jsonl`:
all 4,143 untagged conversations with a product category or any buyer among their 20 nearest neighbours
(summaries only). Instructions: `data/clio/buyer_deepdive/screen/RUBRIC.md` (same rubric as wave 2).
Outputs: `labels{i}.jsonl`. 996 judged direct or adjacent buyers. Agreement with wave 2 on the 260 overlapping
rows: 87% yes/no.

## Prompt (each agent)

Hand-label conversation summaries using the rubric in {ROOT}/data/clio/buyer_deepdive/screen/RUBRIC.md (read it first).

Input: {ROOT}/data/clio/buyer_deepdive/screen/chunk{i}.jsonl
Output: {ROOT}/data/clio/buyer_deepdive/screen/labels{i}.jsonl (one JSON line per input row, same order).

Read every row yourself and judge it. Do NOT write keyword/regex rules or any code that decides labels; code may only
read the input and write your decisions. Work in batches of about 70 rows (read, decide, append) so you keep full
attention on each row. When done, verify the output has exactly one valid JSON line per input row with conv_ids in input
order. Reply with only: line count, counts per label, and 2 borderline rows with your label.

## Checks
All ten files matched their chunk order and the counts each agent reported. (Two agents' helper scripts collided in a
shared scratch folder; each file was rebuilt by its own agent and verified. Later waves used one private folder per agent.)
