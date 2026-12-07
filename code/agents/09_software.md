# Wave 9: how software recommendations are presented (2 agents x 59 conversations)

Inputs: `python agent_inputs.py software` -> `data/clio/buyer_deepdive/software/chunk{0,1}.jsonl`: every software
conversation where the assistant recommended a brand (118), with transcripts (assistant turns up to 9,000 characters).
Instructions: `data/clio/buyer_deepdive/software/CODEBOOK.md` (options listed, format, crowned choice, reasons per
recommended brand, user constraints, out-of-date caveat). Used by `story_build.py`.

## Prompt (each agent)

Code AI-assistant conversations using the codebook at {ROOT}/data/clio/buyer_deepdive/software/CODEBOOK.md (read it first).

Input: {ROOT}/data/clio/buyer_deepdive/software/chunk{i}.jsonl (59 rows)
Output: {ROOT}/data/clio/buyer_deepdive/software/labels{i}.jsonl (one JSON line per input row, same order)

Read every assistant reply yourself and decide every field by judgement. Do NOT write keyword/regex rules or code that
decides any field; code may only read the input and write your decisions. Work in batches of about 10 conversations.
Keep any helper script only in {SCRATCH}/sw{i}/ with a unique name; never write anywhere else except your output file.
When done, verify 59 valid lines in input order with allowed values. Reply with only: line count, counts of format, and
the 5 most frequent reason tags.
