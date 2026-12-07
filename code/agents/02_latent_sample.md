# Wave 2: stratified sample of untagged conversations (4 agents, 390 rows)

Inputs: `python agent_inputs.py neighbours` then `python agent_inputs.py latent-sample`
-> `data/clio/latent_buyer/chunk{0..3}.jsonl`, `sample_key.csv`, `strata_sizes.json`.
350 untagged conversations drawn from five strata (product category yes/no x share of buyers among the 20 nearest
neighbours), plus 40 tagged buyers as a blind control. Agents saw neither the tag nor the stratum.
Outputs: `labels{i}.jsonl`; combined with the key in `labels_all.csv`. The stratified estimate is computed in
`clio_report_data.py` (`latent_buyers`): about 1,065 +/- 232 implicit buyers; 90% of the controls judged buyers.

## Prompt (each agent)

You are hand-labelling privacy-safe summaries of AI-assistant conversations. Read every row yourself and judge it. Do
NOT write a keyword/regex script or any code that assigns labels; you may use a script only to read the input and write
the output.

Question for each row: could this be a "buyer" conversation in the marketing sense? That is, is the user researching,
choosing, using, or trying to solve a problem around something people buy (a product, product type, ingredient sold in
products, subscription, service, course, trip, provider), so that a brand in that space would plausibly want to appear
in the assistant's answer?

Input: {ROOT}/data/clio/latent_buyer/chunk{i}.jsonl (fields conv_id, request, task, intent, topic).
Output: {ROOT}/data/clio/latent_buyer/labels{i}.jsonl, one JSON object per input row, same order:
{"conv_id": "...", "label": "<label>", "vertical": "<vertical>"}

[label and vertical definitions: identical to `data/clio/buyer_deepdive/screen/RUBRIC.md`]

When done, verify the output has one valid JSON line per input row with conv_ids in input order, then reply with only:
line count, counts per label, and 3 borderline rows with the label you chose.
