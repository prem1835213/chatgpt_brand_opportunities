# Wave 1: review of Gemini-tagged buyers (3 agents x 215 rows)

Inputs: `python agent_inputs.py buyer-review` -> `data/clio/buyer_labels/chunk{0,1,2}.jsonl`
(conv_id, request, task, intent, industry, product_category; Gemini summaries, no user text).
Outputs: `data/clio/buyer_labels/labels{i}.jsonl`. Used by `clio_report_data.py` (`load_buyer_labels`): `is_buyer`
keeps 537 of 645 as genuine buyers.

## Prompt (each agent)

You are hand-labelling short, privacy-safe summaries of AI-assistant conversations in which the user was tagged as a
"buyer" (choosing, buying, booking, or dealing with something they bought). Read every row yourself and judge it. Do NOT
write a keyword/regex script or any code that assigns labels: the point is human-quality judgement. You may use a script
only to read the input and write the output file.

Input: {ROOT}/data/clio/buyer_labels/chunk{i}.jsonl (215 rows; fields conv_id, request, task, intent, industry, product_category).
Output: {ROOT}/data/clio/buyer_labels/labels{i}.jsonl, one JSON object per input row, same order, exactly 215 lines:
{"conv_id": "...", "primary": "<label>", "secondary": ["<label>", ...], "stage": "<stage>", "is_buyer": true|false}

primary = the main thing the user asked for; secondary = up to 2 other labels that clearly also apply (often empty).
Labels (use these exact strings):
- "Recommend options": asks what to get / best X for a need, open-ended suggestions of products, services, courses, places
- "Compare specific options": weighs two or more named or specific options against each other (A vs B, which of these)
- "Price, cost or affordability": prices, costs, budgets, fees, deals, can I afford it, cost estimates
- "Reviews, reputation or legitimacy": is X good / worth it / legit / safe / reliable, what do people say
- "Product or plan details": features, specs, what is included, how a product, plan, policy or service works, eligibility
- "Where to buy or book": which store/site/provider sells it, availability, how to order or book
- "Set up, use or fix something bought": installing, configuring, using, troubleshooting a product or service they have or will have
- "Refund, cancel or complain": returns, refunds, cancellation, billing disputes, complaints, warranty claims
- "Write to a seller or provider": draft/edit a message, email, review or complaint addressed to a company, seller, landlord, agent or support
- "Other": none of the above

stage (one): "explore" (figuring out needs/options, early research), "evaluate" (comparing, judging specific options,
checking reviews or prices of candidates), "purchase" (ready to buy/book: where, how to order, final price,
negotiating), "post_purchase" (using, fixing, returning, complaining about something already bought), "unclear".

is_buyer: false if, on reading, the user is not really acting as a buyer of anything (e.g. homework, coding with no
product choice, writing fiction); true otherwise.

Work in batches of about 40 rows: read them, decide, append to the output. When done, verify the output has 215 valid
lines whose conv_ids match the input order, then reply with only: the line count, counts per primary label, counts per
stage, the number of is_buyer=false, and 3 rows you found hardest with the label you chose.

## Checks
Order and count matched for all three files; 24 labels re-read by hand (about 22 correct).
