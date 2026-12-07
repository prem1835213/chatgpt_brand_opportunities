# Reviewer-agent waves

All conversation labelling after the Clio facet pass was done by Claude reviewer subagents (model: Claude Sonnet),
not by a paid API. Each wave below lists: what it decided, how many agents, how its inputs are regenerated, the
instructions file the agents read, and the exact task prompt each agent received (with `{i}` = its chunk number).

In the prompts, `{ROOT}` stands for the project folder and `{SCRATCH}` for a private scratch folder. Agents were told
to read every row themselves and never write keyword rules; code could only read inputs and write their decisions.
Every output was checked afterwards for row count, input order and allowed values (see each file's "Checks").

| Wave | File | Agents | Rows | Used for |
|---|---|---:|---:|---|
| 1 | `01_buyer_review.md` | 3 | 645 | Which Gemini-tagged buyers are genuine (537) |
| 2 | `02_latent_sample.md` | 4 | 390 | Estimate of untagged ("implicit") buyers |
| 3 | `03_screen.md` | 10 | 4,143 | Find every implicit buyer (996) |
| 4 | `04_code.md` | 24 | 1,533 | Full-transcript coding: question type, brands named / recommended, industry |
| 5 | `05_brand_recheck.md` | 1 | 80 | Resolve brand disagreements with Gemini's facet |
| 6 | `06_opportunity.md` | 5 | 1,533 | 0-3 brand-opportunity rating from the request alone |
| 7 | `07_opportunity_recheck.md` | 2 | 150 | Blind second rating (reliability) |
| 8 | `08_search_check.md` | 3 | 55 | Web-search intent check of the brand-moment tiers |
| 9 | `09_software.md` | 2 | 118 | How software recommendations are presented |

The Clio validation (50-conversation facet accuracy check, 20-cluster coherence check) also used reviewer agents;
their task and answer formats are defined in `code/clio_validate.py`.
