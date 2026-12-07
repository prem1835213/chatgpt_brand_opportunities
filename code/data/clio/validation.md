# Clio validation (main)

## 1. Facet accuracy

50 conversations checked by a reviewer agent.

| Field | % correct |
|---|---:|
| request | 98% |
| industry | 96% |
| commercial_role | 100% |

Reviewer notes on errors:

- `1689441`: general startup/business question, not a specific software product; should be none
- `2265786`: omits that the main ask was to write a 500-600 word essay; only mentions rephrasing
- `240419`: fan-fiction synopsis based on a TV show; fan content should be gaming_entertainment

## 2. Cluster coherence

20 base clusters; reviewer picked the 10 members out of 15 (5 from nearby clusters). Mean precision **80%** (chance = 67%).

## 3. Stability

k-means (k=487) rerun with other seeds; adjusted Rand index vs seed 42: seed 1: 0.5331, seed 2: 0.5253, seed 3: 0.5363

## 4. Commercial cross-check

Not available: no Jev or codebook labels exist for these conversations (codebook reset 2026-12-05).
