# When AI Names Brands

When someone is shopping, how often does an AI assistant name a brand, and what decides whether it does? This
project reads 24,367 US conversations from WildChat, a public dataset of ChatGPT logs, to find out.

**Live site:** https://prem1835213.github.io/chatgpt_brand_opportunities/

## Goals

The starting question was open-ended: what do real AI conversations reveal that could shape how brands show up
in AI answers? That became five goals.

1. **Map what people use the chatbot for.** Build a Clio-style topic map of every US conversation, so that claims
   about buyers sit inside the full picture of how people use AI.
2. **Find everyone who is buying, not only those who say so.** Start from the conversations tagged as buyers. Then
   find the implicit buyers: people researching something they would buy, without sounding like shoppers.
3. **Measure what the assistant does for them.** Read every buyer transcript and record which brands the user
   named, which the assistant named, and which it actually recommended, by question type and by industry.
4. **Separate "could" from "should".** A missing brand is only a gap if a brand belongs in the answer. Define brand
   moments, where a recommendation is the expected answer, and test that definition with blind second ratings and
   real web searches.
5. **Turn it into guidance for marketers.** Say which industries get brands and why, and where a brand can still
   win.

Every number can be rebuilt from the included code, prompts and reviewer-agent outputs.

## What we found

- **Buying is a small share of AI use, but bigger than it looks.** 2.6% of conversations are tagged as buying.
  Adding 996 implicit buyers brings it to 6.3% (1,533 conversations).
- **How people ask matters more than what they ask about.** In brand moments ("what should I get?", "where can I
  book it?"), 82% of answers recommend a brand. In all other buyer conversations, 14% do.
- **Some questions almost never get a brand.** "Tell me about this product" gets a recommendation 4% of the time,
  and "Does it work? Is it safe?" 5%.
- **Health is the starkest case.** 7% of 127 health conversations got a brand recommendation, and only 3 were brand
  moments. One answer in seven sends the user to a professional instead.
- **In software, every brand is in the list.** A software brand-moment answer names a median of 7 products and
  makes a single pick 6.5% of the time. In head-to-head comparisons the assistant names the brands 96% of the time
  but picks one only 12% of the time.

## What is in this repo

Every page is one self-contained file with its data built in. Open them on the live site, or download the repo and
open `index.html` in a browser. Nothing is fetched except optional web fonts.

| File | What it is |
|---|---|
| `story.html` | The findings, as an interactive narrative |
| `methods.html` | The full method with workflow diagrams, and which method backs each claim |
| `clio_explorer.html` | The Clio topic map of all 24,367 US conversations: 487, then 70, then 10 clusters (8 MB) |
| `journey.html` | The inquiry journey: the questions asked, the turning points and the dead ends |
| `code/` | A runnable copy of the project: scripts, prompts, reviewer-agent instructions and derived data. `code/README.md` covers setup and how to reproduce every number. |

## How it was done

- **Data.** A subsample of WildChat-4.8M, cleaned: English only, de-duplicated, at most 20 conversations per user.
  The analysis uses all 24,367 conversations from 13,203 US users (2023 to 2025).
- **Topic map.** Anthropic's [Clio](https://www.anthropic.com/research/clio) method, run with Gemini 3.8 Flash: a
  structured, privacy-preserving summary of each conversation, then embeddings, k-means and a three-level cluster
  hierarchy.
- **Buyer analysis.** Claude reviewer agents, in nine waves: check the tagged buyers, find implicit buyers, read
  every buyer transcript, and rate each request for brand opportunity.
- **Checks.** A blind second rating agreed within one point 98% of the time (weighted kappa 0.81). In a web-search
  test, 77% of results for brand-moment questions were commercial, against 20 to 32% for other questions.
- **Caveats.** These are older ChatGPT models and self-selected users of a free chatbot. Several industries have only
  a few dozen conversations, so industry-level rates are directional.
