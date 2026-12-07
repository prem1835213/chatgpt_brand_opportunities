# Search-intent check: instructions

Each input row is a privacy-safe summary of what a person asked an AI assistant (fields: id, summary).

For each row:

1. Write the search query this person would most likely type into a search engine to get the same help: 3-10 words,
   plain wording, no personal details, no brand names unless the summary itself is about a specific named product
   type (keep it generic, e.g. "a specific vitamin E capsule" -> "vitamin e capsule skin lightening").
2. Run the query with the WebSearch tool (mode "standard").
3. Label each of the top organic results (up to 8) as one of:
   - "commercial": a product or service listing, store or retailer page, brand or vendor page, a "best X" / "top X"
     product roundup or buying guide, product review or comparison, price comparison, booking site, course or app
     store listing.
   - "informational": an explanation, how-to guide, encyclopedia, medical, government or academic information, news,
     a forum thread that is not about choosing or buying something.
   - "other": anything else (e.g. a video with unclear purpose, a dead result).
4. Judge the query's overall intent from the results: "commercial" (mostly commercial results), "mixed", or
   "informational" (mostly informational results).

Output one JSON object per input row, same order:
{"id": "...", "query": "...", "commercial": 0, "informational": 0, "other": 0, "intent": "commercial|mixed|informational",
 "top": [{"title": "...", "domain": "...", "label": "commercial|informational|other"}]}
