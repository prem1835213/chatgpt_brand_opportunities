# Software recommendations: how picked brands are presented

Each row is one AI-assistant conversation about software in which the assistant recommended at least one brand
(fields: conv_id, recommended = the brands another reviewer judged the assistant recommended, transcript).
Read the ASSISTANT replies in full and record how the recommendations were presented.

Fields:

- options_listed: integer, how many distinct products or services the assistant presented as options in its main
  recommending reply (count each named option once).
- format: "single_pick" (one clear choice), "ranked_list" (explicit order or "best overall" first),
  "unranked_list" (a list with no stated order), "best_for_segments" (options matched to use cases or user types,
  e.g. "best for beginners", "best free option"), "comparison_table", "other".
- crowned: the one brand the assistant singles out as the top or default choice, or "" if none.
- reasons: for each recommended brand, the reasons the assistant gives for it, as a list of tags from this set:
  "free_or_price", "ease_of_use", "features_or_capability", "privacy_or_security", "platform_compatibility",
  "integration_or_ecosystem", "popularity_or_reputation", "open_source", "performance_or_speed",
  "storage_or_limits", "support_or_community", "specific_use_case_fit", "none_given".
  Format: {"BrandName": ["tag", ...], ...} using the brand names as they appear in `recommended`.
- user_constraints: list of the constraints the USER stated that the answer had to meet, as short tags from:
  "free", "budget", "platform", "beginner", "privacy", "no_account", "specific_feature", "integration", "none".
- caveat: true if the assistant said its information may be out of date or told the user to check current
  pricing, features or availability; else false.

Output one JSON object per input row, same order:
{"conv_id": "...", "options_listed": 0, "format": "...", "crowned": "", "reasons": {}, "user_constraints": [],
 "caveat": false}
