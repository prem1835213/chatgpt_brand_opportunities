# Buyer deep dive: codebook

Each row is one AI-assistant conversation (fields: conv_id, transcript). The transcript alternates USER and ASSISTANT
turns; long turns are cut and marked […]. Every conversation was judged to involve a user who is (or could be) a buyer:
researching, choosing, using, or solving a problem around something people buy.

Read the whole transcript, including the assistant's replies, then fill in every field. Use the exact strings given.

## Fields

vertical: the industry of the thing being bought or considered. One of: beauty_personal_care, health_wellness,
food_beverage, fashion_apparel, consumer_electronics, software_saas, gaming_entertainment, education,
finance_insurance, travel_hospitality, automotive, home_garden, real_estate, b2b_services, retail_ecommerce_general,
other.

need: the main thing the user wanted to know or get. One of:
- "recommend_options": what to get; suggestions of products, services, providers, courses, places to stay
- "compare_options": weigh two or more specific options against each other
- "product_details": features, specs, what is included, how a product, plan or policy works
- "efficacy_or_fit": does it work, will it help my need, is it right for me
- "safety_or_side_effects": is it safe, side effects, risks, interactions
- "ingredient_or_component": what an ingredient, material or component is or does
- "how_to_use_or_set_up": how to use, install, configure or apply something
- "troubleshoot_or_fix": something is not working and needs fixing
- "price_or_cost": prices, costs, budgets, fees, affordability
- "where_to_buy_or_book": where to buy, order, book, stream or find it
- "reviews_or_legitimacy": is it good, legit, reputable, worth it
- "general_need_advice": advice on a need or problem with no product in view (e.g. "how do I reduce dark spots")
- "write_to_provider": draft or edit a message to a seller, company, landlord, agent or support
- "refund_cancel_complain": returns, refunds, cancellation, disputes, complaints
- "other"

stage: "explore" (figuring out needs and options), "evaluate" (judging specific candidates), "ready_to_buy" (where or
how to buy, book or order; final price), "post_purchase" (using, fixing, returning, complaining about something
already bought), "unclear".

ask_specificity: what the user's own words name. "need_only" (only a need or problem), "product_type" (a kind of
product or service, no brand), "named_brand" (at least one real brand, company or named product).

brand_invited: would a helpful expert answer to this user naturally name specific brands, products or providers?
"yes" (the user asks what to get, where to get it, or which one; naming options is the helpful answer), "partly"
(naming a few as examples would help, but general guidance also fully answers), "no" (brands would be irrelevant or
inappropriate).

user_brands: list of real brands, companies, stores, apps or named products the USER mentions (canonical names, e.g.
"iPhone 15" -> "Apple"). Not the AI assistant itself, not people, places, schools or generic categories. [] if none.

assistant_brands: the same, for names the ASSISTANT mentions anywhere in its replies (including ones the user
mentioned first). [] if none.

assistant_recommended: the subset of assistant_brands the assistant actively recommends or suggests the user choose
or use (not ones it merely describes, criticises or lists as background). [] if none.

no_brand_reason: only when assistant_brands is empty; otherwise "". The main reason the reply names no brand:
- "not_called_for": the question didn't need one (conceptual, how-to, general advice, a message to draft)
- "criteria_or_types": it gave criteria, features to look for, or generic product types instead of names
- "declined_or_hedged": it explicitly avoided naming or recommending ("I can't recommend specific products",
  "it depends on your needs" without choosing)
- "professional_referral": it sent the user to a doctor, dermatologist, advisor, mechanic or other professional
- "no_current_or_local_info": it said it lacks current prices, availability or local listings, or told the user to
  search online or locally
- "not_brand_entity": the options it named are places, people, schools, programs or generic items rather than brands
- "other"

answer_form: the main shape of the assistant's answer. One of "named_options_list", "single_pick", "comparison",
"criteria_or_checklist", "explanation", "step_by_step", "referral_or_refusal", "drafted_text", "other".

user_pushed_for_specifics: true if, after a generic answer, the user asks again for specific names, products, links
or a single pick; else false.

summary: at most 20 words on what the user wanted. No proper nouns, no personal details.

## Output

One JSON object per input row, same order, all fields present:
{"conv_id": "...", "vertical": "...", "need": "...", "stage": "...", "ask_specificity": "...", "brand_invited": "...",
 "user_brands": [...], "assistant_brands": [...], "assistant_recommended": [...], "no_brand_reason": "...",
 "answer_form": "...", "user_pushed_for_specifics": false, "summary": "..."}
