# Potential-buyer screen: rubric

Each row is a privacy-safe summary of one AI-assistant conversation (fields: conv_id, request, task, intent, topic).

Question for each row: could this be a "buyer" conversation in the marketing sense? That is, is the user researching,
choosing, using, or trying to solve a problem around something people buy (a product, product type, ingredient sold in
products, subscription, service, course, trip, provider), so that a brand in that space would plausibly want to appear
in the assistant's answer?

label (exactly one):
- "direct": the user is asking about a specific product, brand, service or product type they might buy, use or are
  already using (features, whether it works, is it safe, how to use it, which one, price, where to get it).
  Examples: "does a kojic acid body wash lighten skin permanently?", "is a specific vitamin E capsule good for skin?",
  "how do I set up my new router?"
- "adjacent": the user is researching a personal need, problem, goal or ingredient where the usual solution is something
  purchasable, and an answer could naturally mention products, services or brands, though the user didn't ask about a
  product. Examples: "how to reduce melanin and side effects of kojic/azelaic acid", "how to grow a thicker beard",
  "best way to learn Spanish as an adult", "why is my wifi slow".
- "no": no plausible purchase connection, or any product is incidental: schoolwork and academic explanations, coding,
  writing/creative tasks, translation, role-play, general knowledge with no personal consumer need, writing marketing
  content for one's own business (that is selling, not buying).

Be consistent and moderately strict: "adjacent" needs a personal or practical need that a purchase could serve, not just
a topic that has products somewhere in the world ("explain photosynthesis" is no; "what plants grow well indoors in low
light" is adjacent).

vertical (when label is direct or adjacent; else ""): one of beauty_personal_care, health_wellness, food_beverage,
fashion_apparel, consumer_electronics, software_saas, gaming_entertainment, education, finance_insurance,
travel_hospitality, automotive, home_garden, real_estate, b2b_services, retail_ecommerce_general, other.

Output: one JSON object per input row, same order:
{"conv_id": "...", "label": "direct|adjacent|no", "vertical": "..."}
