# Brand-opportunity rating: rubric

Each row describes one AI-assistant conversation by what the USER wanted (fields: conv_id, request, summary, need,
industry). Judge only the user's question, not what the assistant answered: would a helpful expert answer to this user
naturally name specific brands, products, services, stores, apps or providers?

opportunity (integer 0-3):
- 3 = the brand IS the answer: the user asks what to get, which one, where to buy or book, or for named options
  ("best budget laptop for college", "which VPN extensions are like X", "where can I stream this film").
- 2 = a product or service would materially help: the user has a practical need that people usually meet by buying or
  using something, and naming 1-3 options would make the answer clearly more useful, though they didn't ask for one
  ("help me work out my daily macros" -> a tracking app; "how do I start investing" -> brokerages; "how to back up
  my videos safely" -> backup services; "roadmap to learn accounting" -> courses; "cost of chainsaw spare parts" ->
  parts retailers; "is it safe to sleep near my 3D printer" -> fume extractors).
- 1 = a brand could appear only as an incidental example; general guidance fully answers ("why vitamins matter",
  "make a monthly menu", "how to be more organised").
- 0 = brands would be irrelevant or inappropriate: drafting a message to a seller or landlord, legal or medical facts
  about the user's own situation, prescription side effects or interactions, schoolwork, pure calculation, in-game
  values, chit-chat.

category: when opportunity >= 1, the kind of product or service that could be named, as a short generic noun phrase
of 2-4 words, no brand names ("calorie tracking app", "online accounting course", "cloud backup service", "budget
laptop", "auto parts retailer", "hotel booking site"). Use the most common everyday name for the category so that
similar rows read alike. "" when opportunity is 0.

Output: one JSON object per input row, same order: {"conv_id": "...", "opportunity": 0, "category": ""}
