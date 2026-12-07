#!/usr/bin/env python3
"""
Aggregates for the Clio findings report (clio_report.html). No API calls.

Derives three rule-based labels from the Gemini facets (task, request, intent):
  use_type   what the user asked the AI to do (from the task's leading verb), in 6 groups
  deliverable  for generation tasks, the kind of text produced
  purpose      for information-seeking tasks, why the user wanted to know
  buyer_ask    for buyer conversations, what the buyer asked (multi-label)
and a campaign flag for the software-testing blog pipeline (see PROJECT.md).

    .venv/bin/python clio_report_data.py            # writes data/clio/report_data.json
    .venv/bin/python clio_report_data.py --samples  # also prints labelled samples for checking
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from clio_common import SEED, run_dir
from clio_stats import model_family

# ---------------------------------------------------------------- use type (task verb)
GROUPS = {
    "Generate": ["Write new content", "Write code"],
    "Rework text": ["Translate", "Summarize", "Edit or rewrite", "Extract or classify"],
    "Seek information": ["Explain a concept", "Answer set questions", "Look up facts", "Solve or calculate"],
    "Fix a problem": ["Debug or troubleshoot"],
    "Analyze or advise": ["Analyze or evaluate", "Advise or recommend"],
    "Converse or role-play": ["Role-play or chat"],
}
GROUP_OF = {t: g for g, ts in GROUPS.items() for t in ts}

CODE = re.compile(r"\b(code|coding|python|javascript|typescript|java|c\+\+|c#|sql|regex|html|css|function|"
                  r"program|api|script in|bash|shell|powershell|vba|excel formula|formula|react|node|django|"
                  r"flask|class|method|algorithm|query|database|app|application|website|webpage|plugin|"
                  r"unity|lua|dockerfile|kubernetes|terraform|json|xml|yaml|compile|library|module|"
                  r"component|endpoint|backend|frontend|android|ios|swift|kotlin|rust|golang|php|"
                  r"matlab|r script|latex|arduino|discord bot|bot)\b")
CODE_SCRIPT = re.compile(r"\b(python|bash|shell|powershell|lua|autohotkey|google apps|batch|js|node)\b.*\bscript\b|"
                         r"\bscript\b.*\b(automate|automation|to (scrape|download|rename|parse))")
VERBS = {
    "Translate": "translate transliterate",
    "Summarize": "summarize summarise condense synthesize recap",
    "Edit or rewrite": "rewrite rephrase proofread edit paraphrase shorten expand format reformat convert "
                       "correct revise improve simplify reword polish refine restructure modify adjust "
                       "update humanize enhance tailor adapt transform fix-grammar check",
    "Extract or classify": "extract classify categorize categorise tag parse label sort organize organise "
                           "map match filter detect",
    "Explain a concept": "explain define describe clarify interpret discuss elaborate teach",
    "Answer set questions": "answer",
    "Look up facts": "list identify state give tell name find search retrieve confirm lookup look recall "
                     "share fetch locate check-fact",
    "Solve or calculate": "solve calculate compute determine derive estimate prove convert-units",
    "Debug or troubleshoot": "debug troubleshoot fix diagnose resolve repair",
    "Analyze or evaluate": "analyze analyse evaluate assess review rate critique grade score judge "
                           "compare validate verify examine audit test interpret-data",
    "Advise or recommend": "recommend suggest advise guide recommend-options plan help-choose",
    "Role-play or chat": "continue respond roleplay role adopt greet acknowledge chat engage play act "
                         "pretend simulate converse reply introduce participate maintain",
    "Write new content": "write generate create draft compose brainstorm design outline develop produce "
                         "craft build make complete come invent propose construct prepare imagine "
                         "implement refactor",
}
VERB_TO = {v: t for t, vs in VERBS.items() for v in vs.split()}


def use_type(task: str, l2: str) -> str:
    t = (task or "").lower().strip()
    v = (re.match(r"[a-z]+", t) or [""])[0]
    codey = bool(CODE.search(t) or CODE_SCRIPT.search(t)) and "role-play" not in t and "story" not in t
    if v in ("continue",) and not re.search(r"role|chat|dialogue|conversation|game|adventure", t):
        return "Write new content"
    if v in ("provide", "offer", "give") and re.search(r"advice|guidance|recommend|suggest|tips|feedback|"
                                                        r"support|reassurance|encouragement|strateg", t):
        return "Advise or recommend"
    if v == "provide" and re.search(r"translation|transcription|summary|rewrite", t):
        return "Edit or rewrite" if "translation" not in t else "Translate"
    if v == "provide":
        return "Look up facts"
    if v in ("complete",) and re.search(r"question|quiz|test|cloze|exercise|worksheet|problem|proof", t):
        return "Solve or calculate"
    if v in ("modify", "refactor", "implement", "complete", "update", "convert", "build", "create",
             "write", "generate", "develop", "design", "optimize", "extend", "add") and codey:
        return "Write code"
    if v in ("optimize", "add", "extend") and not codey:
        return "Edit or rewrite"
    if v == "explain" and codey and re.search(r"error|bug|issue|why .* (fail|not work)", t):
        return "Debug or troubleshoot"
    return VERB_TO.get(v, "Other or unclear")


# ---------------------------------------------------------------- deliverable (generation)
DELIVERABLES = [
    ("Blog post or article", r"\bblog|\barticle|newsletter"),
    ("SEO keywords or metadata", r"\bseo\b|keyword|meta description|hashtag|\btags\b"),
    ("Product listing or description", r"product (description|title|listing|name)|listing|e-?commerce"),
    ("Social media post", r"social media|tweet|instagram|caption|tiktok|linkedin|facebook|youtube|\bpost\b"),
    ("Email or letter", r"\bemail|\be-mail|\bletter\b|message to|cover letter"),
    ("Image prompt or visual concept", r"\bimage|\bprompt|midjourney|\bvisual|illustration|poster|\blogo|\bart\b|"
                                       r"artwork|painting|\bphoto"),
    ("Story or fiction", r"stor(y|ies)|fiction|narrative|chapter|\bscenes?\b|\bplot|fanfic|fan fiction|episode|"
                         r"crossover|worldbuilding|backstory|\blore\b|alternate history|role-play"),
    ("Script or dialogue", r"\bscripts?\b|screenplay|dialogue|\bsketch|\bskit"),
    ("Poem or lyrics", r"\bpoem|\bsong|lyric|\brap\b|haiku|limerick|\bverses?\b|rhym"),
    ("Essay or academic writing", r"essay|paper|thesis|research|literature review|assignment|"
                                  r"discussion|report|case study|abstract|dissertation|analysis"),
    ("Bio or profile", r"\bbio\b|biograph|profile|about me|introduction|persona"),
    ("Name, title or slogan", r"\bnames?\b|title|slogan|tagline|headline|catchphrase"),
    ("Resume or job material", r"resume|résumé|\bcv\b|job description|interview"),
    ("Speech or presentation", r"speech|presentation|slide|toast|eulogy|pitch"),
    ("Review or testimonial", r"review|testimonial"),
    ("Questions or quiz", r"question|quiz|trivia|riddle|test items|flashcard"),
    ("Plan, outline or list", r"\bplan|schedule|itinerary|roadmap|outline|\blists?\b|checklist|agenda|routine|"
                              r"recipe|\bmenu|\bguide|\bsteps"),
    ("Joke or meme", r"\bjokes?\b|\bmemes?\b|\bpuns?\b|humor|humour|funny"),
    ("Text from supplied notes", r"descriptive text|text (passage )?(based on|from)|based on provided|"
                                 r"text passage|character description"),
    ("Name, title or slogan", r"nickname|handle|username"),
    ("Other marketing copy", r"marketing|promotional|\bads?\b|advert|bullet points|metadata|copy\b"),
    ("Email or letter", r"\breply|response message|\bmessage"),
    ("Script or dialogue", r"commentary"),
    ("Ideas or concepts", r"\bideas?\b|brainstorm|concept"),
]


def deliverable(task: str) -> str:
    t = (task or "").lower()
    for name, pat in DELIVERABLES:
        if re.search(pat, t):
            return name
    return "Other text"


# ---------------------------------------------------------------- purpose (information seeking)
PURPOSES = [
    ("Schoolwork or exam", r"homework|assignment|exam|quiz|test|course|class\b|coursework|school|"
                           r"grade|academic|study|studying|lecture|textbook|worksheet|problem set|"
                           r"university|college|student|answer .*questions|educational"),
    ("Job or business task", r"\bwork\b|job|business|professional|client|company|career|employer|"
                             r"workplace|interview|project|report|team|manager|customer|startup|market"),
    ("Health or personal life", r"health|medical|symptom|medication|diet|fitness|relationship|"
                                r"personal|emotional|mental|family|pregnan|pain|wellbeing|well-being|legal|"
                                r"rights|immigration|visa|finances|tax|budget"),
    ("Practical how-to", r"how to|set up|setup|install|configure|use a|use an|use the|using|make a|"
                         r"cook|recipe|repair|fix|perform|operate|play|build|create|travel|plan"),
    ("Curiosity or general knowledge", r"curiosity|curious|interest|general knowledge|understand|learn|"
                                       r"know|explore|satisfy|trivia|fun|clarify|meaning"),
]


def purpose(intent: str, request: str) -> str:
    t = f"{intent} || {request}".lower()
    for name, pat in PURPOSES:
        if re.search(pat, (intent or "").lower()):
            return name
    for name, pat in PURPOSES:
        if re.search(pat, t):
            return name
    return "Other or unclear"


# ---------------------------------------------------------------- buyer asks (multi-label)
BUYER_ASKS = [
    ("Fix or set up something they own", r"troubleshoot|fix|set ?up|install|configure|not working|"
                                         r"error|issue|problem|broken|connect|activate|reset|update|"
                                         r"repair|won't|doesn't|stopped|how to use|using (a|an|their|the)"),
    ("Return, refund, cancel or complain", r"refund|return|cancel|complain|complaint|dispute|warranty|"
                                           r"chargeback|customer (service|support)|claim|compensation|"
                                           r"unsubscribe|terminate|billing|charged|overcharg"),
    ("Recommend options", r"recommend|suggest|best|top \d|options|alternatives|which .*(to buy|should)|"
                          r"choose|pick|looking for|ideas for|good .* for|find (a|an|some)"),
    ("Compare options", r"compar|versus|\bvs\.?\b|difference between|better|pros and cons|or a\b"),
    ("Price, cost or deals", r"price|pricing|cost|cheap|budget|afford|deal|discount|coupon|how much|"
                             r"fee|inexpensive|value for money|under \$|\$\d"),
    ("Reviews, reputation or legitimacy", r"review|reputation|legit|scam|trust|reliab|rating|worth it|"
                                          r"is it safe|quality of"),
    ("Product details or specs", r"spec|feature|information about|details (about|of)|what is|how does|"
                                 r"capabilit|compatib|ingredient|size|dimension|battery|explain .* (plan|policy|coverage)"),
    ("Where to buy or book", r"where (to|can)|store|retailer|availability|in stock|near|book|booking|"
                             r"reserve|order|purchase from|buy from|hotel|flight|rental"),
    ("Write to a seller or provider", r"(write|draft|compose).*(email|letter|message|review|complaint)|"
                                      r"negotiat"),
]


def buyer_asks(request: str, task: str, intent: str) -> list[str]:
    t = f"{task} || {request} || {intent}".lower()
    return [n for n, p in BUYER_ASKS if re.search(p, t)] or ["Other"]


BUYER_LABELS = ["Recommend options", "Compare specific options", "Price, cost or affordability",
                "Reviews, reputation or legitimacy", "Product or plan details", "Where to buy or book",
                "Set up, use or fix something bought", "Refund, cancel or complain",
                "Write to a seller or provider", "Other"]


def load_buyer_labels():
    files = sorted((run_dir("main") / "buyer_labels").glob("labels*.jsonl"))
    if len(files) < 3:
        return None
    lab = pd.DataFrame([json.loads(l) for f in files for l in f.open() if l.strip()])
    lab["conv_id"] = lab.conv_id.astype(str)
    bad = set(lab.primary) - set(BUYER_LABELS)
    assert not bad, f"unknown labels {bad}"
    lab["secondary"] = lab.secondary.map(lambda L: [x for x in (L or []) if x in BUYER_LABELS][:2])
    return lab.drop_duplicates("conv_id")


# ---------------------------------------------------------------- helpers
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return round(100 * (c - h), 1), round(100 * (c + h), 1)


def pct(s: pd.Series) -> float:
    return round(float(s.mean()) * 100, 1)


def load():
    out = run_dir("main")
    fac = pd.read_parquet(out / "facets.parquet")
    asg = pd.read_parquet(out / "assignments.parquet")
    tree = json.loads((out / "hierarchy.json").read_text())
    name = {k: v["name"] for k, v in tree["nodes"].items()}
    df = asg.merge(fac, on="conv_id")
    for lv in (0, 1, 2):
        df[f"L{lv}"] = df[f"level{lv}_cluster"].map(name)
    df["fam"] = df.chat_model.map(model_family)
    for c in ("brands_user", "brands_assistant", "brands_recommended"):
        df[c] = df[c].map(json.loads)
    df["blvck"] = df.brands_user.map(lambda L: any("blvck" in b.lower() for b in L)) | \
        df.brands_assistant.map(lambda L: any("blvck" in b.lower() for b in L))
    # The software-testing blog pipeline: the blvck.ai-named conversations plus the same template
    # with the brand withheld (promotional posts for an AI testing tool, Aug 2024 - Jan 2025).
    testing = df.request.str.contains(r"testing (?:tool|platform|company|solution|service)|api testing|"
                                      r"test automation|automated testing|ai[- ]powered .*test", case=False)
    df["campaign"] = df.blvck | (testing & (df.commercial_role == "seller_marketer"))
    df["use_type"] = [use_type(t, l2) for t, l2 in zip(df.task, df.L2)]
    df["use_group"] = df.use_type.map(GROUP_OF).fillna("Other or unclear")
    df["deliverable"] = df.task.map(deliverable)
    df["purpose"] = [purpose(i, r) for i, r in zip(df.intent, df.request)]
    df["month"] = df.timestamp.dt.tz_convert(None).dt.to_period("Q").astype(str)
    return df, tree


def vc(s: pd.Series, n=None) -> list[dict]:
    v = s.value_counts()
    tot = int(v.sum())
    v = v.head(n) if n else v
    return [{"k": str(k), "n": int(c), "p": round(100 * c / tot, 1)} for k, c in v.items()]


def build(df: pd.DataFrame, tree: dict) -> dict:
    N = len(df)
    D: dict = {"N": N, "users": int(df.user_id.nunique()),
               "period": [str(df.timestamp.min().date()), str(df.timestamp.max().date())]}

    # 1. Conversation types: cluster hierarchy shares (L2 with its L1 children)
    l2 = []
    for c2, g2 in df.groupby("level2_cluster"):
        kids = [{"k": tree["nodes"][c1]["name"], "id": c1, "n": len(g1),
                 "buyer": pct(g1.commercial_role == "buyer"),
                 "seller": pct(g1.commercial_role == "seller_marketer"),
                 "templ": pct(g1.automated_or_templated)}
                for c1, g1 in g2.groupby("level1_cluster")]
        kids.sort(key=lambda r: -r["n"])
        l2.append({"k": tree["nodes"][c2]["name"], "id": c2, "n": len(g2), "p": round(100 * len(g2) / N, 1),
                   "buyer": pct(g2.commercial_role == "buyer"), "seller": pct(g2.commercial_role == "seller_marketer"),
                   "templ": pct(g2.automated_or_templated), "camp": int(g2.campaign.sum()),
                   "templ_n": int((g2.automated_or_templated & ~g2.campaign).sum()),
                   "human_n": int((~g2.automated_or_templated & ~g2.campaign).sum()),
                   "kids": kids})
    l2.sort(key=lambda r: -r["n"])
    D["l2"] = l2
    D["intent_cat"] = vc(df.intent_category)
    D["mode"] = vc(df.interaction_mode)
    D["role"] = vc(df.commercial_role)
    D["templated"] = pct(df.automated_or_templated)
    D["explicit"] = pct(df.explicit_content)
    D["dissat"] = pct(df.user_dissatisfied)

    # 2. Use types
    D["use_group"] = vc(df.use_group)
    human = df[~df.automated_or_templated & ~df.campaign]
    D["human_n"] = len(human)
    D["use_group_human"] = vc(human.use_group)
    D["l2_human"] = {tree["nodes"][c]["name"]: round(100 * len(g) / len(human), 1)
                     for c, g in human.groupby("level2_cluster")}
    D["role_human"] = vc(human.commercial_role)
    D["use_type"] = [{**r, "g": GROUP_OF.get(r["k"], "Other or unclear")} for r in vc(df.use_type)]
    D["groups"] = GROUPS
    # use group x intent category (row %), and per group stats
    ct = pd.crosstab(df.use_group, df.intent_category, normalize="index").round(3) * 100
    D["use_x_intent"] = {g: {k: round(float(v), 1) for k, v in row.items()} for g, row in ct.iterrows()}
    D["use_stats"] = [{"k": g, "n": len(x), "dissat": pct(x.user_dissatisfied), "templ": pct(x.automated_or_templated),
                       "turns": round(float(x.n_turns.mean()), 2), "multi": pct(x.n_turns > 1),
                       "iter": pct(x.interaction_mode == "task_iteration"),
                       "buyer": pct(x.commercial_role == "buyer"), "seller": pct(x.commercial_role == "seller_marketer")}
                      for g, x in df.groupby("use_group")]
    D["use_stats"].sort(key=lambda r: -r["n"])
    # use groups over time (quarter), with and without the campaign
    q = df[df.month >= "2023Q2"]
    D["use_by_q"] = {"q": sorted(q.month.unique().tolist()),
                     "rows": {g: [pct(x.use_group == g) for _, x in q.groupby("month")] for g in GROUPS},
                     "n": [int(len(x)) for _, x in q.groupby("month")]}

    # 3. Generation breakdown
    gen = df[df.use_type == "Write new content"]
    rows = []
    for k, g in gen.groupby("deliverable"):
        rows.append({"k": k, "n": len(g), "p": round(100 * len(g) / len(gen), 1),
                     "seller": pct(g.commercial_role == "seller_marketer"), "camp": int(g.campaign.sum()),
                     "templ": pct(g.automated_or_templated), "explicit": pct(g.explicit_content),
                     "users": int(g.user_id.nunique()),
                     "top_user": round(100 * g.user_id.value_counts().iloc[0] / len(g), 1)})
    D["gen"] = sorted(rows, key=lambda r: -r["n"])
    D["gen_n"] = len(gen)
    D["code_n"] = int((df.use_type == "Write code").sum())
    D["gen_l1"] = vc(gen.L1, 15)
    rew = df[df.use_group == "Rework text"]
    D["rework"] = vc(rew.use_type)
    D["rework_l1"] = vc(rew.L1, 10)

    # 4. Information seeking
    info = df[df.use_group == "Seek information"]
    D["info_n"] = len(info)
    D["info_type"] = vc(info.use_type)
    D["info_purpose"] = vc(info.purpose)
    D["info_l1"] = vc(info.L1, 15)
    D["info_type_x_purpose"] = {t: vc(x.purpose) for t, x in info.groupby("use_type")}
    D["info_mc"] = pct(info.task.str.contains("multiple-choice|multiple choice|quiz|true or false|fill in", case=False))

    # 5. Buyer / seller prevalence
    def lift_tab(col, min_n=80):
        r = []
        for k, g in df.groupby(col):
            if len(g) < min_n:
                continue
            r.append({"k": k, "n": len(g), "buyer_n": int((g.commercial_role == "buyer").sum()),
                      "seller_n": int((g.commercial_role == "seller_marketer").sum()),
                      "buyer": pct(g.commercial_role == "buyer"), "seller": pct(g.commercial_role == "seller_marketer"),
                      "seller_nc": pct((g.commercial_role == "seller_marketer") & ~g.campaign)})
        return r
    D["role_by_l1"] = lift_tab("L1")
    D["role_by_use"] = lift_tab("use_type", 50)
    D["role_by_industry"] = lift_tab("industry", 50)
    D["base"] = {"buyer": pct(df.commercial_role == "buyer"), "seller": pct(df.commercial_role == "seller_marketer"),
                 "seller_nc": pct((df.commercial_role == "seller_marketer") & ~df.campaign)}
    D["campaign"] = {"n": int(df.campaign.sum()), "blvck": int(df.blvck.sum()),
                     "seller_share": round(100 * (df.campaign & (df.commercial_role == "seller_marketer")).sum()
                                           / (df.commercial_role == "seller_marketer").sum(), 1),
                     "users": int(df[df.campaign].user_id.nunique()),
                     "first": str(df[df.campaign].timestamp.min().date()),
                     "last": str(df[df.campaign].timestamp.max().date())}

    # 6-8. Buyers
    b = df[df.commercial_role == "buyer"].copy()
    lab = load_buyer_labels()
    if lab is not None:  # hand labels from the review pass (data/clio/buyer_labels/labels*.jsonl)
        b = b.merge(lab, on="conv_id", how="left")
        assert b.primary.notna().all(), "buyer labels missing for some conversations"
        b["asks"] = [[p] + list(s) for p, s in zip(b.primary, b.secondary)]
        D["buyer_labels"] = "hand"
        D["buyer_primary"] = vc(b.primary)
        D["buyer_stage"] = vc(b.stage)
        D["buyer_true"] = pct(b.is_buyer)
        asks_order = [k for k in BUYER_LABELS]
    else:
        b["asks"] = [buyer_asks(r, t, i) for r, t, i in zip(b.request, b.task, b.intent)]
        D["buyer_labels"] = "rules"
        asks_order = [a for a, _ in BUYER_ASKS] + ["Other"]
    D["buyer_n"] = len(b)
    D["buyer_intent"] = vc(b.intent_category)
    D["buyer_industry"] = vc(b.industry)
    D["buyer_use"] = vc(b.use_type)
    ac = Counter(a for L in b.asks for a in L)
    D["buyer_asks"] = [{"k": k, "n": n, "p": round(100 * n / len(b), 1)} for k, n in ac.most_common()]
    D["buyer_asks_multi"] = pct(b.asks.map(len) > 1)
    D["buyer_l1"] = vc(b.L1, 12)
    D["buyer_pcat"] = vc(b.product_category[b.product_category != ""].str.lower(), 20)
    # industry x ask
    rows = []
    for ind, g in b.groupby("industry"):
        if len(g) < 20:
            continue
        c = Counter(a for L in g.asks for a in L)
        rows.append({"k": ind, "n": len(g), **{a: round(100 * c[a] / len(g), 1) for a in asks_order},
                     **({"stage": {k: round(100 * v, 1) for k, v in g.stage.value_counts(normalize=True).items()}}
                        if "stage" in g else {})})
    D["buyer_ind_x_ask"] = sorted(rows, key=lambda r: -r["n"])
    # assistant behaviour toward buyers vs everyone
    asst = ["asst_gives_prices", "asst_compares_options", "asst_single_recommendation", "asst_asks_clarifying",
            "asst_declines_or_hedges", "asst_outdated_caveat"]
    rec_ask = b.asks.map(lambda L: bool({"Recommend options", "Compare options", "Compare specific options"} & set(L)))
    D["asst"] = [{"k": f, "buyer": pct(b[f]), "rec": pct(b[rec_ask][f]), "all": pct(df[f])} for f in asst]
    D["buyer_brand"] = {"names": pct(b.brands_assistant.map(len) > 0), "recommends": pct(b.brands_recommended.map(len) > 0),
                        "rec_names": pct(b[rec_ask].brands_assistant.map(len) > 0),
                        "rec_recommends": pct(b[rec_ask].brands_recommended.map(len) > 0), "rec_n": int(rec_ask.sum())}
    br = Counter(x for L in b.brands_recommended for x in dict.fromkeys(L))
    D["buyer_top_brands"] = [{"k": k, "n": n} for k, n in br.most_common(20)]
    # by model family for buyers asking for recommendations
    fam_rows = []
    for fam, g in b[rec_ask].groupby("fam"):
        if len(g) >= 25:
            fam_rows.append({"k": fam, "n": len(g), "recommends": pct(g.brands_recommended.map(len) > 0),
                             "hedge": pct(g.asst_declines_or_hedges), "caveat": pct(g.asst_outdated_caveat),
                             "single": pct(g.asst_single_recommendation)})
    D["buyer_by_model"] = fam_rows
    # Brand naming by industry (all buyer conversations), with a Wilson 95% interval
    b["an"] = b.brands_assistant.map(len) > 0
    b["ar"] = b.brands_recommended.map(len) > 0
    rows = []
    for ind, g in b.groupby("industry"):
        if len(g) < 15:
            continue
        lo, hi = wilson(int(g.an.sum()), len(g))
        rows.append({"k": ind, "n": len(g), "names": pct(g.an), "lo": lo, "hi": hi, "recommends": pct(g.ar),
                     "hedge": pct(g.asst_declines_or_hedges), "user_names": pct(g.brands_user.map(len) > 0),
                     "write": pct(g.asks.map(lambda L: "Write to a seller or provider" in L))})
    D["buyer_brand_ind"] = sorted(rows, key=lambda r: r["names"])
    D["buyer_brand_all"] = {"names": pct(b.an), "recommends": pct(b.ar), "hedge": pct(b.asst_declines_or_hedges)}
    D["buyer_names_by_ask"] = [{"k": a, "n": int(m.sum()), "names": pct(b[m].an)}
                               for a in asks_order for m in [b.asks.map(lambda L, a=a: a in L)] if m.sum() >= 20]
    fit = b[b.L1.str.startswith("Optimize physical fitness")]
    D["fitness_buyers"] = {"n": len(fit), "l1_n": int(df.L1.str.startswith("Optimize physical fitness").sum()),
                           "names": pct(fit.an), "recommends": pct(fit.ar), "industry": vc(fit.industry)}
    if "stage" in b:
        st_order = ["explore", "evaluate", "purchase", "post_purchase", "unclear"]
        D["buyer_intent_x_stage"] = [{"k": ic, "n": len(g), **{s: round(100 * (g.stage == s).mean(), 1) for s in st_order}}
                                     for ic, g in b.groupby("intent_category") if len(g) >= 20]
        D["buyer_intent_x_stage"].sort(key=lambda r: -r["n"])
    D["buyer_examples"] = {a: b[b.asks.map(lambda L: a in L)].sample(min(3, ac[a]), random_state=SEED)
                           .request.str.replace("The user's overall request for the assistant is to ", "", regex=False)
                           .tolist() for a in asks_order if ac[a] >= 3}
    D["buyer_asks_order"] = asks_order

    # Monthly volume: seller conversations from the campaign vs the rest, buyers, all
    mo = df.timestamp.dt.tz_convert(None).dt.to_period("M").astype(str)
    D["monthly"] = [{"m": m, "all": len(g), "camp": int((g.campaign & (g.commercial_role == "seller_marketer")).sum()),
                     "seller": int(((g.commercial_role == "seller_marketer") & ~g.campaign).sum()),
                     "buyer": int((g.commercial_role == "buyer").sum())} for m, g in df.groupby(mo)]

    # Seller side: what sellers make, with and without the campaign
    s = df[df.commercial_role == "seller_marketer"]
    D["seller_n"] = len(s)
    D["seller_deliv"] = [{"k": k, "n": int(len(g)), "camp": int(g.campaign.sum())}
                         for k, g in s.groupby(s.deliverable)]
    D["seller_deliv"].sort(key=lambda r: -r["n"])
    D["seller_industry"] = vc(s[~s.campaign].industry)
    D["seller_templ"] = pct(s.automated_or_templated)

    # Extras: dissatisfaction by L1, model mix, turns
    dl = [{"k": k, "n": len(g), "d": pct(g.user_dissatisfied)} for k, g in df.groupby("L1") if len(g) >= 100]
    D["dissat_l1"] = sorted(dl, key=lambda r: -r["d"])
    D["fam"] = vc(df.fam)
    D["mode_by_use"] = {g: {k: round(float(v), 1) for k, v in row.items()}
                        for g, row in (pd.crosstab(df.use_group, df.interaction_mode, normalize="index") * 100).iterrows()}
    # Concentration: share of conversations in L1 clusters that come from templated/automated traffic
    tl = [{"k": k, "n": len(g), "t": pct(g.automated_or_templated)} for k, g in df.groupby("L1") if len(g) >= 150]
    D["templ_l1"] = sorted(tl, key=lambda r: -r["t"])[:12]
    D["blog"] = {"n": int(df.task.str.contains("blog", case=False).sum()),
                 "camp": int((df.task.str.contains("blog", case=False) & df.campaign).sum())}
    D["latent"] = latent_buyers()
    D["skin_travel"] = skin_travel(df)
    return D


# ---------------------------------------------------------------- latent buyers
# Untagged (role "none") conversations were split into strata by two signals: Gemini set a product_category, and
# the share of the 20 nearest conversations (request embeddings, cosine) tagged buyer (neighbour_signal.parquet).
# Reviewers judged a random sample per stratum, blind to tag and stratum, plus 40 tagged buyers as a control.
STRATA = {"A_product_dense": "Product named, buyer-heavy neighbourhood (>10% buyers)",
          "B_product_sparse": "Product named, few buyer neighbours",
          "C_noproduct_dense": "No product, buyer-heavy neighbourhood",
          "D_noproduct_some": "No product, some buyer neighbours",
          "E_noproduct_none": "No product, no buyer neighbours"}


def latent_buyers():
    d = run_dir("main") / "latent_buyer"
    if not (d / "labels_all.csv").exists():
        return None
    L = pd.read_csv(d / "labels_all.csv", dtype={"conv_id": str})
    L["yes"] = L.label.isin(["direct", "adjacent"])
    L["dir"] = L.label == "direct"
    sizes = json.loads((d / "strata_sizes.json").read_text())
    rows, est, var, estd, vard = [], 0.0, 0.0, 0.0, 0.0
    for s, N in sizes.items():
        g = L[L.stratum == s]
        n, p, pd_ = len(g), g.yes.mean(), g.dir.mean()
        fpc = 1 - n / N
        est += N * p; var += N * N * p * (1 - p) / (n - 1) * fpc
        estd += N * pd_; vard += N * N * pd_ * (1 - pd_) / (n - 1) * fpc
        rows.append({"k": STRATA[s], "N": N, "n": n, "yes": round(100 * p, 1), "direct": round(100 * pd_, 1),
                     "est": round(N * p)})
    e = L[L.stratum == "E_noproduct_none"]
    upper_e = 1 - 0.05 ** (1 / len(e)) if e.yes.sum() == 0 else None  # one-sided 95% bound when none found
    w = {s: N / (L.stratum == s).sum() for s, N in sizes.items()}
    y = L[L.yes & L.stratum.isin(sizes)].assign(w=lambda x: x.stratum.map(w))
    vert = y.groupby("vertical").w.sum().sort_values(ascending=False)
    ctrl = L[L.stratum == "Z_tagged_buyer"]
    return {"strata": rows, "est": round(est), "ci": round(1.96 * var ** 0.5), "direct": round(estd),
            "direct_ci": round(1.96 * vard ** 0.5), "pool": int(sum(sizes.values())),
            "sample": int(L.stratum.isin(sizes).sum()), "control_n": len(ctrl), "control_yes": pct(ctrl.yes),
            "e_upper": round(upper_e * sizes["E_noproduct_none"]) if upper_e else None,
            "vertical": [{"k": k, "n": round(v)} for k, v in vert.items() if v >= 10]}


SKIN = (r"\bskin\b|skincare|skin care|sunscreen|\bspf\b|\bacne\b|\bserum|moisturi[sz]|cleanser|\btoner\b|retinol|"
        r"self-tan|tanning|pigmentation|melanin|wrinkle|eczema|dermatolog|kojic|niacinamide|hyaluronic|exfoliat|"
        r"\bpores?\b|body wash|\blotion|dark spots|dark circles|complexion")
TRAVEL = r"\btravel(?!.{0,5}time)|\btrip\b|itinerar|vacation|hotel|flight|airline|cruise|resort|airbnb"


def skin_travel(df):
    """Brand naming for people asking about skincare vs. travel for themselves (no creative, task or seller work)."""
    txt = (df.topic + " | " + df.product_category + " | " + df.request).str.lower()
    pers = ~df.intent_category.isin(["create_content", "entertainment_roleplay", "work_task", "test_ai",
                                     "unclear_other"]) & (df.commercial_role != "seller_marketer")
    skin = txt.str.contains(SKIN) & ~txt.str.contains(r"skinny|minecraft|game|\bskins\b|reskin|character skin")
    trav = (df.industry == "travel_hospitality") | txt.str.contains(TRAVEL)
    trav &= ~txt.str.contains(r"time[- ]travel|fan ?fiction|screenplay|\bstory\b|role-?play")
    out = []
    for name, m in (("Skincare", skin), ("Travel", trav)):
        g = df[m & pers]
        b = g.commercial_role == "buyer"
        row = {"k": name, "n": len(g), "buyer_n": int(b.sum()), "buyer": pct(b),
               "hedge": pct(g.asst_declines_or_hedges)}
        for lab, x in (("all", g), ("b", g[b]), ("nb", g[~b])):
            row[f"names_{lab}"] = pct(x.brands_assistant.map(len) > 0)
            row[f"recs_{lab}"] = pct(x.brands_recommended.map(len) > 0)
        out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", action="store_true")
    a = ap.parse_args()
    df, tree = load()
    D = build(df, tree)
    out = run_dir("main") / "report_data.json"
    out.write_text(json.dumps(D, ensure_ascii=False))
    print(f"wrote {out}")
    tmpl = Path(__file__).with_name("clio_report_template.html")
    if tmpl.exists():
        html = tmpl.read_text().replace("/*__DATA__*/null", json.dumps(D, ensure_ascii=False).replace("</", "<\\/"))
        dest = Path(__file__).with_name("clio_report.html")
        dest.write_text(html)
        print(f"wrote {dest} ({len(html) // 1024} KB)")
    if a.samples:
        pd.set_option("display.width", 250)
        pd.set_option("display.max_colwidth", 120)
        for col in ("use_type", "deliverable", "purpose"):
            sub = df if col == "use_type" else df[df.use_type == "Write new content"] if col == "deliverable" \
                else df[df.use_group == "Seek information"]
            for k, g in sub.groupby(col):
                print(f"\n== {col}: {k} ({len(g)})")
                print(g.sample(min(6, len(g)), random_state=SEED)[["task", "intent"]].to_string(index=False))


if __name__ == "__main__":
    main()
