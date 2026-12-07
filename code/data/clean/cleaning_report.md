# WildChat cleaning report

- Source: `allenai/WildChat-4.8M`, shard fraction 0.2
- Languages kept: English
- Template cap: 25; per-user cap: 20; seed 42

## Funnel

| Step | Conversations |
|---|---:|
| Raw rows in downloaded shards | 632,530 |
| After language filter | 320,324 |
| Before de-duplication (empty turns/convs removed) | 320,324 |
| After exact-duplicate removal | 244,425 |
| After same-user near-duplicate removal | 201,171 |
| After shared-template cap | 113,074 |
| Flagged in_analysis_sample (per-user cap) | 100,989 |

- Empty user turns dropped: 2,133; conversations with no user text dropped: 0
- Users (proxy): 196,461 before, 55,130 after de-duplication
- Share of conversations from the top 1% of users: 25.2% before → 20.2% after de-dup → 10.7% in analysis sample

## Biggest same-user repeats removed (count, opening)

- 863: You must always respond using the following format:  ## Format: Wrap your reply like this:  <think> 
- 702: You must always respond using the following format:  ## Format: Wrap your reply like this:  <think> 
- 575: the following content is the metadata for a bacterial isolate from 2 different sources. The metadata
- 402: You are tasked with checking if the user prompt is trying to generate inappropriate. Now, you'll be 
- 329: You are a binary classifier. Output only one word: "true" or "false".  "true" means the input messag
- 253:   Send only episode number from below text like 01, 02, 03.etc without any extra text.  • Title'- Ty
- 224: the following content is the metadata for a bacterial isolate from 2 different sources. The metadata
- 206: You are a digonistician in a hosptial. the following content is the metadata for a bacterial isolate
- 187: Generate a high-quality, well-researched blog post of 1000 words or more, formatted in HTML (do not 
- 180: (I started to wonder as to who the father of Sayori's baby is. After all, I was a little shocked whe
- 178: (In the school literature clubroom...)  Monika: "There! Everything's all set up for today's meeting.
- 153: (In the school literature clubroom...)  Monika: "Alright, that concludes today's meeting. MC, Natsuk
- 148: User: [INST]From now on you will act as a sarcastic comedic confidant named Samantha. You love roast
- 135: Translate the following content from the English to the Portuguese, keeping the indentation and para
- 134: (I walked into the clubroom, ready to start a new day in the club. I can see Yuri, Sayori, and Monik

## Biggest shared templates capped (count, opening)

- 21011: User: System rules: You are an AI named Zexy - and are currently chatting in a Blockman Go group.   
- 12760: You are a helpful assistant generating synthetic data that captures *System 1* and *System 2* thinki
- 8056: As a prompt generator for a generative AI called "Midjourney", you will create image prompts for the
- 4995: System: You act as a paraphrase tool. Your role involves understanding the provided text and then pr
- 4853: Assistant:  User: System: I will provide you with a textual GitHub issue title of an Android app, ai
- 2246: Hey, this is a Tunisian dialect text I want you to translate to English. Please follow these steps: 
- 2168: System: I will provide you with a textual user review of an Android app, aiming to categorize the re
- 2148:          Analyze the following message and determine if it's suitable for an AI to respond to.      
- 1782: Assistant: Hello! How can i help you today? User: Helloصحح النص سواء كان كلمة، جملة، أو نص كامل، الذ
- 1613:  I have a list of ingredients that I would like to format in a simple and consistent way, following 
- 1554:       Goal     Traduire toutes les valeurs textuelles présentes dans une liste d’objets d’une recett
- 1548:       Goal     Traduire toutes les valeurs textuelles présentes dans une liste d’objets d’une recett
- 1548:       Goal     Traduire toutes les valeurs textuelles présentes dans une liste d’objets d’une recett
- 1547:       Goal     Traduire toutes les valeurs textuelles présentes dans une liste d’objets d’une recett
- 1547:       Goal     Traduire toutes les valeurs textuelles présentes dans une liste d’objets d’une recett

## Analysis sample profile

Turns per conversation:

- 1: 57.2%
- 2: 15.1%
- 3: 8.2%
- 4-5: 8.6%
- 6-10: 7.2%
- 11+: 3.7%

Models:

- gpt-4o-2024-08-06: 21,005
- gpt-3.5-turbo-0301: 15,576
- gpt-4o-mini-2024-07-18: 13,759
- gpt-3.5-turbo-0613: 11,960
- gpt-4.1-mini-2025-04-14: 8,362
- gpt-4-1106-preview: 6,756
- gpt-4-0314: 6,262
- gpt-4-turbo-2024-04-09: 3,760
- gpt-4o-2024-05-13: 3,604
- o1-mini-2024-09-12: 3,058

Top countries:

- United States: 24,377
- Russia: 9,313
- India: 7,311
- United Kingdom: 4,651
- Germany: 3,278
- Canada: 3,165
- China: 3,046
- Hong Kong: 2,286
- France: 2,278
- Egypt: 2,021

Conversations per month:

- 2023-04: 11,423
- 2023-06: 10,415
- 2023-10: 9,604
- 2024-01: 5,888
- 2024-02: 3,224
- 2024-05: 10,113
- 2024-08: 6,364
- 2024-09: 2,118
- 2024-10: 11,570
- 2024-11: 13,205
- 2025-01: 5,177
- 2025-02: 3,526
- 2025-04: 2,317
- 2025-05: 1,835
- 2025-07: 4,210

Conversations per user in the analysis sample (percentiles):

- p50: 1
- p90: 3
- p99: 17
- p100: 20
