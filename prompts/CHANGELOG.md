# Prompt changelog

Every system prompt lives in `prompts/<name>_v<N>.md`. The agents always load the **highest** version, and old versions are kept.
To try a new idea, add `prompts/<name>_v3.md`; nothing else needs changing. The Activity page shows which version each agent used.

## How honest this log is (read this first)

* **Evidence level A (static audit):** I read each prompt against the brand do/don't rules and the Compliance Agent's rules and listed what the prompt
  fails to forbid or specify. I wrote v1 and v2 **without being able to run llama3.2:3b** (the build machine could not reach Ollama), so these
  "weaknesses" are predicted gaps, **not** failures I watched the model make.
* **Evidence level B (measured):** `python -m tests.prompt_check` sends the same sample inputs through every version on the Pi and writes
  `reports/prompt_runs.md` (pass count, words, seconds, most common failure). Paste that table into the "Measured on the Pi" rows below.
  If v2 does not beat v1 there, say so in the paper and add a v3 for the failure you see.

## reply (customer-review replies)

| Version | What it is | Weakness it addresses | Evidence |
|---|---|---|---|
| v1 | 4 sentences: be warm, thank them, apologize if bad, "under 50 words" | (first draft) | - |
| v2 | Voice description + 6 numbered rules + exact output format | 1. v1 never forbids refunds, credits or free items, which brand rule 2 and compliance rule "unapproved offer" reject. 2. v1 never mentions allergens or health words (brand rule 3). 3. v1 says "invite them to contact the owner" without the address, so the draft cannot point anywhere. 4. v1 does not demand a specific detail, so replies drift to generic templates (brand rule 1). 5. "under 50 words" is soft; the Python cap is 60 words. 6. No instruction on emoji or format, so quotes and "Reply:" labels can leak into the text. | A (static). Measured on the Pi: *(fill from reports/prompt_runs.md)* |

## promo (one-line promotions)

| Version | What it is | Weakness it addresses | Evidence |
|---|---|---|---|
| v1 | "Write one friendly promo sentence using the facts given." | (first draft) | - |
| v2 | Copy the facts character for character, forbidden words, 30-word cap, "- Pip" sign-off | 1. v1 lets the model round or restate numbers, and the promo must show the exact discount and window (brand rule 4). 2. v1 does not forbid urgency ("last chance"), free items, or health claims, which compliance rejects. 3. No length cap. 4. Pip appears as a small sign-off only (mascot rule 5), which v1 does not say. | A (static). Measured on the Pi: *(fill from reports/prompt_runs.md)* |

## concierge (guest chat answers)

| Version | What it is | Weakness it addresses | Evidence |
|---|---|---|---|
| v1 | "Answer using the notes. Be friendly and brief." | (first draft) | - |
| v2 | Answer ONLY from NOTES, "not in the notes" behaviour, allergen rule with fixed closing sentence, 2-4 sentences, copy numbers exactly | 1. v1 does not say what to do when the notes lack the answer, which invites invented answers. 2. v1 has no allergen rule, so "is it vegan?" could be answered "yes". 3. No limit on length or on adding numbers. 4. No ban on promises of refunds or discounts. | A (static). Measured on the Pi: *(fill from reports/prompt_runs.md)* |

## Single-version prompts (not iterated yet)

| Prompt | Version | Notes |
|---|---|---|
| email | v1 | Fixed `SUBJECT:` / `BODY:` format so Python can parse it; if the format is wrong Python uses its own template. Add v2 if `prompt_check`-style testing shows format failures. |
| briefing | v1 | Gets only the facts list. Python checks every number in the answer against the facts and falls back to a template if one is missing. |
| tone | v1 | Strict one-line output (`TONE: OK` or `TONE: FLAG - reason`) so Python can parse it; an unparseable answer is treated as "tone check skipped". |

## Safety net around every prompt (so a bad prompt cannot do damage)

Python cleans the text (reply length cap), the Compliance Agent rejects forbidden claims, the Concierge swaps a rejected answer for a template,
and the Manager Agent throws away a briefing with a number that is not in the facts. Prompts improve quality; they are not the safety mechanism.

## Simplified app (3 jobs) - new prompts

| Prompt | Version | Why it exists / what changed |
|---|---|---|
| briefing | v2 | The morning summary now talks about the day's issues, not drafts and promos. Shorter (60-90 words), urgent issue first, and an explicit ban on codes, IDs, models or software words, because the owner should never see them. v1 is kept. |
| playbook | v1 | Rewrites Python's action steps into clearer instructions. Same step count, same numbers; Python throws the rewrite away if a number changes or the step count differs. Serious food-safety actions never use it. |
| social | v1 | Social posts. Same guardrails as promo v2 (exact facts, banned words), plus a hashtag limit. |
| tagline | v1 | 3-7 word poster tagline with no numbers at all, so the poster's numbers always come from Python. |
| ask | v1 | Phrases the result of a Python sales/review calculation; the number check rejects any changed or invented number. |
| ask_kb | v1 | Answers recipe / menu / policy questions only from retrieved notes; keeps the allergen rules from concierge v2. |

Evidence level for all of these: A (written against the rules, not yet measured on llama3.2:3b). Measure them on the Pi before claiming
any improvement.
