# TideCrew

**The business problem.** Tidewater Bakehouse & Café (a fictional St. Petersburg, FL bakery with a Downtown and a Beach location) bakes about 8% of its food
and never sells it, roughly $91 a day, while the owner spends about 7 hours a week on ordering, review replies and promotions by gut feel.
TideCrew is a small team of AI agents on a Raspberry Pi 5 that recommends bake quantities, reads reviews, drafts safe replies and promos, and writes a morning briefing,
with Python making every number and decision and a local LLM only writing the words.

## The agents

| Agent | File | What it does |
|---|---|---|
| Inventory | `agents/inventory.py` | Forecast + newsvendor bake plan, backtest (estimated and worst case) |
| Review | `agents/review.py` | Text-only sentiment, themes, URGENT incident flag (urgent reviews never get an AI reply) |
| Marketing | `agents/marketing.py` | Picks surplus items, discount (max 30%), window; LLM writes the promo, weekly email draft, image prompt |
| Reply | `agents/replies.py` | Drafts replies for non-urgent reviews |
| Compliance | `agents/compliance.py` | Python rules + LLM tone check on every draft: APPROVE / REJECT / ESCALATE. Owner clicks "Owner approve"; nothing is ever posted |
| Concierge | `agents/concierge.py` | Guest chatbot answering only from `data/menu.csv` + `data/cafe_info.md` (TF-IDF retrieval), incidents escalated to the owner |
| Manager | `agents/manager.py` | Morning briefing from a facts dict; every number in the text is checked against the facts |

Shared: `agents/llm.py` (Ollama calls, template fallback), `agents/common.py` (cache + audit log), `prompts/` (versioned prompts + `CHANGELOG.md`).

## How to run (on the Pi)

```bash
cd ~/tidecrew
.venv/bin/python run_all.py --skip-llm      # 15 seconds, template text only: good first test
.venv/bin/python run_all.py                 # everything, local model writes the text (see timing below)
.venv/bin/python run_all.py --only manager  # one agent
.venv/bin/streamlit run app.py              # dashboard at http://localhost:8501
```

The dashboard only reads `cache/`, so pages load instantly. The Briefing page has a **Run all agents now** button (runs in the background, shows progress). The header chip shows the time of the last run.

Tests and evaluation:

```bash
.venv/bin/python -m tests.score_compliance          # add --llm to include the tone check
.venv/bin/python -m tests.score_concierge --live --llm
.venv/bin/python -m tests.test_pages                # loads every page, fails if any throws
.venv/bin/python -m tests.prompt_check              # scores every prompt version on the real model
.venv/bin/python eval.py                            # writes reports/evaluation.md (the only reader of the answer key)
```

Run times (estimates, not measured): with `--skip-llm` about 15 s. With llama3.2:3b on a Pi 5 expect roughly 25 to 40 minutes for a full run (about 125 model calls: 37 replies, 3 promos, 1 email,
about 17 concierge answers, about 60 tone checks, 1 briefing, at a few seconds to about 20 seconds each), mostly the 37 replies. Replies already written are reused on the next run, and `TIDECREW_REPLY_MAX=10` limits how many the model writes.

## Start at boot + kiosk screen (Raspberry Pi OS Bookworm, labwc)

```bash
bash deploy/install_service.sh --with-timer   # dashboard starts at boot; --with-timer also refreshes the agents daily at 5:00 am
bash deploy/install_kiosk.sh                  # Chromium full screen at login + screen blanking off
sudo reboot
bash deploy/undo.sh                           # removes all of it (service, timer, kiosk line, restores blanking)
```
Not tested on a real Pi by the author. If the screen still blanks, set it in Preferences > Raspberry Pi Configuration > Display > Screen Blanking > Disabled.

## Limitations (say these in the paper)

* **Simulated data.** Sales, reviews and the cafe itself are fictional; results show the method works, not that a real bakery would save this much.
* **Censored demand.** Sales are capped at what was baked, so on sold-out days true demand is unknown. The backtest therefore gives an *estimated* and a *worst-case* number.
* **The forecast does not beat "same weekday last week" on average error** (see `reports/evaluation.md`). The value is in the quantity logic, not a better forecast.
* **Small local model.** llama3.2:3b can ignore instructions; that is why Python rules, a compliance gate, template fallbacks and the number check exist.
* **Pi speed.** Full runs with the model take tens of minutes, so the dashboard shows cached results.
* **Small test sets.** 40 new reviews, 21 compliance cases (6 held out), 20 concierge questions. Treat scores as sanity checks. The concierge retrieval threshold (0.25) was chosen with the 20 test questions in view.
* **Keyword rules** in the Compliance Agent can miss new wording (one held-out miss is reported, not fixed).
