# TideCrew

**The problem.** Tidewater's owner runs everything herself: she spots problems late, markets inconsistently, and is the only person who
knows the recipes and the numbers, because the café can't afford back-office or marketing staff.

TideCrew is a small team of AI agents on a Raspberry Pi 5 that does three jobs for her. Python makes every number and decision; a local
LLM (Ollama, llama3.2:3b) only writes words, and every piece of text is checked before she sees it.

(Tidewater Bakehouse & Café is a fictional business with two locations, Downtown and Beach, in St. Petersburg, FL. All data is simulated.)

## The three jobs (plus the evidence page)

| Tab | What it does | Main code |
|---|---|---|
| **Today** | Finds problems early: food-safety reviews (always first), over-baking by weather, weekend sell-outs, rising complaints, unanswered reviews, slow days. Each issue comes with numbered steps, who, by when, and the $ impact. "Mark done" saves to `cache/actions.json`. | `agents/issues.py`, `agents/playbook.py`, `agents/manager.py` |
| **Marketing** | The owner picks a goal (move surplus items, boost slow days, holiday / seasonal, grow catering). Python picks items, days, locations and discount (max 30%); the LLM writes a 1-week plan, 3 social posts and 1 email. "Create poster" makes a social and a print poster with the real text added by Python. | `agents/marketing.py`, `agents/posters.py`, `agents/compliance.py` |
| **Ask Tidewater** | A question-answering assistant for the owner and staff: recipes, menu, allergens, policies (retrieval), sales questions (Python tools on the sales data, with a table or chart), and review questions. | `agents/ask.py`, `data/recipes.md` |
| **How It Works** | Evidence for the paper: the problem in numbers, forecast and backtest, review model and leakage check, safety checks, prompts, activity log. | `views/how_it_works.py`, `agents/leakage.py` |

There is one simulated "today" everywhere: **Sunday, Nov 29, 2026** (`config.DEMO_DATE`), the morning after the sales data ends.
"Yesterday" is Nov 28. The app never uses the real clock for anything the owner sees.

Behind the scenes the earlier agents still run: Inventory (newsvendor bake plan + backtest), Review (text-only sentiment, themes,
urgent flag) and Compliance (rules + LLM tone check). Old pages (sales, inventory, reviews, briefing, compliance, concierge, activity)
stay in `views/` but are not in the navigation.

## How to run (on the Pi)

```bash
cd ~/tidecrew
.venv/bin/pip install -r requirements.txt          # only adds a pinned Pillow if needed
.venv/bin/python run_all.py --skip-llm             # about 30 seconds, no local AI: good first test
.venv/bin/python run_all.py                        # the local AI writes the text (see timing below)
.venv/bin/python run_all.py --posters              # also make 2 sample posters
.venv/bin/streamlit run app.py                     # http://localhost:8501
```

`run_all.py` order: Inventory → Reviews (+ leakage check) → Issues (+ playbook) → Marketing (text for all 4 goals, no images) →
Ask Tidewater test set → Compliance → Morning summary. One agent failing does not stop the others. `--only <name>` runs one step.

Estimated full run with llama3.2:3b on a Pi 5 (not measured): roughly 20 to 35 minutes for about 140 model calls: the marketing text
(4 goals × 11 texts), about 60 tone checks, the 25 assistant test answers and 9 playbook rewrites. Use `--skip-llm` for demos.

Tests:

```bash
.venv/bin/python -m tests.test_pages          # every tab loads (Streamlit AppTest)
.venv/bin/python -m tests.test_posters        # poster pipeline with the network mocked
.venv/bin/python -m tests.score_ask           # Ask Tidewater: routing + answer accuracy (25 questions)
.venv/bin/python -m tests.score_compliance    # safety rules: known vs held-out cases (add --llm for the tone check)
.venv/bin/python -m tests.score_concierge     # the older guest chatbot's test set
.venv/bin/python -m agents.leakage            # leakage check for the sentiment model
.venv/bin/python eval.py                      # writes reports/evaluation.md (the only reader of the answer key)
```

## Poster images: set up `~/.tidecrew.env` (optional)

Posters try three image sources in order, and always render:

1. **Cloudflare Workers AI** (`@cf/black-forest-labs/flux-1-schnell`), if you add a free Cloudflare account ID and API token.
2. **Pollinations.ai**, no key needed (one request at a time, at least 45 seconds apart, small watermark in a corner).
3. **A branded template** drawn by Python (uses `assets/banner.png` if you have one).

To use Cloudflare, create the file in your home folder (not in the repo):

```bash
nano ~/.tidecrew.env
```
```
CF_ACCOUNT_ID=your_account_id
CF_API_TOKEN=your_api_token
```
```bash
chmod 600 ~/.tidecrew.env
```

The keys are read only by `agents/posters.py`. They are never written to the repo, logs, cache or screen, and `.gitignore` ignores
`.env` and `*.env` files. Environment variables with the same names also work. Which source made each picture is shown only on
How It Works → Activity. The AI picture never contains text; Pillow adds the headline, offer, dates, location, logo
(`assets/logo.png`) and name with the bundled open-license fonts (`assets/fonts/`, SIL OFL).

## Start at boot + kiosk screen (Raspberry Pi OS Bookworm, labwc)

```bash
bash deploy/install_service.sh --with-timer   # dashboard at boot; --with-timer also refreshes the agents daily at 5:00 am
bash deploy/install_kiosk.sh                  # Chromium full screen at login + screen blanking off
sudo reboot
bash deploy/undo.sh                           # removes all of it
```

## Limitations (say these in the paper)

* **Simulated data.** Sales, reviews, recipes and the café are fictional; results show the method works, not what a real bakery would save.
* **Censored demand.** Sales are capped at what was baked, so demand on sold-out days is unknown. Backtests give an estimated and a worst-case number.
* **The forecast does not beat "same weekday last week" on average error.** The value is in the quantity logic, not a better forecast.
* **Small local model.** llama3.2:3b can ignore instructions; Python rules, the compliance gate, template fallbacks and the number check exist for that reason.
* **Pi speed.** Full runs with the model take many minutes, so the app shows saved results; the assistant answers live in a few seconds.
* **Small, self-written test sets.** 25 assistant questions (written while building the router, so not held out), 21 compliance cases (6 held out), 40 new reviews.
* **Keyword rules** can miss new wording (one held-out compliance miss is reported, not fixed) and the router uses keywords too.
* **Dollar impacts on the Today tab are estimates** from 6 months of simulated sales.
