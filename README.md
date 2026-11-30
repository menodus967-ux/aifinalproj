# TideCrew

Multi-agent back-office assistant with a live dashboard for **Tidewater Bakehouse & Café**
(a fictional business for a Business AI Applications class). Runs on a Raspberry Pi 5.
All data is simulated and all dollar figures are assumptions.

## Run on the Raspberry Pi
```bash
git clone https://github.com/YOURNAME/tidecrew.git && cd tidecrew
bash setup_pi.sh                      # one time: OS update, venv, Ollama, model
.venv/bin/streamlit run app.py        # dashboard at http://<pi-ip>:8501
```
After each stage: `git pull`, then restart the dashboard (Ctrl+C, run it again).

## Layout
- `app.py` dashboard entry point; `tidecrew/` shared code; `data/` CSVs; `assets/` logo and banner
- `config.py` model name and Ollama URL (override with `TIDECREW_MODEL`)

## Status
Stage 1 (shell + sales page) done. Agents arrive in Stages 2-6, evaluation in Stage 7.
