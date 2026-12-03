"""Central settings. Change the model name here (or with the TIDECREW_MODEL environment variable)."""
import os
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("TIDECREW_MODEL", "llama3.2:3b")   # faster fallback: "llama3.2:1b"

# --- added in Stages 4-7 ---
LLM_TIMEOUT = int(os.getenv("TIDECREW_LLM_TIMEOUT", "120"))     # seconds to wait for one Ollama answer
OWNER_EMAIL = "hello@tidewaterbakehouse.example"                 # fictional contact used in all drafts
OWNER_PHONE = "(727) 555-0142"                                    # fictional
REPLY_LLM_MAX = int(os.getenv("TIDECREW_REPLY_MAX", "40"))       # most review replies written by the LLM per run (lower = faster on the Pi)

# --- simplified 3-job app ---
from datetime import date, timedelta                              # noqa: E402

# ONE simulated "today" for every page, plan and summary. The sales data ends on 2026-11-28, so "today" is the morning after.
# Never use the real clock for anything the owner sees.
DEMO_DATE = date(2026, 11, 29)
YESTERDAY = DEMO_DATE - timedelta(days=1)                          # 2026-11-28, the last day in sales_data.csv

# Poster image services (keys are read from ~/.tidecrew.env or the environment by agents/posters.py, never stored here)
SECRETS_FILE = os.path.expanduser(os.getenv("TIDECREW_ENV_FILE", "~/.tidecrew.env"))
CF_MODEL = "@cf/black-forest-labs/flux-1-schnell"
POLLINATIONS_GAP_SECONDS = 45                                      # anonymous limit: one request at a time, at least 45 s apart


def day_label(d: date) -> str:
    """'Sunday, Nov 29' - the one date format the owner sees."""
    return f"{d:%A, %b} {d.day}"
