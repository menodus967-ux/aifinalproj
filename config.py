"""Central settings. Change the model name here (or with the TIDECREW_MODEL environment variable)."""
import os
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("TIDECREW_MODEL", "llama3.2:3b")   # faster fallback: "llama3.2:1b"

# --- added in Stages 4-7 ---
LLM_TIMEOUT = int(os.getenv("TIDECREW_LLM_TIMEOUT", "120"))     # seconds to wait for one Ollama answer
OWNER_EMAIL = "hello@tidewaterbakehouse.example"                 # fictional contact used in all drafts
OWNER_PHONE = "(727) 555-0142"                                    # fictional
REPLY_LLM_MAX = int(os.getenv("TIDECREW_REPLY_MAX", "40"))       # most review replies written by the LLM per run (lower = faster on the Pi)
