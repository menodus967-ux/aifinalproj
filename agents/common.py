"""Small helpers shared by all agents: a disk cache and an audit log. No Streamlit in here."""
import json
from datetime import datetime
from pathlib import Path

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"
AUDIT_FILE = CACHE_DIR / "audit_log.jsonl"


def save_cache(name: str, obj: dict) -> Path:
    """Write an agent's result to cache/<name>.json. The dashboard reads this file, so pages load instantly."""
    CACHE_DIR.mkdir(exist_ok=True)
    path = CACHE_DIR / f"{name}.json"
    path.write_text(json.dumps(obj, indent=1))
    return path


def load_cache(name: str):
    """Return the cached dict, or None if the agent has not run yet."""
    path = CACHE_DIR / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def log_action(agent: str, input_summary: str, output: str, decision: str, reason: str,
               seconds: float = 0.0) -> None:
    """Append one line to the audit log: timestamp, agent, input summary, output, decision, reason."""
    CACHE_DIR.mkdir(exist_ok=True)
    row = {"timestamp": datetime.now().isoformat(timespec="seconds"), "agent": agent,
           "input": input_summary, "output": output, "decision": decision, "reason": reason,
           "seconds": round(seconds, 2)}
    with AUDIT_FILE.open("a") as f:
        f.write(json.dumps(row) + "\n")
