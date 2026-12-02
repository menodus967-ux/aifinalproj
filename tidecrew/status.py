"""Run status shared by run_all.py (writes it) and the dashboard (reads it). No heavy imports; Streamlit-free."""
import json
import os
from datetime import datetime
from pathlib import Path

from agents.common import CACHE_DIR

STATUS = CACHE_DIR / "run_status.json"


def read() -> dict:
    try:
        return json.loads(STATUS.read_text())
    except Exception:                                        # noqa: BLE001
        return {}


def write(d: dict) -> None:
    CACHE_DIR.mkdir(exist_ok=True)
    tmp = STATUS.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=1))
    os.replace(tmp, STATUS)                                  # atomic: the page never reads a half-written file


def is_running() -> bool:
    s = read()
    if s.get("state") != "running":
        return False
    try:
        pid = int(s.get("pid", 0))
        os.kill(pid, 0)                                       # still alive?
        try:                                                  # a finished child nobody has collected yet shows as a zombie: not running
            return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
        except OSError:
            return True
    except (OSError, ValueError):
        return False


def last_run_label() -> str:
    """Text for the header chip: 'Last run: Mon 8:05pm' (or 'Not run yet' / 'Running...')."""
    if is_running():
        return "Running agents..."
    s = read()
    t = s.get("finished_at")
    if not t:
        return "Last run: not yet"
    d = datetime.fromisoformat(t)
    return f"Last run: {d:%a %b} {d.day} {d:%I:%M%p}".replace(" 0", " ").replace("AM", "am").replace("PM", "pm")
