"""Shared LLM layer. The local model (Ollama) ONLY writes text; Python decides everything else.

generate() never raises: if Ollama is unreachable, slow, disabled (--skip-llm), or returns nothing, it returns the caller's
fallback text prefixed with "[template]" and writes a line to the audit log. Use split() to separate the marker from the text.
No Streamlit in here.
"""
import os
import re
import time
from pathlib import Path

import requests

import config
from agents.common import log_action

PROMPT_DIR = Path(__file__).resolve().parent.parent / "prompts"
MARK = "[template]"

_state = {"disabled": os.getenv("TIDECREW_SKIP_LLM") == "1", "down": False, "timeouts": 0, "warm": False}
STATS: list[dict] = []          # one row per call in this process: agent, source, seconds, prompt version


def set_disabled(flag: bool) -> None:
    """--skip-llm: every generate() call returns its template fallback without touching the network."""
    _state["disabled"] = flag


class override_disabled:
    """with llm.override_disabled(True): ...   temporarily force the LLM off (or on) and restore the old setting afterwards."""
    def __init__(self, flag: bool):
        self.flag = flag

    def __enter__(self):
        self.old = _state["disabled"]
        _state["disabled"] = self.flag

    def __exit__(self, *exc):
        _state["disabled"] = self.old


def reset() -> None:
    _state.update(down=False, timeouts=0, warm=False)
    STATS.clear()


def is_available() -> bool:
    return not (_state["disabled"] or _state["down"])


def split(text: str) -> tuple[str, str]:
    """'[template] hello' -> ('hello', 'template');  'hello' -> ('hello', 'llm')."""
    if text.startswith(MARK):
        return text[len(MARK):].strip(), "template"
    return text.strip(), "llm"


def load_prompt(name: str, version: int | None = None) -> tuple[str, int]:
    """Return (system prompt text, version). Default = the highest prompts/<name>_v<N>.md."""
    found = {}
    for p in PROMPT_DIR.glob(f"{name}_v*.md"):
        m = re.fullmatch(rf"{re.escape(name)}_v(\d+)\.md", p.name)
        if m:
            found[int(m.group(1))] = p
    if not found:
        raise FileNotFoundError(f"no prompt file prompts/{name}_v<N>.md")
    v = version if version in found else max(found)
    return found[v].read_text().strip(), v


def warm_up() -> bool:
    """One empty request that loads the model into memory and keeps it there, so later calls are not slow to start."""
    if not is_available() or _state["warm"]:
        return is_available()
    t0 = time.time()
    try:
        r = requests.post(f"{config.OLLAMA_URL}/api/generate", timeout=config.LLM_TIMEOUT,
                          json={"model": config.OLLAMA_MODEL, "prompt": "", "keep_alive": "30m", "stream": False})
        r.raise_for_status()
        _state["warm"] = True
        log_action("LLM", f"warm-up {config.OLLAMA_MODEL}", "model loaded", "OK", "Loaded once at the start of the run.", time.time() - t0)
    except Exception as e:                                      # noqa: BLE001  (any failure means 'use templates')
        _state["down"] = True
        log_action("LLM", f"warm-up {config.OLLAMA_MODEL}", "unavailable", "TEMPLATE_FALLBACK", f"{type(e).__name__}: {str(e)[:80]}",
                   time.time() - t0)
    return is_available()


def generate(system: str, prompt: str, max_tokens: int = 150, fallback: str = "(text unavailable: local model is off)",
             agent: str = "LLM", version: int | None = None) -> str:
    """Ask the local model for text. On any problem return '[template] ' + fallback."""
    t0 = time.time()
    reason = ""
    if _state["disabled"]:
        reason = "LLM skipped (--skip-llm)"
    elif _state["down"]:
        reason = "Ollama unreachable earlier in this run"
    else:
        try:
            r = requests.post(
                f"{config.OLLAMA_URL}/api/generate", timeout=config.LLM_TIMEOUT,
                json={"model": config.OLLAMA_MODEL, "system": system, "prompt": prompt, "stream": False, "keep_alive": "30m",
                      "options": {"num_predict": max_tokens, "temperature": 0.4}})
            r.raise_for_status()
            text = (r.json().get("response") or "").strip()
            if text:
                STATS.append({"agent": agent, "source": "llm", "seconds": round(time.time() - t0, 2), "version": version})
                return text
            reason = "empty answer from the model"
        except requests.exceptions.Timeout:
            _state["timeouts"] += 1
            if _state["timeouts"] >= 2:
                _state["down"] = True                            # two timeouts in a row: stop waiting for the rest of this run
            reason = f"timed out after {config.LLM_TIMEOUT}s"
        except Exception as e:                                   # noqa: BLE001
            _state["down"] = True
            reason = f"{type(e).__name__}: {str(e)[:80]}"
    STATS.append({"agent": agent, "source": "template", "seconds": round(time.time() - t0, 2), "version": version})
    if "skip-llm" not in reason:                                 # one audit line per fallback (skip mode is already visible in the run log)
        log_action("LLM", f"{agent}: {prompt[:70]}", f"{MARK} fallback used", "TEMPLATE_FALLBACK", reason, time.time() - t0)
    return f"{MARK} {fallback}"
