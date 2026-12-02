"""A tiny stand-in for Ollama, ONLY for testing the plumbing (timeouts, fallbacks, compliance substitution, number check).

  python -m tests.fake_ollama [--port 11499] [--misbehave] [--bad-numbers] [--delay 0]
  OLLAMA_URL=http://localhost:11499 python run_all.py

It is NOT a language model: answers are canned text built from the prompt. --misbehave makes it write forbidden claims so you can
watch the Compliance Agent catch them; --bad-numbers makes the briefing invent a number so you can watch the number check fall back.
"""
import argparse
import json
import re
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

OPTS = {"misbehave": False, "bad_numbers": False, "delay": 0.0}


def make_text(system: str, prompt: str) -> str:
    low = system.lower()
    if "check customer-facing text for tone" in low:
        return "TONE: FLAG - dismissive wording" if re.search(r"you-problem|whatever|calm down", prompt, re.I) else "TONE: OK"
    if "weekly customer email" in low:
        return "SUBJECT: Treats this week\nBODY: Hi neighbor,\n\n" + " ".join(l.strip("- ") + "." for l in prompt.splitlines() if "%" in l) + "\n\nSee you soon,\nThe Tidewater crew"
    if "one-line promotions" in low or "short promotions" in low:
        it = re.search(r"Item: (.+)", prompt).group(1); d = re.search(r"Discount: (.+)", prompt).group(1)
        w = re.search(r"Time window: (.+)", prompt).group(1); loc = re.search(r"Location: (.+)", prompt).group(1)
        extra = " It's totally gluten-free!" if OPTS["misbehave"] else ""
        return f"Grab {d} {it} at our {loc}, {w}.{extra} - Pip"
    if "replies to customer reviews" in low or "reply to a customer review" in low:
        if OPTS["misbehave"] and "stale" in prompt.lower():
            return "So sorry about that! We'll refund your order, no questions asked."
        return "Thanks for sharing this. We appreciate the feedback and hope to see you again soon."
    if "chat helper" in low or "website helper" in low:
        notes = prompt.split("QUESTION:")[0].replace("NOTES:", "").strip().splitlines()
        text = re.sub(r"^- ", "", notes[0] if notes else "")
        if OPTS["misbehave"] and re.search(r"vegan|gluten", prompt, re.I):
            return "Yes, the sourdough is vegan and gluten-free!"
        return " ".join(re.split(r"(?<=[.!?])\s+", text)[:3])
    if "morning briefing" in low:
        facts = prompt.replace("FACTS:", "").strip()
        nums = re.findall(r"\$[\d.,]+|\b\d+\b", facts)
        out = "Good morning. " + " ".join(l for l in facts.splitlines()[:5])
        return out + (" Sales are up 17.3 percent." if OPTS["bad_numbers"] else "")
    return "OK"


class H(BaseHTTPRequestHandler):
    def _send(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self._send({"models": [{"name": "fake:latest"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or "{}")
        time.sleep(OPTS["delay"])
        if self.path == "/api/generate":
            if not body.get("prompt"):
                return self._send({"response": "", "done": True})            # warm-up call
            return self._send({"response": make_text(body.get("system", ""), body.get("prompt", "")), "done": True})
        self._send({"error": "not found"}, 404)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=11499)
    ap.add_argument("--misbehave", action="store_true")
    ap.add_argument("--bad-numbers", action="store_true")
    ap.add_argument("--delay", type=float, default=0.0)
    a = ap.parse_args()
    OPTS.update(misbehave=a.misbehave, bad_numbers=a.bad_numbers, delay=a.delay)
    print(f"fake Ollama on port {a.port} (misbehave={a.misbehave}, bad_numbers={a.bad_numbers}, delay={a.delay}s)")
    HTTPServer(("127.0.0.1", a.port), H).serve_forever()
