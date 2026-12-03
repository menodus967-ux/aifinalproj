"""Poster pipeline tests with the network MOCKED (no real Cloudflare or Pollinations calls, no keys needed).

  python -m tests.test_posters

Cases: (1) Cloudflare succeeds; (2) Cloudflare fails -> Pollinations; (3) both fail -> branded template;
(4) Pollinations answers 429 with Retry-After -> we wait and retry once; (5) keys never appear in index.json or the audit log;
(6) both poster sizes are written at the right pixel sizes.
"""
import base64
import io
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest import mock

from PIL import Image

import config
from agents import llm, posters
from agents.common import AUDIT_FILE

FAKE = {"CF_ACCOUNT_ID": "0123456789abcdef0123456789abcdef", "CF_API_TOKEN": "tok_SECRET_should_never_be_logged"}
OFFER = {"item": "croissant", "location": "Downtown", "offer": "20% off croissants", "days_text": "Mon & Tue", "window": "3-5pm"}


def _jpeg(color=(200, 120, 60)) -> bytes:
    b = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(b, "JPEG")
    return b.getvalue()


class Resp:
    def __init__(self, status=200, json_body=None, content=b"", headers=None):
        self.status_code, self._json, self.content = status, json_body, content
        self.headers = headers or {"Content-Type": "image/jpeg"}

    def json(self):
        return self._json

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code} for a request that used {FAKE['CF_API_TOKEN']}")   # tries to leak the key


def run() -> int:
    tmp = Path(tempfile.mkdtemp())
    posters.OUT, posters.INDEX = tmp / "posters", tmp / "posters" / "index.json"
    config.POLLINATIONS_GAP_SECONDS = 0
    posters.OFFLINE["on"] = False                    # the network is mocked, so the real code path must run
    llm.set_disabled(True)
    results = []

    def case(name, post, get, want, sleeps=None):
        with mock.patch.object(posters, "load_secrets", return_value=dict(FAKE)), \
             mock.patch.object(posters.requests, "post", side_effect=post), \
             mock.patch.object(posters.requests, "get", side_effect=get), \
             mock.patch.object(posters.time, "sleep") as sl:
            e = posters.create_poster(OFFER, "surplus", seed=7)
        ok = e["backend"] == want and (sleeps is None or [c.args[0] for c in sl.call_args_list] == sleeps)
        results.append((name, ok, e["backend"]))
        return e

    cf_ok = lambda *a, **k: Resp(json_body={"result": {"image": base64.b64encode(_jpeg()).decode()}, "success": True})
    cf_bad = lambda *a, **k: Resp(status=500, json_body={"success": False})
    poll_ok = lambda *a, **k: Resp(content=_jpeg((60, 120, 200)))
    poll_bad = lambda *a, **k: Resp(status=503, content=b"")
    calls = iter([Resp(status=429, headers={"Retry-After": "12", "Content-Type": "text/plain"}), Resp(content=_jpeg())])

    e1 = case("1 Cloudflare succeeds", cf_ok, poll_bad, "cloudflare")
    case("2 Cloudflare fails -> Pollinations", cf_bad, poll_ok, "pollinations")
    case("3 both fail -> template", cf_bad, poll_bad, "template")
    case("4 Pollinations 429 + Retry-After 12 -> wait, retry", cf_bad, lambda *a, **k: next(calls), "pollinations", sleeps=[12])

    text = posters.INDEX.read_text() + (AUDIT_FILE.read_text() if AUDIT_FILE.exists() else "")
    results.append(("5 keys never stored", FAKE["CF_API_TOKEN"] not in text and FAKE["CF_ACCOUNT_ID"] not in text, "checked index + audit log"))
    sizes = {k: Image.open(posters.OUT / f).size for k, f in e1["files"].items()}
    results.append(("6 sizes 1080x1350 and 1275x1650", sizes == {"social": (1080, 1350), "print": (1275, 1650)}, str(sizes)))
    for name, ok, info in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}  ({info})")
    bad = sum(not ok for _, ok, _ in results)
    print("ALL POSTER TESTS PASS" if not bad else f"{bad} FAILED")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(run())
