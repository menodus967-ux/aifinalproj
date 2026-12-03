"""Posters: an AI picture (no text in it) + the REAL text added by Python with Pillow.

Image backends, tried in this order:
  1. Cloudflare Workers AI, model @cf/black-forest-labs/flux-1-schnell (needs CF_ACCOUNT_ID + CF_API_TOKEN).
  2. Pollinations.ai (no key). Anonymous limit: one request at a time, at least 45 seconds apart, a small watermark in the corner.
     We wait out the gap, respect Retry-After, and never run two requests at once (a lock file).
  3. A branded template drawn by Python (uses assets/banner.png if you have one). The poster ALWAYS renders.

Keys are read from ~/.tidecrew.env (KEY=value lines) or environment variables. They are never written to the repo, the logs,
the cache or the screen. Posters are only made when the owner clicks "Create poster" (protects the free quota).
Output: cache/posters/<name>_social.png (1080x1350) and <name>_print.png (1275x1650), plus cache/posters/index.json.
The backend that made each picture is stored in index.json and shown ONLY on the How It Works tab.
No Streamlit in here.   Run a test:  .venv/bin/python -m agents.posters [--offline]
"""
import base64
import fcntl
import io
import json
import os
import re
import sys
import time
import urllib.parse
from datetime import datetime
from pathlib import Path

import requests
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

import config
from agents import compliance, llm
from agents.common import CACHE_DIR, log_action
from agents.issues import plural

AGENT = "Poster Agent"
ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
FONTS = ASSETS / "fonts"
OUT = CACHE_DIR / "posters"
INDEX = OUT / "index.json"
SIZES = {"social": (1080, 1350), "print": (1275, 1650)}
NAVY, SAND, WARM, SEAFOAM, CORAL = (27, 47, 75), (230, 211, 179), (251, 247, 240), (127, 181, 176), (224, 122, 95)
CF_URL = "https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/" + config.CF_MODEL
POLL_URL = "https://image.pollinations.ai/prompt/{prompt}?width=768&height=768&seed={seed}"
TIMEOUT = 90
_W0, _W1 = config.DEMO_DATE.toordinal() + 1, config.DEMO_DATE.toordinal() + 7
WEEK_TXT = (f"{datetime.fromordinal(_W0):%b} {datetime.fromordinal(_W0).day} - {datetime.fromordinal(_W1):%b} {datetime.fromordinal(_W1).day}")
OFFLINE = {"on": os.getenv("TIDECREW_POSTERS_OFFLINE") == "1"}     # --offline / tests: skip the network, use the template


# ------------------------------------------------------------------------------------------------ secrets (never printed)
def load_secrets() -> dict:
    """CF_ACCOUNT_ID / CF_API_TOKEN from the environment, else from ~/.tidecrew.env. Returns only what it finds."""
    found = {}
    p = Path(config.SECRETS_FILE)
    if p.exists():
        for line in p.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                found[k.strip()] = v.strip().strip('"').strip("'")
    for k in ("CF_ACCOUNT_ID", "CF_API_TOKEN"):
        if os.getenv(k):
            found[k] = os.environ[k]
    return {k: found[k] for k in ("CF_ACCOUNT_ID", "CF_API_TOKEN") if found.get(k)}


def _scrub(text: str, secrets: dict) -> str:
    """Remove any key from an error message before it can reach a log."""
    for v in secrets.values():
        text = text.replace(v, "***")
    return re.sub(r"accounts/[0-9a-f]{20,}", "accounts/***", text)


# ------------------------------------------------------------------------------------------------ image backends
def scene_prompt(item: str, goal: str) -> str:
    """Scene only. The picture must contain NO text: Python adds the real words afterwards."""
    mood = {"surplus": "late-afternoon golden light", "slow_days": "quiet sunny morning", "seasonal": "cozy holiday string lights",
            "catering": "a tidy office meeting table with a catering tray"}.get(goal, "soft morning light")
    return (f"A plate of {plural(item)} on a wooden café counter, a coffee cup beside it, a calm Gulf of Mexico shoreline seen through a "
            f"window behind, {mood}. Flat vector illustration, navy blue and sand and warm white palette, clean shapes, centered, "
            f"plenty of empty space. Absolutely no text, no letters, no words, no numbers, no logos, no signs.")


def _cloudflare(prompt: str, secrets: dict) -> Image.Image:
    r = requests.post(CF_URL.format(account=secrets["CF_ACCOUNT_ID"]), timeout=TIMEOUT,
                      headers={"Authorization": f"Bearer {secrets['CF_API_TOKEN']}"}, json={"prompt": prompt, "steps": 4})
    r.raise_for_status()
    b64 = (r.json().get("result") or {}).get("image")
    if not b64:
        raise RuntimeError("Cloudflare answered without an image")
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")


def _pollinations(prompt: str, seed: int) -> Image.Image:
    """One request at a time (file lock) and at least POLLINATIONS_GAP_SECONDS after the previous one."""
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = OUT / ".pollinations.json"
    with open(OUT / ".pollinations.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        last = json.loads(stamp.read_text()).get("last", 0) if stamp.exists() else 0
        wait = config.POLLINATIONS_GAP_SECONDS - (time.time() - last)
        if wait > 0:
            time.sleep(wait)
        url = POLL_URL.format(prompt=urllib.parse.quote(prompt, safe=""), seed=seed)
        try:
            for attempt in range(2):
                r = requests.get(url, timeout=TIMEOUT)
                if r.status_code == 429 and attempt == 0:
                    retry = int(r.headers.get("Retry-After", "60") or 60)
                    if retry > 90:
                        raise RuntimeError(f"Pollinations asked us to wait {retry}s")
                    time.sleep(retry)
                    continue
                r.raise_for_status()
                if not r.headers.get("Content-Type", "image/").startswith("image/"):
                    raise RuntimeError("Pollinations did not return an image")
                return Image.open(io.BytesIO(r.content)).convert("RGB")
            raise RuntimeError("Pollinations kept answering 429")
        finally:
            stamp.write_text(json.dumps({"last": time.time()}))


def _template_art(size: tuple[int, int]) -> Image.Image:
    """Backend 3: always works. Uses assets/banner.png if present, else draws a simple navy/sand café-by-the-sea scene."""
    banner = ASSETS / "banner.png"
    if banner.exists():
        try:
            return ImageOps.fit(Image.open(banner).convert("RGB"), size)
        except OSError:
            pass
    w, h = size
    img = Image.new("RGB", size, WARM)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w, int(h * 0.58)], fill=SAND)                                      # sky
    d.ellipse([int(w * 0.66), int(h * 0.08), int(w * 0.86), int(h * 0.08) + int(w * 0.2)], fill=WARM)   # sun
    d.rectangle([0, int(h * 0.4), w, int(h * 0.58)], fill=NAVY)                           # sea
    for k in range(3):
        y = int(h * 0.43) + k * int(h * 0.05)
        for x in range(-30, w + 60, 70):
            d.arc([x, y, x + 70, y + 28], 200, 340, fill=SEAFOAM if k == 1 else WARM, width=5)
    d.rectangle([0, int(h * 0.58), w, int(h * 0.64)], fill=(176, 132, 84))               # counter edge
    d.rectangle([0, int(h * 0.64), w, h], fill=(201, 156, 104))                          # counter
    cx, cy = int(w * 0.36), int(h * 0.62)                                                 # plate + croissant-like pastry
    d.ellipse([cx - int(w * 0.24), cy - int(h * 0.04), cx + int(w * 0.24), cy + int(h * 0.06)], fill=WARM, outline=NAVY, width=4)
    for k, (dx, r) in enumerate([(-0.13, 0.07), (-0.06, 0.085), (0.02, 0.09), (0.1, 0.085), (0.17, 0.07)]):
        x0 = cx + int(w * dx)
        d.ellipse([x0 - int(w * r), cy - int(h * 0.1), x0 + int(w * r), cy + int(h * 0.02)], fill=(214, 160, 94) if k % 2 else (196, 138, 72),
                  outline=(150, 100, 50), width=3)
    ux, uy = int(w * 0.74), int(h * 0.5)                                                 # coffee cup
    d.ellipse([ux - int(w * 0.12), uy + int(h * 0.1), ux + int(w * 0.12), uy + int(h * 0.15)], fill=WARM, outline=NAVY, width=4)
    d.rounded_rectangle([ux - int(w * 0.08), uy - int(h * 0.02), ux + int(w * 0.08), uy + int(h * 0.12)], 18, fill=NAVY)
    d.arc([ux + int(w * 0.05), uy + int(h * 0.01), ux + int(w * 0.13), uy + int(h * 0.08)], 270, 90, fill=NAVY, width=10)
    for k in range(3):                                                                    # steam
        x = ux - int(w * 0.04) + k * int(w * 0.04)
        d.arc([x - 12, uy - int(h * 0.12), x + 12, uy - int(h * 0.04)], 90, 270, fill=WARM, width=5)
    return img


def get_image(prompt: str, seed: int, size: tuple[int, int] = (1200, 640)) -> tuple[Image.Image, str, str]:
    """Returns (picture, backend, note). Never raises."""
    secrets = {} if OFFLINE["on"] else load_secrets()
    notes = []
    if secrets.get("CF_ACCOUNT_ID") and secrets.get("CF_API_TOKEN"):
        try:
            return _cloudflare(prompt, secrets), "cloudflare", "Cloudflare Workers AI (flux-1-schnell)"
        except Exception as e:                                                            # noqa: BLE001
            notes.append("Cloudflare failed: " + _scrub(f"{type(e).__name__}: {e}", secrets)[:120])
    else:
        notes.append("Cloudflare skipped: no CF_ACCOUNT_ID / CF_API_TOKEN")
    if not OFFLINE["on"]:
        try:
            return _pollinations(prompt, seed), "pollinations", "; ".join(notes + ["Pollinations.ai"])
        except Exception as e:                                                            # noqa: BLE001
            notes.append("Pollinations failed: " + _scrub(f"{type(e).__name__}: {e}", secrets)[:120])
    else:
        notes.append("network off (offline mode)")
    return _template_art(size), "template", "; ".join(notes + ["branded template"])


# ------------------------------------------------------------------------------------------------ Pillow composition
def _font(kind: str, px: int) -> ImageFont.FreeTypeFont:
    files = {"head": ["Fraunces-Bold.ttf"], "semi": ["Fraunces-SemiBold.ttf"], "body": ["NunitoSans-Regular.ttf"], "bold": ["NunitoSans-Bold.ttf"]}[kind]
    dejavu = "DejaVuSans-Bold.ttf" if kind in ("head", "bold", "semi") else "DejaVuSans.ttf"
    for path in [FONTS / f for f in files] + [Path("/usr/share/fonts/truetype/dejavu") / dejavu]:
        try:
            return ImageFont.truetype(str(path), px)
        except OSError:
            continue
    return ImageFont.load_default(size=px)


def _wrap(draw: ImageDraw.ImageDraw, text: str, font, max_w: int) -> list[str]:
    lines, cur = [], ""
    for word in text.split():
        trial = (cur + " " + word).strip()
        if draw.textlength(trial, font=font) <= max_w or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = word
    return lines + ([cur] if cur else [])


def _fit(draw, text: str, kind: str, start_px: int, max_w: int, max_lines: int):
    """Largest font size (down to 40% of start) at which the text fits in max_lines."""
    px = start_px
    while px > start_px * 0.4:
        f = _font(kind, px)
        lines = _wrap(draw, text, f, max_w)
        if len(lines) <= max_lines:
            return f, lines
        px -= 4
    f = _font(kind, px)
    return f, _wrap(draw, text, f, max_w)[:max_lines]


def _logo(px: int) -> Image.Image:
    p = ASSETS / "logo.png"
    if p.exists():
        try:
            im = Image.open(p).convert("RGBA")
            im.thumbnail((px, px))
            return im
        except OSError:
            pass
    im = Image.new("RGBA", (px, px), (0, 0, 0, 0))                                       # drawn fallback badge
    d = ImageDraw.Draw(im)
    d.ellipse([0, 0, px - 1, px - 1], fill=NAVY)
    f = _font("head", int(px * 0.4))
    d.text((px / 2, px / 2), "TW", font=f, fill=SAND, anchor="mm")
    return im


def compose(art: Image.Image, texts: dict, size: tuple[int, int]) -> Image.Image:
    """Picture on top, navy panel with the real words, sand footer with logo and name. texts: headline, tagline, when, where."""
    W, H = size
    pad = int(W * 0.07)
    art_h = int(H * 0.5)
    foot_h = int(H * 0.095)
    poster = Image.new("RGB", size, NAVY)
    poster.paste(ImageOps.fit(art.convert("RGB"), (W, art_h), method=Image.LANCZOS), (0, 0))
    d = ImageDraw.Draw(poster)
    d.rectangle([0, art_h, W, art_h + int(H * 0.01)], fill=CORAL)                       # accent stripe
    y = art_h + int(H * 0.045)
    f, lines = _fit(d, texts["headline"], "head", int(W * 0.085), W - 2 * pad, 2)
    for ln in lines:
        d.text((pad, y), ln, font=f, fill=WARM)
        y += int(f.size * 1.1)
    if texts.get("tagline"):
        y += int(H * 0.006)
        f, lines = _fit(d, texts["tagline"], "semi", int(W * 0.045), W - 2 * pad, 1)
        d.text((pad, y), lines[0], font=f, fill=SAND)
        y += int(f.size * 1.3)
    # WHEN / WHERE side by side, anchored above the footer
    col_w = (W - 2 * pad - int(W * 0.05)) // 2
    lab = _font("bold", int(W * 0.022))
    row_y = max(y + int(H * 0.025), H - foot_h - int(H * 0.13))
    for k, (label, value) in enumerate((("WHEN", texts["when"]), ("WHERE", texts["where"]))):
        x = pad + k * (col_w + int(W * 0.05))
        d.text((x, row_y), label, font=lab, fill=SEAFOAM)
        f, lines = _fit(d, value, "bold", int(W * 0.034), col_w, 2)
        yy = row_y + int(W * 0.034)
        for ln in lines:
            d.text((x, yy), ln, font=f, fill=WARM)
            yy += int(f.size * 1.2)
    # footer
    d.rectangle([0, H - foot_h, W, H], fill=SAND)
    lg = _logo(int(foot_h * 0.72))
    poster.paste(lg, (pad, H - foot_h + (foot_h - lg.height) // 2), lg)
    d.text((pad + lg.width + int(W * 0.025), H - foot_h / 2), "Tidewater Bakehouse & Café", font=_font("head", int(W * 0.038)),
           fill=NAVY, anchor="lm")
    d.text((W - pad, H - foot_h / 2), "St. Pete, FL", font=_font("bold", int(W * 0.026)), fill=NAVY, anchor="rm")
    return poster


# ------------------------------------------------------------------------------------------------ the whole thing
def poster_texts(offer: dict, goal: str) -> dict:
    """Headline and details are Python; only the short tagline may come from the LLM (and it must pass compliance)."""
    where = "Downtown & Beach" if offer["location"] == "both locations" else f"Tidewater {offer['location']}"
    texts = {"headline": offer["offer"][0].upper() + offer["offer"][1:], "item": offer["item"],
             "when": f"{offer['days_text']}, {offer['window']} · {WEEK_TXT}", "where": where}
    fb = {"surplus": "Fresh from the oven, still warm", "slow_days": "Your new favorite weekday ritual",
          "seasonal": "Little treats for the holidays", "catering": "Breakfast for the whole team"}.get(goal, "Baked with love by the bay")
    prompt, ver = llm.load_prompt("tagline")
    tag, source = llm.split(llm.generate(prompt, f"Item: {offer['item']}\nMood: {goal}", max_tokens=20, fallback=fb, agent=AGENT, version=ver))
    tag = tag.strip().strip('"').split("\n")[0][:60]
    full = f"{texts['headline']}. {tag}. {texts['when']}. {texts['where']}."
    chk = compliance.check(full, "promo", {"source": source})
    if chk["decision"] != "APPROVE" and source == "llm":
        tag, source = fb, "template"
        chk = compliance.check(f"{texts['headline']}. {tag}. {texts['when']}. {texts['where']}.", "promo", {"source": "template"})
    texts.update(tagline=tag, tagline_source=source)
    return {"texts": texts, "check": chk}


def create_poster(offer: dict, goal: str, seed: int | None = None) -> dict:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    seed = seed if seed is not None else int(time.time()) % 100000
    pt = poster_texts(offer, goal)
    prompt = scene_prompt(offer["item"], goal)
    art, backend, note = get_image(prompt, seed)
    name = f"{datetime.now():%Y%m%d-%H%M%S}_{goal}_{offer['item'].replace(' ', '-')}"
    files = {}
    for kind, size in SIZES.items():
        p = OUT / f"{name}_{kind}.png"
        compose(art, pt["texts"], size).save(p, optimize=True)
        files[kind] = p.name
    entry = {"name": name, "goal": goal, "offer": offer["offer"], "item": offer["item"], "location": offer["location"],
             "files": files, "texts": pt["texts"], "check": pt["check"], "backend": backend, "backend_note": note,
             "image_prompt": prompt, "seed": seed, "created_for": config.DEMO_DATE.isoformat(),
             "created_at": datetime.now().isoformat(timespec="seconds"), "seconds": round(time.time() - t0, 1)}
    idx = json.loads(INDEX.read_text()) if INDEX.exists() else []
    idx.insert(0, entry)
    INDEX.write_text(json.dumps(idx, indent=1))
    log_action(AGENT, f"{goal}: {offer['offer']}", files["social"], "POSTER_CREATED", f"Image backend: {backend}. {note}", entry["seconds"])
    return entry


def gallery() -> list[dict]:
    try:
        idx = json.loads(INDEX.read_text())
    except (OSError, ValueError):
        return []
    return [e for e in idx if (OUT / e["files"]["social"]).exists()]


if __name__ == "__main__":
    if "--offline" in sys.argv:
        OFFLINE["on"] = True
    if "--skip-llm" in sys.argv:
        llm.set_disabled(True)
    from agents.common import load_cache
    plan = (load_cache("marketing") or {}).get("goals", {}).get("surplus")
    if not plan:
        sys.exit("Run python -m agents.marketing first.")
    e = create_poster(plan["offers"][0], "surplus")
    print(f"{e['files']} via {e['backend']} in {e['seconds']}s")
