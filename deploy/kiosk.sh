#!/usr/bin/env bash
# Called by ~/.config/labwc/autostart. Waits for the dashboard, then opens Chromium full screen.
for _ in $(seq 1 60); do curl -sf http://localhost:8501/_stcore/health > /dev/null && break; sleep 2; done
# Raspberry Pi OS Bookworm calls it chromium-browser; newer releases call it chromium.
BROWSER="$(command -v chromium-browser || command -v chromium)"
exec "$BROWSER" --kiosk --noerrdialogs --disable-infobars --no-first-run --disable-session-crashed-bubble http://localhost:8501
