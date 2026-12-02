#!/usr/bin/env bash
# Open the dashboard full screen in Chromium when the desktop starts (Raspberry Pi OS Bookworm, labwc/Wayland).
# Your old autostart file is saved first. Undo with deploy/undo.sh.
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CFG="$HOME/.config/labwc"
mkdir -p "$CFG"
if [ -f "$CFG/autostart" ] && [ ! -f "$CFG/autostart.tidecrew-backup" ]; then cp "$CFG/autostart" "$CFG/autostart.tidecrew-backup"; fi
if [ ! -f "$CFG/autostart" ]; then
  # no personal autostart yet: start from the system one so the panel, wallpaper etc. still load
  if [ -f /etc/xdg/labwc/autostart ]; then cp /etc/xdg/labwc/autostart "$CFG/autostart"; else : > "$CFG/autostart"; touch "$CFG/.tidecrew-created"; fi
fi
grep -q "tidecrew-kiosk" "$CFG/autostart" || echo "bash $DIR/deploy/kiosk.sh  # tidecrew-kiosk" >> "$CFG/autostart"
# keep the screen awake (same switch as Preferences > Raspberry Pi Configuration > Display > Screen Blanking > Disabled)
sudo raspi-config nonint do_blanking 1 || echo "Could not change screen blanking automatically: use Preferences > Raspberry Pi Configuration > Display > Screen Blanking > Disabled."
echo "Done. Reboot to test:  sudo reboot"
