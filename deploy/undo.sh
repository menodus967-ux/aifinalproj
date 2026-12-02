#!/usr/bin/env bash
# Remove everything the deploy scripts added. Safe to run twice.
CFG="$HOME/.config/labwc"
sudo systemctl disable --now tidecrew-run.timer 2>/dev/null
sudo systemctl disable --now tidecrew.service 2>/dev/null
sudo rm -f /etc/systemd/system/tidecrew.service /etc/systemd/system/tidecrew-run.service /etc/systemd/system/tidecrew-run.timer
sudo systemctl daemon-reload
if [ -f "$CFG/autostart.tidecrew-backup" ]; then mv "$CFG/autostart.tidecrew-backup" "$CFG/autostart"
elif [ -f "$CFG/.tidecrew-created" ]; then rm -f "$CFG/autostart" "$CFG/.tidecrew-created"
elif [ -f "$CFG/autostart" ]; then sed -i '/tidecrew-kiosk/d' "$CFG/autostart"; fi
sudo raspi-config nonint do_blanking 0 || true   # screen blanking back on (the Raspberry Pi default)
echo "Removed. Reboot to finish:  sudo reboot"
