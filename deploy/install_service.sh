#!/usr/bin/env bash
# Start the dashboard automatically at boot (systemd). Undo with deploy/undo.sh.
#   bash deploy/install_service.sh              dashboard service only
#   bash deploy/install_service.sh --with-timer also refresh the agents every day at 5:00 am
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -x "$DIR/.venv/bin/streamlit" ] || { echo "Run setup_pi.sh first: $DIR/.venv/bin/streamlit is missing."; exit 1; }
for f in tidecrew.service tidecrew-run.service; do
  sed -e "s|__USER__|$(id -un)|g" -e "s|__DIR__|$DIR|g" "$DIR/deploy/$f" | sudo tee "/etc/systemd/system/$f" > /dev/null
done
sudo systemctl daemon-reload
sudo systemctl enable --now tidecrew.service
if [ "${1:-}" = "--with-timer" ]; then
  sudo cp "$DIR/deploy/tidecrew-run.timer" /etc/systemd/system/tidecrew-run.timer
  sudo systemctl daemon-reload && sudo systemctl enable --now tidecrew-run.timer
fi
sleep 3
systemctl is-active tidecrew.service && echo "Dashboard is running at http://localhost:8501 and will start at every boot."
