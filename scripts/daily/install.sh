#!/usr/bin/env bash
# Установить таймер systemd пользователя для ежедневного запуска.
#   scripts/daily/install.sh            — установить и включить
#   scripts/daily/install.sh --remove   — выключить и удалить
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
UNITS="$HOME/.config/systemd/user"

if [[ "${1:-}" == "--remove" ]]; then
    systemctl --user disable --now elastomers-daily.timer || true
    rm -f "$UNITS/elastomers-daily.service" "$UNITS/elastomers-daily.timer"
    systemctl --user daemon-reload
    echo "таймер удалён"
    exit 0
fi

mkdir -p "$UNITS"
cp "$HERE/elastomers-daily.service" "$HERE/elastomers-daily.timer" "$UNITS/"
chmod +x "$HERE/run.sh"
systemctl --user daemon-reload
systemctl --user enable --now elastomers-daily.timer
systemctl --user list-timers elastomers-daily.timer --no-pager
