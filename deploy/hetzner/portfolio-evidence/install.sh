#!/usr/bin/env bash
set -euo pipefail
[[ $(hostname -s) == trader-research ]]
[[ $(timedatectl show -p NTPSynchronized --value) == yes ]]
base=/opt/trader-portfolio-evidence
bundle=$1
install -d -m 755 "$base"
install -m 755 "$bundle/portfolio-risk-v1" "$base/"
install -m 644 "$bundle"/{collector.py,capture.py,build.json} "$base/"
install -d -m 700 /etc/trader-portfolio-evidence
install -m 600 "$bundle/upload-map" /etc/trader-portfolio-evidence/
cat > /etc/systemd/system/trader-portfolio-evidence.service <<'UNIT'
[Unit]
Description=Capture daily portfolio research evidence
After=network-online.target time-sync.target
Wants=network-online.target
[Service]
Type=oneshot
DynamicUser=yes
StateDirectory=trader-portfolio-evidence
StateDirectoryMode=0700
LoadCredential=upload-map:/etc/trader-portfolio-evidence/upload-map
NoNewPrivileges=yes
ProtectHome=yes
ProtectSystem=strict
PrivateTmp=yes
UMask=0077
ExecStart=/usr/bin/python3 /opt/trader-portfolio-evidence/capture.py
UNIT
sed 's|capture.py$|capture.py --preflight|' /etc/systemd/system/trader-portfolio-evidence.service > /etc/systemd/system/trader-portfolio-preflight.service
cat > /etc/systemd/system/trader-portfolio-evidence.timer <<'UNIT'
[Unit]
Description=Registered portfolio evidence window (UTC)
[Timer]
OnCalendar=2026-12-11..31 00:01:00 UTC
OnCalendar=2027-01-01..19 00:01:00 UTC
AccuracySec=1s
Persistent=false
[Install]
WantedBy=timers.target
UNIT
systemctl daemon-reload
systemctl start trader-portfolio-preflight.service
journalctl -u trader-portfolio-preflight.service -n 6 --no-pager
systemctl enable --now trader-portfolio-evidence.timer
systemctl list-timers trader-portfolio-evidence.timer --no-pager
