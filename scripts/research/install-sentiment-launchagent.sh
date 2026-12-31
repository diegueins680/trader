#!/usr/bin/env bash
# Hourly macOS LaunchAgent for scripts/research/collect_sentiment.py.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RUNNER_PATH="${ROOT_DIR}/scripts/research/collect_sentiment.py"
LABEL="ai.openclaw.trader.research-sentiment"
CACHE_PATH="${TRADER_SENTIMENT_CACHE:-${ROOT_DIR}/data/research/sentiment-observations.csv}"
COLLECT_MINUTE="${TRADER_SENTIMENT_COLLECT_MINUTE:-25}"
PYTHON_BIN="${TRADER_RESEARCH_PYTHON:-python3}"
PLIST_PATH="${HOME}/Library/LaunchAgents/${LABEL}.plist"
SERVICE_TARGET="gui/$(id -u)/${LABEL}"
command="${1:-status}"

usage() {
  cat <<USAGE
Usage: $(basename "$0") <install|uninstall|status|write-plist|print-plist-path>

install          Write the plist, load it, and run one collection now.
uninstall        Unload the LaunchAgent and remove only its plist.
status           Show launchd state and the collector's last-run record.
write-plist      Validate and write the plist without loading it.
print-plist-path Print the exact LaunchAgent plist path.
USAGE
}

validate() {
  PYTHON_BIN="$(command -v "${PYTHON_BIN}" 2>/dev/null || true)"
  if [[ -z "${PYTHON_BIN}" || ! -x "${PYTHON_BIN}" ]]; then
    printf 'A runnable python3 is required; set TRADER_RESEARCH_PYTHON.\n' >&2
    exit 1
  fi
  if [[ "${CACHE_PATH}" != /* ]]; then
    printf 'TRADER_SENTIMENT_CACHE must be an absolute path for launchd.\n' >&2
    exit 1
  fi
  if [[ ! "${COLLECT_MINUTE}" =~ ^[0-9]{1,2}$ ]] || (( 10#${COLLECT_MINUTE} > 59 )); then
    printf 'TRADER_SENTIMENT_COLLECT_MINUTE must be an integer from 0 through 59.\n' >&2
    exit 1
  fi
  COLLECT_MINUTE="$((10#${COLLECT_MINUTE}))"
  if [[ ! -f "${RUNNER_PATH}" ]]; then
    printf 'Sentiment collector not found: %s\n' "${RUNNER_PATH}" >&2
    exit 1
  fi
  STATE_DIR="$(dirname "${CACHE_PATH}")/.collector"
  mkdir -p "${STATE_DIR}" "$(dirname "${PLIST_PATH}")"
}

write_plist() {
  validate
  "${PYTHON_BIN}" - "${PLIST_PATH}" "${LABEL}" "${PYTHON_BIN}" "${RUNNER_PATH}" "${ROOT_DIR}" \
    "${HOME}" "/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin" "${CACHE_PATH}" "${COLLECT_MINUTE}" "${STATE_DIR}" \
    "${TRADER_SENTIMENT_DERIBIT_CURRENCIES:-}" "${TRADER_SENTIMENT_POLYMARKET_TAGS:-}" \
    "${TRADER_SENTIMENT_KALSHI_SERIES:-}" "${TRADER_SENTIMENT_FRED_SERIES:-}" <<'PY'
import os
import plistlib
import sys
import tempfile

plist_path, label, python_bin, runner, root, home, path_value, cache, minute, state_dir = sys.argv[1:11]
# launchd does not inherit the installing shell: keep the source overrides in the plist.
overrides = dict(
    zip(
        (
            "TRADER_SENTIMENT_DERIBIT_CURRENCIES",
            "TRADER_SENTIMENT_POLYMARKET_TAGS",
            "TRADER_SENTIMENT_KALSHI_SERIES",
            "TRADER_SENTIMENT_FRED_SERIES",
        ),
        sys.argv[11:15],
    )
)
payload = {
    "Label": label,
    "ProgramArguments": [python_bin, runner],
    "WorkingDirectory": root,
    "EnvironmentVariables": {
        "HOME": home,
        "PATH": path_value,
        "TRADER_SENTIMENT_CACHE": cache,
        **{name: value for name, value in overrides.items() if value.strip()},
    },
    "RunAtLoad": True,
    "StartCalendarInterval": {"Minute": int(minute)},
    "ProcessType": "Background",
    "StandardOutPath": os.path.join(state_dir, "sentiment-launchd.stdout.log"),
    "StandardErrorPath": os.path.join(state_dir, "sentiment-launchd.stderr.log"),
}
descriptor, temporary = tempfile.mkstemp(dir=os.path.dirname(plist_path), suffix=".tmp")
try:
    with os.fdopen(descriptor, "wb") as handle:
        plistlib.dump(payload, handle, fmt=plistlib.FMT_XML, sort_keys=False)
    with open(temporary, "rb") as handle:
        if plistlib.load(handle) != payload:
            raise RuntimeError("generated LaunchAgent plist did not round-trip")
    os.replace(temporary, plist_path)
finally:
    if os.path.exists(temporary):
        os.unlink(temporary)
PY
  printf 'Wrote %s\n' "${PLIST_PATH}"
}

case "${command}" in
  install)
    launchctl bootout "${SERVICE_TARGET}" >/dev/null 2>&1 || true
    write_plist
    launchctl bootstrap "gui/$(id -u)" "${PLIST_PATH}"
    printf 'Loaded %s (minute %s of every hour, and once now)\n' "${LABEL}" "${COLLECT_MINUTE}"
    ;;
  uninstall)
    launchctl bootout "${SERVICE_TARGET}" >/dev/null 2>&1 || true
    rm -f "${PLIST_PATH}"
    printf 'Removed %s\n' "${PLIST_PATH}"
    ;;
  status)
    if launchctl print "${SERVICE_TARGET}" >/dev/null 2>&1; then
      printf 'launchd: loaded (%s)\n' "${LABEL}"
    else
      printf 'launchd: not loaded (%s)\n' "${LABEL}"
    fi
    if [[ -f "${PLIST_PATH}" ]]; then
      CACHE_PATH="$(/usr/libexec/PlistBuddy -c 'Print :EnvironmentVariables:TRADER_SENTIMENT_CACHE' "${PLIST_PATH}")"
    fi
    STATUS_PATH="$(dirname "${CACHE_PATH}")/.collector/sentiment-last-run.json"
    if [[ -f "${STATUS_PATH}" ]]; then cat "${STATUS_PATH}"; else printf 'No run recorded at %s\n' "${STATUS_PATH}"; fi
    ;;
  write-plist) write_plist ;;
  print-plist-path) printf '%s\n' "${PLIST_PATH}" ;;
  *) usage; exit 1 ;;
esac
