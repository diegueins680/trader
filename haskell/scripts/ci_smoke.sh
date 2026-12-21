#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
haskell_dir="$(cd "$script_dir/.." && pwd)"
repo_root="$(cd "$haskell_dir/.." && pwd)"

tmpdir="$(mktemp -d)"
trap 'rm -rf "$tmpdir"' EXIT

cd "$haskell_dir"

trader_bin="$(cabal list-bin exe:trader-hs)"
merge_bin="$(cabal list-bin exe:merge-top-combos)"
optimize_bin="$(cabal list-bin exe:optimize-equity)"

trader_out="$tmpdir/trader-smoke.json"
"$trader_bin" \
  --data "$repo_root/data/sample_prices.csv" \
  --price-column close \
  --epochs 1 \
  --hidden-size 4 \
  --json >"$trader_out"

grep -q '"backtest"' "$trader_out"
grep -q '"finalEquity"' "$trader_out"

merge_in="$tmpdir/merge-input.jsonl"
cat >"$merge_in" <<'EOF'
{"ok":true,"finalEquity":123.45,"params":{"platform":"binance","symbol":"BTCUSDT","method":"kalman"}}
EOF

merge_out="$tmpdir/top-combos.json"
"$merge_bin" \
  --top-json "$tmpdir/base-top-combos.json" \
  --from-jsonl "$merge_in" \
  --out "$merge_out" >/dev/null

grep -q '"finalEquity": 123.45' "$merge_out"
grep -q '"platform": "binance"' "$merge_out"
grep -q '"symbol": "BTCUSDT"' "$merge_out"

optimize_args=(
  --data "$repo_root/data/sample_prices.csv"
  --price-column close
  --binary "$trader_bin"
  --trials 1
  --seed-trials 0
  --seed 7
  --bars-min 220
  --bars-max 220
  --epochs-min 1
  --epochs-max 1
  --hidden-size-min 4
  --hidden-size-max 4
  --timeout-sec 30
  --no-sweep-threshold
  --min-round-trips 0
  --min-exposure 0
  --min-sharpe 0
  --min-calmar 0
  --min-wf-sharpe-mean 0
  --max-wf-sharpe-std 999999
  --min-annualized-return -999999
  --min-win-rate 0
  --min-profit-factor 0
)

optimize_out="$tmpdir/optimizer-smoke.jsonl"
optimize_log="$tmpdir/optimizer-smoke.log"
if ! "$optimize_bin" "${optimize_args[@]}" --output "$optimize_out" >"$optimize_log" 2>&1; then
  cat "$optimize_log"
  exit 1
fi

grep -q '"ok":true' "$optimize_out"
grep -q '"source":"csv"' "$optimize_out"

# With take-profit-first sampling off (the default) every trial runs stop-first,
# so a board row scored with the take-profit filling first must not be a prior.
prior_json="$tmpdir/prior-top-combos.json"
cat >"$prior_json" <<'EOF'
{"combos":[
{"finalEquity":1.2,"params":{"platform":"binance","symbol":"BTCUSDT","interval":"1h","method":"11","intrabarFill":"stop-first"},"metrics":{"roundTrips":20,"tradeCount":40}},
{"finalEquity":1.3,"params":{"platform":"binance","symbol":"BTCUSDT","interval":"1h","method":"10","intrabarFill":"take-profit-first"},"metrics":{"roundTrips":20,"tradeCount":40}}
]}
EOF
prior_out="$tmpdir/optimizer-prior-smoke.jsonl"
prior_log="$tmpdir/optimizer-prior-smoke.log"
if ! "$optimize_bin" "${optimize_args[@]}" \
  --output "$prior_out" \
  --prior-json "$prior_json" \
  --prior-sample-prob 0.000001 \
  --prior-top-fraction 1 \
  --prior-seed-count 0 >"$prior_log" 2>&1; then
  cat "$prior_log"
  exit 1
fi

if ! grep -q 'Empirical optimizer priors: using 1/2 rows .* methods=11:1 ' "$prior_log"; then
  echo "A take-profit-first board row was used as an optimizer prior:" >&2
  grep 'Empirical optimizer priors' "$prior_log" >&2 || cat "$prior_log" >&2
  exit 1
fi

if [[ -n "${TRADER_TEST_DB_URL:-}" ]]; then
  command -v node >/dev/null || { echo "Node is required for database fingerprint integration." >&2; exit 1; }
  command -v "${TRADER_TEST_PSQL_BIN:-psql}" >/dev/null || { echo "psql is required for database fingerprint integration." >&2; exit 1; }
  node "$script_dir/test_top_combos_fingerprint.mjs" "$trader_bin"
else
  echo "Database fingerprint integration skipped (TRADER_TEST_DB_URL is not set)."
fi

echo "Smoke checks passed."
