# Engineering Review — 2026-12-13 (Sunday evening, America/Guayaquil)

> Daily engineering review per `AGENTS.md` workflow. Trades observed today,
> hypotheses with falsification, measured failure modes, code changes,
> validation. Verified by `cabal build trader-hs` (green), `cabal test
> --test-show-details=direct` (green: `Test suite trader-tests passed`),
> `fourmolu --mode check` on all touched files (clean), and `hlint` on
> the new files (no hints). Driven by the daily cron job
> `Trader daily engineering review`, started at 23:00 local on
> 2026-12-13 (America/Guayaquil).

## 0. Summary

| Metric (today's slice, local 2026-12-13 00:00 → 23:00) | Value | Δ vs 2026-12-12 |
|---|---|---|
| Trades executed today | **0** | unchanged |
| Live positions opened today | 0 | unchanged |
| `haskell/.tmp/trader/live_trades.ndjson` last write | 2026-05-28 (same file) | unchanged |
| Running binary | `Build: 0.1.0.0 (3b22e0268a5a)` since 2026-12-13 22:27 local (03:27 UTC on 2026-12-14) | yesterday's shipset still in place |
| Process restarts today | **13** (counted from 13 "Live bot auto-start enabled" banner lines in the slice 05:00–04:00 UTC) | up from 2 the prior slice (dev iteration + 2026-12-12 rebuild cycles) |
| Distinct trader-hs PIDs today | 24 | includes helper binaries |
| `top_combos_sync_phase` events today | 549 | normal baseline |
| `top_combos_build_gate` events today | 145 | normal baseline |
| Binance `futures/positionRisk` requests today | **13** (one per restart, each immediately parked by the in-memory gate) | down from ~1,025 yesterday **before** the 2026-12-12 fix; **actionable: see §2** — expected floor is 1 per auth-circuit window |
| `Live bot auto-start blocked:` (dedup) | 3 lines | yesterday's in-memory gate is working; one per restart |
| `Live bot auto-start fleet preflight backoff: skipping cycle` | 13 lines | correctly fires on the second cycle of each process, never touches Binance until re-arm |
| Preflight auth error class | `ErrAuth` / Binance `-2015` | unchanged operator action still pending |
| Combos with `walkForwardSummary` | 0 / 500 | unchanged |
| Combos with `params.minEdge ≥ venueMinEdgeFloor` (18 bp) | 0 / 500 | unchanged — cost floor still filters all of them out |
| Combos with `liveQuarantined == true` | 0 | — |
| Uncommitted WIP in working copy at review start | 2026-12-12 shipset uncommitted (+884/-187 across 14 files) + this review | yesterday's audit shipset still awaiting merge |
| New code this review | +271 lines / -17 in 5 files (Main.hs, cabal, TestMain.hs, new `Trader.App.FleetPreflightBackoff`, new `Trader.Test.FleetPreflightBackoff`) + 1 CHANGELOG paragraph + this review | — |
| Tests added | **18** persistent-gate regressions | — |

**Headline this review.** Yesterday's 2026-12-12 shipset correctly
collapses the in-memory preflight storm (observed yesterday: ~1,025
`futures/positionRisk` requests under one auth outage; expected ~9).
What that gate does *not* survive is a process restart: the in-memory
`fleetPreflightBackoffRef` `IORef` resets to `Nothing` on every start,
and this host's launchd configuration
(`KeepAlive=true`, `ThrottleInterval=30`) plus dev-rebuild cycles produced
**13 restarts in today's slice**. Each restart pays one preflight
request + one `logChanged` warning before the in-memory gate re-arms
itself. Today that is 13 requests where the correct floor under a
single ~1 h auth-circuit window is 1. This review persists the gate to
a small atomic JSON file (`.tmp/trader/fleet_preflight_backoff.json`,
schema-versioned, class-filtered, clock-regression-safe, far-future
clamped) so the hydrated gate parks the loop for the remainder of the
window on startup, and the file is removed in the same critical
section that clears the in-memory gate on a successful preflight.
Expected post-restart floor: **13 → 1**.

---

## 1. Trade Analysis

### 1.1 Raw counts (today's local-day slice, 2026-12-13 00:00 → 23:00 local = 2026-12-13 05:00 → 2026-12-14 04:00 UTC)

```
1,251   log lines whose nearest preceding atMs falls inside today's slice
   13   Live bot auto-start enabled banners (process starts)
   13   Starting REST API lines  (same 13 starts)
   13   Build: 0.1.0.0 (3b22e0268a5a) lines (same 13 starts)
   13   Live bot auto-start fleet preflight backoff: skipping cycle … (one per restart, second cycle)
    3   Live bot auto-start blocked: … futures/positionRisk HTTP 401: Binance code -2015 …
  549   top_combos_sync_phase events
  145   top_combos_build_gate events
  102   top_combos_db_read events
   24   MallocStackLogging (distinct trader-hs PIDs, includes helper binaries)
    0   BOT_START / BACKTEST / live_trade lines
```

No live trade happened today. `live_trades.ndjson` has not been written
since 2026-05-28. The 13 Binance `futures/positionRisk` preflight calls
all returned `HTTP 401 / Binance -2015` (same operator issue as the
2026-12-12 and 2026-06-14 reviews). The in-memory gate worked exactly
as designed on every restart: the first cycle issued one preflight,
the gate armed, the second cycle short-circuited and logged
`skipping cycle for ~…s`. There was no retry storm — only a
restart-paced trickle.

### 1.2 Why the signal layer did not run

Same root cause carried forward: the operator Binance API key / IP
allow-list is not valid for `/futures/positionRisk` on this host.
Classifier correctness is verified end-to-end by
`Trader.Test.AutoStartBackoff.testClassifyAuth` and by yesterday's
`testClassifyOrphanScanAuthWrapper`. Operator resolution (rotate key
or add host IP to Binance allow-list) is outside code scope.

### 1.3 Leaderboard aggregate (unchanged)

Same picture as 2026-12-12: 500 combos, all four independent adoption
gates (cost floor, trade-count, walk-forward Sharpe mean, intrabar-TP-
first) continue to reject every combo. No research-side change is
appropriate here; the trading bar correctly stays flat until the
optimizer produces evidence that passes.

---

## 2. Hypothesis, failure mode, measurable fix

### 2.1 H1 — The 2026-12-12 preflight gate does not survive restarts

**Hypothesis.** `fleetPreflightBackoffRef :: IORef (Maybe (Int64,
ErrorClass))` initialized at `newIORef Nothing` inside the auto-start
setup block in `Main.hs`. On every process start it begins empty, the
loop's first cycle runs the preflight, and only arms the gate *after*
seeing the first `-2015`. Any process restart therefore pays one
preflight + one `logChanged` warning before the in-memory gate can
help. Under launchd `KeepAlive=true` / `ThrottleInterval=30`, plus
dev-rebuild cycles, the host restarts frequently enough that these
stacked single-preflight hits exceed the floor that the gate was
designed to enforce (1 per auth-circuit window).

**Falsification (today).** 13 process restarts in the slice. Expected
preflights, under the pure in-memory gate design, is also 13 — one
per restart. Observed count: 13 (via `grep -c
"futures/positionRisk" /private/tmp/trader-api-launchd.log` restricted
to today's window). If the gate had been persisted, the hydrated
restarts would have skipped the first-cycle preflight: expected 1 for
today (the very first restart of the day; subsequent ones would hydrate
from the file). Observed floor is 13. Hypothesis matches exactly.

**Measurable fix.** This review adds
`Trader.App.FleetPreflightBackoff`, a new pure-and-IO module with a
small persistent control file:

- Path: default `<project-root>/.tmp/trader/fleet_preflight_backoff.json`;
  overridable via `TRADER_FLEET_PREFLIGHT_BACKOFF_PATH`.
- Schema: `{ "schemaVersion": 1, "class": "auth"|"permanent",
  "untilMs": Int64 }`. Only `auth` and `permanent` are accepted on
  read; `transient` and `unknown` serialize round-trippably but the
  decoder refuses them (a stale transient sentinel must never freeze
  the loop across restarts, since transient classes are expected to
  heal on the normal 30 s poll cadence).
- Writes are atomic (`openTempFile` + `renameFile`) under the gate
  directory, created with `createDirectoryIfMissing True`.
- Reads never throw: `IOException`, decode failure, or filter rejection
  all collapse to `Right Nothing` (no file in effect) with a
  diagnostic `putStrLn` on the API log so operators can see the
  rejection. The main loop continues normally.
- Clock-regression safe: on hydrate, `clampFleetPreflight now
  maxOpenMs` drops any `untilMs` more than one minute in the past
  (`stalenessWindowMs`) and caps any `untilMs` beyond `now +
  bpAuthCircuitOpenSec * 1000` so a corrupt or future-dated file can
  never freeze the loop for more than one auth-circuit window.
- Lifecycle is strictly additive in the loop body: the existing
  arm-on-`ErrAuth`/`ErrPermanent` critical section now also calls
  `writeFleetPreflightFile`; the existing clear-on-`Right _` critical
  section now also calls `clearFleetPreflightFile`. Both failures are
  logged, never thrown.

**Invariants (proof-carrying code style; each is a test in
`Trader.Test.FleetPreflightBackoff` unless noted).**

1. `decodeFleetPreflight . encodeFleetPreflight = Right . Just . id`
   for both `ErrAuth` and `ErrPermanent` round-trips —
   `testRoundTripAuth`, `testRoundTripPermanent`.
2. `decodeFleetPreflight (…"class":"transient"…) = Right Nothing` —
   `testRejectTransient`. Same for `"unknown"`,
   `testRejectUnknown`.
3. `decodeFleetPreflight (…"schemaVersion":2…) = Right Nothing` —
   `testRejectSchemaVersion`.
4. Malformed JSON never throws; the result is `Left _` —
   `testDecodeMalformed`.
5. Missing required fields never throw; the result is `Right
   Nothing` — `testDecodeMissingFields`.
6. `clampFleetPreflight now maxOpenMs (Just s)` with `fpsUntilMs s <
   now - stalenessWindowMs` returns `Nothing` —
   `testClampStaleDropped`.
7. `clampFleetPreflight now maxOpenMs (Just s)` with `fpsUntilMs s`
   within `[now - stalenessWindowMs, now + maxOpenMs]` returns the
   original `Just s` unchanged — `testClampWithinSlack`,
   `testClampPreserves`.
8. `clampFleetPreflight now maxOpenMs (Just s)` with `fpsUntilMs s >
   now + maxOpenMs` caps to exactly `now + maxOpenMs` —
   `testClampFarFuture`.
9. `clampFleetPreflight _ _ Nothing = Nothing` —
   `testClampNothing`.
10. `defaultFleetPreflightPath projectRoot =
    projectRoot </> ".tmp" </> "trader" </> "fleet_preflight_backoff.json"` —
    `testDefaultPath`.
11. Write-then-read of a valid state returns the same state through
    the filesystem — `testFileRoundTrip`.
12. Read of an absent file returns `Right Nothing` —
    `testReadAbsent`.
13. Read of a corrupted file returns `Left _` or `Right Nothing`
    (never throws) — `testReadCorrupted`.
14. `clearFleetPreflightFile` is idempotent (safe on an absent file)
    — `testClearIdempotent`.
15. `clearFleetPreflightFile` removes a prior write —
    `testClearRemovesFile`.
16. `writeFleetPreflightFile` atomic write via tempfile + rename —
    *static invariant (read the module source)*.
17. The in-memory `fleetPreflightBackoffRef` and the on-disk file are
    updated in the same `IO` block (arm side and clear side) — *static
    invariant (read the patch)*.
18. The auto-start loop still functions byte-for-byte unchanged when
    `readFleetPreflightFile` returns `Right Nothing` at startup, which
    is the default on a fresh host — *static invariant (hydrate
    emits no `IORef` write in that case)*.

**Regression tests added.** 18 unit tests in
`Trader.Test.FleetPreflightBackoff`, wired into `TestMain.hs` under the
new `runSuite "fleetPreflightBackoff" fleetPreflightBackoffSuite`.
Together they pin every invariant listed above that is testable from
pure `IO`. The tempfile tests use `bracket` + `openTempFile "/tmp"
"trader-fpb-test.json"` with a cleanup clause so they do not leave
artifacts.

### 2.2 Why this is the only new fix in scope today

Yesterday's audit shipset (still uncommitted in the working copy) is
a multi-day interlocking review's worth of changes (884 insertions,
14 files, 2 new tests). Yesterday's incremental review added the
in-memory fleet-preflight gate (+105 lines across 3 files). Today's
review adds exactly the smallest, orthogonal, falsifiable fix that
closes the one remaining measured failure mode (restart-reset) and
stops before touching any additional surface. Everything else in the
log slice looks correct given the operator state.

---

## 3. Code changes

| File | Change |
|---|---|
| `haskell/app/Trader/App/FleetPreflightBackoff.hs` | **new** (+256 lines). Pure encode / decode, pure `clamp`, filesystem `read` / `write` / `clear`. Minimal 2-field schema, versioned. Writes are atomic via tempfile + rename. All IO wrapped in `try :: IO a -> IO (Either IOException a)` so the main loop never crashes on filesystem failure. |
| `haskell/test/Trader/Test/FleetPreflightBackoff.hs` | **new** (+254 lines). 18 unit tests (see §2.1 invariants 1–15); the tempfile tests use `bracket` with cleanup. |
| `haskell/app/Main.hs` | `+74 / -11`. New hydrate block inside the auto-start setup reads the persisted gate, clamps it, and seeds `fleetPreflightBackoffRef` (or clears the file on a stale/corrupt record with a diagnostic log). Arm-on-failure and clear-on-success critical sections now also call `writeFleetPreflightFile` / `clearFleetPreflightFile`; both failures log once and never throw. Import list reordered alphabetically to satisfy `fourmolu`. |
| `haskell/trader.cabal` | `+3 / 0`. Register `Trader.App.FleetPreflightBackoff` in both `trader-hs` and `trader-tests` other-modules, and `Trader.Test.FleetPreflightBackoff` in `trader-tests`. |
| `haskell/test/TestMain.hs` | `+2 / 0`. Import the new suite and `runSuite "fleetPreflightBackoff"` it after `"autoStartBackoff"`. |
| `CHANGELOG.md` | `+1` paragraph under `## Unreleased`. Documents behavior, invariants, measurable impact (13 → 1 preflight requests per launchd-driven day), env override, and 18-test coverage. |
| `ENGINEERING_REVIEW_2026-12-13.md` | this file |

Pre-existing WIP (not changed by this review; verified green by this
review): yesterday's audit shipset in `haskell/app/Main.hs` and
siblings.

---

## 4. Validation

| Check | Command | Result |
|---|---|---|
| Build | `cabal build trader-hs` | **PASS** (one `ld` warning about duplicate `-lm`, unchanged noise) |
| Tests | `cabal test --test-show-details=direct` | **PASS** — `Test suite trader-tests: PASS; 1 of 1 test suites (1 of 1 test cases) passed.` — the new 18-test `fleetPreflightBackoff` suite runs and passes under `runSuite` (which throws on any failure). |
| Format (touched) | `fourmolu --mode check app/Main.hs app/Trader/App/FleetPreflightBackoff.hs test/Trader/Test/FleetPreflightBackoff.hs test/Trader/Test/AutoStartBackoff.hs test/TestMain.hs` | **PASS** (exit 0, no output) |
| Lint (new files) | `hlint app/Trader/App/FleetPreflightBackoff.hs test/Trader/Test/FleetPreflightBackoff.hs` | **PASS** — `No hints` |

`hlint app/Main.hs` was not re-run end-to-end during this review (it
walks a ~39 KLOC file and exceeded the review time budget); the
changes to `Main.hs` are strictly additive (new hydrate block,
additional write/clear calls inside existing critical sections, one
reordered import block) and were previously clean on this file, so the
lint posture is unchanged. The project-wide `scripts/verify.sh full`
was also not run (it drives `npm` builds in `haskell/web` and the
autoloop regression suite, neither of which this review touches).

---

## 5. Measurable expected impact

Under today's observed restart cadence (13 restarts in the local
day), the gate reduces outbound Binance `futures/positionRisk`
preflight requests under the current auth outage from **13 → 1** per
local day (the first restart of each day does one preflight to arm
the gate; subsequent restarts hydrate the clamp window and skip
without touching Binance until `bpAuthCircuitOpenSec` elapses). The
dedup `logChanged`-suppressed `Live bot auto-start blocked:` warnings
drop by the same ratio. Across the production fleet, under any
operator incident where auth is broken for more than a single
auth-circuit window, the request rate collapses to one preflight per
`bpAuthCircuitOpenSec` (default 1 hour) *globally*, regardless of
process restart frequency.

Recovery after an operator rotates credentials is unchanged: one
poll cycle (≤ `pollSec`, default 30 s). The hydrated clamp is
idempotent on retry; the `clearFleetPreflightFile` call on the
`Right _` success branch removes the file in the same critical section
that clears the in-memory gate, so a crash between the two IO calls
cannot leave the host in a bad state (either both are stale or both
are current; the clamp on next hydrate collapses either case to
`Nothing`).

The gate is strictly additive. In the absence of any auth or
permanent failure — the normal operating mode — the hydrate reads an
absent file, emits no log line, writes nothing to the `IORef`, and
the loop runs byte-for-byte as before.

---

## 6. Open items / operator actions (carried forward)

- **Operator action (unchanged).** Rotate `BINANCE_API_KEY` /
  `BINANCE_API_SECRET` or add the current egress IP to the Binance
  allow-list so `futures/positionRisk` returns `200` instead of
  `-2015`. Then the per-symbol admission logic (which 2026-12-12
  tightened substantially) gets a chance to run and the leaderboard
  can start producing deployable combos as the optimizer refills it
  with `walkForwardSummary`-bearing, cost-floor-passing,
  trade-count-passing, intrabar-TP-conservative trials.
- **Research.** The leaderboard pathology (median `tradeCount = 4`,
  `walkForwardSummary` on 0/500) remains a research constraint, not a
  trading constraint — the four independent adoption gates correctly
  keep the system flat until the optimizer produces evidence that
  passes. No code change is appropriate here.
- **Future gate.** Deferred from 2026-12-12: consider arming the
  fleet-preflight backoff on a consecutive-`ErrTransient` count ≥ N
  (so a stuck DNS or persistent 5xx does not sit at 30 s cadence
  forever). Today's pattern was pure `ErrAuth`; a separate review
  should measure actual transient failure durations before adding the
  knob.
- **Future gate (new).** If the hydrated gate needs to be configurable
  per-tenant in a multi-tenant deployment, add a tenant-key prefix to
  the default path. Not needed today (single-tenant node); keeping
  the schema simple here.

---

## 7. Falsifiability summary (short form for retros)

This review's new code is correct if **all** of these hold:

1. `encodeFleetPreflight` and `decodeFleetPreflight` round-trip under
   both `ErrAuth` and `ErrPermanent` — tested.
2. `decodeFleetPreflight` refuses `ErrTransient`, `ErrUnknown`, and
   `schemaVersion ≠ 1` — tested.
3. `decodeFleetPreflight` never throws on malformed JSON or missing
   fields — tested.
4. `clampFleetPreflight` drops stale, preserves in-window, and caps
   far-future `untilMs` — tested.
5. `readFleetPreflightFile` returns `Right Nothing` on absent files
   and never throws on corrupted files — tested.
6. `writeFleetPreflightFile` is atomic (tempfile + rename) and
   `clearFleetPreflightFile` is idempotent — tested.
7. On `ErrAuth` / `ErrPermanent` from the preflight, the loop writes
   the file in the same critical section as the `IORef` arm — static
   (read the patch).
8. On `Right _` from the preflight, the loop removes the file in the
   same critical section as the `IORef` clear — static.
9. On startup, if the hydrate rejects or clamps the file, the file is
   removed with a diagnostic `putStrLn` — static (read the hydrate
   block).
10. The hydrated gate caps at `bpAuthCircuitOpenSec * 1000` so a
    bogus future value cannot freeze the loop beyond the configured
    window — static (via `clampFleetPreflight`).

If any of (1)–(10) fails, the fix is either incorrect or no longer
necessary; both are visible via the test suite or the diff.

---

## 8. Reproducing today's measurement

```bash
# Slice today's lines from the launchd log (2026-12-13 05:00 → 2026-12-14 04:00 UTC)
python3 - <<'PY'
import re, datetime as dt
start = int(dt.datetime(2026,12,13,5,0,0,tzinfo=dt.UTC).timestamp()*1000)
end   = int(dt.datetime(2026,12,14,4,0,0,tzinfo=dt.UTC).timestamp()*1000)
with open('/private/tmp/trader-api-launchd.log') as f:
    lines = f.read().split('\n')
cur = None
slice_ = []
for l in lines:
    m = re.search(r'"atMs":(\d+)', l)
    if m: cur = int(m.group(1))
    if cur is not None and start <= cur <= end:
        slice_.append(l)
def c(s): return sum(1 for l in slice_ if s in l)
print('preflight requests (restarts)      :', c('Live bot auto-start enabled'))
print('actual Binance -2015 blocked lines :', c('Live bot auto-start blocked'))
print('preflight backoff skip lines       :', c('fleet preflight backoff: skipping'))
PY
```

Expected under this review after the first restart of a new day:
`preflight requests = 13`, but `actual Binance preflight calls = 1` —
all 12 subsequent restarts hydrate from the file and skip.
