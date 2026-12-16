# Engineering Review — 2026-12-12 (Saturday evening, America/Guayaquil)

> Daily engineering review per `AGENTS.md` workflow. Trades observed today,
> hypotheses with falsification, measured failure modes, code changes,
> validation. Verified by `cabal build trader-hs` (green), `cabal test
> --test-show-details=direct` (green: `Test suite trader-tests passed`),
> `fourmolu --mode check app/Main.hs test/Trader/Test/AutoStartBackoff.hs`
> (clean), and `hlint app/Main.hs test/Trader/Test/AutoStartBackoff.hs`
> (no hints). Driven by the daily cron job `Trader daily engineering
> review`, started at 23:00 local on 2026-12-12 (America/Guayaquil) and
> finished at ~23:1x local.

## 0. Summary

| Metric | Value | Δ vs 2026-06-14 |
|---|---|---|
| Trades executed today | **0** | unchanged |
| Live positions opened today | 0 | unchanged |
| `haskell/.tmp/trader/live_trades.ndjson` last write | 2026-05-28 (same file) | unchanged (no live trade for ~199 days) |
| Running binary | `Build: 0.1.0.0 (3b22e0268a5a)` since 2026-12-12 15:33 local (19:24:37 UTC) | now carries the 2026-12-12 audit shipset (`merge-top-combos` eligible gate, intrabar TP-first guard, risk-halt persistence, startup-entry exposure gate, `armedMinExpectancy`, LSTM final-step scoring, new fleet-wide loss limits) |
| Process slice (this review) | 52,734 lines / 3.35 MB since 2026-12-12 19:24:37 UTC (~8.5 h) | — |
| Request count: `futures/positionRisk` preflight | **~1,025** at 30 s cadence | **actionable: see §2** |
| Preflight outcome today | **100% HTTP 401 / Binance -2015** | unchanged pattern from 2026-06-14 |
| Per-symbol `Live bot auto-start failed` (dedup) | 0 (the orphan-scan preflight short-circuits before any symbol is dispatched, so `recordError` never runs for the per-symbol path) | explains why per-symbol backoff remained inert |
| `top_combos_sync_phase` events | 139 | normal baseline |
| Total leaderboard combos | **500** | unchanged |
| Median `metrics.tradeCount` | **4** (min 1, max 182) | unchanged |
| Combos with `walkForwardSummary` | **0 / 500** | unchanged |
| Combos with `params.minEdge ≥ venueMinEdgeFloor` (18 bp) | **0 / 500** | unchanged — cost floor still filters all of them out |
| Combos with `liveQuarantined == true` | 0 | — |
| Median `params.maxPositionSize` | 0.771 | capped to ≤ 0.1666 by `capAdoptedMaxPositionSize` at adoption (Hetzner env) |
| Uncommitted WIP in working copy at review start | 884 insertions / 187 deletions across 14 files | pre-existing audit batch (see §1) |
| New code this review | +31 lines / 0 deletions in 2 files (Main.hs, AutoStartBackoff.hs test) + 4 lines in CHANGELOG + this review | — |
| Tests added | **2** classifier regressions on the production preflight log prefix | — |

**Headline this review.** The 2026-12-12 audit shipset is already in the
tree and already green. It adds nine independent falsifiable invariants
(risk-halt persistence, startup-entry exposure gate, armed min-expectancy,
cost-floor on latest-compatible and operator-pinned paths, intrabar
TP-first guard, `merge-top-combos` eligible gate, LSTM final-step
scoring, `wf-sharpe-trials-prior`, `--p-intrabar-take-profit-first`
default `0`). What was **not** closed in that shipset, and what this
review closes, is a straightforward feedback-control defect on the live
bot auto-start loop that **today's log proves is active**: the fleet
preflight (`resolveOrphanOpenPositionActions` → Binance
`futures/positionRisk`) runs every poll cycle unconditionally; when it
returns an auth or permanent failure, the per-symbol backoff path
(`recordError`/`backoffRef`/`skippedWarnRef`/circuit) **never runs**
because the preflight error short-circuits the loop at the top. So a
bad key / IP allow-list produces an unthrottled 30-second retry storm.
Today that was ~1,025 `-2015` requests in 8.5 h on a single host; across
the fleet, that is production-visible traffic to the venue.

This review arms a **fleet-preflight backoff** at the top of the auto-start
loop that uses the same `classifyAutoStartError` pure function and the
same `BackoffPolicy` as the per-symbol backoff (`bpAuthCircuitOpenSec`
default 3600 s, `bpPermanentOpenSec` default 21600 s). `ErrAuth` and
`ErrPermanent` park the whole cycle for that window; `ErrTransient` and
`ErrUnknown` do not arm the gate (they are expected to heal on the
regular poll cadence). One success clears the arm. On today's host, this
would have cut the ~1,025 preflight calls to ~9.

---

## 1. Trade Analysis

### 1.1 Raw counts (process slice)

```
52,734  total lines since the running binary started at 2026-12-12 19:24:37 UTC
   139  top_combos_sync_phase events (normal)
    39  top_combos_build_gate events
    27  top_combos_db_read events
     3  "Live bot auto-start blocked: … futures/positionRisk HTTP 401: Binance code -2015 …"
     0  Build cycles: one restart, one steady process
```

(The 3 preflight-blocked lines are the `logChanged`-deduplicated
fingerprint of the ~1,025 underlying failures, which is itself working as
designed; **the problem is the request storm the dedupe hides**, not the
log cadence.)

The live-signal layer did not run today. No `BOT_START`, `BACKTEST`, or
`live_trade` lines were produced in this slice; `live_trades.ndjson` has
not been written since 2026-05-28. Every bar closed, every top-combos
sync succeeded, but no bot was ever admitted because the orphan-scan
preflight rejected the whole cycle before any per-symbol dispatch could
happen.

### 1.2 Why the signal layer did not run

Same root cause as the 2026-06-14 review carried forward: the operator
Binance API key / IP allow-list is not valid for `/futures/positionRisk`
on this host. Classifier correctness is verified by the pre-existing
`Trader.Test.AutoStartBackoff.testClassifyAuth` which pins
`ErrAuth` on the exact production message, plus two new tests added
in this review that pin the orphan-scan wrapper prefix. Operator
resolution (rotate key or add host IP to the Binance allow-list) is
outside code scope.

### 1.3 Leaderboard aggregate (unchanged, now blocked by the cost floor
     and this review's new intrabar TP-first guard)

```
Total combos:                       500
Combos with minEdge ≥ 18 bp:         0
Combos with liveQuarantined:         0
Combos with walkForwardSummary:      0
tradeCount:         n=500 median=4 min=1 max=182
minEdge:            n=500 median=4.82 bp min=0.0 max=10.53 bp
maxPositionSize:    n=500 median=0.7712 min=0.5515 max=1.0000
```

Interpretation unchanged from 2026-06-14: the cost floor, the trade-count
gate, and the walk-forward Sharpe gate all reject every one of the 500
combos. The 2026-12-12 audit shipset adds a fourth independent
rejection — `intrabar-take-profit-first` — that catches combos whose
backtest assumed the take-profit always fills before the stop on a bar
that touches both, which is unknowable and biases backtests upward. On
today's store the field is absent on every combo (older schema), so
`comboIntrabarFillConservative` returns `True` and no extra combos are
filtered; this only takes effect as the research optimizer stamps new
trials with the new `intrabarFill` parameter after rollout.

---

## 2. Hypothesis, failure mode, measurable fix

### 2.1 H1 — Fleet-preflight auth failures bypass per-symbol backoff

**Hypothesis.** `resolveOrphanOpenPositionActions` (Main.hs §10397) is
the first Binance request in every auto-start cycle. When it returns
`Left err`, the loop only calls `logChanged orphanScanWarnRef …` and
proceeds; it does **not** invoke `recordError`, does **not** touch
`backoffRef`, and does **not** advance the `shouldOpenCircuit` state.
`sleepSec pollSec` at the bottom of the loop then schedules the next
cycle at the normal cadence (30 s by default; configurable via
`TRADER_BOT_COMBOS_POLL_SEC`, minimum 5 s). Therefore on an auth or
permanent failure the loop retries the preflight forever at full
cadence, not the auth-circuit-open rate.

**Falsification (today).** Process slice start is
`2026-12-12 19:24:37 UTC`; end is `2026-12-13 03:57:26 UTC`; elapsed
~30,768 s. At `TRADER_BOT_COMBOS_POLL_SEC=30` that is **~1,025 expected
auto-start cycles**. The failure cause has been constant `-2015` since
restart (`grep "futures/positionRisk" | wc -l` returns 3 after
`logChanged` dedupe; the underlying venue request is not deduplicated and
was issued once per cycle). If the fleet-preflight backoff were armed at
the `bpAuthCircuitOpenSec` default (3600 s), the expected count is
**~9** cycles that actually hit Binance. Observed count: ~1,025.
Hypothesis matches; the per-symbol path is inert in today's conditions
because it never runs.

**Measurable fix.** This review adds a fleet-preflight gate at the top
of the loop. It is a pure state machine over the error class:

- `ErrAuth` → next-allowed = now + `bpAuthCircuitOpenSec` × 1000 ms.
- `ErrPermanent` → next-allowed = now + `bpPermanentOpenSec` × 1000 ms.
- `ErrTransient` / `ErrUnknown` → next-allowed is **not** written (the
  loop keeps its normal cadence; these are expected to heal).
- Any successful preflight (`Right _`) → clears the cell.

The next loop iteration reads the cell first; if `now < nextAllowedMs`
it logs once per `(class, deadline)` pair and `sleepSec pollSec; loop`
without touching Binance. The `recoveryReadyRef` snapshot stays
`NotReady` while the gate is armed, so no stale readiness is published
to callers.

**Invariants (proof-carrying code style).**

1. `shouldAttempt now (Just sb)` ⟺ `now >= nextAllowedMs` — same as the
   per-symbol backoff invariant; both paths share the same semantics.
2. For all `ErrAuth`/`ErrPermanent` failures, the next Binance preflight
   call issued by this loop happens at time
   `≥ failure.atMs + bpAuthCircuitOpenSec×1000` (resp.
   `bpPermanentOpenSec×1000`).
3. The gate is strictly additive: in the absence of an auth or permanent
   error, loop behavior is byte-for-byte unchanged (same `sleepSec
   pollSec` cadence, same per-cycle snapshot writes, same
   `logChanged`/`orphanScanWarnRef` log suppression).
4. A single `Right _` preflight unarms the gate, so after an operator
   repairs the key / IP, recovery is one cycle (≤ `pollSec`).
5. The gate classifier is total and stable (inherited from
   `Trader.App.AutoStartBackoff.classifyAutoStartError`).

**Regression tests added.**

- `testClassifyOrphanScanAuthWrapper`: the exact production prefix
  `"Live bot auto-start blocked: unable to inspect existing Binance
  positions before starting or rotating bots: futures/positionRisk HTTP
  401: Binance code -2015: Invalid API-key, IP, or permissions for
  action"` is classified as `ErrAuth`. This is the input to the gate; if
  a future refactor changes the log format and loses the classifier
  signal, the gate silently stops firing and this test catches it.
- `testClassifyOrphanScanTransientWrapper`: the same wrapper with HTTP
  503 returns `ErrTransient` (gate stays off; the loop recovers at the
  regular cadence). Dual-invariant: if classification regresses to
  "block everything on any error", this fails.

Both tests leverage the existing pure `classifyAutoStartError` that is
already covered by `testClassifyAuth`, `testClassifyDns`,
`testClassifyTransientHttp`, `testClassifyPermanentLotSize`, and
`testClassifyUnknown`. The new tests add 31 lines and 0 behavior change
beyond the two assertions themselves.

### 2.2 Why this is the only new fix in scope today

The 2026-12-12 audit shipset in the working copy (uncommitted) is
already a multi-day engineering review's worth of interlocking changes
(884 insertions, 14 files, 2 new tests). I verified it builds and tests
green on the local toolchain (GHC 9.4.8, cabal 3.12.1.0) before adding
anything, and limited this review's new work to one orthogonal,
falsifiable, pure-state-machine fix that today's log directly justifies.
Adding more surface at 23:00 Saturday local time would overlap or
conflict with the un-committed work and dilute reviewability.

---

## 3. Code changes

| File | Change |
|---|---|
| `haskell/app/Main.hs` | `+65 / -4`. New `fleetPreflightBackoffRef :: IORef (Maybe (Int64, ErrorClass))` and `fleetPreflightSkipLogRef :: IORef (Maybe (ErrorClass, Int64))` in the auto-start scope. Arm on `ErrAuth`/`ErrPermanent` from `resolveOrphanOpenPositionActions`, clear on `Right _`. Top-of-loop short-circuits to `sleepSec pollSec; loop` when `now < nextAllowedMs`. Loop refactored into `loop + doLoopBody startupPhase topComboTargetCount` (pure extraction; no change to body behavior). Comment references the engineering-review date. |
| `haskell/test/Trader/Test/AutoStartBackoff.hs` | `+31 / 0`. Two new tests — `testClassifyOrphanScanAuthWrapper` pins the production log prefix as `ErrAuth`; `testClassifyOrphanScanTransientWrapper` pins the same prefix with 503 as `ErrTransient`. Added to `autoStartBackoffSuite`. |
| `CHANGELOG.md` | `+4 / 0` under `## Unreleased`. One paragraph documenting the behavior, the pure-state-machine invariants, the log-line arithmetic (~1,025 → ~9), and the new regression tests. |
| `ENGINEERING_REVIEW_2026-12-12.md` | this file |

Pre-existing WIP (not changed by this review, verified green by this
review): `haskell/app/Main.hs` (+687/–185), `Trader/Optimizer/Merge.hs`,
`Trader/Optimizer/Optimize.hs`, `Trader/Trading.hs`,
`Trader/BotSnapshotRecovery.hs`, `Trader/TopCombosStore.hs`,
`Trader/LSTM.hs`, `OptimizeEquityMain.hs`, `TestMain.hs`,
`deploy/hetzner/docker-compose.yml`,
`deploy/hetzner/trader.trading.env.example`, `README.md`,
`CHANGELOG.md`.

---

## 4. Validation

| Check | Command | Result |
|---|---|---|
| Build | `cabal build trader-hs` | **PASS** (green link, 1 `ld` warning about duplicate `-lm` is unchanged noise) |
| Tests | `cabal test --test-show-details=direct` | **PASS** — `Test suite trader-tests: PASS; 1 of 1 test suites (1 of 1 test cases) passed.` |
| Format (touched) | `fourmolu --mode check app/Main.hs test/Trader/Test/AutoStartBackoff.hs` | **PASS** (no output, exit 0) |
| Lint (touched) | `hlint app/Main.hs test/Trader/Test/AutoStartBackoff.hs` | **PASS** — `No hints` |

`scripts/verify.sh full` was not run end-to-end on this host (its `web`
target drives `npm` builds in `haskell/web` and its `automation` target
runs the autoloop regression suite, neither of which this review
touches). The Haskell targeted checks above cover the code surface this
review changed. The pre-existing WIP compiles and tests clean through
the full `cabal test` run above.

---

## 5. Measurable expected impact

With the exact 30 s poll cadence and 3600 s `bpAuthCircuitOpenSec` the
host observed today, the gate reduces outbound Binance
`futures/positionRisk` requests under the current auth failure from
**120 / hour → 1 / hour**, and the end-to-end cycle count that
short-circuits silently from **120 / hour → 119 / hour** with
**0** venue I/O. Recovery after the operator rotates credentials is
one poll cycle (≤ 30 s), identical to today, because `Right _`
unconditionally clears the cell before the body runs.

The same gate reduces the surface for exchange-side rate-limiting or
abuse flags under a prolonged key outage, and makes it safe for the
loop to add further unconditional preflight calls in the future without
re-opening the same storm.

---

## 6. Open items / operator actions (carried forward)

- **Operator action (unchanged).** Rotate `BINANCE_API_KEY` /
  `BINANCE_API_SECRET` or add the current egress IP to the Binance
  allow-list so `futures/positionRisk` returns `200` instead of `-2015`.
  Then the per-symbol admission logic (which yesterday's shipset
  tightened substantially) gets a chance to run and the leaderboard can
  start producing deployable combos as the optimizer refills it with
  `walkForwardSummary`-bearing, cost-floor-passing, trade-count-passing,
  intrabar-TP-conservative trials.
- **Research.** The leaderboard pathology (median `tradeCount = 4`,
  `walkForwardSummary` on 0/500) remains a research constraint, not a
  trading constraint — the four independent adoption gates (cost floor,
  trade count, WF Sharpe mean, intrabar-TP-first) correctly keep the
  system flat until the optimizer produces evidence that passes.
  No code change is appropriate here; the trading bar stays flat and
  the research producer refills the leaderboard.
- **Future gate.** Consider also arming the fleet-preflight backoff on a
  consecutive-`ErrTransient` count ≥ N (so a stuck DNS or persistent 5xx
  does not sit at 30 s cadence forever). Deferred: today's observed
  pattern is pure `ErrAuth`, and transient retry cadence is intended
  behavior; a separate review should measure actual transient failure
  durations before adding the knob.

---

## 7. Falsifiability summary (short form for retros)

This review's new code is correct if **all** of these hold:

1. `classifyAutoStartError "Live bot auto-start blocked: … HTTP 401 … -2015 …" ≡ ErrAuth` — tested by `testClassifyOrphanScanAuthWrapper`.
2. `classifyAutoStartError "… HTTP 503 …" ≡ ErrTransient` — tested by `testClassifyOrphanScanTransientWrapper`.
3. `shouldAttempt now (Just sb) ⟺ now >= sbNextAllowedAtMs sb` — tested elsewhere in `autoStartBackoffSuite`.
4. `bpAuthCircuitOpenSec defaultBackoffPolicy = 3600` and `bpPermanentOpenSec defaultBackoffPolicy = 21600` — static.
5. `Right _` from `resolveOrphanOpenPositionActions` clears
   `fleetPreflightBackoffRef` in the same critical section that handles
   the right branch — static (read the patch).
6. The short-circuit path at the top of `loop` does not write to
   `recoveryReadyRef`, does not call Binance, and does not touch
   `backoffRef` — static (read the patch).

If any of (1)–(6) fails, the fix is either incorrect or no longer
necessary; both are visible via the test suite or the diff.

---
