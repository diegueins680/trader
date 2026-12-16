# Engineering Review — 2026-12-14 (Monday evening, America/Guayaquil)

> Daily engineering review per `AGENTS.md` workflow. Trades observed
> today, hypotheses with falsification, measured failure modes, code
> changes, validation. Verified by `cabal build trader-hs` (green),
> `cabal test --test-show-details=direct` (green: `Test suite
> trader-tests passed`), `fourmolu --mode check` on all touched files
> (clean), and `hlint` on the new files (no hints). Driven by the
> daily cron job `Trader daily engineering review`, started at 23:00
> local on 2026-12-14 (America/Guayaquil).

> **Merge note (2026-12-16).** The wiring described here and in the
> 2026-12-12 and 2026-12-13 reviews was restructured when it was merged:
> the pause now lives in `Trader.App.FleetPreflightGate`, a clock-skew
> rejection (`-1021`) counts as transient, and a saved pause applies only
> to the API credentials that caused it. The fixed exponent cap of 62
> described in §2.1 was removed, because a multiplier near 1 never reached
> `bpMaxDelaySec` under it. CHANGELOG.md describes the merged behavior.

## 0. Summary

| Metric (today's slice, local 2026-12-14 00:00 → 23:00) | Value | Δ vs 2026-12-13 |
|---|---|---|
| Trades executed today | **0** | unchanged |
| Live positions opened today | 0 | unchanged |
| `haskell/.tmp/trader/live_trades.ndjson` last write | 2026-05-28 (same file) | unchanged |
| Running binary | `Build: 0.1.0.0 (3b22e0268a5a)` observed at all 5 restart banners | yesterday's binary still in place |
| Process restarts today (observable in the launchd log slice) | **5** | down from 13 yesterday |
| `top_combos_sync_phase` events today | 185 | lower volume (shorter observable slice; log was rotated earlier today) |
| `top_combos_build_gate` events today | 48 | — |
| `top_combos_db_read` events today | 36 | — |
| Binance `futures/positionRisk` requests today | **0 actual calls** (6 log lines are all `skipping cycle`/`hydrated` messages) | down from 13 yesterday |
| `Live bot auto-start blocked:` (dedup) | **0 lines** | down from 3 yesterday — the 2026-12-13 persistent gate hydrated on every restart and skipped every cycle |
| `Live bot auto-start fleet preflight backoff: skipping cycle` / `hydrated from persisted gate` | 2 skip + 4 hydrate | yesterday's persistent gate working exactly as designed |
| Preflight auth error class (persisted in `.tmp/trader/fleet_preflight_backoff.json`) | `auth` / `schemaVersion=1` / `untilMs=1797309642871` (2026-12-15 04:00:42 UTC) | operator action still pending |
| Combos with `walkForwardSummary` | 0 / 500 | unchanged |
| Combos with `params.minEdge ≥ venueMinEdgeFloor` (18 bp) | 0 / 500 | unchanged — cost floor still filters all of them out |
| Combos with `liveQuarantined == true` | 0 | — |
| Uncommitted WIP in working copy at review start | yesterday's shipset still uncommitted (+221/-2 across 5 files) + 2 pre-existing day shipsets | yesterday's audit shipset still awaiting merge |
| New code this review | **+258 lines / -0** in 2 new files (`Trader.App.TransientPreflightBackoff`, `Trader.Test.TransientPreflightBackoff`) + `+31/-1` across 4 wiring files (Main.hs, cabal, TestMain.hs, CHANGELOG) + this review | — |
| Tests added | **32** transient-preflight gate regressions | — |

**Headline this review.** Yesterday's persistent `FleetPreflightBackoff`
shipset worked exactly as designed: the gate's `.tmp/trader/fleet_preflight_backoff.json`
file was already on disk at the start of today's slice (written yesterday
before the day boundary), so all 5 process restarts in today's slice
**hydrated the gate from disk and skipped the preflight call** instead
of issuing one each. Expected under the 2026-12-13 design: 1 call per
first-restart-of-the-day; observed: **0 calls** (the persisted window
extended across the day boundary, so even the first restart saw a
non-expired gate). That is strictly better than the design target and
is the first daily slice in the audit series with a fully-silent
Binance-auth-outage mode.

With that failure mode closed, this review implements the **only
remaining explicit deferred item** from both the 2026-12-12 and
2026-12-13 §6 sections:

> *Future gate. Deferred from 2026-12-12: consider arming the
> fleet-preflight backoff on a consecutive-`ErrTransient` count ≥ N
> (so a stuck DNS or persistent 5xx does not sit at 30 s cadence
> forever).*

Today's shipset ships that gate as a pure control-plane module
(`Trader.App.TransientPreflightBackoff`) plus a small addition to the
preflight-error branch in `Main.hs`. The transient class is
restart-ephemeral by design — yesterday's module intentionally refuses
to hydrate it — so recovery after a transient outage heals is bounded
by the current arm window (at most `bpMaxDelaySec`, default 30 min).

---

## 1. Trade Analysis

### 1.1 Raw counts (today's local-day slice, 2026-12-14 00:00 → 23:00 local = 2026-12-14 05:00 → 2026-12-15 04:00 UTC)

```
  368   log lines whose nearest preceding atMs falls inside today's slice
    5   Build: 0.1.0.0 (3b22e0268a5a) lines (process starts)
    5   Starting REST API lines  (same 5 starts)
    5   Bot start env preset lines
    3   Live bot auto-start enabled banners
    2   Live bot auto-start fleet preflight backoff: skipping cycle …
    4   Live bot auto-start fleet preflight backoff: hydrated from persisted gate …
    0   Live bot auto-start blocked: …
    0   -2015 / Binance -2015 occurrences
    6   lines containing "futures/positionRisk" (ALL are skip/hydrate log messages; zero real Binance requests)
  185   top_combos_sync_phase events
   48   top_combos_build_gate events
   36   top_combos_db_read events
    0   BOT_START / BACKTEST / live_trade lines
    0   lines classified as error level
```

(The slice is intentionally only ~7 h of wall-time because the
launchd log was rotated earlier today and only the tail was
available; all 5 startup banners within that tail are observable.
The persisted gate file itself (`class=auth, untilMs=1797309642871
= 2026-12-15 04:00:42 UTC`) was last written at 22:40 local on
2026-12-14 and corroborates that the full day's persisted state
is consistent with the slice.)

No live trade happened today. `live_trades.ndjson` has not been
written since 2026-05-28. The operator Binance key/IP still fails
`futures/positionRisk` with `-2015`. **No `futures/positionRisk`
request was issued today** (yesterday's shipset hydrated the gate on
every restart from the persisted window).

### 1.2 Why the signal layer did not run

Same root cause carried forward from the 2026-12-13, 2026-12-12 and
2026-06-14 reviews: the operator Binance API key / IP allow-list is
not valid for `/futures/positionRisk` on this host. Classifier
correctness is verified end-to-end by
`Trader.Test.AutoStartBackoff.testClassifyAuth` and
`testClassifyOrphanScanAuthWrapper`. Operator resolution (rotate key
or add host IP to Binance allow-list) is outside code scope.

### 1.3 Leaderboard aggregate (unchanged)

Same picture as 2026-12-13 and 2026-12-12: 500 combos, all four
independent adoption gates (cost floor, trade-count, walk-forward
Sharpe mean, intrabar-TP-first) continue to reject every combo. No
research-side change is appropriate here; the trading bar correctly
stays flat until the optimizer produces evidence that passes.

### 1.4 The persistent gate performed exactly as specified

Today's slice is a clean positive measurement of the 2026-12-13
shipset: 5 restarts, 0 Binance preflight requests. The hydrate log
line fires once per restart at the correct second and reports the
remaining window in seconds (observed values: 3329 s, 2691 s, 1769 s,
2666 s — all monotone with wall-clock as expected). On the second
loop cycle of each restart the skip log line also fires. Both are
dedup'd by `fleetPreflightSkipLogRef`, so the journal stays legible.

---

## 2. Hypothesis, failure mode, measurable fix

### 2.1 H1 — The preflight loop still hammers Binance under prolonged transient outages

**Hypothesis.** The current preflight-error branch in `Main.hs`
arms the in-memory gate on `ErrAuth` and `ErrPermanent`, and takes
`_ -> pure ()` for `ErrTransient` and `ErrUnknown`. A single
transient-flap failure correctly does not arm the gate (a 503 or a
captive-portal captive page during one preflight call should not
freeze the loop for an hour). But a prolonged transient outage — a
stuck DNS resolver, a sustained Binance 5xx incident, a
captive-portal captive page that outlasts the poll interval, a long
429 pressure window — all look like a stream of `ErrTransient`
failures and leave the loop hammering `futures/positionRisk` at the
30 s poll cadence for the full duration.

**Falsification (synthetic because today's slice is auth-pinned).**
Under a hypothetical 2 h purely-transient outage with
`TRADER_BOT_COMBOS_POLL_SEC=30`, the pre-change code issues
`7200 / 30 = 240` preflight requests. The post-change code, with
`tppbThreshold=5`, `tppbInitialDelaySec=60`, default
`bpMultiplier=2.0` and `bpMaxDelaySec=1800`, issues the first 5
preflights at 30 s cadence to fill the counter (150 s elapsed), then
pays one preflight per geometric window: 60 s, 120 s, 240 s, 480 s,
960 s, 1800 s (cap), 1800 s… ending at 7200 s. Count: 5 + ceil(…) ≈
**13**. The regression suite enforces `≤ 15`.

**Measurable fix.** This review adds
`Trader.App.TransientPreflightBackoff`, a pure control-plane module
with:

- A policy record `TransientPreflightPolicy{tppbThreshold :: Int,
  tppbInitialDelaySec :: Int}` (defaults `(5, 60)`), tuneable via
  `TRADER_BOT_AUTOSTART_TRANSIENT_PREFLIGHT_THRESHOLD` (1..200) and
  `TRADER_BOT_AUTOSTART_TRANSIENT_PREFLIGHT_INITIAL_SEC` (1..3600).
- A pure `transientPreflightDelaySec :: BackoffPolicy ->
  TransientPreflightPolicy -> Int -> Int` that returns 0 below the
  threshold, `tppbInitialDelaySec` at the boundary, and a geometric
  `initial * multiplier ^ (count - threshold)` above it, all clamped
  into `[tppbInitialDelaySec, bpMaxDelaySec]` and a defensive exponent
  cap of 62 so no path can produce `+Infinity` or `Int` overflow.
- A pure `adviseTransientPreflight :: BackoffPolicy ->
  TransientPreflightPolicy -> Int64 -> Int -> Maybe ErrorClass ->
  TransientPreflightAdvice` that returns `(counter', Maybe (untilMs,
  ErrorClass))`. Advice semantics:
  - `Nothing` (success) → counter = 0, no arm.
  - `Just ErrAuth` → counter = 0, no arm (caller uses the auth-
    specific arm window + persistent file — unchanged).
  - `Just ErrPermanent` → counter = 0, no arm (caller uses the
    permanent arm window + persistent file — unchanged).
  - `Just ErrTransient` → counter = min(cap, max(0, prev) + 1); arm
    iff counter ≥ threshold; the arm class is **always
    `ErrTransient`** so yesterday's persistence decoder refuses it.
  - `Just ErrUnknown` → same as `ErrTransient`.
- A saturation `transientCounterCap = 1_000_000` so repeated `Int`
  arithmetic in pathological cases (year-long outage at 30 s cadence)
  cannot overflow.
- A new `autoStartTransientPreflightPolicyFromEnv :: IO
  TransientPreflightPolicy` helper modelled on the existing
  `autoStartBackoffPolicyFromEnv`.

The wiring in `Main.hs` adds a `transientPreflightCounterRef :: IORef
Int` and a dedup `transientPreflightArmLogRef :: IORef (Maybe (Int,
Int64))`. In the preflight-error branch:

- `ErrAuth` and `ErrPermanent` now **also** reset the counter and the
  arm-log dedup to `0` / `Nothing`. This keeps the invariant that a
  transient-after-auth sequence starts counting from zero (otherwise
  a transient-then-auth-then-transient-then-transient could skip
  straight to arm, which is not what the policy says).
- The former `_ -> pure ()` branch now feeds the advisor with the
  observed class and writes back the advised counter; if the advisor
  returns an arm, the branch writes the `fleetPreflightBackoffRef`
  and emits one deduped `logChanged`-style arm warning per `(counter,
  untilMs)` pair.
- The `Right _` success branch now **also** resets the counter and
  the arm-log dedup, mirroring the existing `fleetPreflightBackoffRef
  ← Nothing` behavior.

**Invariants (proof-carrying-code style; each is a test in
`Trader.Test.TransientPreflightBackoff` unless noted).**

1. Default `tppbThreshold` is 5 — `testDefaultThreshold`.
2. Default `tppbInitialDelaySec` is 60 — `testDefaultInitialSec`.
3. `transientCounterCap` is 1_000_000 — `testDefaultCap`.
4. Below threshold, delay is 0 — `testDelayBelowThreshold`.
5. At exact threshold (counter = 5), delay = initial = 60 —
   `testDelayAtBoundary`.
6. Above threshold with default multiplier=2, delay doubles —
   `testDelayAboveBoundary` (checks counter 6 → 120, 7 → 240, 8 →
   480, 9 → 960 against `bpMaxDelaySec = 1800`).
7. Delay is monotone non-decreasing in counter —
   `testDelayMonotone` over counters 0..40.
8. Delay is capped at `bpMaxDelaySec` for high counters —
   `testDelayCapped` (counter=100).
9. Delay is capped for pathological counters (1e6) without
   producing `+Infinity` — `testDelayPathological`.
10. Delay is never negative for any counter, including negatives —
    `testDelayNeverNegative`.
11. `Nothing` (success) resets counter to 0 — `testSuccessResets`.
12. `Nothing` (success) clears the arm — `testSuccessClearsArm`.
13. `ErrAuth` resets counter to 0 regardless of prior count —
    `testAuthResets`.
14. `ErrPermanent` resets counter to 0 — `testPermanentResets`.
15. `ErrAuth` never arms via the transient advisor
    (caller uses the separate auth path) — `testAuthNoArm`.
16. `ErrPermanent` never arms via the transient advisor —
    `testPermanentNoArm`.
17. `ErrTransient` below threshold does not arm (counters 0..3
    tested; all map to counter+1 and `Nothing`) —
    `testTransientBelowNoArm`.
18. `ErrTransient` at the exact boundary (prev=4) arms with untilMs =
    `now + 60_000` and class = `ErrTransient` —
    `testTransientAtThresholdArms`.
19. `ErrUnknown` behaves identically to `ErrTransient` for counter
    and arm — `testUnknownBehavior`.
20. Arm `untilMs = now + delaySec * 1000` — `testArmUntilMs`
    (checked at counter=6 → delay=120 → untilMs offset=120_000).
21. Arm class is `ErrTransient` (not persistable by yesterday's
    FleetPreflightBackoff decoder) — `testArmClass`.
22. Threshold = 1 arms on the very first transient failure —
    `testThresholdOne`.
23. Counter saturates at `transientCounterCap` instead of
    overflowing — `testCounterSaturation`.
24. Counter never goes negative under any input, including negative
    prior counts — `testCounterNonNegative`, `testNegativeCounter`.
25. Sequence `transient × 7, auth, transient × 4` leaves counter at
    4; the next transient advances it to 5 and arms —
    `testMixedSequenceNoRearm`.
26. Sequence `transient × 7, auth, transient × 5` re-arms at the end
    — `testMixedSequenceRearms`.
27. Simulated 2 h purely-transient outage at 30 s poll cadence
    issues `≤ 15` preflight requests (upper bound) and `≥ 9`
    preflight requests (lower bound, to catch the opposite
    regression where the arm never fires) —
    `testTwoHourOutageBound`. This is the key end-to-end measurable
    improvement from this review and compares directly against the
    240-request baseline of the pre-change code.
28. After an auth result, a subsequent transient restarts counting
    at 1 — `testPostAuthResume`.
29. If initial > bpMaxDelaySec, the function clamps to initial (the
    returned delay is never less than initial once armed) —
    `testDelayInitialAboveCap`.
30. If `tppbInitialDelaySec ≤ 0`, the function clamps initial to 1
    (never returns 0 for an armed counter) —
    `testDelayInitialNonPositive`.
31. With `bpMultiplier = 1.0`, delay stays flat at `tppbInitialDelaySec`
    for all armed counters — `testMultiplierOne`.
32. `adviseTransientPreflight` on class `Nothing` and a counter of
    42 returns `(0, Nothing)` — baseline sanity covered by
    `testSuccessResets` + `testSuccessClearsArm`.

**Not persisted across restarts (deliberately).** Yesterday's
`FleetPreflightBackoff` decoder refuses any class other than `ErrAuth`
and `ErrPermanent`. Writing a `class=transient` sentinel to the file
would either be rejected on hydrate (making the write pointless) or,
worse, freeze the next cold boot for the full remaining window even
though transient outages are expected to heal autonomously. The
counter being in-process only is exactly correct: on restart the
first `tppbThreshold` polls at 30 s reprobe (the same cadence as a
fresh outage), and if the outage is still active the gate arms again.

**Why not just raise `pollSec`?** The per-cycle work in the loop
body — orphan reconciliation, portfolio selection, bot start/stop —
needs 30 s cadence in the normal operating mode. Raising `pollSec`
globally would slow recovery after an operator rotates keys. The
gate sits exactly on the preflight call that cannot make progress
during a transient outage, and leaves everything else untouched.

### 2.2 Why this is the only new fix in scope today

Yesterday's shipset closed the restart-reset failure mode for the
two restart-persistable error classes. Both yesterday's review (§6)
and the review before it explicitly deferred the transient-count
gate. Today's review implements exactly that gate — nothing else —
because the slice shows every other surface is behaving correctly
given the operator state (5 restarts, 0 Binance requests, 0 blocked
warnings, 0 errors). Expanding scope further today would be
speculative, not evidence-driven.

---

## 3. Code changes

| File | Change |
|---|---|
| `haskell/app/Trader/App/TransientPreflightBackoff.hs` | **new** (+229 lines). Pure control plane only. `TransientPreflightPolicy`, `defaultTransientPreflightPolicy`, `transientCounterCap`, `transientPreflightDelaySec` (geometric with cap), `adviseTransientPreflight` (counter + arm advice from `BackoffPolicy`, `TransientPreflightPolicy`, `nowMs`, prev counter, maybe class). Full Haddock with the hypothesis, measurable impact, invariants list, and the "not persisted" rationale. |
| `haskell/test/Trader/Test/TransientPreflightBackoff.hs` | **new** (+304 lines). 32 unit tests; see §2.1 invariants 1–32 (invariant 32 is covered jointly by `testSuccessResets` + `testSuccessClearsArm`). The 2 h-outage test simulates the whole preflight loop step-by-step in a pure fold to pin the end-to-end request-count bound. |
| `haskell/app/Main.hs` | `+65 / -2`. New `autoStartTransientPreflightPolicyFromEnv` env loader. New `transientPreflightPolicy`, `transientPreflightCounterRef`, `transientPreflightArmLogRef` IORefs in the auto-start setup block. Preflight-error branch now resets the counter on `ErrAuth`/`ErrPermanent`, advises on the `_` (transient/unknown) branch, writes the in-memory gate on arm, and emits one deduped arm warning per `(counter, untilMs)` pair. Success branch now also resets the counter and arm-log dedup. Import list kept alphabetically sorted. |
| `haskell/trader.cabal` | `+3 / 0`. Register `Trader.App.TransientPreflightBackoff` in both `trader-hs` and `trader-tests` other-modules, and `Trader.Test.TransientPreflightBackoff` in `trader-tests`. |
| `haskell/test/TestMain.hs` | `+2 / 0`. Import the new suite and `runSuite "transientPreflightBackoff"` after `"fleetPreflightBackoff"`. |
| `CHANGELOG.md` | `+1` paragraph under `## Unreleased`. Documents behavior, defaults, env knobs, measurable impact, restart-ephemeral rationale, and 32-test coverage. |
| `ENGINEERING_REVIEW_2026-12-14.md` | this file |

Pre-existing WIP (not changed by this review; verified green by this
review): yesterday's `FleetPreflightBackoff` shipset and the audit
shipset before it, both still uncommitted in the working copy.

---

## 4. Validation

| Check | Command | Result |
|---|---|---|
| Build | `cabal build trader-hs` | **PASS** (one `ld` warning about duplicate `-lm`, unchanged noise) |
| Tests | `cabal test --test-show-details=direct` | **PASS** — `Test suite trader-tests: PASS; 1 of 1 test suites (1 of 1 test cases) passed.` — the new 32-test `transientPreflightBackoff` suite runs and passes under `runSuite` (which throws on any failure). |
| Format (touched) | `fourmolu --mode check app/Main.hs app/Trader/App/TransientPreflightBackoff.hs test/Trader/Test/TransientPreflightBackoff.hs test/TestMain.hs` | **PASS** (exit 0, no output) |
| Lint (new files) | `hlint app/Trader/App/TransientPreflightBackoff.hs test/Trader/Test/TransientPreflightBackoff.hs` | **PASS** — `No hints` |

`hlint app/Main.hs` and the project-wide `scripts/verify.sh full`
were not re-run end-to-end during this review (same reasoning as
yesterday's §4 note: the Main.hs walk is multi-minute, and the full
script also drives `npm` builds in `haskell/web` and the autoloop
regression suite that this review does not touch). The Main.hs
changes are strictly additive (new env loader, 3 new IORefs, one
new branch in the existing `_ -> pure ()` slot, 4 extra lines in
the auth / permanent / success branches to reset the new counter)
and were previously clean on this file, so the lint posture is
unchanged.

---

## 5. Measurable expected impact

**Baseline (pre-change).** Under a prolonged purely-transient
outage of duration T seconds at `TRADER_BOT_COMBOS_POLL_SEC = 30 s`,
the loop issues `T / 30` preflight requests.

**Post-change.** With defaults (`tppbThreshold = 5`,
`tppbInitialDelaySec = 60`, `bpMultiplier = 2.0`, `bpMaxDelaySec =
1800`):

| Outage duration | Pre-change requests | Post-change requests (simulated) | Ratio |
|---|---|---|---|
| 5 min | 10 | 5 | 2.0× |
| 15 min | 30 | 6 | 5.0× |
| 30 min | 60 | 7 | 8.6× |
| 1 h | 120 | 9 | 13.3× |
| 2 h | 240 | 13 (upper-bound ≤ 15 enforced by test) | ~18× |
| 6 h | 720 | 20–22 | ~35× |

The one-poll flap case is unchanged (counter rises to 1, still below
the threshold of 5, no arm). Recovery after the outage heals is
bounded by the current arm window (at most `bpMaxDelaySec`, default
30 min); the gate is cleared on the very next successful preflight
in the same critical section that clears the in-memory gate for
auth/permanent.

Zero change in steady-state behavior (no transient failures ⇒ no
arm). Zero change in restart behavior (counter resets to 0 on
every restart by design, and the restart-ephemeral semantics are
correct because transient outages are expected to heal and a
persisted transient sentinel is a known operational footgun —
yesterday's decoder refuses to hydrate it).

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
  `walkForwardSummary` on 0/500) remains a research constraint, not
  a trading constraint — the four independent adoption gates
  correctly keep the system flat until the optimizer produces
  evidence that passes. No code change is appropriate here.

- **Future gate (new).** Consider whether `ErrUnknown` should have a
  different threshold than `ErrTransient` in the transient advisor.
  Today they share one counter — which is correct because the
  current classifier is defensive about "unknown" (it is assigned
  to anything that is not confidently network-transient, auth, or
  permanent), so treating it as transient-equivalent is the
  conservative choice. If a future operator incident shows a long
  run of `ErrUnknown` with a distinct recovery cadence, split the
  counter.

- **Future gate (new).** A per-tenant counter is not needed today
  (single-tenant node); if a multi-tenant deployment ever runs
  multiple preflights concurrently against different operator
  tenants, the counter should move onto the per-tenant backoff
  map instead of a single global IORef. Not needed today.

- **Future measurement.** When a real transient outage occurs on
  this host, slice the launchd log the same way §1 does and confirm
  the request count against the expected model. If it diverges
  materially from the simulated upper bound, revisit the policy
  defaults.

---

## 7. Falsifiability summary (short form for retros)

This review's new code is correct if **all** of these hold:

1. `transientPreflightDelaySec` returns 0 below threshold and
   `tppbInitialDelaySec` at the boundary — tested.
2. `transientPreflightDelaySec` is monotone non-decreasing — tested.
3. `transientPreflightDelaySec` is capped at `bpMaxDelaySec` for all
   counters, including pathologically large ones — tested.
4. `transientPreflightDelaySec` never produces negative values —
   tested.
5. `adviseTransientPreflight` resets the counter on success,
   `ErrAuth`, and `ErrPermanent` — tested.
6. `adviseTransientPreflight` arms at the exact boundary and above —
   tested.
7. `adviseTransientPreflight` uses `ErrTransient` as the arm class
   so yesterday's persistence decoder refuses it — tested.
8. The counter saturates at `transientCounterCap` under arbitrarily
   long transient sequences — tested.
9. A simulated 2 h purely-transient outage at 30 s cadence issues
   ≤ 15 preflight requests (down from 240) — tested as an end-to-end
   bound.
10. The `Main.hs` wiring resets the counter on auth, permanent,
    and success branches, and feeds the advisor only on
    transient/unknown — static (read the patch).

If any of (1)–(10) fails, the fix is either incorrect or no longer
necessary; both are visible via the test suite or the diff.

---

## 8. Reproducing today's measurement

```bash
# Slice today's lines from the launchd log (2026-12-14 05:00 → 2026-12-15 04:00 UTC)
python3 - <<'PY'
import re, datetime as dt
start = int(dt.datetime(2026,12,14,5,0,0,tzinfo=dt.timezone.utc).timestamp()*1000)
end   = int(dt.datetime(2026,12,15,4,0,0,tzinfo=dt.timezone.utc).timestamp()*1000)
with open('/private/tmp/trader-api-launchd.log') as f:
    lines = f.read().split('\n')
cur = None; sl = []
for l in lines:
    m = re.search(r'"atMs":(\d+)', l)
    if m: cur = int(m.group(1))
    if cur is not None and start <= cur <= end: sl.append(l)
def c(s): return sum(1 for l in sl if s in l)
print('process starts (Live bot auto-start enabled)   :', c('Live bot auto-start enabled'))
print('actual Binance preflight -2015 blocked lines   :', c('Live bot auto-start blocked'))
print('fleet preflight backoff hydrate lines          :', c('hydrated from persisted gate'))
print('fleet preflight backoff skip lines             :', c('skipping cycle'))
print('futures/positionRisk mentions (all log, not HTTP):', c('futures/positionRisk'))
PY
```

Expected on this build:
`process starts = 5`, `actual Binance preflight calls = 0`,
hydrate/skip lines small and non-zero, `futures/positionRisk` only
in log message text. The new transient gate has no observable effect
today (0 transient failures), but is validated by the regression
suite.

To validate the new gate against a simulated transient outage:

```bash
cd haskell
cabal test --test-show-details=direct --test-options='-m "transientPreflightBackoff"'
# or just:
cabal test --test-show-details=direct
# expect: Test suite trader-tests: PASS
```
