# Trading Algorithm Audit — 2026-06-24

Scope: the signal → optimization → execution pipeline in `haskell/app/Trader`.
Method: read the core modules, ran three parallel deep-reads of the signal,
execution/risk, and optimizer/backtest layers, then **independently verified
every high-severity claim against the source** before recording it here.
Findings the verification disproved are listed in §5 so they are not chased.

Headline: the dominant, real risk is **selection overfitting in the optimizer/
leaderboard pipeline** — and it is already empirically visible in the repo's own
`ENGINEERING_REVIEW_2026-06-14.md` (leaderboard median = 4 trades, median
in-sample Sharpe = 8.52, 0/500 combos carry a walk-forward summary). The signal
and execution layers are, on inspection, in better shape than a first pass
suggests; most of the "critical" indicator findings did not survive verification.

---

## 1. Critical / High — verified

### 1.1 The optimizer rewards overfit combos by construction
Evidence (code, before the hardening recorded in §6):
- `Trader/Optimization.hs` `defaultTuneConfig` shipped
  `tcWalkForwardFolds = 1`, `tcWalkForwardEmbargoBars = 0`, `tcMinRoundTrips = 0`.
  Any caller that uses the default (tests, internal sub-optimizations, anything
  not going through the CLI) scores **purely in-sample, with no minimum trade
  count**. The CLI (`OptimizeEquityMain.hs`) overrides folds to 7, so production
  is better — but the safe default is the unsafe one.
- Objective `TuneSharpe` (`Optimization.hs:168`) and `TuneRoi` are computed on
  the *same* backtest being maximized, with no penalty for sample size or for
  cross-fold Sharpe instability.

Evidence (production data, from `ENGINEERING_REVIEW_2026-06-14.md` §0):
- Median `tradeCount` across the 500-combo leaderboard = **4**.
- Median in-sample Sharpe = **8.52** (the review itself calls this
  "statistically meaningless given n=4 trades").
- Combos with a `walkForwardSummary` = **0 / 500** — the walk-forward Sharpe
  gate has nothing to fire on at adoption time.

Why it matters: a 4-trade backtest with Sharpe 8 is noise. Ranking 500 of these
by in-sample score and promoting the top is pure selection bias — you are
sampling the right tail of a noise distribution.

Recommended fixes (in priority order):
1. Make `tcMinRoundTrips` a default selection floor (e.g. >= 20-30 round trips)
   inside `defaultTuneConfig`, not just at the CLI, so convenience callers do
   not rank a 4-trade run as an eligible candidate. Separately decide whether
   all-below-floor searches should fail closed instead of returning the existing
   base-threshold fallback.
2. Make walk-forward mandatory in the default (`tcWalkForwardFolds ≥ 5`,
   `tcWalkForwardEmbargoBars ≥ 1`) and **reject** combos that lack a
   `walkForwardSummary` rather than letting them onto the leaderboard.
3. Score on **out-of-fold** Sharpe/ROI (mean across folds) and **penalize the
   cross-fold std** (`TuneStats` already carries `tsStdScore` —
   `Optimization.hs:113` — wire it into the objective).
4. Deflate the selection: with N candidates evaluated, the expected max
   in-sample Sharpe under the null is large. Apply a deflated-Sharpe / Bonferroni
   style haircut keyed off the number of trials before ranking.

### 1.2 Threshold sweep is not fold-aware
`Optimization.hs` `sweepThresholdWithHLWith` selects entry/exit thresholds over
the price series it is handed. Walk-forward protects the *strategy params* but
the threshold grid search should run **inside each training fold** and be frozen
for the test fold; otherwise the swept threshold has seen the test data. Confirm
the call sites pass fold-local slices, not the full series, and add a test that
asserts the test fold is untouched during the sweep.

### 1.3 The pipeline currently produces nothing deployable
Also from the 06-14 review: **0 / 500** combos clear the 18 bp `venueMinEdgeFloor`
cost floor, and the system has not opened a live trade in ~17 days. The cost
floor is the correct guard (see §3), but combined with 1.1 it means the optimizer
emits combos whose edge is entirely consumed by realistic costs. The fix is not
to lower the floor — it is to optimize **net-of-cost edge** as the objective so
the search stops finding gross-edge mirages. Verify `roiImplementationScore`
and the sweep both subtract `roundTripCostAt` before ranking.

---

## 2. Medium — verified

### 2.1 Aroon uses the earliest extreme on ties
`Indicators.hs:318` `highestIdx = V.maxIndex highWindow` returns the *first*
occurrence of the max; canonical Aroon uses the *most recent* extreme. On
repeated equal highs/lows (common after rounding or on flat ranges) this biases
`aroonUp/aroonDown` downward and makes the indicator less responsive. Fix: scan
for the last index of the max/min within the window.

### 2.2 Silent staleness from `latestJust` fallback
Strategy entries pull indicators via `latestJust (… series)` (e.g.
`Strategies.hs:408-414`). When the most recent value is `Nothing` (flat
Stochastic range, zero-prev-price ROC, etc.) `latestJust` walks backward and
returns an older value with **no staleness flag**. During illiquid/halted
periods a signal can fire on indicator values several bars old. Recommend
capping the look-back (reject if the latest valid value is > k bars old) and
surfacing the age in telemetry.

### 2.3 Library default for walk-forward is a footgun (same root as 1.1)
Worth calling out separately: prefer to delete the "safe-looking" default of
1 fold / 0 embargo entirely and require callers to pass an explicit
`TuneConfig`, so an in-sample-only score can never happen by omission.

### 2.4 Magic numbers are pervasive and undocumented
`VolConfGate.hs` (vol thresholds 0.5/1.2, confidence 0.60/0.80, size mults
0.35–1.00), `SignalGates.hs` (headroom ×1.5, edge-spike ×1000 cap 5.0, regime
mass tol 1e-3), `Method.hs` (divergence 0.02, magnitude floor 1e-12 vs sign
tol 1e-9). None are individually bugs, but they are unsourced and many are *not*
swept by the optimizer, so they are silent priors. Recommend: move the
trade-impacting ones into the optimizer's search space or document the
calibration that produced them.

### 2.5 Inconsistent epsilons
`1e-9` in `OrderExecution.hs`, `1e-12` in `Formal/Execution.hs` /
`VolConfGate.hs` / cost code. Positions below `1e-9` are silently zeroed in
`applyExecutedQuantity`. For most assets this is harmless, but pin a single
documented dust threshold rather than scattering three.

---

## 3. What is actually well-built (do not "fix")

These were flagged by the automated pass but verification showed they are
correct or are deliberate, good design:

- **No look-ahead in the core sim loop.** `Trading.hs:1994-1997` decides at bar
  `t` (`prev = pricesV ! t`) and fills/evaluates at `t+1` (`hi/lo = barHigh/Low
  (t+1)`). This is the correct anti-look-ahead pattern.
- **Cost model is realistic.** `costPerSideBreakdown` (`Trading.hs:1179`) charges
  fee + fixed + min + base slippage + vol-scaled slippage + power-law size
  impact + spread, plus funding via `applyFundingWithTotals`. More complete than
  most retail backtesters.
- **Reduce-only IS applied live.** `applyReduceOnlyExecutedQuantity` is used on
  the live close path (`Main.hs:10355, 13994, 14127`) and orders send
  `reduceOnly=True` (`Main.hs:21291`). It is correctly absent from the backtest
  simulator only.
- **Risk-per-trade IS used.** `riskScaleAt` (`Trading.hs:1721`) scales size by
  `risk / stopLossFrac`.
- **A stress-shock penalty exists** in the objective (`scoreBacktest`,
  `Optimization.hs:142-155`) — combos are penalized for fragility under a vol
  multiplier + shock.
- **Donchian breakout uses the prior-bar channel** (`Strategies.hs:892`) — this
  is the *correct* non-look-ahead construction, not a bug.

---

## 4. Suggested priority order

1. **§1.1** — floor min round-trips + mandatory walk-forward in the *default*
   config; reject combos without a walk-forward summary. (Highest leverage; the
   leaderboard is currently noise.)
2. **§1.3 / §1.2** — optimize net-of-cost edge and make the threshold sweep
   fold-local. (Makes the surviving combos actually deployable.)
3. **§1.1.3/1.1.4** — penalize cross-fold Sharpe std and apply a
   multiple-testing haircut before ranking.
4. **§2.2** — staleness cap on indicator fallbacks.
5. **§2.1** — Aroon tie fix.
6. **§2.4 / §2.5** — document/centralize magic numbers and epsilons.

---

## 5. Claims that did NOT survive verification (recorded so they are not chased)

- "ATR seed is off by one." `Indicators.hs:209` averages TR[1..period]
  deliberately because TR[0] has no prior close — this is standard Wilder ATR,
  not a bug.
- "Bollinger uses population variance → bands too tight (critical)." ÷N is the
  **standard** Bollinger convention (StockCharts and most libraries). Not a bug.
- "Reversed envelope multipliers create a long bias." `lower*1.02` and
  `upper*0.98` (`Strategies.hs:415-416`) are *symmetric* — both loosen the
  trigger band toward the center by 2%. No directional bias.
- "Reduce-only never applied / risk-per-trade never used / funding not modeled."
  All three are used in the live path (see §3); the automated pass conflated the
  backtest simulator with the live trader in `Main.hs`.
- "Regime scoring mixes incompatible scales." Each component is normalized by its
  own floor/span to ~[0,1] before averaging (`Strategies.hs:317-319`), which is
  exactly what makes them comparable. The equal-weight average is a defensible
  design choice, not an error.

---

## 6. Implementation status (2026-06-24)

Implemented in this change:

- **§1.1 / §2.3 — `defaultTuneConfig` is now safe by default**
  (`Optimization.hs`): walk-forward scoring defaults to `folds 1->5` and
  `embargo 0->1`, with a `minRoundTrips 0->20` selection floor. The production
  CLI path passes an explicit `TuneConfig`, so its behavior is unchanged. The
  existing threshold sweep fallback still returns the configured base thresholds
  if every candidate misses the activity floor; treat that as a separate
  fail-closed policy decision.
- **§2.1 — Aroon now uses the most-recent extreme** (`Indicators.hs`):
  `lastIndexOfMax/Min` replace `V.maxIndex/minIndex`, which returned the oldest
  extreme on ties.
- **Bonus (found while implementing) — `.env.example` no longer ships the
  walk-forward adoption gates disabled.** It set
  `TRADER_OPTIMIZER_MIN_WF_SHARPE_MEAN=0` and `…MAX_WF_SHARPE_STD=0`, which turn
  OFF the very gates (code defaults 0.3 / 1.5) that stop single-fold overfit
  combos from being adopted. Now set to the safe defaults with a warning comment.

Deliberately NOT changed, with reasons:

- **§1.1.3 cross-fold std penalty** — already implemented in the auto-optimizer
  as `wfSharpeStdScorePenalty` (default 0.05, `Main.hs:12090`), alongside
  `minWfSharpeMean=0.3` and `maxWfSharpeStd=1.5` gates. No need to duplicate.
- **Auto-optimizer `minRoundTrips=3`** (`Main.hs:12022`) — left as-is. The
  auto-optimizer is a *discovery* engine that is permissive by design and gated
  at *adoption*; raising the discovery floor is the wrong layer. The real defect
  the 06-14 review found is that **0/500 combos carry a `walkForwardSummary`**, so
  the adoption-time WF gate has nothing to fire on. That is a plumbing fix
  (compute + persist the WF summary for every candidate) that needs broader
  optimizer/top-combo changes — flagged, not attempted here.
- **§1.1.4 multiple-testing haircut, §1.3 net-of-cost objective, §2.2 indicator
  staleness cap** — each changes scoring or signal semantics and must be
  validated as separate optimizer/signal work before deployment.

## 7. Follow-up status (2026-11-07)

Landed after the original change (#310):

- **#377** — `scripts/verify.sh` pins a UTF-8 locale (the test suite aborted
  decoding `Main.hs` under a bare locale) and 116 stale `tmp/` fixtures that
  predate the walk-forward-summary feature are untracked. The "0/500 combos
  carry a `walkForwardSummary`" figure quoted above came from those stale
  snapshots, not from a plumbing defect: current runs emit the summary and the
  adoption gate already rejects candidates without one (`walk-forward-missing`).
- **#378 — §1.1.4 multiple-testing haircut** (opt-in). `optimize-equity
  --wf-sharpe-trials-haircut SCALE` / `TRADER_OPTIMIZER_WF_SHARPE_TRIALS_HAIRCUT`
  deflates each trial's walk-forward Sharpe mean by
  `SCALE·√(2 ln trials)·sharpeStd/√evaluatedFolds` before the
  `--min-wf-sharpe-mean` gate. Default `0` leaves production unchanged; `1.0`
  is the recommended starting point once its effect on the leaderboard has
  been observed.
- **#379 — §2.2 indicator staleness cap.** `latestJust`/`laggedJust` reject
  readings older than `defaultMaxIndicatorStaleBars` (2) and fail closed; the
  bounded primitives expose the reading's age for telemetry.

Verified against the source and closed without a code change:

- **§1.2 threshold sweep is fold-local.** The CLI tunes on
  `tunePrices = drop fitSize trainPrices` (the trailing `--tune-ratio` share of
  `splitTrain`), and the walk-forward report simulates the frozen thresholds
  over `splitBacktest` fold by fold (`mkFold` in `Main.hs`). The sweep never
  receives a backtest bar. `testSplitKeepsTuneWindowOutOfBacktest` pins the
  split contract (ordered partition, tune window ending at `splitTrainEnd`,
  every tune bar before every backtest bar). The live re-tune path hands the
  sweep the trailing live window, where the "test fold" is the future.
- **§1.3 net-of-cost objective.** Fees, slippage, spread and impact are applied
  inside the simulator, so every tune/backtest metric the sweep ranks on is
  already net of cost, and `minEdge` is floored at `venueMinEdgeFloor`.

Still open (documentation/calibration, no behavior defect): §2.4 magic numbers
and §2.5 epsilon consolidation — closed in §8 below.

## 8. Constants review (2026-11-14): §2.4 and §2.5 closed

Re-read against the current source; the picture is better than §2.4/§2.5
describe.

**§2.4 — the trade-impacting constants are already configurable and swept.**

| Constant (audit wording) | Where it lives now | CLI | Swept by the optimizer |
| --- | --- | --- | --- |
| Vol thresholds 0.5 / 1.2, confidence 0.60 / 0.80, size multipliers 0.35–1.00 | `VolConfGateConfig` defaults in `VolConfGate.hs` (presets `vol_conf_v1_*`) | `--vol-conf-*` | yes: `torVolConf*` ranges in `Optimizer/Optimize.hs` (evidence max, both vol thresholds, both confidence thresholds, all five size multipliers) |
| Entry-edge headroom ×1.5, spike ×1000 / cap 5.0 / 3 consecutive, trend slack, directionality lookback/efficiency/weak-band, predictor tracking floor | `SignalGateConfig` defaults in `SignalGates.hs` | `--signal-*` (wired at `Main.hs` `argSignal*`) | yes: `torSignal*` ranges (headroom, spike multiple, cap and consecutive limit, trend slack multiple and cap, directionality lookback, chop/MR efficiency, weak-band z, tracking floor) |
| Regime mass tolerance 1e-3, efficiency tolerance 1e-12 | `directionalityRegimeMassTol`, `directionalityEfficiencyTol` in `SignalGates.hs` | fixed | no — numerical tolerances (probability mass must sum to 1 within 1e-3; efficiency comparisons), not trading priors |
| Divergence 0.02, magnitude floor 1e-12, sign tolerance 1e-9 | `regimeDivergenceThreshold`, `momentumMagnitudeFloor`, `momentumSignTolerance` in `Method.hs`, each named and documented | fixed | no — the only trading prior left fixed is the 2 % "strong divergence" cut used by the divergence-aware methods; the other two are numerical guards |

So the "silent priors" concern reduces to one constant (`regimeDivergenceThreshold`), and the real risk the section pointed at — thresholds that trading depends on but the search cannot touch — does not exist: every gate parameter the optimizer promotes is part of its search space and is persisted with the trial.

**§2.5 — the execution epsilons were consistent; they are now named.**

The audit counted three epsilons. Reading them: `OrderExecution.hs` uses a 1e-9 dust threshold for fills and residual positions plus a 1e-12 *relative* tolerance in the fill-conservation assertion; `Formal/Execution.hs` restates the same 1e-9 in its naive spec (its 1e-12 appears only as a probe quantity in the verification grids); `VolConfGate.hs`'s 1e-12 is a division guard on the volatility evidence maximum, unrelated to dust. There was no disagreement to reconcile. `OrderExecution.hs` now exports `executionDustQuantity` (1e-9) and `executionRelativeTolerance` (1e-12) and uses them in both accounting paths, with haddocks stating their roles; the formal spec keeps its own literal by design (it must stay naive and independent of the implementation), and `verifyFormalExecution` already checks implementation and spec agree on quantities straddling the threshold (0, 1e-12, 1e-9, 1e-6, …).

With this, every item in §1 and §2 is either implemented (#310, #377–#381) or verified against the source and recorded here.

## 9. Production evidence (2026-12-18)

Source: the **Inspect Hetzner operations** run of 2026-12-17 13:38 UTC (workflow
run 50065797669), both servers on `608af5d`. This is the first time the changes
this audit shipped can be read against production.

**Selection (research server).**

| Observation | Value |
| --- | --- |
| Leaderboard | 3,878 combos: 43 deployable, 3,174 candidate, 661 raw |
| Strict deployable candidates | 39 across 5 symbols (ARB 7, BCH 3, DOT 1, NEAR 3, UNI 25) |
| Auto-optimizer attempts in the journal tail (33 h) | 123 outcomes: 107 admitted at least one combo, 16 admitted none |
| Discovery-recovery passes started | 62 |

- The leaderboard this audit started from (§1.1: 500 combos, median 4 trades,
  none with a walk-forward summary) is gone in production. A deployable combo
  needs a walk-forward summary by construction (`comboProcessingTier`), so the
  43 deployable rows confirm §7: current runs emit and persist it.
- The walk-forward gates and the multiple-testing haircut (enabled 2026-11-08;
  since #412 it counts every earlier trial on the same symbol and interval, not
  only the run's own) have **not starved admission**: 87 % of attempts admit a
  combo. With cumulative counts the haircut is several standard errors of the
  fold mean (√(2 ln N) is 1.7 for a 4-trial run alone, 3.5 at N = 400 and 4.7
  at N = 55,000), which is a demanding bar for a rate that high.
- The run cannot say whether trials clear that bar comfortably or the haircut is
  not in effect. The report did not show whether
  `TRADER_OPTIMIZER_WF_SHARPE_TRIALS_HAIRCUT` reached the container, which
  gate rejected the trials that failed, or how far above the floor the
  admitted ones sit. The server already journals a per-run record summary with
  one counter per gate; the inspection dropped it.
- **Change in this follow-up:** the inspection now reports `optimizerSelection`
  on both roles: the gate settings, the per-attempt sums of those record
  summaries, the stored per-scope trial counts with √(2 ln N), and the margin of
  recently created combos over the floor in fold-dispersion units. The next run
  answers the three questions above. A combo stores the fold count it
  requested, not the one its backtest evaluated, so the margin in standard
  errors is reported at the requested count, an upper bound. A combo admitted
  under the haircut has `marginInStandardErrorsAtRequestedFolds ≥ trialsHaircut
  × √(2 ln N)` at its admission; a lower value shows the haircut was not
  applied, a higher one does not prove it was.

**Signals and execution (trading server).** Ten pinned workers, all
`ta_regime_switch` or `ta_best` on 6 h bars.

| 30-day replay against live | Value |
| --- | --- |
| Bars compared / agreeing | 868 / 830 |
| Entries taken by the replay / by the live bots | 14 / 1 |

- The report re-computes the live signal function (`signalAtBar`) at seven of
  the bars where the replay entered and the live bot did not. At four of them
  it returns the replay's direction (BCH twice, DOGE, DOT): those entries were
  lost to live-only execution inputs, the size floor first, which #417 fixed.
  At the other three (BCH `ta_best`, 2026-12-06, -07 and -16) it returns
  `HOLD (NON_DIRECTIONAL_WEAK_BAND)`, and for the last one, recorded after
  #417 was deployed, the live bot logged that same reason. That is a signal
  gate the backtest does not have; see the finding below.
- The §2.2 staleness cap (#379) is parity-neutral. `technicalPredictionsForBacktest`
  scores TA methods by running the same streaming candidate functions on each
  prefix of the series, so the backtest and the live bot apply the cap
  identically; the strict precomputed `*At` route is used only by the SMA-cross
  methods.
- Even at full parity the pinned set trades about 1.4 times per combo per
  month, which matches its backtests (for example 66–69 trades over 4,936 bars
  for the ARB candidates). Low activity is a property of the selected
  strategies, not a gate failure.

**Finding: the backtest does not apply the directionality gate the live bot
applies, and its parameters are sampled without being tested.** This corrects
§8, which called the gate thresholds "configurable and swept" after checking
that they are CLI flags and optimizer ranges, without checking that the
backtest reads them.

| Entry gate | Live signal (`Main.hs`, latest signal) | Backtest engine (`Trading.hs`, `simulateEnsembleLongFlatVWithHLChecked`) | Sampled per trial |
| --- | --- | --- | --- |
| Directionality (chop, mean-reversion, weak band) | `signalDirectionalitySnapshotWithConfig` with the combo's settings | stub: `const (True, Nothing)` | lookback 12–48 bars, chop efficiency 0.03–0.15, weak-band efficiency 0.20–0.50, weak-band z 0.20–1.00 |
| Entry-edge headroom | `signalEntryHeadroomOkWithConfig` with the combo's multiple | `signalEntryHeadroomOk` with the default 1.5, then the fee-buffer gate with the combo's multiple | multiple 1.1–2.5 |
| Regime edge, multi-timeframe consensus, cross-asset, meta-label, funding/open interest | applied when the combo enables them | stubs that always pass | where the optimizer exposes them |

- Both functions call the same `signalRunPostDirectionGates`; the engine passes
  constants where the live signal passes the real checks. The entry-edge
  spike, trend and fee-buffer gates read the combo's settings in both, and so
  does the TA candidate admission (`admitStrategyCandidate`), which the
  backtest and the live bot share.
- The headroom difference is small and runs the other way. The fee-buffer gate
  already requires `edge >= multiple × threshold + cost` with the combo's
  multiple in both, so the engine's extra default-1.5 check only matters for a
  multiple below 1.5 with costs under `(1.5 − multiple) × threshold`, where
  the engine skips an entry the live bot would take.
- The directionality gate is the material one, and its consequence is on
  selection, not only on activity. Each combo carries four directionality
  settings drawn at random that no backtest ever exercised, so the search
  cannot prefer good values and the walk-forward evidence describes a
  strategy with different entries from the one that trades.
- The weak-band rule requires the lookback window's net move to point in the
  trade's direction (`zScore >= zMin` for a long, `<= -zMin` for a short).
  A random walk's efficiency over 24 bars is about 0.2, inside the default
  weak band (0.08–0.35), so the rule vetoes most entries taken against the
  recent move, which is what a reversion candidate of `ta_best` is. That is
  consistent with BCH: ten replay entries in thirty days, none live.
- Two ways restore "backtest what you trade". **(A) The engine applies the
  directionality gate (and the combo's headroom multiple).** Live behavior does
  not change; backtests, optimizer trials, threshold sweeps and the periodic
  re-backtest take fewer entries, and combos whose evidence rested on vetoed
  entries lose their tier. Prices are the only input needed when no Kalman
  regime estimate exists, which covers the TA methods (every current pin);
  exact parity for Kalman-based methods also needs the regime probabilities
  in the step metadata. **(B) The live signal stops applying a gate the
  backtest did not validate.** That makes live take the entries the evidence
  assumed, and loosens a live protection.
- Recommendation: (A), because it changes no live order and makes the
  sampled settings count in the search. It is proposed in #426. The gates that need data the backtest does
  not have (multi-timeframe, cross-asset, meta-label, funding/open interest)
  cannot be moved into the engine the same way; for those the consistent
  choice is that automatically adopted combos keep them off until the
  backtest can evaluate them.

**A measurement to stop quoting.** The daily engineering reviews of 2026-12-12
to 2026-12-14 still report "0 / 500 combos with `walkForwardSummary`, median
`tradeCount` 4, cost floor rejects all". Those figures describe the store on the
host that runs the review (500 combos, statistics unchanged since 2026-06-14, a
Binance key the venue rejects), not the Hetzner leaderboard above. Production
selection should be read from the inspection artifacts.

## 10. Production evidence (2026-12-19)

Source: two **Inspect Hetzner operations** runs of 2026-12-19 (workflow runs
50464451984 and 50465787931, reports captured 08:20–08:23 and 08:34–08:35
UTC), both servers on `b040374`. They are the first runs with the
`optimizerSelection` section added in §9, and the first since the backtest
engine applies the directionality gate (#426, on the research server since
2026-12-18 20:22 UTC). Figures are from the second run; the optimizer figures
are identical in the first.

**Selection (research server).**

| Observation | Value |
| --- | --- |
| Gate settings in the container | floor 0.3, dispersion ceiling 1.5, haircut 1.0 |
| Stored trial counts | 22 scopes, median 114, largest 210: a haircut of 3.08 to 3.27 standard errors |
| Optimizer runs in the newest three journal files (2026-12-18 20:11 to 2026-12-19 08:16 UTC) | 41 merged (21 primary, 20 discovery-recovery), none failed |
| Trials in those runs | 204, **none eligible** |
| First gate each trial failed | activity floor 139, exposure floor 38, walk-forward Sharpe mean after the haircut 17, timeout 9, other 1 |
| Runs journalled as `optimizer.auto.admitted` | 35 of 41, 105 UUIDs |
| Board combos created in the last 1 / 7 / 30 days | 0 / 240 / 2,377 |
| Newest combo on the board | created 2026-12-17 13:03:02 UTC |
| Walk-forward folds requested by the combos of the last 7 days | 2 for every one (30 days: median 2, largest 7) |
| Leaderboard | 3,819 combos: 34 deployable, 3,121 candidate, 664 raw |

- **§9's questions.** The haircut reached the container. In this window the
  activity and exposure floors reject 177 of 204 trials before the
  walk-forward gates are reached, and the 17 trials that reach them all fail
  the Sharpe mean after the haircut. The combos created in the last seven days
  sit a median of 4.1 fold standard deviations above the floor (5.8 standard
  errors at two folds).
- **This corrects §9**, which read `optimizer.auto.admitted` as "the attempt
  admitted a combo" and concluded from 87 % of attempts that the gates had not
  starved admission. The event is journalled when the board holds a UUID after
  the merge that it did not hold before (`optimizerAdmissionStats`), and the
  merge also reads the board's remote copy. Here it fired in 35 of 41 runs,
  three UUIDs a run on average, while no trial was eligible and the newest
  combo on the board did not change. The 87 % was not an admission rate.
- **The board stopped growing on 2026-12-17, before the directionality gate.**
  Its newest combo was created at 13:03 UTC that day: 43 hours before this
  run, and 31 hours before #426 reached the research server. The four newest
  combos are ETH `ta_regime_switch` rows created within eight minutes of each
  other, all marked `intrabar-take-profit-first`. #423, merged 2 h 25 min
  later, makes every trial stop-first, so the optimizer no longer produces
  such rows. That is consistent with the board's growth having been
  take-profit-first rows, which adoption refuses, but this run cannot show it:
  it read the newest three journal files, and every deploy starts a new one,
  so it saw nothing before 2026-12-18 19:47 UTC. The rejection mix in the
  table is from after the gate only.
- **The walk-forward evidence of the recent combos rests on two folds.** All
  240 combos created in the last seven days requested two folds; the
  optimizer's default is seven. The research role runs with
  `TRADER_OPTIMIZER_HYPERBAND=true` and a seed budget of 0.35
  (`deploy/hetzner/trader.research.env.managed`). `scaleTrialBudget` scales a
  low-budget seed's fold count with the budget (⌊7 × 0.35⌋ = 2), and
  `promoteTrialBudget` restores bars, epochs and hidden size for the survivors
  but not the folds. With two folds the standard error in the haircut comes
  from a single difference. If fold Sharpes are independent and normal, the
  margin in standard errors then follows a t distribution with one degree of
  freedom, not the normal that √(2 ln N) assumes: a trial whose true mean
  equals the floor clears a 3.08-standard-error haircut 10 % of the time,
  against 0.1 % under the normal and 1.1 % at seven folds. §9 called the
  haircut "a demanding bar"; at two folds it is not. Not changed here.

**Signals (trading server).**

| 30-day replay against live | 2026-12-17, `608af5d` | 2026-12-19, `b040374` |
| --- | --- | --- |
| Bars compared / agreeing | 868 / 830 | 868 / 848 |
| Entries taken by the replay / by the live bots | 14 / 1 | 12 / 1 |
| BCH `ta_best`: replay entries / bars in position / agreeing bars of 118 | 10 / 33 / 85 | 5 / 15 / 103 |

- #426 is the only change to the backtest between the two builds (the window
  also moved two days). BCH, the pin §9 traced to the weak-band rule, loses
  half of its replay-only entries, and the replay now disagrees with the live
  bots on 20 bars instead of 38.
- Three of the ten pinned bots run (BCH, DOT, NEAR; flat, `HOLD (TA_NEUTRAL)`).
  The other seven have not run since #422 refused their take-profit-first
  combos on 2026-12-17. Strict deployable candidates remain for three
  symbols: ARB 6, DOT 1, UNI 24 (2026-12-17: 39 across five).

**Readiness check.** The first run failed its `ready` check on the trading
role: `/ready` answered 503 and `/health` reported `botRecoveryReady: false`
with `draining: false`. The second run, fifteen minutes later, passed with the
same three bots, not restarted in between. The live auto-start loop revokes
readiness at the start of every cycle while it re-reads the venue's positions,
and a failed read leaves it revoked until the next cycle, so one sample can
land in that window. The run does not show which of the two it was.

**Change in this follow-up.** The inspection now sums the optimizer's runs for
each of the newest twelve server processes (`runs.byProcess`), with the board
combos created while each ran and how many of them are take-profit-first;
counts the merged runs that had an eligible trial and those after which the
board's newest combo was newer; polls `/ready` for up to two scan cycles
before reporting it; and echoes the hyperband settings. The next run can then
say what the optimizer's trials failed on before and after #423 and #426.

**Open.**

- Whether stop-first trials can be admitted at the current floors. Nothing has
  been added to the board since before #423. If the next run confirms that
  the optimizer kept running through that period, the candidates are the
  gates in the order they rejected trials above: the activity and exposure
  floors, then the Sharpe mean after the haircut.
- Whether to restore the configured fold count when a trial is promoted to
  the full budget, so that the walk-forward gates and the haircut read more
  than two folds.

## 11. Production evidence by server process (2026-12-20)

Source: the **Inspect Hetzner operations** run of 2026-12-20 (workflow run
50668112688, reports captured 19:13–19:14 UTC), both servers on `3fe30d7`
(#427). It is the first run with `runs.byProcess`, which sums the optimizer's
runs for each of the newest twelve research server processes. Every deploy
starts a process, so the sums separate the builds. The newest process started
at 19:08 UTC for #427 and has no runs yet.

| Process start (UTC) | Started by | Hours | Runs | Runs with an eligible trial | Trials | Eligible | Board combos created (take-profit-first) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 12-14 03:26 | #415 | 0.7 | 2 | 0 | 10 | 0 | 0 |
| 12-14 04:05 | #416 | 13.8 | 48 | 9 | 238 | 24 | 24 (23) |
| 12-14 17:53 | #417 | 18.5 | 60 | 4 | 300 | 15 | 15 (15) |
| 12-15 12:23 | #418 | 16.1 | 58 | 11 | 288 | 29 | 29 (26) |
| 12-16 04:27 | #420 | 10.7 | 43 | 4 | 214 | 10 | 10 (10) |
| 12-16 15:09 | #421 | 22.4 | 80 | 11 | 398 | 39 | 39 (38) |
| 12-17 13:34 | #422 | 2.4 | 9 | 0 | 44 | 0 | 0 |
| 12-17 15:58 | #423 | 27.8 | 97 | 0 | 484 | 0 | 0 |
| 12-18 19:47 | #425 | 0.6 | 1 | 0 | 4 | 0 | 0 |
| 12-18 20:22 | #426 | 11.0 | 36 | 0 | 180 | 0 | 0 |
| 12-19 07:22 | #424 | 35.8 | 122 | 1 | 614 | 1 | 1 (0) |

Every eligible trial reached the board: in each process the board combos
created while it ran equal its eligible trials.

| Period | Hours | Runs | Trials | Eligible | Of which stop-first |
| --- | --- | --- | --- | --- | --- |
| Before #423 (#415 to #421) | 82 | 291 | 1,448 | 117 | 5 |
| #422, which changes only live adoption | 2 | 9 | 44 | 0 | 0 |
| #423 to the directionality gate (#423, #425) | 28 | 98 | 488 | 0 | 0 |
| With the gate (#426, #424) | 47 | 158 | 794 | 1 | 1 |

- **The yield fell with #423, not with the gate.** Before #423, 39 of 291
  runs had an eligible trial. At that rate the 98 runs between #423 and the
  gate would all lack one with a probability below one in a million. The nine
  runs of #422's process have none either, a 27 % chance at the same rate.
- **What fell away was take-profit-first rows.** 112 of the 117 eligible
  trials before #423 were take-profit-first, which adoption and pinning
  refuse. §10 inferred this from the board's four newest combos; the sums by
  process show it for every build since 2026-12-14. Counting only stop-first
  trials, the optimizer found 5 eligible in 291 runs before #423 and 1 in 256
  after it. With six events in all the difference is not significant (a
  binomial test conditional on the total gives 0.14), so neither #423 nor the
  gate can be shown to have changed the stop-first yield. It was about one
  eligible trial every 58 runs at best.
- **Where the trials go.** First gate failed, before #423 and after it:
  activity floor 48 % and 63 % of trials, exposure floor 19 % and 18 %,
  walk-forward Sharpe mean after the haircut 16 % and 14 %, walk-forward
  dispersion 2 % and none, timeout 4 % in both; eligible 8 % and 0.1 %. The
  rise of the activity share with #423 is not explained.
- **The one eligible trial since #423** is UNIUSDT 6h `ta_best` (`d9c213f8`),
  stop-first, created 2026-12-19 08:30 UTC and tiered deployable. Its
  backtest ends at equity 1.04 after 4,936 six-hour bars, about 3.4 years.
- **The prior pool is take-profit-first.** 2,257 of the 2,313 board combos
  created in the last 30 days carry `intrabar-take-profit-first`. The
  background optimizer reads its priors from the board
  (`optimizerPriorArgsFromEnv` defaults `--prior-json` to the top-combos
  file), ranks them on their stored scores, and did not look at their
  intrabar rule. With the research settings
  (`TRADER_OPTIMIZER_PRIOR_SAMPLE_PROB=0.35`, surrogate guidance at 0.25, no
  prior seeds) about half of the freshly sampled trials (0.35 + 0.65 × 0.25)
  start from those rows, and since #423 they run stop-first from parameters
  chosen under take-profit-first fills. Whether this holds the stop-first
  yield down is not measured.
- **Trading server.** Unchanged: three bots (BCH, DOT, NEAR) run flat, and
  the 30-day replay agrees with them on 852 of 862 bars. `/ready` reported
  ready at the first sample on both roles, so §10's polling was not needed.

**Change in this follow-up.** With `--p-intrabar-take-profit-first` at 0 (the
research setting), `selectOptimizerPriorTrials` drops prior rows whose
`params.intrabarFill` is take-profit-first (`priorTrialsForIntrabarRule`).
That covers the empirical priors, the prior seeds and the surrogate. A row
without the field counts as stop-first, as it does for adoption; a positive
probability keeps every row.

**How to read the next runs.** The research server runs about 580 optimizer
runs a week. At the stop-first rate seen since #423 (1 in 256) a week would
give about two eligible trials; at the stop-first rate before #423 (5 in 291),
about ten. Six or more in the first week after this deploy would have a 3 %
chance at the first rate, so `runs.byProcess` can tell the two apart in about
a week, not in a day.

**Open.**

- Why the share of trials failing the activity floor rose from 48 % to 63 %
  with #423.
- §10's two-fold walk-forward evidence is unchanged.

## 12. Production evidence after the prior filter (2026-12-30)

Source: two **Inspect Hetzner operations** runs of 2026-12-30 (workflow runs
52760358450 and 52761011728, reports captured 13:31 and 13:35 UTC), both
servers on `344a6ea` (#436). The prior filter of §11 (#428) reached the
research server on 2026-12-23 05:19 UTC. The deploys after it (#433 to #436)
change live execution, the trading pins and web dependencies; of the research
settings only the retained-UUID list changed. The journal sums are the same
in both runs. The board figures come from the second, because the first read
a board built five days earlier (last finding).

| Process start (UTC) | Started by | Hours | Runs | Runs with an eligible trial | Trials | Eligible | Board combos created (take-profit-first) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 12-17 15:58 | #423 | 27.8 | 97 | 0 | 484 | 0 | 0 |
| 12-18 19:47 | #425 | 0.6 | 1 | 0 | 4 | 0 | 0 |
| 12-18 20:22 | #426 | 11.0 | 36 | 0 | 180 | 0 | 0 |
| 12-19 07:22 | #424 | 35.8 | 122 | 1 | 614 | 1 | 1 (0) |
| 12-20 19:08 | #427 | 55.1 | 194 | 0 | 970 | 0 | 0 |
| 12-23 02:12 | #432 | 3.1 | 11 | 0 | 54 | 0 | 0 |
| 12-23 05:19 | #428 | 37.0 | 120 | 0 | 600 | 0 | 0 |
| 12-24 18:18 | #433 | 0.4 | 1 | 0 | 4 | 0 | 0 |
| 12-24 18:40 | #434 | 1.7 | 4 | 0 | 20 | 0 | 0 |
| 12-24 20:21 | #435 | 22.0 | 85 | 2 | 424 | 2 | 1 (0) |
| 12-25 18:21 | #436, still running | 115.2 | 405 | 3 | 2,024 | 5 | 5 (0) |

| Period | Hours | Runs | Trials | Eligible | Runs with an eligible trial |
| --- | --- | --- | --- | --- | --- |
| Before #423, stop-first trials only (§11) | 82 | 291 | 1,448 | 5 | not counted |
| #423 to #428 (the first six rows) | 133 | 461 | 2,306 | 1 | 1 |
| After #428 (the last five rows) | 176 | 615 | 3,072 | 7 | 5 |

Where the trials end, as a share of the trials of each period:

| Trial outcome | #423 to #428 | After #428 |
| --- | --- | --- |
| Fails the activity floor | 62.7 % | 63.9 % |
| Fails the exposure floor | 18.5 % | 11.5 % |
| Fails the walk-forward Sharpe mean, after the haircut | 13.8 % | 17.5 % |
| Timeout | 3.9 % | 4.3 % |
| Backtest failed, no gate reached | 1.0 % | 2.5 % |
| Eligible | 0.04 % | 0.23 % |

The same for each of the optimizer's two passes:

| Pass | Period | Runs | Trials | Eligible | Activity | Exposure | Walk-forward Sharpe mean | Timeout | Backtest failed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `primary` | #423 to #428 | 232 | 932 | 1 | 69.6 % | 16.1 % | 7.0 % | 6.0 % | 1.2 % |
| `primary` | After #428 | 309 | 1,236 | 1 | 76.1 % | 5.2 % | 13.2 % | 5.0 % | 0.4 % |
| `discovery-recovery` | #423 to #428 | 229 | 1,374 | 0 | 58.0 % | 20.1 % | 18.4 % | 2.5 % | 0.9 % |
| `discovery-recovery` | After #428 | 306 | 1,836 | 6 | 55.7 % | 15.8 % | 20.4 % | 3.9 % | 3.9 % |

- **The stop-first yield is up, and seven events cannot show it.** After #428
  the optimizer found 7 eligible trials in 615 runs, spread over 5 runs;
  between #423 and #428 it found 1 in 461. A binomial test conditional on the
  total gives 0.08 for the trials. Three of the seven are XRPUSDT trials
  created within five minutes of each other, in one run: the running process
  has five eligible trials in three runs. Runs are therefore the fairer unit,
  5 against 1, which gives 0.19. The rate since #428, one eligible trial per
  88 runs, is compatible with the stop-first rate before #423, one per 58: at
  that rate 615 runs give 10.6, and seven or fewer has a probability of 0.17.
- **§11's rule for this reading was too loose.** It said that six or more
  eligible trials in the first week would have a 3 % chance at the rate since
  #423. All seven fell in the first week, so by that rule the yield moved.
  But the rule took that rate as known when it rested on one event, and it
  counted trials as independent. The 0.19 above allows for both. More weeks
  will not settle it: the window between #423 and #428 is closed at one event
  in 461 runs, and the 95 % interval of that rate reaches 1.2 per 100 runs,
  above the 0.8 runs per 100 with an eligible trial since #428.
- **What #428 did change is where trials fail.** The exposure-floor share
  steps down at the deploy: it is 16.7 to 19.5 % in the five processes before
  #428 with more than 50 trials and 10.3 to 13.9 % in the three after it. It
  fell in both passes, from 16 % to 5 % in the primary one. So more trials
  reach the walk-forward gate, 17.7 % against 13.8 %, where nearly all still
  fail the Sharpe-mean floor. The activity share did not move, so §11's open
  question stands.
- **The eligible trials come from the discovery-recovery pass.** Six of the
  seven, in four runs, where that pass had none in 229 runs before #428 (0.11
  by the same test). The primary pass found one in 232 runs before and one in
  309 after.
- **More trials fail without reaching a gate.** A record that is not
  eligible, not under a gate and not a timeout is a trial whose backtest
  process exited with an error or printed something the optimizer could not
  read. In the discovery-recovery pass these went from 13 of 1,374 trials to
  72 of 1,836, 0.9 % to 3.9 %, and the step is at the same deploy: 0.6 to
  1.9 % of all trials in the processes before it, 2.1 to 3.0 % in those
  after. The journal's record summary has no counter and no reason for them,
  so the report cannot say what fails.
- **Every eligible trial reached the board, and six are still on it.** The
  #435 process had two on the board read on 2026-12-25 and has one today; the
  running process has all five. The six are tiered deployable and none is
  take-profit-first. Three are XRPUSDT 6h `ta_regime_switch` (created
  2026-12-28 21:14 to 21:19 UTC, validated scores 0.036, 0.035 and 0.025, 28
  or 29 round trips), a symbol with no strict deployable candidate on
  2026-12-25. One is UNIUSDT 6h `ta_best` (`a94752ad`, 2026-12-28 02:20 UTC),
  whose validated score of 0.280 is the highest among UNI's strict
  candidates. The report lists only the four newest combos, so it does not
  name the other two, nor which of the two combos of 2026-12-25 (LINKUSDT
  `d25287c6`, UNIUSDT `6315ebed`) left the board. The older body the trading
  API returned in the first run, built 2026-12-28 05:46 UTC, does: its four
  newest combos include UNIUSDT `3aec3c82` (2026-12-26 02:49 UTC,
  deployable) and `6315ebed`, and not `d25287c6`, the newer of the two. So
  the five of the running process are probably three XRP and two UNI, and
  the one that left is probably the LINK combo, which fits LINK's strict
  count falling to zero; that is the trading server's board, not the
  research one. The six have walk-forward Sharpe means from 0.60 to 1.70
  against the 0.3 floor, and each requested two folds, so §10's caveat
  applies to all.
- **Most of the rise in deployable rows is not new combos.** The research
  board has 47 deployable rows against 22 on 2026-12-25. Five of the 25 are
  combos created since; the rest are older rows that changed tier. Strict
  deployable candidates went from 0 to 12 for BCHUSDT (the newest of its top
  three was created on 2026-11-09) and from 15 to 27 for UNIUSDT, and fell
  from 1 to 0 for LINKUSDT and from 2 to 1 for ARBUSDT. The re-backtest loop
  is one path that changes a stored row (60
  `optimizer.combos.backtest_updated` events since 2026-12-24 18:40 UTC);
  whether it explains these was not traced.
- **Trading server.** Five 6h bots run (ARB, BCH, ETC, NEAR, UNI; #436
  dropped DOT). ETC is short since the bar of 2026-12-28 12:00 UTC and the
  others are flat. All five pins are on the board and deployable. The 30-day
  replay agrees with the bots on 123 of 134 compared bars. Nine of the eleven
  differences are UNI's: on six bars the bot was long while the replay was
  flat, and on three it was flat while the replay was long, after two
  max-PnL-timing exits and one market-governor hold. `/ready` reported ready
  at the first sample on both roles, and every check passed in both runs.
- **The first run read a board built five days earlier.** Since #418
  `GET /optimizer/combos` answers from the body it built last; when the
  board's inputs have changed it marks that body `X-Top-Combos-Stale: 1` and
  rebuilds it in the background. The research API still held the body it
  built for the inspection of 2026-12-25 18:31 UTC, so the 13:31 run got
  that one: 22 deployable rows, the newest combo from 2026-12-25 04:50, and
  `boardCombosCreated` 0 for a process with five eligible trials. The trading
  API answered with a body from 2026-12-28 05:46 UTC. That request started
  the rebuild, and the run four minutes later read boards built at 13:31 UTC.
  The inspection did not look at the mark. Earlier runs were not affected:
  each read a body built at most twelve minutes before it asked.

**Change in this follow-up.** The inspection asks `/optimizer/combos` again
while the body it gets is marked stale and was built before its first
request, for up to six minutes, sending the body's tag so the server answers
304 instead of the same body. The report's `leaderboard.freshness` says
whether the board it used was still stale, how old it was, how many requests
it took and how long it waited, and the workflow's new `leaderboardFresh`
check fails a run that never got a current board. No runtime change.

**Open.**

- The before-and-after count cannot show whether #428 raised the stop-first
  yield. Alternate runs without the filter would. Nothing decided here
  depends on it.
- What fails in the discovery-recovery trials that end without a gate or a
  timeout, 3.9 % of them since #428, and a counter for it in the journal's
  record summary.
- Why about twenty older rows became deployable between 2026-12-25 and
  2026-12-30.
- §11's open items are unchanged: the activity share is 63 % before #428 and
  64 % after it, and all six new combos requested two walk-forward folds.
