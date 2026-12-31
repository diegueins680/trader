# Trader

Portfolio risk research v1 (2026-12-24): research only, not connected to trading. `haskell/research/` holds a separate Cabal package with an exact-rational overlay that scales a set of requested position weights down by one common factor, on a 1/1000 grid, until four registered caps hold: 100% gross exposure, 16.66% per symbol, a daily model variance of 1/2500 (2% daily volatility) from a 60-day covariance shrunk one fifth toward its diagonal, and 3.5% for the mean of the three worst daily losses in the window. It never increases a weight or changes its sign, and it rejects stale, incomplete or misaligned history. The executable `portfolio-risk-v1` reads one JSON decision on stdin and prints the scaled weights as exact fractions; it places no orders and reads no credentials, and `haskell/trader.cabal` is unchanged. Run the tests with `cd haskell/research && cabal test portfolio-risk-v1-tests`, the scoped Z3 lemmas with `python3 scripts/research/portfolio_risk_proof_v1.py`, and `python3 scripts/research/portfolio_risk_replay_v1.py` to recompute the 91 historical decision scales and the development report from the committed Binance closes and compare them with the committed files. `python3 test/portfolio_risk_v1_test.py` rehearses the prospective collector offline against the committed closes (set `PORTFOLIO_RISK_V1_BINARY` to the built executable to include it). The historical figures are exposed development data for a fixed equal-weight request across nine symbols, not results of the live strategies, and they do not show the overlay is better. The registered prospective window (2026-12-02 to 2027-01-19) was closed on 2026-12-31 with no decision captured, so v1 is historical evidence only and the collector should not be run for it. [Contract](formal/research/portfolio-risk-v1-contract.md), [notes and runbook](research-notes/portfolio-risk-v1-2026-11-30/README.md).

Backtest directionality gate (2026-12-18): the backtest engine now applies the directionality gate the live signal applies (`NON_DIRECTIONAL_CHOP`, `NON_DIRECTIONAL_WEAK_BAND`), with the combo's `signalDirectionality*` settings on the closes up to each bar. The window reaches back across the start of the tune window, the backtest window and each walk-forward fold, because each of those slices hands the engine the closes before it; a fold's first bars are judged on the window the live signal had. Until now the engine passed an always-true stub in its place, so a backtest took entries the live bot holds on, and the four directionality settings the optimizer samples per trial (lookback bars, chop efficiency, weak-band efficiency, weak-band z) were never exercised by any backtest. In the 2026-12-17 Hetzner replay, three of the seven missed entries that were re-computed with the live signal function were `HOLD (NON_DIRECTIONAL_WEAK_BAND)`. Everything that runs the engine now takes only the entries the gate allows: CLI backtests, optimizer trials, threshold sweeps (including a live bot's own re-tune), the leaderboard re-backtest, the bot-start smoke backtest and the audit replay. Expect fewer trades in a backtest of the same combo, a lower optimizer admission rate, and combos whose evidence rested on vetoed entries losing their standing as they are re-evaluated. The live signal and order code are unchanged. The engine carries no regime probabilities, so it applies the gate exactly as the live signal does for methods without a Kalman context (the technical-analysis methods), and for Kalman-based methods it omits the live gate's mean-reversion-dominant and invalid-regime vetoes. The engine's entry-edge headroom check also reads the combo's `signalEntryEdgeHeadroomMult` instead of the default 1.5, as the live signal does; that only matters for a multiple below 1.5.

Walk-forward Sharpe haircut enabled (2026-11-08): the research optimizer deployments (Hetzner research overlay and Fly research app) now set `TRADER_OPTIMIZER_WF_SHARPE_TRIALS_HAIRCUT=1.0`, and `deploy/hetzner/docker-compose.yml` passes the key through to the container (without that passthrough an overlay value never reaches the binary). Each optimizer trial's mean walk-forward Sharpe is reduced by `1.0 × √(2 ln trials) × sharpeStd/√evaluatedFolds` before the `TRADER_OPTIMIZER_MIN_WF_SHARPE_MEAN` (0.3) comparison, so fewer candidates clear the gate: with 4 trials the haircut is about `1.67 × sharpeStd/√folds`, with 6 about `1.89 × sharpeStd/√folds`. Expect a lower admission rate and watch the `wfSharpeMean<` filter-reason counter; set the variable to `0` to restore the previous gating.

Indicator staleness cap (2026-11-07): streaming technical-analysis strategies (`ta_trend`, `ta_reversion`, `ta_breakout`, `ta_best`, `ta_regime_switch`) read each indicator through `latestJust`/`laggedJust`, which used to fall back **without limit** to the newest present reading. Indicators return no reading for degenerate windows (zero range, zero volume, zero prior price), so during a flat or illiquid stretch a signal could fire on a reading from an arbitrarily old bar with no sign of its age. Both lookups now reject a reading older than `defaultMaxIndicatorStaleBars` (2 bars) and fail closed: in such a stretch the strategy returns no candidate for that bar instead of acting on stale data, so signal availability can drop there by design. This matches the strict precomputed per-bar paths, which never fall back. `laggedJustAgeWithin`, `laggedJustWithin` and `latestJustWithin` in `Trader.TechnicalAnalysis.Indicators` expose the reading's age and an explicit cap; the two-bar default is the single knob and is not yet configurable per calibration.

Order idempotence (2026-10-09): obligation 35 **closes**. Exchange order and cancel requests are never re-sent by the HTTP layer, even with `TRADER_HTTP_RETRY_WRITES=true` (CE-IDEMP-001: a lost response could otherwise duplicate a filled order); an unknown outcome is recovered by re-reading venue position or balance on the next decision, or by client order id. Reads still retry.

Drain gates (2026-10-09): obligation 14 **closes**. After SIGTERM, running bots, the bot auto-start loop and the auto-optimizer used to keep starting new work until their own shutdown step (CE-DRAIN-001). Now, once the server drains, bot start is refused, bots make no new order decisions (a routine already in flight still places its protection orders; positions carry over to adoption after restart), and no optimizer process is launched. HTTP work routes and backtests were already gated; credential probes stay available.

Minimum-size cap (2026-10-08): a fraction-sized futures entry (`orderQuoteFraction` with `maxOrderQuote`) is no longer raised to the exchange minimum above `maxOrderQuote`; such an order is refused with "No order: exchange minimum order size ... exceeds maxOrderQuote" (CE-ROUND-003). Without `maxOrderQuote`, or for explicit quantities, nothing changes. Order amounts now never round up on the wire (owner-approved): exchange-grid values (e.g. 0.29) are sent exactly as before, while raw, unquantized sizes - Binance orders sent without fetched filters, Coinbase sizes - are truncated at 8 decimals instead of rounded to nearest, and DEX token amounts are converted exactly (the old floating nudge could round up). Obligation 9 **closes**.

Readiness epoch (2026-10-08): obligation 16 **closes**. `/ready` and `/health`'s `ready`/`botRecoveryReady` used to keep reporting a reconciled inventory after a bot stopped (leaving its position open) or a manual trade changed inventory, until the next scan, which can take minutes during adoption (CE-READY-001). Readiness is now tied to the runtime epoch its scan snapshot was taken at: every bot start, promotion, stop, cleanup and live manual trade bumps the epoch under the runtime lock, and readers report ready only at the scanned epoch and while the scan is fresh (ten scan intervals, at least five minutes). A live manual trade suspends readiness from admission to completion. Readiness covers the auto-start account (the server credentials the bot fleet trades); other users' accounts in multi-user mode are not reported. Readiness gates no order path, and deploy health (`/health` status) is unchanged.

Live ownership closure (2026-10-07): obligation 15 **closes** for the trading system's own actors. Two production changes: **(1) server-role gate** — every Binance place/cancel, the Coinbase market order and the DEX transaction send refuse on a server whose `TRADER_SERVER_ROLE` is `research`, `read-only`, `readonly` or `fly` (also the default on an unlabelled Fly machine), before any network call; test-mode orders are unaffected, and the Hetzner research box now gets `TRADER_SERVER_ROLE=research` from its managed env (it holds the trading key pair). **(2) exchange-account identity** — live mainnet Binance ownership is keyed by the Binance account UID (signed read-only `/api/v3/account`, cached per key pair), so two key pairs on one account are one owner; if the UID cannot be resolved, the manual trade returns 503 and the bot start is refused. Out of scope by design: the exchange web UI, an operator running the one-shot CLI trade, other software with the same keys.

Live ownership guard (2026-10-07): a live bot and a manual trade can no longer act on the same position at once. A position identity is the API credential pair an order is signed with plus the symbol (so each exchange account should be traded through a single key pair). `POST /trade` and `/trade/async` now return **409** when a live bot owns the same account and symbol (dry runs and Binance test-mode trades are unaffected), and bot start refuses an identity while a manual trade is in flight or another tenant's bot already trades it on that account (counterexamples CE-LIVE-002 and CE-LIVE-003). Close-position remains available as a reduce-only operator override. `/trade/async` refuses before queuing; a bot that starts while the job waits makes the job fail with the same conflict. A bot with live trading enabled owns its symbol even when `dryRun` is set, because the bot order path ignores `dryRun`. See the closure note above for cross-process and account-level identity.

Causal replay successor (2026-10-07): `causal-replay-v3` composes immutable consumed-bar observations with exact replay accounting. Its scale uses only a strict pre-decision burn-in; late bars, forged scales and invalid values reject, and unsupported targets become neutral before accounting. The new nine-component rational schema intentionally differs from frozen observations and cannot load existing PPO artifacts. Eight SMT lemmas, a 32-state/39-transition control model and 512 Haskell-oracle rows provide scoped evidence under A-CAUSAL-REPLAY-V3; truthful timestamps, funding alignment and runtime semantics remain assumptions. This certified scope excludes learner composition and historical-data campaigns; the separate v5 learner below has regression evidence only. CE-RL-025 stays refuted in frozen training; counts remain **15 scoped closures / 22 partial / 1 open**.

The separate [causal transition v4 adapter](formal/research/causal-transition-v4-contract.md)
provides immutable training-interface evidence from that replay. In
`scripts/research/causal_transition_v4.py`, call
`transition_v4(session, next_bar, funding_events, action, enabled=True)` with
an exact integer action `0`, `1`, or `2` (targets `-1/4`, `0`, `1/4`). Success
returns `(following_session, transition)`; rejection returns `None` and preserves
the old session. Each transition records the nine exact observation inputs,
requested action, support-adjusted accounting target, original receipt and
`net-equity-delta-v4` reward (`after.equity - before.equity`, including costs).
Terminal transitions retain losses and liquidation evidence with no next
observation; nonterminal transitions require a valid next observation. The
recorded target does not imply a completed fill. The adapter is disabled by
default and has synthetic regression evidence only. A nine-input learner,
floating-point conversion and authenticated availability ingestion are outside
this adapter; the frozen twelve-input PPO path and its artifacts are unchanged.

The separate [causal PPO v5 learner](formal/research/causal-ppo-v5-contract.md)
now connects the adapter to a nine-input actor/critic and terminal-safe GAE.
`train_causal_ppo_v5(initial_bars, outcomes, seed, enabled=True)` in
`scripts/research/causal_ppo_v5.py` accepts 26–4096 initial bars and a tuple of
1–4096 `Outcome(next_bar, funding_events, terminal=False, fill=Fraction(1),
multiplier=Fraction(1), impact=Fraction(0))` values. The seed must be an exact
integer from `0` through `2**32 - 2`. Collection samples from the old causal
observation before consuming each outcome, then performs four PPO/critic updates
per batch of at most 256 transitions. The discount is `0.99` per transition,
independent of elapsed wall time. The burn-in scale remains fixed.

This learner is disabled by default. It checks rational-to-float conversion
error (relative error at most `2**-52`), rejects nonzero underflow and overflow,
and stages updates in separate immutable `causal-optimizer-v5` snapshots. Its
result retains exact receipts, requested-action probabilities, requested/consumed/
unused counts and stop reason. Risk termination stops collection without padding;
input exhaustion leaves nonterminal inventory open and is not a liquidation.
Any rejected consumed outcome or numeric/training stage returns `None` without
publishing a partial result. Synthetic regression evidence supports this new
path; inherited formal certificates do not extend to it automatically. It has
no persistence, artifact-loading or production entrypoint. Authenticated data
availability, realistic fills, formal refinement and economic evaluation remain
separate work; no financial trials or original38 status changes are claimed.
An explicit [helper-consumer audit](formal/research/replay-shield-contract.md)
checks the three extension modules' exact source/import/call inventories and six
strict default guards. It rejects unknown consumers and external effects while
leaving the frozen mutable-Replay model unchanged; it does not certify learner
numerics, data admission or training flow.

Live stop fix (2026-10-07): `botStop` is now a hard stop. A bot worker killed mid-order used to swallow `ThreadKilled` inside `try @SomeException` and keep placing protection, trigger or algo orders or cancelling by prefix after the stop had been reported (counterexample CE-LIVE-001, reproduced on GHC 9.4.8). Every `try` and `catch` in `haskell/app` (17 modules) now goes through `Trader.App.AsyncSafe.trySync`/`catchSync`, which rethrow asynchronous exceptions, and no other module may import a capture combinator, so the compiler rejects new swallowing sites. This also covers the kline-step wrapper above the order path, the Binance timestamp cache, request-ops logging and the TopCombosStore lock heartbeat. `System.Timeout.timeout` now fires through these calls; five reviewed threads that only forward their outcome to a waiter still capture everything. Synchronous errors are handled exactly as before. Obligation 15 gains evidence but stays open.

Accounting reconciliation (2026-10-07): obligation 8 **closes** for the delivered offline path. Every recorded `Replay` row reconciles in binary64. The wealth roll-forward is within 15u·M + 15H of prior equity + gross + funding − costs. Gross, funding and each cost term are within stated multiples of u of their formulas on the executed inputs, and invalid market data rejects before any row. Z3 certifies the rounding, product-chain, accumulation and ledger-identity lemmas, and each constant is derived exactly and checked against its stated bound. The identity lemma caught a sign error in the first draft. Fill calibration against real venues is empirical and not claimed. Counts are now **15 scoped closures / 22 partial / 1 open**. [Contract](formal/research/accounting-reconciliation-contract.md).

Bounded values (2026-10-06): obligation 7 **closes** for the delivered offline path under an explicit, registered gap/solvency assumption A-GAP-BOUND: per-bar |return| <= 1/2, funding <= 3% of the prior price, and the registered stress maxima. Source binding, Z3-certified generic rounding lemmas and an exact per-operation binary64 error propagation (literal values, underflow terms, normal-range premise) show that every non-terminal `Replay` state satisfies the floor and computed exposure bounds and an exact drawdown below 3/20 + 2^-50, every risk or horizon termination liquidates flat with positive equity, and proposal rejections place no order. A 288-episode stress probe adds tested evidence. The unconditional floor stays refuted (CE-RL-002/003 lie outside the assumption). Counts are now **14 scoped closures / 23 partial / 1 open**. [Contract](formal/research/bounded-values-contract.md).

Observation causality audit (2026-10-06): obligation 17 **stays open** with a new counterexample, CE-RL-025. The frozen runner fits `Scale` on the whole training prefix, and `collect` normalizes in-prefix training observations (and `supported()` gating) with it, so a training-time observation at t changes when only bars after t change (witness: max change 1.05). A fixed-scale probe (250 per-decision checks) shows `Replay` itself is causal, and evaluation observations are unaffected. Frozen code is not edited; a causal-scale successor needs a new registration. Counts stay **13 scoped closures / 24 partial / 1 open**. [Contract](formal/research/observation-causality-contract.md).

Split isolation (2026-10-06): obligation 2 **closes** for the delivered offline research path. The owner resolved the long-open purge/embargo question in favor of the standard definition (embargo applies only to training rows after a fold's test window, so it is vacuous for these forward folds; the six-bar gap is still not described as two additive regions). Fresh AST binding of every fold-loop data use, six SMT region lemmas, registered fold and holdout arithmetic, and the complete research-module certificates reproduce; a metamorphic probe shows evaluation results ignore every value at or after `testStop`. Counts are now **13 scoped closures / 24 partial / 1 open**. [Contract](formal/research/split-isolation-contract.md).

Optimizer numerics (2026-11-16) audits the arithmetic of `causal-optimizer-v5` (network forward and Adam update) without changing any runtime code. All 36 arithmetic expressions are classified. Overflow is detected at every site: the five matrix products rely on no floating-point flag, because an overflowed intermediate stays infinite or NaN until an explicit finiteness check, and every other operation runs under a raising floating-point state. Underflow either raises or, inside a matrix product, changes an entry by at most 2^-1067. Along the chains the successor learners build (`create_v5`, then at most 16384 `update_v5` calls at learning rate 0.0003), the invariant m^2 <= 54 v limits the computed Adam step to 7.5 times the learning rate (the published change adds one rounding of the subtraction, at most 2^-53 of the parameter), so parameters stay below 2^6 and network outputs below 2^11 and the learners' 2^99 guards on Q values and state values never fire. Fifteen SMT implications (seven in binary64 floating point) with two controls, 12 crafted range failures, 384 underflow checks and 1440 checked updates provide scoped evidence. Pre-activations and gradients remain detected rather than bounded; NumPy, BLAS and libm behaviour and an initial-parameter bound of 8 (tested on 512 seeds) are assumptions; nothing here concerns accuracy or convergence. Obligation 10 stays open: the remaining step is the owner's decision on retiring the frozen paths. Counts stay **20 scoped closures / 17 partial / 1 open**. [Contract](formal/research/optimizer-numerics-contract.md).

Causal OPE v9 (2026-11-16) adds default-disabled `causal-ope-v9`: the `causal-ope-v8` adapter calling the exact estimator `ope-rational-v3` instead of `ope-rational-v2`. Six token occurrences differ from the reviewed v8 module (version, entry name, estimator import and call). Every episode the adapter admits lies in the estimator's certified domain, so an admitted evaluation is no longer rejected for size: 48 fixture runs (24 per learner) at the full 32-decision horizon are published and match an independent exact-rational oracle, where v8 rejects six, and a model with subnormal target probabilities is published. Estimates equal v8's wherever v8 publishes. v8's sampling-law gap bounds (2^-50 absolute, 2^-34 per trajectory weight) carry over unchanged. Six SMT implications with two controls, v8's 48-state publication model, 10 evaluations (72 oracle episodes) and 19 rejections provide scoped evidence. Capacity is not statistical evidence: the estimate is marked unreliable and no unbiasedness, independence or economic claim follows. `causal-ope-v8` is unchanged. Obligation 10 stays open (network and optimizer arithmetic is guarded, not bounded; frozen paths are not retired). Counts stay **20 scoped closures / 17 partial / 1 open**. [Contract](formal/research/causal-ope-v9-contract.md).

Exact OPE v3 (2026-11-15) adds default-disabled `ope-rational-v3`: the exact estimator `ope-rational-v2` under a new version with a rational size limit of 2^20 bits instead of 8192. The module differs from the reviewed v2 module in exactly three tokens (version, entry name, limit). A size certificate now bounds every value the estimator checks: for every admitted batch of up to 256 episodes and 32 decisions of finite binary64 values, numerators and denominators have at most 1,006,337 bits, so the size check cannot reject an admitted batch and remains only as a defensive check. The bound holds for subnormal probabilities and largest-finite rewards and needs no probability floor. Six SMT rule implications with one unreduced-fraction control, the bound evaluated over all 8192 (episodes, decisions) pairs, v2's 23-state publication model, 65 batches matched against an independent exact-rational oracle and 37,845 per-call certificate checks provide scoped evidence. The bound covers object sizes, not time or memory, and is not tight (a typical full batch peaks near 676,000 bits). No adapter calls v3 yet: `causal-ope-v8` still uses v2 and keeps its small capacity. The estimate is marked unreliable and no statistical or economic claim follows. Obligation 10 stays open. Counts stay **20 scoped closures / 17 partial / 1 open**. [Contract](formal/research/ope-rational-v3-contract.md).

Causal OPE v8 (2026-11-13) adds a default-disabled adapter that feeds the recorded transitions and behavior probabilities of `causal-value-v6` and `causal-ppo-v7` runs to the exact estimator `ope-rational-v2`. It imports no frozen v1 module and neither trains nor samples. Each run contributes its first H transitions (H at most 32); a run shorter than H rejects the whole evaluation, so no run is dropped or padded. The gap between a recorded probability and the probability with which the learner draws that action is now bounded: at most 2^-50 absolutely, at most 2^-40 relatively above the 2^-10 evaluation floor, and at most 2^-34 on a trajectory weight, under the standard rounding model and a uniform draw on the 2^-53 grid. Four SMT implications with one floor-removal control, a 48-state publication model, 9 evaluations (24 episodes) matched field by field against an independent exact-rational oracle, 9 on-policy controls and 96 integer-counted sampling-law checks provide scoped evidence. The estimator's 8192-bit size limit makes capacity small: six fixture runs at H = 32 reject, four are admitted. Target probabilities and value models are caller-supplied, the estimate is marked unreliable, and no unbiasedness, independence or economic claim follows. Frozen evaluation and its counterexamples are unchanged; obligation 10 stays open. Counts stay **20 scoped closures / 17 partial / 1 open**. [Contract](formal/research/causal-ope-v8-contract.md).

Causal PPO v7 (2026-11-12) adds a default-disabled PPO learner that composes `ppo-objective-v2` and `gae-targets-v2` with causal replay v3, transition v4 and the functional optimizer v5. Unlike causal PPO v5 it imports no frozen v1 module: softmax, sampling and advantage normalization are local scalar code. The action is drawn before the step's outcome is read with one uniform draw per step, all three action probabilities are floored at 2^-100, every consumed reward, network value, advantage, target and residual is guarded at 2^99, normalization underflow is counted and published, and actor and critic candidates are accepted together or not at all. Six SMT implications with one guard-removal control, a 240-state training-stage model, 822 replayed sampling checks and 822 exact-rational GAE target checks provide scoped evidence. The simplex, sampling and normalization lemmas are exact-real; binary64 softmax, normalization, network and optimizer arithmetic are guarded, not bounded by proof. Causal PPO v5, the frozen learner and its counterexamples are unchanged and not retired; obligation 10 stays open. Counts stay **20 scoped closures / 17 partial / 1 open**. [Contract](formal/research/causal-ppo-v7-contract.md).

PPO objective v2 (2026-11-11) adds a default-disabled, disconnected clipped-PPO loss/gradient kernel: scalar IEEE operations with `math.fsum` (no NumPy/BLAS), logits and advantages bounded at 2^100, old probabilities floored at 2^-100 so the ratio is bounded, and a coefficient selected by branch instead of multiplied by an activity flag, so no `0 · inf` can form. CE-RL-012 inputs reject (the in-domain analogue has a finite loss and an exactly zero gradient); CE-RL-013 is reproduced as intended clipped-objective behavior. Eight SMT implications, an exact rounding chain (loss < 2^201, gradient < 2^202), a 60-digit decimal oracle and a frozen-helper differential provide scoped evidence. The frozen helper and causal-ppo-v5 are unchanged; obligation 10 stays open. Counts stay **20 scoped closures / 17 partial / 1 open**. [Contract](formal/research/ppo-objective-v2-contract.md).

Causal value v6 (2026-11-11) adds a default-disabled conservative Double-DQN learner that composes `value-objective-v2`, causal replay v3, transition v4 and the functional optimizer v5. It is the first learner whose import closure contains no frozen v1 module. The action is drawn before the step's outcome is read, behavior probabilities are exact rationals (11/12 greedy, 1/24 otherwise), terminal rows take no bootstrap, and every consumed reward and network value is guarded at 2^99 so targets stay within 2^100; bootstrap and objective underflow are counted and published, and any stage failure publishes nothing. Six SMT implications with two guard-removal controls, a 292-state training-stage model and 822 exact-rational target checks provide scoped evidence. Network forward and optimizer arithmetic are finiteness-guarded, not bounded by proof. The frozen learner and its counterexamples are unchanged and not retired; obligation 10 stays open. Counts stay **20 scoped closures / 17 partial / 1 open**. [Contract](formal/research/causal-value-v6-contract.md).

Value objective v2 (2026-10-06) adds a default-disabled, disconnected conservative Double-DQN loss/gradient kernel: scalar IEEE operations with `math.fsum` (no NumPy/BLAS), magnitudes bounded at 2^100, the penalty skipped when alpha = 0 and computed from differences only, and underflowed `exp` terms counted and published. CE-RL-014 inputs reject (in-domain analogues are finite: loss < 2^202), CE-RL-015 becomes shift-invariant, and a new counterexample found during proof, CE-RL-024 (signed-zero bitwise difference), is preserved and resolved by zero canonicalization. Six SMT queries, an exact rounding chain, a 60-digit decimal oracle and a frozen-helper differential provide scoped evidence. The frozen learner is unchanged. Counts stay **12 scoped closures / 25 partial / 1 open**. [Contract](formal/research/value-objective-v2-contract.md).

Exact replay runner v2 (2026-10-06) composes `funding-events-v2` and `replay-accounting-v2` into a default-disabled episode runner over a fixed target schedule. Step k reads only bar left+k and the matching funding bucket; the final step is forced terminal. Seven SMT index/telescoping/funding-causality queries, a horizon-1..8 step model, 157 Haskell-reconciled receipt rows and 64 metamorphic future-rewrite episodes provide scoped evidence; the metamorphic check rejects deliberately leaky future-price and future-funding variants. It has no policy and assumes settlement grid time is availability time. Counts stay **12 scoped closures / 25 partial / 1 open**. [Contract](formal/research/replay-runner-v2-contract.md).

Exact funding events v2 (2026-10-06) adds a default-disabled, disconnected funding-settlement loader successor: canonical ASCII fixed-point decimal and integer-time admission, exact Fraction coefficients, first-close-no-earlier bucketing and all-or-nothing immutable publication. Eleven SMT size/endpoint queries, 256 exhaustive sweep cases, an 8-state publication model and 146 Haskell Rational oracle loads provide scoped evidence; both CE-RL-019 witnesses reject as out-of-domain text before arithmetic, and admitted coefficients compose exactly with replay-accounting-v2. The frozen loader stays refuted (F-RL-FUNDING-FINITE) and unchanged. The original 38 remain **12 scoped closures / 25 partial / 1 open**; obligation 10 stays open. [Contract](formal/research/funding-events-v2-contract.md). No candidate, champion, fleet, live flag, market data or holdout changes.

Exact replay accounting v2 (2026-10-06) adds a default-disabled rational transition kernel, explicit flat/failed terminal liquidation receipts, bounded raw funding aggregation and conservatively rounded impact. Nine SMT queries, a 28-state/52-edge publication model and 128 generated episodes/1166 Haskell Rational comparisons provide scoped evidence. The original 38 remain **12 scoped closures / 25 partial / 1 open**: the kernel is not connected to frozen learning/replay and does not close a whole-system criterion. [Contract](formal/research/replay-accounting-v2-contract.md). No candidate, champion, fleet, live flag or holdout changes.


Waiting backtests now register in FIFO order. Immediate requests return the existing Busy response while waiters are queued; cancellation removes only the caller's ticket, and draining wakes waiters without new admission. Execution timeouts and concurrency limits are unchanged. See the [progress contract](formal/research/admission-progress-contract.md) and [engineering report](research-notes/sequential-control-2026-09-17/admission-progress-2026-10-06.md). Current ledger: **12 scoped closures, 25 partial, 1 open**; the full mission remains incomplete.

The [candidate stage audit](research-notes/sequential-control-2026-09-17/lifecycle-stage-2026-10-06.md) verifies that delivered policy writers/loaders preserve Research eligibility and reject promoted metadata. Scoped obligation 25 closes only with all composing certificates reproduced; totals at that stage-preservation milestone were 12 scoped closures, 24 partial, 2 open. Earlier counts below are historical. No runtime, model, live setting or promotion eligibility changes.

Verified offline report exports have an opt-in `--report-bundle-v2` mode. It publishes one complete, retryable `report-bundle-v2.json` in an existing output directory, using exclusive linking and file/directory fsync. Matching retries preserve the existing file; conflicts fail closed. The default seven-file export remains unchanged. See the [contract](formal/research/report-bundle-contract.md) and [recovery evidence and usage](research-notes/sequential-control-2026-09-17/report-bundle-2026-10-06.md).

Offline diagnostics now include default-disabled `ope-rational-v2`: exact probability ratios, trajectory weights, IS/PDIS/WIS/DR estimates and ESS, with bounded rational arithmetic and whole-batch rejection. Results remain descriptive and never authorize promotion. See the [contract](formal/research/ope-rational-contract.md) and [engineering evidence](research-notes/sequential-control-2026-09-17/ope-rational-2026-10-06.md).

Offline research now has a separate default-disabled `point-in-time-training-v3` entry. It requires release/first-seen/collection/revision witnesses, freezes each bar at its decision vintage, rejects missing or ambiguous data, and calls the existing PPO successor only after complete admission. It does not infer historical availability or enable a candidate. See the [point-in-time contract](formal/research/point-in-time-contract.md) and [engineering report](research-notes/sequential-control-2026-09-17/point-in-time-2026-10-06.md).

Closed-trade snapshot recovery rejects malformed numeric records and checks synthetic index bounds before restoring history. Invalid records are omitted; if the selected history cannot fit machine indices, no history is restored. Valid history and identity checks retain their semantics, and persisted positions still cannot seed startup exposure. See the [recovery contract](formal/research/closed-trade-recovery-contract.md).

Binance quantity sizing now rejects negative raw quantities, non-finite, negative or contradictory effective filter bounds and invalid supplied prices before minimum-size retry. A positive minimum-notional filter requires an available price for base-quantity sizing; quote-only sizing needs no manufactured price. Probe minimum expansion also rejects non-finite results. Valid-input sizing and configured limits are preserved. See the [sizing admission contract](formal/research/sizing-input-contract.md).

Binance order admission also rejects positive values that serialize to zero at the existing eight-decimal wire precision (for example, `1e-9` and `5e-9`). It checks the unchanged rendered decimal using exact fixed-point parsing before credentials. Nonzero accepted wire bytes and base-before-quote selection are preserved. See the [wire-admission contract](formal/research/order-wire-contract.md); tick/lot membership and complete exposure-cap proofs remain open. Zero-wire maker prices also return “No order” before any market fallback.

Binance order constructors now reject non-finite or nonpositive selected quantities and prices before credential access or request construction. Market orders retain base-quantity priority; ignored quote values do not override a present base. Missing-amount errors retain their message but occur before missing-credential errors. See the [numeric admission contract](formal/research/order-number-contract.md). Wire precision, venue filters and complete order-cap proofs remain separate.

Upward quantity/tick rounding now uses an exact rational ceiling with finite output checks. Invalid maker prices return “No order” even when market fallback is enabled; other maker fallback reasons keep their existing behavior. See the [upward-rounding contract](formal/research/upward-rounding-contract.md). Exact decimal wire/grid and complete order-cap proofs remain open.

Quantity-normalization callers reject non-finite values and invalid grid metadata before minimum-size fallback, preventing a zero rejection from becoming a positive minimum order.

The Binance downward-rounding helper now uses exact rational grid flooring and rejects invalid numeric inputs. It cannot return a finite value above its input; values just below a grid boundary may conservatively lose one step (binary64 `0.3` on a `0.1` grid becomes `0.2`). See the [contract](formal/research/quantity-rounding-contract.md). Final decimal order serialization and minimum-size increases remain unverified. Current obligation status: five scoped closures, 27 partial, six open.


The default-disabled [PPO artifact byte codec v4](formal/research/ppo-artifact-v4-contract.md)
now checks caller-supplied SHA256/provenance references and preserves completed
immutable PPO training state before producing the existing Haskell v3 request.
It performs no file I/O or activation. Trust-anchor authentication, Haskell-side
artifact admission and production loader integration remain unresolved; no candidate
is adopted and no additional broad obligation is closed.

The explicit [PPO snapshot bridge v3](formal/research/ppo-process-bridge-v3-contract.md)
now connects trained offline PPO snapshots to the existing supervised Haskell
inference process. Its Python encoder defaults to disabled; use `enabled=True`
and `--offline-snapshot-v3` only for research. Exact-bit request decoding checks
versions, dimensions, completed-step metadata, finiteness and numeric bounds.
Build the research executable with GHC 9.4.8 `-O2` as described in the
[runbook](formal/research/README.md). The 20 ms final admission guard remains.
This transient request is not an authenticated artifact or a production model;
no candidate is adopted. At that bridge milestone, five scoped obligations were closed, 26 partial and seven
open remained. See the [engineering report](research-notes/sequential-control-2026-09-17/ppo-process-bridge-followup-2026-10-05.md).


The default-disabled [PPO successor v2](formal/research/ppo-successor-v2-contract.md)
now composes actual offline collection and training with checked GAE and immutable
actor/critic snapshots. Numeric or partial-update failure returns no training
result. It is an engineering entry with synthetic conformance evidence, not a
replacement for the frozen screen or a production policy. No additional broad
obligation is closed; see the [follow-up](research-notes/sequential-control-2026-09-17/ppo-successor-followup-2026-10-04.md).

Async jobs and backtest capacity now share the server drain latch: a request with a
stale readiness snapshot cannot reserve either pool after draining begins. Existing
reservations retain cleanup ownership. A newly rejected synchronous backtest uses
HTTP 503; waiting backtests stop retrying on drain. Standalone/offline constructors
remain independent. See the [contract](formal/research/drain-pool-contract.md).
This does not certify bot/order admission or whole-server quiescence.

The new [offline inference process contract](formal/research/inference-process-v2-contract.md)
adds a default-disabled standalone Haskell engineering fixture. It initializes one
child before reading a request, keeps the request budget at 20 ms, and rejects
late results or failed cleanup. TERM/KILL and bounded exit polling replace reliance
on a post-call elapsed check in this new path. OS scheduling and primitive completion
remain assumptions. It is not an artifact loader, runner integration or production
service; v1 CE-RL-017 remains valid. See the [runbook](formal/research/README.md#offline-inference-process-v2).


The [obligation closure audit](formal/research/obligation-closure-audit.md) gives all 38 formal obligations explicit closure criteria and next actions. The verifier now admits evidence-backed closure: causal normalization, symbol isolation, default-disabled, capability separation and no production learning are closed for the delivered offline boundary under the [source-isolation contract](formal/research/capability-isolation-contract.md); At that source-isolation milestone, 26 partial and 7 open obligations remained unresolved. The [data-composition contract](formal/research/data-composition-contract.md) records the 28 checked scale-use sites and six symbol-key proofs, including explicit shared training inputs. This does not certify inherited production authorization or deployed images.

The default-disabled [optimizer snapshot v2](formal/research/optimizer-snapshot-v2-contract.md) repairs partial state publication for its own offline update/forward path using immutable snapshots and conditional single-reference publication. Concurrent stale updates reject; the frozen learner remains reproducible. This does not close whole-system atomicity, prove hard inference cancellation, or change any trading policy.


The [reward accounting audit](formal/research/reward-accounting-contract.md) distinguishes call-relative learning reward from compounded economic return. Source-derived real identities and synthetic tolerance checks preserve the existing simulator/reporter; no candidate or live behavior is introduced.

The [replay cutoff audit](formal/research/replay-cutoff-contract.md) extends ordering coverage to a seven-or-more-bars class using an integer SMT lemma and finite model checking. Actual observation/reward equivalence remains unproved; no financial trial or simulator change is introduced.

The [replay ordering audit](formal/research/replay-order-contract.md) distinguishes delayed policy targets from compulsory terminal liquidation at the endpoint. A finite-call model and synthetic actual-helper traces check event ordering; full runtime and numeric-accounting refinement remain open.

The [funding boundary audit](formal/research/funding-boundary-contract.md) checks conditional settlement-to-bar mapping and preserves synthetic finite-input overflow (CE-RL-019). It does not change the loader or establish historical occurrence or provider availability.

The isolated [exact ESS diagnostic](formal/research/ess-v2-contract.md) is disabled by default. It uses rational arithmetic to avoid weight-moment underflow; it is not connected to the frozen OPE estimator and cannot establish policy reliability.

The [OPE algebra audit](formal/research/ope-algebra-contract.md) checks conditional estimator identities and preserves an ESS underflow fixture. It does not establish reliable policy evaluation or change the frozen estimator; the fixture is outside the current deterministic six-step OPE weight domain.

The [inference boundary audit](formal/research/inference-boundary-contract.md) checks conditional proposal guards and first-maximum selection. The 20 ms gate measures a completed call; it does not preempt stalled inference or bound later validation/selection. No policy behavior changes.

The [optimizer publication audit](formal/research/optimizer-publication-contract.md) distinguishes checked prepublication staging from sequential attribute stores. An instrumented interruption leaves mixed state (CE-RL-016); the frozen optimizer is unchanged and concurrent atomicity remains an acceptance blocker.

The [value-objective audit](formal/research/value-objective-contract.md) checks Double DQN target selection and conditional CQL gradient algebra. Preserved finite-input loss failures block any numerical-safety claim; the frozen learner and champion are unchanged.


The separate [GAE target v2 kernel](research-notes/sequential-control-2026-09-17/target-v2-followup-2026-09-28.md) is disabled by default; the separate PPO successor now uses it for engineering training. It preserves terminal reward bits and rejects non-finite batches; it does not repair or replace the frozen learner.


Trader is a Haskell trading research and execution system with a React operations UI. It supports exchange-backed signals, cost-aware backtests, optimizer research, live-bot supervision, formal safety checks, and Fly/Hetzner deployment.

> Live trading can place real orders. Keep `TRADER_BINANCE_LIVE=false` and `TRADER_BOT_TRADE=false` until credentials, risk limits, deployment identity, and exchange permissions have been verified. The browser starts in paper mode and never starts a bot merely because a combo was applied.

The numerical proof drivers use [independent premise and violation queries](formal/research/query-isolation-contract.md). Solver limits and mathematical claims are unchanged; inconclusive results still fail verification.

The [PPO objective audit](formal/research/ppo-objective-contract.md) verifies scoped exact-real branches and preserves a finite-loss/NaN-gradient counterexample in the frozen learner. Objective clipping is not a hard risk bound; no policy is repaired or promoted.

## What is included

- Haskell CLI, REST API, backtester, optimizer, and supervised live bots
- Binance, Coinbase, Kraken, Poloniex, and CSV market-data paths
- LSTM, Kalman, online-neural, technical-analysis, and ensemble methods
- Cost, exposure, drawdown, stale-data, capital-preservation, and execution gates
- Walk-forward and overfit-aware optimizer evidence with top-combo adoption controls
- React monitoring UI for signals, bots, positions, trades, optimizer results, and operations
- Persisted bot ownership for exchange positions, so system-opened positions remain attributable across bot restarts
- Machine-checked formal-spec registry and repo-wide verification wrappers

See [CHANGELOG.md](CHANGELOG.md) for detailed feature history and [.env.example](.env.example) for the complete runtime configuration surface.

## Offline sequential-control research

The [2026-09-28 assurance follow-up](research-notes/sequential-control-2026-09-17/gap-risk-review-2026-09-28.md)
refreshes primary-source surveillance and checks conditional gap-risk lemmas plus
replayable loss-floor counterexamples. `bash scripts/verify.sh formal` includes
actual replay conformance using hash-pinned NumPy and a
[source-linked causal read-footprint check](formal/research/causal-footprint-contract.md).
The latter rejects feature-source lookahead and unsupported dependencies under
explicit base-array/runtime assumptions; historical release timing remains open. The
[training-prefix check](formal/research/training-prefix-contract.md) also derives
fit and episode bounds from source, conditional on already admitted arrays; it
does not establish online causality of the whole historical-panel loader. No candidate passed; scoped
proofs do not establish a future loss ceiling or complete research acceptance.
The [artifact-admission check](formal/research/artifact-admission-contract.md)
binds a finite gate model and SMT metadata predicates to the existing offline
loader. Trusted parser/helper semantics and externally supplied provenance remain
assumptions; this is not artifact authenticity or production-loader verification.
The [training-transition check](formal/research/transition-admission-contract.md)
verifies necessary terminal-flatness and successor-admission predicates from
source. It does not establish complete liquidation accounting or realistic fills.
A [terminal-target numerical audit](research-notes/sequential-control-2026-09-17/terminal-numerics-followup-2026-09-28.md)
reproduces cancellation and overflow in the unchanged PPO/GAE research learner.
These remain unresolved blockers; finite inputs alone do not establish finite or
exact targets, and no historical impact is inferred.

The [2026-09-17 evidence package](research-notes/sequential-control-2026-09-17/final-decision-memo.md)
adds a 50-paper literature update, current predictor-fidelity audit and a
preregistered simulated PPO/Double-DQN/CQL comparison. No candidate passed.
All seeds and failed paths are retained; reused development data is explicitly
contaminated, and protected holdouts remain unopened. No champion or live setting
changes. Existing TCN/PatchTST/Transformer identifiers retain their documented
ridge/similarity proxy semantics and existing accurate aliases.

The research runner requires `--run-registered-development-v1` and exact approved
development-file hashes. Its default-disabled, non-authorizing Haskell proposal
boundary has no production caller. See [reproduction and dependencies](research-notes/sequential-control-2026-09-17/reproduction.md)
and [unmet acceptance conditions](research-notes/sequential-control-2026-09-17/deliverables-index.md).
Policy artifacts require typed provenance and valid source/data digests as well as
a matching content hash; incomplete metadata fails closed. No environment
variable or production service is added.

The Python research proposal boundary requires explicit Python `True` gates and
finite real numeric inputs; truthy strings, numeric flags, complex values and
masked observations cannot authorize a simulated proposal. Invalid gates stop a
replay before pending fills or market-state reads, while inference failures return
no proposal. See the [proposal type audit](research-notes/sequential-control-2026-09-17/proposal-types-audit.md).

Replay indices, horizons, collection seeds and transition budgets must be integers;
fractional or boolean values are rejected. Prices, funding and behavior probabilities
must use real, unmasked one-dimensional arrays. Admission checks representation
and bounds without scanning future values. See the [episode admission audit](research-notes/sequential-control-2026-09-17/episode-admission-audit.md).

Training collection rejects incomplete market transitions and unavailable successor
observations instead of storing artificial terminal rewards or zero observations.
Fully accounted risk losses remain learning samples. See the
[transition admission audit](research-notes/sequential-control-2026-09-17/transition-admission-audit.md).

Research normalization snapshots validated parameters into immutable float64 arrays.
Malformed feature vectors, invalid deviations and arithmetic overflow cannot produce
normalized observations; short supplied training prefixes are rejected. See the
[normalization audit](research-notes/sequential-control-2026-09-17/normalization-admission-audit.md).

Policy saves validate the same v1 parameter names, shapes and numeric constraints
as policy loads. Invalid parameters fail before file creation or a success digest;
valid artifacts retain their existing bytes. See the
[policy-save audit](research-notes/sequential-control-2026-09-17/policy-save-admission-audit.md).

Training validates positive integer budgets, seeds, horizons and explicit Q-learning
mode before model initialization. NumPy integers normalize before seed-offset and
batch arithmetic. See the
[training-admission audit](research-notes/sequential-control-2026-09-17/training-admission-audit.md).

Training reports include versioned counts of completed and budget-truncated episodes.
Terminal losses are recorded even on the final training sample; truncated episodes
do not receive fabricated liquidation returns. Legacy reports retain their original
coverage. See the [episode-accounting audit](research-notes/sequential-control-2026-09-17/episode-accounting-v2-audit.md).

The offline runner aborts on terminal-ledger or return-path write failures before
publishing its final summary/index. It preserves partial files for investigation;
those files are incomplete evidence. Computational failures retain their failed-trial
records. See the [publication-boundary audit](research-notes/sequential-control-2026-09-17/publication-boundary-audit.md).

Evidence export rejects duplicate JSON keys and non-finite numeric tokens, including
overflowing exponents and values omitted from compact reports. It parses only the
verified snapshots and retains valid legacy report bytes. See the
[JSON-admission audit](research-notes/sequential-control-2026-09-17/evidence-json-admission-audit.md).

Report export requires a new destination outside the source archive. It resolves
source/destination aliases once, rejects archive-contained output and preserves
existing external destinations. See the
[destination-isolation audit](research-notes/sequential-control-2026-09-17/export-destination-audit.md).

Exported resource metadata requires finite nonnegative training durations, agreement
with ledger durations when both are present, positive integer artifact byte counts,
and explicit `bytes` or `kib` RSS units. These checks do not authenticate benchmark
measurements. See the [resource-evidence audit](research-notes/sequential-control-2026-09-17/resource-evidence-audit.md).

Offline baseline actions and forecasts require a recognized rule name and a finite
12-element real observation. Invalid input returns an absent proposal before
computation or random sampling. The replay shield rejects absence without a fill.
See the [baseline-admission audit](research-notes/sequential-control-2026-09-17/baseline-admission-audit.md).

Offline OPE rejects masked arrays before coercion can discard missingness, across
rewards, actions, behavior/target probabilities and Q/V estimates. Failures remain
explicit in the OPE report. See the [OPE mask-admission audit](research-notes/sequential-control-2026-09-17/ope-mask-admission-audit.md).

Offline baselines also validate the fitted parameters used by each rule and reject
non-finite intermediate scores before clipping or selecting an action. Numerical
failure remains an absent proposal. See the [baseline-numerics audit](research-notes/sequential-control-2026-09-17/baseline-numerics-audit.md).

Short OPE replay validates each policy observation and three-value output before
selection or transition on both policy paths. Malformed policy evidence aborts
OPE explicitly. See the [OPE policy-admission audit](research-notes/sequential-control-2026-09-17/ope-policy-admission-audit.md).

Short OPE validates its complete requested window, integer controls, episode budget
and aligned symbol/series coverage before sampling. Admission checks representation
and bounds without scanning future values. See the [OPE window-admission audit](research-notes/sequential-control-2026-09-17/ope-window-admission-audit.md).

Economic reports require stopped replays. Successful completion also requires the
final bar, flat inventory, no pending action, full bar coverage and matching final
equity. Explicit failure reports retain stopped losses. See the [economic-completion audit](research-notes/sequential-control-2026-09-17/economic-completion-audit.md).

Economic metrics also require contiguous finite bar ledgers and per-bar return,
equity, P&L and cost reconciliation. Invalid ledger evidence fails before reporting;
valid stopped losses remain reportable. See the [ledger-admission audit](research-notes/sequential-control-2026-09-17/ledger-admission-audit.md).

Offline neural evaluation rejects non-finite hidden arithmetic before activation,
so saturation cannot hide overflow and produce a directional proposal. Inference
failure remains absent and shielded. See the [network-numerics audit](research-notes/sequential-control-2026-09-17/network-numerics-audit.md).

Offline neural training rejects overflowing clipping norms and invalid Adam updates.
Failed updates preserve all parameters, moments and the update counter. See the
[optimizer-atomicity audit](research-notes/sequential-control-2026-09-17/optimizer-atomicity-audit.md).

The offline screen retains the exact Git-validated registration and source bytes
for parsing and provenance. Replacing files during a run cannot relabel its
manifest or policy artifacts. See the [source-snapshot audit](research-notes/sequential-control-2026-09-17/source-snapshot-audit.md).

## Toolchain

The checked-in versions are authoritative:

- GHC `9.4.8`
- Cabal `3.12.1.0`
- Node `20.19.0`
- fourmolu `0.15.0.0`
- HLint `3.8`

Use `.tool-versions` and `.nvmrc` where possible.

CI and the hosted autoloop install the checksum-verified HLint 3.8 release bundle directly, preserving its data files and avoiding an additional distro GHC installation. Linter and formatter downloads use bounded timeouts and retries.

## Quick start

Install the pinned toolchain, then from the repository root:

```bash
cp .env.example .env

cd haskell
cabal update
cabal build
cabal run trader-hs -- --version
cabal run trader-hs -- --data ../data/sample_prices.csv --price-column close
```

Install and build the web UI:

```bash
npm --workspaces=false --prefix haskell/web ci
npm --workspaces=false --prefix haskell/web run build
```

For local API and UI development, start PostgreSQL first. Serve mode requires ops persistence:

```bash
bash haskell/scripts/start_api_bg.sh
bash haskell/scripts/start_ui_bg.sh
```

Defaults are API `http://127.0.0.1:8080` and UI `http://127.0.0.1:5174`. Logs default to `/tmp/trader-api.log` and `/tmp/trader-ui.log`.

## Verification

Use the repo-root wrappers; these are also the CI contract:

```bash
bash scripts/verify.sh haskell
bash scripts/verify.sh web
bash scripts/verify.sh automation
bash scripts/verify.sh full
```

Equivalent npm commands are `npm run verify:haskell`, `npm run verify:web`, `npm run verify:automation`, and `npm run verify`.

The automation gate validates Fly TOML, both Hetzner Compose roles, formal source pins and module inventory, formal-spec coverage, the canonical risk register, and root automation regressions. Formal feature contracts live in `formal/specifications.json`; canonical risk IDs and lifecycle state live in `formal/risk-register.json`; the verification model is explained in `docs/formal-specifications.md`.

The source preflight also runs before solver imports in the formal/full gate.
Run `python3 scripts/check-formal-source-lock.py` to inspect source hashes and
the complete Haskell application inventory without installing Z3. It exits
nonzero on drift, missing pins, invalid metadata or symlinked sources. Refreshing
an enclosing/global hash does not excuse stale reviewed source/support bindings.
Hash updates require reviewing the affected implementation and registered control
bodies; matching hashes alone do not certify correctness. Run checks against
a stable checkout. This preflight is not a Git revision attestation or a proof
of runtime behavior.

The formal GitHub Actions job uses Ubuntu 24.04 because the reviewed Python 3.13.3 build is unavailable on Ubuntu 26.04. The Haskell job uses the same established image for its GHC 9.4.8 compiler/linker environment. Keep these runner pins aligned with the reviewed toolchains when updating CI.

## Alternative data

The research pipeline can ingest non-exchange CSV, JSON, and RSS feeds for macro data, policy releases, news, company fundamentals and filings, on-chain activity, stablecoins, institutional/custody flows, miner and validator activity, developer activity, governance and token supply, search/web attention, social activity, prediction markets, real-world operations, security incidents, CFTC positioning, options volatility, and archival microstructure. The checked-in [source configuration](scripts/research/alternative-data.example.json) contains a disabled example for every family; enable only feeds whose timestamps, licenses, and credentials you have verified.

Each cached observation records the underlying event time separately from the time it became available. Sources with provider release or vintage evidence must name it with `availableTimeField`; if a changed payload reuses the same explicit availability timestamp and revision, collection fails closed and preserves the original row until the provider supplies distinct release timing or revision identity. Sources without an explicit availability field become available only when the collector first sees them, and a later changed value is recorded as a new first-seen release instead of being backdated to the historical event. Unchanged re-fetches preserve the original first-seen timestamp. The panel builder uses only availability timestamps, applies publication lags and maximum ages, causally normalizes each metric before combining metrics, and emits coverage alongside every family. Stateful readings are carried forward only until their configured age limit; event/flow readings reset between bars.

Use `aggregation=last` for state, or `sum`, `mean`, and `count` for observations that belong only to their publication bar. `transform` supports `zscore`, `delta`, `pct_change`, and `raw`; `raw` should be reserved for an already bounded/standardized signal. `polarity=-1` makes adverse readings consistently negative, while `minHistory` and `maxAgeSeconds` control causal warm-up and staleness.

Empty `mean` buckets remain missing through normalization and emit a neutral family value instead of manufacturing a zero-valued observation.

After configuring sources, collect them and build a feature panel against the exact price-bar grid:

```bash
python3 scripts/research/alternative_data.py collect \
  --config scripts/research/alternative-data.example.json

python3 scripts/research/alternative_data.py panel \
  --cache data/research/alternative-observations.csv \
  --bars data/research/BTCUSDT_1h.csv \
  --symbol BTCUSDT \
  --output data/research/BTCUSDT_1h-alternative.csv \
  --manifest data/research/BTCUSDT_1h-alternative.json

python3 scripts/research/alternative_data.py verify-panel \
  --manifest data/research/BTCUSDT_1h-alternative.json
```

`run` combines collection and panel construction. A provider failure is isolated and reported as degraded; successful sources are still cached atomically, while the command returns non-zero unless `--allow-partial` is explicit. A panel manifest records the ordered `external_feature_panel_v2` schema, `feature_availability_v2` coverage semantics, and SHA-256 hashes of the exact cache, bar grid, and panel. `verify-panel` checks those hashes; recomputes the eligible observation and metric populations; rejects incompatible columns, unordered timestamps, scope drift, non-finite values, out-of-range coverage, or a non-zero feature with zero coverage; and deterministically reconstructs the panel for byte comparison. Relocated artifacts may be supplied explicitly with `--cache`, `--bars`, and `--panel`; their bytes must still match the recorded hashes. After that verification, a pure opt-in Haskell decoder can enforce the same 40-column order and retain each family value plus fractional coverage, so an observed zero is distinct from unavailable zero. The decoder does not itself verify manifest hashes and is not connected to existing feature construction or trading orchestration. Because this panel version does not retain each selected source event/availability timestamp, it cannot feed the timestamp-preserving model adapter without a later explicit panel schema. Generated family headers—including `microstructure`, `options_vol`, and `onchain`—remain accepted directly by the legacy Haskell CSV loader. Secrets referenced by `queryFromEnv` or `headersFromEnv` are read only from the environment and are never stored or printed.

Attach one or more generated panels to Haskell research, backtests, or bot predictors with `--external-data --external-data-csv PATH`, or set:

```dotenv
TRADER_EXTERNAL_DATA=true
TRADER_EXTERNAL_DATA_CSVS=data/research/BTCUSDT_1h-alternative.csv
```

In source configuration, `entity`/`entityField` identifies the target trading asset, not an internal provider record ID; an empty entity is global. Panel construction requires either `--symbol` (which includes that full/base asset plus global observations) or an explicit `--global`; generated symbol rows apply only to that full or base asset. When the Haskell backtest target symbol is unresolved, symbol-scoped rows are ignored and only global observations are admitted. Blank, malformed, `NaN`, and infinite cells are rejected fail closed, and a feature family is neutral-filled only after at least one finite causally available observation overlaps the requested bar grid, so future-only or cross-asset rows cannot synthesize all-zero exogenous features. Enabling alternative data changes the predictor feature dimension, so models must be retrained and validated through walk-forward/holdout tests. Collection alone does not authorize a signal for live trading, and missing data stays neutral rather than being interpreted as a bullish or bearish observation. Some fitted Haskell feature rows currently represent an unavailable optional channel with the same numeric zero as an observed zero. The additive `feature_availability_v2` contract preserves event time, availability time, ordered field identity, required/optional status, and an explicit observed mask; its external-family bundle also retains the selected timestamps and masks through revision-safe alignment, while the old bundle remains an unchanged dense compatibility projection. The opt-in `external_family_model_features_v2` adapter maps that timestamp-preserving bundle into the legacy 38-value level/delta order plus 38 availability masks; the opt-in `binance_derivatives_model_features_v2` adapter similarly maps verified, contiguous derivatives rows into the legacy five-value order plus five masks. The separate opt-in `coinbase_cross_exchange_model_features_v2` contract reproduces the legacy five basis, z-score, and return-spread formulas on complete inputs while retaining five masks and causal witnesses; it requires exact same-bar evidence and never forward-fills missing Coinbase buckets. The opt-in `complete_ohlcv_feature_inputs_v2` boundary takes the stricter complete-case policy for core market bars: all OHLCV fields and first-seen timing are required, and only a valid exact-grid bundle may project into the unchanged legacy price formulas. Its projection strips unrelated optional channels. The separate `point_in_time_liquidity_universe_v2` contract selects only from one coherent quote-scoped snapshot that was first seen by the decision, is within its event-age limit, and carries explicit contemporaneous eligibility; revisions become usable only from their own availability time, ties are deterministic, and raw volume weights normalize without overflow. The dedicated `binance_usdm_market_context_panel_v2` decoder binds a prospective derived population and its optional exact-bar peer cells to a frozen source-manifest digest, exact population count and ordinals, rolling-volume window timestamps, and first-seen clocks, then projects only through that canonical selector. Digest syntax is not proof of raw response bytes or completeness, so the referenced manifest must be independently verified before research admission. The isolated `point_in_time_market_context_factor_v2` adapter consumes one such selection per bar, excludes the target, renormalizes the requested ranked peer weights, and exposes the raw volume-weighted peer return with a causal timestamp and explicit availability mask. It matches the peer-basket portion of the legacy raw weighted-return formula on complete evidence, without its optional same-asset Coinbase augmentation; the legacy fitted intercept, beta, residual, and derived context features are not silently recreated without fold-local fitting provenance. All v2 boundaries remain unimported by legacy features, predictors, artifacts, bots, or execution paths. Current historical OHLCV and Coinbase candle paths do not prove original per-bar first-seen/publication times, and the legacy universe CSV has no separate availability/completeness witness, so they cannot be projected into these boundaries by inventing those facts. Remaining source adapters, feature builders, panels, and artifacts stay on their legacy or incomplete schema, so `FEATURE-MISSINGNESS-001` remains open and blocks promotion of an affected learned candidate until every required source policy and an explicit artifact migration are validated.

Prospective USDⓈ-M market-context evidence has a separate offline trust boundary. `python3 scripts/research/market_context_source.py verify --manifest <frozen-bundle>/source-manifest.json --panel-output <output>/market-context.csv --receipt-output <output>/verification-receipt.json` hashes and strictly decodes every registered public response, reconstructs the contemporaneous eligible population and exact close-to-close peer returns, and emits the deterministic `binance_usdm_market_context_panel_v2` panel plus a non-authorizing receipt. The command accepts no network or credential input. It is not a collector, and success does not authorize research use, model fitting, holdout access, orders, promotion, deployment, or live trading.

For a collector-produced bundle, use the stronger wrapper: `python3 scripts/research/verify_market_context_bundle.py verify --status <frozen-bundle>/collection-status.json --panel-output <output>/market-context.csv --receipt-output <output>/bundle-receipt.json`. It accepts only the exact `complete_unverified` success status with a published manifest and zero downstream authority, binds the status and manifest bytes to the historical collector, source-verifier, and source-license blobs at the recorded Git commit, requires the executing bundle and source verifiers to be those exact committed versions, then delegates raw-response reconstruction to the source verifier. `collecting`, `partial_failure`, `cleanup_pending`, `cleanup_failure`, version drift, malformed, changed, or authorizing evidence fails closed. Its deterministic receipt is integrity evidence only and explicitly grants no research admission, experiment, holdout, model, promotion, deployment, order, or live authority.

Replay a saved bundle receipt against the exact frozen external archive with `python3 scripts/research/verify_market_context_receipt.py --receipt <saved-bundle-receipt.json> --archive <frozen-bundle>`. Replay is offline and read-only. It requires the executing bundle-verifier bytes to equal the version stored at the collection commit, permits exactly the status, manifest, and registered raw files in the archive, hashes the complete inventory before and after verification, reconstructs the panel, and compares the full receipt with type-sensitive JSON semantics. A valid replay is still not research admission and carries the same explicit zero-authority boundary.

The separate prospective collector is `python3 scripts/research/collect_market_context.py collect --output-dir <new-bundle-dir> --interval <1h|4h|8h> --bar-open-time <aligned-epoch-ms>`. It is restricted to fixed public Binance GET endpoints, refuses redirects and existing output directories, binds its loaded collector/verifier/source-license bytes to one captured Git commit and revalidates that exact binding before publication, applies bounded response sizes, an end-to-end transport deadline, per-eligible-member ticker freshness, and conservative request-weight limits, durably flushes and rechecks the causal window at atomic publication, and publishes only a `complete_unverified` source bundle. Recovery durably replaces any possibly visible success status with an indeterminate `cleanup_pending` sentinel before removing the manifest; only confirmed removal may advance to `partial_failure`, while a failed removal advances to `cleanup_failure` when that status can be written. An interrupted or unconfirmed cleanup remains explicitly indeterminate and requires manual review. Run the offline verifier separately. Do not start the registered missingness-aware candidate's collection before 2027-01-21, and do not treat collection or verification as experiment, holdout, model, order, deployment, or live authority.

## Predictor identity and 2026 evidence review

The legacy `tcn`, `patch_tst`, and `transformer` predictor codes are compatibility identifiers for lightweight deterministic proxies, not faithful neural architectures. Their actual versioned implementation identities are `dilated_lag_ridge_v1`, `patch_summary_ridge_v1`, and `similarity_attention_v1`; those accurate names are accepted as aliases while serialization continues to emit the legacy codes. A faithful future architecture must use a new semantic model identifier and artifact compatibility version, so saved configurations never change meaning silently.

The 2026-09-04 [market-prediction review](research-notes/market-prediction-2026-09-04/literature-review.md) maps 50 primary works, audits every current model family, records the [paper-to-code gaps](research-notes/market-prediction-2026-09-04/paper-to-repository-gap-matrix.md), and freezes three future-data registrations. Its decision is **no candidate passed**: no predictor, champion, combo, deployment mode, or live authorization changed. The existing historical holdout remains unopened, and the prospective funding-carry path remains metadata-only until its registered 2027 evaluation time.

The offline sequential OPE helper rejects empty or malformed trajectories, invalid discounts or action indices, nonzero terminal bootstraps, and non-finite weight/estimate arithmetic. It never clips importance weights to rescue an estimate. The [draft audit](research-notes/sequential-control-2026-09-17/audit-followup.md) records the reproduced defects, deterministic estimator checks and unchanged negative evidence.

Offline sequential research captures both development CSVs once, verifies both hashes before parsing, and parses those exact byte snapshots. Manifests and policy artifacts retain the admitted hashes even if the input files are later replaced. Unregistered replacement bytes fail admission on a subsequent invocation. See the [input-admission audit](research-notes/sequential-control-2026-09-17/input-snapshot-audit.md).

The compact evidence exporter also parses verified snapshots of the archive index and report inputs, retaining the admitted index hash if archive paths change. Large return paths and policy artifacts remain stream-verified. See the [export audit](research-notes/sequential-control-2026-09-17/export-snapshot-audit.md) for replacement tests and byte-identical reproduction of all seven reports.

Before writing reports, it reconciles the supplied trial roster, terminal events, training/replay results, OPE coverage and descriptive summaries. A matching archive hash cannot excuse missing failed paths, duplicate trials, conflicting seed metadata or invented aggregate results. See the [registry audit](research-notes/sequential-control-2026-09-17/registry-reconciliation-audit.md) for the exact checks and their limits.

The exporter also rejects contradictory failure reasons and summary promotion, holdout or statistical claims outside the v1 contaminated-development contract before creating reports.

All compact reports are prepared before the output directory is created and written as UTF-8 bytes with LF terminators; invalid memory metadata, malformed report fields and serialization failures leave no partial report. Filesystem write errors still require operator cleanup.

New runner exception records include the exception class, ensuring empty error messages still produce reportable failures. Training reasons must agree with terminal events. OPE coverage requires a valid v1 outcome payload, not an ID-only placeholder; schema validity does not establish estimator reliability. Conflicting older failure records require investigation; existing evidence archives are never rewritten automatically.

The preregistered [adopted-champion screen](research-notes/adopted-champion-screen-2026-10-09/report.md) (`scripts/research/champion_screen.py`) replays the live fleet's frozen UNI/SUI/ETC combos through the live adoption path on post-creation data. Its 2026-10-09 retrospective phase **rejected all three**: zero round trips in 6.5 months, because their stored open thresholds (0.49%, 38.6%, 91.8% per bar) exceed every forecast. AVAX and ADA stay unevaluated under the holdout and carry rules. A one-shot prospective phase is readable from 2027-01-21. Nothing was promoted, resized or authorized.

The proposed liquidation amendment records the first zero-equity bar as a 100% loss and subsequent zero-equity bars in that chunk as zero returns. The registered prospective phase still requires explicit approval of the amended runner and its source pins.

## CLI and API

List the complete CLI surface with:

```bash
cd haskell
cabal run trader-hs -- --help
cabal run optimize-equity -- --help
```

`optimize-equity --wf-sharpe-trials-haircut SCALE` (default `0`, disabled) applies a multiple-testing haircut to the walk-forward Sharpe gate: each trial's mean Sharpe is reduced by `SCALE × √(2 ln trials) × sharpeStd/√folds` before the `--min-wf-sharpe-mean` comparison, so promoting the best of N candidates does not reward a lucky draw. The background optimizer reads the same value from `TRADER_OPTIMIZER_WF_SHARPE_TRIALS_HAIRCUT`. Production research deployments (the Hetzner research overlay `deploy/hetzner/trader.research.env.managed` and `fly.research.toml`) and `.env.example` set it to `1.0` since 2026-11-08; the trading box leaves it unset, so the code default applies there. `--wf-sharpe-trials-prior N` (default `0`) adds trials already spent on the same symbol and interval to that count; the auto-optimizer passes its running per-symbol total, kept under the optimizer temp directory, so a sequence of small batches is haircut as one search. `--p-intrabar-take-profit-first` defaults to `0`, and at `0` every trial runs stop-first, whatever rule its parents had. At `0` the prior pool (`--prior-json`; the background optimizer reads the leaderboard unless `TRADER_OPTIMIZER_PRIOR_JSON` names another file) also leaves out rows whose `params.intrabarFill` is take-profit-first. Their scores rest on fills no trial of the run simulates, so they no longer guide the empirical priors, the prior seeds or the surrogate. A row without `intrabarFill` counts as stop-first, as it does for adoption, and a positive probability keeps every row. A combo backtested with take-profit-first intrabar fills is capped at the `candidate` tier with the reason `intrabar-take-profit-first`. `merge-top-combos` skips records whose `eligible` field is `false`.

Serve mode requires `TRADER_DB_URL` or `DATABASE_URL`. The local wrapper supplies the conventional local PostgreSQL URL when possible.

Startup applies schema migration 6 to backfill PostgreSQL-maintained `params_json_md5` and `metrics_json_md5` columns on `combos`. Fingerprint reads use those stored digests instead of hashing every JSON payload again. Payload edits, inserts, deletes and transaction rollbacks retain the existing fingerprint behavior; bookkeeping updates retain the same ETag. The migration performs a table rewrite under a database lock, so allow for that one-time startup work when upgrading an existing database.

Leaderboard normalization and full response builds compute each strategy's ranking key once per sort. Equal-key rows keep their prior stable ordering, and ranking still uses the same validation, quarantine and performance evidence.

Before database backfill, leaderboard responses check the minimum persisted row count using the same sanitization rules and stop once enough rows survive. This avoids ranking and annotating the entire payload just to check its size. Responses below the floor and history recovery keep the existing backfill behavior; final response ranking and admission checks still run normally.

Leaderboard builds and replica reconciliation share one gate. Actual gate users emit JSON records to stderr with `event: "top_combos_build_gate"`, fixed `origin` labels (`response` or `sync`), a process-local `attemptId`, UTC `atMs`, and `phase` (`waiting`, `acquired`, `finished`). Matching attempts expose monotonic `waitMs` and `heldMs` in milliseconds. `heldMs` measures the protected operation, including its replica I/O or response handling, rather than only JSON construction. Cache hits and conditional `304` replies that bypass the gate do not emit these records; skipped sync passes do not either. Use the timestamps and attempt IDs to correlate slow clients with actual reconciliation activity, including clients that time out before receiving headers.

The `finished` event is emitted after releasing the gate, including when the operation fails or is cancelled; it does not assert success. Completion cleanup is installed before the first observer runs, including cancellation during the initial waiting record. A null `heldMs` means a complete occupancy measurement was not observed (for example, a cancelled waiter). Synchronous log-write failures do not prevent the protected action, and cancellation still propagates. These records contain timing and fixed labels rather than credentials, tenant identifiers, replica locations, payloads or exception messages.

Leaderboard sync emits `top_combos_sync_phase` JSON records for database, S3 and state-sync reads, planning, database persistence and remote persistence. Each record carries the same `attemptId` as its `top_combos_build_gate` events, a fixed phase/state, UTC `atMs`, and monotonic `elapsedMs` on completion. Match phases to that gate attempt to locate occupancy without logging payloads, credentials, replica locations or exception text. A finished event records lifetime, including cancellation or failure, rather than successful persistence. Phase times follow the existing IO/evaluation boundaries: deferred payload work can fall into a later phase, and the planning phase includes local reading, locking, merging, comparison and any local write. Unconfigured reads and empty remote-target calls can complete without storage IO. Skipped sync passes emit no phase records. Missing finished events remain incomplete evidence; this tracing does not establish a startup or fleet-capacity bound. Database sync reads additionally emit `top_combos_db_read` records with the same gate `attemptId`, a fixed `stage` (`connection-wait` or `query`), numeric `queryAttempt`, UTC `atMs` and monotonic `elapsedMs`. Connection wait ends at the first provider callback; each query invocation is timed separately, including any existing reconnect retry. Query duration includes database execution, transfer and row conversion, but does not force deferred payload processing. These records do not change connection serialization, retry behavior, ranking or admission, and completion is lifetime rather than query success.

Automatic portfolio graduation emits `portfolio_graduation_query` JSON records for the shared connection holder interval and its baseline, daily, order, status-coverage and latest-status queries. Correlate UTC `atMs` and internal `attemptId` with leaderboard sync traces to test whether this holder overlaps a connection wait. Each record has a fixed phase/state and monotonic completion `elapsedMs`; query times are nested within the connection interval and must not be added to it. Completion includes failure or cancellation and does not certify query success. Records omit SQL, tenant IDs, UUIDs, credentials, payloads and exception text. Query order, shared connection serialization, retry behavior, graduation criteria and the review window are unchanged. These observations do not identify other connection holders or establish a fleet-capacity bound.


Set `TRADER_TEST_DB_URL` to a disposable PostgreSQL database when running `bash scripts/verify.sh haskell` or `full` to include the migration integration tests. They create and remove a random schema and check fresh installation, backfill, exact legacy fingerprints, every fingerprinted payload column, bookkeeping, another writer's commit/rollback, and generated-column write protection. CI supplies PostgreSQL 16; without that variable, local output explicitly reports the integration test as skipped.

Replica reconciliation can settle when its only remaining diagnostic is an unavailable retained UUID: rereading unchanged replicas cannot recover that record. The missing-pin warning remains recorded, while storage failures and pending repairs keep retrying. Skipping still requires complete, unchanged fingerprints; a changed replica or a configured state-sync peer forces another pass. Retention, tombstones, and worker admission rules still apply to every pass.

Database-backed operations serialize access to their shared PostgreSQL connection and automatically replace it after libpq connection failures, including a connection left busy by an interrupted command. Leaderboard fingerprint reads use a separate connection rather than queueing on the connection used for full replica reads and operation writes. A dedicated gate permits at most one additional fingerprint connection per API process, and each connection closes after its read. The digest is still queried freshly on every request; query failures withhold the ETag rather than reusing an older fingerprint.

With `TRADER_TEST_DB_URL` set, Haskell smoke checks also run a black-box fingerprint regression using Node and `psql`. It creates and removes a temporary schema, disables workers, and uses a loopback S3 fixture. The test checks conditional reads during a held replica query, the extra-connection bound, cleanup and recovery after query failures, and commit/rollback invalidation. Connection options must permit the test's temporary search path and application name.

`--trade-log FILE` remains backward compatible with schema-1.1 backtest closed-trade rows. Applied live OPEN/CLOSE event rows use schema 1.2 and add `closeReason`/`close_reason` plus identical `riskState`/`risk_state` objects containing the exact pre-execution drawdown, daily loss, weekly loss, and configured-expectancy evidence supplied to the canonical halt decision, their equity references, and distinct market-event/processing timestamps. Missing expectancy stays `null`; non-finite or out-of-domain risk evidence is serialized as `null` and marked by `finite=false` or `valid=false`, and must be treated as unavailable, never as a bullish, bearish, or neutral zero. Live event rows retain their legacy zero-quantity/P&L compatibility fields and therefore are not substitutes for fill, round-trip P&L, or fee evidence. The complete versioned contract is in [`artifacts/cio/trade-log-schema-contract-2026-05-24.md`](artifacts/cio/trade-log-schema-contract-2026-05-24.md).

`--adopt-combo-file FILE --adopt-combo-uuid UUID` (CLI backtest only, both required) loads one combo from a top-combos export and applies it exactly as live bot adoption does (venue cost floors, `--adoption-max-position-size-cap`) before running the normal backtest on `--data`/`--binance-symbol` input. It cannot be combined with `--serve` or `--trade-only`; JSON output is unchanged.

`--backtest-signal-delay-bars N` (default `0`, backtest only) is a stale-signal stress. The decision at bar `t` uses the predicted return (rescaled to bar `t`'s price) and gate metadata from bar `t-N`; fills, stops and costs stay on bar `t`, and the first `N` bars cannot open positions. It cannot be combined with `--sweep-threshold` or `--optimize-operations`, because tuning would still read undelayed signals; both stress flags are also rejected with the maintenance modes `--ops-backfill-commits` and `--top-combos-backfill-close-timing`. `--backtest-cost-multiplier X` (default `1`, backtest only) multiplies fee, slippage, spread, impact and funding after any combo adoption. Neither stress, nor `--adopt-combo-file`, can be combined with `--serve`, `--trade-only`, `--binance-trade` or `--binance-live`.

Important operational endpoints:

- `GET /health` — process liveness and build commit
- `GET /ready` — readiness; returns HTTP 503 while draining, during each live inventory scan, or until every returned nonzero position has a running, trade-enabled local runtime with the matching side. Starting/flat/wrong-side runtimes, invalid amounts and unsupported hedge positions cannot certify readiness. Start acknowledgment alone cannot restore it; the next successful complete scan must do so. This is a snapshot health signal, not continuous proof of persistent ownership. See the [readiness contract](formal/research/inventory-readiness-contract.md).
- `GET /admin/health` — authenticated job and queue detail
- `GET /metrics` — runtime metrics in Prometheus text format, including GHC heap gauges (`trader_ghc_live_bytes`, `trader_ghc_mem_in_use_bytes`, their peaks, allocation and GC counters); present when the server runs with `+RTS -T`, as the Hetzner compose service does
- `POST /signal`, `/backtest`, `/trade` — synchronous work (`/trade` and `/trade/async` return 409 while a live bot owns the same account and symbol; stop the bot first or use close-position)
- `/signal/async`, `/backtest/async`, `/trade/async` — persisted asynchronous work
- `POST /binance/keys` — key status and a Binance `order/test` probe. When the probe cannot size the test order from `orderQuoteFraction` it reports the cause with numbers: the available quote balance for the supplied keys is zero, the fraction is not positive, or the fraction (and `maxOrderQuote`, if it capped) sizes the order at zero; set `orderQuantity`/`orderQuote` or a positive fraction, or use keys for the funded account. The generic `Provide orderQuantity or orderQuote, or set orderQuoteFraction.` remains only when none of the three is set.
- `POST /binance/trades` — account-trade history; explicit futures ranges are split into Binance-compliant seven-day requests (at most 189 days per symbol and 160 Binance requests per query)
- `POST /binance/revenue` — futures income, execution, and cost reconciliation (signed Binance credentials required)
- `POST /binance/listenKey` and `GET /binance/listenKey/stream` — start and relay a tenant-scoped Binance user-data stream
- `/bot/start`, `/bot/status`, `/bot/stop` — live-bot lifecycle

Shutdown cleanup uses monotonic nanoseconds and overflow-safe integer budgets. A failed or expired step produces an `incomplete cleanup` summary; `all cleanup steps acknowledged` means the bounded actions returned successfully, not that cancellation forcibly terminated every child thread. The final PostgreSQL close retains its reserved budget. See the [shutdown contract](formal/research/shutdown-deadline-contract.md) for assumptions and unresolved lifecycle races.

Supervised-worker shutdown closes its registry permanently, retains unfinished workers after a timeout, and acknowledges completion only after callback finalizers finish. Retrying shares cancellation and completion state; starting a worker in a closed registry returns `Nothing`. Registry closure occurs when stop acquires its lock, separately from HTTP draining. See the [worker contract](formal/research/worker-registry-contract.md) for verified bounds and remaining concurrency assumptions.

Async jobs release reserved queue capacity when preparation fails or is interrupted, and their callbacks start only after the thread is published in the job store. Failed publication aborts the callback and releases its reservation. Queue limits, job IDs and API response formats are unchanged. Durable recovery and HTTP drain coordination remain separate limitations; see the [async admission contract](formal/research/async-job-admission-contract.md).



On SIGTERM or SIGINT, serve mode marks readiness as draining, rejects new compute/order/bot-start work, persists `server.stop` and bot snapshots, stops workers and jobs, closes PostgreSQL, and observes `TRADER_API_SHUTDOWN_TIMEOUT_SEC` (default `20`). Hetzner is the sole live executor; Fly is checked in as a read-only standby and cannot claim positions or place orders. The live profile persists bot state and LSTM weights under `/var/lib/trader`, reuses compatible saved models, and runs five explicitly reviewed relaxed candidates for AVAX, UNI, SUI, ETC, and ADA under independent `shadow` selection. Each adopted strategy is capped at 1%, bounding the five-worker configuration to 5% aggregate configured exposure; an inherited minimum-size floor above 1% is reduced to the adopted maximum so it cannot make the worker structurally unable to enter. `TRADER_BOT_PROTECTION_ORDERS=true` places and manages exchange-native stop-loss/take-profit orders whenever the selected strategy defines those exits. The pinned fleet sets `TRADER_BOT_ONLINE_OPTIMIZER_ENABLED=false`, preventing per-bot re-optimization from replacing a reviewed UUID and triggering the pinning controller to restart it. After 10 complete UTC live-evidence days, the server automatically reviews fleet net return, drawdown, order-submission reliability, status health, and strict selector admission; it atomically graduates to effective `enforce` mode and stops using the UUID target allowlist only when every gate passes. Any missing or failing evidence retains the existing shadow safeguards. Flat workers rotate when the selected combo changes, while workers managing an open position retain its origin combo until flat. On replacement startup, `/ready` stays at HTTP 503 with `status=recovering_positions` until exchange inventory has been inspected and every returned nonzero position has a running, trade-enabled local runtime with the matching side. Inventory errors fail closed; adoption bypasses portfolio, per-cycle start, backoff, and new-entry circuit caps and precedes new flat-symbol exposure. Backoff filtering happens before start throttling, so one invalid or cooling-down target cannot pin every later bot. Position-owner upserts explicitly target the partial `positions.bot_id` index, making adoption visible immediately to the Positions UI instead of leaving a live runtime labeled orphaned. Bot status remains independent of slower position/database enrichment; until the first successful status response, the Overview displays activity as unknown rather than asserting that the fleet is stopped, and a later timeout preserves the last observed fleet.

The web client runtime-validates the safety envelope returned by `/bot/start`, `/bot/status`, and `/bot/stop` before updating bot state. Malformed successful responses become explicit errors and are not retried as mutations. When `TRADER_BOT_PROTECTION_ORDERS=true`, the deployment policy also forces protection management on API-started workers even if the caller omits `botProtectionOrders`.

`/bot/status` skips decoding the leaderboard when the saved portfolio selection is absent, expired or for another rollout mode, and reports `selectionValid: false`. Current selections still receive full evidence validation against the local leaderboard, with expiry checked again after the read.

`POST /binance/listenKey` returns the tenant key that owns the newly created stream. The web client uses that authoritative value for the immediate SSE request, avoiding a startup race while the browser is still deriving the same tenant identity from inline credentials.

## Revenue accounting and Strategy Assurance

The Binance account page includes an exchange-reconciled futures revenue ledger. It treats Binance income history as the accounting authority, separates realized P&L, funding, signed commissions, rebates, and other operating income, excludes transfers and bonuses from net revenue, and uses account trades only for maker/taker execution metrics. Current unrealized P&L is opt-in. A settlement asset and infrastructure cost can be supplied for an explicit net-revenue view.

The API defaults to the latest seven days and accepts ranges up to 90 days. A response that reaches either 1,000-record request limit is marked as potentially truncated so callers can shorten the period instead of mistaking a partial response for complete accounting.

```bash
curl -sS http://127.0.0.1:8080/binance/revenue \
  -H 'Content-Type: application/json' \
  -d '{"market":"futures","asset":"USDT","infrastructureCost":25}'
```

Keep signed Binance credentials in `BINANCE_API_KEY` and `BINANCE_API_SECRET`; the request body does not need to carry them when the API process already has them.

This evidence is also the financial baseline for the productized [Strategy Assurance review](docs/strategy-assurance.md): a fixed-scope technical and economic audit for algorithmic-trading deployments, with a one-time review and optional recurring monitoring. The dashboard exports a client-ready Markdown snapshot, versioned evidence JSON, and daily/symbol CSV files; the offer includes reusable [proposal/SOW](docs/strategy-assurance-proposal-template.md), [decision memo](docs/strategy-assurance-report-template.md), [findings ledger](docs/strategy-assurance-findings-template.json), and [pre-live evidence checklist](docs/strategy-assurance-pre-live-checklist.md) templates. A dated, source-backed [prospecting brief](docs/strategy-assurance-prospecting-brief.md) and [local outreach queue](docs/strategy-assurance-prospect-queue.json) rank organization-level partner and community routes without scraping members, sending outreach, or treating public fit as buyer intent.

Prepare a human-review package for at most three exact queue organizations:

```bash
npm run assurance:outreach -- \
  --provider "Provider legal name" \
  --sender "Name, title" \
  --prospect "OctoBot"
```

The command writes initial and single-follow-up drafts, source snapshots, exact message hashes, null outcome fields, and a copy of the checklist under `.tmp/strategy-assurance/outreach/`. It rejects unknown and unacknowledged watchlist prospects and performs no send, submission, community join, affiliation claim, member-data collection, or pipeline transition. Run `npm run assurance:outreach -- --help` for queue, checklist, date, output, and overwrite options.

Track only real acquisition events in the separate local pre-proposal registry:

```bash
npm run assurance:acquisition -- import \
  --campaign .tmp/strategy-assurance/outreach/CAMPAIGN/campaign.json

npm run assurance:acquisition -- advance \
  --id LEAD_ID \
  --status contacted \
  --channel "Official organization contact form" \
  --evidence "Receipt or sent-record reference" \
  --at 2026-08-20

npm run assurance:acquisition -- summary
```

Campaign import validates the source package and its content hashes, is idempotent, and prevents a second campaign for the same organization. Forward transitions require dated evidence; contact and follow-up events require the channel, wait periods are based on the actual contact/follow-up dates, and `proposed` requires a generated `engagement.json` whose client matches the lead organization and whose provider matches the lead provider. Summaries expose exact acquisition conversions, performance by queue source kind, eligible follow-ups and closures, and next actions. The default registry is `.tmp/strategy-assurance/acquisition.json`; this command records events but sends nothing and does not mutate the commercial pipeline. Run `npm run assurance:acquisition -- --help` for the full lifecycle and path options.

Generate a prospect-specific commercial package without sending data or making any network request:

```bash
npm run assurance:kit -- \
  --client "Client legal name" \
  --provider "Provider legal name" \
  --decision-owner "Name, title" \
  --strategy "Strategy name/version" \
  --deployment "Deployment name/region"
```

The command writes a tailored proposal/SOW, evidence request, initial and follow-up outreach copy, pro-forma payment request in Markdown and JSON, and a versioned engagement JSON record under `.tmp/strategy-assurance/`. The payment request is explicitly not a tax invoice or receipt, contains no bank or payment-provider credentials, and records that no external payment action occurred. The generator refuses to replace an existing package unless `--force` is supplied. Run `npm run assurance:kit -- --help` for scope, period, pricing, validity, and output options.

For a qualified acquisition lead, commit the reviewed proposal to both local registries with one recoverable, idempotent handoff:

```bash
npm run assurance:handoff -- commit \
  --lead LEAD_ID \
  --engagement .tmp/strategy-assurance/CLIENT-DATE/engagement.json \
  --evidence "Reviewed proposal sent-record reference" \
  --at 2026-08-21

npm run assurance:handoff -- reconcile --as-of 2026-08-21
```

The handoff validates the complete acquisition and commercial-pipeline states before writing, including client-to-lead ownership and provider identity, imports the engagement first, and then records the proposal link. If the second atomic file write is interrupted, rerunning the identical command completes the link without duplicating either record. Reconciliation reports qualified leads awaiting proposals, missing or inconsistent imports, exact linked review value and net cash, and pipeline engagements that need direct/referral provenance. It performs no proposal generation, sending, signing, payment request, charge, or external action.

Import that engagement record into the local commercial pipeline, then advance it only when the real-world event has occurred:

```bash
npm run assurance:pipeline -- import \
  --engagement .tmp/strategy-assurance/CLIENT-DATE/engagement.json

npm run assurance:pipeline -- advance \
  --id ENGAGEMENT_ID \
  --status accepted \
  --at 2026-08-14

npm run assurance:pipeline -- advance \
  --id ENGAGEMENT_ID \
  --status paid \
  --amount 2500 \
  --at 2026-08-15

npm run assurance:pipeline -- summary
```

Use direct pipeline import for referrals or legacy engagements without an acquisition lead; otherwise prefer `assurance:handoff`. The pipeline records an append-only lifecycle from proposal through acceptance, payment, delivery, and optional monitoring. A `paid` event requires the actual USD cash amount, a `refunded` event requires the actual refund, and a `delivered` event requires actual delivery hours. Its versioned summary separates open and booked contract value from gross cash, refunds, net cash, delivered net cash, delivery hours, realized review revenue per hour, contracted monitoring MRR/ARR, expired proposals, exact funnel conversions, and the next action for every active engagement. Status alone never manufactures collected cash. The default registry is `.tmp/strategy-assurance/pipeline.json`; use `npm run assurance:pipeline -- --help` for alternate paths, event evidence, terminal statuses, and JSON output.

After a standard review reaches `delivered`, generate a monitoring order for the recurring-revenue offer:

```bash
npm run assurance:renewal -- \
  --id ENGAGEMENT_ID \
  --offer-date 2026-08-15 \
  --start 2026-09-01 \
  --months 3
```

The renewal command reads the delivered scope and quoted monitoring price from the local pipeline, then writes a Markdown monitoring order and versioned JSON offer with the exact initial contract value. It refuses non-delivered engagements and implicit overwrites. Generation does not send, sign, invoice, charge, or move the engagement to `monitoring`; record that transition only after real acceptance. Run `npm run assurance:renewal -- --help` for validity, registry, and output options.

Optimizer result filters remain authoritative: a filtered trial is never emitted as an eligible result. Trials rejected only by selected soft performance filters may remain internal search parents when they have final equity and present walk-forward stability evidence within the search cap; the stricter survivor activity and annual-return floors still govern exploitation parent selection. Configuration, risk, data, edge, Kelly, and missing-walk-forward failures remain hard exclusions.

For a small fixed-window public spot dataset, `scripts/fetch-data-pipeline.sh`
now requires an explicit `END_TIME_MS` cutoff; it will not fetch a moving
“latest” window. The standard-library generator admits only exact, contiguous,
completed, finite, OHLC-coherent rows and writes a deterministic schema-1
manifest after the CSV files. The manifest binds request parameters, time
bounds, public source/license metadata, source-row and CSV SHA-256 hashes, the
generator hash, and explicit no-randomness status. Use `EXPECTED_MANIFEST` to
reject upstream drift before replacement and `VERIFY_MANIFEST` for a
network-free integrity check. Production fetches accept only the official
Binance HTTPS endpoint and reject URL credentials; the endpoint override is
retained for the loopback-only regression fixture. See
`docs/audits/backtest-dataset-provenance-2026-09-07.md` for commands and the
legacy-fixture boundary. This utility does not open a holdout or authorize a
model, promotion, deployment, or order.

## Edge research campaign

Run the pre-registered residual-momentum campaign from the repository root:

```bash
python3 scripts/research/run_edge_campaign.py \
  BTCUSDT ETHUSDT SOLUSDT BNBUSDT XRPUSDT \
  DOGEUSDT ADAUSDT AVAXUSDT LINKUSDT LTCUSDT
```

The campaign evaluates exactly 15 causal trials: `24h`, `72h`, and `168h` residual momentum crossed with base, funding/basis, open-interest, taker-flow, and all-feature ablations. Close-derived signals activate one full bar later. Final selection and every nested outer fold use the same expanding inner-OOS Sharpe rule with an exact label-horizon embargo; the stitched OOS path charges direct cross-fold position turnover. Cost and additional-delay stresses keep the base outer-fold selections frozen and must clear block-bootstrap OOS confidence gates. Formal deflated Sharpe and balanced CSCV probability-of-backtest-overfitting diagnostics use complete daily-compounded trial returns and fail closed when evidence is incomplete, sparse, or degenerate.

Generated evidence is written to `.tmp/research/edge-campaign/`, including an immutable code/config/data manifest, panel hash, complete trial ledger, gross/net/turnover/weight paths, aligned return matrices, separate daily DSR and CSCV/PBO matrices, final-selection and inner/outer fold records, nested OOS returns, stressed OOS paths, regime/fold metrics, and promotion-gate results. Cached data is used unless `--refresh` is passed. The final chronological 20% holdout is sealed by default; `--open-final-holdout` evaluates it only after all sample-size, activity, joint finite derivatives-coverage, uncertainty, fold, regime, DSR/PBO, doubled-cost, and additional-delay gates pass. An overlap-aware registry under `.tmp/research/edge-campaign-holdouts/` makes successful or interrupted openings one-shot across output directories for intersecting symbol/time windows, including the final candle's outcome interval; blocked requests do not consume it, and completed entries reference atomically persisted evidence.

Run the independent historical funding-only campaign without opening its final holdout:

```bash
python3 scripts/research/run_historical_funding_campaign.py --acquire
```

Its committed registration at `research-notes/registrations/residual-momentum-funding-only-v1.json` fixes ten survivors, `6,138` eight-hour bars from `2020-09-23T00:00:00Z` through `2026-04-30T16:00:00Z`, a `4,910`-bar development window, and exactly six `24h`/`72h`/`168h` base-versus-funding-only trials. Acquisition uses only bounded, conservatively rate-paced public Binance contract, funding-event, and one-hour mark-price endpoints; successful and throttled response headers reconcile IP-wide usage into the local one-minute budget, a separate five-minute funding-request budget stays below the endpoint quota, and per-artifact progress makes an interrupted download resumable. Every raw artifact, aligned price row, resolved settlement, registration file, and implementation file is hashed before returns are produced. Blank historical funding marks use the containing one-hour mark candle's open, never its future close; every endpoint-returned event in each `(left close, right close]` interval is charged with the position's sign and mark-to-left-close ratio. Missing pages, grid rows, causal marks, duplicate returned events, or funding gaps larger than the registered tolerance fail closed. The endpoint does not publish a reconstructable historical cadence schedule, so the resolution fraction is explicitly scoped to events returned by bounded pagination. Modeled turnover charges absolute target-weight changes, not price-drift rebalancing or terminal liquidation, and can therefore understate executable costs.

Evidence is written to `.tmp/research/historical-funding-campaign-v1/`; the immutable raw snapshot is stored separately under `.tmp/research/historical-funding-snapshot-v1/`, while ordinary campaign CSVs contain development rows only. Nested rolling-origin selection, cost/delay stresses, daily DSR and CSCV/PBO, a Bonferroni-simultaneous paired funding-versus-base test, and a conservative Bonferroni-adjusted probabilistic Sharpe gate account for all `15` earlier plus `6` new trials. The shared overlap-aware registry procedurally keeps the final `1,227` returns unevaluated by the runner. `--open-final-holdout` opens them only after every development gate passes and consumes no registry entry when blocked. Because the source is public history, this is a reproducible process control rather than access control; an operator could independently fetch the same dates. The fixed ex-post survivor universe also does not model delistings, so a passing result would not by itself establish performance for a contemporaneously investable universe.

Run the locked residual-reversal turnover campaign against those exact development inputs:

```sh
python3 scripts/research/run_historical_reversal_campaign.py
```

The registration at `research-notes/registrations/residual-reversal-turnover-v1.json` pins the prior campaign directory, snapshot directory, source manifest and registration hashes, and the exact development-panel and settlement CSV hashes. The runner does not reacquire or realign data. It evaluates six primary residual-reversal trials: `24h`, `72h`, and `168h` horizons crossed with one-bar and three-bar rebalancing at phase zero on a fixed absolute-time grid. Funding remains a realized signed cashflow but cannot filter or rank symbols. Between delayed activations, futures positions remain open, so their effective weights drift with prices and with equity after funding and costs; scheduled turnover is charged from the drifted pretrade weights to the new targets, and only terminal liquidation is uncharged. Only the three-bar trials may become champion; the matching one-bar trials are paired controls.

For each horizon, the paired estimand is the annualized Sharpe of the row-wise net-return spread `r_3bar - r_1bar`, not the difference between the two standalone Sharpes. Promotion requires the selected three-bar trial's three-hypothesis Bonferroni-simultaneous spread-Sharpe lower bound to exceed zero and its mean turnover across all development evaluation rows to be no more than `0.5` of its matched control. Phase-one and phase-two stresses rerun all three three-bar horizons with primary final and outer-fold selections frozen. For each phase, both the frozen outer-fold composite path and the frozen final champion on the same final-selection OOS rows must have block-bootstrap Sharpe confidence lower bounds above zero. The existing sample, activity, funding-resolution, outer-OOS confidence, fold, regime, doubled-cost, and extra-delay gates also remain mandatory. Evidence is written to `.tmp/research/historical-reversal-campaign-v1/`.

This is an adaptive follow-up, not an independent replication or a clean preregistration relative to development: the reversal direction, three-bar execution treatment, phase stresses, and turnover gate were chosen after inspecting the predecessor's complete development result. A prohibited pre-merge implementation smoke then accessed the registered development window before this protocol was committed. It exposed phase-zero portfolio-equity exhaustion for `resrev_24h_rebalance_3bar` over the interval whose left close is `1611907199999` and outcome close is `1611935999999`; phase-zero maximum turnover of about `208.51` and `234.69` for the completed `72h` and `168h` three-bar paths as equity approached zero; and maximum turnover of about `2.4` to `3.24` across the completed phase-one and phase-two three-bar paths. No final-holdout row was accessed. The pre-smoke strategy, trial set, phase choices, thresholds, selection rule, and holdout success rule remain unchanged and are locked before any final-holdout access. Post-smoke work is explicitly limited to conservative fail-closed bankruptcy handling, implementation conformance for the already stated frozen-final phase gate, and accounting corrections: exact state propagation through outer-fold switches, plus a cash-start holdout that uses full causal feature history and charges entry into the frozen target. None can rescue the observed bankrupt path.

Any primary phase-zero development path for which `1 + netReturn <= 0` makes the entire campaign `mechanically_invalid`. The runner emits a structured mechanical rejection without clipping the return, imposing an absorbing post-bankruptcy path, restarting the portfolio, substituting a trial, or tuning parameters. Bankruptcy-free execution of all six primary development paths is mandatory, and a mechanical rejection leaves the final holdout reserved and unopened even if `--open-final-holdout` is supplied. Equity exhaustion on a derived development path instead produces structured `insufficient_evidence` and also leaves the holdout unopened. Exhaustion after an authorized holdout reservation produces a structured failed result and completes the registry lifecycle, so the consumed window cannot be retried. If development did pass, holdout execution would start from cash at its first left close, use the frozen champion target computed from full causal history, charge that entry turnover, and then follow the absolute registered cadence. Nested validation cannot undo either the earlier research-process contamination or the disclosed smoke. All six primary and six horizon-by-phase configurations remain in current-campaign DSR and CSCV/PBO matrices and multiple-testing accounting, so the new-trial count remains `12` and the lifetime count remains `33` if the campaign reaches those analytics.

The fixed one-day bootstrap block may not capture dependence from 21-bar overlapping signals or persistent portfolio state, so its intervals can understate uncertainty. Endpoint solvency also does not establish exchange executability: maintenance margin, intrabar liquidation, leverage/equity buffers, market impact, and absolute turnover limits are not modeled. These are disclosures only; changing the locked block length or adding gates after the development smoke would require a new campaign.

Run the locked risk-controlled rank-hysteresis follow-up without opening its final holdout:

```sh
python3 scripts/research/run_historical_risk_controlled_reversal_campaign.py
```

The registration at `research-notes/registrations/residual-reversal-rank-hysteresis-risk-v1.json` pins the rejected reversal campaign's registration, implementation, manifest, failure, and summary evidence plus the complete upstream funding-data hash chain; it records result-note merge `226292304ba06cbc12212ebbc6e00f3dcdb2bb6f` as lineage metadata, not a data input. This is another adaptive, development-contaminated campaign, but it had no pre-merge development run. It fixes six trials: `24h`, `72h`, and `168h` residual reversal crossed with an exit-rank `1` matched control and exit-rank `3` hysteresis treatment; only treatments are selectable. Every-bar decisions activate one bar later, use stable rank-one entries, flatten both sides when either signed side is unavailable, and reset retained identities to `0.50` gross exposure split `+0.25/-0.25`. Charged turnover costs are `10` bps, the frozen stress uses `20` bps, and every completed path charges both cash entry and terminal liquidation.

All six paths must remain complete and pass fixed endpoint risk rules for equity, drawdown, gross and per-symbol exposure, activation and terminal turnover, and a simultaneous long-down/short-up `25%` diagnostic shock. Shocked equity must retain half of pre-shock equity and cover twice the combined `10%` maintenance plus `1%` liquidation reserve on shocked gross. These checks use close-only endpoints and do not simulate intrabar liquidation, fills, impact, or order-book liquidity. A breach stops as typed `risk_invalid` evidence with modeled immediate close-liquidation turnover and cost, never a forced-cash continuation; a successful path charges actual terminal liquidation and rechecks equity and drawdown. Promotion requires all `2,443` nested OOS rows, at least `50%` active observations, drawdown no greater than `20%`, at least `5/7` positive folds, worst-fold and per-regime losses no greater than `5%`, at least `100` observations per regime, DSR and lifetime-`39` Bonferroni PSR probabilities of at least `0.95`, PBO no greater than `0.20`, and champion mean/per-fold turnover ratios no greater than `0.70`/`0.85`. Nested, `20`-bps cost, one-extra-bar delay, and three-way Bonferroni matched-spread confidence lower bounds must all exceed zero at each circular moving-block length `21`, `42`, and `63` using `10,000` replications and seed `20260715`. Evidence is written to `.tmp/research/historical-risk-controlled-reversal-campaign-v1/`. The same `1,227` final returns stay sealed by registry version `3`; opening requires every development gate plus the explicit flag, reserves the overlapping window before any snapshot read, starts from cash with full causal history, and charges entry and terminal liquidation costs. This campaign's records bind both strict holdout identity and resolved output-directory digests. Only the three named predecessor schemas may omit `panelSha256`; their recorded campaign manifests must recover the panel digest and match campaign, registration, manifest, filename, window, and output provenance before they block overlap or repeat output, so unrelated valid legacy markers do not poison a run. The holdout passes only with no risk breach, positive total return, drawdown no greater than `20%`, and all three block confidence lower bounds above zero.

V1 stopped on its first required path when the `0.50`-gross `resrev_24h_exit1_control` reached `21.1756%` development drawdown against the fixed `20%` limit. The result is `risk_invalid`; the other five paths and statistical gates were not evaluated, and the final `1,227` returns remain unopened. A post-run audit found that v1 alphabetized close columns rather than consuming its registered nonalphabetical stable tie order. A development-only registered-order replay found no exact score ties or target differences through the stop and reproduced the same breach, so the immutable rejection stands, but the original execution is not relabeled bit-for-bit conforming.

Run the separately locked v2 adaptive screening campaign without opening its final holdout:

```sh
python3 scripts/research/run_historical_risk_controlled_reversal_campaign_v2.py
```

The v2 registration at `research-notes/registrations/residual-reversal-rank-hysteresis-risk-v2.json` pins the complete v1 rejection and upstream data lineage. It makes exactly one risk intervention: every base, derived, stress, and eventual holdout path uses fixed `0.25` gross exposure split `+0.125/-0.125`; there is no exposure sweep or volatility-target selection. All six horizons/treatments, the `20%` drawdown rule, other endpoint and shock constraints, selection, confidence, fold, regime, turnover, cost, delay, DSR, PBO, and promotion gates remain unchanged. Attempt accounting advances from `39` prior to `45` lifetime trials. Reusing the same `4,910` development bars is explicitly contaminated adaptive screening, not independent confirmation or evidence of optimal sizing; a failure stops rather than trying another gross setting on those rows.

V2 validates and applies the exact registered symbol order before residual construction. Its version-`3` registry resolves from Git's common directory, so linked worktrees in the same clone share the canonical `.tmp/research/edge-campaign-holdouts/`; malformed Git metadata, explicit noncanonical test injection, or unreconciled linked-worktree JSON markers fail closed, and `TRADER_EDGE_HOLDOUT_REGISTRY` is ignored by production imports. This is still process control within one clone, not data access control across machines. The first official v2 invocation must omit both `--open-final-holdout` and `--development-audit-sha256`; only a complete passing development result, separate audit, and later explicit one-shot invocation could authorize opening.

When every gate passes, that first invocation writes byte-identical `summary.json` and immutable `development-ready-summary.json`, then exclusively writes `development-ready-index.json` over the manifest, ready summary, risk ledger, and every development analysis CSV. The ready index binds the exact all-true gate list, frozen champion, registration, implementation, manifest, artifact paths, and artifact hashes. After separately reviewing that frozen evidence, the later invocation must supply the lowercase SHA-256 of the ready index as an explicit process attestation:

```sh
python3 scripts/research/run_historical_risk_controlled_reversal_campaign_v2.py \
  --open-final-holdout \
  --development-audit-sha256 <sha256-of-development-ready-index.json>
```

The opening invocation validates the receipt without rerunning or rewriting development analysis, rehashes its inputs and implementation, records the audit digest in the irreversible reservation, and only then may read the snapshot. Supplying a digest is process evidence, not proof of human cognition. Every current runner using this shared module defaults to the canonical registry. A separate-Git-directory checkout with linked worktrees fails closed because Git cannot safely identify its clone-wide primary checkout; independent clones and outdated or already-running implementations that still use worktree-local registries are outside the synchronization boundary and must not run during authorization or holdout evaluation.

The next protocol is prospective rather than another repair on the reused residual-reversal history. `research-notes/registrations/cross-sectional-funding-carry-v1.json` fixes one nonselectable daily funding-carry path before `2026-07-17T00:00:00Z`: long the most negative causally settled funding rate and short the most positive only when both sides receive carry, then activate one hour later at `0.25` gross. It uses no residual price signal, basis, premium, OI, taker flow, trend filter, threshold grid, exposure sweep, or rank hysteresis. Actual funding events, drifted positions, `10` bps turnover, cash entry, and terminal liquidation are mandatory; risk, `20` bps cost, and eight-hour-delay stresses are fixed.

This campaign must wait for exactly `4,500` contiguous hourly returns ending at `2027-01-20T13:00:00Z`. Earlier data, every `.tmp/research` predecessor input, and the still-sealed `1,227`-return window are prohibited. Before the cutoff, automation may inspect only acquisition metadata such as hashes, byte counts, boundaries, row counts, and missing-grid locations. It may not calculate returns, ranks, weights, PnL, risk, or performance. After the cutoff, acquisition integrity is frozen in a receipt; a separate digest-authorized invocation must reserve the canonical one-shot registry before parsing any performance value. The fixed path is lifetime attempt `46`, and every risk, fold, regime, dependence-conservative confidence, doubled-cost, delay, DSR, and lifetime-corrected gate is conjunctive.

The public OI, basis, and taker endpoints retain only about 30 days. The collector retrieves a safely bounded version of that retained window in fixed, last-closed-bar chunks and merges it into the append-only cache, but it cannot backfill days that have already expired. Run one locked refresh of the fixed ten-symbol, 1-hour campaign cache with:

```bash
python3 scripts/research/collect_datafeed.py
```

On macOS, install the repo-native hourly LaunchAgent after exporting any optional public values documented in `.env.example`:

```bash
scripts/install-research-datafeed-launchagent.sh install
scripts/install-research-datafeed-launchagent.sh status
# To stop collection without deleting the cache:
scripts/install-research-datafeed-launchagent.sh uninstall
```

The job runs at minute `10` of each hour, does not load exchange credentials, never uses `KeepAlive`, and records bounded per-symbol status under `data/research/.collector/last-run.json` by default. `TRADER_RESEARCH_CACHE` may point to a persistent absolute path, `TRADER_RESEARCH_SYMBOLS` overrides the fixed universe, `TRADER_RESEARCH_COLLECT_MINUTE` changes the minute after the hour, and `TRADER_RESEARCH_MAX_RUN_SECONDS` sets the wall-clock deadline (default `3000`; the installer accepts `60` through `3500`). The atomic plist is the installed configuration source, so later `status`, `restart`, and `uninstall` commands do not require those overrides or another Python executable on `PATH`. The canonical symbol list remains stable, while actual requests rotate deterministically by UTC epoch hour under `utc_epoch_hour_rotation_v1`; status records the exact `requestOrder`, and verification rejects a non-permutation or an order inconsistent with `startedAt`. Legacy schema-3 statuses without either additive request-order field retain their historical fixed-order meaning.

Market sentiment and world news are collected by a second hourly job into `data/research/sentiment-observations.csv`, in the same point-in-time cache schema as the alternative-data pipeline, so `alternative_data.py panel --cache` aligns it to bars:

```bash
python3 scripts/research/collect_sentiment.py            # one run; add --backfill-days 365 once for DVOL and FRED history
scripts/research/install-sentiment-launchagent.sh install
scripts/research/install-sentiment-launchagent.sh status
scripts/research/install-sentiment-launchagent.sh uninstall
```

| Source | What is stored | Available from |
|---|---|---|
| Deribit DVOL | hourly close of the BTC and ETH implied-volatility index | the candle's close |
| Polymarket | yes-probability of the busiest open markets tagged `fed`, `economy` and `geopolitics` | when the collector first saw the value |
| Kalshi | yes-probability of every strike of the two nearest `KXFED` events | when the collector first saw the value |
| GDELT | hourly news tone and coverage share (percent of English-language articles) for crypto, monetary-policy and geopolitical-risk topics | 15 minutes after the hour ends |
| FRED | `DGS10`, `DGS2`, `DTWEXBGS`, `VIXCLS`, `WALCL`, `RRPONTSYD` with every release vintage | the day after the vintage date |

Prediction-market prices are a change log: a row is written when a market's value changes and at least once per UTC day. A FRED vintage that corrects a date older than the newest one already released is not stored, because a panel takes a series' most recently available row as its level. FRED needs a free API key in `TRADER_FRED_API_KEY` (environment or the repo `.env`) and is reported as `skipped` without one; the other four need no key. GDELT hours are built from the four 15-minute Global Knowledge Graph bulk files of the hour (about 5 MB each), matched by theme or URL word; the query API is not used because it throttles unattended callers. An hour is stored only when all four files exist, a run downloads only the hours of the last 24 that are not stored yet, and `--backfill-days` extends that to at most 7 days. `TRADER_SENTIMENT_CACHE` (absolute path), `TRADER_SENTIMENT_COLLECT_MINUTE` (default `25`), `TRADER_SENTIMENT_DERIBIT_CURRENCIES`, `TRADER_SENTIMENT_POLYMARKET_TAGS`, `TRADER_SENTIMENT_KALSHI_SERIES` and `TRADER_SENTIMENT_FRED_SERIES` override the defaults. The four source overrides that are set when the installer runs are written into the LaunchAgent, because launchd does not inherit the installing shell. First-seen times are read after each response arrives, so a run that crosses a bar close cannot date a row before it was fetched. Each run writes `data/research/.collector/sentiment-last-run.json` with a per-source status; one failing source does not stop the others. Nothing in the trading or backtest paths reads this cache: it is input for research panels only, and rows that were not collected in time cannot be recovered for Polymarket, Kalshi or GDELT.

Every cache-mutating entry point shares one writer lock, and panel reads hold it across the complete cross-symbol snapshot; scheduled overlap exits cleanly while direct and campaign work waits instead of racing a read/merge/replace transaction. CSV, status, and plist files use same-filesystem atomic replacement, so interruption cannot expose a partial file. A symbol is `ok` only when the refresh fetched a current closed kline and every derivatives series returned a finite observation inside its fixed family freshness bound. Empty or stale klines and empty, errored, or out-of-bound funding, OI, basis, or taker evidence make the run a nonzero `partial_failure` without starving later symbols. The public client uses conservative process-local request-weight, funding, and futures-stat budgets and reconciles Binance's `X-MBX-USED-WEIGHT-1M` response header. Ordinary source failures remain isolated, but HTTP 418/429 or JSON `-1003` opens a run-level circuit: the affected symbol records sanitized throttle metadata, every later symbol is explicitly skipped without another request, and the run fails. Binance can publish a completed period after its corresponding kline close: an in-bound trailing bucket may remain unavailable, is counted as `trailingUnavailable`, and never becomes an observed value. New point-in-time alignment stops carrying an observation past its freshness bound, while merge precedence retains newer non-null evidence already accumulated from an earlier successful response.

Because those Binance history endpoints do not expose an independent publication or revision timestamp, the collector also keeps `binance_derivatives_first_seen_v2` raw ledgers under `data/research/.observations/`. A fetched row is unavailable before the fetch completed; unchanged refetches preserve that first-seen time, changed values become later revisions, and existing legacy cache cells are never assigned inferred v2 provenance. The bar CSV adds `V2Value`, `V2Observed`, `V2Fresh`, `V2EventTime`, and `V2AvailabilityTime` columns for each of `funding`, `oi`, `basis`, and `taker`; overlap merges preserve that canonical family/field order instead of accepting pandas' alphabetical reordering. Stale or unavailable v2 values are dense zero only with an explicit false freshness mask, while observed zeros keep true observed/fresh masks. Collector status schema 3 fails green status when a fresh v2 tail or raw ledger is malformed, the code commit is unavailable, or the collector, datafeed, shared limiter source, and source-license manifest differ from that commit; it records Python/numpy/pandas versions and binds every accepted bar/ledger file by absolute path, row count, and SHA-256 under `binance_derivatives_collection_artifacts_v3`. A read-only verifier requires a complete-pass status and valid code provenance, then independently checks artifact paths and hashes, raw CSV headers, scopes, rows, grids, v2 coverage, fresh-tail versioning, and causal reconstruction from each ledger. Rehashing a changed bar file therefore cannot make inconsistent v2 cells admissible. A pure opt-in Haskell decoder independently enforces the row contract; it does not itself verify the manifest or file hashes and remains disconnected from production feature construction, artifacts, predictors, and trading.

Verify the most recent complete collection before copying its status SHA-256 into any frozen experiment receipt:

```bash
python3 scripts/research/collect_datafeed.py verify-artifacts \
  --status data/research/.collector/last-run.json
```

`--cache-dir` may point to a relocated copy only when every artifact byte still matches the recorded digest. Schema-2 status files remain historical operational evidence but are not artifact manifests; the next collection rewrites `last-run.json` as schema 3. The status file is mutable across scheduled runs, so a decisive experiment must freeze it or record the verifier-returned status digest before fitting.

The first verified post-merge main receipt is stored as metadata at [`research-notes/market-prediction-2026-09-04/receipts/binance-derivatives-main-2026-09-05T040706Z.json`](research-notes/market-prediction-2026-09-04/receipts/binance-derivatives-main-2026-09-05T040706Z.json). It binds status SHA-256 `83e22c3dd453ab5ee4730b5c05734c318e31a8d0cf48fd198f253c35ffe2b278` plus 50 bar/ledger artifact hashes and row counts from merged commit `b24f321bf6b45cc09053e41e315cebb8da5a66cf`; the 5.8 MiB archive remains outside Git. This is acquisition evidence only, not permission to compute the registered prospective campaign before its frozen evaluation time.

Verify that committed receipt against a lawful byte-identical external archive without manually comparing metadata:

```bash
python3 scripts/research/verify_derivatives_receipt.py \
  --receipt research-notes/market-prediction-2026-09-04/receipts/binance-derivatives-main-2026-09-05T040706Z.json \
  --archive /absolute/path/to/2026-09-05T040706Z
```

The receipt verifier requires the exact schema-3 status digest, collection metadata, fixed symbol order, row counts, hashes, and complete 51-file inventory; calls the causal bar-from-ledger verifier; confines every resolved file to the archive; and requires the acquisition-only outcome boundary with no model, holdout, order, or live-authorization use. The human-readable archive size is informational and may differ by at most 0.1 MiB from exact content-byte rounding; file identity remains governed by the complete SHA-256 inventory. Success reports the exact content bytes checked and grants no evaluation authority.

Each derivatives series refresh is isolated on an API/page error. Missing intervals in otherwise successful pages remain null. A source is healthy across a bounded publication delay only when its latest finite observation is still inside the unchanged freshness limit; the schema-3 verifier recomputes the lag equation and trailing-unavailable count. In every case the merge preserves previously cached point-in-time values instead of forward-filling incomplete fresh evidence over them. SIGINT/SIGTERM records `interrupted`; the deadline records `timeout` and exits `124`; a manual `restart` starts a new bounded run. A loaded service must stop successfully before uninstall removes its plist. The local LaunchAgent is an interim accumulator because laptop sleep/offline periods still lose collection opportunities; archival ingestion or an always-on persistent collector remains necessary before sparse-history, PBO, OOS-count, and confidence gates can pass.

The Haskell backtester can opt into the same point-in-time Binance derivatives inputs:

```bash
cd haskell
cabal run trader-hs -- \
  --symbol BTCUSDT --futures --exogenous-derivatives --json
```

`--exogenous-derivatives` is research-backtest-only. CLI validation rejects CSV, spot, trade-only, order, live, and server combinations, and unavailable fetches leave the existing neutral features unchanged.

## Live-trading safety

Real Binance orders require all applicable controls to agree:

- the server was launched with live capability (`--binance-live` or the deployment wrapper equivalent)
- `TRADER_BINANCE_LIVE=true`
- `TRADER_BOT_TRADE=true` for bot execution
- valid `BINANCE_API_KEY` and `BINANCE_API_SECRET`
- the browser/request explicitly enables and arms live trading

Applying an optimizer combo changes parameters only. Starting a live bot is a separate explicit action, and stale, unauthenticated, or failed API states disable that action.

Credentials must remain in environment variables or ignored `.env` files. Never put credentials in committed files or logs.

Tenant identity is derived consistently by the backend, browser, and AWS deployment helper. Credential boundaries trim only ASCII whitespace so all three runtimes agree; separator-free tuples, including Unicode credentials, retain their existing `platform:<hash>` key. Tuples containing `:` use collision-resistant `platform:v2:<hash>` framing. This intentionally changes the key for those exceptional existing tenants: migrate tenant-scoped database rows, bot snapshots/object keys, and any explicit `TRADER_STATE_SYNC_TENANT_KEY` together. When updating an existing App Runner service to a v2 target, set `TRADER_STATE_SYNC_SOURCE_TENANT_KEY` to the tenant key used by the deployed service; the deploy exports from that source and imports into the v2 target, and refuses the update when the source is omitted. An old ambiguous alias cannot be accepted safely.

## Top-combo portfolio selection

Optimizer exports include timestamped daily returns derived from the net out-of-sample equity curve. The selector defaults to at least 180 aligned days plus the existing freshness, venue-cost, 20-trade, walk-forward Sharpe, stability, position-size, and quarantine gates; legacy combos without the new evidence remain visible but cannot receive portfolio capital. The managed five-worker graduation explicitly uses a 10-day selector floor, while retaining every other strict admission gate and adding an independent 10-complete-day live review.

Leaderboard `processing.tier=deployable` uses the same fail-closed evidence contract: `params.minEdge >= 0.0018`, at least 20 trades, walk-forward mean Sharpe at least `0.3`, walk-forward Sharpe standard deviation at most `1.5`, and a stored `openThreshold` of at most `0.03` per bar (25x the venue round-trip cost floor; above it a row gets `open-threshold-above-ceiling`). Missing or failing readings keep the row at `candidate`/`raw` and are listed in `processing.reasons`. `TRADER_TOP_COMBO_DEPLOYABLE_OVERRIDE_UUIDS` is a bounded operator exception: only named candidate UUIDs are promoted, `raw` and `quarantined` rows remain blocked, a row backtested with `intrabarFill` take-profit-first is never started (that ordering assumes the favourable fill whenever a bar touches both levels), and the bypassed strict gates remain visible under `processing.relaxedReasons` with `processing.relaxed=true`.

Scheduled and startup re-backtests backfill the same timestamped net daily-return evidence onto legacy combos. A refresh therefore makes an older combo assessable by the portfolio selector, but never bypasses the existing activity, walk-forward, cost, freshness, position-size, or drawdown gates.

Scheduled refreshes publish the five highest-ranked combos first and then persist the remainder in bounded 100-combo batches. This makes newly completed evidence durable during long leaderboard sweeps instead of waiting for every stale combo to finish.

The PostgreSQL leaderboard replica stores portfolio evidence inside `combos.metrics_json` and binds batch combo identifiers as `uuid[]`. Database fallback and cross-replica reconciliation therefore retain the same OOS return series as the JSON/S3 leaderboard instead of losing canary-selection evidence or failing on a `uuid = text` comparison.

Production research nodes own scheduled evidence backfills; trading nodes consume the synced leaderboard without duplicating that CPU-heavy work. A cached selector failure remains reusable for up to one hour only while the leaderboard evidence snapshot is unchanged, so newly synced evidence is evaluated on the next bot poll.

Production roles launch bot auto-start before the combo replica worker, then give replica synchronization a 30-second startup grace period. Bot auto-start can therefore assess the atomically persisted local leaderboard before the CPU-heavy 5,000-combo replica merge begins; recurring synchronization then runs every 60 seconds by default, but each pass first fingerprints the replicas (local file size and mtime, database row count and newest stamps, S3 ETag from a HEAD request) and skips the decode and merge entirely while nothing has changed since the last reconciled pass (a configured state-sync peer disables skipping); the managed Hetzner trading profile sets `TRADER_TOP_COMBOS_SYNC_EVERY_SEC=900` because every pass fetches and fully decodes the ~80 MB payload from each replica, and that per-minute churn pushed the trading API to the box's memory limit on 2026-10-12; the managed research profile sets the same 900 seconds because its passes take minutes, so the 60-second default kept one running most of the time.

When Binance rejects the auto-start position scan, the loop pauses before scanning again: `TRADER_BOT_AUTOSTART_AUTH_OPEN_SEC` (3600 s) after an auth error, `TRADER_BOT_AUTOSTART_PERMANENT_OPEN_SEC` (21600 s) after a permanent one, and after `TRADER_BOT_AUTOSTART_TRANSIENT_PREFLIGHT_THRESHOLD` (5) transient failures in a row, `TRADER_BOT_AUTOSTART_TRANSIENT_PREFLIGHT_INITIAL_SEC` (60 s) growing to `TRADER_BOT_AUTOSTART_BACKOFF_MAX_SEC` (1800 s). Running bots keep trading during a pause, but existing positions are not adopted, stopped bots are not restarted and `/ready` stays not ready. Auth and permanent pauses survive a restart with the same API credentials through `TRADER_FLEET_PREFLIGHT_BACKOFF_PATH` (default `$TRADER_STATE_DIR/fleet_preflight_backoff.json`, which is on the persistent volume in the Docker deployment, else `.tmp/trader/fleet_preflight_backoff.json`); after fixing an IP allow-list, delete that file and restart to scan at once.

Once per week, the server evaluates up to three unique-symbol bots jointly. The selector defaults to 5% weight increments, caps each bot at 25% and total deployed capital at 75%, and leaves unused capital in cash; the managed micro-live profile uses 1% increments with its 1% member cap. A deterministic seven-day moving-block bootstrap maximizes the 10th-percentile annualized net return while requiring the 95th-percentile maximum drawdown to remain at or below 10%. Rotation additionally requires two percentage points of conservative annualized improvement and at least 90% paired-bootstrap outperformance probability.

The decision is atomically persisted beside `top-combos.json` as `portfolio-selection.json` and expires after eight days. Open/orphaned positions are always restored first for safe management: live startup scans exchange inventory before loading or rebuilding portfolio selection, skips selection and rotation while any position still needs adoption or its worker is initializing, and lets every adoption bypass ordinary portfolio, per-cycle start, stale-backoff, and new-entry circuit-breaker caps. In `canary` or `enforce`, an absent, expired, or invalid decision blocks new portfolio entries instead of falling back to independent combo ranking. Canary scales aggregate portfolio capital to 25%; enforce uses the selected weights up to the normal 75% ceiling. The default `shadow` mode reports the challenger through `/bot/status` and the Live Bot UI without changing the existing fleet.

`TRADER_TOP_COMBOS_RETAIN_UUIDS` is a comma-separated list of at most 256 canonical UUIDs. Configure the same list on every research producer and trading replica. Scheduled backtests update these records with their current evidence without pruning them; replica merges and optimizer retention reserve slots for present retained records. If retained records exceed the configured leaderboard size, all retained records remain. Database recovery fetches retained UUIDs alongside the ranked limit and preserves retained legacy rows during source-aware deduplication. Replica validation preserves incoming evidence until the retention-aware merge; normal reads, imports, and repair comparisons also preserve retained adverse records, including rows without a refresh stamp or with an infeasible open threshold. Retention does not restore an already tombstoned or missing record, grant deployable status, bypass quarantine, or authorize a live start. A retained below-floor backtest is shown as `raw` with `final-equity-below-floor`, and an infeasible threshold carries `open-threshold-infeasible`; stale profitable replicas cannot replace refreshed evidence. `GET /optimizer/combos` includes `retention.configuredUuids`, `missingUuids`, and `ineligibleUuids`; sync logs changes in missing retained records. Remove retired UUIDs from every role's retention list only after their positions are flat and recovery no longer needs the records.

The checked-in Hetzner trading profile is the sole live executor. Its current bounded relaxation pins five reviewed UUIDs for AVAX, UNI, SUI, ETC, and ADA; since 2026-10-11 it also pins one strict-tier `deployable` UUID (no relaxed gates at selection time) for each of AAVE, ARB, ATOM, BCH, DOGE, DOT, ETH, FIL, LINK, NEAR, OP, SOL, and XRP, targeting 18 workers (the caps were held at 8 for part of 2026-10-12 while the leaderboard memory churn was fixed). On 2026-10-26 the retired AAVE, BCH, DOGE, DOT, ETH, FIL, NEAR, OP and SOL pins were replaced with current strict-tier candidates, and their UUIDs were added to retention across both Hetzner roles and both Fly profiles. NEAR uses the exact exported UUID `13a260fc-b124-beb9-2c32-d2fe8ba08a28`; UUIDs are matched in full, so a transcription error leaves the worker idle. Later reviews refreshed AAVE, FIL and SOL after their pins became raw and qualified XRP, selecting fresh strict-tier alternatives within the runtime compute limits. All previous pins remain retained for position recovery, for 44 retained UUIDs in total; retention preserves retirement markers and does not make a retired or raw row eligible. A later evidence refresh made SOL and XRP raw; XRP now uses a fresh strict-tier replacement within the runtime compute limits. Current evidence also made AAVE, DOGE and FIL raw. OP now uses a fresh strict-tier replacement within the runtime compute limits. ARB also uses a fresh strict-tier replacement after its previous pin became unavailable. The 2026-11-06 review replaced missing AAVE, DOGE, ETH, FIL and SOL pins with current strict-tier candidates admitted on both Hetzner roles. Post-release checks found the selected ETH row unavailable and DOGE dependent on relaxed admission; both now use current strict-tier candidates verified on both roles, with their predecessors retained. The final release audit also found SOL newly raw; SOL now uses a newer strict-tier candidate verified on both roles, while the adverse predecessor remains retained. ATOM and LINK still need qualifying evidence and remain idle while their pins are unavailable. The configured target and exposure ceiling do not establish that 18 workers are running or that the 18-worker capacity benchmark has passed. It starts at most two workers per polling cycle, admits at most 8 symbols immediately on a manual `POST /bot/start` (`TRADER_BOT_START_MAX_SYMBOLS`, the rest are queued), disables their online combo replacement, and initially runs independent `shadow` selection. The runtime rechecks each allowlisted row and refuses raw, quarantined, or unknown processing tiers even if an earlier annotation or operator list is stale. Since 2026-11-11 the profile runs six workers (SOL, BCH, NEAR, ARB, DOGE, ETH) instead of 18; the earlier pins named above are no longer started and remain only in the retention list. On 2026-11-27 the fleet was widened to nine workers: AAVE (`a66abe36-1a9f-502f-c410-78b699104ba5`), LINK (`24c3c7da-f223-dc0d-9706-b1b22cb0404d`) and UNI (`a183ba77-31f6-9c2d-934e-602d33489544`) were added, and the DOGE and ETH pins were replaced with higher-scoring strict-tier candidates (`7bca4989-9f90-230e-0b49-ae981ab638a1`, `429e6450-9f5f-85e3-ad5f-b190b4253270`); SOL, BCH, NEAR and ARB keep their pins and the replaced UUIDs stay retained. On 2026-12-13 DOT (`02b0be35-8f99-55cd-a876-e5ca2f3f8dfe`) was added as a tenth worker, the only other symbol with a strict-tier candidate deployable on both roles; the caps are 10 and the 100% gross ceiling is unchanged. On 2026-12-22 the pins were refreshed to the best-ranked combo from the last three months for every symbol that has one passing the pin evidence gates. With take-profit-first pins refused, only three of the ten workers were running. The six pins are UNI (`07219ebb-e16b-a606-01bf-da8b70bee1c7`), ARB (`1c17a781-aab5-c8f7-51de-68965ef4ed2c`), NEAR (`17ba9f32-d38e-9f25-47a7-4efe513e4a6d`), BCH (`6c1ae8d4-2481-9662-55f2-e445574bb7e1`), DOT (unchanged) and ETC (`58f3f578-fa75-bcf3-2a0d-d2d62f6aa3fa`). `TRADER_BOT_SYMBOLS` lists those six, the caps stay at 10, and the new UUIDs are retained on every role alongside the previous pins. On 2026-12-23 the NEAR and DOT pins were tombstoned on the shared combo bus (refreshed below the equity floor by a replica whose environment lacked the retention list; existing tombstones override retention), so those two workers stopped starting. NEAR is re-pinned to `c8a490f9-b16a-2cf2-49f0-ae45224b9365`, its best-ranked stop-first combo from the last three months whose only failed gate is the waivable walk-forward stability gate, and is retained on every role. DOT's only such combo has a negative walk-forward mean, so DOT is dropped and `TRADER_BOT_SYMBOLS` lists five symbols. Every replica on the shared bus, local ones included, must carry the same `TRADER_TOP_COMBOS_RETAIN_UUIDS`. Each adopted combo is still capped at 16.66% (`TRADER_BOT_START_ADOPTION_MAX_POSITION_SIZE_CAP=0.1666`), and any larger inherited minimum-size floor is reduced to that cap. The cap is above every pinned combo's backtested floor (0.132-0.146), so live entries keep their backtested sizing semantics. Nine workers at that cap could configure 149.94% of equity, so the profile also sets the fleet-wide ceiling `TRADER_BOT_MAX_GROSS_EXPOSURE=1.0`: an entry that would take the summed position sizes of all running bots above 100% of equity is held with `MAX_GROSS_EXPOSURE`, which in practice allows at most six concurrent positions. The ceiling also applies to the entry a bot places at startup, and bots decide and publish one at a time, so candles that close together cannot jointly exceed it. `TRADER_BOT_MAX_DRAWDOWN`, `TRADER_BOT_MAX_DAILY_LOSS` (fractions strictly between 0 and 1) and `TRADER_BOT_MAX_ORDER_ERRORS` (positive integer) set fleet-wide loss limits under the same tighten-only rule; they are unset in the checked-in profiles. A `MAX_DRAWDOWN` halt survives restarts until `TRADER_BOT_CLEAR_RISK_HALTS=true` is set for one restart; `MAX_DAILY_LOSS` and `MAX_WEEKLY_LOSS` halts last until their UTC day or seven-day bucket ends, across restarts and in a running bot. A halt follows the symbol and market, not the strategy. The variable sets the same limit as `--max-gross-exposure` (empty or `0` disables it); when it is active, an adopted combo or a `/bot/start` request can tighten the limit but cannot loosen or clear it; existing-position recovery still takes priority and bypasses ordinary fleet caps. The previous 1% cap sized entries on a small account near or below Binance's 5 USDT minimum notional, so signals produced no orders. Exchange-native protection-order management is enabled for strategy-defined stop-loss/take-profit exits. Starting with the first full UTC day after `2026-08-27T05:48:21Z`, automatic graduation requires a boundary-fresh equity baseline for every reviewed UUID, 10 complete days present for every reviewed UUID, positive aggregate window-relative fleet return, maximum drawdown at or below 10%, at least 10 order attempts with 95% successful submission reliability, at least 99% healthy running status intervals, and an actual latest status that is live, trade-enabled, running, unhalted, and error-free for every UUID. Each worker is rebased to an equity observation no more than 15 minutes before the boundary, so stale state and gains or losses before the review window cannot affect graduation. Expected 15-minute status intervals for every worker form the reliability denominator; a missing interval is charged as unhealthy instead of disappearing from the evidence. It then also requires the strict 10-day portfolio selector to produce a valid enforcement selection. The review runs hourly, persists pending evidence beside the leaderboard, and writes a durable `portfolio.graduated` decision before effective mode changes to `enforce`; database, evidence, selector, or persistence failure leaves shadow mode and the UUID target allowlist active. While a pinned fleet is active, a flat symbol whose pinned UUID is missing or ineligible is refused with `Pinned top combo unavailable; refusing an unpinned live start.` instead of starting from the latest-compatible or environment-default fallback; recovery of an existing position still resolves its origin combo. The per-instance LSTM bars cap (`TRADER_API_MAX_BARS_LSTM`, default 1000) exempts Kalman-only and technical-analysis methods such as `ta_regime_switch`, which train no LSTM, so their long-lookback pinned combos can start; `cross_sectional_momentum` and `online_nn` remain subject to the cap for now. `GET /optimizer/combos` returns a weak `ETag` (the body's `generatedAtMs` is fresh per build of the response) derived from the build identity, the replica files, the database aggregate, the S3 object ETag and the static selection and graduation configuration (no ETag is emitted when a configured replica cannot be fingerprinted or the build has no commit identity; the database part is an md5 over every row's identity, creation stamp, headline metrics, thresholds, objective, source and the md5 of each JSON column, deliberately excluding `operation_count`, `updated_at_ms` and the tuple version so per-minute bot operation counters do not invalidate every tag; the file parts are device, inode, size and full-resolution mtime; the S3 object ETag comes from a single-attempt HEAD with a 3-second timeout whose failure withholds the ETag, so an S3 outage cannot delay a local read); the CORS policy exposes `ETag`, allows `If-None-Match`, and accepts the resulting GET preflight on the public read paths, and answers `304 Not Modified` to a matching `If-None-Match`; the web UI sends the last ETag on each poll so an unchanged leaderboard costs a few stat calls and one aggregate query instead of a full decode, merge and encode. Full builds are serialized through one gate shared with the replica sync pass; every S3 call, including the sync pass's leaderboard download, has a five-minute total deadline, so a stalled transfer cannot hold that gate indefinitely. The last built body is reused from memory while its fingerprint matches, so concurrent tabs cannot stack builds. When the fingerprint has changed and an earlier body exists, the request does not wait for the gate (a sync pass can hold it for minutes): it gets the earlier body at once, under that body's own `ETag` and with `X-Top-Combos-Stale: 1` (a matching `If-None-Match` still answers `304`; when the inputs cannot be fingerprinted the earlier body is sent as a `200` without an `ETag`), while one background rebuild waits for the gate and replaces the cached body; only the first request after a restart waits for a build; the sync skips re-uploading an S3 object whose ETag already equals the body md5. Dropped-combo tombstones (`droppedComboIdentities`) store a `sha256:` digest of each combo identity instead of its full pretty-printed parameter set (about 12 kB each); keys in the old full-text form are still read and matched, and are rewritten as digests on the next merge. Persisting the leaderboard to PostgreSQL compares each row with the stored row inside the same transaction and writes only rows whose content would change, together with their `combo_parameters`. A merge computes each distinct combo identity's keys once across all replicas (identities are matched exactly, so `48` and `48.0` stay distinct), and the store and pretty-JSON modules are compiled at `-O1` while the rest of the executable keeps `-O0`. The graduation start timestamp is unchanged, so the 13 workers added in October have no baseline at the August boundary and automatic graduation stays pending (shadow mode, pinned fleet) until an operator resets that window; the enforcing selector also remains capped at five bots and 5% gross weight. The per-combo cap and normal risk controls are not removed by graduation. The override does not change optimizer discovery thresholds or promote any unnamed candidate. Fly omits `--binance-live` and sets `TRADER_BOT_TRADE=false`, making it a read-only standby even when CI recreates its app machine. Research profiles request 1,100-day lookbacks on 6h-or-longer intervals and reserve 64 of the bars actually fetched before deriving a safe capped window; exchange pagination and shorter symbol histories therefore cannot land just below the train/tune/backtest split requirement while enough OOS coverage remains for the default 180-day evidence floor. Long-horizon searches run as recurring batches of four broad primary trials and, when needed, six activity-focused recovery trials, so the two passes explore distinct neighborhoods and completed evidence is merged incrementally. The recovery edge band remains cost-safe at `0.0018..0.0024`. The managed Hetzner research profile optimizes Sharpe and forwards that objective to both outer candidate scoring and nested threshold tuning. Exposure metrics use the position held during each return interval, while the position series remains the end-of-bar state; same-bar exits therefore retain their real exposure without appearing open after the bar. A simulated stop-loss, trailing-stop, or full take-profit filled at index `t+1` also forces that event to remain flat, so the earliest fresh re-entry is `t+2` even when configured cooldown is zero. Hetzner research caps each optimizer child at an 8 GiB Haskell heap with `TRADER_OPTIMIZER_TRIAL_HEAP_CAP=8g`, preserving headroom for the API and PostgreSQL while recording heap-overflow trials as failures. Hetzner research favors faster TA methods and refreshes only 20 stale incumbents daily after seven days, leaving most CPU for discovery. Optimizer telemetry distinguishes `optimizer.auto.admitted` from `optimizer.auto.no_admission`, includes board counts and newest timestamps, and reports database persistence failures instead of treating every successful merge process as a new combo.

Exchange-side closes (live futures): when the exchange closes a position the bot still holds (normally its protective stop or target filling between candles), the close is booked as an estimate on the next candle. The exit is the static `--stop-loss` level if that candle traded through it (checked first, so a candle touching both levels books the loss), else the static `--take-profit` level, else the candle close; one side of costs is charged. The trade is recorded with exit reason `STOP_LOSS`, `TAKE_PROFIT` or `EXCHANGE_RECONCILE`, and the result counts toward drawdown, daily and weekly loss limits. When `--stop-loss-vol-mult` / `--take-profit-vol-mult` is set, that level is not reconstructed and the candle close is booked. Booked prices are estimates, not exchange fills. A stop the candle gapped through is booked at the candle open. Reconciliation also compares the exchange position quantity with the quantity the entry reported and rescales the bot's tracked size when they differ by more than 2% (`bot.reconcile_size` in the journal).

Fleet caps (`maxDrawdown`, `maxDailyLoss`, `maxWeeklyLoss`, `maxOrderErrors`, `maxTradesPerDay`, `maxOpenPositions`, `maxOpenPerBase`) set on the server's base arguments can be tightened by a combo or a start request, never loosened or cleared. Startup entries obey the same open-position and exposure caps as candle entries. With maker-first execution, the market fallback after a failed post-only placement is sent only when the venue definitively rejected the order; otherwise the bot waits out the maker timeout and settles the order by client id.

Leaderboard database persistence groups up to 100 distinct combo UUIDs into one upsert, one parameter delete and one parameter insert expanded from a JSON array inside the existing transaction. A repeated UUID ends the group before that row, preserving input order, the first non-null creation timestamp and richer database live evidence. Empty parameter objects still remove obsolete keys. Parameter JSON (including nulls and nested values), optional strategy associations and the enclosing transaction's rollback behavior are preserved, together with the existing bounded-chunk and per-row fallback for invalid records. This reduces round trips during sync; it does not establish a production startup-time or memory-capacity bound.

Replica sync shares one normalized reference for the merged leaderboard across its local, database and remote comparisons. Each replica is normalized under the same captured retention policy; comparisons ignore the root generation time and source while retaining other metadata and adverse retained evidence. This reduces repeated planning work within each pass.

Retained UUIDs remain distinct even when their strategy parameters match. An unretained twin of a present retained row cannot consume an ordinary leaderboard slot; a missing retained UUID does not suppress ordinary rows. Replica copies of the same retained UUID and strategy identity still merge using the existing refresh-evidence ordering; retention does not change their eligibility gates.

Database fallback rows without `processing.tier` are treated as unknown and cannot be activated by `TRADER_TOP_COMBO_DEPLOYABLE_OVERRIDE_UUIDS`. Valid UUID values are canonicalized before lookup and deduplication, so equivalent uppercase and lowercase spellings select the same reviewed candidate.

Automatic graduation also requires one current healthy status for every reviewed worker. `TRADER_PORTFOLIO_AUTO_GRADUATE_MAX_BASELINE_AGE_SEC`, `TRADER_PORTFOLIO_AUTO_GRADUATE_STATUS_INTERVAL_SEC`, and `TRADER_PORTFOLIO_AUTO_GRADUATE_MAX_LATEST_STATUS_AGE_SEC` each default to 900 seconds. They bound the pre-window baseline, define the expected per-worker status-coverage slots, and bound current liveness respectively; missing, stale, future-dated, or unhealthy evidence leaves shadow targeting and the UUID safeguards active.

When a baseline is missing or fleet performance cannot be calculated, the saved graduation review retains independently collected order counts, expected status intervals, healthy status counts and latest-status health. Its optional `evidenceError` identifies the performance blocker, and the UI displays daily evidence as unavailable. Such a review cannot authorize graduation, even if its other measurements pass. Historical reviews without this optional field remain readable. This reporting repair does not reset the August review window or fabricate baselines: a replacement fleet needs a new operator-selected window after every reviewed strategy is ready, followed by the full required evidence period.

The **Inspect Hetzner operations** workflow (`gh workflow run hetzner-audit.yml`) uses the existing deployment SSH key and pinned host keys to inspect both roles without exposing credentials. Download its research/trading artifacts to examine readiness, fleet decisions, recent optimizer admissions, strict replacement candidates, and per-UUID graduation baseline coverage. It also runs the trading API's Binance Futures test-order permission probe with an explicit 10 USDT sizing request; it does not submit a live order. The report's `ready` section polls `/ready` instead of sampling it once. The live auto-start loop revokes readiness at the start of every cycle (`TRADER_BOT_COMBOS_POLL_SEC`, 30 s by default) while it re-reads the venue's positions, and a failed read leaves it revoked until the next cycle, so one sample can get a 503 from a server that reports ready a moment later. The inspection retries that 503 with a short backoff until the endpoint reports ready or two cycles plus ten seconds have passed (150 s at most), then reports the last answer with the number of `samples`, the wait it allowed (`waitMs`) and the not-ready answers counted by status in `notReady`; any other failure is reported at once. The workflow's `ready` check passes when that polled answer is ready and `/health` answered. It no longer requires the single `/health` sample to report ready, and a server that stays not ready for the whole wait still fails the run. The report's `leaderboard` section reads the board as it is now, not the last one the API built. `GET /optimizer/combos` answers from the body it built last; when the board's inputs have changed since, it marks that body `X-Top-Combos-Stale: 1` and rebuilds it in the background, so after days without a request the first answer is days old. The inspection asks again, 1 to 5 s apart and with the body's ETag so the server answers 304 while it still holds the same body, until the answer is not marked stale or was built after the inspection first asked, for six minutes at most. `leaderboard.freshness` reports `stale` (the board the report used was still an older one), `ageMs` (how long before the read it was built), `requests`, `waitedMs` and `waitMs`; only the marked answer is asked again, and any other failure is reported at once. The workflow's `leaderboardFresh` check fails the run when the board was still stale after the wait, because the pins, the candidates, `boardCombosCreated` and `recentAdmissions` are all read from it. On the trading role the report's `replay` section runs each pinned combo over the last 30 days through the live adoption path (the server's own binary on closed public klines, without credentials) and compares it bar by bar with the positions the live bot recorded, listing entries on each side, the bot's halt/error status after each differing bar and its order outcomes. Each persisted `bot.bar` operation (`GET /ops?kind=bot.bar`) carries the bar's `openTime`, `price` and `position` and, from this release, the signal `action`, the decision `outcome` and a nullable `reason`; these describe the bar's own decision, before any post-operation re-optimization, and the replay shows them as `liveDecision` on differing bars. For the newest bars where the replay entered and the live bot did not, `signalAtBar` re-runs the live signal function on the same history ending at that bar; when it holds for the size floor, `signalAtBarWithoutSizeFloor`, `alsoWithoutFundingOi` and `alsoWithoutRegimeSizing` repeat it with that input removed and `replaySizeAfterBar` gives the position the backtest held after the following bar (null if it closed inside that bar), which separates a backtest/signal disagreement from a live-only gate. Both roles also report `optimizerSelection`, which measures how selective the optimizer's admission gates are, in counts and ratios only. `gate` echoes the walk-forward settings (`TRADER_OPTIMIZER_MIN_WF_SHARPE_MEAN`, `TRADER_OPTIMIZER_MAX_WF_SHARPE_STD` and `TRADER_OPTIMIZER_WF_SHARPE_TRIALS_HAIRCUT`, null when unset; the raw values are also listed under `configuration`, next to `TRADER_OPTIMIZER_HYPERBAND` and `TRADER_OPTIMIZER_HYPERBAND_SEED_BUDGET`, which scale the walk-forward fold count of a low-budget trial). `runs.byAttempt` sums, for the `primary` and `discovery-recovery` passes in the newest three journal files, the merged runs (`runs`), the runs whose optimizer process failed (`failedRuns`) or whose merge failed (`mergeFailedRuns`), and the record summaries of all of them, failed attempts included (`records`, `eligible` and one counter per gate: a trial is counted under the first gate it failed, and `walkForwardSharpeMeanFiltered` already includes the multiple-testing haircut). Three more counters say whether a merged run added anything. `runsWithEligible` counts the runs with at least one eligible trial, and `runsWithNewerCombo` the runs after which the board's newest combo was newer than before; these two need a new trial. `runsWithAdmission` and `admitted` repeat the journal's own count (`optimizer.auto.admitted`) of board UUIDs present after the merge and absent before it. That is not a count of new trials: the merge also reads the board's remote copy, so it can be positive when no trial was eligible. `runs.byProcess` gives the same per-attempt sums for each of the newest twelve server processes, newest first, so the optimizer's yield can be compared across deploys (every deploy starts a new process, and a process writes one journal file named after its start time). Each entry has `startedAtMs`, `endedAtMs` (the start of the next process, null for the running one), `fromMs`/`toMs` of its optimizer runs, `partial` when its file is larger than the 8 MiB the inspection reads from the end of a journal file, `boardCombosCreated`, the combos on today's board that were created while it ran (a lower bound of what it added, because the board also drops combos; null when the leaderboard could not be read), and `boardCombosCreatedTakeProfitFirst`, how many of those the server marks as backtested with take-profit-first intrabar fills (`intrabar-take-profit-first`, which adoption refuses). `trialCounts` lists the stored per-symbol/interval trial counts that size that haircut, with `haircutStandardErrors` = √(2 ln N) for the median and the largest scope. `recentAdmissions` gives, for leaderboard combos created in the last 1, 7 and 30 days, their tiers, how many are take-profit-first rows (`takeProfitFirst`) and the quantiles of the walk-forward Sharpe mean, of its fold dispersion, of the mean's margin over the floor in units of that dispersion (`marginOverStd`) and of the fold count each combo requested (`requestedFolds`). A combo stores the fold count it requested, not the one its backtest evaluated, which can be lower, so `marginInStandardErrorsAtRequestedFolds` is the most the margin in standard errors can be for a combo above the floor. A combo admitted under the haircut has it at or above `trialsHaircut` × √(2 ln N) for the trial count at its admission: a lower value among recent combos shows they were admitted without the haircut, while a higher one does not prove it was applied (the stored summary can also move when a combo is re-backtested). The `optimizerSelection` section does not change the workflow's pass/fail checks; if it fails, it reports its `error` in place of the fields. The research role must remain configured with live trading and bot auto-start disabled.

Live technical-analysis methods (`ta_*`, `sma_cross*`) take the entries their backtest takes: the minimum position size is compared with the size the backtest engine computes (a unit base and the engine's confidence entry scale, before the volatility, risk and overlay scales), and the volatility-confidence gate reads the edge-based confidence of the prediction. The order itself is still sized from the candidate's confidence and size multiplier, so it can be smaller than the backtest's, never larger.

Every order a live worker sends is recorded in the journal, the `bot.order` operation history, order metrics, the order webhook and `position_origins`. That includes an order placed at worker startup, when the starting signal differs from the worker's position; those records carry `"startup": true`, count towards graduation execution evidence, and describe the arguments and signal that placed the order (they are written before any post-operation optimization). A failure to record a startup order is logged and does not stop the worker.

Hetzner releases rebuild `/ops/performance` transactionally after health and commit attestation (`TRADER_OPS_ROLLUP_ON_DEPLOY=true`). Futures entries are maker-first. A candle entry rests a post-only order for `--execution-maker-timeout-sec` (the trading box sets 0 bps offset, i.e. at the touch, and 900 seconds), capped at a quarter of the bar interval, then falls back to market. An entry from flat releases the fleet entry lock while it rests, after the decision, funds and risk checks and the post, and the entry is reserved against the fleet exposure and open-position caps, so other bots' candles and exits are not held up; the bot takes the lock back only after the fill's protection orders are placed. A partial fill ends the rest at once (the remainder is canceled and the filled quantity is protected), and the market fallback after a released rest must pass a fresh market-risk check, whose decision is the order's recorded market-risk evidence. Reversals, startup entries and manual entries keep their locks, so their rest is capped at 3 seconds. Exits can rest too: with `--execution-maker-exits` (`TRADER_EXECUTION_MAKER_EXITS=true`, off by default and on for the Hetzner trading box) a live futures bot closes on a signal, take-profit, max-hold or max-PnL-timing exit by resting a reduce-only post-only order at the touch for the same timeout first, with the fleet entry lock released and the position's protection orders still armed. Whatever is still open after the rest, partial fills included (a remainder below the minimum notional goes out reduce-only at its step-rounded size), closes at market, and that market close is never refused by the market-risk check. Stop-loss, trailing-stop and risk-halt exits, partial take-profit exits, startup closes and reversals always close at market. `TRADER_EXECUTION_MAKER_*` exposes these settings, and persisted `bot.order` results report `executionPath` as `maker-filled`, `maker-partial`, `market-fallback`, or `maker-skipped` for canary review before tuning.

Every live Binance futures entry now passes a final, fail-closed market-risk boundary. The boundary requires a positive directional forecast edge—remeasured from the live order-book midpoint—at or above the configured minimum, walks the book for the actual requested quantity, enforces spread and expected-impact ceilings, charges side-adverse funding against the remaining edge budget, rejects extreme mark/index basis, and blocks high, stale, or unavailable symbol-level ADL evidence. Critical feeds are collected concurrently and checked against Binance-adjusted time with a bounded clock-skew allowance; shadow-only requests cannot delay the admission decision. It never blocks position reductions or protective orders: a reversal first sends and confirms an unconditional reduce-only close, calculates balance-fraction sizing after the account is flat, then subjects only the new opposite-side quantity to entry admission. Existing bot protection orders are removed only after the venue confirms that the closed side is flat; transient position-query failures retain that protection. The order result records the reduce-only effect and both reversal legs separately so bot state remains flat when the entry is rejected and reflects partial entry fills exactly. Current open interest and its interval change, taker buy/sell ratio, historical basis, and book imbalance are persisted as structured `marketRisk` order evidence but remain shadow-only until out-of-sample validation justifies using them as alpha. That evidence now includes `admissionOutcome=allowed|policy_denied|invalid_request` so downstream order-error accounting can distinguish expected policy vetoes from malformed admission requests. Missing, invalid, and stale shadow readings are reported without blocking; `TRADER_MARKET_RISK_MAX_SHADOW_AGE_SEC` controls their freshness horizon. The remaining `TRADER_MARKET_RISK_*` settings configure critical freshness and cost ceilings; setting `TRADER_MARKET_RISK_FAIL_CLOSED=false` is an explicit unsafe availability tradeoff. Binance klines also retain quote volume, trade count, and taker-buy base/quote volume instead of discarding those exchange fields.

```dotenv
TRADER_PORTFOLIO_SELECTOR_ROLLOUT_MODE=shadow
TRADER_PORTFOLIO_SELECTOR_MAX_BOTS=5
TRADER_PORTFOLIO_SELECTOR_MAX_BOT_WEIGHT=0.01
TRADER_PORTFOLIO_SELECTOR_MAX_GROSS_WEIGHT=0.05
TRADER_PORTFOLIO_SELECTOR_WEIGHT_STEP=0.01
TRADER_BOT_PROTECTION_ORDERS=true
TRADER_BOT_ONLINE_OPTIMIZER_ENABLED=false
TRADER_PORTFOLIO_SELECTOR_MAX_DRAWDOWN=0.10
TRADER_PORTFOLIO_SELECTOR_MIN_DAYS=10
TRADER_PORTFOLIO_SELECTOR_BOOTSTRAP_SAMPLES=1000
TRADER_PORTFOLIO_SELECTOR_BLOCK_DAYS=7
TRADER_PORTFOLIO_SELECTOR_ROTATION_IMPROVEMENT=0.02
TRADER_PORTFOLIO_SELECTOR_ROTATION_PROBABILITY=0.90
TRADER_PORTFOLIO_AUTO_GRADUATE_ENABLED=true
TRADER_PORTFOLIO_AUTO_GRADUATE_STARTED_AT_MS=1787809701000
TRADER_PORTFOLIO_AUTO_GRADUATE_MIN_DAILY_OBSERVATIONS=10
TRADER_PORTFOLIO_AUTO_GRADUATE_MIN_NET_RETURN=0
TRADER_PORTFOLIO_AUTO_GRADUATE_MAX_DRAWDOWN=0.10
TRADER_PORTFOLIO_AUTO_GRADUATE_MIN_EXECUTION_ATTEMPTS=10
TRADER_PORTFOLIO_AUTO_GRADUATE_MIN_EXECUTION_RELIABILITY=0.95
TRADER_PORTFOLIO_AUTO_GRADUATE_MIN_STATUS_RELIABILITY=0.99
TRADER_PORTFOLIO_AUTO_GRADUATE_MAX_BASELINE_AGE_SEC=900
TRADER_PORTFOLIO_AUTO_GRADUATE_STATUS_INTERVAL_SEC=900
TRADER_PORTFOLIO_AUTO_GRADUATE_MAX_LATEST_STATUS_AGE_SEC=900
TRADER_PORTFOLIO_AUTO_GRADUATE_REVIEW_EVERY_SEC=3600
```

## Neural-governor rollout

The online neural governor is separated into three rollout modes:

- `observe` — train and report scores without evaluating or applying policy actions
- `shadow` — evaluate entry/sizing counterfactuals without changing live orders; this is the default
- `enforce` — apply the policy only after its sample and counterfactual-advantage promotion gates pass

An enforced policy automatically rolls back to non-enforcing behavior when post-promotion counterfactual advantage breaches the configured floor. The current mode, promotion state, rollback state, evaluation count, and advantage are available in `/bot/status` and the UI.

Each running Binance bot with neural learning enabled scores long and flat on every processed closed candle. Futures bots configured for long-short also score short. Each score estimates one reference position’s close-to-close return after turnover costs and configured Futures funding. Switching sides costs two transactions. The governor trains on the previous decision’s features, rewarding the better actions and penalizing the worse ones relative to the midpoint of the best and worst net returns. The governor computes the midpoint exactly from the reported returns. A strictly best action receives a positive target and a strictly worst action receives a negative target when the loss penalty is positive. Tied actions receive the same target. The sample count for promotion still comes from actual trades.

The trading interval uses its starting position before the decision. The other supported Binance intervals, from 1m through calendar 1M, run independent shadow learners for the same symbol. Each compares the alternatives from flat using the preceding candle’s range, and reports its learned scores for the next candle. A new shadow study begins with the latest pair of closed candles and resumes at its saved cursor. In `GET /bot/status`, see `neuralGovernor.state.lastCandle` for the trading interval and `intervalLearning[interval].studyState.lastCandle` for each shadow interval. Each entry reports estimated returns and all tied best and worst actions. `studyScores` contains predictions and `studyError` reports data availability.

For managed live execution, eligible combos for the same symbol compete by published leaderboard rank (1 is highest). Equal or missing ranks use the existing performance criteria and then UUID. The winning combo owns the directional decision, including HOLD. One worker executes orders for the symbol. A flat worker rotates to the winner. While an incumbent manages an open position, it consults the elected combo’s latest valid signal on its own candle closes. An opposite target first closes the incumbent position, with new exposure handled after rotation. Missing or expired winner signals hold the position subject to the existing protective exits and risk rules. The portfolio selector and reviewed UUID allowlist still determine which candidates are eligible.

The managed Hetzner trading fleet enables neural learning in shadow mode. Its operations audit reports each running bot’s effective mode and candle counts by interval.

Core settings:

```dotenv
TRADER_BOT_NEURAL_GOVERNOR_ENABLED=true
TRADER_BOT_NEURAL_GOVERNOR_ROLLOUT_MODE=shadow
TRADER_BOT_NEURAL_GOVERNOR_PROMOTION_MIN_TRADES=30
TRADER_BOT_NEURAL_GOVERNOR_PROMOTION_MIN_ADVANTAGE=0.01
TRADER_BOT_NEURAL_GOVERNOR_ROLLBACK_MIN_TRADES=10
TRADER_BOT_NEURAL_GOVERNOR_ROLLBACK_ADVANTAGE_FLOOR=-0.02
```

## Deployment

- Hetzner: `deploy/hetzner/` and [deploy/COMBOS_SYNC.md](deploy/COMBOS_SYNC.md)
- AWS: [DEPLOY_AWS.md](DEPLOY_AWS.md) and [DEPLOY_AWS_QUICKSTART.md](DEPLOY_AWS_QUICKSTART.md)
- Render: [deploy/render/README.md](deploy/render/README.md)

GitHub Actions deploys production releases to Hetzner after CI passes on the release branch. For Hetzner CI, both trading and research boxes are mandatory. The workflow requires the SSH key, both role hosts, and pinned `known_hosts` entries, and deploys only the latest green commit. Each release explicitly builds and recreates the API, retains the previous image, waits for container health, and verifies the exact `/health` commit. It validates the incoming Caddyfile and recreates Caddy after the API is healthy so an `rsync`-replaced bind mount cannot leave stale proxy routes active. The SSH-streamed health probe detaches stdin so it cannot consume the remaining remote deployment program. The transactional performance rollup retries up to three times when it collides with freshly started platform/symbol registration; persistent failure still rolls back the release. CI rejects a deploy that exits without the remote attestation and rolls back on failed health or commit attestation.

Before replacing Caddy, the deploy preserves the running container's effective configuration. A later failure restores and recreates both the prior API image and prior proxy configuration before validating rollback health.

## Automation and maintenance

- `npm run autoloop` runs one bounded repo automation cycle.
- `scripts/autoloop-forever.sh` and `scripts/install-autoloop-launchagent.sh` provide the repo-native persistent macOS lane.
- `npm run radio:maintain` checks configured radio streams and refreshes the station file; see `scripts/radio-stations.cron.example`.
- [docs/ai-workflow.md](docs/ai-workflow.md) documents the AI/bootstrap workflow.

Autoloop never auto-resolves merge conflicts. It promotes only non-recovery branches under the `autoloop/` namespace; Dependabot and operator-owned branches remain for explicit review. Promoted branches must pass the matching canonical verification wrapper before push.

`scripts/autoloop-forever.sh status` verifies the PID recorded by the runner instead of trusting stale status JSON. A permission-denied zero-signal probe means the PID exists and is reported alive; only an absent PID downgrades a nonterminal persisted state to `dead`.

The forever runner acquires `runner.pid` with exclusive creation and a private owner token before it clears launch artifacts or writes shared status. Active owners and recent incomplete acquisitions fail closed; proven-dead or abandoned records are quarantined for review. Before each bounded cycle starts, `cycle-sequence.json` atomically reserves the next ID from the maximum durable metrics, status, incomplete-cycle, and sequence evidence, preventing supervisor restart from reusing an issued ID.

For ChatGPT-authenticated Codex automation, the default model is `gpt-5.6-terra`; override it with `AUTOLOOP_MODEL` or `CODEX_LOOP_MODEL` only when the selected model is available to the active account.

## Project layout

```text
haskell/app/          Haskell executables and Trader modules
haskell/test/         Haskell regression and formal-verification tests
haskell/web/          React/Vite operations UI
scripts/              Verification, automation, research, and maintenance tools
test/                 Root Node automation tests
formal/               Machine-readable feature contracts
deploy/               Deployment configuration and operator scripts
data/                 Sample and stress datasets
artifacts/, reports/  Research, risk, and engineering records
```

## License

See [LICENSE](LICENSE).

### Scoped research proof checks

Run `bash scripts/verify.sh formal` (also included in `full`) for the pinned SMT,
finite research-call model, Haskell conformance and proof-ledger checks. Install
the verification-only tools using the [formal runbook](formal/research/README.md).
`TRADER_FORMAL_PYTHON` optionally selects that Python environment; it has no trading
effect. The gate reports its scope and unresolved whole-system obligations. A
passing result does not authorize research promotion or establish profitability.


Async shutdown now permanently seals each local job pool before cancellation
snapshots. New reservations return an explanatory shutdown error; existing
reservations may finish. Shutdown acknowledgement waits for their outer cleanup,
including preparations absent from the snapshot, rather than trusting result
cells alone. A stuck preparation or finalizer can still exhaust the existing
shutdown deadline. No global HTTP-drain transaction or durable multi-instance
recovery guarantee is claimed. See the [seal contract](formal/research/async-shutdown-seal-contract.md).


Backtest execution gates distinguish their own timeout (HTTP 504 on synchronous
requests) from external cancellation. Cancellation and outer timeouts propagate
after releasing capacity; synchronous domain errors retain their existing error
mapping. Seconds-to-microseconds conversion saturates safely instead of wrapping
into an unlimited timeout. Waiting admission retains its one-second retry; the
execution timeout starts after admission and does not bound queue wait. Callbacks
must remain interruptible for timeout delivery. See the [backtest gate contract](formal/research/backtest-gate-contract.md).

Research verification now composes the [candidate promotion boundary](formal/research/promotion-boundary-contract.md) with the existing build, type and process certificates. Obligations23/26 close only for the delivered research candidates under the recorded assumptions; at that milestone seven scoped closures,26 partial and five open remained. No candidate is approved for adoption or production. See the [evidence report](research-notes/sequential-control-2026-09-17/promotion-boundary-2026-10-05.md).

Artifact admission now captures and validates private expected provenance before
file I/O, closing a deterministic caller-mutation race without changing stable-input
v1 artifact semantics. The [composition report](research-notes/sequential-control-2026-09-17/artifact-composition-2026-10-05.md)
records conditional scoped closures29/30: **9 scoped closures,24 partial,5 open**.
These counts do not certify production readiness or economic performance. Old
financial archives retain their recorded code identities and sealed holdouts.

Bot startup now [publishes its runtime entry before executing the worker](formal/research/bot-worker-publication-contract.md).
A failed publication rejects the private worker gate and preserves the prior map;
duplicate-start behavior is unchanged. This repairs an unpublished-worker race,
without changing trading authorization, risk limits or persistent position ownership.
The [evidence report](research-notes/sequential-control-2026-09-17/bot-worker-publication-2026-10-05.md)
records **9 scoped closures,25 partial,4 open**: obligation15 now has partial startup
publication evidence, not a proof of complete live-owner uniqueness. Overall research
and production acceptance remain false.

Research report export now refuses file, symlink and hardlink collisions even
when they appear after the output directory is created. Successful report formats
and bytes are unchanged; a failed export may leave a new partial directory, which
must not be treated as completed evidence. Retries do not replace existing output.
The [champion preservation report](research-notes/sequential-control-2026-09-17/champion-archive-2026-10-05.md)
records the composed, conditional closure of obligation 28: **10 scoped closures,
24 partial, 4 open**. This is no candidate adoption or production authorization.

The [shield-consumer report](research-notes/sequential-control-2026-09-17/shield-consumers-2026-10-05.md) composes actual replay ownership, call-entry gates and pending-action origin with existing Haskell/type/process isolation. Conditional scoped obligation12 closes only when every constituent reproduces: **11 scoped closures, 23 partial, 4 open**. No runtime behavior or financial evidence changes. Hard-constraint completeness, accounting, rollback and production races remain separate unresolved requirements.

### Fleet memory and request benchmark

Run `node scripts/benchmark-live-fleet.mjs --base-url http://127.0.0.1:8080 --rss-pid PID --rounds 1000 --clients 4 --interval-ms 1000 > .tmp/fleet-benchmark.json` on the API host. Use `TRADER_API_TOKEN` and, when needed, `TRADER_BENCH_TENANT_KEY` for tenant context. For container-wide memory, replace `--rss-pid PID` with `--memory-file /path/to/cgroup/memory.current`. RSS and cgroup usage are different measures; the report labels the source. Memory is sampled approximately every 100 ms and may miss brief peaks.

Add `--max-memory-bytes BYTES` to enforce an operator-selected sampled memory ceiling; this requires one of those local memory sources. Any sampled peak above the ceiling or failed measurement makes the run fail, even if memory later falls below the ceiling. `memory.assessment` reports `within-limit`, `limit-exceeded`, or `measurement-failed`; without a ceiling it reports `observed` or `unmeasured` (or `measurement-failed` on sampling errors). A request-only run may pass with memory explicitly marked `unmeasured`.

The tool issues only GET requests to `/optimizer/combos`, `/health`, `/ready`, and `/bot/status`. It measures concurrent initial requests, subsequent ETag requests, full-body latency percentiles, status failures, observed running-worker counts, and sampled memory. Readiness and worker status require JSON evidence; a `304` is accepted only for a leaderboard request that sent an ETag. Each endpoint retains validated `statuses` (including `0` for failed probes), original `httpStatuses` (`0` if no response arrived), and fixed `failureReasons` that distinguish false/missing readiness, malformed JSON, HTTP errors and request failures without copying response bodies or exception text.

Readiness endpoints also report fixed `readinessStates` counts (`ready`, `draining`, `recovery-not-ready`, `not-ready`, or `unavailable`). These use only strict Boolean fields from the JSON response; JSON `503` diagnostics are limited to 64 KiB, with malformed, oversized or non-JSON bodies classified as unavailable. A recovery-not-ready observation identifies the recovery gate, not the exact scan phase or a worker failure. Live readiness is deliberately revoked before each inventory scan and stays false if that scan blocks or fails; brief `503` replies can therefore occur with all workers running. Every `503` and false/missing readiness response still fails the benchmark, and the default expected fleet remains 18.

Match the run timestamps against sync and independently authorized startup/recovery logs; the tool does not start workers, force a sync, or prove that either happened. Use a run spanning the configured sync interval, record a steady-state baseline, then compare a separate recovery run. Passing a sampled ceiling or request/fleet check does not establish a memory plateau or a production capacity limit; inspect peak and first/last memory alongside the server logs.

Endpoint `byHttpStatus` separates latency, time to headers, bytes and failed probes for each original HTTP outcome, including `200`, `304` and `0` when no response was obtained. `timeToHeadersMs` ends when response headers arrive; `latencyMs` includes consuming and validating the body. `conditionalRequests` counts attempts sending an ETag, and `conditionalMisses` counts validated `200` replies to those attempts, including replies served from an existing cached body. Every non-empty statistical summary includes `min`; `workers.min` exposes temporary worker loss even if first/last counts match. `workerCountMismatches` counts valid samples differing from the expected fleet size, while `missingWorkerSamples` records absent or invalid samples separately from observed zero workers.

`--timeout-ms` defaults to 30000. A request whose measured full-body latency exceeds that deadline makes the run fail even if it eventually returns valid HTTP `200` or `304`. `timing.deadlineOverruns` and `timing.overrunMs` count and summarize elapsed time beyond the deadline; endpoint and `byHttpStatus` counters locate those overruns without changing the validated status or HTTP status. `timing.eventLoopDelayMs` measures scheduling delay in the probe process (milliseconds, or `null` without samples). Node's abort timer can fire late when that process stalls, so a configured timeout alone does not establish a wall-clock bound. Event-loop delay is diagnostic evidence, not a measurement of server execution time or proof of the cause of an outlier; confirm unexplained delays with an independent client.

### Fleet review and UTC daily evidence reports

The bot Overview now shows **Fleet review** beside the portfolio selector: configured UTC start, earliest review time, complete evidence days, pending reasons, and the enforcing selector's bot and gross-weight caps. A saved review applies only to its exact normalized UUID set and configuration. For the current 18-strategy fleet, graduation still targets the configured five-bot / 5% selector; the display does not increase those limits or reset the August review window.

Generate a report with `node scripts/report-live-fleet.mjs --base-url http://127.0.0.1:8080 --date 2026-10-20 --format markdown > .tmp/fleet-2026-10-20.md`. Supply `TRADER_API_TOKEN` and an explicit `TRADER_REPORT_TENANT_KEY` through the environment. Collection sends only GET requests to `/bot/status?tail=1` and `/ops`, paginates in ascending ID order from `since=0`, fixes an ID ceiling from the first page, and requests the UTC day plus its bounded pre-day baseline window. Collection is capped at 200 pages of 500 operations with a 16 MiB limit per response. Reaching a limit leaves coverage incomplete. This is an operational export, not a transactional database snapshot: late commits, purged history, provider accuracy, and account identity of independently supplied files are not certified.

Each reviewed UUID gets its boundary-relative **sampled bot-ledger return**, sampled drawdown, expected/observed/healthy status intervals, missing intervals, and primary live order outcomes. Every status in an interval must be healthy for that interval to count; absent intervals stay in the denominator. Missing or stale boundary/closing equity and malformed equity withhold returns. Explicit market-risk policy denials and invalid admission requests are separate from submitted/not-submitted flags; paper/dry-run/test events are separate too. Unknown primary outcomes withhold the submission fraction, which is not fill reliability. A submitted preceding reduce-only close on a denied reversal is counted separately. These diagnostics do not replace the server's graduation gates.

To include realized venue income after signed commissions and funding, add `--revenue revenue.json`, using a native `/binance/revenue` response or the UI's schema-v1 revenue report JSON. The export must be live futures, fetched after the UTC day ends, span exactly `[00:00:00.000, 23:59:59.999]`, have both truncation flags false, and contain finite reconciled accounting with no unclassified income. The report keeps venue income at **account and symbol scope**, excluding unrealized P&L and infrastructure costs. Per-UUID venue P&L stays unavailable because the existing symbol ledger does not prove strategy attribution. The tool does not fetch authenticated exchange income itself or infer it from simulated bot equity.

For reproducible offline input, use `--input snapshot.json` instead of `--base-url`. The snapshot is `{ "schemaVersion": 1, "capturedAtMs": 1792540801000, "botStatus": <native /bot/status JSON>, "operations": <native /ops JSON>, "coverage": { "fromMs": <inclusive requested start>, "toMs": <inclusive requested end>, "complete": true, "tenantScoped": true } }`, with optional `revenue` containing the native revenue response. Coverage flags attest the supplied export; they cannot repair truncated or mixed-tenant source data. The report does not copy raw parameters, credentials, error messages, or tenant identifiers into its output. Exit `0` means the stated report scopes have complete financial evidence; `1` emits a report with missing evidence; `2` indicates invalid input or failed collection.

Add `--propose-start 2026-10-22T12:00:00Z` to prepare a future review-window proposal bound to a stable hash of the exact sorted UUID set. The proposal includes the proposed start environment value, the server-compatible first full UTC day (a ceiling to midnight, with exact midnight retained), the pre-boundary baseline interval, and the earliest review date after the configured evidence days. It is **not applied**: the report writes no environment, review file, deployment, or trading state. An operator can review the concrete proposal after the live memory run and baseline collection are confirmed. Changing the fleet changes its version and requires a new review; protected holdouts and research registrations are unaffected.
