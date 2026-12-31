# Portfolio risk and capital allocation v1 — research contract

Status: implementation candidate; not live, not certified. Registration commit e236d08843506414e04a2c33218547a084d91cff. The TDF workbook was used as an evidence-reporting methodology only, not as Trader domain requirements.

## State and admissible input
Pure transition F(decision, ordered requests, panel, covariance mode) -> Either rejection Allocation. Fixed registered universe, nonempty canonical subset up to nine. Exactly 60 contiguous completed UTC daily returns, integer ppm, aligned by column identity. Event end <= available <= decision, last end age <=300000ms. Return range (-1,5], active column sample variance positive, signed requests in [-1,1] represented by integer bp. Availability authenticity and symbol-to-column binding are ingestion assumptions. Selector adapter checks chronology, expiry, uniqueness and finite positive weights floored to bp; caller verifies eligibility/config/account. No exchange or order capability.

## Mathematics
Let w be requested signed weights in equity fractions; X is aligned sample of 60 returns; sample covariance C=X_centered^T X_centered/59. Diagonal D=diag(C). S=(4C+D)/5; comparator uses D. v=w^T S w; e=max(0, mean of three largest losses -Xw). Gross g=sum |w_i|, m=max |w_i|. Choose largest k in 0..1000 satisfying k*g/1000 <=1, k*m/1000 <=1666/10000, (k/1000)^2*v <=1/2500, (k/1000)*e <=7/200. Return signed w'=kw/1000 and scaled exact metrics. Proposed research caps, not owner-approved production settings. Common scaling preserves relative weights; not an equal-risk or return optimizer. The tail statistic is a sample estimate, not a future loss bound.

## Invariants and proof obligations
- PRISK-I1: 0<=k<=1000, no sign reversal or amplification, no position from zero.
- PRISK-I2: gross <=1; absolute weights <=1666/10000.
- PRISK-I3: model variance <=1/2500; empirical tail statistic <=7/200.
- PRISK-I4: deterministic maximal grid point; invalid input returns Left.
- PRISK-I5: no future or stale row admitted on supplied clocks; no live effects.

Proof sketch (exact rational domain): C is PSD because z^T C z=sum of squared centered projected returns/59>=0. D is PSD, hence S is PSD. e,g,m are nonnegative. Each inequality is downward closed on nonnegative k; k=0 is feasible. Binary search maintains a feasible lower bound and an upper bound on the greatest feasible index, reduces the integer interval and terminates at the maximal feasible point. Common scaling proves I1; substitution proves I2/I3. Row guards establish I5 only on supplied metadata. No proof of exchange behavior, true availability, financial return, floating conversion or concurrent admission. No solver receipt generated.

## Evidence ledger
| ID | Implementation | Evidence | Status |
|---|---|---|---|
| PRISK-I1..I4 | Trader.PortfolioRisk.allocate | PortfolioRiskMain synthetic assertions; algebra above | Authored; Haskell execution pending |
| PRISK-I5 | row guards; selectionRequest | negative cases | Partial; authenticated ingestion and adapter tests pending |
| PRISK-OPS | none (read-only) | no execution import | No live integration; reservations and reconciliation pending |
| PRISK-ECON | registered Binance research | development replay and prospective protocol | No adoption evidence |

Prospective validation must archive contemporaneous data/inputs and output before outcomes, with immutable content identity, record missing decisions rather than backfill, and independently reconcile costs and actual exposures. Do not inspect existing protected research holdouts. No automatic enforcement or merge.

References: Markowitz (1952), Portfolio Selection, doi:10.1111/j.1540-6261.1952.tb01525.x; Ledoit & Wolf (2004), A well-conditioned estimator for large-dimensional covariance matrices, doi:10.1016/S0047-259X(03)00096-4 (fixed shrinkage is a simplified implementation, not their fitted estimator); Rockafellar & Uryasev (2000), Optimization of Conditional Value-at-Risk, doi:10.21314/JOR.2000.038.

## Historical evidence update
91 development decisions evaluated using an independent exhaustive exact-integer reference; Haskell cross-check fixtures authored but not executed. See research-notes/portfolio-risk-v1-2026-11-30/README.md. The prospective capture executable and script are research-only and unexecuted. The formal registry and Cabal changes require source-lock regeneration and a fresh full formal run; existing receipts remain historical, not rewritten as if re-executed.

## Qualification follow-up (2026-11-30)
The first CI run compiled the research executable but failed formatting and source-lock preflight. The risk module and CLI are now built by a standalone local Cabal package under haskell/research; the production trader.cabal and reviewed application inventory are restored unchanged. The new package uses the existing Trader.PortfolioSelection source via ../app, not a duplicated selector. A scoped Z3/grid harness is authored; it has not been executed yet. Canonical receipt changes are deterministic source-digest projections only, pending independent full CI reproduction; no solver outputs, obligations or historic financial evidence are promoted. No live path is connected.

## Reproduction follow-up (2026-12-24)
Ledger update; earlier sections are kept as written. PRISK-I1..I4: the Haskell suite and the scoped lemma harness executed and passed in CI on 2026-12-01 at e6019bea (runs 46581264899 and 46581264834), so "Haskell execution pending" and "not been executed yet" no longer hold. scripts/research/portfolio_risk_replay_v1.py recomputes the 91 historical scale pairs by exhaustive exact grid scan and the development report from the committed closes, and compares them with the committed files and the Haskell fixture. This is agreement between three implementations on exposed data, not a refinement proof. PRISK-I5: test/portfolio_risk_v1_test.py rehearses the collector offline (window, launch slot, grid, lateness, duplicate and failure cases); authenticated ingestion remains an assumption. PRISK-ECON: unchanged, no adoption evidence, and no prospective decision has been captured in this repository as of this date. No live path is connected.

## Prospective window closed (2026-12-31)
Ledger update; earlier sections are kept as written. PRISK-ECON: final for v1, no adoption evidence. The registered 2026-12-02 to 2027-01-19 window was closed by the owner on 2026-12-31 with no decision captured; 30 of its 49 days were already missing under the no-backfill rule and the remaining 19 will not be collected. No prospective outcome was inspected, so the closure does not depend on results. PRISK-I5: the collector was only ever rehearsed offline; it must not be run for this registration. PRISK-I1..I4 are unchanged. No live path is connected.
