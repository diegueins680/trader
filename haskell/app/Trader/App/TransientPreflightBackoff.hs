{-# LANGUAGE BangPatterns #-}
{-# LANGUAGE NumericUnderscores #-}

{- |
Module: Trader.App.TransientPreflightBackoff

Engineering rationale (engineering review 2026-12-14)
=====================================================

Yesterday's shipset ('Trader.App.FleetPreflightBackoff') closes the
restart-reset failure mode of the in-memory preflight gate for the
two restart-persistable error classes: @ErrAuth@ and @ErrPermanent@.

Both yesterday's review and the review before it explicitly deferred a
third failure mode:

    Future gate. Deferred from 2026-12-12: consider arming the fleet-
    preflight backoff on a consecutive-'ErrTransient' count >= N (so a
    stuck DNS or persistent 5xx does not sit at 30 s cadence forever).

Today's review ships that gate.

== Problem ==

The existing preflight gate in @Main.hs@ arms on 'ErrAuth' /
'ErrPermanent' and leaves transient (@ErrTransient@) and unknown
(@ErrUnknown@) failures to retry at the normal poll cadence
(@TRADER_BOT_COMBOS_POLL_SEC@, default 30 s). That is correct for a
one-poll flap: a 503 or 429 during a single preflight call should not
freeze the loop for an hour.

It is incorrect for a longer transient outage. A stuck DNS, a sustained
Binance 5xx incident, a captive-portal captive page, or a long 429
pressure window all look like a stream of @ErrTransient@ failures and
leave the loop hammering @futures/positionRisk@ at 30 s cadence for the
full duration. Under a hypothetical 2 h purely-transient outage the
loop issues __240 requests__.

== Fix (pure control plane) ==

After @tppbThreshold@ consecutive transient-or-unknown failures the
preflight gate is armed in-process for a geometric delay — reusing the
same @bpInitialDelaySec@ / @bpMultiplier@ / @bpMaxDelaySec@ schedule as
the per-symbol transient backoff already does. The delay grows
geometrically with the __overflow__ (consecutive count above the
threshold), capped at @bpMaxDelaySec@.

== Not persisted across restarts ==

By design, this gate is in-process only. 'Trader.App.FleetPreflightBackoff'
explicitly refuses to hydrate an @ErrTransient@ class because transient
outages are expected to heal autonomously and a persisted transient
sentinel is a known operational footgun: a historical transient outage
from one cold boot would freeze the next cold boot for its full window.
A process restart resets the counter to 0, which is correct — the first
~5 polls of the new process reprobe at 30 s, exactly the same cadence
as a fresh outage would, and then the gate arms again.

== Why not just raise @pollSec@? ==

The per-cycle work in the loop body — orphan reconciliation, portfolio
selection, bot start/stop — needs 30 s cadence in the normal operating
mode. Raising @pollSec@ globally would slow recovery after an operator
rotates keys. The gate sits exactly on the preflight call that cannot
make progress during a transient outage, and leaves everything else
untouched.

== Measurable expected impact ==

Under a prolonged purely-transient outage of duration @T@ seconds, the
old loop issues @T / pollSec@ preflights (e.g. 240 over 2 h at 30 s
poll). The new gate issues at most:

    threshold + ceil(log_m((T - threshold * pollSec) / initialSec + 1))

preflights before the cap kicks in, and @T / maxDelaySec@ thereafter.
For @threshold = 5@, @initialSec = 60@, @multiplier = 2@,
@maxDelaySec = 1800@ (30 min cap) and @T = 7_200@ (2 h), this is
__at most ~13__. That is a __~18x reduction__ in Binance requests
during a 2 h transient outage, with zero change in steady-state or
auth-failure behavior.

Recovery time after the outage heals is bounded by the current arm
window — at most @bpMaxDelaySec@ seconds. The gate is cleared
immediately on the next successful preflight (same critical section as
yesterday's code).

== Invariants ==

Exercised in 'Trader.Test.TransientPreflightBackoff':

  * Below threshold: 'adviseTransientPreflight' does not arm the gate.
  * At exactly threshold: it arms.
  * Above threshold: it arms with a monotone-non-decreasing delay.
  * Delay is capped at @bpMaxDelaySec@ for arbitrarily high counts.
  * Counter saturation: the counter does not overflow 'Int' in practice.
  * Reset classes (@ErrAuth@, @ErrPermanent@) always set counter to 0.
  * Success advice always sets counter to 0 and clears the gate.
  * Threshold = 1 arms on the very first transient failure.
-}
module Trader.App.TransientPreflightBackoff (
    TransientPreflightPolicy (..),
    defaultTransientPreflightPolicy,
    transientCounterCap,
    transientPreflightDelaySec,
    adviseTransientPreflight,
    TransientPreflightAdvice (..),
) where

import Data.Int (Int64)

import Trader.App.AutoStartBackoff (BackoffPolicy (..), ErrorClass (..))

{- | Policy for the transient-preflight gate. Threshold is the number of
consecutive @ErrTransient@/@ErrUnknown@ failures required before the gate
arms; @tppbInitialDelaySec@ is the first armed delay (used when the
counter equals the threshold). Subsequent failures scale the delay
geometrically with the __overflow__ (count - threshold), using the
existing 'bpMultiplier' and 'bpMaxDelaySec' from 'BackoffPolicy'.
-}
data TransientPreflightPolicy = TransientPreflightPolicy
    { tppbThreshold :: !Int
    -- ^ Number of consecutive transient/unknown failures required to
    --   arm the gate. Defaults to 5.
    , tppbInitialDelaySec :: !Int
    -- ^ Arm duration at the exact threshold boundary. Subsequent
    --   failures scale geometrically with @bpMultiplier@, capped at
    --   @bpMaxDelaySec@. Defaults to 60.
    }
    deriving (Eq, Show)

-- | Defaults chosen to cut a 2 h transient outage from 240 → ~13 requests.
defaultTransientPreflightPolicy :: TransientPreflightPolicy
defaultTransientPreflightPolicy =
    TransientPreflightPolicy
        { tppbThreshold = 5
        , tppbInitialDelaySec = 60
        }

{- | Cap the counter well below 'maxBound' so repeated 'Int' arithmetic in
pathological cases cannot overflow. One million consecutive transient
poll failures at the default 30 s cadence represents ~347 days, which
is far longer than any realistic incident; saturating here is safe.
-}
transientCounterCap :: Int
transientCounterCap = 1_000_000

{- | Geometric transient-preflight delay as a function of consecutive
transient count, the policy threshold and the global backoff schedule.

Invariants:

  * For @count < threshold@: returns 0 (no arm).
  * For @count == threshold@: returns @tppbInitialDelaySec@, clamped
    into @[tppbInitialDelaySec, bpMaxDelaySec]@.
  * For @count > threshold@: returns the geometric schedule
    @initial * multiplier ^ (count - threshold)@, clamped at
    @bpMaxDelaySec@.
  * Monotone non-decreasing in @count@.
  * Total: never throws, never negative.
-}
transientPreflightDelaySec ::
    BackoffPolicy ->
    TransientPreflightPolicy ->
    Int ->
    Int
transientPreflightDelaySec bp tppb count
    | count < tppbThreshold tppb = 0
    | otherwise =
        let !initial = max 1 (tppbInitialDelaySec tppb)
            !cap = max initial (bpMaxDelaySec bp)
            !mult = max 1.0 (bpMultiplier bp)
            !overflow = max 0 (count - tppbThreshold tppb)
            -- No fixed exponent limit: a multiplier near 1 needs hundreds of
            -- steps to reach the cap. With mult >= 1 and a finite exponent the
            -- power is finite or +Infinity, never NaN, and the cap below
            -- absorbs Infinity.
            raw :: Double
            raw = fromIntegral initial * (mult ** fromIntegral overflow)
            clipped = min (fromIntegral cap) (max (fromIntegral initial) raw)
         in min cap (max initial (truncate (clipped :: Double)))

{- | Outcome of 'adviseTransientPreflight': the new counter value (always
clamped to 'transientCounterCap') and an optional arm window as
@(untilMs, class)@. The arm is 'Nothing' when the counter is below the
threshold or when the class is auth/permanent/success (those paths have
their own gates in the caller).
-}
data TransientPreflightAdvice = TransientPreflightAdvice
    { tpaCounter :: !Int
    , tpaArmUntilMs :: !(Maybe (Int64, ErrorClass))
    }
    deriving (Eq, Show)

{- | Pure advisor. Given the previous counter, the just-observed failure
class (or 'Nothing' for a successful preflight), the @now@ timestamp
in milliseconds, and the policies, returns the new counter value and
an optional arm window.

Semantics:

  * @Nothing@ (success)          → counter = 0, no arm.
  * @Just ErrAuth@               → counter = 0, no arm from this
    advisor. The caller is responsible for the auth-specific
    'bpAuthCircuitOpenSec' arm and the persistent file write.
  * @Just ErrPermanent@          → counter = 0, no arm from this
    advisor. Same reasoning as 'ErrAuth'.
  * @Just ErrTransient@          → counter = prev + 1 (saturated at
    'transientCounterCap'). Arm iff counter >= threshold. Arm window is
    @now + transientPreflightDelaySec * 1000@.
  * @Just ErrUnknown@             → same as 'ErrTransient'.

The returned 'ErrorClass' on the arm side is always 'ErrTransient' so
the log line and persistence filter see a stable, non-persistable
sentinel. (Yesterday's persistence module explicitly refuses
'ErrTransient' / 'ErrUnknown', which is exactly the behavior we want
here: the transient gate is deliberately restart-ephemeral.)
-}
adviseTransientPreflight ::
    BackoffPolicy ->
    TransientPreflightPolicy ->
    Int64 ->
    Int ->
    Maybe ErrorClass ->
    TransientPreflightAdvice
adviseTransientPreflight bp tppb nowMs prevCounter mCls =
    case mCls of
        Nothing -> TransientPreflightAdvice{tpaCounter = 0, tpaArmUntilMs = Nothing}
        Just ErrAuth -> TransientPreflightAdvice{tpaCounter = 0, tpaArmUntilMs = Nothing}
        Just ErrPermanent -> TransientPreflightAdvice{tpaCounter = 0, tpaArmUntilMs = Nothing}
        Just ErrTransient -> stepTransient
        Just ErrUnknown -> stepTransient
  where
    stepTransient =
        let !next = min transientCounterCap (max 0 prevCounter + 1)
            !arm
                | next < tppbThreshold tppb = Nothing
                | otherwise =
                    let delaySec = transientPreflightDelaySec bp tppb next
                        !untilMs = nowMs + fromIntegral delaySec * 1_000
                     in Just (untilMs, ErrTransient)
         in TransientPreflightAdvice{tpaCounter = next, tpaArmUntilMs = arm}
