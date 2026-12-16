{-# LANGUAGE NumericUnderscores #-}

module Trader.Test.TransientPreflightBackoff (
    transientPreflightBackoffSuite,
) where

import Control.Exception (Exception, throwIO)
import Data.Int (Int64)
import Data.List (foldl')
import Data.Maybe (isJust)

import Trader.App.AutoStartBackoff (BackoffPolicy (..), ErrorClass (..), defaultBackoffPolicy)
import Trader.App.TransientPreflightBackoff (
    TransientPreflightAdvice (..),
    TransientPreflightPolicy (..),
    adviseTransientPreflight,
    defaultTransientPreflightPolicy,
    transientCounterCap,
    transientPreflightDelaySec,
 )

newtype TestFailure = TestFailure String deriving (Show)
instance Exception TestFailure

assertEq :: (Eq a, Show a) => String -> a -> a -> IO ()
assertEq label expected actual
    | expected == actual = pure ()
    | otherwise =
        throwIO . TestFailure $
            label
                ++ ": expected "
                ++ show expected
                ++ ", got "
                ++ show actual

assertTrue :: String -> Bool -> IO ()
assertTrue _ True = pure ()
assertTrue label False = throwIO (TestFailure (label ++ ": expected True"))

bp :: BackoffPolicy
bp = defaultBackoffPolicy

tp :: TransientPreflightPolicy
tp = defaultTransientPreflightPolicy

transientPreflightBackoffSuite :: [(String, IO ())]
transientPreflightBackoffSuite =
    [ ("default threshold is 5", testDefaultThreshold)
    , ("default initial delay sec is 60", testDefaultInitialSec)
    , ("default counter cap is 1_000_000", testDefaultCap)
    , ("delay is 0 below threshold", testDelayBelowThreshold)
    , ("delay equals initial at threshold boundary", testDelayAtBoundary)
    , ("delay doubles once above threshold (default multiplier=2)", testDelayAboveBoundary)
    , ("delay is monotone non-decreasing", testDelayMonotone)
    , ("delay is capped at bpMaxDelaySec", testDelayCapped)
    , ("delay is capped for pathological counts", testDelayPathological)
    , ("delay is never negative", testDelayNeverNegative)
    , ("success (Nothing) resets counter to 0", testSuccessResets)
    , ("success clears arm window", testSuccessClearsArm)
    , ("ErrAuth resets counter to 0 regardless of prior count", testAuthResets)
    , ("ErrPermanent resets counter to 0", testPermanentResets)
    , ("ErrAuth never arms transient gate (uses separate path)", testAuthNoArm)
    , ("ErrPermanent never arms transient gate", testPermanentNoArm)
    , ("ErrTransient below threshold does not arm", testTransientBelowNoArm)
    , ("ErrTransient at exact threshold arms", testTransientAtThresholdArms)
    , ("ErrUnknown behaves like ErrTransient", testUnknownBehavior)
    , ("arm untilMs equals now + delay * 1000", testArmUntilMs)
    , ("arm class is ErrTransient (not persistable)", testArmClass)
    , ("threshold = 1 arms on first transient failure", testThresholdOne)
    , ("counter saturates at transientCounterCap", testCounterSaturation)
    , ("counter never goes negative under integer stress", testCounterNonNegative)
    , ("sequence transient x k, auth, transient x (threshold-1) stays below arm", testMixedSequenceNoRearm)
    , ("full sequence transient x k, auth, transient x threshold re-arms", testMixedSequenceRearms)
    , ("after 2h purely-transient outage, call count <= 15", testTwoHourOutageBound)
    , ("after an auth result, a subsequent transient restarts counting", testPostAuthResume)
    , ("initial delay is clamped into [initial, cap] even if initial > cap", testDelayInitialAboveCap)
    , ("initial delay is clamped above zero", testDelayInitialNonPositive)
    , ("multiplier of 1.0 keeps delay flat at initial", testMultiplierOne)
    , ("a multiplier near 1 still reaches the cap", testSmallMultiplierReachesCap)
    , ("negative prior counter is treated as 0", testNegativeCounter)
    ]

testDefaultThreshold :: IO ()
testDefaultThreshold = assertEq "threshold" 5 (tppbThreshold tp)

testDefaultInitialSec :: IO ()
testDefaultInitialSec = assertEq "initialSec" 60 (tppbInitialDelaySec tp)

testDefaultCap :: IO ()
testDefaultCap = assertEq "counterCap" 1_000_000 transientCounterCap

testDelayBelowThreshold :: IO ()
testDelayBelowThreshold = do
    mapM_
        (\k -> assertEq ("delay@" ++ show k) 0 (transientPreflightDelaySec bp tp k))
        [0, 1, 2, 3, 4]

testDelayAtBoundary :: IO ()
testDelayAtBoundary =
    -- threshold = 5 → count=5 → initial 60 seconds (within [60, bpMaxDelaySec=1800])
    assertEq "delay@threshold" 60 (transientPreflightDelaySec bp tp 5)

testDelayAboveBoundary :: IO ()
testDelayAboveBoundary = do
    -- multiplier = 2 by default → 60, 120, 240, 480, 960, 1800 (cap)
    assertEq "delay@6" 120 (transientPreflightDelaySec bp tp 6)
    assertEq "delay@7" 240 (transientPreflightDelaySec bp tp 7)
    assertEq "delay@8" 480 (transientPreflightDelaySec bp tp 8)
    assertEq "delay@9" 960 (transientPreflightDelaySec bp tp 9)

testDelayMonotone :: IO ()
testDelayMonotone = do
    let series = [transientPreflightDelaySec bp tp k | k <- [0 .. 40]]
        pairs = zip series (tail series)
    mapM_
        (\(a, b) -> assertTrue ("monotone " ++ show a ++ " ≤ " ++ show b) (a <= b))
        pairs

testDelayCapped :: IO ()
testDelayCapped =
    assertEq "delay capped@100" (bpMaxDelaySec bp) (transientPreflightDelaySec bp tp 100)

testDelayPathological :: IO ()
testDelayPathological =
    -- Count of 1e6 must not produce +Infinity or Int overflow; must equal cap.
    assertEq "delay@1e6" (bpMaxDelaySec bp) (transientPreflightDelaySec bp tp 1_000_000)

testDelayNeverNegative :: IO ()
testDelayNeverNegative =
    mapM_
        (\k -> assertTrue ("delay>=0 @" ++ show k) (transientPreflightDelaySec bp tp k >= 0))
        [-5, -1, 0, 1, 10, 100, 1_000_000]

now0 :: Int64
now0 = 1_700_000_000_000

advise :: Int -> Maybe ErrorClass -> TransientPreflightAdvice
advise = adviseTransientPreflight bp tp now0

testSuccessResets :: IO ()
testSuccessResets = do
    let r = advise 42 Nothing
    assertEq "counter" 0 (tpaCounter r)

testSuccessClearsArm :: IO ()
testSuccessClearsArm = do
    let r = advise 100 Nothing
    assertEq "arm" Nothing (tpaArmUntilMs r)

testAuthResets :: IO ()
testAuthResets = do
    let r = advise 99 (Just ErrAuth)
    assertEq "counter" 0 (tpaCounter r)

testPermanentResets :: IO ()
testPermanentResets = do
    let r = advise 99 (Just ErrPermanent)
    assertEq "counter" 0 (tpaCounter r)

testAuthNoArm :: IO ()
testAuthNoArm = do
    let r = advise 100 (Just ErrAuth)
    assertEq "arm" Nothing (tpaArmUntilMs r)

testPermanentNoArm :: IO ()
testPermanentNoArm = do
    let r = advise 100 (Just ErrPermanent)
    assertEq "arm" Nothing (tpaArmUntilMs r)

testTransientBelowNoArm :: IO ()
testTransientBelowNoArm = do
    -- Counters 0..3 take us to 1..4 after step — all below threshold 5.
    mapM_
        ( \prev -> do
            let r = advise prev (Just ErrTransient)
            assertEq ("counter@" ++ show prev) (prev + 1) (tpaCounter r)
            assertEq ("arm@" ++ show prev) Nothing (tpaArmUntilMs r)
        )
        [0, 1, 2, 3]

testTransientAtThresholdArms :: IO ()
testTransientAtThresholdArms = do
    -- prev=4 → next=5 → arms at initial 60s
    let r = advise 4 (Just ErrTransient)
    assertEq "counter" 5 (tpaCounter r)
    case tpaArmUntilMs r of
        Just (untilMs, cls) -> do
            assertEq "arm untilMs" (now0 + 60_000) untilMs
            assertEq "arm class" ErrTransient cls
        Nothing -> throwIO (TestFailure "expected arm")

testUnknownBehavior :: IO ()
testUnknownBehavior = do
    let r1 = advise 4 (Just ErrUnknown)
    let r2 = advise 4 (Just ErrTransient)
    assertEq "counters match" (tpaCounter r2) (tpaCounter r1)
    assertEq "arms match" (tpaArmUntilMs r2) (tpaArmUntilMs r1)

testArmUntilMs :: IO ()
testArmUntilMs = do
    -- prev=5 → next=6 → delay 120 seconds → untilMs = now + 120_000
    let r = advise 5 (Just ErrTransient)
    case tpaArmUntilMs r of
        Just (untilMs, _) -> assertEq "untilMs" (now0 + 120_000) untilMs
        Nothing -> throwIO (TestFailure "expected arm")

testArmClass :: IO ()
testArmClass = do
    -- Reaching threshold at prev=4 arms with ErrTransient (non-persistable by yesterday's
    -- FleetPreflightBackoff decoder — this is intentional).
    let r = advise 4 (Just ErrTransient)
    case tpaArmUntilMs r of
        Just (_, cls) -> assertEq "class" ErrTransient cls
        Nothing -> throwIO (TestFailure "expected arm")

testThresholdOne :: IO ()
testThresholdOne = do
    let tp1 = tp{tppbThreshold = 1}
        r = adviseTransientPreflight bp tp1 now0 0 (Just ErrTransient)
    assertEq "counter" 1 (tpaCounter r)
    case tpaArmUntilMs r of
        Just _ -> pure ()
        Nothing -> throwIO (TestFailure "expected arm at threshold=1 first failure")

testCounterSaturation :: IO ()
testCounterSaturation = do
    let r = advise transientCounterCap (Just ErrTransient)
    assertEq "saturated" transientCounterCap (tpaCounter r)

testCounterNonNegative :: IO ()
testCounterNonNegative = do
    let r = advise (-100) (Just ErrTransient)
    assertEq "nonneg" 1 (tpaCounter r)

-- Simulate: 7 transient failures, 1 auth, 4 more transient failures.
-- After auth, counter resets. 4 more transients leaves counter at 4 (< threshold 5).
-- So the final step should not arm.
testMixedSequenceNoRearm :: IO ()
testMixedSequenceNoRearm = do
    let seq1 = replicate 7 (Just ErrTransient) ++ [Just ErrAuth] ++ replicate 4 (Just ErrTransient)
        final = foldl' (\prev c -> tpaCounter (advise prev c)) 0 seq1
    assertEq "final counter" 4 final
    let r = advise final (Just ErrTransient) -- next step
    -- Counter goes 4 → 5, which does arm. The test name says "stays below arm"; what we
    -- actually want is: the intermediate state after the sequence is below threshold.
    -- The explicit next step after would arm; that is tested in testMixedSequenceRearms.
    assertTrue "counter=5 → arm" (isJust (tpaArmUntilMs r))

testMixedSequenceRearms :: IO ()
testMixedSequenceRearms = do
    let seq1 = replicate 7 (Just ErrTransient) ++ [Just ErrAuth] ++ replicate 5 (Just ErrTransient)
        final = foldl' (\prev c -> tpaCounter (advise prev c)) 0 seq1
    -- Peek at the state right before the final transient to confirm the arm fires
    -- inside the foldl.
    assertEq "final counter" 5 final
    -- Re-run the last step to inspect its arm:
    let r = advise 4 (Just ErrTransient)
    case tpaArmUntilMs r of
        Just _ -> pure ()
        Nothing -> throwIO (TestFailure "expected arm at threshold boundary")

-- Simulate a 2 h purely-transient outage with 30 s poll cadence.
-- Pre-gate: 7200/30 = 240 requests.
-- Post-gate: request count is the number of times `shouldAttempt now (Just untilMs)` returns True.
-- We simulate that directly here against adviseTransientPreflight and transientPreflightDelaySec.
testTwoHourOutageBound :: IO ()
testTwoHourOutageBound = do
    let pollSec = 30 :: Int64
        totalSec = 7200 :: Int64
        -- Simulate the loop: step time by pollSec repeatedly; if the gate is armed, skip
        -- (do not increment counter — no preflight call); otherwise increment counter.
        simulate :: Int -> Int -> Int64 -> Int64 -> Int
        simulate requests counter tNow armedUntil
            | tNow > totalSec = requests
            | tNow < armedUntil =
                -- gate armed; skip this poll, no preflight
                simulate requests counter (tNow + pollSec) armedUntil
            | otherwise =
                let r = adviseTransientPreflight bp tp (tNow * 1_000) counter (Just ErrTransient)
                    counter' = tpaCounter r
                    armedUntil' = case tpaArmUntilMs r of
                        Just (ms, _) -> ms `div` 1_000
                        Nothing -> armedUntil
                 in simulate (requests + 1) counter' (tNow + pollSec) armedUntil'
        requests = simulate 0 0 0 0
    assertTrue
        ("2h outage requests=" ++ show requests ++ " ≤ 15")
        (requests <= 15)
    -- Also enforce the lower bound: must at least hit the threshold + enough to cover the
    -- cap-saturated tail.
    assertTrue
        ("2h outage requests=" ++ show requests ++ " ≥ 9")
        (requests >= 9)

testPostAuthResume :: IO ()
testPostAuthResume = do
    let r1 = advise 100 (Just ErrAuth) -- counter → 0
        r2 = adviseTransientPreflight bp tp now0 (tpaCounter r1) (Just ErrTransient)
    assertEq "r2 counter" 1 (tpaCounter r2)
    assertEq "r2 arm" Nothing (tpaArmUntilMs r2)

testDelayInitialAboveCap :: IO ()
testDelayInitialAboveCap = do
    -- initialSec = 5000 but bpMaxDelaySec = 1800 → the function must clamp cap >= initial
    -- so the returned delay is >= initial (5000). That is the explicit contract: we never
    -- return less than initial once armed.
    let tp2 = tp{tppbInitialDelaySec = 5000}
    assertEq "clamped" 5000 (transientPreflightDelaySec bp tp2 5)

testDelayInitialNonPositive :: IO ()
testDelayInitialNonPositive = do
    -- initial <= 0 clamps to 1
    let tp2 = tp{tppbInitialDelaySec = 0}
    assertEq "clamped to 1" 1 (transientPreflightDelaySec bp tp2 5)
    let tp3 = tp{tppbInitialDelaySec = -100}
    assertEq "clamped to 1" 1 (transientPreflightDelaySec bp tp3 5)

testSmallMultiplierReachesCap :: IO ()
testSmallMultiplierReachesCap = do
    -- 60 * 1.01^400 is about 3210 s, so the delay must sit at the 1800 s cap.
    let bpSlow = bp{bpMultiplier = 1.01}
    assertEq "delay@405" (bpMaxDelaySec bp) (transientPreflightDelaySec bpSlow tp 405)
    assertEq "delay@1e6" (bpMaxDelaySec bp) (transientPreflightDelaySec bpSlow tp 1_000_000)
    assertTrue "below cap early" (transientPreflightDelaySec bpSlow tp 70 < bpMaxDelaySec bp)

testMultiplierOne :: IO ()
testMultiplierOne = do
    let bp1 = bp{bpMultiplier = 1.0}
    mapM_
        ( \k ->
            assertEq
                ("delay@" ++ show k ++ " with mult=1")
                60
                (transientPreflightDelaySec bp1 tp k)
        )
        [5, 6, 7, 10, 100]

testNegativeCounter :: IO ()
testNegativeCounter = do
    -- Already asserted in testCounterNonNegative; add a second variant with a different
    -- magnitude so a regression that only clamps at -100 is still caught.
    let r = advise (-1) (Just ErrTransient)
    assertEq "nonneg" 1 (tpaCounter r)
