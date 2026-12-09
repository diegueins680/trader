-- Run via verify_ranked_candles.py against the reviewed source revision.
module Main (main) where

import Control.Monad (forM_, unless)
import Data.Int (Int64)
import GHC.Float (castDoubleToWord64, castWord64ToDouble)
import Trader.BinanceIntervals (binanceIntervals)
import Trader.LiveOrderIntent
import Trader.NeuralGovernor
import Trader.Test.NeuralGovernorRollout (neuralGovernorRolloutSuite)

check :: String -> Bool -> IO ()
check label ok = unless ok (fail label)

checkRanks :: IO ()
checkRanks = forM_ [(a, b) | a <- ranks, b <- ranks] $ \(a, b) ->
    check "rank ordering" (compare (leaderboardRankPriority a) (leaderboardRankPriority b) == expected a b)
  where
    ranks = Nothing : map Just [minBound, -1, 0, 1, 2, maxBound]
    expected (Just a) (Just b) | a > 0 && b > 0 = compare a b
    expected (Just a) _ | a > 0 = LT
    expected _ (Just b) | b > 0 = GT
    expected _ _ = EQ

-- Five timestamps, used only in order comparisons. Every weak ordering
-- (including ties) embeds into [0..4]. The helper never does arithmetic.
checkHandoffs :: IO ()
checkHandoffs = do
    let clocks = [0 .. 4] :: [Int64]
        sides = [-1, 0, 1]
    forM_ [(a, b, c, d, e) | a <- clocks, b <- clocks, c <- clocks, d <- clocks, e <- clocks] $
        \(elected, candle, now, close, expiry) ->
            forM_ [(p, l, s) | p <- sides, l <- sides, s <- sides] $ \(p, l, s) -> do
                let ready = p /= 0 && max elected close <= candle && max candle now < expiry
                    requested = if p == 1 then l else s
                    expected = if ready then Just (if p == requested then p else 0) else Nothing
                check "ranked handoff" (rankedExitTarget elected candle now p (RankedVote close expiry l s) == expected)

checkFloatingPoint :: IO ()
checkFloatingPoint = do
    let cfg = defaultNeuralGovernorConfig
        features = NeuralGovernorFeatures Nothing Nothing Nothing Nothing Nothing 0 0 Nothing 0 1 1 False 0 0 0
        loss = 1 - 99 / 100 :: Double
        fee = castWord64ToDouble (1 + castDoubleToWord64 loss)
        ctx = CandleDecisionContext features 1 False fee 0 False
        result = neuralGovernorObserveCandle cfg (initNeuralGovernorState cfg) ctx 1 100 99
    case ngsLastCandle result of
        Nothing -> fail "missing candle feedback"
        Just f -> do
            let best = cfLong f
                worst = cfFlat f
                mid = best / 2 + worst / 2
            check "binary64 midpoint witness" (best > worst && neuralGovernorReward cfg (best - mid) == Just 0)
            let targets = candleRewardTargets cfg f
            check "adjacent returns retain their reward signs" (lookup 1 targets > Just 0 && maybe False (< 0) (lookup 0 targets))
            let tiny = castWord64ToDouble 1
                extreme = CandleFeedback 1 0 tiny Nothing
            check "subnormal separation and penalty" (candleRewardTargets cfg{ngcLossPenaltyScale = tiny} extreme == [(0, -tiny), (1, tiny)])
            check "zero penalty" (candleRewardTargets cfg{ngcLossPenaltyScale = 0} extreme == [(0, 0), (1, tiny)])
            check "subnormal tie" (candleRewardTargets cfg (CandleFeedback 1 tiny tiny Nothing) == [(0, 0), (1, 0)])
            check "nonfinite observations" (null (candleRewardTargets cfg (CandleFeedback 1 0 (1 / 0) Nothing)))

main :: IO ()
main = do
    checkRanks
    checkHandoffs
    let supported = words "1m 3m 5m 15m 30m 1h 2h 4h 6h 8h 12h 1d 3d 1w 1M"
    check "interval roster" (binanceIntervals == supported)
    forM_ supported $ \primary ->
        check "shadow interval complement" (length (filter (/= primary) binanceIntervals) == 14)
    mapM_ snd neuralGovernorRolloutSuite
    checkFloatingPoint
    putStrLn "PASS: rank classes, 84,375 handoff cases, 15 interval partitions and governor regression suite"
