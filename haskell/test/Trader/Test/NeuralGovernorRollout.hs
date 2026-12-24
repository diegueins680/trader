module Trader.Test.NeuralGovernorRollout (
    neuralGovernorRolloutSuite,
) where

import qualified Data.Aeson as Aeson
import Data.List (foldl')
import Data.Maybe (fromMaybe, isJust, isNothing)

import Trader.LiveOrderIntent (RankedVote (..), leaderboardRankPriority, rankedExitTarget)
import Trader.MarketDataIntegrity (marketDataContinuationIssue, nextMarketOpenTime)
import Trader.NeuralGovernor (
    CandleDecisionContext (..),
    CandleFeedback (..),
    NeuralGovernorConfig (..),
    NeuralGovernorDecision (..),
    NeuralGovernorFeatures (..),
    NeuralGovernorPendingEntry (..),
    NeuralGovernorRolloutMode (..),
    NeuralGovernorState (..),
    defaultNeuralGovernorConfig,
    initNeuralGovernorState,
    neuralGovernorCounterfactualAdvantage,
    neuralGovernorDecide,
    neuralGovernorHoldReason,
    neuralGovernorObserveCandle,
    neuralGovernorObserveTrade,
    neuralGovernorOpenBlockReason,
    neuralGovernorSizingMultiplier,
 )

neuralGovernorRolloutSuite :: [(String, IO ())]
neuralGovernorRolloutSuite =
    [ ("shadow mode reports candidates without changing orders", testShadowDoesNotEnforce)
    , ("observe mode trains without producing policy candidates", testObserveOnly)
    , ("enforce mode promotes only after counterfactual evidence", testPromotionGate)
    , ("closed candles train action preferences independently of promotion", testCandleLearning)
    , ("ranked decisions respect candle times and position ownership", testRankedIntent)
    , ("calendar candles include leap February", testMonthlyCandles)
    , ("enforced policy automatically rolls back after underperformance", testAutomaticRollback)
    ]

baseFeatures :: NeuralGovernorFeatures
baseFeatures =
    NeuralGovernorFeatures
        { ngfVolatility = Just 0.2
        , ngfConfidence = Just 0.7
        , ngfTrendProbability = Just 0.7
        , ngfMeanReversionProbability = Just 0.2
        , ngfHighVolProbability = Just 0.1
        , ngfDrawdown = 0
        , ngfLossStreak = 0
        , ngfRollingLoss = Just 0
        , ngfDirection = 1
        , ngfBasePositionSize = 1
        , ngfMarketGovernorMultiplier = 1
        , ngfMarketGovernorBlocked = False
        , ngfSymbolFeature = 0.1
        , ngfMethodFeature = 0.2
        , ngfIntervalFeature = 0.3
        }

testShadowDoesNotEnforce :: IO ()
testShadowDoesNotEnforce = do
    let cfg =
            defaultNeuralGovernorConfig
                { ngcRolloutMode = NeuralGovernorShadow
                , ngcMinTrades = 0
                , ngcOpenScoreFloor = 1
                }
        decision = neuralGovernorDecide cfg (initNeuralGovernorState cfg) baseFeatures
    expectTrue "shadow decision is ready" (ngdReady decision)
    expectTrue "shadow decision is not enforced" (not (ngdEnforced decision))
    expectTrue "shadow preserves the candidate open block" (isJust (ngdOpenBlockReason decision))
    expectTrue "shadow cannot block the actual open" (isNothing (neuralGovernorOpenBlockReason decision))
    expectNear "shadow cannot resize the actual order" 1 (neuralGovernorSizingMultiplier decision)

testObserveOnly :: IO ()
testObserveOnly = do
    let cfg =
            defaultNeuralGovernorConfig
                { ngcRolloutMode = NeuralGovernorObserve
                , ngcMinTrades = 0
                , ngcOpenScoreFloor = 1
                , ngcHoldScoreFloor = -1
                }
        decision = neuralGovernorDecide cfg (initNeuralGovernorState cfg) baseFeatures
    expectTrue "observe decision is ready" (ngdReady decision)
    expectTrue "observe has no candidate open block" (isNothing (ngdOpenBlockReason decision))
    expectTrue "observe has no candidate hold override" (isNothing (ngdHoldReason decision))
    expectTrue "observe cannot affect actual holds" (isNothing (neuralGovernorHoldReason decision))

promotionConfig :: NeuralGovernorConfig
promotionConfig =
    defaultNeuralGovernorConfig
        { ngcRolloutMode = NeuralGovernorEnforce
        , ngcMinTrades = 0
        , ngcOpenScoreFloor = -1
        , ngcHoldScoreFloor = 1
        , ngcMinMultiplier = 1.5
        , ngcMaxMultiplier = 1.5
        , ngcPromotionMinTrades = 2
        , ngcPromotionMinAdvantage = 0.009
        , ngcRollbackMinTrades = 1
        , ngcRollbackAdvantageFloor = -0.02
        }

observe :: NeuralGovernorConfig -> NeuralGovernorState -> Double -> NeuralGovernorState
observe cfg state realizedReturn =
    let decision = neuralGovernorDecide cfg state baseFeatures
        pending = NeuralGovernorPendingEntry baseFeatures decision
     in neuralGovernorObserveTrade cfg state pending realizedReturn

promotedState :: NeuralGovernorState
promotedState =
    let state0 = initNeuralGovernorState promotionConfig
        state1 = observe promotionConfig state0 0.01
     in observe promotionConfig state1 0.01

testPromotionGate :: IO ()
testPromotionGate = do
    let state0 = initNeuralGovernorState promotionConfig
        state1 = observe promotionConfig state0 0.01
        decision1 = neuralGovernorDecide promotionConfig state1 baseFeatures
        decision2 = neuralGovernorDecide promotionConfig promotedState baseFeatures
    expectTrue "one evaluation cannot promote" (not (ngdPromoted decision1) && not (ngdEnforced decision1))
    expectTrue "two positive shadow evaluations promote" (ngdPromoted decision2 && ngdEnforced decision2)
    expectTrue "promotion evidence is retained" (neuralGovernorCounterfactualAdvantage promotedState >= 0.009)
    expectNear "promoted sizing is enforced" 1.5 (neuralGovernorSizingMultiplier decision2)

testAutomaticRollback :: IO ()
testAutomaticRollback = do
    let decisionBefore = neuralGovernorDecide promotionConfig promotedState baseFeatures
        rolledBackState = observe promotionConfig promotedState (-0.1)
        decisionAfter = neuralGovernorDecide promotionConfig rolledBackState baseFeatures
    expectTrue "fixture starts enforced" (ngdEnforced decisionBefore)
    expectTrue "underperformance latches rollback" (ngsRolledBack rolledBackState && ngdRolledBack decisionAfter)
    expectTrue "rolled-back policy is no longer enforced" (not (ngdEnforced decisionAfter))
    expectNear "rollback restores neutral live sizing" 1 (neuralGovernorSizingMultiplier decisionAfter)

testCandleLearning :: IO ()
testCandleLearning = do
    let cfg = defaultNeuralGovernorConfig{ngcLearningRate = 0.15}
        start = initNeuralGovernorState cfg
        ctx = CandleDecisionContext baseFeatures 0 True 0.001 0.002 True
        observeBar context close state t = neuralGovernorObserveCandle cfg state context t 100 close
        first = observeBar ctx 103 start 1
        trained = foldl' (observeBar ctx 103) start [1 .. 300]
        score state side = ngdScore (neuralGovernorDecide cfg state baseFeatures{ngfDirection = side})
        feedback = ngsLastCandle first
    expectNear "long pays switch and funding" 0.027 (maybe 99 cfLong feedback)
    expectNear "short receives funding" (-0.029) (fromMaybe 99 (feedback >>= cfShort))
    expectTrue "flat leads in a falling long-only market" $
        case ngsLastCandle (observeBar ctx{cdcAllowShort = False} 90 start 1) of
            Just f -> isNothing (cfShort f) && cfFlat f > cfLong f
            Nothing -> False
    expectTrue "a reversal pays twice and holding pays no switch cost" $
        case ngsLastCandle (observeBar ctx{cdcStartingPosition = 1, cdcFundingPerBar = 0} 100 start 1) of
            Just f -> cfLong f == 0 && cfFlat f == -0.001 && cfShort f == Just (-0.002)
            Nothing -> False
    expectTrue "long and short learn opposite preferences" (score trained 1 > score trained 0 && score trained 0 > score trained (-1))
    expectTrue "falling candles reverse the learned ordering" $
        let falling = foldl' (observeBar ctx 97) start [1 .. 300] in score falling (-1) > score falling 1
    expectTrue "synthetic evidence never counts as completed trades" (ngsCandleCount trained == 300 && ngsEvaluationTrades trained == 0 && ngdExamples (neuralGovernorDecide cfg trained baseFeatures) == 0)
    expectTrue "repeat and older candles are idempotent" (observeBar ctx 90 first 1 == first && observeBar ctx 90 first 0 == first)
    expectTrue "invalid and disabled updates leave state intact" (observeBar ctx (0 / 0) first 2 == first && neuralGovernorObserveCandle cfg{ngcEnabled = False} first ctx 2 100 105 == first)
    expectTrue "snapshot resumes from the same cursor and weights" (Aeson.decode (Aeson.encode first) == Just first)

testRankedIntent :: IO ()
testRankedIntent = do
    let vote = RankedVote 100 200 (-1) (-1)
    expectTrue "rank one wins, absent and invalid ranks sort last" (leaderboardRankPriority (Just 1) < leaderboardRankPriority (Just 2) && leaderboardRankPriority (Just maxBound) < leaderboardRankPriority Nothing && leaderboardRankPriority (Just 0) == leaderboardRankPriority Nothing)
    expectTrue "opposing winner closes through owner, agreeing winner holds" (rankedExitTarget 90 110 120 1 vote == Just 0 && rankedExitTarget 90 110 120 (-1) vote == Just (-1))
    expectTrue "no new exposure or stale, future or pre-election decisions" (all isNothing [rankedExitTarget 90 110 120 0 vote, rankedExitTarget 90 95 120 1 vote, rankedExitTarget 90 110 200 1 vote, rankedExitTarget 115 110 120 1 vote])

testMonthlyCandles :: IO ()
testMonthlyCandles = do
    let february = 1706745600000
        march = 1709251200000
        april = 1711929600000
    expectTrue "29- and 31-day months" (nextMarketOpenTime "1M" february == Just march && isNothing (marketDataContinuationIssue "1M" february [march, april]))
    expectTrue "missing month rejected" (isJust (marketDataContinuationIssue "1M" february [april]))

expectTrue :: String -> Bool -> IO ()
expectTrue label condition =
    if condition
        then pure ()
        else ioError (userError label)

expectNear :: String -> Double -> Double -> IO ()
expectNear label expected actual =
    expectTrue (label ++ ": expected " ++ show expected ++ ", got " ++ show actual) (abs (expected - actual) <= 1e-12)
