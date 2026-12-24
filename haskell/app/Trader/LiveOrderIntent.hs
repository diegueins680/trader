module Trader.LiveOrderIntent (
    LiveRiskHaltAction (..),
    RankedVote (..),
    rankedExitTarget,
    leaderboardRankPriority,
    desiredPositionForSignal,
    desiredPositionForSignalWithVolConf,
    liveRiskHaltAction,
    orderDirectionForTransition,
) where

import Data.Int (Int64)
import Data.Maybe (isJust)
import Trader.Trading (ExitReason, HaltInputs, Positioning (..), specRiskHalt)
import Trader.VolConfGate (VolConfGateBehavior (..))

{- | Pure live-bot view of the canonical simulator risk decision. A halt always
targets flat exposure, and its order direction is derived by the same
transition helper used by live execution.
-}
data LiveRiskHaltAction = LiveRiskHaltAction
    { lrhaExitReason :: !(Maybe ExitReason)
    , lrhaDesiredPosition :: !Int
    , lrhaOrderDirection :: !(Maybe Int)
    }
    deriving (Eq, Show)

-- A missing or invalid published rank sorts behind every published rank.
leaderboardRankPriority :: Maybe Int -> (Bool, Int)
leaderboardRankPriority (Just rank) | rank > 0 = (False, rank)
leaderboardRankPriority _ = (True, 0)

data RankedVote = RankedVote
    { rvBarClose :: !Int64
    , rvExpires :: !Int64
    , rvLongTarget :: !Int
    , rvShortTarget :: !Int
    }

-- During a handoff the incumbent can hold or flatten. The elected combo
-- owns any new entry after the supervisor observes a flat position.
rankedExitTarget :: Int64 -> Int64 -> Int64 -> Int -> RankedVote -> Maybe Int
rankedExitTarget electedAt candleEnd now position vote
    | position == 0 || electedAt > candleEnd || rvBarClose vote > candleEnd || candleEnd >= rvExpires vote || now >= rvExpires vote = Nothing
    | otherwise =
        let target = if position > 0 then rvLongTarget vote else rvShortTarget vote
         in Just (if target == position then position else 0)

normalizeDir :: Maybe Int -> Maybe Int
normalizeDir mDir =
    case mDir of
        Just d
            | d > 0 -> Just 1
            | d < 0 -> Just (-1)
        _ -> Nothing

desiredPositionForSignal :: Positioning -> Int -> Maybe Int -> Maybe Int -> Int
desiredPositionForSignal positioning previousPosition chosenDirection closeDirection =
    case normalizedPrevious of
        1 ->
            case chosen of
                Just 1 -> 1
                Just (-1) | allowShort -> -1
                _ -> if close == Just 1 then 1 else 0
        -1 ->
            case chosen of
                Just (-1) -> -1
                Just 1 | allowShort -> 1
                _ -> if close == Just (-1) then -1 else 0
        _ ->
            case chosen of
                Just 1 -> 1
                Just (-1) | allowShort -> -1
                _ -> 0
  where
    allowShort = positioning == LongShort
    normalizedPrevious
        | previousPosition > 0 = 1
        | previousPosition < 0 = -1
        | otherwise = 0
    chosen = normalizeDir chosenDirection
    close = normalizeDir closeDirection

{- | Apply the stateful volatility/confidence HOLD contract around the ordinary
signal transition. Latest-signal is intentionally stateless, so the live
surface supplies its held position here; the simulator supplies the same
state to 'applyVolConfGateBehavior'.
-}
desiredPositionForSignalWithVolConf :: VolConfGateBehavior -> Positioning -> Int -> Maybe Int -> Maybe Int -> Int
desiredPositionForSignalWithVolConf volConfBehavior positioning previousPosition chosenDirection closeDirection =
    case volConfBehavior of
        VolConfGateHold
            | normalizePosition previousPosition /= 0 -> normalizePosition previousPosition
        _ -> desiredPositionForSignal positioning previousPosition chosenDirection closeDirection

liveRiskHaltAction :: Int -> HaltInputs -> LiveRiskHaltAction
liveRiskHaltAction previousPosition inputs =
    let haltReason = specRiskHalt inputs
        desiredPosition =
            if isJust haltReason
                then 0
                else normalizePosition previousPosition
        orderDirection =
            if isJust haltReason
                then orderDirectionForTransition previousPosition desiredPosition
                else Nothing
     in LiveRiskHaltAction
            { lrhaExitReason = haltReason
            , lrhaDesiredPosition = desiredPosition
            , lrhaOrderDirection = orderDirection
            }

orderDirectionForTransition :: Int -> Int -> Maybe Int
orderDirectionForTransition previousPosition desiredPosition =
    case normalizedDesired of
        1 -> Just 1
        -1 -> Just (-1)
        0 ->
            if normalizedPrevious == 0
                then Nothing
                else Just (negate normalizedPrevious)
        _ ->
            if normalizedDesired > 0
                then Just 1
                else Just (-1)
  where
    normalizedPrevious = normalizePosition previousPosition
    normalizedDesired
        | desiredPosition > 0 = 1
        | desiredPosition < 0 = -1
        | otherwise = 0

normalizePosition :: Int -> Int
normalizePosition position
    | position > 0 = 1
    | position < 0 = -1
    | otherwise = 0
