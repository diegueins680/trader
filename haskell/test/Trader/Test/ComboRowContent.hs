{-# LANGUAGE OverloadedStrings #-}

module Trader.Test.ComboRowContent (
    comboRowContentSuite,
) where

import Control.Monad (unless)
import qualified Data.Aeson as Aeson

import qualified Data.Map.Strict as M

import Trader.Ops.ComboRowContent (ComboRowContent (..), comboRowAfterUpsert, comboRowUpsertIsNoop, comboRowsToWrite)

comboRowContentSuite :: [(String, IO ())]
comboRowContentSuite =
    [ ("an identical row is a no-op upsert", testIdenticalIsNoop)
    , ("a changed headline metric is written", testChangedMetricWritten)
    , ("a changed parameter is written", testChangedParamsWritten)
    , ("a stored live record survives a payload without one", testStoredLiveSurvives)
    , ("a payload with fewer live operations keeps the stored live record", testFewerLiveOperationsKeepStored)
    , ("a payload with more live operations replaces the stored live record", testMoreLiveOperationsWritten)
    , ("live operation counts stored as strings compare numerically", testStringOperationCount)
    , ("the stored creation stamp is kept", testCreationStampKept)
    , ("a missing stored creation stamp is filled", testCreationStampFilled)
    , ("a NaN column is always rewritten", testNaNRewritten)
    , ("only changed and unknown rows are written", testRowsToWriteFilters)
    , ("a repeated id keeps the export's last write", testRowsToWriteLastWrite)
    , ("a repeated identical id is written once", testRowsToWriteRepeatOnce)
    ]

expectTrue :: String -> Bool -> IO ()
expectTrue label cond = unless cond (ioError (userError ("expected true: " ++ label)))

baseRow :: ComboRowContent
baseRow =
    ComboRowContent
        { crcStrategyId = Just 3
        , crcSymbol = Just "BTCUSDT"
        , crcInterval = Just "1h"
        , crcObjective = Just "annualized-equity"
        , crcSource = Just "binance"
        , crcFinalEquity = Just 1.25
        , crcAnnualizedReturn = Just 0.4
        , crcScore = Just 0.9
        , crcOpenThreshold = Just 0.002
        , crcCloseThreshold = Just 0.001
        , crcParams = Just (Aeson.object ["method" Aeson..= ("lstm" :: String), "lookbackWindow" Aeson..= (24 :: Int)])
        , crcMetrics = Just (Aeson.object ["tradeCount" Aeson..= (40 :: Int)])
        , crcCreatedAtMs = Just 1000
        }

withLive :: Aeson.Value -> ComboRowContent -> ComboRowContent
withLive opCount row =
    row{crcMetrics = Just (Aeson.object ["tradeCount" Aeson..= (40 :: Int), "live" Aeson..= Aeson.object ["operationCount" Aeson..= opCount]])}

testIdenticalIsNoop :: IO ()
testIdenticalIsNoop = expectTrue "identical" (comboRowUpsertIsNoop baseRow baseRow)

testChangedMetricWritten :: IO ()
testChangedMetricWritten =
    expectTrue "final equity changed" (not (comboRowUpsertIsNoop baseRow baseRow{crcFinalEquity = Just 1.3}))

testChangedParamsWritten :: IO ()
testChangedParamsWritten =
    expectTrue
        "params changed"
        (not (comboRowUpsertIsNoop baseRow baseRow{crcParams = Just (Aeson.object ["method" Aeson..= ("lstm" :: String)])}))

testStoredLiveSurvives :: IO ()
testStoredLiveSurvives = do
    let stored = withLive (Aeson.Number 12) baseRow
    expectTrue "payload without live is a no-op" (comboRowUpsertIsNoop stored baseRow)
    expectTrue "metrics keep the stored live record" (crcMetrics (comboRowAfterUpsert stored baseRow) == crcMetrics stored)

testFewerLiveOperationsKeepStored :: IO ()
testFewerLiveOperationsKeepStored =
    expectTrue
        "fewer live operations"
        (comboRowUpsertIsNoop (withLive (Aeson.Number 12) baseRow) (withLive (Aeson.Number 5) baseRow))

testMoreLiveOperationsWritten :: IO ()
testMoreLiveOperationsWritten =
    expectTrue
        "more live operations"
        (not (comboRowUpsertIsNoop (withLive (Aeson.Number 5) baseRow) (withLive (Aeson.Number 12) baseRow)))

testStringOperationCount :: IO ()
testStringOperationCount =
    expectTrue
        "string count 12 beats payload count 5"
        (comboRowUpsertIsNoop (withLive (Aeson.String "12") baseRow) (withLive (Aeson.Number 5) baseRow))

testCreationStampKept :: IO ()
testCreationStampKept = do
    expectTrue "later payload stamp is a no-op" (comboRowUpsertIsNoop baseRow baseRow{crcCreatedAtMs = Just 2000})
    expectTrue "missing payload stamp is a no-op" (comboRowUpsertIsNoop baseRow baseRow{crcCreatedAtMs = Nothing})

testCreationStampFilled :: IO ()
testCreationStampFilled =
    expectTrue "stored row without a stamp is written" (not (comboRowUpsertIsNoop baseRow{crcCreatedAtMs = Nothing} baseRow))

testNaNRewritten :: IO ()
testNaNRewritten =
    let row = baseRow{crcScore = Just (0 / 0)}
     in expectTrue "NaN" (not (comboRowUpsertIsNoop row row))

rowB :: ComboRowContent
rowB = baseRow{crcFinalEquity = Just 2.0}

keys :: [(Int, ComboRowContent, ())] -> [(Int, Maybe Double)]
keys = map (\(k, row, _) -> (k, crcFinalEquity row))

testRowsToWriteFilters :: IO ()
testRowsToWriteFilters =
    expectTrue
        "unchanged row 1 skipped, changed row 2 and unknown row 3 written"
        (keys (comboRowsToWrite (M.fromList [(1, baseRow), (2, baseRow)]) [(1, baseRow, ()), (2, rowB, ()), (3, baseRow, ())]) == [(2, Just 2.0), (3, Just 1.25)])

-- Stored A, export B then A: both writes are needed, or B would be left in the row.
testRowsToWriteLastWrite :: IO ()
testRowsToWriteLastWrite =
    expectTrue
        "B then A over stored A"
        (keys (comboRowsToWrite (M.fromList [(1, baseRow)]) [(1, rowB, ()), (1, baseRow, ())]) == [(1, Just 2.0), (1, Just 1.25)])

testRowsToWriteRepeatOnce :: IO ()
testRowsToWriteRepeatOnce =
    expectTrue
        "B twice over stored A"
        (keys (comboRowsToWrite (M.fromList [(1, baseRow)]) [(1, rowB, ()), (1, rowB, ())]) == [(1, Just 2.0)])
