{-# LANGUAGE OverloadedStrings #-}

{- | The payload-derived content of one @combos@ row, and the row an upsert of new
content leaves behind. Persisting the leaderboard compares the two so that rows an
upsert would leave unchanged are not rewritten.
-}
module Trader.Ops.ComboRowContent (
    ComboRowContent (..),
    comboRowAfterUpsert,
    comboRowUpsertIsNoop,
) where

import Control.Applicative ((<|>))
import qualified Data.Aeson as Aeson
import qualified Data.Aeson.Key as AK
import qualified Data.Aeson.KeyMap as KM
import qualified Data.Aeson.Types as AT
import Data.Int (Int64)
import Data.Maybe (fromMaybe)
import Data.Text (Text)

{- | Every column the leaderboard upsert writes from the payload. @operation_count@
and @updated_at_ms@ are left out: the order path maintains the first, and the second
is bookkeeping that no reader compares.
-}
data ComboRowContent = ComboRowContent
    { crcStrategyId :: !(Maybe Int)
    , crcSymbol :: !(Maybe Text)
    , crcInterval :: !(Maybe Text)
    , crcObjective :: !(Maybe Text)
    , crcSource :: !(Maybe Text)
    , crcFinalEquity :: !(Maybe Double)
    , crcAnnualizedReturn :: !(Maybe Double)
    , crcScore :: !(Maybe Double)
    , crcOpenThreshold :: !(Maybe Double)
    , crcCloseThreshold :: !(Maybe Double)
    , crcParams :: !(Maybe Aeson.Value)
    , crcMetrics :: !(Maybe Aeson.Value)
    , crcCreatedAtMs :: !(Maybe Int64)
    }
    deriving (Eq, Show)

{- | The row the leaderboard upsert leaves when @new@ is written over @old@. Mirrors
its SQL: a stored live record survives a payload without one or with fewer live
operations, and the first creation stamp is kept.
-}
comboRowAfterUpsert :: ComboRowContent -> ComboRowContent -> ComboRowContent
comboRowAfterUpsert old new =
    new
        { crcMetrics = metricsAfter
        , crcCreatedAtMs = crcCreatedAtMs old <|> crcCreatedAtMs new
        }
  where
    oldLive = crcMetrics old >>= liveOf
    newLive = crcMetrics new >>= liveOf
    keepsOldLive =
        case oldLive of
            Nothing -> False
            Just oldVal ->
                case newLive of
                    Nothing -> True
                    Just newVal -> liveOperationCount newVal < liveOperationCount oldVal
    metricsAfter =
        case oldLive of
            Just oldVal
                | keepsOldLive ->
                    Just (Aeson.Object (KM.insert liveKey oldVal (fromMaybe KM.empty (crcMetrics new >>= objectOf))))
            _ -> crcMetrics new

{- | True when writing @new@ over the stored @old@ row would change none of the
payload-derived columns. NaN never equals itself, so a row holding one is rewritten.
-}
comboRowUpsertIsNoop :: ComboRowContent -> ComboRowContent -> Bool
comboRowUpsertIsNoop old new = comboRowAfterUpsert old new == old

liveKey :: AK.Key
liveKey = AK.fromString "live"

objectOf :: Aeson.Value -> Maybe Aeson.Object
objectOf val =
    case val of
        Aeson.Object o -> Just o
        _ -> Nothing

liveOf :: Aeson.Value -> Maybe Aeson.Value
liveOf val = objectOf val >>= KM.lookup liveKey

-- Matches @COALESCE((metrics_json->'live'->>'operationCount')::numeric, 0)@.
liveOperationCount :: Aeson.Value -> Double
liveOperationCount live =
    fromMaybe 0 $ do
        o <- objectOf live
        raw <- KM.lookup (AK.fromString "operationCount") o
        case raw of
            Aeson.String txt -> AT.parseMaybe Aeson.parseJSON (Aeson.String txt) >>= readDouble
            other -> AT.parseMaybe Aeson.parseJSON other
  where
    readDouble :: String -> Maybe Double
    readDouble s =
        case reads s of
            [(d, "")] -> Just d
            _ -> Nothing
