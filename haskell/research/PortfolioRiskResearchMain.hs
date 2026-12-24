{-# LANGUAGE OverloadedStrings #-}

-- Research-only stdin/stdout adapter. No order, credentials or server routes.
module Main (main) where

import Data.Aeson (Value, eitherDecode, encode, object, withObject, (.:), (.=))
import Data.Aeson.Types (Parser, parseEither)
import qualified Data.ByteString.Lazy.Char8 as BL
import Data.Ratio (denominator, numerator)
import Data.Text (Text)
import System.Exit (die)
import System.IO (stdin)
import Trader.PortfolioRisk

parseInput :: Value -> Parser (Integer, [(Text, Integer)], RiskPanel)
parseInput = withObject "risk input" $ \o -> do
    decision <- o .: "decisionMs"
    symbols <- o .: "symbols"
    weights <- o .: "requestBp"
    rows <- o .: "rows" >>= traverse parseRow
    if length symbols /= length weights
        then fail "symbol/request length mismatch"
        else pure (decision, zip symbols weights, RiskPanel symbols rows)
  where
    parseRow = withObject "risk row" $ \o ->
        RiskRow <$> o .: "endMs" <*> o .: "availableMs" <*> o .: "returnsPpm"

exact :: Rational -> Value
exact x = object ["numerator" .= numerator x, "denominator" .= denominator x]

output :: Allocation -> Value
output a =
    object
        [ "scale" .= exact (allocationScale a)
        , "weights" .= [object ["symbol" .= s, "weight" .= exact w] | (s, w) <- allocationWeights a]
        , "gross" .= exact (allocationGross a)
        , "variance" .= exact (allocationVariance a)
        , "expectedShortfall" .= exact (allocationExpectedShortfall a)
        ]

main :: IO ()
main = do
    raw <- BL.hGet stdin 131073
    if BL.length raw > 131072
        then die "oversized risk input"
        else do
            value <- either die pure (eitherDecode raw)
            (decision, request, panel) <- either die pure (parseEither parseInput value)
            a <- either die pure (allocate ShrunkCovariance decision request panel)
            b <- either die pure (allocate DiagonalOnly decision request panel)
            BL.putStrLn (encode (object ["shrunk" .= output a, "diagonal" .= output b]))
