{-# LANGUAGE OverloadedStrings #-}

-- | Exact read-only research overlay. No order or runtime capability.
module Trader.PortfolioRisk (
    RiskRow (..),
    RiskPanel (..),
    CovarianceMode (..),
    Allocation (..),
    selectionRequest,
    allocate,
) where

import Control.Monad (unless)
import Data.List (nub, sort, sortOn, transpose)
import Data.Ratio ((%))
import Data.Text (Text)
import qualified Data.Text as T
import Trader.PortfolioSelection (PortfolioMember (..), PortfolioSelection (..))

data RiskRow = RiskRow
    { rrEndMs :: !Integer
    , rrAvailableMs :: !Integer
    , rrReturnsPpm :: ![Integer]
    }
    deriving (Eq, Show)

data RiskPanel = RiskPanel
    { rpSymbols :: ![Text]
    , rpRows :: ![RiskRow]
    }
    deriving (Eq, Show)

data CovarianceMode = ShrunkCovariance | DiagonalOnly
    deriving (Eq, Show)

data Allocation = Allocation
    { allocationScale :: !Rational
    , allocationWeights :: ![(Text, Rational)]
    , allocationGross :: !Rational
    , allocationVariance :: !Rational
    , allocationExpectedShortfall :: !Rational
    }
    deriving (Eq, Show)

dayMs :: Integer
dayMs = 86400000

-- | Caller verifies eligibility, configuration, provenance and account.
-- This adapter cannot grant live authority.
selectionRequest :: Integer -> PortfolioSelection -> Either String [(Text, Integer)]
selectionRequest decision selection = do
    let generated = toInteger (psGeneratedAtMs selection)
        validUntil = toInteger (psValidUntilMs selection)
        evidenceStart = toInteger (psEvidenceStartMs selection)
        evidenceEnd = toInteger (psEvidenceEndMs selection)
        members = psMembers selection
        symbols = map pmSymbol members
        uuids = map pmUuid members
    unless (0 <= evidenceStart && evidenceStart < evidenceEnd && evidenceEnd <= generated && generated <= decision && decision < validUntil) $
        Left "selection chronology or expiry"
    unless (not (null members) && length members <= 9 && length (nub symbols) == length symbols && length (nub uuids) == length uuids) $
        Left "selection identity"
    unless (all (not . T.null . T.strip) uuids) $
        Left "empty member identity"
    traverse member (sortOn pmSymbol members)
  where
    member m
        | isNaN w || isInfinite w || w <= 0 || w > 1 = Left "invalid member weight"
        | otherwise = Right (pmSymbol m, floor (toRational w * 10000))
      where
        w = pmWeight m

mean :: [Rational] -> Rational
mean xs = sum xs / fromIntegral (length xs)

variance :: [Rational] -> Rational
variance xs =
    let mu = mean xs
     in sum [(x - mu) ^ (2 :: Int) | x <- xs] / fromIntegral (length xs - 1)

dot :: [Rational] -> [Rational] -> Rational
dot a b = sum (zipWith (*) a b)

-- | Largest feasible common scale on the registered 1/1000 grid.
-- Returned weights are equity fractions, not executable quantities.
allocate :: CovarianceMode -> Integer -> [(Text, Integer)] -> RiskPanel -> Either String Allocation
allocate mode decision request panel = do
    let symbols = rpSymbols panel
        rows = rpRows panel
        n = length symbols
        ends = map rrEndMs rows
    unless (n >= 1 && n <= 9 && symbols == sort (nub symbols) && all validSymbol symbols) $
        Left "noncanonical universe"
    unless (map fst request == symbols && all ((<= 10000) . abs . snd) request) $
        Left "request identity or range"
    unless (length rows == 60 && all (validRow n) rows) $
        Left "invalid or unavailable risk rows"
    unless (and (zipWith (\a b -> b - a == dayMs) ends (drop 1 ends))) $
        Left "noncontiguous risk history"
    unless (decision - last ends <= 300000) $
        Left "stale risk history"
    let weights = map ((% 10000) . snd) request
        returns = map (map (% 1000000) . rrReturnsPpm) rows
        componentVars = map variance (transpose returns)
        projected = map (dot weights) returns
        gross = sum (map abs weights)
        largest = maximum (map abs weights)
        diagonal = sum (zipWith (\w v -> w * w * v) weights componentVars)
        covariance = case mode of
            ShrunkCovariance -> (4 * variance projected + diagonal) / 5
            DiagonalOnly -> diagonal
        es = max 0 (mean (take 3 (reverse (sort (map negate projected)))))
        feasible k =
            let s = k % 1000
             in s * gross <= 1
                    && s * largest <= 1666 % 10000
                    && s * s * covariance <= 1 % 2500
                    && s * es <= 7 % 200
    unless (and (zipWith (\w v -> w == 0 || v > 0) weights componentVars)) $
        Left "degenerate active return history"
    let scale = largestFeasible feasible 0 1000 % 1000
    pure $
        Allocation
            scale
            (zip symbols (map (* scale) weights))
            (scale * gross)
            (scale * scale * covariance)
            (scale * es)
  where
    validSymbol s =
        elem s ["AAVEUSDT", "ARBUSDT", "BCHUSDT", "DOGEUSDT", "ETHUSDT", "LINKUSDT", "NEARUSDT", "SOLUSDT", "UNIUSDT"]
    validRow n row =
        rrEndMs row > 0
            && mod (rrEndMs row) dayMs == 0
            && rrEndMs row <= rrAvailableMs row
            && rrAvailableMs row <= decision
            && length (rrReturnsPpm row) == n
            && all (\x -> x > -1000000 && x <= 5000000) (rrReturnsPpm row)

largestFeasible :: (Integer -> Bool) -> Integer -> Integer -> Integer
largestFeasible feasible lo hi
    | lo >= hi = lo
    | feasible mid = largestFeasible feasible mid hi
    | otherwise = largestFeasible feasible lo (mid - 1)
  where
    mid = div (lo + hi + 1) 2
