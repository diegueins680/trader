{-# LANGUAGE OverloadedStrings #-}

module Main (main) where

import Control.Monad (forM_, unless)
import Data.Either (isLeft)
import Data.List (tails)
import Data.Ratio ((%))
import Data.Text (Text)
import PortfolioRiskFixture (fixtureCloses, fixtureScales, fixtureSymbols)
import Trader.PortfolioRisk
import Trader.PortfolioSelection (PortfolioMember (..), PortfolioMetrics (..), PortfolioRolloutMode (..), PortfolioSelection (..))

assert :: String -> Bool -> IO ()
assert label ok = unless ok (fail label)

day :: Integer
day = 86400000

decision :: Integer
decision = 60 * day + 60000

panel :: Integer -> RiskPanel
panel direction =
    RiskPanel
        ["AAVEUSDT", "ETHUSDT"]
        [ RiskRow (i * day) (i * day + 60000) [r, direction * r]
        | i <- [1 .. 60]
        , let r = if even i then 40000 else -40000
        ]

request :: [(Text, Integer)]
request = [("AAVEUSDT", 1666), ("ETHUSDT", 1666)]

main :: IO ()
main = do
    positive <- either fail pure (allocate ShrunkCovariance decision request (panel 1))
    negative <- either fail pure (allocate ShrunkCovariance decision request (panel (-1)))
    diagonal <- either fail pure (allocate DiagonalOnly decision request (panel 1))
    assert "positive correlation raises variance" (allocationVariance positive > allocationVariance negative)
    assert "shrinkage differs from diagonal" (allocationVariance positive > allocationVariance diagonal)
    forM_ [-1, 1] $ \direction ->
        forM_ [-10000, -1666, 0, 1666, 10000] $ \a ->
            forM_ [-10000, -1666, 0, 1666, 10000] $ \b -> do
                let q = [("AAVEUSDT", a), ("ETHUSDT", b)]
                out <- either fail pure (allocate ShrunkCovariance decision q (panel direction))
                let s = allocationScale out
                assert "scale bounds" (s >= 0 && s <= 1)
                assert "exact common scale" (map snd (allocationWeights out) == map (\w -> (w % 10000) * s) [a, b])
                assert "gross bound" (allocationGross out <= 1)
                assert "member bound" (all ((<= 1666 % 10000) . abs . snd) (allocationWeights out))
                assert "variance bound" (allocationVariance out <= 1 % 2500)
                assert "tail bound" (allocationExpectedShortfall out <= 7 % 200)
    let valid = panel 1
        rows = rpRows valid
        rejected d q p = case allocate ShrunkCovariance d q p of
            Left _ -> True
            Right _ -> False
    assert "future availability" (rejected (decision - 1) request valid)
    assert "stale history" (rejected (decision + 300000) request valid)
    assert "missing history" (rejected decision request (valid{rpRows = drop 1 rows}))
    assert "duplicate day" (rejected decision request (valid{rpRows = take 59 rows ++ [head rows]}))
    assert "mismatched identity" (rejected decision (reverse request) valid)
    assert "zero variance" (rejected decision request (valid{rpRows = [r{rrReturnsPpm = [0, 0]} | r <- rows]}))
    let selected =
            PortfolioSelection
                10
                100
                1
                9
                PortfolioShadow
                [PortfolioMember "uuid-a" "AAVEUSDT" 0.125, PortfolioMember "uuid-b" "ETHUSDT" 0.125]
                (PortfolioMetrics 0 0 0 0 0 0 0 0 0)
                2
                1
                "test"
    assert "existing selector adapter" (selectionRequest 11 selected == Right [("AAVEUSDT", 1250), ("ETHUSDT", 1250)])
    assert "expired selector rejected" (isLeft (selectionRequest 100 selected))
    let historicalRows =
            zipWith
                (\(_, before) (at, after) -> RiskRow at (at + 60000) (zipWith (\p q -> quot ((q - p) * 1000000) p) before after))
                fixtureCloses
                (drop 1 fixtureCloses)
        windows = take (length historicalRows - 60) (map (take 60) (tails historicalRows))
        q = [(symbol, 1111) | symbol <- fixtureSymbols]
    assert "fixture covers every historical decision" (length windows == length fixtureScales)
    forM_ (zip windows fixtureScales) $ \(history, (expected, expectedDiagonal)) -> do
        let at = rrAvailableMs (last history)
            inputs = RiskPanel fixtureSymbols history
        a <- either fail pure (allocate ShrunkCovariance at q inputs)
        b <- either fail pure (allocate DiagonalOnly at q inputs)
        assert "historical shrunk exact oracle" (allocationScale a == expected % 1000)
        assert "historical diagonal exact oracle" (allocationScale b == expectedDiagonal % 1000)
    putStrLn "portfolio risk v1: synthetic and historical oracle cases passed"
