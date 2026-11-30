{-# LANGUAGE OverloadedStrings #-}
module Main (main) where

import Control.Monad (forM_, unless)
import Data.Ratio ((%))
import Data.Text (Text)
import Trader.PortfolioRisk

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
    putStrLn "portfolio risk v1: synthetic cases passed"
