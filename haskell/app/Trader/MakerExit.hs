{- | Which live exits may rest a reduce-only post-only order before closing at
market, and how the two legs of such an exit are reported.

A resting exit trades a short delay for the maker fee and the spread. That is
only worth it when the exit is not urgent: a signal flip, a take-profit or a
holding-period cap. Stops, trailing stops and risk halts (drawdown, daily or
weekly loss, order errors, stale combos and every other reason) close at
market at once.
-}
module Trader.MakerExit (
    exitMayRestAtMaker,
    restedExitSkipReason,
    restedExitFallbackNote,
    restedExitFlatMessage,
    restedExitConfirmedFlatNote,
) where

import Data.Char (toUpper)
import Data.List (isPrefixOf, isSuffixOf)

-- | Exit reasons whose close may rest at the touch first.
exitMayRestAtMaker :: Maybe String -> Bool
exitMayRestAtMaker mReason =
    case map toUpper <$> mReason of
        Just reason -> reason `elem` ["SIGNAL", "TAKE_PROFIT", "MAX_HOLD", "MAX_PNL_TIMING"]
        Nothing -> False

{- | Why an unfilled rest ended, from the post-only path's no-order message
(@No order: maker entry \<reason\> (market fallback disabled).@). Any other
message is returned unchanged.
-}
restedExitSkipReason :: String -> String
restedExitSkipReason msg =
    let prefix = "No order: maker entry "
        suffixes = [" (market fallback disabled).", "; no market fallback while the post-only order's state is unconfirmed."]
        stripSuffix s = case [take (length s - length suf) s | suf <- suffixes, suf `isSuffixOf` s] of
            (x : _) -> x
            [] -> s
     in if prefix `isPrefixOf` msg
            then stripSuffix (drop (length prefix) msg)
            else msg

{- | The note appended to the market close that follows an unfilled rest. It
keeps the order's execution path reported as @market-fallback@.
-}
restedExitFallbackNote :: String -> String
restedExitFallbackNote restMessage = " (maker exit " ++ restedExitSkipReason restMessage ++ "; market fallback)"

{- | The message of a resting exit that left nothing to close at market,
given whether the rest's order was sent, whether it filled the whole close,
and its message. Either the rest filled, or the exchange (a protection order)
closed what it left while it rested. That second case says "already flat",
which the bot's candle path books as a completed close (as it does any order
answering "already flat"), so the bot publishes flat at once, a partial maker
fill keeps its fill evidence, and the successful protective close never
counts as an order error.
-}
restedExitFlatMessage :: Bool -> Bool -> String -> String
restedExitFlatMessage restSent restFilledAll restMessage
    | restSent && restFilledAll = restMessage
    | restSent = restMessage ++ " Remainder already flat: the position closed while the maker exit rested."
    | otherwise = "No order: already flat; the position closed while the maker exit rested (" ++ restedExitSkipReason restMessage ++ ")."

{- | Appended to a resting exit whose market remainder left the position
confirmed flat. The legs' reported fills can miss a maker fill that landed
before the final cancel; "already flat" makes the candle path book the whole
close regardless.
-}
restedExitConfirmedFlatNote :: String
restedExitConfirmedFlatNote = " Position already flat after the exit."
