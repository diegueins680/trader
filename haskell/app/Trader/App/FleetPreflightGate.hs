{- |
Module: Trader.App.FleetPreflightGate

The live auto-start loop reads every open futures position before it starts or
rotates bots. This gate decides how long the loop waits before it repeats that
read after Binance rejects it:

  * auth and permanent errors pause for the circuit-open windows of
    'BackoffPolicy', and the pause survives a restart with the same credentials
    (for no longer than that window);
  * a run of transient errors pauses for a growing, in-process delay
    ("Trader.App.TransientPreflightBackoff");
  * a successful read clears everything.

While paused, running bots keep trading, but the loop neither adopts positions
nor restarts stopped bots.
-}
module Trader.App.FleetPreflightGate (
    FleetPreflightGate,
    fleetPreflightErrorClass,
    fleetPreflightRemainingMs,
    openFleetPreflightGate,
    recordFleetPreflight,
    waitForFleetPreflight,
) where

import Control.Monad (when)
import Data.Char (toLower)
import Data.IORef (IORef, newIORef, readIORef, writeIORef)
import Data.Int (Int64)
import Data.List (isInfixOf)
import Data.Text (Text)

import Trader.App.AutoStartBackoff (BackoffPolicy (..), ErrorClass (..), classifyAutoStartError, errorClassDescription)
import Trader.App.BinanceProbe (BinanceErrorInfo (..), parseBinanceError)
import Trader.App.FleetPreflightBackoff (
    FleetPreflightState (..),
    FleetPreflightStore,
    clampFleetPreflight,
    clearFleetPreflightFile,
    readFleetPreflightFile,
    writeFleetPreflightFile,
 )
import Trader.App.TransientPreflightBackoff (TransientPreflightAdvice (..), TransientPreflightPolicy, adviseTransientPreflight)

data FleetPreflightGate = FleetPreflightGate
    { fpgNowMs :: !(IO Int64)
    , fpgLog :: !(String -> IO ())
    , fpgStore :: !FleetPreflightStore
    , fpgAccount :: !Text
    , fpgBackoffPolicy :: !BackoffPolicy
    , fpgTransientPolicy :: !TransientPreflightPolicy
    , fpgBlockedUntilMs :: !(IORef Int64)
    , fpgTransientCount :: !(IORef Int)
    }

{- | 'classifyAutoStartError', except that a clock-skew rejection (@-1021@) is
transient: a slow request can cause one, and no operator change is needed.
-}
fleetPreflightErrorClass :: String -> ErrorClass
fleetPreflightErrorClass err
    | beiCode (parseBinanceError err) == Just (-1021) || "recvwindow" `isInfixOf` map toLower err = ErrTransient
    | otherwise = classifyAutoStartError err

-- | Create the gate, restoring a persisted pause that belongs to the same account.
openFleetPreflightGate ::
    IO Int64 ->
    (String -> IO ()) ->
    FleetPreflightStore ->
    Text ->
    BackoffPolicy ->
    TransientPreflightPolicy ->
    IO FleetPreflightGate
openFleetPreflightGate nowMs logLine store account backoffPolicy transientPolicy = do
    gate <- FleetPreflightGate nowMs logLine store account backoffPolicy transientPolicy <$> newIORef 0 <*> newIORef 0
    persisted <- readFleetPreflightFile store
    now <- nowMs
    case persisted of
        Left err -> logGate gate ("ignoring the persisted pause (" ++ err ++ ").")
        Right mState ->
            case clampFleetPreflight now (maybe 0 (restoreLimitMs backoffPolicy . fpsClass) mState) mState of
                Just state
                    | fpsAccount state == account && fpsUntilMs state > now ->
                        pauseUntil gate now (fpsUntilMs state) (fpsClass state) "restored after restart"
                _ -> pure ()
    pure gate

-- | The longest pause a restart may restore: the window the class arms.
restoreLimitMs :: BackoffPolicy -> ErrorClass -> Int64
restoreLimitMs policy cls =
    1000 * fromIntegral (if cls == ErrPermanent then bpPermanentOpenSec policy else bpAuthCircuitOpenSec policy)

-- | Feed the outcome of one position scan to the gate.
recordFleetPreflight :: FleetPreflightGate -> Either String a -> IO ()
recordFleetPreflight gate (Right _) = do
    writeIORef (fpgBlockedUntilMs gate) 0
    writeIORef (fpgTransientCount gate) 0
    clearFleetPreflightFile (fpgStore gate) >>= either (logGate gate . ("could not clear the persisted pause: " ++)) pure
recordFleetPreflight gate (Left err) = do
    now <- fpgNowMs gate
    count <- readIORef (fpgTransientCount gate)
    let cls = fleetPreflightErrorClass err
        advice = adviseTransientPreflight (fpgBackoffPolicy gate) (fpgTransientPolicy gate) now count (Just cls)
        persistentPause openSec = do
            let untilMs = now + fromIntegral openSec * 1000
            pauseUntil gate now untilMs cls "armed"
            written <- writeFleetPreflightFile (fpgStore gate) (FleetPreflightState cls untilMs (fpgAccount gate))
            either (logGate gate . ("could not persist the pause: " ++)) pure written
    writeIORef (fpgTransientCount gate) (tpaCounter advice)
    case cls of
        ErrAuth -> persistentPause (bpAuthCircuitOpenSec (fpgBackoffPolicy gate))
        ErrPermanent -> persistentPause (bpPermanentOpenSec (fpgBackoffPolicy gate))
        _ -> case tpaArmUntilMs advice of
            Just (untilMs, armedClass) ->
                pauseUntil gate now untilMs armedClass ("armed after " ++ show (tpaCounter advice) ++ " consecutive failures")
            Nothing -> pure ()

-- | Milliseconds until the next scan is allowed; zero when it is allowed now.
fleetPreflightRemainingMs :: FleetPreflightGate -> IO Int64
fleetPreflightRemainingMs gate = do
    untilMs <- readIORef (fpgBlockedUntilMs gate)
    now <- fpgNowMs gate
    pure (max 0 (untilMs - now))

-- | Sleep in steps of at most @pollSec@ seconds until the next scan is allowed.
waitForFleetPreflight :: (Int -> IO ()) -> Int -> FleetPreflightGate -> IO ()
waitForFleetPreflight sleepSec pollSec gate = do
    remainingMs <- fleetPreflightRemainingMs gate
    when (remainingMs > 0) $ do
        let remainingSec = fromIntegral ((remainingMs + 999) `div` 1000)
        sleepSec (max 1 (min pollSec remainingSec))
        waitForFleetPreflight sleepSec pollSec gate

pauseUntil :: FleetPreflightGate -> Int64 -> Int64 -> ErrorClass -> String -> IO ()
pauseUntil gate now untilMs cls why = do
    writeIORef (fpgBlockedUntilMs gate) untilMs
    logGate gate $
        why
            ++ " ("
            ++ errorClassDescription cls
            ++ "); no position scan for ~"
            ++ show (max 0 (untilMs - now) `div` 1000)
            ++ "s."

logGate :: FleetPreflightGate -> String -> IO ()
logGate gate message = fpgLog gate ("Live bot auto-start position-scan pause: " ++ message)
