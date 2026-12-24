{-# LANGUAGE NumericUnderscores #-}
{-# LANGUAGE OverloadedStrings #-}

module Trader.Test.FleetPreflightBackoff (
    fleetPreflightBackoffSuite,
) where

import Control.Exception (bracket)
import Control.Monad (unless, when)
import qualified Data.ByteString.Lazy.Char8 as BL8
import Data.Int (Int64)
import System.Directory (doesFileExist, removeFile)
import System.IO (hClose, openTempFile)

import Trader.App.AutoStartBackoff (ErrorClass (..))
import Trader.App.FleetPreflightBackoff (
    FleetPreflightState (..),
    FleetPreflightStore (..),
    clampFleetPreflight,
    clearFleetPreflightFile,
    decodeFleetPreflight,
    defaultFleetPreflightPath,
    encodeFleetPreflight,
    readFleetPreflightFile,
    stalenessWindowMs,
    writeFleetPreflightFile,
 )

fleetPreflightBackoffSuite :: [(String, IO ())]
fleetPreflightBackoffSuite =
    [ ("encode/decode round-trips an ErrAuth state", testRoundTripAuth)
    , ("encode/decode round-trips an ErrPermanent state", testRoundTripPermanent)
    , ("decode rejects a persisted ErrTransient state", testRejectTransient)
    , ("decode rejects a persisted ErrUnknown state", testRejectUnknown)
    , ("decode rejects a future schemaVersion", testRejectSchemaVersion)
    , ("decode rejects malformed JSON without throwing", testDecodeMalformed)
    , ("decode rejects valid JSON that is missing required fields", testDecodeMissingFields)
    , ("clamp drops a stale past until-ms", testClampStaleDropped)
    , ("clamp keeps an until-ms within slack window", testClampWithinSlack)
    , ("clamp caps a far-future until-ms", testClampFarFuture)
    , ("clamp preserves a reasonable until-ms", testClampPreserves)
    , ("clamp on Nothing returns Nothing", testClampNothing)
    , ("defaultFleetPreflightPath lives under .tmp/trader", testDefaultPath)
    , ("writeFleetPreflightFile / readFleetPreflightFile round-trip", testFileRoundTrip)
    , ("readFleetPreflightFile returns Right Nothing when file is absent", testReadAbsent)
    , ("readFleetPreflightFile returns Left on corrupted file (never throws)", testReadCorrupted)
    , ("clearFleetPreflightFile is idempotent", testClearIdempotent)
    , ("clearFleetPreflightFile removes a prior write", testClearRemovesFile)
    ]

now :: Int64
now = 1_800_000_000_000 -- fixed epoch ms used for determinism

-- 1 hour in ms, the default bpAuthCircuitOpenSec * 1000.
maxOpenMs :: Int64
maxOpenMs = 3_600_000

testRoundTripAuth :: IO ()
testRoundTripAuth = do
    let s = FleetPreflightState{fpsClass = ErrAuth, fpsUntilMs = now + 1_234_567, fpsAccount = "account"}
        enc = encodeFleetPreflight s
    case decodeFleetPreflight enc of
        Left err -> error ("decode failed: " ++ err)
        Right Nothing -> error "decode returned Right Nothing on a valid auth state"
        Right (Just back) -> expectEq "round-trip" s back

testRoundTripPermanent :: IO ()
testRoundTripPermanent = do
    let s = FleetPreflightState{fpsClass = ErrPermanent, fpsUntilMs = now + 7_200_000, fpsAccount = "account"}
        enc = encodeFleetPreflight s
    case decodeFleetPreflight enc of
        Left err -> error ("decode failed: " ++ err)
        Right Nothing -> error "decode returned Right Nothing on a valid permanent state"
        Right (Just back) -> expectEq "round-trip permanent" s back

{- | Even though we can *encode* a transient state (because the map is
total), decoding it must refuse: persisting transient would freeze
the loop across restarts for a failure class that was supposed to
heal on the regular poll cadence.
-}
testRejectTransient :: IO ()
testRejectTransient = do
    let bs = BL8.pack "{\"schemaVersion\":2,\"class\":\"transient\",\"untilMs\":1800003600000,\"account\":\"account\"}"
    case decodeFleetPreflight bs of
        Right Nothing -> pure ()
        Right (Just s) -> error ("decoder accepted transient: " ++ show s)
        Left err -> error ("decoder failed hard on transient filter: " ++ err)

testRejectUnknown :: IO ()
testRejectUnknown = do
    let bs = BL8.pack "{\"schemaVersion\":2,\"class\":\"unknown\",\"untilMs\":1800003600000,\"account\":\"account\"}"
    case decodeFleetPreflight bs of
        Right Nothing -> pure ()
        Right (Just s) -> error ("decoder accepted unknown: " ++ show s)
        Left err -> error ("decoder failed hard on unknown filter: " ++ err)

testRejectSchemaVersion :: IO ()
testRejectSchemaVersion = do
    let bs = BL8.pack "{\"schemaVersion\":3,\"class\":\"auth\",\"untilMs\":1800003600000,\"account\":\"account\"}"
    case decodeFleetPreflight bs of
        Right Nothing -> pure ()
        Right (Just s) -> error ("decoder accepted v3: " ++ show s)
        Left err -> error ("decoder failed hard on schemaVersion filter: " ++ err)

testDecodeMalformed :: IO ()
testDecodeMalformed = do
    let bs = BL8.pack "{not valid json at all,,,,}"
    case decodeFleetPreflight bs of
        Left _ -> pure ()
        Right _ -> error "decoder accepted malformed JSON"

testDecodeMissingFields :: IO ()
testDecodeMissingFields = do
    let bs = BL8.pack "{\"schemaVersion\":2,\"class\":\"auth\"}" -- missing untilMs
    case decodeFleetPreflight bs of
        Right Nothing -> pure ()
        other -> error ("decoder did not reject missing untilMs: " ++ show other)

testClampStaleDropped :: IO ()
testClampStaleDropped = do
    -- untilMs is more than stalenessWindowMs in the past, so the gate is stale
    let s = FleetPreflightState{fpsClass = ErrAuth, fpsUntilMs = now - stalenessWindowMs - 1_000, fpsAccount = "account"}
    case clampFleetPreflight now maxOpenMs (Just s) of
        Nothing -> pure ()
        Just s' -> error ("stale sentinel not dropped: " ++ show s')

testClampWithinSlack :: IO ()
testClampWithinSlack = do
    -- Just inside the slack window — must be kept.
    let s = FleetPreflightState{fpsClass = ErrAuth, fpsUntilMs = now - 1_000, fpsAccount = "account"}
    case clampFleetPreflight now maxOpenMs (Just s) of
        Just s' -> expectEq "clamp kept within-slack" s s'
        Nothing -> error "within-slack sentinel dropped"

testClampFarFuture :: IO ()
testClampFarFuture = do
    -- A corrupt/bogus write dated well past the auth-circuit window.
    let s = FleetPreflightState{fpsClass = ErrAuth, fpsUntilMs = now + maxOpenMs * 100, fpsAccount = "account"}
    case clampFleetPreflight now maxOpenMs (Just s) of
        Just s' -> do
            expectEq "clamp class preserved" ErrAuth (fpsClass s')
            expectEq
                "clamp caps untilMs at now + maxOpenMs"
                (now + maxOpenMs)
                (fpsUntilMs s')
        Nothing -> error "far-future sentinel dropped (should clamp, not drop)"

testClampPreserves :: IO ()
testClampPreserves = do
    let s = FleetPreflightState{fpsClass = ErrPermanent, fpsUntilMs = now + 100_000, fpsAccount = "account"}
    case clampFleetPreflight now maxOpenMs (Just s) of
        Just s' -> expectEq "clamp preserves reasonable value" s s'
        Nothing -> error "reasonable sentinel dropped"

testClampNothing :: IO ()
testClampNothing = do
    case clampFleetPreflight now maxOpenMs Nothing of
        Nothing -> pure ()
        Just s' -> error ("clamp Nothing returned Just " ++ show s')

testDefaultPath :: IO ()
testDefaultPath = do
    let p = defaultFleetPreflightPath "/tmp/project"
    expectEq
        "defaultFleetPreflightPath layout"
        "/tmp/project/.tmp/trader/fleet_preflight_backoff.json"
        p

withTempStore :: (FleetPreflightStore -> IO a) -> IO a
withTempStore =
    bracket
        ( do
            (p, h) <- openTempFile "/tmp" "trader-fpb-test.json"
            hClose h
            removeFile p -- start from absent to match the production contract
            pure (FleetPreflightStore{fpsPath = p})
        )
        ( \store -> do
            exists <- doesFileExist (fpsPath store)
            when exists (removeFile (fpsPath store))
        )

testFileRoundTrip :: IO ()
testFileRoundTrip = withTempStore $ \store -> do
    let s = FleetPreflightState{fpsClass = ErrAuth, fpsUntilMs = now + 1_500_000, fpsAccount = "account"}
    writeResult <- writeFleetPreflightFile store s
    case writeResult of
        Left err -> error ("write failed: " ++ err)
        Right _ -> pure ()
    readResult <- readFleetPreflightFile store
    case readResult of
        Left err -> error ("read failed: " ++ err)
        Right Nothing -> error "read returned Nothing after a successful write"
        Right (Just back) -> expectEq "file round-trip" s back

testReadAbsent :: IO ()
testReadAbsent = withTempStore $ \store -> do
    -- withTempStore already removed the file
    readResult <- readFleetPreflightFile store
    case readResult of
        Right Nothing -> pure ()
        other -> error ("read on absent file did not return Right Nothing: " ++ show other)

testReadCorrupted :: IO ()
testReadCorrupted = withTempStore $ \store -> do
    -- write gibberish directly
    writeFile (fpsPath store) "not json {{{,,,}}}"
    readResult <- readFleetPreflightFile store
    case readResult of
        Left _ -> pure () -- hard parse error is reported, not thrown
        Right Nothing -> pure () -- also acceptable: silently treat as empty
        Right (Just s) -> error ("read accepted corrupted file: " ++ show s)

testClearIdempotent :: IO ()
testClearIdempotent = withTempStore $ \store -> do
    r1 <- clearFleetPreflightFile store
    case r1 of
        Right _ -> pure ()
        Left err -> error ("first clear failed: " ++ err)
    r2 <- clearFleetPreflightFile store
    case r2 of
        Right _ -> pure ()
        Left err -> error ("second clear failed (not idempotent): " ++ err)

testClearRemovesFile :: IO ()
testClearRemovesFile = withTempStore $ \store -> do
    let s = FleetPreflightState{fpsClass = ErrAuth, fpsUntilMs = now + 100_000, fpsAccount = "account"}
    writeResult <- writeFleetPreflightFile store s
    case writeResult of
        Left err -> error ("prep write failed: " ++ err)
        Right _ -> pure ()
    existsBefore <- doesFileExist (fpsPath store)
    unless existsBefore (error "prep write did not create file")
    clearResult <- clearFleetPreflightFile store
    case clearResult of
        Left err -> error ("clear failed: " ++ err)
        Right _ -> pure ()
    existsAfter <- doesFileExist (fpsPath store)
    when existsAfter (error "clear did not remove file")

expectEq :: (Eq a, Show a) => String -> a -> a -> IO ()
expectEq label expected actual =
    if expected == actual
        then pure ()
        else error (label ++ ": expected " ++ show expected ++ ", got " ++ show actual)
