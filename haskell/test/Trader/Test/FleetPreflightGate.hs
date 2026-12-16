{-# LANGUAGE OverloadedStrings #-}

module Trader.Test.FleetPreflightGate (
    fleetPreflightGateSuite,
) where

import Control.Exception (bracket)
import Control.Monad (replicateM_, unless, when)
import Data.IORef (IORef, modifyIORef', newIORef, readIORef, writeIORef)
import Data.Int (Int64)
import Data.Text (Text)
import System.Directory (doesFileExist, getTemporaryDirectory, removeFile)
import System.IO (hClose, openTempFile)

import Trader.App.AutoStartBackoff (ErrorClass (..), defaultBackoffPolicy)
import Trader.App.FleetPreflightBackoff (FleetPreflightStore (..))
import Trader.App.FleetPreflightGate
import Trader.App.TransientPreflightBackoff (defaultTransientPreflightPolicy)

fleetPreflightGateSuite :: [(String, IO ())]
fleetPreflightGateSuite =
    [ ("clock skew is transient, a rejected key is not", testClockSkewIsTransient)
    , ("an auth failure pauses for the auth window and survives a restart", testAuthSurvivesRestart)
    , ("new credentials are tried at once after a restart", testNewAccountNotPaused)
    , ("a success clears the pause and its file", testSuccessClears)
    , ("only a run of transient failures pauses, and not across a restart", testTransientRun)
    , ("waiting ends exactly when the pause does", testWaitEnds)
    ]

authError, skewError, unavailableError :: String
authError = "futures/positionRisk HTTP 401: {\"code\":-2015,\"msg\":\"Invalid API-key, IP, or permissions for action\"}"
skewError = "futures/positionRisk HTTP 400: {\"code\":-1021,\"msg\":\"Timestamp for this request is outside of the recvWindow.\"}"
unavailableError = "futures/positionRisk HTTP 503: Service Unavailable"

start :: Int64
start = 1800000000000

withStore :: (IORef Int64 -> FleetPreflightStore -> IO a) -> IO a
withStore action = bracket create remove run
  where
    create = do
        dir <- getTemporaryDirectory
        (path, h) <- openTempFile dir "trader-fleet-gate.json"
        hClose h
        removeFile path
        pure path
    remove path = do
        exists <- doesFileExist path
        when exists (removeFile path)
    run path = do
        clock <- newIORef start
        action clock (FleetPreflightStore path)

open :: IORef Int64 -> FleetPreflightStore -> Text -> IO FleetPreflightGate
open clock store account =
    openFleetPreflightGate (readIORef clock) (const (pure ())) store account defaultBackoffPolicy defaultTransientPreflightPolicy

failWith :: FleetPreflightGate -> String -> IO ()
failWith gate err = recordFleetPreflight gate (Left err :: Either String ())

expectRemaining :: String -> Int64 -> FleetPreflightGate -> IO ()
expectRemaining label expected gate = fleetPreflightRemainingMs gate >>= expectEq label expected

testClockSkewIsTransient :: IO ()
testClockSkewIsTransient = do
    expectEq "clock skew" ErrTransient (fleetPreflightErrorClass skewError)
    expectEq "rejected key" ErrAuth (fleetPreflightErrorClass authError)
    withStore $ \clock store -> do
        gate <- open clock store "a"
        failWith gate skewError
        expectRemaining "one clock-skew error does not pause" 0 gate

testAuthSurvivesRestart :: IO ()
testAuthSurvivesRestart = withStore $ \clock store -> do
    gate <- open clock store "a"
    failWith gate authError
    expectRemaining "armed" 3600000 gate
    writeIORef clock (start + 600000)
    open clock store "a" >>= expectRemaining "restored" 3000000
    writeIORef clock (start + 3600000)
    open clock store "a" >>= expectRemaining "expired" 0

testNewAccountNotPaused :: IO ()
testNewAccountNotPaused = withStore $ \clock store -> do
    gate <- open clock store "a"
    failWith gate authError
    open clock store "b" >>= expectRemaining "other account" 0

testSuccessClears :: IO ()
testSuccessClears = withStore $ \clock store -> do
    gate <- open clock store "a"
    failWith gate authError
    recordFleetPreflight gate (Right ())
    expectRemaining "cleared" 0 gate
    exists <- doesFileExist (fpsPath store)
    expectEq "file removed" False exists

testTransientRun :: IO ()
testTransientRun = withStore $ \clock store -> do
    gate <- open clock store "a"
    replicateM_ 4 (failWith gate unavailableError)
    expectRemaining "below threshold" 0 gate
    failWith gate unavailableError
    expectRemaining "at threshold" 60000 gate
    open clock store "a" >>= expectRemaining "restart forgets transient pauses" 0
    recordFleetPreflight gate (Right ())
    failWith gate unavailableError
    expectRemaining "a success restarts the count" 0 gate

testWaitEnds :: IO ()
testWaitEnds = withStore $ \clock store -> do
    gate <- open clock store "a"
    replicateM_ 5 (failWith gate unavailableError)
    sleeps <- newIORef []
    let sleep sec = do
            modifyIORef' sleeps (sec :)
            modifyIORef' clock (+ (fromIntegral sec * 1000))
    waitForFleetPreflight sleep 25 gate
    readIORef sleeps >>= expectEq "sleep steps" [10, 25, 25]

expectEq :: (Eq a, Show a) => String -> a -> a -> IO ()
expectEq label expected actual =
    unless (expected == actual) (error (label ++ ": expected " ++ show expected ++ ", got " ++ show actual))
