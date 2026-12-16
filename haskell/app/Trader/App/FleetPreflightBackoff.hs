{-# LANGUAGE NumericUnderscores #-}
{-# LANGUAGE OverloadedStrings #-}

{- |
Module: Trader.App.FleetPreflightBackoff

Engineering rationale (engineering review 2026-12-13)
=====================================================

Yesterday's shipset added an in-memory fleet-preflight backoff gate
('fleetPreflightBackoffRef' in @Main.hs@) that correctly collapses
in-process preflight retries from one-per-30s to one-per-circuit-open
window after a Binance @-2015@ failure.

Today's log slice shows a second, residual failure mode that the
in-memory gate does not cover: process restarts (launchd 'KeepAlive=true'
with 'ThrottleInterval=30' plus every manual rebuild) throw away the
gate state, so each restart pays one preflight request + one
@logChanged@ log line before the in-memory gate re-arms itself. Observed
today: 13 restarts, 13 avoidable preflight hits.

This module adds a tiny, pure-round-trip JSON control file whose only
job is to carry @(class, nextAllowedAtMs, account)@ across restarts so the loop
can short-circuit on startup before touching Binance.

Invariants exercised in 'Trader.Test.FleetPreflightBackoff':

  * 'encodeFleetPreflight' . 'decodeFleetPreflight' = Right . id
    (JSON round-trip; sanity for schema drift).
  * 'decodeFleetPreflight' rejects any other class than 'ErrAuth' or
    'ErrPermanent' so a stale @ErrTransient@ sentinel cannot freeze the
    loop (transient healing is policy-controlled, not restart-sticky).
  * 'decodeFleetPreflight' rejects malformed JSON without throwing
    (returns 'Left') so a corrupt or truncated file never crashes the
    auto-start loop at startup.
  * 'clampFleetPreflight' caps 'until' at
    @now + bpAuthCircuitOpenSec * 1000@ so a bogus far-future timestamp
    (e.g. corrupted or written by a buggy future version) cannot freeze
    the loop indefinitely.
  * 'clampFleetPreflight' returns 'Nothing' for 'until' that is already
    in the past (minus a 'stalenessWindowMs' slack) — treat any stale
    sentinel as "ready to retry". This closes the clock-regression /
    long-sleep failure mode.

The schema is intentionally minimal (three fields) and versioned so a
future audit can evolve it without breaking old files in the field.
-}
module Trader.App.FleetPreflightBackoff (
    FleetPreflightState (..),
    FleetPreflightStore (..),
    encodeFleetPreflight,
    decodeFleetPreflight,
    clampFleetPreflight,
    stalenessWindowMs,
    defaultFleetPreflightPath,
    fleetPreflightPathFor,
    readFleetPreflightFile,
    writeFleetPreflightFile,
    clearFleetPreflightFile,
) where

import Control.Exception (IOException)
import Data.Aeson ((.:), (.=))
import qualified Data.Aeson as Aeson
import qualified Data.Aeson.Types as AT
import qualified Data.ByteString.Lazy as BL
import Data.Char (isSpace)
import Data.Int (Int64)
import Data.List (dropWhileEnd)
import Data.Text (Text)
import System.Directory (createDirectoryIfMissing, doesFileExist, removeFile, renameFile)
import System.FilePath (takeDirectory, (</>))
import System.IO (hClose, openTempFile)

import Trader.App.AsyncSafe (trySync)
import Trader.App.AutoStartBackoff (ErrorClass (..))

-- | Persisted record. Minimal by design.
data FleetPreflightState = FleetPreflightState
    { fpsClass :: !ErrorClass
    -- ^ Classification that armed the gate. Only 'ErrAuth' and
    --   'ErrPermanent' are allowed on read; other values round-trip
    --   but 'decodeFleetPreflight' refuses to accept them.
    , fpsUntilMs :: !Int64
    -- ^ Epoch milliseconds at which the loop may re-attempt the
    --   preflight 'futures/positionRisk' call.
    , fpsAccount :: !Text
    -- ^ Tenant key (a digest of the API credentials) the failure belongs to,
    --   so new credentials are tried at once after a restart.
    }
    deriving (Eq, Show)

-- | Filesystem contract: a single JSON file path. Pure for testing.
newtype FleetPreflightStore = FleetPreflightStore
    { fpsPath :: FilePath
    }
    deriving (Eq, Show)

{- | How far in the past a persisted 'fpsUntilMs' is still accepted
  before 'clampFleetPreflight' drops the record. Chosen to absorb
  normal monotonic-clock skew without re-arming a gate that should
  have long since expired. 1 minute.
-}
stalenessWindowMs :: Int64
stalenessWindowMs = 60_000

{- | Serialize to canonical JSON. Field names are stable; the schema
  version is encoded so future audits can migrate without silent
  breakage.
-}
encodeFleetPreflight :: FleetPreflightState -> BL.ByteString
encodeFleetPreflight s =
    Aeson.encode $
        Aeson.object
            [ "schemaVersion" .= (2 :: Int)
            , "class" .= errorClassJsonCode (fpsClass s)
            , "untilMs" .= fpsUntilMs s
            , "account" .= fpsAccount s
            ]

{- | Parse the persisted JSON. Rejects:

    * malformed JSON (returns 'Left' from 'Aeson.eitherDecode');
    * unknown schema versions (strict '==' match on 2);
    * any class other than 'ErrAuth' or 'ErrPermanent' — a stale
      transient gate must never persist.

  Returns 'Right (Just s)' on success. Returns 'Right Nothing' when
  the file is syntactically valid JSON but the semantic filter
  rejects it; callers should delete the file in that case to avoid
  the same warning on the next startup. Returns 'Left msg' for hard
  parse errors.
-}
decodeFleetPreflight :: BL.ByteString -> Either String (Maybe FleetPreflightState)
decodeFleetPreflight bs =
    case Aeson.eitherDecode bs of
        Left err -> Left err
        Right v -> Right (AT.parseMaybe parser v)
  where
    parser = Aeson.withObject "FleetPreflightState" $ \o -> do
        schemaVersion <- o .: "schemaVersion" :: AT.Parser Int
        if schemaVersion /= 2
            then fail ("unsupported schemaVersion=" ++ show schemaVersion)
            else do
                code <- o .: "class" :: AT.Parser String
                cls <- case errorClassFromJsonCode code of
                    Just c -> pure c
                    Nothing -> fail ("unknown class code: " ++ code)
                case cls of
                    ErrAuth -> pure ()
                    ErrPermanent -> pure ()
                    _ -> fail ("class not persistable: " ++ code)
                untilMs <- o .: "untilMs" :: AT.Parser Int64
                account <- o .: "account"
                pure FleetPreflightState{fpsClass = cls, fpsUntilMs = untilMs, fpsAccount = account}

{- | Pure safety filter applied after decode and before use. See module
  header for the invariants. Returns 'Nothing' when the persisted
  gate is already stale (loop should retry) or when the gate would
  park the loop beyond the maximum allowed sleep window (clamp to
  the auth-circuit window).

@
  clampFleetPreflight now maxOpenMs (Just s)
@

preconditions:

  * @maxOpenMs > 0@
  * @now@ is a monotonic timestamp from the same clock that produced
    @fpsUntilMs@ at write time (both in epoch-ms from 'getTimestampMs').
-}
clampFleetPreflight ::
    -- | now (epoch ms)
    Int64 ->
    -- | max open window (ms), e.g. 'bpAuthCircuitOpenSec' * 1000
    Int64 ->
    Maybe FleetPreflightState ->
    Maybe FleetPreflightState
clampFleetPreflight _ _ Nothing = Nothing
clampFleetPreflight now maxOpenMs (Just s)
    | fpsUntilMs s + stalenessWindowMs < now = Nothing
    | fpsUntilMs s > now + maxOpenMs =
        Just s{fpsUntilMs = now + maxOpenMs}
    | otherwise = Just s

{- | Default location of the backoff file, expressed relative to the
  trader project's @.tmp/trader@ state directory. Caller passes the
  project root (typically 'getCurrentDirectory' at startup) so the
  path resolution matches the existing @.tmp@ layout.
-}
defaultFleetPreflightPath :: FilePath -> FilePath
defaultFleetPreflightPath projectRoot =
    projectRoot </> ".tmp" </> "trader" </> "fleet_preflight_backoff.json"

{- | Where the pause is saved: @TRADER_FLEET_PREFLIGHT_BACKOFF_PATH@ when set,
  else the state directory (@TRADER_STATE_DIR@, a persistent volume in the
  Docker deployment), else 'defaultFleetPreflightPath' under the project root.
-}
fleetPreflightPathFor ::
    -- | @TRADER_FLEET_PREFLIGHT_BACKOFF_PATH@
    Maybe FilePath ->
    -- | @TRADER_STATE_DIR@
    Maybe FilePath ->
    -- | project root
    FilePath ->
    FilePath
fleetPreflightPathFor mOverride mStateDir projectRoot =
    case (nonBlank =<< mOverride, nonBlank =<< mStateDir) of
        (Just path, _) -> path
        (Nothing, Just dir) -> dir </> "fleet_preflight_backoff.json"
        (Nothing, Nothing) -> defaultFleetPreflightPath projectRoot
  where
    nonBlank s = let t = dropWhile isSpace s in if null t then Nothing else Just (dropWhileEnd isSpace t)

{- | Read the persisted gate, if any. Never throws.

    * @Right (Just state)@: the file is present and valid.
    * @Right Nothing@: no file, or the semantic filter rejected it.
    * @Left message@: the file could not be read or is not JSON.
-}
readFleetPreflightFile ::
    FleetPreflightStore ->
    IO (Either String (Maybe FleetPreflightState))
readFleetPreflightFile store = do
    exists <- doesFileExist (fpsPath store)
    if not exists
        then pure (Right Nothing)
        else do
            result <- trySync (BL.readFile (fpsPath store)) :: IO (Either IOException BL.ByteString)
            case result of
                Left ioe -> pure (Left ("io error reading " ++ fpsPath store ++ ": " ++ show ioe))
                Right bs -> case decodeFleetPreflight bs of
                    Left err -> pure (Left ("decode error on " ++ fpsPath store ++ ": " ++ err))
                    Right Nothing -> pure (Right Nothing)
                    Right (Just s) -> pure (Right (Just s))

{- | Atomically write the gate to disk via temp-file + rename. Never
  throws on IO failure — the caller is expected to log, not crash.
-}
writeFleetPreflightFile :: FleetPreflightStore -> FleetPreflightState -> IO (Either String ())
writeFleetPreflightFile store s = do
    let path = fpsPath store
        dir = takeDirectory path
    result <- trySync $ do
        createDirectoryIfMissing True dir
        (tmp, h) <- openTempFile dir "fleet_preflight_backoff.json.tmp"
        BL.hPut h (encodeFleetPreflight s)
        hClose h
        renameFile tmp path
    case result :: Either IOException () of
        Left ioe -> pure (Left ("io error writing " ++ path ++ ": " ++ show ioe))
        Right _ -> pure (Right ())

-- | Remove the gate file if it exists. Idempotent; never throws.
clearFleetPreflightFile :: FleetPreflightStore -> IO (Either String ())
clearFleetPreflightFile store = do
    let path = fpsPath store
    exists <- doesFileExist path
    if not exists
        then pure (Right ())
        else do
            result <- trySync (removeFile path) :: IO (Either IOException ())
            case result of
                Left ioe -> pure (Left ("io error removing " ++ path ++ ": " ++ show ioe))
                Right _ -> pure (Right ())

-- Internal JSON code mapping. Kept here so a future schema v2 can
-- round-trip old v1 files without touching 'ErrorClass' semantics.
errorClassJsonCode :: ErrorClass -> String
errorClassJsonCode ErrAuth = "auth"
errorClassJsonCode ErrPermanent = "permanent"
errorClassJsonCode ErrTransient = "transient"
errorClassJsonCode ErrUnknown = "unknown"

errorClassFromJsonCode :: String -> Maybe ErrorClass
errorClassFromJsonCode "auth" = Just ErrAuth
errorClassFromJsonCode "permanent" = Just ErrPermanent
errorClassFromJsonCode "transient" = Just ErrTransient
errorClassFromJsonCode "unknown" = Just ErrUnknown
errorClassFromJsonCode _ = Nothing
