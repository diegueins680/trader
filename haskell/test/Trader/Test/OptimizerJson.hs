{-# LANGUAGE OverloadedStrings #-}

module Trader.Test.OptimizerJson (
    optimizerJsonSuite,
) where

import Control.Monad (forM_, unless)
import Data.Aeson (Value (..), encode, object, (.=))
import qualified Data.Aeson.Key as Key
import qualified Data.Aeson.KeyMap as KM
import Data.ByteString.Builder (Builder)
import qualified Data.ByteString.Builder as BB
import qualified Data.ByteString.Lazy as BL
import Data.List (sortOn)
import qualified Data.Text as T
import qualified Data.Vector as V

import Trader.Optimizer.Json (encodePretty)

-- Combo identities and UUIDs hash these bytes, so they must never change.
optimizerJsonSuite :: [(String, IO ())]
optimizerJsonSuite =
    [ ("encodePretty bytes match the reference renderer", testMatchesReference)
    ]

testMatchesReference :: IO ()
testMatchesReference =
    forM_ samples $ \sample ->
        unless (encodePretty sample == referencePretty sample) $
            ioError (userError ("encodePretty changed its bytes for " ++ show sample))

samples :: [Value]
samples =
    [ Null
    , Bool True
    , Number 0
    , Number 1.7880168488994656e-2
    , Number (-12345678901234567890)
    , String ""
    , String "quote \" backslash \\ newline \n tab \t control \1 unicode \233\8364\128512"
    , Array V.empty
    , Object KM.empty
    , object
        [ "params"
            .= object
                [ "binanceSymbol" .= ("DOTUSDT" :: T.Text)
                , "bars" .= (193 :: Int)
                , "baseOpenThreshold" .= (9.834747899446345e-3 :: Double)
                , "confidenceSizing" .= True
                , "nested" .= [object ["z" .= Null, "a" .= ([1, 2, 3] :: [Int])], Array V.empty]
                , "\233key with space" .= ("v" :: T.Text)
                ]
        , "openThreshold" .= (0 :: Int)
        , "objective" .= ("annualized-equity" :: T.Text)
        ]
    ]

-- The renderer as it was before scalars were appended without an intermediate buffer.
referencePretty :: Value -> BL.ByteString
referencePretty val = BB.toLazyByteString (renderValue 0 val)
  where
    renderValue :: Int -> Value -> Builder
    renderValue indent v =
        case v of
            Object obj -> renderObject indent obj
            Array arr -> renderArray indent arr
            _ -> BB.lazyByteString (encode v)
    renderObject indent obj
        | KM.null obj = BB.string7 "{}"
        | otherwise =
            let indent' = indent + 2
                pairs = sortOn (Key.toText . fst) (KM.toList obj)
                rendered = map (renderPair indent') pairs
             in BB.string7 "{\n" <> mconcat (sep rendered) <> BB.char7 '\n' <> spaces indent <> BB.char7 '}'
    renderArray indent arr
        | V.null arr = BB.string7 "[]"
        | otherwise =
            let indent' = indent + 2
                rendered = map (\v -> spaces indent' <> renderValue indent' v) (V.toList arr)
             in BB.string7 "[\n" <> mconcat (sep rendered) <> BB.char7 '\n' <> spaces indent <> BB.char7 ']'
    renderPair indent (k, v) =
        spaces indent <> BB.lazyByteString (encode (String (Key.toText k))) <> BB.string7 ": " <> renderValue indent v
    spaces n = BB.string7 (replicate n ' ')
    sep [] = []
    sep [x] = [x]
    sep (x : xs) = x : BB.string7 ",\n" : sep xs
