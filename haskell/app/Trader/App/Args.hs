{-# LANGUAGE ApplicativeDo #-}
{-# LANGUAGE RecordWildCards #-}

module Trader.App.Args (
    Args (..),
    resolveBarsForCsv,
    resolveBarsForBinance,
    resolveBarsForPlatform,
    normalizeBarsForLookback,
    applyBackendAutostartSizingDefault,
    positioningCode,
    parsePositioning,
    intrabarFillCode,
    parseIntrabarFill,
    opts,
    argBinanceMarket,
    argLookback,
    normalizeEpochMs,
    parseTimestampMs,
    validateArgs,
) where

import Control.Applicative (many, (<|>))
import Control.Monad (forM_, when)
import Data.Char (isAsciiLower, isAsciiUpper, isDigit, toLower, toUpper)
import Data.Int (Int64)
import Data.List (intercalate)
import Data.Maybe (fromMaybe, isJust, isNothing, mapMaybe)
import Data.Time (defaultTimeLocale, parseTimeM)
import Data.Time.Clock.POSIX (utcTimeToPOSIXSeconds)
import Text.Read (readMaybe)

import Options.Applicative

import Trader.Binance (BinanceMarket (..))
import Trader.BotStartSemantics (adoptionMaxPositionSizeCap, adoptionMaxWalkForwardSharpeStd, adoptionMinEdgeFloor, adoptionMinTradeCount, adoptionMinWalkForwardSharpeMean)
import Trader.CapitalPreservation (CapitalPreservationConfig (..), defaultCapitalPreservationConfig)
import Trader.CostCalibration (CostCalibrationConfig (..), defaultCostCalibrationConfig)
import Trader.Duration (TimeWindow, lookbackBarsFrom, parseIntervalSeconds, parseTimeWindow)
import Trader.LstmDefaults (defaultLstmAdamBeta1, defaultLstmAdamBeta2, defaultLstmAdamEps)
import Trader.Method (Method (..), methodCode, methodIsTechnicalAnalysis, parseMethod, runtimeMethod)
import Trader.Normalization (NormType (..), parseNormType)
import Trader.Optimization (TuneObjective (..), defaultMaxThresholdCandidates, parseTuneObjective, tuneObjectiveCode)
import Trader.Platform (
    Platform (..),
    isPlatformInterval,
    parsePlatform,
    platformCode,
    platformDefaultBars,
    platformIntervalsCsv,
    platformSupportsTrading,
 )
import Trader.PredictionMarkets (PredictionMarketFetchConfig (..), defaultPredictionMarketFetchConfig)
import Trader.Predictors.DecisionTree (
    defaultDecisionTreeMaxDepth,
    defaultDecisionTreeMinLeafSize,
 )
import Trader.Predictors.HMM (defaultHmmIterations)
import Trader.Predictors.KNN (defaultKnnK, defaultKnnMaxExamples)
import Trader.Predictors.Quantile (
    defaultQuantileEpochs,
    defaultQuantileL2,
    defaultQuantileLearningRate,
 )
import Trader.Predictors.TCN (defaultTcnRidgeLambda)
import Trader.Predictors.Transformer (
    defaultTransformerMaxExamples,
    defaultTransformerTemperature,
 )
import Trader.Predictors.Types (
    PredictorSet,
    allPredictors,
    predictorSetFromString,
    predictorSetToCsv,
 )
import Trader.RoiScore (RoiScoreConfig (..), defaultRoiScoreConfig)
import Trader.SensorVariance (defaultSensorVarianceEwmaAlpha)
import Trader.SignalGates (SignalGateConfig (..), defaultSignalGateConfig)
import Trader.Symbol (sanitizeSymbolForPlatform)
import Trader.TechnicalAnalysis.Strategies (RegimeCalibration (..), TechnicalStrategyCalibration (..), defaultRegimeCalibration, defaultTechnicalStrategyCalibration)
import Trader.Text (normalizeKey, trim)
import Trader.Trading (IntrabarFill (..), Positioning (..), defaultTriLayerPriceActionBodyOpenThresholdMult)
import Trader.VolConfGate (
    VolConfGatePreset (..),
    parseVolConfGatePreset,
    volConfGateChoicesCsv,
 )

data Args = Args
    { argData :: Maybe FilePath
    , argPriceCol :: String
    , argHighCol :: Maybe String
    , argLowCol :: Maybe String
    , argBinanceSymbol :: Maybe String
    , argPlatform :: Platform
    , argBinanceFutures :: Bool
    , argBinanceMargin :: Bool
    , argInterval :: String
    , argBars :: Maybe Int
    , argLookbackWindow :: String
    , argLookbackBars :: Maybe Int
    , argBinanceTestnet :: Bool
    , argBinanceApiKey :: Maybe String
    , argBinanceApiSecret :: Maybe String
    , argCoinbaseApiKey :: Maybe String
    , argCoinbaseApiSecret :: Maybe String
    , argCoinbaseApiPassphrase :: Maybe String
    , argBinanceTrade :: Bool
    , argBinanceLive :: Bool
    , argDryRun :: Bool
    , argTradeAutoMethods :: Bool
    , argTradeAllowedMethods :: [Method]
    , argTradeAllowedSymbols :: [String]
    , argTradeMethodMinTrades :: Int
    , argTradeMethodMinTotalReturn :: Double
    , argOrderQuote :: Maybe Double
    , argOrderQuantity :: Maybe Double
    , argOrderQuoteFraction :: Maybe Double
    , argMaxOrderQuote :: Maybe Double
    , argIdempotencyKey :: Maybe String
    , argDexChainId :: Maybe Int
    , argDexBaseToken :: Maybe String
    , argDexQuoteToken :: Maybe String
    , argDexBaseDecimals :: Maybe Int
    , argDexQuoteDecimals :: Maybe Int
    , argDexProtocols :: Maybe String
    , argDexAutoApprove :: Bool
    , argNormalization :: NormType
    , argHiddenSize :: Int
    , argEpochs :: Int
    , argLr :: Double
    , argLstmAdamBeta1 :: Double
    , argLstmAdamBeta2 :: Double
    , argLstmAdamEps :: Double
    , argValRatio :: Double
    , argBacktestRatio :: Double
    , argBacktestSignalDelayBars :: Int
    , argBacktestCostMultiplier :: Double
    , argBacktestFrom :: Maybe String
    , argBacktestTo :: Maybe String
    , argInitialBalance :: Double
    , argTuneRatio :: Double
    , argTuneObjective :: TuneObjective
    , argTunePenaltyMaxDrawdown :: Double
    , argTunePenaltyTurnover :: Double
    , argRoiScoreExpectancyWeight :: Double
    , argRoiScorePaybackCap :: Double
    , argRoiScoreMinActivity :: Int
    , argRoiScoreMinExposure :: Double
    , argRoiScoreZeroRoundTripPenalty :: Double
    , argRoiScoreLowRoundTripPenalty :: Double
    , argRoiScoreZeroActivityPenalty :: Double
    , argRoiScoreLowActivityPenalty :: Double
    , argRoiScoreZeroExposurePenalty :: Double
    , argRoiScoreLowExposurePenalty :: Double
    , argRoiScoreLowExposureGapPenalty :: Double
    , argMinRoundTrips :: Int
    , argTuneMaxThresholdCandidates :: Int
    , argWalkForwardFolds :: Int
    , argWalkForwardEmbargoBars :: Int
    , argPatience :: Int
    , argGradClip :: Maybe Double
    , argSeed :: Int
    , argKalmanDt :: Double
    , argKalmanProcessVar :: Double
    , argKalmanMeasurementVar :: Double
    , argKalmanPhysicsBars :: Int
    , argKalmanPhysicsBacktestRatio :: Double
    , argKalmanPhysicsVolumeEwmaAlpha :: Double
    , argKalmanPhysicsVolumeSignalClamp :: Double
    , argKalmanPhysicsCloseBiasScale :: Double
    , argKalmanPhysicsCandidateValidationRatio :: Double
    , argKalmanPhysicsSmallSampleValidationRatio :: Double
    , argKalmanPhysicsCandidateTrees :: Int
    , argKalmanPhysicsCandidateLearningRate :: Double
    , argSensorVarianceEwmaAlpha :: Double
    , argKalmanSensorCorrelationInflation :: Double
    , argKalmanInnovationInflationThreshold :: Double
    , argKalmanInnovationInflationMax :: Double
    , argPredictors :: PredictorSet
    , argPredictorGbdtTrees :: Int
    , argPredictorGbdtLearningRate :: Double
    , argPredictorCalibrationRatio :: Double
    , argPredictorConformalAlpha :: Double
    , argPredictorTcnRidgeLambda :: Double
    , argPredictorQuantileEpochs :: Int
    , argPredictorQuantileLearningRate :: Double
    , argPredictorQuantileL2 :: Double
    , argPredictorKnnMaxExamples :: Int
    , argPredictorKnnK :: Int
    , argPredictorDecisionTreeMaxDepth :: Int
    , argPredictorDecisionTreeMinLeafSize :: Int
    , argPredictorTransformerTemperature :: Double
    , argPredictorTransformerMaxExamples :: Int
    , argPredictorHmmIterations :: Int
    , argKalmanMarketTopN :: Int
    , argOpenThreshold :: Double
    , argCloseThreshold :: Double
    , argMethod :: Method
    , argPositioning :: Positioning
    , argOptimizeOperations :: Bool
    , argSweepThreshold :: Bool
    , argExogenousDerivatives :: Bool
    , argCrossExchangeCoinbase :: Bool
    , argCrossExchangeSymbol :: Maybe String
    , argExternalData :: Bool
    , argExternalDataCsv :: [FilePath]
    , argExternalDataJson :: [String]
    , argTradeOnly :: Bool
    , argFee :: Double
    , argSlippage :: Double
    , argSpread :: Double
    , argFeeFixed :: Double
    , argFeeMin :: Double
    , argSlippageVolMult :: Double
    , argSlippageImpact :: Double
    , argSlippageImpactPower :: Double
    , argSpreadVolMult :: Double
    , argCostCalibrationMinObservations :: Int
    , argCostCalibrationShrinkageObs :: Double
    , argCostCalibrationWindow :: Int
    , argCostCalibrationFloorFactor :: Double
    , argCostCalibrationMaxPerSide :: Double
    , argCostCalibrationOutlierBound :: Double
    , argIntrabarFill :: IntrabarFill
    , argStopLoss :: Maybe Double
    , argTakeProfit :: Maybe Double
    , argTrailingStop :: Maybe Double
    , argStopLossVolMult :: Double
    , argTakeProfitVolMult :: Double
    , argTrailingStopVolMult :: Double
    , argTakeProfitPartial :: Double
    , argMinHoldBars :: Int
    , argCooldownBars :: Int
    , argMaxHoldBars :: Maybe Int
    , argMaxDrawdown :: Maybe Double
    , argMaxDailyLoss :: Maybe Double
    , argMaxWeeklyLoss :: Maybe Double
    , argRiskPerTrade :: Maybe Double
    , argMaxTradesPerDay :: Maybe Int
    , argExpectancyLookback :: Int
    , argMinExpectancy :: Maybe Double
    , argPerfLookback :: Int
    , argPerfMinWinRate :: Maybe Double
    , argPerfMinProfitFactor :: Maybe Double
    , argLossStreakMax :: Int
    , argLossStreakCooldownBars :: Int
    , argNoTradeWindows :: [TimeWindow]
    , argMaxOpenPositions :: Maybe Int
    , argMaxOpenPerBase :: Maybe Int
    , argMaxGrossExposure :: Maybe Double
    , argMaxNetExposure :: Maybe Double
    , argMaxExposurePerBase :: Maybe Double
    , argMinEdge :: Double
    , argMinSignalToNoise :: Double
    , argSnrSizeWeight :: Double
    , argAdaptiveFilters :: Bool
    , argAdaptiveEdgeBufferMax :: Double
    , argAdaptiveMinSignalToNoiseMax :: Double
    , argAdaptiveKalmanZMinMax :: Double
    , argAdaptiveWinRateSlack :: Double
    , argAdaptiveProfitFactorSlack :: Double
    , argAdaptiveTrendLookbackMax :: Int
    , argMetaLabelFilter :: Bool
    , argMetaLabelMinEdge :: Double
    , argMetaLabelMinConfidence :: Double
    , argMetaLabelRequireBand :: Bool
    , argRegimeParameterBank :: Bool
    , argRegimeBankHysteresis :: Double
    , argRegimeTrendOpenMult :: Double
    , argRegimeMrOpenMult :: Double
    , argRegimeHighVolOpenMult :: Double
    , argRegimeTrendSizeMult :: Double
    , argRegimeMrSizeMult :: Double
    , argRegimeHighVolSizeMult :: Double
    , argMultiTimeframeConsensus :: Bool
    , argMtfFastBars :: Int
    , argMtfMidBars :: Int
    , argMtfSlowBars :: Int
    , argMtfMinAgree :: Int
    , argCrossAssetConfirmation :: Bool
    , argCrossAssetMinBeta :: Double
    , argCrossAssetMinEdge :: Double
    , argPairsStatArb :: Bool
    , argPairsStatArbLookback :: Int
    , argPairsStatArbZEntry :: Double
    , argPairsStatArbSizeMult :: Double
    , argThresholdFactorEnabled :: Bool
    , argThresholdFactorAlpha :: Double
    , argThresholdFactorMin :: Double
    , argThresholdFactorMax :: Double
    , argThresholdFactorFloor :: Double
    , argThresholdFactorEdgeKalWeight :: Double
    , argThresholdFactorEdgeLstmWeight :: Double
    , argThresholdFactorKalmanZWeight :: Double
    , argThresholdFactorHighVolWeight :: Double
    , argThresholdFactorConformalWeight :: Double
    , argThresholdFactorQuantileWeight :: Double
    , argThresholdFactorLstmConfWeight :: Double
    , argThresholdFactorLstmHealthWeight :: Double
    , argCostAwareEdge :: Bool
    , argEdgeBuffer :: Double
    , argTrendLookback :: Int
    , argMaxPositionSize :: Double
    , argAdoptionMaxPositionSizeCap :: Double
    , argAdoptionMinEdgeFloor :: Double
    , argAdoptionMinTradeCount :: Int
    , argAdoptionMinWalkForwardSharpeMean :: Double
    , argAdoptionMaxWalkForwardSharpeStd :: Double
    , argAdoptionRelaxGates :: Bool
    , argAdoptionRelaxTargetCount :: Int
    , argVolTarget :: Maybe Double
    , argVolLookback :: Int
    , argVolEwmaAlpha :: Maybe Double
    , argVolFloor :: Double
    , argVolScaleMax :: Double
    , argMaxVolatility :: Maybe Double
    , argVolConfGate :: VolConfGatePreset
    , argVolConfVolatilityEvidenceMax :: Maybe Double
    , argVolConfLowVolThreshold :: Maybe Double
    , argVolConfHighVolThreshold :: Maybe Double
    , argVolConfWeakConfidenceThreshold :: Maybe Double
    , argVolConfStrongConfidenceThreshold :: Maybe Double
    , argVolConfLowMediumSizeMult :: Maybe Double
    , argVolConfLowStrongSizeMult :: Maybe Double
    , argVolConfMediumMediumSizeMult :: Maybe Double
    , argVolConfMediumStrongSizeMult :: Maybe Double
    , argVolConfHighStrongSizeMult :: Maybe Double
    , argRegimeAdxWeight :: Double
    , argRegimeTrendThreshold :: Double
    , argRegimeRangeThreshold :: Double
    , argRegimeTrendAdxFloor :: Double
    , argRegimeTrendAdxSpan :: Double
    , argRegimeTrendAroonFloor :: Double
    , argRegimeTrendAroonSpan :: Double
    , argRegimeTrendSlopeFloor :: Double
    , argRegimeTrendSlopeSpan :: Double
    , argRegimeTrendAroonWeight :: Double
    , argRegimeRangeAdxCeiling :: Double
    , argRegimeRangeAdxSpan :: Double
    , argRegimeRangeWidthCeiling :: Double
    , argRegimeRangeWidthSpan :: Double
    , argRegimeRangeAdxWeight :: Double
    , argTaEntryOpenThreshold :: Double
    , argTaTrendAdxThreshold :: Double
    , argTaTrendStopAtrMult :: Double
    , argTaTrendTakeProfitAtrMult :: Double
    , argTaReversionRsiLower :: Double
    , argTaReversionRsiUpper :: Double
    , argTaReversionStochasticLower :: Double
    , argTaReversionStochasticUpper :: Double
    , argTaReversionEnvelopeLowerMult :: Double
    , argTaReversionEnvelopeUpperMult :: Double
    , argTaReversionStopAtrMult :: Double
    , argTaBreakoutMfiThreshold :: Double
    , argTaBreakoutStopAtrMult :: Double
    , argTaBreakoutTakeProfitAtrMult :: Double
    , argTaSmaCrossStopAtrMult :: Double
    , argTaSmaCrossTakeProfitAtrMult :: Double
    , argTaRegimeSwitchAdxThreshold :: Double
    , argTaRegimeSwitchBollingerBandwidthThreshold :: Double
    , argTaBestCandidateMinConfidence :: Double
    , argTaTrendConfidenceAdxOffset :: Double
    , argTaTrendConfidenceAdxScale :: Double
    , argTaTrendConfidenceMaSpreadMult :: Double
    , argTaTrendConfidenceAroonGapMult :: Double
    , argTaReversionConfidenceRocMult :: Double
    , argTaBreakoutFlowDisagreementConfidence :: Double
    , argTaBreakoutConfidenceDistanceMult :: Double
    , argTaSmaCrossConfidenceSpreadMult :: Double
    , argSignalEntryEdgeHeadroomMult :: Double
    , argSignalEntryEdgeSpikeMult :: Double
    , argSignalEntryEdgeSpikeCap :: Double
    , argSignalEntryEdgeSpikeConsecutiveLimit :: Int
    , argSignalTrendSlackMult :: Double
    , argSignalTrendSlackCap :: Double
    , argSignalDirectionalityLookbackBars :: Int
    , argSignalDirectionalityChopEfficiencyMax :: Double
    , argSignalDirectionalityMrEfficiencyMax :: Double
    , argSignalDirectionalityWeakZMin :: Double
    , argSignalPredictorTrackingFloor :: Double
    , argRebalanceBars :: Int
    , argRebalanceThreshold :: Double
    , argRebalanceCostMult :: Double
    , argRebalanceGlobal :: Bool
    , argRebalanceResetOnSignal :: Bool
    , argFundingRate :: Double
    , argFundingBySide :: Bool
    , argFundingOnOpen :: Bool
    , argFundingOiAware :: Bool
    , argFundingOiFundingCap :: Maybe Double
    , argFundingOiVolLookback :: Int
    , argFundingOiVolCap :: Maybe Double
    , argFundingOiSizeMult :: Double
    , argBlendWeight :: Double
    , argBlendSoftmaxScale :: Double
    , argBlendNetSoftmaxScale :: Double
    , argBlendEdgePower :: Double
    , argBlendSmoothAlpha :: Double
    , argBlendHedgeEta :: Double
    , argBlendHedgeMaxError :: Double
    , argBlendDivergenceK :: Double
    , argBlendRegimeHighVolCutoff :: Double
    , argBlendRegimeKalmanZCutoff :: Double
    , argBlendBanditExploreScale :: Double
    , argBlendFractalReturnClamp :: Double
    , argBlendFractalAlignedGain :: Double
    , argBlendFractalConflictGain :: Double
    , argBlendCoherenceConflictFloor :: Double
    , argBlendCoherenceConflictScale :: Double
    , argBlendCoherenceBoostThreshold :: Double
    , argBlendCoherenceBoostGain :: Double
    , argBlendCoherenceBoostSpan :: Double
    , argBlendAnchorConflictBase :: Double
    , argBlendAnchorConflictScale :: Double
    , argBlendAnchorAlignedScale :: Double
    , argBlendTensionConflictShrink :: Double
    , argBlendTensionNeutralShrink :: Double
    , argBlendEntropyConflictFloor :: Double
    , argBlendEntropyConflictScale :: Double
    , argBlendEntropyAlignedBase :: Double
    , argBlendEntropyAlignedEntropyScale :: Double
    , argBlendPhaseCancelReturnClamp :: Double
    , argBlendPhaseCancelConflictFloor :: Double
    , argBlendPhaseCancelConflictScale :: Double
    , argBlendPhaseCancelAlignmentScale :: Double
    , argRouterLookback :: Int
    , argRouterRegimeMinBars :: Int
    , argRouterRegimeMinFraction :: Double
    , argRouterMinScore :: Double
    , argRouterScorePnlWeight :: Double
    , argTriLayer :: Bool
    , argTriLayerFastMult :: Double
    , argTriLayerSlowMult :: Double
    , argTriLayerCloudPadding :: Double
    , argTriLayerCloudSlope :: Double
    , argTriLayerCloudWidth :: Double
    , argTriLayerTouchLookback :: Int
    , argTriLayerRequirePriceAction :: Bool
    , argTriLayerPriceActionBody :: Double
    , argTriLayerPriceActionBodyOpenThresholdMult :: Double
    , argTriLayerPriceActionWickRatio :: Double
    , argTriLayerPriceActionOppositeWickMax :: Double
    , argTriLayerPriceActionBodyTolerance :: Double
    , argTriLayerExitOnSlow :: Bool
    , argKalmanBandLookback :: Int
    , argKalmanBandStdMult :: Double
    , argLstmExitFlipBars :: Int
    , argLstmExitFlipGraceBars :: Int
    , argLstmExitFlipStrong :: Bool
    , argSignalExitConfirmBars :: Int
    , argMaxOrderErrors :: Maybe Int
    , argPeriodsPerYear :: Maybe Double
    , argJson :: Bool
    , argTradeLog :: Maybe FilePath
    , argServe :: Bool
    , argOpsBackfillCommits :: Bool
    , argTopCombosBackfillCloseTiming :: Bool
    , argAdoptComboFile :: Maybe FilePath
    , argAdoptComboUuid :: Maybe String
    , argPort :: Int
    , -- Confidence gating/sizing (Kalman sensors + HMM/intervals)
      argKalmanZMin :: Double
    , argKalmanZMax :: Double
    , argKalmanMinStdFloor :: Double
    , argMaxHighVolProb :: Maybe Double
    , argMaxConformalWidth :: Maybe Double
    , argMaxQuantileWidth :: Maybe Double
    , argConfirmConformal :: Bool
    , argConfirmQuantiles :: Bool
    , argConfidenceSizing :: Bool
    , argProtectionMinConfidence :: Double
    , argCapitalPreservationLookback :: Int
    , argCapitalPreservationMinTrades :: Int
    , argCapitalPreservationMaxDrawdown :: Double
    , argCapitalPreservationMaxRollingLoss :: Double
    , argCapitalPreservationMinSharpe :: Double
    , argCapitalPreservationLossStreakMax :: Int
    , argLstmConfidenceSoft :: Double
    , argLstmConfidenceHard :: Double
    , argRsiPeriod :: Int
    , argRsiLower :: Double
    , argRsiUpper :: Double
    , argMinPositionSize :: Double
    , argKellyLiteSizing :: Bool
    , argKellyLiteFraction :: Double
    , argKellyLiteFloor :: Double
    , argKellyLiteCap :: Double
    , argPredictionMarketHerd :: Bool
    , argPredictionMarketHerdMinProbability :: Double
    , argPredictionMarketHerdMaxBoost :: Double
    , argPredictionMarketHerdMinVolume :: Double
    , argPredictionMarketHerdLimit :: Int
    , argPredictionMarketHerdFreshTtlSec :: Double
    , argPredictionMarketHerdStaleTtlSec :: Double
    , argPredictionMarketHerdScoreBase :: Double
    , argPredictionMarketHerdIntervalMatchBonus :: Double
    , argPredictionMarketHerdTimeDecayBonus :: Double
    , argPredictionMarketHerdPastEndPenalty :: Double
    , argPredictionMarketHerdVolumeScoreWeight :: Double
    , argExecutionMakerFirst :: Bool
    , argExecutionMakerOffsetBps :: Double
    , argExecutionMakerTimeoutSec :: Double
    , argExecutionMakerPollMs :: Int
    , argExecutionMakerFallbackMarket :: Bool
    , argExecutionMakerExits :: Bool
    , argTuneStressVolMult :: Double
    , argTuneStressShock :: Double
    , argTuneStressWeight :: Double
    }
    deriving (Eq, Show)

defaultBinanceBars :: Int
defaultBinanceBars = 500

resolveBarsForCsv :: Args -> Int
resolveBarsForCsv args =
    fromMaybe 0 (argBars args)

resolveBarsForBinance :: Args -> Int
resolveBarsForBinance args =
    case argBars args of
        Nothing -> defaultBinanceBars
        Just 0 -> defaultBinanceBars
        Just n -> n

resolveBarsForPlatform :: Args -> Int
resolveBarsForPlatform args =
    case argPlatform args of
        PlatformBinance -> resolveBarsForBinance args
        _ ->
            case argBars args of
                Nothing -> platformDefaultBars (argPlatform args)
                Just 0 -> platformDefaultBars (argPlatform args)
                Just n -> n

parseBarsArg :: String -> Either String (Maybe Int)
parseBarsArg raw =
    let s = map toLower (trim raw)
     in if s == "auto"
            then Right Nothing
            else case readStrictDecimalInteger s of
                Just n ->
                    case integerToInt n of
                        Just bounded -> Right (Just bounded)
                        Nothing -> Left "Expected an integer (e.g. 500) or 'auto'."
                Nothing -> Left "Expected an integer (e.g. 500) or 'auto'."

splitComma :: String -> [String]
splitComma raw =
    filter (not . null) (map trim (go raw))
  where
    go "" = [""]
    go s =
        let (a, b) = break (== ',') s
         in case b of
                [] -> [a]
                _ : rest -> a : go rest

defaultTradeAllowedMethods :: [Method]
defaultTradeAllowedMethods = [MethodTaBest, MethodTaRegimeSwitch]

defaultTradeAllowedSymbols :: [String]
defaultTradeAllowedSymbols = ["SOLUSDT"]

methodListCode :: [Method] -> String
methodListCode [] = "any"
methodListCode xs = intercalate "," (map methodCode xs)

symbolListCode :: [String] -> String
symbolListCode [] = "any"
symbolListCode xs = intercalate "," xs

parseMethodList :: String -> Either String [Method]
parseMethodList raw =
    let parts = splitComma raw
        lowered = map (map toLower) parts
     in if null parts || lowered == ["any"] || lowered == ["*"]
            then Right []
            else mapM parseMethod parts

parseSymbolList :: String -> Either String [String]
parseSymbolList raw =
    let parts = splitComma raw
        lowered = map (map toLower) parts
     in if null parts || lowered == ["any"] || lowered == ["*"]
            then Right []
            else Right (map (map toUpper) parts)

parseTimeInt64 :: String -> Maybe Int64
parseTimeInt64 s =
    integerToInt64 =<< readStrictDecimalInteger s

readStrictDecimalInteger :: String -> Maybe Integer
readStrictDecimalInteger s =
    if isStrictSignedDecimal s
        then case s of
            '+' : rest -> readMaybe rest
            _ -> readMaybe s
        else Nothing

isStrictSignedDecimal :: String -> Bool
isStrictSignedDecimal txt =
    case txt of
        ('+' : rest) -> hasDigits rest
        ('-' : rest) -> hasDigits rest
        _ -> hasDigits txt
  where
    hasDigits xs = not (null xs) && all isDigit xs

integerToInt :: Integer -> Maybe Int
integerToInt n =
    if n < lo || n > hi
        then Nothing
        else Just (fromInteger n)
  where
    lo = toInteger (minBound :: Int)
    hi = toInteger (maxBound :: Int)

integerToInt64 :: Integer -> Maybe Int64
integerToInt64 n =
    if n < lo || n > hi
        then Nothing
        else Just (fromInteger n)
  where
    lo = toInteger (minBound :: Int64)
    hi = toInteger (maxBound :: Int64)

normalizeEpochMs :: Int64 -> Int64
normalizeEpochMs n =
    let nInteger = toInteger n
        threshold = 10000000000 :: Integer
     in if abs nInteger < threshold
            then
                let scaled = nInteger * 1000
                    lo = toInteger (minBound :: Int64)
                    hi = toInteger (maxBound :: Int64)
                 in if scaled < lo || scaled > hi
                        then n
                        else fromInteger scaled
            else n

parseIsoTimeMs :: String -> Maybe Int64
parseIsoTimeMs s =
    let s' = normalizeIsoOffsetSuffix s
        formats =
            [ "%Y-%m-%d"
            , "%Y-%m-%d %H:%M"
            , "%Y-%m-%dT%H:%M"
            , "%Y-%m-%d %H:%M%z"
            , "%Y-%m-%dT%H:%M%z"
            , "%Y-%m-%d %H:%MZ"
            , "%Y-%m-%dT%H:%MZ"
            , "%Y-%m-%d %H:%M:%S"
            , "%Y-%m-%dT%H:%M:%S"
            , "%Y-%m-%d %H:%M:%S%z"
            , "%Y-%m-%dT%H:%M:%S%z"
            , "%Y-%m-%d %H:%M:%S%Q"
            , "%Y-%m-%dT%H:%M:%S%Q"
            , "%Y-%m-%d %H:%M:%S%Q%z"
            , "%Y-%m-%dT%H:%M:%S%Q%z"
            , "%Y-%m-%dT%H:%M:%S%QZ"
            , "%Y-%m-%d %H:%M:%S%QZ"
            ]
        parseWith fmt = parseTimeM True defaultTimeLocale fmt s'
        toMsBounded t =
            let ms = floor (utcTimeToPOSIXSeconds t * 1000) :: Integer
             in integerToInt64 ms
     in case mapMaybe parseWith formats of
            [] -> Nothing
            (t : _) -> toMsBounded t

normalizeIsoOffsetSuffix :: String -> String
normalizeIsoOffsetSuffix raw =
    let rawT = map (\c -> if c == 't' then 'T' else c) raw
        raw' =
            case reverse rawT of
                'z' : rest -> reverse rest ++ "Z"
                _ -> rawT
     in case reverse raw' of
            m2 : m1 : ':' : h2 : h1 : sign : rest
                | (sign == '+' || sign == '-') && all isDigit [h1, h2, m1, m2] ->
                    reverse rest ++ [sign, h1, h2, m1, m2]
            _ -> raw'

looksLikeIso8601Prefix :: String -> Bool
looksLikeIso8601Prefix s =
    let s' =
            case s of
                ('+' : rest) -> rest
                ('-' : rest) -> rest
                _ -> s
        (yearDigits, rest) = span isDigit s'
     in length yearDigits >= 4
            && case rest of
                ('-' : m1 : m2 : '-' : d1 : d2 : _)
                    | all isDigit [m1, m2, d1, d2] -> True
                _ -> False

parseTimestampMs :: String -> Maybe Int64
parseTimestampMs raw =
    let s = trim raw
     in case parseTimeInt64 s of
            Just n -> Just (normalizeEpochMs n)
            Nothing ->
                if looksLikeIso8601Prefix s
                    then parseIsoTimeMs s
                    else Nothing

normalizeIntervalCode :: String -> String
normalizeIntervalCode raw =
    let s = trim raw
     in case span isDigit s of
            (digits, [u])
                | not (null digits) ->
                    digits ++ [if u == 'M' then 'M' else toLower u]
            _ -> s

positioningCode :: Positioning -> String
positioningCode p =
    case p of
        LongFlat -> "long-flat"
        LongShort -> "long-short"

parsePositioning :: String -> Either String Positioning
parsePositioning raw =
    case normalizeKey raw of
        "longflat" -> Right LongFlat
        "lf" -> Right LongFlat
        "flat" -> Right LongFlat
        "longonly" -> Right LongFlat
        "long" -> Right LongFlat
        "longshort" -> Right LongShort
        "ls" -> Right LongShort
        _ -> Left "Invalid positioning (expected long-flat|long-only|long-short)"

intrabarFillCode :: IntrabarFill -> String
intrabarFillCode f =
    case f of
        StopFirst -> "stop-first"
        TakeProfitFirst -> "take-profit-first"

parseIntrabarFill :: String -> Either String IntrabarFill
parseIntrabarFill raw =
    case normalizeKey raw of
        "stopfirst" -> Right StopFirst
        "slfirst" -> Right StopFirst
        "stop" -> Right StopFirst
        "worst" -> Right StopFirst
        "takeprofitfirst" -> Right TakeProfitFirst
        "tpfirst" -> Right TakeProfitFirst
        "takeprofit" -> Right TakeProfitFirst
        "tp" -> Right TakeProfitFirst
        "best" -> Right TakeProfitFirst
        _ -> Left "Invalid intrabar fill (expected stop-first|take-profit-first)"

roiScoreDoubleOption :: String -> (RoiScoreConfig -> Double) -> Parser Double
roiScoreDoubleOption name field =
    option auto (long name <> value (field defaultRoiScoreConfig))

roiScoreIntOption :: String -> (RoiScoreConfig -> Int) -> Parser Int
roiScoreIntOption name field =
    option auto (long name <> value (field defaultRoiScoreConfig))

opts :: Parser Args
opts = do
    let defaultOnSwitch onFlag offFlag helpOn helpOff =
            flag' True (long onFlag <> help helpOn)
                <|> flag' False (long offFlag <> help helpOff)
                <|> pure True
        defaultOffSwitch onFlag offFlag helpOn helpOff =
            flag' True (long onFlag <> help helpOn)
                <|> flag' False (long offFlag <> help helpOff)
                <|> pure False
    argData <- optional (strOption (long "data" <> metavar "PATH" <> help "CSV file containing prices"))
    argPriceCol <- strOption (long "price-column" <> value "close" <> help "CSV column name for price (case-insensitive; prints suggestions on error)")
    argHighCol <- optional (strOption (long "high-column" <> help "CSV column name for high (requires --low-column; enables intrabar stops/TP/trailing)"))
    argLowCol <- optional (strOption (long "low-column" <> help "CSV column name for low (requires --high-column; enables intrabar stops/TP/trailing)"))
    argBinanceSymbol <- optional (strOption (long "binance-symbol" <> long "symbol" <> metavar "SYMBOL" <> help "Exchange symbol to fetch klines (platform via --platform)"))
    argPlatform <-
        option
            (eitherReader parsePlatform)
            ( long "platform"
                <> value PlatformBinance
                <> showDefaultWith platformCode
                <> help "Exchange platform for --binance-symbol (binance|coinbase|kraken|poloniex|uniswap|curve|sushiswap|balancer|pancakeswap|1inch)"
            )
    argBinanceFutures <- switch (long "futures" <> help "Use Binance USDT-M futures endpoints for data/orders (Binance only)")
    argBinanceMargin <- switch (long "margin" <> help "Use Binance margin account endpoints for orders/balance (Binance only)")
    argInterval <-
        fmap
            normalizeIntervalCode
            (strOption (long "interval" <> long "binance-interval" <> value "1h" <> help "Bar interval / Binance kline interval (e.g., 1m, 5m, 1h, 1d)"))
    argBars <-
        option
            (eitherReader parseBarsArg)
            ( long "bars"
                <> long "binance-limit"
                <> metavar "N|auto"
                <> value Nothing
                <> showDefaultWith (maybe "auto" show)
                <> help "Number of bars/klines to use (auto/0=all CSV, exchange default depends on platform: Binance=500, Coinbase=300; Binance supports 2..1000)"
            )
    argLookbackWindow <- strOption (long "lookback-window" <> value "7d" <> help "Lookback window duration (e.g., 90m, 24h, 7d)")
    argLookbackBars <- optional (option auto (long "lookback-bars" <> long "lookback" <> help "Override lookback bars (disables --lookback-window conversion)"))
    argBinanceTestnet <- switch (long "binance-testnet" <> help "Use Binance testnet base URL (public + signed endpoints; Binance only)")
    argBinanceApiKey <- optional (strOption (long "binance-api-key" <> help "Binance API key (or env BINANCE_API_KEY; Binance only)"))
    argBinanceApiSecret <- optional (strOption (long "binance-api-secret" <> help "Binance API secret (or env BINANCE_API_SECRET; Binance only)"))
    argCoinbaseApiKey <- optional (strOption (long "coinbase-api-key" <> help "Coinbase API key (or env COINBASE_API_KEY; Coinbase only)"))
    argCoinbaseApiSecret <- optional (strOption (long "coinbase-api-secret" <> help "Coinbase API secret (or env COINBASE_API_SECRET; Coinbase only)"))
    argCoinbaseApiPassphrase <- optional (strOption (long "coinbase-api-passphrase" <> help "Coinbase API passphrase (or env COINBASE_API_PASSPHRASE; Coinbase only)"))
    argBinanceTrade <- switch (long "binance-trade" <> help "If set, place a market order for the latest signal (Binance/Coinbase/DEX)")
    argBinanceLive <-
        defaultOffSwitch
            "binance-live"
            "no-binance-live"
            "Send LIVE orders (Binance/Coinbase; Coinbase has no test endpoint)."
            "Send TEST orders (Binance uses /order/test; Coinbase has no test endpoint)."
    argDryRun <-
        defaultOffSwitch
            "dry-run"
            "no-dry-run"
            "Compute the latest signal and simulated trade response, but never send exchange/DEX orders."
            "Disable dry-run so --binance-trade can place test/live orders."
    argTradeAutoMethods <-
        defaultOnSwitch
            "trade-auto-methods"
            "no-trade-auto-methods"
            "Automatically allow/disallow order methods from --trade-log trading/backtest evidence."
            "Use the explicit --trade-allowed-methods list instead of evidence-based method gating."
    argTradeAllowedMethods <-
        option
            (eitherReader parseMethodList)
            ( long "trade-allowed-methods"
                <> value defaultTradeAllowedMethods
                <> showDefaultWith methodListCode
                <> help "Comma-separated methods allowed when --no-trade-auto-methods is set (default: ta_best,ta_regime_switch; use any to disable)"
            )
    argTradeAllowedSymbols <-
        option
            (eitherReader parseSymbolList)
            ( long "trade-allowed-symbols"
                <> value defaultTradeAllowedSymbols
                <> showDefaultWith symbolListCode
                <> help "Comma-separated symbols allowed to place non-dry-run orders (default: SOLUSDT; use any to disable)"
            )
    argTradeMethodMinTrades <- option auto (long "trade-method-min-trades" <> value 5 <> showDefault <> help "Minimum finite trade/backtest rows required before auto-allowing a method")
    argTradeMethodMinTotalReturn <- option auto (long "trade-method-min-total-return" <> value 0 <> showDefault <> help "Minimum cumulative fractional return required before auto-allowing a method (0.01 = 1%)")
    argOrderQuote <- optional (option auto (long "order-quote" <> help "Quote amount to spend on BUY (quoteOrderQty)"))
    argOrderQuantity <- optional (option auto (long "order-quantity" <> help "Base quantity to trade (quantity)"))
    argOrderQuoteFraction <- optional (option auto (long "order-quote-fraction" <> help "Size BUY orders as a fraction of quote balance (0 < F <= 1) when --order-quote/--order-quantity not set"))
    argMaxOrderQuote <- optional (option auto (long "max-order-quote" <> help "Cap the computed quote amount when using --order-quote-fraction"))
    argIdempotencyKey <- optional (strOption (long "idempotency-key" <> metavar "ID" <> help "Optional Binance newClientOrderId for idempotent orders"))
    argDexChainId <- optional (option auto (long "dex-chain-id" <> help "DEX chain id for on-chain swaps (e.g., 1 for Ethereum, 56 for BSC)"))
    argDexBaseToken <- optional (strOption (long "dex-base-token" <> metavar "TOKEN" <> help "DEX base token address or symbol (asset you buy when LONG)"))
    argDexQuoteToken <- optional (strOption (long "dex-quote-token" <> metavar "TOKEN" <> help "DEX quote token address or symbol (asset you sell to BUY base)"))
    argDexBaseDecimals <- optional (option auto (long "dex-base-decimals" <> help "Override base token decimals when token metadata lookup fails"))
    argDexQuoteDecimals <- optional (option auto (long "dex-quote-decimals" <> help "Override quote token decimals when token metadata lookup fails"))
    argDexProtocols <- optional (strOption (long "dex-protocols" <> metavar "LIST" <> help "Comma-separated 1inch protocols to restrict routing (optional)"))
    argDexAutoApprove <-
        defaultOnSwitch
            "dex-auto-approve"
            "no-dex-auto-approve"
            "Auto-approve ERC-20 allowance for DEX swaps when needed."
            "Do not auto-approve; fail if allowance is insufficient."
    argNormalization <- option (maybeReader parseNormType) (long "normalization" <> value NormStandard <> help "none|minmax|standard|log")
    argHiddenSize <- option auto (long "hidden-size" <> value 16 <> help "LSTM hidden size")
    argEpochs <- option auto (long "epochs" <> value 30 <> help "LSTM training epochs (Adam)")
    argLr <- option auto (long "lr" <> value 1e-3 <> help "LSTM learning rate")
    argLstmAdamBeta1 <- option auto (long "lstm-adam-beta1" <> value defaultLstmAdamBeta1 <> showDefault <> help "LSTM Adam beta1 momentum coefficient (0 <= beta1 < 1)")
    argLstmAdamBeta2 <- option auto (long "lstm-adam-beta2" <> value defaultLstmAdamBeta2 <> showDefault <> help "LSTM Adam beta2 variance coefficient (0 <= beta2 < 1)")
    argLstmAdamEps <- option auto (long "lstm-adam-eps" <> value defaultLstmAdamEps <> showDefault <> help "LSTM Adam epsilon denominator stabilizer (>0)")
    argValRatio <- option auto (long "val-ratio" <> value 0.3 <> help "Validation split ratio (within training set)")
    argBacktestRatio <- option auto (long "backtest-ratio" <> value 0.2 <> help "Backtest holdout ratio (last portion of series)")
    argBacktestCostMultiplier <- option auto (long "backtest-cost-multiplier" <> value 1 <> showDefault <> help "Backtest stress: multiply fee, slippage, spread, impact and funding charges after any combo adoption")
    argBacktestSignalDelayBars <- option auto (long "backtest-signal-delay-bars" <> value 0 <> showDefault <> help "Backtest stress: each decision uses the predicted return and gate metadata from N bars earlier; fills, stops and costs stay on the current bar")
    argBacktestFrom <- optional (strOption (long "from" <> metavar "TIME" <> help "Optional backtest start timestamp (epoch seconds/ms or ISO-8601)"))
    argBacktestTo <- optional (strOption (long "to" <> metavar "TIME" <> help "Optional backtest end timestamp (epoch seconds/ms or ISO-8601)"))
    argInitialBalance <- option auto (long "initial-balance" <> value 1.0 <> showDefault <> help "Initial backtest balance (>0); scales equity outputs.")
    argTuneRatio <- option auto (long "tune-ratio" <> value 0.25 <> help "When optimizing operations/threshold: tune on the last portion of the training split (avoids lookahead on the backtest split)")
    argTuneObjective <-
        option
            (eitherReader parseTuneObjective)
            ( long "tune-objective"
                <> value TuneRoi
                <> showDefaultWith tuneObjectiveCode
                <> help "Objective for --optimize-operations/--sweep-threshold: annualized-equity|roi|final-equity|sharpe|calmar|equity-dd|equity-dd-turnover"
            )
    argTunePenaltyMaxDrawdown <- option auto (long "tune-penalty-max-drawdown" <> value 1.5 <> help "Penalty weight for max drawdown (used by equity-dd objectives)")
    argTunePenaltyTurnover <- option auto (long "tune-penalty-turnover" <> value 0.2 <> help "Penalty weight for turnover (used by roi/equity-dd-turnover)")
    argRoiScoreExpectancyWeight <- roiScoreDoubleOption "roi-score-expectancy-weight" rscExpectancyRewardWeight
    argRoiScorePaybackCap <- roiScoreDoubleOption "roi-score-payback-cap" rscPaybackRewardCap
    argRoiScoreMinActivity <- roiScoreIntOption "roi-score-min-activity" rscMinimumActivityFloor
    argRoiScoreMinExposure <- roiScoreDoubleOption "roi-score-min-exposure" rscMinimumExposureFloor
    argRoiScoreZeroRoundTripPenalty <- roiScoreDoubleOption "roi-score-zero-round-trip-penalty" rscZeroRoundTripPenalty
    argRoiScoreLowRoundTripPenalty <- roiScoreDoubleOption "roi-score-low-round-trip-penalty" rscLowRoundTripPenalty
    argRoiScoreZeroActivityPenalty <- roiScoreDoubleOption "roi-score-zero-activity-penalty" rscZeroActivityPenalty
    argRoiScoreLowActivityPenalty <- roiScoreDoubleOption "roi-score-low-activity-penalty" rscLowActivityPenalty
    argRoiScoreZeroExposurePenalty <- roiScoreDoubleOption "roi-score-zero-exposure-penalty" rscZeroExposurePenalty
    argRoiScoreLowExposurePenalty <- roiScoreDoubleOption "roi-score-low-exposure-penalty" rscLowExposurePenaltyBase
    argRoiScoreLowExposureGapPenalty <- roiScoreDoubleOption "roi-score-low-exposure-gap-penalty" rscLowExposurePenaltyGapScale
    argMinRoundTrips <-
        option
            auto
            ( long "min-round-trips"
                <> value 0
                <> help "When optimizing/sweeping, require at least N round trips in the tune split (0 disables; helps avoid 'no-trade' winners)"
            )
    argTuneMaxThresholdCandidates <-
        option
            auto
            ( long "tune-max-threshold-candidates"
                <> value defaultMaxThresholdCandidates
                <> showDefault
                <> help "Maximum dynamic threshold candidates sampled during sweep/tune (0 keeps only configured base thresholds)"
            )
    argWalkForwardFolds <- option auto (long "walk-forward-folds" <> value 7 <> help "Compute fold stats on tune/backtest windows (1 disables)")
    argWalkForwardEmbargoBars <-
        option
            auto
            ( long "walk-forward-embargo-bars"
                <> value 0
                <> help "Bars to drop from each walk-forward fold edge to reduce leakage (0 disables)."
            )
    argPatience <- option auto (long "patience" <> value 10 <> help "Early stopping patience (0 disables)")
    argGradClip <- optional (option auto (long "grad-clip" <> help "Gradient clipping max L2 norm"))
    argSeed <- option auto (long "seed" <> value 42 <> help "Random seed for LSTM init")
    argKalmanDt <- option auto (long "kalman-dt" <> value 1.0 <> help "Kalman dt")
    argKalmanProcessVar <- option auto (long "kalman-process-var" <> value 1e-5 <> help "Kalman process noise variance (white-noise jerk)")
    argKalmanMeasurementVar <- option auto (long "kalman-measurement-var" <> value 1e-3 <> help "Kalman measurement noise variance")
    argKalmanPhysicsBars <-
        option
            auto
            ( long "kalman-physics-bars"
                <> value 1000
                <> showDefault
                <> help "Bars retained by --method kalman_physics_error before fitting/testing"
            )
    argKalmanPhysicsBacktestRatio <-
        option
            auto
            ( long "kalman-physics-backtest-ratio"
                <> value 0.3
                <> showDefault
                <> help "Backtest holdout ratio used by --method kalman_physics_error"
            )
    argKalmanPhysicsVolumeEwmaAlpha <-
        option
            auto
            ( long "kalman-physics-volume-ewma-alpha"
                <> value 0.1
                <> showDefault
                <> help "Volume EWMA alpha used by --method kalman_physics_error measurement assimilation"
            )
    argKalmanPhysicsVolumeSignalClamp <-
        option
            auto
            ( long "kalman-physics-volume-signal-clamp"
                <> value 3
                <> showDefault
                <> help "Absolute clamp for volume-normalized close-bias signal used by --method kalman_physics_error"
            )
    argKalmanPhysicsCloseBiasScale <-
        option
            auto
            ( long "kalman-physics-close-bias-scale"
                <> value 0.05
                <> showDefault
                <> help "Scale applied to close-bias price imbalance in --method kalman_physics_error"
            )
    argKalmanPhysicsCandidateValidationRatio <-
        option
            auto
            ( long "kalman-physics-candidate-validation-ratio"
                <> value 0.2
                <> showDefault
                <> help "Validation split ratio used when selecting the --method kalman_physics_error GBDT correction candidate"
            )
    argKalmanPhysicsSmallSampleValidationRatio <-
        option
            auto
            ( long "kalman-physics-small-sample-validation-ratio"
                <> value (1 / 3)
                <> showDefault
                <> help "Validation split ratio used by --method kalman_physics_error candidate selection when fewer than five training rows are available"
            )
    argKalmanPhysicsCandidateTrees <-
        option
            auto
            ( long "kalman-physics-candidate-trees"
                <> value 0
                <> showDefault
                <> help "GBDT tree count for a fixed --method kalman_physics_error correction candidate (0 uses the built-in candidate grid)"
            )
    argKalmanPhysicsCandidateLearningRate <-
        option
            auto
            ( long "kalman-physics-candidate-learning-rate"
                <> value 0
                <> showDefault
                <> help "GBDT learning rate for a fixed --method kalman_physics_error correction candidate (0 uses the built-in candidate grid)"
            )
    argSensorVarianceEwmaAlpha <- option auto (long "sensor-variance-ewma-alpha" <> value defaultSensorVarianceEwmaAlpha <> showDefault <> help "EWMA alpha for learned sensor residual variance used by Kalman fusion (0 keeps the initial residual variance; 1 uses only the latest residual)")
    argKalmanSensorCorrelationInflation <-
        option
            auto
            ( long "kalman-sensor-correlation-inflation"
                <> value 0
                <> showDefault
                <> help "Conservative Kalman fusion inflation for correlated sensors, 0..1; 1 treats duplicate sensors as one effective measurement"
            )
    argKalmanInnovationInflationThreshold <-
        option
            auto
            ( long "kalman-innovation-inflation-threshold"
                <> value 0
                <> showDefault
                <> help "Normalized innovation squared threshold for adaptive Kalman uncertainty inflation (0 disables)"
            )
    argKalmanInnovationInflationMax <-
        option
            auto
            ( long "kalman-innovation-inflation-max"
                <> value 10
                <> showDefault
                <> help "Maximum Kalman variance multiplier used when innovation inflation is active"
            )
    argPredictors <-
        option
            (eitherReader predictorSetFromString)
            ( long "predictors"
                <> value allPredictors
                <> showDefaultWith predictorSetToCsv
                <> help "Comma-separated predictors to train/use (gbdt,knn,decision_tree,tcn,patch_tst,transformer,hmm,quantile,conformal, all, none)"
            )
    argPredictorGbdtTrees <- option auto (long "predictor-gbdt-trees" <> value 60 <> showDefault <> help "GBDT tree count used by predictor sensor training")
    argPredictorGbdtLearningRate <- option auto (long "predictor-gbdt-learning-rate" <> value 0.1 <> showDefault <> help "GBDT learning rate used by predictor sensor training")
    argPredictorCalibrationRatio <- option auto (long "predictor-calibration-ratio" <> value 0.2 <> showDefault <> help "Holdout ratio used for predictor calibration/conformal residuals (0..0.95)")
    argPredictorConformalAlpha <- option auto (long "predictor-conformal-alpha" <> value 0.2 <> showDefault <> help "Conformal interval alpha used by the conformal predictor (0..1)")
    argPredictorTcnRidgeLambda <- option auto (long "predictor-tcn-ridge-lambda" <> value defaultTcnRidgeLambda <> showDefault <> help "TCN ridge regularization lambda used by predictor sensor training")
    argPredictorQuantileEpochs <- option auto (long "predictor-quantile-epochs" <> value defaultQuantileEpochs <> showDefault <> help "Quantile predictor SGD epochs used by predictor sensor training")
    argPredictorQuantileLearningRate <- option auto (long "predictor-quantile-learning-rate" <> value defaultQuantileLearningRate <> showDefault <> help "Quantile predictor SGD learning rate used by predictor sensor training")
    argPredictorQuantileL2 <- option auto (long "predictor-quantile-l2" <> value defaultQuantileL2 <> showDefault <> help "Quantile predictor L2 regularization used by predictor sensor training")
    argPredictorKnnMaxExamples <- option auto (long "predictor-knn-max-examples" <> value defaultKnnMaxExamples <> showDefault <> help "Maximum KNN predictor training examples retained by predictor sensor training")
    argPredictorKnnK <- option auto (long "predictor-knn-k" <> value defaultKnnK <> showDefault <> help "Neighbor count used by the KNN predictor")
    argPredictorDecisionTreeMaxDepth <- option auto (long "predictor-decision-tree-max-depth" <> value defaultDecisionTreeMaxDepth <> showDefault <> help "Maximum depth used by the decision-tree predictor")
    argPredictorDecisionTreeMinLeafSize <- option auto (long "predictor-decision-tree-min-leaf-size" <> value defaultDecisionTreeMinLeafSize <> showDefault <> help "Minimum leaf size used by the decision-tree predictor")
    argPredictorTransformerTemperature <- option auto (long "predictor-transformer-temperature" <> value defaultTransformerTemperature <> showDefault <> help "Attention score temperature used by the transformer predictor")
    argPredictorTransformerMaxExamples <- option auto (long "predictor-transformer-max-examples" <> value defaultTransformerMaxExamples <> showDefault <> help "Maximum transformer predictor training examples retained by predictor sensor training")
    argPredictorHmmIterations <- option auto (long "predictor-hmm-iterations" <> value defaultHmmIterations <> showDefault <> help "HMM EM iterations used by predictor sensor training")
    argKalmanMarketTopN <-
        option
            auto
            ( long "kalman-market-top-n"
                <> value 50
                <> help "Use the top-N symbols by 24h quote volume as an extra Kalman measurement (0 disables; Binance only)."
            )
    argOpenThreshold <- option auto (long "open-threshold" <> long "threshold" <> value 0.002 <> help "Entry/open direction threshold (fractional deadband)")
    mCloseThreshold <- optional (option auto (long "close-threshold" <> help "Close-direction threshold (fractional deadband; defaults to open-threshold when omitted)"))
    argThresholdFactorEnabled <-
        defaultOffSwitch
            "threshold-factor"
            "no-threshold-factor"
            "Enable dynamic threshold factor learning."
            "Disable dynamic threshold factor learning."
    argThresholdFactorAlpha <- option auto (long "threshold-factor-alpha" <> value 0.2 <> help "EMA alpha for threshold factor updates (0 disables updates)")
    argThresholdFactorMin <- option auto (long "threshold-factor-min" <> value 0.5 <> help "Minimum multiplier for the threshold factor")
    argThresholdFactorMax <- option auto (long "threshold-factor-max" <> value 2.0 <> help "Maximum multiplier for the threshold factor")
    argThresholdFactorFloor <- option auto (long "threshold-factor-floor" <> value 0.0 <> help "Floor for adjusted thresholds after applying the factor")
    argThresholdFactorEdgeKalWeight <- option auto (long "threshold-factor-edge-kal-weight" <> value 0 <> help "Weight for Kalman edge feature in threshold factor")
    argThresholdFactorEdgeLstmWeight <- option auto (long "threshold-factor-edge-lstm-weight" <> value 0 <> help "Weight for LSTM edge feature in threshold factor")
    argThresholdFactorKalmanZWeight <- option auto (long "threshold-factor-kalman-z-weight" <> value 0 <> help "Weight for Kalman z-score feature in threshold factor")
    argThresholdFactorHighVolWeight <- option auto (long "threshold-factor-high-vol-weight" <> value 0 <> help "Weight for HMM high-vol probability feature in threshold factor")
    argThresholdFactorConformalWeight <- option auto (long "threshold-factor-conformal-weight" <> value 0 <> help "Weight for conformal width feature in threshold factor")
    argThresholdFactorQuantileWeight <- option auto (long "threshold-factor-quantile-weight" <> value 0 <> help "Weight for quantile width feature in threshold factor")
    argThresholdFactorLstmConfWeight <- option auto (long "threshold-factor-lstm-conf-weight" <> value 0 <> help "Weight for LSTM confidence feature in threshold factor")
    argThresholdFactorLstmHealthWeight <- option auto (long "threshold-factor-lstm-health-weight" <> value 0 <> help "Weight for LSTM training health feature in threshold factor")
    argMethod <-
        option
            (eitherReader parseMethod)
            ( long "method"
                <> value MethodBoth
                <> showDefaultWith methodCode
                <> help "Method: 11|both=Kalman+LSTM (direction-agreement gated), blend=weighted avg, conf_blend=confidence-weighted blend, conf_pick=confidence winner-take-all, conformal_clip=clip blended return to conformal/quantile band, cost_pick=cost-aware winner-take-all, harmonic_blend=harmonic-return blend, disagreement_guard=disagreement-aware model pick, median_blend=median-robust blend, neutral_guard=neutral-on-disagreement guard, risk_parity_blend=inverse-edge risk-parity blend, consensus_boost=consensus-strength guard, anchor_blend=disagreement-aware anchor blend, tension_gate=partial-neutral conflict gate, entropy_blend=uncertainty-aware blend shrink, coherence_gate=coherence-aware conflict gate, divergence_gate=shrink blend when model returns diverge, fractal_blend=signed-root nonlinear blend, phase_cancel=anti-phase cancellation gate, softmax_blend=softmax edge-weighted blend, smooth_softmax_blend=EMA-smoothed softmax blend, hedge_blend=online Hedge-style exp-weights blend, meta_hedge_blend=online Hedge across available method forecasts, net_softmax_blend=post-cost softmax edge-weighted blend, edge_blend=edge-weighted blend, edge_pick=edge winner-take-all, geo_blend=geometric blend, regime_switch=volatility/z-score model switch, router=adaptive model selection, bandit_router=UCB-style adaptive router, cross_sectional_momentum|xsmom=funding/basis/flow-adjusted residual momentum, online_nn=online neural network trained on point-in-time market features, ta_trend=EMA/ADX/Aroon/ATR trend-following, ta_reversion=RSI/Stochastic/ROC/MACD envelope reversion, ta_breakout=Donchian plus volume-flow breakout, ta_best=best admitted TA setup, ta_regime_switch=ADX/EMA200/Bollinger regime-conditioned TA setup, kalman_physics_error=Kalman state+physics-error model (latest --kalman-physics-bars, default 1000), 10|kalman=Kalman only, 01|lstm=LSTM only"
            )
    argPositioning <-
        option
            (eitherReader parsePositioning)
            ( long "positioning"
                <> value LongFlat
                <> showDefaultWith positioningCode
                <> help "Positioning: long-flat (default), long-only/long (alias), or long-short (backtests/signals allowed; futures-only when trading/live)"
            )
    argOptimizeOperations <- switch (long "optimize-operations" <> help "Optimize method (11/10/01/blend/conf_blend/conf_pick/conformal_clip/cost_pick/harmonic_blend/disagreement_guard/median_blend/neutral_guard/risk_parity_blend/consensus_boost/anchor_blend/tension_gate/entropy_blend/coherence_gate/divergence_gate/fractal_blend/phase_cancel/softmax_blend/smooth_softmax_blend/hedge_blend/meta_hedge_blend/net_softmax_blend/edge_blend/edge_pick/geo_blend/regime_switch/router/bandit_router/cross_sectional_momentum), open-threshold, and close-threshold on a tune split (avoids lookahead on the backtest split; TA methods are fixed-method and can use --sweep-threshold)")
    argSweepThreshold <- switch (long "sweep-threshold" <> help "Sweep open/close thresholds on a tune split and print the best final equity (avoids lookahead on the backtest split)")
    argExogenousDerivatives <- switch (long "exogenous-derivatives" <> help "Enrich a non-trading Binance futures backtest with point-in-time funding, open-interest, basis, and taker-flow history. Research-only: incompatible with CSV, --trade-only, --trade/--binance-trade, --binance-live, and --serve; fetches fail open.")
    argCrossExchangeCoinbase <- switch (long "cross-exchange-coinbase" <> help "Enrich LSTM features and Kalman market-context with same-asset Coinbase data (e.g. BTCUSDT<->BTC-USD basis/lead-lag). Applies to backtests, latest signals, trades, and live bots; fail-open to Binance-only if Coinbase is unavailable or the interval is unsupported")
    argCrossExchangeSymbol <- optional (strOption (long "cross-exchange-symbol" <> metavar "SYMBOL" <> help "Binance symbol to map to a Coinbase product for cross-exchange enrichment when the price data comes from --data (CSV), where --symbol cannot be used. Falls back to --symbol when omitted."))
    argExternalData <- switch (long "external-data" <> help "Attach optional point-in-time non-exchange and exogenous feature families from configured CSV/JSON and native provider sources. Missing sources remain neutral and do not block model construction.")
    argExternalDataCsv <- many (strOption (long "external-data-csv" <> metavar "PATH" <> help "Bar-aligned alternative-data feature CSV. Recognized timestamp, optional symbol, and family columns are attached to neural and ensemble predictors. Can be repeated."))
    argExternalDataJson <- many (strOption (long "external-data-json" <> metavar "FAMILY|URL|TIME_KEY|VALUE_KEY" <> help "Generic external JSON source. FAMILY supports microstructure, options, onchain, macro, COT, news, filings, policy, fundamentals, stablecoin, institutional flows, network, developer, governance, attention, social, prediction markets, real-world, and security data. Can be repeated."))
    argTradeOnly <- switch (long "trade-only" <> help "Skip backtest/metrics; only compute the latest signal (and optionally place an order)")
    argFee <- option auto (long "fee" <> value 0.0008 <> help "Fee applied when switching position")
    argSlippage <- option auto (long "slippage" <> value 0.0002 <> help "Slippage per side (fractional, e.g. 0.0002)")
    argSpread <- option auto (long "spread" <> value 0.0002 <> help "Bid-ask spread (fractional total; half applied per side)")
    argFeeFixed <- option auto (long "fee-fixed" <> value 0 <> help "Fixed fee per side as a fraction of equity (0 disables)")
    argFeeMin <- option auto (long "fee-min" <> value 0 <> help "Minimum fee per side as a fraction of equity (0 disables)")
    argSlippageVolMult <- option auto (long "slippage-vol-mult" <> value 0 <> help "Extra slippage per-bar sigma multiple (0 disables)")
    argSlippageImpact <- option auto (long "slippage-impact" <> value 0 <> help "Slippage impact coefficient applied to size^power (0 disables)")
    argSlippageImpactPower <- option auto (long "slippage-impact-power" <> value 1 <> help "Exponent for slippage impact scaling (>=0)")
    argSpreadVolMult <- option auto (long "spread-vol-mult" <> value 0 <> help "Extra spread per-bar sigma multiple (0 disables)")
    argCostCalibrationMinObservations <- option auto (long "cost-calibration-min-observations" <> value (cccMinObservations defaultCostCalibrationConfig) <> help "Filled-order slippage observations required before live slippage calibration updates")
    argCostCalibrationShrinkageObs <- option auto (long "cost-calibration-shrinkage-obs" <> value (cccShrinkageObs defaultCostCalibrationConfig) <> help "Prior shrinkage strength for live slippage calibration, in observation units")
    argCostCalibrationWindow <- option auto (long "cost-calibration-window" <> value (cccWindow defaultCostCalibrationConfig) <> help "Maximum recent filled-order slippage observations used for live cost calibration")
    argCostCalibrationFloorFactor <- option auto (long "cost-calibration-floor-factor" <> value (cccFloorFactor defaultCostCalibrationConfig) <> help "Minimum calibrated live slippage as a multiple of configured --slippage")
    argCostCalibrationMaxPerSide <- option auto (long "cost-calibration-max-per-side" <> value (cccMaxPerSide defaultCostCalibrationConfig) <> help "Maximum calibrated live slippage per side")
    argCostCalibrationOutlierBound <- option auto (long "cost-calibration-outlier-bound" <> value (cccOutlierBound defaultCostCalibrationConfig) <> help "Absolute fill-slippage fraction above which a live calibration observation is discarded")
    argIntrabarFill <-
        option
            (eitherReader parseIntrabarFill)
            ( long "intrabar-fill"
                <> value StopFirst
                <> showDefaultWith intrabarFillCode
                <> help "If take-profit and stop are both hit within a bar: stop-first (conservative) or take-profit-first"
            )
    argStopLoss <- optional (option auto (long "stop-loss" <> help "Stop loss fraction for a bracket exit (e.g., 0.02 for 2%)"))
    argTakeProfit <- optional (option auto (long "take-profit" <> help "Take profit fraction for a bracket exit (e.g., 0.03 for 3%)"))
    argTrailingStop <- optional (option auto (long "trailing-stop" <> help "Trailing stop fraction for a bracket exit (e.g., 0.01 for 1%)"))
    argStopLossVolMult <- option auto (long "stop-loss-vol-mult" <> value 0 <> help "Stop loss in per-bar sigma multiples (0 disables; overrides --stop-loss when vol estimate available)")
    argTakeProfitVolMult <- option auto (long "take-profit-vol-mult" <> value 0 <> help "Take profit in per-bar sigma multiples (0 disables; overrides --take-profit when vol estimate available)")
    argTrailingStopVolMult <- option auto (long "trailing-stop-vol-mult" <> value 0 <> help "Trailing stop in per-bar sigma multiples (0 disables; overrides --trailing-stop when vol estimate available)")
    argTakeProfitPartial <-
        option
            auto
            ( long "take-profit-partial"
                <> value 0
                <> showDefault
                <> help "Scale out this fraction at take-profit, move the remainder stop to breakeven, and keep the runner open (0 disables; 0<frac<1)"
            )
    argMinHoldBars <- option auto (long "min-hold-bars" <> value 17 <> help "Minimum holding periods (bars) before allowing a signal-based exit (0 disables). Default 17 based on backtest analysis showing SIGNAL exits <=20 bars are catastrophic (25% win rate) while >20 bars are strongly profitable (78% win rate).")
    argCooldownBars <- option auto (long "cooldown-bars" <> value 2 <> help "When flat after an exit, wait this many bars before allowing a new entry (0 disables)")
    argMaxHoldBars <-
        optional
            ( option
                auto
                ( long "max-hold-bars"
                    <> value 36
                    <> showDefault
                    <> help "Force exit after holding for this many bars (0 disables; enforces 1-bar cooldown)"
                )
            )
    argMaxDrawdown <- optional (option auto (long "max-drawdown" <> help "Halt the live bot if peak-to-trough drawdown exceeds this fraction (0..1)"))
    argMaxDailyLoss <- optional (option auto (long "max-daily-loss" <> help "Halt the live bot if daily loss exceeds this fraction (0..1), based on UTC day (requires bar timestamps)"))
    argMaxWeeklyLoss <- optional (option auto (long "max-weekly-loss" <> help "Halt the live bot if weekly loss exceeds this fraction (0..1), based on UTC weeks (requires bar timestamps)"))
    argRiskPerTrade <- optional (option auto (long "risk-per-trade" <> help "Fraction of equity to risk per trade (requires --stop-loss or --stop-loss-vol-mult)"))
    argMaxTradesPerDay <- optional (option auto (long "max-trades-per-day" <> help "Block new entries after N entries per UTC day (0 disables; requires bar timestamps)"))
    argExpectancyLookback <- option auto (long "expectancy-lookback" <> value 20 <> help "Lookback trades for expectancy gating (0 disables; requires --min-expectancy)")
    argMinExpectancy <- optional (option auto (long "min-expectancy" <> help "Halt trading when avg return of the last N trades falls below this"))
    argPerfLookback <- option auto (long "perf-lookback" <> value 0 <> showDefault <> help "Lookback trades for performance gates/adaptive filters (0 disables)")
    argPerfMinWinRate <- optional (option auto (long "perf-min-win-rate" <> help "Minimum rolling win rate for entry gating/adaptive filters (0 disables)"))
    argPerfMinProfitFactor <- optional (option auto (long "perf-min-profit-factor" <> help "Minimum rolling profit factor for entry gating/adaptive filters (0 disables)"))
    argLossStreakMax <- option auto (long "loss-streak-max" <> value 0 <> showDefault <> help "Trigger a cooldown after this many consecutive losing trades (0 disables)")
    argLossStreakCooldownBars <- option auto (long "loss-streak-cooldown-bars" <> value 0 <> showDefault <> help "Cooldown bars applied after hitting the loss streak threshold (0 disables)")
    argNoTradeWindows <-
        many
            ( option
                (eitherReader parseTimeWindow)
                ( long "no-trade-window"
                    <> metavar "HH:MM-HH:MM"
                    <> help "UTC time window to block new entries (repeatable; wraps across midnight; requires bar timestamps)."
                )
            )
    argMaxOpenPositions <- optional (option auto (long "max-open-positions" <> help "Max open positions across all running bots (0 disables)"))
    argMaxOpenPerBase <- optional (option auto (long "max-open-per-base" <> help "Max open positions per base asset across running bots (0 disables)"))
    argMaxGrossExposure <- optional (option auto (long "max-gross-exposure" <> help "Max gross exposure across running bots (sum of abs sizes; 0 disables)"))
    argMaxNetExposure <- optional (option auto (long "max-net-exposure" <> help "Max net exposure across running bots (abs sum of signed sizes; 0 disables)"))
    argMaxExposurePerBase <- optional (option auto (long "max-exposure-per-base" <> help "Max gross exposure per base asset across running bots (0 disables)"))
    argMinEdge <- option auto (long "min-edge" <> value 0.0004 <> help "Minimum predicted return magnitude required to enter (0 disables)")
    argMinSignalToNoise <- option auto (long "min-signal-to-noise" <> value 0.8 <> help "Minimum edge/vol (per-bar sigma) required to enter (0 disables)")
    argSnrSizeWeight <-
        option
            auto
            ( long "snr-size-weight"
                <> value 1.0
                <> help "Weight to scale position size by signal-to-noise (0=hard gate only, 1=fully scaled)"
            )
    argAdaptiveFilters <-
        defaultOffSwitch
            "adaptive-filters"
            "no-adaptive-filters"
            "Enable adaptive filter tightening based on rolling performance."
            "Disable adaptive filter tightening."
    argAdaptiveEdgeBufferMax <-
        option
            auto
            ( long "adaptive-edge-buffer-max"
                <> value 0
                <> showDefault
                <> help "Max additive edge-buffer when adaptive filters are fully tightened"
            )
    argAdaptiveMinSignalToNoiseMax <-
        option
            auto
            ( long "adaptive-min-signal-to-noise-max"
                <> value 0
                <> showDefault
                <> help "Max additive min-signal-to-noise when adaptive filters are fully tightened"
            )
    argAdaptiveKalmanZMinMax <-
        option
            auto
            ( long "adaptive-kalman-z-min-max"
                <> value 0
                <> showDefault
                <> help "Max additive Kalman z-min when adaptive filters are fully tightened"
            )
    argAdaptiveWinRateSlack <-
        option
            auto
            ( long "adaptive-win-rate-slack"
                <> value 0.05
                <> showDefault
                <> help "Win-rate margin above --perf-min-win-rate where adaptive tightening begins"
            )
    argAdaptiveProfitFactorSlack <-
        option
            auto
            ( long "adaptive-profit-factor-slack"
                <> value 0.10
                <> showDefault
                <> help "Fractional profit-factor margin above --perf-min-profit-factor where adaptive tightening begins"
            )
    argAdaptiveTrendLookbackMax <-
        option
            auto
            ( long "adaptive-trend-lookback-max"
                <> value 0
                <> showDefault
                <> help "Max additive trend lookback when adaptive filters are fully tightened"
            )
    argMetaLabelFilter <-
        defaultOffSwitch
            "meta-label-filter"
            "no-meta-label-filter"
            "Enable meta-label filtering (edge + confidence + optional interval confirmation)."
            "Disable meta-label filtering."
    argMetaLabelMinEdge <- option auto (long "meta-label-min-edge" <> value 0 <> showDefault <> help "Minimum edge required by the meta-label filter (fraction)")
    argMetaLabelMinConfidence <- option auto (long "meta-label-min-confidence" <> value 0 <> showDefault <> help "Minimum confidence required by the meta-label filter (0..1)")
    argMetaLabelRequireBand <-
        defaultOnSwitch
            "meta-label-require-band"
            "no-meta-label-require-band"
            "Require conformal/quantile band agreement when meta-label filtering is enabled (default on)."
            "Disable conformal/quantile band agreement for the meta-label filter."
    argRegimeParameterBank <-
        defaultOffSwitch
            "regime-parameter-bank"
            "no-regime-parameter-bank"
            "Enable regime-conditioned threshold and size multipliers."
            "Disable regime-conditioned threshold and size multipliers."
    argRegimeBankHysteresis <- option auto (long "regime-bank-hysteresis" <> value 0.05 <> showDefault <> help "Minimum top-vs-second regime probability gap required to activate regime multipliers (0..1)")
    argRegimeTrendOpenMult <- option auto (long "regime-trend-open-mult" <> value 0.9 <> showDefault <> help "Open-threshold multiplier when trend regime dominates")
    argRegimeMrOpenMult <- option auto (long "regime-mr-open-mult" <> value 1.1 <> showDefault <> help "Open-threshold multiplier when mean-reversion regime dominates")
    argRegimeHighVolOpenMult <- option auto (long "regime-high-vol-open-mult" <> value 1.3 <> showDefault <> help "Open-threshold multiplier when high-vol regime dominates")
    argRegimeTrendSizeMult <- option auto (long "regime-trend-size-mult" <> value 1.1 <> showDefault <> help "Position-size multiplier when trend regime dominates")
    argRegimeMrSizeMult <- option auto (long "regime-mr-size-mult" <> value 0.9 <> showDefault <> help "Position-size multiplier when mean-reversion regime dominates")
    argRegimeHighVolSizeMult <- option auto (long "regime-high-vol-size-mult" <> value 0.7 <> showDefault <> help "Position-size multiplier when high-vol regime dominates")
    argMultiTimeframeConsensus <-
        defaultOffSwitch
            "multi-timeframe-consensus"
            "no-multi-timeframe-consensus"
            "Enable multi-timeframe momentum consensus entry gating."
            "Disable multi-timeframe momentum consensus entry gating."
    argMtfFastBars <- option auto (long "mtf-fast-bars" <> value 5 <> showDefault <> help "Fast timeframe bars for multi-timeframe consensus")
    argMtfMidBars <- option auto (long "mtf-mid-bars" <> value 20 <> showDefault <> help "Mid timeframe bars for multi-timeframe consensus")
    argMtfSlowBars <- option auto (long "mtf-slow-bars" <> value 60 <> showDefault <> help "Slow timeframe bars for multi-timeframe consensus")
    argMtfMinAgree <- option auto (long "mtf-min-agree" <> value 2 <> showDefault <> help "Minimum agreeing timeframes required for entry (1..3)")
    argCrossAssetConfirmation <-
        defaultOffSwitch
            "cross-asset-confirmation"
            "no-cross-asset-confirmation"
            "Enable cross-asset confirmation using market-context direction."
            "Disable cross-asset confirmation."
    argCrossAssetMinBeta <- option auto (long "cross-asset-min-beta" <> value 0.05 <> showDefault <> help "Minimum absolute market beta required to trust cross-asset confirmation")
    argCrossAssetMinEdge <- option auto (long "cross-asset-min-edge" <> value 0 <> showDefault <> help "Minimum absolute market-context edge required for cross-asset confirmation")
    argPairsStatArb <-
        defaultOffSwitch
            "pairs-stat-arb"
            "no-pairs-stat-arb"
            "Enable residual z-score pairs/stat-arb overlay versus market context."
            "Disable residual z-score pairs/stat-arb overlay."
    argPairsStatArbLookback <- option auto (long "pairs-stat-arb-lookback" <> value 120 <> showDefault <> help "Lookback bars for residual z-score statistics")
    argPairsStatArbZEntry <- option auto (long "pairs-stat-arb-z-entry" <> value 2.0 <> showDefault <> help "Absolute residual z-score required to trigger pairs/stat-arb overlay")
    argPairsStatArbSizeMult <- option auto (long "pairs-stat-arb-size-mult" <> value 0.7 <> showDefault <> help "Position-size multiplier applied when pairs/stat-arb overlay is active")
    argCostAwareEdge <-
        defaultOnSwitch
            "cost-aware-edge"
            "no-cost-aware-edge"
            "Enable cost-aware min-edge gating (default on)."
            "Disable cost-aware min-edge gating."
    argEdgeBuffer <- option auto (long "edge-buffer" <> value 0.0002 <> help "Extra buffer added to cost-aware min-edge")
    argTrendLookback <- option auto (long "trend-lookback" <> value 30 <> help "SMA lookback for trend filter (0 disables)")
    argMaxPositionSize <- option auto (long "max-position-size" <> value 0.8 <> help "Cap position size/leverage (1 = full size)")
    argAdoptionMaxPositionSizeCap <- option auto (long "adoption-max-position-size-cap" <> value adoptionMaxPositionSizeCap <> showDefault <> help "Live top-combo adoption cap applied to adopted max position size")
    argAdoptionMinEdgeFloor <- option auto (long "adoption-min-edge-floor" <> value adoptionMinEdgeFloor <> showDefault <> help "Minimum stored minEdge required before live top-combo adoption")
    argAdoptionMinTradeCount <- option auto (long "adoption-min-trade-count" <> value adoptionMinTradeCount <> showDefault <> help "Minimum stored backtest trade count required before live top-combo adoption")
    argAdoptionMinWalkForwardSharpeMean <- option auto (long "adoption-min-wf-sharpe-mean" <> value adoptionMinWalkForwardSharpeMean <> showDefault <> help "Minimum stored walk-forward mean Sharpe required before live top-combo adoption")
    argAdoptionMaxWalkForwardSharpeStd <- option auto (long "adoption-max-wf-sharpe-std" <> value adoptionMaxWalkForwardSharpeStd <> showDefault <> help "Maximum stored walk-forward Sharpe standard deviation allowed before live top-combo adoption (0 disables)")
    argAdoptionRelaxGates <-
        defaultOffSwitch
            "adoption-relax-gates"
            "no-adoption-relax-gates"
            "If no combo clears the configured live-adoption gates, relax evidence thresholds to the PnL-best fully evidenced combo."
            "Keep live-adoption gates fixed."
    argAdoptionRelaxTargetCount <- option auto (long "adoption-relax-target-count" <> value 1 <> showDefault <> help "Minimum fully evidenced combos the adaptive adoption gate should admit when --adoption-relax-gates is enabled")
    argVolTarget <-
        optional
            ( option
                auto
                ( long "vol-target"
                    <> value 0.7
                    <> showDefault
                    <> help "Target annualized volatility for position sizing (0 disables)"
                )
            )
    argVolLookback <- option auto (long "vol-lookback" <> value 30 <> help "Lookback window for realized vol sizing (bars)")
    argVolEwmaAlpha <- optional (option auto (long "vol-ewma-alpha" <> help "EWMA alpha for vol sizing (overrides vol-lookback)"))
    argVolFloor <- option auto (long "vol-floor" <> value 0.15 <> help "Annualized vol floor for sizing")
    argVolScaleMax <- option auto (long "vol-scale-max" <> value 1 <> help "Max volatility scaling (caps leverage)")
    argMaxVolatility <-
        optional
            ( option
                auto
                ( long "max-volatility"
                    <> value 1.5
                    <> showDefault
                    <> help "Block entries when annualized vol exceeds this (0 disables)"
                )
            )
    argVolConfGate <-
        option
            (eitherReader parseVolConfGatePreset)
            ( long "vol-conf-gate"
                <> value VolConfGateV1Default
                <> showDefaultWith (const "disabled")
                <> metavar "PRESET"
                <> help ("Frozen volatility/confidence gate preset. Choices: " ++ volConfGateChoicesCsv)
            )
    argVolConfVolatilityEvidenceMax <-
        optional (option auto (long "vol-conf-volatility-evidence-max" <> help "Override max valid volatility evidence for the vol/conf gate"))
    argVolConfLowVolThreshold <-
        optional (option auto (long "vol-conf-low-vol-threshold" <> help "Override low/medium volatility split for the vol/conf gate"))
    argVolConfHighVolThreshold <-
        optional (option auto (long "vol-conf-high-vol-threshold" <> help "Override medium/high volatility split for the vol/conf gate"))
    argVolConfWeakConfidenceThreshold <-
        optional (option auto (long "vol-conf-weak-confidence-threshold" <> help "Override weak/medium confidence split for the vol/conf gate"))
    argVolConfStrongConfidenceThreshold <-
        optional (option auto (long "vol-conf-strong-confidence-threshold" <> help "Override medium/strong confidence split for the vol/conf gate"))
    argVolConfLowMediumSizeMult <-
        optional (option auto (long "vol-conf-low-medium-size" <> help "Override entry size multiplier for low-vol medium-confidence gate cells"))
    argVolConfLowStrongSizeMult <-
        optional (option auto (long "vol-conf-low-strong-size" <> help "Override entry size multiplier for low-vol strong-confidence gate cells"))
    argVolConfMediumMediumSizeMult <-
        optional (option auto (long "vol-conf-medium-medium-size" <> help "Override entry size multiplier for medium-vol medium-confidence gate cells"))
    argVolConfMediumStrongSizeMult <-
        optional (option auto (long "vol-conf-medium-strong-size" <> help "Override entry size multiplier for medium-vol strong-confidence gate cells"))
    argVolConfHighStrongSizeMult <-
        optional (option auto (long "vol-conf-high-strong-size" <> help "Override entry size multiplier for high-vol strong-confidence gate cells"))
    let defaultRegime = defaultRegimeCalibration
    argRegimeAdxWeight <- option auto (long "regime-adx-weight" <> value (rcAdxWeight defaultRegime) <> showDefault <> help "ADX weight in regime trend-score blend (0..1)")
    argRegimeTrendThreshold <- option auto (long "regime-trend-threshold" <> value (rcTrendThreshold defaultRegime) <> showDefault <> help "Minimum trend score to classify regime as trending (0..1)")
    argRegimeRangeThreshold <- option auto (long "regime-range-threshold" <> value (rcRangeThreshold defaultRegime) <> showDefault <> help "Minimum range score to classify regime as ranging (0..1)")
    argRegimeTrendAdxFloor <- option auto (long "regime-trend-adx-floor" <> value (rcTrendAdxFloor defaultRegime) <> showDefault <> help "ADX floor where regime trend scoring starts")
    argRegimeTrendAdxSpan <- option auto (long "regime-trend-adx-span" <> value (rcTrendAdxSpan defaultRegime) <> showDefault <> help "ADX span for regime trend score saturation")
    argRegimeTrendAroonFloor <- option auto (long "regime-trend-aroon-floor" <> value (rcTrendAroonFloor defaultRegime) <> showDefault <> help "Aroon gap floor where regime trend scoring starts")
    argRegimeTrendAroonSpan <- option auto (long "regime-trend-aroon-span" <> value (rcTrendAroonSpan defaultRegime) <> showDefault <> help "Aroon gap span for regime trend score saturation")
    argRegimeTrendSlopeFloor <- option auto (long "regime-trend-slope-floor" <> value (rcTrendSlopeFloor defaultRegime) <> showDefault <> help "EMA slope floor where regime trend scoring starts")
    argRegimeTrendSlopeSpan <- option auto (long "regime-trend-slope-span" <> value (rcTrendSlopeSpan defaultRegime) <> showDefault <> help "EMA slope span for regime trend score saturation")
    argRegimeTrendAroonWeight <- option auto (long "regime-trend-aroon-weight" <> value (rcTrendAroonWeight defaultRegime) <> showDefault <> help "Aroon share of non-ADX regime trend scoring (0..1)")
    argRegimeRangeAdxCeiling <- option auto (long "regime-range-adx-ceiling" <> value (rcRangeAdxCeiling defaultRegime) <> showDefault <> help "ADX ceiling where range scoring starts to fade")
    argRegimeRangeAdxSpan <- option auto (long "regime-range-adx-span" <> value (rcRangeAdxSpan defaultRegime) <> showDefault <> help "ADX span for range score fadeout")
    argRegimeRangeWidthCeiling <- option auto (long "regime-range-width-ceiling" <> value (rcRangeWidthCeiling defaultRegime) <> showDefault <> help "Bollinger width ceiling where range scoring starts to fade")
    argRegimeRangeWidthSpan <- option auto (long "regime-range-width-span" <> value (rcRangeWidthSpan defaultRegime) <> showDefault <> help "Bollinger width span for range score fadeout")
    argRegimeRangeAdxWeight <- option auto (long "regime-range-adx-weight" <> value (rcRangeAdxWeight defaultRegime) <> showDefault <> help "ADX share of regime range scoring (0..1)")
    let defaultTa = defaultTechnicalStrategyCalibration
        defaultSignal = defaultSignalGateConfig
    argTaEntryOpenThreshold <- option auto (long "ta-entry-open-threshold" <> value (tscEntryOpenThreshold defaultTa) <> showDefault <> help "TA-specific entry threshold used by reward-edge gates")
    argTaTrendAdxThreshold <- option auto (long "ta-trend-adx-threshold" <> value (tscTrendAdxThreshold defaultTa) <> showDefault <> help "Minimum ADX for TA trend entries")
    argTaTrendStopAtrMult <- option auto (long "ta-trend-stop-atr-mult" <> value (tscTrendStopAtrMult defaultTa) <> showDefault <> help "ATR stop multiplier for TA trend entries")
    argTaTrendTakeProfitAtrMult <- option auto (long "ta-trend-tp-atr-mult" <> value (tscTrendTakeProfitAtrMult defaultTa) <> showDefault <> help "ATR take-profit multiplier for TA trend entries")
    argTaReversionRsiLower <- option auto (long "ta-reversion-rsi-lower" <> value (tscReversionRsiLower defaultTa) <> showDefault <> help "RSI lower threshold for TA reversion longs")
    argTaReversionRsiUpper <- option auto (long "ta-reversion-rsi-upper" <> value (tscReversionRsiUpper defaultTa) <> showDefault <> help "RSI upper threshold for TA reversion shorts")
    argTaReversionStochasticLower <- option auto (long "ta-reversion-stoch-lower" <> value (tscReversionStochasticLower defaultTa) <> showDefault <> help "Stochastic lower threshold for TA reversion longs")
    argTaReversionStochasticUpper <- option auto (long "ta-reversion-stoch-upper" <> value (tscReversionStochasticUpper defaultTa) <> showDefault <> help "Stochastic upper threshold for TA reversion shorts")
    argTaReversionEnvelopeLowerMult <- option auto (long "ta-reversion-envelope-lower-mult" <> value (tscReversionEnvelopeLowerMult defaultTa) <> showDefault <> help "Lower-envelope multiplier for TA reversion longs")
    argTaReversionEnvelopeUpperMult <- option auto (long "ta-reversion-envelope-upper-mult" <> value (tscReversionEnvelopeUpperMult defaultTa) <> showDefault <> help "Upper-envelope multiplier for TA reversion shorts")
    argTaReversionStopAtrMult <- option auto (long "ta-reversion-stop-atr-mult" <> value (tscReversionStopAtrMult defaultTa) <> showDefault <> help "ATR stop multiplier for TA reversion entries")
    argTaBreakoutMfiThreshold <- option auto (long "ta-breakout-mfi-threshold" <> value (tscBreakoutMfiThreshold defaultTa) <> showDefault <> help "MFI threshold for TA breakout confirmation")
    argTaBreakoutStopAtrMult <- option auto (long "ta-breakout-stop-atr-mult" <> value (tscBreakoutStopAtrMult defaultTa) <> showDefault <> help "ATR stop multiplier for TA breakout entries")
    argTaBreakoutTakeProfitAtrMult <- option auto (long "ta-breakout-tp-atr-mult" <> value (tscBreakoutTakeProfitAtrMult defaultTa) <> showDefault <> help "ATR take-profit multiplier for TA breakout entries")
    argTaSmaCrossStopAtrMult <- option auto (long "ta-sma-cross-stop-atr-mult" <> value (tscSmaCrossStopAtrMult defaultTa) <> showDefault <> help "ATR stop multiplier for SMA/EMA cross entries")
    argTaSmaCrossTakeProfitAtrMult <- option auto (long "ta-sma-cross-tp-atr-mult" <> value (tscSmaCrossTakeProfitAtrMult defaultTa) <> showDefault <> help "ATR take-profit multiplier for SMA/EMA cross entries")
    argTaRegimeSwitchAdxThreshold <- option auto (long "ta-regime-switch-adx-threshold" <> value (tscRegimeSwitchAdxThreshold defaultTa) <> showDefault <> help "ADX threshold for selecting the TA trend regime-switch branch")
    argTaRegimeSwitchBollingerBandwidthThreshold <- option auto (long "ta-regime-switch-bb-width-threshold" <> value (tscRegimeSwitchBollingerBandwidthThreshold defaultTa) <> showDefault <> help "Bollinger bandwidth threshold for selecting the TA reversion regime-switch branch")
    argTaBestCandidateMinConfidence <- option auto (long "ta-best-min-confidence" <> value (tscBestCandidateMinConfidence defaultTa) <> showDefault <> help "Minimum confidence before a TA candidate can win ta_best")
    argTaTrendConfidenceAdxOffset <- option auto (long "ta-trend-confidence-adx-offset" <> value (tscTrendConfidenceAdxOffset defaultTa) <> showDefault <> help "ADX offset used by TA trend confidence scoring")
    argTaTrendConfidenceAdxScale <- option auto (long "ta-trend-confidence-adx-scale" <> value (tscTrendConfidenceAdxScale defaultTa) <> showDefault <> help "ADX scale divisor used by TA trend confidence scoring")
    argTaTrendConfidenceMaSpreadMult <- option auto (long "ta-trend-confidence-ma-spread-mult" <> value (tscTrendConfidenceMaSpreadMult defaultTa) <> showDefault <> help "MA spread multiplier used by TA trend confidence scoring")
    argTaTrendConfidenceAroonGapMult <- option auto (long "ta-trend-confidence-aroon-gap-mult" <> value (tscTrendConfidenceAroonGapMult defaultTa) <> showDefault <> help "Aroon gap multiplier used by TA trend confidence scoring")
    argTaReversionConfidenceRocMult <- option auto (long "ta-reversion-confidence-roc-mult" <> value (tscReversionConfidenceRocMult defaultTa) <> showDefault <> help "ROC magnitude multiplier used by TA reversion confidence scoring")
    argTaBreakoutFlowDisagreementConfidence <- option auto (long "ta-breakout-flow-disagreement-confidence" <> value (tscBreakoutFlowDisagreementConfidence defaultTa) <> showDefault <> help "Confidence contribution when breakout OBV/A-D flow direction disagrees")
    argTaBreakoutConfidenceDistanceMult <- option auto (long "ta-breakout-confidence-distance-mult" <> value (tscBreakoutConfidenceDistanceMult defaultTa) <> showDefault <> help "Breakout distance multiplier used by TA breakout confidence scoring")
    argTaSmaCrossConfidenceSpreadMult <- option auto (long "ta-sma-cross-confidence-spread-mult" <> value (tscSmaCrossConfidenceSpreadMult defaultTa) <> showDefault <> help "EMA spread multiplier used by SMA-cross confidence scoring")
    argSignalEntryEdgeHeadroomMult <- option auto (long "signal-entry-edge-headroom-mult" <> value (sgcEntryEdgeHeadroomMultiple defaultSignal) <> showDefault <> help "Required entry edge as a multiple of open threshold before costs")
    argSignalEntryEdgeSpikeMult <- option auto (long "signal-entry-edge-spike-mult" <> value (sgcEntryEdgeSpikeMultiple defaultSignal) <> showDefault <> help "Entry-edge spike cap as a multiple of open threshold")
    argSignalEntryEdgeSpikeCap <- option auto (long "signal-entry-edge-spike-cap" <> value (sgcEntryEdgeSpikeCredibleCap defaultSignal) <> showDefault <> help "Absolute entry-edge spike cap")
    argSignalEntryEdgeSpikeConsecutiveLimit <- option auto (long "signal-entry-edge-spike-consecutive-limit" <> value (sgcEntryEdgeSpikeConsecutiveLimit defaultSignal) <> showDefault <> help "Audit-only edge-spike warnings allowed before blocking")
    argSignalTrendSlackMult <- option auto (long "signal-trend-slack-mult" <> value (sgcTrendConfirmationSlackMultiple defaultSignal) <> showDefault <> help "Trend SMA confirmation slack as a multiple of open threshold")
    argSignalTrendSlackCap <- option auto (long "signal-trend-slack-cap" <> value (sgcTrendConfirmationSlackCap defaultSignal) <> showDefault <> help "Maximum trend SMA confirmation slack")
    argSignalDirectionalityLookbackBars <- option auto (long "signal-directionality-lookback-bars" <> value (sgcDirectionalityLookbackBars defaultSignal) <> showDefault <> help "Bars used by fresh-entry directionality efficiency/z-score gate")
    argSignalDirectionalityChopEfficiencyMax <- option auto (long "signal-directionality-chop-efficiency-max" <> value (sgcDirectionalityChopEfficiencyMax defaultSignal) <> showDefault <> help "Maximum path efficiency classified as chop")
    argSignalDirectionalityMrEfficiencyMax <- option auto (long "signal-directionality-mr-efficiency-max" <> value (sgcDirectionalityMrEfficiencyMax defaultSignal) <> showDefault <> help "Maximum path efficiency requiring weak-band MR/z-score review")
    argSignalDirectionalityWeakZMin <- option auto (long "signal-directionality-weak-z-min" <> value (sgcDirectionalityWeakBandZMin defaultSignal) <> showDefault <> help "Minimum signed z-score for weak-band directionality confirmation")
    argSignalPredictorTrackingFloor <- option auto (long "signal-predictor-tracking-floor" <> value (sgcPredictorTrackingFloor defaultSignal) <> showDefault <> help "Minimum predictor/price dynamic-range ratio before a no-trade method is considered live")
    argRebalanceBars <- option auto (long "rebalance-bars" <> value 24 <> showDefault <> help "Rebalance position size every N bars when size targets change (0 disables; default anchors to entry age)")
    argRebalanceThreshold <- option auto (long "rebalance-threshold" <> value 0.05 <> showDefault <> help "Minimum abs size delta required to rebalance (0 disables)")
    argRebalanceCostMult <- option auto (long "rebalance-cost-mult" <> value 0.0 <> showDefault <> help "Extra rebalance threshold as a multiple of per-side cost (0 disables)")
    argRebalanceGlobal <- switch (long "rebalance-global" <> help "Anchor rebalance cadence to global bars instead of entry age")
    argRebalanceResetOnSignal <- switch (long "rebalance-reset-on-signal" <> help "Reset rebalance cadence when a same-side open signal updates size")
    argFundingRate <- option auto (long "funding-rate" <> long "financing-rate" <> value 0.1 <> showDefault <> help "Annualized funding/borrow rate applied per bar in backtests (fraction; negative allowed; side-agnostic unless --funding-by-side)")
    argFundingBySide <- switch (long "funding-by-side" <> help "Apply funding sign by side (long pays positive, short receives)")
    argFundingOnOpen <- switch (long "funding-on-open" <> help "Charge funding for bars opened with a position (even if exited intrabar)")
    argFundingOiAware <-
        defaultOffSwitch
            "funding-oi-aware"
            "no-funding-oi-aware"
            "Enable funding/OI-aware gating and sizing dampening."
            "Disable funding/OI-aware gating and sizing dampening."
    argFundingOiFundingCap <- optional (option auto (long "funding-oi-funding-cap" <> help "Block entries when side-adjusted funding exceeds this cap (fraction; 0 disables)"))
    argFundingOiVolLookback <- option auto (long "funding-oi-vol-lookback" <> value 48 <> showDefault <> help "Lookback bars for volatility proxy used by funding/OI-aware gating")
    argFundingOiVolCap <- optional (option auto (long "funding-oi-vol-cap" <> help "Block entries when volatility proxy exceeds this level (0 disables)"))
    argFundingOiSizeMult <- option auto (long "funding-oi-size-mult" <> value 0.7 <> showDefault <> help "Max position-size multiplier applied by funding/OI-aware dampening (0..1)")
    argBlendWeight <- option auto (long "blend-weight" <> value 0.5 <> help "Kalman weight for --method blend/conf_blend/conf_pick/conformal_clip/cost_pick/harmonic_blend/disagreement_guard/median_blend/neutral_guard/risk_parity_blend/consensus_boost/anchor_blend/tension_gate/entropy_blend/coherence_gate/divergence_gate/fractal_blend/phase_cancel/softmax_blend/smooth_softmax_blend/hedge_blend/meta_hedge_blend/net_softmax_blend/edge_blend/edge_pick/geo_blend/regime_switch (0..1)")
    argBlendSoftmaxScale <- option auto (long "blend-softmax-scale" <> value 600 <> showDefault <> help "Edge-delta scale for --method softmax_blend")
    argBlendNetSoftmaxScale <- option auto (long "blend-net-softmax-scale" <> value 6000 <> showDefault <> help "Net-edge-delta scale for --method net_softmax_blend")
    argBlendEdgePower <- option auto (long "blend-edge-power" <> value 1.0 <> showDefault <> help "Edge ratio exponent for --method edge_blend/edge_pick")
    argBlendSmoothAlpha <- option auto (long "blend-smooth-alpha" <> value 0.2 <> showDefault <> help "EMA alpha for --method smooth_softmax_blend weights (0..1)")
    argBlendHedgeEta <- option auto (long "blend-hedge-eta" <> value 6.0 <> showDefault <> help "Learning rate for --method hedge_blend")
    argBlendHedgeMaxError <- option auto (long "blend-hedge-max-error" <> value 0.1 <> showDefault <> help "Maximum per-step return error used by --method hedge_blend")
    argBlendDivergenceK <- option auto (long "blend-divergence-k" <> value 4.0 <> showDefault <> help "Open-threshold multiple controlling --method divergence_gate shrinkage")
    argBlendRegimeHighVolCutoff <- option auto (long "blend-regime-high-vol-cutoff" <> value 0.6 <> showDefault <> help "High-volatility probability cutoff for --method regime_switch/router and performance-regime gates")
    argBlendRegimeKalmanZCutoff <- option auto (long "blend-regime-kalman-z-cutoff" <> value 1.0 <> showDefault <> help "Kalman z-score cutoff for --method regime_switch/router")
    argBlendBanditExploreScale <- option auto (long "blend-bandit-explore-scale" <> value 0.25 <> showDefault <> help "UCB exploration bonus scale for --method bandit_router")
    argBlendFractalReturnClamp <- option auto (long "blend-fractal-return-clamp" <> value 0.75 <> showDefault <> help "Maximum absolute per-bar return emitted by --method fractal_blend")
    argBlendFractalAlignedGain <- option auto (long "blend-fractal-aligned-gain" <> value 1.12 <> showDefault <> help "Signed-root return gain when fractal_blend sources agree")
    argBlendFractalConflictGain <- option auto (long "blend-fractal-conflict-gain" <> value 0.82 <> showDefault <> help "Signed-root return gain when fractal_blend sources conflict")
    argBlendCoherenceConflictFloor <- option auto (long "blend-coherence-conflict-floor" <> value 0.2 <> showDefault <> help "Base shrink factor when coherence_gate sources conflict")
    argBlendCoherenceConflictScale <- option auto (long "blend-coherence-conflict-scale" <> value 0.5 <> showDefault <> help "Coherence-weighted shrink scale when coherence_gate sources conflict")
    argBlendCoherenceBoostThreshold <- option auto (long "blend-coherence-boost-threshold" <> value 0.6 <> showDefault <> help "Minimum source coherence before coherence_gate boosts agreement")
    argBlendCoherenceBoostGain <- option auto (long "blend-coherence-boost-gain" <> value 0.35 <> showDefault <> help "Maximum agreement boost gain for --method coherence_gate")
    argBlendCoherenceBoostSpan <- option auto (long "blend-coherence-boost-span" <> value 0.4 <> showDefault <> help "Coherence range over which coherence_gate boost gain ramps")
    argBlendAnchorConflictBase <- option auto (long "blend-anchor-conflict-base" <> value 0.6 <> showDefault <> help "Base neutral-anchor weight when anchor_blend sources conflict (0..1)")
    argBlendAnchorConflictScale <- option auto (long "blend-anchor-conflict-scale" <> value 0.4 <> showDefault <> help "Conflict-strength neutral-anchor scale for --method anchor_blend (0..1)")
    argBlendAnchorAlignedScale <- option auto (long "blend-anchor-aligned-scale" <> value 0.2 <> showDefault <> help "Agreement neutral-anchor scale for --method anchor_blend (0..1)")
    argBlendTensionConflictShrink <- option auto (long "blend-tension-conflict-shrink" <> value 0.25 <> showDefault <> help "Shrink factor applied to weaker conflicting source in --method tension_gate (0..1)")
    argBlendTensionNeutralShrink <- option auto (long "blend-tension-neutral-shrink" <> value 0.5 <> showDefault <> help "Shrink factor applied to neutral tension_gate tie cases (0..1)")
    argBlendEntropyConflictFloor <- option auto (long "blend-entropy-conflict-floor" <> value 0.35 <> showDefault <> help "Base blend alpha when entropy_blend sources conflict (0..1)")
    argBlendEntropyConflictScale <- option auto (long "blend-entropy-conflict-scale" <> value 0.5 <> showDefault <> help "Entropy-weighted alpha scale when entropy_blend sources conflict (0..1)")
    argBlendEntropyAlignedBase <- option auto (long "blend-entropy-aligned-base" <> value 0.95 <> showDefault <> help "Base blend alpha when entropy_blend sources agree (0..1)")
    argBlendEntropyAlignedEntropyScale <- option auto (long "blend-entropy-aligned-entropy-scale" <> value 0.25 <> showDefault <> help "Entropy-weighted alpha reduction when entropy_blend sources agree (0..1)")
    argBlendPhaseCancelReturnClamp <- option auto (long "blend-phase-cancel-return-clamp" <> value 0.75 <> showDefault <> help "Maximum absolute per-bar return emitted by --method phase_cancel")
    argBlendPhaseCancelConflictFloor <- option auto (long "blend-phase-cancel-conflict-floor" <> value 0.1 <> showDefault <> help "Base return multiplier when phase_cancel sources conflict")
    argBlendPhaseCancelConflictScale <- option auto (long "blend-phase-cancel-conflict-scale" <> value 0.6 <> showDefault <> help "Cancellation-sensitive return multiplier for --method phase_cancel conflicts")
    argBlendPhaseCancelAlignmentScale <- option auto (long "blend-phase-cancel-alignment-scale" <> value 0.4 <> showDefault <> help "Agreement-sensitive return boost for --method phase_cancel")
    argRouterLookback <- option auto (long "router-lookback" <> value 30 <> help "Lookback bars for --method router/bandit_router scoring (>= 2)")
    argRouterRegimeMinBars <- option auto (long "router-regime-min-bars" <> value 3 <> showDefault <> help "Minimum same-regime bars before router/bandit_router restricts scoring to the current volatility regime")
    argRouterRegimeMinFraction <- option auto (long "router-regime-min-fraction" <> value 0.25 <> showDefault <> help "Minimum same-regime lookback fraction before router/bandit_router restricts scoring to the current volatility regime")
    argRouterMinScore <- option auto (long "router-min-score" <> value 0.25 <> help "Minimum router score (blend of accuracy*coverage and return) to accept a model (0..1)")
    argRouterScorePnlWeight <-
        option
            auto
            ( long "router-score-pnl-weight"
                <> value 0.5
                <> help "Weight for return-aware router scoring (0=accuracy*coverage only, 1=return only)"
            )
    argTriLayer <- switch (long "tri-layer" <> help "Enable tri-layer entry gating (Kalman cloud + price action trigger)")
    argTriLayerFastMult <- option auto (long "tri-layer-fast-mult" <> value 0.5 <> help "Measurement variance multiplier for the fast Kalman cloud line (requires --tri-layer)")
    argTriLayerSlowMult <- option auto (long "tri-layer-slow-mult" <> value 2.0 <> help "Measurement variance multiplier for the slow Kalman cloud line (requires --tri-layer)")
    argTriLayerCloudPadding <- option auto (long "tri-layer-cloud-padding" <> value 0.0 <> showDefault <> help "Expand the Kalman cloud by this fraction of price when checking touches (0 = strict)")
    argTriLayerCloudSlope <- option auto (long "tri-layer-cloud-slope" <> value 0.0 <> showDefault <> help "Require Kalman cloud slope to exceed this fraction of price (0 = sign-only)")
    argTriLayerCloudWidth <- option auto (long "tri-layer-cloud-width" <> value 0.0 <> showDefault <> help "Block tri-layer entries when cloud width exceeds this fraction of price (0 disables)")
    argTriLayerTouchLookback <- option auto (long "tri-layer-touch-lookback" <> value 1 <> showDefault <> help "Allow cloud touches up to N bars back (1 = current bar)")
    argTriLayerRequirePriceAction <-
        defaultOnSwitch
            "tri-layer-price-action"
            "no-tri-layer-price-action"
            "Require price-action triggers when tri-layer is enabled (default on)."
            "Disable price-action triggers for tri-layer."
    argTriLayerPriceActionBody <- option auto (long "tri-layer-price-action-body" <> value 0.0 <> showDefault <> help "Override min candle body fraction for tri-layer price-action patterns (0 = default)")
    argTriLayerPriceActionBodyOpenThresholdMult <- option auto (long "tri-layer-price-action-body-open-threshold-mult" <> value defaultTriLayerPriceActionBodyOpenThresholdMult <> showDefault <> help "Default min candle body fraction as a multiple of open threshold when --tri-layer-price-action-body is 0")
    argTriLayerPriceActionWickRatio <- option auto (long "tri-layer-price-action-wick-ratio" <> value 2.0 <> showDefault <> help "Minimum long-wick/body ratio for tri-layer hammer and shooting-star triggers")
    argTriLayerPriceActionOppositeWickMax <- option auto (long "tri-layer-price-action-opposite-wick-max" <> value 0.5 <> showDefault <> help "Maximum opposite-wick/body ratio for tri-layer hammer and shooting-star triggers")
    argTriLayerPriceActionBodyTolerance <- option auto (long "tri-layer-price-action-body-tolerance" <> value 0.2 <> showDefault <> help "Maximum relative body-size mismatch for tri-layer railroad-track triggers")
    argTriLayerExitOnSlow <- switch (long "tri-layer-exit-on-slow" <> help "Exit when price closes across the slow Kalman line (requires --tri-layer)")
    argKalmanBandLookback <- option auto (long "kalman-band-lookback" <> value 0 <> showDefault <> help "Lookback bars for Kalman-band exits (0 disables; must be >= 2)")
    argKalmanBandStdMult <- option auto (long "kalman-band-std-mult" <> value 0 <> showDefault <> help "Std-dev multiple for Kalman-band exits (0 disables)")
    argLstmExitFlipBars <- option auto (long "lstm-exit-flip-bars" <> value 0 <> showDefault <> help "Exit after N consecutive LSTM bars flip against the position (0 disables)")
    argLstmExitFlipGraceBars <- option auto (long "lstm-exit-flip-grace-bars" <> value 0 <> showDefault <> help "Ignore LSTM flip exits during the first N bars of a trade")
    argLstmExitFlipStrong <- switch (long "lstm-exit-flip-strong" <> help "Require strong LSTM confidence for flip exits (uses --lstm-confidence-hard)")
    argSignalExitConfirmBars <- option auto (long "signal-exit-confirm-bars" <> value 2 <> showDefault <> help "Require N consecutive opposing/flat signal bars before live bot SIGNAL exits (1 keeps immediate exits)")
    argMaxOrderErrors <- optional (option auto (long "max-order-errors" <> help "Halt the live bot after N consecutive order failures"))
    argExecutionMakerFirst <-
        defaultOnSwitch
            "execution-maker-first"
            "no-execution-maker-first"
            "Enable maker-first entry pacing (wait for favorable ticks) with optional market fallback (default on)."
            "Disable maker-first entry pacing."
    argExecutionMakerOffsetBps <- option auto (long "execution-maker-offset-bps" <> value 2 <> showDefault <> help "Favorable-price offset in basis points for maker-first pacing")
    argExecutionMakerTimeoutSec <- option auto (long "execution-maker-timeout-sec" <> value 3 <> showDefault <> help "Maximum wait time (seconds) for maker-first pacing before fallback/skip")
    argExecutionMakerPollMs <- option auto (long "execution-maker-poll-ms" <> value 250 <> showDefault <> help "Polling interval (ms) while waiting for maker-first pacing")
    argExecutionMakerFallbackMarket <-
        defaultOnSwitch
            "execution-maker-fallback-market"
            "no-execution-maker-fallback-market"
            "Fallback to immediate market execution after maker-first timeout (default on)."
            "Do not fallback to market execution after maker-first timeout."
    argExecutionMakerExits <-
        switch
            ( long "execution-maker-exits"
                <> help "Live futures bots: close on a signal, take-profit or max-hold exit with a reduce-only post-only order at the touch first, resting up to --execution-maker-timeout-sec (at most a quarter bar) with protection orders still armed; the rest closes at market. Stop, trailing-stop and risk-halt exits always close at market (default off)."
            )
    argPeriodsPerYear <- optional (option auto (long "periods-per-year" <> help "For annualized metrics (e.g., 365 for 1d, 8760 for 1h)"))
    argJson <- switch (long "json" <> help "Output JSON to stdout (CLI mode only)")
    argTradeLog <- optional (strOption (long "trade-log" <> metavar "FILE" <> help "Append closed-trade NDJSON records to FILE"))
    argServe <- switch (long "serve" <> help "Run REST API server on localhost instead of running the CLI workflow")
    argOpsBackfillCommits <- switch (long "ops-backfill-commits" <> help "Backfill git_commits from repo history and link ops by commit time (requires TRADER_DB_URL)")
    argTopCombosBackfillCloseTiming <-
        switch
            ( long "top-combos-backfill-close-timing"
                <> help "Rerun persisted top combos through the close-timing analyzer, store metrics.closeTiming, and retune params.maxHoldBars when recommended."
            )
    argAdoptComboFile <- optional (strOption (long "adopt-combo-file" <> metavar "FILE" <> help "Top-combos export JSON to adopt a combo from (CLI backtest only; requires --adopt-combo-uuid)"))
    argAdoptComboUuid <- optional (strOption (long "adopt-combo-uuid" <> metavar "UUID" <> help "Apply this combo's params exactly as live bot adoption does (venue cost floors, adoption caps)"))
    argPort <- option auto (long "port" <> value 8080 <> help "REST API port (when --serve)")
    argKalmanZMin <- option auto (long "kalman-z-min" <> value 0.5 <> help "Min |Kalman mean|/std (z-score) required to treat Kalman as directional (0 disables)")
    argKalmanZMax <- option auto (long "kalman-z-max" <> value 3 <> help "Z-score mapped to position size=1 when --confidence-sizing is enabled")
    argKalmanMinStdFloor <- option auto (long "kalman-min-std-floor" <> value 1e-6 <> help "Minimum std floor for Kalman z-score to avoid division by near-zero")
    argMaxHighVolProb <- optional (option auto (long "max-high-vol-prob" <> help "If set, block trades when HMM high-vol regime prob exceeds this (0..1)"))
    argMaxConformalWidth <- optional (option auto (long "max-conformal-width" <> help "If set, block trades when conformal interval width exceeds this (return units)"))
    argMaxQuantileWidth <- optional (option auto (long "max-quantile-width" <> help "If set, block trades when quantile (q90-q10) width exceeds this (return units)"))
    argConfirmConformal <-
        defaultOnSwitch
            "confirm-conformal"
            "no-confirm-conformal"
            "Require conformal interval to agree with the chosen direction (default on)."
            "Disable conformal confirmation."
    argConfirmQuantiles <-
        defaultOnSwitch
            "confirm-quantiles"
            "no-confirm-quantiles"
            "Require quantiles to agree with the chosen direction (default on)."
            "Disable quantile confirmation."
    argConfidenceSizing <-
        defaultOnSwitch
            "confidence-sizing"
            "no-confidence-sizing"
            "Scale entries by confidence (Kalman z-score / interval widths); leaves exits unscaled (default on)."
            "Disable confidence sizing for entries."
    argProtectionMinConfidence <-
        option
            auto
            ( long "protection-min-confidence"
                <> value 0
                <> showDefault
                <> help "Min confidence required to place exchange protection orders (stop-loss / take-profit) when enabled (0 disables)."
            )
    let capitalDefaults = defaultCapitalPreservationConfig
        defaultMaybeDouble = fromMaybe 0
    argCapitalPreservationLookback <- option auto (long "capital-preservation-lookback" <> value (cpcLookback capitalDefaults) <> showDefault <> help "Closed-trade lookback for live capital-preservation rolling loss/Sharpe gates")
    argCapitalPreservationMinTrades <- option auto (long "capital-preservation-min-trades" <> value (cpcMinTrades capitalDefaults) <> showDefault <> help "Minimum closed trades required before rolling capital-preservation gates engage")
    argCapitalPreservationMaxDrawdown <- option auto (long "capital-preservation-max-drawdown" <> value (defaultMaybeDouble (cpcMaxDrawdown capitalDefaults)) <> showDefault <> help "Live drawdown that blocks fresh entries (0 disables)")
    argCapitalPreservationMaxRollingLoss <- option auto (long "capital-preservation-max-rolling-loss" <> value (defaultMaybeDouble (cpcMaxRollingLoss capitalDefaults)) <> showDefault <> help "Rolling closed-trade loss that blocks fresh entries (0 disables)")
    argCapitalPreservationMinSharpe <- option auto (long "capital-preservation-min-sharpe" <> value (defaultMaybeDouble (cpcMinSharpe capitalDefaults)) <> showDefault <> help "Minimum rolling closed-trade Sharpe for fresh entries")
    argCapitalPreservationLossStreakMax <- option auto (long "capital-preservation-loss-streak-max" <> value (cpcLossStreakMax capitalDefaults) <> showDefault <> help "Consecutive closed-trade losses that block fresh entries (0 disables)")
    argLstmConfidenceSoft <- option auto (long "lstm-confidence-soft" <> value 0.6 <> showDefault <> help "Soft LSTM confidence threshold for sizing (linear ramp to --lstm-confidence-hard; requires --confidence-sizing)")
    argLstmConfidenceHard <- option auto (long "lstm-confidence-hard" <> value 0.8 <> showDefault <> help "Hard LSTM confidence threshold for sizing (0 disables; requires --confidence-sizing)")
    argRsiPeriod <- option auto (long "rsi-period" <> value 14 <> showDefault <> help "RSI lookback period in bars (>= 1)")
    argRsiLower <- option auto (long "rsi-lower" <> value 30 <> showDefault <> help "RSI lower threshold for mean-reversion oversold condition")
    argRsiUpper <- option auto (long "rsi-upper" <> value 70 <> showDefault <> help "RSI upper threshold for mean-reversion overbought condition")
    argMinPositionSize <- option auto (long "min-position-size" <> value 0.15 <> help "Minimum entry size after sizing/vol scaling; skip if below this (0..1)")
    argKellyLiteSizing <-
        defaultOffSwitch
            "kelly-lite-sizing"
            "no-kelly-lite-sizing"
            "Enable Kelly-lite size scaling from estimated edge and variance."
            "Disable Kelly-lite size scaling."
    argKellyLiteFraction <- option auto (long "kelly-lite-fraction" <> value 0.5 <> showDefault <> help "Fraction applied to Kelly-lite size scale")
    argKellyLiteFloor <- option auto (long "kelly-lite-floor" <> value 0 <> showDefault <> help "Lower bound for Kelly-lite size scale")
    argKellyLiteCap <- option auto (long "kelly-lite-cap" <> value 1 <> showDefault <> help "Upper bound for Kelly-lite size scale")
    argPredictionMarketHerd <-
        defaultOffSwitch
            "prediction-market-herd"
            "no-prediction-market-herd"
            "Use Polymarket crypto up/down odds as an opt-in live entry confirmation and confidence boost."
            "Disable prediction-market herd confirmation."
    argPredictionMarketHerdMinProbability <- option auto (long "prediction-market-herd-min-probability" <> value 0.5 <> showDefault <> help "Minimum same-side Polymarket probability required to keep an entry when --prediction-market-herd is enabled")
    argPredictionMarketHerdMaxBoost <- option auto (long "prediction-market-herd-max-boost" <> value 0.25 <> showDefault <> help "Maximum fractional entry-size boost from same-side Polymarket herd evidence")
    argPredictionMarketHerdMinVolume <- option auto (long "prediction-market-herd-min-volume" <> value 0 <> showDefault <> help "Minimum Polymarket market volume required for herd evidence")
    argPredictionMarketHerdLimit <- option auto (long "prediction-market-herd-limit" <> value 50 <> showDefault <> help "Maximum Polymarket search events to inspect for herd evidence")
    argPredictionMarketHerdFreshTtlSec <- option auto (long "prediction-market-herd-fresh-ttl-sec" <> value (realToFrac (pmfcFreshTtl defaultPredictionMarketFetchConfig)) <> showDefault <> help "Seconds a cached Polymarket herd signal is considered fresh")
    argPredictionMarketHerdStaleTtlSec <- option auto (long "prediction-market-herd-stale-ttl-sec" <> value (realToFrac (pmfcStaleTtl defaultPredictionMarketFetchConfig)) <> showDefault <> help "Seconds a cached Polymarket herd signal may be used as stale fallback after refresh errors")
    argPredictionMarketHerdScoreBase <- option auto (long "prediction-market-herd-score-base" <> value (pmfcScoreBase defaultPredictionMarketFetchConfig) <> showDefault <> help "Base score added to eligible Polymarket herd markets")
    argPredictionMarketHerdIntervalMatchBonus <- option auto (long "prediction-market-herd-interval-match-bonus" <> value (pmfcIntervalMatchBonus defaultPredictionMarketFetchConfig) <> showDefault <> help "Score bonus when a Polymarket herd market matches the requested interval")
    argPredictionMarketHerdTimeDecayBonus <- option auto (long "prediction-market-herd-time-decay-bonus" <> value (pmfcTimeDecayBonus defaultPredictionMarketFetchConfig) <> showDefault <> help "Score numerator for favoring nearer non-expired Polymarket herd markets")
    argPredictionMarketHerdPastEndPenalty <- option auto (long "prediction-market-herd-past-end-penalty" <> value (pmfcPastEndPenalty defaultPredictionMarketFetchConfig) <> showDefault <> help "Score contribution for expired Polymarket herd markets")
    argPredictionMarketHerdVolumeScoreWeight <- option auto (long "prediction-market-herd-volume-score-weight" <> value (pmfcVolumeScoreWeight defaultPredictionMarketFetchConfig) <> showDefault <> help "Multiplier applied to log-volume in Polymarket herd market scoring")
    argTuneStressVolMult <- option auto (long "tune-stress-vol-mult" <> value 1.0 <> help "Stress volatility multiplier for tune scoring (1 disables)")
    argTuneStressShock <- option auto (long "tune-stress-shock" <> value 0.0 <> help "Stress shock added to returns for tune scoring (0 disables)")
    argTuneStressWeight <- option auto (long "tune-stress-weight" <> value 0.0 <> help "Penalty weight for stress scenario in tune scoring (0 disables)")

    pure Args{argCloseThreshold = fromMaybe argOpenThreshold mCloseThreshold, ..}

argBinanceMarket :: Args -> BinanceMarket
argBinanceMarket args =
    case (argBinanceFutures args, argBinanceMargin args) of
        -- Validation rejects this combination, but if it still slips through,
        -- keep behavior aligned with the explicit futures flag rather than
        -- silently downgrading to spot.
        (True, True) -> MarketFutures
        (True, False) -> MarketFutures
        (False, True) -> MarketMargin
        (False, False) -> MarketSpot

argLookback :: Args -> Int
argLookback args =
    case argLookbackBars args of
        Just n ->
            max 2 n
        Nothing ->
            case lookbackBarsFrom (argInterval args) (argLookbackWindow args) of
                Left _ -> 2
                Right n ->
                    max 2 n

isDexPlatform :: Platform -> Bool
isDexPlatform p =
    case p of
        PlatformUniswap -> True
        PlatformCurve -> True
        PlatformSushiswap -> True
        PlatformBalancer -> True
        PlatformPancakeswap -> True
        PlatformOneInch -> True
        _ -> False

lookbackBarsForValidation :: Args -> Int
lookbackBarsForValidation args =
    let prefersCsvBars = isDexPlatform (argPlatform args) && present (argData args)
        barsCsv = resolveBarsForCsv args
        barsPlatform = resolveBarsForPlatform args
     in if prefersCsvBars
            then barsCsv
            else case argBinanceSymbol args of
                Just _ -> barsPlatform
                Nothing -> barsCsv
  where
    present = maybe False (not . null . trim)

requiredBarsForLookback :: Args -> Int
requiredBarsForLookback args =
    if argTradeOnly args && methodIsTechnicalAnalysis (argMethod args)
        then 60
        else argLookback args + 1

requiredBarsForLookbackLabel :: Args -> String
requiredBarsForLookbackLabel args =
    if argTradeOnly args && methodIsTechnicalAnalysis (argMethod args)
        then "technical-analysis method"
        else "lookback=" ++ show (argLookback args)

normalizeBarsForLookback :: Args -> Args
normalizeBarsForLookback args =
    let hasDataSource = present (argData args) || present (argBinanceSymbol args)
        barsForLookback = lookbackBarsForValidation args
        requiredBars = requiredBarsForLookback args
        canAdjustToRequirement =
            case argPlatform args of
                PlatformBinance -> requiredBars <= 1000
                _ -> True
     in if hasDataSource && barsForLookback > 0 && barsForLookback < requiredBars && canAdjustToRequirement
            then args{argBars = Just requiredBars}
            else args
  where
    present = maybe False (not . null . trim)

applyBackendAutostartSizingDefault :: Args -> Args
applyBackendAutostartSizingDefault args
    | hasSizing (argOrderQuantity args) = args
    | hasSizing (argOrderQuote args) = args
    | hasSizing (argOrderQuoteFraction args) = args
    | otherwise = args{argOrderQuoteFraction = Just 1}
  where
    hasSizing = maybe False (> 0)

defaultServeTradeLogPath :: FilePath
defaultServeTradeLogPath = ".tmp/trader/live_trades.ndjson"

validateArgs :: Args -> Either String Args
validateArgs args0 = do
    let normalizeDelimitedSymbol delim raw =
            let normalized = map toUpper (trim raw)
             in map (normalizeDelimiter delim) normalized
        normalizeDelimiter delim c
            | c == delim = delim
            | c == '/' = delim
            | delim == '-' && c == '_' = delim
            | delim == '_' && c == '-' = delim
            | otherwise = c
        symbolNormalizer =
            case argPlatform args0 of
                p | isDexPlatform p -> trim
                PlatformCoinbase -> normalizeCoinbaseSymbol
                PlatformPoloniex -> normalizePoloniexSymbol
                PlatformBinance -> normalizeBinanceSymbol
                _ -> map toUpper . trim
        normalizeBinanceSymbol raw =
            fromMaybe (map toUpper (trim raw)) (sanitizeSymbolForPlatform (Just "binance") raw)
        normalizeCoinbaseSymbol raw =
            fromMaybe (normalizeDelimitedSymbol '-' raw) (sanitizeSymbolForPlatform (Just "coinbase") raw)
        normalizePoloniexSymbol raw =
            fromMaybe (normalizeDelimitedSymbol '_' raw) (sanitizeSymbolForPlatform (Just "poloniex") raw)
    let args =
            args0
                { argData = fmap trim (argData args0)
                , argBinanceSymbol = fmap symbolNormalizer (argBinanceSymbol args0)
                , argInterval = normalizeIntervalCode (argInterval args0)
                , argPriceCol = trim (argPriceCol args0)
                , argHighCol = fmap trim (argHighCol args0)
                , argLowCol = fmap trim (argLowCol args0)
                , argDexBaseToken = fmap trim (argDexBaseToken args0)
                , argDexQuoteToken = fmap trim (argDexQuoteToken args0)
                , argDexProtocols = fmap trim (argDexProtocols args0)
                , argBacktestFrom = fmap trim (argBacktestFrom args0)
                , argBacktestTo = fmap trim (argBacktestTo args0)
                , argIdempotencyKey = fmap trim (argIdempotencyKey args0)
                , argTradeLog =
                    case fmap trim (argTradeLog args0) of
                        Nothing | argServe args0 -> Just defaultServeTradeLogPath
                        other -> other
                , argTradeAllowedSymbols = map symbolNormalizer (argTradeAllowedSymbols args0)
                }
        present = maybe False (not . null)
    case argData args of
        Just "" -> Left "--data cannot be empty"
        _ -> pure ()
    case argTradeLog args of
        Just "" -> Left "--trade-log cannot be empty"
        Just raw | '\0' `elem` raw -> Left "--trade-log cannot contain null bytes"
        _ -> pure ()
    case argBinanceSymbol args of
        Just "" -> Left "--binance-symbol cannot be empty"
        _ -> pure ()
    case argBinanceSymbol args of
        Nothing -> pure ()
        Just sym ->
            case argPlatform args of
                PlatformBinance ->
                    ensure
                        "--symbol must be a valid Binance symbol (e.g., BTCUSDT or BTC/USDT)"
                        (isJust (sanitizeSymbolForPlatform (Just "binance") sym))
                PlatformCoinbase ->
                    ensure
                        "--symbol must use Coinbase BASE-QUOTE format (e.g., BTC-USD or BTC/USD)"
                        (isJust (sanitizeSymbolForPlatform (Just "coinbase") sym))
                PlatformPoloniex ->
                    ensure
                        "--symbol must use Poloniex BASE_QUOTE format (e.g., BTC_USDT or BTC/USDT)"
                        (isJust (sanitizeSymbolForPlatform (Just "poloniex") sym))
                _ -> pure ()
    case argDexBaseToken args of
        Just "" -> Left "--dex-base-token cannot be empty"
        _ -> pure ()
    case argDexQuoteToken args of
        Just "" -> Left "--dex-quote-token cannot be empty"
        _ -> pure ()
    case argDexProtocols args of
        Just "" -> Left "--dex-protocols cannot be empty"
        _ -> pure ()
    let isDex = isDexPlatform (argPlatform args)
    ensure
        "Provide only one of --data or --binance-symbol (unless using a DEX platform with --data)"
        (not (present (argData args) && present (argBinanceSymbol args) && not isDex))
    ensure
        "Provide a data source: --data or --binance-symbol (unless using --serve, --ops-backfill-commits, or --top-combos-backfill-close-timing)"
        (argServe args || argOpsBackfillCommits args || argTopCombosBackfillCloseTiming args || present (argData args) || present (argBinanceSymbol args))
    ensure
        "--json cannot be used with --serve, --ops-backfill-commits, or --top-combos-backfill-close-timing"
        (not (argJson args && (argServe args || argOpsBackfillCommits args || argTopCombosBackfillCloseTiming args)))
    ensure "--ops-backfill-commits cannot be used with --serve" (not (argOpsBackfillCommits args && argServe args))
    ensure "--backtest-signal-delay-bars must be >= 0" (argBacktestSignalDelayBars args >= 0)
    ensure "--adopt-combo-file and --adopt-combo-uuid must be given together" (isJust (argAdoptComboFile args) == isJust (argAdoptComboUuid args))
    ensure "--adopt-combo-file cannot be used with --serve, --trade-only or exchange trading" (not (isJust (argAdoptComboFile args) && (argServe args || argTradeOnly args || argBinanceTrade args || argBinanceLive args)))
    ensure "--backtest-cost-multiplier must be finite and > 0" (let m = argBacktestCostMultiplier args in not (isNaN m || isInfinite m) && m > 0)
    ensure "backtest stresses cannot be used with --serve, --trade-only, exchange trading or maintenance modes" (not ((argBacktestCostMultiplier args /= 1 || argBacktestSignalDelayBars args /= 0) && (argServe args || argTradeOnly args || argBinanceTrade args || argBinanceLive args || argOpsBackfillCommits args || argTopCombosBackfillCloseTiming args)))
    -- Tuning would still read undelayed signals, so the tuned thresholds would not match the stressed timing.
    ensure "--backtest-signal-delay-bars cannot be used with --sweep-threshold or --optimize-operations" (not (argBacktestSignalDelayBars args /= 0 && (argSweepThreshold args || argOptimizeOperations args)))
    ensure "--top-combos-backfill-close-timing cannot be used with --serve" (not (argTopCombosBackfillCloseTiming args && argServe args))
    ensure "Choose only one of --futures or --margin" (not (argBinanceFutures args && argBinanceMargin args))
    ensure "--min-round-trips must be >= 0" (argMinRoundTrips args >= 0)
    let isBinance = argPlatform args == PlatformBinance
        isCoinbase = argPlatform args == PlatformCoinbase
        supportsTrading = platformSupportsTrading (argPlatform args)
        supportsLiveMode = isBinance || isCoinbase
        hasDexBaseToken = present (argDexBaseToken args)
        hasDexQuoteToken = present (argDexQuoteToken args)
        hasDexTokens = hasDexBaseToken && hasDexQuoteToken
    ensure "--dex-base-token and --dex-quote-token must be provided together" (hasDexBaseToken == hasDexQuoteToken)
    ensure "--futures/--margin are only supported on Binance" (isBinance || not (argBinanceFutures args || argBinanceMargin args))
    ensure "--binance-testnet is only supported on Binance" (isBinance || not (argBinanceTestnet args))
    ensure "--binance-live is only supported on Binance/Coinbase" (supportsLiveMode || not (argBinanceLive args))
    ensure "--binance-trade is only supported on trading platforms" (supportsTrading || not (argBinanceTrade args))
    ensure
        "--exogenous-derivatives requires a Binance futures --symbol data source"
        ( not (argExogenousDerivatives args)
            || (isBinance && argBinanceFutures args && isNothing (argData args) && present (argBinanceSymbol args))
        )
    ensure
        "--exogenous-derivatives is research-backtest only and cannot be used with --trade-only, --binance-trade, --binance-live, or --serve"
        ( not (argExogenousDerivatives args)
            || not (argTradeOnly args || argBinanceTrade args || argBinanceLive args || argServe args)
        )
    ensure "--dry-run requires --binance-trade" (not (argDryRun args) || argBinanceTrade args)
    ensure
        "--binance-trade requires --symbol/--binance-symbol (or --dex-base-token/--dex-quote-token for DEX platforms)"
        (not (argBinanceTrade args) || present (argBinanceSymbol args) || (isDex && hasDexTokens))
    ensure "--trade-method-min-trades must be >= 1" (argTradeMethodMinTrades args >= 1)
    ensure "--trade-method-min-total-return must be finite" (isFiniteNumber (argTradeMethodMinTotalReturn args))
    ensure "--signal-exit-confirm-bars must be >= 1" (argSignalExitConfirmBars args >= 1)

    case argBinanceApiKey args of
        Nothing -> pure ()
        Just v -> ensure "--binance-api-key cannot be empty" (not (null (trim v)))
    case argBinanceApiSecret args of
        Nothing -> pure ()
        Just v -> ensure "--binance-api-secret cannot be empty" (not (null (trim v)))
    case argCoinbaseApiKey args of
        Nothing -> pure ()
        Just v -> ensure "--coinbase-api-key cannot be empty" (not (null (trim v)))
    case argCoinbaseApiSecret args of
        Nothing -> pure ()
        Just v -> ensure "--coinbase-api-secret cannot be empty" (not (null (trim v)))
    case argCoinbaseApiPassphrase args of
        Nothing -> pure ()
        Just v -> ensure "--coinbase-api-passphrase cannot be empty" (not (null (trim v)))

    case argHighCol args of
        Nothing -> pure ()
        Just "" -> Left "--high-column cannot be empty"
        Just _ -> pure ()
    case argLowCol args of
        Nothing -> pure ()
        Just "" -> Left "--low-column cannot be empty"
        Just _ -> pure ()
    case argBacktestFrom args of
        Nothing -> pure ()
        Just "" -> Left "--from cannot be empty"
        Just _ -> pure ()
    case argBacktestTo args of
        Nothing -> pure ()
        Just "" -> Left "--to cannot be empty"
        Just _ -> pure ()
    case (argHighCol args, argLowCol args) of
        (Nothing, Nothing) -> pure ()
        (Just _, Just _) ->
            ensure "--high-column/--low-column require --data" (isJust (argData args))
        _ -> Left "Provide both --high-column and --low-column (or omit both)."

    let intervalStr = argInterval args
    ensure "--interval is required" (not (null intervalStr))
    case parseIntervalSeconds intervalStr of
        Nothing -> Left ("Invalid interval: " ++ show intervalStr ++ " (expected like 5m, 1h, 1d)")
        Just sec -> ensure "--interval must be > 0" (sec > 0)

    case argBinanceSymbol args of
        Nothing -> pure ()
        Just _ ->
            ensure
                ("--interval must be supported for " ++ platformCode (argPlatform args) ++ ": " ++ platformIntervalsCsv (argPlatform args))
                (isPlatformInterval (argPlatform args) intervalStr)

    let barsRaw = argBars args
        barsCsv = resolveBarsForCsv args
        barsPlatform = resolveBarsForPlatform args
    ensure
        "--bars must be auto, 0 (all CSV), or >= 2"
        ( case barsRaw of
            Nothing -> True
            Just n -> n == 0 || n >= 2
        )
    ensure "--bars cannot be 1" (barsRaw /= Just 1)
    case argBinanceSymbol args of
        Nothing -> pure ()
        Just _ ->
            if argPlatform args == PlatformBinance
                then ensure "--bars must be between 2 and 1000 for Binance data" (barsPlatform >= 2 && barsPlatform <= 1000)
                else ensure "--bars must be >= 2 for exchange data" (barsPlatform >= 2)

    _ <-
        case argLookbackBars args of
            Just n -> do
                ensure "--lookback-bars must be >= 2" (n >= 2)
                pure n
            Nothing ->
                case lookbackBarsFrom intervalStr (argLookbackWindow args) of
                    Left e -> Left e
                    Right n -> do
                        ensure
                            ("Lookback window too small: " ++ show (argLookbackWindow args) ++ " at interval " ++ show intervalStr ++ " yields " ++ show n ++ " bars; need at least 2 bars.")
                            (n >= 2)
                        pure n

    let hasDataSource = present (argData args) || present (argBinanceSymbol args)
        barsForLookback = lookbackBarsForValidation args
        requiredBarsCount = requiredBarsForLookback args
        requiredBarsLabel = requiredBarsForLookbackLabel args
    when (hasDataSource && barsForLookback > 0) $
        ensure
            ( "--bars must be >= "
                ++ show requiredBarsCount
                ++ " (need at least "
                ++ show requiredBarsCount
                ++ " bars for "
                ++ requiredBarsLabel
                ++ ")"
            )
            (barsForLookback >= requiredBarsCount)

    let finiteRequired =
            [ ("--lr", argLr args)
            , ("--lstm-adam-beta1", argLstmAdamBeta1 args)
            , ("--lstm-adam-beta2", argLstmAdamBeta2 args)
            , ("--lstm-adam-eps", argLstmAdamEps args)
            , ("--val-ratio", argValRatio args)
            , ("--backtest-ratio", argBacktestRatio args)
            , ("--initial-balance", argInitialBalance args)
            , ("--tune-ratio", argTuneRatio args)
            , ("--tune-penalty-max-drawdown", argTunePenaltyMaxDrawdown args)
            , ("--tune-penalty-turnover", argTunePenaltyTurnover args)
            , ("--roi-score-expectancy-weight", argRoiScoreExpectancyWeight args)
            , ("--roi-score-payback-cap", argRoiScorePaybackCap args)
            , ("--roi-score-min-exposure", argRoiScoreMinExposure args)
            , ("--roi-score-zero-round-trip-penalty", argRoiScoreZeroRoundTripPenalty args)
            , ("--roi-score-low-round-trip-penalty", argRoiScoreLowRoundTripPenalty args)
            , ("--roi-score-zero-activity-penalty", argRoiScoreZeroActivityPenalty args)
            , ("--roi-score-low-activity-penalty", argRoiScoreLowActivityPenalty args)
            , ("--roi-score-zero-exposure-penalty", argRoiScoreZeroExposurePenalty args)
            , ("--roi-score-low-exposure-penalty", argRoiScoreLowExposurePenalty args)
            , ("--roi-score-low-exposure-gap-penalty", argRoiScoreLowExposureGapPenalty args)
            , ("--kalman-dt", argKalmanDt args)
            , ("--kalman-process-var", argKalmanProcessVar args)
            , ("--kalman-measurement-var", argKalmanMeasurementVar args)
            , ("--kalman-physics-backtest-ratio", argKalmanPhysicsBacktestRatio args)
            , ("--kalman-physics-volume-ewma-alpha", argKalmanPhysicsVolumeEwmaAlpha args)
            , ("--kalman-physics-volume-signal-clamp", argKalmanPhysicsVolumeSignalClamp args)
            , ("--kalman-physics-close-bias-scale", argKalmanPhysicsCloseBiasScale args)
            , ("--kalman-physics-candidate-validation-ratio", argKalmanPhysicsCandidateValidationRatio args)
            , ("--kalman-physics-small-sample-validation-ratio", argKalmanPhysicsSmallSampleValidationRatio args)
            , ("--kalman-physics-candidate-learning-rate", argKalmanPhysicsCandidateLearningRate args)
            , ("--sensor-variance-ewma-alpha", argSensorVarianceEwmaAlpha args)
            , ("--kalman-sensor-correlation-inflation", argKalmanSensorCorrelationInflation args)
            , ("--kalman-innovation-inflation-threshold", argKalmanInnovationInflationThreshold args)
            , ("--kalman-innovation-inflation-max", argKalmanInnovationInflationMax args)
            , ("--open-threshold/--threshold", argOpenThreshold args)
            , ("--close-threshold", argCloseThreshold args)
            , ("--fee", argFee args)
            , ("--slippage", argSlippage args)
            , ("--spread", argSpread args)
            , ("--fee-fixed", argFeeFixed args)
            , ("--fee-min", argFeeMin args)
            , ("--slippage-vol-mult", argSlippageVolMult args)
            , ("--slippage-impact", argSlippageImpact args)
            , ("--slippage-impact-power", argSlippageImpactPower args)
            , ("--spread-vol-mult", argSpreadVolMult args)
            , ("--cost-calibration-shrinkage-obs", argCostCalibrationShrinkageObs args)
            , ("--cost-calibration-floor-factor", argCostCalibrationFloorFactor args)
            , ("--cost-calibration-max-per-side", argCostCalibrationMaxPerSide args)
            , ("--cost-calibration-outlier-bound", argCostCalibrationOutlierBound args)
            , ("--stop-loss-vol-mult", argStopLossVolMult args)
            , ("--take-profit-vol-mult", argTakeProfitVolMult args)
            , ("--trailing-stop-vol-mult", argTrailingStopVolMult args)
            , ("--take-profit-partial", argTakeProfitPartial args)
            , ("--min-edge", argMinEdge args)
            , ("--min-signal-to-noise", argMinSignalToNoise args)
            , ("--snr-size-weight", argSnrSizeWeight args)
            , ("--adaptive-edge-buffer-max", argAdaptiveEdgeBufferMax args)
            , ("--adaptive-min-signal-to-noise-max", argAdaptiveMinSignalToNoiseMax args)
            , ("--adaptive-kalman-z-min-max", argAdaptiveKalmanZMinMax args)
            , ("--adaptive-win-rate-slack", argAdaptiveWinRateSlack args)
            , ("--adaptive-profit-factor-slack", argAdaptiveProfitFactorSlack args)
            , ("--meta-label-min-edge", argMetaLabelMinEdge args)
            , ("--meta-label-min-confidence", argMetaLabelMinConfidence args)
            , ("--regime-bank-hysteresis", argRegimeBankHysteresis args)
            , ("--regime-trend-open-mult", argRegimeTrendOpenMult args)
            , ("--regime-mr-open-mult", argRegimeMrOpenMult args)
            , ("--regime-high-vol-open-mult", argRegimeHighVolOpenMult args)
            , ("--regime-trend-size-mult", argRegimeTrendSizeMult args)
            , ("--regime-mr-size-mult", argRegimeMrSizeMult args)
            , ("--regime-high-vol-size-mult", argRegimeHighVolSizeMult args)
            , ("--regime-adx-weight", argRegimeAdxWeight args)
            , ("--regime-trend-threshold", argRegimeTrendThreshold args)
            , ("--regime-range-threshold", argRegimeRangeThreshold args)
            , ("--regime-trend-adx-floor", argRegimeTrendAdxFloor args)
            , ("--regime-trend-adx-span", argRegimeTrendAdxSpan args)
            , ("--regime-trend-aroon-floor", argRegimeTrendAroonFloor args)
            , ("--regime-trend-aroon-span", argRegimeTrendAroonSpan args)
            , ("--regime-trend-slope-floor", argRegimeTrendSlopeFloor args)
            , ("--regime-trend-slope-span", argRegimeTrendSlopeSpan args)
            , ("--regime-trend-aroon-weight", argRegimeTrendAroonWeight args)
            , ("--regime-range-adx-ceiling", argRegimeRangeAdxCeiling args)
            , ("--regime-range-adx-span", argRegimeRangeAdxSpan args)
            , ("--regime-range-width-ceiling", argRegimeRangeWidthCeiling args)
            , ("--regime-range-width-span", argRegimeRangeWidthSpan args)
            , ("--regime-range-adx-weight", argRegimeRangeAdxWeight args)
            , ("--ta-entry-open-threshold", argTaEntryOpenThreshold args)
            , ("--ta-trend-adx-threshold", argTaTrendAdxThreshold args)
            , ("--ta-trend-stop-atr-mult", argTaTrendStopAtrMult args)
            , ("--ta-trend-tp-atr-mult", argTaTrendTakeProfitAtrMult args)
            , ("--ta-reversion-rsi-lower", argTaReversionRsiLower args)
            , ("--ta-reversion-rsi-upper", argTaReversionRsiUpper args)
            , ("--ta-reversion-stoch-lower", argTaReversionStochasticLower args)
            , ("--ta-reversion-stoch-upper", argTaReversionStochasticUpper args)
            , ("--ta-reversion-envelope-lower-mult", argTaReversionEnvelopeLowerMult args)
            , ("--ta-reversion-envelope-upper-mult", argTaReversionEnvelopeUpperMult args)
            , ("--ta-reversion-stop-atr-mult", argTaReversionStopAtrMult args)
            , ("--ta-breakout-mfi-threshold", argTaBreakoutMfiThreshold args)
            , ("--ta-breakout-stop-atr-mult", argTaBreakoutStopAtrMult args)
            , ("--ta-breakout-tp-atr-mult", argTaBreakoutTakeProfitAtrMult args)
            , ("--ta-sma-cross-stop-atr-mult", argTaSmaCrossStopAtrMult args)
            , ("--ta-sma-cross-tp-atr-mult", argTaSmaCrossTakeProfitAtrMult args)
            , ("--ta-regime-switch-adx-threshold", argTaRegimeSwitchAdxThreshold args)
            , ("--ta-regime-switch-bb-width-threshold", argTaRegimeSwitchBollingerBandwidthThreshold args)
            , ("--ta-best-min-confidence", argTaBestCandidateMinConfidence args)
            , ("--ta-trend-confidence-adx-offset", argTaTrendConfidenceAdxOffset args)
            , ("--ta-trend-confidence-adx-scale", argTaTrendConfidenceAdxScale args)
            , ("--ta-trend-confidence-ma-spread-mult", argTaTrendConfidenceMaSpreadMult args)
            , ("--ta-trend-confidence-aroon-gap-mult", argTaTrendConfidenceAroonGapMult args)
            , ("--ta-reversion-confidence-roc-mult", argTaReversionConfidenceRocMult args)
            , ("--ta-breakout-flow-disagreement-confidence", argTaBreakoutFlowDisagreementConfidence args)
            , ("--ta-breakout-confidence-distance-mult", argTaBreakoutConfidenceDistanceMult args)
            , ("--ta-sma-cross-confidence-spread-mult", argTaSmaCrossConfidenceSpreadMult args)
            , ("--signal-entry-edge-headroom-mult", argSignalEntryEdgeHeadroomMult args)
            , ("--signal-entry-edge-spike-mult", argSignalEntryEdgeSpikeMult args)
            , ("--signal-entry-edge-spike-cap", argSignalEntryEdgeSpikeCap args)
            , ("--signal-trend-slack-mult", argSignalTrendSlackMult args)
            , ("--signal-trend-slack-cap", argSignalTrendSlackCap args)
            , ("--signal-directionality-chop-efficiency-max", argSignalDirectionalityChopEfficiencyMax args)
            , ("--signal-directionality-mr-efficiency-max", argSignalDirectionalityMrEfficiencyMax args)
            , ("--signal-directionality-weak-z-min", argSignalDirectionalityWeakZMin args)
            , ("--signal-predictor-tracking-floor", argSignalPredictorTrackingFloor args)
            , ("--cross-asset-min-beta", argCrossAssetMinBeta args)
            , ("--cross-asset-min-edge", argCrossAssetMinEdge args)
            , ("--pairs-stat-arb-z-entry", argPairsStatArbZEntry args)
            , ("--pairs-stat-arb-size-mult", argPairsStatArbSizeMult args)
            , ("--threshold-factor-alpha", argThresholdFactorAlpha args)
            , ("--threshold-factor-min", argThresholdFactorMin args)
            , ("--threshold-factor-max", argThresholdFactorMax args)
            , ("--threshold-factor-floor", argThresholdFactorFloor args)
            , ("--threshold-factor-edge-kal-weight", argThresholdFactorEdgeKalWeight args)
            , ("--threshold-factor-edge-lstm-weight", argThresholdFactorEdgeLstmWeight args)
            , ("--threshold-factor-kalman-z-weight", argThresholdFactorKalmanZWeight args)
            , ("--threshold-factor-high-vol-weight", argThresholdFactorHighVolWeight args)
            , ("--threshold-factor-conformal-weight", argThresholdFactorConformalWeight args)
            , ("--threshold-factor-quantile-weight", argThresholdFactorQuantileWeight args)
            , ("--threshold-factor-lstm-conf-weight", argThresholdFactorLstmConfWeight args)
            , ("--threshold-factor-lstm-health-weight", argThresholdFactorLstmHealthWeight args)
            , ("--edge-buffer", argEdgeBuffer args)
            , ("--max-position-size", argMaxPositionSize args)
            , ("--adoption-max-position-size-cap", argAdoptionMaxPositionSizeCap args)
            , ("--adoption-min-edge-floor", argAdoptionMinEdgeFloor args)
            , ("--adoption-min-wf-sharpe-mean", argAdoptionMinWalkForwardSharpeMean args)
            , ("--adoption-max-wf-sharpe-std", argAdoptionMaxWalkForwardSharpeStd args)
            , ("--vol-floor", argVolFloor args)
            , ("--vol-scale-max", argVolScaleMax args)
            , ("--rebalance-threshold", argRebalanceThreshold args)
            , ("--rebalance-cost-mult", argRebalanceCostMult args)
            , ("--funding-rate", argFundingRate args)
            , ("--funding-oi-size-mult", argFundingOiSizeMult args)
            , ("--predictor-gbdt-learning-rate", argPredictorGbdtLearningRate args)
            , ("--predictor-calibration-ratio", argPredictorCalibrationRatio args)
            , ("--predictor-conformal-alpha", argPredictorConformalAlpha args)
            , ("--predictor-tcn-ridge-lambda", argPredictorTcnRidgeLambda args)
            , ("--predictor-quantile-learning-rate", argPredictorQuantileLearningRate args)
            , ("--predictor-quantile-l2", argPredictorQuantileL2 args)
            , ("--predictor-transformer-temperature", argPredictorTransformerTemperature args)
            , ("--blend-weight", argBlendWeight args)
            , ("--blend-softmax-scale", argBlendSoftmaxScale args)
            , ("--blend-net-softmax-scale", argBlendNetSoftmaxScale args)
            , ("--blend-edge-power", argBlendEdgePower args)
            , ("--blend-smooth-alpha", argBlendSmoothAlpha args)
            , ("--blend-hedge-eta", argBlendHedgeEta args)
            , ("--blend-hedge-max-error", argBlendHedgeMaxError args)
            , ("--blend-divergence-k", argBlendDivergenceK args)
            , ("--blend-regime-high-vol-cutoff", argBlendRegimeHighVolCutoff args)
            , ("--blend-regime-kalman-z-cutoff", argBlendRegimeKalmanZCutoff args)
            , ("--blend-bandit-explore-scale", argBlendBanditExploreScale args)
            , ("--blend-fractal-return-clamp", argBlendFractalReturnClamp args)
            , ("--blend-fractal-aligned-gain", argBlendFractalAlignedGain args)
            , ("--blend-fractal-conflict-gain", argBlendFractalConflictGain args)
            , ("--blend-coherence-conflict-floor", argBlendCoherenceConflictFloor args)
            , ("--blend-coherence-conflict-scale", argBlendCoherenceConflictScale args)
            , ("--blend-coherence-boost-threshold", argBlendCoherenceBoostThreshold args)
            , ("--blend-coherence-boost-gain", argBlendCoherenceBoostGain args)
            , ("--blend-coherence-boost-span", argBlendCoherenceBoostSpan args)
            , ("--blend-anchor-conflict-base", argBlendAnchorConflictBase args)
            , ("--blend-anchor-conflict-scale", argBlendAnchorConflictScale args)
            , ("--blend-anchor-aligned-scale", argBlendAnchorAlignedScale args)
            , ("--blend-tension-conflict-shrink", argBlendTensionConflictShrink args)
            , ("--blend-tension-neutral-shrink", argBlendTensionNeutralShrink args)
            , ("--blend-entropy-conflict-floor", argBlendEntropyConflictFloor args)
            , ("--blend-entropy-conflict-scale", argBlendEntropyConflictScale args)
            , ("--blend-entropy-aligned-base", argBlendEntropyAlignedBase args)
            , ("--blend-entropy-aligned-entropy-scale", argBlendEntropyAlignedEntropyScale args)
            , ("--blend-phase-cancel-return-clamp", argBlendPhaseCancelReturnClamp args)
            , ("--blend-phase-cancel-conflict-floor", argBlendPhaseCancelConflictFloor args)
            , ("--blend-phase-cancel-conflict-scale", argBlendPhaseCancelConflictScale args)
            , ("--blend-phase-cancel-alignment-scale", argBlendPhaseCancelAlignmentScale args)
            , ("--router-regime-min-fraction", argRouterRegimeMinFraction args)
            , ("--router-min-score", argRouterMinScore args)
            , ("--router-score-pnl-weight", argRouterScorePnlWeight args)
            , ("--tri-layer-fast-mult", argTriLayerFastMult args)
            , ("--tri-layer-slow-mult", argTriLayerSlowMult args)
            , ("--tri-layer-cloud-padding", argTriLayerCloudPadding args)
            , ("--tri-layer-cloud-slope", argTriLayerCloudSlope args)
            , ("--tri-layer-cloud-width", argTriLayerCloudWidth args)
            , ("--tri-layer-price-action-body", argTriLayerPriceActionBody args)
            , ("--tri-layer-price-action-body-open-threshold-mult", argTriLayerPriceActionBodyOpenThresholdMult args)
            , ("--tri-layer-price-action-wick-ratio", argTriLayerPriceActionWickRatio args)
            , ("--tri-layer-price-action-opposite-wick-max", argTriLayerPriceActionOppositeWickMax args)
            , ("--tri-layer-price-action-body-tolerance", argTriLayerPriceActionBodyTolerance args)
            , ("--kalman-band-std-mult", argKalmanBandStdMult args)
            , ("--execution-maker-offset-bps", argExecutionMakerOffsetBps args)
            , ("--execution-maker-timeout-sec", argExecutionMakerTimeoutSec args)
            , ("--protection-min-confidence", argProtectionMinConfidence args)
            , ("--capital-preservation-max-drawdown", argCapitalPreservationMaxDrawdown args)
            , ("--capital-preservation-max-rolling-loss", argCapitalPreservationMaxRollingLoss args)
            , ("--capital-preservation-min-sharpe", argCapitalPreservationMinSharpe args)
            , ("--lstm-confidence-soft", argLstmConfidenceSoft args)
            , ("--lstm-confidence-hard", argLstmConfidenceHard args)
            , ("--rsi-lower", argRsiLower args)
            , ("--rsi-upper", argRsiUpper args)
            , ("--min-position-size", argMinPositionSize args)
            , ("--kelly-lite-fraction", argKellyLiteFraction args)
            , ("--kelly-lite-floor", argKellyLiteFloor args)
            , ("--kelly-lite-cap", argKellyLiteCap args)
            , ("--prediction-market-herd-min-probability", argPredictionMarketHerdMinProbability args)
            , ("--prediction-market-herd-max-boost", argPredictionMarketHerdMaxBoost args)
            , ("--prediction-market-herd-min-volume", argPredictionMarketHerdMinVolume args)
            , ("--prediction-market-herd-fresh-ttl-sec", argPredictionMarketHerdFreshTtlSec args)
            , ("--prediction-market-herd-stale-ttl-sec", argPredictionMarketHerdStaleTtlSec args)
            , ("--prediction-market-herd-score-base", argPredictionMarketHerdScoreBase args)
            , ("--prediction-market-herd-interval-match-bonus", argPredictionMarketHerdIntervalMatchBonus args)
            , ("--prediction-market-herd-time-decay-bonus", argPredictionMarketHerdTimeDecayBonus args)
            , ("--prediction-market-herd-past-end-penalty", argPredictionMarketHerdPastEndPenalty args)
            , ("--prediction-market-herd-volume-score-weight", argPredictionMarketHerdVolumeScoreWeight args)
            , ("--kalman-z-min", argKalmanZMin args)
            , ("--kalman-z-max", argKalmanZMax args)
            , ("--kalman-min-std-floor", argKalmanMinStdFloor args)
            , ("--tune-stress-vol-mult", argTuneStressVolMult args)
            , ("--tune-stress-shock", argTuneStressShock args)
            , ("--tune-stress-weight", argTuneStressWeight args)
            ]
        finiteOptional =
            [ ("--order-quote", argOrderQuote args)
            , ("--order-quantity", argOrderQuantity args)
            , ("--order-quote-fraction", argOrderQuoteFraction args)
            , ("--max-order-quote", argMaxOrderQuote args)
            , ("--grad-clip", argGradClip args)
            , ("--stop-loss", argStopLoss args)
            , ("--take-profit", argTakeProfit args)
            , ("--trailing-stop", argTrailingStop args)
            , ("--max-drawdown", argMaxDrawdown args)
            , ("--max-daily-loss", argMaxDailyLoss args)
            , ("--max-weekly-loss", argMaxWeeklyLoss args)
            , ("--risk-per-trade", argRiskPerTrade args)
            , ("--min-expectancy", argMinExpectancy args)
            , ("--perf-min-win-rate", argPerfMinWinRate args)
            , ("--perf-min-profit-factor", argPerfMinProfitFactor args)
            , ("--max-gross-exposure", argMaxGrossExposure args)
            , ("--max-net-exposure", argMaxNetExposure args)
            , ("--max-exposure-per-base", argMaxExposurePerBase args)
            , ("--vol-target", argVolTarget args)
            , ("--vol-ewma-alpha", argVolEwmaAlpha args)
            , ("--max-volatility", argMaxVolatility args)
            , ("--vol-conf-volatility-evidence-max", argVolConfVolatilityEvidenceMax args)
            , ("--vol-conf-low-vol-threshold", argVolConfLowVolThreshold args)
            , ("--vol-conf-high-vol-threshold", argVolConfHighVolThreshold args)
            , ("--vol-conf-weak-confidence-threshold", argVolConfWeakConfidenceThreshold args)
            , ("--vol-conf-strong-confidence-threshold", argVolConfStrongConfidenceThreshold args)
            , ("--vol-conf-low-medium-size", argVolConfLowMediumSizeMult args)
            , ("--vol-conf-low-strong-size", argVolConfLowStrongSizeMult args)
            , ("--vol-conf-medium-medium-size", argVolConfMediumMediumSizeMult args)
            , ("--vol-conf-medium-strong-size", argVolConfMediumStrongSizeMult args)
            , ("--vol-conf-high-strong-size", argVolConfHighStrongSizeMult args)
            , ("--funding-oi-funding-cap", argFundingOiFundingCap args)
            , ("--funding-oi-vol-cap", argFundingOiVolCap args)
            , ("--periods-per-year", argPeriodsPerYear args)
            , ("--max-high-vol-prob", argMaxHighVolProb args)
            , ("--max-conformal-width", argMaxConformalWidth args)
            , ("--max-quantile-width", argMaxQuantileWidth args)
            ]
    forM_ finiteRequired (uncurry ensureFinite)
    forM_ finiteOptional (uncurry ensureMaybeFinite)

    ensure "--hidden-size must be >= 1" (argHiddenSize args >= 1)
    ensure "--epochs must be >= 0" (argEpochs args >= 0)
    ensure "--lr must be > 0" (argLr args > 0)
    ensure "--lstm-adam-beta1 must be >= 0 and < 1" (argLstmAdamBeta1 args >= 0 && argLstmAdamBeta1 args < 1)
    ensure "--lstm-adam-beta2 must be >= 0 and < 1" (argLstmAdamBeta2 args >= 0 && argLstmAdamBeta2 args < 1)
    ensure "--lstm-adam-eps must be > 0" (argLstmAdamEps args > 0)
    ensure "--val-ratio must be >= 0 and < 1" (argValRatio args >= 0 && argValRatio args < 1)
    ensure "--backtest-ratio must be between 0 and 1" (argBacktestRatio args > 0 && argBacktestRatio args < 1)
    let parseWindowBound flag raw =
            case parseTimestampMs raw of
                Just t -> Right t
                Nothing ->
                    Left
                        ( flag
                            ++ " must be epoch seconds/ms or ISO-8601 (e.g. 1704067200, 1704067200000, 2025-01-01, 2025-01-01T00:00:00Z)"
                        )
    backtestFromMs <- traverse (parseWindowBound "--from") (argBacktestFrom args)
    backtestToMs <- traverse (parseWindowBound "--to") (argBacktestTo args)
    case (backtestFromMs, backtestToMs) of
        (Just fromMs, Just toMs) -> ensure "--from must be <= --to" (fromMs <= toMs)
        _ -> pure ()
    ensure "--initial-balance must be > 0" (argInitialBalance args > 0)
    ensure "--tune-ratio must be >= 0 and < 1" (argTuneRatio args >= 0 && argTuneRatio args < 1)
    ensure "--tune-penalty-max-drawdown must be >= 0" (argTunePenaltyMaxDrawdown args >= 0)
    ensure "--tune-penalty-turnover must be >= 0" (argTunePenaltyTurnover args >= 0)
    ensure "--tune-max-threshold-candidates must be >= 0" (argTuneMaxThresholdCandidates args >= 0)
    ensure "--roi-score-expectancy-weight must be >= 0" (argRoiScoreExpectancyWeight args >= 0)
    ensure "--roi-score-payback-cap must be >= 0" (argRoiScorePaybackCap args >= 0)
    ensure "--roi-score-min-activity must be >= 0" (argRoiScoreMinActivity args >= 0)
    ensure "--roi-score-min-exposure must be >= 0" (argRoiScoreMinExposure args >= 0)
    ensure "--roi-score-zero-round-trip-penalty must be >= 0" (argRoiScoreZeroRoundTripPenalty args >= 0)
    ensure "--roi-score-low-round-trip-penalty must be >= 0" (argRoiScoreLowRoundTripPenalty args >= 0)
    ensure "--roi-score-zero-activity-penalty must be >= 0" (argRoiScoreZeroActivityPenalty args >= 0)
    ensure "--roi-score-low-activity-penalty must be >= 0" (argRoiScoreLowActivityPenalty args >= 0)
    ensure "--roi-score-zero-exposure-penalty must be >= 0" (argRoiScoreZeroExposurePenalty args >= 0)
    ensure "--roi-score-low-exposure-penalty must be >= 0" (argRoiScoreLowExposurePenalty args >= 0)
    ensure "--roi-score-low-exposure-gap-penalty must be >= 0" (argRoiScoreLowExposureGapPenalty args >= 0)
    ensure "--walk-forward-folds must be >= 1" (argWalkForwardFolds args >= 1)
    ensure "--walk-forward-embargo-bars must be >= 0" (argWalkForwardEmbargoBars args >= 0)
    ensure "--patience must be >= 0" (argPatience args >= 0)
    case argGradClip args of
        Nothing -> pure ()
        Just g -> ensure "--grad-clip must be > 0" (g > 0)
    ensure "--kalman-dt must be > 0" (argKalmanDt args > 0)
    ensure "--kalman-process-var must be > 0" (argKalmanProcessVar args > 0)
    ensure "--kalman-measurement-var must be > 0" (argKalmanMeasurementVar args > 0)
    ensure "--kalman-physics-bars must be >= 4" (argKalmanPhysicsBars args >= 4)
    ensure "--kalman-physics-backtest-ratio must be between 0 and 1" (argKalmanPhysicsBacktestRatio args > 0 && argKalmanPhysicsBacktestRatio args < 1)
    ensure "--kalman-physics-volume-ewma-alpha must be between 0 and 1" (argKalmanPhysicsVolumeEwmaAlpha args >= 0 && argKalmanPhysicsVolumeEwmaAlpha args <= 1)
    ensure "--kalman-physics-volume-signal-clamp must be >= 0" (argKalmanPhysicsVolumeSignalClamp args >= 0)
    ensure "--kalman-physics-candidate-validation-ratio must be >= 0 and < 1" (argKalmanPhysicsCandidateValidationRatio args >= 0 && argKalmanPhysicsCandidateValidationRatio args < 1)
    ensure "--kalman-physics-small-sample-validation-ratio must be >= 0 and < 1" (argKalmanPhysicsSmallSampleValidationRatio args >= 0 && argKalmanPhysicsSmallSampleValidationRatio args < 1)
    ensure "--kalman-physics-candidate-trees must be >= 0" (argKalmanPhysicsCandidateTrees args >= 0)
    ensure "--kalman-physics-candidate-learning-rate must be >= 0" (argKalmanPhysicsCandidateLearningRate args >= 0)
    ensure "--sensor-variance-ewma-alpha must be between 0 and 1" (argSensorVarianceEwmaAlpha args >= 0 && argSensorVarianceEwmaAlpha args <= 1)
    ensure "--kalman-sensor-correlation-inflation must be between 0 and 1" (argKalmanSensorCorrelationInflation args >= 0 && argKalmanSensorCorrelationInflation args <= 1)
    ensure "--kalman-innovation-inflation-threshold must be >= 0" (argKalmanInnovationInflationThreshold args >= 0)
    ensure "--kalman-innovation-inflation-max must be >= 1" (argKalmanInnovationInflationMax args >= 1)
    ensure "--predictor-gbdt-trees must be >= 1" (argPredictorGbdtTrees args >= 1)
    ensure "--predictor-gbdt-learning-rate must be > 0" (argPredictorGbdtLearningRate args > 0)
    ensure "--predictor-calibration-ratio must be between 0 and 0.95" (argPredictorCalibrationRatio args >= 0 && argPredictorCalibrationRatio args <= 0.95)
    ensure "--predictor-conformal-alpha must be > 0 and < 1" (argPredictorConformalAlpha args > 0 && argPredictorConformalAlpha args < 1)
    ensure "--predictor-tcn-ridge-lambda must be >= 0" (argPredictorTcnRidgeLambda args >= 0)
    ensure "--predictor-quantile-epochs must be >= 0" (argPredictorQuantileEpochs args >= 0)
    ensure "--predictor-quantile-learning-rate must be > 0" (argPredictorQuantileLearningRate args > 0)
    ensure "--predictor-quantile-l2 must be >= 0" (argPredictorQuantileL2 args >= 0)
    ensure "--predictor-knn-max-examples must be >= 1" (argPredictorKnnMaxExamples args >= 1)
    ensure "--predictor-knn-k must be >= 1" (argPredictorKnnK args >= 1)
    ensure "--predictor-decision-tree-max-depth must be >= 1" (argPredictorDecisionTreeMaxDepth args >= 1)
    ensure "--predictor-decision-tree-min-leaf-size must be >= 1" (argPredictorDecisionTreeMinLeafSize args >= 1)
    ensure "--predictor-transformer-temperature must be > 0" (argPredictorTransformerTemperature args > 0)
    ensure "--predictor-transformer-max-examples must be >= 1" (argPredictorTransformerMaxExamples args >= 1)
    ensure "--predictor-hmm-iterations must be >= 0" (argPredictorHmmIterations args >= 0)
    ensure "--kalman-market-top-n must be >= 0" (argKalmanMarketTopN args >= 0)
    ensure "--open-threshold/--threshold must be >= 0" (argOpenThreshold args >= 0)
    ensure "--open-threshold/--threshold must be <= 1" (argOpenThreshold args <= 1)
    ensure "--close-threshold must be >= 0" (argCloseThreshold args >= 0)
    ensure "--router-lookback must be >= 2" (argRouterLookback args >= 2)
    ensure "--router-regime-min-bars must be >= 0" (argRouterRegimeMinBars args >= 0)
    ensure "--router-regime-min-fraction must be between 0 and 1" (argRouterRegimeMinFraction args >= 0 && argRouterRegimeMinFraction args <= 1)
    ensure "--router-min-score must be between 0 and 1" (argRouterMinScore args >= 0 && argRouterMinScore args <= 1)
    ensure "--router-score-pnl-weight must be between 0 and 1" (argRouterScorePnlWeight args >= 0 && argRouterScorePnlWeight args <= 1)
    ensure "--blend-softmax-scale must be > 0" (argBlendSoftmaxScale args > 0)
    ensure "--blend-net-softmax-scale must be > 0" (argBlendNetSoftmaxScale args > 0)
    ensure "--blend-edge-power must be > 0" (argBlendEdgePower args > 0)
    ensure "--blend-smooth-alpha must be between 0 and 1" (argBlendSmoothAlpha args >= 0 && argBlendSmoothAlpha args <= 1)
    ensure "--blend-hedge-eta must be >= 0" (argBlendHedgeEta args >= 0)
    ensure "--blend-hedge-max-error must be > 0" (argBlendHedgeMaxError args > 0)
    ensure "--blend-divergence-k must be > 0" (argBlendDivergenceK args > 0)
    ensure "--blend-regime-high-vol-cutoff must be between 0 and 1" (argBlendRegimeHighVolCutoff args >= 0 && argBlendRegimeHighVolCutoff args <= 1)
    ensure "--blend-regime-kalman-z-cutoff must be >= 0" (argBlendRegimeKalmanZCutoff args >= 0)
    ensure "--blend-bandit-explore-scale must be >= 0" (argBlendBanditExploreScale args >= 0)
    ensure "--blend-fractal-return-clamp must be > 0" (argBlendFractalReturnClamp args > 0)
    ensure "--blend-fractal-aligned-gain must be >= 0" (argBlendFractalAlignedGain args >= 0)
    ensure "--blend-fractal-conflict-gain must be >= 0" (argBlendFractalConflictGain args >= 0)
    ensure "--blend-coherence-conflict-floor must be >= 0" (argBlendCoherenceConflictFloor args >= 0)
    ensure "--blend-coherence-conflict-scale must be >= 0" (argBlendCoherenceConflictScale args >= 0)
    ensure "--blend-coherence-boost-threshold must be between 0 and 1" (argBlendCoherenceBoostThreshold args >= 0 && argBlendCoherenceBoostThreshold args <= 1)
    ensure "--blend-coherence-boost-gain must be >= 0" (argBlendCoherenceBoostGain args >= 0)
    ensure "--blend-coherence-boost-span must be > 0" (argBlendCoherenceBoostSpan args > 0)
    ensure "--blend-anchor-conflict-base must be between 0 and 1" (argBlendAnchorConflictBase args >= 0 && argBlendAnchorConflictBase args <= 1)
    ensure "--blend-anchor-conflict-scale must be between 0 and 1" (argBlendAnchorConflictScale args >= 0 && argBlendAnchorConflictScale args <= 1)
    ensure "--blend-anchor-aligned-scale must be between 0 and 1" (argBlendAnchorAlignedScale args >= 0 && argBlendAnchorAlignedScale args <= 1)
    ensure "--blend-tension-conflict-shrink must be between 0 and 1" (argBlendTensionConflictShrink args >= 0 && argBlendTensionConflictShrink args <= 1)
    ensure "--blend-tension-neutral-shrink must be between 0 and 1" (argBlendTensionNeutralShrink args >= 0 && argBlendTensionNeutralShrink args <= 1)
    ensure "--blend-entropy-conflict-floor must be between 0 and 1" (argBlendEntropyConflictFloor args >= 0 && argBlendEntropyConflictFloor args <= 1)
    ensure "--blend-entropy-conflict-scale must be between 0 and 1" (argBlendEntropyConflictScale args >= 0 && argBlendEntropyConflictScale args <= 1)
    ensure "--blend-entropy-aligned-base must be between 0 and 1" (argBlendEntropyAlignedBase args >= 0 && argBlendEntropyAlignedBase args <= 1)
    ensure "--blend-entropy-aligned-entropy-scale must be between 0 and 1" (argBlendEntropyAlignedEntropyScale args >= 0 && argBlendEntropyAlignedEntropyScale args <= 1)
    ensure "--blend-phase-cancel-return-clamp must be > 0" (argBlendPhaseCancelReturnClamp args > 0)
    ensure "--blend-phase-cancel-conflict-floor must be >= 0" (argBlendPhaseCancelConflictFloor args >= 0)
    ensure "--blend-phase-cancel-conflict-scale must be >= 0" (argBlendPhaseCancelConflictScale args >= 0)
    ensure "--blend-phase-cancel-alignment-scale must be >= 0" (argBlendPhaseCancelAlignmentScale args >= 0)
    ensure "--method router/bandit_router cannot be used with --optimize-operations/--sweep-threshold" $
        not
            ( (argMethod args == MethodRouter || argMethod args == MethodBanditRouter)
                && (argOptimizeOperations args || argSweepThreshold args)
            )
    ensure "--method kalman_physics_error cannot be used with --optimize-operations/--sweep-threshold" $
        not
            ( argMethod args == MethodKalmanPhysicsError
                && (argOptimizeOperations args || argSweepThreshold args)
            )
    ensure "--method ta_trend/ta_reversion/ta_breakout/ta_best/ta_regime_switch cannot be used with --optimize-operations" $
        not (methodIsTechnicalAnalysis (argMethod args) && argOptimizeOperations args)
    ensure "--method online_nn cannot be used with --optimize-operations" $
        not (runtimeMethod (argMethod args) == MethodOnlineNeural && argOptimizeOperations args)
    ensure "--fee must be >= 0" (argFee args >= 0)
    ensure "--fee must be <= 0.05 (5%)" (argFee args <= 0.05)
    ensure "--slippage must be >= 0" (argSlippage args >= 0)
    ensure "--spread must be >= 0" (argSpread args >= 0)
    ensure "--fee-fixed must be >= 0" (argFeeFixed args >= 0)
    ensure "--fee-fixed must be <= 0.05 (5%)" (argFeeFixed args <= 0.05)
    ensure "--fee-min must be >= 0" (argFeeMin args >= 0)
    ensure "--slippage-vol-mult must be >= 0" (argSlippageVolMult args >= 0)
    ensure "--slippage-impact must be >= 0" (argSlippageImpact args >= 0)
    ensure "--slippage-impact-power must be >= 0" (argSlippageImpactPower args >= 0)
    ensure "--spread-vol-mult must be >= 0" (argSpreadVolMult args >= 0)
    ensure "--cost-calibration-min-observations must be >= 0" (argCostCalibrationMinObservations args >= 0)
    ensure "--cost-calibration-shrinkage-obs must be >= 0" (argCostCalibrationShrinkageObs args >= 0)
    ensure "--cost-calibration-window must be >= 1" (argCostCalibrationWindow args >= 1)
    ensure "--cost-calibration-floor-factor must be >= 0" (argCostCalibrationFloorFactor args >= 0)
    ensure "--cost-calibration-max-per-side must be > 0" (argCostCalibrationMaxPerSide args > 0)
    ensure "--cost-calibration-outlier-bound must be > 0" (argCostCalibrationOutlierBound args > 0)
    case argStopLoss args of
        Nothing -> pure ()
        Just v -> do
            ensure "--stop-loss must be > 0 and < 1" (v > 0 && v < 1)
            ensure "--stop-loss must be >= 0.0001 (0.01%)" (v >= 0.0001)
    case argTakeProfit args of
        Nothing -> pure ()
        Just v -> do
            ensure "--take-profit must be > 0 and < 1" (v > 0 && v < 1)
            ensure "--take-profit must be >= 0.0001 (0.01%)" (v >= 0.0001)
    case argTrailingStop args of
        Nothing -> pure ()
        Just v -> do
            ensure "--trailing-stop must be > 0 and < 1" (v > 0 && v < 1)
            ensure "--trailing-stop must be >= 0.0001 (0.01%)" (v >= 0.0001)
    ensure "--stop-loss-vol-mult must be >= 0" (argStopLossVolMult args >= 0)
    ensure "--take-profit-vol-mult must be >= 0" (argTakeProfitVolMult args >= 0)
    ensure "--trailing-stop-vol-mult must be >= 0" (argTrailingStopVolMult args >= 0)
    ensure "--take-profit-partial must be >= 0 and < 1" (argTakeProfitPartial args >= 0 && argTakeProfitPartial args < 1)
    ensure "--min-hold-bars must be >= 0" (argMinHoldBars args >= 0)
    ensure "--cooldown-bars must be >= 0" (argCooldownBars args >= 0)
    case argMaxHoldBars args of
        Nothing -> pure ()
        Just n -> ensure "--max-hold-bars must be >= 0" (n >= 0)
    case argMaxDrawdown args of
        Nothing -> pure ()
        Just v -> ensure "--max-drawdown must be > 0 and < 1" (v > 0 && v < 1)
    case argMaxDailyLoss args of
        Nothing -> pure ()
        Just v -> ensure "--max-daily-loss must be > 0 and < 1" (v > 0 && v < 1)
    case argMaxWeeklyLoss args of
        Nothing -> pure ()
        Just v -> ensure "--max-weekly-loss must be > 0 and < 1" (v > 0 && v < 1)
    case argRiskPerTrade args of
        Nothing -> pure ()
        Just v -> ensure "--risk-per-trade must be > 0 and < 1" (v > 0 && v < 1)
    case argRiskPerTrade args of
        Nothing -> pure ()
        Just _ ->
            let stopLossOn = maybe False (> 0) (argStopLoss args)
                stopLossVolOn = argStopLossVolMult args > 0
             in ensure "--risk-per-trade requires --stop-loss or --stop-loss-vol-mult" (stopLossOn || stopLossVolOn)
    case argMaxTradesPerDay args of
        Nothing -> pure ()
        Just n -> ensure "--max-trades-per-day must be >= 0" (n >= 0)
    ensure "--expectancy-lookback must be >= 0" (argExpectancyLookback args >= 0)
    case argMinExpectancy args of
        Nothing -> pure ()
        Just v ->
            ensure "--min-expectancy must be finite" (not (isNaN v || isInfinite v))
                >> ensure "--expectancy-lookback must be >= 1 when --min-expectancy is set" (argExpectancyLookback args >= 1)
    ensure "--perf-lookback must be >= 0" (argPerfLookback args >= 0)
    case argPerfMinWinRate args of
        Nothing -> pure ()
        Just v -> ensure "--perf-min-win-rate must be between 0 and 1" (v >= 0 && v <= 1)
    case argPerfMinProfitFactor args of
        Nothing -> pure ()
        Just v -> ensure "--perf-min-profit-factor must be >= 0" (v >= 0)
    ensure "--loss-streak-max must be >= 0" (argLossStreakMax args >= 0)
    ensure "--loss-streak-cooldown-bars must be >= 0" (argLossStreakCooldownBars args >= 0)
    case argMaxOpenPositions args of
        Nothing -> pure ()
        Just n -> ensure "--max-open-positions must be >= 0" (n >= 0)
    case argMaxOpenPerBase args of
        Nothing -> pure ()
        Just n -> ensure "--max-open-per-base must be >= 0" (n >= 0)
    case argMaxGrossExposure args of
        Nothing -> pure ()
        Just v -> ensure "--max-gross-exposure must be >= 0" (v >= 0)
    case argMaxNetExposure args of
        Nothing -> pure ()
        Just v -> ensure "--max-net-exposure must be >= 0" (v >= 0)
    case argMaxExposurePerBase args of
        Nothing -> pure ()
        Just v -> ensure "--max-exposure-per-base must be >= 0" (v >= 0)
    ensure "--min-edge must be >= 0" (argMinEdge args >= 0)
    ensure "--min-signal-to-noise must be >= 0" (argMinSignalToNoise args >= 0)
    ensure "--snr-size-weight must be between 0 and 1" (argSnrSizeWeight args >= 0 && argSnrSizeWeight args <= 1)
    ensure "--adaptive-edge-buffer-max must be >= 0" (argAdaptiveEdgeBufferMax args >= 0)
    ensure "--adaptive-min-signal-to-noise-max must be >= 0" (argAdaptiveMinSignalToNoiseMax args >= 0)
    ensure "--adaptive-kalman-z-min-max must be >= 0" (argAdaptiveKalmanZMinMax args >= 0)
    ensure "--adaptive-win-rate-slack must be >= 0" (argAdaptiveWinRateSlack args >= 0)
    ensure "--adaptive-profit-factor-slack must be >= 0" (argAdaptiveProfitFactorSlack args >= 0)
    ensure "--adaptive-trend-lookback-max must be >= 0" (argAdaptiveTrendLookbackMax args >= 0)
    ensure "--meta-label-min-edge must be >= 0" (argMetaLabelMinEdge args >= 0)
    ensure "--meta-label-min-confidence must be between 0 and 1" (argMetaLabelMinConfidence args >= 0 && argMetaLabelMinConfidence args <= 1)
    ensure "--regime-bank-hysteresis must be between 0 and 1" (argRegimeBankHysteresis args >= 0 && argRegimeBankHysteresis args <= 1)
    ensure "--regime-trend-open-mult must be >= 0" (argRegimeTrendOpenMult args >= 0)
    ensure "--regime-mr-open-mult must be >= 0" (argRegimeMrOpenMult args >= 0)
    ensure "--regime-high-vol-open-mult must be >= 0" (argRegimeHighVolOpenMult args >= 0)
    ensure "--regime-trend-size-mult must be >= 0" (argRegimeTrendSizeMult args >= 0)
    ensure "--regime-mr-size-mult must be >= 0" (argRegimeMrSizeMult args >= 0)
    ensure "--regime-high-vol-size-mult must be >= 0" (argRegimeHighVolSizeMult args >= 0)
    ensure "--regime-adx-weight must be between 0 and 1" (argRegimeAdxWeight args >= 0 && argRegimeAdxWeight args <= 1)
    ensure "--regime-trend-threshold must be between 0 and 1" (argRegimeTrendThreshold args >= 0 && argRegimeTrendThreshold args <= 1)
    ensure "--regime-range-threshold must be between 0 and 1" (argRegimeRangeThreshold args >= 0 && argRegimeRangeThreshold args <= 1)
    ensure "--regime-trend-adx-floor must be between 0 and 100" (argRegimeTrendAdxFloor args >= 0 && argRegimeTrendAdxFloor args <= 100)
    ensure "--regime-trend-adx-span must be > 0" (argRegimeTrendAdxSpan args > 0)
    ensure "--regime-trend-aroon-floor must be between 0 and 100" (argRegimeTrendAroonFloor args >= 0 && argRegimeTrendAroonFloor args <= 100)
    ensure "--regime-trend-aroon-span must be > 0" (argRegimeTrendAroonSpan args > 0)
    ensure "--regime-trend-slope-floor must be >= 0" (argRegimeTrendSlopeFloor args >= 0)
    ensure "--regime-trend-slope-span must be > 0" (argRegimeTrendSlopeSpan args > 0)
    ensure "--regime-trend-aroon-weight must be between 0 and 1" (argRegimeTrendAroonWeight args >= 0 && argRegimeTrendAroonWeight args <= 1)
    ensure "--regime-range-adx-ceiling must be between 0 and 100" (argRegimeRangeAdxCeiling args >= 0 && argRegimeRangeAdxCeiling args <= 100)
    ensure "--regime-range-adx-span must be > 0" (argRegimeRangeAdxSpan args > 0)
    ensure "--regime-range-width-ceiling must be >= 0" (argRegimeRangeWidthCeiling args >= 0)
    ensure "--regime-range-width-span must be > 0" (argRegimeRangeWidthSpan args > 0)
    ensure "--regime-range-adx-weight must be between 0 and 1" (argRegimeRangeAdxWeight args >= 0 && argRegimeRangeAdxWeight args <= 1)
    ensure "--ta-entry-open-threshold must be >= 0" (argTaEntryOpenThreshold args >= 0)
    ensure "--ta-trend-adx-threshold must be between 0 and 100" (argTaTrendAdxThreshold args >= 0 && argTaTrendAdxThreshold args <= 100)
    ensure "--ta-trend-stop-atr-mult must be > 0" (argTaTrendStopAtrMult args > 0)
    ensure "--ta-trend-tp-atr-mult must be > 0" (argTaTrendTakeProfitAtrMult args > 0)
    ensure "--ta-reversion-rsi-lower must be between 0 and 100" (argTaReversionRsiLower args >= 0 && argTaReversionRsiLower args <= 100)
    ensure "--ta-reversion-rsi-upper must be between 0 and 100" (argTaReversionRsiUpper args >= 0 && argTaReversionRsiUpper args <= 100)
    ensure "--ta-reversion-rsi-lower must be <= --ta-reversion-rsi-upper" (argTaReversionRsiLower args <= argTaReversionRsiUpper args)
    ensure "--ta-reversion-stoch-lower must be between 0 and 100" (argTaReversionStochasticLower args >= 0 && argTaReversionStochasticLower args <= 100)
    ensure "--ta-reversion-stoch-upper must be between 0 and 100" (argTaReversionStochasticUpper args >= 0 && argTaReversionStochasticUpper args <= 100)
    ensure "--ta-reversion-stoch-lower must be <= --ta-reversion-stoch-upper" (argTaReversionStochasticLower args <= argTaReversionStochasticUpper args)
    ensure "--ta-reversion-envelope-lower-mult must be > 0" (argTaReversionEnvelopeLowerMult args > 0)
    ensure "--ta-reversion-envelope-upper-mult must be > 0" (argTaReversionEnvelopeUpperMult args > 0)
    ensure "--ta-reversion-stop-atr-mult must be > 0" (argTaReversionStopAtrMult args > 0)
    ensure "--ta-breakout-mfi-threshold must be between 0 and 100" (argTaBreakoutMfiThreshold args >= 0 && argTaBreakoutMfiThreshold args <= 100)
    ensure "--ta-breakout-stop-atr-mult must be > 0" (argTaBreakoutStopAtrMult args > 0)
    ensure "--ta-breakout-tp-atr-mult must be > 0" (argTaBreakoutTakeProfitAtrMult args > 0)
    ensure "--ta-sma-cross-stop-atr-mult must be > 0" (argTaSmaCrossStopAtrMult args > 0)
    ensure "--ta-sma-cross-tp-atr-mult must be > 0" (argTaSmaCrossTakeProfitAtrMult args > 0)
    ensure "--ta-regime-switch-adx-threshold must be between 0 and 100" (argTaRegimeSwitchAdxThreshold args >= 0 && argTaRegimeSwitchAdxThreshold args <= 100)
    ensure "--ta-regime-switch-bb-width-threshold must be >= 0" (argTaRegimeSwitchBollingerBandwidthThreshold args >= 0)
    ensure "--ta-best-min-confidence must be between 0 and 1" (argTaBestCandidateMinConfidence args >= 0 && argTaBestCandidateMinConfidence args <= 1)
    ensure "--ta-trend-confidence-adx-offset must be between 0 and 100" (argTaTrendConfidenceAdxOffset args >= 0 && argTaTrendConfidenceAdxOffset args <= 100)
    ensure "--ta-trend-confidence-adx-scale must be > 0" (argTaTrendConfidenceAdxScale args > 0)
    ensure "--ta-trend-confidence-ma-spread-mult must be >= 0" (argTaTrendConfidenceMaSpreadMult args >= 0)
    ensure "--ta-trend-confidence-aroon-gap-mult must be >= 0" (argTaTrendConfidenceAroonGapMult args >= 0)
    ensure "--ta-reversion-confidence-roc-mult must be >= 0" (argTaReversionConfidenceRocMult args >= 0)
    ensure "--ta-breakout-flow-disagreement-confidence must be between 0 and 1" (argTaBreakoutFlowDisagreementConfidence args >= 0 && argTaBreakoutFlowDisagreementConfidence args <= 1)
    ensure "--ta-breakout-confidence-distance-mult must be >= 0" (argTaBreakoutConfidenceDistanceMult args >= 0)
    ensure "--ta-sma-cross-confidence-spread-mult must be >= 0" (argTaSmaCrossConfidenceSpreadMult args >= 0)
    ensure "--signal-entry-edge-headroom-mult must be > 0" (argSignalEntryEdgeHeadroomMult args > 0)
    ensure "--signal-entry-edge-spike-mult must be >= 0" (argSignalEntryEdgeSpikeMult args >= 0)
    ensure "--signal-entry-edge-spike-cap must be > 0" (argSignalEntryEdgeSpikeCap args > 0)
    ensure "--signal-entry-edge-spike-consecutive-limit must be >= 0" (argSignalEntryEdgeSpikeConsecutiveLimit args >= 0)
    ensure "--signal-trend-slack-mult must be >= 0" (argSignalTrendSlackMult args >= 0)
    ensure "--signal-trend-slack-cap must be >= 0" (argSignalTrendSlackCap args >= 0)
    ensure "--signal-directionality-lookback-bars must be >= 1" (argSignalDirectionalityLookbackBars args >= 1)
    ensure "--signal-directionality-chop-efficiency-max must be between 0 and 1" (argSignalDirectionalityChopEfficiencyMax args >= 0 && argSignalDirectionalityChopEfficiencyMax args <= 1)
    ensure "--signal-directionality-mr-efficiency-max must be between 0 and 1" (argSignalDirectionalityMrEfficiencyMax args >= 0 && argSignalDirectionalityMrEfficiencyMax args <= 1)
    ensure "--signal-directionality-chop-efficiency-max must be <= --signal-directionality-mr-efficiency-max" (argSignalDirectionalityChopEfficiencyMax args <= argSignalDirectionalityMrEfficiencyMax args)
    ensure "--signal-directionality-weak-z-min must be >= 0" (argSignalDirectionalityWeakZMin args >= 0)
    ensure "--signal-predictor-tracking-floor must be >= 0" (argSignalPredictorTrackingFloor args >= 0)
    ensure "--mtf-fast-bars must be >= 1" (argMtfFastBars args >= 1)
    ensure "--mtf-mid-bars must be >= 1" (argMtfMidBars args >= 1)
    ensure "--mtf-slow-bars must be >= 1" (argMtfSlowBars args >= 1)
    ensure "--mtf-min-agree must be between 1 and 3" (argMtfMinAgree args >= 1 && argMtfMinAgree args <= 3)
    ensure "--cross-asset-min-beta must be >= 0" (argCrossAssetMinBeta args >= 0)
    ensure "--cross-asset-min-edge must be >= 0" (argCrossAssetMinEdge args >= 0)
    ensure "--pairs-stat-arb-lookback must be >= 2" (argPairsStatArbLookback args >= 2)
    ensure "--pairs-stat-arb-z-entry must be > 0" (argPairsStatArbZEntry args > 0)
    ensure "--pairs-stat-arb-size-mult must be between 0 and 1" (argPairsStatArbSizeMult args >= 0 && argPairsStatArbSizeMult args <= 1)
    ensure "--threshold-factor-alpha must be between 0 and 1" (argThresholdFactorAlpha args >= 0 && argThresholdFactorAlpha args <= 1)
    ensure "--threshold-factor-min must be >= 0" (argThresholdFactorMin args >= 0)
    ensure "--threshold-factor-max must be >= --threshold-factor-min" (argThresholdFactorMax args >= argThresholdFactorMin args)
    ensure "--threshold-factor-floor must be >= 0" (argThresholdFactorFloor args >= 0)
    ensure "--edge-buffer must be >= 0" (argEdgeBuffer args >= 0)
    ensure "--trend-lookback must be >= 0" (argTrendLookback args >= 0)
    ensure "--trend-lookback must be <= 1000" (argTrendLookback args <= 1000)
    ensure "--max-position-size must be > 0" (argMaxPositionSize args > 0)
    ensure "--max-position-size must be <= 10" (argMaxPositionSize args <= 10)
    ensure "--adoption-max-position-size-cap must be >= 0" (argAdoptionMaxPositionSizeCap args >= 0)
    ensure "--adoption-max-position-size-cap must be <= 10" (argAdoptionMaxPositionSizeCap args <= 10)
    ensure "--adoption-min-edge-floor must be >= 0" (argAdoptionMinEdgeFloor args >= 0)
    ensure "--adoption-min-trade-count must be >= 0" (argAdoptionMinTradeCount args >= 0)
    ensure "--adoption-max-wf-sharpe-std must be >= 0" (argAdoptionMaxWalkForwardSharpeStd args >= 0)
    ensure "--adoption-relax-target-count must be >= 1" (argAdoptionRelaxTargetCount args >= 1)
    let market = argBinanceMarket args
    when (market /= MarketFutures) $
        ensure "--max-position-size must be <= 5 for spot/margin markets" (argMaxPositionSize args <= 5)
    let volTargetEnabled = maybe False (> 0) (argVolTarget args)
    case argVolTarget args of
        Nothing -> pure ()
        Just v -> ensure "--vol-target must be >= 0" (v >= 0)
    ensure "--vol-lookback must be >= 0" (argVolLookback args >= 0)
    case (volTargetEnabled, argVolEwmaAlpha args) of
        (True, Nothing) ->
            ensure "--vol-lookback must be >= 2 when --vol-target is set (or use --vol-ewma-alpha)" (argVolLookback args >= 2)
        _ -> pure ()
    case argVolEwmaAlpha args of
        Nothing -> pure ()
        Just a -> ensure "--vol-ewma-alpha must be > 0 and < 1" (a > 0 && a < 1)
    ensure "--vol-floor must be >= 0" (argVolFloor args >= 0)
    ensure "--vol-scale-max must be >= 0" (argVolScaleMax args >= 0)
    ensure "--vol-scale-max must be <= 100" (argVolScaleMax args <= 100)
    case argMaxVolatility args of
        Nothing -> pure ()
        Just v -> ensure "--max-volatility must be >= 0" (v >= 0)
    maybeEnsure "--vol-conf-volatility-evidence-max must be > 0" (argVolConfVolatilityEvidenceMax args) (> 0)
    maybeEnsure "--vol-conf-low-vol-threshold must be >= 0" (argVolConfLowVolThreshold args) (>= 0)
    maybeEnsure "--vol-conf-high-vol-threshold must be >= 0" (argVolConfHighVolThreshold args) (>= 0)
    maybeEnsure "--vol-conf-weak-confidence-threshold must be between 0 and 1" (argVolConfWeakConfidenceThreshold args) inUnitRange
    maybeEnsure "--vol-conf-strong-confidence-threshold must be between 0 and 1" (argVolConfStrongConfidenceThreshold args) inUnitRange
    forM_
        [ ("--vol-conf-low-medium-size", argVolConfLowMediumSizeMult args)
        , ("--vol-conf-low-strong-size", argVolConfLowStrongSizeMult args)
        , ("--vol-conf-medium-medium-size", argVolConfMediumMediumSizeMult args)
        , ("--vol-conf-medium-strong-size", argVolConfMediumStrongSizeMult args)
        , ("--vol-conf-high-strong-size", argVolConfHighStrongSizeMult args)
        ]
        ( \(flag, mValue) ->
            maybeEnsure (flag ++ " must be between 0 and 1") mValue inUnitRange
        )
    case (argVolConfLowVolThreshold args, argVolConfHighVolThreshold args) of
        (Just lo, Just hi) ->
            ensure "--vol-conf-low-vol-threshold must be <= --vol-conf-high-vol-threshold" (lo <= hi)
        _ -> pure ()
    case (argVolConfHighVolThreshold args, argVolConfVolatilityEvidenceMax args) of
        (Just hi, Just maxVol) ->
            ensure "--vol-conf-high-vol-threshold must be <= --vol-conf-volatility-evidence-max" (hi <= maxVol)
        _ -> pure ()
    case (argVolConfWeakConfidenceThreshold args, argVolConfStrongConfidenceThreshold args) of
        (Just weak, Just strong) ->
            ensure "--vol-conf-weak-confidence-threshold must be <= --vol-conf-strong-confidence-threshold" (weak <= strong)
        _ -> pure ()
    ensure "--rebalance-bars must be >= 0" (argRebalanceBars args >= 0)
    ensure "--rebalance-threshold must be >= 0" (argRebalanceThreshold args >= 0)
    ensure "--rebalance-cost-mult must be >= 0" (argRebalanceCostMult args >= 0)
    let fundingRate = argFundingRate args
    ensure "--funding-rate must be finite" (not (isNaN fundingRate || isInfinite fundingRate))
    case argFundingOiFundingCap args of
        Nothing -> pure ()
        Just v -> ensure "--funding-oi-funding-cap must be >= 0" (v >= 0)
    ensure "--funding-oi-vol-lookback must be >= 2" (argFundingOiVolLookback args >= 2)
    case argFundingOiVolCap args of
        Nothing -> pure ()
        Just v -> ensure "--funding-oi-vol-cap must be >= 0" (v >= 0)
    ensure "--funding-oi-size-mult must be between 0 and 1" (argFundingOiSizeMult args >= 0 && argFundingOiSizeMult args <= 1)
    ensure "--blend-weight must be between 0 and 1" (argBlendWeight args >= 0 && argBlendWeight args <= 1)
    ensure "--tri-layer-fast-mult must be > 0" (argTriLayerFastMult args > 0)
    ensure "--tri-layer-slow-mult must be > 0" (argTriLayerSlowMult args > 0)
    ensure "--tri-layer-cloud-padding must be >= 0" (argTriLayerCloudPadding args >= 0)
    ensure "--tri-layer-cloud-slope must be >= 0" (argTriLayerCloudSlope args >= 0)
    ensure "--tri-layer-cloud-width must be >= 0" (argTriLayerCloudWidth args >= 0)
    ensure "--tri-layer-touch-lookback must be >= 1" (argTriLayerTouchLookback args >= 1)
    ensure "--tri-layer-price-action-body must be >= 0" (argTriLayerPriceActionBody args >= 0)
    ensure "--tri-layer-price-action-body-open-threshold-mult must be >= 0" (argTriLayerPriceActionBodyOpenThresholdMult args >= 0)
    ensure "--tri-layer-price-action-wick-ratio must be >= 0" (argTriLayerPriceActionWickRatio args >= 0)
    ensure "--tri-layer-price-action-opposite-wick-max must be >= 0" (argTriLayerPriceActionOppositeWickMax args >= 0)
    ensure "--tri-layer-price-action-body-tolerance must be >= 0" (argTriLayerPriceActionBodyTolerance args >= 0)
    ensure "--kalman-band-lookback must be >= 0" (argKalmanBandLookback args >= 0)
    ensure "--kalman-band-std-mult must be >= 0" (argKalmanBandStdMult args >= 0)
    case argKalmanBandStdMult args of
        v
            | v > 0 ->
                ensure "--kalman-band-lookback must be >= 2 when --kalman-band-std-mult is enabled" (argKalmanBandLookback args >= 2)
        _ -> pure ()
    -- Guardrail: --kalman-band-std-mult > 0 is useless without --kalman-band-lookback >= 2,
    -- but the reverse is also a risk: --kalman-band-lookback >= 2 with --kalman-band-std-mult == 0
    -- means lookback is set but the band exit is disabled, which can confuse operators.
    -- We allow it (it's harmless), but we do not allow negative lookback.
    -- The non-negativity check above already covers that; this comment documents the invariant.
    -- Invariant: if lookback >= 2 then std-mult must be >= 0 (already enforced).
    -- Invariant: if std-mult > 0 then lookback must be >= 2 (enforced above).
    -- Invariant: lookback must be >= 0 (enforced above).
    -- No additional code needed; the invariants are already enforced.
    ensure "--lstm-exit-flip-bars must be >= 0" (argLstmExitFlipBars args >= 0)
    ensure "--lstm-exit-flip-grace-bars must be >= 0" (argLstmExitFlipGraceBars args >= 0)
    ensure "--lstm-confidence-soft must be between 0 and 1" (argLstmConfidenceSoft args >= 0 && argLstmConfidenceSoft args <= 1)
    ensure "--lstm-confidence-hard must be between 0 and 1" (argLstmConfidenceHard args >= 0 && argLstmConfidenceHard args <= 1)
    ensure "--protection-min-confidence must be between 0 and 1" (argProtectionMinConfidence args >= 0 && argProtectionMinConfidence args <= 1)
    ensure "--capital-preservation-lookback must be >= 0" (argCapitalPreservationLookback args >= 0)
    ensure "--capital-preservation-min-trades must be >= 0" (argCapitalPreservationMinTrades args >= 0)
    ensure "--capital-preservation-max-drawdown must be >= 0" (argCapitalPreservationMaxDrawdown args >= 0)
    ensure "--capital-preservation-max-rolling-loss must be >= 0" (argCapitalPreservationMaxRollingLoss args >= 0)
    ensure "--capital-preservation-loss-streak-max must be >= 0" (argCapitalPreservationLossStreakMax args >= 0)
    ensure
        "--lstm-confidence-soft must be <= --lstm-confidence-hard (unless hard=0 to disable)"
        (argLstmConfidenceHard args <= 0 || argLstmConfidenceSoft args <= argLstmConfidenceHard args)
    ensure "--rsi-lower must be >= 0" (argRsiLower args >= 0)
    ensure "--rsi-lower must be <= 100" (argRsiLower args <= 100)
    ensure "--rsi-upper must be >= 0" (argRsiUpper args >= 0)
    ensure "--rsi-upper must be <= 100" (argRsiUpper args <= 100)
    ensure "--rsi-lower must be < --rsi-upper" (argRsiLower args < argRsiUpper args)
    case argMaxOrderErrors args of
        Nothing -> pure ()
        Just n -> ensure "--max-order-errors must be >= 1" (n >= 1)
    ensure "--execution-maker-offset-bps must be >= 0" (argExecutionMakerOffsetBps args >= 0)
    ensure "--execution-maker-timeout-sec must be >= 0" (argExecutionMakerTimeoutSec args >= 0)
    ensure "--execution-maker-poll-ms must be >= 1" (argExecutionMakerPollMs args >= 1)
    case argPeriodsPerYear args of
        Nothing -> pure ()
        Just v -> ensure "--periods-per-year must be > 0" (v > 0)
    case argTradeLog args of
        Nothing -> pure ()
        Just path -> do
            let t = trim path
            ensure "--trade-log cannot be empty" (not (null t))
            ensure "--trade-log cannot contain null bytes" ('\0' `notElem` t)
    case argOrderQuote args of
        Nothing -> pure ()
        Just q -> ensure "--order-quote must be > 0" (q > 0)
    case argOrderQuantity args of
        Nothing -> pure ()
        Just q -> ensure "--order-quantity must be > 0" (q > 0)

    let qtyOn = maybe False (> 0) (argOrderQuantity args)
        quoteOn = maybe False (> 0) (argOrderQuote args)
        fracOn = maybe False (> 0) (argOrderQuoteFraction args)
        sizingCount = fromEnum qtyOn + fromEnum quoteOn + fromEnum fracOn
    ensure "Provide only one of --order-quantity, --order-quote, --order-quote-fraction" (sizingCount <= 1)

    case argOrderQuoteFraction args of
        Nothing -> pure ()
        Just f -> ensure "--order-quote-fraction must be > 0 and <= 1" (f > 0 && f <= 1)
    case argMaxOrderQuote args of
        Nothing -> pure ()
        Just q -> do
            ensure "--max-order-quote must be > 0" (q > 0)
            ensure "--max-order-quote must be <= 10000000" (q <= 10000000)

    case argMaxOrderQuote args of
        Just _ -> ensure "--max-order-quote requires --order-quote-fraction" fracOn
        _ -> pure ()

    let market = argBinanceMarket args
    ensure "--positioning long-short requires --futures when trading" (not (argBinanceTrade args && argPositioning args == LongShort && market /= MarketFutures))
    ensure "--margin requires --binance-live for trading" (not (argBinanceMargin args && argBinanceTrade args && not (argBinanceLive args)))
    case argIdempotencyKey args of
        Nothing -> pure ()
        Just raw ->
            let k = trim raw
                len = length k
                okLen = len >= 1 && len <= 36
                okChars = all (\c -> isAsciiAlphaNum c || c == '-' || c == '_') k
             in ensure "--idempotency-key must be 1..36 chars of [A-Za-z0-9_-]" (okLen && okChars)
    case argDexChainId args of
        Nothing -> pure ()
        Just cid -> ensure "--dex-chain-id must be > 0" (cid > 0)
    case argDexBaseDecimals args of
        Nothing -> pure ()
        Just d -> ensure "--dex-base-decimals must be >= 0" (d >= 0)
    case argDexQuoteDecimals args of
        Nothing -> pure ()
        Just d -> ensure "--dex-quote-decimals must be >= 0" (d >= 0)

    ensure "--kalman-min-std-floor must be >= 0" (argKalmanMinStdFloor args >= 0)
    ensure "--kalman-z-min must be >= 0" (argKalmanZMin args >= 0)
    ensure "--kalman-z-max must be >= --kalman-z-min" (argKalmanZMax args >= argKalmanZMin args)
    ensure "--kalman-min-std-floor must be >= 0" (argKalmanMinStdFloor args >= 0)
    case argMaxHighVolProb args of
        Nothing -> pure ()
        Just v -> ensure "--max-high-vol-prob must be between 0 and 1" (v >= 0 && v <= 1)
    case argMaxConformalWidth args of
        Nothing -> pure ()
        Just v -> ensure "--max-conformal-width must be >= 0" (v >= 0)
    case argMaxQuantileWidth args of
        Nothing -> pure ()
        Just v -> ensure "--max-quantile-width must be >= 0" (v >= 0)
    ensure "--min-position-size must be > 0" (argMinPositionSize args > 0)
    ensure "--min-position-size must be <= 1" (argMinPositionSize args <= 1)
    ensure "--min-position-size must be <= --max-position-size" (argMinPositionSize args <= argMaxPositionSize args)
    ensure "--kelly-lite-fraction must be >= 0" (argKellyLiteFraction args >= 0)
    ensure "--kelly-lite-floor must be >= 0" (argKellyLiteFloor args >= 0)
    ensure "--kelly-lite-cap must be >= --kelly-lite-floor" (argKellyLiteCap args >= argKellyLiteFloor args)
    ensure "--prediction-market-herd-min-probability must be between 0 and 1" (argPredictionMarketHerdMinProbability args >= 0 && argPredictionMarketHerdMinProbability args <= 1)
    ensure "--prediction-market-herd-max-boost must be >= 0" (argPredictionMarketHerdMaxBoost args >= 0)
    ensure "--prediction-market-herd-min-volume must be >= 0" (argPredictionMarketHerdMinVolume args >= 0)
    ensure "--prediction-market-herd-limit must be >= 1" (argPredictionMarketHerdLimit args >= 1)
    ensure "--prediction-market-herd-fresh-ttl-sec must be > 0" (argPredictionMarketHerdFreshTtlSec args > 0)
    ensure "--prediction-market-herd-stale-ttl-sec must be > 0" (argPredictionMarketHerdStaleTtlSec args > 0)
    ensure "--prediction-market-herd-stale-ttl-sec must be >= --prediction-market-herd-fresh-ttl-sec" (argPredictionMarketHerdStaleTtlSec args >= argPredictionMarketHerdFreshTtlSec args)
    ensureFinite "--prediction-market-herd-score-base" (argPredictionMarketHerdScoreBase args)
    ensureFinite "--prediction-market-herd-interval-match-bonus" (argPredictionMarketHerdIntervalMatchBonus args)
    ensureFinite "--prediction-market-herd-time-decay-bonus" (argPredictionMarketHerdTimeDecayBonus args)
    ensureFinite "--prediction-market-herd-past-end-penalty" (argPredictionMarketHerdPastEndPenalty args)
    ensureFinite "--prediction-market-herd-volume-score-weight" (argPredictionMarketHerdVolumeScoreWeight args)
    ensure "--tune-stress-vol-mult must be > 0" (argTuneStressVolMult args > 0)
    ensure "--tune-stress-weight must be >= 0" (argTuneStressWeight args >= 0)
    ensure "--rsi-period must be >= 1" (argRsiPeriod args >= 1)
    ensure "--rsi-period must be <= 100" (argRsiPeriod args <= 100)

    pure args
  where
    ensure :: String -> Bool -> Either String ()
    ensure msg cond = if cond then Right () else Left msg

    ensureFinite :: String -> Double -> Either String ()
    ensureFinite flag value = ensure (flag ++ " must be finite") (isFiniteNumber value)

    ensureMaybeFinite :: String -> Maybe Double -> Either String ()
    ensureMaybeFinite flag mValue =
        case mValue of
            Nothing -> Right ()
            Just value -> ensureFinite flag value

    maybeEnsure :: String -> Maybe Double -> (Double -> Bool) -> Either String ()
    maybeEnsure msg mValue predicate =
        case mValue of
            Nothing -> Right ()
            Just value -> ensure msg (predicate value)

    inUnitRange :: Double -> Bool
    inUnitRange value = value >= 0 && value <= 1

    isFiniteNumber :: Double -> Bool
    isFiniteNumber x = not (isNaN x || isInfinite x)

    isAsciiAlphaNum :: Char -> Bool
    isAsciiAlphaNum c = isDigit c || isAsciiUpper c || isAsciiLower c
